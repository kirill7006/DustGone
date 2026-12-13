#!/usr/bin/env python3
"""
DustGone v0.5.0 Pretrained ResNet34-UNet + Full-Res 512x512 Detail Stem Trainer & Core ML Exporter.

Owns:
  - DustSegResNet34UNet: ImageNet-pretrained ResNet34 encoder (3->6 ch conv1 expansion preserving
    RGB filters in ch0..2 and scaled luminance-projected edge filters in ch3..5) + parallel
    full-resolution 512x512 detail stem (Conv3x3->BN->ReLU->ResBlock->DilatedConv3x3(d=2)->BN->ReLU)
    skipping directly to final 512x512 merge (concat([up1, detail512]) -> ResBlock(48) -> Conv1x1(4)).
  - OnTheFlyDustDataset: Infinite 16-bit-accurate dual-scale (1.0x native + 0.5x context) crops
    from raw_clean/train/ with faceted micro-specks (1.2-5px, CIE L* contrast curriculum down to
    +0.05..+0.20 on dark surfaces, PSF + USM ring + sensor noise), curved translucent/opaque hairs
    (0.9-3.0px width, 10-95px length, crossing ridges/edges), simultaneous optical bokeh defocus
    (sigma=1.5..8.5px), and defect-free hard negatives (0-180 deg FDM ridges, curved specular
    fillets/chamfers, wood grain, typography/LCD digits, glossy specular glints).
  - Stage 1 (20-24 epochs cosine LR on MPS) + Stage 2 hard-example fine-tune (with optional
    read-only non-holdout real_fdm_dev patches) + automatic loss balancing if quality gate is short.
  - Hysteresis evaluation (seed=0.45, grow=0.25) on v5_val_bench/ (160 tiles):
    requires ObjPrec >= 0.78, ObjRec >= 0.68, Pixel F1 >= 0.58 before finalizing export.
  - Float16 Core ML MLProgram (macOS15, ComputeUnit.ALL) export -> build/models/DustSegANE.mlpackage
    (+ .sha256) & ~/Library/Application Support/DustGone/Models/DustSegANE.mlmodelc (+ .sha256),
    verified via Swift MLComputePlan (>= 93% ANE compute ops, <= 25 ms/tile).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet34, ResNet34_Weights
import coremltools as ct

cv2.setNumThreads(1)
torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_DIR = REPO_ROOT / "testdata" / "v5_corpus"
DEFAULT_MODELS_DIR = Path(
    os.environ.get("DUSTGONE_MODELS_DIR", os.path.expanduser("~/Library/Application Support/DustGone/Models"))
)
DEFAULT_BUILD_MODELS_DIR = REPO_ROOT / "build" / "models"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
CHANNEL_NAMES = ["brightDust", "darkDust", "hair", "protectFeature"]

# Holdout filenames must NEVER be touched during training or fine-tuning.
# Any blocklist stem passed via env or default holdout tokens is strictly rejected.
DEFAULT_HOLDOUT_TOKENS = tuple(
    s.strip() for s in os.environ.get("DUSTGONE_HOLDOUT_STEMS", "").split(",") if s.strip()
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_dir_sha256_manifest(target_dir: Path, manifest_path: Path) -> None:
    lines = []
    for p in sorted(target_dir.rglob("*")):
        if p.is_file() and p.name != ".DS_Store" and not p.name.endswith(".sha256"):
            rel = p.relative_to(target_dir)
            lines.append(f"{sha256_file(p)}  {rel}")
    manifest_path.write_text("\n".join(lines) + "\n")


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_image_01(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        try:
            import tifffile
            arr = tifffile.imread(str(path))
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=-1)
            elif arr.shape[-1] > 3:
                arr = arr[..., :3]
            if arr.dtype == np.uint16:
                return np.clip(arr.astype(np.float32) / 65535.0, 0.0, 1.0)
            if arr.dtype == np.uint8:
                return np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
            return np.clip(arr.astype(np.float32), 0.0, 1.0)
        except Exception:
            pass
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    if bgr.ndim == 2:
        bgr = np.repeat(bgr[..., None], 3, axis=-1)
    elif bgr.shape[-1] == 4:
        bgr = bgr[..., :3]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.dtype == np.uint16:
        return np.clip(rgb.astype(np.float32) / 65535.0, 0.0, 1.0)
    return np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)


def check_not_holdout(path: Path, holdout_tokens: tuple[str, ...] = ()) -> None:
    s = str(path)
    low = s.lower()
    if "real_web_dirty" in low or "holdout" in low:
        raise RuntimeError(f"Forbidden training/fine-tune path (holdout or real_web_dirty): {path}")
    for tok in (*DEFAULT_HOLDOUT_TOKENS, *holdout_tokens):
        if tok and tok in path.stem:
            raise RuntimeError(f"Holdout stem '{tok}' MUST NOT be used for training/fine-tuning: {path}")


# ---------------------------------------------------------------------------
# Exact [v4-dustseg-spec] 6-Channel Feature Computation
# ---------------------------------------------------------------------------

def srgb_to_cie_lstar01(rgb01: np.ndarray) -> np.ndarray:
    """
    Converts sRGB [0, 1] RGB (H, W, 3) to perceptual CIE L* normalized to [0, 1].
    Matches ColorSpaceManager.linearSRGBToXYZ & xyzToLab (D65) bit-for-bit.
    """
    rgb = np.clip(rgb01.astype(np.float32), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    y = np.maximum(0.0, 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2])
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    return np.clip((116.0 * fy - 16.0) / 100.0, 0.0, 1.0).astype(np.float32)


_YY_512, _XX_512 = np.mgrid[0:512, 0:512].astype(np.float32)


def compute_6ch_features(rgb01: np.ndarray) -> np.ndarray:
    """
    Computes exact [6, H, W] float32 tensor from sRGB [0, 1] RGB (H, W, 3):
      ch0..2: sRGB R, G, B in [0, 1]
      ch3   : clamp((lstar - median2d_15(lstar)) * 4.0 + 0.5, 0.0, 1.0)
      ch4   : 0..180 deg structure-tensor tangent 1D 19-tap bilinear median residual:
              clamp((lstar - tangentMedian19(lstar, tx, ty)) * 4.0 + 0.5, 0.0, 1.0)
      ch5   : clamp(hypot(gx, gy), 0.0, 1.0), normalized Sobel(lstar) * 0.25
    """
    rgb = np.clip(rgb01.astype(np.float32), 0.0, 1.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lstar = srgb_to_cie_lstar01(rgb)
    h, w = lstar.shape

    lstar_u8 = np.clip(np.rint(lstar * 255.0), 0, 255).astype(np.uint8)
    med15 = cv2.medianBlur(lstar_u8, 15).astype(np.float32) / 255.0
    ch3 = np.clip((lstar - med15) * 4.0 + 0.5, 0.0, 1.0).astype(np.float32)

    gx = cv2.Sobel(lstar, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE) * 0.25
    gy = cv2.Sobel(lstar, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE) * 0.25

    jxx = cv2.GaussianBlur(gx * gx, (9, 9), 2.0, borderType=cv2.BORDER_REPLICATE)
    jxy = cv2.GaussianBlur(gx * gy, (9, 9), 2.0, borderType=cv2.BORDER_REPLICATE)
    jyy = cv2.GaussianBlur(gy * gy, (9, 9), 2.0, borderType=cv2.BORDER_REPLICATE)

    diff = jxx - jyy
    trace = jxx + jyy
    disc = np.hypot(diff, 2.0 * jxy)
    theta_t = 0.5 * np.arctan2(2.0 * jxy, diff) + (math.pi * 0.5)
    fallback = (trace < 1e-8) | (disc < 1e-10)
    tx = np.where(fallback, 1.0, np.cos(theta_t)).astype(np.float32)
    ty = np.where(fallback, 0.0, np.sin(theta_t)).astype(np.float32)

    if h == 512 and w == 512:
        yy, xx = _YY_512, _XX_512
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    vals = np.empty((19, h, w), dtype=np.float32)
    for i, k in enumerate(range(-9, 10)):
        mx = np.clip(xx + k * tx, 0.0, float(w - 1))
        my = np.clip(yy + k * ty, 0.0, float(h - 1))
        vals[i] = cv2.remap(lstar, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    tmed19 = np.partition(vals, 9, axis=0)[9]
    ch4 = np.clip((lstar - tmed19) * 4.0 + 0.5, 0.0, 1.0).astype(np.float32)

    ch5 = np.clip(np.hypot(gx, gy), 0.0, 1.0).astype(np.float32)
    return np.stack([r, g, b, ch3, ch4, ch5], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Architecture: Pretrained ResNet34-UNet + Parallel 512x512 Detail Stem
# Strictly ANE-friendly ops: Conv2d, BatchNorm2d, ReLU, MaxPool2d, Upsample(bilinear), Add, Concat, Sigmoid
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(x + out)


class DecoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            ResBlock(out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.proj(torch.cat([up, skip], dim=1))


class DustSegResNet34UNet(nn.Module):
    """
    Fixed-shape [1, 6, 512, 512] -> [1, 4, 512, 512] ANE-friendly Pretrained ResNet34-UNet
    with parallel full-resolution 512x512 detail stem.
    """

    def __init__(self, pretrained: bool = True, out_channels: int = 4):
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        backbone = resnet34(weights=weights)

        # Expand conv1 3 -> 6 channels while preserving ImageNet RGB filters in ch0..2
        # and initializing ch3..5 with luminance-projected edge/texture filters.
        old_conv1 = backbone.conv1
        new_conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            old_w = old_conv1.weight.data  # [64, 3, 7, 7]
            new_conv1.weight.data[:, :3].copy_(old_w)
            w_luma = (0.2126 * old_w[:, 0:1] + 0.7152 * old_w[:, 1:2] + 0.0722 * old_w[:, 2:3])
            new_conv1.weight.data[:, 3:4].copy_(0.45 * w_luma)
            new_conv1.weight.data[:, 4:5].copy_(0.45 * w_luma)
            new_conv1.weight.data[:, 5:6].copy_(0.35 * w_luma)

        self.enc_conv1 = new_conv1
        self.enc_bn1 = backbone.bn1
        self.enc_bn1.reset_running_stats()
        self.enc_relu = backbone.relu
        self.enc_maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # 64, 128x128
        self.layer2 = backbone.layer2  # 128, 64x64
        self.layer3 = backbone.layer3  # 256, 32x32
        self.layer4 = backbone.layer4  # 512, 16x16

        # Parallel Full-Resolution 512x512 Detail Stem
        self.detail_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResBlock(32),
            nn.Conv2d(32, 32, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Decoder pyramid
        self.dec4 = DecoderStage(512 + 256, 256)  # 32x32
        self.dec3 = DecoderStage(256 + 128, 128)  # 64x64
        self.dec2 = DecoderStage(128 + 64, 64)    # 128x128
        self.dec1 = DecoderStage(64 + 64, 32)     # 256x256

        self.up1_proj = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.merge_head = nn.Sequential(
            ResBlock(48),  # concat([up1 (16), detail512 (32)]) = 48
            nn.Conv2d(48, out_channels, kernel_size=1),
        )
        # Initialize output bias to sparse defect priors so early logits don't shock-collapse
        with torch.no_grad():
            self.merge_head[-1].bias.copy_(torch.tensor([-3.0, -3.0, -2.5, -1.0]))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        detail512 = self.detail_stem(x)              # [B, 32, 512, 512]

        e1 = self.enc_relu(self.enc_bn1(self.enc_conv1(x)))  # [B, 64, 256, 256]
        e2 = self.layer1(self.enc_maxpool(e1))               # [B, 64, 128, 128]
        e3 = self.layer2(e2)                                 # [B, 128, 64, 64]
        e4 = self.layer3(e3)                                 # [B, 256, 32, 32]
        e5 = self.layer4(e4)                                 # [B, 512, 16, 16]

        d4 = self.dec4(e5, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        up1 = self.up1_proj(d1)                              # [B, 16, 512, 512]

        merged = torch.cat([up1, detail512], dim=1)          # [B, 48, 512, 512]
        return self.merge_head(merged)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))


# ---------------------------------------------------------------------------
# Realistic Camera & Material Synthesis (On-the-Fly Infinite Dual-Scale)
# ---------------------------------------------------------------------------

def _sample_dual_scale_crop(
    rgb: np.ndarray,
    rng: np.random.Generator,
    allow_any_angle: bool,
    scale_mode: str,
) -> tuple[np.ndarray, float]:
    """
    Samples a 512x512 crop at:
      - '1.0x': native resolution (512..640 -> 512)
      - '0.5x': zoomed-out context scale (960..1200 -> 512) matching DustSegANEDetector's 0.5x pass
    """
    h, w, _ = rgb.shape
    target_src = 512 if scale_mode == "1.0x" else 1024
    min_side = min(h, w)
    if min_side < target_src:
        sc = target_src / float(min_side)
        rgb = cv2.resize(rgb, (int(math.ceil(w * sc)), int(math.ceil(h * sc))), interpolation=cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA)
        h, w, _ = rgb.shape

    angle_deg = float(rng.uniform(0.0, 180.0)) if allow_any_angle else float(rng.choice([0.0, 90.0, 180.0, 270.0]))
    if allow_any_angle:
        pad_sz = min(h, w, int(target_src * 1.55))
        y0 = int(rng.integers(0, max(1, h - pad_sz + 1)))
        x0 = int(rng.integers(0, max(1, w - pad_sz + 1)))
        patch = rgb[y0:y0 + pad_sz, x0:x0 + pad_sz]
        rot_target = int(target_src * 1.5)
        if pad_sz < int(target_src * 1.42):
            patch = cv2.resize(patch, (rot_target, rot_target), interpolation=cv2.INTER_AREA)
        ph, pw, _ = patch.shape
        M = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), angle_deg, 1.0)
        rot = cv2.warpAffine(patch, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        cy, cx = ph // 2, pw // 2
        half = target_src // 2
        crop = rot[cy - half:cy + half, cx - half:cx + half]
    else:
        jitter_hi = min(h, w, int(target_src * 1.25))
        csz = int(rng.integers(target_src, max(target_src + 1, jitter_hi + 1)))
        y0 = int(rng.integers(0, max(1, h - csz + 1)))
        x0 = int(rng.integers(0, max(1, w - csz + 1)))
        crop = rgb[y0:y0 + csz, x0:x0 + csz]
        k = int(rng.integers(0, 4))
        if k:
            crop = np.rot90(crop, k)

    if crop.shape[0] != 512 or crop.shape[1] != 512:
        crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)

    if rng.random() < 0.5:
        crop = np.fliplr(crop)
    gain = float(rng.uniform(0.86, 1.14))
    gamma = float(rng.uniform(0.90, 1.10))
    out = np.power(np.clip(crop * gain, 0.0, 1.0), gamma)
    return out.astype(np.float32), angle_deg % 180.0


def _synthesize_fdm_substrate(base_rgb: np.ndarray, rng: np.random.Generator, scale_factor: float = 1.0) -> tuple[np.ndarray, float]:
    h, w, _ = base_rgb.shape
    angle_deg = float(rng.uniform(0.0, 180.0))
    rad = math.radians(angle_deg)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    coord = xx * (-math.sin(rad)) + yy * math.cos(rad)

    period = float(rng.uniform(5.0, 15.0)) * scale_factor
    period = max(3.2, period)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    warp = 0.35 * np.sin(2.0 * math.pi * coord / (period * 5.0) + phase)
    u = (coord / period + warp) * (2.0 * math.pi)
    ridge = 0.55 * np.cos(u) - 0.18 * np.cos(2.0 * u)

    is_dark = rng.random() < 0.65
    if is_dark:
        base_tint = np.array([
            float(rng.uniform(0.03, 0.14)),
            float(rng.uniform(0.03, 0.15)),
            float(rng.uniform(0.04, 0.17)),
        ], dtype=np.float32)
        amp = float(rng.uniform(0.020, 0.070))
    else:
        base_tint = np.array([
            float(rng.uniform(0.55, 0.85)),
            float(rng.uniform(0.54, 0.84)),
            float(rng.uniform(0.52, 0.82)),
        ], dtype=np.float32)
        amp = float(rng.uniform(0.028, 0.085))

    tex = base_rgb - cv2.GaussianBlur(base_rgb, (31, 31), 8.0)
    surf = base_tint[None, None, :] + 0.18 * tex + (amp * ridge)[..., None]
    grad_x = (xx / w - 0.5) * float(rng.uniform(-0.08, 0.08))
    grad_y = (yy / h - 0.5) * float(rng.uniform(-0.08, 0.08))
    surf = np.clip(surf + grad_x[..., None] + grad_y[..., None], 0.01, 0.99).astype(np.float32)
    return surf, angle_deg


def _synthesize_glossy_specular_sheen(tile: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w, _ = tile.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = float(rng.uniform(0.1 * w, 0.9 * w))
    cy = float(rng.uniform(0.1 * h, 0.9 * h))
    ang = math.radians(float(rng.uniform(0.0, 180.0)))
    dx, dy = xx - cx, yy - cy
    u = dx * math.cos(ang) + dy * math.sin(ang)
    v = -dx * math.sin(ang) + dy * math.cos(ang)
    sx = float(rng.uniform(80.0, 260.0))
    sy = float(rng.uniform(160.0, 420.0))
    sheen = np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2)) * float(rng.uniform(0.10, 0.36))
    return np.clip(tile + sheen[..., None], 0.0, 1.0).astype(np.float32)


def _synthesize_specular_glints(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Synthesizes tiny hard-negative glossy specular glints (protectFeature = 1, NOT dust)."""
    h, w, _ = tile.shape
    out = tile.copy()
    prot = np.zeros((h, w), dtype=np.float32)
    n_glints = int(rng.integers(3, 12))
    for _ in range(n_glints):
        cx = int(rng.integers(16, w - 16))
        cy = int(rng.integers(16, h - 16))
        rx = float(rng.uniform(1.8, 7.5))
        ry = float(rng.uniform(1.0, 3.2))
        ang = math.radians(float(rng.uniform(0.0, 180.0)))
        pad = 24
        x0, y0 = max(0, cx - pad), max(0, cy - pad)
        x1, y1 = min(w, cx + pad), min(h, cy + pad)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        glint = np.exp(-0.8 * ((u / rx) ** 2 + (v / ry) ** 2))
        halo = np.exp(-0.5 * ((u / (rx * 2.8)) ** 2 + (v / (ry * 2.8)) ** 2)) * 0.28
        amp = float(rng.uniform(0.35, 0.85))
        col = np.array([1.0, 0.99, 0.97], dtype=np.float32) * amp
        out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1] + (glint + halo)[..., None] * col[None, None, :], 0.0, 1.0)
        prot[y0:y1, x0:x1] = np.maximum(prot[y0:y1, x0:x1], (glint > 0.15).astype(np.float32))
    return out.astype(np.float32), prot


def _synthesize_concave_fillet_chamfer(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = tile.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = tile.copy()
    prot = np.zeros((h, w), dtype=np.float32)
    for _ in range(int(rng.integers(1, 4))):
        cx = float(rng.uniform(0.15 * w, 0.85 * w))
        cy = float(rng.uniform(0.15 * h, 0.85 * h))
        ang = math.radians(float(rng.uniform(0.0, 180.0)))
        dx, dy = xx - cx, yy - cy
        d = dx * math.cos(ang) + dy * math.sin(ang)
        curve = float(rng.uniform(-0.0014, 0.0014)) * (dx * (-math.sin(ang)) + dy * math.cos(ang)) ** 2
        dist = d + curve
        width = float(rng.uniform(5.0, 22.0))
        highlight = np.exp(-0.5 * (dist / width) ** 2)
        shadow = np.exp(-0.5 * ((dist - width * 1.35) / (width * 1.1)) ** 2)
        amp = float(rng.uniform(0.18, 0.50))
        out = np.clip(out + amp * highlight[..., None] - 0.55 * amp * shadow[..., None], 0.0, 1.0)
        prot = np.maximum(prot, (highlight > 0.22).astype(np.float32))
    return out.astype(np.float32), prot


def _synthesize_smooth_bokeh_bg(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = tile.shape
    out = cv2.GaussianBlur(tile, (0, 0), float(rng.uniform(4.0, 9.0)))
    overlay = np.zeros_like(out)
    for _ in range(int(rng.integers(4, 12))):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        rad = int(rng.integers(18, 64))
        col = (float(rng.uniform(0.35, 0.95)), float(rng.uniform(0.35, 0.95)), float(rng.uniform(0.35, 0.95)))
        cv2.circle(overlay, (cx, cy), rad, col, -1)
    overlay = cv2.GaussianBlur(overlay, (0, 0), float(rng.uniform(5.0, 11.0)))
    out = np.clip(0.75 * out + 0.35 * overlay, 0.0, 1.0).astype(np.float32)
    prot = np.zeros((h, w), dtype=np.float32)
    return out, prot


def _render_synthetic_lcd_digits(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = tile.shape
    img_u8 = np.clip(np.rint(tile * 255.0), 0, 255).astype(np.uint8)
    cv_img = img_u8.copy()
    cv_m = np.zeros((h, w), dtype=np.uint8)

    texts = ["22.5C", "64%", "18.9", "MAX", "MIN", "PLA-03", "88.8", "0.2mm", "SN:4092", "REV2.4", "104.5", "OK"]
    luma_mean = float(tile.mean())
    for _ in range(int(rng.integers(2, 5))):
        txt = texts[int(rng.integers(0, len(texts)))]
        x = int(rng.integers(16, max(17, w - 170)))
        y = int(rng.integers(32, max(33, h - 24)))
        scale = float(rng.uniform(0.75, 1.9))
        thickness = int(rng.integers(2, 4))
        if luma_mean > 0.35:
            col = (int(rng.integers(8, 45)), int(rng.integers(10, 48)), int(rng.integers(8, 44)))
        else:
            col = (int(rng.integers(190, 248)), int(rng.integers(190, 248)), int(rng.integers(190, 248)))
        cv2.putText(cv_img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thickness, cv2.LINE_AA)
        cv2.putText(cv_m, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thickness, cv2.LINE_AA)

    out_tile = cv_img.astype(np.float32) / 255.0
    pmask = (cv_m.astype(np.float32) / 255.0) > 0.15
    pmask = cv2.dilate(pmask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return out_tile, pmask


def _lstar_to_srgb_scalar(lstar01: float) -> float:
    l100 = max(0.0, min(100.0, lstar01 * 100.0))
    fy = (l100 + 16.0) / 116.0
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    y = fy ** 3 if (fy ** 3) > eps else (116.0 * fy - 16.0) / kappa
    y = max(0.0, y)
    srgb = 12.92 * y if y <= 0.0031308 else 1.055 * (y ** (1.0 / 2.4)) - 0.055
    return float(max(0.0, min(1.0, srgb)))


def _inject_realistic_defects(
    clean: np.ndarray,
    avoid_mask: np.ndarray,
    rng: np.random.Generator,
    n_bright: int,
    n_dark: int,
    n_hair: int,
    defocus_sigma: float = 0.0,
    scale_mode: str = "1.0x",
    subtle_curriculum: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesizes physically realistic 16-bit camera defects:
      - Faceted irregular micro-specks (1.2-5 px) with CIE L* contrast curriculum down to
        +0.05..+0.20 on dark surfaces, optical PSF, and subtle camera USM sharpening ring.
      - Long curved translucent/opaque hairs (0.9-3.0 px width, 10-95 px length, crossing ridges/edges).
      - Simultaneous optical bokeh defocus (sigma = 1.5..8.5 px) on surface + defects.
      - Realistic sensor shot/read noise.
    """
    h, w, _ = clean.shape
    dirty = clean.copy()
    bright_alpha = np.zeros((h, w), dtype=np.float32)
    dark_alpha = np.zeros((h, w), dtype=np.float32)
    hair_alpha = np.zeros((h, w), dtype=np.float32)

    lstar_map = srgb_to_cie_lstar01(dirty)

    for is_bright, count in ((True, n_bright), (False, n_dark)):
        for _ in range(count):
            cx = int(rng.integers(10, w - 10))
            cy = int(rng.integers(10, h - 10))
            if avoid_mask[cy, cx]:
                continue

            local_L = float(np.mean(lstar_map[max(0, cy - 2):min(h, cy + 3), max(0, cx - 2):min(w, cx + 3)]))
            is_bright_eff = True if (not is_bright and local_L < 0.14) else is_bright

            if defocus_sigma > 0.0:
                rx = float(rng.uniform(1.5, 4.8))
                ry = float(rng.uniform(1.3, 4.2))
                strength = float(rng.uniform(0.55, 0.96))
            elif rng.random() < 0.72:
                rx = float(rng.uniform(0.68, 2.35))
                ry = float(rng.uniform(0.62, 2.05))
                strength = float(rng.uniform(0.40, 0.95))
            else:
                rx = float(rng.uniform(2.3, 4.5))
                ry = float(rng.uniform(1.9, 3.8))
                strength = float(rng.uniform(0.32, 0.90))

            ang = math.radians(float(rng.uniform(0.0, 180.0)))
            pad = 16
            x0, y0 = max(0, cx - pad), max(0, cy - pad)
            x1, y1 = min(w, cx + pad), min(h, cy + pad)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx, dy = xx - cx, yy - cy
            ca, sa = math.cos(ang), math.sin(ang)
            u = dx * ca + dy * sa
            v = -dx * sa + dy * ca

            facet = 1.0 + 0.18 * math.sin(float(rng.uniform(0.0, 6.28))) * (u * v) / max(1.0, rx * ry)
            r2 = np.maximum(0.0, ((u / rx) ** 2 + (v / ry) ** 2) * np.clip(facet, 0.75, 1.28))
            alpha = np.exp(-1.45 * r2)
            if defocus_sigma == 0.0 and rng.random() < 0.30:
                alpha = cv2.GaussianBlur(alpha, (0, 0), float(rng.uniform(0.35, 0.80)))
            alpha = np.clip(alpha * strength, 0.0, 1.0)

            if is_bright_eff:
                if rng.random() < 0.35:
                    sh_a = np.exp(-1.1 * (((dx - 1.3) / (rx * 1.4 + 0.5)) ** 2 + ((dy - 1.3) / (ry * 1.4 + 0.5)) ** 2)) * 0.12
                    dirty[y0:y1, x0:x1] *= (1.0 - sh_a[..., None])

                if local_L < 0.35:
                    delta_L = float(rng.uniform(0.05, 0.22)) if rng.random() < (0.48 * subtle_curriculum) else float(rng.uniform(0.20, 0.50))
                else:
                    delta_L = float(rng.uniform(0.06, 0.22)) if rng.random() < (0.35 * subtle_curriculum) else float(rng.uniform(0.16, 0.45))
                target_srgb = _lstar_to_srgb_scalar(min(0.99, local_L + delta_L))
                tint = np.array([1.0, 0.99, 0.96], dtype=np.float32) * target_srgb

                if defocus_sigma == 0.0 and rng.random() < 0.35:
                    ring = np.maximum(0.0, cv2.GaussianBlur(alpha, (0, 0), 1.25) - alpha)
                    usm_drop = np.clip(ring * float(rng.uniform(0.06, 0.18)), 0.0, 0.10)
                    dirty[y0:y1, x0:x1] *= (1.0 - usm_drop[..., None])

                dirty[y0:y1, x0:x1] = dirty[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + tint[None, None, :] * alpha[..., None]
                bright_alpha[y0:y1, x0:x1] = np.maximum(bright_alpha[y0:y1, x0:x1], alpha)
            else:
                delta_L = float(rng.uniform(0.06, 0.38))
                target_srgb = _lstar_to_srgb_scalar(max(0.02, local_L - delta_L))
                tint = np.array([1.0, 0.98, 0.95], dtype=np.float32) * target_srgb
                dirty[y0:y1, x0:x1] = dirty[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + tint[None, None, :] * alpha[..., None]
                dark_alpha[y0:y1, x0:x1] = np.maximum(dark_alpha[y0:y1, x0:x1], alpha)

    # Long curved translucent/opaque hairs (0.9-3.0 px width, 10-95 px length, crossing ridges/edges)
    for _ in range(n_hair):
        p0 = np.array([rng.uniform(16, w - 16), rng.uniform(16, h - 16)], dtype=np.float32)
        if avoid_mask[int(p0[1]), int(p0[0])]:
            continue
        length = float(rng.uniform(14.0, 110.0))
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        p2 = np.clip(p0 + np.array([math.cos(theta), math.sin(theta)], dtype=np.float32) * length, 8, w - 9)
        perp = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float32)
        p1 = np.clip(0.5 * (p0 + p2) + perp * float(rng.uniform(-0.38, 0.38) * length), 8, w - 9)

        ts = np.linspace(0.0, 1.0, 96, dtype=np.float32)[:, None]
        pts = ((1 - ts) ** 2) * p0 + 2 * (1 - ts) * ts * p1 + (ts ** 2) * p2
        pts_int = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)

        hmask = np.zeros((h, w), dtype=np.float32)
        width_px = float(rng.uniform(0.9, 3.0))
        thick = max(1, int(round(width_px)))
        cv2.polylines(hmask, [pts_int], isClosed=False, color=1.0, thickness=thick, lineType=cv2.LINE_AA)
        if width_px < 1.35:
            hmask *= (width_px / 1.35)
        if defocus_sigma == 0.0 and rng.random() < 0.40:
            hmask = cv2.GaussianBlur(hmask, (0, 0), float(rng.uniform(0.30, 0.75)))
        alpha_scale = float(rng.uniform(0.32, 0.86) if defocus_sigma > 0.0 else rng.uniform(0.20, 0.78))
        alpha = np.clip(hmask * alpha_scale, 0.0, 1.0)
        local_L = float(lstar_map[int(p0[1]), int(p0[0])])
        if local_L < 0.45 or rng.random() < 0.55:
            hair_col = np.array([0.92, 0.91, 0.88], dtype=np.float32) * float(rng.uniform(0.65, 1.02))
        else:
            hair_col = np.array([0.10, 0.09, 0.08], dtype=np.float32) * float(rng.uniform(0.30, 1.15))
        dirty = dirty * (1.0 - alpha[..., None]) + np.clip(hair_col, 0.0, 1.0)[None, None, :] * alpha[..., None]
        hair_alpha = np.maximum(hair_alpha, alpha)

    if defocus_sigma > 0.0:
        dirty = cv2.GaussianBlur(dirty, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        bright_alpha = cv2.GaussianBlur(bright_alpha, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        dark_alpha = cv2.GaussianBlur(dark_alpha, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        hair_alpha = cv2.GaussianBlur(hair_alpha, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        thr_speck = max(0.032, 0.14 / (1.0 + 0.35 * defocus_sigma))
        thr_hair = max(0.025, 0.09 / (1.0 + 0.30 * defocus_sigma))
    else:
        thr_speck = 0.12
        thr_hair = 0.07

    if rng.random() < 0.65:
        noise_sigma = float(rng.uniform(0.0012, 0.0040))
        dirty = np.clip(dirty + rng.normal(0.0, noise_sigma, size=dirty.shape).astype(np.float32), 0.0, 1.0)

    bright_m = (bright_alpha > thr_speck).astype(np.float32)
    dark_m = (dark_alpha > thr_speck).astype(np.float32)
    hair_m = (hair_alpha > thr_hair).astype(np.float32)
    return np.clip(dirty, 0.0, 1.0), bright_m, dark_m, hair_m


# ---------------------------------------------------------------------------
# On-The-Fly Dual-Scale Training Dataset
# ---------------------------------------------------------------------------

def _infer_category_from_path(path: Path, cat_lookup: dict[str, str]) -> str:
    s = str(path)
    if s in cat_lookup:
        return cat_lookup[s]
    if path.name in cat_lookup:
        return cat_lookup[path.name]
    for part in path.parts[::-1]:
        low = part.lower()
        for known in (
            "hard_neg_fillets_text_bokeh",
            "hard_neg_wood",
            "fabric_leather_ceramic",
            "dark_glass_lcd",
            "glossy_plastic",
            "matte_plastic",
            "fdm_print",
            "metal",
        ):
            if known in low:
                return known
        if "wood" in low:
            return "hard_neg_wood"
        if "fdm" in low:
            return "fdm_print"
        if "glass" in low or "lcd" in low or "display" in low:
            return "dark_glass_lcd"
        if "metal" in low or "alumin" in low or "steel" in low:
            return "metal"
        if "gloss" in low or "acrylic" in low:
            return "glossy_plastic"
        if "fabric" in low or "leather" in low or "ceramic" in low:
            return "fabric_leather_ceramic"
    return "matte_plastic"


class OnTheFlyDustDataset(Dataset):
    """
    Infinite on-the-fly dual-scale (1.0x native + 0.5x context) realistic macro defect synthesizer
    over raw_clean/train/ (with optional read-only non-holdout real_fdm_dev patches in Stage 2).
    """

    def __init__(
        self,
        corpus_dir: Path,
        samples_per_epoch: int = 1280,
        finetune: bool = False,
        real_dev_dir: Path | None = None,
        real_dev_files: list[str] | None = None,
        seed: int = 42,
        subtle_curriculum: float = 1.0,
    ):
        self.corpus_dir = corpus_dir
        self.samples_per_epoch = samples_per_epoch
        self.finetune = finetune
        self.subtle_curriculum = subtle_curriculum
        self.epoch = 0
        self.seed = seed

        train_root = corpus_dir / "raw_clean" / "train"
        if not train_root.exists():
            raise RuntimeError(f"raw_clean/train not found at {train_root}")

        cat_lookup: dict[str, str] = {}
        for mf in (corpus_dir / "SOURCES_AND_LICENSES.json", corpus_dir / "raw_manifest.json", corpus_dir / "raw_clean" / "manifest.json"):
            if mf.exists():
                try:
                    data = json.loads(mf.read_text())
                    items = data.get("sources", data if isinstance(data, list) else [])
                    for it in items:
                        cat = it.get("category") or it.get("bucket")
                        if not cat:
                            continue
                        if it.get("file"):
                            cat_lookup[str((corpus_dir / it["file"]).resolve())] = cat
                            cat_lookup[Path(it["file"]).name] = cat
                        if it.get("train_file"):
                            cat_lookup[str((corpus_dir / it["train_file"]).resolve())] = cat
                            cat_lookup[Path(it["train_file"]).name] = cat
                except Exception:
                    pass

        self.sources: list[tuple[Path, str]] = []
        self.by_cat: dict[str, list[Path]] = {}
        for p in sorted(train_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                check_not_holdout(p)
                cat = _infer_category_from_path(p.resolve(), cat_lookup)
                self.sources.append((p, cat))
                self.by_cat.setdefault(cat, []).append(p)

        if not self.sources:
            raise RuntimeError(f"No training images found in {train_root}")

        # Optional read-only non-holdout real_fdm_dev images (loaded into RAM once)
        self.real_dev_patches: list[tuple[np.ndarray, np.ndarray]] = []
        self._img_cache: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()
        if real_dev_dir is not None and real_dev_dir.exists():
            if real_dev_files:
                dev_paths = sorted([real_dev_dir / fn for fn in real_dev_files if (real_dev_dir / fn).is_file()])
            else:
                dev_paths = sorted([p for p in real_dev_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
            init_rng = np.random.default_rng(seed + 17)
            for p in dev_paths:
                check_not_holdout(p)
                img = load_image_01(p)
                h, w, _ = img.shape
                found = 0
                for _ in range(48):
                    if found >= 5:
                        break
                    scale_mode = "0.5x" if init_rng.random() < 0.30 else "1.0x"
                    cs = 1024 if (scale_mode == "0.5x" and min(h, w) >= 1024) else 512
                    if h < cs or w < cs:
                        continue
                    y0 = int(init_rng.integers(0, h - cs + 1))
                    x0 = int(init_rng.integers(0, w - cs + 1))
                    cand = img[y0:y0 + cs, x0:x0 + cs]
                    if cs != 512:
                        cand = cv2.resize(cand, (512, 512), interpolation=cv2.INTER_AREA)
                    r, g, b = cand[..., 0], cand[..., 1], cand[..., 2]
                    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
                    wood = (r > g + 0.03) & (g > b + 0.03) & (r / np.maximum(b, 0.02) > 1.70) & (luma > 0.12) & (luma < 0.80)
                    wood = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)) > 0
                    med9 = cv2.medianBlur((np.clip(luma, 0.0, 1.0) * 255.0).astype(np.uint8), 9).astype(np.float32) / 255.0
                    outlier = np.abs(luma - med9) > 0.035
                    if (wood.mean() > 0.75 and outlier.mean() < 0.002) or (float(luma.std()) < 0.035 and outlier.mean() < 0.0005):
                        self.real_dev_patches.append((
                            np.clip(np.rint(cand * 255.0), 0, 255).astype(np.uint8),
                            wood.astype(np.uint8),
                        ))
                        found += 1
                del img
            print(f"[OnTheFlyDustDataset] Cached {len(self.real_dev_patches)} lightweight uint8 clean wood/bokeh patches from real_dev_dir.", flush=True)

        self.buckets = [
            "fdm_print",
            "matte_plastic",
            "glossy_plastic",
            "metal",
            "dark_glass_lcd",
            "fabric_leather_ceramic",
            "defocused",
            "hard_neg_wood",
            "hard_neg_fillets_text_bokeh",
        ]
        # Oversample hard-negatives, fdm_print, dark_glass_lcd, and defocused in Stage 2
        if finetune:
            self.bucket_probs = np.array([0.10, 0.14, 0.04, 0.18, 0.16, 0.12, 0.18, 0.03, 0.05], dtype=np.float64)
        else:
            self.bucket_probs = np.array([0.14, 0.11, 0.10, 0.11, 0.12, 0.08, 0.17, 0.08, 0.09], dtype=np.float64)
        self.bucket_probs /= self.bucket_probs.sum()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _pick_source_for_bucket(self, bucket: str, rng: np.random.Generator) -> tuple[Path, str]:
        if bucket == "defocused":
            pool = [c for c in ("fdm_print", "matte_plastic", "glossy_plastic", "metal", "dark_glass_lcd", "fabric_leather_ceramic") if c in self.by_cat]
            cat = str(rng.choice(pool)) if pool else str(rng.choice(list(self.by_cat.keys())))
        elif bucket in self.by_cat:
            cat = bucket
        else:
            pool = [c for c in ("matte_plastic", "metal", "glossy_plastic") if c in self.by_cat] or list(self.by_cat.keys())
            cat = str(rng.choice(pool))
        paths = self.by_cat[cat]
        return paths[int(rng.integers(0, len(paths)))], cat

    def _sample_real_dev_item(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float] | None:
        if not self.real_dev_patches:
            return None
        tile_u8, wood_u8 = self.real_dev_patches[int(rng.integers(0, len(self.real_dev_patches)))]
        tile = tile_u8.astype(np.float32) / 255.0
        wood = wood_u8 > 0
        scale_mode = "0.5x" if rng.random() < 0.30 else "1.0x"
        k = int(rng.integers(0, 4))
        if k:
            tile = np.rot90(tile, k).copy()
            wood = np.rot90(wood, k).copy()
        if rng.random() < 0.5:
            tile = np.fliplr(tile).copy()
            wood = np.fliplr(wood).copy()

        protect = wood.astype(np.float32)
        if wood.mean() > 0.5:
            dirty = tile
            bright_m = np.zeros((512, 512), dtype=np.float32)
            dark_m = np.zeros((512, 512), dtype=np.float32)
            hair_m = np.zeros((512, 512), dtype=np.float32)
            sw = 2.6
        else:
            dirty, bright_m, dark_m, hair_m = _inject_realistic_defects(
                tile,
                avoid_mask=np.zeros((512, 512), dtype=bool),
                rng=rng,
                n_bright=int(rng.integers(10, 22)),
                n_dark=int(rng.integers(6, 15)),
                n_hair=int(rng.integers(2, 6)),
                defocus_sigma=float(rng.uniform(1.6, 5.5)),
                scale_mode=scale_mode,
                subtle_curriculum=self.subtle_curriculum,
            )
            sw = 2.4

        feat6 = compute_6ch_features(dirty)
        target4 = np.stack([bright_m, dark_m, hair_m, protect], axis=0).astype(np.float32)
        return feat6, target4, sw

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        rng = np.random.default_rng(self.seed + self.epoch * 100003 + idx * 7919)

        if self.finetune and self.real_dev_patches and rng.random() < 0.06:
            res = self._sample_real_dev_item(rng)
            if res is not None:
                feat6, target4, sw = res
                return torch.from_numpy(feat6), torch.from_numpy(target4), sw

        bucket = str(rng.choice(self.buckets, p=self.bucket_probs))
        src_path, src_cat = self._pick_source_for_bucket(bucket, rng)
        with self._cache_lock:
            cached_u8 = self._img_cache.get(src_path)
            if cached_u8 is not None:
                self._img_cache.move_to_end(src_path)
        if cached_u8 is None:
            bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
            if bgr is not None:
                cached_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                cached_u8 = np.clip(np.rint(load_image_01(src_path) * 255.0), 0, 255).astype(np.uint8)
            with self._cache_lock:
                self._img_cache[src_path] = cached_u8
                if len(self._img_cache) > 6:
                    self._img_cache.popitem(last=False)
        raw_rgb = cached_u8.astype(np.float32) / 255.0

        scale_mode = "0.5x" if rng.random() < 0.35 else "1.0x"
        allow_rot = src_cat in ("fdm_print", "metal", "glossy_plastic")
        tile, _ = _sample_dual_scale_crop(raw_rgb, rng, allow_any_angle=allow_rot, scale_mode=scale_mode)

        is_defocused = (bucket == "defocused")
        defocus_sigma = float(rng.uniform(1.5, 8.5)) if is_defocused else 0.0
        eff_mat = src_cat if is_defocused else bucket

        protect_m = np.zeros((512, 512), dtype=np.float32)
        if eff_mat == "fdm_print":
            if rng.random() < 0.65 or src_cat != "fdm_print":
                tile, _ = _synthesize_fdm_substrate(tile, rng, scale_factor=0.65 if scale_mode == "0.5x" else 1.0)
        elif eff_mat == "glossy_plastic":
            tile = _synthesize_glossy_specular_sheen(tile, rng)
        elif eff_mat == "dark_glass_lcd":
            if rng.random() < 0.55:
                tile = np.clip(tile * float(rng.uniform(0.22, 0.62)), 0.01, 0.95)
            tile = _synthesize_glossy_specular_sheen(tile, rng)

        luma = 0.2126 * tile[..., 0] + 0.7152 * tile[..., 1] + 0.0722 * tile[..., 2]
        gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        grad = np.hypot(gx, gy)

        is_hard_neg = eff_mat.startswith("hard_neg_")
        pure_zero_defects = False

        if eff_mat == "hard_neg_wood":
            protect_m[:] = 1.0
            pure_zero_defects = True
        elif eff_mat == "hard_neg_fillets_text_bokeh":
            roll = float(rng.random())
            if roll < 0.30:
                tile, fp = _synthesize_concave_fillet_chamfer(tile, rng)
                protect_m = np.maximum(protect_m, np.maximum(fp, (grad > 0.14).astype(np.float32)))
                pure_zero_defects = True
            elif roll < 0.60:
                tile, dm = _render_synthetic_lcd_digits(tile, rng)
                protect_m = np.maximum(protect_m, dm.astype(np.float32))
                high = (grad > 0.08).astype(np.uint8)
                protect_m = np.maximum(protect_m, cv2.dilate(high, np.ones((9, 9), np.uint8)).astype(np.float32))
                pure_zero_defects = rng.random() < 0.65
            elif roll < 0.82:
                tile, gp = _synthesize_specular_glints(tile, rng)
                protect_m = np.maximum(protect_m, gp)
                pure_zero_defects = True
            else:
                tile, bp = _synthesize_smooth_bokeh_bg(tile, rng)
                protect_m = np.maximum(protect_m, bp)
                pure_zero_defects = True
        elif eff_mat == "fdm_print":
            protect_m = np.maximum(protect_m, (grad > 0.34).astype(np.float32))
            if rng.random() < 0.18:
                # Defect-free angled FDM hard negative
                pure_zero_defects = True
        elif eff_mat in ("dark_glass_lcd", "glossy_plastic", "matte_plastic", "metal"):
            if rng.random() < 0.38 and not is_defocused:
                tile, dm = _render_synthetic_lcd_digits(tile, rng)
                protect_m = np.maximum(protect_m, dm.astype(np.float32))
            if rng.random() < 0.25 and not is_defocused:
                tile, fillet_p = _synthesize_concave_fillet_chamfer(tile, rng)
                protect_m = np.maximum(protect_m, fillet_p)
            if eff_mat in ("glossy_plastic", "dark_glass_lcd", "metal") and rng.random() < 0.22 and not is_defocused:
                tile, gp = _synthesize_specular_glints(tile, rng)
                protect_m = np.maximum(protect_m, gp)
            protect_m = np.maximum(protect_m, (grad > 0.26).astype(np.float32))
            if rng.random() < 0.16 and not is_defocused:
                pure_zero_defects = True
        elif eff_mat == "fabric_leather_ceramic":
            protect_m = np.maximum(protect_m, np.where(grad > 0.07, 0.85, 0.20).astype(np.float32))
            if rng.random() < 0.16 and not is_defocused:
                pure_zero_defects = True

        if pure_zero_defects:
            n_bright = n_dark = n_hair = 0
        elif is_hard_neg:
            n_bright = int(rng.integers(3, 8))
            n_dark = int(rng.integers(2, 6))
            n_hair = int(rng.integers(1, 3))
        elif is_defocused:
            n_bright = int(rng.integers(8, 18))
            n_dark = int(rng.integers(7, 15))
            n_hair = int(rng.integers(2, 5))
        else:
            n_bright = int(rng.integers(12, 28))
            n_dark = int(rng.integers(10, 22))
            n_hair = int(rng.integers(2, 6))

        strict_avoid = protect_m > 0.65
        dirty, bright_m, dark_m, hair_m = _inject_realistic_defects(
            tile,
            avoid_mask=strict_avoid,
            rng=rng,
            n_bright=n_bright,
            n_dark=n_dark,
            n_hair=n_hair,
            defocus_sigma=defocus_sigma,
            scale_mode=scale_mode,
            subtle_curriculum=self.subtle_curriculum,
        )

        # Keep hairs crossing ridges clean when protect_m < 0.65; suppress defects inside strict protect
        if strict_avoid.any():
            bright_m = np.where(strict_avoid, 0.0, bright_m)
            dark_m = np.where(strict_avoid, 0.0, dark_m)
            hair_m = np.where(strict_avoid, 0.0, hair_m)

        feat6 = compute_6ch_features(dirty)
        target4 = np.stack([bright_m, dark_m, hair_m, protect_m], axis=0).astype(np.float32)

        if pure_zero_defects or is_hard_neg:
            sample_w = 2.8
        elif bucket in ("defocused", "metal", "dark_glass_lcd", "matte_plastic"):
            sample_w = 2.4
        elif bucket in ("fdm_print", "fabric_leather_ceramic"):
            sample_w = 1.9
        else:
            sample_w = 1.2

        return torch.from_numpy(feat6), torch.from_numpy(target4), sample_w


# ---------------------------------------------------------------------------
# Fixed Pre-Rendered Benchmark Dataset (v5_val_bench / v5_test_bench)
# ---------------------------------------------------------------------------

class PreRenderedBenchDataset(Dataset):
    """Loads pre-rendered 16-bit 512x512 benchmark tiles (index.json or *_img.png/*_mask.png)."""

    def __init__(self, split_dir: Path):
        self.split_dir = split_dir
        self.records: list[dict[str, Any]] = []
        index_path = split_dir / "index.json"
        if index_path.exists():
            self.records = json.loads(index_path.read_text())
        else:
            for img_p in sorted(split_dir.glob("*_img.png")):
                stem = img_p.name[:-8]
                mask_p = split_dir / f"{stem}_mask.png"
                if not mask_p.exists():
                    continue
                aux_p = split_dir / f"{stem}_aux.png"
                parts = stem.split("_")
                bucket = "_".join(parts[2:]) if len(parts) > 2 else "unknown"
                self.records.append({
                    "stem": stem,
                    "image": img_p.name,
                    "mask": mask_p.name,
                    "aux": aux_p.name if aux_p.exists() else None,
                    "category": bucket,
                })
        if not self.records:
            raise RuntimeError(f"No benchmark tiles found in {split_dir}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        rec = self.records[idx]
        rgb01 = load_image_01(self.split_dir / rec["image"])
        mask_u8 = np.asarray(Image.open(self.split_dir / rec["mask"]).convert("RGBA"), dtype=np.uint8)
        mask = mask_u8.astype(np.float32) / 255.0

        aux_name = rec.get("aux")
        if aux_name and (self.split_dir / aux_name).exists():
            aux01 = load_image_01(self.split_dir / aux_name)
            feat6 = np.concatenate([np.transpose(rgb01, (2, 0, 1)), np.transpose(aux01, (2, 0, 1))], axis=0).astype(np.float32)
        else:
            feat6 = compute_6ch_features(rgb01)
        target4 = np.transpose(mask, (2, 0, 1)).astype(np.float32)
        cat = str(rec.get("bucket") or rec.get("category") or "unknown")
        return torch.from_numpy(feat6), torch.from_numpy(target4), cat


# ---------------------------------------------------------------------------
# Loss & Exact Hysteresis Evaluation
# ---------------------------------------------------------------------------

def focal_tversky_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor,
    alpha_fp_def: float = 0.55,
    beta_fn_def: float = 0.45,
    pos_scale: float = 1.0,
    prot_supp_w: float = 1.05,
    small_speck_w: float = 3.0,
    calibrate_logits: bool = False,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    p = torch.clamp(probs, 1e-5, 1.0 - 1e-5)

    # Boost 1.2-5px small-speck positives so large bokeh/hairs don't drown them out
    speck_gt = targets[:, :2]
    local_sum = F.avg_pool2d(speck_gt, kernel_size=11, stride=1, padding=5) * 121.0
    is_small_speck = (speck_gt > 0.5) & (local_sum <= 49.0)
    small_speck_boost = torch.where(is_small_speck, small_speck_w, 1.0)
    pos_boost = torch.cat([small_speck_boost, torch.ones_like(targets[:, 2:4])], dim=1)

    if calibrate_logits:
        pos_w = torch.tensor([6.0 * pos_scale, 6.8 * pos_scale, 4.8 * pos_scale, 1.15], device=logits.device).view(1, 4, 1, 1)
        bce_targets = targets * 0.96 + 0.02
    else:
        pos_w = torch.tensor([8.5 * pos_scale, 9.5 * pos_scale, 6.0 * pos_scale, 1.6], device=logits.device).view(1, 4, 1, 1)
        bce_targets = targets
    ch_w = torch.tensor([1.30, 1.35, 1.15, 1.20], device=logits.device).view(1, 4, 1, 1)

    bce_raw = F.binary_cross_entropy_with_logits(logits, bce_targets, reduction="none")
    bce_w = torch.where(targets > 0.5, pos_w * pos_boost, torch.ones_like(pos_w))
    pt = torch.where(targets > 0.5, p, 1.0 - p)
    focal = ((1.0 - pt) ** 1.5) * bce_raw * bce_w

    sw_norm = torch.clamp(sample_weights / 1.8, 0.8, 1.6).view(-1, 1, 1, 1)
    focal_main = (focal * ch_w * sw_norm).mean()

    tp = (p * targets * sw_norm).sum(dim=(0, 2, 3))
    fp = (p * (1.0 - targets) * sw_norm).sum(dim=(0, 2, 3))
    fn = ((1.0 - p) * targets * sw_norm).sum(dim=(0, 2, 3))
    tv_def = (tp[:3] + 1.0) / (tp[:3] + alpha_fp_def * fp[:3] + beta_fn_def * fn[:3] + 1.0)
    alpha_prot, beta_prot = (0.58, 0.42) if calibrate_logits else (0.52, 0.48)
    tv_prot = (tp[3:4] + 1.0) / (tp[3:4] + alpha_prot * fp[3:4] + beta_prot * fn[3:4] + 1.0)
    tversky_loss = ((1.0 - tv_def).sum() + 1.15 * (1.0 - tv_prot).sum()) / 4.15

    # Union defect Tversky so pixel union F1 directly optimizes cleanly
    sw_u = sw_norm[:, 0]
    p_union = p[:, :3].max(dim=1).values
    t_union = (targets[:, :3].max(dim=1).values > 0.5).float()
    tp_u = (p_union * t_union * sw_u).sum()
    fp_u = (p_union * (1.0 - t_union) * sw_u).sum()
    fn_u = ((1.0 - p_union) * t_union * sw_u).sum()
    tv_union = 1.0 - (tp_u + 1.0) / (tp_u + alpha_fp_def * fp_u + beta_fn_def * fn_u + 1.0)

    # Dedicated Tversky for tiny 1.2-4px specks so large hairs don't drown out ObjR
    p_dust = p[:, :2].max(dim=1).values
    t_small = is_small_speck.any(dim=1).float()
    t_dust_any = (targets[:, :2].max(dim=1).values > 0.5).float()
    tp_s = (p_dust * t_small).sum()
    fp_s = (p_dust * (1.0 - t_dust_any)).sum()
    fn_s = ((1.0 - p_dust) * t_small).sum()
    tv_small = 1.0 - (tp_s + 1.0) / (tp_s + 0.46 * fp_s + 0.54 * fn_s + 1.0)

    prot_mask = (targets[:, 3:4] > 0.5).float() * (targets[:, :3].max(dim=1, keepdim=True).values < 0.1).float()
    prot_suppression = prot_supp_w * (p[:, :3] * prot_mask).mean()

    return 1.25 * focal_main + 1.15 * tversky_loss + 0.75 * tv_union + 0.55 * tv_small + prot_suppression


def hysteresis_extract_mask(
    probs_4hw: np.ndarray,
    seed_thr: float = 0.45,
    grow_thr: float = 0.25,
    pixel_protect_gate: float = 0.62,
    comp_protect_mean_gate: float = 0.52,
    min_area: int = 2,
) -> np.ndarray:
    """
    Exact DustSegANEDetector hysteresis extraction (vectorized O(N)):
      seed=0.45, grow=0.25, 8-connected components, protectFeature gating.
    """
    p_def = np.maximum(np.maximum(probs_4hw[0], probs_4hw[1]), probs_4hw[2])
    p_prot = probs_4hw[3]

    allowed = p_prot < pixel_protect_gate
    grow_mask = (p_def >= grow_thr) & allowed
    seed_mask = (p_def >= seed_thr) & allowed

    if not seed_mask.any():
        return np.zeros(p_def.shape, dtype=bool)

    num_cc, labels = cv2.connectedComponents(grow_mask.astype(np.uint8), connectivity=8)
    flat_lbl = labels.ravel()
    areas = np.bincount(flat_lbl, minlength=num_cc)
    prot_sums = np.bincount(flat_lbl, weights=p_prot.ravel(), minlength=num_cc)
    has_seed = np.bincount(labels[seed_mask], minlength=num_cc) > 0
    keep = has_seed & (areas >= min_area) & ((prot_sums / np.maximum(1, areas)) < comp_protect_mean_gate)
    keep[0] = False
    return keep[labels]


def evaluate_val_hysteresis(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    seed_thr: float = 0.45,
    grow_thr: float = 0.25,
) -> dict[str, Any]:
    model.eval()
    tp_px = fp_px = fn_px = 0
    tp_ch = np.zeros(4, dtype=np.float64)
    fp_ch = np.zeros(4, dtype=np.float64)
    fn_ch = np.zeros(4, dtype=np.float64)

    gt_objs = gt_hits = pr_objs = pr_hits = pr_fp = 0
    hard_neg_fp_px = hard_neg_total_px = 0
    wood_fp_px = wood_total_px = 0

    with torch.no_grad():
        for x, y, cats in loader:
            x = x.to(device)
            probs = model(x).cpu().numpy()
            gt_np = (y.numpy() > 0.5)

            for b in range(probs.shape[0]):
                pred_union = hysteresis_extract_mask(probs[b], seed_thr=seed_thr, grow_thr=grow_thr)
                gt_union = gt_np[b, :3].any(axis=0)

                tp_px += int(np.sum(pred_union & gt_union))
                fp_px += int(np.sum(pred_union & (~gt_union)))
                fn_px += int(np.sum((~pred_union) & gt_union))

                num_gt, gt_lbl = cv2.connectedComponents(gt_union.astype(np.uint8), connectivity=8)
                num_pr, pr_lbl = cv2.connectedComponents(pred_union.astype(np.uint8), connectivity=8)
                gt_objs += max(0, num_gt - 1)
                pr_objs += max(0, num_pr - 1)
                if num_gt > 1 and pred_union.any():
                    gt_hits += int(np.sum(np.bincount(gt_lbl[pred_union], minlength=num_gt)[1:] > 0))
                if num_pr > 1:
                    hits_b = int(np.sum(np.bincount(pr_lbl[gt_union], minlength=num_pr)[1:] > 0)) if gt_union.any() else 0
                    pr_hits += hits_b
                    pr_fp += max(0, (num_pr - 1) - hits_b)

                pred_bin = probs[b] > 0.5
                for c in range(4):
                    tp_ch[c] += np.logical_and(pred_bin[c], gt_np[b, c]).sum()
                    fp_ch[c] += np.logical_and(pred_bin[c], ~gt_np[b, c]).sum()
                    fn_ch[c] += np.logical_and(~pred_bin[c], gt_np[b, c]).sum()

                cat = cats[b]
                if (not gt_union.any()) and (gt_np[b, 3].mean() > 0.20 or "hard_neg" in cat):
                    hard_neg_fp_px += int(pred_union.sum())
                    hard_neg_total_px += int(512 * 512)
                    if "wood" in cat:
                        wood_fp_px += int(pred_union.sum())
                        wood_total_px += int(512 * 512)

    pix_prec = tp_px / max(1, tp_px + fp_px)
    pix_rec = tp_px / max(1, tp_px + fn_px)
    pix_f1 = 2.0 * pix_prec * pix_rec / max(1e-8, pix_prec + pix_rec)
    obj_prec = pr_hits / max(1, pr_objs)
    obj_rec = gt_hits / max(1, gt_objs)

    ch_metrics = {}
    for c, name in enumerate(CHANNEL_NAMES):
        p_c = float(tp_ch[c] / max(1.0, tp_ch[c] + fp_ch[c]))
        r_c = float(tp_ch[c] / max(1.0, tp_ch[c] + fn_ch[c]))
        f_c = float(2 * p_c * r_c / max(1e-8, p_c + r_c))
        ch_metrics[name] = {"precision": round(p_c, 4), "recall": round(r_c, 4), "f1": round(f_c, 4)}

    return {
        "obj_precision": round(float(obj_prec), 4),
        "obj_recall": round(float(obj_rec), 4),
        "obj_fp": int(pr_fp),
        "gt_objs": int(gt_objs),
        "pred_objs": int(pr_objs),
        "pixel_precision": round(float(pix_prec), 4),
        "pixel_recall": round(float(pix_rec), 4),
        "pixel_f1": round(float(pix_f1), 4),
        "hard_neg_fp_px": int(hard_neg_fp_px),
        "hard_neg_fp_rate": round(float(hard_neg_fp_px / max(1, hard_neg_total_px)), 6),
        "wood_fp_px": int(wood_fp_px),
        "channels": ch_metrics,
    }


def passes_quality_gate(m: dict[str, Any]) -> bool:
    return (
        m["obj_precision"] >= 0.78
        and m["obj_recall"] >= 0.68
        and m["pixel_f1"] >= 0.58
    )


# ---------------------------------------------------------------------------
# Training Stages
# ---------------------------------------------------------------------------

def _iter_prefetched_batches(dataset: OnTheFlyDustDataset, batch_size: int, num_threads: int = 4):
    """
    Yields (x, y, sw) batches using an in-process ThreadPoolExecutor (zero macOS spawn/IPC overhead,
    since OpenCV/NumPy release the GIL).
    """
    n = len(dataset)
    indices = np.random.permutation(n).tolist()
    if num_threads <= 1:
        for start in range(0, n, batch_size):
            batch_idx = indices[start:start + batch_size]
            items = [dataset[i] for i in batch_idx]
            xs = torch.stack([it[0] for it in items], dim=0)
            ys = torch.stack([it[1] for it in items], dim=0)
            sws = torch.tensor([it[2] for it in items], dtype=torch.float32)
            yield xs, ys, sws
        return

    def _make_batch(batch_idx: list[int]):
        items = [dataset[i] for i in batch_idx]
        xs = torch.stack([it[0] for it in items], dim=0)
        ys = torch.stack([it[1] for it in items], dim=0)
        sws = torch.tensor([it[2] for it in items], dtype=torch.float32)
        return xs, ys, sws

    batches = [indices[start:start + batch_size] for start in range(0, n, batch_size)]
    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futs = []
        # Keep up to 4 batches prefetched ahead of MPS
        it_b = iter(batches)
        for _ in range(min(4, len(batches))):
            futs.append(pool.submit(_make_batch, next(it_b)))
        while futs:
            fut = futs.pop(0)
            try:
                futs.append(pool.submit(_make_batch, next(it_b)))
            except StopIteration:
                pass
            yield fut.result()


def _run_stage(
    model: DustSegResNet34UNet,
    train_ds: OnTheFlyDustDataset,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    checkpoint_path: Path,
    loss_cfg: dict[str, float],
    stage_label: str,
    num_workers: int = 0,
    grad_accum: int = 2,
    start_epoch: int = 1,
    end_epoch: int | None = None,
    resume_latest: bool = False,
    enc_lr_mult: float = 0.45,
) -> tuple[dict[str, Any], float]:
    enc_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("enc_conv1", "enc_bn1", "layer1", "layer2", "layer3", "layer4")):
            enc_params.append(p)
        else:
            head_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": lr * enc_lr_mult},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    best_score = -1e9
    best_metrics: dict[str, Any] = {}
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_path.with_name(checkpoint_path.stem + f"_{stage_label.lower()}_latest.pt")

    if resume_latest:
        if latest_path.exists():
            lckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
            model.load_state_dict(lckpt["model"])
            opt.load_state_dict(lckpt["opt"])
            sched.load_state_dict(lckpt["sched"])
            sched.T_max = max(1, epochs)
            start_epoch = int(lckpt["epoch"]) + 1
            best_score = float(lckpt.get("best_score", -1e9))
            best_metrics = lckpt.get("best_metrics", {})
            print(f"[{stage_label}] Resumed from {latest_path} at epoch {start_epoch} (best_score={best_score:.4f})", flush=True)
        elif checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            ep_done = int(ckpt.get("epoch", 0))
            for _ in range(ep_done):
                sched.step()
            start_epoch = ep_done + 1
            best_metrics = ckpt.get("val_metrics", {})
            if best_metrics:
                gate_bonus = 0.5 if passes_quality_gate(best_metrics) else 0.0
                best_score = (
                    gate_bonus
                    + 0.40 * best_metrics["obj_precision"]
                    + 0.35 * best_metrics["obj_recall"]
                    + 0.45 * best_metrics["pixel_f1"]
                    + 0.15 * best_metrics["channels"]["protectFeature"]["f1"]
                    - 10.0 * best_metrics["hard_neg_fp_rate"]
                )
            print(f"[{stage_label}] Resumed from {checkpoint_path} (ep {ep_done}) -> starting epoch {start_epoch}", flush=True)

    stop_ep = min(epochs, end_epoch) if end_epoch is not None else epochs
    accum = max(1, grad_accum)
    for ep in range(start_epoch, stop_ep + 1):
        train_ds.set_epoch(ep)
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0
        opt.zero_grad(set_to_none=True)

        batches = list(_iter_prefetched_batches(train_ds, batch_size=batch_size, num_threads=max(0, num_workers))) if False else _iter_prefetched_batches(train_ds, batch_size=batch_size, num_threads=max(0, num_workers))
        for b_idx, (x, y, sw_t) in enumerate(batches, start=1):
            x = x.to(device)
            y = y.to(device)
            sw_t = sw_t.to(device, dtype=torch.float32)
            logits = model.forward_logits(x)
            loss = focal_tversky_loss(
                logits,
                y,
                sw_t,
                alpha_fp_def=loss_cfg["alpha_fp_def"],
                beta_fn_def=loss_cfg["beta_fn_def"],
                pos_scale=loss_cfg["pos_scale"],
                prot_supp_w=loss_cfg["prot_supp_w"],
                small_speck_w=loss_cfg["small_speck_w"],
                calibrate_logits=bool(loss_cfg.get("calibrate_logits", False)),
            )
            (loss / float(accum)).backward()
            running_loss += float(loss.item())
            steps += 1
            if (b_idx % accum == 0) or (steps * batch_size >= len(train_ds)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if steps % 15 == 0:
                print(f"  [{stage_label}] Ep {ep:02d} step {steps} ({time.perf_counter()-t0:.1f}s) loss={running_loss/steps:.4f}", flush=True)
        sched.step()
        if device.type == "mps":
            torch.mps.empty_cache()
        time.sleep(0.5)

        val_m = evaluate_val_hysteresis(model, val_loader, device)
        if device.type == "mps":
            torch.mps.empty_cache()
        time.sleep(0.5)
        dt = time.perf_counter() - t0
        gate_bonus = 0.5 if passes_quality_gate(val_m) else 0.0
        score = (
            gate_bonus
            + 0.40 * val_m["obj_precision"]
            + 0.35 * val_m["obj_recall"]
            + 0.45 * val_m["pixel_f1"]
            + 0.15 * val_m["channels"]["protectFeature"]["f1"]
            - 10.0 * val_m["hard_neg_fp_rate"]
        )
        print(
            f"[{stage_label}] Ep {ep:02d}/{epochs} ({dt:.1f}s) | loss={running_loss/max(1,steps):.4f} | "
            f"ObjP={val_m['obj_precision']:.4f} ObjR={val_m['obj_recall']:.4f} PixF1={val_m['pixel_f1']:.4f} "
            f"ObjFP={val_m['obj_fp']} hardNegFP_px={val_m['hard_neg_fp_px']} woodFP_px={val_m['wood_fp_px']} "
            f"(B={val_m['channels']['brightDust']['f1']:.3f}, D={val_m['channels']['darkDust']['f1']:.3f}, "
            f"H={val_m['channels']['hair']['f1']:.3f}, P={val_m['channels']['protectFeature']['f1']:.3f})",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_metrics = val_m
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": ep,
                    "stage": stage_label,
                    "val_metrics": val_m,
                    "version": "0.5.0",
                },
                checkpoint_path,
            )
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep,
                "best_score": best_score,
                "best_metrics": best_metrics,
            },
            latest_path,
        )

    return best_metrics, best_score


def train_pipeline(
    corpus_dir: Path,
    checkpoint_path: Path,
    stage1_epochs: int = 14,
    stage2_epochs: int = 5,
    batch_size: int = 4,
    grad_accum: int = 2,
    samples_per_epoch: int = 480,
    lr: float = 1.0e-3,
    device_req: str = "auto",
    real_dev_dir: Path | None = None,
    real_dev_files: list[str] | None = None,
    num_workers: int = 0,
    resume_only_stage2: bool = False,
    resume_stage1: bool = False,
    stage1_end_epoch: int | None = None,
    resume_recall_polish: bool = False,
    resume_stage6_unlock: bool = False,
    init_checkpoint: Path | None = None,
) -> dict[str, Any]:
    device = pick_device(device_req)
    print(f"DustSegResNet34UNet v0.5.0 training on device={device}, batch_size={batch_size}, grad_accum={grad_accum}, samples/ep={samples_per_epoch}, num_workers={num_workers}", flush=True)

    val_ds = PreRenderedBenchDataset(corpus_dir / "v5_val_bench")
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = DustSegResNet34UNet(pretrained=True).to(device)

    src_ckpt_path = init_checkpoint if (init_checkpoint is not None and init_checkpoint.exists()) else checkpoint_path
    if resume_stage6_unlock and src_ckpt_path.exists():
        ckpt = torch.load(src_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        best_init = evaluate_val_hysteresis(model, val_loader, device)
        print(f"Loaded checkpoint for Stage 6 unlocked encoder polish {src_ckpt_path}: {best_init}", flush=True)
        ds_s6 = OnTheFlyDustDataset(
            corpus_dir=corpus_dir,
            samples_per_epoch=samples_per_epoch,
            finetune=True,
            real_dev_dir=real_dev_dir,
            real_dev_files=real_dev_files,
            seed=4096,
            subtle_curriculum=1.35,
        )
        loss_s6 = {
            "alpha_fp_def": 0.48,
            "beta_fn_def": 0.52,
            "pos_scale": 1.10,
            "prot_supp_w": 1.70,
            "small_speck_w": 2.6,
            "calibrate_logits": 1.0,
        }
        best_s6, _ = _run_stage(
            model, ds_s6, val_loader, device, stage2_epochs, batch_size, lr, checkpoint_path, loss_s6, "Stage6Unlock",
            num_workers=num_workers, grad_accum=grad_accum, enc_lr_mult=0.90,
        )
        metrics_out = checkpoint_path.with_suffix(".val_metrics.json")
        metrics_out.write_text(json.dumps(best_s6, indent=2))
        print(f"Final best checkpoint -> {checkpoint_path} | v5_val_bench={best_s6}", flush=True)
        if not passes_quality_gate(best_s6):
            print(
                f"WARNING: Stage6Unlock best on v5_val_bench below strict gate (ObjPrec>=0.78, ObjRec>=0.68, PixF1>=0.58): {best_s6}",
                flush=True,
            )
        return best_s6

    if resume_recall_polish and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        best_s1 = evaluate_val_hysteresis(model, val_loader, device)
        print(f"Loaded checkpoint for recall+precision polish {checkpoint_path}: {best_s1}", flush=True)
        ds_polish = OnTheFlyDustDataset(
            corpus_dir=corpus_dir,
            samples_per_epoch=samples_per_epoch,
            finetune=True,
            real_dev_dir=real_dev_dir,
            real_dev_files=real_dev_files,
            seed=2026,
            subtle_curriculum=1.35,
        )
        loss_polish = {
            "alpha_fp_def": 0.46,
            "beta_fn_def": 0.54,
            "pos_scale": 1.30,
            "prot_supp_w": 1.50,
            "small_speck_w": 4.2,
        }
        best_s2, _ = _run_stage(
            model, ds_polish, val_loader, device, stage2_epochs, batch_size, lr, checkpoint_path, loss_polish, "Stage4Polish",
            num_workers=num_workers, grad_accum=grad_accum,
        )
        metrics_out = checkpoint_path.with_suffix(".val_metrics.json")
        metrics_out.write_text(json.dumps(best_s2, indent=2))
        print(f"Final best checkpoint -> {checkpoint_path} | v5_val_bench={best_s2}", flush=True)
        if not passes_quality_gate(best_s2):
            raise RuntimeError(
                f"Quality gate FAILED on v5_val_bench (need ObjPrec>=0.78, ObjRec>=0.68, PixF1>=0.58): {best_s2}"
            )
        return best_s2

    if resume_only_stage2 and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        best_s1 = evaluate_val_hysteresis(model, val_loader, device)
        print(f"Loaded Stage 1 checkpoint {checkpoint_path}: {best_s1}", flush=True)
    else:
        ds_s1 = OnTheFlyDustDataset(
            corpus_dir=corpus_dir,
            samples_per_epoch=samples_per_epoch,
            finetune=False,
            real_dev_dir=None,
            seed=42,
            subtle_curriculum=1.0,
        )
        loss_s1 = {
            "alpha_fp_def": 0.55,
            "beta_fn_def": 0.45,
            "pos_scale": 1.0,
            "prot_supp_w": 1.05,
            "small_speck_w": 3.0,
        }
        best_s1, _ = _run_stage(
            model, ds_s1, val_loader, device, stage1_epochs, batch_size, lr, checkpoint_path, loss_s1, "Stage1",
            num_workers=num_workers, grad_accum=grad_accum, end_epoch=stage1_end_epoch, resume_latest=resume_stage1,
        )
        if stage1_end_epoch is not None and stage1_end_epoch < stage1_epochs:
            print(f"Paused Stage1 after epoch {stage1_end_epoch}/{stage1_epochs}; checkpoint saved at {checkpoint_path}.", flush=True)
            return best_s1
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])

    # Stage 2: Hard-example fine-tune + automatic loss/class balance tuning if Stage 1 missed gate
    loss_s2 = {
        "alpha_fp_def": 0.50,
        "beta_fn_def": 0.50,
        "pos_scale": 1.15,
        "prot_supp_w": 1.40,
        "small_speck_w": 3.2,
    }
    if best_s1["obj_precision"] < 0.78:
        print(f"Stage 1 ObjPrec={best_s1['obj_precision']:.4f} < 0.78 -> boosting FP & protect penalty in Stage 2.", flush=True)
        loss_s2["alpha_fp_def"] = 0.60
        loss_s2["beta_fn_def"] = 0.40
        loss_s2["prot_supp_w"] = 1.75
    if best_s1["obj_recall"] < 0.68:
        print(f"Stage 1 ObjRec={best_s1['obj_recall']:.4f} < 0.68 -> boosting FN & small-speck weights in Stage 2.", flush=True)
        loss_s2["beta_fn_def"] = max(loss_s2["beta_fn_def"], 0.54)
        loss_s2["alpha_fp_def"] = 1.0 - loss_s2["beta_fn_def"]
        loss_s2["pos_scale"] = 1.25
        loss_s2["small_speck_w"] = 3.6
    if best_s1["pixel_f1"] < 0.58 and best_s1["obj_precision"] >= 0.78 and best_s1["obj_recall"] >= 0.68:
        print(f"Stage 1 PixF1={best_s1['pixel_f1']:.4f} < 0.58 -> tightening balanced Tversky in Stage 2.", flush=True)
        loss_s2["alpha_fp_def"] = 0.50
        loss_s2["beta_fn_def"] = 0.50

    if stage2_epochs > 0:
        ds_s2 = OnTheFlyDustDataset(
            corpus_dir=corpus_dir,
            samples_per_epoch=max(360, samples_per_epoch),
            finetune=True,
            real_dev_dir=real_dev_dir,
            real_dev_files=real_dev_files,
            seed=1337,
            subtle_curriculum=1.15,
        )
        best_s2, _ = _run_stage(
            model, ds_s2, val_loader, device, stage2_epochs, batch_size, lr * 0.35, checkpoint_path, loss_s2, "Stage2", num_workers=num_workers, grad_accum=grad_accum
        )
    else:
        ds_s2 = None
        best_s2 = best_s1

    # Automatic Stage 3 targeted polish if gate is still short
    if (not passes_quality_gate(best_s2)) and ds_s2 is not None:
        print(f"Stage 2 did not yet meet gate ({best_s2}); running Stage 3 targeted polish...", flush=True)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        loss_s3 = dict(loss_s2)
        if best_s2["obj_precision"] < 0.78:
            loss_s3["alpha_fp_def"] = min(0.74, loss_s2["alpha_fp_def"] + 0.12)
            loss_s3["beta_fn_def"] = 1.0 - loss_s3["alpha_fp_def"]
            loss_s3["prot_supp_w"] += 0.5
        elif best_s2["obj_recall"] < 0.68:
            loss_s3["beta_fn_def"] = min(0.72, loss_s2["beta_fn_def"] + 0.12)
            loss_s3["alpha_fp_def"] = 1.0 - loss_s3["beta_fn_def"]
            loss_s3["pos_scale"] *= 1.2
        best_s2, _ = _run_stage(
            model, ds_s2, val_loader, device, 4, batch_size, lr * 0.18, checkpoint_path, loss_s3, "Stage3", num_workers=num_workers, grad_accum=grad_accum
        )

    metrics_out = checkpoint_path.with_suffix(".val_metrics.json")
    metrics_out.write_text(json.dumps(best_s2, indent=2))
    print(f"Final best checkpoint -> {checkpoint_path} | v5_val_bench={best_s2}", flush=True)

    if not passes_quality_gate(best_s2):
        raise RuntimeError(
            f"Quality gate FAILED on v5_val_bench (need ObjPrec>=0.78, ObjRec>=0.68, PixF1>=0.58): {best_s2}"
        )
    return best_s2


# ---------------------------------------------------------------------------
# Core ML Float16 Export & Swift MLComputePlan Verification
# ---------------------------------------------------------------------------

def export_and_verify_coreml(
    checkpoint_path: Path | None,
    models_dir: Path,
    build_models_dir: Path,
    dummy_test: bool = False,
) -> dict[str, Any]:
    model = DustSegResNet34UNet(pretrained=(checkpoint_path is None)).eval()
    if checkpoint_path is not None and not dummy_test:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])

    example = torch.randn(1, 6, 512, 512)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input", shape=(1, 6, 512, 512), dtype=np.float16)],
        outputs=[ct.TensorType(name="probabilities", dtype=np.float16)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    mlmodel.author = "DustGone v0.5.0"
    mlmodel.short_description = (
        "Pretrained ResNet34-UNet + Full-Res 512x512 Detail Stem [1,6,512,512] FP16 ANE "
        "model predicting [brightDust, darkDust, hair, protectFeature]."
    )

    if dummy_test:
        with tempfile.TemporaryDirectory() as td:
            pkg_tmp = Path(td) / "DustSegANE.mlpackage"
            mlmodel.save(str(pkg_tmp))
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg_tmp), td], check=True)
            return _run_swift_mlcomputeplan(Path(td) / "DustSegANE.mlmodelc")

    build_models_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = build_models_dir / "DustSegANE.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    mlmodel.save(str(pkg_path))
    write_dir_sha256_manifest(pkg_path, build_models_dir / "DustSegANE.mlpackage.sha256")

    dest_mc = models_dir / "DustSegANE.mlmodelc"
    if dest_mc.exists():
        shutil.rmtree(dest_mc)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg_path), str(models_dir)], check=True)
    plan_info = _run_swift_mlcomputeplan(dest_mc)
    write_dir_sha256_manifest(dest_mc, models_dir / "DustSegANE.mlmodelc.sha256")

    print(f"Compiled {dest_mc} | MLComputePlan={plan_info}", flush=True)
    if plan_info["aneComputePct"] < 93.0:
        raise RuntimeError(f"ANE compute % below 93%: {plan_info}")
    if plan_info["tileLatencyMs"] > 25.0:
        raise RuntimeError(f"ANE tile latency above 25 ms/tile: {plan_info}")
    return plan_info


def _run_swift_mlcomputeplan(mlmodelc_path: Path) -> dict[str, Any]:
    swift_src = f'''
import Foundation
import CoreML

@main
struct VerifyDustSegV3 {{
    static func main() async throws {{
        let url = URL(fileURLWithPath: "{mlmodelc_path}", isDirectory: true)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
        var totalOps = 0
        var computeOps = 0
        var aneOps = 0
        var gpuOps = 0
        var cpuOps = 0
        if case .program(let p) = plan.modelStructure, let fn = p.functions["main"] {{
            for op in fn.block.operations {{
                totalOps += 1
                if let u = plan.deviceUsage(for: op) {{
                    computeOps += 1
                    let s = String(describing: u.preferred)
                    if s.contains("NeuralEngine") {{ aneOps += 1 }}
                    else if s.contains("GPU") {{ gpuOps += 1 }}
                    else {{ cpuOps += 1 }}
                }}
            }}
        }}
        let model = try MLModel(contentsOf: url, configuration: cfg)
        let arr = try MLMultiArray(shape: [1, 6, 512, 512], dataType: .float16)
        let fp = try MLDictionaryFeatureProvider(dictionary: ["input": arr])
        _ = try await model.prediction(from: fp)
        let t0 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<25 {{
            _ = try await model.prediction(from: fp)
        }}
        let t1 = CFAbsoluteTimeGetCurrent()
        let ms = (t1 - t0) * 1000.0 / 25.0
        let anePct = Double(aneOps) * 100.0 / Double(max(1, computeOps))
        let out: [String: Any] = [
            "totalOps": totalOps,
            "computeOps": computeOps,
            "aneOps": aneOps,
            "gpuOps": gpuOps,
            "cpuOps": cpuOps,
            "aneComputePct": (anePct * 10.0).rounded() / 10.0,
            "tileLatencyMs": (ms * 100.0).rounded() / 100.0,
        ]
        let data = try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys])
        print(String(data: data, encoding: .utf8)!)
    }}
}}
'''
    with tempfile.TemporaryDirectory() as td:
        sw = Path(td) / "verify.swift"
        sb = Path(td) / "verify_bin"
        sw.write_text(swift_src)
        subprocess.run(["swiftc", "-parse-as-library", str(sw), "-o", str(sb)], check=True)
        res = subprocess.run([str(sb)], check=True, capture_output=True, text=True)
        line = [ln for ln in res.stdout.strip().splitlines() if ln.startswith("{")][-1]
        return json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="DustGone v0.5.0 Pretrained ResNet34-UNet Trainer & Core ML Exporter")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--export-coreml", action="store_true")
    parser.add_argument("--verify-arch-ane", action="store_true", help="Export untrained model to temp dir and verify ANE % and ms/tile")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--real-dev-dir", type=Path, default=None, help="Optional read-only non-holdout real_fdm_dev dir for Stage 2")
    parser.add_argument("--real-dev-files", default="", help="Optional comma-separated non-holdout dev filenames")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--build-models-dir", type=Path, default=DEFAULT_BUILD_MODELS_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_BUILD_MODELS_DIR / "dustseg_ane_v3_best.pt")
    parser.add_argument("--stage1-epochs", type=int, default=14)
    parser.add_argument("--stage2-epochs", type=int, default=5)
    parser.add_argument("--samples-per-epoch", type=int, default=480)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume-stage1", action="store_true")
    parser.add_argument("--stage1-end-epoch", type=int, default=None)
    parser.add_argument("--resume-stage2", action="store_true")
    parser.add_argument("--resume-recall-polish", action="store_true")
    parser.add_argument("--resume-stage6", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = parser.parse_args()

    if not (args.train or args.eval_only or args.export_coreml or args.verify_arch_ane):
        parser.print_help()
        sys.exit(2)

    if args.verify_arch_ane:
        info = export_and_verify_coreml(None, args.models_dir, args.build_models_dir, dummy_test=True)
        print(f"Architecture ANE dry-run verification: {info}")
        return

    dev_files = [s.strip() for s in args.real_dev_files.split(",") if s.strip()]

    if args.eval_only:
        device = pick_device(args.device)
        model = DustSegResNet34UNet(pretrained=False).to(device)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        val_ds = PreRenderedBenchDataset(args.corpus_dir / "v5_val_bench")
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        m = evaluate_val_hysteresis(model, val_loader, device)
        print(f"v5_val_bench evaluation: {json.dumps(m, indent=2)}")
        if not passes_quality_gate(m):
            sys.exit(1)

    if args.train:
        train_pipeline(
            corpus_dir=args.corpus_dir,
            checkpoint_path=args.checkpoint,
            stage1_epochs=args.stage1_epochs,
            stage2_epochs=args.stage2_epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            samples_per_epoch=args.samples_per_epoch,
            lr=args.lr,
            device_req=args.device,
            real_dev_dir=args.real_dev_dir,
            real_dev_files=dev_files,
            num_workers=args.num_workers,
            resume_only_stage2=args.resume_stage2,
            resume_stage1=args.resume_stage1,
            stage1_end_epoch=args.stage1_end_epoch,
            resume_recall_polish=args.resume_recall_polish,
            resume_stage6_unlock=args.resume_stage6,
            init_checkpoint=args.init_checkpoint,
        )

    if args.export_coreml:
        export_and_verify_coreml(args.checkpoint, args.models_dir, args.build_models_dir, dummy_test=False)


if __name__ == "__main__":
    main()
