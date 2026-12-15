#!/usr/bin/env python3
"""
RAM-Safe Sequential-Shard Trainer & Core ML Exporter for DustGone v0.6.0 (`DustSegANE v4`).

Strict Resource Safety (16 GB Apple Silicon, concurrent background workloads):
  - Expects: PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.25 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.15
             OMP_NUM_THREADS=2 taskpolicy -b -c background nice -n 19
  - Loads ONE 450-tile shard at a time (`rgb` + `feat3` + `mask4`) and frees it before loading the next.
  - Periodic `torch.mps.empty_cache()` + `gc.collect()` every 10 steps + hard RSS watchdog (`<= 4.2 GB`).
  - Logs RSS / MPS memory telemetry to a custom JSONL path via `--mem-log`.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from torch.utils.checkpoint import checkpoint as grad_ckpt

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import coremltools as ct
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ConvNeXt_Base_Weights,
    ConvNeXt_Small_Weights,
    ResNet50_Weights,
    convnext_base,
    convnext_small,
    resnet50,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNEL_NAMES = ["brightDust", "darkDust", "hair", "protectFeature"]


# ---------------------------------------------------------------------------
# Process RSS & Memory Pressure Watchdog (macOS mach_task_basic_info)
# ---------------------------------------------------------------------------

def current_rss_mb() -> float:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
            env={"PATH": "/bin:/usr/bin"},
        ).strip()
        if out:
            return int(out) / 1024.0
    except Exception:
        pass
    import resource
    # macOS ru_maxrss is bytes
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def log_memory_event(log_path: Path | None, payload: dict[str, Any]) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(payload) + "\n")


def memory_watchdog(device: torch.device, rss_cap_mb: float, log_path: Path | None, tag: str) -> float:
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    rss = current_rss_mb()
    mps_alloc = (torch.mps.current_allocated_memory() / (1024.0 * 1024.0)) if device.type == "mps" else 0.0
    log_memory_event(log_path, {
        "ts": round(time.time(), 2),
        "tag": tag,
        "rss_mb": round(rss, 1),
        "mps_alloc_mb": round(mps_alloc, 1),
    })
    if rss > rss_cap_mb:
        raise RuntimeError(f"RAM watchdog triggered ({tag}): RSS={rss:.1f} MB > cap {rss_cap_mb:.1f} MB")
    return rss


# ---------------------------------------------------------------------------
# Exact [v4-dustseg-spec] 6-Channel Features (Matching DustSegANEDetector.swift)
# ---------------------------------------------------------------------------

def srgb_to_cie_lstar01(rgb01: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb01.astype(np.float32), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    y = np.maximum(0.0, 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2])
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    return np.clip((116.0 * fy - 16.0) / 100.0, 0.0, 1.0).astype(np.float32)


_YY_512, _XX_512 = np.mgrid[0:512, 0:512].astype(np.float32)


def compute_extra3_u8(rgb_u8: np.ndarray) -> np.ndarray:
    """Computes [H, W, 3] uint8 for ch3 (med15 res), ch4 (tangent19 res), ch5 (Sobel mag)."""
    rgb01 = rgb_u8.astype(np.float32) / 255.0
    lstar = srgb_to_cie_lstar01(rgb01)
    h, w = lstar.shape

    lstar_u8 = np.clip(np.rint(lstar * 255.0), 0, 255).astype(np.uint8)
    med15 = cv2.medianBlur(lstar_u8, 15).astype(np.float32) / 255.0
    ch3 = np.clip((lstar - med15) * 4.0 + 0.5, 0.0, 1.0)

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

    yy, xx = (_YY_512, _XX_512) if (h == 512 and w == 512) else np.mgrid[0:h, 0:w].astype(np.float32)
    vals = np.empty((19, h, w), dtype=np.float32)
    for i, k in enumerate(range(-9, 10)):
        mx = np.clip(xx + k * tx, 0.0, float(w - 1))
        my = np.clip(yy + k * ty, 0.0, float(h - 1))
        vals[i] = cv2.remap(lstar, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    tmed19 = np.partition(vals, 9, axis=0)[9]
    ch4 = np.clip((lstar - tmed19) * 4.0 + 0.5, 0.0, 1.0)
    ch5 = np.clip(np.hypot(gx, gy), 0.0, 1.0)

    out = np.stack([ch3, ch4, ch5], axis=-1)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def precompute_shards_and_val(shards_dir: Path, val_root: Path, val_compact_path: Path) -> None:
    manifest = json.loads((shards_dir / "shards_manifest.json").read_text())
    t_all = time.perf_counter()
    for rec in manifest["shards"]:
        sp = shards_dir / rec["file"]
        fp = shards_dir / rec["file"].replace(".npz", "_feat3.npy")
        if fp.exists():
            print(f"[Precompute] Exists: {fp.name}", flush=True)
            continue
        t0 = time.perf_counter()
        data = np.load(sp)
        rgb = data["rgb"]
        n = rgb.shape[0]
        feat3 = np.empty((n, 512, 512, 3), dtype=np.uint8)
        for i in range(n):
            feat3[i] = compute_extra3_u8(rgb[i])
        np.save(fp, feat3)
        del data, rgb, feat3
        gc.collect()
        print(f"[Precompute] {fp.name}: {n} tiles in {time.perf_counter() - t0:.1f}s (RSS={current_rss_mb():.0f} MB)", flush=True)

    if not val_compact_path.exists():
        print("[Precompute] Building compact val_compact.npz (132 balanced tiles across VisA-Val, MVTec-Val, Synth-16bit)...", flush=True)
        val_rgb, val_feat3, val_m4, val_cats = [], [], [], []
        for sname, limit in (("visa_val", 44), ("mvtec_val", 44), ("synth16_bench", 45)):
            sdir = val_root / sname
            m = json.loads((sdir / "manifest.json").read_text())
            step = max(1, len(m) // limit)
            picked = m[::step][:limit]
            for r in picked:
                ip = sdir / r["image"]
                mp = sdir / r["mask4"]
                bgr = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
                if bgr.ndim == 2:
                    bgr = np.repeat(bgr[..., None], 3, axis=-1)
                elif bgr.shape[-1] == 4:
                    bgr = bgr[..., :3]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if rgb.dtype == np.uint16:
                    rgb_u8 = np.clip(np.rint(rgb.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
                else:
                    rgb_u8 = rgb.astype(np.uint8)
                m4 = np.asarray(Image.open(mp).convert("RGBA"), dtype=np.uint8)
                val_rgb.append(rgb_u8)
                val_feat3.append(compute_extra3_u8(rgb_u8))
                val_m4.append(m4)
                val_cats.append(f"{sname}:{r['category']}")
        np.savez(
            val_compact_path,
            rgb=np.stack(val_rgb, axis=0),
            feat3=np.stack(val_feat3, axis=0),
            mask4=np.stack(val_m4, axis=0),
            cats=np.array(val_cats),
        )
        print(f"[Precompute] Saved {val_compact_path.name} ({len(val_rgb)} tiles)", flush=True)

    print(f"[Precompute] Finished in {time.perf_counter() - t_all:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Architectures (98.6% - 98.9% ANE Verified, with Calibrated Output Priors)
# ---------------------------------------------------------------------------

def _make_norm(channels: int, use_gn: bool = False) -> nn.Module:
    if not use_gn:
        return nn.BatchNorm2d(channels)
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


class ResBlock(nn.Module):
    def __init__(self, c: int, use_gn: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = _make_norm(c, use_gn)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = _make_norm(c, use_gn)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(x + out)


class ASPPANE(nn.Module):
    def __init__(self, in_c: int, out_c: int, use_gn: bool = False):
        super().__init__()
        self.b0 = nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), _make_norm(out_c, use_gn), nn.ReLU(inplace=True))
        self.b1 = nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=2, dilation=2, bias=False), _make_norm(out_c, use_gn), nn.ReLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=4, dilation=4, bias=False), _make_norm(out_c, use_gn), nn.ReLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(out_c * 3, out_c, 1, bias=False), _make_norm(out_c, use_gn), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x)], dim=1))


class DecoderStage(nn.Module):
    def __init__(self, in_c: int, out_c: int, use_gn: bool = False):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            _make_norm(out_c, use_gn),
            nn.ReLU(inplace=True),
            ResBlock(out_c, use_gn=use_gn),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.proj(torch.cat([up, skip], dim=1))


def _expand_stem_conv_3to6(old_conv: nn.Conv2d) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        6,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    with torch.no_grad():
        ow = old_conv.weight.data
        new_conv.weight.data[:, :3].copy_(ow)
        wl = 0.2126 * ow[:, 0:1] + 0.7152 * ow[:, 1:2] + 0.0722 * ow[:, 2:3]
        new_conv.weight.data[:, 3:4].copy_(0.45 * wl)
        new_conv.weight.data[:, 4:5].copy_(0.45 * wl)
        new_conv.weight.data[:, 5:6].copy_(0.35 * wl)
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.data.copy_(old_conv.bias.data)
    return new_conv


class DustSegResNet50ASPP(nn.Module):
    """98.9% ANE Backbone: Pretrained ResNet50 + ASPP + Full-Res 512x512 Detail Stem."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        bb = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.enc_conv1 = _expand_stem_conv_3to6(bb.conv1)
        self.enc_bn1 = bb.bn1
        self.enc_bn1.reset_running_stats()
        self.enc_relu = bb.relu
        self.enc_maxpool = bb.maxpool
        self.layer1 = bb.layer1  # 256, 128
        self.layer2 = bb.layer2  # 512, 64
        self.layer3 = bb.layer3  # 1024, 32
        self.layer4 = bb.layer4  # 2048, 16

        self.aspp = ASPPANE(2048, 384)
        self.dec4 = DecoderStage(384 + 1024, 256)
        self.dec3 = DecoderStage(256 + 512, 128)
        self.dec2 = DecoderStage(128 + 256, 64)
        self.dec1 = DecoderStage(64 + 64, 48)

        self.detail_stem = nn.Sequential(
            nn.Conv2d(6, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
            ResBlock(40),
            nn.Conv2d(40, 40, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
        )
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(48, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(ResBlock(64), nn.Conv2d(64, 4, 1))
        self.use_grad_ckpt = False
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([-3.0, -3.0, -2.5, -1.0]))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_grad_ckpt and self.training:
            det = grad_ckpt(self.detail_stem, x, use_reentrant=False)
            e1 = self.enc_relu(self.enc_bn1(self.enc_conv1(x)))
            e2 = self.layer1(self.enc_maxpool(e1))
            e3 = self.layer2(e2)
            e4 = self.layer3(e3)
            e5 = self.aspp(self.layer4(e4))
            d4 = self.dec4(e5, e4)
            d3 = self.dec3(d4, e3)
            d2 = self.dec2(d3, e2)
            d1 = grad_ckpt(self.dec1, d2, e1, use_reentrant=False)
            u1 = grad_ckpt(self.up1, d1, use_reentrant=False)
            return grad_ckpt(self.head, torch.cat([u1, det], dim=1), use_reentrant=False)
        det = self.detail_stem(x)
        e1 = self.enc_relu(self.enc_bn1(self.enc_conv1(x)))
        e2 = self.layer1(self.enc_maxpool(e1))
        e3 = self.layer2(e2)
        e4 = self.layer3(e3)
        e5 = self.aspp(self.layer4(e4))
        d4 = self.dec4(e5, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        u1 = self.up1(d1)
        return self.head(torch.cat([u1, det], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))

    def split_param_groups(self, lr: float, enc_mult: float = 0.35) -> list[dict[str, Any]]:
        enc, dec = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith(("enc_", "layer1", "layer2", "layer3", "layer4")):
                enc.append(p)
            else:
                dec.append(p)
        return [{"params": enc, "lr": lr * enc_mult}, {"params": dec, "lr": lr}]


class DustSegConvNeXtUNet(nn.Module):
    """93.5% ANE Backbone: Pretrained ConvNeXt-Small/Base (LayerNorm) + GroupNorm Decoder/Detail Stem (bs=1 immune)."""
    def __init__(self, variant: str = "convnext_small", pretrained: bool = True):
        super().__init__()
        if variant == "convnext_base":
            bb = convnext_base(weights=ConvNeXt_Base_Weights.DEFAULT if pretrained else None)
            dims = [128, 256, 512, 1024]
        else:
            bb = convnext_small(weights=ConvNeXt_Small_Weights.DEFAULT if pretrained else None)
            dims = [96, 192, 384, 768]

        bb.features[0][0] = _expand_stem_conv_3to6(bb.features[0][0])
        self.stage1 = nn.Sequential(bb.features[0], bb.features[1])  # 128
        self.stage2 = nn.Sequential(bb.features[2], bb.features[3])  # 64
        self.stage3 = nn.Sequential(bb.features[4], bb.features[5])  # 32
        self.stage4 = nn.Sequential(bb.features[6], bb.features[7])  # 16

        self.aspp = ASPPANE(dims[3], 256, use_gn=True)
        self.dec3 = DecoderStage(256 + dims[2], 192, use_gn=True)
        self.dec2 = DecoderStage(192 + dims[1], 128, use_gn=True)
        self.dec1 = DecoderStage(128 + dims[0], 64, use_gn=True)

        self.det512 = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1, bias=False),
            _make_norm(32, True),
            nn.ReLU(inplace=True),
            ResBlock(32, use_gn=True),
        )
        self.det256 = nn.Sequential(
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False),
            _make_norm(48, True),
            nn.ReLU(inplace=True),
            ResBlock(48, use_gn=True),
        )
        self.dec256 = DecoderStage(64 + 48, 48, use_gn=True)
        self.dec512 = DecoderStage(48 + 32, 32, use_gn=True)
        self.head = nn.Sequential(ResBlock(32, use_gn=True), nn.Conv2d(32, 4, 1))
        self.use_grad_ckpt = False
        self.freeze_early_stages = False
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([-3.0, -3.0, -2.2, -1.2]))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_early_stages:
            with torch.no_grad():
                s1 = self.stage1(x).detach()
                s2 = self.stage2(s1).detach()
                s3 = self.stage3(s2).detach()
            if self.use_grad_ckpt and self.training:
                d512 = grad_ckpt(self.det512, x, use_reentrant=False)
                d256 = grad_ckpt(self.det256, d512, use_reentrant=False)
                s4 = self.aspp(self.stage4(s3))
                u3 = self.dec3(s4, s3)
                u2 = self.dec2(u3, s2)
                u1 = grad_ckpt(self.dec1, u2, s1, use_reentrant=False)
                u256 = grad_ckpt(self.dec256, u1, d256, use_reentrant=False)
                u512 = grad_ckpt(self.dec512, u256, d512, use_reentrant=False)
                return grad_ckpt(self.head, u512, use_reentrant=False)
            d512 = self.det512(x)
            d256 = self.det256(d512)
            s4 = self.aspp(self.stage4(s3))
            u3 = self.dec3(s4, s3)
            u2 = self.dec2(u3, s2)
            u1 = self.dec1(u2, s1)
            u256 = self.dec256(u1, d256)
            u512 = self.dec512(u256, d512)
            return self.head(u512)
        if self.use_grad_ckpt and self.training:
            d512 = grad_ckpt(self.det512, x, use_reentrant=False)
            d256 = grad_ckpt(self.det256, d512, use_reentrant=False)
            s1 = grad_ckpt(self.stage1, x, use_reentrant=False)
            s2 = grad_ckpt(self.stage2, s1, use_reentrant=False)
            s3 = grad_ckpt(self.stage3, s2, use_reentrant=False)
            s4 = self.aspp(self.stage4(s3))
            u3 = self.dec3(s4, s3)
            u2 = self.dec2(u3, s2)
            u1 = grad_ckpt(self.dec1, u2, s1, use_reentrant=False)
            u256 = grad_ckpt(self.dec256, u1, d256, use_reentrant=False)
            u512 = grad_ckpt(self.dec512, u256, d512, use_reentrant=False)
            return grad_ckpt(self.head, u512, use_reentrant=False)
        d512 = self.det512(x)
        d256 = self.det256(d512)
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.aspp(self.stage4(s3))
        u3 = self.dec3(s4, s3)
        u2 = self.dec2(u3, s2)
        u1 = self.dec1(u2, s1)
        u256 = self.dec256(u1, d256)
        u512 = self.dec512(u256, d512)
        return self.head(u512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))

    def split_param_groups(self, lr: float, enc_mult: float = 0.25) -> list[dict[str, Any]]:
        enc, dec = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith(("stage1", "stage2", "stage3", "stage4")):
                enc.append(p)
            else:
                dec.append(p)
        return [{"params": enc, "lr": lr * enc_mult}, {"params": dec, "lr": lr}]


def build_arch(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "resnet50_aspp":
        return DustSegResNet50ASPP(pretrained=pretrained)
    if arch == "convnext_small_unet":
        return DustSegConvNeXtUNet("convnext_small", pretrained=pretrained)
    if arch == "convnext_base_unet":
        return DustSegConvNeXtUNet("convnext_base", pretrained=pretrained)
    raise ValueError(f"Unknown arch: {arch}")


# ---------------------------------------------------------------------------
# Calibrated Multi-Scale Loss (Pinpoints + Thin Hairs + Hard-Negative Geometry)
# ---------------------------------------------------------------------------

def v6_calibrated_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor,
    epoch_frac: float = 0.5,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    p = torch.clamp(probs, 1e-5, 1.0 - 1e-5)

    # 1. Calibrated focal BCE (gentle 0.005 label smoothing avoids drowning 0.15% sparse hairline pixels)
    bce_targets = targets * 0.99 + 0.005
    bce_raw = F.binary_cross_entropy_with_logits(logits, bce_targets, reduction="none")

    speck_gt = targets[:, :2]
    local_sum = F.avg_pool2d(speck_gt, kernel_size=11, stride=1, padding=5) * 121.0
    is_small_speck = (speck_gt > 0.5) & (local_sum <= 49.0)
    speck_boost = torch.where(is_small_speck, 3.2, 1.0)
    pos_boost = torch.cat([speck_boost, torch.full_like(targets[:, 2:3], 1.45), torch.ones_like(targets[:, 3:4])], dim=1)

    pos_w = torch.tensor([7.5, 8.2, 10.5, 1.8], device=logits.device).view(1, 4, 1, 1)
    ch_w = torch.tensor([1.25, 1.30, 1.45, 1.35], device=logits.device).view(1, 4, 1, 1)
    bce_w = torch.where(targets > 0.5, pos_w * pos_boost, torch.ones_like(pos_w))
    pt = torch.where(targets > 0.5, p, 1.0 - p)
    focal = ((1.0 - pt) ** 1.5) * bce_raw * bce_w

    sw_norm = torch.clamp(sample_weights / 1.4, 0.75, 1.65).view(-1, 1, 1, 1)
    focal_main = (focal * ch_w * sw_norm).mean()

    # 2. Balanced Focal Tversky per active channel (skip empty-target Tversky terms so hair never collapses)
    tp = (p * targets * sw_norm).sum(dim=(0, 2, 3))
    fp = (p * (1.0 - targets) * sw_norm).sum(dim=(0, 2, 3))
    fn = ((1.0 - p) * targets * sw_norm).sum(dim=(0, 2, 3))
    alpha_def = torch.tensor([0.55, 0.55, 0.45], device=logits.device)
    beta_def = 1.0 - alpha_def
    tv_def = (tp[:3] + 1.0) / (tp[:3] + alpha_def * fp[:3] + beta_def * fn[:3] + 1.0)
    has_target = (targets[:, :3].sum(dim=(0, 2, 3)) > 1.0).float()
    def_tversky = ((1.0 - tv_def) * has_target).sum() / torch.clamp(has_target.sum(), min=1.0)

    has_prot = 1.0 if float(targets[:, 3].sum().item()) > 10.0 else 0.0
    tv_prot = (tp[3:4] + 1.0) / (tp[3:4] + 0.55 * fp[3:4] + 0.45 * fn[3:4] + 1.0)
    tversky_loss = (def_tversky + has_prot * 1.1 * (1.0 - tv_prot).mean()) / (1.0 + has_prot * 1.1)

    # 3. Thin-hair dilated continuity loss ONLY when hair pixels are present in batch!
    p_hair = p[:, 2:3]
    t_hair = targets[:, 2:3]
    if float(t_hair.sum().item()) > 1.0:
        p_hair_dil = F.max_pool2d(p_hair, kernel_size=3, stride=1, padding=1)
        t_hair_dil = F.max_pool2d(t_hair, kernel_size=3, stride=1, padding=1)
        hair_prec_soft = ((p_hair * t_hair_dil).sum() + 1.0) / (p_hair.sum() + 1.0)
        hair_rec_soft = ((t_hair * p_hair_dil).sum() + 1.0) / (t_hair.sum() + 1.0)
        hair_cont_loss = 1.0 - (2.0 * hair_prec_soft * hair_rec_soft / (hair_prec_soft + hair_rec_soft + 1e-6))
    else:
        hair_cont_loss = 0.0 * p_hair.mean()

    # 4. Tiny speck Tversky ONLY when small specks exist in batch
    t_small = is_small_speck.any(dim=1).float()
    if float(t_small.sum().item()) > 0.5:
        p_dust = p[:, :2].max(dim=1).values
        t_dust_any = (targets[:, :2].max(dim=1).values > 0.5).float()
        tp_s = (p_dust * t_small).sum()
        fp_s = (p_dust * (1.0 - t_dust_any)).sum()
        fn_s = ((1.0 - p_dust) * t_small).sum()
        tv_small = 1.0 - (tp_s + 1.0) / (tp_s + 0.48 * fp_s + 0.52 * fn_s + 1.0)
    else:
        tv_small = 0.0 * p[:, 0].mean()

    # 5. Region-normalized false-positive penalties so sparse 1-3% protected geometry is not diluted ~40x
    def_any = targets[:, :3].max(dim=1, keepdim=True).values
    prot_only = (targets[:, 3:4] > 0.5).float() * (def_any < 0.1).float()
    clean_bg = (targets[:, 3:4] < 0.1).float() * (def_any < 0.1).float()
    prot_denom = prot_only.sum() * 3.0 + 32.0
    prot_fp_pen = 1.65 * ((p[:, :3] ** 1.5) * prot_only).sum() / prot_denom
    clean_fp_pen = 1.15 * ((p[:, :3] ** 2) * clean_bg).mean() * 8.0
    hard_fp_pen = prot_fp_pen + clean_fp_pen

    return 1.25 * focal_main + 1.15 * tversky_loss + 0.65 * hair_cont_loss + 0.55 * tv_small + hard_fp_pen


# ---------------------------------------------------------------------------
# Fast Vectorized Hysteresis Validation (No Holdout Images Touched!)
# ---------------------------------------------------------------------------

def hysteresis_extract_mask(probs_4hw: np.ndarray, seed_thr: float = 0.45, grow_thr: float = 0.25) -> np.ndarray:
    p_def = np.maximum(np.maximum(probs_4hw[0], probs_4hw[1]), probs_4hw[2])
    p_prot = probs_4hw[3]
    allowed = p_prot < 0.62
    grow_mask = (p_def >= grow_thr) & allowed
    seed_mask = (p_def >= seed_thr) & allowed
    if not seed_mask.any():
        return np.zeros(p_def.shape, dtype=bool)
    num_cc, labels = cv2.connectedComponents(grow_mask.astype(np.uint8), connectivity=8)
    flat_lbl = labels.ravel()
    areas = np.bincount(flat_lbl, minlength=num_cc)
    prot_sums = np.bincount(flat_lbl, weights=p_prot.ravel(), minlength=num_cc)
    has_seed = np.bincount(labels[seed_mask], minlength=num_cc) > 0
    keep = has_seed & (areas >= 2) & ((prot_sums / np.maximum(1, areas)) < 0.52)
    keep[0] = False
    return keep[labels]


@torch.no_grad()
def evaluate_val_compact(model: nn.Module, val_npz_path: Path, device: torch.device) -> dict[str, Any]:
    model.eval()
    vdata = np.load(val_npz_path)
    v_rgb = vdata["rgb"]
    v_f3 = vdata["feat3"]
    v_m4 = vdata["mask4"]
    v_cats = vdata["cats"]
    n = v_rgb.shape[0]

    tp = fp = fn = 0
    gt_o = gt_h = pr_o = pr_h = 0
    hn_fp_px = 0
    tp_ch = np.zeros(4, dtype=np.float64)
    fp_ch = np.zeros(4, dtype=np.float64)
    fn_ch = np.zeros(4, dtype=np.float64)

    for i in range(n):
        rgb01 = v_rgb[i].astype(np.float32) / 255.0
        f3_01 = v_f3[i].astype(np.float32) / 255.0
        x_np = np.concatenate([np.transpose(rgb01, (2, 0, 1)), np.transpose(f3_01, (2, 0, 1))], axis=0)[None]
        x = torch.from_numpy(x_np).to(device)
        probs = model(x)[0].cpu().numpy()
        gt = v_m4[i] > 127
        gt_def = gt[..., :3].any(axis=-1)

        pred = hysteresis_extract_mask(probs)
        tp += int(np.sum(pred & gt_def))
        fp += int(np.sum(pred & (~gt_def)))
        fn += int(np.sum((~pred) & gt_def))

        ng, gl = cv2.connectedComponents(gt_def.astype(np.uint8), connectivity=8)
        np_, pl = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
        gt_o += max(0, ng - 1)
        pr_o += max(0, np_ - 1)
        if ng > 1 and pred.any():
            gt_h += int(np.sum(np.bincount(gl[pred], minlength=ng)[1:] > 0))
        if np_ > 1 and gt_def.any():
            pr_h += int(np.sum(np.bincount(pl[gt_def], minlength=np_)[1:] > 0))

        cat = str(v_cats[i])
        if (not gt_def.any()) and ("clean" in cat or "hard_neg" in cat):
            hn_fp_px += int(pred.sum())

        pb = probs > 0.5
        for c in range(4):
            gt_c = gt[..., c]
            tp_ch[c] += float(np.sum(pb[c] & gt_c))
            fp_ch[c] += float(np.sum(pb[c] & (~gt_c)))
            fn_ch[c] += float(np.sum((~pb[c]) & gt_c))

    del vdata, v_rgb, v_f3, v_m4
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()

    pp = tp / max(1, tp + fp)
    pr = tp / max(1, tp + fn)
    pf1 = 2.0 * pp * pr / max(1e-8, pp + pr)
    op = pr_h / max(1, pr_o)
    orc = gt_h / max(1, gt_o)
    of1 = 2.0 * op * orc / max(1e-8, op + orc)
    ch_f1 = {}
    for c, cname in enumerate(CHANNEL_NAMES):
        cp = tp_ch[c] / max(1.0, tp_ch[c] + fp_ch[c])
        cr = tp_ch[c] / max(1.0, tp_ch[c] + fn_ch[c])
        ch_f1[cname] = round(2.0 * cp * cr / max(1e-8, cp + cr), 4)

    return {
        "obj_precision": round(op, 4),
        "obj_recall": round(orc, 4),
        "obj_f1": round(of1, 4),
        "obj_fp": pr_o - pr_h,
        "pix_f1": round(pf1, 4),
        "hn_fp_px": hn_fp_px,
        "ch_f1": ch_f1,
    }


# ---------------------------------------------------------------------------
# Online Augmenter (Commuting Geometry + Exposure/WB/Noise Perturbations)
# ---------------------------------------------------------------------------

def build_augmented_batch(
    rgb_u8: np.ndarray,
    f3_u8: np.ndarray,
    m4_u8: np.ndarray,
    cats: np.ndarray,
    indices: list[int],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(indices)
    x_arr = np.empty((bsz, 6, 512, 512), dtype=np.float32)
    y_arr = np.empty((bsz, 4, 512, 512), dtype=np.float32)
    sw_arr = np.empty((bsz,), dtype=np.float32)

    for bi, idx in enumerate(indices):
        r = rgb_u8[idx].astype(np.float32) / 255.0
        f = f3_u8[idx].astype(np.float32) / 255.0
        m = m4_u8[idx].astype(np.float32) / 255.0

        # Commuting flip + rot90 (exact symmetry for isotropic med15, undirected tangent19, and sobel mag)
        if rng.random() < 0.5:
            r = np.fliplr(r)
            f = np.fliplr(f)
            m = np.fliplr(m)
        krot = int(rng.integers(0, 4))
        if krot:
            r = np.rot90(r, krot)
            f = np.rot90(f, krot)
            m = np.rot90(m, krot)

        # Mild photometric jitter (exposure/contrast scales ch3/ch4 deviations and ch5 proportionally)
        if rng.random() < 0.70:
            gain = float(rng.uniform(0.90, 1.12))
            wb = np.array([rng.uniform(0.96, 1.04), 1.0, rng.uniform(0.96, 1.04)], dtype=np.float32)
            r = np.clip(r * (gain * wb[None, None, :]), 0.0, 1.0)
            f[..., 0] = np.clip((f[..., 0] - 0.5) * gain + 0.5, 0.0, 1.0)
            f[..., 1] = np.clip((f[..., 1] - 0.5) * gain + 0.5, 0.0, 1.0)
            f[..., 2] = np.clip(f[..., 2] * gain, 0.0, 1.0)

        x_arr[bi, :3] = np.transpose(r, (2, 0, 1))
        x_arr[bi, 3:] = np.transpose(f, (2, 0, 1))
        y_arr[bi] = np.transpose((m > 0.5).astype(np.float32), (2, 0, 1))
        def_any_tile = (y_arr[bi, :3].max(axis=0) > 0.5).astype(np.float32)
        y_arr[bi, 3] = y_arr[bi, 3] * (1.0 - def_any_tile)

        cat = str(cats[idx])
        # Fix clean-tile contradiction: hardneg_clean_* are normal defect-free VisA/MVTec tiles, NOT special structural protect geometry
        if "hardneg_clean" in cat:
            y_arr[bi, 3] = 0.0
            sw_arr[bi] = 1.65
        elif "clean_specks_" in cat:
            sw_arr[bi] = 1.75
        elif "hardreal_" in cat:
            sw_arr[bi] = 1.85
        elif "hardneg_" in cat:
            sw_arr[bi] = 1.65
        elif "synth_fdm" in cat:
            sw_arr[bi] = 1.45
        elif "real_" in cat:
            sw_arr[bi] = 1.35
        else:
            sw_arr[bi] = 1.15

    return torch.from_numpy(x_arr), torch.from_numpy(y_arr), torch.from_numpy(sw_arr)


# ---------------------------------------------------------------------------
# Core ML Export + Compilation
# ---------------------------------------------------------------------------

def export_coreml(
    arch: str,
    ckpt_path: Path,
    out_pkg: Path,
    compile_dir: Path | None = None,
) -> dict[str, Any]:
    mod = build_arch(arch, pretrained=False).eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mod.load_state_dict(ckpt["model"])

    ex = torch.randn(1, 6, 512, 512)
    with torch.no_grad():
        tr = torch.jit.trace(mod, ex)

    ml = ct.convert(
        tr,
        inputs=[ct.TensorType(name="input", shape=(1, 6, 512, 512), dtype=np.float16)],
        outputs=[ct.TensorType(name="probabilities", dtype=np.float16)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    ml.author = "DustGone v0.6.0"
    ml.short_description = f"DustGone v0.6.0 {arch} FP16 ANE segmentation [brightDust, darkDust, hair, protectFeature]."

    if out_pkg.exists():
        shutil.rmtree(out_pkg)
    out_pkg.parent.mkdir(parents=True, exist_ok=True)
    ml.save(str(out_pkg))

    info: dict[str, Any] = {"arch": arch, "mlpackage": str(out_pkg)}
    if compile_dir is not None:
        compile_dir.mkdir(parents=True, exist_ok=True)
        mc = compile_dir / (out_pkg.stem + ".mlmodelc")
        if mc.exists():
            shutil.rmtree(mc)
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(out_pkg), str(compile_dir)], check=True)
        size_mb = sum(p.stat().st_size for p in mc.rglob("*") if p.is_file()) / (1024 * 1024)
        info["mlmodelc"] = str(mc)
        info["sizeMB"] = round(size_mb, 1)
    return info


# ---------------------------------------------------------------------------
# Main Sequential Training Loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Train v0.6.0] arch={args.arch} device={device} epochs={args.epochs} bs={args.batch_size} accum={args.grad_accum} lr={args.lr}", flush=True)

    manifest = json.loads((args.shards_dir / "shards_manifest.json").read_text())
    shard_files = [r["file"] for r in manifest["shards"]]
    rng = np.random.default_rng(args.seed)

    model = build_arch(args.arch, pretrained=True).to(device)
    model.use_grad_ckpt = bool(args.grad_ckpt)
    if getattr(args, "freeze_encoder", False) and hasattr(model, "stage1"):
        for mod in (model.stage1, model.stage2, model.stage3):
            for p in mod.parameters():
                p.requires_grad = False
        model.freeze_early_stages = True
        print("[FreezeEncoder] Frozen stage1..stage3; fine-tuning stage4 + aspp + detail + decoder + head", flush=True)
    opt = torch.optim.AdamW(model.split_param_groups(args.lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1.5e-5)

    start_ep = 1
    best_score = -1e9
    best_metrics: dict[str, Any] = {}
    ckpt_best = args.checkpoint_dir / f"{args.arch}_best.pt"
    ckpt_last = args.checkpoint_dir / f"{args.arch}_last.pt"
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.init_weights is not None and args.init_weights.exists() and not args.resume:
        st_w = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        model.load_state_dict(st_w["model"])
        print(f"[InitWeights] Loaded model weights from {args.init_weights} with fresh optimizer (lr={args.lr})", flush=True)

    if args.resume and ckpt_last.exists():
        st = torch.load(ckpt_last, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_ep = int(st["epoch"]) + 1
        best_score = float(st.get("best_score", -1e9))
        best_metrics = st.get("best_metrics", {})
        print(f"[Resume] Resuming {args.arch} from epoch {start_ep} (best_score={best_score:.4f})", flush=True)

    memory_watchdog(device, args.rss_cap_mb, args.mem_log, f"{args.arch}:init")

    for ep in range(start_ep, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        if getattr(model, "freeze_early_stages", False) and hasattr(model, "stage1"):
            model.stage1.eval()
            model.stage2.eval()
            model.stage3.eval()
        opt.zero_grad(set_to_none=True)
        shard_order = rng.permutation(len(shard_files)).tolist()
        running_loss = 0.0
        steps = 0
        micro = 0
        epoch_frac = ep / float(max(1, args.epochs))

        for s_idx in shard_order:
            sname = shard_files[s_idx]
            sp = args.shards_dir / sname
            fp = args.shards_dir / sname.replace(".npz", "_feat3.npy")
            s_data = np.load(sp)
            s_rgb = s_data["rgb"]
            s_m4 = s_data["mask4"]
            s_cats = s_data["cats"]
            s_f3 = np.load(fp, mmap_mode="r")
            n_tiles = s_rgb.shape[0]
            if args.tiles_per_shard > 0 and args.tiles_per_shard < n_tiles:
                # Deterministic rotating slice across epochs so every tile is covered evenly
                perm_all = np.random.default_rng(args.seed + s_idx * 97 + (ep // max(1, n_tiles // args.tiles_per_shard))).permutation(n_tiles)
                n_slices = max(1, (n_tiles + args.tiles_per_shard - 1) // args.tiles_per_shard)
                sl = (ep - 1) % n_slices
                start_sl = sl * args.tiles_per_shard
                chosen = perm_all[start_sl:start_sl + args.tiles_per_shard].tolist()
                if len(chosen) < args.tiles_per_shard:
                    chosen = chosen + perm_all[:args.tiles_per_shard - len(chosen)].tolist()
                rng.shuffle(chosen)
                perm = chosen
            else:
                perm = rng.permutation(n_tiles).tolist()

            perm = [idx for idx in perm if "hardneg_glints" not in str(s_cats[idx])]
            n_active = len(perm)
            for start in range(0, n_active, args.batch_size):
                b_idx = perm[start:start + args.batch_size]
                bx, by, bsw = build_augmented_batch(s_rgb, s_f3, s_m4, s_cats, b_idx, rng)
                bx = bx.to(device)
                by = by.to(device)
                bsw = bsw.to(device)

                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(args.fp16 and device.type == "mps")):
                    logits = model.forward_logits(bx)
                loss = v6_calibrated_loss(logits.float(), by, bsw, epoch_frac=epoch_frac)
                loss_val = float(loss.item())
                scale_f = 128.0 if (args.fp16 and device.type == "mps") else 1.0
                ((loss / float(args.grad_accum)) * scale_f).backward()

                running_loss += loss_val
                micro += 1
                steps += 1

                if (micro % args.grad_accum == 0) or (s_idx == shard_order[-1] and start + args.batch_size >= n_active):
                    if scale_f != 1.0:
                        for p in model.parameters():
                            if p.grad is not None:
                                p.grad.div_(scale_f)
                    all_finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
                    if all_finite:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    opt.zero_grad(set_to_none=True)

                del bx, by, bsw, logits, loss
                if steps % 4 == 0 or (device.type == "mps" and torch.mps.current_allocated_memory() > 1_800_000_000):
                    if device.type == "mps":
                        torch.mps.empty_cache()
                    gc.collect()
                if args.max_steps > 0 and steps >= args.max_steps:
                    rss_chk = memory_watchdog(device, args.rss_cap_mb, args.mem_log, f"{args.arch}:chk{steps}")
                    print(f"  [Check] {steps} steps in {time.perf_counter()-t_ep:.1f}s ({(time.perf_counter()-t_ep)/steps:.3f}s/step) | loss={running_loss/steps:.4f} RSS={rss_chk:.0f}MB", flush=True)
                    return
                if steps == 40 or steps % 300 == 0:
                    rss = memory_watchdog(device, args.rss_cap_mb, args.mem_log, f"{args.arch}:ep{ep}:s{steps}")
                    print(f"  [{args.arch}] Ep {ep:02d} step {steps} ({time.perf_counter()-t_ep:.0f}s) loss={running_loss/steps:.4f} RSS={rss:.0f}MB", flush=True)

            # Strictly free shard arrays before loading next shard!
            del s_data, s_rgb, s_m4, s_cats, s_f3
            if device.type == "mps":
                torch.mps.empty_cache()
            gc.collect()

        sched.step()
        rss_val = memory_watchdog(device, args.rss_cap_mb, args.mem_log, f"{args.arch}:ep{ep}:pre_val")
        vm = evaluate_val_compact(model, args.val_compact, device)

        score = (
            0.38 * vm["obj_precision"]
            + 0.42 * vm["obj_recall"]
            + 0.35 * vm["pix_f1"]
            + 0.20 * vm["ch_f1"]["hair"]
            + 0.15 * vm["ch_f1"]["protectFeature"]
            - 0.00015 * vm["hn_fp_px"]
        )
        print(
            f"[{args.arch}] Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s) RSS={rss_val:.0f}MB | "
            f"loss={running_loss/max(1,steps):.4f} | ObjP={vm['obj_precision']:.4f} ObjR={vm['obj_recall']:.4f} "
            f"ObjF1={vm['obj_f1']:.4f} PixF1={vm['pix_f1']:.4f} hnFP_px={vm['hn_fp_px']} "
            f"(B={vm['ch_f1']['brightDust']:.3f} D={vm['ch_f1']['darkDust']:.3f} H={vm['ch_f1']['hair']:.3f} P={vm['ch_f1']['protectFeature']:.3f})",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_metrics = vm
            torch.save({"arch": args.arch, "model": model.state_dict(), "epoch": ep, "val_metrics": vm, "score": score}, ckpt_best)
        torch.save({"arch": args.arch, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best_score": best_score, "best_metrics": best_metrics}, ckpt_last)

    (args.checkpoint_dir / f"{args.arch}_best_metrics.json").write_text(json.dumps(best_metrics, indent=2))
    print(f"[Train Done] {args.arch} best_score={best_score:.4f} -> {ckpt_best} | {best_metrics}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="DustGone v0.6.0 Sequential-Shard Trainer & Exporter")
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--val-root", type=Path, default=None)
    p.add_argument("--val-compact", type=Path, default=None)
    p.add_argument("--precompute-only", action="store_true")
    p.add_argument("--arch", default="resnet50_aspp", choices=["resnet50_aspp", "convnext_small_unet", "convnext_base_unet"])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=202612)
    p.add_argument("--rss-cap-mb", type=float, default=4250.0)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--tiles-per-shard", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/tmp/dustgone_ckpt"))
    p.add_argument("--mem-log", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-weights", type=Path, default=None)
    p.add_argument("--export-pkg", type=Path, default=None)
    p.add_argument("--compile-dir", type=Path, default=None)
    p.add_argument("--ckpt-path", type=Path, default=None)
    args = p.parse_args()

    val_compact = args.val_compact or (args.shards_dir.parent / "val_suites" / "val_compact.npz")
    args.val_compact = val_compact

    if args.precompute_only:
        val_root = args.val_root or (args.shards_dir.parent / "val_suites")
        precompute_shards_and_val(args.shards_dir, val_root, val_compact)
        return

    if args.ckpt_path is not None and args.export_pkg is not None:
        info = export_coreml(args.arch, args.ckpt_path, args.export_pkg, args.compile_dir)
        print("[Export]", json.dumps(info), flush=True)
        return

    train(args)
    if args.export_pkg is not None:
        ckpt_best = args.checkpoint_dir / f"{args.arch}_best.pt"
        info = export_coreml(args.arch, ckpt_best, args.export_pkg, args.compile_dir)
        print("[Export]", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
