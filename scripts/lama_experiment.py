#!/usr/bin/env python3
"""
DustGone LaMa ML Experiment, Core ML Float32 Conversion, and 16-bit Benchmark Harness.

Provides:
1. Exact reconstruction of SAIC-MDAL Big-LaMa (FFCResNetGenerator, Apache-2.0) with
   precomputed Float32 1D DFT matrix multiplications replacing fft_rfftn/irfftn for
   Core ML compatibility and deterministic Float32 GPU execution.
2. Three 512x512 inference runners:
   - PyTorch MPS uint8 (IOPaint-style 8-bit crop round-trip)
   - PyTorch MPS Float32 Direct (16-bit -> float32 [0..1] -> 16-bit blend, zero uint8 rounding)
   - Core ML Float32 (LaMaFP32.mlpackage / LaMaFP32.mlmodelc with TensorType float32 I/O)
3. CLI modes:
   - --export-coreml: Export LaMaFP32.mlpackage, verify numerical match against big-lama.pt,
     compile via `xcrun coremlcompiler compile` to LaMaFP32.mlmodelc, and benchmark latency.
   - --compare-16bit: Benchmark MPS uint8 vs MPS Float32 vs Core ML Float32 on 16-bit
     synthetic gradient/shadow/highlight/texture crops or a directory of evaluation pairs.
   - --run-ab-crop: Run all runners on a single image + mask crop (16-bit TIFF) and write
     16-bit TIFF outputs + JSON metrics for Wave 3 A/B comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Limit CPU threads to prevent thermal spikes and high memory pressure on 16 GB Apple Silicon.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import coremltools as ct
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import uniform_filter

torch.set_num_threads(4)

PINNED_BIG_LAMA_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"
PINNED_BIG_LAMA_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"
DEFAULT_PT_PATH = Path("build/models/big-lama.pt")
DEFAULT_MLPACKAGE_PATH = Path("build/models/LaMaFP32.mlpackage")
DEFAULT_MODEL_DIR = Path("build/models")
CROP_SIZE = 512


# ---------------------------------------------------------------------------
# Pure-PyTorch FFCResNetGenerator with Float32 1D DFT Matrix Multiplication
# ---------------------------------------------------------------------------


def _build_dft_matrices(h: int, w: int) -> dict[str, torch.Tensor]:
    """Build exact Float32 ortho-normalized 1D DFT/IDFT cosine and sine matrices."""
    w_half = w // 2 + 1

    n = torch.arange(w, dtype=torch.float64)[:, None]  # (W, 1)
    v = torch.arange(w_half, dtype=torch.float64)[None, :]  # (1, W_half)
    ang_w = 2.0 * math.pi * (n * v) / float(w)
    scale_w = 1.0 / math.sqrt(float(w))
    c_w = (torch.cos(ang_w) * scale_w).to(torch.float32)       # (W, W_half)
    s_w = (-torch.sin(ang_w) * scale_w).to(torch.float32)      # (W, W_half)

    m = torch.arange(h, dtype=torch.float64)[None, :]  # (1, H)
    u = torch.arange(h, dtype=torch.float64)[:, None]  # (H, 1)
    ang_h = 2.0 * math.pi * (u * m) / float(h)
    scale_h = 1.0 / math.sqrt(float(h))
    c_h = (torch.cos(ang_h) * scale_h).to(torch.float32)       # (H, H)
    s_h = (torch.sin(ang_h) * scale_h).to(torch.float32)       # (H, H)

    # Inverse along H uses C_h^T and S_h^T (same symmetric matrices).
    # Inverse along W from rfft half-spectrum applies Hermitian multiplicity weights:
    # 1 for DC (v=0) and Nyquist (v=W/2 when W even), 2 for interior frequencies.
    mult = torch.full((w_half, 1), 2.0, dtype=torch.float64)
    mult[0, 0] = 1.0
    if w % 2 == 0:
        mult[-1, 0] = 1.0
    v_col = torch.arange(w_half, dtype=torch.float64)[:, None]
    n_row = torch.arange(w, dtype=torch.float64)[None, :]
    ang_iw = 2.0 * math.pi * (v_col * n_row) / float(w)
    ic_w = (mult * torch.cos(ang_iw) * scale_w).to(torch.float32)   # (W_half, W)
    is_w = (-mult * torch.sin(ang_iw) * scale_w).to(torch.float32)  # (W_half, W)

    return {
        "c_w": c_w,
        "s_w": s_w,
        "c_h": c_h,
        "s_h": s_h,
        "ic_w": ic_w,
        "is_w": is_w,
    }


class FourierUnitDFT(nn.Module):
    """FourierUnit using precomputed Float32 1D DFT matrix multiplications."""

    def __init__(self, in_channels: int, out_channels: int, spatial_hw: tuple[int, int] = (64, 64)):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.spatial_h, self.spatial_w = int(spatial_hw[0]), int(spatial_hw[1])
        self.w_half = self.spatial_w // 2 + 1
        self.conv_layer = nn.Conv2d(
            in_channels * 2, out_channels * 2, kernel_size=1, stride=1, padding=0, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)

        mats = _build_dft_matrices(self.spatial_h, self.spatial_w)
        for name, tensor in mats.items():
            self.register_buffer(name, tensor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 2D ortho RFFT via separable 1D matrix multiplications
        z_r = torch.matmul(x, self.c_w)
        z_i = torch.matmul(x, self.s_w)

        x_r = torch.matmul(self.c_h, z_r) + torch.matmul(self.s_h, z_i)
        x_i = torch.matmul(self.c_h, z_i) - torch.matmul(self.s_h, z_r)

        # Interleave real & imag along channel axis: (B, C, 2, H, W_half) -> (B, 2*C, H, W_half)
        ffted = torch.stack((x_r, x_i), dim=2).reshape(
            -1, self.in_channels * 2, self.spatial_h, self.w_half
        )
        ffted = self.relu(self.bn(self.conv_layer(ffted)))

        # Unpack real & imag: (B, C, 2, H, W_half)
        ffted = ffted.reshape(-1, self.out_channels, 2, self.spatial_h, self.w_half)
        y_r = ffted[:, :, 0, :, :]
        y_i = ffted[:, :, 1, :, :]

        # 2D ortho IRFFT via separable 1D matrix multiplications
        zr_inv = torch.matmul(self.c_h, y_r) - torch.matmul(self.s_h, y_i)
        zi_inv = torch.matmul(self.c_h, y_i) + torch.matmul(self.s_h, y_r)
        out = torch.matmul(zr_inv, self.ic_w) + torch.matmul(zi_inv, self.is_w)
        return out


class SpectralTransformDFT(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, spatial_hw: tuple[int, int] = (64, 64)):
        super().__init__()
        half_ch = out_channels // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, half_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(half_ch),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnitDFT(half_ch, half_ch, spatial_hw=spatial_hw)
        self.conv2 = nn.Conv2d(half_ch, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        out = x + self.fu(x)
        return self.conv2(out)


class FFCBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
        spatial_hw: tuple[int, int] = (64, 64),
    ):
        super().__init__()
        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout

        self.convl2l = (
            nn.Identity()
            if in_cl == 0 or out_cl == 0
            else nn.Conv2d(in_cl, out_cl, kernel_size, stride, padding, bias=False, padding_mode="reflect")
        )
        self.convl2g = (
            nn.Identity()
            if in_cl == 0 or out_cg == 0
            else nn.Conv2d(in_cl, out_cg, kernel_size, stride, padding, bias=False, padding_mode="reflect")
        )
        self.convg2l = (
            nn.Identity()
            if in_cg == 0 or out_cl == 0
            else nn.Conv2d(in_cg, out_cl, kernel_size, stride, padding, bias=False, padding_mode="reflect")
        )
        self.convg2g = (
            nn.Identity()
            if in_cg == 0 or out_cg == 0
            else SpectralTransformDFT(in_cg, out_cg, spatial_hw=spatial_hw)
        )

    def forward(self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor]):
        if isinstance(x, tuple):
            x_l, x_g = x
        else:
            x_l, x_g = x, None

        if self.ratio_gout == 0.0:
            return self.convl2l(x_l)

        if self.ratio_gin == 0.0:
            return self.convl2l(x_l), self.convl2g(x_l)

        out_l = self.convl2l(x_l) + self.convg2l(x_g)
        out_g = self.convl2g(x_l) + self.convg2g(x_g)
        return out_l, out_g


class FFCBNAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
        spatial_hw: tuple[int, int] = (64, 64),
    ):
        super().__init__()
        self.ffc = FFCBlock(
            in_channels,
            out_channels,
            kernel_size,
            ratio_gin,
            ratio_gout,
            stride=stride,
            padding=padding,
            spatial_hw=spatial_hw,
        )
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.bn_l = nn.Identity() if out_cl == 0 else nn.BatchNorm2d(out_cl)
        self.bn_g = nn.Identity() if out_cg == 0 else nn.BatchNorm2d(out_cg)
        self.act_l = nn.Identity() if out_cl == 0 else nn.ReLU(inplace=True)
        self.act_g = nn.Identity() if out_cg == 0 else nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.ffc(x)
        if isinstance(out, tuple):
            x_l, x_g = out
            return self.act_l(self.bn_l(x_l)), self.act_g(self.bn_g(x_g))
        return self.act_l(self.bn_l(out))


class FFCResnetBlock(nn.Module):
    def __init__(self, dim: int, ratio_g: float = 0.75, spatial_hw: tuple[int, int] = (64, 64)):
        super().__init__()
        self.conv1 = FFCBNAct(
            dim, dim, kernel_size=3, ratio_gin=ratio_g, ratio_gout=ratio_g, padding=1, spatial_hw=spatial_hw
        )
        self.conv2 = FFCBNAct(
            dim, dim, kernel_size=3, ratio_gin=ratio_g, ratio_gout=ratio_g, padding=1, spatial_hw=spatial_hw
        )

    def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x_l, x_g = x
        id_l, id_g = x_l, x_g
        x_l, x_g = self.conv1((x_l, x_g))
        x_l, x_g = self.conv2((x_l, x_g))
        return id_l + x_l, id_g + x_g


class ConcatTupleLayer(nn.Module):
    def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return torch.cat(x, dim=1)


class BigLaMaGeneratorDFT(nn.Module):
    """Exact Big-LaMa FFCResNetGenerator + DefaultInpaintingTrainingModule wrapper."""

    def __init__(self, crop_size: int = CROP_SIZE):
        super().__init__()
        bottleneck_hw = (crop_size // 8, crop_size // 8)
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            FFCBNAct(4, 64, kernel_size=7, ratio_gin=0.0, ratio_gout=0.0, padding=0),
            FFCBNAct(64, 128, kernel_size=3, ratio_gin=0.0, ratio_gout=0.0, stride=2, padding=1),
            FFCBNAct(128, 256, kernel_size=3, ratio_gin=0.0, ratio_gout=0.0, stride=2, padding=1),
            FFCBNAct(256, 512, kernel_size=3, ratio_gin=0.0, ratio_gout=0.75, stride=2, padding=1),
        ]
        for _ in range(18):
            layers.append(FFCResnetBlock(512, ratio_g=0.75, spatial_hw=bottleneck_hw))
        layers.extend(
            [
                ConcatTupleLayer(),
                nn.ConvTranspose2d(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.ReflectionPad2d(3),
                nn.Conv2d(64, 3, kernel_size=7, padding=0),
                nn.Sigmoid(),
            ]
        )
        self.generator = nn.Module()
        self.generator.model = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked_img = image * (1.0 - mask)
        inp = torch.cat([masked_img, mask], dim=1)
        pred = self.generator.model(inp)
        return mask * pred + (1.0 - mask) * image


def build_dft_lama_from_jit(pt_path: Path, crop_size: int = CROP_SIZE) -> tuple[BigLaMaGeneratorDFT, torch.jit.ScriptModule]:
    jit_model = torch.jit.load(str(pt_path), map_location="cpu").eval()
    dft_model = BigLaMaGeneratorDFT(crop_size=crop_size).eval()
    sd = jit_model.state_dict()
    missing, unexpected = dft_model.load_state_dict(sd, strict=False)
    # Only the precomputed DFT matrix buffers should be missing; zero weights may be missing/unexpected.
    non_buffer_missing = [
        k for k in missing if not k.endswith((".c_w", ".s_w", ".c_h", ".s_h", ".ic_w", ".is_w"))
    ]
    if non_buffer_missing or unexpected:
        raise RuntimeError(
            f"State dict mismatch! missing={non_buffer_missing}, unexpected={unexpected}"
        )
    return dft_model, jit_model


# ---------------------------------------------------------------------------
# Metrics, Verification, and Helpers
# ---------------------------------------------------------------------------


def file_hashes(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def max_rss_mb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def compute_metrics(pred: np.ndarray, ref: np.ndarray, max_val: float = 1.0) -> dict[str, float]:
    diff = pred.astype(np.float64) - ref.astype(np.float64)
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(abs_diff))
    max_abs = float(np.max(abs_diff))
    rmse = math.sqrt(mse)
    psnr = 999.0 if mse <= 1e-20 else 10.0 * math.log10((max_val * max_val) / mse)
    return {
        "mae": mae,
        "rmse": rmse,
        "max_abs_diff": max_abs,
        "psnr_db": psnr,
    }


def compute_masked_ssim(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> float:
    """7x7 local box-window SSIM averaged over masked pixels across RGB channels."""
    p = pred.astype(np.float64)
    r = ref.astype(np.float64)
    m = mask > 0.5
    if not np.any(m):
        return 1.0
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    vals = []
    for ch in range(p.shape[2]):
        pc = p[:, :, ch]
        rc = r[:, :, ch]
        mu_p = uniform_filter(pc, size=7, mode="reflect")
        mu_r = uniform_filter(rc, size=7, mode="reflect")
        sig_p2 = np.maximum(0.0, uniform_filter(pc * pc, size=7, mode="reflect") - mu_p * mu_p)
        sig_r2 = np.maximum(0.0, uniform_filter(rc * rc, size=7, mode="reflect") - mu_r * mu_r)
        sig_pr = uniform_filter(pc * rc, size=7, mode="reflect") - mu_p * mu_r
        ssim_map = ((2.0 * mu_p * mu_r + c1) * (2.0 * sig_pr + c2)) / (
            (mu_p * mu_p + mu_r * mu_r + c1) * (sig_p2 + sig_r2 + c2)
        )
        vals.append(float(np.mean(ssim_map[m])))
    return float(np.mean(vals))


_COLORSPACE_MATRICES_TO_XYZ_D65 = {
    "sRGB": np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    ),
    "displayP3": np.array(
        [
            [0.4865709, 0.2656677, 0.1982173],
            [0.2289746, 0.6917385, 0.0792869],
            [0.0000000, 0.0451134, 1.0439444],
        ],
        dtype=np.float64,
    ),
    "adobeRGB1998": np.array(
        [
            [0.5767309, 0.1855540, 0.1881852],
            [0.2973769, 0.6273491, 0.0752741],
            [0.0270343, 0.0706872, 0.9911085],
        ],
        dtype=np.float64,
    ),
    # ProPhoto RGB (ROMM RGB) D50->D65 Bradford adapted to D65 reference white
    "proPhotoRGB": np.array(
        [
            [0.7976749, 0.1351917, 0.0313534],
            [0.2880402, 0.7118741, 0.0000857],
            [0.0000000, 0.0000000, 0.8252100],
        ],
        dtype=np.float64,
    ),
}


def _linearize_rgb(rgb: np.ndarray, color_space: str) -> np.ndarray:
    x = np.clip(rgb.astype(np.float64), 0.0, 1.0)
    if color_space in ("sRGB", "displayP3"):
        return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))
    if color_space == "adobeRGB1998":
        return np.power(x, 563.0 / 256.0)
    if color_space == "proPhotoRGB":
        return np.where(x < 16.0 / 512.0, x / 16.0, np.power(x, 1.8))
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _rgb_to_lab(rgb: np.ndarray, color_space: str = "sRGB") -> np.ndarray:
    lin = _linearize_rgb(rgb, color_space)
    mat = _COLORSPACE_MATRICES_TO_XYZ_D65.get(color_space, _COLORSPACE_MATRICES_TO_XYZ_D65["sRGB"])
    xyz = lin @ mat.T
    if color_space == "proPhotoRGB":
        white = np.array([0.9642, 1.0000, 0.8249], dtype=np.float64)
    else:
        white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    scaled = xyz / white[None, :]
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(scaled > eps, np.cbrt(scaled), (kappa * scaled + 16.0) / 116.0)
    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], axis=-1)


def compute_ciede2000_stats(
    pred_rgb: np.ndarray, ref_rgb: np.ndarray, color_space: str = "sRGB"
) -> dict[str, float]:
    """Compute mean and P95 CIEDE2000 over Nx3 RGB arrays in [0..1]."""
    if pred_rgb.size == 0:
        return {"mean": 0.0, "p95": 0.0}
    lab1 = _rgb_to_lab(pred_rgb, color_space)
    lab2 = _rgb_to_lab(ref_rgb, color_space)
    L1, a1, b1 = lab1[:, 0], lab1[:, 1], lab1[:, 2]
    L2, a2, b2 = lab2[:, 0], lab2[:, 1], lab2[:, 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = np.power(C_bar, 7)
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p
    prodC = C1p * C2p
    dhp = np.zeros_like(h1p)
    nz = prodC > 1e-12
    diff_h = h2p - h1p
    dhp = np.where(nz & (np.abs(diff_h) <= 180.0), diff_h, dhp)
    dhp = np.where(nz & (diff_h > 180.0), diff_h - 360.0, dhp)
    dhp = np.where(nz & (diff_h < -180.0), diff_h + 360.0, dhp)
    dHp = 2.0 * np.sqrt(prodC) * np.sin(np.radians(0.5 * dhp))

    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    hbp = np.where(
        ~nz,
        h1p + h2p,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * (h1p + h2p),
            np.where((h1p + h2p) < 360.0, 0.5 * (h1p + h2p + 360.0), 0.5 * (h1p + h2p - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hbp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbp))
        + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    Cbp7 = np.power(Cbp, 7)
    R_C = 2.0 * np.sqrt(Cbp7 / (Cbp7 + 25.0 ** 7))
    L50_2 = (Lbp - 50.0) ** 2
    S_L = 1.0 + (0.015 * L50_2) / np.sqrt(20.0 + L50_2)
    S_C = 1.0 + 0.045 * Cbp
    S_H = 1.0 + 0.015 * Cbp * T
    R_T = -np.sin(np.radians(2.0 * dtheta)) * R_C

    tL = dLp / S_L
    tC = dCp / S_C
    tH = dHp / S_H
    de00 = np.sqrt(np.maximum(0.0, tL * tL + tC * tC + tH * tH + R_T * tC * tH))
    return {"mean": float(np.mean(de00)), "p95": float(np.percentile(de00, 95))}


def load_image_uint16_rgb(path: Path) -> tuple[np.ndarray, int]:
    """Load an 8-bit or 16-bit TIFF/PNG into RGB uint16 [0..65535] plus source bit depth."""
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        arr = tifffile.imread(str(path))
    else:
        arr = np.array(Image.open(path))
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr), 16
    if arr.dtype == np.uint8:
        arr16 = np.round(arr.astype(np.float32) * (65535.0 / 255.0)).astype(np.uint16)
        return arr16, 8
    arr16 = np.round(np.clip(arr.astype(np.float32), 0.0, 1.0) * 65535.0).astype(np.uint16)
    return arr16, 16


def load_mask_binary(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff"):
        arr = tifffile.imread(str(path))
    else:
        arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return (arr > 0).astype(np.float32)


def crop_centered_on_bbox_512(
    img_f32: np.ndarray, mask_f32: np.ndarray, bbox: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Extract a 512x512 ROI centered on a specific defect bounding box."""
    h, w = mask_f32.shape
    cy = bbox["y"] + bbox["height"] // 2
    cx = bbox["x"] + bbox["width"] // 2

    if h >= CROP_SIZE:
        y0 = max(0, min(h - CROP_SIZE, cy - CROP_SIZE // 2))
        y1 = y0 + CROP_SIZE
    else:
        y0, y1 = 0, h

    if w >= CROP_SIZE:
        x0 = max(0, min(w - CROP_SIZE, cx - CROP_SIZE // 2))
        x1 = x0 + CROP_SIZE
    else:
        x0, x1 = 0, w

    img_crop = img_f32[y0:y1, x0:x1, :]
    mask_crop = mask_f32[y0:y1, x0:x1]

    pad_h = CROP_SIZE - img_crop.shape[0]
    pad_w = CROP_SIZE - img_crop.shape[1]
    if pad_h > 0 or pad_w > 0:
        img_crop = np.pad(img_crop, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        mask_crop = np.pad(mask_crop, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)

    return np.ascontiguousarray(img_crop), np.ascontiguousarray(mask_crop), (y0, x0, y1 - y0, x1 - x0)


def crop_or_pad_to_512(img_f32: np.ndarray, mask_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Extract or reflect-pad a 512x512 ROI centered on the mask bounding box."""
    h, w = mask_f32.shape
    ys, xs = np.where(mask_f32 > 0.5)
    if len(ys) == 0:
        cy, cx = h // 2, w // 2
    else:
        cy = (int(ys.min()) + int(ys.max())) // 2
        cx = (int(xs.min()) + int(xs.max())) // 2

    if h >= CROP_SIZE:
        y0 = max(0, min(h - CROP_SIZE, cy - CROP_SIZE // 2))
        y1 = y0 + CROP_SIZE
    else:
        y0, y1 = 0, h

    if w >= CROP_SIZE:
        x0 = max(0, min(w - CROP_SIZE, cx - CROP_SIZE // 2))
        x1 = x0 + CROP_SIZE
    else:
        x0, x1 = 0, w

    img_crop = img_f32[y0:y1, x0:x1, :]
    mask_crop = mask_f32[y0:y1, x0:x1]

    pad_h = CROP_SIZE - img_crop.shape[0]
    pad_w = CROP_SIZE - img_crop.shape[1]
    if pad_h > 0 or pad_w > 0:
        img_crop = np.pad(img_crop, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        mask_crop = np.pad(mask_crop, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)

    return np.ascontiguousarray(img_crop), np.ascontiguousarray(mask_crop), (y0, x0, y1 - y0, x1 - x0)


# ---------------------------------------------------------------------------
# Inference Runners
# ---------------------------------------------------------------------------


class MPSUint8Runner:
    """IOPaint-style uint8 crop round-trip runner on PyTorch MPS (or CPU fallback)."""

    name = "mps_uint8"

    def __init__(self, pt_path: Path):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = torch.jit.load(str(pt_path), map_location=self.device).eval()

    def _sync(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()

    def run_crop_u16(self, img_u16: np.ndarray, mask_f32: np.ndarray, blend_masked_only: bool = True) -> np.ndarray:
        """Simulates IOPaint uint8 quantization on crop entry & exit."""
        # Standard IOPaint receives uint8 crop: uint16 -> uint8
        crop_u8 = np.clip(np.round(img_u16.astype(np.float32) * (255.0 / 65535.0)), 0, 255).astype(np.uint8)
        img_norm = crop_u8.astype(np.float32) / 255.0  # (H, W, 3)
        mask_bin = (mask_f32 > 0.5).astype(np.float32)

        t_img = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        t_mask = torch.from_numpy(mask_bin[None, None, :, :]).to(self.device)

        with torch.no_grad():
            pred = self.model(t_img, t_mask)
            self._sync()
            res = pred[0].permute(1, 2, 0).detach().cpu().numpy()

        # IOPaint quantizes output to uint8:
        res_u8 = np.clip(res * 255.0, 0, 255).astype(np.uint8)
        res_u16 = np.round(res_u8.astype(np.float32) * (65535.0 / 255.0)).astype(np.uint16)

        if not blend_masked_only:
            # Full crop replacement (like IOPaint HDStrategy.CROP)
            return res_u16

        # Masked-only blend back onto original uint16
        m2 = mask_bin > 0.5
        out = img_u16.copy()
        out[m2] = res_u16[m2]
        return out


class MPSFloat32Runner:
    """Direct Float32 PyTorch MPS runner (zero uint8 rounding)."""

    name = "mps_fp32"

    def __init__(self, pt_path: Path):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = torch.jit.load(str(pt_path), map_location=self.device).eval()

    def _sync(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()

    def run_crop_f32(self, img_f32: np.ndarray, mask_f32: np.ndarray) -> np.ndarray:
        t_img = torch.from_numpy(img_f32.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        t_mask = torch.from_numpy((mask_f32 > 0.5).astype(np.float32)[None, None, :, :]).to(self.device)
        with torch.no_grad():
            pred = self.model(t_img, t_mask)
            self._sync()
            res = pred[0].permute(1, 2, 0).detach().cpu().numpy()
        return np.clip(res, 0.0, 1.0).astype(np.float32)

    def run_crop_u16(self, img_u16: np.ndarray, mask_f32: np.ndarray, feather_alpha: np.ndarray | None = None) -> np.ndarray:
        img_f32 = img_u16.astype(np.float32) / 65535.0
        res_f32 = self.run_crop_f32(img_f32, mask_f32)
        alpha = mask_f32 if feather_alpha is None else feather_alpha
        a3 = np.clip(alpha, 0.0, 1.0)[:, :, None]
        blended = img_f32 * (1.0 - a3) + res_f32 * a3
        res_u16 = np.round(np.clip(blended, 0.0, 1.0) * 65535.0).astype(np.uint16)
        # Preserve pixels where alpha == 0 bit-for-bit identical
        zero_mask = alpha == 0.0
        res_u16[zero_mask] = img_u16[zero_mask]
        return res_u16


class CoreMLFloat32Runner:
    """Core ML Float32 runner using TensorType float32 inputs/outputs (CPU_AND_GPU)."""

    name = "coreml_fp32"

    def __init__(self, model_path: Path):
        self.model_path = model_path
        if model_path.suffix == ".mlmodelc":
            self.model = ct.models.CompiledMLModel(
                str(model_path), compute_units=ct.ComputeUnit.CPU_AND_GPU
            )
        else:
            self.model = ct.models.MLModel(
                str(model_path), compute_units=ct.ComputeUnit.CPU_AND_GPU
            )

    def run_crop_f32(self, img_f32: np.ndarray, mask_f32: np.ndarray) -> np.ndarray:
        inp_img = np.ascontiguousarray(img_f32.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)
        inp_mask = np.ascontiguousarray((mask_f32 > 0.5).astype(np.float32)[None, None, :, :], dtype=np.float32)
        out = self.model.predict({"image": inp_img, "mask": inp_mask})
        pred = out["output"][0].transpose(1, 2, 0)
        return np.clip(pred, 0.0, 1.0).astype(np.float32)

    def run_crop_u16(self, img_u16: np.ndarray, mask_f32: np.ndarray, feather_alpha: np.ndarray | None = None) -> np.ndarray:
        img_f32 = img_u16.astype(np.float32) / 65535.0
        res_f32 = self.run_crop_f32(img_f32, mask_f32)
        alpha = mask_f32 if feather_alpha is None else feather_alpha
        a3 = np.clip(alpha, 0.0, 1.0)[:, :, None]
        blended = img_f32 * (1.0 - a3) + res_f32 * a3
        res_u16 = np.round(np.clip(blended, 0.0, 1.0) * 65535.0).astype(np.uint16)
        zero_mask = alpha == 0.0
        res_u16[zero_mask] = img_u16[zero_mask]
        return res_u16


# ---------------------------------------------------------------------------
# Core ML Export, Verification, and Compilation
# ---------------------------------------------------------------------------


def export_coreml(
    pt_path: Path,
    mlpackage_path: Path,
    compile_dir: Path,
    dft_mode: str = "matmul",
) -> dict[str, Any]:
    if not pt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {pt_path}")

    md5_hex, sha256_hex = file_hashes(pt_path)
    print(f"Checkpoint: {pt_path} ({pt_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  MD5   : {md5_hex} (expected {PINNED_BIG_LAMA_MD5})")
    print(f"  SHA256: {sha256_hex}")
    if md5_hex != PINNED_BIG_LAMA_MD5:
        raise RuntimeError(f"MD5 mismatch for {pt_path}: got {md5_hex}, expected {PINNED_BIG_LAMA_MD5}")

    rng = np.random.default_rng(2026)
    test_img_np = rng.uniform(0.0, 1.0, (1, 3, CROP_SIZE, CROP_SIZE)).astype(np.float32)
    test_mask_np = (rng.uniform(0.0, 1.0, (1, 1, CROP_SIZE, CROP_SIZE)) > 0.90).astype(np.float32)
    test_img_t = torch.from_numpy(test_img_np)
    test_mask_t = torch.from_numpy(test_mask_np)

    jit_model = torch.jit.load(str(pt_path), map_location="cpu").eval()
    with torch.no_grad():
        jit_ref = jit_model(test_img_t, test_mask_t).numpy()

    if dft_mode == "matmul":
        print("Reconstructing FFCResNetGenerator with Float32 1D DFT matrix multiplications...")
        dft_model, _ = build_dft_lama_from_jit(pt_path, crop_size=CROP_SIZE)
        with torch.no_grad():
            dft_out = dft_model(test_img_t, test_mask_t).numpy()
        dft_equiv = compute_metrics(dft_out, jit_ref, max_val=1.0)
        print(
            f"PyTorch DFT-MatMul vs Original JIT: max_abs_diff={dft_equiv['max_abs_diff']:.3e}, "
            f"PSNR={dft_equiv['psnr_db']:.2f} dB"
        )
        assert dft_equiv["max_abs_diff"] < 1e-3 and dft_equiv["psnr_db"] > 70.0
        with torch.no_grad():
            source_model = torch.jit.trace(dft_model, (test_img_t, test_mask_t)).eval()
    elif dft_mode == "direct":
        dft_equiv = None
        source_model = jit_model
    else:
        raise ValueError(f"Unknown dft_mode: {dft_mode}")

    print(f"Converting to Core ML Float32 MLProgram ({mlpackage_path})...")
    t_conv0 = time.perf_counter()
    mlmodel = ct.convert(
        source_model,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_AND_GPU,
        inputs=[
            ct.TensorType(name="image", shape=(1, 3, CROP_SIZE, CROP_SIZE), dtype=np.float32),
            ct.TensorType(name="mask", shape=(1, 1, CROP_SIZE, CROP_SIZE), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="output", dtype=np.float32)],
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.author = "SAIC-MDAL (Apache-2.0); DustGone Float32 Core ML export"
    mlmodel.license = "Apache-2.0"
    mlmodel.short_description = "Big-LaMa 512x512 Float32 Tensor I/O Inpainting Model"

    if mlpackage_path.exists():
        import shutil
        shutil.rmtree(mlpackage_path)
    mlpackage_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(mlpackage_path))
    conv_s = time.perf_counter() - t_conv0
    print(f"Saved {mlpackage_path} in {conv_s:.2f}s ({dir_size_bytes(mlpackage_path)/(1024*1024):.2f} MB)")

    # Compile to .mlmodelc via xcrun coremlcompiler
    compile_dir.mkdir(parents=True, exist_ok=True)
    mlmodelc_path = compile_dir / (mlpackage_path.stem + ".mlmodelc")
    if mlmodelc_path.exists():
        import shutil
        shutil.rmtree(mlmodelc_path)
    t_comp0 = time.perf_counter()
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(mlpackage_path), str(compile_dir)],
        check=True,
    )
    comp_s = time.perf_counter() - t_comp0
    print(f"Compiled {mlmodelc_path} in {comp_s:.2f}s ({dir_size_bytes(mlmodelc_path)/(1024*1024):.2f} MB)")

    # Verify compiled .mlmodelc inference (cold + warm latency + numerical match)
    t_load0 = time.perf_counter()
    compiled_runner = CoreMLFloat32Runner(mlmodelc_path)
    load_s = time.perf_counter() - t_load0

    img_hwc = test_img_np[0].transpose(1, 2, 0)
    mask_hw = test_mask_np[0, 0]

    t_cold0 = time.perf_counter()
    pred_cold = compiled_runner.run_crop_f32(img_hwc, mask_hw)
    cold_s = time.perf_counter() - t_cold0

    warm_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        pred_warm = compiled_runner.run_crop_f32(img_hwc, mask_hw)
        warm_times.append(time.perf_counter() - t0)

    coreml_vs_jit = compute_metrics(pred_warm.transpose(2, 0, 1)[None], jit_ref, max_val=1.0)
    print(
        f"Core ML (.mlmodelc) vs PyTorch JIT: max_abs_diff={coreml_vs_jit['max_abs_diff']:.3e}, "
        f"PSNR={coreml_vs_jit['psnr_db']:.2f} dB"
    )
    print(
        f"Core ML latency: load={load_s:.3f}s, cold={cold_s:.3f}s, "
        f"warm_median={np.median(warm_times)*1000:.1f}ms, RSS={max_rss_mb():.1f} MB"
    )
    if coreml_vs_jit["max_abs_diff"] >= 1e-3 or coreml_vs_jit["psnr_db"] <= 70.0:
        raise RuntimeError(f"Core ML numerical accuracy check failed: {coreml_vs_jit}")

    return {
        "dft_mode": dft_mode,
        "checkpoint_md5": md5_hex,
        "checkpoint_sha256": sha256_hex,
        "mlpackage_mb": dir_size_bytes(mlpackage_path) / (1024.0 * 1024.0),
        "mlmodelc_mb": dir_size_bytes(mlmodelc_path) / (1024.0 * 1024.0),
        "dft_equiv": dft_equiv,
        "coreml_vs_jit": coreml_vs_jit,
        "load_s": load_s,
        "cold_s": cold_s,
        "warm_ms_median": float(np.median(warm_times) * 1000.0),
        "peak_rss_mb": max_rss_mb(),
    }


# ---------------------------------------------------------------------------
# 16-bit Precision Benchmark & A/B Comparison
# ---------------------------------------------------------------------------


def make_synthetic_16bit_crops() -> list[dict[str, Any]]:
    """Deterministic 512x512 16-bit test crops covering gradients, deep shadows, highlights, and metal."""
    yy, xx = np.mgrid[0:CROP_SIZE, 0:CROP_SIZE].astype(np.float64)
    u = xx / (CROP_SIZE - 1)
    v = yy / (CROP_SIZE - 1)

    crops: list[dict[str, Any]] = []

    # 1. Smooth 16-bit studio gradient (classic banding case for uint8)
    grad = np.stack(
        [
            0.18 + 0.10 * u + 0.04 * v,
            0.20 + 0.09 * u + 0.03 * v,
            0.24 + 0.08 * u + 0.05 * v,
        ],
        axis=-1,
    )
    mask1 = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    mask1[((xx - 256) ** 2 + (yy - 256) ** 2) <= 14 ** 2] = 1.0
    mask1[((xx - 160) ** 2 + (yy - 320) ** 2) <= 7 ** 2] = 1.0
    crops.append({"name": "smooth_gradient", "clean": grad, "mask": mask1})

    # 2. Deep shadow surface (L in [0.01, 0.05] — uint8 has only ~10 discrete steps!)
    shadow = np.stack(
        [
            0.012 + 0.035 * (0.7 * u + 0.3 * v),
            0.013 + 0.034 * (0.7 * u + 0.3 * v),
            0.015 + 0.036 * (0.7 * u + 0.3 * v),
        ],
        axis=-1,
    )
    mask2 = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    mask2[((xx - 240) ** 2 + (yy - 240) ** 2) <= 12 ** 2] = 1.0
    crops.append({"name": "deep_shadow", "clean": shadow, "mask": mask2})

    # 3. Specular highlight ramp (L in [0.92, 0.995])
    highlight = np.stack(
        [
            0.920 + 0.072 * (0.5 * u + 0.5 * v),
            0.922 + 0.070 * (0.5 * u + 0.5 * v),
            0.925 + 0.068 * (0.5 * u + 0.5 * v),
        ],
        axis=-1,
    )
    mask3 = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    mask3[((xx - 270) ** 2 + (yy - 250) ** 2) <= 10 ** 2] = 1.0
    crops.append({"name": "specular_highlight", "clean": highlight, "mask": mask3})

    # 4. Brushed metal directional texture + curved hair defect
    rng = np.random.default_rng(1337)
    row_noise = rng.normal(0.0, 0.012, size=(CROP_SIZE, 1, 1))
    fine_striation = 0.008 * np.sin(2.0 * math.pi * yy / 3.5)[:, :, None]
    base_metal = (0.48 + 0.08 * u)[:, :, None] + row_noise + fine_striation
    metal = np.repeat(base_metal, 3, axis=2)
    mask4 = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    # Curved hair
    for t in np.linspace(0.0, 1.0, 200):
        px = int(round(180 + 150 * t))
        py = int(round(220 + 40 * math.sin(math.pi * t)))
        mask4[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2] = 1.0
    crops.append({"name": "brushed_metal_hair", "clean": metal, "mask": mask4})

    # Inject deterministic bright/dark dust inside mask to create dirty_u16
    for idx, c in enumerate(crops):
        clean_u16 = np.round(np.clip(c["clean"], 0.0, 1.0) * 65535.0).astype(np.uint16)
        dirty_u16 = clean_u16.copy()
        m = c["mask"] > 0.5
        if idx == 2:
            # Dark dust on bright highlight
            dirty_u16[m] = np.clip(clean_u16[m].astype(np.int32) - 28000, 0, 65535).astype(np.uint16)
        else:
            # Bright dust on mid/dark surface
            dirty_u16[m] = np.clip(clean_u16[m].astype(np.int32) + 26000, 0, 65535).astype(np.uint16)
        c["clean_u16"] = clean_u16
        c["dirty_u16"] = dirty_u16

    return crops


def _evaluate_pair(
    name: str,
    clean_u16: np.ndarray,
    dirty_u16: np.ndarray,
    mask_f32: np.ndarray,
    runners: list[Any],
    color_space: str = "sRGB",
) -> dict[str, Any]:
    clean_f32 = clean_u16.astype(np.float32) / 65535.0
    m_bool = mask_f32 > 0.5
    unmasked_bool = ~m_bool

    row: dict[str, Any] = {
        "name": name,
        "color_space": color_space,
        "mask_pixels": int(m_bool.sum()),
        "runners": {},
    }
    for runner in runners:
        t0 = time.perf_counter()
        if isinstance(runner, MPSUint8Runner):
            out_crop_u16 = runner.run_crop_u16(dirty_u16, mask_f32, blend_masked_only=False)
            t_single = (time.perf_counter() - t0) * 1000.0
            out_blend_u16 = runner.run_crop_u16(dirty_u16, mask_f32, blend_masked_only=True)
            elapsed_ms = t_single
        else:
            out_blend_u16 = runner.run_crop_u16(dirty_u16, mask_f32)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out_crop_u16 = out_blend_u16

        out_crop_f32 = out_crop_u16.astype(np.float32) / 65535.0
        out_blend_f32 = out_blend_u16.astype(np.float32) / 65535.0

        # Measure masked accuracy vs clean GT
        masked_metrics = compute_metrics(out_blend_f32[m_bool], clean_f32[m_bool], max_val=1.0)
        masked_ssim = compute_masked_ssim(out_blend_f32, clean_f32, mask_f32)
        de00 = compute_ciede2000_stats(out_blend_f32[m_bool], clean_f32[m_bool], color_space=color_space)
        masked_u16_max_err = int(np.max(np.abs(out_blend_u16[m_bool].astype(np.int32) - clean_u16[m_bool].astype(np.int32))))

        # Measure unmasked crop quantization error (full-crop replacement vs masked-only blend)
        unmasked_crop_metrics = compute_metrics(out_crop_f32[unmasked_bool], clean_f32[unmasked_bool], max_val=1.0)
        unmasked_crop_u16_max_err = int(
            np.max(np.abs(out_crop_u16[unmasked_bool].astype(np.int32) - clean_u16[unmasked_bool].astype(np.int32)))
        )
        unmasked_blend_u16_max_err = int(
            np.max(np.abs(out_blend_u16[unmasked_bool].astype(np.int32) - dirty_u16[unmasked_bool].astype(np.int32)))
        )
        # Count distinct tonal levels preserved in unmasked crop vs clean GT
        clean_levels = int(np.unique(clean_u16[unmasked_bool][:, 0]).size)
        crop_levels = int(np.unique(out_crop_u16[unmasked_bool][:, 0]).size)
        blend_levels = int(np.unique(out_blend_u16[unmasked_bool][:, 0]).size)

        row["runners"][runner.name] = {
            "latency_ms": elapsed_ms,
            "masked_psnr_db": masked_metrics["psnr_db"],
            "masked_ssim": masked_ssim,
            "masked_mae": masked_metrics["mae"],
            "masked_rmse": masked_metrics["rmse"],
            "masked_mae_16bit": masked_metrics["mae"] * 65535.0,
            "masked_rmse_16bit": masked_metrics["rmse"] * 65535.0,
            "masked_ciede2000_mean": de00["mean"],
            "masked_ciede2000_p95": de00["p95"],
            "masked_max_u16_err": masked_u16_max_err,
            "full_crop_unmasked_psnr_db": unmasked_crop_metrics["psnr_db"],
            "full_crop_unmasked_mae_16bit": unmasked_crop_metrics["mae"] * 65535.0,
            "full_crop_unmasked_max_u16_err": unmasked_crop_u16_max_err,
            "masked_blend_unmasked_max_u16_err": unmasked_blend_u16_max_err,
            "clean_unique_levels_r": clean_levels,
            "crop_unique_levels_r": crop_levels,
            "blend_unique_levels_r": blend_levels,
        }
    return row


def _select_representative_eval_crops(eval_dir: Path) -> list[dict[str, Any]]:
    """Select representative 512x512 crops from testdata/generated/eval covering all defect & surface cases."""
    targets = [
        ("bright_dust_matte_edge", "eval_01_mattePlastic_sRGB", 1),
        ("dark_dust_matte_text", "eval_01_mattePlastic_sRGB", 2),
        ("deep_shadow_bright_dust", "eval_01_mattePlastic_sRGB", 3),
        ("specular_highlight_dark_dust", "eval_02_glossyPlastic_displayP3", 4),
        ("curved_hair_glossy", "eval_02_glossyPlastic_displayP3", 12),
        ("fdm_print_crossing_hair", "eval_05_fdmPrint_sRGB", 1),
        ("fdm_print_deep_shadow_dust", "eval_05_fdmPrint_sRGB", 3),
        ("large_smudge_brushed_metal", "eval_04_brushedMetal_proPhotoRGB", 9),
    ]
    selected: list[dict[str, Any]] = []
    cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = {}
    for label, sd_name, defect_id in targets:
        sd = eval_dir / sd_name
        if not sd.exists():
            continue
        if sd_name not in cache:
            manifest = json.loads((sd / "manifest.json").read_text())
            clean_u16, _ = load_image_uint16_rgb(sd / "clean_gt.tiff")
            dirty_u16, _ = load_image_uint16_rgb(sd / "dirty_input.tiff")
            mask_f32 = load_mask_binary(sd / "gt_mask.png")
            cache[sd_name] = (clean_u16, dirty_u16, mask_f32, manifest)
        clean_u16, dirty_u16, mask_f32, manifest = cache[sd_name]
        defect = next((d for d in manifest["defects"] if d["id"] == defect_id), None)
        if defect is None:
            continue
        c_f32, m_crop, _ = crop_centered_on_bbox_512(
            clean_u16.astype(np.float32) / 65535.0, mask_f32, defect["bbox"]
        )
        d_f32, _, _ = crop_centered_on_bbox_512(
            dirty_u16.astype(np.float32) / 65535.0, mask_f32, defect["bbox"]
        )
        selected.append(
            {
                "name": f"{label} ({sd_name}#id{defect_id})",
                "color_space": manifest.get("colorSpace", "sRGB"),
                "clean_u16": np.round(c_f32 * 65535.0).astype(np.uint16),
                "dirty_u16": np.round(d_f32 * 65535.0).astype(np.uint16),
                "mask": m_crop,
            }
        )
    return selected


def run_compare_16bit(
    pt_path: Path,
    coreml_path: Path,
    eval_dir: Path | None,
    json_out: Path | None,
    representative_crops: bool = False,
) -> dict[str, Any]:
    runners: list[Any] = [MPSUint8Runner(pt_path), MPSFloat32Runner(pt_path)]
    if coreml_path.exists():
        runners.append(CoreMLFloat32Runner(coreml_path))
    else:
        print(f"Warning: {coreml_path} not found; skipping Core ML runner.")

    # Warmup all runners once on zeros so latencies reflect warm steady state (and measure cold separately)
    dummy_u16 = np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint16)
    dummy_m = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    dummy_m[250:260, 250:260] = 1.0
    cold_latencies_ms: dict[str, float] = {}
    for r in runners:
        t0 = time.perf_counter()
        r.run_crop_u16(dummy_u16, dummy_m)
        cold_latencies_ms[r.name] = (time.perf_counter() - t0) * 1000.0

    results = []
    if eval_dir is None:
        for c in make_synthetic_16bit_crops():
            results.append(
                _evaluate_pair(c["name"], c["clean_u16"], c["dirty_u16"], c["mask"], runners)
            )
    elif representative_crops:
        for c in _select_representative_eval_crops(eval_dir):
            results.append(
                _evaluate_pair(
                    c["name"],
                    c["clean_u16"],
                    c["dirty_u16"],
                    c["mask"],
                    runners,
                    color_space=c["color_space"],
                )
            )
    else:
        # Scan eval_dir for subdirectories or *_dirty.tiff / dirty_input.tiff pairs
        sample_dirs = sorted([p for p in eval_dir.iterdir() if p.is_dir()])
        for sd in sample_dirs:
            clean_p = sd / "clean_gt.tiff"
            dirty_p = sd / "dirty_input.tiff"
            mask_p = sd / "gt_mask.png"
            if not (clean_p.exists() and dirty_p.exists() and mask_p.exists()):
                continue
            cs = "sRGB"
            if (sd / "manifest.json").exists():
                cs = json.loads((sd / "manifest.json").read_text()).get("colorSpace", "sRGB")
            clean_u16, _ = load_image_uint16_rgb(clean_p)
            dirty_u16, _ = load_image_uint16_rgb(dirty_p)
            mask_f32 = load_mask_binary(mask_p)
            c_f32, m_crop, _ = crop_or_pad_to_512(clean_u16.astype(np.float32) / 65535.0, mask_f32)
            d_f32, _, _ = crop_or_pad_to_512(dirty_u16.astype(np.float32) / 65535.0, mask_f32)
            c_crop_u16 = np.round(c_f32 * 65535.0).astype(np.uint16)
            d_crop_u16 = np.round(d_f32 * 65535.0).astype(np.uint16)
            results.append(_evaluate_pair(sd.name, c_crop_u16, d_crop_u16, m_crop, runners, color_space=cs))

    # Aggregate means per runner
    aggregate: dict[str, Any] = {}
    if results:
        for rname in results[0]["runners"]:
            rows = [s["runners"][rname] for s in results]
            aggregate[rname] = {
                "warm_latency_ms_mean": float(np.mean([r["latency_ms"] for r in rows])),
                "warm_latency_ms_median": float(np.median([r["latency_ms"] for r in rows])),
                "masked_psnr_db_mean": float(np.mean([r["masked_psnr_db"] for r in rows])),
                "masked_ssim_mean": float(np.mean([r["masked_ssim"] for r in rows])),
                "masked_mae_mean": float(np.mean([r["masked_mae"] for r in rows])),
                "masked_rmse_mean": float(np.mean([r["masked_rmse"] for r in rows])),
                "masked_ciede2000_mean": float(np.mean([r["masked_ciede2000_mean"] for r in rows])),
                "masked_ciede2000_p95_mean": float(np.mean([r["masked_ciede2000_p95"] for r in rows])),
                "full_crop_unmasked_mae_16bit_mean": float(np.mean([r["full_crop_unmasked_mae_16bit"] for r in rows])),
                "clean_levels_mean": float(np.mean([r["clean_unique_levels_r"] for r in rows])),
                "crop_levels_mean": float(np.mean([r["crop_unique_levels_r"] for r in rows])),
            }

    mps_alloc_mb = (
        float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
        if torch.backends.mps.is_available()
        else 0.0
    )
    report = {
        "cold_latencies_ms": cold_latencies_ms,
        "peak_rss_mb": max_rss_mb(),
        "mps_allocated_mb": mps_alloc_mb,
        "aggregate": aggregate,
        "samples": results,
    }

    print("\n=== 16-bit Precision & Latency Comparison ===")
    print("Cold latencies (ms):", {k: round(v, 1) for k, v in cold_latencies_ms.items()})
    for s in results:
        print(f"\n[{s['name']}] mask_px={s['mask_pixels']} cs={s['color_space']}")
        for rname, m in s["runners"].items():
            print(
                f"  {rname:<12s} | {m['latency_ms']:6.1f} ms | "
                f"PSNR={m['masked_psnr_db']:5.2f} dB SSIM={m['masked_ssim']:.4f} "
                f"dE00={m['masked_ciede2000_mean']:.2f} (p95={m['masked_ciede2000_p95']:.2f}) | "
                f"unmasked-crop MAE={m['full_crop_unmasked_mae_16bit']:5.1f} u16 | "
                f"levels={m['clean_unique_levels_r']}->{m['crop_unique_levels_r']}"
            )
    if aggregate:
        print("\n=== Aggregate Mean ===")
        for rname, a in aggregate.items():
            print(
                f"  {rname:<12s} | warm_med={a['warm_latency_ms_median']:5.1f} ms | "
                f"PSNR={a['masked_psnr_db_mean']:5.2f} dB SSIM={a['masked_ssim_mean']:.4f} "
                f"dE00={a['masked_ciede2000_mean']:.2f} (p95={a['masked_ciede2000_p95_mean']:.2f}) | "
                f"unmasked MAE={a['full_crop_unmasked_mae_16bit_mean']:.1f} u16 | "
                f"levels={a['clean_levels_mean']:.0f}->{a['crop_levels_mean']:.0f}"
            )
    print(f"\nPeak RSS: {report['peak_rss_mb']:.1f} MB | MPS alloc: {mps_alloc_mb:.1f} MB")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2))
        print(f"Wrote JSON report: {json_out}")
    return report


def run_ab_crop(
    pt_path: Path,
    coreml_path: Path,
    image_path: Path,
    mask_path: Path,
    out_dir: Path,
    gt_path: Path | None = None,
) -> dict[str, Any]:
    dirty_u16, src_depth = load_image_uint16_rgb(image_path)
    mask_f32 = load_mask_binary(mask_path)
    dirty_f32 = dirty_u16.astype(np.float32) / 65535.0
    d_crop_f32, m_crop, (y0, x0, ch, cw) = crop_or_pad_to_512(dirty_f32, mask_f32)
    d_crop_u16 = np.round(d_crop_f32 * 65535.0).astype(np.uint16)

    runners: list[Any] = [MPSUint8Runner(pt_path), MPSFloat32Runner(pt_path)]
    if coreml_path.exists():
        runners.append(CoreMLFloat32Runner(coreml_path))

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "image": str(image_path),
        "mask": str(mask_path),
        "source_bit_depth": src_depth,
        "crop_origin_yx_hw": [y0, x0, ch, cw],
        "runners": {},
    }

    gt_crop_u16 = None
    if gt_path is not None and gt_path.exists():
        gt_u16, _ = load_image_uint16_rgb(gt_path)
        gt_crop_f32, _, _ = crop_or_pad_to_512(gt_u16.astype(np.float32) / 65535.0, mask_f32)
        gt_crop_u16 = np.round(gt_crop_f32 * 65535.0).astype(np.uint16)

    for r in runners:
        t0 = time.perf_counter()
        res_crop_u16 = r.run_crop_u16(d_crop_u16, m_crop)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_path = out_dir / f"{image_path.stem}_{r.name}.tiff"
        tifffile.imwrite(str(out_path), res_crop_u16, photometric="rgb")
        info: dict[str, Any] = {
            "output_tiff": str(out_path),
            "latency_ms": elapsed_ms,
        }
        if gt_crop_u16 is not None:
            m_bool = m_crop > 0.5
            info["masked_metrics"] = compute_metrics(
                res_crop_u16[m_bool].astype(np.float32) / 65535.0,
                gt_crop_u16[m_bool].astype(np.float32) / 65535.0,
            )
        summary["runners"][r.name] = info

    (out_dir / f"{image_path.stem}_ab_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DustGone LaMa 16-bit & Core ML Float32 Experiment CLI")
    ap.add_argument("--pt-path", type=Path, default=DEFAULT_PT_PATH)
    ap.add_argument("--mlpackage-path", type=Path, default=DEFAULT_MLPACKAGE_PATH)
    ap.add_argument("--coreml-path", type=Path, default=DEFAULT_MODEL_DIR / "LaMaFP32.mlmodelc")
    ap.add_argument("--dft-mode", choices=["matmul", "direct"], default="matmul",
                    help="How FourierUnit FFT is represented for Core ML export")
    ap.add_argument("--export-coreml", action="store_true",
                    help="Convert big-lama.pt to LaMaFP32.mlpackage, verify match, and compile .mlmodelc")
    ap.add_argument("--compare-16bit", action="store_true",
                    help="Benchmark MPS uint8 vs MPS Float32 vs Core ML Float32 on 16-bit crops")
    ap.add_argument("--eval-dir", type=Path, default=None,
                    help="Optional directory of evaluation pairs (clean_gt.tiff, dirty_input.tiff, gt_mask.png)")
    ap.add_argument("--representative-crops", action="store_true",
                    help="Evaluate 8 representative defect/surface crops from --eval-dir")
    ap.add_argument("--json-out", type=Path, default=None,
                    help="Optional JSON output path for --compare-16bit or --export-coreml")
    ap.add_argument("--run-ab-crop", action="store_true",
                    help="Run A/B crop comparison on a specific --image and --mask")
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--mask", type=Path, default=None)
    ap.add_argument("--gt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("build/ab_crops"))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not (args.export_coreml or args.compare_16bit or args.run_ab_crop):
        print("Specify at least one action: --export-coreml, --compare-16bit, or --run-ab-crop", file=sys.stderr)
        return 2

    if args.export_coreml:
        export_res = export_coreml(
            args.pt_path, args.mlpackage_path, args.coreml_path.parent, dft_mode=args.dft_mode
        )
        if args.json_out and not args.compare_16bit:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(export_res, indent=2))

    if args.compare_16bit:
        run_compare_16bit(
            args.pt_path,
            args.coreml_path,
            args.eval_dir,
            args.json_out,
            representative_crops=args.representative_crops,
        )

    if args.run_ab_crop:
        if args.image is None or args.mask is None:
            print("--run-ab-crop requires --image and --mask", file=sys.stderr)
            return 2
        run_ab_crop(args.pt_path, args.coreml_path, args.image, args.mask, args.out_dir, gt_path=args.gt)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
