#!/usr/bin/env python3
"""
DustGone v0.4.0 Experimental MicroInpaintANE Trainer & Core ML Exporter.

Architecture & Contract:
  - Fixed-shape Float16 [1, 4, 128, 128] -> Float16 [1, 3, 128, 128] ANE-friendly U-Net
    ("input": [R, G, B, mask] with masked pixels zeroed in [0, 1]; "restored": RGB in [0, 1]).
  - Compact ~18 MB FP16 model using strictly ANE-friendly Conv2d + BN + ReLU + Bilinear Upsample.
  - Trains on disjoint v4_train clean textures (angled FDM, brushed metal, shagreen, fabric,
    smooth bokeh) using L1 + Sobel gradient + Multi-Scale SSIM loss (batch_size=8 for 16 GB RAM).
  - Exports MicroInpaintANE.mlpackage (+ .sha256) to build/models/, compiles MicroInpaintANE.mlmodelc
    into ~/Library/Application Support/DustGone/Models/ (+ .sha256), and verifies >= 90% ANE ops
    and ms/patch latency via Swift MLComputePlan.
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
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import coremltools as ct

torch.set_num_threads(4)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_DIR = REPO_ROOT / "testdata" / "v4_corpus"
DEFAULT_MODELS_DIR = Path(
    os.environ.get("DUSTGONE_MODELS_DIR", os.path.expanduser("~/Library/Application Support/DustGone/Models"))
)
DEFAULT_BUILD_MODELS_DIR = REPO_ROOT / "build" / "models"


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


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


# ---------------------------------------------------------------------------
# Dataset: Disjoint v4_train / v4_val Clean Multi-Material + Defocus Patches
# ---------------------------------------------------------------------------

def _synthesize_fdm_patch(base_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w, _ = base_rgb.shape
    angle_deg = float(rng.uniform(0.0, 180.0))
    rad = math.radians(angle_deg)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    coord = xx * (-math.sin(rad)) + yy * math.cos(rad)
    period = float(rng.uniform(5.0, 14.0))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    u = (coord / period + 0.3 * np.sin(2.0 * math.pi * coord / (period * 5.0) + phase)) * (2.0 * math.pi)
    ridge = 0.55 * np.cos(u) - 0.18 * np.cos(2.0 * u)

    is_dark = rng.random() < 0.60
    if is_dark:
        tint = np.array([rng.uniform(0.04, 0.16), rng.uniform(0.04, 0.17), rng.uniform(0.05, 0.19)], dtype=np.float32)
        amp = float(rng.uniform(0.022, 0.068))
    else:
        tint = np.array([rng.uniform(0.55, 0.85), rng.uniform(0.54, 0.84), rng.uniform(0.52, 0.82)], dtype=np.float32)
        amp = float(rng.uniform(0.030, 0.085))
    tex = base_rgb - cv2.GaussianBlur(base_rgb, (21, 21), 5.0)
    out = tint[None, None, :] + 0.18 * tex + (amp * ridge)[..., None]
    return np.clip(out, 0.01, 0.99).astype(np.float32)


class CleanMultiMatInpaintDataset(Dataset):
    """
    Loads clean raw photos from disjoint split ('v4_train' or 'v4_val') in SOURCES_AND_LICENSES.json
    and generates 128x128 RGB patches across angled FDM, brushed metal, shagreen, fabric,
    glossy lacquer, and defocused smooth bokeh with realistic dust/hair masks.
    """

    def __init__(self, corpus_dir: Path, split: str = "v4_train", samples_per_epoch: int = 2400, seed: int = 42):
        self.samples_per_epoch = samples_per_epoch
        self.split = split
        self.seed = seed
        self.images: list[tuple[str, np.ndarray]] = []

        src_json = corpus_dir / "SOURCES_AND_LICENSES.json"
        if not src_json.exists():
            raise RuntimeError(f"Missing {src_json}. Run train_dustseg_ane.py --prepare-corpus first.")
        doc = json.loads(src_json.read_text())
        for e in doc.get("sources", []):
            if e.get("split") != split:
                continue
            cat = e.get("category", "")
            if cat == "real_dirty_test":
                continue
            p = corpus_dir / e["file"]
            if not p.exists():
                continue
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None or min(bgr.shape[:2]) < 192:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            self.images.append((cat, rgb))

        if not self.images:
            raise RuntimeError(f"No clean source images found for split={split} in {corpus_dir}")
        print(f"Loaded {len(self.images)} disjoint '{split}' raw textures for MicroInpaintANE.", flush=True)

    def __len__(self) -> int:
        return self.samples_per_epoch

    @staticmethod
    def _random_defect_mask(rng: np.random.Generator) -> np.ndarray:
        m = np.zeros((128, 128), dtype=np.float32)
        roll = float(rng.random())
        if roll < 0.45:
            # Tiny to medium dust specks (1.5-6 px radius)
            for _ in range(int(rng.integers(1, 5))):
                cx = int(rng.integers(14, 114))
                cy = int(rng.integers(14, 114))
                rx = int(rng.integers(2, 7))
                ry = int(rng.integers(2, 7))
                cv2.ellipse(m, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        elif roll < 0.80:
            # Curved hair / lint fiber (1-3 px, or wider defocused 4-6 px)
            x0, y0 = float(rng.uniform(16, 112)), float(rng.uniform(16, 112))
            ang = float(rng.uniform(0, 2.0 * math.pi))
            length = float(rng.uniform(22, 85))
            curv = float(rng.uniform(-0.85, 0.85))
            pts = []
            for t in np.linspace(0.0, 1.0, 20):
                px = x0 + t * length * math.cos(ang + curv * (t - 0.5))
                py = y0 + t * length * math.sin(ang + curv * (t - 0.5))
                pts.append([int(np.clip(px, 6, 121)), int(np.clip(py, 6, 121))])
            thick = int(rng.choice([1, 2, 2, 3, 4]))
            cv2.polylines(m, [np.array(pts, dtype=np.int32)], False, 1.0, thickness=thick)
        else:
            # Combined speck + wider bokeh blob (up to 10 px radius)
            cx = int(rng.integers(24, 104))
            cy = int(rng.integers(24, 104))
            rx = int(rng.integers(5, 11))
            ry = int(rng.integers(4, 10))
            cv2.ellipse(m, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        return m

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed * 100000 + idx) if self.split != "v4_train" else np.random.default_rng()
        cat, img = self.images[int(rng.integers(0, len(self.images)))]
        h, w, _ = img.shape

        # Sample rotated crop for directional invariance across 0..180 deg
        pad_sz = min(h, w, 240)
        y0 = int(rng.integers(0, max(1, h - pad_sz + 1)))
        x0 = int(rng.integers(0, max(1, w - pad_sz + 1)))
        patch = img[y0:y0 + pad_sz, x0:x0 + pad_sz]
        if pad_sz < 192:
            patch = cv2.resize(patch, (192, 192), interpolation=cv2.INTER_AREA)
        ph, pw, _ = patch.shape
        ang = float(rng.uniform(0.0, 180.0))
        M = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), ang, 1.0)
        rot = cv2.warpAffine(patch, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        cy, cx = ph // 2, pw // 2
        clean = rot[cy - 64:cy + 64, cx - 64:cx + 64].copy()

        # Synthesize angled FDM ridges (~25% of samples) or defocused smooth bokeh (~20% of samples)
        mode_roll = float(rng.random())
        if cat == "fdm_print" or mode_roll < 0.25:
            clean = _synthesize_fdm_patch(clean, rng)
        if mode_roll > 0.78:
            sigma = float(rng.uniform(1.5, 7.5))
            clean = cv2.GaussianBlur(clean, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)

        if rng.random() < 0.5:
            clean = np.fliplr(clean).copy()
        gain = float(rng.uniform(0.90, 1.10))
        clean = np.clip(clean * gain, 0.0, 1.0).astype(np.float32)

        mask = self._random_defect_mask(rng)
        known_rgb = clean * (1.0 - mask[..., None])

        inp4 = np.concatenate(
            [np.transpose(known_rgb, (2, 0, 1)), mask[None, ...]],
            axis=0,
        ).astype(np.float32)
        target3 = np.transpose(clean, (2, 0, 1)).astype(np.float32)
        mask1 = mask[None, ...].astype(np.float32)
        return torch.from_numpy(inp4), torch.from_numpy(mask1), torch.from_numpy(target3)


# ---------------------------------------------------------------------------
# Compact ANE-Friendly U-Net (~18 MB FP16)
# ---------------------------------------------------------------------------

class ANEResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.act2 = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act2(x + self.bn2(self.conv2(self.act1(self.bn1(self.conv1(x))))))


class MicroInpaintANE(nn.Module):
    """
    Fixed-shape Float16 [1, 4, 128, 128] -> [1, 3, 128, 128] ANE-friendly U-Net (~18 MB FP16).
    Input channels: [R, G, B, mask] with masked pixels zeroed in [0, 1].
    Output: restored RGB in [0, 1].
    """

    def __init__(self, base: int = 48):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(4, base, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(),
            ANEResBlock(base),
        )
        self.enc1 = nn.Sequential(nn.Conv2d(base, base * 2, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(base * 2), nn.ReLU(), ANEResBlock(base * 2))
        self.enc2 = nn.Sequential(nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(base * 4), nn.ReLU(), ANEResBlock(base * 4))
        self.enc3 = nn.Sequential(nn.Conv2d(base * 4, 256, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(), ANEResBlock(256))
        self.enc4 = nn.Sequential(nn.Conv2d(256, 384, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(384), nn.ReLU(), ANEResBlock(384))

        self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec4 = nn.Sequential(nn.Conv2d(384 + 256, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(), ANEResBlock(256))
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = nn.Sequential(nn.Conv2d(256 + base * 4, base * 4, 3, padding=1, bias=False), nn.BatchNorm2d(base * 4), nn.ReLU(), ANEResBlock(base * 4))
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = nn.Sequential(nn.Conv2d(base * 4 + base * 2, base * 2, 3, padding=1, bias=False), nn.BatchNorm2d(base * 2), nn.ReLU(), ANEResBlock(base * 2))
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = nn.Sequential(nn.Conv2d(base * 2 + base, base, 3, padding=1, bias=False), nn.BatchNorm2d(base), nn.ReLU(), ANEResBlock(base))
        self.head = nn.Conv2d(base, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        d4 = self.dec4(torch.cat([self.up4(s4), s3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), s2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), s1], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s0], dim=1))
        return torch.sigmoid(self.head(d1))


# ---------------------------------------------------------------------------
# Losses: L1 + Sobel Gradient + Multi-Scale SSIM
# ---------------------------------------------------------------------------

def _sobel_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3) * 0.25
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3) * 0.25
    return F.conv2d(x, kx.repeat(3, 1, 1, 1), padding=1, groups=3), F.conv2d(x, ky.repeat(3, 1, 1, 1), padding=1, groups=3)


def _ssim_single_scale(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(pred, 5, stride=1, padding=2)
    mu_y = F.avg_pool2d(target, 5, stride=1, padding=2)
    sig_x = F.avg_pool2d(pred * pred, 5, stride=1, padding=2) - mu_x * mu_x
    sig_y = F.avg_pool2d(target * target, 5, stride=1, padding=2) - mu_y * mu_y
    sig_xy = F.avg_pool2d(pred * target, 5, stride=1, padding=2) - mu_x * mu_y
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sig_x + sig_y + c2) + 1e-6)
    return torch.clamp(ssim_map, 0.0, 1.0).mean()


def multi_scale_ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    s1 = _ssim_single_scale(pred, target)
    p2 = F.avg_pool2d(pred, 2)
    t2 = F.avg_pool2d(target, 2)
    s2 = _ssim_single_scale(p2, t2)
    p4 = F.avg_pool2d(p2, 2)
    t4 = F.avg_pool2d(t2, 2)
    s4 = _ssim_single_scale(p4, t4)
    return 1.0 - (0.5 * s1 + 0.3 * s2 + 0.2 * s4)


def inpaint_loss(pred: torch.Tensor, mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dilated = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
    ring = torch.clamp(dilated - mask, 0.0, 1.0)

    l1_mask = torch.sum(torch.abs(pred - target) * mask) / torch.clamp(mask.sum() * 3.0, min=1.0)
    l1_ring = torch.sum(torch.abs(pred - target) * ring) / torch.clamp(ring.sum() * 3.0, min=1.0)
    l1_all = F.l1_loss(pred, target)

    px, py = _sobel_grad(pred)
    tx, ty = _sobel_grad(target)
    grad_l1 = torch.sum((torch.abs(px - tx) + torch.abs(py - ty)) * dilated) / torch.clamp(dilated.sum() * 3.0, min=1.0)

    ms_ssim = multi_scale_ssim_loss(pred, target)
    return 6.0 * l1_mask + 1.5 * l1_ring + 0.25 * l1_all + 2.5 * grad_l1 + 1.5 * ms_ssim


# ---------------------------------------------------------------------------
# Training & Evaluation
# ---------------------------------------------------------------------------

def evaluate_inpaint(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    psnrs = []
    l1s = []
    ssims = []
    with torch.no_grad():
        for inp4, mask1, target3 in loader:
            inp4 = inp4.to(device)
            mask1 = mask1.to(device)
            target3 = target3.to(device)
            pred = model(inp4)
            # Composite outside mask for PSNR/SSIM inside patch
            comp = target3 * (1.0 - mask1) + pred * mask1
            for b in range(pred.shape[0]):
                m = mask1[b] > 0.5
                if m.any():
                    diff = (comp[b] - target3[b])[:, m[0]]
                    mse = float(torch.mean(diff * diff).item())
                    l1 = float(torch.mean(torch.abs(diff)).item())
                    psnr = 99.0 if mse < 1e-10 else 10.0 * math.log10(1.0 / mse)
                    psnrs.append(psnr)
                    l1s.append(l1)
            ssims.append(float(_ssim_single_scale(comp, target3).item()))
    return {
        "val_masked_psnr_db": round(float(np.mean(psnrs)) if psnrs else 0.0, 2),
        "val_masked_l1": round(float(np.mean(l1s)) if l1s else 0.0, 5),
        "val_patch_ssim": round(float(np.mean(ssims)) if ssims else 0.0, 4),
    }


def train_inpaint(
    corpus_dir: Path,
    checkpoint_path: Path,
    epochs: int = 22,
    batch_size: int = 8,
    lr: float = 1.2e-3,
    samples_per_epoch: int = 2400,
    device_req: str = "auto",
) -> dict[str, Any]:
    device = pick_device(device_req)
    model = MicroInpaintANE(base=48).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    fp16_mb = n_params * 2.0 / (1024 * 1024)
    print(f"Training MicroInpaintANE on device={device}, batch_size={batch_size}, epochs={epochs}, params={n_params:,} (~{fp16_mb:.2f} MB FP16)...", flush=True)

    train_ds = CleanMultiMatInpaintDataset(corpus_dir, split="v4_train", samples_per_epoch=samples_per_epoch)
    val_ds = CleanMultiMatInpaintDataset(corpus_dir, split="v4_val", samples_per_epoch=320, seed=999)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0
    best_metrics: dict[str, Any] = {}

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0
        for inp4, mask1, target3 in train_loader:
            inp4, mask1, target3 = inp4.to(device), mask1.to(device), target3.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(inp4)
            loss = inpaint_loss(pred, mask1, target3)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running_loss += float(loss.item())
            steps += 1
        sched.step()

        val_m = evaluate_inpaint(model, val_loader, device)
        dt = time.perf_counter() - t0
        print(
            f"Epoch {ep:02d}/{epochs} ({dt:.1f}s) | loss={running_loss/max(1,steps):.4f} | "
            f"val_masked_PSNR={val_m['val_masked_psnr_db']:.2f} dB | "
            f"val_masked_L1={val_m['val_masked_l1']:.5f} | val_SSIM={val_m['val_patch_ssim']:.4f}",
            flush=True,
        )
        if val_m["val_masked_psnr_db"] > best_psnr:
            best_psnr = val_m["val_masked_psnr_db"]
            best_metrics = val_m
            torch.save({"model": model.state_dict(), "epoch": ep, "val_metrics": val_m, "version": "0.4.0"}, checkpoint_path)

    checkpoint_path.with_suffix(".val_metrics.json").write_text(json.dumps(best_metrics, indent=2))
    print(f"Saved best checkpoint -> {checkpoint_path} (best_val_masked_PSNR={best_psnr:.2f} dB)")
    return best_metrics


# ---------------------------------------------------------------------------
# Core ML Conversion + Swift MLComputePlan Verification
# ---------------------------------------------------------------------------

def export_and_verify_coreml(checkpoint_path: Path, models_dir: Path, build_models_dir: Path) -> dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MicroInpaintANE(base=48).eval()
    model.load_state_dict(ckpt["model"])

    example = torch.randn(1, 4, 128, 128)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input", shape=(1, 4, 128, 128), dtype=np.float16)],
        outputs=[ct.TensorType(name="restored", dtype=np.float16)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    mlmodel.author = "DustGone v0.4.0"
    mlmodel.short_description = (
        "Experimental fixed-shape [1,4,128,128] FP16 ANE texture inpainter "
        "(input=[R,G,B,mask] with masked pixels zeroed -> restored RGB in [0,1])."
    )

    build_models_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = build_models_dir / "MicroInpaintANE.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    mlmodel.save(str(pkg_path))
    write_dir_sha256_manifest(pkg_path, build_models_dir / "MicroInpaintANE.mlpackage.sha256")

    dest_mc = models_dir / "MicroInpaintANE.mlmodelc"
    if dest_mc.exists():
        shutil.rmtree(dest_mc)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg_path), str(models_dir)], check=True)

    pkg_mb = round(dir_size_bytes(pkg_path) / (1024 * 1024), 2)
    mc_mb = round(dir_size_bytes(dest_mc) / (1024 * 1024), 2)

    swift_src = f'''
import Foundation
import CoreML

@main
struct VerifyMicroInpaint {{
    static func main() async throws {{
        let url = URL(fileURLWithPath: "{dest_mc}", isDirectory: true)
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
        let arr = try MLMultiArray(shape: [1, 4, 128, 128], dataType: .float16)
        let fp = try MLDictionaryFeatureProvider(dictionary: ["input": arr])
        _ = try await model.prediction(from: fp)
        let t0 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<40 {{
            _ = try await model.prediction(from: fp)
        }}
        let t1 = CFAbsoluteTimeGetCurrent()
        let ms = (t1 - t0) * 1000.0 / 40.0
        let anePct = Double(aneOps) * 100.0 / Double(max(1, computeOps))
        let out: [String: Any] = [
            "totalOps": totalOps,
            "computeOps": computeOps,
            "aneOps": aneOps,
            "gpuOps": gpuOps,
            "cpuOps": cpuOps,
            "aneComputePct": (anePct * 10.0).rounded() / 10.0,
            "patchLatencyMs": (ms * 100.0).rounded() / 100.0,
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
        plan_info = json.loads(line)

    plan_info["mlpackage_mb"] = pkg_mb
    plan_info["mlmodelc_mb"] = mc_mb
    write_dir_sha256_manifest(dest_mc, models_dir / "MicroInpaintANE.mlmodelc.sha256")
    print(f"Compiled {dest_mc} | MLComputePlan={plan_info}")
    if plan_info["aneComputePct"] < 90.0:
        raise RuntimeError(f"MicroInpaintANE ANE compute % below 90%: {plan_info}")
    return plan_info


def main() -> None:
    parser = argparse.ArgumentParser(description="DustGone v0.4.0 MicroInpaintANE Trainer & Exporter")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--export-coreml", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_BUILD_MODELS_DIR / "micro_inpaint_ane_best.pt")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--samples-per-epoch", type=int, default=2400)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = parser.parse_args()

    if not (args.train or args.export_coreml or args.all):
        parser.print_help()
        sys.exit(2)

    if args.all or args.train:
        train_inpaint(
            args.corpus_dir,
            args.checkpoint,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            samples_per_epoch=args.samples_per_epoch,
            device_req=args.device,
        )
    if args.all or args.export_coreml:
        export_and_verify_coreml(args.checkpoint, args.models_dir, DEFAULT_BUILD_MODELS_DIR)


if __name__ == "__main__":
    main()
