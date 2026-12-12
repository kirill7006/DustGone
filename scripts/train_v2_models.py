#!/usr/bin/env python3
"""
DustGone v0.2.0 ML Trainer & Core ML Exporter.

Owns:
  1. Model 1 — DualScaleDefectNet -> Sources/DustGoneCore/Resources/DustClassifierANE.mlpackage
     (FP16 mlprogram <= 500 KB, inputs: patch [B,8,64,64], features [B,16] -> logits [B,8])
  2. Model 2 (Block D) — MicroInpaintFP32 -> build/models/MicroInpaintFP32.mlmodelc
     (Float32 mlprogram ~8-15 MB, inputs: image [1,3,128,128], mask [1,1,128,128] -> output [1,3,128,128])
  3. Real-dev synthetic defect augmentation helper (prepare-real-dev) so real_dev macro photos
     can be processed through the exact Swift `dustgone dump-proposals` extractor with zero skew.

Never touches locked evaluation/test splits (`eval_v1`, `test_v2`, `real_test`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
from PIL import Image
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import coremltools as ct

torch.set_num_threads(4)

CLASS_NAMES = [
    "brightDust",            # 0
    "darkDust",              # 1
    "hairOrLint",            # 2
    "smudge",                # 3
    "cleanSurfaceTexture",   # 4
    "structuralEdgeOrBevel", # 5
    "textLogoOrBarcode",     # 6
    "specularGlare",         # 7
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

REAL_DEV_FILES = [
    ("anodized_carabiners.jpg", "metal", True),
    ("brushed_metal.jpg", "brushedMetal", False),
    ("fdm_3d_print.jpg", "fdmPrint", True),
    ("knurled_metal.jpg", "metal", True),
    ("molded_plastic.jpg", "mattePlastic", True),
    ("cast_beveled_metal.jpg", "metal", False),
    ("black_leather_macro.jpg", "complexTexture", False),
]


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Real-Dev Synthetic Defect Preparation (Zero-Skew via Swift dump-proposals)
# ---------------------------------------------------------------------------

def _draw_synthetic_defects(
    clean_rgb: np.ndarray,
    rng: np.random.Generator,
    n_bright: int = 12,
    n_dark: int = 10,
    n_hair: int = 7,
    n_smudge: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Pastes optical PSF-blurred dust, hairs/lint, and smudges onto a float32 [0,1] RGB image."""
    h, w, _ = clean_rgb.shape
    dirty = clean_rgb.copy()
    gt_mask = np.zeros((h, w), dtype=np.uint8)
    defects: list[dict[str, Any]] = []
    defect_id = 1

    def add_defect_record(dtype: str, mask_local: np.ndarray, x0: int, y0: int) -> None:
        nonlocal defect_id
        ys, xs = np.where(mask_local > 0)
        if len(xs) == 0:
            return
        bx0 = int(x0 + xs.min())
        by0 = int(y0 + ys.min())
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        defects.append({
            "id": defect_id,
            "type": dtype,
            "bbox": {"x": bx0, "y": by0, "width": bw, "height": bh},
            "area": int(len(xs)),
            "hardCaseFlags": [],
        })
        defect_id += 1

    margin = 48
    if w <= 2 * margin or h <= 2 * margin:
        margin = 16

    # Bright & dark dust specks
    for dtype, count in [("brightDust", n_bright), ("darkDust", n_dark)]:
        for _ in range(count):
            cx = int(rng.integers(margin, w - margin))
            cy = int(rng.integers(margin, h - margin))
            rx = float(rng.uniform(1.3, 5.2))
            ry = float(rng.uniform(1.1, 4.5))
            angle = float(rng.uniform(0, 180))
            pad = 20
            x0, y0 = max(0, cx - pad), max(0, cy - pad)
            x1, y1 = min(w, cx + pad), min(h, cy + pad)
            lh, lw = y1 - y0, x1 - x0
            yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
            dx = xx - (cx - x0)
            dy = yy - (cy - y0)
            rad = math.radians(angle)
            ca, sa = math.cos(rad), math.sin(rad)
            u = dx * ca + dy * sa
            v = -dx * sa + dy * ca
            dist2 = (u / rx) ** 2 + (v / ry) ** 2
            alpha = np.exp(-1.35 * dist2)
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=float(rng.uniform(0.55, 1.15)))
            alpha = np.clip(alpha, 0.0, 1.0)
            local_m = (alpha >= 0.22).astype(np.uint8)
            if local_m.sum() < 4:
                continue
            bg_patch = dirty[y0:y1, x0:x1]
            bg_luma = float(np.mean(bg_patch))
            if dtype == "brightDust":
                tint = np.array([1.0, 0.98, 0.94], dtype=np.float32)
                strength = float(rng.uniform(0.18, 0.68))
                target = np.clip(bg_patch + strength * tint[None, None, :], 0.0, 1.0)
            else:
                tint = np.array([0.04, 0.04, 0.05], dtype=np.float32)
                strength = float(rng.uniform(0.32, 0.80))
                target = bg_patch * (1.0 - strength) + tint[None, None, :] * strength
            a3 = alpha[..., None]
            dirty[y0:y1, x0:x1] = np.clip(bg_patch * (1.0 - a3) + target * a3, 0.0, 1.0)
            gt_mask[y0:y1, x0:x1] = np.maximum(gt_mask[y0:y1, x0:x1], local_m)
            add_defect_record(dtype, local_m, x0, y0)

    # Curved hairs / lint fibers (including low-contrast fibers!)
    for _ in range(n_hair):
        sx = float(rng.integers(margin, w - margin))
        sy = float(rng.integers(margin, h - margin))
        length = float(rng.uniform(28.0, 125.0))
        theta = float(rng.uniform(0, 2 * math.pi))
        curv = float(rng.uniform(-0.85, 0.85))
        n_pts = 24
        ts = np.linspace(0.0, 1.0, n_pts)
        pts = []
        for t in ts:
            ang = theta + curv * (t - 0.5)
            px = sx + t * length * math.cos(ang) + 8.0 * curv * math.sin(math.pi * t) * (-math.sin(theta))
            py = sy + t * length * math.sin(ang) + 8.0 * curv * math.sin(math.pi * t) * math.cos(theta)
            pts.append([int(round(px)), int(round(py))])
        pts_arr = np.array(pts, dtype=np.int32)
        min_x = max(0, int(pts_arr[:, 0].min()) - 12)
        min_y = max(0, int(pts_arr[:, 1].min()) - 12)
        max_x = min(w, int(pts_arr[:, 0].max()) + 13)
        max_y = min(h, int(pts_arr[:, 1].max()) + 13)
        if max_x - min_x < 8 or max_y - min_y < 8:
            continue
        canvas = np.zeros((max_y - min_y, max_x - min_x), dtype=np.float32)
        shifted = pts_arr - np.array([[min_x, min_y]], dtype=np.int32)
        thickness = int(rng.choice([1, 1, 2]))
        cv2.polylines(canvas, [shifted], False, 1.0, thickness=thickness, lineType=cv2.LINE_AA)
        sigma = float(rng.uniform(0.55, 1.05))
        alpha = cv2.GaussianBlur(canvas, (0, 0), sigmaX=sigma)
        alpha = np.clip(alpha * float(rng.uniform(0.45, 0.95)), 0.0, 1.0)
        local_m = (alpha >= 0.16).astype(np.uint8)
        if local_m.sum() < 8:
            continue
        bg_patch = dirty[min_y:max_y, min_x:max_x]
        bg_luma = float(np.mean(bg_patch))
        is_bright = (bg_luma < 0.45) or (rng.random() < 0.55)
        if is_bright:
            delta = float(rng.uniform(0.08, 0.35))
            color = np.array([1.0, 0.97, 0.93], dtype=np.float32) * min(1.0, bg_luma + delta)
            if rng.random() < 0.3:  # colored lint
                color = np.clip(color * rng.uniform(0.7, 1.2, size=3).astype(np.float32), 0.0, 1.0)
        else:
            delta = float(rng.uniform(0.10, 0.35))
            color = np.clip(bg_patch.mean(axis=(0, 1)) - delta, 0.02, 0.95)
        a3 = alpha[..., None]
        dirty[min_y:max_y, min_x:max_x] = np.clip(bg_patch * (1.0 - a3) + color * a3, 0.0, 1.0)
        gt_mask[min_y:max_y, min_x:max_x] = np.maximum(gt_mask[min_y:max_y, min_x:max_x], local_m)
        add_defect_record("hairOrLint", local_m, min_x, min_y)

    # Subtle smudges
    for _ in range(n_smudge):
        cx = int(rng.integers(margin, w - margin))
        cy = int(rng.integers(margin, h - margin))
        rx = float(rng.uniform(8.0, 18.0))
        ry = float(rng.uniform(6.0, 14.0))
        pad = 36
        x0, y0 = max(0, cx - pad), max(0, cy - pad)
        x1, y1 = min(w, cx + pad), min(h, cy + pad)
        lh, lw = y1 - y0, x1 - x0
        yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
        dist2 = ((xx - (cx - x0)) / rx) ** 2 + ((yy - (cy - y0)) / ry) ** 2
        alpha = np.exp(-0.9 * dist2) * float(rng.uniform(0.20, 0.40))
        local_m = (alpha >= 0.08).astype(np.uint8)
        if local_m.sum() < 24:
            continue
        bg_patch = dirty[y0:y1, x0:x1]
        blurred = cv2.GaussianBlur(bg_patch, (0, 0), sigmaX=3.5)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        target = np.clip(blurred + sign * float(rng.uniform(0.05, 0.12)), 0.0, 1.0)
        a3 = alpha[..., None]
        dirty[y0:y1, x0:x1] = np.clip(bg_patch * (1.0 - a3) + target * a3, 0.0, 1.0)
        gt_mask[y0:y1, x0:x1] = np.maximum(gt_mask[y0:y1, x0:x1], local_m)
        add_defect_record("smudge", local_m, x0, y0)

    return dirty, gt_mask, defects


def cmd_prepare_real_dev(args: argparse.Namespace) -> int:
    src_dir = Path(args.real_samples_dir)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    manifests: list[dict[str, Any]] = []
    meta_map: dict[str, Any] = {}

    sample_idx = 0
    for fname, surface, clean_neg_ok in REAL_DEV_FILES:
        img_path = src_dir / fname
        if not img_path.exists():
            print(f"[warn] missing real_dev file {img_path}, skipping", file=sys.stderr)
            continue
        pil = Image.open(img_path).convert("RGB")
        full_rgb = np.asarray(pil, dtype=np.float32) / 255.0
        fh, fw, _ = full_rgb.shape

        # Create 2 deterministic crops (up to 1024x1024) per real_dev image for rich coverage
        crops = []
        if fw <= 1152 and fh <= 1152:
            crops.append((0, 0, fw, fh))
        else:
            cw = min(1024, fw)
            ch = min(1024, fh)
            crops.append((0, 0, cw, ch))
            crops.append((max(0, fw - cw), max(0, fh - ch), cw, ch))

        for crop_i, (cx, cy, cw, ch) in enumerate(crops):
            sample_idx += 1
            sid = f"realdev_{Path(fname).stem}_{crop_i}"
            sdir = out_dir / sid
            sdir.mkdir(parents=True, exist_ok=True)

            clean_crop = full_rgb[cy:cy + ch, cx:cx + cw].copy()
            dirty_crop, gt_mask, defects = _draw_synthetic_defects(
                clean_crop, rng, n_bright=14, n_dark=12, n_hair=8, n_smudge=2
            )

            clean_u16 = np.clip(np.round(clean_crop * 65535.0), 0, 65535).astype(np.uint16)
            dirty_u16 = np.clip(np.round(dirty_crop * 65535.0), 0, 65535).astype(np.uint16)

            tifffile.imwrite(str(sdir / "clean_gt.tiff"), clean_u16, photometric="rgb")
            tifffile.imwrite(str(sdir / "dirty_input.tiff"), dirty_u16, photometric="rgb")
            Image.fromarray((gt_mask * 255).astype(np.uint8), mode="L").save(sdir / "gt_mask.png")

            manifest = {
                "sampleId": sid,
                "split": "real_dev_synth",
                "seed": int(args.seed + sample_idx),
                "width": int(cw),
                "height": int(ch),
                "bitDepth": 16,
                "colorSpace": "sRGB",
                "surface": surface,
                "cleanGTPath": "clean_gt.tiff",
                "dirtyInputPath": "dirty_input.tiff",
                "gtMaskPath": "gt_mask.png",
                "shadowLuminanceRange": [0.0, 0.2],
                "highlightLuminanceRange": [0.8, 1.0],
                "defectCount": len(defects),
                "totalDefectArea": int(gt_mask.sum()),
                "defects": defects,
            }
            (sdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            manifests.append(manifest)
            meta_map[sid] = {
                "sourceFile": fname,
                "surface": surface,
                "treatUnmatchedAsClean": clean_neg_ok,
            }

    dataset_manifest = {"split": "real_dev_synth", "samples": manifests}
    (out_dir / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")
    (out_dir / "real_dev_meta.json").write_text(json.dumps(meta_map, indent=2), encoding="utf-8")
    print(f"Prepared {len(manifests)} real_dev synthetic-dirty samples in {out_dir}")
    return 0


def cmd_prepare_smooth_synth(args: argparse.Namespace) -> int:
    """Generates clean studio-sweep / low-noise gradient samples with small sharp specks, step edges & specular bumps."""
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    manifests: list[dict[str, Any]] = []
    w, h = 512, 512

    for idx in range(6):
        sid = f"smooth_sweep_{idx:02d}"
        sdir = out_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base_l = float(rng.uniform(0.28, 0.58))
        gx = float(rng.uniform(-0.18, 0.18)) / w
        gy = float(rng.uniform(-0.14, 0.14)) / h
        clean = np.stack([
            base_l + gx * xx + gy * yy,
            base_l + gx * xx + gy * yy * 0.98,
            base_l + gx * xx + gy * yy * 0.95,
        ], axis=-1)
        # Add clean structural step edge + smooth specular highlight on half the samples
        if idx % 2 == 1:
            ex = int(rng.integers(140, 220))
            step = np.clip((xx - ex) / 3.0, 0.0, 1.0)[..., None]
            clean = clean * 0.55 + step * float(rng.uniform(0.30, 0.45))
            sx, sy = int(rng.integers(300, 420)), int(rng.integers(140, 380))
            ds2 = ((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * float(rng.uniform(11.0, 18.0)) ** 2)
            clean = np.clip(clean + 0.45 * np.exp(-ds2)[..., None], 0.0, 1.0)
        else:
            clean = np.clip(clean, 0.02, 0.96)

        # Tiny optional sensor noise (0 on first 3, tiny 0.002 on next 3)
        if idx >= 3:
            clean = np.clip(clean + rng.normal(0.0, 0.002, size=clean.shape).astype(np.float32), 0.0, 1.0)

        dirty = clean.copy()
        gt_mask = np.zeros((h, w), dtype=np.uint8)
        defects: list[dict[str, Any]] = []
        did = 1
        # Plant sharp compact specks (r=1.8..3.8) including subtle low-contrast ones
        for k in range(14):
            cx = int(rng.integers(32, w - 32))
            cy = int(rng.integers(32, h - 32))
            if idx % 2 == 1 and abs(cx - 180) < 55:
                continue
            rad = float(rng.uniform(1.8, 3.8))
            is_bright = (k % 2 == 0)
            amp = float(rng.uniform(0.10, 0.34)) if k < 11 else float(rng.uniform(0.045, 0.08))
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            alpha = np.clip(1.0 - np.maximum(0.0, dist - (rad - 0.8)) / 1.4, 0.0, 1.0)
            local_m = (alpha >= 0.25).astype(np.uint8)
            if local_m.sum() < 4:
                continue
            delta = amp if is_bright else -amp
            dirty = np.clip(dirty + delta * alpha[..., None], 0.0, 1.0)
            gt_mask = np.maximum(gt_mask, local_m)
            ys, xs = np.where(local_m > 0)
            defects.append({
                "id": did,
                "type": "brightDust" if is_bright else "darkDust",
                "bbox": {"x": int(xs.min()), "y": int(ys.min()), "width": int(xs.max() - xs.min() + 1), "height": int(ys.max() - ys.min() + 1)},
                "area": int(len(xs)),
                "hardCaseFlags": [],
            })
            did += 1

        # Also plant 2 curved hairs on smooth-gradient samples for Medoid-centered hair recall
        if idx % 2 == 0:
            for h_i in range(2):
                sx = float(rng.integers(80, w - 160))
                sy = float(rng.integers(80, h - 160))
                ang = float(rng.uniform(0, 2 * math.pi))
                length = float(rng.uniform(55.0, 110.0))
                curv = float(rng.uniform(-0.7, 0.7))
                pts = []
                for t in np.linspace(0.0, 1.0, 24):
                    px = sx + t * length * math.cos(ang + curv * (t - 0.5)) + 10.0 * curv * math.sin(math.pi * t) * (-math.sin(ang))
                    py = sy + t * length * math.sin(ang + curv * (t - 0.5)) + 10.0 * curv * math.sin(math.pi * t) * math.cos(ang)
                    pts.append([int(np.clip(px, 12, w - 12)), int(np.clip(py, 12, h - 12))])
                pts_arr = np.array(pts, dtype=np.int32)
                h_canvas = np.zeros((h, w), dtype=np.float32)
                cv2.polylines(h_canvas, [pts_arr], False, 1.0, thickness=2, lineType=cv2.LINE_AA)
                alpha = np.clip(cv2.GaussianBlur(h_canvas, (0, 0), sigmaX=0.75), 0.0, 1.0)
                local_m = (alpha >= 0.20).astype(np.uint8)
                if local_m.sum() >= 12:
                    delta = 0.24 if h_i == 0 else -0.22
                    dirty = np.clip(dirty + delta * alpha[..., None], 0.0, 1.0)
                    gt_mask = np.maximum(gt_mask, local_m)
                    ys, xs = np.where(local_m > 0)
                    defects.append({
                        "id": did,
                        "type": "hairOrLint",
                        "bbox": {"x": int(xs.min()), "y": int(ys.min()), "width": int(xs.max() - xs.min() + 1), "height": int(ys.max() - ys.min() + 1)},
                        "area": int(len(xs)),
                        "hardCaseFlags": [],
                    })
                    did += 1

        clean_u16 = np.clip(np.round(clean * 65535.0), 0, 65535).astype(np.uint16)
        dirty_u16 = np.clip(np.round(dirty * 65535.0), 0, 65535).astype(np.uint16)
        tifffile.imwrite(str(sdir / "clean_gt.tiff"), clean_u16, photometric="rgb")
        tifffile.imwrite(str(sdir / "dirty_input.tiff"), dirty_u16, photometric="rgb")
        Image.fromarray((gt_mask * 255).astype(np.uint8), mode="L").save(sdir / "gt_mask.png")

        manifest = {
            "sampleId": sid,
            "split": "smooth_synth",
            "seed": int(args.seed + idx),
            "width": w,
            "height": h,
            "bitDepth": 16,
            "colorSpace": "sRGB",
            "surface": "glossyPlastic" if idx % 2 == 1 else "mattePlastic",
            "cleanGTPath": "clean_gt.tiff",
            "dirtyInputPath": "dirty_input.tiff",
            "gtMaskPath": "gt_mask.png",
            "shadowLuminanceRange": [0.0, 0.2],
            "highlightLuminanceRange": [0.8, 1.0],
            "defectCount": len(defects),
            "totalDefectArea": int(gt_mask.sum()),
            "defects": defects,
        }
        (sdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifests.append(manifest)

    (out_dir / "dataset_manifest.json").write_text(json.dumps({"split": "smooth_synth", "samples": manifests}, indent=2), encoding="utf-8")
    print(f"Prepared {len(manifests)} smooth studio-sweep samples in {out_dir}")
    return 0


# ---------------------------------------------------------------------------
# Proposal Dataset Loader (compatible with Swift `dustgone dump-proposals`)
# ---------------------------------------------------------------------------

def _resolve_label_idx(raw_label: Any) -> int | None:
    if isinstance(raw_label, int):
        return raw_label if 0 <= raw_label < 8 else None
    if isinstance(raw_label, str):
        norm = raw_label.strip()
        if norm in CLASS_TO_IDX:
            return CLASS_TO_IDX[norm]
        low = norm.lower()
        mapping = {
            "brightdust": 0,
            "darkdust": 1,
            "hairorlint": 2,
            "hair": 2,
            "smudge": 3,
            "cleansurfacetexture": 4,
            "clean": 4,
            "structuraledgeorbevel": 5,
            "edge": 5,
            "textlogoorbarcode": 6,
            "text": 6,
            "specularglare": 7,
            "specular": 7,
        }
        return mapping.get(low)
    return None


def load_proposal_bundle(
    proposal_dir: Path,
    only_positives: bool = False,
    allow_unmatched_negatives_for_samples: set[str] | None = None,
    skip_ambiguous: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """
    Loads binary Float32 proposals exported by `dustgone dump-proposals`.
    Supports `metadata.json` (`patches.f32`, `features.f32`, `labels.i32`) as well as `.bin`/`.npy`.
    """
    if not proposal_dir.exists():
        raise FileNotFoundError(f"Proposal dir not found: {proposal_dir}")

    index_candidates = [
        proposal_dir / "metadata.json",
        proposal_dir / "index.json",
        proposal_dir / "proposals_index.json",
        proposal_dir / "proposals.json",
        proposal_dir / "manifest.json",
    ]
    index_path = next((p for p in index_candidates if p.exists()), None)
    if index_path is None:
        json_files = sorted(proposal_dir.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"No JSON index found in {proposal_dir}")
        index_path = json_files[0]

    meta = json.loads(index_path.read_text(encoding="utf-8"))

    if isinstance(meta, dict):
        items = meta.get("items") or meta.get("proposals") or meta.get("records") or meta.get("samples") or []
        patches_rel = meta.get("patchesFile") or meta.get("patchesBin") or meta.get("patchesPath") or "patches.f32"
        feats_rel = meta.get("featuresFile") or meta.get("featuresBin") or meta.get("featuresPath") or "features.f32"
        labels_rel = meta.get("labelsFile") or meta.get("labelsBin") or "labels.i32"
    elif isinstance(meta, list):
        items = meta
        patches_rel = "patches.f32"
        feats_rel = "features.f32"
        labels_rel = "labels.i32"
    else:
        raise ValueError(f"Unexpected index schema in {index_path}")

    n_total = len(items)
    if n_total == 0:
        return (
            np.zeros((0, 8, 64, 64), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            [],
        )

    patches_path = proposal_dir / patches_rel
    if not patches_path.exists():
        for cand in ["patches.f32", "patches.bin", "patches.npy", "patch.bin"]:
            if (proposal_dir / cand).exists():
                patches_path = proposal_dir / cand
                break
    feats_path = proposal_dir / feats_rel
    if not feats_path.exists():
        for cand in ["features.f32", "features.bin", "features.npy", "feat.bin"]:
            if (proposal_dir / cand).exists():
                feats_path = proposal_dir / cand
                break

    if patches_path.suffix == ".npy":
        patches_all = np.load(patches_path).astype(np.float32)
    else:
        patches_all = np.fromfile(patches_path, dtype=np.float32).reshape(n_total, 8, 64, 64)

    if feats_path.suffix == ".npy":
        feats_all = np.load(feats_path).astype(np.float32)
    else:
        feats_all = np.fromfile(feats_path, dtype=np.float32).reshape(n_total, 16)

    labels_bin = None
    if labels_rel and (proposal_dir / labels_rel).exists():
        labels_bin = np.fromfile(proposal_dir / labels_rel, dtype=np.int32)

    keep_indices: list[int] = []
    keep_labels: list[int] = []
    keep_items: list[dict[str, Any]] = []

    for i, rec in enumerate(items):
        if skip_ambiguous and rec.get("isAmbiguous", False):
            continue

        lbl = None
        for key in ("label", "labelIndex", "classIndex", "gtClassIndex"):
            if key in rec and rec[key] is not None and isinstance(rec[key], int):
                lbl = _resolve_label_idx(int(rec[key]))
                break
        if lbl is None:
            for key in ("labelName", "label", "gtClass", "semanticClass", "className", "targetClass"):
                if key in rec and rec[key] is not None:
                    lbl = _resolve_label_idx(rec[key])
                    if lbl is not None:
                        break
        if lbl is None and labels_bin is not None:
            lbl = _resolve_label_idx(int(labels_bin[i]))
        if lbl is None:
            continue

        is_pos = lbl < 4
        if only_positives and not is_pos:
            continue

        sample_id = str(rec.get("sampleId", ""))
        if not is_pos and allow_unmatched_negatives_for_samples is not None:
            if sample_id not in allow_unmatched_negatives_for_samples:
                # Check both sampleId prefix (realdev_<stem>_crop) and raw stem
                matched_clean = any(sample_id.startswith(f"realdev_{Path(fn).stem}") for fn in allow_unmatched_negatives_for_samples)
                if not matched_clean:
                    fvec = feats_all[i]
                    if max(float(fvec[9]), float(fvec[10]), float(fvec[13])) < 0.45:
                        continue

        keep_indices.append(i)
        keep_labels.append(lbl)
        keep_items.append(rec)

    if not keep_indices:
        return (
            np.zeros((0, 8, 64, 64), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            [],
        )

    idx_arr = np.array(keep_indices, dtype=np.int64)
    return (
        patches_all[idx_arr].copy(),
        feats_all[idx_arr].copy(),
        np.array(keep_labels, dtype=np.int64),
        keep_items,
    )


def load_real_dev_shield_negatives(
    proposal_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Extracts high-confidence real-world structural/text/specular/ridge negatives from unlabeled real_dev."""
    index_path = proposal_dir / "metadata.json"
    if not index_path.exists():
        return (
            np.zeros((0, 8, 64, 64), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            [],
        )
    meta = json.loads(index_path.read_text(encoding="utf-8"))
    items = meta.get("items", [])
    n_total = len(items)
    if n_total == 0:
        return (
            np.zeros((0, 8, 64, 64), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            [],
        )
    patches_all = np.fromfile(proposal_dir / "patches.f32", dtype=np.float32).reshape(n_total, 8, 64, 64)
    feats_all = np.fromfile(proposal_dir / "features.f32", dtype=np.float32).reshape(n_total, 16)

    keep_indices: list[int] = []
    keep_labels: list[int] = []
    keep_items: list[dict[str, Any]] = []
    for i, rec in enumerate(items):
        m_text = float(rec.get("meanTextShield", 0.0))
        m_edge = float(rec.get("meanEdgeShield", 0.0))
        m_spec = float(rec.get("meanSpecularShield", 0.0))
        m_tex = float(rec.get("meanTextureShield", 0.0))
        sid = str(rec.get("sampleId", ""))
        lbl = None
        if m_text >= 0.50:
            lbl = 6
        elif m_edge >= 0.50:
            lbl = 5
        elif m_spec >= 0.50:
            lbl = 7
        elif sid == "fdm_3d_print" and m_tex >= 0.45:
            lbl = 4
        if lbl is not None:
            keep_indices.append(i)
            keep_labels.append(lbl)
            keep_items.append(rec)

    if not keep_indices:
        return (
            np.zeros((0, 8, 64, 64), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            [],
        )
    idx_arr = np.array(keep_indices, dtype=np.int64)
    return (
        patches_all[idx_arr].copy(),
        feats_all[idx_arr].copy(),
        np.array(keep_labels, dtype=np.int64),
        keep_items,
    )


# ---------------------------------------------------------------------------
# Model 1: DualScaleDefectNet (<= 500 KB FP16)
# ---------------------------------------------------------------------------

class DSConvBlock(nn.Module):
    """Depthwise-separable Conv2d block + BatchNorm + SiLU."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = nn.SiLU(inplace=True)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.dw(x)))
        x = self.act2(self.bn2(self.pw(x)))
        return x


class DualScaleDefectNet(nn.Module):
    """
    Compact dual-scale CNN + tabular MLP (~145K params, ~315 KB FP16 mlpackage).
    Inputs:
      patch:    Float32 [B, 8, 64, 64] (0..2: 1x residual RGB, 3: 1x mask, 4..6: 3x context RGB, 7: 3x Scharr)
      features: Float32 [B, 16]        (16 normalized Stage 1 classical features)
    Output:
      logits:   Float32 [B, 8]
    """
    def __init__(self, num_classes: int = 8, dropout: float = 0.15):
        super().__init__()
        # 1x local branch (channels 0..3)
        self.b1_stem = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.b1_blocks = nn.Sequential(
            DSConvBlock(32, 56, stride=2),
            DSConvBlock(56, 72, stride=1),
            DSConvBlock(72, 96, stride=2),
            DSConvBlock(96, 112, stride=2),
        )

        # 3x context branch (channels 4..7)
        self.b3_stem = nn.Sequential(
            nn.Conv2d(4, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.b3_blocks = nn.Sequential(
            DSConvBlock(24, 44, stride=2),
            DSConvBlock(44, 64, stride=2),
            DSConvBlock(64, 80, stride=2),
        )

        # 16 tabular features branch
        self.feat_mlp = nn.Sequential(
            nn.Linear(16, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
        )

        # Fusion head: (112*2 + 80*2 + 64) = 448
        self.head = nn.Sequential(
            nn.Linear(448, 160, bias=False),
            nn.BatchNorm1d(160),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(160, 80),
            nn.SiLU(inplace=True),
            nn.Linear(80, num_classes),
        )
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

    def forward_raw(self, patch: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        p1 = patch[:, 0:4, :, :]
        p3 = patch[:, 4:8, :, :]

        f1 = self.b1_blocks(self.b1_stem(p1))
        f1_avg = f1.mean(dim=(2, 3))
        f1_max = f1.amax(dim=(2, 3))

        f3 = self.b3_blocks(self.b3_stem(p3))
        f3_avg = f3.mean(dim=(2, 3))
        f3_max = f3.amax(dim=(2, 3))

        ft = self.feat_mlp(features)
        fused = torch.cat([f1_avg, f1_max, f3_avg, f3_max, ft], dim=1)
        return self.head(fused)

    def forward(self, patch: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return self.forward_raw(patch, features) / self.temperature


class ProposalTorchDataset(Dataset):
    def __init__(self, patches: np.ndarray, feats: np.ndarray, labels: np.ndarray):
        self.patches = torch.from_numpy(np.ascontiguousarray(patches, dtype=np.float32))
        self.feats = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.patches[idx], self.feats[idx], self.labels[idx]


def _augment_batch_gpu(p: torch.Tensor) -> torch.Tensor:
    """Fast vectorized D4 dihedral + subtle photometric scale augmentation on batch [B, 8, 64, 64]."""
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        p = torch.rot90(p, k, dims=(2, 3))
    if torch.rand(1).item() < 0.5:
        p = torch.flip(p, dims=(3,))
    if torch.rand(1).item() < 0.5:
        p = torch.flip(p, dims=(2,))
    scale = 1.0 + (torch.rand((p.shape[0], 1, 1, 1), device=p.device, dtype=p.dtype) * 0.10 - 0.05)
    p = p.clone()
    p[:, 0:3] = p[:, 0:3] * scale
    p[:, 4:7] = torch.clamp(p[:, 4:7] * scale, 0.0, 1.0)
    return p


def _load_mining_weights(
    items: list[dict[str, Any]],
    labels: np.ndarray,
    mining_json: Path | None,
) -> np.ndarray:
    weights = np.ones(len(labels), dtype=np.float64)
    # Mild square-root-like balancing without over-inflating tiny smudge class
    counts = np.bincount(labels, minlength=8).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv_pow = np.power(counts.max() / counts, 0.38)
    inv_pow = np.clip(inv_pow, 1.0, 2.8)
    inv_pow[3] = min(inv_pow[3], 1.8)  # prevent smudge oversampling from polluting cleanSurfaceTexture
    for i, lbl in enumerate(labels):
        weights[i] *= inv_pow[lbl]
        if lbl in (0, 1, 2):
            weights[i] *= 1.30
        if lbl < 4 and str(items[i].get("surface", "")) in ("complexTexture", "fdmPrint"):
            weights[i] *= 1.45

    if mining_json is None or not mining_json.exists():
        return weights

    mine = json.loads(mining_json.read_text(encoding="utf-8"))
    hard_keys: set[tuple[str, int]] = set()
    hard_rects: dict[str, list[tuple[int, int, int, int]]] = {}
    all_entries = (
        mine.get("hardNegatives", [])
        + mine.get("falsePositives", [])
        + mine.get("missedDefects", [])
        + mine.get("failures", [])
    )
    for entry in all_entries:
        sid = str(entry.get("sampleId", ""))
        cidx = entry.get("candidateIndex", entry.get("index"))
        if cidx is not None:
            hard_keys.add((sid, int(cidx)))
        box = entry.get("bounds") or entry.get("bbox")
        if isinstance(box, dict):
            hard_rects.setdefault(sid, []).append((int(box["x"]), int(box["y"]), int(box["width"]), int(box["height"])))

    boosted = 0
    for i, rec in enumerate(items):
        sid = str(rec.get("sampleId", ""))
        cidx = rec.get("candidateIndex", rec.get("index"))
        hit = (cidx is not None and (sid, int(cidx)) in hard_keys)
        if not hit and sid in hard_rects and isinstance(rec.get("bounds"), dict):
            rb = rec["bounds"]
            rx, ry, rw, rh = int(rb["x"]), int(rb["y"]), int(rb["width"]), int(rb["height"])
            for hx, hy, hw, hh in hard_rects[sid]:
                ix0, iy0 = max(rx, hx), max(ry, hy)
                ix1, iy1 = min(rx + rw, hx + hw), min(ry + rh, hy + hh)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    min_area = min(rw * rh, hw * hh)
                    if min_area > 0 and (inter / min_area) >= 0.30:
                        hit = True
                        break
        if hit:
            weights[i] *= 3.0
            boosted += 1

    print(f"Mining oversample: boosted {boosted}/{len(items)} proposals by 3.0x from {mining_json}")
    return weights


def _evaluate_classifier(
    model: DualScaleDefectNet,
    loader: DataLoader,
    device: torch.device,
    conf_thresh: float = 0.75,
) -> dict[str, Any]:
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for p, f, y in loader:
            p = p.to(device)
            f = f.to(device)
            logits = model(p, f).cpu()
            all_logits.append(logits)
            all_labels.append(y)
    logits_t = torch.cat(all_logits, dim=0)
    labels_t = torch.cat(all_labels, dim=0)
    probs = F.softmax(logits_t, dim=1).numpy()
    preds = probs.argmax(axis=1)
    defect_sum = probs[:, :4].sum(axis=1)
    best_non_defect = probs[:, 4:].max(axis=1)
    is_pred_defect = (defect_sum >= 0.48) | (defect_sum >= best_non_defect)
    swift_conf = defect_sum

    y_np = labels_t.numpy()
    acc = float((preds == y_np).mean())
    is_gt_defect = y_np < 4
    is_confirmed = is_pred_defect & (swift_conf >= conf_thresh)

    tp = int(np.sum(is_gt_defect & is_confirmed))
    fp = int(np.sum((~is_gt_defect) & is_confirmed))
    fn = int(np.sum(is_gt_defect & (~is_confirmed)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    text_fp = int(np.sum((y_np == 6) & is_confirmed))
    edge_fp = int(np.sum((y_np == 5) & is_confirmed))
    glare_fp = int(np.sum((y_np == 7) & is_confirmed))
    tex_fp = int(np.sum((y_np == 4) & is_confirmed))
    hair_mask = y_np == 2
    hair_rec = float(np.mean(is_confirmed[hair_mask])) if np.any(hair_mask) else 1.0
    dust_mask = (y_np == 0) | (y_np == 1)
    dust_rec = float(np.mean(is_confirmed[dust_mask])) if np.any(dust_mask) else 1.0

    return {
        "accuracy": acc,
        "binaryPrecision": prec,
        "binaryRecall": rec,
        "dustRecall": dust_rec,
        "hairRecall": hair_rec,
        "fpText": text_fp,
        "fpEdge": edge_fp,
        "fpGlare": glare_fp,
        "fpTexture": tex_fp,
        "logits": logits_t,
        "labels": labels_t,
    }


def _fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Finds temperature T in [0.55, 1.30] balancing NLL calibration with high-conf precision/recall."""
    # Balanced NLL initialization
    y_np = labels.numpy()
    pos_idx = np.where(y_np < 4)[0]
    neg_idx = np.where(y_np >= 4)[0]
    if len(pos_idx) > 0 and len(neg_idx) > len(pos_idx):
        rng = np.random.default_rng(123)
        sub_neg = rng.choice(neg_idx, size=min(len(neg_idx), len(pos_idx) * 2), replace=False)
        bal_idx = np.concatenate([pos_idx, sub_neg])
        bal_logits = logits[bal_idx]
        bal_labels = labels[bal_idx]
    else:
        bal_logits = logits
        bal_labels = labels

    log_t = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=60)
    nll_fn = nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.60, 0.95)
        loss = nll_fn(bal_logits / t, bal_labels)
        loss.backward()
        return loss

    opt.step(closure)
    nll_t = float(torch.exp(log_t).clamp(0.60, 0.95).item())

    # Fine-tune T near nll_t for DustGone's confidenceAutoThreshold (~0.78)
    best_t = nll_t
    best_obj = -1e9
    for t in np.linspace(max(0.58, nll_t - 0.18), min(0.95, nll_t + 0.15), 21):
        probs = F.softmax(logits / float(t), dim=1).numpy()
        defect_sum = probs[:, :4].sum(axis=1)
        best_non = probs[:, 4:].max(axis=1)
        is_pred = ((defect_sum >= 0.48) | (defect_sum >= best_non)) & (defect_sum >= 0.78)
        is_gt = y_np < 4
        tp = int(np.sum(is_gt & is_pred))
        fp = int(np.sum((~is_gt) & is_pred))
        fn = int(np.sum(is_gt & (~is_pred)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        fp_text = int(np.sum((y_np == 6) & is_pred))
        obj = 0.48 * prec + 0.48 * rec - 0.03 * fp_text - 0.005 * fp
        if obj > best_obj:
            best_obj = obj
            best_t = float(t)
    return best_t


def export_classifier_coreml(model: DualScaleDefectNet, out_pkg: Path) -> int:
    model_cpu = model.cpu().eval()
    ex_patch = torch.zeros((1, 8, 64, 64), dtype=torch.float32)
    ex_feat = torch.zeros((1, 16), dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(model_cpu, (ex_patch, ex_feat))

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        inputs=[
            ct.TensorType(
                name="patch",
                shape=ct.Shape(shape=(ct.RangeDim(1, 64, default=1), 8, 64, 64)),
                dtype=np.float32,
            ),
            ct.TensorType(
                name="features",
                shape=ct.Shape(shape=(ct.RangeDim(1, 64, default=1), 16)),
                dtype=np.float32,
            ),
        ],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.author = "DustGone v0.2.0"
    mlmodel.short_description = "DualScaleDefectNet Stage 2 8-class defect classifier (FP16 ANE)"

    if out_pkg.exists():
        shutil.rmtree(out_pkg)
    out_pkg.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out_pkg))
    pkg_bytes = dir_size_bytes(out_pkg)

    # Verify xcrun coremlcompiler compile succeeds
    compile_tmp = Path("build/models/verify_classifier_compile")
    if compile_tmp.exists():
        shutil.rmtree(compile_tmp)
    compile_tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(out_pkg), str(compile_tmp)],
        check=True,
        capture_output=True,
        text=True,
    )
    shutil.rmtree(compile_tmp)

    # Numerical sanity check
    loaded = ct.models.MLModel(str(out_pkg), compute_units=ct.ComputeUnit.CPU_ONLY)
    rng = np.random.default_rng(42)
    tp = rng.uniform(0, 1, size=(1, 8, 64, 64)).astype(np.float32)
    tf = rng.uniform(0, 1, size=(1, 16)).astype(np.float32)
    with torch.no_grad():
        ref = model_cpu(torch.from_numpy(tp), torch.from_numpy(tf)).numpy()
    pred = loaded.predict({"patch": tp, "features": tf})["logits"]
    max_diff = float(np.max(np.abs(ref - pred)))
    print(f"Exported {out_pkg}: {pkg_bytes / 1024.0:.1f} KB, coremlcompiler OK, max FP16 diff={max_diff:.4e}")
    if pkg_bytes > 500 * 1024:
        raise RuntimeError(f"{out_pkg} exceeds 500 KB budget: {pkg_bytes} bytes")
    return pkg_bytes


def cmd_train_classifier(args: argparse.Namespace) -> int:
    device = pick_device(args.device)
    print(f"Training DualScaleDefectNet on device={device} (threads={torch.get_num_threads()})")

    tr_p, tr_f, tr_y, tr_items = load_proposal_bundle(Path(args.train_proposals))
    va_p, va_f, va_y, _ = load_proposal_bundle(Path(args.val_proposals))

    if args.real_dev_proposals:
        rd_dir = Path(args.real_dev_proposals)
        # Use ONLY known synthetic positives from real_dev_synth so existing real scuffs/dust never pollute clean negatives
        rd_p, rd_f, rd_y, rd_items = load_proposal_bundle(
            rd_dir,
            only_positives=True,
        )
        if len(rd_y) > 0:
            print(f"Merged {len(rd_y)} real_dev_synth positive proposals into training set")
            tr_p = np.concatenate([tr_p, rd_p], axis=0)
            tr_f = np.concatenate([tr_f, rd_f], axis=0)
            tr_y = np.concatenate([tr_y, rd_y], axis=0)
            tr_items = tr_items + rd_items

    if args.real_dev_unlabeled:
        ru_p, ru_f, ru_y, ru_items = load_real_dev_shield_negatives(Path(args.real_dev_unlabeled))
        if len(ru_y) > 0:
            print(f"Merged {len(ru_y)} real_dev structural/text/specular shield negatives into training set")
            tr_p = np.concatenate([tr_p, ru_p], axis=0)
            tr_f = np.concatenate([tr_f, ru_f], axis=0)
            tr_y = np.concatenate([tr_y, ru_y], axis=0)
            tr_items = tr_items + ru_items

    for ep_dir in getattr(args, "extra_proposals", []) or []:
        ep, ef, ey, eitems = load_proposal_bundle(Path(ep_dir))
        if len(ey) > 0:
            print(f"Merged {len(ey)} extra proposals from {ep_dir}")
            tr_p = np.concatenate([tr_p, ep], axis=0)
            tr_f = np.concatenate([tr_f, ef], axis=0)
            tr_y = np.concatenate([tr_y, ey], axis=0)
            tr_items = tr_items + eitems

    print(f"Dataset sizes: train={len(tr_y)} (counts={np.bincount(tr_y, minlength=8).tolist()}), "
          f"val={len(va_y)} (counts={np.bincount(va_y, minlength=8).tolist()})")

    sample_weights = _load_mining_weights(
        tr_items,
        tr_y,
        Path(args.mining_json) if args.mining_json else None,
    )
    weights_t = torch.from_numpy(sample_weights).float()

    tr_p_t = torch.from_numpy(np.ascontiguousarray(tr_p, dtype=np.float32)).to(device)
    tr_f_t = torch.from_numpy(np.ascontiguousarray(tr_f, dtype=np.float32)).to(device)
    tr_y_t = torch.from_numpy(np.ascontiguousarray(tr_y, dtype=np.int64)).to(device)

    val_ds = ProposalTorchDataset(va_p, va_f, va_y)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    model = DualScaleDefectNet(num_classes=8, dropout=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"DualScaleDefectNet parameters: {n_params:,}")

    # Suppress smudge/hair FP spillover onto clean/edge while lifting complexTexture/fdmPrint recall
    class_weights = torch.tensor([1.20, 1.20, 1.35, 0.90, 1.20, 1.35, 1.85, 1.35], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.005)
    bce_defect = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.45], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_score = -1.0
    best_state: dict[str, Any] | None = None
    best_metrics: dict[str, Any] = {}
    n_train = len(tr_y)
    bs = args.batch_size

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0
        epoch_idx = torch.multinomial(weights_t, n_train, replacement=True).to(device)
        for s0 in range(0, n_train, bs):
            bidx = epoch_idx[s0:s0 + bs]
            if len(bidx) < 2:
                continue
            p = _augment_batch_gpu(tr_p_t[bidx])
            f = tr_f_t[bidx]
            y = tr_y_t[bidx]
            optimizer.zero_grad()
            logits = model.forward_raw(p, f)
            ce_loss = criterion(logits, y)
            # Directly train defectProbSum = sigmoid(logsumexp(0..3) - logsumexp(4..7))
            defect_logit = torch.logsumexp(logits[:, :4], dim=1) - torch.logsumexp(logits[:, 4:], dim=1)
            is_def = (y < 4).to(logits.dtype)
            bin_loss = bce_defect(defect_logit, is_def)
            loss = ce_loss + 0.65 * bin_loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            n_seen += len(y)
        scheduler.step()

        val_m = _evaluate_classifier(model, val_loader, device)
        # Composite selection score prioritizing precision, zero text FPs, and hair/dust recall
        score = (
            0.36 * val_m["binaryPrecision"]
            + 0.36 * val_m["binaryRecall"]
            + 0.20 * val_m["hairRecall"]
            + 0.08 * val_m["accuracy"]
            - 0.01 * val_m["fpText"]
        )
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} loss={total_loss/max(1,n_seen):.4f} "
                f"val_acc={val_m['accuracy']:.3f} P={val_m['binaryPrecision']:.3f} "
                f"R={val_m['binaryRecall']:.3f} dustR={val_m['dustRecall']:.3f} "
                f"hairR={val_m['hairRecall']:.3f} fp[text={val_m['fpText']},edge={val_m['fpEdge']},glare={val_m['fpGlare']},tex={val_m['fpTexture']}]"
            )
        if epoch >= max(10, args.epochs // 3) and score >= best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {k: v for k, v in val_m.items() if k not in ("logits", "labels")}

    assert best_state is not None
    model.load_state_dict(best_state)

    # Temperature scaling on val_v2
    val_eval = _evaluate_classifier(model, val_loader, device)
    temp = _fit_temperature(val_eval["logits"], val_eval["labels"])
    model.temperature.fill_(temp)
    print(f"Calibrated temperature T={temp:.4f}; best val metrics={best_metrics}")

    ckpt_dir = Path("build/models")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.cpu().state_dict(), "temperature": temp, "val_metrics": best_metrics},
        ckpt_dir / "dual_scale_defect_net.pt",
    )

    out_pkg = Path(args.out_mlpackage)
    pkg_bytes = export_classifier_coreml(model, out_pkg)

    summary = {
        "params": n_params,
        "mlpackageBytes": pkg_bytes,
        "temperature": temp,
        "bestValMetrics": best_metrics,
        "outMlpackage": str(out_pkg),
    }
    if args.summary_json:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Model 2 (Block D): MicroInpaintFP32 (128x128 Float32 Macro-Texture Inpainter)
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act(self.conv1(x)))


class MicroInpaintNet(nn.Module):
    """
    Compact ~2.2M-param (~8.8 MB Float32) 128x128 macro-texture inpainter.
    Computes a multi-scale normalized-convolution color baseline inside the mask
    and predicts high-frequency texture residual on top of it so DC color shift is ~0.
    """
    def __init__(self, base: int = 32):
        super().__init__()
        # Fixed 9x9 Gaussian smoothing kernel (depthwise) for zero-drift masked baseline fill
        k = self._gaussian_kernel_9x9()
        self.register_buffer("gauss_k3", k.repeat(3, 1, 1, 1))
        self.register_buffer("gauss_k1", k)

        # Input: masked_rgb (3) + base_fill (3) + mask (1) = 7 channels
        self.enc1 = nn.Sequential(
            nn.Conv2d(7, base, 3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(base),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(base * 2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(base * 4),
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(base * 4, base * 6, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(base * 6, dilation=2),
            ResBlock(base * 6, dilation=4),
            ResBlock(base * 6, dilation=1),
        )

        self.dec3 = nn.Sequential(
            nn.Conv2d(base * 6 + base * 4, base * 4, 3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(base * 4),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(base * 4 + base * 2, base * 2, 3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(base * 2),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(base * 2 + base, base, 3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(base),
            nn.Conv2d(base, 3, 3, padding=1),
        )

    @staticmethod
    def _gaussian_kernel_9x9(sigma: float = 2.6) -> torch.Tensor:
        coords = torch.arange(9, dtype=torch.float32) - 4.0
        g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        k2d = torch.outer(g, g)
        k2d = k2d / k2d.sum()
        return k2d.view(1, 1, 9, 9)

    def _masked_base_fill(self, known_rgb: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        num = F.conv2d(known_rgb, self.gauss_k3, padding=4, groups=3)
        den = F.conv2d(valid, self.gauss_k1, padding=4)
        has1 = (den > 1e-3).to(known_rgb.dtype)
        fill1 = (num / torch.clamp(den, min=1e-3)) * has1 + known_rgb * (1.0 - has1)
        valid1 = torch.clamp(den, 0.0, 1.0)
        num2 = F.conv2d(fill1 * valid1, self.gauss_k3, padding=4, groups=3)
        den2 = F.conv2d(valid1, self.gauss_k1, padding=4)
        fill2 = num2 / torch.clamp(den2, min=1e-3)
        interp = fill1 * has1 + fill2 * (1.0 - has1)
        return known_rgb * valid + interp * (1.0 - valid)

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = 1.0 - mask
        known = image * valid
        base_fill = self._masked_base_fill(known, valid)
        x = torch.cat([known, base_fill, mask], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.enc4(e3)

        d3 = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, scale_factor=2.0, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        delta = 0.65 * torch.tanh(self.dec1(torch.cat([d1, e1], dim=1)))

        pred = torch.clamp(base_fill + delta, 0.0, 1.0)
        return known + pred * mask


class InpaintCropDataset(Dataset):
    """Loads 128x128 paired crops from train_v2 + clean real_dev crops with random defect masks."""
    def __init__(self, train_v2_dir: Path, real_samples_dir: Path | None, samples_per_epoch: int = 2400):
        self.samples_per_epoch = samples_per_epoch
        self.paired: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]] = []
        self.real_clean: list[np.ndarray] = []

        # Load train_v2 paired images into RAM (~36 images * ~6 MB = ~220 MB)
        idx_path = train_v2_dir / "dataset_manifest.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            for m in idx.get("samples", []):
                sdir = train_v2_dir / m["sampleId"]
                clean = tifffile.imread(str(sdir / m["cleanGTPath"])).astype(np.float32) / 65535.0
                dirty = tifffile.imread(str(sdir / m["dirtyInputPath"])).astype(np.float32) / 65535.0
                mask = (np.asarray(Image.open(sdir / m["gtMaskPath"]).convert("L")) > 127).astype(np.float32)
                centers = []
                for d in m.get("defects", []):
                    bb = d["bbox"]
                    centers.append((int(bb["x"] + bb["width"] // 2), int(bb["y"] + bb["height"] // 2)))
                self.paired.append((clean, dirty, mask, centers))

        # Load clean/texture-rich real_dev images for macro texture generalization
        if real_samples_dir and real_samples_dir.exists():
            for fname, _, clean_ok in REAL_DEV_FILES:
                if not clean_ok:
                    continue
                p = real_samples_dir / fname
                if p.exists():
                    arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                    self.real_clean.append(arr)

    def __len__(self) -> int:
        return self.samples_per_epoch

    @staticmethod
    def _random_synthetic_mask(rng: np.random.Generator) -> np.ndarray:
        m = np.zeros((128, 128), dtype=np.float32)
        if rng.random() < 0.60:
            # 1-3 dust blobs
            for _ in range(int(rng.integers(1, 4))):
                cx = int(rng.integers(20, 108))
                cy = int(rng.integers(20, 108))
                rx = int(rng.integers(2, 9))
                ry = int(rng.integers(2, 9))
                cv2.ellipse(m, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        else:
            # curved hair
            x0, y0 = float(rng.uniform(16, 112)), float(rng.uniform(16, 112))
            ang = float(rng.uniform(0, 2 * math.pi))
            length = float(rng.uniform(20, 75))
            curv = float(rng.uniform(-0.8, 0.8))
            pts = []
            for t in np.linspace(0, 1, 16):
                px = x0 + t * length * math.cos(ang + curv * (t - 0.5))
                py = y0 + t * length * math.sin(ang + curv * (t - 0.5))
                pts.append([int(np.clip(px, 4, 123)), int(np.clip(py, 4, 123))])
            cv2.polylines(m, [np.array(pts, dtype=np.int32)], False, 1.0, thickness=int(rng.choice([1, 2, 3])))
        return m

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng()
        use_real = len(self.real_clean) > 0 and (len(self.paired) == 0 or rng.random() < 0.30)

        if use_real:
            img = self.real_clean[int(rng.integers(0, len(self.real_clean)))]
            h, w, _ = img.shape
            y0 = int(rng.integers(0, max(1, h - 128)))
            x0 = int(rng.integers(0, max(1, w - 128)))
            clean_c = img[y0:y0 + 128, x0:x0 + 128].copy()
            mask_c = self._random_synthetic_mask(rng)
            dirty_c = clean_c.copy()
            # Corrupt inside mask so model only ever sees surrounding texture
            noise = rng.uniform(0.0, 1.0, size=clean_c.shape).astype(np.float32)
            dirty_c[mask_c > 0.5] = noise[mask_c > 0.5]
        else:
            clean, dirty, mask, centers = self.paired[int(rng.integers(0, len(self.paired)))]
            h, w, _ = clean.shape
            if centers and rng.random() < 0.75:
                cx, cy = centers[int(rng.integers(0, len(centers)))]
                x0 = int(np.clip(cx - 64 + int(rng.integers(-24, 25)), 0, max(0, w - 128)))
                y0 = int(np.clip(cy - 64 + int(rng.integers(-24, 25)), 0, max(0, h - 128)))
                clean_c = clean[y0:y0 + 128, x0:x0 + 128].copy()
                dirty_c = dirty[y0:y0 + 128, x0:x0 + 128].copy()
                mask_c = mask[y0:y0 + 128, x0:x0 + 128].copy()
                if mask_c.sum() < 4:
                    mask_c = self._random_synthetic_mask(rng)
            else:
                x0 = int(rng.integers(0, max(1, w - 128)))
                y0 = int(rng.integers(0, max(1, h - 128)))
                clean_c = clean[y0:y0 + 128, x0:x0 + 128].copy()
                dirty_c = dirty[y0:y0 + 128, x0:x0 + 128].copy()
                mask_c = self._random_synthetic_mask(rng)

        # Random flip/rot90
        k = int(rng.integers(0, 4))
        if k > 0:
            clean_c = np.rot90(clean_c, k, axes=(0, 1))
            dirty_c = np.rot90(dirty_c, k, axes=(0, 1))
            mask_c = np.rot90(mask_c, k, axes=(0, 1))
        if rng.random() < 0.5:
            clean_c = np.flip(clean_c, axis=1)
            dirty_c = np.flip(dirty_c, axis=1)
            mask_c = np.flip(mask_c, axis=1)

        clean_chw = np.ascontiguousarray(clean_c.transpose(2, 0, 1), dtype=np.float32)
        dirty_chw = np.ascontiguousarray(dirty_c.transpose(2, 0, 1), dtype=np.float32)
        mask_chw = np.ascontiguousarray(mask_c[None, ...], dtype=np.float32)
        return torch.from_numpy(dirty_chw), torch.from_numpy(mask_chw), torch.from_numpy(clean_chw)


def _sobel_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 4.0
    kx3 = kx.repeat(3, 1, 1, 1)
    ky3 = ky.repeat(3, 1, 1, 1)
    return F.conv2d(x, kx3, padding=1, groups=3), F.conv2d(x, ky3, padding=1, groups=3)


def _fft_amp_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Compute 2D FFT on CPU if MPS lacks full rfft2 stability, or directly on tensor
    p_cpu = pred.float()
    t_cpu = target.float()
    if p_cpu.device.type == "mps":
        p_cpu = p_cpu.cpu()
        t_cpu = t_cpu.cpu()
    fp = torch.abs(torch.fft.rfft2(p_cpu, norm="ortho"))
    ft = torch.abs(torch.fft.rfft2(t_cpu, norm="ortho"))
    return F.l1_loss(fp, ft).to(pred.device)


def export_inpaint_coreml(model: MicroInpaintNet, out_dir: Path) -> tuple[Path, Path]:
    model_cpu = model.cpu().eval()
    ex_img = torch.zeros((1, 3, 128, 128), dtype=torch.float32)
    ex_msk = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(model_cpu, (ex_img, ex_msk))

    out_dir.mkdir(parents=True, exist_ok=True)
    mlpkg = out_dir / "MicroInpaintFP32.mlpackage"
    mlmodelc = out_dir / "MicroInpaintFP32.mlmodelc"

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.ALL,
        inputs=[
            ct.TensorType(name="image", shape=(1, 3, 128, 128), dtype=np.float32),
            ct.TensorType(name="mask", shape=(1, 1, 128, 128), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="output", dtype=np.float32)],
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.author = "DustGone v0.2.0"
    mlmodel.short_description = "MicroInpaintFP32 128x128 macro-texture Float32 inpainter"

    if mlpkg.exists():
        shutil.rmtree(mlpkg)
    mlmodel.save(str(mlpkg))

    if mlmodelc.exists():
        shutil.rmtree(mlmodelc)
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(mlpkg), str(out_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    # Remove intermediate .mlpackage to save disk once .mlmodelc is compiled
    pkg_mb = dir_size_bytes(mlpkg) / (1024 * 1024)
    c_mb = dir_size_bytes(mlmodelc) / (1024 * 1024)

    loaded = ct.models.MLModel(str(mlpkg), compute_units=ct.ComputeUnit.CPU_ONLY)
    rng = np.random.default_rng(7)
    ti = rng.uniform(0, 1, size=(1, 3, 128, 128)).astype(np.float32)
    tm = (rng.uniform(0, 1, size=(1, 1, 128, 128)) > 0.9).astype(np.float32)
    with torch.no_grad():
        ref = model_cpu(torch.from_numpy(ti), torch.from_numpy(tm)).numpy()
    pred = loaded.predict({"image": ti, "mask": tm})["output"]
    max_diff = float(np.max(np.abs(ref - pred)))
    print(f"Exported MicroInpaintFP32: mlpackage={pkg_mb:.2f} MB, mlmodelc={c_mb:.2f} MB, max FP32 diff={max_diff:.3e}")
    return mlpkg, mlmodelc


def cmd_train_inpaint(args: argparse.Namespace) -> int:
    device = pick_device(args.device)
    print(f"Training MicroInpaintFP32 on device={device} (threads={torch.get_num_threads()})")

    ds = InpaintCropDataset(
        train_v2_dir=Path(args.train_v2),
        real_samples_dir=Path(args.real_samples_dir) if args.real_samples_dir else None,
        samples_per_epoch=args.samples_per_epoch,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = MicroInpaintNet(base=32).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MicroInpaintNet parameters: {n_params:,} (~{n_params * 4 / (1024*1024):.2f} MB FP32)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for dirty, mask, clean in loader:
            dirty, mask, clean = dirty.to(device), mask.to(device), clean.to(device)
            optimizer.zero_grad()
            pred = model(dirty, mask)

            dilated = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
            ring = torch.clamp(dilated - mask, 0.0, 1.0)

            l1_mask = torch.sum(torch.abs(pred - clean) * mask) / torch.clamp(mask.sum() * 3.0, min=1.0)
            l1_ring = torch.sum(torch.abs(pred - clean) * ring) / torch.clamp(ring.sum() * 3.0, min=1.0)

            px, py = _sobel_grad(pred)
            tx, ty = _sobel_grad(clean)
            grad_l1 = (
                torch.sum((torch.abs(px - tx) + torch.abs(py - ty)) * dilated)
                / torch.clamp(dilated.sum() * 3.0, min=1.0)
            )
            fft_l1 = _fft_amp_loss(pred, clean)

            loss = 6.0 * l1_mask + 1.0 * l1_ring + 2.5 * grad_l1 + 0.4 * fft_l1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        print(f"Inpaint Epoch {epoch:02d}/{args.epochs} loss={total_loss/max(1,n_batches):.5f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict()}, out_dir / "micro_inpaint_fp32.pt")
    export_inpaint_coreml(model, out_dir)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="DustGone v0.2.0 ML trainer & Core ML exporter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rd = sub.add_parser("prepare-real-dev", help="Synthesize dirty real_dev pairs for Swift dump-proposals")
    p_rd.add_argument("--real-samples-dir", default="testdata/real_samples")
    p_rd.add_argument("--out-dir", default="build/real_dev_synth")
    p_rd.add_argument("--seed", type=int, default=4201)

    p_sm = sub.add_parser("prepare-smooth-synth", help="Synthesize smooth studio-sweep pairs for Swift dump-proposals")
    p_sm.add_argument("--out-dir", default="build/smooth_synth")
    p_sm.add_argument("--seed", type=int, default=5101)

    p_cls = sub.add_parser("train-classifier", help="Train DualScaleDefectNet & export DustClassifierANE.mlpackage")
    p_cls.add_argument("--train-proposals", required=True)
    p_cls.add_argument("--val-proposals", required=True)
    p_cls.add_argument("--real-dev-proposals", default=None)
    p_cls.add_argument("--extra-proposals", nargs="*", default=[])
    p_cls.add_argument("--real-dev-unlabeled", default=None)
    p_cls.add_argument("--real-dev-meta", default="build/real_dev_synth/real_dev_meta.json")
    p_cls.add_argument("--mining-json", default=None)
    p_cls.add_argument("--out-mlpackage", default="Sources/DustGoneCore/Resources/DustClassifierANE.mlpackage")
    p_cls.add_argument("--summary-json", default="build/models/classifier_train_summary.json")
    p_cls.add_argument("--epochs", type=int, default=30)
    p_cls.add_argument("--batch-size", type=int, default=64)
    p_cls.add_argument("--lr", type=float, default=2e-3)
    p_cls.add_argument("--device", choices=["auto", "cpu", "mps"], default="cpu")

    p_inp = sub.add_parser("train-inpaint", help="Train MicroInpaintFP32 & compile to build/models/MicroInpaintFP32.mlmodelc")
    p_inp.add_argument("--train-v2", default="testdata/generated/train_v2")
    p_inp.add_argument("--real-samples-dir", default="testdata/real_samples")
    p_inp.add_argument("--out-dir", default="build/models")
    p_inp.add_argument("--epochs", type=int, default=22)
    p_inp.add_argument("--batch-size", type=int, default=16)
    p_inp.add_argument("--samples-per-epoch", type=int, default=1600)
    p_inp.add_argument("--lr", type=float, default=8e-4)
    p_inp.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.cmd == "prepare-real-dev":
        return cmd_prepare_real_dev(args)
    if args.cmd == "prepare-smooth-synth":
        return cmd_prepare_smooth_synth(args)
    if args.cmd == "train-classifier":
        return cmd_train_classifier(args)
    if args.cmd == "train-inpaint":
        return cmd_train_inpaint(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
