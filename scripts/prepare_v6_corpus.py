#!/usr/bin/env python3
"""
DustGone v0.6.0 Dataset Preparation, Strict 80/20 Val Suites, and Sequential uint8 Training Shards.

Sources:
  - VisA (`CC BY 4.0`, BrachioLab/visa parquet corpus)
  - MVTec AD (`CC BY-NC-SA 4.0`, personal/non-commercial training, localized surface defect classes only)
  - PolyHaven CC0 (`CC0 1.0`) + repo `testdata/real_samples/` (strict 80/20 asset split)

Outputs (all cleanly separated so val never leaks into train):
  - `<work_dir>/real_sprites/sprites.npz`   : Real defect cutouts extracted strictly from train splits
  - `<work_dir>/val_suites/visa_val/`       : ~260 real VisA test tiles (512x512 RGB + 4ch RGBA mask)
  - `<work_dir>/val_suites/mvtec_val/`      : ~280 real MVTec AD tiles tagged by material bucket
  - `<work_dir>/val_suites/synth16_bench/`  : 180 deterministic 16-bit synthetic tiles across 9 buckets
  - `<work_dir>/shards/shard_NNN.npz`       : Compact sequential uint8 shards (`rgb`: Nx512x512x3, `mask4`: Nx512x512x4)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import shutil
import ssl
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent

# Filter MVTec AD subclasses to localized surface dust, lint, threads, scratches, contamination, holes/spots
# (excluding macro structural failures like missing whole cables, broken bottles, or flipped objects).
MVTEC_ALLOWED_DEFECTS: dict[str, set[str]] = {
    "bottle": {"contamination"},
    "cable": {"cut_inner_insulation", "cut_outer_insulation", "poke_insulation"},
    "capsule": {"crack", "poke", "scratch"},
    "carpet": {"color", "cut", "hole", "metal_contamination", "thread"},
    "grid": {"glue", "metal_contamination", "thread"},
    "hazelnut": {"crack", "cut", "hole", "print"},
    "leather": {"color", "cut", "fold", "glue", "poke"},
    "metal_nut": {"color", "scratch"},
    "pill": {"color", "contamination", "crack", "scratch"},
    "screw": {"scratch_head", "scratch_neck", "thread_side", "thread_top"},
    "tile": {"crack", "glue_strip", "gray_stroke", "oil", "rough"},
    "toothbrush": {"defective"},
    "transistor": {"damaged_case"},
    "wood": {"color", "hole", "liquid", "scratch"},
    "zipper": {"fabric_border", "fabric_interior", "rough", "split_teeth"},
}

MVTEC_MATERIAL_BUCKET: dict[str, str] = {
    "capsule": "plastic",
    "pill": "plastic",
    "toothbrush": "plastic",
    "screw": "metal",
    "metal_nut": "metal",
    "cable": "metal",
    "zipper": "metal",
    "bottle": "glass_electronics",
    "transistor": "glass_electronics",
    "hazelnut": "textures",
    "carpet": "textures",
    "grid": "textures",
    "leather": "textures",
    "tile": "textures",
    "wood": "wood",
}


def _ssl_ctx() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


SSL_CTX = _ssl_ctx()
UA = "DustGoneCorpus/0.6"


def _http_json(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for att in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)
            tmp.replace(dest)
            return True
        except Exception:
            tmp.unlink(missing_ok=True)
            time.sleep(1.5 * (att + 1))
    return False


# ---------------------------------------------------------------------------
# Color & Mask Remapping Helpers
# ---------------------------------------------------------------------------

def srgb_to_lstar01(rgb01: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb01.astype(np.float32), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    y = np.maximum(0.0, 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2])
    fy = np.where(y > (216.0 / 24389.0), np.cbrt(y), ((24389.0 / 27.0) * y + 16.0) / 116.0)
    return np.clip((116.0 * fy - 16.0) / 100.0, 0.0, 1.0).astype(np.float32)


def lstar_to_srgb_scalar(lstar01: float) -> float:
    l100 = max(0.0, min(100.0, lstar01 * 100.0))
    fy = (l100 + 16.0) / 116.0
    y = fy ** 3 if (fy ** 3) > (216.0 / 24389.0) else (116.0 * fy - 16.0) / (24389.0 / 27.0)
    y = max(0.0, y)
    srgb = 12.92 * y if y <= 0.0031308 else 1.055 * (y ** (1.0 / 2.4)) - 0.055
    return float(max(0.0, min(1.0, srgb)))


def remap_anomaly_mask_to_4ch(rgb_u8: np.ndarray, bin_mask: np.ndarray) -> np.ndarray:
    """
    Maps a binary real-world defect mask [H, W] bool into [H, W, 4] uint8 channels:
      ch0: brightDust
      ch1: darkDust
      ch2: hair (thin/elongated fibers & scratches)
      ch3: protect (0 for real defects unless hard neg added later)
    """
    h, w = bin_mask.shape
    mask4 = np.zeros((h, w, 4), dtype=np.uint8)
    if not bin_mask.any():
        return mask4

    rgb01 = rgb_u8.astype(np.float32) / 255.0
    lstar = srgb_to_lstar01(rgb01)
    # Inpaint/median smooth background around defects to check true local polarity
    l_u8 = np.clip(np.rint(lstar * 255.0), 0, 255).astype(np.uint8)
    bg_u8 = cv2.medianBlur(l_u8, 25)
    delta_l = (l_u8.astype(np.float32) - bg_u8.astype(np.float32)) / 255.0

    # Distance transform for thinness & connected-component aspect check
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask.astype(np.uint8), connectivity=8)
    dist = cv2.distanceTransform(bin_mask.astype(np.uint8), cv2.DIST_L2, 3)

    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area < 2:
            continue
        comp = labels == cid
        max_r = float(dist[comp].max())
        mean_r = float(dist[comp].mean())
        major = max(bw, bh)
        minor = max(1, min(bw, bh))
        elong = float(major) / float(minor)
        bbox_fill = float(area) / float(max(1, bw * bh))

        is_hair = (mean_r <= 2.4 and major >= 14 and (elong >= 2.6 or bbox_fill <= 0.35)) or (max_r <= 3.0 and major >= 20)
        mean_dl = float(delta_l[comp].mean())

        if is_hair:
            mask4[..., 2][comp] = 255
        if mean_dl >= 0.015:
            mask4[..., 0][comp] = 255
        elif mean_dl <= -0.015:
            mask4[..., 1][comp] = 255
        else:
            # Near-neutral color anomaly: assign by sign or dual dust if ambiguous
            if not is_hair:
                if mean_dl >= 0.0:
                    mask4[..., 0][comp] = 255
                else:
                    mask4[..., 1][comp] = 255
    return mask4


def extract_512_crop_around_mask(
    rgb_u8: np.ndarray,
    bin_mask: np.ndarray,
    rng: np.random.Generator,
    scale_mode: str = "1.0x",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extracts a 512x512 (or 1024->512 for 0.5x) crop centered near the defect mask
    when defects exist, else a random crop. Keeps pixel alignment exact.
    """
    h, w = rgb_u8.shape[:2]
    src_sz = 512 if scale_mode == "1.0x" else 1024
    if min(h, w) < src_sz:
        sc = src_sz / float(min(h, w))
        nh, nw = max(src_sz, int(math.ceil(h * sc))), max(src_sz, int(math.ceil(w * sc)))
        rgb_u8 = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA)
        bin_mask = cv2.resize(bin_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        h, w = nh, nw

    if bin_mask.any():
        ys, xs = np.where(bin_mask)
        cy = int(np.median(ys)) + int(rng.integers(-src_sz // 5, src_sz // 5 + 1))
        cx = int(np.median(xs)) + int(rng.integers(-src_sz // 5, src_sz // 5 + 1))
        y0 = max(0, min(h - src_sz, cy - src_sz // 2))
        x0 = max(0, min(w - src_sz, cx - src_sz // 2))
    else:
        y0 = int(rng.integers(0, max(1, h - src_sz + 1)))
        x0 = int(rng.integers(0, max(1, w - src_sz + 1)))

    crop_img = rgb_u8[y0:y0 + src_sz, x0:x0 + src_sz]
    crop_msk = bin_mask[y0:y0 + src_sz, x0:x0 + src_sz]

    if src_sz != 512:
        crop_img = cv2.resize(crop_img, (512, 512), interpolation=cv2.INTER_AREA)
        # Preserve thin 1-2px defects cleanly at 0.5x using max-pool (area resize of uint8 > 0.15)
        m_f = cv2.resize(crop_msk.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA)
        crop_msk = m_f > 0.12

    return crop_img, crop_msk


# ---------------------------------------------------------------------------
# CC0 Surface Library (PolyHaven 1K + testdata/real_samples)
# ---------------------------------------------------------------------------

def prepare_cc0_surfaces(cc0_dir: Path, max_polyhaven: int = 48) -> tuple[list[Path], list[Path]]:
    cc0_dir.mkdir(parents=True, exist_ok=True)
    meta_p = cc0_dir / "cc0_manifest.json"
    if not meta_p.exists():
        print(f"Fetching compact PolyHaven CC0 surfaces (limit={max_polyhaven})...", flush=True)
        catalog = _http_json("https://api.polyhaven.com/assets?t=textures")
        wanted = {"fdm_wood": 12, "metal": 12, "plastic": 14, "fabric": 10}
        got = {k: 0 for k in wanted}
        picks: list[tuple[str, str]] = []
        for aid, m in sorted(catalog.items()):
            toks = {t.lower() for t in m.get("tags", []) + m.get("categories", [])} | set(aid.lower().split("_"))
            if toks & {"dirty", "mud", "rust", "grunge", "snow", "bark", "gravel", "sand", "soil"}:
                continue
            cat = None
            if toks & {"wood", "plank", "oak", "pine", "walnut", "laminate"}:
                cat = "fdm_wood"
            elif toks & {"metal", "steel", "aluminum", "copper", "brass", "iron"}:
                cat = "metal"
            elif toks & {"plastic", "rubber", "marble", "slate", "concrete", "plaster", "paint", "obsidian"}:
                cat = "plastic"
            elif toks & {"fabric", "leather", "linen", "denim", "ceramic", "tiles"}:
                cat = "fabric"
            if cat and got[cat] < wanted[cat]:
                got[cat] += 1
                picks.append((aid, cat))
            if sum(got.values()) >= max_polyhaven:
                break

        def _dl(item: tuple[str, str]) -> dict[str, str] | None:
            aid, cat = item
            try:
                files = _http_json(f"https://api.polyhaven.com/files/{aid}", timeout=15)
                diff = files.get("Diffuse") or files.get("col") or files.get("BaseColor")
                if not diff:
                    return None
                entry = (diff.get("1k") or {}).get("jpg") or (diff.get("1k") or {}).get("png") or (diff.get("2k") or {}).get("jpg")
                if not entry or "url" not in entry:
                    return None
                ext = ".png" if entry["url"].lower().endswith(".png") else ".jpg"
                dest = cc0_dir / cat / f"{aid}{ext}"
                if _download_file(entry["url"], dest):
                    return {"id": aid, "cat": cat, "path": str(dest), "license": "CC0 1.0"}
            except Exception:
                return None
            return None

        records = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for r in pool.map(_dl, picks):
                if r:
                    records.append(r)
        meta_p.write_text(json.dumps(records, indent=2))
        print(f"Downloaded {len(records)} PolyHaven CC0 surfaces to {cc0_dir}", flush=True)
    else:
        records = json.loads(meta_p.read_text())

    train_paths: list[Path] = []
    val_paths: list[Path] = []
    for idx, rec in enumerate(sorted(records, key=lambda r: r["id"])):
        p = Path(rec["path"])
        if not p.exists():
            continue
        if idx % 5 == 0:
            val_paths.append(p)
        else:
            train_paths.append(p)

    # Also add repo's public CC0/PD `testdata/real_samples` deterministically split 80/20
    real_dir = REPO_ROOT / "testdata" / "real_samples"
    if real_dir.exists():
        for idx, p in enumerate(sorted(real_dir.iterdir())):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                if idx % 5 == 0:
                    val_paths.append(p)
                else:
                    train_paths.append(p)

    return train_paths, val_paths


# ---------------------------------------------------------------------------
# Realistic Hard Negatives + Optical Fiber/Dust Synthesis
# ---------------------------------------------------------------------------

def synthesize_fdm_surface(base_rgb01: np.ndarray, rng: np.random.Generator, scale_factor: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = base_rgb01.shape
    ang = math.radians(float(rng.uniform(0.0, 180.0)))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    coord = xx * (-math.sin(ang)) + yy * math.cos(ang)
    period = max(3.2, float(rng.uniform(4.8, 14.5)) * scale_factor)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    warp = 0.35 * np.sin(2.0 * math.pi * coord / (period * 5.0) + phase)
    ridge = 0.55 * np.cos((coord / period + warp) * 2.0 * math.pi) - 0.18 * np.cos((coord / period + warp) * 4.0 * math.pi)
    if rng.random() < 0.70:
        base_tint = np.array([rng.uniform(0.03, 0.16), rng.uniform(0.03, 0.17), rng.uniform(0.04, 0.18)], dtype=np.float32)
        amp = float(rng.uniform(0.018, 0.068))
    else:
        base_tint = np.array([rng.uniform(0.55, 0.86), rng.uniform(0.54, 0.85), rng.uniform(0.52, 0.82)], dtype=np.float32)
        amp = float(rng.uniform(0.025, 0.080))
    tex = base_rgb01 - cv2.GaussianBlur(base_rgb01, (31, 31), 8.0)
    surf = np.clip(base_tint[None, None, :] + 0.16 * tex + (amp * ridge)[..., None], 0.01, 0.99).astype(np.float32)
    prot = np.clip((ridge > 0.35).astype(np.float32) * 0.5, 0.0, 1.0)
    return surf, prot


def add_targeted_hard_negatives(rgb01: np.ndarray, rng: np.random.Generator, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesizes real-world false-positive traps observed on studio macro photos
    with exact `protect = 1` masks (defect = 0):
      - `circular_seam` : embossed battery cover circle / thin bright-dark ring on matte plastic
      - `vent_holes`    : out-of-focus dark circular vent holes / sensor slots
      - `fdm_chamfer`   : stair-stepped concave inner FDM chamfer + curved glossy edge reflection
      - `lcd_digits`    : crisp high-contrast LCD digits / symbols
      - `glints`        : sharp micro specular highlights on curved metal/plastic
    """
    h, w, _ = rgb01.shape
    out = rgb01.copy()
    prot = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if kind == "circular_seam":
        cx = float(rng.uniform(0.25 * w, 0.75 * w))
        cy = float(rng.uniform(0.25 * h, 0.75 * h))
        rad = float(rng.uniform(75.0, 210.0))
        d = np.hypot(xx - cx, yy - cy) - rad
        w_ring = float(rng.uniform(1.8, 4.5))
        bright = np.exp(-0.5 * ((d - 0.8) / w_ring) ** 2) * float(rng.uniform(0.08, 0.22))
        dark = np.exp(-0.5 * ((d + 1.2) / w_ring) ** 2) * float(rng.uniform(0.08, 0.22))
        out = np.clip(out + bright[..., None] - dark[..., None], 0.0, 1.0)
        prot = np.maximum(prot, (np.abs(d) <= w_ring * 2.5).astype(np.float32))
        if rng.random() < 0.65:
            out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.8, 2.2)))

    elif kind == "vent_holes":
        n = int(rng.integers(2, 6))
        cx0 = float(rng.uniform(0.2 * w, 0.8 * w))
        cy0 = float(rng.uniform(0.2 * h, 0.8 * h))
        ang = math.radians(float(rng.uniform(0.0, 180.0)))
        spacing = float(rng.uniform(22.0, 56.0))
        rad = float(rng.uniform(5.0, 15.0))
        hole_m = np.zeros((h, w), dtype=np.float32)
        for k in range(n):
            hx = cx0 + (k - 0.5 * (n - 1)) * spacing * math.cos(ang)
            hy = cy0 + (k - 0.5 * (n - 1)) * spacing * math.sin(ang)
            d = np.hypot(xx - hx, yy - hy)
            hole = np.clip(1.0 - (d / rad) ** 2, 0.0, 1.0)
            rim = np.exp(-0.5 * ((d - rad * 1.15) / (rad * 0.35)) ** 2) * 0.22
            out = np.clip(out * (1.0 - 0.55 * hole[..., None]) + rim[..., None], 0.0, 1.0)
            hole_m = np.maximum(hole_m, (d <= rad * 1.8).astype(np.float32))
        blur_sig = float(rng.uniform(1.5, 4.5))
        out = cv2.GaussianBlur(out, (0, 0), blur_sig)
        prot = np.maximum(prot, (hole_m > 0.2).astype(np.float32))

    elif kind == "fdm_chamfer":
        for _ in range(int(rng.integers(1, 3))):
            cx = float(rng.uniform(0.18 * w, 0.82 * w))
            cy = float(rng.uniform(0.18 * h, 0.82 * h))
            ang = math.radians(float(rng.uniform(0.0, 180.0)))
            dx, dy = xx - cx, yy - cy
            para = dx * (-math.sin(ang)) + dy * math.cos(ang)
            perp = dx * math.cos(ang) + dy * math.sin(ang)
            curve = float(rng.uniform(-0.0018, 0.0018)) * (para ** 2)
            dist = perp + curve
            width = float(rng.uniform(6.0, 20.0))
            step_freq = float(rng.uniform(0.55, 1.35))
            stair = 0.5 + 0.5 * np.cos(para * step_freq)
            band = np.exp(-0.5 * (dist / width) ** 2)
            hl = band * (0.45 + 0.55 * stair) * float(rng.uniform(0.16, 0.48))
            sh = np.exp(-0.5 * ((dist - width * 1.4) / (width * 1.1)) ** 2) * float(rng.uniform(0.10, 0.28))
            out = np.clip(out + hl[..., None] - sh[..., None], 0.0, 1.0)
            prot = np.maximum(prot, (band > 0.20).astype(np.float32))

    elif kind == "lcd_digits":
        u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
        m_u8 = np.zeros((h, w), dtype=np.uint8)
        texts = ["22.4", "33%", "(^_^)", "64.8C", "MIN", "MAX", "0.2mm", "88.8"]
        lm = float(out.mean())
        for _ in range(int(rng.integers(2, 5))):
            t = texts[int(rng.integers(0, len(texts)))]
            tx = int(rng.integers(16, max(17, w - 160)))
            ty = int(rng.integers(36, max(37, h - 24)))
            sc = float(rng.uniform(0.8, 1.8))
            th = int(rng.integers(2, 4))
            col = (18, 22, 18) if lm > 0.30 else (225, 228, 220)
            cv2.putText(u8, t, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)
            cv2.putText(m_u8, t, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, sc, 255, th, cv2.LINE_AA)
        out = u8.astype(np.float32) / 255.0
        prot = np.maximum(prot, (cv2.dilate(m_u8, np.ones((7, 7), np.uint8)) > 32).astype(np.float32))

    elif kind == "glints":
        for _ in range(int(rng.integers(3, 10))):
            cx = float(rng.uniform(20, w - 20))
            cy = float(rng.uniform(20, h - 20))
            rx, ry = float(rng.uniform(2.0, 8.0)), float(rng.uniform(1.0, 3.0))
            ang = math.radians(float(rng.uniform(0.0, 180.0)))
            dx, dy = xx - cx, yy - cy
            u = dx * math.cos(ang) + dy * math.sin(ang)
            v = -dx * math.sin(ang) + dy * math.cos(ang)
            g = np.exp(-0.85 * ((u / rx) ** 2 + (v / ry) ** 2))
            out = np.clip(out + g[..., None] * float(rng.uniform(0.30, 0.80)), 0.0, 1.0)
            prot = np.maximum(prot, (g > 0.18).astype(np.float32))

    return out.astype(np.float32), prot.astype(np.float32)


def add_hard_real_geometry(rgb01: np.ndarray, rng: np.random.Generator, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """
    High-realism studio macro hard negatives matching real plastic/FDM hardware features
    with exact `protect = 1` masks (defect = 0):
      - `large_circular_seam` : r=120..360 embossed battery cover circle or sweeping arc
      - `vent_holes_row`      : 2..5 collinear deeply recessed out-of-focus vent holes
      - `recessed_slot`       : capsule USB/sensor cutout + bevel + casing parting line
      - `fdm_wall_rim`        : blurred dark-on-dark foreground FDM wall top lip & chamfer
    """
    h, w, _ = rgb01.shape
    out = rgb01.copy()
    prot = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if kind == "large_circular_seam":
        cx = float(rng.uniform(-0.15 * w, 1.15 * w))
        cy = float(rng.uniform(-0.15 * h, 1.15 * h))
        rad = float(rng.uniform(120.0, 360.0))
        d = np.hypot(xx - cx, yy - cy) - rad
        w_ring = float(rng.uniform(2.0, 5.5))
        # Asymmetric bevel: brighter catchlight on one half-arc, darker groove on opposite side
        theta = np.arctan2(yy - cy, xx - cx)
        light_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dir_mod = 0.55 + 0.45 * np.cos(theta - light_ang)
        bright = np.exp(-0.5 * ((d - 0.9) / w_ring) ** 2) * float(rng.uniform(0.09, 0.28)) * (0.4 + 0.8 * dir_mod)
        dark = np.exp(-0.5 * ((d + 1.3) / (w_ring * 1.15)) ** 2) * float(rng.uniform(0.09, 0.28)) * (0.4 + 0.8 * (1.0 - dir_mod))
        out = np.clip(out + bright[..., None] - dark[..., None], 0.0, 1.0)
        if rng.random() < 0.70:
            blur_s = float(rng.uniform(0.5, 2.6))
            out = cv2.GaussianBlur(out, (0, 0), blur_s)
        prot = np.maximum(prot, (np.abs(d) <= max(6.5, w_ring * 2.8)).astype(np.float32))

    elif kind == "vent_holes_row":
        n = int(rng.integers(2, 6))
        cx0 = float(rng.uniform(0.22 * w, 0.78 * w))
        cy0 = float(rng.uniform(0.22 * h, 0.78 * h))
        ang = math.radians(float(rng.uniform(0.0, 180.0)))
        spacing = float(rng.uniform(18.0, 52.0))
        rx = float(rng.uniform(6.0, 18.0))
        ry = rx * float(rng.uniform(0.65, 1.05))
        ca, sa = math.cos(ang), math.sin(ang)
        hole_m = np.zeros((h, w), dtype=np.float32)
        depth = float(rng.uniform(0.28, 0.68))
        for k in range(n):
            hx = cx0 + (k - 0.5 * (n - 1)) * spacing * ca
            hy = cy0 + (k - 0.5 * (n - 1)) * spacing * sa
            dx = xx - hx
            dy = yy - hy
            u = (dx * ca + dy * sa) / max(1.0, rx)
            v = (-dx * sa + dy * ca) / max(1.0, ry)
            r_norm = np.hypot(u, v)
            hole = np.clip(1.0 - (r_norm ** 2.4), 0.0, 1.0)
            rim = np.exp(-0.5 * ((r_norm - 1.18) / 0.28) ** 2) * float(rng.uniform(0.05, 0.18))
            out = np.clip(out * (1.0 - depth * hole[..., None]) + rim[..., None], 0.0, 1.0)
            hole_m = np.maximum(hole_m, (r_norm <= 1.85).astype(np.float32))
        blur_sig = float(rng.uniform(1.8, 5.2))
        out = cv2.GaussianBlur(out, (0, 0), blur_sig)
        k_dil = int(max(5, round(blur_sig * 2.5)) // 2 * 2 + 1)
        hole_dil = cv2.dilate((hole_m > 0.2).astype(np.uint8), np.ones((k_dil, k_dil), np.uint8))
        prot = np.maximum(prot, (hole_dil > 0).astype(np.float32))

    elif kind == "recessed_slot":
        cx = float(rng.uniform(0.25 * w, 0.75 * w))
        cy = float(rng.uniform(0.25 * h, 0.75 * h))
        ang = math.radians(float(rng.uniform(0.0, 180.0)))
        half_len = float(rng.uniform(14.0, 52.0))
        rad = float(rng.uniform(3.8, 11.0))
        ca, sa = math.cos(ang), math.sin(ang)
        dx = xx - cx
        dy = yy - cy
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        du = np.maximum(0.0, np.abs(u) - half_len)
        dist = np.hypot(du, v) - rad
        cavity = np.clip(1.0 - np.maximum(0.0, dist + 1.2) / 2.2, 0.0, 1.0)
        deep_k = float(rng.uniform(0.55, 0.88))
        bevel = np.exp(-0.5 * ((dist - 1.5) / 1.8) ** 2) * float(rng.uniform(0.08, 0.28))
        out = np.clip(out * (1.0 - deep_k * cavity[..., None]) + bevel[..., None], 0.0, 1.0)
        slot_mask = (dist <= 6.0).astype(np.float32)
        if rng.random() < 0.75:
            # Mold parting line running through casing next to the recessed slot
            pl_dist = np.abs(v)
            pl = np.exp(-0.5 * (pl_dist / float(rng.uniform(0.9, 2.2))) ** 2) * float(rng.uniform(0.06, 0.16))
            out = np.clip(out - pl[..., None], 0.0, 1.0)
            slot_mask = np.maximum(slot_mask, (pl_dist <= 4.5).astype(np.float32))
        blur_s = float(rng.uniform(0.5, 3.0))
        out = cv2.GaussianBlur(out, (0, 0), blur_s)
        prot = np.maximum(prot, slot_mask)

    elif kind == "fdm_wall_rim":
        cx = float(rng.uniform(0.20 * w, 0.80 * w))
        cy = float(rng.uniform(0.20 * h, 0.80 * h))
        ang = math.radians(float(rng.uniform(0.0, 180.0)))
        dx, dy = xx - cx, yy - cy
        para = dx * (-math.sin(ang)) + dy * math.cos(ang)
        perp = dx * math.cos(ang) + dy * math.sin(ang)
        curve = float(rng.uniform(-0.0022, 0.0022)) * (para ** 2)
        signed_d = perp + curve
        # Foreground wall step (slightly lighter dark grey) meeting darker inner pocket
        wall_t = 1.0 / (1.0 + np.exp(-signed_d / float(rng.uniform(2.5, 9.0))))
        wall_delta = float(rng.uniform(0.04, 0.14))
        rim_w = float(rng.uniform(5.0, 16.0))
        rim_glint = np.exp(-0.5 * ((signed_d - rim_w * 0.3) / rim_w) ** 2) * float(rng.uniform(0.07, 0.24))
        step_mod = 0.6 + 0.4 * np.cos(para * float(rng.uniform(0.6, 1.25)))
        out = np.clip(out * (0.78 + 0.22 * wall_t[..., None]) + wall_delta * wall_t[..., None] + (rim_glint * step_mod)[..., None], 0.01, 0.99)
        blur_s = float(rng.uniform(1.4, 4.4))
        out = cv2.GaussianBlur(out, (0, 0), blur_s)
        prot = np.maximum(prot, (np.abs(signed_d) <= max(14.0, rim_w * 1.8)).astype(np.float32))

    return out.astype(np.float32), prot.astype(np.float32)


def extract_real_sprites(
    visa_files: list[Path],
    mvtec_dir: Path | None,
    out_path: Path,
    max_sprites: int = 360,
) -> Path:
    """
    Extracts isolated real small/medium defect cutouts STRICTLY from train splits (index % 5 != 0)
    to avoid any validation leakage.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sprites_patch: list[np.ndarray] = []
    sprites_alpha: list[np.ndarray] = []
    sprites_pol: list[int] = []
    sprites_hair: list[int] = []

    def _harvest_from_pair(rgb_u8: np.ndarray, mask_bool: np.ndarray) -> None:
        if len(sprites_patch) >= max_sprites or not mask_bool.any():
            return
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
        for cid in range(1, num_cc):
            if len(sprites_patch) >= max_sprites:
                break
            area = int(stats[cid, cv2.CC_STAT_AREA])
            x, y, bw, bh = int(stats[cid, 0]), int(stats[cid, 1]), int(stats[cid, 2]), int(stats[cid, 3])
            if area < 4 or area > 2200 or max(bw, bh) > 54:
                continue
            pad = 8
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(rgb_u8.shape[1], x + bw + pad), min(rgb_u8.shape[0], y + bh + pad)
            roi = rgb_u8[y0:y1, x0:x1]
            comp = (labels[y0:y1, x0:x1] == cid).astype(np.float32)
            # Soft feather boundary and compute clean median background residual
            bg_est = cv2.medianBlur(roi, 15)
            alpha = cv2.GaussianBlur(comp, (3, 3), 0.7)
            delta = (roi.astype(np.float32) - bg_est.astype(np.float32))
            l_mean = float(delta[comp > 0.5].mean()) if (comp > 0.5).any() else 0.0
            pol = 1 if l_mean >= 0.0 else -1
            is_h = 1 if (max(bw, bh) >= 14 and max(bw, bh) / max(1, min(bw, bh)) >= 2.5) else 0

            # Pad/resize into canonical 64x64 sprite cell
            p_rgb = np.zeros((64, 64, 3), dtype=np.int16)
            p_alp = np.zeros((64, 64), dtype=np.uint8)
            sh, sw = roi.shape[:2]
            ox, oy = (64 - sw) // 2, (64 - sh) // 2
            if ox >= 0 and oy >= 0 and sh <= 64 and sw <= 64:
                p_rgb[oy:oy + sh, ox:ox + sw] = np.clip(np.rint(delta), -255, 255).astype(np.int16)
                p_alp[oy:oy + sh, ox:ox + sw] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
                sprites_patch.append(p_rgb)
                sprites_alpha.append(p_alp)
                sprites_pol.append(pol)
                sprites_hair.append(is_h)

    # Harvest from VisA train split
    for pf in sorted(visa_files):
        if len(sprites_patch) >= max_sprites // 2:
            break
        t = pq.read_table(pf)
        imgs = t["image"].to_pylist()
        msks = t["mask"].to_pylist()
        lbls = t["label"].to_pylist()
        anom_idx = [i for i, l in enumerate(lbls) if l == 1]
        for k, idx in enumerate(anom_idx):
            if k % 5 == 0:
                continue  # Strict val holdout!
            if len(sprites_patch) >= max_sprites // 2:
                break
            im = Image.open(io.BytesIO(imgs[idx]["bytes"])).convert("RGB")
            mk = Image.open(io.BytesIO(msks[idx]["bytes"])).convert("L")
            _harvest_from_pair(np.asarray(im, dtype=np.uint8), np.asarray(mk, dtype=np.uint8) > 127)

    # Harvest from MVTec AD train split
    if mvtec_dir and mvtec_dir.exists():
        for cat in sorted(MVTEC_ALLOWED_DEFECTS.keys()):
            if len(sprites_patch) >= max_sprites:
                break
            tdir = mvtec_dir / cat / "test"
            gt_dir = mvtec_dir / cat / "ground_truth"
            if not tdir.exists():
                continue
            for def_type in sorted(MVTEC_ALLOWED_DEFECTS[cat]):
                ddir = tdir / def_type
                gdir = gt_dir / def_type
                if not ddir.exists() or not gdir.exists():
                    continue
                for k, p in enumerate(sorted(ddir.glob("*.png"))):
                    if k % 5 == 0:
                        continue  # Strict val holdout!
                    if len(sprites_patch) >= max_sprites:
                        break
                    gp = gdir / f"{p.stem}_mask.png"
                    if not gp.exists():
                        continue
                    im = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
                    mk = np.asarray(Image.open(gp).convert("L"), dtype=np.uint8) > 127
                    _harvest_from_pair(im, mk)

    np.savez_compressed(
        out_path,
        delta_rgb=np.stack(sprites_patch, axis=0) if sprites_patch else np.zeros((0, 64, 64, 3), dtype=np.int16),
        alpha=np.stack(sprites_alpha, axis=0) if sprites_alpha else np.zeros((0, 64, 64), dtype=np.uint8),
        polarity=np.array(sprites_pol, dtype=np.int8),
        is_hair=np.array(sprites_hair, dtype=np.int8),
    )
    print(f"Extracted {len(sprites_patch)} real defect sprites -> {out_path}", flush=True)
    return out_path


def inject_optical_and_real_defects(
    clean01: np.ndarray,
    avoid_mask: np.ndarray,
    rng: np.random.Generator,
    sprites: dict[str, np.ndarray] | None,
    n_bright: int,
    n_dark: int,
    n_hair: int,
    defocus_sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Injects:
      - Real defect sprites extracted from VisA/MVTec train
      - Crisp tiny pinpoint bright/dark dust (including on dark FDM ridges)
      - Cubic S-curves and long low-contrast translucent thin optical hairs (1.0-2.6px wide, alpha 0.14-0.78)
    """
    h, w, _ = clean01.shape
    dirty = clean01.copy()
    bright_a = np.zeros((h, w), dtype=np.float32)
    dark_a = np.zeros((h, w), dtype=np.float32)
    hair_a = np.zeros((h, w), dtype=np.float32)
    lstar_map = srgb_to_lstar01(dirty)

    # 1. Composite 1-3 real sprites if available
    if sprites is not None and len(sprites["polarity"]) > 0 and rng.random() < 0.55:
        n_sp = int(rng.integers(1, 4))
        for _ in range(n_sp):
            si = int(rng.integers(0, len(sprites["polarity"])))
            d_rgb = sprites["delta_rgb"][si].astype(np.float32) / 255.0
            alp = sprites["alpha"][si].astype(np.float32) / 255.0
            pol = int(sprites["polarity"][si])
            ish = int(sprites["is_hair"][si])
            cx = int(rng.integers(40, w - 40))
            cy = int(rng.integers(40, h - 40))
            if avoid_mask[cy, cx]:
                continue
            krot = int(rng.integers(0, 4))
            if krot:
                d_rgb = np.rot90(d_rgb, krot)
                alp = np.rot90(alp, krot)
            y0, x0 = cy - 32, cx - 32
            gain = float(rng.uniform(0.65, 1.35))
            a_eff = np.clip(alp * float(rng.uniform(0.65, 1.0)), 0.0, 1.0)
            dirty[y0:y0 + 64, x0:x0 + 64] = np.clip(
                dirty[y0:y0 + 64, x0:x0 + 64] + d_rgb * gain * a_eff[..., None], 0.0, 1.0
            )
            if ish:
                hair_a[y0:y0 + 64, x0:x0 + 64] = np.maximum(hair_a[y0:y0 + 64, x0:x0 + 64], a_eff)
            elif pol >= 0:
                bright_a[y0:y0 + 64, x0:x0 + 64] = np.maximum(bright_a[y0:y0 + 64, x0:x0 + 64], a_eff)
            else:
                dark_a[y0:y0 + 64, x0:x0 + 64] = np.maximum(dark_a[y0:y0 + 64, x0:x0 + 64], a_eff)

    # 2. Micro-specks (down to 1.5px pinpoints + soft matte specks)
    for is_bright, cnt in ((True, n_bright), (False, n_dark)):
        for _ in range(cnt):
            cx = int(rng.integers(10, w - 10))
            cy = int(rng.integers(10, h - 10))
            if avoid_mask[cy, cx]:
                continue
            loc_L = float(np.mean(lstar_map[max(0, cy - 2):min(h, cy + 3), max(0, cx - 2):min(w, cx + 3)]))
            beff = True if (not is_bright and loc_L < 0.14) else is_bright
            rx = float(rng.uniform(0.65, 2.8)) if defocus_sigma == 0.0 else float(rng.uniform(1.6, 5.0))
            ry = float(rng.uniform(0.60, 2.4)) if defocus_sigma == 0.0 else float(rng.uniform(1.4, 4.4))
            ang = math.radians(float(rng.uniform(0.0, 180.0)))
            pad = 16
            x0, y0 = max(0, cx - pad), max(0, cy - pad)
            x1, y1 = min(w, cx + pad), min(h, cy + pad)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx, dy = xx - cx, yy - cy
            u = dx * math.cos(ang) + dy * math.sin(ang)
            v = -dx * math.sin(ang) + dy * math.cos(ang)
            alp = np.exp(-1.5 * ((u / rx) ** 2 + (v / ry) ** 2)) * float(rng.uniform(0.38, 0.96))
            alp = np.clip(alp, 0.0, 1.0)
            if beff:
                dL = float(rng.uniform(0.06, 0.48))
                col = np.array([1.0, 0.99, 0.96], dtype=np.float32) * lstar_to_srgb_scalar(min(0.99, loc_L + dL))
                dirty[y0:y1, x0:x1] = dirty[y0:y1, x0:x1] * (1.0 - alp[..., None]) + col[None, None, :] * alp[..., None]
                bright_a[y0:y1, x0:x1] = np.maximum(bright_a[y0:y1, x0:x1], alp)
            else:
                dL = float(rng.uniform(0.05, 0.36))
                col = np.array([1.0, 0.98, 0.95], dtype=np.float32) * lstar_to_srgb_scalar(max(0.02, loc_L - dL))
                dirty[y0:y1, x0:x1] = dirty[y0:y1, x0:x1] * (1.0 - alp[..., None]) + col[None, None, :] * alp[..., None]
                dark_a[y0:y1, x0:x1] = np.maximum(dark_a[y0:y1, x0:x1], alp)

    # 3. Optically realistic cubic S-curves & long translucent thin hairs
    for _ in range(n_hair):
        p0 = np.array([rng.uniform(16, w - 16), rng.uniform(16, h - 16)], dtype=np.float32)
        if avoid_mask[int(p0[1]), int(p0[0])]:
            continue
        length = float(rng.uniform(18.0, 165.0))
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        dir_v = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
        perp = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float32)
        p3 = np.clip(p0 + dir_v * length, 8, w - 9)
        amp1 = float(rng.uniform(-0.42, 0.42)) * length
        # 60% S-curve (opposite inflection), 40% C-curve
        amp2 = -amp1 * float(rng.uniform(0.45, 1.15)) if rng.random() < 0.60 else amp1 * float(rng.uniform(0.5, 1.1))
        p1 = np.clip(p0 + dir_v * (0.33 * length) + perp * amp1, 8, w - 9)
        p2 = np.clip(p0 + dir_v * (0.67 * length) + perp * amp2, 8, w - 9)

        ts = np.linspace(0.0, 1.0, 128, dtype=np.float32)[:, None]
        pts = ((1 - ts) ** 3) * p0 + 3 * ((1 - ts) ** 2) * ts * p1 + 3 * (1 - ts) * (ts ** 2) * p2 + (ts ** 3) * p3
        pts_int = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)

        hmask = np.zeros((h, w), dtype=np.float32)
        width_px = float(rng.uniform(0.8, 2.4))
        cv2.polylines(hmask, [pts_int], isClosed=False, color=1.0, thickness=max(1, int(round(width_px))), lineType=cv2.LINE_AA)
        if width_px < 1.25:
            hmask *= (width_px / 1.25)
        if defocus_sigma == 0.0 and rng.random() < 0.45:
            hmask = cv2.GaussianBlur(hmask, (0, 0), float(rng.uniform(0.25, 0.70)))
        # Include translucent low-alpha hairs (0.14..0.78) to match real macro fibers
        alpha_scale = float(rng.uniform(0.14, 0.78))
        alpha = np.clip(hmask * alpha_scale, 0.0, 1.0)
        loc_L = float(lstar_map[int(p0[1]), int(p0[0])])
        if loc_L < 0.42 or rng.random() < 0.45:
            hair_col = np.array([0.88, 0.87, 0.85], dtype=np.float32) * float(rng.uniform(0.55, 1.0))
        else:
            hair_col = np.array([0.14, 0.13, 0.12], dtype=np.float32) * float(rng.uniform(0.35, 1.6))
        dirty = dirty * (1.0 - alpha[..., None]) + np.clip(hair_col, 0.0, 1.0)[None, None, :] * alpha[..., None]
        hair_a = np.maximum(hair_a, alpha)

    if defocus_sigma > 0.0:
        dirty = cv2.GaussianBlur(dirty, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        bright_a = cv2.GaussianBlur(bright_a, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        dark_a = cv2.GaussianBlur(dark_a, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        hair_a = cv2.GaussianBlur(hair_a, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        thr_d, thr_h = max(0.03, 0.12 / (1.0 + 0.35 * defocus_sigma)), max(0.025, 0.08 / (1.0 + 0.3 * defocus_sigma))
    else:
        thr_d, thr_h = 0.09, 0.06

    if rng.random() < 0.65:
        ns = float(rng.uniform(0.0010, 0.0038))
        dirty = np.clip(dirty + rng.normal(0.0, ns, size=dirty.shape).astype(np.float32), 0.0, 1.0)

    return np.clip(dirty, 0.0, 1.0), (bright_a > thr_d), (dark_a > thr_d), (hair_a > thr_h)


# ---------------------------------------------------------------------------
# Builders: Val Suites & Sequential Training Shards
# ---------------------------------------------------------------------------

def save_val_tile(out_dir: Path, idx: int, name_tag: str, rgb_u8: np.ndarray, mask4_u8: np.ndarray, is_16bit: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_name = f"{idx:04d}_{name_tag}_img.png"
    msk_name = f"{idx:04d}_{name_tag}_mask4.png"
    if is_16bit:
        arr16 = (rgb_u8.astype(np.uint16) * 257) if rgb_u8.dtype == np.uint8 else np.clip(np.rint(rgb_u8 * 65535.0), 0, 65535).astype(np.uint16)
        # cv2 writes 16-bit PNG natively (BGR)
        cv2.imwrite(str(out_dir / img_name), cv2.cvtColor(arr16, cv2.COLOR_RGB2BGR))
    else:
        Image.fromarray(rgb_u8, mode="RGB").save(out_dir / img_name)
    Image.fromarray(mask4_u8, mode="RGBA").save(out_dir / msk_name)
    return {
        "image": img_name,
        "mask4": msk_name,
        "category": name_tag,
        "has_defect": bool(mask4_u8[..., :3].any()),
        "bits": 16 if is_16bit else 8,
    }


def build_validation_suites(
    work_dir: Path,
    visa_test_files: list[Path],
    mvtec_dir: Path | None,
    cc0_val: list[Path],
    rng: np.random.Generator,
) -> None:
    val_root = work_dir / "val_suites"

    # 1. VisA-Val (strict holdout i % 5 == 0 from each VisA test parquet)
    visa_val_dir = val_root / "visa_val"
    if not (visa_val_dir / "manifest.json").exists():
        records = []
        idx = 0
        for pf in sorted(visa_test_files):
            cat = pf.name.split(".")[0]
            t = pq.read_table(pf)
            imgs = t["image"].to_pylist()
            msks = t["mask"].to_pylist()
            lbls = t["label"].to_pylist()
            anom_idx = [i for i, l in enumerate(lbls) if l == 1]
            good_idx = [i for i, l in enumerate(lbls) if l == 0]
            # Up to 17 anomalous + 5 clean per category (204 anom + 60 clean = 264 total)
            for k, ridx in enumerate(anom_idx):
                if k % 5 != 0 or k // 5 >= 17:
                    continue
                rgb = np.asarray(Image.open(io.BytesIO(imgs[ridx]["bytes"])).convert("RGB"), dtype=np.uint8)
                mk = np.asarray(Image.open(io.BytesIO(msks[ridx]["bytes"])).convert("L"), dtype=np.uint8) > 127
                c_img, c_msk = extract_512_crop_around_mask(rgb, mk, rng, scale_mode="1.0x" if (k % 2 == 0) else "0.5x")
                m4 = remap_anomaly_mask_to_4ch(c_img, c_msk)
                records.append(save_val_tile(visa_val_dir, idx, f"visa_{cat}", c_img, m4))
                idx += 1
            for k, ridx in enumerate(good_idx):
                if k % 5 != 0 or k // 5 >= 5:
                    continue
                rgb = np.asarray(Image.open(io.BytesIO(imgs[ridx]["bytes"])).convert("RGB"), dtype=np.uint8)
                c_img, _ = extract_512_crop_around_mask(rgb, np.zeros(rgb.shape[:2], dtype=bool), rng, scale_mode="1.0x")
                records.append(save_val_tile(visa_val_dir, idx, f"visa_{cat}_clean", c_img, np.zeros((512, 512, 4), dtype=np.uint8)))
                idx += 1
        (visa_val_dir / "manifest.json").write_text(json.dumps(records, indent=2))
        print(f"[Val] VisA-Val built: {len(records)} tiles", flush=True)

    # 2. MVTec-Val (strict holdout i % 5 == 0 per category/defect_type)
    mvtec_val_dir = val_root / "mvtec_val"
    if mvtec_dir and mvtec_dir.exists() and not (mvtec_val_dir / "manifest.json").exists():
        records = []
        idx = 0
        for cat in sorted(MVTEC_ALLOWED_DEFECTS.keys()):
            mat = MVTEC_MATERIAL_BUCKET[cat]
            tdir = mvtec_dir / cat / "test"
            gt_dir = mvtec_dir / cat / "ground_truth"
            # Collect anomalous holdouts across allowed defects (cap 14 per cat -> ~200 def)
            cat_def = 0
            for def_type in sorted(MVTEC_ALLOWED_DEFECTS[cat]):
                ddir = tdir / def_type
                gdir = gt_dir / def_type
                if not ddir.exists() or not gdir.exists():
                    continue
                for k, p in enumerate(sorted(ddir.glob("*.png"))):
                    if k % 5 != 0 or cat_def >= 14:
                        continue
                    gp = gdir / f"{p.stem}_mask.png"
                    if not gp.exists():
                        continue
                    rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
                    mk = np.asarray(Image.open(gp).convert("L"), dtype=np.uint8) > 127
                    c_img, c_msk = extract_512_crop_around_mask(rgb, mk, rng, scale_mode="1.0x" if (cat_def % 2 == 0) else "0.5x")
                    m4 = remap_anomaly_mask_to_4ch(c_img, c_msk)
                    records.append(save_val_tile(mvtec_val_dir, idx, f"mvtec_{mat}_{cat}", c_img, m4))
                    idx += 1
                    cat_def += 1
            # Add up to 5 clean crops from test/good (never seen in train)
            gdir_good = tdir / "good"
            if gdir_good.exists():
                for k, p in enumerate(sorted(gdir_good.glob("*.png"))):
                    if k % 5 != 0 or k // 5 >= 5:
                        continue
                    rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
                    c_img, _ = extract_512_crop_around_mask(rgb, np.zeros(rgb.shape[:2], dtype=bool), rng, scale_mode="1.0x")
                    records.append(save_val_tile(mvtec_val_dir, idx, f"mvtec_{mat}_{cat}_clean", c_img, np.zeros((512, 512, 4), dtype=np.uint8)))
                    idx += 1
        (mvtec_val_dir / "manifest.json").write_text(json.dumps(records, indent=2))
        print(f"[Val] MVTec-Val built: {len(records)} tiles", flush=True)

    # 3. Synth-16bit-Bench (180 deterministic 16-bit tiles across 9 multi-material + hard-neg buckets)
    synth_dir = val_root / "synth16_bench"
    if not (synth_dir / "manifest.json").exists() and cc0_val:
        buckets = [
            "fdm_print", "matte_plastic", "glossy_plastic", "metal",
            "dark_glass_lcd", "fabric_leather_ceramic", "defocused",
            "hard_neg_wood", "hard_neg_fillets_text_bokeh",
        ]
        records = []
        idx = 0
        for b in buckets:
            for k in range(20):
                src_p = cc0_val[(idx) % len(cc0_val)]
                raw = np.asarray(Image.open(src_p).convert("RGB"), dtype=np.float32) / 255.0
                base, _ = extract_512_crop_around_mask((raw * 255).astype(np.uint8), np.zeros(raw.shape[:2], dtype=bool), rng, "1.0x")
                surf = base.astype(np.float32) / 255.0
                prot = np.zeros((512, 512), dtype=np.float32)
                defocus_s = 0.0
                n_b, n_d, n_h = 8, 6, 4

                if b == "fdm_print":
                    surf, prot = synthesize_fdm_surface(surf, rng)
                elif b == "matte_plastic":
                    tint = np.array([rng.uniform(0.12, 0.85)] * 3, dtype=np.float32)
                    surf = np.clip(tint + 0.12 * (surf - surf.mean()), 0.04, 0.96)
                elif b == "glossy_plastic":
                    tint = np.array([rng.uniform(0.08, 0.35)] * 3, dtype=np.float32)
                    surf = np.clip(tint + 0.10 * (surf - surf.mean()), 0.03, 0.92)
                    surf, prot = add_targeted_hard_negatives(surf, rng, "glints")
                elif b == "dark_glass_lcd":
                    surf = np.full((512, 512, 3), rng.uniform(0.14, 0.36), dtype=np.float32)
                    surf, prot = add_targeted_hard_negatives(surf, rng, "lcd_digits")
                elif b == "defocused":
                    defocus_s = float(rng.uniform(2.0, 4.5))
                elif b == "hard_neg_wood":
                    n_b = n_d = n_h = 0
                    # Synthesize warm wood-like grain gradient + no defects
                    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
                    grain = 0.05 * np.sin(yy * 0.25 + np.sin(xx * 0.04) * 2.5)
                    surf = np.clip(np.stack([0.62 + grain, 0.42 + grain * 0.65, 0.20 + grain * 0.3], axis=-1), 0.05, 0.95)
                    prot[:] = 1.0
                elif b == "hard_neg_fillets_text_bokeh":
                    n_b = n_d = n_h = 0
                    surf = np.full((512, 512, 3), rng.uniform(0.10, 0.72), dtype=np.float32)
                    kind = ("circular_seam", "vent_holes", "fdm_chamfer", "lcd_digits")[k % 4]
                    surf, prot = add_targeted_hard_negatives(surf, rng, kind)

                dirty01, bm, dm, hm = inject_optical_and_real_defects(surf, prot > 0.4, rng, None, n_b, n_d, n_h, defocus_sigma=defocus_s)
                m4 = np.zeros((512, 512, 4), dtype=np.uint8)
                m4[..., 0] = bm.astype(np.uint8) * 255
                m4[..., 1] = dm.astype(np.uint8) * 255
                m4[..., 2] = hm.astype(np.uint8) * 255
                m4[..., 3] = np.clip(np.rint(prot * 255.0), 0, 255).astype(np.uint8)
                records.append(save_val_tile(synth_dir, idx, b, dirty01, m4, is_16bit=True))
                idx += 1
        (synth_dir / "manifest.json").write_text(json.dumps(records, indent=2))
        print(f"[Val] Synth-16bit-Bench built: {len(records)} tiles", flush=True)


def build_training_shards(
    work_dir: Path,
    visa_files: list[Path],
    mvtec_dir: Path | None,
    cc0_train: list[Path],
    sprites_path: Path,
    total_samples: int,
    shard_size: int,
    rng: np.random.Generator,
) -> None:
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    if (shards_dir / "shards_manifest.json").exists():
        print(f"Training shards already exist at {shards_dir}", flush=True)
        return

    sp_npz = np.load(sprites_path)
    sprites = {k: sp_npz[k] for k in sp_npz.files}

    # Index all VisA + MVTec train samples (strictly index % 5 != 0)
    real_def_pool: list[tuple[str, Any]] = []
    real_clean_pool: list[tuple[str, Any]] = []

    for pf in sorted(visa_files):
        t = pq.read_table(pf, columns=["label"])
        lbls = t["label"].to_pylist()
        anom_k, good_k = 0, 0
        for row_i, lbl in enumerate(lbls):
            if lbl == 1:
                if anom_k % 5 != 0:
                    real_def_pool.append(("visa", (pf, row_i)))
                anom_k += 1
            else:
                if good_k % 5 != 0:
                    real_clean_pool.append(("visa", (pf, row_i)))
                good_k += 1

    if mvtec_dir and mvtec_dir.exists():
        for cat in sorted(MVTEC_ALLOWED_DEFECTS.keys()):
            tdir = mvtec_dir / cat / "test"
            gt_dir = mvtec_dir / cat / "ground_truth"
            for def_type in sorted(MVTEC_ALLOWED_DEFECTS[cat]):
                ddir, gdir = tdir / def_type, gt_dir / def_type
                if not ddir.exists() or not gdir.exists():
                    continue
                for k, p in enumerate(sorted(ddir.glob("*.png"))):
                    if k % 5 == 0:
                        continue
                    gp = gdir / f"{p.stem}_mask.png"
                    if gp.exists():
                        real_def_pool.append(("mvtec", (p, gp)))
            for gpath in (mvtec_dir / cat / "train" / "good").glob("*.png"):
                real_clean_pool.append(("mvtec_clean", gpath))

    print(f"Train pools: real_def={len(real_def_pool)}, real_clean={len(real_clean_pool)}, cc0={len(cc0_train)}", flush=True)

    # Cache open VisA parquet tables one at a time cleanly? Better: read all row groups per parquet batch or sample sequentially!
    # To keep RAM under 500 MB, cache max 2 VisA parquet files in memory at once via LRU.
    pq_cache: dict[Path, Any] = {}

    def _load_real_item(item: tuple[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        kind, ref = item
        if kind == "visa":
            pf, ridx = ref
            if pf not in pq_cache:
                if len(pq_cache) >= 2:
                    pq_cache.clear()
                pq_cache[pf] = pq.read_table(pf)
            tbl = pq_cache[pf]
            img_b = tbl["image"][ridx].as_py()["bytes"]
            msk_b = tbl["mask"][ridx].as_py()["bytes"] if tbl["mask"][ridx].as_py() else None
            rgb = np.asarray(Image.open(io.BytesIO(img_b)).convert("RGB"), dtype=np.uint8)
            mk = np.asarray(Image.open(io.BytesIO(msk_b)).convert("L"), dtype=np.uint8) > 127 if msk_b else np.zeros(rgb.shape[:2], dtype=bool)
            return rgb, mk
        if kind == "mvtec":
            p, gp = ref
            rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            mk = np.asarray(Image.open(gp).convert("L"), dtype=np.uint8) > 127
            return rgb, mk
        p = ref
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        return rgb, np.zeros(rgb.shape[:2], dtype=bool)

    cc0_imgs = [p for p in cc0_train]
    rng.shuffle(real_def_pool)
    rng.shuffle(real_clean_pool)

    buf_rgb: list[np.ndarray] = []
    buf_m4: list[np.ndarray] = []
    buf_cat: list[str] = []
    shard_files: list[dict[str, Any]] = []

    def _flush_shard() -> None:
        if not buf_rgb:
            return
        sid = len(shard_files)
        spath = shards_dir / f"shard_{sid:03d}.npz"
        np.savez(
            spath,
            rgb=np.stack(buf_rgb, axis=0),
            mask4=np.stack(buf_m4, axis=0),
            cats=np.array(buf_cat),
        )
        shard_files.append({"file": spath.name, "count": len(buf_rgb)})
        print(f"  Saved {spath.name} ({len(buf_rgb)} tiles, {spath.stat().st_size / (1024*1024):.1f} MB)", flush=True)
        buf_rgb.clear()
        buf_m4.clear()
        buf_cat.clear()

    def_cursor = 0
    cln_cursor = 0

    for i in range(total_samples):
        u = rng.random()
        scale_mode = "1.0x" if (i % 2 == 0) else "0.5x"

        if u < 0.35 and real_def_pool:
            # 35% Real defects from VisA / MVTec train
            item = real_def_pool[def_cursor % len(real_def_pool)]
            def_cursor += 1
            raw_rgb, raw_mk = _load_real_item(item)
            c_img, c_msk = extract_512_crop_around_mask(raw_rgb, raw_mk, rng, scale_mode=scale_mode)
            if rng.random() < 0.5:
                c_img = np.fliplr(c_img)
                c_msk = np.fliplr(c_msk)
            krot = int(rng.integers(0, 4))
            if krot:
                c_img = np.rot90(c_img, krot)
                c_msk = np.rot90(c_msk, krot)
            m4 = remap_anomaly_mask_to_4ch(c_img, c_msk)
            cat_name = f"real_{item[0]}_{scale_mode}"

        elif u < 0.70:
            # 35% Real-sprite + Optically realistic semi-transparent hairs/dust on CC0 or FDM/plastic/metal
            src_p = cc0_imgs[i % len(cc0_imgs)]
            raw = np.asarray(Image.open(src_p).convert("RGB"), dtype=np.uint8)
            c_img, _ = extract_512_crop_around_mask(raw, np.zeros(raw.shape[:2], dtype=bool), rng, scale_mode=scale_mode)
            surf = c_img.astype(np.float32) / 255.0
            prot = np.zeros((512, 512), dtype=np.float32)
            defocus_s = 0.0
            sub = rng.random()
            if sub < 0.30:
                surf, prot = synthesize_fdm_surface(surf, rng, scale_factor=1.0 if scale_mode == "1.0x" else 0.55)
                if rng.random() < 0.35:
                    surf, prot2 = add_targeted_hard_negatives(surf, rng, "fdm_chamfer")
                    prot = np.maximum(prot, prot2)
                n_b, n_d, n_h = int(rng.integers(5, 16)), int(rng.integers(2, 8)), int(rng.integers(2, 6))
                cat_name = f"synth_fdm_{scale_mode}"
            elif sub < 0.65:
                # Matte/glossy plastic including mild defocus
                tint = np.array([rng.uniform(0.10, 0.86)] * 3, dtype=np.float32)
                surf = np.clip(tint + 0.14 * (surf - surf.mean()), 0.04, 0.96)
                if rng.random() < 0.30:
                    defocus_s = float(rng.uniform(1.6, 4.2))
                n_b, n_d, n_h = int(rng.integers(4, 14)), int(rng.integers(4, 12)), int(rng.integers(3, 7))
                cat_name = f"synth_plastic_{scale_mode}"
            else:
                if rng.random() < 0.25:
                    surf = np.full((512, 512, 3), rng.uniform(0.15, 0.38), dtype=np.float32)
                    surf, prot = add_targeted_hard_negatives(surf, rng, "lcd_digits")
                n_b, n_d, n_h = int(rng.integers(4, 12)), int(rng.integers(4, 10)), int(rng.integers(2, 6))
                cat_name = f"synth_multi_{scale_mode}"

            dirty01, bm, dm, hm = inject_optical_and_real_defects(surf, prot > 0.35, rng, sprites, n_b, n_d, n_h, defocus_sigma=defocus_s)
            c_img = np.clip(np.rint(dirty01 * 255.0), 0, 255).astype(np.uint8)
            m4 = np.zeros((512, 512, 4), dtype=np.uint8)
            m4[..., 0] = bm.astype(np.uint8) * 255
            m4[..., 1] = dm.astype(np.uint8) * 255
            m4[..., 2] = hm.astype(np.uint8) * 255
            m4[..., 3] = np.clip(np.rint(prot * 255.0), 0, 255).astype(np.uint8)

        else:
            # 30% Targeted Hard Negatives (circular_seam, vent_holes, fdm_chamfer, lcd_digits, glints, clean VisA/MVTec)
            hn_r = rng.random()
            if hn_r < 0.35 and real_clean_pool:
                item = real_clean_pool[cln_cursor % len(real_clean_pool)]
                cln_cursor += 1
                raw_rgb, _ = _load_real_item(item)
                c_img, _ = extract_512_crop_around_mask(raw_rgb, np.zeros(raw_rgb.shape[:2], dtype=bool), rng, scale_mode=scale_mode)
                m4 = np.zeros((512, 512, 4), dtype=np.uint8)
                m4[..., 3] = 255  # protect real clean macro structure
                cat_name = f"hardneg_clean_{scale_mode}"
            else:
                src_p = cc0_imgs[i % len(cc0_imgs)]
                raw = np.asarray(Image.open(src_p).convert("RGB"), dtype=np.uint8)
                c_img, _ = extract_512_crop_around_mask(raw, np.zeros(raw.shape[:2], dtype=bool), rng, scale_mode=scale_mode)
                surf = c_img.astype(np.float32) / 255.0
                kind = ("circular_seam", "vent_holes", "fdm_chamfer", "lcd_digits", "glints")[i % 5]
                if kind == "fdm_chamfer":
                    surf, prot0 = synthesize_fdm_surface(surf, rng)
                else:
                    tint = np.array([rng.uniform(0.10, 0.80)] * 3, dtype=np.float32)
                    surf = np.clip(tint + 0.12 * (surf - surf.mean()), 0.04, 0.94)
                    prot0 = np.zeros((512, 512), dtype=np.float32)
                surf, prot1 = add_targeted_hard_negatives(surf, rng, kind)
                prot = np.maximum(prot0, prot1)
                c_img = np.clip(np.rint(surf * 255.0), 0, 255).astype(np.uint8)
                m4 = np.zeros((512, 512, 4), dtype=np.uint8)
                m4[..., 3] = np.clip(np.rint(prot * 255.0), 0, 255).astype(np.uint8)
                cat_name = f"hardneg_{kind}_{scale_mode}"

        buf_rgb.append(c_img)
        buf_m4.append(m4)
        buf_cat.append(cat_name)
        if len(buf_rgb) >= shard_size:
            _flush_shard()

    _flush_shard()
    (shards_dir / "shards_manifest.json").write_text(json.dumps({
        "total_samples": total_samples,
        "shard_size": shard_size,
        "shards": shard_files,
    }, indent=2))
    print(f"Built {len(shard_files)} sequential shards totaling {total_samples} tiles in {shards_dir}", flush=True)


def append_hard_real_shard(
    work_dir: Path,
    cc0_train: list[Path],
    sprites_path: Path,
    rng: np.random.Generator,
    count: int = 600,
    shard_name: str = "shard_008_hard_real.npz",
) -> Path:
    """Appends a balanced 600-tile hard-real training shard without altering existing shards or touching holdout images."""
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    sprites = dict(np.load(sprites_path)) if sprites_path.exists() else None
    kinds = ("large_circular_seam", "vent_holes_row", "recessed_slot", "fdm_wall_rim")

    buf_rgb: list[np.ndarray] = []
    buf_m4: list[np.ndarray] = []
    buf_cat: list[str] = []

    for i in range(count):
        src_p = cc0_train[i % len(cc0_train)]
        raw = np.asarray(Image.open(src_p).convert("RGB"), dtype=np.uint8)
        scale_mode = "1.0x" if (i % 2 == 0) else "0.5x"
        c_img, _ = extract_512_crop_around_mask(raw, np.zeros(raw.shape[:2], dtype=bool), rng, scale_mode=scale_mode)
        surf = c_img.astype(np.float32) / 255.0
        kind = kinds[i % len(kinds)]

        def _make_base(s0: np.ndarray, k: str) -> tuple[np.ndarray, np.ndarray]:
            if k == "fdm_wall_rim":
                s1, p0 = synthesize_fdm_surface(s0, rng, scale_factor=1.0 if scale_mode == "1.0x" else 0.55)
            else:
                # Off-white / grey / warm beige / dark matte plastic with subtle radial vignette
                base_val = float(rng.uniform(0.62, 0.88)) if rng.random() < 0.72 else float(rng.uniform(0.08, 0.35))
                tint = np.array([base_val, base_val * float(rng.uniform(0.96, 1.02)), base_val * float(rng.uniform(0.90, 1.01))], dtype=np.float32)
                s1 = np.clip(tint[None, None, :] + 0.06 * (s0 - s0.mean()), 0.03, 0.96).astype(np.float32)
                p0 = np.zeros((512, 512), dtype=np.float32)
            s2, p1 = add_hard_real_geometry(s1, rng, k)
            return s2, np.maximum(p0, p1)

        if i < 180:
            # 180 pure hard-negative geometry tiles (defect = 0, protect = 1)
            surf, prot = _make_base(surf, kind)
            c_out = np.clip(np.rint(surf * 255.0), 0, 255).astype(np.uint8)
            m4 = np.zeros((512, 512, 4), dtype=np.uint8)
            m4[..., 3] = np.clip(np.rint(prot * 255.0), 0, 255).astype(np.uint8)
            cat_name = f"hardreal_geom_{kind}_{scale_mode}"
        elif i < 420:
            # 240 mixed tiles: hard-real geometry + pinpoint dust & faint translucent S-hairs nearby
            surf, prot = _make_base(surf, kind)
            defocus_s = float(rng.uniform(0.8, 2.6)) if rng.random() < 0.35 else 0.0
            n_b = int(rng.integers(4, 14))
            n_d = int(rng.integers(3, 10))
            n_h = int(rng.integers(2, 6))
            dirty01, bm, dm, hm = inject_optical_and_real_defects(surf, prot > 0.20, rng, sprites, n_b, n_d, n_h, defocus_sigma=defocus_s)
            c_out = np.clip(np.rint(dirty01 * 255.0), 0, 255).astype(np.uint8)
            m4 = np.zeros((512, 512, 4), dtype=np.uint8)
            m4[..., 0] = bm.astype(np.uint8) * 255
            m4[..., 1] = dm.astype(np.uint8) * 255
            m4[..., 2] = hm.astype(np.uint8) * 255
            m4[..., 3] = np.clip(np.rint(prot * 255.0), 0, 255).astype(np.uint8)
            cat_name = f"hardreal_mixed_{kind}_{scale_mode}"
        else:
            # 180 clean surfaces (matte plastic gradients + clean FDM) with y = 0
            if rng.random() < 0.45:
                surf, prot = synthesize_fdm_surface(surf, rng, scale_factor=1.0 if scale_mode == "1.0x" else 0.55)
            else:
                base_val = float(rng.uniform(0.06, 0.88))
                tint = np.array([base_val, base_val * float(rng.uniform(0.97, 1.02)), base_val * float(rng.uniform(0.92, 1.0))], dtype=np.float32)
                surf = np.clip(tint[None, None, :] + 0.05 * (surf - surf.mean()), 0.03, 0.96).astype(np.float32)
                prot = np.zeros((512, 512), dtype=np.float32)
            c_out = np.clip(np.rint(surf * 255.0), 0, 255).astype(np.uint8)
            m4 = np.zeros((512, 512, 4), dtype=np.uint8)
            m4[..., 3] = np.clip(np.rint(prot * 255.0), 0, 255).astype(np.uint8)
            cat_name = f"hardreal_clean_{scale_mode}"

        buf_rgb.append(c_out)
        buf_m4.append(m4)
        buf_cat.append(cat_name)

    spath = shards_dir / shard_name
    np.savez(spath, rgb=np.stack(buf_rgb, axis=0), mask4=np.stack(buf_m4, axis=0), cats=np.array(buf_cat))
    mpath = shards_dir / "shards_manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"total_samples": 0, "shard_size": count, "shards": []}
    existing = [s for s in manifest.get("shards", []) if s.get("file") != shard_name]
    existing.append({"file": shard_name, "count": len(buf_rgb)})
    manifest["shards"] = existing
    manifest["total_samples"] = sum(int(s["count"]) for s in existing)
    mpath.write_text(json.dumps(manifest, indent=2))
    print(f"Appended {shard_name} ({len(buf_rgb)} tiles, {spath.stat().st_size / (1024*1024):.1f} MB) to {mpath}", flush=True)
    return spath


def append_clean_specks_shard(
    work_dir: Path,
    cc0_train: list[Path],
    sprites_path: Path,
    rng: np.random.Generator,
    count: int = 240,
    shard_name: str = "shard_009_clean_specks.npz",
) -> Path:
    """
    Appends 240 balanced tiles of smooth/gradient/grained plastics, brushed metal, and multi-angle
    (0/35/90/random) dark & light FDM ridges with crisp and defocused bokeh Gaussian dust specks
    (sigma=0.9..5.5) and fine hairs, strictly labeled protect=0 over all defect regions so the
    model never confuses clean bright dust with specular glints.
    """
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    sprites = dict(np.load(sprites_path)) if sprites_path.exists() else None
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)

    buf_rgb: list[np.ndarray] = []
    buf_m4: list[np.ndarray] = []
    buf_cat: list[str] = []

    for i in range(count):
        scale_mode = "1.0x" if (i % 2 == 0) else "0.5x"
        mode = i % 4
        prot = np.zeros((512, 512), dtype=np.float32)

        if mode == 0:
            # Smooth / gradient matte & glossy plastic + optional slight camera noise
            gx = float(rng.uniform(0.02, 0.24)) * (xx / 512.0)
            gy = float(rng.uniform(0.01, 0.14)) * (yy / 512.0)
            base_v = float(rng.uniform(0.10, 0.78))
            wave = (0.014 * np.sin(xx * 0.7 + yy * 0.35)) if (i % 8 == 0) else 0.0
            surf = np.stack([
                np.clip(base_v + gx + gy + wave, 0.03, 0.92),
                np.clip((base_v + gx + gy + wave) * float(rng.uniform(0.95, 1.02)), 0.03, 0.92),
                np.clip((base_v + gx + gy + wave) * float(rng.uniform(0.90, 1.02)), 0.03, 0.92),
            ], axis=-1).astype(np.float32)
            if rng.random() < 0.55:
                surf = np.clip(surf + rng.normal(0.0, float(rng.uniform(0.002, 0.015)), surf.shape).astype(np.float32), 0.01, 0.98)
            mat = "smooth_plastic"
        elif mode == 1:
            # Brushed metal horizontal/diagonal streaks
            sheen = float(rng.uniform(0.32, 0.62)) + float(rng.uniform(0.06, 0.16)) * np.sin(xx / 512.0 * math.pi)
            streak = 0.022 * np.sin(yy * float(rng.uniform(1.2, 2.2)) + 0.04 * xx) + 0.012 * np.cos(yy * 3.1 - 0.03 * xx)
            v = np.clip(sheen + streak, 0.05, 0.92)
            surf = np.stack([v, v * 1.005, v * 1.015], axis=-1).astype(np.float32)
            mat = "metal"
        elif mode == 2:
            # Multi-angle FDM (explicitly covering 0, 35, 90 deg + random dark/light FDM) + concave fillet
            preset_angles = [0.0, 35.0, 90.0, float(rng.uniform(0.0, 180.0))]
            ang = math.radians(preset_angles[(i // 4) % 4])
            coord = xx * (-math.sin(ang)) + yy * math.cos(ang)
            per = float(rng.uniform(5.0, 11.0)) if scale_mode == "1.0x" else float(rng.uniform(3.2, 6.5))
            ridge = 0.030 * np.cos(coord / per * 2.0 * math.pi)
            is_dark = (rng.random() < 0.72)
            base_v = float(rng.uniform(0.06, 0.15)) if is_dark else float(rng.uniform(0.58, 0.82))
            v = np.clip(base_v + ridge, 0.02, 0.95)
            surf = np.stack([v, v, np.clip(v * 1.02, 0.02, 0.95)], axis=-1).astype(np.float32)
            prot = np.clip((ridge > 0.010).astype(np.float32) * 0.5, 0.0, 0.6)
            mat = "fdm_angle"
        else:
            # Defocused bokeh surface (smooth plastic gradient + blur)
            src_p = cc0_train[i % len(cc0_train)]
            raw = np.asarray(Image.open(src_p).convert("RGB"), dtype=np.uint8)
            c_img, _ = extract_512_crop_around_mask(raw, np.zeros(raw.shape[:2], dtype=bool), rng, scale_mode=scale_mode)
            s0 = c_img.astype(np.float32) / 255.0
            base_v = float(rng.uniform(0.14, 0.68))
            surf = np.clip(base_v + 0.08 * (s0 - s0.mean()), 0.04, 0.90).astype(np.float32)
            surf = cv2.GaussianBlur(surf, (0, 0), float(rng.uniform(1.5, 3.5)))
            mat = "bokeh_bg"

        dirty = surf.copy()
        bm = np.zeros((512, 512), dtype=bool)
        dm = np.zeros((512, 512), dtype=bool)
        hm = np.zeros((512, 512), dtype=bool)

        # Paint 3..10 Gaussian specks (both crisp sigma 0.9..2.4 & defocused bokeh sigma 3.0..5.5)
        n_specks = int(rng.integers(3, 11))
        for _ in range(n_specks):
            cx = float(rng.uniform(20.0, 492.0))
            cy = float(rng.uniform(20.0, 492.0))
            is_bokeh = (mode == 3) or (rng.random() < 0.30)
            sig = float(rng.uniform(3.0, 5.6)) if is_bokeh else float(rng.uniform(0.95, 2.5))
            loc_l = float(dirty[int(cy), int(cx)].mean())
            is_bright = True if (loc_l < 0.22 or rng.random() < 0.58) else False
            delta = float(rng.uniform(0.20, 0.55)) if is_bright else -float(rng.uniform(0.18, min(0.50, loc_l * 0.85 + 0.05)))
            g = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (sig ** 2)))
            dirty = np.clip(dirty + (g * delta)[..., None], 0.0, 1.0)
            m = g > 0.22
            if is_bright:
                bm |= m
            else:
                dm |= m
            # Strictly clear protect over defect & halo
            prot = np.where(g > 0.08, 0.0, prot)

        # Also add optical hairs + sprites on subset
        n_h = int(rng.integers(1, 4)) if rng.random() < 0.55 else 0
        if n_h > 0:
            dirty, bm2, dm2, hm2 = inject_optical_and_real_defects(dirty, np.zeros((512, 512), dtype=bool), rng, sprites if rng.random() < 0.4 else None, 2, 1, n_h, defocus_sigma=0.0)
            bm |= bm2
            dm |= dm2
            hm |= hm2

        def_any = bm | dm | hm
        prot = np.where(def_any, 0.0, prot)
        c_out = np.clip(np.rint(dirty * 255.0), 0, 255).astype(np.uint8)
        m4 = np.zeros((512, 512, 4), dtype=np.uint8)
        m4[..., 0] = bm.astype(np.uint8) * 255
        m4[..., 1] = dm.astype(np.uint8) * 255
        m4[..., 2] = hm.astype(np.uint8) * 255
        m4[..., 3] = np.clip(np.rint(prot * 255.0), 0, 255).astype(np.uint8)

        buf_rgb.append(c_out)
        buf_m4.append(m4)
        buf_cat.append(f"clean_specks_{mat}_{scale_mode}")

    spath = shards_dir / shard_name
    np.savez(spath, rgb=np.stack(buf_rgb, axis=0), mask4=np.stack(buf_m4, axis=0), cats=np.array(buf_cat))
    mpath = shards_dir / "shards_manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"total_samples": 0, "shard_size": count, "shards": []}
    existing = [s for s in manifest.get("shards", []) if s.get("file") != shard_name]
    existing.append({"file": shard_name, "count": len(buf_rgb)})
    manifest["shards"] = existing
    manifest["total_samples"] = sum(int(s["count"]) for s in existing)
    mpath.write_text(json.dumps(manifest, indent=2))
    print(f"Appended {shard_name} ({len(buf_rgb)} tiles, {spath.stat().st_size / (1024*1024):.1f} MB) to {mpath}", flush=True)
    return spath


def main() -> None:
    parser = argparse.ArgumentParser(description="DustGone v0.6.0 Corpus, Val Suites, and Sequential Shards")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--visa-dir", type=Path, required=True, help="Directory containing *.test*.parquet")
    parser.add_argument("--mvtec-dir", type=Path, default=None)
    parser.add_argument("--cc0-dir", type=Path, required=True)
    parser.add_argument("--train-samples", type=int, default=3600)
    parser.add_argument("--shard-size", type=int, default=450)
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument("--append-hardreal-shard", action="store_true")
    parser.add_argument("--hardreal-count", type=int, default=600)
    parser.add_argument("--append-clean-specks-shard", action="store_true")
    parser.add_argument("--clean-specks-count", type=int, default=240)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cc0_train, cc0_val = prepare_cc0_surfaces(args.cc0_dir)
    sprites_p = args.work_dir / "real_sprites" / "sprites.npz"

    if args.append_hardreal_shard:
        append_hard_real_shard(args.work_dir, cc0_train, sprites_p, rng, count=args.hardreal_count)
        return
    if args.append_clean_specks_shard:
        append_clean_specks_shard(args.work_dir, cc0_train, sprites_p, rng, count=args.clean_specks_count)
        return

    visa_tests = sorted(args.visa_dir.rglob("*.test-*.parquet"))
    if not visa_tests:
        raise RuntimeError(f"No VisA test parquet files found under {args.visa_dir}")

    if not sprites_p.exists():
        extract_real_sprites(visa_tests, args.mvtec_dir, sprites_p)

    build_validation_suites(args.work_dir, visa_tests, args.mvtec_dir, cc0_val, rng)
    build_training_shards(
        args.work_dir,
        visa_tests,
        args.mvtec_dir,
        cc0_train,
        sprites_p,
        total_samples=args.train_samples,
        shard_size=args.shard_size,
        rng=rng,
    )


if __name__ == "__main__":
    main()
