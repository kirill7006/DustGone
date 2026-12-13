#!/usr/bin/env python3
"""
DustGone v0.4.0 Multi-Material + Defocus Macro Corpus Builder, DustSegANE v2 Trainer & Core ML Exporter.

Owns:
  1. --prepare-corpus : Downloads open-licensed (CC0 / Public Domain / CC-BY) macro surface
                        photos from PolyHaven & Wikimedia Commons into testdata/v4_corpus/
                        (strictly <= 3.8 GB), logs all URLs & licenses in SOURCES_AND_LICENSES.json,
                        and builds disjoint v4_train / v4_val / v4_test_multimat 16-bit 512x512 tiles
                        covering 8 material buckets + explicit defocused bucket.
  2. --train / --finetune : Trains fixed-shape [1,6,512,512] -> [1,4,512,512] ANE-friendly U-Net
                        on PyTorch MPS (batch_size=8 for 16 GB RAM safety) using Focal + Tversky
                        loss with boosted small-speck (1.5-4px), defocused-dust, angled-FDM,
                        and hard-negative (fillets/wood/digits/bokeh) weights.
  3. --export-coreml  : Converts best checkpoint to FP16 MLProgram (macOS15, ComputeUnit.ALL),
                        saves DustSegANE.mlpackage + .sha256 in build/models/, compiles
                        DustSegANE.mlmodelc into ~/Library/Application Support/DustGone/Models/,
                        and verifies >= 90% ANE dispatch + ms/tile via Swift MLComputePlan.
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
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import coremltools as ct

torch.set_num_threads(4)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_DIR = REPO_ROOT / "testdata" / "v4_corpus"
DEFAULT_MODELS_DIR = Path(
    os.environ.get("DUSTGONE_MODELS_DIR", os.path.expanduser("~/Library/Application Support/DustGone/Models"))
)
DEFAULT_BUILD_MODELS_DIR = REPO_ROOT / "build" / "models"
MAX_CORPUS_BYTES = int(3.8 * 1024 * 1024 * 1024)  # 3.8 GB hard cap (< 5 GB user limit)

CHANNEL_NAMES = ["brightDust", "darkDust", "hair", "protectFeature"]
MATERIAL_BUCKETS = [
    "fdm_print",
    "glossy_plastic",
    "matte_plastic",
    "metal",
    "dark_glass_lcd",
    "fabric_leather_ceramic",
    "hard_neg_wood",
    "hard_neg_fillets_text_bokeh",
]
ALL_BUCKETS = MATERIAL_BUCKETS + ["defocused"]

# Holdout filenames must NEVER be used for training, fine-tuning, or calibration.
HOLDOUT_STEM_BLOCKLIST = tuple(
    s.strip() for s in os.environ.get("DUSTGONE_HOLDOUT_STEMS", "").split(",") if s.strip()
)

ALLOWED_LICENSES = {
    "cc0",
    "cc0 1.0",
    "public domain",
    "pd",
    "cc by 4.0",
    "cc-by-4.0",
    "cc by 3.0",
    "cc-by-3.0",
    "cc by 2.0",
    "cc by-sa 4.0",
    "cc by-sa 3.0",
}

USER_AGENT = "DustGoneCorpusBuilder/0.4 (https://github.com/kirill7006/DustGone; research)"


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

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


def http_get_json(url: str, timeout: int = 15, retries: int = 3) -> Any:
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt + 1 < retries:
                wait = float(e.headers.get("Retry-After") or (3.0 * (2 ** attempt)))
                time.sleep(min(wait, 12.0))
                continue
            raise


def download_file(url: str, dest: Path, timeout: int = 15, retries: int = 2) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)
            tmp.replace(dest)
            return
        except urllib.error.HTTPError as e:
            tmp.unlink(missing_ok=True)
            if e.code in (429, 503) and attempt + 1 < retries:
                wait = float(e.headers.get("Retry-After") or 4.0)
                time.sleep(min(wait, 10.0))
                continue
            raise


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Exact v0.4.0 6-Channel Feature Computation ([v4-dustseg-spec])
# ---------------------------------------------------------------------------

def srgb_to_cie_lstar01(rgb01: np.ndarray) -> np.ndarray:
    """
    Converts sRGB [0, 1] RGB (H, W, 3) to perceptual CIE L* normalized to [0, 1].
    Matches ColorSpaceManager.linearSRGBToXYZ & xyzToLab (D65).
    """
    rgb = np.clip(rgb01.astype(np.float32), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    y = np.maximum(0.0, 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2])
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    return np.clip((116.0 * fy - 16.0) / 100.0, 0.0, 1.0).astype(np.float32)


def compute_6ch_features(rgb01: np.ndarray) -> np.ndarray:
    """
    Computes the exact [6, H, W] float32 input tensor from sRGB [0, 1] RGB (H, W, 3):
      ch0..2: sRGB R, G, B in [0, 1]
      lstar : perceptual CIE L* / 100.0 in [0, 1]
      ch3   : clamp((lstar - median2d_15(lstar)) * 4.0 + 0.5, 0.0, 1.0)
      ch4   : 0..180 deg structure-tensor tangent 1D 19-tap bilinear median residual:
              clamp((lstar - tangentMedian19(lstar, tx, ty)) * 4.0 + 0.5, 0.0, 1.0)
      ch5   : clamp(hypot(gx, gy), 0.0, 1.0), normalized Sobel(lstar) * 0.25
    """
    rgb = np.clip(rgb01.astype(np.float32), 0.0, 1.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lstar = srgb_to_cie_lstar01(rgb)
    h, w = lstar.shape

    # ch3: 2D 15x15 local median residual on CIE L*
    lstar_u8 = np.clip(np.rint(lstar * 255.0), 0, 255).astype(np.uint8)
    med15 = cv2.medianBlur(lstar_u8, 15).astype(np.float32) / 255.0
    ch3 = np.clip((lstar - med15) * 4.0 + 0.5, 0.0, 1.0).astype(np.float32)

    # Normalized Sobel derivatives on CIE L* (BORDER_REPLICATE)
    gx = cv2.Sobel(lstar, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE) * 0.25
    gy = cv2.Sobel(lstar, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE) * 0.25

    # Structure tensor smoothed with 9x9 separable Gaussian (sigma=2.0, BORDER_REPLICATE)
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

    # 19-tap bilinear sampling along tangent (tx, ty) for k in -9..9
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ks = np.arange(-9, 10, dtype=np.float32)[:, None, None]
    sx = np.clip(xx[None, :, :] + ks * tx[None, :, :], 0.0, float(w - 1))
    sy = np.clip(yy[None, :, :] + ks * ty[None, :, :], 0.0, float(h - 1))
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = sx - x0
    fy = sy - y0
    vals = (
        (1.0 - fy) * ((1.0 - fx) * lstar[y0, x0] + fx * lstar[y0, x1])
        + fy * ((1.0 - fx) * lstar[y1, x0] + fx * lstar[y1, x1])
    )
    tmed19 = np.partition(vals, 9, axis=0)[9]
    ch4 = np.clip((lstar - tmed19) * 4.0 + 0.5, 0.0, 1.0).astype(np.float32)

    # ch5: Sobel gradient magnitude of CIE L*
    ch5 = np.clip(np.hypot(gx, gy), 0.0, 1.0).astype(np.float32)

    return np.stack([r, g, b, ch3, ch4, ch5], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Web Corpus Downloader (PolyHaven CC0 + Wikimedia Commons CC0/PD/CC-BY)
# ---------------------------------------------------------------------------

def fetch_polyhaven_candidates(limit_per_cat: dict[str, int]) -> list[dict[str, Any]]:
    print("Querying PolyHaven CC0 texture catalog...")
    catalog = http_get_json("https://api.polyhaven.com/assets?t=textures", timeout=25)
    candidates: list[dict[str, Any]] = []
    counts = {k: 0 for k in limit_per_cat}

    for asset_id, meta in sorted(catalog.items()):
        cats = [c.lower() for c in meta.get("categories", [])]
        tags = [t.lower() for t in meta.get("tags", [])]
        name = (meta.get("name", "") + " " + asset_id).lower()
        tokens = set(cats + tags + name.replace("_", " ").replace("-", " ").split())
        target_cat = None

        if any(k in tokens for k in ("wood", "plank", "oak", "pine", "walnut", "bark", "plywood")):
            target_cat = "hard_neg_wood"
        elif any(k in tokens for k in ("fabric", "cloth", "leather", "linen", "denim", "cotton", "wool", "ceramic", "porcelain", "terracotta")):
            target_cat = "fabric_leather_ceramic"
        elif any(k in tokens for k in ("glossy", "lacquer", "polished", "car", "resin", "acrylic", "enamel", "varnish")):
            target_cat = "glossy_plastic"
        elif any(k in tokens for k in ("plastic", "rubber", "polymer", "vinyl", "foam")):
            target_cat = "matte_plastic"
        elif any(k in tokens for k in ("metal", "steel", "aluminum", "brass", "copper", "iron", "chrome")):
            target_cat = "metal"

        if target_cat is None or counts[target_cat] >= limit_per_cat[target_cat]:
            continue

        try:
            files_info = http_get_json(f"https://api.polyhaven.com/files/{asset_id}", timeout=15)
            diff = files_info.get("Diffuse") or files_info.get("col") or files_info.get("BaseColor")
            if not diff:
                continue
            res_dict = diff.get("1k") or diff.get("2k")
            if not res_dict:
                continue
            file_entry = res_dict.get("jpg") or res_dict.get("png")
            if not file_entry or "url" not in file_entry:
                continue
            counts[target_cat] += 1
            candidates.append({
                "source": "polyhaven",
                "id": asset_id,
                "category": target_cat,
                "url": file_entry["url"],
                "author": ", ".join(meta.get("authors", {}).keys()) or "PolyHaven",
                "license": "CC0 1.0",
                "page_url": f"https://polyhaven.com/a/{asset_id}",
            })
        except Exception:
            continue

        if all(counts[k] >= limit_per_cat[k] for k in limit_per_cat):
            break

    print("PolyHaven candidates:", counts)
    return candidates


def query_wikimedia_search(query: str, limit: int = 30) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": "6",
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata|sha1",
        "iiurlwidth": "1280",
        "format": "json",
    })
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    data = http_get_json(url, timeout=20)
    pages = data.get("query", {}).get("pages", {})
    out = []
    for _, page in pages.items():
        iis = page.get("imageinfo", [])
        if not iis:
            continue
        ii = iis[0]
        mime = ii.get("mime", "")
        if mime not in ("image/jpeg", "image/png"):
            continue
        w, h = ii.get("width", 0), ii.get("height", 0)
        if min(w, h) < 550:
            continue
        ext = ii.get("extmetadata", {})
        lic = (ext.get("LicenseShortName", {}).get("value") or "").strip()
        lic_norm = lic.lower()
        if not any(allowed in lic_norm for allowed in ALLOWED_LICENSES):
            continue
        dl_url = ii.get("thumburl") if max(w, h) > 1400 and ii.get("thumburl") else ii.get("url")
        if not dl_url:
            continue
        artist = ext.get("Artist", {}).get("value") or "Wikimedia Commons contributor"
        artist_clean = " ".join(artist.replace("<", " <").split())[:120]
        out.append({
            "source": "wikimedia",
            "id": page.get("title", ""),
            "url": dl_url,
            "author": artist_clean,
            "license": lic,
            "page_url": ii.get("descriptionurl", ""),
        })
    return out


def fetch_wikimedia_candidates() -> list[dict[str, Any]]:
    print("Querying Wikimedia Commons API for multi-material macro surfaces & hard negatives...")
    queries = [
        ("fdm_print", "3D printed", 24),
        ("fdm_print", "3D printing PLA", 20),
        ("glossy_plastic", "glossy plastic", 20),
        ("glossy_plastic", "acrylic sheet macro", 18),
        ("matte_plastic", "Sisters.seamless plastic", 20),
        ("metal", "brushed aluminum", 20),
        ("metal", "anodized aluminum", 18),
        ("dark_glass_lcd", "digital thermometer LCD", 20),
        ("dark_glass_lcd", "seven segment display", 20),
        ("dark_glass_lcd", "smartphone screen reflection", 18),
        ("dark_glass_lcd", "camera lens reflection", 18),
        ("fabric_leather_ceramic", "leather texture macro", 18),
        ("hard_neg_fillets_text_bokeh", "barcode label", 20),
        ("hard_neg_fillets_text_bokeh", "printed circuit board", 20),
        ("hard_neg_fillets_text_bokeh", "bokeh", 20),
        ("real_dirty_test", "dust particles", 18),
        ("real_dirty_test", "cat hair macro", 16),
    ]
    seen_urls: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for i, (cat, q, lim) in enumerate(queries):
        if i > 0:
            time.sleep(2.2)
        try:
            items = query_wikimedia_search(q, limit=lim)
            added = 0
            for it in items:
                if it["url"] in seen_urls:
                    continue
                seen_urls.add(it["url"])
                it["category"] = cat
                candidates.append(it)
                added += 1
            print(f"  [{cat}] '{q}' -> {added} open-licensed candidates")
        except Exception as e:
            print(f"  [{cat}] '{q}' failed: {e}")
    return candidates


# ---------------------------------------------------------------------------
# Substrate & Defect Physics (Angled FDM, Fillets/Chamfers, Simultaneous Defocus)
# ---------------------------------------------------------------------------

def _sample_rotated_crop(rgb: np.ndarray, rng: np.random.Generator, allow_any_angle: bool = False) -> tuple[np.ndarray, float]:
    h, w, _ = rgb.shape
    if h < 512 or w < 512:
        scale = max(512.0 / h, 512.0 / w)
        rgb = cv2.resize(rgb, (int(math.ceil(w * scale)), int(math.ceil(h * scale))), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape

    angle_deg = float(rng.uniform(0.0, 180.0)) if allow_any_angle else float(rng.choice([0.0, 90.0, 180.0, 270.0]))
    if allow_any_angle:
        # Rotate a larger patch before cropping 512x512 so borders never expose padding
        pad_sz = min(h, w, 860)
        y0 = int(rng.integers(0, max(1, h - pad_sz + 1)))
        x0 = int(rng.integers(0, max(1, w - pad_sz + 1)))
        patch = rgb[y0:y0 + pad_sz, x0:x0 + pad_sz]
        if pad_sz < 726:
            patch = cv2.resize(patch, (768, 768), interpolation=cv2.INTER_AREA)
        ph, pw, _ = patch.shape
        M = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), angle_deg, 1.0)
        rot = cv2.warpAffine(patch, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        cy, cx = ph // 2, pw // 2
        crop = rot[cy - 256:cy + 256, cx - 256:cx + 256]
    else:
        max_crop = min(h, w, 1024)
        crop_sz = int(rng.integers(512, max_crop + 1)) if max_crop > 512 else 512
        y0 = int(rng.integers(0, h - crop_sz + 1))
        x0 = int(rng.integers(0, w - crop_sz + 1))
        crop = rgb[y0:y0 + crop_sz, x0:x0 + crop_sz]
        if crop_sz != 512:
            crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
        k = int(rng.integers(0, 4))
        if k:
            crop = np.rot90(crop, k)

    if rng.random() < 0.5:
        crop = np.fliplr(crop)
    gain = float(rng.uniform(0.88, 1.12))
    gamma = float(rng.uniform(0.92, 1.08))
    out = np.power(np.clip(crop * gain, 0.0, 1.0), gamma)
    return out.astype(np.float32), angle_deg % 180.0


def _synthesize_fdm_substrate(base_rgb: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """
    Overlays realistic continuous-angle (0..180 deg) FDM extruded layer ridges
    with dark charcoal/black or light cream/gray PLA/PETG palettes.
    """
    h, w, _ = base_rgb.shape
    angle_deg = float(rng.uniform(0.0, 180.0))
    rad = math.radians(angle_deg)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    coord = xx * (-math.sin(rad)) + yy * math.cos(rad)

    period = float(rng.uniform(5.0, 14.5))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    # Subtle layer-width drift along perpendicular coordinate
    warp = 0.35 * np.sin(2.0 * math.pi * coord / (period * 5.0) + phase)
    u = (coord / period + warp) * (2.0 * math.pi)
    # Asymmetric extruded bead profile: rounded crest, sharper valley seam
    ridge = 0.55 * np.cos(u) - 0.18 * np.cos(2.0 * u)

    is_dark = rng.random() < 0.62
    if is_dark:
        base_tint = np.array([
            float(rng.uniform(0.04, 0.16)),
            float(rng.uniform(0.04, 0.17)),
            float(rng.uniform(0.05, 0.19)),
        ], dtype=np.float32)
        amp = float(rng.uniform(0.022, 0.068))
    else:
        base_tint = np.array([
            float(rng.uniform(0.55, 0.85)),
            float(rng.uniform(0.54, 0.84)),
            float(rng.uniform(0.52, 0.82)),
        ], dtype=np.float32)
        amp = float(rng.uniform(0.030, 0.085))

    # Mix subtle real micro-texture from base_rgb with directional FDM palette
    tex = base_rgb - cv2.GaussianBlur(base_rgb, (31, 31), 8.0)
    surf = base_tint[None, None, :] + 0.18 * tex + (amp * ridge)[..., None]
    # Soft illumination gradient across macro print
    grad_x = (xx / w - 0.5) * float(rng.uniform(-0.08, 0.08))
    grad_y = (yy / h - 0.5) * float(rng.uniform(-0.08, 0.08))
    surf = np.clip(surf + grad_x[..., None] + grad_y[..., None], 0.01, 0.99).astype(np.float32)
    return surf, angle_deg


def _synthesize_glossy_specular_sheen(tile: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Adds smooth specular highlight roll-off typical of glossy plastic/lacquer/dark glass."""
    h, w, _ = tile.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = float(rng.uniform(0.1 * w, 0.9 * w))
    cy = float(rng.uniform(0.1 * h, 0.9 * h))
    ang = math.radians(float(rng.uniform(0.0, 180.0)))
    dx, dy = xx - cx, yy - cy
    u = dx * math.cos(ang) + dy * math.sin(ang)
    v = -dx * math.sin(ang) + dy * math.cos(ang)
    sx = float(rng.uniform(90.0, 260.0))
    sy = float(rng.uniform(180.0, 420.0))
    sheen = np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2)) * float(rng.uniform(0.12, 0.35))
    return np.clip(tile + sheen[..., None], 0.0, 1.0).astype(np.float32)


def _synthesize_concave_fillet_chamfer(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Renders realistic curved specular fillet/chamfer bands and returns protect mask."""
    h, w, _ = tile.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = tile.copy()
    prot = np.zeros((h, w), dtype=np.float32)

    n_fillets = int(rng.integers(1, 3))
    for _ in range(n_fillets):
        cx = float(rng.uniform(0.2 * w, 0.8 * w))
        cy = float(rng.uniform(0.2 * h, 0.8 * h))
        ang = math.radians(float(rng.uniform(0.0, 180.0)))
        dx, dy = xx - cx, yy - cy
        d = dx * math.cos(ang) + dy * math.sin(ang)
        curve = float(rng.uniform(-0.0012, 0.0012)) * (dx * (-math.sin(ang)) + dy * math.cos(ang)) ** 2
        dist = d + curve
        width = float(rng.uniform(6.0, 22.0))
        highlight = np.exp(-0.5 * (dist / width) ** 2)
        shadow = np.exp(-0.5 * ((dist - width * 1.4) / (width * 1.1)) ** 2)
        amp = float(rng.uniform(0.18, 0.48))
        out = np.clip(out + amp * highlight[..., None] - 0.55 * amp * shadow[..., None], 0.0, 1.0)
        prot = np.maximum(prot, (highlight > 0.25).astype(np.float32))
    return out.astype(np.float32), prot


def _synthesize_smooth_bokeh_bg(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Creates out-of-focus bokeh circles & soft shadow gradients for hard negative protection."""
    h, w, _ = tile.shape
    out = cv2.GaussianBlur(tile, (0, 0), float(rng.uniform(4.0, 9.0)))
    overlay = np.zeros_like(out)
    n_disks = int(rng.integers(4, 12))
    for _ in range(n_disks):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        rad = int(rng.integers(18, 64))
        col = (float(rng.uniform(0.4, 0.95)), float(rng.uniform(0.4, 0.95)), float(rng.uniform(0.4, 0.95)))
        cv2.circle(overlay, (cx, cy), rad, col, -1)
    overlay = cv2.GaussianBlur(overlay, (0, 0), float(rng.uniform(5.0, 11.0)))
    out = np.clip(0.75 * out + 0.35 * overlay, 0.0, 1.0).astype(np.float32)
    prot = np.full((h, w), 0.85, dtype=np.float32)
    return out, prot


def _render_synthetic_lcd_digits(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = tile.shape
    img_u8 = np.clip(np.rint(tile * 255.0), 0, 255).astype(np.uint8)
    cv_img = img_u8.copy()
    cv_m = np.zeros((h, w), dtype=np.uint8)

    texts = ["22.5C", "64%", "18.9", "MAX", "MIN", "PLA-03", "88.8", "0.2mm", "SN:4092", "REV2.4"]
    n_labels = int(rng.integers(2, 5))
    luma_mean = float(tile.mean())
    for _ in range(n_labels):
        txt = texts[int(rng.integers(0, len(texts)))]
        x = int(rng.integers(20, max(21, w - 170)))
        y = int(rng.integers(32, max(33, h - 28)))
        scale = float(rng.uniform(0.8, 1.9))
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


def _inject_defects_and_optional_defocus(
    clean: np.ndarray,
    avoid_mask: np.ndarray,
    rng: np.random.Generator,
    n_bright: int,
    n_dark: int,
    n_hair: int,
    defocus_sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Injects crisp tiny specks (1.2-4 px), larger lint specks, and curved hairs.
    When defocus_sigma > 0, applies simultaneous optical PSF blur (sigma=1.5..8.5 px)
    to surface + dust/hair + soft shadow gradients so out-of-focus bokeh defects
    match real macro lens optics.
    Returns (dirty_rgb, bright_mask, dark_mask, hair_mask, small_speck_count).
    """
    h, w, _ = clean.shape
    dirty = clean.copy()
    bright_alpha = np.zeros((h, w), dtype=np.float32)
    dark_alpha = np.zeros((h, w), dtype=np.float32)
    hair_alpha = np.zeros((h, w), dtype=np.float32)
    small_speck_count = 0

    for is_bright, count in ((True, n_bright), (False, n_dark)):
        for _ in range(count):
            cx = int(rng.integers(12, w - 12))
            cy = int(rng.integers(12, h - 12))
            if avoid_mask[cy, cx]:
                continue

            # Emphasize tiny crisp dust (1.2-4 px) plus larger lint when defocused
            if defocus_sigma > 0.0:
                rx = float(rng.uniform(1.6, 5.2))
                ry = float(rng.uniform(1.4, 4.6))
                strength = float(rng.uniform(0.55, 0.96))
            elif rng.random() < 0.65:
                rx = float(rng.uniform(0.85, 2.2))  # 1.2-4 px diameter
                ry = float(rng.uniform(0.75, 2.0))
                strength = float(rng.uniform(0.38, 0.94))
                small_speck_count += 1
            else:
                rx = float(rng.uniform(2.2, 4.4))
                ry = float(rng.uniform(1.8, 3.8))
                strength = float(rng.uniform(0.28, 0.88))

            ang = math.radians(float(rng.uniform(0.0, 180.0)))
            pad = 16
            x0, y0 = max(0, cx - pad), max(0, cy - pad)
            x1, y1 = min(w, cx + pad), min(h, cy + pad)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx, dy = xx - cx, yy - cy
            ca, sa = math.cos(ang), math.sin(ang)
            u = dx * ca + dy * sa
            v = -dx * sa + dy * ca
            alpha = np.exp(-1.45 * ((u / rx) ** 2 + (v / ry) ** 2))
            if defocus_sigma == 0.0 and rng.random() < 0.25:
                alpha = cv2.GaussianBlur(alpha, (0, 0), float(rng.uniform(0.4, 0.95)))
            alpha = np.clip(alpha * strength, 0.0, 1.0)

            local_luma = float(np.mean(dirty[max(0, cy - 2):min(h, cy + 3), max(0, cx - 2):min(w, cx + 3)]))
            if is_bright:
                # Soft contact shadow beneath bright speck before defocus
                if rng.random() < 0.40:
                    sh_alpha = np.exp(-1.1 * (((dx - 1.5) / (rx * 1.4)) ** 2 + ((dy - 1.5) / (ry * 1.4)) ** 2)) * 0.14
                    dirty[y0:y1, x0:x1] *= (1.0 - sh_alpha[..., None])
                target_val = min(1.0, max(local_luma + float(rng.uniform(0.14, 0.55)), float(rng.uniform(0.62, 0.98))))
                tint = np.array([1.0, 0.99, 0.96], dtype=np.float32) * target_val
                dirty[y0:y1, x0:x1] = dirty[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + tint[None, None, :] * alpha[..., None]
                bright_alpha[y0:y1, x0:x1] = np.maximum(bright_alpha[y0:y1, x0:x1], alpha)
            else:
                target_val = max(0.01, min(local_luma - float(rng.uniform(0.10, 0.38)), float(rng.uniform(0.02, 0.24))))
                tint = np.array([1.0, 0.98, 0.95], dtype=np.float32) * target_val
                dirty[y0:y1, x0:x1] = dirty[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + tint[None, None, :] * alpha[..., None]
                dark_alpha[y0:y1, x0:x1] = np.maximum(dark_alpha[y0:y1, x0:x1], alpha)

    for _ in range(n_hair):
        p0 = np.array([rng.uniform(24, w - 24), rng.uniform(24, h - 24)], dtype=np.float32)
        if avoid_mask[int(p0[1]), int(p0[0])]:
            continue
        length = float(rng.uniform(28.0, 170.0))
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        p2 = np.clip(p0 + np.array([math.cos(theta), math.sin(theta)], dtype=np.float32) * length, 8, w - 9)
        perp = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float32)
        p1 = np.clip(0.5 * (p0 + p2) + perp * float(rng.uniform(-0.35, 0.35) * length), 8, w - 9)

        ts = np.linspace(0.0, 1.0, 96, dtype=np.float32)[:, None]
        pts = ((1 - ts) ** 2) * p0 + 2 * (1 - ts) * ts * p1 + (ts ** 2) * p2
        pts_int = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)

        hmask = np.zeros((h, w), dtype=np.float32)
        thick = int(rng.choice([2, 3] if defocus_sigma > 0.0 else [1, 1, 2]))
        cv2.polylines(hmask, [pts_int], isClosed=False, color=1.0, thickness=thick, lineType=cv2.LINE_AA)
        if defocus_sigma == 0.0 and rng.random() < 0.35:
            hmask = cv2.GaussianBlur(hmask, (0, 0), float(rng.uniform(0.4, 0.85)))
        alpha = np.clip(hmask * float(rng.uniform(0.32, 0.86) if defocus_sigma > 0.0 else rng.uniform(0.20, 0.78)), 0.0, 1.0)
        local_luma = float(np.mean(dirty[int(p0[1]), int(p0[0])]))
        if local_luma < 0.45 or rng.random() < 0.55:
            hair_col = np.array([0.90, 0.89, 0.87], dtype=np.float32) * float(rng.uniform(0.70, 1.05))
        else:
            hair_col = np.array([0.11, 0.10, 0.09], dtype=np.float32) * float(rng.uniform(0.3, 1.15))
        dirty = dirty * (1.0 - alpha[..., None]) + np.clip(hair_col, 0.0, 1.0)[None, None, :] * alpha[..., None]
        hair_alpha = np.maximum(hair_alpha, alpha)

    if defocus_sigma > 0.0:
        # Apply simultaneous optical PSF blur to composite surface+defects+shadows and defect alpha
        dirty = cv2.GaussianBlur(dirty, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        bright_alpha = cv2.GaussianBlur(bright_alpha, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        dark_alpha = cv2.GaussianBlur(dark_alpha, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        hair_alpha = cv2.GaussianBlur(hair_alpha, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        thr_speck = max(0.035, 0.14 / (1.0 + 0.35 * defocus_sigma))
        thr_hair = max(0.028, 0.09 / (1.0 + 0.30 * defocus_sigma))
    else:
        thr_speck = 0.14
        thr_hair = 0.08

    bright_m = (bright_alpha > thr_speck).astype(np.float32)
    dark_m = (dark_alpha > thr_speck).astype(np.float32)
    hair_m = (hair_alpha > thr_hair).astype(np.float32)
    return np.clip(dirty, 0.0, 1.0), bright_m, dark_m, hair_m, small_speck_count


def _synthesize_v4_tile(
    clean_raw: np.ndarray,
    bucket: str,
    src_category: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Synthesizes a 512x512 16-bit v4 tile with ground-truth [brightDust, darkDust, hair, protectFeature].
    """
    allow_rot = src_category in ("fdm_print", "metal", "glossy_plastic")
    tile, rot_angle = _sample_rotated_crop(clean_raw, rng, allow_any_angle=allow_rot)
    h, w, _ = tile.shape

    is_defocused = (bucket == "defocused")
    defocus_sigma = float(rng.uniform(1.5, 8.5)) if is_defocused else 0.0

    # Effective material behavior (defocused bucket draws across non-wood materials)
    eff_mat = src_category if bucket == "defocused" else bucket
    fdm_angle = rot_angle
    sub_cat = eff_mat

    protect_m = np.zeros((h, w), dtype=np.float32)
    has_synth_digits = False

    if eff_mat == "fdm_print":
        if rng.random() < 0.55 or src_category != "fdm_print":
            tile, fdm_angle = _synthesize_fdm_substrate(tile, rng)
            sub_cat = "fdm_dark_angled" if tile.mean() < 0.30 else "fdm_light_angled"
    elif eff_mat == "glossy_plastic":
        tile = _synthesize_glossy_specular_sheen(tile, rng)
    elif eff_mat == "dark_glass_lcd":
        if rng.random() < 0.5:
            tile = np.clip(tile * float(rng.uniform(0.25, 0.65)), 0.01, 0.95)
        tile = _synthesize_glossy_specular_sheen(tile, rng)

    luma = 0.2126 * tile[..., 0] + 0.7152 * tile[..., 1] + 0.0722 * tile[..., 2]
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad = np.sqrt(gx * gx + gy * gy)

    is_hard_neg = eff_mat.startswith("hard_neg_")
    if eff_mat == "hard_neg_wood":
        protect_m[:] = 1.0
    elif eff_mat == "hard_neg_fillets_text_bokeh":
        mode_roll = float(rng.random())
        if mode_roll < 0.38:
            sub_cat = "hard_neg_fillet_chamfer"
            tile, fillet_p = _synthesize_concave_fillet_chamfer(tile, rng)
            protect_m = np.maximum(protect_m, np.maximum(fillet_p, (grad > 0.14).astype(np.float32)))
        elif mode_roll < 0.72:
            sub_cat = "hard_neg_typography"
            if rng.random() < 0.65:
                tile, dmask = _render_synthetic_lcd_digits(tile, rng)
                protect_m = np.maximum(protect_m, dmask.astype(np.float32))
                has_synth_digits = True
            high = (grad > 0.08).astype(np.uint8)
            protect_m = np.maximum(protect_m, np.maximum(cv2.dilate(high, np.ones((9, 9), np.uint8)).astype(np.float32), 0.5))
        else:
            sub_cat = "hard_neg_bokeh"
            tile, bokeh_p = _synthesize_smooth_bokeh_bg(tile, rng)
            protect_m = np.maximum(protect_m, bokeh_p)
    elif eff_mat in ("dark_glass_lcd", "glossy_plastic", "matte_plastic", "metal"):
        if rng.random() < 0.35 and not is_defocused:
            tile, dmask = _render_synthetic_lcd_digits(tile, rng)
            protect_m = np.maximum(protect_m, dmask.astype(np.float32))
            has_synth_digits = True
        protect_m = np.maximum(protect_m, (grad > 0.28).astype(np.float32))
    elif eff_mat == "fabric_leather_ceramic":
        protect_m = np.maximum(protect_m, np.where(grad > 0.06, 0.85, 0.25).astype(np.float32))
    elif eff_mat == "fdm_print":
        protect_m = np.maximum(protect_m, (grad > 0.34).astype(np.float32))

    # Defect counts: 0 dust on pure wood/fillet/bokeh hard negatives so FP stays ~0
    if is_hard_neg and (sub_cat != "hard_neg_typography" or rng.random() < 0.60):
        n_bright = n_dark = n_hair = 0
    elif is_hard_neg:
        n_bright = int(rng.integers(2, 5))
        n_dark = int(rng.integers(1, 4))
        n_hair = int(rng.integers(1, 3))
    elif is_defocused:
        n_bright = int(rng.integers(5, 14))
        n_dark = int(rng.integers(4, 12))
        n_hair = int(rng.integers(2, 5))
    else:
        n_bright = int(rng.integers(6, 18))
        n_dark = int(rng.integers(5, 15))
        n_hair = int(rng.integers(2, 6))

    avoid_mask = protect_m > 0.65
    dirty, bright_m, dark_m, hair_m, small_specks = _inject_defects_and_optional_defocus(
        tile, avoid_mask, rng, n_bright, n_dark, n_hair, defocus_sigma=defocus_sigma
    )

    if avoid_mask.any():
        bright_m = np.where(avoid_mask, 0.0, bright_m)
        dark_m = np.where(avoid_mask, 0.0, dark_m)
        hair_m = np.where(avoid_mask, 0.0, hair_m)

    mask4 = np.stack([bright_m, dark_m, hair_m, protect_m], axis=-1).astype(np.float32)
    meta = {
        "bucket": bucket,
        "sub_category": sub_cat,
        "is_defocused": is_defocused,
        "blur_sigma": round(defocus_sigma, 2),
        "fdm_angle_deg": round(fdm_angle, 1) if eff_mat == "fdm_print" else None,
        "n_bright": n_bright,
        "n_dark": n_dark,
        "n_hair": n_hair,
        "small_speck_count": small_specks,
        "has_synth_digits": has_synth_digits,
        "is_hard_neg": is_hard_neg,
    }
    return np.clip(dirty, 0.0, 1.0), mask4, meta


def prepare_corpus(corpus_dir: Path, max_sources: int = 180, seed: int = 42) -> None:
    rng = random.Random(seed)
    raw_dir = corpus_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("v4_train", "v4_val", "v4_test_multimat"):
        sp = corpus_dir / split_name
        if sp.exists():
            shutil.rmtree(sp)
        sp.mkdir(parents=True, exist_ok=True)

    raw_manifest_path = raw_dir / "raw_manifest.json"
    existing_by_cat: dict[str, list[dict[str, Any]]] = {}
    if raw_manifest_path.exists():
        for e in json.loads(raw_manifest_path.read_text()):
            if (corpus_dir / e["file"]).exists():
                existing_by_cat.setdefault(e["category"], []).append(e)

    poly_limits = {
        "hard_neg_wood": 14,
        "fabric_leather_ceramic": 14,
        "glossy_plastic": 10,
        "matte_plastic": 12,
        "metal": 14,
    }
    candidates = fetch_polyhaven_candidates(poly_limits) + fetch_wikimedia_candidates()

    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_cat.setdefault(c["category"], []).append(c)

    cat_caps = {
        "fdm_print": 14,
        "glossy_plastic": 12,
        "matte_plastic": 12,
        "metal": 14,
        "dark_glass_lcd": 14,
        "fabric_leather_ceramic": 14,
        "hard_neg_wood": 14,
        "hard_neg_fillets_text_bokeh": 16,
        "real_dirty_test": 8,
    }
    selected: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []
    existing_urls: set[str] = set()
    for cat, cap in cat_caps.items():
        have = existing_by_cat.get(cat, [])
        manifest_entries.extend(have[:cap])
        for e in have[:cap]:
            existing_urls.add(e["url"])
        need = max(0, cap - len(have))
        if need > 0:
            items = [it for it in by_cat.get(cat, []) if it["url"] not in existing_urls]
            rng.shuffle(items)
            selected.extend(items[:need])

    selected = selected[:max_sources]
    print(f"Reusing {len(manifest_entries)} cached photos; downloading {len(selected)} new open-licensed raw photos...", flush=True)

    existing_by_h8: dict[str, Path] = {}
    for p in raw_dir.rglob("*"):
        if p.is_file() and "_" in p.stem and p.suffix.lower() in (".jpg", ".png"):
            existing_by_h8[p.stem.split("_")[-1]] = p

    def _dl_one(idx: int, item: dict[str, Any]) -> dict[str, Any] | None:
        ext = ".png" if item["url"].lower().endswith(".png") else ".jpg"
        cat_dir = raw_dir / item["category"]
        cat_dir.mkdir(parents=True, exist_ok=True)
        h8 = hashlib.sha256(item["url"].encode()).hexdigest()[:8]
        fpath = existing_by_h8.get(h8) or (cat_dir / f"{item['category']}_{idx:03d}_{item['source']}_{h8}{ext}")
        try:
            if not fpath.exists():
                if item["source"] == "wikimedia":
                    time.sleep(0.4)
                download_file(item["url"], fpath, timeout=15)
            arr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
            if arr is None or min(arr.shape[0], arr.shape[1]) < 512:
                fpath.unlink(missing_ok=True)
                return None
            h, w = arr.shape[:2]
            if max(h, w) > 1536:
                scale = 1536.0 / max(h, w)
                nw, nh = int(round(w * scale)), int(round(h * scale))
                arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(fpath), arr, [cv2.IMWRITE_JPEG_QUALITY, 93])
                h, w = nh, nw
            return {
                "file": str(fpath.relative_to(corpus_dir)),
                "category": item["category"],
                "source": item["source"],
                "id": item["id"],
                "url": item["url"],
                "page_url": item["page_url"],
                "author": item["author"],
                "license": item["license"],
                "width": int(w),
                "height": int(h),
                "bytes": int(fpath.stat().st_size),
                "sha256": sha256_file(fpath),
            }
        except Exception as e:
            print(f"    skip {item['category']} ({item['source']}): {e}", flush=True)
            fpath.unlink(missing_ok=True)
            return None

    poly_items = [(i, it) for i, it in enumerate(selected) if it["source"] == "polyhaven"]
    wiki_items = [(i, it) for i, it in enumerate(selected) if it["source"] != "polyhaven"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_dl_one, i, it) for i, it in poly_items]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                manifest_entries.append(res)
    print(f"  PolyHaven done; total verified={len(manifest_entries)}. Fetching {len(wiki_items)} Wikimedia images...", flush=True)

    for k, (i, it) in enumerate(wiki_items):
        res = _dl_one(i, it)
        if res is not None:
            manifest_entries.append(res)
        if (k + 1) % 10 == 0:
            print(f"  Wikimedia progress: {k+1}/{len(wiki_items)} (verified={len(manifest_entries)})", flush=True)

    manifest_entries.sort(key=lambda x: x["file"])
    raw_manifest_path.write_text(json.dumps(manifest_entries, indent=2))
    cat_summary: dict[str, int] = {}
    for e in manifest_entries:
        cat_summary[e["category"]] = cat_summary.get(e["category"], 0) + 1
    print(f"Verified {len(manifest_entries)} total raw photos by category: {cat_summary}")

    # Assign disjoint source photos across v4_train / v4_val / v4_test_multimat
    clean_cats: dict[str, list[dict[str, Any]]] = {}
    for e in manifest_entries:
        if e["category"] == "real_dirty_test":
            e["split"] = "v4_test_multimat"
        else:
            clean_cats.setdefault(e["category"], []).append(e)

    for cat, items in clean_cats.items():
        rng.shuffle(items)
        n = len(items)
        n_val = max(1, int(round(n * 0.15))) if n >= 5 else 1
        n_test = max(1, int(round(n * 0.15))) if n >= 6 else 1
        for i, it in enumerate(items):
            if i < n_test:
                it["split"] = "v4_test_multimat"
            elif i < n_test + n_val:
                it["split"] = "v4_val"
            else:
                it["split"] = "v4_train"

    # Build 512x512 16-bit tiles (9 buckets x per-bucket target)
    split_targets = {"v4_train": 810, "v4_val": 162, "v4_test_multimat": 162}
    split_records: dict[str, list[dict[str, Any]]] = {k: [] for k in split_targets}

    def _build_one_tile(split_name: str, tile_idx: int, bucket: str, src_entry: dict[str, Any]) -> dict[str, Any] | None:
        t_rng = np.random.default_rng(seed * 10000 + tile_idx + (abs(hash(split_name)) % 1000))
        src_path = corpus_dir / src_entry["file"]
        bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tile_dirty, mask4, meta = _synthesize_v4_tile(rgb, bucket, src_entry["category"], t_rng)

        stem = f"{split_name}_{tile_idx:04d}_{bucket}"
        img_path = corpus_dir / split_name / f"{stem}_img.png"
        aux_path = corpus_dir / split_name / f"{stem}_aux.png"
        mask_path = corpus_dir / split_name / f"{stem}_mask.png"

        u16 = np.clip(np.rint(tile_dirty * 65535.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(img_path), cv2.cvtColor(u16, cv2.COLOR_RGB2BGR))

        feat6 = compute_6ch_features(tile_dirty)
        aux_u16 = np.clip(np.rint(np.transpose(feat6[3:6], (1, 2, 0)) * 65535.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(aux_path), cv2.cvtColor(aux_u16, cv2.COLOR_RGB2BGR))

        u8_mask = np.clip(np.rint(mask4 * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8_mask, mode="RGBA").save(mask_path)

        return {
            "stem": stem,
            "image": img_path.name,
            "aux": aux_path.name,
            "mask": mask_path.name,
            "category": bucket,
            "source_file": src_entry["file"],
            **meta,
        }

    defocus_pool_cats = ("fdm_print", "glossy_plastic", "matte_plastic", "metal", "dark_glass_lcd", "fabric_leather_ceramic")

    for split_name, target_tiles in split_targets.items():
        entries = [e for e in manifest_entries if e["split"] == split_name and e["category"] != "real_dirty_test"]
        if not entries:
            continue
        by_s_cat: dict[str, list[dict[str, Any]]] = {}
        for e in entries:
            by_s_cat.setdefault(e["category"], []).append(e)

        jobs = []
        for tile_idx in range(target_tiles):
            bucket = ALL_BUCKETS[tile_idx % len(ALL_BUCKETS)]
            if bucket == "defocused":
                avail = [c for c in defocus_pool_cats if c in by_s_cat] or list(by_s_cat.keys())
                src_cat = rng.choice(avail)
            elif bucket in by_s_cat:
                src_cat = bucket
            else:
                # Fallback substrate (e.g. if Wikimedia glossy/fdm had few matches, synthesize over polymer/metal)
                avail = [c for c in ("matte_plastic", "metal", "glossy_plastic") if c in by_s_cat] or list(by_s_cat.keys())
                src_cat = rng.choice(avail)
            src_entry = rng.choice(by_s_cat[src_cat])
            jobs.append((split_name, tile_idx, bucket, src_entry))

        with ThreadPoolExecutor(max_workers=4) as pool:
            for rec in pool.map(lambda j: _build_one_tile(*j), jobs):
                if rec is not None:
                    split_records[split_name].append(rec)

        if split_name == "v4_test_multimat":
            real_dirty_dir = corpus_dir / "v4_test_multimat" / "real_dirty"
            real_dirty_dir.mkdir(parents=True, exist_ok=True)
            for idx, e in enumerate([x for x in manifest_entries if x["category"] == "real_dirty_test"]):
                shutil.copy2(corpus_dir / e["file"], real_dirty_dir / f"real_dirty_{idx:02d}{Path(e['file']).suffix}")

        with open(corpus_dir / split_name / "index.json", "w") as f:
            json.dump(split_records[split_name], f, indent=2)

    total_bytes = dir_size_bytes(corpus_dir)
    if total_bytes > MAX_CORPUS_BYTES:
        print(f"WARNING: corpus size {total_bytes / (1024**3):.2f} GB > 3.80 GB; pruning excess...")
        for split_name in ("v4_train",):
            sp = corpus_dir / split_name
            recs = split_records[split_name]
            while total_bytes > MAX_CORPUS_BYTES and len(recs) > 450:
                popped = recs.pop()
                for k in ("image", "aux", "mask"):
                    fp = sp / popped[k]
                    if fp.exists():
                        total_bytes -= fp.stat().st_size
                        fp.unlink()
            with open(sp / "index.json", "w") as f:
                json.dump(recs, f, indent=2)

    sources_doc = {
        "corpus_version": "0.4.0",
        "total_bytes": dir_size_bytes(corpus_dir),
        "total_gb": round(dir_size_bytes(corpus_dir) / (1024**3), 4),
        "buckets": ALL_BUCKETS,
        "split_counts": {k: len(v) for k, v in split_records.items()},
        "sources": manifest_entries,
    }
    with open(corpus_dir / "SOURCES_AND_LICENSES.json", "w") as f:
        json.dump(sources_doc, f, indent=2)

    print(
        f"v4 Corpus ready at {corpus_dir} | size={sources_doc['total_gb']:.3f} GB "
        f"(cap 3.800 GB) | tiles={sources_doc['split_counts']}"
    )


# ---------------------------------------------------------------------------
# Optional Real-Dev Hard-Negative & Small-Speck Fine-Tune Tiles (Read-Only Inputs)
# ---------------------------------------------------------------------------

def _load_image_01(path: Path) -> np.ndarray:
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
                return arr.astype(np.float32) / 65535.0
            return arr.astype(np.float32) / 255.0
        except Exception:
            pass
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise RuntimeError(f"Failed to read {path}")
    rgb = cv2.cvtColor(bgr[..., :3], cv2.COLOR_BGR2RGB)
    if rgb.dtype == np.uint16:
        return rgb.astype(np.float32) / 65535.0
    return rgb.astype(np.float32) / 255.0


def _detect_real_dev_protect_masks(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

    wood = (r > g + 0.03) & (g > b + 0.03) & (r / np.maximum(b, 0.02) > 1.70) & (luma > 0.12) & (luma < 0.80)
    wood = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)) > 0

    dark_stroke = (luma < 0.24) & (~wood)
    near_lcd_bg = cv2.dilate(((luma > 0.26) & (luma < 0.62) & (~wood) & (np.abs(r - b) < 0.14)).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    lcd_digits = cv2.dilate((dark_stroke & near_lcd_bg).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    blur5 = cv2.boxFilter(luma, -1, (7, 7), borderType=cv2.BORDER_REPLICATE)
    gx = cv2.Sobel(blur5, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(blur5, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    struct_grad = np.sqrt(gx * gx + gy * gy)
    bevels = cv2.dilate((struct_grad > 0.055).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return wood, lcd_digits, bevels


def _clean_isolated_outliers(rgb01: np.ndarray, protect: np.ndarray) -> np.ndarray:
    luma = 0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]
    med9 = cv2.medianBlur((np.clip(luma, 0.0, 1.0) * 255.0).astype(np.uint8), 9).astype(np.float32) / 255.0
    outlier = (np.abs(luma - med9) > 0.055) & (~protect)
    if not outlier.any():
        return rgb01
    out = rgb01.copy()
    for c in range(3):
        ch_med = cv2.medianBlur((np.clip(rgb01[..., c], 0.0, 1.0) * 255.0).astype(np.uint8), 9).astype(np.float32) / 255.0
        out[..., c] = np.where(outlier, ch_med, rgb01[..., c])
    return out


def prepare_real_dev_finetune_tiles(
    corpus_dir: Path,
    real_dev_dir: Path,
    real_dev_files: list[str],
    num_tiles: int = 120,
    seed: int = 103,
) -> Path:
    """Builds gitignored 512x512 hard-negative & calibrated small-speck tiles from ONLY non-holdout real_fdm_dev images."""
    out_dir = corpus_dir / "real_dev_finetune"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    if real_dev_files:
        src_paths = sorted([real_dev_dir / fn for fn in real_dev_files if (real_dev_dir / fn).is_file()])
    else:
        src_paths = sorted([p for p in real_dev_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])

    # Enforce holdout blocklist
    filtered: list[Path] = []
    for p in src_paths:
        if any(b in p.stem for b in HOLDOUT_STEM_BLOCKLIST):
            raise RuntimeError(f"Holdout file {p.name} MUST NOT be used for training/fine-tuning!")
        filtered.append(p)
    if not filtered:
        raise RuntimeError(f"No matching non-holdout real_dev files found in {real_dev_dir}")

    print(f"Loading {len(filtered)} read-only real_fdm_dev images for fine-tune tile synthesis...", flush=True)
    loaded_imgs = [(p.stem, _load_image_01(p)) for p in filtered]

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    for idx in range(num_tiles):
        stem_src, img = loaded_imgs[idx % len(loaded_imgs)]
        h, w, _ = img.shape
        is_pure_hard_neg = (idx % 2) == 0  # 50% pure hard-negatives (wood, LCD digits, chamfers/mold-seams)

        best_crop = None
        for _ in range(8):
            y0 = int(rng.integers(0, h - 512 + 1))
            x0 = int(rng.integers(0, w - 512 + 1))
            cand = img[y0:y0 + 512, x0:x0 + 512]
            wood, lcd, bevel = _detect_real_dev_protect_masks(cand)
            if is_pure_hard_neg:
                if wood.mean() > 0.15 or lcd.mean() > 0.02 or bevel.mean() > 0.06:
                    best_crop = (cand, wood, lcd, bevel)
                    break
            else:
                if wood.mean() < 0.45:
                    best_crop = (cand, wood, lcd, bevel)
                    break
            best_crop = (cand, wood, lcd, bevel)

        tile, wood, lcd, bevel = best_crop  # type: ignore[misc]
        # Random angle / flip augmentation so FDM ridge orientations vary naturally
        k_rot = int(rng.integers(0, 4))
        if k_rot:
            tile = np.rot90(tile, k_rot).copy()
            wood = np.rot90(wood, k_rot).copy()
            lcd = np.rot90(lcd, k_rot).copy()
            bevel = np.rot90(bevel, k_rot).copy()
        if rng.random() < 0.5:
            tile = np.fliplr(tile).copy()
            wood = np.fliplr(wood).copy()
            lcd = np.fliplr(lcd).copy()
            bevel = np.fliplr(bevel).copy()

        protect = wood | lcd | bevel
        clean_tile = _clean_isolated_outliers(tile, protect)

        if is_pure_hard_neg:
            dirty = clean_tile
            bright_m = np.zeros((512, 512), dtype=np.float32)
            dark_m = np.zeros((512, 512), dtype=np.float32)
            hair_m = np.zeros((512, 512), dtype=np.float32)
            small_specks = 0
        else:
            def_sig = float(rng.uniform(1.6, 5.5)) if (idx % 4 == 0) else 0.0
            dirty, bright_m, dark_m, hair_m, small_specks = _inject_defects_and_optional_defocus(
                clean_tile,
                protect,
                rng,
                n_bright=int(rng.integers(8, 22)),
                n_dark=int(rng.integers(6, 16)),
                n_hair=int(rng.integers(2, 6)),
                defocus_sigma=def_sig,
            )
            if protect.any():
                bright_m = np.where(protect, 0.0, bright_m)
                dark_m = np.where(protect, 0.0, dark_m)
                hair_m = np.where(protect, 0.0, hair_m)

        mask4 = np.stack([bright_m, dark_m, hair_m, protect.astype(np.float32)], axis=-1).astype(np.float32)
        stem = f"realdev_{idx:04d}_{stem_src}"
        img_path = out_dir / f"{stem}_img.png"
        aux_path = out_dir / f"{stem}_aux.png"
        mask_path = out_dir / f"{stem}_mask.png"

        u16 = np.clip(np.rint(np.clip(dirty, 0.0, 1.0) * 65535.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(img_path), cv2.cvtColor(u16, cv2.COLOR_RGB2BGR))

        feat6 = compute_6ch_features(dirty)
        aux_u16 = np.clip(np.rint(np.transpose(feat6[3:6], (1, 2, 0)) * 65535.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(aux_path), cv2.cvtColor(aux_u16, cv2.COLOR_RGB2BGR))

        u8_mask = np.clip(np.rint(mask4 * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8_mask, mode="RGBA").save(mask_path)

        records.append({
            "stem": stem,
            "image": img_path.name,
            "aux": aux_path.name,
            "mask": mask_path.name,
            "category": "fdm_print" if not is_pure_hard_neg else "hard_neg_fillets_text_bokeh",
            "is_hard_neg": is_pure_hard_neg,
            "small_speck_count": small_specks,
        })

    (out_dir / "index.json").write_text(json.dumps(records, indent=2))
    total_gb = dir_size_bytes(corpus_dir) / (1024 ** 3)
    print(f"Prepared {len(records)} real_fdm_dev tiles in {out_dir} | total v4_corpus={total_gb:.3f} GB (cap 3.800 GB)", flush=True)
    if dir_size_bytes(corpus_dir) > MAX_CORPUS_BYTES:
        raise RuntimeError(f"v4_corpus exceeded 3.8 GB cap: {total_gb:.3f} GB")
    return out_dir


# ---------------------------------------------------------------------------
# Dataset & Model Architecture (Strictly ANE-Friendly Fixed-Shape U-Net)
# ---------------------------------------------------------------------------

class V4MacroTileDataset(Dataset):
    def __init__(self, split_dir: Path, augment: bool = False, crop_size: int | None = None):
        self.split_dir = split_dir
        self.augment = augment
        self.crop_size = crop_size
        with open(split_dir / "index.json") as f:
            self.records = json.load(f)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        rec = self.records[idx]
        bgr16 = cv2.imread(str(self.split_dir / rec["image"]), cv2.IMREAD_UNCHANGED)
        rgb01 = cv2.cvtColor(bgr16, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535.0
        mask_u8 = np.asarray(Image.open(self.split_dir / rec["mask"]).convert("RGBA"), dtype=np.uint8)
        mask = mask_u8.astype(np.float32) / 255.0

        aux_name = rec.get("aux")
        aux01 = None
        if aux_name and (self.split_dir / aux_name).exists():
            aux16 = cv2.imread(str(self.split_dir / aux_name), cv2.IMREAD_UNCHANGED)
            aux01 = cv2.cvtColor(aux16, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535.0

        if self.crop_size is not None and self.crop_size < rgb01.shape[0]:
            cs = self.crop_size
            h, w, _ = rgb01.shape
            defect_any = mask[..., :3].max(axis=-1) > 0.5
            if defect_any.any() and np.random.random() < 0.72:
                ys, xs = np.where(defect_any)
                pick = int(np.random.randint(0, len(ys)))
                cy, cx = int(ys[pick]), int(xs[pick])
                y0 = int(np.clip(cy - np.random.randint(16, cs - 16), 0, h - cs))
                x0 = int(np.clip(cx - np.random.randint(16, cs - 16), 0, w - cs))
            else:
                y0 = int(np.random.randint(0, h - cs + 1))
                x0 = int(np.random.randint(0, w - cs + 1))
            rgb01 = rgb01[y0:y0 + cs, x0:x0 + cs].copy()
            mask = mask[y0:y0 + cs, x0:x0 + cs].copy()
            if aux01 is not None:
                aux01 = aux01[y0:y0 + cs, x0:x0 + cs].copy()

        if self.augment:
            if np.random.random() < 0.5:
                rgb01 = np.fliplr(rgb01).copy()
                mask = np.fliplr(mask).copy()
                if aux01 is not None:
                    aux01 = np.fliplr(aux01).copy()
            if np.random.random() < 0.5:
                rgb01 = np.flipud(rgb01).copy()
                mask = np.flipud(mask).copy()
                if aux01 is not None:
                    aux01 = np.flipud(aux01).copy()

        if aux01 is not None:
            feat6 = np.concatenate([np.transpose(rgb01, (2, 0, 1)), np.transpose(aux01, (2, 0, 1))], axis=0).astype(np.float32)
        else:
            feat6 = compute_6ch_features(rgb01)
        target4 = np.transpose(mask, (2, 0, 1)).astype(np.float32)

        cat = rec.get("category", "")
        if rec.get("is_hard_neg") or cat.startswith("hard_neg_"):
            sample_w = 3.5
        elif cat in ("fdm_print", "defocused", "dark_glass_lcd", "metal"):
            sample_w = 2.4
        else:
            sample_w = 1.2
        return torch.from_numpy(feat6), torch.from_numpy(target4), sample_w


class ResBlock(nn.Module):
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


class DustSegUNet(nn.Module):
    """Fixed-shape [1, 6, 512, 512] -> [1, 4, 512, 512] ANE-friendly U-Net."""

    def __init__(self, in_c: int = 6, out_c: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 24, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            ResBlock(24),
        )
        self.enc1 = nn.Sequential(nn.Conv2d(24, 40, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(40), nn.ReLU(), ResBlock(40))
        self.enc2 = nn.Sequential(nn.Conv2d(40, 80, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(80), nn.ReLU(), ResBlock(80))
        self.enc3 = nn.Sequential(nn.Conv2d(80, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(), ResBlock(128))
        self.enc4 = nn.Sequential(nn.Conv2d(128, 192, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(192), nn.ReLU(), ResBlock(192))

        self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec4 = nn.Sequential(nn.Conv2d(192 + 128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(), ResBlock(128))
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = nn.Sequential(nn.Conv2d(128 + 80, 80, 3, padding=1, bias=False), nn.BatchNorm2d(80), nn.ReLU(), ResBlock(80))
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = nn.Sequential(nn.Conv2d(80 + 40, 40, 3, padding=1, bias=False), nn.BatchNorm2d(40), nn.ReLU(), ResBlock(40))
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = nn.Sequential(nn.Conv2d(40 + 24, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU(), ResBlock(24))
        self.head = nn.Conv2d(24, out_c, 1)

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


def focal_tversky_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor,
    finetune: bool = False,
) -> torch.Tensor:
    eps = 1e-5
    p = torch.clamp(probs, eps, 1.0 - eps)
    if finetune:
        pos_w = torch.tensor([6.5, 6.5, 6.0, 1.0], device=probs.device).view(1, 4, 1, 1)
        alpha_fp_def, beta_fn_def = 0.45, 0.55
        alpha_fp_prot, beta_fn_prot = 0.68, 0.32
        ch_w = torch.tensor([1.15, 1.20, 1.10, 1.60], device=probs.device).view(1, 4, 1, 1)  # 1.6x protect weight
        focal_scale, tversky_scale = 0.55, 1.35
    else:
        pos_w = torch.tensor([5.5, 6.0, 4.5, 1.6], device=probs.device).view(1, 4, 1, 1)
        alpha_fp_def, beta_fn_def = 0.55, 0.45
        alpha_fp_prot, beta_fn_prot = 0.50, 0.50
        ch_w = torch.tensor([1.20, 1.25, 1.15, 0.90], device=probs.device).view(1, 4, 1, 1)
        focal_scale, tversky_scale = 0.50, 1.30

    # Boost 1.5-4px small-speck positives so large bokeh blobs/hairs don't drown them out
    speck_gt = targets[:, :2]
    local_sum = nn.functional.avg_pool2d(speck_gt, kernel_size=11, stride=1, padding=5) * 121.0
    small_speck_boost = torch.where((speck_gt > 0.5) & (local_sum <= 36.0), 1.8, 1.0)

    bce = -(targets * torch.log(p) * pos_w + (1.0 - targets) * torch.log(1.0 - p))
    pt = torch.where(targets > 0.5, p, 1.0 - p)
    focal = ((1.0 - pt) ** 1.5) * bce
    sw = sample_weights.view(-1, 1, 1, 1)
    neg_boost = torch.where(targets[:, :3] < 0.5, sw, torch.ones_like(targets[:, :3]))
    pos_boost_12 = torch.cat([small_speck_boost, torch.ones_like(targets[:, 2:3])], dim=1)
    prot_boost = torch.where(targets[:, 3:4] > 0.5, torch.ones_like(targets[:, 3:4]), sw * 0.4 + 0.6)
    focal_main = (focal[:, :3] * ch_w[:, :3] * neg_boost * pos_boost_12).mean() + (focal[:, 3:4] * ch_w[:, 3:4] * prot_boost).mean()

    tp = (p * targets).sum(dim=(0, 2, 3))
    fp = (p * (1.0 - targets)).sum(dim=(0, 2, 3))
    fn = ((1.0 - p) * targets).sum(dim=(0, 2, 3))
    tv_def = (tp[:3] + 1.0) / (tp[:3] + alpha_fp_def * fp[:3] + beta_fn_def * fn[:3] + 1.0)
    tv_prot = (tp[3:4] + 1.0) / (tp[3:4] + alpha_fp_prot * fp[3:4] + beta_fn_prot * fn[3:4] + 1.0)
    prot_w = 1.6 if finetune else 1.0
    tversky_loss = ((1.0 - tv_def).sum() + prot_w * (1.0 - tv_prot).sum()) / (3.0 + prot_w)

    # Direct penalty for defect probabilities inside ground-truth protectFeature zones
    prot_suppression = 0.0
    if finetune:
        prot_mask = (targets[:, 3:4] > 0.5).float() * (targets[:, :3].max(dim=1, keepdim=True).values < 0.1).float()
        prot_suppression = 1.2 * (p[:, :3] * prot_mask).mean()

    return focal_scale * focal_main + tversky_scale * tversky_loss + prot_suppression


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    tp = np.zeros(4, dtype=np.float64)
    fp = np.zeros(4, dtype=np.float64)
    fn = np.zeros(4, dtype=np.float64)
    hard_neg_fp_px = 0
    hard_neg_total_px = 0

    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)
            p = model(x)
            pred = (p > 0.5).cpu().numpy()
            gt = (y > 0.5).cpu().numpy()
            for c in range(4):
                tp[c] += np.logical_and(pred[:, c], gt[:, c]).sum()
                fp[c] += np.logical_and(pred[:, c], ~gt[:, c]).sum()
                fn[c] += np.logical_and(~pred[:, c], gt[:, c]).sum()
            for b in range(pred.shape[0]):
                if gt[b, :3].sum() == 0 and gt[b, 3].mean() > 0.20:
                    unsuppressed = np.logical_and(pred[b, :3].any(axis=0), ~pred[b, 3])
                    hard_neg_fp_px += int(unsuppressed.sum())
                    hard_neg_total_px += int(512 * 512)

    metrics: dict[str, Any] = {}
    f1s = []
    for c, name in enumerate(CHANNEL_NAMES):
        prec = float(tp[c] / max(1.0, tp[c] + fp[c]))
        rec = float(tp[c] / max(1.0, tp[c] + fn[c]))
        f1 = float(2 * prec * rec / max(1e-8, prec + rec))
        iou = float(tp[c] / max(1.0, tp[c] + fp[c] + fn[c]))
        metrics[name] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "iou": round(iou, 4)}
        if c < 3:
            f1s.append(f1)
    metrics["mean_defect_f1"] = round(float(np.mean(f1s)), 4)
    metrics["hard_neg_unsuppressed_fp_rate"] = round(float(hard_neg_fp_px / max(1, hard_neg_total_px)), 6)
    return metrics


def train_model(
    corpus_dir: Path,
    checkpoint_path: Path,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    device_req: str = "auto",
    resume: bool = False,
    finetune: bool = False,
) -> dict[str, Any]:
    device = pick_device(device_req)
    print(f"Training DustSegUNet v2 on device={device}, batch_size={batch_size}, epochs={epochs}, resume={resume}, finetune={finetune}...", flush=True)

    train_base = V4MacroTileDataset(corpus_dir / "v4_train", augment=True, crop_size=256)
    train_ds: Dataset = train_base
    sampler = None
    real_dev_dir_tiles = corpus_dir / "real_dev_finetune"
    if finetune and (real_dev_dir_tiles / "index.json").exists():
        dev_ds = V4MacroTileDataset(real_dev_dir_tiles, augment=True, crop_size=256)
        train_ds = torch.utils.data.ConcatDataset([train_base, dev_ds])
        # Oversample wood, matte pebbled plastic, fillets/text/bokeh, dark_glass_lcd, and real_dev_finetune
        weights: list[float] = []
        for rec in train_base.records:
            cat = rec.get("category", "")
            if cat in ("hard_neg_wood", "hard_neg_fillets_text_bokeh", "matte_plastic", "dark_glass_lcd"):
                weights.append(2.5)
            elif cat in ("fdm_print", "defocused"):
                weights.append(1.5)
            else:
                weights.append(1.0)
        for _ in dev_ds.records:
            weights.append(3.5)
        sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(train_base) + 2 * len(dev_ds), replacement=True)
        print(f"Fine-tune dataset (weighted): {len(train_base)} v4_train + {len(dev_ds)} real_dev_finetune -> {len(sampler)} samples/epoch", flush=True)

    val_ds = V4MacroTileDataset(corpus_dir / "v4_val", augment=False, crop_size=None)
    if sampler is not None:
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=False)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = DustSegUNet().to(device)
    if (resume or finetune) and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed weights from {checkpoint_path} (epoch {ckpt.get('epoch')})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_metrics: dict[str, Any] = {}

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0
        for x, y, sw in train_loader:
            x = x.to(device)
            y = y.to(device)
            sw_t = sw.to(device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            probs = model(x)
            loss = focal_tversky_loss(probs, y, sw_t, finetune=finetune)
            loss.backward()
            opt.step()
            running_loss += float(loss.item())
            steps += 1
        sched.step()

        val_metrics = evaluate_model(model, val_loader, device)
        dt = time.perf_counter() - t0
        score = (
            val_metrics["mean_defect_f1"]
            + (0.45 if finetune else 0.25) * val_metrics["protectFeature"]["f1"]
            - (8.0 if finetune else 5.0) * val_metrics["hard_neg_unsuppressed_fp_rate"]
        )
        print(
            f"Epoch {ep:02d}/{epochs} ({dt:.1f}s) | loss={running_loss/max(1,steps):.4f} | "
            f"val_defect_F1={val_metrics['mean_defect_f1']:.4f} "
            f"(bright={val_metrics['brightDust']['f1']:.3f}, dark={val_metrics['darkDust']['f1']:.3f}, "
            f"hair={val_metrics['hair']['f1']:.3f}, protect={val_metrics['protectFeature']['f1']:.3f}) | "
            f"hardNegFP={val_metrics['hard_neg_unsuppressed_fp_rate']:.5f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_metrics = val_metrics
            torch.save({"model": model.state_dict(), "epoch": ep, "val_metrics": val_metrics, "version": "0.4.0"}, checkpoint_path)

    metrics_out = checkpoint_path.with_suffix(".val_metrics.json")
    with open(metrics_out, "w") as f:
        json.dump(best_metrics, f, indent=2)
    print(f"Saved best checkpoint -> {checkpoint_path} (best_val_defect_F1={best_metrics['mean_defect_f1']:.4f})")
    return best_metrics


# ---------------------------------------------------------------------------
# Core ML Conversion + Swift MLComputePlan Verification
# ---------------------------------------------------------------------------

def export_and_verify_coreml(checkpoint_path: Path, models_dir: Path, build_models_dir: Path) -> dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = DustSegUNet().eval()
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
    mlmodel.author = "DustGone v0.4.0"
    mlmodel.short_description = (
        "Dense fixed-shape [1,6,512,512] FP16 ANE segmentation model (CIE L* + 0..180 deg "
        "structure-tensor tangent ch4) predicting [brightDust, darkDust, hair, protectFeature]."
    )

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

    swift_src = f'''
import Foundation
import CoreML

@main
struct VerifyDustSeg {{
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
        plan_info = json.loads(line)

    write_dir_sha256_manifest(dest_mc, models_dir / "DustSegANE.mlmodelc.sha256")
    print(f"Compiled {dest_mc} | MLComputePlan={plan_info}")
    if plan_info["aneComputePct"] < 90.0:
        raise RuntimeError(f"ANE compute % below 90%: {plan_info}")
    return plan_info


def main() -> None:
    parser = argparse.ArgumentParser(description="DustGone v0.4.0 Multi-Material Corpus & DustSegANE v2 Trainer")
    parser.add_argument("--prepare-corpus", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--export-coreml", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--real-dev-dir", type=Path, default=None, help="Optional read-only dev macro dir for --finetune")
    parser.add_argument("--real-dev-files", default="", help="Optional comma-separated non-holdout dev filenames allowlist")
    parser.add_argument("--real-dev-tiles", type=int, default=120)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_BUILD_MODELS_DIR / "dustseg_ane_v2_best.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--max-sources", type=int, default=180)
    args = parser.parse_args()

    if not (args.prepare_corpus or args.train or args.finetune or args.export_coreml or args.all):
        parser.print_help()
        sys.exit(2)

    if args.all or args.prepare_corpus:
        prepare_corpus(args.corpus_dir, max_sources=args.max_sources)
    if args.finetune and args.real_dev_dir is not None:
        dev_files = [s.strip() for s in args.real_dev_files.split(",") if s.strip()]
        prepare_real_dev_finetune_tiles(args.corpus_dir, args.real_dev_dir, dev_files, num_tiles=args.real_dev_tiles)
    if args.all or args.train or args.finetune:
        train_model(
            args.corpus_dir,
            args.checkpoint,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device_req=args.device,
            resume=args.resume or args.finetune,
            finetune=args.finetune,
        )
    if args.all or args.export_coreml:
        export_and_verify_coreml(args.checkpoint, args.models_dir, DEFAULT_BUILD_MODELS_DIR)


if __name__ == "__main__":
    main()
