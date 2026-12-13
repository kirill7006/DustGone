#!/usr/bin/env python3
"""
DustGone v0.5.0 Open-Licensed Multi-Material Clean + Real Dirty Macro Corpus Builder.

Builds `testdata/v5_corpus/` (strictly <= 3.5 GB):
  - `raw_clean/{train,val,test}/<category>/`: 350-500 clean CC0 / Public Domain / CC-BY
    high-res studio/macro surface & product photos (<= 1.6 GB, max side 2048px),
    strictly disjoint by source photo across train (~75%), val (~12.5%), test (~12.5%).
  - `real_web_dirty/`: 40-80 REAL dusty/dirty macro surface & product photos
    (<= 500 MB) strictly separated from `raw_clean/` for held-out visual QA only.
  - `v5_val_bench/`: 160 pre-rendered 512x512 16-bit PNG tiles across 9 buckets
    drawn strictly from `raw_clean/val/` (matching exact `compute_6ch_features` spec).
  - `v5_test_bench/`: 200 pre-rendered 512x512 16-bit PNG tiles across 9 buckets
    drawn strictly from `raw_clean/test/`.
  - `SOURCES_AND_LICENSES.json`: Complete provenance (URLs, authors, licenses, sha256,
    splits, category counts, and disk sizes).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import ssl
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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_DIR = REPO_ROOT / "testdata" / "v5_corpus"

MAX_TOTAL_BYTES = int(3.45 * 1024 * 1024 * 1024)       # Strict <= 3.5 GB cap (safety margin)
MAX_RAW_CLEAN_BYTES = int(1.55 * 1024 * 1024 * 1024)   # <= 1.6 GB
MAX_REAL_DIRTY_BYTES = int(480 * 1024 * 1024)          # <= 500 MB

CLEAN_CATEGORIES = [
    "fdm_print",
    "matte_plastic",
    "glossy_plastic",
    "metal",
    "dark_glass_lcd",
    "fabric_leather_ceramic",
    "hard_neg_wood",
    "hard_neg_fillets_text_bokeh",
]
ALL_BENCH_BUCKETS = [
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

USER_AGENT = "DustGoneCorpusBuilder/0.5 (https://github.com/kirill7006/DustGone; research)"


def _make_ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


SSL_CTX = _make_ssl_context()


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


def http_get_json(url: str, timeout: int = 20, retries: int = 3) -> Any:
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                wait = float(e.headers.get("Retry-After") or (2.5 * (2 ** attempt)))
                time.sleep(min(wait, 12.0))
                continue
            raise
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise


def download_file(url: str, dest: Path, timeout: int = 25, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)
            tmp.replace(dest)
            return
        except urllib.error.HTTPError as e:
            tmp.unlink(missing_ok=True)
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                wait = float(e.headers.get("Retry-After") or (2.5 * (2 ** attempt)))
                time.sleep(min(wait, 12.0))
                continue
            raise
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise


# ---------------------------------------------------------------------------
# Exact [v4-dustseg-spec] 6-Channel Feature Engineering
# (Bit-for-bit aligned with scripts/train_dustseg_ane.py & DustSegANEDetector.swift)
# ---------------------------------------------------------------------------

def srgb_to_cie_lstar01(rgb01: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb01.astype(np.float32), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    y = np.maximum(0.0, 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2])
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    return np.clip((116.0 * fy - 16.0) / 100.0, 0.0, 1.0).astype(np.float32)


def compute_6ch_features(rgb01: np.ndarray) -> np.ndarray:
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

    ch5 = np.clip(np.hypot(gx, gy), 0.0, 1.0).astype(np.float32)
    return np.stack([r, g, b, ch3, ch4, ch5], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Open-Licensed Source Discovery (PolyHaven CC0 + Wikimedia Commons CC0/PD/CC-BY)
# ---------------------------------------------------------------------------

def is_allowed_open_license(lic_raw: str) -> bool:
    lic = re.sub(r"\s+", " ", (lic_raw or "").strip().lower())
    if not lic:
        return False
    # Strictly avoid SA / NC / ND / GFDL / Fair Use
    if any(bad in lic for bad in ("by-sa", "nc", "nd", "gfdl", "copyright", "fair use", "attribution-sharealike")):
        return False
    return any(
        ok in lic
        for ok in (
            "cc0",
            "cc-0",
            "public domain",
            "pd",
            "cc by 4.0",
            "cc-by-4.0",
            "cc by 3.0",
            "cc-by-3.0",
            "cc by 2.5",
            "cc-by-2.5",
            "cc by 2.0",
            "cc-by-2.0",
            "cc by 1.0",
            "cc-by-1.0",
            "cc-by",
            "cc by",
        )
    )


def fetch_polyhaven_candidates(limit_per_cat: dict[str, int]) -> list[dict[str, Any]]:
    print("Querying PolyHaven CC0 texture catalog...", flush=True)
    catalog = http_get_json("https://api.polyhaven.com/assets?t=textures", timeout=25)
    exclude_tokens = {
        "dirty", "mud", "grunge", "moss", "rust", "cobblestone", "gravel",
        "sand", "soil", "snow", "leaves", "aerial", "collection: moon",
        "terrain", "bark", "road", "asphalt", "pebbles", "damaged", "cracked",
    }

    matched: list[tuple[str, str, dict[str, Any]]] = []
    counts = {k: 0 for k in limit_per_cat}

    items = sorted(catalog.items())
    for asset_id, meta in items:
        cats = {c.lower() for c in meta.get("categories", [])}
        tags = {t.lower() for t in meta.get("tags", [])}
        name_toks = set((meta.get("name", "") + " " + asset_id).lower().replace("_", " ").replace("-", " ").split())
        tokens = cats | tags | name_toks
        if tokens & exclude_tokens:
            continue

        target_cat: str | None = None
        if tokens & {"wood", "plank", "oak", "pine", "walnut", "plywood", "laminate", "veneer"}:
            target_cat = "hard_neg_wood"
        elif tokens & {"fabric", "leather", "linen", "denim", "cotton", "wool", "fleece", "cloth", "knitted", "velvet", "silk", "canvas", "ceramic", "porcelain", "terracotta", "tiles"}:
            target_cat = "fabric_leather_ceramic"
        elif tokens & {"metal", "steel", "aluminum", "brass", "copper", "iron", "chrome", "gold", "silver", "bronze", "corrugated"}:
            target_cat = "metal"
        elif tokens & {"glossy", "lacquer", "polished", "marble", "obsidian", "slate", "granite", "terrazzo"}:
            if tokens & {"dark", "black", "obsidian", "slate", "basalt"}:
                target_cat = "dark_glass_lcd"
            else:
                target_cat = "glossy_plastic"
        elif tokens & {"plastic", "rubber", "polymer", "vinyl", "foam", "acrylic", "resin", "paint", "painted", "plaster", "stucco", "concrete"}:
            target_cat = "matte_plastic"

        if target_cat is None or target_cat not in counts or counts[target_cat] >= limit_per_cat[target_cat]:
            continue
        counts[target_cat] += 1
        matched.append((asset_id, target_cat, meta))

    print(f"Fetching file URLs for {len(matched)} PolyHaven CC0 assets: {counts}", flush=True)

    def _fetch_one(entry: tuple[str, str, dict[str, Any]]) -> dict[str, Any] | None:
        asset_id, target_cat, meta = entry
        try:
            files_info = http_get_json(f"https://api.polyhaven.com/files/{asset_id}", timeout=15)
            diff = files_info.get("Diffuse") or files_info.get("col") or files_info.get("BaseColor")
            if not diff:
                return None
            # Prefer 2k jpg for compact high-res crops, fallback to 1k jpg/png or 2k png
            file_entry = None
            for res in ("2k", "1k"):
                rd = diff.get(res)
                if not rd:
                    continue
                if "jpg" in rd and "url" in rd["jpg"]:
                    file_entry = rd["jpg"]
                    break
                if "png" in rd and "url" in rd["png"]:
                    file_entry = rd["png"]
                    break
            if not file_entry:
                return None
            return {
                "source": "polyhaven",
                "id": asset_id,
                "category": target_cat,
                "url": file_entry["url"],
                "author": ", ".join(meta.get("authors", {}).keys()) or "PolyHaven",
                "license": "CC0 1.0",
                "page_url": f"https://polyhaven.com/a/{asset_id}",
            }
        except Exception:
            return None

    candidates: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_fetch_one, matched):
            if res is not None:
                candidates.append(res)
    return candidates


WIKI_BLOCKLIST_WORDS = (
    "nebula", "galaxy", "milky way", "astronomy", "mars", "planet", "lunar",
    "comet", "asteroid", "solar", "sandstorm", "sahara", "dust storm",
    "volcano", "satellite", "diagram", "schematic", "chart", "coat of arms",
    "flag", "icon", "logo", "cartoon", "drawing", "illustration", "map",
    "microscope", "pollen", "bacteria", "cell", "histology", "x-ray",
)


def query_wikimedia_search(query: str, limit: int = 50, is_dirty_query: bool = False) -> list[dict[str, Any]]:
    neg_terms = "-diagram -schematic -logo -icon"
    if is_dirty_query:
        neg_terms += " -nebula -galaxy -mars -storm -astronomy -planet"
    else:
        neg_terms += " -dust -dusty -dirty"

    params = urllib.parse.urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query} {neg_terms}",
        "gsrnamespace": "6",
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata|sha1",
        "iiurlwidth": "2048",
        "format": "json",
    })
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    data = http_get_json(url, timeout=25)
    pages = data.get("query", {}).get("pages", {})
    out: list[dict[str, Any]] = []
    for _, page in pages.items():
        title = page.get("title", "")
        iis = page.get("imageinfo", [])
        if not iis:
            continue
        ii = iis[0]
        mime = ii.get("mime", "")
        if mime not in ("image/jpeg", "image/png"):
            continue
        w, h = ii.get("width", 0), ii.get("height", 0)
        if min(w, h) < 512:
            continue
        ext = ii.get("extmetadata", {})
        lic = (ext.get("LicenseShortName", {}).get("value") or "").strip()
        if not is_allowed_open_license(lic):
            continue
        desc = (ext.get("ImageDescription", {}).get("value") or "") + " " + title
        desc_low = desc.lower()
        if any(bad in desc_low for bad in WIKI_BLOCKLIST_WORDS):
            continue
        dl_url = ii.get("thumburl") if max(w, h) > 2048 and ii.get("thumburl") else ii.get("url")
        if not dl_url:
            continue
        artist = ext.get("Artist", {}).get("value") or "Wikimedia Commons contributor"
        artist_clean = re.sub(r"<[^>]+>", " ", artist)
        artist_clean = " ".join(artist_clean.split())[:120] or "Wikimedia Commons contributor"
        out.append({
            "source": "wikimedia",
            "id": title,
            "sha1": ii.get("sha1", ""),
            "url": dl_url,
            "author": artist_clean,
            "license": lic,
            "page_url": ii.get("descriptionurl", ""),
        })
    return out


def fetch_wikimedia_clean_candidates() -> list[dict[str, Any]]:
    print("Querying Wikimedia Commons for clean multi-material macro photos...", flush=True)
    queries = [
        # FDM / 3D print
        ("fdm_print", "3D printed", 50),
        ("fdm_print", "3D printing PLA", 50),
        ("fdm_print", "FDM 3D print", 40),
        ("fdm_print", "3D printer extrusion", 40),
        # Glossy plastic / acrylic / resin
        ("glossy_plastic", "acrylic sheet", 50),
        ("glossy_plastic", "plexiglass", 40),
        ("glossy_plastic", "glossy plastic", 50),
        ("glossy_plastic", "epoxy resin", 40),
        ("glossy_plastic", "lacquer surface", 40),
        # Matte plastic / housings / toys / keycaps
        ("matte_plastic", "ABS plastic", 50),
        ("matte_plastic", "plastic texture", 50),
        ("matte_plastic", "keycaps", 40),
        ("matte_plastic", "polycarbonate plastic", 40),
        ("matte_plastic", "molded plastic", 40),
        # Metal
        ("metal", "brushed aluminum", 50),
        ("metal", "anodized aluminum", 50),
        ("metal", "stainless steel texture", 50),
        ("metal", "chrome metal", 40),
        ("metal", "machined aluminum", 40),
        ("metal", "brushed metal", 40),
        # Dark glass / LCD / lenses / displays
        ("dark_glass_lcd", "seven segment display", 50),
        ("dark_glass_lcd", "digital thermometer LCD", 40),
        ("dark_glass_lcd", "multimeter LCD", 40),
        ("dark_glass_lcd", "camera lens glass", 50),
        ("dark_glass_lcd", "smartphone screen", 40),
        ("dark_glass_lcd", "oscilloscope screen", 40),
        # Fabric / leather / ceramic
        ("fabric_leather_ceramic", "leather texture", 40),
        ("fabric_leather_ceramic", "ceramic glaze", 40),
        ("fabric_leather_ceramic", "woven fabric macro", 40),
        # Wood hard negatives
        ("hard_neg_wood", "wood grain texture", 40),
        ("hard_neg_wood", "walnut wood grain", 35),
        # Fillets / typography / engraving / PCB / bokeh hard negatives
        ("hard_neg_fillets_text_bokeh", "printed circuit board", 50),
        ("hard_neg_fillets_text_bokeh", "barcode label", 40),
        ("hard_neg_fillets_text_bokeh", "engraved metal plate", 40),
        ("hard_neg_fillets_text_bokeh", "bokeh", 50),
        ("hard_neg_fillets_text_bokeh", "knurled metal", 40),
        ("hard_neg_fillets_text_bokeh", "serial number plate", 40),
    ]
    seen_urls: set[str] = set()
    seen_sha1: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for i, (cat, q, lim) in enumerate(queries):
        if i > 0:
            time.sleep(1.2)
        try:
            items = query_wikimedia_search(q, limit=lim, is_dirty_query=False)
            added = 0
            for it in items:
                if it["url"] in seen_urls or (it["sha1"] and it["sha1"] in seen_sha1):
                    continue
                seen_urls.add(it["url"])
                if it["sha1"]:
                    seen_sha1.add(it["sha1"])
                it["category"] = cat
                candidates.append(it)
                added += 1
            print(f"  [clean:{cat}] '{q}' -> {added} candidates", flush=True)
        except Exception as e:
            print(f"  [clean:{cat}] '{q}' failed: {e}", flush=True)
    return candidates


def fetch_wikimedia_dirty_candidates() -> list[dict[str, Any]]:
    print("Querying Wikimedia Commons for REAL dusty/dirty macro surface & product photos...", flush=True)
    queries = [
        ("dirty_keyboard", "dusty keyboard", 40),
        ("dirty_keyboard", "dirty keyboard", 40),
        ("dirty_lens", "dusty lens", 40),
        ("dirty_lens", "dust camera lens", 40),
        ("dirty_electronics", "dusty computer", 40),
        ("dirty_electronics", "dusty fan", 40),
        ("dirty_electronics", "dusty heatsink", 35),
        ("dirty_screen", "dusty screen", 40),
        ("dirty_screen", "dusty monitor", 35),
        ("dirty_macro_dust", "dust particles", 40),
        ("dirty_macro_dust", "house dust", 40),
        ("dirty_scratches", "scratched plastic", 40),
        ("dirty_scratches", "scratched metal", 40),
        ("dirty_scratches", "scratched glass", 40),
        ("dirty_hair_lint", "cat hair macro", 35),
        ("dirty_hair_lint", "lint fabric", 35),
        ("dirty_glass_vinyl", "dusty vinyl", 35),
        ("dirty_glass_vinyl", "dusty glass", 35),
    ]
    seen_urls: set[str] = set()
    seen_sha1: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for i, (sub, q, lim) in enumerate(queries):
        if i > 0:
            time.sleep(1.2)
        try:
            items = query_wikimedia_search(q, limit=lim, is_dirty_query=True)
            added = 0
            for it in items:
                if it["url"] in seen_urls or (it["sha1"] and it["sha1"] in seen_sha1):
                    continue
                seen_urls.add(it["url"])
                if it["sha1"]:
                    seen_sha1.add(it["sha1"])
                it["category"] = "real_web_dirty"
                it["dirty_sub_query"] = sub
                candidates.append(it)
                added += 1
            print(f"  [dirty:{sub}] '{q}' -> {added} candidates", flush=True)
        except Exception as e:
            print(f"  [dirty:{sub}] '{q}' failed: {e}", flush=True)
    return candidates


# ---------------------------------------------------------------------------
# Substrate & Realistic v5 Defect Physics
# ---------------------------------------------------------------------------

def _sample_crop(
    rgb: np.ndarray,
    rng: np.random.Generator,
    allow_any_angle: bool = False,
    scale_factor: float = 1.0,
) -> tuple[np.ndarray, float]:
    """
    Samples a 512x512 crop at 1.0x native scale or 0.5x zoomed-out context scale
    (where a 1024x1024 region is downsampled to 512x512).
    """
    h, w, _ = rgb.shape
    target_src = 1024 if scale_factor < 0.75 else 512
    if min(h, w) < target_src:
        sc = target_src / min(h, w)
        rgb = cv2.resize(rgb, (int(math.ceil(w * sc)), int(math.ceil(h * sc))), interpolation=cv2.INTER_AREA)
        h, w, _ = rgb.shape

    angle_deg = float(rng.uniform(0.0, 180.0)) if allow_any_angle else float(rng.choice([0.0, 90.0, 180.0, 270.0]))
    if allow_any_angle:
        pad_sz = min(h, w, int(target_src * 1.55))
        if pad_sz < int(target_src * 1.45):
            sc = (target_src * 1.48) / min(h, w)
            rgb = cv2.resize(rgb, (int(math.ceil(w * sc)), int(math.ceil(h * sc))), interpolation=cv2.INTER_AREA)
            h, w, _ = rgb.shape
            pad_sz = min(h, w, int(target_src * 1.55))
        y0 = int(rng.integers(0, max(1, h - pad_sz + 1)))
        x0 = int(rng.integers(0, max(1, w - pad_sz + 1)))
        patch = rgb[y0:y0 + pad_sz, x0:x0 + pad_sz]
        ph, pw, _ = patch.shape
        M = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), angle_deg, 1.0)
        rot = cv2.warpAffine(patch, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        cy, cx = ph // 2, pw // 2
        half = target_src // 2
        crop = rot[cy - half:cy + half, cx - half:cx + half]
        if crop.shape[0] != 512 or crop.shape[1] != 512:
            crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
    else:
        max_crop = min(h, w, int(target_src * 1.4))
        crop_sz = int(rng.integers(target_src, max_crop + 1)) if max_crop > target_src else target_src
        y0 = int(rng.integers(0, h - crop_sz + 1))
        x0 = int(rng.integers(0, w - crop_sz + 1))
        crop = rgb[y0:y0 + crop_sz, x0:x0 + crop_sz]
        if crop.shape[0] != 512 or crop.shape[1] != 512:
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
    h, w, _ = base_rgb.shape
    angle_deg = float(rng.uniform(0.0, 180.0))
    rad = math.radians(angle_deg)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    coord = xx * (-math.sin(rad)) + yy * math.cos(rad)

    period = float(rng.uniform(4.5, 14.5))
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
        amp = float(rng.uniform(0.020, 0.065))
    else:
        base_tint = np.array([
            float(rng.uniform(0.55, 0.85)),
            float(rng.uniform(0.54, 0.84)),
            float(rng.uniform(0.52, 0.82)),
        ], dtype=np.float32)
        amp = float(rng.uniform(0.028, 0.082))

    tex = base_rgb - cv2.GaussianBlur(base_rgb, (31, 31), 8.0)
    surf = base_tint[None, None, :] + 0.16 * tex + (amp * ridge)[..., None]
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
    sheen = np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2)) * float(rng.uniform(0.12, 0.36))
    return np.clip(tile + sheen[..., None], 0.0, 1.0).astype(np.float32)


def _synthesize_concave_fillet_chamfer(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = tile.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = tile.copy()
    prot = np.zeros((h, w), dtype=np.float32)

    n_fillets = int(rng.integers(1, 4))
    for _ in range(n_fillets):
        cx = float(rng.uniform(0.18 * w, 0.82 * w))
        cy = float(rng.uniform(0.18 * h, 0.82 * h))
        ang = math.radians(float(rng.uniform(0.0, 180.0)))
        dx, dy = xx - cx, yy - cy
        d = dx * math.cos(ang) + dy * math.sin(ang)
        curve = float(rng.uniform(-0.0014, 0.0014)) * (dx * (-math.sin(ang)) + dy * math.cos(ang)) ** 2
        dist = d + curve
        width = float(rng.uniform(5.0, 22.0))
        highlight = np.exp(-0.5 * (dist / width) ** 2)
        shadow = np.exp(-0.5 * ((dist - width * 1.4) / (width * 1.1)) ** 2)
        amp = float(rng.uniform(0.18, 0.48))
        out = np.clip(out + amp * highlight[..., None] - 0.55 * amp * shadow[..., None], 0.0, 1.0)
        prot = np.maximum(prot, (highlight > 0.22).astype(np.float32))
    return out.astype(np.float32), prot


def _synthesize_smooth_bokeh_bg(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = tile.shape
    out = cv2.GaussianBlur(tile, (0, 0), float(rng.uniform(4.5, 9.5)))
    overlay = np.zeros_like(out)
    n_disks = int(rng.integers(4, 14))
    for _ in range(n_disks):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        rad = int(rng.integers(18, 68))
        col = (float(rng.uniform(0.35, 0.95)), float(rng.uniform(0.35, 0.95)), float(rng.uniform(0.35, 0.95)))
        cv2.circle(overlay, (cx, cy), rad, col, -1)
    overlay = cv2.GaussianBlur(overlay, (0, 0), float(rng.uniform(5.0, 12.0)))
    out = np.clip(0.75 * out + 0.35 * overlay, 0.0, 1.0).astype(np.float32)
    prot = np.full((h, w), 0.90, dtype=np.float32)
    return out, prot


def _render_synthetic_lcd_digits(tile: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = tile.shape
    img_u8 = np.clip(np.rint(tile * 255.0), 0, 255).astype(np.uint8)
    cv_img = img_u8.copy()
    cv_m = np.zeros((h, w), dtype=np.uint8)

    texts = ["22.5C", "64%", "18.9", "MAX", "MIN", "PLA-03", "88.8", "0.2mm", "SN:4092", "REV2.4", "12:45", "100%"]
    n_labels = int(rng.integers(2, 6))
    luma_mean = float(tile.mean())
    for _ in range(n_labels):
        txt = texts[int(rng.integers(0, len(texts)))]
        x = int(rng.integers(20, max(21, w - 170)))
        y = int(rng.integers(32, max(33, h - 28)))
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
    y = max(0.0, min(1.0, y))
    return 12.92 * y if y <= 0.0031308 else 1.055 * (y ** (1.0 / 2.4)) - 0.055


def _inject_v5_defects_and_defocus(
    clean: np.ndarray,
    avoid_mask: np.ndarray,
    rng: np.random.Generator,
    n_bright: int,
    n_dark: int,
    n_hair: int,
    defocus_sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Injects v5 physically realistic camera defects:
      - Micro-specks 1.2-5 px with faceted/elliptical profiles
      - Subtle dark-surface CIE L* dust (+0.05..+0.50 on dark surfaces)
      - Translucent curved hairs (0.9-3.0 px width)
      - Simultaneous optical defocus sigma=1.5..8.5 px applied to both clean GT and dirty composite
    Returns (dirty_rgb, clean_ref_rgb, bright_mask, dark_mask, hair_mask, small_speck_count).
    """
    h, w, _ = clean.shape
    dirty = clean.copy()
    clean_ref = clean.copy()
    bright_alpha = np.zeros((h, w), dtype=np.float32)
    dark_alpha = np.zeros((h, w), dtype=np.float32)
    hair_alpha = np.zeros((h, w), dtype=np.float32)
    small_speck_count = 0

    lstar_map = srgb_to_cie_lstar01(clean)

    for is_bright, count in ((True, n_bright), (False, n_dark)):
        for _ in range(count):
            cx = int(rng.integers(12, w - 12))
            cy = int(rng.integers(12, h - 12))
            if avoid_mask[cy, cx]:
                continue

            local_L = float(np.mean(lstar_map[max(0, cy - 2):min(h, cy + 3), max(0, cx - 2):min(w, cx + 3)]))
            if not is_bright and local_L < 0.14:
                # Dark speck on near-black surface has negligible visibility; convert to subtle bright speck
                is_bright_eff = True
            else:
                is_bright_eff = is_bright

            if defocus_sigma > 0.0:
                rx = float(rng.uniform(1.5, 4.8))
                ry = float(rng.uniform(1.3, 4.2))
                strength = float(rng.uniform(0.55, 0.96))
            elif rng.random() < 0.72:
                # Micro-speck 1.2-5 px diameter (radius 0.6-2.5 px)
                rx = float(rng.uniform(0.65, 2.5))
                ry = float(rng.uniform(0.60, 2.2))
                strength = float(rng.uniform(0.40, 0.95))
                small_speck_count += 1
            else:
                rx = float(rng.uniform(2.5, 4.8))
                ry = float(rng.uniform(2.0, 4.2))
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
            # Subtle organic facet perturbation
            facet = 1.0 + 0.18 * math.sin(float(rng.uniform(0, 6.28))) * (u * v) / max(1.0, rx * ry)
            r2 = np.maximum(0.0, ((u / rx) ** 2 + (v / ry) ** 2) * np.clip(facet, 0.75, 1.28))
            alpha = np.exp(-1.45 * r2)
            if defocus_sigma == 0.0 and rng.random() < 0.30:
                alpha = cv2.GaussianBlur(alpha, (0, 0), float(rng.uniform(0.35, 0.85)))
            alpha = np.clip(alpha * strength, 0.0, 1.0)

            if is_bright_eff:
                if rng.random() < 0.35:
                    sh_alpha = np.exp(-1.1 * (((dx - 1.4) / (rx * 1.4)) ** 2 + ((dy - 1.4) / (ry * 1.4)) ** 2)) * 0.12
                    dirty[y0:y1, x0:x1] *= (1.0 - sh_alpha[..., None])
                if local_L < 0.35:
                    # Dark-surface subtle CIE L* dust: +0.05..+0.50 (many subtle +0.05..+0.20)
                    delta_L = float(rng.uniform(0.05, 0.22)) if rng.random() < 0.45 else float(rng.uniform(0.20, 0.50))
                else:
                    delta_L = float(rng.uniform(0.10, 0.45))
                target_L = min(0.99, local_L + delta_L)
                target_srgb = _lstar_to_srgb_scalar(target_L)
                tint = np.array([1.0, 0.99, 0.96], dtype=np.float32) * target_srgb
                dirty[y0:y1, x0:x1] = dirty[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + tint[None, None, :] * alpha[..., None]
                bright_alpha[y0:y1, x0:x1] = np.maximum(bright_alpha[y0:y1, x0:x1], alpha)
            else:
                delta_L = float(rng.uniform(0.06, 0.38))
                target_L = max(0.02, local_L - delta_L)
                target_srgb = _lstar_to_srgb_scalar(target_L)
                tint = np.array([1.0, 0.98, 0.95], dtype=np.float32) * target_srgb
                dirty[y0:y1, x0:x1] = dirty[y0:y1, x0:x1] * (1.0 - alpha[..., None]) + tint[None, None, :] * alpha[..., None]
                dark_alpha[y0:y1, x0:x1] = np.maximum(dark_alpha[y0:y1, x0:x1], alpha)

    for _ in range(n_hair):
        p0 = np.array([rng.uniform(20, w - 20), rng.uniform(20, h - 20)], dtype=np.float32)
        if avoid_mask[int(p0[1]), int(p0[0])]:
            continue
        length = float(rng.uniform(24.0, 145.0))
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        p2 = np.clip(p0 + np.array([math.cos(theta), math.sin(theta)], dtype=np.float32) * length, 8, w - 9)
        perp = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float32)
        p1 = np.clip(0.5 * (p0 + p2) + perp * float(rng.uniform(-0.38, 0.38) * length), 8, w - 9)

        ts = np.linspace(0.0, 1.0, 112, dtype=np.float32)[:, None]
        pts = ((1 - ts) ** 2) * p0 + 2 * (1 - ts) * ts * p1 + (ts ** 2) * p2
        pts_int = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)

        hmask = np.zeros((h, w), dtype=np.float32)
        # Translucent curved hairs 0.9-3.0 px width
        width_px = float(rng.uniform(0.9, 3.0))
        thick = max(1, int(round(width_px)))
        cv2.polylines(hmask, [pts_int], isClosed=False, color=1.0, thickness=thick, lineType=cv2.LINE_AA)
        if width_px < 1.35:
            hmask *= (width_px / 1.35)
        if defocus_sigma == 0.0 and rng.random() < 0.40:
            hmask = cv2.GaussianBlur(hmask, (0, 0), float(rng.uniform(0.35, 0.75)))
        alpha = np.clip(hmask * float(rng.uniform(0.32, 0.85) if defocus_sigma > 0.0 else rng.uniform(0.18, 0.76)), 0.0, 1.0)

        local_L = float(lstar_map[int(p0[1]), int(p0[0])])
        if local_L < 0.45 or rng.random() < 0.55:
            hair_col = np.array([0.92, 0.91, 0.88], dtype=np.float32) * float(rng.uniform(0.65, 1.02))
        else:
            hair_col = np.array([0.10, 0.09, 0.08], dtype=np.float32) * float(rng.uniform(0.30, 1.15))
        dirty = dirty * (1.0 - alpha[..., None]) + np.clip(hair_col, 0.0, 1.0)[None, None, :] * alpha[..., None]
        hair_alpha = np.maximum(hair_alpha, alpha)

    if defocus_sigma > 0.0:
        dirty = cv2.GaussianBlur(dirty, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        clean_ref = cv2.GaussianBlur(clean_ref, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        bright_alpha = cv2.GaussianBlur(bright_alpha, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        dark_alpha = cv2.GaussianBlur(dark_alpha, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        hair_alpha = cv2.GaussianBlur(hair_alpha, (0, 0), defocus_sigma, borderType=cv2.BORDER_REPLICATE)
        thr_speck = max(0.032, 0.14 / (1.0 + 0.35 * defocus_sigma))
        thr_hair = max(0.025, 0.09 / (1.0 + 0.30 * defocus_sigma))
    else:
        thr_speck = 0.12
        thr_hair = 0.07

    # Subtle camera sensor shot/read noise
    if rng.random() < 0.65:
        noise_sigma = float(rng.uniform(0.0015, 0.0045))
        noise = rng.normal(0.0, noise_sigma, size=dirty.shape).astype(np.float32)
        dirty = np.clip(dirty + noise, 0.0, 1.0)

    bright_m = (bright_alpha > thr_speck).astype(np.float32)
    dark_m = (dark_alpha > thr_speck).astype(np.float32)
    hair_m = (hair_alpha > thr_hair).astype(np.float32)
    return np.clip(dirty, 0.0, 1.0), np.clip(clean_ref, 0.0, 1.0), bright_m, dark_m, hair_m, small_speck_count


def _synthesize_v5_tile(
    clean_raw: np.ndarray,
    bucket: str,
    src_category: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    allow_rot = src_category in ("fdm_print", "metal", "glossy_plastic", "matte_plastic")
    scale_factor = 0.5 if (rng.random() < 0.22 and min(clean_raw.shape[:2]) >= 1024) else 1.0
    tile, rot_angle = _sample_crop(clean_raw, rng, allow_any_angle=allow_rot, scale_factor=scale_factor)
    h, w, _ = tile.shape

    is_defocused = (bucket == "defocused")
    defocus_sigma = float(rng.uniform(1.5, 8.5)) if is_defocused else 0.0

    eff_mat = src_category if bucket == "defocused" else bucket
    fdm_angle = rot_angle
    sub_cat = eff_mat

    protect_m = np.zeros((h, w), dtype=np.float32)
    has_synth_digits = False

    if eff_mat == "fdm_print":
        if rng.random() < 0.65 or src_category != "fdm_print":
            tile, fdm_angle = _synthesize_fdm_substrate(tile, rng)
            sub_cat = "fdm_dark_angled" if tile.mean() < 0.30 else "fdm_light_angled"
    elif eff_mat == "glossy_plastic":
        tile = _synthesize_glossy_specular_sheen(tile, rng)
    elif eff_mat == "dark_glass_lcd":
        if rng.random() < 0.55:
            tile = np.clip(tile * float(rng.uniform(0.20, 0.60)), 0.01, 0.95)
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
            if rng.random() < 0.70:
                tile, dmask = _render_synthetic_lcd_digits(tile, rng)
                protect_m = np.maximum(protect_m, dmask.astype(np.float32))
                has_synth_digits = True
            high = (grad > 0.08).astype(np.uint8)
            protect_m = np.maximum(protect_m, np.maximum(cv2.dilate(high, np.ones((9, 9), np.uint8)).astype(np.float32), 0.55))
        else:
            sub_cat = "hard_neg_bokeh"
            tile, bokeh_p = _synthesize_smooth_bokeh_bg(tile, rng)
            protect_m = np.maximum(protect_m, bokeh_p)
    elif eff_mat in ("dark_glass_lcd", "glossy_plastic", "matte_plastic", "metal"):
        if rng.random() < 0.38 and not is_defocused:
            tile, dmask = _render_synthetic_lcd_digits(tile, rng)
            protect_m = np.maximum(protect_m, dmask.astype(np.float32))
            has_synth_digits = True
        if rng.random() < 0.25 and not is_defocused:
            tile, fillet_p = _synthesize_concave_fillet_chamfer(tile, rng)
            protect_m = np.maximum(protect_m, fillet_p)
        protect_m = np.maximum(protect_m, (grad > 0.26).astype(np.float32))
    elif eff_mat == "fabric_leather_ceramic":
        protect_m = np.maximum(protect_m, np.where(grad > 0.06, 0.85, 0.25).astype(np.float32))
    elif eff_mat == "fdm_print":
        protect_m = np.maximum(protect_m, (grad > 0.34).astype(np.float32))

    if is_hard_neg and (sub_cat != "hard_neg_typography" or rng.random() < 0.65):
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
    dirty, clean_ref, bright_m, dark_m, hair_m, small_specks = _inject_v5_defects_and_defocus(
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
        "scale_factor": scale_factor,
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
    return np.clip(dirty, 0.0, 1.0), np.clip(clean_ref, 0.0, 1.0), mask4, meta


# ---------------------------------------------------------------------------
# Download & Disjoint Split Pipeline
# ---------------------------------------------------------------------------

def _download_and_normalize(
    item: dict[str, Any],
    dest_path: Path,
    max_side: int = 2048,
    jpeg_quality: int = 94,
    is_wikimedia: bool = False,
) -> dict[str, Any] | None:
    try:
        if not dest_path.exists():
            if is_wikimedia:
                time.sleep(0.25)
            download_file(item["url"], dest_path, timeout=25)
        arr = cv2.imread(str(dest_path), cv2.IMREAD_COLOR)
        if arr is None or min(arr.shape[0], arr.shape[1]) < 512:
            dest_path.unlink(missing_ok=True)
            return None
        if float(arr.std()) < 2.0:
            dest_path.unlink(missing_ok=True)
            return None
        h, w = arr.shape[:2]
        need_reencode = False
        if max(h, w) > max_side:
            sc = max_side / max(h, w)
            nw, nh = int(round(w * sc)), int(round(h * sc))
            arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
            h, w = nh, nw
            need_reencode = True

        # Keep raw files compact while high-Q
        if need_reencode or dest_path.stat().st_size > 4_500_000:
            if dest_path.suffix.lower() == ".png" and dest_path.stat().st_size > 4_500_000:
                new_path = dest_path.with_suffix(".jpg")
                cv2.imwrite(str(new_path), arr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                dest_path.unlink(missing_ok=True)
                dest_path = new_path
            elif dest_path.suffix.lower() == ".png":
                cv2.imwrite(str(dest_path), arr, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            else:
                cv2.imwrite(str(dest_path), arr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

        return {
            "path": dest_path,
            "width": int(w),
            "height": int(h),
            "bytes": int(dest_path.stat().st_size),
            "sha256": sha256_file(dest_path),
            **item,
        }
    except Exception:
        dest_path.unlink(missing_ok=True)
        return None


def _allocate_benchmark_counts(total_tiles: int) -> list[tuple[str, int]]:
    base = total_tiles // len(ALL_BENCH_BUCKETS)
    rem = total_tiles % len(ALL_BENCH_BUCKETS)
    out = []
    for i, b in enumerate(ALL_BENCH_BUCKETS):
        out.append((b, base + (1 if i < rem else 0)))
    return out


def _render_benchmark_split(
    corpus_dir: Path,
    bench_name: str,
    total_tiles: int,
    source_entries: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    bench_dir = corpus_dir / bench_name
    if bench_dir.exists():
        shutil.rmtree(bench_dir)
    bench_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    by_s_cat: dict[str, list[dict[str, Any]]] = {}
    for e in source_entries:
        by_s_cat.setdefault(e["category"], []).append(e)

    defocus_pool = ("fdm_print", "glossy_plastic", "matte_plastic", "metal", "dark_glass_lcd", "fabric_leather_ceramic")

    jobs: list[tuple[int, str, dict[str, Any]]] = []
    tile_idx = 0
    for bucket, count in _allocate_benchmark_counts(total_tiles):
        for _ in range(count):
            if bucket == "defocused":
                avail = [c for c in defocus_pool if c in by_s_cat] or list(by_s_cat.keys())
                src_cat = rng.choice(avail)
            elif bucket in by_s_cat:
                src_cat = bucket
            else:
                avail = [c for c in ("matte_plastic", "metal", "glossy_plastic") if c in by_s_cat] or list(by_s_cat.keys())
                src_cat = rng.choice(avail)
            src_entry = rng.choice(by_s_cat[src_cat])
            jobs.append((tile_idx, bucket, src_entry))
            tile_idx += 1

    def _build_one(job: tuple[int, str, dict[str, Any]]) -> dict[str, Any] | None:
        t_idx, bucket, src_entry = job
        t_rng = np.random.default_rng(seed * 100000 + t_idx)
        src_path = corpus_dir / src_entry["file"]
        bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        dirty, clean_ref, mask4, meta = _synthesize_v5_tile(rgb, bucket, src_entry["category"], t_rng)

        stem = f"{bench_name}_{t_idx:04d}_{bucket}"
        img_path = bench_dir / f"{stem}_img.png"
        aux_path = bench_dir / f"{stem}_aux.png"
        mask_path = bench_dir / f"{stem}_mask.png"
        clean_path = bench_dir / f"{stem}_clean.png"

        u16_dirty = np.clip(np.rint(dirty * 65535.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(img_path), cv2.cvtColor(u16_dirty, cv2.COLOR_RGB2BGR))

        u16_clean = np.clip(np.rint(clean_ref * 65535.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(clean_path), cv2.cvtColor(u16_clean, cv2.COLOR_RGB2BGR))

        feat6 = compute_6ch_features(dirty)
        aux_u16 = np.clip(np.rint(np.transpose(feat6[3:6], (1, 2, 0)) * 65535.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(aux_path), cv2.cvtColor(aux_u16, cv2.COLOR_RGB2BGR))

        u8_mask = np.clip(np.rint(mask4 * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8_mask, mode="RGBA").save(mask_path)

        return {
            "stem": stem,
            "image": img_path.name,
            "clean": clean_path.name,
            "aux": aux_path.name,
            "mask": mask_path.name,
            "category": bucket,
            "source_file": src_entry["file"],
            **meta,
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rec in pool.map(_build_one, jobs):
            if rec is not None:
                records.append(rec)

    (bench_dir / "index.json").write_text(json.dumps(records, indent=2))
    print(f"Rendered {len(records)} tiles in {bench_dir} ({dir_size_bytes(bench_dir) / (1024**2):.1f} MB)", flush=True)
    return records


def prepare_v5_corpus(
    corpus_dir: Path,
    target_clean: int = 420,
    target_dirty: int = 60,
    val_tiles: int = 160,
    test_tiles: int = 200,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    raw_clean_dir = corpus_dir / "raw_clean"
    dirty_dir = corpus_dir / "real_web_dirty"
    staging_dir = raw_clean_dir / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    dirty_dir.mkdir(parents=True, exist_ok=True)

    # Reuse already verified clean/dirty records if present
    clean_entries: list[dict[str, Any]] = []
    dirty_entries: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_sha256: set[str] = set()

    clean_manifest = raw_clean_dir / "manifest.json"
    if clean_manifest.exists():
        for e in json.loads(clean_manifest.read_text()):
            fp = corpus_dir / e["file"]
            if fp.is_file():
                clean_entries.append(e)
                seen_urls.add(e["url"])
                seen_sha256.add(e["sha256"])

    dirty_manifest = dirty_dir / "manifest.json"
    if dirty_manifest.exists():
        for e in json.loads(dirty_manifest.read_text()):
            fp = corpus_dir / e["file"]
            if fp.is_file():
                dirty_entries.append(e)
                seen_urls.add(e["url"])
                seen_sha256.add(e["sha256"])

    print(f"Cached clean={len(clean_entries)} (target {target_clean}), dirty={len(dirty_entries)} (target {target_dirty})", flush=True)

    # 1. Fetch clean candidates if needed
    if len(clean_entries) < target_clean:
        poly_limits = {
            "hard_neg_wood": 60,
            "fabric_leather_ceramic": 70,
            "glossy_plastic": 35,
            "dark_glass_lcd": 25,
            "matte_plastic": 40,
            "metal": 15,
        }
        poly_cands = fetch_polyhaven_candidates(poly_limits)
        wiki_clean_cands = fetch_wikimedia_clean_candidates()
        all_clean_cands = poly_cands + wiki_clean_cands

        by_cat: dict[str, list[dict[str, Any]]] = {}
        for c in all_clean_cands:
            if c["url"] not in seen_urls:
                by_cat.setdefault(c["category"], []).append(c)

        cat_targets = {
            "fdm_print": 45,
            "matte_plastic": 60,
            "glossy_plastic": 50,
            "metal": 60,
            "dark_glass_lcd": 50,
            "fabric_leather_ceramic": 70,
            "hard_neg_wood": 60,
            "hard_neg_fillets_text_bokeh": 60,
        }
        have_by_cat: dict[str, int] = {}
        for e in clean_entries:
            have_by_cat[e["category"]] = have_by_cat.get(e["category"], 0) + 1

        to_download: list[dict[str, Any]] = []
        for cat in CLEAN_CATEGORIES:
            pool = by_cat.get(cat, [])
            rng.shuffle(pool)
            need = max(0, cat_targets[cat] - have_by_cat.get(cat, 0))
            to_download.extend(pool[:int(need * 1.45) + 8])

        print(f"Downloading clean candidates (candidate queue={len(to_download)}, target total={target_clean})...", flush=True)

        poly_queue = [it for it in to_download if it["source"] == "polyhaven"]
        wiki_queue = [it for it in to_download if it["source"] != "polyhaven"]

        cat_counts = dict(have_by_cat)

        def _accept_clean(res: dict[str, Any] | None) -> bool:
            if res is None:
                return False
            if res["sha256"] in seen_sha256 or res["url"] in seen_urls:
                res["path"].unlink(missing_ok=True)
                return False
            cat = res["category"]
            if cat_counts.get(cat, 0) >= cat_targets[cat] or len(clean_entries) >= target_clean:
                res["path"].unlink(missing_ok=True)
                return False
            if dir_size_bytes(raw_clean_dir) > MAX_RAW_CLEAN_BYTES:
                res["path"].unlink(missing_ok=True)
                return False
            seen_sha256.add(res["sha256"])
            seen_urls.add(res["url"])
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            clean_entries.append(res)
            return True

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = []
            for idx, it in enumerate(poly_queue):
                ext = ".png" if it["url"].lower().endswith(".png") else ".jpg"
                h8 = hashlib.sha256(it["url"].encode()).hexdigest()[:8]
                dest = staging_dir / f"{it['category']}_ph_{idx:03d}_{h8}{ext}"
                futs.append(pool.submit(_download_and_normalize, it, dest, 2048, 94, False))
            for fut in as_completed(futs):
                _accept_clean(fut.result())

        print(f"  After PolyHaven: {len(clean_entries)} clean files ({cat_counts})", flush=True)

        for idx, it in enumerate(wiki_queue):
            if len(clean_entries) >= target_clean or dir_size_bytes(raw_clean_dir) > MAX_RAW_CLEAN_BYTES:
                break
            cat = it["category"]
            if cat_counts.get(cat, 0) >= cat_targets[cat]:
                continue
            ext = ".png" if it["url"].lower().endswith(".png") else ".jpg"
            h8 = hashlib.sha256(it["url"].encode()).hexdigest()[:8]
            dest = staging_dir / f"{cat}_wk_{idx:03d}_{h8}{ext}"
            _accept_clean(_download_and_normalize(it, dest, 2048, 94, True))
            if (idx + 1) % 25 == 0:
                print(f"  Wikimedia clean progress: {idx+1}/{len(wiki_queue)} -> total={len(clean_entries)}", flush=True)

        # Assign strictly disjoint splits per category: ~75% train, ~12.5% val, ~12.5% test
        by_cat_entries: dict[str, list[dict[str, Any]]] = {}
        for e in clean_entries:
            by_cat_entries.setdefault(e["category"], []).append(e)

        for cat, items in by_cat_entries.items():
            rng.shuffle(items)
            n = len(items)
            n_val = max(2, int(round(n * 0.125))) if n >= 10 else 1
            n_test = max(2, int(round(n * 0.125))) if n >= 10 else 1
            for i, e in enumerate(items):
                if i < n_val:
                    split = "val"
                elif i < n_val + n_test:
                    split = "test"
                else:
                    split = "train"
                e["split"] = split
                src_p = e.pop("path", corpus_dir / e.get("file", ""))
                dst_p = raw_clean_dir / split / cat / src_p.name
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                if src_p != dst_p and src_p.exists():
                    src_p.replace(dst_p)
                e["file"] = str(dst_p.relative_to(corpus_dir))

        shutil.rmtree(staging_dir, ignore_errors=True)
        clean_entries.sort(key=lambda x: x["file"])
        clean_manifest.write_text(json.dumps(clean_entries, indent=2))
    else:
        shutil.rmtree(staging_dir, ignore_errors=True)

    # 2. Fetch real_web_dirty if needed
    if len(dirty_entries) < target_dirty:
        dirty_cands = fetch_wikimedia_dirty_candidates()
        rng.shuffle(dirty_cands)
        for idx, it in enumerate(dirty_cands):
            if len(dirty_entries) >= target_dirty or dir_size_bytes(dirty_dir) > MAX_REAL_DIRTY_BYTES:
                break
            if it["url"] in seen_urls:
                continue
            ext = ".png" if it["url"].lower().endswith(".png") else ".jpg"
            h8 = hashlib.sha256(it["url"].encode()).hexdigest()[:8]
            dest = dirty_dir / f"dirty_{len(dirty_entries):03d}_{it.get('dirty_sub_query', 'macro')}_{h8}{ext}"
            res = _download_and_normalize(it, dest, 2048, 93, True)
            if res is None:
                continue
            if res["sha256"] in seen_sha256 or res["url"] in seen_urls:
                res["path"].unlink(missing_ok=True)
                continue
            seen_sha256.add(res["sha256"])
            seen_urls.add(res["url"])
            res["split"] = "real_web_dirty"
            p = res.pop("path")
            res["file"] = str(p.relative_to(corpus_dir))
            dirty_entries.append(res)
        dirty_entries.sort(key=lambda x: x["file"])
        dirty_manifest.write_text(json.dumps(dirty_entries, indent=2))

    # 3. Verify strict disjointness across train / val / test / real_web_dirty
    split_shas: dict[str, set[str]] = {}
    split_urls: dict[str, set[str]] = {}
    for e in clean_entries + dirty_entries:
        sp = e["split"]
        split_shas.setdefault(sp, set()).add(e["sha256"])
        split_urls.setdefault(sp, set()).add(e["url"])
    splits = list(split_shas.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            assert not (split_shas[a] & split_shas[b]), f"SHA256 overlap between {a} and {b}!"
            assert not (split_urls[a] & split_urls[b]), f"URL overlap between {a} and {b}!"

    # 4. Pre-render fixed 16-bit PNG benchmarks
    val_sources = [e for e in clean_entries if e["split"] == "val"]
    test_sources = [e for e in clean_entries if e["split"] == "test"]
    val_records = _render_benchmark_split(corpus_dir, "v5_val_bench", val_tiles, val_sources, seed=seed + 101)
    test_records = _render_benchmark_split(corpus_dir, "v5_test_bench", test_tiles, test_sources, seed=seed + 202)

    # 5. Enforce disk budget <= 3.5 GB
    raw_clean_bytes = dir_size_bytes(raw_clean_dir)
    dirty_bytes = dir_size_bytes(dirty_dir)
    val_bytes = dir_size_bytes(corpus_dir / "v5_val_bench")
    test_bytes = dir_size_bytes(corpus_dir / "v5_test_bench")
    total_bytes = dir_size_bytes(corpus_dir)

    if total_bytes > MAX_TOTAL_BYTES:
        raise RuntimeError(f"testdata/v5_corpus exceeded 3.45 GB cap: {total_bytes / (1024**3):.3f} GB")

    cat_split_counts: dict[str, dict[str, int]] = {}
    for e in clean_entries:
        cat_split_counts.setdefault(e["category"], {})
        cat_split_counts[e["category"]][e["split"]] = cat_split_counts[e["category"]].get(e["split"], 0) + 1

    sources_doc = {
        "corpus_version": "0.5.0",
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 4),
        "sizes_mb": {
            "raw_clean": round(raw_clean_bytes / (1024 ** 2), 2),
            "real_web_dirty": round(dirty_bytes / (1024 ** 2), 2),
            "v5_val_bench": round(val_bytes / (1024 ** 2), 2),
            "v5_test_bench": round(test_bytes / (1024 ** 2), 2),
        },
        "clean_source_count": len(clean_entries),
        "real_web_dirty_count": len(dirty_entries),
        "clean_counts_by_category_split": cat_split_counts,
        "bench_counts": {
            "v5_val_bench": len(val_records),
            "v5_test_bench": len(test_records),
        },
        "buckets": ALL_BENCH_BUCKETS,
        "sources": clean_entries + dirty_entries,
    }
    (corpus_dir / "SOURCES_AND_LICENSES.json").write_text(json.dumps(sources_doc, indent=2))
    print(
        f"v5 Corpus complete at {corpus_dir}:\n"
        f"  total={sources_doc['total_gb']:.3f} GB (cap 3.500 GB) | sizes_mb={sources_doc['sizes_mb']}\n"
        f"  clean={len(clean_entries)} | real_web_dirty={len(dirty_entries)} | "
        f"v5_val_bench={len(val_records)} | v5_test_bench={len(test_records)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DustGone v0.5.0 Corpus Builder")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--target-clean", type=int, default=420)
    parser.add_argument("--target-dirty", type=int, default=60)
    parser.add_argument("--val-tiles", type=int, default=160)
    parser.add_argument("--test-tiles", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_v5_corpus(
        corpus_dir=args.corpus_dir,
        target_clean=args.target_clean,
        target_dirty=args.target_dirty,
        val_tiles=args.val_tiles,
        test_tiles=args.test_tiles,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
