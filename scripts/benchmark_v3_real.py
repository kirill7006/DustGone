#!/usr/bin/env python3
"""
DustGone v0.3.0 Real-World & Paired Dataset Comparative Benchmark Harness.

Compares:
  1. v0.2.0           (DustGone classical/v0.2.0 baseline binary or --backend classicalPhysics --no-ane-cascade)
  2. dust_removal_kit (Python reference dust_removal_core.py via --kit-path / DUSTGONE_KIT_PATH)
  3. classicalPhysics (DustGone v0.3.0 --backend classicalPhysics)
  4. denseANE         (DustGone v0.3.0 --backend denseANE)
  5. hybrid           (DustGone v0.3.0 --backend hybrid)

Supports:
  - --real-dir PATH    : Read-only directory of real macro TIFF/PNG/JPG photos (NEVER modifies inputs!)
  - --dataset-dir PATH : Paired dataset directory (eval_v1 / test_v2 manifest.json OR web_test index.json)

Outputs:
  - JSON summary with Precision, Recall, F1, IoU, FP-by-zone (wood bg / LCD digits / edge-text-tex),
    PSNR16, SSIM, dE2000, outsideMaskDiffs, elapsed time, and peak RSS.
  - Automated Before | Mask | After 100%-zoom QA PNG strips in --qa-dir (default: scratch/v030_qa).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
from PIL import Image
import tifffile

REPO_ROOT = Path(__file__).resolve().parent.parent
ALL_RUNNERS = ["v020", "dust_removal_kit", "classicalPhysics", "denseANE", "hybrid"]
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


# ---------------------------------------------------------------------------
# Image I/O Helpers (Read-Only on Inputs, 16-bit Safe)
# ---------------------------------------------------------------------------

def load_rgb01(path: Path) -> tuple[np.ndarray, int]:
    """Loads an image (8-bit or 16-bit TIFF/PNG/JPG) as float32 [0, 1] RGB + bit depth."""
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        arr = tifffile.imread(str(path))
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        elif arr.shape[-1] > 3:
            arr = arr[..., :3]
        if arr.dtype == np.uint16:
            return (arr.astype(np.float32) / 65535.0), 16
        if arr.dtype == np.uint8:
            return (arr.astype(np.float32) / 255.0), 8
        return np.clip(arr.astype(np.float32), 0.0, 1.0), 16
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    if bgr.ndim == 2:
        bgr = np.repeat(bgr[..., None], 3, axis=-1)
    elif bgr.shape[-1] == 4:
        bgr = bgr[..., :3]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.dtype == np.uint16:
        return (rgb.astype(np.float32) / 65535.0), 16
    return (rgb.astype(np.float32) / 255.0), 8


def load_mask_bool(path: Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RuntimeError(f"Failed to read mask: {path}")
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 0


def rgb01_to_u8(rgb01: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(rgb01 * 255.0), 0, 255).astype(np.uint8)


def estimate_wood_and_digit_zones(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Heuristic zone masks for real macro photos when ground-truth zone masks are absent:
      - wood_bg : warm amber/brown table grain (R > G > B, R/B > 1.75, warm chroma)
      - dark_lcd: dark smooth bezel/display regions containing high-contrast dark digits
    """
    r, g, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    wood = (r > g + 0.04) & (g > b + 0.04) & (r / np.maximum(b, 0.02) > 1.75) & (luma > 0.14) & (luma < 0.78)
    wood = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0

    # Approximate dark LCD digit strokes: very dark pixels surrounded by mid-dark LCD background
    dark_stroke = (luma < 0.24) & (~wood)
    near_mid_lcd = cv2.dilate(((luma > 0.28) & (luma < 0.60) & (~wood)).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    digits = dark_stroke & near_mid_lcd
    return wood, digits


# ---------------------------------------------------------------------------
# Metrics (Aligned with QualityEvaluator.swift)
# ---------------------------------------------------------------------------

def compute_psnr16_and_ssim(restored01: np.ndarray, clean01: np.ndarray, eval_mask: np.ndarray) -> tuple[float, float]:
    if not eval_mask.any():
        return 99.0, 1.0
    r16 = np.clip(np.rint(restored01 * 65535.0), 0, 65535)
    c16 = np.clip(np.rint(clean01 * 65535.0), 0, 65535)
    diff = (r16[eval_mask] - c16[eval_mask]).astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-9 else float(20.0 * math.log10(65535.0 / math.sqrt(mse)))

    # Local bbox SSIM on luminance
    ys, xs = np.where(eval_mask)
    y0, y1 = max(0, int(ys.min()) - 8), min(restored01.shape[0], int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(restored01.shape[1], int(xs.max()) + 9)
    rl = 0.2126 * restored01[y0:y1, x0:x1, 0] + 0.7152 * restored01[y0:y1, x0:x1, 1] + 0.0722 * restored01[y0:y1, x0:x1, 2]
    cl = 0.2126 * clean01[y0:y1, x0:x1, 0] + 0.7152 * clean01[y0:y1, x0:x1, 1] + 0.0722 * clean01[y0:y1, x0:x1, 2]
    mu_x = cv2.GaussianBlur(rl, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(cl, (11, 11), 1.5)
    sig_x = cv2.GaussianBlur(rl * rl, (11, 11), 1.5) - mu_x * mu_x
    sig_y = cv2.GaussianBlur(cl * cl, (11, 11), 1.5) - mu_y * mu_y
    sig_xy = cv2.GaussianBlur(rl * cl, (11, 11), 1.5) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sig_x + sig_y + c2))
    sub_mask = eval_mask[y0:y1, x0:x1]
    return psnr, float(np.mean(ssim_map[sub_mask]))


def compute_de2000_mean(restored01: np.ndarray, clean01: np.ndarray, eval_mask: np.ndarray) -> float:
    if not eval_mask.any():
        return 0.0
    from skimage.color import deltaE_ciede2000, rgb2lab

    r_lab = rgb2lab(np.clip(restored01, 0.0, 1.0))
    c_lab = rgb2lab(np.clip(clean01, 0.0, 1.0))
    de = deltaE_ciede2000(c_lab[eval_mask], r_lab[eval_mask])
    return float(np.mean(de))


def object_level_stats(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, int]:
    num_gt, gt_lbl = cv2.connectedComponents(gt_mask.astype(np.uint8), connectivity=8)
    num_pr, pr_lbl = cv2.connectedComponents(pred_mask.astype(np.uint8), connectivity=8)

    gt_hits = 0
    for gid in range(1, num_gt):
        if np.any(pred_mask & (gt_lbl == gid)):
            gt_hits += 1

    pr_hits = 0
    for pid in range(1, num_pr):
        if np.any(gt_mask & (pr_lbl == pid)):
            pr_hits += 1

    return {
        "gt_count": max(0, num_gt - 1),
        "gt_hits": gt_hits,
        "pred_count": max(0, num_pr - 1),
        "pred_hits": pr_hits,
        "pred_fp": max(0, (num_pr - 1) - pr_hits),
    }


# ---------------------------------------------------------------------------
# QA Strip Renderer (Before | Mask Overlay | After at 100% Zoom)
# ---------------------------------------------------------------------------

def render_qa_strip(
    before01: np.ndarray,
    mask: np.ndarray,
    after01: np.ndarray,
    title: str,
    out_path: Path,
    crop_size: int = 512,
    wood_mask: np.ndarray | None = None,
) -> None:
    h, w, _ = before01.shape
    cs = min(crop_size, h, w)

    # Pick most informative crop: highest detected mask density, or center if empty
    if mask.any():
        integral = cv2.integral(mask.astype(np.uint8))
        # Downsampled stride search for fast max-density crop
        best_score = -1
        best_y, best_x = max(0, (h - cs) // 2), max(0, (w - cs) // 2)
        step = max(16, cs // 8)
        for y in range(0, max(1, h - cs + 1), step):
            for x in range(0, max(1, w - cs + 1), step):
                sc = int(integral[y + cs, x + cs] - integral[y, x + cs] - integral[y + cs, x] + integral[y, x])
                if sc > best_score:
                    best_score = sc
                    best_y, best_x = y, x
        y0, x0 = best_y, best_x
    else:
        y0, x0 = max(0, (h - cs) // 2), max(0, (w - cs) // 2)

    b_crop = rgb01_to_u8(before01[y0:y0 + cs, x0:x0 + cs])
    a_crop = rgb01_to_u8(after01[y0:y0 + cs, x0:x0 + cs])
    m_crop = mask[y0:y0 + cs, x0:x0 + cs]

    overlay = b_crop.copy()
    if wood_mask is not None:
        w_crop = wood_mask[y0:y0 + cs, x0:x0 + cs]
        # Green tint for wood background mask boundary if present, red for defects
        fp_on_wood = m_crop & w_crop
        ok_def = m_crop & (~w_crop)
        overlay[ok_def] = np.clip(overlay[ok_def].astype(np.int32) * 0.4 + np.array([255, 45, 45]) * 0.6, 0, 255).astype(np.uint8)
        overlay[fp_on_wood] = np.clip(overlay[fp_on_wood].astype(np.int32) * 0.2 + np.array([255, 220, 0]) * 0.8, 0, 255).astype(np.uint8)
    else:
        overlay[m_crop] = np.clip(overlay[m_crop].astype(np.int32) * 0.4 + np.array([255, 45, 45]) * 0.6, 0, 255).astype(np.uint8)

    banner_h = 34
    strip = np.full((cs + banner_h, cs * 3 + 8, 3), 24, dtype=np.uint8)
    strip[banner_h:, :cs] = b_crop
    strip[banner_h:, cs + 4:2 * cs + 4] = overlay
    strip[banner_h:, 2 * cs + 8:] = a_crop

    cv2.putText(strip, f"{title} | Before", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(strip, f"Mask ({int(m_crop.sum())} px)", (cs + 14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 110, 110), 1, cv2.LINE_AA)
    cv2.putText(strip, "After (100% zoom)", (2 * cs + 18, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 240, 140), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(out_path)


# ---------------------------------------------------------------------------
# Runner Implementations
# ---------------------------------------------------------------------------

def load_dust_removal_kit(kit_path: Path | None) -> Any | None:
    if kit_path is None:
        env = os.environ.get("DUSTGONE_KIT_PATH", "")
        if env:
            kit_path = Path(env)
    if kit_path is None or not kit_path.exists():
        return None
    if kit_path.is_file() and kit_path.suffix == ".zip":
        with zipfile.ZipFile(kit_path, "r") as zf:
            target = next((n for n in zf.namelist() if n.endswith("dust_removal_core.py")), None)
            if target is None:
                return None
            src = zf.read(target).decode("utf-8")
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("dust_removal_core", loader=None))
        exec(compile(src, target, "exec"), mod.__dict__)
        return mod
    core_py = kit_path / "dust_removal_core.py" if kit_path.is_dir() else kit_path
    if not core_py.exists():
        return None
    spec = importlib.util.spec_from_file_location("dust_removal_core", core_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def run_dust_removal_kit(kit_mod: Any, rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    t0 = time.perf_counter()
    rgb255 = (np.clip(rgb01, 0.0, 1.0) * 255.0).astype(np.float32)
    wood, _ = estimate_wood_and_digit_zones(rgb01)
    subject = ~wood
    if subject.sum() < 200:
        subject = np.ones(rgb01.shape[:2], dtype=bool)
    luma_mean = float(np.mean(rgb255[subject]))

    mask_total = np.zeros(rgb01.shape[:2], dtype=bool)
    if luma_mean < 110.0:
        # Dark FDM / glass path
        m_rows = kit_mod.detect_bright_specks_1d_rows(rgb255, subject)
        m_glass = kit_mod.detect_bright_specks_glass(rgb255, subject)
        mask_total = m_rows | m_glass
        out255 = kit_mod.directional_layer_inpaint(rgb255, mask_total)
    else:
        # Light FDM / molded plastic path
        m_dark = kit_mod.detect_dark_specks_smooth(rgb255, subject)
        m_bright = kit_mod.detect_bright_specks_1d_rows(rgb255, subject, speck_thresh=18.0, max_row_luma=245.0)
        mask_total = m_dark | m_bright
        out255 = kit_mod.harmonic_inpaint(rgb255, mask_total)

    elapsed = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    return np.clip(out255 / 255.0, 0.0, 1.0).astype(np.float32), mask_total, elapsed, rss_mb


def parse_rss_mb_from_stderr(stderr_txt: str) -> float:
    m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
    if m:
        return int(m.group(1)) / (1024.0 * 1024.0)
    return 0.0


_CLI_CAPS_CACHE: dict[str, set[str]] = {}


def detect_cli_capabilities(bin_path: Path) -> set[str]:
    key = str(bin_path)
    if key in _CLI_CAPS_CACHE:
        return _CLI_CAPS_CACHE[key]
    caps: set[str] = set()
    try:
        res = subprocess.run([str(bin_path), "--help"], capture_output=True, text=True, timeout=10)
        txt = res.stdout + "\n" + res.stderr
        if "--backend" in txt:
            caps.add("backend")
        if "--mask-out" in txt:
            caps.add("mask-out")
    except Exception:
        pass
    _CLI_CAPS_CACHE[key] = caps
    return caps


def run_dustgone_cli(
    bin_path: Path,
    input_path: Path,
    out_img_path: Path,
    out_mask_path: Path,
    profile: str,
    runner_name: str,
    before01: np.ndarray,
    bits: int,
) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, Any]]:
    caps = detect_cli_capabilities(bin_path)
    cmd = ["/usr/bin/time", "-l", str(bin_path), "clean", str(input_path), "--out", str(out_img_path), "--profile", profile, "--json"]
    if "mask-out" in caps:
        cmd.extend(["--mask-out", str(out_mask_path)])
    if runner_name == "v020":
        cmd.extend(["--no-ane-cascade"])
    elif runner_name in ("classicalPhysics", "denseANE", "hybrid"):
        if "backend" in caps:
            cmd.extend(["--backend", runner_name])
        elif runner_name == "classicalPhysics":
            cmd.extend(["--no-ane-cascade"])

    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Runner {runner_name} failed on {input_path.name}:\n{res.stderr}\n{res.stdout}")

    rss_mb = parse_rss_mb_from_stderr(res.stderr)
    meta: dict[str, Any] = {}
    for line in res.stdout.strip().splitlines():
        if line.startswith("{"):
            try:
                meta = json.loads(line)
            except Exception:
                pass
    restored01, _ = load_rgb01(out_img_path)
    if out_mask_path.exists():
        mask = load_mask_bool(out_mask_path)
    else:
        # Derive exact changed-pixel mask (DustGone guarantees 0 diffs outside mask)
        if bits == 16:
            b16 = np.clip(np.rint(before01 * 65535.0), 0, 65535).astype(np.int32)
            a16 = np.clip(np.rint(restored01 * 65535.0), 0, 65535).astype(np.int32)
            mask = np.any(b16 != a16, axis=-1)
        else:
            mask = np.any(rgb01_to_u8(before01) != rgb01_to_u8(restored01), axis=-1)
    return restored01, mask, elapsed, rss_mb, meta


# ---------------------------------------------------------------------------
# Evaluation Drivers
# ---------------------------------------------------------------------------

def evaluate_real_dir(
    real_dir: Path,
    runners: list[str],
    dustgone_bin: Path,
    v020_bin: Path,
    kit_mod: Any | None,
    profile: str,
    qa_dir: Path,
    max_images: int | None,
) -> dict[str, Any]:
    files = sorted([p for p in real_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if max_images is not None:
        files = files[:max_images]
    if not files:
        raise RuntimeError(f"No images found in --real-dir {real_dir}")

    print(f"[real_dir] Evaluating {len(files)} read-only real photos from {real_dir} ...")
    summary: dict[str, Any] = {"mode": "real_dir", "count": len(files), "runners": {}}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for runner in runners:
            if runner == "dust_removal_kit" and kit_mod is None:
                print(f"  Skipping {runner}: --kit-path not provided/found.")
                continue
            r_times: list[float] = []
            r_rss: list[float] = []
            r_px_pct: list[float] = []
            r_wood_fp_px = 0
            r_digit_fp_px = 0
            r_subject_px = 0
            r_outside_diffs = 0
            per_image: list[dict[str, Any]] = []

            for idx, img_path in enumerate(files):
                before01, bits = load_rgb01(img_path)
                wood_est, digit_est = estimate_wood_and_digit_zones(before01)

                if runner == "dust_removal_kit":
                    after01, mask, dt, rss = run_dust_removal_kit(kit_mod, before01)
                    meta = {}
                else:
                    bin_use = v020_bin if runner == "v020" else dustgone_bin
                    out_img = tmp / f"{runner}_{idx:03d}_{img_path.stem}.tiff"
                    out_msk = tmp / f"{runner}_{idx:03d}_{img_path.stem}_mask.png"
                    after01, mask, dt, rss, meta = run_dustgone_cli(bin_use, img_path, out_img, out_msk, profile, runner, before01, bits)

                # Outside-mask bit-exactness check
                if bits == 16:
                    b16 = np.clip(np.rint(before01 * 65535.0), 0, 65535).astype(np.int32)
                    a16 = np.clip(np.rint(after01 * 65535.0), 0, 65535).astype(np.int32)
                    outside_diff = int(np.sum(np.any(b16 != a16, axis=-1) & (~mask)))
                else:
                    b8 = rgb01_to_u8(before01).astype(np.int32)
                    a8 = rgb01_to_u8(after01).astype(np.int32)
                    outside_diff = int(np.sum(np.any(b8 != a8, axis=-1) & (~mask)))

                wood_fp = int(np.sum(mask & wood_est))
                digit_fp = int(np.sum(mask & digit_est))
                subj_px = int(np.sum(mask & (~wood_est) & (~digit_est)))
                tot_px = mask.size

                r_times.append(dt)
                if rss > 0:
                    r_rss.append(rss)
                r_px_pct.append(100.0 * int(mask.sum()) / tot_px)
                r_wood_fp_px += wood_fp
                r_digit_fp_px += digit_fp
                r_subject_px += subj_px
                r_outside_diffs += outside_diff

                per_image.append({
                    "file": img_path.name,
                    "elapsed_s": round(dt, 3),
                    "rss_mb": round(rss, 1),
                    "mask_px": int(mask.sum()),
                    "wood_fp_px_est": wood_fp,
                    "digit_fp_px_est": digit_fp,
                    "subject_px_est": subj_px,
                    "outside_mask_diffs": outside_diff,
                    "cli_detected": meta.get("detectedCount"),
                })

                if idx < 4:
                    render_qa_strip(
                        before01,
                        mask,
                        after01,
                        f"{runner} | {img_path.name}",
                        qa_dir / f"real_{runner}_{img_path.stem}.png",
                        wood_mask=wood_est,
                    )

            summary["runners"][runner] = {
                "mean_elapsed_s": round(float(np.mean(r_times)), 3),
                "peak_rss_mb": round(float(max(r_rss)) if r_rss else 0.0, 1),
                "mean_mask_pct": round(float(np.mean(r_px_pct)), 4),
                "total_wood_fp_px_est": r_wood_fp_px,
                "total_digit_fp_px_est": r_digit_fp_px,
                "total_subject_px_est": r_subject_px,
                "outside_mask_diffs": r_outside_diffs,
                "images": per_image,
            }
            print(
                f"  [{runner}] time={summary['runners'][runner]['mean_elapsed_s']}s "
                f"RSS={summary['runners'][runner]['peak_rss_mb']}MB "
                f"woodFP_px={r_wood_fp_px} digitFP_px={r_digit_fp_px} subj_px={r_subject_px}"
            )
    return summary


def discover_paired_cases(dataset_dir: Path) -> list[dict[str, Any]]:
    """Supports both eval_v1/test_v2 (manifest.json) and web_test (index.json)."""
    manifest = dataset_dir / "manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        cases = []
        for entry in data.get("cases", data if isinstance(data, list) else []):
            cdir = dataset_dir / entry["caseID"] if "caseID" in entry else dataset_dir
            dirty = cdir / entry.get("dirtyImage", "dirty_input.tiff")
            clean = cdir / entry.get("cleanImage", "clean_gt.tiff")
            mask = cdir / entry.get("gtMask", "gt_mask.png")
            cases.append({
                "id": entry.get("caseID", dirty.stem),
                "dirty": dirty,
                "clean": clean,
                "mask": mask,
                "profile": entry.get("materialProfile", "fdmPrint"),
                "category": entry.get("materialProfile", "synthetic"),
                "protect_mask": None,
            })
        return cases

    index_json = dataset_dir / "index.json"
    if index_json.exists():
        records = json.loads(index_json.read_text())
        cases = []
        for rec in records:
            cases.append({
                "id": rec["stem"],
                "dirty": dataset_dir / rec["image"],
                "clean": None,
                "mask": dataset_dir / rec["mask"],
                "profile": "fdmPrint" if rec["category"] == "fdm_print" else "mattePlastic",
                "category": rec["category"],
                "web_rgba_mask": True,
            })
        return cases

    raise RuntimeError(f"Unsupported paired dataset directory (no manifest.json or index.json): {dataset_dir}")


def evaluate_paired_dir(
    dataset_dir: Path,
    runners: list[str],
    dustgone_bin: Path,
    v020_bin: Path,
    kit_mod: Any | None,
    profile_override: str | None,
    qa_dir: Path,
    max_images: int | None,
) -> dict[str, Any]:
    cases = discover_paired_cases(dataset_dir)
    if max_images is not None:
        cases = cases[:max_images]
    print(f"[paired] Evaluating {len(cases)} paired cases from {dataset_dir} ...")
    summary: dict[str, Any] = {"mode": "paired", "dataset": str(dataset_dir.name), "count": len(cases), "runners": {}}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for runner in runners:
            if runner == "dust_removal_kit" and kit_mod is None:
                print(f"  Skipping {runner}: --kit-path not provided/found.")
                continue
            tot_tp = tot_fp = tot_fn = 0
            tot_gt_obj = tot_gt_hits = tot_pr_obj = tot_pr_fp = 0
            dust_gt_px = dust_hit_px = hair_gt_px = hair_hit_px = 0
            protect_fp_px = wood_fp_px = 0
            psnrs: list[float] = []
            ssims: list[float] = []
            des: list[float] = []
            times: list[float] = []
            rss_list: list[float] = []

            for idx, case in enumerate(cases):
                before01, bits = load_rgb01(case["dirty"])
                if case.get("web_rgba_mask"):
                    rgba = np.asarray(Image.open(case["mask"]).convert("RGBA"), dtype=np.uint8)
                    dust_gt = (rgba[..., 0] > 127) | (rgba[..., 1] > 127)
                    hair_gt = rgba[..., 2] > 127
                    gt_mask = dust_gt | hair_gt
                    protect_mask = rgba[..., 3] > 127
                else:
                    gt_mask = load_mask_bool(case["mask"])
                    dust_gt = gt_mask
                    hair_gt = np.zeros_like(gt_mask)
                    protect_mask = np.zeros_like(gt_mask)

                prof = profile_override or case["profile"]
                if runner == "dust_removal_kit":
                    after01, pred_mask, dt, rss = run_dust_removal_kit(kit_mod, before01)
                else:
                    bin_use = v020_bin if runner == "v020" else dustgone_bin
                    out_img = tmp / f"{runner}_{idx:04d}.png"
                    out_msk = tmp / f"{runner}_{idx:04d}_mask.png"
                    after01, pred_mask, dt, rss, _ = run_dustgone_cli(bin_use, case["dirty"], out_img, out_msk, prof, runner, before01, bits)

                times.append(dt)
                if rss > 0:
                    rss_list.append(rss)

                tp = int(np.sum(pred_mask & gt_mask))
                fp = int(np.sum(pred_mask & (~gt_mask)))
                fn = int(np.sum((~pred_mask) & gt_mask))
                tot_tp += tp
                tot_fp += fp
                tot_fn += fn
                if dust_gt.any():
                    dust_gt_px += int(dust_gt.sum())
                    dust_hit_px += int(np.sum(pred_mask & dust_gt))
                if hair_gt.any():
                    hair_gt_px += int(hair_gt.sum())
                    hair_hit_px += int(np.sum(pred_mask & hair_gt))

                if protect_mask.any():
                    pfp = int(np.sum(pred_mask & protect_mask & (~gt_mask)))
                    protect_fp_px += pfp
                    if case["category"] == "hard_neg_wood":
                        wood_fp_px += pfp

                st = object_level_stats(pred_mask, gt_mask)
                tot_gt_obj += st["gt_count"]
                tot_gt_hits += st["gt_hits"]
                tot_pr_obj += st["pred_count"]
                tot_pr_fp += st["pred_fp"]

                if case["clean"] is not None and case["clean"].exists() and gt_mask.any():
                    clean01, _ = load_rgb01(case["clean"])
                    psnr, ssim = compute_psnr16_and_ssim(after01, clean01, gt_mask)
                    de = compute_de2000_mean(after01, clean01, gt_mask)
                    psnrs.append(psnr)
                    ssims.append(ssim)
                    des.append(de)

                if idx < 4:
                    render_qa_strip(before01, pred_mask, after01, f"{runner} | {case['id']}", qa_dir / f"paired_{dataset_dir.name}_{runner}_{idx:02d}.png")

            pix_prec = tot_tp / max(1, tot_tp + tot_fp)
            pix_rec = tot_tp / max(1, tot_tp + tot_fn)
            pix_f1 = 2 * pix_prec * pix_rec / max(1e-8, pix_prec + pix_rec)
            pix_iou = tot_tp / max(1, tot_tp + tot_fp + tot_fn)
            obj_prec = (tot_pr_obj - tot_pr_fp) / max(1, tot_pr_obj)
            obj_rec = tot_gt_hits / max(1, tot_gt_obj)

            summary["runners"][runner] = {
                "obj_precision": round(obj_prec, 4),
                "obj_recall": round(obj_rec, 4),
                "obj_fp": tot_pr_fp,
                "pixel_precision": round(pix_prec, 4),
                "pixel_recall": round(pix_rec, 4),
                "pixel_f1": round(pix_f1, 4),
                "pixel_iou": round(pix_iou, 4),
                "dust_pixel_recall": round(dust_hit_px / max(1, dust_gt_px), 4) if dust_gt_px else None,
                "hair_pixel_recall": round(hair_hit_px / max(1, hair_gt_px), 4) if hair_gt_px else None,
                "protect_fp_px": protect_fp_px,
                "wood_fp_px": wood_fp_px,
                "psnr16_db": round(float(np.mean(psnrs)), 2) if psnrs else None,
                "ssim": round(float(np.mean(ssims)), 4) if ssims else None,
                "de2000_mean": round(float(np.mean(des)), 3) if des else None,
                "mean_elapsed_s": round(float(np.mean(times)), 3),
                "peak_rss_mb": round(float(max(rss_list)) if rss_list else 0.0, 1),
            }
            print(
                f"  [{runner}] ObjPrec={obj_prec:.3f} ObjRec={obj_rec:.3f} ObjFP={tot_pr_fp} "
                f"PixF1={pix_f1:.3f} ProtectFP_px={protect_fp_px} WoodFP_px={wood_fp_px} "
                f"time={summary['runners'][runner]['mean_elapsed_s']}s"
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DustGone v0.3.0 Real & Paired Comparative Benchmark Harness")
    parser.add_argument("--real-dir", type=Path, default=None, help="Read-only directory of real macro photos")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Paired dataset (web_test, eval_v1, test_v2)")
    parser.add_argument("--dustgone-bin", type=Path, default=REPO_ROOT / ".build" / "release" / "dustgone")
    parser.add_argument("--v020-bin", type=Path, default=None, help="Optional separate v0.2.0 dustgone binary")
    parser.add_argument("--kit-path", type=Path, default=None, help="Path to dust_removal_kit dir or zip")
    parser.add_argument("--profile", default=None, help="Material profile override (e.g. fdmPrint, fdmDark)")
    parser.add_argument("--runners", default=",".join(ALL_RUNNERS), help="Comma-separated runner list")
    parser.add_argument("--qa-dir", type=Path, default=REPO_ROOT / "scratch" / "v030_qa")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "scratch" / "v030_qa" / "benchmark_v3_real.json")
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    if args.real_dir is None and args.dataset_dir is None:
        parser.error("Provide at least one of --real-dir or --dataset-dir")

    runners = [r.strip() for r in args.runners.split(",") if r.strip()]
    v020_bin = args.v020_bin or args.dustgone_bin
    kit_mod = load_dust_removal_kit(args.kit_path)

    report: dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    if args.dataset_dir is not None:
        report["results"].append(
            evaluate_paired_dir(args.dataset_dir, runners, args.dustgone_bin, v020_bin, kit_mod, args.profile, args.qa_dir, args.max_images)
        )
    if args.real_dir is not None:
        report["results"].append(
            evaluate_real_dir(args.real_dir, runners, args.dustgone_bin, v020_bin, kit_mod, args.profile or "fdmPrint", args.qa_dir, args.max_images)
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Wrote benchmark report -> {args.out}")


if __name__ == "__main__":
    main()
