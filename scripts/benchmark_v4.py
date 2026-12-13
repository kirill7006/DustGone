#!/usr/bin/env python3
"""
DustGone v0.4.0 Comparative Benchmark Harness (v0.3.0 vs v0.4.0).

Compares:
  - v0.3.0 baseline binary (build/v0.3.0-backup/DustGone.app/Contents/Helpers/dustgone)
  - v0.4.0 runners:
      * v040_classical          (--backend classicalPhysics)
      * v040_denseANE           (--backend denseANE)
      * v040_hybrid             (--backend hybrid, PatchMatch v2 / directional)
      * v040_hybrid_microinpaint(--backend hybrid --allow-micro-inpaint, MicroInpaintANE)

Across datasets (all passed via CLI args, read-only on inputs):
  - --real-dev-dir      (real_fdm_dev)
  - --real-holdout-dir  (real_fdm_holdout)
  - --multimat-dir      (v4_test_multimat: per-material 8 buckets + defocused breakdown)
  - --eval-v1-dir       (eval_v1)
  - --test-v2-dir       (test_v2)

Outputs:
  - Structured JSON report with overall + per-material + defocused breakdowns.
  - 100%-zoom 4-panel PNG strips: Before | v0.3.0 Mask | v0.4.0 Mask | v0.4.0 After
    (plus PatchMatch v2 vs MicroInpaintANE strips when both are run).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
from PIL import Image
import tifffile

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
DEFAULT_RUNNERS = [
    "v030_hybrid",
    "v040_classical",
    "v040_denseANE",
    "v040_hybrid",
    "v040_hybrid_microinpaint",
]


# ---------------------------------------------------------------------------
# Read-Only 16-bit Safe Image I/O
# ---------------------------------------------------------------------------

def load_rgb01(path: Path) -> tuple[np.ndarray, int]:
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        try:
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
        except Exception:
            pass  # Fallback to cv2.imread for LZW/PackBits TIFFs without imagecodecs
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
    r, g, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    wood = (r > g + 0.04) & (g > b + 0.04) & (r / np.maximum(b, 0.02) > 1.75) & (luma > 0.14) & (luma < 0.78)
    wood = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0

    dark_stroke = (luma < 0.24) & (~wood)
    near_mid_lcd = cv2.dilate(((luma > 0.28) & (luma < 0.60) & (~wood)).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    digits = dark_stroke & near_mid_lcd
    return wood, digits


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_psnr16_and_ssim(restored01: np.ndarray, clean01: np.ndarray, eval_mask: np.ndarray) -> tuple[float, float]:
    if not eval_mask.any():
        return 99.0, 1.0
    r16 = np.clip(np.rint(restored01 * 65535.0), 0, 65535)
    c16 = np.clip(np.rint(clean01 * 65535.0), 0, 65535)
    diff = (r16[eval_mask] - c16[eval_mask]).astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-9 else float(20.0 * math.log10(65535.0 / math.sqrt(mse)))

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
    return psnr, float(np.mean(ssim_map[eval_mask[y0:y1, x0:x1]]))


def compute_de2000_mean(restored01: np.ndarray, clean01: np.ndarray, eval_mask: np.ndarray) -> float:
    if not eval_mask.any():
        return 0.0
    from skimage.color import deltaE_ciede2000, rgb2lab
    r_lab = rgb2lab(np.clip(restored01, 0.0, 1.0))
    c_lab = rgb2lab(np.clip(clean01, 0.0, 1.0))
    return float(np.mean(deltaE_ciede2000(c_lab[eval_mask], r_lab[eval_mask])))


def object_level_stats(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, int]:
    num_gt, gt_lbl = cv2.connectedComponents(gt_mask.astype(np.uint8), connectivity=8)
    num_pr, pr_lbl = cv2.connectedComponents(pred_mask.astype(np.uint8), connectivity=8)

    gt_hits = sum(1 for gid in range(1, num_gt) if np.any(pred_mask & (gt_lbl == gid)))
    pr_hits = sum(1 for pid in range(1, num_pr) if np.any(gt_mask & (pr_lbl == pid)))
    return {
        "gt_count": max(0, num_gt - 1),
        "gt_hits": gt_hits,
        "pred_count": max(0, num_pr - 1),
        "pred_hits": pr_hits,
        "pred_fp": max(0, (num_pr - 1) - pr_hits),
    }


def compute_outside_diffs(before01: np.ndarray, after01: np.ndarray, mask: np.ndarray, bits: int) -> int:
    if bits == 16:
        b16 = np.clip(np.rint(before01 * 65535.0), 0, 65535).astype(np.int32)
        a16 = np.clip(np.rint(after01 * 65535.0), 0, 65535).astype(np.int32)
        return int(np.sum(np.any(b16 != a16, axis=-1) & (~mask)))
    b8 = rgb01_to_u8(before01).astype(np.int32)
    a8 = rgb01_to_u8(after01).astype(np.int32)
    return int(np.sum(np.any(b8 != a8, axis=-1) & (~mask)))


# ---------------------------------------------------------------------------
# 100%-Zoom QA Strip Renderers
# ---------------------------------------------------------------------------

def _pick_informative_crop_origin(mask: np.ndarray, h: int, w: int, cs: int) -> tuple[int, int]:
    if mask.any():
        integral = cv2.integral(mask.astype(np.uint8))
        best_score = -1
        best_y, best_x = max(0, (h - cs) // 2), max(0, (w - cs) // 2)
        step = max(16, cs // 8)
        for y in range(0, max(1, h - cs + 1), step):
            for x in range(0, max(1, w - cs + 1), step):
                sc = int(integral[y + cs, x + cs] - integral[y, x + cs] - integral[y + cs, x] + integral[y, x])
                if sc > best_score:
                    best_score = sc
                    best_y, best_x = y, x
        return best_y, best_x
    return max(0, (h - cs) // 2), max(0, (w - cs) // 2)


def _overlay_mask(crop_u8: np.ndarray, mask_crop: np.ndarray, wood_crop: np.ndarray | None) -> np.ndarray:
    out = crop_u8.copy()
    if wood_crop is not None:
        fp_wood = mask_crop & wood_crop
        ok_def = mask_crop & (~wood_crop)
        out[ok_def] = np.clip(out[ok_def].astype(np.int32) * 0.4 + np.array([255, 45, 45]) * 0.6, 0, 255).astype(np.uint8)
        out[fp_wood] = np.clip(out[fp_wood].astype(np.int32) * 0.2 + np.array([255, 220, 0]) * 0.8, 0, 255).astype(np.uint8)
    else:
        out[mask_crop] = np.clip(out[mask_crop].astype(np.int32) * 0.4 + np.array([255, 45, 45]) * 0.6, 0, 255).astype(np.uint8)
    return out


def render_v030_vs_v040_strip(
    before01: np.ndarray,
    v030_mask: np.ndarray,
    v040_mask: np.ndarray,
    v040_after01: np.ndarray,
    title: str,
    out_path: Path,
    crop_size: int = 512,
    wood_mask: np.ndarray | None = None,
) -> None:
    """Renders 100%-zoom 4-panel strip: Before | v0.3.0 Mask | v0.4.0 Mask | v0.4.0 After."""
    h, w, _ = before01.shape
    cs = min(crop_size, h, w)
    union_mask = v030_mask | v040_mask
    y0, x0 = _pick_informative_crop_origin(union_mask, h, w, cs)

    b_c = rgb01_to_u8(before01[y0:y0 + cs, x0:x0 + cs])
    a_c = rgb01_to_u8(v040_after01[y0:y0 + cs, x0:x0 + cs])
    m3_c = v030_mask[y0:y0 + cs, x0:x0 + cs]
    m4_c = v040_mask[y0:y0 + cs, x0:x0 + cs]
    w_c = wood_mask[y0:y0 + cs, x0:x0 + cs] if wood_mask is not None else None

    ov3 = _overlay_mask(b_c, m3_c, w_c)
    ov4 = _overlay_mask(b_c, m4_c, w_c)

    banner_h = 34
    gap = 4
    strip = np.full((cs + banner_h, cs * 4 + gap * 3, 3), 24, dtype=np.uint8)
    strip[banner_h:, :cs] = b_c
    strip[banner_h:, cs + gap:2 * cs + gap] = ov3
    strip[banner_h:, 2 * (cs + gap):3 * cs + 2 * gap] = ov4
    strip[banner_h:, 3 * (cs + gap):] = a_c

    cv2.putText(strip, f"{title} | Before", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(strip, f"v0.3.0 Mask ({int(m3_c.sum())}px)", (cs + gap + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 165, 95), 1, cv2.LINE_AA)
    cv2.putText(strip, f"v0.4.0 Mask ({int(m4_c.sum())}px)", (2 * (cs + gap) + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 100, 100), 1, cv2.LINE_AA)
    cv2.putText(strip, "v0.4.0 After (100%)", (3 * (cs + gap) + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 240, 140), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(out_path)


def render_restorer_compare_strip(
    before01: np.ndarray,
    mask: np.ndarray,
    patchmatch_after01: np.ndarray,
    micro_after01: np.ndarray,
    title: str,
    out_path: Path,
    crop_size: int = 512,
) -> None:
    """Renders 100%-zoom PatchMatch v2 vs MicroInpaintANE comparison strip."""
    h, w, _ = before01.shape
    cs = min(crop_size, h, w)
    y0, x0 = _pick_informative_crop_origin(mask, h, w, cs)

    b_c = rgb01_to_u8(before01[y0:y0 + cs, x0:x0 + cs])
    m_c = mask[y0:y0 + cs, x0:x0 + cs]
    ov = _overlay_mask(b_c, m_c, None)
    pm_c = rgb01_to_u8(patchmatch_after01[y0:y0 + cs, x0:x0 + cs])
    mi_c = rgb01_to_u8(micro_after01[y0:y0 + cs, x0:x0 + cs])

    banner_h = 34
    gap = 4
    strip = np.full((cs + banner_h, cs * 4 + gap * 3, 3), 24, dtype=np.uint8)
    strip[banner_h:, :cs] = b_c
    strip[banner_h:, cs + gap:2 * cs + gap] = ov
    strip[banner_h:, 2 * (cs + gap):3 * cs + 2 * gap] = pm_c
    strip[banner_h:, 3 * (cs + gap):] = mi_c

    cv2.putText(strip, f"{title} | Before", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(strip, f"Mask ({int(m_c.sum())}px)", (cs + gap + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 110, 110), 1, cv2.LINE_AA)
    cv2.putText(strip, "PatchMatch v2", (2 * (cs + gap) + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 240, 140), 1, cv2.LINE_AA)
    cv2.putText(strip, "MicroInpaintANE", (3 * (cs + gap) + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (130, 200, 255), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(out_path)


# ---------------------------------------------------------------------------
# CLI Runner Execution
# ---------------------------------------------------------------------------

def parse_rss_mb_from_stderr(stderr_txt: str) -> float:
    m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
    return (int(m.group(1)) / (1024.0 * 1024.0)) if m else 0.0


_CLI_CAPS_CACHE: dict[str, set[str]] = {}


def detect_cli_capabilities(bin_path: Path) -> set[str]:
    key = str(bin_path)
    if key in _CLI_CAPS_CACHE:
        return _CLI_CAPS_CACHE[key]
    caps: set[str] = set()
    try:
        res = subprocess.run([str(bin_path), "--help"], capture_output=True, text=True, timeout=10)
        txt = res.stdout + "\n" + res.stderr
        for flag in ("backend", "mask-out", "allow-micro-inpaint", "algorithm"):
            if f"--{flag}" in txt:
                caps.add(flag)
    except Exception:
        pass
    _CLI_CAPS_CACHE[key] = caps
    return caps


def run_dustgone_runner(
    runner_name: str,
    v030_bin: Path,
    v040_bin: Path,
    v030_model_path: Path | None,
    input_path: Path,
    out_img_path: Path,
    out_mask_path: Path,
    profile: str,
    before01: np.ndarray,
    bits: int,
) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, Any]]:
    eff_profile = profile
    if runner_name == "v030_hybrid" and profile == "autoMaterial":
        eff_profile = "mattePlastic"

    bin_path = v030_bin if runner_name == "v030_hybrid" else v040_bin
    caps = detect_cli_capabilities(bin_path)
    cmd = ["/usr/bin/time", "-l", str(bin_path), "clean", str(input_path), "--out", str(out_img_path), "--profile", eff_profile, "--json"]
    if "mask-out" in caps:
        cmd.extend(["--mask-out", str(out_mask_path)])

    backend_map = {
        "v030_hybrid": "hybrid",
        "v040_classical": "classicalPhysics",
        "v040_denseANE": "denseANE",
        "v040_hybrid": "hybrid",
        "v040_hybrid_microinpaint": "hybrid",
    }
    backend = backend_map[runner_name]
    if "backend" in caps:
        cmd.extend(["--backend", backend])
    elif backend == "classicalPhysics":
        cmd.extend(["--no-ane-cascade"])

    if runner_name == "v040_hybrid_microinpaint" and "allow-micro-inpaint" in caps:
        cmd.append("--allow-micro-inpaint")

    env = os.environ.copy()
    if runner_name == "v030_hybrid" and v030_model_path is not None:
        env["DUSTGONE_SEG_ANE_PATH"] = str(v030_model_path)

    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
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
        if bits == 16:
            b16 = np.clip(np.rint(before01 * 65535.0), 0, 65535).astype(np.int32)
            a16 = np.clip(np.rint(restored01 * 65535.0), 0, 65535).astype(np.int32)
            mask = np.any(b16 != a16, axis=-1)
        else:
            mask = np.any(rgb01_to_u8(before01) != rgb01_to_u8(restored01), axis=-1)
    return restored01, mask, elapsed, rss_mb, meta


# ---------------------------------------------------------------------------
# Dataset Evaluators
# ---------------------------------------------------------------------------

def evaluate_real_split(
    split_name: str,
    real_dir: Path,
    allow_files: list[str],
    runners: list[str],
    v030_bin: Path,
    v040_bin: Path,
    v030_model_path: Path | None,
    profile: str,
    qa_dir: Path,
) -> dict[str, Any]:
    if allow_files:
        files = sorted([real_dir / fn for fn in allow_files if (real_dir / fn).is_file()])
    else:
        files = sorted([p for p in real_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if not files:
        raise RuntimeError(f"No images found for {split_name} in {real_dir}")

    print(f"[{split_name}] Evaluating {len(files)} real photos from {real_dir} ...", flush=True)
    summary: dict[str, Any] = {"mode": "real", "split": split_name, "count": len(files), "runners": {}}

    qa_cache: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {p.stem: {} for p in files}
    before_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for runner in runners:
            r_times, r_rss, r_pct = [], [], []
            wood_fp_tot = digit_fp_tot = subj_tot = out_diff_tot = 0
            per_image = []

            for idx, img_path in enumerate(files):
                before01, bits = load_rgb01(img_path)
                wood_est, digit_est = estimate_wood_and_digit_zones(before01)
                if img_path.stem not in before_cache:
                    before_cache[img_path.stem] = (before01, wood_est)

                out_img = tmp / f"{runner}_{idx:03d}.tiff"
                out_msk = tmp / f"{runner}_{idx:03d}_mask.png"
                after01, mask, dt, rss, meta = run_dustgone_runner(
                    runner, v030_bin, v040_bin, v030_model_path, img_path, out_img, out_msk, profile, before01, bits
                )

                if runner in ("v030_hybrid", "v040_hybrid", "v040_denseANE", "v040_classical", "v040_hybrid_microinpaint"):
                    qa_cache[img_path.stem][runner] = (mask, after01)

                out_diff = compute_outside_diffs(before01, after01, mask, bits)
                wood_fp = int(np.sum(mask & wood_est))
                digit_fp = int(np.sum(mask & digit_est))
                subj_px = int(np.sum(mask & (~wood_est) & (~digit_est)))

                r_times.append(dt)
                if rss > 0:
                    r_rss.append(rss)
                r_pct.append(100.0 * int(mask.sum()) / mask.size)
                wood_fp_tot += wood_fp
                digit_fp_tot += digit_fp
                subj_tot += subj_px
                out_diff_tot += out_diff

                per_image.append({
                    "file": img_path.name,
                    "elapsed_s": round(dt, 3),
                    "rss_mb": round(rss, 1),
                    "mask_px": int(mask.sum()),
                    "wood_fp_px_est": wood_fp,
                    "digit_fp_px_est": digit_fp,
                    "subject_px_est": subj_px,
                    "outside_mask_diffs": out_diff,
                    "cli_detected": meta.get("detectedCount"),
                })

            summary["runners"][runner] = {
                "mean_elapsed_s": round(float(np.mean(r_times)), 3),
                "peak_rss_mb": round(float(max(r_rss)) if r_rss else 0.0, 1),
                "mean_mask_pct": round(float(np.mean(r_pct)), 4),
                "total_wood_fp_px_est": wood_fp_tot,
                "total_digit_fp_px_est": digit_fp_tot,
                "total_subject_px_est": subj_tot,
                "outside_mask_diffs": out_diff_tot,
                "images": per_image,
            }
            print(
                f"  [{runner}] time={summary['runners'][runner]['mean_elapsed_s']}s "
                f"RSS={summary['runners'][runner]['peak_rss_mb']}MB "
                f"woodFP_px={wood_fp_tot} digitFP_px={digit_fp_tot} subj_px={subj_tot}",
                flush=True,
            )

    # Render Before | v0.3.0 Mask | v0.4.0 Mask | v0.4.0 After strips
    for stem, rmap in qa_cache.items():
        b01, wood_est = before_cache[stem]
        v4_key = next((k for k in ("v040_hybrid", "v040_denseANE", "v040_classical", "v040_hybrid_microinpaint") if k in rmap), None)
        if "v030_hybrid" in rmap and v4_key is not None:
            m3, _ = rmap["v030_hybrid"]
            m4, a4 = rmap[v4_key]
            render_v030_vs_v040_strip(
                b01, m3, m4, a4, f"{split_name} | {stem}", qa_dir / f"{split_name}_v030_vs_v040_{stem}.png", wood_mask=wood_est
            )
        if "v040_hybrid" in rmap and "v040_hybrid_microinpaint" in rmap:
            m4, pm_a = rmap["v040_hybrid"]
            _, mi_a = rmap["v040_hybrid_microinpaint"]
            render_restorer_compare_strip(
                b01, m4, pm_a, mi_a, f"{split_name} | {stem}", qa_dir / f"{split_name}_patchmatch_vs_microinpaint_{stem}.png"
            )
    return summary


def discover_paired_cases(dataset_dir: Path) -> list[dict[str, Any]]:
    for mf_name in ("manifest.json", "dataset_manifest.json"):
        mf = dataset_dir / mf_name
        if mf.exists():
            data = json.loads(mf.read_text())
            entries = data.get("cases", data.get("samples", data if isinstance(data, list) else []))
            surface_to_profile = {
                "anodizedMetal": "metal",
                "darkGlass": "glassDisplay",
            }
            cases = []
            for e in entries:
                cid = e.get("caseID") or e.get("sampleId")
                cdir = (dataset_dir / cid) if cid else dataset_dir
                dirty = cdir / (e.get("dirtyImage") or e.get("dirtyInputPath") or "dirty_input.tiff")
                clean = cdir / (e.get("cleanImage") or e.get("cleanGTPath") or "clean_gt.tiff")
                mask = cdir / (e.get("gtMask") or e.get("gtMaskPath") or "gt_mask.png")
                raw_prof = e.get("materialProfile") or e.get("surface") or "fdmPrint"
                prof = surface_to_profile.get(raw_prof, raw_prof)
                cases.append({
                    "id": cid or dirty.stem,
                    "dirty": dirty,
                    "clean": clean,
                    "mask": mask,
                    "profile": prof,
                    "bucket": raw_prof,
                    "v4_rgba_mask": False,
                })
            return cases

    index_json = dataset_dir / "index.json"
    if index_json.exists():
        records = json.loads(index_json.read_text())
        cases = []
        prof_map = {
            "fdm_print": "fdmPrint",
            "glossy_plastic": "glossyPlastic",
            "matte_plastic": "mattePlastic",
            "metal": "brushedMetal",
            "dark_glass_lcd": "glassDisplay",
            "fabric_leather_ceramic": "complexTexture",
            "hard_neg_wood": "complexTexture",
            "hard_neg_fillets_text_bokeh": "mattePlastic",
            "defocused": "autoMaterial",
        }
        for rec in records:
            bucket = rec.get("bucket") or rec.get("category", "matte_plastic")
            cases.append({
                "id": rec["stem"],
                "dirty": dataset_dir / rec["image"],
                "clean": None,
                "mask": dataset_dir / rec["mask"],
                "profile": prof_map.get(bucket, "autoMaterial"),
                "bucket": bucket,
                "v4_rgba_mask": True,
            })
        return cases

    raise RuntimeError(f"Unsupported paired dataset directory: {dataset_dir}")


def _aggregate_bucket_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    gt_obj = sum(r["gt_count"] for r in records)
    gt_hits = sum(r["gt_hits"] for r in records)
    pr_obj = sum(r["pred_count"] for r in records)
    pr_fp = sum(r["pred_fp"] for r in records)
    dust_gt = sum(r["dust_gt"] for r in records)
    dust_hit = sum(r["dust_hit"] for r in records)
    hair_gt = sum(r["hair_gt"] for r in records)
    hair_hit = sum(r["hair_hit"] for r in records)
    prot_fp = sum(r["protect_fp"] for r in records)
    psnrs = [r["psnr"] for r in records if r["psnr"] is not None]
    ssims = [r["ssim"] for r in records if r["ssim"] is not None]
    des = [r["de2000"] for r in records if r["de2000"] is not None]

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    iou = tp / max(1, tp + fp + fn)
    return {
        "count": len(records),
        "obj_precision": round((pr_obj - pr_fp) / max(1, pr_obj), 4),
        "obj_recall": round(gt_hits / max(1, gt_obj), 4),
        "obj_fp": pr_fp,
        "pixel_precision": round(prec, 4),
        "pixel_recall": round(rec, 4),
        "pixel_f1": round(f1, 4),
        "pixel_iou": round(iou, 4),
        "dust_pixel_recall": round(dust_hit / max(1, dust_gt), 4) if dust_gt else None,
        "hair_pixel_recall": round(hair_hit / max(1, hair_gt), 4) if hair_gt else None,
        "protect_fp_px": prot_fp,
        "psnr16_db": round(float(np.mean(psnrs)), 2) if psnrs else None,
        "ssim": round(float(np.mean(ssims)), 4) if ssims else None,
        "de2000_mean": round(float(np.mean(des)), 3) if des else None,
    }


def evaluate_paired_split(
    split_name: str,
    dataset_dir: Path,
    runners: list[str],
    v030_bin: Path,
    v040_bin: Path,
    v030_model_path: Path | None,
    profile_override: str | None,
    qa_dir: Path,
    max_images: int | None,
) -> dict[str, Any]:
    cases = discover_paired_cases(dataset_dir)
    if max_images is not None:
        cases = cases[:max_images]
    print(f"[{split_name}] Evaluating {len(cases)} paired cases from {dataset_dir} ...", flush=True)
    summary: dict[str, Any] = {"mode": "paired", "split": split_name, "count": len(cases), "runners": {}}

    # Keep first sample per bucket for v0.3.0 vs v0.4.0 visual QA strips
    qa_selected: dict[str, dict[str, Any]] = {}
    seen_buckets: set[str] = set()
    for c in cases:
        if c["bucket"] not in seen_buckets:
            seen_buckets.add(c["bucket"])
            qa_selected[c["id"]] = {"case": c, "results": {}}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for runner in runners:
            per_case_records: list[dict[str, Any]] = []
            by_bucket: dict[str, list[dict[str, Any]]] = {}
            times: list[float] = []
            rss_list: list[float] = []
            out_diffs_total = 0

            for idx, case in enumerate(cases):
                before01, bits = load_rgb01(case["dirty"])
                if case.get("v4_rgba_mask"):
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
                out_img = tmp / f"{runner}_{idx:04d}.png"
                out_msk = tmp / f"{runner}_{idx:04d}_mask.png"
                after01, pred_mask, dt, rss, _ = run_dustgone_runner(
                    runner, v030_bin, v040_bin, v030_model_path, case["dirty"], out_img, out_msk, prof, before01, bits
                )

                if case["id"] in qa_selected and runner in ("v030_hybrid", "v040_hybrid", "v040_denseANE", "v040_classical", "v040_hybrid_microinpaint"):
                    qa_selected[case["id"]]["before"] = before01
                    qa_selected[case["id"]]["results"][runner] = (pred_mask, after01)

                times.append(dt)
                if rss > 0:
                    rss_list.append(rss)
                out_diffs_total += compute_outside_diffs(before01, after01, pred_mask, bits)

                st = object_level_stats(pred_mask, gt_mask)
                psnr = ssim = de = None
                if case["clean"] is not None and case["clean"].exists() and gt_mask.any():
                    clean01, _ = load_rgb01(case["clean"])
                    psnr, ssim = compute_psnr16_and_ssim(after01, clean01, gt_mask)
                    de = compute_de2000_mean(after01, clean01, gt_mask)

                rec = {
                    "tp": int(np.sum(pred_mask & gt_mask)),
                    "fp": int(np.sum(pred_mask & (~gt_mask))),
                    "fn": int(np.sum((~pred_mask) & gt_mask)),
                    "dust_gt": int(dust_gt.sum()),
                    "dust_hit": int(np.sum(pred_mask & dust_gt)),
                    "hair_gt": int(hair_gt.sum()),
                    "hair_hit": int(np.sum(pred_mask & hair_gt)),
                    "protect_fp": int(np.sum(pred_mask & protect_mask & (~gt_mask))) if protect_mask.any() else 0,
                    "psnr": psnr,
                    "ssim": ssim,
                    "de2000": de,
                    **st,
                }
                per_case_records.append(rec)
                by_bucket.setdefault(case["bucket"], []).append(rec)

            overall = _aggregate_bucket_metrics(per_case_records)
            overall["mean_elapsed_s"] = round(float(np.mean(times)), 3)
            overall["peak_rss_mb"] = round(float(max(rss_list)) if rss_list else 0.0, 1)
            overall["outside_mask_diffs"] = out_diffs_total
            overall["by_bucket"] = {b: _aggregate_bucket_metrics(recs) for b, recs in sorted(by_bucket.items())}
            summary["runners"][runner] = overall
            print(
                f"  [{runner}] ObjPrec={overall['obj_precision']:.3f} ObjRec={overall['obj_recall']:.3f} "
                f"ObjFP={overall['obj_fp']} PixF1={overall['pixel_f1']:.3f} "
                f"ProtectFP_px={overall['protect_fp_px']} time={overall['mean_elapsed_s']}s",
                flush=True,
            )

    for cid, payload in qa_selected.items():
        rmap = payload["results"]
        if "before" not in payload:
            continue
        b01 = payload["before"]
        bucket = payload["case"]["bucket"]
        v4_key = next((k for k in ("v040_hybrid", "v040_denseANE", "v040_classical", "v040_hybrid_microinpaint") if k in rmap), None)
        if "v030_hybrid" in rmap and v4_key is not None:
            m3, _ = rmap["v030_hybrid"]
            m4, a4 = rmap[v4_key]
            render_v030_vs_v040_strip(
                b01, m3, m4, a4, f"{split_name} [{bucket}] | {cid}", qa_dir / f"{split_name}_{bucket}_v030_vs_v040.png"
            )
        if "v040_hybrid" in rmap and "v040_hybrid_microinpaint" in rmap:
            m4, pm_a = rmap["v040_hybrid"]
            _, mi_a = rmap["v040_hybrid_microinpaint"]
            render_restorer_compare_strip(
                b01, m4, pm_a, mi_a, f"{split_name} [{bucket}] | {cid}", qa_dir / f"{split_name}_{bucket}_patchmatch_vs_microinpaint.png"
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DustGone v0.4.0 Comparative Benchmark Harness (v0.3.0 vs v0.4.0)")
    parser.add_argument("--v030-bin", type=Path, default=REPO_ROOT / "build" / "v0.3.0-backup" / "DustGone.app" / "Contents" / "Helpers" / "dustgone")
    parser.add_argument("--v040-bin", type=Path, default=REPO_ROOT / "build" / "Release" / "DustGone.app" / "Contents" / "Helpers" / "dustgone")
    parser.add_argument("--v030-model-path", type=Path, default=None, help="Optional DustSegANE v1 model path for v0.3.0 runner")
    parser.add_argument("--real-dev-dir", type=Path, default=None)
    parser.add_argument("--real-dev-files", default="")
    parser.add_argument("--real-holdout-dir", type=Path, default=None)
    parser.add_argument("--real-holdout-files", default="")
    parser.add_argument("--multimat-dir", type=Path, default=None)
    parser.add_argument("--eval-v1-dir", type=Path, default=None)
    parser.add_argument("--test-v2-dir", type=Path, default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--runners", default=",".join(DEFAULT_RUNNERS))
    parser.add_argument("--qa-dir", type=Path, default=REPO_ROOT / "scratch" / "v040_qa")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    if not any([args.real_dev_dir, args.real_holdout_dir, args.multimat_dir, args.eval_v1_dir, args.test_v2_dir]):
        parser.error("Provide at least one dataset directory (--real-dev-dir, --real-holdout-dir, --multimat-dir, --eval-v1-dir, --test-v2-dir)")

    v040_bin = args.v040_bin
    if not v040_bin.exists():
        fallback = REPO_ROOT / ".build" / "release" / "dustgone"
        if fallback.exists():
            v040_bin = fallback

    runners = [r.strip() for r in args.runners.split(",") if r.strip()]
    if "v030_hybrid" in runners and not args.v030_bin.exists():
        print(f"WARNING: v0.3.0 binary not found at {args.v030_bin}; skipping v030_hybrid.")
        runners = [r for r in runners if r != "v030_hybrid"]

    v030_model_path = args.v030_model_path
    if v030_model_path is None:
        bundled_v030_model = args.v030_bin.parent.parent / "Resources" / "DustSegANE.mlmodelc"
        if bundled_v030_model.exists():
            v030_model_path = bundled_v030_model

    out_path = args.out or (args.qa_dir / "benchmark_v4_report.json")
    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "v030_bin": str(args.v030_bin),
        "v030_model": str(v030_model_path) if v030_model_path else None,
        "v040_bin": str(v040_bin),
        "runners": runners,
        "results": [],
    }

    if args.real_dev_dir is not None:
        allow = [s.strip() for s in args.real_dev_files.split(",") if s.strip()]
        report["results"].append(
            evaluate_real_split("real_fdm_dev", args.real_dev_dir, allow, runners, args.v030_bin, v040_bin, v030_model_path, args.profile or "fdmPrint", args.qa_dir)
        )
    if args.real_holdout_dir is not None:
        allow = [s.strip() for s in args.real_holdout_files.split(",") if s.strip()]
        report["results"].append(
            evaluate_real_split("real_fdm_holdout", args.real_holdout_dir, allow, runners, args.v030_bin, v040_bin, v030_model_path, args.profile or "fdmPrint", args.qa_dir)
        )
    if args.multimat_dir is not None:
        report["results"].append(
            evaluate_paired_split("v4_test_multimat", args.multimat_dir, runners, args.v030_bin, v040_bin, v030_model_path, args.profile, args.qa_dir, args.max_images)
        )
    if args.eval_v1_dir is not None:
        report["results"].append(
            evaluate_paired_split("eval_v1", args.eval_v1_dir, runners, args.v030_bin, v040_bin, v030_model_path, args.profile, args.qa_dir, args.max_images)
        )
    if args.test_v2_dir is not None:
        report["results"].append(
            evaluate_paired_split("test_v2", args.test_v2_dir, runners, args.v030_bin, v040_bin, v030_model_path, args.profile, args.qa_dir, args.max_images)
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote benchmark report -> {out_path}")


if __name__ == "__main__":
    main()
