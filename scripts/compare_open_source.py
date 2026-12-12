#!/usr/bin/env python3
"""
DustGone v0.2.0 Head-to-Head Open-Source Baseline Comparison Harness.

Evaluates open-source dust/inpainting baselines on any paired dataset directory
(e.g., eval_v1, test_v2) or real-world image directory (e.g., real_test) using
metrics aligned with DustGoneCore/QualityEvaluator.swift:

  Detection:
    objectPrecision, objectRecall, objectF1, dustRecall, hairRecall,
    pixelPrecision, pixelRecall, pixelF1, pixelIoU,
    fpOverlappingEdgeShield, fpOverlappingTextShield,
    fpOverlappingTextureShield, fpOverlappingAnyShield

  Restoration (strictly inside evaluation mask):
    psnr16, ssim, mae, rmse, deltaE2000_mean, deltaE2000_p95,
    sharpnessRatio, seamJumpRatio, outsideMaskDiffs, unique16Levels

  Performance:
    elapsedSeconds, peakRSS_MB

Runners:
  - pristine_bright: Exact ishaanpilar/pristine detect.py + clean.py (polarity="bright")
  - pristine_both:   Exact ishaanpilar/pristine detect.py + clean.py (polarity="both")
  - opencv_telea:    cv2.inpaint(..., INPAINT_TELEA) per-ROI in uint8 (oracle & auto masks)
  - opencv_ns:       cv2.inpaint(..., INPAINT_NS) per-ROI in uint8 (oracle & auto masks)
  - skimage_biharmonic: skimage.restoration.inpaint_biharmonic in Float32 (oracle & auto masks)
  - big_lama_uint8:  IOPaint-style uint8 512x512 crop round-trip (CoreML or PyTorch MPS/CPU)
  - big_lama_fp32:   Direct Float32 512x512 crop (CoreML LaMaFP32.mlmodelc or PyTorch MPS/CPU)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import tifffile
except ImportError:  # pragma: no cover
    tifffile = None

try:
    from scipy.ndimage import uniform_filter
except ImportError:  # pragma: no cover
    uniform_filter = None

try:
    from skimage.restoration import inpaint_biharmonic as _skimage_inpaint_biharmonic
except ImportError:  # pragma: no cover
    _skimage_inpaint_biharmonic = None

try:
    import coremltools as ct
except ImportError:  # pragma: no cover
    ct = None

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


LAMA_CROP_SIZE = 512
ALL_BASELINES = [
    "pristine_bright",
    "pristine_both",
    "opencv_telea",
    "opencv_ns",
    "skimage_biharmonic",
    "big_lama_uint8",
    "big_lama_fp32",
]


# ---------------------------------------------------------------------------
# Color Science & Quality Metrics (matching QualityEvaluator.swift)
# ---------------------------------------------------------------------------

_COLORSPACE_MATRICES_TO_XYZ = {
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
    "proPhotoRGB": np.array(
        [
            [0.7976749, 0.1351917, 0.0313534],
            [0.2880402, 0.7118741, 0.0000857],
            [0.0000000, 0.0000000, 0.8252100],
        ],
        dtype=np.float64,
    ),
}


def get_peak_rss_mb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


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
    mat = _COLORSPACE_MATRICES_TO_XYZ.get(color_space, _COLORSPACE_MATRICES_TO_XYZ["sRGB"])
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


def _box_filter_2d(img: np.ndarray, size: int = 7) -> np.ndarray:
    if uniform_filter is not None:
        return uniform_filter(img, size=size, mode="nearest")
    if cv2 is not None:
        return cv2.blur(img.astype(np.float64), (size, size), borderType=cv2.BORDER_REPLICATE)
    raise RuntimeError("Either scipy or opencv-python is required for box filtering")


def _rgb_to_luma(rgb_f64: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb_f64[..., 0] + 0.7152 * rgb_f64[..., 1] + 0.0722 * rgb_f64[..., 2]


def compute_protection_shields(img_u16: np.ndarray) -> dict[str, np.ndarray]:
    """Compute Python proxy protection shields matching ProtectionMaps.swift concepts."""
    if cv2 is None:
        h, w = img_u16.shape[:2]
        empty = np.zeros((h, w), dtype=bool)
        return {"edge": empty, "text": empty, "texture": empty}

    rgb_f32 = img_u16.astype(np.float32) / 65535.0
    luma = (0.2126 * rgb_f32[..., 0] + 0.7152 * rgb_f32[..., 1] + 0.0722 * rgb_f32[..., 2]).astype(np.float32)

    # 1. Edge shield: coarse-scale (sigma=3.5) Scharr gradient magnitude
    blur = cv2.GaussianBlur(luma, (0, 0), 3.5)
    gx_e = cv2.Scharr(blur, cv2.CV_32F, 1, 0) / 16.0
    gy_e = cv2.Scharr(blur, cv2.CV_32F, 0, 1) / 16.0
    emag = np.hypot(gx_e, gy_e)
    edge_shield = emag > 0.035
    edge_shield = cv2.dilate(edge_shield.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    # 2. Text / Logo shield: 61x61 stroke density
    gx_t = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy_t = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    tmag = np.hypot(gx_t, gy_t)
    stroke_bin = (tmag > 0.08).astype(np.float32)
    density = cv2.blur(stroke_bin, (61, 61))
    text_shield = cv2.dilate((density > 0.085).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0

    # 3. Coherent anisotropic texture shield (structure tensor coherence)
    jxx = cv2.GaussianBlur(gx_t * gx_t, (0, 0), 3.0)
    jyy = cv2.GaussianBlur(gy_t * gy_t, (0, 0), 3.0)
    jxy = cv2.GaussianBlur(gx_t * gy_t, (0, 0), 3.0)
    diff = jxx - jyy
    rad = np.hypot(diff, 2.0 * jxy)
    l_plus = 0.5 * (jxx + jyy + rad)
    l_minus = 0.5 * (jxx + jyy - rad)
    denom = l_plus + l_minus + 1e-6
    coherence = np.square((l_plus - l_minus) / denom)
    texture_shield = (coherence > 0.45) & (l_plus > 0.0015)

    return {
        "edge": edge_shield,
        "text": text_shield,
        "texture": texture_shield,
    }


def _connected_components_list(mask_bool: np.ndarray) -> list[tuple[np.ndarray, int, int, int, int, int]]:
    """Return [(local_mask, x, y, w, h, area)] using 8-connectivity."""
    if cv2 is not None:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), 8)
        comps = []
        for i in range(1, n):
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            local = lab[y : y + h, x : x + w] == i
            comps.append((local, x, y, w, h, area))
        return comps

    from scipy.ndimage import label, find_objects
    labeled, n = label(mask_bool, structure=np.ones((3, 3), dtype=int))
    slices = find_objects(labeled)
    comps = []
    for i, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        local = labeled[y0:y1, x0:x1] == i
        area = int(local.sum())
        comps.append((local, x0, y0, x1 - x0, y1 - y0, area))
    return comps


def evaluate_detection(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    gt_defects: list[dict[str, Any]],
    shields: dict[str, np.ndarray],
    object_overlap_threshold: float = 0.15,
) -> dict[str, Any]:
    pred_b = pred_mask.astype(bool)
    gt_b = gt_mask.astype(bool)

    px_tp = int(np.sum(pred_b & gt_b))
    px_fp = int(np.sum(pred_b & ~gt_b))
    px_fn = int(np.sum(~pred_b & gt_b))

    px_prec = 1.0 if (px_tp + px_fp) == 0 else px_tp / (px_tp + px_fp)
    px_rec = 1.0 if (px_tp + px_fn) == 0 else px_tp / (px_tp + px_fn)
    px_f1 = 0.0 if (px_prec + px_rec) == 0.0 else 2.0 * px_prec * px_rec / (px_prec + px_rec)
    px_iou = 1.0 if (px_tp + px_fp + px_fn) == 0 else px_tp / (px_tp + px_fp + px_fn)

    # GT object recall breakdown
    gt_matched = 0
    total_dust = 0
    matched_dust = 0
    total_hair = 0
    matched_hair = 0

    if gt_defects:
        for d in gt_defects:
            bb = d["bbox"]
            x0, y0 = int(bb["x"]), int(bb["y"])
            x1, y1 = min(gt_b.shape[1], x0 + int(bb["width"])), min(gt_b.shape[0], y0 + int(bb["height"]))
            gt_sub = gt_b[y0:y1, x0:x1]
            pred_sub = pred_b[y0:y1, x0:x1]
            gt_area = int(np.sum(gt_sub))
            overlap = int(np.sum(gt_sub & pred_sub))
            matched = gt_area > 0 and ((overlap / gt_area) >= object_overlap_threshold or overlap >= min(gt_area, 3))
            if matched:
                gt_matched += 1
            dtype = d.get("type", "brightDust")
            if dtype in ("brightDust", "darkDust"):
                total_dust += 1
                if matched:
                    matched_dust += 1
            elif dtype == "hairOrLint":
                total_hair += 1
                if matched:
                    matched_hair += 1
        gt_total = len(gt_defects)
    else:
        gt_comps = _connected_components_list(gt_b)
        gt_total = len(gt_comps)
        for local, x0, y0, w, h, area in gt_comps:
            pred_sub = pred_b[y0 : y0 + h, x0 : x0 + w]
            overlap = int(np.sum(local & pred_sub))
            matched = area > 0 and ((overlap / area) >= object_overlap_threshold or overlap >= min(area, 3))
            if matched:
                gt_matched += 1
            aspect = max(w, h) / max(1, min(w, h))
            if aspect >= 3.2:
                total_hair += 1
                if matched:
                    matched_hair += 1
            else:
                total_dust += 1
                if matched:
                    matched_dust += 1

    # Predicted object precision & shield FP breakdown
    pred_comps = _connected_components_list(pred_b)
    pred_tp = 0
    obj_fp = 0
    fp_edge = 0
    fp_text = 0
    fp_tex = 0
    fp_any = 0

    edge_s = shields["edge"]
    text_s = shields["text"]
    tex_s = shields["texture"]

    for local, x0, y0, w, h, area in pred_comps:
        gt_sub = gt_b[y0 : y0 + h, x0 : x0 + w]
        overlap_gt = int(np.sum(local & gt_sub))
        ratio = overlap_gt / max(1, area)
        if overlap_gt > 0 and (ratio >= 0.05 or overlap_gt >= 2):
            pred_tp += 1
        else:
            obj_fp += 1
            ov_e = bool(np.any(local & edge_s[y0 : y0 + h, x0 : x0 + w]))
            ov_t = bool(np.any(local & text_s[y0 : y0 + h, x0 : x0 + w]))
            ov_x = bool(np.any(local & tex_s[y0 : y0 + h, x0 : x0 + w]))
            if ov_e:
                fp_edge += 1
            if ov_t:
                fp_text += 1
            if ov_x:
                fp_tex += 1
            if ov_e or ov_t or ov_x:
                fp_any += 1

    obj_prec = 1.0 if (pred_tp + obj_fp) == 0 else pred_tp / (pred_tp + obj_fp)
    obj_rec = 1.0 if gt_total == 0 else gt_matched / gt_total
    obj_f1 = 0.0 if (obj_prec + obj_rec) == 0.0 else 2.0 * obj_prec * obj_rec / (obj_prec + obj_rec)

    return {
        "pixelTP": px_tp,
        "pixelFP": px_fp,
        "pixelFN": px_fn,
        "pixelPrecision": px_prec,
        "pixelRecall": px_rec,
        "pixelF1": px_f1,
        "pixelIoU": px_iou,
        "objectTP": gt_matched,
        "objectFP": obj_fp,
        "objectFN": max(0, gt_total - gt_matched),
        "objectPrecision": obj_prec,
        "objectRecall": obj_rec,
        "objectF1": obj_f1,
        "totalDust": total_dust,
        "matchedDust": matched_dust,
        "dustRecall": 1.0 if total_dust == 0 else matched_dust / total_dust,
        "totalHair": total_hair,
        "matchedHair": matched_hair,
        "hairRecall": 1.0 if total_hair == 0 else matched_hair / total_hair,
        "fpOverlappingEdgeShield": fp_edge,
        "fpOverlappingTextShield": fp_text,
        "fpOverlappingTextureShield": fp_tex,
        "fpOverlappingAnyShield": fp_any,
    }


def evaluate_restoration(
    dirty_u16: np.ndarray,
    restored_u16: np.ndarray,
    clean_gt_u16: np.ndarray,
    eval_mask: np.ndarray,
    changed_mask: np.ndarray | None,
    color_space: str = "sRGB",
) -> dict[str, Any]:
    mask_b = eval_mask.astype(bool)
    inv_mask = mask_b if changed_mask is None else changed_mask.astype(bool)

    outside_diffs = int(np.sum(np.any(restored_u16[~inv_mask] != dirty_u16[~inv_mask], axis=-1)))

    # Unique 16-bit quantization levels inside mask (and on whole image if no mask pixels)
    if np.any(mask_b):
        unique_levels = int(len(np.unique(restored_u16[mask_b])))
        unique_levels_gt = int(len(np.unique(clean_gt_u16[mask_b])))
    else:
        unique_levels = int(len(np.unique(restored_u16)))
        unique_levels_gt = int(len(np.unique(clean_gt_u16)))

    n_pix = int(np.sum(mask_b))
    if n_pix == 0:
        return {
            "evaluatedPixels": 0,
            "psnr16": 120.0,
            "ssim": 1.0,
            "mae": 0.0,
            "rmse": 0.0,
            "deltaE2000_mean": 0.0,
            "deltaE2000_p95": 0.0,
            "sharpnessRatio": 1.0,
            "seamJumpRatio": 1.0,
            "outsideMaskDiffs": outside_diffs,
            "unique16Levels": unique_levels,
            "unique16LevelsGT": unique_levels_gt,
        }

    r_masked = restored_u16[mask_b].astype(np.float64)
    g_masked = clean_gt_u16[mask_b].astype(np.float64)
    diff16 = r_masked - g_masked
    mae16 = float(np.mean(np.abs(diff16)))
    mse16 = float(np.mean(diff16 * diff16))
    rmse16 = math.sqrt(mse16)
    mae_norm = mae16 / 65535.0
    rmse_norm = rmse16 / 65535.0
    psnr16 = 120.0 if mse16 <= 0.0 else 10.0 * math.log10((65535.0 * 65535.0) / mse16)

    de_stats = compute_ciede2000_stats(r_masked / 65535.0, g_masked / 65535.0, color_space=color_space)

    # Local 7x7 luma SSIM, Laplacian sharpness ratio, and boundary seam jump ratio
    r_luma = _rgb_to_luma(restored_u16.astype(np.float64) / 65535.0)
    g_luma = _rgb_to_luma(clean_gt_u16.astype(np.float64) / 65535.0)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_r = _box_filter_2d(r_luma, 7)
    mu_g = _box_filter_2d(g_luma, 7)
    var_r = np.maximum(0.0, _box_filter_2d(r_luma * r_luma, 7) - mu_r * mu_r)
    var_g = np.maximum(0.0, _box_filter_2d(g_luma * g_luma, 7) - mu_g * mu_g)
    cov_rg = _box_filter_2d(r_luma * g_luma, 7) - mu_r * mu_g
    ssim_map = ((2.0 * mu_r * mu_g + c1) * (2.0 * cov_rg + c2)) / (
        (mu_r * mu_r + mu_g * mu_g + c1) * (var_r + var_g + c2)
    )
    ssim_val = float(np.mean(ssim_map[mask_b]))

    # 4-neighbor Laplacian inside mask
    def _laplacian(luma: np.ndarray) -> np.ndarray:
        p = np.pad(luma, 1, mode="edge")
        return 4.0 * p[1:-1, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:] - p[:-2, 1:-1] - p[2:, 1:-1]

    lap_r = _laplacian(r_luma)[mask_b]
    lap_g = _laplacian(g_luma)[mask_b]
    var_lap_r = float(np.var(lap_r))
    var_lap_g = float(np.var(lap_g))
    if var_lap_g < 1e-10:
        sharpness_ratio = 1.0 if var_lap_r < 1e-10 else max(0.0, 1.0 - min(1.0, math.sqrt(var_lap_r) * 10.0))
    else:
        sharpness_ratio = var_lap_r / var_lap_g

    # Boundary seam jump ratio across 4-neighbor in-mask / out-of-mask edges
    step_r_sum = 0.0
    step_g_sum = 0.0
    seam_cnt = 0
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        h, w = mask_b.shape
        y0 = max(0, -dy)
        y1 = min(h, h - dy)
        x0 = max(0, -dx)
        x1 = min(w, w - dx)
        m_in = mask_b[y0:y1, x0:x1]
        m_out = ~mask_b[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        edges = m_in & m_out
        if np.any(edges):
            sr = np.abs(r_luma[y0:y1, x0:x1][edges] - r_luma[y0 + dy : y1 + dy, x0 + dx : x1 + dx][edges])
            sg = np.abs(g_luma[y0:y1, x0:x1][edges] - g_luma[y0 + dy : y1 + dy, x0 + dx : x1 + dx][edges])
            step_r_sum += float(np.sum(sr))
            step_g_sum += float(np.sum(sg))
            seam_cnt += int(np.sum(edges))

    if seam_cnt > 0:
        seam_jump_ratio = ((step_r_sum / seam_cnt) + 1e-4) / ((step_g_sum / seam_cnt) + 1e-4)
    else:
        seam_jump_ratio = 1.0

    return {
        "evaluatedPixels": n_pix,
        "psnr16": psnr16,
        "ssim": ssim_val,
        "mae": mae_norm,
        "rmse": rmse_norm,
        "deltaE2000_mean": de_stats["mean"],
        "deltaE2000_p95": de_stats["p95"],
        "sharpnessRatio": sharpness_ratio,
        "seamJumpRatio": seam_jump_ratio,
        "outsideMaskDiffs": outside_diffs,
        "unique16Levels": unique_levels,
        "unique16LevelsGT": unique_levels_gt,
    }


# ---------------------------------------------------------------------------
# Image Loading / Dataset Discovery
# ---------------------------------------------------------------------------

def load_image_uint16_rgb(path: Path) -> tuple[np.ndarray, int]:
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff") and tifffile is not None:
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


def load_mask_bool(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff") and tifffile is not None:
        arr = tifffile.imread(str(path))
    else:
        arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr > 0


@dataclass
class EvalSample:
    sample_id: str
    dirty_path: Path
    clean_path: Path | None
    gt_mask_path: Path | None
    color_space: str
    surface: str
    defects: list[dict[str, Any]]


def parse_real_split_files(sources_md: Path, split_name: str) -> set[str] | None:
    if not sources_md.exists():
        return None
    selected: set[str] = set()
    for line in sources_md.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip().strip("`") for c in line.split("|")[1:-1]]
        if len(cols) >= 2 and cols[1] == split_name:
            selected.add(cols[0])
    return selected if selected else None


def discover_dataset(dataset_dir: Path, limit: int | None = None, real_split: str | None = None) -> list[EvalSample]:
    index_json = dataset_dir / "dataset_manifest.json"
    single_json = dataset_dir / "manifest.json"
    samples: list[EvalSample] = []

    if index_json.exists():
        data = json.loads(index_json.read_text(encoding="utf-8"))
        for item in data.get("samples", []):
            sdir = dataset_dir / item["sampleId"]
            dirty_p = sdir / item["dirtyInputPath"]
            clean_p = sdir / item["cleanGTPath"]
            mask_p = sdir / item["gtMaskPath"]
            samples.append(
                EvalSample(
                    sample_id=item["sampleId"],
                    dirty_path=dirty_p,
                    clean_path=clean_p if clean_p.exists() else None,
                    gt_mask_path=mask_p if mask_p.exists() else None,
                    color_space=item.get("colorSpace", "sRGB"),
                    surface=item.get("surface", "mattePlastic"),
                    defects=item.get("defects", []),
                )
            )
    elif single_json.exists():
        item = json.loads(single_json.read_text(encoding="utf-8"))
        dirty_p = dataset_dir / item["dirtyInputPath"]
        clean_p = dataset_dir / item["cleanGTPath"]
        mask_p = dataset_dir / item["gtMaskPath"]
        samples.append(
            EvalSample(
                sample_id=item["sampleId"],
                dirty_path=dirty_p,
                clean_path=clean_p if clean_p.exists() else None,
                gt_mask_path=mask_p if mask_p.exists() else None,
                color_space=item.get("colorSpace", "sRGB"),
                surface=item.get("surface", "mattePlastic"),
                defects=item.get("defects", []),
            )
        )
    else:
        allowed_names: set[str] | None = None
        if real_split:
            candidates_md = [
                dataset_dir.parent / "SOURCES_AND_LICENSES.md",
                dataset_dir / "SOURCES_AND_LICENSES.md",
            ]
            for md in candidates_md:
                allowed_names = parse_real_split_files(md, real_split)
                if allowed_names is not None:
                    break
        exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
        for p in sorted(dataset_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            if allowed_names is not None and p.name not in allowed_names:
                continue
            samples.append(
                EvalSample(
                    sample_id=p.stem,
                    dirty_path=p,
                    clean_path=None,
                    gt_mask_path=None,
                    color_space="sRGB",
                    surface="unknown",
                    defects=[],
                )
            )

    if limit is not None:
        samples = samples[:limit]
    return samples


# ---------------------------------------------------------------------------
# Baseline 1 & 2: Exact ishaanpilar/pristine (detect.py + clean.py)
# ---------------------------------------------------------------------------

def _pristine_normalize_robust(x: np.ndarray, pct: float = 99.0) -> np.ndarray:
    ref = float(np.percentile(x, pct))
    if ref <= 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip(x / ref, 0.0, 1.0).astype(np.float32)


def pristine_dirt_mask(
    bgr_u8: np.ndarray,
    scales: tuple[int, ...] = (21, 41, 81, 141, 241),
    threshold: float = 2.6,
    polarity: str = "bright",
    min_area: int = 8,
    max_area: int = 40000,
    floor: float = 5.0,
    local: int = 151,
    grow: int = 5,
    edge_guard: float = 0.0,
    edge_radius: int = 9,
    max_aspect: float = 3.0,
    thin_px: float = 10.0,
    protect: float = 0.30,
    protect_window: int = 61,
    protect_overlap: float = 0.30,
) -> np.ndarray:
    """Exact port of ishaanpilar/pristine detect.dirt_mask with clean.py default args."""
    if cv2 is None:
        raise RuntimeError("opencv-python (cv2) is required for pristine baseline")

    g = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    responses = []
    for k in scales:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k) | 1, int(k) | 1))
        if polarity in ("bright", "both"):
            responses.append(cv2.morphologyEx(g, cv2.MORPH_TOPHAT, se))
        if polarity in ("dark", "both"):
            responses.append(cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se))
    resp = np.max(responses, axis=0)

    ksz = (int(local) | 1, int(local) | 1)
    mu = cv2.blur(resp, ksz)
    var = cv2.blur(resp * resp, ksz) - mu * mu
    sd = np.sqrt(np.maximum(var, 0.0))
    score = (resp - mu) / (sd + 1e-3)

    m = ((score > threshold) & (resp > floor)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    if edge_guard > 0:
        blur = cv2.GaussianBlur(g, (0, 0), 4.0)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=5)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=5)
        emag = cv2.magnitude(gx, gy)
        ref = float(np.percentile(emag, 99.0))
        if ref > 1e-6:
            strong = (emag / ref > edge_guard).astype(np.uint8)
            r = int(edge_radius) | 1
            strong = cv2.dilate(strong, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
            m = (m & (1 - strong)).astype(np.uint8)

    dense = None
    if protect > 0:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        e = _pristine_normalize_robust(cv2.magnitude(gx, gy))
        k = int(protect_window) | 1
        density = cv2.blur(e, (k, k))
        dense = (density > protect).astype(np.uint8)
        dense = cv2.dilate(dense, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (min_area <= area <= max_area):
            continue
        if dense is not None:
            comp = lab == i
            if float(dense[comp].mean()) > protect_overlap:
                continue
        if max_aspect > 0:
            top = int(stats[i, cv2.CC_STAT_TOP])
            left = int(stats[i, cv2.CC_STAT_LEFT])
            hh = int(stats[i, cv2.CC_STAT_HEIGHT])
            ww = int(stats[i, cv2.CC_STAT_WIDTH])
            ys, xs = np.nonzero(lab[top : top + hh, left : left + ww] == i)
            if len(xs) >= 5:
                (_, _), (rw, rh), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.int32))
                short, long_ = min(rw, rh), max(rw, rh)
                if short > 1e-3 and long_ / short > max_aspect and short <= thin_px:
                    continue
        keep[lab == i] = 1

    if grow > 0:
        keep = cv2.dilate(keep, np.ones((int(grow) | 1, int(grow) | 1), np.uint8))
    return keep


def _pristine_donor_texture(hf: np.ndarray, m: np.ndarray, dy: int, dx: int) -> np.ndarray:
    best = None
    best_bad = None
    for oy, ox in ((dy, 0), (-dy, 0), (0, dx), (0, -dx)):
        cand = np.roll(hf, (oy, ox), axis=(0, 1))
        bad = np.roll(m, (oy, ox), axis=(0, 1)) > 0.5
        if best is None:
            best, best_bad = cand.copy(), bad.copy()
            continue
        take = best_bad & ~bad
        if take.any():
            best[take] = cand[take]
            best_bad &= ~take
    return best if best is not None else np.zeros_like(hf)


def pristine_repair(
    bgr_u8: np.ndarray,
    mask: np.ndarray,
    radius: int = 5,
    method: str = "telea",
    texture: float = 0.85,
    grain: float = 0.4,
    feather: float = 2.0,
    sigma: float = 3.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact port of ishaanpilar/pristine clean.repair."""
    out = bgr_u8.copy()
    rng = np.random.default_rng(seed)
    flags = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    H, W = mask.shape[:2]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    changed_mask = np.zeros((H, W), dtype=bool)

    for i in range(1, n):
        x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        pad = int(radius * 3 + max(w, h) * 0.6 + 8)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)

        crop = out[y0:y1, x0:x1]
        m = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        if m.sum() == 0:
            continue

        base = cv2.inpaint(crop, m, radius, flags).astype(np.float32)

        a = m.astype(np.float32)
        if feather > 0:
            a = cv2.GaussianBlur(a, (0, 0), feather)
        a = np.clip(a, 0, 1)[..., None]

        if texture > 0:
            cf = crop.astype(np.float32)
            hf = cf - cv2.GaussianBlur(cf, (0, 0), sigma)
            dy = min(max(h + pad // 2, 6), max(1, (y1 - y0) // 2))
            dx = min(max(w + pad // 2, 6), max(1, (x1 - x0) // 2))
            base = base + _pristine_donor_texture(hf, m.astype(np.float32), dy, dx) * texture

        if grain > 0:
            clean = a[..., 0] < 0.05
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
            ghf = g - cv2.GaussianBlur(g, (0, 0), 1.0)
            s = float(ghf[clean].std()) if int(clean.sum()) > 200 else float(ghf.std())
            base = base + rng.normal(0.0, s, base.shape).astype(np.float32) * a * grain

        merged = crop.astype(np.float32) * (1 - a) + base * a
        out[y0:y1, x0:x1] = np.clip(merged, 0, 255).astype(np.uint8)
        changed_mask[y0:y1, x0:x1] |= a[..., 0] > 0.05

    return out, changed_mask


def run_pristine(dirty_u16: np.ndarray, polarity: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Follow clean.py: quantize 16-bit input to uint8 BGR, detect & repair, rescale back to uint16
    rgb8 = np.round(dirty_u16.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
    bgr8 = rgb8[:, :, ::-1]
    mask = pristine_dirt_mask(bgr8, polarity=polarity)
    out_bgr8, changed_mask = pristine_repair(bgr8, mask)
    out_rgb8 = out_bgr8[:, :, ::-1]
    out_u16 = np.round(out_rgb8.astype(np.float32) / 255.0 * 65535.0).astype(np.uint16)
    return out_u16, mask > 0, changed_mask


# ---------------------------------------------------------------------------
# Baselines 3-5: OpenCV Telea / NS and scikit-image Biharmonic
# ---------------------------------------------------------------------------

def run_opencv_inpaint(dirty_u16: np.ndarray, mask_bool: np.ndarray, method: str, radius: int = 5) -> tuple[np.ndarray, np.ndarray]:
    if cv2 is None:
        raise RuntimeError("opencv-python (cv2) is required for opencv_telea/opencv_ns")
    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    out_u16 = dirty_u16.copy()
    mask_u8 = mask_bool.astype(np.uint8)
    H, W = mask_u8.shape
    comps = _connected_components_list(mask_bool)
    for local, x, y, w, h, _ in comps:
        pad = max(16, radius * 3 + 8)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        crop16 = out_u16[y0:y1, x0:x1]
        crop8 = np.round(crop16.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
        m_crop = mask_u8[y0:y1, x0:x1]
        res8 = cv2.inpaint(crop8[:, :, ::-1], m_crop, radius, flag)[:, :, ::-1]
        res16 = np.round(res8.astype(np.float32) / 255.0 * 65535.0).astype(np.uint16)
        mb = m_crop > 0
        out_u16[y0:y1, x0:x1][mb] = res16[mb]
    return out_u16, mask_bool


def run_skimage_biharmonic(dirty_u16: np.ndarray, mask_bool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if _skimage_inpaint_biharmonic is None:
        raise RuntimeError("scikit-image is required for skimage_biharmonic")
    out_u16 = dirty_u16.copy()
    H, W = mask_bool.shape
    comps = _connected_components_list(mask_bool)
    for local, x, y, w, h, _ in comps:
        pad = min(48, max(20, max(w, h) // 2 + 12))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        crop_f32 = out_u16[y0:y1, x0:x1].astype(np.float32) / 65535.0
        m_crop = mask_bool[y0:y1, x0:x1]
        restored_f32 = _skimage_inpaint_biharmonic(crop_f32, m_crop, channel_axis=-1)
        res16 = np.round(np.clip(restored_f32, 0.0, 1.0) * 65535.0).astype(np.uint16)
        out_u16[y0:y1, x0:x1][m_crop] = res16[m_crop]
    return out_u16, mask_bool


# ---------------------------------------------------------------------------
# Baselines 6-7: Big-LaMa uint8 (IOPaint-style) & Float32 (CoreML / MPS)
# ---------------------------------------------------------------------------

class LaMaRunner:
    def __init__(self, coreml_path: Path, pt_path: Path):
        self.coreml_path = coreml_path
        self.pt_path = pt_path
        self._backend: str | None = None
        self._mlmodel = None
        self._torch_model = None
        self._device = None

    def _ensure_loaded(self) -> str:
        if self._backend is not None:
            return self._backend
        if ct is not None and self.coreml_path.exists():
            self._mlmodel = ct.models.CompiledMLModel(str(self.coreml_path), compute_units=ct.ComputeUnit.ALL)
            self._backend = "coreml_fp32"
            return self._backend
        if torch is not None and self.pt_path.exists():
            self._device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
            self._torch_model = torch.jit.load(str(self.pt_path), map_location="cpu").eval().to(self._device)
            self._backend = f"torch_{self._device.type}"
            return self._backend
        raise RuntimeError(
            f"No LaMa model available (checked CoreML '{self.coreml_path}' and TorchScript '{self.pt_path}')"
        )

    def _predict_512(self, img_f32: np.ndarray, mask_f32: np.ndarray) -> np.ndarray:
        backend = self._ensure_loaded()
        inp_img = np.transpose(img_f32, (2, 0, 1))[None, ...].astype(np.float32)
        inp_mask = mask_f32[None, None, ...].astype(np.float32)
        if backend == "coreml_fp32":
            res = self._mlmodel.predict({"image": inp_img, "mask": inp_mask})
            out = next(iter(res.values()))[0]
            return np.clip(np.transpose(out, (1, 2, 0)), 0.0, 1.0).astype(np.float32)
        with torch.no_grad():
            t_img = torch.from_numpy(inp_img).to(self._device)
            t_mask = torch.from_numpy(inp_mask).to(self._device)
            out = self._torch_model(t_img, t_mask)[0].detach().cpu().numpy()
        return np.clip(np.transpose(out, (1, 2, 0)), 0.0, 1.0).astype(np.float32)

    def run(self, dirty_u16: np.ndarray, mask_bool: np.ndarray, uint8_mode: bool) -> tuple[np.ndarray, np.ndarray]:
        out_u16 = dirty_u16.copy()
        H, W = mask_bool.shape
        comps = _connected_components_list(mask_bool)
        if not comps:
            return out_u16, mask_bool

        # Group nearby components into 512x512 crops iteratively
        remaining = np.copy(mask_bool)
        while np.any(remaining):
            ys, xs = np.where(remaining)
            cy, cx = int(ys[0]), int(xs[0])
            y0 = max(0, min(H - LAMA_CROP_SIZE, cy - LAMA_CROP_SIZE // 2)) if H >= LAMA_CROP_SIZE else 0
            y1 = min(H, y0 + LAMA_CROP_SIZE)
            x0 = max(0, min(W - LAMA_CROP_SIZE, cx - LAMA_CROP_SIZE // 2)) if W >= LAMA_CROP_SIZE else 0
            x1 = min(W, x0 + LAMA_CROP_SIZE)

            sub_img16 = out_u16[y0:y1, x0:x1]
            sub_mask = remaining[y0:y1, x0:x1]

            pad_h = LAMA_CROP_SIZE - sub_img16.shape[0]
            pad_w = LAMA_CROP_SIZE - sub_img16.shape[1]
            if uint8_mode:
                sub_f32 = np.round(sub_img16.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8).astype(np.float32) / 255.0
            else:
                sub_f32 = sub_img16.astype(np.float32) / 65535.0
            m_f32 = sub_mask.astype(np.float32)

            if pad_h > 0 or pad_w > 0:
                sub_f32 = np.pad(sub_f32, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                m_f32 = np.pad(m_f32, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)

            pred_f32 = self._predict_512(sub_f32, m_f32)[: y1 - y0, : x1 - x0, :]
            if uint8_mode:
                pred8 = np.round(np.clip(pred_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
                pred16 = np.round(pred8.astype(np.float32) / 255.0 * 65535.0).astype(np.uint16)
            else:
                pred16 = np.round(np.clip(pred_f32, 0.0, 1.0) * 65535.0).astype(np.uint16)

            out_u16[y0:y1, x0:x1][sub_mask] = pred16[sub_mask]
            remaining[y0:y1, x0:x1] = False

        return out_u16, mask_bool


# ---------------------------------------------------------------------------
# Auto-Mask Providers for Restoration Baselines
# ---------------------------------------------------------------------------

def get_auto_mask(
    sample: EvalSample,
    dirty_u16: np.ndarray,
    source: str,
    dustgone_bin: Path | None,
    tmp_dir: Path,
) -> np.ndarray:
    if source == "dustgone" and dustgone_bin is not None and dustgone_bin.exists():
        mask_out = tmp_dir / f"{sample.sample_id}_dg_mask.png"
        profile = sample.surface if sample.surface != "unknown" else "mattePlastic"
        if profile == "anodizedMetal":
            profile = "metal"
        cmd = [str(dustgone_bin), "mask", str(sample.dirty_path), "--profile", profile, "--out", str(mask_out)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        m = load_mask_bool(mask_out)
        mask_out.unlink(missing_ok=True)
        return m

    rgb8 = np.round(dirty_u16.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)
    return pristine_dirt_mask(rgb8[:, :, ::-1], polarity="both") > 0


# ---------------------------------------------------------------------------
# Aggregation & CLI
# ---------------------------------------------------------------------------

def aggregate_reports(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(records))
    has_det = any("detection" in r for r in records)
    has_rest = any("restoration" in r for r in records)

    agg: dict[str, Any] = {
        "sampleCount": len(records),
        "elapsedSeconds": round(sum(r["elapsedSeconds"] for r in records), 4),
        "meanSecondsPerImage": round(sum(r["elapsedSeconds"] for r in records) / n, 4),
        "peakRSS_MB": round(max((r["peakRSS_MB"] for r in records), default=0.0), 2),
        "meanDetectedPixels": round(sum(r["detectedPixels"] for r in records) / n, 1),
        "totalOutsideMaskDiffs": sum(r.get("outsideMaskDiffs", 0) for r in records),
        "meanUnique16Levels": round(sum(r.get("unique16Levels", 0) for r in records) / n, 1),
    }

    if has_det:
        det_recs = [r["detection"] for r in records if "detection" in r]
        dn = max(1, len(det_recs))
        agg["detection"] = {
            "objectPrecision": round(sum(d["objectPrecision"] for d in det_recs) / dn, 4),
            "objectRecall": round(sum(d["objectRecall"] for d in det_recs) / dn, 4),
            "objectF1": round(sum(d["objectF1"] for d in det_recs) / dn, 4),
            "dustRecall": round(sum(d["dustRecall"] for d in det_recs) / dn, 4),
            "hairRecall": round(sum(d["hairRecall"] for d in det_recs) / dn, 4),
            "pixelPrecision": round(sum(d["pixelPrecision"] for d in det_recs) / dn, 4),
            "pixelRecall": round(sum(d["pixelRecall"] for d in det_recs) / dn, 4),
            "pixelF1": round(sum(d["pixelF1"] for d in det_recs) / dn, 4),
            "pixelIoU": round(sum(d["pixelIoU"] for d in det_recs) / dn, 4),
            "fpOverlappingEdgeShield": sum(d["fpOverlappingEdgeShield"] for d in det_recs),
            "fpOverlappingTextShield": sum(d["fpOverlappingTextShield"] for d in det_recs),
            "fpOverlappingTextureShield": sum(d["fpOverlappingTextureShield"] for d in det_recs),
            "fpOverlappingAnyShield": sum(d["fpOverlappingAnyShield"] for d in det_recs),
        }

    if has_rest:
        rest_recs = [r["restoration"] for r in records if "restoration" in r]
        rn = max(1, len(rest_recs))
        agg["restoration"] = {
            "psnr16": round(sum(min(120.0, x["psnr16"]) for x in rest_recs) / rn, 3),
            "ssim": round(sum(x["ssim"] for x in rest_recs) / rn, 4),
            "mae": round(sum(x["mae"] for x in rest_recs) / rn, 6),
            "rmse": round(sum(x["rmse"] for x in rest_recs) / rn, 6),
            "deltaE2000_mean": round(sum(x["deltaE2000_mean"] for x in rest_recs) / rn, 3),
            "deltaE2000_p95": round(max(x["deltaE2000_p95"] for x in rest_recs), 3),
            "sharpnessRatio": round(sum(x["sharpnessRatio"] for x in rest_recs) / rn, 4),
            "seamJumpRatio": round(sum(x["seamJumpRatio"] for x in rest_recs) / rn, 4),
            "outsideMaskDiffs": sum(x["outsideMaskDiffs"] for x in rest_recs),
            "unique16Levels": round(sum(x["unique16Levels"] for x in rest_recs) / rn, 1),
            "unique16LevelsGT": round(sum(x["unique16LevelsGT"] for x in rest_recs) / rn, 1),
        }

    return agg


def print_summary_table(results: dict[str, Any]) -> None:
    print("\n=== Open-Source Baseline Comparison ===")
    header = (
        f"{'Runner':<26} {'objP':>6} {'dustR':>6} {'hairR':>6} {'pxF1':>6} "
        f"{'shFP':>5} {'PSNR16':>7} {'SSIM':>6} {'dE00':>6} {'Seam':>6} {'OutDiff':>8} {'Lvls16':>7} {'Time(s)':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, payload in results.items():
        if "error" in payload:
            print(f"{name:<26} SKIPPED ({payload['error']})")
            continue
        agg = payload["aggregate"]
        d = agg.get("detection", {})
        r = agg.get("restoration", {})
        obj_p = f"{d['objectPrecision']:.3f}" if "objectPrecision" in d else "  n/a"
        dust_r = f"{d['dustRecall']:.3f}" if "dustRecall" in d else "  n/a"
        hair_r = f"{d['hairRecall']:.3f}" if "hairRecall" in d else "  n/a"
        px_f1 = f"{d['pixelF1']:.3f}" if "pixelF1" in d else "  n/a"
        sh_fp = f"{d['fpOverlappingAnyShield']}" if "fpOverlappingAnyShield" in d else " n/a"
        psnr = f"{r['psnr16']:.2f}" if "psnr16" in r else "   n/a"
        ssim = f"{r['ssim']:.4f}" if "ssim" in r else "  n/a"
        de00 = f"{r['deltaE2000_mean']:.2f}" if "deltaE2000_mean" in r else "  n/a"
        seam = f"{r['seamJumpRatio']:.2f}" if "seamJumpRatio" in r else "  n/a"
        out_diff = f"{agg['totalOutsideMaskDiffs']}"
        lvls = f"{agg['meanUnique16Levels']:.0f}"
        t_s = f"{agg['elapsedSeconds']:.2f}"
        print(
            f"{name:<26} {obj_p:>6} {dust_r:>6} {hair_r:>6} {px_f1:>6} "
            f"{sh_fp:>5} {psnr:>7} {ssim:>6} {de00:>6} {seam:>6} {out_diff:>8} {lvls:>7} {t_s:>8}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Head-to-head comparison of open-source dust/inpainting baselines.")
    ap.add_argument("dataset_dir", type=Path, help="Dataset directory (eval_v1, test_v2, real_samples, etc.)")
    ap.add_argument(
        "--baselines",
        default="all",
        help=f"Comma-separated list or 'all'. Choices: {','.join(ALL_BASELINES)}",
    )
    ap.add_argument(
        "--mask-mode",
        choices=["auto", "oracle", "both"],
        default="both",
        help="Mask mode for restoration-only baselines (opencv/skimage/lama). Default: both",
    )
    ap.add_argument(
        "--auto-mask-source",
        choices=["pristine_both", "dustgone"],
        default="pristine_both",
        help="Auto-mask source when --mask-mode includes auto (default: pristine_both)",
    )
    ap.add_argument("--dustgone-bin", type=Path, default=Path(".build/release/dustgone"))
    ap.add_argument("--real-split", choices=["real_dev", "real_test"], default=None)
    ap.add_argument("--coreml-model", type=Path, default=Path("build/models/LaMaFP32.mlmodelc"))
    ap.add_argument("--lama-pt", type=Path, default=Path("build/models/big-lama.pt"))
    ap.add_argument("--limit", type=int, default=None, help="Limit number of images")
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report to path")
    ap.add_argument(
        "--isolate-rss",
        action="store_true",
        help="Run each runner in an isolated subprocess for exact per-runner peakRSS_MB",
    )
    ap.add_argument("--_single-runner-json", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def _run_isolated_subprocesses(args: argparse.Namespace, selected: list[str], has_paired_gt: bool) -> dict[str, Any]:
    plan: list[tuple[str, str, str]] = []
    for b in selected:
        if b in ("pristine_bright", "pristine_both"):
            plan.append((b, b, "auto"))
        else:
            modes = []
            if args.mask_mode in ("oracle", "both") and has_paired_gt:
                modes.append("oracle")
            if args.mask_mode in ("auto", "both"):
                modes.append("auto")
            for m in modes:
                plan.append((f"{b}[{m}]", b, m))

    merged: dict[str, Any] = {}
    for label, bkey, m_mode in plan:
        cmd = [
            sys.executable,
            __file__,
            str(args.dataset_dir),
            "--baselines",
            bkey,
            "--mask-mode",
            m_mode,
            "--auto-mask-source",
            args.auto_mask_source,
            "--dustgone-bin",
            str(args.dustgone_bin),
            "--coreml-model",
            str(args.coreml_model),
            "--lama-pt",
            str(args.lama_pt),
            "--_single-runner-json",
        ]
        if args.real_split:
            cmd.extend(["--real-split", args.real_split])
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            merged[label] = {"error": proc.stderr.strip() or f"exit {proc.returncode}"}
            continue
        sub = json.loads(proc.stdout)
        merged.update(sub.get("results", {}))
    return merged


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dataset_dir.exists():
        print(f"Dataset directory not found: {args.dataset_dir}", file=sys.stderr)
        return 1

    samples = discover_dataset(args.dataset_dir, limit=args.limit, real_split=args.real_split)
    if not samples:
        print(f"No samples discovered in {args.dataset_dir}", file=sys.stderr)
        return 1

    selected = ALL_BASELINES if args.baselines == "all" else [b.strip() for b in args.baselines.split(",") if b.strip()]
    has_paired_gt = all(s.clean_path is not None and s.gt_mask_path is not None for s in samples)

    if args.isolate_rss and not args._single_runner_json:
        results = _run_isolated_subprocesses(args, selected, has_paired_gt)
        print_summary_table(results)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "datasetDir": str(args.dataset_dir),
                "sampleCount": len(samples),
                "hasPairedGroundTruth": has_paired_gt,
                "realSplit": args.real_split,
                "isolatedRSS": True,
                "results": results,
            }
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nSaved JSON comparison report to {args.json_out}")
        return 0

    lama_runner = LaMaRunner(coreml_path=args.coreml_model, pt_path=args.lama_pt)
    tmp_dir = Path("/tmp/dg_compare_os")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Preload dataset images & compute protection shields once
    preloaded: list[dict[str, Any]] = []
    for s in samples:
        dirty_u16, bit_depth = load_image_uint16_rgb(s.dirty_path)
        clean_u16 = load_image_uint16_rgb(s.clean_path)[0] if s.clean_path is not None else None
        gt_mask = load_mask_bool(s.gt_mask_path) if s.gt_mask_path is not None else None
        shields = compute_protection_shields(dirty_u16)
        preloaded.append({
            "sample": s,
            "dirty_u16": dirty_u16,
            "bit_depth": bit_depth,
            "clean_u16": clean_u16,
            "gt_mask": gt_mask,
            "shields": shields,
        })

    # Precompute shared auto masks if needed
    auto_masks: list[np.ndarray] | None = None
    if args.mask_mode in ("auto", "both"):
        auto_masks = [
            get_auto_mask(item["sample"], item["dirty_u16"], args.auto_mask_source, args.dustgone_bin, tmp_dir)
            for item in preloaded
        ]

    # Build execution plan: (runner_label, baseline_key, mask_mode)
    plan: list[tuple[str, str, str]] = []
    for b in selected:
        if b in ("pristine_bright", "pristine_both"):
            plan.append((b, b, "auto"))
        else:
            modes = []
            if args.mask_mode in ("oracle", "both") and has_paired_gt:
                modes.append("oracle")
            if args.mask_mode in ("auto", "both"):
                modes.append("auto")
            for m in modes:
                plan.append((f"{b}[{m}]", b, m))

    results: dict[str, Any] = {}

    for label, bkey, m_mode in plan:
        records: list[dict[str, Any]] = []
        error_msg: str | None = None

        for idx, item in enumerate(preloaded):
            s: EvalSample = item["sample"]
            dirty_u16: np.ndarray = item["dirty_u16"]
            clean_u16: np.ndarray | None = item["clean_u16"]
            gt_mask: np.ndarray | None = item["gt_mask"]
            shields: dict[str, np.ndarray] = item["shields"]

            t0 = time.perf_counter()
            try:
                if bkey == "pristine_bright":
                    restored_u16, pred_mask, changed_mask = run_pristine(dirty_u16, polarity="bright")
                elif bkey == "pristine_both":
                    restored_u16, pred_mask, changed_mask = run_pristine(dirty_u16, polarity="both")
                else:
                    in_mask = gt_mask if m_mode == "oracle" else auto_masks[idx]
                    assert in_mask is not None
                    if bkey == "opencv_telea":
                        restored_u16, changed_mask = run_opencv_inpaint(dirty_u16, in_mask, "telea")
                    elif bkey == "opencv_ns":
                        restored_u16, changed_mask = run_opencv_inpaint(dirty_u16, in_mask, "ns")
                    elif bkey == "skimage_biharmonic":
                        restored_u16, changed_mask = run_skimage_biharmonic(dirty_u16, in_mask)
                    elif bkey == "big_lama_uint8":
                        restored_u16, changed_mask = lama_runner.run(dirty_u16, in_mask, uint8_mode=True)
                    elif bkey == "big_lama_fp32":
                        restored_u16, changed_mask = lama_runner.run(dirty_u16, in_mask, uint8_mode=False)
                    else:
                        raise ValueError(f"Unknown baseline: {bkey}")
                    pred_mask = in_mask
            except Exception as exc:
                error_msg = str(exc)
                break
            elapsed = time.perf_counter() - t0

            inv_mask = changed_mask if changed_mask is not None else pred_mask
            outside_diffs = int(np.sum(np.any(restored_u16[~inv_mask] != dirty_u16[~inv_mask], axis=-1)))
            eval_mask_for_levels = gt_mask if gt_mask is not None else pred_mask
            if np.any(eval_mask_for_levels):
                unique_levels = int(len(np.unique(restored_u16[eval_mask_for_levels])))
            else:
                unique_levels = int(len(np.unique(restored_u16)))

            rec: dict[str, Any] = {
                "sampleId": s.sample_id,
                "elapsedSeconds": elapsed,
                "peakRSS_MB": get_peak_rss_mb(),
                "detectedPixels": int(np.sum(pred_mask)),
                "outsideMaskDiffs": outside_diffs,
                "unique16Levels": unique_levels,
            }

            if gt_mask is not None:
                rec["detection"] = evaluate_detection(pred_mask, gt_mask, s.defects, shields)
            if clean_u16 is not None and gt_mask is not None:
                eval_m = gt_mask if m_mode == "oracle" else (changed_mask if np.any(changed_mask) else gt_mask)
                rec["restoration"] = evaluate_restoration(
                    dirty_u16=dirty_u16,
                    restored_u16=restored_u16,
                    clean_gt_u16=clean_u16,
                    eval_mask=eval_m,
                    changed_mask=changed_mask,
                    color_space=s.color_space,
                )

            records.append(rec)

        if error_msg is not None:
            results[label] = {"error": error_msg}
        else:
            results[label] = {
                "baseline": bkey,
                "maskMode": m_mode,
                "autoMaskSource": args.auto_mask_source if m_mode == "auto" and bkey not in ("pristine_bright", "pristine_both") else bkey,
                "aggregate": aggregate_reports(records),
                "samples": records,
            }

    if args._single_runner_json:
        payload = {
            "datasetDir": str(args.dataset_dir),
            "sampleCount": len(samples),
            "hasPairedGroundTruth": has_paired_gt,
            "realSplit": args.real_split,
            "results": results,
        }
        print(json.dumps(payload))
        return 0

    print_summary_table(results)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "datasetDir": str(args.dataset_dir),
            "sampleCount": len(samples),
            "hasPairedGroundTruth": has_paired_gt,
            "realSplit": args.real_split,
            "results": results,
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON comparison report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
