#!/usr/bin/env python3
"""
DustGone v0.6.0 4-Suite Benchmark Harness (`v0.5.1` vs Phase 1 / `v0.6.0` Candidates).

Evaluates any `dustgone` CLI binary + optional `DustSegANE.mlmodelc` path across 4 strict benchmarks:
  1. VisA-Val        (`--visa-val-dir`): ~260 real defective + clean industrial tiles
  2. MVTec-Val       (`--mvtec-val-dir`): ~280 real defective + clean multi-material tiles
  3. Real-Macro-Holdout (`--real-holdout-dir` + `--real-holdout-gt`): 5 unseen 24 MP TIFFs
     evaluated end-to-end with separate Dust Recall, Hair Recall, Overall ObjP/ObjR,
     Forbidden-Geometry FP px, 24 MP runtime, Peak RSS, and outside-mask invariance.
  4. Synth-16bit-Bench (`--synth-val-dir`): 180 16-bit synthetic multi-material + hard-neg tiles

Uses `dustgone batch --concurrency 1` on tile suites so Core ML models load once (~4x faster, low RAM).
Outputs compact structured JSON + 1:1 visual comparison strips (`--qa-dir`).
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
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
from PIL import Image
import tifffile

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_rgb01(path: Path) -> tuple[np.ndarray, int]:
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        arr = tifffile.imread(str(path))
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        elif arr.shape[-1] > 3:
            arr = arr[..., :3]
        if arr.dtype == np.uint16:
            return (arr.astype(np.float32) / 65535.0), 16
        return (arr.astype(np.float32) / 255.0), 8
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise RuntimeError(f"Failed to read {path}")
    if bgr.ndim == 2:
        bgr = np.repeat(bgr[..., None], 3, axis=-1)
    elif bgr.shape[-1] == 4:
        bgr = bgr[..., :3]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.dtype == np.uint16:
        return (rgb.astype(np.float32) / 65535.0), 16
    return (rgb.astype(np.float32) / 255.0), 8


def load_mask4(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)
    return arr > 127


def parse_rss_mb(stderr: str) -> float:
    m = re.search(r"(\d+)\s+maximum resident set size", stderr)
    return (int(m.group(1)) / (1024.0 * 1024.0)) if m else 0.0


def object_stats(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int, int]:
    """Returns (gt_count, gt_hits, pred_count, pred_hits)."""
    ng, gl = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    np_, pl = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
    g_cnt = max(0, ng - 1)
    p_cnt = max(0, np_ - 1)
    g_hits = sum(1 for gid in range(1, ng) if np.any(pred & (gl == gid))) if (g_cnt > 0 and pred.any()) else 0
    p_hits = sum(1 for pid in range(1, np_) if np.any(gt & (pl == pid))) if (p_cnt > 0 and gt.any()) else 0
    return g_cnt, g_hits, p_cnt, p_hits


def run_batch_cli(
    bin_path: Path,
    model_path: Path | None,
    input_paths: list[Path],
    out_dir: Path,
    profile: str,
    backend: str,
    bits: int,
    no_auto_subject: bool,
    extra_args: list[str] | None = None,
) -> tuple[dict[str, Path], float, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "taskpolicy", "-b", "-c", "background", "nice", "-n", "15",
        "/usr/bin/time", "-l",
        str(bin_path), "batch",
    ] + [str(p) for p in input_paths] + [
        "--out-dir", str(out_dir),
        "--profile", profile,
        "--backend", backend,
        "--format", "png",
        "--bit-depth", str(bits),
        "--naming-template", "{name}",
        "--collision", "overwrite",
        "--concurrency", "1",
        "--json",
    ]
    if no_auto_subject:
        cmd.extend(["--no-auto-subject", "--no-auto-zones"])
    if extra_args:
        cmd.extend(extra_args)

    env = os.environ.copy()
    if model_path is not None:
        env["DUSTGONE_SEG_ANE_PATH"] = str(model_path)

    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Batch failed ({res.returncode}): {res.stderr}\n{res.stdout}")
    rss_mb = parse_rss_mb(res.stderr)

    # Parse BatchSummary JSON to map input filename -> outputPath cleanly
    out_map: dict[str, Path] = {}
    txt = res.stdout.strip()
    fb, lb = txt.find("{"), txt.rfind("}")
    if fb != -1 and lb > fb:
        data = json.loads(txt[fb:lb + 1])
        for it in data.get("items", []):
            inp = Path(it["inputPath"]).name
            out_map[inp] = Path(it["outputPath"])
        if data.get("peakFootprintBytes"):
            rss_mb = max(rss_mb, float(data["peakFootprintBytes"]) / (1024.0 * 1024.0))
    return out_map, elapsed, rss_mb


def eval_tile_suite(
    suite_name: str,
    suite_dir: Path,
    bin_path: Path,
    model_path: Path | None,
    profile: str,
    backend: str,
    no_auto_subject: bool = True,
    group_by_prefix: bool = False,
) -> dict[str, Any]:
    manifest = json.loads((suite_dir / "manifest.json").read_text())
    bits = int(manifest[0].get("bits", 8)) if manifest else 8
    inputs = [suite_dir / rec["image"] for rec in manifest]

    with tempfile.TemporaryDirectory() as td:
        out_map, elapsed, rss_mb = run_batch_cli(
            bin_path, model_path, inputs, Path(td), profile=profile, backend=backend, bits=bits, no_auto_subject=no_auto_subject
        )

        tp = fp = fn = 0
        gt_o = gt_h = pr_o = pr_h = 0
        clean_fp_px = clean_fp_objs = 0
        bucket_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "gt_o": 0, "gt_h": 0, "pr_o": 0, "pr_h": 0, "n": 0})

        for rec in manifest:
            in_p = suite_dir / rec["image"]
            out_p = out_map.get(in_p.name)
            if out_p is None or not out_p.exists():
                raise RuntimeError(f"Missing batch output for {in_p.name}")

            b_bgr = cv2.imread(str(in_p), cv2.IMREAD_UNCHANGED)
            a_bgr = cv2.imread(str(out_p), cv2.IMREAD_UNCHANGED)
            pred = np.any(b_bgr != a_bgr, axis=-1)

            m4 = load_mask4(suite_dir / rec["mask4"])
            gt_def = m4[..., :3].any(axis=-1)

            tp_i = int(np.sum(pred & gt_def))
            fp_i = int(np.sum(pred & (~gt_def)))
            fn_i = int(np.sum((~pred) & gt_def))
            tp += tp_i
            fp += fp_i
            fn += fn_i

            go, gh, po, ph = object_stats(pred, gt_def)
            gt_o += go
            gt_h += gh
            pr_o += po
            pr_h += ph

            if not gt_def.any():
                clean_fp_px += fp_i
                clean_fp_objs += po

            cat = rec["category"]
            bkey = "_".join(cat.split("_")[:2]) if group_by_prefix else cat
            bs = bucket_stats[bkey]
            bs["tp"] += tp_i
            bs["fp"] += fp_i
            bs["fn"] += fn_i
            bs["gt_o"] += go
            bs["gt_h"] += gh
            bs["pr_o"] += po
            bs["pr_h"] += ph
            bs["n"] += 1

    pp = tp / max(1, tp + fp)
    pr = tp / max(1, tp + fn)
    pf1 = 2.0 * pp * pr / max(1e-8, pp + pr)
    iou = tp / max(1, tp + fp + fn)
    op = pr_h / max(1, pr_o)
    orc = gt_h / max(1, gt_o)
    of1 = 2.0 * op * orc / max(1e-8, op + orc)

    buckets_out = {}
    for k, bs in sorted(bucket_stats.items()):
        bp = bs["tp"] / max(1, bs["tp"] + bs["fp"])
        br = bs["tp"] / max(1, bs["tp"] + bs["fn"])
        bf1 = 2.0 * bp * br / max(1e-8, bp + br)
        bop = bs["pr_h"] / max(1, bs["pr_o"])
        bor = bs["gt_h"] / max(1, bs["gt_o"])
        buckets_out[k] = {
            "count": bs["n"],
            "pix_f1": round(bf1, 4),
            "obj_p": round(bop, 4),
            "obj_r": round(bor, 4),
            "obj_fp": bs["pr_o"] - bs["pr_h"],
            "fp_px": bs["fp"],
        }

    res_dict = {
        "suite": suite_name,
        "tiles": len(manifest),
        "elapsed_s": round(elapsed, 2),
        "peak_rss_mb": round(rss_mb, 1),
        "obj_precision": round(op, 4),
        "obj_recall": round(orc, 4),
        "obj_f1": round(of1, 4),
        "obj_fp": pr_o - pr_h,
        "gt_objs": gt_o,
        "pix_precision": round(pp, 4),
        "pix_recall": round(pr, 4),
        "pix_f1": round(pf1, 4),
        "iou": round(iou, 4),
        "clean_fp_px": clean_fp_px,
        "clean_fp_objs": clean_fp_objs,
        "buckets": buckets_out,
    }
    print(
        f"[{suite_name}] time={elapsed:.1f}s RSS={rss_mb:.0f}MB | ObjP={op:.4f} ObjR={orc:.4f} ObjF1={of1:.4f} "
        f"| PixF1={pf1:.4f} IoU={iou:.4f} | cleanFP_px={clean_fp_px}",
        flush=True,
    )
    return res_dict


def eval_real_macro_holdout(
    holdout_dir: Path,
    gt_dir: Path,
    bin_path: Path,
    model_path: Path | None,
    profile: str,
    backend: str,
    qa_dir: Path | None,
    run_label: str,
) -> dict[str, Any]:
    gt_manifest = json.loads((gt_dir / "holdout_manifest.json").read_text())
    r_times, r_rss = [], []
    dust_o = dust_h = hair_o = hair_h = tot_o = tot_h = tot_pr = tot_pr_h = 0
    forbid_fp_tot = outside_diff_tot = 0
    hair_px_tp = hair_px_gt = 0
    per_frame = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for idx, rec in enumerate(gt_manifest):
            in_p = holdout_dir / rec["file"]
            before01, bits = load_rgb01(in_p)
            out_img = tmp / f"out_{idx}.tiff"
            out_msk = tmp / f"msk_{idx}.png"

            cmd = [
                "taskpolicy", "-b", "-c", "background", "nice", "-n", "15",
                "/usr/bin/time", "-l",
                str(bin_path), "clean", str(in_p),
                "--out", str(out_img),
                "--mask-out", str(out_msk),
                "--profile", profile,
                "--backend", backend,
                "--json",
            ]
            env = os.environ.copy()
            if model_path is not None:
                env["DUSTGONE_SEG_ANE_PATH"] = str(model_path)
            t0 = time.perf_counter()
            res = subprocess.run(cmd, capture_output=True, text=True, env=env)
            dt = time.perf_counter() - t0
            if res.returncode != 0:
                raise RuntimeError(f"clean failed on {in_p.name}: {res.stderr}")
            rss = parse_rss_mb(res.stderr)

            after01, _ = load_rgb01(out_img)
            pred_full = cv2.imread(str(out_msk), cv2.IMREAD_GRAYSCALE) > 127

            b16 = np.clip(np.rint(before01 * 65535.0), 0, 65535).astype(np.int32)
            a16 = np.clip(np.rint(after01 * 65535.0), 0, 65535).astype(np.int32)
            out_diff = int(np.sum(np.any(b16 != a16, axis=-1) & (~pred_full)))
            outside_diff_tot += out_diff

            # Evaluate inside annotated ROI box [y0, y1, x0, x1]
            y0, y1, x0, x1 = rec["roi_box"]
            pred_roi = pred_full[y0:y1, x0:x1]
            dust_gt = (cv2.imread(str(gt_dir / rec["dust_gt"]), cv2.IMREAD_GRAYSCALE) > 127)
            hair_gt = (cv2.imread(str(gt_dir / rec["hair_gt"]), cv2.IMREAD_GRAYSCALE) > 127)
            forbid_gt = (cv2.imread(str(gt_dir / rec["forbid_gt"]), cv2.IMREAD_GRAYSCALE) > 127)
            any_gt = dust_gt | hair_gt

            d_o, d_h, _, _ = object_stats(pred_roi, dust_gt)
            h_o, h_h, _, _ = object_stats(pred_roi, hair_gt)
            a_o, a_h, p_o, p_h = object_stats(pred_roi, any_gt)

            dust_o += d_o
            dust_h += d_h
            hair_o += h_o
            hair_h += h_h
            tot_o += a_o
            tot_h += a_h
            tot_pr += p_o
            tot_pr_h += p_h
            hair_px_tp += int(np.sum(pred_roi & hair_gt))
            hair_px_gt += int(np.sum(hair_gt))
            forb_fp = int(np.sum(pred_roi & forbid_gt))
            forbid_fp_tot += forb_fp

            r_times.append(dt)
            if rss > 0:
                r_rss.append(rss)

            per_frame.append({
                "tag": rec["tag"],
                "elapsed_s": round(dt, 2),
                "rss_mb": round(rss, 1),
                "dust_recall": round(d_h / max(1, d_o), 3),
                "hair_recall": round(h_h / max(1, h_o), 3),
                "obj_p": round(p_h / max(1, p_o), 3),
                "forbid_fp_px": forb_fp,
                "pred_px_roi": int(pred_roi.sum()),
                "outside_diffs": out_diff,
            })

            if qa_dir is not None:
                qa_dir.mkdir(parents=True, exist_ok=True)
                b_u8 = np.clip(np.rint(before01[y0:y1, x0:x1] * 255.0), 0, 255).astype(np.uint8)
                a_u8 = np.clip(np.rint(after01[y0:y1, x0:x1] * 255.0), 0, 255).astype(np.uint8)
                ov = b_u8.copy()
                # Green = TP, Red = FP outside GT, Cyan = missed GT
                tp_m = pred_roi & (any_gt | cv2.dilate(any_gt.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                fp_m = pred_roi & (~tp_m)
                fn_m = any_gt & (~pred_roi)
                ov[tp_m] = np.clip(ov[tp_m] * 0.4 + np.array([40, 230, 80]) * 0.6, 0, 255).astype(np.uint8)
                ov[fp_m] = np.clip(ov[fp_m] * 0.4 + np.array([255, 50, 50]) * 0.6, 0, 255).astype(np.uint8)
                ov[fn_m] = np.clip(ov[fn_m] * 0.4 + np.array([0, 220, 255]) * 0.6, 0, 255).astype(np.uint8)
                strip = np.hstack([b_u8, ov, a_u8])
                # Downscale strip by 0.5 only if huge? Save crisp 1:1 crop (1200*3 x 1200) -> 50% or full PNG
                Image.fromarray(strip).save(qa_dir / f"{run_label}_{rec['tag']}_strip.png")

    out = {
        "suite": "Real-Macro-Holdout",
        "frames": len(gt_manifest),
        "mean_elapsed_s": round(float(np.mean(r_times)), 2),
        "peak_rss_mb": round(float(max(r_rss)) if r_rss else 0.0, 1),
        "dust_recall": round(dust_h / max(1, dust_o), 4),
        "hair_recall": round(hair_h / max(1, hair_o), 4),
        "hair_pix_recall": round(hair_px_tp / max(1, hair_px_gt), 4),
        "obj_recall": round(tot_h / max(1, tot_o), 4),
        "obj_precision": round(tot_pr_h / max(1, tot_pr), 4),
        "forbid_geometry_fp_px": forbid_fp_tot,
        "outside_mask_diffs": outside_diff_tot,
        "per_frame": per_frame,
    }
    print(
        f"[Real-Macro-Holdout] time={out['mean_elapsed_s']}s RSS={out['peak_rss_mb']}MB | "
        f"DustR={out['dust_recall']:.3f} ({dust_h}/{dust_o}) HairR={out['hair_recall']:.3f} ({hair_h}/{hair_o}) "
        f"ObjP={out['obj_precision']:.3f} ForbidFP_px={forbid_fp_tot} outDiffs={outside_diff_tot}",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="DustGone v0.6.0 4-Suite Benchmark Harness")
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--label", default="candidate")
    parser.add_argument("--profile", default="autoMaterial")
    parser.add_argument("--backend", default="hybrid")
    parser.add_argument("--visa-val-dir", type=Path, default=None)
    parser.add_argument("--mvtec-val-dir", type=Path, default=None)
    parser.add_argument("--synth-val-dir", type=Path, default=None)
    parser.add_argument("--real-holdout-dir", type=Path, default=None)
    parser.add_argument("--real-holdout-gt", type=Path, default=None)
    parser.add_argument("--qa-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    results: dict[str, Any] = {
        "label": args.label,
        "bin": str(args.bin),
        "model": str(args.model) if args.model else None,
        "profile": args.profile,
        "backend": args.backend,
        "suites": {},
    }

    def save_progress() -> None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2))

    if args.visa_val_dir and (args.visa_val_dir / "manifest.json").exists():
        results["suites"]["visa_val"] = eval_tile_suite(
            "VisA-Val", args.visa_val_dir, args.bin, args.model, args.profile, args.backend, no_auto_subject=True, group_by_prefix=True
        )
        save_progress()
    if args.mvtec_val_dir and (args.mvtec_val_dir / "manifest.json").exists():
        results["suites"]["mvtec_val"] = eval_tile_suite(
            "MVTec-Val", args.mvtec_val_dir, args.bin, args.model, args.profile, args.backend, no_auto_subject=True, group_by_prefix=True
        )
        save_progress()
    if args.synth_val_dir and (args.synth_val_dir / "manifest.json").exists():
        results["suites"]["synth16_bench"] = eval_tile_suite(
            "Synth-16bit-Bench", args.synth_val_dir, args.bin, args.model, args.profile, args.backend, no_auto_subject=True, group_by_prefix=False
        )
        save_progress()
    if args.real_holdout_dir and args.real_holdout_gt and (args.real_holdout_gt / "holdout_manifest.json").exists():
        results["suites"]["real_macro_holdout"] = eval_real_macro_holdout(
            args.real_holdout_dir, args.real_holdout_gt, args.bin, args.model, args.profile, args.backend, args.qa_dir, args.label
        )
        save_progress()

    save_progress()
    print(f"Saved report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
