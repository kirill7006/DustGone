#!/usr/bin/env python3
"""
DustGone v0.8.0 Hair+Shadow & Medium-Dust Fine-Tune Shard Builder (RAM <= 3.8 GB safe).

Builds 3 sequential uint8 shards (400 tiles each = 1,200 tiles) + 120-tile val_compact.npz
strictly from non-holdout assets:
  - NAS CC0 surfaces (train 80% split) + repo testdata/real_samples (train 80% split)
  - VisA train parquet (`*.train-*.parquet`, good frames & 80% train splits)
  - MVTec AD tar.xz (`*/train/good/*.png`, streamed sequentially, no disk extraction)

Distribution:
  - 45% curved/defocused hairs (1-10 px width, sharp & bokeh) with parallel drop-shadow skirts
  - 30% medium & soft low-contrast dust specks (r = 1.2-7.0 px) across matte/gloss/FDM/metal
  - 25% hard negative product geometry (FDM chamfers, vents, seams, glints, LCD digits) with protect=ch3
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import tarfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from prepare_v6_corpus import (
    REPO_ROOT,
    add_hard_real_geometry,
    add_targeted_hard_negatives,
    lstar_to_srgb_scalar,
    srgb_to_lstar01,
    synthesize_fdm_surface,
)
from train_dustseg_v4 import compute_extra3_u8


def collect_clean_sources(
    cc0_dir: Path,
    visa_dir: Path,
    mvtec_tar: Path | None,
    max_visa_good: int = 180,
    max_mvtec_good: int = 160,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    train_imgs: list[np.ndarray] = []
    val_imgs: list[np.ndarray] = []

    def _add_arr(arr: np.ndarray, is_val: bool) -> None:
        h, w = arr.shape[:2]
        if min(h, w) < 512:
            sc = 512.0 / float(min(h, w))
            arr = cv2.resize(arr, (max(512, int(math.ceil(w * sc))), max(512, int(math.ceil(h * sc)))), interpolation=cv2.INTER_CUBIC)
        elif max(h, w) > 1600:
            sc = 1280.0 / float(max(h, w))
            arr = cv2.resize(arr, (max(512, int(round(w * sc))), max(512, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
        if is_val:
            val_imgs.append(arr)
        else:
            train_imgs.append(arr)

    # 1. CC0 surfaces + testdata/real_samples (strict 80/20 split)
    cc0_files = sorted(
        p for p in cc0_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    for idx, p in enumerate(cc0_files):
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is not None:
            _add_arr(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx % 5 == 0)

    real_dir = REPO_ROOT / "testdata" / "real_samples"
    if real_dir.exists():
        for idx, p in enumerate(sorted(real_dir.iterdir())):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is not None:
                    _add_arr(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx % 5 == 0)

    # 2. VisA *.train-*.parquet ONLY (label == 0 good surfaces)
    visa_trains = sorted(visa_dir.rglob("*.train-*.parquet"))
    v_count = 0
    for pf in visa_trains:
        if v_count >= max_visa_good:
            break
        t = pq.read_table(pf, columns=["image", "label"])
        imgs = t["image"].to_pylist()
        lbls = t["label"].to_pylist()
        good_idx = [i for i, l in enumerate(lbls) if l == 0]
        step = max(1, len(good_idx) // max(1, (max_visa_good // max(1, len(visa_trains))) + 2))
        for k, idx in enumerate(good_idx[::step]):
            if v_count >= max_visa_good:
                break
            im = np.asarray(Image.open(io.BytesIO(imgs[idx]["bytes"])).convert("RGB"), dtype=np.uint8)
            _add_arr(im, k % 5 == 0)
            v_count += 1
        del t, imgs, lbls

    # 3. MVTec tar.xz */train/good/*.png (streaming sequential read, no full extraction)
    if mvtec_tar and mvtec_tar.exists():
        m_count = 0
        with tarfile.open(mvtec_tar, "r:xz") as tf:
            for member in tf:
                if m_count >= max_mvtec_good:
                    break
                if member.isfile() and "/train/good/" in member.name and member.name.lower().endswith(".png"):
                    # Subsample sequentially by member offset to span all 15 MVTec materials
                    f = tf.extractfile(member)
                    if f is None:
                        continue
                    raw = np.frombuffer(f.read(), dtype=np.uint8)
                    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    if bgr is not None:
                        _add_arr(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), m_count % 5 == 0)
                        m_count += 1

    print(f"[Sources] Clean train canvases={len(train_imgs)}, val canvases={len(val_imgs)}", flush=True)
    return train_imgs, val_imgs


def sample_512_patch(canvases: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    img = canvases[int(rng.integers(0, len(canvases)))]
    h, w = img.shape[:2]
    y0 = int(rng.integers(0, max(1, h - 511)))
    x0 = int(rng.integers(0, max(1, w - 511)))
    crop = img[y0:y0 + 512, x0:x0 + 512]
    if crop.shape[0] != 512 or crop.shape[1] != 512:
        crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
    return crop.astype(np.float32) / 255.0


def synthesize_tile(
    canvases: list[np.ndarray],
    mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, str]:
    base = sample_512_patch(canvases, rng)
    is_fdm = rng.random() < 0.36
    if is_fdm:
        base, prot_fdm = synthesize_fdm_surface(base, rng, scale_factor=float(rng.uniform(0.9, 1.4)))
    else:
        prot_fdm = np.zeros((512, 512), dtype=np.float32)

    bm = np.zeros((512, 512), dtype=bool)
    dm = np.zeros((512, 512), dtype=bool)
    hm = np.zeros((512, 512), dtype=bool)
    prot = prot_fdm.copy()
    dirty = base.copy()
    lstar = srgb_to_lstar01(dirty)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)

    if mode == "hard_neg":
        if rng.random() < 0.50:
            kind = ["circular_seam", "vent_holes", "fdm_chamfer", "lcd_digits", "glints"][int(rng.integers(0, 5))]
            dirty, p_geo = add_targeted_hard_negatives(dirty, rng, kind)
        else:
            kind = ["large_circular_seam", "vent_holes_row", "recessed_slot", "fdm_wall_rim"][int(rng.integers(0, 4))]
            dirty, p_geo = add_hard_real_geometry(dirty, rng, kind)
        prot = np.maximum(prot, p_geo)
        cat = f"hardreal_neg_{kind}_{'fdm' if is_fdm else 'mat'}"

    elif mode == "hair_shadow":
        # Add mild background geometry so hairs crossing seams/chamfers stay discriminative
        if rng.random() < 0.30:
            dirty, p_geo = add_targeted_hard_negatives(dirty, rng, ["circular_seam", "fdm_chamfer"][int(rng.integers(0, 2))])
            prot = np.maximum(prot, p_geo)

        n_hairs = int(rng.integers(1, 5))
        has_shadow_flag = False
        hair_acc = np.zeros((512, 512), dtype=np.float32)
        shadow_acc = np.zeros((512, 512), dtype=np.float32)

        for _ in range(n_hairs):
            p0 = np.array([rng.uniform(32, 480), rng.uniform(32, 480)], dtype=np.float32)
            length = float(rng.uniform(36.0, 210.0))
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            dv = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
            pv = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float32)
            p3 = np.clip(p0 + dv * length, 16, 495)
            amp1 = float(rng.uniform(-0.38, 0.38)) * length
            amp2 = -amp1 * float(rng.uniform(0.4, 1.1)) if rng.random() < 0.55 else amp1 * float(rng.uniform(0.5, 1.0))
            p1 = np.clip(p0 + dv * (0.33 * length) + pv * amp1, 16, 495)
            p2 = np.clip(p0 + dv * (0.67 * length) + pv * amp2, 16, 495)

            ts = np.linspace(0.0, 1.0, 160, dtype=np.float32)[:, None]
            pts = ((1 - ts) ** 3) * p0 + 3 * ((1 - ts) ** 2) * ts * p1 + 3 * (1 - ts) * (ts ** 2) * p2 + (ts ** 3) * p3
            pts_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)

            width_px = float(rng.uniform(1.0, 6.5))
            hmap = np.zeros((512, 512), dtype=np.float32)
            cv2.polylines(hmap, [pts_i], False, 1.0, thickness=max(1, int(round(width_px))), lineType=cv2.LINE_AA)
            defocus = float(rng.uniform(0.4, 2.2)) if (width_px >= 2.5 or rng.random() < 0.45) else 0.0
            if defocus > 0:
                hmap = cv2.GaussianBlur(hmap, (0, 0), defocus)

            loc_l = float(lstar[int(p0[1]), int(p0[0])])
            is_bright = (loc_l < 0.48) or (rng.random() < 0.55)
            alpha_h = np.clip(hmap * float(rng.uniform(0.28, 0.90)), 0.0, 1.0)
            if is_bright:
                h_col = np.array([0.92, 0.91, 0.89], dtype=np.float32) * float(rng.uniform(0.75, 1.0))
            else:
                h_col = np.array([0.10, 0.09, 0.08], dtype=np.float32) * float(rng.uniform(0.40, 1.45))

            # Parallel one-sided drop shadow for bright strands ~60% of the time
            if is_bright and rng.random() < 0.60:
                has_shadow_flag = True
                dx_sh = float(rng.uniform(2.0, 4.5)) * (1.0 if rng.random() < 0.5 else -1.0)
                dy_sh = float(rng.uniform(2.0, 4.5))
                sh_pts = np.rint(pts + np.array([dx_sh, dy_sh], dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
                smap = np.zeros((512, 512), dtype=np.float32)
                cv2.polylines(smap, [sh_pts], False, 1.0, thickness=max(2, int(round(width_px * 1.4))), lineType=cv2.LINE_AA)
                smap = cv2.GaussianBlur(smap, (0, 0), float(rng.uniform(1.0, 2.0)))
                sh_strength = float(rng.uniform(0.18, 0.44))
                dirty = np.clip(dirty * (1.0 - smap[..., None] * sh_strength), 0.0, 1.0)
                shadow_acc = np.maximum(shadow_acc, smap * sh_strength)

            dirty = dirty * (1.0 - alpha_h[..., None]) + np.clip(h_col, 0.0, 1.0)[None, None, :] * alpha_h[..., None]
            hair_acc = np.maximum(hair_acc, alpha_h)

        # Label hair spine + strong shadow core in ch2 (hair) while avoiding edges/protects
        hm = (hair_acc > 0.07) | (shadow_acc > 0.11)
        prot = np.where((hair_acc > 0.04) | (shadow_acc > 0.08), 0.0, prot)
        cat = f"hair_shadow_{'sh' if has_shadow_flag else 'clean'}_{'fdm' if is_fdm else 'mat'}"

    else:
        # Medium & low-contrast soft dust specks (plus occasional thin strand)
        n_specks = int(rng.integers(4, 14))
        for _ in range(n_specks):
            cx = float(rng.uniform(18, 494))
            cy = float(rng.uniform(18, 494))
            sig = float(rng.uniform(1.2, 6.2))
            loc_l = float(lstar[int(cy), int(cx)])
            is_bright = (loc_l < 0.28) or (rng.random() < 0.55)
            dL = float(rng.uniform(0.08, 0.42)) if is_bright else -float(rng.uniform(0.07, min(0.38, loc_l * 0.8 + 0.04)))
            ang = math.radians(float(rng.uniform(0, 180)))
            ecc = float(rng.uniform(1.0, 1.85))
            u = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
            v = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
            g = np.exp(-0.5 * ((u / sig) ** 2 + (v / (sig / ecc)) ** 2))
            col = np.array([1.0, 0.99, 0.96], dtype=np.float32) * lstar_to_srgb_scalar(
                max(0.02, min(0.98, loc_l + dL))
            )
            alp = np.clip(g * float(rng.uniform(0.45, 0.92)), 0.0, 1.0)
            dirty = dirty * (1.0 - alp[..., None]) + col[None, None, :] * alp[..., None]
            m = g > 0.20
            if is_bright:
                bm |= m
            else:
                dm |= m
            prot = np.where(g > 0.08, 0.0, prot)
        cat = f"clean_specks_med_{'fdm' if is_fdm else 'mat'}"

    if rng.random() < 0.6:
        ns = float(rng.uniform(0.001, 0.004))
        dirty = np.clip(dirty + rng.normal(0.0, ns, size=dirty.shape).astype(np.float32), 0.0, 1.0)

    def_any = bm | dm | hm
    prot = np.where(def_any, 0.0, prot)

    rgb_u8 = np.clip(np.rint(dirty * 255.0), 0, 255).astype(np.uint8)
    m4 = np.zeros((512, 512, 4), dtype=np.uint8)
    m4[..., 0] = bm.astype(np.uint8) * 255
    m4[..., 1] = dm.astype(np.uint8) * 255
    m4[..., 2] = hm.astype(np.uint8) * 255
    m4[..., 3] = np.clip(np.rint(prot * 255.0), 0, 255).astype(np.uint8)
    return rgb_u8, m4, cat


def main() -> None:
    p = argparse.ArgumentParser(description="DustGone v0.8.0 Hair+Shadow & Medium-Dust Shard Builder")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--cc0-dir", type=Path, required=True)
    p.add_argument("--visa-dir", type=Path, required=True)
    p.add_argument("--mvtec-tar", type=Path, default=None)
    p.add_argument("--shard-count", type=int, default=3)
    p.add_argument("--shard-size", type=int, default=400)
    p.add_argument("--val-size", type=int, default=120)
    p.add_argument("--seed", type=int, default=202615)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    shards_dir = args.work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    val_path = args.work_dir / "val_compact.npz"

    train_canvases, val_canvases = collect_clean_sources(args.cc0_dir, args.visa_dir, args.mvtec_tar)

    modes = ["hair_shadow"] * 45 + ["clean_specks_med"] * 30 + ["hard_neg"] * 25
    manifest_shards = []

    for s_idx in range(args.shard_count):
        rgb_buf = np.empty((args.shard_size, 512, 512, 3), dtype=np.uint8)
        f3_buf = np.empty((args.shard_size, 512, 512, 3), dtype=np.uint8)
        m4_buf = np.empty((args.shard_size, 512, 512, 4), dtype=np.uint8)
        cats = []
        for i in range(args.shard_size):
            mode = modes[i % len(modes)]
            r_u8, m4_u8, cat = synthesize_tile(train_canvases, mode, rng)
            rgb_buf[i] = r_u8
            f3_buf[i] = compute_extra3_u8(r_u8)
            m4_buf[i] = m4_u8
            cats.append(cat)

        sname = f"shard_{s_idx:03d}.npz"
        fname = f"shard_{s_idx:03d}_feat3.npy"
        np.savez(shards_dir / sname, rgb=rgb_buf, mask4=m4_buf, cats=np.array(cats))
        np.save(shards_dir / fname, f3_buf)
        manifest_shards.append({"file": sname, "count": args.shard_size})
        del rgb_buf, f3_buf, m4_buf
        gc.collect()
        print(f"[Shard] Saved {sname} + {fname} ({args.shard_size} tiles)", flush=True)

    (shards_dir / "shards_manifest.json").write_text(
        json.dumps({"total_samples": args.shard_count * args.shard_size, "shard_size": args.shard_size, "shards": manifest_shards}, indent=2)
    )

    val_rgb = np.empty((args.val_size, 512, 512, 3), dtype=np.uint8)
    val_f3 = np.empty((args.val_size, 512, 512, 3), dtype=np.uint8)
    val_m4 = np.empty((args.val_size, 512, 512, 4), dtype=np.uint8)
    val_cats = []
    for i in range(args.val_size):
        mode = modes[i % len(modes)]
        r_u8, m4_u8, cat = synthesize_tile(val_canvases, mode, rng)
        val_rgb[i] = r_u8
        val_f3[i] = compute_extra3_u8(r_u8)
        val_m4[i] = m4_u8
        val_cats.append(cat)
    np.savez(val_path, rgb=val_rgb, feat3=val_f3, mask4=val_m4, cats=np.array(val_cats))
    print(f"[Val] Saved {val_path} ({args.val_size} tiles)", flush=True)


if __name__ == "__main__":
    main()
