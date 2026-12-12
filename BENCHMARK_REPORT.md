# DustGone Benchmark & Diagnostics Report (`v0.2.0`)

## 1. Test Environment & Reproducibility

- **Hardware:** Apple M2 Pro (10-core CPU, 16 GB Unified Memory, Metal GPU `Apple M2 Pro`, Apple Neural Engine)
- **OS & Toolchain:** macOS `27.2.1` (Build `26B131`), Swift 6.0 Release builds
- **Reproducible Commands:**
  - `swift test`
  - `.build/release/dustgone benchmark testdata/generated/eval_v1 --json`
  - `.build/release/dustgone benchmark testdata/generated/test_v2 --json`
  - `./scripts/run_benchmarks.sh --warm-runs 3 --include-batch`
  - `build/Release/DustGone.app/Contents/MacOS/DustGone --gui-functional-test /tmp/dg_v020_gui_final.json`
  - `.bench-venv/bin/python scripts/compare_open_source.py --dataset testdata/generated/eval_v1`

---

## 2. Two-Stage ANE Cascade Progression (`val_v2`, Iter 0 → Iter 4)

Measured in Release mode on `val_v2` (16 x `1280x960` 16-bit TIFFs). `DualScaleDefectNet` (`130,828` parameters, `294.4 KB` FP16 `DustClassifierANE.mlpackage`, `304.6 KB` compiled `.mlmodelc`) was trained on `train_v2` + `real_dev` proposals without ever touching `eval_v1`, `test_v2`, or `real_test`.

| Iteration | Classifier | Best Val Acc / Prec / Rec (`T`) | Simple Obj Prec | Matte/Glossy Obj Prec | All Obj Prec | Obj Recall | Dust Recall | Hair Recall | Shield FPs (`text / edge / tex`) | PSNR (16-bit) | Local SSIM | $\Delta E_{00}$ Mean | Seam Jump | Peak `phys_footprint` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Iter 0 (`v0.1.0` flags off)** | Pure-Swift baseline | — | 0.549 | 0.612 | 0.623 | 0.686 | 0.739 | 0.664 | `33 / 10 / 10` | 18.42 dB | 0.6969 | 6.523 | 1.191 | 284.3 MB |
| **Iter 1 (pre-95)** | `DustClassifierANE` (90.4K) | `0.934 / 0.891 / 0.510` (`T=0.855`) | 0.904 | 0.936 | 0.807 | 0.495 | 0.526 | 0.511 | `5 / 2 / 8` | 19.29 dB | 0.6924 | 6.544 | 1.233 | 1,018.3 MB |
| **Iter 1c (post-95)** | `DustClassifierANE` (90.4K) | `0.934 / 0.891 / 0.510` (`T=0.855`) | 0.870 | 0.867 | 0.873 | 0.686 | 0.718 | 0.744 | `4 / 6 / 3` | 18.91 dB | 0.7166 | 6.215 | 1.216 | 787.2 MB |
| **Iter 2** | `DustClassifierANE` (130.8K) | `0.941 / 0.878 / 0.672` (`T=0.850`) | 0.883 | 0.914 | 0.880 | 0.752 | 0.789 | 0.759 | `2 / 5 / 4` | 19.36 dB | 0.7362 | 5.858 | 1.203 | 871.6 MB |
| **Iter 3 (Classical)** | `DustClassifierANE` (130.8K) | `0.953 / 0.861 / 0.595` (`T=1.020`) | **0.917** | 0.889 | 0.868 | 0.740 | 0.768 | 0.735 | `3 / 6 / 5` | 19.48 dB | 0.7383 | 5.894 | 1.174 | 891.9 MB |
| **Iter 3 (+ MicroInpaint)** | `DustClassifierANE` (130.8K) | `0.953 / 0.861 / 0.595` (`T=1.020`) | **0.917** | 0.889 | 0.868 | 0.740 | 0.768 | 0.735 | `3 / 6 / 5` | 19.59 dB | 0.7339 | 5.849 | 1.185 | 959.7 MB |
| **Iter 4 (`v0.2.0` final)** | `DustClassifierANE` (130.8K) | `0.947 / 0.841 / 0.628` (`T=0.950`) | 0.911 | **0.910** | 0.849 | **0.780** | **0.812** | **0.798** | `5 / 8 / 8` | **19.96 dB** | **0.7478** | **5.686** | **1.159** | 892.6 MB |

---

## 3. Locked Held-Out Synthetic Benchmarks (`eval_v1` & `test_v2`)

Evaluated in Release mode on `5d157aa` (commit `v0.2.0`) with zero parameter tuning against held-out splits. Across **all** runs below: `totalOutsideMaskDiffs = 0`, `allBitDepthMatch = true`, and `allICCMatch = true` (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto RGB`).

### `eval_v1` (18 x `1280x960` 16-bit TIFFs): `v0.1.0` vs `v0.2.0`

| Configuration | Core ML ANE | Simple Obj Prec | Matte/Glossy Obj Prec | All Obj Prec | Obj Recall | Dust Recall | Hair Recall | Pixel F1 / IoU | Shield FPs (`text / edge / tex`) | PSNR (16-bit) | Local SSIM | $\Delta E_{00}$ Mean / P95 | Sharpness Ratio | Seam Jump | Wall Time | Peak `phys_footprint` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.1.0` (flags off)** | `false` | 0.927 | 0.951 | **0.875** | 0.650 | 0.750 | 0.559 | `0.495 / 0.352` | `0 / 6 / 6` (`27` FP) | 13.25 dB | 0.6216 | `12.021 / 73.823` | 16.038 | 8.723 | 13.92 s | 283.2 MB |
| **`v0.2.0` (final default)** | `true` | **0.983** | **1.000** | 0.868 | **0.764** | **0.816** | **0.725** | **`0.525 / 0.385`** | `5 / 8 / 6` (`38` FP) | **14.20 dB** | **0.6989** | **`9.711 / 73.693`** | **12.502** | **6.608** | 17.32 s | 345.2 MB |

- **Key `v0.2.0` gains on `eval_v1`:** Hair recall jumped `+16.6 pp` (`0.559 → 0.725`), dust recall `+6.6 pp` (`0.750 → 0.816`), simple-surface object precision reached `0.983` (`matte/glossy = 1.000`), SSIM improved `+0.0773`, PSNR `+0.96 dB`, mean $\Delta E_{00}$ dropped `12.021 → 9.711`, and seam jump dropped `8.723 → 6.608`.

### `test_v2` (24 x `1280x960` 16-bit TIFFs, harder curves/halos/textures): `v0.1.0` vs `v0.2.0` vs Block D Ablation

| Configuration | Core ML ANE | MicroInpaint | Simple Obj Prec | Matte/Glossy Obj Prec | All Obj Prec | Obj Recall | Dust Recall | Hair Recall | Shield FPs (`text / edge / tex`) | PSNR (16-bit) | Local SSIM | $\Delta E_{00}$ Mean / P95 | Sharpness Ratio | Seam Jump | Wall Time | Peak `phys_footprint` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.1.0` (flags off)** | `false` | `false` | 0.692 | 0.601 | 0.732 | 0.652 | 0.633 | 0.768 | `39 / 9 / 12` (`180` FP) | 17.49 dB | 0.6990 | `6.996 / 44.797` | 7.171 | 1.365 | 22.93 s | 275.6 MB |
| **`v0.2.0` (final default)** | `true` | `false` | **0.835** | **0.803** | **0.818** | **0.695** | **0.694** | **0.820** | `9 / 16 / 12` (`92` FP) | **19.11 dB** | **0.7553** | **`5.904 / 56.309`** | **5.848** | **1.250** | 35.44 s | 331.9 MB |
| **`v0.2.0` + `MicroInpaintFP32`** *(pre-final ablation)* | `true` | `true` | 0.811 | 0.781 | 0.807 | 0.690 | 0.695 | 0.820 | `8 / 20 / 12` (`96` FP) | 18.88 dB | 0.7448 | `5.971 / 40.545` | 8.122 | 1.273 | 43.18 s | 1,374.3 MB |

*(Note: `v0.2.0 + MicroInpaintFP32` was measured on the pre-final linear-light build where classical baseline scored `18.69 dB / SSIM 0.7514 / dE2000 6.054 / 1,279.8 MB`.)*

### Block D (`MicroInpaintFP32.mlmodelc`, 13.76 MB) Ablation Verdict
- On `val_v2` (Iter 3), enabling `MicroInpaintFP32` raised PSNR by `+0.107 dB` (`19.48 → 19.59 dB`) and lowered mean $\Delta E_{00}$ (`5.894 → 5.849`), while lowering local SSIM (`0.7383 → 0.7339`), increasing sharpness ratio (`1.880 → 2.530`), increasing boundary seam jump (`1.174 → 1.185`), and adding `+67.8 MB` footprint (`891.9 → 959.7 MB`).
- On `test_v2`, enabling `MicroInpaintFP32` lowered P95 $\Delta E_{00}$ (`56.42 → 40.54`) and nudged PSNR (`18.69 → 18.88 dB`), at the cost of lower SSIM (`0.7514 → 0.7448`), higher sharpness ratio (`5.768 → 8.122`), higher seam jump (`1.262 → 1.273`), and `+94.5 MB` peak footprint (`1,279.8 → 1,374.3 MB`).
- **Verdict:** Shipped strictly as an **opt-in** flag (`--allow-micro-inpaint`); default `v0.2.0` uses the pure Swift/Accelerate linear-light `DirectionalInpainter` + `PoissonBlender` + `SensorNoiseModel` path, which achieves higher SSIM, lower seam jumps, and lower memory without requiring the `13.76 MB` model.

---

## 4. Locked Real-World Held-Out Split (`real_test`, 6 CC0/PD Photographs)

Measured on `5d157aa` Release `dustgone clean` (`useANECascade=true`, `haloRefinementStrength=0.75`, `linearLightRestoration=true`, `usedLaMa=false`):

| Image (`real_test`) | Dimensions | Profile | `v0.1.0` Detected / Applied | `v0.2.0` Detected (`Conf / Unc`) | `v0.2.0` Breakdown (`bright / dark / hair / smudge`) | `v0.2.0` Changed Pixels | `v0.2.0` Engine / Wall (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `anodized_rings_macro.jpg` | `2124x3191` | `metal` | `1,926 / 497` | `1,679` (`1,554 / 125`) | `842 / 485 / 161 / 191` | 617,648 | `27.086 / 31.044` |
| `aqua_dusty_metal.jpg` | `1774x1774` | `metal` | `5,554 / 1,473` | `780` (`723 / 57`) | `56 / 0 / 0 / 724` | 428,627 | `13.987 / 16.758` |
| `coarse_matte_plastic.jpg` | `993x993` | `mattePlastic` | `2,481 / 772` | **`4`** (`2 / 2`) | `0 / 1 / 3 / 0` | **1,998** | **`0.029 / 0.959`** |
| `ic_laser_markings.jpg` | `1920x1440` | `mattePlastic` | `552 / 184` | `423` (`360 / 63`) | `126 / 86 / 171 / 40` | 171,250 | `5.455 / 7.505` |
| `pale_blue_plastic.jpg` | `1132x1132` | `mattePlastic` | `778 / 76` | `363` (`179 / 184`) | `3 / 0 / 3 / 357` | 20,921 | `0.892 / 1.962` |
| `woven_fabric_macro.jpg` | `1920x1440` | `complexTexture` | `1,410 / 701` | `724` (`662 / 62`) | `53 / 273 / 390 / 8` | 219,786 | `10.232 / 12.604` |

Notice on coarse clean plastic (`coarse_matte_plastic.jpg`), the ANE cascade eliminated `> 99%` of texture false positives (`2,481` raw proposals in `v0.1.0` → `4` in `v0.2.0`, cutting elapsed time from `1.715s` to `0.029s`).

---

## 5. Head-to-Head Open-Source Comparative Benchmarks (`scripts/compare_open_source.py`)

Measured on `eval_v1` (18 16-bit TIFFs), `test_v2` (24 16-bit TIFFs), and `real_test` (6 real photographs) with isolated RSS measurements (`[auto]` uses each tool's native detector or DustGone's masks for inpainting-only baselines; `[oracle]` feeds ground-truth `gtMask` to measure pure restoration ceiling).

### 5A. `eval_v1` (18 x `1280x960` 16-bit TIFFs)

| System / Baseline | Mode | Obj Prec / Rec / F1 | Dust / Hair Rec | Shield FPs (any) | Outside-Mask Diffs | Unique 16-bit Levels (`ROI / GT`) | PSNR (16-bit) | Local SSIM | $\Delta E_{00}$ Mean / P95 | Seam Jump | Wall (s) | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DustGone v0.2.0` (Swift Release)** | `auto` | **`0.868 / 0.764 / 0.813`** | **`0.816 / 0.725`** | **19** (`38` total FP) | **`0`** | **16-bit native** | 14.20 dB | 0.6989 | `9.711 / 73.693` | 6.608 | 17.32 s | **345.2 MB** |
| **`ishaanpilar/pristine` (bright)** | `auto` | `0.425 / 0.460 / 0.422` | `0.553 / 0.292` | 190 | **21,494,519** | `218.4 / 31,605.9` (8-bit!) | 16.30 dB | 0.4884 | `8.067 / 53.659` | 1.091 | 24.65 s | 1,126.6 MB |
| **`ishaanpilar/pristine` (both)** | `auto` | `0.621 / 0.320 / 0.377` | `0.400 / 0.197` | 99 | **22,013,110** | `184.8 / 7,965.1` (8-bit!) | 22.23 dB | 0.7170 | `4.199 / 64.949` | 3.985 | 43.51 s | 1,028.8 MB |
| **OpenCV `TELEA` (`cv2`)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(23)* | `0` | `201.7 / 10,488.2` (8-bit!) | 23.13 dB | 0.7383 | `4.059 / 50.933` | 3.015 | 0.27 s | 977.0 MB |
| **OpenCV `NS` (`cv2`)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(23)* | `0` | `198.4 / 10,488.2` (8-bit!) | 22.76 dB | 0.7540 | `3.842 / 62.013` | 1.979 | 0.29 s | 979.2 MB |
| **`skimage` Biharmonic (`Float32`)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(23)* | `0` | `10,611.8 / 10,488.2` | 23.29 dB | 0.7752 | `3.393 / 54.510` | 1.782 | 0.86 s | 1,019.6 MB |
| **IOPaint / `Big-LaMa` (`uint8`)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(23)* | `0` | `209.9 / 10,488.2` (8-bit!) | **23.62 dB** | **0.9154** | `2.607 / 57.716` | 2.838 | 18.69 s | 1,397.8 MB |
| **`Big-LaMa` (`Float32` Core ML)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(23)* | `0` | **`11,758.3 / 10,488.2`** | 23.60 dB | 0.9153 | **`2.562 / 57.238`** | 2.824 | 18.52 s | 1,399.8 MB |
| **OpenCV `TELEA` (`oracle` GT)** | `oracle` | — | — | — | `0` | `187.6 / 9,192.6` | 26.24 dB | 0.8038 | `2.902 / 22.824` | 1.857 | 0.20 s | 944.0 MB |
| **OpenCV `NS` (`oracle` GT)** | `oracle` | — | — | — | `0` | `183.4 / 9,192.6` | 27.01 dB | 0.8255 | `2.471 / 21.610` | 1.211 | 0.20 s | 940.1 MB |
| **`skimage` Biharmonic (`oracle` GT)** | `oracle` | — | — | — | `0` | `9,333.3 / 9,192.6` | 28.50 dB | 0.8487 | `2.000 / 17.526` | 1.058 | 0.60 s | 945.8 MB |
| **`Big-LaMa` (`uint8`, `oracle` GT)** | `oracle` | — | — | — | `0` | `198.1 / 9,192.6` | **34.29 dB** | 0.9718 | `1.493 / 10.217` | 1.461 | 21.13 s | 1,239.1 MB |
| **`Big-LaMa` (`Float32`, `oracle` GT)** | `oracle` | — | — | — | `0` | **`10,386.3 / 9,192.6`** | 34.25 dB | **0.9719** | **`1.439 / 10.149`** | 1.456 | 19.72 s | 1,375.8 MB |

### 5B. `test_v2` (24 x `1280x960` 16-bit TIFFs)

| System / Baseline | Mode | Obj Prec / Rec / F1 | Dust / Hair Rec | Shield FPs (any) | Outside-Mask Diffs | Unique 16-bit Levels (`ROI / GT`) | PSNR (16-bit) | Local SSIM | $\Delta E_{00}$ Mean / P95 | Seam Jump | Wall (s) | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DustGone v0.2.0` (Swift Release)** | `auto` | **`0.818 / 0.695 / 0.752`** | **`0.694 / 0.820`** | **37** (`92` total FP) | **`0`** | **16-bit native** | 19.11 dB | 0.7553 | `5.904 / 56.309` | **1.250** | 35.44 s | **331.9 MB** |
| **`ishaanpilar/pristine` (bright)** | `auto` | `0.295 / 0.327 / 0.293` | `0.382 / 0.242` | 381 | **28,637,484** | `205.5 / 30,485.8` | 18.50 dB | 0.5326 | `7.292 / 54.480` | 2.051 | 30.30 s | 1,232.9 MB |
| **`ishaanpilar/pristine` (both)** | `auto` | `0.244 / 0.217 / 0.211` | `0.301 / 0.094` | 173 | **29,308,831** | `191.2 / 11,035.3` | **23.57 dB** | 0.7324 | `4.554 / 43.740` | 2.981 | 53.75 s | 1,140.8 MB |
| **OpenCV `TELEA` (`auto`)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(22)* | `0` | `196.5 / 16,894.4` | 21.90 dB | 0.6617 | `5.099 / 59.562` | 2.221 | 0.77 s | 1,127.2 MB |
| **OpenCV `NS` (`auto`)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(22)* | `0` | `197.0 / 16,894.4` | 21.82 dB | 0.6696 | `5.005 / 70.964` | 1.192 | 0.97 s | 1,121.9 MB |
| **`skimage` Biharmonic (`auto`)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(22)* | `0` | `17,266.0 / 16,894.4` | 22.32 dB | 0.6915 | `5.332 / 56.860` | 1.581 | 2.67 s | 1,293.5 MB |
| **IOPaint / `Big-LaMa` (`uint8`, `auto`)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(22)* | `0` | `214.0 / 16,894.4` | 22.09 dB | 0.7804 | `4.667 / 65.677` | 2.338 | 30.13 s | 1,382.5 MB |
| **`Big-LaMa` (`Float32`, `auto`)** | `auto` | *(DustGone mask)* | *(DustGone)* | *(22)* | `0` | **`16,894.3 / 16,894.4`** | 22.10 dB | **0.7814** | **`4.616 / 65.173`** | 2.322 | 28.99 s | 1,529.5 MB |
| **OpenCV `TELEA` (`oracle` GT)** | `oracle` | — | — | — | `0` | `197.4 / 15,249.8` | 26.04 dB | 0.7635 | `3.305 / 38.331` | 1.493 | 0.45 s | 1,060.1 MB |
| **OpenCV `NS` (`oracle` GT)** | `oracle` | — | — | — | `0` | `199.8 / 15,249.8` | 26.35 dB | 0.7760 | `3.045 / 38.379` | 0.966 | 0.52 s | 1,063.0 MB |
| **`skimage` Biharmonic (`oracle` GT)** | `oracle` | — | — | — | `0` | `18,144.2 / 15,249.8` | 26.50 dB | 0.7938 | `3.582 / 41.007` | 0.935 | 1.51 s | 1,070.7 MB |
| **`Big-LaMa` (`uint8`, `oracle` GT)** | `oracle` | — | — | — | `0` | `214.7 / 15,249.8` | 34.02 dB | 0.9613 | `1.582 / 11.120` | 1.382 | 29.47 s | 1,492.0 MB |
| **`Big-LaMa` (`Float32`, `oracle` GT)** | `oracle` | — | — | — | `0` | **`17,484.6 / 15,249.8`** | **34.03 dB** | **0.9618** | **`1.515 / 11.016`** | 1.373 | 29.56 s | 1,492.9 MB |

### 5C. `real_test` (6 Real-World Photographs) Open-Source Baselines

| System / Baseline | Wall (s) | Mean (s/img) | Peak RSS | Mean Detected Pixels | Outside-Mask Diffs | Mean Unique 16-bit Levels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ishaanpilar/pristine` (bright)** | 30.71 s | 5.119 s | 1,572.4 MB | 35,271.5 | **518,374** | 163.3 |
| **`ishaanpilar/pristine` (both)** | 48.98 s | 8.164 s | 2,229.7 MB | 21,461.5 | **230,543** | 184.0 |
| **OpenCV `TELEA` (`auto`)** | 3.63 s | 0.605 s | 1,577.7 MB | 225,549.8 | `0` | 151.5 |
| **OpenCV `NS` (`auto`)** | 3.86 s | 0.644 s | 1,578.1 MB | 225,549.8 | `0` | 156.0 |
| **`skimage` Biharmonic (`auto`)** | 13.24 s | 2.207 s | 1,578.0 MB | 225,549.8 | `0` | 33,855.3 |
| **IOPaint / `Big-LaMa` (`uint8`, `auto`)** | 36.71 s | 6.119 s | 1,571.0 MB | 225,549.8 | `0` | 182.8 |
| **`Big-LaMa` (`Float32`, `auto`)** | 36.61 s | 6.101 s | 1,577.9 MB | 225,549.8 | `0` | **35,524.3** |

*(Note on `compare_open_source.py` vs Swift `QualityEvaluator` metrics: in `compare_open_source.py`, restoration PSNR/SSIM/$\Delta E_{00}$ are computed over the union of `eval_mask` (`gtMask` $\cup$ `detectedMask`), whereas Swift `dustgone benchmark` evaluates `QualityEvaluator` inside `gtMask` for full-pipeline runs.)*

### Key Comparative Findings
1. **Detection & Shield Superiority:** On `eval_v1` and `test_v2`, DustGone v0.2.0 outperforms `ishaanpilar/pristine` by **`+0.39 to +0.54` Object F1** (`0.813` vs `0.422` on `eval_v1`; `0.752` vs `0.293` on `test_v2`), achieves **`3.4×–8.7×` higher hair recall** (`0.820` vs `0.094–0.242` on `test_v2`), and cuts shield false positives by **`5×–10×`** (`19–37` vs `99–381`).
2. **Bit-Exact Invariance & 16-bit Precision:** `pristine` overwrites the entire frame through `uint8` normalization, corrupting **21.5M–29.3M outside-mask pixels** per dataset and collapsing `> 30,000` 16-bit levels down to `~185–237`. OpenCV `TELEA`/`NS` and IOPaint-style `Big-LaMa uint8` likewise collapse ROI tonal precision to `~183–215` levels. DustGone's native Float32 ROI pipeline and optional `LaMaFP32` preserve full 16-bit tonal resolution (`10,386–35,524` levels) with **`0` outside-mask diffs**.

---

## 6. Resolution Scaling Benchmarks (12 MP – 60 MP 16-Bit TIFFs)

Measured sequentially on `5d157aa` via `./scripts/run_benchmarks.sh --warm-runs 3 --include-batch`:

- **Idle Footprints:** `DustGone.app` (GUI idle) = **64.00 MB** (`/usr/bin/footprint`), `dustgone doctor` CLI = **1.88 MB**.

| Resolution | Dimensions | Profile | Analyze (s) | Cold Clean (s) | Warm Median (s) | Warm P95 (s) | Restore-Only Median (s) | Peak `phys_footprint` | Peak RSS |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **12 MP** | `4242x2828` | `brushedMetal` | 3.32 s | 4.41 s | **4.440 s** | 4.449 s | 0.6245 s | **1,466.9 MB** | 1,475.0 MB |
| **24 MP** | `6000x4000` | `fdmPrint` | 5.41 s | 9.69 s | **9.760 s** | 9.787 s | 3.0848 s | **1,626.6 MB** | 1,619.9 MB |
| **45 MP** | `8256x5504` | `metal` | 9.23 s | 11.74 s | **11.710 s** | 11.764 s | 0.3050 s | **2,029.2 MB** | 2,037.0 MB |
| **60 MP** | `9504x6336` | `mattePlastic` | 12.51 s | 16.25 s | **16.250 s** | 16.322 s | 0.6708 s | **2,237.7 MB** | 2,245.4 MB |

Compared to `v0.1.0`, end-to-end wall time improved dramatically across all resolutions: **12 MP `6.20s → 4.44s`**, **24 MP `12.84s → 9.76s`**, **45 MP `22.69s → 11.71s`**, and **60 MP `30.77s → 16.25s`** (`1.89×` faster at 60 MP).

---

## 7. Batch Throughput Benchmarks (10, 20, and 50 Images)

Measured sequentially via `dustgone batch` on `1280x960` 16-bit TIFFs (`mattePlastic`, `tiff-lzw`, `ResourceGovernor` concurrency = `4`, ANE Core ML classifier active):

| Batch Size | Completed / Failed | Batch Elapsed (s) | Sec / Image | `BatchSummary` Peak | Process Peak (`time -l`) | Lingering Processes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | `10 / 0` | 2.642 s | 0.264 s | 520.69 MB | 814.72 MB | **0** |
| **20** | `20 / 0` | 4.410 s | 0.221 s | 540.35 MB | 840.13 MB | **0** |
| **50** | `50 / 0` | 10.906 s | 0.218 s | 528.58 MB | 809.63 MB | **0** |

Peak memory stayed completely flat (`520.7–540.4 MB` `BatchSummary` peak, `809.6–840.1 MB` process peak) from 10 through 50 images with zero memory accumulation.

---

## 8. Memory, Leak & GUI Diagnostics

### `/usr/bin/leaks --atExit` & `/usr/bin/footprint`
- **20-Image Batch (`dustgone batch` + ANE Core ML `DustClassifierANE`):**
  - `Process 9057: 5642 nodes malloced for 5605 KB`
  - **`Process 9057: 0 leaks for 0 total leaked bytes.`**
  - Physical footprint at exit: `465.6 MB`; peak: `849.8 MB`; **0** lingering child processes (`pgrep -fl "dustgone|DustGone"` empty).
- **24 MP Live `/usr/bin/footprint` (`perf_24MP_6000x4000`, `fdmPrint`):**
  - Peaked at **`1,399 MB`** during Stage 1/2 detection, settled to **`921–1,060 MB`** during restoration and export, and exited cleanly with `0` lingering processes.

### GUI End-to-End Functional Test (`DustGone.app --gui-functional-test`)
- **`passed: true`** in **`8.64 s`** (`cal_01_mattePlastic_sRGB`, `1280x960`, `sourceBitDepth: 16`):
  - `aneClassifierAvailable: true`, `aneCascadeVerified: true`, `classifierScoreCount: 14`, `semanticClassPresent: true`
  - `haloRefinementToggleVerified: true`, `linearLightToggleVerified: true`
  - `autoCandidateCount: 14`, `brushRevisionDelta: 1`, `eraserRevisionDelta: 1`, `spotHealRevisionDelta: 1`, `hairTraceRevisionDelta: 1`
  - `splitModeVerified: true`, `undoRedoVerified: true`, `batchCompletedCount: 3`, `batchCancelledVerified: true`
  - `exportOutsideMaskDiffCount: 0`, `exportBitDepthMatch: true`, `exportICCProfileByteMatch: true`, `exportIntegrityPassed: true`

---

## 9. Disk & Bundle Sizes

| Artifact | Measured Size |
| :--- | :---: |
| `build/Release/DustGone.app` (arm64 bundle + CLI helper + icon + EN/RU `.lproj` + compiled `DustClassifierANE.mlmodelc`) | **8.28 MB** (`8,677,599` bytes) |
| `.build/release/dustgone` (standalone CLI + MCP binary) | **2.46 MB** (`2,583,288` bytes) |
| `Sources/DustGoneCore/Resources/DustClassifierANE.mlpackage` | **294.4 KB** (`301,448` bytes) |
| `DustClassifierANE.mlmodelc` (compiled inside `.app`) | **304.6 KB** (`311,907` bytes) |
| `build/models/MicroInpaintFP32.mlmodelc` (optional opt-in Block D model) | **13.76 MB** (`14,426,062` bytes) |
| `testdata/real_samples/` (13 CC0/PD real photographs) | **9.43 MiB** |
| `testdata/examples/` (9 before/after & `v0.1.0` vs `v0.2.0` comparison crops) | **2.3 MB** |
