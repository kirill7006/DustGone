# DustGone Benchmark & Diagnostics Report

## 1. Test Environment & Reproducibility

- **Hardware:** Apple M2 Pro (10-core CPU, 16 GB Unified Memory, Metal GPU `Apple M2 Pro`)
- **OS & Toolchain:** macOS `27.2.1` (Build `26B131`), Swift 6.0 Release builds
- **Reproducible Commands:**
  - `swift test`
  - `.build/release/dustgone benchmark testdata/generated/cal --json`
  - `.build/release/dustgone benchmark testdata/generated/eval --json`
  - `./scripts/run_benchmarks.sh --warm-runs 3 --include-batch`
  - `build/Release/DustGone.app/Contents/MacOS/DustGone --gui-functional-test /tmp/dg_gui_final.json`

---

## 2. Detection Quality: Calibration vs Held-Out Evaluation (`testdata/generated/`)

Evaluated in Release mode using frozen parameters (`MaterialProfile` defaults, `.confirmed` candidates). Calibration (`cal`, seed `1001`, 12 x `1280x960` 16-bit TIFFs) was used for tuning; Evaluation (`eval`, seed `2026`, 18 x `1280x960` 16-bit TIFFs) was strictly held out.

| Dataset | Samples | Simple-Surface Obj Precision | All-Surface Obj Precision | Pixel Precision | Pixel Recall | Pixel F1 | Pixel IoU | Dust Recall | Hair Recall | Shield FPs (`text / edge / tex`) | Wall Time | Peak `phys_footprint` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cal` (seed 1001)** | 12 | **0.986** | **0.951** | 0.849 | 0.480 | 0.585 | 0.431 | **0.842** | **0.774** | `0 / 0 / 4` | 6.98 s | 254.3 MB |
| **`eval` (seed 2026, held-out)** | 18 | **0.923** | **0.869** | 0.773 | 0.406 | 0.504 | 0.358 | **0.812** | **0.601** | `0 / 9 / 8` | 10.65 s | 258.0 MB |

- **Simple surfaces** = `mattePlastic`, `glossyPlastic`, `anodizedMetal`.
- **16-Bit & Color Invariance across both `cal` and `eval`:** `outsideMaskDiffs = 0` (`100%` bit-exact invariance outside processed ROIs), `allBitDepthMatch = true`, `allICCMatch = true` across `sRGB`, `Display P3`, `Adobe RGB (1998)`, and `ProPhoto RGB`.

---

## 3. Real-World CC0 / Public Domain Photographs (`testdata/real_samples/`)

Processed with Release Hybrid Config B (`allowML: true`, `adaptive` router):

| Image | Dimensions & Depth | Profile | Confirmed | Uncertain | Breakdown (`bright / dark / hair / smudge`) | Changed Pixels | Detect / Restore / Total (s) | Used LaMa | Outside-Mask Diffs | Export Integrity |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `anodized_carabiners.jpg` | `1600x1200`, 8-bit | `metal` | 18 | 21 | `9 / 3 / 27 / 0` | 3,122 | `0.883 / 0.027 / 0.910` | `false` | `0` | Pass |
| `brushed_metal.jpg` | `4000x2256`, 8-bit | `brushedMetal` | 448 | 4,053 | `906 / 1202 / 2376 / 17` | 47,922 | `5.617 / 0.475 / 6.092` | `false` | `0` | Pass |
| `fdm_3d_print.jpg` | `887x875`, 8-bit | `fdmPrint` | 30 | 104 | `0 / 0 / 134 / 0` | 4,870 | `0.377 / 0.056 / 0.432` | `false` | `0` | Pass |
| `knurled_metal.jpg` | `1991x1120`, 8-bit | `complexTexture` | 23 | 419 | `163 / 194 / 85 / 0` | 3,591 | `1.054 / 0.043 / 1.097` | `false` | `0` | Pass |
| `molded_plastic.jpg` | `1087x1087`, 8-bit | `mattePlastic` | 12 | 145 | `93 / 55 / 9 / 0` | 1,971 | `0.512 / 0.016 / 0.528` | `false` | `0` | Pass |

---

## 4. Stage 3 A/B/C Study: Classical vs Hybrid vs Core ML LaMaFP32 (Swift Release on `eval`)

Evaluated across all 18 held-out `eval` 16-bit TIFFs (`build/models/LaMaFP32.mlmodelc`). All configs achieved **`totalOutsideMaskDiffs = 0`**, **`allBitDepthMatch = true`**, and **`allICCMatch = true`**.

### Experiment 3A: Oracle Ground-Truth Masks (`gtMask`, metrics strictly inside `gtMask`)

| Config | LaMa Used | PSNR (16-bit) | Local SSIM | MAE (16-bit) | RMSE (16-bit) | $\Delta E_{00}$ Mean / P95 | Sharpness Ratio | Seam Jump Ratio | Cold / Warm Mean (s) | Total Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Classical Only** (`allowML=false, .adaptive`) | `0 / 18` | 28.83 dB | 0.8954 | 1,237.3 | 3,152.6 | `1.718 / 18.12` | 1.383 | 1.311 | `0.066 / 0.074` | **1.92 s** |
| **B: Hybrid** (`allowML=true, .adaptive`) | `10 / 18` | 29.49 dB | 0.9167 | 1,051.0 | 2,836.6 | `1.527 / 15.54` | 1.316 | 1.308 | `1.996 / 0.201` (`0.345` LaMa) | **5.98 s** |
| **C: LaMa All Defects** (`allowML=true, .lamaCoreML`) | `18 / 18` | **34.31 dB** | **0.9746** | **675.7** | **1,499.9** | **`1.307 / 8.12`** | 0.732 | 1.441 | `2.857 / 2.687` | 49.14 s |

### Experiment 3B: Full Automatic Pipeline (Detect + Restore on `eval`)

| Config | LaMa Used | Inside `changedMask` PSNR / SSIM / $\Delta E_{00}$ | Inside `gtMask` PSNR / SSIM / $\Delta E_{00}$ | Cold / Warm Mean (s) | Total Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A: Classical Only** | `0 / 18` | `21.79 dB / 0.8005 / 3.217` | `13.43 dB / 0.6187 / 11.587` | `0.510 / 0.516` | **10.40 s** |
| **B: Hybrid** | `4 / 18` | `21.75 dB / 0.7936 / 3.298` | `13.42 dB / 0.6095 / 11.691` | `0.474 / 0.604` (`0.783` LaMa) | **11.86 s** |
| **C: LaMa All Defects** | `18 / 18` | `19.18 dB / 0.7488 / 5.475` | `12.77 dB / 0.5755 / 13.168` | `3.107 / 2.871` | 53.04 s |

*Note on Exp 3A/3B footprint:* The benchmark harness kept all 18 16-bit buffers preloaded in memory (`1,412–2,127 MB` process footprint, dropping `75–514 MB` on `LaMaInpainter.unload()`), whereas streaming CLI `dustgone benchmark` peaked at `254.3 MB` (`cal`) and `258.0 MB` (`eval`).

---

## 5. Python Stage 3: `uint8` Quantization vs Direct `Float32` vs Core ML `Float32`

### Core ML DFT-Matmul Export Equivalence (`big-lama.pt` -> `LaMaFP32.mlmodelc`)
- **DFT Matmul PyTorch vs original PyTorch JIT (`fft_rfft2`):** `MAE = 7.14e-9`, `RMSE = 3.02e-8`, `max_abs_diff = 6.56e-7`, `PSNR = 150.41 dB`
- **Core ML `LaMaFP32.mlmodelc` vs PyTorch JIT:** `MAE = 3.49e-8`, `RMSE = 1.42e-7`, `max_abs_diff = 2.56e-6`, `PSNR = 136.98 dB`

### 8 Representative `512x512` 16-Bit Crops from `eval` (`sRGB`, `Display P3`, `ProPhoto RGB`)

| Runner | Cold (ms) | Warm Median (ms) | Warm Mean (ms) | Masked PSNR | Masked SSIM | Masked MAE | Masked RMSE | $\Delta E_{00}$ Mean / P95 | Unmasked Crop MAE (16-bit) | Unique 16-bit R Levels (`Clean -> Crop`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mps_uint8` (IOPaint-style)** | 658.8 | 218.2 | 229.9 | 42.70 dB | 0.9874 | 0.00606 | 0.00939 | `1.021 / 2.256` | **64.26 u16** (`maxErr=128`) | `26,734.9 -> 177.9` (**99.3% collapsed**) |
| **`mps_fp32` (Direct Float32)** | 473.7 | 231.4 | 242.3 | **42.86 dB** | **0.9881** | **0.00600** | **0.00935** | **`0.969 / 2.216`** | **0.0 u16** (`0` err) | `26,734.9 -> 26,734.9` (100% preserved) |
| **`coreml_fp32` (`LaMaFP32`)** | **389.2** | **197.3** | **198.0** | **42.86 dB** | **0.9881** | **0.00600** | **0.00935** | **`0.969 / 2.216`** | **0.0 u16** (`0` err) | `26,734.9 -> 26,734.9` (100% preserved) |

- Combined Python benchmark Peak RSS: `949.8 MB` (`mps_fp32` allocated `392.1 MB`; isolated Core ML Peak RSS `676.9 MB`).

---

## 6. Resolution Scaling Benchmarks (12 MP – 60 MP 16-Bit TIFFs)

Measured sequentially via `./scripts/run_benchmarks.sh --warm-runs 3` + `/usr/bin/time -l` (full `load + detect + restore + 16-bit LZW TIFF export`):

- **Idle Footprints:** `DustGone.app` (GUI idle) = **48.00 MB** (`/usr/bin/footprint`), `dustgone doctor` CLI = **1.80 MB**.

| Resolution | Dimensions | File Size | Profile | Analyze (s) | Cold Clean (s) | Warm Median (s) | Warm P95 (s) | Restore-Only Median (s) | Peak `phys_footprint` | Peak RSS |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **12 MP** | `4242x2828` | 69 MB | `brushedMetal` | 5.62 s | 6.19 s | **6.200 s** | 6.209 s | 0.0412 s | **921.6 MB** | 928.6 MB |
| **24 MP** | `6000x4000` | 137 MB | `fdmPrint` | 11.75 s | 12.95 s | **12.840 s** | 12.858 s | 0.0551 s | **1,132.0 MB** | 1,139.2 MB |
| **45 MP** | `8256x5504` | 260 MB | `metal` | 20.23 s | 22.69 s | **22.690 s** | 22.798 s | 0.0788 s | **1,487.4 MB** | 1,495.1 MB |
| **60 MP** | `9504x6336` | 345 MB | `mattePlastic` | 27.50 s | 30.81 s | **30.770 s** | 31.085 s | 0.1224 s | **1,746.6 MB** | 1,753.9 MB |

All 4 resolutions stayed well below the 2 GB classical RAM budget (`1.71 GiB` max at 60 MP), and 24 MP completed in `12.84s` (< 15s target).

---

## 7. Batch Throughput Benchmarks (10, 20, and 50 Images)

Measured sequentially using Release `dustgone batch` on `1280x960` 16-bit TIFFs (`7.0 MB` each, `mattePlastic`, `tiff-lzw`, adaptive concurrency = `4`):

| Batch Size | Completed / Failed | Batch Elapsed (s) | Wall (s) | Sec / Image | Throughput | Pre `phys_footprint` | During Range (`/usr/bin/footprint`) | `BatchSummary` Peak | Process Peak (`time -l`) | Lingering Processes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | `10 / 0` | 1.863 s | 1.87 s | 0.186 s | 322.1 img/min | 1.81 MB | `228–602 MB` | 461.36 MB | 695.53 MB | **0** |
| **20** | `20 / 0` | 3.227 s | 3.23 s | 0.161 s | 371.8 img/min | 1.81 MB | `242–596 MB` | 555.10 MB | 715.67 MB | **0** |
| **50** | `50 / 0` | 8.178 s | 8.19 s | 0.164 s | 366.8 img/min | 1.83 MB | `214–611 MB` | 596.80 MB | 722.38 MB | **0** |

Memory stayed flat (~`460–611 MB` sampled) from 10 through 50 images with zero accumulation.

---

## 8. Memory, Leak & Lifecycle Diagnostics

### `/usr/bin/leaks --atExit` (Release Binaries)
- **20-Image Batch (`dustgone batch`):** `0 leaks for 0 total leaked bytes` (`2,402 nodes malloced for 394 KB`, exit footprint `382.4 MB`, peak `724.9 MB`).
- **2-Cycle 60 MP Sequential Batch (`dustgone batch --concurrency 1`):** `0 leaks for 0 total leaked bytes` (`2,384 nodes malloced for 934 KB`, `BatchSummary` peak `1,510.0 MiB`, `leaks` peak `2.1 GB` including MallocStackLogging).
- **Core ML `LaMaFP32.mlmodelc` Lifecycle (`preload -> inpaint -> unload`):**
  - `0 leaks for 0 total leaked bytes` (`20,838 nodes malloced for 2,891 KB`).
  - Footprint progression: `3.95 MB` (baseline) -> `189.70 MB` (load+detect) -> `53.38 MB` (after `preload()`) -> `691.44 MB` (after inference, peak `713.6 MB`) -> **`382.86 MB`** (after `unload()`, `-308.58 MB` immediate drop; `142.9 MB` at exit).

### Live Process `/usr/bin/footprint` & `/usr/bin/vmmap -summary` (24 MP Classical Run)
- `/usr/bin/footprint`: `Footprint: 782 MB` (`775 MB` Malloc Large, `3.6 MB` Malloc Small, `0 B` Swapped).
- `/usr/bin/vmmap -summary`: `RESIDENT 1.1G`, `DIRTY 782.3M`, `SWAPPED 0K`, `Malloc Large 308.7M + Malloc Large (empty) 474.2M`.

### GUI End-to-End Functional Test & Cancellation Verification
- `build/Release/DustGone.app/Contents/MacOS/DustGone --gui-functional-test`: **`passed: true`** in `3.69s`:
  - `imageWidth: 1280, imageHeight: 960, sourceBitDepth: 16`, `autoCandidateCount: 14`, `semiAutoUncertainCount: 2`
  - Manual revision deltas (`brush`, `eraser`, `spotHeal`, `hairTrace`): all `1`
  - `splitModeVerified: true`, `undoRedoVerified: true`, `batchCompletedCount: 3`, `batchCancelledVerified: true`
  - `exportOutsideMaskDiffCount: 0`, `exportBitDepthMatch: true`, `exportICCProfileByteMatch: true`, `exportIntegrityPassed: true`

### Energy / Power Telemetry Limitation
- `/usr/bin/powermetrics -n 1` exited with `powermetrics must be invoked as the superuser`. Because no privileged (`sudo`) commands are run, hardware wattage telemetry could not be captured; `ProcessInfo.thermalState` remained `.nominal` throughout all benchmarks.

---

## 9. Disk & Bundle Sizes

| Artifact | Measured Size |
| :--- | :---: |
| `build/Release/DustGone.app` (universal/arm64 bundle + CLI helper + icon + EN/RU `.lproj`) | **6.5 MB** |
| `.build/release/dustgone` (standalone CLI + MCP binary) | **1.8 MB** |
| `build/models/LaMaFP32.mlmodelc` (optional Core ML Float32 model) | **195 MB** (`195.44 MB`) |
| `testdata/real_samples/` (5 CC0/PD real photographs) | **3.2 MB** |
| `testdata/examples/` (5 before/after crop comparisons) | **880 KB** |
| `docs/screenshots/` (4 Light/Dark EN/RU & Split UI screenshots) | **3.4 MB** |
