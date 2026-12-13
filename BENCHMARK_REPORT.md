# DustGone Benchmark & Diagnostics Report (`v0.3.0`)

## 1. Test Environment & Reproducibility

- **Hardware:** Apple M2 Pro (10-core CPU, 16 GB Unified Memory, Metal GPU `Apple M2 Pro`, Apple Neural Engine)
- **OS & Toolchain:** macOS `27.2.1` (Build `26B131`), Swift 6.0 Release builds
- **Primary Release CLI Binary:** `build/Release/DustGone.app/Contents/Helpers/dustgone` (bundled `DustSegANE.mlmodelc` + `DustClassifierANE.mlmodelc`)
- **Reproducible Commands:**
  - `swift test`
  - `build/Release/DustGone.app/Contents/Helpers/dustgone doctor --json`
  - `./scripts/run_benchmarks.sh --warm-runs 3 --include-batch --json-out /tmp/dg_v030_bench.json`
  - `leaks --atExit -- build/Release/DustGone.app/Contents/Helpers/dustgone clean <24MP.tiff> -o /tmp/dg_leaks_out.tiff --profile fdmPrint`
  - `build/Release/DustGone.app/Contents/MacOS/DustGone --gui-functional-test /tmp/dg_v030_final_gui.json`
  - `python3 scripts/benchmark_v3_real.py --dataset-dir <dataset> --dustgone-bin build/Release/DustGone.app/Contents/Helpers/dustgone`

---

## 2. Live Core ML & Apple Neural Engine Telemetry (`dustgone doctor`)

Verified on `cab28db` / Release `DustGone.app` via `MLComputePlan.load` (`MLComputeUnits.all`):

| Model / Subsystem | Status | `MLComputePlan` Dispatch Breakdown | Notes |
| :--- | :---: | :--- | :--- |
| **`DustSegANE.mlmodelc`** (Bundled, `[1,6,512,512] -> [1,4,512,512]` FP16) | **ANE Active** | **`69 / 73` ops ANE (`94.5%`)**, `4` GPU, `0` CPU (`mlprogram`, `73/73` ANE-supported) | Dense semantic defect + protect segmentation |
| **`DustClassifierANE.mlmodelc`** (Bundled, `DualScaleDefectNet` FP16) | Active (CPU preferred) | `0 / 61` ops ANE (`0.0%`), `0` GPU, `61` CPU (`mlprogram`, `61/61` ANE-supported) | Tiny 130.8K patch net scheduled on CPU by Core ML |
| **Apple Vision Subject Isolator** | **Available** | `VNGenerateForegroundInstanceMaskRequest` | ANE-backed foreground subject isolation |
| **`SAM2_1Tiny` (`ImageEncoder`)** (Optional) | **ANE Active** | **`135 / 398` ops ANE (`33.9%`)**, `263` GPU, `0` CPU | Interactive click segmentation |
| **`SAM2_1Tiny` (`MaskDecoder` / `PromptEncoder`)** | Active | Decoder: `186` GPU / `2` CPU (`188` ops); Prompt: `62` CPU (`62` ops) | Cached embedding fast click masks |

---

## 3. Real-World & Paired `v0.3.0` Ablation Benchmarks

Evaluated with `scripts/benchmark_v3_real.py` comparing `v0.2.0` (no Auto-Zones / no `DustSegANE`), open-source Python `dust_removal_kit`, and `v0.3.0` backends (`classicalPhysics`, `denseANE`, `hybrid`) with Auto-Zones enabled (`SubjectIsolator` + `MaterialZoneClassifier`).

Across **all** DustGone runs below: `totalCandidatesOutsideSubject = 0`, `totalCandidatesInsideDigitProtect = 0`, and `totalOutsideMaskDiffs = 0`.

### 3A. Real Canon Macro FDM + Display Photographs (`real_fdm_dev`, 5 x 16-bit TIFFs)

| Runner | Candidates | Confirmed | Changed Pixels | Wood BG FP px (heur.) | LCD Digit FP px (heur.) | Mean Time / Image | Peak RSS | Peak Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dust_removal_kit` | 1,739 | 1,739 | 67,873 | 0 | 27,087 | 2.367 s | — | — |
| `v0.2.0` (no Auto-Zones) | 21,163 | 20,285 | 8,071,209 | 7,509,366 | 270,457 | 32.152 s | 1,701.5 MB | 1,693.8 MB |
| `v0.3.0` `classicalPhysics` + Auto-Zones | 970 | 686 | 86,324 | 4,975 | 21,198 | 4.238 s | 907.6 MB | 880.4 MB |
| `v0.3.0` `denseANE` + Auto-Zones | 87 | 74 | 17,969 | 15 | 873 | **2.726 s** | **750.7 MB** | **763.2 MB** |
| **`v0.3.0` `hybrid` + Auto-Zones (default)** | **60** | **46** | **19,739** | **0** | **344** | 4.362 s | 1,023.3 MB | 1,035.5 MB |

- **Key `real_fdm_dev` Gains:** `hybrid` cut wood-grain false positives from **`7,509,366 px → 0 px`** (`100%` reduction), cut LCD digit false positives by **`99.87%`** (`270,457 → 344 px`, vs `27,087 px` in `dust_removal_kit`), and ran **`7.4×` faster** than `v0.2.0` (`32.15 s → 4.36 s`).

### 3B. Unseen Held-Out Real Macro FDM + Display Photographs (`real_fdm_holdout`, 4 x 16-bit TIFFs)

| Runner | Candidates | Confirmed | Changed Pixels | Wood BG FP px (heur.) | LCD Digit FP px (heur.) | Mean Time / Image | Peak RSS | Peak Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dust_removal_kit` | 1,425 | 1,425 | 63,698 | 0 | 24,538 | 2.040 s | — | — |
| `v0.2.0` (no Auto-Zones) | 16,987 | 16,466 | 6,268,697 | 5,878,572 | 214,381 | 35.618 s | 1,646.4 MB | 1,638.7 MB |
| `v0.3.0` `classicalPhysics` + Auto-Zones | 2,082 | 1,784 | 160,266 | 53,335 | 26,894 | 5.673 s | 827.3 MB | 800.2 MB |
| `v0.3.0` `denseANE` + Auto-Zones | 41 | 24 | 4,349 | 3,512 | **235** | **2.597 s** | **656.0 MB** | **668.6 MB** |
| **`v0.3.0` `hybrid` + Auto-Zones (default)** | **26** | **17** | **4,191** | **3,267** | 307 | 3.867 s | 881.6 MB | 894.0 MB |

- **Key `real_fdm_holdout` Gains:** On unseen macro photos, `hybrid` reduced wood-grain FPs by **`99.94%`** (`5,878,572 → 3,267 px`), reduced digit FPs by **`99.86%`** (`214,381 → 307 px`, `80×` fewer than `dust_removal_kit`), and ran **`9.2×` faster** than `v0.2.0` (`35.62 s → 3.87 s`).

### 3C. Real Dirty Web Macro Corpus (`web_test/real_dirty`, 10 Photographs)

| Runner | Confirmed Defects | Changed Pixels | Mean Time / Image | Peak RSS |
| :--- | :---: | :---: | :---: | :---: |
| `dust_removal_kit` | 8,781 | 2,912,068 | 10.915 s | — |
| `v0.2.0` | 4,552 | 2,712,665 | 9.854 s | 483.9 MB |
| `v0.3.0` `classicalPhysics` | 4,576 | 2,667,817 | 9.500 s | 482.7 MB |
| `v0.3.0` `denseANE` | 1,261 | 104,321 | **1.375 s** | **341.1 MB** |
| `v0.3.0` `hybrid` | 1,431 | 218,441 | 2.592 s | 508.5 MB |

### 3D. Paired Web Macro Tiles (`web_test`, 100 x `512x512` Tiles)

| Runner | Obj Prec | Obj Rec | Obj FP | Pixel Prec | Pixel Rec | Pixel F1 | Pixel IoU | Protect FP px | Wood FP px | Mean Time / Tile | Peak Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dust_removal_kit` | 0.0610 | **0.6260** | 11,163 | 0.0159 | 0.5177 | 0.0308 | 0.0156 | 695,728 | 17,736 | 0.900 s | — |
| `v0.2.0` | 0.0273 | 0.5107 | 19,573 | 0.0146 | 0.5796 | 0.0284 | 0.0144 | 1,022,455 | 606,569 | 1.827 s | 134.1 MB |
| `v0.3.0` `classicalPhysics` | 0.0272 | 0.5088 | 19,547 | 0.0149 | **0.5797** | 0.0290 | 0.0147 | 1,006,827 | 606,570 | 1.894 s | 145.2 MB |
| **`v0.3.0` `denseANE`** | **0.3409** | 0.3749 | **779** | **0.2891** | 0.4600 | **0.3550** | **0.2158** | **15,781** | **1,424** | **0.184 s** | 311.8 MB |
| `v0.3.0` `hybrid` | 0.2573 | 0.3181 | 987 | 0.1165 | 0.3927 | 0.1796 | 0.0987 | 44,658 | 2,038 | 0.400 s | 332.7 MB |

- On `web_test`, `denseANE` achieved **`12.5×` higher object precision** (`0.0273 → 0.3409`), **`12.5×` higher Pixel F1** (`0.0284 → 0.3550`), **`99.8%` fewer wood-grain FPs** (`606,569 → 1,424 px`), and **`9.9×` faster inference** (`1.827 s → 0.184 s/tile`) than `v0.2.0`.

### 3E. Locked Synthetic Paired Benchmarks (`eval_v1` & `test_v2`)

| Dataset | Runner | Obj Prec | Obj Rec | Obj FP | Dust / Hair Rec | Pixel Prec / F1 | PSNR (16-bit) | SSIM | $\Delta E_{00}$ | Mean Time / Img | Peak Footprint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eval_v1` (18) | `dust_removal_kit` | 0.2286 | **0.8692** | 1,427 | — | `0.0268 / 0.0499` | — | — | — | 5.775 s | — |
| `eval_v1` (18) | `v0.2.0` | **0.8214** | 0.7764 | **40** | **`0.824 / 0.744`** | `0.5130 /` **`0.4809`** | **14.41 dB** | **0.7132** | **9.230** | 1.525 s | 350.3 MB |
| `eval_v1` (18) | `v0.3.0` `classicalPhysics` | 0.8133 | 0.7722 | 42 | `0.818 / 0.744` | `0.5075 / 0.4699` | 14.41 dB | 0.7130 | 9.230 | 1.472 s | 335.4 MB |
| `eval_v1` (18) | `v0.3.0` `denseANE` | 0.6011 | 0.4768 | 75 | `0.481 / 0.619` | **`0.7475`** `/ 0.2962` | 11.21 dB | 0.4602 | 18.351 | **0.702 s** | 491.6 MB |
| `eval_v1` (18) | `v0.3.0` `hybrid` | 0.7362 | 0.5063 | 43 | `0.533 / 0.576` | `0.6971 / 0.3809` | 12.16 dB | 0.5716 | 15.106 | 1.373 s | 566.4 MB |
| `test_v2` (24) | `dust_removal_kit` | 0.0668 | **0.8271** | 9,073 | — | `0.0592 / 0.1014` | — | — | — | 7.165 s | — |
| `test_v2` (24) | `v0.2.0` | **0.6782** | 0.7066 | **112** | `0.694 /` **`0.820`** | `0.4250 /` **`0.3089`** | 19.20 dB | **0.7570** | 5.784 | 2.088 s | 350.5 MB |
| `test_v2` (24) | `v0.3.0` `classicalPhysics` | 0.6771 | **0.7096** | 113 | **`0.698 / 0.820`** | `0.4127 / 0.3025` | **19.23 dB** | 0.7566 | **5.781** | 1.946 s | 308.5 MB |
| `test_v2` (24) | `v0.3.0` `denseANE` | 0.0669 | 0.4611 | 2,148 | `0.538 / 0.390` | **`0.8004`** `/ 0.1496` | 15.27 dB | 0.6292 | 9.297 | 1.635 s | 556.8 MB |
| `test_v2` (24) | `v0.3.0` `hybrid` | 0.3833 | 0.4671 | 251 | `0.457 / 0.585` | `0.7217 / 0.2923` | 16.59 dB | 0.7039 | 7.463 | **1.586 s** | 618.9 MB |

*Trade-off Note:* On clean-room synthetic `eval_v1`/`test_v2` renders, `classicalPhysics` (`--backend classicalPhysics`) retains the highest synthetic recall and restoration scores (`0.772` / `0.710` obj recall), whereas `hybrid` and `denseANE` prioritize real-world macro precision (higher pixel precision `0.697–0.800`, drastic real-photo wood/digit FP suppression).

---

## 4. `DustSegANE` Validation Metrics (`val_metrics.json`)

Evaluated on `web_val` (`160` disjoint `512x512` real-texture tiles):

| Class | Precision | Recall | F1 | IoU |
| :--- | :---: | :---: | :---: | :---: |
| `brightDust` | 0.2710 | 0.5511 | 0.3633 | 0.2220 |
| `darkDust` | 0.7012 | 0.3692 | 0.4837 | 0.3190 |
| `hair` | 0.2352 | 0.3813 | 0.2909 | 0.1702 |
| `protectFeature` | 0.5206 | 0.7353 | 0.6096 | 0.4384 |

- **Mean Defect F1:** `0.3793` | **Hard-Negative Unsuppressed FP Rate:** `0.00021` (`0.021%`)

---

## 5. Resolution Scaling Benchmarks (12 MP – 60 MP 16-Bit TIFFs, `v0.3.0` `.hybrid` + Auto-Zones)

Measured sequentially via `./scripts/run_benchmarks.sh --warm-runs 3 --include-batch` using `build/Release/DustGone.app/Contents/Helpers/dustgone` (`--backend hybrid --auto-subject --auto-zones`):

- **Idle Footprints:** `DustGone.app` (GUI idle) = **79.00 MB** (`/usr/bin/footprint`), `dustgone doctor` CLI = **1.91 MB**.

| Resolution | Dimensions | Profile | Analyze (s) | Cold Clean (s) | Warm Median (s) | Warm P95 (s) | Restore-Only Median (s) | Peak `phys_footprint` | Peak RSS (`time -l`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **12 MP** | `4242x2828` | `brushedMetal` | 4.81 s | 5.05 s | **5.020 s** | 5.191 s | 0.0169 s | **1,484.4 MB** | 1,436.7 MB |
| **24 MP** | `6000x4000` | `fdmPrint` | 9.42 s | 10.38 s | **10.060 s** | 10.204 s | 0.0398 s | **2,165.8 MB** | 1,932.5 MB |
| **45 MP** | `8256x5504` | `metal` | 14.02 s | 17.48 s | **16.290 s** | 17.568 s | 0.0971 s | **2,498.0 MB** | 1,738.8 MB |
| **60 MP** | `9504x6336` | `mattePlastic` | 20.97 s | 23.57 s | **24.500 s** | 24.743 s | 0.0744 s | **2,795.7 MB** | 2,781.7 MB |

Note: At 24 MP (`fdmPrint`), the `v0.3.0` `.hybrid` + Vision Auto-Subject + Material Zone pipeline runs in **`10.06 s`** warm median (well under the `15 s` studio budget), while restore-only latency dropped to **`0.040 s`** due to precise zone-restricted defect detection.

---

## 6. Batch Throughput Benchmarks (10, 20, and 50 Images, `.hybrid` + Auto-Zones)

Measured sequentially via `dustgone batch` on `1280x960` 16-bit TIFFs (`eval_01_mattePlastic_sRGB`, `mattePlastic`, `--backend hybrid --auto-subject --auto-zones --format tiff-lzw`, `ResourceGovernor` concurrency = `4`):

| Batch Size | Completed / Failed | Batch Elapsed (s) | Sec / Image | `BatchSummary` Peak | Process Peak (`time -l`) | Lingering Processes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | `10 / 0` | 5.76 s | 0.576 s | 727.05 MB | 743.19 MB | **0** |
| **20** | `20 / 0` | 9.441 s | 0.472 s | 718.20 MB | 731.97 MB | **0** |
| **50** | `50 / 0` | 22.908 s | **0.458 s** | 698.27 MB | **743.64 MB** | **0** |

Process peak memory remained completely flat (`731.97–743.64 MB`) from 10 to 50 images with zero memory accumulation and zero lingering processes.

---

## 7. Memory, Leak & GUI Functional Diagnostics

### `/usr/bin/leaks --atExit` (24 MP `.hybrid` + Auto-Zones)
Command: `leaks --atExit -- build/Release/DustGone.app/Contents/Helpers/dustgone clean testdata/generated/perf/perf_24MP_6000x4000/dirty_input.tiff -o /tmp/dg_leaks_out.tiff --profile fdmPrint`
- `Process 14486: 101985 nodes malloced for 19540 KB`
- **`Process 14486: 0 leaks for 0 total leaked bytes.`**
- Physical footprint: `1.2G` (`2.0G` peak), **0** lingering child processes.

### GUI End-to-End Functional Test (`DustGone.app --gui-functional-test`)
- **`passed: true`** in **`27.35 s`** on standalone `build/Release/DustGone.app` (verified after `.build/` removal):
  - `dustSegANEAvailable: true`, `dustSegANEActive: true`, `dustSegANEFraction: 0.94520545` (`94.5%`)
  - `aneClassifierAvailable: true`, `aneCascadeVerified: true`, `classifierScoreCount: 3`, `semanticClassPresent: true`
  - `selectSubjectZoneCreated: true`, `autoMaterialZoneKinds: ["materialFDM", "materialGlass", "materialPlastic", "protect"]`
  - `autoBrushZoneCreated: true`, `protectBrushZoneCreated: true`, `zoneUndoRedoVerified: true`
  - `detectorBackendsVerified: ["classicalPhysics", "denseANE", "hybrid"]`, `newProfilesVerified: true`
  - `haloRefinementToggleVerified: true`, `linearLightToggleVerified: true`, `splitModeVerified: true`, `undoRedoVerified: true`
  - `brushRevisionDelta: 1`, `eraserRevisionDelta: 1`, `spotHealRevisionDelta: 1`, `hairTraceRevisionDelta: 1`
  - `batchCompletedCount: 3`, `batchCancelledVerified: true`
  - `exportOutsideMaskDiffCount: 0`, `exportBitDepthMatch: true`, `exportICCProfileByteMatch: true`, `exportIntegrityPassed: true`
- **Standalone Bundle & Workspace Sizes:** `build/Release/DustGone.app` = **20 MB** (includes `DustSegANE.mlmodelc` + `DustClassifierANE.mlmodelc` + CLI helper); compact workspace total = **62 MB**.

---

## 8. Historical `v0.2.0` Head-to-Head Open-Source Baseline Reference

For baseline comparison against external 8-bit/Float32 tools (`ishaanpilar/pristine`, OpenCV `TELEA`/`NS`, `skimage` Biharmonic, and `Big-LaMa`) on `eval_v1` (18) and `test_v2` (24):
- On `eval_v1`, `DustGone v0.2.0` achieved `0.868 / 0.764` Obj Prec/Rec (`0.813` Obj F1) vs `ishaanpilar/pristine` (`0.422` Obj F1, `21.5M–22.0M` outside-mask pixel diffs, 8-bit quantization).
- On `test_v2`, `DustGone v0.2.0` achieved `0.818 / 0.695` Obj Prec/Rec (`0.752` Obj F1) vs `ishaanpilar/pristine` (`0.293` Obj F1, `28.6M–29.3M` outside-mask diffs).
- `Big-LaMa` (`Float32` oracle GT) established the restoration upper bound (`34.25 dB / 0.9719 SSIM` on `eval_v1`; `34.03 dB / 0.9618 SSIM` on `test_v2`) while preserving 16-bit tonal levels (`10,386–17,485` levels vs `~198–215` for `uint8`).
