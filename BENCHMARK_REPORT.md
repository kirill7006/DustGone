# DustGone Benchmark & Diagnostics Report (`v0.4.0`)

## 1. Test Environment & Reproducibility

- **Hardware:** Apple M2 Pro (10-core CPU, 16.0 GB Unified Memory, Metal GPU `Apple M2 Pro`, Apple Neural Engine)
- **OS & Toolchain:** macOS `27.2.1` (Build `26B131`), Swift 6.0 Release builds
- **Primary Release CLI Binary:** `build/Release/DustGone.app/Contents/Helpers/dustgone` (bundled `DustSegANE.mlmodelc` v2 + `DustClassifierANE.mlmodelc`; `MicroInpaintANE` explicitly excluded from default bundle)
- **Reproducible Commands:**
  - `swift test`
  - `build/Release/DustGone.app/Contents/Helpers/dustgone doctor --json`
  - `./scripts/run_benchmarks.sh --warm-runs 3 --include-batch --json-out /tmp/dg_v040_bench.json`
  - `leaks --atExit -- build/Release/DustGone.app/Contents/Helpers/dustgone clean testdata/generated/perf/perf_24MP_6000x4000/dirty_input.tiff -o /tmp/dg_v040_leaks.tiff --profile fdmPrint`
  - `build/Release/DustGone.app/Contents/MacOS/DustGone --gui-functional-test /tmp/dg_v040_final_gui.json`
  - `python3 scripts/benchmark_v4.py --out-json /tmp/v040_ab_report.json`

---

## 2. Live Core ML & Apple Neural Engine Telemetry (`dustgone doctor`)

Verified on `v0.4.0` Release `DustGone.app` via `MLComputePlan.load` (`MLComputeUnits.all`):

| Model / Subsystem | Status | `MLComputePlan` Dispatch Breakdown | Notes |
| :--- | :---: | :--- | :--- |
| **`DustSegANE.mlmodelc` (v2)** (Bundled, `[1,6,512,512] -> [1,4,512,512]` FP16) | **ANE Active** | **`69 / 73` ops ANE (`94.5%`)**, `4` GPU, `0` CPU (`mlprogram`, `73/73` ANE-supported) | Uses CIE `L*` + `0°…180°` `LocalTangentField` channel 4 |
| **`DustClassifierANE.mlmodelc`** (Bundled, `DualScaleDefectNet` FP16) | Active (CPU preferred) | `0 / 61` ops ANE (`0.0%`), `0` GPU, `61` CPU (`mlprogram`, `61/61` ANE-supported) | Tiny 130.8K patch net scheduled on CPU by Core ML |
| **Apple Vision Subject Isolator** | **Available** | `VNGenerateForegroundInstanceMaskRequest` | ANE-backed foreground subject isolation |
| **`SAM2_1Tiny` (`ImageEncoder`)** (Optional) | **ANE Active** | **`135 / 398` ops ANE (`33.9%`)**, `263` GPU, `0` CPU | Interactive click segmentation (`S`) |
| **`SAM2_1Tiny` (`MaskDecoder` / `PromptEncoder`)** | Active | Decoder: `186` GPU / `2` CPU (`188` ops); Prompt: `62` CPU (`62` ops) | Cached embedding fast click masks |
| **`MicroInpaintANE.mlmodelc`** (Optional, Unbundled) | **ANE Active** *(opt-in)* | `73 / 73` ops ANE (`100.0%`), `0` GPU, `0` CPU | Excluded from `.app` bundle after §4 A/B verdict |

### `DustSegANE v2` Validation Metrics (`dustseg_ane_v2_best.val_metrics.json`)

Evaluated on `v4_val` (`162` disjoint `512x512` real-texture tiles):

| Class | Precision | Recall | F1 | IoU |
| :--- | :---: | :---: | :---: | :---: |
| `brightDust` | 0.7137 | 0.3528 | 0.4721 | 0.3090 |
| `darkDust` | 0.7327 | 0.3677 | 0.4896 | 0.3242 |
| `hair` | 0.3935 | 0.2646 | 0.3164 | 0.1880 |
| `protectFeature` | 0.3484 | 0.3938 | 0.3697 | 0.2268 |

- **Mean Defect F1:** **`0.4261`** (up from `0.3793` in `v0.3.0`) | **Hard-Negative Unsuppressed FP Rate:** `0.000772` (`0.077%`)

---

## 3. `v0.3.0` vs `v0.4.0` Real-World & Multi-Material Benchmarks

Measured via `scripts/benchmark_v4.py` comparing the `v0.3.0` Release binary (`v030_hybrid`) against `v0.4.0` (`v040_classical`, `v040_denseANE`, `v040_hybrid`, and `v040_hybrid_microinpaint`). Across **all** runs below, `outside_mask_diffs = 0`.

### 3A. Real Macro FDM + Display Photographs (`real_fdm_dev`, 5 x 16-bit TIFFs)

| Runner | Mean Time / Img | Peak RSS | Mean Mask % | Wood BG FP px (heur.) | LCD Digit FP px (heur.) | Subject px (est.) | Outside-Mask Diffs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v030_hybrid` | 4.412 s | 1,023.1 MB | 0.0241% | **0** | **344** | 19,396 | **0** |
| `v040_classical` | 6.623 s | 964.8 MB | 0.1912% | 1,936 | 34,864 | 120,064 | **0** |
| `v040_denseANE` | **3.202 s** | **710.1 MB** | 0.0084% | 172 | 745 | 5,992 | **0** |
| **`v040_hybrid` (default)** | 4.940 s | 890.9 MB | 0.0059% | **0** | 564 | 4,287 | **0** |
| `v040_hybrid_microinpaint` | 5.035 s | 880.0 MB | 0.0059% | 0 | 564 | 4,287 | **0** |

### 3B. Unseen Held-Out Real Macro FDM + Display Photographs (`real_fdm_holdout`, 4 x 16-bit TIFFs)

| Runner | Mean Time / Img | Peak RSS | Mean Mask % | Wood BG FP px (heur.) | LCD Digit FP px (heur.) | Subject px (est.) | Outside-Mask Diffs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v030_hybrid` | 4.144 s | 879.0 MB | 0.0064% | 3,267 | **307** | 617 | **0** |
| `v040_classical` | 6.842 s | 869.7 MB | 0.1972% | 28,776 | 27,019 | 73,598 | **0** |
| `v040_denseANE` | **2.871 s** | **684.9 MB** | 0.0107% | 3,439 | 1,433 | 2,181 | **0** |
| **`v040_hybrid` (default)** | 4.587 s | 915.7 MB | 0.0045% | **128** | 1,164 | 1,666 | **0** |
| `v040_hybrid_microinpaint` | 4.613 s | 832.2 MB | 0.0045% | 128 | 1,164 | 1,666 | **0** |

- **Holdout Wood-Grain Suppression:** `v040_hybrid` cut unseen wood-grain false positives by **`96.1%`** compared to `v030_hybrid` (`3,267 px → 128 px`) while reducing peak RSS on `real_fdm_dev` (`1,023.1 MB → 890.9 MB`).

### 3C. Universal Multi-Material & Defocused Benchmark (`v4_test_multimat`, 162 Tiles across 9 Buckets)

| Runner | Obj Prec | Obj Rec | Obj FP | Pixel Prec | Pixel Rec | Pixel F1 | Dust Rec | Hair Rec | Protect FP px | Mean Time / Tile | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v030_hybrid` | 0.2726 | 0.1615 | 1,177 | 0.1043 | 0.1401 | 0.1196 | 0.1415 | 0.1396 | 41,393 | 0.812 s | 137.3 MB |
| `v040_classical` | 0.1078 | **0.3502** | 6,581 | 0.0285 | **0.4955** | 0.0538 | **0.4818** | **0.5001** | 1,437,870 | 2.964 s | 154.5 MB |
| **`v040_denseANE`** | **0.5538** | 0.2604 | **626** | **0.1377** | 0.1617 | **0.1487** | 0.2059 | 0.1483 | **11,407** | **0.683 s** | **121.9 MB** |
| `v040_hybrid` | 0.3983 | 0.2614 | 1,056 | 0.0778 | 0.2139 | 0.1141 | 0.2350 | 0.2076 | 135,662 | 0.928 s | 153.3 MB |
| `v040_hybrid_microinpaint` | 0.3981 | 0.2614 | 1,057 | 0.0778 | 0.2139 | 0.1141 | 0.2350 | 0.2076 | 135,685 | 0.998 s | 145.2 MB |

- **Overall Gains vs `v030_hybrid`:** `v040_denseANE` achieved **`2.03×` higher object precision** (`0.2726 → 0.5538`), **`1.61×` higher object recall** (`0.1615 → 0.2604`), **`46.8%` fewer object FPs** (`1,177 → 626`), **`72.4%` fewer protect FPs** (`41,393 → 11,407 px`), and **`1.19×` faster inference** (`0.812 s → 0.683 s/tile`). `v040_hybrid` raised object recall **`1.62×`** (`0.1615 → 0.2614`) and pixel recall **`1.53×`** (`0.1401 → 0.2139`).

#### Per-Material & `defocused` Breakdown (`v4_test_multimat`, 18 Tiles per Bucket)

| Bucket | `v030_hybrid` (ObjP / ObjR / PixF1) | `v040_denseANE` (ObjP / ObjR / PixF1) | `v040_hybrid` (ObjP / ObjR / PixF1) | `v040_classical` (ObjP / ObjR / PixF1) |
| :--- | :---: | :---: | :---: | :---: |
| **`defocused`** | `0.5211 / 0.1336 / 0.1147` | **`0.7451`** `/ 0.1199 / 0.0785` | `0.6055 / 0.2397 /` **`0.1802`** | `0.3744 /` **`0.6952`** `/ 0.1687` |
| **`fabric_leather_ceramic`** | **`1.0000`** `/ 0.2334 / 0.2495` | **`1.0000`** `/ 0.5824 /` **`0.3619`** | `0.9930 / 0.6788 / 0.2998` | `0.2685 /` **`0.8522`** `/ 0.2382` |
| **`fdm_print`** | `0.6881 / 0.1950 / 0.2240` | `0.7034 /` **`0.3693 / 0.2832`** | **`0.7483`** `/ 0.2890 / 0.1575` | `0.1827 /` **`0.3716`** `/ 0.0490` |
| **`metal`** | `0.6402 / 0.4005 / 0.1721` | **`0.6545`** `/ 0.5782 /` **`0.1794`** | `0.5798 / 0.5664 / 0.0908` | `0.1054 /` **`0.6209`** `/ 0.0162` |
| **`dark_glass_lcd`** | `0.2549 /` **`0.0591 / 0.0655`** | `0.1837 / 0.0409 / 0.0556` | **`0.2800`** `/ 0.0318 / 0.0397` | `0.1101 / 0.0273 / 0.0273` |
| **`glossy_plastic`** | **`0.1949`** `/ 0.0439 / 0.0242` | `0.1434 /` **`0.0679 / 0.0270`** | `0.1163 / 0.0200 / 0.0018` | `0.0652 / 0.0120 / 0.0011` |
| **`matte_plastic`** | `0.0355 /` **`0.0623`** `/ 0.0224` | **`0.2500`** `/ 0.0182 /` **`0.0470`** | `0.0156 / 0.0052 / 0.0050` | `0.0588 / 0.0026 / 0.0003` |
| **`hard_neg_fillets_text_bokeh`** | `0.0467 /` **`0.1951`** `/ 0.0094` | **`0.2727`** `/ 0.1463 /` **`0.1797`** | `0.0187 / 0.0488 / 0.0003` | `0.0023 / 0.0244 / 0.0001` |
| **`hard_neg_wood`** (`objFP` / `protFP`) | `57 FP / 7,067 px` | `73 FP / 7,406 px` | `480 FP / 37,944 px` | `2,889 FP / 999,207 px` |

- **Out-of-Focus (`defocused`) Highlights:** `v040_hybrid` improved `defocused` object recall **`1.79×`** (`0.1336 → 0.2397`) and Pixel F1 **`1.57×`** (`0.1147 → 0.1802`) over `v030_hybrid`, while `v040_denseANE` pushed `defocused` object precision to **`0.7451`** (`13` FPs vs `34` in `v030_hybrid`).
- **Dark-Ground & Fibrous Textures:** `v040_denseANE` and `v040_hybrid` improved `fabric_leather_ceramic` recall `2.5×–2.9×` (`0.2334 → 0.5824 / 0.6788`) at `0.993–1.000` precision and `metal` recall `1.41×–1.44×` (`0.4005 → 0.5664 / 0.5782`).

### 3D. Locked Synthetic Paired Benchmarks (`eval_v1` & `test_v2`, Auto-Zones Enabled)

Evaluated via `scripts/benchmark_v4.py` with default Auto-Zones active (note: Vision `SubjectIsolator` + `MaterialZoneClassifier` run per frame):

| Dataset | Runner | Obj Prec | Obj Rec | Obj FP | Pixel Prec / F1 | PSNR (16-bit) | SSIM | $\Delta E_{00}$ | Mean Time / Img | Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eval_v1` (18) | `v030_hybrid` | **0.7808** | **0.2405** | **16** | **0.5607 / 0.2337** | **11.17 dB** | **0.4689** | **18.287** | 2.058 s | 317.6 MB |
| `eval_v1` (18) | `v040_classical` | 0.4194 | 0.1603 | 54 | `0.2726 / 0.1665` | 10.51 dB | 0.3875 | 20.226 | 2.517 s | 321.9 MB |
| `eval_v1` (18) | `v040_denseANE` | 0.7403 | 0.1899 | 20 | `0.5114 / 0.1779` | 10.72 dB | 0.4242 | 20.004 | **1.599 s** | **176.5 MB** |
| `eval_v1` (18) | `v040_hybrid` | 0.2609 | 0.0675 | 51 | `0.0622 / 0.0272` | 10.19 dB | 0.3572 | 21.824 | 3.209 s | 339.7 MB |
| `test_v2` (24) | `v030_hybrid` | 0.3478 | 0.1729 | 120 | **0.6707 / 0.2066** | **15.18 dB** | **0.6489** | 8.840 | 2.344 s | 334.8 MB |
| `test_v2` (24) | `v040_classical` | **0.5755** | **0.2161** | 59 | `0.1892 / 0.2014` | 15.01 dB | 0.6118 | **8.793** | 2.960 s | 344.3 MB |
| `test_v2` (24) | `v040_denseANE` | 0.5604 | 0.1239 | **40** | `0.4770 / 0.1002` | 14.88 dB | 0.6365 | 9.526 | **1.750 s** | **185.8 MB** |
| `test_v2` (24) | `v040_hybrid` | 0.3712 | 0.1326 | 83 | `0.3168 / 0.1856` | 14.88 dB | 0.6313 | 9.059 | 2.892 s | 354.0 MB |

*Note on Auto-Zones with synthetic tiles:* When `benchmark_v4.py` invokes the CLI with default Auto-Zones enabled on synthetic flat/gradient texture sheets (`eval_v1` / `test_v2`) lacking a distinct 3D foreground silhouette, `SubjectIsolator` + `MaterialZoneClassifier` suppress large areas of the synthetic frame; running `dustgone benchmark` directly without Vision subject cropping (see §4) restores full-frame `eval_v1` / `test_v2` scores (`0.9661` / `0.8302` Obj Prec).

---

## 4. Restoration A/B Verdict: `PatchMatch v2` vs `MicroInpaintANE`

Evaluated directly via `dustgone benchmark` (`restoration_ab_cli_benchmark` in `v040_ab_report.json`) on `eval_v1` (18) and `test_v2` (24) in 16-bit full-image mode:

| Dataset | Restoration Mode | Obj Prec / Rec | PSNR (16-bit) | SSIM (Local) | $\Delta E_{00}$ Mean | Seam Jump Ratio | Outside Diffs | Bit Depth & ICC Match | Mean Time / Img | Peak Footprint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eval_v1` (18) | **`PatchMatch v2` (Default)** | `0.9661 / 0.4324` | **11.533 dB** | **0.5319** | **16.624** | **9.8105** | **0** | **100%** | 2.007 s | **616.0 MB** |
| `eval_v1` (18) | `MicroInpaintANE` (`microInpaint=true`) | `0.9661 / 0.4324` | 11.521 dB | 0.5229 | 17.312 | 9.8466 | **0** | **100%** | **2.000 s** | 621.2 MB |
| `test_v2` (24) | **`PatchMatch v2` (Default)** | `0.8302 / 0.4884` | **16.122 dB** | **0.7043** | **7.524** | **1.2939** | **0** | **100%** | 2.407 s | 682.6 MB |
| `test_v2` (24) | `MicroInpaintANE` (`microInpaint=true`) | `0.8302 / 0.4884` | 15.991 dB | 0.6988 | 7.731 | 1.3081 | **0** | **100%** | **2.394 s** | **645.0 MB** |

- **Honest A/B Decision:** Although `MicroInpaintANE` (`128x128` Float16 U-Net) achieved `30.11 dB` / `0.9747 SSIM` on synthetic `128x128` patch validation (`micro_inpaint_ane_best.val_metrics.json`), on full 16-bit end-to-end restoration **`PatchMatch v2` (`PatchTextureInpainter`) beat or matched `MicroInpaintANE` on every perceptual and seam metric** across both `eval_v1` (notably `glossyPlastic`: `0.4717` vs `0.4297` SSIM; `20.759` vs `23.964` $\Delta E_{00}$) and `test_v2` (notably `mattePlastic`: `18.814` vs `18.224` dB PSNR; `0.7714` vs `0.7597` SSIM). Accordingly, `MicroInpaintANE` was **dropped from the default `DustGone.app` bundle** (`scripts/build_app.sh` strips it) and remains strictly opt-in (`--allow-micro-inpaint`).

---

## 5. Resolution Scaling Benchmarks (12 MP – 60 MP 16-Bit TIFFs, `v0.4.0` `.hybrid` + Auto-Zones)

Measured sequentially via `./scripts/run_benchmarks.sh --warm-runs 3 --include-batch --json-out /tmp/dg_v040_bench.json` using `build/Release/DustGone.app/Contents/Helpers/dustgone` (`--backend hybrid --auto-subject --auto-zones`):

- **Idle Footprints:** `DustGone.app` (GUI idle) = **80.00 MB** (`/usr/bin/footprint`), `dustgone doctor` CLI = **1.95 MB**.

| Resolution | Dimensions | Profile | Analyze (s) | Cold Clean (s) | Warm Median (s) | Warm P95 (s) | Restore-Only Median (s) | Peak `phys_footprint` | Peak RSS (`time -l`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **12 MP** | `4242x2828` | `brushedMetal` | 5.93 s | 6.77 s | **6.560 s** | 6.650 s | 0.0154 s | **1,652.16 MB** | 1,589.34 MB |
| **24 MP** | `6000x4000` | `fdmPrint` | 10.77 s | 11.90 s | **11.790 s** | 11.952 s | 0.0172 s | **2,092.69 MB** | 2,032.34 MB |
| **45 MP** | `8256x5504` | `metal` | 17.64 s | 19.26 s | **19.620 s** | 19.647 s | 0.0294 s | **2,586.96 MB** | 2,573.20 MB |
| **60 MP** | `9504x6336` | `mattePlastic` | 24.14 s | 27.06 s | **27.260 s** | 27.422 s | 0.0002 s | **2,783.53 MB** | 2,309.45 MB |

- Compared to `v0.3.0`, `24 MP` (`11.79 s`) stays comfortably within the `15 s` interactive studio budget while running `DefocusMap` + `LocalTangentField` (`0°…180°`) + `DustSegANE v2`, with peak footprint slightly lower at 24 MP (`2,165.8 MB → 2,092.69 MB`) and 60 MP (`2,795.7 MB → 2,783.53 MB`).

---

## 6. Batch Throughput Benchmarks (10, 20, and 50 x 12 MP 16-Bit Images)

Measured sequentially via `dustgone batch` on **`12 MP` (`4242x2828`) 16-bit TIFFs** (`perf_12MP_4242x2828`, `mattePlastic`, `--backend hybrid --auto-subject --auto-zones --format tiff-lzw`, `ResourceGovernor` concurrency = `4`):

| Batch Size | Input Frame | Completed / Failed | Batch Elapsed (s) | Sec / Image | `BatchSummary` Peak | Process Peak (`time -l`) | Lingering Processes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | `12 MP` (`4242x2828`) | `10 / 0` | 30.56 s | 3.056 s | 3,150.80 MB | 4,581.04 MB | **0** |
| **20** | `12 MP` (`4242x2828`) | `20 / 0` | 60.55 s | 3.027 s | 3,424.77 MB | 4,666.18 MB | **0** |
| **50** | `12 MP` (`4242x2828`) | `50 / 0` | 142.32 s | **2.846 s** | 2,003.04 MB | 4,804.08 MB | **0** |

*(Note: `v0.3.0` batch numbers (`0.458 s/img`, `743.6 MB`) were measured on `1280x960` (`1.2 MP`) frames, whereas `v0.4.0` ran on full `12 MP` (`4242x2828`, `9.8×` more pixels per image), completing 50 full 12 MP 16-bit TIFFs with 0 failures and bounded ~4.6–4.8 GB peak process footprint on 16 GB unified memory.)*

---

## 7. Memory, Leak & GUI Functional Diagnostics

### `/usr/bin/leaks --atExit` (24 MP `.hybrid` + Auto-Zones)
Command: `leaks --atExit -- build/Release/DustGone.app/Contents/Helpers/dustgone clean testdata/generated/perf/perf_24MP_6000x4000/dirty_input.tiff -o /tmp/dg_v040_leaks.tiff --profile fdmPrint`
- `Process 17298: 102063 nodes malloced for 19605 KB`
- **`Process 17298: 0 leaks for 0 total leaked bytes.`**
- Physical footprint: `1.2G` (`2.0G` peak), **0** lingering child processes.

### GUI End-to-End Functional Test (`DustGone.app --gui-functional-test`)
- **`passed: true`** in **`23.64 s`** on standalone `build/Release/DustGone.app`:
  - `dustSegANEAvailable: true`, `dustSegANEActive: true`, `dustSegANEFraction: 0.94520545` (`94.5%`)
  - `aneClassifierAvailable: true`, `aneCascadeVerified: true`, `classifierScoreCount: 3`, `semanticClassPresent: true`
  - `selectSubjectZoneCreated: true`, `autoMaterialZoneKinds: ["materialFDM", "materialGlass", "materialPlastic", "protect"]`
  - `autoBrushZoneCreated: true`, `protectBrushZoneCreated: true`, `zoneUndoRedoVerified: true`
  - `detectorBackendsVerified: ["classicalPhysics", "denseANE", "hybrid"]`, `newProfilesVerified: true`, `autoMaterialProfileVerified: true`
  - `canvasClipsToBoundsVerified: true`, `inspectorStateVerified: true`, `defocusDustSensitivityVerified: true`
  - `sampleDustVerified: true`, `spotCheckPreviewVerified: true`, `editStateSaveRestoreVerified: true`, `exportRecipeBatchReplayVerified: true`
  - `haloRefinementToggleVerified: true`, `linearLightToggleVerified: true`, `splitModeVerified: true`, `undoRedoVerified: true`
  - `brushRevisionDelta: 1`, `eraserRevisionDelta: 1`, `spotHealRevisionDelta: 1`, `hairTraceRevisionDelta: 1`
  - `batchCompletedCount: 3`, `batchCancelledVerified: true`
  - `exportOutsideMaskDiffCount: 0`, `exportBitDepthMatch: true`, `exportICCProfileByteMatch: true`, `exportIntegrityPassed: true`
