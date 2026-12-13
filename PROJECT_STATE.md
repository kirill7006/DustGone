# DustGone Project State & Readiness Assessment

**Version:** `0.4.0` | **Platform:** macOS 15.0+ (Apple Silicon `arm64`) | **Build:** Swift 6.0 Release

---

## 1. Readiness Criteria Checklist

| Criterion | Target / Expectation | Verified Status | Evidence |
| :--- | :--- | :---: | :--- |
| **Zero-Error 16-Bit I/O & Color** | 16-bit TIFF/PNG round-trip, ICC byte match (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto RGB`), EXIF `1...8` normalization, non-destructive overwrite guard | **PASS** | `ImageIO16BitTests` + `eval_v1` / `test_v2` (`allBitDepthMatch=true`, `allICCMatch=true`) |
| **Bit-Exact Background Invariance** | `0` modified pixels outside feathered defect masks (`featherAlpha == 0`) | **PASS** | `outsideMaskDiffCount == 0` across `real_fdm_dev`, `real_fdm_holdout`, `v4_test_multimat`, `eval_v1`, `test_v2`, and GUI functional test |
| **Universal `0°…180°` `LocalTangentField` & `DefocusMap`** | Full-angle CIE `L*` structure-tensor tangent residuals, out-of-focus bokeh `sigmaBlur` detection, defocus-scaled `HaloRefiner v2`, geodesic hair-tip tracking | **PASS** | `V040UniversalTests` + `v4_test_multimat` (`v040_hybrid` `defocused` ObjR `1.79×` / PixF1 `1.57×`, `fabric_leather_ceramic` ObjR `2.91×`, `metal` ObjR `1.41×`) |
| **94.5% ANE `DustSegANE v2` Segmentation** | Bundled `[1,6,512,512] -> [1,4,512,512]` FP16 U-Net with CIE `L*` + `0°…180°` tangent channel 4 verified active on ANE | **PASS** | `dustgone doctor`: `DustSegANE.mlmodelc` **`69/73` ops (`94.5%`) ANE** (`0` CPU); `v4_val` mean defect F1 `0.4261` (up from `0.3793`); `v4_test_multimat` `denseANE` ObjP `0.5538` (`2.03×` vs `v030`) |
| **Real Macro Precision (`real_fdm_dev` + `real_fdm_holdout`)** | Suppress wood-table and LCD-digit false positives on real Canon macro photos | **PASS** | `v040_hybrid`: `0 px` wood FP on `real_fdm_dev`, `128 px` on unseen `real_fdm_holdout` (`-96.1%` vs `v030_hybrid` `3,267 px`), `0` outside diffs |
| **Restoration A/B Audit (`PatchMatch v2` vs `MicroInpaintANE`)** | Keep only verified superior restoration engine in default bundle | **PASS** | `PatchMatch v2` outperformed `MicroInpaintANE` on `eval_v1` & `test_v2` PSNR/SSIM/$\Delta E_{00}$/seam ratio; `MicroInpaintANE` unbundled (opt-in only) |
| **Studio `ImageEditState` & `ExportRecipe` Queue** | Per-image state save/restore, Copy/Apply settings (`⇧⌘C`/`⇧⌘V`), `{name}`/`{profile}`/`{counter}` templates, collision safety, non-blocking Export Queue | **PASS** | `V040UniversalTests` + `--gui-functional-test` (`editStateSaveRestoreVerified: true`, `exportRecipeBatchReplayVerified: true`) |
| **Apple HIG macOS GUI & Localization** | 2-column `NavigationSplitView` + `.inspector`, `.navigationTitle`/`.navigationSubtitle`, `.principal` toolbar, `clipsToBounds` zoom clamping, `Spot Check` (`H`), `Sample Dust` (`K`), Fast Triage (`N`/`Enter`/`Delete`), Light/Dark EN/RU | **PASS** | `--gui-functional-test` (`passed: true` in `23.64 s`), 5 visually verified screenshots in `docs/screenshots/` (including `200%` zoom) |
| **Resolution Scaling (12–60 MP, `.hybrid` + Auto-Zones)** | 24 MP `< 15s`; bounded scaling up to 60 MP | **PASS** | `12 MP: 6.56s` (`1.65 GB`), `24 MP: 11.79s` (`2.09 GB`), `45 MP: 19.62s` (`2.59 GB`), `60 MP: 27.26s` (`2.78 GB`) |
| **Batch Throughput & Cancellation (12 MP TIFFs)** | 10/20/50 batch stability, `0` failures, `0` lingering processes | **PASS** | `50 × 12 MP` in `142.32s` (`2.846 s/img`), `0` failed, `0` lingering processes; batch cancellation verified |
| **Memory Leak Checks (24 MP `.hybrid`)** | `0` leaks on 24 MP clean with `DustSegANE v2` + Vision ANE | **PASS** | `/usr/bin/leaks --atExit`: `0 leaks for 0 total leaked bytes` (`102,063` nodes) |
| **CLI & Stdio MCP Server** | `analyze`, `mask`, `clean`, `batch`, `profiles` (`11` profiles incl. `autoMaterial`), `benchmark`, `dump-proposals`, `doctor`, `mcp` | **PASS** | `PipelineAndMemoryTests` + `dustgone doctor` |
| **Full Unit & Integration Test Suite** | `swift test` clean pass (including clean-clone `v0.4.0` verification) | **PASS** | **`43/43`** tests pass across 7 suites (`0` failures) |

---

## 2. Code Signing & Distribution Status

- **Current Signing Mode:** **Ad-hoc local code signature** (`codesign --force --deep --sign - build/Release/DustGone.app`), verified strictly via `codesign --verify --deep --strict`.
- **Notarization / Developer ID Status:** **Not signed with an Apple Developer ID certificate and not Apple-notarized.**
  - Running on the local build machine works immediately.
  - Distributing the `.app` bundle to other macOS machines requires Developer ID signing + notarization (`notarytool`) or local clearance in Privacy & Security.

---

## 3. Honest Limitations & Known Trade-Offs

1. **No Built-in Camera RAW Demosaicing:** DustGone operates exclusively on rendered 16-bit/8-bit raster files (`TIFF`, `PNG`, `JPEG`) rather than raw camera sensor formats (`.CR3`/`.NEF`/`.ARW`/`.IIQ`).
2. **Dark-Ground Subtle Hair & Glossy Specular Recall (`hybrid` Trade-Off):**
   - On `v4_test_multimat` glossy plastic (`0.020–0.068` recall) and dark glass/LCD (`0.032–0.059` recall), DustGone intentionally preserves specular highlights, printed markings, and numerals with high conservatism (`0–3 px` protect FPs in `v040_hybrid`), leaving borderline defects for `Semi-Auto` triage, `Sample Dust` (`K`), `Spot Heal` (`J`), or `Auto Mask Brush` (`A`).
   - On `hard_neg_wood` tiles without a foreground 3D product silhouette, `v040_hybrid` produced `480` object FPs vs `57` in `v030_hybrid` and `73` in `v040_denseANE`; on real macro photos containing a distinct subject (`real_fdm_dev` / `real_fdm_holdout`), Vision `SubjectIsolator` + `v040_hybrid` suppressed wood FPs to **`0 px` / `128 px`**.
   - On clean-room synthetic `eval_v1`/`test_v2` full frames without Vision cropping (`dustgone benchmark`), `PatchMatch v2` achieves `0.966` / `0.830` object precision, whereas running `benchmark_v4.py` with default Auto-Zones on flat texture sheets crops parts of the synthetic frame.
3. **Optional External Core ML Models Not Bundled in Git:**
   - `SAM2_1Tiny` (`apple/coreml-sam2.1-tiny`, ~80 MB compiled) is installed separately via `./scripts/install_v3_models.sh`.
   - `LaMaFP32.mlmodelc` is installed optionally via `./scripts/install_optional_lama_coreml.sh`.
   - `MicroInpaintANE.mlmodelc` was deliberately excluded from the default `.app` bundle after `PatchMatch v2` beat it in Wave 2 A/B testing (`--allow-micro-inpaint` remains opt-in only).
4. **Energy Telemetry Unmeasured Without `sudo`:** `powermetrics` requires superuser privileges and was not invoked; thermal state remained `.nominal` throughout all benchmarks.
