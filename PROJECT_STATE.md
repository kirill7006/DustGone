# DustGone Project State & Readiness Assessment

**Version:** `0.2.0` | **Platform:** macOS 15.0+ (Apple Silicon `arm64`) | **Build:** Swift 6.0 Release (`5d157aa`)

---

## 1. Readiness Criteria Checklist

| Criterion | Target / Expectation | Verified Status | Evidence |
| :--- | :--- | :---: | :--- |
| **Zero-Error 16-Bit I/O & Color** | 16-bit TIFF/PNG round-trip, ICC byte match (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto RGB`), EXIF `1...8` normalization, non-destructive overwrite guard | **PASS** | `ImageIO16BitTests` (8/8 pass) + `eval_v1` / `test_v2` (`allBitDepthMatch=true`, `allICCMatch=true`) |
| **Bit-Exact Background Invariance** | `0` modified pixels outside feathered defect masks (`featherAlpha == 0`) | **PASS** | `outsideMaskDiffCount == 0` across `eval_v1` (18), `test_v2` (24), and GUI test (`21.5M–29.3M` diffs in `pristine`) |
| **Two-Stage ANE Cascade (`DustClassifierANE`)** | Bundled `<= 500 KB` FP16 Core ML model running on ANE+GPU with pure-Swift fallback | **PASS** | `294.4 KB` `.mlpackage` (`304.6 KB` `.mlmodelc`); `eval_v1` simple `objP=0.983` (`m/g=1.000`), `HairRec=0.725`, `DustRec=0.816` |
| **Hard Curve/Halo/Texture Generalization (`test_v2`)** | Strong improvement over `v0.1.0` & open-source `pristine` on held-out `test_v2` | **PASS** | `ObjPrec 0.732 -> 0.818`, `HairRec 0.768 -> 0.820`, `PSNR 17.49 -> 19.11 dB`, `SSIM 0.6990 -> 0.7553` |
| **Scene-Linear ROI Restoration & `HaloRefiner`** | Analytical/ColorSync linear-light ROI solving, `PoissonBlender`, RK2 `DirectionalInpainter`, `SensorNoiseModel` | **PASS** | `RestorationTests` (4/4 pass) + `V020UpgradeTests` (6/6 pass) |
| **Resolution Scaling (12–60 MP)** | 24 MP `< 15s`; clean scaling up to 60 MP | **PASS** | `12 MP: 4.44s` (`1.47 GB`), `24 MP: 9.76s` (`1.63 GB`), `45 MP: 11.71s` (`2.03 GB`), `60 MP: 16.25s` (`2.24 GB`) |
| **Batch Throughput & Cancellation** | 10/20/50 batch stability, `ResourceGovernor` throttling, cooperative cancel, `0` lingering processes | **PASS** | 50 images in `10.91s` (`0.218 s/img`, flat `810 MB` process peak), `0` lingering processes |
| **Memory Leak Checks** | `0` leaks on 20-image batch + ANE Core ML classifier | **PASS** | `/usr/bin/leaks --atExit`: `0 leaks for 0 total leaked bytes` (`5,642` nodes, peak `849.8 MB`) |
| **Native macOS GUI & Localization** | SwiftUI + AppKit canvas (`Fit`–`800%`), Light/Dark, EN/RU, v0.2.0 controls, Capture One `Edit With` | **PASS** | `--gui-functional-test` (`passed: true` in `8.64s`), 4 screenshots visually verified |
| **CLI & Stdio MCP Server** | `analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `dump-proposals`, `doctor`, `mcp` | **PASS** | `PipelineAndMemoryTests` (4/4 pass) |
| **Full Unit & Integration Test Suite** | `swift test` clean pass | **PASS** | **`29/29`** tests pass across 5 suites (`0` failures) |

---

## 2. Code Signing & Distribution Status

- **Current Signing Mode:** **Ad-hoc local code signature** (`codesign --force --deep --sign - build/Release/DustGone.app`), verified strictly via `codesign --verify --deep --strict`.
- **Notarization / Developer ID Status:** **Not signed with an Apple Developer ID certificate and not Apple-notarized.**
  - Running on the local build machine works immediately.
  - Distributing the `.app` bundle to other macOS machines via AirDrop/internet download will trigger Gatekeeper warnings until signed with a Developer ID Application certificate and notarized via `notarytool`, or cleared locally by the user.

---

## 3. Honest Limitations & Known Trade-Offs

1. **No Built-in Camera RAW Demosaicing:** DustGone operates exclusively on rendered 16-bit/8-bit raster files (`TIFF`, `PNG`, `JPEG`). Capture One / Lightroom users must export a 16-bit RGB TIFF (`Edit With` or `Process Recipe`) rather than pointing DustGone directly at `.CR3`/`.NEF`/`.ARW`/`.IIQ` RAW files.
2. **Hard Texture / Complex Pattern Trade-Off (`test_v2` & `real_test`):**
   - While the ANE cascade eliminated `> 99%` of false positives on clean coarse matte plastic (`coarse_matte_plastic.jpg`: `2,481 → 4` detections) and raised `test_v2` object precision from `0.732` to `0.818`, dense micro-engraved or woven macro scenes (`ic_laser_markings.jpg`, `test_v2` `complexTexture`) still produce `92` object FPs across 24 `test_v2` frames (`9` text, `16` edge, `12` texture shield overlaps). Semi-Auto mode surfaces `.uncertain` candidates with `% ANE` badges for quick interactive review.
3. **Block D `MicroInpaintFP32.mlmodelc` Kept Opt-In (`--allow-micro-inpaint`):**
   - Ablation on `val_v2` and `test_v2` showed `MicroInpaintFP32` (`13.76 MB`) slightly raised PSNR (`+0.11` to `+0.18 dB`) but lowered SSIM (`0.7514 → 0.7448` on `test_v2`), increased sharpness ratio (`5.77 → 8.12`), worsened seam jumps, and added `~68–95 MB` footprint. Classical linear-light restoration remains the default.
4. **Optional Big-LaMa Model Not Bundled:** `LaMaFP32.mlmodelc` (derived from upstream Apache-2.0 Big-LaMa) is gitignored and installed optionally via `scripts/install_optional_lama_coreml.sh`.
5. **Energy Telemetry Unmeasured Without `sudo`:** `powermetrics` requires superuser privileges and was not invoked; thermal state remained `.nominal` throughout all benchmarks.
