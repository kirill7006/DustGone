# DustGone Project State & Readiness Assessment

**Version:** `0.5.0` | **Platform:** macOS 15.0+ (Apple Silicon `arm64`) | **Build:** Swift 6 Release

---

## 1. Readiness Criteria Checklist

| Criterion | Target / Expectation | Verified Status | Evidence |
| :--- | :--- | :---: | :--- |
| **Zero-Error 16-Bit I/O & Color** | 16-bit TIFF/PNG round-trip, ICC byte match (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto RGB`), EXIF `1...8` normalization, non-destructive overwrite guard | **PASS** | `ImageIO16BitTests` + `dustgone benchmark` (`allBitDepthMatch=true`, `allICCMatch=true`) |
| **Bit-Exact Background Invariance** | `0` modified pixels outside feathered defect masks (`featherAlpha == 0`) | **PASS** | `outsideMaskDiffCount == 0` across `v5_test_bench` (200), `eval_v1` (18), `test_v2` (24), `real_fdm_dev/holdout`, 12–60 MP scaling, and GUI test |
| **`98.6%` ANE `DustSegANE v3` (`ResNet34-UNet + Detail Stem`)** | Bundled `[1,6,512,512] -> [1,4,512,512]` FP16 `MLProgram` verified active on ANE | **PASS** | `dustgone doctor`: **`140/142` ops (`98.6%`) ANE** (`2` GPU, `0` CPU); `v5_val_bench` PixF1 **`0.6516`** (up from `0.4261` in `v0.4.0`) |
| **Multi-Material & Defocus Accuracy (`v5_test_bench`, 200 Tiles)** | Significant `v0.5.0` precision/recall jump across FDM, glossy/matte plastic, metal, dark glass, fabric, and defocused buckets | **PASS** | `v050_hybrid`: ObjP **`0.7390`** (`3.35×`), ObjR **`0.5253`** (`4.48×`), PixF1 **`0.2958`** (`7.55×`), wood FP `-96.9%`, PSNR `+8.96 dB` |
| **Scale-Gated Context & Passive LCD Protection** | Keep `0.5x` bokeh lift active without 24 MP cutout pseudo-dust; shield reflective LCD digits/dots/`%` while unblocking dark FDM/plastic | **PASS** | `ctxScale >= 0.35` gate + `bgMeanL >= 0.14` passive LCD protect (`-64.1%` digit FP vs R4; real LCD digits intact; `V050AccuracyAndReliabilityTests` PASS) |
| **Sub-30 ms Dirty-Rect Preview (`3840x2560`)** | Incremental `RetouchSession.updateDisplayPreview(in:)` `< 30 ms` and bit-for-bit identical | **PASS** | **`0.21–0.58 ms`** on `3840x2560` Spot Heal + bit-for-bit full-buffer match across heal/undo |
| **macOS 27.2.1 Non-Blocking `.inspector` & Canvas** | Eliminate idle `updateNSView` storm (`<= 2` calls/500 ms), verify AppKit `hitTest` & live clicks on trailing `.inspector` | **PASS** | `--gui-functional-test` (`passed: true` in `28.16 s`): `idleUpdateNSViewCount=0`, `hitTest` `17/17`, `popUps=3`, `clicked=6`, `debounceCancelNotStuckVerified=true` |
| **GUI Screenshots & Localization** | Crisp Retina screenshots in Light EN, Dark EN, Light RU, Dark RU, Split, and 200% Zoom Before/After using public CC0/PD imagery | **PASS** | 6 visually verified PNGs in `docs/screenshots/` (`ANE 98.6%`, open Right Inspector) |
| **Resolution Scaling (12–60 MP, `.hybrid` + Auto-Zones)** | 24 MP `< 15s`; bounded scaling up to 60 MP with `0` outside diffs | **PASS** | `12 MP: 7.14s` (`1.65 GB` RSS), `24 MP: 12.52s` (`2.03 GB` RSS), `45 MP: 21.25s` (`2.53 GB` RSS), `60 MP: 28.78s` (`2.74 GB` RSS) |
| **Batch Throughput (10/20/50 x 12 MP TIFFs)** | 10/20/50 batch stability, `0` failures, `0` lingering processes | **PASS** | `10/0` in `31.54s`, `20/0` in `59.92s`, `50/0` in `147.97s` (`2.959 s/img`), `0` lingering processes |
| **Memory Leak Checks (24 MP `.hybrid`)** | `0` leaks on 24 MP clean with `DustSegANE v3` + Vision ANE | **PASS** | `/usr/bin/leaks --atExit`: **`0 leaks for 0 total leaked bytes`** (`110,464` nodes, `1.2G` / `2.0G` peak) |
| **Full Unit & Integration Test Suite** | `swift test --parallel --num-workers 2` clean pass (including clean-clone `v0.5.0`) | **PASS** | **`49/49`** tests pass across 8 suites (`0` failures, `0` warnings) |

---

## 2. Code Signing & Distribution Status

- **Current Signing Mode:** **Ad-hoc local code signature** (`codesign --force --deep --sign - build/Release/DustGone.app`), verified strictly via `codesign --verify --deep --strict`.
- **Notarization / Developer ID Status:** **Not signed with an Apple Developer ID certificate and not Apple-notarized.**
  - Running on the local build machine works immediately.
  - Distributing the `.app` bundle to other macOS machines requires Developer ID signing + notarization (`notarytool`) or local clearance in Privacy & Security.

---

## 3. Honest Limitations & Known Trade-Offs

1. **Out-of-Focus Backplate / Cutout / Vent-Hole Perimeter Edge Case:**
   - Scale-gating dual-scale context defect lifting (`ctxScale >= 0.35`) eliminates `11.7×`-downsampled pseudo-dust on interior cutouts and vent holes at 24 MP. However, when a macro photo includes a warm tabletop cutout or out-of-focus background bokeh circles **outside** the dark housing perimeter inside Apple Vision's `SubjectIsolator` silhouette (observed on `1` of `4` unseen holdout studio frames: `9,978 px` of `10,575 px` wood FP heuristic, while the other `3` frames had `0–597 px`), the user may need `Protect Brush` (`P`) or `autoMaterial` to exclude that exterior background pocket.
2. **No Built-in Camera RAW Demosaicing:** DustGone operates exclusively on rendered 16-bit/8-bit raster files (`TIFF`, `PNG`, `JPEG`) rather than raw camera sensor formats (`.CR3`/`.NEF`/`.ARW`/`.IIQ`).
3. **Optional External Core ML Models Not Bundled in Git:**
   - `SAM2_1Tiny` (`apple/coreml-sam2.1-tiny`) is installed separately via `./scripts/install_v3_models.sh`.
   - `LaMaFP32.mlmodelc` is installed optionally via `./scripts/install_optional_lama_coreml.sh`.
   - `MicroInpaintANE.mlmodelc` remains excluded from the default `.app` bundle (`PatchMatch v2` is default; `--allow-micro-inpaint` is opt-in only).
4. **Energy Telemetry Unmeasured Without `sudo`:** `powermetrics` requires superuser privileges and was not invoked; thermal state remained `.nominal` throughout all benchmarks.
