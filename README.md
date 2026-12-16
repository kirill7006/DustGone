# DustGone

![Platform: macOS 15+ Apple Silicon](https://img.shields.io/badge/platform-macOS%2015%2B%20Apple%20Silicon-0A84FF)
![Swift 6](https://img.shields.io/badge/Swift-6.0%2B-F05138)
![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue)
![DustSegANE Weights: CC BY-NC-SA 4.0](https://img.shields.io/badge/DustSegANE%20Weights-CC%20BY--NC--SA%204.0-orange)

**Precision-first native macOS (Apple Silicon) utility for non-destructive 16-bit dust, lint, hair, and smudge removal in product and macro photography.**

**DustGone** — нативная утилита для macOS (Apple Silicon, macOS 15+) для неразрушающего удаления пыли, ворсинок, волос и пятен с предметных и макрофотографий в сквозной точности **16 бит** с сохранением ICC-профилей, `93.1%` ANE-нейросетевой сегментацией `ConvNeXt-Small U-Net` и побитовой неизменностью фона вне масок дефектов.

![DustGone Light EN Mask Overlay](docs/screenshots/dustgone_light_en.png)

---

## Key Highlights / Ключевые возможности (`v1.3.0`)

- **Session Sparse 16-bit Cache, Left-Gallery Pre-Cleaning & Zero-Recompute Export (`v1.3.0`):**
  - **Left-Gallery "Clean Unprocessed (N)":** Pre-cleans only unprepared photos directly in the gallery sidebar with per-row status badges, inline progress/cancel, and instant preview hydration when switching between prepared frames (`InspectorView.swift` untouched).
  - **Ephemeral LZFSE `SparseDelta16` Cache & Fast-Path Batch Export:** Stores only modified 16-bit pixels inside `changedMask` under a `1.5 GB` LRU budget (cleared cleanly on app exit + stale-PID cleanup on launch) so preview switching and batch export skip redundant `detect()`/`restore()` passes with `0` outside-mask diffs.
  - **Zero-Quality-Loss Track B Parallel Speedups & Actor Safety:** Parallelized `ProtectionMaps`, `HairDetector` scales, `DefectDetector` Top-Hat/Z-scores, `LocalTangentField`, `SpecializedDetectors`, unsafe-pointer `DustSegANE` assembly, and row-major `boxBlur` (`-10.8%` warm 24 MP wall time, `-12.3%` on 13-photo CC0 suite, `100%` bit-identical metrics), plus `RetouchSession` checkout locking and `@MainActor` edit serialization (`81/81` XCTest PASS).

- **Performance, Curved Dark-Hair Rescue & Studio UX (`v1.2.0`):**
  - **1.47× Faster Warm 24 MP Processing & Zero Quality Loss:** Parallelized `DetectTileContext` pipelines, vectorized O(1) noise/CCL passes, flat cache indexing, and quantized probability caching reduce warm 24 MP wall time **`18.15 → 12.38 s`** (`1.47×`), stage `fusionAndCCL` **`3,059.0 → 220.1 ms`** (`13.9×`), and Suite B Peak RSS **`950.2 → 826.7 MB`** (`-123.5 MB`) with **`0`** outside-mask diffs.
  - **Long Curved Dark Hairs & Zero Dark-Seam False Positives:** Flank persistence verification in `ProtectionMaps.computeTextureShield` + isolated `dhMask` dark-hair rescue + ruler-straight dark-seam suppression (`isRulerStraightDarkSeam`) raise curved dark-hair quality **`5/6 → 6/6`** (**`17.47 → 41.84 dB`**, PixF1 `0.525 → 0.9136`) while eliminating dark casing-seam FPs (`0 / 0 px` in both `hybrid` and `classicalPhysics`).
  - **Defect-Jump Navigation & One-Click Smudge Spot:** Top-right canvas defect navigator (`Tab` / `Shift+Tab`, `X` toggle enabled) + `Smudge Spot` (`O`, `MaskProcessor.smartSmudgeSpotMask` -> `SmudgeInpainter` with ROI Undo).

- **Smudge & Slight-Defocus Upgrade (`v1.1.0`):**
  - **Scene-Linear `SmudgeInpainter` & 4-Quadrant `HaloRefiner`:** Reconstructs semi-transparent smudges via pure-Laplace PDE (`useBiharmonicRefinement: false`, zero interior dome overshoot) + high-frequency texture preservation (`+5.90 dB` across 4 new smudge/defocus regimes `42.82 → 48.72 dB`, `smudge_semi_transparent_smooth = 54.38 dB`, `0` outside-mask diffs) and captures isotropic defocused PSF skirts while rejecting asymmetric macro chamfers.
  - **Compact Defocused Dust & `2×` Grid `detectSmudges`:** Prevents circular defocused specks (`34.0 → 42.8 dB` on FDM ridges) from misrouting as hairs and adds a fast `2×` grid CIE `L*a*b*` smudge detector with tile-level wood-grain clutter vetoes (`8/10` smudge recall at `1.0` precision, `+5.30 dB` on defocused dust `45.34 → 50.64 dB` in `.hybrid` without FP regression).

- **Clean Streamlined Studio UI, Fixed Overlay/Split Controls & Smart Mask-Free Auto Mode (`v1.0.0`):**
  - **Streamlined Primary Inspector & Toolbar:** Everyday retouching stays focused on Mode, **`Auto (Recommended)`** profile, 3 primary sliders (`Sensitivity`, `Restoration Intensity`, `Brush Size`), Defect Types, and explicit Zone controls; specialized tuning (`DetectorBackend`, `Defocus Dust`, `Halo Refinement`, `Text & Digit Protection`, `ANE Cascade`, `Smart Subject Focus`, `Auto-Isolate on Open`) lives cleanly inside collapsed `Advanced Settings`.
  - **Strict Overlay Hiding & Pure Before/After Split:** Hiding zone overlays (`Z` or eye button) immediately removes tints even while a zone brush is active; `Split` (`До / После`) renders 100% pure unmasked Before and After pixels and keeps the draggable divider clamped inside the visible viewport across `Fit`–`800%` zoom.
  - **Layout-Independent RU/EN Shortcuts:** All single-key studio shortcuts (`V`, `J`, `L`, `B`, `E`, `K`, `A`, `P`, `S`, `H`, `M` Mask toggle, `Z` Zone toggle, `N`, `[`, `]`, Hold `\`) match physical ANSI keycodes so they work identically in Russian and English keyboard layouts.
  - **Smart Silent Foreground Focus (`smartAutoForeground`):** Under **`Auto (Recommended)`** (`autoMaterial`) with zero user zones, `DefectDetector` silently isolates the product and classifies material/LCD zones internally (`session.zones` stays empty, `13.9 s/frame` on 24 MP real macro photos, `ImageEditState` `schemaVersion = 2`).
- **Shadow-Aware Hair Removal Breakthrough (`HairMaskRefiner` + `RibbonHairInpainter`, `v0.8.0`):**
  - `HairMaskRefiner` expands curvilinear masks along orthogonal gradients to capture **one-sided opposite-polarity drop-shadow skirts** (stopped strictly at `edgeShield`/`textShield` boundaries) and bridges collinear `3–14 px` hair fragments; 4-scale `HairDetector` (`[1.0, 2.0, 3.2, 4.5]`) catches defocused wide strands.
  - `RibbonHairInpainter` selects direct `FrequencySelectiveInpainter` (2D FFT FSR), Criminisi `PatchTexture`, or orthogonal harmonic + sensor-noise synthesis inside a clean ribbon envelope (`+14.79 dB` PSNR `21.49 → 36.28 dB`, SSIM `0.3027 → 0.9765` on `hair_with_shadow`), lifting 11-regime `adaptive` restoration to **`45.39 dB`** (`0.9758` SSIM, **`0.81` dE2000**, **`79.88 dB`** `TrueCleanRingPSNR`, **`0`** outside-mask diffs).

- **16-bit End-to-End Precision (48-bpp RGB / 64-bpp RGBA):** Lossless decoding and export via `ImageIO` / `CoreGraphics` for 16-bit TIFF (`Uncompressed`, `LZW`, `PackBits`), 16-bit PNG, and 8-bit TIFF/PNG/JPEG without intermediate `uint8` rounding.
- **100% Bit-Exact Background Invariance & Zero Clean-Neighbor Collateral (`v0.7.0`):**
  - Pixels outside the active restoration mask (`changedMask`) remain **bit-for-bit identical** to the source (`outsideMaskDiffCount == 0`).
  - `DefectCandidate.isHaloRefined` guard prevents double `HaloRefiner` core growth, `RestorationRouter` excludes outer low-alpha feather bloat from `combinedMask` for automatic defects, `estimateLocalDefocusSigma` rejects false bokeh on smooth 16-bit gradients, and fractional blending runs in **scene-linear Float32 light** (`ColorSpaceManager`) before delinearization—cutting `CollateralPixelRatio` **`7.1×`** (`1.763 → 0.248`, `TrueCleanCollateralRatio = 0.027`, **`0.000`** across synthetic/near-edge regimes) and achieving **`70.85 dB` `TrueCleanRingPSNR`**.
- **Frequency Selective Reconstruction (`FrequencySelectiveInpainter`) & Upgraded Classical Suite (`v0.7.0`):**
  - Added Seiler & Kaup IEEE TIP 2015 **2D FFT (`vDSP_fft2d_zop`) Frequency Selective Reconstruction** (`.frequencySelective`) with an integrated 4-neighbor **geodesic edge-barrier** preventing cross-border color bleed on high-contrast product boundaries (`+7.92 dB` over patch-based near-edge fill).
  - Added Georgiev / Pérez exact Dirichlet **`PoissonBlender.seamlessHeal`**, upgraded `PatchTextureInpainter` with **Criminisi confidence × isophote priority** and **Top-3 Boltzmann-weighted donor aggregation** without blind `1.12×` unsharp overshoot, and removed artificial grain on clean 16-bit ramps in `HarmonicInpainter` / `DirectionalLayerInpainter` — lifting `adaptive` restoration to **`46.21 dB` PSNR** (`0.9736` SSIM, `0.90 / 1.75` dE2000; `+8.44 dB` on curved hair, `+3.27 dB` on curved FDM, `+1.61 dB` near edges).
- **`DustSegANE` `v0.6.0` (`ConvNeXt_Small_UNet` GroupNorm/LayerNorm, `93.1%` ANE):**
  - Upgraded from `ResNet34-UNet` (BatchNorm) to a BatchNorm-free **ImageNet-pretrained `convnext_small.fb_in22k_ft_in1k` U-Net** (`107.8 MB` FP16, `637/684` ops = **`93.1%` ANE**, `47` GPU, **`0` CPU** via `MLComputePlan`), trained with multi-corpus real industrial data (`VisA` + `MVTec AD` + CC0/real-sprite surfaces + `Synth-16bit`) via `scripts/train_dustseg_v4.py`.
  - Paired with diagonal Zhang-Suen foreshortening tolerance and diagonal-span macro-bevel invariants in `DefectDetector.swift`, cutting unseen studio macro dust & hair miss rates by **5.8×** (`Dust Recall 0.0476 → 0.2762`, **3.0×+ hair recall** `0.0 → 0.1304` with `ObjP 0.1351 → 0.2066`, **`-19.6%` fewer forbidden-geometry FPs**, and `outDiffs = 0` vs `v0.5.1`).
- **Zero-Fuss Daily Studio Workflow (`Phase 4`):**
  - **Sub-50 ms `QuantizedProbabilityCache` (`4 B/px`):** Stores `UInt8 × 4` probability maps over the active ROI so sensitivity sliders, confidence thresholds, and defect-type toggles update live in **`< 50 ms`** without re-running Core ML/ANE.
  - **One-Click Series Calibration (`SessionCalibrationAdapter`):** Pure-Swift L2-regularized logistic calibrator (`Calibrate for Series` / `Подстроить под серию`) learns bounded confidence shifts (`[-0.22, +0.22]`) in **`< 15 ms`** from approved uncertain defects, manual brush/spot/hair heals, and rejected false positives, saving cleanly inside `RetouchSettings` (`Copy/Apply Settings`).
  - **Single-Click Geodesic Smart Hair Trace (`L`):** Bidirectional `+`/`-` tangent ridge trace tracks curved bright, dark, and colored lint along structural ridges (`±140 px`) with a single click.
- **Scale-Gated Dual-Scale Context & Passive LCD Protection:**
  - `DustSegANEDetector` applies `0.5x` context defect lifting strictly when `ctxScale >= 0.35`, and `MaterialZoneClassifier.detectPassiveLCDDigitProtectZone` automatically shields reflective monochrome LCD numerals, decimal points, `%`, and `°` symbols (`bgMeanL >= 0.14`) under all profiles while keeping dark FDM/plastic housings unblocked.
- **Evidence-Driven 16-bit Restoration (LaMa A/B/C Verified):**
  - Paired A/B/C evaluation (`eval_v1` + `test_v2`) proved dust/hair/smudge 16-bit scene-linear classical restoration (`Harmonic` + `Directional` + `PatchTexture v2` + Screened Poisson) outperforms forced Core ML `LaMaFP32` (`+0.10…+0.12 dB` PSNR, **`1.5×` faster**, **`1.1 GB` lower Peak RSS**, **`195.4 MB`** saved bundle space), so `LaMaFP32` remains strictly optional (`--allow-ml`).
- **Native macOS `HSplitView` Inspector & Non-Blocking Concurrency:**
  - `idleUpdateNSViewCount == 0`, strict `NSThemeFrame.hitTest(_:)` + live `NSEvent` click verification (`23/24` controls in both `GUIRunner` and `WindowGroup`), sub-millisecond dirty-rect display preview (`0.21–0.58 ms` on `3840x2560`), and `0` leaks (`/usr/bin/leaks`).
- **Wide-Gamut Color & Non-Destructive Guard:** Preserves embedded ICC profiles byte-for-byte (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`), EXIF/TIFF/IPTC/XMP metadata, and refuses to overwrite source files (`cannotOverwriteSource` / `wouldOverwriteSource`).

---

## Visual Examples / Примеры интерфейса и «До / После»

| Light / Mask Overlay (EN) | Dark Mode (EN) | Light Mode (RU) |
| :---: | :---: | :---: |
| ![Light EN](docs/screenshots/dustgone_light_en.png) | ![Dark EN](docs/screenshots/dustgone_dark_en.png) | ![Light RU](docs/screenshots/dustgone_light_ru.png) |

| Split Before / After | 200% Zoom Before / After (Clipped Viewport) | Dark Mode (RU) |
| :---: | :---: | :---: |
| ![Split Light](docs/screenshots/dustgone_split_light.png) | ![Zoom 200% Split Light](docs/screenshots/dustgone_zoom200_light.png) | ![Dark RU](docs/screenshots/dustgone_dark_ru.png) |

Visual before/after comparison crops in [`testdata/examples/`](testdata/examples/):
- [`v020_compare_01_matte_plastic.png`](testdata/examples/v020_compare_01_matte_plastic.png) — bright dust and smudge removed cleanly near `DUSTGONE` lettering on matte plastic.
- [`v020_compare_02_fdm_print.png`](testdata/examples/v020_compare_02_fdm_print.png) — long curved hair removed across periodic FDM layer ridges while keeping ridges and barcode intact.
- [`v020_compare_03_brushed_metal.png`](testdata/examples/v020_compare_03_brushed_metal.png) — bright specular dust and curved strands removed on brushed metal while preserving `-BRU` embossed text.
- [`v020_compare_04_real_aqua_metal.png`](testdata/examples/v020_compare_04_real_aqua_metal.png) — real CC0 coated aqua metal macro dust specks removed cleanly without smear residues.
- Plus original `v0.1.0` examples (`example_01`–`example_05`).

---

## Requirements & Build / Требования и сборка

- **Platform:** Apple Silicon Mac (`arm64`), **macOS 15.0+**, Swift 6 toolchain (Xcode 16+ / Swift 6.0+).
- **Zero external Swift package dependencies:** Built exclusively on native Apple frameworks (`ImageIO`, `CoreGraphics`, `ColorSync`, `Accelerate`, `Metal`, `CoreML`, `Vision`, `UniformTypeIdentifiers`, `AppKit`, `SwiftUI`).

### Prebuilt Install (macOS Gatekeeper Note) / Установка готовой сборки

Prebuilt releases (`DustGone-v1.3.0-macos-arm64.zip`) are signed with a local **ad-hoc** signature (`codesign --force --deep --sign -`), not an Apple Developer ID / notarized ticket. After unzipping into `/Applications/`:

```bash
# Clear macOS download quarantine attribute before first launch
xattr -cr /Applications/DustGone.app
open /Applications/DustGone.app
```

### Build from Source / Сборка из исходников

```bash
# 1. Run core 16-bit & restoration unit tests (works out-of-the-box without downloading 108 MB weights)
swift test --parallel --num-workers 2

# 2. (Optional, recommended for full Hybrid / ANE mode) Download & verify DustSegANE v0.6.0 (CC BY-NC-SA 4.0)
./scripts/download_models.sh

# 3. Build Release DustGone.app and CLI, assemble bundle, compile Core ML ANE models, and ad-hoc sign
./scripts/build_app.sh

# 4. Launch the native macOS app
open build/Release/DustGone.app

# 5. Run CLI & MLComputePlan ANE diagnostics
./build/Release/DustGone.app/Contents/Helpers/dustgone doctor

# 6. (Optional) Install SAM 2.1 Tiny Core ML models for click-to-segment (S)
./scripts/install_v3_models.sh

# 7. Package distributable release archives + SHA256SUMS.txt into build/dist/
./scripts/package_release.sh
```

> **Rollback Branches:** Previous releases preserved on `release/v1.2.0` (`v1.2.0`), `release/v1.1.0` (`v1.1.0`), `release/v1.0.0` (`v1.0.0`), `release/v0.8.0` (`v0.8.0`), `release/v0.7.0` (`v0.7.0`), `release/v0.6.0` (`v0.6.0`), `release/v0.5.1` (`v0.5.1`), `release/v0.4.0` (`v0.4.0`), and `release/v0.3.0` (`v0.3.0`).

---

## GUI Modes, Profiles & Studio Shortcuts / Интерфейс, профили и горячие клавиши

### Processing Modes (`ProcessingMode`) & Backends (`DetectorBackend`)
1. **Auto (`automatic`):** Applies restoration to all `.confirmed` defects inside active zones automatically.
2. **Semi-Auto (`semiAutomatic`):** Applies `.confirmed` defects and highlights `.uncertain` candidates in amber rings (with semantic class and `% ANE` badges) for click or keyboard triage.
3. **Manual (`manual`):** Disables automatic candidates so you paint/heal strictly with manual tools.
- **Backends:** `Hybrid (Recommended)` (`hybrid`), `Classical Physics (16-bit)` (`classicalPhysics`), `Dense ANE Segmentation` (`denseANE`).

### 11 Material Profiles (`MaterialProfile`)
| Profile (`--profile`) | Target Surface / Поверхность | Key Tuning / Особенности |
| :--- | :--- | :--- |
| `autoMaterial` | **Auto (Recommended)** | Smart silent subject + `FDM`/`Plastic`/`Glass`/`LCD` protection with zero visible masks (`smartAutoForeground: true`, `0.56` sens) |
| `mattePlastic` | Matte / soft-touch plastic | Balanced dust & lint sensitivity (`0.62`), `adaptive` router |
| `glossyPlastic` | Glossy plastic, acrylic | High specular highlight protection (`0.86`), `featherRadius: 2.0` |
| `metal` | Anodized / smooth metal | Bevel edge (`0.82`) & specular highlight (`0.82`) protection |
| `brushedMetal` | Brushed / satin metal | `preservePeriodicRidges: true`, directional ridge suppression (`0.82`), `directional` |
| `fdmPrint` | 3D-printed FDM / FFF layers | Strong periodic layer ridge protection (`0.90`), `directional` |
| `fdmDark` | Dark-filament FDM 3D prints | Tuned for dark ridges (`dustLightDetection: true`, `dustDarkDetection: false`, `textProtection: 0.85`) |
| `fdmLight` | Light-filament FDM 3D prints | Tuned for light ridges (`dustLightDetection: true`, `dustDarkDetection: true`, `textProtection: 0.85`) |
| `glassDisplay` | Glass, LCD / OLED displays | Specular protection (`0.90`), `textProtectionStrength: 0.95`, `harmonic` |
| `complexTexture` | Woven fabric, leather, ceramic, carbon | Conservative threshold (`0.82`), frequency-separated `patchTexture` |
| `custom` | User-tuned parameters | Starts from `mattePlastic` defaults; live-updates on slider/toggle edits |

### Studio Tools, Triage & Keyboard Shortcuts
- **Canvas & Zone Tools:** Pan / Inspect (`V`), Spot Heal (`J`), Hair Trace (`L`), Mask Brush (`B`), Mask Eraser (`E`), Sample Dust (`K`), Auto Mask Brush (`A`), Protect Brush (`P`), SAM 2 Click Select (`S`), Brush Radius (`[` / `]`) — physical-key mapped for both EN and RU layouts.
- **Studio Inspection & Fast Triage:**
  - **Mask Overlay (`M`) / Zone Overlay (`Z`) / Hold `\` Before Preview:** Instant single-key mask and zone visibility toggles plus pure unmasked Before/After `Split`.
  - **Spot Check (`H`):** Non-destructive high-contrast spot inspection overlay highlighting subtle dust & residual halos without mutating `workingBuffer`.
  - **Sample Dust (`K`):** Click any missed speck to probe CIE `L*` / tangent Z-score / ANE score, boost sensitivity, and promote matching defects.
  - **Fast Triage:** Next / Prev uncertain (`N` / `⇧N`), Approve & advance (`Return` / `Enter`), Reject & advance (`Delete`), Hold `\` for instant Original Before preview, `←` / `→` gallery navigation.
- **Export Queue & Copy/Apply:** Toggle non-blocking Export Queue (`⇧⌘E`), Copy Settings & Zones (`⇧⌘C`), Apply Settings & Zones (`⇧⌘V`), Open (`⌘O`), Open Folder (`⇧⌘O`), Export (`⌘E`), Undo (`⌘Z`), Redo (`⇧⌘Z`), Reset (`⌘R`), Fit / 100% / 200% (`⌘0` / `⌘1` / `⌘2`).
- **Localization:** Native English (`en.lproj`) and Russian (`ru.lproj`) strings.

---

## CLI (`dustgone`) & MCP Server

```bash
# Inspect candidate defects and Auto-Zones without modifying files
dustgone analyze input.tiff --profile autoMaterial --backend hybrid --json

# Export binary defect mask PNG
dustgone mask input.tiff --out mask.png --profile brushedMetal

# Non-destructive single-image cleaning (defaults to <stem>_cleaned.<ext>)
dustgone clean input.tiff --out cleaned.tiff --profile autoMaterial --format tiff-lzw

# Universal defocus, hair-tip tracking, zone & protection controls
dustgone clean input.tiff --out cleaned.tiff \
  --backend hybrid --auto-subject --auto-zones \
  --defocus-dust 0.70 --text-protection 0.90 --inpaint-radius 4.0

# Compatibility / ablation flags
dustgone clean input.tiff --out cleaned.tiff \
  --backend classicalPhysics --no-auto-subject --no-auto-zones \
  --no-ane-cascade --no-halo-refinement --no-linear-light --no-hair-tip-tracking

# Batch clean a folder with ResourceGovernor adaptive concurrency
dustgone batch ./01_To_Clean --out-dir ./02_Cleaned --profile autoMaterial --format tiff-lzw --json

# List all 11 profiles & tuned settings
dustgone profiles --json

# Run pure 11-regime restoration accuracy & clean-neighbor benchmark (`v0.8.0`)
dustgone bench-restore --out restore_report.json --strips-dir ./qa_strips

# Check live MLComputePlan ANE dispatch & optional model status
dustgone doctor

# Start local stdio JSON-RPC 2.0 MCP server
dustgone mcp
```

- **MCP Integration:** See [docs/MCP_CONFIG.md](docs/MCP_CONFIG.md) for `mcp_config.json` / `config.toml` setup and tool schemas (`dustgone_analyze`, `dustgone_clean`, `dustgone_batch`, `dustgone_profiles`, `dustgone_verify_16bit`).

---

## Optional Core ML Models (`SAM 2.1 Tiny` & `LaMaFP32`)

DustGone runs **100% natively out-of-the-box** with its bundled `DustSegANE.mlmodelc` (`ConvNeXt_Small_UNet`, `93.1%` ANE) and `DustClassifierANE.mlmodelc`. Optional add-on models install into `~/Library/Application Support/DustGone/Models/`:

- **SAM 2.1 Tiny (`apple/coreml-sam2.1-tiny`, Apache-2.0)** for interactive `S` click segmentation:
  ```bash
  ./scripts/install_v3_models.sh
  ```
- **Float32 Big-LaMa (`LaMaFP32.mlmodelc`, Apache-2.0)** for large smudges/complex textures (`--allow-ml`):
  ```bash
  ./scripts/install_optional_lama_coreml.sh
  ```

---

## Split Licensing & Commercial Use / Лицензирование проекта

DustGone uses a **Split Licensing** model so all code stays free and open for contributions while properly honoring upstream research dataset licenses:

| Component | License | Commercial Use | Notes |
| :--- | :--- | :---: | :--- |
| **Source Code, CLI, MCP, GUI, Docs** (`Sources/`, `Tests/`, `scripts/`) | **Apache-2.0** ([`LICENSE`](LICENSE)) | **Yes** | Patent grant included; PRs welcome ([`CONTRIBUTING.md`](CONTRIBUTING.md)) |
| **`DustClassifierANE` & `testdata/real_samples/`** | **Apache-2.0 / CC0 / Public Domain** ([`SOURCES_AND_LICENSES.md`](testdata/SOURCES_AND_LICENSES.md)) | **Yes** | Trained purely on synthetic 16-bit + CC0 images |
| **Pretrained `DustSegANE v0.6.0` weights** (`DustSegANE.mlmodelc`) | **CC BY-NC-SA 4.0** ([`MODEL_LICENSE.md`](MODEL_LICENSE.md)) | **No** *(Non-Commercial)* | Trained on multi-domain corpora including MVTec AD & VisA |
| **Optional `SAM 2.1 Tiny` & `Big-LaMa` add-ons** | **Apache-2.0** ([`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)) | **Yes** *(upstream terms)* | Downloaded separately by user script |

- **Commercial Usage / Pure Apache-2.0 Mode:** Build without running `./scripts/download_models.sh` (or remove `DustSegANE.mlmodelc` from inside `DustGone.app/Contents/Resources/` and `DustGone_DustGoneCore.bundle/Contents/Resources/`). The app automatically runs in 100% Apache-2.0 **`classicalPhysics` + `DustClassifierANE`** mode.

---

## Reproducible Benchmarks & Verification

- Full architecture details: [ARCHITECTURE.md](ARCHITECTURE.md)
- Reproducible `v0.6.0` benchmarks, `v0.5.1` vs `v0.6.0` real-macro holdout gains, `LaMaFP32` Phase 5 A/B/C results, `MLComputePlan` telemetry, 12–60 MP scaling, `leaks` diagnostics, and live GUI verification: [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
- Readiness checklist & known limitations: [PROJECT_STATE.md](PROJECT_STATE.md)
- Third-party notices & corpus provenance: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- Capture Light/Dark EN/RU + Split + 200% Zoom UI screenshots: `./scripts/capture_gui_screenshots.sh`
