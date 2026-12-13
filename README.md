# DustGone

**Precision-first native macOS (Apple Silicon) utility for non-destructive 16-bit dust, lint, hair, and smudge removal in product and macro photography.**

**DustGone** — нативная утилита для macOS (Apple Silicon, macOS 15+) для неразрушающего удаления пыли, ворсинок, волос и пятен с предметных и макрофотографий в сквозной точности **16 бит** с сохранением ICC-профилей, `98.6%` ANE-нейросетевой сегментацией `ResNet34-UNet` и побитовой неизменностью фона вне масок дефектов.

![DustGone Light EN Mask Overlay](docs/screenshots/dustgone_light_en.png)

---

## Key Highlights / Ключевые возможности (`v0.5.0`)

- **16-bit End-to-End Precision (48-bpp RGB / 64-bpp RGBA):** Lossless decoding and export via `ImageIO` / `CoreGraphics` for 16-bit TIFF (`Uncompressed`, `LZW`, `PackBits`), 16-bit PNG, and 8-bit TIFF/PNG/JPEG without intermediate `uint8` rounding.
- **100% Bit-Exact Background Invariance:** Pixels where `featherAlpha == 0` remain **bit-for-bit identical** to the original source (`outsideMaskDiffCount == 0`), verified programmatically.
- **`DustSegANE v3` (`ResNet34-UNet + Full-Res 512x512 Detail Stem`, `98.6%` ANE):**
  - Bundled FP16 `MLProgram` (`140/142` ops on Apple Neural Engine via `MLComputePlan`, `2` GPU, `0` CPU) combining an ImageNet-pretrained `ResNet34` backbone with a parallel full-resolution `512x512` dilated Detail Stem and CIE `L*` + `0°…180°` `LocalTangentField` features.
  - On `v5_test_bench` (`200` unseen multi-material & defocused tiles), `v0.5.0` `.hybrid` improves object precision **`3.35×`** (`0.2207 → 0.7390`), object recall **`4.48×`** (`0.1172 → 0.5253`), Pixel F1 **`7.55×`** (`0.0392 → 0.2958`), cuts bare wood-grain FPs **`96.9%`**, and lifts PSNR **`+8.96 dB`** (`17.93 → 26.89 dB`).
- **Scale-Gated Dual-Scale Context & Passive LCD Protection:**
  - `DustSegANEDetector` applies `0.5x` context defect lifting strictly when `ctxScale >= 0.35` (preventing large-image downsampling artifacts on structural cutouts/vent holes) while keeping global `protect` active at every resolution.
  - `MaterialZoneClassifier.detectPassiveLCDDigitProtectZone` automatically shields reflective monochrome LCD numerals, decimal points, `%`, and `°` symbols (`bgMeanL >= 0.14`) even under single-material profiles (`fdmPrint`, `mattePlastic`), while keeping dark black FDM/plastic housings unblocked.
- **Sub-Millisecond Incremental Canvas Preview & Responsive macOS 27.2.1 Inspector:**
  - `RetouchSession.updateDisplayPreview(in:)` blits only dirty rectangles into the cached display preview (**`0.21–0.58 ms`** on `3840x2560` vs `< 30 ms` target, bit-for-bit identical to full rebuilds).
  - Non-blocking SwiftUI `.inspector(isPresented:)` + AppKit `PhotoCanvasAppKitView` with `idleUpdateNSViewCount == 0`, `.pickerStyle(.menu)` dropdowns, scoped `.onDrop`, and `17/17` verified `NSView.hitTest(_:)` controls on macOS `27.2.1`.
- **Universal Multi-Material + Defocus Pipeline & Selective Auto-Zones:**
  - `LocalTangentField` (`0°…180°`), `DefocusMap` (`defocusDustSensitivity`), `autoMaterial`, Apple Vision `SubjectIsolator` (hole-area + chroma filtered), `Auto Mask` (`A`) & `Protect` (`P`) brushes, and optional `SAM 2.1 Tiny` (`S`).
  - Scene-linear ROI restoration (`HaloRefiner v2`, `DirectionalLayerInpainter v2`, `PatchMatch v2`, screened `PoissonBlender`, `SensorNoiseModel`), `Spot Check` (`H`), `Sample Dust` (`K`), Fast Triage (`N`/`⇧N`/`Enter`/`Delete`), `ImageEditState`, and non-blocking `Export Queue`.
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

### Build & Run / Сборка и запуск

```bash
# 1. Run full Swift test suite
swift test --parallel --num-workers 2

# 2. Build Release DustGone.app and CLI, assemble bundle, compile Core ML ANE models, and ad-hoc sign
./scripts/build_app.sh

# 3. Launch the native macOS app
open build/Release/DustGone.app

# 4. Run CLI & MLComputePlan ANE diagnostics
./build/Release/DustGone.app/Contents/Helpers/dustgone doctor

# 5. (Optional) Install SAM 2.1 Tiny Core ML models for click-to-segment (S)
./scripts/install_v3_models.sh
```

> **Local Ad-Hoc Code Signing Note:** `scripts/build_app.sh` signs `build/Release/DustGone.app` locally with an ad-hoc signature (`codesign --force --deep --sign -`) and verifies it with `codesign --verify --deep --strict`. The app is **not** signed with a Developer ID certificate or Apple-notarized for public Gatekeeper distribution.

> **Rollback Branches:** Previous releases remain preserved on `release/v0.4.0` (`v0.4.0`) and `release/v0.3.0` (`v0.3.0`).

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
| `autoMaterial` | **Auto Material by Zone** | Automatically routes `FDM`, `Plastic`, and `Glass / Display` zones per region |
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
- **Canvas & Zone Tools:** Pan / Inspect (`V`), Auto Mask Brush (`A`), Protect Brush (`P`), SAM 2 Click Select (`S`), Sample Dust (`K`), Mask Brush (`B`), Mask Eraser (`E`), Spot Heal (`J`), Hair Trace (`L`), Brush Radius (`[` / `]`).
- **Studio Inspection & Fast Triage:**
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

# Check live MLComputePlan ANE dispatch & optional model status
dustgone doctor

# Start local stdio JSON-RPC 2.0 MCP server
dustgone mcp
```

- **MCP Integration:** See [docs/MCP_CONFIG.md](docs/MCP_CONFIG.md) for `mcp_config.json` / `config.toml` setup and tool schemas (`dustgone_analyze`, `dustgone_clean`, `dustgone_batch`, `dustgone_profiles`, `dustgone_verify_16bit`).

---

## Optional Core ML Models (`SAM 2.1 Tiny` & `LaMaFP32`)

DustGone runs **100% natively out-of-the-box** with its bundled `DustSegANE.mlmodelc` v3 (`98.6%` ANE) and `DustClassifierANE.mlmodelc`. Optional add-on models install into `~/Library/Application Support/DustGone/Models/`:

- **SAM 2.1 Tiny (`apple/coreml-sam2.1-tiny`, Apache-2.0)** for interactive `S` click segmentation:
  ```bash
  ./scripts/install_v3_models.sh
  ```
- **Float32 Big-LaMa (`LaMaFP32.mlmodelc`, Apache-2.0)** for large smudges/complex textures (`--allow-ml`):
  ```bash
  ./scripts/install_optional_lama_coreml.sh
  ```

---

## Reproducible Benchmarks & Verification

- Full architecture details: [ARCHITECTURE.md](ARCHITECTURE.md)
- Reproducible `v0.5.0` benchmarks, `v0.3.0` / `v0.4.0` / `v0.5.0` comparisons, `MLComputePlan` telemetry, 12–60 MP scaling, 10/20/50 batch throughput, `leaks` diagnostics, and live GUI verification: [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
- Readiness checklist & known limitations: [PROJECT_STATE.md](PROJECT_STATE.md)
- Third-party notices & corpus provenance: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- Capture Light/Dark EN/RU + Split + 200% Zoom UI screenshots: `./scripts/capture_gui_screenshots.sh`
