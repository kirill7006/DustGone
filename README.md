# DustGone

**Precision-first native macOS (Apple Silicon) utility for non-destructive 16-bit dust, lint, hair, and smudge removal in product and macro photography.**

**DustGone** — нативная утилита для macOS (Apple Silicon, macOS 15+) для неразрушающего удаления пыли, ворсинок, волос и пятен с предметных и макрофотографий в сквозной точности **16 бит** с сохранением ICC-профилей, авто-зонами (Vision + материал + ANE) и побитовой неизменностью фона вне масок дефектов.

![DustGone Light EN Mask Overlay](docs/screenshots/dustgone_light_en.png)

---

## Key Highlights / Ключевые возможности

- **16-bit End-to-End Precision (48-bpp RGB / 64-bpp RGBA):** Lossless decoding and export via `ImageIO` / `CoreGraphics` for 16-bit TIFF (`Uncompressed`, `LZW`, `PackBits`), 16-bit PNG, and 8-bit TIFF/PNG/JPEG without intermediate `uint8` rounding.
- **100% Bit-Exact Background Invariance:** Pixels where `featherAlpha == 0` remain **bit-for-bit identical** to the original source (`outsideMaskDiffCount == 0`), verified programmatically.
- **Capture One-Style Auto-Zones & Selective Brushes (`Segmentation/`):**
  - **Vision ANE Subject Isolation (`Select Subject`):** `VNGenerateForegroundInstanceMaskRequest` isolates the foreground product and excludes wood tables/backdrops automatically.
  - **Auto Material Zones (`Auto Zones`):** Partitions the subject into `FDM Surface`, `Plastic Surface`, `Glass / Display`, and automatic `Display Digits Protect` masks shielding LCD numerals and silkscreened labels.
  - **Auto Mask (`A`) & Protect (`P`) Geodesic Brushes:** CIE L\*a\*b\* + Sobel edge-snapping interactive brushes (`⌥`-drag to subtract).
  - **Optional SAM 2.1 Tiny Click Selection (`S`):** Interactive point/box segmentation powered by `apple/coreml-sam2.1-tiny` via `scripts/install_v3_models.sh`.
- **Hybrid Detection & 94.5% ANE `DustSegANE` (`DetectorBackend`):**
  - Selectable `hybrid` (default), `classicalPhysics`, or `denseANE` backends.
  - Bundled `DustSegANE.mlmodelc` (`[1,6,512,512] -> [1,4,512,512]` FP16 U-Net) runs **`69/73` ops (`94.5%`) on the Apple Neural Engine** (`MLComputePlan` verified) alongside `SpecializedDetectors` (16-bit FDM row-median & layer-angle physics) and `DustClassifierANE` (`130.8K` params).
- **Scene-Linear ROI Restoration, `DirectionalLayerInpainter`, `HaloRefiner` & `PoissonBlender`:**
  - `HaloRefiner` captures optical PSF halos & USM rings; `DirectionalLayerInpainter` rotates/interpolates along FDM layer angles; screened `PoissonBlender` and `SensorNoiseModel` match gradient light and sensor grain in scene-linear Float32.
- **Wide-Gamut Color & Non-Destructive Guard:** Preserves embedded ICC profiles byte-for-byte (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`), EXIF/TIFF/IPTC/XMP metadata, and refuses to overwrite source files (`cannotOverwriteSource`).
- **Native macOS GUI + CLI + MCP Server:** SwiftUI + AppKit 3-pane workspace (EN/RU, Light/Dark, live `ANE 94.5%` telemetry pill), `dustgone` CLI, Capture One integration, and stdio JSON-RPC 2.0 MCP server.

---

## Visual Examples / Примеры «До / После»

| Light / Mask Overlay (EN) | Dark Mode (RU) | Split Before / After |
| :---: | :---: | :---: |
| ![Light EN](docs/screenshots/dustgone_light_en.png) | ![Dark RU](docs/screenshots/dustgone_dark_ru.png) | ![Split Light](docs/screenshots/dustgone_split_light.png) |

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
swift test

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

---

## GUI Modes, Profiles & Tools / Интерфейс, режимы и инструменты

### Processing Modes (`ProcessingMode`) & Backends (`DetectorBackend`)
1. **Auto (`automatic`):** Applies restoration to all `.confirmed` defects inside active zones automatically.
2. **Semi-Auto (`semiAutomatic`):** Applies `.confirmed` defects and highlights `.uncertain` candidates in amber rings (with semantic class and `% ANE` badges) for click-to-approve/reject triage.
3. **Manual (`manual`):** Disables automatic candidates so you paint/heal strictly with manual tools.
- **Backends:** `Hybrid (Recommended)` (`hybrid`), `Classical Physics (16-bit)` (`classicalPhysics`), `Dense ANE Segmentation` (`denseANE`).

### 10 Material Profiles (`MaterialProfile`)
| Profile (`--profile`) | Target Surface / Поверхность | Key Tuning / Особенности |
| :--- | :--- | :--- |
| `mattePlastic` | Matte / soft-touch plastic | Balanced dust & lint sensitivity (`0.60`), `adaptive` router |
| `glossyPlastic` | Glossy plastic, acrylic | High specular highlight protection (`0.85`), `featherRadius: 2.0` |
| `metal` | Anodized / smooth metal | Bevel edge (`0.82`) & specular highlight (`0.80`) protection |
| `brushedMetal` | Brushed / satin metal | `preservePeriodicRidges: true`, directional ridge suppression (`0.75`), `directional` |
| `fdmPrint` | 3D-printed FDM / FFF layers | Strong periodic layer ridge protection (`0.90`), `directional` |
| `fdmDark` | Dark-filament FDM 3D prints | Tuned for dark ridges (`dustLightDetection: true`, `dustDarkDetection: false`, `textProtection: 0.85`) |
| `fdmLight` | Light-filament FDM 3D prints | Tuned for light ridges (`dustLightDetection: true`, `dustDarkDetection: true`, `textProtection: 0.85`) |
| `glassDisplay` | Glass, LCD / OLED displays | Specular protection (`0.90`), `textProtectionStrength: 0.95`, `harmonic` |
| `complexTexture` | Woven fabric, carbon, knurling | Conservative threshold (`0.82`), frequency-separated `patchTexture` |
| `custom` | User-tuned parameters | Starts from `mattePlastic` defaults; live-updates on slider/toggle edits |

### Canvas Tools, Zones & Shortcuts
- **Tools:** Pan / Inspect (`V`, or Spacebar-drag), Auto Mask Brush (`A`), Protect Brush (`P`), SAM 2 Click Select (`S`), Mask Brush (`B`), Mask Eraser (`E`), Spot Heal (`J`), Hair Trace (`L`), Brush Radius (`[` / `]`).
- **Zones & Masks Card:** `Select Subject` (Vision ANE), `Auto Zones` (FDM / Plastic / Glass + Display Digits Protect), `Zone Masking` & `Show Overlay` toggles, per-zone visibility, invert, material override, and `Clear All`.
- **Inspector Controls:** `Sensitivity`, `Halo Refinement` (`0–100%`, default `75%`), `Restoration Intensity`, `Text & Digit Protection`, `Brush Size`, `ANE Cascade Filter` (`ANE 94.5%` telemetry badge), and `Scene-Linear Poisson` / `Inpaint Radius` (under Advanced Settings).
- **View Modes:** Result, Original, Draggable Split Before/After (`\`), Mask Overlay (crimson confirmed + pulsing amber uncertain rings).
- **Zoom & Actions:** Trackpad pinch-to-zoom, two-finger scroll pan, Fit (`⌘0`), 100% (`⌘1`), 200% (`⌘2`), up to 800% pixel zoom; Open (`⌘O`), Open Folder (`⇧⌘O`), Export (`⌘E`), Batch Export (`⇧⌘E`), Undo (`⌘Z`), Redo (`⇧⌘Z`), Reset (`⌘R`).
- **Localization:** Native English (`en.lproj`) and Russian (`ru.lproj`) strings.

---

## CLI (`dustgone`) & MCP Server

```bash
# Inspect candidate defects and Auto-Zones without modifying files
dustgone analyze input.tiff --profile fdmPrint --backend hybrid --json

# Export binary defect mask PNG
dustgone mask input.tiff --out mask.png --profile brushedMetal

# Non-destructive single-image cleaning (defaults to <stem>_cleaned.<ext>)
dustgone clean input.tiff --out cleaned.tiff --profile fdmDark --format tiff-lzw

# Zone, backend, and protection controls
dustgone clean input.tiff --out cleaned.tiff \
  --backend hybrid --auto-subject --auto-zones --text-protection 0.9 --inpaint-radius 4.0

# Compatibility / ablation flags
dustgone clean input.tiff --out cleaned.tiff \
  --backend classicalPhysics --no-auto-subject --no-auto-zones --no-ane-cascade --no-halo-refinement --no-linear-light

# Batch clean a folder with ResourceGovernor adaptive concurrency
dustgone batch ./01_To_Clean --out-dir ./02_Cleaned --profile metal --format tiff-lzw --json

# List all 10 profiles & tuned settings
dustgone profiles --json

# Check live MLComputePlan ANE dispatch & optional model status
dustgone doctor

# Start local stdio JSON-RPC 2.0 MCP server (for Antigravity / Codex)
dustgone mcp
```

- **Capture One Integration:** See [docs/CAPTURE_ONE_WORKFLOW.md](docs/CAPTURE_ONE_WORKFLOW.md) for `Edit With -> DustGone.app`, 16-bit TIFF Process Recipes, and non-destructive Watch-Folder setup.
- **MCP Integration:** See [docs/MCP_CONFIG.md](docs/MCP_CONFIG.md) for `mcp_config.json` / `config.toml` setup and tool schemas (`dustgone_analyze`, `dustgone_clean`, `dustgone_batch`, `dustgone_profiles`, `dustgone_verify_16bit`).

---

## Optional Core ML Models (`SAM 2.1 Tiny` & `LaMaFP32`)

DustGone runs **100% natively out-of-the-box** with its bundled `DustSegANE.mlmodelc` (`94.5%` ANE) and `DustClassifierANE.mlmodelc`. Optional add-on models install into `~/Library/Application Support/DustGone/Models/`:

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
- Reproducible `v0.3.0` real-world + paired benchmarks, `MLComputePlan` telemetry, 12–60 MP scaling, batch throughput, and `leaks` diagnostics: [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
- Readiness checklist & known limitations: [PROJECT_STATE.md](PROJECT_STATE.md)
- Run resolution scaling benchmarks: `./scripts/run_benchmarks.sh --warm-runs 3 --include-batch`
- Capture Light/Dark EN/RU UI screenshots: `./scripts/capture_gui_screenshots.sh`
