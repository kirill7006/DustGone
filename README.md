# DustGone

**Precision-first native macOS (Apple Silicon) utility for non-destructive 16-bit dust, lint, hair, and smudge removal in product and macro photography.**

**DustGone** — нативная утилита для macOS (Apple Silicon, macOS 15+) для неразрушающего удаления пыли, ворсинок, волос и пятен с предметных и макрофотографий в сквозной точности **16 бит** с сохранением ICC-профилей и побитовой неизменностью фона вне масок дефектов.

![DustGone Light EN Mask Overlay](docs/screenshots/dustgone_light_en.png)

---

## Key Highlights / Ключевые возможности

- **16-bit End-to-End Precision (48-bpp RGB / 64-bpp RGBA):** Lossless decoding and export via `ImageIO` / `CoreGraphics` for 16-bit TIFF (`Uncompressed`, `LZW`, `PackBits`), 16-bit PNG, and 8-bit TIFF/PNG/JPEG without intermediate `uint8` rounding.
- **100% Bit-Exact Background Invariance:** Pixels where `featherAlpha == 0` remain **bit-for-bit identical** to the original source (`outsideMaskDiffCount == 0`), verified programmatically.
- **Wide-Gamut Color & Scene-Linear ROI Restoration:** Preserves embedded ICC profiles byte-for-byte (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`) and EXIF/TIFF/IPTC/XMP metadata (with bijective EXIF `1...8` normalization), while linearizing local Float32 ROIs before solving restoration PDEs (`linearLightRestoration`).
- **Two-Stage ANE Cascade Classifier (`DustClassifierANE`):** Bundled `294.4 KB` FP16 Core ML `DualScaleDefectNet` (`batchSize = 32`, ANE+GPU `.all`) filtering Stage 1 proposals into 8 semantic classes with temperature-calibrated confidence and a calibrated pure-Swift 16-feature fallback (`--no-ane-cascade`).
- **Optical PSF + USM `HaloRefiner`:** Fits a local clean-annulus background plane and expands radially to capture soft PSF halo tails and 1–2 px opposite-polarity sharpening rings while stopping cleanly at `edgeShield` and `textShield` boundaries.
- **Screened `PoissonBlender`, RK2 `DirectionalInpainter` & `SensorNoiseModel`:** Gradient-domain Red-Black SOR Poisson blending, curve-aligned RK2 streamline Hermite restoration for brushed metal and FDM ridges, and signal-dependent Poisson-Gaussian sensor grain synthesis (`sigma^2(I) = a*I + b`).
- **Non-Destructive Guard & Structural Shields:** Refuses to overwrite source files (`PrecisionImageIOError.cannotOverwriteSource`) and protects logos/serials (`textShield`), bevels (`edgeShield`), periodic striations (`textureShield`), and studio highlights (`specularShield`).
- **Native macOS GUI + CLI + MCP Server:** SwiftUI + AppKit 3-pane workspace (EN/RU, Light/Dark), `dustgone` CLI, Capture One workflow integration, and stdio JSON-RPC 2.0 MCP server.

---

## Visual Examples / Примеры «До / После»

| Light / Mask Overlay (EN) | Dark Mode (RU) | Split Before / After |
| :---: | :---: | :---: |
| ![Light EN](docs/screenshots/dustgone_light_en.png) | ![Dark RU](docs/screenshots/dustgone_dark_ru.png) | ![Split Light](docs/screenshots/dustgone_split_light.png) |

`v0.1.0` vs `v0.2.0` before/after comparison crops in [`testdata/examples/`](testdata/examples/):
- [`v020_compare_01_matte_plastic.png`](testdata/examples/v020_compare_01_matte_plastic.png) — bright dust and smudge removed cleanly near `DUSTGONE` lettering on matte plastic where `v0.1.0` left residue.
- [`v020_compare_02_fdm_print.png`](testdata/examples/v020_compare_02_fdm_print.png) — long curved hair removed across periodic FDM layer ridges while keeping ridges and barcode intact.
- [`v020_compare_03_brushed_metal.png`](testdata/examples/v020_compare_03_brushed_metal.png) — bright specular dust and curved strands removed on brushed metal while preserving `-BRU` embossed text.
- [`v020_compare_04_real_aqua_metal.png`](testdata/examples/v020_compare_04_real_aqua_metal.png) — real CC0 coated aqua metal macro dust specks removed cleanly without smear residues.
- Plus original `v0.1.0` examples (`example_01`–`example_05`).

---

## Requirements & Build / Требования и сборка

- **Platform:** Apple Silicon Mac (`arm64`), **macOS 15.0+**, Swift 6 toolchain (Xcode 16+ / Swift 6.0+).
- **Zero external Swift package dependencies:** Built exclusively on native Apple frameworks (`ImageIO`, `CoreGraphics`, `ColorSync`, `Accelerate`, `Metal`, `CoreML`, `UniformTypeIdentifiers`, `AppKit`, `SwiftUI`).

### Build & Run / Сборка и запуск

```bash
# 1. Run full Swift test suite (29 tests across 5 suites)
swift test

# 2. Build Release DustGone.app and CLI, assemble bundle, compile DustClassifierANE.mlmodelc, generate icon, and ad-hoc sign
./scripts/build_app.sh

# 3. Launch the native macOS app
open build/Release/DustGone.app

# 4. Run CLI diagnostics
./build/Release/DustGone.app/Contents/Helpers/dustgone doctor
# or via SwiftPM build output:
./.build/release/dustgone doctor
```

> **Local Ad-Hoc Code Signing Note:** `scripts/build_app.sh` signs `build/Release/DustGone.app` locally with an ad-hoc signature (`codesign --force --deep --sign -`) and verifies it with `codesign --verify --deep --strict`. The app is **not** signed with a Developer ID certificate or Apple-notarized for public Gatekeeper distribution; when building from source locally it runs directly, and if copied to another Mac you may need to allow it in macOS Privacy & Security or re-sign locally.

---

## GUI Modes, Profiles & Tools / Интерфейс, режимы и инструменты

### Processing Modes (`ProcessingMode`)
1. **Auto (`automatic`):** Applies restoration to all `.confirmed` defects automatically.
2. **Semi-Auto (`semiAutomatic`):** Applies `.confirmed` defects and highlights `.uncertain` candidates in amber rings (with semantic class and `% ANE` badges) for click-to-approve/reject triage.
3. **Manual (`manual`):** Disables automatic candidates so you paint/heal strictly with manual tools.

### 7 Material Profiles (`MaterialProfile`)
| Profile (`--profile`) | Target Surface / Поверхность | Key Tuning / Особенности |
| :--- | :--- | :--- |
| `mattePlastic` | Matte / soft-touch plastic | Balanced dust & lint sensitivity (`0.60`), `adaptive` router |
| `glossyPlastic` | Glossy plastic, acrylic, glass | High specular highlight protection (`0.85`), `featherRadius: 2.0` |
| `metal` | Anodized / smooth metal | Bevel edge (`0.82`) & specular highlight (`0.80`) protection |
| `brushedMetal` | Brushed / satin metal | `preservePeriodicRidges: true`, directional ridge suppression (`0.75`), `directional` |
| `fdmPrint` | 3D-printed FDM / FFF layers | Strong periodic layer ridge protection (`0.90`), `directional` |
| `complexTexture` | Woven fabric, carbon, knurling | Conservative threshold (`0.82`), frequency-separated `patchTexture` |
| `custom` | User-tuned parameters | Starts from `mattePlastic` defaults; live-updates on slider/toggle edits |

### Canvas Tools, View Modes & Shortcuts
- **Tools:** Pan / Inspect (`V`, or Spacebar-drag), Mask Brush (`B`), Mask Eraser (`E`), Spot Heal (`J`), Hair Trace (`L`), Brush Radius (`[` / `]`).
- **Inspector Controls (`v0.2.0`):** `Sensitivity`, `Halo Refinement` (`0–100%`, default `75%`), `Restoration Intensity`, `ANE Cascade Filter` (`ANE Ready` badge), and `Linear-Light Restoration` toggle (under Advanced Settings).
- **View Modes:** Result, Original, Draggable Split Before/After (`\`), Mask Overlay (crimson confirmed + pulsing amber uncertain rings).
- **Zoom & Navigation:** Trackpad pinch-to-zoom, two-finger scroll pan, Fit (`⌘0`), 100% (`⌘1`), 200% (`⌘2`), up to 800% nearest-neighbor pixel zoom with subtle pixel grid at `>= 400%`.
- **Actions:** Open (`⌘O`), Open Folder (`⇧⌘O`), Export (`⌘E`), Batch Export (`⇧⌘E`), Undo (`⌘Z`), Redo (`⇧⌘Z`), Reset (`⌘R`).
- **Localization:** Native English (`en.lproj`) and Russian (`ru.lproj`) strings.

---

## CLI (`dustgone`) & MCP Server

```bash
# Inspect candidate defects without modifying files
dustgone analyze input.tiff --profile mattePlastic --json

# Export binary defect mask PNG
dustgone mask input.tiff --out mask.png --profile brushedMetal

# Non-destructive single-image cleaning (defaults to <stem>_cleaned.<ext>)
dustgone clean input.tiff --out cleaned.tiff --profile fdmPrint --format tiff-lzw

# Optional ablation / compatibility flags
dustgone clean input.tiff --out cleaned.tiff --halo-strength 0.75 --no-ane-cascade --no-halo-refinement --no-linear-light

# Optional Core ML LaMaFP32 / MicroInpaintFP32 acceleration
dustgone clean input.tiff --out cleaned.tiff --profile mattePlastic --allow-ml

# Batch clean a folder with ResourceGovernor adaptive concurrency
dustgone batch ./01_To_Clean --out-dir ./02_Cleaned --profile metal --format tiff-lzw --json

# List profiles & tuned settings
dustgone profiles --json

# Benchmark on paired synthetic dataset
dustgone benchmark testdata/generated/eval_v1 --json

# Start local stdio JSON-RPC 2.0 MCP server (for Antigravity / Codex)
dustgone mcp
```

- **Capture One Integration:** See [docs/CAPTURE_ONE_WORKFLOW.md](docs/CAPTURE_ONE_WORKFLOW.md) for `Edit With -> DustGone.app`, 16-bit TIFF Process Recipes, and non-destructive Watch-Folder setup.
- **MCP Integration:** See [docs/MCP_CONFIG.md](docs/MCP_CONFIG.md) for `mcp_config.json` / `config.toml` setup and tool schemas (`dustgone_analyze`, `dustgone_clean`, `dustgone_batch`, `dustgone_profiles`, `dustgone_verify_16bit`).

---

## Optional Core ML LaMa (`LaMaFP32.mlmodelc`)

DustGone runs **100% natively** with its bundled `DustClassifierANE` (`294.4 KB`) and Accelerate/vImage/vDSP Float32 restoration pipeline. For large smudges or complex textures, you can optionally install the Float32 Big-LaMa Core ML model (`[1,3,512,512]` Float32 tensor I/O — zero 8-bit `ct.ImageType` quantization):

```bash
./scripts/install_optional_lama_coreml.sh
```

This downloads the upstream Apache-2.0 Big-LaMa checkpoint (pinned MD5/SHA-256 verified), converts 2D RFFT/IRFFT Fourier convolutions to exact Float32 DFT matrix multiplications via `scripts/lama_experiment.py`, compiles `LaMaFP32.mlmodelc`, and installs it into `~/Library/Application Support/DustGone/Models/LaMaFP32.mlmodelc` with checksum verification and an Apache-2.0 notice.

---

## Reproducible Benchmarks & Verification

- Full architecture details: [ARCHITECTURE.md](ARCHITECTURE.md)
- Reproducible metrics, open-source head-to-head comparisons, 12–60 MP scaling, batch throughput, and memory/leak diagnostics: [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
- Readiness checklist & known limitations: [PROJECT_STATE.md](PROJECT_STATE.md)
- Run resolution scaling benchmarks yourself: `./scripts/run_benchmarks.sh --warm-runs 3 --include-batch`
- Capture Light/Dark EN/RU UI screenshots: `./scripts/capture_gui_screenshots.sh`
