<div align="center">

<img src="docs/assets/dustgone_banner_en.png" alt="DustGone — Native 16-Bit macOS Dust, Hair & Smudge Removal" width="100%">

<p>
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ru.md">Русский (README.ru.md)</a>
</p>

<p>
  <a href="#quick-start"><img src="docs/assets/btn_download_en.png" alt="Download & Install" height="36"></a>
  &nbsp;&nbsp;
  <a href="#before--after-auto-mode"><img src="docs/assets/btn_examples_en.png" alt="Before / After" height="36"></a>
</p>

[![Latest Release](https://img.shields.io/github/v/release/kirill7006/DustGone?color=0A84FF&label=Release)](https://github.com/kirill7006/DustGone/releases/latest)
[![macOS CI](https://github.com/kirill7006/DustGone/actions/workflows/macos-ci.yml/badge.svg)](https://github.com/kirill7006/DustGone/actions/workflows/macos-ci.yml)
[![Status: Experimental](https://img.shields.io/badge/Status-Experimental-D97706)](#experimental-project--call-for-contributions)
[![Platform: macOS 15+ Apple Silicon](https://img.shields.io/badge/Platform-macOS%2015%2B%20Apple%20Silicon-0A84FF)](#system-requirements)
[![Swift 6](https://img.shields.io/badge/Swift-6.0%2B-F05138)](#2-build-from-source)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue)](LICENSE)
[![DustSegANE Weights: CC BY-NC-SA 4.0](https://img.shields.io/badge/DustSegANE%20Weights-CC%20BY--NC--SA%204.0-orange)](MODEL_LICENSE.md)

</div>

**DustGone** is a native **macOS (Apple Silicon)** utility built for precision **16-bit** automatic and semi-automatic removal of dust, lint, curved hairs, and smudges from product and macro photographs.

Designed as a specialized retouching tool rather than a bloated photo editor, it runs **100% locally** on native Apple frameworks (`ImageIO`, `CoreGraphics`, `ColorSync`, `Accelerate`, `Metal`, `CoreML`, `Vision`, `AppKit`, `SwiftUI`) with zero external Swift dependencies, zero cloud uploads, and **bit-exact pixel invariance outside active masks (`outsideMaskDiffCount == 0`)**.

> [!NOTE]
> **Experimental Open-Source Project:** DustGone is ready for practical 16-bit product retouching, yet reliable automatic detection of subtle dust, lint, curved hairs, and defocus specks across real plastics, metals, glass, and FDM 3D prints remains an open engineering challenge. Treat `v1.3.0` as an experimental foundation — real-world edge cases, feedback, and PRs improving detection, restoration, or performance within this focused native concept are very welcome!

---

## Video Demos

| 16-Bit Product Retouch Showcase (0:36) | Real-Time 4-Click Studio Workflow (0:36) |
| :---: | :---: |
| [![Watch 16-Bit Product Cleaning Showcase](docs/assets/video_showcase_en.jpg)](https://github.com/kirill7006/DustGone/releases/download/v1.3.0/DustGone_Showcase_EN_1080p.mp4) | [![Watch Real-Time Studio Workflow](docs/assets/video_workflow_en.jpg)](https://github.com/kirill7006/DustGone/releases/download/v1.3.0/DustGone_Workflow_EN_1080p.mp4) |

*Full 1080p 60 fps videos with subtle studio audio are attached to [GitHub Releases (`v1.3.0`)](https://github.com/kirill7006/DustGone/releases/latest).*

---

## Before & After (Auto Mode)

Every example below was processed automatically by Release `dustgone 1.3.0` in **strict default Auto mode (`--profile autoMaterial --backend hybrid`)** — zero manual brushes, masks, or slider tuning — on real **16-bit Adobe RGB** commercial product photographs and open-licensed **Public Domain / CC0 / CC BY 4.0** macros:

<p><strong>1. 16-Bit Product Shoot — Stepped Black FDM Stand (<code>3307×4961</code>, <code>16-bit Adobe RGB</code>)</strong> — removes curved white lint fibers and surface dust across diagonal FDM ridges and pocket edges while keeping print layers razor sharp (<code>120</code> defects / <code>3,862 px</code>):</p>
<p><img src="docs/examples/v130_product_01_fdm_ridges.png" alt="16-Bit Product Shoot Dark FDM Ridges Auto Cleaning" width="100%"></p>

<details>
<summary>Inspect exact modified pixels (Auto Mask — 0 diffs outside masks)</summary>

<p><img src="docs/examples/v130_product_01_fdm_mask.png" alt="Pixel-Exact Auto Mask on Dark FDM Ridges" width="100%"></p>

</details>

<p><strong>2. 16-Bit Product Shoot — White Matte Housing Hair &amp; FDM Base (<code>3307×4961</code>, <code>16-bit Adobe RGB</code>)</strong> — clears a curved dark hair on the white housing plus fine dust near the material boundary without softening edges or layer lines (<code>33</code> defects / <code>2,058 px</code>):</p>
<p><img src="docs/examples/v130_product_02_white_housing_hair.png" alt="16-Bit Product Shoot White Matte Housing Hair Removal" width="100%"></p>

<p><strong>3. 16-Bit Product Shoot — Glossy LCD Display, Digits &amp; Matte Bezel (<code>3307×4961</code>, <code>16-bit Adobe RGB</code>)</strong> — removes smudges and dust specs across the bezel, rim, and glass next to monochrome LCD digits while protecting the segments completely (<code>50</code> defects / <code>3,277 px</code>):</p>
<p><img src="docs/examples/v130_product_03_lcd_bezel.png" alt="16-Bit Product Shoot LCD Display and Bezel Cleaning" width="100%"></p>

<p><strong>4. Macro Cleaning Swab &amp; Dark Fiber (<code>4936×3296</code>, <code>CC BY 4.0</code>)</strong> — removes embedded dark fiber inside delicate cotton strands (<code>320</code> defects cleaned):</p>
<p><img src="docs/examples/v130_real_01_fiber_macro.png" alt="Macro Fiber Removal in Default Auto Mode" width="100%"></p>

<p><strong>5. 24 MP Black Vinyl LP (<code>6000×4000</code>, <code>Public Domain</code>)</strong> — clears white dust particles while keeping micro-grooves completely sharp (<code>141</code> defects cleaned):</p>
<p><img src="docs/examples/v130_real_02_vinyl_24mp.png" alt="24 MP Vinyl Micro-Groove Dust Removal" width="100%"></p>

<p><strong>6. Matte IC Package with Laser Markings (<code>1920×1440</code>, <code>CC0 1.0</code>)</strong> — cleans surface dust around markings while leaving laser lettering untouched:</p>
<p><img src="docs/examples/v130_real_03_ic_lettering.png" alt="Matte IC Package Laser Lettering Protection" width="100%"></p>

---

## Native macOS Studio Interface

| Light Mode (Mask Overlay) | Dark Mode (Mask Overlay) |
| :---: | :---: |
| ![Light EN](docs/screenshots/dustgone_light_en.png) | ![Dark EN](docs/screenshots/dustgone_dark_en.png) |

| Split Before / After | 200% Pixel Zoom Split |
| :---: | :---: |
| ![Split Light](docs/screenshots/dustgone_split_light.png) | ![Zoom 200% Split](docs/screenshots/dustgone_zoom200_light.png) |

---

## How It Works & Key Features

<div align="center">
  <img src="docs/assets/pipeline_en.png" alt="DustGone 16-Bit Scene-Linear Pipeline" width="100%">
</div>

- **True End-to-End 16-Bit & Wide-Gamut ICC Precision:** Decodes and exports 48-bpp RGB / 64-bpp RGBA **16-bit TIFF** (`Uncompressed`, `LZW`, `PackBits`), 16-bit PNG, and 8-bit TIFF/PNG/JPEG without intermediate 8-bit truncation, preserving embedded ICC profiles (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto / ROMM RGB`), EXIF/IPTC/XMP metadata, and EXIF orientation (`1...8`). Source files are never overwritten.
- **Hybrid ANE + Classical Physics Detection (`93.1%` ANE):** Fuses a GroupNorm/LayerNorm **ConvNeXt-Small U-Net (`DustSegANE`)** (`637 / 684` ops on Apple Neural Engine, `0` CPU ops) and Stage-2 classifier with multi-scale 16-bit morphology, Hessian hair ridges, structure-tensor tangent fields, and protection shields for **product edges, engraved/printed text, monochrome LCD digits, specular highlights, and FDM 3D-print ridges**.
- **Scene-Linear 16-Bit Restoration & Bit-Exact Background:** Solves PDE restoration in **linear light (`Float32`)** via an adaptive router (`FrequencySelectiveInpainter` 2D FFT, Georgiev/Pérez Dirichlet `PoissonBlender`, directional layer inpainter for FDM/brushed metal, Criminisi `PatchTexture`, shadow-aware `RibbonHairInpainter`, and pure-Laplace `SmudgeInpainter`). Every pixel outside feathered masks remains **bit-for-bit identical** to the source.
- **Left-Gallery Batch Pre-Cleaning & Ephemeral `SparseDelta16` Cache (`v1.3.0`):** Click **`Clean Unprocessed (N)`** above the left gallery to pre-clean unprepared photos sequentially with per-row status badges and instant preview hydration. Modified 16-bit pixels are cached ephemerally with **LZFSE** compression under a bounded `1.5 GB` LRU budget (cleared automatically on app exit) so switching photos and running batch export skip redundant recomputation while remaining 100% bit-identical.
- **Triage, Zones & Interactive Studio Tools:** Switch smoothly between `Auto`, `Semi-Auto` (`N` / `Return` / `Delete`), and `Manual` modes; jump through candidates (`Tab` / `Shift+Tab`, `X`), isolate zones (`Auto Brush` `A`, `Protect` `P`, `Select Subject`, optional `SAM 2.1 Tiny` `S`), inspect subtle specks (`Spot Check` `H`), probe missed dust (`Sample Dust` `K`), or heal manually (`Spot Heal` `J`, `Smudge Spot` `O`, `Hair Trace` `L`, `Mask Brush` `B`, `Eraser` `E`) with **ROI-delta Undo/Redo**.
- **Recommended Capture One Workflow:** Develop camera RAWs (white balance, exposure, lens profile, color grading) in **Capture One** first, export **16-bit TIFF** (`LZW` or `Uncompressed`, preserving ICC), clean dust and lint in **DustGone**, and return clean 16-bit TIFFs without altering Capture One catalogs or losing camera color science.

---

## Quick Start

### System Requirements
- **Mac with Apple Silicon (`arm64`)** — M1, M2, M3, M4 or newer (`16 GB+` unified memory recommended for batch work)
- **macOS 15.0+**
- **Source build only:** Xcode 16+ / Swift 6.0+

### 1. Prebuilt App (Gatekeeper Note)

Release archives (`DustGone-v1.3.0-macos-arm64.zip`) already include the native GUI app, CLI (`dustgone`), `DustClassifierANE`, and `DustSegANE v0.6.0` (`CC BY-NC-SA 4.0`). Because builds are **ad-hoc signed** (`codesign --force --deep --sign -`) rather than Apple-notarized:

1. Download and unzip `DustGone-v1.3.0-macos-arm64.zip` from [GitHub Releases](https://github.com/kirill7006/DustGone/releases/latest), then move `DustGone.app` to `/Applications/`.
2. Clear the macOS download quarantine attribute once before first launch:
   ```bash
   xattr -cr /Applications/DustGone.app
   ```
3. Launch **`DustGone.app`** (or invoke the bundled CLI via `/Applications/DustGone.app/Contents/Helpers/dustgone --help`).

### 2. Build from Source

```bash
# 1. Run core 16-bit & restoration unit tests (works cleanly without downloading 108 MB weights)
swift test --parallel --num-workers 2

# 2. (Optional, recommended for Hybrid / ANE mode) Download & verify DustSegANE v0.6.0 (CC BY-NC-SA 4.0)
./scripts/download_models.sh

# 3. Build Release DustGone.app and CLI, compile Core ML models, and ad-hoc sign
./scripts/build_app.sh

# 4. Launch the app
open build/Release/DustGone.app

# 5. Verify MLComputePlan ANE dispatch & optional model status
./build/Release/DustGone.app/Contents/Helpers/dustgone doctor
```

> **Optional Add-On Models** (installed into `~/Library/Application Support/DustGone/Models/`, Apache-2.0):
> - **SAM 2.1 Tiny** (`apple/coreml-sam2.1-tiny`) for click-to-segment (`S`): `./scripts/install_v3_models.sh`
> - **Big-LaMa FP32** (`saic-mdal/lama`) for `--allow-ml` experiments: `./scripts/install_optional_lama_coreml.sh`

---

## Profiles, Shortcuts & CLI / MCP

### 11 Material Profiles (`--profile`)
| Profile | Target Surface | Behavior |
| :--- | :--- | :--- |
| `autoMaterial` | **Auto (Recommended)** | Silent foreground & material/LCD zoning with zero visible mask clutter |
| `mattePlastic` | Matte / soft-touch plastic | Balanced bright/dark dust & lint detection (`adaptive` router) |
| `glossyPlastic` | Glossy plastic, acrylic | Strong specular highlight shield (`0.86`), wider feathering |
| `metal` | Anodized / smooth metal | Bevel edge & specular reflection guards |
| `brushedMetal` | Brushed / satin metal | Periodic directional ridge protection + directional layer inpainting |
| `fdmPrint` | 3D-printed FDM / FFF layers | High periodic layer-line protection + cross-ridge hair rescue |
| `fdmDark` | Dark-filament FDM 3D prints | Tuned for bright dust & curved fibers on dark FDM ridges |
| `fdmLight` | Light-filament FDM 3D prints | Tuned for both bright/dark defects on light FDM ridges |
| `glassDisplay` | Glass, LCD / OLED screens | Maximum highlight & digit protection (`textProtection 0.95`) |
| `complexTexture` | Woven fabric, leather, carbon | Conservative thresholding with frequency-separated texture synthesis |
| `custom` | User-tuned parameters | Live-updates on every slider/toggle change (`< 50 ms` probability cache) |

### Studio Keyboard Shortcuts *(Layout-Independent EN / RU)*
- **Tools:** Pan (`V`), Spot Heal (`J`), Hair Trace (`L`), Smudge Spot (`O`), Mask Brush (`B`), Mask Eraser (`E`), Sample Dust (`K`), Auto Mask (`A`), Protect Brush (`P`), SAM 2 Click (`S`), Brush Size (`[` / `]`)
- **View & Triage:** Mask Overlay (`M`), Zone Overlay (`Z`), Spot Check (`H`), Hold `\` (Before Preview), Next/Prev Candidate (`Tab` / `Shift+Tab`, Toggle `X`), Uncertain Triage (`N` / `⇧N` / `Return` / `Delete`)
- **Files & Queue:** Open (`⌘O`), Open Folder (`⇧⌘O`), Export (`⌘E`), Export Queue (`⇧⌘E`), Copy/Apply Settings & Zones (`⇧⌘C` / `⇧⌘V`), Undo/Redo (`⌘Z` / `⇧⌘Z`), Zoom Fit/100%/200% (`⌘0` / `⌘1` / `⌘2`)

### CLI (`dustgone`) & MCP Server
```bash
dustgone analyze input.tiff --profile autoMaterial --backend hybrid --json
dustgone mask input.tiff --out mask.png --profile brushedMetal
dustgone clean input.tiff --out cleaned.tiff --profile autoMaterial --format tiff-lzw
dustgone batch ./to_clean --out-dir ./cleaned --profile autoMaterial --format tiff-lzw --json
dustgone profiles --json
dustgone bench-restore --out restore_report.json --strips-dir ./qa_strips   # 15-regime benchmark
dustgone doctor
dustgone mcp   # stdio JSON-RPC 2.0 MCP server (see docs/MCP_CONFIG.md)
```

---

## Experimental Project & Call for Contributions

DustGone is published as an **open experimental project**. The goal is to stay strictly faithful to its core concept — a fast, 100% local, zero-dependency, **16-bit native macOS (Apple Silicon)** retouching utility with **bit-exact background invariance (`outsideMaskDiffCount == 0`)**, rather than turning into a general photo editor or a heavy cloud/Python stack.

If you shoot product/macro photography or work on image processing, Metal, or Core ML, improvements within this concept are especially welcome:

- **Hard-Surface Detection Accuracy:** Better recall on faint curved hairs over high-glare bevels, translucent dust on clear glass/acrylic, and even fewer false positives on fine engravings or regular micro-textures.
- **Fully Open Apache-2.0 / CC0 Dataset & Weights:** Contributing clean, open-licensed macro dust/hair pairs to train a 100% Apache-2.0 commercial-friendly replacement for `DustSegANE` (`CC BY-NC-SA 4.0`).
- **16-Bit Texture-Aware Restoration:** Sharper linear-light hair/ribbon synthesis across crossing edges, anisotropic brushed metal, and periodic FDM print layers without disturbing clean neighbors.
- **Apple Silicon Metal / ANE Optimization:** Offloading additional multi-scale tile kernels to Metal and reducing peak memory on 45–60 MP batches.
- **Focused Studio Ergonomics:** Keyboard-first triage refinements, smoother Capture One 16-bit TIFF round-trips, and macOS Accessibility polish.

<details>
<summary>Real-world edge case (open area for improvements): slightly defocused specks on matte plastic</summary>

<p>In default Auto mode, sharper specks near the rim are removed while two soft, low-contrast out-of-focus specks on the matte back casing are intentionally left untouched rather than risking plastic grain smearing — a concrete target for better defocused-dust recall:</p>
<p><img src="docs/examples/v130_product_04_back_casing_edgecase.png" alt="Borderline Defocused Dust Edge Case on Matte Plastic" width="100%"></p>

</details>

See [PROJECT_STATE.md](PROJECT_STATE.md) for current measured limitations, read [CONTRIBUTING.md](CONTRIBUTING.md) for non-negotiable engineering invariants, or [open an issue / proposal](https://github.com/kirill7006/DustGone/issues/new/choose).

---

## Split Licensing & Commercial Use

DustGone uses a **Split Licensing** model so the codebase stays open and easy to contribute to under **Apache-2.0** while properly honoring upstream research dataset licenses:

| Component | License | Commercial Use | Details |
| :--- | :--- | :---: | :--- |
| **Source Code, CLI, MCP, GUI, Docs** (`Sources/`, `Tests/`, `scripts/`) | **Apache-2.0** ([`LICENSE`](LICENSE)) | **Yes** | Includes patent grant; PRs welcome ([`CONTRIBUTING.md`](CONTRIBUTING.md)) |
| **`DustClassifierANE` & `testdata/real_samples/`** | **Apache-2.0 / CC0 / Public Domain** ([`SOURCES_AND_LICENSES.md`](testdata/SOURCES_AND_LICENSES.md)) | **Yes** | Trained strictly on synthetic 16-bit + CC0 surfaces |
| **Pretrained `DustSegANE v0.6.0` weights** (`DustSegANE.mlmodelc`) | **CC BY-NC-SA 4.0** ([`MODEL_LICENSE.md`](MODEL_LICENSE.md)) | **No** *(Non-Commercial)* | Trained on corpora including MVTec AD & VisA |
| **Optional `SAM 2.1 Tiny` & `Big-LaMa` add-ons** | **Apache-2.0** ([`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)) | **Yes** *(upstream terms)* | Installed separately by user scripts |

> **Pure Apache-2.0 / Commercial Mode:** Skip `./scripts/download_models.sh` when building from source, or remove `DustSegANE.mlmodelc` from inside `DustGone.app/Contents/Resources/` and `DustGone_DustGoneCore.bundle/Contents/Resources/`. DustGone automatically runs in 100% Apache-2.0 **`classicalPhysics` + `DustClassifierANE`** mode.

---

## Documentation & Benchmarks

- Architecture & 16-bit pipeline details: [ARCHITECTURE.md](ARCHITECTURE.md)
- Reproducible `v1.3.0` benchmarks, scaling, ANE telemetry & LaMa A/B/C study: [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
- Project readiness, signing status & honest limitations: [PROJECT_STATE.md](PROJECT_STATE.md)
- Full release changelog: [CHANGELOG.md](CHANGELOG.md)
- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md) · Scripts index: [scripts/README.md](scripts/README.md) · Third-party notices: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
