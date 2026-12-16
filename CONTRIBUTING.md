# Contributing to DustGone

Thank you for helping improve **DustGone**!

## Architecture & Module Boundaries

- **`Sources/DustGoneCore`** — Pure Swift + native Apple frameworks (`ImageIO`, `CoreGraphics`, `ColorSync`, `Accelerate`, `Metal`, `CoreML`, `Vision`) with **zero AppKit/SwiftUI dependencies** and **zero external Swift packages**.
- **`Sources/DustGoneApp`** — Native macOS 15+ SwiftUI + AppKit interface (`HSplitView`, `NSThemeFrame` `.inspector`, Retina canvas, RU/EN localization).
- **`Sources/DustGoneCLI`** — Headless CLI (`dustgone`) and stdio JSON-RPC 2.0 MCP server (`dustgone mcp`).
- **`Sources/DustGoneTestGen`** — Deterministic 16-bit synthetic test image generator.

## Core Engineering Invariants

Every pull request must uphold these non-negotiable guarantees:

1. **Bit-Exact Background Invariance:** Pixels where `featherAlpha == 0` outside active defect masks must remain bit-for-bit identical (`outsideMaskDiffCount == 0`).
2. **16-Bit & Color Profile Preservation:** Never downsample full images globally to 8-bit; preserve embedded ICC profiles byte-for-byte, EXIF orientations `1...8`, and metadata dictionaries.
3. **Non-Destructive File I/O:** Source files must never be overwritten (`cannotOverwriteSource`).
4. **Native-Only Dependencies:** Do not add third-party SwiftPM dependencies unless there is a clear, measured technical justification.

## Areas Where Improvements Are Most Welcome

DustGone intentionally stays focused on specialized, 100% local 16-bit product retouching rather than expanding into a general photo editor. Contributions aligned with this direction are especially appreciated:

1. **Hard-Surface Detection Accuracy:** Improving recall on faint curved hairs over glare/bevels and translucent dust on clear glass/acrylic while keeping engraving and micro-texture false positives near zero.
2. **Open `Apache-2.0 / CC0` Weights:** Contributing open-licensed macro dust/hair pairs to train a fully permissive commercial-friendly replacement for `DustSegANE` (`CC BY-NC-SA 4.0`).
3. **16-Bit Texture-Aware Restoration:** Cleaner linear-light synthesis across sharp edges, directional brushed metal, and periodic FDM ridges without disturbing clean neighbors.
4. **Apple Silicon Metal & Memory Efficiency:** Offloading multi-scale detection/restoration kernels to Metal and tightening peak memory on 45–60 MP batches.
5. **Studio Ergonomics & Accessibility:** Refining keyboard-first triage, Capture One 16-bit TIFF round-trips, and macOS Accessibility support.

## Local Build & Testing

```bash
# Build all targets
swift build -j 2

# Run fast core unit tests
swift test -j 2 --filter "ImageIO16BitTests|PipelineAndMemoryTests|V130BatchCacheAndPerfTests"

# Run full test suite
swift test -j 2

# (Optional) Install DustSegANE v0.6.0 (CC BY-NC-SA 4.0) to run ANE >= 93% tests locally
./scripts/download_models.sh

# Build Release DustGone.app and ad-hoc sign
./scripts/build_app.sh
```

## Licensing of Contributions

- All source code, tests, documentation, and scripts contributed to this repository are licensed under the **Apache License, Version 2.0** (`LICENSE`).
- Keep `DustSegANE` (`CC BY-NC-SA 4.0`) model weights separate in GitHub Releases (`MODEL_LICENSE.md`) and never commit `.mlmodelc` bundles, `.mlpackage` weight blobs `> 5 MB`, or non-public test photos into Git.
