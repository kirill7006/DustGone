# DustGone Project State & Readiness Assessment

**Version:** `0.1.0` | **Platform:** macOS 15.0+ (Apple Silicon `arm64`) | **Build:** Swift 6.0 Release

---

## 1. Readiness Criteria Checklist

| Criterion | Target / Expectation | Verified Status | Evidence |
| :--- | :--- | :---: | :--- |
| **Zero-Error 16-Bit I/O & Color** | 16-bit TIFF/PNG round-trip, ICC byte match (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto RGB`), EXIF `1...8` normalization, non-destructive overwrite guard | **PASS** | `ImageIO16BitTests` (8/8 pass) + `eval` / `cal` (`allBitDepthMatch=true`, `allICCMatch=true`) |
| **Bit-Exact Background Invariance** | `0` modified pixels outside feathered defect masks (`featherAlpha == 0`) | **PASS** | `outsideMaskDiffCount == 0` across all `cal` (12), `eval` (18), `real_samples` (5), and GUI test |
| **Detection Precision (`cal` / `eval`)** | Simple-surface object precision `>= 0.95` on `cal`; strong dust/hair recall with minimal shield FPs | **PASS / PARETO** | `cal`: simple `objP=0.986`, all `objP=0.951`, `HairRec=0.774`, `DustRec=0.842`, `text/edge FPs=0`; `eval`: simple `objP=0.923`, `DustRec=0.812`, `HairRec=0.601` |
| **Float32 Restoration (No `uint8` Quantization)** | Native Accelerate/vImage/vDSP Float32 inpainters + optional Core ML `LaMaFP32` (`Float32` tensor I/O) | **PASS** | `RestorationTests` (4/4 pass); Python Stage 3 `coreml_fp32` `0.0 u16` unmasked error vs `64.26 u16` in `uint8` |
| **Optional Core ML Lifecycle** | Lazy load, automatic `unload()` after batch or 30s idle, zero leaks | **PASS** | `LaMaFP32` `unload()` dropped footprint `691.4 -> 382.9 MB`; `leaks --atExit`: `0` leaks |
| **Resolution Scaling (12–60 MP)** | 24 MP `< 15s`; classical RAM `< 2 GB` up to 60 MP | **PASS** | 12 MP `6.20s` (`922 MB`), 24 MP `12.84s` (`1.13 GB`), 45 MP `22.69s` (`1.49 GB`), 60 MP `30.77s` (`1.75 GB`) |
| **Batch Throughput & Cancellation** | 10/20/50 batch stability, `ResourceGovernor` throttling, cooperative cancel, 0 lingering processes | **PASS** | 50 images in `8.18s` (`0.164 s/img`, peak `722 MB`), `0` lingering processes; cancel verified |
| **Memory Leak Checks** | 0 leaks on 20-image batch, multi-cycle 60 MP, and Core ML lifecycle | **PASS** | `/usr/bin/leaks --atExit`: `0 leaks / 0 bytes` on all 3 runs |
| **Native macOS GUI & Localization** | SwiftUI + AppKit canvas (`Fit`–`800%`), Light/Dark, EN/RU, 7 profiles, 3 modes, manual tools, Capture One `Edit With` | **PASS** | `--gui-functional-test` (`passed: true`), 4 screenshots visually verified |
| **CLI & Stdio MCP Server** | `analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `doctor`, `mcp` | **PASS** | `PipelineAndMemoryTests` (4/4 pass) |
| **Full Unit & Integration Test Suite** | `swift test` clean pass | **PASS** | `23/23` tests pass (0 failures) |

---

## 2. Code Signing & Distribution Status

- **Current Signing Mode:** **Ad-hoc local code signature** (`codesign --force --deep --sign - build/Release/DustGone.app`), verified strictly via `codesign --verify --deep --strict`.
- **Notarization / Developer ID Status:** **Not signed with an Apple Developer ID certificate and not Apple-notarized.**
  - Running on the local build machine works immediately.
  - Distributing the `.app` bundle to other macOS machines via AirDrop/internet download will trigger Gatekeeper warnings until signed with a Developer ID Application certificate and notarized via `notarytool`, or cleared locally by the user.

---

## 3. Honest Limitations & Known Trade-Offs

1. **No Built-in Camera RAW Demosaicing:** DustGone operates exclusively on rendered 16-bit/8-bit raster files (`TIFF`, `PNG`, `JPEG`). Capture One / Lightroom users must export a 16-bit RGB TIFF (`Edit With` or `Process Recipe`) rather than pointing DustGone directly at `.CR3`/`.NEF`/`.ARW`/`.IIQ` RAW files.
2. **Held-Out Detection Generalization (`eval`):**
   - On `cal` (12 images), `DustRec = 0.842` sits just shy of `0.85` as the best Pareto point before `all-surface objectPrecision` drops below `0.91` on `complexTexture`/`fdmPrint`.
   - On held-out `eval` (18 images), `HairRec = 0.601` and `simple-surface objectPrecision = 0.923` reflect harder unseen edge/texture cases (`9` edge FPs, `8` texture FPs). Semi-Auto mode exposes `.uncertain` candidates explicitly so borderline hairs/dust can be reviewed interactively.
3. **Full-Auto Hybrid vs Classical Trade-Off:** Because `LaMaFP32` excels on large/well-localized masks (`34.31 dB` vs `28.83 dB` on oracle GT masks in Exp 3A) but adds ~`200–350 ms` per ROI (and more when FPs occur on complex textures), `allowML` defaults to `false` (classical-only) unless explicitly enabled via `--allow-ml` or the UI toggle.
4. **Optional LaMa Model Not Bundled:** `LaMaFP32.mlmodelc` (~`195 MB`, derived from upstream Apache-2.0 Big-LaMa) is gitignored and installed optionally on demand via `scripts/install_optional_lama_coreml.sh` (requires Python 3.12 + `torch`/`coremltools` to convert from `big-lama.pt`).
5. **Energy Telemetry Unmeasured Without `sudo`:** `powermetrics` requires root privileges (`powermetrics must be invoked as the superuser`) and was not invoked; thermal stability was monitored via `ProcessInfo.thermalState` (remained `.nominal`).
