# DustGone Architecture (`v0.3.0`)

## 1. High-Level Modular Design

DustGone strictly separates core 16-bit image processing (`DustGoneCore`) from interfaces (`DustGoneCLI`, `DustGoneApp`, `DustGoneTestGen`):

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Interfaces                                                              │
│  ├── Sources/DustGoneApp     (SwiftUI + AppKit NSView canvas, Zones UI) │
│  ├── Sources/DustGoneCLI     (CLI commands + stdio JSON-RPC 2.0 MCP)    │
│  └── Sources/DustGoneTestGen (Deterministic 16-bit synthetic generator) │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ imports DustGoneCore (zero AppKit/SwiftUI)
┌───────────────────────────────▼─────────────────────────────────────────┐
│ Sources/DustGoneCore                                                    │
│  ├── Models/             RetouchTypes, EditHistory (ROI-delta Undo)     │
│  ├── ImageIO/            ImageBuffer16, PrecisionImageIO (16/8-bit)     │
│  ├── ColorManagement/    ColorSpaceManager (Linear Light, Lab, dE2000)  │
│  ├── Segmentation/       ZoneTypes, SubjectIsolator (Vision ANE),       │
│  │                       MaterialZoneClassifier (FDM/Plastic/Glass+LCD),│
│  │                       AutoBrushSelector (Lab+Sobel geodesic brush),  │
│  │                       SAM2ZoneSegmenter (optional SAM 2.1 Tiny)      │
│  ├── Detection/          MorphologyEngine, HairDetector, ProtectionMaps,│
│  │                       SpecializedDetectors (FDM/Plastic/Glass 16b),  │
│  │                       DefectDetector (Stage 1 & Hybrid Fusion),      │
│  │                       DustSegANEDetector (Dense [1,6,512,512] U-Net),│
│  │                       DustPatchClassifier (Stage 2 ANE Cascade)      │
│  ├── MaskProcessing/     MaskProcessor (EDT dilation, tools),           │
│  │                       HaloRefiner (PSF halo + USM ring matting)      │
│  ├── Restoration/        RestorationRouter, PoissonBlender,             │
│  │                       DirectionalLayerInpainter (FDM angle-rotated), │
│  │                       DirectionalInpainter (RK2 streamline),         │
│  │                       HarmonicInpainter, TeleaInpainter,             │
│  │                       NavierStokesInpainter, PatchTextureInpainter,  │
│  │                       SensorNoiseModel, LaMaInpainter,               │
│  │                       MicroInpaintInpainter (opt-in Block D)         │
│  ├── Diagnostics/        ANEDiagnostics (macOS 15+ MLComputePlan audit) │
│  ├── Pipeline/           RetouchSession (actor), BatchQueueManager      │
│  ├── ResourceManagement/ ResourceGovernor, PreviewCache (<= 128 MB LRU) │
│  └── QualityControl/     QualityEvaluator (eval metrics & integrity)    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ bundled & optional Core ML resources
┌───────────────────────────────▼─────────────────────────────────────────┐
│ Bundled:   DustSegANE.mlmodelc (94.5% ANE) + DustClassifierANE.mlmodelc │
│ Optional:  SAM2_1Tiny/*.mlmodelc, LaMaFP32.mlmodelc, MicroInpaintFP32   │
└─────────────────────────────────────────────────────────────────────────┘
```

`DustGoneCore` links only native Apple frameworks (`ImageIO`, `CoreGraphics`, `ColorSync`, `Accelerate`, `Metal`, `CoreML`, `Vision`, `UniformTypeIdentifiers`), allowing headless execution in CLI, MCP, XCTest, and background batch tasks without `NSApplication` or UI dependencies.

---

## 2. Precision-First 16-Bit Image I/O & Scene-Linear Color Pipeline

### `ImageBuffer16` & `PrecisionImageIO`
- **Direct 16-bit / 8-bit Decode:** Uses `CGImageSourceCreateWithURL` (`kCGImageSourceShouldCache: false`) and reads raw pixel values directly from `CGDataProvider` (handling 16-bit big/little endian, `bytesPerRow` stride, RGB/RGBA/Grayscale) or a color-space-preserving `vImage` fallback without premultiplication or sRGB clamping.
- **Original 8-bit Bijection:** Tracks `sourceBitDepth` (`8` or `16`) and preserves exact original `UInt8` representation for 8-bit sources (`pixels8`) while operating uniformly on `[UInt16]` / `Float32` ROIs. Untouched alpha channels (`alpha: [UInt16]?`) are preserved separately.
- **Bijective EXIF Orientation:** Orientations `1...8` are normalized to canonical upright coordinates using exact integer pixel index remapping on load and written with `kCGImagePropertyOrientation = 1` on export.
- **Non-Destructive Guard:** `PrecisionImageIO.validateNonDestructive(sourceURL:destinationURL:)` resolves symlinks and standardizes paths, throwing `PrecisionImageIOError.cannotOverwriteSource` if source and destination resolve to the same file.
- **Lossless Export:** Writes 48-bpp RGB / 64-bpp RGBA 16-bit TIFF (`tiffUncompressed`, `tiffLZW`, `tiffPackBits`), 16-bit PNG, or 8-bit TIFF/PNG/JPEG via `CGDataProvider` (`order16Host`), preserving embedded ICC profiles (`iccProfileData`) and EXIF/TIFF/IPTC/XMP metadata dictionaries.

### Bit-Exact ROI Compositing & Scene-Linear `ColorSpaceManager`
- **Accelerate/vDSP ROI Extraction (`extractFloat32ROI`):** Converts only the padded defect bounding box (`PixelRect`) from `[UInt16]` to planar `Float32` (`PlanarFloatROI`) in `[0.0, 1.0]` using `vDSP_vfltu16` + `vDSP_vsdiv`.
- **Scene-Linear ROI Restoration (`linearLightRestoration`):** Converts local `PlanarFloatROI` buffers into physical linear-light radiance using exact analytical transfer functions (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`) or `ColorSync`/`vImage` linearized counterparts for custom ICC profiles before solving inpainting PDEs or Poisson blending, preventing dark gamma-space averaging halos.
- **Bit-Exact Outside-Mask Invariance (`applyRestoredROI`):** Composites `restored` back into `[UInt16]` using `featherAlpha`. Every pixel with `featherAlpha == 0` is **never written**, guaranteeing `outsideMaskDiffCount == 0`.

---

## 3. Capture One-Style `Segmentation/` Subsystem (Zones & Masks)

All zones are stored as compact `RetouchZone` structs (`ZoneTypes.swift`) holding `BitMask` data strictly in local `rect` coordinates so multi-zone 24–60 MP sessions consume minimal RAM:

1. **`SubjectIsolator` (Apple Vision ANE):**
   - Runs `VNGenerateForegroundInstanceMaskRequest` on a downscaled frame (`defaultMaxDimension = 1536`), refines boundaries, fills interior holes, and emits a `.subjectAuto` inclusion zone excluding wooden tables, cloth backdrops, and studio sweeps.
2. **`MaterialZoneClassifier`:**
   - Analyzes the image (or isolated subject ROI, `defaultMaxAnalysisDimension = 1024`) using luminance, chroma, local standard deviation, and structure-tensor periodicity/orientation to emit typed material inclusion zones:
     - `.materialFDM` (`fdmDark` / `fdmLight` override + estimated `dominantAngleDeg`)
     - `.materialPlastic` (`mattePlastic` / `glossyPlastic` override)
     - `.materialGlass` (`glassDisplay` override)
     - `.protect` (`Display Digits Protect` mask automatically shielding high-contrast LCD numerals, silkscreened text, and indicators inside glass/bezel zones).
3. **`AutoBrushSelector` (CIE Lab + Sobel Geodesic Auto Brush):**
   - Interactive Capture One-style Auto Mask (`A`) and Protect (`P`) brushes executing edge-aware geodesic region growing in CIE L\*a\*b\* + Sobel gradient space inside a bounded stroke ROI (`maxWorkingGridDim = 640`), supporting additive and `⌥`-subtract strokes.
4. **`SAM2ZoneSegmenter` (Optional `SAM 2.1 Tiny` Core ML):**
   - Actor managing `apple/coreml-sam2.1-tiny` (`ImageEncoder`, `PromptEncoder`, `MaskDecoder`, `1024x1024` BGRA input) with per-buffer embedding caching, `MLComputeUnits.all`, and automatic idle unloading (`S` key click-to-segment).

---

## 4. Detection Subsystem (`SpecializedDetectors`, `DustSegANEDetector` & `.hybrid` Fusion)

DustGone supports three selectable `DetectorBackend` modes (`hybrid` default, `classicalPhysics`, `denseANE`), bounded strictly to active inclusion zones and clipped against `.protect` zones:

1. **`DustSegANEDetector` (`DustSegANE.mlmodelc`, 94.5% ANE):**
   - Fixed-shape `[1, 6, 512, 512] -> [1, 4, 512, 512]` FP16 U-Net running on Apple Neural Engine (`69/73` ops ANE, `4` GPU, `0` CPU via `MLComputePlan`).
   - 6 input channels: RGB `[0..2]`, signed 2D local residual `clamp((luma - median15) * 4 + 0.5, 0, 1)` `[3]`, signed 1D row residual `clamp((luma - rowMedian19) * 4 + 0.5, 0, 1)` `[4]`, and Sobel gradient magnitude `[5]`.
   - 4 output probability channels: `brightDust`, `darkDust`, `hair`, and `protect` (suppressing wood grain, text, LCD digits, and specular edges), tiled with Hann-window blending (`tileStride = 448`) and early zone-mask tile skipping.
2. **`SpecializedDetectors` (16-bit Float32 Material Physics):**
   - **FDM 1D Row-Median & Layer-Angle Detector (`FDMRowConfig.darkFDM` / `.lightFDM`):** Estimates dominant layer-line angle (`dominantAngleDeg`), detects off-ridge bright/dark dust and cross-layer hairs with row-MAD & step-diff gating while protecting horizontal/angled FDM layer ridges.
   - **Smooth Molded Plastic & Glass/Display Detectors:** 2D local median/MAD + `textProtectionStrength`-aware digit/label protection and specular glare suppression.
3. **Stage 1 Classical Physics + Stage 2 `DustPatchClassifier` & `.hybrid` Fusion (`DefectDetector`):**
   - `MorphologyEngine`, `HairDetector` (multi-scale Hessian Frangi/Steger + bilateral symmetry), and `ProtectionMaps` (`edgeShield`, `textShield`, `textureShield`, `specularShield`) feed `DustPatchClassifier` (`DustClassifierANE.mlmodelc`, `130.8K` params, 8 semantic classes, `T = 0.95`).
   - In **`.hybrid` mode**, `DustSegANE` probabilities (`protect` veto + defect likelihoods) fuse with `SpecializedDetectors` / `DefectDetector` proposals, rejecting wood grain, engraved text, and LCD numerals before restoration.

---

## 5. `HaloRefiner` & Scene-Linear Restoration (`DirectionalLayerInpainter`, `PoissonBlender`, `SensorNoiseModel`)

1. **`HaloRefiner` (`MaskProcessing`):** Fits a local clean-annulus plane $B(x,y)$ and MAD $\sigma_{\text{bg}}$, radially expanding each core mask across Euclidean distance shells to capture soft optical PSF halos and 1–2 px USM rings while stopping strictly at `edgeShield` and `textShield` boundaries.
2. **`DirectionalLayerInpainter` (`Restoration`):** Designed specifically for FDM 3D prints and brushed striations — estimates or accepts `layerAngleDeg`, rotates the ROI via Catmull-Rom bicubic interpolation when `|angle| >= 0.5°`, interpolates masked horizontal runs from up to 4 clean pixels left/right with matched `std * 0.45` directional micro-texture, rotates back, and leaves outside-mask pixels untouched.
3. **`DirectionalInpainter` (RK2 Streamline + Cubic Hermite) & `PoissonBlender`:** Double-angle harmonic orientation diffusion $(\cos 2\theta, \sin 2\theta)$ + forward/backward RK2 streamline tracing + screened Red-Black SOR Poisson solver $(\Delta - \lambda) u = \operatorname{div}(\nabla\text{base} + \nabla\text{hfDetail}) - \lambda\,\text{base}$.
4. **`SensorNoiseModel` & Optional ML Backends:** Fits Poisson-Gaussian noise $\sigma^2(I) = \max(0, a\cdot I + b)$ for natural grain matching; `LaMaInpainter` (`LaMaFP32.mlmodelc`) and `MicroInpaintInpainter` (`MicroInpaintFP32.mlmodelc`) remain opt-in.

---

## 6. `ANEDiagnostics`, Session State, Resource Governance, CLI/MCP & GUI

- **`ANEDiagnostics`:** Audits bundled and optional Core ML `.mlmodelc` bundles at runtime using macOS 15+ `MLComputePlan.load`, reporting exact ANE/GPU/CPU op counts for `dustgone doctor` and the live GUI `ANE 94.5%` telemetry popover.
- **`RetouchSession` (actor):** Manages `originalBuffer`, `workingBuffer`, `zones` (`[RetouchZone]`), `candidates`, manual masks, unified ROI-delta + zone `EditHistory` Undo/Redo, and `PreviewCache` (LRU $\le 128\text{ MB}$).
- **`ResourceGovernor` & `BatchQueueManager`:** Reads live Mach `task_vm_info.phys_footprint` and thermal state, bounding batch concurrency (`min(4, max(2, cores/2))`, throttling under memory/thermal pressure).
- **`DustGoneCLI` & `MCPServer`:** Single executable (`dustgone`) supporting `analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `dump-proposals`, `doctor`, and `mcp` (stdio JSON-RPC 2.0 with zone/backend/protection parameters).
- **`DustGoneApp`:** 3-pane SwiftUI `NavigationSplitView` + flipped AppKit `PhotoCanvasNSView` (`Fit`–`800%`, draggable Split view, Zones & Masks card with `Select Subject`, `Auto Zones`, per-zone visibility/invert/material override, Auto Brush `A`, Protect Brush `P`, SAM 2 Click `S`, live `ANE %` telemetry pill, and EN/RU localization).
