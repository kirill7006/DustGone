# DustGone Architecture (`v0.2.0`)

## 1. High-Level Modular Design

DustGone strictly separates core image processing (`DustGoneCore`) from interfaces (`DustGoneCLI`, `DustGoneApp`, `DustGoneTestGen`):

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Interfaces                                                              │
│  ├── Sources/DustGoneApp   (SwiftUI + AppKit NSView canvas, ViewModel)  │
│  ├── Sources/DustGoneCLI   (CLI commands + stdio JSON-RPC 2.0 MCP)      │
│  └── Sources/DustGoneTestGen (Deterministic 16-bit synthetic generator) │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ imports DustGoneCore (zero AppKit/SwiftUI)
┌───────────────────────────────▼─────────────────────────────────────────┐
│ Sources/DustGoneCore                                                    │
│  ├── Models/           RetouchTypes, EditHistory (ROI-delta Undo/Redo)  │
│  ├── ImageIO/          ImageBuffer16, PrecisionImageIO (16/8-bit, EXIF) │
│  ├── ColorManagement/  ColorSpaceManager (Float32 ROI, Linear Light,    │
│  │                     CIE L*a*b*, CIEDE2000)                           │
│  ├── Detection/        MorphologyEngine, HairDetector, ProtectionMaps,  │
│  │                     DefectDetector (Stage 1),                        │
│  │                     DustPatchClassifier (Stage 2 ANE Cascade)        │
│  ├── MaskProcessing/   MaskProcessor (EDT dilation, tools),             │
│  │                     HaloRefiner (PSF halo + USM ring matting)        │
│  ├── Restoration/      RestorationRouter, PoissonBlender,               │
│  │                     DirectionalInpainter (RK2 streamline),           │
│  │                     HarmonicInpainter, TeleaInpainter,               │
│  │                     NavierStokesInpainter, PatchTextureInpainter,    │
│  │                     SensorNoiseModel, LaMaInpainter,                 │
│  │                     MicroInpaintInpainter (opt-in Block D)           │
│  ├── Pipeline/         RetouchSession (actor), BatchQueueManager        │
│  ├── ResourceManagement/ ResourceGovernor, PreviewCache (<= 128 MB LRU) │
│  └── QualityControl/   QualityEvaluator (eval metrics & integrity)      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ bundled Core ML resource
┌───────────────────────────────▼─────────────────────────────────────────┐
│ Sources/DustGoneCore/Resources/DustClassifierANE.mlpackage (294.4 KB)   │
│  DualScaleDefectNet FP16 mlprogram (batchSize = 32, ANE + GPU .all)     │
└─────────────────────────────────────────────────────────────────────────┘
```

`DustGoneCore` links only native Apple frameworks (`ImageIO`, `CoreGraphics`, `ColorSync`, `Accelerate`, `Metal`, `CoreML`, `UniformTypeIdentifiers`), allowing headless execution in CLI, MCP, XCTest, and background batch tasks without `NSApplication` or UI dependencies.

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
- **Scene-Linear ROI Restoration (`linearLightRestoration`):** Before solving inpainting PDEs or Poisson blending, `ColorSpaceManager` converts local `PlanarFloatROI` buffers into physical linear-light luminance/radiance using exact analytical transfer functions (`sRGB` / `Display P3` piecewise gamma, `Adobe RGB (1998)` $\gamma = 563/256$, `ProPhoto / ROMM RGB` linear+1.8 transfer) or `ColorSync`/`vImage` linearized counterparts for custom ICC profiles, and delinearizes cleanly back to the source transfer curve before `UInt16` quantization. This prevents dark gamma-space averaging halos along high-contrast highlights and specular gradients.
- **Bit-Exact Outside-Mask Invariance (`applyRestoredROI`):** Composites `restored` back into `[UInt16]` using `featherAlpha`. Every pixel with `featherAlpha == 0` is **never written**, guaranteeing `outsideMaskDiffCount == 0`.
- **Wide-Gamut & Colorimetry:** Provides local `Float32` ROI conversions (`Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB` $\leftrightarrow$ `sRGB`), CIE XYZ / CIE L\*a\*b\*, and CIEDE2000 ($\Delta E_{00}$) evaluation.

---

## 3. Two-Stage ANE Cascade Detection & Protection Shields

### Stage 1: High-Recall Classical Proposal & Protection Maps (`DefectDetector`)
Detection runs on normalized `Float32` luminance/chroma buffers with cooperative `Task.checkCancellation()`:
1. **`MorphologyEngine`:** $O(1)$-per-pixel separable van Herk / Gil-Werman morphological erosion/dilation (`minFilter`, `maxFilter`, top-hat, black-hat), multi-scale Gaussian pyramids, DoG, and robust local MAD / z-score normalization.
2. **`ProtectionMaps`:**
   - **`edgeShield`:** Multi-scale structure-tensor coherence (`sigma = 12.0` + corner-bridged `r = 28`, `sigma = 5.5`), 5-sample ridge-vs-step differentiation, `edgeBand16`, and `(edgeTangentX, edgeTangentY)`.
   - **`textShield`:** Scale-invariant shape cornerness + multi-window density (`r = 22`, `r = 10`) + vertical barcode detector (`v16`) with stroke dilation.
   - **`textureShield` & `destripePeriodicTexture`:** Broad orientation tensor (`sigma = 9.5`) estimating surface striation tangents on `brushedMetal` and `fdmPrint`, paired with symmetric valid-pair (`+-9, +-15, +-21`) along-ridge median destriping.
   - **`specularShield`:** High-luminance gradient/halo support roll-off protecting studio softbox highlights.
3. **`HairDetector`:** Multi-scale Hessian eigenvalue (`sigma = 1.0, 2.0, 3.2`) Frangi/Steger curvilinear ridgeness with bilateral background symmetry check and tangent-guided hysteresis linking.
4. **Proposal Extraction (`ProposalDumpItem`):** For every Stage 1 connected component, `DefectDetector` extracts a `16`-element `ProposalFeatureVector` (`logArea`, `aspectRatio`, `circularity`, `skeletonLength`, `meanWidth`, `zScore`, `rawContrast`, `chromaContrast`, `bilateralSymmetry`, `edgeOverlap`, `textOverlap`, `textureCoherence`, `textureAlignmentCos`, `specularOverlap`, `edgeBandOverlap`, `localNoise`) plus an `8 x 64 x 64` dual-scale patch (`[0..2]` `1x` residual RGB, `[3]` `1x` mask, `[4..6]` `3x` context RGB, `[7]` `3x` Scharr gradient magnitude).

### Stage 2: Batched ANE Semantic Filter (`DustPatchClassifier`)
- **Model (`DustClassifierANE.mlpackage`):** `DualScaleDefectNet` (`130,828` parameters, `294.4 KB` FP16 `.mlpackage`, `304.6 KB` compiled `.mlmodelc`) bundled inside `DustGoneCore` resources and `DustGone.app/Contents/Resources`.
- **Execution (`batchSize = 32`, `MLComputeUnits.all`):** Runs on Apple Neural Engine + GPU with pooled `MLMultiArray` buffers (`patch [32, 8, 64, 64]`, `features [32, 16]` $\rightarrow$ `logits [32, 8]`) and temperature-calibrated softmax (`T = 0.95`).
- **8 Semantic Classes (`SemanticCandidateClass`):** Classifies each Stage 1 proposal into defect classes (`brightDust`, `darkDust`, `hairOrLint`, `smudge`) vs false-positive structures (`cleanSurfaceTexture`, `structuralEdgeOrBevel`, `textLogoOrBarcode`, `specularGlare`), routing borderline scores to `.uncertain` for Semi-Auto triage and dropping high-confidence structural FPs.
- **Fallback:** When `useANECascade` is disabled (`--no-ane-cascade`) or no Core ML model is present, `DustPatchClassifier` executes a calibrated pure-Swift 16-feature logistic fallback.

---

## 4. `HaloRefiner` PSF + USM Ring Matting (`MaskProcessing`)

Before restoration runs, `HaloRefiner` refines each defect's binary mask in local ROI coordinates (`haloRefinementStrength`, default `0.75`):
1. Fits a local clean-annulus background plane $B(x, y)$ and robust background luminance MAD $\sigma_{\text{bg}}$ (excluding neighboring defects in `otherDefectsMask`).
2. Expands radially across Euclidean distance shells around the Stage 1 core mask to capture soft optical Airy/Gaussian PSF halo tails and 1–2 px opposite-polarity unsharp-mask (USM) sharpening rings.
3. Stops expansion strictly at `edgeShield` and `textShield` boundaries so adjacent product bevels and engraved lettering remain untouched.
4. Produces `HaloRefinementResult` containing the dilated `coreMask` / `coreBoolMask` (passed to inpainters) and smooth raised-cosine `featherAlpha` in `[0, 1]` (zero outside the feathered boundary).

---

## 5. Scene-Linear Restoration Router, `PoissonBlender`, `DirectionalInpainter` & `SensorNoiseModel`

`RestorationRouter` tracks a global `pendingDirtyMask` `BitMask` so neighboring defects inside an ROI's padding annulus are excluded from donor sampling, and coordinates restoration across:

- **`DirectionalInpainter` (RK2 Streamline + Cubic Hermite):**
  1. Computes a smooth biharmonic baseline via `HarmonicInpainter`.
  2. Harmonically diffuses clean-annulus double-angle orientation $(\cos 2\theta, \sin 2\theta)$ across the defect mask.
  3. Traces forward and backward **2nd-order Runge-Kutta (RK2) streamlines** along the smooth tangent field to locate matching boundary entry/exit points, performs cross-stream monotonic cubic Hermite interpolation, transfers streamline-curved high-frequency donor detail, and applies tangential anisotropic smoothing.
- **`PoissonBlender` (Screened Gradient-Domain Solver):**
  - Fast Float32 Red-Black SOR solver on `PlanarFloatROI` solving $(\Delta - \lambda) u = \operatorname{div}(\nabla\text{base} + \nabla\text{hfDetail}) - \lambda\,\text{base}$ with Dirichlet boundaries on `!coreMask` and physical ROI envelope clamping (`clampMargin = 0.04`). Eliminates tonal steps on steep metal and plastic lighting gradients while preserving high-frequency detail.
- **`SensorNoiseModel` (Signal-Dependent Grain Synthesis):**
  - Fits Poisson-Gaussian noise $\sigma^2(I) = \max(0, a \cdot I + b)$ across clean-annulus luminance bins via edge-excluded MAD residuals (`fit`), records clean-annulus 4-neighbor Laplacian variance, and synthesizes matching weakly-correlated sensor grain inside restored regions so filled spots do not look plastically smooth.
- **Additional Classical & Optional ML Backends:**
  - `HarmonicInpainter` (Red-Black SOR Laplace/biharmonic), `TeleaInpainter` (Float32 FMM), `NavierStokesInpainter` (Float32 vorticity PDE), and `PatchTextureInpainter` (`vDSP_distancesq` frequency-separated patch synthesis).
  - `LaMaInpainter` (optional Core ML `LaMaFP32.mlmodelc`, `[1,3,512,512]` Float32 tensor I/O with DFT-matmul Fourier convolutions and 30s idle auto-unload).
  - `MicroInpaintInpainter` (opt-in Block D `MicroInpaintFP32.mlmodelc`, `[1,3,128,128]` Float32 tensor I/O, disabled by default per ablation).

---

## 6. Session State, Resource Governance, CLI/MCP & GUI

- **`RetouchSession` (actor):** Holds `originalBuffer`, `workingBuffer`, `candidates` (including `semanticClass` and `classifierScore`), `manualBrushMask`, `manualEraserMask`, `changedMask`, ROI-delta `EditHistory`, and `PreviewCache` (LRU $\le 128\text{ MB}$).
- **`ResourceGovernor` & `BatchQueueManager`:** Reads live Mach `task_vm_info.phys_footprint` and `ProcessInfo.thermalState`. Default batch concurrency (`min(4, max(2, cores/2))`) automatically throttles at `> 2.5 GiB` or `.serious` thermal state, and drops to `1` at `>= 3.5 GiB` or `.critical`.
- **`DustGoneCLI` & `MCPServer`:** Single executable (`dustgone`) providing `analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `dump-proposals`, `doctor`, and `mcp` (stdio JSON-RPC 2.0).
- **`DustGoneApp`:** `@MainActor @Observable` `AppViewModel` driving a 3-pane SwiftUI `NavigationSplitView` + flipped AppKit `PhotoCanvasNSView` (`Fit`–`800%`, draggable Split view, Mask Overlay, Brush/Eraser/Spot-Heal/Hair-Trace tools, `Halo Refinement` slider, `ANE Cascade Filter` toggle with `ANE Ready` badge, `Linear-Light Restoration` toggle, EN/RU localization, and Capture One `Edit With` support).
