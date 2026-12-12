# DustGone Architecture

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
│  ├── ColorManagement/  ColorSpaceManager (Float32 ROI, Lab, CIEDE2000)  │
│  ├── Detection/        MorphologyEngine, HairDetector, ProtectionMaps,  │
│  │                     DefectDetector                                   │
│  ├── MaskProcessing/   MaskProcessor (EDT dilation, feather, tools)     │
│  ├── Restoration/      RestorationRouter + 5 classical Float32          │
│  │                     inpainters + LaMaInpainter (optional Core ML)    │
│  ├── Pipeline/         RetouchSession (actor), BatchQueueManager        │
│  ├── ResourceManagement/ ResourceGovernor, PreviewCache (<= 128 MB LRU) │
│  └── QualityControl/   QualityEvaluator (eval metrics & integrity)      │
└─────────────────────────────────────────────────────────────────────────┘
```

`DustGoneCore` links only system frameworks (`ImageIO`, `CoreGraphics`, `ColorSync`, `Accelerate`, `Metal`, `CoreML`, `UniformTypeIdentifiers`), allowing headless execution in CLI, MCP, XCTest, and background batch tasks without `NSApplication` or UI dependencies.

---

## 2. Precision-First 16-Bit Image I/O & Color Pipeline

### `ImageBuffer16` & `PrecisionImageIO`
- **Direct 16-bit / 8-bit Decode:** Uses `CGImageSourceCreateWithURL` (`kCGImageSourceShouldCache: false`) and reads raw pixel values directly from `CGDataProvider` (handling 16-bit big/little endian, `bytesPerRow` stride, RGB/RGBA/Grayscale) or a color-space-preserving `vImage` fallback without premultiplication or sRGB clamping.
- **Original 8-bit Bijection:** Tracks `sourceBitDepth` (`8` or `16`) and preserves exact original `UInt8` representation for 8-bit sources (`pixels8`) while operating uniformly on `[UInt16]` / `Float32` ROIs. Untouched alpha channels (`alpha: [UInt16]?`) are preserved separately.
- **Bijective EXIF Orientation:** Orientations `1...8` are normalized to canonical upright coordinates using exact integer pixel index remapping on load and written with `kCGImagePropertyOrientation = 1` on export.
- **Non-Destructive Guard:** `PrecisionImageIO.validateNonDestructive(sourceURL:destinationURL:)` resolves symlinks and standardizes paths, throwing `PrecisionImageIOError.cannotOverwriteSource` if source and destination resolve to the same file.
- **Lossless Export:** Writes 48-bpp RGB / 64-bpp RGBA 16-bit TIFF (`tiffUncompressed`, `tiffLZW`, `tiffPackBits`), 16-bit PNG, or 8-bit TIFF/PNG/JPEG via `CGDataProvider` (`order16Host`), preserving embedded ICC profiles (`iccProfileData`) and EXIF/TIFF/IPTC/XMP metadata dictionaries.

### Bit-Exact ROI Compositing & Wide-Gamut `ColorSpaceManager`
- **Accelerate/vDSP ROI Extraction (`extractFloat32ROI`):** Converts only the padded defect bounding box (`PixelRect`) from `[UInt16]` to planar `Float32` (`PlanarFloatROI`) in `[0.0, 1.0]` using `vDSP_vfltu16` + `vDSP_vsdiv`.
- **Bit-Exact Outside-Mask Invariance (`applyRestoredROI`):** Composites `restored` back into `[UInt16]` using `featherAlpha`. Every pixel with `featherAlpha == 0` is **never written**, guaranteeing `outsideMaskDiffCount == 0` (100% bit-exact preservation of smooth gradients, highlights, and shadows outside defect masks).
- **Local Wide-Gamut Conversions:** `ColorSpaceManager` converts only local `PlanarFloatROI` buffers between wide-gamut `CGColorSpace`s (`Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`) and `sRGB` in `Float32` (never touching full-frame backgrounds or quantizing to `uint8`), and provides `Float32` CIE XYZ / CIE L*a*b* and CIEDE2000 ($\Delta E_{00}$) evaluation.

---

## 3. Detection & Structural Protection Shields

Detection runs on normalized `Float32` luminance/chroma buffers with cooperative `Task.checkCancellation()` checks and tiled/separable operators:

1. **`MorphologyEngine`:**
   - $O(1)$-per-pixel separable van Herk / Gil-Werman morphological erosion/dilation (`minFilter`, `maxFilter`, top-hat, black-hat).
   - Multi-scale Gaussian pyramids, Difference-of-Gaussians (DoG), and robust local MAD / z-score normalization.
2. **`ProtectionMaps`:**
   - **`edgeShield`:** Multi-scale structure-tensor coherence (`sigma = 12.0` + corner-bridged `r = 28`, `sigma = 5.5`), 5-sample ridge-vs-step differentiation to separate genuine bevels/edges from bright hairs, plus `edgeBand16` and `(edgeTangentX, edgeTangentY)`.
   - **`textShield`:** Scale-invariant shape cornerness + multi-window density (`r = 22` and `r = 10`) + vertical barcode detector (`v16`) with stroke dilation, protecting engraved serials, product logos, and barcodes.
   - **`textureShield` & `destripePeriodicTexture`:** Blended broad orientation tensor (`sigma = 9.5`) estimating surface striation tangents on `brushedMetal` and `fdmPrint`, paired with symmetric valid-pair (`+-9, +-15, +-21`) along-ridge median destriping so periodic layer ridges and brush lines are suppressed without subtracting transverse hairs.
   - **`specularShield`:** High-luminance gradient/halo support roll-off protecting studio softbox specular reflections.
3. **`HairDetector`:**
   - Multi-scale Hessian eigenvalue (`sigma = 1.0, 2.0, 3.2`) Frangi/Steger curvilinear ridgeness with bilateral background symmetry verification, tangent-guided hysteresis linking, and width expansion propagating ridge orientations.
4. **`DefectDetector`:**
   - Fuses multi-scale bright/dark dust, hair, and smudge evidence against the 4 structural shields, performs 8-connected component labeling with Zhang-Suen skeletonization, and assigns `.confirmed` vs `.uncertain` `ConfidenceTier` according to the active `MaterialProfile` (`RetouchSettings`).

---

## 4. Float32 Restoration Router & Optional Core ML Lifecycle

### `RestorationRouter` & Classical Inpainters
`RestorationRouter` maintains a global `pendingDirtyMask` `BitMask` so neighboring defects inside an ROI's padding annulus are excluded from donor sampling, and routes each defect (or manual mask component) to the best Float32 inpainter:

- **`HarmonicInpainter`:** Red-Black SOR Laplace / biharmonic solver for smooth gradients, matte surfaces, and specular falloffs.
- **`DirectionalInpainter`:** Structure-tensor dominant-orientation Hermite interpolation with directional high-frequency texture transfer for brushed metal and FDM layer ridges.
- **`TeleaInpainter`:** Float32 Fast Marching Method (FMM) distance-ordered boundary propagation for thin curved hairs/lint.
- **`NavierStokesInpainter`:** Float32 vorticity/isophote-guided PDE transport.
- **`PatchTextureInpainter`:** Frequency-separated (`low + high` band) exemplar patch synthesis accelerated via `vDSP_distancesq` for complex weaves/knurling.

### `LaMaInpainter` (Optional Core ML Float32)
- **Model Discovery:** Checks `DUSTGONE_LAMA_MODEL_PATH`, `~/Library/Application Support/DustGone/Models/LaMaFP32.mlmodelc`, bundle resources, and `./build/models/LaMaFP32.mlmodelc`.
- **Zero `uint8` Rounding:** Operates on `[1, 3, 512, 512]` `Float32` NCHW image tensors and `[1, 1, 512, 512]` `Float32` mask tensors (`MLMultiArray` `dataType: .float32`). Wide-gamut ROIs are converted locally to `sRGB` `Float32`, reflect-padded (if `<= 512`) or `vImageScale_PlanarF` resampled with `PatchTextureInpainter.transferMicroTexture` detail restoration (if `> 512`), and converted back to `sourceColorSpace` in `Float32`.
- **DFT Matmul Export:** `scripts/lama_experiment.py` reconstructs `FFCResNetGenerator` with exact precomputed `Float32` 1D DFT matrix multiplications (`torch.matmul`) replacing `aten::_fft_r2c` so Core ML (`CPU_AND_GPU`, `FLOAT32`) executes without CPU fallback or FFT ops.
- **Deterministic Memory Lifecycle:** `LaMaInpainter` is a Swift `actor` that loads `MLModel` lazily on demand, tracks `activeInferences`, automatically unloads after **30 seconds of inactivity**, and exposes `unload()` (called deterministically at the end of `BatchQueueManager.processBatch` and CLI `clean`/`benchmark`).

---

## 5. Session State, Resource Governance, CLI/MCP & GUI

- **`RetouchSession` (actor):** Holds `originalBuffer`, `workingBuffer`, `candidates`, `manualBrushMask`, `manualEraserMask`, `changedMask`, ROI-delta `EditHistory` (stores only `PixelRect` before/after pixel slices rather than copying full multi-MP frames), and `PreviewCache` (LRU capped at **128 MB**).
- **`ResourceGovernor` & `BatchQueueManager`:** Reads live Mach `task_vm_info.phys_footprint` and `ProcessInfo.thermalState` (`nominal`, `fair`, `serious`, `critical`). Default batch concurrency (`min(4, max(2, cores/2))`) automatically throttles when `phys_footprint > 2.5 GiB` or thermal state reaches `.serious`, and drops to `1` at `>= 3.5 GiB` or `.critical`.
- **`DustGoneCLI` & `MCPServer`:** Single executable (`dustgone`) providing `analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `doctor`, and `mcp` (stdio JSON-RPC 2.0).
- **`DustGoneApp`:** `@MainActor @Observable` `AppViewModel` driving a 3-pane SwiftUI `NavigationSplitView` paired with a custom flipped AppKit `PhotoCanvasNSView` (`magnify(with:)` trackpad zoom, Spacebar-pan, nearest-neighbor + pixel grid at `>= 400%`, draggable Split divider, interactive Mask Overlay, and Brush/Eraser/Spot-Heal/Hair-Trace tools), plus Capture One `CFBundleDocumentTypes` and `application(_:open:)`.
