# Changelog

All notable changes to **DustGone** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-12

Initial release of **DustGone**, a native macOS 15+ (Swift 6) 16-bit precision dust, lint, hair, and smudge removal toolkit for product and macro photography.

### Added

- **Lossless 16-Bit Image I/O & Color Management (`DustGoneCore`)**
  - `ImageBuffer16` and `PrecisionImageIO` for lossless 16-bit (48-bpp RGB / 64-bpp RGBA) and 8-bit load/export across uncompressed, LZW, and PackBits TIFF, PNG, and 8-bit JPEG.
  - Exact bijective EXIF orientation normalization (`1...8` to canonical upright coordinates, exporting with orientation `1`).
  - Bit-exact ICC profile preservation (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`) and EXIF/TIFF/IPTC/XMP metadata preservation.
  - Strict non-destructive export guard (`PrecisionImageIOError.cannotOverwriteSource`) preventing source file overwrites.
  - `ColorSpaceManager` providing Float32 ROI color space conversions, CIE L\*a\*b\*, and CIEDE2000 ($\Delta E_{00}$) evaluation without 8-bit clamping.
  - Accelerate/vDSP `extractFloat32ROI` and `applyRestoredROI` guaranteeing 100% bit-for-bit pixel invariance outside feathered defect masks (`outsideMaskDiffCount == 0`).

- **Precision-First Detection & Mask Processing**
  - `MorphologyEngine`: O(1)-per-pixel separable van Herk / Gil-Werman morphological filtering, multi-scale pyramids, Difference-of-Gaussians, and robust local z-scores on Float32 luminance/chroma buffers.
  - `HairDetector`: Multi-scale Hessian eigenvalue (`sigma` 1.0, 2.0, 3.2) Frangi/Steger curvilinear ridgeness with bilateral background symmetry check and tangent-guided hysteresis linking.
  - `ProtectionMaps`: Structural `edgeShield`, `textShield`, anisotropic/periodic `textureShield` (for FDM 3D prints and brushed metal), and `specularShield`.
  - `DefectDetector`: Tiled, cooperatively cancellable detection with 8-connected component analysis, Zhang-Suen skeleton metrics, and `.confirmed` / `.uncertain` confidence tiering across `MaterialProfile` presets (`mattePlastic`, `glossyPlastic`, `metal`, `brushedMetal`, `fdmPrint`, `complexTexture`, `custom`).
  - `MaskProcessor`: Felzenszwalb-Huttenlocher EDT mask expansion, raised-cosine/Gaussian feathering, and manual `brush`, `eraser`, `spotHealMask`, and ridge-snapped `hairTraceMask` tools.

- **Float32 ROI Restoration & Optional Core ML LaMa Backend**
  - Native Float32 ROI inpainters without `uint8` quantization: `HarmonicInpainter` (Red-Black SOR Laplace/biharmonic), `DirectionalInpainter` (structure-tensor Hermite + directional HF transfer), `TeleaInpainter` (Float32 Fast Marching Method), `NavierStokesInpainter`, and `PatchTextureInpainter` (frequency-separated `vDSP_distancesq` synthesis).
  - `RestorationRouter` with adaptive per-defect algorithm selection and explicit algorithm overrides.
  - `LaMaInpainter` actor supporting optional local Core ML `LaMaFP32.mlmodelc` (`[1,3,512,512]` Float32 tensor I/O) with automatic unload on batch completion or after 30s of inactivity.

- **Pipeline, Quality Control & Resource Governance**
  - `RetouchSession` actor with ROI-delta `EditHistory` Undo/Redo, candidate approval/rejection, and `PreviewCache` (<= 128 MB LRU).
  - `BatchQueueManager` with `ResourceGovernor` (`task_vm_info` `phys_footprint` monitoring and macOS thermal throttling).
  - `QualityEvaluator` reporting detection precision/recall/F1/IoU, shield false-positive tracking, inside-mask 16-bit PSNR/SSIM/CIEDE2000/sharpness/boundary seam metrics, and `verifyExportIntegrity`.

- **CLI & Stdio MCP Server (`dustgone`)**
  - Subcommands: `analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `doctor`, `mcp`.
  - Stdio JSON-RPC 2.0 MCP server (`dustgone mcp`) exposing `dustgone_analyze`, `dustgone_clean`, `dustgone_batch`, `dustgone_profiles`, and `dustgone_verify_16bit`.

- **Testing, Benchmarks, Documentation & CI**
  - `dustgone-testgen` deterministic 16-bit synthetic paired dataset generator (`calibration`, `evaluation`, and `12MP–60MP` performance frames) and 5 CC0/Public Domain real product/macro photographs in `testdata/real_samples/`.
  - `scripts/lama_experiment.py` (DFT-matmul Core ML Float32 Big-LaMa conversion and 16-bit `uint8` vs `Float32` precision benchmark) and `scripts/install_optional_lama_coreml.sh`.
  - Documentation & integration files: `docs/CAPTURE_ONE_WORKFLOW.md`, `docs/MCP_CONFIG.md`, `.gitea/workflows/macos-ci.yml`, `THIRD_PARTY_LICENSES.md`, and `CHANGELOG.md`.
