# Changelog

All notable changes to **DustGone** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-12

Major accuracy, matting, linear-light color, and performance release introducing the bundled Two-Stage ANE Cascade classifier, PSF + USM `HaloRefiner`, Scene-Linear Screened `PoissonBlender`, RK2 streamline `DirectionalInpainter`, and `SensorNoiseModel`, plus head-to-head open-source comparative benchmarks.

### Added

- **Two-Stage ANE Cascade Classifier (`DustPatchClassifier` & `DustClassifierANE.mlpackage`)**
  - Bundled `DualScaleDefectNet` FP16 Core ML model (`294.4 KB` `.mlpackage`, `304.6 KB` compiled `.mlmodelc`) running in batched mode (`batchSize = 32`, `MLComputeUnits.all` ANE+GPU) across 8 semantic classes (`brightDust`, `darkDust`, `hairOrLint`, `smudge`, `cleanSurfaceTexture`, `structuralEdgeOrBevel`, `textLogoOrBarcode`, `specularGlare`) with temperature calibration (`T = 0.95`) and a calibrated pure-Swift 16-feature fallback.
  - `ProposalFeatureVector` (16 classical morphological/shield/symmetry features) + `8 x 64 x 64` dual-scale patch extractor (`1x` residual/mask + `3x` context/Scharr gradient) in `DefectDetector` and `dustgone dump-proposals`.
- **Optical PSF + USM `HaloRefiner` (`HaloRefiner.swift`)**
  - Local clean-annulus plane fitting and radial Euclidean distance-shell expansion capturing soft Airy/Gaussian PSF halo tails and 1–2 px opposite-polarity sharpening rings while stopping cleanly at `edgeShield` and `textShield` boundaries.
- **Scene-Linear ROI Restoration, `PoissonBlender`, RK2 `DirectionalInpainter` & `SensorNoiseModel`**
  - Analytical scene-linear transfer conversions (`sRGB` / `Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`) and `ColorSync`/`vImage` custom-ICC linearization inside `ColorSpaceManager`.
  - `PoissonBlender`: Float32 Red-Black SOR screened gradient-domain solver `(Delta - lambda) u = div(grad(base) + grad(hfDetail)) - lambda * base` with physical ROI clamping.
  - `DirectionalInpainter` upgraded with double-angle harmonic orientation diffusion `(cos 2θ, sin 2θ)`, forward/backward RK2 streamline tracing, cross-stream monotonic cubic Hermite interpolation, and streamline-curved HF donor transfer.
  - `SensorNoiseModel`: Signal-dependent Poisson-Gaussian noise estimation (`sigma^2(I) = max(0, a * I + b)`) and 4-neighbor Laplacian variance matching.
  - Opt-in experimental `MicroInpaintInpainter` (`MicroInpaintFP32.mlmodelc`, `[1,3,128,128]` Float32, `--allow-micro-inpaint`; kept disabled by default per ablation).
- **GUI, CLI, MCP, Dataset & Comparative Benchmark Upgrades**
  - GUI Inspector controls for `Halo Refinement`, `ANE Cascade Filter` (`ANE Ready` badge), `Linear-Light Restoration`, and per-candidate semantic class & ANE confidence badges in EN/RU (`--gui-functional-test` updated to verify all v0.2.0 controls).
  - CLI flags `--no-ane-cascade`, `--no-halo-refinement`, `--halo-strength`, `--no-linear-light`, `--allow-micro-inpaint`, and `dump-proposals`; MCP `dustgone_analyze` / `dustgone_clean` updated with ANE cascade metadata and options.
  - `DustGoneTestGen` expanded with `v2` paired synthetic datasets (`train_v2`, `val_v2`, `test_v2` with curved hairs, Airy/PSF halos, USM rings, and barcodes) and `8` additional CC0/Public Domain photographs in `testdata/real_samples/` (total `13`: `7` `real_dev`, `6` held-out `real_test`).
  - `scripts/train_v2_models.py`, `scripts/compare_open_source.py` (head-to-head against `ishaanpilar/pristine`, OpenCV `TELEA`/`NS`, `skimage_biharmonic`, and `Big-LaMa` `uint8`/`Float32`), `V020UpgradeTests.swift`, and `v0.1.0` vs `v0.2.0` visual comparison crops in `testdata/examples/`.

### Improved

- **Detection & Restoration Quality:** On held-out `eval_v1`, hair recall improved `+16.6 pp` (`0.559 → 0.725`), dust recall `+6.6 pp` (`0.750 → 0.816`), simple-surface object precision reached `0.983` (`matte/glossy = 1.000`), SSIM improved `0.6216 → 0.6989`, and mean $\Delta E_{00}$ dropped `12.021 → 9.711`. On harder `test_v2`, object precision jumped `0.732 → 0.818`, hair recall `0.768 → 0.820`, PSNR `17.49 → 19.11 dB`, and SSIM `0.6990 → 0.7553`.
- **12–60 MP Scaling Speed:** End-to-end Release wall times improved up to `1.89×` (`12 MP: 6.20s → 4.44s`, `24 MP: 12.84s → 9.76s`, `45 MP: 22.69s → 11.71s`, `60 MP: 30.77s → 16.25s`), with `0` memory leaks (`/usr/bin/leaks --atExit`) and `0` outside-mask pixel differences.

---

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
