# Licenses & Third-Party Notices

## 1. DustGone License (Proprietary)

**DustGone** (including `DustGoneCore`, `DustGoneCLI` / `dustgone`, `DustGoneApp`, and `DustGoneTestGen`) is a **private, proprietary project — All Rights Reserved**.

No public open-source license is assigned to DustGone. Unauthorized copying, redistribution, or commercial distribution outside authorized project use is prohibited.

---

## 2. Apple Platform SDK Frameworks

`Package.swift` declares **zero external Swift package dependencies**. DustGone builds exclusively against native macOS 15+ Apple system SDK frameworks:

- `ImageIO`
- `CoreGraphics`
- `ColorSync`
- `Accelerate` (`vImage`, `vDSP`)
- `Metal`
- `CoreML`
- `Vision` (`VNGenerateForegroundInstanceMaskRequest`)
- `UniformTypeIdentifiers`
- `AppKit`
- `SwiftUI`

---

## 3. Bundled & Optional ML Models and Research / Benchmark References

**No source code from any third-party open-source repository below was vendored into `DustGoneCore`.**

DustGone's classical 16-bit/Float32 detection, segmentation, matting, and restoration engines (`LocalTangentField`, `DefocusMap`, `MorphologyEngine`, `HairDetector`, `ProtectionMaps`, `SpecializedDetectors`, `DefectDetector`, `SubjectIsolator`, `MaterialZoneClassifier`, `AutoBrushSelector`, `MaskProcessor`, `HaloRefiner`, `DirectionalLayerInpainter`, `DirectionalInpainter`, `HarmonicInpainter`, `TeleaInpainter`, `NavierStokesInpainter`, `PatchTextureInpainter`, `PoissonBlender`, `SensorNoiseModel`, `RestorationRouter`, `ANEDiagnostics`) and both bundled Core ML models:

- **`DustClassifierANE.mlpackage` / `.mlmodelc`** (`DualScaleDefectNet`, trained purely on synthetic + CC0 `real_dev` data via `scripts/train_v2_models.py`), and
- **`DustSegANE.mlmodelc` (v2)** (fixed-shape `[1,6,512,512] -> [1,4,512,512]` FP16 U-Net trained via `scripts/train_dustseg_ane.py` solely on an open-licensed `v4` multi-material macro corpus of **114** source works from **PolyHaven** (`40` CC0 1.0 textures) and **Wikimedia Commons** (`74` open-licensed macro works: `CC0 1.0`, `Public domain`, `CC BY 2.0`, `CC BY 4.0`, `CC BY-SA 3.0`, `CC BY-SA 4.0`) partitioned into `810` `v4_train`, `162` `v4_val`, and `162` `v4_test_multimat` tiles across 9 material/defocus/hard-negative buckets, with per-image URLs, authors, SHA-256 digests, and licenses audited in `SOURCES_AND_LICENSES.json` at corpus build time)

are original DustGone project implementations and weights.

The following external projects, models, and libraries were used strictly for optional user-installed Core ML inference weights and/or offline training/benchmarking scripts:

| Project / Model / Library | License | Role in DustGone | Vendored into `DustGoneCore`? |
| :--- | :--- | :--- | :--- |
| **`apple/coreml-sam2.1-tiny`** (`https://huggingface.co/apple/coreml-sam2.1-tiny`, origin `facebook/sam2.1-hiera-tiny`) | **Apache License 2.0** | Optional Core ML SAM 2.1 Tiny encoder/prompt/decoder bundles (`SAM2_1TinyImageEncoderFLOAT16`, `SAM2_1TinyPromptEncoderFLOAT16`, `SAM2_1TinyMaskDecoderFLOAT16`) powering `SAM2ZoneSegmenter` (`S` click selection). | **No.** Downloaded and compiled separately on user request via [`scripts/install_v3_models.sh`](scripts/install_v3_models.sh). |
| **`saic-mdal/lama`** (`https://github.com/saic-mdal/lama`) & Big-LaMa weights (`big-lama.pt` from `Sanster/models` release `add_big_lama`) | **Apache License 2.0** | Architecture & weights for the optional `LaMaFP32.mlmodelc` Core ML restoration backend (`512x512` Float32 tensor I/O) and `compare_open_source.py` benchmarks. | **No.** Weights are downloaded and compiled separately on user request via [`scripts/install_optional_lama_coreml.sh`](scripts/install_optional_lama_coreml.sh). |
| **`tqch/IOPaint_MPS`** (`https://github.com/tqch/IOPaint_MPS`) | **Apache License 2.0** | Research reference in `scripts/lama_experiment.py` and `scripts/compare_open_source.py` for PyTorch MPS `uint8` crop quantization behavior. | **No.** |
| **`mallman/CoreMLaMa`** (`https://github.com/mallman/CoreMLaMa`) | **Apache License 2.0** | Research reference in `scripts/lama_experiment.py` for 8-bpp `ct.ImageType` Core ML quantization analysis. | **No.** |
| **`ishaanpilar/pristine`** (`https://github.com/ishaanpilar/pristine`) | **MIT License** | Head-to-head open-source dust detector/cleaner baseline (`pristine_bright`, `pristine_both`) in `scripts/compare_open_source.py` and `scripts/lama_experiment.py`. | **No.** |
| **OpenCV (`opencv-python` / `cv2`)** (`https://opencv.org`) | **Apache License 2.0** *(OpenCV >= 4.5)* / **3-Clause BSD** *(OpenCV < 4.5)* | Offline Python training/eval scripts (`scripts/train_dustseg_ane.py`, `scripts/benchmark_v4.py`, `scripts/compare_open_source.py`) for data prep, metrics, and `TELEA`/`NS` comparison baselines. | **No.** (`DustGoneCore` uses zero OpenCV code.) |
| **`scikit-image` (`skimage.restoration.inpaint_biharmonic`)** (`https://scikit-image.org`) | **BSD-3-Clause License** | Head-to-head Float32 biharmonic restoration baseline in `scripts/compare_open_source.py`. | **No.** |
| **PolyHaven & Wikimedia Commons (`v4` Multi-Material Training/Eval Corpus)** (`https://polyhaven.com`, `https://commons.wikimedia.org`) | **CC0 1.0 / Public Domain / CC BY 2.0 / 4.0 / CC BY-SA 3.0 / 4.0** | Offline training (`810` tiles), validation (`162` tiles), and evaluation (`162` tiles) corpus across 9 material & defocus buckets (`40` PolyHaven CC0 + `74` Wikimedia Commons works) used to train `DustSegANE v2` and evaluate `v0.4.0`. | **No.** (`v4` raw images/tiles are kept out of Git; only compiled `DustSegANE.mlmodelc` / `DustSegANE.mlpackage` weights ship.) |

### Optional SAM 2.1 Tiny & Big-LaMa Core ML Notices

- Running [`scripts/install_v3_models.sh`](scripts/install_v3_models.sh) downloads `apple/coreml-sam2.1-tiny`, compiles the three `.mlmodelc` bundles into `~/Library/Application Support/DustGone/Models/SAM2_1Tiny/`, writes `APACHE-2.0-SAM2-NOTICE.txt`, `UPSTREAM_README.md`, and `SAM2_1Tiny.mlmodelc.sha256`, and verifies load + `MLComputePlan` execution.
- Running [`scripts/install_optional_lama_coreml.sh`](scripts/install_optional_lama_coreml.sh) fetches `big-lama.pt` (pinned MD5 `e3aa4aaa15225a33ec84f9f4bc47e500`, SHA-256 `344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9`), compiles `LaMaFP32.mlmodelc` into `~/Library/Application Support/DustGone/Models/`, and writes `APACHE-2.0-LAMA-NOTICE.txt` alongside `LaMaFP32.mlmodelc.sha256`.

---

## 4. Real-World Sample Photographs (`testdata/real_samples/`)

All **13** real-world test photographs in `testdata/real_samples/` (`7` in `real_dev`, `6` strictly held-out in `real_test`; `9.43 MiB` total) are **Public Domain** or **CC0 1.0 Universal** works retrieved from Wikimedia Commons. Exact source URLs, authors, dimensions, color profiles, file sizes, licenses, split assignments, and SHA-256 checksums are documented in [`testdata/SOURCES_AND_LICENSES.md`](testdata/SOURCES_AND_LICENSES.md).
