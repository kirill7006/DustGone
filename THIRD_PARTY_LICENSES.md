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
- **`DustSegANE.mlpackage` / `.mlmodelc` (v3)** (fixed-shape `[1,6,512,512] -> [1,4,512,512]` FP16 `MLProgram` `DustSegResNet34UNet + Full-Res 512x512 Detail Stem`, trained via `scripts/train_dustseg_v3.py` using ImageNet-pretrained `torchvision` `ResNet34_Weights.IMAGENET1K_V1` encoder initialization on the open-licensed `v5` multi-material macro corpus described below)
  - `Data/com.apple.CoreML/weights/weight.bin` (and bundled `DustSegANE.mlmodelc/weights/weight.bin`) SHA-256: `9bf0929a9d866b7c6ddb59c7a541d584d583e7d1966e3b9224d5cc8d06947a5b`
  - `Data/com.apple.CoreML/model.mlmodel` SHA-256: `3cb136b87eb7cd4370102e01b26e8c9d260bcfc80298b94de7c73e520e14264c`
  - `Manifest.json` SHA-256: `5e6aff2f68a20776be1ae58f065f79cc0adc12358528f72db727e4cb4a9ae326`

are DustGone project implementations and exported weights.

The following external projects, pretrained weights, corpora, and libraries were used strictly for optional user-installed Core ML inference weights and/or offline training/benchmarking scripts:

| Project / Model / Library | License | Role in DustGone | Vendored into `DustGoneCore`? |
| :--- | :--- | :--- | :--- |
| **PyTorch & `torchvision` (`ResNet34_Weights.IMAGENET1K_V1`)** (`https://pytorch.org`) | **BSD-3-Clause License** | Offline training framework and ImageNet-1K pretrained `ResNet34` encoder weights (`3 -> 6` channel `conv1` expansion) used in `scripts/train_dustseg_v3.py` to train `DustSegANE v3` and export FP16 Core ML weights via `coremltools`. | **No.** (`DustGoneCore` uses zero PyTorch/torchvision code; only exported Core ML `.mlpackage`/`.mlmodelc` weights ship.) |
| **PolyHaven & Wikimedia Commons (`v5` Multi-Material Training/Eval Corpus)** (`https://polyhaven.com`, `https://commons.wikimedia.org`) | **CC0 1.0 / Public Domain / CC BY 2.0 / 2.5 / 3.0 / 4.0** | Offline open-licensed `v5` corpus built by `scripts/prepare_v5_corpus.py`: **`485`** source works (`165` PolyHaven CC0 1.0 + `320` Wikimedia Commons CC0/PD/CC-BY), split strictly by source work into `312` `train`, `54` `val` (`v5_val_bench` `160` tiles), `54` `test` (`v5_test_bench` `200` tiles), and `65` `real_web_dirty` (`1.887 GB` / `2,026,315,703` bytes total; `SOURCES_AND_LICENSES.json` SHA-256 `8923b45a2afe2a0e9f08b021ff79451a666bc21ed2d17068137688e0f9c48536`). | **No.** (Raw downloaded photos/tiles are kept out of Git; only compiled `DustSegANE.mlmodelc` / `DustSegANE.mlpackage` weights ship.) |
| **`apple/coreml-sam2.1-tiny`** (`https://huggingface.co/apple/coreml-sam2.1-tiny`, origin `facebook/sam2.1-hiera-tiny`) | **Apache License 2.0** | Optional Core ML SAM 2.1 Tiny encoder/prompt/decoder bundles (`SAM2_1TinyImageEncoderFLOAT16`, `SAM2_1TinyPromptEncoderFLOAT16`, `SAM2_1TinyMaskDecoderFLOAT16`) powering `SAM2ZoneSegmenter` (`S` click selection). | **No.** Downloaded and compiled separately on user request via [`scripts/install_v3_models.sh`](scripts/install_v3_models.sh). |
| **`saic-mdal/lama`** (`https://github.com/saic-mdal/lama`) & Big-LaMa weights (`big-lama.pt` from `Sanster/models` release `add_big_lama`) | **Apache License 2.0** | Architecture & weights for the optional `LaMaFP32.mlmodelc` Core ML restoration backend (`512x512` Float32 tensor I/O) and `compare_open_source.py` benchmarks. | **No.** Weights are downloaded and compiled separately on user request via [`scripts/install_optional_lama_coreml.sh`](scripts/install_optional_lama_coreml.sh). |
| **`tqch/IOPaint_MPS`** (`https://github.com/tqch/IOPaint_MPS`) | **Apache License 2.0** | Research reference in `scripts/lama_experiment.py` and `scripts/compare_open_source.py` for PyTorch MPS `uint8` crop quantization behavior. | **No.** |
| **`mallman/CoreMLaMa`** (`https://github.com/mallman/CoreMLaMa`) | **Apache License 2.0** | Research reference in `scripts/lama_experiment.py` for 8-bpp `ct.ImageType` Core ML quantization analysis. | **No.** |
| **`ishaanpilar/pristine`** (`https://github.com/ishaanpilar/pristine`) | **MIT License** | Head-to-head open-source dust detector/cleaner baseline (`pristine_bright`, `pristine_both`) in `scripts/compare_open_source.py` and `scripts/lama_experiment.py`. | **No.** |
| **OpenCV (`opencv-python` / `cv2`)** (`https://opencv.org`) | **Apache License 2.0** *(OpenCV >= 4.5)* / **3-Clause BSD** *(OpenCV < 4.5)* | Offline Python training/eval scripts (`scripts/prepare_v5_corpus.py`, `scripts/train_dustseg_v3.py`, `scripts/benchmark_v5.py`, `scripts/compare_open_source.py`) for data prep, metrics, and `TELEA`/`NS` comparison baselines. | **No.** (`DustGoneCore` uses zero OpenCV code.) |
| **`scikit-image` (`skimage.restoration.inpaint_biharmonic`)** (`https://scikit-image.org`) | **BSD-3-Clause License** | Head-to-head Float32 biharmonic restoration baseline in `scripts/compare_open_source.py`. | **No.** |

### Optional SAM 2.1 Tiny & Big-LaMa Core ML Notices

- Running [`scripts/install_v3_models.sh`](scripts/install_v3_models.sh) downloads `apple/coreml-sam2.1-tiny`, compiles the three `.mlmodelc` bundles into `~/Library/Application Support/DustGone/Models/SAM2_1Tiny/`, writes `APACHE-2.0-SAM2-NOTICE.txt`, `UPSTREAM_README.md`, and `SAM2_1Tiny.mlmodelc.sha256`, and verifies load + `MLComputePlan` execution.
- Running [`scripts/install_optional_lama_coreml.sh`](scripts/install_optional_lama_coreml.sh) fetches `big-lama.pt` (pinned MD5 `e3aa4aaa15225a33ec84f9f4bc47e500`, SHA-256 `344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9`), compiles `LaMaFP32.mlmodelc` into `~/Library/Application Support/DustGone/Models/`, and writes `APACHE-2.0-LAMA-NOTICE.txt` alongside `LaMaFP32.mlmodelc.sha256`.

---

## 4. Real-World Sample Photographs (`testdata/real_samples/`)

All **13** real-world test photographs in `testdata/real_samples/` (`7` in `real_dev`, `6` strictly held-out in `real_test`; `9.43 MiB` total) are **Public Domain** or **CC0 1.0 Universal** works retrieved from Wikimedia Commons. Exact source URLs, authors, dimensions, color profiles, file sizes, licenses, split assignments, and SHA-256 checksums are documented in [`testdata/SOURCES_AND_LICENSES.md`](testdata/SOURCES_AND_LICENSES.md).
