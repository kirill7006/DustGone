# Licenses & Third-Party Notices

## 1. DustGone Split Licensing (`Apache-2.0` + `CC BY-NC-SA 4.0`)

- **Source Code, Stage-2 Classifier & Samples (`Apache-2.0`):** All source code (`Sources/`, `Tests/`, `scripts/`), documentation, synthetic data generators, `DustClassifierANE` weights (trained purely on synthetic 16-bit and CC0 surfaces), and CC0 / Public Domain test images in `testdata/real_samples/` are licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
- **Pretrained `DustSegANE` Weights (`CC BY-NC-SA 4.0`):** Because offline multi-domain training of `DustSegANE v0.6.0` included industrial anomaly tiles from `VisA` and `MVTec AD`, the pretrained `DustSegANE` weights (`DustSegANE.mlmodelc` / `DustSegANE.mlpackage`) are licensed separately under **CC BY-NC-SA 4.0** (Non-Commercial; see [`MODEL_LICENSE.md`](MODEL_LICENSE.md)). Omitting or removing `DustSegANE.mlmodelc` leaves a 100% Apache-2.0 application running `classicalPhysics` + `DustClassifierANE`.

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

DustGone's classical 16-bit/Float32 detection, segmentation, matting, and restoration engines (`LocalTangentField`, `DefocusMap`, `MorphologyEngine`, `HairDetector`, `ProtectionMaps`, `SpecializedDetectors`, `DefectDetector`, `SubjectIsolator`, `MaterialZoneClassifier`, `AutoBrushSelector`, `MaskProcessor`, `HaloRefiner`, `DirectionalLayerInpainter`, `DirectionalInpainter`, `FrequencySelectiveInpainter`, `HarmonicInpainter`, `TeleaInpainter`, `NavierStokesInpainter`, `PatchTextureInpainter`, `PoissonBlender`, `SensorNoiseModel`, `RestorationRouter`, `ANEDiagnostics`) and both bundled Core ML models:

- **`DustClassifierANE.mlpackage` / `.mlmodelc`** (`DualScaleDefectNet`, trained purely on synthetic + CC0 `real_dev` data via `scripts/train_v2_models.py`), and
- **`DustSegANE.mlpackage` / `.mlmodelc` (`v0.6.0` retained in `v0.8.0`)** (fixed-shape `[1,6,512,512] -> [1,4,512,512]` FP16 `MLProgram` **`ConvNeXt_Small_UNet`**, GroupNorm/LayerNorm, zero BatchNorm, trained via `scripts/train_dustseg_v4.py` using ImageNet-pretrained `timm` `convnext_small.fb_in22k_ft_in1k` encoder initialization on the `v6` multi-domain corpus; an offline `v0.8.0` hair+shadow fine-tune candidate prepared with `scripts/prepare_v8_hair_dust_shards.py` did not pass the real-macro holdout adoption gate, so `v0.6.0` weights remain shipped)
  - `Data/com.apple.CoreML/weights/weight.bin` (and bundled `DustSegANE.mlmodelc/weights/weight.bin`) SHA-256: `cab5403c3f1203299c236713efa86fa3e47cd9498ff1296df9a30e85a5352651`
  - `Data/com.apple.CoreML/model.mlmodel` SHA-256: `02b8d14663233656652d198931ca8bfc39cea6fb28eca60f0f45449858de4215`
  - `Manifest.json` SHA-256: `b58faf1bc1452768faa881c70bc228801f5e673d1960183a162b2c572ed128b3`

are DustGone project implementations and exported weights.

The following external projects, pretrained weights, corpora, and libraries were used strictly for optional user-installed Core ML inference weights and/or offline training/benchmarking scripts:

| Project / Model / Library | License | Role in DustGone | Vendored into `DustGoneCore`? |
| :--- | :--- | :--- | :--- |
| **PyTorch (`pytorch.org`) & `timm` (`convnext_small.fb_in22k_ft_in1k`)** | **BSD-3-Clause** *(PyTorch)* / **Apache License 2.0** *(`timm`)* | Offline training framework and ImageNet-22K/1K pretrained ConvNeXt-Small encoder weights (`3 -> 6` channel expansion) used in `scripts/train_dustseg_v4.py` to train `DustSegANE v0.6.0` and export FP16 Core ML weights via `coremltools`. | **No.** (`DustGoneCore` uses zero Python/`timm`/PyTorch code; only exported Core ML weights ship.) |
| **VisA (`amazon-science/spot-diff`) & MVTec AD** | **CC BY-NC-SA 4.0 / Research Non-Commercial** | Offline multi-domain industrial defect training/validation tiles (`scripts/prepare_v6_corpus.py`, `scripts/benchmark_v6.py`) for surface anomaly robustness (personal/research model training; raw datasets excluded from Git). | **No.** |
| **PolyHaven & Wikimedia Commons (`v5` / `v6` CC0 Surface Corpora)** (`https://polyhaven.com`, `https://commons.wikimedia.org`) | **CC0 1.0 / Public Domain / CC BY 2.0 / 2.5 / 3.0 / 4.0** | Offline open-licensed multi-material macro corpora (`485` source works in `v5` + CC0 textured surfaces in `v6`; raw downloaded photos excluded from Git). | **No.** (Only compiled `DustSegANE.mlmodelc` / `DustSegANE.mlpackage` weights ship.) |
| **`apple/coreml-sam2.1-tiny`** (`https://huggingface.co/apple/coreml-sam2.1-tiny`, origin `facebook/sam2.1-hiera-tiny`) | **Apache License 2.0** | Optional Core ML SAM 2.1 Tiny encoder/prompt/decoder bundles (`SAM2_1TinyImageEncoderFLOAT16`, `SAM2_1TinyPromptEncoderFLOAT16`, `SAM2_1TinyMaskDecoderFLOAT16`) powering `SAM2ZoneSegmenter` (`S` click selection). | **No.** Downloaded and compiled separately on user request via [`scripts/install_v3_models.sh`](scripts/install_v3_models.sh). |
| **`saic-mdal/lama`** (`https://github.com/saic-mdal/lama`) & Big-LaMa weights (`big-lama.pt` from `Sanster/models` release `add_big_lama`) | **Apache License 2.0** | Architecture & weights for the optional `LaMaFP32.mlmodelc` Core ML restoration backend (`512x512` Float32 tensor I/O) and `compare_open_source.py` benchmarks. | **No.** Weights are downloaded and compiled separately on user request via [`scripts/install_optional_lama_coreml.sh`](scripts/install_optional_lama_coreml.sh). |
| **`tqch/IOPaint_MPS`** (`https://github.com/tqch/IOPaint_MPS`) | **Apache License 2.0** | Research reference in `scripts/lama_experiment.py` and `scripts/compare_open_source.py` for PyTorch MPS `uint8` crop quantization behavior. | **No.** |
| **`mallman/CoreMLaMa`** (`https://github.com/mallman/CoreMLaMa`) | **Apache License 2.0** | Research reference in `scripts/lama_experiment.py` for 8-bpp `ct.ImageType` Core ML quantization analysis. | **No.** |
| **`ishaanpilar/pristine`** (`https://github.com/ishaanpilar/pristine`) | **MIT License** | Head-to-head open-source dust detector/cleaner baseline (`pristine_bright`, `pristine_both`) in `scripts/compare_open_source.py` and `scripts/lama_experiment.py`. | **No.** |
| **OpenCV (`opencv-python` / `cv2`)** (`https://opencv.org`) | **Apache License 2.0** *(OpenCV >= 4.5)* / **3-Clause BSD** *(OpenCV < 4.5)* | Offline Python training/eval scripts (`scripts/prepare_v5_corpus.py`, `scripts/train_dustseg_v3.py`, `scripts/benchmark_v5.py`, `scripts/compare_open_source.py`) for data prep, metrics, and `TELEA`/`NS` comparison baselines. | **No.** (`DustGoneCore` uses zero OpenCV code.) |
| **`scikit-image` (`skimage.restoration.inpaint_biharmonic`)** (`https://scikit-image.org`) | **BSD-3-Clause License** | Head-to-head Float32 biharmonic restoration baseline in `scripts/compare_open_source.py`. | **No.** |
| **Algorithmic Research Literature** *(Seiler & Kaup IEEE TIP 2015 FSR; Georgiev / Pérez et al. Poisson; Criminisi et al. CVPR 2004)* | **Academic Literature** *(clean-room native Swift + Accelerate math)* | Pure mathematical reference for `FrequencySelectiveInpainter` (`vDSP_fft2d_zop`), `PoissonBlender.seamlessHeal`, and `PatchTextureInpainter` priority ordering. | **No.** (0 external code/libraries copied.) |

### Optional SAM 2.1 Tiny & Big-LaMa Core ML Notices

- Running [`scripts/install_v3_models.sh`](scripts/install_v3_models.sh) downloads `apple/coreml-sam2.1-tiny`, compiles the three `.mlmodelc` bundles into `~/Library/Application Support/DustGone/Models/SAM2_1Tiny/`, writes `APACHE-2.0-SAM2-NOTICE.txt`, `UPSTREAM_README.md`, and `SAM2_1Tiny.mlmodelc.sha256`, and verifies load + `MLComputePlan` execution.
- Running [`scripts/install_optional_lama_coreml.sh`](scripts/install_optional_lama_coreml.sh) fetches `big-lama.pt` (pinned MD5 `e3aa4aaa15225a33ec84f9f4bc47e500`, SHA-256 `344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9`), compiles `LaMaFP32.mlmodelc` into `~/Library/Application Support/DustGone/Models/`, and writes `APACHE-2.0-LAMA-NOTICE.txt` alongside `LaMaFP32.mlmodelc.sha256`.

---

## 4. Real-World Sample & Showcase Photographs (`testdata/real_samples/`, `docs/examples/`)

All **13** real-world test photographs in `testdata/real_samples/` (`7` in `real_dev`, `6` strictly held-out in `real_test`; `9.43 MiB` total) are **Public Domain** or **CC0 1.0 Universal** works retrieved from Wikimedia Commons. The additional visual comparison cards in [`docs/examples/`](docs/examples/) use Public Domain, CC0 1.0, and CC BY 4.0 Wikimedia Commons product photographs. Exact source URLs, authors, dimensions, color profiles, file sizes, licenses, split assignments, and SHA-256 checksums are documented in [`testdata/SOURCES_AND_LICENSES.md`](testdata/SOURCES_AND_LICENSES.md).
