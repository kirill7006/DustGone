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
- `UniformTypeIdentifiers`
- `AppKit`
- `SwiftUI`

---

## 3. Optional ML Models & Research / Benchmark References

**No source code from any third-party open-source repository below was vendored into `DustGoneCore`.**

DustGone's classical 16-bit/Float32 detection, matting, and restoration engines (`MorphologyEngine`, `HairDetector`, `ProtectionMaps`, `DefectDetector`, `MaskProcessor`, `HaloRefiner`, `HarmonicInpainter`, `DirectionalInpainter`, `TeleaInpainter`, `NavierStokesInpainter`, `PatchTextureInpainter`, `PoissonBlender`, `SensorNoiseModel`, `RestorationRouter`) and the bundled `DustClassifierANE.mlpackage` (`DualScaleDefectNet`, trained purely on synthetic/CC0 `real_dev` data via `scripts/train_v2_models.py`) are original project implementations.

The following external projects and libraries were used strictly for head-to-head research benchmarking (`scripts/lama_experiment.py`, `scripts/compare_open_source.py`) and/or optional user-installed Core ML inference weights:

| Project / Library | License | Role in DustGone | Vendored into `DustGoneCore`? |
| :--- | :--- | :--- | :--- |
| **`saic-mdal/lama`** (`https://github.com/saic-mdal/lama`) & Big-LaMa weights (`big-lama.pt` from `Sanster/models` release `add_big_lama`) | **Apache License 2.0** | Architecture & weights for the optional `LaMaFP32.mlmodelc` Core ML restoration backend (`512x512` Float32 tensor I/O) and `compare_open_source.py` benchmarks. | **No.** Weights are downloaded and compiled separately on user request via [`scripts/install_optional_lama_coreml.sh`](scripts/install_optional_lama_coreml.sh). |
| **`tqch/IOPaint_MPS`** (`https://github.com/tqch/IOPaint_MPS`) | **Apache License 2.0** | Research reference in `scripts/lama_experiment.py` and `scripts/compare_open_source.py` for PyTorch MPS `uint8` crop quantization behavior. | **No.** |
| **`mallman/CoreMLaMa`** (`https://github.com/mallman/CoreMLaMa`) | **Apache License 2.0** | Research reference in `scripts/lama_experiment.py` for 8-bpp `ct.ImageType` Core ML quantization analysis. | **No.** |
| **`ishaanpilar/pristine`** (`https://github.com/ishaanpilar/pristine`) | **MIT License** | Head-to-head open-source dust detector/cleaner baseline (`pristine_bright`, `pristine_both`) in `scripts/compare_open_source.py` and `scripts/lama_experiment.py`. | **No.** |
| **OpenCV (`opencv-python` / `cv2`)** (`https://opencv.org`) | **Apache License 2.0** | Head-to-head restoration baselines (`INPAINT_TELEA`, `INPAINT_NS`) in `scripts/compare_open_source.py`. | **No.** |
| **`scikit-image` (`skimage.restoration.inpaint_biharmonic`)** (`https://scikit-image.org`) | **BSD-3-Clause License** | Head-to-head Float32 biharmonic restoration baseline in `scripts/compare_open_source.py`. | **No.** |

### Optional Big-LaMa Core ML Model Notice

When a user explicitly runs [`scripts/install_optional_lama_coreml.sh`](scripts/install_optional_lama_coreml.sh):

- It fetches `big-lama.pt` (pinned MD5 `e3aa4aaa15225a33ec84f9f4bc47e500`, SHA-256 `344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9`) and compiles `LaMaFP32.mlmodelc` into `~/Library/Application Support/DustGone/Models/`.
- It writes `APACHE-2.0-LAMA-NOTICE.txt` and `LaMaFP32.mlmodelc.sha256` alongside the installed model bundle, documenting that the Big-LaMa architecture and weights remain licensed under the **Apache License, Version 2.0** (`https://www.apache.org/licenses/LICENSE-2.0`).

---

## 4. Real-World Sample Photographs (`testdata/real_samples/`)

All **13** real-world test photographs in `testdata/real_samples/` (`7` in `real_dev`, `6` strictly held-out in `real_test`; `9.43 MiB` total) are **Public Domain** or **CC0 1.0 Universal** works retrieved from Wikimedia Commons. Exact source URLs, authors, dimensions, color profiles, file sizes, licenses, split assignments, and SHA-256 checksums are documented in [`testdata/SOURCES_AND_LICENSES.md`](testdata/SOURCES_AND_LICENSES.md).
