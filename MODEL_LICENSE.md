# Model Weights License — `DustSegANE` (`CC BY-NC-SA 4.0`)

## Scope

This license applies exclusively to the pretrained **`DustSegANE`** (`v0.6.0`) Core ML neural network weights (`DustSegANE.mlpackage` / `DustSegANE.mlmodelc`, architecture `[1, 6, 512, 512] -> [1, 4, 512, 512]` FP16 `ConvNeXt_Small_UNet`).

It does **not** restrict the DustGone source code (`Sources/`, `Tests/`, `scripts/`), the bundled Stage-2 `DustClassifierANE` weights (trained exclusively on synthetic 16-bit images and CC0 / Public Domain surfaces), or `testdata/real_samples/`, all of which are licensed under the **Apache License, Version 2.0** (`LICENSE`).

---

## License Terms (`CC BY-NC-SA 4.0`)

The pretrained **`DustSegANE` (`v0.6.0`)** weights are licensed under:

> **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**  
> Legal text: <https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode>  
> Summary: <https://creativecommons.org/licenses/by-nc-sa/4.0/>

Under **CC BY-NC-SA 4.0**:
- **Attribution (`BY`):** Retain this file and give appropriate credit to DustGone and the upstream training sources listed below.
- **NonCommercial (`NC`):** You may **not** use the pretrained `DustSegANE` weights for commercial purposes (including commercial product retouching, paid SaaS/API hosting, or bundled commercial redistribution).
- **ShareAlike (`SA`):** If you fine-tune, remix, or transform these weights, you must distribute derivative weights under **CC BY-NC-SA 4.0**.

---

## Verified Checksums (`DustSegANE v0.6.0`)

- `Data/com.apple.CoreML/weights/weight.bin` (and compiled `DustSegANE.mlmodelc/weights/weight.bin`) SHA-256:  
  `cab5403c3f1203299c236713efa86fa3e47cd9498ff1296df9a30e85a5352651`
- `Data/com.apple.CoreML/model.mlmodel` SHA-256:  
  `02b8d14663233656652d198931ca8bfc39cea6fb28eca60f0f45449858de4215`
- `Manifest.json` SHA-256:  
  `b58faf1bc1452768faa881c70bc228801f5e673d1960183a162b2c572ed128b3`

---

## Upstream Training Attributions

The `DustSegANE v0.6.0` weights incorporate encoder initialization and multi-domain training tiles from:
1. **MVTec AD** (MVTec Software GmbH, `CC BY-NC-SA 4.0`)
2. **VisA — Visual Anomaly Dataset** (`amazon-science/spot-diff`, Research / Non-Commercial license)
3. **`timm` `convnext_small.fb_in22k_ft_in1k`** (`Apache-2.0`, ConvNeXt-Small encoder initialization)
4. **PolyHaven** & **Wikimedia Commons** multi-material macro corpora (`CC0 1.0` / Public Domain / `CC BY`)
5. **DustGone `Synth-16bit`** procedural 16-bit dust/hair/smudge generator (`Apache-2.0`)

---

## Guidance for Commercial Use

If you want to use, build, or redistribute **DustGone** commercially under pure **Apache-2.0** terms:

1. **Remove or omit `DustSegANE.mlmodelc`** (do not install it via `scripts/download_models.sh`, or remove `DustGone.app/Contents/Resources/DustSegANE.mlmodelc` and the copy inside `DustGone_DustGoneCore.bundle/Contents/Resources/`).
2. DustGone automatically falls back to **`classicalPhysics`** 16-bit physics detectors + **`DustClassifierANE`** (which is Apache-2.0 clean and trained purely on synthetic 16-bit + CC0 surfaces), plus optional Apache-2.0 add-ons (`SAM 2.1 Tiny`, `Big-LaMa`).
3. Alternatively, retrain `DustSegANE` from scratch (`scripts/train_dustseg_v4.py`) using only synthetic and CC0/Public Domain data without `MVTec AD` or `VisA`.
