# DustGone Scripts Index

## Production, Installation & Release Scripts

- [`build_app.sh`](build_app.sh) — Builds Release `DustGone.app` and `dustgone` CLI, bundles EN/RU localizations and compiled Core ML ANE models (`DustClassifierANE` + `DustSegANE` when present), generates `AppIcon.icns`, and ad-hoc signs & verifies the app bundle.
- [`download_models.sh`](download_models.sh) — Downloads (or installs via `--from-file`) the optional `DustSegANE v0.6.0` (`CC BY-NC-SA 4.0`) `.mlmodelc` archive, verifies `weight.bin` SHA-256 (`cab5403c...`), and writes the model license notice.
- [`package_release.sh`](package_release.sh) — Packages `DustGone.app` and standalone `DustSegANE.mlmodelc` into `build/dist/` with `SHA256SUMS.txt` and `RELEASE_NOTES_v<VER>.md`.
- [`install_v3_models.sh`](install_v3_models.sh) — Downloads and compiles `apple/coreml-sam2.1-tiny` (`Apache-2.0`) for `S` click-to-segment support.
- [`install_optional_lama_coreml.sh`](install_optional_lama_coreml.sh) — Downloads and compiles optional Big-LaMa (`LaMaFP32.mlmodelc`, `Apache-2.0`) for `--allow-ml`.
- [`capture_gui_screenshots.sh`](capture_gui_screenshots.sh) — Captures Light/Dark EN/RU and Before/After Split UI screenshots from Release `DustGone.app` into `docs/screenshots/`.
- [`run_benchmarks.sh`](run_benchmarks.sh) — Runs reproducible CLI/restoration benchmarks and telemetry checks.

## Offline Training, Corpus Builders & Research Evaluation Scripts

- **ANE Model Training:** `train_dustseg_v4.py` (`ConvNeXt_Small_UNet` `DustSegANE v0.6.0`), `train_v2_models.py` (`DustClassifierANE` synthetic+CC0 classifier), `train_dustseg_ane.py`, `train_dustseg_v3.py`, `train_micro_inpaint_ane.py`, `dry_run_v6_archs.py`.
- **Corpus Preparation (Offline, Excluded from Git):** `prepare_v5_corpus.py`, `prepare_v6_corpus.py`, `prepare_v8_hair_dust_shards.py`.
- **Comparative Benchmarks:** `benchmark_v3_real.py`, `benchmark_v4.py`, `benchmark_v5.py`, `benchmark_v6.py`, `compare_open_source.py`, `lama_experiment.py`.
