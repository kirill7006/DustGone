# DustGone Benchmark & Diagnostics Report (`v1.3.0`)

## 0-v1.3. `v1.3.0` Release Summary (Session Cache, Left-Gallery Pre-Cleaning, Track B Perf & Actor Hardening)

Measured on Release `.build/release/dustgone` and `build/Release/DustGone.app` under `taskpolicy -b -c background nice -n 15` (CLI/XCTest/leaks) and foreground AppKit (live GUI tests) on Apple M2 Pro / `16.0 GB` Unified Memory (macOS `27.2.1`, Build `26B131`). `release/v1.2.0` is preserved at `49e4c69dc35d70b9f20d6810a526f8316bad315a`.

### 0-v1.3A. Track B — Same-Session 24 MP & Batch Speedup (`v1.2.0` vs `v1.3.0`, Bit-Identical Outputs)

| Workload / Metric | `v1.2.0` (`49e4c69`) | **`v1.3.0` (`main`)** | Delta / Quality Check |
| :--- | :---: | :---: | :--- |
| **Warm 24 MP Frame** (`autoMaterial`, `hybrid`, Wall) | `10,533.1 ms` | **`9,397.2 ms`** | **`-10.8%` faster** (`31` cands `26/5` identical) |
| └─ Engine `total` | `9,140.0 ms` | **`8,017.6 ms`** | **`-12.3%`** (`hairDetector 602.9 → 351.5`, `protectionMaps 1,362.7 → 1,054.5`, `sz_classify 924.0 → 649.2`, `topHatAndZ 362.5 → 291.1 ms`) |
| **Suite B Holdout** *(5×24 MP real macro, `final_v130`)* | `17.65 s` mean wall / `12,359.7 ms` `total` | **`15.06 s` mean wall / `10,031.5 ms` `total`** | **`-14.7%` wall / `-18.8%` `total`**, `DustR 0.2810`, `HairR 0.0870`, `ObjP 0.1898`, `ForbidFP 3,574 px`, `outDiffs = 0` |
| **Suite C CC0 Studio Set** *(13 photos)* | `200.35 s` | **`175.72 s`** (`1,528.3 MB` RSS) | **`-12.3%` faster**, identical `1,922` detected / `1,811` applied |
| **Suite A+ (`hybrid` & `classical`)** *(20 scenes)* | `long_dark_hair 6/6 (41.84 dB, PixF1 0.9136)` | **Bit-exact match** | `defocus_dust 17/17 (50.64 dB)`, `defocus_soft 9/9 (53.36 dB)`, `smudge 8/10 (36.59 dB)`, `neg_dark_seams_engraving 0/0 px`, `hard_neg 4/49 px` |

### 0-v1.3B. Track A — Ephemeral Sparse 16-Bit Delta Cache & Stability Gates

- **Session Cache & Zero-Recompute Export (`V130BatchCacheAndPerfTests`, 5/5 PASS):** `SparseDelta16` (LZFSE-compressed sparse modified RGB16 pixels + BitMask) round-trips bit-identically with `0` outside-mask diffs, invalidates automatically on source size/mtime or settings changes, cleans up synchronously on app exit (`clearAllSync()`), and makes cached 16-bit TIFF batch export bit-identical to the full pipeline.
- **Full Verification:** `swift test -j 2` **`81 / 81` PASS** across 15 suites (`0` failures); `/usr/bin/leaks --atExit` **`0 leaks for 0 total leaked bytes`** (`272.4 MB` peak footprint); `--gui-functional-test` (`passed: true`, `editStateSaveRestoreVerified: true`, `idleUpdateNSViewCount: 0`, `exportOutsideMaskDiffCount: 0`, `exportICCProfileByteMatch: true`); `--verify-windowgroup-inspector` (`passed=true`, `idleUpdates=0`, `errors=[]`).

---

## 0. `v1.2.0` Release Summary (Performance, Curved Dark-Hair Rescue & Studio UX, `v1.1.0` -> `v1.2.0`)

Measured on Release `.build/release/dustgone` and `build/Release/DustGone.app` (`230 MB`, ad-hoc signed, `plutil -lint` OK) under `taskpolicy -b -c background nice -n 15` on Apple M2 Pro / `16.0 GB` Unified Memory (macOS `27.2.1`, Build `26B131`). `release/v1.1.0` is preserved at `f9c80e0ca488332b2be77ab7c267528e325a8923`.

### 0-v1.2A. Track 1 — Warm 24 MP Speedup (`--profile autoMaterial --backend hybrid --json`)

Same-session comparison (1 warmup + 1 timed run per binary on identical 24 MP 16-bit TIFF frame):

| Metric | `v1.1.0` (`f9c80e0`) | **`v1.2` (`exp/v1.2`)** | Delta / Speedup |
| :--- | :---: | :---: | :--- |
| Wall Clock Time | `18,151.8 ms` | **`12,381.1 ms`** | **`1.47×` faster (`-31.8%`)** |
| Engine `total` | `16,519.2 ms` | **`10,805.9 ms`** | **`1.53×` faster** |
| Stage `fusionAndCCL` | `3,059.0 ms` | **`220.1 ms`** | **`13.9×` faster** |
| Detected Candidates | `31` (`26` conf / `5` unc) | **`31` (`26` conf / `5` unc)** | **Identical counts** |

### 0-v1.2B. Tracks 2 & 3 — Long Dark Hairs, Seams, Defocus & Holdout A/B

| Suite / Bucket | Metric | `v1.1.0` Baseline | **`v1.2` Final (`hybrid` / noted)** | Delta / Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **Suite A+ `long_dark_hair`** *(3×512p 16-bit, 6 objs)* | ObjR / ObjP / PixF1 / Mean PSNR | `0.8333 (5/6)` / `0.8182` / `0.5250` / `17.47 dB` | **`1.00 (6/6)` / `1.00` / `0.9136` / `41.84 dB`** | **`+24.37 dB`**, `fp_objs=0`, `SSIM 0.99812` (`matte 48.05`, `gloss 49.28`, `fdm 28.20 dB`) |
| **Suite A+ `long_dark_hair`** *(`classicalPhysics`)* | ObjR / ObjP / PixF1 / Mean PSNR | — | **`1.00 (6/6)` / `0.75` / `0.7749` / `46.55 dB`** | Full curved dark-hair capture without ANE |
| **Suite A+ `neg_dark_seams_engraving`** | FP Objects / FP Pixels | `3` / `1,764 px` (`hybrid`); `2` / `3,040 px` (`classical`) | **`0` / `0 px`** *(both `hybrid` & `classical`)* | **`-100%` structural dark seam/groove FPs** |
| **Suite A+ `hard_neg` total** *(7 clean 512p scenes)* | FP Objects / FP Pixels | `7` / `1,951 px` | **`4` / `49 px`** | **`-97.5%` FP pixels** across all 7 hard negatives |
| **Suite A+ `defocus_dust` & `defocus_soft`** | ObjR / PixF1 / Mean PSNR | `17/17` (`50.64 dB`); `9/9` (`53.36 dB`) | **`17/17` (`0.8510`, `50.64 dB`); `9/9` (`0.7462`, `53.36 dB`)** | Preserved `1.00` recall, `fp_objs=0` |
| **Suite A+ `smudge`** *(4×512p, 10 objs)* | ObjR / ObjP / PixF1 / Mean PSNR | `0.80` / `1.00` / `0.6089` / `36.49 dB` | **`0.80` / `1.00` / `0.6150` / `36.59 dB`** | `+0.10 dB`, higher PixF1, `fp_objs=0` |
| **Suite B Holdout** *(5×24 MP real macro)* | DustR / HairR / ObjP / ForbidFP / RSS / outDiffs | `0.2810` / `0.0870` / `0.1898` / `3,584 px` / `950.2 MB` / `0` | **`0.2810` / `0.0870` / `0.1898` / `3,574 px` / `826.7 MB` / `0`** | `fusionAndCCL` **`7.08×`** faster (`2,570.6 → 363.3 ms`), `-10 px` ForbidFP, **`-123.5 MB`** RSS |
| **Suite C CC0 Studio Set** *(13 photos)* | Detected / Applied / Peak RSS / Elapsed | — | **`1,922` / `1,811` / `1,077.2 MB` / `200.35 s`** | Zero FP explosion on unseen CC0 studio photos |

- **Evidence-Gated Rejection (Track 3 Defocus A/B):** Tested lowering `isJointDefocusDust` (`aneMaxDust >= 0.18`); measured `defocus_soft` `pix_f1 0.7437` vs `0.7462` (`53.42` vs `53.36 dB`) and `Suite B` `ForbidFP=3,575` (`+1 px` FP, zero recall gain) -> **reverted** cleanly per evidence rule.
- **Verification (`exp/v1.2` Final):** `swift test -j 2` **`76 / 76` PASS** (`0` failures across 14 suites incl. `V120HairsDefocusAndUXTests`); `/usr/bin/leaks --atExit` **`0 leaks for 0 total leaked bytes`** (`259.9 MB` peak footprint); `--gui-functional-test` (`passed: true`, `idleUpdateNSViewCount: 0`, `hitTested=13/13 popUps=1 sliders=3 clicked=6 failureReasons=[]`, `exportOutsideMaskDiffCount=0`) & `--verify-windowgroup-inspector` (`passed=true`, `idleUpdates=0`, `errors=[]`).

---

## 0-v1.1. `v1.1.0` Final Release Summary (Smudge & Slight-Defocus Upgrade, `v1.0.0` -> `v1.1.0` A/B)

Measured on final Release `build/Release/DustGone.app` (`1.1.0`, `230 MB`, ad-hoc signed, `codesign --verify --deep --strict` pass, `plutil -lint` OK, `dustgone 1.1.0`) under `taskpolicy -b -c background nice -n 15` on Apple M2 Pro / `16.0 GB` Unified Memory (macOS `27.2.1`, Build `26B131`):

### 0A. 15-Regime 16-Bit Restoration Benchmark (`dustgone bench-restore`, `adaptive` Algorithm)

| Suite / Regime | `v1.0.0` PSNR | **`v1.1.0` PSNR** | SSIM | $\Delta E_{2000}$ | `TrueCleanRingPSNR` | Outside-Mask Diffs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original 11 Regimes (Mean)** | `45.39 dB` | **`45.38 dB`** | `0.9758` | `0.81` | **`80.08 dB`** *(+0.20 dB)* | **0** |
| **New-4 Mean (`smudge` + `slight_defocus`)** | `42.82 dB` | **`48.72 dB`** *(**+5.90 dB**)* | **`0.99463`** | **`0.52`** | — | **0** |
| └─ `slight_defocus_dust_smooth` | `48.73 dB` | **`53.40 dB`** *(+4.67 dB)* | `0.99767` | `0.50` | — | **0** |
| └─ `slight_defocus_dust_fdm` | `40.90 dB` | **`45.31 dB`** *(+4.41 dB)* | `0.98710` | `0.66` | — | **0** |
| └─ `smudge_semi_transparent_textured` | `39.17 dB` | **`41.80 dB`** *(+2.63 dB)* | `0.99400` | `0.73` | — | **0** |
| └─ `smudge_semi_transparent_smooth` | `42.49 dB` | **`54.38 dB`** *(**+11.89 dB**)* | `0.99973` | `0.17` | — | **0** |

Per-algorithm `v1.1.0` New-4 Comparison: `adaptive` **`48.72 dB`** (`SSIM 0.99463`), `patchTexture` `48.06 dB` (`0.98795`), `frequencySelective` `45.89 dB` (`0.98817`), `harmonic` `43.69 dB` (`0.96409`), all `0` outside-mask diffs.

### 0B. End-to-End Detection & Restoration A/B (`v1.0.0` vs `v1.1.0`, `autoMaterial`)

| Benchmark Suite | Metric (`hybrid` unless noted) | `v1.0.0` Baseline | **`v1.1.0` Final** | Delta / Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **Suite A `defocus_dust`** *(4×512p 16-bit, 17 objs)* | Obj Recall / Mean PSNR | `1.00 (17/17)` / `45.34 dB` | **`1.00 (17/17)` / `50.64 dB`** | **`+5.30 dB`** (`defocus_fdm_ridges` `34.0 → 42.8 dB`), `SSIM 0.99999` |
| **Suite A `smudge`** *(4×512p 16-bit, 10 objs)* | Obj Recall / Pixel F1 / PSNR | `0.40 (4/10)` / `0.121` / `32.73 dB` | **`0.80 (8/10)` / `0.6089` / `36.49 dB`** | **`2.0×` recall, `5.0×` PixF1, `+3.76 dB`**, `ObjP 1.0`, `fp_objs=0` |
| **Suite A `classicalPhysics` `smudge`** | Obj Recall / Pixel F1 / PSNR | `0.90 (9/10)` / `0.6827` / `39.82 dB` | **`0.90 (9/10)` / `0.7947` / `43.08 dB`** | **`+3.26 dB`**, `ObjP 1.0`, `ObjF1 0.9474` |
| **Suite A `hard_neg`** *(6 clean 512p 16-bit)* | FP Objects / FP Pixels | `4` (`text/barcode`) / `187 px` | **`4` / `187 px`** *(0 on ramps/wood/bevel/dome)* | **Unchanged** (0 new FPs) |
| **Suite B Holdout** *(5×24 MP real macro)* | DustR / HairR / ObjP / ForbidFP / Time / RSS | `0.2762` / `0.0870` / `0.1879` / `3,365 px` / `16.66 s` / `852.2 MB` | **`0.2810`** / `0.0870` / **`0.1898`** / `3,584 px` / `18.84 s` / **`846.5 MB`** | Higher recall & precision, lower RSS, **`outDiffs = 0`** |
| **Suite C CC0 Studio Set** *(13 photos)* | Total Detected / Peak RSS | `1,943` / `1,119.0 MB` | **`1,944` / `1,112.6 MB`** | **`+1` total across 13 frames** (0 FP explosion), `-6.4 MB` RSS |
| **Unmasked 24 MP `--profile mattePlastic`** | Spurious Smudge Detections | `71` *(prototype v3)* | **`1`** *(421 cands vs 420)* | **`-98.6%` smudge FPs** |

- **Adopt-Only-If-Proven Rejection:** Track 2A (lowering `SpecializedDetectors.detectDefocusedBokeh` to `sigmaBlur >= 1.35/1.55`, `area <= 900`) caused `+456..+893 px` `ForbidFP` on illuminated macro chamfers during holdout evaluation and was **reverted** cleanly to `v1.0.0`.

### 0C. Release `1.1.0` Resolution Scaling, Memory Leaks, Tests & GUI Verification

- **`dustgone doctor --json`:** `dustgone 1.1.0`; `DustSegANE.mlmodelc` **`637 / 684` ops (`93.1%`) ANE**, `47` GPU, **`0` CPU** (`aneFraction = 0.9312866`).
- **24 MP & 60 MP 16-bit TIFF Clean (`taskpolicy -b -c background nice -n 15`, `--profile autoMaterial --backend hybrid`, `zoneCount: 0`):**
  - **24 MP (`6000×4000`, 16-bit):** `67.91 s` wall, Max RSS **`1.11 GiB`**, peak memory footprint **`2.08 GiB`**, `bitDepth: 16`, `outsideDiffs: 0`.
  - **60 MP (`9504×6336`, 16-bit):** `197.10 s` wall, Max RSS **`1.57 GiB`**, peak memory footprint **`2.33 GiB`**, `bitDepth: 16`, `outsideDiffs: 0`.
- **Memory Leaks (`/usr/bin/leaks --atExit` on 12 MP Release `dustgone clean`):** `138,370` nodes malloced, **`0 leaks for 0 total leaked bytes`** (`1.0G` phys footprint, `1.6G` peak).
- **Live GUI Verification (`DustGone.app` `1.1.0`):** `--gui-functional-test` (`EXIT=0`, `idleUpdateNSViewCount=0`, `hitTested=13/13 popUps=1 sliders=3 clicked=6 errors=[]`) and `--verify-windowgroup-inspector` (`passed=true hitTested=13 popUps=1 clicked=6 idleUpdates=0 errors=[] EXIT=0`).
- **Full Unit & Integration Tests:** **`73 / 73` PASS** across 13 suites (`swift test -j 2 --parallel --num-workers 2`, `0` failures, including 4 new tests in `Tests/DustGoneTests/V110SmudgeAndDefocusTests.swift`).

---

## 0D. Historical `v1.0.0` Final Release Summary (`smartAutoForeground`, UX Fix & Full Verification)

Measured on final Release `build/Release/DustGone.app` (`1.0.0`, `230 MB`, ad-hoc signed, `codesign --verify --deep --strict` pass, `plutil -lint` OK) on Apple M2 Pro / `16.0 GB` Unified Memory:

### 0A. `v1.0.0` 11-Regime Restoration & Shadow-Skirt Benchmark (`dustgone bench-restore`)

- **`adaptive` (11 regimes):** **`45.39 dB`** PSNR, **`0.9758`** SSIM, **`0.81`** $\Delta E_{2000}$, **`79.88 dB`** `TrueCleanRingPSNR`, **`0`** `outsideChangedMaskDiffs`.
- Key regimes (`adaptive`): `hair_with_shadow` **`36.28 dB`** (`SSIM 0.9765, dE 0.50`), `hair_defocused_wide` **`49.38 dB`**, `fdm_curved` **`42.01 dB`**, `real_macro_patches` **`48.85 dB`**, all `outDiff = 0`.

### 0B. Mask-Free `Auto (Recommended)` Calibration (`eval_gt_private`, 5×24 MP Real Macro Holdout, `visibleZones = 0`)

Evaluated headless (`dustgone mask --profile autoMaterial --backend hybrid`) comparing `v1.0.0` Pareto candidate settings with zero user-visible zones (`smartAutoForeground = true`):

| Configuration (`smartAutoForeground = true`) | Mean Time / Frame | Visible Zones | Dust Recall | Hair Recall | ForbidFP_px (`expansion=1`) | PredPx | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sens=0.56, hair=0.72, thr=0.75`** | **`13.9 s`** | **0** | **`0.2810`** (`59/210`) | **`0.0870`** (`2/23`) | **`5,584 px`** | 17,508 | **Adopted (`v1.0.0` default)** |
| `sens=0.60, hair=0.76, thr=0.74` | `14.1 s` | 0 | `0.2762` (`58/210`) | `0.0870` (`2/23`) | `5,802 px` | 18,077 | Rejected *(more FP & slower)* |

### 0C. Fresh `v1.0.0` Release Scaling, Memory Leaks, Tests & Live GUI Verification

- **`dustgone doctor --json`:** `dustgone 1.0.0`; `DustSegANE.mlmodelc` **`637 / 684` ops (`93.1%`) ANE**, `47` GPU, **`0` CPU** (`aneFraction = 0.9312866`).
- **24 MP & 60 MP 16-bit TIFF Clean (`taskpolicy -b -c background nice -n 15`, `--profile autoMaterial --backend hybrid`, `zoneCount: 0`):**
  - **24 MP (`6000×4000`, 16-bit):** `62.53 s` wall, Max RSS **`1.98 GiB`** (`2,130,690,048 B`), peak memory footprint **`2.12 GiB`** (`2,272,119,472 B`), `sourceBitDepth: 16`.
  - **60 MP (`9504×6336`, 16-bit):** `128.51 s` wall, Max RSS **`2.27 GiB`** (`2,432,892,928 B`), peak memory footprint **`2.41 GiB`** (`2,586,463,088 B`), `sourceBitDepth: 16`.
- **Memory Leaks (`/usr/bin/leaks --atExit` on 12 MP Release `dustgone clean`):** `139,307` nodes malloced, **`0 leaks for 0 total leaked bytes`** (`1.0G` phys footprint, `1.7G` peak).
- **Live GUI Verification:** `--gui-functional-test` (`idleUpdateNSViewCount=0`, `hitTested=13/13 popUps=1 sliders=3 clicked=6 errors=[]`, verified clean mask-free startup, strict zone-overlay hiding while zone tool active, and viewport-clamped Split divider at 400% zoom) and `--verify-windowgroup-inspector` (`passed=true hitTested=13 popUps=1 clicked=6 idleUpdates=0 errors=[]`), plus refreshed Light/Dark EN/RU + Split + 200% Zoom screenshots in `docs/screenshots/`.
- **Full Unit & Integration Tests:** **`69 / 69` PASS** across 12 suites (`swift test -j 2 --parallel --num-workers 2`, `0` failures).

---

## 0D. Historical `v0.8.0` Release Summary (11-Regime Hair/Shadow Restoration & `DustSegANE_v8` Holdout Gate)

Measured on final Release `build/Release/DustGone.app` (`0.8.0`, `230 MB`, ad-hoc signed, `codesign --verify --deep --strict` pass) on Apple M2 Pro / `16.0 GB` Unified Memory (macOS `27.2.1`, Build `26B131`):

### 0A. `v0.8.0` 11-Regime Restoration & Shadow-Skirt Benchmark (`dustgone bench-restore`)

Added 3 hair-specific regimes (`hair_with_shadow`, `hair_long_curved_fdm`, `hair_defocused_wide`) to the 8 `v0.7.0` regimes and compared identical isolated masks (`v0.7.0` vs `v0.8.0`):

| Version / Algorithm | Mean PSNR | Mean SSIM | dE2000 (Mean / P95) | Collateral Ratio | TrueClean Collat | TrueClean Ring PSNR | Out Diffs | ms / defect |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.7.0 adaptive` (11 regimes) | 43.96 dB | 0.9148 | 1.37 / 3.01 | 0.193 | 0.0194 | 77.47 dB | **0** | 71.16 ms *(bg)* |
| **`v0.8.0 adaptive`** (11 regimes) | **45.39 dB** | **0.9758** | **0.81 / 1.52** | **0.153** | **0.0083** | **79.88 dB** | **0** | **26.08 ms** *(70.33 bg)* |
| `v0.8.0 patchTexture` | 45.02 dB | 0.9684 | 0.84 / 1.92 | **0.153** | **0.0083** | **79.88 dB** | **0** | 104.38 ms *(bg)* |
| `v0.8.0 frequencySelective` | 44.03 dB | 0.9752 | 0.89 / 1.73 | **0.153** | **0.0083** | **79.89 dB** | **0** | 35.94 ms *(bg)* |
| `v0.8.0 directional` | 41.66 dB | 0.9675 | 1.01 / 2.37 | **0.153** | **0.0083** | **80.12 dB** | **0** | 35.77 ms *(bg)* |

Notable per-regime improvements (`v0.7.0 adaptive` → `v0.8.0 adaptive`):
- **`hair_with_shadow`:** `21.49 → 36.28 dB` (**`+14.79 dB`**), SSIM **`0.3027 → 0.9765`**, dE2000 **`6.54 → 0.50`** (`OutDiff=0`).
- **`hair_defocused_wide`:** `47.15 → 49.38 dB` (`+2.23 dB`, SSIM `0.9845 → 0.9847`).
- **`fdm_curved`:** `39.29 → 42.01 dB` (`+2.72 dB`, SSIM `0.9758 → 0.9819`).
- **`fdm_35deg`:** `38.65 → 39.88 dB` (`+1.23 dB`, SSIM `0.9750 → 0.9775`).
- **`real_macro_patches`:** `48.60 → 48.85 dB` (`+0.25 dB`, `TrueCleanRingPSNR` `56.07 → 59.14 dB`, `OutDiff=0`).

### 0B. Pre-FT vs `DustSegANE_v8` Post-FT Real Macro Holdout A/B Gate (`autoMaterial`, `--backend hybrid`)

Measured on the 5 unseen 24 MP studio macro holdout frames (`Real-Macro-Holdout`) under identical CLI `--profile autoMaterial --backend hybrid` settings:

| Model Candidate | Train Peak RSS | ANE Dispatch (`MLComputePlan`) | Mean Time / Frame | Peak RSS | Dust Recall | Hair Recall | Obj Precision | ForbidFP_px | Out Diffs | Gate Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DustSegANE.mlpackage` (Pre-FT `v6_ft2`)** | — | **`637/684` (`93.1%`) ANE** | **`23.50 s`** | **`750.8 MB`** | **`0.2762`** (`58/210`) | **`0.0870`** (`2/23`) | **`0.1886`** | `3,353 px` | **0** | **Retained** |
| `DustSegANE_v8.mlpackage` (Post-FT, frozen encoder) | `923.1 MB` | `637/684` (`93.1%`) ANE | `26.02 s` | `936.3 MB` | `0.0810` (`17/210`) | `0.0000` (`0/23`) | `0.1417` | `2,526 px` | **0** | **Rejected** *(lower recall/precision)* |

*(Note: Automatic `autoMaterial` zone isolation also reduced forbidden-geometry FPs by **`-65.0%`** compared with unmasked `v0.6.0` evaluation `9,589 → 3,353 px` while maintaining `0` outside-mask pixel differences.)*

### 0C. Fresh `v0.8.0` Release Scaling, Memory Leaks, Tests & GUI Verification

- **`dustgone doctor --json`:** `DustSegANE.mlmodelc` **`637 / 684` ops (`93.1%`) ANE**, `47` GPU, **`0` CPU** (`aneFraction = 0.9312866`); `dustgone --version` = `dustgone 0.8.0`; `plutil -lint` `OK`; bundle size **`230 MB`**.
- **24 MP & 60 MP 16-bit TIFF Clean (`taskpolicy -b -c background nice -n 15`, `--profile autoMaterial --backend hybrid`):**
  - **24 MP (`6000×4000`, 16-bit):** `66.11 s` wall, max RSS **`2.00 GiB`** (`2,148,712,448 B`), peak memory footprint **`2.11 GiB`** (`2,264,861,312 B`), `sourceBitDepth: 16`.
  - **60 MP (`9504×6336`, 16-bit):** `142.07 s` wall, max RSS **`2.22 GiB`** (`2,382,544,896 B`), peak memory footprint **`2.39 GiB`** (`2,568,735,624 B`), `sourceBitDepth: 16`.
- **Memory Leaks (`/usr/bin/leaks --atExit` on 12 MP Release `dustgone clean`):** `139,204` nodes malloced, **`0 leaks for 0 total leaked bytes`** (`1.0G` phys footprint, `1.7G` peak).
- **Live GUI Verification:** `--gui-functional-test` (`idleUpdateNSViewCount=0`, `hitTested=21/22 popUps=2 sliders=6 clicked=6 errors=[]`) and `--verify-windowgroup-inspector` (`passed=true hitTested=21 popUps=2 clicked=6 idleUpdates=0 errors=[]`), refreshed Light/Dark EN/RU + Split + Zoom screenshots in `docs/screenshots/`.
- **Full Unit & Integration Tests:** **`66 / 66` PASS** (`swift test -j 2 --parallel --num-workers 2`, `0` failures).

---

# Historical `v0.6.0` Benchmark & Diagnostics Summary

Measured **serially** on Release `0.6.0` (`229 MB`) under throttled execution (`taskpolicy -b -c background nice -n 15`, `OMP_NUM_THREADS=2`, macOS `27.2.1` on Apple M2 Pro / `16.0 GB` RAM):

### 0A. `v0.6.0` `MLComputePlan` Dispatch (`dustgone doctor`)

| Subsystem | `MLComputePlan` Dispatch | Bundle Size | `weight.bin` SHA-256 |
| :--- | :--- | :---: | :--- |
| **`DustSegANE.mlmodelc` (`ConvNeXt_Small_UNet`, zero BatchNorm)** | **`637 / 684` ops ANE (`93.1%`)**, `47` GPU, **`0` CPU** (`mlprogram`) | **`107.8 MB`** *(inside 229 MB `.app`)* | `cab5403c3f1203299c236713efa86fa3e47cd9498ff1296df9a30e85a5352651` |
| **`DustClassifierANE.mlmodelc`** (Bundled Stage 2 patch classifier) | `0 / 61` ops ANE, `0` GPU, `61` CPU (`130.8K` params) | `0.3 MB` | — |
| **Apple Vision `SubjectIsolator`** | Available (`VNGenerateForegroundInstanceMaskRequest`) | System | — |
| **`LaMaFP32.mlmodelc`** (Optional via `install_optional_lama_coreml.sh`) | `MLModel` Float32 tensor I/O (`512×512`) | `195.44 MB` *(unbundled)* | Pinned `big-lama.pt`: `344c77bb...` |

### 0B. `v0.6.0` 4-Suite Final Benchmark (`scripts/benchmark_v6.py`, `--backend hybrid`)

| Benchmark Suite | Items | Mean Time | Peak RSS | Metrics | Outside-Mask Diffs |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`Real-Macro-Holdout`** *(5×24 MP unseen studio macro TIFFs)* | 5 | `19.3 s/frame` | `835.4 MB` | **Dust Recall `0.2762`** (`58/210`, **`5.8×`** vs `v0.5.1` `0.0476`), **Hair Recall `0.1304`** (`3/23` vs `0.0`), **ObjP `0.2066`** (vs `0.1351`), ForbidFP `9,589 px` (`-19.6%` vs `11,933 px`) | **0** |
| **`Synth-16bit-Bench`** *(16-bit synthetic multi-material + hard-neg)* | 180 tiles | `351.6 s` total | `333.2 MB` | `ObjP=0.5176`, `ObjR=0.5698`, `ObjF1=0.5424`, `PixF1=0.2448`, `IoU=0.1395`, `cleanFP=5,752 px` | — |
| **`VisA-Val`** *(industrial anomalies; `>550 px` macro guard active)* | 264 tiles | `354.0 s` total | `431.0 MB` | `ObjP=0.1939`, `ObjR=0.1802`, `ObjF1=0.1868`, `PixF1=0.0195`, `cleanFP=29,056 px` | — |
| **`MVTec-Val`** *(multi-material defects; `>550 px` macro guard active)* | 233 tiles | `356.7 s` total | `352.5 MB` | `ObjP=0.1201`, `ObjR=0.2227`, `ObjF1=0.1561`, `PixF1=0.0116`, `cleanFP=85,611 px` | — |

- *(Note: Prior to Phase 3's macro cavity & diagonal-span bevel invariant guards `area >= 550 && thickApprox >= 6.8`, `convnext_ft2` scored `PixF1=0.2706 / ObjR=0.2998` on `VisA-Val` and `PixF1=0.3943 / ObjR=0.5909` on `MVTec-Val`; enabling the macro-bevel invariant specifically rejects large structural industrial defects `> 550 px` so real studio product chamfers and molded seams stay protected.)*

### 0C. Phase 5: Local-ROI `LaMaFP32` vs Classical 16-Bit Restoration A/B/C

Measured via Release `dustgone benchmark` on identical images, ground-truth masks, and detected masks across `eval_v1` (18 frames) and `test_v2` (24 complex ISP frames up to `25,416 px` total defect area):

| Dataset | Config | PSNR (16-bit) | SSIM | $\Delta E_{2000}$ | Sharpness Ratio | Seam Jump | Time | Peak RSS | Outside Diffs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`eval_v1`** (18) | **A — Classical 16-bit** | **`12.00 dB`** | 0.5357 | **`15.829`** | 19.210 | **8.567** | 124.33 s | **`666.1 MB`** | **0** |
| **`eval_v1`** (18) | **B — Hybrid (`--allow-ml`)** | **`12.00 dB`** | **0.5359** | 15.830 | 19.209 | 8.569 | **123.58 s** | `1,104.8 MB` | **0** |
| **`eval_v1`** (18) | **C — Forced `LaMaFP32`** | `11.90 dB` | 0.5338 | 16.016 | 18.199 | 8.698 | 191.13 s | `1,188.6 MB` | **0** |
| **`test_v2`** (24) | **A — Classical 16-bit** | **`15.77 dB`** | 0.6571 | 8.477 | 7.729 | 1.409 | 164.46 s | `736.1 MB` | **0** |
| **`test_v2`** (24) | **B — Hybrid (`--allow-ml`)** | **`15.77 dB`** | 0.6571 | 8.476 | 7.731 | 1.408 | **164.44 s** | **`735.6 MB`** | **0** |
| **`test_v2`** (24) | **C — Forced `LaMaFP32`** | `15.65 dB` | **0.6613** | **8.464** | 7.659 | **1.384** | 248.01 s | `1,853.8 MB` | **0** |

- **Evidence-Driven Decision:** Classical 16-bit scene-linear restoration beats forced `LaMaFP32` on 16-bit PSNR (`+0.10 to +0.12 dB`), runs **`1.51×–1.54×` faster**, avoids **`195.44 MB`** bundle bloat, and saves up to **`1.12 GB` Peak RSS**; `LaMaFP32.mlmodelc` therefore remains an optional lazy-loaded add-on (`scripts/install_optional_lama_coreml.sh`).

### 0D. `v0.6.0` Scaling, Idle Footprint, Leaks, Unit Tests & Live GUI Verification

- **Idle App Memory (`DustGone.app`, 3.5 s post-launch):** Physical footprint **`78 MB`** (`60 MB` dirty; `173.23 MB` RSS including shared system frameworks).
- **12 / 24 / 45 / 60 MP 16-Bit TIFF Scaling** (`taskpolicy -b -c background nice -n 15` serial Release CLI `clean --backend hybrid --profile autoMaterial`):
  - **12 MP (`4242×2828`)**: `33.09 s` wall, Peak RSS **`1,257.7 MB`** (`1,728.2 MB` footprint), `bits=16`, `iccMatch=true`, `outsideDiffs=0`.
  - **24 MP (`6000×4000`)**: `62.84 s` wall, Peak RSS **`1,301.9 MB`** (`2,162.9 MB` footprint), `bits=16`, `iccMatch=true`, `outsideDiffs=0`.
  - **45 MP (`8256×5504`)**: `95.17 s` wall, Peak RSS **`1,959.2 MB`** (`2,556.1 MB` footprint), `bits=16`, `iccMatch=true`, `outsideDiffs=0`.
  - **60 MP (`9504×6336`)**: `129.40 s` wall, Peak RSS **`1,747.3 MB`** (`2,435.9 MB` footprint), `bits=16`, `iccMatch=true`, `outsideDiffs=0`.
- **Memory Leaks (`/usr/bin/leaks --atExit` on Release `dustgone`):** `121,544` nodes malloced, **`0 leaks for 0 total leaked bytes`** (`452.8 MB` peak footprint).
- **Unit & Integration Tests:** **`54 / 54` PASS** across 9 test suites (`swift test -j 2 --parallel --num-workers 2`, `0` failures).
- **Live GUI Verification:** `--gui-functional-test` (`35.82 s`, `passed=true`, `hitTested=23/24`, `popUps=3`, `sliders=6`, `clicked=7`, `idleUpdateNSViewCount=0`, `dustSegANEFraction=0.9313`, `exportOutsideMaskDiffCount=0`, `exportICCProfileByteMatch=true`); `--verify-windowgroup-inspector` (`passed=true`, `hitTested=23`, `popUps=3`, `clicked=7`, `idleUpdates=0`).

---

# Historical `v0.5.0` Reference Benchmark Report

## 1. Test Environment & Reproducibility

- **Hardware:** Apple M2 Pro (10-core CPU, 16.0 GB Unified Memory, Metal GPU `Apple M2 Pro`, Apple Neural Engine)
- **OS & Toolchain:** macOS `27.2.1` (Build `26B131`), Swift 6 Release builds (`arm64-apple-macosx14.0`)
- **Primary Release Binaries:**
  - App: `build/Release/DustGone.app` (ad-hoc signed, `codesign --verify --deep --strict`)
  - CLI: `build/Release/DustGone.app/Contents/Helpers/dustgone` (bundled `DustSegANE.mlmodelc` v3 + `DustClassifierANE.mlmodelc`; `MicroInpaintANE` excluded from default bundle)
- **Throttling Policy Used for All Runs:** Serial single-process execution with `nice -n 15`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, and `swift test --parallel --num-workers 2`.
- **Reproducible Commands:**
  - `nice -n 15 swift test --parallel --num-workers 2`
  - `nice -n 15 build/Release/DustGone.app/Contents/Helpers/dustgone doctor --json`
  - `nice -n 15 build/Release/DustGone.app/Contents/Helpers/dustgone benchmark <dataset_dir> --json`
  - `nice -n 15 /usr/bin/leaks --atExit -- build/Release/DustGone.app/Contents/Helpers/dustgone clean <input.tiff> -o <out.tiff> --profile fdmPrint`
  - `nice -n 15 build/Release/DustGone.app/Contents/MacOS/DustGone --gui-functional-test /tmp/dg_gui_report.json`
  - `python3 scripts/benchmark_v5.py --runners v040_hybrid,v050_denseANE,v050_hybrid --out-json /tmp/v050_ab_report.json`

---

## 2. Live Core ML & Apple Neural Engine Telemetry (`dustgone doctor`)

Verified on `v0.5.0` Release `DustGone.app` via `MLComputePlan.load` (`MLComputeUnits.all`):

| Model / Subsystem | Status | `MLComputePlan` Dispatch Breakdown | Notes |
| :--- | :---: | :--- | :--- |
| **`DustSegANE.mlmodelc` (v3)** (`ResNet34-UNet + Detail Stem`, `[1,6,512,512] -> [1,4,512,512]` FP16) | **ANE Active** | **`140 / 142` ops ANE (`98.6%`)**, `2` GPU, `0` CPU (`mlprogram`, `142/142` ANE-supported) | `weight.bin` SHA-256: `9bf0929a9d866b7c6ddb59c7a541d584d583e7d1966e3b9224d5cc8d06947a5b` |
| **`DustClassifierANE.mlmodelc`** (Bundled, `DualScaleDefectNet` FP16) | Active (CPU preferred) | `0 / 61` ops ANE (`0.0%`), `0` GPU, `61` CPU (`mlprogram`, `61/61` ANE-supported) | Tiny `130.8K`-param Stage 2 patch classifier |
| **Apple Vision Subject Isolator** | **Available** | `VNGenerateForegroundInstanceMaskRequest` | ANE-backed foreground subject isolation |
| **`SAM2_1Tiny` (`ImageEncoder`)** (Optional) | **ANE Active** | **`135 / 398` ops ANE (`33.9%`)**, `263` GPU, `0` CPU | Interactive click segmentation (`S`) |
| **`SAM2_1Tiny` (`MaskDecoder` / `PromptEncoder`)** | Active | Decoder: `186` GPU / `2` CPU (`188` ops); Prompt: `62` CPU (`62` ops) | Cached embedding fast click masks |
| **`MicroInpaintANE.mlmodelc`** (Optional, Unbundled) | **ANE Active** *(opt-in)* | `73 / 73` ops ANE (`100.0%`), `0` GPU, `0` CPU | Excluded from `.app` bundle (`PatchMatch v2` superior) |

### `DustSegANE v3` Validation Metrics (`dustseg_ane_v3_s6_best.val_metrics.json`)

Evaluated on `v5_val_bench` (`160` unseen `512x512` multi-material & defocused tiles from `54` disjoint validation photos):

| Class | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: |
| `brightDust` | 0.7930 | 0.4204 | 0.5494 |
| `darkDust` | 0.7000 | 0.4502 | 0.5479 |
| `hair` | 0.8150 | 0.5877 | 0.6829 |
| `protectFeature` | 0.7297 | 0.4062 | 0.5219 |

- **Overall `v5_val_bench` Hysteresis Evaluation:** Object Precision **`0.7372`**, Object Recall **`0.5232`** (`573` FPs on `3,152` GT objects), Pixel Precision **`0.7720`**, Pixel Recall **`0.5638`**, Pixel F1 **`0.6516`** (up from `0.4261` mean defect F1 in `v0.4.0`), Hard-Negative FP Rate **`0.000148`** (`0.015%`), Wood FP **`71 px`**.

---

## 3. `v0.3.0` vs `v0.4.0` vs `v0.5.0` Accuracy & Real-World Benchmarks

Measured via `scripts/benchmark_v5.py` comparing the `v0.4.0` Release binary (`v040_hybrid`, bundled `DustSegANE v2`) against `v0.5.0` (`v050_denseANE` and default `v050_hybrid`, bundled `DustSegANE v3`), alongside `v0.3.0` reference results from the `v0.4.0` report. Across **all** lossless TIFF/PNG runs below, `outside_mask_diffs = 0`.

### 3A. Unseen Multi-Material & Defocused Benchmark (`v5_test_bench`, 200 Tiles across 9 Buckets)

Evaluated with `--no-auto-subject` for apples-to-apples full-tile scoring (`54` strictly disjoint source photos, `outside_mask_diffs = 0` for all runners):

| Runner | Obj Prec | Obj Rec | Obj FP | Pixel Prec | Pixel Rec | Pixel F1 | Dust Rec | Hair Rec | Protect FP px | PSNR (16-bit) | SSIM | $\Delta E_{00}$ | Mean Time / Tile | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v040_hybrid` | 0.2207 | 0.1172 | 1,405 | 0.0256 | 0.0834 | 0.0392 | 0.1049 | 0.0759 | 197,073 | 17.93 dB | 0.5045 | 14.090 | 0.866 s | **127.1 MB** |
| **`v050_denseANE`** | **0.7419** | **0.5322** | **629** | **0.2690** | **0.5816** | **0.3679** | **0.5107** | **0.6052** | **18,880** | **27.55 dB** | **0.8240** | **4.530** | **0.457 s** | 134.2 MB |
| **`v050_hybrid` (default)** | **0.7390** | **0.5253** | **630** | 0.2057 | 0.5265 | 0.2958 | 0.5048 | 0.5334 | 21,734 | 26.89 dB | 0.8113 | 4.754 | 0.672 s | 128.2 MB |

- **Overall `v0.5.0` vs `v0.4.0` Breakthrough:**
  - `v050_hybrid` delivers **`3.35×` higher object precision** (`0.2207 → 0.7390`), **`4.48×` higher object recall** (`0.1172 → 0.5253`), **`7.55×` higher Pixel F1** (`0.0392 → 0.2958`), **`55.2%` fewer object FPs** (`1,405 → 630`), **`89.0%` fewer protect FPs** (`197,073 → 21,734 px`), **`+8.96 dB` PSNR** (`17.93 → 26.89 dB`), **`+0.3068` SSIM**, and **`1.29×` faster inference** (`0.866 s → 0.672 s/tile`).
  - `v050_denseANE` pushes Pixel F1 **`9.39×`** (`0.0392 → 0.3679`), `PSNR` to **`27.55 dB`**, and runs **`1.89×` faster** (`0.457 s/tile`).

#### Per-Material & `defocused` Breakdown (`v5_test_bench`, 22–23 Tiles per Bucket)

| Bucket (Tiles) | `v040_hybrid` (ObjP / ObjR / ObjFP / PixF1) | `v050_denseANE` (ObjP / ObjR / ObjFP / PixF1) | `v050_hybrid` (ObjP / ObjR / ObjFP / PixF1) |
| :--- | :---: | :---: | :---: |
| **`fdm_print`** (23) | `0.4064 / 0.1934 / 149 / 0.0554` | `0.9071 /` **`0.7555`** `/ 42 /` **`0.4024`** | **`0.9120`** `/ 0.7464 /` **`39`** `/ 0.3719` |
| **`glossy_plastic`** (22) | `0.2722 / 0.1094 / 131 / 0.0272` | **`0.8329 / 0.6132 / 62 / 0.3884`** | `0.8128 / 0.6075 / 70 / 0.2945` |
| **`matte_plastic`** (23) | `0.1288 / 0.0379 / 142 / 0.0139` | `0.7248 /` **`0.4386`** `/ 90 /` **`0.4683`** | **`0.7253 / 0.4386 / 89`** `/ 0.4104` |
| **`dark_glass_lcd`** (22) | `0.3883 / 0.0710 / 63 / 0.0661` | `0.7432 /` **`0.4080`** `/ 75 /` **`0.4276`** | **`0.7543`** `/ 0.4007 / 71 / 0.3470` |
| **`fabric_leather_ceramic`** (22) | **`0.7218`** `/ 0.1872 /` **`37`** `/ 0.1744` | `0.6988 /` **`0.5651`** `/ 100 /` **`0.3867`** | `0.6937 /` **`0.5651`** `/ 102 / 0.3571` |
| **`metal`** (22) | `0.1432 / 0.1136 / 383 / 0.0384` | `0.6270 /` **`0.5525`** `/ 182 /` **`0.3291`** | **`0.6349`** `/ 0.5491 /` **`176`** `/ 0.2841` |
| **`defocused`** (22) | `0.2921 / 0.1012 / 63 / 0.0282` | **`0.6309 / 0.2975 / 55 / 0.2947`** | `0.5929 / 0.2638 / 57 / 0.1676` |
| **`hard_neg_fillets_text_bokeh`** (22) | `0.0000 / 0.0000 / 243 / 0.0000` | **`0.1500 / 0.7500 / 17 / 0.0211`** | `0.1304 /` **`0.7500`** `/ 20 / 0.0147` |
| **`hard_neg_wood`** (22) | `194 ObjFP / 21,988 ProtFP px` | **`6 ObjFP / 559 ProtFP px`** | **`6 ObjFP / 608 ProtFP px`** |

- **`hard_neg_wood` Suppression:** Both `v050_denseANE` and `v050_hybrid` cut wood-grain FPs on bare wood tiles by **`96.9%`** (`194 → 6` object FPs; `21,988 → 559 / 608 px`).
- **Hard Surfaces (`matte_plastic`, `glossy_plastic`, `dark_glass_lcd`):** Object recall jumped **`11.6×`** on `matte_plastic` (`0.0379 → 0.4386`), **`5.6×`** on `glossy_plastic` (`0.1094 → 0.6132`), and **`5.7×`** on `dark_glass_lcd` (`0.0710 → 0.4080`), while preserving crisp typography, LCD characters, and chamfer bevels.

### 3B. Locked Paired Synthetic Benchmarks (`eval_v1` & `test_v2`, `--no-auto-subject`)

Evaluated via `scripts/benchmark_v5.py` (`--no-auto-subject`, `outside_mask_diffs = 0`), plus standalone `dustgone benchmark` full-image default check on `eval_v1`:

| Dataset | Runner | Obj Prec | Obj Rec | Obj FP | Pixel Prec / F1 | PSNR (16-bit) | SSIM | $\Delta E_{00}$ | Mean Time / Img | Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eval_v1` (18) | `v040_hybrid` | 0.2368 | 0.0717 | 58 | `0.0228 / 0.0240` | 10.27 dB | 0.3652 | 25.514 | 3.126 s | 396.3 MB |
| `eval_v1` (18) | `v050_denseANE` | 0.4813 | **0.3797** | 139 | **`0.2452`** `/ 0.2257` | 11.03 dB | **0.4806** | 21.773 | **1.311 s** | **285.4 MB** |
| `eval_v1` (18) | **`v050_hybrid`** | **0.6287** | 0.3502 | **62** | `0.2408 /` **`0.2258`** | **11.14 dB** | 0.4790 | **21.506** | 2.249 s | 403.8 MB |
| `test_v2` (24) | `v040_hybrid` | 0.4423 | 0.1066 | **58** | `0.1825 / 0.1305` | 14.73 dB | 0.6198 | 11.114 | 2.912 s | 424.1 MB |
| `test_v2` (24) | `v050_denseANE` | 0.4767 | **0.3026** | 146 | **`0.2583 / 0.2003`** | **15.20 dB** | **0.6651** | **10.386** | **1.513 s** | **287.3 MB** |
| `test_v2` (24) | **`v050_hybrid`** | **0.5203** | 0.2968 | 118 | `0.2396 / 0.1930` | 15.07 dB | 0.6641 | 10.451 | 2.538 s | 405.6 MB |

- **Standalone `dustgone benchmark testdata/generated/eval_v1 --json` (default CLI):** `18/18` samples, `meanObjectPrecision = 0.6088`, `meanObjectRecall = 0.3542` (`meanHairRecall = 0.6500`, `meanDustRecall = 0.2571`), `meanPixelF1 = 0.2319`, `meanPSNR16Bit = 11.13 dB`, `meanSSIMLocal = 0.4730`, `allBitDepthMatch = true`, `allICCMatch = true`, `totalOutsideMaskDiffs = 0`, total elapsed **`35.58 s`**, peak footprint **`674.25 MB`**.
- *(Historical `v0.3.0` reference under `v0.4.0` Auto-Zones harness: `eval_v1` `ObjP=0.7808 / ObjR=0.2405`, `test_v2` `ObjP=0.3478 / ObjR=0.1729`.)*

### 3C. Anonymized Studio Real-Photo Macro Benchmarks (`real_fdm_dev` & `real_fdm_holdout`)

Evaluated with default `--auto-subject` on anonymized 16-bit studio macro TIFFs showing 3D-printed FDM housings with passive reflective LCD panels on natural wood tabletops (`outside_mask_diffs = 0` across every frame):

#### Studio Macro Dev Set (`real_fdm_dev`, 5 x 16-bit TIFFs)

| Runner | Mean Time / Img | Peak RSS | Mean Mask % | Detected Candidates | Changed px | Wood BG FP px (heur.) | LCD Digit FP px (heur.) | Subject px (est.) | Outside-Mask Diffs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v030_hybrid` *(v0.4.0 ref)* | 4.412 s | 1,023.1 MB | 0.0241% | — | — | **0** | **344** | 19,396 | **0** |
| `v040_hybrid` | 4.785 s | 1,030.2 MB | 0.0059% | — | 4,851 | **0** | 564 | 4,287 | **0** |
| `v050_denseANE` | **2.836 s** | **755.8 MB** | 0.0155% | 92 | 12,684 | 748 | 898 | 11,038 | **0** |
| **`v050_hybrid` (default)** | 4.518 s | 995.3 MB | 0.0211% | 90 | **17,326** | 811 | 1,350 | **15,165** | **0** |

#### Unseen Held-Out Studio Macro Set (`real_fdm_holdout`, 4 x 16-bit TIFFs)

| Runner | Mean Time / Img | Peak RSS | Mean Mask % | Detected Candidates | Changed px | Wood BG FP px (heur.) | LCD Digit FP px (heur.) | Subject px (est.) | Outside-Mask Diffs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v030_hybrid` *(v0.4.0 ref)* | 4.144 s | 879.0 MB | 0.0064% | — | — | 3,267 | **307** | 617 | **0** |
| `v040_hybrid` | 4.383 s | 916.0 MB | 0.0045% | — | 2,958 | **128** | 1,164 | 1,666 | **0** |
| `v050_denseANE` | **2.594 s** | **694.3 MB** | 0.0263% | 72 | 17,242 | 7,527 | 1,326 | **8,389** | **0** |
| **`v050_hybrid` (default)** | 4.090 s | 923.5 MB | 0.0287% | 66 | **18,863** | 10,575 | 1,987 | 6,301 | **0** |

- **Passive Reflective LCD Digit Protection:** Lowering the passive LCD background luminance floor to `0.14` and protecting nearby `>= 2 px` symbols (decimal points, `%` slashes, degree marks) cut `v050_hybrid` LCD digit FPs by **`64.1%`** vs Round 4 (`3,759 → 1,350 px`) and preserved all real LCD numerals (`22.5`, `34%`, `22.4`) intact while increasing subject dust/lint cleanup **`3.54×`** on dev (`4,287 → 15,165 px`) and **`3.78×`** on holdout (`1,666 → 6,301 px`).
- **Honest Edge Case (Out-of-Focus Backplate / Cutout / Vent-Hole Regions):** On `3` of `4` unseen holdout frames, `v050_hybrid` achieved **`0`–`597 px`** wood FP (`0 px` on two frames, `0` FDM ridge FPs); however, on `1` holdout frame containing a circular warm wood tabletop cutout and out-of-focus bokeh circles outside the dark housing perimeter, Apple Vision `SubjectIsolator` included that upper tabletop region inside the foreground mask, contributing `9,978 px` of the `10,575 px` wood FP heuristic. Scale-gating dual-scale context defect lift (`ctxScale >= 0.35`) eliminated `11.7×`-downsampled pseudo-dust on interior structural cutouts/vent holes at 24 MP, while exterior background regions inside the Vision mask can still be excluded explicitly via `Protect Brush` (`P`) or `autoMaterial`.

### 3D. Real Public Web Dirty Macro Slice (`real_web_dirty`, 20 Photos)

Evaluated across `20` real dirty web macro photographs (scratches, electronics, keyboards, glass/vinyl, hair/lint, lens):

| Runner | Mean Time / Img | Peak RSS | Mean Mask % | Detected Candidates | Changed px | Wood BG FP px (heur.) | Digit FP px (heur.) | Subject px (est.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v040_hybrid` | 4.646 s | 1,071.5 MB | 0.5387% | — | 324,117 | 69,841 | 3,192 | 251,084 |
| **`v050_denseANE`** | **2.489 s** | **872.8 MB** | 0.0533% | 228 | 21,385 | **1,598** (`-97.7%`) | **1,676** | 18,111 |
| **`v050_hybrid`** | 4.645 s | 1,078.7 MB | 0.0627% | 195 | 25,259 | **2,011** (`-97.1%`) | 2,447 | 20,801 |

*(Note: On lossy 8-bit JPEG inputs re-encoded to PNG during harness evaluation, Pillow-vs-CoreGraphics JPEG IDCT `±1/255` and chroma subsampling rounding are separated from mask edits in `benchmark_v5.py`; lossless 16-bit TIFF outputs maintain `outside_mask_diffs = 0`.)*

---

## 4. Resolution Scaling Benchmarks (`12–60 MP` 16-Bit TIFFs, Throttled Serial)

Measured **serially** (`1` process at a time) under `nice -n 15 /usr/bin/time -l` with `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2` using `build/Release/DustGone.app/Contents/Helpers/dustgone` (`--backend hybrid --auto-subject --auto-zones`) on synthetic 16-bit product test TIFFs under `/tmp/dg_perf/`:

| Resolution | Dimensions | Profile | Analyze (s) | Cold Clean (s) | Warm Median (s) | Max Elapsed (s) | Restore-Only Median (s) | Peak RSS (`time -l`) | Peak `phys_footprint` | Outside-Mask Diffs |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **12 MP** | `4242x2828` | `brushedMetal` | 6.34 s | 7.19 s | **7.14 s** | 7.19 s | 0.1248 s | **1,654.78 MB** | 1,723.44 MB | **0** |
| **24 MP** | `6000x4000` | `fdmPrint` | 11.40 s | 13.25 s | **12.52 s** | 13.25 s | 0.0247 s | **2,034.34 MB** | 2,103.24 MB | **0** |
| **45 MP** | `8256x5504` | `metal` | 18.80 s | 21.57 s | **21.25 s** | 21.57 s | 0.2711 s | **2,534.47 MB** | 2,603.52 MB | **0** |
| **60 MP** | `9504x6336` | `mattePlastic` | 26.06 s | 29.65 s | **28.78 s** | 29.65 s | 0.2032 s | **2,735.02 MB** | 2,804.46 MB | **0** |

- **24 MP Budget:** Despite upgrading `DustSegANE` from a tiny custom U-Net (`v0.4.0`) to a full `ResNet34-UNet + 512x512 Detail Stem` (`98.6%` ANE), `24 MP` warm median stays at **`12.52 s`** (under the `15 s` interactive studio budget) with `0` outside-mask pixel differences across all four resolutions.

---

## 5. Batch Throughput Benchmarks (`10 / 20 / 50` x `12 MP` 16-Bit TIFFs)

Measured **serially** under `nice -n 15 /usr/bin/time -l` (`OMP=2`, `MKL=2`, `VECLIB=2`) via `dustgone batch` on `12 MP` (`4242x2828`) 16-bit TIFFs (`mattePlastic`, `--mode automatic --backend hybrid --auto-subject --auto-zones --format tiff-lzw --json`):

| Batch Size | Input Frame | Completed / Failed | Batch Elapsed (s) | Wall (`time -l`) | Sec / Image | `BatchSummary` Peak | Process Peak Footprint | Peak RSS (`time -l`) | Lingering Processes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | `12 MP` (`4242x2828`) | **`10 / 0`** | 31.538 s | 31.57 s | 3.154 s | 2,987.75 MB | 4,591.66 MB | 4,339.12 MB | **0** |
| **20** | `12 MP` (`4242x2828`) | **`20 / 0`** | 59.916 s | 59.94 s | 2.996 s | 3,266.44 MB | 4,633.38 MB | 4,567.78 MB | **0** |
| **50** | `12 MP` (`4242x2828`) | **`50 / 0`** | 147.969 s | 148.01 s | **2.959 s** | 3,660.75 MB | 4,654.29 MB | 4,712.28 MB | **0** |

- Bit-exact outside-mask invariance on `12 MP` (`clean --mask-out` check): `3,024` changed pixels, **`0` outside-mask differences**.

---

## 6. Memory Leaks, Dirty-Rect Preview & Live `NSWindow` GUI Proof

### `/usr/bin/leaks --atExit` (24 MP `.hybrid` + Auto-Zones)

Command: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 nice -n 15 /usr/bin/leaks --atExit -- build/Release/DustGone.app/Contents/Helpers/dustgone clean /tmp/dg_perf/perf_24MP_6000x4000/dirty_input.tiff -o /tmp/dg_perf/leaks_out.tiff --profile fdmPrint`
- `Process 39017: 110464 nodes malloced for 20326 KB`
- **`Process 39017: 0 leaks for 0 total leaked bytes.`**
- Physical footprint: `1.2G` (`2.0G` peak).

### Incremental Dirty-Rect Preview (`3840x2560`, `RetouchSession.updateDisplayPreview(in:)`)

Verified via `V050AccuracyAndReliabilityTests/testCachedDirtyRectPreviewMatchesFullBufferBitForBitUnder30Ms` (`nice -n 15 swift test --parallel --num-workers 2`):
- **Measured Dirty-Rect Preview Latency:** **`0.21 ms`** (`0.58 ms` in Round 1 QA) on a `3840x2560` (`10 MP`) 16-bit buffer after localized Spot Heal edit — **`50×–140×` faster than the `< 30 ms` target**, matching a full-buffer preview rebuild **bit-for-bit** (`RGBA8`), including undo/redo.

### Live `1440x900` `NSWindow` GUI Functional & Hit-Test Proof (`DustGone.app --gui-functional-test`)

Verified on standalone Release `build/Release/DustGone.app` running on macOS `27.2.1` (`26B131`):
- **`passed: true`** in **`28.16 s`** (`failureReasons: []`)
- **macOS 27.2.1 Inspector & Canvas Stability:**
  - `idleUpdateNSViewCount: 0` (eliminated idle SwiftUI/AppKit `updateNSView` rebuild storm; target `<= 2` in 500 ms idle)
  - `inspectorHitTestControlsCount: 17` (`17 / 17` visible trailing `.inspector` controls reachable by `NSView.hitTest(_:)`)
  - `inspectorPopUpCount: 3`, `inspectorButtonClickCount: 6`, `inspectorLiveInteractionVerified: true` (live `NSPopUpButton` menu actions, `performClick`, and real `NSEvent` mouseDown/mouseUp toggle clicks mutated `AppViewModel`)
  - `debounceCancelNotStuckVerified: true`, `canvasClipsToBoundsVerified: true`, `inspectorStateVerified: true`
- **ANE, Zones, Tools, Export & Integrity:**
  - `dustSegANEAvailable: true`, `dustSegANEActive: true`, `dustSegANEFraction: 0.9859155` (**`98.6%` ANE**)
  - `aneClassifierAvailable: true`, `aneCascadeVerified: true`, `classifierScoreCount: 2`, `semanticClassPresent: true`
  - `selectSubjectZoneCreated: true`, `autoMaterialZoneKinds: ["materialFDM", "materialGlass", "materialPlastic", "protect"]`
  - `autoBrushZoneCreated: true`, `protectBrushZoneCreated: true`, `zoneUndoRedoVerified: true`
  - `detectorBackendsVerified: ["classicalPhysics", "denseANE", "hybrid"]`, `newProfilesVerified: true`, `autoMaterialProfileVerified: true`
  - `defocusDustSensitivityVerified: true`, `sampleDustVerified: true`, `spotCheckPreviewVerified: true`
  - `editStateSaveRestoreVerified: true`, `exportRecipeBatchReplayVerified: true`
  - `haloRefinementToggleVerified: true`, `linearLightToggleVerified: true`, `splitModeVerified: true`, `undoRedoVerified: true`
  - `brushRevisionDelta: 1`, `eraserRevisionDelta: 1`, `spotHealRevisionDelta: 1`, `hairTraceRevisionDelta: 1`
  - `batchCompletedCount: 3`, `batchCancelledVerified: true`
  - `exportOutsideMaskDiffCount: 0`, `exportBitDepthMatch: true`, `exportICCProfileByteMatch: true`, `exportIntegrityPassed: true`

### Code Signing Note

`build/Release/DustGone.app` is signed locally with an **ad-hoc signature** (`codesign --force --deep --sign -`, verified via `codesign --verify --deep --strict`) and is **not** Developer ID signed or Apple-notarized.

---

## 7. `v0.7.0` Restoration Precision & Zero-Neighbor-Damage Benchmarks (`dustgone bench-restore`)

Evaluated deterministically in Release build (`build/Release/DustGone.app/Contents/Helpers/dustgone bench-restore`) on isolated restoration masks (`-1 px` tight masks on `optical_halo_usm`, exact core masks elsewhere) across **8 studio product regimes**: `smooth_16bit_ramp`, `fdm_0deg`, `fdm_35deg`, `fdm_curved`, `near_edge_1px`, `optical_halo_usm`, `curved_hair`, and `real_macro_patches` (CC0 Wikimedia Commons sample cropped + composited specks/hair).

### 7A. Algorithm Comparison (`v0.7.0` Post-Edit vs `v0.6.0` Baseline Adaptive)

| Algorithm / Version | Mean PSNR | Mean SSIM | dE2000 (Mean / P95) | Sharpness Ratio | Seam Jump | Collateral Ratio | TrueClean Collat | TrueClean Ring PSNR | Out Diffs | ms / defect |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.6.0 adaptive` (baseline) | 45.61 dB | 0.9745 | 0.92 / 1.80 | 0.825 | 1.032 | 1.763 | — | — | **0** | 28.58 ms |
| **`v0.7.0 adaptive`** | **46.21 dB** | 0.9736 | **0.90 / 1.75** | 0.707 | 1.140 | **0.248** (`-85.9%`) | **0.027** | **70.85 dB** | **0** | 89.31 ms |
| `v0.7.0 patchTexture` | 46.05 dB | 0.9650 | 0.92 / 2.22 | 0.789 | 1.148 | **0.248** | **0.027** | **70.85 dB** | **0** | 54.31 ms |
| `v0.7.0 frequencySelective` (FSR) | 45.14 dB | **0.9745** | 0.94 / 1.90 | 0.647 | 1.066 | **0.248** | **0.027** | 70.21 dB | **0** | 24.15 ms |
| `v0.7.0 directional` | 43.18 dB | 0.9721 | 0.98 / 1.85 | 0.786 | 1.081 | **0.248** | **0.027** | 69.29 dB | **0** | **23.04 ms** |
| `v0.7.0 telea` | 39.13 dB | 0.9482 | 1.56 / 3.19 | 1.168 | 1.068 | **0.248** | **0.027** | 70.11 dB | **0** | 47.97 ms |
| `v0.7.0 harmonic` | 38.93 dB | 0.9440 | 1.50 / 3.04 | 0.937 | 1.017 | **0.248** | **0.027** | 70.51 dB | **0** | 44.32 ms |
| `v0.7.0 navierStokes` | 34.34 dB | 0.8611 | 2.30 / 4.78 | 0.334 | 0.763 | **0.248** | **0.027** | 68.81 dB | **0** | 21.62 ms |

*(Note: `v0.6.0 harmonic` originally measured `38.60 dB` before fixing blind `1.12×` unsharp overshoot and Biharmonic `1 px` ring bowls, which improved smooth ramps `40.32 → 48.97 dB` and halos `41.83 → 50.66 dB`.)*

### 7B. Per-Regime Breakdown (`adaptive`: `v0.6.0` → `v0.7.0`)

| Regime | `v0.6.0` PSNR → `v0.7.0` PSNR | `v0.6.0` SSIM → `v0.7.0` SSIM | `v0.6.0` Collat → `v0.7.0` Collat | TrueClean Collat (`v0.7.0`) | TrueClean Ring PSNR (`v0.7.0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `smooth_16bit_ramp` | `63.05 → 60.73 dB` | `0.9997 → 0.9987` | **`6.093 → 0.893`** | **0.000** | **70.80 dB** |
| `fdm_0deg` | `43.78 → 40.05 dB` | `0.9846 → 0.9754` | **`1.022 → 0.053`** | **0.000** | **73.02 dB** |
| `fdm_35deg` | `42.65 → 38.66 dB` | `0.9811 → 0.9750` | **`0.950 → 0.064`** | **0.000** | **76.25 dB** |
| `fdm_curved` | `35.94 → 39.21 dB` (`+3.27`) | `0.9617 → 0.9756` | **`0.772 → 0.027`** | **0.000** | **76.89 dB** |
| `near_edge_1px` | `32.75 → 34.36 dB` (`+1.61`) | `0.9035 → 0.8838` | **`0.281 → 0.018`** | **0.000** | **75.59 dB** |
| `optical_halo_usm` | `57.25 → 57.85 dB` (`+0.60`) | `0.9987 → 0.9986` | **`0.850 → 0.235`** | **0.000** | **67.38 dB** |
| `curved_hair` | `41.80 → 50.24 dB` (`+8.44`) | `0.9710 → 0.9853` | **`1.082 → 0.138`** | **0.018** | **70.81 dB** |
| `real_macro_patches` | `47.63 → 48.60 dB` (`+0.97`) | `0.9956 → 0.9964` | **`3.056 → 0.556`** | 0.196 | 56.07 dB |

### 7C. Fresh `v0.7.0` Release Verification (`M2 Pro`, `16 GB`, macOS `27.2.1`)

- **Release Bundle & `MLComputePlan` (`dustgone doctor`):** `build/Release/DustGone.app` (**`230 MB`**), `codesign --verify --deep --strict` pass, `DustSegANE`: **`637/684` ops (`93.1%`) on ANE** (`47` GPU, **`0` CPU**).
- **24 MP (`6000×4000`, `fdmPrint`, `.hybrid`) & 60 MP (`9504×6336`, `mattePlastic`, `.hybrid`) 16-bit TIFF Clean (`/usr/bin/time -l`, background-throttled):**
  - **24 MP:** `maximum resident set size` **`1,740.1 MB`** (`1,824,620,544 B`), `peak memory footprint` **`2,164.0 MB`**, restore pass **`1.81 s`** (`115` defects).
  - **60 MP:** `maximum resident set size` **`2,080.8 MB`** (`2,181,824,512 B`), `peak memory footprint` **`2,383.4 MB`**, restore pass **`0.91 s`** (`25–26` defects).
- **Memory Leaks (`/usr/bin/leaks --atExit` on 24 MP Release `dustgone clean`):** **`0 leaks for 0 total leaked bytes`** (`133,647` nodes, `1.2G` phys footprint, `2.1G` peak).
- **Live GUI Verification & Full Test Suite:** `--gui-functional-test` (`idleUpdateNSViewCount=0`, `hitTested=23/24`, `errors=[]`) and `--verify-windowgroup-inspector` (`passed=true`, `hitTested=23`, `errors=[]`); **`60/60`** Swift unit/integration tests pass (`0` failures).
