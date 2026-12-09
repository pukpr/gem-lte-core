# Section 8: Global SST from 89 Kaplan Quads on One Frozen Cross-Basin Manifold

*Continues [Atlantic Fast Variability (AMO + TNA) on the Shared ENSO `MEEUS_MAIN` Manifold](https://gist.github.com/pukpr/22e64737ed4fa6074a6e85c7e592f90c) (Sections 1-6). Section 7, summarized below, sets up the manifold used here.*

## Summary

1. **One manifold, 89 quads.** The 8-leg cross-basin manifold (Section 6, with the tied Bessel correction of Section 7) is **frozen**. Each 20° Kaplan SST quad is fitted on its own: only its wavenumber `k1`, lagged-response `IR`, tied-Bessel amplitudes and linear LTE regression are free. The 89 quad models are then **prorated by ocean area** into a global SST.
2. **Fast band (< 5 yr): blind holdout r = +0.43** (2000-2023) against the Kaplan global mean, versus **+0.35** for an ENSO-only control. Holdout r is positive for 84 of the 89 quads.
3. **The quad lags relative to NINO3.4 form a coherent pattern.** They were chosen from 1882-2000 data only, with no physical constraint. The tropical Atlantic lags by 4-9 months, the Indian Ocean by 2-8 months,, and parts of the western Pacific lead. This is the pattern the separate basin fits needed in Sections 1-6.
4. **Raw SST: holdout r = +0.57, but detrended only +0.33 (p = 0.11).** A per-quad linear trend plus the fast band does not capture the slow band. Post-2000 warming is under-predicted by about 0.3 °C, and the 1900-1920 cool period is missed. The slow band still needs its own mechanism, as Section 6 noted.

## 7. The manifold: tied Bessel correction on the 8-leg fit (recap)

Section 6's 8-leg fit used `besk = 0`. Adding the Bessel term needed two fixes:

- **`bg` changes meaning.** With `besk = impA = impB = 0`, `bg` is an additive DC term in the impulse-gated forcing (0.851 here). As soon as any Bessel term is non-zero, that DC term is dropped and `bg` becomes the Bessel scale `K_eff = besk·(1−bg)`. Even `impA = 0.001` dropped the starting fit from 0.575 to 0.149. **Fix:** hold the DC term with `IMPULSE_BG = 0.851` and set `bg = 0`. With that, `imp → 0` reproduces the baseline exactly.
- **`besk` must equal the last NM factor.** A free `besk` drifted to between 2.0 and 3.1 across legs. The refine estimates its Jacobian by finite differences, so perturbing `ltep` did not move a separate `besk`. The new `BESK_TIE=TRUE` flag ties the Bessel wavenumber to `ltep(NM)`. `besk` is then not a free parameter, and for NM=1 `bg` no longer scales it.

| 8-leg case (Section 6 legs and shifts) | Train | Holdout | HP holdout | Bessel `K_eff` | Free Bessel params/leg |
| :-- | :-: | :-: | :-: | :-: | :-: |
| `besk = 0` (Section 6, `X8_HP_IR6`) | `+0.574` | `+0.330` | `+0.371` | none | 0 |
| Per-leg, `besk` free | `+0.585` | `+0.345` | `+0.422` | 2.02-3.10 | 5 |
| **Per-leg, `BESK_TIE` (`X8B3_LEG_TIE`)** | `+0.586` | **`+0.375`** | **`+0.421`** | 2.566-2.603 | 3 |

Tying `besk` fixes NINO1+2, the one leg that got worse with `besk` free (holdout `+0.308 → +0.362`). It raises NINO3.4 to `+0.490` and keeps the Atlantic and Indian gains (AMO `+0.364`, TNA `+0.377`, IODE `+0.303`, IODW `+0.308`). It does so with fewer free parameters. A single Bessel term shared by all legs (`LEG_P NONE`) gave no net gain, because it trades the Atlantic against the Pacific. **`X8B3_LEG_TIE` is the manifold frozen below.**

## 8. Global SST reconstruction

### Setup

- **Quads:** 89 boxes, each 20° × 20°, built from `sst.mean.anom.nc` (Kaplan, 1880-2023). Each quad is the cos-latitude-weighted mean of its valid cells. Together they cover **97.8 %** of Kaplan ocean area, and their area-weighted mean tracks the full global mean with r = 0.9999.
- **Frozen manifold:** `REFINE_FREEZE_MANIFOLD=TRUE` skips the LPAP and Meeus blocks, so `lpap` and `meeus_c` stay byte-identical to `X8B3_LEG_TIE`. Each quad is seeded from the NINO3.4 leg. As a check, a single-leg rerun of the NINO3.4 leg reproduces the 8-leg model output exactly (max difference 0.0).
- **Per-quad lag:** each quad is shifted by the lag, from −3 to +9 months, that maximizes \|r\| of its 60-month high-passed series against NINO3.4 over 1882-2000. If the peak \|r\| is below 0.15, the lag is 0.
- **Two modes:**
  - **HP:** quads high-passed (60-month moving-average residual). The training span is filtered on its own, so no training value sees post-2000 data.
  - **RAW:** quads unfiltered, with `TREND=TRUE`.
- **Train / holdout:** train 1882-2000; blind holdout 2000-2023.
- **Pro-rating:** the global series is the area-weighted sum of the quad models. Only months where every quad has a value are used.
- **ENSO-only control:** the 8-leg NINO3.4 model output by itself, scaled by regression onto the same global target over 1882-2000.

### Global result

![Global SST reconstruction: fast band, fast-band holdout, raw](https://raw.githubusercontent.com/pukpr/gem-lte-core/744ae83/experiments/Dec2026/kaplan89_x8_manifold/kaplan89_x8_global_sst.png)

| Target: Kaplan global SST | Train r | Holdout r | Detrended holdout r | N_eff | p (holdout, detrended) | Model/obs spread (holdout) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| **HP: 89-quad reconstruction** | `+0.693` | **`+0.433`** | `+0.435` | 26.9 | 0.016 | 0.42 |
| HP: ENSO-only control | `+0.565` | `+0.350` | `+0.351` | 48.3 | 0.011 | 0.46 |
| **RAW: 89-quad reconstruction** | `+0.794` | `+0.574` | `+0.334` | 22.1 | 0.11 | 0.36 |
| RAW: ENSO-only control | `+0.520` | `+0.267` | `+0.259` | 43.9 | 0.08 | 0.48 |
| RAW reconstruction, fast band only | | `+0.466` | | | | |

N_eff and p allow for the lag-1 autocorrelation of both series. Against the prorated quad observations instead of the full global mean, every number agrees to within 0.01.

### Per-quad skill and lags

![Per-quad fast-band holdout and training r, with lag vs NINO3.4](https://raw.githubusercontent.com/pukpr/gem-lte-core/744ae83/experiments/Dec2026/kaplan89_x8_manifold/kaplan89_x8_quad_map.png)

| Region (HP mode) | Quads | Area share | Train r (area-wtd) | HP holdout r (area-wtd) | Median lag | Fitted `k1` |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| Equatorial Pacific (±10°) | 8 | 0.13 | `+0.586` | `+0.420` | 0 mo | 2.577-2.586 |
| Indian | 18 | 0.21 | `+0.405` | `+0.333` | +3 mo | 2.580-2.647 |
| Atlantic | 27 | 0.27 | `+0.313` | `+0.268` | 0 mo (tropical: mostly +4..+9) | 2.498-2.653 |
| Extratropical Pacific / other | 34 | 0.38 | `+0.333` | `+0.246` | 0 mo | 2.522-2.677 |
| Southern Ocean (60°S) | 2 | 0.01 | `+0.401` | `+0.381` | +2 mo | 2.592-2.617 |

Across all quads: mean holdout r `+0.260` (raw) and `+0.285` (HP); 84 of 89 quads positive on HP holdout. Every fitted `k1` lies within 2.50-2.68 of the manifold's 2.567, and the Bessel amplitudes stay small (median 0.007). The 5 weakest quads are all near zero, between −0.08 and −0.01. Two are in the SE Indian / Australian Southern Ocean (`kS040_E130`, `kS040_E150`), and the others are the Gulf of Mexico / East Pacific edge (`kN020_W090`), the Norwegian Sea (`kN060_E010`) and the Iberian margin (`kN040_W010`).

### Analysis

- **Pro-rating adds skill over ENSO alone.** The ENSO-only control is the 8-leg NINO3.4 model by itself, scaled by regression. Fitting the frozen manifold quad by quad, with each quad's own lag and response, raises holdout r from `+0.35` to `+0.43` and training r from `+0.57` to `+0.69`. The likely source is the Indian and tropical Atlantic quads, which respond months after NINO3.4: a single scaled ENSO index cannot capture those delayed responses, while the per-quad lags can. This attribution has not been tested by removing regions. With about 27 independent holdout samples, though, the holdout difference alone is not statistically significant. The training gain is.
- **The lags form a coherent pattern without being constrained.** The quads choose their own lags. The resulting map has a physical structure: Atlantic and Indian quads respond after ENSO, and the equatorial Pacific is in phase. Sections 1-6 imposed these lags by hand (`+5/+6` for TNA/AMO, `+2/+6` for IODW/IODE). Here they fall out of a per-quad search over 1882-2000.
- **One basis fits the whole ocean.** All 89 fitted `k1` stay within ±4 % of the manifold value, and the Bessel amplitudes stay small. Nothing in the fits requires a second manifold for any basin. Only the per-quad response (lag, regression weights, small `k1` adjustment) varies.
- **Amplitude.** The reconstruction's spread is 0.42 of the observed spread, about what a calibrated predictor with r ≈ 0.43 should have. What it visibly misses is the depth of the La Niña cold dips in the global mean (2008, 2011-12, 2018). The positive El Niño excursions, 2009-10 and 2015-16, are tracked better.
- **The slow band is still open.** RAW mode reaches holdout r = +0.57, but mostly from the trend: detrended it is +0.33, not significant. The per-quad linear trends, trained to 2000, under-predict post-2000 warming. Pre-1920, the reconstruction is too warm. Section 6's hypothesis holds: the slow band must come from a separate mechanism on top of the fast manifold.

### Caveats

- **Single runs.** Every number is from one optimization per case. Differences of a few hundredths are not significant.
- **Few independent samples.** The 2000-2023 holdout has only about 22-27 effective independent samples at the global level.
- **Seed.** All quads start from the NINO3.4 leg. Seeding from the AMO leg, or trying several seeds, might help the weak high-latitude Atlantic and Southern Ocean quads.
- **Earlier quad files.** The quad series in `Oct2026_quad5_besk/_global_sst/extrap1880` are zero before 1950. Sweeps that trained on them from 1880 (`kaplan89_meeus_r3` `SWEEP_A`/`SWEEP_B`) should be checked. Here the quads are rebuilt from the Kaplan netCDF.

## How to run

All paths are relative to the root of [`gem-lte-core`](https://github.com/pukpr/gem-lte-core), branch `qbo9-forecast`, commit [`744ae83`](https://github.com/pukpr/gem-lte-core/commit/744ae83). Requirements: GNAT with `gprbuild` and gnatcoll, plus Python 3 with numpy, matplotlib and netCDF4.

### 1. Build `enso_opt`

```bash
gprbuild -P lte.gpr -XOS=linux enso_opt.adb      # writes experiments/Feb2026/enso_opt
```

Run directories symlink `lt.exe` to this binary. The two new flags are off by default:

| Env flag | Effect |
| :-- | :-- |
| `BESK_TIE=TRUE` | Bessel wavenumber = `ltep(NM)` in refine and scoring; `besk` not freed; no `bg` scale on `K_eff` for NM=1 |
| `REFINE_FREEZE_MANIFOLD=TRUE` | Refine rounds skip the LPAP/Meeus blocks; only per-leg Block B (`ltep`, `IR`, Bessel `imp`) is fitted. Use with `REFINE_HOMOTOPY=FALSE` and `REFINE_HARM_SCREEN=FALSE` |
| `IMPULSE_BG=<value>` | (existing) holds the impulse DC term; set it to the old `bg` when switching a `besk = 0` fit to Bessel |

### 2. Kaplan reconstruction (uses the committed manifold)

The frozen manifold `experiments/Dec2026/atl3_fast_hp/runs_x8b2/X8B3_LEG_TIE` is committed (parameters, `resp` files and leg inputs), so this step runs as-is:

```bash
cd experiments/Dec2026/kaplan89_x8_manifold
python3 run_kaplan89_x8.py                 # HP and RAW, 89 quads each; ~8 min per mode on 14 workers
python3 plot_kaplan89_x8.py                # kaplan89_x8_global_sst.png, kaplan89_x8_quad_map.png
```

Options:
- `--modes HP` or `--modes RAW` runs one mode only.
- `--workers N` sets the process pool size.
- `--only kN000_W130,kN040_W030` runs a quick test on a few quads.
- `--eval-only` re-scores the existing `runs_HP/` and `runs_RAW/` without refitting.

**Note:** a single-mode run rewrites `kaplan89_x8_results.json` with that mode only. To rebuild the combined file, finish with `--modes HP,RAW --eval-only`.

Outputs:
- `kaplan89_x8_results.json`: per-quad and global metrics.
- `quad_lags.json`: per-quad lag and peak r.
- `global_HP.csv` and `global_RAW.csv`: monthly reconstruction, prorated observations and Kaplan global mean.
- `runs_{HP,RAW}/<quad>/`: one run directory per quad (not committed).

### 3. (Optional) Regenerate the manifold from scratch

```bash
cd experiments/Dec2026/atl3_fast_hp
PYTHONPATH=../ninox_quadrature python3 run_x8.py                  # Section 6 fits -> runs_x8/X8_HP_IR6 (besk = 0)
PYTHONPATH=../ninox_quadrature python3 run_x8_bessel2.py          # Section 7 untied cases + controls -> x8_bessel2_results.json
PYTHONPATH=../ninox_quadrature python3 run_x8_bessel2.py --tie    # tied cases -> runs_x8b2/X8B3_LEG_TIE, x8_bessel_tie_results.json
```

`run_x8_bessel2.py` warm-starts from `runs_x8/X8_HP_IR6`, sets `IMPULSE_BG` to its `bg` and `bg = 0`, and seeds `besk = k1` with `impA = impB = 0.002`. The `--tie` run **overwrites** the committed `X8B3_LEG_TIE`. Each case takes about 2-3 minutes.

### Files

- Kaplan step: [`run_kaplan89_x8.py`](https://github.com/pukpr/gem-lte-core/blob/744ae83/experiments/Dec2026/kaplan89_x8_manifold/run_kaplan89_x8.py), [`plot_kaplan89_x8.py`](https://github.com/pukpr/gem-lte-core/blob/744ae83/experiments/Dec2026/kaplan89_x8_manifold/plot_kaplan89_x8.py), [`kaplan89_x8_results.json`](https://github.com/pukpr/gem-lte-core/blob/744ae83/experiments/Dec2026/kaplan89_x8_manifold/kaplan89_x8_results.json), [`quad_names.txt`](https://github.com/pukpr/gem-lte-core/blob/744ae83/experiments/Dec2026/kaplan89_x8_manifold/quad_names.txt)
- Bessel step (Section 7): [`run_x8_bessel2.py`](https://github.com/pukpr/gem-lte-core/blob/744ae83/experiments/Dec2026/atl3_fast_hp/run_x8_bessel2.py), [`x8_bessel_tie_results.json`](https://github.com/pukpr/gem-lte-core/blob/744ae83/experiments/Dec2026/atl3_fast_hp/x8_bessel_tie_results.json), [`x8_bessel2_results.json`](https://github.com/pukpr/gem-lte-core/blob/744ae83/experiments/Dec2026/atl3_fast_hp/x8_bessel2_results.json)
- `enso_opt` changes: [`src/gem-lte-primitives-refine.adb`](https://github.com/pukpr/gem-lte-core/blob/744ae83/src/gem-lte-primitives-refine.adb), [`src/gem-lte-primitives-solution.adb`](https://github.com/pukpr/gem-lte-core/blob/744ae83/src/gem-lte-primitives-solution.adb) (commit [`c2de6b6`](https://github.com/pukpr/gem-lte-core/commit/c2de6b6))
