# Atlantic Fast Variability (AMO + TNA) on the Shared ENSO `MEEUS_MAIN` Manifold: High-Pass Training + ENSO-Lag Alignment

*Companion to [Why IODW Fits Rapid Excursions Better Than IODE](https://gist.github.com/pukpr/4dc205ed392964d3452f8bf95c15969c). Same machinery, applied to the Atlantic.*

## Summary

The IODE/IODW study showed that fast (`< 5 yr`) variability fits when each leg is placed at its physical lag relative to ENSO. The same recipe, applied to the Atlantic indices, works for **AMO and TNA** but not **TSA**:

1. **AMO and TNA are delayed ENSO responders.** High-pass (`< 5 yr`) correlation with NINO3.4 peaks at **`+6 mo` (AMO `+0.397`)** and **`+5 mo` (TNA `+0.466`)**, versus only `+0.13` / `+0.27` at lag 0. TSA is barely ENSO-coupled (`+0.11` at lag 0, peak `-0.27` at `-9 mo`).
2. **Fitting raw data does not work for fast variability.** The multidecadal swing dominates training: raw fits train at `+0.56..+0.59` but have **no holdout skill** (`-0.035..+0.046`).
3. **Training directly on the 60-month high-passed series, with the ENSO-lag shifts (AMO `+6`, TNA `+5` mo), is what generalizes.** On the 3-leg `AMO + TNA + TSA` fit, mean high-pass holdout goes from `-0.073` (no shifts) to `+0.210` (shifted); AMO and TNA reach `+0.26..+0.28`, while TSA stays near zero (`+0.05`).
4. **Dropping TSA improves the shared manifold fit**: the 2-leg `AMO + TNA` fit reaches **holdout `+0.295` (AMO) / `+0.266` (TNA)**, mean high-pass holdout `+0.322`.

Setup (all runs): shared pre-Bessel `MEEUS_MAIN` manifold, `NM = 1, H = [7]`, `besk = 0`, no ocean-memory integrator (`ma ≈ 0`), `TREND = TRUE`, full monthly resolution, `REFINE_MEEUS` + `REFINE_HOMOTOPY` (`lam = 0.05`), free per-leg `IR`. Train `1882-2000`, blind holdout `2000-2022`.

## 1. Observed lag relative to NINO3.4 (high-pass `< 5 yr`, 1882-2022)

| Index | r at lag 0 | Peak r (lag) |
| :-- | :-: | :-: |
| AMO | `+0.130` | `+0.397` (`+6 mo`) |
| TNA | `+0.272` | `+0.466` (`+5 mo`) |
| TSA | `+0.110` | `-0.267` (`-9 mo`) |

## 2. 2-leg stacked fit (AMO + TNA) with the shared manifold

![2-leg Atlantic fast fit, AMO + TNA, with shared manifold](https://raw.githubusercontent.com/pukpr/gem-lte-core/5aca5c5/experiments/Dec2026/atl3_fast_hp/atl2_fast_stacked_with_manifold.png)

| Leg | Shift | `IR` | Train | Holdout | Full | Seasonal HP (DJF / MAM / JJA / SON) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-- |
| AMO | `+6 mo` | `-0.323` | `+0.481` | `+0.295` | `+0.448` | `0.478 / 0.598 / 0.515 / 0.331` |
| TNA | `+5 mo` | `-0.288` | `+0.477` | `+0.266` | `+0.437` | `0.459 / 0.606 / 0.544 / 0.266` |

Skill peaks in MAM/JJA, consistent with the lagged Atlantic response to boreal-winter ENSO. The model captures timing better than amplitude: the observed spikes are under-fitted.

## 3. 3-leg comparison (AMO + TNA + TSA), mean over legs

| Case | Train | Holdout | HP train | HP holdout |
| :-- | :-: | :-: | :-: | :-: |
| Raw data, `IR_LAG=12`, no shifts | `+0.564` | `+0.020` | `+0.290` | `-0.016` |
| Raw data, `IR_LAG=6`, no shifts | `+0.593` | `-0.035` | `+0.357` | `-0.035` |
| Raw data, `IR_LAG=6`, shifts `+6/+5/0` | `+0.583` | `-0.025` | `+0.344` | `+0.012` |
| Raw data, `IR_LAG=12`, shifts `+6/+5/0` | `+0.577` | `+0.046` | `+0.328` | `+0.100` |
| High-pass trained, `IR_LAG=6`, no shifts | `+0.379` | `-0.054` | `+0.421` | `-0.073` |
| **High-pass trained, `IR_LAG=6`, shifts `+6/+5/0`** | `+0.396` | **`+0.197`** | `+0.443` | **`+0.210`** |

For the high-pass trained rows, the training and holdout columns are against high-passed data, so compare the HP columns.

## 4. 2-leg `IR_LAG` sensitivity (AMO + TNA, high-pass trained, shifts `+6/+5`)

| `IR_LAG` | Train | Holdout | HP holdout |
| :-: | :-: | :-: | :-: |
| 3 | `+0.494` | `+0.294` | `+0.335` |
| 6 | `+0.479` | `+0.281` | `+0.322` |
| 12 | `+0.470` | `+0.283` | `+0.327` |

`IR_LAG` barely matters here (single runs; differences are within noise). The raw-data 2-leg control (`IR_LAG=12`) has holdout `-0.009`.

## 5. Companion ENSO context: NINOx lag/IR/`IR_SIDE`

The Pacific NINO regions are in-phase with NINO3.4, not in quadrature like IODE; only 1-2 month east-west offsets help.

![NINO3.4 vs NINOx lag, IR and shift diagnostic](https://raw.githubusercontent.com/pukpr/gem-lte-core/5aca5c5/experiments/Dec2026/ninox_quadrature/ninox_quadrature_diagnostic.png)

![4-leg NINOx stacked fit with shared manifold](https://raw.githubusercontent.com/pukpr/gem-lte-core/5aca5c5/experiments/Dec2026/ninox_quadrature/ninox4_stacked_with_manifold.png)

Using shifts `+2/0/-1/-2 mo` (NINO4/3.4/3/1+2) with `IR_LAG=6` gives mean 4-leg holdout `+0.383` (baseline `+0.360`); NINO1+2 gains most (`+0.282 -> +0.331`). One-sided `IR_SIDE=-1` (La Nina side only) adds a little on top (`+0.394`, NINO1+2 `+0.360`); `IR_SIDE=+1` does not help.

## Caveats

- Every number is from a single optimization run per case; differences of a few hundredths are not significant.
- The high-pass trained fits target only the fast band; they do not model the multidecadal AMO.
- TSA is not an ENSO-driven fast signal here and is excluded from the final fit.

## Reproducibility (`gem-lte-core`, branch `qbo9-forecast`, commit `5aca5c5`)

- [`run_atl3_fast.py`](https://github.com/pukpr/gem-lte-core/blob/5aca5c5/experiments/Dec2026/atl3_fast_hp/run_atl3_fast.py), [`run_atl2_fast.py`](https://github.com/pukpr/gem-lte-core/blob/5aca5c5/experiments/Dec2026/atl3_fast_hp/run_atl2_fast.py), [`plot_atl2_stacked.py`](https://github.com/pukpr/gem-lte-core/blob/5aca5c5/experiments/Dec2026/atl3_fast_hp/plot_atl2_stacked.py)
- [`run_ninox_quadrature.py`](https://github.com/pukpr/gem-lte-core/blob/5aca5c5/experiments/Dec2026/ninox_quadrature/run_ninox_quadrature.py), [`run_ir_side.py`](https://github.com/pukpr/gem-lte-core/blob/5aca5c5/experiments/Dec2026/ninox_quadrature/run_ir_side.py)
- Results: `atl3_fast_results.json`, `atl2_fast_results.json`, `ninox_quadrature_results.json`
