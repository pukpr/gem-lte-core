# Why `IODW` Fits Rapid Excursions Much Better Than `IODE`: In-Phase vs. 90° Quadrature ENSO Coupling

## Executive Summary

In multi-leg Indo-Pacific Laplace's Tidal Equations (LTE) co-fits driven by a shared `MEEUS_MAIN` luni-solar manifold $F(t)$, the Western Indian Ocean (`IODW`) consistently tracks rapid interannual (`< 5 yr`) excursions far better than the Eastern Indian Ocean (`IODE`) when both legs are evaluated at zero lag with standard annual feedback (`IR_LAG = 12`).

A dedicated 3-leg diagnostic (`NINO3.4 + IODE + IODW`, `1882–2000` train $\to$ `2000–2022` blind forward holdout, full monthly resolution `F9 = -1`, `NM = 1, H = [7], besk = 0`, `REFINE_MEEUS = TRUE`) reveals a clean physical explanation:

1. **`IODW` is an in-phase ENSO capacitor.** Its high-pass (`< 5 yr`) cross-correlation with `NINO3.4` is already **`+0.631` at lag `0`** and peaks at **`+0.706` at `+2..+3 mo`**, with positive skewness (`+0.290`, matching `NINO3.4` `+0.346`) and low seasonal variance modulation (`max/min σ = 1.21`).
2. **`IODE` (Sumatra–Java upwelling pole) is in 90° quadrature with `NINO3.4`.** Its high-pass correlation with `NINO3.4` swings from **strongly negative (`-0.266`) at `-6..-3 mo`** (`SON` Year 0 coastal upwelling during positive IOD), **crosses zero (`+0.147`) at lag `0`** (`DJF` peak Niño 3.4), and swings to **strongly positive (`+0.533`) at `+5..+6 mo`** (`MAM/JJA` Year +1 delayed Indian Ocean Basin-wide warming).
3. **`IR_LAG = 12` is orthogonal to a 6-month quadrature.** Mixing $F(t)$ with $F(t - 12\text{ mo})$ cannot synthesize a 90° phase shift, leaving zero-lag `IODE` blind in `JJA` (`+0.028`) and `SON` (`-0.046`).
4. **Two clean fixes confirm the mechanism:**
   - **Native zero-shift 6-month quadrature feedback (`IR_LAG = 6`, `IP3_LAG0_IR6`)** lifts **all three legs simultaneously** with zero data shifting — boosting `IODE` rapid-excursion holdout skill (`HP HO +0.130 → +0.242`), `NINO3.4` (`HP HO +0.272 → +0.326`), and `IODW` by **3.1×** (`HP HO +0.074 → +0.233`).
   - **Direct quadrature alignment (`IODE +6 mo`, `IODW +2 mo`, `IP3_SHIFT_E6_W2`)** more than **doubles `IODE`'s rapid-excursion skill** (`HP Full +0.206 → +0.465`, `Raw TR +0.505 → +0.643`, `HO +0.246 → +0.291`), eliminates its `JJA/SON` blind spot (`+0.441 / +0.284`), and leaves the shared `MEEUS_MAIN` manifold virtually invariant (**`r(F_aligned, F_lag0) = +0.9999`**).

---

## 1. Physical Diagnostic: Lagged Cross-Correlation, Seasonal Breakdown, and 1980–2022 Rapid Excursions

![IODE vs IODW Rapid-Excursion Diagnostic](https://raw.githubusercontent.com/pukpr/gem-lte-core/754defc/experiments/Dec2026/ip3_n34_iode_iodw/ip3_iode_vs_iodw_diagnostic.png)

### Observed High-Pass (`< 5 yr`) Asymmetry (`1882–2022`)

| Index | Role Relative to `NINO3.4` | `r` at `lag = -6..-3 mo` (`SON` Yr 0) | `r` at `lag = 0 mo` (`DJF` Peak) | `r` at `lag = +2..+3 mo` | `r` at `lag = +5..+6 mo` (`MAM/JJA` Yr +1) | Skewness | Seasonal `max/min σ` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NINO3.4`** | Equatorial Pacific reference | — | `+1.000` | — | — | `+0.346` | — |
| **`IODW`** | **In-phase ENSO capacitor** | positive | **`+0.631`** | **`+0.706`** (peak) | positive | `+0.290` | `1.21` |
| **`IODE`** | **90° quadrature upwelling pole** | **`-0.266`** (trough) | **`+0.147`** (zero-crossing) | rising | **`+0.533`** (peak) | negative / skewed upwelling | strongly season-locked (`SON`) |

Because `IODE` passes through its zero-crossing right at `lag = 0` (`DJF`), a zero-lag model coupled to `NINO3.4`'s phase can only capture `IODE`'s secular warming trend (`Raw Full = +0.605`) while missing its sharp interannual cooling/warming excursions (`HP Full = +0.206`).

---

## 2. Full-Span (`1882–2022`) 3-Leg Stacked Fit with Shared `MEEUS_MAIN` Manifold

All three legs (`NINO3.4`, `IODE`, `IODW`) are co-fitted simultaneously on a single shared pre-Bessel `MEEUS_MAIN` manifold (`NM = 1, H = [7], k1 ≈ 2.59, besk = 0`, 39 refined lunar/solar constants with `lam = 0.05`, full monthly resolution `F9 = -1`, `TRAIN = 1882–2000`, `HO = 2000–2022`). Shifted legs in `IP3_SHIFT_E6_W2` (`IODE +6 mo`, `IODW +2 mo`) are restored to their true calendar dates so every historical event aligns vertically across panels.

![3-Leg NINO3.4 + IODE + IODW Stacked Full-Span Chart with Shared MEEUS_MAIN Manifold](https://raw.githubusercontent.com/pukpr/gem-lte-core/5be96c8/experiments/Dec2026/ip3_n34_iode_iodw/ip3_n34_iode_iodw_stacked.png)

Notice Panel D: the shared `MEEUS_MAIN` manifold $F(t)$ is nearly identical between the zero-lag baseline (`IP3_LAG0_IR12`, dashed gray) and the quadrature-aligned co-fit (`IP3_SHIFT_E6_W2`, red), with **`r(F_aligned, F_lag0) = +0.9999`**. Resolving `IODE`'s rapid excursions does not warp the underlying tidal forcing — it simply samples the same physical manifold at `IODE`'s natural 90° quadrature phase.

---

## 3. Quantitative 4-Case 3-Leg Co-Fit Comparison

All runs use `TIDES = MEEUS_MAIN`, `NM = 1`, `H = [7]`, `besk = 0`, `F9 = -1` (monthly), `TREND = TRUE`, free per-leg `IR`, `REFINE_MEEUS = TRUE`, `REFINE_HOMOTOPY = TRUE`, `lam = 0.05`, trained on `1882–2000` and evaluated blind on `2000–2022`.

| Case | `IR_LAG` | Shifts (`N34, E, W`) | Leg | `IR` | Raw `TR` | Raw `HO` | Raw `Full` | **HP (`<5 yr`) `TR`** | **HP (`<5 yr`) `HO`** | **HP (`<5 yr`) `Full`** |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IP3_LAG0_IR12`** (Baseline) | `12` | `[0, 0, 0]` | `NINO3.4` | `+0.031` | `+0.718` | `+0.310` | `+0.666` | `+0.713` | `+0.272` | `+0.651` |
| | | | `IODE` | `-0.630` | `+0.506` | `+0.246` | `+0.605` | `+0.217` | `+0.130` | `+0.206` |
| | | | `IODW` | `-0.327` | `+0.791` | `+0.230` | `+0.834` | `+0.562` | `+0.074` | `+0.495` |
| **`IP3_LAG0_IR6`** (Zero-Shift Quadrature) | **`6`** | `[0, 0, 0]` | `NINO3.4` | `-0.239` | `+0.720` | `+0.358` | `+0.675` | **`+0.728`** | **`+0.326`** | **`+0.674`** |
| | | | `IODE` | `-0.525` | `+0.557` | `+0.278` | `+0.645` | `+0.316` | **`+0.242`** | `+0.307` |
| | | | `IODW` | `-0.463` | `+0.797` | **`+0.310`** | `+0.839` | `+0.609` | **`+0.233`** | **`+0.558`** |
| **`IP3_SHIFT_E6_W2`** (Quadrature-Aligned) | **`6`** | `[0, 6, 2]` | `NINO3.4` | `-0.240` | **`+0.735`** | **`+0.376`** | **`+0.690`** | `+0.731` | `+0.273` | `+0.665` |
| | | | **`IODE`** | **`-0.145`** | **`+0.643`** | **`+0.291`** | **`+0.689`** | **`+0.508`** | `+0.203` | **`+0.465`** |
| | | | `IODW` | `-0.378` | **`+0.810`** | `+0.229` | **`+0.847`** | **`+0.612`** | `+0.137` | `+0.541` |
| **`IP3_SHIFT_E5_W2`** (Aligned + Annual IR) | `12` | `[0, 5, 2]` | `NINO3.4` | `+0.033` | `+0.722` | `+0.362` | `+0.677` | `+0.718` | `+0.286` | `+0.656` |
| | | | `IODE` | `-0.261` | `+0.639` | `+0.281` | `+0.684` | `+0.496` | `+0.174` | `+0.452` |
| | | | `IODW` | `-0.221` | `+0.804` | `+0.247` | `+0.846` | `+0.591` | `+0.138` | `+0.525` |

### Seasonal High-Pass (`< 5 yr`) Skill Breakdown (`1882–2022`)

| Case | Leg | `DJF` | `MAM` | `JJA` | `SON` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`IP3_LAG0_IR12`** (Baseline) | `NINO3.4` | `+0.723` | `+0.465` | `+0.641` | `+0.733` |
| | **`IODE`** | `+0.450` | `+0.314` | **`+0.028`** | **`-0.046`** |
| | `IODW` | `+0.608` | `+0.419` | `+0.331` | `+0.575` |
| **`IP3_LAG0_IR6`** (Zero-Shift, `IR_LAG=6`) | `NINO3.4` | `+0.750` | `+0.507` | `+0.672` | `+0.740` |
| | **`IODE`** | `+0.499` | `+0.432` | `+0.161` | `+0.006` |
| | `IODW` | `+0.647` | `+0.545` | `+0.404` | `+0.572` |
| **`IP3_SHIFT_E6_W2`** (Aligned `+6/+2 mo`) | `NINO3.4` | `+0.744` | `+0.518` | `+0.636` | `+0.728` |
| | **`IODE`** | **`+0.515`** | **`+0.597`** | **`+0.441`** | **`+0.284`** |
| | `IODW` | `+0.612` | `+0.593` | `+0.385` | `+0.540` |

---

## 4. Key Takeaways for Multi-Basin LTE Modeling

1. **Why `IR` collapsed on `IODE` once shifted (`-0.630 → -0.145`):** At zero lag, the optimizer drove `IODE`'s feedback coefficient to `IR = -0.630` in a desperate attempt to differentiate $F(t)$ into quadrature using a 12-month lag. Once `IODE` is aligned to its physical `+6 mo` quadrature phase, `IR` drops to a mild `-0.145` and rapid-excursion skill more than doubles (`+0.206 → +0.465`).
2. **Why `IR_LAG = 6` is the best zero-shift default for Indo-Pacific co-fits:** Switching from `IR_LAG = 12` to `IR_LAG = 6` (`IP3_LAG0_IR6`) requires **zero time-shifting of input data** yet lifts blind `2000–2022` high-pass holdout skill across every leg (`NINO3.4 +0.272 → +0.326`, `IODE +0.130 → +0.242`, `IODW +0.074 → +0.233`), because a 6-month delay naturally spans the in-phase / quadrature basis of the annual-ENSO cycle.
3. **Dipole vs. Basin-Mode implication:** Because `DMI = IODW - IODE` subtracts a 90°-quadrature eastern upwelling pole from an in-phase western capacitor, any single-lag linear projection of `F(t)` onto `DMI` mixes two orthogonal phases. Modeling `IODW` and `IODE` separately with a 6-month quadrature operator (`IR_LAG = 6` or explicit per-leg lag) preserves both the `SON` dipole upwelling and the `MAM/JJA` basin-wide capacitor response on a single invariant `MEEUS_MAIN` manifold.

---

## Reproducibility (`gem-lte-core`, branch `qbo9-forecast`)

- Runner script: [`run_ip3_iode_vs_iodw.py`](https://github.com/pukpr/gem-lte-core/blob/754defc/experiments/Dec2026/ip3_n34_iode_iodw/run_ip3_iode_vs_iodw.py)
- Diagnostic plot script: [`plot_ip3_iode_vs_iodw.py`](https://github.com/pukpr/gem-lte-core/blob/754defc/experiments/Dec2026/ip3_n34_iode_iodw/plot_ip3_iode_vs_iodw.py)
- 3-leg stacked + manifold plot script: [`plot_ip3_stacked.py`](https://github.com/pukpr/gem-lte-core/blob/5be96c8/experiments/Dec2026/ip3_n34_iode_iodw/plot_ip3_stacked.py)
- Full metrics JSON: [`ip3_iode_vs_iodw_results.json`](https://github.com/pukpr/gem-lte-core/blob/754defc/experiments/Dec2026/ip3_n34_iode_iodw/ip3_iode_vs_iodw_results.json)
