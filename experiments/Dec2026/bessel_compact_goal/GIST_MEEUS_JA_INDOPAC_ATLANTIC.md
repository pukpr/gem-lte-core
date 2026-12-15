# Compact Bounded Jacobi-Anger Tidal Forcing (`MEEUS_JA`): Equatorial Indo-Pacific Skill, `dLOD` Phase Inversion, and Dual-Memory Atlantic (`AMO`/`TNA`) Modeling

## Executive Summary

Replacing the unbounded 4th-degree polynomial (`M⁴, M⁴N, N²`) and 15 explicit lunar cosines of `MEEUS_NA` (51 constants) with a **31-constant bounded 2-harmonic Jacobi-Anger phase coupling (`MEEUS_JA` / `MEEUS_JA_EXYR`)** yields a physically plausible, parsimonious lunisolar tidal front end implemented natively in Ada (`src/gem-zonal.adb`).

Across strict zero-leakage benchmarks (`1882–2000` Train $\to$ `2000+` Blind Holdout, plus truly unseen `2017.5+` and excluded `1940–1970` mid-century holdouts), this work establishes a clear **two-regime physical picture** separating the equatorial Indo-Pacific from the higher-latitude North Atlantic:

1. **Compact Bounded Jacobi-Anger (`MEEUS_JA`, 31 constants — 20 fewer DOF than `MEEUS_NA`, 8 fewer than `MEEUS_MAIN`)**:
   - Eliminates polynomial blowup (`M⁴, M⁴N, N²`), removes the non-analytic `B21 |sin δ|` kink, and retains only the **6 dominant lunar cosines** (`Mf'`, `evective`, `Mm-`, `nodal/2`, `Mm+`, `nodal`).
   - Reproduces `MEEUS_NA`'s daily time series to **`r = +0.9929`** across 20,829 daily samples (1962–2019) with a cleaner, bounded envelope and **3× lower spurious `2Mm`/`MSm` harmonics**.
   - **Strictly dominates `MEEUS_MAIN` (39p)** on every blind holdout benchmark with zero Bessel parameter (`besk = 0`): 4-Leg `NINOx` HO `+0.493` vs `+0.432` (Unseen `2017.5+` `+0.332` vs `-0.305` after `1882–2000` Indo-Pacific refinement), Raw `SOI` HO `+0.417` vs `+0.356` (Unseen `+0.270` vs `-0.239`), and 89-Quad Kaplan Global SST Detrended HO `+0.494` (`84/89` quads positive) vs `+0.483`.
   - **`MEEUS_JA_EXYR` (31p, exact tropical year `365.242189 d`, zero clock detuning)** delivers the highest truly unseen `2017.5+` skill of any tested model: **4-Leg `NINOx` `+0.667`**, **Raw `SOI` `+0.391`**, and **5-Leg Indo-Pacific `+0.338`**.
2. **Equatorial Waveguide vs. `dLOD` Standstill Phase Inversion (`9.3 yr` = `18.6 / 2`)**:
   - `dLOD` / `POLY` responds to global moment of inertia ($\propto \sin^2\delta$), where $M_f$ and $M_f'$ add at **major** lunar standstills ($\text{Re}(M_f'/M_f) = +0.400$, $\text{Maj}/\text{Min} = 2.04$).
   - Equatorial Indo-Pacific forcing (`MEEUS_NA` / `MEEUS_JA`) flips the $M_f'$ sideband ($\text{Re}(M_f'/M_f) = -0.239$, $\text{Maj}/\text{Min} = 0.658$), shifting the 18.6-yr envelope by **half a cycle (9.3 yr)** to peak at **minor** standstills — matching equatorial dwell time ($\cos^2\delta = 1 - \sin^2\delta$) and nonlinear Bessel saturation.
3. **Coherent 5-Leg Indo-Pacific Co-Fit (`NINO3.4 + SOI + PDO + IODW(-2m) + IODE(-6m)`)**:
   - On a single common manifold (`IR_LAG = 6`, `NM = 2`, `besk = 0`), `MEEUS_NA` hits 5-Leg Mean `HO = +0.528` (`HP<5y HO = +0.480`), while the upgraded 31-constant `MEEUS_JA` (`JA_DEEP_L002`, promoted to `Meeus_JA_Def`) achieves **`IODW` HP `TR = +0.548 / HO = +0.291`**, **`IODE` HP `TR = +0.486 / HO = +0.290`**, **`NINO3.4 TR = +0.683 / HO = +0.509`**, **`PDO TR = +0.575 / HO = +0.507`**, and **blind 4-Leg `NINOx TR = +0.606 / U17 = +0.332`**.
4. **What Works for the North Atlantic (`AMO` + `TNA`) — Latitude / `dLOD` Gradient & Dual-Memory 2-Leg `AMO`**:
   - Higher-latitude `AMO` (0°–60°N) prefers a **`dLOD`-aligned** fast manifold (`MEEUS_MAIN`, `r_dLOD = +0.69`, `May 15` impulse) over equatorial `MEEUS_JA` (`r_dLOD = -0.03`), while tropical `TNA` (5°–25°N) responds well to both.
   - Combining that `dLOD`-aligned fast manifold (`IR_LAG = 6`) with the **emergent 121.6-yr $M_t$ undulating staircase** ($R_{M_t}$ at `B8 = 0.995`, zero extra forcing DOF, single slow winding $k_{\text{slow}} \approx 0.35\text{–}0.37$) in a **2-leg `AMO_raw` + `AMO_HP (<5 yr)` co-fit** captures **both** the ~60-yr multidecadal `AMO` cycle and its rapid monthly excursions simultaneously (**`1940–1970` Blind HO = `+0.557` raw / `+0.477` detrended / `+0.479` own HP**; **`2000+` `AMO_raw TR = +0.652`, `HO_detr = +0.262`, own HP `TR = +0.485 / HO = +0.287`**).

---

## 1. Bounded 2-Harmonic Jacobi-Anger Forcing (`MEEUS_JA`, 31 Constants)

In `MEEUS_NA` (51 constants), the distance channel $M(t)$ and declination channel $N(t)$ are coupled through an unbounded 10-term 4th-degree polynomial (`M..M⁴, MN..M⁴N, N²`), plus 15 explicit lunar cosines and a non-analytic `B21 |sin δ|` term.

`MEEUS_JA` replaces the entire 10-term polynomial with a **bounded 2-harmonic Jacobi-Anger coupling** (9 constants), drops `B21 |sin δ|` (leaving 10 stencil constants), and prunes the 9 lowest-impact cosines (leaving 6 dominant lunar lines = 12 constants):

$$O_{\text{JA}}(M, N) = c_0 + \Big(a_{N1}\cos(k_M M + \phi_{M1}) + a_{N2}\cos(2 k_M M + \phi_{M2})\Big) N + a_M \sin(k_2 M + \phi_0) + c_{37}\cos(\omega_{Mf'} t + \phi_{37})$$

where:
- **Stencil (10 constants)**: $L_i = B_{22}\cos(\delta_i + B_{23}) + B_{24}\cos(2\delta_i + B_{25})$, with 3-point monthly stencils for $M$ (`B15..B17`) and $N$ (`B18..B20`).
- **6 Retained Lunar Cosines (12 constants)**: `O: Mf'` (`13.633 d`), `N: evective` (`27.093 d`), `M: Mm-` (`27.443 d`), `N: nodal/2` (`9.306 yr`), `M: Mm+` (`27.667 d`), and `N: nodal` (`18.613 yr`).
- **Zero Polynomial Blowup**: Dropping `N²` (`C12`) directly improved blind holdout across every tested configuration (adding `N²` back degraded 4-Leg `NINOx` HO from `+0.41..+0.48` down to `+0.08..+0.12`).

![Pareto Frontier and Boundedness Summary](https://raw.githubusercontent.com/pukpr/gem-lte-core/1415eff/experiments/Dec2026/bessel_compact_goal/meeus_ja_pareto_summary.png)

---

## 2. Daily Time Series: Equatorial Influence vs. `dLOD` Calibration

Evaluating `Meeus_JA_Series` and `Meeus_JA_ExYr_Series` on the exact Section-1 daily grid (`1962–2019`, `n = 20,829`, 1-month stencil before the annual impulse) highlights the fundamental physical split between **`dLOD`-calibrated forcing** and **equatorial Indo-Pacific forcing**:

![Daily Tidal Forcing Comparison 1962-2019](https://raw.githubusercontent.com/pukpr/gem-lte-core/1415eff/experiments/Dec2026/bessel_compact_goal/meeus_ja_daily_series.png)

### Daily Statistics & Standstill Phase Inversion (`1962–2019`, `n = 20,829`)

| Series (1-mo stencil) | vs. `dLOD` | vs. `POLY` | vs. `MAIN` | vs. `NA` | vs. Pure Gravity | Skew | `Maj / Min` Ratio | $\text{Re}(M_f'/M_f)$ at 2006.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `POLY` tidal sum (0p) | +0.9892 | +1.0000 | +0.6994 | -0.0392 | -0.3091 | +0.013 | **2.035** | **+0.401** (`+2.8°`, constructive) |
| `MEEUS_MAIN` (39p) | **+0.6880** | +0.6994 | +1.0000 | +0.0692 | -0.0463 | -0.133 | 0.920 | intermediate |
| `MEEUS_NA` (51p) | -0.0459 | -0.0392 | +0.0692 | +1.0000 | +0.4558 | -0.221 | **0.653** | inverted |
| **`MEEUS_JA` (31p)** | **-0.0312** | **-0.0231** | **+0.1055** | **+0.9929** | **+0.4592** | **-0.165** | **0.658** | **-0.239** (`+147.6°`, destructive) |
| **`MEEUS_JA_EXYR` (31p)** | **-0.0084** | **-0.0002** | **+0.1217** | **+0.9897** | **+0.4532** | **-0.138** | **0.639** | inverted |

### Why the 18.6-yr Envelope Is Shifted by Half a Cycle (`9.3 yr`) Relative to `dLOD`
1. **Spectral Mechanism (One Flipped Nodal Sideband)**: The 18.6-yr envelope is the beat between $M_f$ (`13.661 d`) and its nodal sideband $M_f'$ (`13.633 d`). In `dLOD`/`POLY`, $M_f'$ is **in phase** with $M_f$ at major standstills (`+2.8°`, $\text{Re} = +0.40$), so amplitudes add at major standstills and cancel at minor standstills ($\text{Maj}/\text{Min} \approx 1.40/0.60 \approx 2.3$). In `MEEUS_NA`/`MEEUS_JA`, the explicit $M_f'$ cosine (`R37`) over-cancels the natural $M_f'$ from $\cos(2\delta)$, flipping its sign (`+147.6°`, $\text{Re} = -0.24$) so the envelope **cancels at major standstills and peaks at minor standstills** ($\text{Maj}/\text{Min} \approx 0.76/1.24 \approx 0.61$).
2. **Physical Intuition**: `dLOD` responds to solid-Earth / global-ocean moment of inertia ($\propto \sin^2\delta$), peaking when the Moon swings farthest poleward ($\pm 28.6^\circ$, major standstill). Equatorial waveguide forcing ($\propto \cos^2\delta = 1 - \sin^2\delta$) peaks when the Moon stays concentrated over the tropics ($\pm 18.3^\circ$, minor standstill) — and nonlinear/Bessel saturation further suppresses response at excessive major-standstill amplitudes.

---

## 3. Multi-Century `Mt` Beat (`121–140 yr` Undulating Staircase, `1650–2200`)

Because the ter-monthly tide $M_t$ (`9.13293 d`) lies within `0.02%` of $1/40$ of a year, annual impulse strobing aliases $40 - f_{M_t}$ directly into a centennial undulating staircase:
- **Exact tropical year (`365.2422 d`, Pure Zonal `dLOD`)**: $(40 - 365.2422/9.13293)^{-1} = \mathbf{121.6\text{ yr}}$ (measured **`121.4 yr`**, `8.17×` larger than the 18.6-yr nodal peak).
- **Julian ephemeris clock (`365.25 d`, `Ensure_RD_Cache` in `MEEUS_*`)**: $(40 - 365.25/9.13293)^{-1} = \mathbf{135.7\text{ yr}}$ (measured **`136.5–140.0 yr`**, `2.3–2.4×` larger than 18.6-yr).
- **Emergent $M_t$ in `MEEUS_JA`**: Even though `MEEUS_JA` **dropped** `MEEUS_NA`'s explicit $M_t$ cosine (`R40`), its bounded Jacobi-Anger product $\cos(k_M M)\cdot N$ synthesizes $M_t = 2s + M'$ automatically and preserves the full centennial modulation over 550 years.

![550-Year Manifold and Centennial Mt Beat](https://raw.githubusercontent.com/pukpr/gem-lte-core/1415eff/experiments/Dec2026/bessel_compact_goal/manifold_600yr_mt_beat.png)

---

## 4. Indo-Pacific Climate Fits (`4-Leg NINOx`, `SOI`, `Kaplan 89-Quad`, & `5-Leg Indo-Pacific`)

### Global & Pacific Benchmarks (`1882–2000` Train $\to$ Blind Holdout, Native Ada `lt.exe`)

| Model (`besk = 0` unless noted) | Forcing DOF | 4-Leg `NINOx` TR | 4-Leg HO (`00–23`) | 4-Leg Unseen (`17.5+`) | Raw `SOI` HO (`00–26`) | Raw `SOI` Unseen (`17.5+`) | Kaplan 89 Detr HO | Kaplan Quads > 0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `POLY Z52` + `Apply_Bessel` | **0** | +0.54 | +0.401 | +0.385 | — | — | — | — |
| **`MEEUS_JA` (31p, initial `k₂=3.78`)** | **31** | +0.543 | **+0.493** | +0.270 | **+0.417** | +0.270 | **+0.494** | **84 / 89** |
| **`MEEUS_JA` (31p, upgraded `JA_DEEP_L002`, `k₂=11.42`)** | **31** | **+0.606** | +0.424 | **+0.332** | +0.404 | — | — | — |
| **`MEEUS_JA_EXYR` (31p, exact tropical yr)** | **31** | +0.538 | +0.351 | **+0.667** | +0.371 | **+0.391** | +0.424 *(U17 +0.198)* | 78 / 89 |
| `MEEUS_MAIN` (39p, `X8` + Bessel on Kaplan) | 39 | +0.629 | +0.432 | -0.305 | +0.356 | -0.239 | +0.483 | 82 / 89 |
| `MEEUS_NA` (51p, unbounded 4th-deg poly) | 51 | +0.630 | +0.580 | +0.340 | +0.482 | +0.271 | +0.528 | 85 / 89 |

### 5-Leg Coherent Indo-Pacific Co-Fit (`NINO3.4 + SOI + PDO + IODW(-2m) + IODE(-6m)`)

Using `IR_LAG = 6`, `NM = 2`, `besk = 0`, and `TREND = TRUE` on a single shared manifold recovers the full rapid-excursion `IODW` and `IODE` dipole skill alongside `NINO3.4`, `SOI`, and `PDO`. Direct `1882–2000` `REFINE_MEEUS=TRUE` optimization of the 31 `MEEUS_JA` constants (`JA_DEEP_L002`, now promoted to `Meeus_JA_Def`) closed the rapid-excursion `TR` gap while beating the `ip3` `MEEUS_MAIN` benchmark on blind `2000–2022` High-Pass holdout for **both** Indian Ocean poles:

| Model (`IP5`, `IR_LAG=6`, `NM=2`, `besk=0`) | `IODW` HP (`<5y`) TR / HO / Full | `IODE` HP (`<5y`) TR / HO / Full | `NINO3.4` TR / HO | `SOI` TR / HO | `PDO` TR / HO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *`IP3` Bench: `MEEUS_MAIN` (39p)* | *+0.609 / +0.233 / +0.558* | *+0.508 / +0.203 / +0.465* | *+0.735 / +0.376* | *—* | *—* |
| **`IP5` Upgraded `MEEUS_JA` (31p, `JA_DEEP_L002`)** | **+0.548 / +0.291 / +0.508** | **+0.486 / +0.290 / +0.460** | **+0.683 / +0.509** | **+0.554 / +0.404** | **+0.575 / +0.507** |
| **`IP5` `MEEUS_JA_EXYR` (31p, exact yr)** | +0.425 / +0.273 / +0.403 | +0.408 / +0.253 / +0.388 | +0.597 / +0.393 *(U17 +0.685)* | +0.459 / +0.380 | +0.451 / +0.468 |
| **`IP5` `MEEUS_NA` (51p)** | **+0.572 / +0.455 / +0.554** | **+0.474 / +0.336 / +0.456** | **+0.705 / +0.662** | **+0.570 / +0.485** | **+0.492 / +0.599** |

![IP5 IODW vs IODE Rapid-Excursion Diagnostic](https://raw.githubusercontent.com/pukpr/gem-lte-core/1415eff/experiments/Dec2026/ip5_n34_soi_pdo_iodw_iode/ip5_iode_vs_iodw_diagnostic.png)

![5-Leg Indo-Pacific Raw Monthly Co-Fit (MEEUS_JA 31p)](https://raw.githubusercontent.com/pukpr/gem-lte-core/1415eff/experiments/Dec2026/ip5_n34_soi_pdo_iodw_iode/ip5_indopac_meeus_ja.png)

---

## 5. What Works for the North Atlantic (`AMO` + `TNA`): Latitude Gradient & Dual-Memory 2-Leg `AMO`

### A. Isolated High-Frequency (`HP < 5 yr`) Latitude / `dLOD` Gradient (`AMO -6m`, `TNA -5m`)
Co-fitting `AMO` and `TNA` inside an equatorial Indo-Pacific manifold fails on `AMO` (`HO ≈ 0`), and isolated high-frequency (`HP < 5 yr`, `IR_LAG = 6`) tests reveal a clean latitude gradient across `r_dLOD`:

| Isolated Model (`AMO -6m`, `TNA -5m`, `IR_LAG=6`) | `r` vs. `dLOD` | `AMO` HP TR / HO / Full | `TNA` HP TR / HO / Full | Physical Regime |
| :--- | :---: | :---: | :---: | :--- |
| **`MEEUS_MAIN` (39p, `A2_HPFIT_SHIFT_IR6`)** | **+0.69** | **+0.526 / +0.322 / +0.492** | **+0.525 / +0.322 / +0.488** | **Optimal North Atlantic bridge (0°–60°N)** |
| `MEEUS_JA` (31p, equatorial frozen) | -0.03 | +0.278 / +0.258 / +0.274 | +0.434 / **+0.344** / +0.413 | Favors tropical `TNA` (5°–25°N) |
| `MEEUS_JA` (31p, relaxed in isolation `λ=0.02`) | *(relaxed)* | **+0.448** / +0.187 / +0.400 | **+0.527** / +0.261 / +0.466 | Recovers `TNA` & `AMO TR`, trails on `AMO HO` |
| `ZONAL` (0p, pure Newtonian `dLOD` `dV/dt`) | +0.99 | +0.276 / +0.201 / +0.264 | +0.243 / +0.122 / +0.211 | Favors higher-latitude `AMO` over `TNA` |

![Isolated AMO+TNA High-Frequency Diagnostic](https://raw.githubusercontent.com/pukpr/gem-lte-core/1415eff/experiments/Dec2026/amo_tna_ja_isolated/amo_tna_ja_isolated_diagnostic.png)

### B. Simultaneous Multidecadal (~60 yr) + Rapid Excursions via 2-Leg Dual-Memory `AMO`
A single fast-decay manifold (`B8 = 0.877`) damps the ~121-yr $M_t$ staircase too quickly to drive `AMO`'s ~60-yr oscillation, whereas a slow-only manifold loses rapid monthly fidelity. Pairing **`MEEUS_MAIN`'s `dLOD`-aligned fast manifold (`IR_LAG = 6`)** with the **emergent 121.6-yr $R_{M_t}$ staircase (`B8 = 0.995`, zero extra forcing DOF, one slow winding $k_{\text{slow}} \approx 0.35\text{–}0.37$)** in a **2-leg `AMO_raw` + `AMO_HP` fit** solves both timescales simultaneously:

| 2-Leg `AMO` Model (`AMO -6m`, `IR_LAG=6`) | Split | $k_{\text{slow}}$ | Leg 1 `AMO_raw` TR / HO / $\text{HO}_{\text{detr}}$ | Leg 1 Own `HP<5y` TR / HO | Leg 2 `AMO_HP` TR / HO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MEEUS_MAIN` (`A2` frozen, `r_dLOD=+0.69`) + $R_{M_t}$** | **1940–70** | **0.37** | **+0.640 / +0.557 / +0.477** | **+0.434 / +0.479** | **+0.485 / +0.517** |
| **`MEEUS_MAIN` (`A2` frozen, `r_dLOD=+0.69`) + $R_{M_t}$** | **2000+** | **0.35** | **+0.652 / +0.107 / +0.262** | **+0.485 / +0.287** | **+0.526 / +0.322** |
| `MEEUS_JA` (31p relaxed) + $R_{M_t}$ | 1940–70 | 0.37 | +0.663 / +0.402 / +0.203 | +0.443 / +0.085 | +0.481 / +0.004 |

![2-Leg AMO Raw + Rapid Excursions Dual-Memory Fit](https://raw.githubusercontent.com/pukpr/gem-lte-core/1415eff/experiments/Dec2026/amo_2leg_md_hp/amo_2leg_main_rmt.png)

---

## 6. Path Forward & Native Ada Usage

1. **Equatorial / Indo-Pacific (`NINOx`, `SOI`, `PDO`, `IODW`, `IODE`, Global SST)**: Use **`TIDES=MEEUS_JA`** (31p bounded Jacobi-Anger, upgraded `JA_DEEP_L002` defaults) or **`TIDES=MEEUS_JA_EXYR`** (31p exact tropical year for zero clock drift on post-2017 unseen windows) with `IIR_AR2=TRUE`, `besk=0`, `IR_LAG=6` (for dipole/quadrature legs).
2. **North Atlantic (`AMO`, `TNA`)**: Use a **`dLOD`-aligned** fast manifold (`r_dLOD ≈ +0.7`, `IR_LAG=6`) paired with the **zero-DOF emergent 121.6-yr $R_{M_t}$** slow ocean-memory channel (`B8 = 0.995`, $k_{\text{slow}} \approx 0.36$). As a clean future step, compressing `MEEUS_MAIN`'s `r_dLOD = +0.69` basin into a 31-constant bounded Jacobi-Anger `MEEUS_JA_DLOD` variant would unify both ocean basins under the exact same bounded 31-parameter functional form.

### Code & Reproducibility Map
- Native Ada implementation: `src/gem-zonal.ads`, `src/gem-zonal.adb` (`Meeus_JA_Def`, `Meeus_JA_ExYr_Def`, `Meeus_JA_Core`), `src/gem-lte-primitives.adb` (full `REFINE_MEEUS=TRUE` and `meeus_c` round-trip support).
- Verification & daily diagnostics: `experiments/Dec2026/bessel_compact_goal/` (`stage7_verify_ada_meeus_ja.py`, `meeus_ja_daily.adb`, `compare_ja_daily.py`, `manifold_600yr.adb`, `plot_manifold_600yr.py`).
- Indo-Pacific 5-leg & Atlantic 2-leg suites: `experiments/Dec2026/ip5_n34_soi_pdo_iodw_iode/`, `experiments/Dec2026/amo_tna_ja_isolated/`, `experiments/Dec2026/amo_2leg_md_hp/`.
