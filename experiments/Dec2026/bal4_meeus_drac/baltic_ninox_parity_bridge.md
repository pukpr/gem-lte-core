# Latitude-Parity Inversion & Unified LTE Warm-Seeding: Connecting Equatorial NINOx and High-Latitude Baltic MSL

**Repository**: [`pukpr/gem-lte-core`](https://github.com/pukpr/gem-lte-core) (branch `qbo9-forecast`, commits `f0838f9`..`aa0009f`)  
**Companion Gists**:
- Equatorial `NINOx` `MEEUS_MAIN` vs. `MEEUS_R3` 4-Pillar Validation: [`10b068ae`](https://gist.github.com/pukpr/10b068aeb3f19fdbd0ae7a022203140e)
- Pure-Python `LTE_MLR.py` Springboard (Wismar / Warnemunde): [`0b7ac85f`](https://gist.github.com/pukpr/0b7ac85fad1ea36f65a9b50d6c30958b)
- Archived 4-Leg Baltic MSL (`BAL4`, `Z52`): [`bec9b365`](https://gist.github.com/pukpr/bec9b3655de69e2e3928dccc055b2976)

---

## 1. Executive Summary

Why did the closed-form `MEEUS_MAIN` and `MEEUS_R3` tidal generators excel on **equatorial Pacific ENSO (`NINOx`, `HO = +0.637` on `nino34.dat`)** yet stagnate on **high-latitude Baltic Mean Sea Level (`BAL4`: `baltic_3pt_na`, `stockholm`, `helsinki`, `warnemunde`)**?

A systematic plausibility, parsimony, and cross-basin warm-seed audit at **full monthly resolution** (no 12-month boxcar, which attenuates the dominant `14.3-month` / `0.8445 cpy` Baltic pole tide by 82%) establishes a single unifying physical mechanism:

1. **Spherical-Harmonic Latitude-Parity Inversion**:
   - At the **equator ($\phi = 0^\circ$, `NINOx`)**, the odd-parity diurnal/declinational potential $P_2^1(\sin\phi)\sin 2\delta \propto \sin(2\phi)\sin\delta\cos\delta$ **vanishes identically**, leaving **even-parity** declination ($3\sin^2\delta - 1 \to 13.66\text{ d } M_f$) and distance ($(a/r)^3 \to 27.55\text{ d } M_m$) to supply **89.3%** of the forcing variance (plus **10.7%** from the `18.61 yr` lunar node $\Omega$).
   - At **high latitudes ($\phi \approx 55^\circ\text{–}60^\circ\text{N}$, Baltic MSL)**, $P_2^1(\sin\phi)$ peaks, flipping the spectrum to **87.4% odd-parity** — dominated by the **`27.2122 d` Draconic month ($F, \sin\beta$: `71.95%`)** and **`27.3217 d` Tropical month ($L, \sin\delta$: `13.45%`)**.
2. **Free-Form `lpap` + "Just Enough LTE" (`NM = 1, H = 1..6`) in `lt.exe`**:
   - Porting the pure-Python `LTE_MLR.py` (`warne.dat.p`) springboard into native `lt.exe` with **`TIDES = DEFAULT`**, **`DLOD_REF = TRUE`** (preserving free-form `lpap` instead of overwriting with `dLOD`), **`IIR_AR2 = FALSE`**, **`besk = 0`**, and **`F9 = 0`** reproduces the `LTE_MLR` manifold at **`Corr = +0.9927`**.
   - On `BAL4`, `NM = 1, H = 1..6` (`REFINE = TRUE`) reaches **4-Leg `TR = +0.530 / HO = +0.254`** (`1940–1970`) and **4-Leg `TR = +0.534 / HO = +0.261`** (`2000–2025`, **5.4x** above archived `Z52` `+0.048`), while a single-harmonic zero-shot fit (`H = 1`) already hits **4-Leg `HO = +0.285`** (`2000–2025`).
3. **Cross-Basin `LTE_MLR` Warm-Seeding Works — When Parity Matches**:
   - Applying the Baltic odd-parity Draconic seed to equatorial `NINO34` fails out of sample (**`TR = +0.817, HO = -0.146`**) as physics predicts.
   - Flipping to an **8-line equatorial even-parity `LTE_MLR` warm seed** (`13.66, 27.55, 13.63, 9.13, 13.78, 9.12, 6793.5, 3232.6 d`, boreal-spring strobe, `WRIDGE = 0.02`, `NM = 1, H = 1..4`) jumps cold-start `lt.exe` straight to **`TR = +0.636, HO = +0.225`** on `NINO34` (`2000–2025`), nearly **2x** higher OOS than cold-started `MEEUS_R3` (`+0.119`), providing a transparent warm-start basin before `NM = 2` / `MEEUS_MAIN` refinement (`HO = +0.637`).

---

## 2. Physical Mechanism: Spherical-Harmonic Latitude-Parity Inversion

The degree-2 lunar tide-generating potential decomposes into zonal (even in declination $\delta$) and tesseral/diurnal (odd in $\delta$) spherical harmonics:

$$V_2(\phi, \delta, r) \propto \left(\frac{a}{r}\right)^3 \left[ \underbrace{\frac{1}{4}(3\sin^2\phi - 1)(3\sin^2\delta - 1)}_{\text{Even in }\delta\text{ (peaks at }\phi = 0^\circ\text{)}} + \underbrace{\frac{3}{4}\sin(2\phi)\sin(2\delta)\cos H}_{\text{Odd in }\delta\text{ (vanishes at }\phi = 0^\circ\text{, peaks at }45^\circ\text{–}60^\circ\text{)}} + \dots \right]$$

Because the lunar ecliptic latitude $\beta$ (`27.2122 d` Draconic $F$) enters $\sin\delta = \sin\beta\cos\varepsilon + \cos\beta\sin\varepsilon\sin\lambda$ linearly, **any odd-parity declination coupling projects directly onto the `27.2122 d` Draconic and `27.3217 d` Tropical lines** — which are **identically zero** in equatorial `MEEUS_R3`:

| Lunar Constituent | Period | Parity | Baltic `WARNE_18` ($58^\circ\text{N}$) | `NINO34` `MEEUS_R3` ($0^\circ$) |
| :--- | :---: | :---: | :---: | :---: |
| **Draconic ($F, \sin\beta$)** | `27.2122 d` | **Odd** | **`71.95%`** | **`0.00%`** |
| **Tropical ($L, \sin\delta$)** | `27.3217 d` | **Odd** | **`13.45%`** | **`0.00%`** |
| **Anomalistic ($M', (a/r)^3$)** | `27.5545 d` | **Even** | `9.79%` | **`16.99%`** |
| **Fortnightly $M_f$ ($2L, \sin^2\delta$)** | `13.6608 d` | **Even** | `0.80%` | **`59.59%`** |
| **$M_f$-nodal ($F+L$)** | `13.6334 d` | **Even** | `0.14%` | **`10.09%`** |
| **Ter-monthly $M_t$ ($2L+M'$)** | `9.1329 d` | **Even** | `0.00%` | **`2.12%`** |
| **Lunar Node $\Omega$** | `18.61 yr` | **Long-period** | `0.11%` (15x in `Hold`) | **`10.71%`** |
| **Total Odd / Even / LP** | — | — | **87.4% / 12.1% / 0.5%** | **0.0% / 89.3% / 10.7%** |

---

## 3. Plausibility & Parsimony of the Baltic MSL Tidal Basis (`BAL4`)

Every line in the 18-constituent Baltic `WARNE_18` basis maps 1-to-1 to a canonical Meeus Ch. 47 / Doodson period, and amplitudes stay stable under 4-leg `REFINE`:

| Rank | Period (d) | Seed Amp | Post-`REFINE` Amp | Var Share (Cum) | Astronomical Origin | Parity |
| :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `#1` | `27.2122` | `+0.2963` | `+0.2887` | `71.95%` (`72.0%`) | Draconic ($F, \sin\beta$) | Odd |
| `#2` | `27.3217` | `+0.1281` | `+0.1212` | `13.45%` (`85.4%`) | Tropical ($L, \sin\delta$) | Odd |
| `#3` | `27.5545` | `+0.1093` | `+0.0836` | `9.79%` (`95.2%`) | Anomalistic ($M', r^{-3}$) | Even |
| `#4` | `27.0927` | `-0.0473` | `+0.0446` | `1.83%` (`97.0%`) | Draconic-nodal ($F+\Omega$) | Odd |
| `#5` | `13.6608` | `-0.0312` | `+0.0289` | `0.80%` (`97.8%`) | $M_f$ fortnightly ($2L, \sin^2\delta$) | Even |
| `#6` | `13.7773` | `-0.0296` | `+0.0224` | `0.72%` (`98.5%`) | $M_f$-anom ($2L - M'$) | Even |
| `#7` | `13.6061` | `-0.0277` | `+0.0250` | `0.63%` (`99.2%`) | $2F$ fortnightly ($\sin^2\beta$) | Even |
| `#8` | `2190.35` | `-0.0169` | `+0.0155` | `0.23%` (`99.4%`) | Perigee+Node (`6.00 yr`) | Long-period |
| `#9` | `9.1085` | `-0.0149` | `+0.0145` | `0.18%` (`99.6%`) | $3F/3L$ ter-monthly | Odd/Cross |
| `#10` | `13.6334` | `-0.0129` | `+0.0219` | `0.14%` (`99.7%`) | $M_f$-nodal ($F+L$) | Even |
| `#11` | `6793.48` | `+0.0118` | `+0.0113` | `0.11%` (`99.8%`) | **Lunar Node $\Omega$ (`18.61 yr`)** | Long-period |
| `#12` | `2120.91` | `-0.0101` | `+0.0097` | `0.08%` (`99.9%`) | **$2\varpi - \Omega$ beat (`5.81 yr`)** | Long-period |

### Top-$K$ Parsimony Pruning (`BAL4`, `2000–2025`, Full Monthly Resolution)

| Constituents Kept | Zero-Shot `H=1` 4-Leg TR / HO | `REFINE H=6` 4-Leg TR / HO | Physical Role |
| :---: | :---: | :---: | :--- |
| **`Top-1`** | `+0.139 / +0.035` | **`+0.552 / +0.150`** | `27.2122 d` Draconic carrier alone |
| `Top-3` | `+0.152 / -0.001` | `+0.538 / +0.003` | Fast monthly triplet (`95.2%` of $s(t)$) |
| `Top-8` | `+0.194 / +0.161` | `+0.525 / -0.161` | Fast + fortnightly (missing `18.61 yr` $\Omega$) |
| **`Top-12`** | **`+0.258 / +0.281`** | **`+0.542 / +0.180`** | **Entry of `18.61 yr` $\Omega$ (`#11`) & `5.81 yr` (`#12`)** |
| **`Top-18`** | **`+0.237 / +0.285`** | **`+0.554 / +0.279`** | Full nodal/perigee manifold (`9.30, 8.85, 4.54, 4.43 yr`) |

**Why `0.5%` long-period variance unlocks `+0.28` OOS**: Under the 56-year leaky integrator $D_t = (1 - \text{Hold})D_{t-1} + \text{Imp}_t$ (`Hold = 0.0014924`), slow orbital lines (`18.61 yr`, `9.30 yr`, `8.85 yr`, `5.81 yr`) receive a ~15–20x low-pass gain relative to 27-day lines, stabilizing the phase carrier across decades.

---

## 4. `BAL4` Winding-Ladder Homotopy: `TR -> 0.70` vs. Manifold Sensitivity

Evaluated at **full monthly resolution** (`F9 = 0`, `besk = 0`, `IIR_AR2 = FALSE`, `DLOD_REF = TRUE`, `IMPULSE_BG = 0.0`, `IMPULSE_SIN_POW = 296.0`):

| Rung / Variant | `1940–1970` `baltic_3pt` TR / HO | `1940–1970` 4-Leg TR / HO | `2000–2025` `baltic_3pt` TR / HO | `2000–2025` 4-Leg TR / HO |
| :--- | :---: | :---: | :---: | :---: |
| `LTE_MLR.py` Springboard (Full `H=16`) | `+0.442 / +0.260` | — | `+0.427 / +0.278` | — |
| `LTE_MLR.py` Springboard (LTE-only `H=8`) | `+0.392 / +0.231` | — | `+0.359 / +0.328` | — |
| **`lt.exe` Free-Form `H=1` (zero polish)** | `+0.234 / +0.099` | `+0.254 / +0.140` | **`+0.207 / +0.254`** | **`+0.223 / +0.285`** |
| **`lt.exe` Free-Form `H=1..6` (`REFINE`)** | **`+0.516 / +0.262`** | **`+0.530 / +0.254`** | **`+0.515 / +0.235`** | **`+0.534 / +0.261`** |
| `lt.exe` Staged `NM=1, H=1..16` | `+0.586 / +0.194` | `+0.598 / +0.215` | `+0.594 / -0.087` | `+0.608 / -0.027` |
| **`lt.exe` Staged `NM=2, H=1..16`** | **`+0.589 / +0.252`** | **`+0.604 / +0.216`** | `+0.625 / -0.085` | `+0.635 / -0.047` |
| `lt.exe` Staged `NM=2, H=1..20` | `+0.630 / +0.119` | `+0.638 / +0.134` | `+0.636 / +0.091` | `+0.647 / +0.124` |
| `lt.exe` `Z52` Archived (`NM=3, harm <= 42`) | — | — | `~0.70 / +0.068` | `~0.70 / +0.048` |

- **Bracketed holdout (`1940–1970`)**: Flanking training data pins the manifold phase at both ends, so `NM = 2, H = 1..16` holds **`baltic_3pt HO = +0.252`** even at **`TR = +0.604`**.
- **Forward extrapolation (`2000–2025`)**: High windings ($h \cdot k \sim 100\text{ rad}$) amplify tiny unpinned clock/phase drift, making **`NM = 1, H = 1..6`** (`4-Leg TR +0.534 / HO +0.261`) the robust operational sweet spot until the exact astronomical clock (`YEAR` + orbital periods) is locked.

![BAL4 Baltic MSL Full-Span 1880-2026 Fits & Homotopy vs LTE_MLR Springboard](https://raw.githubusercontent.com/pukpr/gem-lte-core/qbo9-forecast/experiments/Dec2026/bal4_meeus_drac/bal4_freeform_vs_mlr.png)

---

## 5. Cross-Basin Test: Using the `LTE_MLR` Free-Form `lpap` Approach as a `NINOx` Warm Seed

Tested on `nino34.dat` (`1882–2000` train / `2000–2025` forward holdout, full monthly resolution):

| `NINO34` Model / Warm Seed | Parity | `1882–2000` TR | `2000–2025` HO | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Baltic `WARNE_18` Draconic (Negative Control)** | Odd (`87%`) | `+0.817` | **`-0.146`** | Confirms equatorial parity prohibition |
| Cold-Started `TIDES = MEEUS_R3` (`NM=1, H=6`) | Even (`89%`) | `+0.344` | `+0.119` | Unseeded `REFINE` baseline |
| **8-Line Equatorial `MLR` Warm Seed (`SP=16, WR=0.02, NM=1, H=4`)** | **Even (`89%`)** | **`+0.636`** | **`+0.225`** | **Viable warm seed (~2x cold `MEEUS_R3`)** |
| Converged `TIDES = MEEUS_MAIN` (`NM=2`, `init=0.2852`) | Even (`89%`) | `+0.72` | **`+0.637`** | Final equatorial ENSO ceiling |

### Unified Cross-Latitude Workflow
1. **Select parity by latitude**: Even-parity (`Mf`, `Mm`, `Mt`, $\Omega$) for equatorial `NINOx`; Odd-parity (`27.2122 d` Draconic, `27.3217 d` Tropical + `Mm` + $\Omega/\varpi$) for high-latitude Baltic MSL.
2. **Stage 1 (`LTE_MLR` Warm Seed)**: Use a compact 8–12 line free-form `lpap` (`DLOD_REF TRUE`, `IIR_AR2 FALSE`, `besk = 0`, `F9 = 0`, `NM = 1, H = 1..6`) to drop cleanly into the physical basin without Bessel/AR2 local-minimum traps.
3. **Stage 2 (`lt.exe` `REFINE` & Clock Pinning)**: Polish jointly across multi-leg ensembles (`BAL4` or `NINOx`) with Sobolev `WRIDGE` + `REFINE_ANCHOR_SEED = TRUE`, then pin astronomical frequencies before climbing to higher windings ($H > 8, NM \ge 2$).

![Baltic Plausibility & Parsimony, Latitude-Parity Inversion, and Full-Span 1882-2025 NINO34 MLR Warm Seed](https://raw.githubusercontent.com/pukpr/gem-lte-core/qbo9-forecast/experiments/Dec2026/bal4_meeus_drac/baltic_parsimony_vs_nino34_seed.png)

![Equatorial NINOx Full-Interval Validation: MEEUS_MAIN vs MEEUS_R3](https://raw.githubusercontent.com/pukpr/gem-lte-core/qbo9-forecast/experiments/Dec2026/ninox_comprehensive_val/ninox_val_main_vs_r3.png)

---

## 6. Reproduction & Dashboards

- Full-resolution `BAL4` Homotopy vs. `LTE_MLR.py` Dashboard: `experiments/Dec2026/bal4_meeus_drac/bal4_freeform_vs_mlr.png`
- Plausibility, Parsimony, Parity Inversion & `NINO34` Warm-Seed Dashboard: `experiments/Dec2026/bal4_meeus_drac/baltic_parsimony_vs_nino34_seed.png`
- Scripts: `run_bal4_freeform_homotopy.py`, `run_bal4_winding_ladder.py`, `audit_parsimony_and_nino_seed.py`, `plot_parsimony_and_nino_seed.py`
