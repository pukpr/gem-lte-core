# Latitude-Parity Inversion & Unified LTE Warm-Seeding: Connecting Equatorial NINOx, Global SST, and the Baltic-Seeded NAO / North Atlantic Arc

**Repository**: [`pukpr/gem-lte-core`](https://github.com/pukpr/gem-lte-core) (branch `qbo9-forecast`, commits `f0838f9`..`ce41991`)  
**Companion Gists**:
- Equatorial `NINOx` `MEEUS_MAIN` vs. `MEEUS_R3` 4-Pillar Validation: [`10b068ae`](https://gist.github.com/pukpr/10b068aeb3f19fdbd0ae7a022203140e)
- Pure-Python `LTE_MLR.py` Springboard (Wismar / Warnemunde): [`0b7ac85f`](https://gist.github.com/pukpr/0b7ac85fad1ea36f65a9b50d6c30958b)
- Archived 4-Leg Baltic MSL (`BAL4`, `Z52`): [`bec9b365`](https://gist.github.com/pukpr/bec9b3655de69e2e3928dccc055b2976)

---

## 1. Executive Summary

Why did the closed-form `MEEUS_MAIN` and `MEEUS_R3` tidal generators excel on **equatorial Pacific ENSO (`NINOx`, `HO = +0.637` on `nino34.dat`)** and **open-ocean Global SST (`89` Kaplan quads, `Full 1880–2023 +0.876`, `Fwd HO +0.700`, `70-yr Back OOB +0.472`)**, yet stagnate on **high-latitude barotropic/atmospheric indices (`NAO` and Baltic MSL)**?

A systematic plausibility, parsimony, clock-stationarity, and cross-basin audit at **full monthly resolution** (no 12-month boxcar, which attenuates the dominant `14.3-month` / `0.8445 cpy` pole tide by 82%) establishes a single unifying physical law:

1. **Spherical-Harmonic Latitude-Parity Inversion**:
   - At the **equator ($\phi = 0^\circ$, `NINOx` & open-ocean SST)**, the odd-parity diurnal/declinational potential $P_2^1(\sin\phi)\sin 2\delta \propto \sin(2\phi)\sin\delta\cos\delta$ **vanishes identically**, leaving **even-parity** declination ($3\sin^2\delta - 1 \to 13.66\text{ d } M_f$) and distance ($(a/r)^3 \to 27.55\text{ d } M_m$) to supply **89.3%** of the forcing variance (plus **10.7%** from the `18.61 yr` lunar node $\Omega$).
   - At **high latitudes ($\phi \approx 55^\circ\text{–}65^\circ\text{N}$, `NAO` & Baltic MSL)**, $P_2^1(\sin\phi)$ peaks, flipping the spectrum to **87.4% odd-parity** — dominated by the **`27.2122 d` Draconic month ($F, \sin\beta$: `71.95%`)** and **`27.3217 d` Tropical month ($L, \sin\delta$: `13.45%`)**.
2. **Baltic-Seeded `NAO` & Coupled North Atlantic Arc (Supplanting the Standalone Baltic Fit)**:
   - Using the clock-pinned (`YEAR = 365.2450 d`) odd-parity Draconic manifold (`TIDES = DEFAULT`, `DLOD_REF = TRUE`, `IIR_AR2 = FALSE`, `besk = 0`, `F9 = 0`) as a **warm seed for `NAO`** transfers zero-shot at **`H = 1` (`HO = +0.195`)**, co-fits the 2-leg `NAO + Baltic` pair (`NAO TR +0.757 / HO +0.279`, `Baltic TR +0.411 / HO +0.209`), and reaches **`NAO HO = +0.354` at full monthly resolution (`2000–2023`)** inside `ATL4` when `IR = -0.90` cancels the 66-yr arch.
   - Coupling this Baltic-seeded `NAO` into the **Tropical North Atlantic (`TNA`, `5°–25°N`)** on top of the emergent $M_t$ 66.3-yr `AMO` ocean backbone **more than doubles `TNA` full-monthly OOS skill** on both holdouts: **`+0.183 -> +0.433`** (`1940–1970`) and **`+0.159 -> +0.357`** (`2000–2025`).
3. **Global 89-Quad SST Synthesis & Cross-Basin `NINOx` Warm-Seeding**:
   - Across all **89 Kaplan SST quads** (`6/6` open-ocean basins), **clean Even-Parity `MEEUS_R3`** (`SWEEP_D`, trained solely on `1950–2000`, `0` free tidal parameters, `besk = 0`, `ACCEL = FALSE`) achieves **`Full 1880–2023 +0.876 (detr +0.439)`**, **`70-yr Backward OOB 1880–1949 +0.472 (detr +0.279)`**, and **`23-yr Forward HO 2000–2023 +0.700 (detr +0.380)`**.
   - On `nino34.dat`, applying the Baltic odd-parity seed fails (`HO = -0.146`) as physics predicts, whereas an **8-line equatorial even-parity `LTE_MLR` warm seed** jumps cold-start `lt.exe` to **`TR = +0.636, HO = +0.225`** (~2x cold `MEEUS_R3`), handing off cleanly to `MEEUS_MAIN` (`HO = +0.637`).

---

## 2. Physical Mechanism: Spherical-Harmonic Latitude-Parity Inversion

The degree-2 lunar tide-generating potential decomposes into zonal (even in declination $\delta$) and tesseral/diurnal (odd in $\delta$) spherical harmonics:

$$V_2(\phi, \delta, r) \propto \left(\frac{a}{r}\right)^3 \left[ \underbrace{\frac{1}{4}(3\sin^2\phi - 1)(3\sin^2\delta - 1)}_{\text{Even in }\delta\text{ (peaks at }\phi = 0^\circ\text{)}} + \underbrace{\frac{3}{4}\sin(2\phi)\sin(2\delta)\cos H}_{\text{Odd in }\delta\text{ (vanishes at }\phi = 0^\circ\text{, peaks at }45^\circ\text{–}65^\circ\text{)}} + \dots \right]$$

Because the lunar ecliptic latitude $\beta$ (`27.2122 d` Draconic $F$) enters $\sin\delta = \sin\beta\cos\varepsilon + \cos\beta\sin\varepsilon\sin\lambda$ linearly, **any odd-parity declination coupling projects directly onto the `27.2122 d` Draconic and `27.3217 d` Tropical lines** — which are **identically zero** in equatorial `MEEUS_R3`:

| Lunar Constituent | Period | Parity | High-Lat `NAO`/Baltic ($58^\circ\text{N}$) | Equatorial `NINO34` `MEEUS_R3` ($0^\circ$) |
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

## 3. Plausibility, Parsimony & 73-Year Clock Stationarity of the Odd-Parity Seed

Every constituent in the 18-line odd-parity seed maps 1-to-1 to a canonical Meeus Ch. 47 / Doodson period:
- **Parsimony Pruning (`BAL4`, `2000–2025`, full monthly)**: **`Top-1` (`27.2122 d` Draconic alone)** under `REFINE H=6` already reaches **4-Leg `TR +0.552 / HO +0.150`**; adding `#11` (`18.61 yr` $\Omega$) and `#12` (`5.81 yr` $2\varpi - \Omega$) jumps Zero-Shot `H=1` 4-Leg `HO` from `+0.161` to **`+0.281`** (`Top-18`: `+0.285`), because the 56-year `Hold = 0.00149` integrator amplifies slow orbital lines by ~15–20x.
- **73-Year Half-Split Stationarity (`H1: 1880–1953` vs. `H2: 1953–2026`)**:
  - Annual time-base sweep converges across `H = 1, 6, 16` on **`YEAR = 365.2440–365.2455 d`** (Tropical insolation year, decisively rejecting Sidereal `365.2564 d` and Anomalistic `365.2596 d`), delivering a **73-year blind `H1 -> H2` forecast of `HO = +0.324`** (`H1 TR = +0.336`) on `baltic_3pt_na.dat`.
  - Under independent `H1` vs. `H2` `REFINE`, the two primary odd-parity carriers are rock-solid stationary: **`Draconic 27.2122 d`** (`A: +0.2922 vs +0.2923`, **`+1.0 deg / 73 yr`**) and **`Tropical 27.3216 d`** (`A: +0.1249 vs +0.1260`, **`+1.2 deg / 73 yr`**).

---

## 4. Baltic-Seeded `NAO` & Coupled North Atlantic Arc (`NAO` -> `TNA` <-> `AMO`)

Using the resolved Baltic Draconic manifold (`YEAR = 365.2450 d`, `DLOD_REF = TRUE`, `IIR_AR2 = FALSE`, `besk = 0`, `F9 = 0`) as a **warm seed for `NAO`** supplants the standalone Baltic fit and locks together the entire North Atlantic ocean-atmosphere arc at **full monthly resolution**:

### A. Baltic -> `NAO` Transfer (`1882–2000` Train / `2000–2023` Forward Holdout, Monthly)
| Run | Config | `1882–2000` TR | `2000–2023` HO |
| :--- | :--- | :---: | :---: |
| **`NAO_Z_H1_IR0_2000`** | Baltic Draconic zero-shot (`H=1`, no polish) | `+0.135` | **`+0.195`** |
| `NAO_R_H6_IR0_2000` | Single-leg `NAO` `REFINE` (`H=1..6`, `IR=0`) | `+0.815` | **`+0.209`** |
| **`NAOBAL_H6_IR0_2000`** | **2-Leg `NAO + Baltic` `REFINE` (`H=1..6`, `WR=0.005`)** | **`+0.757`** (`BAL +0.411`) | **`+0.279`** (`BAL +0.209`) |
| **`ATL4_DRAC_H6_IRm90_2000`** | **4-Leg `ATL4` (`NAO IR=-0.90`, `H=1..6`)** | **`+0.558`** | **`+0.354`** |
| `NAO_MM_H6_IRm90_2000` | Even `MEEUS_MAIN` (`IR=-0.90`, `H=1..6`, baseline) | `+0.151` | `+0.161` |

### B. Coupling into the `TNA` & `AMO` Multidecadal Arc (`M_t` 66.3-yr Backbone + Baltic-Seeded `NAO`)
| Ocean Leg | Holdout Split | $M_t$ + Orbital Alone (TR / HO) | $+ \text{Baltic-Seeded NAO}$ (TR / HO) | OOS Lift |
| :--- | :---: | :---: | :---: | :---: |
| **`TNA` (`5°–25°N`)** | **`1940–1970`** | `+0.618 / +0.183` | **`+0.740 / +0.433`** | **2.4x** |
| **`TNA` (`5°–25°N`)** | **`2000–2025`** | `+0.456 / +0.159` | **`+0.656 / +0.357`** | **2.2x** |
| **`AMO` (`0°–60°N`)** | **`1940–1970`** | `+0.286 / +0.228` | `+0.538 / +0.206` | `MD>25` arch `+0.945` |
| **`AMO` (`0°–60°N`)** | `2000–2022` | `+0.298 / +0.123` | `+0.579 / -0.138` | Needs ENSO band on 2000–22 |

![North Atlantic Coupled Arc (1882-2025, Full Monthly): Baltic-Seeded NAO + Emergent M_t 66-yr TNA/AMO](https://raw.githubusercontent.com/pukpr/gem-lte-core/qbo9-forecast/experiments/Dec2026/nao_baltic_amo_tna/north_atlantic_arc_dashboard.png)

---

## 5. Equatorial `NINOx` Warm-Seed & 89-Quad Global SST Synthesis

### A. Cross-Basin `NINO34` Warm-Seed Test (`1882–2000` Train / `2000–2025` HO, Monthly)
| `NINO34` Model / Warm Seed | Parity | `1882–2000` TR | `2000–2025` HO | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Baltic `WARNE_18` Draconic (Negative Control)** | Odd (`87%`) | `+0.817` | **`-0.146`** | Confirms equatorial parity prohibition |
| Cold-Started `TIDES = MEEUS_R3` (`NM=1, H=6`) | Even (`89%`) | `+0.344` | `+0.119` | Unseeded `REFINE` baseline |
| **8-Line Equatorial `MLR` Warm Seed (`SP=16, WR=0.02, H=4`)** | **Even (`89%`)** | **`+0.636`** | **`+0.225`** | **Viable warm seed (~2x cold `MEEUS_R3`)** |
| Converged `TIDES = MEEUS_MAIN` (`NM=2`, `init=0.2852`) | Even (`89%`) | `+0.72` | **`+0.637`** | Final equatorial ENSO ceiling |

![Baltic Plausibility & Parsimony, Latitude-Parity Inversion, and Full-Span 1882-2025 NINO34 MLR Warm Seed](https://raw.githubusercontent.com/pukpr/gem-lte-core/qbo9-forecast/experiments/Dec2026/bal4_meeus_drac/baltic_parsimony_vs_nino34_seed.png)

![Equatorial NINOx Full-Interval Validation: MEEUS_MAIN vs MEEUS_R3](https://raw.githubusercontent.com/pukpr/gem-lte-core/qbo9-forecast/experiments/Dec2026/ninox_comprehensive_val/ninox_val_main_vs_r3.png)

### B. 89-Quad Kaplan Global SST Synthesis (`1880–2023`, Dual-Ended Blind Extrapolation)
Across all **6 global open-ocean SST basins**, **Even-Parity `MEEUS_R3`** (`0` free tidal parameters, `besk = 0`, `ACCEL = FALSE`) wins `6/6` basins (`71/89` positive quads), while Odd-Parity Draconic wins `2/2` on high-latitude barotropic/atmospheric indices (`NAO +0.354`, `Baltic MSL +0.261`). Training clean Even `MEEUS_R3` (`SWEEP_D`) strictly on **`1950–2000`** (`IDATE = 1880.0`) delivers full-amplitude dual-ended blind extrapolation across **143 years**:

| Window (`1880–2023` Global SST Consensus, Monthly) | `SWEEP_D` Clean `MEEUS_R3` (`1950–2000` Train) | Prior `SWEEP_A` (`1880–2000` Train) | Prior `SWEEP_C` (`1950–2023` Train) | Prior `dLOD+Bessel` |
| :--- | :---: | :---: | :---: | :---: |
| **Full `1880–2023`** | **`+0.876` (`detr +0.439`, RMS `0.158°C`)** | `+0.844` (`detr +0.420`) | — | — |
| **Train `1950–2000`** | **`+0.831` (`detr +0.611`, RMS `0.098°C`)** | — | — | — |
| **70-yr Backward OOB (`1880–1949`)** | **`+0.472` (`detr +0.279`, RMS `0.171°C`)** | — | `+0.466` (`detr +0.275`) | `+0.421` (`detr +0.244`) |
| **23-yr Forward HO (`2000–2023`)** | **`+0.700` (`detr +0.380`, RMS `0.213°C`)** | `+0.605` (`detr +0.397`) | — | — |

![Global SST from 89 Apportioned Kaplan SST Quads (1880-2023, Monthly) — Clean Even-Parity MEEUS_R3](https://raw.githubusercontent.com/pukpr/gem-lte-core/qbo9-forecast/experiments/Dec2026/kaplan89_meeus_r3/kaplan89_meeus_r3_global_sst.png)

![Cross-Basin Synthesis & 89-Quad Kaplan Global SST Parity Sweep](https://raw.githubusercontent.com/pukpr/gem-lte-core/qbo9-forecast/experiments/Dec2026/kaplan89_parity_sweep/kaplan89_parity_synthesis.png)
