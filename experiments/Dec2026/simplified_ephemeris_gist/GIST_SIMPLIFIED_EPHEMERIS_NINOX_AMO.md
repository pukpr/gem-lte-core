# The Simplified Ephemeris: Hidden Lunisolar Forcing Manifolds for the Indo-Pacific (`NINOx`) and North Atlantic (`AMO`) Basins

## Executive Summary

A single, compact **simplified ephemeris** pipeline — implemented natively in Ada (`src/gem-zonal.adb`, `src/gem-lte-primitives.adb`) — generates the hidden lunisolar forcing manifold $R(t)$ that drives both the **equatorial Indo-Pacific (`NINOx`, `IODW`, `IODE`, `PDO`)** and **North Atlantic (`AMO`, `TNA`, `NAO`)** climate basins across 140+ years of raw monthly observations (`1882–2000` Train $\to$ `2000–2025` strictly blind holdout, `F9 = -1`, zero smoothing overlays).

Rather than fitting 50+ unconstrained tidal constituents or unbounded high-degree polynomials (`M⁴, M⁴N`), the simplified ephemeris reduces the astronomical input to **two pure Meeus lunar orbital coordinates** — reduced lunar distance $K(t) = r(t) / 400{,}000\text{ km}$ and lunar declination $\delta(t)$ — passed through a 3-point monthly stencil, a **bounded Jacobi-Anger phase coupling**, a sharp **annual solar impulse**, and an **AR(2) ocean-memory integrator** (`IIR_AR2`):

1. **Indo-Pacific (`NINOx` / `IOD` / `PDO`) — `TIDES=MEEUS_JA` (31 active constants, `mb = 0.01`, `O:Mt = 0`)**:
   - Uses a bounded **2-harmonic** Jacobi-Anger coupling and only **6 lunar cosines** (`Mf'`, `evective`, `Mm-`, `nodal/2`, `Mm+`, `nodal`).
   - One frozen shared manifold delivers blind `2000+` holdout correlations of **`NINO4 +0.632`** (`TR +0.694`), **`NINO3.4 +0.577`** (`TR +0.698`), **`PDO +0.557`** (`TR +0.559`), **`IODW +0.472`** (`TR +0.770`), and **`IODE +0.305`** (`TR +0.595`).
2. **North Atlantic (`AMO` / `TNA` / `NAO`) — `TIDES=MEEUS_JA_AMO` (54 bounded constants, active `O:Mt` 9.133 d centennial beat)**:
   - Upgrades the coupling to **bounded 3-harmonic** Jacobi-Anger (`+ C12 N²`) with **14 lunar cosines** (no `M²..M⁴` polynomial blowup, no `B21 |sin δ|` kink, no `N:Drac`), including explicit ter-monthly **`O:Mt` (`9.133 d`)**, which aliases under the annual impulse into the ~120-yr multidecadal staircase.
   - Reproduces the `na_forcing.xlsm::AMO` hidden manifold $R(t)$ to **`r = 0.99992`** (`rms = 0.0034`) and matches **both** multidecadal and rapid monthly excursions of `amo_ersst_vo.dat` simultaneously: **Raw `TR = +0.711 / HO = +0.260`**, **60-mo LP `TR = +0.947 / HO = +0.584`**, and **HP `< 5 yr` `TR = +0.479 / HO = +0.239`** (beating the 51p `MEEUS_NA` polynomial on every primary metric).
   - Transfers cleanly to **`TNA`** (raw `TR = +0.546 / Full = +0.609`; `MEEUS_JA_PA` rapid-excursion `HP HO = +0.468`) and **`NAO`** via the **forcing time derivative (`FORCE_DERIV=TRUE`, $dV/dt$)**: raw `HO = +0.203` (4.5× level), 60-mo LP `TR = +0.611 / HO = +0.662`, and 12-month delayed differential (`LEG_DIFF=12`) `TR = +0.377 / HO = +0.159`.

---

## 1. How the Simplified Ephemeris Generates the Hidden Forcing Manifold $R(t)$

Every index in both basins is driven by the exact same 5-stage deterministic pipeline:

1. **Pure Meeus Lunar Coordinates**: Evaluate lunar distance $K(t) = r(t)/400{,}000\text{ km}$ and declination $\delta(t)$ on the monthly grid (zero planetary tables, zero climate inputs).
2. **3-Point Monthly Stencils + Lunar Cosines**:
   - Distance channel: $M(t) = B_{15}(K_{t-1}-E_9) + B_{16}(K_t-E_9) + B_{17}(K_{t+1}-E_9) + \sum c_j \cos(2\pi f_j t + \phi_j)$
   - Declination shape (smooth, no $|\sin\delta|$ kink): $L(\delta) = B_{22}\cos(\delta + B_{23}) + B_{24}\cos(2\delta + B_{25})$
   - Declination channel: $N(t) = B_{18}L_{t-1} + B_{19}L_t + B_{20}L_{t+1} + \sum d_j \cos(2\pi g_j t + \psi_j)$
3. **Bounded Jacobi-Anger Phase Coupling**:
   - **Indo-Pacific (`MEEUS_JA`, 31 active constants)**:
     $$O_{\text{JA}}(t) = c_0 + \big(a_{N1}\cos(k_M M + \phi_{M1}) + a_{N2}\cos(2 k_M M + \phi_{M2})\big) N + a_M\sin(k_2 M + \phi_0) + c_{37}\cos(2\pi f_{Mf'} t + \phi_{37})$$
   - **North Atlantic (`MEEUS_JA_AMO`, 54 bounded constants)**: extends to 3 harmonics in $M$, adds $C_{12} N^2$ (bounded since $N$ is bounded), and activates the explicit ter-monthly cosine $c_{40}\cos(2\pi f_{M_t} t + \phi_{40})$ (`9.133 d`, $40 - f_{M_t} \approx 0.0088\text{ yr}^{-1} \implies \sim 113\text{–}121\text{ yr}$ beat) plus the 8 secondary lunar cosines needed to hold phase error $\text{rms}(R) < 0.004$ at AMO's high winding $k \approx 9.56$.
4. **Annual Solar Impulse + AR(2) Ocean-Memory Integrator (`Amplify` + `IIR_AR2`)**:
   $$u_t = \big(O(t) + B_3\big) \cdot B_5\,|\sin(\pi(t - B_6))|^{B_7}, \qquad R_t = u_t + B_8 R_{t-1} + C_8 R_{t-2}$$
   with an optional second impulse pole `mb = 0.01` for the Indo-Pacific manifold.
5. **LTE Winding Projection (Single-Leg Climate Output)**:
   Each climate index maps the shared hidden manifold $R(t)$ through its own small set of nonlinear windings $\sin(2\pi k_m R(t)), \cos(2\pi k_m R(t))$ (plus lag-6 thermocline quadrature `IR_LAG = 6`), or for atmospheric **NAO**, through the normalized forcing time derivative `FORCE_DERIV = TRUE` ($dV/dt$) or 12-month delayed differential (`LEG_DIFF = 12`).

![Hidden Lunisolar Forcing Manifolds: NINOx vs AMO Basins](https://raw.githubusercontent.com/pukpr/gem-lte-core/3fb4fdf/experiments/Dec2026/simplified_ephemeris_gist/fig0_manifolds_ninox_vs_amo.png)

---

## 2. Benchmark Summary Across All Indices (`1882–2000` Train $\to$ `2000+` Blind Holdout)

| Basin | Index (Lead) | Mode (`TIDES`) | Raw TR / Blind HO / Full | HP (`<5 yr`) TR / Blind HO | LP (`60-mo`) TR / Blind HO |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Indo-Pacific** | **`NINO4`** (`0 mo`) | `MEEUS_JA` (`mb=0.01`) | **+0.694 / +0.632 / +0.678** | **+0.680 / +0.564** | +0.733 / +0.787 |
| **Indo-Pacific** | **`NINO3.4`** (`0 mo`) | `MEEUS_JA` (`mb=0.01`) | **+0.698 / +0.577 / +0.675** | **+0.681 / +0.495** | +0.777 / +0.755 |
| **Indo-Pacific** | **`IODW`** (`2 mo`) | `MEEUS_JA` (`mb=0.01`) | **+0.770 / +0.472 / +0.838** | **+0.542 / +0.370** | +0.919 / +0.651 |
| **Indo-Pacific** | **`IODE`** (`6 mo`) | `MEEUS_JA` (`mb=0.01`) | **+0.595 / +0.305 / +0.660** | **+0.468 / +0.335** | +0.809 / +0.400 |
| **Indo-Pacific** | **`PDO`** (`0 mo`) | `MEEUS_JA` (`mb=0.01`) | **+0.559 / +0.557 / +0.557** | **+0.449 / +0.400** | +0.784 / +0.759 |
| **North Atlantic** | **`AMO` (`amo_ersst_vo`, `4.5 mo`)** | `MEEUS_JA_AMO` | **+0.711 / +0.260 / +0.651** | **+0.479 / +0.239** | **+0.947 / +0.584** |
| **North Atlantic** | **`TNA`** (`5 mo`) | `MEEUS_JA_AMO` / `MEEUS_JA_PA` | +0.546 / +0.019 / +0.609 | **+0.439 / +0.468** *(`JA_PA`)* | +0.845 *(Full)* |
| **North Atlantic** | **`NAO`** (`0 mo`, `dV/dt` & `D12`) | `MEEUS_JA_AMO` (`FORCE_DERIV` / `LEG_DIFF=12`) | **+0.225 / +0.203** *(`dV/dt`)* | **+0.377 / +0.159** *(`D12`)* | **+0.611 / +0.662** *(`LP dV/dt`)* |

---

## 3. Indo-Pacific Basin — Single-Leg Time Series (`TIDES=MEEUS_JA`, `mb = 0.01`)

### NINO4 (`TR = +0.694`, Blind `HO = +0.632`, `HP HO = +0.564`)
![NINO4 Single-Leg Fit](https://raw.githubusercontent.com/pukpr/gem-lte-core/3fb4fdf/experiments/Dec2026/simplified_ephemeris_gist/fig1_nino4.png)

### NINO3.4 (`TR = +0.698`, Blind `HO = +0.577`, `HP HO = +0.495`)
![NINO3.4 Single-Leg Fit](https://raw.githubusercontent.com/pukpr/gem-lte-core/3fb4fdf/experiments/Dec2026/simplified_ephemeris_gist/fig2_nino34.png)

### IODW — Western Indian Ocean Dipole Pole, Lead 2 mo (`TR = +0.770`, Blind `HO = +0.472`, `HP HO = +0.370`)
![IODW Single-Leg Fit](https://raw.githubusercontent.com/pukpr/gem-lte-core/3fb4fdf/experiments/Dec2026/simplified_ephemeris_gist/fig3_iodw.png)

### IODE — Eastern Indian Ocean Dipole Pole, Lead 6 mo (`TR = +0.595`, Blind `HO = +0.305`, `HP HO = +0.335`)
![IODE Single-Leg Fit](https://raw.githubusercontent.com/pukpr/gem-lte-core/3fb4fdf/experiments/Dec2026/simplified_ephemeris_gist/fig4_iode.png)

### PDO — Pacific Decadal Oscillation (`TR = +0.559`, Blind `HO = +0.557`, `LP HO = +0.759`, `HP HO = +0.400`)
![PDO Single-Leg Fit](https://raw.githubusercontent.com/pukpr/gem-lte-core/3fb4fdf/experiments/Dec2026/simplified_ephemeris_gist/fig5_pdo.png)

---

## 4. North Atlantic Basin — Single-Leg Time Series (`TIDES=MEEUS_JA_AMO` & `MEEUS_JA_PA`)

### AMO (`amo_ersst_vo.dat`, Lead 4.5 mo) — Simultaneous Multidecadal + Rapid Excursions (`Raw TR = +0.711 / HO = +0.260`, `LP TR = +0.947 / HO = +0.584`, `HP TR = +0.479 / HO = +0.239`)
![AMO ERSST VO Single-Leg Fit](https://raw.githubusercontent.com/pukpr/gem-lte-core/3fb4fdf/experiments/Dec2026/simplified_ephemeris_gist/fig6_amo_ersst_vo.png)

### TNA — Tropical North Atlantic, Lead 5 mo (`Raw TR = +0.546 / Full = +0.609`, Rapid Excursions `HP TR = +0.439 / Blind HO = +0.468`)
![TNA Single-Leg Fit](https://raw.githubusercontent.com/pukpr/gem-lte-core/3fb4fdf/experiments/Dec2026/simplified_ephemeris_gist/fig7_tna.png)

### NAO — North Atlantic Oscillation via Forcing Derivative (`FORCE_DERIV=TRUE`, $dV/dt$) & 12-Month Delayed Differential (`LEG_DIFF=12`)
![NAO Single-Leg Fit](https://raw.githubusercontent.com/pukpr/gem-lte-core/3fb4fdf/experiments/Dec2026/simplified_ephemeris_gist/fig8_nao.png)

---

## 5. Reproducibility Map
- **Native Ada implementation**: `src/gem-zonal.ads`, `src/gem-zonal.adb` (`Meeus_JA_Core`, `Meeus_JA_Def`, `Meeus_JA_PA_Def`, `Meeus_JA_AMO_Series`, `Meeus_JA_AMO_Def`), `src/gem-lte-primitives.adb` (`FORCE_DERIV`, `Amplify`, `IIR`), `src/gem-lte-primitives-shared.adb` (backward-compatible 31/33/54-entry `meeus_c` loading), documented in `MEEUS_C.md`.
- **Plot & metric generator**: `experiments/Dec2026/simplified_ephemeris_gist/generate_gist_plots.py`, `experiments/Dec2026/simplified_ephemeris_gist/summary_metrics.json`.
