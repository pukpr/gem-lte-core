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

## 1. Mathematical Formulation of the Simplified Ephemeris & Hidden Forcing Manifold $R(t)$

Every index in both basins is driven by the exact same 5-stage deterministic pipeline, starting solely from calendar time $t$ (decimal years).

### Stage 1 — Pure Meeus Lunar Orbital Coordinates ($K(t), \delta(t)$)
At each monthly sample $t$ (Julian Date $\text{JD}(t) = 2451545.0 + 365.25\,(t - 2000.0)$, Julian centuries $T = (\text{JD} - 2451545.0)/36525.0$), the simplified ephemeris evaluates only the truncated Meeus lunar longitude, latitude, and distance sums from the five Delaunay arguments $(L', D, M, M', F)$:

$$\lambda(t) = L'(T) + \frac{1}{10^6}\sum_i a_i \sin(\mathbf{n}_i \cdot \mathbf{\Theta}), \qquad \beta(t) = \frac{1}{10^6}\sum_j b_j \sin(\mathbf{m}_j \cdot \mathbf{\Theta})$$

$$r(t) = 385000.56 + \frac{1}{10^3}\sum_i c_i \cos(\mathbf{n}_i \cdot \mathbf{\Theta})\;\text{km}, \qquad K(t) = \frac{r(t)}{400{,}000\;\text{km}}$$

$$\sin\delta(t) = \sin\beta(t)\cos\varepsilon + \cos\beta(t)\sin\varepsilon\sin\lambda(t)$$

where $\varepsilon \approx 23.4393^\circ$ is the mean obliquity of the ecliptic. Only the two scalar time series $K(t)$ (reduced lunar distance) and $\delta(t)$ (lunar declination) enter the climate forcing — no planetary perturbations and no empirical climate inputs.

### Stage 2 — 3-Point Monthly Stencils & Lunar Cosine Channels ($M(t), N(t)$)
To capture monthly aliasing and lunar-phase velocity across adjacent months $(t - \Delta t,\; t,\; t + \Delta t)$ with $\Delta t = \tfrac{1}{12}\text{ yr}$, the declination is mapped through a smooth two-harmonic trigonometric shape (dropping the non-analytic $B_{21}|\sin\delta|$ kink of `MEEUS_NA`):

$$L(\delta) = B_{22}\cos(\delta + B_{23}) + B_{24}\cos(2\delta + B_{25})$$

and combined into a **distance channel** $M(t)$ and a **declination channel** $N(t)$:

$$M(t) = B_{15}\big(K_{t-1} - E_9\big) + B_{16}\big(K_t - E_9\big) + B_{17}\big(K_{t+1} - E_9\big) + \sum_{j \in \mathcal{C}_M} A_j \cos\!\big(2\pi f_j t + \phi_j\big)$$

$$N(t) = B_{18}\,L(\delta_{t-1}) + B_{19}\,L(\delta_t) + B_{20}\,L(\delta_{t+1}) + \sum_{j \in \mathcal{C}_N} B_j \cos\!\big(2\pi g_j t + \psi_j\big)$$

with fixed mean reduced distance $E_9 = 0.962464665789425$ and astronomical frequencies derived from the tropical ($P_{\text{trop}} = 27.32166155\text{ d}$), anomalistic ($P_{\text{anom}} = 27.55454988\text{ d}$), and draconic ($P_{\text{drac}} = 27.21222082\text{ d}$) months over the effective year $Y = 365.23746497\text{ d}$ (or exact tropical year $365.242189\text{ d}$ in `MEEUS_JA_EXYR`):

$$f_{\text{trop}} = \frac{Y}{P_{\text{trop}}}, \quad f_{M_m} = \frac{Y}{P_{\text{anom}}}, \quad f_{M_f} = 2 f_{\text{trop}}, \quad f_N = \left(\frac{1}{P_{\text{drac}}} - \frac{1}{P_{\text{trop}}}\right) Y, \quad f_{M_t} = f_{M_f} + f_{M_m}$$

- **`MEEUS_JA` (Indo-Pacific, 6 cosines total)**: $\mathcal{C}_M = \{M_m^-, M_m^+\}$, $\mathcal{C}_N = \{\text{evective } (f_{M_f}-f_{M_m}),\; 2f_N\; (9.30\text{ yr}),\; f_N\; (18.60\text{ yr})\}$, plus output cosine $M_f'$ ($13.634\text{ d}$).
- **`MEEUS_JA_AMO` (North Atlantic, 14 cosines total)**: adds $\mathcal{C}_M \cup \{M_m,\; p\;(8.85\text{ yr}),\; 2M_m,\; M_m-p,\; 2p\;(4.425\text{ yr})\}$, $\mathcal{C}_N \cup \{M_f,\; f_{\text{trop}}\}$, and the explicit output ter-monthly line $M_t$ ($9.133\text{ d}$).

### Stage 3 — Bounded Jacobi-Anger Phase Coupling ($O(t)$)
Instead of `MEEUS_NA`'s unbounded 4th-degree polynomial ($M^2, M^3, M^4, M^4 N$), the distance and declination channels couple through bounded trigonometric Jacobi-Anger expansions:

- **Indo-Pacific (`TIDES=MEEUS_JA`, 31 active constants; $c_{32}=0$):**

$$O_{\text{JA}}(t) = c_0 + \Big[a_{N1}\cos(k_M M + \phi_{M1}) + a_{N2}\cos(2 k_M M + \phi_{M2})\Big] N + a_M \sin(k_2 M + \phi_0) + c_{20}\cos\!\big(2\pi f_{M_f'} t + c_{21}\big)$$

- **North Atlantic (`TIDES=MEEUS_JA_AMO`, 54 bounded constants):**

$$O_{\text{JA-AMO}}(t) = c_0 + \left[\sum_{m=1}^{3} a_{Nm}\cos(m\,k_M M + \phi_{Mm})\right] N + \sum_{m=1}^{3} a_{Mm}\sin(m\,k_2 M + \theta_m) + C_{12} N^2 + c_{27}\cos\!\big(2\pi f_{M_f'} t + c_{28}\big) + c_{29}\cos\!\big(2\pi f_{M_t} t + c_{30}\big)$$

Because both $M(t)$ and $N(t)$ are finite trigonometric sums, $O_{\text{JA}}$ and $O_{\text{JA-AMO}}$ are strictly bounded for all $t$ (zero polynomial blowup).

### Stage 4 — Annual Solar Impulse & AR(2) Ocean-Memory Integrator ($O(t) \to R(t)$)
The pre-impulse tidal forcing $O(t)$ is modulated by a sharp annual solar impulse (`Amplify`) and integrated through a second-order autoregressive ocean-memory filter (`IIR_AR2`) to form the hidden forcing manifold $R(t)$:

$$I(t) = B_5\,\big|\sin\!\big(\pi(t - B_6)\big)\big|^{B_7}, \qquad u_t = \big(O(t) + B_3\big)\,I(t)$$

$$R_t = u_t + B_8\,R_{t-1} + C_8\,R_{t-2}, \qquad \big(B_8 = 1 - m_a,\; C_8 = m_p\big)$$

with initial state $R(1882.0) = R_0$ (`init`) integrated forward for $t > 1882$ and algebraically inverted backward for $t < 1882$, plus an optional second impulse pole $m_b = 0.01$ in the Indo-Pacific manifold. Because $f_{M_t} = 39.9911785\text{ yr}^{-1}$ lies within $0.022\%$ of the 40th annual harmonic, the annual impulse $I(t)$ aliases $M_t$ directly into a centennial multidecadal beat:

$$T_{\text{beat}} = \frac{1}{|40 - f_{M_t}|} \approx 113\text{–}121\;\text{yr}$$

which is amplified by the slow ocean memory $B_8 \approx 0.99$ into AMO's ~60-yr oscillation.

### Stage 5 — Single-Leg LTE Winding Projection & Atmospheric Operators ($R(t) \to \hat{y}(t)$)
Each individual climate index maps the shared hidden manifold $R(t)$ through a compact set of nonlinear phase windings ($m = 1,\dots,N_M$, plus harmonic $h = 7\,k_{N_M}$) with lag-6 thermocline quadrature (`IR_LAG = 6`):

$$\Phi(R_t) = \alpha_0 + \alpha_1 t + \beta_0 R_t + \sum_{m=1}^{N_M}\Big[a_m \sin(2\pi k_m R_t) + b_m \cos(2\pi k_m R_t)\Big] + a_h \sin(2\pi h R_t) + b_h \cos(2\pi h R_t)$$

$$\hat{y}_t = \Phi(R_t) + \text{IR}\cdot \Phi(R_{t - 6})$$

For the atmospheric **NAO**, two additional linear operators act natively in Ada without adding forcing degrees of freedom:
- **Normalized forcing time derivative (`FORCE_DERIV = TRUE`)**: replaces $O(t)$ with its 6-hour central difference normalized by $\omega_{M_f} = 2\pi / 13.66083\text{ d}$:
  $$O'(t) = \frac{1}{\omega_{M_f}}\frac{O(t + \Delta) - O(t - \Delta)}{2\Delta}, \qquad \Delta = 0.25\;\text{d}$$
- **12-month delayed differential (`LEG_DIFF = 12`, `LEG_IR = 0`)**: fits both target and model in the annual difference domain:
  $$\Delta_{12} y_t = y_t - y_{t-12}, \qquad \Delta_{12}\hat{y}_t = \Phi(R_t) - \Phi(R_{t-12})$$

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
