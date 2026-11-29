# Appendix D: Unifying and Discriminating Oceanic, Atmospheric (QBO), and Solid-Body (Pole Tide / dLOD) Regimes

> Return to main evaluation: [lte_two_layer_stratified_modulation.md](../lte_two_layer_stratified_modulation.md)

This appendix synthesizes and discriminates three physically distinct domains that share the lunisolar/draconic clock in the GEM-LTE framework:
1. **Bounded Oceanic Two-Layer Modes** (`NINO*`, `PDO`, `AMO`, `TNA`, 89 Kaplan SST quads, steric MSL),
2. **Axisymmetric Atmospheric Stratospheric Modes** (the equatorial Quasi-Biennial Oscillation, `QBO`), and
3. **Solid-Body Earth Rotation & Pole Tide** (Length-of-Day `dLOD`, Chandler Wobble `CW`, and mid-latitude pole-tide response in `Baltic`, `88`, `PDO`, and `NAO`).

---

## D.1 The Shared Astronomical Backbone: Draconic $`27.2122\text{ d}`$ and Its Harmonics

The unifying element across all three domains is **stroboscopic (seasonal) aliasing of the lunar draconic month** ($`T_D = 27.212221\text{ d}`$, argument $`F = L - \Omega`$, frequency $`f_D = 365.2422 / 27.212221 = 13.42199\text{ cycles yr}^{-1}`$) and its harmonics against the solar annual/semiannual cycle.

### 1. Exact Aliasing Ladder (QBO vs. Chandler Wobble)

| Physical System | Symmetry of Lunar Drive | Seasonal Sampling Comb | Alias Frequency Formula | Period |
| :--- | :--- | :--- | :---: | :---: |
| **QBO** (Equatorial Stratosphere) | Linear / sign-sensitive ($`\sin\beta_{\mathrm{moon}} \propto \sin F`$) | Alternating-polarity semiannual equinox gate $`(-1)^n`$ | $`q = f_D - 13 = 0.42199\text{ yr}^{-1}`$ | **`2.370 yr`** (`28.4 mo`) |
| **Chandler Wobble / Pole Tide** (Solid Earth + Ocean) | Quadratic / sign-blind ($`\sin^2\beta_{\mathrm{moon}} \to \cos 2F`$, draconic fortnight $`2F = 13.6061\text{ d}`$) | Same-polarity annual / semiannual gate | $`f_{\mathrm{CW}} = 2f_D - 26 = 2q = 0.84398\text{ yr}^{-1}`$ | **`1.185 yr`** (`432.8 d`) |
| **6-Year Beat Pair** (CW & QBO $`2q`$ band) | Lunar perigee–node $`F - M'`$ (`6.00 yr`) vs. Annual $`-`$ CW (`6.41 yr`) | Folded annual/odd comb | $`\Delta f = 2q + (F - M') - 1 = 0.0107\text{ yr}^{-1}`$ | **`93 yr`** envelope |

- In the Ada solver ([gem-lte-primitives-refine.adb](../../src/gem-lte-primitives-refine.adb) and [gem.ads](../../src/gem.ads)), `CW_Freq` is literally computed from the draconic fortnight:

```math
f_{\mathrm{CW}} = \operatorname{frac}\left(\frac{Y}{T_D / 2}\right) \approx 0.8440\text{ cycles yr}^{-1}
```

- **Why the QBO selects draconic $`F`$ rather than tropical $`L`$**: As established in [qbo_tokamak.md](../qbo_tokamak.md), sampling the lunar declination (dominated by tropical month $`L = 27.3216\text{ d}`$) with an alternating semiannual comb aliases to `2.72 yr` (which fails on KIT radiosonde winds, $`r \approx 0.35`$), whereas sampling the Moon's **ecliptic latitude** ($`\beta_{\mathrm{moon}}`$, draconic $`F = 27.2122\text{ d}`$) aliases to `2.370 yr` (matching the observed `2.36 yr` period over 1953–2005 with $`r \approx 0.65\text{–}0.67`$).
- **Why the 93-year beat links CW and QBO**: As shown in [qbo_six_year_beat.md](../qbo_six_year_beat.md), the QBO's second harmonic $`2q = 0.8438\text{ yr}^{-1}`$ sits $`0.0107\text{ yr}^{-1}`$ from the folded lunar perigee–node line $`1 - (F - M') = 0.8332\text{ yr}^{-1}`$ (`p+N(6.0y)`, slot #26 in `POLY Z52`). Over 1966–2002, the QBO $`2q`$ relative phase drifts at $`-38\text{ to }-46^\circ/\text{decade}`$ at 30–70 hPa (matching the predicted $`-39^\circ/\text{decade}`$ within $`1\sigma`$) and passes an amplitude node around 2004–06, mirroring the CW's two-line 93-yr beat minima (1924–29 and 2017–22).

### 2. Crucial Discrimination in How the Tidal Potential Enters
- **Oceanic & Solid-Earth `dLOD` (`POLY Z52`)**: Governed by the **point-wise degree-2 gravitational tidal potential**, where the dominant zonal fortnightly/monthly lines are `Mf(2L)` (`13.6608 d`), `Mf_nod` (`13.6334 d`), `2F` (`13.6061 d`), `Mm` (`27.5545 d`), and `MSf` (`14.7653 d`), plus multi-year nodal/perigee lines (`18.61 y`, `8.85 y`, `6.00 y`). Here the pure 1st-order draconic line `D(F)` (`27.2122 d`) is tiny in the point-wise potential, while the **draconic fortnight `2F`** (`13.6061 d`) and **`Mf_nod`** carry substantial zonal torque directly observed in `dlod3.dat` (`dLOD1 = 0.962–0.996`).
- **Atmospheric QBO**: The degree-2 zonal-mean horizontal tidal acceleration is identically zero ($`\partial_\lambda V_{20} = 0`$), so the Moon **cannot** supply the QBO's momentum directly ([qbo_control.md](../qbo_control.md)). Instead, the equatorial stratospheric ring responds to the **whole-ring ecliptic-latitude crest** ($`\sin 5.145^\circ = 0.090`$, comparable to `Mf`'s `0.079`) acting as a **phase gate / pacing trigger** on vertically propagating tropical gravity/Kelvin/Rossby waves—analogous to ELM pacing in a tokamak.

---

## D.2 Structural Discrimination: Oceanic vs. Atmospheric (QBO) vs. Solid-Body Regimes

Although they share the same astronomical ephemeris, the fitted LTE parameters and governing PDEs **sharply separate** the three regimes rather than collapsing them into a single two-layer ocean model:

| Diagnostic Property | Oceanic Two-Layer (`ATL4`, `IP3`, `IP6`, 89 SST Quads) | Atmospheric `QBO` (`qbo30`, `qbo50`, `qbo9`) | Solid-Body Earth (`CW` / `dLOD`) |
| :--- | :--- | :--- | :--- |
| **Domain Geometry** | Bounded 3D basins with continental sidewalls (Rossby/Kelvin reflections) | Axisymmetric ($`m = 0`$) periodic equatorial stratospheric ring (no sidewalls) | Global oblate elastic mantle + fluid core + surface fluid load |
| **Governing Dynamics** | 2-layer stratified shallow-water waveguide + thermal inertia | Tokamak/RFP-like edge reversal + downward advection–diffusion ($`\partial_t u = -w\partial_z u + \eta\partial_{zz} u - u/\tau_d`$) | High-$`Q`$ Eulerian free-nutation resonator ($`Q \approx 32\text{–}85`$) + axial torque balance |
| **Fitted `besk` ($`k_{\mathrm{bes}}`$)** | **`0.200–0.201`** (ATL), **`0.231`** (IP) | **`0.0000`** (`NM = 1`; no 2-layer Bessel folding!) | N/A (single narrow resonance at `0.844 /yr`) |
| **Modulation Depth $`\beta_1`$** | **`3.31 – 4.07`** (strong wideband FM, $`z_k`$ up to `21.4 rad`) | **`0.32 – 0.34`** (weak modulation, single wavenumber `ltep ≈ -0.111`) | Small-amplitude narrowband excitation |
| **12-Month Lag `IR`** | **Universally NEGATIVE** (`-0.02` to `-0.60`): multi-year cold-side persistence (`IR_SIDE = -1`) | **Universally POSITIVE** (`+0.52` to `+0.79`): short-memory alternating reversal | Resonant memory ($`Q \approx 32\text{–}85`$, decay ~10–25 yr) |
| **Memory Character** | High thermal inertia (~100–140 yr arched `F_pre` envelope) | **Kick-dominated relaxer** ($`\tau_i \approx 0.76\text{ yr}`$, only 52% survives per half-year) | High-$`Q`$ integrator (accumulates many small kicks; feedback-controllable) |
| **Energy / Momentum Role of Tides** | Direct angular-momentum exchange (`dLOD` `r = 0.96–0.996`) + basin pacing | **Gate / trigger only** on wave-driven momentum (`0` zonal tidal torque) | Counter-torque $`\sim 10^{-4}\text{–}10^{-3}`$ of lunar torque |

### Why the Two-Layer Oceanic Ansatz Does *Not* Describe the QBO
Fitting `qbo30`, `qbo50`, and `qbo9` yields **`besk = 0.0000`**, **`n_k = 1`**, and **`IR = +0.52 to +0.79`**—the exact structural opposite of the oceanic two-layer regime (`besk ≈ 0.20–0.23`, `beta_1 ≈ 4.0`, `IR < 0`). Physically, the QBO has **no continental boundaries** to sustain standing basin eigenmodes and **no thermocline-like two-layer speed folding**; its dynamics are governed by vertical wave–mean-flow interaction (Holton–Lindzen) paced by a semiannual draconic gate.

---

## D.3 Deep Connection to the Pole Tide (`Baltic`, `88`, `PDO`, `NAO`): The $`\sin(2\theta)`$ Latitude Test

Where the solid-body Chandler Wobble **does** couple directly back into the ocean and regional climate indices is through the **equilibrium and dynamic ocean pole tide**. Polar motion $`(m_1(t), m_2(t))`$ perturbs Earth's centrifugal potential by:

```math
\Phi_{\mathrm{pole}}(\theta, \lambda, t) = -\frac{1}{2}\Omega^2 r^2 \sin(2\theta) \Big(m_1(t)\cos\lambda + m_2(t)\sin\lambda\Big)
```

where $`\theta`$ is latitude and $`\lambda`$ is longitude. This makes a sharp, falsifiable spatial prediction: **pole-tide amplitude must peak at mid-latitudes ($`\theta = \pm 45^\circ`$, $`|\sin 2\theta| = 1`$) and vanish at the equator ($`\theta = 0^\circ`$, $`\sin 2\theta = 0`$)**.

### Quantitative Verification from Fitted `POLY Z52` `CW` Coefficients (`cw1`, `cw2` at `0.844 /yr`)

Evaluating the fitted Chandler-wobble sinusoid amplitude $`|A_{\mathrm{CW}}| = \sqrt{\mathrm{cw1}^2 + \mathrm{cw2}^2}`$ relative to each series' standard deviation $`\sigma`$ and annual-cycle amplitude $`|A_{\mathrm{ann}}|`$:

| Index / Station | Typical Latitude $`\theta`$ | $`\vert \sin 2\theta\vert `$ | Series $`\sigma`$ | Fitted $`\|A_{\mathrm{CW}}\|`$ | CW RMS / $`\sigma`$ | Ratio $`\|A_{\mathrm{CW}}\| / \|A_{\mathrm{ann}}\|`$ | Physical Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Baltic`** (`ATL4`) | $`55^\circ\text{–}65^\circ\text{ N}`$ | `0.77 – 0.94` | `64.96` | **`11.886`** | **`12.9%`** | **`3.60×`** | Semi-enclosed mid-latitude sea (known enhanced pole tide) |
| **`88`** (Baltic/North Sea MSL) | $`\sim 55^\circ\text{–}60^\circ\text{ N}`$ | `0.87 – 0.94` | — | **`2.696`** | — | **`1.04×`** | Direct Baltic/North Sea pole-tide MSL response |
| **`PDO`** (`IP3`) | $`30^\circ\text{–}55^\circ\text{ N}`$ | `0.87 – 1.00` | `1.163` | **`0.1385`** | **`8.4%`** | **`3.47×`** | Mid-latitude North Pacific (peak of $`\sin 2\theta`$) |
| **`NAO`** (`ATL4`) | $`38^\circ\text{–}65^\circ\text{ N}`$ | `0.77 – 0.97` | `0.536` | `0.0156` | `2.1%` | `0.71×` | Atmospheric dipole coupled to Atlantic/Baltic manifold |
| **`AMO`** (`ATL4`) | $`0^\circ\text{–}60^\circ\text{ N}`$ | Basin-avg | `2.090` | `0.0579` | `2.0%` | `0.26×` | Whole-basin SST average (partially averages out $`\sin 2\theta`$) |
| **`NINO4`** (`IP3`) | $`5^\circ\text{ S–}5^\circ\text{ N}`$ | **`0.00 – 0.17`** | `0.576` | `0.0174` | **`2.1%`** | `1.21×` | Equatorial node of $`\sin 2\theta`$ |
| **`TNA`** (`ATL4`) | $`5^\circ\text{–}25^\circ\text{ N}`$ | `0.17 – 0.77` | `0.398` | `0.0065` | **`1.2%`** | `0.26×` | Low-latitude tropical Atlantic |
| **`IODE`** (`IP3`) | $`10^\circ\text{ S–}0^\circ`$ | **`0.00 – 0.34`** | `0.317` | `0.0051` | **`1.1%`** | `0.22×` | Equatorial node of $`\sin 2\theta`$ |

### Physical Interpretation for `Baltic`, `88`, `PDO`, and `NAO`
1. **Baltic & North Sea (`Baltic`, `88`)**: The shallow, semi-enclosed Baltic and North Sea basins are classic textbook sites of an **amplified non-equilibrium ocean pole tide** (Miller & Wunsch 1973; Trupin & Wahr 1990; O'Connor et al. 2000), driven both by the direct $`\sin(2\theta)`$ centrifugal potential and by Chandler-frequency atmospheric pressure/wind forcing over the North Atlantic. Our `POLY Z52` fits recover a massive `0.844 /yr` pole-tide signal in `Baltic` (`12.9%` of total RMS, `3.6×` its annual cycle) and `88` (`1.04×` its annual cycle) with **zero tuning of the frequency** (fixed a priori to the draconic-fortnight alias).
2. **North Pacific (`PDO`)**: Similarly sits right across the $`45^\circ\text{ N}`$ maximum of $`\sin(2\theta)`$, exhibiting an `8.4%` RMS Chandler component (`3.5×` its annual cycle), whereas equatorial `NINO4` and `IODE` drop to `1.1%–2.1%` right at the $`\sin(2\theta) = 0`$ node.
3. **Role of `NAO`**: `NAO` itself has a modest direct `CW` sinusoid (`2.1%` of RMS), yet shares the **exact Atlantic oceanic manifold** (`besk = 0.2006`) with `Baltic`, `88`, `AMO`, and `TNA` (`ATL_EUR_MSL4` achieves `NAO +0.77/+0.67`, `Baltic +0.73/+0.24`, `88 +0.78/+0.42`). Physically, the North Atlantic winter jet (`NAO`) acts as the **atmospheric coupler** transmitting oceanic/pole-tide variability between the open North Atlantic, the Baltic Sea, and European coastal sea level.

---

## D.4 Limits of Unification: Why Atmospheric Shocks Break Phase Lock

A rigorous unification must also identify where the shared astronomical clock **stops** governing the dynamics. As demonstrated in [cw_qbo_timeline.md](../cw_qbo_timeline.md):
- The 2016 and 2020 QBO disruptions **bracket** the Chandler Wobble's anomalous-phase interval (`2015–2020`) after its `2010–2015` amplitude collapse (`112 -> 16 mas`).
- However, the **comb-timing phase-ratio test** (a shift $`\Delta t`$ in the seasonal gate must rotate CW forcing by $`2\times`$ the QBO rotation, $`360 \cdot 26 \Delta t`$ vs. $`360 \cdot 13 \Delta t`$) succeeds only in `2010–16` and misses by `65°–90°` in `2005–10`, `2016–19`, and `2019–27` (overall chance level).
- **Conclusion**: The `2010–2020` anomaly was **not** a drift in the astronomical clock, but a **shared extratropical atmospheric Rossby-wave momentum event** that simultaneously injected an out-of-schedule pulse (`+2.7σ` at `2016.15`) into the kick-dominated QBO and disrupted the atmospheric angular-momentum excitation of the Chandler Wobble.

### Unified Three-Tier Physical Architecture

```mermaid
flowchart TD
    A["Astronomical Pacemaker: Draconic F (27.2122 d), 2F (13.6061 d), Mf, Mm, N (18.61 y)"]
    A -->|"Degree-2 zonal torque (dLOD r=0.96-0.996)"| B["Oceanic 2-Layer Basins (ATL besk=0.201, IP besk=0.231, wideband FM, IR<0)"]
    A -->|"Even/sign-blind 2F alias (0.844/yr = 432.8 d)"| C["Solid-Body Chandler Wobble (Q=32-85) & Pole Tide"]
    A -->|"Odd/alternating F equinox gate (0.422/yr = 2.370 yr)"| D["Atmospheric QBO Ring (besk=0, kick-dominated, IR>0)"]
    C -->|"sin(2*lat) Pole Tide peak (45-60N)"| E["Mid-Latitude Response: Baltic (12.9% RMS), 88 MSL, PDO (8.4% RMS)"]
    B <-->|"Ocean-Atmos Coupling (NAO, Bjerknes)"| E
    D <-->|"Extratropical Rossby-Wave / AAM Shocks (2016, 2020)"| C
```

In summary: **do not force the QBO into the two-layer oceanic `Apply_Bessel` ansatz**, and **do not treat the oceanic `dLOD` tide as identical to the QBO's whole-ring ecliptic-latitude gate**. Instead, unify them at the level of the **shared draconic/lunisolar clock and solid-Earth angular-momentum backbone** (`dLOD` + `CW`), while cleanly discriminating their fluid waveguides (bounded 2-layer oceanic basins vs. axisymmetric stratospheric ring) and explicitly incorporating the **$`\sin(2\theta)`$ pole-tide bridge** for mid-latitude oceanic/shelf/ice indices (`Baltic`, `88`, `PDO`, `NAO`).
