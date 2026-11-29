# Appendix F: Baltic Rapid Cycling — Direct Pole Tide vs. High-Winding Spectral Allocation

> Return to main evaluation: [lte_two_layer_stratified_modulation.md](../lte_two_layer_stratified_modulation.md)

The champion Atlantic fit (`Dec2026/baltic_070_poly`, `POLY Z52`, `F9=1`, `IR_SIDE=0`) achieves **`Tr = +0.703`** and **`HO (1960–1970) = +0.287`** (`5/5` positive 10-year rolling CV folds, Mean OOS `+0.203`) on `baltic_3pt_na.dat`—notably capturing a rapid zero-crossing cadence nearly **3× faster** than equatorial Pacific `NINO4`. This appendix decomposes that rapid cycling quantitatively and explains from first-principles GFD why the **Chandler-wobble pole tide (`0.844 /yr`)** enters **linearly and directly**, whereas the **fortnightly/monthly lunisolar tides** enter **nonlinearly through the winding spectrum**.

---

## F.1 Quantitative Characterization of Rapid Zero-Crossing Cycling (`1950–2020`)

Comparing the zero-crossing rate (mean-centered sign reversals per decade) of `baltic_3pt_na.dat` (`baltic_070_poly`, Leg 2) against `NINO4` (`ip3_z52_poly`, Leg 1) over the common 70-year window `1950–2020`:

| Series / Component | RMS | Zero-Crossings / Decade | Physical Role |
| :--- | :---: | :---: | :--- |
| **`NINO4` Obs / Model** | `0.63 / 0.37` | `11.3 / 7.0` | Interannual equatorial Pacific baseline |
| **`Baltic` Obs (`baltic_3pt_na.dat`)** | `57.23` | **`18.0`** (`2.6×` `NINO4` model) | Observed rapid mid-latitude cycling |
| **`Baltic` Full Model (`baltic_070_poly`)** | `36.38` | **`19.4`** (`2.8×` `NINO4` model) | Closely reproduces observed cycling rate |
| `Baltic` LOW windings ($`\vert m\vert \le 4\times`$) alone | `34.84` | **`9.1`** | Similar to `NINO4`; cannot explain rapid cycling |
| `Baltic` CW pole tide (`0.844 /yr`) alone | `8.41` | **`16.9`** | Matches the ~17–18 /dec cadence on its own |
| `Baltic` Full Model **minus CW (`0.844 /yr`)** | `37.8–39.6` | **`17.4–17.7`** | Drops by only ~`1.7–2.0 /dec`; high windings sustain rapid cycling |

---

## F.2 Power Spectrum & Held-Out Ablation (`1950–2020`)

Direct FFT spectral partitioning of the `Baltic` model (`lte_results.2.csv`) against `baltic_3pt_na.dat` reveals **both mechanisms working together**:

| Frequency Band | Model Variance | Obs Variance | Dominant Source |
| :--- | :---: | :---: | :--- |
| **Decadal (`< 0.20 /yr`, `> 5 yr`)** | `23.0%` | `16.7%` | Low windings + **#2 discrete peak at `0.157 /yr` (`6.37 yr`, `6.9%`)** = exact Annual $`-`$ CW beat (`6.41 yr`) |
| **ENSO-like (`0.20–0.55 /yr`)** | `24.0%` | `29.1%` | Low/mid windings (`1x–4x`, `9x`) |
| **Sub-annual (`0.55–0.78 /yr`)** | `10.2%` | `12.0%` | Mid/high windings |
| **Pole Tide / CW (`0.78–0.91 /yr`)** | **`12.8%`** | **`9.4%`** | **#1 single discrete peak at `0.842 /yr` (`1.19 yr`, `8.7%`)** = Chandler wobble / pole tide (`0.844 /yr`) |
| **Annual + Fast (`> 0.91 /yr`)** | **`30.0%`** | **`32.7%`** | **High windings (`9x, 15x, 21x, 24x, 31x, 36x, 39x, 41x, 42x`)** (e.g., `9x` $`A = 33.6`$, `36x` $`A = 22.5`$) |

### Held-Out (`1960–1970`) Ablation Test

| Model Variant | Train CC | Held-Out CC (`1960–1970`) | Conclusion |
| :--- | :---: | :---: | :--- |
| **Full `Baltic` Model** | **`+0.703`** | **`+0.287`** | Baseline champion |
| Full **minus CW (`0.844 /yr`)** | `+0.688–0.698` | `+0.236–0.263` | Pole tide contributes genuine OOS skill (`+0.02` to `+0.05`) |
| Full **minus HIGH windings (`15x–42x`)** | `+0.596–0.688` | `+0.224–0.240` | High windings also contribute genuine OOS skill (`+0.05` to `+0.06`) |
| Full **minus LOW windings (`<= 4x`)** | `+0.455` | `+0.104` | Low windings carry the decadal envelope |

**Diagnostic synthesis**: The pole tide (`0.844 /yr`) is the **single strongest discrete spectral line** (`8.7%`, with its `6.4 yr` annual beat as the #2 line at `6.9%`), while the **high windings (`9x–42x`) carry the larger total share of rapid variance (`30.0%` above `0.91 /yr`, matching `32.7%` observed)**. Removing either component degrades out-of-sample skill.

---

## F.3 First-Principles GFD Rationale: Why Pole Tide Is Linear While Other Tides Are Nonlinear Windings

Why does the pole tide enter Baltic MSL **directly as a linear sinusoid** (`cw1*sin + cw2*cos`), whereas the fortnightly and monthly lunisolar tides (`Mf`, `2F`, `Mm`, `MSf`, `Mt`) enter only through **nonlinear winding spectral allocation** $`\sum_j A_j \sin(2\pi m_j \tilde{F} + \psi_j)`$? Three reinforcing physical mechanisms govern this split:

### 1. Timescale Separation & Hydraulic Low-Pass Filtering by the Danish Straits
- **Pole Tide (`T = 433 d = 14.2 mo`, `0.844 /yr`)**: The Chandler wobble perturbs Earth's centrifugal potential

```math
\Phi_{\mathrm{pole}}(\theta, \lambda, t) = -\frac{1}{2}\Omega^2 r^2 \sin(2\theta)\Big(m_1(t)\cos\lambda + m_2(t)\sin\lambda\Big)
```

  **already at an interannual period**—two orders of magnitude slower than the ~1-week barotropic adjustment time of the North Atlantic–North Sea–Baltic system. Sea level responds **directly and linearly** via the self-consistent equilibrium pole tide,

```math
\eta_{\mathrm{pole}}(\theta, \lambda, t) \approx -\frac{1 + k_2 - h_2}{g} \Phi_{\mathrm{pole}}(\theta, \lambda, t)
```

  further amplified dynamically in the shallow North Sea and Baltic Sea by basin geometry and co-evolving sea-level pressure adjustment at the Chandler frequency (Miller & Wunsch 1973; Trupin & Wahr 1990; O'Connor et al. 2000). **No aliasing or nonlinear down-conversion is required.**
- **Fortnightly/Monthly Lunisolar Tides (`9–28 d`)**: These periods are far too fast to appear directly in interannual Baltic MSL. Moreover, the narrow, shallow Danish Straits (Kattegat/Belt Sea) act as a **hydraulic low-pass filter** that strongly attenuates sub-monthly barotropic ocean tides (direct astronomical tides inside the Baltic are only a few centimeters). For `Mf`, `Mm`, and `Mt` to influence Baltic sea level on interannual–decadal timescales, they **must** pass through a **nonlinear frequency down-conversion pathway**: seasonal barotropic-to-baroclinic gating into the slow open-Atlantic manifold $`\tilde{F}(t)`$ and its wideband winding spectrum, which couples into Baltic water volume via North Atlantic barotropic/pressure adjustment (`NAO` and `Baltic` co-evolve on the same Atlantic $`k_{\mathrm{bes}} \approx 0.200`$ manifold rather than one acting as an exogenous wind driver).

### 2. Mid-Latitude $`\sin(2\theta)`$ Amplification
The Baltic Sea ($`55^\circ\text{–}65^\circ\text{ N}`$) sits directly near the mid-latitude peak of $`\vert\sin(2\theta)\vert \approx 0.77\text{–}0.94`$, maximizing the direct centrifugal pole-tide load (in sharp contrast to equatorial indices `NINO4` and `IODE`, where $`\sin(2\theta) \to 0`$ and fitted CW RMS drops to `1.1%–2.1%`; cf. [Appendix D.3](app_d_ocean_atmos_solid_earth_unification.md#d3-deep-connection-to-the-pole-tide-baltic-88-pdo-nao-the-sin2theta-latitude-test)).

### 3. Vertical-Mode Partition (Barotropic Direct vs. Baroclinic Nonlinear)
In the two-layer sea-level decomposition ([Appendix C.3](app_c_empirical_audit_indices_sst_msl.md#c3-mean-sea-level-msl-tide-gauges-brestexcl-88-111-155)),

```math
\eta_1(x, t) = \eta_{\mathrm{BT}}(x, t) - \frac{\Delta\rho}{\rho_2} h_1(x, t) + \eta_{\mathrm{GIA+SLR}}(t)
```

- The **pole tide** is a **barotropic ($`\eta_{\mathrm{BT}}`$)** global centrifugal equilibrium load acting directly on the free surface at `0.844 /yr`, so it enters **additively and linearly** alongside the direct annual/semiannual cycle.
- The **winding spectrum** $`\sum_j A_j \sin(2\pi m_j \tilde{F} + \psi_j)`$ represents the **baroclinic / coupled ocean–atmosphere mode ($`h_1`$)** of the open North Atlantic, where finite-amplitude stratification and seasonal phase-locking allocate tidal energy across nonlinear Bessel-modulated windings—and where high harmonics (`9x–42x`) supply the sharp sub-annual/annual variability transmitted into the Baltic basin.
