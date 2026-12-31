# Dual-Channel Post-FM Tidal Supermodel: SOI & PDO 2-Leg Co-Fit Substantiation

This standalone report documents the discovery and cross-basin substantiation of an **orthogonal second FM-modulated tidal channel** in the Pacific climate system, combining:

1. **Channel 1 ($`R_{\mathrm{SOI}}`$, Exact Native Ada `MEEUS_NA`):** `82.0%` fortnightly ($`M_f`$, `13.66 d`) daily tidal carrier integrated through an AR(2) annual-impulse staircase ($`\tau = 16.7\text{ yr}`$), with `MATHIEU_ANN` annual modulation and post-winding oceanic inertia (`IR lag=2`).
2. **Channel 2 ($`D_{\mathrm{MLR}}`$, MLR Draconic-Monthly):** `95.4%` monthly (`Draconic 27.21 d` / `Tropical 27.32 d` / `Mm 27.55 d`) daily tidal carrier integrated through a leaky annual/biennial staircase ($`\tau = 56\text{ yr}`$), nearly perfectly orthogonal to Channel 1 on a daily grid ($`r = -0.0085`$).

Because both staircases are passed through sinusoidal windings $`\sin(2\pi k R)`$ and $`\cos(2\pi k R)`$, each channel is **phase/frequency-modulated (FM)** by its slowly varying manifold. Combining the two channels **post-FM** avoids destructive cross-modulation ($`\sin(k(R_1 + R_2))`$):

$$
\hat{y}(t) = M_{\mathrm{Ch1}}\big(R_{\mathrm{SOI}}(t)\big) + M_{\mathrm{Ch2}}\big(D_{\mathrm{MLR}}(t)\big)
$$

---

## 1. Why Single-Manifold SOI Refinement Saturates — and Only Channel 2 Breaks Through

Evaluating 6 candidate refinement paths on top of Exact Native Ada SOI (`+ MATHIEU_ANN + IR lag=2`, `Full r = 0.7665`, `Strict Blind 1940–1970 CV = 0.6749`, `N = 1,606` months, `1883.7–2017.4`) shows that **no narrowband temporal peak exceeds the Bonferroni $`p = 0.05`$ threshold** above the AR(2) red-noise null ($`\phi_1 = +0.780`$, $`\phi_2 = -0.207`$), and **every single-manifold extension fails strict blind `1940–1970` CV**:

| Candidate Refinement Path (added on top of `B1` `0.7665`) | `+DOF` | Full `r` | `SSE` | Train `r` | **Blind `1940–70` CV** | **`ΔCV40`** | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `B0`. Exact Ada `7w` Baseline (`0.7501`) | — | `0.7501` | `1748.6` | `0.7695` | `0.6524` | — | Reference |
| `B1`. `+ MATHIEU_ANN + IR (lag=2)` | `0` | `0.7665` | `1649.4` | `0.7832` | `0.6749` | `+0.0000` | Single-manifold ceiling |
| `P2a`. Causal Oceanic FIR Kernel (`lags 1, 3..6`) | `+5` | `0.7680` | `1640.3` | `0.7854` | `0.6737` | `-0.0013` | Saturated by `IR lag=2` |
| `P2b`. Lagged + Semiannual Mathieu | `+4` | `0.7707` | `1623.7` | `0.7881` | `0.6741` | `-0.0009` | Saturated by `MATHIEU_ANN` |
| `P3`. ENSO Skewness / Volterra ($`M^2, M^3, M \cdot M_{-2}`$) | `+3` | `0.7669` | `1646.8` | `0.7839` | `0.6718` | `-0.0031` | Overfits slightly |
| `P4`. Manifold Velocity / Hysteresis ($`dR/dt`$) | `+4` | `0.7684` | `1638.0` | `0.7862` | `0.6679` | `-0.0070` | Overfits |
| `P6`. Best Residual Winding ($`k = 5.50`$) | `+2` | `0.7690` | `1634.0` | `0.7885` | `0.6610` | `-0.0139` | Pure noise |
| `P7`. Combined Single-Manifold (`P2+P3+P4`) | `+16` | `0.7740` | `1603.3` | `0.7928` | `0.6655` | `-0.0094` | Overfits |
| `P5b`. Temporal Lines (`QBO 2.37y, TBO, CW, 18.6y`) | `+8` | `0.7711` | `1621.1` | `0.7868` | `0.6793` | `+0.0043` | Weak linear echo of Ch2 |
| **`P5a`. Orthogonal 2nd Channel (`MLR Draconic D_MLR`)** | **`+5`** | **`0.7819`** | **`1554.2`** | **`0.7972`** | **`0.6937`** | **`+0.0188`** | **Only real OOS breakthrough** |

Because Channel 2 is **FM-broadened** across sidebands as $`D_{\mathrm{MLR}}(t)`$ drifts across decades, its energy is invisible to a linear FFT — yet projecting onto $`D_{\mathrm{MLR}}`$ and its 1st & 3rd harmonics (`+5` DOF) immediately recovers **`95` SSE points** and **`+0.0188` blind `1940–1970` CV**.

![Exact Native Ada SOI Residual Spectral Decomposition and Refinement Path Audit](https://gist.githubusercontent.com/pukpr/5f67b63f3440c1e7db82ba0b439591e3/raw/audit_soi_residual_paths.png)

---

## 2. Substantiation via 2-Leg `SOI + PDO` Co-Fit & Surrogate Null Control

To test whether Channel 2 is a genuine basin-wide Pacific mode rather than an SOI-only artifact, we evaluate the exact same Channel 1 + Channel 2 decomposition on **unfiltered PDO (`1900–2024`, `N = 1,488`)** alongside **unfiltered SOI (`1883.7–2017.4`, `N = 1,606`)**, holding out `1940–1970` strictly blind and testing against **50 phase-randomized surrogate manifolds** ($`D_{\mathrm{null}}`$, identical PSD and $`\tau = 56\text{ yr}`$ autocorrelation to $`D_{\mathrm{MLR}}`$):

| Index & Model (`1940–1970` Strict Blind Hold-Out) | DOF | Full `r` | `R²` | Train `r` | **Blind CV (`1940–70`)** | **`ΔCV40`** | `>10 yr` `r` | Surrogate Null `p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SOI:** Ch1 Only (`Exact Ada Mf + Mathieu/IR`) | `19` | `0.7671` | `58.8%` | `0.7844` | `0.6753` | — | `0.9219` | — |
| **SOI:** Ch2 Only (`MLR Draconic H=[1,3]`) | `6` | `0.3266` | `10.7%` | `0.3529` | `0.2267` | — | `0.4487` | — |
| **SOI:** **DUAL Ch1 + Ch2 (`+5` DOF)** | `24` | **`0.7826`** | **`61.3%`** | `0.7985` | **`0.6942`** | **`+0.0189`** | `0.9110` | **`p = 0.000`** (`p95=+0.0044`) |
| **PDO:** Ch1 Only (`Exact Ada Mf + Mathieu/IR`) | `19` | `0.4783` | `22.9%` | `0.5069` | `0.3041` | — | `0.7983` | — |
| **PDO:** Ch2 Only (`MLR Draconic H=[1,3]`) | `6` | `0.3881` | `15.1%` | `0.4223` | `0.2848` | — | `0.5332` | — |
| **PDO:** **DUAL Ch1 + Ch2 (`+5` DOF)** | `24` | **`0.5564`** | **`31.0%`** | `0.5834` | **`0.3846`** | **`+0.0805`** | **`0.8142`** | **`p = 0.000`** (`p95=+0.0143`) |

### Key Substantiation Findings

1. **Channel 2 emerges `7×` stronger on PDO than on SOI:** Channel 2 carries **`35.3%`** of modeled PDO variance (**`32.7%`** in the `>10 yr` multidecadal band), compared to **`5.1%`** on equatorial SOI, lifting unfiltered PDO Full `r` by **`+0.0781`** (`0.4783 → 0.5564`) and strict blind `1940–1970` PDO CV by **`+0.0805`** (`0.3041 → 0.3846`).
2. **Beats `50/50` PSD-matched surrogates (`p = 0.000`) on both indices:** Neither gain can be explained by a generic slow-drift basis (`SOI ΔCV = +0.0189` vs. `p95 = +0.0044`; `PDO ΔCV = +0.0805` vs. `p95 = +0.0143`).
3. **Independently fitted Channel-2 waveforms align at `r = +0.9173` (Panel B):** Fitting the 5-parameter Channel-2 vector strictly to **SOI's residual** vs. strictly to **PDO's residual** recovers almost the identical 124-year waveform across both basins.
4. **2-Leg Shared-Channel-2 Co-Fit (`+1` scalar gain per index) & 100% Blind Cross-Index Transfer:**
   - **Joint 2-Leg Co-Fit** (one shared 5-vector on `D_MLR`, only `+1` scalar per index):
     - **SOI:** `Full r = 0.7802`, **Blind `1940–70` CV = `0.6873` (`Δ = +0.0120`)**
     - **PDO:** `Full r = 0.5548`, **Blind `1940–70` CV = `0.4092` (`Δ = +0.1051` — beating PDO's standalone 5-param fit `0.3846`)**
   - **100% Blind Cross-Index Transfer (`+1` scalar):**
     - **SOI-fitted Ch2 → PDO:** **Blind `1940–70` PDO CV = `0.4327` (`Δ = +0.1286`)**
     - **PDO-fitted Ch2 → SOI:** **Blind `1940–70` SOI CV = `0.6843` (`Δ = +0.0090`)**

![Dual-Channel Post-FM Supermodel: SOI and PDO 2-Leg Co-Fit Substantiation](https://gist.githubusercontent.com/pukpr/5f67b63f3440c1e7db82ba0b439591e3/raw/dual_channel_soi_pdo_cofit.png)

---

## Reproducibility

All metrics and figures are reproduced by `test_dual_channel_soi_pdo_cofit.py` (included in this Gist alongside `dual_channel_soi_pdo_cofit.json`) in the `gem-lte-core` repository (`experiments/Dec2026/tidal_composite_study/`).
