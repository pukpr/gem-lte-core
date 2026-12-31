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

## 3. EMI (ENSO Modoki Index): Bridging SOI & PDO Under Non-Stationary Early Noise

Evaluating the exact same 2-channel post-FM supermodel on unfiltered monthly **EMI (`1883.7–2018.8`, `N = 1,622` months)** confirms both the non-stationary early noise structure (`std(ΔEMI 1-mo)` drops **`39%`** from `0.637` in `1883–1940` to `0.459` in `1970–2018.8`) and EMI's role as the exact physical bridge between equatorial SOI and North Pacific PDO:

| EMI Model & Weighting | Full `r` | Early `1883–40` | Mid `1940–70` | **Late `1970–18`** | **Blind CV** | **`ΔCV`** | `>10 yr` `r` | Null `p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLS: Ch1 Only (`Exact Ada Mf + Math/IR`) | `0.4710` | `0.4072` | `0.5563` | `0.5572` | `0.5013` | — | `0.5285` | — |
| OLS: Ch2 Only (`MLR Draconic H=[1,3]`) | `0.3146` | `0.2894` | `0.2717` | `0.3896` | `0.2163` | — | `0.4924` | — |
| **OLS: DUAL Ch1 + Ch2 (`+5` DOF)** | **`0.5150`** | `0.4463` | `0.5940` | **`0.6057`** | **`0.5326`** | **`+0.0313`** | **`0.6282`** | **`0.000`** |
| WLS: Ch1 Only *(down-weight pre-1950)* | `0.4593` | `0.3222` | `0.5582` | `0.5839` | `0.5119` | — | `0.4825` | — |
| **WLS: DUAL Ch1 + Ch2 (`+5` DOF)** | `0.5042` | `0.3706` | `0.5926` | **`0.6359`** | **`0.5199`** | **`+0.0080`** | `0.5768` | **`0.020`** (`Late p=0.000`) |
| Late-Train (`1950+`): Ch1 → Blind Pre-50 | — | — | — | — | `0.2715` | — | — | — |
| **Late-Train (`1950+`): DUAL → Blind Pre-50** | — | — | — | — | **`0.3261`** | **`+0.0546`** | — | — |

- **Exact Pacific Channel-2 Variance Bridge:** **`SOI (5.1%) → EMI (22.1%, Late 20.7%) → PDO (35.3%)`**.
- **3-Index Waveform Lock on $`D_{\mathrm{MLR}}`$:** Independently fitted Channel-2 waveforms align across all three Pacific indices: $`r(\mathrm{EMI}, \mathrm{SOI}) = +0.8716`$, $`r(\mathrm{EMI}, \mathrm{PDO}) = +0.8438`$, $`r(\mathrm{SOI}, \mathrm{PDO}) = +0.9189`$.
- **100% Blind `SOI+PDO` Transfer onto EMI (`+1` scalar):** Reaches **`Late 1970–2018.8 r = 0.6377`** (matching the full 5-parameter WLS Dual fit `0.6359`).

![Dual-Channel Post-FM Model on EMI Bridging SOI and PDO Under Non-Stationary Early Noise](https://gist.githubusercontent.com/pukpr/5f67b63f3440c1e7db82ba0b439591e3/raw/dual_channel_emi_bridge.png)

---

## 4. Extension to the AMO / North Atlantic Family (and High-Latitude Negative Control)

Applying the exact same Pacific-derived Channel 1 ($`R_{\mathrm{SOI}}`$) + Channel 2 ($`D_{\mathrm{MLR}}`$) supermodel to the **AMO / North Atlantic family** (`1883.7–2024`, strict `1940–1970` blind hold-out, 50 PSD-matched surrogates) cleanly separates **multidecadal oceanic SST modes** from **fast high-latitude atmospheric/Baltic indices**:

| Atlantic Index | `N` | Ch1 Full / CV | Ch2 Full / CV | **DUAL Full / CV** | **`ΔCV40`** | Null `p` | `>10 yr` `C1 → DU` | `Ch2` Share | `r` vs. Pacific Ch2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AMO`** | `1668` | `0.216 / -0.073` | `0.193 / +0.181` | `0.292 / +0.041` | **`+0.1145`** | **`0.00`** | **`0.37 → 0.53`** | **`45.1%`** | `+0.09` *(quadrature)* |
| **`AMO_detr`** | `1668` | `0.210 / -0.094` | `0.178 / +0.163` | `0.283 / +0.004` | **`+0.0975`** | **`0.00`** | **`0.37 → 0.52`** | **`43.0%`** | `+0.01` *(quadrature)* |
| `TNA` | `1685` | `0.316 / +0.221` | `0.149 / -0.023` | `0.338 / +0.188` | `-0.0330` | `0.84` | `0.38 → 0.45` | `13.6%` | `+0.14` |
| **`TNA_detr`** | `1685` | `0.289 / +0.151` | `0.134 / +0.103` | `0.319 / +0.176` | **`+0.0249`** | **`0.04`** | **`0.20 → 0.29`** | `18.4%` | `-0.29` |
| `NAO` *(fast atm.)* | `1678` | `0.239 / +0.068` | `0.177 / -0.264` | `0.295 / -0.103` | `-0.1705` | `1.00` | `0.30 → 0.40` | `35.9%` | `+0.50` |
| `Helsinki14` | `1682` | `0.280 / +0.215` | `0.096 / -0.170` | `0.295 / +0.091` | `-0.1234` | `1.00` | `0.06 → 0.18` | `10.2%` | `-0.26` |
| `Baltic3pt` | `1685` | `0.238 / +0.115` | `0.043 / -0.169` | `0.245 / +0.050` | `-0.0649` | `1.00` | `0.05 → 0.08` | `5.4%` | `-0.44` |

- **Oceanic multidecadal `AMO` (`p = 0.00`) & detrended `TNA` (`p = 0.04`):** Channel 2 (`D_MLR`, $`\tau = 56\text{ yr}`$) carries **`43%–45%`** of modeled AMO variance (`Ch2 Only` achieves `+0.181` blind CV vs. Ch1's `-0.073`), lifts `>10 yr` multidecadal AMO from **`0.37 → 0.53`**, and sits in **`~90°` quadrature (`r_Pac ≈ 0.01–0.09`)** relative to the Pacific `SOI ↔ EMI ↔ PDO` phase.
- **Clean high-latitude negative control (`NAO`, `Helsinki14`, `Baltic3pt`, `p = 1.00`):** The Pacific-tuned `D_MLR` channel hurts blind CV on fast North Atlantic/Baltic indices (confirming Channel 2 is a genuine low-to-mid-latitude oceanic mode rather than a generic overfitting basis).

![Dual-Channel Post-FM Supermodel Applied to the AMO and North Atlantic Family](https://gist.githubusercontent.com/pukpr/5f67b63f3440c1e7db82ba0b439591e3/raw/dual_channel_amo_family.png)

---

## Reproducibility

All metrics and figures are reproduced by `test_dual_channel_soi_pdo_cofit.py`, `test_dual_channel_emi_bridge.py`, and `test_dual_channel_amo_family.py` in `experiments/Dec2026/tidal_composite_study/` of `gem-lte-core`.
