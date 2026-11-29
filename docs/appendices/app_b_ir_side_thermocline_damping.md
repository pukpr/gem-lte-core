# Appendix B: `IR_SIDE=-1` Gated Lagged Feedback vs. Two-Layer $`1/H_1`$ Thermocline Damping

> Return to main evaluation: [lte_two_layer_stratified_modulation.md](../lte_two_layer_stratified_modulation.md)

This appendix audits the physical claim in Section 4 of the main document that `IR_SIDE = -1` corresponds to enhanced cold-side surface drag / entrainment ($`\gamma_{\mathrm{eff}} \propto 1/H_1`$) when the thermocline shoals during La Niña.

---

## B.1 Exact Ada Operator (`src/gem-lte-primitives-refine.adb:620-764`)

For `Uncompensated = FALSE` (the standard mode used in `ip3_z52_poly`, `ip6_irside_eval`, `baltic_070_poly`, and `quad89_poly_z52`), `Eval_Leg` defines a binary cold-side mask using a centered rolling mean of width `IR_BASE = 121` months ($`\approx 10.1\text{ yr}`$, half-width $`H = 60`$):

```math
\bar{v}[i] = \frac{1}{b_i - a_i + 1} \sum_{j=a_i}^{b_i} v[j], \qquad a_i = \max(1, i - H), \quad b_i = \min(N, i + H)
```

```math
\mathcal{M}_{-}(v; i) = \mathbf{1}\big(v[i] < \bar{v}[i]\big) \quad (\text{for } \texttt{IR\_SIDE = -1})
```

With fixed annual lag $`L = 12`$ months (`Lag = 12`), the solver applies a **two-stage gated FIR (MA-12) transformation**:

1. **Regression target pre-whitening** (line 644):

```math
y_{\mathrm{tgt}}[i] = y[i] + \mathrm{IR} \cdot y[i - 12] \cdot \mathcal{M}_{-}(y; i - 12)
```

2. **Model reconstruction after linear least-squares fit $`M_{\mathrm{raw}} = X \hat{\beta}`$** (line 757):

```math
M[i] = M_{\mathrm{raw}}[i] - \mathrm{IR} \cdot M_{\mathrm{raw}}[i - 12] \cdot \mathcal{M}_{-}(M_{\mathrm{raw}}; i - 12)
```

Notice that $`(1 - \mathrm{IR} \cdot B^{12})(1 + \mathrm{IR} \cdot B^{12}) = 1 - \mathrm{IR}^2 B^{24}`$, so up to $`\mathcal{O}(\mathrm{IR}^2)`$ the reconstruction inverts the pre-whitening operator on the cold side while leaving warm-side anomalies ($`\mathcal{M}_{-} = 0`$) untouched.

---

## B.2 Critical Sign-Convention Audit: Persistence vs. Damping

Section 4 of the main document interpreted `IR_SIDE = -1` as **increased cold-side damping** ($`\gamma_{\mathrm{eff}} \propto 1/H_1`$). Checking the actual fitted values of `IR` across every `POLY Z52` experiment reveals a **sign reversal of that interpretation**:

| Experiment / Basin | Leg | Fitted `IR` (5-fold mean or anchor) | Sign of $`-\mathrm{IR} \cdot M_{\mathrm{raw}}[i-12]`$ when $`M_{\mathrm{raw}}[i-12] < \bar{M}`$ |
| :--- | :--- | :---: | :--- |
| `IP6` (`IR_SIDE=-1`, 5-fold mean) | `NINO4` | **`-0.4826`** | **Negative** (reinforces cold state 12 mo later) |
| `IP6` (`IR_SIDE=-1`, 5-fold mean) | `PDO` | **`-0.6041`** | **Negative** (reinforces cold state 12 mo later) |
| `IP6` (`IR_SIDE=-1`, 5-fold mean) | `NINO34` | **`-0.2256`** | **Negative** (reinforces cold state 12 mo later) |
| `IP6` (`IR_SIDE=-1`, 5-fold mean) | `NINO3` | **`-0.3191`** | **Negative** (reinforces cold state 12 mo later) |
| `IP6` (`IR_SIDE=-1`, 5-fold mean) | `NINO12` | **`-0.1488`** | **Negative** (reinforces cold state 12 mo later) |
| `IP6` (`IR_SIDE=-1`, 5-fold mean) | `IODE` | **`-0.0952`** | Weak negative |
| `quad89_poly_z52` (59 IP quads) | Median | **`-0.1063`** `[-0.387, -0.001]` | Universally negative (`59/59` quads) |
| `quad89_poly_z52` (30 ATL quads) | Median | **`-0.3244`** `[-0.372, -0.205]` | Universally negative (`30/30` quads, `IR_SIDE=0`) |

### Physical Meaning of $`\mathrm{IR} < 0`$
Because $`\mathrm{IR} = -|\mathrm{IR}| < 0`$, the reconstruction equation on cold states ($`M_{\mathrm{raw}}[i-12] < \bar{M}`$) is:

```math
M[i] = M_{\mathrm{raw}}[i] + |\mathrm{IR}| \cdot M_{\mathrm{raw}}[i - 12]
```

- When $`M_{\mathrm{raw}}[i-12]`$ is **negative** (a cold / La Niña trough), adding $`+|\mathrm{IR}| \cdot M_{\mathrm{raw}}[i-12]`$ **deepens or sustains the cold anomaly 12 months later**!
- Equivalently, in the target step $`y_{\mathrm{tgt}}[i] = y[i] - |\mathrm{IR}| y[i-12]`$, the solver **subtracts out 12-month cold-side autocorrelation** before fitting the symmetric sinusoidal LTE basis, and then **re-injects multi-year cold-side persistence** during prediction.

### Reconciling with Two-Layer Ocean Physics
This is **not** enhanced cold-side Rayleigh friction ($`\gamma_{\mathrm{eff}} \propto 1/H_1`$, which would damp La Niña *faster* than El Niño). Instead, it matches the well-documented **ENSO warm–cold duration asymmetry** (Okumura & Deser 2010; DiNezio & Deser 2014):
- **El Niño (warm phase)** discharges equatorial upper-ocean heat content rapidly via strong westerly wind bursts and meridional Sverdrup transport, terminating in ~1 year (often flipping sharply to La Niña).
- **La Niña (cold phase)** exhibits **slower equatorial heat recharge** and weaker convective-wind-stress feedback over the cold tongue, frequently persisting for **2–3 consecutive years** ("double-dip" and "triple-dip" La Niñas).

Thus, the two-layer recharge–discharge asymmetry **does** provide a sound physical mechanism for `IR_SIDE = -1`, but via **asymmetric cold-side persistence (slow recharge)** rather than enhanced cold-side damping!

---

## B.3 Empirical Verification: Zonal Gradient in `IP6` and Negative Controls

A clean physical hypothesis must predict both **where** an operator succeeds and **where** it fails. Comparing `IR_SIDE = -1` against symmetric `IR_SIDE = 0` across 5-fold rolling 10-year CV (`1960–2010`, `ip6_irside_eval`) and across the 89 Kaplan SST quads confirms a striking basin/thermocline-depth pattern:

### 1. Monotonic West-to-East Pacific Gain (`IP6`, 5-Fold Rolling CV)

| Leg | Mean Thermocline Depth $`\bar{H}_1`$ | `IR_SIDE = 0` Mean HO | `IR_SIDE = -1` Mean HO | Gain ($`\Delta\mathrm{HO}`$) | Pos Folds (`0` vs `-1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NINO4` (Central-West Pac) | Deep (~160 m) | `-0.029` | **`+0.163`** | **`+0.192`** | `2/5` $`\to`$ **`4/5`** |
| `NINO34` (Central Pac) | Intermediate (~120 m) | `-0.036` | **`+0.175`** | **`+0.211`** | `2/5` $`\to`$ **`4/5`** |
| `NINO3` (East-Central Pac) | Shallow (~80 m) | `-0.088` | **`+0.223`** | **`+0.311`** | `1/5` $`\to`$ **`5/5`** |
| `NINO12` (Far-East Cold Tongue) | Very shallow (~40 m) | `-0.097` | **`+0.243`** | **`+0.340`** | `2/5` $`\to`$ **`4/5`** |
| `PDO` (North Pacific) | Extra-tropical | `+0.138` | **`+0.264`** | **`+0.126`** | `3/5` $`\to`$ **`5/5`** |
| **`IODE` (East Indian Warm Pool)** | **Deep warm pool** | **`+0.199`** | `+0.016` | **`-0.183`** | **`4/5`** $`\to`$ `1/5` |
| **6-Leg Aggregate** | — | `+0.015` | **`+0.181`** | **`+0.166`** | `12/30` $`\to`$ **`23/30`** |

*(Control check on Fold 1 `1960–1970`: reversing the gate to warm-side `IR_SIDE = +1` dropped `IP6` Mean HO from `+0.246` (`6/6` pos) to `+0.156` (`4/6` pos), confirming the asymmetry is specifically cold-sided.)*

### 2. Independent Negative Controls Outside the Equatorial Pacific Cold Tongue
- **Indian Ocean 18 SST Quads (`Dec2026/quad89_poly_z52`)**: Applying `IR_SIDE = -1` to all 18 Indian Ocean quads yielded Ctr HO = `+0.150` (`5-leg HO = +0.112`), substantially **below** `TABLE` (`IR_SIDE = 0`, Ctr HO = `+0.238`, `5-leg HO = +0.211`). This independently reproduces the `IODE` `-0.183` penalty seen in `IP6`.
- **Tropical North Atlantic (`TNA` in `ATL4`)**: Previous `IR_SIDE = -1` tests degraded `TNA` sharply (`-0.49` HO penalty), which is why `Dec2026/baltic_070_poly` uses `IR_SIDE = 0` (`4/4` positive `ATL4` legs).

### Verdict on `IR_SIDE = -1`
The operator is **empirically decisive in the Pacific cold-tongue / ENSO–PDO system** (where thermocline shoaling drives strong warm–cold duration asymmetry), and **actively harmful in deep warm-pool / Atlantic regimes** (`IODE`, Indian Ocean quads, `TNA`) where symmetric `IR_SIDE = 0` is superior. Applying `IR_SIDE = -1` selectively by basin (Pacific only, rather than blindly to the Indian Ocean) is an immediate actionable improvement suggested by this audit.
