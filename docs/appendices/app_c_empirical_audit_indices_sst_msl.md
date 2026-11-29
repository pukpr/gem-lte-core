# Appendix C: Quantitative Empirical Audit Across Climate Indices, 89 SST Quads, and MSL

> Return to main evaluation: [lte_two_layer_stratified_modulation.md](../lte_two_layer_stratified_modulation.md)

This appendix tests the two-layer stratified modulation premises against fitted `POLY Z52` parameters and out-of-sample (OOS) skill across all three operational target classes of the LTE model:
1. **Basin-scale climate indices** (`ATL4`, `IP3`, `IP6`),
2. **89 Kaplan SST V2 spatial quads and global mean SST (`1880–2050`)**, and
3. **Mean Sea Level (MSL) tide gauges** (`brestexcl`, `88`, `111`, `155`).

---

## C.1 Basin-Scale Climate Indices (`ATL4`, `IP3`, `IP6`)

### Fitted Parameter Table (Direct from `lt.exe.p.*` JSONs)

| Suite | Leg | `besk` ($`k_{\mathrm{bes}}`$) | $`\beta_1 = \sqrt{\mathrm{impA}^2 + \mathrm{impB}^2}`$ | `offs` ($`e_{2s}`$) | `bg` ($`e_{2c}`$) | $`\beta_2`$ | $`\beta_2 / \beta_1`$ | `IR` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ATL4` (`baltic_070_poly`) | `NAO` | `0.2006` | `3.961` | `-0.0108` | `+0.3219` | `0.725` | `0.183` | `-0.0734` |
| `ATL4` (`baltic_070_poly`) | `Baltic` | `0.1997` | `3.907` | `-0.0059` | `+0.3280` | `0.738` | `0.189` | `-0.2003` |
| `ATL4` (`baltic_070_poly`) | `AMO` | `0.2012` | `3.564` | `+0.0041` | `-0.3072` | `0.592` | `0.166` | `-0.4000` |
| `ATL4` (`baltic_070_poly`) | `TNA` | `0.2007` | `3.314` | `+0.0151` | `-0.3695` | `0.731` | `0.221` | `-0.2686` |
| `IP3` (`ip3_z52_poly`) | `NINO4` | `0.2307` | `4.026` | `-0.0095` | `+0.3287` | `0.774` | `0.192` | `-0.4054` |
| `IP3` (`ip3_z52_poly`) | `PDO` | `0.2307` | `4.039` | `-0.0168` | `+0.3195` | `0.771` | `0.191` | `-0.5965` |
| `IP3` (`ip3_z52_poly`) | `IODE` | `0.2306` | `4.058` | `-0.0125` | `+0.3234` | `0.788` | `0.194` | `-0.0892` |
| `IP6` (`IRm1_F1_60_70`) | `NINO34` | `0.2306` | `4.005` | `-0.0099` | `+0.3223` | `0.770` | `0.192` | `-0.2233` |
| `IP6` (`IRm1_F1_60_70`) | `NINO3` | `0.2306` | `4.012` | `-0.0139` | `+0.3212` | `0.770` | `0.192` | `-0.2645` |
| `IP6` (`IRm1_F1_60_70`) | `NINO12` | `0.2306` | `4.001` | `-0.0188` | `+0.3193` | `0.762` | `0.190` | `-0.1001` |

### Key Findings for Climate Indices
1. **Clean Basin Dichotomy in $`k_{\mathrm{bes}}`$**: Atlantic indices cluster at `0.1997–0.2012` (`dLOD1 = 0.9620`), while IndoPacific indices lock at `0.2305–0.2308` (`dLOD1 = 0.993–0.996`), a ratio of $`0.2307 / 0.2006 = 1.150`$.
   - *Physical caveat*: Section 4's scaling $`k_{\mathrm{bes}} \propto L / \bar{c}_1`$ predicts a ~2.5–3$`\times`$ ratio if $`L`$ is taken strictly as the equatorial basin width ($`L_{\mathrm{Pac}} \approx 16{,}000\text{ km}`$ vs. $`L_{\mathrm{Atl}} \approx 5{,}500\text{ km}`$ at similar $`\bar{c}_1 \approx 2.4\text{–}2.8\text{ m s}^{-1}`$). The much smaller empirical ratio (`1.15×`) indicates that $`k_{\mathrm{bes}}`$ is **not** simply the bare zonal basin transit time $`L/\bar{c}_1`$; rather, it reflects an **effective basin-coupled eigenfrequency** (or a higher Atlantic/mid-latitude baroclinic mode with slower $`\bar{c}_1`$ in the extratropical North Atlantic/Baltic).
2. **Sign Flip of `bg` Within `ATL4`**: `NAO` and `Baltic` have `bg ≈ +0.325`, while `AMO` and `TNA` have `bg ≈ -0.31` to `-0.37`. Both share the exact same `lpap` and `besk ≈ 0.201`, yet flip the sign of the 2nd-harmonic cosine term—evidence that `bg` absorbs leg-specific nonlinear waveform skewness (e.g., extratropical atmospheric NAO/Baltic vs. tropical/subtropical Atlantic SST).
3. **Strong Multi-Leg OOS Skill**:
   - `ATL4` (`baltic_070_poly`): 5-fold rolling CV `1960–2010` achieves **5/5 positive Baltic folds** (Mean Tr `+0.704`, Mean OOS `+0.203`; `1960–1970` Baltic `+0.703 / +0.287`, `4/4` pos).
   - `IP3` (`ip3_z52_poly`): 5-fold rolling CV achieves **5/5 positive `NINO4` (`+0.399`) and `IODE` (`+0.228`)**, Mean HO `+0.203` (`12/15` pos).
   - `IP6` (`IR_SIDE=-1`): 5-fold rolling CV achieves **23/30 positive leg-folds**, Mean HO `+0.181`, `dLOD1 = 0.9930`.

---

## C.2 89 Kaplan SST V2 Quads and Global Mean SST (1880-2050)

### Parameter Distribution Across All 89 Quads (`Dec2026/quad89_poly_z52`)

| Basin Group | Quads | `besk` Median `[Min, Max]` | $`\beta_1`$ Median `[Min, Max]` | `bg` Median `[Min, Max]` | $`\beta_2/\beta_1`$ Median | `IR` Median `[Min, Max]` | Ctr HO (`2000–05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Atlantic** (`IR_SIDE=0`) | 30 | `0.2012 [0.2012, 0.2013]` | `3.566 [3.559, 3.579]` | `-0.308 [-0.315, -0.299]` | `0.166` | `-0.324 [-0.372, -0.205]` | **`+0.254`** |
| **Pacific** (`IR_SIDE=-1`) | 41 | `0.2307 [0.2305, 0.2307]` | `4.038 [4.019, 4.074]` | `+0.329 [+0.317, +0.347]` | `0.194` | `-0.106 [-0.387, -0.001]` | `+0.150` |
| **Indian** (`IR_SIDE=-1`) | 18 | *(grouped w/ IP)* | *(grouped w/ IP)* | *(grouped w/ IP)* | *(grouped w/ IP)* | *(grouped w/ IP)* | `+0.150` |

> **Methodological Audit Note on Parameter Tightness**: The 4-decimal-place clustering of `besk` and $`\beta_1`$ across the 89 quads is **partially induced by `REFINE_ANCHOR_SEED = TRUE`** (seeding Atlantic quads from `AMO` and Pacific/Indian quads from `NINO4`/`IODE` with `REFINE_LAM = 1.5`). Thus, the 89-quad sweep does *not* independently re-discover `besk = 0.2012` vs `0.2307` from scratch at each grid cell; rather, it proves that **a single shared basin-scale `besk` and $`\beta_1`$ transfers skillfully across all 89 global $`20^\circ \times 20^\circ`$ ocean tiles**, achieving Global Monthly SST `1950–2023` `CC = +0.968`, `RMS = 0.056 °C`, and held-out `2000–2005` `CC = +0.544` (beating `TABLE`'s `+0.457`).

### Direct Test of the Single-Basin-Manifold Premise: Spatial Coherence in 70-Year OOB Extrapolation (`1880–1949`)
The two-layer framework's strongest structural premise is that **a single basin-wide barotropic-to-baroclinic manifold governs all SST quads within a basin** (with only local spatial projection weights $`A_k \sin(k_x x)`$ varying by quad). The `1880–1949` backward out-of-band (OOB) extrapolation directly tests this premise:

| Global SST Architecture | `1950–2023` In-Sample CC / RMS | `1880–1949` OOB Detr CC | Spatial Coherence Collapse (`1880–1949` vs `1950–2023`) | Physical Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **89-Quad Per-Quad `MAXH=30`** | **`+0.968 / 0.056 °C`** | `+0.495` (`1880–1914`: `+0.408`) | **`5.24×`** variance cancellation | Independent per-quad `lpap` drift causes phase decoherence over 70 yr |
| **Fixed-Basin `MAXH=9` (`NH=5`)** | Lower in-sample high-freq | Higher phase stability | **`1.08×`** (near-zero collapse) | Strictly enforces the single-basin-manifold premise |
| **8-Index Composite (`NINO4, PDO, NINO34, NINO3, NINO12, IODE, TNA, AMO`)** | Captures El Niño peaks (`1997–98` `+0.41 °C`) | **`+0.737`** (`1880–1949` detr) | Coherent by construction | Shared basin manifolds + eastern-Pacific asymmetric modes |

**Verdict for SST Quads**: The single-basin-manifold premise is **strongly validated** by the `5.24×` vs `1.08×` spatial-coherence result. Local `MAXH=30` quad fits capture regional mixed-layer/eddy variance in-sample (`1950–2023`), but allowing 89 independent `lpap` drifts violates the basin-scale barotropic premise and causes gradual phase decoherence in multi-decadal extrapolation. Coupling local quads to a **shared basin manifold** (or projecting onto basin-scale indices including `NINO3`/`NINO12`) preserves both multi-decadal coherence (`+0.737` OOB detr CC) and strong asymmetric El Niño peaks.

---

## C.3 Mean Sea Level (MSL) Tide Gauges (`brestexcl`, `88`, `111`, `155`)

### Physical Distinction: Baroclinic Steric vs. Barotropic Sea Level
In the two-layer equations (Section 2), free-surface elevation $`\eta_1 = H_1 + H_2 - (\bar{H}_1 + \bar{H}_2)`$ is **not** purely the baroclinic thermocline mode. Linearizing around rest gives:

```math
\eta_1(x, t) = \underbrace{\eta_{\mathrm{BT}}(x, t)}_{\text{barotropic (IB, wind setup, shelf waves)}} - \underbrace{\frac{\Delta\rho}{\rho_2} h_1(x, t)}_{\text{baroclinic / steric } (\sim 10^{-3} h_1)} + \underbrace{\eta_{\mathrm{GIA+SLR}}(t)}_{\text{secular trend/accel}}
```

Because $`\Delta\rho / \rho_2 \approx 2 \times 10^{-3}`$, a 50 m thermocline displacement produces a ~10 cm steric sea-level signal—**comparable in magnitude** to barotropic inverted-barometer (IB) and coastal wind-setup fluctuations ($`\sim 5\text{–}15\text{ cm}`$). Therefore, the two-layer baroclinic ansatz should apply to a tide gauge **in proportion to its steric/basin-coupled fraction** and fail where local barotropic shelf dynamics dominate.

### Empirical Verification Across Four Representative Tide Gauges (`other_dat_z52_eval`)

| Station / Region | Physical Regime | Standalone `Z52` OOS | Multi-Leg Basin-Coupled OOS | Two-Layer Premise Assessment |
| :--- | :--- | :---: | :---: | :--- |
| **`111` (SW Pacific)** | Strong ENSO thermocline / steric coupling ($`r = -0.66`$ w/ `NINO4`) | Moderate | **`IP_EXT6`: `+0.76 Tr / +0.28 HO`** (`besk = 0.2307`) | **Validated**: locks directly onto the IndoPacific baroclinic manifold |
| **`88` (Baltic / North Sea)** | Coupled to NAO/Baltic wind-driven basin setup ($`r = +0.54`$ w/ `Baltic`, $`-0.45`$ w/ `NAO`) | Moderate | **`ATL_EUR_MSL4`: `+0.78 Tr / +0.42 HO`** (`besk = 0.2007`) | **Validated as coupled forcing**: shares Atlantic `besk ≈ 0.200` manifold via atmospheric/basin-scale NAO forcing |
| **`brestexcl` (NE Atlantic Shelf)** | High-pass filtered shelf gauge (strong barotropic IB / shelf wave component) | **`+0.377 Tr / +0.624 HO`** at low order (`NH=4, NM=5`, `IR_SIDE=0`) | Overfits at high order (`NH=10, MAXH=45`) | **Partially valid / low-order regime**: benefits from `F_pre`/`F_post` lunisolar carrier, but high-order baroclinic sidebands overfit barotropic shelf noise |
| **`155` (Pacific/Coastal)** | Mixed steric + local coastal dynamics | Weak/noisy standalone | Modest gain in `MSL_PAC2` / `IP_EXT6` | **Regime-limited**: local non-steric variance limits single-manifold predictability |

### Verdict for MSL
The two-layer model is **physically exact for steric sea-level variability** (e.g., tropical/subtropical Pacific gauges like `111`) and **effectively valid for basin-coupled shelf gauges** (e.g., `88` driven by NAO/Baltic atmospheric pressure and wind setup), but **requires lower harmonic complexity (`NH=4–5`, `IR_SIDE=0`)** on high-pass barotropic coastal stations like `brestexcl` where deep-ocean thermocline memory does not govern the signal.
