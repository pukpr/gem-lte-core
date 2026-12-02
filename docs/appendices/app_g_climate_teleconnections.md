# Appendix G: Cross-Basin Climate Teleconnections, Exact LTE Covariance Decomposition, and the Two-Manifold Global Split

This appendix systematically discovers, decomposes, and out-of-sample verifies teleconnections across **20 curated monthly climate and mean-sea-level (MSL) indices** spanning five physical domains:

- **Pacific (7)**: `NINO4`, `NINO34`, `NINO3`, `NINO12`, `SOI`, `PDO`, `MSL111` (Honolulu/Pacific MSL).
- **Indian (3)**: `IODE`, `IODW`, `DMI` (`IODW - IODE`).
- **Atlantic (4)**: `AMO`, `TNA`, `Baltic` (3-point filtered Baltic MSL), `MSL88` (European Atlantic MSL).
- **Atmosphere (4)**: `NAO`, `AO`, `PNA`, `SAM`.
- **Stratosphere (2)**: `QBO30`, `QBO50`.

Every correlation is computed after **linear detrending and monthly climatology removal** so neither secular warming nor the annual cycle creates spurious coupling. Statistical significance is controlled simultaneously for autocorrelation (Bretherton effective sample size $`N_{\mathrm{eff}}`$`) and look-elsewhere lag scanning (`$`\tau \in [-24, +24]`$ months) via **200-draw phase-randomized FFT surrogates** preserving each series' exact power spectrum.

> **Sign-Convention Audit (`nao.dat`)**: Direct inspection of `experiments/Dec2026/data/nao.dat` (1880–2023, smoothed $`r_1 = 0.943`$`) shows that it is stored in **inverted polarity** (`1989/1990` record positive-NAO winters appear as `-0.72` while `2010` record negative-NAO winter appears as `+0.92`; `$`r_0(\mathrm{nao.dat}, \mathrm{AO}) = -0.288`$). Throughout this appendix, `NAO` is normalized to the **standard positive-NAO convention** (`+NAO = Azores - Iceland = -nao.dat`), ensuring every physical sign matches standard climate literature (`+NAO` raises `Baltic` sea level, cools `TNA`, and opposes El Niño in DJF).

> **Physical Framing (No Exogenous Wind Forcing)**: Following the guiding principle in the main text (Lin & Qian 2019, *Sci. Rep.* **9**, 13106), surface winds are not treated as unforced external drivers. Cross-basin ocean–atmosphere links (`ENSO -> TNA`, `ENSO -> IODE`, `NAO -> TNA`, `AO/NAO -> Baltic`) are analyzed as **coupled horizontal pressure-gradient, thermocline-tilting SST, and mixed-layer thermal-inertia bridges**—or as **shared responses to the lunisolar pacemaker**—and are decomposed quantitatively below.

---

## G.1 All-Pairs Lagged Teleconnection & Directional Granger Scan

Across all $`\binom{20}{2} = 190`$` pairs, **25+ cross-domain teleconnections** survive 200-draw phase-randomized surrogate control at `$`p_{\mathrm{surr}} = 0.005`$` (minimum achievable with 200 surrogates). Table G.1 summarizes the strongest cross-domain bridges with their peak lag `$`\tau^*`$` (positive = source leads target), zero-lag correlation `$`r_0`$`, effective sample size `$`N_{\mathrm{eff}}`$`, and 6-lag directional Granger `$`F`$`-statistics (`$`F_{\mathrm{fwd}} / F_{\mathrm{rev}}`$):

| Source $`\to`$ Target | Domains | Peak $`r`$` | Lag (mo) | `$`r_0`$` | `$`N`$` | `$`N_{\mathrm{eff}}`$` | `$`p_{\mathrm{surr}}`$` | Granger `$`F`$ (fwd / rev) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `NINO3 -> IODW` | Pacific $`\to`$ Indian | `+0.617` | `+3` | `+0.546` | 1705 | 101 | `0.005` | **`17.1` / `7.4`** |
| `NINO34 -> IODW` | Pacific $`\to`$ Indian | `+0.604` | `+3` | `+0.543` | 1705 | 104 | `0.005` | **`17.9` / `8.9`** |
| `NINO4 -> IODW` | Pacific $`\to`$ Indian | `+0.604` | `+1` | `+0.585` | 1705 | 123 | `0.005` | `20.1` / `21.6` |
| `NINO34 -> IODE` | Pacific $`\to`$ Indian | `+0.510` | `+6` | `+0.215` | 1705 | 126 | `0.005` | **`18.3` / `9.3`** |
| `MSL111 -> IODW` | Pacific $`\to`$ Indian | `-0.475` | `+2` | `-0.448` | 1391 | 56 | `0.005` | `8.2` / `4.6` |
| `+NAO -> MSL88` | Atmos $`\to`$ Atlantic | `+0.453` | `0` | `+0.453` | 1568 | 81 | `0.005` | `1.1` / `0.5` |
| `AO -> Baltic` | Atmos $`\to`$ Atlantic | `+0.438` | `+1` | `+0.437` | 901 | 567 | `0.005` | `8.1` / `38.6` |
| `+NAO -> TNA` | Atmos $`\to`$ Atlantic | `-0.425` | `+4` | `-0.362` | 1693 | 159 | `0.005` | `7.7` / `11.8` |
| `IODW -> TNA` | Indian $`\to`$ Atlantic | `+0.387` | `+1` | `+0.380` | 1684 | 157 | `0.005` | **`9.8` / `1.5`** |
| `PDO -> IODE` | Pacific $`\to`$ Indian | `+0.368` | `+8` | `+0.276` | 1702 | 114 | `0.005` | **`7.7` / `2.8`** |
| `DMI -> NINO3` | Indian $`\to`$ Pacific | `+0.367` | `+2` | `+0.334` | 1705 | 145 | `0.005` | **`10.4` / `2.0`** |
| `NINO4 -> TNA` | Pacific $`\to`$ Atlantic | `+0.359` | `+3` | `+0.283` | 1710 | 177 | `0.005` | **`11.7` / `2.6`** |
| `DMI -> NINO34` | Indian $`\to`$ Pacific | `+0.347` | `+2` | `+0.295` | 1705 | 148 | `0.005` | **`10.5` / `1.7`** |
| `IODE -> TNA` | Indian $`\to`$ Atlantic | `+0.345` | `0` | `+0.345` | 1684 | 180 | `0.005` | `6.4` / `3.8` |
| `NINO34 -> TNA` | Pacific $`\to`$ Atlantic | `+0.337` | `+4` | `+0.224` | 1711 | 159 | `0.005` | **`9.2` / `4.5`** |
| `AMO -> MSL111` | Atlantic $`\to`$ Pacific | `+0.336` | `+14` | `+0.099` | 1394 | 64 | `0.005` | `3.5` / `2.6` |

Three clear directional pathways emerge immediately:
1. **The Indo-Pacific Two-Way Loop**: `DMI` leads `NINO3`/`NINO34` by `+2` months ($`F = 10.5 / 1.7`$`, the autumn IOD precursor), while `NINO34` drives `IODW` at `+3` months (`$`r = +0.604`$`) and `IODE` at **`+6` months** (`$`r = +0.510`$`, `$`F = 18.3 / 9.3`$, the Indian Ocean Capacitor).
2. **The Tropical Pacific $`\to`$ Tropical Atlantic Capacitor**: `NINO4`/`NINO34` leads `TNA` by `+3` to `+4` months ($`r = +0.359 / +0.337`$`, `$`F = 11.7 / 2.6`$`), peaking strongly in boreal winter-to-spring (`DJF -> MAM`, `$`r = +0.471`$`, `$`p = 2.7 \times 10^{-10}`$).
3. **The North Atlantic Atmospheric–Oceanic Bridges**: `+NAO` cools `TNA` at `+4` months ($`r = -0.425`$`), while `AO` and `+NAO` couple contemporaneously to `Baltic` sea level (`AO -> Baltic` DJF `$`r = +0.707`$`, `$`p = 1.3 \times 10^{-17}`$`; `+NAO -> Baltic` DJF `$`r = +0.325`$`, `$`p = 5.6 \times 10^{-5}`$`) and European Atlantic `MSL88` (`$`r = +0.453`$).

---

## G.2 Exact 4-Term LTE Covariance Decomposition: Pacemaker vs. Direct Bridge

For any pair of indices modeled by independent basin LTE fits (`ATL4` for `NAO, Baltic, AMO, TNA`; `IP6` for `NINO4, PDO, NINO34, NINO3, NINO12, IODE`), each detrended, deseasonalized series splits identically into its deterministic lunisolar model $`M`$` and residual `$`E`$`: `$`X = M_X + E_X`$`, `$`Y = M_Y + E_Y`$`. Therefore, the observed lagged correlation `$`r_{\mathrm{obs}}(\tau)`$ decomposes **with zero approximation error** into four additive terms:

```math
r_{\mathrm{obs}}(\tau) = \frac{\mathrm{Cov}(M_X, M_Y)}{\sigma_X \sigma_Y} + \frac{\mathrm{Cov}(M_X, E_Y)}{\sigma_X \sigma_Y} + \frac{\mathrm{Cov}(E_X, E_Y)}{\sigma_X \sigma_Y} + \frac{\mathrm{Cov}(E_X, M_Y)}{\sigma_X \sigma_Y}
```

- **$`c(M_X, M_Y)`$ (Shared LTE Pacemaker)**: Coupling already reproduced by the shared lunisolar clock.
- **$`c(M_X, E_Y)`$ (Autonomous Bridge)**: Deterministic LTE signal in $`X`$` that sits *unused* inside `$`Y`$'s residual—harvestable for **multi-year autonomous forecasting** with zero future observations.
- **$`c(E_X, E_Y)`$ (Direct Residual Bridge)**: Unmodeled physical coupling between residuals—harvestable for **operational short-range ($`\tau = 4\text{--}8`$ mo) forecasting**.

![20x20 Teleconnection Matrix and Exact 4-Term LTE Covariance Decomposition](teleconnection_matrix_and_decomp.png)

| Pair (lag) | $`r_{\mathrm{obs}}`$` | `$`c(M_X, M_Y)`$` (Pacemaker) | `$`c(M_X, E_Y)`$` (Auto Bridge) | `$`c(E_X, E_Y)`$` (Res Bridge) | `$`c(E_X, M_Y)`$` | `$`r(M_X, E_Y)`$` | `$`r(E_X, E_Y)`$ | Taxonomy |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `NINO34 -> TNA (+4m)` | `+0.342` | `+0.095` | **`+0.164`** | `+0.032` | `+0.052` | **`+0.286`** | `+0.063` | **Pacemaker-Fed Autonomous Bridge (48%)** |
| `NINO4 -> TNA (+4m)` | `+0.374` | `+0.104` | **`+0.156`** | `+0.064` | `+0.049` | **`+0.283`** | `+0.120` | **Pacemaker-Fed Autonomous Bridge (42%)** |
| `NINO34 -> AMO (+8m)` | `+0.221` | `+0.059` | **`+0.130`** | `+0.011` | `+0.021` | **`+0.249`** | `+0.024` | **Pacemaker-Fed Autonomous Bridge (59%)** |
| `NINO34 -> IODE (+6m)` | `+0.510` | `+0.105` | **`+0.206`** | **`+0.198`** | `0.000` | **`+0.285`** | **`+0.310`** | **100% Unidirectional Hybrid Bridge** |
| `+NAO -> TNA (+4m)` | `-0.447` | `-0.177` | **`-0.118`** | **`-0.115`** | `-0.037` | **`-0.205`** | **`-0.217`** | **Pacemaker + Lagged Inertial Bridge** |
| `+NAO -> Baltic (+0m)` | `+0.202` | **`+0.116`** | `+0.029` | **`-0.001`** | `+0.058` | `+0.054` | **`-0.003`** | **Pacemaker-Captured (Zero Residual Bridge)** |
| `IODE -> TNA (+0m)` | `+0.355` | `+0.043` | `+0.043` | **`+0.155`** | `+0.114` | `+0.132` | **`+0.215`** | **Direct Residual Bridge (44%)** |
| `AMO -> PDO (+11m)` | `-0.161` | **`-0.085`** | `-0.063` | `+0.012` | `-0.025` | `-0.101` | `+0.022` | **Pacemaker-Shared (53%)** |

This decomposition resolves three physical mysteries at once:
1. **Why `NINO34 -> TNA` looks weak in `Res-Res` ($`+0.063`$`) yet strong in observations (`$`+0.342`$`)**: Nearly half (`+0.164 / +0.342 = 48%`) sits in **`c(M_NINO34, E_TNA)`** (`$`r(M_X, E_Y) = +0.286`$). `IP6` already models `NINO34` from the lunisolar clock, while `ATL4` (trained without Pacific legs) leaves that 4-month-lagged Pacific capacitor signal unharvested inside `E_TNA`.
2. **Why `NINO34 -> IODE (+6m)` is strictly one-way**: $`c(E_X, M_Y) = 0.000`$` identically, while `$`c(M_X, E_Y) = +0.206`$` and `$`c(E_X, E_Y) = +0.198`$ split 80% of the total correlation.
3. **Why `+NAO -> Baltic` has zero residual bridge**: Within `ATL4`, $`r(E_{\mathrm{NAO}}, E_{\mathrm{Baltic}}) = -0.003`$—the shared Atlantic pacemaker already captures all low-frequency `NAO <-> Baltic` covariance.

---

## G.3 Lag Profiles & Cross-Spectral Coherence by Physical Band

Welch magnitude-squared coherence $`C_{XY}^2(f)`$ isolates the exact frequency bands carrying each teleconnection:

![Lag-Correlation Profiles and Cross-Spectral Coherence by Frequency Band](teleconnection_lags_and_coherence.png)

- **ENSO Band (`2.7–7.1 yr`)**: Carries the global tropical ocean web—`NINO34 <-> IODW` ($`C^2 = 0.90^*`$`), **`NINO34 <-> TNA` (`$`C^2 = 0.85^*`$`)**, `PDO <-> NINO34` (`$`0.73^*`$`), `NINO34 <-> IODE` (`$`0.53^*`$`), `AMO <-> PDO` (`$`0.52^*`$`), and `IODE <-> TNA` (`$`0.48^*`$).
- **QBO Band (`2.2–2.6 yr`)**: Strongest in `NINO34 <-> IODW` ($`0.79^*`$`), `AO <-> Baltic` (`$`0.75^*`$`), `NINO34 <-> IODE` (`$`0.69^*`$`), and `NAO <-> TNA` (`$`0.44^*`$).
- **Chandler / Pole-Tide Band (`1.12–1.25 yr`)**: Significant **only** in `NAO <-> Baltic` ($`0.60^*`$), confirming the high-latitude North Atlantic specificity of the pole-tide / Chandler coupling.

---

## G.4 Strict Zero-Leakage 6-Origin Causal OOS Verification & `GLOBAL9` Shared-`lpap` Test

To verify that discovered bridges improve genuine out-of-sample skill with **zero leakage**, we evaluate linear bridge weights fit strictly on $`[1880, T_0]`$` and tested strictly on future years `$`[T_0, 2022]`$` across all **6 causal rolling origins** (`$`T_0 \in \{1972, 1980, 1988, 1996, 2004, 2012\}`$) from `experiments/Dec2026/causal_rolling_skill/`.

![Seasonally-Gated Bridges, Strict 6-Origin Causal OOS Skill, and GLOBAL9 Two-Manifold Split](teleconnection_seasonal_and_oos.png)

### G.4.1 Strict 6-Origin Causal OOS Bridge Skill

| Bridge Specification | Mode | Base $`r_{\mathrm{OOS}}`$` | New `$`r_{\mathrm{OOS}}`$` | Mean `$`\Delta r`$` | Mean `$`\Delta\mathrm{RMSE}`$ | Origin Wins |
|---|---|---:|---:|---:|---:|---:|
| `M_NINO34(t - 6m) -> IODE` | **Autonomous (multi-year)** | `-0.056` | `+0.041` | **`+0.098`** | `-2.17%` | **6 / 6** |
| `M_NAO(t - 4m) -> TNA` | **Autonomous (multi-year)** | `+0.377` | **`+0.452`** | **`+0.076`** | `-4.77%` | **6 / 6** |
| `M_NINO34(t - 8m) -> AMO` | **Autonomous (multi-year)** | `+0.017` | `+0.051` | **`+0.034`** | `-7.40%` | **6 / 6** |
| `M_NAO(t) -> Baltic` (null check) | Autonomous (null) | `+0.090` | `+0.098` | `+0.008` | `-0.37%` | 6 / 6 |
| `Obs_NINO34(t - 6m) -> IODE` | **Operational (6-mo lead)** | `-0.056` | **`+0.186`** | **`+0.243`** | `-8.71%` | **6 / 6** |
| `Obs_NINO34 + Obs_NAO(t - 4m) -> TNA` | **Operational (4-mo lead)** | `+0.377` | **`+0.539`** | **`+0.163`** | `-8.68%` | **6 / 6** |
| `Obs_NAO(t - 4m) -> TNA` | Operational (4-mo lead) | `+0.377` | `+0.501` | `+0.124` | `-5.48%` | **6 / 6** |
| `Obs_NINO34(t - 4m) -> TNA` | Operational (4-mo lead) | `+0.377` | `+0.445` | `+0.069` | `-3.19%` | **6 / 6** |
| `Obs_NINO34(t - 8m) -> AMO` | Operational (8-mo lead) | `+0.017` | `+0.073` | `+0.056` | `-3.84%` | **6 / 6** |

Every predicted bridge wins **6 out of 6 origins**, while the null check (`M_NAO -> Baltic`, where Section G.2 found $`r(E_X, E_Y) = -0.003`$) produces essentially zero lift (`+0.008`), validating the 4-term diagnostic quantitatively. Crucially, `Obs_NINO34(t-4m)` (`+0.069`) and `Obs_NAO(t-4m)` (`+0.124`) combine nearly additively on `TNA` (**`+0.163`**, `-8.68%` RMSE), proving orthogonal Pacific and North Atlantic contributions.

### G.4.2 The `GLOBAL9` Shared-`lpap` Experiment: Discovery of the Two-Manifold Global Split

Finally, we test whether a **single** global `POLY Z52` lunisolar pacemaker (`GLOBAL9`: `NAO, Baltic, AMO, TNA, NINO4, PDO, NINO34, NINO3, IODE`, `MATHIEU_ANN=TRUE`, `WRIDGE=0.01`, `1960–1970` holdout) can jointly model both basins (`dLOD` correlation $`r = +0.9893`$ vs. `+0.9562` for `ATL4` and `+0.9921` for `IP6`):

| Leg | Basin | Separate TR / HO | `GLOBAL9` TR / HO | $`\Delta\mathrm{HO}`$ | Physical Regime |
|---|---|---:|---:|---:|---|
| `PDO` | IP6 | `+0.670` / `+0.297` | `+0.713` / **`+0.503`** | **`+0.206`** | Tropical–Subtropical Ocean Manifold |
| `NINO34` | IP6 | `+0.747` / `+0.197` | `+0.833` / **`+0.327`** | **`+0.130`** | Tropical–Subtropical Ocean Manifold |
| `AMO` | ATL4 | `+0.806` / `+0.071` | `+0.706` / **`+0.199`** | **`+0.128`** | Tropical–Subtropical Ocean Manifold |
| `TNA` | ATL4 | `+0.801` / `-0.001` | `+0.729` / **`+0.110`** | **`+0.112`** | Tropical–Subtropical Ocean Manifold |
| `NINO4` | IP6 | `+0.724` / `+0.080` | `+0.803` / **`+0.144`** | **`+0.064`** | Tropical–Subtropical Ocean Manifold |
| `NINO3` | IP6 | `+0.758` / `+0.337` | `+0.819` / **`+0.387`** | **`+0.051`** | Tropical–Subtropical Ocean Manifold |
| `IODE` | IP6 | `+0.404` / `+0.267` | `+0.750` / `+0.052` | `-0.215` | Delayed (+6 mo) Indian Capacitor |
| `NAO` | ATL4 | `+0.790` / `+0.056` | `+0.584` / `-0.269` | `-0.325` | High-Latitude North Atlantic Manifold |
| `Baltic` | ATL4 | `+0.737` / `+0.372` | `+0.610` / `+0.015` | `-0.357` | High-Latitude North Atlantic Manifold |

**Synthesis — Two Distinct Lunisolar-Coupled Basin Manifolds**:
1. **Tropical–Subtropical Ocean Manifold (`PDO, NINO4, NINO34, NINO3, TNA, AMO`)**: All **6** tropical/subtropical SST indices improve simultaneously under a single global `dLOD`-anchored pacemaker (`AMO +0.128` and `TNA +0.112` on identical `MAXH 45 + MATHIEU_ANN` settings), directly reflecting their strong ENSO-band cross-basin coherence ($`C^2 = 0.52\text{--}0.85^*`$).
2. **High-Latitude North Atlantic Manifold (`NAO, Baltic`)**: Forcing `NAO` and `Baltic` onto the Pacific-dominated `GLOBAL9` `lpap` collapses their holdout skill (`-0.325`, `-0.357`), confirming that the high-latitude Atlantic requires its own dedicated tidal/pole-tide phase balance (`ATL4`).
3. **Delayed Indian Ocean Capacitor (`IODE`)**: Because `IODE` lags `NINO34` by `+6` months, simultaneous co-fitting underperforms (`-0.215`), whereas an explicit causal `+6` month bridge from `NINO34` delivers consistent OOS gains across all 6 rolling origins (`+0.098` autonomous, `+0.243` operational).

---

## G.5 Reproducibility

- All-pairs scan & surrogates: `experiments/Dec2026/teleconnections/discover_teleconnections.py` $`\to`$ `teleconnections_master.json`
- 4-term LTE decomposition & Welch coherence: `experiments/Dec2026/teleconnections/coherence_and_bridges.py` $`\to`$ `coherence_and_decomp.json`
- Strict 6-origin causal OOS bridge tests: `experiments/Dec2026/teleconnections/oos_bridge_test.py` $`\to`$ `oos_bridge_results.json`
- `GLOBAL9` joint co-fit: `experiments/Dec2026/teleconnections/run_global9.py` $`\to`$ `global9_summary.json`
- Figures: `plot_teleconnections_1_2.py`, `plot_teleconnections_3.py` $`\to`$ `docs/appendices/teleconnection_*.png`
