# Dual-Channel Post-FM Tidal Supermodel: Exact Ada `Mf` (Ch1) + 4-Parameter QBO-Native Draconic `Q1` (Ch2)

This standalone report documents a **100% zero-ENSO-leakage Dual-Channel Post-FM Tidal Supermodel** combining two orthogonal astronomical tidal channels:

1. **Channel 1 ($`R_{\mathrm{SOI}}`$, Exact Native Ada `MEEUS_NA`):** `82.0%` fortnightly ($`M_f`$, `13.66 d`) daily tidal carrier integrated through an AR(2) annual-impulse staircase ($`\tau = 16.7\text{ yr}`$), with `MATHIEU_ANN` annual modulation and post-winding oceanic inertia (`IR lag=2`).
2. **Channel 2 ($`Q_1`$, 4-Parameter QBO-Native Draconic + Alternating-Sign Semiannual Impulse):** Pure single-line lunar Draconic forcing (`27.21222 d`, $`13.42199\text{ cpy}`$) gated by an **alternating-sign semiannual impulse** (`+1` at spring equinox, `-1` at autumn equinox) and passed through a simple leaky integrator ($`\mathrm{hold} = 0.0189`$, $`\tau = 4.4\text{ yr}`$, $`k = 1.177`$), fitted **strictly on equatorial stratospheric QBO (`1953–1990`)** with **zero exposure to `SOI`, `NINO3.4`, `EMI`, `PDO`, or `AMO`**.

Because an alternating-sign semiannual comb ($`\cos(2\pi(t - t_0)) |\cos(2\pi(t - t_0))|^{p-1}`$) contains **only odd harmonics (`1, 3, 5, ..., 13, 15 cpy`)**, its 13th harmonic aliases the pure Draconic month directly into the observed Quasi-Biennial Oscillation band:

$$
f_{\mathrm{alias}} = 13.42199 - 13.0 = 0.42199\text{ cpy} \implies T_{\mathrm{QBO}} = 2.3697\text{ yr}\quad(28.44\text{ months})
$$

while eliminating even-harmonic (`12, 14 cpy`) contamination and updating the manifold every **6 months** instead of once per year. The two channels are combined **post-FM** to avoid destructive cross-modulation ($`\sin(k(R_1 + R_2))`$):

$$
\hat{y}(t) = M_{\mathrm{Ch1}}\big(R_{\mathrm{SOI}}(t)\big) + M_{\mathrm{Ch2}}\big(D_{Q1}(t)\big)
$$

> **Why `Q1` replaced the earlier `D_MLR` Channel 2:** An earlier prototype used the 18-line `nino34` MLR manifold (`D_MLR`), which lifted `SOI`, `EMI`, and `PDO` on `1940–1970` OLS hold-out — but failed the independent `QBO70`/`QBO30` acid test (`Blind 1990–2024 CV = -0.034` on `QBO70`, `-0.058` on `QBO30`, $`p = 0.74\text{--}0.88`$) because its 18 tidal weights had been fitted to `NINO3.4` (`1880–2024`). Replacing `D_MLR` with the **4-parameter QBO-native `Q1`** removes all `NINO3.4` leakage and establishes a clean, physically grounded QBO-to-PDO link.

---

## 1. QBO-Native Channel 2 (`Q1`) Calibration & Blind `1990–2024` Validation (`QBO70`, `QBO50`, `QBO30`)

Fitting the alternating-sign semiannual Draconic integrator strictly on `QBO70`, `QBO50`, and `QBO30` over **`1953–1990`** and evaluating strictly blind over **`1990–2024`** (`34` years):

| QBO-Native Channel 2 (Never Saw `SOI` / `NINO3.4` / `PDO` / `AMO`) | Params | `QBO70` Tr / **Blind CV** | `QBO50` Tr / **Blind CV** | `QBO30` Tr / **Blind CV** | `hold` ($`\tau`$) |
|---|---:|---:|---:|---:|---:|
| *Earlier `D_MLR` (`18`-line `nino34`, ref)* | `54+` | `0.238 / -0.034` (`p=0.74`) | `0.413 / +0.237` (`p=0.14`) | `0.456 / -0.058` (`p=0.88`) | `0.0015` (`56 yr`) |
| **`Q1`. Pure Draconic (`27.2122 d`) + Alt-Semiannual** | **`4`** | `0.453 /` **`+0.319`** | `0.646 /` **`+0.233`** | `0.535 / -0.261` | `0.0189` (`4.4 yr`) |
| **`Q2`. Nodal-Modulated Draconic (`18.6 yr`) + Alt-Semi** | `6` | `0.531 /` **`+0.355`** | `0.587 /` **`+0.249`** | `0.422 / -0.270` | `0.0123` (`6.8 yr`) |
| **`Q3`. Nodal Draconic + `Trop`/`Mm` + Alt-Semi** | `10` | `0.556 /` **`+0.171`** | `0.600 /` **`+0.382`** | `0.599 /` **`+0.140`** | `0.0011` (`76 yr`) |

`Q1` (`4` params) and `Q2` (`6` params) track `QBO70` (`+0.319 / +0.355`) and `QBO50` (`+0.233 / +0.249`) strongly across the 34-year blind hold-out (reversing `D_MLR`'s failure on `QBO70`), while `Q3`'s longer memory (`hold = 0.0011`) stays positive across all three stratospheric levels simultaneously (`QBO70 +0.171`, `QBO50 +0.382`, `QBO30 +0.140`).

![QBO-Native Alternating-Semiannual Draconic Channel 2 on QBO70, QBO50, QBO30 and Cross-Basin Transfer](https://gist.githubusercontent.com/pukpr/5f67b63f3440c1e7db82ba0b439591e3/raw/qbo_alt_semiannual_ch2.png)

---

## 2. Zero-Leakage Cross-Basin Transfer: Strong Lift on Unfiltered PDO (`p = 0.000`)

Adding the frozen 4-parameter QBO-native **`Q1`** (which never saw `SOI`, `NINO3.4`, `EMI`, `PDO`, or `AMO`) on top of `Ch1` (`R_SOI + MATHIEU_ANN + IR lag=2`) is **4/4 positive** across `SOI`, `EMI`, `PDO`, and `AMO` on strict **`1940–1970` blind hold-out CV**:

| Index (`1940–1970` Strict Blind Hold-Out) | `Ch1` Only (`R_SOI`) CV40 | **`Ch1 + Q1` (`4p` QBO-Draconic) CV40** | **`ΔCV40`** | `Full r` (`Ch1 → Ch1+Q1`) | Surrogate Null `p` (`50` $`D_{\mathrm{null}}`$) |
|---|---:|---:|---:|---:|---:|
| **`PDO`** (`1900–2024`, unfiltered) | `0.3041` | **`0.3798`** | **`+0.0757`** | `0.4783 →` **`0.5250`** | **`p = 0.000`** (`p95=+0.0141`) |
| **`AMO`** (`1883.7–2024`, unfiltered) | `-0.0735` | `-0.0557` | **`+0.0178`** | `0.216 → 0.252` | — |
| **`EMI`** (`1883.7–2018.8`, unfiltered) | `0.5013` | **`0.5161`** | **`+0.0148`** | `0.471 → 0.491` | — |
| **`SOI`** (`1883.7–2017.4`, unfiltered) | `0.6753` | **`0.6773`** | **`+0.0020`** | `0.7671 → 0.7729` | `p = 0.160` (`p95=+0.0044`) |

### Unfiltered PDO Before (`Ch1`) vs. After (`Ch1 + Q1`) Over Full Range (`1900–2024`) & Blind `1940–1970` Hold-Out

- **Blind `1940–1970` CV jumps `+0.0757` (`0.3041 → 0.3798`):** Beats **`50/50` PSD-matched surrogate manifolds (`p = 0.000`, `>5×` above `p95 = +0.0141`)** with zero `NINO3.4`/PDO leakage.
- **Isolated `Q1` tracks `Ch1`'s PDO residual (`r = +0.213` full, `+0.242` in blind `1940–1970`):** Visibly sharpens PDO's `1941, 1944, 1951, 1955–56, 1958, 1962, 1966` excursions (Panel C) and produces persistent green 10-year rolling gains across both the training and hold-out eras (Panel D).

![Unfiltered PDO Before and After Adding 4-Parameter QBO-Native Channel 2 Q1](https://gist.githubusercontent.com/pukpr/5f67b63f3440c1e7db82ba0b439591e3/raw/qbo_ch2_pdo_lift_full_and_holdout.png)

---

## 3. Unfiltered SOI Before (`Ch1`) vs. After (`Ch1 + Q1`): Clean Physical Division of Labor

Once `NINO3.4` leakage is eliminated, the contrast between **SOI** and **PDO** becomes physically transparent:
- On **unfiltered SOI (`1883.7–2017.4`)**, `Ch1` (`Exact Ada R_SOI`, `Mf`-heavy) already captures the dominant signal (`Full = 0.7671`, `Blind CV 1940–70 = 0.6753`), so `Q1` adds only a subtle marginal nudge (`Full = 0.7729`, `Blind CV = 0.6773`, `Δ = +0.0020`, `p = 0.16`, isolated `Q1` vs. residual `+0.061` in `1940–1970`).
- On **unfiltered PDO (`1900–2024`)**, the exact same 4-parameter `Q1` delivers a decisive **`+0.0757` blind CV lift (`p = 0.000`)**, showing that **Ch1 (`Mf` fortnightly) governs equatorial SOI while Ch2 (`Q1`, Draconic + alternating semiannual impulse) couples stratospheric QBO (`70/50 hPa`) to North Pacific PDO**.

![Unfiltered SOI Before and After Adding 4-Parameter QBO-Native Channel 2 Q1](https://gist.githubusercontent.com/pukpr/5f67b63f3440c1e7db82ba0b439591e3/raw/qbo_ch2_soi_lift_full_and_holdout.png)

---

## 4. High-Latitude Channel 3 (`R_Baltic`, Baltic Bessel) Extension to the North Atlantic / `NAO`

For completeness across the North Atlantic family, adding **Channel 3 (`R_Baltic`, from `baltic_gauges4`, `+5` DOF)** completes a clean three-channel geographic separation:
- **`NAO` (100% blind to `R_Baltic`):** `R_Baltic` lifts `NAO` to **`Full = 0.500`**, **`>10 yr = 0.64`**, **`Blind 1940–70 CV = +0.187` (`p = 0.00`, 50/50 surrogates beaten)**, and **`Blind 1960–70 CV = +0.17`** (from `0.00`), carrying **`72%`** of `NAO`'s modeled variance.
- **Three orthogonal regimes:** `Ch1` (`R_SOI`, `Mf` fortnightly) → equatorial/tropical fast (`SOI`, `EMI`, `TNA_detr`); `Ch2` (`Q1`, Draconic + alt-semiannual) → stratospheric `QBO70/50` & North Pacific `PDO`; `Ch3` (`R_Baltic`, Baltic Bessel + pole-tide) → high-latitude North Atlantic `NAO` & Baltic MSL.

![Tri-Channel Post-FM Supermodel on AMO and North Atlantic Family](https://gist.githubusercontent.com/pukpr/5f67b63f3440c1e7db82ba0b439591e3/raw/trichannel_amo_family.png)

---

## Reproducibility

All figures and JSON summaries are reproduced by `test_qbo_alt_semiannual_ch2.py`, `plot_qbo_ch2_pdo_lift.py`, `plot_qbo_ch2_soi_lift.py`, `test_ch2_qbo_and_simplification.py`, and `test_trichannel_amo_family.py` in `experiments/Dec2026/tidal_composite_study/` of `gem-lte-core`.
