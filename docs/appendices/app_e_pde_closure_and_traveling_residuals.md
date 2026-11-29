# Appendix E: PDE Closure by Factorization and Differentiation, and Traveling-Wave Residuals

> Return to main evaluation: [lte_two_layer_stratified_modulation.md](../lte_two_layer_stratified_modulation.md)

This appendix tests **exact differential closure** of the fitted GEM-LTE solutions against both:
1. the reduced Chapter 12 equatorial ODE (`GEM_Chap12.tex`, eq. 12-12), and
2. the full forced two-layer shallow-water PDEs (LHS external forcing vs. RHS hyperbolic wave operator),

using explicit operator factorization and differentiation, and derives the exact mathematical form of the **residual**—showing both analytically and empirically why the unmodeled residual takes the form of **traveling waves**.

---

## E.1 Exact Closure of the Chapter 12 ODE by Factorization and Differentiation

In `GEM_Chap12.tex` (Part 1, eqs. 12-2 to 12-12; cf. [lte_two_layer_derivation.md](../lte_two_layer_derivation.md) §5), separating the longitudinal standing wave $`X_s(\lambda) = \sin(s\lambda)`$ ($`X_s'' = -s^2 X_s`$) and applying the slaved-latitude chain rule $`\partial_\varphi = \dot{\varphi}^{-1} \partial_t`$ along the forced manifold $`\varphi(t) = \kappa_0 \tilde{F}(t)`$ reduces the meridional Helmholtz equation $`\partial_\varphi^2 Z + A Z = 0`$ to:

```math
\mathcal{L}_{\mathrm{Ch12}}[\zeta] \equiv \frac{1}{\dot{\varphi}}\frac{\mathrm{d}}{\mathrm{d}t}\left(\frac{1}{\dot{\varphi}}\frac{\mathrm{d}\zeta}{\mathrm{d}t}\right) + A\zeta = 0
```

### 1. Exact Operator Factorization
Define the first-order manifold derivative operator $`\mathcal{D}_\varphi \equiv \dot{\varphi}^{-1} \mathrm{d}/\mathrm{d}t`$. Because $`A`$ is constant for each separated eigenmode $`(n, s)`$, the second-order operator factors identically into two **commuting first-order factors**:

```math
\mathcal{L}_{\mathrm{Ch12}} = \left(\mathcal{D}_\varphi + i\sqrt{A}\right)\left(\mathcal{D}_\varphi - i\sqrt{A}\right) = \left(\frac{1}{\dot{\varphi}}\frac{\mathrm{d}}{\mathrm{d}t} + i\sqrt{A}\right)\left(\frac{1}{\dot{\varphi}}\frac{\mathrm{d}}{\mathrm{d}t} - i\sqrt{A}\right) = 0
```

Multiplying through by $`\dot{\varphi}^3`$ removes the coordinate singularity at turning points ($`\dot{\varphi} = 0`$):

```math
\dot{\varphi}\ddot{\zeta} - \ddot{\varphi}\dot{\zeta} + A\dot{\varphi}^3\zeta = 0
```

### 2. Closure Check by Explicit Differentiation
Consider a single found LTE winding mode $`\zeta_j(t) = A_j \sin\Phi_j(t)`$, where $`\Phi_j(t) \equiv \sqrt{A_j}\varphi(t) + \psi_j = 2\pi m_j \tilde{F}(t) + \psi_j`$ (identifying $`\sqrt{A_j}\kappa_0 = 2\pi m_j`$). Differentiating twice with respect to $`t`$:

```math
\dot{\zeta}_j = A_j \sqrt{A_j}\dot{\varphi}\cos\Phi_j
```

```math
\ddot{\zeta}_j = A_j \sqrt{A_j}\ddot{\varphi}\cos\Phi_j - A_j A_j \dot{\varphi}^2 \sin\Phi_j
```

Substituting into the desingularized Chapter 12 ODE gives:

```math
\dot{\varphi}\ddot{\zeta}_j - \ddot{\varphi}\dot{\zeta}_j + A_j \dot{\varphi}^3 \zeta_j = A_j \sqrt{A_j}\big(\dot{\varphi}\ddot{\varphi} - \ddot{\varphi}\dot{\varphi}\big)\cos\Phi_j + A_j\big(-A_j \dot{\varphi}^3 + A_j \dot{\varphi}^3\big)\sin\Phi_j \equiv 0
```

### Key Consequence for the Folded Post-Bessel Manifold $`\tilde{F}(t)`$
The closure is **identically zero** ($`\mathcal{R}_{\mathrm{Ch12}} \equiv 0`$) for **any** twice-differentiable manifold $`\tilde{F}(t)`$—even when $`\tilde{F}(t)`$ is **non-monotonic** ($`\mathrm{d}\tilde{F}/\mathrm{d}F \in [-7.02, +5.92]`$, as shown in [Appendix A.2](app_a_wkb_and_bessel_ansatz.md#a2-exact-apply_bessel-operator-vs-the-small-amplitude-eikonal)) and passes repeatedly through turning points where $`\dot{\tilde{F}} = 0`$. The linear barotropic term $`k_0 \tilde{F}`$ corresponds to the $`A \to 0`$ limit ($`\mathcal{D}_\varphi^2 \zeta = 0 \implies \zeta = c + k_0 \tilde{F}`$), which likewise closes identically.

---

## E.2 Full 2D+t PDE Closure: LHS Forcing vs. RHS Differential Operator

Now embed the found standing-wave solution back into the **full forced 2D+t shallow-water PDE** for vertical mode $`n \in \{0, 1\}`$ (equivalent wave speed $`c_0 \approx 200\text{ m s}^{-1}`$ barotropic, $`c_1 = \sqrt{g' h_1 h_2 / H} \approx 2\text{–}3\text{ m s}^{-1}`$ 1st baroclinic):

```math
\underbrace{\frac{c_n^2}{g}\left(\frac{\partial^2}{\partial\lambda^2} + \frac{\partial^2}{\partial\varphi^2}\right) U_n(\lambda, \varphi, t)}_{\text{LHS External Forcing } \mathcal{F}_{\mathrm{LHS}}} = \underbrace{\left[a^2 \frac{\partial^2}{\partial t^2} - c_n^2\left(\frac{\partial^2}{\partial\lambda^2} + \frac{\partial^2}{\partial\varphi^2}\right)\right] \zeta_n(\lambda, \varphi, t)}_{\text{RHS Wave Operator } \mathcal{L}_{\mathrm{PDE}}[\zeta_n]}
```

Take the displaced meridional standing mode with zonal wavenumber $`s`$ and meridional wavenumber $`k_y \equiv \sqrt{A_{n,s}}`$:

```math
\zeta_{n,s}(\lambda, \varphi, t) = A_{n,s} X_s(\lambda) \sin\Big(k_y\big(\varphi - \varphi(t)\big) + \psi_{n,s}\Big)
```

Differentiating each coordinate explicitly:

```math
\frac{\partial^2 \zeta_{n,s}}{\partial\lambda^2} = -s^2 \zeta_{n,s}, \qquad \frac{\partial^2 \zeta_{n,s}}{\partial\varphi^2} = -k_y^2 \zeta_{n,s}
```

```math
\frac{\partial \zeta_{n,s}}{\partial t} = -k_y \dot{\varphi}(t) A_{n,s} X_s(\lambda)\cos\Big(k_y\big(\varphi - \varphi(t)\big) + \psi_{n,s}\Big)
```

```math
\frac{\partial^2 \zeta_{n,s}}{\partial t^2} = -k_y^2 \dot{\varphi}(t)^2 \zeta_{n,s} - k_y \ddot{\varphi}(t) A_{n,s} X_s(\lambda)\cos\Big(k_y\big(\varphi - \varphi(t)\big) + \psi_{n,s}\Big)
```

Substituting into $`\mathcal{R}_{\mathrm{PDE}} \equiv \mathcal{L}_{\mathrm{PDE}}[\zeta_{n,s}] - \mathcal{F}_{\mathrm{LHS}}`$ yields the **exact PDE closure residual**:

```math
\mathcal{R}_{\mathrm{PDE}} = \underbrace{\Big[c_n^2(s^2 + k_y^2) - a^2 k_y^2 \dot{\varphi}(t)^2\Big]\zeta_{n,s}}_{\text{in-phase dispersion and Mach shift}} - \underbrace{a^2 k_y \ddot{\varphi}(t) A_{n,s} X_s(\lambda)\cos\Big(k_y\big(\varphi - \varphi(t)\big) + \psi_{n,s}\Big)}_{\text{quadrature inertial acceleration residual}} - \frac{c_n^2}{g}\nabla^2 U_n
```

### Exact Operator Factorization of the Hyperbolic Wave Operator & Two-Layer Commutator
1. **Constant-speed D'Alembert factorization** (zonal 1D waveguide):

```math
\mathcal{L}_n \equiv a^2 \frac{\partial^2}{\partial t^2} - c_n^2 \frac{\partial^2}{\partial \lambda^2} = \left(a\frac{\partial}{\partial t} - c_n\frac{\partial}{\partial\lambda}\right)\left(a\frac{\partial}{\partial t} + c_n\frac{\partial}{\partial\lambda}\right)
```

   Its nullspace consists of **eastward- and westward-propagating free traveling waves**, $`\zeta_{\mathrm{free}}(\lambda, t) = f_+(\lambda - c_n t / a) + f_-(\lambda + c_n t / a)`$.

2. **Two-layer variable-speed factorization** ($`c_1 = c_1(x, t) = \sqrt{g' H_1(x, t)}`$):
   Factoring the variable-speed operator produces a **non-zero commutator**:

```math
\left(\frac{\partial}{\partial t} - c_1\frac{\partial}{\partial x}\right)\left(\frac{\partial}{\partial t} + c_1\frac{\partial}{\partial x}\right)\eta_2 = \frac{\partial^2 \eta_2}{\partial t^2} - c_1^2 \frac{\partial^2 \eta_2}{\partial x^2} + \underbrace{\left(\frac{\partial c_1}{\partial t} - c_1\frac{\partial c_1}{\partial x}\right)\frac{\partial \eta_2}{\partial x}}_{\text{interior wave-scattering commutator } \mathcal{C}_{2\mathrm{L}}}
```

   Thus, whenever the thermocline thickness $`H_1(x, t)`$ varies in time or longitude, **left-going and right-going characteristics no longer decouple**: the commutator $`\mathcal{C}_{2\mathrm{L}}`$ continuously scatters energy between eastward Kelvin and westward Rossby traveling waves.

---

## E.3 Four Physical Mechanisms Generating Traveling-Wave Residuals

Setting $`\mathcal{L}_{\mathrm{PDE}}[\zeta_{\mathrm{res}}] = -\mathcal{R}_{\mathrm{PDE}}`$ shows that the unmodeled residual $`\zeta_{\mathrm{res}} = \zeta_{\mathrm{obs}} - \zeta_{\mathrm{LTE}}`$ is governed by four distinct traveling-wave channels:

1. **Impulse-Launched Traveling Waves (from $`\ddot{\varphi}`$ Kicks)**:
   Between annual impulses, $`|\Delta F| \approx 0.02\text{ mo}^{-1}`$ so the excursion Mach number $`\mathrm{Ma}_1 = a|\dot{\varphi}|/c_1 \ll 1`$ and the adiabatic standing-wave balance closes tightly. At the annual/semiannual comb impulses (`delA`, `delB`, $`|\Delta F| \approx 3.8`$), however, $`\ddot{\varphi}(t)`$ contains **localized $`\delta`$-function spikes**. By D'Alembert's factorization $`(a\partial_t - c_1\partial_\lambda)(a\partial_t + c_1\partial_\lambda)\zeta_{\mathrm{res}} = -\mathcal{R}_{\mathrm{imp}}`$, every impulse residual launches a pair of free traveling waves: an eastward equatorial **Kelvin wave** (2-month Pacific transit) and a westward equatorial **Rossby wave** (7–9-month transit).

2. **Imperfect Boundary Reflection & Delayed-Oscillator Echoes (`IR` / `IR_SIDE = -1`)**:
   A pure standing wave $`X_s(\lambda) = \cos(s\lambda)`$ requires ideal instantaneous reflection ($`R = 1`$) at both coastlines. For partial reflection $`|R| < 1`$, factoring the wavefield gives:

```math
e^{i(s\lambda - \omega t)} + R e^{i(-s\lambda - \omega t)} = \underbrace{2R\cos(s\lambda) e^{-i\omega t}}_{\text{standing wave}} + \underbrace{(1 - R) e^{i(s\lambda - \omega t)}}_{\text{unmatched traveling-wave residual}}
```

   In the solver, `IR` (`Model[i] = M_Raw[i] - IR * M_Raw[i - 12]`) captures the first 12-month round-trip reflection echo (and cold-side persistence under `IR_SIDE = -1`), leaving higher-order echoes $`\mathcal{O}(r^2 B^{24})`$ and transit-time mismatches ($`\tau \neq 12\text{ mo}`$) as traveling-wave residuals.

3. **Two-Layer Variable-Speed Commutator & Nonlinear Advection**:
   The commutator $`(\dot{c}_1 - c_1 c_{1,x})\partial_x\eta_2`$ plus the omitted nonlinear momentum advection $`(\mathbf{u}_1 \cdot \nabla)\mathbf{u}_1`$ and continuity nonlinearity $`\nabla\cdot(h_1\mathbf{u}_1)`$ generate finite-amplitude wave steepening (cnoidal/solitary Kelvin waves) and interior reflections not contained in a linear standing-wave basis.

4. **Chiral $`\beta`$-Plane Coriolis Dispersion (East–West Symmetry Breaking)**:
   Chapter 12 sets $`2\Omega\sin\varphi \approx 0`$ at the equator. Restoring the equatorial $`\beta`$-plane Coriolis term ($`f = \beta y`$) replaces the symmetric wave operator with the **chiral third-order Rossby–gravity operator**:

```math
\left[\frac{\partial}{\partial t}\left(\frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2} - \frac{1}{c_n^2}\frac{\partial^2}{\partial t^2}\right) + \beta\frac{\partial}{\partial x}\right] v_n = \mathcal{F}_{\beta}
```

   Because $`+\beta \partial_x v_n`$ breaks $`\lambda \to -\lambda`$ reflection symmetry, **no purely symmetric standing-wave basis $`\sin(s\lambda)`$ can close this operator**: the residual must contain a **chiral westward-propagating Rossby / coupled SST-mode traveling wave** (plus stochastic atmospheric MJO / westerly wind-burst forcing).

---

## E.4 Empirical Verification on Fitted `IP6` Equatorial Pacific Residuals (`1950–2023`)

If the standing-wave LTE model removes the symmetric basin-wide standing oscillation while leaving chiral/unmatched traveling waves in the residual $`e(x, t) = y_{\mathrm{obs}}(x, t) - \hat{y}_{\mathrm{LTE}}(x, t)`$, then cross-correlating the residuals across the four zonal Pacific boxes (`NINO4` West $`\to`$ `NINO34` $`\to`$ `NINO3` $`\to`$ `NINO12` Far East) should reveal a **non-zero directional lag asymmetry**.

Direct calculation on the 877 common monthly points (`1950–2023`) of `IP6_IRm1_F1_60_70` (positive lag = West leads East, negative lag = East leads West):

| Zonal Pair (West $`\to`$ East) | Series | Lag `-2 mo` | Lag `-1 mo` | Lag `0 mo` | Lag `+1 mo` | Lag `+2 mo` | Peak Lag | E–W Asymmetry $`\sum_{1}^{3}(r_{+l} - r_{-l})`$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NINO4` $`\to`$ `NINO34`** | Raw Obs | `+0.849` | `+0.892` | `+0.904` | `+0.862` | `+0.787` | `0 mo` | `-0.179` |
| **`NINO4` $`\to`$ `NINO34`** | **LTE Residual** | `+0.697` | **`+0.775`** | `+0.823` | `+0.745` | `+0.634` | `0 mo` | **`-0.172`** |
| **`NINO4` $`\to`$ `NINO3`** | Raw Obs | `+0.739` | `+0.766` | `+0.768` | `+0.728` | `+0.662` | `0 mo` | `-0.226` |
| **`NINO4` $`\to`$ `NINO3`** | **LTE Residual** | `+0.565` | **`+0.613`** | `+0.645` | `+0.580` | `+0.491` | `0 mo` | **`-0.209`** |
| **`NINO4` $`\to`$ `NINO12`** | Raw Obs | `+0.502` | **`+0.505`** | `+0.494` | `+0.470` | `+0.427` | **`-1 mo`** | `-0.232` |
| **`NINO4` $`\to`$ `NINO12`** | **LTE Residual** | `+0.239` | **`+0.241`** | `+0.241` | `+0.213` | `+0.172` | **`-1 mo`** | **`-0.213`** |
| **`NINO3` $`\to`$ `NINO12`** | Raw Obs | `+0.773` | `+0.816` | `+0.820` | `+0.757` | `+0.667` | `0 mo` | `-0.303` |
| **`NINO3` $`\to`$ `NINO12`** | **LTE Residual** | **`+0.577`** | **`+0.659`** | `+0.696` | `+0.583` | `+0.447` | `0 mo` | **`-0.372`** |

### Diagnostic Reading
- Every zonal pair in the LTE residual exhibits **consistent negative (East-leads-West) lag asymmetry**, peaking at **`-1 month`** for `NINO4 -> NINO12` and reaching **`-0.372`** for `NINO3 -> NINO12`—**stronger** than in the raw observations (`-0.303`).
- Removing the symmetric standing-wave LTE solution isolates a **chiral, westward-propagating traveling-wave residual** (coastal-to-central Pacific SST-mode / equatorial Rossby propagation at ~1–3 months lag), directly confirming the analytical PDE closure analysis above.

---

## E.5 Physical Acceptability and Closure Role of Observed Kelvin and Rossby Residuals

Are traveling-wave residuals physically acceptable—and can observed equatorial **Kelvin** (and **Rossby**) traveling waves legitimately resolve or close the Chapter 12 / two-layer PDEs? **Yes**, with a clear distinction between deterministic (forced) and stochastic (free) wave packets:

1. **General Solution of the Forced Hyperbolic PDE**:
   For any linear or weakly nonlinear hyperbolic wave operator $`\mathcal{L}_{\mathrm{PDE}}`$, the complete solution is the sum of the **particular standing-wave response** plus **homogeneous / impulse-launched traveling waves**:

```math
\zeta(\lambda, \varphi, t) = \zeta_{\mathrm{standing}}^{\mathrm{LTE}}(\lambda, \varphi, t) + \zeta_{\mathrm{Kelvin}}\left(\lambda - \frac{c_1}{a} t\right) + \zeta_{\mathrm{Rossby}}\left(\lambda + \frac{c_1}{(2\ell + 1)a} t\right)
```

   Because the seasonal comb kicks ($`\ddot{\varphi}`$), imperfect coastal reflection ($`|R| < 1`$), and chiral $`\beta`$-plane dispersion necessarily excite traveling modes, finding coherent traveling-wave energy in the residual is **physically expected and acceptable**—it confirms that the LTE basis is isolating the standing-wave eigenstructure rather than overfitting free propagating transients.

2. **Observability Distinction: Eastward Kelvin ($`D_{20}`$ / SSH) vs. Westward SST-Mode (Monthly SST)**:
   - **Eastward equatorial Kelvin waves** ($`c_1 \approx 2.4\text{–}2.8\text{ m s}^{-1}`$, ~2-month Pacific transit) are directly observed in subsurface thermocline depth ($`D_{20}`$, TAO/ORAS5) and altimetric SSH, where they carry the primary eastward recharge/discharge pulse. At **monthly SST** resolution, a 2-month eastward transit sits near the Nyquist limit and is overlaid by the slower **westward-propagating coupled SST-mode / Rossby wave** seen in Table E.4 (`NINO3 -> NINO12` E–W asymmetry `-0.372`).
   - Thus, **subsurface $`D_{20}`$ or 5-day pentad SSH** (cf. [enso_subsurface_d20.py](../enso_subsurface_d20.py)) is the sharpest observational testbed for directly closing the eastward Kelvin residual.

3. **Two Pathways for Closing the Residual (Without Exogenous Wind-Burst Crutches)**:
   - **Deterministic closure (tidally/seasonally launched Kelvin–Rossby circuits)**: The comb-launched and partially reflected traveling waves can be closed systematically by generalizing the single 12-month `IR` lag to a **multi-lag / cross-basin causal reflection kernel** (e.g., coupling a ~2-month eastward Kelvin lag `NINO4(t - 2 mo) -> NINO12(t)` with the ~7–10-month westward Rossby return). Crucially, this launches subsurface Kelvin waves **strictly from lunisolar tidal-comb steps and bathymetric conversion**, without invoking exogenous wind bursts—consistent with **Lin & Qian (2019)** ([doi:10.1038/s41598-019-49678-w](https://www.nature.com/articles/s41598-019-49678-w)) and the ambiguity of attributing causality to surface winds that can arise directly from pressure gradients over thermocline-tilting SST hot-spots.
   - **Free homogeneous transients**: Any remaining unforced intraseasonal traveling packets satisfy the **homogeneous PDE** ($`\mathcal{L}_{\mathrm{PDE}}[\zeta_{\mathrm{free}}] = 0`$, $`\mathcal{F}_{\mathrm{LHS}} = 0`$) and belong in the initial-value / internal-variability residual rather than the deterministic lunisolar-forced manifold.

---

## E.6 Source-Code Verification: `NINO3` LHS vs. RHS Time-Series Closure

To test closure directly in code, [nino3_pde_closure.py](nino3_pde_closure.py) evaluates all three differential balances on **`NINO3`** ($`150^\circ\text{W–}90^\circ\text{W}`$, leg 4 of `IP6_IRm1_F1_60_70`, `POLY Z52`, `IR_SIDE = -1`, $`N = 877`$ months `1950–2023`) using the 4-box equatorial Pacific stencil (`NINO4`, `NINO34`, `NINO3`, `NINO12`) with $`c_1 = 2.5\text{ m s}^{-1}`$ ($`c_1/a = 12.38\text{ rad yr}^{-1}`$).

**Why `NINO3` is the optimal demonstration target**:
1. Highest multi-fold `IP6` skill (`Tr = +0.758`, `5/5` positive CV folds, `IR_SIDE = -1` gain `+0.311`),
2. Sits squarely in the shallow equatorial cold tongue ($`\bar{H}_1 \approx 80\text{ m}`$) where equatorial Kelvin waves produce sharp SST impulses (`1972–73`, `1982–83`, `1997–98`, `2015–16`), and
3. Flanked by `NINO34` ($`-145^\circ`$) and `NINO12` ($`-85^\circ`$), enabling a direct 3-point finite-difference zonal Laplacian $`\partial_{\lambda\lambda}\zeta`$ at `NINO3` ($`-120^\circ`$).

![NINO3 PDE Closure: LHS Forcing vs RHS Differential Operator and Kelvin-Wave Residual Impulses](nino3_pde_closure.png)

### Quantitative Closure Summary (`1950–2023`, [nino3_pde_closure_stats.json](nino3_pde_closure_stats.json))

| Closure Level | LHS vs. RHS Quantity | Metric (`1950–2023`) | Physical Reading |
| :--- | :--- | :---: | :--- |
| **1. Manifold Integrator (Eq. 5)** | Tidal comb $`x_i`$ vs. $`\Delta F_i + \epsilon F_{i-1} + \mu\mathrm{sgn}(F_{i-1})`$ | **Exact** (machine precision) | Annual/semiannual comb kicks build the arched manifold |
| **2. Chapter 12 ODE (`eq. 12-12`)** | $`-\dot{\tilde{F}}\ddot{\zeta}_1 + \ddot{\tilde{F}}\dot{\zeta}_1`$ vs. $`(2\pi m_1)^2 \dot{\tilde{F}}^3 \zeta_1`$ ($`m_1 = 1.848`$) | **Max err $`= 1.5 \times 10^{-8}`$** | Exact algebraic closure through all folded turning points |
| **3. Interannual Acceleration** | $`\ddot{\zeta}_{\mathrm{LTE}}`$ vs. $`\ddot{\zeta}_{\mathrm{obs}}`$ ($`\sigma = 2.5\text{ mo}`$ Gaussian) | **`r = +0.537`** (`NINO3` value `r = +0.698`) | Observed 2nd time derivative tracks LTE standing acceleration over 73 yr |
| **4. Full 2-Layer Wave PDE** | $`\mathcal{F}_{\mathrm{LHS}}^{\mathrm{LTE}}`$ vs. $`\ddot{\zeta}_{\mathrm{obs}} - (c_1/a)^2\partial_{\lambda\lambda}\zeta_{\mathrm{obs}}`$ | `r = +0.201` (res std `254 °C yr⁻²`) | Zonal curvature $`(c_1/a)^2\partial_{\lambda\lambda}\zeta`$ dominates; sharp residual spikes align with `1972–73`, `1982–83`, `1997–98`, `2015–16` Kelvin/El Niño events |

---

## E.7 Layman's Support: Why Linearly Sloped Plateaus Fit the Wave Equation While Step Changes Require Kelvin Waves

An intuitive way to see why the staircase manifold $`F(t)`$ works so cleanly with Laplace's Tidal Equations is to separate each year into its two distinct pieces: the **quiet linearly sloped plateau** between impulses, and the **abrupt step change** when an annual/semiannual tidal impulse fires.

### 1. On the Linearly Sloped Plateaus ($`\dot{F} = \mathrm{const}`$, $`\ddot{F} = 0`$)
Between the annual tidal kicks, the Coulomb-damped integrator drifts at a nearly constant slope ($`\Delta F \approx -0.02\text{ mo}^{-1}`$):

```math
\dot{\varphi}(t) = v_0 = \mathrm{const}, \qquad \ddot{\varphi}(t) = 0
```

Because the **second time derivative disappears** ($`\ddot{\varphi} = 0`$) while the **first derivative is a constant** ($`v_0`$):
- In the **Chapter 12 ODE** ($`\dot{\varphi}\ddot{\zeta} - \ddot{\varphi}\dot{\zeta} + A\dot{\varphi}^3\zeta = 0`$), the middle term drops out completely, leaving an ordinary **constant-frequency simple harmonic oscillator**:

```math
\ddot{\zeta} + (A v_0^2) \zeta = 0
```

- In the **full 2D+t wave equation** (Section E.2), the troublesome acceleration residual ($`-a^2 k_y \ddot{\varphi}\cos(\cdot)`$) **vanishes identically**, and the wave-speed dispersion shift ($`a^2 k_y^2 v_0^2`$) reduces to a tiny constant.

In plain terms: **a linearly sloped plateau is an effortless, exact home for a standing wave.** The ocean simply oscillates smoothly without needing any extra forcing or traveling transients.

### 2. At the Step Changes ($`\ddot{F} \to \text{sharp impulse}`$)
At the annual or semiannual comb trigger (`delA`, `delB`), $`F(t)`$ jumps abruptly by several units ($`\vert\Delta F\vert \approx 3.8`$). At that instant, the slope $`\dot{\varphi}`$ changes suddenly, so **$`\ddot{\varphi}`$ spikes like a hammer strike (a Dirac impulse)**:
- A pure standing wave cannot absorb a sudden localized kick instantaneously across a 15,000 km ocean basin.
- To restore balance in the hyperbolic wave equation, the basin **must launch a traveling wave**—specifically, a fast eastward equatorial **Kelvin wave** (crossing the Pacific in ~2 months) paired with a slower westward **Rossby wave** (~7–9 months).

### 3. Physical Payoff: Why Sharp Plateaus Beat Smoothed Ramps
This simple distinction also explains our empirical finding in [Appendix A.1](app_a_wkb_and_bessel_ansatz.md#a1-continuous-wkb-manifold-vs-discrete-impulseiir-staircase): artificially rounding the sharp steps into smooth curved ramps (`IIR_BETA > 0`) degraded Baltic out-of-sample skill monotonically (`+0.287 -> +0.165 -> +0.073 -> -0.009`). Rounding the staircase makes $`\ddot{\varphi} \neq 0`$ *continuously* throughout the year, spoiling the quiet linear-plateau wave-equation balance rather than concentrating the traveling-wave response at the discrete seasonal step changes.
