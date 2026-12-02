# Two-Layer Stratified Fluid Augmentation of Laplace's Tidal Equations (`GEM_Chap12.tex`)

> **GitHub Math Formatting Note**: This document and its linked appendices use GitHub's preprocessor-safe math delimiters:
> - Inline math uses `` $`...`$ `` (dollar-backtick) so GitHub's Markdown parser passes nested braces, underscores, `\ddot`, `\dot{\tilde{F}}`, and `\mathrm` verbatim to MathJax.
> - Display equations use fenced ```` ```math ... ``` ```` blocks for the same reason.
> - A copy-pasteable `GEM_Chap12.tex` LaTeX fragment using `\begin{equation}` environments is included in Section 5.

---

## 1. Baseline 1-Layer LTE on a Gradual Manifold

In the single-layer equatorial $`\beta`$-plane formulation of Laplace's Tidal Equations (cf. `GEM_Chap12.tex`), separating the meridional Hermite–Gaussian waveguide mode $`\psi_n(y)`$ reduces the zonal dynamics to a 1D wave equation with slowly varying effective propagation speed $`c(t)`$:

```math
\frac{\partial^2 \eta}{\partial t^2} - c(t)^2 \frac{\partial^2 \eta}{\partial x^2} = 0
```

For a **gradual (adiabatic / WKB) manifold**—such as the ~140-year arched pre-Bessel manifold $`F_{\mathrm{pre}}(t)`$ produced by integrating the lunisolar tidal forcing—introducing the accumulated phase coordinate

```math
F_{\mathrm{pre}}(t) = \int^{t} c_{\mathrm{eff}}(t') dt'
```

transforms the non-autonomous waveguide into constant-coefficient standing-wave eigenmodes on a bounded basin $`x \in [0, L]`$:

```math
\eta(x, t) = \sum_{k} A_k \sin(k_x x) \sin\big(2\pi k F_{\mathrm{pre}}(t) + \psi_k\big)
```

This accounts for the outer sinusoidal windings $`\sin(2\pi k F)`$ on a gradual arched manifold, but a strictly linear 1-layer fluid does not by itself generate a *nested* $`\sin(\sin(\cdot))`$ phase modulation.

---

## 2. Two-Layer Stratified Ocean Equations

Augment the 1-layer shallow-water system with a **2-layer stratified fluid**:

- **Upper mixed layer**: density $`\rho_1`$, thickness $`H_1(x, t) = \bar{H}_1 + h_1(x, t)`$, horizontal velocity $`\mathbf{u}_1`$.
- **Deep abyssal layer**: density $`\rho_2 = \rho_1 + \Delta\rho`$, thickness $`H_2(x, t) = \bar{H}_2 + h_2(x, t)`$ with $`\bar{H}_1 \ll \bar{H}_2`$, horizontal velocity $`\mathbf{u}_2`$.
- **Reduced gravity**: $`g' = g \Delta\rho / \rho_2`$.

The coupled momentum and continuity equations on the equatorial $`\beta`$-plane ($`f = \beta y`$) are:

```math
\frac{\partial \mathbf{u}_1}{\partial t} + (\mathbf{u}_1 \cdot \nabla)\mathbf{u}_1 + f \hat{\mathbf{k}} \times \mathbf{u}_1 = -g \nabla \eta_1 + \mathbf{G}_{\mathrm{ext}}(t, \mathbf{x}) - \nu_1 \mathbf{u}_1
```

```math
\frac{\partial \mathbf{u}_2}{\partial t} + (\mathbf{u}_2 \cdot \nabla)\mathbf{u}_2 + f \hat{\mathbf{k}} \times \mathbf{u}_2 = -g \nabla \eta_1 - g' \nabla \eta_2 + \mathbf{G}_{\mathrm{ext}}(t, \mathbf{x}) - \nu_2 \mathbf{u}_2
```

```math
\frac{\partial H_j}{\partial t} + \nabla \cdot (H_j \mathbf{u}_j) = 0, \qquad j \in \{1, 2\}
```

where $`\eta_1 = H_1 + H_2 - (\bar{H}_1 + \bar{H}_2)`$ is the free-surface elevation, $`\eta_2 = H_2 - \bar{H}_2`$ is the pycnocline (thermocline) interface displacement, and $`\mathbf{G}_{\mathrm{ext}}(t, \mathbf{x}) = -\nabla V_{\mathrm{tide}} - a\dot{\delta\Omega}\hat{\mathbf{e}}_x - \nabla\Phi_{\mathrm{pole}}`$ is the strictly external gravitational-tidal and rotational body force.

> **Guiding Principle — No Exogenous Wind Forcing**: An enduring sub-objective of this analysis is to **refrain from invoking surface wind stress $`\boldsymbol{\tau}_{\mathrm{wind}}`$ as an external forcing**. Wind itself is a fluid motion that must be forced; without an independent mechanism for the wind, treating it as an exogenous input merely pushes the causal question up one layer and serves as a crutch when other explanations fail. Moreover, separating cause and effect in surface winds is intrinsically ambiguous: winds derive directly from horizontal atmospheric pressure gradients, which can arise strictly from SST hot-spots created by subsurface thermocline tilting. This perspective aligns with **Lin & Qian (2019)** (*Switch Between El Niño and La Niña is Caused by Subsurface Ocean Waves Likely Driven by Lunar Tidal Forcing*, *Scientific Reports* **9**, 13106, [doi:10.1038/s41598-019-49678-w](https://www.nature.com/articles/s41598-019-49678-w)), who present evidence that ENSO phase transitions originate in lunisolar-forced subsurface ocean waves rather than exogenous surface wind forcing. Any air–sea momentum exchange is therefore treated as an **internal coupled state interaction**, not an external driver.

Linearizing about the resting state separates the system into two normal modes with widely separated phase speeds:

```math
c_0 = \sqrt{g(\bar{H}_1 + \bar{H}_2)} \approx 200\text{ m s}^{-1} \quad \text{(barotropic / external)}
```

```math
\bar{c}_1 = \sqrt{g' H_{\mathrm{eq}}} \approx 2\text{–}3\text{ m s}^{-1}, \qquad H_{\mathrm{eq}} = \frac{\bar{H}_1 \bar{H}_2}{\bar{H}_1 + \bar{H}_2} \approx \bar{H}_1 \quad \text{(1st baroclinic / thermocline)}
```

---

## 3. Thermocline Self-Modulation and the Emergence of $`\sin(\sin(\cdot))`$

The ~100$`\times`$ speed separation between $`c_0`$ and $`\bar{c}_1`$ creates a natural two-stage modulation:

1. **Barotropic forcing drives the gradual manifold $`F_{\mathrm{pre}}(t)`$**:
   The fast barotropic mode responds directly to lunisolar tidal/LOD torque and integrates slowly into the gradual arched manifold $`F_{\mathrm{pre}}(t)`$.

2. **Primary baroclinic (thermocline) standing wave**:
   Coupling between the barotropic forcing and the thermocline (via bathymetric scattering and boundary reflection) excites a fundamental pycnocline oscillation of relative amplitude $`\epsilon = \Delta H_1 / \bar{H}_1`$:

```math
H_1(t) = \bar{H}_1 \Big[1 + \epsilon \sin\big(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0\big)\Big]
```

3. **Finite-amplitude modulation of the internal wave speed $`c_1(t)`$**:
   Because the baroclinic gravity-wave speed depends directly on the instantaneous upper-layer thickness $`H_1(t)`$, every higher baroclinic eigenmode propagating along the waveguide experiences a modulated phase speed:

```math
c_1(t) = \bar{c}_1 \sqrt{1 + \epsilon \sin\Theta} = \bar{c}_1 \left[\left(1 - \frac{\epsilon^2}{16}\right) + \frac{\epsilon}{2}\sin\Theta + \frac{\epsilon^2}{16}\cos(2\Theta) + \mathcal{O}(\epsilon^3)\right]
```

where $`\Theta(t) \equiv 2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0`$.

4. **Post-Bessel self-modulated manifold $`F_{\mathrm{post}}(t)`$**:
   Evaluating the WKB phase integral (eikonal) along the modulated thermocline yields:

```math
F_{\mathrm{post}}(t) = F_{\mathrm{pre}}(t) + \beta_1 \sin\big(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0\big) + \beta_2 \cos\big(4\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + 2\phi_0\big)
```

This maps directly onto `Apply_Bessel` in `src/gem-lte-primitives.adb`:
- $`\beta_1 \sin\Theta \longleftrightarrow \mathrm{impA}\sin(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}) + \mathrm{impB}\cos(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}})`$,
- $`\beta_2 \cos(2\Theta) \longleftrightarrow`$ the second-harmonic cosine term (`bg2`), emerging automatically at $`\mathcal{O}(\epsilon^2)`$ with $`|\beta_2 / \beta_1| \approx \epsilon / 8`$.

5. **Nested $`\sin(\sin(\cdot))`$ standing waves and Jacobi–Anger sidebands**:
   Substituting $`F_{\mathrm{post}}(t)`$ into the $`k`$-th basin standing-wave eigenmode produces the nested modulation:

```math
\eta_k(x, t) = A_k \sin(k_x x) \sin\Big(2\pi k F_{\mathrm{pre}}(t) + z_k \sin\big(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0\big) + \psi_k\Big)
```

with wavenumber-proportional modulation index $`z_k = 2\pi k \beta_1`$. Expanding via the **Jacobi–Anger identity**:

```math
\sin\big(\Phi_k + z_k \sin\Theta\big) = \sum_{m=-\infty}^{\infty} J_m(z_k) \sin\big(\Phi_k + m\Theta\big), \qquad \Phi_k(t) = 2\pi k F_{\mathrm{pre}}(t) + \psi_k
```

yields the characteristic Bessel-weighted comb of sidebands observed in ENSO, PDO, NAO, and Baltic sea-ice/SST spectra.

---

## 4. Physical Correspondence with Fitted `POLY Z52` Parameters

| 2-Layer Physical Quantity | Code Parameter | Atlantic (`Dec2026/baltic_070_poly`) | IndoPacific (`Dec2026/ip3_z52_poly`) | Physical Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| Baroclinic basin wavenumber $`k_{\mathrm{bes}} \propto L / \bar{c}_1`$ | `besk` | `0.1997 – 0.2012` | `0.2307` | Basin-width to internal-wave-speed ratio |
| 1st-order thermocline phase amplitude $`\beta_1`$ | $`\sqrt{\mathrm{impA}^2 + \mathrm{impB}^2}`$ | `3.56 – 3.91` | `4.03 – 4.04` | Primary pycnocline modulation depth |
| 2nd-order $`\mathcal{O}(\epsilon^2)`$ correction $`\beta_2`$ | `bg`, `bg2` | `|bg| ≈ 0.31 – 0.33` | `|bg| ≈ 0.32 – 0.33` | Small perturbative $`\cos(2\Theta)`$ shift |
| Shallow-layer drag asymmetry $`\propto 1/H_1`$ | `IR_SIDE = -1` | Helpful on Baltic/AMO; neutral on TNA | **Strong OOS gain** (`+0.248` Mean HO) | Shoaled (cold/La Niña) thermocline increases surface drag & entrainment |

In particular, interfacial entrainment and upper-layer dissipation scale inversely with layer thickness $`H_1`$:

```math
\gamma_{\mathrm{eff}}(t) \propto \frac{1}{H_1(t)} = \frac{1}{\bar{H}_1 (1 + \epsilon \sin\Theta)} \approx \frac{1}{\bar{H}_1}\big(1 - \epsilon \sin\Theta + \dots\big)
```

When the thermocline **shoals** ($`\epsilon\sin\Theta < 0`$, cold/La Niña phase), effective damping is enhanced relative to the deepened warm phase—directly explaining why cold-side impulse-response damping (`IR_SIDE = -1`) consistently improves IndoPacific out-of-sample skill.

---

## 5. Ready-to-Paste LaTeX Fragment for `GEM_Chap12.tex`

```latex
\subsection{Two-Layer Stratified Augmentation and Nested Phase Modulation}

To account for the nested $\sin(\sin(\cdot))$ phase modulation on a gradual arched manifold
$F_{\mathrm{pre}}(t)$, consider a two-layer stratified equatorial ocean consisting of an upper
mixed layer of density $\rho_1$ and thickness $H_1(x,t) = \bar{H}_1 + h_1(x,t)$ overlying a deep
layer of density $\rho_2 = \rho_1 + \Delta\rho$ and thickness $H_2 \gg H_1$, with reduced gravity
$g' = g\,\Delta\rho/\rho_2$. The linearized normal modes separate into a fast barotropic mode,
$c_0 = \sqrt{g(\bar{H}_1 + \bar{H}_2)} \approx 200\,\mathrm{m\,s^{-1}}$, which integrates the
lunisolar tidal torque into the gradual manifold $F_{\mathrm{pre}}(t)$, and a slow first
baroclinic (thermocline) mode with equilibrium phase speed
$\bar{c}_1 = \sqrt{g' H_{\mathrm{eq}}} \approx 2\text{--}3\,\mathrm{m\,s^{-1}}$, where
$H_{\mathrm{eq}} = \bar{H}_1 \bar{H}_2 / (\bar{H}_1 + \bar{H}_2) \approx \bar{H}_1$.

Coupling of the gradual barotropic forcing into the pycnocline excites a primary thermocline
standing oscillation of relative amplitude $\epsilon = \Delta H_1 / \bar{H}_1$,
\begin{equation}
  H_1(t) = \bar{H}_1 \Bigl[1 + \epsilon \sin\bigl(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0\bigr)\Bigr].
\end{equation}
Because the internal gravity-wave speed depends on the local upper-layer thickness, every
baroclinic mode riding on the thermocline experiences a finite-amplitude speed modulation:
\begin{equation}
  c_1(t) = \bar{c}_1 \sqrt{1 + \epsilon \sin\Theta}
         = \bar{c}_1 \left[\left(1 - \frac{\epsilon^2}{16}\right)
           + \frac{\epsilon}{2}\sin\Theta
           + \frac{\epsilon^2}{16}\cos(2\Theta)
           + \mathcal{O}(\epsilon^3)\right],
\end{equation}
where $\Theta(t) \equiv 2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0$.
Integrating the WKB eikonal along the modulated waveguide replaces $F_{\mathrm{pre}}(t)$ with
the self-modulated (post-Bessel) manifold
\begin{equation}
  F_{\mathrm{post}}(t) = F_{\mathrm{pre}}(t)
    + \beta_1 \sin\bigl(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0\bigr)
    + \beta_2 \cos\bigl(4\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + 2\phi_0\bigr),
\end{equation}
where $|\beta_2 / \beta_1| \approx \epsilon / 8$. Substituting $F_{\mathrm{post}}(t)$ into the
$k$-th standing-wave basin eigenmode yields the nested phase-modulated solution and its
Jacobi--Anger expansion:
\begin{equation}
  \eta_k(x,t) = A_k \sin(k_x x)\,
    \sin\Bigl(2\pi k F_{\mathrm{pre}}(t) + z_k \sin\Theta(t) + \psi_k\Bigr)
  = A_k \sin(k_x x) \sum_{m=-\infty}^{\infty} J_m(z_k)\,\sin\bigl(2\pi k F_{\mathrm{pre}}(t) + m\Theta(t) + \psi_k\bigr),
\end{equation}
with modulation index $z_k = 2\pi k \beta_1$. Furthermore, because upper-layer interfacial entrainment
and dissipation scales as $1/H_1(t) \approx \bar{H}_1^{-1}(1 - \epsilon\sin\Theta)$,
thermocline shoaling (cold/La Ni\~na phase) enhances damping relative to thermocline deepening,
providing a physical basis for asymmetric cold-side damping (\texttt{IR\_SIDE=-1}).
```

---

## 6. Critical Evaluation of Premises, Ansatz, and Empirical Scope

While Sections 1–5 provide a compelling physical motivation for why a stratified ocean produces nested $`\sin(\sin(\cdot))`$ modulation and cold-side asymmetry, a direct code-and-data audit against the exact Ada solver (`src/gem-lte-primitives.adb`, `src/gem-lte-primitives-refine.adb`) and `POLY Z52` fits across **climate indices**, **89 Kaplan SST V2 quads**, and **Mean Sea Level (MSL)** reveals several important mathematical gaps and one sign reversal. Full derivations and quantitative tables are linked in the appendices below:

- [Appendix A: WKB Eikonal, Discrete IIR–Impulse Sampling, and the `Apply_Bessel` Ansatz](appendices/app_a_wkb_and_bessel_ansatz.md)
- [Appendix B: `IR_SIDE=-1` Gated Lagged Feedback vs. Two-Layer $`1/H_1`$ Thermocline Damping](appendices/app_b_ir_side_thermocline_damping.md)
- [Appendix C: Quantitative Empirical Audit Across Climate Indices, 89 SST Quads, and MSL](appendices/app_c_empirical_audit_indices_sst_msl.md)
- [Appendix D: Unifying and Discriminating Oceanic, Atmospheric (QBO), and Solid-Body (Pole Tide / dLOD) Regimes](appendices/app_d_ocean_atmos_solid_earth_unification.md)
- [Appendix E: PDE Closure by Factorization and Differentiation, and Traveling-Wave Residuals](appendices/app_e_pde_closure_and_traveling_residuals.md)
- [Appendix F: Baltic Rapid Cycling — Direct Pole Tide vs. High-Winding Spectral Allocation](appendices/app_f_baltic_pole_tide_and_high_windings.md)
- [Appendix G: Cross-Basin Climate Teleconnections, Exact LTE Covariance Decomposition, and the Two-Manifold Global Split](appendices/app_g_climate_teleconnections.md)

### 6.1 Premise-by-Premise Audit Matrix

| # | Premise / Ansatz in Sections 1–4 | Exact Solver / Empirical Reality | Verdict | Details |
| :-: | :--- | :--- | :---: | :--- |
| **P1** | Smooth adiabatic WKB integral $`F_{\mathrm{pre}}(t) = \int c_{\mathrm{eff}}(t') dt'`$ | `IIR` is a discrete annual/semi-annual delta-impulse-sampled leaky integrator with Coulomb sign damping (`-sgn(F) * lagC`). Smoothing plateaus (`IIR_BETA > 0`) degrades Baltic OOS monotonically (`+0.287 -> -0.009`). | **Partial (Envelope Only)** | [Appendix A.1](appendices/app_a_wkb_and_bessel_ansatz.md#a1-continuous-wkb-manifold-vs-discrete-impulseiir-staircase) |
| **P2** | Barotropic $`\to`$ baroclinic two-stage separation ($`c_0 \approx 200`$ vs. $`\bar{c}_1 \approx 2\text{–}3\text{ m s}^{-1}`$) | Strongly supported structurally: a single shared `lpap` + basin `besk` transfers skillfully across multi-leg indices and all 89 SST quads; enforcing a fixed basin manifold (`MAXH=9`) eliminates `5.24×` OOB spatial decoherence (`1.08×`). | **Supported** | [Appendix C.2](appendices/app_c_empirical_audit_indices_sst_msl.md#c2-89-kaplan-sst-v2-quads-and-global-mean-sst-1880-2050) |
| **P3** | Small-$`\epsilon`$ wave-speed expansion $`c_1 = \bar{c}_1 \sqrt{1 + \epsilon\sin\Theta}`$ giving monotonic $`F_{\mathrm{post}}`$ | **Falsified in the small-$`\epsilon`$ regime**: fitted $`\mathrm{d}F_{\mathrm{post}}/\mathrm{d}F_{\mathrm{pre}}`$ changes sign (`[-5.76, +5.27]` in `ATL4`, `[-7.02, +5.92]` in `IP3`). $`F_{\mathrm{post}}`$ is a **folded / strong phase-modulation map**, not an integral of a strictly positive speed $`c_1(t) > 0`$. | **Needs Revision (Strong-FM Ansatz)** | [Appendix A.2](appendices/app_a_wkb_and_bessel_ansatz.md#a2-exact-apply_bessel-operator-vs-the-small-amplitude-eikonal) |
| **P4** | 2nd-harmonic ratio $`\vert \beta_2/\beta_1\vert  \approx \epsilon/8`$ and phase-locked $`+\cos(2\Theta)`$ | Empirically $`\beta_2/\beta_1 = 0.166\text{–}0.221`$ (4–5$`\times`$ too large for $`\epsilon/8`$; requires $`\epsilon > 1`$) and `Apply_Bessel` uses unaligned `offs ≈ 0`, `bg ≈ ±0.32` ($`\cos\Delta\psi_2 \approx -0.35`$ in IP, $`+0.43`$ in ATL quads). Points to finite-amplitude wave steepening / cnoidal distortion rather than $`\sqrt{H_1}`$ Taylor expansion. | **Falsified as Small-$`\epsilon`$ Taylor Term** | [Appendix A.2](appendices/app_a_wkb_and_bessel_ansatz.md#a2-exact-apply_bessel-operator-vs-the-small-amplitude-eikonal) |
| **P5** | Nested $`\sin(\sin(\cdot))`$ & Jacobi–Anger sideband comb with $`z_k = 2\pi k \beta_1`$ | Mathematically exact for all real $`z_k`$. Fitted models operate in the **wideband FM regime** ($`z_k \in [1.2, 5.3]\text{ rad}`$ in `ATL4`, $`[5.8, 21.4]\text{ rad}`$ in `IP3`), explaining rich interannual spectra from only 3–5 `ltep` wavenumbers. | **Validated (Wideband FM)** | [Appendix A.3](appendices/app_a_wkb_and_bessel_ansatz.md#a3-strong-modulation-jacobianger-bandwidth-z_k) |
| **P6** | `IR_SIDE = -1` represents enhanced cold-side friction ($`\gamma_{\mathrm{eff}} \propto 1/H_1`$) | **Sign reversal**: fitted `IR` is universally negative (`-0.02` to `-0.60`), so $`M[i] = M_{\mathrm{raw}}[i] + \vert \mathrm{IR}\vert  M_{\mathrm{raw}}[i-12]`$ on cold states. Physically this is **12-month cold-side persistence (multi-year La Niña / slow recharge)**, not enhanced cold-side friction. Strongly confirmed by monotonic West$`\to`$East `IP6` gain (`NINO4 +0.192` $`\to`$ `NINO12 +0.340`) and negative controls on deep warm-pool `IODE` (`-0.183`), Indian quads (`+0.150` vs `+0.238`), and `TNA`. | **Sign-Corrected & Regime-Validated** | [Appendix B](appendices/app_b_ir_side_thermocline_damping.md) |
| **P7** | Basin-width scaling $`k_{\mathrm{bes}} \propto L / \bar{c}_1`$ | Clean empirical dichotomy (`ATL ≈ 0.200–0.201`, `IP ≈ 0.231`), but the `1.15×` ratio is much smaller than the ~`2.8×` equatorial Pacific/Atlantic width ratio—indicating an effective basin-coupled mode rather than bare $`L/\bar{c}_1`$. Also note `quad89_poly_z52` tightness is partly regularizer/seed-induced (`REFINE_ANCHOR_SEED`). | **Qualitative / Effective** | [Appendix C.1](appendices/app_c_empirical_audit_indices_sst_msl.md#c1-basin-scale-climate-indices-atl4-ip3-ip6) |

### 6.2 Cross-Domain Summary: Indices vs. 89 SST Quads vs. MSL

1. **Climate Indices (`ATL4`, `IP3`, `IP6`)**: Best match to the two-layer baroclinic picture. The wideband Jacobi–Anger carrier + Pacific cold-side persistence (`IR_SIDE = -1`) yields robust 5-fold OOS skill across Atlantic (`Baltic` `5/5` pos, Mean HO `+0.203`) and IndoPacific (`IP6` `23/30` pos, Mean HO `+0.181`, `dLOD1 = 0.993`).
2. **89 Kaplan SST V2 Quads & Global SST (`1880–2050`)**: Validates the shared basin-manifold premise (`1950–2023` Global Monthly SST `CC = +0.968`, `RMS = 0.056 °C`, HO `2000–05` `+0.544`), while exposing two actionable refinements: (i) Indian Ocean quads should use `IR_SIDE = 0` rather than `-1` (matching `IODE`), and (ii) multi-decadal extrapolation (`1880–1949`, `2024–2050`) requires locking quads to a shared basin manifold (`MAXH=9`, `1.08×` coherence) or an index composite (`8-idx`, `+0.737` OOB detr CC) to prevent per-quad `lpap` phase drift (`5.24×` collapse).
3. **Mean Sea Level (`brestexcl`, `88`, `111`, `155`)**: Sea level superposes baroclinic steric height ($`-(\Delta\rho/\rho_2)h_1`$) with barotropic inverted-barometer and wind-setup responses. Steric/basin-coupled gauges (`111` in `IP_EXT6` `+0.28` HO; `88` in `ATL_EUR_MSL4` `+0.42` HO) lock cleanly onto the two-layer basin manifolds, whereas high-pass barotropic shelf gauges (`brestexcl`, `+0.624` standalone HO) require low harmonic order (`NH=4, NM=5`, `IR_SIDE=0`) to avoid overfitting barotropic noise with baroclinic sidebands.

### 6.3 Recommended Revisions Before Incorporating Section 5 into `GEM_Chap12.tex`

1. Replace the small-$`\epsilon`$ monotonic eikonal claim (`|beta_2/beta_1| ≈ eps/8`) with a **finite-amplitude / wideband phase-modulation ansatz** (noting that $`2\pi k_{\mathrm{bes}} \beta_1 > 1`$ places the model in the strong-modulation regime where $`\beta_2`$ reflects nonlinear wave steepening / cnoidal harmonic distortion).
2. Replace "enhanced cold-side damping ($`\gamma_{\mathrm{eff}} \propto 1/H_1`$)" for `IR_SIDE = -1` with **asymmetric cold-side recharge–discharge persistence** ($`\mathrm{IR} < 0 \implies`$ 12-month multi-year La Niña persistence in the shallow eastern Pacific cold tongue, absent in deep warm-pool `IODE` and `TNA`).
3. Explicitly note that `F_pre` is generated via **annual/semi-annual stroboscopic impulse sampling + leaky Coulomb-damped integration**, with the adiabatic WKB interpretation applying to its multi-decadal envelope rather than sub-annual smoothness.
