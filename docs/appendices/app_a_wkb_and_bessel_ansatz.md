# Appendix A: WKB Eikonal, Discrete IIR–Impulse Sampling, and the `Apply_Bessel` Ansatz

> Return to main evaluation: [lte_two_layer_stratified_modulation.md](../lte_two_layer_stratified_modulation.md)

This appendix audits the mathematical bridge between the two-layer shallow-water PDEs (Section 2 of the main document) and the exact discrete operators implemented in `src/gem-lte-primitives.adb` (`IIR`, `Resolve_Bessel_Params`, `Apply_Bessel`, and `LTE`).

---

## A.1 Continuous WKB Manifold vs. Discrete Impulse–IIR Staircase

### Premise in Section 1 & Section 3
Section 1 defines the pre-Bessel manifold as a smooth adiabatic phase integral:

```math
F_{\mathrm{pre}}(t) = \int^{t} c_{\mathrm{eff}}(t') dt'
```

which assumes $`F_{\mathrm{pre}}(t)`$ is differentiable and slowly varying on the interannual scale so that a standard WKB eikonal applies to the 1D wave equation $`\partial_{tt}\eta - c(t)^2 \partial_{xx}\eta = 0`$.

### Exact Ada Implementation (`IIR` in `src/gem-lte-primitives.adb:458-550`)
In the solver, $`F_{\mathrm{pre}}(t)`$ is **not** a continuous integral of a wave speed. Instead, the compact lunisolar forcing (`GEM.Tidal_Poly`, 52 Meeus-free gravitational monomials in tier `Z52`) is impulse-sampled once or twice per year (at the annual/semi-annual locking phases `delA`, `delB`, `asym`) and passed through a first-order **piecewise-linear leaky integrator with Coulomb-like sign damping**:

```math
F_{\mathrm{pre}}[i] = u[i] + a_{\mathrm{lag}} F_{\mathrm{pre}}[i-1] - c_{\mathrm{lag}} \operatorname{sgn}\big(F_{\mathrm{pre}}[i-1]\big)
```

where $`a_{\mathrm{lag}} = \operatorname{clip}(\mathrm{lagA}, 0, 1)`$, $`c_{\mathrm{lag}} = \mathrm{lagC}`$, and $`u[i]`$ is the impulse-sampled tidal forcing. Between annual impulses, $`u[i] = 0`$, so $`F_{\mathrm{pre}}`$ evolves as a sequence of **piecewise-exponential/linear plateaus** rather than a smooth sinusoid.

### Empirical Test of the Smoothness Premise
If the continuous WKB premise were literally required at sub-annual scales, smoothing the inter-impulse plateaus of $`F_{\mathrm{pre}}`$ should improve physical fidelity and out-of-sample (OOS) skill. A direct controlled test (`IIR_BETA` 2-pole plateau smoothing on `Dec2026/baltic_070_poly`) showed the exact opposite:

| Plateau Smoothing `IIR_BETA` | Baltic OOS CC (`1960-1970`) | Behaviour |
| :---: | :---: | :--- |
| `0.00` (sharp staircase) | **`+0.287`** | Best OOS skill |
| `0.15` | `+0.165` | Monotonic degradation |
| `0.30` | `+0.073` | Monotonic degradation |
| `0.50` | `-0.009` | Skill destroyed |

### Verdict on Premise A.1
- **On the multi-decadal envelope (~120–140 yr arch)**: The gradual-manifold / adiabatic-envelope picture holds qualitatively; $`F_{\mathrm{pre}}`$ varies smoothly on decadal scales across $`[-2.8, 37.7]`$.
- **On the annual/sub-annual scale**: The continuous WKB integral is **not** the literal mechanism. The annual delta-impulse + IIR staircase acts as a **stroboscopic (Poincaré) map** sampling the high-frequency lunisolar tide (fortnightly/monthly/annual beats) at fixed seasonal locking phases (seasonal phase-locking of ENSO / winter NAO). Preserving sharp annual transitions is essential for OOS generalization.

---

## A.2 Exact `Apply_Bessel` Operator vs. the Small-Amplitude Eikonal

### Premise in Section 3
Section 3 posits a small-amplitude ($`\epsilon = \Delta H_1 / \bar{H}_1 \ll 1`$) thermocline oscillation:

```math
c_1(t) = \bar{c}_1 \sqrt{1 + \epsilon \sin\Theta} = \bar{c}_1 \left[\left(1 - \frac{\epsilon^2}{16}\right) + \frac{\epsilon}{2}\sin\Theta + \frac{\epsilon^2}{16}\cos(2\Theta) + \mathcal{O}(\epsilon^3)\right]
```

and maps its phase integral onto `Apply_Bessel` as:

```math
F_{\mathrm{post}}(t) = F_{\mathrm{pre}}(t) + \beta_1 \sin\Theta + \beta_2 \cos(2\Theta), \qquad \Theta = 2\pi k_{\mathrm{bes}} F_{\mathrm{pre}} + \phi_0
```

with two falsifiable quantitative predictions:
1. **Monotonicity**: Because $`c_1(t) > 0`$ everywhere for $`|\epsilon| < 1`$, the eikonal integral $`F_{\mathrm{post}}(F_{\mathrm{pre}})`$ must be **strictly monotonic** ($`\mathrm{d}F_{\mathrm{post}}/\mathrm{d}F_{\mathrm{pre}} > 0`$).
2. **2nd-harmonic amplitude and phase lock**: $`|\beta_2 / \beta_1| \approx \epsilon / 8 \approx 0.03\text{–}0.05`$ (for realistic $`\epsilon \approx 0.25\text{–}0.40`$), and the 2nd harmonic must be phase-locked to $`+\cos(2\Theta)`$ (alignment cosine $`= +1.000`$).

### Exact Ada Implementation (`Resolve_Bessel_Params` & `Apply_Bessel`, `src/gem-lte-primitives.adb:953-999`)
For all standard multi-mode runs (`NM > 1`, typically `NM = 3` or `5`), `Apply_Bessel` evaluates:

```math
F_{\mathrm{post}} = F_{\mathrm{pre}} + \mathrm{impA}\sin(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}) + \mathrm{impB}\cos(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}) + \mathrm{offs} \cdot \mathrm{impA}\sin(4\pi k_{\mathrm{bes}} F_{\mathrm{pre}}) + \mathrm{bg} \cdot \mathrm{impB}\cos(4\pi k_{\mathrm{bes}} F_{\mathrm{pre}})
```

Note the structural coupling: `offs` multiplies only the $`\sin(4\pi k_{\mathrm{bes}} F_{\mathrm{pre}})`$ term, while `bg` multiplies only the $`\cos(4\pi k_{\mathrm{bes}} F_{\mathrm{pre}})`$ term. Writing the 1st harmonic as $`\beta_1 \sin(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}} + \phi_1)`$ with $`\beta_1 = \sqrt{\mathrm{impA}^2 + \mathrm{impB}^2}`$ and $`\phi_1 = \operatorname{atan2}(\mathrm{impB}, \mathrm{impA})`$, the 2nd harmonic has amplitude $`\beta_2 = \sqrt{(\mathrm{offs}\cdot\mathrm{impA})^2 + (\mathrm{bg}\cdot\mathrm{impB})^2}`$.

### Quantitative Falsification of All Three Small-$`\epsilon`$ Predictions

Evaluating the exact fitted `POLY Z52` parameters directly from disk (`ATL4`, `IP3`, `IP6`, and all 89 Kaplan SST quads):

| Test Quantity | Small-$`\epsilon`$ Eikonal Prediction | Fitted `ATL4` (`NAO–TNA`) | Fitted `IP3` (`NINO4–IODE`) | Fitted 89 SST Quads (Medians) |
| :--- | :---: | :---: | :---: | :---: |
| $`\mathrm{d}F_{\mathrm{post}}/\mathrm{d}F_{\mathrm{pre}}`$ range | Strictly $`> 0`$ | **`[-5.76, +5.27]`** | **`[-7.02, +5.92]`** | Strongly non-monotonic |
| Amplitude ratio $`\beta_2 / \beta_1`$ | $`\epsilon / 8 \approx 0.03\text{–}0.05`$ | **`0.166 – 0.221`** | **`0.191 – 0.194`** | ATL `0.166`, IP `0.194` |
| Phase-lock alignment $`\cos\Delta\psi_2`$ | **`+1.000`** | `-0.40` to `+0.43` | `-0.36` to `-0.33` | ATL `+0.431`, IP `-0.345` |
| Effective `offs` vs `bg` | Coupled via $`\phi_1`$ | `offs ≈ 0.00`, `bg ≈ ±0.32` | `offs ≈ -0.01`, `bg ≈ +0.32` | `offs ≈ 0.00`, `bg ≈ ±0.32` |

### Why Each Discrepancy Occurs (and What Replaces the Small-$`\epsilon`$ Eikonal)

1. **Non-monotonicity ($`\mathrm{d}F_{\mathrm{post}}/\mathrm{d}F_{\mathrm{pre}} \in [-7.0, +5.9]`$)**:
   Since $`2\pi k_{\mathrm{bes}} \beta_1 \approx 2\pi(0.2307)(4.03) \approx 5.84 \gg 1`$, $`F_{\mathrm{post}}(F_{\mathrm{pre}})`$ **folds back on itself** on every cycle of $`\Theta`$. Therefore, $`F_{\mathrm{post}}`$ **cannot** be interpreted literally as $`\int c_1(t) dt`$ for any strictly positive wave speed $`c_1(t) > 0`$.
   - **Correct physical interpretation**: $`F_{\mathrm{post}}`$ is an **effective composite phase coordinate** in which the oscillating baroclinic phase shift $`\beta_1 \sin\Theta`$ has an amplitude of $`\sim 4`$ full manifold units (corresponding to strong phase modulation, $`z_k = 2\pi k \beta_1 \in [1.2, 21.4]\text{ rad}`$). In wave physics, non-monotonic phase-warping maps $`x \mapsto x + \beta_1 \sin(2\pi k_{\mathrm{bes}} x)`$ arise naturally in **finite-amplitude wave steepening / Lagrangian-to-Eulerian (Burgers/Kepler) coordinate transformations** (e.g., $`x = \xi + a \sin(k\xi)`$ near wave breaking/caustics) and in **phase-modulated oscillator frequency combs**, rather than linear small-$`\epsilon`$ WKB ray integration.
   - Note also an algebra detail in Section 3's Eq. (3)–(4): integrating $`\sin\Theta`$ with respect to $`F_{\mathrm{pre}}`$ produces $`-\cos\Theta / (2\pi k_{\mathrm{bes}})`$, and integrating $`\cos(2\Theta)`$ produces $`+\sin(2\Theta) / (4\pi k_{\mathrm{bes}})`$ — a $`90^\circ`$ phase shift relative to $`c_1(t)`$ itself, which further halves the predicted 2nd-harmonic ratio from $`\epsilon/8`$ to $`\epsilon/16`$!

2. **Four-to-fivefold larger 2nd harmonic ($`\beta_2 / \beta_1 \approx 0.17\text{–}0.20`$)**:
   Achieving $`\beta_2 / \beta_1 \approx 0.19`$ from $`\sqrt{1 + \epsilon\sin\Theta}`$ alone would require $`\epsilon > 1`$ (thermocline outcropping, where the binomial expansion diverges). Physically, a $`\sim 20\%`$ second harmonic arises naturally from **nonlinear shallow-water advection and cnoidal/solitary wave steepening** (KdV / Benjamin–Ono internal waves on a shallow pycnocline) where harmonic distortion grows with the Ursell number $`\mathrm{Ur} = (\Delta H_1 / \bar{H}_1)(L / \bar{H}_1)^2`$, NOT purely from $`\sqrt{H_1}`$.

3. **Unaligned 2nd-harmonic phase (`offs ≈ 0`, `bg ≈ ±0.32`)**:
   In `Apply_Bessel`, `offs` stays near zero (`-0.03` to `+0.02`) while `bg` locks to $`\pm 0.31\text{–}0.37`$, meaning the solver uses an almost pure $`\cos(4\pi k_{\mathrm{bes}} F_{\mathrm{pre}})`$ correction independent of $`\phi_1`$. This reflects the **code's parameterization** (`e2s = offs`, `e2c = bg`) rather than a phase-locked $`\cos(2\Theta)`$ Taylor term.

---

## A.3 Strong-Modulation Jacobi–Anger Bandwidth ($`z_k`$)

Section 3's Jacobi–Anger identity:

```math
\sin\big(\Phi_k + z_k \sin\Theta\big) = \sum_{m=-\infty}^{\infty} J_m(z_k) \sin\big(\Phi_k + m\Theta\big), \qquad z_k = 2\pi k \beta_1
```

is **mathematically exact for any real $`z_k`$**, regardless of whether $`\mathrm{d}F_{\mathrm{post}}/\mathrm{d}F_{\mathrm{pre}}`$ changes sign. Evaluating $`z_k`$ on the fitted outer wavenumbers `ltep`:

- **Atlantic (`ATL4 NAO`, `ltep` $`\in [-0.201, +0.211]`$)**: $`z_k \in [1.23, 5.26]\text{ rad}`$ $`\implies`$ Carson bandwidth $`\sim 2(z_k + 1) \approx 4\text{–}12`$ significant sidebands.
- **IndoPacific (`IP3 NINO4`, `ltep` $`\in [0.231, 0.845]`$)**: $`z_k \in [5.83, 21.39]\text{ rad}`$ $`\implies`$ Carson bandwidth up to $`\sim 45`$ sidebands!

This explains why the LTE model achieves high spectral richness (matching broad interannual ENSO/PDO/NAO spectra) with only **3–5 outer wavenumbers `ltep`**: it operates in the **wideband FM (large modulation-index) regime**, not the narrowband ($`z_k \ll 1`$) perturbative regime.
