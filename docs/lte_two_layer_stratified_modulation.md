# Two-Layer Stratified Fluid Augmentation of Laplace's Tidal Equations (`GEM_Chap12.tex`)

> **GitHub Math Formatting Note**: This document follows GitHub Flavored Markdown (MathJax) conventions:
> - Inline math uses `$...$` with **no whitespace** immediately inside the `$` delimiters (e.g., `$c_1(t)$`).
> - Display equations use `$$` on **standalone lines** surrounded by blank lines.
> - Punctuation-escaped spacing macros (`\,`, `\!`, `\;`) are omitted in Markdown math blocks because GitHub's Markdown parser unescapes them before MathJax; standard spaces or `\quad` are used instead.
> - A copy-pasteable `GEM_Chap12.tex` LaTeX fragment using `\begin{equation}` environments is included in Section 5.

---

## 1. Baseline 1-Layer LTE on a Gradual Manifold

In the single-layer equatorial $\beta$-plane formulation of Laplace's Tidal Equations (cf. `GEM_Chap12.tex`), separating the meridional Hermite–Gaussian waveguide mode $\psi_n(y)$ reduces the zonal dynamics to a 1D wave equation with slowly varying effective propagation speed $c(t)$:

$$
\frac{\partial^2 \eta}{\partial t^2} - c(t)^2 \frac{\partial^2 \eta}{\partial x^2} = 0
$$

For a **gradual (adiabatic / WKB) manifold**—such as the ~140-year arched pre-Bessel manifold $F_{\mathrm{pre}}(t)$ produced by integrating the lunisolar tidal forcing—introducing the accumulated phase coordinate

$$
F_{\mathrm{pre}}(t) = \int^{t} c_{\mathrm{eff}}(t') dt'
$$

transforms the non-autonomous waveguide into constant-coefficient standing-wave eigenmodes on a bounded basin $x \in [0, L]$:

$$
\eta(x, t) = \sum_{k} A_k \sin(k_x x) \sin\big(2\pi k F_{\mathrm{pre}}(t) + \psi_k\big)
$$

This accounts for the outer sinusoidal windings $\sin(2\pi k F)$ on a gradual arched manifold, but a strictly linear 1-layer fluid does not by itself generate a *nested* $\sin(\sin(\cdot))$ phase modulation.

---

## 2. Two-Layer Stratified Ocean Equations

Augment the 1-layer shallow-water system with a **2-layer stratified fluid**:

- **Upper mixed layer**: density $\rho_1$, thickness $H_1(x, t) = \bar{H}_1 + h_1(x, t)$, horizontal velocity $\mathbf{u}_1$.
- **Deep abyssal layer**: density $\rho_2 = \rho_1 + \Delta\rho$, thickness $H_2(x, t) = \bar{H}_2 + h_2(x, t)$ with $\bar{H}_1 \ll \bar{H}_2$, horizontal velocity $\mathbf{u}_2$.
- **Reduced gravity**: $g' = g \Delta\rho / \rho_2$.

The coupled momentum and continuity equations on the equatorial $\beta$-plane ($f = \beta y$) are:

$$
\frac{\partial \mathbf{u}_1}{\partial t} + (\mathbf{u}_1 \cdot \nabla)\mathbf{u}_1 + f \hat{\mathbf{k}} \times \mathbf{u}_1 = -g \nabla \eta_1 + \frac{\boldsymbol{\tau}_{\mathrm{wind}}}{\rho_1 H_1} - \nu_1 \mathbf{u}_1
$$

$$
\frac{\partial \mathbf{u}_2}{\partial t} + (\mathbf{u}_2 \cdot \nabla)\mathbf{u}_2 + f \hat{\mathbf{k}} \times \mathbf{u}_2 = -g \nabla \eta_1 - g' \nabla \eta_2 - \nu_2 \mathbf{u}_2
$$

$$
\frac{\partial H_j}{\partial t} + \nabla \cdot (H_j \mathbf{u}_j) = 0, \qquad j \in \{1, 2\}
$$

where $\eta_1 = H_1 + H_2 - (\bar{H}_1 + \bar{H}_2)$ is the free-surface elevation and $\eta_2 = H_2 - \bar{H}_2$ is the pycnocline (thermocline) interface displacement.

Linearizing about the resting state separates the system into two normal modes with widely separated phase speeds:

$$
c_0 = \sqrt{g(\bar{H}_1 + \bar{H}_2)} \approx 200\text{ m s}^{-1} \quad \text{(barotropic / external)}
$$

$$
\bar{c}_1 = \sqrt{g' H_{\mathrm{eq}}} \approx 2\text{–}3\text{ m s}^{-1}, \qquad H_{\mathrm{eq}} = \frac{\bar{H}_1 \bar{H}_2}{\bar{H}_1 + \bar{H}_2} \approx \bar{H}_1 \quad \text{(1st baroclinic / thermocline)}
$$

---

## 3. Thermocline Self-Modulation and the Emergence of $\sin(\sin(\cdot))$

The ~100$\times$ speed separation between $c_0$ and $\bar{c}_1$ creates a natural two-stage modulation:

1. **Barotropic forcing drives the gradual manifold $F_{\mathrm{pre}}(t)$**:
   The fast barotropic mode responds directly to lunisolar tidal/LOD torque and integrates slowly into the gradual arched manifold $F_{\mathrm{pre}}(t)$.

2. **Primary baroclinic (thermocline) standing wave**:
   Coupling between the barotropic forcing and the thermocline (via bathymetric scattering and boundary reflection) excites a fundamental pycnocline oscillation of relative amplitude $\epsilon = \Delta H_1 / \bar{H}_1$:

$$
H_1(t) = \bar{H}_1 \Big[1 + \epsilon \sin\big(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0\big)\Big]
$$

3. **Finite-amplitude modulation of the internal wave speed $c_1(t)$**:
   Because the baroclinic gravity-wave speed depends directly on the instantaneous upper-layer thickness $H_1(t)$, every higher baroclinic eigenmode propagating along the waveguide experiences a modulated phase speed:

$$
c_1(t) = \bar{c}_1 \sqrt{1 + \epsilon \sin\Theta} = \bar{c}_1 \left[\left(1 - \frac{\epsilon^2}{16}\right) + \frac{\epsilon}{2}\sin\Theta + \frac{\epsilon^2}{16}\cos(2\Theta) + \mathcal{O}(\epsilon^3)\right]
$$

where $\Theta(t) \equiv 2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0$.

4. **Post-Bessel self-modulated manifold $F_{\mathrm{post}}(t)$**:
   Evaluating the WKB phase integral (eikonal) along the modulated thermocline yields:

$$
F_{\mathrm{post}}(t) = F_{\mathrm{pre}}(t) + \beta_1 \sin\big(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0\big) + \beta_2 \cos\big(4\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + 2\phi_0\big)
$$

This maps directly onto `Apply_Bessel` in `src/gem-lte-primitives.adb`:
- $\beta_1 \sin\Theta \longleftrightarrow \mathrm{impA}\sin(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}) + \mathrm{impB}\cos(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}})$,
- $\beta_2 \cos(2\Theta) \longleftrightarrow$ the second-harmonic cosine term (`bg2`), emerging automatically at $\mathcal{O}(\epsilon^2)$ with $|\beta_2 / \beta_1| \approx \epsilon / 8$.

5. **Nested $\sin(\sin(\cdot))$ standing waves and Jacobi–Anger sidebands**:
   Substituting $F_{\mathrm{post}}(t)$ into the $k$-th basin standing-wave eigenmode produces the nested modulation:

$$
\eta_k(x, t) = A_k \sin(k_x x) \sin\Big(2\pi k F_{\mathrm{pre}}(t) + z_k \sin\big(2\pi k_{\mathrm{bes}} F_{\mathrm{pre}}(t) + \phi_0\big) + \psi_k\Big)
$$

with wavenumber-proportional modulation index $z_k = 2\pi k \beta_1$. Expanding via the **Jacobi–Anger identity**:

$$
\sin\big(\Phi_k + z_k \sin\Theta\big) = \sum_{m=-\infty}^{\infty} J_m(z_k) \sin\big(\Phi_k + m\Theta\big), \qquad \Phi_k(t) = 2\pi k F_{\mathrm{pre}}(t) + \psi_k
$$

yields the characteristic Bessel-weighted comb of sidebands observed in ENSO, PDO, NAO, and Baltic sea-ice/SST spectra.

---

## 4. Physical Correspondence with Fitted `POLY Z52` Parameters

| 2-Layer Physical Quantity | Code Parameter | Atlantic (`Dec2026/baltic_070_poly`) | IndoPacific (`Dec2026/ip3_z52_poly`) | Physical Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| Baroclinic basin wavenumber $k_{\mathrm{bes}} \propto L / \bar{c}_1$ | `besk` | `0.1997 – 0.2012` | `0.2307` | Basin-width to internal-wave-speed ratio |
| 1st-order thermocline phase amplitude $\beta_1$ | $\sqrt{\mathrm{impA}^2 + \mathrm{impB}^2}$ | `3.56 – 3.91` | `4.03 – 4.04` | Primary pycnocline modulation depth |
| 2nd-order $\mathcal{O}(\epsilon^2)$ correction $\beta_2$ | `bg`, `bg2` | `|bg| ≈ 0.31 – 0.33` | `|bg| ≈ 0.32 – 0.33` | Small perturbative $\cos(2\Theta)$ shift |
| Shallow-layer drag asymmetry $\propto 1/H_1$ | `IR_SIDE = -1` | Helpful on Baltic/AMO; neutral on TNA | **Strong OOS gain** (`+0.248` Mean HO) | Shoaled (cold/La Niña) thermocline increases surface drag & entrainment |

In particular, the surface wind-stress and entrainment term $\boldsymbol{\tau}_{\mathrm{wind}} / (\rho_1 H_1)$ in the upper-layer momentum equation scales inversely with layer thickness $H_1$:

$$
\gamma_{\mathrm{eff}}(t) \propto \frac{1}{H_1(t)} = \frac{1}{\bar{H}_1 (1 + \epsilon \sin\Theta)} \approx \frac{1}{\bar{H}_1}\big(1 - \epsilon \sin\Theta + \dots\big)
$$

When the thermocline **shoals** ($\epsilon\sin\Theta < 0$, cold/La Niña phase), effective damping is enhanced relative to the deepened warm phase—directly explaining why cold-side impulse-response damping (`IR_SIDE = -1`) consistently improves IndoPacific out-of-sample skill.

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
with modulation index $z_k = 2\pi k \beta_1$. Furthermore, because upper-layer wind-stress and
entrainment dissipation scales as $1/H_1(t) \approx \bar{H}_1^{-1}(1 - \epsilon\sin\Theta)$,
thermocline shoaling (cold/La Ni\~na phase) enhances damping relative to thermocline deepening,
providing a physical basis for asymmetric cold-side damping (\texttt{IR\_SIDE=-1}).
```
