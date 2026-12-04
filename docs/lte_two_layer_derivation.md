# The GEM-LTE formulation as two-layer basin dynamics

This note derives the forward model that `src/` currently implements (the `Dipole_Model` path in
`gem-lte-primitives-solution.adb`, with its Python mirror `experiments/Feb2026/lte_forward.py`)
from the dynamics of a two-layer fluid in a closed equatorial basin. Each step ends with the line of
code it becomes, so the physics and the implementation can be checked against each other.

The equations of motion and the modal split (sections 1–2) are standard. The step that produces the
LTE's `sin(k·F)` form (section 5) follows the closed-form solution of *Mathematical Geoenergy*
Chapter 12. It needs a gradual manifold, and the fitted arch is one. Sections 6–8 are
physical readings of terms the solver already has, not derivations of them.

Worked numbers come from the Dec2026 champion fit `experiments/Dec2026/baltic_070_poly`
(4 legs, `TIDES=POLY`, `POLY_TIER=Z52`, `NM=3`).

---

## 0. The implemented model, for reference

With $t$ in decimal years:

```math
\boxed{\;
\begin{aligned}
f(t) &= \sum_{k} a_k \cos\!\big(\Theta_k(t)+\phi_k\big) \;-\; s\sum_k a_k\nu_k \sin\!\big(\Theta_k(t)+\phi_k\big)
&&\text{tidal forcing (POLY or TABLE)}\\
x_i &= f(t_i)\,\big[\delta_A\,\mathbb 1(\text{month}_i=m_0)+\delta_B\,\mathbb 1(\text{month}_i=m_0+6)\big]
&&\text{seasonal impulse gate}\\
F_i &= x_i + (1-\epsilon)\,F_{i-1} - \mu\,\mathrm{sgn}F_{i-1}
&&\text{leaky, Coulomb-damped integrator}\\
\tilde F &= F + a\sin 2\pi\kappa F + b\cos 2\pi\kappa F + e_s a\sin 4\pi\kappa F + e_c b\cos 4\pi\kappa F
&&\text{``Bessel'' manifold correction}\\
y(t) &= \sum_{j} A_j \sin\!\big(2\pi m_j\tilde F(t)+\varphi_j\big) + k_0\tilde F + c
+ \text{seasonal} + \text{secular}
&&\text{LTE response}\\
\hat y(t) &= y(t) - r\,y(t-\tau),\qquad \tau = 12\text{ months}
&&\text{delayed reflection (IR)}
\end{aligned}\;}
```

The windings are $`m = \{m_1,\dots,m_{NM}\}\cup\{m_{NM}\,h : h\in\texttt{harm}\}`$. In the champion
fit, $m_{1..3} = (0.2114, -0.0493, -0.2009)$ and $\texttt{harm} = (2,3,4,6,10,15,8,24,20,19)$.

Code parameter names: $\delta_A,\delta_B,m_0 =$ `delA`, `asym`, `delB`; $\epsilon,\mu =$ `ma`, `mp`;
$s =$ `shfT`; $a,b,\kappa,e_s,e_c =$ `impA`, `impB`, `besk`, `offs`, `bg`; $r =$ `IR`.

$A_j,\varphi_j,k_0,c$, the seasonal terms and the secular terms are not searched. They come out of
a linear regression, run separately for each leg.

---

## 1. Two-layer shallow water on an equatorial β-plane

**Setup.** Two immiscible layers:
- an upper layer of density $\rho_1$ and rest thickness $h_1$ (the mixed layer above the thermocline);
- a lower layer of density $\rho_2>\rho_1$ and rest thickness $h_2$ (the abyss);
- total depth $H=h_1+h_2$.

**Variables.** The free-surface displacement is $\eta$ and the interface displacement is $\xi$
(positive up, so the upper-layer thickness is $h_1+\eta-\xi$). The layer velocities are
$\mathbf u_\ell=(u_\ell,v_\ell)$. The Coriolis parameter is $f_c=\beta y$. The reduced gravity is
$g' = g(\rho_2-\rho_1)/\rho_2$.

**Equations.** Linearized, hydrostatic and Boussinesq:

```math
\begin{aligned}
\partial_t\mathbf u_1 + f_c\,\hat z\times\mathbf u_1 &= -g\nabla\eta + \mathbf G(t,\mathbf x) \\
\partial_t\mathbf u_2 + f_c\,\hat z\times\mathbf u_2 &= -g\nabla\eta - g'\nabla\xi + \mathbf G(t,\mathbf x)\\
\partial_t(\eta-\xi) + h_1\nabla\!\cdot\mathbf u_1 &= 0\\
\partial_t\xi + h_2\nabla\!\cdot\mathbf u_2 &= 0
\end{aligned}
\tag{1}
```

$\mathbf G$ is the external body force per unit mass. It is the same in both layers to leading order,
and it has two parts.
- **Tidal potential gradient:** $-\nabla V_{\rm tide}$.
- **Euler force from length-of-day variations.** In a frame rotating at
  $\Omega(t)=\Omega_0+\delta\Omega(t)$, a parcel on the equator feels an extra zonal force
  $`-a\,\dot{\delta\Omega}`$, where $a$ is Earth's radius. This force is uniform along the equator.
  The zonal tides that drive $\delta\Omega$ are the long-period lunar terms Mf, Mm, Mt and their
  nodal sidebands, which are what the POLY tiers parameterize. This is why the forcing is anchored
  to measured dLOD (`Calibrate_dLOD`, and the `REFINE_LAM` prior).

## 2. Vertical modes: barotropic and baroclinic

Substitute $`\mathbf u_\ell = \mathbf U\,\psi_\ell`$ and $\eta,\xi\propto\psi$ into (1). This gives a
2×2 eigenproblem whose eigenvalues are the gravity-wave speeds $c_n^2 = g h_n$:

```math
c^4 - gH\,c^2 + g\,g'\,h_1h_2\;=\;0
\;\;\Longrightarrow\;\;
c_0^2\simeq gH,\qquad c_1^2\simeq g'\frac{h_1h_2}{H}\quad (g'\ll g).
\tag{2}
```

The two modes:
- **Barotropic** ($n=0$): $\mathbf u_1\approx\mathbf u_2$, and the surface moves.
  $c_0\approx\sqrt{9.8\times 4150}\approx 200$ m/s.
- **Baroclinic** ($n=1$): $h_1\mathbf u_1+h_2\mathbf u_2\approx 0$, and the interface moves by
  roughly $-(g/g')$ times the surface. With $g'\approx 0.025$ m/s², $h_1\approx150$ m and
  $h_2\approx 4000$ m, $c_1\approx 2$ m/s.

Each mode satisfies the single-layer Laplace tidal equations (LTE) with its own equivalent depth
$h_n = c_n^2/g$:

```math
\partial_t u_n - \beta y\, v_n = -g\,\partial_x\eta_n + G^{(n)}_x,\quad
\partial_t v_n + \beta y\, u_n = -g\,\partial_y\eta_n + G^{(n)}_y,\quad
\partial_t\eta_n + h_n\nabla\!\cdot\mathbf u_n = 0 .
\tag{3}
```

**How the forcing projects onto the modes.** With a flat bottom, a depth-uniform $\mathbf G$
projects almost entirely onto $n=0$. The baroclinic mode is therefore driven indirectly, through
barotropic-to-baroclinic conversion: barotropic flow over the basin's sloping boundaries and
ridges, plus the interface stress. The forcing term in the $n=1$ equations is then proportional to
the barotropic state:

$$
G^{(1)}(t,\mathbf x) \;\propto\; \gamma(t)\;\mathcal C[\mathbf u_0](t,\mathbf x).
\tag{4}
$$

$\mathcal C$ is a conversion operator. $\gamma(t)$ is the efficiency of the conversion, which
depends on how stratified and shallow the thermocline is at the time.

## 3. Barotropic mode: quasi-static, so it tracks the forcing

**Assumption A1 (scale separation).** The barotropic mode crosses the basin in
$`L/c_0 \sim 1.5\times10^7\,\mathrm{m}/200\,\mathrm{m\,s^{-1}} \approx 1`$ day. That is far shorter
than the periods of the zonal tides (9–27 days, and nodal terms of years). The barotropic mode is
therefore in equilibrium with the forcing: $\mathbf u_0(t)\propto f(t)$, the instantaneous zonal
tidal and Euler forcing.

Writing $f(t)$ as a sum of tidal lines gives the tidal forcing of section 0, implemented by
`Tide_Sum` / `GEM.Tidal_Poly.Forcing_Series`. Each angle $\Theta_k$ is a linear combination of the
lunar mean angles $L, M', F, D$, and $\nu_k=\dot\Theta_k/2\pi$. The `shfT` term ($s$) mixes in the
time derivative of each line, i.e. a frequency-dependent phase lead. It allows for the forcing that
reaches the ocean being part tidal stress and part its rate of change (the Euler force goes as
$\dot{\delta\Omega}$).

The barotropic mode's own contribution to the observed record is small and nearly linear in the
accumulated forcing. It appears as the $k_0\tilde F$ column (section 5).

## 4. Seasonal gating and integration: the manifold $F(t)$

**Assumption A2 (seasonal conversion window).** The conversion efficiency $\gamma(t)$ in (4) is
strongly peaked at particular phases of the annual cycle: when the equatorial thermocline is
shallowest and least stratified, and during the boreal-spring persistence barrier. In the limit,
$\gamma$ is a comb of impulses, one per year at month $m_0$ plus a secondary impulse six months
later:

```math
\gamma(t)=\sum_{n}\Big[\delta_A\,\delta(t-n-m_0/12)+\delta_B\,\delta\big(t-n-(m_0+6)/12\big)\Big].
```

This is `Impulse_Delta`. One consequence matters for everything downstream: the baroclinic mode
sees the tide only once or twice a year, so every tidal line arrives at its aliased frequency. For
example, Mf (13.66 d) is seen as 3.80 yr, Mm (27.55 d) as 3.92 yr, and Mt as about 127 yr. This is
established in `experiments/Feb2026/WINDING_HARMONICS_DERIVATION.md`, §1.

The baroclinic interface integrates what it receives. Projecting (3) onto the basin's lowest
interior structure gives a single amplitude equation for the accumulated displacement $F$. It
includes linear (Rayleigh) damping $\epsilon$ and bottom/interfacial Coulomb friction $\mu$:

```math
\dot F = f(t)\,\gamma(t) - \epsilon F - \mu\,\mathrm{sgn}F .
\tag{5}
```

Discretized at the monthly step, (5) is exactly the `IIR` integrator:
`y[i] = x[i] + (1-ma)·y[i-1] - copysign(mp, y[i-1])`. In the champion fit
$\epsilon\approx1.2\times10^{-5}$ per month. In other words, $F$ is very nearly a pure integral and
retains forcing history over the whole record. This is why the code calls it a manifold: it is the
slow coordinate along which the basin is pushed.

## 5. Basin standing modes and the $`\sin(k\,F)`$ response

This is the step that makes the model nonlinear in $F$. It follows the closed-form solution in
*Mathematical Geoenergy*, Chapter 12, Part 1 (`pukpr/gem/tex/GEM_Chap12.tex`, eqs. 12-1 to 12-14).
Here it is applied to one vertical mode $n$ of section 2, so the chapter's $gD$ becomes $c_n^2$.

### 5a. Equatorial reduction and longitudinal separation (eqs. 12-2 to 12-7)

At $\varphi\to0$ the small-angle approximation removes the Coriolis terms, $2\Omega\sin\varphi\to0$.
Take $\partial_t$ of the continuity equation and substitute both momentum equations. This turns (3)
into a forced wave equation in longitude $\lambda$ and latitude $\varphi$:

```math
a^2\,\partial_t^2\zeta_n - c_n^2\big(\partial_\lambda^2+\partial_\varphi^2\big)\zeta_n
= \tfrac{c_n^2}{g}\,\big(\partial_\lambda^2+\partial_\varphi^2\big)U .
\tag{6}
```

The basin enters through the longitude. A closed basin of angular width $\Delta\lambda$ separates
as $`\zeta_n=\sum_s X_s(\lambda)\,Z_{n,s}(\varphi,t)`$. The $X_s$ are its zonal standing waves:
$X_s''=-s^2X_s$ with $s=\pi\nu/\Delta\lambda$ for $\nu=1,2,\dots$; this is the chapter's $SW(s)$.
Each pair $(n,s)$ then has a meridional equation of Sturm–Liouville form,

```math
\partial_\varphi^2 Z + A_{n,s}\,Z = 0 .
\tag{7}
```

The separation constant $A_{n,s}$ combines the zonal wavenumber $s$ with the mode's equivalent depth.
**For a given forcing, $A$ scales as $1/c_n^2$**, because $c_n^2$ multiplies the spatial operator
in (6).

### 5b. The forcing moves the fluid's latitude: the chain rule (eqs. 12-11, 12-12)

The tidal tractive force is not added to (7) as a source. It enters as a time-varying displacement
of the equatorial fluid's latitude, $\varphi=\varphi(t)$. This is the chapter's "wiggle", the
counterpart of the meridional excursions seen in tropical instability waves. A station that stays
fixed relative to the moving fluid therefore samples $Z$ at $\varphi(t)$. Under the chain rule
$\partial_\varphi=\dot\varphi^{-1}\partial_t$, equation (7) becomes the chapter's 12-12:

```math
A\,\zeta(t)+\frac{1}{\dot\varphi}\frac{d}{dt}\!\left(\frac{\dot\zeta}{\dot\varphi}\right)=0
\quad\Longleftrightarrow\quad
\dot\varphi\,\ddot\zeta-\ddot\varphi\,\dot\zeta+A\,\dot\varphi^{3}\zeta=0 .
\tag{8}
```

The solution is

```math
\zeta(t)=\sin\!\big(\sqrt{A}\,\varphi(t)+\theta_0\big).
\tag{9}
```

Substituting (9) into the right-hand form of (8) shows that it holds **for any differentiable
$\varphi(t)$**. With $`\dot\zeta=\sqrt A\,\dot\varphi\cos`$ and
$`\ddot\zeta=\sqrt A\,\ddot\varphi\cos-A\dot\varphi^2\sin`$:
- the $\ddot\varphi$ terms cancel,
- and the $A\dot\varphi^3$ terms cancel.

The right-hand form contains no division by $\dot\varphi$. So (9) also holds through turning points
where $\dot\varphi=0$, even though the left-hand form 12-12 is singular there.

### 5c. From the chapter's φ(t) to the model's manifold

The chapter chose a zero-mean periodic wiggle, $\varphi=\sum_i k_i\sin\omega_i t$ (12-13). The
current model sets $\varphi\propto F(t)$, the gated, integrated forcing of section 4. Then (9),
summed over the separated modes and read at station $\mathbf x_0$, gives

```math
\zeta(\mathbf x_0,t)=\sum_{n,s} X_s(\lambda_0)\,\hat Z_{n,s}\,
\sin\!\big(\underbrace{\sqrt{A_{n,s}}\,\kappa_0}_{2\pi m_j}F(t)+\theta_{n,s}\big).
\tag{10}
```

$\kappa_0$ converts units of $F$ to radians of latitude. Equation (10) is the LTE response term
$\sum_j A_j\sin(2\pi m_jF+\varphi_j)$. Four properties follow.

- **A winding is a square-root eigenvalue: $m_j=\kappa_0\sqrt{A_{n,s}}/2\pi$.** The low windings
  are the lowest separated modes, the Darwin–Tahiti dipole. The high windings are the shorter-scale
  standing waves the chapter describes (its "larger $\sqrt A$"). The `harm` integers on the base
  winding are a ladder of related eigenvalues. Folding on $\theta=m_1F \bmod 1$ makes them the
  Fourier series of one curve $g(\theta)$ (`WINDING_HARMONICS_DERIVATION.md` §5–7).
- **The two-layer split falls out.** Since $\sqrt{A}\propto 1/c_n$, the same $F$ winds the
  baroclinic mode about $c_0/c_1\sim10^2$ times faster than the barotropic one. The barotropic
  family therefore has $`\sqrt{A}\,\kappa_0F\ll1`$, so $\sin\approx$ its argument, and it appears as
  the linear $k_0F$ column. The fitted sine windings are baroclinic.
- **The amplitude and phase depend on the station; the windings do not.** $A_j$ carries
  $X_s(\lambda_0)$, and the phase carries $\theta_{n,s}$ and the station's position. This is why a
  multi-leg fit can share $F$ and $m$ across records and solve for $A,\varphi$ in each leg
  separately (`LEGS`, `LEG_WINDINGS`). Darwin and Tahiti sit on opposite sides of a zonal node, so
  their phases come out about $\pi$ apart without being imposed.
- **There are two branches.** If $A<0$, the solution of (8) is $\cosh(\sqrt{|A|}\varphi+\theta_0)$
  (12-16), the positive-feedback branch. The solver keeps only the oscillatory $A>0$ branch. Taking
  ENSO as $\partial_tv$ instead of $\zeta$ (12-15) turns sin into cos, and the fitted phase
  $\varphi_j$ absorbs that.

### 5d. Why a gradual (arched) manifold

Although (9) solves (8) exactly, two steps behind (8) are approximations. Both need the manifold to
be gradual. Together they are **assumption A3**.

1. **Adiabatic slaving.** Replacing $Z(\varphi,t)$ by $Z(\varphi(t))$ assumes that the mode's
   meridional structure keeps up with its displaced latitude. In the chapter's words, it is a Berry
   phase acquired by a cyclic adiabatic process. Insert $Z(\varphi(t))$ into the $\partial_t^2$ term
   of (6): it returns $\dot\varphi^2Z''+\ddot\varphi Z'$. Compared with the spatial term
   $c_n^2Z''/a^2$, this correction is of order $(a\dot\varphi/c_n)^2$. It is negligible only when the
   fluid's forced excursion moves slowly compared with the mode's own wave speed.
2. **Small angle.** $\varphi$ itself has to stay near the equator. A secular trend in $F$ that grew
   without bound would break this. A manifold that rises and returns does not.

The fitted manifold has both properties. In the champion fit (`baltic_070_poly`, leg 1,
`lte_results.1.csv` column 4), the 10-year running mean of $F$ rises from about 2 (1880s) to a
single broad crest of 33.5 at 1956.6, then falls back to about 15 (2010s). A quadratic fits this
arch with curvature $-5.3\times10^{-3}$ per yr² and its vertex at 1960. On top of the arch, $F$
barely changes between impulse months (median $|\Delta F|\approx0.02$ per month). It advances in
the yearly comb jumps, which average 3.8 units, or about 0.8 of a base-winding zone.

The forcing therefore acts as discrete, nearly adiabatic steps riding on a slow arch. The
turning point at the crest is not a problem: (9) holds through $\dot\varphi=0$ (§5b). After the
crest, the station reads the same standing-wave pattern again in reverse along $\theta$.

That reversal gives a direct test. The pre-1957 and post-1957 parts of each record, folded on the
same $\theta=m_1F \bmod 1$, should trace the same $g(\theta)$. The arch also links the windings to
the frequencies seen in time. The instantaneous frequency of winding $j$ is $m_j\dot{\bar F}$.
On the rising limb, $\dot{\bar F}\approx0.4$ per yr, which places the base winding near 12 years
and its sixth harmonic near 2 years. Near the crest, $\dot{\bar F}\to0$, so the slow,
arch-driven part of each winding stalls there and the year-to-year steps dominate the signal.
**Two-limb test (run 2026-11-28 on the champion fit).** Method:
- Fold each leg on $\theta=|m_3|F \bmod 1$, where $m_3 = 0.2009$ carries the `harm` ladder.
- Average in 20 bins of $\theta$, separately for the rising limb (before 1956.6) and the falling
  limb (after).
- Correlate the two limb curves.
- Null: the same statistic with the $\theta$ series rotated by a random lag of at least 5 years
  (200 draws).

| Leg | Data $r$ (null $p$) | Model $r$ (null $p$) |
|---|---|---|
| 1 Baltic | 0.73 (<0.005) | 0.90 |
| 2 AMO | 0.37 (0.08) | 0.85 |
| 3 NAO | 0.62 (0.005) | 0.86 |
| 4 TNA | 0.19 (0.23) | 0.64 |

The data limbs agree significantly for Baltic and NAO, weakly for AMO, and not detectably for TNA.
The model's limbs agree for every leg. That is expected, since the model is built from the folded
curve; it is not independent evidence. The base-winding-only fold ignores the other two free
windings and the Bessel deformation, so these numbers are a lower bound on how well the limbs
retrace each other. The prediction that the slow part of each winding stalls near the crest has
not been tested.

## 6. Finite amplitude: the “Bessel” manifold correction

Section 5 takes the latitude displacement $\varphi\propto F$ to be independent of the mode's state.
At finite amplitude the conversion (4) depends on the mode's current phase: a deep thermocline at
the east boundary converts differently from a shallow one. The displacement rate therefore picks up
a periodic dependence on that phase:

```math
\dot\varphi = \kappa_0\dot F\,\big[1 + \alpha\, \Pi'(\kappa \varphi)\big]
\;\Rightarrow\;
\tilde F = F + a\sin 2\pi\kappa F + b\cos 2\pi\kappa F + (\text{2nd harmonic}) .
\tag{11}
```

(11) is `Apply_Bessel`, with $\kappa$ = `besk` ≈ 0.2006 in the champion fit, close to the base
winding $m_1=0.2114$. Substituting $\tilde F$ into (10) and expanding with Jacobi–Anger,
$\sin(\phi + z\sin\psi)=\sum_\nu J_\nu(z)\sin(\phi+\nu\psi)$, puts Bessel-weighted sidebands at
$m_j\pm\nu\kappa$ around each winding. That expansion is where the name comes from.

The champion's $|a|,|b|\sim 2$–$3$ are not small. The correction is a substantial deformation of the
manifold, not a perturbation.

## 7. The basin's western boundary: delayed reflection (IR)

The zonal standing waves $X_s$ of §5a assume ideal, instantaneous reflection at the basin walls.
In a real basin the baroclinic signal travels a circuit: Kelvin east, Rossby west. The part that
leaves as a Rossby wave comes back as a Kelvin wave after a transit delay
$\tau\approx L/c_1 + (2\ell+1)L/c_1$, and only a fraction $r$ of it returns. With
$L\approx1.5\times10^7$ m and $c_1\approx2.5$ m/s, the Kelvin leg takes about 2 months and the
$\ell=1$ Rossby leg about 7. The total is 9–12 months, which the code sets to one year (`IR_LAG`,
default 12). This is the delayed-oscillator term:

```math
\hat y(t)=y(t)-r\,y(t-\tau).
\tag{12}
```

The code can fit (12) in two ways.
- **Compensated (default).** The data are pre-whitened as $D + rD(t-\tau)$, an approximation to
  $(1-rL^\tau)^{-1}$, and the model is fitted to that.
- **`UNCOMPENSATED=TRUE`.** $(1-rL^\tau)$ is applied to every basis column. This gives an exact GLS
  fit of (12).

`IR_SIDE=±1` makes the reflection apply on one side only: $r$ is applied only where the value a year
earlier was warm (or cold) relative to its 121-month running mean. That models a reflection
coefficient that depends on thermocline depth. This is the standard El Niño/La Niña asymmetry of
the delayed oscillator. `ALPHA` is the matching asymmetric gain on the positive side of the winding
sum.

## 8. What remains in the regression

The response at a station is (10), with (11) and (12) applied, plus three terms that come directly
from the barotropic mode and the boundary conditions:
- $c + k_0\tilde F$: the barotropic, small-winding limit (section 5);
- annual and semiannual harmonics in $t$: direct seasonal forcing of the upper layer, not routed
  through the standing waves;
- $\text{trend}\cdot t + \text{accel}\cdot (t-t_0)^2$: secular drift of the stratification.

All of these, together with $A_j$ and $\varphi_j$ (each sine/cosine pair), are linear in the
regression columns. `Regression_Factors` solves for them by least squares, with the optional
`WRIDGE` penalty on high windings $\propto |m_j|^p$. That penalty is a prior that the larger-$\sqrt A$
(shorter-scale) standing waves carry less energy.

---

## Summary: physics to code

| Physical element | Assumption | Model term | Code |
|---|---|---|---|
| Zonal tides and LOD Euler force on the barotropic mode | A1: barotropic is quasi-static | $f(t)=\sum a_k\cos(\Theta_k+\phi_k)$ | `Tidal_Poly.Forcing_Series`, `Tide_Sum`; dLOD prior `REFINE_LAM` |
| Barotropic-to-baroclinic conversion that works only in a seasonal window | A2: conversion is a seasonal comb | annual impulse comb, which aliases the tides | `Impulse_Delta` (`delA`, `asym`, `delB`) |
| Interface integrating the converted forcing, with friction | linear projection | $F$, eq. (5) | `IIR` (`ma`, `mp`, `init`) |
| Equatorial LTE separated into zonal basin standing waves; tractive forcing moves the fluid's latitude, $\varphi\propto F$ (Chap. 12, 12-11 to 12-14) | A3: gradual manifold (adiabatic, small angle) | $\sum A_j\sin(2\pi m_jF+\varphi_j)$, $m_j\propto\sqrt{A_{n,s}}$ | windings `ltep`, `harm`; LTE |
| Separated eigenvalues $(n,s)$; $\sqrt A\propto1/c_n$ | — | `NM` free windings plus harmonics; $k_0F$ as the $m\to0$ limit | `NM`, `harm`, column 2 |
| Station position in the basin | — | per-leg $A_j,\varphi_j$ | `LEGS`, `LEG_WINDINGS` |
| Conversion depending on the pattern's phase | finite amplitude | $\tilde F$, eq. (11) | `Apply_Bessel` (`impA`, `impB`, `besk`, `offs`, `bg`) |
| Western-boundary reflection with delay | delayed oscillator | $`y - r\,y(t-\tau)`$ | `IR`, `IR_LAG`, `IR_SIDE`, `UNCOMPENSATED` |
| Direct seasonal forcing and secular drift | — | annual, semiannual, trend, accel | regression columns |

A1 and A2 are scale and seasonality assumptions that can be checked against ocean data; for
example, the ORAS5 20 °C isotherm depth tests in `docs/enso_subsurface_d20.py`.

The $`\sin(\sqrt A\,F)`$ form is derived (Chapter 12), and it solves (8) exactly for any
differentiable $F$. The approximation is A3: the adiabatic, small-angle reduction that leads to (8).
A3 holds when $F$ is gradual, which the fitted arch is. It predicts that the two limbs of the arch,
folded on the same $\theta$, give the same $g(\theta)$ (§5d).
