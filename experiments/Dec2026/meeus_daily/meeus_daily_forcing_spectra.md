# Daily Tidal Forcing Before the Annual Impulse: MEEUS_MAIN / MEEUS_R3 vs. the dLOD-Calibrated Tidal Sum, with Power Spectra

*Companion to [4-Leg NINOx Comprehensive Validation: TIDES=MEEUS_MAIN vs TIDES=MEEUS_R3](https://gist.github.com/pukpr/10b068aeb3f19fdbd0ae7a022203140e). The figures here show the lunar forcing of the NINO3.4 MEEUS fits (`enso_meeus_r3/BM_N34_MEEUS_*`) at daily resolution, **before** the annual impulse samples it and before any LTE step. They compare it with the dLOD-calibrated `TIDES POLY` sum of the `nino34` model.*

## Summary

1. **Daily view.** The analytic Meeus ephemeris (ch. 47) is evaluated every day from 1880 to 2026. It goes through the same `GEM.Zonal.Meeus_Main_Series` / `Meeus_R3_Series` routines the fits use, with default constants.
2. **A smaller time step alone changes the forcing.** Each MEEUS series combines lunar distance and declination at three points, with large opposite weights (MAIN: +187 / −276 / +158 on distance). Those weights were fitted with the three points one **month** apart. With the points one day apart, the same formula becomes a different filter: r = −0.07 with daily dLOD instead of +0.69. The daily series below therefore keep the points a month apart. Each day is evaluated on its own, at its own time, with the two other points exactly 1/12 yr (30.44 d) before and after.
3. **Correlation with observed daily dLOD (1962–2019).**
   - POLY tidal sum: **0.99**
   - MEEUS_MAIN: **0.69**
   - MEEUS_R3: **0.55**
   - Pure zonal gravity (a/r)³(3 sin²δ − 1): −0.33
4. **The POLY sum is the ordered beat; MEEUS is not.**
   - POLY is a pure set of equilibrium zonal lines. Mf has a single nodal sideband, Mf+N, at 0.41 of Mf, which is the equilibrium ratio, and there is no 18.6-yr power in the signal itself.
   - MEEUS_MAIN and R3 add **symmetric Mm ± N sidebands** (≈ 0.4 each), strong evection (MSm) and Msf, and in R3 the tropical and draconic months.
   - MEEUS also carries real **low-frequency power at 18.6, 9.3, 8.85, 6.0 and 4.4 yr**, before any impulse.
5. **The annual line is nearly absent from the MEEUS forcing** (≤ 0.035 of the largest low-frequency peak). The annual structure in the fit comes from the impulse, which samples the forcing in a window about 16 days wide (FWHM) near day 135.
6. **Line widths are the same in every series** (Section 5). All spectra use the same 1962–2019 window, and every line sits at the window limit 2/T. The MEEUS lines only look wider because 27–39 separate lines are packed around each tidal line, against 5–9 for POLY and dLOD.
7. **The dense line clusters in the MEEUS spectra come from the formula's polynomial, not from the Moon** (Section 4). The linear distance/declination stencil gives a clean set of lunar lines. The M²…M⁴ and M·N products, with the long-period cosines inside them, generate the clusters. An earlier version of this gist also had a floor of 1-cpy sidebands from how the daily series was built; that is now fixed.
8. **The extra lines have the structure of phase modulation and of shallow-water compound tides** (Section 6).
   - Around Mf, the lines MEEUS_MAIN adds at ±n × 18.6 yr follow one Bessel pattern J_n(β) with β = 0.87 (R² = 0.997), equal on both sides. The physical tide's nodal satellites are one-sided.
   - A 10-parameter phase-modulated forcing reproduces the 39-parameter formula at r = 0.965.
   - Of the 109 added lines, 79 % are nodal/apsidal modulations, compound tides (f_i ± f_j), overtides (2f_i) or nodally modulated compound tides of the 11 primary lines. The chance rate is 1.6 %.
   - Annual and semiannual lines placed inside the argument add nothing: the solar terms are already in the lunar input, as the variation (Msf) and the evection (MSm).
9. **A pure one-month delta impulse is not compatible with these fits** (Section 7). The benchmark impulse is already strictly annual: it touches May and June. Forcing it onto May alone drops training r from 0.71 to 0.23–0.36 and the holdout to ≈ 0, and neither refits nor a global search recover it.

## 1. Daily series

![Daily forcing 1962–2019, stacked, with a 2006–2008 zoom](https://raw.githubusercontent.com/pukpr/gem-lte-core/9cf5f92/experiments/Dec2026/meeus_daily/meeus_daily_series.png)

The POLY sum is a clean fortnightly carrier under a symmetric 18.6-yr envelope. The envelope is largest near the major lunar standstills (about 1969, 1987 and 2006) and smallest near the minor ones (about 1978, 1997 and 2015).

The two MEEUS series follow the same envelope, but lopsidedly:
- **R3** swings large and positive near the major standstills, with sharp negative spikes clustered near the minor ones.
- **MAIN** is the most dLOD-like of the two, but its nonlinear distance terms add bursts near the minor standstills.

The pure gravity term carries the nodal cycle as a slow shift of its mean rather than of its amplitude.

![Raster: one row per year, day of year across](https://raw.githubusercontent.com/pukpr/gem-lte-core/9cf5f92/experiments/Dec2026/meeus_daily/meeus_daily_raster.png)

In the raster each row is one year and each column one day of the year. The dashed line is the MEEUS impulse peak, the only part of each year the fit sees.
- Along that column, both MEEUS series show bands that repeat about every 18.6 yr.
- The POLY fortnightly pattern stays nearly fixed from year to year. Its 18.6-yr modulation appears as the slow strengthening and fading of its stripes.

## 2. Power spectra: tidal band

![Amplitude spectra, tidal band and the monthly/fortnightly clusters](https://raw.githubusercontent.com/pukpr/gem-lte-core/9cf5f92/experiments/Dec2026/meeus_daily/meeus_daily_spectra.png)

**How the spectra were computed.**
- Common daily span 1962–2019, Hann window, 8× zero-padded FFT.
- Each spectrum is scaled to its own largest peak in 0.025–0.16 cpd, which is Mf in every case.
- Observed dLOD is drawn in grey behind the POLY spectrum.

**How the line frequencies are defined.** They come from the Doodson arguments, with:
- s = 1/27.3216 d (tropical month)
- h = 1/365.2422 d
- p = 1/8.847 yr (perigee)
- N = 1/18.613 yr (node)

In the table, Mm = s − p, Mf = 2s, Msf = 2s − 2h, MSm = s − 2h + p, Mstm = 3s − 2h + p, Mtm = 3s − p and Mqm = 4s − 2p.

**Relative amplitude at the labelled lines** (from `meeus_daily_spectra.json`; Mf = 1 in every column):

| line | period (d) | observed dLOD | POLY sum | MEEUS_MAIN | MEEUS_R3 | gravity |
|---|--:|--:|--:|--:|--:|--:|
| MSm (evection) | 31.81 | 0.05 | 0.05 | **0.56** | 0.28 | 0.10 |
| Mm − N | 27.67 | 0.05 | 0.02 | **0.39** | **0.39** | 0.04 |
| Mm | 27.55 | 0.24 | 0.27 | **0.98** | 0.31 | 0.54 |
| Mm + N | 27.44 | 0.01 | 0.01 | **0.40** | **0.41** | 0.04 |
| tropical month | 27.32 | 0.01 | 0.00 | 0.26 | **0.49** | 0.00 |
| draconic month | 27.21 | 0.04 | 0.00 | 0.04 | **0.61** | 0.00 |
| Msf | 14.77 | 0.10 | 0.08 | **0.35** | 0.17 | 0.09 |
| 2Mm | 13.78 | 0.07 | 0.04 | 0.27 | 0.32 | 0.04 |
| Mf − N | 13.69 | 0.01 | 0.01 | 0.08 | **0.28** | 0.01 |
| **Mf** | 13.66 | 1 | 1 | 1 | 1 | 1 |
| Mf + N | 13.63 | 0.41 | 0.41 | 0.49 | **0.87** | 0.42 |
| Mf + 2N (draconic fortnight) | 13.61 | 0.02 | 0.03 | 0.08 | 0.21 | 0.04 |
| Mstm | 9.56 | 0.04 | 0.05 | 0.04 | 0.10 | 0.04 |
| Mtm | 9.13 | 0.27 | 0.27 | 0.09 | 0.23 | 0.19 |
| Mqm | 6.86 | 0.05 | 0.05 | 0.04 | 0.15 | 0.02 |

**Reading the table.**
- **POLY reproduces the dLOD line set almost exactly.** Every line agrees within about 0.02, including the one-sided Mf+N sideband at the equilibrium ratio 0.41. Pure gravity has the same structure. This is the ordered beat: one carrier, one phase-locked nodal sideband.
- **MEEUS_MAIN keeps the Mf/Mf+N pair, about 0.49 against dLOD's 0.41**, and that pair is where its 0.69 correlation comes from. Its distance-weighted stencil adds a monthly group that dLOD does not have:
  - Mm at nearly Mf strength
  - evection (MSm, 0.56)
  - Msf (0.34)
  - **symmetric Mm ± N lines.** These are not ephemeris sidebands: the formula contains explicit cosines at 13.2018 and 13.3093 cpy, which are 27.67 d and 27.44 d (Section 4).
- **MEEUS_R3 carries the draconic and tropical months directly** (0.61 and 0.49). These are declination-odd terms with no zonal-tide counterpart. Its fortnightly cluster is nearly symmetric (Mf−N 0.28, Mf+N 0.87), again amplitude modulation rather than the one-sided equilibrium pattern. This is why R3 tracks the 18.6-yr envelope most visibly, and also why it correlates less well with dLOD.

## 3. Power spectra: low frequency (the daily forcing itself)

![Low-frequency amplitude spectra, cycles per year](https://raw.githubusercontent.com/pukpr/gem-lte-core/d4d3688/experiments/Dec2026/meeus_daily/meeus_daily_spectra_lowfreq.png)

Every series uses the same 1962–2019 window (T = 57 yr), the window POLY is limited to. An earlier version used 1880–2026 for the MEEUS and gravity series, which made their lines narrower than POLY's. Each spectrum is scaled to its largest peak below 2.2 cpy.

At T = 57 yr the half-maximum line width is 2/T = 0.035 cpy, so two pairs cannot be separated:
- 18.6 yr and 16.9 yr (0.0538 vs 0.0592 cpy)
- 9.3 yr and 8.85 yr (0.1075 vs 0.1130 cpy)

Each pair is one peak, and the table reports one value per pair.

| line | POLY sum | MEEUS_MAIN | MEEUS_R3 | gravity |
|---|--:|--:|--:|--:|
| 18.6 / 16.9 yr (unresolved) | 0.000 | **1.00** | 0.69 | **1.00** |
| 9.3 / 8.85 yr (unresolved) | 0.000 | 0.24 | **1.00** | 0.01 |
| 6.0 yr | 0.000 | 0.09 | 0.45 | 0.00 |
| 4.4 yr | 0.000 | 0.19 | 0.23 | 0.00 |
| annual | 0.55 | 0.015 | 0.019 | 0.002 |
| semiannual | 1.00 | 0.28 | 0.18 | 0.002 |

- **POLY has no low-frequency lunar content.** The 18.6-yr cycle lives only in the beat of its Mf/Mf+N pair. Its annual and semiannual lines are the Sa/Ssa terms of the fitted sum.
- **The MEEUS series contain the nodal and apsidal cycles and their combinations before any impulse** (18.6, 9.3, 8.85, 6.0 and 4.4 yr). Most of this is put in directly: the formula has explicit cosines at 18.6, 9.3, 8.85, 6.0 and 16.9 yr, and its polynomial mixes them. MEEUS_MAIN is dominated by the 18.6/16.9-yr peak; R3 by the 9.3/8.85-yr peak, with 18.6 and 6.0 yr next.
- **Pure gravity's low-frequency content is the 18.6-yr shift in its mean only**, about 100× above anything else below 0.5 cpy.
- **The annual line is essentially absent from all three lunar series.** The MEEUS series show a comb of lines between 1.7 and 2.2 cpy, sidebands of the 2h (Mf − Msf) beat. The fit's annual timing therefore comes from the impulse, not from the forcing.

## 4. Where the line clusters in the MEEUS spectra come from

![MEEUS_MAIN taken apart: linear stencil, + cosines, polynomial, full](https://raw.githubusercontent.com/pukpr/gem-lte-core/9cf5f92/experiments/Dec2026/meeus_daily/meeus_main_decomposition.png)

*Correction.* The first version of this gist built the daily MEEUS series by interleaving 31 monthly grids offset by whole days. A model month is 30.4375 d, so each day's value was computed up to ±0.5 d from its own time. The error repeated every year, and 702 days left unfilled were linearly interpolated. Together these put a floor of spurious sidebands, spaced 1 cpy, around every line. Every day is now evaluated exactly, and all figures and tables above are from the exact series. The correlations moved by at most 0.005.

After the fix, the MEEUS spectra still show dense clusters of lines around each tidal line, which POLY, gravity and dLOD do not have. To find their source, MEEUS_MAIN was rebuilt in Python from the raw ephemeris at t and t ± 1/12 yr. The rebuild matches the Ada series to 5e-10. Its parts were then switched on one at a time. The count is the number of spectral bins in 0.025–0.16 cpd above 1 % of Mf:

| variant | bins > 1 % of Mf |
|---|--:|
| A. linear distance/declination stencil only (E6·M + E7·N) | 912 |
| B. A + the formula's explicit cosine terms | 946 |
| C. full polynomial (M²…M⁴, M·N, N²), no cosines | 2098 |
| D. full MEEUS_MAIN | 3303 |

- **The linear stencil (A) is a clean set of lunar lines:** Mm, MSm, Mf, Msf, Mtm, Mstm and their real neighbours. The explicit cosines (B) add only their own lines, including the Mm ± N pair.
- **The clusters are intermodulation from the polynomial.** MEEUS_MAIN raises its distance-stencil value M to the 2nd, 3rd and 4th powers and multiplies it by N. Every pair of lunar lines then produces sum and difference lines (C).
- **The cosines widen the clusters further (D),** because they sit inside M and N before the powers are taken. Every 18.6, 8.85, 6.0 and 16.9-yr term and the 13.2/13.3-cpy pair is mixed into every lunar line.
- **These lines are part of the MEEUS_MAIN formula, not a property of the Moon.** At monthly sampling, which is what the fit was tuned on, they fold onto a small set of aliased frequencies. MEEUS_R3 uses power-law terms (Base^AG) that would act the same way; it was not taken apart here.

## 5. Line widths: every spectrum uses the same window

Line width set by the window depends only on the window length, so every spectrum here uses the same 1962–2019 daily window (20,829 samples). `spectra_meeus_daily.py` now refuses any other window. The width of each line was measured as the full width at half maximum of the amplitude, Hann window, 64× zero padding, in units of 1/T. A single steady line under a Hann window is 2.00/T wide.

| series | Mf width | Mm width | separate lines > 1 % of Mf within ±2.2 cpy of Mf | same, of Mm |
|---|--:|--:|--:|--:|
| observed dLOD | 2.01/T | 2.02/T | 8 | 9 |
| POLY tidal sum | 2.01/T | 2.02/T | 6 | 5 |
| pure gravity | 2.01/T | 2.02/T | 6 | 6 |
| MEEUS_MAIN, linear stencil only (A) | 2.01/T | 2.02/T | 7 | 12 |
| MEEUS_MAIN, polynomial without cosines (C) | 2.01/T | 2.02/T | 16 | 29 |
| **MEEUS_MAIN** | 2.01/T | 2.02/T | **27** | **35** |
| **MEEUS_R3** | 2.00/T | 2.00/T | **28** | **39** |

![Around Mf on a linear scale: same line width, more lines](https://raw.githubusercontent.com/pukpr/gem-lte-core/d4d3688/experiments/Dec2026/meeus_daily/meeus_linewidth.png)

**No MEEUS line is wider than its POLY or dLOD counterpart.** All are at the window limit of 2/T. What looks like a wide MEEUS line on the overview's log scale is a cluster of separate lines, each 2/T wide, packed within about ±2 cpy of the carrier:
- 27–39 lines in MEEUS, against 5–9 in POLY, gravity and dLOD.
- On a log scale, their overlapping side lobes fill in the gaps and read as one broad peak.
- The extra lines come from the polynomial products of Section 4. The products mix in the long-period terms, giving offsets of ±0.054, ±0.059, ±0.113 and ±0.167 cpy, and the solar terms (Mf − Msf and Mm − MSm), giving offsets of about ±2 cpy.

## 6. Phase modulation and compound tides: nonlinear mixing before the manifold

The LTE manifold and its windings distort the spectrum strongly downstream. This section asks whether a related nonlinear mechanism already acts in the forcing, before the impulse and the manifold. If it does, it can be modelled physically.

**Mechanism.** A carrier whose phase is modulated by a slow cycle W expands by the Jacobi–Anger (Bessel) identity:

  sin(ω t + β sin W t) = Σₙ Jₙ(β) sin((ω + n W) t)

The result is a line at every ω + n W, with amplitude |Jₙ(β)|, the same for +n and −n. Amplitude modulation, by contrast, gives n = ±1 only. A linear equilibrium tide has neither: it carries only its own physical lines.

**Test.** MEEUS_MAIN was computed daily over 1700–2300, where every line at carrier + n·N + j·P is resolved (N the 18.6-yr node, P the 8.85-yr perigee, n, j = −3…3). The closest pair, 2N and P, is 0.0055 cpy apart, against a resolution of 0.0033 cpy. An exact sinusoid was fitted at each grid frequency.

![Lines at carrier + nN + jP, 1700–2300](https://raw.githubusercontent.com/pukpr/gem-lte-core/51b8556/experiments/Dec2026/meeus_daily/phase_mod_lines.png)

**Around Mf, along the node axis** (amplitude relative to Mf, n = −3 … +3):

| series | −3 | −2 | −1 | 0 | +1 | +2 | +3 |
|---|--:|--:|--:|--:|--:|--:|--:|
| pure gravity (physical tide) | 0 | 0 | 0 | 1 | 0.41 | 0.04 | 0.001 |
| MEEUS_MAIN, linear stencil only | 0.001 | 0.004 | 0.04 | 1 | 0.45 | 0.06 | 0.002 |
| MEEUS_MAIN, + polynomial, no cosines | 0.001 | 0.004 | 0.04 | 1 | 0.45 | 0.06 | 0.002 |
| full MEEUS_MAIN | 0.000 | 0.006 | 0.09 | 1 | 0.49 | 0.07 | 0.002 |
| **added by the nonlinear terms** | 0.001 | 0.010 | 0.050 | — | 0.048 | 0.012 | 0.002 |
| Bessel J_n(β), β = 0.87 | 0.002 | 0.011 | 0.049 | — | 0.049 | 0.011 | 0.002 |

- **The physical tide is one-sided,** exactly as tidal harmonic analysis describes it. The Mf nodal factors are f = 1.043 + 0.414 cos N (amplitude) and u = −23.7° sin N + 2.7° sin 2N (phase). Amplitude and phase modulation of matching size add coherently on one side and cancel on the other, leaving Mf+N at 0.41 and Mf+2N at 0.04, as measured here for gravity.
- **The lines MEEUS adds are two-sided and Bessel-shaped.** One index β = 0.87 rad fits them (R² = 0.997), with ±1 and ±2 equal to within 5 % and 23 %. This is phase modulation without matching amplitude modulation, which an equilibrium tide does not produce.
- **They arise because the slow line enters before the nonlinear step.** The polynomial alone adds nothing along this axis (rows 2 and 3 match). The lines appear only because the formula puts its 18.6-yr cosine inside the declination term N and then multiplies N by powers of M. That is the construction proposed here: put the slow line into the argument first, then let the expansion generate the sidebands.
- **Around Mm, the strong ±N pair is not generated.** It comes from the formula's explicit 13.20 and 13.31 cpy cosines, which are Mm ∓ N themselves.
- **The perigee axis shows harmonics, not modulation.** The main extra line, Mf − 2P, is 2Mm, the square of Mm; the Bessel fits fail (R² 0.13, 0.44).

**A phase-modulated forcing with fewer parameters** (`jacobi_anger_test.py`, daily, 1962–2019):

| model (all with the pure annual harmonics regressed out) | physics DOF | r with full MEEUS_MAIN |
|---|--:|--:|
| linear distance/declination stencil | 2 | 0.929 |
| the formula's 10 polynomial terms, refit | 10 | 0.936 |
| sin(k·u), annual + semiannual lines inside u | 10 | 0.939 |
| **sin(k·u), 18.6-yr + 8.85-yr cycles inside u** | **10** | **0.965** |
| (MEEUS_MAIN itself) | 39 | 1 |

![Phase-modulated forcing vs refit polynomial around Mf and the tropical month](https://raw.githubusercontent.com/pukpr/gem-lte-core/51b8556/experiments/Dec2026/meeus_daily/jacobi_anger_spectra.png)

- **Putting the annual and semiannual lines into the argument and then filtering the annual harmonics out gains nothing.** The fit drives their amplitudes to about 0.02.
- **The solar mixing is already in the lunar input.** The variation, Msf at 14.77 d, sits exactly 2 cpy below Mf. The evection, MSm at 31.81 d, sits 2 cpy below Mm. Both are in the ephemeris distance.
- **The node in the argument is what matters.** Refit over 1700–2300, the perigee amplitude in the argument falls to 0.035 while the nodal one stays at 1.6, and r stays at 0.965.

**Compound tides, as in shallow water.** In shallow seas, the nonlinear terms of the shallow-water equations generate new constituents from the astronomical ones:
- **The terms:** advection, quadratic bottom friction and the finite-depth continuity term.
- **Overtides:** M4 = 2·M2, M6 = 3·M2.
- **Compound tides:** MS4 = M2 + S2 and MN4 = M2 + N2, plus the long-period MSf = S2 − M2.
- **Nodal factors:** each compound tide carries the product of its parents' nodal factors, f(MN4) = f(M2)·f(N2) with the u phases adding.

The same census was run on the 600-yr MEEUS_MAIN series (`compound_lines.py`):
- **Primary lines:** the 11 lines of the linear stencil above 5 % of Mf.
- **Added lines:** the 109 lines above 1 % of Mf where the linear stencil is under a fifth of MEEUS_MAIN.

| how the added line is built from the primaries | lines | share of added power* | rate for random frequencies |
|---|--:|--:|--:|
| primary ± n N ± j P (nodal / apsidal modulation) | 46 | 0.49 | 0.009 |
| f_i ± f_j (compound tide) | 8 | 0.14 | 0.001 |
| 2 f_i (overtide) | 3 | 0.01 | 0.001 |
| f_i ± f_j ± n N (compound tide with its nodal factor) | 22 | 0.17 | 0.006 |
| primary ± one of the formula's explicit cosines | 5 | 0.09 | 0.001 |
| unmatched | 23 | 0.10 | 0.984 |

\* Line counts and power shares exclude the Mm ± N pair, which comes directly from the formula's explicit cosines (Section 4).

- **Overtides:** 2Msf (7.38 d), 2MSm (15.91 d) and 2·(13.78 d), the analogues of M4 = 2·M2.
- **Compound tides:** the evection minus a monthly line gives a 182.6-d line at the semiannual period. This is the analogue of shallow-water MSf, a long-period line generated by differencing two short-period ones. MSm − Mtm gives 12.81 d, and Mm + Mtm lands on the Mqm frequency (6.86 d), just as some shallow-water compound tides coincide with astronomical ones.
- **79 % of the added lines are explained by these rules** (chance 1.6 %). They carry about 90 % of the added power.

**What this means for the model.** The MEEUS formula already performs a shallow-water-like nonlinear mixing of the lunar lines, together with a nodal phase modulation, before the impulse and before the LTE manifold. The manifold, sin(k·F) summed over its wavenumbers, then applies a second Jacobi–Anger expansion of the same kind. Writing the first stage explicitly could replace most of the 18 cosine parameters with a few physical ones:
- a nodal phase-modulation index, β ≈ 0.9 at Mf
- compound-tide coefficients, f_i ± f_j with product nodal factors

Whether NINO3.4 fits as well with that parametrisation has not been tested yet; it needs a `TIDES` mode in the Ada code.

## 7. The annual impulse: a pure delta is not a substitute

A strictly annual delta impulse folds every line onto its carrier modulo 1 cpy, so the solar-mixed (±k cpy) lines become indistinguishable from their carriers. The benchmark impulse asym·|sin(π(t − delB))|^pow already does this on the monthly grid:
- **It is strictly annual.** It touches two adjacent months, with no half-year component.
- **It touches May and June,** with weights 0.090 / 0.019 (MAIN) and 0.117 / 0.051 (R3) per unit asym.
- **The two-month form only reweights the folded lines,** by W(k) = w_May + w_Jun·e^(−2πik/12). That shifts their phases by 5–12° (MAIN) and 9–24° (R3) relative to a delta.

Forcing all the weight onto May, with asym rescaled to the same total (`experiments/Dec2026/delta_impulse/`):

| | MAIN train / holdout r | R3 train / holdout r |
|---|---|---|
| benchmark impulse | 0.708 / 0.527 | 0.698 / 0.626 |
| delta, benchmark parameters | 0.31 / −0.11 | 0.23 / −0.13 |
| delta, local refit | 0.36 / −0.12 | 0.23 / 0.04 |
| delta reached in 8 refit steps from the benchmark | 0.34 / −0.06 | 0.25 / 0.10 |
| global search, impulse held fixed (`LOCK_IMPULSE`), 3 seeds × 10 min: benchmark | 0.71 / 0.52–0.53 | 0.71 / 0.64 |
| same search: delta | 0.32 / −0.10 to −0.13 | 0.23 / −0.13 |

- **Most of the fit is lost early.** In the stepwise run, removing most of the June tap already drops MAIN's training r from 0.73 to 0.42. The high-wavenumber manifold is very sensitive to those few-degree phase shifts of the folded lines.
- **Isolating a delta impulse is not the way to remove the mixed lines.** Modelling them explicitly, as in Section 6, is the more promising route.
- **One limit:** every search started from the benchmark parameters. A full search from scratch built around a delta was not run.

## Reproduce

```
cd experiments/Dec2026/meeus_daily
gprbuild -P meeus_daily.gpr                   # standalone driver: calls GEM.Zonal, nothing in src/ changed
./meeus_daily 1880 2026 > meeus_daily.csv     # t, MAIN(1-day), R3(1-day), dist_km, dec_rad, MAIN(month), R3(month)
python3 plot_meeus_daily.py                   # meeus_daily_series.png, meeus_daily_raster.png, meeus_daily_stats.json
python3 spectra_meeus_daily.py                # meeus_daily_spectra*.png, meeus_daily_spectra.json
./meeus_rd3 1880 2026 > rd3.csv               # raw ephemeris at t, t -/+ 1/12 yr
python3 decompose_meeus_main.py rd3.csv       # meeus_main_decomposition.png
python3 linewidth.py rd3.csv                  # linewidth.json, meeus_linewidth.png
python3 jacobi_anger_test.py rd3.csv          # jacobi_anger.json, jacobi_anger_spectra.png (rd3 must cover 1962-2019)
./meeus_rd3 1700 2300 > rd3_long.csv
python3 phase_mod_lines.py rd3_long.csv       # phase_mod_lines.json, phase_mod_lines.png
python3 compound_lines.py rd3_long.csv        # compound_lines.json
cd ../delta_impulse && python3 run_delta_impulse.py && python3 run_delta_homotopy.py && TIMEOUT=600 python3 run_delta_global.py
```

The POLY tidal sum and observed daily dLOD are read from `experiments/Dec2026/nino34/dlod_compare.csv`. The MEEUS impulse phase is read from `enso_meeus_r3/BM_N34_MEEUS_MAIN/lt.exe.p`.
