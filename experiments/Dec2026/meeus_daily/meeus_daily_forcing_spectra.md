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
```

The POLY tidal sum and observed daily dLOD are read from `experiments/Dec2026/nino34/dlod_compare.csv`. The MEEUS impulse phase is read from `enso_meeus_r3/BM_N34_MEEUS_MAIN/lt.exe.p`.
