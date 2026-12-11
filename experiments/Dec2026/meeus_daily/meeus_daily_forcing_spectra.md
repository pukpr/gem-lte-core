# Daily Tidal Forcing Before the Annual Impulse: MEEUS_MAIN / MEEUS_R3 vs. the dLOD-Calibrated Tidal Sum, with Power Spectra

*Companion to [4-Leg NINOx Comprehensive Validation: TIDES=MEEUS_MAIN vs TIDES=MEEUS_R3](https://gist.github.com/pukpr/10b068aeb3f19fdbd0ae7a022203140e). The figures here show the lunar forcing of the NINO3.4 MEEUS fits (`enso_meeus_r3/BM_N34_MEEUS_*`) at daily resolution, **before** the annual impulse samples it and before any LTE step. They compare it with the dLOD-calibrated `TIDES POLY` sum of the `nino34` model.*

## Summary

1. **Daily view.** The analytic Meeus ephemeris (ch. 47) is evaluated every day from 1880 to 2026. It goes through the same `GEM.Zonal.Meeus_Main_Series` / `Meeus_R3_Series` routines the fits use, with default constants.
2. **A smaller time step alone changes the forcing.** Each MEEUS series combines lunar distance and declination at three points, with large opposite weights (MAIN: +187 / −276 / +158 on distance). Those weights were fitted with the three points one **month** apart. With the points one day apart, the same formula becomes a different filter: r = −0.07 with daily dLOD instead of +0.68. The daily series below therefore keep the points a month apart. The formula is evaluated on 31 monthly grids, offset by 0–30 days, and the grids are interleaved.
3. **Correlation with observed daily dLOD (1962–2019).**
   - POLY tidal sum: **0.99**
   - MEEUS_MAIN: **0.68**
   - MEEUS_R3: **0.55**
   - Pure zonal gravity (a/r)³(3 sin²δ − 1): −0.33
4. **The POLY sum is the ordered beat; MEEUS is not.**
   - POLY is a pure set of equilibrium zonal lines. Mf has a single nodal sideband, Mf+N, at 0.41 of Mf, which is the equilibrium ratio, and there is no 18.6-yr power in the signal itself.
   - MEEUS_MAIN and R3 add **symmetric Mm ± N sidebands** (≈ 0.4 each), strong evection (MSm) and Msf, and in R3 the tropical and draconic months.
   - MEEUS also carries real **low-frequency power at 18.6, 9.3, 8.85, 6.0 and 4.4 yr**, before any impulse.
5. **The annual line is nearly absent from the MEEUS forcing** (≤ 0.035 of the largest low-frequency peak). The annual structure in the fit comes from the impulse, which samples the forcing in a window about 16 days wide (FWHM) near day 135.

## 1. Daily series

![Daily forcing 1962–2019, stacked, with a 2006–2008 zoom](https://raw.githubusercontent.com/pukpr/gem-lte-core/9a3ddd1/experiments/Dec2026/meeus_daily/meeus_daily_series.png)

The POLY sum is a clean fortnightly carrier under a symmetric 18.6-yr envelope. The envelope is largest near the major lunar standstills (about 1969, 1987 and 2006) and smallest near the minor ones (about 1978, 1997 and 2015).

The two MEEUS series follow the same envelope, but lopsidedly:
- **R3** swings large and positive near the major standstills, with sharp negative spikes clustered near the minor ones.
- **MAIN** is the most dLOD-like of the two, but its nonlinear distance terms add bursts near the minor standstills.

The pure gravity term carries the nodal cycle as a slow shift of its mean rather than of its amplitude.

![Raster: one row per year, day of year across](https://raw.githubusercontent.com/pukpr/gem-lte-core/9a3ddd1/experiments/Dec2026/meeus_daily/meeus_daily_raster.png)

In the raster each row is one year and each column one day of the year. The dashed line is the MEEUS impulse peak, the only part of each year the fit sees.
- Along that column, both MEEUS series show bands that repeat about every 18.6 yr.
- The POLY fortnightly pattern stays nearly fixed from year to year. Its 18.6-yr modulation appears as the slow strengthening and fading of its stripes.

## 2. Power spectra: tidal band

![Amplitude spectra, tidal band and the monthly/fortnightly clusters](https://raw.githubusercontent.com/pukpr/gem-lte-core/9a3ddd1/experiments/Dec2026/meeus_daily/meeus_daily_spectra.png)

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
| Msf | 14.77 | 0.10 | 0.08 | **0.34** | 0.17 | 0.09 |
| 2Mm | 13.78 | 0.07 | 0.04 | 0.28 | 0.33 | 0.04 |
| Mf − N | 13.69 | 0.01 | 0.01 | 0.08 | **0.28** | 0.01 |
| **Mf** | 13.66 | 1 | 1 | 1 | 1 | 1 |
| Mf + N | 13.63 | 0.41 | 0.41 | 0.48 | **0.87** | 0.42 |
| Mf + 2N (draconic fortnight) | 13.61 | 0.02 | 0.03 | 0.08 | 0.21 | 0.04 |
| Mstm | 9.56 | 0.04 | 0.05 | 0.04 | 0.10 | 0.04 |
| Mtm | 9.13 | 0.27 | 0.27 | 0.08 | 0.22 | 0.19 |
| Mqm | 6.86 | 0.05 | 0.05 | 0.03 | 0.14 | 0.02 |

**Reading the table.**
- **POLY reproduces the dLOD line set almost exactly.** Every line agrees within about 0.02, including the one-sided Mf+N sideband at the equilibrium ratio 0.41. Pure gravity has the same structure. This is the ordered beat: one carrier, one phase-locked nodal sideband.
- **MEEUS_MAIN keeps the Mf/Mf+N pair, about 0.48 against dLOD's 0.41**, and that pair is where its 0.68 correlation comes from. Its distance-weighted stencil adds a monthly group that dLOD does not have:
  - Mm at nearly Mf strength
  - evection (MSm, 0.56)
  - Msf (0.34)
  - **symmetric Mm ± N sidebands**, the signature of amplitude modulation by the node rather than of equilibrium sidebands
- **MEEUS_R3 carries the draconic and tropical months directly** (0.61 and 0.49). These are declination-odd terms with no zonal-tide counterpart. Its fortnightly cluster is nearly symmetric (Mf−N 0.28, Mf+N 0.87), again amplitude modulation rather than the one-sided equilibrium pattern. This is why R3 tracks the 18.6-yr envelope most visibly, and also why it correlates less well with dLOD.

## 3. Power spectra: low frequency (the daily forcing itself)

![Low-frequency amplitude spectra, cycles per year](https://raw.githubusercontent.com/pukpr/gem-lte-core/9a3ddd1/experiments/Dec2026/meeus_daily/meeus_daily_spectra_lowfreq.png)

The MEEUS and gravity series use the full 1880–2026 span; POLY can only use 1962–2019. Each spectrum is scaled to its largest peak below 2.2 cpy.

| line | POLY sum | MEEUS_MAIN | MEEUS_R3 | gravity |
|---|--:|--:|--:|--:|
| 18.6 yr (nodal) | 0.000 | **1.00** | 0.59 | **1.00** |
| 9.3 yr (half nodal) | 0.000 | 0.23 | **1.00** | 0.01 |
| 8.85 yr (apsidal) | 0.000 | 0.33 | 0.81 | 0.01 |
| 6.0 yr (8.85 & 18.6 combination) | 0.000 | 0.14 | 0.76 | 0.00 |
| 4.4 yr (half apsidal) | 0.000 | 0.19 | 0.53 | 0.00 |
| annual | 0.55 | 0.02 | 0.035 | 0.002 |
| semiannual | 1.00 | 0.27 | 0.27 | 0.002 |

- **POLY has no low-frequency lunar content.** The 18.6-yr cycle lives only in the beat of its Mf/Mf+N pair. Its annual and semiannual lines are the Sa/Ssa terms of the fitted sum.
- **The MEEUS series demodulate part of the beat already.** Before any impulse they contain the nodal and apsidal cycles and their combinations (18.6, 9.3, 8.85, 6.0 and 4.4 yr). MEEUS_MAIN is dominated by 18.6 yr; R3 is spread across 9.3, 8.85 and 6.0 yr.
- **Pure gravity's low-frequency content is the 18.6-yr shift in its mean only**, about 100× above anything else below 0.5 cpy.
- **The annual line is essentially absent from all three lunar series.** The MEEUS series show a comb of lines between 1.7 and 2.2 cpy, sidebands of the 2h (Mf − Msf) beat. The fit's annual timing therefore comes from the impulse, not from the forcing.

## Reproduce

```
cd experiments/Dec2026/meeus_daily
gprbuild -P meeus_daily.gpr                   # standalone driver: calls GEM.Zonal, nothing in src/ changed
./meeus_daily 1880 2026 > meeus_daily.csv     # t, MAIN(1-day), R3(1-day), dist_km, dec_rad, MAIN(month), R3(month)
python3 plot_meeus_daily.py                   # meeus_daily_series.png, meeus_daily_raster.png, meeus_daily_stats.json
python3 spectra_meeus_daily.py                # meeus_daily_spectra*.png, meeus_daily_spectra.json
```

The POLY tidal sum and observed daily dLOD are read from `experiments/Dec2026/nino34/dlod_compare.csv`. The MEEUS impulse phase is read from `enso_meeus_r3/BM_N34_MEEUS_MAIN/lt.exe.p`.
