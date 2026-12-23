# Exact Duplication of `na_forcing.xlsm :: SOI` (`B75` CC & `B76` SSE / RMS) in Native Ada `lt.exe`

Reproduces the `na_forcing.xlsm :: SOI` spreadsheet fit over rows `45..1650` (`1883.6667–2017.4167`, `N = 1606` months) using the unmodified native Ada binary `lt.exe` (`enso_opt`, `TIDES=MEEUS_NA`, `TEST_ONLY=TRUE`).

## Exact Verification (`1883.6667–2017.4167`, `N = 1606`)

| Metric | Excel `na_forcing.xlsm :: SOI` | Ada `lt.exe` Forcing + Excel `B51:B57` | Ada `lt.exe` Native OLS (`lte_results.csv`) | Difference vs. Excel |
|---|---:|---:|---:|---:|
| **Manifold `F` vs. Col `R`** | — | `CC = 1.000000000000` | `CC = 1.000000000000` | `max|F - R| = 1.992e-11` |
| **`B75` (`CC`)** | **`0.750130775495`** | **`0.750130775497`** (`+1.71e-12`) | **`0.750138752772`** | `+7.98e-6` (OLS optimum) |
| **`B76` (`SSE = SUM((T-G)^2)`)** | **`1791.543422304`** | **`1791.543422301`** (`-3.63e-9`) | **`1748.594723592`** | `-42.95` (lower SSE) |
| **`RMS = sqrt(SSE / 1606)`** | **`1.0561871975`** | **`1.0561871975`** | **`1.0434504034`** | `-0.01274` (lower RMS) |
| **`CC(Model, Excel Col T)`** | `1.000000` | `1.000000` (`max|diff| = 3.47e-9`) | **`0.999988`** | `std(M)/std(T) = 1.1573` |

## Key Alignment Requirements

1. **Exact native forcing (`TIDES=MEEUS_NA` + `MEEUS_EPHEM_FILE=ephem_soi.csv`):**
   - Passing the 53 `SOI` sheet constants in `lt.exe.p` (`meeus_c`) and the exact `(F, I, J)` lunar ephemeris (`ephem_soi.csv`) via the `MEEUS_EPHEM_FILE` environment variable reproduces Excel's 134-year manifold `R(t)` to **`1.992e-11`**.
   - Without `MEEUS_EPHEM_FILE`, Ada's built-in Meeus Ch. 47 ephemeris differs by `5.39e-3`, shifting the high-`k` windings (`C57 = 287.98 rad`) and dropping `CC` to `0.7296`.
2. **Exact AR(2) initial condition (`IIR_AR2=TRUE`):**
   - Excel seeds two rows (`R5 = 48.3909257`, `R6 = 2.5363185`) for $`R_t = B_8 R_{t-1} + C_8 R_{t-2} + Q_t`$ ($`B_8 = 0.99`$, $`C_8 = 0.0050362646`$).
   - The second eigenmode of $`r^2 - B_8 r - C_8 = 0`$ ($`r_{\mathrm{fast}} = -0.00506126`$) decays to $`< 10^{-15}`$ within 7 steps, so setting Ada's single `init` at `IDATE = 1880.41666666667` (row 6) to $`R_6 - r_{\mathrm{fast}} R_5 = 2.781237555545009`$ matches `R45..R1650` to machine precision.
3. **Exact lag, 7 windings, and zero post-filtering:**
   - `NM = 7` with `ltep[0..6] = C51..C57 / (2*pi)` and `NH = ""`.
   - `LTE_LEAD = -3` matching Excel's `T(r) = S(r - 3)`.
   - **`F9 = -1`** disables `lt.exe`'s default `F9 = 0` 3-point median filter.
   - `TREND = FALSE`, `ACCEL = FALSE`, `WRIDGE = 0.0`, `TRAIN_START = 1883.70`, `TRAIN_END = 2017.46` (`fit_span = [1883.66666666667, 2017.41666666667]`).
4. **Why Ada native OLS beats `B76` by `42.95` SSE:**
   - Excel's `B51:B57` amplitudes are uniformly `0.864x` (`1 / 1.1573`) of the unconstrained OLS optimum on rows `45..1650`. Evaluating Excel's exact `B51:B57` on Ada's `Forcing` matches `B75` to `1.7e-12` and `B76` to `3.6e-9`; Ada's built-in `Regression_Factors` OLS prints `CC 0.7501387528` and achieves `SSE = 1748.595` (`RMS = 1.04345`).

## Reproducing Standalone

```bash
cd experiments/Dec2026/soi_xlsm_exact_ada
./run_exact.sh
```

Or rebuild all inputs from `na_forcing.xlsm` and re-verify:

```bash
python3 experiments/Dec2026/soi_xlsm_exact_ada/build_and_verify.py
```
