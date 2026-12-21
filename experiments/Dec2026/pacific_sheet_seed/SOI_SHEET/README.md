# Pacific seed on the na_forcing.xlsm SOI-sheet forcing (SOI_SHEET)

The forcing is the SOI sheet of `Dec2026/na_forcing.xlsm` (2026-12-19 version), ported exactly. It is `TIDES=MEEUS_NA`
with 53 constants: the main-sheet structure plus the 27.2122 d draconic cosine (sheet row 41) in the declination term N,
which `lt.exe` stores as `meeus_c` 52/53. Port check: `lt.exe` R vs sheet R, r 0.99999.
Extraction: `soi_sheet/extract.py`. Build: `soi_sheet/build_seed.py`.

- Legs: NINO3.4 (leg 1) and NINO4 (leg 2), both lag 0. Integrator, impulse and init are the sheet's.
- Windings: the sheet's 6 (k = 0.715, 1.89, 5.03, 10.55, 21.58, 47.58), refit with the forcing frozen.
- Settings: TREND TRUE, IR_LAG 4. Chosen on 1970-2000 validation with the fit ending 1970.
  Validation r was 0.81 / 0.83 for 6 windings and 0.79 / 0.80 for 3. MEEUS_JA POLISHED validation was 0.775.
- Fit to 2000:
  - NINO3.4: train 0.743, holdout 0.599.
  - NINO4: train 0.730, holdout 0.681.
  - The MEEUS_JA pair scored 0.69 / 0.60 and 0.69 / 0.64.
- After 2018.6, which the sheet never saw:
  - NINO3.4: 0.77 vs 0.70 on MEEUS_JA.
  - NINO4: 0.81 vs 0.72.
  - PDO: 0.58 vs 0.37.
  - SOI: 0.40-0.44 vs 0.42.
- Caveat: the sheet constants were tuned on about 1883-2017, so 1970-2000 and 2000-2018 are partly in-sample for the
  forcing.
