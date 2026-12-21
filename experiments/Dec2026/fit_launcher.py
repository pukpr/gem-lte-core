#!/usr/bin/env python3
"""LTE fit launcher: pick a climate index, run the MEEUS_JA model fit, write and show a PNG.

Pacific forcing: by default the na_forcing.xlsm SOI sheet (TIDES=MEEUS_NA, 53 constants incl. the 27.2122 d draconic
term; SHEET_SEED), or the 31-constant MEEUS_JA polished pair (SEED; --forcing ja). NINO3.4 and NINO4 are the seed's
own 2-leg cofit. Any other index is cofit as leg 2 with NINO3.4 as leg 1, which anchors the shared parameters.
Its own LTE windings start from the NINO4 leg.

Modes
  saved   re-evaluate the saved parameters only (TEST_ONLY, ~10 s). An index with no saved fit is refit first.
  refit   refit the per-leg LTE windings and output layer with the forcing frozen (~15 s).
  relax   also relax the 31 forcing constants, under a prior toward their current values (~20 s).
Each index has its own run folder under fit_launcher_runs/, and a refit or relax changes its saved parameters.
"Start from polished seed" (--reset) discards them first.
Harmonics of k1 (--harmonics 2 3): extra LTE windings at n times the fundamental winding k1 (~0.78). By default
they are locked at exactly n*k1 (REFINE_LT_TIE; they follow k1 as it is refit, adding only an amplitude and a phase
each); "Lock" off (--free-harmonics) lets the refit move them. The `harm` term (7x the last winding) stays on the
last winding.
Training covers TRAIN_START .. TRAIN_END. Everything after TRAIN_END is holdout, never fitted, and shaded in the plot.

    python3 fit_launcher.py                                   GUI (hover for notes, F1 / right-click for help)
    python3 fit_launcher.py --help-topics                     print the full help text
    python3 fit_launcher.py --index NINO4 --mode saved        headless; prints the PNG path
"""
from __future__ import annotations

import argparse, json, os, shutil, subprocess, sys, threading
from pathlib import Path

import numpy as np
import matplotlib

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ENSO_OPT = EXP / "Feb2026/enso_opt"
DLOD3 = HERE / "dlod3.dat"
DATA = HERE / "data"
SEED = HERE / "nino34_nino4_ja/POLISHED"          # 2-leg NINO3.4 (leg 1) + NINO4 (leg 2), MEEUS_JA
#  Pacific alternative: the na_forcing.xlsm SOI sheet's forcing (TIDES=MEEUS_NA, 53 constants incl. the 27.2122 d
#  draconic cosine), same 2-leg NINO3.4 + NINO4 layout. See soi_sheet/README.md.
SHEET_SEED = HERE / "pacific_sheet_seed/SOI_SHEET"
PAC_SEEDS = {"ja": SEED, "sheet": SHEET_SEED}
PAC_LABEL = {"ja": "MEEUS_JA (polished)", "sheet": "SOI sheet (MEEUS_NA + draconic)"}
PAC_FORCING = os.environ.get("PAC_FORCING", "sheet").strip().lower()   # "ja" or "sheet"; GUI Forcing / --forcing
#  Atlantic family: na_forcing.xlsm AMO sheet (TIDES=MEEUS_NA, 53 constants incl. draconic slot, 5 windings,
#  WRIDGE=0, mb=0, exact ephemeris.csv alignment).
ATL_SEED = HERE / "atlantic_seed/AMO_SHEET"
ATLANTIC = {"AMO", "AMO VO", "TNA", "NAO"}
ATL_OWN = "AMO VO"                                # the index the Atlantic seed was fitted to
RUNS = HERE / "fit_launcher_runs"

# name: (data file, default lag in months: the model at t is compared with the data at t + lag)
INDEX = {
    "NINO3.4": ("nino34.dat", 0), "NINO4": ("nino4.dat", 0), "NINO3": ("nino3.dat", 0),
    "NINO1+2": ("nino12.dat", 0), "SOI": ("soi.dat", 0), "SOI (sheet)": ("soi_xlsm.dat", 0), "Darwin": ("darwin1880.dat", 0),
    "EMI": ("emi.dat", 0), "TPI": ("tpi.dat", 0), "PDO": ("pdo.dat", 0), "IODW": ("iodw.dat", 0),
    "IODE": ("iode.dat", 0), "AMO": ("amo.dat", 6), "AMO VO": ("amo_ersst_vo.dat", 4.5), "TNA": ("tna.dat", 5),
    "NAO": ("nao.dat", 0), "Global SST": ("_kaplan89_", 0),
}
PAIR = {"NINO3.4": 1, "NINO4": 2}                 # indices that are the seed's own legs

BASE_ENV = dict(NUMBER_OF_PROCESSORS="2", TIMEOUT="0", REFINE="TRUE", TEST_ONLY="FALSE", REFINE_MEEUS="FALSE",
                REFINE_HOMOTOPY="FALSE", REFINE_LEG_STEP="0.15", REFINE_ROUNDS="3", REFINE_ITERS="80",
                REFINE_HARM_SCREEN="FALSE", REFINE_PER_LEG="TRUE")
RELAX_ENV = dict(REFINE_MEEUS="TRUE", REFINE_HOMOTOPY="TRUE", REFINE_MEEUS_LAM="0.02", REFINE_MEEUS_STEP="0.12",
                 REFINE_LEG_STEP="0.10", REFINE_ROUNDS="6", REFINE_ITERS="12", REFINE_MEEUS_ANCHOR="LOADED")
ATL_RELAX_ENV = dict(REFINE_MEEUS="TRUE", REFINE_HOMOTOPY="TRUE", REFINE_MEEUS_LAM="0.50", REFINE_MEEUS_STEP="0.05",
                     REFINE_LEG_STEP="0.10", REFINE_ROUNDS="4", REFINE_ITERS="12", REFINE_MEEUS_ANCHOR="DEFAULT")
POLISH_ENV: dict = {}                             # extra env adopted by polish_nino.py (set below if any)

TXT, TXT2, GRID, BLUE, GRAY, HOBAND = "#191919", "#666666", "#e6e6e6", "#257de0", "#8c8c8c", "#fff2e2"


# ------------------------------------------------------------------------------------------------------------- help
# One entry per topic: (key, title, balloon text, full text). The balloons, the F1 context help and the Help window
# all read this table, so a change here shows up everywhere.
HELP = [
    ("overview", "Overview",
     "LTE fit launcher: choose an index, choose how much to fit, press Run and plot.",
     """What this tool does

The launcher fits a Laplace's Tidal Equation (LTE) model to one monthly climate index and draws the result as a PNG.

The model has two stages:
  1. Forcing. The MEEUS_JA lunisolar manifold: 31 constants for lunar and solar tidal terms, sampled by an annual
     impulse. This gives one forcing series R(t), which all indices share (top panel of the plot).
  2. Response. Each index ("leg") has its own LTE windings: sinusoids of R(t), sin(k*R + phase), with wavenumbers k
     in the list `ltep`, plus an output layer (IR feedback with lag IR_LAG, trend, level).

Two seed families, because the two basins need different forcing:
  Pacific (NINOx, SOI, PDO, IOD, ...): the equatorial MEEUS_JA forcing, whose dLOD term enters as the equatorial
    crossing (daily r with dLOD about 0). Every run fits two legs together: NINO3.4 is always leg 1 and anchors the
    shared parameters; leg 2 is NINO4 or the index you chose. The plot shows that leg.
    Two Pacific forcings are offered (Forcing control): the na_forcing.xlsm SOI sheet (default; MEEUS_NA plus a
    27.2122 d draconic term, 6 windings) and the polished MEEUS_JA pair (2 windings).
  Atlantic (AMO, AMO VO, TNA, NAO): the same 31 constants plus the latitudinal excursion of dLOD, the Mt
    (9.133 d) cross term delta((a/r)^3)*delta(3 sin^2 dec - 1) with MEEUS_MT_WEIGHT -50. Under the annual impulse
    it aliases to a ~120-yr kick, which the LP winding folds into the ~60-yr AMO cycle. The run fits three legs of
    the chosen index: its 60-month high-pass, its low-pass and the raw series. The plot compares the raw data
    with the HP-leg + LP-leg model and shows both parts. Without the Mt term the AMO low-pass holdout is -0.67.

Typical session
  1. Choose an Index.
  2. Leave Mode at "Saved fit" to see the current fit in seconds, or choose "Refit legs" to fit it again.
  3. Press "Run and plot". The chart appears below and the scores in the status line.

Hover over any control for a short note. Press F1 over a control for its full help topic. The Help button and menu
list every topic."""),
    ("index", "Index",
     "The climate index to fit. Pacific indices are cofit with NINO3.4; Atlantic ones use the Atlantic (Mt) seed.",
     """Index

The monthly climate series to fit. The data files are in experiments/Dec2026/data/ (two columns: decimal year and
value).

  NINO3.4, NINO4  the polished 2-leg pair itself (nino34_nino4_ja/POLISHED). "Saved fit" shows it unchanged.
  AMO             the Atlantic seed itself (atlantic_seed/A3_MT50: Kaplan AMO, lag 6). "Saved fit" shows it.
  AMO VO, TNA,    Atlantic family: three legs (HP, LP, raw) of the index, windings starting from the AMO seed's.
  NAO
  any other       Pacific family: cofit as leg 2 next to NINO3.4 (leg 1), windings starting from the NINO4 leg's.
  The first run of an index that is not a seed's own always refits ("Saved fit" switches to "Refit legs").
  An index whose saved fit came from the other family is restarted from its own family's seed.

Choosing an index also resets Lag to that index's default.

Notes for the selected index (data span, measured scores, recommended settings) follow below."""),
    ("forcing", "Forcing",
     "Pacific forcing seed: the polished MEEUS_JA pair, or the na_forcing.xlsm SOI sheet (MEEUS_NA + draconic term).",
     """Forcing (Pacific family only)

Which lunisolar forcing R(t), with its fitted NINO3.4 + NINO4 windings, the Pacific indices start from.

  SOI sheet (default)  The SOI sheet of na_forcing.xlsm, ported exactly (TIDES=MEEUS_NA, 53 constants). It is the
                       main-sheet forcing re-tuned to SOI, plus a 27.2122 d draconic cosine in the declination term.
                       Seed: pacific_sheet_seed/SOI_SHEET.
  MEEUS_JA             The polished 31-constant Jacobi-Anger forcing (nino34_nino4_ja/POLISHED).

Both seeds give NINO3.4 as leg 1 and NINO4 as leg 2, and every other Pacific index is cofit next to NINO3.4. On data
after 2018.6, which neither forcing was tuned on, the SOI-sheet forcing scored higher for NINO3.4, NINO4 and PDO and
about the same for SOI; Darwin is worse on it. Its constants were tuned on 1880-2018, so 1970-2000 validation and
2000-2018 holdout scores are partly in-sample for the forcing (the windings are still refitted honestly).

Changing Forcing restarts the run folders of the indices you then run (their saved fits came from the other seed).
Atlantic indices always use the Atlantic seed. Command line: --forcing sheet|ja, or env PAC_FORCING."""),
    ("mode", "Mode",
     "How much to fit: nothing (Saved fit), the index's own parameters (Refit legs), or also the forcing (Relax).",
     """Mode

Saved fit (about 10 s)
  Re-evaluate the saved parameters without fitting anything (TEST_ONLY). Use it to redraw a fit or to see the
  polished NINO3.4/NINO4 result. It switches to a refit by itself when there is nothing valid to show: a new index,
  or a changed Lag, Train end, Harmonics or Lock.

Refit legs (about 15 s)
  Fit both legs' own parameters (windings k, their amplitudes and phases, IR feedback, level and trend) with the 31
  forcing constants frozen. This is the safe default for a new index.

Relax forcing (about 20 s)
  As Refit legs, but the 31 forcing constants may also move, under a prior that pulls them toward their current
  values (REFINE_MEEUS, lambda 0.02, homotopy). In the tests so far this raises the training fit but lowers the
  holdout fit (IODW: 1970-2000 validation 0.53 -> 0.50; NINO pair re-relaxed on 1880-1970: 0.75 -> 0.66).
  Treat it as an experiment, not an improvement.

A refit or relax overwrites the saved parameters in this index's run folder. Tick "Start from polished seed" to
begin again from the polished values."""),
    ("train_end", "Train end",
     "Last year used for fitting. Everything after it is holdout: never fitted, shaded in the plot.",
     """Train end

The fit uses data from 1880 up to this decimal year. Data after it are the holdout. They are never fitted, they
are shaded in the plot, and they are scored separately ("holdout r").

The default, 2000, matches the polished fit and the results reported so far.

To choose between settings without looking at the 2000+ data:
  1. Set Train end to 1970, tick "Start from polished seed", and run each setting you want to compare. Without
     the tick a run continues from the saved parameters, which may have been fitted to data after 1970.
  2. Compare the "to 2000" score: r on Train end .. 2000 only. The launcher shows it, in the status line and the
     plot titles, whenever Train end is before 2000. The ordinary holdout r runs to the end of the data and so
     includes 2000+.
  3. Set Train end back to 2000 for the final fit of the chosen setting.
Changing Train end forces a refit."""),
    ("lag", "Lag (months)",
     "Shift between model and data in months: the model at t is compared with the data at t + lag.",
     """Lag (months)

The model at time t is compared with the data at time t + lag/12 years. A positive lag means the index responds
after the forcing. Fractional values are allowed (linear interpolation). The plot's time axis is the data's time.

NINO3.4 and NINO4 use lag 0, as in the polished fit. IODW is best at 1 month: it beat lags 0 and 2-6 on the
1970-2000 validation window. Lag has not been tuned for the other indices, so each starts at its default, 0.
Changing Lag forces a refit."""),
    ("harmonics", "Harmonics of k1",
     "Extra windings at whole multiples of the fundamental winding k1, e.g. \"2 3\" adds 2*k1 and 3*k1. Empty: none.",
     """Harmonics of k1

The polished fit has two windings per leg: k1 of about 0.78 (the fundamental, the slowest response to the forcing)
and k2 of about 11.5. This field adds windings at n*k1 for each whole number n >= 2 listed (separated by spaces or
commas). "3" adds 3*k1 and "2 3 4" adds three windings.

The windings become [k1, n1*k1, n2*k1, ..., k2]. k2 stays last on purpose: the existing `harm` term (7 times the
last winding, about 80) belongs to k2, and would otherwise move to the new harmonic. NM in lt.exe.resp is set to
the new count, since NM there overrides the length of the list.

What was measured (choose on 1970-2000, report 2000+):
  NINO3.4 + NINO4  no harmonic set beats none. Every set lowers the 1970-2000 score (best locked 4k1: 0.757 vs
                   0.767), even though training r rises.
  IODW             a locked 3k1 is a small gain: 1970-2000 0.536 vs 0.527, and 2000+ 0.435 vs 0.411.

Changing the harmonics forces a refit."""),
    ("lock", "Lock",
     "On: harmonics stay at exactly n*k1 and follow k1. Off: the refit may move each one freely.",
     """Lock (harmonic windings)

On (default): each harmonic stays at exactly n*k1 throughout the refit (REFINE_LT_TIE, "J:N:1" for each). When k1
moves, the harmonics move with it. Each harmonic adds only an amplitude and a phase, not a wavenumber of its own.

Off (--free-harmonics): each harmonic starts at n*k1 and the refit may then move it like any other winding. They
drift a long way (3*k1 = 2.33 went to 2.06), so they become extra free frequencies rather than harmonics, and they
overfit more: NINO pair with 2k1 scores 0.727 free vs 0.750 locked on 1970-2000.

Has no effect without harmonics. Changing it forces a refit."""),
    ("pareto", "Pareto cascade",
     "Superimpose 1/p-weighted fits from slowest winding k1 up to all N windings (REFINE_PARETO=TRUE).",
     """Pareto cascade (--pareto / PARETO=1)

Mirrors the original lt.exe PARETO environment variable (gem-lte-primitives-solution.adb): at every Gauss-Newton
evaluation during Refit or Relax, lt.exe sorts active windings slowest-to-fastest and superimposes the nested
prefix fits (k1 alone, k1..k2, ..., k1..kN) with 1/p harmonic weights.

This prevents high-frequency windings from trapping the optimizer in local optima and promotes multidecadal
indices such as PDO and AMO. Takes ~N times longer per evaluation (where N is the active winding count)."""),
    ("reset", "Start from polished seed",
     "Discard this index's saved fit and start again from its family's seed (polished NINO pair or Atlantic seed).",
     """Start from polished seed

Each index keeps its parameters in its own run folder, fit_launcher_runs/<INDEX>/, and every refit starts from
the last saved state. Ticking this box deletes that folder first, so the run starts from the family's seed
(Pacific: nino34_nino4_ja/POLISHED; Atlantic: atlantic_seed/A3_MT50). Both seeds were fitted to 1880-2000, so
their "to 2000" scores at an earlier Train end are not fully out of sample. Use it to undo earlier refits, relaxes or harmonic experiments, and whenever results
must be reproducible: the same settings from the seed always give the same numbers.

Always tick it when Train end is before 2000. Otherwise the run starts from parameters that may have been fitted
to the later data, and the "to 2000" score is no longer out of sample. (IODW, refit, lag 1, 3k1, Train end 1970:
0.54 from the seed vs 0.47 continuing from a 2000 fit.)

"Saved fit" with this box ticked shows the polished fit itself for NINO3.4 and NINO4."""),
    ("run", "Run and plot",
     "Prepare the run folder, run lt.exe for the chosen mode, then score and draw the fit.",
     """Run and plot

Steps:
  1. Prepare fit_launcher_runs/<INDEX>/: data for both legs, lt.exe.resp (Train end, NM), parameter files, and
     the harmonic windings if any.
  2. Refit or relax if the mode asks for it (lt.exe with REFINE=TRUE).
  3. Evaluate the saved parameters (TEST_ONLY), which writes lte_results.<leg>.csv.
  4. Score and plot. The PNG is <INDEX>_fit.png in the run folder, and the scores go to scores.json.

The log pane shows lt.exe's progress. Run is disabled while a run is going."""),
    ("stop", "Stop", "Stop the running lt.exe. The saved parameters may be part-way through a refit.",
     """Stop

Kills the running lt.exe. A refit that is stopped may already have written some of the parameter files, so tick
"Start from polished seed" for the next run if the result matters."""),
    ("open", "Open PNG", "Open the last PNG in the system image viewer (wslview or xdg-open).",
     """Open PNG

Opens the last chart in the system viewer, at full resolution. The window below shows it scaled to fit. The file
path is in the status line."""),
    ("plot", "The chart",
     "Top: shared forcing R(t). Middle: monthly data vs model. Bottom: the same, high-pass below 5 years.",
     """Reading the chart

  Top     the shared forcing R(t): MEEUS_JA after the annual impulse, as a z-score. It is the same for every index.
  Middle  monthly data (gray) and model (blue).
  Bottom  the same series high-passed: each minus its 60-month running mean, which keeps variability faster than
          5 years. It tests whether the model times individual events rather than only slow swings.

The shaded band is the holdout (after Train end). The title of each panel gives the Pearson r on the training
period and on the holdout. The suptitle lists the windings k actually used.

r measures shape only, not size: a model at a sixth of the data's amplitude can still score well. Check the chart,
not only the numbers."""),
    ("status", "Status line and scores",
     "Path of the PNG, then train r and holdout r for the monthly series and (HP) for the high-pass series.",
     """Status line

After a run: the PNG path, then
  train r / holdout r   Pearson correlation of monthly data and model, before and after Train end
  HP a / b              the same for the high-pass (< 5 yr) series
  to 2000 r (HP)        only when Train end is before 2000: r on Train end .. 2000, the window for choosing
                        settings without using 2000+ data (see Train end)

On a failure it shows the error. lt.exe's own log is fit_launcher_runs/<INDEX>/run.log."""),
    ("log", "Log", "Progress lines from lt.exe for the current run.",
     """Log

Selected progress lines from lt.exe: refine rounds and their mean correlation, homotopy stages when relaxing, and
the final CC lines. A line "CC  a  b  thread n" gives a = train r and b = holdout r (after Train end) for one leg;
a high first number with a near-zero second one means the fit did not carry past Train end. Leg 1 is always NINO3.4,
and the leg number is on the following COMPOSITE line. The last line before "wrote" repeats the selected index's scores
with labels. The full log is run.log in the index's run folder."""),
    ("files", "Files and command line",
     "Run folders are in fit_launcher_runs/. Everything also works headless from the command line.",
     """Files

  nino34_nino4_ja/POLISHED/       the polished seed (read-only for the launcher)
  fit_launcher_runs/<INDEX>/      one folder per index: lt.exe.p* (parameters), lt.exe.resp*, leg1.dat (NINO3.4),
                                  leg2.dat (the index), lte_results.*.csv, run.log, meta.json (settings of the
                                  saved fit), scores.json, <INDEX>_fit.png
  ../Feb2026/enso_opt             the lt.exe binary (needs ../dlod3.dat next to each run folder; made automatically)

Command line (same options as the window):
  python3 fit_launcher.py                                       open the window
  python3 fit_launcher.py --index NINO4                         saved fit, prints the PNG path
  python3 fit_launcher.py --index IODW --mode refit --lag 1 --harmonics 3 --reset
  python3 fit_launcher.py --help-topics                         print this help"""),
]
HELP_BY_KEY = {k: (title, tip, body) for k, title, tip, body in HELP}

# measured with this launcher: fit 1880-2000, scored on 2000+; monthly r as train / holdout, HP = high-pass < 5 yr
INDEX_NOTES = {
    "NINO3.4": "Seed pair, leg 1. SOI-sheet forcing (default), Saved fit: train 0.713, holdout 0.593; Train end "
               "1970: validation 0.804 (MEEUS_JA: 0.759); after 2018.6 0.77 vs 0.70. MEEUS_JA Saved fit: 0.702 / "
               "0.603. No harmonics (they lower validation).",
    "NINO4": "Seed pair, leg 2. SOI-sheet forcing (default), Saved fit: train 0.715, holdout 0.679; Train end 1970: "
             "validation 0.826; after 2018.6 0.81 vs 0.72. MEEUS_JA Saved fit: 0.694 / 0.641.",
    "IODW": "Best measured: Refit legs, Lag 1, Harmonics 3, Lock on, from the polished seed: train 0.764, "
            "holdout 0.453 (HP 0.520 / 0.418). Without the harmonic: 0.762 / 0.473 (HP 0.518 / 0.351). "
            "Relax forcing is worse at every lag.",
    "PDO": "Refit legs, Lag 0. SOI-sheet forcing: train 0.490, holdout 0.570, validation 0.518; MEEUS_JA: 0.556 / "
           "0.537, validation 0.543. After 2018.6 the sheet forcing is ahead (0.58 vs 0.37).",
    "SOI": "Refit legs, Lag 0. SOI-sheet forcing (default): train 0.621, holdout 0.500, validation (Train end "
           "1970) 0.742; MEEUS_JA: 0.539 / 0.476, validation 0.628. The sheet's forcing constants were tuned on "
           "1883-2017, so its validation and 2000-2017 holdout are partly in-sample for the forcing.",
    "EMI": "Refit legs. SOI-sheet forcing: train 0.495, holdout 0.484, validation 0.513; MEEUS_JA (lag 2.5): "
           "0.425 / 0.528, validation 0.352.",
    "AMO": "Atlantic seed itself (Kaplan AMO, lag 6). Saved fit: raw vs HP+LP model train 0.638, holdout 0.339 "
           "(HP 0.340 / 0.372, LP 0.827 / 0.613). Refit legs: 0.640 / 0.364 (LP 0.832 / 0.384). The Mt term "
           "carries it: with MEEUS_MT_WEIGHT 0 the LP holdout is -0.67. On the NINO seed AMO got 0.21 / 0.21.",
    "TNA": "Refit legs, lag 5, from the Atlantic seed: train 0.587, holdout 0.381 (HP 0.338 / 0.257, LP 0.860 / "
           "0.588). The LP winding goes to k ~0.05, nearly linear in R, so most of the LP holdout is the post-2000 "
           "rise. On the NINO seed: 0.51 / 0.14.",
    "AMO VO": "Global-mean-removed AMO (ERSST, the na_forcing.xlsm AMO sheet's data), lag 6. Refit legs from the "
              "Atlantic seed: train 0.620, holdout 0.178 (HP 0.099 / -0.187, LP 0.868 / 0.315). The seed was "
              "fitted to Kaplan AMO; the fast part does not transfer.",
    "NAO": "No holdout skill on either seed (Atlantic refit: 0.345 / -0.086, LP holdout -0.51).",
}


def index_note(index: str) -> str:
    if index == "Global SST":
        return ("Selected index: Global SST (89 Kaplan SST Quads)\n"
                "  Models all 89 Kaplan ocean quads with cos(lat) area-weighting using MEEUS_JA (Indo-Pacific/Global)\n"
                "  + MEEUS_JA_AMO (North Atlantic) + separate ln(CO2) AGW trend fitted strictly on 1950-2023,\n"
                "  and back-extrapolates blind 1880-1949 OOS.")
    f, lag = INDEX[index]
    try:
        a = np.loadtxt(DATA / f)
        span = f"{a[0, 0]:.2f}-{a[-1, 0]:.2f}, {len(a)} months"
    except OSError:
        span = "file missing"
    note = INDEX_NOTES.get(index, "Not tuned yet. Start with Refit legs, Lag 0, no harmonics, then compare "
                                  "settings with Train end 1970 before fitting to 2000.")
    fam = (f"  family  Atlantic (MEEUS_JA + Mt term): legs HP / LP / raw of {index}; plotted raw vs HP + LP model"
           if family(index) == "atlantic" else
           f"  family  Pacific, forcing {PAC_LABEL['sheet' if pac_seed() == SHEET_SEED else 'ja']}: plotted as leg {PAIR.get(index, 2)}"
           f"{' (polished pair)' if index in PAIR else ', cofit with NINO3.4'}")
    return (f"Selected index: {index}\n  data file  data/{f} ({span})\n  default lag  {lag:g} months\n"
            f"{fam}\n\n{note}")


def help_text_all() -> str:
    return "\n\n".join(f"== {title} ==\n{body}" for _, title, _, body in HELP)


# ---------------------------------------------------------------------------------------------------------- backend
def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 5 else float("nan")


def hp(x, k=60):
    """x minus a centered 60-month boxcar: variability faster than 5 years."""
    return x - np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def write_leg_data(src: Path, dst: Path, lag: float, t0: float, detrend_end: float | None = None):
    a = np.loadtxt(src)
    a = a[np.isfinite(a[:, 1])]
    t, y = a[:, 0], a[:, 1]
    if lag:                                       # sample the data at t + lag/12 (linear interpolation)
        k = (t + lag / 12.0) <= t[-1] + 1e-9
        y = np.interp(t[k] + lag / 12.0, t, y)
        t = t[k]
    if detrend_end is not None:
        # Remove quadratic AGW warming trend fitted strictly on the training window (zero holdout leakage)
        m_tr = (t >= 1882.0) & (t < detrend_end)
        if m_tr.sum() > 24:
            tc = t - 1940.0
            poly = np.polyfit(tc[m_tr], y[m_tr], 2)
            y = y - np.polyval(poly, tc)
    k = t >= t0 - 1e-6
    tk, yk = t[k].copy(), y[k]
    # Snap 6-decimal monthly grids (e.g. YYYY.333333) to exact YYYY + m/12 for sharp sin^537 annual impulse
    m12 = np.abs(tk * 12.0 - np.round(tk * 12.0)) < 1e-4
    tk[m12] = np.round(tk[m12] * 12.0) / 12.0
    np.savetxt(dst, np.column_stack([tk, yk]), fmt="%.12f\t%.8f")


def apply_f9(x: np.ndarray, n_pass: int) -> np.ndarray:
    """Apply n_pass iterations of the binomial 9-point smoother (equivalent to 4 passes of [0.25,0.5,0.25])."""
    if n_pass <= 0 or len(x) < 3:
        return x
    v = x.astype(float).copy()
    k = np.array([1, 8, 28, 56, 70, 56, 28, 8, 1], dtype=float) / 256.0
    for _ in range(n_pass):
        v = np.convolve(np.pad(v, 4, mode="edge"), k, mode="valid")
    return v


def optimize_lag(wd: Path, index: str, train_end: float, harmonics: tuple, log,
                 lag_grid=None, f9: int = -1) -> float:
    """Scan lags on the training window using the detrended index against the shared forcing R(t)
    and active winding basis (zero holdout leakage, ~0.1 s). Returns the optimal lag in months."""
    if lag_grid is None:
        lag_grid = np.arange(-2.0, 12.5, 0.5)
    # Grab R(t) from the already-evaluated leg 1 (or evaluate seed forcing once)
    csv1 = wd / "lte_results.1.csv"
    if not csv1.exists():
        meta_l = json.loads((wd / "meta.json").read_text()) if (wd / "meta.json").exists() else {}
        nl = int(meta_l.get("n_legs", 4))
        run_lt(wd, dict(NUMBER_OF_PROCESSORS=str(max(2, nl)), REFINE="FALSE", REFINE_MEEUS="FALSE",
                        REFINE_PARETO="FALSE", PARETO="FALSE", TEST_ONLY="TRUE"), log)
    arr = np.loadtxt(csv1, delimiter=",")
    t_R, R = arr[:, 0], arr[:, 3]
    # Active windings from seed
    seed = seed_of(index)
    src_p = seed / ("lt.exe.p.3" if family(index) == "atlantic" else ("lt.exe.p.1" if index == "NINO3.4" else "lt.exe.p.2"))
    bp = json.loads(src_p.read_text())
    ks = list(bp["ltep"])
    if harmonics:
        k1 = min(ks, key=abs)
        ks = [ks[0]] + [n * k1 for n in harmonics] + ks[1:]
    if ks:
        k_last = ks[-1]
        for h in bp.get("harm", []):
            if abs(h) > 1e-9 and abs(h - 1.0) > 1e-9:
                ks.append(k_last * h)
    # Build winding design matrix X(R) (no secular trend!)
    cols = [np.ones_like(R), R]
    for kv in ks:
        ang = 2.0 * np.pi * kv * R
        cols.extend([np.sin(ang), np.cos(ang)])
    X_full = np.column_stack(cols)

    raw = np.loadtxt(DATA / INDEX[index][0])
    raw = raw[np.isfinite(raw[:, 1])]
    t_y, y_raw = raw[:, 0], raw[:, 1]

    best_lag, best_r = 0.0, -2.0
    r_at_0 = float("nan")
    for lg in lag_grid:
        t_q = t_R + lg / 12.0
        ok = (t_q >= t_y[0] - 1e-9) & (t_q <= t_y[-1] + 1e-9)
        m_tr = ok & (t_R >= 1882.0) & (t_R < train_end)
        if m_tr.sum() < 60:
            continue
        yq = np.interp(t_q[m_tr], t_y, y_raw)
        # Always detrend strictly on the training window so secular trend never biases lag
        tc = t_R[m_tr] - 1940.0
        yq = yq - np.polyval(np.polyfit(tc, yq, 2), tc)
        if f9 > 0:
            yq = apply_f9(yq, f9)
        Xm = X_full[m_tr]
        beta = np.linalg.solve(Xm.T @ Xm + 1e-6 * np.eye(Xm.shape[1]), Xm.T @ yq)
        pred = apply_f9(Xm @ beta, f9) if f9 > 0 else (Xm @ beta)
        r_val = corr(yq, pred)
        if abs(lg) < 1e-6:
            r_at_0 = r_val
        if r_val > best_r:
            best_r = r_val
            best_lag = float(lg)
    log(f"auto-lag ({index}, detrended train 1882-{train_end:g}): best lag = {best_lag:g} mo "
        f"(r = {best_r:+.3f} vs lag 0: {r_at_0:+.3f})")
    return best_lag


def run_dir(index: str) -> Path:
    return RUNS / index.replace("+", "p").replace(".", "").replace(" ", "_").replace("(", "").replace(")", "")


def p_files(wd: Path) -> list:
    return sorted([f.name for f in wd.glob("lt.exe.p*")] if wd.exists() else [],
                  key=lambda s: (len(s), s))


def set_harmonics(wd: Path, seed: Path, harmonics: tuple, log) -> int:
    """Set every .p file's windings to [k1, n*k1 for n in harmonics, ...remaining seed windings].
    Preserves the seed's full base winding count (NM=2 for Pacific, NM=3 for Atlantic) and keeps k_last last."""
    harmonics = tuple(sorted(set(int(n) for n in harmonics)))
    base_nm = len(json.loads((seed / "lt.exe.p.1").read_text())["ltep"])
    k1 = 0.0
    for f in p_files(wd):
        q = json.loads((wd / f).read_text())
        sp = seed / f
        base = json.loads(sp.read_text())["ltep"] if sp.exists() else q["ltep"][:base_nm]
        k1 = min(base, key=abs)
        q["ltep"] = [base[0]] + [n * k1 for n in harmonics] + base[1:]
        (wd / f).write_text(json.dumps(q, indent=1))
    if harmonics:
        log(f"windings: fundamental k1 = {k1:.4f} plus harmonics " + ", ".join(f"{n}k1" for n in harmonics))
    return base_nm + len(harmonics)


def seg_filter(t, x, split, k=60, start=1882.0, low=False):
    """GEM.Seg_HP as lt.exe applies it with LEG_HP / LEG_LP: x minus (low: only) the centered k-month boxcar,
    edge-clamped inside its segment (t < start | start <= t < split | t >= split); rows before start are 0."""
    out = np.zeros_like(x)
    for seg in ((t >= start) & (t < split), t >= split):
        idx = np.where(seg)[0]
        if len(idx) == 0:
            continue
        s0, s1 = idx[0], idx[-1]
        for i in idx:
            j = np.clip(np.arange(i - k // 2, i - k // 2 + k), s0, s1)
            out[i] = x[j].mean() if low else x[i] - x[j].mean()
    return out


def pac_seed() -> Path:
    seed = PAC_SEEDS.get(PAC_FORCING, SEED)
    return seed if (seed / "lt.exe.p").exists() else SEED


def family(index: str) -> str:
    """atlantic, or pacific (MEEUS_JA seed) / pacific_sheet (SOI-sheet seed); a change restarts the run folder."""
    if index in ATLANTIC:
        return "atlantic"
    return "pacific_sheet" if pac_seed() == SHEET_SEED else "pacific"


def own_seed(index: str) -> bool:
    """True for the indices a seed was fitted to: its "Saved fit" is the seed itself."""
    return index in PAIR or index == ATL_OWN


def prepare(index: str, mode: str, train_end: float, lag: float, log, reset: bool = False,
            harmonics: tuple = (), lock: bool = True, pareto: bool = False, detrend: bool = True, f9: int = -1):
    """Make the run folder; return it, the plotted leg's number and the mode to run.
    An existing folder keeps its fitted parameters unless reset, which restarts from the family's seed.
    Pacific: 2 legs, NINO3.4 (leg 1) + NINO4 or the index (leg 2), plotted leg 2 (or the pair's own leg).
    Pacific + pareto: multi-leg superimposed Pareto cascade (leg 1 = NINO3.4 anchor; legs 2..1+N = index
      with progressively more windings 1w, 2w, ..., Nw and 1/p LEG_WEIGHT; plotted = full Nw leg).
    Atlantic: 3 legs of the index itself, 60-month high-pass / low-pass / raw; plotted as raw vs HP + LP model."""
    wd = run_dir(index)
    fam = family(index)
    seed = ATL_SEED if fam == "atlantic" else pac_seed()
    old = json.loads((wd / "meta.json").read_text()) if (wd / "meta.json").exists() else {}
    if wd.exists() and not reset and (wd / "lt.exe.p").exists() and (
            old.get("family", "pacific") != fam or bool(old.get("pareto", False)) != bool(pareto)
            or bool(old.get("detrend", False)) != bool(detrend)):
        log(f"{index} layout changed (family/pareto/detrend); restarting from {fam} seed")
        reset = True
    if reset and wd.exists():
        log(f"reset: removing {wd}")
        shutil.rmtree(wd)
        old = {}
    leg = 3 if fam == "atlantic" else PAIR.get(index, 2)
    fresh = not (wd / "lt.exe.p").exists()
    if fresh:
        log(f"new run folder {wd} (seeded from {seed.relative_to(HERE)})")
        wd.mkdir(parents=True, exist_ok=True)
        for f in [x for x in ("lt.exe.p", "lt.exe.p.1", "lt.exe.p.2", "lt.exe.p.3") if (seed / x).exists()] + ["dlod_ref.dat"]:
            shutil.copy2(seed / f, wd / f)
    if not (RUNS / "dlod3.dat").exists():          # lt.exe reads ../dlod3.dat
        (RUNS / "dlod3.dat").symlink_to(DLOD3)
    for n in ("lt.exe", "dlod3.dat"):
        if not (wd / n).exists():
            (wd / n).symlink_to(ENSO_OPT if n == "lt.exe" else DLOD3)
    t0 = 1880.0
    harmonics = tuple(sorted(set(int(n) for n in harmonics)))
    base_nm = len(json.loads((seed / "lt.exe.p.1").read_text())["ltep"])
    nm_val = base_nm + len(harmonics)
    if mode == "refit" and not fresh:
        # "Refit legs, forcing frozen" always restores the canonical seed forcing (meeus_c + manifold params)
        # so a prior Relax run never permanently poisons Refit legs.
        sp = json.loads((seed / "lt.exe.p").read_text())
        wp = json.loads((wd / "lt.exe.p").read_text())
        if any(abs(x - y) > 1e-9 for x, y in zip(wp.get("meeus_c", []), sp.get("meeus_c", []))):
            log("restoring canonical seed forcing constants before refitting legs")
            for k in ("meeus_c", "meeus_c_names", "meeus_tides", "init", "delB", "asym", "ma", "mp", "mb", "bg"):
                if k in sp:
                    wp[k] = sp[k]
            (wd / "lt.exe.p").write_text(json.dumps(wp, indent=1))
            for f in ("lt.exe.p.1", "lt.exe.p.2", "lt.exe.p.3"):
                if (seed / f).exists() and (wd / f).exists():
                    shutil.copy2(seed / f, wd / f)
    if tuple(old.get("harmonics", ())) != harmonics or old.get("lock", True) != lock or fresh:
        nm_val = set_harmonics(wd, seed, harmonics, log)
        if mode == "saved" and not fresh:
            log("harmonic windings changed since the saved fit: refitting the legs")
            mode = "refit"
    n_legs = 3 if fam == "atlantic" else 2
    cascade_legs = []
    dt_end = train_end if detrend else None
    if fam == "atlantic" and pareto:
        # Atlantic multi-leg Pareto cascade on the shared MEEUS_JA_AMO manifold:
        # Legs 1..N = raw target index with 1, 2, ..., N slowest windings and 1/p LEG_WEIGHT
        seed_p_path = seed / "lt.exe.p.3" if (seed / "lt.exe.p.3").exists() else seed / "lt.exe.p.1"
        base_p = json.loads(seed_p_path.read_text())
        if harmonics:
            k1_b = min(base_p["ltep"], key=abs)
            base_p["ltep"] = [base_p["ltep"][0]] + [n * k1_b for n in harmonics] + base_p["ltep"][1:]
        base_p["ltep"] = sorted(base_p["ltep"], key=abs)
        has_harm = any(abs(h) > 1e-9 for h in base_p.get("harm", []))
        n_cascade = nm_val + (1 if has_harm else 0)
        n_legs = n_cascade
        target_file = INDEX[index][0]
        harm_changed = tuple(old.get("harmonics", ())) != harmonics or old.get("lock", True) != lock
        for p_idx in range(1, n_cascade + 1):
            lk = p_idx
            write_leg_data(DATA / target_file, wd / f"leg{lk}.dat", lag, t0, detrend_end=dt_end)
            p_nm = min(p_idx, nm_val)
            w_leg = 1.0 / float(p_idx)
            nh_line = 'NH                             ""\n' if p_idx <= nm_val else 'NH                             "1"\n'
            (wd / f"lt.exe.resp.{lk}").write_text(
                f"CLIMATE_INDEX                  leg{lk}.dat\n"
                f"NM                             {p_nm}\n"
                f"{nh_line}"
                f"LEG_WEIGHT                     {w_leg:.6f}\n"
            )
            if fresh or harm_changed or not (wd / f"lt.exe.p.{lk}").exists():
                qp = json.loads(json.dumps(base_p))
                if p_idx <= nm_val:
                    qp["harm"] = [0.0 for _ in qp.get("harm", [0.0])]
                (wd / f"lt.exe.p.{lk}").write_text(json.dumps(qp, indent=1))
            cascade_legs.append((lk, p_idx, w_leg))
        leg = n_cascade
        log(f"Pareto multi-leg cascade (Atlantic): {n_legs} legs ({index}: 1w..{n_cascade}w, 1/p weights)")
    elif fam == "atlantic":
        write_leg_data(DATA / INDEX[index][0], wd / "leg3.dat", lag, t0, detrend_end=dt_end)
        a = np.loadtxt(wd / "leg3.dat")
        for n, low, key in ((1, False, "LEG_HP"), (2, True, "LEG_LP")):
            np.savetxt(wd / f"leg{n}.dat", np.column_stack([a[:, 0], seg_filter(a[:, 0], a[:, 1], train_end, low=low)]),
                       fmt="%.12f\t%.8f")
            (wd / f"lt.exe.resp.{n}").write_text(f"CLIMATE_INDEX                  leg{n}.dat\n{key:<31s}60\n")
        (wd / "lt.exe.resp.3").write_text("CLIMATE_INDEX                  leg3.dat\n")
    elif pareto:
        # Multi-leg superimposed Pareto cascade:
        # Leg 1 = NINO3.4 anchor (full windings, LEG_WEIGHT 1.0)
        # Legs 2..1+N = target index with 1, 2, ..., N slowest windings and 1/p LEG_WEIGHT
        write_leg_data(DATA / "nino34.dat", wd / "leg1.dat", 0.0, t0, detrend_end=dt_end)
        (wd / "lt.exe.resp.1").write_text(f"CLIMATE_INDEX                  leg1.dat\nNM                             {nm_val}\nLEG_WEIGHT                     1.0000\n")
        # Always read canonical base_p + has_harm from seed (not wd/lt.exe.p.2, which is cascade leg 1w with harm=0!)
        src_p_name = "lt.exe.p.1" if index == "NINO3.4" else "lt.exe.p.2"
        base_p = json.loads((seed / src_p_name).read_text())
        if harmonics:
            k1_b = min(base_p["ltep"], key=abs)
            base_p["ltep"] = [base_p["ltep"][0]] + [n * k1_b for n in harmonics] + base_p["ltep"][1:]
        has_harm = any(abs(h) > 1e-9 for h in base_p.get("harm", []))
        n_cascade = nm_val + (1 if has_harm else 0)
        n_legs = 1 + n_cascade
        target_file = INDEX[index][0]
        harm_changed = tuple(old.get("harmonics", ())) != harmonics or old.get("lock", True) != lock
        for p_idx in range(1, n_cascade + 1):
            lk = 1 + p_idx
            write_leg_data(DATA / target_file, wd / f"leg{lk}.dat", lag, t0, detrend_end=dt_end)
            p_nm = min(p_idx, nm_val)
            w_leg = 1.0 / float(p_idx)
            nh_line = 'NH                             ""\n' if p_idx <= nm_val else 'NH                             "1"\n'
            (wd / f"lt.exe.resp.{lk}").write_text(
                f"CLIMATE_INDEX                  leg{lk}.dat\n"
                f"NM                             {p_nm}\n"
                f"{nh_line}"
                f"LEG_WEIGHT                     {w_leg:.6f}\n"
            )
            if fresh or harm_changed or not (wd / f"lt.exe.p.{lk}").exists():
                qp = json.loads(json.dumps(base_p))
                if p_idx <= nm_val:
                    qp["harm"] = [0.0 for _ in qp.get("harm", [0.0])]
                (wd / f"lt.exe.p.{lk}").write_text(json.dumps(qp, indent=1))
            cascade_legs.append((lk, p_idx, w_leg))
        leg = 1 + n_cascade                        # plot the full N-winding cascade leg
        log(f"Pareto multi-leg cascade: {n_legs} legs (leg 1 NINO3.4 anchor + {n_cascade} {index} legs: 1w..{n_cascade}w, 1/p weights)")
    else:
        write_leg_data(DATA / "nino34.dat", wd / "leg1.dat", 0.0, t0, detrend_end=dt_end)
        other = "nino4.dat" if index in PAIR else INDEX[index][0]
        write_leg_data(DATA / other, wd / "leg2.dat", lag if index not in PAIR or index == "NINO4" else 0.0, t0, detrend_end=dt_end)
        if index == "NINO3.4" and lag:
            write_leg_data(DATA / "nino34.dat", wd / "leg1.dat", lag, t0, detrend_end=dt_end)
        (wd / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  leg1.dat\n")
        (wd / "lt.exe.resp.2").write_text("CLIMATE_INDEX                  leg2.dat\n")
    rs = {"TRAIN_START": "1882.0000", "TRAIN_END": f"{train_end:.4f}", "NM": str(nm_val), "LEGS": str(n_legs), "F9": str(int(f9))}
    if index in ("IODW", "IODE"):
        # 6-month quadrature feedback aligns Indian Ocean basin/upwelling poles onto the shared manifold
        rs["IR_LAG"] = "6"
    out = []
    for line in (seed / "lt.exe.resp").read_text().splitlines():
        key = line.split()[0] if line.strip() else ""
        if key == "CLIMATE_INDEX":
            continue
        out.append(f"{key:<31s}{rs.pop(key)}" if key in rs else line)
    out += [f"{k:<31s}{v}" for k, v in rs.items()]
    (wd / "lt.exe.resp").write_text("\n".join(out) + "\n")
    meta = {"index": index, "family": fam, "lag": lag, "train_end": train_end, "harmonics": list(harmonics),
            "lock": lock, "pareto": bool(pareto), "detrend": bool(detrend), "f9": int(f9),
            "n_legs": n_legs, "cascade_legs": cascade_legs}
    if old.get("fitted"):                         # what produced the saved parameters (kept until a reset)
        meta["fitted"] = old["fitted"]
    if mode == "saved" and fresh and not own_seed(index):
        log("no saved fit for this index yet: refitting the legs first")
        mode = "refit"
    if mode == "saved" and fresh and own_seed(index) and lag != INDEX[index][1]:
        log("lag differs from the seed's: refitting the legs")
        mode = "refit"
    if mode == "saved" and old and (old.get("lag") != lag or old.get("train_end") != train_end or old.get("f9", -1) != int(f9)):
        log("lag, train end, or F9 changed since the saved fit: refitting the legs")
        mode = "refit"
    (wd / "meta.json").write_text(json.dumps(meta))
    return wd, leg, mode


def seed_of(index: str) -> Path:
    return ATL_SEED if family(index) == "atlantic" else pac_seed()


def drift_from_seed(wd: Path, index: str) -> str:
    """'' if the run folder's fitted parameters are still the seed's, else a short description of what moved."""
    seed, moved = seed_of(index), []
    meta = json.loads((wd / "meta.json").read_text()) if (wd / "meta.json").exists() else {}
    check_files = ["lt.exe.p"] if meta.get("pareto") else p_files(seed)
    for f in check_files:
        if not (wd / f).exists() or not (seed / f).exists():
            continue
        a, b = json.loads((wd / f).read_text()), json.loads((seed / f).read_text())
        if f == "lt.exe.p" and any(abs(x - y) > 1e-9 for x, y in zip(a.get("meeus_c", []), b.get("meeus_c", []))):
            moved.append("forcing constants (a Relax run)")
        if len(a["ltep"]) != len(b["ltep"]) or any(abs(x - y) > 1e-6 for x, y in zip(a["ltep"], b["ltep"])) \
                or abs(a["IR"] - b["IR"]) > 1e-6:
            moved.append(f"windings/IR in {f}")
    return ", ".join(dict.fromkeys(moved))


def run_lt(wd: Path, env_extra: dict, log, stop=None):
    ephem_csv = HERE / "na_forcing_py/ephemeris.csv"
    ephem_env = {"MEEUS_EPHEM_FILE": str(ephem_csv)} if ephem_csv.exists() else {}
    env = {**os.environ, **BASE_ENV, **ephem_env, **env_extra}
    with open(wd / "run.log", "a") as fh:
        p = subprocess.Popen("ulimit -s unlimited && exec ./lt.exe", shell=True, cwd=wd, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True)
        for line in p.stdout:
            fh.write(line)
            s = line.strip()
            if any(k in s for k in ("round", "leg ", "CC", "refine", "Meeus", "homotopy")) and len(s) < 160:
                log(s)
            if stop is not None and stop.is_set():
                p.kill()
                raise RuntimeError("stopped")
        if p.wait() != 0:
            raise RuntimeError(f"lt.exe exited with {p.returncode}; see {wd / 'run.log'}")


def fit_global_sst(mode: str = "saved", log=print, stop=None, reset: bool = False,
                   harmonics: tuple = (), auto_lag: bool = True, f9: int = -1) -> Path:
    """Model all 89 Kaplan SST quads (area-weighted) using the shared MEEUS_JA + MEEUS_JA_AMO
    manifolds + separate ln(CO2) AGW trend fitted strictly on 1950-2023, back-extrapolating 1880-1949 OOS."""
    import re
    import netCDF4 as nc4

    wd = run_dir("Global SST")
    png = wd / "Global_SST_fit.png"
    if reset and wd.exists():
        log(f"reset: removing {wd}")
        shutil.rmtree(wd)
    wd.mkdir(parents=True, exist_ok=True)
    if mode == "saved" and not reset and png.exists() and (wd / "scores.json").exists():
        sc = json.loads((wd / "scores.json").read_text())
        log(f"Global SST (saved): train 1950-2023 r {sc['TR']:+.3f}, backcast 1880-1949 r {sc['HO']:+.3f} "
            f"(detrended {sc.get('NAT_HO', float('nan')):+.3f}, ann {sc.get('ANN_HO', float('nan')):+.3f})")
        return png

    # 1. Obtain shared forcing manifolds R_pac (MEEUS_JA) and R_atl (MEEUS_JA_AMO)
    def get_manifold(tag: str, seed_dir: Path, run_hint: Path):
        csv_hint = run_hint / "lte_results.1.csv"
        if csv_hint.exists():
            arr = np.loadtxt(csv_hint, delimiter=",")
            return arr[:, 0], arr[:, 3]
        sub = wd / f"_seed_{tag}"
        if not (sub / "lte_results.1.csv").exists():
            log(f"evaluating {tag} manifold from {seed_dir.name} ...")
            sub.mkdir(parents=True, exist_ok=True)
            for fn in [x for x in ("lt.exe.p", "lt.exe.p.1", "lt.exe.p.2", "lt.exe.p.3", "dlod_ref.dat") if (seed_dir / x).exists()]:
                shutil.copy2(seed_dir / fn, sub / fn)
            for n in ("lt.exe", "dlod3.dat"):
                if not (sub / n).exists():
                    (sub / n).symlink_to(ENSO_OPT if n == "lt.exe" else DLOD3)
            if not (RUNS / "dlod3.dat").exists():
                (RUNS / "dlod3.dat").symlink_to(DLOD3)
            write_leg_data(DATA / ("amo_ersst_vo.dat" if tag == "atl" else "nino34.dat"), sub / "leg1.dat", 0.0, 1880.0)
            (sub / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  leg1.dat\n")
            rs = {"LEGS": "1", "TRAIN_END": "2000.0000"}
            lines = []
            for line in (seed_dir / "lt.exe.resp").read_text().splitlines():
                k = line.split()[0] if line.strip() else ""
                if k == "CLIMATE_INDEX":
                    continue
                lines.append(f"{k:<31s}{rs.pop(k)}" if k in rs else line)
            lines += [f"{k:<31s}{v}" for k, v in rs.items()]
            (sub / "lt.exe.resp").write_text("\n".join(lines) + "\n")
            run_lt(sub, dict(NUMBER_OF_PROCESSORS="1", REFINE="FALSE", REFINE_MEEUS="FALSE",
                             REFINE_PARETO="FALSE", PARETO="FALSE", TEST_ONLY="TRUE"), log, stop)
        arr = np.loadtxt(sub / "lte_results.1.csv", delimiter=",")
        return arr[:, 0], arr[:, 3]

    t_pac, R_pac_raw = get_manifold("pac", SEED, RUNS / "NINO34")
    t_atl, R_atl_raw = get_manifold("atl", ATL_SEED, RUNS / "AMO")

    # 2. Load 89 Kaplan quads & ocean-area weights
    log("loading 89 Kaplan SST quads & ocean-area weights ...")
    sys.path.insert(0, str(EXP / "Sep2026"))
    import global_sst_from_quads as G
    nc_path = EXP / "Feb2026/k_sst/sst.mean.anom.nc"
    qnames = [ln.strip() for ln in (HERE / "kaplan89_x8_manifold/quad_names.txt").read_text().splitlines() if ln.strip()]
    t_grid = np.round(np.arange(1880 * 12, 2024 * 12) / 12.0, 6)
    k_grid = np.array([G.month_key(x) for x in t_grid])

    ds = nc4.Dataset(nc_path)
    lat_nc = ds.variables["lat"][:].astype(float)
    lon_nc = ds.variables["lon"][:].astype(float)
    tv = ds.variables["time"]
    cal = nc4.num2date(tv[:], tv.units)
    keys_nc = np.array([c.year * 12 + c.month - 1 for c in cal])
    sel = (keys_nc >= k_grid[0]) & (keys_nc <= k_grid[-1])
    field = (keys_nc[sel], ds.variables["sst"][sel], lat_nc, lon_nc)
    weights, _ = G.ocean_area_weights(qnames, field)
    pos_grid = {int(k): i for i, k in enumerate(k_grid)}
    keys_s = keys_nc[sel]
    sst_nc = ds.variables["sst"][sel]

    def to_grid(vals):
        out_v = np.full(len(k_grid), np.nan)
        for kk, vv in zip(keys_s, vals):
            if int(kk) in pos_grid and np.isfinite(vv):
                out_v[pos_grid[int(kk)]] = float(vv)
        return out_v

    # Map manifolds onto t_grid
    R_pac = np.interp(t_grid, t_pac, R_pac_raw)
    R_atl = np.interp(t_grid, t_atl, R_atl_raw)

    # Separate CO2/AGW radiative forcing: ln(CO2 / 290.8)
    co2_yr = np.array([1880, 1890, 1900, 1910, 1920, 1930, 1940, 1950,
                       1958, 1965, 1970, 1975, 1980, 1985, 1990, 1995,
                       2000, 2005, 2010, 2015, 2020, 2023, 2024], dtype=float)
    co2_ppm = np.array([290.8, 294.4, 295.8, 299.7, 303.0, 307.2, 311.0, 311.3,
                        315.3, 320.0, 325.7, 331.1, 338.7, 346.1, 354.4, 360.8,
                        369.5, 379.8, 389.9, 400.8, 414.2, 421.1, 424.6], dtype=float)
    f_agw = np.log(np.interp(t_grid, co2_yr, co2_ppm) / 290.8)

    # Active windings for Pacific & Atlantic manifolds
    harmonics = tuple(sorted(set(int(n) for n in harmonics)))
    def build_ks(seed_p: Path):
        q = json.loads(seed_p.read_text())
        ks = list(q["ltep"])
        if harmonics:
            k1 = min(ks, key=abs)
            ks = [ks[0]] + [n * k1 for n in harmonics] + ks[1:]
        if ks:
            k_last = ks[-1]
            for h in q.get("harm", []):
                if abs(h) > 1e-9 and abs(h - 1.0) > 1e-9:
                    ks.append(k_last * h)
        return sorted(ks, key=abs)

    ks_pac = build_ks(SEED / "lt.exe.p.1")
    ks_atl = build_ks(ATL_SEED / "lt.exe.p.3")

    def build_X(R_vec, ks):
        cols = [np.ones_like(R_vec), R_vec,
                np.sin(2 * np.pi * t_grid), np.cos(2 * np.pi * t_grid),
                np.sin(4 * np.pi * t_grid), np.cos(4 * np.pi * t_grid)]
        for kv in ks:
            ang = 2 * np.pi * kv * R_vec
            cols.extend([np.sin(ang), np.cos(ang)])
        return np.column_stack(cols)

    X_pac_base = build_X(R_pac, ks_pac)
    X_atl_base = build_X(R_atl, ks_atl)

    # 3. Fit all 89 Kaplan quads strictly on 1950-2023 and back-extrapolate to 1880-1949
    tr_mask = t_grid >= 1950.0
    oos_mask = (t_grid >= 1880.0) & (t_grid < 1950.0)
    lags_try = [0, 1, 2, 3, 4, 5, 6] if auto_lag else [0]
    log(f"fitting 89 Kaplan quads on 1950-2023 (back-extrapolating 1880-1949 OOS, auto_lag={auto_lag}, F9={f9}) ...")

    n_t = len(t_grid)
    obs_glob = np.zeros(n_t)
    mod_glob = np.zeros(n_t)
    agw_glob = np.zeros(n_t)
    w_sum_obs = np.zeros(n_t)
    w_sum_mod = 0.0
    quad_tr, quad_oos = [], []

    for qi, qname in enumerate(qnames):
        if stop is not None and stop.is_set():
            raise RuntimeError("stopped")
        m_q = re.match(r"k([NS])(\d+)_([EW])(\d+)", qname)
        qlat = int(m_q.group(2)) * (1 if m_q.group(1) == "N" else -1)
        qlon = int(m_q.group(4)) * (1 if m_q.group(3) == "E" else -1)
        # Extract quad series on t_grid
        ls_q, os_q = G.box_cells(qname, lat_nc, lon_nc)
        m_box = np.zeros(sst_nc.shape[1:], bool)
        m_box[np.ix_(ls_q, os_q)] = True
        y_q = to_grid(G.global_mean(sst_nc, lat_nc, m_box))

        ok_tr = tr_mask & np.isfinite(y_q)
        if ok_tr.sum() < 120:
            continue

        # Fit separate ln(CO2) AGW strictly on 1950-2023
        A_agw = np.column_stack([np.ones(ok_tr.sum()), f_agw[ok_tr]])
        b_agw, *_ = np.linalg.lstsq(A_agw, y_q[ok_tr], rcond=None)
        agw_q = b_agw[0] + b_agw[1] * f_agw
        y_nat = y_q - agw_q
        if f9 > 0:
            ok_all = np.isfinite(y_nat)
            y_nat_f = y_nat.copy()
            y_nat_f[ok_all] = apply_f9(y_nat[ok_all], f9)
        else:
            y_nat_f = y_nat

        is_natl = (qlat >= 0) and (-90 <= qlon <= 30) and not (qlat == 0 and qlon == -90)
        X_base = X_atl_base if is_natl else X_pac_base

        best_r, best_pred = -2.0, None
        for lg in lags_try:
            X_sh = np.roll(X_base, lg, axis=0)
            if lg > 0:
                X_sh[:lg] = X_base[0]
            Xm = X_sh[ok_tr]
            reg = 1e-3 * np.eye(Xm.shape[1])
            reg[0, 0] = 1e-8
            beta = np.linalg.solve(Xm.T @ Xm + reg, Xm.T @ y_nat_f[ok_tr])
            pred = X_sh @ beta
            if f9 > 0:
                pred = apply_f9(pred, f9)
            r_tr = corr(y_nat_f[ok_tr], pred[ok_tr])
            if r_tr > best_r:
                best_r = r_tr
                best_pred = pred

        w_q = float(weights[qname])
        mod_tot_q = best_pred + agw_q
        ok_any = np.isfinite(y_q)
        obs_glob[ok_any] += w_q * y_q[ok_any]
        w_sum_obs[ok_any] += w_q
        mod_glob += w_q * mod_tot_q
        agw_glob += w_q * agw_q
        w_sum_mod += w_q
        quad_tr.append(best_r)
        ok_oos = oos_mask & np.isfinite(y_nat_f)
        if ok_oos.sum() > 60:
            quad_oos.append(corr(y_nat_f[ok_oos], best_pred[ok_oos]))

    obs_glob = np.where(w_sum_obs > 0, obs_glob / np.maximum(w_sum_obs, 1e-12), np.nan)
    mod_glob = mod_glob / max(w_sum_mod, 1e-12)
    agw_glob = agw_glob / max(w_sum_mod, 1e-12)
    if f9 > 0:
        ok_g = np.isfinite(obs_glob)
        obs_glob[ok_g] = apply_f9(obs_glob[ok_g], f9)
    obs_nat = obs_glob - agw_glob
    mod_nat = mod_glob - agw_glob

    # Score Train (1950-2023) and Blind Backcast (1880-1949)
    tr_r = corr(obs_glob[tr_mask], mod_glob[tr_mask])
    ho_r = corr(obs_glob[oos_mask], mod_glob[oos_mask])
    nat_tr = corr(obs_nat[tr_mask], mod_nat[tr_mask])
    nat_ho = corr(obs_nat[oos_mask], mod_nat[oos_mask])
    # Annual-mean OOS backcast correlation (70 years: 1880-1949)
    ann_obs = np.nanmean(obs_nat[oos_mask][:840].reshape(-1, 12), axis=1)
    ann_mod = np.nanmean(mod_nat[oos_mask][:840].reshape(-1, 12), axis=1)
    ann_ho = corr(ann_obs, ann_mod)
    oos_rms = float(np.sqrt(np.nanmean((obs_glob[oos_mask] - mod_glob[oos_mask]) ** 2)))
    hp_tr = corr(hp(obs_glob)[tr_mask], hp(mod_glob)[tr_mask])
    hp_ho = corr(hp(obs_glob)[oos_mask], hp(mod_glob)[oos_mask])

    sc = dict(TR=round(tr_r, 4), HO=round(ho_r, 4), HP_TR=round(hp_tr, 4), HP_HO=round(hp_ho, 4),
              NAT_TR=round(nat_tr, 4), NAT_HO=round(nat_ho, 4), ANN_HO=round(ann_ho, 4),
              OOS_RMS=round(oos_rms, 4), QUADS=len(quad_tr),
              QUAD_MED_TR=round(float(np.nanmedian(quad_tr)), 4),
              QUAD_MED_OOS=round(float(np.nanmedian(quad_oos)), 4))
    (wd / "scores.json").write_text(json.dumps(sc, indent=2))
    (wd / "meta.json").write_text(json.dumps({"index": "Global SST", "mode": mode, "lag": 0, "f9": f9,
                                              "harmonics": list(harmonics), "auto_lag": auto_lag}))
    np.savetxt(wd / "global_sst_1880_2023.csv",
               np.column_stack([t_grid, obs_glob, mod_glob, agw_glob, obs_nat, mod_nat]),
               delimiter=",", header="year,obs_sst,mod_sst,agw_co2,obs_nat,mod_nat", comments="")

    # 4. Plot 3-panel stacked Global SST Backcast PNG
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 1, figsize=(13.5, 10.0), sharex=True,
                            gridspec_kw={"height_ratios": [0.55, 1.0, 1.0], "hspace": 0.34})
    axs[0].plot(t_grid, (R_pac - R_pac.mean()) / R_pac.std(), color=GRAY, lw=0.65, label="MEEUS_JA (Indo-Pacific)")
    axs[0].plot(t_grid, (R_atl - R_atl.mean()) / R_atl.std(), color="#d97706", lw=0.6, alpha=0.8, label="MEEUS_JA_AMO (N. Atlantic)")
    axs[0].set_title("Shared simplified-ephemeris forcing manifolds (z-score)", loc="left", fontsize=10, color=TXT)
    axs[0].legend(fontsize=8, frameon=False, loc="upper left", ncol=2)

    axs[1].axhline(0, color="#d9d9d9", lw=0.8)
    axs[1].plot(t_grid, obs_glob, color=GRAY, lw=0.75, label="Kaplan Global SST (89 quads)")
    axs[1].plot(t_grid, mod_glob, color=BLUE, lw=1.0, label="89-Quad LTE + ln(CO2) AGW")
    axs[1].plot(t_grid, agw_glob, color="#dc2626", lw=1.0, ls="--", alpha=0.75, label="AGW ln(CO2) only")
    axs[1].set_title(f"Global SST Total (89 area-weighted quads):   Train (1950-2023) r = {tr_r:+.3f}    "
                     f"Blind Backcast (1880-1949) r = {ho_r:+.3f}  (RMS {oos_rms:.3f} °C)", loc="left", fontsize=10, color=TXT)
    axs[1].legend(fontsize=8, frameon=False, loc="upper left", ncol=3)

    axs[2].axhline(0, color="#d9d9d9", lw=0.8)
    axs[2].plot(t_grid, obs_nat, color=GRAY, lw=0.75, label="Observed Natural (minus AGW)")
    axs[2].plot(t_grid, mod_nat, color=BLUE, lw=1.0, label="89-Quad LTE Natural Model")
    axs[2].set_title(f"Global SST Natural / Detrended (LTE only):   Train (1950-2023) r = {nat_tr:+.3f}    "
                     f"Blind Backcast (1880-1949) r = {nat_ho:+.3f}  (annual r = {ann_ho:+.3f})", loc="left", fontsize=10, color=TXT)
    axs[2].legend(fontsize=8, frameon=False, loc="upper left", ncol=2)

    for ax in axs:
        ax.axvspan(1880.0, 1950.0, color=HOBAND, lw=0, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TXT2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axs[-1].set_xlim(1880.0, 2023.95)
    axs[-1].set_xlabel("year (shaded: 1880-1949 blind OOS back-extrapolation, never fitted)", fontsize=9, color=TXT2)
    f9txt = f", F9={f9}" if f9 > 0 else ""
    htxt = f", harms={list(harmonics)}" if harmonics else ""
    fig.suptitle(f"Global SST (89 Kaplan Quads, area-weighted): MEEUS_JA + MEEUS_JA_AMO + ln(CO2) AGW{htxt}{f9txt}",
                 x=0.01, ha="left", fontsize=12, color=TXT)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.93, bottom=0.06)
    fig.savefig(png, dpi=120)
    plt.close(fig)
    log(f"Global SST (89 quads): train 1950-2023 r {tr_r:+.3f}, backcast 1880-1949 r {ho_r:+.3f} "
        f"(natural {nat_ho:+.3f}, annual {ann_ho:+.3f}, RMS {oos_rms:.3f} °C)")
    log(f"wrote {png}")
    return png


def fit(index: str, mode: str = "saved", train_end: float = 2000.0, lag: float | None = None, log=print,
        stop=None, reset: bool = False, harmonics: tuple = (), lock: bool = True, pareto: bool = True,
        auto_lag: bool = False, detrend: bool = True, f9: int = -1) -> Path:
    if index == "Global SST":
        return fit_global_sst(mode=mode, log=log, stop=stop, reset=reset, harmonics=harmonics, auto_lag=auto_lag, f9=f9)
    if lag is None:
        lag = INDEX[index][1]
    wd, leg, mode = prepare(index, mode, train_end, lag, log, reset, harmonics, lock, pareto=pareto, detrend=detrend, f9=f9)
    harmonics = tuple(sorted(set(int(n) for n in harmonics)))
    if auto_lag and mode in ("refit", "relax"):
        best_lag = optimize_lag(wd, index, train_end, harmonics, log, f9=f9)
        if abs(best_lag - lag) > 1e-6:
            lag = best_lag
            wd, leg, mode = prepare(index, mode, train_end, lag, log, False, harmonics, lock, pareto=pareto, detrend=detrend, f9=f9)
    tie = {}
    if harmonics and lock:                        # ltep = [k1, n1*k1, n2*k1, ..., k_last]: windings 2.. tied to 1
        tie = {"REFINE_LT_TIE": ",".join(f"{j}:{n}:1" for j, n in enumerate(harmonics, start=2))}
        log(f"harmonics locked to exact multiples of k1 (REFINE_LT_TIE={tie['REFINE_LT_TIE']})")
    (wd / "run.log").write_text("")
    meta = json.loads((wd / "meta.json").read_text())
    n_legs = int(meta.get("n_legs", 3 if family(index) == "atlantic" else 2))
    proc_env = {"NUMBER_OF_PROCESSORS": str(max(2, n_legs))}
    warn = ""
    if mode in ("refit", "relax"):
        ptxt = " + Pareto multi-leg cascade" if pareto else ""
        log(f"{mode}{ptxt}: fitting {index} on {1880}-{train_end:g} ...")
        renv = (ATL_RELAX_ENV if family(index) == "atlantic" else RELAX_ENV) if mode == "relax" else {}
        # Both Pacific and Atlantic pareto use the explicit multi-leg cascade (1w..Nw with 1/p LEG_WEIGHT)
        penv = {"REFINE_PARETO": "FALSE", "PARETO": "FALSE"}
        run_lt(wd, dict(POLISH_ENV, **proc_env, **tie, **renv, **penv), log, stop)
        import time
        meta["fitted"] = dict(mode=mode, train_end=train_end, lag=lag, harmonics=list(harmonics), lock=lock,
                              pareto=pareto, when=time.strftime("%Y-%m-%d %H:%M"))
        (wd / "meta.json").write_text(json.dumps(meta))
    else:
        moved = drift_from_seed(wd, index)
        if moved and (own_seed(index) or "forcing constants" in moved):
            f = meta.get("fitted")
            by = (f"{f['mode']}, Train end {f['train_end']:g}, lag {f['lag']:g}, harmonics {f['harmonics'] or 'none'}"
                  f" ({f['when']})" if f else "an earlier run (not recorded)")
            warn = (f"saved parameters differ from seed: {moved}; last fitted by {by}. "
                    f"Click 'Restore seed' or 'Refit legs' to recover the default forcing.")
            log("WARNING: " + warn)
    log("evaluating ...")
    run_lt(wd, dict(**proc_env, REFINE="FALSE", REFINE_MEEUS="FALSE", REFINE_PARETO="FALSE", PARETO="FALSE", TEST_ONLY="TRUE"), log, stop)
    png = wd / f"{wd.name}_fit.png"
    sc = plot(wd, index, leg, train_end, lag, mode, png, pareto=pareto)
    # Report every leg of the multi-leg Pareto cascade (1w -> 2w -> ... -> Nw)
    cascade_rows = []
    for lk, p_idx, w_leg in meta.get("cascade_legs", []):
        csv_p = wd / f"lte_results.{lk}.csv"
        if csv_p.exists():
            arr = np.loadtxt(csv_p, delimiter=",")
            tt = arr[:, 0] + lag / 12.0
            tr_m, ho_m = (tt >= 1882.0 + lag / 12.0) & (tt < train_end + lag / 12.0), tt >= train_end + lag / 12.0
            r_tr, r_ho = corr(arr[tr_m, 2], arr[tr_m, 1]), corr(arr[ho_m, 2], arr[ho_m, 1])
            cascade_rows.append({"leg": lk, "windings": p_idx, "weight": round(w_leg, 4),
                                 "TR": round(r_tr, 4), "HO": round(r_ho, 4)})
            mark = "  <-- plotted" if lk == leg else ""
            log(f"  Pareto {p_idx}w (leg {lk}, w={w_leg:.2f}): train r {r_tr:+.3f}, holdout r {r_ho:+.3f}{mark}")
    if warn or cascade_rows:
        q = json.loads((wd / "scores.json").read_text())
        if warn:
            q["warn"] = warn
        if cascade_rows:
            q["PARETO_CASCADE"] = cascade_rows
        (wd / "scores.json").write_text(json.dumps(q))
    val = f", to 2000 r {sc['VAL']:+.3f}" if "VAL" in sc else ""
    log(f"{index} (leg {leg}): train r {sc['TR']:+.3f}, holdout r {sc['HO']:+.3f}{val}"
        f"   [an lt.exe line 'CC a b' means a = train r, b = holdout r]")
    log(f"wrote {png}")
    return png


def load_legs(wd: Path, index: str, leg: int, use_atl_sum: bool = True):
    """Data, model and forcing on the plotted time axis. Pacific (or Pareto cascade): the plotted leg.
    Atlantic non-Pareto: raw data (leg 3) vs the HP-leg + LP-leg model sum, with HP/LP as extra panels."""
    a = np.loadtxt(wd / f"lte_results.{leg}.csv", delimiter=",")
    out = {"t": a[:, 0], "o": a[:, 2], "m": a[:, 1], "R": a[:, 3]}
    if family(index) == "atlantic" and use_atl_sum:
        L = {k: np.loadtxt(wd / f"lte_results.{k}.csv", delimiter=",") for k in (1, 2)}
        key = lambda d: np.round(d * 12).astype(int)            # month index, to align the legs by date
        pos = {k: dict(zip(key(L[k][:, 0]), range(len(L[k])))) for k in L}
        ix = [i for i, d in enumerate(key(a[:, 0])) if all(d in pos[k] for k in L)]
        for k, nm in ((1, "h"), (2, "l")):
            j = [pos[k][d] for d in key(a[ix, 0])]
            out["o" + nm], out["m" + nm] = L[k][j, 2], L[k][j, 1]
        for f in ("t", "o", "m", "R"):
            out[f] = out[f][ix]
        out["m"] = out["mh"] + out["ml"]                        # the Atlantic model: fast (HP) + slow (LP) legs
        k = out["t"] >= 1882.0                                  # filtered legs are 0 before IDATE
        out = {f: v[k] for f, v in out.items()}
    else:
        out["oh"], out["mh"] = hp(out["o"]), hp(out["m"])
    return out


def plot(wd: Path, index: str, leg: int, train_end: float, lag: float, mode: str, png: Path, pareto: bool = False):
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    atl = family(index) == "atlantic"
    meta = json.loads((wd / "meta.json").read_text()) if (wd / "meta.json").exists() else {}
    cascade_legs = meta.get("cascade_legs", [])
    atl_sum = atl and not cascade_legs
    d = load_legs(wd, index, leg, use_atl_sum=atl_sum)
    t, m, o, R, oh, mh = d["t"] + lag / 12.0, d["m"], d["o"], d["R"], d["oh"], d["mh"]
    tr, ho = (t >= 1882.0 + lag / 12.0) & (t < train_end + lag / 12.0), t >= train_end + lag / 12.0
    pairs = [("", o, m), ("HP_", oh, mh)] + ([("LP_", d["ol"], d["ml"])] if atl_sum else [])
    s = {}
    for pre, oo, mm in pairs:
        s.update({pre + "TR": corr(oo[tr], mm[tr]), pre + "HO": corr(oo[ho], mm[ho])})
    if train_end < 2000.0:                        # validation window Train end .. 2000, free of the 2000+ data
        va = ho & (t < 2000.0 + lag / 12.0)
        for pre, oo, mm in pairs:
            s[pre + "VAL"] = corr(oo[va], mm[va])
    p = json.loads((wd / f"lt.exe.p.{leg}").read_text())

    if cascade_legs:
        panels = []
        for lk, p_idx, w_leg in cascade_legs:
            csv_p = wd / f"lte_results.{lk}.csv"
            if not csv_p.exists():
                continue
            arr = np.loadtxt(csv_p, delimiter=",")
            tt = arr[:, 0] + lag / 12.0
            oo, mm = arr[:, 2], arr[:, 1]
            tr_c, ho_c = (tt >= 1882.0 + lag / 12.0) & (tt < train_end + lag / 12.0), tt >= train_end + lag / 12.0
            pre = f"P{p_idx}_"
            s[pre + "TR"] = corr(oo[tr_c], mm[tr_c])
            s[pre + "HO"] = corr(oo[ho_c], mm[ho_c])
            if train_end < 2000.0:
                va_c = ho_c & (tt < 2000.0 + lag / 12.0)
                s[pre + "VAL"] = corr(oo[va_c], mm[va_c])
            pk = json.loads((wd / f"lt.exe.p.{lk}").read_text())
            nm_k = len(pk["ltep"])
            nh_on = True
            resp_k = wd / f"lt.exe.resp.{lk}"
            if resp_k.exists():
                for line in resp_k.read_text().splitlines():
                    toks = line.split()
                    if len(toks) >= 2 and toks[0] == "NM":
                        nm_k = int(toks[1])
                    if len(toks) >= 2 and toks[0] == "NH" and toks[1].strip('"') in ("", "0"):
                        nh_on = False
            ks_active = list(pk["ltep"][:nm_k])
            if ks_active and nh_on:
                k_last = ks_active[-1]
                for h in pk.get("harm", []):
                    if abs(h) > 1e-9 and abs(h - 1.0) > 1e-9:
                        ks_active.append(k_last * h)
            k_str = ", ".join(f"{x:.2f}" for x in ks_active)
            w_lbl = "winding" if p_idx == 1 else "windings"
            panels.append((f"{p_idx} {w_lbl} (leg {lk}, w={w_leg:.2f}; k = {k_str})", tt, oo, mm, pre))
    elif atl_sum:
        panels = [("monthly (model = HP leg + LP leg)", t, o, m, ""),
                  ("low-pass > 5 yr (leg 2)", t, d.get("ol"), d.get("ml"), "LP_"),
                  ("high-pass < 5 yr (leg 1)", t, oh, mh, "HP_")]
    else:
        # Even without multi-leg cascade, show successive higher-winding fits (1w..Nw) instead of high-pass
        ks_all = list(p["ltep"])
        if ks_all:
            k_last = ks_all[-1]
            for h in p.get("harm", []):
                if abs(h) > 1e-9 and abs(h - 1.0) > 1e-9:
                    ks_all.append(k_last * h)
        ks_all = sorted(ks_all, key=abs)
        panels = []
        ones_t = np.ones_like(t)
        t_c = t - t[0]
        for p_idx in range(1, len(ks_all) + 1):
            pre = f"P{p_idx}_"
            if p_idx == len(ks_all):
                mm = m
            else:
                cols = [ones_t, R, t_c, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t),
                        np.sin(4 * np.pi * t), np.cos(4 * np.pi * t)]
                for kv in ks_all[:p_idx]:
                    ang = 2 * np.pi * kv * R
                    cols.extend([np.sin(ang), np.cos(ang)])
                X = np.column_stack(cols)
                XtX = X[tr].T @ X[tr] + 1e-6 * np.eye(X.shape[1])
                beta = np.linalg.solve(XtX, X[tr].T @ o[tr])
                mm = X @ beta
            s[pre + "TR"] = corr(o[tr], mm[tr])
            s[pre + "HO"] = corr(o[ho], mm[ho])
            if train_end < 2000.0:
                va = ho & (t < 2000.0 + lag / 12.0)
                s[pre + "VAL"] = corr(o[va], mm[va])
            k_str = ", ".join(f"{x:.2f}" for x in ks_all[:p_idx])
            w_lbl = "winding" if p_idx == 1 else "windings"
            panels.append((f"{p_idx} {w_lbl} (k = {k_str})", t, o, mm, pre))

    json.dump({k: round(v, 4) for k, v in s.items()}, open(wd / "scores.json", "w"))
    fig_h = min(15.5, 2.2 + 2.35 * len(panels)) if not atl_sum else 11
    fig, axs = plt.subplots(1 + len(panels), 1, figsize=(13, fig_h), sharex=True,
                            gridspec_kw={"height_ratios": [0.55] + [1] * len(panels), "hspace": 0.38})
    Rz = (R - R.mean()) / R.std()
    axs[0].plot(t, Rz, color=GRAY, lw=0.5)
    sheet = (not atl) and meta.get("family") == "pacific_sheet"
    pac_name = "SOI-sheet forcing, 53 constants" if sheet else "MEEUS_JA, 31 forcing constants"
    ftxt = ("shared forcing R(t): MEEUS_JA_AMO (~120-yr wandering staircase)" if atl
            else "shared forcing R(t): " + ("SOI sheet (MEEUS_NA + draconic)" if sheet else "MEEUS_JA"))
    axs[0].set_title(f"{ftxt} after the annual impulse (z-score)", loc="left", fontsize=10, color=TXT)
    for ax, (lab, tt, oo, mm, pre) in zip(axs[1:], panels):
        ax.axhline(0, color="#d9d9d9", lw=0.8)
        ax.plot(tt, oo, color=GRAY, lw=0.7, label="data")
        ax.plot(tt, mm, color=BLUE, lw=0.9, label="model")
        val = f"    to 2000 r = {s[pre + 'VAL']:+.3f}" if pre + "VAL" in s else ""
        ax.set_title(f"{index}, {lab}:   train r = {s[pre + 'TR']:+.3f}    holdout r = {s[pre + 'HO']:+.3f}{val}",
                     loc="left", fontsize=10, color=TXT)
        ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    for ax in axs:
        ax.axvspan(train_end + lag / 12.0, t[-1], color=HOBAND, lw=0, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=TXT2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axs[-1].set_xlim(t[0], t[-1])
    axs[-1].set_xlabel(f"year (shaded: holdout after {train_end:g}, never fitted)", fontsize=9, color=TXT2)
    how = {"saved": "saved parameters", "refit": "legs refit, forcing frozen", "relax": "forcing relaxed"}[mode]
    if pareto and mode in ("refit", "relax"):
        how += " + Pareto cascade"
    lagtxt = f", lag {lag:g} mo" if lag else ""
    f9_val = int(meta.get("f9", -1))
    f9txt = f", F9={f9_val}" if f9_val > 0 else ""
    if atl_sum:
        w = "; ".join(f"{nm} " + ", ".join(f"{x:.3f}" for x in json.loads((wd / f"lt.exe.p.{k}").read_text())["ltep"])
                      for k, nm in ((1, "HP"), (2, "LP")))
        head = f"Atlantic seed: MEEUS_JA_AMO (shared manifold); {how}{lagtxt}{f9txt}; windings {w}"
    elif cascade_legs:
        m_name = "MEEUS_JA_AMO (shared manifold)" if atl else pac_name
        head = f"{m_name}; {how}{lagtxt}{f9txt}; {len(panels)}-leg Pareto cascade (1w..{len(panels)}w)"
    else:
        head = (f"{pac_name}; {how}{lagtxt}{f9txt}; "
                f"windings {', '.join(f'{x:.3f}' for x in p['ltep'])}")
    fig.suptitle(f"LTE model fit: {index}  ({head})", x=0.01, ha="left", fontsize=12, color=TXT)
    top_m = 0.95 if len(panels) >= 4 else (0.94 if atl or len(panels) == 3 else 0.92)
    fig.subplots_adjust(left=0.05, right=0.985, top=top_m, bottom=0.05)
    fig.savefig(png, dpi=120)
    plt.close(fig)
    return s


# -------------------------------------------------------------------------------------------------------------- GUI
def gui():
    import tkinter as tk
    from tkinter import ttk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("LTE fit launcher")
    root.geometry("1400x960")
    topic_of: dict = {}                            # widget -> help topic key (context help)
    last_hover = {"key": None}                     # topic of the last control the mouse was over

    # ---- hover balloons ------------------------------------------------------------------------------------------
    class Balloon:
        def __init__(self):
            self.win = None
            self.job = None

        def attach(self, w, key, tip=None):
            topic_of[w] = key
            text = (tip or HELP_BY_KEY[key][1]) + "\n(F1 or right-click: full help)"
            w.bind("<Enter>", lambda e, t=text: self.schedule(e, t), add="+")
            w.bind("<Leave>", lambda e: self.hide(), add="+")
            w.bind("<ButtonPress>", lambda e: self.hide(), add="+")

        def schedule(self, e, text):
            last_hover["key"] = topic_of.get(e.widget, last_hover["key"])
            self.hide()
            self.job = root.after(600, lambda: self.show(e.widget, text))

        def show(self, w, text):
            x, y = w.winfo_pointerx() + 14, w.winfo_pointery() + 18
            self.win = tw = tk.Toplevel(root)
            tw.wm_overrideredirect(True)
            tw.wm_geometry(f"+{x}+{y}")
            tk.Label(tw, text=text, justify="left", background="#ffffe8", foreground=TXT, relief="solid",
                     borderwidth=1, wraplength=380, padx=6, pady=4, font=("TkDefaultFont", 9)).pack()

        def hide(self):
            if self.job:
                root.after_cancel(self.job)
                self.job = None
            if self.win:
                self.win.destroy()
                self.win = None

    balloon = Balloon()

    # ---- help window ---------------------------------------------------------------------------------------------
    hw = {"win": None}

    def show_help(key="overview"):
        balloon.hide()
        if hw["win"] is None or not hw["win"].winfo_exists():
            w = tk.Toplevel(root)
            w.title("LTE fit launcher: help")
            w.geometry("940x640")
            lb = tk.Listbox(w, width=24, exportselection=False, activestyle="none", font=("TkDefaultFont", 10))
            for _, title, _, _ in HELP:
                lb.insert("end", title)
            lb.pack(side="left", fill="y", padx=(8, 0), pady=8)
            fr = ttk.Frame(w)
            fr.pack(side="left", fill="both", expand=True, padx=8, pady=8)
            tx = tk.Text(fr, wrap="word", font=("monospace", 10), padx=10, pady=8, background="white")
            sb = ttk.Scrollbar(fr, command=tx.yview)
            tx.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            tx.pack(side="left", fill="both", expand=True)
            tx.tag_configure("h", font=("TkDefaultFont", 13, "bold"), spacing3=8)
            tx.tag_configure("note", background="#eef5fd", lmargin1=8, lmargin2=8, spacing1=4, spacing3=4)
            lb.bind("<<ListboxSelect>>", lambda e: fill(HELP[lb.curselection()[0]][0]) if lb.curselection() else None)
            w.bind("<Escape>", lambda e: w.destroy())
            hw.update(win=w, lb=lb, tx=tx)
        fill(key)
        hw["win"].deiconify()
        hw["win"].lift()

    def fill(key):
        keys = [k for k, *_ in HELP]
        i = keys.index(key) if key in keys else 0
        title, _, body = HELP_BY_KEY[keys[i]]
        lb, tx = hw["lb"], hw["tx"]
        lb.selection_clear(0, "end")
        lb.selection_set(i)
        lb.see(i)
        tx.configure(state="normal")
        tx.delete("1.0", "end")
        tx.insert("end", title + "\n", "h")
        tx.insert("end", body + "\n")
        if keys[i] == "index":                     # context: notes for the index selected right now
            tx.insert("end", "\n" + index_note(v_idx.get()) + "\n", "note")
        if keys[i] == "mode":
            tx.insert("end", f"\nCurrently selected: {MODE_LABEL[v_mode.get()]}\n", "note")
        tx.configure(state="disabled")

    def topic_of_widget(w):
        while w is not None:
            if w in topic_of:
                return topic_of[w]
            w = w.master
        return None

    def topic_at_pointer():
        """F1 context: the control under the pointer, else the last control hovered, else the focused one."""
        try:
            under = root.winfo_containing(root.winfo_pointerx(), root.winfo_pointery())
        except (KeyError, tk.TclError):            # e.g. the pointer is over a popup menu
            under = None
        return (topic_of_widget(under) or last_hover["key"] or topic_of_widget(root.focus_get())
                or "overview")

    def on_f1(e):
        if hw["win"] is not None and hw["win"].winfo_exists() and str(e.widget).startswith(str(hw["win"])):
            return                                 # F1 inside the help window: stay on the current topic
        show_help(topic_at_pointer())

    # ---- controls ------------------------------------------------------------------------------------------------
    MODE_LABEL = {"saved": "Saved fit", "refit": "Refit legs", "relax": "Relax forcing"}
    MODE_TIP = {"saved": "Redraw the saved parameters, no fitting (about 10 s).",
                "refit": "Fit this index's own windings and output layer, forcing frozen (about 15 s).",
                "relax": "Also move the 31 forcing constants (about 20 s). So far this lowers holdout skill."}
    v_idx = tk.StringVar(value="NINO3.4")
    v_mode = tk.StringVar(value="saved")
    v_end = tk.StringVar(value="2000")
    v_lag = tk.StringVar(value="0")
    v_reset = tk.BooleanVar(value=False)
    v_harm = tk.StringVar(value="")
    v_lock = tk.BooleanVar(value=True)
    v_pareto = tk.BooleanVar(value=os.environ.get("PARETO", "1").strip().lower() not in ("0", "false", "no", "off"))
    v_autolag = tk.BooleanVar(value=True)
    v_detrend = tk.BooleanVar(value=True)
    v_f9 = tk.StringVar(value="-1")
    v_forcing = tk.StringVar(value=PAC_LABEL.get(PAC_FORCING, PAC_LABEL["sheet"]))

    menu = tk.Menu(root)
    hm = tk.Menu(menu, tearoff=0)
    hm.add_command(label="Contents", accelerator="F1", command=lambda: show_help("overview"))
    hm.add_command(label="Help on the selected index", command=lambda: show_help("index"))
    hm.add_command(label="Help on the selected mode", command=lambda: show_help("mode"))
    hm.add_separator()
    for k, title, _, _ in HELP:
        hm.add_command(label=title, command=lambda k=k: show_help(k))
    menu.add_cascade(label="Help", menu=hm)
    root.configure(menu=menu)

    bar = ttk.Frame(root, padding=(8, 8, 8, 2))
    bar.pack(fill="x")
    bar2 = ttk.Frame(root, padding=(8, 2, 8, 6))
    bar2.pack(fill="x")

    def labelled(parent, text, key, widget, padx=(14, 2)):
        lab = ttk.Label(parent, text=text)
        lab.pack(side="left", padx=padx)
        widget.pack(side="left")
        balloon.attach(lab, key)
        balloon.attach(widget, key)
        return widget

    cb = labelled(bar, "Index", "index",
                  ttk.Combobox(bar, textvariable=v_idx, values=list(INDEX), width=10, state="readonly"), (0, 4))
    cb.bind("<<ComboboxSelected>>", lambda e: (v_lag.set(f"{INDEX[v_idx.get()][1]:g}"),
                                               hw["win"] and hw["win"].winfo_exists() and fill("index")))
    lab = ttk.Label(bar, text="Mode")
    lab.pack(side="left", padx=(18, 4))
    balloon.attach(lab, "mode")
    for val in ("saved", "refit", "relax"):
        rb = ttk.Radiobutton(bar, text=MODE_LABEL[val], value=val, variable=v_mode)
        rb.pack(side="left", padx=3)
        balloon.attach(rb, "mode", MODE_TIP[val])
    labelled(bar, "Train end", "train_end", ttk.Entry(bar, textvariable=v_end, width=7))
    labelled(bar, "Lag (mo)", "lag", ttk.Entry(bar, textvariable=v_lag, width=5))
    ck = ttk.Checkbutton(bar, text="Auto lag", variable=v_autolag)
    ck.pack(side="left", padx=(6, 0))
    balloon.attach(ck, "lag", "Automatically scan and optimize lag (-2..+12 mo, 0.5 mo steps) on detrended training data.")
    ck = ttk.Checkbutton(bar, text="Detrend", variable=v_detrend)
    ck.pack(side="left", padx=(10, 0))
    balloon.attach(ck, "mode", "Remove quadratic AGW trend (fitted strictly on training window) while keeping seasonal basis.")
    labelled(bar, "F9", "mode", ttk.Entry(bar, textvariable=v_f9, width=4), (10, 2))
    cbf = labelled(bar, "Forcing", "forcing", ttk.Combobox(bar, textvariable=v_forcing, values=[PAC_LABEL["sheet"], PAC_LABEL["ja"]],
                                                           width=30, state="readonly"), (12, 2))

    labelled(bar2, "Harmonics of k1", "harmonics", ttk.Entry(bar2, textvariable=v_harm, width=8), (0, 4))
    ck = ttk.Checkbutton(bar2, text="Lock", variable=v_lock)
    ck.pack(side="left", padx=(6, 0))
    balloon.attach(ck, "lock")
    ck = ttk.Checkbutton(bar2, text="Pareto cascade", variable=v_pareto)
    ck.pack(side="left", padx=(12, 0))
    balloon.attach(ck, "pareto")
    ck = ttk.Checkbutton(bar2, text="Start from polished seed", variable=v_reset)
    ck.pack(side="left", padx=(18, 0))
    balloon.attach(ck, "reset")
    b_run = ttk.Button(bar2, text="Run and plot")
    b_run.pack(side="left", padx=(18, 4))
    balloon.attach(b_run, "run")
    b_restore = ttk.Button(bar2, text="Restore seed")
    b_restore.pack(side="left", padx=(0, 4))
    balloon.attach(b_restore, "reset", "Discard saved/relaxed parameters for this index and re-run from the canonical seed.")
    b_stop = ttk.Button(bar2, text="Stop", state="disabled")
    b_stop.pack(side="left")
    balloon.attach(b_stop, "stop")
    b_open = ttk.Button(bar2, text="Open PNG", state="disabled")
    b_open.pack(side="left", padx=4)
    balloon.attach(b_open, "open")
    b_help = ttk.Button(bar2, text="?", width=3, command=lambda: show_help("overview"))
    b_help.pack(side="right")
    balloon.attach(b_help, "overview", "Help: all topics. F1 over any control opens the help for that control.")

    status = tk.StringVar(value="Pick an index and press Run and plot.  Hover for notes, F1 for help.")
    st = ttk.Label(root, textvariable=status, padding=(8, 0))
    st.pack(fill="x")
    balloon.attach(st, "status")
    pane = ttk.PanedWindow(root, orient="vertical")
    pane.pack(fill="both", expand=True, padx=8, pady=8)
    canvas = tk.Label(pane, background="white")
    logbox = tk.Text(pane, height=8, font=("monospace", 9))
    pane.add(canvas, weight=5)
    pane.add(logbox, weight=1)
    balloon.attach(canvas, "plot")
    balloon.attach(logbox, "log")
    state = {"png": None, "img": None, "stop": None}

    # context help: F1 over a control, or right-click it
    root.bind_all("<F1>", on_f1)
    root.bind_all("<KP_F1>", on_f1)
    ctx = tk.Menu(root, tearoff=0)

    def context_menu(e):
        w, key = e.widget, None
        while w is not None and key is None:
            key = topic_of.get(w)
            w = w.master
        if key is None:
            return
        ctx.delete(0, "end")
        ctx.add_command(label=f"Help: {HELP_BY_KEY[key][0]}", command=lambda: show_help(key))
        ctx.add_command(label="Help contents", command=lambda: show_help("overview"))
        ctx.tk_popup(e.x_root, e.y_root)
    root.bind_all("<Button-3>", context_menu)

    def log(msg):
        root.after(0, lambda: (logbox.insert("end", msg + "\n"), logbox.see("end")))

    def show():
        if not state["png"]:
            return
        im = Image.open(state["png"])
        w, h = max(canvas.winfo_width(), 200), max(canvas.winfo_height(), 200)
        f = min(w / im.width, h / im.height)
        state["img"] = ImageTk.PhotoImage(im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))),
                                                    Image.LANCZOS))
        canvas.configure(image=state["img"])

    def done(png=None, err=None):
        b_run.configure(state="normal")
        b_stop.configure(state="disabled")
        if err:
            status.set(f"failed: {err}")
            return
        state["png"] = png
        b_open.configure(state="normal")
        sc = json.loads((png.parent / "scores.json").read_text())
        meta_d = json.loads((png.parent / "meta.json").read_text()) if (png.parent / "meta.json").exists() else {}
        if "lag" in meta_d:
            v_lag.set(f"{meta_d['lag']:g}")
        if "NAT_HO" in sc:
            status.set(f"{png}   train 1950-2023 r {sc['TR']:+.3f}   backcast 1880-1949 r {sc['HO']:+.3f} "
                       f"(natural {sc['NAT_HO']:+.3f}, annual {sc['ANN_HO']:+.3f}, RMS {sc['OOS_RMS']:.3f} °C)")
        else:
            val = f"   to 2000 r {sc['VAL']:+.3f}" if "VAL" in sc else ""
            lp = f"  (LP {sc['LP_TR']:+.3f} / {sc['LP_HO']:+.3f})" if "LP_TR" in sc else ""
            casc = ""
            if "PARETO_CASCADE" in sc:
                casc = "   |   " + "  ".join(f"{r['windings']}w:{r['TR']:+.3f}/{r['HO']:+.3f}" for r in sc["PARETO_CASCADE"])
            warn = f"   WARNING: {sc['warn']}" if "warn" in sc else ""
            status.set(f"{png}   train r {sc['TR']:+.3f}  holdout r {sc['HO']:+.3f}{casc}{lp}{val}{warn}")
        show()

    def start():
        try:
            end, lag, f9_v = float(v_end.get()), float(v_lag.get()), int(v_f9.get())
            harm = tuple(int(x) for x in v_harm.get().replace(",", " ").split())
            if any(n < 2 for n in harm):
                raise ValueError
        except ValueError:
            status.set("Train end/lag must be numbers, F9 an integer (-1=off, 1..N=passes), harmonics integers >= 2.")
            return
        b_run.configure(state="disabled")
        b_stop.configure(state="normal")
        state["stop"] = threading.Event()
        status.set(f"running {v_idx.get()} ({MODE_LABEL[v_mode.get()]}) ...")
        logbox.delete("1.0", "end")

        global PAC_FORCING
        PAC_FORCING = "ja" if v_forcing.get() == PAC_LABEL["ja"] else "sheet"

        def work():
            try:
                png = fit(v_idx.get(), v_mode.get(), end, lag, log, state["stop"], v_reset.get(), harm, v_lock.get(),
                          v_pareto.get(), auto_lag=v_autolag.get(), detrend=v_detrend.get(), f9=f9_v)
                root.after(0, lambda: done(png))
            except Exception as e:                               # shown in the status line
                root.after(0, lambda e=e: done(err=e))
        threading.Thread(target=work, daemon=True).start()

    def open_png():
        opener = shutil.which("wslview") or shutil.which("xdg-open")
        if opener and state["png"]:
            subprocess.Popen([opener, str(state["png"])])

    def restore_seed():
        v_reset.set(True)
        v_mode.set("saved" if own_seed(v_idx.get()) else "refit")
        start()

    b_run.configure(command=start)
    b_restore.configure(command=restore_seed)
    b_stop.configure(command=lambda: state["stop"] and state["stop"].set())
    b_open.configure(command=open_png)
    canvas.bind("<Configure>", lambda e: show())
    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", choices=list(INDEX), help="index to fit (omit to open the window)")
    ap.add_argument("--mode", default="saved", choices=["saved", "refit", "relax"],
                    help="saved: redraw only; refit: fit the legs, forcing frozen; relax: also the forcing")
    ap.add_argument("--train-end", type=float, default=2000.0, help="last year fitted; later data are holdout")
    ap.add_argument("--lag", type=float, help="months; model at t vs data at t + lag (default: per index)")
    ap.add_argument("--help-topics", action="store_true", help="print the full help text and exit")
    ap.add_argument("--reset", action="store_true", help="restart this index from the polished seed")
    ap.add_argument("--harmonics", type=int, nargs="*", default=[], metavar="N",
                    help="extra windings at N times the fundamental winding k1, e.g. --harmonics 2 3")
    ap.add_argument("--free-harmonics", action="store_true",
                    help="let the refit move the harmonic windings (default: locked at exactly N*k1)")
    ap.add_argument("--pareto", action="store_true", default=True,
                    help="superimposed low-to-high winding Pareto cascade (default: on)")
    ap.add_argument("--no-pareto", dest="pareto", action="store_false",
                    help="disable multi-leg Pareto cascade")
    ap.add_argument("--auto-lag", action="store_true", default=True,
                    help="automatically optimize lag (-2..+12 mo) on detrended training data (default: on)")
    ap.add_argument("--no-auto-lag", dest="auto_lag", action="store_false",
                    help="keep fixed --lag instead of auto-optimizing")
    ap.add_argument("--detrend", action="store_true", default=True,
                    help="remove linear secular trend (fitted on train window only) and set TREND FALSE (default: on)")
    ap.add_argument("--no-detrend", dest="detrend", action="store_false",
                    help="keep raw secular trend")
    ap.add_argument("--f9", type=int, default=-1,
                    help="9-point smoothing filter passes applied to both data and model (default: -1=off; 1, 2, ...)")
    ap.add_argument("--forcing", choices=["sheet", "ja"], default=None,
                    help="Pacific forcing seed: sheet = na_forcing.xlsm SOI sheet (default), ja = polished MEEUS_JA")
    a = ap.parse_args()
    global PAC_FORCING
    if a.forcing:
        PAC_FORCING = a.forcing
    env_p = os.environ.get("PARETO", "").strip().lower()
    use_pareto = False if env_p in ("0", "false", "no", "off") else a.pareto
    if a.help_topics:
        print(help_text_all())
        for k in INDEX:
            print("\n" + index_note(k))
    elif a.index:
        print(fit(a.index, a.mode, a.train_end, a.lag, reset=a.reset, harmonics=tuple(a.harmonics),
                  lock=not a.free_harmonics, pareto=use_pareto, auto_lag=a.auto_lag, detrend=a.detrend, f9=a.f9))
    else:
        gui()


if __name__ == "__main__":
    main()
