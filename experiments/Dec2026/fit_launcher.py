#!/usr/bin/env python3
"""LTE fit launcher: pick a climate index, run the MEEUS_JA model fit, write and show a PNG.

The forcing is the 31-constant MEEUS_JA lunisolar manifold. NINO3.4 and NINO4 use the polished 2-leg cofit
(SEED below). Any other index is cofit as leg 2 with NINO3.4 as leg 1, which anchors the shared parameters.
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
#  Atlantic family: single-manifold TIDES=MEEUS_JA_AMO (classic ~120-yr wandering staircase shared identically
#  across HP, LP, and raw legs; max|R_diff|=0). See atlantic_seed/AMO_JA_SHARED/README.md.
ATL_SEED = HERE / "atlantic_seed/AMO_JA_SHARED"
ATLANTIC = {"AMO", "AMO VO", "TNA", "NAO"}
ATL_OWN = "AMO VO"                                # the index the Atlantic seed was fitted to
RUNS = HERE / "fit_launcher_runs"

# name: (data file, default lag in months: the model at t is compared with the data at t + lag)
INDEX = {
    "NINO3.4": ("nino34.dat", 0), "NINO4": ("nino4.dat", 0), "NINO3": ("nino3.dat", 0),
    "NINO1+2": ("nino12.dat", 0), "SOI": ("soi.dat", 0), "Darwin": ("darwin1880.dat", 0),
    "EMI": ("emi.dat", 0), "TPI": ("tpi.dat", 0), "PDO": ("pdo.dat", 0), "IODW": ("iodw.dat", 0),
    "IODE": ("iode.dat", 0), "AMO": ("amo.dat", 6), "AMO VO": ("amo_ersst_vo.dat", 4.5), "TNA": ("tna.dat", 5),
    "NAO": ("nao.dat", 0),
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
    "NINO3.4": "Polished pair, leg 1. Saved fit: train 0.702, holdout 0.603 (HP 0.679 / 0.559). Use Saved fit; "
               "refitting from the seed gives the same numbers. No harmonics (they lower validation).",
    "NINO4": "Polished pair, leg 2. Saved fit: train 0.694, holdout 0.641 (HP 0.676 / 0.572). Use Saved fit.",
    "IODW": "Best measured: Refit legs, Lag 1, Harmonics 3, Lock on, from the polished seed: train 0.764, "
            "holdout 0.453 (HP 0.520 / 0.418). Without the harmonic: 0.762 / 0.473 (HP 0.518 / 0.351). "
            "Relax forcing is worse at every lag.",
    "PDO": "Refit legs, Lag 0: train 0.556, holdout 0.537 (HP 0.450 / 0.375). Settings not tuned further.",
    "SOI": "Relax forcing, Lag 0: train 0.560, holdout 0.459 (HP 0.541 / 0.438). Refit legs not yet compared.",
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
           f"  family  Pacific: plotted as leg {PAIR.get(index, 2)}"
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


def write_leg_data(src: Path, dst: Path, lag: float, t0: float):
    a = np.loadtxt(src)
    a = a[np.isfinite(a[:, 1])]
    t, y = a[:, 0], a[:, 1]
    if lag:                                       # sample the data at t + lag/12 (linear interpolation)
        k = (t + lag / 12.0) <= t[-1] + 1e-9
        y = np.interp(t[k] + lag / 12.0, t, y)
        t = t[k]
    k = t >= t0 - 1e-6
    np.savetxt(dst, np.column_stack([t[k], y[k]]), fmt="%.6f\t%.6f")


def run_dir(index: str) -> Path:
    return RUNS / index.replace("+", "p").replace(".", "").replace(" ", "_")


def p_files(wd: Path) -> list:
    return [f for f in ["lt.exe.p", "lt.exe.p.1", "lt.exe.p.2", "lt.exe.p.3"] if (wd / f).exists()]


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


def family(index: str) -> str:
    return "atlantic" if index in ATLANTIC else "pacific"


def own_seed(index: str) -> bool:
    """True for the indices a seed was fitted to: its "Saved fit" is the seed itself."""
    return index in PAIR or index == ATL_OWN


def prepare(index: str, mode: str, train_end: float, lag: float, log, reset: bool = False,
            harmonics: tuple = (), lock: bool = True):
    """Make the run folder; return it, the plotted leg's number and the mode to run.
    An existing folder keeps its fitted parameters unless reset, which restarts from the family's seed.
    Pacific: 2 legs, NINO3.4 (leg 1) + NINO4 or the index (leg 2), plotted leg 2 (or the pair's own leg).
    Atlantic: 3 legs of the index itself, 60-month high-pass / low-pass / raw; plotted as raw vs HP + LP model."""
    wd = run_dir(index)
    fam = family(index)
    seed = ATL_SEED if fam == "atlantic" else SEED
    old = json.loads((wd / "meta.json").read_text()) if (wd / "meta.json").exists() else {}
    if wd.exists() and not reset and (wd / "lt.exe.p").exists() and old.get("family", "pacific") != fam:
        log(f"{index} now uses the {fam} seed; the saved {old.get('family', 'pacific')} fit is discarded")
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
        for f in p_files(seed) + ["dlod_ref.dat"]:
            shutil.copy2(seed / f, wd / f)
    if not (RUNS / "dlod3.dat").exists():          # lt.exe reads ../dlod3.dat
        (RUNS / "dlod3.dat").symlink_to(DLOD3)
    for n in ("lt.exe", "dlod3.dat"):
        if not (wd / n).exists():
            (wd / n).symlink_to(ENSO_OPT if n == "lt.exe" else DLOD3)
    t0 = 1880.0
    if fam == "atlantic":
        write_leg_data(DATA / INDEX[index][0], wd / "leg3.dat", lag, t0)
        a = np.loadtxt(wd / "leg3.dat")
        for n, low, key in ((1, False, "LEG_HP"), (2, True, "LEG_LP")):
            np.savetxt(wd / f"leg{n}.dat", np.column_stack([a[:, 0], seg_filter(a[:, 0], a[:, 1], train_end, low=low)]),
                       fmt="%.6f\t%.6f")
            (wd / f"lt.exe.resp.{n}").write_text(f"CLIMATE_INDEX                  leg{n}.dat\n{key:<31s}60\n")
        (wd / "lt.exe.resp.3").write_text("CLIMATE_INDEX                  leg3.dat\n")
    else:
        write_leg_data(DATA / "nino34.dat", wd / "leg1.dat", 0.0, t0)
        other = "nino4.dat" if index in PAIR else INDEX[index][0]
        write_leg_data(DATA / other, wd / "leg2.dat", lag if index not in PAIR or index == "NINO4" else 0.0, t0)
        if index == "NINO3.4" and lag:
            write_leg_data(DATA / "nino34.dat", wd / "leg1.dat", lag, t0)
        (wd / "lt.exe.resp.1").write_text("CLIMATE_INDEX                  leg1.dat\n")
        (wd / "lt.exe.resp.2").write_text("CLIMATE_INDEX                  leg2.dat\n")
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
    harmonics = tuple(sorted(set(int(n) for n in harmonics)))
    base_nm = len(json.loads((seed / "lt.exe.p.1").read_text())["ltep"])
    nm_val = base_nm + len(harmonics)
    if tuple(old.get("harmonics", ())) != harmonics or old.get("lock", True) != lock or fresh:
        nm_val = set_harmonics(wd, seed, harmonics, log)
        if mode == "saved" and not fresh:
            log("harmonic windings changed since the saved fit: refitting the legs")
            mode = "refit"
    rs = {"TRAIN_END": f"{train_end:.4f}", "NM": str(nm_val)}
    out = []
    for line in (seed / "lt.exe.resp").read_text().splitlines():
        key = line.split()[0] if line.strip() else ""
        if key == "CLIMATE_INDEX":
            continue
        out.append(f"{key:<31s}{rs.pop(key)}" if key in rs else line)
    out += [f"{k:<31s}{v}" for k, v in rs.items()]
    (wd / "lt.exe.resp").write_text("\n".join(out) + "\n")
    meta = {"index": index, "family": fam, "lag": lag, "train_end": train_end, "harmonics": list(harmonics),
            "lock": lock}
    if old.get("fitted"):                         # what produced the saved parameters (kept until a reset)
        meta["fitted"] = old["fitted"]
    if mode == "saved" and fresh and not own_seed(index):
        log("no saved fit for this index yet: refitting the legs first")
        mode = "refit"
    if mode == "saved" and fresh and own_seed(index) and lag != INDEX[index][1]:
        log("lag differs from the seed's: refitting the legs")
        mode = "refit"
    if mode == "saved" and old and (old.get("lag") != lag or old.get("train_end") != train_end):
        log("lag or train end changed since the saved fit: refitting the legs")
        mode = "refit"
    (wd / "meta.json").write_text(json.dumps(meta))
    return wd, leg, mode


def seed_of(index: str) -> Path:
    return ATL_SEED if family(index) == "atlantic" else SEED


def drift_from_seed(wd: Path, index: str) -> str:
    """'' if the run folder's fitted parameters are still the seed's, else a short description of what moved."""
    seed, moved = seed_of(index), []
    for f in p_files(seed):
        if not (wd / f).exists():
            continue
        a, b = json.loads((wd / f).read_text()), json.loads((seed / f).read_text())
        if f == "lt.exe.p" and any(abs(x - y) > 1e-9 for x, y in zip(a.get("meeus_c", []), b.get("meeus_c", []))):
            moved.append("forcing constants (a Relax run)")
        if len(a["ltep"]) != len(b["ltep"]) or any(abs(x - y) > 1e-6 for x, y in zip(a["ltep"], b["ltep"])) \
                or abs(a["IR"] - b["IR"]) > 1e-6:
            moved.append(f"windings/IR in {f}")
    return ", ".join(dict.fromkeys(moved))


def run_lt(wd: Path, env_extra: dict, log, stop=None):
    env = {**os.environ, **BASE_ENV, **env_extra}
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


def fit(index: str, mode: str = "saved", train_end: float = 2000.0, lag: float | None = None, log=print,
        stop=None, reset: bool = False, harmonics: tuple = (), lock: bool = True) -> Path:
    if lag is None:
        lag = INDEX[index][1]
    wd, leg, mode = prepare(index, mode, train_end, lag, log, reset, harmonics, lock)
    harmonics = tuple(sorted(set(int(n) for n in harmonics)))
    tie = {}
    if harmonics and lock:                        # ltep = [k1, n1*k1, n2*k1, ..., k_last]: windings 2.. tied to 1
        tie = {"REFINE_LT_TIE": ",".join(f"{j}:{n}:1" for j, n in enumerate(harmonics, start=2))}
        log(f"harmonics locked to exact multiples of k1 (REFINE_LT_TIE={tie['REFINE_LT_TIE']})")
    (wd / "run.log").write_text("")
    meta = json.loads((wd / "meta.json").read_text())
    warn = ""
    if mode in ("refit", "relax"):
        log(f"{mode}: fitting {index} on {1880}-{train_end:g} ...")
        renv = (ATL_RELAX_ENV if family(index) == "atlantic" else RELAX_ENV) if mode == "relax" else {}
        run_lt(wd, dict(POLISH_ENV, **tie, **renv), log, stop)
        import time
        meta["fitted"] = dict(mode=mode, train_end=train_end, lag=lag, harmonics=list(harmonics), lock=lock,
                              when=time.strftime("%Y-%m-%d %H:%M"))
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
    run_lt(wd, dict(REFINE="FALSE", REFINE_MEEUS="FALSE", TEST_ONLY="TRUE"), log, stop)
    png = wd / f"{wd.name}_fit.png"
    sc = plot(wd, index, leg, train_end, lag, mode, png)
    if warn:
        q = json.loads((wd / "scores.json").read_text()); q["warn"] = warn
        (wd / "scores.json").write_text(json.dumps(q))
    val = f", to 2000 r {sc['VAL']:+.3f}" if "VAL" in sc else ""
    log(f"{index} (leg {leg}): train r {sc['TR']:+.3f}, holdout r {sc['HO']:+.3f}{val}"
        f"   [an lt.exe line 'CC a b' means a = train r, b = holdout r]")
    log(f"wrote {png}")
    return png


def load_legs(wd: Path, index: str, leg: int):
    """Data, model and forcing on the plotted time axis. Pacific: the plotted leg. Atlantic: raw data (leg 3) vs the
    HP-leg + LP-leg model sum, with the HP (leg 1) and LP (leg 2) pairs as extra panels."""
    a = np.loadtxt(wd / f"lte_results.{leg}.csv", delimiter=",")
    out = {"t": a[:, 0], "o": a[:, 2], "m": a[:, 1], "R": a[:, 3]}
    if family(index) == "atlantic":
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


def plot(wd: Path, index: str, leg: int, train_end: float, lag: float, mode: str, png: Path):
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    atl = family(index) == "atlantic"
    d = load_legs(wd, index, leg)
    t, m, o, R, oh, mh = d["t"] + lag / 12.0, d["m"], d["o"], d["R"], d["oh"], d["mh"]
    tr, ho = t < train_end + lag / 12.0, t >= train_end + lag / 12.0
    pairs = [("", o, m), ("HP_", oh, mh)] + ([("LP_", d["ol"], d["ml"])] if atl else [])
    s = {}
    for pre, oo, mm in pairs:
        s.update({pre + "TR": corr(oo[tr], mm[tr]), pre + "HO": corr(oo[ho], mm[ho])})
    if train_end < 2000.0:                        # validation window Train end .. 2000, free of the 2000+ data
        va = ho & (t < 2000.0 + lag / 12.0)
        for pre, oo, mm in pairs:
            s[pre + "VAL"] = corr(oo[va], mm[va])
    json.dump({k: round(v, 4) for k, v in s.items()}, open(wd / "scores.json", "w"))
    p = json.loads((wd / f"lt.exe.p.{leg}").read_text())
    panels = ([("monthly (model = HP leg + LP leg)", o, m, ""), ("low-pass > 5 yr (leg 2)", d.get("ol"), d.get("ml"), "LP_"),
               ("high-pass < 5 yr (leg 1)", oh, mh, "HP_")] if atl else
              [("monthly", o, m, ""), ("high-pass < 5 yr", oh, mh, "HP_")])
    fig, axs = plt.subplots(1 + len(panels), 1, figsize=(13, 8.6 if not atl else 11), sharex=True,
                            gridspec_kw={"height_ratios": [0.55] + [1] * len(panels), "hspace": 0.38})
    Rz = (R - R.mean()) / R.std()
    axs[0].plot(t, Rz, color=GRAY, lw=0.5)
    ftxt = ("shared forcing R(t): MEEUS_JA_AMO (~120-yr wandering staircase)" if atl
            else "shared forcing R(t): MEEUS_JA")
    axs[0].set_title(f"{ftxt} after the annual impulse (z-score)", loc="left", fontsize=10, color=TXT)
    for ax, (lab, oo, mm, pre) in zip(axs[1:], panels):
        ax.axhline(0, color="#d9d9d9", lw=0.8)
        ax.plot(t, oo, color=GRAY, lw=0.7, label="data")
        ax.plot(t, mm, color=BLUE, lw=0.9, label="model")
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
    lagtxt = f", lag {lag:g} mo" if lag else ""
    if atl:
        w = "; ".join(f"{nm} " + ", ".join(f"{x:.3f}" for x in json.loads((wd / f"lt.exe.p.{k}").read_text())["ltep"])
                      for k, nm in ((1, "HP"), (2, "LP")))
        head = f"Atlantic seed: MEEUS_JA_AMO (shared manifold); {how}{lagtxt}; windings {w}"
    else:
        head = (f"MEEUS_JA, 31 forcing constants; {how}{lagtxt}; "
                f"windings {', '.join(f'{x:.3f}' for x in p['ltep'])}")
    fig.suptitle(f"LTE model fit: {index}  ({head})", x=0.01, ha="left", fontsize=12, color=TXT)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.92 if not atl else 0.94, bottom=0.07 if not atl else 0.05)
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
    root.geometry("1360x900")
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

    labelled(bar2, "Harmonics of k1", "harmonics", ttk.Entry(bar2, textvariable=v_harm, width=8), (0, 4))
    ck = ttk.Checkbutton(bar2, text="Lock", variable=v_lock)
    ck.pack(side="left", padx=(6, 0))
    balloon.attach(ck, "lock")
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
        val = f"   to 2000 r {sc['VAL']:+.3f} (HP {sc['HP_VAL']:+.3f})" if "VAL" in sc else ""
        lp = f"  (LP {sc['LP_TR']:+.3f} / {sc['LP_HO']:+.3f})" if "LP_TR" in sc else ""
        warn = f"   WARNING: {sc['warn']}" if "warn" in sc else ""
        status.set(f"{png}   train r {sc['TR']:+.3f}  holdout r {sc['HO']:+.3f}  "
                   f"(HP {sc['HP_TR']:+.3f} / {sc['HP_HO']:+.3f}){lp}{val}{warn}")
        show()

    def start():
        try:
            end, lag = float(v_end.get()), float(v_lag.get())
            harm = tuple(int(x) for x in v_harm.get().replace(",", " ").split())
            if any(n < 2 for n in harm):
                raise ValueError
        except ValueError:
            status.set("Train end and lag must be numbers; harmonics a list of integers >= 2, e.g. 2 3.")
            return
        b_run.configure(state="disabled")
        b_stop.configure(state="normal")
        state["stop"] = threading.Event()
        status.set(f"running {v_idx.get()} ({MODE_LABEL[v_mode.get()]}) ...")
        logbox.delete("1.0", "end")

        def work():
            try:
                png = fit(v_idx.get(), v_mode.get(), end, lag, log, state["stop"], v_reset.get(), harm, v_lock.get())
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
    a = ap.parse_args()
    if a.help_topics:
        print(help_text_all())
        for k in INDEX:
            print("\n" + index_note(k))
    elif a.index:
        print(fit(a.index, a.mode, a.train_end, a.lag, reset=a.reset, harmonics=tuple(a.harmonics), lock=not a.free_harmonics))
    else:
        gui()


if __name__ == "__main__":
    main()
