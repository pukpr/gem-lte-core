#!/usr/bin/env python3
"""Continuation from the benchmark 2-month impulse to a pure 1-month delta, refitting at every step.
delB is moved in N steps from the benchmark value onto the dominant month's grid point (May, t mod 1 = 4/12), so
the second tap (June) fades to 0; asym is rescaled at each step to keep the summed tap weight.  Each step starts
from the previous step's refined parameters (benchmark refine settings), then TEST_ONLY.
    python3 run_delta_homotopy.py      -> delta_homotopy.json"""
import concurrent.futures, json, re, shutil
from pathlib import Path
import numpy as np
from run_delta_impulse import BM, RUNS, case, score
import run_delta_impulse as rdi

HERE = Path(__file__).resolve().parent
MODELS = ["BM_N34_MEEUS_MAIN", "BM_N34_MEEUS_R3"]
NSTEP = 8


def chain(model):
    p0 = json.loads((BM / model / "lt.exe.p").read_text())
    pw = float(re.search(r"IMPULSE_SIN_POW\s+(\S+)", (BM / model / "lt.exe.resp").read_text()).group(1))
    t = 1882.0 + np.arange(12) / 12.0
    tot = lambda dB: float((np.abs(np.sin(np.pi * (t - dB))) ** pw).sum())
    target = 4 / 12.0 - 0.5 + 1.0                                     # May grid point
    tot0, rows = tot(p0["delB"]), []
    src = BM / model
    for k in range(NSTEP + 1):
        dB = p0["delB"] + (target - p0["delB"]) * k / NSTEP
        asym = p0["asym"] * tot0 / tot(dB)
        w = np.abs(np.sin(np.pi * (t - dB))) ** pw * asym
        name = f"HOM{k}"
        _, _, _, s = case_from(model, src, name, dB, asym)
        rows.append({"step": k, "delB": dB, "asym": asym, "May": float(w[4]), "Jun": float(w[5]), **s})
        print(model, rows[-1], flush=True)
        src = RUNS / f"{model}_{name}_refit"                         # next step starts here
    return model, rows


def case_from(model, src, name, delB, asym):
    """rdi.case, but copying the starting parameters from src (previous step) instead of the benchmark"""
    d = RUNS / f"{model}_{name}_refit"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()
    (d / "lt.exe").symlink_to(rdi.ENSO_OPT)
    for f in ("lt.exe.resp", "nino34_1882.dat", "dlod_ref.dat"):
        shutil.copy2(BM / model / f, d / f)
    shutil.copy2(src / "lt.exe.p", d / "lt.exe.p")
    return case(model, name, delB, asym, True, prepared=d)


if __name__ == "__main__":
    out = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for f in concurrent.futures.as_completed([ex.submit(chain, m) for m in MODELS]):
            m, rows = f.result()
            out[m] = rows
    json.dump(out, open(HERE / "delta_homotopy.json", "w"), indent=1)
