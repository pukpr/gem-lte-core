#!/usr/bin/env python3
"""Pure annual delta impulse vs the benchmark |sin|^pow impulse, NINO3.4 MEEUS fits (enso_meeus_r3/BM_N34_MEEUS_*).

On the monthly grid the benchmark impulse asym*|sin(pi (t - delB))|^pow is already strictly annual, but it touches
TWO months a year (MAIN: 0.090 at t mod 1 = 4/12, 0.0185 at 5/12, times asym).  A pure delta puts all of it on one
month: delB is moved onto that month's grid point (t - delB = 1/2 there; the neighbours are < 1e-5 of the peak),
and asym is rescaled so the single tap carries the old taps' total weight.  delB and asym are not refined by the
local refine, so the delta stays a delta.

Cases per model:  REF (benchmark impulse), DELTA_<month> for the two months the benchmark impulse touches.
Arms: fixed = TEST_ONLY on the benchmark parameters; refit = benchmark refine settings, then TEST_ONLY.
Train 1882-2000, holdout 2000-2022.5 (as the benchmark).
    python3 run_delta_impulse.py     -> delta_impulse.json"""
import concurrent.futures, json, os, re, shutil, subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BM = HERE.parent / "enso_meeus_r3"
ENSO_OPT = HERE.parent.parent / "Feb2026/enso_opt"
MODELS = ["BM_N34_MEEUS_MAIN", "BM_N34_MEEUS_R3"]
RUNS = HERE / "runs"
RUNS.mkdir(exist_ok=True)
(RUNS / "dlod3.dat").is_symlink() or (RUNS / "dlod3.dat").symlink_to(HERE.parent / "dlod3.dat")
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def corr(a, b):
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def score(d):
    a = np.loadtxt(d / "lte_results.csv", delimiter=",")
    t, m, o = a[:, 0], a[:, 1], a[:, 2]
    tr, ho = (t >= 1882.0) & (t < 2000.0), (t >= 2000.0) & (t <= 2022.5)
    return {"TR": corr(m[tr], o[tr]), "HO": corr(m[ho], o[ho])}


def taps(model):
    """benchmark impulse weights on the monthly grid (per unit asym), by month index"""
    p = json.loads((BM / model / "lt.exe.p").read_text())
    pw = float(re.search(r"IMPULSE_SIN_POW\s+(\S+)", (BM / model / "lt.exe.resp").read_text()).group(1))
    t = 1882.0 + np.arange(12) / 12.0
    w = np.abs(np.sin(np.pi * (t - p["delB"]))) ** pw
    return p, pw, {int(j): float(w[j]) for j in np.argsort(w)[::-1][:2]}


def case(model, name, delB, asym, refit, prepared=None):
    d = prepared or RUNS / f"{model}_{name}_{'refit' if refit else 'fixed'}"
    if prepared is None:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        (d / "lt.exe").symlink_to(ENSO_OPT)
        for f in ("lt.exe.resp", "lt.exe.p", "nino34_1882.dat", "dlod_ref.dat"):
            shutil.copy2(BM / model / f, d / f)
    p = json.loads((d / "lt.exe.p").read_text())
    p["delB"], p["asym"] = delB, asym
    (d / "lt.exe.p").write_text(json.dumps(p, indent=1))
    env = os.environ.copy()
    env.update({"NUMBER_OF_PROCESSORS": "1"})
    log = open(d / "run.log", "a")
    if refit:
        env.update({"REFINE": "TRUE", "REFINE_ROUNDS": "6", "REFINE_ITERS": "12", "REFINE_LAM": "0.02",
                    "REFINE_ANCHOR_SEED": "FALSE", "REFINE_HARM_SCREEN": "FALSE", "TEST_ONLY": "FALSE", "TIMEOUT": "35"})
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=900)
    env.update({"REFINE": "FALSE", "TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env, stdout=log,
                   stderr=subprocess.STDOUT, check=True, timeout=600)
    q = json.loads((d / "lt.exe.p").read_text())
    assert abs(q["delB"] - delB) < 1e-9 and abs(q["asym"] - asym) < 1e-9, "impulse moved during refine"
    return model, name, refit, score(d)


if __name__ == "__main__":
    jobs, meta = [], {}
    for m in MODELS:
        p, pw, tp = taps(m)
        tot = sum(tp.values())
        meta[m] = {"pow": pw, "delB": p["delB"], "asym": p["asym"],
                   "taps_per_unit_asym": {MONTHS[j]: round(v, 5) for j, v in tp.items()}}
        cases = [("REF", p["delB"], p["asym"])]
        for j in tp:                                   # delta on month j: t - delB = 1/2 at t = j/12
            cases.append((f"DELTA_{MONTHS[j]}", (j / 12.0 - 0.5) % 1.0, p["asym"] * tot))
        meta[m]["cases"] = {c[0]: {"delB": c[1], "asym": c[2]} for c in cases}
        jobs += [(m, *c, r) for c in cases for r in (False, True)]
    print(json.dumps(meta, indent=1), flush=True)
    res = {m: {} for m in MODELS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        for f in concurrent.futures.as_completed([ex.submit(case, *j) for j in jobs]):
            m, n, r, s = f.result()
            res[m].setdefault(n, {})["refit" if r else "fixed"] = s
            print(f"{m:20s} {n:10s} {'refit' if r else 'fixed'}  {s}", flush=True)
    json.dump({"meta": meta, "results": res}, open(HERE / "delta_impulse.json", "w"), indent=1)
