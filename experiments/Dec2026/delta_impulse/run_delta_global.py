#!/usr/bin/env python3
"""Global random-descent search with the impulse held fixed (LOCK_IMPULSE=TRUE), from the benchmark parameters:
REF (benchmark 2-month impulse) vs DELTA_May (pure 1-month delta, asym rescaled to the same summed weight).
Same budget for both: TIMEOUT seconds per run, SEEDS seeds, 1 processor, then TEST_ONLY.
    TIMEOUT=600 python3 run_delta_global.py     -> delta_global.json"""
import concurrent.futures, json, os, shutil, subprocess
from pathlib import Path
from run_delta_impulse import BM, ENSO_OPT, RUNS, MODELS, taps, score

HERE = Path(__file__).resolve().parent
TIMEOUT = os.environ.get("TIMEOUT", "600")
SEEDS = (1, 2, 3)


def run(model, name, delB, asym, seed):
    d = RUNS / f"{model}_{name}_global_s{seed}"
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
    env.update({"NUMBER_OF_PROCESSORS": "1", "LOCK_IMPULSE": "TRUE", "SEED": str(seed), "REFINE": "FALSE",
                "TEST_ONLY": "FALSE", "TIMEOUT": TIMEOUT})
    log = open(d / "run.log", "a")
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env, stdout=log, stdin=subprocess.DEVNULL,
                   stderr=subprocess.STDOUT, check=True, timeout=int(TIMEOUT) + 600)
    env.update({"TEST_ONLY": "TRUE", "TIMEOUT": "0"})
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env, stdout=log, stdin=subprocess.DEVNULL,
                   stderr=subprocess.STDOUT, check=True, timeout=600)
    q = json.loads((d / "lt.exe.p").read_text())
    assert abs(q["delB"] - delB) < 1e-9 and abs(q["asym"] - asym) < 1e-9, "impulse moved during search"
    return model, name, seed, score(d)


if __name__ == "__main__":
    jobs = []
    for m in MODELS:
        p, pw, tp = taps(m)
        jobs += [(m, "REF", p["delB"], p["asym"], s) for s in SEEDS]
        jobs += [(m, "DELTA_May", 4 / 12.0 - 0.5 + 1.0, p["asym"] * sum(tp.values()), s) for s in SEEDS]
    res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        for f in concurrent.futures.as_completed([ex.submit(run, *j) for j in jobs]):
            m, n, s, sc = f.result()
            res.setdefault(m, {}).setdefault(n, {})[f"seed{s}"] = sc
            print(f"{m:20s} {n:10s} seed {s}  {sc}", flush=True)
    json.dump({"timeout_s": int(TIMEOUT), "results": res}, open(HERE / "delta_global.json", "w"), indent=1)
