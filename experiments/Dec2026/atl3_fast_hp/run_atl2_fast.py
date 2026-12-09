#!/usr/bin/env python3
"""2-leg Atlantic fast-variability co-fit (AMO + TNA, no TSA) on shared MEEUS_MAIN + stacked chart."""
import concurrent.futures, json
from pathlib import Path
import numpy as np
import run_ninox_quadrature as R
import run_atl3_fast as A

OUT = Path(__file__).resolve().parent
R.OUT = OUT / "runs2"
R.OUT.mkdir(exist_ok=True)
(R.OUT / "dlod3.dat").exists() or (R.OUT / "dlod3.dat").symlink_to(R.EXP / "Dec2026/dlod3.dat")

raw = A.SRC[:2]
hpl = A.make_hp_legs()[:2]
SH = (6, 5)
specs = [
    ("A2_HPFIT_SHIFT_IR6", hpl, 6, SH),
    ("A2_HPFIT_SHIFT_IR12", hpl, 12, SH),
    ("A2_HPFIT_SHIFT_IR3", hpl, 3, SH),
    ("A2_RAW_SHIFT_IR12", raw, 12, SH),
]
runs = []
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    for r in ex.map(R.run_case, specs):
        runs.append(r)
        L = r["legs"].values()
        print(f"{r['tag']:<20s} IR_LAG={r['ir_lag']:2d} | MeanTR={np.mean([v['TR'] for v in L]):+.3f} "
              f"HO={np.mean([v['HO'] for v in L]):+.3f} HP_TR={np.mean([v['HP_TR'] for v in L]):+.3f} "
              f"HP_HO={np.mean([v['HP_HO'] for v in L]):+.3f}", flush=True)
        for k, v in r["legs"].items():
            print(f"    {k} IR={v['IR']:+.3f} TR={v['TR']:+.3f} HO={v['HO']:+.3f} Full={v['Full']:+.3f} | "
                  f"{v['seas_HP']}", flush=True)
(OUT / "atl2_fast_results.json").write_text(json.dumps(runs, indent=2))
