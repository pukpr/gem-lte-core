#!/usr/bin/env python3
"""IR_SIDE test (0, -1 La Nina side, +1 El Nino side) on the 2-leg AMO+TNA high-pass fit, IR_LAG 6 and 12."""
import concurrent.futures, json
from pathlib import Path
import numpy as np
import run_ninox_quadrature as R
import run_atl3_fast as A

OUT = Path(__file__).resolve().parent
R.OUT = OUT / "runs3"
R.OUT.mkdir(exist_ok=True)
(R.OUT / "dlod3.dat").exists() or (R.OUT / "dlod3.dat").symlink_to(R.EXP / "Dec2026/dlod3.dat")
hpl = A.make_hp_legs()[:2]
SH = (6, 5)
specs = [(f"A2S_IR{lag}_S{'p' if s > 0 else 'm' if s < 0 else '0'}", hpl, lag, SH, s)
         for lag in (6, 12) for s in (0, -1, 1)]
runs = []
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    for s, r in zip(specs, ex.map(R.run_case, specs)):
        r["ir_side"] = s[4]
        runs.append(r)
        L = r["legs"].values()
        print(f"{r['tag']:<14s} IR_LAG={r['ir_lag']:2d} side={s[4]:+d} | MeanTR={np.mean([v['TR'] for v in L]):+.3f} "
              f"HO={np.mean([v['HO'] for v in L]):+.3f} Full={np.mean([v['Full'] for v in L]):+.3f}", flush=True)
        for k, v in r["legs"].items():
            print(f"    {k} IR={v['IR']:+.3f} TR={v['TR']:+.3f} HO={v['HO']:+.3f} Full={v['Full']:+.3f}", flush=True)
(OUT / "atl2_ir_side_results.json").write_text(json.dumps(runs, indent=2))
