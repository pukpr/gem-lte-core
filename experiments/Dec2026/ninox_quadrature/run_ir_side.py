#!/usr/bin/env python3
"""IR_SIDE test (0 symmetric, +1 El Nino side only, -1 La Nina side only) on the 4-leg NINOx fit."""
import concurrent.futures, json
import numpy as np
from run_ninox_quadrature import run_case, LEGS_4, OUT

SH = (2, 0, -1, -2)
ALL = [
    ("IS4_IR12_S0",  LEGS_4, 12, (0, 0, 0, 0), 0),
    ("IS4_IR12_Sp",  LEGS_4, 12, (0, 0, 0, 0), 1),
    ("IS4_IR12_Sm",  LEGS_4, 12, (0, 0, 0, 0), -1),
    ("IS4_SH6_S0",   LEGS_4, 6, SH, 0),
    ("IS4_SH6_Sp",   LEGS_4, 6, SH, 1),
    ("IS4_SH6_Sm",   LEGS_4, 6, SH, -1),
    ("IS4_SH12_Sp",  LEGS_4, 12, SH, 1),
    ("IS4_SH12_Sm",  LEGS_4, 12, SH, -1),
]
specs = [s for s in ALL if s[0] in ("IS4_SH6_Sp", "IS4_SH6_Sm")]
runs = []
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    for s, r in zip(specs, ex.map(run_case, specs)):
        r["ir_side"] = s[4]
        runs.append(r)
        L = r["legs"].values()
        print(f"{r['tag']:<13s} IR_LAG={r['ir_lag']:2d} side={s[4]:+d} shifts={r['shifts']} | "
              f"MeanTR={np.mean([v['TR'] for v in L]):+.3f} HO={np.mean([v['HO'] for v in L]):+.3f} "
              f"HP_TR={np.mean([v['HP_TR'] for v in L]):+.3f} HP_HO={np.mean([v['HP_HO'] for v in L]):+.3f}", flush=True)
        for k, v in r["legs"].items():
            print(f"    {k:<8s} IR={v['IR']:+.3f} TR={v['TR']:+.3f} HO={v['HO']:+.3f} HP_HO={v['HP_HO']:+.3f}", flush=True)
(OUT / "ir_side_results_shifted.json").write_text(json.dumps(runs, indent=2))
