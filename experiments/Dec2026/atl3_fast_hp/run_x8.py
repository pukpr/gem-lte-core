#!/usr/bin/env python3
"""
8-leg cross-basin co-fit on ONE shared MEEUS_MAIN manifold (NM=1, H=[7], besk=0):
  Pacific (raw):  NINO4 (+2), NINO3.4 (0), NINO3 (-1), NINO1+2 (-2)
  Indian  (HP):   IODE (+6), IODW (+2)       [60-mo high-passed, <5 yr]
  Atlantic (HP):  AMO (+6), TNA (+5)         [60-mo high-passed, <5 yr]
Variants: Indian raw vs HP, IR_LAG 6 vs 12. Train 1882-2000, blind HO 2000-2022.
"""
import concurrent.futures, json
from pathlib import Path
import numpy as np
import run_ninox_quadrature as R
import run_atl3_fast as A

OUT = Path(__file__).resolve().parent
R.OUT = OUT / "runs_x8"
R.OUT.mkdir(exist_ok=True)
(R.OUT / "dlod3.dat").exists() or (R.OUT / "dlod3.dat").symlink_to(R.EXP / "Dec2026/dlod3.dat")
HD = OUT / "hpdata_x"
HD.mkdir(exist_ok=True)

IND = [("IODE", R.EXP / "Dec2026/data/iode.dat", "iode.dat"),
       ("IODW", R.EXP / "Dec2026/data/iodw.dat", "iodw.dat")]


def hp_legs(legs):
    out = []
    for n, p, f in legs:
        a = np.loadtxt(p.resolve())
        a = a[(a[:, 0] >= 1881.99) & (a[:, 0] <= 2023.01)]
        a[:, 1] = R.hp(a[:, 1])
        q = HD / f
        np.savetxt(q, a, fmt="%.6f\t%.6f")
        out.append((n, q, f))
    return out


def main():
    pac = R.LEGS_4
    atl_hp = hp_legs(A.SRC[:2])
    ind_hp = hp_legs(IND)
    sh = (2, 0, -1, -2) + (6, 2) + (6, 5)
    specs = [
        ("X8_HP_IR6", pac + ind_hp + atl_hp, 6, sh),
        ("X8_INDRAW_IR6", pac + IND + atl_hp, 6, sh),
        ("X8_HP_IR12", pac + ind_hp + atl_hp, 12, sh),
    ]
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for r in ex.map(R.run_case, specs):
            runs.append(r)
            print(f"\n{r['tag']} IR_LAG={r['ir_lag']} shifts={r['shifts']}", flush=True)
            for k, v in r["legs"].items():
                print(f"    {k:<8s} IR={v['IR']:+.3f} TR={v['TR']:+.3f} HO={v['HO']:+.3f} Full={v['Full']:+.3f} | "
                      f"HP TR={v['HP_TR']:+.3f} HO={v['HP_HO']:+.3f} | {v['seas_HP']}", flush=True)
            L = list(r["legs"].values())
            print(f"    MEAN8 HP_TR={np.mean([v['HP_TR'] for v in L]):+.3f} HP_HO={np.mean([v['HP_HO'] for v in L]):+.3f} "
                  f"HO={np.mean([v['HO'] for v in L]):+.3f}", flush=True)
    (OUT / "x8_results.json").write_text(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()
