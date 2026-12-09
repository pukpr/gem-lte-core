#!/usr/bin/env python3
"""
3-Leg Atlantic FAST-variability co-fit (AMO + TNA + TSA) using the same approach as IODE/IODW:
shared MEEUS_MAIN manifold, NM=1, H=[7], besk=0, ma=0 (no ocean-memory integrator), F9=-1 monthly,
IR_LAG 12 vs 6, optional ENSO-lag alignment (AMO +6, TNA +5, TSA 0 mo), and
high-pass (<5 yr) skill metrics. Also trains directly on 60-mo high-passed series ("HPFIT").
Train 1882-2000 -> blind 2000-2022.
"""
import concurrent.futures, json
from pathlib import Path
import numpy as np
import run_ninox_quadrature as R

EXP = R.EXP
OUT = Path(__file__).resolve().parent
R.OUT = OUT / "runs"
R.OUT.mkdir(exist_ok=True)
D = OUT / "hpdata"
D.mkdir(exist_ok=True)

SRC = [("AMO", EXP / "Dec2026/data/amo.dat", "amo.dat"),
       ("TNA", EXP / "Dec2026/data/tna.dat", "tna.dat"),
       ("TSA", EXP / "Feb2026/tsa/tsa.dat", "tsa.dat")]


def make_hp_legs():
    out = []
    for n, p, f in SRC:
        a = np.loadtxt(p.resolve())
        a = a[(a[:, 0] >= 1881.99) & (a[:, 0] <= 2023.01)]
        a[:, 1] = R.hp(a[:, 1])
        q = D / f
        np.savetxt(q, a, fmt="%.6f\t%.6f")
        out.append((n, q, f))
    return out


def main():
    (R.OUT / "dlod3.dat").exists() or (R.OUT / "dlod3.dat").symlink_to(EXP / "Dec2026/dlod3.dat")
    hpl = make_hp_legs()
    SH = (6, 5, 0)
    specs = [
        ("A3_LAG0_IR12", SRC, 12, (0, 0, 0)),
        ("A3_LAG0_IR6", SRC, 6, (0, 0, 0)),
        ("A3_SHIFT_IR6", SRC, 6, SH),
        ("A3_SHIFT_IR12", SRC, 12, SH),
        ("A3_HPFIT_LAG0_IR6", hpl, 6, (0, 0, 0)),
        ("A3_HPFIT_SHIFT_IR6", hpl, 6, SH),
    ]
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for r in ex.map(R.run_case, specs):
            runs.append(r)
            L = r["legs"].values()
            print(f"{r['tag']:<20s} IR_LAG={r['ir_lag']:2d} shifts={r['shifts']} | "
                  f"MeanTR={np.mean([v['TR'] for v in L]):+.3f} HO={np.mean([v['HO'] for v in L]):+.3f} "
                  f"HP_TR={np.mean([v['HP_TR'] for v in L]):+.3f} HP_HO={np.mean([v['HP_HO'] for v in L]):+.3f}", flush=True)
            for k, v in r["legs"].items():
                print(f"    {k:<4s} IR={v['IR']:+.3f} TR={v['TR']:+.3f} HO={v['HO']:+.3f} | HP TR={v['HP_TR']:+.3f} "
                      f"HO={v['HP_HO']:+.3f} Full={v['HP_Full']:+.3f} | {v['seas_HP']}", flush=True)
    (OUT / "atl3_fast_results.json").write_text(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()
