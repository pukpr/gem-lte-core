#!/usr/bin/env python3
"""
IR / Lag / Quadrature Analysis of NINO3.4 with respect to:
  Part A (4-Leg NINOx): NINO4, NINO3.4, NINO3, NINO1+2
  Part B (7-Leg NINOx + EMI + Darwin/Tahiti Dipole):
      NINO4, NINO3.4, NINO3, NINO1+2, EMI, Darwin, Tahiti

Tests IR_LAG = 12 vs 6 vs 3 (zero-shift) and explicit East-to-West lag shifts
on the shared MEEUS_MAIN manifold (NM=1, H=[7], besk=0, F9=-1, TREND=TRUE,
REFINE_MEEUS=TRUE, REFINE_HOMOTOPY=TRUE, lam=0.05, Train 1882-2000 -> HO 2000-2022).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/ninox_quadrature"
ENSO_OPT = EXP / "Feb2026/enso_opt"
MAIN_SRC = EXP / "Dec2026/pac4_meeus_main_ir/P4_ZS_NM2"
IP9 = EXP / "Dec2026/indopac9_meeus_main/IP9_NM1_H7_REF"

LEGS_4 = [
    ("NINO4",   IP9 / "nino4_1882.dat",  "nino4_1882.dat"),
    ("NINO3.4", IP9 / "nino34_1882.dat", "nino34_1882.dat"),
    ("NINO3",   IP9 / "nino3_1882.dat",  "nino3_1882.dat"),
    ("NINO1+2", IP9 / "nino12_1882.dat", "nino12_1882.dat"),
]

LEGS_7 = LEGS_4 + [
    ("EMI",     EXP / "Dec2026/data/emi.dat", "emi.dat"),
    ("Darwin",  IP9 / "darwin.dat",           "darwin.dat"),
    ("Tahiti",  IP9 / "tahiti.dat",           "tahiti.dat"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def hp(x, k=60):
    sm = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]
    return x - sm


def write_shifted_dat(src_path, dst_path, lag_mo):
    """
    Align a leg whose response occurs at t + lag_mo/12 to zero-lag F(t):
      y_new(t) = y_orig(t + lag_mo/12)
      - lag_mo > 0: leg LAGS F(t) (e.g. NINO4, EMI) -> shift series backwards by lag_mo
      - lag_mo < 0: leg LEADS F(t) (e.g. NINO1+2)   -> shift series forwards by |lag_mo|
    """
    a = np.loadtxt(src_path)
    # Trim to >= 1882.0 and <= 2023.0 for uniform overlap across legs
    m = (a[:, 0] >= 1881.99) & (a[:, 0] <= 2023.01)
    a = a[m]
    if lag_mo == 0:
        np.savetxt(dst_path, a, fmt="%.6f\t%.6f")
        return
    t, y = a[:, 0], a[:, 1]
    if lag_mo > 0:
        t_new, y_new = t[:-lag_mo], y[lag_mo:]
    else:
        k = -lag_mo
        t_new, y_new = t[k:], y[:-k]
    np.savetxt(dst_path, np.column_stack([t_new, y_new]), fmt="%.6f\t%.6f")


def run_case(spec):
    tag, leg_defs, ir_lag, shifts = spec[:4]
    ir_side = spec[4] if len(spec) > 4 else 0
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)

    k1_seed = 2.59519823679609
    base_p = json.loads((MAIN_SRC / "lt.exe.p").read_text())
    base_p["ltep"] = [k1_seed]
    base_p["harm"] = [7.0]
    base_p["besk"] = 0.0
    base_p["impA"] = 0.0
    base_p["impB"] = 0.0
    base_p["IR"] = 0.0
    (wd / "lt.exe.p").write_text(json.dumps(base_p, indent=2) + "\n")

    for i, ((lname, src_p, dst_name), sh) in enumerate(zip(leg_defs, shifts), start=1):
        write_shifted_dat(src_p.resolve(), wd / dst_name, sh)
        (wd / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {dst_name}\n")
        pl = json.loads((MAIN_SRC / "lt.exe.p.1").read_text())
        pl["ltep"] = [k1_seed]
        pl["harm"] = [7.0]
        pl["besk"] = 0.0
        pl["impA"] = 0.0
        pl["impB"] = 0.0
        pl["IR"] = 0.0
        (wd / f"lt.exe.p.{i}").write_text(json.dumps(pl, indent=2) + "\n")

    resp_lines = []
    for line in (MAIN_SRC / "lt.exe.resp").read_text().splitlines():
        key = line.split()[0] if line.strip() else ""
        if key == "LEGS":
            resp_lines.append(f"LEGS                           {len(leg_defs)}")
        elif key == "NM":
            resp_lines.append("NM                             1")
        elif key == "TREND":
            resp_lines.append("TREND                          TRUE")
        elif key == "IR_SIDE":
            resp_lines.append(f"IR_SIDE                        {ir_side}")
            resp_lines.append(f"IR_LAG                         {ir_lag}")
        else:
            resp_lines.append(line)
    (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE",
        "TRAIN_START": "1882.0",
        "TRAIN_END": "2000.0",
        "NUMBER_OF_PROCESSORS": str(min(4, len(leg_defs))),
        "TIMEOUT": "0",
        "REFINE": "TRUE",
        "TEST_ONLY": "FALSE",
        "REFINE_MEEUS": "TRUE",
        "REFINE_HOMOTOPY": "TRUE",
        "REFINE_MEEUS_LAM": "0.05",
        "REFINE_MEEUS_STEP": "0.15",
        "REFINE_LEG_STEP": "0.15",
        "REFINE_ROUNDS": "3",
        "REFINE_ITERS": "6",
        "REFINE_HARM_SCREEN": "FALSE",
        "REFINE_PER_LEG": "TRUE",
    })
    res = subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                         capture_output=True, text=True, check=True, timeout=300)
    (wd / "run.log").write_text(res.stdout + "\n" + res.stderr)

    env["REFINE"] = "FALSE"
    env["TEST_ONLY"] = "TRUE"
    env["REFINE_MEEUS"] = "FALSE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=300)

    legs_out = {}
    for i, ((lname, _, _), sh) in enumerate(zip(leg_defs, shifts), start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        t_true = t + sh / 12.0
        tr, ho = t_true < 2000.0, t_true >= 2000.0
        oh, mh = hp(o), hp(m)
        pl = json.loads((wd / f"lt.exe.p.{i}").read_text())

        mos = np.round((t_true % 1.0) * 12).astype(int) % 12
        seas = {}
        for sname, mset in [("DJF", (11, 0, 1)), ("MAM", (2, 3, 4)), ("JJA", (5, 6, 7)), ("SON", (8, 9, 10))]:
            sm = np.isin(mos, mset)
            seas[sname] = round(corr(oh[sm], mh[sm]), 3)

        legs_out[lname] = {
            "shift_mo": sh,
            "k1": round(float(pl["ltep"][0]), 4),
            "IR": round(float(pl.get("IR", 0.0)), 4),
            "TR": round(corr(o[tr], m[tr]), 4),
            "HO": round(corr(o[ho], m[ho]), 4),
            "Full": round(corr(o, m), 4),
            "HP_TR": round(corr(oh[tr], mh[tr]), 4),
            "HP_HO": round(corr(oh[ho], mh[ho]), 4),
            "HP_Full": round(corr(oh, mh), 4),
            "seas_HP": seas,
        }

    return {"tag": tag, "n_legs": len(leg_defs), "ir_lag": ir_lag, "shifts": list(shifts), "legs": legs_out}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(EXP / "Dec2026/dlod3.dat")
    specs = [
        # Part A: 4-Leg NINOx (NINO4, NINO3.4, NINO3, NINO1+2)
        ("NX4_LAG0_IR12",        LEGS_4, 12, (0, 0, 0, 0)),
        ("NX4_LAG0_IR6",         LEGS_4,  6, (0, 0, 0, 0)),
        ("NX4_LAG0_IR3",         LEGS_4,  3, (0, 0, 0, 0)),
        ("NX4_SHIFT_W1_E1_IR6",  LEGS_4,  6, (1, 0, 0, -1)),
        ("NX4_SHIFT_W2_E2_IR6",  LEGS_4,  6, (2, 0, -1, -2)),
        # Part B: 7-Leg NINOx + EMI + Darwin + Tahiti
        ("NX7_LAG0_IR12",        LEGS_7, 12, (0, 0, 0, 0, 0, 0, 0)),
        ("NX7_LAG0_IR6",         LEGS_7,  6, (0, 0, 0, 0, 0, 0, 0)),
        ("NX7_LAG0_IR3",         LEGS_7,  3, (0, 0, 0, 0, 0, 0, 0)),
    ]

    print("=== NINOX & PACIFIC DIPOLE IR / LAG / QUADRATURE SUITE ===", flush=True)
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_case, specs):
            runs.append(r)
            trs = np.mean([v["TR"] for v in r["legs"].values()])
            hos = np.mean([v["HO"] for v in r["legs"].values()])
            htrs = np.mean([v["HP_TR"] for v in r["legs"].values()])
            hhos = np.mean([v["HP_HO"] for v in r["legs"].values()])
            print(f"\n  {r['tag']:<22s} (IR_LAG={r['ir_lag']:2d}, shifts={r['shifts']}) | "
                  f"Mean Raw TR={trs:+.3f} HO={hos:+.3f} | Mean HP TR={htrs:+.3f} HO={hhos:+.3f}", flush=True)
            for k, v in r["legs"].items():
                print(f"    {k:<8s} [sh={v['shift_mo']:+2d}m IR={v['IR']:+.3f}] | "
                      f"Raw TR={v['TR']:+.3f} HO={v['HO']:+.3f} | "
                      f"HP TR={v['HP_TR']:+.3f} HO={v['HP_HO']:+.3f} Full={v['HP_Full']:+.3f} | "
                      f"Seas={v['seas_HP']}", flush=True)

    (OUT / "ninox_quadrature_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    print(f"\nSaved {OUT / 'ninox_quadrature_results.json'}")


if __name__ == "__main__":
    main()
