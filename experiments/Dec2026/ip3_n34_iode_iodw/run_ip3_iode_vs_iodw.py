#!/usr/bin/env python3
"""
3-Leg Co-Fit (NINO3.4 + IODE + IODW): Why IODW Fits Rapid Excursions Much Better Than IODE
==========================================================================================
Diagnoses and resolves the IODW vs IODE rapid-excursion gap on 1882-2000 Train -> 2000-2022 HO:
  1. IP3_LAG0_IR12   : Standard zero-lag 3-leg (NM=1, H=[7], IR_LAG=12, REFINE_MEEUS=TRUE)
  2. IP3_LAG0_IR6    : Zero-lag 3-leg with IR_LAG=6 (native 6-mo quadrature feedback)
  3. IP3_SHIFT_E6_W2 : Lag-aligned 3-leg (IODE shifted -6 mo to align its +6 mo ENSO peak;
                       IODW shifted -2 mo; IR_LAG=6) so IODE's 90-deg quadrature response
                       is tested directly on the shared MEEUS_MAIN manifold!
Reports full-monthly TR/HO, high-pass (<5 yr) rapid-excursion TR/HO, and seasonal (DJF/MAM/JJA/SON) skill.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/ip3_n34_iode_iodw"
ENSO_OPT = EXP / "Feb2026/enso_opt"
MAIN_SRC = EXP / "Dec2026/pac4_meeus_main_ir/P4_ZS_NM2"

LEG_SRCS = [
    ("NINO3.4", MAIN_SRC / "nino34_1882.dat", "nino34_1882.dat"),
    ("IODE",    EXP / "Dec2026/data/iode.dat", "iode.dat"),
    ("IODW",    EXP / "Dec2026/data/iodw.dat", "iodw.dat"),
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
    """If lag_mo > 0, shift series backwards by lag_mo months: y_new(t) = y(t + lag_mo/12)
    so that a leg lagging ENSO by +lag_mo aligns in-phase with zero-lag F(t)."""
    a = np.loadtxt(src_path)
    if lag_mo == 0:
        shutil.copy2(src_path, dst_path)
        return
    t, y = a[:, 0], a[:, 1]
    t_new = t[:-lag_mo]
    y_new = y[lag_mo:]
    np.savetxt(dst_path, np.column_stack([t_new, y_new]), fmt="%.6f\t%.6f")


def run_case(spec):
    tag, ir_lag, shifts = spec  # shifts = (s_n34, s_iode, s_iodw) in months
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

    for i, ((lname, src_p, dst_name), sh) in enumerate(zip(LEG_SRCS, shifts), start=1):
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
            resp_lines.append("LEGS                           3")
        elif key == "NM":
            resp_lines.append("NM                             1")
        elif key == "TREND":
            resp_lines.append("TREND                          TRUE")
        elif key == "IR_SIDE":
            resp_lines.append("IR_SIDE                        0")
            resp_lines.append(f"IR_LAG                         {ir_lag}")
        else:
            resp_lines.append(line)
    (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE",
        "TRAIN_START": "1882.0",
        "TRAIN_END": "2000.0",
        "NUMBER_OF_PROCESSORS": "3",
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
                         capture_output=True, text=True, check=True, timeout=240)
    (wd / "run.log").write_text(res.stdout + "\n" + res.stderr)

    env["REFINE"] = "FALSE"
    env["TEST_ONLY"] = "TRUE"
    env["REFINE_MEEUS"] = "FALSE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    legs_out = {}
    for i, ((lname, _, _), sh) in enumerate(zip(LEG_SRCS, shifts), start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        # Shift timestamp back by +sh/12 so dates reflect true calendar month of obs!
        t_true = t + sh / 12.0
        tr, ho = t_true < 2000.0, t_true >= 2000.0
        oh, mh = hp(o), hp(m)
        pl = json.loads((wd / f"lt.exe.p.{i}").read_text())

        # Seasonal high-pass correlation over full span (DJF, MAM, JJA, SON)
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

    return {"tag": tag, "ir_lag": ir_lag, "shifts": list(shifts), "legs": legs_out}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(EXP / "Dec2026/dlod3.dat")

    specs = [
        ("IP3_LAG0_IR12",   12, (0, 0, 0)),
        ("IP3_LAG0_IR6",     6, (0, 0, 0)),
        ("IP3_SHIFT_E6_W2",  6, (0, 6, 2)),
        ("IP3_SHIFT_E5_W2", 12, (0, 5, 2)),
    ]
    print("=== 3-LEG NINO3.4 + IODE + IODW: RAPID-EXCURSION (HP <5 YR) DIAGNOSTIC ===", flush=True)
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_case, specs):
            runs.append(r)
            print(f"\n  {r['tag']:<18s} (IR_LAG={r['ir_lag']}, shifts={r['shifts']})", flush=True)
            for k, v in r["legs"].items():
                print(f"    {k:<8s} [sh={v['shift_mo']:+d}m IR={v['IR']:+.3f}] | "
                      f"Raw TR={v['TR']:+.3f} HO={v['HO']:+.3f} | "
                      f"HP(<5yr) TR={v['HP_TR']:+.3f} HO={v['HP_HO']:+.3f} Full={v['HP_Full']:+.3f} | "
                      f"Seas HP={v['seas_HP']}", flush=True)

    (OUT / "ip3_iode_vs_iodw_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    print(f"\nSaved {OUT / 'ip3_iode_vs_iodw_results.json'}")


if __name__ == "__main__":
    main()
