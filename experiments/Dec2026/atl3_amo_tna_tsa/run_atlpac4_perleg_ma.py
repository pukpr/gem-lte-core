#!/usr/bin/env python3
"""
4-Leg Atlantic + Pacific Co-Fit (AMO + TNA + TSA + PDO) with Per-Leg ma/mp
and Optional Instantaneous M_t Cross-Term (MEEUS_MT_WEIGHT)
==========================================================================
Tests:
  1. AP4_SHARED_MA      : shared ma=0.005, mp=0.0 on all 4 legs (MT=0)
  2. AP4_PERLEG_MA      : per-leg ma/mp (AMO/TNA/TSA: ma=0.005, mp=0; PDO: ma=1.33e-5, mp=-0.0048), MT=0
  3. AP4_PERLEG_MA_MT20 : per-leg ma/mp + MEEUS_MT_WEIGHT=20.0
  4. AP4_PERLEG_MA_MT50 : per-leg ma/mp + MEEUS_MT_WEIGHT=50.0

Holdout: 1940-1970 Excluded (tests the 66-yr multidecadal arch + PDO fast/decadal).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/atl3_amo_tna_tsa"
ENSO_OPT = EXP / "Feb2026/enso_opt"
MAIN_SRC = EXP / "Dec2026/pac4_meeus_main_ir/P4_ZS_NM2"

LEG_FILES = [
    ("AMO", EXP / "Dec2026/data/amo.dat", "amo.dat"),
    ("TNA", EXP / "Dec2026/data/tna.dat", "tna.dat"),
    ("TSA", EXP / "Feb2026/tsa/tsa.dat",  "tsa.dat"),
    ("PDO", EXP / "Dec2026/data/pdo.dat", "pdo.dat"),
]

ADA_YEAR_BASE = 365.2422484
JULIAN_YEAR = 365.2500


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_corr(t, a, b):
    m = np.isfinite(a) & np.isfinite(b)
    tm = t[m] - t[m].mean()
    da = a[m] - np.polyval(np.polyfit(tm, a[m], 1), tm)
    db = b[m] - np.polyval(np.polyfit(tm, b[m], 1), tm)
    return corr(da, db)


def sm60(x):
    k = 60
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def run_case(spec):
    tag, per_leg_ma, mt_w = spec
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)

    k2_init = 2.59519823679609
    base_p = json.loads((MAIN_SRC / "lt.exe.p").read_text())
    base_p["ma"] = 0.005
    base_p["mp"] = 0.0
    base_p["ltep"] = [0.35, k2_init]
    base_p["harm"] = [7.0]
    base_p["besk"] = 0.0
    base_p["impA"] = 0.0
    base_p["impB"] = 0.0
    base_p["IR"] = 0.0
    (wd / "lt.exe.p").write_text(json.dumps(base_p, indent=2) + "\n")

    for i, (lname, src_dat, dst_dat) in enumerate(LEG_FILES, start=1):
        shutil.copy2(src_dat.resolve(), wd / dst_dat)
        (wd / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {dst_dat}\n")
        pl = json.loads((MAIN_SRC / "lt.exe.p.1").read_text())
        if per_leg_ma and lname == "PDO":
            pl["ma"] = 1.32801728245369e-5
            pl["mp"] = -4.79978416075130e-3
            pl["ltep"] = [0.40, k2_init]
        else:
            pl["ma"] = 0.005
            pl["mp"] = 0.0
            pl["ltep"] = [0.35, k2_init]
        pl["harm"] = [7.0]
        pl["besk"] = 0.0
        pl["impA"] = 0.0
        pl["impB"] = 0.0
        pl["IR"] = 0.0
        (wd / f"lt.exe.p.{i}").write_text(json.dumps(pl, indent=2) + "\n")

    yr_corr = JULIAN_YEAR - ADA_YEAR_BASE
    resp_lines = []
    for line in (MAIN_SRC / "lt.exe.resp").read_text().splitlines():
        key = line.split()[0] if line.strip() else ""
        if key == "LEGS":
            resp_lines.append("LEGS                           4")
        elif key == "NM":
            resp_lines.append("NM                             2")
        elif key == "YEAR":
            resp_lines.append(f"YEAR                           {yr_corr:.8f}")
        elif key == "TREND":
            resp_lines.append("TREND                          TRUE")
        elif key in ("INPUT_FIR1", "INPUT_FIR2"):
            resp_lines.append(f"{key:<31s}0.0")
        elif key == "IR_SIDE":
            resp_lines.append("IR_SIDE                        0")
            resp_lines.append("IR_LAG                         12")
        elif key in ("TRAIN_START", "TRAIN_END", "EXCLUDE"):
            continue
        else:
            resp_lines.append(line)
    resp_lines += [
        "TRAIN_START                    1940.0",
        "TRAIN_END                      1970.0",
        "EXCLUDE                        TRUE",
    ]
    (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE",
        "TRAIN_START": "1940.0",
        "TRAIN_END": "1970.0",
        "NUMBER_OF_PROCESSORS": "4",
        "TIMEOUT": "0",
        "MEEUS_MT_WEIGHT": str(mt_w),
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
    trs, hos, hds, mds, fulls = [], [], [], [], []
    for i, (lname, _, _) in enumerate(LEG_FILES, start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o, F = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        ho = (t >= 1940.0) & (t < 1970.0)
        tr = ~ho
        pl = json.loads((wd / f"lt.exe.p.{i}").read_text())
        r_tr = corr(o[tr], m[tr])
        r_ho = corr(o[ho], m[ho])
        r_hd = detrend_corr(t[ho], o[ho], m[ho])
        r_fu = corr(o, m)
        r_md = corr(sm60(o), sm60(m))
        r_f60 = corr(sm60(F), sm60(o))
        trs.append(r_tr); hos.append(r_ho); hds.append(r_hd); mds.append(r_md); fulls.append(r_fu)
        legs_out[lname] = {
            "ma": pl["ma"], "mp": pl["mp"],
            "ltep": [round(float(x), 4) for x in pl["ltep"]],
            "IR": round(float(pl.get("IR", 0.0)), 4),
            "TR": round(r_tr, 4), "HO": round(r_ho, 4),
            "HO_detr": round(r_hd, 4), "Full": round(r_fu, 4),
            "MD60": round(r_md, 4), "r_F60_obs60": round(r_f60, 4),
        }

    return {
        "tag": tag, "per_leg_ma": per_leg_ma, "mt_w": mt_w,
        "mean4_TR": round(float(np.mean(trs)), 4),
        "mean4_HO": round(float(np.mean(hos)), 4),
        "mean4_HO_detr": round(float(np.mean(hds)), 4),
        "mean4_MD60": round(float(np.mean(mds)), 4),
        "mean4_Full": round(float(np.mean(fulls)), 4),
        "legs": legs_out,
    }


def main():
    specs = [
        ("AP4_SHARED_MA",      False, 0.0),
        ("AP4_PERLEG_MA",      True,  0.0),
        ("AP4_PERLEG_MA_MT20", True,  20.0),
        ("AP4_PERLEG_MA_MT50", True,  50.0),
    ]
    print("=== 4-LEG AMO + TNA + TSA + PDO: PER-LEG ma/mp + INSTANTANEOUS M_t CROSS-TERM ===", flush=True)
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_case, specs):
            runs.append(r)
            print(f"\n  {r['tag']:<20s} (perleg_ma={int(r['per_leg_ma'])}, MT={r['mt_w']:.0f}) | Mean4 TR={r['mean4_TR']:+.4f} HO={r['mean4_HO']:+.4f} (detr {r['mean4_HO_detr']:+.4f}) MD60={r['mean4_MD60']:+.4f}", flush=True)
            for k, v in r["legs"].items():
                print(f"    {k:<4s}: ma={v['ma']:.1e} IR={v['IR']:+.3f} | TR={v['TR']:+.4f} HO={v['HO']:+.4f} (detr {v['HO_detr']:+.4f}) Full={v['Full']:+.4f} MD60={v['MD60']:+.4f} r(F60,o60)={v['r_F60_obs60']:+.3f}", flush=True)

    (OUT / "atlpac4_perleg_ma_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    print(f"\nSaved {OUT / 'atlpac4_perleg_ma_results.json'}")


if __name__ == "__main__":
    main()
