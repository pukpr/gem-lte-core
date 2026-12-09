#!/usr/bin/env python3
"""
3-Leg Multidecadal Co-Fit: PDO + AMO + TNA
==========================================
Architecture:
  NM = 2:
    ltep(1) = low winding index (0.20 - 0.40 cyc) -> captures multidecadal arch
    ltep(2) = 2.5952 cyc (MEEUS_MAIN) or 1.8157 cyc (MEEUS_R3) -> ENSO fundamental
  NH = "1", harm = [7] -> exact 7x harmonic of ltep(2) (~18.17 cyc)
  besk = 0.0, F9 = -1 (full monthly resolution), TREND = TRUE, free per-leg IR

Tests both 1882-2000 -> 2000-end Forward Holdout and 1940-1970 Mid-Century
Excluded Holdout, reporting monthly R, detrended R, and 5-yr smoothed
multidecadal R (MD60).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/md3_pdo_amo_tna"
ENSO_OPT = EXP / "Feb2026/enso_opt"
MAIN_SRC = EXP / "Dec2026/pac4_meeus_main_ir/P4_ZS_NM2"
R3_SRC = EXP / "Dec2026/ninox_comprehensive_val/P4_MEEUS_R3_NM2"

LEG_FILES = [
    ("PDO", EXP / "Dec2026/data/pdo.dat", "pdo.dat"),
    ("AMO", EXP / "Dec2026/data/amo.dat", "amo.dat"),
    ("TNA", EXP / "Dec2026/data/tna.dat", "tna.dat"),
]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_corr(t, a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    tm = t[m] - t[m].mean()
    da = a[m] - np.polyval(np.polyfit(tm, a[m], 1), tm)
    db = b[m] - np.polyval(np.polyfit(tm, b[m], 1), tm)
    return corr(da, db)


def sm60(x):
    k = 60
    if len(x) < k:
        return x
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def run_case(spec):
    tag, family, k1_init, refine_meeus, exclude, t_start, t_end, lam_m = spec
    src = MAIN_SRC if family == "MAIN" else R3_SRC
    k2_init = 2.59519823679609 if family == "MAIN" else 1.8157
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)

    base_p = json.loads((src / "lt.exe.p").read_text())
    base_p["ltep"] = [k1_init, k2_init]
    base_p["harm"] = [7.0]
    base_p["besk"] = 0.0
    base_p["impA"] = 0.0
    base_p["impB"] = 0.0
    base_p["IR"] = 0.0
    (wd / "lt.exe.p").write_text(json.dumps(base_p, indent=2) + "\n")

    leg_p_tmpl = json.loads((src / "lt.exe.p.1").read_text())
    leg_p_tmpl["ltep"] = [k1_init, k2_init]
    leg_p_tmpl["harm"] = [7.0]
    leg_p_tmpl["besk"] = 0.0
    leg_p_tmpl["impA"] = 0.0
    leg_p_tmpl["impB"] = 0.0
    leg_p_tmpl["IR"] = 0.0

    for i, (lname, src_dat, dst_dat) in enumerate(LEG_FILES, start=1):
        shutil.copy2(src_dat.resolve(), wd / dst_dat)
        (wd / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {dst_dat}\n")
        (wd / f"lt.exe.p.{i}").write_text(json.dumps(leg_p_tmpl, indent=2) + "\n")

    resp_lines = []
    for line in (src / "lt.exe.resp").read_text().splitlines():
        key = line.split()[0] if line.strip() else ""
        if key == "LEGS":
            resp_lines.append("LEGS                           3")
        elif key == "NM":
            resp_lines.append("NM                             2")
        elif key == "TREND":
            resp_lines.append("TREND                          TRUE")
        elif key == "IR_SIDE":
            resp_lines.append("IR_SIDE                        0")
            resp_lines.append("IR_LAG                         12")
        elif key in ("TRAIN_START", "TRAIN_END", "EXCLUDE"):
            continue
        else:
            resp_lines.append(line)
    resp_lines += [
        f"TRAIN_START                    {t_start:.1f}",
        f"TRAIN_END                      {t_end:.1f}",
        f"EXCLUDE                        {'TRUE' if exclude else 'FALSE'}",
    ]
    (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "TRUE" if exclude else "FALSE",
        "TRAIN_START": f"{t_start:.1f}",
        "TRAIN_END": f"{t_end:.1f}",
        "NUMBER_OF_PROCESSORS": "3",
        "TIMEOUT": "0",
        "REFINE": "TRUE" if refine_meeus else "FALSE",
        "TEST_ONLY": "FALSE" if refine_meeus else "TRUE",
        "REFINE_MEEUS": "TRUE" if refine_meeus else "FALSE",
        "REFINE_HOMOTOPY": "TRUE" if refine_meeus else "FALSE",
        "REFINE_MEEUS_LAM": str(lam_m),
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

    if refine_meeus:
        env["REFINE"] = "FALSE"
        env["TEST_ONLY"] = "TRUE"
        env["REFINE_MEEUS"] = "FALSE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    legs_out = {}
    trs, hos, hds, mds, fulls = [], [], [], [], []
    for i, (lname, _, _) in enumerate(LEG_FILES, start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        if exclude:
            ho = (t >= t_start) & (t < t_end)
            tr = ~ho
        else:
            tr = (t >= t_start) & (t < t_end)
            ho = t >= t_end
        p_leg = json.loads((wd / f"lt.exe.p.{i}").read_text())
        r_tr = corr(o[tr], m[tr])
        r_ho = corr(o[ho], m[ho])
        r_hd = detrend_corr(t[ho], o[ho], m[ho])
        r_fu = corr(o, m)
        r_md = corr(sm60(o), sm60(m))
        trs.append(r_tr); hos.append(r_ho); hds.append(r_hd); mds.append(r_md); fulls.append(r_fu)
        legs_out[lname] = {
            "ltep": [round(float(x), 4) for x in p_leg["ltep"]],
            "IR": round(float(p_leg.get("IR", 0.0)), 4),
            "TR": round(r_tr, 4), "HO": round(r_ho, 4),
            "HO_detr": round(r_hd, 4), "Full": round(r_fu, 4),
            "MD60_Full": round(r_md, 4),
        }

    return {
        "tag": tag, "family": family, "k1_init": k1_init, "refine_meeus": refine_meeus,
        "split": f"HO {int(t_start)}-{int(t_end)}" if exclude else f"HO {int(t_end)}+",
        "mean3_TR": round(float(np.mean(trs)), 4),
        "mean3_HO": round(float(np.mean(hos)), 4),
        "mean3_HO_detr": round(float(np.mean(hds)), 4),
        "mean3_MD60": round(float(np.mean(mds)), 4),
        "mean3_Full": round(float(np.mean(fulls)), 4),
        "legs": legs_out,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(EXP / "Dec2026/dlod3.dat")

    specs = [
        ("MD3_K04_2000_FRZ",    "MAIN", 0.40, False, False, 1882.0, 2000.0, 0.0),
        ("MD3_K04_2000_REF",    "MAIN", 0.40, True,  False, 1882.0, 2000.0, 0.05),
        ("MD3_K04_1940_FRZ",    "MAIN", 0.40, False, True,  1940.0, 1970.0, 0.0),
        ("MD3_K04_1940_REF",    "MAIN", 0.40, True,  True,  1940.0, 1970.0, 0.05),
        ("MD3_K02_1940_REF",    "MAIN", 0.20, True,  True,  1940.0, 1970.0, 0.05),
        ("MD3_R3_K04_1940_REF", "R3",   0.40, True,  True,  1940.0, 1970.0, 0.05),
    ]
    print("=== 3-LEG MULTIDECADAL CO-FIT: PDO + AMO + TNA (NM=2: low k1 + k2 + 7x harm) ===", flush=True)
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_case, specs):
            runs.append(r)
            print(f"\n  {r['tag']:<20s} ({r['split']}) | Mean3 TR={r['mean3_TR']:+.4f} HO={r['mean3_HO']:+.4f} (detr {r['mean3_HO_detr']:+.4f}) MD60={r['mean3_MD60']:+.4f}", flush=True)
            for k, v in r["legs"].items():
                print(f"    {k:<4s}: ltep={v['ltep']} IR={v['IR']:+.3f} | TR={v['TR']:+.4f} HO={v['HO']:+.4f} (detr {v['HO_detr']:+.4f}) Full={v['Full']:+.4f} MD60={v['MD60_Full']:+.4f}", flush=True)

    (OUT / "md3_pdo_amo_tna_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    print(f"\nSaved {OUT / 'md3_pdo_amo_tna_results.json'}")


if __name__ == "__main__":
    main()
