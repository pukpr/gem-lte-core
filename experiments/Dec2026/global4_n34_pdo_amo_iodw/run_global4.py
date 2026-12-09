#!/usr/bin/env python3
"""
4-Leg Global Basin Quartet: NINO3.4 + PDO + AMO + IODW
======================================================
Tests how the emergent 66.3-yr M_t arc can be accommodated uniformly across
all 4 major ocean basins (Equatorial Pacific, North Pacific, North Atlantic,
Western Indian Ocean) on full 1882-2022 monthly records (F9=-1, besk=0,
TREND=TRUE, NM=2: low k1 + 2.595 + 7x harm, free per-leg IR):

  1. G4_MAIN_MT0_2000  / _1940 : MEEUS_MAIN baseline (MEEUS_MT_WEIGHT = 0)
  2. G4_MAIN_MT3_2000  / _1940 : MEEUS_MAIN + gentle uniform X_mt inside O_Val (MT = 3.0)
  3. G4_MAIN_MT8_2000  / _1940 : MEEUS_MAIN + moderate uniform X_mt inside O_Val (MT = 8.0)
  4. Orthogonal R_mt check     : G4_MAIN_MT0 + pure emergent R_mt(t) (B8=0.995, 60-yr spinup)
                                 added uniformly as an orthogonal linear+winding channel to all 4 legs.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/global4_n34_pdo_amo_iodw"
ENSO_OPT = EXP / "Feb2026/enso_opt"
MAIN_SRC = EXP / "Dec2026/pac4_meeus_main_ir/P4_ZS_NM2"

sys.path.insert(0, str(EXP / "Dec2026/amo_mt_crossterm"))
from run_amo_mt import build_r_mt

LEG_FILES = [
    ("NINO3.4", MAIN_SRC / "nino34_1882.dat", "nino34_1882.dat"),
    ("PDO",     EXP / "Dec2026/data/pdo.dat",  "pdo.dat"),
    ("AMO",     EXP / "Dec2026/data/amo.dat",  "amo.dat"),
    ("IODW",    EXP / "Dec2026/data/iodw.dat", "iodw.dat"),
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


def run_ada(spec):
    tag, mt_w, exclude, t_start, t_end = spec
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)

    k2_init = 2.59519823679609
    base_p = json.loads((MAIN_SRC / "lt.exe.p").read_text())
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
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        if exclude:
            ho = (t >= t_start) & (t < t_end)
            tr = ~ho
        else:
            tr = (t >= t_start) & (t < t_end)
            ho = t >= t_end
        pl = json.loads((wd / f"lt.exe.p.{i}").read_text())
        r_tr, r_ho, r_hd, r_fu, r_md = corr(o[tr], m[tr]), corr(o[ho], m[ho]), detrend_corr(t[ho], o[ho], m[ho]), corr(o, m), corr(sm60(o), sm60(m))
        trs.append(r_tr); hos.append(r_ho); hds.append(r_hd); mds.append(r_md); fulls.append(r_fu)
        legs_out[lname] = {
            "ltep": [round(float(x), 4) for x in pl["ltep"]],
            "IR": round(float(pl.get("IR", 0.0)), 4),
            "TR": round(r_tr, 4), "HO": round(r_ho, 4),
            "HO_detr": round(r_hd, 4), "Full": round(r_fu, 4),
            "MD60": round(r_md, 4),
        }

    return {
        "tag": tag, "mt_w": mt_w,
        "split": f"HO {int(t_start)}-{int(t_end)}" if exclude else f"HO {int(t_end)}+",
        "mean4_TR": round(float(np.mean(trs)), 4),
        "mean4_HO": round(float(np.mean(hos)), 4),
        "mean4_HO_detr": round(float(np.mean(hds)), 4),
        "mean4_MD60": round(float(np.mean(mds)), 4),
        "mean4_Full": round(float(np.mean(fulls)), 4),
        "legs": legs_out,
    }


def eval_ortho_mt(base_tag, exclude, t_start, t_end):
    """Add pure emergent R_mt(t) (B8=0.995, 60-yr spinup) uniformly as an orthogonal
    channel on top of G4_MAIN_MT0's Ada output (fitted strictly on the training mask!)."""
    wd = OUT / base_tag
    legs_out = {}
    trs, hos, hds, mds, fulls = [], [], [], [], []
    ortho_series = {}
    for i, (lname, _, _) in enumerate(LEG_FILES, start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m_base, o = a[:, 0], a[:, 1], a[:, 2]
        R_mt = build_r_mt(t, 365.25, b8=0.995, spinup_yr=1820.0)
        if exclude:
            ho = (t >= t_start) & (t < t_end)
            tr = ~ho
        else:
            tr = (t >= t_start) & (t < t_end)
            ho = t >= t_end
        # Uniform orthogonal basis: [1, m_base, R_mt, sin(pi*R_mt), cos(pi*R_mt)]
        X = np.column_stack([np.ones_like(t), m_base, R_mt, np.sin(np.pi * R_mt), np.cos(np.pi * R_mt)])
        w_ols, _, _, _ = np.linalg.lstsq(X[tr], o[tr], rcond=None)
        m_comb = X @ w_ols
        r_tr, r_ho, r_hd, r_fu, r_md = corr(o[tr], m_comb[tr]), corr(o[ho], m_comb[ho]), detrend_corr(t[ho], o[ho], m_comb[ho]), corr(o, m_comb), corr(sm60(o), sm60(m_comb))
        trs.append(r_tr); hos.append(r_ho); hds.append(r_hd); mds.append(r_md); fulls.append(r_fu)
        legs_out[lname] = {
            "TR": round(r_tr, 4), "HO": round(r_ho, 4),
            "HO_detr": round(r_hd, 4), "Full": round(r_fu, 4),
            "MD60": round(r_md, 4),
        }
        ortho_series[lname] = {"t": t.tolist(), "obs": o.tolist(), "mod_base": m_base.tolist(), "mod_ortho": m_comb.tolist(), "R_mt": R_mt.tolist()}

    tag = base_tag.replace("MT0", "ORTHO_MT")
    return {
        "tag": tag, "mt_w": "ortho_Rmt",
        "split": f"HO {int(t_start)}-{int(t_end)}" if exclude else f"HO {int(t_end)}+",
        "mean4_TR": round(float(np.mean(trs)), 4),
        "mean4_HO": round(float(np.mean(hos)), 4),
        "mean4_HO_detr": round(float(np.mean(hds)), 4),
        "mean4_MD60": round(float(np.mean(mds)), 4),
        "mean4_Full": round(float(np.mean(fulls)), 4),
        "legs": legs_out,
    }, ortho_series


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(EXP / "Dec2026/dlod3.dat")

    specs = [
        ("G4_MAIN_MT0_2000", 0.0, False, 1882.0, 2000.0),
        ("G4_MAIN_MT3_2000", 3.0, False, 1882.0, 2000.0),
        ("G4_MAIN_MT8_2000", 8.0, False, 1882.0, 2000.0),
        ("G4_MAIN_MT0_1940", 0.0, True,  1940.0, 1970.0),
        ("G4_MAIN_MT3_1940", 3.0, True,  1940.0, 1970.0),
        ("G4_MAIN_MT8_1940", 8.0, True,  1940.0, 1970.0),
    ]
    print("=== 4-LEG GLOBAL BASIN QUARTET: NINO3.4 + PDO + AMO + IODW ===", flush=True)
    runs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_ada, specs):
            runs.append(r)
            print(f"\n  {r['tag']:<20s} ({r['split']}) | Mean4 TR={r['mean4_TR']:+.4f} HO={r['mean4_HO']:+.4f} (detr {r['mean4_HO_detr']:+.4f}) Full={r['mean4_Full']:+.4f} MD60={r['mean4_MD60']:+.4f}", flush=True)
            for k, v in r["legs"].items():
                print(f"    {k:<8s}: ltep={v['ltep']} IR={v['IR']:+.3f} | TR={v['TR']:+.4f} HO={v['HO']:+.4f} (detr {v['HO_detr']:+.4f}) Full={v['Full']:+.4f} MD60={v['MD60']:+.4f}", flush=True)

    # Orthogonal R_mt channel check on both splits
    ortho_all = {}
    for base_tag, exc, ts, te in [("G4_MAIN_MT0_2000", False, 1882.0, 2000.0), ("G4_MAIN_MT0_1940", True, 1940.0, 1970.0)]:
        ro, ser = eval_ortho_mt(base_tag, exc, ts, te)
        runs.append(ro)
        ortho_all[ro["tag"]] = ser
        print(f"\n  {ro['tag']:<20s} ({ro['split']}) | Mean4 TR={ro['mean4_TR']:+.4f} HO={ro['mean4_HO']:+.4f} (detr {ro['mean4_HO_detr']:+.4f}) Full={ro['mean4_Full']:+.4f} MD60={ro['mean4_MD60']:+.4f}", flush=True)
        for k, v in ro["legs"].items():
            print(f"    {k:<8s}: TR={v['TR']:+.4f} HO={v['HO']:+.4f} (detr {v['HO_detr']:+.4f}) Full={v['Full']:+.4f} MD60={v['MD60']:+.4f}", flush=True)

    (OUT / "global4_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    (OUT / "global4_ortho_series.json").write_text(json.dumps(ortho_all))
    print(f"\nSaved {OUT / 'global4_results.json'}")


if __name__ == "__main__":
    main()
