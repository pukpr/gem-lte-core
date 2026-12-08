#!/usr/bin/env python3
"""
High-Winding Capacity Test on baltic_3pt_na.dat: Target Training R > 0.75
=========================================================================
Uses the clock-pinned Draconic WARNE_18 free-form LPAP manifold (DLOD_REF=TRUE,
YEAR=365.2450 d, IIR_AR2=FALSE, besk=0) with high windings (NM=2..3, H=1..16..24,
WRIDGE=0.0, MATHIEU_ANN=TRUE, REFINE_ROUNDS=4, REFINE_ITERS=12) on single-leg
baltic_3pt_na.dat (Train 1880-2000, HO 2000-2025).
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/bal4_meeus_drac"
ENSO_OPT = EXP / "Feb2026/enso_opt"
BAL_DAT = (EXP / "Dec2026/data/baltic_3pt_na.dat").resolve()
SEED_P = json.loads((OUT / "FF_S2_H6_2000/lt.exe.p").read_text())

ADA_YEAR_BASE = 365.2422484
OPT_YEAR = 365.2450


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def run_hiwind(args):
    (tag, nm, n_harm, mathieu, f9, rounds, iters, lam,
     harm_screen, iir_ar2, besk_init, train_end, seed_dir) = args
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    shutil.copy2(BAL_DAT, wd / "baltic_3pt_na.dat")

    if seed_dir is not None and (OUT / seed_dir / "lt.exe.p").exists():
        p = json.loads((OUT / seed_dir / "lt.exe.p").read_text())
        if len(p.get("ltep", [])) < nm:
            k1 = float(p["ltep"][0])
            p["ltep"] = [k1, k1 * 1.6180339, k1 * 2.4142135][:nm]
        h_list = list(p.get("harm", []))
        nxt = max([int(round(x)) for x in h_list], default=0) + 1
        while len(h_list) < n_harm:
            h_list.append(float(nxt))
            nxt += 1
        p["harm"] = h_list[:n_harm]
    else:
        p = json.loads(json.dumps(SEED_P))
        k1 = float(p["ltep"][0])
        if nm == 2:
            p["ltep"] = [k1, k1 * 1.6180339]
        else:
            p["ltep"] = [k1, k1 * 1.6180339, k1 * 2.4142135]
        p["harm"] = [float(h) for h in range(1, n_harm + 1)]
    p["besk"] = float(besk_init)
    p["IR"] = 0.0
    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    yr_corr = OPT_YEAR - ADA_YEAR_BASE
    resp = f"""-FSTART                        0.1
FLIP                           0.0015
SPREAD_MIN                     0.000001
SPREAD_MAX                     0.45
MAXH                           {max(60, n_harm * 2)}
NH                             "{nh_str}"
NM                             {nm}
YEAR                           {yr_corr:.8f}
DECAY                          48.0
DTW                            3
IDATE                          1880.0
INIT_DATE                      1880.0
STRICT_IDATE                   TRUE
THRESHOLD_ACTION               CATCHUP
PART                           FALSE
FILTER                         0.0
JERK                           0.0
LEGS                           1
CLIMATE_INDEX                  baltic_3pt_na.dat
TIDES                          DEFAULT
DLOD_REF                       TRUE
IIR_AR2                        {"TRUE" if iir_ar2 else "FALSE"}
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                296.0
TREND                          TRUE
ACCEL                          FALSE
F9                             {f9}
WRIDGE                         0.0
"""
    (wd / "lt.exe.resp").write_text(resp)

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": "1880.0", "TRAIN_END": f"{train_end:.1f}",
        "MATHIEU_ANN": "TRUE" if mathieu else "FALSE",
        "REFINE_ANNF": "TRUE" if mathieu else "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE", "TEST_ONLY": "FALSE",
        "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters), "REFINE_LAM": f"{lam}",
        "REFINE_ANCHOR_SEED": "FALSE",
        "REFINE_HARM_SCREEN": "TRUE" if harm_screen else "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=360)
    env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    a = np.loadtxt(wd / "lte_results.csv", delimiter=",")
    t, m, o = a[:, 0], a[:, 1], a[:, 2]
    m_tr, m_ho = t < 2000.0, t >= 2000.0
    p_fin = json.loads((wd / "lt.exe.p").read_text())
    return {
        "tag": tag, "nm": nm, "n_harm": n_harm, "mathieu": mathieu, "f9": f9,
        "harm_screen": harm_screen, "iir_ar2": iir_ar2, "besk": float(p_fin.get("besk", 0.0)),
        "train_end": train_end,
        "harms": [int(round(x)) for x in p_fin.get("harm", [])],
        "ltep": [round(float(x), 4) for x in p_fin.get("ltep", [])],
        "TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho]),
        "Full": corr(o, m),
        "t": t.tolist(), "obs": o.tolist(), "mod": m.tolist(),
    }


def main():
    out_path = OUT / "baltic3pt_r075_results.json"
    existing = {}
    if out_path.exists():
        for r in json.loads(out_path.read_text()).get("runs", []):
            existing[r["tag"]] = r

    # Also harvest B3_NM3_H28_M_F90 if already present on disk
    h28_csv = OUT / "B3_NM3_H28_M_F90/lte_results.csv"
    if h28_csv.exists() and "B3_NM3_H28_M_F90" not in existing:
        a = np.loadtxt(h28_csv, delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        m_tr, m_ho = t < 2000.0, t >= 2000.0
        p_fin = json.loads((OUT / "B3_NM3_H28_M_F90/lt.exe.p").read_text())
        existing["B3_NM3_H28_M_F90"] = {
            "tag": "B3_NM3_H28_M_F90", "nm": 3, "n_harm": 28, "mathieu": True, "f9": 0,
            "harm_screen": False, "iir_ar2": False, "besk": float(p_fin.get("besk", 0.0)),
            "train_end": 2000.0,
            "harms": [int(round(x)) for x in p_fin.get("harm", [])],
            "ltep": [round(float(x), 4) for x in p_fin.get("ltep", [])],
            "TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho]),
            "Full": corr(o, m),
            "t": t.tolist(), "obs": o.tolist(), "mod": m.tolist(),
        }

    specs = [
        # (tag, nm, n_harm, mathieu, f9, rounds, iters, lam, harm_screen, iir_ar2, besk, train_end, seed_dir)
        ("B3_NM3_H30_DEEP",     3, 30, True, 0, 5, 20, 0.01, False, False, 0.0,  2000.0, "B3_NM3_H28_M_F90"),
        ("B3_NM3_H30_SCREEN",   3, 30, True, 0, 5, 18, 0.01, True,  False, 0.0,  2000.0, "B3_NM3_H28_M_F90"),
        ("B3_NM3_H30_BESK_IIR", 3, 30, True, 0, 5, 18, 0.01, True,  True,  0.10, 2000.0, "B3_NM3_H28_M_F90"),
        ("B3_NM3_H30_FULL",     3, 30, True, 0, 5, 18, 0.01, True,  False, 0.0,  2030.0, "B3_NM3_H28_M_F90"),
    ]
    print("=== PHASE 2 HIGH-WINDING PUSH ON baltic_3pt_na.dat (TARGET TR > 0.75) ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_hiwind, specs):
            existing[r["tag"]] = r
            print(f"  {r['tag']:<22s} | NM={r['nm']} H={r['n_harm']:<2d} scr={int(r['harm_screen'])} iir={int(r['iir_ar2'])} | "
                  f"TR(1880-2000)={r['TR']:+.4f}  HO(2000-25)={r['HO']:+.4f}  Full={r['Full']:+.4f}", flush=True)

    out_path.write_text(json.dumps({"runs": list(existing.values())}, indent=2))
    print(f"\nSaved {out_path} ({len(existing)} runs)")


if __name__ == "__main__":
    main()
