#!/usr/bin/env python3
"""
9-Leg Indo-Pacific NM=1, H=[7] (Exact 7x Harmonic) + Perturbed besk Trial
=========================================================================
Since k2/k1 = 18.153 / 2.592 = 7.003 in MEEUS_MAIN (and 23*k2 ~ 417 had
negligible amplitude < 0.001), this trial collapses NM=2 -> NM=1 with
harm=[7] (so 1*k1 and 7*k1 replace k1, k2, and 23*k2), then tests turning
on besk ~ k1 (2.595) as a Bessel manifold perturbation.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/indopac9_meeus_main"
SRC_FROZ = OUT / "IP9_MAIN_FROZEN"
LEGS = ["NINO4", "NINO3.4", "NINO3", "NINO1+2", "PDO", "Darwin", "Tahiti", "IODE", "IODW"]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend_corr(t, a, b):
    m = np.isfinite(a) & np.isfinite(b)
    tm = t[m] - t[m].mean()
    da = a[m] - np.polyval(np.polyfit(tm, a[m], 1), tm)
    db = b[m] - np.polyval(np.polyfit(tm, b[m], 1), tm)
    return corr(da, db)


def run_trial(tag, refine_meeus, use_besk, lam_m):
    wd = OUT / tag
    if wd.exists():
        shutil.rmtree(wd)
    shutil.copytree(SRC_FROZ, wd, symlinks=True)

    k1_seed = 2.59519823679609
    # Update base lt.exe.p and per-leg lt.exe.p.1..9 to NM=1, harm=[7]
    for fn in ["lt.exe.p"] + [f"lt.exe.p.{i}" for i in range(1, 10)]:
        p = json.loads((wd / fn).read_text())
        p["ltep"] = [k1_seed]
        p["harm"] = [7.0]
        p["IR"] = 0.0
        if use_besk:
            p["besk"] = k1_seed
            p["impA"] = 0.02
            p["impB"] = 0.02
        else:
            p["besk"] = 0.0
            p["impA"] = 0.0
            p["impB"] = 0.0
        (wd / fn).write_text(json.dumps(p, indent=2) + "\n")

    # Set NM 1 and IR_LAG 12 in lt.exe.resp
    resp_lines = []
    for line in (wd / "lt.exe.resp").read_text().splitlines():
        key = line.split()[0] if line.strip() else ""
        if key == "NM":
            resp_lines.append("NM                             1")
        elif key == "IR_SIDE":
            resp_lines.append("IR_SIDE                        0")
            resp_lines.append("IR_LAG                         12")
        else:
            resp_lines.append(line)
    (wd / "lt.exe.resp").write_text("\n".join(resp_lines) + "\n")

    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE",
        "TRAIN_START": "1882.0",
        "TRAIN_END": "2000.0",
        "NUMBER_OF_PROCESSORS": "9",
        "TIMEOUT": "0",
        "REFINE": "TRUE" if refine_meeus else "FALSE",
        "TEST_ONLY": "FALSE" if refine_meeus else "TRUE",
        "REFINE_MEEUS": "TRUE" if refine_meeus else "FALSE",
        "REFINE_HOMOTOPY": "TRUE" if refine_meeus else "FALSE",
        "REFINE_MEEUS_LAM": str(lam_m),
        "REFINE_MEEUS_STEP": "0.15",
        "REFINE_LEG_STEP": "0.12",
        "REFINE_ROUNDS": "3",
        "REFINE_ITERS": "6",
        "REFINE_HARM_SCREEN": "FALSE",
        "REFINE_PER_LEG": "TRUE",
    })
    res = subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                         capture_output=True, text=True, check=True, timeout=360)
    (wd / "run.log").write_text(res.stdout + "\n" + res.stderr)

    if refine_meeus:
        env["REFINE"] = "FALSE"
        env["TEST_ONLY"] = "TRUE"
        env["REFINE_MEEUS"] = "FALSE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)

    legs_out = {}
    trs, hos, hds, fulls = [], [], [], []
    f_froz = np.loadtxt(SRC_FROZ / "lte_results.1.csv", delimiter=",")[:, 3]
    f_cur = np.loadtxt(wd / "lte_results.1.csv", delimiter=",")[:, 3]
    r_man = corr(f_cur, f_froz)
    rms_df = float(np.std(f_cur - f_froz))

    for i, lname in enumerate(LEGS, start=1):
        a = np.loadtxt(wd / f"lte_results.{i}.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        tr, ho = t < 2000.0, t >= 2000.0
        p_leg = json.loads((wd / f"lt.exe.p.{i}").read_text())
        r_tr, r_ho, r_hd, r_fu = corr(o[tr], m[tr]), corr(o[ho], m[ho]), detrend_corr(t[ho], o[ho], m[ho]), corr(o, m)
        trs.append(r_tr); hos.append(r_ho); hds.append(r_hd); fulls.append(r_fu)
        legs_out[lname] = {
            "k1": round(float(p_leg["ltep"][0]), 4),
            "besk": round(float(p_leg.get("besk", 0.0)), 4),
            "impA": round(float(p_leg.get("impA", 0.0)), 4),
            "impB": round(float(p_leg.get("impB", 0.0)), 4),
            "IR": round(float(p_leg.get("IR", 0.0)), 4),
            "TR": round(r_tr, 4), "HO": round(r_ho, 4),
            "HO_detr": round(r_hd, 4), "Full": round(r_fu, 4),
        }

    return {
        "tag": tag, "refine_meeus": refine_meeus, "use_besk": use_besk, "lam_m": lam_m,
        "r_manifold_vs_frozen": round(r_man, 6), "rms_dF": round(rms_df, 5),
        "mean9_TR": round(float(np.mean(trs)), 4),
        "mean9_HO": round(float(np.mean(hos)), 4),
        "mean9_HO_detr": round(float(np.mean(hds)), 4),
        "mean9_Full": round(float(np.mean(fulls)), 4),
        "ninox_mean4_TR": round(float(np.mean(trs[:4])), 4),
        "ninox_mean4_HO": round(float(np.mean(hos[:4])), 4),
        "legs": legs_out,
    }


def main():
    print("=== 9-LEG NM=1, H=[7] (EXACT 7x HARMONIC) + PERTURBED BESK TRIAL ===", flush=True)
    runs = []
    for tag, rm, ub, lam in [
        ("IP9_NM1_H7_FROZEN", False, False, 0.0),
        ("IP9_NM1_H7_REF",    True,  False, 0.05),
        ("IP9_NM1_H7_BESK",   True,  True,  0.05),
    ]:
        r = run_trial(tag, rm, ub, lam)
        runs.append(r)
        print(f"\n  {tag:<20s} | r(F,F0)={r['r_manifold_vs_frozen']:.5f} rms_dF={r['rms_dF']:.5f} | "
              f"Mean9 TR={r['mean9_TR']:+.4f} HO={r['mean9_HO']:+.4f} (detr {r['mean9_HO_detr']:+.4f}) Full={r['mean9_Full']:+.4f} | "
              f"NINOx4 TR={r['ninox_mean4_TR']:+.4f} HO={r['ninox_mean4_HO']:+.4f}", flush=True)
        for k, v in r["legs"].items():
            print(f"    {k:<8s}: k1={v['k1']:.4f} besk={v['besk']:.3f} impA/B=({v['impA']:+.3f},{v['impB']:+.3f}) IR={v['IR']:+.3f} | "
                  f"TR={v['TR']:+.4f} HO={v['HO']:+.4f} Full={v['Full']:+.4f}", flush=True)

    (OUT / "indopac9_nm1_h7_results.json").write_text(json.dumps({"runs": runs}, indent=2))
    print(f"\nSaved {OUT / 'indopac9_nm1_h7_results.json'}")


if __name__ == "__main__":
    main()
