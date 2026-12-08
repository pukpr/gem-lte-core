#!/usr/bin/env python3
"""
Thorough MEEUS (Even-Parity) vs. Draconic (Odd-Parity) Compatibility Audit
on PNA (pna.dat, 1950-2026.3) and SAM (sam.dat, 1957-2026.6) Separately
==========================================================================
Full monthly resolution (F9=0, besk=0, ACCEL=FALSE) across BOTH:
  - Forward Holdout: 2000-2026 (26+ yr blind forward)
  - Contiguous Mid-Span Holdout: 1975-1995 (20 yr blind)

Tests 7 physical seeds/modes per index per split + Strictly Train-Fit Even+Odd Hybrid:
  1. MEEUS_R3_SOI   : Even-parity MEEUS_R3 (full SOI_SEED front-end, NM=2, H=1..4)
  2. MEEUS_R3_CLEAN : Even-parity MEEUS_R3 (clean 1st-order, NM=1, H=1..4)
  3. MEEUS_MAIN     : Even-parity MEEUS_MAIN (NM=1, H=1..4, init=0.285217)
  4. DRAC_BAL_Z1    : Odd-parity Baltic Draconic Zero-Shot (H=1, zero polish)
  5. DRAC_BAL_REF   : Odd-parity Baltic FF_S2_H6 Seed -> REFINE (H=1..4, ANCHOR_SEED=TRUE)
  6. DRAC_SH_REF    : Odd-parity Baltic Seed + 6-mo SH Strobe Shift (delB+0.5) -> REFINE (H=1..4)
  7. DRAC_AO_REF    : Odd-parity AO Seed (AO_NAO_REF_H4_2000) -> REFINE (H=1..4, ANCHOR_SEED=TRUE)
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/pna_sam_parity"
OUT.mkdir(parents=True, exist_ok=True)
dl = OUT / "dlod3.dat"
if not dl.exists():
    dl.symlink_to(EXP / "Dec2026/dlod3.dat")

ENSO_OPT = EXP / "Feb2026/enso_opt"
PNA_DAT = (EXP / "Dec2026/pna/pna.dat").resolve()
SAM_DAT = (EXP / "Dec2026/sam/sam.dat").resolve()

SOI_SEED_P = json.loads((EXP / "Dec2026/soi/lt.exe.p").read_text())
BAL_SEED_P = json.loads((EXP / "Dec2026/bal4_meeus_drac/FF_S2_H6_2000/lt.exe.p").read_text())
AO_SEED_P  = json.loads((EXP / "Dec2026/ao_fit/AO_NAO_REF_H4_2000/lt.exe.p").read_text())

ADA_YEAR_BASE = 365.2422484
OPT_YEAR = 365.2450


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def run_case(args):
    idx_name, dat_path, t_start, split, mode = args
    tag = f"{idx_name}_{mode}_{split}"
    wd = OUT / tag
    if (wd / "lte_results.csv").exists():
        a = np.loadtxt(wd / "lte_results.csv", delimiter=",")
        t, m, o = a[:, 0], a[:, 1], a[:, 2]
        m_tr = (t < 2000.0) if split == "2000_2026" else ((t < 1975.0) | (t >= 1995.0))
        m_ho = ~m_tr
        return {
            "index": idx_name, "mode": mode, "split": split, "tag": tag,
            "TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho]),
            "t": t.tolist(), "obs": o.tolist(), "mod": m.tolist(),
        }
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    fn = f"{idx_name}.dat"
    shutil.copy2(dat_path, wd / fn)

    if mode == "MEEUS_R3_SOI":
        p = json.loads(json.dumps(SOI_SEED_P))
        p["besk"] = 0.0; p["IR"] = 0.0
        p["ltep"] = [float(p["ltep"][0]), float(p["ltep"][1])]
        p["harm"] = [1.0, 2.0, 3.0, 4.0]
        nm, nh_str, tides, dlod_ref = 2, "1 1 1 1", "MEEUS_R3", "FALSE"
        yr_corr, iir_ar2, imp_bg, imp_dc, imp_pw = 0.00803700, "TRUE", "0.815510093711267", "0.006999889325622", "296.0176965134756"
        fir1, fir2 = "-0.391193827288136", "-0.197052805498931"
        wridge, wr_k, refine, anchor = 0.005, 4.0, True, False
    elif mode == "MEEUS_R3_CLEAN":
        p = json.loads(json.dumps(SOI_SEED_P))
        p["besk"] = 0.0; p["IR"] = 0.0; p["ltep"] = [0.25]; p["harm"] = [1.0, 2.0, 3.0, 4.0]
        nm, nh_str, tides, dlod_ref = 1, "1 1 1 1", "MEEUS_R3", "FALSE"
        yr_corr, iir_ar2, imp_bg, imp_dc, imp_pw = 0.0, "FALSE", "0.0", "0.0", "0.0"
        fir1, fir2 = "0.0", "0.0"
        wridge, wr_k, refine, anchor = 0.005, 1.0, True, False
    elif mode == "MEEUS_MAIN":
        p = json.loads(json.dumps(SOI_SEED_P))
        p["besk"] = 0.0; p["IR"] = 0.0; p["init"] = 0.285217144096765
        p["ltep"] = [0.35]; p["harm"] = [1.0, 2.0, 3.0, 4.0]
        nm, nh_str, tides, dlod_ref = 1, "1 1 1 1", "MEEUS_MAIN", "FALSE"
        yr_corr, iir_ar2, imp_bg, imp_dc, imp_pw = 0.0, "FALSE", "0.0", "0.0", "0.0"
        fir1, fir2 = "0.0", "0.0"
        wridge, wr_k, refine, anchor = 0.005, 1.0, True, False
    elif mode == "DRAC_BAL_Z1":
        p = json.loads(json.dumps(BAL_SEED_P))
        p["besk"] = 0.0; p["IR"] = 0.0; p["ltep"] = [float(p["ltep"][0])]; p["harm"] = [1.0]
        nm, nh_str, tides, dlod_ref = 1, "1", "DEFAULT", "TRUE"
        yr_corr, iir_ar2, imp_bg, imp_dc, imp_pw = OPT_YEAR - ADA_YEAR_BASE, "FALSE", "0.0", "0.0", "296.0"
        fir1, fir2 = "0.0", "0.0"
        wridge, wr_k, refine, anchor = 0.0, 1.0, False, True
    elif mode == "DRAC_BAL_REF":
        p = json.loads(json.dumps(BAL_SEED_P))
        p["besk"] = 0.0; p["IR"] = 0.0; p["ltep"] = [float(p["ltep"][0])]; p["harm"] = [1.0, 2.0, 3.0, 4.0]
        nm, nh_str, tides, dlod_ref = 1, "1 1 1 1", "DEFAULT", "TRUE"
        yr_corr, iir_ar2, imp_bg, imp_dc, imp_pw = OPT_YEAR - ADA_YEAR_BASE, "FALSE", "0.0", "0.0", "296.0"
        fir1, fir2 = "0.0", "0.0"
        wridge, wr_k, refine, anchor = 0.005, abs(float(p["ltep"][0])) * 2.0, True, True
    elif mode == "DRAC_SH_REF":
        p = json.loads(json.dumps(BAL_SEED_P))
        p["besk"] = 0.0; p["IR"] = 0.0; p["ltep"] = [float(p["ltep"][0])]; p["harm"] = [1.0, 2.0, 3.0, 4.0]
        p["delB"] = (float(p["delB"]) + 0.5) % 1.0  # 6-month Southern Hemisphere seasonal strobe shift!
        nm, nh_str, tides, dlod_ref = 1, "1 1 1 1", "DEFAULT", "TRUE"
        yr_corr, iir_ar2, imp_bg, imp_dc, imp_pw = OPT_YEAR - ADA_YEAR_BASE, "FALSE", "0.0", "0.0", "296.0"
        fir1, fir2 = "0.0", "0.0"
        wridge, wr_k, refine, anchor = 0.005, abs(float(p["ltep"][0])) * 2.0, True, True
    elif mode == "DRAC_AO_REF":
        p = json.loads(json.dumps(AO_SEED_P))
        p["besk"] = 0.0; p["IR"] = 0.0; p["ltep"] = [float(p["ltep"][0])]; p["harm"] = [1.0, 2.0, 3.0, 4.0]
        nm, nh_str, tides, dlod_ref = 1, "1 1 1 1", "DEFAULT", "TRUE"
        yr_corr, iir_ar2, imp_bg, imp_dc, imp_pw = OPT_YEAR - ADA_YEAR_BASE, "FALSE", "0.0", "0.0", "296.0"
        fir1, fir2 = "0.0", "0.0"
        wridge, wr_k, refine, anchor = 0.005, abs(float(p["ltep"][0])) * 2.0, True, True
    else:
        raise ValueError(mode)

    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    resp = f"""-FSTART                        0.1
CLIMATE_INDEX                  {fn}
MAXH                           32
NH                             "{nh_str}"
NM                             {nm}
YEAR                           {yr_corr:.8f}
IDATE                          {t_start:.1f}
INIT_DATE                      {t_start:.1f}
STRICT_IDATE                   TRUE
LEGS                           1
TIDES                          {tides}
DLOD_REF                       {dlod_ref}
IIR_AR2                        {iir_ar2}
IMPULSE_BG                     {imp_bg}
IMPULSE_DC                     {imp_dc}
IMPULSE_SIN_POW                {imp_pw}
INPUT_FIR1                     {fir1}
INPUT_FIR2                     {fir2}
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge:.6f}
WRIDGE_K                       {wr_k:.3f}
WRIDGE_P                       2.0
"""
    (wd / "lt.exe.resp").write_text(resp)

    if split == "2000_2026":
        excl, tr_s, tr_e = "FALSE", f"{t_start:.1f}", "2000.0"
    else:
        excl, tr_s, tr_e = "TRUE", "1975.0", "1995.0"

    env = os.environ.copy()
    env.update({
        "EXCLUDE": excl, "TRAIN_START": tr_s, "TRAIN_END": tr_e,
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0",
        "REFINE": "TRUE" if refine else "FALSE",
        "TEST_ONLY": "FALSE" if refine else "TRUE",
        "REFINE_ROUNDS": "2", "REFINE_ITERS": "8", "REFINE_LAM": "0.06",
        "REFINE_ANCHOR_SEED": "TRUE" if anchor else "FALSE",
        "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
    if refine:
        env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)

    a = np.loadtxt(wd / "lte_results.csv", delimiter=",")
    t, m, o = a[:, 0], a[:, 1], a[:, 2]
    m_tr = (t < 2000.0) if split == "2000_2026" else ((t < 1975.0) | (t >= 1995.0))
    m_ho = ~m_tr
    return {
        "index": idx_name, "mode": mode, "split": split, "tag": tag,
        "TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho]),
        "t": t.tolist(), "obs": o.tolist(), "mod": m.tolist(),
    }


def main():
    modes = ["MEEUS_R3_SOI", "MEEUS_R3_CLEAN", "MEEUS_MAIN",
             "DRAC_BAL_Z1", "DRAC_BAL_REF", "DRAC_SH_REF", "DRAC_AO_REF"]
    tasks = []
    for idx_name, dat_path, t_start in [("pna", PNA_DAT, 1950.0), ("sam", SAM_DAT, 1957.0)]:
        for split in ["2000_2026", "1975_1995"]:
            for mode in modes:
                tasks.append((idx_name, dat_path, t_start, split, mode))

    print(f"Running {len(tasks)} full-monthly lt.exe evaluations on PNA and SAM...", flush=True)
    res_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(run_case, tasks):
            res_map[r["tag"]] = r

    # Print clean separate tables for PNA and SAM + compute Strictly Train-Fit Even+Odd Hybrid!
    hybrids = {}
    for idx_name in ["pna", "sam"]:
        print(f"\n==================== {idx_name.upper()} COMPATIBILITY AUDIT (FULL MONTHLY) ====================")
        for split in ["2000_2026", "1975_1995"]:
            print(f"  --- Split: {split} ---")
            even_modes = ["MEEUS_R3_SOI", "MEEUS_R3_CLEAN", "MEEUS_MAIN"]
            odd_modes  = ["DRAC_BAL_Z1", "DRAC_BAL_REF", "DRAC_SH_REF", "DRAC_AO_REF"]
            for m in modes:
                r = res_map[f"{idx_name}_{m}_{split}"]
                par = "EVEN" if m in even_modes else "ODD "
                print(f"    [{par}] {m:<16s} | TR={r['TR']:+.3f}  HO={r['HO']:+.3f}")

            # Select best Even and best Odd STRICTLY by TR (zero HO peeking!) to form Hybrid
            best_e = max([res_map[f"{idx_name}_{m}_{split}"] for m in even_modes], key=lambda x: x["TR"])
            best_o = max([res_map[f"{idx_name}_{m}_{split}"] for m in odd_modes],  key=lambda x: x["TR"])
            t = np.array(best_e["t"]); o = np.array(best_e["obs"])
            me = np.array(best_e["mod"]); mo = np.array(best_o["mod"])
            m_tr = (t < 2000.0) if split == "2000_2026" else ((t < 1975.0) | (t >= 1995.0))
            m_ho = ~m_tr
            X = np.column_stack([np.ones_like(t), me, mo])
            A = X[m_tr].T @ X[m_tr] + 5.0 * np.eye(3); A[0, 0] -= 5.0
            w = np.linalg.solve(A, X[m_tr].T @ o[m_tr])
            ph = X @ w
            h_tr, h_ho = corr(o[m_tr], ph[m_tr]), corr(o[m_ho], ph[m_ho])
            hybrids[f"{idx_name}_{split}"] = {
                "best_even_tr_selected": best_e["mode"], "best_odd_tr_selected": best_o["mode"],
                "weights": w.tolist(), "TR": h_tr, "HO": h_ho,
                "t": t.tolist(), "obs": o.tolist(), "mod": ph.tolist(),
            }
            print(f"    [HYBR] {best_e['mode']}+{best_o['mode']} (TR-sel) | TR={h_tr:+.3f}  HO={h_ho:+.3f}")

    out_path = OUT / "pna_sam_compatibility.json"
    out_path.write_text(json.dumps({"runs": res_map, "hybrids": hybrids}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
