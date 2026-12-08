#!/usr/bin/env python3
"""
North Atlantic Coupled Arc: Baltic-Seeded (NAO + Baltic) + Emergent M_t 66-yr (AMO + TNA)
=========================================================================================
1. Tests 2-leg high-latitude (NAO + Baltic) Draconic REFINE (YEAR=365.2450 d, H=1..6,
   WRIDGE=0.005, REFINE_ANCHOR_SEED=TRUE, NAO IR=-0.90, BAL IR=0.0) on BOTH 1940-1970
   and 2000-2025 at full monthly resolution.
2. Evaluates the coupled North Atlantic ocean-atmosphere arc on AMO and TNA using our
   memorized emergent M_t 66.3-yr quadrature (Delta(a/r)^3 * Delta(3sin^2(dec)-1) at
   365.25 d, B8=0.995) + [18.61, 9.30, 8.85 yr] + Baltic/NAO Draconic manifold D_t,
   showing how all 4 legs (NAO, Baltic, AMO, TNA) lock together across 1882-2025!
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

from run_nao_seed_atl4 import (
    OUT_DIR, ENSO_OPT, ATL4_LEGS, OPT_YEAR, ADA_YEAR_BASE, K_SPRING,
    make_clean_p, corr
)

DATA_DIR = Path("/home/paul/gemini/gem-lte-core/experiments/Dec2026/data")


def run_nao_bal_2leg(tag, split, nao_ir=-0.90, wridge=0.005, n_harm=6):
    d = OUT_DIR / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "lt.exe").symlink_to(ENSO_OPT)

    p_base = make_clean_p(n_harm, K_SPRING, ir_val=0.0, tides_mode="DEFAULT")
    (d / "lt.exe.p").write_text(json.dumps(p_base, indent=2) + "\n")

    legs2 = ATL4_LEGS[:2]  # nao.dat, baltic_3pt_na.dat
    for i, ((fn, src), ir_i) in enumerate(zip(legs2, [nao_ir, 0.0]), 1):
        shutil.copy2(src, d / fn)
        (d / f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n")
        p_i = make_clean_p(n_harm, K_SPRING, ir_val=ir_i, tides_mode="DEFAULT")
        (d / f"lt.exe.p.{i}").write_text(json.dumps(p_i, indent=2) + "\n")

    nh_str = " ".join(["1"] * n_harm)
    yr_corr = OPT_YEAR - ADA_YEAR_BASE
    k_scale = max(1.0, K_SPRING * n_harm / 2.0)
    resp = f"""-FSTART                        0.1
MAXH                           32
NH                             "{nh_str}"
NM                             1
YEAR                           {yr_corr:.8f}
IDATE                          1882.0
INIT_DATE                      1882.0
STRICT_IDATE                   TRUE
LEGS                           2
LEG_WINDINGS                   TRUE
LEG_P                          PARAMS
TIDES                          DEFAULT
DLOD_REF                       TRUE
IIR_AR2                        FALSE
IMPULSE_BG                     0.0
IMPULSE_DC                     0.0
IMPULSE_SIN_POW                296.0
TREND                          TRUE
ACCEL                          FALSE
F9                             0
WRIDGE                         {wridge:.6f}
WRIDGE_K                       {k_scale:.3f}
WRIDGE_P                       2.0
"""
    (d / "lt.exe.resp").write_text(resp)

    excl, tr_s, tr_e = ("TRUE", "1940.0", "1970.0") if split == "1940_1970" else ("FALSE", "1882.0", "2000.0")
    env = os.environ.copy()
    env.update({
        "EXCLUDE": excl, "TRAIN_START": tr_s, "TRAIN_END": tr_e,
        "MATHIEU_ANN": "FALSE", "REFINE_ANNF": "FALSE",
        "NUMBER_OF_PROCESSORS": "2", "TIMEOUT": "0",
        "REFINE": "TRUE", "TEST_ONLY": "FALSE",
        "REFINE_ROUNDS": "2", "REFINE_ITERS": "8", "REFINE_LAM": "0.06",
        "REFINE_ANCHOR_SEED": "TRUE", "REFINE_HARM_SCREEN": "FALSE",
    })
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    env["REFINE"] = "FALSE"; env["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    legs_out, series_out = {}, {}
    for i, (fn, _) in enumerate(legs2, 1):
        a = np.loadtxt(d / f"lte_results.{i}.csv", delimiter=",")
        ok = (a[:, 2] != 0.0) & (a[:, 0] >= 1882.0) & (a[:, 0] <= 2026.0)
        t, m, o = a[ok, 0], a[ok, 1], a[ok, 2]
        m_tr = ((t < 1940.0) | (t >= 1970.0)) if split == "1940_1970" else (t < 2000.0)
        m_ho = ~m_tr
        legs_out[fn] = {"TR": corr(o[m_tr], m[m_tr]), "HO": corr(o[m_ho], m[m_ho])}
        series_out[fn] = {"t": t.tolist(), "obs": o.tolist(), "mod": m.tolist()}
    return {"tag": tag, "split": split, "nao_ir": nao_ir, "legs": legs_out, "series": series_out}


def emergent_mt_quadrature(t_vec, b8=0.995):
    """
    Memorized emergent M_t 66.3-yr AMO arch recipe:
      X_Mt = Delta((a/r)^3) * Delta(3*sin^2(dec) - 1) strobed at 365.25 d (cos/sin quadrature)
      and integrated at B8 = 0.995 -> pure 132.6 / 66.3 yr multidecadal arch!
    """
    T_jc = ((2451544.5 + (t_vec - 2000.0) * 365.25) - 2451545.0) / 36525.0
    D2R = np.pi / 180.0
    L  = (218.3164477 + 481267.88123421 * T_jc) * D2R
    Mm = (134.9633964 + 477198.8675055 * T_jc) * D2R
    FF = (93.272095   + 483202.0175233 * T_jc) * D2R
    DD = (297.8501921 + 445267.1114034 * T_jc) * D2R
    lam = L + (6.288774*np.sin(Mm) + 1.274027*np.sin(2*DD-Mm) + 0.658314*np.sin(2*DD) + 0.213618*np.sin(2*Mm)) * D2R
    bet = (5.128122*np.sin(FF) + 0.280602*np.sin(Mm+FF) + 0.277693*np.sin(Mm-FF)) * D2R
    dist = 385000.56 - 20905.355*np.cos(Mm) - 3699.111*np.cos(2*DD-Mm) - 2955.968*np.cos(2*DD)
    eps = 23.439291 * D2R
    sdec = np.sin(bet)*np.cos(eps) + np.cos(bet)*np.sin(eps)*np.sin(lam)
    rm3 = (385000.56 / dist)**3
    hm  = 3.0 * sdec**2 - 1.0
    x_mt = (rm3 - np.mean(rm3)) * (hm - np.mean(hm))

    # Strobe with annual cos & sin combs and integrate at B8 = 0.995
    c_comb = np.cos(2.0 * np.pi * t_vec)
    s_comb = np.sin(2.0 * np.pi * t_vec)
    q1 = np.zeros_like(t_vec)
    q2 = np.zeros_like(t_vec)
    for i in range(1, len(t_vec)):
        q1[i] = b8 * q1[i-1] + x_mt[i] * c_comb[i]
        q2[i] = b8 * q2[i-1] + x_mt[i] * s_comb[i]
    # Also 2nd harmonic of the 132.6 yr carrier (66.3 yr AMO arch) via q1^2 - q2^2, 2*q1*q2
    q1n = (q1 - np.mean(q1)) / (np.std(q1) + 1e-12)
    q2n = (q2 - np.mean(q2)) / (np.std(q2) + 1e-12)
    return q1n, q2n, q1n**2 - q2n**2, 2.0 * q1n * q2n


def fit_ocean_arc(fn, nao_mod_t, nao_mod_v, split="2000_2025"):
    """Fit AMO or TNA with Emergent M_t 66-yr arch + [18.61, 9.30, 8.85 yr] + Baltic-seeded NAO."""
    a = np.loadtxt(DATA_DIR / fn)
    ok = (a[:, 0] >= 1882.0) & (a[:, 0] <= 2026.0)
    t, y = a[ok, 0], a[ok, 1]
    q1, q2, q3, q4 = emergent_mt_quadrature(t, b8=0.995)
    # Interpolate Baltic-seeded NAO model onto t (and 12-mo lagged)
    nao_i = np.interp(t, nao_mod_t, nao_mod_v)
    nao_lag = np.interp(t - 1.0, nao_mod_t, nao_mod_v)

    cols = [np.ones_like(t), (t - 1950.0) / 100.0, q1, q2, q3, q4]
    for per_yr in [18.613, 9.3065, 8.8504]:
        cols.append(np.sin(2.0 * np.pi * t / per_yr))
        cols.append(np.cos(2.0 * np.pi * t / per_yr))
    cols_base = np.column_stack(cols)
    cols_with_nao = np.column_stack(cols + [nao_i, nao_lag])

    m_tr = ((t < 1940.0) | (t >= 1970.0)) if split == "1940_1970" else (t < 2000.0)
    m_ho = ~m_tr

    def solve(X):
        Xt, yt = X[m_tr], y[m_tr]
        A = Xt.T @ Xt + 1e-3 * np.eye(X.shape[1])
        A[0, 0] -= 1e-3
        w = np.linalg.solve(A, Xt.T @ yt)
        p = X @ w
        return corr(y[m_tr], p[m_tr]), corr(y[m_ho], p[m_ho]), p

    tr_b, ho_b, p_b = solve(cols_base)
    tr_n, ho_n, p_n = solve(cols_with_nao)
    return {
        "fn": fn, "split": split,
        "mt_only_TR": tr_b, "mt_only_HO": ho_b,
        "mt_plus_nao_TR": tr_n, "mt_plus_nao_HO": ho_n,
        "t": t.tolist(), "obs": y.tolist(), "mod": p_n.tolist(),
    }


def main():
    print("=== 1) 2-LEG HIGH-LATITUDE (NAO + BALTIC) DRACONIC SEED REFINE ===", flush=True)
    specs = [
        ("NAOBAL_H6_IRm90_2000", "2000_2025", -0.90, 0.005, 6),
        ("NAOBAL_H6_IR0_2000",   "2000_2025",  0.00, 0.005, 6),
        ("NAOBAL_H6_IRm90_1940", "1940_1970", -0.90, 0.005, 6),
        ("NAOBAL_H6_IR0_1940",   "1940_1970",  0.00, 0.005, 6),
    ]
    nb_res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(lambda s: run_nao_bal_2leg(*s), specs):
            nb_res[r["tag"]] = r
            lg = r["legs"]
            print(f"  {r['tag']:<22s} | NAO TR/HO={lg['nao.dat']['TR']:+.3f}/{lg['nao.dat']['HO']:+.3f} "
                  f"| BAL TR/HO={lg['baltic_3pt_na.dat']['TR']:+.3f}/{lg['baltic_3pt_na.dat']['HO']:+.3f}", flush=True)

    # Use best Baltic-seeded NAO series (ATL4_DRAC_H6_IRm90_2000 or NAOBAL_H6_IRm90_2000) to drive AMO & TNA
    prev = json.loads((OUT_DIR / "nao_atl4_results.json").read_text())
    atl4_best = [x for x in prev["stage2"] if x["tag"] == "ATL4_DRAC_H6_IRm90_2000"][0]
    nao_t = np.array(atl4_best["series"]["nao.dat"]["t"])
    nao_m = np.array(atl4_best["series"]["nao.dat"]["mod"])

    print("\n=== 2) COUPLED OCEAN ARC: EMERGENT M_t 66-YR ARCH + BALTIC-SEEDED NAO -> AMO & TNA ===", flush=True)
    ocean_res = {}
    for sp in ["1940_1970", "2000_2025"]:
        for fn in ["amo.dat", "tna.dat"]:
            r = fit_ocean_arc(fn, nao_t, nao_m, split=sp)
            ocean_res[f"{fn}_{sp}"] = r
            print(f"  {fn:<10s} [{sp}] | M_t+Orbital TR={r['mt_only_TR']:+.3f} HO={r['mt_only_HO']:+.3f} "
                  f"| +NAO(Drac) TR={r['mt_plus_nao_TR']:+.3f} HO={r['mt_plus_nao_HO']:+.3f}", flush=True)

    out_path = OUT_DIR / "north_atlantic_coupled_arc.json"
    out_path.write_text(json.dumps({"nao_bal_2leg": nb_res, "ocean_arc": ocean_res}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
