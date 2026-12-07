#!/usr/bin/env python3
"""
Fit amo.dat (Atlantic Multidecadal Oscillation, 1882-2022.58) using the purely emergent
~120-yr M_t cross-term X_mt = delta((a/r)^3) * delta(3*sin^2(dec) - 1) strobed by the
annual impulse comb P(t) and integrated at B8 = 0.995 (zero ad-hoc sinusoids).

Tests:
  1. Pure emergent X_mt manifold alone (R_mt + 2 windings k, 2k -> 120 yr + 60 yr AMO arch!)
  2. MEEUS_MAIN (NM=2) baseline vs MEEUS_MAIN + X_mt (TREND=FALSE & TRUE)
  3. MEEUS_R3   (NM=2) baseline vs MEEUS_R3   + X_mt (TREND=FALSE & TRUE)
  4. Forward OOS (Train 1882-2000 -> HO 2000-2022), Backcast OOS (Train 1950-2022 -> OOB 1882-1950),
     and 14-fold rolling 10-yr OOS CV (1882-2022) with circular-shift Z-scores!
"""
import json
import re
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/amo_mt_crossterm"
OUT_DIR.mkdir(parents=True, exist_ok=True)
AMO_DAT = ROOT / "Dec2026/data/amo.dat"
MAIN_PARAMS = json.loads((ROOT / "Dec2026/soi_xlsm_equiv/xlsm_main_params.json").read_text())
ZONAL_ADB = Path("/home/paul/gemini/gem-lte-core/src/gem-zonal.adb").read_text()


def parse_ada_terms(name):
    m = re.search(rf"{name}\s*:\s*constant Terms\s*:=\s*\((.*?)\);", ZONAL_ADB, re.S)
    rows = re.findall(r"\(\(([^)]+)\),\s*([-0-9.E+]+),\s*(True|False)\)", m.group(1))
    mu = np.array([[int(x) for x in r[0].split(",")] for r in rows], dtype=float)
    c  = np.array([float(r[1]) for r in rows], dtype=float)
    return mu, c


LON_MU, LON_C = parse_ada_terms("Lon")
LAT_MU, LAT_C = parse_ada_terms("Lat")
DST_MU, DST_C = parse_ada_terms("Dist")


def lunar_rd_vec(jd):
    D2R = np.pi / 180.0
    T = (jd - 2451545.0) / 36525.0
    L  = 218.3164477 + (481267.88123421 + (-0.0015786 + (1.85584e-6 - 1.53388e-8 * T) * T) * T) * T
    M  = 357.5291092 + (35999.0502909 + (-0.0001536 - 4.0833e-8 * T) * T) * T
    Mm = 134.9633964 + (477198.8675055 + (0.0087414 + (1.43741e-6 - 6.7972e-8 * T) * T) * T) * T
    DD = 297.8501921 + (445267.1114034 + (-1.8819e-3 + (1.831945e-6 - 8.84447e-9 * T) * T) * T) * T
    FF = 93.272095 + (483202.0175233 + (-0.0036539 + (-2.8361e-7 + 1.15833e-9 * T) * T) * T) * T
    A1 = 119.75 + 131.849 * T
    A2 = 53.09 + 479264.290 * T
    A3 = 313.45 + 481266.484 * T
    Eps = (23.43929111 + (-0.0130041667 + (-1.638889e-7 + 5.036111e-7 * T) * T) * T) * D2R
    E = 1.0 - (0.002516 + 0.0000074 * T) * T
    V = np.vstack([DD, M, Mm, FF, A1, A2, A3, L]) * D2R

    def eval_s(mu, c, use_sin):
        ang = mu @ V
        ef = E[None, :] ** np.abs(mu[:, 1:2])
        fn = np.sin(ang) if use_sin else np.cos(ang)
        return np.sum(ef * c[:, None] * fn, axis=0)

    Lam = (L + eval_s(LON_MU, LON_C, True)) * D2R
    Bet = eval_s(LAT_MU, LAT_C, True) * D2R
    Dist_Km = 385000.56 + eval_s(DST_MU, DST_C, False)
    SDec = np.sin(Bet) * np.cos(Eps) + np.cos(Bet) * np.sin(Eps) * np.sin(Lam)
    Dec = np.arcsin(np.clip(SDec, -1.0, 1.0))
    return Dist_Km, Dec


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def detrend(t, y):
    c = np.polyfit(t, y, 1)
    return y - np.polyval(c, t)


def ma12(y):
    k = np.ones(12) / 12.0
    return np.convolve(np.pad(y, (6, 5), mode="edge"), k, mode="valid")[:len(y)]


def bp_gt25(y):
    y0 = y - np.mean(y)
    f = np.fft.rfftfreq(len(y0), d=1.0 / 12.0)
    s = np.fft.rfft(y0)
    s[(f == 0) | (f > 1.0 / 25.0)] = 0
    return np.fft.irfft(s, n=len(y0))


def iir_ar1(x, b8):
    y = np.zeros_like(x)
    for i in range(1, len(x)):
        y[i] = b8 * y[i - 1] + x[i]
    return y


def circ_shift_z(x, y, n_null=120):
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    r0 = corr(xv, yv)
    n = len(xv)
    max_yr = n // 12
    shifts = [12 * k for k in range(2, max(3, max_yr - 1))]
    if len(shifts) > n_null:
        idxs = np.linspace(0, len(shifts) - 1, n_null).astype(int)
        shifts = [shifts[i] for i in idxs]
    nulls = [corr(xv, np.roll(yv, s)) for s in shifts]
    mu = float(np.mean(nulls)); sd = float(np.std(nulls) + 1e-9)
    return r0, (r0 - mu) / sd


def fit_ols(t, obs, cols, m_tr, trend=False):
    Xcols = [np.ones(len(t))]
    if trend:
        Xcols.append((t - 1950.0) / 100.0)
    Xcols.extend(cols)
    X = np.column_stack(Xcols)
    w, _, _, _ = np.linalg.lstsq(X[m_tr], obs[m_tr], rcond=None)
    return X @ w, w


def build_r_mt(t, ydays, b8=0.995, spinup_yr=1820.0):
    """Build steady-state emergent M_t manifold with 60-yr spinup before 1880."""
    n_pre = int(round((t[0] - spinup_yr) * 12))
    t_pre = t[0] - np.arange(n_pre, 0, -1) / 12.0
    t_ext = np.concatenate([t_pre, t])
    jd = 2451544.5 + (t_ext - 2000.0) * ydays
    dist, dec = lunar_rd_vec(jd)
    rm3 = (385000.56 / dist) ** 3
    hm  = 3.0 * (np.sin(dec) ** 2) - 1.0
    x_mt = (rm3 - np.mean(rm3)) * (hm - np.mean(hm))
    P_comb = 5.3159 * (np.abs(np.sin(np.pi * (t_ext - 0.869788))) ** 366.528)
    r_ext = iir_ar1(x_mt * P_comb, b8)
    r = r_ext[n_pre:]
    return (r - np.mean(r)) / np.std(r)


def main():
    amo_arr = np.loadtxt(AMO_DAT)
    t_amo, amo_raw = amo_arr[:, 0], amo_arr[:, 1]

    # Align onto PDO Ada manifold grid (1880.0 - 2022.083) so we have exact F_main and F_r3
    a_m = np.loadtxt(ROOT / "Dec2026/pdo_meeus/ada_main_nm2/lte_results.csv", delimiter=",")
    a_r = np.loadtxt(ROOT / "Dec2026/pdo_meeus/ada_r3_nm2/lte_results.csv", delimiter=",")
    t = a_m[:, 0]
    F_main = a_m[:, 3]
    F_r3   = a_r[:, 3]
    amo = np.interp(t, t_amo, amo_raw)

    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_ho = (t >= 2000.0)
    m_all = t >= 1882.0
    m_bc_tr = (t >= 1950.0)
    m_bc_ho = (t >= 1882.0) & (t < 1950.0)

    tr_r2 = corr(t[m_all], amo[m_all]) ** 2 * 100.0
    print(f"=== EMERGENT M_t CROSS-TERM FIT ON amo.dat (1882-2022, Trend R^2 = {tr_r2:.1f}%) ===")

    # Build steady-state emergent M_t manifolds for 3 clocks
    r_mts = {
        "trop121": build_r_mt(t, 365.2422),
        "prod127": build_r_mt(t, 365.2422484 + 0.00405305),
        "jul133":  build_r_mt(t, 365.25),
    }

    k_main_2 = [float(w[1]) for w in MAIN_PARAMS["windings_BCD"][:2]]
    k_r3_2   = [2.0 * np.pi * x for x in [1.81571836166875, 6.44275142042885]]
    c_main = [F_main, np.sin(k_main_2[0]*F_main), np.cos(k_main_2[0]*F_main),
              np.sin(k_main_2[1]*F_main), np.cos(k_main_2[1]*F_main)]
    c_r3   = [F_r3,   np.sin(k_r3_2[0]*F_r3),     np.cos(k_r3_2[0]*F_r3),
              np.sin(k_r3_2[1]*F_r3),     np.cos(k_r3_2[1]*F_r3)]

    def mt_basis(r_mt, k_mt):
        return [r_mt, np.sin(k_mt * r_mt), np.cos(k_mt * r_mt),
                np.sin(2.0 * k_mt * r_mt), np.cos(2.0 * k_mt * r_mt)]

    # Tune single winding wavenumber k_mt on 1882-2000 for pure X_mt (zero ENSO!)
    print("\n--- 1. PURE EMERGENT X_mt ALONE (ZERO ENSO MANIFOLD, ZERO AD-HOC SINUSOIDS) ---")
    pure_res = {}
    for tag, r_mt in r_mts.items():
        for trnd in [False, True]:
            def obj(k_val):
                p, _ = fit_ols(t, amo, mt_basis(r_mt, k_val), m_tr, trend=trnd)
                return -corr(amo[m_tr], p[m_tr])
            opt = minimize_scalar(obj, bounds=(0.5, 3.0), method="bounded")
            k_opt = float(opt.x)
            pred, _ = fit_ols(t, amo, mt_basis(r_mt, k_opt), m_tr, trend=trnd)
            p_bc, _ = fit_ols(t, amo, mt_basis(r_mt, k_opt), m_bc_tr, trend=trnd)

            r_tr = corr(amo[m_tr], pred[m_tr])
            r_ho, z_ho = circ_shift_z(amo[m_ho], pred[m_ho])
            r_ho_d = corr(detrend(t[m_ho], amo[m_ho]), detrend(t[m_ho], pred[m_ho]))
            r_all = corr(amo[m_all], pred[m_all])
            r_12_tr = corr(ma12(amo)[m_tr], ma12(pred)[m_tr])
            r_12_ho = corr(ma12(amo)[m_ho], ma12(pred)[m_ho])
            r_md = corr(bp_gt25(amo[m_all]), bp_gt25(pred[m_all]))
            r_bc = corr(amo[m_bc_ho], p_bc[m_bc_ho])
            r_bc12 = corr(ma12(amo)[m_bc_ho], ma12(p_bc)[m_bc_ho])

            key = f"pure_{tag}_T{int(trnd)}"
            print(f"  {key:<18s} (k={k_opt:.2f}) | TR={r_tr:+.3f} HO={r_ho:+.3f} (detr {r_ho_d:+.3f}, Z={z_ho:+.1f}σ) "
                  f"| 12m TR/HO={r_12_tr:+.3f}/{r_12_ho:+.3f} | MD>25={r_md:+.3f} | Backcast 1882-1950={r_bc:+.3f} (12m {r_bc12:+.3f})")
            pure_res[key] = {
                "k_mt": k_opt, "TR": r_tr, "HO": r_ho, "HO_detr": r_ho_d, "HO_Z": z_ho,
                "Full": r_all, "TR_12m": r_12_tr, "HO_12m": r_12_ho, "MD25": r_md,
                "Backcast_raw": r_bc, "Backcast_12m": r_bc12,
                "pred": pred.tolist(), "pred_bc": p_bc.tolist(),
            }

    # 2. Combined MEEUS_MAIN & MEEUS_R3 + Emergent X_mt (using trop121 with k_opt from pure_trop121_T0)
    print("\n--- 2. MEEUS_MAIN & MEEUS_R3 BASELINE vs + EMERGENT X_mt(trop121) ON amo.dat ---")
    r_mt = r_mts["trop121"]
    k_use = pure_res["pure_trop121_T0"]["k_mt"]
    c_mt = mt_basis(r_mt, k_use)

    comb_res = {}
    for name, cols, trnd in [
        ("MEEUS_MAIN_Base_F",      c_main,        False),
        ("MEEUS_MAIN_Base_T",      c_main,        True),
        ("MEEUS_MAIN_plus_Xmt_F",  c_main + c_mt, False),
        ("MEEUS_MAIN_plus_Xmt_T",  c_main + c_mt, True),
        ("MEEUS_R3_Base_F",        c_r3,          False),
        ("MEEUS_R3_Base_T",        c_r3,          True),
        ("MEEUS_R3_plus_Xmt_F",    c_r3 + c_mt,   False),
        ("MEEUS_R3_plus_Xmt_T",    c_r3 + c_mt,   True),
    ]:
        pred, _ = fit_ols(t, amo, cols, m_tr, trend=trnd)
        r_tr = corr(amo[m_tr], pred[m_tr])
        r_ho, z_ho = circ_shift_z(amo[m_ho], pred[m_ho])
        r_ho_d = corr(detrend(t[m_ho], amo[m_ho]), detrend(t[m_ho], pred[m_ho]))
        r_12_tr = corr(ma12(amo)[m_tr], ma12(pred)[m_tr])
        r_12_ho = corr(ma12(amo)[m_ho], ma12(pred)[m_ho])
        r_md = corr(bp_gt25(amo[m_all]), bp_gt25(pred[m_all]))
        # 14-fold rolling OOS CV (1882-2022)
        edges = list(range(1882, 2022, 10)) + [2023]
        oos = np.full(len(t), np.nan)
        pos = 0
        folds = []
        for y0, y1 in zip(edges[:-1], edges[1:]):
            mv = (t >= y0) & (t < y1)
            mt = m_all & (~mv)
            pf, _ = fit_ols(t, amo, cols, mt, trend=trnd)
            oos[mv] = pf[mv]
            rf = corr(amo[mv], pf[mv])
            if rf > 0: pos += 1
            folds.append({"decade": f"{y0}-{y1}", "r": rf})
        mv_all = np.isfinite(oos)
        cv_r, cv_z = circ_shift_z(amo[mv_all], oos[mv_all])
        cv_12 = corr(ma12(amo[mv_all]), ma12(oos[mv_all]))

        print(f"  {name:<23s} | TR={r_tr:+.3f} HO={r_ho:+.3f} (detr {r_ho_d:+.3f}) | 12m TR/HO={r_12_tr:+.3f}/{r_12_ho:+.3f} "
              f"| MD>25={r_md:+.3f} | 140y CV={cv_r:+.3f} (12m {cv_12:+.3f}, Z={cv_z:+.1f}σ, {pos}/14)")
        comb_res[name] = {
            "TR": r_tr, "HO": r_ho, "HO_detr": r_ho_d, "HO_Z": z_ho,
            "TR_12m": r_12_tr, "HO_12m": r_12_ho, "MD25": r_md,
            "CV_raw": cv_r, "CV_12m": cv_12, "CV_Z": cv_z, "CV_pos": pos, "folds": folds,
            "pred": pred.tolist(),
        }

    out = {
        "t": t.tolist(),
        "amo": amo.tolist(),
        "r_mt_trop121": r_mt.tolist(),
        "pure_res": pure_res,
        "comb_res": comb_res,
    }
    out_path = OUT_DIR / "amo_mt_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
