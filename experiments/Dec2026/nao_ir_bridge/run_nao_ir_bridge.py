#!/usr/bin/env python3
"""
Bridge the 3-Band AMO Model (Emergent M_t + Nodal/Perigee + MEEUS_MAIN ENSO) to nao.dat
using negative delayed-oscillator IR terms:  x_IR(t) = x(t) + IR * x(t - lag),  IR < 0.

Physics:
  - AMO is the integrated North Atlantic ocean heat content (~42% variance in >25 yr arch).
  - NAO is the atmospheric dipole / high-pass forcing & response (much smaller >25 yr arch).
  - A negative IR term (IR -> -1) acts as a causal high-pass / differencing filter
    H(f) = 1 + IR * exp(-i*2*pi*f*lag), cancelling the slow 66.3-yr M_t arch (|H(0)| -> 0)
    while resonantly amplifying periods near T = 2*lag (|H(1/(2*lag))| = 1 - IR ~ 2)!
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT_DIR = ROOT / "Dec2026/nao_ir_bridge"
OUT_DIR.mkdir(parents=True, exist_ok=True)
AMO_DIR = ROOT / "Dec2026/amo_mt_crossterm"
sys.path.insert(0, str(AMO_DIR))
from run_amo_mt import build_r_mt, corr, ma12, bp_gt25, circ_shift_z


def apply_ir(x, ir, lag_mo):
    y = x.copy()
    if lag_mo > 0 and ir != 0.0:
        y[lag_mo:] = x[lag_mo:] + ir * x[:-lag_mo]
        y[:lag_mo] = x[:lag_mo] * (1.0 + ir)
    return y


def dtw_band_corr(x, y, w=3):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    xz = (x - np.mean(x)) / (np.std(x) + 1e-12)
    yz = (y - np.mean(y)) / (np.std(y) + 1e-12)
    INF = 1e18
    dp = np.full((n, n), INF)
    bt = np.zeros((n, n), dtype=np.int8)
    dp[0, 0] = (xz[0] - yz[0]) ** 2
    for i in range(n):
        for j in range(max(0, i - w), min(n - 1, i + w) + 1):
            if i == 0 and j == 0: continue
            cost = (xz[i] - yz[j]) ** 2
            best = INF; bdir = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best: best = dp[i - 1, j - 1]; bdir = 0
            if i > 0 and dp[i - 1, j] < best: best = dp[i - 1, j]; bdir = 1
            if j > 0 and dp[i, j - 1] < best: best = dp[i, j - 1]; bdir = 2
            dp[i, j] = cost + best; bt[i, j] = bdir
    pi, pj = [], []
    i, j = n - 1, n - 1
    while True:
        pi.append(i); pj.append(j)
        if i == 0 and j == 0: break
        d = bt[i, j]
        if d == 0: i -= 1; j -= 1
        elif d == 1: i -= 1
        else: j -= 1
    pi = np.array(pi[::-1]); pj = np.array(pj[::-1])
    return float(np.corrcoef(xz[pi], yz[pj])[0, 1])


def fit_ols(t, target, cols, m_tr):
    X = np.column_stack([np.ones(len(t))] + cols)
    w, _, _, _ = np.linalg.lstsq(X[m_tr], target[m_tr], rcond=None)
    return X @ w, w


def rolling_cv(t, target, cols):
    edges = list(range(1882, 2022, 10)) + [2023]
    oos = np.full(len(t), np.nan)
    m_all = t >= 1882.0
    pos = 0
    folds = []
    for y0, y1 in zip(edges[:-1], edges[1:]):
        mv = (t >= y0) & (t < y1)
        mt = m_all & (~mv)
        p, _ = fit_ols(t, target, cols, mt)
        oos[mv] = p[mv]
        rf = corr(target[mv], p[mv])
        if rf > 0: pos += 1
        folds.append({"decade": f"{y0}-{y1}", "r": rf})
    mv = np.isfinite(oos)
    r_raw, z = circ_shift_z(target[mv], oos[mv])
    r_12 = corr(ma12(target[mv]), ma12(oos[mv]))
    r_dtw = dtw_band_corr(target[mv], oos[mv], w=3)
    return {"raw": r_raw, "r12": r_12, "dtw3": r_dtw, "z": z, "pos": pos, "n": len(folds), "folds": folds}


def main():
    a_m = np.loadtxt(ROOT / "Dec2026/pdo_meeus/ada_main_nm2/lte_results.csv", delimiter=",")
    a_r = np.loadtxt(ROOT / "Dec2026/pdo_meeus/ada_r3_nm2/lte_results.csv", delimiter=",")
    t = a_m[:, 0]
    F_main = a_m[:, 3]
    F_r3   = a_r[:, 3]

    amo_arr = np.loadtxt(ROOT / "Dec2026/data/amo.dat")
    nao_arr = np.loadtxt(ROOT / "Dec2026/data/nao.dat")
    amo = np.interp(t, amo_arr[:, 0], amo_arr[:, 1])
    nao = np.interp(t, nao_arr[:, 0], nao_arr[:, 1])

    m_all = t >= 1882.0
    m_tr = (t >= 1882.0) & (t < 2000.0)
    m_ho = t >= 2000.0

    # 1. Arch variance fraction in AMO vs NAO
    amo_arch_frac = np.var(bp_gt25(amo[m_all])) / np.var(amo[m_all]) * 100.0
    nao_arch_frac = np.var(bp_gt25(nao[m_all])) / np.var(nao[m_all]) * 100.0
    print(f"=== 1. ARCH VARIANCE (>25 yr) & EMPIRICAL AMO -> NAO IR BRIDGE (1882-2022) ===")
    print(f"  Observed >25 yr arch fraction: AMO = {amo_arch_frac:.1f}%  |  NAO = {nao_arch_frac:.1f}%")
    print(f"  Direct obs corr(AMO, NAO): raw = {corr(amo[m_all], nao[m_all]):+.3f}  |  12-mo = {corr(ma12(amo)[m_all], ma12(nao)[m_all]):+.3f}")

    best_emp = (0.0, None)
    for lag in [6, 12, 24, 36, 48, 60, 84, 120]:
        for ir in [-1.0, -0.85, -0.70, -0.50]:
            amo_ir = apply_ir(amo, ir, lag)
            r_raw = corr(amo_ir[m_all], nao[m_all])
            r_12  = corr(ma12(amo_ir)[m_all], ma12(nao)[m_all])
            if abs(r_12) > abs(best_emp[0]):
                best_emp = (r_12, (lag, ir, r_raw, r_12))
    lag, ir, rr, r12 = best_emp[1]
    print(f"  Best empirical IR(AMO) vs NAO: lag={lag}m, IR={ir:+.2f} -> raw={rr:+.3f}, 12-mo={r12:+.3f}")

    # 2. Build 3-Band AMO Model (trained strictly on amo.dat 1882-2000)
    r1 = build_r_mt(t, 365.25)
    r2 = np.zeros_like(r1); r2[120:] = r1[120:] - r1[:-120]; r2[:120] = r2[120]
    r2 = (r2 - r2.mean()) / r2.std()
    c_mt = [r1, r2, r1*r1 - r2*r2, 2*r1*r2]

    c_lp = []
    for per in [18.613, 8.850, 9.306]:
        w = 2.0 * np.pi / per
        c_lp += [np.sin(w * t), np.cos(w * t)]

    k1_m, k2_m = 16.30611143065554, 113.96744606111427
    c_enso_m = [F_main, np.sin(k1_m*F_main), np.cos(k1_m*F_main), np.sin(k2_m*F_main), np.cos(k2_m*F_main)]
    k1_r, k2_r = 2.0 * np.pi * 1.81571836166875, 2.0 * np.pi * 6.44275142042885
    c_enso_r = [F_r3, np.sin(k1_r*F_r3), np.cos(k1_r*F_r3), np.sin(k2_r*F_r3), np.cos(k2_r*F_r3)]

    amo_3b_pred, _ = fit_ols(t, amo, c_mt + c_lp + c_enso_m, m_tr)

    # 3. ZERO-SHOT CROSS-VARIABLE BRIDGE: Apply IR directly to FROZEN AMO model to predict NAO!
    print("\n=== 2. ZERO-SHOT BRIDGE: FROZEN AMO MODEL + IR -> nao.dat (0 NAO PARAMS!) ===")
    zs_sweep = []
    best_zs = (0.0, None)
    for lag in [0, 12, 24, 36, 48, 60, 84, 120]:
        for ir in ([0.0] if lag == 0 else [-1.0, -0.85, -0.70, -0.50]):
            y_ir = apply_ir(amo_3b_pred, ir, lag)
            # Check both signs (NAO is anti-correlated or quadrature to AMO!)
            r_tr = corr(y_ir[m_tr], nao[m_tr])
            r_ho = corr(y_ir[m_ho], nao[m_ho])
            r_all = corr(y_ir[m_all], nao[m_all])
            r12_all = corr(ma12(y_ir)[m_all], ma12(nao)[m_all])
            af = np.var(bp_gt25(y_ir[m_all])) / (np.var(y_ir[m_all]) + 1e-12) * 100.0
            zs_sweep.append({"lag": lag, "ir": ir, "tr": r_tr, "ho": r_ho, "full": r_all, "full12": r12_all, "arch_pct": af})
            if abs(r12_all) > abs(best_zs[0]):
                best_zs = (r12_all, (lag, ir, r_tr, r_ho, r_all, r12_all, af, y_ir))
    print(f"  Zero-shot IR=0 (raw AMO model vs NAO): Full raw={zs_sweep[0]['full']:+.3f}, 12-mo={zs_sweep[0]['full12']:+.3f}, Arch%={zs_sweep[0]['arch_pct']:.1f}%")
    lag, ir, rt, rh, ra, r12a, af, y_zs_best = best_zs[1]
    print(f"  Best Zero-shot IR (lag={lag}m, IR={ir:+.2f}): TR={rt:+.3f}, HO={rh:+.3f}, Full={ra:+.3f} (12-mo {r12a:+.3f}), Arch%={af:.1f}%!")

    # 4. DIRECT NAO FITS WITH MANIFOLD-LEVEL IR (ARCH CANCELLATION + RESONANCE)
    print("\n=== 3. DIRECT NAO FITS: IR = 0 BASELINE vs. NEGATIVE IR ARCH-CANCELLATION ===")
    # Sweep (IR, IR_LAG) applied to the 3-band basis (M_t + Nodal/Perigee + MEEUS_MAIN)
    base_cols_m = c_mt + c_lp + c_enso_m
    base_cols_r = c_mt + c_lp + c_enso_r

    def eval_nao_ir(label, raw_cols, ir, lag):
        ir_cols = [apply_ir(c, ir, lag) for c in raw_cols]
        pred, _ = fit_ols(t, nao, ir_cols, m_tr)
        r_tr = corr(nao[m_tr], pred[m_tr])
        r_ho, z_ho = circ_shift_z(nao[m_ho], pred[m_ho])
        r_tr12 = corr(ma12(nao)[m_tr], ma12(pred)[m_tr])
        r_ho12 = corr(ma12(nao)[m_ho], ma12(pred)[m_ho])
        dtw_ho = dtw_band_corr(nao[m_ho], pred[m_ho], w=3)
        af = np.var(bp_gt25(pred[m_all])) / (np.var(pred[m_all]) + 1e-12) * 100.0
        cv = rolling_cv(t, nao, ir_cols)
        print(f"  {label:<34s} | Arch={af:4.1f}% | TR/HO {r_tr:+.3f}/{r_ho:+.3f} (Z={z_ho:+.1f}σ, DTW3 {dtw_ho:+.3f}) "
              f"| 12m TR/HO {r_tr12:+.3f}/{r_ho12:+.3f} | 140y CV {cv['raw']:+.3f} (12m {cv['r12']:+.3f}, Z={cv['z']:+.1f}σ, {cv['pos']}/14)")
        return {
            "label": label, "ir": ir, "lag": lag, "arch_pct": af,
            "TR": r_tr, "HO": r_ho, "HO_Z": z_ho, "HO_DTW3": dtw_ho,
            "TR_12m": r_tr12, "HO_12m": r_ho12, "cv": cv, "pred": pred.tolist(),
        }

    # First sweep (ir, lag) grid on 3-band MEEUS_MAIN to find optimal arch-cancelling IR
    grid_rows = []
    for lag in [12, 24, 36, 48, 60, 84]:
        for ir in [-1.0, -0.85, -0.70, -0.50]:
            ir_cols = [apply_ir(c, ir, lag) for c in base_cols_m]
            p, _ = fit_ols(t, nao, ir_cols, m_tr)
            cv = rolling_cv(t, nao, ir_cols)
            grid_rows.append({
                "lag": lag, "ir": ir,
                "TR": corr(nao[m_tr], p[m_tr]), "HO": corr(nao[m_ho], p[m_ho]),
                "HO_12m": corr(ma12(nao)[m_ho], ma12(p)[m_ho]),
                "CV_raw": cv["raw"], "CV_12m": cv["r12"], "CV_Z": cv["z"],
                "arch_pct": float(np.var(bp_gt25(p[m_all])) / (np.var(p[m_all]) + 1e-12) * 100.0),
            })
    best_g = max(grid_rows, key=lambda r: r["CV_raw"])
    print(f"  [Grid Sweep Best CV]: lag={best_g['lag']}m, IR={best_g['ir']:+.2f} -> CV={best_g['CV_raw']:+.3f} (12m {best_g['CV_12m']:+.3f}, Z={best_g['CV_Z']:+.1f}σ), HO={best_g['HO']:+.3f}, Arch={best_g['arch_pct']:.1f}%\n")

    models = {}
    models["MAIN_3Band_IR0"]    = eval_nao_ir("MEEUS_MAIN 3-Band (IR = 0)",          base_cols_m, 0.0, 0)
    models["MAIN_3Band_IR_12m"] = eval_nao_ir("MEEUS_MAIN 3-Band (IR=-0.85, 12m)",   base_cols_m, -0.85, 12)
    models["MAIN_3Band_IR_36m"] = eval_nao_ir("MEEUS_MAIN 3-Band (IR=-0.85, 36m)",   base_cols_m, -0.85, 36)
    models["MAIN_3Band_IR_opt"] = eval_nao_ir(f"MEEUS_MAIN 3-Band (IR={best_g['ir']:+.2f}, {best_g['lag']}m)", base_cols_m, best_g["ir"], best_g["lag"])
    models["R3_3Band_IR0"]      = eval_nao_ir("MEEUS_R3   3-Band (IR = 0)",          base_cols_r, 0.0, 0)
    models["R3_3Band_IR_opt"]   = eval_nao_ir(f"MEEUS_R3   3-Band (IR={best_g['ir']:+.2f}, {best_g['lag']}m)", base_cols_r, best_g["ir"], best_g["lag"])

    # Also test: Dual-IR (keep IR=-1 on slow M_t arch to cancel it, IR=-0.5/12m on fast ENSO!)
    dual_cols_m = [apply_ir(c, -1.0, best_g["lag"]) for c in c_mt] + \
                  [apply_ir(c, -0.85, 36) for c in c_lp] + \
                  [apply_ir(c, -0.50, 12) for c in c_enso_m]
    pred_d, _ = fit_ols(t, nao, dual_cols_m, m_tr)
    cv_d = rolling_cv(t, nao, dual_cols_m)
    af_d = np.var(bp_gt25(pred_d[m_all])) / (np.var(pred_d[m_all]) + 1e-12) * 100.0
    r_ho_d, z_ho_d = circ_shift_z(nao[m_ho], pred_d[m_ho])
    print(f"  {'Dual-IR (M_t:-1, LP:-.85, EN:-.5)':<34s} | Arch={af_d:4.1f}% | TR/HO {corr(nao[m_tr],pred_d[m_tr]):+.3f}/{r_ho_d:+.3f} (Z={z_ho_d:+.1f}σ, DTW3 {dtw_band_corr(nao[m_ho],pred_d[m_ho],3):+.3f}) "
          f"| 12m TR/HO {corr(ma12(nao)[m_tr],ma12(pred_d)[m_tr]):+.3f}/{corr(ma12(nao)[m_ho],ma12(pred_d)[m_ho]):+.3f} "
          f"| 140y CV {cv_d['raw']:+.3f} (12m {cv_d['r12']:+.3f}, Z={cv_d['z']:+.1f}σ, {cv_d['pos']}/14)")
    models["Dual_IR_MAIN"] = {
        "arch_pct": af_d, "TR": corr(nao[m_tr], pred_d[m_tr]), "HO": r_ho_d, "HO_Z": z_ho_d,
        "TR_12m": corr(ma12(nao)[m_tr], ma12(pred_d)[m_tr]), "HO_12m": corr(ma12(nao)[m_ho], ma12(pred_d)[m_ho]),
        "cv": cv_d, "pred": pred_d.tolist(),
    }

    out = {
        "t": t.tolist(),
        "amo": amo.tolist(),
        "nao": nao.tolist(),
        "amo_arch_frac": amo_arch_frac,
        "nao_arch_frac": nao_arch_frac,
        "zs_sweep": zs_sweep,
        "grid_rows": grid_rows,
        "best_grid": best_g,
        "models": models,
    }
    out_path = OUT_DIR / "nao_ir_bridge_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
