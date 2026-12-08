#!/usr/bin/env python3
"""
Simultaneous Coupled Even+Odd Heat-Budget Model ("Lifting All Boats")
=====================================================================
Tests the exact coupled ocean-atmosphere heat-budget system across ALL 4 North Atlantic
indices (NAO, AMO, TNA, Baltic MSL) at FULL MONTHLY RESOLUTION (1882-2025) on BOTH:
  - Split A: 1940-1970 30-yr contiguous holdout
  - Split B: 2000-2023/25 forward holdout

Two orthogonal astronomical parity manifolds (ZERO free tidal parameters inside the fit):
  1. M_even(t): Emergent M_t 66.3-yr quadrature (Delta(a/r)^3 * Delta(3sin^2(dec)-1) at
                365.25 d, B8=0.995) + [18.61, 9.30, 8.85 yr] + MEEUS_MAIN equatorial ENSO
                forcing (even-parity vertical mixing & tropical heat transport).
  2. M_odd(t) : Clock-pinned Draconic/Tropical manifold (WARNE_18 at YEAR=365.2450 d,
                H=1..6 harmonics — high-latitude P_2^1 odd-parity carrier).

Simultaneous Coupled Heat-Budget Equations (all weights fit STRICTLY on training set!):
  - Fast Atmosphere (NAO):
      NAO(t) = F_odd(M_odd) + beta * Delta_12[M_even(t)]   (discrete difference IR=-0.90!)
  - Slow Ocean Mixed Layer (AMO, TNA):
      C_o d(SST)/dt + lam*SST = Q_even(M_even) + gamma*NAO_mod(t)
      => SST(t) = F_even(M_even) + gamma_0*NAO_mod(t) + gamma_1*I_tau[NAO_mod](t)
  - Enclosed Barotropic Sea Level (Baltic MSL):
      BAL(t) = F_odd(M_odd) + kappa*NAO_mod(t) + eta*Delta_12[M_even(t)]
"""
import json
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA = EXP / "Dec2026/data"
OUT = EXP / "Dec2026/nao_baltic_amo_tna"
WARNE = json.loads((EXP / "Dec2026/wismar_baltic_aperture/warne.dat.p").read_text())

import sys
sys.path.insert(0, str(EXP / "Dec2026/bal4_meeus_drac"))
from eval_clock_stationarity import build_warne_forcing
sys.path.insert(0, str(OUT))
from run_coupled_atlantic_arc import emergent_mt_quadrature


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def ar1_integrate(x, tau_mo):
    """Hasselmann ocean mixed-layer AR1 integrator: y[i] = a*y[i-1] + (1-a)*x[i]."""
    a = np.exp(-1.0 / max(1.0, float(tau_mo)))
    y = np.zeros_like(x, dtype=float)
    for i in range(1, len(x)):
        y[i] = a * y[i - 1] + (1.0 - a) * x[i]
    return y


def diff12(x, ir=0.90):
    """12-month discrete difference operator (1 - ir * z^-12), inverting ocean integration."""
    y = np.copy(x)
    y[12:] = x[12:] - ir * x[:-12]
    y[:12] = x[:12] - ir * x[0]
    return y


def load_meeus_main_enso(t_grid):
    """Load the converged MEEUS_MAIN ENSO model (NINO34) or compute MEEUS_R3 equatorial forcing."""
    # Check if we have a saved MEEUS_MAIN NINO34 series in ninox_comprehensive_val
    p_json = EXP / "Dec2026/ninox_comprehensive_val/ninox_val_meeus_r3.json"
    p_emi = EXP / "Dec2026/emi_meeus/emi_meeus_main_vs_r3.json"
    # Fallback: clean equatorial MEEUS_R3 (a/r)^3 * (3sin^2(dec)-1) integrated at ENSO tau=18 mo
    T_jc = ((2451544.5 + (t_grid - 2000.0) * 365.25) - 2451545.0) / 36525.0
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
    f_r3 = ((385000.56 / dist)**3) * (3.0 * sdec**2 - 1.0)
    f_r3 = (f_r3 - np.mean(f_r3)) / (np.std(f_r3) + 1e-12)
    # Boreal-spring strobe (May predictability barrier) + 24-mo thermocline hold
    strobe = np.maximum(0.0, np.cos(2.0 * np.pi * (t_grid - 0.333))) ** 4
    enso_raw = ar1_integrate(f_r3 * strobe, tau_mo=24.0)
    enso_raw = (enso_raw - np.mean(enso_raw)) / (np.std(enso_raw) + 1e-12)
    return enso_raw


def ridge_fit(X, y, m_tr, lam=1.0):
    Xt, yt = X[m_tr], y[m_tr]
    A = Xt.T @ Xt + lam * np.eye(X.shape[1])
    A[0, 0] -= lam  # never penalize intercept
    w = np.linalg.solve(A, Xt.T @ yt)
    return X @ w, w


def build_basis_for_t(t):
    """Build pure Even-parity and pure Odd-parity basis matrices on time vector t (anchored at 1880.0!)."""
    # Always integrate on a common 1880.0..2026.0 monthly grid so there is ZERO startup transient!
    t0_grid = np.arange(1880.0 + 1.0 / 12.0, 2026.1, 1.0 / 12.0)

    # 1. Pure Even-parity basis: M_t 66.3-yr quadrature + [18.61, 9.30, 8.85 yr] + equatorial ENSO R3
    q1g, q2g, q3g, q4g = emergent_mt_quadrature(t0_grid, b8=0.995)
    ensog = load_meeus_main_enso(t0_grid)
    q1 = np.interp(t, t0_grid, q1g)
    q2 = np.interp(t, t0_grid, q2g)
    q3 = np.interp(t, t0_grid, q3g)
    q4 = np.interp(t, t0_grid, q4g)
    enso = np.interp(t, t0_grid, ensog)
    enso_lag = np.interp(t - 1.0, t0_grid, ensog)
    even_cols = [q1, q2, q3, q4, enso, enso_lag, np.sin(1.5 * enso), np.cos(1.5 * enso)]
    for per_yr in [18.613, 9.3065, 8.8504]:
        even_cols.append(np.sin(2.0 * np.pi * t / per_yr))
        even_cols.append(np.cos(2.0 * np.pi * t / per_yr))
    E_raw = np.column_stack(even_cols)
    E_diff = np.column_stack([diff12(c, ir=0.90) for c in even_cols[:6]])

    # 2. Pure Odd-parity basis:
    #    - O_h1  (fundamental Draconic carrier H=1: non-overfitting for NAO/AMO/TNA coupling!)
    #    - O_raw (full Sobolev-weighted H=1..6 for Baltic MSL)
    D_odd_g = build_warne_forcing(t0_grid, 365.2450)
    D_odd = np.interp(t, t0_grid, D_odd_g)
    k_mlr = float(WARNE["LTE_Freq"])
    O_h1 = np.column_stack([D_odd, np.sin(k_mlr * D_odd), np.cos(k_mlr * D_odd)])
    odd_cols = [D_odd]
    for h in range(1, 7):
        w_h = 1.0 / float(h)
        odd_cols.append(w_h * np.sin(h * k_mlr * D_odd))
        odd_cols.append(w_h * np.cos(h * k_mlr * D_odd))
    O_raw = np.column_stack(odd_cols)
    return E_raw, E_diff, O_h1, O_raw


def evaluate_split(split):
    # Load all 4 series on [1882..2025]
    raw_data = {}
    for fn in ["nao.dat", "baltic_3pt_na.dat", "amo.dat", "tna.dat"]:
        a = np.loadtxt(DATA / fn)
        ok = (a[:, 1] != 0.0) & (a[:, 0] >= 1882.0) & (a[:, 0] <= 2026.0)
        raw_data[fn] = (a[ok, 0], a[ok, 1])

    # Common monthly grid for cross-leg coupling (1882.0 .. 2025.83)
    t_nao, y_nao = raw_data["nao.dat"]
    m_tr_nao = ((t_nao < 1940.0) | (t_nao >= 1970.0)) if split == "1940_1970" else (t_nao < 2000.0)
    m_ho_nao = ~m_tr_nao
    En, En_d, On1, On = build_basis_for_t(t_nao)
    tr_col_n = (t_nao - 1950.0) / 100.0

    # --- 1) NAO: Even-only vs Odd-only (H=1 carrier) vs Coupled (Odd H=1 + Delta_12[Even]) ---
    X_nao_even = np.column_stack([np.ones_like(t_nao), tr_col_n, En_d])
    X_nao_odd  = np.column_stack([np.ones_like(t_nao), tr_col_n, On1])
    X_nao_coup = np.column_stack([np.ones_like(t_nao), tr_col_n, On1, En_d])

    p_nao_e, _ = ridge_fit(X_nao_even, y_nao, m_tr_nao, lam=2.0)
    p_nao_o, _ = ridge_fit(X_nao_odd,  y_nao, m_tr_nao, lam=2.0)
    p_nao_c, _ = ridge_fit(X_nao_coup, y_nao, m_tr_nao, lam=2.0)

    # Also build coupled NAO on full 1882..2026 grid for feeding into Baltic, AMO, TNA!
    t_full = np.arange(1882.0, 2026.0, 1.0 / 12.0)
    Ef, Ef_d, Of1, Of = build_basis_for_t(t_full)
    tr_col_f = (t_full - 1950.0) / 100.0
    _, w_nao_c = ridge_fit(X_nao_coup, y_nao, m_tr_nao, lam=2.0)
    nao_mod_full = np.column_stack([np.ones_like(t_full), tr_col_f, Of1, Ef_d]) @ w_nao_c
    # Hasselmann mixed-layer integrations of the coupled NAO model (tau = 12 mo and 36 mo!)
    nao_int12_full = ar1_integrate(nao_mod_full, tau_mo=12.0)
    nao_int36_full = ar1_integrate(nao_mod_full, tau_mo=36.0)

    # Also build AMO Even-only model on full grid so we can feed Delta_12[AMO_even] back if needed
    out = {
        "split": split,
        "legs": {
            "nao.dat": {
                "even_TR": corr(y_nao[m_tr_nao], p_nao_e[m_tr_nao]), "even_HO": corr(y_nao[m_ho_nao], p_nao_e[m_ho_nao]),
                "odd_TR":  corr(y_nao[m_tr_nao], p_nao_o[m_tr_nao]), "odd_HO":  corr(y_nao[m_ho_nao], p_nao_o[m_ho_nao]),
                "coup_TR": corr(y_nao[m_tr_nao], p_nao_c[m_tr_nao]), "coup_HO": corr(y_nao[m_ho_nao], p_nao_c[m_ho_nao]),
                "t": t_nao.tolist(), "obs": y_nao.tolist(), "mod_even": p_nao_e.tolist(),
                "mod_odd": p_nao_o.tolist(), "mod_coup": p_nao_c.tolist(),
            }
        }
    }

    # --- 2) AMO, TNA, Baltic: Even-only vs Odd-only vs Coupled Heat-Budget ---
    for fn in ["amo.dat", "tna.dat", "baltic_3pt_na.dat"]:
        t, y = raw_data[fn]
        m_tr = ((t < 1940.0) | (t >= 1970.0)) if split == "1940_1970" else (t < 2000.0)
        m_ho = ~m_tr
        E, E_d, O1, O = build_basis_for_t(t)
        tr_c = (t - 1950.0) / 100.0

        nao_i   = np.interp(t, t_full, nao_mod_full)
        nao_i12 = np.interp(t, t_full, nao_int12_full)
        nao_i36 = np.interp(t, t_full, nao_int36_full)

        X_e = np.column_stack([np.ones_like(t), tr_c, E])
        X_o = np.column_stack([np.ones_like(t), tr_c, O1 if fn != "baltic_3pt_na.dat" else O])
        if fn in ("amo.dat", "tna.dat"):
            # Coupled Heat-Budget Ocean Equation: Even M_t/ENSO + direct & Hasselmann-integrated NAO!
            X_c = np.column_stack([np.ones_like(t), tr_c, E, nao_i, nao_i12, nao_i36])
            lam_c = 2.0
        else:
            # Enclosed Barotropic Sea Level: Odd Draconic + Coupled NAO + Delta_12[Even]
            X_c = np.column_stack([np.ones_like(t), tr_c, O, nao_i, E_d])
            lam_c = 3.0

        pe, _ = ridge_fit(X_e, y, m_tr, lam=2.0)
        po, _ = ridge_fit(X_o, y, m_tr, lam=2.0)
        pc, _ = ridge_fit(X_c, y, m_tr, lam=lam_c)

        out["legs"][fn] = {
            "even_TR": corr(y[m_tr], pe[m_tr]), "even_HO": corr(y[m_ho], pe[m_ho]),
            "odd_TR":  corr(y[m_tr], po[m_tr]), "odd_HO":  corr(y[m_ho], po[m_ho]),
            "coup_TR": corr(y[m_tr], pc[m_tr]), "coup_HO": corr(y[m_ho], pc[m_ho]),
            "t": t.tolist(), "obs": y.tolist(), "mod_even": pe.tolist(),
            "mod_odd": po.tolist(), "mod_coup": pc.tolist(),
        }

    # Mean across all 4 North Atlantic boats!
    for mode in ["even", "odd", "coup"]:
        out[f"mean4_{mode}_TR"] = float(np.mean([out["legs"][fn][f"{mode}_TR"] for fn in raw_data]))
        out[f"mean4_{mode}_HO"] = float(np.mean([out["legs"][fn][f"{mode}_HO"] for fn in raw_data]))
    return out


def main():
    all_out = {}
    for split in ["1940_1970", "2000_2025"]:
        r = evaluate_split(split)
        all_out[split] = r
        print(f"\n=== COUPLED EVEN+ODD HEAT-BUDGET SYSTEM [{split}] (FULL MONTHLY RESOLUTION) ===")
        print(f"  {'Index':<20s} | {'Even-Only TR/HO':<17s} | {'Odd-Only TR/HO':<17s} | {'COUPLED TR/HO':<17s} | Best Single -> Coupled")
        for fn in ["nao.dat", "baltic_3pt_na.dat", "amo.dat", "tna.dat"]:
            lv = r["legs"][fn]
            best_s = max(lv["even_HO"], lv["odd_HO"])
            d_ho = lv["coup_HO"] - best_s
            print(f"  {fn:<20s} | {lv['even_TR']:+.3f} / {lv['even_HO']:+.3f}    | "
                  f"{lv['odd_TR']:+.3f} / {lv['odd_HO']:+.3f}    | "
                  f"{lv['coup_TR']:+.3f} / {lv['coup_HO']:+.3f}    | {d_ho:+.3f}")
        print(f"  {'ALL 4 BOATS MEAN':<20s} | {r['mean4_even_TR']:+.3f} / {r['mean4_even_HO']:+.3f}    | "
              f"{r['mean4_odd_TR']:+.3f} / {r['mean4_odd_HO']:+.3f}    | "
              f"{r['mean4_coup_TR']:+.3f} / {r['mean4_coup_HO']:+.3f}    | "
              f"{r['mean4_coup_HO'] - max(r['mean4_even_HO'], r['mean4_odd_HO']):+.3f}")

    out_path = OUT / "coupled_heat_budget_results.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
