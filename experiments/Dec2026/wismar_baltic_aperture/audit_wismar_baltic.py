#!/usr/bin/env python3
"""
Open-Aperture Tidal-Factor Audit on Wismar (8d_wismar.dat) & baltic.dat
=======================================================================
Uses the exact LTE_MLR.py / sinusoidal_regression.py framework (Gist 0b7ac85f)
and Wismar's 8d.dat.p parameter set to determine WHICH tidal factors actually
drive out-of-sample skill on Baltic MSL (1940-1970 & 2000-2025 holdouts), and
which of those physical Meeus Ch. 47 terms are missing from MEEUS_MAIN / MEEUS_R3.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DIR = ROOT / "Dec2026/wismar_baltic_aperture"
sys.path.insert(0, str(ROOT / "Dec2026/baltic_draconic_sindy"))
from run_baltic_draconic import lunar_full_vec, corr, ma12, circ_shift_z

WISMAR_DAT = DIR / "8d_wismar.dat"
WISMAR_P   = json.loads((DIR / "8d_wismar.dat.p").read_text())
BALTIC_DAT = ROOT / "Dec2026/data/baltic.dat"


def load_two_col(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    arr = np.array(rows, dtype=float)
    return arr[:, 0], arr[:, 1]


def run_lte_mlr_latent(t, params, period_mask=None):
    """Exact model_step_algorithm from LTE_MLR.py."""
    N = len(t)
    year = float(params["Year"])
    imp_stride = int(params["Imp_Stride"])
    imp_amp = float(params["Imp_Amp"])
    imp_amp2 = float(params["Imp_Amp2"])
    damp = float(params["Damp"])
    hold = float(params["Hold"])
    init_val = float(params["Initial"])

    pers = [float(x) for x in params["Periods"]]
    amps = [float(x) for x in params["PeriodsAmp"]]
    phs  = [float(x) for x in params["PeriodsPhase"]]

    ssum = np.zeros(N)
    for idx, (amp, per, ph) in enumerate(zip(amps, pers, phs)):
        if per == 0.0:
            continue
        if period_mask is not None and not period_mask[idx]:
            continue
        ssum += amp * np.sin(2.0 * np.pi * t * year / per + ph)

    D = np.empty(N)
    d_prev = init_val
    for i in range(N):
        row_idx = i + 2
        imp1 = 1.0 if (row_idx % 12 == imp_stride) else 0.0
        imp2 = 1.0 if (row_idx % 24 == imp_stride) else 0.0
        c_t = (imp1 * imp_amp + imp2 * imp_amp2) * ssum[i] * math.exp(-damp * abs(ssum[i]))
        d_prev = (1.0 - hold) * d_prev + hold * c_t
        D[i] = d_prev

    aliased_sum = np.zeros(N)
    for amp, fr, ph in zip(params["AliasedAmp"], params["Aliased"], params["AliasedPhase"]):
        aliased_sum += float(amp) * np.sin(2.0 * np.pi * t * float(fr) + float(ph))

    return D, aliased_sum, ssum


def fit_mlr(t, y, D, aliased_sum, k_freq, m_tr, n_harm=16, ridge=1.0, use_aliased_cols=True):
    """Exact sinusoidal_regression.py MLR on latent D with N_list = 1..n_harm + linear D + Aliased."""
    cols = [np.ones(len(t)), D]
    for h in range(1, n_harm + 1):
        arg = k_freq * h * D
        cols.append(np.sin(arg))
        cols.append(np.cos(arg))
    if use_aliased_cols:
        for fr in WISMAR_P["Aliased"]:
            cols.append(np.sin(2.0 * np.pi * float(fr) * t))
            cols.append(np.cos(2.0 * np.pi * float(fr) * t))
    else:
        cols.append(aliased_sum)
    X = np.column_stack(cols)
    XtX = X[m_tr].T @ X[m_tr]
    reg = np.eye(XtX.shape[0]) * ridge
    reg[0, 0] = 0.0
    w = np.linalg.solve(XtX + reg, X[m_tr].T @ y[m_tr])
    return X @ w, w


def score_splits(t, y, D, aliased_sum, k_freq, n_harm=12, ridge=2.0, use_aliased_cols=True):
    m_trA = (t < 1940.0) | (t >= 1970.0)
    m_hoA = (t >= 1940.0) & (t < 1970.0)
    pA, _ = fit_mlr(t, y, D, aliased_sum, k_freq, m_trA, n_harm=n_harm, ridge=ridge, use_aliased_cols=use_aliased_cols)
    rA_tr = corr(y[m_trA], pA[m_trA])
    rA_ho, zA = circ_shift_z(y[m_hoA], pA[m_hoA])
    rA_12 = corr(ma12(y)[m_hoA], ma12(pA)[m_hoA])

    m_trB = t < 2000.0
    m_hoB = t >= 2000.0
    pB, _ = fit_mlr(t, y, D, aliased_sum, k_freq, m_trB, n_harm=n_harm, ridge=ridge, use_aliased_cols=use_aliased_cols)
    rB_tr = corr(y[m_trB], pB[m_trB])
    rB_ho, zB = circ_shift_z(y[m_hoB], pB[m_hoB])
    rB_12 = corr(ma12(y)[m_hoB], ma12(pB)[m_hoB])
    return {
        "A_TR": rA_tr, "A_HO": rA_ho, "A_HO_12m": rA_12, "A_Z": zA,
        "B_TR": rB_tr, "B_HO": rB_ho, "B_HO_12m": rB_12, "B_Z": zB,
        "pred_A": pA, "pred_B": pB,
    }


def main():
    tw, yw = load_two_col(WISMAR_DAT)
    tb, yb = load_two_col(BALTIC_DAT)
    print(f"=== WISMAR (8d.dat: N={len(tw)}, {tw[0]:.2f}-{tw[-1]:.2f}) & BALTIC (baltic.dat: N={len(tb)}, {tb[0]:.2f}-{tb[-1]:.2f}) ===")
    # Check overlap correlation between Wismar and baltic.dat
    yb_on_w = np.interp(tw, tb, yb)
    m_ov = (tw >= tb[0]) & (tw <= tb[-1])
    print(f"  Direct corr(Wismar, baltic.dat) over {tw[m_ov][0]:.1f}-{tw[m_ov][-1]:.1f}: raw={corr(yw[m_ov], yb_on_w[m_ov]):+.3f}, 12-mo={corr(ma12(yw)[m_ov], ma12(yb_on_w)[m_ov]):+.3f}\n")

    k_w = float(WISMAR_P["LTE_Freq"])
    pers = [float(x) for x in WISMAR_P["Periods"]]

    # Define physical tidal groups in Wismar's 25-term table
    groups = {
        "1. Draconic (27.2122d + 27.0926d sideband)": [0, 16],
        "2. Tropical (27.3216d)":                     [1],
        "3. Anomalistic (27.5545d)":                  [2],
        "4. Fortnightly Mf (13.61-13.78d, 6 lines)":  [3, 4, 5, 6, 7, 11],
        "5. Ter-monthly Mt (9.08-9.13d, 5 lines)":    [13, 14, 15, 18, 19],
        "6. Quarter-monthly 4L (6.81-6.82d, 3 lines)":[20, 22, 23],
        "7. Multi-year orbital (1616-6796d, 7 lines)":[8, 9, 10, 12, 17, 21, 24],
    }

    audit = {}
    for dname, t, y in [("WISMAR", tw, yw), ("BALTIC", tb, yb)]:
        print(f"=== {dname}: FULL WISMAR 8d.dat.p BASELINE & GROUP LEAVE-ONE-OUT (LOO) ===")
        D_full, al_full, _ = run_lte_mlr_latent(t, WISMAR_P)
        base = score_splits(t, y, D_full, al_full, k_w, n_harm=12, ridge=2.0)
        print(f"  {'FULL 25-Period Wismar Model (H=12)':<44s} | 1940-70 TR/HO {base['A_TR']:+.3f}/{base['A_HO']:+.3f} (12m {base['A_HO_12m']:+.3f}, Z={base['A_Z']:+.1f}σ) "
              f"| 2000-25 TR/HO {base['B_TR']:+.3f}/{base['B_HO']:+.3f} (12m {base['B_HO_12m']:+.3f}, Z={base['B_Z']:+.1f}σ)")

        loo_rows = []
        for gname, idxs in groups.items():
            mask = [True] * len(pers)
            for idx in idxs:
                mask[idx] = False
            D_g, al_g, _ = run_lte_mlr_latent(t, WISMAR_P, period_mask=mask)
            sc = score_splits(t, y, D_g, al_g, k_w, n_harm=12, ridge=2.0)
            dA = sc["A_HO"] - base["A_HO"]
            dB = sc["B_HO"] - base["B_HO"]
            print(f"  LOO -{gname:<39s} | 1940-70 HO {sc['A_HO']:+.3f} (Δ={dA:+.3f}) | 2000-25 HO {sc['B_HO']:+.3f} (Δ={dB:+.3f}) | mean Δ={(dA+dB)/2:+.3f}")
            loo_rows.append({
                "group": gname, "A_HO": sc["A_HO"], "B_HO": sc["B_HO"],
                "dA": dA, "dB": dB, "mean_drop": -(dA + dB) / 2.0,
            })

        # Also test Aliased knock-out (latent D ONLY, no Aliased columns!)
        sc_noAl = score_splits(t, y, D_full, np.zeros_like(t), k_w, n_harm=12, ridge=2.0, use_aliased_cols=False)
        print(f"  LOO -{'Aliased Low-Freq Lines (latent D only)':<39s} | 1940-70 HO {sc_noAl['A_HO']:+.3f} (Δ={sc_noAl['A_HO']-base['A_HO']:+.3f}) "
              f"| 2000-25 HO {sc_noAl['B_HO']:+.3f} (Δ={sc_noAl['B_HO']-base['B_HO']:+.3f})\n")

        audit[dname] = {
            "base": {k: v for k, v in base.items() if not isinstance(v, np.ndarray)},
            "loo": loo_rows,
            "no_aliased": {k: v for k, v in sc_noAl.items() if not isinstance(v, np.ndarray)},
        }

    # 2. UPGRADED PURE MEEUS CH. 47 APERTURE TEST:
    #    Include ALL missing Baltic-critical physical Meeus terms:
    #      - sin(beta)       [27.2122d Draconic]
    #      - sin(dec)        [27.3216d Tropical]
    #      - delta((a/r)^3)  [27.5545d Anomalistic]
    #      - sin^2(dec)      [13.6608d Mf Fortnightly]
    #      - sin^4(dec)      [6.8167d  4L Quarter-monthly!]
    #      - delta(r^-3)*delta(sin^2 dec) [9.1329d M_t Ter-monthly]
    #    evaluated with Wismar's Imp_Stride=2 (Feb winter strobe) & Hold=0.00149!
    print("=== UPGRADED OPEN-APERTURE PURE MEEUS CH. 47 (ADDING sin β + sin δ + sin⁴δ + M_t, Feb Strobe) ===")
    meeus_up = {}
    for dname, t, y in [("WISMAR", tw, yw), ("BALTIC", tb, yb)]:
        jd = 2451544.5 + (t - 2000.0) * float(WISMAR_P["Year"])
        dist, dec, bet = lunar_full_vec(jd)
        def norm(v): v0 = v - np.mean(v); return v0 / (np.std(v0) + 1e-12)
        f_drac = norm(np.sin(bet))
        f_trop = norm(np.sin(dec))
        rm3 = (385000.56 / dist) ** 3
        f_anom = norm(rm3)
        f_mf   = norm(np.sin(dec) ** 2)
        f_4l   = norm(np.sin(dec) ** 4)
        f_mt   = norm((rm3 - np.mean(rm3)) * (3 * np.sin(dec) ** 2 - 1 - np.mean(3 * np.sin(dec) ** 2 - 1)))

        # Weight by Wismar's physical hierarchy (Draconic 0.30, Tropical 0.13, Anom 0.11, Mf -0.05, 4L -0.04, Mt 0.03)
        s_open = 0.296 * f_drac + 0.129 * f_trop + 0.110 * f_anom - 0.050 * f_mf - 0.040 * f_4l + 0.030 * f_mt
        # Integrate with Wismar's Feb strobe (Imp_Stride=2, Hold=0.00149)
        N = len(t)
        D_open = np.empty(N)
        d_prev = float(WISMAR_P["Initial"])
        for i in range(N):
            row_idx = i + 2
            imp1 = 1.0 if (row_idx % 12 == 2) else 0.0
            imp2 = 1.0 if (row_idx % 24 == 2) else 0.0
            c_t = (imp1 * float(WISMAR_P["Imp_Amp"]) + imp2 * float(WISMAR_P["Imp_Amp2"])) * s_open[i] * math.exp(-float(WISMAR_P["Damp"]) * abs(s_open[i]))
            d_prev = (1.0 - float(WISMAR_P["Hold"])) * d_prev + float(WISMAR_P["Hold"]) * c_t
            D_open[i] = d_prev

        # Compare f=20 (smooth low-winding) vs f=125.8 (Wismar freq)
        for f_use in [20.0, 40.0, k_w]:
            sc = score_splits(t, y, D_open, np.zeros_like(t), f_use, n_harm=8, ridge=2.0, use_aliased_cols=True)
            print(f"  {dname:<6s} Open-Aperture Meeus (Feb, H=8, f={f_use:5.1f}) | 1940-70 TR/HO {sc['A_TR']:+.3f}/{sc['A_HO']:+.3f} (12m {sc['A_HO_12m']:+.3f}, Z={sc['A_Z']:+.1f}σ) "
                  f"| 2000-25 TR/HO {sc['B_TR']:+.3f}/{sc['B_HO']:+.3f} (12m {sc['B_HO_12m']:+.3f}, Z={sc['B_Z']:+.1f}σ)")
            if f_use == 20.0:
                meeus_up[dname] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sc.items()}

    out = {"audit": audit, "meeus_open_f20": meeus_up, "tw": tw.tolist(), "yw": yw.tolist(), "tb": tb.tolist(), "yb": yb.tolist()}
    out_path = DIR / "wismar_baltic_aperture.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
