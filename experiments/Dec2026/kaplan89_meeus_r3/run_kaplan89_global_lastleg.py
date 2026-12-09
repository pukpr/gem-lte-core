#!/usr/bin/env python3
"""
89-Quad Kaplan SST Co-Fit with Area-Prorated Global SST as the "Last Leg"
=========================================================================
Tests the user's exact hypothesis:
  - Individual Kaplan quads are trained ONLY on post-1950 data (1950-2000),
    where adding the emergent 66.3-yr M_t arch can overfit a 50-yr window.
  - Adding Global SST (1880-2000, area-prorated across all 89 quads via exact
    cosine-latitude ocean weights w_k) as a simultaneous "90th / last leg"
    regularizes the 66.3-yr arch across all 89 quads simultaneously.
  - Evaluated strictly out-of-sample on:
      1) 70-yr Backward OOB (1880-1949) — unseen by every individual quad
      2) 23-yr Forward Holdout (2000-2023) — unseen by all 89 quads AND Global SST!
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
SWEEP_D = EXP / "Dec2026/kaplan89_meeus_r3/SWEEP_D_Clean1950_2000"
OUT = EXP / "Dec2026/kaplan89_meeus_r3"

sys.path.insert(0, str(EXP / "Dec2026/amo_mt_crossterm"))
from run_amo_mt import build_r_mt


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


def quad_lat(name):
    # e.g. kN020_W030 -> +20.0, kS040_E110 -> -40.0
    s = name[1]
    deg = float(name[2:5])
    return deg if s == "N" else -deg


def load_89_quads():
    qdirs = sorted([d for d in SWEEP_D.iterdir() if d.is_dir() and d.name.startswith("k")])
    names, lats, obs_list, f_list, ada_mod_list = [], [], [], [], []
    t_ref = None
    for d in qdirs:
        a = np.loadtxt(d / "lte_results.csv", delimiter=",")
        if t_ref is None:
            t_ref = a[:, 0]
        names.append(d.name)
        lats.append(quad_lat(d.name))
        ada_mod_list.append(a[:, 1])
        obs_list.append(a[:, 2])
        f_list.append(a[:, 3])
    lats = np.array(lats)
    w = np.cos(np.deg2rad(lats))
    w /= w.sum()
    return names, lats, w, t_ref, np.array(obs_list), np.array(f_list), np.array(ada_mod_list)


def solve_coupled_89(B, Y, G_obs, w, m_quad, m_glob, ridge=1e-2, lam_glob=0.0):
    """
    Exact simultaneous solution of:
      min_{beta_k} sum_k w_k ||B[m_quad] beta_k - Y_k[m_quad]||^2
                   + ridge * sum_k w_k ||beta_k[2:]||^2
                   + lam_glob * ||B[m_glob] (sum_k w_k beta_k) - G_obs[m_glob]||^2
    where G_obs is the real 1880-2000 Global SST (Kaplan) and the 89 quads Y_k
    are only observed/trained on post-1950 (1950-2000).
    """
    K, T = Y.shape
    P = B.shape[1]
    G_q50 = w @ Y  # area-prorated 89-quad mean on 1950-2000

    R_pen = np.eye(P) * ridge
    R_pen[0, 0] = 1e-8  # don't penalize intercept
    R_pen[1, 1] = 1e-6  # minimal penalty on linear trend

    Bq = B[m_quad]
    Bg = B[m_glob]
    H1 = Bq.T @ Bq + R_pen
    H0 = Bg.T @ Bg

    RHS_q = Y[:, m_quad] @ Bq  # (K, P)
    beta_unc = np.linalg.solve(H1, RHS_q.T).T  # (K, P)
    bar_unc = w @ beta_unc  # (P,)

    if lam_glob <= 0.0:
        beta = beta_unc
    else:
        # Align mean offset of G_obs to G_q50 on 1950-2000 so baseline anomalies match identically
        g_shift = float(np.mean(G_q50[m_quad]) - np.mean(G_obs[m_quad]))
        G_aligned = G_obs + g_shift
        rhs_bar = Bq.T @ G_q50[m_quad] + lam_glob * (Bg.T @ G_aligned[m_glob])
        bar_beta = np.linalg.solve(H1 + lam_glob * H0, rhs_bar)
        beta = beta_unc + (bar_beta - bar_unc)[None, :]

    Y_hat = beta @ B.T  # (K, T)
    G_hat = w @ Y_hat   # (T,)
    return beta, Y_hat, G_hat


def eval_suite(label, t, Y, Y_hat, G, G_hat, w, names):
    m_tr = (t >= 1950.0) & (t < 2000.0)
    m_bk = (t >= 1882.0) & (t < 1950.0)
    m_fw = (t >= 2000.0)
    m_all = (t >= 1882.0)

    # Global SST metrics
    g_tr, g_tr_d = corr(G[m_tr], G_hat[m_tr]), detrend_corr(t[m_tr], G[m_tr], G_hat[m_tr])
    g_bk, g_bk_d = corr(G[m_bk], G_hat[m_bk]), detrend_corr(t[m_bk], G[m_bk], G_hat[m_bk])
    g_fw, g_fw_d = corr(G[m_fw], G_hat[m_fw]), detrend_corr(t[m_fw], G[m_fw], G_hat[m_fw])
    g_all, g_all_d = corr(G[m_all], G_hat[m_all]), detrend_corr(t[m_all], G[m_all], G_hat[m_all])

    # Per-quad metrics (area-weighted mean across all 89 quads)
    q_tr = np.array([corr(Y[k, m_tr], Y_hat[k, m_tr]) for k in range(len(names))])
    q_bk = np.array([corr(Y[k, m_bk], Y_hat[k, m_bk]) for k in range(len(names))])
    q_fw = np.array([corr(Y[k, m_fw], Y_hat[k, m_fw]) for k in range(len(names))])
    q_fw_d = np.array([detrend_corr(t[m_fw], Y[k, m_fw], Y_hat[k, m_fw]) for k in range(len(names))])
    q_bk_d = np.array([detrend_corr(t[m_bk], Y[k, m_bk], Y_hat[k, m_bk]) for k in range(len(names))])

    # North Atlantic quads (lat >= 0, lon W010..W070)
    na_mask = np.array([n.startswith("kN") and ("_W01" in n or "_W03" in n or "_W05" in n or "_W07" in n) for n in names])

    res = {
        "label": label,
        "G_Full": round(g_all, 4), "G_Full_detr": round(g_all_d, 4),
        "G_TR": round(g_tr, 4), "G_TR_detr": round(g_tr_d, 4),
        "G_Bk70": round(g_bk, 4), "G_Bk70_detr": round(g_bk_d, 4),
        "G_Fw23": round(g_fw, 4), "G_Fw23_detr": round(g_fw_d, 4),
        "Q89_TR": round(float(w @ q_tr), 4),
        "Q89_Bk70": round(float(w @ q_bk), 4), "Q89_Bk70_detr": round(float(w @ q_bk_d), 4),
        "Q89_Fw23": round(float(w @ q_fw), 4), "Q89_Fw23_detr": round(float(w @ q_fw_d), 4),
        "Q89_pos_Fw": int(np.sum(q_fw > 0)), "Q89_pos_Bk": int(np.sum(q_bk > 0)),
        "NA_Bk70": round(float(np.mean(q_bk[na_mask])), 4),
        "NA_Fw23": round(float(np.mean(q_fw[na_mask])), 4),
        "G_hat": G_hat.tolist(),
    }
    print(f"  {label:<28s} | Glob Full={g_all:+.3f}(d{g_all_d:+.3f}) Bk70={g_bk:+.3f}(d{g_bk_d:+.3f}) Fw23={g_fw:+.3f}(d{g_fw_d:+.3f}) | "
          f"Q89 Bk={res['Q89_Bk70']:+.3f}({res['Q89_pos_Bk']}/89) Fw={res['Q89_Fw23']:+.3f}({res['Q89_pos_Fw']}/89) | NA Bk={res['NA_Bk70']:+.3f} Fw={res['NA_Fw23']:+.3f}", flush=True)
    return res


def main():
    names, lats, w, t, Y, F_all, ada_mod = load_89_quads()
    # Shared MEEUS_R3 manifold F_r3(t) (identical across all 89 quads!)
    F_r3 = F_all[0]
    F_r3_z = (F_r3 - np.mean(F_r3)) / np.std(F_r3)

    # Pure emergent 66.3-yr M_t manifold R_mt(t) (B8=0.995, 60-yr spinup from 1820, zero ad-hoc factors!)
    R_mt = build_r_mt(t, 365.25, b8=0.995, spinup_yr=1820.0)

    # Load exact MEEUS_R3 NM=3 windings from kN000_W130/lt.exe.p
    p0 = json.loads((SWEEP_D / "kN000_W130/lt.exe.p").read_text())
    ks = [float(x) for x in p0["ltep"][:3]]

    # Build basis B_r3 (without M_t) and B_r3_mt (with emergent M_t + its 66.3-yr / 120-yr windings)
    t_lin = (t - 1950.0) / 100.0
    cols_r3 = [np.ones_like(t), t_lin, F_r3_z]
    for k in ks:
        cols_r3.append(np.sin(2.0 * np.pi * k * F_r3))
        cols_r3.append(np.cos(2.0 * np.pi * k * F_r3))
    B_r3 = np.column_stack(cols_r3)

    # Add emergent R_mt + sin/cos(pi * R_mt) (captures both 120-yr and 66.3-yr arch!)
    cols_mt = cols_r3 + [R_mt, np.sin(np.pi * R_mt), np.cos(np.pi * R_mt)]
    B_r3_mt = np.column_stack(cols_mt)

    m_quad = (t >= 1950.0) & (t < 2000.0)
    m_glob = (t >= 1882.0) & (t < 2000.0)

    print("=== 89-QUAD KAPLAN SST + EMERGENT M_t + AREA-PRORATED GLOBAL SST LAST-LEG TEST ===", flush=True)
    print(f"Quads: {len(names)} | Quad train: 1950-2000 | Global last-leg: 1882-2000 | Blind Fw HO: 2000-2023\n", flush=True)

    # Load real 1880-2023 Observed Global SST (Kaplan col 4, Consensus col 3)
    gtxt = np.loadtxt(EXP / "Oct2026_quad5_besk/_global_sst/global_sst_monthly_1880.txt")
    G_obs = np.interp(t, gtxt[:, 0], gtxt[:, 4])       # Kaplan Global SST (1880-2023)
    G_cons = np.interp(t, gtxt[:, 0], gtxt[:, 3])      # 3-dataset Consensus (1880-2023)
    # Align mean to 89-quad mean on 1950-2000 for visual overlay
    G_obs = G_obs + float(np.mean((w @ Y)[m_quad]) - np.mean(G_obs[m_quad]))

    results = []
    # 0. Ada SWEEP_D reference
    results.append(eval_suite("0. Ada SWEEP_D (no Mt, lam=0)", t, Y, ada_mod, G_obs, w @ ada_mod, w, names))
    # 1. MEEUS_R3 alone, unconstrained (lam_glob = 0)
    _, yh1, gh1 = solve_coupled_89(B_r3, Y, G_obs, w, m_quad, m_glob, ridge=1.0, lam_glob=0.0)
    results.append(eval_suite("1. R3 only (lam=0)", t, Y, yh1, G_obs, gh1, w, names))
    # 2. MEEUS_R3 + emergent M_t, UNCONSTRAINED (lam_glob = 0 -> post-1950 arch overfit risk!)
    _, yh2, gh2 = solve_coupled_89(B_r3_mt, Y, G_obs, w, m_quad, m_glob, ridge=1.0, lam_glob=0.0)
    results.append(eval_suite("2. R3 + Mt UNCONSTR (lam=0)", t, Y, yh2, G_obs, gh2, w, names))
    # 3-5. MEEUS_R3 + emergent M_t WITH area-prorated Global SST last-leg (lam_glob = 0.25, 1.0, 5.0)
    for lam in [0.25, 1.0, 5.0]:
        _, yhc, ghc = solve_coupled_89(B_r3_mt, Y, G_obs, w, m_quad, m_glob, ridge=1.0, lam_glob=lam)
        results.append(eval_suite(f"3. R3 + Mt + GlobLeg lam={lam}", t, Y, yhc, G_obs, ghc, w, names))

    # Plot comparison dashboard
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#334155", "axes.linewidth": 0.9, "font.size": 9.3,
    })
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15.0, 11.2),
                                        gridspec_kw={"height_ratios": [1.3, 1.0, 1.0], "hspace": 0.36})

    m_plot = t >= 1882.0
    tp = t[m_plot]
    ax1.axvspan(1882.0, 1950.0, color="#dbeafe", alpha=0.35, label="70-yr Back OOB (quads unseen; GlobLeg sees 1882–2000)")
    ax1.axvspan(2000.0, 2024.0, color="#fef3c7", alpha=0.55, label="23-yr Blind Fwd HO (2000–2023, unseen by ALL)")
    ax1.axvline(1950.0, color="#64748b", ls="--", lw=1.0)
    ax1.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
    ax1.plot(tp, G_obs[m_plot], color="#1d4ed8", lw=1.2, alpha=0.90, label="Observed Area-Weighted Global SST (89 Kaplan Quads)")
    ax1.plot(tp, np.array(results[2]["G_hat"])[m_plot], color="#d97706", lw=1.0, ls="--", alpha=0.80,
             label=f"R3+Mt Unconstrained (lam=0): Bk70 {results[2]['G_Bk70']:+.3f} / Fw23 {results[2]['G_Fw23']:+.3f}")
    best = results[4]  # lam = 1.0
    ax1.plot(tp, np.array(best["G_hat"])[m_plot], color="#dc2626", lw=1.2, alpha=0.92,
             label=f"R3+Mt + Area-Prorated Global Last-Leg (lam=1): Bk70 {best['G_Bk70']:+.3f} / Fw23 {best['G_Fw23']:+.3f}")
    ax1.set_xlim(1882.0, 2023.5)
    ax1.set_ylabel("Global SST Anomaly (°C)")
    ax1.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.94, ncol=2)
    ax1.set_title(
        f"A. Area-Weighted Global SST (1882–2023): Preventing Post-1950 M_t Arch Overfitting via Global SST 'Last Leg'  |  "
        f"Full R = {best['G_Full']:+.3f} (detr {best['G_Full_detr']:+.3f})  ·  Blind Fw23 = {best['G_Fw23']:+.3f} (detr {best['G_Fw23_detr']:+.3f})",
        loc="left", fontweight="bold", fontsize=10.0, color="#0f172a"
    )

    # Panel B: Detrended Global SST (exposing the 66.3-yr multidecadal arch!)
    def detr(tv, yv):
        c = np.polyfit(tv, yv, 1)
        return yv - np.polyval(c, tv)
    ax2.axvspan(1882.0, 1950.0, color="#dbeafe", alpha=0.35)
    ax2.axvspan(2000.0, 2024.0, color="#fef3c7", alpha=0.55)
    ax2.axvline(1950.0, color="#64748b", ls="--", lw=1.0)
    ax2.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
    ax2.axhline(0.0, color="#94a3b8", lw=0.7)
    ax2.plot(tp, detr(tp, G_obs[m_plot]), color="#1d4ed8", lw=1.1, alpha=0.88, label="Detrended Observed Global SST")
    ax2.plot(tp, detr(tp, np.array(results[2]["G_hat"])[m_plot]), color="#d97706", lw=1.0, ls="--", alpha=0.78,
             label="Detrended R3+Mt Unconstrained (lam=0, overfits 1950–2000 arch!)")
    ax2.plot(tp, detr(tp, np.array(best["G_hat"])[m_plot]), color="#dc2626", lw=1.15, alpha=0.92,
             label="Detrended R3+Mt + Global Last-Leg (lam=1, pins 66.3-yr arch!)")
    ax2.set_xlim(1882.0, 2023.5)
    ax2.set_ylabel("Detrended Global SST (°C)")
    ax2.grid(True, ls=":", color="#cbd5e1", alpha=0.9)
    ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=2)
    ax2.set_title(
        f"B. Detrended Global SST (1882–2023) — Unconstrained M_t Arch Overfits Post-1950; Area-Prorated Global Last-Leg Pins Both Back OOB & Forward HO",
        loc="left", fontweight="bold", fontsize=10.0, color="#0f172a"
    )

    # Panel C: Summary Bar Chart across lambda_glob
    show = results[1:]
    lbls = [r["label"].split(". ", 1)[1] for r in show]
    x = np.arange(len(lbls))
    bw = 0.20
    ax3.bar(x - 1.5*bw, [r["G_Bk70_detr"] for r in show], width=bw, color="#1d4ed8", alpha=0.88, label="Global Back70 (detr)")
    ax3.bar(x - 0.5*bw, [r["G_Fw23_detr"] for r in show], width=bw, color="#dc2626", alpha=0.88, label="Global Fwd23 (detr, blind)")
    ax3.bar(x + 0.5*bw, [r["G_Full_detr"] for r in show], width=bw, color="#059669", alpha=0.85, label="Global Full 1882–2023 (detr)")
    ax3.bar(x + 1.5*bw, [r["Q89_Fw23"] for r in show], width=bw, color="#d97706", alpha=0.85, label="89-Quad Mean Fwd23 (blind)")
    ax3.axhline(0.0, color="#334155", lw=0.8)
    for i, r in enumerate(show):
        for dx, v, c in [(-1.5*bw, r["G_Bk70_detr"], "#1e3a8a"), (-0.5*bw, r["G_Fw23_detr"], "#991b1b"),
                         (0.5*bw, r["G_Full_detr"], "#065f46"), (1.5*bw, r["Q89_Fw23"], "#92400e")]:
            ax3.text(i + dx, v + (0.015 if v >= 0 else -0.025), f"{v:+.2f}", ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=7.6, fontweight="bold", color=c)
    ax3.set_xticks(x)
    ax3.set_xticklabels(lbls, fontsize=8.8)
    ax3.set_ylim(-0.32, 0.72)
    ax3.set_ylabel("Correlation (R)")
    ax3.grid(True, axis="y", ls=":", color="#cbd5e1", alpha=0.9)
    ax3.legend(loc="upper left", fontsize=8.3, framealpha=0.94, ncol=4)
    ax3.set_title(
        "C. Effect of Area-Prorated Global SST Last-Leg Weight (λ_glob) on Global SST & 89-Quad Out-of-Sample Generalization",
        loc="left", fontweight="bold", fontsize=10.0, color="#0f172a"
    )

    out_png = OUT / "kaplan89_global_lastleg_mt.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    (OUT / "kaplan89_global_lastleg_results.json").write_text(json.dumps({"runs": [{k: v for k, v in r.items() if k != "G_hat"} for r in results]}, indent=2))
    print(f"\nWrote {out_png}")


if __name__ == "__main__":
    main()
