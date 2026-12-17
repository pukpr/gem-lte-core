#!/usr/bin/env python3
"""Generate clean, publication-grade single-leg time-series plots for the
Simplified Ephemeris (NINOx + AMO basins) Gist:
  - fig0_manifolds_ninox_vs_amo.png
  - fig1_nino4.png
  - fig2_nino34.png
  - fig3_iodw.png
  - fig4_iode.png
  - fig5_pdo.png
  - fig6_amo_ersst_vo.png
  - fig7_tna.png
  - fig8_nao.png
Also writes summary_metrics.json with exact TR/HO/Full/HP/LP scores for every plot.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/simplified_ephemeris_gist"
OUT.mkdir(parents=True, exist_ok=True)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 5 else float("nan")


def boxcar(x, k=60):
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def hp(x, k=60):
    return x - boxcar(x, k)


def load_csv(path, lag_mo=0.0, tmin=1882.0):
    a = np.loadtxt(path, delimiter=",")
    t = a[:, 0] + lag_mo / 12.0
    k = t >= tmin - 1e-6
    return t[k], a[k, 1], a[k, 2], a[k, 3]


def style_ax(ax, t_end):
    ax.axvspan(2000.0, t_end + 0.5, color="#fff2e2", alpha=0.85, lw=0)
    ax.axvline(2000.0, color="#64748b", ls="--", lw=1.0)
    ax.axhline(0.0, color="#94a3b8", lw=0.6)
    ax.grid(True, axis="y", ls=":", color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def stats(t, m, o):
    tr, ho = t < 2000.0, t >= 2000.0
    mh, oh = hp(m), hp(o)
    ml, ol = boxcar(m), boxcar(o)
    return {
        "TR": round(corr(o[tr], m[tr]), 4),
        "HO": round(corr(o[ho], m[ho]), 4),
        "Full": round(corr(o, m), 4),
        "HP_TR": round(corr(oh[tr], mh[tr]), 4),
        "HP_HO": round(corr(oh[ho], mh[ho]), 4),
        "HP_Full": round(corr(oh, mh), 4),
        "LP_TR": round(corr(ol[tr], ml[tr]), 4),
        "LP_HO": round(corr(ol[ho], ml[ho]), 4),
        "LP_Full": round(corr(ol, ml), 4),
        "t_start": round(float(t[0]), 2),
        "t_end": round(float(t[-1]), 2),
    }


def plot_single_index(fname, title, subtitle, t, m, o, ylabel, include_hp=True, include_lp=False):
    st = stats(t, m, o)
    nrows = 1 + int(include_hp) + int(include_lp)
    heights = [1.15] + ([0.9] if include_lp else []) + ([0.95] if include_hp else [])
    fig_h = 3.8 + 2.8 * (nrows - 1)
    fig, axs = plt.subplots(nrows, 1, figsize=(15.0, fig_h), sharex=True, dpi=150,
                            gridspec_kw={"height_ratios": heights, "hspace": 0.38})
    if nrows == 1:
        axs = [axs]
    for ax in axs:
        style_ax(ax, t[-1])

    # Raw monthly panel (never smoothed)
    ax = axs[0]
    ax.plot(t, o, color="#1d4ed8", lw=0.80, alpha=0.76, label=f"Observed {title} (raw monthly)")
    ax.plot(t, m, color="#dc2626", lw=1.00, alpha=0.94,
            label=f"Model (TR {st['TR']:+.3f} | Blind HO {st['HO']:+.3f} | Full {st['Full']:+.3f})")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
    ax.set_title(f"{title} — Raw Monthly ({subtitle}): TR={st['TR']:+.3f}, Blind HO (2000+)={st['HO']:+.3f}, Full={st['Full']:+.3f}",
                 loc="left", fontsize=9.8, fontweight="bold")

    idx = 1
    if include_lp:
        ax = axs[idx]; idx += 1
        ol, ml = boxcar(o), boxcar(m)
        ax.plot(t, ol, color="#1d4ed8", lw=1.25, alpha=0.82, label=f"Observed {title} 60-mo LP")
        ax.plot(t, ml, color="#dc2626", lw=1.25, alpha=0.94,
                label=f"Model 60-mo LP (TR {st['LP_TR']:+.3f} | HO {st['LP_HO']:+.3f} | Full {st['LP_Full']:+.3f})")
        ax.set_ylabel("60-mo LP", fontsize=9)
        ax.legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
        ax.set_title(f"{title} — Multidecadal Low-Pass (60-mo): TR={st['LP_TR']:+.3f}, HO={st['LP_HO']:+.3f}, Full={st['LP_Full']:+.3f}",
                     loc="left", fontsize=9.5, fontweight="bold")

    if include_hp:
        ax = axs[idx]
        oh, mh = hp(o), hp(m)
        ax.plot(t, oh, color="#1d4ed8", lw=0.75, alpha=0.75, label=f"Observed {title} HP (<5 yr)")
        ax.plot(t, mh, color="#dc2626", lw=0.95, alpha=0.93,
                label=f"Model HP (TR {st['HP_TR']:+.3f} | HO {st['HP_HO']:+.3f} | Full {st['HP_Full']:+.3f})")
        ax.set_ylabel("HP (<5 yr)", fontsize=9)
        ax.legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
        ax.set_title(f"{title} — Rapid Excursions High-Pass (<5 yr): TR={st['HP_TR']:+.3f}, HO={st['HP_HO']:+.3f}, Full={st['HP_Full']:+.3f}",
                     loc="left", fontsize=9.5, fontweight="bold")

    axs[-1].set_xlabel(f"Year ({st['t_start']:.0f}–2000 Train | 2000–{st['t_end']:.0f} Blind Holdout shaded, Raw Monthly F9=-1)", fontsize=9.3)
    axs[-1].set_xlim(t[0], t[-1] + 0.5)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.93 if nrows > 1 else 0.88, bottom=0.07 if nrows > 1 else 0.14)
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)
    print(f"Saved {fname:<30s} | raw={st['TR']:+.3f}/{st['HO']:+.3f} | HP={st['HP_TR']:+.3f}/{st['HP_HO']:+.3f} | LP={st['LP_TR']:+.3f}/{st['LP_HO']:+.3f}")
    return st


def main():
    summary = {}

    # 0. Hidden Forcing Manifolds Comparison: NINOx (MEEUS_JA 31p) vs AMO (MEEUS_JA_AMO 54p)
    t_ip, _, _, R_ip = load_csv(EXP / "Dec2026/nino34_nino4_ja/N2_1880_RELAX/lte_results.1.csv", 0.0, 1882.0)
    t_am, _, _, R_am = load_csv(EXP / "Dec2026/pdo_atl_ja/runs/JA33_AMO_RELAX_L002/lte_results.3.csv", 4.5, 1882.0)
    t_na, _, _, R_na = load_csv(EXP / "Dec2026/pdo_atl_ja/runs/NA_RELAX_L002/lte_results.3.csv", 4.5, 1882.0)
    nc = min(len(R_am), len(R_na))
    r_am_na = corr(R_am[:nc], R_na[:nc])

    fig, axs = plt.subplots(2, 1, figsize=(15.0, 6.8), sharex=True, dpi=150, gridspec_kw={"hspace": 0.36})
    for ax in axs:
        style_ax(ax, max(t_ip[-1], t_am[-1]))
    axs[0].plot(t_ip, (R_ip - R_ip.mean()) / R_ip.std(), color="#2563eb", lw=0.85,
                label="NINOx / Indo-Pacific Hidden Manifold R(t) — TIDES=MEEUS_JA (31 active constants, mb=0.01)")
    axs[0].set_ylabel("z-score", fontsize=9)
    axs[0].legend(loc="upper left", fontsize=8.4, framealpha=0.93)
    axs[0].set_title("A. Indo-Pacific Basin Hidden Forcing Manifold R(t): Simplified Ephemeris MEEUS_JA (2-Harmonic Bounded JA, 6 Lunar Cosines)",
                     loc="left", fontsize=9.8, fontweight="bold")

    axs[1].plot(t_na[:nc], R_na[:nc], color="#64748b", lw=1.05, alpha=0.82, label="na_forcing.xlsm::AMO Reference (MEEUS_NA 51p)")
    axs[1].plot(t_am, R_am, color="#dc2626", lw=0.95, ls="--", alpha=0.92,
                label=f"AMO Basin Hidden Manifold R(t) — TIDES=MEEUS_JA_AMO (54p 3-Harmonic Bounded JA + O:Mt, r={r_am_na:.4f})")
    axs[1].set_ylabel("Manifold R(t)", fontsize=9)
    axs[1].set_xlabel("Year (1882–2000 Train | 2000–2025 Blind Holdout shaded)", fontsize=9.3)
    axs[1].set_xlim(1882.0, 2026.0)
    axs[1].legend(loc="upper left", fontsize=8.4, ncol=2, framealpha=0.93)
    axs[1].set_title("B. North Atlantic Basin Hidden Forcing Manifold R(t): Simplified Ephemeris MEEUS_JA_AMO (3-Harmonic Bounded JA + Explicit 9.133 d Mt Beat)",
                     loc="left", fontsize=9.8, fontweight="bold")
    fig.suptitle("Hidden Lunisolar Forcing Manifolds Generated by the Simplified Ephemeris (NINOx vs. AMO Basins)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.09)
    fig.savefig(OUT / "fig0_manifolds_ninox_vs_amo.png", dpi=150)
    plt.close(fig)
    print(f"Saved fig0_manifolds_ninox_vs_amo.png (r(R_ja_amo, R_na_amo)={r_am_na:.5f})")

    # 1. NINO4 (best: N2_1880_RELAX leg 2, TIDES=MEEUS_JA, mb=0.01)
    t, m, o, _ = load_csv(EXP / "Dec2026/nino34_nino4_ja/N2_1880_RELAX/lte_results.2.csv", 0.0, 1882.0)
    summary["NINO4"] = plot_single_index("fig1_nino4.png", "NINO4", "TIDES=MEEUS_JA, mb=0.01", t, m, o, "NINO4 (°C)", include_hp=True)

    # 2. NINO3.4 (best: IP5_mb0.01 leg 1, TIDES=MEEUS_JA, mb=0.01)
    t, m, o, _ = load_csv(EXP / "Dec2026/zero_params/mb_check/IP5_mb0.01/lte_results.1.csv", 0.0, 1882.0)
    summary["NINO3.4"] = plot_single_index("fig2_nino34.png", "NINO3.4", "TIDES=MEEUS_JA, mb=0.01", t, m, o, "NINO3.4 (°C)", include_hp=True)

    # 3. IODW (best: IP5_mb0.01 leg 4, lead 2 mo, TIDES=MEEUS_JA, mb=0.01)
    t, m, o, _ = load_csv(EXP / "Dec2026/zero_params/mb_check/IP5_mb0.01/lte_results.4.csv", 2.0, 1882.0)
    summary["IODW"] = plot_single_index("fig3_iodw.png", "IODW (Lead 2 mo)", "TIDES=MEEUS_JA, mb=0.01", t, m, o, "IODW (°C)", include_hp=True)

    # 4. IODE (best: IP5_mb0.01 leg 5, lead 6 mo, TIDES=MEEUS_JA, mb=0.01)
    t, m, o, _ = load_csv(EXP / "Dec2026/zero_params/mb_check/IP5_mb0.01/lte_results.5.csv", 6.0, 1882.0)
    summary["IODE"] = plot_single_index("fig4_iode.png", "IODE (Lead 6 mo)", "TIDES=MEEUS_JA, mb=0.01", t, m, o, "IODE (°C)", include_hp=True)

    # 5. PDO (best: IP5_mb0.01 leg 3, TIDES=MEEUS_JA, mb=0.01)
    t, m, o, _ = load_csv(EXP / "Dec2026/zero_params/mb_check/IP5_mb0.01/lte_results.3.csv", 0.0, 1882.0)
    summary["PDO"] = plot_single_index("fig5_pdo.png", "PDO", "TIDES=MEEUS_JA, mb=0.01", t, m, o, "PDO", include_hp=True, include_lp=True)

    # 6. AMO_ERSST_VO (best: JA33_AMO_RELAX_L002, TIDES=MEEUS_JA_AMO — raw + dedicated LP leg + dedicated HP leg)
    t_r, m_r, o_r, _ = load_csv(EXP / "Dec2026/pdo_atl_ja/runs/JA33_AMO_RELAX_L002/lte_results.3.csv", 4.5, 1882.0)
    t_l, m_l, o_l, _ = load_csv(EXP / "Dec2026/pdo_atl_ja/runs/JA33_AMO_RELAX_L002/lte_results.2.csv", 4.5, 1882.0)
    t_h, m_h, o_h, _ = load_csv(EXP / "Dec2026/pdo_atl_ja/runs/JA33_AMO_RELAX_L002/lte_results.1.csv", 4.5, 1882.0)
    tr_r, ho_r = t_r < 2000.0, t_r >= 2000.0
    tr_l, ho_l = t_l < 2000.0, t_l >= 2000.0
    tr_h, ho_h = t_h < 2000.0, t_h >= 2000.0
    st_amo = {
        "TR": round(corr(o_r[tr_r], m_r[tr_r]), 4), "HO": round(corr(o_r[ho_r], m_r[ho_r]), 4), "Full": round(corr(o_r, m_r), 4),
        "LP_TR": round(corr(o_l[tr_l], m_l[tr_l]), 4), "LP_HO": round(corr(o_l[ho_l], m_l[ho_l]), 4), "LP_Full": round(corr(o_l, m_l), 4),
        "HP_TR": round(corr(o_h[tr_h], m_h[tr_h]), 4), "HP_HO": round(corr(o_h[ho_h], m_h[ho_h]), 4), "HP_Full": round(corr(o_h, m_h), 4),
    }
    summary["AMO_ERSST_VO"] = st_amo
    fig, axs = plt.subplots(3, 1, figsize=(15.0, 9.6), sharex=True, dpi=150,
                            gridspec_kw={"height_ratios": [1.15, 0.95, 0.95], "hspace": 0.38})
    for ax in axs:
        style_ax(ax, t_r[-1])
    axs[0].plot(t_r, o_r, color="#1d4ed8", lw=0.78, alpha=0.75, label="Observed amo_ersst_vo (raw monthly)")
    axs[0].plot(t_r, m_r, color="#dc2626", lw=1.00, alpha=0.94,
                label=f"MEEUS_JA_AMO (TR {st_amo['TR']:+.3f} | Blind HO {st_amo['HO']:+.3f} | Full {st_amo['Full']:+.3f})")
    axs[0].set_ylabel("AMO raw", fontsize=9); axs[0].legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
    axs[0].set_title(f"AMO (amo_ersst_vo, Lead 4.5 mo) — Raw Monthly (TIDES=MEEUS_JA_AMO): TR={st_amo['TR']:+.3f}, HO={st_amo['HO']:+.3f}, Full={st_amo['Full']:+.3f}",
                     loc="left", fontsize=9.8, fontweight="bold")
    axs[1].plot(t_l, o_l, color="#1d4ed8", lw=1.25, alpha=0.82, label="Observed amo_ersst_vo 60-mo LP")
    axs[1].plot(t_l, m_l, color="#dc2626", lw=1.25, alpha=0.94,
                label=f"MEEUS_JA_AMO LP leg (TR {st_amo['LP_TR']:+.3f} | HO {st_amo['LP_HO']:+.3f} | Full {st_amo['LP_Full']:+.3f})")
    axs[1].set_ylabel("60-mo LP", fontsize=9); axs[1].legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
    axs[1].set_title(f"AMO — Multidecadal Leg (60-mo LP): TR={st_amo['LP_TR']:+.3f}, Blind HO={st_amo['LP_HO']:+.3f}, Full={st_amo['LP_Full']:+.3f}",
                     loc="left", fontsize=9.5, fontweight="bold")
    axs[2].plot(t_h, o_h, color="#1d4ed8", lw=0.75, alpha=0.75, label="Observed amo_ersst_vo HP (<5 yr)")
    axs[2].plot(t_h, m_h, color="#dc2626", lw=0.95, alpha=0.93,
                label=f"MEEUS_JA_AMO HP leg (TR {st_amo['HP_TR']:+.3f} | HO {st_amo['HP_HO']:+.3f} | Full {st_amo['HP_Full']:+.3f})")
    axs[2].set_ylabel("HP (<5 yr)", fontsize=9); axs[2].legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
    axs[2].set_title(f"AMO — Rapid Excursions Leg (HP <5 yr): TR={st_amo['HP_TR']:+.3f}, Blind HO={st_amo['HP_HO']:+.3f}, Full={st_amo['HP_Full']:+.3f}",
                     loc="left", fontsize=9.5, fontweight="bold")
    axs[2].set_xlabel("Year (1882–2000 Train | 2000–2025 Blind Holdout shaded, Raw Monthly F9=-1)", fontsize=9.3)
    axs[2].set_xlim(1882.0, t_r[-1] + 0.5)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.94, bottom=0.06)
    fig.savefig(OUT / "fig6_amo_ersst_vo.png", dpi=150)
    plt.close(fig)
    print(f"Saved fig6_amo_ersst_vo.png        | raw={st_amo['TR']:+.3f}/{st_amo['HO']:+.3f} | LP={st_amo['LP_TR']:+.3f}/{st_amo['LP_HO']:+.3f} | HP={st_amo['HP_TR']:+.3f}/{st_amo['HP_HO']:+.3f}")

    # 7. TNA (lead 5 mo): Raw (ATN_RELAX_L02 leg 6, MEEUS_JA_AMO) + Rapid Excursions HP (JA_PA_FROZEN leg 2, MEEUS_JA_PA)
    t_tr, m_tr, o_tr, _ = load_csv(EXP / "Dec2026/pdo_atl_ja/runs/ATN_RELAX_L02/lte_results.6.csv", 5.0, 1882.0)
    t_th, m_th, o_th, _ = load_csv(EXP / "Dec2026/amo_tna_ja_isolated/JA_PA_FROZEN/lte_results.2.csv", 5.0, 1882.0)
    o_th_hp, m_th_hp = hp(o_th), hp(m_th)
    tr1, ho1 = t_tr < 2000.0, t_tr >= 2000.0
    tr2, ho2 = t_th < 2000.0, t_th >= 2000.0
    st_tna = {
        "TR": round(corr(o_tr[tr1], m_tr[tr1]), 4), "HO": round(corr(o_tr[ho1], m_tr[ho1]), 4), "Full": round(corr(o_tr, m_tr), 4),
        "LP_Full": round(corr(boxcar(o_tr), boxcar(m_tr)), 4),
        "HP_PA_TR": round(corr(o_th_hp[tr2], m_th_hp[tr2]), 4), "HP_PA_HO": round(corr(o_th_hp[ho2], m_th_hp[ho2]), 4), "HP_PA_Full": round(corr(o_th_hp, m_th_hp), 4),
    }
    summary["TNA"] = st_tna
    fig, axs = plt.subplots(2, 1, figsize=(15.0, 6.8), sharex=True, dpi=150, gridspec_kw={"height_ratios": [1.1, 1.0], "hspace": 0.38})
    for ax in axs:
        style_ax(ax, max(t_tr[-1], t_th[-1]))
    axs[0].plot(t_tr, o_tr, color="#1d4ed8", lw=0.78, alpha=0.75, label="Observed TNA (raw monthly)")
    axs[0].plot(t_tr, m_tr, color="#dc2626", lw=1.00, alpha=0.94,
                label=f"MEEUS_JA_AMO (TR {st_tna['TR']:+.3f} | Full {st_tna['Full']:+.3f} | LP Full {st_tna['LP_Full']:+.3f})")
    axs[0].set_ylabel("TNA (°C)", fontsize=9); axs[0].legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
    axs[0].set_title(f"TNA (Lead 5 mo) — Raw Monthly (MEEUS_JA_AMO, TREND=TRUE): TR={st_tna['TR']:+.3f}, Full={st_tna['Full']:+.3f}, LP Full={st_tna['LP_Full']:+.3f}",
                     loc="left", fontsize=9.8, fontweight="bold")
    axs[1].plot(t_th, o_th_hp, color="#1d4ed8", lw=0.75, alpha=0.75, label="Observed TNA HP (<5 yr, monthly)")
    axs[1].plot(t_th, m_th_hp, color="#dc2626", lw=0.95, alpha=0.93,
                label=f"MEEUS_JA_PA frozen (TR {st_tna['HP_PA_TR']:+.3f} | Blind HO {st_tna['HP_PA_HO']:+.3f} | Full {st_tna['HP_PA_Full']:+.3f})")
    axs[1].set_ylabel("TNA HP (<5 yr)", fontsize=9); axs[1].legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
    axs[1].set_title(f"TNA — Rapid Excursions High-Pass (<5 yr, TIDES=MEEUS_JA_PA, mb=0.01): TR={st_tna['HP_PA_TR']:+.3f}, Blind HO={st_tna['HP_PA_HO']:+.3f}, Full={st_tna['HP_PA_Full']:+.3f}",
                     loc="left", fontsize=9.5, fontweight="bold")
    axs[1].set_xlabel("Year (1882–2000 Train | 2000–2025 Blind Holdout shaded, Raw Monthly F9=-1)", fontsize=9.3)
    axs[1].set_xlim(1882.0, 2025.5)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.09)
    fig.savefig(OUT / "fig7_tna.png", dpi=150)
    plt.close(fig)
    print(f"Saved fig7_tna.png                 | raw={st_tna['TR']:+.3f}/{st_tna['Full']:+.3f} | HP_PA={st_tna['HP_PA_TR']:+.3f}/{st_tna['HP_PA_HO']:+.3f}")

    # 8. NAO (MEEUS_JA_AMO): Raw dV/dt (ATN_FROZEN leg 7), 60-mo LP dV/dt (S1_NAO_BANDS leg 4), and D12 (ATN_D12_RELAX_L02 leg 10)
    t_nd, m_nd, o_nd, _ = load_csv(EXP / "Dec2026/pdo_atl_ja/runs/ATN_FROZEN/lte_results.7.csv", 0.0, 1882.0)
    t_nl, m_nl, o_nl, _ = load_csv(EXP / "Dec2026/pdo_atl_ja/runs/S1_NAO_BANDS/lte_results.4.csv", 0.0, 1882.0)
    t_d12, m_d12, o_d12, _ = load_csv(EXP / "Dec2026/pdo_atl_ja/runs/ATN_D12_RELAX_L02/lte_results.10.csv", 0.0, 1882.0)
    o_nl_lp, m_nl_lp = boxcar(o_nl), boxcar(m_nl)
    tr_d, ho_d = t_nd < 2000.0, t_nd >= 2000.0
    tr_l, ho_l = t_nl < 2000.0, t_nl >= 2000.0
    tr_12, ho_12 = t_d12 < 2000.0, t_d12 >= 2000.0
    st_nao = {
        "dV_TR": round(corr(o_nd[tr_d], m_nd[tr_d]), 4), "dV_HO": round(corr(o_nd[ho_d], m_nd[ho_d]), 4), "dV_Full": round(corr(o_nd, m_nd), 4),
        "LP_dV_TR": round(corr(o_nl_lp[tr_l], m_nl_lp[tr_l]), 4), "LP_dV_HO": round(corr(o_nl_lp[ho_l], m_nl_lp[ho_l]), 4), "LP_dV_Full": round(corr(o_nl_lp, m_nl_lp), 4),
        "D12_TR": round(corr(o_d12[tr_12], m_d12[tr_12]), 4), "D12_HO": round(corr(o_d12[ho_12], m_d12[ho_12]), 4), "D12_Full": round(corr(o_d12, m_d12), 4),
    }
    summary["NAO"] = st_nao
    fig, axs = plt.subplots(3, 1, figsize=(15.0, 9.6), sharex=True, dpi=150,
                            gridspec_kw={"height_ratios": [1.0, 0.95, 1.0], "hspace": 0.38})
    for ax in axs:
        style_ax(ax, t_nd[-1])
    axs[0].plot(t_nd, o_nd, color="#1d4ed8", lw=0.80, alpha=0.75, label="Observed NAO")
    axs[0].plot(t_nd, m_nd, color="#dc2626", lw=1.00, alpha=0.94,
                label=f"MEEUS_JA_AMO dV/dt (TR {st_nao['dV_TR']:+.3f} | Blind HO {st_nao['dV_HO']:+.3f} | Full {st_nao['dV_Full']:+.3f})")
    axs[0].set_ylabel("NAO", fontsize=9); axs[0].legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
    axs[0].set_title(f"NAO — Forcing Derivative Operator (FORCE_DERIV=TRUE, dV/dt on Frozen MEEUS_JA_AMO): TR={st_nao['dV_TR']:+.3f}, Blind HO={st_nao['dV_HO']:+.3f}",
                     loc="left", fontsize=9.8, fontweight="bold")
    axs[1].plot(t_nl, o_nl_lp, color="#1d4ed8", lw=1.25, alpha=0.82, label="Observed NAO 60-mo LP")
    axs[1].plot(t_nl, m_nl_lp, color="#dc2626", lw=1.25, alpha=0.94,
                label=f"MEEUS_JA_AMO LP dV/dt (TR {st_nao['LP_dV_TR']:+.3f} | Blind HO {st_nao['LP_dV_HO']:+.3f} | Full {st_nao['LP_dV_Full']:+.3f})")
    axs[1].set_ylabel("NAO LP (60-mo)", fontsize=9); axs[1].legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
    axs[1].set_title(f"NAO — Multidecadal 60-mo LP via Forcing Derivative (dV/dt): TR={st_nao['LP_dV_TR']:+.3f}, Blind HO={st_nao['LP_dV_HO']:+.3f}",
                     loc="left", fontsize=9.5, fontweight="bold")
    axs[2].plot(t_d12, o_d12, color="#1d4ed8", lw=0.78, alpha=0.75, label="Observed 12-mo Delayed Difference D12 NAO")
    axs[2].plot(t_d12, m_d12, color="#dc2626", lw=0.95, alpha=0.93,
                label=f"MEEUS_JA_AMO D12 (TR {st_nao['D12_TR']:+.3f} | Blind HO {st_nao['D12_HO']:+.3f} | Full {st_nao['D12_Full']:+.3f})")
    axs[2].set_ylabel("D12 NAO", fontsize=9); axs[2].legend(loc="upper left", fontsize=8.3, ncol=2, framealpha=0.93)
    axs[2].set_title(f"NAO — 12-Month Delayed Differential (LEG_DIFF=12, Joint Relax): TR={st_nao['D12_TR']:+.3f}, Blind HO={st_nao['D12_HO']:+.3f}, Full={st_nao['D12_Full']:+.3f}",
                     loc="left", fontsize=9.5, fontweight="bold")
    axs[2].set_xlabel("Year (1882–2000 Train | 2000–2023 Blind Holdout shaded, Raw Monthly F9=-1)", fontsize=9.3)
    axs[2].set_xlim(1882.0, t_nd[-1] + 0.5)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.94, bottom=0.06)
    fig.savefig(OUT / "fig8_nao.png", dpi=150)
    plt.close(fig)
    print(f"Saved fig8_nao.png                 | dV={st_nao['dV_TR']:+.3f}/{st_nao['dV_HO']:+.3f} | LP_dV={st_nao['LP_dV_TR']:+.3f}/{st_nao['LP_dV_HO']:+.3f} | D12={st_nao['D12_TR']:+.3f}/{st_nao['D12_HO']:+.3f}")

    (OUT / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
