#!/usr/bin/env python3
"""
QBO Rolling 10-Year Train/Test Sweep: Full Record vs. Excluding 2016/2020 Disruptions
=====================================================================================
Tests whether the unprecedented 2016 and 2020 QBO jet disruptions distort the
aliased-draconic LTE fit and depress out-of-sample (OOS) skill on the pre-2016 record.

Design (100% Cold-Seeded Draconic, Zero MCMC, Pure Train/Test — NO Validation Split):
  - 6 non-overlapping 10-year sealed test windows covering 1955–2015:
      [1955–1965], [1965–1975], [1975–1985], [1985–1995], [1995–2005], [2005–2015]
  - Conditions (A/B test):
      1. FULL    : Full 1953–2026 record (includes 2016 & 2020 QBO disruptions in training)
      2. PRE2015 : Truncated strictly at t < 2015.5 (2016 & 2020 disruptions kept out of training)
  - Families: QBO6 (6 KIT monthly pressure levels 70->15 hPa) & QBO9 (QBO6 + 3 ERA5 5-day levels)
  - Candidates: M3_imp and M3_neut (fixed cold draconic seed, no TVT selection needed)

Computes both per-decade OOS r (KIT30 & 6-level mean) and 60-year (1955–2015)
strictly stitched OOS Pearson r, DTW (±2 mo), and 5-State Phoneme NW Z-scores
against 200 FFT phase-randomized null surrogates.
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_qbo_ex")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/paul/gemini/gem-lte-core/experiments")
DATA_DIR = ROOT / "Dec2026/data"
SRC_QBO9 = ROOT / "Oct2026_generator/legs/qbo9_kit_era_ex2015_2021"
OUT_DIR = ROOT / "Dec2026/qbo_ex2016_2020_tt"
ENSO_OPT = ROOT / "Feb2026/enso_opt"

sys.path.insert(0, str(ROOT / "Dec2026/baltic_kaplan_2leg"))
import audit_stitched_oos_morphology as morph

KIT_LEGS = [
    ("KIT70", "kit_qbo_u70.dat", 12.0),
    ("KIT50", "kit_qbo_u50.dat", 12.0),
    ("KIT40", "kit_qbo_u40.dat", 12.0),
    ("KIT30", "kit_qbo_u30.dat", 12.0),
    ("KIT20", "kit_qbo_u20.dat", 12.0),
    ("KIT15", "kit_qbo_u15.dat", 12.0),
]
ERA_LEGS = [
    ("ERA30", "era_qbo_u30_point0E_5day.dat", 73.0),
    ("ERA50", "era_qbo_u50_point0E_5day.dat", 73.0),
    ("ERA70", "era_qbo_u70_point0E_5day.dat", 73.0),
]

FAMILIES = {
    "QBO6": KIT_LEGS,
    "QBO9": KIT_LEGS + ERA_LEGS,
}

CANDIDATES = [
    ("M3_imp",  -0.11, [16, 23], -0.82, -0.42, +1.00),
    ("M3_neut", -0.11, [16, 23], -0.50, -0.40, +0.50),
]

WINDOWS = [
    (1955, 1965),
    (1965, 1975),
    (1975, 1985),
    (1985, 1995),
    (1995, 2005),
    (2005, 2015),
]

RNG = np.random.default_rng(2026)


def corr(a, b):
    if len(a) < 6 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def make_cold_draconic_p(base_p, ltep_v, hlist, delA, delB, asym):
    p = json.loads(json.dumps(base_p))
    for k in ["offs", "impC", "ann1", "ann2", "sem1", "sem2", "year", "ma", "mp", "shfT", "init", "ztilt", "ssaA", "ssaP", "mb"]:
        p[k] = 0.0
    p["bg"] = 0.1
    p["impA"] = 0.25
    p["impB"] = 0.25
    p["delA"] = delA
    p["delB"] = delB
    p["asym"] = asym
    p["IR"] = 0.75
    p["rho"] = 1.0
    p["ztau"] = 1.0
    p["zdist"] = 1.0
    for row in p["lpap"]:
        per = row[0]
        if abs(per - 27.212220815) < 1e-4:
            row[1] = 3.0; row[2] = 0.0
        elif abs(per - 13.6061104075) < 1e-4:
            row[1] = 0.2; row[2] = 0.0
        else:
            row[1] = 0.0; row[2] = 0.0
    p["ltep"] = [ltep_v]
    p["harm"] = [float(h) for h in hlist]
    return p


def copy_dat_maybe_truncate(src: Path, dst: Path, max_year: float | None):
    if max_year is None:
        shutil.copy2(src, dst)
        return
    out_lines = []
    with open(src) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            try:
                yr = float(parts[0])
                if yr < max_year:
                    out_lines.append(line)
            except ValueError:
                out_lines.append(line)
    dst.write_text("".join(out_lines))


def run_job(job):
    cond, fam_name, (te_s, te_e), cand, base_p = job
    cname, ltep_v, hlist, da, db, asy = cand
    leg_specs = FAMILIES[fam_name]
    nlegs = len(leg_specs)
    slug = f"{cond}_{fam_name}_{te_s}_{cname}"
    d = OUT_DIR / slug
    d.mkdir(parents=True, exist_ok=True)
    lt_link = d / "lt.exe"
    if not lt_link.exists():
        lt_link.symlink_to(ENSO_OPT)

    max_yr = 2015.5 if cond == "PRE2015" else None
    for idx, (_, fname, spy) in enumerate(leg_specs, 1):
        copy_dat_maybe_truncate((DATA_DIR / fname).resolve(), d / fname, max_yr)
        (d / f"lt.exe.resp.{idx}").write_text(
            f"CLIMATE_INDEX                  {fname}\n"
            f"SAMPLING                       {spy}\n"
        )

    nh_str = " ".join(["1"] * len(hlist))
    (d / "lt.exe.resp").write_text(
        f"FSTART                         0.01\n"
        f"FLIP                           0.01\n"
        f"FILTER                         0.0\n"
        f"SPREAD_MIN                     0.000001\n"
        f"SPREAD_MAX                     0.25\n"
        f"MAXH                           24\n"
        f'NH                             "{nh_str}"\n'
        f"NM                             1\n"
        f"YEAR                           0.00405305\n"
        f"-LOCKF                         TRUE\n"
        f"UNCOMPENSATED                  TRUE\n"
        f"LEGS                           {nlegs}\n"
        f"SELECT_TOP                     3\n"
        f"IMPULSE_EXACT                  TRUE\n"
        f"INIT_DATE                      1953.0\n"
        f"IDATE                          1953.0\n"
        f"STRICT_IDATE                   TRUE\n"
    )
    (d / "lt.exe.p").write_text(json.dumps(make_cold_draconic_p(base_p, ltep_v, hlist, da, db, asy), indent=2) + "\n")

    env = os.environ.copy()
    env.update({
        "DLOD_REF": "TRUE", "EXCLUDE": "true",
        "TRAIN_START": str(te_s), "TRAIN_END": str(te_e),
        "F9": "1", "LOCKA": "FALSE", "LOCKT": "FALSE",
        "METRIC": "CC", "TREND": "true", "ACCEL": "FALSE",
        "TIDE_LEGACY": "FALSE", "NUMBER_OF_PROCESSORS": "2",
        "TIMEOUT": "0", "TEST_ONLY": "FALSE",
        "REFINE": "TRUE", "REFINE_ANCHOR_SEED": "TRUE",
        "REFINE_HOMOTOPY": "TRUE", "REFINE_LAM": "0.50",
        "REFINE_ITERS": "80", "REFINE_STAGE1": "0",
    })
    t0 = time.time()
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    env_e = env.copy()
    env_e["REFINE"] = "FALSE"
    env_e["TEST_ONLY"] = "TRUE"
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env=env_e,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    dt = time.time() - t0

    legs_out = {}
    for idx, (nm, _, _) in enumerate(leg_specs, 1):
        arr = np.loadtxt(d / f"lte_results.{idx}.csv", delimiter=",")
        t, m, y = arr[:, 0], arr[:, 1], arr[:, 2]
        ok = (y != 0.0) & (t >= 1953.0) & (t <= (2015.5 if cond == "PRE2015" else 2026.5))
        tr = ok & ((t < te_s) | (t >= te_e))
        te = ok & (t >= te_s) & (t < te_e)
        legs_out[nm] = {
            "tr": round(corr(m[tr], y[tr]), 4),
            "test": round(corr(m[te], y[te]), 4),
        }

    kit_names = [nm for nm, _, _ in leg_specs if nm.startswith("KIT")]
    kit_tr = float(np.nanmean([legs_out[k]["tr"] for k in kit_names]))
    kit_te = float(np.nanmean([legs_out[k]["test"] for k in kit_names]))
    return {
        "slug": slug, "cond": cond, "family": fam_name, "cand": cname,
        "window": f"{te_s}-{te_e}", "te_s": te_s, "te_e": te_e,
        "kit_tr": round(kit_tr, 4), "kit_test": round(kit_te, 4),
        "kit30_tr": legs_out["KIT30"]["tr"], "kit30_test": legs_out["KIT30"]["test"],
        "legs": legs_out, "time_s": round(dt, 1),
    }


def z_and_p(obs_val, null_arr):
    arr = np.array(null_arr, dtype=float)
    mu, sd = float(np.mean(arr)), float(np.std(arr) + 1e-12)
    z = (obs_val - mu) / sd
    p = float((np.sum(arr >= obs_val) + 1) / (len(arr) + 1))
    return {"obs": round(float(obs_val), 4), "z": round(float(z), 2), "p": round(p, 4)}


def stitch_kit30(rows):
    ts, ms, os_ = [], [], []
    for r in sorted(rows, key=lambda x: x["te_s"]):
        arr = np.loadtxt(OUT_DIR / r["slug"] / "lte_results.4.csv", delimiter=",")  # Leg 4 = KIT30
        ok = (arr[:, 2] != 0.0) & (arr[:, 0] >= r["te_s"]) & (arr[:, 0] < r["te_e"])
        ts.append(arr[ok, 0]); ms.append(arr[ok, 1]); os_.append(arr[ok, 2])
    t = np.concatenate(ts); m = np.concatenate(ms); o = np.concatenate(os_)
    o_z = morph.zscore(morph.detrend_lin(t, o))
    m_z = morph.zscore(morph.detrend_lin(t, m))
    r_st = float(np.corrcoef(o_z, m_z)[0, 1])
    _, dtw2, _, _ = morph.constrained_dtw(o_z, m_z, window=2)
    ph_o, _ = morph.to_phonemes(o_z, smooth_win=3)
    ph_m, _ = morph.to_phonemes(m_z, smooth_win=3)
    ph2 = morph.phoneme_similarity(ph_o, ph_m, window=2)
    nr, nd, np_ = [], [], []
    for _ in range(200):
        sm = morph.fft_phase_surrogate(m_z, RNG)
        nr.append(float(np.corrcoef(o_z, sm)[0, 1]))
        _, dr, _, _ = morph.constrained_dtw(o_z, sm, window=2)
        nd.append(dr)
        phs, _ = morph.to_phonemes(sm, smooth_win=3)
        np_.append(morph.phoneme_similarity(ph_o, phs, window=2))
    return t, m_z, o_z, {"r": z_and_p(r_st, nr), "dtw2": z_and_p(dtw2, nd), "phon2": z_and_p(ph2, np_)}


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dlod_link = OUT_DIR / "dlod3.dat"
    if not dlod_link.exists():
        dlod_link.symlink_to(ROOT / "Dec2026/dlod3.dat")

    base_p = json.loads((SRC_QBO9 / "result.p").read_text())
    jobs = []
    for cond in ["FULL", "PRE2015"]:
        for fam in ["QBO6", "QBO9"]:
            for cand in CANDIDATES:
                for win in WINDOWS:
                    jobs.append((cond, fam, win, cand, base_p))

    print(f"Launching {len(jobs)} QBO Train/Test jobs across 8 workers (2 threads each)...")
    all_res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(run_job, jobs):
            all_res.append(res)

    print(f"\nFinished {len(all_res)} jobs in {time.time() - t0:.1f}s\n")
    grouped = {}
    for r in all_res:
        grouped.setdefault((r["cond"], r["family"], r["cand"]), []).append(r)

    summary = {}
    stitched_cache = {}
    print("=== QBO Rolling 10-Yr Sealed Train/Test A/B Comparison (1955–2015, 6 Decades) ===")
    for fam in ["QBO6", "QBO9"]:
        for cand_name in ["M3_imp", "M3_neut"]:
            for cond in ["FULL", "PRE2015"]:
                rows = sorted(grouped[(cond, fam, cand_name)], key=lambda x: x["te_s"])
                m_kit_tr = float(np.mean([r["kit_tr"] for r in rows]))
                m_kit_te = float(np.mean([r["kit_test"] for r in rows]))
                m_k30_te = float(np.mean([r["kit30_test"] for r in rows]))
                n_pos = sum(1 for r in rows if r["kit_test"] > 0)
                t_s, m_s, o_s, zinfo = stitch_kit30(rows)
                key = f"{cond}_{fam}_{cand_name}"
                stitched_cache[key] = (t_s, m_s, o_s, zinfo, rows)
                summary[key] = {
                    "kit6_mean_tr": round(m_kit_tr, 4),
                    "kit6_mean_te": round(m_kit_te, 4),
                    "kit30_mean_te": round(m_k30_te, 4),
                    "n_pos_decades": f"{n_pos}/6",
                    "stitched_kit30_1955_2015": zinfo,
                    "per_decade_kit6_te": {r["window"]: r["kit_test"] for r in rows},
                    "per_decade_kit30_te": {r["window"]: r["kit30_test"] for r in rows},
                }
                print(
                    f"  {key:22s}: 6-lvl TR={m_kit_tr:+.3f} TE={m_kit_te:+.3f} ({n_pos}/6) | "
                    f"KIT30 dec_TE={m_k30_te:+.3f} | Stitched KIT30 r={zinfo['r']['obs']:+.3f} (Z={zinfo['r']['z']:+.2f}σ, p={zinfo['r']['p']:.3f}) | "
                    f"DTW2={zinfo['dtw2']['obs']:+.3f} (Z={zinfo['dtw2']['z']:+.2f}σ) | Phon2 Z={zinfo['phon2']['z']:+.2f}σ"
                )

    (OUT_DIR / "qbo_ex2016_2020_tt_results.json").write_text(json.dumps({"summary": summary, "runs": all_res}, indent=2))

    # Pick best PRE2015 config vs its matching FULL control for plotting
    best_pre_key = max([k for k in summary if k.startswith("PRE2015_")], key=lambda k: summary[k]["kit6_mean_te"])
    match_full_key = best_pre_key.replace("PRE2015_", "FULL_")
    print(f"\nBest PRE2015 config: {best_pre_key} vs control {match_full_key}")

    # 3-Panel Comparison Figure
    fig = plt.figure(figsize=(14.8, 9.4), dpi=140, facecolor="#060b14")
    gs = fig.add_gridspec(3, 1, height_ratios=[1.1, 1.0, 1.0], hspace=0.38, left=0.07, right=0.97, top=0.895, bottom=0.065)

    s_pre = summary[best_pre_key]
    s_ful = summary[match_full_key]
    fig.suptitle(
        f"QBO Rolling 10-Yr Train/Test: Excluding 2016 & 2020 Disruptions ({best_pre_key} vs. {match_full_key})",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.96
    )
    fig.text(
        0.5, 0.923,
        f"6-Level Mean OOS (1955–2015): PRE2015 = {s_pre['kit6_mean_te']:+.3f} ({s_pre['n_pos_decades']}) vs FULL = {s_ful['kit6_mean_te']:+.3f} ({s_ful['n_pos_decades']})  |  "
        f"Stitched KIT30: PRE2015 r = {s_pre['stitched_kit30_1955_2015']['r']['obs']:+.3f} (Z={s_pre['stitched_kit30_1955_2015']['r']['z']:+.1f}σ) vs FULL r = {s_ful['stitched_kit30_1955_2015']['r']['obs']:+.3f}",
        color="#94a3b8", fontsize=9.2, ha="center"
    )

    # Panel A: Per-decade 6-level mean OOS bars (FULL vs PRE2015)
    axA = fig.add_subplot(gs[0])
    axA.set_facecolor("#0b1324")
    decs = [f"{s}-{e}" for s, e in WINDOWS]
    x = np.arange(len(decs))
    w = 0.34
    v_ful = [s_ful["per_decade_kit6_te"][d] for d in decs]
    v_pre = [s_pre["per_decade_kit6_te"][d] for d in decs]
    axA.bar(x - w / 2, v_ful, width=w, color="#f87171", alpha=0.72, label=f"{match_full_key} (with 2016/2020 in train, mean={s_ful['kit6_mean_te']:+.3f})")
    axA.bar(x + w / 2, v_pre, width=w, color="#34d399", alpha=0.95, label=f"{best_pre_key} (2016/2020 excluded, mean={s_pre['kit6_mean_te']:+.3f})")
    for i, (vf, vp) in enumerate(zip(v_ful, v_pre)):
        axA.text(i - w / 2, vf + (0.03 if vf >= 0 else -0.08), f"{vf:+.2f}", color="#fca5a5", fontsize=8.0, ha="center", fontweight="bold")
        axA.text(i + w / 2, vp + (0.03 if vp >= 0 else -0.08), f"{vp:+.2f}", color="#6ee7b7", fontsize=8.0, ha="center", fontweight="bold")
    axA.axhline(0, color="#64748b", lw=0.8)
    axA.set_xticks(x)
    axA.set_xticklabels(decs, color="#f8fafc", fontsize=9.0, fontweight="bold")
    axA.set_ylabel("6-Level Mean OOS CC", color="#e2e8f0", fontsize=9.5)
    axA.set_title("(A) Per-Decade Sealed 10-Yr OOS Skill (6 KIT Pressure Levels, 70 → 15 hPa)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=5)
    axA.tick_params(colors="#cbd5e1", labelsize=8.5)
    axA.legend(loc="lower right", frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.2)
    for sp in axA.spines.values(): sp.set_color("#334155")

    # Panel B: Stitched KIT30 OOS (PRE2015)
    axB = fig.add_subplot(gs[1])
    axB.set_facecolor("#0b1324")
    tp, mp, op, zp, _ = stitched_cache[best_pre_key]
    for seam in range(1965, 2015, 10):
        axB.axvline(seam, color="#475569", lw=0.7, ls=":", alpha=0.65)
    axB.plot(tp, op, color="#94a3b8", lw=1.0, alpha=0.72, label="Observed KIT 30 hPa QBO")
    axB.plot(tp, mp, color="#34d399", lw=1.4, alpha=0.95,
             label=f"{best_pre_key} Strictly Stitched OOS (r={zp['r']['obs']:+.3f}, Z={zp['r']['z']:+.2f}σ, DTW2={zp['dtw2']['obs']:+.3f})")
    axB.set_xlim(1955, 2015)
    axB.set_ylabel("Std. QBO30 (σ)", color="#e2e8f0", fontsize=9.5)
    axB.set_title(f"(B) Strictly Stitched 10-Yr Sealed OOS — {best_pre_key} (2016 & 2020 Disruptions Excluded from Training)", color="#f8fafc", fontsize=10.3, fontweight="bold", pad=5)
    axB.tick_params(colors="#cbd5e1", labelsize=8.5)
    axB.legend(loc="upper left", ncol=2, frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    for sp in axB.spines.values(): sp.set_color("#334155")

    # Panel C: Stitched KIT30 OOS (FULL control)
    axC = fig.add_subplot(gs[2])
    axC.set_facecolor("#0b1324")
    tf, mf, of, zf, _ = stitched_cache[match_full_key]
    for seam in range(1965, 2015, 10):
        axC.axvline(seam, color="#475569", lw=0.7, ls=":", alpha=0.65)
    axC.plot(tf, of, color="#94a3b8", lw=1.0, alpha=0.72, label="Observed KIT 30 hPa QBO")
    axC.plot(tf, mf, color="#f87171", lw=1.4, alpha=0.92,
             label=f"{match_full_key} Strictly Stitched OOS (r={zf['r']['obs']:+.3f}, Z={zf['r']['z']:+.2f}σ, DTW2={zf['dtw2']['obs']:+.3f})")
    axC.set_xlim(1955, 2015)
    axC.set_ylabel("Std. QBO30 (σ)", color="#e2e8f0", fontsize=9.5)
    axC.set_xlabel("Year  (dotted vertical lines = 10-year sealed-test seams)", color="#cbd5e1", fontsize=9.2)
    axC.set_title(f"(C) Control: Strictly Stitched 10-Yr Sealed OOS — {match_full_key} (2016 & 2020 Disruptions Included in Training)", color="#f8fafc", fontsize=10.3, fontweight="bold", pad=5)
    axC.tick_params(colors="#cbd5e1", labelsize=8.5)
    axC.legend(loc="upper left", ncol=2, frameon=True, facecolor="#060b14", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    for sp in axC.spines.values(): sp.set_color("#334155")

    out_png = OUT_DIR / "qbo_ex2016_2020_ab.png"
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved PNG: {out_png}")


if __name__ == "__main__":
    main()
