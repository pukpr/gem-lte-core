#!/usr/bin/env python3
"""89-Quad Kaplan Global SST Reconstruction & 1880-1949 OOS Backcast using
Simplified Ephemeris Basin Seeds (MEEUS_JA for Indo-Pacific/Global + MEEUS_JA_AMO for North Atlantic),
with per-quad lag delays (strictly 1950-2023) and separate CO2/AGW radiative forcing trend.

Protocol (strictly zero pre-1950 leakage):
  - Train window: 1950.0 - 2023.0 (pre-1950 values zero-padded in every lt.exe input file)
  - OOS Backcast: 1880.0 - 1949.917 (70 years, 840 months never seen during AGW, lag, or LTE fitting)
  - Separate AGW trend: f_AGW(t) = ln(CO2(t)/290.8) fitted per quad on 1950-2023 ONLY, subtracted
    before LTE fitting (TREND=FALSE), then re-added for Total Global SST reconstruction.
  - Basin seeds:
      * North Atlantic (lat >= 0, lon in [-90, +30]): TIDES=MEEUS_JA_AMO (JA33_AMO_RELAX_L002)
      * Western Indian (lat in [-20,20], lon in [30,70]): TIDES=MEEUS_JA (IODW seed, mb=0.01)
      * Eastern Indian (lat in [-20,20], lon in [90,110]): TIDES=MEEUS_JA (IODE seed, mb=0.01)
      * North Pacific (lat >= 20, Pac lon): TIDES=MEEUS_JA (PDO seed, mb=0.01)
      * West/Central Pacific: TIDES=MEEUS_JA (NINO4 seed, mb=0.01)
      * East Pacific & Southern Ocean: TIDES=MEEUS_JA (NINO3.4 seed, mb=0.01)
  - Ocean-area prorating across all 89 quads (97.8% of Kaplan ocean area), validated against
    Kaplan global SST, HadSST4, and NOAA ERSST.

Outputs:
  - experiments/Dec2026/kaplan89_simplified_ephemeris/kaplan89_se_results.json
  - experiments/Dec2026/kaplan89_simplified_ephemeris/global_sst_se_1880_2023.csv
  - experiments/Dec2026/kaplan89_simplified_ephemeris/kaplan89_se_backcast.png
  - experiments/Dec2026/kaplan89_simplified_ephemeris/kaplan89_se_quad_map.png
"""
import concurrent.futures, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import netCDF4 as nc4
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/kaplan89_simplified_ephemeris"
OUT.mkdir(parents=True, exist_ok=True)

NC = EXP / "Feb2026/k_sst/sst.mean.anom.nc"
RAW_REF = EXP / "Oct2026_quad5_refine/_global_sst/raw"
ENSO_OPT = EXP / "Feb2026/enso_opt"
DLOD3 = EXP / "Dec2026/dlod3.dat"
QUAD_NAMES_FILE = EXP / "Dec2026/kaplan89_x8_manifold/quad_names.txt"

sys.path.insert(0, str(EXP / "Sep2026"))
import global_sst_from_quads as G  # noqa: E402

T_START, T_TRAIN, T_END = 1880.0, 1950.0, 2023.95
T_GRID = np.round(np.arange(1880 * 12, 2024 * 12) / 12.0, 6)
K_GRID = np.array([G.month_key(x) for x in T_GRID])

# Historical atmospheric CO2 (ppm, Law Dome + NOAA Mauna Loa annual/decadal benchmarks)
CO2_YR = np.array([1880, 1890, 1900, 1910, 1920, 1930, 1940, 1950,
                   1958, 1965, 1970, 1975, 1980, 1985, 1990, 1995,
                   2000, 2005, 2010, 2015, 2020, 2023, 2024], dtype=float)
CO2_PPM = np.array([290.8, 294.4, 295.8, 299.7, 303.0, 307.2, 311.0, 311.3,
                    315.3, 320.0, 325.7, 331.1, 338.7, 346.1, 354.4, 360.8,
                    369.5, 379.8, 389.9, 400.8, 414.2, 421.1, 424.6], dtype=float)


def agw_forcing(t):
    co2 = np.interp(t, CO2_YR, CO2_PPM)
    return np.log(co2 / 290.8)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def lin_detrend(t, y):
    ok = np.isfinite(y)
    out = np.full_like(y, np.nan)
    out[ok] = y[ok] - np.polyval(np.polyfit(t[ok], y[ok], 1), t[ok])
    return out


def boxcar(x, k=60):
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]


def hp(x, k=60):
    return x - boxcar(x, k)


def ann(y):
    n = (len(y) // 12) * 12
    return np.nanmean(y[:n].reshape(-1, 12), axis=1)


def bretherton_p(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    r = float(np.corrcoef(x, y)[0, 1])
    a = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    b = float(np.corrcoef(y[:-1], y[1:])[0, 1])
    neff = max(3.0, len(x) * (1.0 - a * b) / max(1.0 + a * b, 1e-6))
    tt = r * math.sqrt((neff - 2.0) / max(1e-12, 1.0 - r * r))
    return float(2.0 * stats.t.sf(abs(tt), neff - 2.0)), float(neff)


def parse_lat_lon(qname):
    m = re.match(r"k([NS])(\d+)_([EW])(\d+)", qname)
    lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
    lon = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
    return lat, lon


def assign_seed(qname):
    """Assign each of the 89 Kaplan quads to its physical basin seed from the Gist."""
    lat, lon = parse_lat_lon(qname)
    # North Atlantic (lat >= 0, lon in [-90, +30], excluding E Pacific kN000_W090)
    if lat >= 0 and (-90 <= lon <= 30) and not (lat == 0 and lon == -90):
        return "AMO_JA"
    # Western Indian Ocean
    if -20 <= lat <= 20 and 30 <= lon <= 70:
        return "IODW"
    # Eastern Indian Ocean
    if -20 <= lat <= 20 and 90 <= lon <= 110:
        return "IODE"
    # North Pacific
    if lat >= 20 and (lon >= 130 or lon <= -110):
        return "PDO"
    # West / Central Equatorial & South-West Pacific
    if -20 <= lat <= 0 and (lon >= 130 or lon <= -150):
        return "NINO4"
    # East Pacific & Southern Ocean
    return "NINO34"


# Load exact seed .p & .resp templates from our Gist runs
SEED_CFG = {
    "NINO34": (EXP / "Dec2026/zero_params/mb_check/IP5_mb0.01", 1, "MEEUS_JA"),
    "NINO4":  (EXP / "Dec2026/nino34_nino4_ja/N2_1880_RELAX",  2, "MEEUS_JA"),
    "PDO":    (EXP / "Dec2026/zero_params/mb_check/IP5_mb0.01", 3, "MEEUS_JA"),
    "IODW":   (EXP / "Dec2026/zero_params/mb_check/IP5_mb0.01", 4, "MEEUS_JA"),
    "IODE":   (EXP / "Dec2026/zero_params/mb_check/IP5_mb0.01", 5, "MEEUS_JA"),
    "AMO_JA": (EXP / "Dec2026/pdo_atl_ja/runs/JA33_AMO_RELAX_L002", 3, "MEEUS_JA_AMO"),
}

SEED_DATA = {}
for sname, (sdir, sleg, tides) in SEED_CFG.items():
    p_shared = json.loads((sdir / "lt.exe.p").read_text())
    p_leg = json.loads((sdir / f"lt.exe.p.{sleg}").read_text())
    p_use = dict(p_shared)
    for k in ("ltep", "harm", "IR", "mb", "besk"):
        if k in p_leg:
            p_use[k] = p_leg[k]
    if tides == "MEEUS_JA":
        for k in ("meeus_c", "meeus_c_names", "meeus_tides"):
            p_use.pop(k, None)
    resp_raw = (sdir / "lt.exe.resp").read_text()
    SEED_DATA[sname] = (p_use, resp_raw, tides)


def load_kaplan_all(names):
    ds = nc4.Dataset(NC)
    lat = ds.variables["lat"][:].astype(float)
    lon = ds.variables["lon"][:].astype(float)
    tv = ds.variables["time"]
    cal = nc4.num2date(tv[:], tv.units)
    keys = np.array([c.year * 12 + c.month - 1 for c in cal])
    sel = (keys >= K_GRID[0]) & (keys <= K_GRID[-1])
    keys_s, sst = keys[sel], ds.variables["sst"][sel]
    field = (keys_s, sst, lat, lon)
    weights, covered = G.ocean_area_weights(names, field)

    def to_grid(vals):
        out = np.full(len(K_GRID), np.nan)
        pos = {k: i for i, k in enumerate(K_GRID)}
        for k, v in zip(keys_s, vals):
            if k in pos and np.isfinite(v):
                out[pos[k]] = v
        return out

    quads = {}
    for n in names:
        ls, os_ = G.box_cells(n, lat, lon)
        m = np.zeros(sst.shape[1:], bool)
        m[np.ix_(ls, os_)] = True
        quads[n] = to_grid(G.global_mean(sst, lat, m))
    glob = to_grid(G.global_mean(sst, lat))
    cov = to_grid(G.global_mean(sst, lat, covered))
    area = np.cos(np.deg2rad(lat))[:, None] * (~np.ma.getmaskarray(sst)).mean(axis=0)
    cov_frac = float(area[covered].sum() / area.sum())
    return quads, weights, glob, cov, cov_frac


def load_ref_series():
    refs = {}
    # HadSST4 (year,month,anomaly,...)
    if (RAW_REF / "hadsst4_globe.csv").exists():
        lines = (RAW_REF / "hadsst4_globe.csv").read_text().splitlines()[1:]
        vals = np.full(len(K_GRID), np.nan)
        pos = {k: i for i, k in enumerate(K_GRID)}
        for ln in lines:
            parts = ln.split(",")
            if len(parts) < 3:
                continue
            try:
                key = int(parts[0]) * 12 + int(parts[1]) - 1
                if key in pos:
                    vals[pos[key]] = float(parts[2])
            except ValueError:
                continue
        refs["HadSST4"] = vals
    # NOAA ERSST
    if (RAW_REF / "noaa_ocean.csv").exists():
        lines = (RAW_REF / "noaa_ocean.csv").read_text().splitlines()
        vals = np.full(len(K_GRID), np.nan)
        pos = {k: i for i, k in enumerate(K_GRID)}
        for ln in lines:
            if not ln.strip() or ln.startswith("#") or ln[0].isalpha():
                continue
            parts = ln.split(",")
            if len(parts) < 2:
                continue
            try:
                ym = parts[0].strip()
                if len(ym) == 6 and ym.isdigit():
                    key = int(ym[:4]) * 12 + int(ym[4:]) - 1
                elif "-" in ym:
                    key = int(ym.split("-")[0]) * 12 + int(ym.split("-")[1]) - 1
                else:
                    key = G.month_key(float(ym))
                if key in pos:
                    vals[pos[key]] = float(parts[1])
            except ValueError:
                continue
        refs["NOAA_ERSST"] = vals
    return refs


def choose_blind_lag_1950(y_resid, ref_series, lags=(-4, -2, 0, 2, 4, 6, 8)):
    """Select optimal lag delay strictly on 1950-2023 (zero pre-1950 leakage)."""
    tr = (T_GRID >= T_TRAIN) & (T_GRID <= T_END) & np.isfinite(y_resid) & np.isfinite(ref_series)
    best_lag, best_r = 0, -1.0
    for lag in lags:
        if lag > 0:
            a, b = y_resid[lag:], ref_series[:-lag]
            m = tr[lag:] & np.isfinite(a) & np.isfinite(b)
        elif lag < 0:
            a, b = y_resid[:lag], ref_series[-lag:]
            m = tr[:lag] & np.isfinite(a) & np.isfinite(b)
        else:
            a, b = y_resid, ref_series
            m = tr
        if m.sum() < 100:
            continue
        r = abs(float(np.corrcoef(a[m], b[m])[0, 1]))
        if r > best_r:
            best_r, best_lag = r, lag
    return best_lag, best_r


def run_one_quad(args):
    qname, seed_name, y_raw, lag, use_refine = args
    rroot = OUT / ("runs_basin" if use_refine else "runs_frozen")
    wd = rroot / qname
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)

    # 1. Fit AGW trend strictly on 1950-2023 ONLY (zero pre-1950 leakage!)
    f_agw = agw_forcing(T_GRID)
    tr_mask = (T_GRID >= T_TRAIN) & (T_GRID <= T_END) & np.isfinite(y_raw)
    X_agw = np.column_stack([np.ones(tr_mask.sum()), f_agw[tr_mask]])
    beta_agw, _, _, _ = np.linalg.lstsq(X_agw, y_raw[tr_mask], rcond=None)
    y_agw = beta_agw[0] + beta_agw[1] * f_agw
    y_anom = y_raw - y_agw

    # 2. Zero-pad pre-1950 strictly so lt.exe cannot see ANY 1880-1949 observation!
    y_pad = np.where((T_GRID >= T_TRAIN) & np.isfinite(y_anom), y_anom, 0.0)
    if lag > 0:
        t_sh, y_sh = T_GRID[:-lag], y_pad[lag:]
    elif lag < 0:
        t_sh, y_sh = T_GRID[-lag:], y_pad[:lag]
    else:
        t_sh, y_sh = T_GRID, y_pad
    np.savetxt(wd / f"{qname}.dat", np.column_stack([t_sh, y_sh]), fmt="%.6f\t%.6f")

    p_use, resp_raw, tides = SEED_DATA[seed_name]
    (wd / "lt.exe.p").write_text(json.dumps(p_use, indent=1) + "\n")

    # Build clean 1-leg resp (TRAIN_START=1950.0, TRAIN_END=2023.0, TREND=FALSE, IDATE=1882.0)
    overrides = {
        "LEGS": "1",
        "LEG_WINDINGS": "FALSE",
        "CLIMATE_INDEX": f"{qname}.dat",
        "TIDES": tides,
        "TREND": "FALSE",
        "ACCEL": "FALSE",
        "IDATE": "1882.0000",
        "INIT_DATE": "1882.0000",
        "TRAIN_START": "1950.0000",
        "TRAIN_END": "2023.0000",
        "EXCLUDE": "FALSE",
        "F9": "-1",
    }
    lines, seen = [], set()
    for ln in resp_raw.splitlines():
        key = ln.split()[0] if ln.strip() else ""
        if key in ("LEG_P", "LEG_WEIGHT"):
            continue
        if key in overrides:
            ln = f"{key:<31s}{overrides[key]}"
            seen.add(key)
        lines.append(ln)
    for k, val in overrides.items():
        if k not in seen:
            lines.append(f"{k:<31s}{val}")
    (wd / "lt.exe.resp").write_text("\n".join(lines) + "\n")

    env = dict(os.environ, NUMBER_OF_PROCESSORS="1", TIMEOUT="0",
               REFINE="TRUE" if use_refine else "FALSE",
               TEST_ONLY="FALSE" if use_refine else "TRUE",
               REFINE_MEEUS="FALSE", REFINE_HOMOTOPY="FALSE",
               REFINE_ROUNDS="2", REFINE_ITERS="40", REFINE_HARM_SCREEN="FALSE")
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
    if use_refine:
        env.update(REFINE="FALSE", TEST_ONLY="TRUE")
        subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=60)

    a = np.loadtxt(wd / "lte_results.csv", delimiter=",")
    mm = a[:, 1]
    mod_lte = np.full(len(T_GRID), np.nan)
    if lag > 0:
        mod_lte[lag:lag + len(mm)] = mm
    elif lag < 0:
        mod_lte[:len(mm)] = mm
    else:
        mod_lte[:len(mm)] = mm

    mod_tot = mod_lte + y_agw
    m_tr = (T_GRID >= T_TRAIN) & (T_GRID <= T_END) & np.isfinite(y_raw) & np.isfinite(mod_tot)
    m_bc = (T_GRID >= 1882.0) & (T_GRID < T_TRAIN) & np.isfinite(y_raw) & np.isfinite(mod_tot)
    return {
        "qname": qname,
        "seed": seed_name,
        "tides": tides,
        "lag": lag,
        "agw_slope": round(float(beta_agw[1]), 4),
        "mod_lte": mod_lte,
        "mod_agw": y_agw,
        "mod_tot": mod_tot,
        "TR_tot": round(corr(y_raw[m_tr], mod_tot[m_tr]), 4),
        "TR_lte": round(corr(y_anom[m_tr], mod_lte[m_tr]), 4),
        "BC_tot": round(corr(y_raw[m_bc], mod_tot[m_bc]), 4),
        "BC_lte": round(corr(y_anom[m_bc], mod_lte[m_bc]), 4),
        "BC_detr": round(corr(lin_detrend(T_GRID[m_bc], y_raw[m_bc]), lin_detrend(T_GRID[m_bc], mod_tot[m_bc])), 4),
    }


def eval_window(obs, mod, lo, hi):
    m = (T_GRID >= lo) & (T_GRID < hi) & np.isfinite(obs) & np.isfinite(mod)
    o, p, tt = obs[m], mod[m], T_GRID[m]
    od, pd = lin_detrend(tt, o), lin_detrend(tt, p)
    oh, ph = hp(o), hp(p)
    pv, neff = bretherton_p(od, pd)
    return {
        "n": int(m.sum()),
        "r_raw": round(float(np.corrcoef(o, p)[0, 1]), 4),
        "r_detr": round(float(np.corrcoef(od, pd)[0, 1]), 4),
        "r_detr_ann": round(float(np.corrcoef(ann(od), ann(pd))[0, 1]), 4),
        "r_hp": round(float(np.corrcoef(oh, ph)[0, 1]), 4),
        "rms": round(float(np.sqrt(np.mean((o - p) ** 2))), 4),
        "p_detr": pv,
        "neff_detr": round(neff, 1),
    }


def plot_results(recon_tot, recon_lte, recon_agw, glob, refs, quad_res, summary):
    # 1. Global SST Backcast & AGW Decomposition Plot
    fig, axs = plt.subplots(3, 1, figsize=(15.5, 11.2), sharex=True, dpi=150,
                            gridspec_kw={"height_ratios": [1.15, 1.0, 0.95], "hspace": 0.36})
    for ax in axs:
        ax.axvspan(1880.0, 1950.0, color="#fff2e2", alpha=0.85, lw=0)
        ax.axvline(1950.0, color="#64748b", ls="--", lw=1.1)
        ax.axhline(0.0, color="#94a3b8", lw=0.6)
        ax.grid(True, axis="y", ls=":", color="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: Total Global SST (Lunisolar + Separate CO2/AGW)
    ax = axs[0]
    m_k = summary["Kaplan"]
    ax.plot(T_GRID, glob, color="#1d4ed8", lw=0.80, alpha=0.72, label="Observed Kaplan Global SST (raw monthly)")
    if "HadSST4" in refs:
        ax.plot(T_GRID, refs["HadSST4"], color="#0f766e", lw=0.70, alpha=0.55, label="Observed HadSST4 Global (raw monthly)")
    ax.plot(T_GRID, recon_agw, color="#475569", lw=1.25, ls="--", alpha=0.85, label="Separate CO2/AGW Trend (fitted 1950–2023 only)")
    ax.plot(T_GRID, recon_tot, color="#dc2626", lw=1.00, alpha=0.94,
            label=f"89-Quad Total (LTE + AGW): Fit 1950–2023 r={m_k['Fit 1950-2023']['r_raw']:+.3f} | Backcast 1880–1949 r={m_k['Backcast 1880-1949']['r_raw']:+.3f}")
    ax.set_ylabel("Global SST (°C)", fontsize=9)
    ax.legend(loc="upper left", fontsize=8.0, ncol=2, framealpha=0.93)
    ax.set_title(
        f"A. Area-Prorated 89-Quad Global SST (Simplified Ephemeris + Separate CO2/AGW): "
        f"Fit 1950–2023 r={m_k['Fit 1950-2023']['r_raw']:+.3f} (RMS {m_k['Fit 1950-2023']['rms']:.3f}°C) | "
        f"Blind Backcast 1880–1949 r={m_k['Backcast 1880-1949']['r_raw']:+.3f} (RMS {m_k['Backcast 1880-1949']['rms']:.3f}°C)",
        loc="left", fontsize=9.4, fontweight="bold"
    )

    # Panel B: Pure Lunisolar Internal Variability (AGW removed from both)
    ax = axs[1]
    glob_noagw = glob - recon_agw
    m_bc = (T_GRID >= 1882.0) & (T_GRID < 1950.0) & np.isfinite(glob_noagw) & np.isfinite(recon_lte)
    m_tr = (T_GRID >= 1950.0) & (T_GRID <= 2023.0) & np.isfinite(glob_noagw) & np.isfinite(recon_lte)
    ax.plot(T_GRID, glob_noagw, color="#1d4ed8", lw=0.78, alpha=0.74, label="Observed Kaplan minus AGW (internal variability)")
    ax.plot(T_GRID, recon_lte, color="#dc2626", lw=1.00, alpha=0.94,
            label=f"Pure Lunisolar LTE (TREND=FALSE): Fit r={corr(glob_noagw[m_tr], recon_lte[m_tr]):+.3f} | Blind Backcast 1882–1949 r={corr(glob_noagw[m_bc], recon_lte[m_bc]):+.3f}")
    ax.set_ylabel("Internal SST (°C)", fontsize=9)
    ax.legend(loc="upper left", fontsize=8.1, ncol=2, framealpha=0.93)
    ax.set_title(
        f"B. Pure Lunisolar Internal Variability (AGW Removed, Zero Trend): "
        f"Fit 1950–2023 r_detr={m_k['Fit 1950-2023']['r_detr']:+.3f} | "
        f"Blind Backcast 1880–1949 r_detr={m_k['Backcast 1880-1949']['r_detr']:+.3f} (ann {m_k['Backcast 1880-1949']['r_detr_ann']:+.3f}, p={m_k['Backcast 1880-1949']['p_detr']:.4f})",
        loc="left", fontsize=9.4, fontweight="bold"
    )

    # Panel C: Rapid Excursions HP (<5 yr) Global SST
    ax = axs[2]
    gh = hp(np.where(np.isfinite(glob), glob, 0.0))
    rh = hp(np.where(np.isfinite(recon_lte), recon_lte, 0.0))
    ax.plot(T_GRID, gh, color="#1d4ed8", lw=0.75, alpha=0.74, label="Observed Kaplan Global HP (<5 yr)")
    ax.plot(T_GRID, rh, color="#dc2626", lw=0.95, alpha=0.93,
            label=f"89-Quad Lunisolar HP: Fit r={m_k['Fit 1950-2023']['r_hp']:+.3f} | Blind Backcast 1880–1949 r={m_k['Backcast 1880-1949']['r_hp']:+.3f}")
    ax.set_ylabel("HP (<5 yr, °C)", fontsize=9)
    ax.set_xlabel("Year (1880–1949 Blind OOS Backcast shaded | 1950–2023 Train, Raw Monthly F9=-1)", fontsize=9.5)
    ax.set_xlim(1880.0, 2024.0)
    ax.legend(loc="upper left", fontsize=8.1, ncol=2, framealpha=0.93)
    ax.set_title(
        f"C. Global Rapid Excursions (HP <5 yr): Fit 1950–2023 r={m_k['Fit 1950-2023']['r_hp']:+.3f} | "
        f"Blind Backcast 1880–1949 r={m_k['Backcast 1880-1949']['r_hp']:+.3f}",
        loc="left", fontsize=9.4, fontweight="bold"
    )

    fig.suptitle("89-Quad Kaplan Global SST Reconstruction & 1880–1949 OOS Backcast (MEEUS_JA + MEEUS_JA_AMO Basin Seeds + Separate AGW)",
                 x=0.01, ha="left", fontsize=11.3, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.925, bottom=0.055)
    fig.savefig(OUT / "kaplan89_se_backcast.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT / 'kaplan89_se_backcast.png'}")

    # 2. 89-Quad Spatial Skill Map (1880-1949 Backcast detrended r)
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=150)
    lats, lons, vals, seeds = [], [], [], []
    for r in quad_res:
        la, lo = parse_lat_lon(r["qname"])
        lats.append(la); lons.append(lo); vals.append(r["BC_detr"]); seeds.append(r["seed"])
    sc = ax.scatter(lons, lats, c=vals, cmap="RdBu_r", vmin=-0.4, vmax=0.6, s=260, marker="s", edgecolors="#334155", lw=0.6)
    for la, lo, v, sd in zip(lats, lons, vals, seeds):
        mk = "*" if sd == "AMO_JA" else ""
        ax.text(lo, la, f"{v:+.2f}{mk}", ha="center", va="center", fontsize=5.8,
                color="white" if abs(v) > 0.35 else "#0f172a", fontweight="bold")
    cb = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.88)
    cb.set_label("1880–1949 Blind Backcast Detrended r", fontsize=9)
    n_pos = sum(1 for v in vals if np.isfinite(v) and v > 0)
    ax.set_xlim(-185, 185); ax.set_ylim(-75, 92)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.grid(True, ls=":", color="#cbd5e1")
    ax.set_title(
        f"89 Kaplan Quads — Blind 1880–1949 Backcast Detrended r ({n_pos}/89 positive, median {np.nanmedian(vals):+.3f})  [* = MEEUS_JA_AMO North Atlantic seed]",
        loc="left", fontsize=9.8, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(OUT / "kaplan89_se_quad_map.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT / 'kaplan89_se_quad_map.png'}")


def main():
    t0 = time.time()
    names = QUAD_NAMES_FILE.read_text().split()
    quads, weights, glob, cov, cov_frac = load_kaplan_all(names)
    refs = load_ref_series()
    print(f"Loaded {len(names)} Kaplan quads (ocean area coverage = {cov_frac*100:.1f}%), refs={list(refs.keys())}", flush=True)

    # Reference series for strict 1950-2023 blind lag selection (zero pre-1950 leakage):
    # Use each basin's primary index (NINO3.4 for Indo-Pacific, AMO_ERSST_VO for North Atlantic)
    n34_a = np.loadtxt(EXP / "Dec2026/data/nino34.dat")
    amo_a = np.loadtxt(EXP / "Oct2026_generator/legs/amo_family/data/amo_ersst_vo.dat")
    ref_n34 = np.interp(T_GRID, n34_a[:, 0], n34_a[:, 1])
    ref_amo = np.interp(T_GRID, amo_a[:, 0], amo_a[:, 1])

    f_agw = agw_forcing(T_GRID)
    rroot = OUT / "runs_basin"
    rroot.mkdir(parents=True, exist_ok=True)
    if not (rroot / "dlod3.dat").exists():
        (rroot / "dlod3.dat").symlink_to(DLOD3)

    jobs = []
    seed_counts = {}
    for q in names:
        sd = assign_seed(q)
        seed_counts[sd] = seed_counts.get(sd, 0) + 1
        y = quads[q]
        # Remove 1950-2023 AGW before blind lag scan
        tr = (T_GRID >= T_TRAIN) & (T_GRID <= T_END) & np.isfinite(y)
        X = np.column_stack([np.ones(tr.sum()), f_agw[tr]])
        b, _, _, _ = np.linalg.lstsq(X, y[tr], rcond=None)
        y_res = y - (b[0] + b[1] * f_agw)
        lag, _ = choose_blind_lag_1950(y_res, ref_amo if sd == "AMO_JA" else ref_n34)
        jobs.append((q, sd, y, lag, True))

    print("Basin seed counts:", seed_counts, flush=True)
    quad_res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(run_one_quad, jobs), 1):
            quad_res.append(r)
            if i % 15 == 0 or i == len(jobs):
                print(f"  [{i:2d}/{len(jobs)}] {r['qname']} ({r['seed']}, lag={r['lag']:+d}m) "
                      f"TR={r['TR_tot']:+.3f} BC_tot={r['BC_tot']:+.3f} BC_detr={r['BC_detr']:+.3f} ({time.time()-t0:.0f}s)", flush=True)

    # Ocean-area prorating across all 89 quads
    w_arr = np.array([weights[r["qname"]] for r in quad_res])
    M_tot = np.vstack([r["mod_tot"] for r in quad_res])
    M_lte = np.vstack([r["mod_lte"] for r in quad_res])
    M_agw = np.vstack([r["mod_agw"] for r in quad_res])
    val = np.isfinite(M_tot)
    w_eff = np.where(val, w_arr[:, None], 0.0)
    w_sum = np.maximum(w_eff.sum(axis=0), 1e-12)
    recon_tot = np.sum(np.where(val, M_tot * w_arr[:, None], 0.0), axis=0) / w_sum
    recon_lte = np.sum(np.where(val, M_lte * w_arr[:, None], 0.0), axis=0) / w_sum
    recon_agw = np.sum(np.where(val, M_agw * w_arr[:, None], 0.0), axis=0) / w_sum

    # Validate against Kaplan, HadSST4, NOAA_ERSST + AGW-only baseline
    windows = [
        ("Fit 1950-2023", 1950.0, 2024.0),
        ("Backcast 1880-1949", 1882.0, 1950.0),
        ("Backcast 1880-1914", 1882.0, 1915.0),
        ("Backcast 1915-1949", 1915.0, 1950.0),
    ]
    targets = {"Kaplan": glob, "Kaplan_covered": cov, **refs}
    summary = {}
    agw_base = {}
    print("\n=== Global SST Reconstruction Validation (1950-2023 Train -> 1880-1949 Blind OOS Backcast) ===")
    for tname, obs in targets.items():
        summary[tname] = {}
        agw_base[tname] = {}
        print(f"\n[{tname}]")
        for wname, lo, hi in windows:
            s_tot = eval_window(obs, recon_tot, lo, hi)
            s_agw = eval_window(obs, recon_agw, lo, hi)
            summary[tname][wname] = s_tot
            agw_base[tname][wname] = s_agw
            print(f"  {wname:<20s}: r_raw={s_tot['r_raw']:+.3f} (AGW-only {s_agw['r_raw']:+.3f}) | "
                  f"r_detr={s_tot['r_detr']:+.3f} (ann {s_tot['r_detr_ann']:+.3f}, p={s_tot['p_detr']:.4f}) | "
                  f"r_hp={s_tot['r_hp']:+.3f} | RMS={s_tot['rms']:.4f} (AGW {s_agw['rms']:.4f})")

    # Save CSV and JSON
    np.savetxt(
        OUT / "global_sst_se_1880_2023.csv",
        np.column_stack([T_GRID, recon_tot, recon_lte, recon_agw, glob, cov]),
        delimiter=",", fmt="%.5f",
        header="t,recon_total,recon_lte_internal,recon_agw,kaplan_global,kaplan_covered"
    )
    quad_meta = [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in quad_res]
    (OUT / "kaplan89_se_results.json").write_text(json.dumps({
        "coverage_frac": cov_frac,
        "seed_counts": seed_counts,
        "global_summary": summary,
        "agw_only_baseline": agw_base,
        "quads": quad_meta,
    }, indent=2) + "\n")

    plot_results(recon_tot, recon_lte, recon_agw, glob, refs, quad_res, summary)


if __name__ == "__main__":
    main()
