#!/usr/bin/env python3
"""
Kaplan SST reconstruction from the shared cross-basin manifold, one quad at a time.

Manifold: the 8-leg tied-Bessel co-fit X8B3_LEG_TIE (MEEUS_MAIN, NM=1, H=[7],
BESK_TIE=TRUE; LPAP + meeus_c fixed). Each 20-deg Kaplan quad is fitted as a single
leg with the manifold FROZEN (REFINE_FREEZE_MANIFOLD=TRUE): only the per-quad
ltep (k1), IR, tied-Bessel impA/impB/offs and the linear LTE regression are free.
The quad models are then prorated by ocean area into a global SST.

Modes
  HP  : quads 60-month high-passed (<5 yr), as the Indian/Atlantic legs of the 8-leg fit
  RAW : quads as-is (TREND=TRUE gives a per-quad linear trend)
Each quad is shifted by its own lag relative to NINO3.4, chosen on 1882-2000 only
(max |r| of the high-passed series over lags -3..+9 months; 0 if peak |r| < 0.15).
High-pass inputs are blind: the training span is filtered on its own (hp_blind), so no
training value sees post-2000 data.

Train 1882-2000, blind holdout 2000-2023.
Reference: (a) the same quads' observations prorated (covered mean),
           (b) the full Kaplan cos-lat global mean.
Control "ENSO-only": the 8-leg NINO3.4 model (no quads) regressed on the target over 1882-2000.

Needs enso_opt with BESK_TIE and REFINE_FREEZE_MANIFOLD (2026-12-09).
"""
import argparse, concurrent.futures, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

EXP = Path("/home/paul/gemini/gem-lte-core/experiments")
OUT = EXP / "Dec2026/kaplan89_x8_manifold"
NC = EXP / "Feb2026/k_sst/sst.mean.anom.nc"
QUAD_LIST = EXP / "Oct2026_quad5_besk/_global_sst/extrap1880"   # the 89 quad names
MAN = EXP / "Dec2026/atl3_fast_hp/runs_x8b2/X8B3_LEG_TIE"
SEED_LEG = 2                                                   # NINO3.4 per-leg params as seed
ENSO_OPT = EXP / "Feb2026/enso_opt"
DLOD3 = EXP / "Dec2026/dlod3.dat"
IMPULSE_BG = 0.850859954787464                                 # X8 baseline bg (see run_x8_bessel2.py)
T0, T_SPLIT, T1 = 1882.0, 2000.0, 2023.01
LAGS = range(-3, 10)

sys.path.insert(0, str(EXP / "Sep2026"))
import global_sst_from_quads as G  # noqa: E402


def hp(x, k=60):
    sm = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:len(x)]
    return x - sm


def hp_blind(t, x):
    """High-pass the training span (t < T_SPLIT) on its own, so no training value sees
    post-split data through the centred 60-month window; the holdout span uses the full series."""
    tr = t < T_SPLIT
    out = hp(x)
    out[tr] = hp(x[tr])
    return out


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 5 else float("nan")


def lagcorr(x, y, lag):
    """corr of y(t+lag) with x(t)."""
    if lag > 0:
        return corr(x[:-lag], y[lag:])
    if lag < 0:
        return corr(x[-lag:], y[:lag])
    return corr(x, y)


def detr(t, y):
    return y - np.polyval(np.polyfit(t, y, 1), t)


def oob_sig(x, y):
    x, y = x - x.mean(), y - y.mean()
    n = len(x)
    r = float(np.corrcoef(x, y)[0, 1])
    r1x, r1y = float(np.corrcoef(x[:-1], x[1:])[0, 1]), float(np.corrcoef(y[:-1], y[1:])[0, 1])
    n_eff = max(3.0, min(float(n), n * (1 - r1x * r1y) / max(1 + r1x * r1y, 1e-6)))
    t_stat = r * math.sqrt((n_eff - 2) / max(1 - r * r, 1e-12))
    return r, n_eff, math.erfc(abs(t_stat) / math.sqrt(2))


# --------------------------------------------------------------------------- data

def load_kaplan():
    import netCDF4 as nc4
    ds = nc4.Dataset(NC)
    lat, lon = ds.variables["lat"][:].astype(float), ds.variables["lon"][:].astype(float)
    tv = ds.variables["time"]
    cal = nc4.num2date(tv[:], tv.units)
    dates = np.array([c.year + (c.month - 1) / 12.0 for c in cal])
    keep = (dates >= T0 - 1e-6) & (dates <= T1)
    return dates[keep], ds.variables["sst"][keep], lat, lon


def build_quads(names):
    t, sst, lat, lon = load_kaplan()
    field = (np.array([G.month_key(x) for x in t]), sst, lat, lon)
    weights, covered = G.ocean_area_weights(names, field)
    quads = {}
    for n in names:
        ls, os_ = G.box_cells(n, lat, lon)
        m = np.zeros(sst.shape[1:], bool)
        m[np.ix_(ls, os_)] = True
        quads[n] = G.global_mean(sst, lat, m)
    glob = G.global_mean(sst, lat)
    cov = G.global_mean(sst, lat, covered)
    area = np.cos(np.deg2rad(lat))[:, None] * (~np.ma.getmaskarray(sst)).mean(axis=0)
    cov_frac = float(area[covered].sum() / area.sum())
    return t, quads, weights, glob, cov, cov_frac


# --------------------------------------------------------------------------- runs

def write_case(wd, qname, t, y, lag):
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    (wd / "lt.exe").symlink_to(ENSO_OPT)
    # y_new(t) = y(t + lag): same convention as run_ninox_quadrature.write_shifted_dat
    if lag > 0:
        tt, yy = t[:-lag], y[lag:]
    elif lag < 0:
        tt, yy = t[-lag:], y[:lag]
    else:
        tt, yy = t, y
    np.savetxt(wd / f"{qname}.dat", np.column_stack([tt, yy]), fmt="%.6f\t%.6f")
    p = json.loads((MAN / "lt.exe.p").read_text())
    p.update(json.loads((MAN / f"lt.exe.p.{SEED_LEG}").read_text()))
    p["bg"] = 0.0
    (wd / "lt.exe.p").write_text(json.dumps(p, indent=2) + "\n")
    resp = []
    for line in (MAN / "lt.exe.resp").read_text().splitlines():
        k = line.split()[0] if line.strip() else ""
        if k in ("LEG_P", "LEG_WINDINGS"):
            continue
        if k == "LEGS":
            line = "LEGS                           1"
        resp.append(line)
    resp.append(f"CLIMATE_INDEX                  {qname}.dat")
    (wd / "lt.exe.resp").write_text("\n".join(resp) + "\n")


def run_quad(args):
    mode, qname, t, y, lag = args
    wd = OUT / f"runs_{mode}" / qname
    write_case(wd, qname, t, y, lag)
    env = os.environ.copy()
    env.update({
        "EXCLUDE": "FALSE", "TRAIN_START": f"{T0}", "TRAIN_END": f"{T_SPLIT}",
        "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0", "IMPULSE_BG": repr(IMPULSE_BG),
        "BESK_TIE": "TRUE", "REFINE": "TRUE", "TEST_ONLY": "FALSE",
        "REFINE_FREEZE_MANIFOLD": "TRUE", "REFINE_MEEUS": "FALSE", "REFINE_HOMOTOPY": "FALSE",
        "REFINE_HARM_SCREEN": "FALSE", "REFINE_PER_LEG": "TRUE",
        "REFINE_LEG_STEP": "0.15", "REFINE_ROUNDS": "4", "REFINE_ITERS": "6",
    })
    res = subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                         capture_output=True, text=True, timeout=1800)
    (wd / "run.log").write_text(res.stdout + "\n" + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"{mode}/{qname} refine failed: see {wd/'run.log'}")
    env.update(REFINE="FALSE", TEST_ONLY="TRUE")
    subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=wd, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=1800)
    a = np.loadtxt(wd / "lte_results.csv", delimiter=",")
    p = json.loads((wd / "lt.exe.p").read_text())
    return qname, {"t_true": a[:, 0] + lag / 12.0, "model": a[:, 1], "obs": a[:, 2],
                   "k1": p["ltep"][-1], "IR": p.get("IR", 0.0),
                   "impA": p.get("impA", 0.0), "impB": p.get("impB", 0.0)}


# --------------------------------------------------------------------------- evaluation

def on_grid(t_grid, tq, v):
    pos = {G.month_key(x): i for i, x in enumerate(t_grid)}
    out = np.full(len(t_grid), np.nan)
    for x, val in zip(tq, v):
        i = pos.get(G.month_key(x))
        if i is not None:
            out[i] = val
    return out


def window_stats(t, mod, ref):
    out = {}
    for lab, m in (("train", t < T_SPLIT), ("holdout", t >= T_SPLIT), ("full", np.ones_like(t, bool))):
        m = m & np.isfinite(mod) & np.isfinite(ref)
        a, b, tt = mod[m], ref[m], t[m]
        r_det, neff, pv = oob_sig(detr(tt, a), detr(tt, b))
        out[lab] = {"n": int(m.sum()), "r": round(corr(a, b), 4), "r_detr": round(r_det, 4),
                    "N_eff": round(neff, 1), "p_detr": float(f"{pv:.2e}"),
                    "rms": round(float(np.sqrt(np.mean((a - b) ** 2))), 4),
                    "std_ratio": round(float(np.std(a) / np.std(b)), 3)}
    return out


def enso_only(t, target):
    """8-leg NINO3.4 model (shift 0) regressed on target over the training period."""
    a = np.loadtxt(MAN / f"lte_results.{SEED_LEG}.csv", delimiter=",")
    m = on_grid(t, a[:, 0], a[:, 1])
    tr = (t < T_SPLIT) & np.isfinite(m) & np.isfinite(target)
    c = np.polyfit(m[tr], target[tr], 1)
    return np.polyval(c, m)


def evaluate(mode, t, quads, weights, glob, cov, fits):
    names = sorted(fits)
    W = np.array([weights[n] for n in names])
    M = np.array([on_grid(t, fits[n]["t_true"], fits[n]["model"]) for n in names])
    O = np.array([quads[n] for n in names])
    ok = np.all(np.isfinite(M), axis=0)              # months where every quad has a model value
    recon = np.where(ok, (W[:, None] * M).sum(0) / W.sum(), np.nan)
    obs_pr = (W[:, None] * O).sum(0) / W.sum()       # prorated observations == covered mean
    if mode == "HP":
        refs = {"prorated_obs": hp(obs_pr), "kaplan_global": hp(glob)}
    else:
        refs = {"prorated_obs": obs_pr, "kaplan_global": glob}
    res = {"global": {}, "enso_only": {}, "hp_of_global": {}}
    for k, ref in refs.items():
        res["global"][k] = window_stats(t[ok], recon[ok], ref[ok])
        res["enso_only"][k] = window_stats(t[ok], enso_only(t, ref)[ok], ref[ok])
        if mode == "RAW":   # fast-band skill of the raw reconstruction
            rh = hp(np.where(ok, recon, np.interp(t, t[ok], recon[ok])))
            res["hp_of_global"][k] = window_stats(t[ok], rh[ok], hp(ref)[ok])
    per = {}
    for n in names:
        tq, mq, oq = fits[n]["t_true"], fits[n]["model"], fits[n]["obs"]
        tr, ho = tq < T_SPLIT, tq >= T_SPLIT
        lat, lon = G.quad_centre(n)
        per[n] = {"lat": lat, "lon": lon, "w": round(weights[n], 3),
                  "TR": round(corr(mq[tr], oq[tr]), 4), "HO": round(corr(mq[ho], oq[ho]), 4),
                  "HP_HO": round(corr(hp(mq)[ho], hp(oq)[ho]), 4),
                  **{k: round(float(fits[n][k]), 5) for k in ("k1", "IR", "impA", "impB")}}
    res["per_quad"] = per
    np.savetxt(OUT / f"global_{mode}.csv",
               np.column_stack([t, recon, refs["prorated_obs"], refs["kaplan_global"]]),
               delimiter=",", fmt="%.5f", header="t,recon,prorated_obs,kaplan_global")
    return res


def summarize(mode, res, lags):
    print(f"\n=== {mode}: per-quad (n={len(res['per_quad'])}) ===")
    P = res["per_quad"].values()
    w = np.array([v["w"] for v in P])
    for key in ("TR", "HO", "HP_HO"):
        x = np.array([v[key] for v in P])
        print(f"  {key:6s} mean={x.mean():+.3f} area-wtd={np.sum(w*x)/w.sum():+.3f} "
              f"positive={int((x > 0).sum())}/{len(x)}")
    for k in ("prorated_obs", "kaplan_global"):
        for lab, d in (("RECON", res["global"][k]), ("ENSO-only", res["enso_only"][k])):
            tr, ho = d["train"], d["holdout"]
            print(f"  {lab:9s} vs {k:13s} TR r={tr['r']:+.3f} | HO r={ho['r']:+.3f} "
                  f"detr={ho['r_detr']:+.3f} (Neff={ho['N_eff']}, p={ho['p_detr']:.1e}) "
                  f"rms={ho['rms']:.3f} std={ho['std_ratio']:.2f}")
        if res["hp_of_global"]:
            ho = res["hp_of_global"][k]["holdout"]
            print(f"  RECON(HP of raw) vs {k:13s} HO r={ho['r']:+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="HP,RAW")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", default="", help="comma list of quad names (testing)")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dlod3.dat").exists() or (OUT / "dlod3.dat").symlink_to(DLOD3)
    names = sorted(d.name for d in QUAD_LIST.iterdir() if d.is_dir() and G.NAME_RE.match(d.name))
    if a.only:
        names = a.only.split(",")
    t, quads, weights, glob, cov, cov_frac = build_quads(names)
    print(f"{len(names)} quads, covering {cov_frac:.1%} of Kaplan ocean area; "
          f"r(covered, global)={corr(cov, glob):+.4f}", flush=True)

    n34 = np.loadtxt(EXP / "Dec2026/indopac9_meeus_main/IP9_NM1_H7_REF/nino34_1882.dat")
    tr = t < T_SPLIT
    x = hp(on_grid(t, n34[:, 0], n34[:, 1])[tr])
    lags = {}
    for n in names:
        y = hp(quads[n][tr])
        rs = {L: lagcorr(x, y, L) for L in LAGS}
        Lb = max(rs, key=lambda L: abs(rs[L]))
        lags[n] = {"lag": Lb if abs(rs[Lb]) >= 0.15 else 0, "r_peak": round(rs[Lb], 3), "r0": round(rs[0], 3)}
    (OUT / "quad_lags.json").write_text(json.dumps(lags, indent=2))

    all_res = {"cov_frac": cov_frac, "manifold": str(MAN), "seed_leg": SEED_LEG, "lags": lags}
    for mode in a.modes.split(","):
        fits = {}
        if a.eval_only:
            for n in names:
                wd = OUT / f"runs_{mode}" / n
                arr = np.loadtxt(wd / "lte_results.csv", delimiter=",")
                p = json.loads((wd / "lt.exe.p").read_text())
                fits[n] = {"t_true": arr[:, 0] + lags[n]["lag"] / 12.0, "model": arr[:, 1], "obs": arr[:, 2],
                           "k1": p["ltep"][-1], "IR": p.get("IR", 0.0),
                           "impA": p.get("impA", 0.0), "impB": p.get("impB", 0.0)}
        else:
            (OUT / f"runs_{mode}").mkdir(exist_ok=True)
            d = OUT / f"runs_{mode}" / "dlod3.dat"
            d.exists() or d.symlink_to(DLOD3)
            tasks = [(mode, n, t, hp_blind(t, quads[n]) if mode == "HP" else quads[n], lags[n]["lag"]) for n in names]
            t_start = time.time()
            with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
                for i, (n, f) in enumerate(ex.map(run_quad, tasks), 1):
                    fits[n] = f
                    if i % 10 == 0 or i == len(tasks):
                        print(f"  [{mode}] {i}/{len(tasks)}  {time.time() - t_start:.0f}s", flush=True)
        res = evaluate(mode, t, quads, weights, glob, cov, fits)
        summarize(mode, res, lags)
        all_res[mode] = res
    (OUT / "kaplan89_x8_results.json").write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
