"""Rebuild the high-winding Baltic 4-gauge fit by the gist's route: modest (W5 NM2) -> scan 12 ltep3 sheets (W10 NM3) -> polish the sheet with the highest TRAINING r.  Settings of the duplicated solution (F9=1, no WRIDGE).
Starts: gist = scalars/tides of baltic_gauges4 (that fit excluded only 1960-70) | clean = tides from length-of-day, scalars from the Indo-Pacific fit.
wK = all four gauges shifted K years (circular, 146-yr), same route.  Rules fixed before running."""
import sys, os, json, shutil, subprocess, numpy as np, concurrent.futures as cf
sys.path.insert(0, "../baltic_bessel_ablation"); import ablate as A; from pathlib import Path; from sc import sc
b = A.b; R = Path("route").resolve(); R.mkdir(exist_ok=True); (R/"dlod3.dat").exists() or (R/"dlod3.dat").symlink_to("../../dlod3.dat")
G4 = b.BAL4_DIR; FN = ("baltic_3pt.dat", "stockholm.dat", "helsinki.dat", "warnemunde.dat")
IP = json.loads((b.ROOT/"Oct2026_generator/legs/compact_tidal_poly/ip6_irside_eval/IP6_IRm1_F1_60_70/lt.exe.p").read_text()); GRID = [round(.02*i, 2) for i in range(1, 13)]
def legs(K):
    if not K: return [(f, G4/f) for f in FN]
    o = []
    for f in FN:
        q = R/f"w{K}_{f}"
        if not q.exists(): a = np.loadtxt(G4/f, usecols=(0, 1)); a[:, 0] = 1880 + (a[:, 0] - 1880 + K) % 146; np.savetxt(q, a[np.argsort(a[:, 0])], fmt="%.8f")
        o.append((f, q))
    return o
def fit(d, L, ps, nm, maxh, y, w, rounds, iters, dlodref):
    if (d/"done").exists(): return
    if d.exists(): shutil.rmtree(d)
    d.mkdir(); (d/"lt.exe").symlink_to(b.ENSO_OPT); shutil.copy2(b.DLOD_REF, d/"dlod_ref.dat"); s = b.make_resp(maxh)
    if nm == 2: s = s.replace("NM                             3", "NM                             2").replace('"1 1 1 1 1 1 1 1 1 1"', '"1 1 1 1 1"')
    (d/"lt.exe.resp").write_text(s); wr = lambda f, p: (d/f).write_text(json.dumps(p, indent=2) + "\n"); wr("lt.exe.p", ps[0])
    for i, (fn, src) in enumerate(L, 1): shutil.copy2(src, d/fn); (d/f"lt.exe.resp.{i}").write_text(f"CLIMATE_INDEX                  {fn}\n"); wr(f"lt.exe.p.{i}", ps[i])
    e = {**os.environ, "EXCLUDE": "TRUE", "TRAIN_START": f"{y}.0", "TRAIN_END": f"{y+w}.0", "TREND": "TRUE", "ACCEL": "TRUE", "F9": "1", "POLY_N5_RIDGE": "0.5", "MATHIEU_ANN": "TRUE", "REFINE_ANNF": "TRUE", "NUMBER_OF_PROCESSORS": "1", "TIMEOUT": "0", "REFINE_ROUNDS": str(rounds), "REFINE_ITERS": str(iters), "REFINE_LAM": "0.05", "REFINE_HARM_SCREEN": "TRUE"}
    for x, lg in (({"REFINE": "TRUE", "DLOD_REF": dlodref}, "fit.log"), ({"TEST_ONLY": "TRUE"}, "eval.log")):
        with open(d/lg, "w") as f: subprocess.run("ulimit -s unlimited && ./lt.exe", shell=True, cwd=d, env={**e, **x}, stdout=f, stderr=f, check=True)
    (d/"dlod_compare.csv").unlink(missing_ok=True); (d/"done").touch()
P = lambda d: [json.loads((d/f).read_text()) for f in ["lt.exe.p"] + [f"lt.exe.p.{i}" for i in range(1, 5)]]
def route(a, sheets):  # returns result; 'sheets' executor runs the 12-sheet scan
    start, K, y, w = a; t = f"{start}_w{K}_{y}"; L = legs(K); p = json.loads((G4/"lt.exe.p").read_text())
    if start in ("clean", "cwon"):
        p.update({q: v for q, v in IP.items() if q not in ("lpap", "ltep", "harm")}); [p.__setitem__(q, 0.0) for q in ("IR", "cw1", "cw2", "ann1", "ann2", "sem1", "sem2")]; p["ltep"] = [.05, -.01]
        if start == "cwon": p["cw1"] = 1.0  # non-zero switches the pole-tide pair on; its size is fitted
    p["ltep"], p["harm"] = p["ltep"][:2], [4., 9., 15., 21., 27.]; m = R/f"{t}_mod"
    sheets.submit(fit, m, L, [p]*5, 2, 30, y, w, 2, 6, "TRUE" if start == "gist" else "FALSE").result(); q = P(m); f = []
    for g in GRID: d = R/f"{t}_s{g:.2f}"; f.append((d, sheets.submit(fit, d, L, [b.upgrade_p(q[0], x, g, b.MAXH_HARMS[45]) for x in q], 3, 45, y, w, 1, 2, "TRUE")))
    for d, j in f: j.result()
    best = max((d for d, _ in f), key=lambda d: np.mean([x[0] for x in sc(d, y, y+w)])); z = R/f"{t}_pol"; sheets.submit(fit, z, L, P(best), 3, 45, y, w, 3, 8, "TRUE").result()
    r = dict(start=start, K=K, y=y, sheet=best.name.split("_s")[1], modest=sc(m, y, y+w), scan=sc(best, y, y+w), polish=sc(z, y, y+w)); print(json.dumps(r), flush=True)
    for d, _ in f:
        if d != best: [x.unlink() for x in d.glob("*.dat")]
    return r
def main(J):
    with cf.ThreadPoolExecutor(14) as s, cf.ThreadPoolExecutor(14) as o:
        for x in [o.submit(route, a, s) for a in J]:
            try: x.result()
            except Exception as e: print("FAIL", repr(e)[:300], flush=True)
if __name__ == "__main__":
    if "cwon" in sys.argv: main([("cwon", 0, 1960, 10)] + [("cwon", K, 1960, 10) for K in (23, 41, 59, 77, 95, 113)] + [("cwon", K, y, 10) for K in (0, 41, 77) for y in range(1880, 2020, 10) if y != 1960]); sys.exit()
    core = [("gist", 0, 1960, 10), ("clean", 0, 1960, 10)] + [("clean", K, 1960, 10) for K in (23, 41, 59, 77, 95, 113)]
    main(core); main([("clean", K, y, 10) for K in (0, 41, 77) for y in range(1880, 2020, 10) if y != 1960])
