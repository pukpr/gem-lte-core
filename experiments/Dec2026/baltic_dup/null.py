"""Is the skill beyond the pole tide real, and does the Bessel correction matter for it?  Modest stage only (W5 NM2), pole tide on, 14 sealed decades.  Fixed before running.
w* = 20 wrong-year shifts (all but 41 and 77 new) | non = no correction | r0-r7 = random corrections (same strength, random phase, kappa 0.1-0.4).
Primary: mean 'beyond' r of the real fit (+0.127, already known) ranked among the 20 shifts."""
from route import *; from rep_cw import one
SH = [7, 13, 19, 23, 29, 35, 41, 47, 53, 59, 65, 71, 77, 83, 89, 95, 101, 113, 125, 137]; Y = range(1880, 2020, 10)
def f(a):
    k, y = a; K = int(k[1:]) if k[0] == "w" else 0; p = json.loads((G4/"lt.exe.p").read_text()); p.update({q: v for q, v in IP.items() if q not in ("lpap", "ltep", "harm")}); [p.__setitem__(q, 0.0) for q in ("IR", "cw2", "ann1", "ann2", "sem1", "sem2")]
    p["cw1"] = 1.0; p["ltep"], p["harm"] = [.05, -.01], [4., 9., 15., 21., 27.]
    if k == "non": p["impA"] = p["impB"] = p["besk"] = 0.0
    if k[0] == "r": u = np.random.default_rng(500 + int(k[1:])); r = np.hypot(IP["impA"], IP["impB"]); h = u.uniform(0, 2*np.pi); p["impA"], p["impB"], p["besk"] = float(r*np.cos(h)), float(r*np.sin(h)), float(np.exp(u.uniform(np.log(.1), np.log(.4))))
    d = R/(f"cwon_w{K}_{y}_mod" if k[0] == "w" else f"N{k}_{y}"); fit(d, legs(K), [p]*5, 2, 30, y, 10, 2, 6, "FALSE"); return k, y, one(d, y).tolist()
if __name__ == "__main__":
    legs(0); [legs(K) for K in SH]; J = [(k, y) for k in ["w0"] + [f"w{K}" for K in SH] + ["non"] + [f"r{i}" for i in range(8)] for y in Y]
    with cf.ThreadPoolExecutor(14) as p: Q = list(p.map(f, J))
    json.dump(Q, open("null.json", "w")); D = {}
    for k, y, v in Q: D.setdefault(k, []).append(v)
    D = {k: np.array(v) for k, v in D.items()}; g = lambda k, j: D[k][:, j].mean(); w = [f"w{K}" for K in SH]; r = [f"r{i}" for i in range(8)]
    for k in ("w0", "non"): x = D[k][:, 3]; print(k, "train %.3f sealed %+.3f beyond %+.3f +- %.3f" % (g(k, 0), g(k, 1), g(k, 3), x.std(ddof=1)/14**.5), x.round(2))
    for n, G_ in (("wrong-year", w), ("random correction", r)): b_ = np.array([g(k, 3) for k in G_]); print(f"{n}: beyond mean {b_.mean():+.3f} sd {b_.std(ddof=1):.3f} max {b_.max():+.3f}; real beats {np.sum(b_ < g('w0', 3))} of {len(b_)}; train {np.mean([g(k, 0) for k in G_]):.3f}", np.sort(b_).round(2))
