import json, numpy as np; from pathlib import Path
Q = [json.loads(l) for l in open("route.log") if l.startswith("{")]; m = lambda x, j: np.mean([v[j] for v in x])
print("1960-70 sealed: mean of 4 gauges, train / sealed (leg 1 in brackets)")
for q in Q:
    if q["y"] == 1960: print(f"{q['start']:6s} shift {q['K']:3d} sheet {q['sheet']} | modest {m(q['modest'],0):.3f}/{m(q['modest'],1):+.3f} | scan {m(q['scan'],0):.3f}/{m(q['scan'],1):+.3f} | polished {m(q['polish'],0):.3f}/{m(q['polish'],1):+.3f} ({q['polish'][0][0]:.3f}/{q['polish'][0][1]:+.3f})")
print("\nclean start, 14 sealed decades: mean train | mean sealed | decades > 0 | per decade")
D = {}
for K in (0, 41, 77):
    q = sorted([q for q in Q if q["start"] == "clean" and q["K"] == K], key=lambda q: q["y"])
    for st in ("modest", "scan", "polish"): v = np.array([m(x[st], 1) for x in q]); D[K, st] = v; print(f"shift {K:2d} {st:7s} n={len(q)} {np.mean([m(x[st], 0) for x in q]):.3f} | {v.mean():+.3f} +- {v.std(ddof=1)/len(v)**.5:.3f} | {(v > 0).sum()} |", v.round(2))
from sc import sc
# linear pole tide + trend + seasons alone, same data
o = []
for y in range(1880, 2020, 10):
    r = []
    for i in range(1, 5):
        a = np.loadtxt(f"route/clean_w0_{y}_pol/lte_results.{i}.csv", delimiter=","); a = a[(a[:, 2] != 0) & (a[:, 0] <= 2025)]; t, v = a[:, 0], a[:, 2]; x = (t-1950)/70; Z = np.c_[np.ones(len(t)), x, x*x, *[f(2*np.pi*k*t) for k in (1, 2, .843) for f in (np.sin, np.cos)]]; h = (t >= y) & (t <= y+10); r.append(np.corrcoef((Z @ np.linalg.lstsq(Z[~h], v[~h], rcond=None)[0])[h], v[h])[0, 1])
    o.append(np.mean(r))
o = np.array(o); print("pole tide + trend + seasons only: %.3f +- %.3f" % (o.mean(), o.std(ddof=1)/14**.5), (o > 0).sum(), o.round(2))
for st in ("modest", "scan", "polish"): d = D[0, st] - o; print(st, "minus linear: %+.3f +- %.3f" % (d.mean(), d.std(ddof=1)/14**.5), "| minus wrong-year: %+.3f" % (D[0, st].mean() - np.mean([D[41, st].mean(), D[77, st].mean()])))
