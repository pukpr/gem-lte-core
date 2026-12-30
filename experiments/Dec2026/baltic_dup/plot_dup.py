"""Duplicated 0.755 Baltic fit: four gauges plus the manifold before and after the Bessel correction."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
L = lambda d, i: np.loadtxt(f"{d}/lte_results.{i}.csv", delimiter=",")
A = [L("post", i) for i in range(1, 5)]; B = [L("pre", i) for i in range(1, 5)]
for i in range(4):
    p = json.load(open(f"post/lt.exe.p.{i+1}")); F, Q = B[i][:, 3], A[i][:, 3]; a = 2*np.pi*p["besk"]*F; C = F + p["impA"]*np.sin(a) + p["impB"]*np.cos(a) + p["offs"]*p["impA"]*np.sin(2*a) + p["bg"]*p["impB"]*np.cos(2*a)
    print(f"leg {i+1}: formula error {abs(C-Q).max():.1e}; pre range {F.min():.2f}..{F.max():.2f}, post {Q.min():.2f}..{Q.max():.2f}, r(pre, post) {np.corrcoef(F, Q)[0, 1]:.3f}; besk {p['besk']:.4f} impA {p['impA']:.3f} impB {p['impB']:.3f}; pre vs leg 1 max diff {np.nanmax(abs(np.interp(B[0][:, 0], B[i][:, 0], F)-B[0][:, 3])[50:-50]):.3f}, post r with leg 1 {np.corrcoef(np.interp(A[0][:, 0], A[i][:, 0], Q)[50:-50], A[0][50:-50, 3])[0, 1]:.5f}")
fig, ax = plt.subplots(6, 1, figsize=(13.5, 14.5), sharex=True, constrained_layout=True, height_ratios=[1, 1, 1, 1, 1.15, 1.15]); f = lambda v: np.convolve(v, np.ones(6)/6, "same")
for x, (n, k) in zip(ax, (("Baltic 3-gauge mean", 0), ("Helsinki", 1), ("Stockholm", 2), ("Warnemünde", 3))):
    q = A[k][A[k][:, 2] != 0]; h = (q[:, 0] >= 1960) & (q[:, 0] <= 1970); u = q[:, 0] <= 2025; c = lambda j: np.corrcoef(q[j, 1], q[j, 2])[0, 1]
    x.plot(q[:, 0], f(q[:, 2]), color="#8a8985", lw=.9, label="data"); x.plot(q[:, 0], f(q[:, 1]), color="#eb6834", lw=1.1, label="model"); x.set_title(f"{n}: r {c(~h & u):.4f} fitted, {c(h):.4f} on 1960–70 (6-month means shown, mm)", loc="left", fontsize=10)
t = A[0][:, 0]; ax[4].plot(t, B[0][:, 3], color="#2a78d6", lw=.9); ax[4].set_title("Manifold before the Bessel correction: yearly-gated, integrated tidal forcing (model units)", loc="left", fontsize=10)
ax[5].plot(t, A[0][:, 3], color="#1f8a5b", lw=.9); ax[5].set_title("Manifold after the Bessel correction (leg 1), as used by the windings (model units)", loc="left", fontsize=10); y = (min(B[0][:, 3].min(), A[0][:, 3].min()) - .7, max(B[0][:, 3].max(), A[0][:, 3].max()) + .7); ax[4].set_ylim(y); ax[5].set_ylim(y)
for x in ax: x.axvspan(1960, 1970, color="#2a78d6", alpha=.1, label="1960–70, not fitted"); x.spines[["top", "right"]].set_visible(False); x.set_xlim(1880, 2026)
ax[0].legend(frameon=False, ncol=3, fontsize=8, loc="lower right"); fig.savefig("duplicate_4gauge.png", dpi=80)
