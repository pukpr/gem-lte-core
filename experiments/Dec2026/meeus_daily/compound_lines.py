#!/usr/bin/env python3
"""Are the extra MEEUS_MAIN lines compound tides of its primary lines (as shallow-water overtides / compound
constituents M4 = 2 M2, MS4 = M2 + S2, MSf = S2 - M2 are of the astronomical ones)?

600-yr daily series (1700-2300, every 2nd day), Hann window, 2x zero padding (2/T = 9e-6 cpd, every line resolved).
Primary lines: spectral peaks of the linear stencil (variant A) above 5% of Mf.
Generated lines: peaks of full MEEUS_MAIN (variant D) above 1% of Mf where A is < 1/5 of D at that frequency.
Each generated line is matched (within 1.5 bins) against, in this order:
  1. a primary line +- n N + j P  (|n|,|j| <= 3)              nodal / apsidal modulation of one primary
  2. f_i +- f_j of two primaries                                 compound tide (overtide when i = j)
  3. a primary +- one of the formula's explicit cosine frequencies (0.054, 0.059, 0.108, 0.113, 0.167 cpy,
     13.20, 13.31 cpy)                                           mixing with an explicit cosine
  4. f_i +- f_j +- n N                                           compound tide, nodally modulated
The same classifier run on 2000 random frequencies gives the chance rate of each class.
    python3 compound_lines.py rd3_long.csv  -> compound_lines.json"""
import json
from pathlib import Path
import numpy as np
import decompose_meeus_main as dm

HERE = Path(__file__).resolve().parent
YR = 365.242189
TROP, ANOM, DRAC = 27.321582252, 27.554549886, 27.212220815
s_ = 1 / TROP
fP, fN = s_ - 1 / ANOM, 1 / DRAC - s_
COS = [0.05376484302222263, 0.05922458055102976, 0.10752968604444527, 0.1129894235732524, 0.16675426659547504,
       13.201767495579805, 13.309297181624252]
COS = [c / YR for c in COS]                                       # cycles/day

idx = np.arange(0, len(dm.t), 2)
A = dm.V["A  linear distance/declination stencil only (E6·M + E7·N)"][idx]
D = dm.V["D  full MEEUS_MAIN"][idx]


def spec(x):
    x = (x - x.mean()) * np.hanning(len(x))
    n = 1 << int(np.ceil(np.log2(len(x) * 2)))
    S = np.abs(np.fft.rfft(x, n)); f = np.fft.rfftfreq(n, 2.0)
    return f, S


f, SA = spec(A)
_, SD = spec(D)
band = (f > 0.003) & (f < 0.16)                                 # 6 d .. 1 yr
jmf = np.argmin(np.abs(f - 2 * s_))
SA, SD = SA / SA[jmf - 5: jmf + 6].max(), SD / SD[jmf - 5: jmf + 6].max()
df = f[1] - f[0]


def peaks(S, thr):
    k = np.where(band[1:-1] & (S[1:-1] > S[:-2]) & (S[1:-1] > S[2:]) & (S[1:-1] > thr))[0] + 1
    return k


PRIM_THR = 0.05
prim = peaks(SA, PRIM_THR)
gen = [k for k in peaks(SD, 0.01) if SA[max(k - 2, 0): k + 3].max() < SD[k] / 5]
fp = f[prim]
print(f"{len(prim)} primary lines in A, {len(gen)} generated lines in D (band 6 d - 1 yr, > 1% of Mf)")

tol = 1.5 * df
R3 = range(-3, 4)


def match(fg):
    for i, a in enumerate(fp):
        for n in R3:
            for j in R3:
                if (n or j) and abs(abs(a + n * fN + j * fP) - fg) < tol:
                    return "modulation", f"{1/a:.3f}d {n:+d}N {j:+d}P"
    for i, a in enumerate(fp):
        for jj, b in enumerate(fp[i:], i):
            for sgn in (1, -1):
                if abs(abs(a + sgn * b) - fg) < tol:
                    return ("overtide" if i == jj else "compound"), f"{1/a:.3f}d {'+' if sgn > 0 else '-'} {1/b:.3f}d"
    for a in fp:
        for c in COS:
            for sgn in (1, -1):
                if abs(abs(a + sgn * c) - fg) < tol:
                    return "explicit cosine", f"{1/a:.3f}d {'+' if sgn > 0 else '-'} {c*YR:.4f}cpy"
    for i, a in enumerate(fp):
        for b in fp[i:]:
            for sgn in (1, -1):
                for n in R3:
                    if n and abs(abs(a + sgn * b + n * fN) - fg) < tol:
                        return "compound + node", f"{1/a:.3f}d {'+' if sgn > 0 else '-'} {1/b:.3f}d {n:+d}N"
    return "unmatched", ""


rows, tally, wsum = [], {}, {}
for k in gen:
    kind, how = match(f[k])
    rows.append({"period_d": round(1 / f[k], 4), "amp_rel_Mf": round(float(SD[k]), 4), "kind": kind, "as": how})
    tally[kind] = tally.get(kind, 0) + 1
    wsum[kind] = wsum.get(kind, 0.0) + float(SD[k]) ** 2
tot = sum(wsum.values())
summary = {k: {"lines": tally[k], "power_share": round(wsum[k] / tot, 3)} for k in tally}
rows.sort(key=lambda r: -r["amp_rel_Mf"])
# chance baseline: the same classifier on random frequencies in the band
rng = np.random.default_rng(0)
rand = {}
for fg in rng.uniform(0.003, 0.16, 2000):
    kd = match(fg)[0]
    rand[kd] = rand.get(kd, 0) + 1
chance = {k: round(v / 2000, 3) for k, v in rand.items()}
print("chance rates (random frequencies):", chance)
strong = [r for r in rows if r["amp_rel_Mf"] >= 0.03]
st = {}
for r in strong:
    st[r["kind"]] = st.get(r["kind"], 0) + 1
print(f"strong generated lines (>= 3% of Mf): {len(strong)}", st)
print(json.dumps(summary, indent=1))
for r in rows[:25]:
    print(r)
json.dump({"n_primary": int(len(prim)), "n_generated": len(gen), "summary": summary, "chance_rates": chance,
           "strong_ge_3pct": st, "lines": rows,
           "primary_periods_d": [round(1 / x, 4) for x in fp]}, open(HERE / "compound_lines.json", "w"), indent=1)
