import numpy as np
def sc(d, a0=1960, a1=1970, n=4, t0=1880, t1=2025):
    o = []
    for i in range(1, n+1):
        a = np.loadtxt(f"{d}/lte_results.{i}.csv" if n > 1 else f"{d}/lte_results.csv", delimiter=","); a = a[(a[:, 2] != 0) & (a[:, 0] >= t0) & (a[:, 0] <= t1)]; h = (a[:, 0] >= a0) & (a[:, 0] <= a1); c = lambda j: round(float(np.corrcoef(a[j, 1], a[j, 2])[0, 1]), 4); o.append((c(~h), c(h)))
    return o
