#!/usr/bin/env python3
"""
Verify the 4 high-TR / high-Stage1-TE candidates from the overnight sweep
across all 14 decades (reusing the 4 Stage-1 folds already on disk = 40 jobs).
"""

import concurrent.futures
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import run_asym_overnight_sweep as aos

CANDS = [
    "A4_W2_020_B0.00_I10",
    "A12_W1_012_B0.16_I10",
    "A9_W3_025_B0.16_I10",
    "A4_W2_020_B0.00_I25",
]


def main():
    t0 = time.time()
    cold_p = json.loads(aos.COLD_SEED.read_text())
    cfg_map = {c["id"]: c for c in aos.build_configs()}

    jobs = [(cfg_map[cid], d, cold_p) for cid in CANDS for d in aos.DECADES]
    raw = {cid: {} for cid in CANDS}
    print(f"Verifying {len(CANDS)} high-TR candidates across all 14 decades ({len(jobs)} jobs, reusing cached Stage-1 folds)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as ex:
        for cid, yr, sc in ex.map(aos.run_job, jobs):
            raw[cid][yr] = sc

    cj = json.loads(aos.COLD_JSON.read_text())
    cold_mean = float(np.mean([r["sheets"]["L2_020"]["te10"] for r in cj["summary"]["PAC5_IODE"]]))
    wj = json.loads(aos.WARM_JSON.read_text())
    warm_mean = float(np.mean([r["modest"]["mean_test"] for r in wj["PAC5_IODE"]]))

    j = json.loads(aos.OUT_JSON.read_text())
    print(f"\nFinished in {(time.time()-t0)/60:.1f} min!\n")
    print("=== High-TR Candidate 14-Decade Verification (DLOD_REF=FALSE) ===")
    for cid in CANDS:
        rows = [raw[cid][d[0]] for d in aos.DECADES]
        te14 = float(np.mean([r["mean_te"] for r in rows]))
        tr14 = float(np.mean([r["mean_tr"] for r in rows]))
        va14 = float(np.mean([r["mean_val"] for r in rows]))
        dl14 = float(np.mean([r["dlod"] for r in rows]))
        mr14 = float(np.mean([r["mir_m"] for r in rows]))
        pos = sum(r["mean_te"] > 0 for r in rows)
        st = aos.stitched_legs({d[0]: raw[cid][d[0]]["dir"] for d in aos.DECADES})
        st_m = float(np.mean(list(st.values())))
        pct = 100.0 * te14 / warm_mean
        print(f"  {cid:26s}: TR={tr14:+.4f} VAL={va14:+.4f} TE={te14:+.4f} ({pos:2d}/14, {pct:5.1f}%) "
              f"| dLOD={dl14:.4f} r_mir={mr14:+.3f} | st={st_m:+.4f} (N34={st['NINO34']:+.3f} N4={st['NINO4']:+.3f} IODE={st['IODE']:+.3f})")
        j["stage2"][cid] = {
            **cfg_map[cid],
            "mean_tr14": round(tr14, 4), "mean_val14": round(va14, 4),
            "mean_te14": round(te14, 4), "pos_decades": pos,
            "pct_of_warm": round(pct, 1),
            "mean_dlod14": round(dl14, 4), "mean_mir14": round(mr14, 4),
            "stitched_mean": round(st_m, 4), "stitched_per_leg": st,
            "per_decade": {str(d[0]): raw[cid][d[0]] for d in aos.DECADES},
        }
    aos.OUT_JSON.write_text(json.dumps(j, indent=2) + "\n")
    aos.make_summary_plot(aos.build_configs(), j["stage1"], j["stage2"], cold_mean, warm_mean)
    print(f"Updated: {aos.OUT_JSON} and {aos.OUT_PNG}")


if __name__ == "__main__":
    main()
