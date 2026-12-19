# Single-Manifold Atlantic Seed for fit_launcher.py (AMO_JA_SHARED)

Uses `TIDES=MEEUS_JA_AMO` (`JA33_AMO_RELAX_L002` leg 3 manifold: `ma=0.01`, `delB=0.836`, `init=2.051`),
with all 3 legs (HP, LP, Raw) locked to the exact same ~120-yr wandering staircase `R(t)` (`max|R_diff| = 0.0`).
Fitted to `amo_ersst_vo.dat` (lag 4.5 mo, train 1880-2000):
- Raw vs HP+LP: TR +0.654, HO +0.282 (Raw leg 3 alone: TR +0.711, HO +0.258)
- LP (>5 yr): TR +0.767, HO +0.397
- HP (<5 yr): TR +0.479, HO +0.239
