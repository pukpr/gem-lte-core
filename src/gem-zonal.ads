--  GEM.Zonal: closed-form zonal (long-period) tidal forcing (2026-10-06).
--
--  Replaces the 42-constituent table with the degree-2 zonal tide potential
--     V(t) = sum over Moon, Sun of w_b * (abar_b / r_b)**3 * (3 sin**2 dec_b - 1) / 2,
--  Moon from the full Meeus ch. 47 series (lteMod gem-ephemeris.adb, fixed) in the
--  fundamental arguments D, M, M', F; Sun from its Keplerian orbit. Every tidal
--  constituent (and its nodal sidebands and cross terms) follows from the
--  expansion, so no per-constituent amplitude or phase is free.
--  Enabled by TIDES=ZONAL (default TABLE = old behaviour). The Moon's longitude
--  is sidereal by default, like the table's month; ZONAL_SIDEREAL 0 or
--  TROPICAL=TRUE gives the tropical longitude (the default before 2026-10-09). The forcing is the
--  RATE dV/dt (dLOD is a rate), scaled and aligned to the daily dLOD record:
--     forcing(t) = ZONAL_KAPPA * dV/dt (JD_Of(t) - ZONAL_TAU).
--  Tier-1 generating-factor multipliers (default 1.0): ZONAL_WSUN (Sun/Moon
--  weight), ZONAL_ECC (lunar eccentricity term), ZONAL_EVECT (evection),
--  ZONAL_VAR (variation), ZONAL_ANNEQ (annual equation), ZONAL_INCL (inclination).
--  Reference implementation: experiments/Oct2026_generator/zonal_generator.py.
package GEM.Zonal is
   function On return Boolean;
   --  TIDES=HYBRID: On is True as well, and Tide_Sum adds the constituent table
   --  (lpap) to the generator as correction lines. The corrections are
   --  regularized in the search metric: score * (1 - HYBRID_LAMBDA * (sum of
   --  A**2 / 2) / Forcing_Variance), i.e. HYBRID_LAMBDA times the corrections'
   --  share of the generator's variance (default 1.0; 0 = no penalty).
   function Hybrid return Boolean;
   --  TIDES=BLEND: On is True as well, and Tide_Sum returns
   --     Rho * generator + (1 - Rho) * s * table,   Rho = the searched .p parameter
   --  "rho" (1.0 when the file has none),
   --  with the table (lpap) scaled by s = sqrt (Forcing_Variance / (sum of A**2 / 2))
   --  so both parts are normalized to the generator's variance. Rho = 1 is
   --  exactly TIDES=ZONAL. Use LOCKT=TRUE to hold the table at its dLOD values.
   --  The table must be calibrated at the base model year (.p year = 0); its
   --  clock is anchored at 1990.5 like the generator's.
   function Blend return Boolean;
   function Forcing_Variance return Long_Float;
   --  Julian date of a decimal-year date: JD = 2448074.761995 + (T - 1990.5) * (365.2422484 + YEAR),
   --  shared by dLOD and climate files; YEAR sets the comb's model-year length as in TABLE mode.
   --  Year_Len > 0: days per calendar year for this call (lt.exe passes
   --  Year_Length (D.B.Year), so the .p "year" term retunes the clock);
   --  0 = the startup clock (365.2422484 + resp YEAR).
   function JD_Of (T : Long_Float; Year_Len : Long_Float := 0.0) return Long_Float;
   function Potential (JD : Long_Float) return Long_Float;
   --  dV/dt per day, central difference with h = 0.5 day
   function Rate (JD : Long_Float) return Long_Float;
   --  the forcing value at decimal year T
   --  Integ: jerk factor (shfT), adds (Integ / 2 pi) * d(forcing)/dt, t in years
   --  Lod: LOD factor (resp LOD_TERM), adds Lod * 2 pi * (time integral of the
   --  forcing, t in years) = Lod * 2 pi * Kappa * (V - mean V) / (days per year):
   --  the forcing is the dLOD rate, this mixes in a little of LOD itself. Per
   --  line it is Lod / Freq * Amplitude in quadrature (the jerk is Integ * Freq).
   function Forcing_At
     (T : Long_Float; Integ : Long_Float := 0.0; Year_Len : Long_Float := 0.0;
      Lod : Long_Float := 0.0) return Long_Float;
   --  Forcing_At for every date in T, bit-identical to calling it per date.
   --  The generator's own values (rate, its derivative, potential) depend only
   --  on the dates and Year_Len, so they are cached per task (two date/year
   --  sets): a search step that leaves the year alone costs three multiplies
   --  per date instead of up to seven evaluations of the lunar series.
   type LF_Vec is array (Integer range <>) of Long_Float;
   --
   --  Adjustables (2026-10-09), the searched .p parameters ztau, zdist, ztilt,
   --  ssaA, ssaP; the defaults reproduce the plain generator bit for bit:
   --    Tau_Mult  the time offset becomes ZONAL_TAU * Tau_Mult: a uniform shift
   --              of the whole tide (moves Mf, Mm, Mt phases as 2 : 1 : 3).
   --    Dist_Mult the Moon's distance is evaluated ZONAL_TAU * Tau_Mult *
   --              (Dist_Mult - 1) days later than its declination (and the Sun).
   --    Tilt      response tilt with period: forcing + Tilt * (forcing +
   --              forcing'' / w0**2), w0 = 2 pi / 13.6608 d, i.e. each line
   --              scaled by 1 + Tilt * (1 - (13.6608 / period)**2).
   --    Ssa_A, Ssa_P  a free line Ssa_A * sin (2 pi (JD - 2451545) / 182.62112
   --              + Ssa_P) added to the generator (the measured semi-annual
   --              term is mostly atmospheric).
   --  The two timing shifts are applied by cubic interpolation of the cached
   --  distance, declination and solar factors on a 3-hour grid, so a search
   --  step costs no evaluation of the lunar series; each shift is limited to
   --  +-12 hours about ZONAL_TAU. The jerk, LOD and tilt terms stay at the
   --  unshifted time (they are small corrections).
   function Forcing_Series
     (T : LF_Vec; Integ : Long_Float := 0.0; Year_Len : Long_Float := 0.0;
      Lod : Long_Float := 0.0; Tau_Mult : Long_Float := 1.0;
      Dist_Mult : Long_Float := 1.0; Tilt : Long_Float := 0.0;
      Ssa_A : Long_Float := 0.0; Ssa_P : Long_Float := 0.0) return LF_Vec;

   --  TIDES=MEEUS_R3 / MEEUS_MAIN / MEEUS_DRAC: analytic Meeus ch. 47 lunar
   --  distance R (km), tropical declination dec (rad), and ecliptic latitude
   --  bet (rad) feeding R^3 (2), `main`, or high-latitude Draconic-odd Baltic.
   function Meeus_R3 return Boolean;
   function Meeus_Main return Boolean;
   function Meeus_Drac return Boolean;
   procedure Lunar_RD (JD : Long_Float; Dist_Km, Dec_Rad : out Long_Float);
   procedure Lunar_RDB (JD : Long_Float; Dist_Km, Dec_Rad, Bet_Rad : out Long_Float);
   function Meeus_R3_Series (T : LF_Vec) return LF_Vec;
   function Meeus_Main_Series (T : LF_Vec) return LF_Vec;
   function Meeus_Drac_Series (T : LF_Vec) return LF_Vec;

   --  TIDES=MEEUS_PM: phase-modulated (Jacobi-Anger) form of the MEEUS_MAIN front end. Same distance /
   --  declination stencils (11 constants) as MEEUS_MAIN; its polynomial and 18 explicit long-period cosine
   --  constants are replaced by one wavenumber acting on an argument that carries the 18.6-yr node and the
   --  8.85-yr perigee:  u = M + alpha N + bN cos(2 pi t/18.612958 + pN) + bP cos(2 pi t/8.847 + pP),
   --  F = c1 M + c2 N + c3 sin(k u) + c4 cos(k u).  21 constants (vs 39); defaults fitted to MEEUS_MAIN's
   --  May/June impulse samples (experiments/Dec2026/meeus_daily/fit_meeus_pm.py).
   function Meeus_PM return Boolean;
   function Meeus_PM_Series (T : LF_Vec) return LF_Vec;

   --  TIDES=MEEUS_NA / MEEUS_NA43: na_forcing.xlsm front end (15 lunar cosines across M/N/O with
   --  effective year E4 = 365.2374649700474 d/yr, 51 constants; MEEUS_NA43 drops the 4 low-amplitude
   --  M cosines Mm, Mm2, Mm-P, perigee/2 -> 43 constants for improved post-2017 generalization).
   function Meeus_NA return Boolean;
   function Meeus_NA43 return Boolean;
   function Meeus_NA_Series (T : LF_Vec) return LF_Vec;
   function Meeus_NA43_Series (T : LF_Vec) return LF_Vec;

   --  TIDES=MEEUS_JA / MEEUS_JA_EXYR / MEEUS_JA_PA / MEEUS_JA_AMO: compact 33-constant bounded
   --  2-harmonic Jacobi-Anger front end. Replaces MEEUS_NA's unbounded 4th-degree polynomial (10 terms)
   --  and B21 |sin dec| kink with O = c0 + (aN1*cos(kM*M + pM1) + aN2*cos(2*kM*M + pM2))*N
   --  + aM*sin(k2*M + p0) plus 7 lunar cosines (Mf', evective, Mm-, nodal/2, Mm+, nodal, and
   --  optional O:Mt at 32..33 which defaults to 0 for Indo-Pacific modes and enables the 121-yr
   --  multidecadal staircase for amo_ersst_vo).
   --    MEEUS_JA      : Indo-Pacific default (E4 = 365.2374649700474 d/yr, O:Mt = 0).
   --    MEEUS_JA_EXYR : Exact tropical year (365.242189 d/yr, zero clock detuning, O:Mt = 0).
   --    MEEUS_JA_PA   : Joint 7-leg Pacific-Atlantic commonality merge (O:Mt = 0).
   --    MEEUS_JA_AMO  : North Atlantic AMO (54-constant bounded 3-harmonic Jacobi-Anger + N^2 +
   --                    14 lunar cosines without B21 |sin dec| or N:Drac, reproducing
   --                    na_forcing.xlsm::AMO R(t) to r=0.999988, rms=0.0034 for amo_ersst_vo).
   function Meeus_JA return Boolean;
   function Meeus_JA_ExYr return Boolean;
   function Meeus_JA_PA return Boolean;
   function Meeus_JA_AMO return Boolean;
   function Meeus_JA_Pot return Boolean;
   function Meeus_JA_Series (T : LF_Vec) return LF_Vec;
   function Meeus_JA_ExYr_Series (T : LF_Vec) return LF_Vec;
   function Meeus_JA_PA_Series (T : LF_Vec) return LF_Vec;
   function Meeus_JA_AMO_Series (T : LF_Vec) return LF_Vec;
   --  TIDES=MEEUS_JA_POT: 31-constant pure-dLOD tropical-longitude (L = F + N) tidal potential V(t).
   --  Deriv=False evaluates V(t) (dLOD/AMO potential basin); Deriv=True evaluates exact analytical
   --  normalized time derivative (1/w_Mf)*dV/dt (equatorial/ENSO/NAO rate basin, 0 extra DOF).
   function Meeus_JA_Pot_Series (T : LF_Vec; Deriv : Boolean := False) return LF_Vec;

   --  Mutable front-end constants for TIDES=MEEUS_R3 (38), MEEUS_MAIN (39), MEEUS_PM (21),
   --  MEEUS_NA (51), MEEUS_NA43 (43), and MEEUS_JA / MEEUS_JA_EXYR (31), allowing
   --  REFINE_MEEUS=TRUE to optimize them inside the homotopy/refine loop and persist them in lt.exe.p ("meeus_c").
   Meeus_R3_N   : constant := 38;
   Meeus_Main_N : constant := 39;
   Meeus_PM_N   : constant := 21;
   Meeus_NA_N   : constant := 53;   --  51 + draconic (27.212 d) cosine in N; a 51-value meeus_c still loads
   Meeus_NA43_N : constant := 43;
   Meeus_JA_N     : constant := 35;  --  33 + draconic (27.2122 d) cosine in N; a 33-value meeus_c still loads
   Meeus_JA_AMO_N : constant := 56;  --  54 + draconic (27.2122 d) cosine in N; a 54-value meeus_c still loads
   Meeus_JA_Pot_N : constant := 31;
   function Meeus_Param_Count return Natural;
   function Meeus_Defaults return LF_Vec;
   --  The meeus_c first loaded from lt.exe.p (Note_Meeus_Loaded, once); Meeus_Anchor is that vector when
   --  REFINE_MEEUS_ANCHOR LOADED is set and one was loaded, else Meeus_Defaults. The REFINE_MEEUS prior uses it.
   procedure Note_Meeus_Loaded (P : LF_Vec);
   function Meeus_Anchor return LF_Vec;
   function Get_Meeus_Params return LF_Vec;
   procedure Set_Meeus_Params (P : LF_Vec);
   function Meeus_Params_Modified return Boolean;
   --  Name of constant I of the active TIDES mode's meeus_c vector (e.g. "B15 M: K(t-1mo) weight",
   --  "M: cos 8.85 yr (p) amp"); "c<I>" if none is defined. Written to lt.exe.p as "meeus_c_names".
   function Meeus_Param_Name (I : Positive) return String;
   --  The TIDES mode the meeus_c vector belongs to, written to lt.exe.p as "meeus_tides".
   function Meeus_Tides_Name return String;
   --  True for every TIDES=MEEUS_* mode: the forcing comes from the Meeus ephemeris and meeus_c, and the
   --  lpap constituent table is not used (Tide_Sum returns before reading it).
   function Meeus_Any return Boolean;
end GEM.Zonal;
