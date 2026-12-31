with Ada.Task_Attributes;
with Ada.Text_IO;
with Ada.Strings.Fixed;
with GEM.LTE;
with Ada.Unchecked_Deallocation;
with Ada.Numerics.Long_Elementary_Functions;
package body GEM.Zonal is
   --  v2 (2026-10-06): full Meeus ch. 47 tables from lteMod gem-ephemeris.adb, with three fixes
   --  (a duplicated latitude argument corrected to 2D-M-M'+F; L in radians inside the L-F, L,
   --  L+-M' terms; obliquity T^2 coefficient -1.638889e-7 deg), the eccentricity factor E on
   --  M terms, polynomial fundamental arguments; clock: see Year_Days below.
   --  Generated from experiments/Oct2026_generator/meeus_full.json (reference: zonal_full.py).
   use Ada.Numerics.Long_Elementary_Functions;
   D2R : constant Long_Float := Ada.Numerics.Pi / 180.0;

   --  TIDES=HYBRID: the generator plus the constituent table as correction lines
   --  (see Tide_Sum); everything keyed on Zonal_On behaves as in TIDES=ZONAL.
   Hybrid_On : constant Boolean := GEM.Getenv ("TIDES", "TABLE") = "HYBRID";
   --  TIDES=BLEND: rho * generator + (1 - rho) * the constituent table (lpap, e.g.
   --  the dLOD regression), the table first scaled to the generator's variance
   --  (see Tide_Sum); rho is the searched .p parameter "rho".
   Blend_On : constant Boolean := GEM.Getenv ("TIDES", "TABLE") = "BLEND";
   Zonal_On : constant Boolean :=
     Hybrid_On or else Blend_On or else GEM.Getenv ("TIDES", "TABLE") = "ZONAL";
   Kappa : constant Long_Float := GEM.Getenv ("ZONAL_KAPPA", -5.866344);
   Tau   : constant Long_Float := GEM.Getenv ("ZONAL_TAU", 0.92);
   W_Sun : constant Long_Float := 0.4600 * GEM.Getenv ("ZONAL_WSUN", 1.0);
   M_Ecc   : constant Long_Float := GEM.Getenv ("ZONAL_ECC", 1.0);
   M_Evect : constant Long_Float := GEM.Getenv ("ZONAL_EVECT", 1.0);
   M_Var   : constant Long_Float := GEM.Getenv ("ZONAL_VAR", 1.0);
   M_AnnEq : constant Long_Float := GEM.Getenv ("ZONAL_ANNEQ", 1.0);
   M_Incl  : constant Long_Float := GEM.Getenv ("ZONAL_INCL", 1.0);
   --  ZONAL_SIDEREAL (0 .. 1): fraction of the general precession in
   --  longitude (1.3969713 deg per century) removed from the Moon's longitude,
   --  counted from the clock anchor 1990.5. 0 = longitude from the equinox of
   --  date (tropical: Mf 13.660791 d, Mt 9.132933 d); 1 = from the equinox fixed
   --  at 1990.5 (sidereal: Mf 13.660831 d, Mt 9.132951 d, the constituent
   --  table's periods); between = a combination of the two. Phases at 1990.5,
   --  and so the dLOD calibration, are the same for every value. The Sun is
   --  left tropical unless ZONAL_SIDEREAL_SUN (same meaning) is set.
   --  Default (2026-10-09): the same month as the constituent table, i.e.
   --  1 (sidereal) unless TROPICAL=TRUE / SIDEREAL=FALSE (see GEM.LTE), then 0.
   --  Fits made before that date were tropical: give them ZONAL_SIDEREAL 0.
   Sidereal : constant Long_Float :=
     GEM.Getenv ("ZONAL_SIDEREAL", (if GEM.LTE.Use_Tropical then 0.0 else 1.0));
   Sidereal_Sun : constant Long_Float := GEM.Getenv ("ZONAL_SIDEREAL_SUN", 0.0);
   Prec_Rate : constant Long_Float := 1.3969713;     -- deg per Julian century
   T_Prec0 : constant Long_Float := (2448074.761995 - 2451545.0) / 36525.0;

   --  Clock: the tides are evaluated at true Julian dates; the model (and its annual
   --  impulse comb) advances one MODEL year per decimal year, of length
   --  365.2422484 + YEAR days, exactly as in TIDES=TABLE. YEAR therefore keeps its
   --  production role of setting the comb aliases, e.g. the Mt (9.13295 d) beat that
   --  scales the 120 -> 60 yr cycle (production YEAR 0.00405305 -> 127.3 yr). The
   --  mapping is anchored at 1990.5 (mid-dLOD record) so the dLOD calibration (tau)
   --  is stable as YEAR changes.
   T_Anchor  : constant Long_Float := 1990.5;
   JD_Anchor : constant Long_Float := 2448074.761995;   -- 1880-01-01 + 110.5 tropical years
   Year_Days : constant Long_Float := 365.2422484 + GEM.Getenv ("YEAR", 0.0);

   --  argument multipliers in the order D, M, M', F, A1, A2, A3, L
   type Mults is array (1 .. 8) of Integer;
   type Vals is array (1 .. 8) of Long_Float;
   type Term is record
      Mu : Mults;
      C : Long_Float;
      Is_Sin : Boolean;
   end record;
   type Terms is array (Positive range <>) of Term;
   Lon : constant Terms := (
      ((0, 0, 1, 0, 0, 0, 0, 0), 6.288774, True),
      ((2, 0, -1, 0, 0, 0, 0, 0), 1.274027, True),
      ((2, 0, 0, 0, 0, 0, 0, 0), 0.658314, True),
      ((0, 0, 2, 0, 0, 0, 0, 0), 0.213618, True),
      ((0, 1, 0, 0, 0, 0, 0, 0), -0.185116, True),
      ((0, 0, 0, 2, 0, 0, 0, 0), -0.114332, True),
      ((2, 0, -2, 0, 0, 0, 0, 0), 0.058793, True),
      ((2, -1, -1, 0, 0, 0, 0, 0), 0.057066, True),
      ((2, 0, 1, 0, 0, 0, 0, 0), 0.053322, True),
      ((2, -1, 0, 0, 0, 0, 0, 0), 0.045758, True),
      ((0, 1, -1, 0, 0, 0, 0, 0), -0.040923, True),
      ((1, 0, 0, 0, 0, 0, 0, 0), -0.03472, True),
      ((0, 1, 1, 0, 0, 0, 0, 0), -0.030383, True),
      ((2, 0, 0, -2, 0, 0, 0, 0), 0.015327, True),
      ((0, 0, 1, 2, 0, 0, 0, 0), -0.012528, True),
      ((0, 0, 1, -2, 0, 0, 0, 0), 0.01098, True),
      ((4, 0, -1, 0, 0, 0, 0, 0), 0.010675, True),
      ((0, 0, 3, 0, 0, 0, 0, 0), 0.010034, True),
      ((4, 0, -2, 0, 0, 0, 0, 0), 0.008548, True),
      ((2, 1, -1, 0, 0, 0, 0, 0), -0.007888, True),
      ((2, 1, 0, 0, 0, 0, 0, 0), -0.006766, True),
      ((1, 0, -1, 0, 0, 0, 0, 0), -0.005163, True),
      ((1, 1, 0, 0, 0, 0, 0, 0), 0.004987, True),
      ((2, -1, 1, 0, 0, 0, 0, 0), 0.004036, True),
      ((2, 0, 2, 0, 0, 0, 0, 0), 0.003994, True),
      ((4, 0, 0, 0, 0, 0, 0, 0), 0.003841, True),
      ((2, 0, -3, 0, 0, 0, 0, 0), 0.003665, True),
      ((0, 1, -2, 0, 0, 0, 0, 0), -0.002689, True),
      ((2, 0, -1, 2, 0, 0, 0, 0), -0.002602, True),
      ((2, -1, -2, 0, 0, 0, 0, 0), 0.00239, True),
      ((1, 0, 1, 0, 0, 0, 0, 0), -0.002348, True),
      ((2, -2, 0, 0, 0, 0, 0, 0), 0.002236, True),
      ((0, 1, 2, 0, 0, 0, 0, 0), -0.00212, True),
      ((0, 2, 0, 0, 0, 0, 0, 0), -0.002069, True),
      ((2, -2, -1, 0, 0, 0, 0, 0), 0.002048, True),
      ((2, 0, 1, -2, 0, 0, 0, 0), -0.001773, True),
      ((2, 0, 0, 2, 0, 0, 0, 0), -0.001595, True),
      ((4, -1, -1, 0, 0, 0, 0, 0), 0.001215, True),
      ((0, 0, 2, 2, 0, 0, 0, 0), -0.00111, True),
      ((3, 0, -1, 0, 0, 0, 0, 0), -0.000892, True),
      ((2, 1, 1, 0, 0, 0, 0, 0), -0.00081, True),
      ((4, -1, -2, 0, 0, 0, 0, 0), 0.000759, True),
      ((0, 2, -1, 0, 0, 0, 0, 0), -0.000713, True),
      ((2, 2, -1, 0, 0, 0, 0, 0), -0.0007, True),
      ((2, 1, 2, 0, 0, 0, 0, 0), 0.000691, True),
      ((2, -1, 0, -2, 0, 0, 0, 0), 0.000596, True),
      ((4, 0, 1, 0, 0, 0, 0, 0), 0.000549, True),
      ((0, 0, 4, 0, 0, 0, 0, 0), 0.000537, True),
      ((4, -1, 0, 0, 0, 0, 0, 0), 0.00052, True),
      ((1, 0, -2, 0, 0, 0, 0, 0), -0.000487, True),
      ((2, 1, 0, -2, 0, 0, 0, 0), -0.000399, True),
      ((0, 0, 2, -2, 0, 0, 0, 0), -0.000381, True),
      ((1, 1, 1, 0, 0, 0, 0, 0), 0.000351, True),
      ((3, 0, -2, 0, 0, 0, 0, 0), -0.00034, True),
      ((4, 0, -3, 0, 0, 0, 0, 0), 0.00033, True),
      ((2, -1, -2, 0, 0, 0, 0, 0), 0.000327, True),
      ((0, 2, 1, 0, 0, 0, 0, 0), -0.000323, True),
      ((1, 1, -1, 0, 0, 0, 0, 0), 0.000299, True),
      ((2, 0, 3, 0, 0, 0, 0, 0), 0.000294, True),
      ((0, 0, 0, 0, 1, 0, 0, 0), 0.003958, True),
      ((0, 0, 0, -1, 0, 0, 0, 1), 0.001962, True),
      ((0, 0, 0, 0, 0, 1, 0, 0), 0.000318, True));
   Lat : constant Terms := (
      ((0, 0, 0, 1, 0, 0, 0, 0), 5.128122, True),
      ((0, 0, 1, 1, 0, 0, 0, 0), 0.280602, True),
      ((0, 0, 1, -1, 0, 0, 0, 0), 0.277693, True),
      ((2, 0, 0, -1, 0, 0, 0, 0), 0.173237, True),
      ((2, 0, -1, 1, 0, 0, 0, 0), 0.055413, True),
      ((2, 0, -1, -1, 0, 0, 0, 0), 0.046271, True),
      ((2, 0, 0, 1, 0, 0, 0, 0), 0.032573, True),
      ((0, 0, 2, 1, 0, 0, 0, 0), 0.017198, True),
      ((2, 0, 1, -1, 0, 0, 0, 0), 0.009266, True),
      ((0, 0, 2, -1, 0, 0, 0, 0), 0.008822, True),
      ((2, -1, 0, -1, 0, 0, 0, 0), 0.008216, True),
      ((2, 0, -2, -1, 0, 0, 0, 0), 0.004324, True),
      ((2, 0, 1, 1, 0, 0, 0, 0), 0.0042, True),
      ((2, 1, 0, -1, 0, 0, 0, 0), -0.003359, True),
      ((2, -1, -1, 1, 0, 0, 0, 0), 0.002463, True),
      ((2, -1, 0, 1, 0, 0, 0, 0), 0.002211, True),
      ((2, -1, -1, -1, 0, 0, 0, 0), 0.002065, True),
      ((0, 1, -1, -1, 0, 0, 0, 0), -0.00187, True),
      ((4, 0, -1, -1, 0, 0, 0, 0), 0.001828, True),
      ((0, 1, 0, 1, 0, 0, 0, 0), -0.001794, True),
      ((0, 0, 0, 3, 0, 0, 0, 0), -0.001749, True),
      ((0, 1, -1, 1, 0, 0, 0, 0), -0.001565, True),
      ((1, 0, 0, 1, 0, 0, 0, 0), -0.001491, True),
      ((0, 1, 1, 1, 0, 0, 0, 0), -0.001475, True),
      ((0, 1, 1, -1, 0, 0, 0, 0), -0.00141, True),
      ((0, 1, 0, -1, 0, 0, 0, 0), -0.001344, True),
      ((1, 0, 0, -1, 0, 0, 0, 0), -0.001335, True),
      ((0, 0, 3, 1, 0, 0, 0, 0), 0.001107, True),
      ((4, 0, 0, -1, 0, 0, 0, 0), 0.001021, True),
      ((4, 0, -1, 1, 0, 0, 0, 0), 0.000833, True),
      ((0, 0, 1, -3, 0, 0, 0, 0), 0.000777, True),
      ((4, 0, -2, 1, 0, 0, 0, 0), 0.000671, True),
      ((2, 0, 0, -3, 0, 0, 0, 0), 0.000607, True),
      ((2, 0, 2, -1, 0, 0, 0, 0), 0.000596, True),
      ((2, -1, 1, -1, 0, 0, 0, 0), 0.000491, True),
      ((2, 0, -2, 1, 0, 0, 0, 0), -0.000451, True),
      ((0, 0, 3, -1, 0, 0, 0, 0), 0.000439, True),
      ((2, 0, 2, 1, 0, 0, 0, 0), 0.000422, True),
      ((2, 0, -3, -1, 0, 0, 0, 0), 0.000421, True),
      ((2, 1, -1, 1, 0, 0, 0, 0), -0.000366, True),
      ((2, 1, 0, 1, 0, 0, 0, 0), -0.000351, True),
      ((4, 0, 0, 1, 0, 0, 0, 0), 0.000331, True),
      ((2, -1, 1, 1, 0, 0, 0, 0), 0.000315, True),
      ((2, -2, 0, -1, 0, 0, 0, 0), 0.000302, True),
      ((0, 0, 1, 3, 0, 0, 0, 0), -0.000283, True),
      ((2, 1, 1, -1, 0, 0, 0, 0), -0.000229, True),
      ((1, 1, 0, -1, 0, 0, 0, 0), 0.000223, True),
      ((1, 1, 0, 1, 0, 0, 0, 0), 0.000223, True),
      ((0, 1, -2, -1, 0, 0, 0, 0), -0.00022, True),
      ((2, 1, -1, -1, 0, 0, 0, 0), -0.00022, True),
      ((1, 0, 1, 1, 0, 0, 0, 0), -0.000185, True),
      ((2, -1, -2, -1, 0, 0, 0, 0), 0.000181, True),
      ((0, 1, 2, 1, 0, 0, 0, 0), -0.000177, True),
      ((4, 0, -2, -1, 0, 0, 0, 0), 0.000176, True),
      ((4, -1, -1, -1, 0, 0, 0, 0), 0.000166, True),
      ((1, 0, 1, -1, 0, 0, 0, 0), -0.000164, True),
      ((4, 0, 1, -1, 0, 0, 0, 0), 0.000132, True),
      ((1, 0, -1, -1, 0, 0, 0, 0), -0.000119, True),
      ((4, -1, 0, -1, 0, 0, 0, 0), 0.000115, True),
      ((2, -2, 0, 1, 0, 0, 0, 0), 0.000107, True),
      ((0, 0, 0, 0, 0, 0, 0, 1), -0.002235, True),
      ((0, 0, 0, 0, 0, 0, 1, 0), 0.000382, True),
      ((0, 0, 0, -1, 1, 0, 0, 0), 0.000175, True),
      ((0, 0, 0, 1, 1, 0, 0, 0), 0.000175, True),
      ((0, 0, -1, 0, 0, 0, 0, 1), 0.000127, True),
      ((0, 0, 1, 0, 0, 0, 0, 1), -0.000115, True));
   Dist : constant Terms := (
      ((0, 0, 1, 0, 0, 0, 0, 0), -20905.355, False),
      ((2, 0, -1, 0, 0, 0, 0, 0), -3699.111, False),
      ((2, 0, 0, 0, 0, 0, 0, 0), -2955.968, False),
      ((0, 0, 2, 0, 0, 0, 0, 0), -569.925, False),
      ((0, 1, 0, 0, 0, 0, 0, 0), 48.888, False),
      ((0, 0, 0, 2, 0, 0, 0, 0), -3.149, False),
      ((2, 0, -2, 0, 0, 0, 0, 0), 246.158, False),
      ((2, -1, -1, 0, 0, 0, 0, 0), -152.138, False),
      ((2, 0, 1, 0, 0, 0, 0, 0), -170.733, False),
      ((2, -1, 0, 0, 0, 0, 0, 0), -204.586, False),
      ((0, 1, -1, 0, 0, 0, 0, 0), -129.62, False),
      ((1, 0, 0, 0, 0, 0, 0, 0), 108.743, False),
      ((0, 1, 1, 0, 0, 0, 0, 0), 104.755, False),
      ((2, 0, 0, -2, 0, 0, 0, 0), 10.321, False),
      ((0, 0, 1, -2, 0, 0, 0, 0), 79.661, False),
      ((4, 0, -1, 0, 0, 0, 0, 0), -34.782, False),
      ((0, 0, 3, 0, 0, 0, 0, 0), -23.21, False),
      ((4, 0, -2, 0, 0, 0, 0, 0), -21.636, False),
      ((2, 1, -1, 0, 0, 0, 0, 0), 24.208, False),
      ((2, 1, 0, 0, 0, 0, 0, 0), 30.824, False),
      ((1, 0, -1, 0, 0, 0, 0, 0), -8.379, False),
      ((1, 1, 0, 0, 0, 0, 0, 0), -16.675, False),
      ((2, -1, 1, 0, 0, 0, 0, 0), -12.831, False),
      ((2, 0, 2, 0, 0, 0, 0, 0), -10.445, False),
      ((4, 0, 0, 0, 0, 0, 0, 0), -11.65, False),
      ((2, 0, -3, 0, 0, 0, 0, 0), 14.403, False),
      ((0, 1, -2, 0, 0, 0, 0, 0), -7.003, False),
      ((2, -1, -2, 0, 0, 0, 0, 0), 10.056, False),
      ((1, 0, 1, 0, 0, 0, 0, 0), 6.322, False),
      ((2, -2, 0, 0, 0, 0, 0, 0), -9.884, False),
      ((0, 1, 2, 0, 0, 0, 0, 0), 5.751, False),
      ((2, -2, -1, 0, 0, 0, 0, 0), -4.95, False),
      ((2, 0, 1, -2, 0, 0, 0, 0), 4.13, False),
      ((4, -1, -1, 0, 0, 0, 0, 0), -3.958, False),
      ((3, 0, -1, 0, 0, 0, 0, 0), 3.258, False),
      ((2, 1, 1, 0, 0, 0, 0, 0), 2.616, False),
      ((4, -1, -2, 0, 0, 0, 0, 0), -1.897, False),
      ((0, 2, -1, 0, 0, 0, 0, 0), -2.117, False),
      ((2, 2, -1, 0, 0, 0, 0, 0), 2.354, False),
      ((4, 0, 1, 0, 0, 0, 0, 0), -1.423, False),
      ((0, 0, 4, 0, 0, 0, 0, 0), -1.117, False),
      ((4, -1, 0, 0, 0, 0, 0, 0), -1.571, False),
      ((1, 0, -2, 0, 0, 0, 0, 0), -1.739, False),
      ((0, 0, 2, -2, 0, 0, 0, 0), -4.421, False),
      ((0, 2, 1, 0, 0, 0, 0, 0), 1.165, False),
      ((2, 0, -1, -2, 0, 0, 0, 0), 8.752, False));

   function On return Boolean is (Zonal_On);
   function Hybrid return Boolean is (Hybrid_On);
   function Blend return Boolean is (Blend_On);
   --  0.0669 = variance of the daily forcing over the dLOD record at the default Kappa
   function Forcing_Variance return Long_Float is (0.0669 * (Kappa / (-5.866344))**2);
   function JD_Of (T : Long_Float; Year_Len : Long_Float := 0.0) return Long_Float is
     (JD_Anchor + (T - T_Anchor) * (if Year_Len > 0.0 then Year_Len else Year_Days));

   function Is_Arg (X : Term; A, B, C, D : Integer) return Boolean is
     (X.Mu (1) = A and X.Mu (2) = B and X.Mu (3) = C and X.Mu (4) = D
      and X.Mu (5) = 0 and X.Mu (6) = 0 and X.Mu (7) = 0 and X.Mu (8) = 0);
   --  tier-1 multiplier for a longitude/distance term
   function LR_Mult (X : Term) return Long_Float is
     (if Is_Arg (X, 0, 0, 1, 0) then M_Ecc elsif Is_Arg (X, 2, 0, -1, 0) then M_Evect
      elsif Is_Arg (X, 2, 0, 0, 0) then M_Var elsif Is_Arg (X, 0, 1, 0, 0) then M_AnnEq else 1.0);

   --  Compact Meeus Ch. 47 switch (2026-12-31): when MEEUS_COMPACT=TRUE (or
   --  MEEUS_COMPACT_K > 0), truncate Lon/Lat/Dist to the leading K terms per
   --  coordinate (default K=20 -> 60 terms vs. 174 full Meeus Ch. 47 terms).
   Meeus_Compact_K : constant Integer :=
     GEM.Getenv ("MEEUS_COMPACT_K",
                 (if GEM.Getenv ("MEEUS_COMPACT", False) then 20 else 0));

   function Series (S : Terms; V : Vals; E : Long_Float; Latitude : Boolean) return Long_Float is
      Acc, Ang, Ef : Long_Float := 0.0;
      Last_Idx     : constant Integer :=
        (if Meeus_Compact_K > 0
         then Integer'Min (S'Last, S'First + Meeus_Compact_K - 1)
         else S'Last);
   begin
      for I in S'First .. Last_Idx loop
         declare
            X : Term renames S (I);
         begin
            Ang := 0.0;
            for K in 1 .. 8 loop
               Ang := Ang + Long_Float (X.Mu (K)) * V (K);
            end loop;
            Ef := E ** (abs X.Mu (2)) * (if Latitude then M_Incl else LR_Mult (X));
            Acc := Acc + Ef * X.C * (if X.Is_Sin then Sin (Ang) else Cos (Ang));
         end;
      end loop;
      return Acc;
   end Series;

   --  the four factors of the potential: Moon (a / r)**3 and 3 sin**2 dec - 1,
   --  Sun likewise
   procedure Core (JD : Long_Float; Rm3, HM, Rs3, HS : out Long_Float) is
      T  : constant Long_Float := (JD - 2451545.0) / 36525.0;
      L  : constant Long_Float := 218.3164477 + (481267.88123421 + (-0.0015786 + (1.85584E-6 - 1.53388E-8 * T) * T) * T) * T;
      M  : constant Long_Float := 357.5291092 + (35999.0502909 + (-0.0001536 - 4.0833E-8 * T) * T) * T;
      Mm : constant Long_Float := 134.9633964 + (477198.8675055 + (0.0087414 + (1.43741E-6 - 6.7972E-8 * T) * T) * T) * T;
      DD : constant Long_Float := 297.8501921 + (445267.1114034 + (-1.8819E-3 + (1.831945E-6 - 8.84447E-9 * T) * T) * T) * T;
      FF : constant Long_Float := 93.272095 + (483202.0175233 + (-0.0036539 + (-2.8361E-7 + 1.15833E-9 * T) * T) * T) * T;
      A1 : constant Long_Float := 119.75 + 131.849 * T;
      A2 : constant Long_Float := 53.09 + 479264.290 * T;
      A3 : constant Long_Float := 313.45 + 481266.484 * T;
      Eps : constant Long_Float := (23.43929111 + (-0.0130041667 + (-1.638889E-7 + 5.036111E-7 * T) * T) * T) * D2R;
      E  : constant Long_Float := 1.0 - (0.002516 + 0.0000074 * T) * T;
      V  : constant Vals := (DD * D2R, M * D2R, Mm * D2R, FF * D2R, A1 * D2R, A2 * D2R, A3 * D2R, L * D2R);
      Lam : constant Long_Float :=
        (L + Series (Lon, V, E, False) - Sidereal * Prec_Rate * (T - T_Prec0)) * D2R;
      Bet : constant Long_Float := Series (Lat, V, E, True) * D2R;
      Rm  : constant Long_Float := (385000.56 + Series (Dist, V, E, False)) / 385000.56;
      SDec : constant Long_Float := Sin (Bet) * Cos (Eps) + Cos (Bet) * Sin (Eps) * Sin (Lam);
      --  Sun (Keplerian, equation of the centre)
      L0 : constant Long_Float := 280.46646 + 36000.76983 * T;
      Mr : constant Long_Float := M * D2R;
      C  : constant Long_Float := (1.914602 - 0.004817 * T) * Sin (Mr) + 0.019993 * Sin (2.0 * Mr) + 0.000289 * Sin (3.0 * Mr);
      Ec : constant Long_Float := 0.016708634 - 0.000042037 * T;
      Nu : constant Long_Float := Mr + C * D2R;
      Rs : constant Long_Float := (1.000001018 * (1.0 - Ec * Ec)) / (1.0 + Ec * Cos (Nu));
      Sd : constant Long_Float :=
        Sin (Eps) * Sin ((L0 + C - Sidereal_Sun * Prec_Rate * (T - T_Prec0)) * D2R);
   begin
      Rm3 := Rm ** (-3);
      HM := 3.0 * SDec * SDec - 1.0;
      Rs3 := Rs ** (-3);
      HS := 3.0 * Sd * Sd - 1.0;
   end Core;

   function Potential (JD : Long_Float) return Long_Float is
      Rm3, HM, Rs3, HS, Res : Long_Float;
   begin
      Core (JD, Rm3, HM, Rs3, HS);
      Res := Rm3 * HM / 2.0;
      Res := Res + W_Sun * Rs3 * HS / 2.0;
      return Res;
   end Potential;

   function Rate (JD : Long_Float) return Long_Float is
     ((Potential (JD + 0.5) - Potential (JD - 0.5)) / 1.0);

   --  Integ = the jerk factor (shfT): forcing + (Integ / 2 pi) * d(forcing)/dt,
   --  t in years -- the same term Tide_Sum_Diff adds per line
   --  (Integ * Freq * Amplitude in quadrature).
   --  mean of V over 1880-2021 (set at elaboration), removed from the LOD term
   V_Mean : Long_Float := 0.0;
   function Forcing_At
     (T : Long_Float; Integ : Long_Float := 0.0; Year_Len : Long_Float := 0.0;
      Lod : Long_Float := 0.0) return Long_Float is
      YD : constant Long_Float := (if Year_Len > 0.0 then Year_Len else Year_Days);
      JD : constant Long_Float := JD_Of (T, YD) - Tau;
      F  : Long_Float := Kappa * Rate (JD);
   begin
      if Integ /= 0.0 then
         F := F + Integ / (2.0 * Ada.Numerics.Pi) * Kappa
           * (Rate (JD + 0.25) - Rate (JD - 0.25)) / 0.5 * YD;
      end if;
      if Lod /= 0.0 then
         F := F + Lod * 2.0 * Ada.Numerics.Pi * Kappa * (Potential (JD) - V_Mean) / YD;
      end if;
      return F;
   end Forcing_At;

   type Vec_Access is access LF_Vec;
   procedure Free is new Ada.Unchecked_Deallocation (LF_Vec, Vec_Access);
   --  shift grid for the timing adjustables: offsets (K - Kn - 1) * Hn days,
   --  K in 1 .. NN, about each of the two centres -0.5 and +0.5 day of Rate
   Kn : constant := 6;
   NN : constant := 2 * Kn + 1;
   Hn : constant Long_Float := 0.125;
   type Mat is array (Integer range <>, Integer range <>) of Long_Float;
   type Mat_Access is access Mat;
   procedure Free is new Ada.Unchecked_Deallocation (Mat, Mat_Access);
   type Slot is record
      N : Integer := 0;
      YD, T_First, T_Mid, T_Last : Long_Float := 0.0;
      R0, DR, PV : Vec_Access;      -- Rate, Rate (+0.25) - Rate (-0.25), Potential - V_Mean
      D2 : Vec_Access;              -- second time derivative of Rate, per day**2
      G, H, S : Mat_Access;         -- Rm**-3, 3 sin**2 dec - 1, Sun's product on the shift grid
      Stamp : Natural := 0;
   end record;
   type Slot_Array is array (1 .. 2) of Slot;
   type Cache is record
      S : Slot_Array;
      Clock : Natural := 0;
   end record;
   type Cache_Access is access Cache;
   package Cache_Attr is new Ada.Task_Attributes (Cache_Access, null);

   function Forcing_Series
     (T : LF_Vec; Integ : Long_Float := 0.0; Year_Len : Long_Float := 0.0;
      Lod : Long_Float := 0.0; Tau_Mult : Long_Float := 1.0;
      Dist_Mult : Long_Float := 1.0; Tilt : Long_Float := 0.0;
      Ssa_A : Long_Float := 0.0; Ssa_P : Long_Float := 0.0) return LF_Vec
   is
      YD : constant Long_Float := (if Year_Len > 0.0 then Year_Len else Year_Days);
      Shifted : constant Boolean := Tau_Mult /= 1.0 or else Dist_Mult /= 1.0;
      Lim : constant Long_Float := 0.5;
      --  offsets in days added to the evaluation time (JD_Of - Tau)
      S_Dec : constant Long_Float :=
        Long_Float'Max (-Lim, Long_Float'Min (Lim, -Tau * (Tau_Mult - 1.0)));
      S_Dist : constant Long_Float :=
        Long_Float'Max (-Lim, Long_Float'Min (Lim, S_Dec - Tau * Tau_Mult * (Dist_Mult - 1.0)));
      W0_2 : constant Long_Float := (2.0 * Ada.Numerics.Pi / 13.6608) ** 2;
      --  cubic Lagrange interpolation of row I of M at offset Sh about centre C (0 or 1)
      function Interp (M : Mat_Access; I, C : Integer; Sh : Long_Float) return Long_Float is
         X : constant Long_Float := Sh / Hn + Long_Float (Kn + 1);
         J : constant Integer :=
           Integer'Max (2, Integer'Min (NN - 2, Integer (Long_Float'Floor (X))));
         U : constant Long_Float := X - Long_Float (J);
         B : constant Integer := C * NN + J;
      begin
         return -U * (U - 1.0) * (U - 2.0) / 6.0 * M (I, B - 1)
           + (U + 1.0) * (U - 1.0) * (U - 2.0) / 2.0 * M (I, B)
           - (U + 1.0) * U * (U - 2.0) / 2.0 * M (I, B + 1)
           + (U + 1.0) * U * (U - 1.0) / 6.0 * M (I, B + 2);
      end Interp;
      Res : LF_Vec (T'Range);
      C : Cache_Access := Cache_Attr.Value;
      K : Integer := 0;
      Mid : constant Integer := (if T'Length = 0 then T'First else T'First + T'Length / 2);
   begin
      if T'Length = 0 then
         return Res;
      end if;
      if C = null then
         C := new Cache;
         Cache_Attr.Set_Value (C);
      end if;
      for I in C.S'Range loop
         if C.S (I).N = T'Length and then C.S (I).YD = YD
           and then C.S (I).T_First = T (T'First) and then C.S (I).T_Mid = T (Mid)
           and then C.S (I).T_Last = T (T'Last)
         then
            K := I;
         end if;
      end loop;
      if K = 0 then
         K := (if C.S (1).Stamp <= C.S (2).Stamp then 1 else 2);   -- least recently used
         Free (C.S (K).R0); Free (C.S (K).DR); Free (C.S (K).PV);
         Free (C.S (K).D2); Free (C.S (K).G); Free (C.S (K).H); Free (C.S (K).S);
         C.S (K).N := T'Length; C.S (K).YD := YD;
         C.S (K).T_First := T (T'First); C.S (K).T_Mid := T (Mid); C.S (K).T_Last := T (T'Last);
         C.S (K).R0 := new LF_Vec (T'Range);
         for I in T'Range loop
            C.S (K).R0 (I) := Rate (JD_Of (T (I), YD) - Tau);
         end loop;
      end if;
      C.Clock := C.Clock + 1;
      C.S (K).Stamp := C.Clock;
      if Integ /= 0.0 and then C.S (K).DR = null then
         C.S (K).DR := new LF_Vec (T'Range);
         for I in T'Range loop
            C.S (K).DR (I) := Rate (JD_Of (T (I), YD) - Tau + 0.25) - Rate (JD_Of (T (I), YD) - Tau - 0.25);
         end loop;
      end if;
      if Lod /= 0.0 and then C.S (K).PV = null then
         C.S (K).PV := new LF_Vec (T'Range);
         for I in T'Range loop
            C.S (K).PV (I) := Potential (JD_Of (T (I), YD) - Tau) - V_Mean;
         end loop;
      end if;
      if Tilt /= 0.0 and then C.S (K).D2 = null then
         C.S (K).D2 := new LF_Vec (T'Range);
         for I in T'Range loop
            declare
               JD : constant Long_Float := JD_Of (T (I), YD) - Tau;
            begin
               C.S (K).D2 (I) := (Rate (JD + 0.25) - 2.0 * Rate (JD) + Rate (JD - 0.25)) / 0.0625;
            end;
         end loop;
      end if;
      if Shifted and then C.S (K).G = null then
         C.S (K).G := new Mat (T'Range, 1 .. 2 * NN);
         C.S (K).H := new Mat (T'Range, 1 .. 2 * NN);
         C.S (K).S := new Mat (T'Range, 1 .. 2 * NN);
         for I in T'Range loop
            for Ctr in 0 .. 1 loop
               for J in 1 .. NN loop
                  declare
                     Rm3, HM, Rs3, HS : Long_Float;
                  begin
                     Core (JD_Of (T (I), YD) - Tau + (Long_Float (Ctr) - 0.5)
                           + Long_Float (J - Kn - 1) * Hn, Rm3, HM, Rs3, HS);
                     C.S (K).G (I, Ctr * NN + J) := Rm3;
                     C.S (K).H (I, Ctr * NN + J) := HM;
                     C.S (K).S (I, Ctr * NN + J) := Rs3 * HS;
                  end;
               end loop;
            end loop;
         end loop;
      end if;
      --  same expressions, in the same order, as Forcing_At
      for I in T'Range loop
         declare
            F : Long_Float := Kappa * C.S (K).R0 (C.S (K).R0'First + (I - T'First));
         begin
            if Shifted then
               declare
                  V : array (0 .. 1) of Long_Float;
               begin
                  for Ctr in 0 .. 1 loop
                     V (Ctr) := Interp (C.S (K).G, I, Ctr, S_Dist) * Interp (C.S (K).H, I, Ctr, S_Dec) / 2.0
                       + W_Sun * Interp (C.S (K).S, I, Ctr, S_Dec) / 2.0;
                  end loop;
                  F := Kappa * (V (1) - V (0));
               end;
            end if;
            if Tilt /= 0.0 then
               F := F + Tilt * (F + Kappa * C.S (K).D2 (C.S (K).D2'First + (I - T'First)) / W0_2);
            end if;
            if Ssa_A /= 0.0 then
               F := F + Ssa_A * Sin (2.0 * Ada.Numerics.Pi * (JD_Of (T (I), YD) - 2_451_545.0) / 182.62112 + Ssa_P);
            end if;
            if Integ /= 0.0 then
               F := F + Integ / (2.0 * Ada.Numerics.Pi) * Kappa
                 * C.S (K).DR (C.S (K).DR'First + (I - T'First)) / 0.5 * YD;
            end if;
            if Lod /= 0.0 then
               F := F + Lod * 2.0 * Ada.Numerics.Pi * Kappa * C.S (K).PV (C.S (K).PV'First + (I - T'First)) / YD;
            end if;
            Res (I) := F;
         end;
      end loop;
      return Res;
   end Forcing_Series;

   function Meeus_R3 return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_R3");

   function Meeus_Main return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_MAIN");

   function Meeus_Drac return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_DRAC");

   function Meeus_PM return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_PM");

   function Meeus_NA return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_NA");

   function Meeus_NA43 return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_NA43");

   function Meeus_JA return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_JA");

   function Meeus_JA_ExYr return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_JA_EXYR");

   function Meeus_JA_PA return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_JA_PA");

   function Meeus_JA_AMO return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_JA_AMO");

   function Meeus_JA_Pot return Boolean is
     (GEM.Getenv ("TIDES", "TABLE") = "MEEUS_JA_POT");

   procedure Lunar_RDB (JD : Long_Float; Dist_Km, Dec_Rad, Bet_Rad : out Long_Float) is
      T  : constant Long_Float := (JD - 2451545.0) / 36525.0;
      L  : constant Long_Float := 218.3164477 + (481267.88123421 + (-0.0015786 + (1.85584E-6 - 1.53388E-8 * T) * T) * T) * T;
      M  : constant Long_Float := 357.5291092 + (35999.0502909 + (-0.0001536 - 4.0833E-8 * T) * T) * T;
      Mm : constant Long_Float := 134.9633964 + (477198.8675055 + (0.0087414 + (1.43741E-6 - 6.7972E-8 * T) * T) * T) * T;
      DD : constant Long_Float := 297.8501921 + (445267.1114034 + (-1.8819E-3 + (1.831945E-6 - 8.84447E-9 * T) * T) * T) * T;
      FF : constant Long_Float := 93.272095 + (483202.0175233 + (-0.0036539 + (-2.8361E-7 + 1.15833E-9 * T) * T) * T) * T;
      A1 : constant Long_Float := 119.75 + 131.849 * T;
      A2 : constant Long_Float := 53.09 + 479264.290 * T;
      A3 : constant Long_Float := 313.45 + 481266.484 * T;
      Eps : constant Long_Float := (23.43929111 + (-0.0130041667 + (-1.638889E-7 + 5.036111E-7 * T) * T) * T) * D2R;
      E  : constant Long_Float := 1.0 - (0.002516 + 0.0000074 * T) * T;
      V  : constant Vals := (DD * D2R, M * D2R, Mm * D2R, FF * D2R, A1 * D2R, A2 * D2R, A3 * D2R, L * D2R);
      Lam : constant Long_Float := (L + Series (Lon, V, E, False)) * D2R;
      Bet : constant Long_Float := Series (Lat, V, E, True) * D2R;
      SDec : constant Long_Float := Sin (Bet) * Cos (Eps) + Cos (Bet) * Sin (Eps) * Sin (Lam);
   begin
      Dist_Km := 385000.56 + Series (Dist, V, E, False);
      Dec_Rad := Arcsin (Long_Float'Max (-1.0, Long_Float'Min (1.0, SDec)));
      Bet_Rad := Bet;
   end Lunar_RDB;

   procedure Lunar_RD (JD : Long_Float; Dist_Km, Dec_Rad : out Long_Float) is
      Dummy_Bet : Long_Float;
   begin
      Lunar_RDB (JD, Dist_Km, Dec_Rad, Dummy_Bet);
   end Lunar_RD;

   --  Mutable active constant vectors for TIDES=MEEUS_R3 (38) and TIDES=MEEUS_MAIN (39),
   --  initialized to the exact soi_fit.xlsm calibrated values.
   Meeus_R3_Def : constant LF_Vec (1 .. Meeus_R3_N) :=
     (1  => 0.771013509077864,       -- E7
      2  => 158.9446196496,          -- B15
      3  => -244.50332934900962,     -- B16
      4  => 136.89542749974723,      -- B17
      5  => 13.358874832847498,      -- B18
      6  => -1.2245051927634096,     -- B19
      7  => -12.070897961224615,     -- B20
      8  => -0.016847595473132356,   -- B21
      9  => -13.625301043886292,     -- B22
      10 => 0.15539924657547666,     -- B23
      11 => -3.498031759213168,      -- B24
      12 => -2.8172764932173724,     -- B25
      13 => 0.04970931002937495,     -- AE1
      14 => 2.282497477963423,       -- AF1
      15 => 17.70779530120601,       -- AG1
      16 => -2.4924831517050814,     -- AH1
      17 => 0.14351773633923084,     -- AK1
      18 => 1.5696848920602011,      -- AL1
      19 => 5.92424758072833,        -- AM1
      20 => -1.6783877819434254,     -- AN1
      21 => -0.20818060193097876, 22 => 0.20346211411573326,   -- M line 1
      23 => 0.7628675812690751,   24 => -0.9135683753753863,   -- M line 2
      25 => 0.9312731594903775,   26 => 0.5862185216590058,    -- M line 3
      27 => 0.6386881584884099,   28 => 0.04202357716880556,   -- N line 4
      29 => -0.3440687100388024,  30 => 0.28323967270072686,   -- O line 5
      31 => -0.06490360736764499, 32 => -2.001734699252108,    -- O line 6
      33 => -0.08353723311196568, 34 => 0.4093771059670214,    -- O line 7
      35 => -0.07445910646794361, 36 => 1.1132154105450178,    -- O line 8
      37 => 0.06556558666713623,  38 => -0.9594378256181005);  -- O line 9

   Meeus_Main_Def : constant LF_Vec (1 .. Meeus_Main_N) :=
     (1  => 0.37864651240678365,     -- E6
      2  => 0.501489340574798,       -- E7
      3  => -0.11978222498952128,    -- B10
      4  => -0.044264402543514214,   -- B11
      5  => -0.0608981045571754,     -- B12
      6  => 0.06183436020674421,     -- B13
      7  => 0.15358705794667118,     -- B14
      8  => -0.0008480606685126733,  -- C12
      9  => -0.005046470714538532,   -- C13
      10 => -0.0024281167193758156,  -- C14
      11 => 187.37864121403678,      -- B15
      12 => -276.1887341217514,      -- B16
      13 => 157.8539609746571,       -- B17
      14 => 14.467741721572507,      -- B18
      15 => -3.236677901708716,      -- B19
      16 => -10.97641881630289,      -- B20
      17 => 0.07623636289315217,     -- B21
      18 => -8.9281982633649,        -- B22
      19 => 0.049517817290362656,    -- B23
      20 => -2.0633998079790468,     -- B24
      21 => -3.0105549855742337,     -- B25
      22 => -0.15013807697506415, 23 => -0.3521854363780256,   -- M line 1
      24 => 0.33512855364313693,  25 => -1.1707810675079058,   -- M line 2
      26 => 0.384899344943814,    27 => 0.7459096018327581,    -- M line 3
      28 => 0.8467098008308904,   29 => -0.70984262771213,     -- N line 4
      30 => -0.40716098788372534, 31 => -0.9885849627163803,   -- O line 5
      32 => -0.02701563042121026, 33 => -0.5092431371510535,   -- O line 6
      34 => -0.02711191768202329, 35 => -0.5432607924699479,   -- O line 7
      36 => -0.011675757460572816, 37 => -0.2518445214267682,  -- O line 8
      38 => 0.1351031348963793,   39 => -0.5211249494230434);  -- O line 9

   --  TIDES=MEEUS_PM defaults: fitted to MEEUS_MAIN (default constants) on its May/June impulse samples,
   --  1850-2049, ephemeris only (experiments/Dec2026/meeus_daily/fit_meeus_pm.py, r = 0.971).
   Meeus_PM_Def : constant LF_Vec (1 .. Meeus_PM_N) :=
     (1  => 186.88899156454477,      -- B15
      2  => -272.6241035605015,      -- B16
      3  => 152.95223736144155,      -- B17
      4  => 19.828159301577205,      -- B18
      5  => -6.649501550319294,      -- B19
      6  => -13.098045553442123,     -- B20
      7  => 0.16162423214536534,     -- B21
      8  => -10.53927603844863,      -- B22
      9  => 0.01593482999350022,     -- B23
      10 => -2.8075046329765283,     -- B24
      11 => -3.105348583881034,      -- B25
      12 => -0.12497999026819967,    -- alpha  (declination weight inside the argument)
      13 => 1.1550388039171162,      -- bN     (18.6-yr nodal modulation amplitude)
      14 => -1.6013358339753712,     -- pN
      15 => 0.16042361934765592,     -- bP     (8.85-yr perigee modulation amplitude)
      16 => 1.8963851451938543,      -- pP
      17 => 0.8991622357953682,      -- k      (wavenumber of the expansion)
      18 => 0.7093868124383177,      -- c1     (linear M)
      19 => 0.9725532589401082,      -- c2     (linear N)
      20 => -0.20280713220892527,    -- c3     (sin k u)
      21 => -0.44894312672248055);   -- c4     (cos k u)

   --  TIDES=MEEUS_NA defaults: exact na_forcing.xlsm::main constants (51 params, 15 cosines).
   Meeus_NA_Def : constant LF_Vec (1 .. Meeus_NA_N) :=
     (1  => 1.4851558988529991,      -- E6
      2  => 0.4428853165272558,      -- E7
      3  => -0.014974265131187735,   -- B10
      4  => -0.005321017414142193,   -- B11
      5  => 0.03120132826162257,     -- B12
      6  => -0.0003717593441126838,  -- B13
      7  => -0.007208584912781791,   -- B14
      8  => -0.0006781505785764287,  -- C12
      9  => 9.47638468198453E-5,     -- C13
      10 => -0.0021030050752561978,  -- C14
      11 => -0.7719722405946013,     -- B15
      12 => -91.87194518328094,      -- B16
      13 => -25.053129707611337,     -- B17
      14 => -25.923818937674753,     -- B18
      15 => 88.9733224843182,        -- B19
      16 => -58.89179775358848,      -- B20
      17 => 0.19604551401198642,     -- B21
      18 => -5.733789071221471,      -- B22
      19 => 3.583615546236537,       -- B23
      20 => 5.236606716337047,       -- B24
      21 => -2.8489588748880905,     -- B25
      22 => -0.041108091569096145,  23 => 2.434248420749134,     -- M: Mm
      24 => -0.2598476311084349,    25 => 0.8260052448175177,    -- M: Mm+
      26 => 0.663880787580254,      27 => 3.610638823400686,     -- M: Mm-
      28 => -0.07650865369653796,   29 => 3.2744332606310675,    -- M: perigee
      30 => 0.05991686122507269,    31 => 6.709532587557774,     -- M: Mm2
      32 => 0.13128673599835575,    33 => -1.0001953669572266,   -- M: Mm-P
      34 => -0.03786732330014472,   35 => 1.783733035270187,     -- M: perigee/2
      36 => 1.0511878730279547,     37 => -0.5774571072078117,   -- N: nodal
      38 => 1.1197947173040974,     39 => 3.732618657570636,     -- N: Mf
      40 => -4.580224860934301,     41 => -1.5738947165009913,   -- N: nodal/2
      42 => -0.037024740167137575,  43 => -0.16477964374298582,  -- N: Drac
      44 => 10.113315771399026,     45 => -0.05238501985224646,  -- N: evective
      46 => -1.2676819045511691,    47 => -0.14361646745926113,  -- N: tropical
      48 => 12.639473830053237,     49 => 6.157020960391411,     -- O: Mf'
      50 => 0.11177835303263635,    51 => 4.4682165517721995,    -- O: Mt
      52 => 0.0,                    53 => 0.0);                  -- N: draconic 27.212 d (SOI sheet; 0 = main/AMO)

   --  TIDES=MEEUS_NA43 defaults: pruned 43-constant na_forcing front end (drops the 4 low-amplitude
   --  M cosines Mm, Mm2, Mm-P, perigee/2), refitted on NINO3.4 1882-2000 only.
   Meeus_NA43_Def : constant LF_Vec (1 .. Meeus_NA43_N) :=
     (1  => 1.7132690410962232,      -- E6
      2  => 0.46660451183358637,     -- E7
      3  => -0.016953162343247046,   -- B10
      4  => -0.006885175144586974,   -- B11
      5  => 0.03222364868538943,     -- B12
      6  => -0.0005231940768707272,  -- B13
      7  => -0.008689134583692736,   -- B14
      8  => -0.0007538139933752446,  -- C12
      9  => 0.00014892369567716515,  -- C13
      10 => -0.0030852427989101665,  -- C14
      11 => -0.7648761360315768,     -- B15
      12 => -82.26721077007285,      -- B16
      13 => -24.05944636786776,      -- B17
      14 => -25.763067691085453,     -- B18
      15 => 90.25958718139302,       -- B19
      16 => -59.502674301862136,     -- B20
      17 => 0.13609186264747428,     -- B21
      18 => -5.693325406234597,      -- B22
      19 => 3.5900483623531603,      -- B23
      20 => 5.29636434771302,        -- B24
      21 => -2.8473089291386535,     -- B25
      22 => -0.06828493365795203,   23 => 3.3427170402474315,    -- M: perigee
      24 => -0.24672579515670343,   25 => 0.8204092983884498,    -- M: Mm+
      26 => 0.6068552630010522,     27 => 3.6246998701991666,    -- M: Mm-
      28 => 1.1340339477292445,     29 => -0.5167956980720675,   -- N: nodal
      30 => 0.9724429464979588,     31 => 3.174064587348804,     -- N: Mf
      32 => -4.742349338091254,     33 => -1.5499708052671328,   -- N: nodal/2
      34 => -0.01398379490070733,   35 => 3.066670777937979,     -- N: Drac
      36 => 10.1140344173217,       37 => -0.05844215304308662,  -- N: evective
      38 => -1.443547706499699,     39 => -0.16974761385246487,  -- N: tropical
      40 => 13.608284634152918,     41 => 6.146293562795148,     -- O: Mf'
      42 => 0.1110036957886048,     43 => 5.094056655580993);    -- O: Mt

   --  TIDES=MEEUS_JA defaults: 31-constant bounded 2-harmonic Jacobi-Anger + 6 cosines
   --  (YR_NA = 365.2374649700474 d/yr), refined on 1882-2000 IP5 (NINO3.4, SOI, PDO, IODW-2m, IODE-6m).
   --  2026-12-16: relaxed (REFINE_MEEUS, lam 0.02) on a 2-leg NINO3.4 + NINO4 fit trained on 1880-2000 only
   --  (experiments/Dec2026/nino34_nino4_ja/N2_1880_RELAX). With frozen forcing it raised the 2000+ holdout r
   --  on 14 of 15 Indo-Pacific legs vs the previous JA_DEEP_L002 values (crosscheck_relaxed.json). The
   --  previous values are kept below as Meeus_JA_Deep_L002 for reference.
   Meeus_JA_Def : constant LF_Vec (1 .. Meeus_JA_N) :=
     (1  => 12.5623524344689,        -- B15
      2  => -26.8473322996531,       -- B16
      3  => 8.57945960576073,        -- B17
      4  => -37.1901242422007,       -- B18
      5  => 137.416016704305,        -- B19
      6  => -86.9648140886941,       -- B20
      7  => -12.3530111020222,       -- B22
      8  => 3.23215605319112,        -- B23
      9  => 4.99956577139503,        -- B24
      10 => -3.00697288847399,       -- B25
      11 => 61.5761751806147,        -- c0
      12 => 0.853441874219326,       -- aN1
      13 => 1.56444316025513,        -- kM
      14 => 0.47319886793987,        -- pM1
      15 => -0.18081339256094,       -- aN2
      16 => 0.560699358158393,       -- pM2
      17 => 143.631706487927,        -- aM
      18 => 0.65767400926063,        -- k2
      19 => -1.02957829516671,       -- p0
      20 => 12.7281825760456, 21 => 6.13658115363129,  -- O: cos 13.634 d (Mf+N)
      22 => 6.38210026091797, 23 => -0.0267256679708579,  -- N: cos 27.093 d
      24 => 0.0612153748910504, 25 => 3.40113630748909,  -- M: cos 27.444 d (Mm+N)
      26 => -2.96641967006887, 27 => -1.48456916372065,  -- N: cos 9.30 yr (2N)
      28 => -0.0215759225203835, 29 => 1.45599751882035,  -- M: cos 27.667 d (Mm-N)
      30 => 1.86675477296349, 31 => -1.79689229762338,    -- N: cos 18.60 yr (N)
      32 => 0.0, 33 => 0.0,                                -- O: cos 9.133 d (Mt, off for IP)
      34 => 0.0, 35 => 5.95850805533569);                  -- N: cos 27.2122 d (drac, Row 41)

   --  Previous MEEUS_JA defaults (JA_DEEP_L002, 5-leg Indo-Pacific REFINE_MEEUS on 1882-2000); not used.
   Meeus_JA_Deep_L002 : constant LF_Vec (1 .. Meeus_JA_N) :=
     (1  => 12.4965222704227,        -- B15
      2  => -26.7900621775724,       -- B16
      3  => 8.48648291610214,        -- B17
      4  => -37.2184414207416,       -- B18
      5  => 137.364817100887,        -- B19
      6  => -86.887173581411,        -- B20
      7  => -12.373156473948,        -- B22
      8  => 3.23209611504824,        -- B23
      9  => 5.01054776347094,        -- B24
      10 => -3.00779666382837,       -- B25
      11 => 61.5020358537703,        -- c0
      12 => 0.852021155462213,       -- aN1
      13 => 1.54921159713363,        -- kM
      14 => 0.475892336638067,       -- pM1
      15 => -0.181527849315852,      -- aN2
      16 => 0.564259930561518,       -- pM2
      17 => 143.363113246762,        -- aM
      18 => 0.652681844617551,       -- k2
      19 => -1.0301258384154,        -- p0
      20 => 12.6877563424028,        21 => 6.1343399612132,      -- O: Mf'
      22 => 6.42079549706189,        23 => -0.028394215328532,   -- N: evective
      24 => 0.0605590544794546,      25 => 3.41875196636101,     -- M: Mm-
      26 => -2.99365838208853,       27 => -1.49776693729702,    -- N: nodal/2
      28 => -0.0219104180377183,     29 => 1.47032964027696,     -- M: Mm+
      30 => 1.89755969001511,        31 => -1.8031996612996,     -- N: nodal
      32 => 0.0,                     33 => 0.0,                  -- O: Mt (off)
      34 => 0.0,                     35 => 5.95850805533569);    -- N: drac (27.2122 d)
   pragma Unreferenced (Meeus_JA_Deep_L002);

   --  TIDES=MEEUS_JA_EXYR defaults: same 31-constant bounded Jacobi-Anger form using the exact
   --  tropical year (365.242189 d/yr, zero clock detuning), fitted on 1882-2000 only.
   Meeus_JA_ExYr_Def : constant LF_Vec (1 .. Meeus_JA_N) :=
     (1  => 11.996537524444722,      -- B15
      2  => -26.051591429387273,     -- B16
      3  => 8.035458693663921,       -- B17
      4  => -28.92215627031387,      -- B18
      5  => 122.180079690943,        -- B19
      6  => -72.5928168624264,       -- B20
      7  => -9.86895552982376,       -- B22
      8  => 3.2600484860145684,      -- B23
      9  => 4.4377900429741475,      -- B24
      10 => -2.985179822897468,      -- B25
      11 => 101.30657008166123,      -- c0
      12 => 0.8925710637062727,      -- aN1
      13 => 1.5213218255739998,      -- kM
      14 => 0.46257713442705145,     -- pM1
      15 => -0.18008691316154635,    -- aN2
      16 => 0.5393329072852349,      -- pM2
      17 => 198.76080855742626,      -- aM
      18 => 0.6290014885679361,      -- k2
      19 => -1.107594442146755,      -- p0
      20 => 12.479661937753322,     21 => 8.213564710656906,     -- O: Mf'
      22 => -5.635882054584266,     23 => 0.9645179581016594,    -- N: evective
      24 => 0.0776925184861563,     25 => 1.3854173785370014,    -- M: Mm-
      26 => -2.6752129888282377,    27 => -1.573989332783652,    -- N: nodal/2
      28 => -0.020862458732154303,  29 => -0.7644147402499892,   -- M: Mm+
      30 => 2.5751969382443507,     31 => -2.0238992160814204,   -- N: nodal
      32 => 0.0,                    33 => 0.0,                   -- O: Mt (off)
      34 => 0.0,                    35 => 5.95850805533569);     -- N: drac (27.2122 d)

   --  TIDES=MEEUS_JA_PA defaults: 31-constant bounded Jacobi-Anger jointly optimized across
   --  7 strategic Pacific-Atlantic legs (NINO3.4, NINO4, SOI, PDO, IODW-2m, TNA-5m, AMO-6m)
   --  on 1882-2000 only, paired with merged ocean memory (ma=0.010, mp=+0.00419, k=[0.775, 3.782]).
   Meeus_JA_PA_Def : constant LF_Vec (1 .. Meeus_JA_N) :=
     (1  => 11.7622755384907,        -- B15
      2  => -25.0505887594365,       -- B16
      3  => 8.06368437465891,        -- B17
      4  => -36.9955605773638,       -- B18
      5  => 137.448584429199,        -- B19
      6  => -86.9350168606999,       -- B20
      7  => -12.3973891271157,       -- B22
      8  => 3.22838429902911,        -- B23
      9  => 4.99847724626754,        -- B24
      10 => -3.01258765781437,       -- B25
      11 => 59.8584440147493,        -- c0
      12 => 0.857958800493567,       -- aN1
      13 => 1.67044821110638,        -- kM
      14 => 0.482938205044425,       -- pM1
      15 => -0.181216070470374,      -- aN2
      16 => 0.584638649133936,       -- pM2
      17 => 143.610374489393,        -- aM
      18 => 0.722117468106408,       -- k2
      19 => -1.03047375473054,       -- p0
      20 => 12.5392998270209,        21 => 6.14121464995784,     -- O: Mf'
      22 => 6.48893391251672,        23 => -0.0331157085989423,  -- N: evective
      24 => 0.0561422224818909,      25 => 3.38466437487217,     -- M: Mm-
      26 => -2.97388459248805,       27 => -1.51222115457511,    -- N: nodal/2
      28 => -0.020484776042412,      29 => 1.49321228295496,     -- M: Mm+
      30 => 1.80838106614273,        31 => -1.82255699085387,    -- N: nodal
      32 => 0.0,                     33 => 0.0,                  -- O: Mt (off)
      34 => 0.0,                     35 => 5.95850805533569);    -- N: drac (27.2122 d)

   --  TIDES=MEEUS_JA_AMO defaults: 54-constant bounded 3-harmonic Jacobi-Anger + N^2 + 14 lunar
   --  cosines (no M^2..M^4 blowup, no B21 |sin dec| kink, no N:Drac), reproducing
   --  na_forcing.xlsm::AMO O(t) and integrated R(t) to r(O)=0.999989, r(R)=0.999988 (rms=0.0034)
   --  for simultaneous multidecadal and rapid-excursion matching of amo_ersst_vo.dat.
   Meeus_JA_AMO_Def : constant LF_Vec (1 .. Meeus_JA_AMO_N) :=
     ( 1 => -0.637863522856081,       2 => -25.7091623794012,
       3 => -49.0993434913099,        4 => -12.4572073523067,
       5 => 63.2273985020356,         6 => -51.4283668344145,
       7 => -4.8929183352957,         8 => 3.43778312860721,
       9 => 4.38033897348478,        10 => -2.88258633256362,
      11 => -84.7237860578976,       12 => 102.845453340215,
      13 => 0.0416644881580956,      14 => -0.272193238799128,
      15 => -161.6897399845,         16 => -0.140125773518952,
      17 => 61.6554788673824,        18 => -0.0907336722724856,
      19 => 99.2563129530348,        20 => 0.0655078985407392,
      21 => 2.79277662227042,        22 => -116.223006131432,
      23 => -2.0702228010837,        24 => 51.2454820624522,
      25 => -1.59680426002378,       26 => -0.0005552915292142,
      27 => 6.74542645861533,        28 => 6.1580817126727,
      29 => 0.332018292754326,       30 => 4.09826240872977,
      31 => 8.14552829196013,        32 => -0.216425833841738,
      33 => 1.03747774970232,        34 => 4.06304899094233,
      35 => -4.56675096291582,       36 => -1.31223853111079,
      37 => -0.332157283219868,      38 => 1.47182990352307,
      39 => 1.51554676746171,        40 => -0.40866001446677,
      41 => -0.138986958168224,      42 => 2.07366976515487,
      43 => -0.232095107308179,      44 => 3.52909443682659,
      45 => 0.215200597427427,       46 => 7.66758672492022,
      47 => 0.142920761070823,       48 => -1.40738285299755,
      49 => -0.124677082191999,      50 => 1.25134240760974,
      51 => -1.00480743033162,       52 => 6.44890627781248,
      53 => -3.63770065953803,       54 => -0.465647070975834,
      55 => 0.0,                     56 => 5.95850805533569);    -- N: drac (27.2122 d)

   Meeus_R3_Cur      : LF_Vec (1 .. Meeus_R3_N)   := Meeus_R3_Def;
   Meeus_Main_Cur    : LF_Vec (1 .. Meeus_Main_N) := Meeus_Main_Def;
   Meeus_PM_Cur      : LF_Vec (1 .. Meeus_PM_N)   := Meeus_PM_Def;
   Meeus_NA_Cur      : LF_Vec (1 .. Meeus_NA_N)   := Meeus_NA_Def;
   Meeus_NA43_Cur    : LF_Vec (1 .. Meeus_NA43_N) := Meeus_NA43_Def;
   Meeus_JA_Cur      : LF_Vec (1 .. Meeus_JA_N)   := Meeus_JA_Def;
   Meeus_JA_ExYr_Cur : LF_Vec (1 .. Meeus_JA_N)   := Meeus_JA_ExYr_Def;
   Meeus_JA_PA_Cur   : LF_Vec (1 .. Meeus_JA_N)   := Meeus_JA_PA_Def;
   Meeus_JA_AMO_Cur  : LF_Vec (1 .. Meeus_JA_AMO_N) := Meeus_JA_AMO_Def;
   --  TIDES=MEEUS_JA_POT defaults: 31-constant pure-dLOD tropical-longitude (L = F + N)
   --  zonal tidal potential V(t) (r(V, dLOD) = +0.9694, zero climate data used).
   Meeus_JA_Pot_Def  : constant LF_Vec (1 .. Meeus_JA_Pot_N) := (
       1 => -9.379159643537E-05,  2 => +1.840297760142E-01,  3 => -2.553934866224E-01,  4 => +7.635671025766E-02,
       5 => -1.048075865329E-01,  6 => +6.290753609680E-03,  7 => -9.066007695575E-03,  8 => +2.603529557102E-02,
       9 => -8.157365930151E-02, 10 => -1.009618905790E-03, 11 => +4.042745830050E-03, 12 => -3.993292427332E-03,
      13 => +6.375368492846E-03, 14 => +6.891807873112E-02, 15 => -4.990686722035E-02, 16 => +2.864687788830E-02,
      17 => -2.096930425483E-02, 18 => +1.450626347418E-02, 19 => -2.053663165811E-02, 20 => +3.538197269494E-03,
      21 => -1.490979533531E-02, 22 => -1.295380363353E-03, 23 => +4.777075047638E-03, 24 => +1.404140914668E-02,
      25 => -4.901410762688E-03, 26 => +2.010845380677E-02, 27 => -1.283989294413E-02, 28 => +6.016283915574E-03,
      29 => -1.121132789678E-02, 30 => +6.647511873415E-04, 31 => -4.106458105901E-04);
   Meeus_JA_Pot_Cur  : LF_Vec (1 .. Meeus_JA_Pot_N) := Meeus_JA_Pot_Def;
   Meeus_Mod      : Boolean := False;

   --  Ephemeris cache for Lunar_RD (K_Arr = Dist_Km / 400_000, Dec_Arr = Dec_Rad)
   --  so perturbing the 38/39 Meeus constants during REFINE_MEEUS=TRUE avoids
   --  re-evaluating the 174-term Meeus Ch. 47 trigonometric series.
   type LF_Vec_Acc is access LF_Vec;
   --  Lunar distance K (= km / 400000) and declination on the time grid T, with one extra sample at each end
   --  (index T'First - 1 .. T'Last + 1). Several threads evaluate the forcing at once (one per leg in the global
   --  search), often on different grids (legs of different length or shifted), so the cache is a protected store
   --  of per-grid entries. An entry is never modified once built and never freed, so a caller can keep using the
   --  vectors it was handed even after the entry is replaced. (Before 2026-12-16 a single shared entry was
   --  rebuilt in place, and a leg reading it while another leg rebuilt it for a different grid failed with
   --  CONSTRAINT_ERROR, which made every global search with unequal leg grids score -inf.)
   type RD_Pair is record
      K, Dec : LF_Vec_Acc;
   end record;

   function Compute_RD (T : LF_Vec; Yr_Days : Long_Float) return RD_Pair is
      First : constant Integer := T'First;
      Last  : constant Integer := T'Last;
      Dt : constant Long_Float :=
        (if Last > First then T (First + 1) - T (First) else 1.0 / 12.0);
      R : constant RD_Pair := (K   => new LF_Vec (First - 1 .. Last + 1),
                               Dec => new LF_Vec (First - 1 .. Last + 1));
      Ephem_File : constant String := GEM.Getenv ("MEEUS_EPHEM_FILE", "");
      Ti, JD, Dist_Km, Dec_Rad : Long_Float;
   begin
      if Ephem_File /= "" then
         --  Load exact (date, lunar_dist_km, lunar_decl_rad) CSV from na_forcing.xlsm so
         --  high-k windings (k~136, k~299) have zero ephemeris phase drift vs Excel.
         declare
            Max_Rows : constant := 8192;
            ET, EK, ED : array (1 .. Max_Rows) of Long_Float;
            NE : Natural := 0;
            F_In : Ada.Text_IO.File_Type;
            Line : String (1 .. 256);
            Len  : Natural;
            C1, C2 : Natural;
         begin
            Ada.Text_IO.Open (F_In, Ada.Text_IO.In_File, Ephem_File);
            while not Ada.Text_IO.End_Of_File (F_In) and then NE < Max_Rows loop
               Ada.Text_IO.Get_Line (F_In, Line, Len);
               if Len > 0 and then (Line (1) in '0' .. '9' or else Line (1) = '-') then
                  C1 := Ada.Strings.Fixed.Index (Line (1 .. Len), ",");
                  if C1 > 0 then
                     C2 := Ada.Strings.Fixed.Index (Line (C1 + 1 .. Len), ",");
                     if C2 > 0 then
                        NE := NE + 1;
                        ET (NE) := Long_Float'Value (Line (1 .. C1 - 1));
                        EK (NE) := Long_Float'Value (Line (C1 + 1 .. C2 - 1)) / 400_000.0;
                        ED (NE) := Long_Float'Value (Line (C2 + 1 .. Len));
                     end if;
                  end if;
               end if;
            end loop;
            Ada.Text_IO.Close (F_In);
            if NE >= 2 then
               for I in First - 1 .. Last + 1 loop
                  if I = First - 1 then
                     Ti := T (First) - Dt;
                  elsif I = Last + 1 then
                     Ti := T (Last) + Dt;
                  else
                     Ti := T (I);
                  end if;
                  if Ti <= ET (1) then
                     R.K (I) := EK (1); R.Dec (I) := ED (1);
                  elsif Ti >= ET (NE) then
                     R.K (I) := EK (NE); R.Dec (I) := ED (NE);
                  else
                     declare
                        Lo : Positive := 1;
                        Hi : Positive := NE;
                        Mid : Positive;
                        Frac : Long_Float;
                     begin
                        while Hi - Lo > 1 loop
                           Mid := (Lo + Hi) / 2;
                           if ET (Mid) <= Ti then
                              Lo := Mid;
                           else
                              Hi := Mid;
                           end if;
                        end loop;
                        Frac := (Ti - ET (Lo)) / Long_Float'Max (ET (Hi) - ET (Lo), 1.0E-12);
                        R.K (I)   := EK (Lo) + Frac * (EK (Hi) - EK (Lo));
                        R.Dec (I) := ED (Lo) + Frac * (ED (Hi) - ED (Lo));
                     end;
                  end if;
               end loop;
               return R;
            end if;
         exception
            when others =>
               if Ada.Text_IO.Is_Open (F_In) then
                  Ada.Text_IO.Close (F_In);
               end if;
         end;
      end if;
      for I in First - 1 .. Last + 1 loop
         if I = First - 1 then
            Ti := T (First) - Dt;
         elsif I = Last + 1 then
            Ti := T (Last) + Dt;
         else
            Ti := T (I);
         end if;
         JD := 2451544.5 + (Ti - 2000.0) * Yr_Days;
         Lunar_RD (JD, Dist_Km, Dec_Rad);
         R.K (I)   := Dist_Km / 400_000.0;
         R.Dec (I) := Dec_Rad;
      end loop;
      return R;
   end Compute_RD;

   RD_Slots : constant := 16;
   type RD_Entry is record
      First, Last : Integer := 1;
      T0, T1, Yr  : Long_Float := 0.0;
      Data        : RD_Pair := (null, null);
   end record;
   type RD_Entries is array (1 .. RD_Slots) of RD_Entry;

   protected RD_Store is
      procedure Get (T : LF_Vec; Yr_Days : Long_Float; R : out RD_Pair);
   private
      Entries : RD_Entries;
      Next    : Positive := 1;
   end RD_Store;

   protected body RD_Store is
      procedure Get (T : LF_Vec; Yr_Days : Long_Float; R : out RD_Pair) is
      begin
         for E of Entries loop
            if E.Data.K /= null and then E.First = T'First and then E.Last = T'Last
              and then abs (E.T0 - T (T'First)) < 1.0E-12 and then abs (E.T1 - T (T'Last)) < 1.0E-12
              and then E.Yr = Yr_Days
            then
               R := E.Data;
               return;
            end if;
         end loop;
         R := Compute_RD (T, Yr_Days);
         Entries (Next) := (T'First, T'Last, T (T'First), T (T'Last), Yr_Days, R);
         Next := (if Next = RD_Slots then 1 else Next + 1);
      end Get;
   end RD_Store;

   function Get_RD (T : LF_Vec) return RD_Pair is
      --  MEEUS_CLOCK (days, default 0 = unchanged): added to the 365.25 d per decimal year used to map the
      --  data's time axis onto the lunar ephemeris. A forcing-side "wrong clock" null for the MEEUS tides:
      --  YEAR does not reach this path, so the ephemeris drifts against the calendar only through this term.
      Yr_Days : constant Long_Float := 365.25 + GEM.Getenv ("MEEUS_CLOCK", 0.0);
      R : RD_Pair;
   begin
      RD_Store.Get (T, Yr_Days, R);
      return R;
   end Get_RD;

   function Meeus_Param_Count return Natural is
   begin
      if Meeus_R3 then
         return Meeus_R3_N;
      elsif Meeus_Main then
         return Meeus_Main_N;
      elsif Meeus_PM then
         return Meeus_PM_N;
      elsif Meeus_NA then
         return Meeus_NA_N;
      elsif Meeus_NA43 then
         return Meeus_NA43_N;
      elsif Meeus_JA or else Meeus_JA_ExYr or else Meeus_JA_PA then
         return Meeus_JA_N;
      elsif Meeus_JA_AMO then
         return Meeus_JA_AMO_N;
      elsif Meeus_JA_Pot then
         return Meeus_JA_Pot_N;
      else
         return 0;
      end if;
   end Meeus_Param_Count;

   Loaded_Set : Boolean := False;
   Loaded_N   : Natural := 0;
   Loaded_Vec : LF_Vec (1 .. 64) := (others => 0.0);

   procedure Note_Meeus_Loaded (P : LF_Vec) is
   begin
      if not Loaded_Set and then P'Length <= Loaded_Vec'Length then
         Loaded_N := P'Length;
         Loaded_Vec (1 .. Loaded_N) := P;
         Loaded_Set := True;
      end if;
   end Note_Meeus_Loaded;

   function Meeus_Anchor return LF_Vec is
   begin
      if Loaded_Set and then GEM.Getenv ("REFINE_MEEUS_ANCHOR", "DEFAULT") = "LOADED" then
         return Loaded_Vec (1 .. Loaded_N);
      else
         return Meeus_Defaults;
      end if;
   end Meeus_Anchor;

   function Meeus_Defaults return LF_Vec is
   begin
      if Meeus_R3 then
         return Meeus_R3_Def;
      elsif Meeus_Main then
         return Meeus_Main_Def;
      elsif Meeus_PM then
         return Meeus_PM_Def;
      elsif Meeus_NA then
         return Meeus_NA_Def;
      elsif Meeus_NA43 then
         return Meeus_NA43_Def;
      elsif Meeus_JA then
         return Meeus_JA_Def;
      elsif Meeus_JA_ExYr then
         return Meeus_JA_ExYr_Def;
      elsif Meeus_JA_PA then
         return Meeus_JA_PA_Def;
      elsif Meeus_JA_AMO then
         return Meeus_JA_AMO_Def;
      elsif Meeus_JA_Pot then
         return Meeus_JA_Pot_Def;
      else
         return (1 .. 0 => 0.0);
      end if;
   end Meeus_Defaults;

   function Get_Meeus_Params return LF_Vec is
   begin
      if Meeus_R3 then
         return Meeus_R3_Cur;
      elsif Meeus_Main then
         return Meeus_Main_Cur;
      elsif Meeus_PM then
         return Meeus_PM_Cur;
      elsif Meeus_NA then
         return Meeus_NA_Cur;
      elsif Meeus_NA43 then
         return Meeus_NA43_Cur;
      elsif Meeus_JA then
         return Meeus_JA_Cur;
      elsif Meeus_JA_ExYr then
         return Meeus_JA_ExYr_Cur;
      elsif Meeus_JA_PA then
         return Meeus_JA_PA_Cur;
      elsif Meeus_JA_AMO then
         return Meeus_JA_AMO_Cur;
      elsif Meeus_JA_Pot then
         return Meeus_JA_Pot_Cur;
      else
         return (1 .. 0 => 0.0);
      end if;
   end Get_Meeus_Params;

   procedure Set_Meeus_Params (P : LF_Vec) is
   begin
      if Meeus_R3 and then P'Length = Meeus_R3_N then
         for I in 1 .. Meeus_R3_N loop
            Meeus_R3_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      elsif Meeus_Main and then P'Length = Meeus_Main_N then
         for I in 1 .. Meeus_Main_N loop
            Meeus_Main_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      elsif Meeus_PM and then P'Length = Meeus_PM_N then
         for I in 1 .. Meeus_PM_N loop
            Meeus_PM_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      elsif Meeus_NA and then (P'Length = Meeus_NA_N or else P'Length = Meeus_NA_N - 2) then
         --  a legacy 51-value meeus_c leaves the draconic cosine (52, 53) at its default, 0
         for I in 1 .. P'Length loop
            Meeus_NA_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      elsif Meeus_NA43 and then P'Length = Meeus_NA43_N then
         for I in 1 .. Meeus_NA43_N loop
            Meeus_NA43_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      elsif Meeus_JA and then (P'Length = Meeus_JA_N or else P'Length = Meeus_JA_N - 2) then
         for I in 1 .. P'Length loop
            Meeus_JA_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      elsif Meeus_JA_ExYr and then (P'Length = Meeus_JA_N or else P'Length = Meeus_JA_N - 2) then
         for I in 1 .. P'Length loop
            Meeus_JA_ExYr_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      elsif Meeus_JA_PA and then (P'Length = Meeus_JA_N or else P'Length = Meeus_JA_N - 2) then
         for I in 1 .. P'Length loop
            Meeus_JA_PA_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      elsif Meeus_JA_AMO and then (P'Length = Meeus_JA_AMO_N or else P'Length = Meeus_JA_AMO_N - 2) then
         for I in 1 .. P'Length loop
            Meeus_JA_AMO_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      elsif Meeus_JA_Pot and then P'Length = Meeus_JA_Pot_N then
         for I in 1 .. Meeus_JA_Pot_N loop
            Meeus_JA_Pot_Cur (I) := P (P'First + I - 1);
         end loop;
         Meeus_Mod := True;
      end if;
   end Set_Meeus_Params;

   function Meeus_Params_Modified return Boolean is (Meeus_Mod);

   --  Names of the meeus_c constants, in position order, one ';'-separated list per TIDES mode.
   --  "M", "N", "L", "O" refer to the quantities inside the series functions below: M = 3-point stencil on
   --  K = lunar distance / 400000 km (minus E9), N = 3-point stencil on L(dec), L = declination shape, O = output.
   --  "u", "k", "out" (MEEUS_PM) and "V" (MEEUS_JA_POT) likewise. Spreadsheet cell names (B15, E6, ...) are kept
   --  where the constant came from soi_fit.xlsm. Periods are those of the fixed cosine frequencies in the code.
   --  These are written next to "meeus_c" in lt.exe.p as "meeus_c_names" (documentation only; never read back).
   Meeus_R3_Names : constant String :=
     "E7 O: N;B15 M: K(t-1mo) weight;B16 M: K(t) weight;B17 M: K(t+1mo) weight;"
     & "B18 N: L(t-1mo) weight;B19 N: L(t) weight;B20 N: L(t+1mo) weight;B21 L: |sin dec| amp;"
     & "B22 L: cos(dec) amp;B23 L: cos(dec) phase;B24 L: cos(2 dec) amp;B25 L: cos(2 dec) phase;"
     & "AE1 O: power term 1 scale;AF1 O: power term 1 amp (times N);AG1 O: power term 1 exponent;"
     & "AH1 O: power term 1 M offset;AK1 O: power term 2 scale;AL1 O: power term 2 amp;"
     & "AM1 O: power term 2 exponent;AN1 O: power term 2 M offset;M: cos 8.85 yr (p) amp;"
     & "M: cos 8.85 yr (p) phase;M: cos 27.666 d (Mm-N) amp;M: cos 27.666 d (Mm-N) phase;"
     & "M: cos 27.443 d (Mm+N) amp;M: cos 27.443 d (Mm+N) phase;N: cos 18.60 yr (N) amp;"
     & "N: cos 18.60 yr (N) phase;O: cos 18.60 yr (N) amp;O: cos 18.60 yr (N) phase;"
     & "O: cos 5.997 yr (p+N) amp;O: cos 5.997 yr (p+N) phase;O: cos 16.885 yr (p-N) amp;"
     & "O: cos 16.885 yr (p-N) phase;O: cos 9.30 yr (2N) amp;O: cos 9.30 yr (2N) phase;"
     & "O: cos 8.85 yr (p) amp;O: cos 8.85 yr (p) phase";
   Meeus_Main_Names : constant String :=
     "E6 O: M;E7 O: N;B10 O: M*N;B11 O: M^2*N;B12 O: M^2;B13 O: M^3*N;B14 O: M^3;C12 O: N^2;"
     & "C13 O: M^4*N;C14 O: M^4;B15 M: K(t-1mo) weight;B16 M: K(t) weight;B17 M: K(t+1mo) weight;"
     & "B18 N: L(t-1mo) weight;B19 N: L(t) weight;B20 N: L(t+1mo) weight;B21 L: |sin dec| amp;"
     & "B22 L: cos(dec) amp;B23 L: cos(dec) phase;B24 L: cos(2 dec) amp;B25 L: cos(2 dec) phase;"
     & "M: cos 8.85 yr (p) amp;M: cos 8.85 yr (p) phase;M: cos 27.666 d (Mm-N) amp;"
     & "M: cos 27.666 d (Mm-N) phase;M: cos 27.443 d (Mm+N) amp;M: cos 27.443 d (Mm+N) phase;"
     & "N: cos 18.60 yr (N) amp;N: cos 18.60 yr (N) phase;O: cos 18.60 yr (N) amp;"
     & "O: cos 18.60 yr (N) phase;O: cos 5.997 yr (p+N) amp;O: cos 5.997 yr (p+N) phase;"
     & "O: cos 16.885 yr (p-N) amp;O: cos 16.885 yr (p-N) phase;O: cos 9.30 yr (2N) amp;"
     & "O: cos 9.30 yr (2N) phase;O: cos 8.85 yr (p) amp;O: cos 8.85 yr (p) phase";
   Meeus_PM_Names : constant String :=
     "B15 M: K(t-1mo) weight;B16 M: K(t) weight;B17 M: K(t+1mo) weight;B18 N: L(t-1mo) weight;"
     & "B19 N: L(t) weight;B20 N: L(t+1mo) weight;B21 L: |sin dec| amp;B22 L: cos(dec) amp;"
     & "B23 L: cos(dec) phase;B24 L: cos(2 dec) amp;B25 L: cos(2 dec) phase;"
     & "u: alpha (N in argument);u: cos 18.61 yr (N) amp;u: cos 18.61 yr (N) phase;"
     & "u: cos 8.847 yr (p) amp;u: cos 8.847 yr (p) phase;k: wavenumber of sin/cos(k u);"
     & "out: M weight;out: N weight;out: sin(k u) weight;out: cos(k u) weight";
   Meeus_NA_Names : constant String :=
     "E6 O: M;E7 O: N;B10 O: M*N;B11 O: M^2*N;B12 O: M^2;B13 O: M^3*N;B14 O: M^3;C12 O: N^2;"
     & "C13 O: M^4*N;C14 O: M^4;B15 M: K(t-1mo) weight;B16 M: K(t) weight;B17 M: K(t+1mo) weight;"
     & "B18 N: L(t-1mo) weight;B19 N: L(t) weight;B20 N: L(t+1mo) weight;B21 L: |sin dec| amp;"
     & "B22 L: cos(dec) amp;B23 L: cos(dec) phase;B24 L: cos(2 dec) amp;B25 L: cos(2 dec) phase;"
     & "M: cos 27.555 d (Mm) amp;M: cos 27.555 d (Mm) phase;M: cos 27.666 d (Mm-N) amp;"
     & "M: cos 27.666 d (Mm-N) phase;M: cos 27.443 d (Mm+N) amp;M: cos 27.443 d (Mm+N) phase;"
     & "M: cos 8.85 yr (p) amp;M: cos 8.85 yr (p) phase;M: cos 13.777 d (2Mm) amp;"
     & "M: cos 13.777 d (2Mm) phase;M: cos 27.792 d (Mm-p) amp;M: cos 27.792 d (Mm-p) phase;"
     & "M: cos 4.425 yr (2p) amp;M: cos 4.425 yr (2p) phase;N: cos 18.60 yr (N) amp;"
     & "N: cos 18.60 yr (N) phase;N: cos 13.661 d (Mf) amp;N: cos 13.661 d (Mf) phase;"
     & "N: cos 9.30 yr (2N) amp;N: cos 9.30 yr (2N) phase;N: cos 13.606 d (Mf+2N) amp;"
     & "N: cos 13.606 d (Mf+2N) phase;N: cos 27.093 d (Mm+2p) amp;N: cos 27.093 d (Mm+2p) phase;"
     & "N: cos 27.322 d (Mm+p, tropical month) amp;N: cos 27.322 d (Mm+p, tropical month) phase;"
     & "O: cos 13.634 d (Mf+N) amp;O: cos 13.634 d (Mf+N) phase;O: cos 9.133 d (Mt) amp;"
     & "O: cos 9.133 d (Mt) phase;N: cos 27.212 d (draconic) amp;N: cos 27.212 d (draconic) phase";
   Meeus_NA43_Names : constant String :=
     "E6 O: M;E7 O: N;B10 O: M*N;B11 O: M^2*N;B12 O: M^2;B13 O: M^3*N;B14 O: M^3;C12 O: N^2;"
     & "C13 O: M^4*N;C14 O: M^4;B15 M: K(t-1mo) weight;B16 M: K(t) weight;B17 M: K(t+1mo) weight;"
     & "B18 N: L(t-1mo) weight;B19 N: L(t) weight;B20 N: L(t+1mo) weight;B21 L: |sin dec| amp;"
     & "B22 L: cos(dec) amp;B23 L: cos(dec) phase;B24 L: cos(2 dec) amp;B25 L: cos(2 dec) phase;"
     & "M: cos 8.85 yr (p) amp;M: cos 8.85 yr (p) phase;M: cos 27.666 d (Mm-N) amp;"
     & "M: cos 27.666 d (Mm-N) phase;M: cos 27.443 d (Mm+N) amp;M: cos 27.443 d (Mm+N) phase;"
     & "N: cos 18.60 yr (N) amp;N: cos 18.60 yr (N) phase;N: cos 13.661 d (Mf) amp;"
     & "N: cos 13.661 d (Mf) phase;N: cos 9.30 yr (2N) amp;N: cos 9.30 yr (2N) phase;"
     & "N: cos 13.606 d (Mf+2N) amp;N: cos 13.606 d (Mf+2N) phase;N: cos 27.093 d (Mm+2p) amp;"
     & "N: cos 27.093 d (Mm+2p) phase;N: cos 27.322 d (Mm+p, tropical month) amp;"
     & "N: cos 27.322 d (Mm+p, tropical month) phase;O: cos 13.634 d (Mf+N) amp;"
     & "O: cos 13.634 d (Mf+N) phase;O: cos 9.133 d (Mt) amp;O: cos 9.133 d (Mt) phase";
   Meeus_JA_Names : constant String :=
     "B15 M: K(t-1mo) weight;B16 M: K(t) weight;B17 M: K(t+1mo) weight;B18 N: L(t-1mo) weight;"
     & "B19 N: L(t) weight;B20 N: L(t+1mo) weight;B22 L: cos(dec) amp;B23 L: cos(dec) phase;"
     & "B24 L: cos(2 dec) amp;B25 L: cos(2 dec) phase;C0 out: offset;"
     & "AN1 out: N * cos(kM M + PM1) amp;KM out: Jacobi-Anger wavenumber kM;"
     & "PM1 out: harmonic 1 phase;AN2 out: N * cos(2 kM M + PM2) amp;PM2 out: harmonic 2 phase;"
     & "AM out: sin(k2 M + P0) amp;K2 out: wavenumber k2;P0 out: sin phase;"
     & "O: cos 13.634 d (Mf+N) amp;O: cos 13.634 d (Mf+N) phase;"
     & "N: cos 27.093 d (Mf-Mm = Mm+2p) amp;N: cos 27.093 d (Mf-Mm = Mm+2p) phase;"
     & "M: cos 27.444 d (Mm+N) amp;M: cos 27.444 d (Mm+N) phase;N: cos 9.30 yr (2N) amp;"
     & "N: cos 9.30 yr (2N) phase;M: cos 27.667 d (Mm-N) amp;M: cos 27.667 d (Mm-N) phase;"
     & "N: cos 18.60 yr (N) amp;N: cos 18.60 yr (N) phase;"
     & "O: cos 9.133 d (Mt) amp;O: cos 9.133 d (Mt) phase;"
     & "N: cos 27.2122 d (drac) amp;N: cos 27.2122 d (drac) phase";
   Meeus_JA_AMO_Names : constant String :=
     "B15 M: K(t-1mo) weight;B16 M: K(t) weight;B17 M: K(t+1mo) weight;B18 N: L(t-1mo) weight;"
     & "B19 N: L(t) weight;B20 N: L(t+1mo) weight;B22 L: cos(dec) amp;B23 L: cos(dec) phase;"
     & "B24 L: cos(2 dec) amp;B25 L: cos(2 dec) phase;C0 out: offset;"
     & "AN1 out: N*cos(kM M+PM1) amp;KM out: JA wavenumber kM;PM1 out: N harm 1 phase;"
     & "AN2 out: N*cos(2kM M+PM2) amp;PM2 out: N harm 2 phase;"
     & "AN3 out: N*cos(3kM M+PM3) amp;PM3 out: N harm 3 phase;"
     & "AM1 out: sin(k2 M+P1) amp;K2 out: M wavenumber k2;P1 out: M harm 1 phase;"
     & "AM2 out: sin(2k2 M+P2) amp;P2 out: M harm 2 phase;"
     & "AM3 out: sin(3k2 M+P3) amp;P3 out: M harm 3 phase;C12 out: N^2;"
     & "O: cos 13.634 d (Mf+N) amp;O: cos 13.634 d (Mf+N) phase;"
     & "O: cos 9.133 d (Mt) amp;O: cos 9.133 d (Mt) phase;"
     & "N: cos 27.093 d (Mm+2p) amp;N: cos 27.093 d (Mm+2p) phase;"
     & "M: cos 27.444 d (Mm+N) amp;M: cos 27.444 d (Mm+N) phase;"
     & "N: cos 9.30 yr (2N) amp;N: cos 9.30 yr (2N) phase;"
     & "M: cos 27.667 d (Mm-N) amp;M: cos 27.667 d (Mm-N) phase;"
     & "N: cos 18.60 yr (N) amp;N: cos 18.60 yr (N) phase;"
     & "M: cos 27.555 d (Mm) amp;M: cos 27.555 d (Mm) phase;"
     & "M: cos 8.85 yr (p) amp;M: cos 8.85 yr (p) phase;"
     & "M: cos 13.777 d (2Mm) amp;M: cos 13.777 d (2Mm) phase;"
     & "M: cos 27.792 d (Mm-p) amp;M: cos 27.792 d (Mm-p) phase;"
     & "M: cos 4.425 yr (2p) amp;M: cos 4.425 yr (2p) phase;"
     & "N: cos 13.661 d (Mf) amp;N: cos 13.661 d (Mf) phase;"
     & "N: cos 27.322 d (trop) amp;N: cos 27.322 d (trop) phase;"
     & "N: cos 27.2122 d (drac) amp;N: cos 27.2122 d (drac) phase";
   Meeus_Pot_Names : constant String :=
     "V: offset;V: cos 2L (Mf);V: sin 2L (Mf);V: cos 2L-N;V: sin 2L-N;V: cos 2L-2N;V: sin 2L-2N;"
     & "V: cos Mp (Mm);V: sin Mp (Mm);V: cos Mp-N;V: sin Mp-N;V: cos Mp+N;V: sin Mp+N;"
     & "V: cos 2L+Mp (Mt);V: sin 2L+Mp (Mt);V: cos 2L+Mp-N;V: sin 2L+Mp-N;V: cos 2D (MSf);"
     & "V: sin 2D (MSf);V: cos 2D-Mp (MSm);V: sin 2D-Mp (MSm);V: cos 2L-Mp;V: sin 2L-Mp;"
     & "V: cos 2L+2Mp;V: sin 2L+2Mp;V: cos 2(L-D);V: sin 2(L-D);V: cos M (solar anomaly, annual);"
     & "V: sin M (solar anomaly, annual);V: cos N (node);V: sin N (node)";

   function Nth_Field (S : String; N : Positive) return String is
      Count : Natural := 1;
      Start : Integer := S'First;
   begin
      for I in S'Range loop
         if S (I) = ';' then
            if Count = N then
               return S (Start .. I - 1);
            end if;
            Count := Count + 1;
            Start := I + 1;
         end if;
      end loop;
      if Count = N then
         return S (Start .. S'Last);
      end if;
      return "";
   end Nth_Field;

   function Meeus_Param_Name (I : Positive) return String is
      Name : constant String :=
        (if Meeus_R3 then Nth_Field (Meeus_R3_Names, I)
         elsif Meeus_Main then Nth_Field (Meeus_Main_Names, I)
         elsif Meeus_PM then Nth_Field (Meeus_PM_Names, I)
         elsif Meeus_NA then Nth_Field (Meeus_NA_Names, I)
         elsif Meeus_NA43 then Nth_Field (Meeus_NA43_Names, I)
         elsif Meeus_JA or else Meeus_JA_ExYr or else Meeus_JA_PA then
            Nth_Field (Meeus_JA_Names, I)
         elsif Meeus_JA_AMO then
            Nth_Field (Meeus_JA_AMO_Names, I)
         elsif Meeus_JA_Pot then Nth_Field (Meeus_Pot_Names, I)
         else "");
      Img : constant String := Positive'Image (I);
   begin
      return (if Name = "" then "c" & Img (Img'First + 1 .. Img'Last) else Name);
   end Meeus_Param_Name;

   function Meeus_Tides_Name return String is (GEM.Getenv ("TIDES", "TABLE"));

   function Meeus_Any return Boolean is
     (Meeus_R3 or else Meeus_Main or else Meeus_Drac or else Meeus_PM or else Meeus_NA
      or else Meeus_NA43 or else Meeus_JA or else Meeus_JA_ExYr or else Meeus_JA_PA
      or else Meeus_JA_AMO or else Meeus_JA_Pot);

   function Meeus_R3_Series (T : LF_Vec) return LF_Vec is
      Pi2 : constant Long_Float := 2.0 * Ada.Numerics.Pi;
      First : constant Integer := T'First;
      Last  : constant Integer := T'Last;
      E9  : constant Long_Float := 0.962464665789425;
      E10 : constant Long_Float := 0.2551627586257417;
      C   : LF_Vec renames Meeus_R3_Cur;
      E7  : constant Long_Float := C (1);
      B15 : constant Long_Float := C (2);
      B16 : constant Long_Float := C (3);
      B17 : constant Long_Float := C (4);
      B18 : constant Long_Float := C (5);
      B19 : constant Long_Float := C (6);
      B20 : constant Long_Float := C (7);
      B21 : constant Long_Float := C (8);
      B22 : constant Long_Float := C (9);
      B23 : constant Long_Float := C (10);
      B24 : constant Long_Float := C (11);
      B25 : constant Long_Float := C (12);
      AE1 : constant Long_Float := C (13);
      AF1 : constant Long_Float := C (14);
      AG1 : constant Long_Float := C (15);
      AH1 : constant Long_Float := C (16);
      AK1 : constant Long_Float := C (17);
      AL1 : constant Long_Float := C (18);
      AM1 : constant Long_Float := C (19);
      AN1 : constant Long_Float := C (20);
      L_Arr : LF_Vec (First - 1 .. Last + 1);
      Res : LF_Vec (First .. Last);
      Dec_Rad, Ti, M_Val, N_Val, Base1, Base2, O_Val : Long_Float;
      RD : constant RD_Pair := Get_RD (T);
      RD_Cache_K   : LF_Vec renames RD.K.all;
      RD_Cache_Dec : LF_Vec renames RD.Dec.all;
   begin
      for I in First - 1 .. Last + 1 loop
         Dec_Rad := RD_Cache_Dec (I);
         L_Arr (I) := (abs (Sin (Dec_Rad)) - E10) * B21
           + Cos (Dec_Rad + B23) * B22
           + Cos (2.0 * Dec_Rad + B25) * B24;
      end loop;
      for I in First .. Last loop
         Ti := T (I);
         M_Val := (RD_Cache_K (I - 1) - E9) * B15
           + (RD_Cache_K (I) - E9) * B16
           + (RD_Cache_K (I + 1) - E9) * B17
           + C (21) * Cos (Pi2 * 0.11298940041325654 * Ti + C (22))
           + C (23) * Cos (Pi2 * 13.201758974340896  * Ti + C (24))
           + C (25) * Cos (Pi2 * 13.309288590979019  * Ti + C (26));
         N_Val := B18 * L_Arr (I - 1) + B19 * L_Arr (I) + B20 * L_Arr (I + 1)
           + C (27) * Cos (Pi2 * 0.053764832001779284 * Ti + C (28));
         Base1 := Long_Float'Max (1.0E-6, 1.0 + AE1 * (M_Val - AH1));
         Base2 := Long_Float'Max (1.0E-6, 1.0 + AK1 * (M_Val - AN1));
         O_Val := N_Val * E7
           - N_Val * AF1 / (Base1 ** AG1)
           - AL1 / (Base2 ** AM1)
           + C (29) * Cos (Pi2 * 0.053764832001779284 * Ti + C (30))
           + C (31) * Cos (Pi2 * 0.16675423241503584  * Ti + C (32))
           + C (33) * Cos (Pi2 * 0.05922456841147726  * Ti + C (34))
           + C (35) * Cos (Pi2 * 0.10752966400355857  * Ti + C (36))
           + C (37) * Cos (Pi2 * 0.11298940041325654  * Ti + C (38));
         Res (I) := O_Val;
      end loop;
      return Res;
   end Meeus_R3_Series;

   function Meeus_PM_Series (T : LF_Vec) return LF_Vec is
      Pi2   : constant Long_Float := 2.0 * Ada.Numerics.Pi;
      First : constant Integer := T'First;
      Last  : constant Integer := T'Last;
      E9    : constant Long_Float := 0.962464665789425;
      E10   : constant Long_Float := 0.2551627586257417;
      C     : LF_Vec renames Meeus_PM_Cur;
      L_Arr : LF_Vec (First - 1 .. Last + 1);
      Res   : LF_Vec (First .. Last);
      Dec_Rad, Ti, M_Val, N_Val, U : Long_Float;
      RD : constant RD_Pair := Get_RD (T);
      RD_Cache_K   : LF_Vec renames RD.K.all;
      RD_Cache_Dec : LF_Vec renames RD.Dec.all;
   begin
      for I in First - 1 .. Last + 1 loop
         Dec_Rad := RD_Cache_Dec (I);
         L_Arr (I) := (abs (Sin (Dec_Rad)) - E10) * C (7)
           + Cos (Dec_Rad + C (9)) * C (8)
           + Cos (2.0 * Dec_Rad + C (11)) * C (10);
      end loop;
      for I in First .. Last loop
         Ti := T (I);
         M_Val := (RD_Cache_K (I - 1) - E9) * C (1)
           + (RD_Cache_K (I) - E9) * C (2)
           + (RD_Cache_K (I + 1) - E9) * C (3);
         N_Val := C (4) * L_Arr (I - 1) + C (5) * L_Arr (I) + C (6) * L_Arr (I + 1);
         U := M_Val + C (12) * N_Val
           + C (13) * Cos (Pi2 * Ti / 18.612958 + C (14))
           + C (15) * Cos (Pi2 * Ti / 8.847 + C (16));
         Res (I) := C (18) * M_Val + C (19) * N_Val
           + C (20) * Sin (C (17) * U) + C (21) * Cos (C (17) * U);
      end loop;
      --  MEEUS_PM_BLEND (env, default 1 = pure MEEUS_PM): F = (1 - blend) * MEEUS_MAIN (its current constants)
      --  + blend * MEEUS_PM, for a continuation from the MEEUS_MAIN fit to the 21-constant form.
      declare
         Blend : constant Long_Float := GEM.Getenv ("MEEUS_PM_BLEND", 1.0);
      begin
         if Blend /= 1.0 then
            declare
               Main : constant LF_Vec := Meeus_Main_Series (T);
            begin
               for I in First .. Last loop
                  Res (I) := (1.0 - Blend) * Main (I) + Blend * Res (I);
               end loop;
            end;
         end if;
      end;
      return Res;
   end Meeus_PM_Series;

   function Meeus_Main_Series (T : LF_Vec) return LF_Vec is
      Pi2 : constant Long_Float := 2.0 * Ada.Numerics.Pi;
      First : constant Integer := T'First;
      Last  : constant Integer := T'Last;
      E9  : constant Long_Float := 0.962464665789425;
      E10 : constant Long_Float := 0.2551627586257417;
      C   : LF_Vec renames Meeus_Main_Cur;
      E6  : constant Long_Float := C (1);
      E7  : constant Long_Float := C (2);
      B10 : constant Long_Float := C (3);
      B11 : constant Long_Float := C (4);
      B12 : constant Long_Float := C (5);
      B13 : constant Long_Float := C (6);
      B14 : constant Long_Float := C (7);
      C12 : constant Long_Float := C (8);
      C13 : constant Long_Float := C (9);
      C14 : constant Long_Float := C (10);
      B15 : constant Long_Float := C (11);
      B16 : constant Long_Float := C (12);
      B17 : constant Long_Float := C (13);
      B18 : constant Long_Float := C (14);
      B19 : constant Long_Float := C (15);
      B20 : constant Long_Float := C (16);
      B21 : constant Long_Float := C (17);
      B22 : constant Long_Float := C (18);
      B23 : constant Long_Float := C (19);
      B24 : constant Long_Float := C (20);
      B25 : constant Long_Float := C (21);
      L_Arr : LF_Vec (First - 1 .. Last + 1);
      Res : LF_Vec (First .. Last);
      Dec_Rad, Ti, M_Val, N_Val, M2, M3, M4, O_Val : Long_Float;
      Mt_W  : constant Long_Float := GEM.Getenv ("MEEUS_MT_WEIGHT", 0.0);
      Rm3_Mean, Hm_Mean : Long_Float := 0.0;
      RD : constant RD_Pair := Get_RD (T);
      RD_Cache_K   : LF_Vec renames RD.K.all;
      RD_Cache_Dec : LF_Vec renames RD.Dec.all;
   begin
      if Mt_W /= 0.0 then
         for I in First .. Last loop
            declare
               K_I : constant Long_Float := RD_Cache_K (I);
               S_I : constant Long_Float := Sin (RD_Cache_Dec (I));
            begin
               Rm3_Mean := Rm3_Mean + (0.9625014 / K_I) ** 3;
               Hm_Mean  := Hm_Mean + (3.0 * S_I * S_I - 1.0);
            end;
         end loop;
         Rm3_Mean := Rm3_Mean / Long_Float (Last - First + 1);
         Hm_Mean  := Hm_Mean / Long_Float (Last - First + 1);
      end if;
      for I in First - 1 .. Last + 1 loop
         Dec_Rad := RD_Cache_Dec (I);
         L_Arr (I) := (abs (Sin (Dec_Rad)) - E10) * B21
           + Cos (Dec_Rad + B23) * B22
           + Cos (2.0 * Dec_Rad + B25) * B24;
      end loop;
      for I in First .. Last loop
         Ti := T (I);
         M_Val := (RD_Cache_K (I - 1) - E9) * B15
           + (RD_Cache_K (I) - E9) * B16
           + (RD_Cache_K (I + 1) - E9) * B17
           + C (22) * Cos (Pi2 * 0.1129894235732524  * Ti + C (23))
           + C (24) * Cos (Pi2 * 13.201767495579805  * Ti + C (25))
           + C (26) * Cos (Pi2 * 13.309297181624252  * Ti + C (27));
         N_Val := B18 * L_Arr (I - 1) + B19 * L_Arr (I) + B20 * L_Arr (I + 1)
           + C (28) * Cos (Pi2 * 0.05376484302222263 * Ti + C (29));
         M2 := M_Val * M_Val;
         M3 := M2 * M_Val;
         M4 := M2 * M2;
         O_Val := C12 * (N_Val * N_Val) + C14 * M4 + C13 * M4 * N_Val
           + B14 * M3 + B13 * M3 * N_Val + B12 * M2 + B11 * M2 * N_Val
           + B10 * M_Val * N_Val + E6 * M_Val + E7 * N_Val
           + C (30) * Cos (Pi2 * 0.05376484302222263 * Ti + C (31))
           + C (32) * Cos (Pi2 * 0.16675426659547504 * Ti + C (33))
           + C (34) * Cos (Pi2 * 0.05922458055102976 * Ti + C (35))
           + C (36) * Cos (Pi2 * 0.10752968604444527 * Ti + C (37))
           + C (38) * Cos (Pi2 * 0.1129894235732524  * Ti + C (39));
         if Mt_W /= 0.0 then
            declare
               K_I : constant Long_Float := RD_Cache_K (I);
               S_I : constant Long_Float := Sin (RD_Cache_Dec (I));
               X_Mt : constant Long_Float :=
                 ((0.9625014 / K_I) ** 3 - Rm3_Mean) * ((3.0 * S_I * S_I - 1.0) - Hm_Mean);
            begin
               O_Val := O_Val + Mt_W * X_Mt;
            end;
         end if;
         Res (I) := O_Val;
      end loop;
      return Res;
   end Meeus_Main_Series;

   function Meeus_NA_Series (T : LF_Vec) return LF_Vec is
      Pi2   : constant Long_Float := 2.0 * Ada.Numerics.Pi;
      First : constant Integer := T'First;
      Last  : constant Integer := T'Last;
      E9    : constant Long_Float := 0.962464665789425;
      E10   : constant Long_Float := 0.2551627586257417;
      C     : LF_Vec renames Meeus_NA_Cur;
      E6    : constant Long_Float := C (1);
      E7    : constant Long_Float := C (2);
      B10   : constant Long_Float := C (3);
      B11   : constant Long_Float := C (4);
      B12   : constant Long_Float := C (5);
      B13   : constant Long_Float := C (6);
      B14   : constant Long_Float := C (7);
      C12   : constant Long_Float := C (8);
      C13   : constant Long_Float := C (9);
      C14   : constant Long_Float := C (10);
      B15   : constant Long_Float := C (11);
      B16   : constant Long_Float := C (12);
      B17   : constant Long_Float := C (13);
      B18   : constant Long_Float := C (14);
      B19   : constant Long_Float := C (15);
      B20   : constant Long_Float := C (16);
      B21   : constant Long_Float := C (17);
      B22   : constant Long_Float := C (18);
      B23   : constant Long_Float := C (19);
      B24   : constant Long_Float := C (20);
      B25   : constant Long_Float := C (21);
      L_Arr : LF_Vec (First - 1 .. Last + 1);
      Res   : LF_Vec (First .. Last);
      Dec_Rad, Ti, M_Val, N_Val, M2, M3, M4 : Long_Float;
      RD : constant RD_Pair := Get_RD (T);
      RD_Cache_K   : LF_Vec renames RD.K.all;
      RD_Cache_Dec : LF_Vec renames RD.Dec.all;
      --  MEEUS_DRAC_FREQ (cyc/yr, default the draconic 13.4218): a placebo detune of the C (52), C (53) term
      Drac_F : constant Long_Float := GEM.Getenv ("MEEUS_DRAC_FREQ", 13.421817623264731);
   begin
      for I in First - 1 .. Last + 1 loop
         Dec_Rad := RD_Cache_Dec (I);
         L_Arr (I) := (abs (Sin (Dec_Rad)) - E10) * B21
           + Cos (Dec_Rad + B23) * B22
           + Cos (2.0 * Dec_Rad + B25) * B24;
      end loop;
      for I in First .. Last loop
         Ti := T (I);
         M_Val := (RD_Cache_K (I - 1) - E9) * B15
           + (RD_Cache_K (I) - E9) * B16
           + (RD_Cache_K (I + 1) - E9) * B17
           + C (22) * Cos (Pi2 * 13.255069183153262  * Ti + C (23))
           + C (24) * Cos (Pi2 * 13.201306218703648  * Ti + C (25))
           + C (26) * Cos (Pi2 * 13.308832147602875  * Ti + C (27))
           + C (28) * Cos (Pi2 * 0.1129854756618563  * Ti + C (29))
           + C (30) * Cos (Pi2 * 26.510138366306524  * Ti + C (31))
           + C (32) * Cos (Pi2 * 13.142083707491405  * Ti + C (33))
           + C (34) * Cos (Pi2 * 0.2259709513237126  * Ti + C (35));
         N_Val := B18 * L_Arr (I - 1) + B19 * L_Arr (I) + B20 * L_Arr (I + 1)
           + C (36) * Cos (Pi2 * 0.05376296444961146 * Ti + C (37))
           + C (38) * Cos (Pi2 * 26.736109317630238  * Ti + C (39))
           + C (40) * Cos (Pi2 * 0.10752592889922293 * Ti + C (41))
           + C (42) * Cos (Pi2 * 26.843635246529463  * Ti + C (43))
           + C (44) * Cos (Pi2 * 13.481040134476975  * Ti + C (45))
           + C (46) * Cos (Pi2 * 13.368054658815119  * Ti + C (47))
           + C (52) * Cos (Pi2 * Drac_F * Ti + C (53));
         M2 := M_Val * M_Val;
         M3 := M2 * M_Val;
         M4 := M2 * M2;
         Res (I) := C12 * (N_Val * N_Val) + C14 * M4 + C13 * M4 * N_Val
           + B14 * M3 + B13 * M3 * N_Val + B12 * M2 + B11 * M2 * N_Val
           + B10 * M_Val * N_Val + E6 * M_Val + E7 * N_Val
           + C (48) * Cos (Pi2 * 26.789872282079852  * Ti + C (49))
           + C (50) * Cos (Pi2 * 39.9911785007835    * Ti + C (51));
      end loop;
      return Res;
   end Meeus_NA_Series;

   function Meeus_NA43_Series (T : LF_Vec) return LF_Vec is
      Pi2   : constant Long_Float := 2.0 * Ada.Numerics.Pi;
      First : constant Integer := T'First;
      Last  : constant Integer := T'Last;
      E9    : constant Long_Float := 0.962464665789425;
      E10   : constant Long_Float := 0.2551627586257417;
      C     : LF_Vec renames Meeus_NA43_Cur;
      E6    : constant Long_Float := C (1);
      E7    : constant Long_Float := C (2);
      B10   : constant Long_Float := C (3);
      B11   : constant Long_Float := C (4);
      B12   : constant Long_Float := C (5);
      B13   : constant Long_Float := C (6);
      B14   : constant Long_Float := C (7);
      C12   : constant Long_Float := C (8);
      C13   : constant Long_Float := C (9);
      C14   : constant Long_Float := C (10);
      B15   : constant Long_Float := C (11);
      B16   : constant Long_Float := C (12);
      B17   : constant Long_Float := C (13);
      B18   : constant Long_Float := C (14);
      B19   : constant Long_Float := C (15);
      B20   : constant Long_Float := C (16);
      B21   : constant Long_Float := C (17);
      B22   : constant Long_Float := C (18);
      B23   : constant Long_Float := C (19);
      B24   : constant Long_Float := C (20);
      B25   : constant Long_Float := C (21);
      L_Arr : LF_Vec (First - 1 .. Last + 1);
      Res   : LF_Vec (First .. Last);
      Dec_Rad, Ti, M_Val, N_Val, M2, M3, M4 : Long_Float;
      RD : constant RD_Pair := Get_RD (T);
      RD_Cache_K   : LF_Vec renames RD.K.all;
      RD_Cache_Dec : LF_Vec renames RD.Dec.all;
   begin
      for I in First - 1 .. Last + 1 loop
         Dec_Rad := RD_Cache_Dec (I);
         L_Arr (I) := (abs (Sin (Dec_Rad)) - E10) * B21
           + Cos (Dec_Rad + B23) * B22
           + Cos (2.0 * Dec_Rad + B25) * B24;
      end loop;
      for I in First .. Last loop
         Ti := T (I);
         M_Val := (RD_Cache_K (I - 1) - E9) * B15
           + (RD_Cache_K (I) - E9) * B16
           + (RD_Cache_K (I + 1) - E9) * B17
           + C (22) * Cos (Pi2 * 0.1129854756618563  * Ti + C (23))
           + C (24) * Cos (Pi2 * 13.201306218703648  * Ti + C (25))
           + C (26) * Cos (Pi2 * 13.308832147602875  * Ti + C (27));
         N_Val := B18 * L_Arr (I - 1) + B19 * L_Arr (I) + B20 * L_Arr (I + 1)
           + C (28) * Cos (Pi2 * 0.05376296444961146 * Ti + C (29))
           + C (30) * Cos (Pi2 * 26.736109317630238  * Ti + C (31))
           + C (32) * Cos (Pi2 * 0.10752592889922293 * Ti + C (33))
           + C (34) * Cos (Pi2 * 26.843635246529463  * Ti + C (35))
           + C (36) * Cos (Pi2 * 13.481040134476975  * Ti + C (37))
           + C (38) * Cos (Pi2 * 13.368054658815119  * Ti + C (39));
         M2 := M_Val * M_Val;
         M3 := M2 * M_Val;
         M4 := M2 * M2;
         Res (I) := C12 * (N_Val * N_Val) + C14 * M4 + C13 * M4 * N_Val
           + B14 * M3 + B13 * M3 * N_Val + B12 * M2 + B11 * M2 * N_Val
           + B10 * M_Val * N_Val + E6 * M_Val + E7 * N_Val
           + C (40) * Cos (Pi2 * 26.789872282079852  * Ti + C (41))
           + C (42) * Cos (Pi2 * 39.9911785007835    * Ti + C (43));
      end loop;
      return Res;
   end Meeus_NA43_Series;

   function Meeus_JA_Core (T : LF_Vec; C : LF_Vec; Yr_Len : Long_Float) return LF_Vec is
      Pi2   : constant Long_Float := 2.0 * Ada.Numerics.Pi;
      First : constant Integer := T'First;
      Last  : constant Integer := T'Last;
      E9    : constant Long_Float := 0.962464665789425;
      Trop  : constant Long_Float := 27.32166155;
      Anom  : constant Long_Float := 27.55454988;
      Drac  : constant Long_Float := 27.21222082;
      F_Nod : constant Long_Float := (1.0 / Drac - 1.0 / Trop) * Yr_Len;
      F_Mm  : constant Long_Float := Yr_Len / Anom;
      F_Trp : constant Long_Float := Yr_Len / Trop;
      F_Mf  : constant Long_Float := 2.0 * Yr_Len / Trop;
      F_37  : constant Long_Float := Yr_Len * (1.0 / Drac + 1.0 / Trop); -- O: Mf'
      F_38  : constant Long_Float := F_Mf - F_Mm;                         -- N: evective
      F_35  : constant Long_Float := F_Mm - (F_Trp - Yr_Len / Drac);      -- M: Mm-
      F_28  : constant Long_Float := 2.0 * F_Nod;                         -- N: nodal/2
      F_34  : constant Long_Float := F_Mm + F_Trp - Yr_Len / Drac;        -- M: Mm+
      F_32  : constant Long_Float := F_Nod;                               -- N: nodal
      F_40  : constant Long_Float := F_Mf + F_Mm;                         -- O: Mt (9.133 d)
      F_41  : constant Long_Float := Yr_Len / Drac;                       -- N: draconic (27.2122 d)
      B15   : constant Long_Float := C (1);
      B16   : constant Long_Float := C (2);
      B17   : constant Long_Float := C (3);
      B18   : constant Long_Float := C (4);
      B19   : constant Long_Float := C (5);
      B20   : constant Long_Float := C (6);
      B22   : constant Long_Float := C (7);
      B23   : constant Long_Float := C (8);
      B24   : constant Long_Float := C (9);
      B25   : constant Long_Float := C (10);
      C0    : constant Long_Float := C (11);
      AN1   : constant Long_Float := C (12);
      KM    : constant Long_Float := C (13);
      PM1   : constant Long_Float := C (14);
      AN2   : constant Long_Float := C (15);
      PM2   : constant Long_Float := C (16);
      AM    : constant Long_Float := C (17);
      K2    : constant Long_Float := C (18);
      P0    : constant Long_Float := C (19);
      L_Arr : LF_Vec (First - 1 .. Last + 1);
      Res   : LF_Vec (First .. Last);
      Dec_Rad, Ti, M_Val, N_Val : Long_Float;
      RD : constant RD_Pair := Get_RD (T);
      RD_Cache_K   : LF_Vec renames RD.K.all;
      RD_Cache_Dec : LF_Vec renames RD.Dec.all;
      --  MEEUS_MT_WEIGHT (default 0 = off, output unchanged): add Mt_W times the mean-removed
      --  Mt cross-term delta((a/r)^3) * delta(3 sin^2 dec - 1) [9.133 d], as in Meeus_Main_Series.
      --  Under the annual impulse the Mt line aliases to ~0.0085 /yr (~120 yr), a slow kick.
      Mt_W : constant Long_Float := GEM.Getenv ("MEEUS_MT_WEIGHT", 0.0);
      --  MEEUS_MT_AMP / MEEUS_MT_PHASE (default 0 = off): an extra Mt cosine (9.133 d, the slot of C (32), C (33))
      --  read through GEM.Getenv, so a leg's response file (lt.exe.resp.<leg>) can give one leg its own Mt
      --  while the meeus_c constants stay shared. MEEUS_MT_WEIGHT is per-leg the same way.
      Mt_A : constant Long_Float := GEM.Getenv ("MEEUS_MT_AMP", 0.0);
      Mt_P : constant Long_Float := GEM.Getenv ("MEEUS_MT_PHASE", 0.0);
      Rm3_Mean, Hm_Mean : Long_Float := 0.0;
   begin
      if Mt_W /= 0.0 then
         for I in First .. Last loop
            Rm3_Mean := Rm3_Mean + (0.9625014 / RD_Cache_K (I)) ** 3;
            Hm_Mean  := Hm_Mean + (3.0 * Sin (RD_Cache_Dec (I)) ** 2 - 1.0);
         end loop;
         Rm3_Mean := Rm3_Mean / Long_Float (Last - First + 1);
         Hm_Mean  := Hm_Mean / Long_Float (Last - First + 1);
      end if;
      for I in First - 1 .. Last + 1 loop
         Dec_Rad := RD_Cache_Dec (I);
         L_Arr (I) := Cos (Dec_Rad + B23) * B22
           + Cos (2.0 * Dec_Rad + B25) * B24;
      end loop;
      for I in First .. Last loop
         Ti := T (I);
         M_Val := (RD_Cache_K (I - 1) - E9) * B15
           + (RD_Cache_K (I) - E9) * B16
           + (RD_Cache_K (I + 1) - E9) * B17
           + C (24) * Cos (Pi2 * F_35 * Ti + C (25))
           + C (28) * Cos (Pi2 * F_34 * Ti + C (29));
         N_Val := B18 * L_Arr (I - 1) + B19 * L_Arr (I) + B20 * L_Arr (I + 1)
           + C (22) * Cos (Pi2 * F_38 * Ti + C (23))
           + C (26) * Cos (Pi2 * F_28 * Ti + C (27))
           + C (30) * Cos (Pi2 * F_32 * Ti + C (31))
           + C (34) * Cos (Pi2 * F_41 * Ti + C (35));
         Res (I) := C0
           + (AN1 * Cos (KM * M_Val + PM1) + AN2 * Cos (2.0 * KM * M_Val + PM2)) * N_Val
           + AM * Sin (K2 * M_Val + P0)
           + C (20) * Cos (Pi2 * F_37 * Ti + C (21))
           + C (32) * Cos (Pi2 * F_40 * Ti + C (33))
           + Mt_A * Cos (Pi2 * F_40 * Ti + Mt_P);
         if Mt_W /= 0.0 then
            Res (I) := Res (I) + Mt_W
              * ((0.9625014 / RD_Cache_K (I)) ** 3 - Rm3_Mean)
              * ((3.0 * Sin (RD_Cache_Dec (I)) ** 2 - 1.0) - Hm_Mean);
         end if;
      end loop;
      return Res;
   end Meeus_JA_Core;

   function Meeus_JA_Series (T : LF_Vec) return LF_Vec is
   begin
      return Meeus_JA_Core (T, Meeus_JA_Cur, 365.2374649700474);
   end Meeus_JA_Series;

   function Meeus_JA_ExYr_Series (T : LF_Vec) return LF_Vec is
   begin
      return Meeus_JA_Core (T, Meeus_JA_ExYr_Cur, 365.242189);
   end Meeus_JA_ExYr_Series;

   function Meeus_JA_PA_Series (T : LF_Vec) return LF_Vec is
   begin
      return Meeus_JA_Core (T, Meeus_JA_PA_Cur, 365.2374649700474);
   end Meeus_JA_PA_Series;

   function Meeus_JA_AMO_Series (T : LF_Vec) return LF_Vec is
      Pi2   : constant Long_Float := 2.0 * Ada.Numerics.Pi;
      First : constant Integer := T'First;
      Last  : constant Integer := T'Last;
      E9    : constant Long_Float := 0.962464665789425;
      C     : LF_Vec renames Meeus_JA_AMO_Cur;
      B15   : constant Long_Float := C (1);
      B16   : constant Long_Float := C (2);
      B17   : constant Long_Float := C (3);
      B18   : constant Long_Float := C (4);
      B19   : constant Long_Float := C (5);
      B20   : constant Long_Float := C (6);
      B22   : constant Long_Float := C (7);
      B23   : constant Long_Float := C (8);
      B24   : constant Long_Float := C (9);
      B25   : constant Long_Float := C (10);
      C0    : constant Long_Float := C (11);
      AN1   : constant Long_Float := C (12);
      KM    : constant Long_Float := C (13);
      PM1   : constant Long_Float := C (14);
      AN2   : constant Long_Float := C (15);
      PM2   : constant Long_Float := C (16);
      AN3   : constant Long_Float := C (17);
      PM3   : constant Long_Float := C (18);
      AM1   : constant Long_Float := C (19);
      K2    : constant Long_Float := C (20);
      P1    : constant Long_Float := C (21);
      AM2   : constant Long_Float := C (22);
      P2    : constant Long_Float := C (23);
      AM3   : constant Long_Float := C (24);
      P3    : constant Long_Float := C (25);
      C12   : constant Long_Float := C (26);
      --  MEEUS_MT_AMP / MEEUS_MT_PHASE (per-leg resp or env, default 0 = off): an extra Mt cosine (9.133 d, next to
      --  C (29), C (30)) for one leg only, while the meeus_c constants stay shared.
      Mt_A  : constant Long_Float := GEM.Getenv ("MEEUS_MT_AMP", 0.0);
      Mt_P  : constant Long_Float := GEM.Getenv ("MEEUS_MT_PHASE", 0.0);
      L_Arr : LF_Vec (First - 1 .. Last + 1);
      Res   : LF_Vec (First .. Last);
      Dec_Rad, Ti, M_Val, N_Val : Long_Float;
      RD : constant RD_Pair := Get_RD (T);
      RD_Cache_K   : LF_Vec renames RD.K.all;
      RD_Cache_Dec : LF_Vec renames RD.Dec.all;
   begin
      for I in First - 1 .. Last + 1 loop
         Dec_Rad := RD_Cache_Dec (I);
         L_Arr (I) := Cos (Dec_Rad + B23) * B22 + Cos (2.0 * Dec_Rad + B25) * B24;
      end loop;
      for I in First .. Last loop
         Ti := T (I);
         M_Val := (RD_Cache_K (I - 1) - E9) * B15
           + (RD_Cache_K (I) - E9) * B16
           + (RD_Cache_K (I + 1) - E9) * B17
           + C (33) * Cos (Pi2 * 13.308832147602875  * Ti + C (34))
           + C (37) * Cos (Pi2 * 13.201306218703648  * Ti + C (38))
           + C (41) * Cos (Pi2 * 13.255069183153262  * Ti + C (42))
           + C (43) * Cos (Pi2 * 0.1129854756618563  * Ti + C (44))
           + C (45) * Cos (Pi2 * 26.510138366306524  * Ti + C (46))
           + C (47) * Cos (Pi2 * 13.142083707491405  * Ti + C (48))
           + C (49) * Cos (Pi2 * 0.2259709513237126  * Ti + C (50));
         N_Val := B18 * L_Arr (I - 1) + B19 * L_Arr (I) + B20 * L_Arr (I + 1)
           + C (31) * Cos (Pi2 * 13.481040134476975  * Ti + C (32))
           + C (35) * Cos (Pi2 * 0.10752592889922293 * Ti + C (36))
           + C (39) * Cos (Pi2 * 0.05376296444961146 * Ti + C (40))
           + C (51) * Cos (Pi2 * 26.736109317630238  * Ti + C (52))
           + C (53) * Cos (Pi2 * 13.368054658815119  * Ti + C (54))
           + C (55) * Cos (Pi2 * 13.421817623264731  * Ti + C (56));
         Res (I) := C0
           + (AN1 * Cos (KM * M_Val + PM1)
              + AN2 * Cos (2.0 * KM * M_Val + PM2)
              + AN3 * Cos (3.0 * KM * M_Val + PM3)) * N_Val
           + AM1 * Sin (K2 * M_Val + P1)
           + AM2 * Sin (2.0 * K2 * M_Val + P2)
           + AM3 * Sin (3.0 * K2 * M_Val + P3)
           + C12 * (N_Val * N_Val)
           + C (27) * Cos (Pi2 * 26.789872282079852  * Ti + C (28))
           + C (29) * Cos (Pi2 * 39.9911785007835    * Ti + C (30))
           + Mt_A * Cos (Pi2 * 39.9911785007835 * Ti + Mt_P);
      end loop;
      return Res;
   end Meeus_JA_AMO_Series;

   function Meeus_JA_Pot_Series (T : LF_Vec; Deriv : Boolean := False) return LF_Vec is
      Y_Days : constant Long_Float := 365.242189;
      Deg    : constant Long_Float := Ada.Numerics.Pi / 180.0;
      --  Rates in rad/day for Meeus fundamental arguments (D, M, Mp, F, N) and L = F + N
      W_D  : constant Long_Float := (445267.1114034 / 36525.0) * Deg;
      W_M  : constant Long_Float := ( 35999.0502909 / 36525.0) * Deg;
      W_Mp : constant Long_Float := (477198.8675055 / 36525.0) * Deg;
      W_F  : constant Long_Float := (483202.0175233 / 36525.0) * Deg;
      W_N  : constant Long_Float := ( -1934.1362608 / 36525.0) * Deg;
      W_L  : constant Long_Float := W_F + W_N;
      --  Normalize dV/dt by Mf angular frequency (2*W_L) so V and dV/dt share O(1) amplitude scale
      Inv_W_Mf : constant Long_Float := 1.0 / (2.0 * W_L);
      W_Arr : constant array (1 .. 15) of Long_Float := (
          1 => 2.0 * W_L,
          2 => 2.0 * W_L - W_N,
          3 => 2.0 * W_L - 2.0 * W_N,
          4 => W_Mp,
          5 => W_Mp - W_N,
          6 => W_Mp + W_N,
          7 => 2.0 * W_L + W_Mp,
          8 => 2.0 * W_L + W_Mp - W_N,
          9 => 2.0 * W_D,
         10 => 2.0 * W_D - W_Mp,
         11 => 2.0 * W_L - W_Mp,
         12 => 2.0 * W_L + 2.0 * W_Mp,
         13 => 2.0 * (W_L - W_D),
         14 => W_M,
         15 => W_N);
      C   : LF_Vec renames Meeus_JA_Pot_Cur;
      Res : LF_Vec (T'Range);
      Days, Tc, D, M, Mp, F, N, L, Acc : Long_Float;
      Ang : array (1 .. 15) of Long_Float;
   begin
      for I in T'Range loop
         Days := (T (I) - 2000.0) * Y_Days;
         Tc   := Days / 36525.0;
         D  := (297.8501921 + 445267.1114034 * Tc) * Deg;
         M  := (357.5291092 +  35999.0502909 * Tc) * Deg;
         Mp := (134.9633964 + 477198.8675055 * Tc) * Deg;
         F  := ( 93.2720950 + 483202.0175233 * Tc) * Deg;
         N  := (125.0445200 -   1934.1362608 * Tc) * Deg;
         L  := F + N;
         Ang (1)  := 2.0 * L;
         Ang (2)  := 2.0 * L - N;
         Ang (3)  := 2.0 * L - 2.0 * N;
         Ang (4)  := Mp;
         Ang (5)  := Mp - N;
         Ang (6)  := Mp + N;
         Ang (7)  := 2.0 * L + Mp;
         Ang (8)  := 2.0 * L + Mp - N;
         Ang (9)  := 2.0 * D;
         Ang (10) := 2.0 * D - Mp;
         Ang (11) := 2.0 * L - Mp;
         Ang (12) := 2.0 * L + 2.0 * Mp;
         Ang (13) := 2.0 * (L - D);
         Ang (14) := M;
         Ang (15) := N;
         if not Deriv then
            Acc := C (1);
            for J in 1 .. 15 loop
               Acc := Acc + C (2 * J) * Cos (Ang (J)) + C (2 * J + 1) * Sin (Ang (J));
            end loop;
         else
            Acc := 0.0;
            for J in 1 .. 15 loop
               Acc := Acc + (W_Arr (J) * Inv_W_Mf) *
                 (-C (2 * J) * Sin (Ang (J)) + C (2 * J + 1) * Cos (Ang (J)));
            end loop;
         end if;
         Res (I) := Acc;
      end loop;
      return Res;
   end Meeus_JA_Pot_Series;

   function Meeus_Drac_Series (T : LF_Vec) return LF_Vec is
      --  High-latitude Draconic-odd Meeus ch. 47 generator (Wismar/Warne LTE_MLR springboard):
      --  combines normalized sin(bet) [27.2122d Draconic], sin(dec) [27.3216d Tropical],
      --  (a/r)^3 [27.5545d Anomalistic], sin^2(dec) [13.66d Mf], sin^4(dec) [6.82d 4L],
      --  and delta((a/r)^3)*delta(3*sin^2(dec)-1) [9.13d Mt], with LTE_MLR exp(-Damp*|S|).
      W_F    : constant Long_Float := GEM.Getenv ("DRAC_WF",   0.296);
      W_L    : constant Long_Float := GEM.Getenv ("DRAC_WL",   0.129);
      W_M    : constant Long_Float := GEM.Getenv ("DRAC_WM",   0.110);
      W_Mf   : constant Long_Float := GEM.Getenv ("DRAC_WMF", -0.050);
      W_4L   : constant Long_Float := GEM.Getenv ("DRAC_W4L", -0.040);
      W_Mt   : constant Long_Float := GEM.Getenv ("DRAC_WMT",  0.030);
      --  Optional second-order families (default 0 = unchanged): sin^2(beta) [13.606 d, the draconic
      --  fortnight whose annual-strobe alias is the 0.844/0.156 cpy Chandler-band pair] and the
      --  sin(beta)*(a/r)^3 cross term [fD + fA, alias 0.323/0.677 cpy].
      W_D2   : constant Long_Float := GEM.Getenv ("DRAC_WD2",  0.0);
      W_AD   : constant Long_Float := GEM.Getenv ("DRAC_WAD",  0.0);
      Damp   : constant Long_Float := GEM.Getenv ("DRAC_DAMP", -0.019937367);
      Dt_Yr  : constant Long_Float := GEM.Getenv ("DRAC_DT",   3.416666667);
      N      : constant Long_Float := Long_Float (T'Length);
      F_Drac, F_Trop, F_Anom, F_Mf, F_4L, F_Mt, F_D2, F_AD, Hm_Arr, Res : LF_Vec (T'Range);
      Dist_Km, Dec_Rad, Bet_Rad, JD, Rm3, Sd, S2, S_Val : Long_Float;

      procedure Normalize (A : in out LF_Vec) is
         Mu, V : Long_Float := 0.0;
         Sd_A  : Long_Float;
      begin
         for I in A'Range loop
            Mu := Mu + A (I);
         end loop;
         Mu := Mu / N;
         for I in A'Range loop
            A (I) := A (I) - Mu;
            V := V + A (I) * A (I);
         end loop;
         Sd_A := Sqrt (V / N + 1.0E-24);
         for I in A'Range loop
            A (I) := A (I) / Sd_A;
         end loop;
      end Normalize;
   begin
      for I in T'Range loop
         JD := 2451544.5 + (T (I) + Dt_Yr - 2000.0) * Year_Days;
         Lunar_RDB (JD, Dist_Km, Dec_Rad, Bet_Rad);
         Rm3 := (385000.56 / Dist_Km) ** 3;
         Sd  := Sin (Dec_Rad);
         S2  := Sd * Sd;
         F_Drac (I) := Sin (Bet_Rad);
         F_Trop (I) := Sd;
         F_Anom (I) := Rm3;
         F_Mf (I)   := S2;
         F_4L (I)   := S2 * S2;
         Hm_Arr (I) := 3.0 * S2 - 1.0;
      end loop;
      Normalize (F_Drac);
      Normalize (F_Trop);
      Normalize (F_Anom);
      Normalize (F_Mf);
      Normalize (F_4L);
      Normalize (Hm_Arr);
      for I in T'Range loop
         F_Mt (I) := F_Anom (I) * Hm_Arr (I);
         F_D2 (I) := F_Drac (I) * F_Drac (I);
         F_AD (I) := F_Drac (I) * F_Anom (I);
      end loop;
      Normalize (F_Mt);
      Normalize (F_D2);
      Normalize (F_AD);
      for I in T'Range loop
         S_Val := W_F * F_Drac (I) + W_L * F_Trop (I) + W_M * F_Anom (I)
           + W_Mf * F_Mf (I) + W_4L * F_4L (I) + W_Mt * F_Mt (I)
           + W_D2 * F_D2 (I) + W_AD * F_AD (I);
         Res (I) := S_Val * Exp (-Damp * abs (S_Val));
      end loop;
      return Res;
   end Meeus_Drac_Series;
begin
   declare
      N : constant Integer := 17_166;   -- 1880-01-01 to 2021, every 3 days
      S : Long_Float := 0.0;
   begin
      for I in 0 .. N loop
         S := S + Potential (2_407_715.5 + 3.0 * Long_Float (I));
      end loop;
      V_Mean := S / Long_Float (N + 1);
   end;
end GEM.Zonal;
