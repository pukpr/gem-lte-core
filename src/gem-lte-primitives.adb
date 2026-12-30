with GEM.Zonal;
with GEM.Seg_HP;
with GEM.Tidal_Poly;
--  GEM.LTE.Primitives - Core Algorithms for Laplace's Tidal Equation Modeling
--
--  This package body implements the mathematical core of the GEM-LTE climate model:
--
--  KEY ALGORITHMS:
--  1. IIR (Infinite Impulse Response) - Differential equation integrator
--     Models memory/persistence effects in ocean-atmosphere system
--
--  2. FIR (Finite Impulse Response) - Moving average filter  
--     Smooths time series data
--
--  3. Tide_Sum - Tidal forcing superposition
--     Computes sum of multiple periodic tidal constituents
--
--  4. LTE (Laplace's Tidal Equation) - Wave equation solver
--     Models atmospheric/oceanic response to forcing via modulated wave equation
--
--  5. Regression_Factors - Linear least-squares parameter fitting
--     Determines optimal amplitudes/phases for tidal constituents
--
--  MATHEMATICAL BACKGROUND:
--  - Uses long period astronomical tidal cycles (18.6yr, 8.85yr, etc.)
--  - Applies nonlinear modulation via Laplace's Tidal Equation
--  - Fits to observational climate index data (ENSO, IOD, etc.)

with Ada.Long_Float_Text_IO;
with Text_IO;
with Ada.Numerics.Long_Elementary_Functions;
with Ada.Exceptions;
with Ada.Numerics.Generic_Real_Arrays;
with GNAT.OS_Lib;
with Ada.Directories;

--  COMMENTED CODE: Matrix operations package
--  TODO: Can remove - was for experimental matrix-based regression approach
--  Current code uses specialized regression functions instead
--with GEM.Matrices;

package body GEM.LTE.Primitives is

   --  AERO aerosol series (see the spec). Loaded once, at elaboration
   --  (single-threaded), so the worker tasks only ever read it. The file
   --  is checked with Ada.Directories.Exists first: an optional input
   --  must never take the silent OS_Exit path Make_Data uses.
   type Aero_Series is array (Positive range <>) of Long_Float;
   type Aero_Series_P is access Aero_Series;
   Aero_Dates, Aero_Values : Aero_Series_P := null;
   Aero_Lag_Years : constant Long_Float := GEM.Getenv ("AERO_LAG", 0.0);

   procedure Load_Aero is
      Name : constant String := GEM.Getenv ("AERO", "");
      FT   : Text_IO.File_Type;
      Line : String (1 .. 256);
      Last : Natural;
      N    : Natural := 0;
      Max  : constant := 100_000;
      D, V : Aero_Series (1 .. Max);
   begin
      if Name'Length = 0 or else not Ada.Directories.Exists (Name) then
         if Name'Length > 0 then
            Text_IO.Put_Line ("AERO file " & Name & " not found -- aero off");
         end if;
         return;
      end if;
      Text_IO.Open (FT, Text_IO.In_File, Name);
      while not Text_IO.End_Of_File (FT) and N < Max loop
         Text_IO.Get_Line (FT, Line, Last);
         declare
            S     : constant String := Line (1 .. Last);
            Split : Natural := 0;
         begin
            for I in S'Range loop
               if S (I) = ' ' or S (I) = ASCII.HT or S (I) = ',' then
                  if I > S'First then
                     Split := I;
                     exit;
                  end if;
               end if;
            end loop;
            if Split > S'First then
               N := N + 1;
               D (N) := Long_Float'Value (S (S'First .. Split - 1));
               V (N) := Long_Float'Value (S (Split + 1 .. S'Last));
            end if;
         exception
            when Constraint_Error =>
               null;  -- header or malformed line: skip
         end;
      end loop;
      Text_IO.Close (FT);
      if N >= 2 then
         Aero_Dates := new Aero_Series'(D (1 .. N));
         Aero_Values := new Aero_Series'(V (1 .. N));
         Text_IO.Put_Line ("AERO " & Name & ":" & N'Img & " rows, lag"
                           & Aero_Lag_Years'Img & " yr");
      end if;
   end Load_Aero;

   --  Optional external tidal forcing file (EXT_TIDE_FILE): 2-column
   --  (Date, Value) table interpolated onto Template(I).Date in Tide_Sum.
   --  Loaded lazily on first call so both env vars and lt.exe.resp work.
   Ext_Tide_Dates, Ext_Tide_Values : Aero_Series_P := null;
   Ext_Tide_Checked : Boolean := False;

   procedure Load_Ext_Tide is
      Name : constant String := GEM.Getenv ("EXT_TIDE_FILE", "");
      FT   : Text_IO.File_Type;
      Line : String (1 .. 256);
      Last : Natural;
      N    : Natural := 0;
      Max  : constant := 100_000;
      D, V : Aero_Series (1 .. Max);
   begin
      Ext_Tide_Checked := True;
      if Name'Length = 0 or else not Ada.Directories.Exists (Name) then
         if Name'Length > 0 then
            Text_IO.Put_Line ("EXT_TIDE_FILE " & Name & " not found");
         end if;
         return;
      end if;
      Text_IO.Open (FT, Text_IO.In_File, Name);
      while not Text_IO.End_Of_File (FT) and N < Max loop
         Text_IO.Get_Line (FT, Line, Last);
         declare
            S     : constant String := Line (1 .. Last);
            Split : Natural := 0;
         begin
            for I in S'Range loop
               if S (I) = ' ' or S (I) = ASCII.HT or S (I) = ',' then
                  if I > S'First then
                     Split := I;
                     exit;
                  end if;
               end if;
            end loop;
            if Split > S'First then
               N := N + 1;
               D (N) := Long_Float'Value (S (S'First .. Split - 1));
               V (N) := Long_Float'Value (S (Split + 1 .. S'Last));
            end if;
         exception
            when Constraint_Error =>
               null;
         end;
      end loop;
      Text_IO.Close (FT);
      if N >= 2 then
         Ext_Tide_Dates := new Aero_Series'(D (1 .. N));
         Ext_Tide_Values := new Aero_Series'(V (1 .. N));
         Text_IO.Put_Line ("EXT_TIDE_FILE " & Name & ":" & N'Img & " rows");
      end if;
   end Load_Ext_Tide;

   function Ext_Tide_At (T : Long_Float) return Long_Float is
      Lo, Hi, Mid : Positive;
      F           : Long_Float;
   begin
      if Ext_Tide_Dates = null then
         return 0.0;
      end if;
      Lo := Ext_Tide_Dates'First;
      Hi := Ext_Tide_Dates'Last;
      if T < Ext_Tide_Dates (Lo) - 1.0E-4 or else T > Ext_Tide_Dates (Hi) + 1.0E-4 then
         return 0.0;
      end if;
      if T <= Ext_Tide_Dates (Lo) then
         return Ext_Tide_Values (Lo);
      elsif T >= Ext_Tide_Dates (Hi) then
         return Ext_Tide_Values (Hi);
      end if;
      while Hi - Lo > 1 loop
         Mid := (Lo + Hi) / 2;
         if Ext_Tide_Dates (Mid) <= T then
            Lo := Mid;
         else
            Hi := Mid;
         end if;
      end loop;
      F := (T - Ext_Tide_Dates (Lo)) / (Ext_Tide_Dates (Hi) - Ext_Tide_Dates (Lo));
      return Ext_Tide_Values (Lo) + F * (Ext_Tide_Values (Hi) - Ext_Tide_Values (Lo));
   end Ext_Tide_At;

   --  ALPHA piecewise gain (2026-10-02, replaces the exp(-alpha*|F-M_Min|)
   --  envelope tried first): the summed winding (LTE modulation) term is
   --  multiplied by ALPHA_GAIN while the manifold F is within an Alpha
   --  fraction of its minimum negative excursion, F - M_Min <=
   --  Alpha*|M_Min|, AND that term is positive; negative excursions and
   --  everything outside the window are unchanged. Alpha_Gain itself only
   --  answers the window question; callers apply the sign condition.
   --  ALPHA_GAIN (default 2.0 = doubling) sets the factor.
   Alpha_Boost : constant Long_Float := GEM.Getenv ("ALPHA_GAIN", 2.0);

   --  With legs, ALPHA_GAIN may be set in a leg's own response file. The
   --  values are read once here (the gain is used per sample, too often for
   --  a lookup each time) and picked by the calling task's leg number.
   type Leg_Gains is array (0 .. 16) of Long_Float;
   function Read_Leg_Gains return Leg_Gains is
      G : Leg_Gains := (others => Alpha_Boost);
   begin
      for L in 1 .. 16 loop
         GEM.Set_Leg (L);
         G (L) := GEM.Getenv ("ALPHA_GAIN", Alpha_Boost);
      end loop;
      GEM.Set_Leg (0);
      return G;
   end Read_Leg_Gains;
   Leg_Boost : constant Leg_Gains := Read_Leg_Gains;

   function Alpha_Gain (F, M_Min, Alpha : Long_Float) return Long_Float is
   begin
      if Alpha > 0.0 and then F - M_Min <= Alpha * abs M_Min then
         return Leg_Boost (Integer'Min (16, GEM.Leg));
      else
         return 1.0;
      end if;
   end Alpha_Gain;

   --  ALPHA_SLOPE (months, default 0 = off): with a window W > 0 the
   --  quantity tested by the ALPHA window is no longer the manifold value
   --  but its SIGNED SLOPE, the centred difference over +/- W/2 months
   --  (manifold units per year). ALPHA_SIGN selects the side: -1 (default)
   --  gates on the steepest FALLING stretches, +1 on the steepest RISING
   --  ones (the slope is negated so the same "within an Alpha fraction of
   --  the minimum" test applies). Used for the original-quadrature
   --  manifold, where the large El Ninos sit on strongly negative ~1 yr
   --  slopes rather than at a manifold extreme.
   Alpha_Slope_W : constant Integer := GEM.Getenv ("ALPHA_SLOPE", 0);
   Alpha_Side    : constant Long_Float := GEM.Getenv ("ALPHA_SIGN", -1.0);

   function Alpha_Signal (F : Data_Pairs; I : Integer) return Long_Float is
   begin
      if Alpha_Slope_W <= 0 then
         return F (I).Value;
      end if;
      declare
         H : constant Integer := Integer'Max (1, Alpha_Slope_W / 2);
         A : constant Integer := Integer'Max (F'First, I - H);
         B : constant Integer := Integer'Min (F'Last, I + H);
         S : Long_Float := 0.0;
      begin
         if B > A and then F (B).Date > F (A).Date then
            S := (F (B).Value - F (A).Value) / (F (B).Date - F (A).Date);
         end if;
         return (if Alpha_Side > 0.0 then -S else S);
      end;
   end Alpha_Signal;

   function Aero_On return Boolean is (Aero_Dates /= null);

   --  ANNUAL_DITHER (2026-10-03): a dummy annual signal is added to the
   --  manifold before the winding nonlinearity (solution.adb); the model
   --  is then compared as an ANOMALY, the way the data were made: the
   --  strictly periodic seasonal pattern (monthly climatology minus its
   --  mean) is removed from the model output and, consistently, from the
   --  manifold-derived regression columns. Only nonlinear products that
   --  are not strictly annual survive (J0 damping of each winding,
   --  rectified low-frequency terms).
   Dither_On : constant Boolean :=
     Long_Float'(GEM.Getenv ("ANNUAL_DITHER", 0.0)) /= 0.0;

   --  SAMPLING (samples per year, default 12 = monthly data): the lag term
   --  IR reaches back one year, i.e. Year_Lag samples (12 for monthly data).
   --  Read where it is used (not once at package level) so that a worker
   --  task on a leg with its own SAMPLING gets its own value.

   function IR_Lag_Samples return Integer is
      S : constant Long_Float := GEM.Getenv ("SAMPLING", 12.0);
      Months : constant Long_Float := GEM.Getenv ("IR_LAG", 12.0);
   begin
      if Months = 12.0 then
         return Integer (S);   -- one year: the original expression
      end if;
      return Integer'Max (1, Integer (Months * S / 12.0));
   end IR_Lag_Samples;

   function Month_Of (Date : Long_Float) return Integer is
     (Integer (Long_Float'Floor ((Date - Long_Float'Floor (Date)) * 12.0
                                 + 0.5)) mod 12);

   function Remove_Climatology (X : Data_Pairs) return Data_Pairs is
      R : Data_Pairs := X;
      Sum : array (0 .. 11) of Long_Float := (others => 0.0);
      Cnt : array (0 .. 11) of Natural := (others => 0);
      All_Mean : Long_Float := 0.0;
      N : Natural := 0;
   begin
      for I in X'Range loop
         Sum (Month_Of (X (I).Date)) := Sum (Month_Of (X (I).Date)) + X (I).Value;
         Cnt (Month_Of (X (I).Date)) := Cnt (Month_Of (X (I).Date)) + 1;
      end loop;
      for M in 0 .. 11 loop
         if Cnt (M) > 0 then
            Sum (M) := Sum (M) / Long_Float (Cnt (M));
            All_Mean := All_Mean + Sum (M);
            N := N + 1;
         end if;
      end loop;
      if N > 0 then
         All_Mean := All_Mean / Long_Float (N);
      end if;
      for I in X'Range loop
         if Cnt (Month_Of (X (I).Date)) > 0 then
            R (I).Value := X (I).Value - (Sum (Month_Of (X (I).Date)) - All_Mean);
         end if;
      end loop;
      return R;
   end Remove_Climatology;

   --  Signed power sign(X)*|X|**P; 0.0 at X = 0 (Long_Float "**" with a
   --  real exponent is undefined for a zero or negative base).
   function SPow (X, P : Long_Float) return Long_Float is
      use Ada.Numerics.Long_Elementary_Functions;
   begin
      if X = 0.0 then
         return 0.0;
      elsif X > 0.0 then
         return X**P;
      else
         return -((-X)**P);
      end if;
   end SPow;

   function Aero_Lag return Long_Float is (Aero_Lag_Years);

   function Aero_Value (Date : in Long_Float) return Long_Float is
      T : constant Long_Float := Date - Aero_Lag_Years;
   begin
      if Aero_Dates = null
        or else T < Aero_Dates (Aero_Dates'First)
        or else T > Aero_Dates (Aero_Dates'Last)
      then
         return 0.0;
      end if;
      for I in Aero_Dates'First + 1 .. Aero_Dates'Last loop
         if T <= Aero_Dates (I) then
            declare
               T0 : constant Long_Float := Aero_Dates (I - 1);
               W  : constant Long_Float :=
                 (if Aero_Dates (I) > T0
                  then (T - T0) / (Aero_Dates (I) - T0) else 0.0);
            begin
               return Aero_Values (I - 1) +
                 W * (Aero_Values (I) - Aero_Values (I - 1));
            end;
         end if;
      end loop;
      return Aero_Values (Aero_Values'Last);
   end Aero_Value;

   --  Configuration flags from environment variables
   Aliased_Period : constant Boolean := GEM.Getenv ("ALIAS", False);
   --  TIDE_LEGACY=TRUE restores the pre-2026-10-06 tidal sum, for re-scoring
   --  archived fits: the climate forcing in cos while the dLOD calibration
   --  (and its phases) use sin, and the jerk term without the Amplitude
   --  factor. Default (FALSE): sin throughout, jerk scaled by Amplitude.
   Tide_Legacy : constant Boolean := GEM.Getenv ("TIDE_LEGACY", False);
   --  LOD_FLOOR (cycles/year, default 0 = off): damping floor on the
   --  LOD_TERM line factor, Lod / Freq -> Lod / sqrt (Freq**2 + Floor**2)
   --  (sign of Freq kept). LOD_TERM / Freq is a Coriolis-like f/omega gain;
   --  without a floor it multiplies the 18.6-yr line ~500x more than Mf.
   Lod_Floor : constant Long_Float := GEM.Getenv ("LOD_FLOOR", 0.0);
   Min_Entropy : constant Boolean := GEM.Getenv ("METRIC", "") = "ME";
   Linear_Step : constant Boolean := GEM.Getenv ("STEP", True);
   Every_N_Line : constant Integer := GEM.Getenv ("EVERY", 1);
   Magnify : constant Integer := GEM.Getenv ("MAG", 1);
   Clip : constant Long_Float := GEM.Getenv ("CLIP", 0.0);
   Start_Year : constant Long_Float := GEM.Getenv ("CC_START", 0.0);
   End_Year : constant Long_Float := GEM.Getenv ("CC_END", 999_999_999.0);
   Sinc : constant Long_Float := GEM.Getenv ("SINC", 0.0);
   Custom_Tide : constant Boolean := GEM.Getenv ("CUSTOM", False);

   --  Ridge (Tikhonov/L2) penalty added to Regression_Coefficients' normal
   --  equations, shrinking the OLS-fit level/k0/per-mode amp-phase/trend/
   --  accel/annual coefficients toward zero instead of letting them freely
   --  absorb whatever the training window happens to contain. 0.0 (default)
   --  reproduces the exact unregularized behavior; RIDGE also improves the
   --  conditioning of Regressors_T * Regressors, so it should reduce
   --  "Singular result" failures as a side effect even at small values.
   Ridge_Lambda : constant Long_Float := GEM.Getenv ("RIDGE", 0.0);

   --  WRIDGE (default 0.0 = off): ridge on the winding sin/cos columns only,
   --  growing with winding number, so a winding at k costs
   --  WRIDGE * (|k| / WRIDGE_K)**WRIDGE_P relative to its own column energy
   --  (rows/2). P = 2 is the smoothness (Sobolev) prior on the transfer
   --  m(F): the integral of m'(F)**2 weights each amplitude by k**2. High
   --  windings are shrunk and contribute little to the score until the data
   --  demand them, so the search grows the fit from the low windings first.
   Winding_Ridge : constant Long_Float := GEM.Getenv ("WRIDGE", 0.0);
   Winding_Ridge_K : constant Long_Float := GEM.Getenv ("WRIDGE_K", 1.0);
   Winding_Ridge_P : constant Long_Float := GEM.Getenv ("WRIDGE_P", 2.0);

   --  Returns true if using minimum entropy metric for optimization
   function Is_Minimum_Entropy return Boolean is
   begin
      return Min_Entropy;
   end Is_Minimum_Entropy;

   --  Reduce: Downsample time series by averaging every N points
   --  Used to coarsen data resolution for faster computation
   function Reduce
     (Raw : in Data_Pairs; -- Raw starts with line 1
      Every : in Positive) return Data_Pairs
   is
      Res : Data_Pairs (1 .. Raw'Length / Every) := (others => (0.0, 0.0));
   begin
      for I in Res'Range loop
         for J in I * Every .. I * Every + Every - 1 loop
            Res (I).Value := Res (I).Value + Raw (J - Every + 1).Value;
         end loop;
         Res (I).Value := Res (I).Value / Long_Float (Every);
         Res (I).Date := Raw (I * Every - Every / 2).Date;
      end loop;
      return Res;
   end Reduce;

   --  Expand: Upsample time series by linear interpolation
   --  Increases temporal resolution by factor of Mag
   function Expand
     (Raw : in Data_Pairs; -- Raw starts with line 1
      Mag : in Positive) return Data_Pairs
   is
      Res : Data_Pairs (1 .. Raw'Length * Mag) := (others => (0.0, 0.0));
      Stride : Integer := 1;
   begin
      for I in Raw'First .. Raw'Last - 1 loop
         for J in 0 .. Mag - 1 loop
            Res (Stride + J).Value :=
              Raw (I).Value +
              (Raw (I + 1).Value - Raw (I).Value) * Long_Float (J) /
                Long_Float (Mag);
            Res (Stride + J).Date :=
              Raw (I).Date +
              (Raw (I + 1).Date - Raw (I).Date) * Long_Float (J) /
                Long_Float (Mag);
         end loop;
         Stride := Stride + Mag;
      end loop;
      Res (Raw'Length * Mag).Value := Raw (Raw'Last).Value;
      Res (Raw'Length * Mag).Date := Raw (Raw'Last).Date;
      return Res;
   end Expand;

   function File_Lines (Name : String) return Integer is
      Data : Text_IO.File_Type;
      Count : Integer := 0;
   begin
      if Name = "" then
         return 0;
      end if;
      --  "shared=yes": several tasks read the same reference file at once
      --  (both threads' CompareRef in TEST_ONLY); without it GNAT raises
      --  USE_ERROR "reopening shared file" and the caller got 0 records.
      Text_IO.Open (File => Data, Mode => Text_IO.In_File, Name => Name,
                    Form => "shared=yes");
      loop
         Text_IO.Skip_Line (Data);
         Count := Count + 1;
      end loop;
   exception
      when Text_IO.End_Error =>
         Text_IO.Close (File => Data);
         return Count;
      when Text_IO.Name_Error =>
         Text_IO.Put_Line (Name & " not found?");
         raise Text_IO.Name_Error;
      when E : others =>
         Text_IO.Put_Line (Ada.Exceptions.Exception_Information (E));
         return 0;
   end File_Lines;

   function Make_Data (Name : String) return Data_Pairs is
      Lines : Integer := File_Lines (Name);
      Data : Text_IO.File_Type;
      Date, Value : Long_Float;
      Arr : Data_Pairs (1 .. Lines);
      Val : Long_Float;
   begin
      if Lines = 0 then
         return Arr;
      end if;
      --  "shared=yes": several tasks read the same reference file at once
      --  (both threads' CompareRef in TEST_ONLY); without it GNAT raises
      --  USE_ERROR "reopening shared file" and the caller got 0 records.
      Text_IO.Open (File => Data, Mode => Text_IO.In_File, Name => Name,
                    Form => "shared=yes");
      for I in 1 .. Lines loop
         Ada.Long_Float_Text_IO.Get (File => Data, Item => Date);
         Ada.Long_Float_Text_IO.Get (File => Data, Item => Value);
         Text_IO.Skip_Line (Data);
         -- Text_IO.Put_Line(Date'Img & " " & Value'Img);
         if Clip > 0.0 then
            if Value > Clip then
               Val := Clip;
            elsif Value < -Clip then
               Val := -Clip;
            else
               Val := Value;
            end if;
            Arr (I) := (Date, Val);
         else
            Arr (I) := (Date, Value);
         end if;
      end loop;
      Text_IO.Close (File => Data);
      if Every_N_Line = 1 then
         return Arr;
      else
         return Reduce (Arr, Every_N_Line);
      end if;
   exception
      when E : others =>
         Text_IO.Put_Line (Ada.Exceptions.Exception_Information (E));
         GNAT.OS_Lib.OS_Exit (0);
         return Arr;
   end Make_Data;

   --  IIR: Infinite Impulse Response filter (integrator/differential equation solver)
   --
   --  Implements a recursive filter that models accumulation and dissipation:
   --    Output[i] = Input[i] + lagA*Output[i-1] - Ramp
   --
   --  Where Ramp provides asymmetric damping (sign-dependent dissipation).
   --  This creates "memory" in the system, modeling ocean heat content persistence.
   --
   --  UNUSED PARAMETERS (Compiler Warning):
   --  - lagA, lagB: Reserved for higher-order feedback (never implemented)
   --  - iB, iC: Additional initial conditions (single iA proved sufficient)
   --  - mA, mB: Annual modulation parameters (modulation handled elsewhere)
   --
   --  RATIONALE: Interface designed for extensibility but simpler first-order
   --  implementation proved adequate. Keeping interface for API stability.
   --
   --  Parameters:
   --    lagA, lagB, lagC - Lag coefficients (feedback gains)
   --    iA, iB, iC - Initial conditions
   --    Start - Start time for forward integration
   --    mA, mB - Modulation parameters (for annual cycle effects)
   --
   --  Note: Can run backwards from Start point to create pre-history
   function IIR
     (Raw : in Data_Pairs; lagA, lagC : in Long_Float;
      iA : in Long_Float := 0.0;
      Start : in Long_Float := Long_Float'First;
      lagB : in Long_Float := 0.0;
      iC : in Long_Float := 0.0)
      return Data_Pairs
   is
      Use_AR2 : constant Boolean := GEM.Getenv ("IIR_AR2", False);
      IIR_Mod : constant Boolean := GEM.Getenv ("IIR_MOD", False);
      Use_R2M : constant Boolean := (lagB /= 0.0) or else IIR_Mod;
      Fir1 : constant Long_Float := GEM.Getenv ("INPUT_FIR1", 0.0);
      Fir2 : constant Long_Float := GEM.Getenv ("INPUT_FIR2", 0.0);
      Use_Fir : constant Boolean := (Fir1 /= 0.0 or else Fir2 /= 0.0);
      Res : Data_Pairs := Raw;
      Start_Index : Integer;
      Ramp : Long_Float;
      Mem : Long_Float;
      Q_Val : Long_Float;
      Pi : constant Long_Float := Ada.Numerics.Pi;
      use Ada.Numerics.Long_Elementary_Functions;

   begin
      for I in Raw'Range loop
         Start_Index := I;
         exit when Raw (I).Date > Start;
      end loop;

      --  March 2025 GEM_LTE_6yr.ads 2nd-order IIR (R2M /= 0 or IIR_MOD = TRUE):
      --  unclamped lagA (= 1 - mA), lagB (= R2M * mA), Raw(I-1), and optional
      --  annual cosine modulation (1 - cos(2*pi*t + iC)) on the lagC friction.
      if Use_R2M then
         if Start_Index + 1 <= Raw'Last then
            Res (Start_Index + 1).Value := 0.0;
         end if;
         if Start_Index + 2 <= Raw'Last then
            Res (Start_Index + 2).Value := 0.0;
         end if;
         if Start_Index + 3 <= Raw'Last then
            Res (Start_Index + 3).Value := iA;
         end if;
         for I in Start_Index + 4 .. Raw'Last loop
            if IIR_Mod then
               Ramp :=
                 Long_Float'Copy_Sign (lagC, Res (I - 1).Value)
                 * (1.0 - Cos (2.0 * Pi * Raw (I).Date + iC));
            else
               Ramp := Long_Float'Copy_Sign (lagC, Res (I - 1).Value);
            end if;
            Res (I).Value :=
              Raw (I - 1).Value
              + lagA * Res (I - 1).Value
              + lagB * Res (I - 2).Value
              - Ramp;
         end loop;
         return Res;
      end if;

      if lagA > 1.0 then
         Mem := 1.0;
      elsif lagA < 0.0 then
         Mem := 0.0;
      else
         Mem := lagA;
      end if;

      -- The first few values are sensitive to prior information so can adjust
      -- these for better fits in the early part of the time series.
      Res (Start_Index).Value := iA;
      for I in Start_Index + 1 .. Raw'Last loop
         if Use_Fir then
            Q_Val := (1.0 - Fir1 - Fir2) * Raw (I).Value
              + (if I > Raw'First then Fir1 * Raw (I - 1).Value else 0.0)
              + (if I < Raw'Last  then Fir2 * Raw (I + 1).Value else 0.0);
         else
            Q_Val := Raw (I).Value;
         end if;
         if Use_AR2 then
            Res (I).Value := Q_Val + Mem * Res (I - 1).Value
              + (if I > Start_Index + 1 then lagC * Res (I - 2).Value else 0.0);
         else
            Ramp := Long_Float'Copy_Sign (lagC, Res (I - 1).Value);
            Res (I).Value := Q_Val + Mem * Res (I - 1).Value - Ramp;
         end if;
      end loop;

   -- If Start is inside the series, create "pre-history" by running
   -- backwards -- using the EXACT algebraic inverse of the forward step
   -- above, not a separate heuristic. Forward:
   --   Res(I) = Raw(I) + Mem*Res(I-1) - Copy_Sign(lagC, Res(I-1))
   -- Copy_Sign's dependence on the SIGN of the unknown Res(I-1) makes
   -- this piecewise rather than a single division, but each piece is
   -- closed-form and exactly invertible where it applies:
   --   assume Res(I-1) >= 0: Res(I-1) = (Res(I)-Raw(I)+lagC) / Mem
   --   assume Res(I-1) <  0: Res(I-1) = (Res(I)-Raw(I)-lagC) / Mem
   -- Exactly one candidate is self-consistent with its own sign
   -- assumption whenever the two candidates don't straddle zero (the
   -- usual case -- verified to machine precision, 9.3e-15, on a 1128-
   -- step synthetic round-trip test in iir_invariant_test.adb). This
   -- REPLACES an earlier heuristic ("Res(I-1) := -Raw(I-1) + Mem*Res(I)
   -- + Copy_Sign(lagC, Res(I))") that was a plausible-looking but NOT
   -- algebraically exact inverse -- confirmed by that same test, which
   -- caught a ~2.5-unit round-trip discrepancy under the old formula.
   --
   -- Two edge cases, both real and both handled explicitly rather than
   -- left to divide-by-zero or silent ambiguity:
   --   * Mem = 0.0 (lagA <= 0.0, an unusual fitted configuration): the
   --     forward step no longer depends on Res(I-1)'s MAGNITUDE at all
   --     (only Copy_Sign's SIGN), so it is genuinely not invertible for
   --     magnitude -- division would raise Constraint_Error. Falls back
   --     to the old heuristic's shape in this singular case only.
   --   * The two candidates straddle zero (both self-consistent, or
   --     neither is): a real, provable dead zone of half-width lagC
   --     around Res(I)-Raw(I) where the forward map is many-to-one, so
   --     no inverse can be exact by construction, not just by omission --
   --     falls back to averaging the two candidates. Not instrumented
   --     here (IIR's signature stays unchanged so no call site needs
   --     updating); iir_invariant_test.adb checks directly that this
   --     never triggers for representative synthetic and real-manifold
   --     cases, where lagC is tiny relative to Forcing's own amplitude.
   --     A region whose own fitted lagC is instead large relative to its
   --     typical Forcing amplitude would hit this often and should not
   --     trust backward extrapolation without re-checking.
      for I in reverse (Raw'First + 1) .. Start_Index loop
         if Mem <= 0.0 then
            Ramp := Long_Float'Copy_Sign (lagC, Res (I).Value);
            Res (I - 1).Value := -Raw (I - 1).Value + Mem*Res (I).Value + Ramp;
         else
            declare
               Cand_Pos : constant Long_Float :=
                 (Res (I).Value - Raw (I).Value + lagC) / Mem;
               Cand_Neg : constant Long_Float :=
                 (Res (I).Value - Raw (I).Value - lagC) / Mem;
            begin
               if Cand_Pos >= 0.0 then
                  Res (I - 1).Value := Cand_Pos;
               elsif Cand_Neg < 0.0 then
                  Res (I - 1).Value := Cand_Neg;
               else
                  Res (I - 1).Value := 0.5 * (Cand_Pos + Cand_Neg);
               end if;
            end;
         end if;
      end loop;

      return Res;
   end IIR;

   function Extend_Backward
     (D : in Data_Pairs; Target_First_Date : in Long_Float;
      Sampling_Per_Year : in Long_Float) return Data_Pairs
   is
      First_Date : constant Long_Float := D (D'First).Date;
   begin
      if Target_First_Date >= First_Date then
         return D;
      end if;
      declare
         N_Extra : constant Integer :=
           Integer (Long_Float'Ceiling
             ((First_Date - Target_First_Date) * Sampling_Per_Year));
         Result : Data_Pairs (D'First - N_Extra .. D'Last);
      begin
         for K in 0 .. N_Extra - 1 loop
            Result (D'First - N_Extra + K) :=
              (Date => First_Date - Long_Float (N_Extra - K) / Sampling_Per_Year,
               Value => 0.0);
         end loop;
         Result (D'First .. D'Last) := D;
         return Result;
      end;
   end Extend_Backward;


   --  FIR: Finite Impulse Response filter (3-point moving average/boxcar filter)
   --
   --  Smooths time series using weighted average of neighboring points:
   --    Output[i] = Behind*Input[i-1] + Current*Input[i] + Ahead*Input[i+1]
   --
   --  Typical usage: Behind=1, Current=2, Ahead=1 (normalized) for simple smoothing
   --
   --  Does NOT have memory (unlike IIR) - each output depends only on local input
   function FIR
     (Raw : in Data_Pairs; Behind, Current, Ahead : in Long_Float)
      return Data_Pairs
   is
      Res : Data_Pairs := Raw;
   begin
      for I in Raw'First + 1 .. Raw'Last - 1 loop
         Res (I).Value :=
           Behind * Raw (I - 1).Value + Current * Raw (I).Value +
           Ahead * Raw (I + 1).Value;
      end loop;
      return Res;
   end FIR;

   -- Amplifies a tidal time series with an impulse array (i.e. Dirac comb)
   function Amplify
     (Raw : in Data_Pairs; Offset, Ramp, Start : in Long_Float;
      Bg_Add : in Long_Float := 0.0)
      return Data_Pairs
   is
      Imp_BG : constant Long_Float :=
        (if GEM.Getenv ("IMPULSE_BG", "") /= ""
         then GEM.Getenv ("IMPULSE_BG", 0.0)
         else Bg_Add);
      Imp_DC : constant Long_Float := GEM.Getenv ("IMPULSE_DC", 0.0);
      Res : Data_Pairs := Raw;
   begin
      for I in Raw'Range loop
         -- Res(I).Value := Offset + Raw(I).Value * Impulse(Raw(I).Date + Ramp*(Raw(I).Date-Start));
         Res (I).Value :=
           (Raw (I).Value + Imp_BG) *
           Impulse
             (Raw (I).Date + Ramp * (Raw (I).Date - Start) +
              Offset / 1_000_000.0 * (Raw (I).Date - Start)**2) + Imp_DC;
      end loop;
      return Res;
   end Amplify;

   -- Conventional tidal series summation or superposition of cycles
   --  Integ (shfT, from the caller) is a jerk factor: each line gets
   --  Integ * Freq * Amplitude in quadrature, i.e. the series plus
   --  (Integ / 2 pi) times its time derivative. 2026-10-06: restored the
   --  Amplitude factor, lost in a refactor; without it every line,
   --  however weak, got a component of size Integ * Freq.
   function Tide_Sum_Diff
     (Template : in Data_Pairs; Constituents : in Long_Periods_Amp_Phase;
      Periods : in Long_Periods; Ref_Time : in Long_Float := 0.0;
      Scaling : in Long_Float := 1.0; Cos_Phase : in Boolean := True;
      Year_Len : in Long_Float := Year_Length; Integ : in Long_Float := 0.0;
      Lod : in Long_Float := 0.0) return Data_Pairs
   is
      Pi : Long_Float := Ada.Numerics.Pi;
      Time : Long_Float;
      Res : Data_Pairs := Template;
      One : constant Long_Float := 1.0;
      Partition : constant Integer := 7; -- 4
      --  LOD factor per line: Lod / Freq (the jerk is Integ * Freq),
      --  capped by LOD_FLOOR for the long-period lines
      function Lod_F (Freq : Long_Float) return Long_Float is
        (if Lod = 0.0 or else Freq = 0.0 then 0.0
         elsif Lod_Floor = 0.0 then Lod / Freq
         else Lod / (Freq * Ada.Numerics.Long_Elementary_Functions.Sqrt
                       (1.0 + (Lod_Floor / Freq)**2)));
   begin
      for I in Template'Range loop
         Time := Template (I).Date + Ref_Time;
         declare
            TF1, TF2 : Long_Float := 0.0;
            use Ada.Numerics.Long_Elementary_Functions;
         begin
            for J in Constituents'First .. Constituents'First + Partition loop
               declare
                  L : Amp_Phase renames Constituents (J);
                  Freq : Long_Float := Year_Len / Periods (J);
               begin
                  if Aliased_Period then
                     Freq := Long_Float'Remainder (Freq, One);
                  end if;
                  if L.Amplitude /= 0.0 then
                     if Cos_Phase then
                        TF1 :=
                          TF1 +
                          L.Amplitude * (Cos (2.0 * Pi * Freq * Time + L.Phase)) -
                            Integ * Freq * (if Tide_Legacy then 1.0 else L.Amplitude) * (Sin (2.0 * Pi * Freq * Time + L.Phase))
                            + Lod_F (Freq) * L.Amplitude * Sin (2.0 * Pi * Freq * Time + L.Phase);
                     else
                        TF1 :=
                          TF1 +
                          L.Amplitude * (Sin (2.0 * Pi * Freq * Time + L.Phase)) +
                            Integ * Freq * (if Tide_Legacy then 1.0 else L.Amplitude) * (Cos (2.0 * Pi * Freq * Time + L.Phase))
                            - Lod_F (Freq) * L.Amplitude * Cos (2.0 * Pi * Freq * Time + L.Phase);
                     end if;
                  end if;
               end;
            end loop;
            for J in Constituents'First + Partition + 1 .. Constituents'Last
            loop
               declare
                  L : Amp_Phase renames Constituents (J);
                  Freq : Long_Float := Year_Len / Periods (J);
               begin
                  if Aliased_Period then
                     Freq := Long_Float'Remainder (Freq, One);
                  end if;
                  if L.Amplitude /= 0.0 then
                     if Cos_Phase then
                        TF2 :=
                          TF2 +
                          L.Amplitude * (Cos (2.0 * Pi * Freq * Time + L.Phase)) -
                            Integ * Freq * (if Tide_Legacy then 1.0 else L.Amplitude) * (Sin (2.0 * Pi * Freq * Time + L.Phase))
                            + Lod_F (Freq) * L.Amplitude * Sin (2.0 * Pi * Freq * Time + L.Phase);
                     else
                        TF2 :=
                          TF2 +
                          L.Amplitude * (Sin (2.0 * Pi * Freq * Time + L.Phase)) +
                            Integ * Freq * (if Tide_Legacy then 1.0 else L.Amplitude) * (Cos (2.0 * Pi * Freq * Time + L.Phase))
                            - Lod_F (Freq) * L.Amplitude * Cos (2.0 * Pi * Freq * Time + L.Phase);
                     end if;
                  end if;
               end;
            end loop;
            Res (I) := (Time, TF1 + TF2 + Scaling * TF1 * TF2);
         end;
      end loop;
      return Res;
   end Tide_Sum_Diff;

-- Conventional tidal series summation or superposition of cycles
   function Tide_Sum_Custom
     (Template : in Data_Pairs; Constituents : in Long_Periods_Amp_Phase;
      Periods : in Long_Periods; Ref_Time : in Long_Float := 0.0;
      Scaling : in Long_Float := 1.0; Cos_Phase : in Boolean := True;
      Year_Len : in Long_Float := Year_Length; Integ : in Long_Float := 0.0;
      Ext_Forcing : in Data_Pairs := Empty_Data;
      Ext_Factor : in Long_Float := 0.0; Ext_Phase : in Long_Float := 0.0;
      Ext_Amp : in Long_Float := 0.0) return Data_Pairs
   is
      Pi : Long_Float := Ada.Numerics.Pi;
      Time : Long_Float;
      Res : Data_Pairs := Template;
      D, A, T, DD, TD, FF, DPlain, N, F : Long_Float;
      TF : Long_Float;
      pragma Unreferenced
        (Integ, Scaling, Cos_Phase, Ext_Forcing, Ext_Factor, Ext_Phase,
         Ext_Amp);
      --  sin unless TIDE_LEGACY (the phases are calibrated in sin).
      function Cs (X : Long_Float) return Long_Float is
        (if Tide_Legacy then Ada.Numerics.Long_Elementary_Functions.Cos (X)
         else Ada.Numerics.Long_Elementary_Functions.Sin (X));
   begin
      for I in Template'Range loop
         Time := Template (I).Date + Ref_Time;
         declare -- uses 18.6y and 173
            use Ada.Numerics.Long_Elementary_Functions;
            L : Amp_Phase renames Constituents (2);
            Freq : Long_Float := Year_Len / Periods (2);
            HF : Amp_Phase renames Constituents (5);
            HP : Long_Float := Year_Len / Periods (5);
            NF : Amp_Phase renames Constituents (11);
            NP : Long_Float := Year_Len / Periods (11);
         begin
            D :=
              L.Amplitude *
              (Cos
                 (2.0 * Pi * Freq * Time + L.Phase +
                  HF.Amplitude * Cs (2.0 * Pi * HP * Time + HF.Phase) +
                  NF.Amplitude * Cs (2.0 * Pi * NP * Time + NF.Phase)));
         end;
         declare
            use Ada.Numerics.Long_Elementary_Functions;
            L : Amp_Phase renames Constituents (9);
            Freq : Long_Float := Year_Len / Periods (9);
            PF : Amp_Phase renames Constituents (14);
            PP : Long_Float := Year_Len / (2.0 * Periods (14));
            EF : Amp_Phase renames Constituents (15);  -- arbitrary
         begin --ampA*(ABS(SIN(freq*$A18+$E$13*ABS(SIN(freq*($A18+$E$14)))+phaseA))))
            A :=
              L.Amplitude *
              (Cos
                 (2.0 * Pi * Freq * Time + L.Phase +
                  PF.Amplitude *
                    abs
                    (Cos
                       (2.0 * Pi * PP * Time +
                        EF.Amplitude *
                          abs (Cs (2.0 * Pi * PP * Time + EF.Phase)) +
                        PF.Phase))));
         end;
         declare
            use Ada.Numerics.Long_Elementary_Functions;
            L : Amp_Phase renames Constituents (7);
            Freq : Long_Float := Year_Len / Periods (7);
         begin --ampA*(ABS(SIN(freq*$A18+$E$13*ABS(SIN(freq*($A18+$E$14)))+phaseA))))
            T := L.Amplitude * Cs (2.0 * Pi * Freq * Time + L.Phase);
         end;
         declare
            use Ada.Numerics.Long_Elementary_Functions;
            L : Amp_Phase renames Constituents (12);
            Freq : Long_Float := Year_Len / Periods (12);
         begin --ampA*(ABS(SIN(freq*$A18+$E$13*ABS(SIN(freq*($A18+$E$14)))+phaseA))))
            FF := L.Amplitude * Cs (2.0 * Pi * Freq * Time + L.Phase);
         end;
         declare
            use Ada.Numerics.Long_Elementary_Functions;
            L : Amp_Phase renames Constituents (6);
            Freq : Long_Float := Year_Len / Periods (6);
         begin --ampA*(ABS(SIN(freq*$A18+$E$13*ABS(SIN(freq*($A18+$E$14)))+phaseA))))
            TD := L.Amplitude * Cs (2.0 * Pi * Freq * Time + L.Phase);
         end;
         declare
            use Ada.Numerics.Long_Elementary_Functions;
            L : Amp_Phase renames Constituents (8);
            Freq : Long_Float := Year_Len / Periods (8);
         begin --ampA*(ABS(SIN(freq*$A18+$E$13*ABS(SIN(freq*($A18+$E$14)))+phaseA))))
            DD := L.Amplitude * Cs (2.0 * Pi * Freq * Time + L.Phase);
         end;
         declare
            use Ada.Numerics.Long_Elementary_Functions;
            L : Amp_Phase renames Constituents (1);
            Freq : Long_Float := Year_Len / Periods (2);
         begin
            DPlain := L.Amplitude * Cs (2.0 * Pi * Freq * Time + L.Phase);
         end;
         declare
            use Ada.Numerics.Long_Elementary_Functions;
            L : Amp_Phase renames Constituents (10);
            Freq : Long_Float := Year_Len / Periods (11);
         begin
            N := L.Amplitude * Cs (2.0 * Pi * Freq * Time + L.Phase);
         end;
         declare
            use Ada.Numerics.Long_Elementary_Functions;
            L : Amp_Phase renames Constituents (13);
            Freq : Long_Float := Year_Len / Periods (22);
         begin
            F := L.Amplitude * Cs (2.0 * Pi * Freq * Time + L.Phase);
         end;

         declare
            A1 : Long_Float renames Constituents (16).Amplitude;
            A2 : Long_Float renames Constituents (17).Amplitude;
            A3 : Long_Float renames Constituents (18).Amplitude;
            A4 : Long_Float renames Constituents (19).Amplitude;
            D1 : Long_Float renames Constituents (20).Amplitude;
            D2 : Long_Float renames Constituents (21).Amplitude;
            D3 : Long_Float renames Constituents (22).Amplitude;
            D4 : Long_Float renames Constituents (23).Amplitude;
            DA2 : Long_Float renames Constituents (24).Amplitude;
            D2A2 : Long_Float renames Constituents (25).Amplitude;
            D2A : Long_Float renames Constituents (26).Amplitude;
            DA3 : Long_Float renames Constituents (27).Amplitude;
            D3A : Long_Float renames Constituents (28).Amplitude;
            DA : Long_Float renames Constituents (29).Amplitude;
         begin
            TF :=
              F + N + DPlain + FF + TD + DD + T + A1 * A + A2 * A**2 +
              A3 * A**3 + A4 * A**4 + D1 * D + D2 * D**2 + D3 * D**3 +
              D4 * D**4 + DA2 * D * (A**2) + D2A2 * (D**2) * (A**2) +
              D2A * (D**2) * A + DA3 * D * (A**3) + D3A * (D**3) * A +
              DA * D * A;
            Res (I) := (Time, TF);
         end;
      end loop;
      return Res;
   end Tide_Sum_Custom;

   function Tide_Sum
     (Template : in Data_Pairs; Constituents : in Long_Periods_Amp_Phase;
      Periods : in Long_Periods; Ref_Time : in Long_Float := 0.0;
      Scaling : in Long_Float := 1.0; Cos_Phase : in Boolean := True;
      Year_Len : in Long_Float := Year_Length; Integ : in Long_Float := 0.0;
      Lod : in Long_Float := 0.0; Rho : in Long_Float := 1.0;
      ZTau : in Long_Float := 1.0; ZDist : in Long_Float := 1.0;
      ZTilt : in Long_Float := 0.0; SsaA : in Long_Float := 0.0;
      SsaP : in Long_Float := 0.0) return Data_Pairs
   is
      Res : Data_Pairs := Template;
      pragma Unreferenced (Ref_Time);
   begin
      --  Optional external tidal forcing table (EXT_TIDE_FILE)
      if not Ext_Tide_Checked then
         Load_Ext_Tide;
      end if;
      if Ext_Tide_Dates /= null then
         for I in Res'Range loop
            Res (I).Value := Ext_Tide_At (Template (I).Date);
         end loop;
         return Res;
      end if;
      --  TIDES=MEEUS_R3 / MEEUS_MAIN / MEEUS_DRAC / MEEUS_PM / MEEUS_NA / MEEUS_NA43 / MEEUS_JA / MEEUS_JA_EXYR / MEEUS_JA_PA / MEEUS_JA_AMO / MEEUS_JA_POT
      if GEM.Zonal.Meeus_R3 or else GEM.Zonal.Meeus_Main or else GEM.Zonal.Meeus_Drac
        or else GEM.Zonal.Meeus_PM or else GEM.Zonal.Meeus_NA or else GEM.Zonal.Meeus_NA43
        or else GEM.Zonal.Meeus_JA or else GEM.Zonal.Meeus_JA_ExYr or else GEM.Zonal.Meeus_JA_PA
        or else GEM.Zonal.Meeus_JA_AMO or else GEM.Zonal.Meeus_JA_Pot
      then
         declare
            Force_Deriv : constant Boolean := GEM.Getenv ("FORCE_DERIV", False);
            T : GEM.Zonal.LF_Vec (Template'Range);

            function Eval_Meeus (Tv : GEM.Zonal.LF_Vec) return GEM.Zonal.LF_Vec is
            begin
               if GEM.Zonal.Meeus_Main then
                  return GEM.Zonal.Meeus_Main_Series (Tv);
               elsif GEM.Zonal.Meeus_Drac then
                  return GEM.Zonal.Meeus_Drac_Series (Tv);
               elsif GEM.Zonal.Meeus_PM then
                  return GEM.Zonal.Meeus_PM_Series (Tv);
               elsif GEM.Zonal.Meeus_NA then
                  return GEM.Zonal.Meeus_NA_Series (Tv);
               elsif GEM.Zonal.Meeus_NA43 then
                  return GEM.Zonal.Meeus_NA43_Series (Tv);
               elsif GEM.Zonal.Meeus_JA then
                  return GEM.Zonal.Meeus_JA_Series (Tv);
               elsif GEM.Zonal.Meeus_JA_ExYr then
                  return GEM.Zonal.Meeus_JA_ExYr_Series (Tv);
               elsif GEM.Zonal.Meeus_JA_PA then
                  return GEM.Zonal.Meeus_JA_PA_Series (Tv);
               elsif GEM.Zonal.Meeus_JA_AMO then
                  return GEM.Zonal.Meeus_JA_AMO_Series (Tv);
               else
                  return GEM.Zonal.Meeus_R3_Series (Tv);
               end if;
            end Eval_Meeus;
         begin
            for I in T'Range loop
               T (I) := Template (I).Date;
            end loop;
            if GEM.Zonal.Meeus_JA_Pot then
               declare
                  F : constant GEM.Zonal.LF_Vec :=
                    GEM.Zonal.Meeus_JA_Pot_Series (T, Deriv => Force_Deriv);
               begin
                  for I in Res'Range loop
                     Res (I).Value := F (I);
                  end loop;
               end;
            elsif not Force_Deriv then
               declare
                  F : constant GEM.Zonal.LF_Vec := Eval_Meeus (T);
               begin
                  for I in Res'Range loop
                     Res (I).Value := F (I);
                  end loop;
               end;
            else
               --  Generic 6-hour central difference normalized by w_Mf (2*pi/13.6608d)
               declare
                  Eps_D : constant Long_Float := 0.25;
                  Eps_Y : constant Long_Float := Eps_D / 365.242189;
                  Scale : constant Long_Float := 13.66083 / (2.0 * Ada.Numerics.Pi * 2.0 * Eps_D);
                  Tp, Tm : GEM.Zonal.LF_Vec (T'Range);
               begin
                  for I in T'Range loop
                     Tp (I) := T (I) + Eps_Y;
                     Tm (I) := T (I) - Eps_Y;
                  end loop;
                  declare
                     Fp : constant GEM.Zonal.LF_Vec := Eval_Meeus (Tp);
                     Fm : constant GEM.Zonal.LF_Vec := Eval_Meeus (Tm);
                  begin
                     for I in Res'Range loop
                        Res (I).Value := (Fp (I) - Fm (I)) * Scale;
                     end loop;
                  end;
               end;
            end if;
         end;
         return Res;
      end if;
      --  TIDES=POLY: Meeus-free compact gravitational polynomial forcing
      if GEM.Tidal_Poly.On then
         declare
            Force_Deriv : constant Boolean := GEM.Getenv ("FORCE_DERIV", False);
            YL : constant Long_Float := (if Tide_Legacy then Year_Length else Year_Len);
            Ig : constant Long_Float := (if Tide_Legacy then 0.0 else Integ);
            T  : GEM.Tidal_Poly.LF_Vec (Template'Range);
         begin
            for I in T'Range loop
               T (I) := Template (I).Date;
            end loop;
            if not Force_Deriv then
               declare
                  F : constant GEM.Tidal_Poly.LF_Vec :=
                    GEM.Tidal_Poly.Forcing_Series (T, Constituents, YL, Ig, Lod);
               begin
                  for I in Res'Range loop
                     Res (I).Value := F (I);
                  end loop;
               end;
            else
               --  6-hour central difference normalized by w_Mf (2*pi/13.6608d)
               declare
                  Eps_D : constant Long_Float := 0.25;
                  Eps_Y : constant Long_Float := Eps_D / 365.242189;
                  Scale : constant Long_Float := 13.66083 / (2.0 * Ada.Numerics.Pi * 2.0 * Eps_D);
                  Tp, Tm : GEM.Tidal_Poly.LF_Vec (T'Range);
               begin
                  for I in T'Range loop
                     Tp (I) := T (I) + Eps_Y;
                     Tm (I) := T (I) - Eps_Y;
                  end loop;
                  declare
                     Fp : constant GEM.Tidal_Poly.LF_Vec :=
                       GEM.Tidal_Poly.Forcing_Series (Tp, Constituents, YL, Ig, Lod);
                     Fm : constant GEM.Tidal_Poly.LF_Vec :=
                       GEM.Tidal_Poly.Forcing_Series (Tm, Constituents, YL, Ig, Lod);
                  begin
                     for I in Res'Range loop
                        Res (I).Value := (Fp (I) - Fm (I)) * Scale;
                     end loop;
                  end;
               end;
            end if;
         end;
         return Res;
      end if;
      --  TIDES=ZONAL: closed-form zonal tide rate (GEM.Zonal) instead of
      --  the constituent table; Integ (jerk) applied as in Tide_Sum_Diff.
      if GEM.Zonal.On then
         declare
            T : GEM.Zonal.LF_Vec (Template'Range);
         begin
            for I in T'Range loop
               T (I) := Template (I).Date;
            end loop;
            declare
               F : constant GEM.Zonal.LF_Vec := GEM.Zonal.Forcing_Series
                 (T, (if Tide_Legacy then 0.0 else Integ),
                  (if Tide_Legacy then 0.0 else Year_Len), Lod,
                  ZTau, ZDist, ZTilt, SsaA, SsaP);
            begin
               for I in Res'Range loop
                  Res (I).Value := F (I);
               end loop;
            end;
         end;
         --  TIDES=BLEND: Rho * generator + (1 - Rho) * table, the table
         --  scaled to the generator's variance
         if GEM.Zonal.Blend then
            declare
               --  The table's phases refer to the base model year
               --  (Year_Length (0.0), the year it must be calibrated at).
               --  Its clock is anchored at 1990.5 like the generator's, so a
               --  change of the fitted year re-times both parts together
               --  instead of sliding the table's phases over ~2000 years.
               Corr : constant Data_Pairs :=
                 Tide_Sum_Diff
                   (Template, Constituents, Periods,
                    1990.5 * (Year_Length (0.0) / Year_Len - 1.0), Scaling,
                    Cos_Phase and Tide_Legacy, Year_Len, Integ, Lod);
               S : Long_Float := 0.0;
            begin
               for J in Constituents'Range loop
                  S := S + 0.5 * Constituents (J).Amplitude**2;
               end loop;
               S := (if S > 0.0
                     then Ada.Numerics.Long_Elementary_Functions.Sqrt (GEM.Zonal.Forcing_Variance / S)
                     else 0.0);
               for I in Res'Range loop
                  Res (I).Value := Rho * Res (I).Value + (1.0 - Rho) * S * Corr (I).Value;
               end loop;
            end;
         end if;
         --  TIDES=HYBRID: the table adds correction lines to the generator
         if GEM.Zonal.Hybrid then
            declare
               Corr : constant Data_Pairs :=
                 Tide_Sum_Diff
                   (Template, Constituents, Periods, 0.0, Scaling, Cos_Phase and Tide_Legacy,
                    Year_Len, Integ, Lod);
            begin
               for I in Res'Range loop
                  Res (I).Value := Res (I).Value + Corr (I).Value;
               end loop;
            end;
         end if;
         return Res;
      end if;
      if Custom_Tide then
         Res :=
           Tide_Sum_Custom
             (Template, Constituents, Periods, 0.0, Scaling, Cos_Phase and Tide_Legacy,
              Year_Len, Integ);
      elsif GEM.Getenv ("TIDE_COS", False) then
         Res :=
           Tide_Sum_Diff
             (Template, Constituents, Periods, 0.0, Scaling, True,
              Year_Len, 0.0, Lod);
      else
         Res :=
           Tide_Sum_Diff
             (Template, Constituents, Periods, 0.0, Scaling, Cos_Phase and Tide_Legacy,
              Year_Len, Integ, Lod);
      end if;
      return Res;
   end Tide_Sum;

   procedure Resolve_Bessel_Params
     (BesK, Offs, BG, BG2 : in Long_Float;
      NM                  : in Positive;
      K_Eff, E2S, E2C     : out Long_Float)
   is
   begin
      E2S := Offs;
      if NM = 1 then
         K_Eff := BesK * (1.0 - BG);
         E2C   := BG2;
      else
         K_Eff := BesK;
         E2C   := BG;
      end if;
   end Resolve_Bessel_Params;

   function Apply_Bessel
     (Model            : in Data_Pairs;
      ImpA, ImpB, K_Eff : in Long_Float;
      E2S              : in Long_Float := 0.0;
      E2C              : in Long_Float := 0.0) return Data_Pairs
   is
      M   : Data_Pairs := Model;
      Two_Pi_K : constant Long_Float := 2.0 * Ada.Numerics.Pi * K_Eff;
      Arg : Long_Float;
      use Ada.Numerics.Long_Elementary_Functions;
   begin
      for I in Model'Range loop
         Arg := Two_Pi_K * Model (I).Value;
         M (I).Value :=
           Model (I).Value
           + ImpA * Sin (Arg) + ImpB * Cos (Arg)
           + E2S * ImpA * Sin (2.0 * Arg) + E2C * ImpB * Cos (2.0 * Arg);
      end loop;
      return M;
   end Apply_Bessel;

   function Apply_Bessel
     (Model                           : in Data_Pairs;
      ImpA, ImpB, BesK, Offs, BG, BG2 : in Long_Float;
      NM                              : in Positive) return Data_Pairs
   is
      K_Eff, E2S, E2C : Long_Float;
   begin
      Resolve_Bessel_Params (BesK, Offs, BG, BG2, NM, K_Eff, E2S, E2C);
      return Apply_Bessel (Model, ImpA, ImpB, K_Eff, E2S, E2C);
   end Apply_Bessel;

   --  LTE: Laplace's Tidal Equation solver
   --
   --  Implements the solution to Laplace's Tidal Equation (LTE) which models
   --  atmospheric/oceanic standing wave responses to periodic forcing.
   --
   --  Mathematical background (see "Mathematical Geoenergy", Ch.12):
   --    The LTE is a 2nd-order PDE describing global-scale wave propagation
   --    on a rotating sphere (Earth). Solutions are wave modes modulated by
   --    the forcing function.
   --
   --  This implementation:
   --    1. Takes tidal forcing as input
   --    2. Applies wave number modulations (spatial modes)
   --    3. Computes nonlinear response including 2nd/3rd order terms
   --    4. Returns modulated time series
   --
   --  Parameters:
   --    Forcing - Input tidal forcing time series
   --    Wave_Numbers - Spatial wavenumber array (determines mode structure)
   --    Amp_Phase - Amplitude/phase for each mode
   --    Offset, K0, Trend, Accel - Baseline adjustments
   --    NonLin - Nonlinearity coefficient (1.0 = linear, >1 = nonlinear)
   --    Third - Third-order nonlinearity coefficient
   --
   function LTE
     (Forcing : in Data_Pairs; Wave_Numbers : in Modulations;
      Amp_Phase : in Modulations_Amp_Phase;
      Offset, K0, Trend, Accel : in Long_Float := 0.0;
      NonLin : in Long_Float := 1.0;
      Annual : in Annual_Harmonics := (0.0, 0.0, 0.0, 0.0, others => <>);
      Third : in Long_Float := 0.0;
      Accel_Ref : in Long_Float := Long_Float'First;
      Aero : in Long_Float := 0.0;
      Alpha : in Long_Float := 0.0;
      M_Min : in Long_Float := 0.0)
      return Data_Pairs
   is
      Res : Data_Pairs := Forcing;
      Lead : constant Integer := GEM.Getenv ("LTE_LEAD", 0);
      Hi_Amp : constant Long_Float := GEM.Getenv ("HI_ORDER_AMP", 0.0);
      Hi_K   : constant Long_Float := GEM.Getenv ("HI_ORDER_K", 0.0);
      Hi_Ph  : constant Long_Float := GEM.Getenv ("HI_ORDER_PHASE", 0.0);
      Hi_Pow : constant Long_Float := GEM.Getenv ("HI_ORDER_POW", 0.0);
      Out_Flt : constant String := GEM.Getenv ("OUT_FILTER", "");
      Effective_Accel_Ref : constant Long_Float :=
        (if Accel_Ref = Long_Float'First then Res (Forcing'First).Date
         else Accel_Ref);
   begin
      for I in Forcing'Range loop
         declare
            LF : Long_Float := 0.0;
            WS : Long_Float := 0.0;  -- summed winding (LTE modulation) term
            Idx : constant Integer :=
              Integer'Max (Forcing'First, Integer'Min (Forcing'Last, I + Lead));
            FV  : constant Long_Float := Forcing (Idx).Value;
            use Ada.Numerics.Long_Elementary_Functions;
            Pi : Long_Float := Ada.Numerics.Pi;
         begin
            for J in Wave_Numbers'Range loop
               declare
                  M : GEM.LTE.Amp_Phase renames Amp_Phase (J);
                  SW : Long_Float;
               begin
                  if NonLin = 1.0 then
                     SW :=
                       Sin
                         (2.0 * Pi * Wave_Numbers (J) * FV
                          + M.Phase) *
                       Exp (FV * Third);
                  else
                     --  Same waveform Regression_Factors fits with
                     --  NonLin /= 1: a*SPow(sin) + b*SPow(cos), where
                     --  a = A cos(phase), b = A sin(phase) are exactly the
                     --  regression's own sin/cos coefficients (reduces to
                     --  A sin(theta + phase) at NonLin = 1). The former
                     --  SPow(sin(theta + phase)) applied the power AFTER
                     --  fitting amplitudes for a pure sinusoid, shrinking
                     --  the model by ~8% (p=1.5) to ~15% (p=2).
                     declare
                        Theta : constant Long_Float :=
                          2.0 * Pi * Wave_Numbers (J) * FV;
                     begin
                        SW :=
                          (Cos (M.Phase) * SPow (Sin (Theta), NonLin) +
                           Sin (M.Phase) * SPow (Cos (Theta), NonLin)) *
                          Exp (FV * Third);
                     end;
                  end if;
                  if Sinc > 0.0 then
                     WS :=
                       WS + M.Amplitude * SW / (abs (FV) + Sinc);
                  else
                     WS := WS + M.Amplitude * SW;
                  end if;
               exception
                  when Constraint_Error =>
                     null;
               end;
            end loop;
            --  ALPHA: boost the summed winding term only when it is
            --  positive and the manifold is inside the Alpha window.
            if Alpha > 0.0 and then WS > 0.0 then
               WS := WS * Alpha_Gain (Alpha_Signal (Forcing, I), M_Min, Alpha);
            end if;
            LF := LF + WS;
            --  Integer exponent (2, not 2.0): Ada's "**" for a Long_Float
            --  base with a Long_Float exponent uses the general
            --  Exp(Y*Log(X)) formula, undefined (ARGUMENT_ERROR) for a
            --  negative base -- and (Date - Effective_Accel_Ref) IS
            --  negative for any date before the reference whenever that
            --  reference is supplied externally (Accel_Ref) rather than
            --  being this array's own Forcing'First (which by
            --  construction is always <= every date in the array, so
            --  the original "**2.0" here never actually hit this).
            --  "**2" (an Integer literal) instead resolves to the safe
            --  repeated-multiplication overload, correct for any sign.
            LF :=
              LF + Offset + K0 * FV + Trend * Res (I).Date +
              Accel *
                (Res (I).Date -
                   Effective_Accel_Ref)**2; -- K0 is wavenumber=0 solution
            if Aero /= 0.0 then
               LF := LF + Aero * Aero_Value (Res (I).Date);
            end if;
            LF := LF + Annual.Ann1 * Sin(2.0 * Pi * Annual.Ann_Freq * Res (I).Date)
                     + Annual.Ann2 * Cos(2.0 * Pi * Annual.Ann_Freq * Res (I).Date)
                     + Annual.Semi1 * Sin(4.0 * Pi * Annual.Ann_Freq * Res (I).Date)
                     + Annual.Semi2 * Cos(4.0 * Pi * Annual.Ann_Freq * Res (I).Date);
            if Annual.CW_Freq /= 0.0 then
               LF := LF + Annual.CW1 * Sin(2.0 * Pi * Annual.CW_Freq * Res (I).Date)
                        + Annual.CW2 * Cos(2.0 * Pi * Annual.CW_Freq * Res (I).Date);
            end if;
            if Annual.TS_Freq /= 0.0 then
               LF := LF + Annual.TS1 * Sin(2.0 * Pi * Annual.TS_Freq * Res (I).Date)
                        + Annual.TS2 * Cos(2.0 * Pi * Annual.TS_Freq * Res (I).Date);
            end if;
            if Hi_Amp /= 0.0 and then Hi_Pow > 0.0 then
               declare
                  S_Hi : constant Long_Float :=
                    abs (Sin (2.0 * Pi * Hi_K * FV + Hi_Ph));
               begin
                  if S_Hi > 1.0E-12 then
                     LF := LF + Hi_Amp * (S_Hi ** Hi_Pow);
                  end if;
               end;
            end if;
            Res (I).Value := LF;
         end;
      end loop;
      if Out_Flt = "TRI9" then
         declare
            Raw_Out : constant Data_Pairs := Res;
            Acc : Long_Float;
            W   : Long_Float;
            K   : Integer;
         begin
            for I in Res'Range loop
               Acc := 0.0;
               for D in -4 .. 4 loop
                  K := Integer'Max (Res'First, Integer'Min (Res'Last, I + D));
                  W := (if abs D <= 1 then 2.0 / 12.0 else 1.0 / 12.0);
                  Acc := Acc + W * Raw_Out (K).Value;
               end loop;
               Res (I).Value := Acc;
            end loop;
         end;
      end if;
      return Res;
   end LTE;

   -- some of the values may not be modifiesd so this is used to identify them
   function Is_Fixed (Value : in Long_Float) return Boolean is
      pragma Unreferenced (Value);
   begin
      return False;
   end Is_Fixed;

   --
   -- The following are utility functions for simulation
   --

   function Is_Valid (A, B, M : Long_Float) return Boolean is
   begin
      return not (A = 0.0 or else B = 0.0 or else M = 0.0);
   end Is_Valid;

   function Wrap_Pi (X : Long_Float) return Long_Float is
      use Ada.Numerics;
      Y : Long_Float := X;
      Two_Pi : constant Long_Float := 2.0 * Pi;
   begin
      while Y > Pi loop
         Y := Y - Two_Pi;
      end loop;
      while Y < -Pi loop
         Y := Y + Two_Pi;
      end loop;
      return Y;
   end Wrap_Pi;

   -- Bound a net increment into a phase-like angle in [-Pi/2, Pi/2]
   function Step_Angle (DV : Long_Float; Scale : Long_Float) return Long_Float is
      use Ada.Numerics.Long_Elementary_Functions;
      S : constant Long_Float := (if Scale <= 0.0 then 1.0 else Scale);
   begin
      return Arctan (DV / S);
   end Step_Angle;

   -- Robust local scale estimated from manifold increment magnitude
   function Local_Scale (DM : Long_Float) return Long_Float is
   begin
      if abs DM < 1.0E-12 then
         return 1.0;
      else
         return abs DM;
      end if;
   end Local_Scale;

   -- Detect a turning point in the manifold:
   -- slope changes sign between I-1 -> I and I -> I+1
   function Is_Turning_Point
     (Manifold : Data_Pairs;
      I        : Integer) return Boolean
   is
      D1, D2 : Long_Float;
   begin
      if I <= Manifold'First or else I >= Manifold'Last then
         return False;
      end if;

      if not Is_Valid
        (Manifold (I - 1).Value, Manifold (I).Value, Manifold (I + 1).Value)
      then
         return False;
      end if;

      D1 := Manifold (I).Value     - Manifold (I - 1).Value;
      D2 := Manifold (I + 1).Value - Manifold (I).Value;

      if abs D1 < 1.0E-12 or else abs D2 < 1.0E-12 then
         return False;
      end if;

      return (D1 > 0.0 and then D2 < 0.0) or else
             (D1 < 0.0 and then D2 > 0.0);
   end Is_Turning_Point;

   -- Main metric:
   -- high values indicate model/data follow the same manifold-defined step winding
   function Winding_Agreement
     (Model, Data, Manifold : in Data_Pairs) return Long_Float
   is
      use Ada.Numerics;
      use Ada.Numerics.Long_Elementary_Functions;

      Start : Integer := Model'First;
      Stop  : Integer := Model'Last;
      J     : Integer;

      Prev_Turn     : Integer := Integer'First;
      Turn_Count    : Integer := 0;

      Sum_MD2       : Long_Float := 0.0; -- model vs data angle mismatch
      Sum_MM2       : Long_Float := 0.0; -- model vs manifold angle mismatch
      Sum_DM2       : Long_Float := 0.0; -- data vs manifold angle mismatch
      Sum_Sign      : Long_Float := 0.0; -- sign coherence bonus
      Sum_Weight    : Long_Float := 0.0;

      Sigma_Angle   : constant Long_Float := Pi / 4.0;

      function Min3 (A, B, C : Integer) return Integer is
      begin
         if A <= B and then A <= C then
            return A;
         elsif B <= A and then B <= C then
            return B;
         else
            return C;
         end if;
      end Min3;

   begin
      -- Basic shared bounds
      Start := Min3 (Model'First, Data'First, Manifold'First);
      Stop  := Min3 (Model'Last,  Data'Last,  Manifold'Last);

      -- Trim leading invalids
      while Start <= Stop loop
         exit when Is_Valid
           (Model (Start).Value, Data (Start).Value, Manifold (Start).Value);
         Start := Start + 1;
      end loop;

      -- Trim trailing invalids
      while Stop >= Start loop
         exit when Is_Valid
           (Model (Stop).Value, Data (Stop).Value, Manifold (Stop).Value);
         Stop := Stop - 1;
      end loop;

      if Stop - Start < 4 then
         return 0.0;
      end if;

      J := Start;

      -- Walk turning points of manifold; each interval between turns is one hidden step
      for I in Start + 1 .. Stop - 1 loop
         if Is_Valid (Model (I - 1).Value, Data (I - 1).Value, Manifold (I - 1).Value) and then
               Is_Valid (Model (I).Value,     Data (I).Value,     Manifold (I).Value) and then
               Is_Valid (Model (I + 1).Value, Data (I + 1).Value, Manifold (I + 1).Value) and then
               Is_Turning_Point (Manifold, I)
         then
            if Prev_Turn = Integer'First then
               Prev_Turn := I;
            else
               declare
                  S : constant Integer := Prev_Turn;
                  E : constant Integer := I;

                  DMf : constant Long_Float := Manifold (E).Value - Manifold (S).Value;
                  DX  : constant Long_Float := Model (E).Value    - Model (S).Value;
                  DY  : constant Long_Float := Data (E).Value     - Data (S).Value;

                  Scale : constant Long_Float := Local_Scale (DMf);

                  Phi_M : constant Long_Float := Step_Angle (DMf, Scale);
                  Phi_X : constant Long_Float := Step_Angle (DX,  Scale);
                  Phi_Y : constant Long_Float := Step_Angle (DY,  Scale);

                  D_XY  : constant Long_Float := Wrap_Pi (Phi_X - Phi_Y);
                  D_XM  : constant Long_Float := Wrap_Pi (Phi_X - Phi_M);
                  D_YM  : constant Long_Float := Wrap_Pi (Phi_Y - Phi_M);

                  Weight : constant Long_Float := abs DMf;

                  Sign_XM : constant Long_Float :=
                    (if DX * DMf > 0.0 then 1.0 else 0.0);
                  Sign_YM : constant Long_Float :=
                    (if DY * DMf > 0.0 then 1.0 else 0.0);
                  Sign_XY : constant Long_Float :=
                    (if DX * DY > 0.0 then 1.0 else 0.0);

                  Sign_Score : constant Long_Float :=
                    (Sign_XM + Sign_YM + Sign_XY) / 3.0;
               begin
                  if E > S and then Weight > 0.0 then
                     Sum_MD2    := Sum_MD2 + Weight * D_XY * D_XY;
                     Sum_MM2    := Sum_MM2 + Weight * D_XM * D_XM;
                     Sum_DM2    := Sum_DM2 + Weight * D_YM * D_YM;
                     Sum_Sign   := Sum_Sign + Weight * Sign_Score;
                     Sum_Weight := Sum_Weight + Weight;
                     Turn_Count := Turn_Count + 1;
                  end if;
               end;

               Prev_Turn := I;
            end if;
         end if;
      end loop;

      if Turn_Count < 2 or else Sum_Weight <= 0.0 then
         return 0.0;
      end if;

      declare
         E_XY   : constant Long_Float := Sum_MD2 / Sum_Weight;
         E_XM   : constant Long_Float := Sum_MM2 / Sum_Weight;
         E_YM   : constant Long_Float := Sum_DM2 / Sum_Weight;
         Sgn    : constant Long_Float := Sum_Sign / Sum_Weight;

         -- exponential penalty for angular mismatch
         Q_XY   : constant Long_Float := Exp (-E_XY / (2.0 * Sigma_Angle * Sigma_Angle));
         Q_XM   : constant Long_Float := Exp (-E_XM / (2.0 * Sigma_Angle * Sigma_Angle));
         Q_YM   : constant Long_Float := Exp (-E_YM / (2.0 * Sigma_Angle * Sigma_Angle));

         -- combine direct agreement + manifold coherence + sign coherence
         Score  : Long_Float :=
           0.45 * Q_XY +
           0.25 * Q_XM +
           0.20 * Q_YM +
           0.10 * Sgn;
      begin
         if Score < 0.0 then
            return 0.0;
         elsif Score > 1.0 then
            return 1.0;
         else
            return Score;
         end if;
      end;

   exception
      when Constraint_Error =>
         return 0.0;
   end Winding_Agreement;


   -- Pearson's Correlation Coefficient
   function CC (X, Y : in Data_Pairs) return Long_Float is
      N : Integer := 0; -- X'Length;
      sum_X, sum_Y, sum_XY, squareSum_X, squareSum_Y : Long_Float := 0.0;
      use Ada.Numerics.Long_Elementary_Functions;
      J : Integer; --:= Y'First;
      Denominator : Long_Float;
      Start, Stop : Integer;
   begin
      Start := X'First;
      Stop := X'Last;
      for I in X'Range loop
         if X (I).Value = 0.0 or Y (I).Value = 0.0 then
            Start := I + 1;
         else
            exit;
         end if;
      end loop;
      for I in reverse X'Range loop
         if X (I).Value = 0.0 or Y (I).Value = 0.0 then
            Stop := I - 1;
         else
            exit;
         end if;
      end loop;
      J := Y'First + (Start - X'First);
      for I in Start .. Stop loop
         -- sum of elements of array X.
         if X (I).Date > Start_Year and X (I).Date < End_Year and
           not (X (I).Value = 0.0 or Y (J).Value = 0.0)
         then

            sum_X := sum_X + X (I).Value;

            -- sum of elements of array Y.
            sum_Y := sum_Y + Y (J).Value;

            -- sum of X[i] * Y[i].
            sum_XY := sum_XY + X (I).Value * Y (J).Value;

            -- sum of square of array elements.
            squareSum_X := squareSum_X + X (I).Value * X (I).Value;
            squareSum_Y := squareSum_Y + Y (J).Value * Y (J).Value;
            N := N + 1;
         end if;

         J := J + 1;
      end loop;
      -- assert the denominator that it doesn't hit zero
      Denominator :=
        (Long_Float (N) * squareSum_X - sum_X * sum_X) *
        (Long_Float (N) * squareSum_Y - sum_Y * sum_Y);
      if Denominator <= 0.0 then
         return 0.0;
      else
         return (Long_Float (N) * sum_XY - sum_X * sum_Y) / Sqrt (Denominator);
      end if;
   exception
      when Constraint_Error =>
         return 0.0;
   end CC;

   -- A zero-crossing metric that is faster than CC which can be used to
   -- improve fits to time-series with many zero crossings, as the precise
   -- amplitude is not critical
   function Xing (X, Y : in Data_Pairs) return Long_Float is
      sum_absXY, sum_XY : Long_Float := 0.0;
      J : Integer := Y'First;
   begin
      for I in X'Range loop
         -- sum of X[i] * Y[i].
         sum_XY := sum_XY + X (I).Value * Y (J).Value;
         sum_absXY := sum_absXY + abs (X (J).Value) * abs (Y (J).Value);

         J := J + 1;
      end loop;
      return sum_XY / sum_absXY;
   end Xing;

   function Diff (Raw : in Data_Pairs) return Data_Pairs is
      Res : Data_Pairs := Raw;
   begin
      Res (Raw'First).Value := 0.0;
      for I in Raw'First + 1 .. Raw'Last loop
         Res (I).Value := Raw (I).Value - Raw (I - 1).Value;
      end loop;
      return Res;
   end Diff;

   function DER_CC (Model, Data : in Data_Pairs) return Long_Float is
   begin
      return CC (X => Diff (Model), Y => Diff (Data));
   end DER_CC;

   function RMS
     (X, Y : in Data_Pairs; Ref, Offset : in Long_Float) return Long_Float
   is
      sum_XY : Long_Float := 0.0;
      use Ada.Numerics.Long_Elementary_Functions;
      J : Integer := Y'First;
   begin
      for I in X'Range loop
         -- sum of (X[i] - Y[i])^2
         sum_XY := sum_XY + (X (I).Value - Y (J).Value + Offset)**2;
         J := J + 1;
      end loop;
      return 1.0 / (1.0 + Sqrt (sum_XY) / Ref);
   end RMS;

   function CID (X, Y : in Data_Pairs) return Long_Float is
      -- sum_XY,
      sum_X, sum_Y : Long_Float := 0.0;
      use Ada.Numerics.Long_Elementary_Functions;
   begin
      -- sum_XY := CC(X,Y);
      for I in X'First .. X'Last - 1 loop
         sum_X := sum_X + (X (I).Value - X (I + 1).Value)**2;
      end loop;
      for I in Y'First .. Y'Last - 1 loop
         sum_Y := sum_Y + (Y (I).Value - Y (I + 1).Value)**2;
      end loop;

      -- return sum_XY * Sqrt(Long_Float'Min(Sum_X, Sum_Y) / Long_Float'Max(Sum_X, Sum_Y));
      return
        Sqrt (Long_Float'Min (sum_X, sum_Y) / Long_Float'Max (sum_X, sum_Y));
   end CID;

   function DTW_Distance
     (X, Y : in Data_Pairs; Window_Size : Positive) return Long_Float
   is
      function Distance
        (X, Y : in Data_Pairs; Window_Size : Positive) return Long_Float
      is
         N : Positive := X'Length;
         type Real_Array is
           array (X'First - Window_Size .. X'Last + Window_Size) of Long_Float;
         DTW_Current, DTW_Previous : Real_Array := (others => Long_Float'Last);
      begin
         DTW_Previous (X'First) := 0.0;

         for I in X'First .. X'Last loop
            DTW_Current (X'First) := Long_Float'Last; -- Reset current row

            for J in
              Integer'Max (X'First, I - Window_Size) ..
                Integer'Min (X'Last, I + Window_Size)
            loop
               declare
                  Cost : Long_Float := abs (X (I).Value - Y (J).Value);
                  Min_Cost : Long_Float;
                  J_Previous : Integer := Integer'Max (J - 1, Y'First);
               begin
                  if Y (J).Value = 0.0 then
                     Cost := 0.0;
                  end if;
                  -- Compute minimum cost considering the DTW constraint
                  Min_Cost :=
                    Long_Float'Min
                      (Long_Float'Min
                         (DTW_Previous (J_Previous), DTW_Current (J_Previous)),
                       (if J > Y'First then DTW_Previous (J)
                        else Long_Float'Last));

                  DTW_Current (J) := Cost + Min_Cost;
               end;
               N := J;
            end loop;

            -- Swap the rows
            DTW_Previous := DTW_Current;
         end loop;

         return DTW_Current (N);
      end Distance;

      function Neg (X : in Data_Pairs) return Data_Pairs is
         N : Data_Pairs := X;
      begin
         for I in N'Range loop
            N (I).Value := -N (I).Value;
         end loop;
         return N;
      end Neg;
      Max : Long_Float;
   begin
      Max := Distance (Neg (Y), Y, Window_Size);
      return (Max - Distance (X, Y, Window_Size)) / Max;
   end DTW_Distance;

   procedure Sort (Arr : in out Data_Pairs) is
      Temp : Long_Float;
      Swapped : Boolean;
   begin
      for I in Arr'First .. Arr'Last - 1 loop
         Swapped := False;
         for J in Arr'First .. Arr'Last - I loop
            if Arr (J).Value > Arr (J + 1).Value then
               Temp := Arr (J).Value;
               Arr (J).Value := Arr (J + 1).Value;
               Arr (J + 1).Value := Temp;
               Swapped := True;
            end if;
         end loop;
         exit when not Swapped;
      end loop;
   end Sort;

   function EMD
     (X, Y : in Data_Pairs; Derivative : in Boolean := False) return Long_Float
   is

      function Wasserstein1 (Y1, Y2 : Data_Pairs) return Long_Float is
         Sorted_Y1 : Data_Pairs := Y1;
         Sorted_Y2 : Data_Pairs := Y2;
         Distance : Long_Float := 0.0;
      begin
         -- Sort both arrays
         Sort (Sorted_Y1);
         Sort (Sorted_Y2);

         -- Compute W1 distance (for equal-length arrays)
         for I in Y1'Range loop
            Distance :=
              Distance + abs (Sorted_Y1 (I).Value - Sorted_Y2 (I).Value);
         end loop;

         return Distance / Long_Float (Y1'Length);
      end Wasserstein1;

   begin
      if Derivative then
         return 1.0 / (1.0 + Wasserstein1 (Diff (X), Diff (Y)));
      else
         return 1.0 / (1.0 + Wasserstein1 (X, Y));
      end if;
   end EMD;

   function Median (Arr : in Data_Pairs) return Long_Float is
      Temp : Data_Pairs := Arr;
   begin
      Sort (Temp);
      return Temp ((Arr'Last - Arr'First) / 2 + Arr'First).Value;
   end Median;

   function Mean
     (Arr : in Data_Pairs; Absolute : in Boolean := False) return Long_Float
   is
      Temp : Long_Float := 0.0;
   begin
      for I in Arr'Range loop
         if Absolute then
            Temp := Temp + abs Arr (I).Value;
         else
            Temp := Temp + Arr (I).Value;
         end if;
      end loop;
      return Temp / Long_Float (Arr'Length);
   end Mean;

   function Scaled_Error_Metric (X, Y : in Data_Pairs) return Long_Float is

      -- Function to compute the Median Absolute Deviation (MAD)
      function Compute_MAD (Y : Data_Pairs) return Long_Float is
         Median_Y : constant Long_Float := Median (Y);
         Deviations : Data_Pairs := Y;
      begin
         for I in Y'Range loop
            Deviations (I).Value := abs (Y (I).Value - Median_Y);
         end loop;
         return Median (Deviations);
      end Compute_MAD;

      -- Function to compute the global-scale
      function Compute_Global_Scale
        (Y : Data_Pairs; Alpha : Long_Float := 0.01;
         Epsilon : Long_Float := 1.0e-10) return Long_Float
      is
         MAD_Y : constant Long_Float := Compute_MAD (Y);
         Mean_Abs_Y : constant Long_Float := Mean (Y, True);
         Scaled_Mean : constant Long_Float :=
           Alpha * (if Mean_Abs_Y > Epsilon then Mean_Abs_Y else Epsilon);
      begin
         return Long_Float'Max (MAD_Y, Scaled_Mean);
      end Compute_Global_Scale;

      -- Function to compute the Score
      function Compute_Score
        (X, Y : Data_Pairs; Alpha : Long_Float := 0.01) return Long_Float
      is
         Global_Scale : constant Long_Float := Compute_Global_Scale (Y, Alpha);
         Sum : Long_Float := 0.0;
      begin
         for I in Y'Range loop
            declare
               Error : constant Long_Float := X (I).Value - Y (I).Value;
               Scale : constant Long_Float :=
                 Long_Float'Max (Alpha * abs (Y (I).Value), Global_Scale);
            begin
               Sum := Sum + (Error**2) / (Scale**2);
            end;
         end loop;
         return Sum / Long_Float (Y'Length);
      end Compute_Score;

      Alpha : constant Long_Float := 0.01;
   begin
      return 1.0 / (1.0 + Compute_Score (X, Y, Alpha));
   end Scaled_Error_Metric;

   Pi : constant Long_Float := Ada.Numerics.Pi;
   Mult : constant Long_Float := GEM.Getenv ("FMULT", 1.008);
   Step : constant Long_Float := GEM.Getenv ("FSTEP", 0.18);
   F_Start : constant Long_Float := GEM.Getenv ("FSTART", 0.01);
   F_End : constant Long_Float := 1_000.0;

   function Min_Entropy_RMS (X, Y : in Data_Pairs) return Long_Float is
      use Ada.Numerics.Long_Elementary_Functions;
      Value, Sum : Long_Float := 0.0;
      S, C : Long_Float; -- cumulative
      F : Long_Float := F_Start;
      N : Integer := 1;
   begin
      loop
         S := 0.0;
         C := 0.0;
         for I in X'Range loop
            S := S + Sin (2.0 * Pi * F * X (I).Value) * Y (I).Value;
            C := C + Cos (2.0 * Pi * F * X (I).Value) * Y (I).Value;
         end loop;
         Value := Value + (S * S + C * C);
         Sum := Sum + Sqrt ((S * S + C * C));
         if Linear_Step then
            F := F + Step;
         else
            F := F * Mult;
         end if;
         exit when F > F_End;
         N := N + 1;
      end loop;
      Sum := Sum * Sum / Long_Float (N * N);
      Value := (Value - Sum) / Sum;
      --Text_IO.Put_Line(Value'Img & Sum'Img);
      return Value;
   end Min_Entropy_RMS;

   --  Spectrum of Series in the manifold coordinate (the Forcing values),
   --  one bin per element of Spectrum (Series'Range) from F_Start, stepped
   --  by FSTEP or FMULT; Value and Sum accumulate the bins and their roots
   procedure Manifold_Power_Spectrum
     (Forcing, Series : in Data_Pairs; Spectrum : out Data_Pairs;
      Value, Sum : in out Long_Float; Phase : in Boolean := False)
   is
      use Ada.Numerics.Long_Elementary_Functions;
      F : Long_Float := F_Start;
      S, C : Long_Float; -- cumulative
   begin
      for J in Spectrum'Range loop
         S := 0.0;
         C := 0.0;
         for I in Series'First + 8 .. Series'Last loop  -- remove Init value
            S := S + Sin (2.0 * Pi * F * Forcing (I).Value) * Series (I).Value;
            C := C + Cos (2.0 * Pi * F * Forcing (I).Value) * Series (I).Value;
         end loop;
         Spectrum (J).Date := F;
         if Phase then
            Spectrum (J).Value := S;
         else
            Spectrum (J).Value := (S * S + C * C);
         end if;
         Value := Value + Spectrum (J).Value;
         Sum := Sum + Sqrt (Spectrum (J).Value);
         if Linear_Step then
            F := F + Step;
         else
            F := F * Mult;
         end if;
      end loop;
   end Manifold_Power_Spectrum;

   procedure ME_Power_Spectrum
     (Forcing, Model, Data : in Data_Pairs;
      Model_Spectrum, Data_Spectrum : out Data_Pairs; RMS : out Long_Float;
      Phase : in Boolean := False)
   is
      Model_S : Data_Pairs (Model'Range);
      Data_S : Data_Pairs (Data'Range);
      Value, Sum : Long_Float := 0.0;
      N : constant Integer := 1;
   begin
      Manifold_Power_Spectrum (Forcing, Data, Data_S, Value, Sum, Phase);
      Manifold_Power_Spectrum (Forcing, Model, Model_S, Value, Sum, Phase);
      Model_Spectrum := Model_S;
      Data_Spectrum := Data_S;
      Sum := Sum * Sum / Long_Float (N * N);
      RMS := (Value - Sum) / Sum;
   end ME_Power_Spectrum;

   function Min_Entropy_Power_Spectrum (X, Y : in Data_Pairs) return Long_Float
   is
      use Ada.Numerics.Long_Elementary_Functions;
      First : Positive := X'First;
      Last : Positive := X'Last;
      Mid : Positive := (First + Last) / 2;
      FD : Data_Pairs := Y (First .. Mid);
      LD : Data_Pairs := Y (Mid .. Last);
      RMS : Long_Float;
   begin
      if GEM.Getenv ("ME_COHERENT", False) then
         --  Phase-coherent split-half cross-spectrum in manifold space U:
         --  Re(F1(k) * conj(F2(k))) = C1*C2 + S1*S2, weighted by 1/sqrt(k).
         --  Rewards only windings with matching amplitude AND phase in both halves.
         declare
            F : Long_Float := F_Start;
            M1, M2 : Long_Float := 0.0;
            N1 : constant Integer := Mid - First - 7;
            N2 : constant Integer := Last - Mid - 7;
            S1, C1, S2, C2, P1_Sum, P2_Sum, X_Sum, W_K : Long_Float := 0.0;
            Ang : Long_Float;
         begin
            if N1 < 16 or else N2 < 16 then
               return 0.0;
            end if;
            for I in First + 8 .. Mid loop
               M1 := M1 + Y (I).Value;
            end loop;
            M1 := M1 / Long_Float (N1);
            for I in Mid + 8 .. Last loop
               M2 := M2 + Y (I).Value;
            end loop;
            M2 := M2 / Long_Float (N2);
            loop
               S1 := 0.0; C1 := 0.0;
               for I in First + 8 .. Mid loop
                  Ang := 2.0 * Ada.Numerics.Pi * F * X (I).Value;
                  S1 := S1 + Sin (Ang) * (Y (I).Value - M1);
                  C1 := C1 + Cos (Ang) * (Y (I).Value - M1);
               end loop;
               S2 := 0.0; C2 := 0.0;
               for I in Mid + 8 .. Last loop
                  Ang := 2.0 * Ada.Numerics.Pi * F * X (I).Value;
                  S2 := S2 + Sin (Ang) * (Y (I).Value - M2);
                  C2 := C2 + Cos (Ang) * (Y (I).Value - M2);
               end loop;
               W_K := 1.0 / Sqrt (Long_Float'Max (F, 1.0e-6));
               X_Sum  := X_Sum  + W_K * (C1 * C2 + S1 * S2);
               P1_Sum := P1_Sum + W_K * (C1 * C1 + S1 * S1);
               P2_Sum := P2_Sum + W_K * (C2 * C2 + S2 * S2);
               if Linear_Step then
                  F := F + Step;
               else
                  F := F * Mult;
               end if;
               exit when F > F_End;
            end loop;
            if P1_Sum <= 0.0 or else P2_Sum <= 0.0 then
               return 0.0;
            end if;
            return X_Sum / Sqrt (P1_Sum * P2_Sum);
         end;
      elsif GEM.Getenv ("MERMS", False) then
         return Min_Entropy_RMS (X, Y);
      else
         ME_Power_Spectrum (X, FD, LD, FD, LD, RMS, False);
         return CC (Filter9Point (FD), Filter9Point (LD));
      end if;
   end Min_Entropy_Power_Spectrum;

   function FT_CC (Model, Data, Forcing : in Data_Pairs) return Long_Float is
      Model_S : Data_Pairs := Model;
      Data_S : Data_Pairs := Data;
      T : Data_Pairs := Forcing;
      RMS : Long_Float;
   begin
      for I in T'Range loop
         T (I).Value := T (I).Date;
      end loop;
      ME_Power_Spectrum
        (Forcing => T, Model => Model, Data => Data, Model_Spectrum => Model_S,
         Data_Spectrum => Data_S, RMS => RMS);
      Model_S := Window (Model_S, 2);
      Data_S := Window (Data_S, 2);
      -- return CC(Model_S, Data_S);
      return DTW_Distance (Model_S, Data_S, 9);
   end FT_CC;

   function FB_CC
     (Model, Data : in Data_Pairs; Lo, Hi : in Long_Float;
      Lo2, Hi2 : in Long_Float := 0.0) return Long_Float
   is
      use Ada.Numerics.Long_Elementary_Functions;
      Two_Pi : constant Long_Float := 2.0 * Ada.Numerics.Pi;
      N : constant Integer := Data'Length;
      T0 : constant Long_Float := Data (Data'First).Date;
      Span : constant Long_Float := Data (Data'Last).Date - T0;
      type Vec is array (1 .. N) of Long_Float;
      W, CB, SB, C, S, D, M : Vec;
      Num, DD, MM : Long_Float := 0.0;

      --  weighted series with its mean and linear trend removed
      procedure Prepare (X : in Data_Pairs; V : out Vec) is
         Sx, Sy, Sxx, Sxy, U, A, B : Long_Float := 0.0;
      begin
         for I in 1 .. N loop
            U := X (X'First + I - 1).Date - T0;
            Sx := Sx + U; Sy := Sy + X (X'First + I - 1).Value;
            Sxx := Sxx + U * U; Sxy := Sxy + U * X (X'First + I - 1).Value;
         end loop;
         B := (Long_Float (N) * Sxy - Sx * Sy) / (Long_Float (N) * Sxx - Sx * Sx);
         A := (Sy - B * Sx) / Long_Float (N);
         for I in 1 .. N loop
            U := X (X'First + I - 1).Date - T0;
            V (I) := W (I) * (X (X'First + I - 1).Value - A - B * U);
         end loop;
      end Prepare;

      procedure Band (F_Lo, F_Hi : in Long_Float) is
         K_Lo : constant Integer := Integer (Long_Float'Ceiling (F_Lo * Span));
         K_Hi : constant Integer := Integer (Long_Float'Floor (F_Hi * Span));
         Dc, Ds, Mc, Ms, Cn : Long_Float;
      begin
         if K_Hi < K_Lo or else K_Lo < 1 then
            return;
         end if;
         for I in 1 .. N loop   -- phase at the first bin; later bins by rotation
            C (I) := Cos (Two_Pi * Long_Float (K_Lo) * (Data (Data'First + I - 1).Date - T0) / Span);
            S (I) := Sin (Two_Pi * Long_Float (K_Lo) * (Data (Data'First + I - 1).Date - T0) / Span);
         end loop;
         for K in K_Lo .. K_Hi loop
            Dc := 0.0; Ds := 0.0; Mc := 0.0; Ms := 0.0;
            for I in 1 .. N loop
               Dc := Dc + D (I) * C (I); Ds := Ds + D (I) * S (I);
               Mc := Mc + M (I) * C (I); Ms := Ms + M (I) * S (I);
               Cn := C (I) * CB (I) - S (I) * SB (I);
               S (I) := S (I) * CB (I) + C (I) * SB (I);
               C (I) := Cn;
            end loop;
            Num := Num + Dc * Mc + Ds * Ms;
            DD := DD + Dc * Dc + Ds * Ds;
            MM := MM + Mc * Mc + Ms * Ms;
         end loop;
      end Band;
   begin
      if N < 8 or else Span <= 0.0 or else Model'Length /= N then
         return 0.0;
      end if;
      for I in 1 .. N loop
         W (I) := 0.5 * (1.0 - Cos (Two_Pi * (Data (Data'First + I - 1).Date - T0) / Span));
         CB (I) := Cos (Two_Pi * (Data (Data'First + I - 1).Date - T0) / Span);
         SB (I) := Sin (Two_Pi * (Data (Data'First + I - 1).Date - T0) / Span);
      end loop;
      Prepare (Data, D);
      Prepare (Model, M);
      Band (Lo, Hi);
      if Hi2 > Lo2 then
         Band (Lo2, Hi2);
      end if;
      if DD <= 0.0 or else MM <= 0.0 then
         return 0.0;
      end if;
      return Num / Sqrt (DD * MM);
   end FB_CC;

   --  FP_CC: correlation of the model and data POWER spectra over the band
   --  Lo .. Hi (cycles/year), bin by bin (linear power, Hann taper, mean and
   --  linear trend removed). Unlike FB_CC it ignores phase, so it rewards the
   --  spectral shape without rewarding the timing of particular events.
   function FP_CC
     (Model, Data : in Data_Pairs; Lo, Hi : in Long_Float) return Long_Float
   is
      use Ada.Numerics.Long_Elementary_Functions;
      Two_Pi : constant Long_Float := 2.0 * Ada.Numerics.Pi;
      N : constant Integer := Data'Length;
      T0 : constant Long_Float := Data (Data'First).Date;
      Span : constant Long_Float := Data (Data'Last).Date - T0;
      K_Lo : constant Integer := Integer (Long_Float'Ceiling (Lo * Span));
      K_Hi : constant Integer := Integer (Long_Float'Floor (Hi * Span));
      type Vec is array (1 .. N) of Long_Float;
      W, CB, SB, C, S, D, M : Vec;
      NB : constant Integer := Integer'Max (K_Hi - K_Lo + 1, 0);
      type Bins is array (1 .. Integer'Max (NB, 1)) of Long_Float;
      PD, PM : Bins := (others => 0.0);
      Dc, Ds, Mc, Ms, Cn, Avg_D, Avg_M, Num, DD, MM : Long_Float := 0.0;

      procedure Prepare (X : in Data_Pairs; V : out Vec) is
         Sx, Sy, Sxx, Sxy, U, A, B : Long_Float := 0.0;
      begin
         for I in 1 .. N loop
            U := X (X'First + I - 1).Date - T0;
            Sx := Sx + U; Sy := Sy + X (X'First + I - 1).Value;
            Sxx := Sxx + U * U; Sxy := Sxy + U * X (X'First + I - 1).Value;
         end loop;
         B := (Long_Float (N) * Sxy - Sx * Sy) / (Long_Float (N) * Sxx - Sx * Sx);
         A := (Sy - B * Sx) / Long_Float (N);
         for I in 1 .. N loop
            U := X (X'First + I - 1).Date - T0;
            V (I) := W (I) * (X (X'First + I - 1).Value - A - B * U);
         end loop;
      end Prepare;
   begin
      if N < 8 or else Span <= 0.0 or else Model'Length /= N or else NB < 3 or else K_Lo < 1 then
         return 0.0;
      end if;
      for I in 1 .. N loop
         W (I) := 0.5 * (1.0 - Cos (Two_Pi * (Data (Data'First + I - 1).Date - T0) / Span));
         CB (I) := Cos (Two_Pi * (Data (Data'First + I - 1).Date - T0) / Span);
         SB (I) := Sin (Two_Pi * (Data (Data'First + I - 1).Date - T0) / Span);
      end loop;
      Prepare (Data, D);
      Prepare (Model, M);
      for I in 1 .. N loop   -- phase at the first bin; later bins by rotation
         C (I) := Cos (Two_Pi * Long_Float (K_Lo) * (Data (Data'First + I - 1).Date - T0) / Span);
         S (I) := Sin (Two_Pi * Long_Float (K_Lo) * (Data (Data'First + I - 1).Date - T0) / Span);
      end loop;
      for K in 1 .. NB loop
         Dc := 0.0; Ds := 0.0; Mc := 0.0; Ms := 0.0;
         for I in 1 .. N loop
            Dc := Dc + D (I) * C (I); Ds := Ds + D (I) * S (I);
            Mc := Mc + M (I) * C (I); Ms := Ms + M (I) * S (I);
            Cn := C (I) * CB (I) - S (I) * SB (I);
            S (I) := S (I) * CB (I) + C (I) * SB (I);
            C (I) := Cn;
         end loop;
         PD (K) := Dc * Dc + Ds * Ds;
         PM (K) := Mc * Mc + Ms * Ms;
         Avg_D := Avg_D + PD (K); Avg_M := Avg_M + PM (K);
      end loop;
      Avg_D := Avg_D / Long_Float (NB); Avg_M := Avg_M / Long_Float (NB);
      for K in 1 .. NB loop
         Num := Num + (PD (K) - Avg_D) * (PM (K) - Avg_M);
         DD := DD + (PD (K) - Avg_D) ** 2;
         MM := MM + (PM (K) - Avg_M) ** 2;
      end loop;
      if DD <= 0.0 or else MM <= 0.0 then
         return 0.0;
      end if;
      return Num / Sqrt (DD * MM);
   end FP_CC;

   -- Hoyer_Spectral_Peak
   --
   --  HOYER_LEGACY=TRUE: the original score, Hoyer sparsity of the data's
   --  power on the ME grid (FSTART, FSTEP or FMULT), first bin dropped
   Hoyer_Legacy : constant Boolean := GEM.Getenv ("HOYER_LEGACY", False);
   --  bins at multiples of Base / HOYER_SUB, from HOYER_KMIN to HOYER_KMAX
   --  times Base; the low cut keeps out the bins a collapsing manifold fills
   Hoyer_K_Min : constant Long_Float := GEM.Getenv ("HOYER_KMIN", 0.1);
   Hoyer_K_Max : constant Long_Float := GEM.Getenv ("HOYER_KMAX", 20.0);
   Hoyer_Sub : constant Integer := GEM.Getenv ("HOYER_SUB", 4);
   --  HOYER_POWER=TRUE: sparsity of the power, not the amplitude (greedier
   --  for one dominant winding; the legacy score always uses power)
   Hoyer_Power : constant Boolean := GEM.Getenv ("HOYER_POWER", False);

   function Hoyer_Spectral_Peak
     (Data, Forcing : in Data_Pairs; Base : in Long_Float) return Long_Float
   is
      use Ada.Numerics.Long_Elementary_Functions;

      function Hoyer (L1, L2_Squared : Long_Float; N : Integer)
         return Long_Float is
      begin
         if L2_Squared <= 0.0 or else N < 2 then
            return 0.0;
         end if;
         return (Sqrt (Long_Float (N)) - L1 / Sqrt (L2_Squared)) /
           (Sqrt (Long_Float (N)) - 1.0);
      end Hoyer;

   begin
      if Hoyer_Legacy then
         declare
            Data_S : Data_Pairs (Data'Range);
            Value, Sum : Long_Float := 0.0;
            L1, L2 : Long_Float := 0.0;
         begin
            Manifold_Power_Spectrum (Forcing, Data, Data_S, Value, Sum);
            for I in Data_S'First + 1 .. Data_S'Last loop
               L1 := L1 + Data_S (I).Value;
               L2 := L2 + Data_S (I).Value * Data_S (I).Value;
            end loop;
            L2 := Sqrt (L2);
            return (Sqrt (Long_Float (Data_S'Length)) - L1 / L2) /
              (Sqrt (Long_Float (Data_S'Length)) - 1.0);
         end;
      end if;

      --  Hoyer (data) - Hoyer (surrogate), the surrogate being the same data
      --  circularly shifted by half its length on the same manifold: a
      --  collapsed or degenerate manifold makes both sparse, so only peaks
      --  tied to the data's own timing score
      declare
         First : constant Integer := Data'First + 8;  -- remove Init value
         Len : constant Integer := Data'Last - First + 1;
         Half : constant Integer := Len / 2;
         Sub : constant Integer := Integer'Max (Hoyer_Sub, 1);
         B : constant Long_Float := abs Base;
         J_Lo : constant Integer :=
           Integer (Long_Float'Ceiling (Hoyer_K_Min * Long_Float (Sub)));
         J_Hi : constant Integer :=
           Integer (Long_Float'Floor (Hoyer_K_Max * Long_Float (Sub)));
         X : array (0 .. Len - 1) of Long_Float;
         Mean, F, S, C, SS, SC, V, VS : Long_Float := 0.0;
         L1, L2, L1S, L2S : Long_Float := 0.0;
         N_Valid : Integer := 0;
      begin
         if Len < 16 or else B = 0.0 or else J_Hi - Integer'Max (J_Lo, 1) < 1
         then
            return 0.0;
         end if;
         --  mean taken over the non-padded samples; zero padding stays zero
         for I in X'Range loop
            X (I) := Data (First + I).Value;
            if X (I) /= 0.0 then
               Mean := Mean + X (I);
               N_Valid := N_Valid + 1;
            end if;
         end loop;
         if N_Valid > 0 then
            Mean := Mean / Long_Float (N_Valid);
            for I in X'Range loop
               if X (I) /= 0.0 then
                  X (I) := X (I) - Mean;
               end if;
            end loop;
         end if;
         for J in Integer'Max (J_Lo, 1) .. J_Hi loop
            F := 2.0 * Pi * B * Long_Float (J) / Long_Float (Sub);
            S := 0.0;
            C := 0.0;
            SS := 0.0;
            SC := 0.0;
            for I in X'Range loop
               declare
                  Sn : constant Long_Float := Sin (F * Forcing (First + I).Value);
                  Cs : constant Long_Float := Cos (F * Forcing (First + I).Value);
                  XS : constant Long_Float := X ((I + Half) mod Len);
               begin
                  S := S + Sn * X (I);
                  C := C + Cs * X (I);
                  SS := SS + Sn * XS;
                  SC := SC + Cs * XS;
               end;
            end loop;
            V := S * S + C * C;
            VS := SS * SS + SC * SC;
            if not Hoyer_Power then
               V := Sqrt (V);
               VS := Sqrt (VS);
            end if;
            L1 := L1 + V;
            L2 := L2 + V * V;
            L1S := L1S + VS;
            L2S := L2S + VS * VS;
         end loop;
         return Hoyer (L1, L2, J_Hi - Integer'Max (J_Lo, 1) + 1) -
           Hoyer (L1S, L2S, J_Hi - Integer'Max (J_Lo, 1) + 1);
      end;
   end Hoyer_Spectral_Peak;
   
   procedure Dump (Model, Data : in Data_Pairs; Run_Time : Long_Float := 200.0)
   is
   begin
      for I in Data'Range loop
         Text_IO.Put_Line
           (Data (I).Date'Img & " " & Model (I).Value'Img & " " &
            Data (I).Value'Img);
         exit when Model (I).Date > Run_Time;
      end loop;
   end Dump;

   Running : Boolean := True;

   procedure Stop is
   begin
      Running := False;
   end Stop;

   function Halted return Boolean is
   begin
      return not Running;
   end Halted;

   procedure Continue is
   begin
      Running := True;
   end Continue;

   --
   -- protect the file from reentrancy
   --

   protected Safe is
      procedure Save
        (Model, Data, Forcing : in Data_Pairs; File_Name : in String;
         IR : in Long_Float := 0.0);
      procedure Save
        (Model : in Data_Pairs; Mag : in Integer; File_Name : in String);
   end Safe;

   protected body Safe is
      procedure Save
        (Model, Data, Forcing : in Data_Pairs; File_Name : in String;
         IR : in Long_Float := 0.0)
      is
         FT : Text_IO.File_Type;
         Model_S : Data_Pairs := Model;
         Data_S : Data_Pairs := Data;
         RMS : Long_Float;
         --  Modulation-only power spectrum, gated by UNCOMPENSATED (default
         --  False -- old behavior unchanged). The saved Model already has
         --  the post-LTE lag-12 IR differential applied
         --  (Model(I) := Model(I) - IR*Model(I-12), computed with both taps
         --  reading the pre-adjustment Model); the regression that produced
         --  the pre-adjustment modulation was fit against DR = Data +
         --  IR*Data(I-12), not Data itself. To see the modulation alone,
         --  against what it was actually fit to match: undo the lag-12
         --  differential on Model (a recursive inverse, built up in
         --  increasing-index order using the already-recovered value 12
         --  steps back), reproduce DR on Data (non-recursive -- both taps
         --  are the original Data, exactly like the forward construction),
         --  then rescale the decompensated Model by a single best-fit
         --  scalar so its amplitude is comparable to DR's -- the raw
         --  modulation has no inherent reason to already share that scale.
         --  This only feeds the spectrum below; the CSV row output further
         --  down still uses the untouched Model/Data/Forcing parameters, so
         --  the actual fit (IR included) is never altered.
         Uncompensated_Mode : constant Boolean :=
           GEM.Getenv ("UNCOMPENSATED", False);
         Year_Lag : constant Integer := IR_Lag_Samples;
         Model_Spec : Data_Pairs := Model;
         Data_Spec : Data_Pairs := Data;
      begin
         --  Unrolled, the Model_Spec recursion below is a geometric series
         --  in IR (Model_orig(I) = sum_k IR**k * Model_final(I-12k)) and
         --  only stays bounded for |IR| < 1, regardless of sign -- for
         --  |IR| >= 1 (seen in practice, e.g. tpi's IR=-1.21) it diverges
         --  across the record, which then wrecks the Scale computation
         --  below (dominated by the blown-up tail). Guarded: skip the
         --  decompensation and fall through to the unmodified Model/Data
         --  (same as Uncompensated_Mode=False) rather than emitting
         --  garbage into the saved spectrum.
         if Uncompensated_Mode and then IR /= 0.0 and then abs (IR) >= 1.0
         then
            Text_IO.Put_Line
              ("WARNING: |IR| =" & IR'Img &
               " >= 1 -- decompensation is unstable at this magnitude." &
               " Skipping for the saved spectrum.");
         end if;
         if Uncompensated_Mode and then IR /= 0.0 and then abs (IR) < 1.0 then
            for I in Model'First + Year_Lag .. Model'Last loop
               Model_Spec (I).Value :=
                 Model (I).Value + IR * Model_Spec (I - Year_Lag).Value;
            end loop;
            for I in Data'First + Year_Lag .. Data'Last loop
               Data_Spec (I).Value :=
                 Data (I).Value + IR * Data (I - Year_Lag).Value;
            end loop;
            declare
               Num, Den : Long_Float := 0.0;
               Scale : Long_Float := 1.0;
            begin
               for I in Model_Spec'Range loop
                  Num := Num + Model_Spec (I).Value * Data_Spec (I).Value;
                  Den := Den + Model_Spec (I).Value * Model_Spec (I).Value;
               end loop;
               if Den > 0.0 then
                  Scale := Num / Den;
               end if;
               for I in Model_Spec'Range loop
                  Model_Spec (I).Value := Model_Spec (I).Value * Scale;
               end loop;
            end;
         end if;
         Text_IO.Create
           (File => FT, Name => File_Name, Mode => Text_IO.Out_File);
         if Model_S'Length < 10_000 then
            if Is_Minimum_Entropy then
               ME_Power_Spectrum
                 (Forcing => Model_Spec, Model => Forcing, Data => Data_Spec,
                  Model_Spectrum => Model_S, Data_Spectrum => Data_S,
                  RMS => RMS, Phase => False);
            else
               ME_Power_Spectrum
                 (Forcing => Forcing, Model => Model_Spec, Data => Data_Spec,
                  Model_Spectrum => Model_S, Data_Spectrum => Data_S,
                  RMS => RMS);
               Model_S := Window (Model_S, 2);
               Data_S := Window (Data_S, 2);
            end if;
         end if;
         for I in Data'Range loop
            Text_IO.Put_Line
              (FT,
               Data (I).Date'Img & ", " & Model (I).Value'Img & ", " &
               Data (I).Value'Img & ", " & Forcing (I).Value'Img & ", " &
               Data_S (I).Date'Img & ", " & Model_S (I).Value'Img & ", " &
               Data_S (I).Value'Img);
         end loop;
         Text_IO.Close (FT);
      end Save;

      procedure Save
        (Model : in Data_Pairs; Mag : in Integer; File_Name : in String)
      is
         FT : Text_IO.File_Type;
         Model_S : Data_Pairs := Expand (Model, Mag);
      begin
         if Mag > 1 then
            Text_IO.Create
              (File => FT, Name => File_Name, Mode => Text_IO.Out_File);
            for I in Model_S'Range loop
               Text_IO.Put_Line
                 (FT, Model_S (I).Date'Img & ", " & Model_S (I).Value'Img);
            end loop;
            Text_IO.Close (FT);
         end if;
      end Save;
   end Safe;

   procedure Save
     (Model, Data, Forcing : in Data_Pairs;
      File_Name : in String := "lte_results.csv";
      IR : in Long_Float := 0.0)
   is
   begin
      Safe.Save (Model, Data, Forcing, File_Name, IR);
      Safe.Save (Forcing, Magnify, "mag_" & File_Name);
   end Save;

   -- 3 point median
   function Median (Raw : in Data_Pairs) return Data_Pairs is
      Res : Data_Pairs := Raw;
   begin
      for I in Raw'First + 1 .. Raw'Last - 1 loop
         if Raw (I - 1).Value < Raw (I).Value then
            if Raw (I - 1).Value >= Raw (I + 1).Value then
               Res (I).Value := Raw (I - 1).Value;
            elsif Raw (I).Value < Raw (I + 1).Value then
               Res (I).Value := Raw (I).Value;
            else
               Res (I).Value := Raw (I + 1).Value;
            end if;
         else
            if Raw (I - 1).Value < Raw (I + 1).Value then
               Res (I).Value := Raw (I - 1).Value;
            elsif Raw (I).Value >= Raw (I + 1).Value then
               Res (I).Value := Raw (I).Value;
            else
               Res (I).Value := Raw (I + 1).Value;
            end if;
         end if;
      end loop;
      return Res;
   end Median;

   function Window
     (Raw : in Data_Pairs; Lobe_Width : in Positive) return Data_Pairs
   is
      Res : Data_Pairs := Raw;
   begin
      for I in Raw'First + Lobe_Width .. Raw'Last - Lobe_Width loop
         Res (I).Value := 0.0;
         for J in I - Lobe_Width .. I + Lobe_Width loop
            Res (I).Value := Res (I).Value + Raw (J).Value;
         end loop;
         Res (I).Value := Res (I).Value / Long_Float (2 * Lobe_Width + 1);
      end loop;
      return Res;
   end Window;

   -- Multiple Linear Regression types

   package MLR is new Ada.Numerics.Generic_Real_Arrays (Real => Long_Float);
   subtype Vector is MLR.Real_Vector;
   subtype Matrix is MLR.Real_Matrix;

   function To_Matrix
     (Source : Vector; Column_Vector : Boolean := True) return Matrix
   is
      Result : Matrix (1 .. 1, Source'Range);
   begin
      for Column in Source'Range loop
         Result (1, Column) := Source (Column);
      end loop;
      if Column_Vector then
         return MLR.Transpose (Result);
      else
         return Result;
      end if;
   end To_Matrix;

   function To_Row_Vector
     (Source : Matrix; Column : Positive := 1) return Vector
   is
      Result : Vector (Source'Range (1));
   begin
      for Row in Result'Range loop
         Result (Row) := Source (Row, Column);
      end loop;
      return Result;
   end To_Row_Vector;

   --  Penalty (optional): extra ridge per column, added to the diagonal on
   --  top of Ridge_Lambda (WRIDGE); empty = none.
   function Regression_Coefficients
     (Source : Vector; Regressors : Matrix;
      Penalty : Vector := (1 .. 0 => 0.0)) return Vector
   is
      Result : Matrix (Regressors'Range (2), 1 .. 1);
      Nil : Vector (1 .. 0);
   begin
      if Source'Length /= Regressors'Length (1) then
         raise Constraint_Error;
      end if;
      declare
         Regressors_T : constant Matrix := MLR.Transpose (Regressors);
         use MLR;
         Normal : Matrix := Regressors_T * Regressors +
              Ridge_Lambda *
                MLR.Unit_Matrix
                  (Order   => Regressors'Length (2),
                   First_1 => Regressors'First (2),
                   First_2 => Regressors'First (2));
      begin
         for J in Penalty'Range loop
            Normal (J, J) := Normal (J, J) + Penalty (J);
         end loop;
         Result := MLR.Inverse (Normal) * Regressors_T * To_Matrix (Source);
      end;
      return To_Row_Vector (Source => Result);
   exception
      when Constraint_Error => -- Singular
         Text_IO.Put_Line ("Singular result, converging?");
         delay 1.0;
         return Nil; -- Source;  -- Doesn't matter, will give a junk result
   end Regression_Coefficients;

   procedure Regression_Factors
     (Data_Records : in Data_Pairs;
      --First, Last,  -- Training Interval

      NM : in Positive; -- # modulations
      Forcing : in Data_Pairs;  -- Value @ Time
      -- Factors_Matrix : in out Matrix;

      DBLT : in Periods;
      DALTAP : out Amp_Phases;
      DALEVEL : out Long_Float;
      DAK0 : out Long_Float;
      Secular_Trend : in out Long_Float;
      Accel : out Long_Float;
      Accel_Ref : out Long_Float;
      Aero : out Long_Float;
      Singular : out Boolean;
      Annual : out Annual_Harmonics;
      Third : in Long_Float := 0.0;
      IR : in Long_Float := 0.0;
      NonLin : in Long_Float := 1.0;
      Alpha : in Long_Float := 0.0;
      M_Min : in Long_Float := 0.0;
      CW_Freq : in Long_Float := 0.0;
      TS_Freq : in Long_Float := 0.0;
      Ann_Freq : in Long_Float := 1.0;
      Winding_Penalty : in Boolean := False)
   is

      use Ada.Numerics.Long_Elementary_Functions;
      First : Integer := Data_Records'First;
      Last : Integer := Data_Records'Last;
      Pi : Long_Float := Ada.Numerics.Pi;
      Trend : Boolean := Secular_Trend > 0.0;
      -- Add_Trend : Integer := Integer(Secular_Trend);
      --  ACCEL (default TRUE): include the (t - Accel_Ref)**2 column.
      --  Opt-out added 2026-09-30: across the 89 Sep2026 quads the other
      --  regressors already explain ~97% of that column, and dropping it
      --  improved decade-blocked cross-validation in 63/89 quads with no
      --  change to the prorated global fit. With ACCEL=FALSE, Accel := 0
      --  and Secular_Trend is the plain linear rate.
      Accel_On : constant Boolean := GEM.Getenv ("ACCEL", True);
      --  Column layout after the 2 + 2*NM tidal columns (Base):
      --  Base+1 cos(2 pi t), Base+2 sin(2 pi t), Base+3 cos(4 pi t),
      --  Base+4 sin(4 pi t), Base+5 t, Base+6 (t - Accel_Ref)**2.
      Base : constant Integer := 2 + NM * 2;
      Add_Trend : Integer :=
        (if Trend then (if Accel_On then 6 else 5) else 0);
      --  Optional CW pair (CW_Freq > 0): CW_Col cos, CW_Col + 1 sin, right
      --  after the trend columns; absent, the layout is unchanged.
      CW_On : constant Boolean := CW_Freq /= 0.0;
      CW_Col : constant Integer := Base + Add_Trend + 1;
      Add_CW : constant Integer := (if CW_On then 2 else 0);
      --  Optional TESS pair (TS_Freq /= 0): TS_Col cos, TS_Col + 1 sin.
      TS_On : constant Boolean := TS_Freq /= 0.0;
      TS_Col : constant Integer := Base + Add_Trend + Add_CW + 1;
      Add_TS : constant Integer := (if TS_On then 2 else 0);
      --  Optional aerosol column, always the last one when AERO is set.
      Aero_Col : constant Integer :=
        (if Aero_On then Base + Add_Trend + Add_CW + Add_TS + 1 else 0);
      Num_Coefficients : constant Integer :=
        Base + Add_Trend + Add_CW + Add_TS + Boolean'Pos (Aero_On);
      RData : Vector (1 .. Last - First + 1);
      Factors_Matrix : Matrix (1 .. Last - First + 1, 1 .. Num_Coefficients);
      Value : Long_Float;
      --  Fold the same post-LTE lag-12 delay differential
      --  (Model(I) := Model(I) - IR*Model(I-12), see the Save procedure
      --  below and Calc_Forcing in -solution.adb) into the regression
      --  BASIS instead of approximating it via a pre-emphasized target
      --  (DR = Data + IR*Data(I-12)). Fitting X against DR then applying
      --  L post-hoc is NOT equivalent to directly minimizing
      --  ||L*X*beta - Data||^2 in general (L is not orthogonal), so it's
      --  provably non-optimal for the actual quantity the search's own
      --  accept/reject metric measures (Model_final vs Data). Regressing
      --  L*X directly against the untransformed Data_Records (the caller
      --  skips the DR pre-emphasis in this mode, passing raw Data through
      --  unchanged) is a single, jointly-optimal regression -- the
      --  standard pre-whitening/GLS way of handling a known
      --  autocorrelation structure, rather than approximating around it.
      --  Gated by UNCOMPENSATED (default False, old behavior byte-for-byte
      --  unchanged) so the original DR-based approach stays available.
      Uncompensated_Mode : constant Boolean :=
        GEM.Getenv ("UNCOMPENSATED", False);
      Year_Lag : constant Integer := IR_Lag_Samples;
      Leg_Diff : constant Integer := Integer'Max (0, GEM.Getenv ("LEG_DIFF", 0));
      Leg_HP : constant Integer :=
        (if Integer'(GEM.Getenv ("LEG_LP", 0)) > 0 then -Integer'(GEM.Getenv ("LEG_LP", 0))   -- LEG_LP K: low-pass twin
         else Integer'Max (0, GEM.Getenv ("LEG_HP", 0)));
      HP_Split : constant Long_Float := GEM.Getenv ("TRAIN_END", 9999.0);
      HP_Start : constant Long_Float := GEM.Getenv ("IDATE", 0.0);
      --  WRIDGE: per-column penalty on the winding columns 3 .. Base
      WR_On : constant Boolean := Winding_Penalty and then Winding_Ridge > 0.0;
      Penalty : Vector (1 .. (if WR_On then Base else 0)) := (others => 0.0);
      Lead : constant Integer := GEM.Getenv ("LTE_LEAD", 0);
      Hi_Amp : constant Long_Float := GEM.Getenv ("HI_ORDER_AMP", 0.0);
      Hi_K   : constant Long_Float := GEM.Getenv ("HI_ORDER_K", 0.0);
      Hi_Ph  : constant Long_Float := GEM.Getenv ("HI_ORDER_PHASE", 0.0);
      Hi_Pow : constant Long_Float := GEM.Getenv ("HI_ORDER_POW", 0.0);
      Out_Flt : constant String := GEM.Getenv ("OUT_FILTER", "");
      Hi_Vec : Vector (1 .. Last - First + 1) := (others => 0.0);
   begin
      for K in 1 .. (if WR_On then NM else 0) loop
         Penalty (2 + 2 * K - 1) := Winding_Ridge
           * Long_Float (Last - First + 1) / 2.0
           * (abs DBLT (K) / Winding_Ridge_K) ** Winding_Ridge_P;
         Penalty (2 + 2 * K) := Penalty (2 + 2 * K - 1);
      end loop;
      Annual := (0.0, 0.0, 0.0, 0.0, others => <>);
      --  The Accel column below is (Date - Forcing (First).Date)**2;
      --  returned so the caller evaluates the model around the SAME date
      --  (Trend's meaning depends on it: rate(t) = Trend +
      --  2*Accel*(t - Accel_Ref)).
      Accel_Ref :=
        (if First in Forcing'Range then Forcing (First).Date else 0.0);
      Aero := 0.0;
      for I in First .. Last loop
         declare
            Idx : constant Integer :=
              Integer'Max (Forcing'First, Integer'Min (Forcing'Last, I + Lead));
            FV  : constant Long_Float := Forcing (Idx).Value;
         begin
            RData (I - First + 1) := Data_Records (I).Value;
            Factors_Matrix (I - First + 1, 1) := 1.0;  -- DC offset
            Factors_Matrix (I - First + 1, 2) := FV;
            for K in DBLT'First .. NM loop  -- D.B.LT'First = 1
               Value :=
                 Sin (2.0 * Pi * DBLT (K) * FV);
               if NonLin /= 1.0 then
                  Value := SPow (Value, NonLin);
               end if;
               Value := Value * Exp (FV * Third);
               Factors_Matrix (I - First + 1, 3 + (K - 1) * 2) := Value;
               Value :=
                 Cos (2.0 * Pi * DBLT (K) * FV);
               if NonLin /= 1.0 then
                  Value := SPow (Value, NonLin);
               end if;
               Value := Value * Exp (FV * Third);
               Factors_Matrix (I - First + 1, 4 + (K - 1) * 2) := Value;
            end loop;
            if Hi_Amp /= 0.0 and then Hi_Pow > 0.0 then
               declare
                  S_Hi : constant Long_Float :=
                    abs (Sin (2.0 * Pi * Hi_K * FV + Hi_Ph));
               begin
                  if S_Hi > 1.0E-12 then
                     Hi_Vec (I - First + 1) := Hi_Amp * (S_Hi ** Hi_Pow);
                  end if;
               end;
            end if;
         end;
         if Trend then
            Factors_Matrix (I - First + 1, Base + 4) := Sin(4.0 * Pi * Ann_Freq * Forcing (I).Date);
            Factors_Matrix (I - First + 1, Base + 3) := Cos(4.0 * Pi * Ann_Freq * Forcing (I).Date);
            Factors_Matrix (I - First + 1, Base + 2) := Sin(2.0 * Pi * Ann_Freq * Forcing (I).Date);
            Factors_Matrix (I - First + 1, Base + 1) := Cos(2.0 * Pi * Ann_Freq * Forcing (I).Date);
            Factors_Matrix (I - First + 1, Base + 5) :=
              Forcing (I).Date;
            --  Integer exponent -- see the matching comment in LTE; base
            --  is never negative here (I ranges over First..Last of the
            --  same array) but kept consistent with the same safe form.
            if Accel_On then
               Factors_Matrix (I - First + 1, Base + 6) :=
                 (Forcing (I).Date - Forcing (First).Date)**2;
            end if;
         end if;
         if CW_On then
            Factors_Matrix (I - First + 1, CW_Col) :=
              Cos (2.0 * Pi * CW_Freq * Forcing (I).Date);
            Factors_Matrix (I - First + 1, CW_Col + 1) :=
              Sin (2.0 * Pi * CW_Freq * Forcing (I).Date);
         end if;
         if TS_On then
            Factors_Matrix (I - First + 1, TS_Col) :=
              Cos (2.0 * Pi * TS_Freq * Forcing (I).Date);
            Factors_Matrix (I - First + 1, TS_Col + 1) :=
              Sin (2.0 * Pi * TS_Freq * Forcing (I).Date);
         end if;
         if Aero_On then
            Factors_Matrix (I - First + 1, Aero_Col) :=
              Aero_Value (Forcing (I).Date);
         end if;
      end loop;

      if Out_Flt = "TRI9" then
         declare
            N_Rows : constant Integer := Last - First + 1;
            Tmp    : Vector (1 .. N_Rows);
            Acc, W : Long_Float;
            K      : Integer;
         begin
            for Col in 1 .. Num_Coefficients loop
               for R in 1 .. N_Rows loop
                  Tmp (R) := Factors_Matrix (R, Col);
               end loop;
               for R in 1 .. N_Rows loop
                  Acc := 0.0;
                  for D in -4 .. 4 loop
                     K := Integer'Max (1, Integer'Min (N_Rows, R + D));
                     W := (if abs D <= 1 then 2.0 / 12.0 else 1.0 / 12.0);
                     Acc := Acc + W * Tmp (K);
                  end loop;
                  Factors_Matrix (R, Col) := Acc;
               end loop;
            end loop;
            if Hi_Amp /= 0.0 and then Hi_Pow > 0.0 then
               Tmp := Hi_Vec;
               for R in 1 .. N_Rows loop
                  Acc := 0.0;
                  for D in -4 .. 4 loop
                     K := Integer'Max (1, Integer'Min (N_Rows, R + D));
                     W := (if abs D <= 1 then 2.0 / 12.0 else 1.0 / 12.0);
                     Acc := Acc + W * Tmp (K);
                  end loop;
                  Hi_Vec (R) := Acc;
               end loop;
            end if;
         end;
      end if;
      if Hi_Amp /= 0.0 and then Hi_Pow > 0.0 then
         for R in 1 .. Last - First + 1 loop
            RData (R) := RData (R) - Hi_Vec (R);
         end loop;
      end if;

      --  ANNUAL_DITHER: remove each manifold-derived column's seasonal
      --  pattern (k0*F and the winding sin/cos columns), as is done to the
      --  model output, so the regression fits anomalies to anomalies.
      if Dither_On then
         for J in 2 .. Base loop
            declare
               Sum : array (0 .. 11) of Long_Float := (others => 0.0);
               Cnt : array (0 .. 11) of Natural := (others => 0);
               All_Mean : Long_Float := 0.0;
               N : Natural := 0;
               M : Integer;
            begin
               for Row in 1 .. Last - First + 1 loop
                  M := Month_Of (Forcing (First + Row - 1).Date);
                  Sum (M) := Sum (M) + Factors_Matrix (Row, J);
                  Cnt (M) := Cnt (M) + 1;
               end loop;
               for K in 0 .. 11 loop
                  if Cnt (K) > 0 then
                     Sum (K) := Sum (K) / Long_Float (Cnt (K));
                     All_Mean := All_Mean + Sum (K);
                     N := N + 1;
                  end if;
               end loop;
               if N > 0 then
                  All_Mean := All_Mean / Long_Float (N);
               end if;
               for Row in 1 .. Last - First + 1 loop
                  M := Month_Of (Forcing (First + Row - 1).Date);
                  Factors_Matrix (Row, J) :=
                    Factors_Matrix (Row, J) - (Sum (M) - All_Mean);
               end loop;
            end;
         end loop;
      end if;

      --  ALPHA: the gain applies only where the manifold is inside the
      --  Alpha window AND the summed winding term is POSITIVE (negative
      --  excursions are left alone). That sign depends on the amplitudes
      --  being fitted, so: pass 1 fits without the gain and gives the sign
      --  of the winding sum on each row; the winding columns of the rows
      --  that qualify are then scaled, and the regression below (pass 2)
      --  is the one that counts. LTE applies the same rule to its own
      --  winding sum; the two can only differ where that sum is ~0, where
      --  the gain changes nothing.
      if Alpha > 0.0 then
         declare
            Pass1_Matrix : Matrix := Factors_Matrix;
         begin
            if Uncompensated_Mode and then IR /= 0.0 then
               for J in 1 .. Num_Coefficients loop
                  for Row in reverse Year_Lag + 1 .. Last - First + 1 loop
                     Pass1_Matrix (Row, J) :=
                       Pass1_Matrix (Row, J) - IR * Pass1_Matrix (Row - Year_Lag, J);
                  end loop;
               end loop;
            end if;
            if Leg_Diff > 0 then
               for J in 1 .. Num_Coefficients loop
                  declare
                     Ss_Raw, Ss_Dif, Dv : Long_Float := 0.0;
                  begin
                     for Row in Leg_Diff + 1 .. Last - First + 1 loop
                        Dv := Pass1_Matrix (Row, J) - Pass1_Matrix (Row - Leg_Diff, J);
                        Ss_Dif := Ss_Dif + Dv * Dv;
                        Ss_Raw := Ss_Raw + Pass1_Matrix (Row, J) * Pass1_Matrix (Row, J);
                     end loop;
                     --  a column the difference annihilates (constant, annual, semi-annual) is
                     --  kept raw: its coefficient comes out ~0 on D_L data and the output
                     --  difference cancels it, instead of a singular solve
                     if Ss_Dif > 1.0E-9 * Ss_Raw then
                        for Row in reverse 1 .. Last - First + 1 loop
                           Pass1_Matrix (Row, J) :=
                             (if Row > Leg_Diff
                              then Pass1_Matrix (Row, J) - Pass1_Matrix (Row - Leg_Diff, J)
                              else 0.0);
                        end loop;
                     end if;
                  end;
               end loop;
            end if;
            --  LEG_HP K: segment-aware high-pass of every basis column (GEM.Seg_HP), exact match
            --  of the data-side transform; a column it annihilates (the constant) is kept raw.
            if Leg_HP /= 0 then
               declare
                  NR : constant Natural := Last - First + 1;
                  Tv : GEM.Seg_HP.Vec (1 .. NR);
                  Cv : GEM.Seg_HP.Vec (1 .. NR);
                  Ss_Raw, Ss_Hp : Long_Float;
               begin
                  for Row in 1 .. NR loop
                     Tv (Row) := Forcing (First + Row - 1).Date;
                  end loop;
                  for J in 1 .. Num_Coefficients loop
                     for Row in 1 .. NR loop
                        Cv (Row) := Pass1_Matrix (Row, J);
                     end loop;
                     GEM.Seg_HP.Apply (Cv, Tv, Leg_HP, HP_Split, HP_Start);
                     Ss_Raw := 0.0;
                     Ss_Hp := 0.0;
                     for Row in 1 .. NR loop
                        Ss_Raw := Ss_Raw + Pass1_Matrix (Row, J) ** 2;
                        Ss_Hp := Ss_Hp + Cv (Row) ** 2;
                     end loop;
                     if Ss_Hp > 1.0E-9 * Ss_Raw then
                        for Row in 1 .. NR loop
                           Pass1_Matrix (Row, J) := Cv (Row);
                        end loop;
                     end if;
                  end loop;
               end;
            end if;
            declare
               C1 : constant Vector :=
                 Regression_Coefficients
                   (Source => RData, Regressors => Pass1_Matrix,
                    Penalty => Penalty);
               G, WSum : Long_Float;
            begin
               if C1'Length > 0 then
                  for Row in 1 .. Last - First + 1 loop
                     G := Alpha_Gain
                       (Alpha_Signal (Forcing, First + Row - 1), M_Min, Alpha);
                     if G /= 1.0 then
                        WSum := 0.0;
                        for J in 3 .. Base loop
                           WSum := WSum + C1 (J) * Factors_Matrix (Row, J);
                        end loop;
                        if WSum > 0.0 then
                           for J in 3 .. Base loop
                              Factors_Matrix (Row, J) :=
                                Factors_Matrix (Row, J) * G;
                           end loop;
                        end if;
                     end if;
                  end loop;
               end if;
            end;
         end;
      end if;

      --  Fold L (the lag-12 delay differential) into every basis column,
      --  matching exactly how it's later applied to the combined LTE
      --  output -- both taps read the not-yet-modified column, via the
      --  same reverse-order trick used on Model itself, so this is an
      --  exact (not approximate) transform of the basis, unlike DR's
      --  single-term approximation of L^{-1} on the target side.
      if Uncompensated_Mode and then IR /= 0.0 then
         for J in 1 .. Num_Coefficients loop
            for Row in reverse Year_Lag + 1 .. Last - First + 1 loop
               Factors_Matrix (Row, J) :=
                 Factors_Matrix (Row, J) - IR * Factors_Matrix (Row - Year_Lag, J);
            end loop;
         end loop;
      end if;
      --  LEG_DIFF L: the leg's data are D_L y; difference the basis the same way (exact),
      --  rows <= L zeroed. The model output gets the same difference in Solution.
      if Leg_Diff > 0 then
         for J in 1 .. Num_Coefficients loop
            declare
               Ss_Raw, Ss_Dif, Dv : Long_Float := 0.0;
            begin
               for Row in Leg_Diff + 1 .. Last - First + 1 loop
                  Dv := Factors_Matrix (Row, J) - Factors_Matrix (Row - Leg_Diff, J);
                  Ss_Dif := Ss_Dif + Dv * Dv;
                  Ss_Raw := Ss_Raw + Factors_Matrix (Row, J) * Factors_Matrix (Row, J);
               end loop;
               --  a column the difference annihilates (constant, annual, semi-annual) is
               --  kept raw: its coefficient comes out ~0 on D_L data and the output
               --  difference cancels it, instead of a singular solve
               if Ss_Dif > 1.0E-9 * Ss_Raw then
                  for Row in reverse 1 .. Last - First + 1 loop
                     Factors_Matrix (Row, J) :=
                       (if Row > Leg_Diff
                        then Factors_Matrix (Row, J) - Factors_Matrix (Row - Leg_Diff, J)
                        else 0.0);
                  end loop;
               end if;
            end;
         end loop;
      end if;
      --  LEG_HP K: segment-aware high-pass of every basis column (GEM.Seg_HP), exact match
      --  of the data-side transform; a column it annihilates (the constant) is kept raw.
      if Leg_HP /= 0 then
         declare
            NR : constant Natural := Last - First + 1;
            Tv : GEM.Seg_HP.Vec (1 .. NR);
            Cv : GEM.Seg_HP.Vec (1 .. NR);
            Ss_Raw, Ss_Hp : Long_Float;
         begin
            for Row in 1 .. NR loop
               Tv (Row) := Forcing (First + Row - 1).Date;
            end loop;
            for J in 1 .. Num_Coefficients loop
               for Row in 1 .. NR loop
                  Cv (Row) := Factors_Matrix (Row, J);
               end loop;
               GEM.Seg_HP.Apply (Cv, Tv, Leg_HP, HP_Split, HP_Start);
               Ss_Raw := 0.0;
               Ss_Hp := 0.0;
               for Row in 1 .. NR loop
                  Ss_Raw := Ss_Raw + Factors_Matrix (Row, J) ** 2;
                  Ss_Hp := Ss_Hp + Cv (Row) ** 2;
               end loop;
               if Ss_Hp > 1.0E-9 * Ss_Raw then
                  for Row in 1 .. NR loop
                     Factors_Matrix (Row, J) := Cv (Row);
                  end loop;
               end if;
            end loop;
         end;
      end if;

      declare
         Coefficients : constant Vector := -- MLR.
           Regression_Coefficients
             (Source => RData, Regressors => Factors_Matrix,
              Penalty => Penalty);
         K : Integer := 4;
      begin
         if Coefficients'Length = 0 then
            Singular := True;
         else
            DALEVEL := Coefficients (1);
            DAK0 := Coefficients (2);
            for I in 1 .. NM loop  -- if odd
               DALTAP (K / 2 - 1).Amplitude :=
                 Sqrt
                   (Coefficients (K - 1) * Coefficients (K - 1) +
                    Coefficients (K) * Coefficients (K));
               DALTAP (K / 2 - 1).Phase :=
                 Arctan (Coefficients (K), Coefficients (K - 1));
               K := K + 2;
            end loop;
            if Trend then
               Annual.Semi1 := Coefficients (Base + 4);
               Annual.Semi2 := Coefficients (Base + 3);
               Annual.Ann1 := Coefficients (Base + 2);
               Annual.Ann2 := Coefficients (Base + 1);
               Annual.Ann_Freq := Ann_Freq;
               Secular_Trend := Coefficients (Base + 5); --!!!
               Accel := (if Accel_On then Coefficients (Base + 6) else 0.0);
            else
               Secular_Trend := 0.0;
               Accel := 0.0;
            end if;
            Aero := (if Aero_On then Coefficients (Aero_Col) else 0.0);
            if CW_On then
               Annual.CW1 := Coefficients (CW_Col + 1);
               Annual.CW2 := Coefficients (CW_Col);
               Annual.CW_Freq := CW_Freq;
            end if;
            if TS_On then
               Annual.TS1 := Coefficients (TS_Col + 1);
               Annual.TS2 := Coefficients (TS_Col);
               Annual.TS_Freq := TS_Freq;
            end if;
            Singular := False;
         end if;
      end;
   end Regression_Factors;

   procedure Put
     (Value : in Long_Float; Text : in String := "";
      New_Line : in Boolean := False)
   is
   begin
      Ada.Long_Float_Text_IO.Put (Value, Fore => 4, Aft => 11, Exp => 0);
      Text_IO.Put (Text);
      if New_Line then
         Text_IO.New_Line;
      end if;
   end Put;

   function Filter9Point (Raw : in Data_Pairs) return Data_Pairs is
      Res : Data_Pairs := Raw;
   begin
      for I in Raw'First + 1 .. Raw'Last - 1 loop -- 4
         Res (I).Value :=
           0.25 * (+Raw (I - 1).Value) + 0.5 * (+Raw (I).Value) +
           0.25 * (+Raw (I + 1).Value);
      end loop;
      return Res;
   end Filter9Point;

begin
   Load_Aero;
end GEM.LTE.Primitives;
