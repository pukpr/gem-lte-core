--  Daily MEEUS tidal forcing BEFORE the annual impulse (and before any integration / LTE).
--  Calls the same GEM.Zonal series the fits use (default Meeus constants, as in enso_meeus_r3/BM_N34_*),
--  on a daily grid, plus the raw ephemeris (lunar distance, declination) for a pure-gravity reference.
--  Output (stdout CSV): t_year, meeus_main, meeus_r3, dist_km, dec_rad, meeus_main_mstencil, meeus_r3_mstencil
--  The *_mstencil columns keep the series' 3-point stencils one MONTH apart, as in the monthly fits (the stencil
--  weights, e.g. B15..B17 = +187/-276/+158 on lunar distance, were tuned for that spacing): the series is evaluated
--  for each day with its own 1-point call (neighbours at t -/+ 1/12 yr), so every day gets the monthly-model value.
--  The plain columns evaluate the same formula with a 1-day stencil (a different filter).
--  Usage: ./meeus_daily [start_year end_year]   (default 1880 2026)
with Ada.Text_IO, Ada.Command_Line;
with GEM.Zonal;
procedure Meeus_Daily is
   use GEM.Zonal;
   Y0 : constant Long_Float :=
     (if Ada.Command_Line.Argument_Count >= 2 then Long_Float'Value (Ada.Command_Line.Argument (1)) else 1880.0);
   Y1 : constant Long_Float :=
     (if Ada.Command_Line.Argument_Count >= 2 then Long_Float'Value (Ada.Command_Line.Argument (2)) else 2026.0);
   Dt : constant Long_Float := 1.0 / 365.25;
   N  : constant Integer := Integer ((Y1 - Y0) / Dt);
   T  : LF_Vec (1 .. N);
   MS_Main, MS_R3 : LF_Vec (1 .. N) := (others => 0.0);
begin
   --  month-spaced stencil, exact for every day: a 1-point call makes Ensure_RD_Cache place the stencil
   --  neighbours at t -/+ 1/12 yr (its default Dt for a single sample), i.e. exactly the monthly fits' spacing,
   --  evaluated at the day's own time (no interleaving, no rounding of sample times, no gaps).
   for I in 1 .. N loop
      declare
         T1 : constant LF_Vec (1 .. 1) := (1 => Y0 + Long_Float (I - 1) * Dt);
         FM : constant LF_Vec := Meeus_Main_Series (T1);
         FR : constant LF_Vec := Meeus_R3_Series (T1);
      begin
         MS_Main (I) := FM (1);
         MS_R3 (I) := FR (1);
      end;
   end loop;
   for I in T'Range loop
      T (I) := Y0 + Long_Float (I - 1) * Dt;
   end loop;
   declare
      Main : constant LF_Vec := Meeus_Main_Series (T);
      R3   : constant LF_Vec := Meeus_R3_Series (T);
      Dist, Dec : Long_Float;
   begin
      for I in T'Range loop
         Lunar_RD (2451544.5 + (T (I) - 2000.0) * 365.25, Dist, Dec);
         Ada.Text_IO.Put_Line (T (I)'Img & "," & Main (I)'Img & "," & R3 (I)'Img & "," & Dist'Img & "," & Dec'Img
                               & "," & MS_Main (I)'Img & "," & MS_R3 (I)'Img);
      end loop;
   end;
end Meeus_Daily;
