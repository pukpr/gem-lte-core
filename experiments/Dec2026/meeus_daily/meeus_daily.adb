--  Daily MEEUS tidal forcing BEFORE the annual impulse (and before any integration / LTE).
--  Calls the same GEM.Zonal series the fits use (default Meeus constants, as in enso_meeus_r3/BM_N34_*),
--  on a daily grid, plus the raw ephemeris (lunar distance, declination) for a pure-gravity reference.
--  Output (stdout CSV): t_year, meeus_main, meeus_r3, dist_km, dec_rad, meeus_main_mstencil, meeus_r3_mstencil
--  The *_mstencil columns keep the series' 3-point stencils one MONTH apart, as in the monthly fits (the stencil
--  weights, e.g. B15..B17 = +187/-276/+158 on lunar distance, were tuned for that spacing): the series is evaluated
--  on 31 monthly grids offset by 0..30 days and interleaved, so every day gets the monthly-model value.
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
   NM : constant Integer := Integer ((Y1 - Y0) * 12.0) - 2;
   MS_Main, MS_R3 : LF_Vec (1 .. N) := (others => 0.0);
begin
   --  month-spaced stencil: grid d gives T = Y0 + d*Dt + j/12; day index of that sample = round((j/12)/Dt) + d
   for D in 0 .. 30 loop
      declare
         TM : LF_Vec (1 .. NM);
      begin
         for J in TM'Range loop
            TM (J) := Y0 + Long_Float (D) * Dt + Long_Float (J - 1) / 12.0;
         end loop;
         declare
            FM : constant LF_Vec := Meeus_Main_Series (TM);
            FR : constant LF_Vec := Meeus_R3_Series (TM);
            K  : Integer;
         begin
            for J in TM'Range loop
               K := 1 + Integer ((TM (J) - Y0) / Dt);
               if K in MS_Main'Range then
                  MS_Main (K) := FM (J);
                  MS_R3 (K) := FR (J);
               end if;
            end loop;
         end;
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
