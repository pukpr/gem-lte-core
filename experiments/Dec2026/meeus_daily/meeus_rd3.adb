--  Raw Meeus ch. 47 ephemeris at t and t -/+ 1/12 yr (the MEEUS series' stencil points) on a daily grid, so the
--  MEEUS_MAIN formula can be rebuilt and taken apart term by term in Python (decompose_meeus_main.py).
--  Output (stdout CSV): t, K(t-1/12), K(t), K(t+1/12), dec(t-1/12), dec(t), dec(t+1/12);  K = dist_km / 400000.
--  Usage: ./meeus_rd3 [start_year end_year]   (default 1962 2019.1)
with Ada.Text_IO, Ada.Command_Line;
with GEM.Zonal;
procedure Meeus_RD3 is
   Y0 : constant Long_Float :=
     (if Ada.Command_Line.Argument_Count >= 2 then Long_Float'Value (Ada.Command_Line.Argument (1)) else 1962.0);
   Y1 : constant Long_Float :=
     (if Ada.Command_Line.Argument_Count >= 2 then Long_Float'Value (Ada.Command_Line.Argument (2)) else 2019.1);
   Dt : constant Long_Float := 1.0 / 365.25;
   N  : constant Integer := Integer ((Y1 - Y0) / Dt);
   K, D : array (-1 .. 1) of Long_Float;
   T : Long_Float;
begin
   for I in 1 .. N loop
      T := Y0 + Long_Float (I - 1) * Dt;
      for S in -1 .. 1 loop
         GEM.Zonal.Lunar_RD (2451544.5 + (T + Long_Float (S) / 12.0 - 2000.0) * 365.25, K (S), D (S));
         K (S) := K (S) / 400_000.0;
      end loop;
      Ada.Text_IO.Put_Line (T'Img & "," & K (-1)'Img & "," & K (0)'Img & "," & K (1)'Img & ","
                            & D (-1)'Img & "," & D (0)'Img & "," & D (1)'Img);
   end loop;
end Meeus_RD3;
