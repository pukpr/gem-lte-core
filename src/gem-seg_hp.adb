package body GEM.Seg_HP is
   procedure Apply (X : in out Vec; T : in Vec; K_Signed : in Integer; Split : in Long_Float;
                    Start : in Long_Float := Long_Float'First) is
      function Seg (V : Long_Float) return Integer is
        (if V < Start then 0 elsif V < Split then 1 else 2);
      K   : constant Positive := Integer'Max (1, abs K_Signed);
      Low : constant Boolean := K_Signed < 0;
      H   : constant Natural := K / 2;
      Src : constant Vec := X;
      S0  : Positive := X'First;
   begin
      while S0 <= X'Last loop
         declare
            Side : constant Integer := Seg (T (S0));
            S1   : Positive := S0;
         begin
            while S1 < X'Last and then Seg (T (S1 + 1)) = Side loop
               S1 := S1 + 1;
            end loop;
            for I in S0 .. S1 loop
               if Side = 0 then
                  X (I) := 0.0;   -- pre-IDATE transient: no high-pass, out of the fit
               else
               declare
                  Sum : Long_Float := 0.0;
               begin
                  for J in I - H .. I - H + K - 1 loop
                     Sum := Sum + Src (Integer'Max (S0, Integer'Min (S1, J)));
                  end loop;
                  X (I) := (if Low then Sum / Long_Float (K) else Src (I) - Sum / Long_Float (K));
               end;
               end if;
            end loop;
            S0 := S1 + 1;
         end;
      end loop;
   end Apply;
end GEM.Seg_HP;
