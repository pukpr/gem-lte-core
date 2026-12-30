with Ada.Calendar;
with Ada.Directories;
with Ada.Long_Float_Text_IO;
with Ada.Numerics;
with Ada.Numerics.Generic_Real_Arrays;
with Ada.Numerics.Long_Elementary_Functions;
with Ada.Numerics.Float_Random;
with Ada.Strings.Fixed;
with Ada.Text_IO;
with Ada.Unchecked_Deallocation;
with System.Task_Info;
with GEM.Tidal_Poly;
with GEM.Zonal;
with GEM.Seg_HP;

package body GEM.LTE.Primitives.Refine is

   package RA is new Ada.Numerics.Generic_Real_Arrays (Real => Long_Float);
   use RA;
   use Ada.Numerics.Long_Elementary_Functions;
   use type Ada.Calendar.Time;
   use type Shared.Leg_Own_Set;

   Pi : constant Long_Float := Ada.Numerics.Pi;
   Two_Pi : constant Long_Float := 2.0 * Pi;
   Min_LT : constant Long_Float := 0.01;

   --  REFINE_LT_TIE (env, default empty): windings held at an exact multiple of another winding, as a comma list
   --  of J:N or J:N:B, meaning ltep (J) = N * ltep (B), B default 1. A tied winding is no free parameter: per-leg
   --  Block B leaves it out and recomputes it from its base after every move.  Example: "2:2,3:3" with
   --  ltep = [k1, 2k1, 3k1, k_last] keeps the 2nd and 3rd windings exact harmonics of the fundamental.
   function LT_Tie (J : Integer; Base : out Integer) return Long_Float is
      Spec : constant String := GEM.Getenv ("REFINE_LT_TIE", "");
      First : Integer := Spec'First;
   begin
      Base := 0;
      while First <= Spec'Last loop
         declare
            Last : Integer := Ada.Strings.Fixed.Index (Spec (First .. Spec'Last), ",");
         begin
            if Last = 0 then
               Last := Spec'Last + 1;
            end if;
            declare
               Item : constant String := Ada.Strings.Fixed.Trim (Spec (First .. Last - 1), Ada.Strings.Both);
               C1 : constant Natural := Ada.Strings.Fixed.Index (Item, ":");
            begin
               if C1 > 0 and then Integer'Value (Item (Item'First .. C1 - 1)) = J then
                  declare
                     C2 : constant Natural := Ada.Strings.Fixed.Index (Item (C1 + 1 .. Item'Last), ":");
                  begin
                     if C2 > 0 then
                        Base := Integer'Value (Item (C2 + 1 .. Item'Last));
                        return Long_Float'Value (Item (C1 + 1 .. C2 - 1));
                     else
                        Base := 1;
                        return Long_Float'Value (Item (C1 + 1 .. Item'Last));
                     end if;
                  end;
               end if;
            end;
            First := Last + 1;
         end;
      end loop;
      return 0.0;
   end LT_Tie;

   function Fmt (X : Long_Float; Aft : Natural := 4) return String is
      Buf : String (1 .. 32);
   begin
      Ada.Long_Float_Text_IO.Put (Buf, X, Aft => Aft, Exp => 0);
      return Ada.Strings.Fixed.Trim (Buf, Ada.Strings.Both);
   end Fmt;

   function Upper (S : String) return String is
      R : String := S;
   begin
      for I in R'Range loop
         if R (I) in 'a' .. 'z' then
            R (I) := Character'Val (Character'Pos (R (I)) - 32);
         end if;
      end loop;
      return R;
   end Upper;

   function Leg_P_Mode return Shared.Leg_Own_Set is
      V : constant String := Upper (GEM.Getenv ("LEG_P", "NONE"));
   begin
      if V = "PARAMS" then
         return Shared.Own_Params;
      elsif V = "BESSEL" then
         return Shared.Own_Bessel;
      else
         return (if GEM.Getenv ("LEG_BESSEL", False)
                 then Shared.Own_Bessel else Shared.Own_None);
      end if;
   end Leg_P_Mode;

   --  Convert LPAP (Amp, Phase) <-> linear vector Theta (2*NLP):
   --    Theta(2*J-1) = Amp * Cos(Phase),  Theta(2*J) = Amp * Sin(Phase)
   procedure LPAP_To_Theta
     (AP : in Long_Periods_Amp_Phase; Th : out Real_Vector)
   is
      K : Integer := 0;
   begin
      for J in AP'Range loop
         K := K + 1;
         Th (2 * K - 1) := AP (J).Amplitude * Cos (AP (J).Phase);
         Th (2 * K)     := AP (J).Amplitude * Sin (AP (J).Phase);
      end loop;
   end LPAP_To_Theta;

   procedure Theta_To_LPAP
     (Th : in Real_Vector; AP : in out Long_Periods_Amp_Phase)
   is
      K : Integer := 0;
      C, S : Long_Float;
   begin
      for J in AP'Range loop
         K := K + 1;
         C := Th (2 * K - 1);
         S := Th (2 * K);
         AP (J).Amplitude := Sqrt (C * C + S * S);
         if AP (J).Amplitude > 0.0 then
            AP (J).Phase := Arctan (S, C);
         else
            AP (J).Phase := 0.0;
         end if;
      end loop;
   end Theta_To_LPAP;

   --  Compute pre-Bessel forcing F(t) for a given leg parameter set D_Leg
   --  and LPAP constituents, matching GEM.LTE.Primitives.Solution.Calc_Forcing.
   function Calc_Pre_Bessel
     (Template     : in Data_Pairs;
      LP           : in Long_Periods;
      Constituents : in Long_Periods_Amp_Phase;
      B            : in Shared.Param_B;
      Init_Val     : in Long_Float;
      Strict_IDate : in Boolean;
      IDate        : in Long_Float;
      SPY          : in Long_Float;
      Impulse_Only  : in Boolean;
      Imp_Mod12     : in Boolean;
      Impulse_Exact : in Boolean := False;
      Use_LagC      : in Boolean := True) return Real_Vector
   is
      SPY_Int : constant Integer := Integer (SPY);

      Sin_Power : constant Integer := GEM.Getenv ("SINPOW", 0);
      Symmetric : constant Integer := GEM.Getenv ("SYM", 0);
      Revert_to_Mean : constant Long_Float := GEM.Getenv ("R2M", 0.0);

      function Impulse_Delta (Time : Long_Float) return Long_Float is
         Trunc : constant Integer :=
           Integer ((Time - Long_Float'Floor (Time)) * SPY);
         DPos  : constant Integer :=
           (if Imp_Mod12
            then Integer (abs B.DelB * SPY) mod SPY_Int
            else Integer (abs B.DelB * SPY));
      begin
         if Sin_Power = 2 then
            if Trunc = DPos then
               if Integer (Time) mod 2 = 0 then
                  return B.DelA;
               elsif Symmetric = 0 then
                  return B.Asym;
               else
                  return -B.DelA;
               end if;
            else
               return 0.0;
            end if;
         end if;
         if Trunc = DPos then
            return B.DelA;
         elsif Trunc = (DPos + SPY_Int / 2) mod SPY_Int then
            return B.Asym;
         else
            return 0.0;
         end if;
      end Impulse_Delta;

      function Impulse_Smear (Time : Long_Float) return Long_Float is
         Trunc : constant Integer :=
           Integer ((Time - Long_Float'Floor (Time)) * SPY);
         DPos  : constant Integer :=
           (if Imp_Mod12
            then Integer (abs B.DelB * SPY) mod SPY_Int
            else Integer (abs B.DelB * SPY));
         DPos2 : constant Integer := (DPos + SPY_Int / 2) mod SPY_Int;
      begin
         if Trunc = DPos2 - 1 then
            return (if B.DelA < 0.0 then -B.DelA else 0.0);
         elsif Trunc = DPos2 then
            return B.Asym;
         elsif Trunc = DPos2 + 1 then
            return (if B.DelA > 0.0 then B.DelA else 0.0);
         else
            return 0.0;
         end if;
      end Impulse_Smear;

      Impulse_Sin_Pow : constant Long_Float := GEM.Getenv ("IMPULSE_SIN_POW", 0.0);
      Impulse_Freq    : constant Long_Float := GEM.Getenv ("IMPULSE_FREQ", 1.0);
      CW_Gate_Alpha   : constant Long_Float := GEM.Getenv ("CW_GATE_ALPHA", 0.0);
      CW_Gate_Freq    : constant Long_Float := GEM.Getenv ("CW_GATE_FREQ", 0.84398316);
      CW_Gate_Phase   : constant Long_Float := GEM.Getenv ("CW_GATE_PHASE", 0.0);

      function Impulse_Eval (T_Eval : Long_Float) return Long_Float is
         S : Long_Float;
      begin
         if Impulse_Sin_Pow > 0.0 then
            S := abs Sin (Ada.Numerics.Pi * (T_Eval - B.DelB));
            if S <= 1.0E-12 then
               return 0.0;
            end if;
            return B.Asym * (S ** Impulse_Sin_Pow);
         elsif Impulse_Only then
            return Impulse_Delta (T_Eval);
         else
            return Impulse_Smear (T_Eval);
         end if;
      end Impulse_Eval;

      function Impulse_Base (Time : Long_Float) return Long_Float is
         T_Shifted : constant Long_Float :=
           (if Impulse_Freq = 1.0 then Time else 1950.0 + Impulse_Freq * (Time - 1950.0));
         Base : constant Long_Float := Impulse_Eval (T_Shifted);
      begin
         if CW_Gate_Alpha = 0.0 then
            return Base;
         else
            return (1.0 - CW_Gate_Alpha) * Base
              + CW_Gate_Alpha * Impulse_Eval (CW_Gate_Freq * (Time - CW_Gate_Phase));
         end if;
      end Impulse_Base;

      function Impulse (Time : Long_Float) return Long_Float is
      begin
         if B.delC = 0.0 then
            return Impulse_Base (Time);
         else
            return Impulse_Base (Time)
              - abs B.delC
                * Impulse_Base (Time - Long_Float'Copy_Sign (0.25, B.delC));
         end if;
      end Impulse;

      function Impulse_Amplify is new Amplify (Impulse => Impulse);

      function Exact_Template (T : Data_Pairs) return Data_Pairs is
      begin
         if not Impulse_Exact or else not Impulse_Only then
            return T;
         end if;
         declare
            R : Data_Pairs := T;
            Tau : constant Long_Float :=
              abs B.DelB - Long_Float'Floor (abs B.DelB);
            F, D1, D2 : Long_Float;
         begin
            for I in T'Range loop
               if Impulse (T (I).Date) /= 0.0 then
                  F := T (I).Date - Long_Float'Floor (T (I).Date);
                  D1 := Tau - F;
                  D1 := D1 - Long_Float'Rounding (D1);
                  D2 := Tau + 0.5 - F;
                  D2 := D2 - Long_Float'Rounding (D2);
                  if B.delC /= 0.0 then
                     D1 := (if abs D1 <= abs D2 then D1 else D2);
                     D2 := Tau + 0.25 - F;
                     D2 := D2 - Long_Float'Rounding (D2 * 2.0) / 2.0;
                  end if;
                  R (I).Date := T (I).Date + (if abs D1 <= abs D2 then D1 else D2);
               end if;
            end loop;
            return R;
         end;
      end Exact_Template;

      procedure Restore_Dates (T : in out Data_Pairs; Orig : in Data_Pairs) is
      begin
         if not Impulse_Exact or else not Impulse_Only then
            return;
         end if;
         for I in T'Range loop
            T (I).Date := Orig (I).Date;
         end loop;
      end Restore_Dates;

      Step_Scale : constant Long_Float := 12.0 / SPY;

      function Shape (Raw : Data_Pairs) return Data_Pairs is
      begin
         if B.mB = 0.0 then
            return Raw;
         end if;
         declare
            B_Abs : constant Long_Float := Long_Float'Min (abs B.mB, 0.9999);
            R2 : constant Long_Float :=
              (if SPY_Int = 12 then B_Abs else B_Abs ** Step_Scale);
            G  : Data_Pairs := Raw;
         begin
            G (G'First).Value := (1.0 - R2) * Raw (Raw'First).Value;
            for I in G'First + 1 .. G'Last loop
               G (I).Value := (1.0 - R2) * Raw (I).Value + R2 * G (I - 1).Value;
            end loop;
            return G;
         end;
      end Shape;

      Der   : constant Long_Float := 1.0 - B.mA * Step_Scale;
      Lag_C : constant Long_Float := (if Use_LagC then B.mP * Step_Scale else 0.0);
      Out_F : Real_Vector (1 .. Template'Length);
   begin
      if Strict_IDate then
         declare
            Ext : constant Data_Pairs :=
              Extend_Backward (Template, IDate, SPY);
            Tide : Data_Pairs :=
              Tide_Sum
                (Template => Exact_Template (Ext), Constituents => Constituents, Periods => LP,
                 Ref_Time => 0.0, Scaling => 0.0,
                 Year_Len => Year_Length (B.Year), Integ => B.shiftT,
                 Lod => 0.0, Rho => B.rho, ZTau => B.ztau, ZDist => B.zdist,
                 ZTilt => B.ztilt, SsaA => B.ssaA, SsaP => B.ssaP);
         begin
            Restore_Dates (Tide, Ext);
            declare
               Imp : constant Data_Pairs :=
                 Impulse_Amplify
                   (Raw => Tide, Offset => 0.0, Ramp => 0.0,
                    Start => Ext (Ext'First).Date,
                    Bg_Add => (if Use_LagC and then B.besK = 0.0
                                 and then B.ImpA = 0.0 and then B.ImpB = 0.0
                               then B.bg else 0.0));
               Ext_F : constant Data_Pairs :=
                 IIR (Raw => Shape (Imp), lagA => Der, lagC => Lag_C,
                      iA => Init_Val, Start => IDate - 0.1 / SPY,
                      lagB => Revert_to_Mean * B.mA, iC => B.ImpC);
            begin
               for I in Template'Range loop
                  Out_F (I - Template'First + 1) := Ext_F (I).Value;
               end loop;
            end;
         end;
      else
         declare
            Tide : Data_Pairs :=
              Tide_Sum
                (Template => Exact_Template (Template), Constituents => Constituents,
                 Periods => LP, Ref_Time => 0.0, Scaling => 0.0,
                 Year_Len => Year_Length (B.Year), Integ => B.shiftT,
                 Lod => 0.0, Rho => B.rho, ZTau => B.ztau, ZDist => B.zdist,
                 ZTilt => B.ztilt, SsaA => B.ssaA, SsaP => B.ssaP);
         begin
            Restore_Dates (Tide, Template);
            declare
               Imp : constant Data_Pairs :=
                 Impulse_Amplify
                   (Raw => Tide, Offset => 0.0, Ramp => 0.0,
                    Start => Template (Template'First).Date,
                    Bg_Add => (if Use_LagC and then B.besK = 0.0
                                 and then B.ImpA = 0.0 and then B.ImpB = 0.0
                               then B.bg else 0.0));
               F_Res : constant Data_Pairs :=
                 IIR (Raw => Shape (Imp), lagA => Der, lagC => Lag_C,
                      iA => Init_Val, Start => IDate,
                      lagB => Revert_to_Mean * B.mA, iC => B.ImpC);
            begin
               for I in Template'Range loop
                  Out_F (I - Template'First + 1) := F_Res (I).Value;
               end loop;
            end;
         end;
      end if;
      return Out_F;
   end Calc_Pre_Bessel;

   --  3-point binomial filter matching GEM.LTE.Primitives.Filter9Point exactly
   procedure Apply_F9 (V : in out Real_Vector; N_Pass : in Integer) is
      N : constant Integer := V'Length;
      Tmp : Real_Vector (1 .. N);
   begin
      if N_Pass <= 0 or else N < 3 then
         return;
      end if;
      for Pass in 1 .. N_Pass loop
         Tmp := V;
         for I in 2 .. N - 1 loop
            V (I) := 0.25 * Tmp (I - 1) + 0.5 * Tmp (I) + 0.25 * Tmp (I + 1);
         end loop;
      end loop;
   end Apply_F9;

   --  Exact 9-point filter using Primitives.Filter9Point on a Data_Pairs buffer
   procedure Apply_F9_Exact
     (Dates : in Real_Vector; V : in out Real_Vector; N_Pass : in Integer)
   is
      N : constant Integer := V'Length;
      DP : Data_Pairs (1 .. N);
   begin
      if N_Pass <= 0 then
         return;
      end if;
      for I in 1 .. N loop
         DP (I) := (Date => Dates (I), Value => V (I));
      end loop;
      for Pass in 1 .. N_Pass loop
         DP := Filter9Point (DP);
      end loop;
      for I in 1 .. N loop
         V (I) := DP (I).Value;
      end loop;
   end Apply_F9_Exact;

   function Pearson_CC
     (Y, D : in Real_Vector; Mask : in Real_Vector) return Long_Float
   is
      Cnt : Long_Float := 0.0;
      Sy, Sd, My, Md, Vyy, Vdd, Vyd : Long_Float := 0.0;
   begin
      for I in Y'Range loop
         if Mask (I) > 0.5 then
            Cnt := Cnt + 1.0;
            Sy := Sy + Y (I);
            Sd := Sd + D (I);
         end if;
      end loop;
      if Cnt < 3.0 then
         return 0.0;
      end if;
      My := Sy / Cnt;
      Md := Sd / Cnt;
      for I in Y'Range loop
         if Mask (I) > 0.5 then
            declare
               Dy : constant Long_Float := Y (I) - My;
               Dd : constant Long_Float := D (I) - Md;
            begin
               Vyy := Vyy + Dy * Dy;
               Vdd := Vdd + Dd * Dd;
               Vyd := Vyd + Dy * Dd;
            end;
         end if;
      end loop;
      if Vyy <= 1.0e-24 or else Vdd <= 1.0e-24 then
         return 0.0;
      end if;
      return Vyd / Sqrt (Vyy * Vdd);
   end Pearson_CC;

   --  Solve (A^T A + ridge*I) x = A^T b using RA.Solve with fallback
   function Solve_Normal
     (G : in Real_Matrix; Rhs : in Real_Vector; Ridge : in Long_Float := 1.0e-10)
      return Real_Vector
   is
      N : constant Integer := Rhs'Length;
      A : Real_Matrix := G;
      Eps : Long_Float := Ridge;
   begin
      for Attempt in 1 .. 6 loop
         for I in 1 .. N loop
            A (I, I) := G (I, I) + Eps;
         end loop;
         begin
            return Solve (A, Rhs);
         exception
            when others =>
               Eps := Eps * 100.0;
         end;
      end loop;
      return (1 .. N => 0.0);
   end Solve_Normal;

   procedure Run (D : in out Shared.Param_S) is
      T_Start : constant Ada.Calendar.Time := Ada.Calendar.Clock;
      NLP : constant Integer := D.NLP;
      NP  : constant Integer := 2 * NLP;
      NLT : constant Integer := D.NLT;

      --  Configuration
      N_Legs_Raw : constant Integer := GEM.Getenv ("LEGS", 0);
      N_Legs     : constant Positive :=
        (if N_Legs_Raw >= 2 then N_Legs_Raw else 1);
      Multi_Leg  : constant Boolean := N_Legs_Raw >= 2;
      Leg_P      : constant Shared.Leg_Own_Set := Leg_P_Mode;
      Has_Bessel : constant Boolean :=
        Multi_Leg and then (Leg_P = Shared.Own_Bessel or else Leg_P = Shared.Own_Params);
      --  BESK_TIE=TRUE: the Bessel wavenumber is ltep (NM) itself (pre-2026-11-17 behaviour),
      --  so perturbing ltep in the finite-difference Jacobian also moves the Bessel term.
      --  besk is not a free parameter then, and for NM=1 the bg scale on K_eff is dropped.
      Besk_Tie   : constant Boolean := GEM.Getenv ("BESK_TIE", False);
      --  REFINE_FREEZE_MANIFOLD=TRUE: skip the shared-manifold blocks (Block_A_GN on LPAP,
      --  Block_M_Meeus) in the refine rounds, so only per-leg Block B (ltep, IR, Bessel imp)
      --  is fitted. For projecting a fixed manifold onto new series (e.g. Kaplan quads).
      --  Combine with REFINE_HOMOTOPY=FALSE and REFINE_HARM_SCREEN=FALSE.
      Freeze_Manifold : constant Boolean := GEM.Getenv ("REFINE_FREEZE_MANIFOLD", False);

      Lam          : constant Long_Float := GEM.Getenv ("REFINE_LAM", 1.0);
      Do_Homotopy  : constant Boolean    := GEM.Getenv ("REFINE_HOMOTOPY", False);
      Do_Pareto    : constant Boolean    :=
        GEM.Getenv ("REFINE_PARETO", False) or else GEM.Getenv ("PARETO", False);
      H_Lam_Raw    : constant Long_Float := GEM.Getenv ("REFINE_HOMOTOPY_LAM", -1.0);
      H_Lam        : constant Long_Float :=
        (if H_Lam_Raw >= 0.0 then H_Lam_Raw else Lam);
      Rounds       : constant Positive   := GEM.Getenv ("REFINE_ROUNDS", 4);
      Iters        : constant Positive   := GEM.Getenv ("REFINE_ITERS", 8);
      Init_Step    : constant Long_Float := GEM.Getenv ("REFINE_STEP", 0.3);
      Do_Per_Leg   : constant Boolean    := GEM.Getenv ("REFINE_PER_LEG", True);
      Leg_Dyn      : constant Boolean    := GEM.Getenv ("REFINE_LEG_DYN", False);
      Meeus_Search : constant Long_Float := GEM.Getenv ("REFINE_MEEUS_SEARCH", 0.0);
      Meeus_Fix_S  : constant String     := "," & GEM.Getenv ("REFINE_MEEUS_FIX", "") & ",";

      --  REFINE_MEEUS_FIX: comma list of 1-based meeus_c indices held at their loaded values by the Meeus refit
      --  (Block_M) and search (Block_S), e.g. pruned terms set to 0 in lt.exe.p
      function Meeus_Fixed (I : Positive) return Boolean is
        (Ada.Strings.Fixed.Index
           (Meeus_Fix_S, "," & Ada.Strings.Fixed.Trim (Integer'Image (I), Ada.Strings.Both) & ",") > 0);
      Leg_Dyn_Lam  : constant Long_Float := GEM.Getenv ("REFINE_LEG_DYN_LAM", 0.01);
      Init_LStep   : constant Long_Float := GEM.Getenv ("REFINE_LEG_STEP", 0.05);
      Leg_Lam      : constant Long_Float := GEM.Getenv ("REFINE_LEG_LAM", 1.0e-4);
      Do_Harm      : constant Boolean    := GEM.Getenv ("REFINE_HARM_SCREEN", True);
      Max_Swaps    : constant Natural    := GEM.Getenv ("REFINE_HARM_MAX_SWAPS", 3);
      Min_Gain     : constant Long_Float := GEM.Getenv ("REFINE_HARM_MIN_GAIN", 1.0e-4);
      Do_Apply     : constant Boolean    := GEM.Getenv ("REFINE_APPLY", True);
      Anchor_Seed  : constant Boolean    := GEM.Getenv ("REFINE_ANCHOR_SEED", False);
      Mathieu_Ann  : constant Boolean    := GEM.Getenv ("MATHIEU_ANN", False);
      Tune_AnnF    : constant Boolean    := GEM.Getenv ("REFINE_ANNF", False);
      Do_Meeus     : constant Boolean    :=
        GEM.Getenv ("REFINE_MEEUS", False) and then GEM.Zonal.Meeus_Param_Count > 0;
      Meeus_Lam    : constant Long_Float := GEM.Getenv ("REFINE_MEEUS_LAM", 1.0e-2);
      Meeus_Step   : constant Long_Float := GEM.Getenv ("REFINE_MEEUS_STEP", 0.15);
      Tidal_Mask   : constant String     := GEM.Getenv ("REFINE_TIDAL_MASK", "ALL");
      --  TIDES=MEEUS_*: lpap does not enter the forcing, so Block A (lpap) has zero gradient; skip it.
      Lpap_Inert   : constant Boolean    := GEM.Zonal.Meeus_Any;

      function In_Tidal_Mask (J : Integer) return Boolean is
      begin
         if GEM.Tidal_Poly.On then
            return J <= GEM.Tidal_Poly.Active_Count;
         elsif Tidal_Mask = "Z18" then
            return J = 4 or else J = 5 or else J = 6 or else J = 7
              or else J = 11 or else J = 20 or else J = 21
              or else J = 33 or else J = 42;
         elsif Tidal_Mask = "Z20" then
            return J = 4 or else J = 5 or else J = 6 or else J = 7
              or else J = 11 or else J = 20 or else J = 21
              or else J = 33 or else J = 34 or else J = 42;
         elsif Tidal_Mask = "Z30" then
            return J = 1 or else J = 2 or else J = 4 or else J = 5
              or else J = 6 or else J = 7 or else J = 11 or else J = 13
              or else J = 16 or else J = 20 or else J = 21 or else J = 25
              or else J = 33 or else J = 34 or else J = 42;
         elsif Tidal_Mask = "F30" then
            return J = 4 or else J = 5 or else J = 6 or else J = 7
              or else J = 11 or else J = 20 or else J = 21
              or else J = 33 or else J = 42
              or else J = 44 or else J = 45 or else J = 49
              or else J = 50 or else J = 51 or else J = 52;
         elsif Tidal_Mask = "F32" then
            return J = 4 or else J = 5 or else J = 6 or else J = 7
              or else J = 11 or else J = 20 or else J = 21
              or else J = 33 or else J = 34 or else J = 42
              or else J = 44 or else J = 45 or else J = 49
              or else J = 50 or else J = 51 or else J = 52;
         else
            return True;
         end if;
      end In_Tidal_Mask;

      F9_N         : constant Integer    := GEM.Getenv ("F9", 0);
      Exclude_On   : constant Boolean    := GEM.Getenv ("EXCLUDE", False);
      Train_Start  : constant Long_Float := GEM.Getenv ("TRAIN_START", 0.0);
      Train_End    : constant Long_Float := GEM.Getenv ("TRAIN_END", 9999.0);
      Strict_IDate : constant Boolean    := GEM.Getenv ("STRICT_IDATE", False);
      IDate        : constant Long_Float := GEM.Getenv ("IDATE", 1880.0);
      SPY          : constant Long_Float := GEM.Getenv ("SAMPLING", 12.0);
      Impulse_Only  : constant Boolean    := GEM.Getenv ("IMPULSE", True);
      Imp_Mod12     : constant Boolean    := GEM.Getenv ("IMPULSE_MOD12", False);
      Impulse_Exact : constant Boolean    := GEM.Getenv ("IMPULSE_EXACT", False);
      IR_Side       : constant Integer    := GEM.Getenv ("IR_SIDE", 0);
      IR_Base       : constant Integer    := GEM.Getenv ("IR_BASE", 121);
      Uncompensated : constant Boolean    := GEM.Getenv ("UNCOMPENSATED", False);
      WRidge        : constant Long_Float := GEM.Getenv ("WRIDGE", 0.0);
      WRidge_K      : constant Long_Float := GEM.Getenv ("WRIDGE_K", 1.0);
      WRidge_P      : constant Long_Float := GEM.Getenv ("WRIDGE_P", 2.0);
      Trend_On      : constant Boolean    := GEM.Getenv ("TREND", True);
      Accel_On      : constant Boolean    := GEM.Getenv ("ACCEL", True);
      Max_H         : constant Integer    := GEM.Getenv ("MAXH", 30);
      IR_Lag_Env    : constant Integer    := GEM.Getenv ("IR_LAG", 0);
      NM_Cfg        : constant Integer    := GEM.Getenv ("NM", 3);

      --  Count NH from response file's NH list (e.g. "1 1 1 1 1 1 1"; "" or "0" => 0)
      function Count_NH_Str (S : String) return Integer is
         C : Integer := 0;
         In_Tok : Boolean := False;
         All_Zero : Boolean := True;
      begin
         for Ch of S loop
            if Ch = ' ' or else Ch = ASCII.HT or else Ch = '"' then
               In_Tok := False;
            else
               if Ch /= '0' then
                  All_Zero := False;
               end if;
               if not In_Tok then
                  In_Tok := True;
                  C := C + 1;
               end if;
            end if;
         end loop;
         if C = 0 or else All_Zero then
            return 0;
         end if;
         return Integer'Min (C, Shared.Max_Harmonics);
      end Count_NH_Str;

      NH_Cfg : constant Integer := Count_NH_Str (GEM.Getenv ("NH", "1 1 1 1 1"));

      --  Per-leg workspace
      type Vec_Acc is access Real_Vector;
      type Mat_Acc is access Real_Matrix;
      procedure Free_Mat is new Ada.Unchecked_Deallocation (Real_Matrix, Mat_Acc);

      type Leg_State is record
         N       : Integer := 0;
         N_Train : Integer := 0;
         P       : access Shared.Param_S;
         T       : Vec_Acc;   -- dates (1..N)
         Data    : Vec_Acc;   -- F9-filtered climate data (1..N)
         Mask    : Vec_Acc;   -- 1.0 on training rows, 0.0 on held-out / zero
         F_Zero  : Vec_Acc;   -- homogeneous (lpap=0) response (1..N)
         F_Cur   : Vec_Acc;   -- current pre-Bessel F (1..N)
         J       : Mat_Acc;   -- (1..N, 1..NP) exact analytic pre-Bessel Jacobian
         CW_On    : Boolean := False;
         CW_Freq  : Long_Float := 0.0;
         Ann_Freq : Long_Float := 1.0;
         NM      : Integer := 3;
         NH      : Integer := 5;
         IR_Lag  : Integer := 12;
         --  LEG_DIFF L (per-leg response file, default 0 = off): the leg is fitted in the
         --  delay-difference domain -- its data file is already D_L y(t) = y(t) - y(t-L),
         --  and the basis (hence the model) is differenced the same way; IR is held at 0.
         Diff_Lag : Integer := 0;
         --  LEG_HP K (per-leg response file, default 0 = off): data hold the segment-aware
         --  high-pass of the index (GEM.Seg_HP, split at TRAIN_END); the basis gets the same.
         HP_K    : Integer := 0;
         --  LEG_WEIGHT (per-leg response file, default 1): relative weight of the leg in every
         --  multi-leg refine objective (means and Gauss-Newton residuals); see Wn.
         LW      : Long_Float := 1.0;
         SPY_K   : Long_Float := 12.0;
         Acc_Ref : Long_Float := 1880.0;
         --  Per-leg continuous state (Block B)
         ImpA, ImpB, BesK, Offs, BG, BG2, IR : Long_Float := 0.0;
         LT      : Real_Vector (1 .. 16) := (others => 0.0);
         Harm    : Ns (1 .. Shared.Max_Harmonics) := (others => 0);
      end record;

      Legs : array (1 .. N_Legs) of Leg_State;

      --  Normalized LEG_WEIGHT of a leg: LW * N_Legs / sum (LW), so the weights average 1
      --  and with all LEG_WEIGHT = 1 every objective is exactly the old unweighted one.
      function Wn (L : Leg_State) return Long_Float is
         S : Long_Float := 0.0;
      begin
         for K in 1 .. N_Legs loop S := S + Legs (K).LW; end loop;
         return (if S > 0.0 then L.LW * Long_Float (N_Legs) / S else 1.0);
      end Wn;

      --  Shared dLOD prior Gram matrix Phi_G (NP x NP) and reference Th_Ref
      Phi_G  : Real_Matrix (1 .. NP, 1 .. NP) := (others => (others => 0.0));
      Th_Ref : Real_Vector (1 .. NP) := (others => 0.0);
      Th_0   : Real_Vector (1 .. NP) := (others => 0.0);
      X_Scl  : Real_Vector (1 .. NP) := (others => 1.0e-3);
      Free_M : array (1 .. NP) of Boolean := (others => True);
      N_Free : Integer := 0;

      function DLOD_CC (Th : in Real_Vector) return Long_Float is
         P_Th  : constant Real_Vector := Phi_G * Th;
         P_Ref : constant Real_Vector := Phi_G * Th_Ref;
         Num   : constant Long_Float  := Th * P_Ref;
         D1    : constant Long_Float  := Th * P_Th;
         D2    : constant Long_Float  := Th_Ref * P_Ref;
      begin
         if D1 <= 1.0e-24 or else D2 <= 1.0e-24 then
            return 0.0;
         end if;
         return Num / Sqrt (D1 * D2);
      end DLOD_CC;

      --  Apply Bessel correction to pre-Bessel F for Leg L (shared NM=1 / NM>1 resolver)
      procedure Post_Bessel
        (L : in Leg_State; F_In : in Real_Vector; F_Out : out Real_Vector)
      is
         K_B, E2S, E2C : Long_Float;
         Arg : Long_Float;
      begin
         Resolve_Bessel_Params
           ((if Besk_Tie then L.LT (L.NM) else L.BesK), L.Offs,
            (if Besk_Tie and then L.NM = 1 then 0.0 else L.BG), L.BG2, L.NM, K_B, E2S, E2C);
         for I in F_In'Range loop
            Arg := Two_Pi * K_B * F_In (I);
            F_Out (I) :=
              F_In (I)
              + L.ImpA * Sin (Arg) + L.ImpB * Cos (Arg)
              + E2S * L.ImpA * Sin (2.0 * Arg) + E2C * L.ImpB * Cos (2.0 * Arg);
         end loop;
      end Post_Bessel;

      --  Evaluate Leg L for a given pre-Bessel F_In, optionally capping |k| <= Kmax
      procedure Eval_Leg_Single
        (L        : in Leg_State;
         F_In     : in Real_Vector;
         Model    : out Real_Vector;
         CC_Tr    : out Long_Float;
         Kmax     : in Long_Float := 1.0e9;
         Limit_NK : in Natural := 0)
      is
         N : constant Integer := L.N;
         Fp : Real_Vector (1 .. N);
         --  Active wavenumbers: LT(1..NM) + LT(NM)*Harm(1..NH)
         Ks : Real_Vector (1 .. 64);
         NK : Integer := 0;
         K_Base : constant Long_Float := L.LT (L.NM);
      begin
         Post_Bessel (L, F_In, Fp);
         for J in 1 .. L.NM loop
            if abs L.LT (J) > 0.0 and then abs L.LT (J) <= Kmax then
               NK := NK + 1;
               Ks (NK) := L.LT (J);
            end if;
         end loop;
         for J in 1 .. L.NH loop
            if L.Harm (J) /= 0 then
               declare
                  Kh : constant Long_Float := K_Base * Long_Float (L.Harm (J));
               begin
                  if abs Kh <= Kmax then
                     NK := NK + 1;
                     Ks (NK) := Kh;
                  end if;
               end;
            end if;
         end loop;
         if Limit_NK > 0 and then NK > 1 then
            --  Sort Ks(1..NK) ascending by |k| so Limit_NK keeps the slowest windings
            for I in 2 .. NK loop
               declare
                  Key : constant Long_Float := Ks (I);
                  J   : Integer := I - 1;
               begin
                  while J >= 1 and then abs Ks (J) > abs Key loop
                     Ks (J + 1) := Ks (J);
                     J := J - 1;
                  end loop;
                  Ks (J + 1) := Key;
               end;
            end loop;
            if Limit_NK < NK then
               NK := Limit_NK;
            end if;
         end if;

         --  Build design matrix X (N x NC):
         --    1, Fp, sin/cos(2pi*k*Fp), [t, (t-Acc_Ref)^2, ann1/2, sem1/2], [cw1/2]
         declare
            NC : Integer := 2 + 2 * NK;
            Col : Integer;
         begin
            if Trend_On then
               NC := NC + (if Accel_On then 6 else 5);
            end if;
            if L.CW_On then
               NC := NC + 2;
            end if;

            declare
               X   : Real_Matrix (1 .. N, 1 .. NC);
               XtX : Real_Matrix (1 .. NC, 1 .. NC) := (others => (others => 0.0));
               XtY : Real_Vector (1 .. NC) := (others => 0.0);
               Y_Tgt : Real_Vector (1 .. N);
               Beta : Real_Vector (1 .. NC);
               Lag : constant Integer := Integer'Max (1, L.IR_Lag);
               type Side_Mask is array (1 .. N) of Boolean;

               function Compute_IR_Mask (V : in Real_Vector) return Side_Mask is
                  R   : Side_Mask := (others => True);
                  Cum : array (0 .. N) of Long_Float;
                  H   : constant Integer := Integer'Max (1, IR_Base / 2);
                  A, B_Idx : Integer;
                  Mean_V : Long_Float;
               begin
                  if IR_Side = 0 or else Uncompensated then
                     return R;
                  end if;
                  Cum (0) := 0.0;
                  for I in 1 .. N loop
                     Cum (I) := Cum (I - 1) + V (I);
                  end loop;
                  for I in 1 .. N loop
                     A := Integer'Max (1, I - H);
                     B_Idx := Integer'Min (N, I + H);
                     Mean_V := (Cum (B_Idx) - Cum (A - 1)) / Long_Float (B_Idx - A + 1);
                     R (I) := (if IR_Side > 0 then V (I) > Mean_V else V (I) < Mean_V);
                  end loop;
                  return R;
               end Compute_IR_Mask;

               Mask_D : constant Side_Mask := Compute_IR_Mask (L.Data.all);
            begin
               for I in 1 .. N loop
                  if L.IR /= 0.0 and then not Uncompensated
                    and then I > Lag and then Mask_D (I - Lag)
                  then
                     Y_Tgt (I) := L.Data (I) + L.IR * L.Data (I - Lag);
                  else
                     Y_Tgt (I) := L.Data (I);
                  end if;
                  X (I, 1) := 1.0;
                  X (I, 2) := Fp (I);
                  Col := 2;
                  for J in 1 .. NK loop
                     declare
                        A : constant Long_Float := Two_Pi * Ks (J) * Fp (I);
                     begin
                        Col := Col + 1; X (I, Col) := Sin (A);
                        Col := Col + 1; X (I, Col) := Cos (A);
                     end;
                  end loop;
                  if Trend_On then
                     declare
                        Ti : constant Long_Float := L.T (I);
                        Dt : constant Long_Float := Ti - L.Acc_Ref;
                     begin
                        Col := Col + 1; X (I, Col) := Ti - L.Acc_Ref;
                        if Accel_On then
                           Col := Col + 1; X (I, Col) := Dt * Dt;
                        end if;
                        Col := Col + 1; X (I, Col) := Sin (Two_Pi * L.Ann_Freq * Ti);
                        Col := Col + 1; X (I, Col) := Cos (Two_Pi * L.Ann_Freq * Ti);
                        Col := Col + 1; X (I, Col) := Sin (4.0 * Pi * L.Ann_Freq * Ti);
                        Col := Col + 1; X (I, Col) := Cos (4.0 * Pi * L.Ann_Freq * Ti);
                     end;
                  end if;
                  if L.CW_On then
                     declare
                        Acw : constant Long_Float := Two_Pi * L.CW_Freq * L.T (I);
                     begin
                        Col := Col + 1; X (I, Col) := Sin (Acw);
                        Col := Col + 1; X (I, Col) := Cos (Acw);
                     end;
                  end if;
               end loop;

               --  Uncompensated=TRUE: fold lag-IR delay differential into basis columns
               if Uncompensated and then L.IR /= 0.0 then
                  for I in reverse Lag + 1 .. N loop
                     for C1 in 1 .. NC loop
                        X (I, C1) := X (I, C1) - L.IR * X (I - Lag, C1);
                     end loop;
                  end loop;
               end if;

               --  LEG_DIFF: exact delay difference of every basis column (rows <= L carry no
               --  difference and are zeroed, so they drop out of the fit)
               if L.Diff_Lag > 0 then
                  for I in reverse 1 .. N loop
                     for C1 in 1 .. NC loop
                        X (I, C1) :=
                          (if I > L.Diff_Lag then X (I, C1) - X (I - L.Diff_Lag, C1) else 0.0);
                     end loop;
                  end loop;
               end if;

               --  LEG_HP: exact segment-aware high-pass of every basis column but one it annihilates
               if L.HP_K /= 0 then
                  declare
                     Tv, Cv : GEM.Seg_HP.Vec (1 .. N);
                     Ss_Raw, Ss_Hp : Long_Float;
                  begin
                     for I in 1 .. N loop
                        Tv (I) := L.T (I);
                     end loop;
                     for C1 in 1 .. NC loop
                        for I in 1 .. N loop
                           Cv (I) := X (I, C1);
                        end loop;
                        GEM.Seg_HP.Apply (Cv, Tv, L.HP_K, Train_End, IDate);
                        Ss_Raw := 0.0;
                        Ss_Hp := 0.0;
                        for I in 1 .. N loop
                           Ss_Raw := Ss_Raw + X (I, C1) ** 2;
                           Ss_Hp := Ss_Hp + Cv (I) ** 2;
                        end loop;
                        if Ss_Hp > 1.0E-9 * Ss_Raw then
                           for I in 1 .. N loop
                              X (I, C1) := Cv (I);
                           end loop;
                        end if;
                     end loop;
                  end;
               end if;

               --  Accumulate normal equations on training mask
               for I in 1 .. N loop
                  if L.Mask (I) > 0.5 then
                     declare
                        Yi : constant Long_Float := Y_Tgt (I);
                     begin
                        for C1 in 1 .. NC loop
                           declare
                              X1 : constant Long_Float := X (I, C1);
                           begin
                              XtY (C1) := XtY (C1) + X1 * Yi;
                              for C2 in C1 .. NC loop
                                 XtX (C1, C2) := XtX (C1, C2) + X1 * X (I, C2);
                              end loop;
                           end;
                        end loop;
                     end;
                  end if;
               end loop;
               for C1 in 1 .. NC loop
                  for C2 in 1 .. C1 - 1 loop
                     XtX (C1, C2) := XtX (C2, C1);
                  end loop;
               end loop;

               --  WRIDGE: frequency-weighted penalty on winding sin/cos columns 3 .. 2+2*NK
               if WRidge > 0.0 then
                  for J in 1 .. NK loop
                     declare
                        Pen : constant Long_Float :=
                          WRidge * Long_Float (L.N_Train) / 2.0
                          * (abs Ks (J) / WRidge_K) ** WRidge_P;
                     begin
                        XtX (2 + 2 * J - 1, 2 + 2 * J - 1) :=
                          XtX (2 + 2 * J - 1, 2 + 2 * J - 1) + Pen;
                        XtX (2 + 2 * J, 2 + 2 * J) :=
                          XtX (2 + 2 * J, 2 + 2 * J) + Pen;
                     end;
                  end loop;
               end if;

               Beta := Solve_Normal (XtX, XtY, Ridge => 1.0e-10);

               declare
                  M_Raw : Real_Vector (1 .. N);
               begin
                  for I in 1 .. N loop
                     declare
                        S : Long_Float := 0.0;
                     begin
                        for C1 in 1 .. NC loop
                           S := S + X (I, C1) * Beta (C1);
                        end loop;
                        M_Raw (I) := S;
                     end;
                  end loop;
                  if Uncompensated or else L.IR = 0.0 then
                     Model := M_Raw;
                  else
                     declare
                        Mask_M : constant Side_Mask := Compute_IR_Mask (M_Raw);
                     begin
                        for I in 1 .. N loop
                           if I > Lag and then Mask_M (I - Lag) then
                              Model (I) := M_Raw (I) - L.IR * M_Raw (I - Lag);
                           else
                              Model (I) := M_Raw (I);
                           end if;
                        end loop;
                     end;
                  end if;
               end;

               if F9_N > 0 then
                  Apply_F9_Exact (L.T.all, Model, F9_N);
               end if;
               if Mathieu_Ann then
                  --  2-parameter multiplicative (Mathieu) seasonal modulation:
                  --    M_out = b0 + b1*mc + b2*mc*sin(2*pi*t) + b3*mc*cos(2*pi*t)
                  declare
                     Mean_M : Long_Float := 0.0;
                     Cnt    : Integer := 0;
                     A4     : Real_Matrix (1 .. 4, 1 .. 4) := (others => (others => 0.0));
                     B4     : Real_Vector (1 .. 4) := (others => 0.0);
                     Beta4  : Real_Vector (1 .. 4);
                  begin
                     for I in 1 .. N loop
                        if L.Mask (I) > 0.5 then
                           Mean_M := Mean_M + Model (I);
                           Cnt := Cnt + 1;
                        end if;
                     end loop;
                     if Cnt >= 8 then
                        Mean_M := Mean_M / Long_Float (Cnt);
                        for I in 1 .. N loop
                           if L.Mask (I) > 0.5 then
                              declare
                                 Mc : constant Long_Float := Model (I) - Mean_M;
                                 Ph : constant Long_Float := Two_Pi * L.T (I);
                                 V  : constant Real_Vector (1 .. 4) :=
                                   (1.0, Mc, Mc * Sin (Ph), Mc * Cos (Ph));
                                 Yi : constant Long_Float := L.Data (I);
                              begin
                                 for R in 1 .. 4 loop
                                    B4 (R) := B4 (R) + V (R) * Yi;
                                    for C in R .. 4 loop
                                       A4 (R, C) := A4 (R, C) + V (R) * V (C);
                                    end loop;
                                 end loop;
                              end;
                           end if;
                        end loop;
                        for R in 2 .. 4 loop
                           for C in 1 .. R - 1 loop
                              A4 (R, C) := A4 (C, R);
                           end loop;
                        end loop;
                        A4 (3, 3) := A4 (3, 3) + 1.0e-5 * Long_Float (Cnt);
                        A4 (4, 4) := A4 (4, 4) + 1.0e-5 * Long_Float (Cnt);
                        Beta4 := Solve_Normal (A4, B4, Ridge => 1.0e-8);
                        for I in 1 .. N loop
                           declare
                              Mc : constant Long_Float := Model (I) - Mean_M;
                              Ph : constant Long_Float := Two_Pi * L.T (I);
                           begin
                              Model (I) :=
                                Beta4 (1) + Beta4 (2) * Mc
                                + Beta4 (3) * Mc * Sin (Ph)
                                + Beta4 (4) * Mc * Cos (Ph);
                           end;
                        end loop;
                     end if;
                  end;
               end if;
               CC_Tr := Pearson_CC (Model, L.Data.all, L.Mask.all);
            end;
         end;
      end Eval_Leg_Single;

      --  Superimposed low-to-high winding Pareto cascade when REFINE_PARETO=TRUE
      --  (mirrors GEM-LTE gem-lte-primitives-solution.adb PARETO weighting 1/p).
      procedure Eval_Leg
        (L      : in Leg_State;
         F_In   : in Real_Vector;
         Model  : out Real_Vector;
         CC_Tr  : out Long_Float;
         Kmax   : in Long_Float := 1.0e9)
      is
         N_Tot : Natural := 0;
         K_Base : constant Long_Float := L.LT (L.NM);
      begin
         if not Do_Pareto or else Kmax < 1.0e8 then
            Eval_Leg_Single (L, F_In, Model, CC_Tr, Kmax);
            return;
         end if;
         for J in 1 .. L.NM loop
            if abs L.LT (J) > 0.0 and then abs L.LT (J) <= Kmax then
               N_Tot := N_Tot + 1;
            end if;
         end loop;
         for J in 1 .. L.NH loop
            if L.Harm (J) /= 0 and then abs (K_Base * Long_Float (L.Harm (J))) <= Kmax then
               N_Tot := N_Tot + 1;
            end if;
         end loop;
         if N_Tot <= 1 then
            Eval_Leg_Single (L, F_In, Model, CC_Tr, Kmax);
            return;
         end if;
         declare
            N      : constant Integer := L.N;
            M_Acc  : Real_Vector (1 .. N) := (others => 0.0);
            M_Tmp  : Real_Vector (1 .. N);
            C_Tmp  : Long_Float;
            CC_Acc : Long_Float := 0.0;
            Scale  : Long_Float := 0.0;
         begin
            for P_Idx in 1 .. N_Tot loop
               Eval_Leg_Single (L, F_In, M_Tmp, C_Tmp, Kmax, Limit_NK => P_Idx);
               declare
                  Wp  : constant Long_Float := 1.0 / Long_Float (P_Idx);
                  Cnt : Long_Float := 0.0;
                  Sm, Vm, Mean_M, Std_M : Long_Float := 0.0;
               begin
                  for I in 1 .. N loop
                     if L.Mask (I) > 0.5 then
                        Cnt := Cnt + 1.0;
                        Sm := Sm + M_Tmp (I);
                     end if;
                  end loop;
                  Mean_M := (if Cnt > 0.0 then Sm / Cnt else 0.0);
                  for I in 1 .. N loop
                     if L.Mask (I) > 0.5 then
                        Vm := Vm + (M_Tmp (I) - Mean_M) ** 2;
                     end if;
                  end loop;
                  Std_M := Long_Float'Max (Sqrt (Vm / Long_Float'Max (Cnt, 1.0)), 1.0e-12);
                  for I in 1 .. N loop
                     M_Acc (I) := M_Acc (I) + Wp * (M_Tmp (I) - Mean_M) / Std_M;
                  end loop;
                  CC_Acc := CC_Acc + Wp * C_Tmp;
                  Scale := Scale + Wp;
               end;
            end loop;
            for I in 1 .. N loop
               Model (I) := M_Acc (I) / Scale;
            end loop;
            CC_Tr := CC_Acc / Scale;
         end;
      end Eval_Leg;

      --  Compute total normalized residual vector + dLOD prior cost
      function Eval_Mean_CC
        (Th : in Real_Vector; Kmax : in Long_Float := 1.0e9) return Long_Float
      is
         Sum_CC : Long_Float := 0.0;
      begin
         for L_Idx in 1 .. N_Legs loop
            declare
               L : Leg_State renames Legs (L_Idx);
               F : constant Real_Vector := L.F_Zero.all + L.J.all * Th;
               M : Real_Vector (1 .. L.N);
               C : Long_Float;
            begin
               Eval_Leg (L, F, M, C, Kmax => Kmax);
               Sum_CC := Sum_CC + Wn (L) * C;
            end;
         end loop;
         return Sum_CC / Long_Float (N_Legs);
      end Eval_Mean_CC;

      --  One damped trust-region Gauss-Newton step on shared lpap (Block A)
      procedure Block_A_GN
        (Th     : in out Real_Vector;
         Cur_L  : in Long_Float;
         Step_S : in Long_Float;
         N_Iter : in Positive;
         Kmax   : in Long_Float := 1.0e9)
      is
         --  Total training samples across all legs
         Tot_R : Integer := 0;
         Free_Idx : array (1 .. NP) of Integer;
         NF : Integer := 0;
      begin
         for L_Idx in 1 .. N_Legs loop
            Tot_R := Tot_R + Legs (L_Idx).N_Train;
         end loop;
         for J in 1 .. NP loop
            if Free_M (J) then
               NF := NF + 1;
               Free_Idx (NF) := J;
            end if;
         end loop;
         if NF = 0 or else Tot_R = 0 then
            return;
         end if;

         declare
            R0  : Real_Vector (1 .. Tot_R);
            R1  : Real_Vector (1 .. Tot_R);
            JR_Ptr : Mat_Acc := new Real_Matrix (1 .. Tot_R, 1 .. NF);
            JR  : Real_Matrix renames JR_Ptr.all;
            Mu  : Long_Float := 1.0e-2;

            procedure Fill_Resid
              (Th_In : in Real_Vector; Res : out Real_Vector; Obj : out Long_Float)
            is
               Pos : Integer := 0;
               S_Sq : Long_Float := 0.0;
            begin
               for L_Idx in 1 .. N_Legs loop
                  declare
                     L : Leg_State renames Legs (L_Idx);
                     F : constant Real_Vector := L.F_Zero.all + L.J.all * Th_In;
                     M : Real_Vector (1 .. L.N);
                     C : Long_Float;
                     Cnt, Sy, Sd, My, Md, Vy, Vd : Long_Float := 0.0;
                     W : constant Long_Float :=
                       Sqrt (Wn (L)) / Sqrt (2.0 * Long_Float (L.N_Train * N_Legs));
                  begin
                     Eval_Leg (L, F, M, C, Kmax => Kmax);
                     for I in 1 .. L.N loop
                        if L.Mask (I) > 0.5 then
                           Cnt := Cnt + 1.0;
                           Sy := Sy + M (I);
                           Sd := Sd + L.Data (I);
                        end if;
                     end loop;
                     My := Sy / Cnt; Md := Sd / Cnt;
                     for I in 1 .. L.N loop
                        if L.Mask (I) > 0.5 then
                           Vy := Vy + (M (I) - My) ** 2;
                           Vd := Vd + (L.Data (I) - Md) ** 2;
                        end if;
                     end loop;
                     declare
                        Sy_S : constant Long_Float := Long_Float'Max (Sqrt (Vy / Cnt), 1.0e-12);
                        Sd_S : constant Long_Float := Long_Float'Max (Sqrt (Vd / Cnt), 1.0e-12);
                     begin
                        for I in 1 .. L.N loop
                           if L.Mask (I) > 0.5 then
                              Pos := Pos + 1;
                              Res (Pos) :=
                                ((M (I) - My) / Sy_S - (L.Data (I) - Md) / Sd_S) * W;
                              S_Sq := S_Sq + Res (Pos) * Res (Pos);
                           end if;
                        end loop;
                     end;
                  end;
               end loop;
               declare
                  Dth  : constant Real_Vector :=
                    Th_In - (if Anchor_Seed then Th_0 else Th_Ref);
                  Prior : constant Long_Float :=
                    Cur_L * (Dth * (Phi_G * Dth));
               begin
                  Obj := 0.5 * (S_Sq + Prior);
               end;
            end Fill_Resid;

            Obj0, Obj1 : Long_Float;
            Th_Try : Real_Vector (1 .. NP);
            N_Workers : constant Positive :=
              Integer'Max
                (1, Integer'Min
                   (GEM.Getenv ("NUMBER_OF_PROCESSORS",
                                System.Task_Info.Number_Of_Processors),
                    NF));
         begin
            Fill_Resid (Th, R0, Obj0);
            for It in 1 .. N_Iter loop
               --  Build Jacobian JR (Tot_R x NF) in parallel across N_Workers Ada tasks
               if N_Workers = 1 then
                  for C in 1 .. NF loop
                     declare
                        J_Idx : constant Integer := Free_Idx (C);
                        H     : constant Long_Float := 1.0e-5 * X_Scl (J_Idx);
                        Dummy : Long_Float;
                     begin
                        Th_Try := Th;
                        Th_Try (J_Idx) := Th (J_Idx) + H;
                        Fill_Resid (Th_Try, R1, Dummy);
                        for Row in 1 .. Tot_R loop
                           JR (Row, C) := (R1 (Row) - R0 (Row)) / H;
                        end loop;
                     end;
                  end loop;
               else
                  declare
                     task type JR_Worker is
                        pragma Storage_Size (8_388_608);
                        entry Start (Lo, Hi : in Integer);
                     end JR_Worker;

                     task body JR_Worker is
                        C_Lo, C_Hi : Integer;
                        Th_Loc : Real_Vector (1 .. NP);
                        R_Loc  : Real_Vector (1 .. Tot_R);
                        Dummy  : Long_Float;
                     begin
                        accept Start (Lo, Hi : in Integer) do
                           C_Lo := Lo;
                           C_Hi := Hi;
                        end Start;
                        for C in C_Lo .. C_Hi loop
                           declare
                              J_Idx : constant Integer := Free_Idx (C);
                              H     : constant Long_Float := 1.0e-5 * X_Scl (J_Idx);
                           begin
                              Th_Loc := Th;
                              Th_Loc (J_Idx) := Th (J_Idx) + H;
                              Fill_Resid (Th_Loc, R_Loc, Dummy);
                              for Row in 1 .. Tot_R loop
                                 JR (Row, C) := (R_Loc (Row) - R0 (Row)) / H;
                              end loop;
                           end;
                        end loop;
                     end JR_Worker;

                     Workers : array (1 .. N_Workers) of JR_Worker;
                     Chunk   : constant Integer := (NF + N_Workers - 1) / N_Workers;
                     Lo_C, Hi_C : Integer;
                  begin
                     for W in 1 .. N_Workers loop
                        Lo_C := (W - 1) * Chunk + 1;
                        Hi_C := Integer'Min (W * Chunk, NF);
                        if Lo_C <= NF then
                           Workers (W).Start (Lo_C, Hi_C);
                        else
                           Workers (W).Start (1, 0);
                        end if;
                     end loop;
                  end;
               end if;

               --  Normal equations: (JR^T JR + Prior_H + Mu * diag) d = -(JR^T R0 + Prior_g)
               declare
                  H_Mat : Real_Matrix (1 .. NF, 1 .. NF) := (others => (others => 0.0));
                  Grad  : Real_Vector (1 .. NF) := (others => 0.0);
                  Dth_R : constant Real_Vector :=
                    Th - (if Anchor_Seed then Th_0 else Th_Ref);
                  Pg_Full : constant Real_Vector := Phi_G * Dth_R;
                  P_Scale : constant Long_Float := Cur_L;
                  Step_V  : Real_Vector (1 .. NF);
                  Accepted : Boolean := False;
               begin
                  for C1 in 1 .. NF loop
                     declare
                        S_G : Long_Float := 0.0;
                     begin
                        for Row in 1 .. Tot_R loop
                           S_G := S_G + JR (Row, C1) * R0 (Row);
                        end loop;
                        Grad (C1) := S_G + P_Scale * Pg_Full (Free_Idx (C1));
                        for C2 in C1 .. NF loop
                           declare
                              S_H : Long_Float := 0.0;
                           begin
                              for Row in 1 .. Tot_R loop
                                 S_H := S_H + JR (Row, C1) * JR (Row, C2);
                              end loop;
                              H_Mat (C1, C2) :=
                                S_H + P_Scale * Phi_G (Free_Idx (C1), Free_Idx (C2));
                           end;
                        end loop;
                     end;
                  end loop;
                  for C1 in 1 .. NF loop
                     for C2 in 1 .. C1 - 1 loop
                        H_Mat (C1, C2) := H_Mat (C2, C1);
                     end loop;
                  end loop;

                  --  LM damping trial loop
                  for Try in 1 .. 5 loop
                     declare
                        H_Damp : Real_Matrix := H_Mat;
                     begin
                        for C in 1 .. NF loop
                           H_Damp (C, C) :=
                             H_Mat (C, C) + Mu * Long_Float'Max (H_Mat (C, C), 1.0e-6);
                        end loop;
                        Step_V := Solve_Normal (H_Damp, -Grad, Ridge => 1.0e-12);
                     end;

                     --  Box-clamp to trust region Step_S * X_Scl
                     Th_Try := Th;
                     for C in 1 .. NF loop
                        declare
                           J_Idx : constant Integer := Free_Idx (C);
                           Lim   : constant Long_Float := Step_S * X_Scl (J_Idx);
                           Dv    : Long_Float := Step_V (C);
                        begin
                           if Dv > Lim then Dv := Lim;
                           elsif Dv < -Lim then Dv := -Lim;
                           end if;
                           Th_Try (J_Idx) := Th (J_Idx) + Dv;
                        end;
                     end loop;

                     Fill_Resid (Th_Try, R1, Obj1);
                     if Obj1 < Obj0 - 1.0e-7 then
                        Th := Th_Try;
                        R0 := R1;
                        Obj0 := Obj1;
                        Mu := Long_Float'Max (Mu * 0.4, 1.0e-5);
                        Accepted := True;
                        exit;
                     else
                        Mu := Long_Float'Min (Mu * 4.0, 1.0e4);
                     end if;
                  end loop;

                  exit when not Accepted;
               end;
            end loop;
            Free_Mat (JR_Ptr);
         end;
      end Block_A_GN;

      --  Block B: per-leg continuous damped GN on (Bessel, ltep, IR)
      procedure Block_B_Leg
        (L_Idx  : in Positive;
         Th_Cur : in Real_Vector;
         L_Step : in Long_Float)
      is
         L : Leg_State renames Legs (L_Idx);
         F_In : constant Real_Vector := L.F_Zero.all + L.J.all * Th_Cur;
         --  Pack active continuous parameters into X (up to 16)
         type P_Kind is (K_ImpA, K_ImpB, K_BesK, K_Offs, K_BG, K_LT, K_IR);
         type P_Key is record
            Kind : P_Kind;
            Idx  : Integer := 0;
         end record;
         Keys : array (1 .. 16) of P_Key;
         NK   : Integer := 0;

         procedure Add_Key (K : P_Kind; I : Integer := 0) is
         begin
            NK := NK + 1;
            Keys (NK) := (Kind => K, Idx => I);
         end Add_Key;

         function Get_Vec return Real_Vector is
            V : Real_Vector (1 .. NK);
         begin
            for I in 1 .. NK loop
               case Keys (I).Kind is
                  when K_ImpA => V (I) := L.ImpA;
                  when K_ImpB => V (I) := L.ImpB;
                  when K_BesK => V (I) := L.BesK;
                  when K_Offs => V (I) := L.Offs;
                  when K_BG   => V (I) := L.BG;
                  when K_LT   => V (I) := L.LT (Keys (I).Idx);
                  when K_IR   => V (I) := L.IR;
               end case;
            end loop;
            return V;
         end Get_Vec;

         Tie_Mult : array (1 .. L.NM) of Long_Float := (others => 0.0);
         Tie_Base : array (1 .. L.NM) of Integer := (others => 0);

         procedure Apply_Ties is
         begin
            for J in 1 .. L.NM loop
               if Tie_Mult (J) /= 0.0 then
                  L.LT (J) := Tie_Mult (J) * L.LT (Tie_Base (J));
               end if;
            end loop;
         end Apply_Ties;

         procedure Set_Vec (V : in Real_Vector) is
         begin
            for I in 1 .. NK loop
               case Keys (I).Kind is
                  when K_ImpA => L.ImpA := V (I);
                  when K_ImpB => L.ImpB := V (I);
                  when K_BesK => L.BesK := V (I);
                  when K_Offs => L.Offs := V (I);
                  when K_BG   => L.BG   := V (I);
                  when K_LT   => L.LT (Keys (I).Idx) := V (I);
                  when K_IR   => L.IR   := V (I);
               end case;
            end loop;
            Apply_Ties;
         end Set_Vec;

         M_Buf : Real_Vector (1 .. L.N);
      begin
         for J in 1 .. L.NM loop
            declare
               B, B2 : Integer;
               N : constant Long_Float := LT_Tie (J, B);
            begin
               if N /= 0.0 and then B in 1 .. L.NM and then B /= J and then LT_Tie (B, B2) = 0.0 then
                  Tie_Mult (J) := N;
                  Tie_Base (J) := B;
               end if;
            end;
         end loop;
         Apply_Ties;
         if (Has_Bessel or else N_Legs = 1)
           and then (abs L.BesK > 0.0 or else abs L.ImpA > 0.0 or else abs L.ImpB > 0.0)
         then
            Add_Key (K_ImpA);
            Add_Key (K_ImpB);
            if not Besk_Tie then
               Add_Key (K_BesK);
            end if;
            Add_Key (K_Offs);
            if not (Besk_Tie and then L.NM = 1) then
               Add_Key (K_BG);
            end if;
         end if;
         --  REFINE_LT_FIX (per-leg resp or env, default FALSE): hold this leg's windings k fixed, e.g. at a
         --  family anchor's values; amplitudes, phases and IR are still fitted.
         declare
            Prev : constant Natural := GEM.Leg;
            Fix  : Boolean;
         begin
            GEM.Set_Leg (L_Idx);
            Fix := GEM.Getenv ("REFINE_LT_FIX", False);
            GEM.Set_Leg (Prev);
            if not Fix then
               for J in 1 .. L.NM loop
                  if abs L.LT (J) > 0.0 and then Tie_Mult (J) = 0.0 then
                     Add_Key (K_LT, J);
                  end if;
               end loop;
            end if;
         end;
         if L.Diff_Lag = 0 then
            Add_Key (K_IR);
         end if;

         declare
            X0  : Real_Vector := Get_Vec;
            X_S : Real_Vector (1 .. NK);
            R0  : Real_Vector (1 .. L.N_Train);
            R1  : Real_Vector (1 .. L.N_Train);
            JR  : Real_Matrix (1 .. L.N_Train, 1 .. NK);
            C0, C1 : Long_Float;
            Mu  : Long_Float := 1.0e-2;

            procedure Fill_R (X_In : in Real_Vector; Res : out Real_Vector; C_Out : out Long_Float) is
               Pos : Integer := 0;
               Cnt, Sy, Sd, My, Md, Vy, Vd : Long_Float := 0.0;
               W : constant Long_Float := 1.0 / Sqrt (2.0 * Long_Float (L.N_Train));
            begin
               Set_Vec (X_In);
               Eval_Leg (L, F_In, M_Buf, C_Out);
               for I in 1 .. L.N loop
                  if L.Mask (I) > 0.5 then
                     Cnt := Cnt + 1.0; Sy := Sy + M_Buf (I); Sd := Sd + L.Data (I);
                  end if;
               end loop;
               My := Sy / Cnt; Md := Sd / Cnt;
               for I in 1 .. L.N loop
                  if L.Mask (I) > 0.5 then
                     Vy := Vy + (M_Buf (I) - My) ** 2;
                     Vd := Vd + (L.Data (I) - Md) ** 2;
                  end if;
               end loop;
               declare
                  Sy_S : constant Long_Float := Long_Float'Max (Sqrt (Vy / Cnt), 1.0e-12);
                  Sd_S : constant Long_Float := Long_Float'Max (Sqrt (Vd / Cnt), 1.0e-12);
               begin
                  for I in 1 .. L.N loop
                     if L.Mask (I) > 0.5 then
                        Pos := Pos + 1;
                        Res (Pos) := ((M_Buf (I) - My) / Sy_S - (L.Data (I) - Md) / Sd_S) * W;
                     end if;
                  end loop;
               end;
            end Fill_R;

            X_Cur : Real_Vector := X0;
            X_Try : Real_Vector (1 .. NK);
         begin
            for I in 1 .. NK loop
               X_S (I) := Long_Float'Max (abs X0 (I), 0.05);
            end loop;
            Fill_R (X_Cur, R0, C0);

            for It in 1 .. 6 loop
               for C in 1 .. NK loop
                  declare
                     H : constant Long_Float := 1.0e-5 * X_S (C);
                     D_C : Long_Float;
                  begin
                     X_Try := X_Cur;
                     X_Try (C) := X_Cur (C) + H;
                     Fill_R (X_Try, R1, D_C);
                     for Row in 1 .. L.N_Train loop
                        JR (Row, C) := (R1 (Row) - R0 (Row)) / H;
                     end loop;
                  end;
               end loop;

               declare
                  H_Mat : Real_Matrix (1 .. NK, 1 .. NK) := (others => (others => 0.0));
                  Grad  : Real_Vector (1 .. NK) := (others => 0.0);
                  Step_V : Real_Vector (1 .. NK);
                  Accepted : Boolean := False;
               begin
                  for C1_I in 1 .. NK loop
                     for Row in 1 .. L.N_Train loop
                        Grad (C1_I) := Grad (C1_I) + JR (Row, C1_I) * R0 (Row);
                     end loop;
                     Grad (C1_I) := Grad (C1_I) + Leg_Lam * (X_Cur (C1_I) - X0 (C1_I)) / (X_S (C1_I) ** 2);
                     for C2_I in C1_I .. NK loop
                        declare
                           S_H : Long_Float := 0.0;
                        begin
                           for Row in 1 .. L.N_Train loop
                              S_H := S_H + JR (Row, C1_I) * JR (Row, C2_I);
                           end loop;
                           H_Mat (C1_I, C2_I) := S_H;
                        end;
                     end loop;
                     H_Mat (C1_I, C1_I) := H_Mat (C1_I, C1_I) + Leg_Lam / (X_S (C1_I) ** 2);
                  end loop;
                  for C1_I in 1 .. NK loop
                     for C2_I in 1 .. C1_I - 1 loop
                        H_Mat (C1_I, C2_I) := H_Mat (C2_I, C1_I);
                     end loop;
                  end loop;

                  for Try in 1 .. 4 loop
                     declare
                        H_Damp : Real_Matrix := H_Mat;
                     begin
                        for C in 1 .. NK loop
                           H_Damp (C, C) := H_Mat (C, C) + Mu * Long_Float'Max (H_Mat (C, C), 1.0e-6);
                        end loop;
                        Step_V := Solve_Normal (H_Damp, -Grad, Ridge => 1.0e-12);
                     end;
                     X_Try := X_Cur;
                     for C in 1 .. NK loop
                        declare
                           Lim : constant Long_Float := L_Step * X_S (C);
                           Dv  : Long_Float := Step_V (C);
                           Val : Long_Float;
                        begin
                           if Dv > Lim then Dv := Lim;
                           elsif Dv < -Lim then Dv := -Lim;
                           end if;
                           Val := X_Cur (C) + Dv;
                           --  Keep |ltep| >= Min_LT and preserve sign
                           if Keys (C).Kind = K_LT then
                              if X0 (C) > 0.0 and then Val < Min_LT then
                                 Val := Min_LT;
                              elsif X0 (C) < 0.0 and then Val > -Min_LT then
                                 Val := -Min_LT;
                              end if;
                           elsif Keys (C).Kind = K_IR then
                              if Val < -0.95 then Val := -0.95;
                              elsif Val > 0.95 then Val := 0.95;
                              end if;
                           end if;
                           X_Try (C) := Val;
                        end;
                     end loop;

                     Fill_R (X_Try, R1, C1);
                     if C1 > C0 + 1.0e-6 then
                        X_Cur := X_Try;
                        R0 := R1;
                        C0 := C1;
                        Mu := Long_Float'Max (Mu * 0.4, 1.0e-5);
                        Accepted := True;
                        exit;
                     else
                        Mu := Long_Float'Min (Mu * 4.0, 1.0e4);
                     end if;
                  end loop;

                  exit when not Accepted;
               end;
            end loop;

            Set_Vec (X_Cur);
         end;
      end Block_B_Leg;

      --  Block B (shared mode, LEG_P = Own_None): jointly optimize shared
      --  (ImpA, ImpB, BesK, Offs, BG, LT, IR) across all N_Legs legs
      procedure Block_B_Shared
        (Th_Cur : in Real_Vector;
         L_Step : in Long_Float)
      is
         type P_Kind is (K_ImpA, K_ImpB, K_BesK, K_Offs, K_BG, K_LT, K_IR);
         type P_Key is record
            Kind : P_Kind;
            Idx  : Integer := 0;
         end record;
         Keys : array (1 .. 16) of P_Key;
         NK   : Integer := 0;
         Tot_R : Integer := 0;

         procedure Add_Key (K : P_Kind; I : Integer := 0) is
         begin
            NK := NK + 1;
            Keys (NK) := (Kind => K, Idx => I);
         end Add_Key;

         function Get_Vec return Real_Vector is
            V : Real_Vector (1 .. NK);
            L : Leg_State renames Legs (1);
         begin
            for I in 1 .. NK loop
               case Keys (I).Kind is
                  when K_ImpA => V (I) := L.ImpA;
                  when K_ImpB => V (I) := L.ImpB;
                  when K_BesK => V (I) := L.BesK;
                  when K_Offs => V (I) := L.Offs;
                  when K_BG   => V (I) := L.BG;
                  when K_LT   => V (I) := L.LT (Keys (I).Idx);
                  when K_IR   => V (I) := L.IR;
               end case;
            end loop;
            return V;
         end Get_Vec;

         procedure Set_Vec (V : in Real_Vector) is
         begin
            for K in 1 .. N_Legs loop
               declare
                  L : Leg_State renames Legs (K);
               begin
                  for I in 1 .. NK loop
                     case Keys (I).Kind is
                        when K_ImpA => L.ImpA := V (I);
                        when K_ImpB => L.ImpB := V (I);
                        when K_BesK => L.BesK := V (I);
                        when K_Offs => L.Offs := V (I);
                        when K_BG   => L.BG   := V (I);
                        when K_LT   => L.LT (Keys (I).Idx) := V (I);
                        when K_IR   => L.IR   := V (I);
                     end case;
                  end loop;
               end;
            end loop;
         end Set_Vec;
      begin
         for K in 1 .. N_Legs loop
            Tot_R := Tot_R + Legs (K).N_Train;
         end loop;
         if abs Legs (1).BesK > 0.0
           or else abs Legs (1).ImpA > 0.0 or else abs Legs (1).ImpB > 0.0
         then
            Add_Key (K_ImpA);
            Add_Key (K_ImpB);
            if not Besk_Tie then
               Add_Key (K_BesK);
            end if;
            Add_Key (K_Offs);
            if not (Besk_Tie and then Legs (1).NM = 1) then
               Add_Key (K_BG);
            end if;
         end if;
         for J in 1 .. Legs (1).NM loop
            if abs Legs (1).LT (J) > 0.0 then
               Add_Key (K_LT, J);
            end if;
         end loop;
         Add_Key (K_IR);   -- shared mode: IR is common; LEG_DIFF legs want LEG_P PARAMS

         declare
            X0  : Real_Vector := Get_Vec;
            X_S : Real_Vector (1 .. NK);
            R0  : Real_Vector (1 .. Tot_R);
            R1  : Real_Vector (1 .. Tot_R);
            JR  : Real_Matrix (1 .. Tot_R, 1 .. NK);
            C0, C1 : Long_Float;
            Mu  : Long_Float := 1.0e-2;
            F_Arr : array (1 .. N_Legs) of Vec_Acc;

            procedure Fill_R (X_In : in Real_Vector; Res : out Real_Vector; C_Out : out Long_Float) is
               Pos    : Integer := 0;
               Sum_CC : Long_Float := 0.0;
            begin
               Set_Vec (X_In);
               for K in 1 .. N_Legs loop
                  declare
                     L : Leg_State renames Legs (K);
                     M_Buf : Real_Vector (1 .. L.N);
                     Ck : Long_Float;
                     Cnt, Sy, Sd, My, Md, Vy, Vd : Long_Float := 0.0;
                     W : constant Long_Float :=
                       Sqrt (Wn (L)) / Sqrt (2.0 * Long_Float (L.N_Train * N_Legs));
                  begin
                     Eval_Leg (L, F_Arr (K).all, M_Buf, Ck);
                     Sum_CC := Sum_CC + Wn (L) * Ck;
                     for I in 1 .. L.N loop
                        if L.Mask (I) > 0.5 then
                           Cnt := Cnt + 1.0; Sy := Sy + M_Buf (I); Sd := Sd + L.Data (I);
                        end if;
                     end loop;
                     My := Sy / Cnt; Md := Sd / Cnt;
                     for I in 1 .. L.N loop
                        if L.Mask (I) > 0.5 then
                           Vy := Vy + (M_Buf (I) - My) ** 2;
                           Vd := Vd + (L.Data (I) - Md) ** 2;
                        end if;
                     end loop;
                     declare
                        Sy_S : constant Long_Float := Long_Float'Max (Sqrt (Vy / Cnt), 1.0e-12);
                        Sd_S : constant Long_Float := Long_Float'Max (Sqrt (Vd / Cnt), 1.0e-12);
                     begin
                        for I in 1 .. L.N loop
                           if L.Mask (I) > 0.5 then
                              Pos := Pos + 1;
                              Res (Pos) := ((M_Buf (I) - My) / Sy_S - (L.Data (I) - Md) / Sd_S) * W;
                           end if;
                        end loop;
                     end;
                  end;
               end loop;
               GEM.Set_Leg (0);
               C_Out := Sum_CC / Long_Float (N_Legs);
            end Fill_R;

            X_Cur : Real_Vector := X0;
            X_Try : Real_Vector (1 .. NK);
         begin
            for K in 1 .. N_Legs loop
               F_Arr (K) := new Real_Vector'(Legs (K).F_Zero.all + Legs (K).J.all * Th_Cur);
            end loop;
            for I in 1 .. NK loop
               X_S (I) := Long_Float'Max (abs X0 (I), 0.05);
            end loop;
            Fill_R (X_Cur, R0, C0);

            for It in 1 .. 6 loop
               for C in 1 .. NK loop
                  declare
                     H : constant Long_Float := 1.0e-5 * X_S (C);
                     D_C : Long_Float;
                  begin
                     X_Try := X_Cur;
                     X_Try (C) := X_Cur (C) + H;
                     Fill_R (X_Try, R1, D_C);
                     for Row in 1 .. Tot_R loop
                        JR (Row, C) := (R1 (Row) - R0 (Row)) / H;
                     end loop;
                  end;
               end loop;

               declare
                  H_Mat : Real_Matrix (1 .. NK, 1 .. NK) := (others => (others => 0.0));
                  Grad  : Real_Vector (1 .. NK) := (others => 0.0);
                  Step_V : Real_Vector (1 .. NK);
                  Accepted : Boolean := False;
               begin
                  for C1_I in 1 .. NK loop
                     for Row in 1 .. Tot_R loop
                        Grad (C1_I) := Grad (C1_I) + JR (Row, C1_I) * R0 (Row);
                     end loop;
                     Grad (C1_I) := Grad (C1_I) + Leg_Lam * (X_Cur (C1_I) - X0 (C1_I)) / (X_S (C1_I) ** 2);
                     for C2_I in C1_I .. NK loop
                        declare
                           S_H : Long_Float := 0.0;
                        begin
                           for Row in 1 .. Tot_R loop
                              S_H := S_H + JR (Row, C1_I) * JR (Row, C2_I);
                           end loop;
                           H_Mat (C1_I, C2_I) := S_H;
                        end;
                     end loop;
                     H_Mat (C1_I, C1_I) := H_Mat (C1_I, C1_I) + Leg_Lam / (X_S (C1_I) ** 2);
                  end loop;
                  for C1_I in 1 .. NK loop
                     for C2_I in 1 .. C1_I - 1 loop
                        H_Mat (C1_I, C2_I) := H_Mat (C2_I, C1_I);
                     end loop;
                  end loop;

                  for Try in 1 .. 4 loop
                     declare
                        H_Damp : Real_Matrix := H_Mat;
                     begin
                        for C in 1 .. NK loop
                           H_Damp (C, C) := H_Mat (C, C) + Mu * Long_Float'Max (H_Mat (C, C), 1.0e-6);
                        end loop;
                        Step_V := Solve_Normal (H_Damp, -Grad, Ridge => 1.0e-12);
                     end;
                     X_Try := X_Cur;
                     for C in 1 .. NK loop
                        declare
                           Lim : constant Long_Float := L_Step * X_S (C);
                           Dv  : Long_Float := Step_V (C);
                           Val : Long_Float;
                        begin
                           if Dv > Lim then Dv := Lim;
                           elsif Dv < -Lim then Dv := -Lim;
                           end if;
                           Val := X_Cur (C) + Dv;
                           if Keys (C).Kind = K_LT then
                              if X0 (C) > 0.0 and then Val < Min_LT then
                                 Val := Min_LT;
                              elsif X0 (C) < 0.0 and then Val > -Min_LT then
                                 Val := -Min_LT;
                              end if;
                           elsif Keys (C).Kind = K_IR then
                              if Val < -0.95 then Val := -0.95;
                              elsif Val > 0.95 then Val := 0.95;
                              end if;
                           end if;
                           X_Try (C) := Val;
                        end;
                     end loop;

                     Fill_R (X_Try, R1, C1);
                     if C1 > C0 + 1.0e-6 then
                        X_Cur := X_Try;
                        R0 := R1;
                        C0 := C1;
                        Mu := Long_Float'Max (Mu * 0.4, 1.0e-5);
                        Accepted := True;
                        exit;
                     else
                        Mu := Long_Float'Min (Mu * 4.0, 1.0e4);
                     end if;
                  end loop;

                  exit when not Accepted;
               end;
            end loop;

            Set_Vec (X_Cur);
         end;
      end Block_B_Shared;

      --  Block M (REFINE_MEEUS=TRUE): jointly optimize the 38 (MEEUS_R3) or
      --  39 (MEEUS_MAIN) Meeus front-end constants in GEM.Zonal via damped
      --  Levenberg-Marquardt across all N_Legs legs, using the cached Lunar_RD
      --  ephemeris and updating each leg's F_Cur / F_Zero on exit.
      procedure Block_M_Meeus
        (Th_Cur : in Real_Vector;
         Lam_M  : in Long_Float;
         Step_M : in Long_Float;
         Max_It : in Positive)
      is
         NK    : constant Natural := GEM.Zonal.Meeus_Param_Count;
         Tot_R : Integer := 0;
      begin
         if NK = 0 then
            return;
         end if;
         for K in 1 .. N_Legs loop
            Tot_R := Tot_R + Legs (K).N_Train;
         end loop;

         declare
            P_Init : constant GEM.Zonal.LF_Vec := GEM.Zonal.Get_Meeus_Params;
            P_Seed : constant GEM.Zonal.LF_Vec := GEM.Zonal.Meeus_Anchor;   -- REFINE_MEEUS_ANCHOR
            X0     : Real_Vector (1 .. NK);
            X_Ref  : Real_Vector (1 .. NK);
            X_S    : Real_Vector (1 .. NK);
            X_Cur  : Real_Vector (1 .. NK);
            X_Try  : Real_Vector (1 .. NK);
            R0     : Real_Vector (1 .. Tot_R);
            R1     : Real_Vector (1 .. Tot_R);
            JR     : Real_Matrix (1 .. Tot_R, 1 .. NK);
            C0, C1 : Long_Float := 0.0;
            Mu     : Long_Float := 1.0e-2;
            type DP_Acc is access Data_Pairs;
            Raw_Arr : array (1 .. N_Legs) of DP_Acc;

            procedure Apply_M (X_In : in Real_Vector) is
               V : GEM.Zonal.LF_Vec (1 .. NK);
            begin
               for I in 1 .. NK loop
                  V (I) := X_In (I);
               end loop;
               GEM.Zonal.Set_Meeus_Params (V);
            end Apply_M;

            procedure Fill_R (X_In : in Real_Vector; Res : out Real_Vector; C_Out : out Long_Float) is
               Pos    : Integer := 0;
               Sum_CC : Long_Float := 0.0;
            begin
               Apply_M (X_In);
               for K in 1 .. N_Legs loop
                  if Multi_Leg then
                     GEM.Set_Leg (K);
                  else
                     GEM.Set_Leg (0);
                  end if;
                  declare
                     L     : Leg_State renames Legs (K);
                     F_Try : constant Real_Vector :=
                       Calc_Pre_Bessel (Raw_Arr (K).all, D.A.LP, D.B.LPAP, L.P.B, L.P.B.init,
                                        Strict_IDate, IDate, L.SPY_K, Impulse_Only, Imp_Mod12,
                                        Impulse_Exact => Impulse_Exact, Use_LagC => True);
                     M_Buf : Real_Vector (1 .. L.N);
                     Ck    : Long_Float;
                     Cnt, Sy, Sd, My, Md, Vy, Vd : Long_Float := 0.0;
                     W : constant Long_Float :=
                       Sqrt (Wn (L)) / Sqrt (2.0 * Long_Float (L.N_Train * N_Legs));
                  begin
                     Eval_Leg (L, F_Try, M_Buf, Ck);
                     Sum_CC := Sum_CC + Wn (L) * Ck;
                     for I in 1 .. L.N loop
                        if L.Mask (I) > 0.5 then
                           Cnt := Cnt + 1.0; Sy := Sy + M_Buf (I); Sd := Sd + L.Data (I);
                        end if;
                     end loop;
                     My := Sy / Cnt; Md := Sd / Cnt;
                     for I in 1 .. L.N loop
                        if L.Mask (I) > 0.5 then
                           Vy := Vy + (M_Buf (I) - My) ** 2;
                           Vd := Vd + (L.Data (I) - Md) ** 2;
                        end if;
                     end loop;
                     declare
                        Sy_S : constant Long_Float := Long_Float'Max (Sqrt (Vy / Cnt), 1.0e-12);
                        Sd_S : constant Long_Float := Long_Float'Max (Sqrt (Vd / Cnt), 1.0e-12);
                     begin
                        for I in 1 .. L.N loop
                           if L.Mask (I) > 0.5 then
                              Pos := Pos + 1;
                              Res (Pos) := ((M_Buf (I) - My) / Sy_S - (L.Data (I) - Md) / Sd_S) * W;
                           end if;
                        end loop;
                     end;
                  end;
               end loop;
               GEM.Set_Leg (0);
               C_Out := Sum_CC / Long_Float (N_Legs);
            end Fill_R;

            function Obj_Of (Res : in Real_Vector; X_In : in Real_Vector) return Long_Float is
               S : Long_Float := 0.0;
            begin
               for I in Res'Range loop
                  S := S + Res (I) * Res (I);
               end loop;
               for C in 1 .. NK loop
                  S := S + Lam_M * ((X_In (C) - X_Ref (C)) / X_S (C)) ** 2;
               end loop;
               return 0.5 * S;
            end Obj_Of;

            Obj0, Obj1 : Long_Float := 0.0;
         begin
            for K in 1 .. N_Legs loop
               Raw_Arr (K) := new Data_Pairs (1 .. Legs (K).N);
               for I in 1 .. Legs (K).N loop
                  Raw_Arr (K) (I) := (Date => Legs (K).T (I), Value => 0.0);
               end loop;
            end loop;

            for I in 1 .. NK loop
               X0 (I)    := P_Init (P_Init'First + I - 1);
               X_Ref (I) := P_Seed (P_Seed'First + I - 1);
               X_S (I)   := Long_Float'Max (abs X_Ref (I), 0.05);
            end loop;
            X_Cur := X0;
            Fill_R (X_Cur, R0, C0);
            Obj0 := Obj_Of (R0, X_Cur);

            for It in 1 .. Max_It loop
               for C in 1 .. NK loop
                  declare
                     H   : constant Long_Float := 1.0e-5 * X_S (C);
                     D_C : Long_Float;
                  begin
                     X_Try := X_Cur;
                     X_Try (C) := X_Cur (C) + H;
                     Fill_R (X_Try, R1, D_C);
                     for Row in 1 .. Tot_R loop
                        JR (Row, C) := (R1 (Row) - R0 (Row)) / H;
                     end loop;
                  end;
               end loop;

               declare
                  H_Mat    : Real_Matrix (1 .. NK, 1 .. NK) := (others => (others => 0.0));
                  Grad     : Real_Vector (1 .. NK) := (others => 0.0);
                  Step_V   : Real_Vector (1 .. NK);
                  Accepted : Boolean := False;
               begin
                  for C1_I in 1 .. NK loop
                     for Row in 1 .. Tot_R loop
                        Grad (C1_I) := Grad (C1_I) + JR (Row, C1_I) * R0 (Row);
                     end loop;
                     Grad (C1_I) := Grad (C1_I) + Lam_M * (X_Cur (C1_I) - X_Ref (C1_I)) / (X_S (C1_I) ** 2);
                     for C2_I in C1_I .. NK loop
                        declare
                           S_H : Long_Float := 0.0;
                        begin
                           for Row in 1 .. Tot_R loop
                              S_H := S_H + JR (Row, C1_I) * JR (Row, C2_I);
                           end loop;
                           H_Mat (C1_I, C2_I) := S_H;
                        end;
                     end loop;
                     H_Mat (C1_I, C1_I) := H_Mat (C1_I, C1_I) + Lam_M / (X_S (C1_I) ** 2);
                  end loop;
                  for C1_I in 1 .. NK loop
                     for C2_I in 1 .. C1_I - 1 loop
                        H_Mat (C1_I, C2_I) := H_Mat (C2_I, C1_I);
                     end loop;
                  end loop;

                  for Try in 1 .. 5 loop
                     declare
                        H_Damp : Real_Matrix := H_Mat;
                     begin
                        for C in 1 .. NK loop
                           H_Damp (C, C) := H_Mat (C, C) + Mu * Long_Float'Max (H_Mat (C, C), 1.0e-6);
                        end loop;
                        Step_V := Solve_Normal (H_Damp, -Grad, Ridge => 1.0e-12);
                     end;
                     X_Try := X_Cur;
                     for C in 1 .. NK loop
                        declare
                           Lim : constant Long_Float := Step_M * X_S (C);
                           Dv  : Long_Float := Step_V (C);
                        begin
                           if Dv > Lim then Dv := Lim;
                           elsif Dv < -Lim then Dv := -Lim;
                           end if;
                           X_Try (C) := (if Meeus_Fixed (C) then X_Cur (C) else X_Cur (C) + Dv);
                        end;
                     end loop;
                     Fill_R (X_Try, R1, C1);
                     Obj1 := Obj_Of (R1, X_Try);
                     if Obj1 < Obj0 - 1.0e-9 then
                        X_Cur := X_Try;
                        R0    := R1;
                        C0    := C1;
                        Obj0  := Obj1;
                        Mu    := Long_Float'Max (Mu * 0.3, 1.0e-5);
                        Accepted := True;
                        exit;
                     else
                        Mu := Long_Float'Min (Mu * 5.0, 1.0e4);
                     end if;
                  end loop;
                  exit when not Accepted;
               end;
            end loop;

            --  Commit winning Meeus constants and refresh each leg's F_Cur / F_Zero
            Apply_M (X_Cur);
            for K in 1 .. N_Legs loop
               if Multi_Leg then
                  GEM.Set_Leg (K);
               else
                  GEM.Set_Leg (0);
               end if;
               declare
                  L : Leg_State renames Legs (K);
               begin
                  L.F_Cur.all :=
                    Calc_Pre_Bessel (Raw_Arr (K).all, D.A.LP, D.B.LPAP, L.P.B, L.P.B.init,
                                     Strict_IDate, IDate, L.SPY_K, Impulse_Only, Imp_Mod12,
                                     Impulse_Exact => Impulse_Exact, Use_LagC => True);
                  L.F_Zero.all := L.F_Cur.all - L.J.all * Th_Cur;
               end;
            end loop;
            GEM.Set_Leg (0);
         end;
      end Block_M_Meeus;

      --  Block D (REFINE_LEG_DYN): per-leg forcing response -- integrator coupling mP, impulse phase DelB, impulse
      --  amplitude Asym and the integrator state init -- refined for one leg with the shared tidal forcing (meeus_c,
      --  lpap) frozen; LM on the leg's standardized residual with a prior (REFINE_LEG_DYN_LAM) toward the start values.
      --  This is the place for a basin- (latitude-) dependent response to one shared forcing.
      procedure Block_D_Leg_Dyn (L_Idx : in Positive; Th_Cur : in Real_Vector; Lam_D : in Long_Float) is
         L   : Leg_State renames Legs (L_Idx);
         NK  : constant := 4;
         Raw : Data_Pairs (1 .. L.N);
         X0, X_S, X_Cur, X_Try : Real_Vector (1 .. NK);
         R0, R1 : Real_Vector (1 .. L.N_Train);
         JR     : Real_Matrix (1 .. L.N_Train, 1 .. NK);
         M_Buf  : Real_Vector (1 .. L.N);
         C0, C1 : Long_Float := 0.0;
         Mu     : Long_Float := 1.0e-2;
         Obj0, Obj1 : Long_Float;
         Step_D : constant Long_Float := 0.25;

         procedure Set_X (X : in Real_Vector) is
         begin
            L.P.B.mP := X (1); L.P.B.DelB := X (2); L.P.B.Asym := X (3); L.P.B.init := X (4);
         end Set_X;

         function Forcing return Real_Vector is
         begin
            return Calc_Pre_Bessel (Raw, D.A.LP, D.B.LPAP, L.P.B, L.P.B.init, Strict_IDate, IDate, L.SPY_K,
                                    Impulse_Only, Imp_Mod12, Impulse_Exact => Impulse_Exact, Use_LagC => True);
         end Forcing;

         procedure Fill_R (X : in Real_Vector; Res : out Real_Vector; C_Out : out Long_Float) is
            Pos : Integer := 0;
            Cnt, Sy, Sd, My, Md, Vy, Vd : Long_Float := 0.0;
            W : constant Long_Float := 1.0 / Sqrt (2.0 * Long_Float (L.N_Train));
         begin
            Set_X (X);
            declare
               F_Try : constant Real_Vector := Forcing;
            begin
               Eval_Leg (L, F_Try, M_Buf, C_Out);
            end;
            for I in 1 .. L.N loop
               if L.Mask (I) > 0.5 then
                  Cnt := Cnt + 1.0; Sy := Sy + M_Buf (I); Sd := Sd + L.Data (I);
               end if;
            end loop;
            My := Sy / Cnt; Md := Sd / Cnt;
            for I in 1 .. L.N loop
               if L.Mask (I) > 0.5 then
                  Vy := Vy + (M_Buf (I) - My) ** 2; Vd := Vd + (L.Data (I) - Md) ** 2;
               end if;
            end loop;
            declare
               Sy_S : constant Long_Float := Long_Float'Max (Sqrt (Vy / Cnt), 1.0e-12);
               Sd_S : constant Long_Float := Long_Float'Max (Sqrt (Vd / Cnt), 1.0e-12);
            begin
               for I in 1 .. L.N loop
                  if L.Mask (I) > 0.5 then
                     Pos := Pos + 1;
                     Res (Pos) := ((M_Buf (I) - My) / Sy_S - (L.Data (I) - Md) / Sd_S) * W;
                  end if;
               end loop;
            end;
         end Fill_R;

         function Obj_Of (Res : Real_Vector; X : Real_Vector) return Long_Float is
            S : Long_Float := 0.0;
         begin
            for I in Res'Range loop
               S := S + Res (I) ** 2;
            end loop;
            for C in 1 .. NK loop
               S := S + Lam_D * ((X (C) - X0 (C)) / X_S (C)) ** 2;
            end loop;
            return 0.5 * S;
         end Obj_Of;
      begin
         if Multi_Leg then
            GEM.Set_Leg (L_Idx);
         else
            GEM.Set_Leg (0);
         end if;
         for I in 1 .. L.N loop
            Raw (I) := (Date => L.T (I), Value => 0.0);
         end loop;
         X0 := (L.P.B.mP, L.P.B.DelB, L.P.B.Asym, L.P.B.init);
         X_S := (0.005, 0.5, Long_Float'Max (abs L.P.B.Asym, 0.05), Long_Float'Max (abs L.P.B.init, 0.5));
         X_Cur := X0;
         Fill_R (X_Cur, R0, C0);
         Obj0 := Obj_Of (R0, X_Cur);
         for It in 1 .. 8 loop
            for C in 1 .. NK loop
               declare
                  H : constant Long_Float := 1.0e-5 * X_S (C);
                  D_C : Long_Float;
               begin
                  X_Try := X_Cur; X_Try (C) := X_Cur (C) + H;
                  Fill_R (X_Try, R1, D_C);
                  for Row in 1 .. L.N_Train loop
                     JR (Row, C) := (R1 (Row) - R0 (Row)) / H;
                  end loop;
               end;
            end loop;
            declare
               H_Mat : Real_Matrix (1 .. NK, 1 .. NK) := (others => (others => 0.0));
               Grad  : Real_Vector (1 .. NK) := (others => 0.0);
               Step_V : Real_Vector (1 .. NK);
               Accepted : Boolean := False;
            begin
               for A in 1 .. NK loop
                  for Row in 1 .. L.N_Train loop
                     Grad (A) := Grad (A) + JR (Row, A) * R0 (Row);
                  end loop;
                  Grad (A) := Grad (A) + Lam_D * (X_Cur (A) - X0 (A)) / X_S (A) ** 2;
                  for B in 1 .. NK loop
                     for Row in 1 .. L.N_Train loop
                        H_Mat (A, B) := H_Mat (A, B) + JR (Row, A) * JR (Row, B);
                     end loop;
                  end loop;
                  H_Mat (A, A) := H_Mat (A, A) + Lam_D / X_S (A) ** 2;
               end loop;
               for Try in 1 .. 5 loop
                  declare
                     H_Damp : Real_Matrix := H_Mat;
                  begin
                     for C in 1 .. NK loop
                        H_Damp (C, C) := H_Mat (C, C) + Mu * Long_Float'Max (H_Mat (C, C), 1.0e-6);
                     end loop;
                     Step_V := Solve_Normal (H_Damp, -Grad, Ridge => 1.0e-12);
                  end;
                  for C in 1 .. NK loop
                     X_Try (C) := X_Cur (C) + Long_Float'Max (-Step_D * X_S (C),
                                                               Long_Float'Min (Step_D * X_S (C), Step_V (C)));
                  end loop;
                  Fill_R (X_Try, R1, C1);
                  Obj1 := Obj_Of (R1, X_Try);
                  if Obj1 < Obj0 - 1.0e-9 then
                     X_Cur := X_Try; R0 := R1; C0 := C1; Obj0 := Obj1;
                     Mu := Long_Float'Max (Mu * 0.3, 1.0e-5);
                     Accepted := True;
                     exit;
                  else
                     Mu := Long_Float'Min (Mu * 5.0, 1.0e4);
                  end if;
               end loop;
               exit when not Accepted;
            end;
         end loop;
         Set_X (X_Cur);
         L.F_Cur.all := Forcing;
         L.F_Zero.all := L.F_Cur.all - L.J.all * Th_Cur;
         GEM.Set_Leg (0);
         Ada.Text_IO.Put_Line
           ("  leg" & L_Idx'Img & " dyn: mP=" & Fmt (L.P.B.mP, 5) & " delB=" & Fmt (L.P.B.DelB, 3)
            & " asym=" & Fmt (L.P.B.Asym, 4) & " init=" & Fmt (L.P.B.init, 3) & " cc=" & Fmt (C0));
      end Block_D_Leg_Dyn;

      --  Block S (REFINE_MEEUS_SEARCH = seconds): global (1+1)-ES search over the meeus_c vector, all legs jointly,
      --  amplitude-aware score: weighted mean over legs of 1 - SSE/SST on the training rows (means removed), so a
      --  right-shaped but shrunken model does not score. Adaptive step (success x1.25, failure x0.985), random
      --  subset or full-vector moves, restart around the best after a long stall; every 60 s the per-leg windings
      --  are refitted (Block_B_Leg) at the current best. Ends with the best vector applied and F_Cur/F_Zero refreshed.
      procedure Block_S_Meeus_Search (Th_Cur : in out Real_Vector; Secs : in Long_Float) is
         NK   : constant Natural := GEM.Zonal.Meeus_Param_Count;
         package FR renames Ada.Numerics.Float_Random;
         G    : FR.Generator;
         type DP_Acc is access Data_Pairs;
         Raw_Arr : array (1 .. N_Legs) of DP_Acc;
         T0   : constant Ada.Calendar.Time := Ada.Calendar.Clock;
         T_Re : Ada.Calendar.Time := Ada.Calendar.Clock;
         T_Lg : Ada.Calendar.Time := Ada.Calendar.Clock;

         function U return Long_Float is (Long_Float (FR.Random (G)));
         function Gauss return Long_Float is
            U1 : constant Long_Float := Long_Float'Max (U, 1.0e-12);
         begin
            return Sqrt (-2.0 * Log (U1)) * Cos (2.0 * Ada.Numerics.Pi * U);
         end Gauss;

         procedure Apply_M (X : Real_Vector) is
            V : GEM.Zonal.LF_Vec (1 .. NK);
         begin
            for I in 1 .. NK loop
               V (I) := X (I);
            end loop;
            GEM.Zonal.Set_Meeus_Params (V);
         end Apply_M;

         function Score (X : Real_Vector; Per_Leg : Boolean := False) return Long_Float is
            Tot, W_Tot : Long_Float := 0.0;
         begin
            Apply_M (X);
            for K in 1 .. N_Legs loop
               GEM.Set_Leg ((if Multi_Leg then K else 0));
               declare
                  L : Leg_State renames Legs (K);
                  F : constant Real_Vector :=
                    Calc_Pre_Bessel (Raw_Arr (K).all, D.A.LP, D.B.LPAP, L.P.B, L.P.B.init,
                                     Strict_IDate, IDate, L.SPY_K, Impulse_Only, Imp_Mod12,
                                     Impulse_Exact => Impulse_Exact, Use_LagC => True);
                  M_Buf : Real_Vector (1 .. L.N);
                  Ck, Cnt, Sm, Sd, Mm, Md, SSE, SST : Long_Float := 0.0;
               begin
                  Eval_Leg (L, F, M_Buf, Ck);
                  for I in 1 .. L.N loop
                     if L.Mask (I) > 0.5 then
                        Cnt := Cnt + 1.0; Sm := Sm + M_Buf (I); Sd := Sd + L.Data (I);
                     end if;
                  end loop;
                  Mm := Sm / Cnt; Md := Sd / Cnt;
                  for I in 1 .. L.N loop
                     if L.Mask (I) > 0.5 then
                        SSE := SSE + ((M_Buf (I) - Mm) - (L.Data (I) - Md)) ** 2;
                        SST := SST + (L.Data (I) - Md) ** 2;
                     end if;
                  end loop;
                  Tot := Tot + Wn (L) * (1.0 - SSE / Long_Float'Max (SST, 1.0e-12));
                  W_Tot := W_Tot + Wn (L);
                  if Per_Leg then
                     Ada.Text_IO.Put ("  leg" & K'Img & " r2=" & Fmt (1.0 - SSE / Long_Float'Max (SST, 1.0e-12))
                                      & " cc=" & Fmt (Ck));
                  end if;
               end;
            end loop;
            GEM.Set_Leg (0);
            if Per_Leg then
               Ada.Text_IO.New_Line;
            end if;
            return Tot / Long_Float'Max (W_Tot, 1.0e-12);
         end Score;

         procedure Commit (X : Real_Vector) is
         begin
            Apply_M (X);
            for K in 1 .. N_Legs loop
               GEM.Set_Leg ((if Multi_Leg then K else 0));
               declare
                  L : Leg_State renames Legs (K);
               begin
                  L.F_Cur.all :=
                    Calc_Pre_Bessel (Raw_Arr (K).all, D.A.LP, D.B.LPAP, L.P.B, L.P.B.init,
                                     Strict_IDate, IDate, L.SPY_K, Impulse_Only, Imp_Mod12,
                                     Impulse_Exact => Impulse_Exact, Use_LagC => True);
                  L.F_Zero.all := L.F_Cur.all - L.J.all * Th_Cur;
               end;
            end loop;
            GEM.Set_Leg (0);
         end Commit;

         P0     : constant GEM.Zonal.LF_Vec := GEM.Zonal.Get_Meeus_Params;
         X0, X_S, X_Cur, X_Try, X_Best : Real_Vector (1 .. NK);
         S_Cur, S_Try, S_Best : Long_Float;
         Sigma  : Long_Float := 0.05;
         Stall  : Natural := 0;
         N_Eval : Natural := 0;
         N_Rst  : Natural := 0;
      begin
         if NK = 0 or else Secs <= 0.0 then
            return;
         end if;
         FR.Reset (G, Integer'(GEM.Getenv ("SEED", 1)) * 7919 + 13);
         for K in 1 .. N_Legs loop
            Raw_Arr (K) := new Data_Pairs (1 .. Legs (K).N);
            for I in 1 .. Legs (K).N loop
               Raw_Arr (K) (I) := (Date => Legs (K).T (I), Value => 0.0);
            end loop;
         end loop;
         for I in 1 .. NK loop
            X0 (I) := P0 (P0'First + I - 1);
            X_S (I) := Long_Float'Max (abs X0 (I), 0.05);
         end loop;
         X_Cur := X0; X_Best := X0;
         S_Cur := Score (X0); S_Best := S_Cur;
         Ada.Text_IO.Put_Line ("  meeus search: start score (mean 1-SSE/SST)=" & Fmt (S_Cur) & ", " & Fmt (Secs, 0) & " s");
         while Long_Float (Ada.Calendar.Clock - T0) < Secs loop
            X_Try := X_Cur;
            if U < 0.5 then
               for I in 1 .. NK loop
                  X_Try (I) := X_Cur (I) + Sigma * X_S (I) * Gauss;
               end loop;
            else
               declare
                  M : constant Positive := 1 + Integer (Long_Float'Floor (U * 5.0)) mod 5;
               begin
                  for J in 1 .. M loop
                     declare
                        I : constant Positive := 1 + Integer (Long_Float'Floor (U * Long_Float (NK))) mod NK;
                     begin
                        X_Try (I) := X_Cur (I) + 3.0 * Sigma * X_S (I) * Gauss;
                     end;
                  end loop;
               end;
            end if;
            for I in 1 .. NK loop
               if Meeus_Fixed (I) then
                  X_Try (I) := X_Cur (I);
               end if;
            end loop;
            S_Try := Score (X_Try);
            N_Eval := N_Eval + 1;
            if S_Try > S_Cur then
               X_Cur := X_Try; S_Cur := S_Try;
               Sigma := Long_Float'Min (Sigma * 1.25, 1.0);
               if S_Cur > S_Best + 1.0e-7 then
                  X_Best := X_Cur; S_Best := S_Cur; Stall := 0;
               end if;
            else
               Sigma := Long_Float'Max (Sigma * 0.985, 0.002);
               Stall := Stall + 1;
            end if;
            if Stall > 3000 then                      --  restart around the best, wide
               N_Rst := N_Rst + 1;
               X_Cur := X_Best;
               for I in 1 .. NK loop
                  X_Cur (I) := (if Meeus_Fixed (I) then X_Best (I) else X_Best (I) + 0.15 * X_S (I) * Gauss);
               end loop;
               S_Cur := Score (X_Cur);
               Sigma := 0.05; Stall := 0;
            end if;
            if Long_Float (Ada.Calendar.Clock - T_Lg) > 60.0 then  --  let the windings follow the best forcing
               T_Lg := Ada.Calendar.Clock;
               Commit (X_Best);
               if Do_Per_Leg then
                  for K in 1 .. N_Legs loop
                     Block_B_Leg (K, Th_Cur, 0.10);
                  end loop;
               end if;
               S_Best := Score (X_Best);
               if X_Cur = X_Best then
                  S_Cur := S_Best;
               end if;
            end if;
            if Long_Float (Ada.Calendar.Clock - T_Re) > 120.0 then
               T_Re := Ada.Calendar.Clock;
               Ada.Text_IO.Put_Line ("  meeus search t=" & Fmt (Long_Float (Ada.Calendar.Clock - T0), 0)
                                     & " evals=" & N_Eval'Img & " restarts=" & N_Rst'Img
                                     & " best=" & Fmt (S_Best) & " cur=" & Fmt (S_Cur) & " sigma=" & Fmt (Sigma));
            end if;
         end loop;
         Commit (X_Best);
         if Do_Per_Leg then
            for K in 1 .. N_Legs loop
               Block_B_Leg (K, Th_Cur, 0.10);
            end loop;
         end if;
         Ada.Text_IO.Put_Line ("  meeus search done: evals=" & N_Eval'Img & " best=" & Fmt (Score (X_Best, True)));
         Commit (X_Best);
      end Block_S_Meeus_Search;

      --  Block C (shared mode, LEG_P = Own_None): greedy 1-swap harmonic
      --  screening optimizing mean CC across all N_Legs legs
      procedure Block_C_Harm_Shared (Th_Cur : in Real_Vector) is
         F_Arr : array (1 .. N_Legs) of Vec_Acc;
         Base_CC, Cand_CC, Best_CC : Long_Float;
         Best_Slot, Best_H : Integer;

         function Eval_Shared return Long_Float is
            S : Long_Float := 0.0;
         begin
            for K in 1 .. N_Legs loop
               declare
                  M_Buf : Real_Vector (1 .. Legs (K).N);
                  Ck : Long_Float;
               begin
                  Eval_Leg (Legs (K), F_Arr (K).all, M_Buf, Ck);
                  S := S + Wn (Legs (K)) * Ck;
               end;
            end loop;
            return S / Long_Float (N_Legs);
         end Eval_Shared;
      begin
         for K in 1 .. N_Legs loop
            F_Arr (K) := new Real_Vector'(Legs (K).F_Zero.all + Legs (K).J.all * Th_Cur);
         end loop;
         Base_CC := Eval_Shared;
         for Swap in 1 .. Max_Swaps loop
            Best_CC := Base_CC;
            Best_Slot := 0;
            Best_H := 0;
            for Slot in 1 .. Legs (1).NH loop
               declare
                  Old_H : constant Integer := Legs (1).Harm (Slot);
               begin
                  for H in 2 .. Max_H loop
                     declare
                        Used : Boolean := False;
                     begin
                        for J in 1 .. Legs (1).NH loop
                           if Legs (1).Harm (J) = H then
                              Used := True;
                              exit;
                           end if;
                        end loop;
                        if not Used then
                           for K in 1 .. N_Legs loop
                              Legs (K).Harm (Slot) := H;
                           end loop;
                           Cand_CC := Eval_Shared;
                           if Cand_CC > Best_CC + Min_Gain then
                              Best_CC := Cand_CC;
                              Best_Slot := Slot;
                              Best_H := H;
                           end if;
                        end if;
                     end;
                  end loop;
                  for K in 1 .. N_Legs loop
                     Legs (K).Harm (Slot) := Old_H;
                  end loop;
               end;
            end loop;
            exit when Best_Slot = 0;
            for K in 1 .. N_Legs loop
               Legs (K).Harm (Best_Slot) := Best_H;
            end loop;
            Base_CC := Best_CC;
         end loop;
      end Block_C_Harm_Shared;

      --  Block C: greedy 1-swap harmonic screening on Leg L_Idx
      procedure Block_C_Harm
        (L_Idx : in Positive; Th_Cur : in Real_Vector)
      is
         L : Leg_State renames Legs (L_Idx);
         F_In : constant Real_Vector := L.F_Zero.all + L.J.all * Th_Cur;
         M_Buf : Real_Vector (1 .. L.N);
         Base_CC, Cand_CC : Long_Float;
         Best_CC : Long_Float;
         Best_Slot, Best_H : Integer;
      begin
         Eval_Leg (L, F_In, M_Buf, Base_CC);
         for Swap in 1 .. Max_Swaps loop
            Best_CC := Base_CC;
            Best_Slot := 0;
            Best_H := 0;
            for Slot in 1 .. L.NH loop
               declare
                  Old_H : constant Integer := L.Harm (Slot);
               begin
                  for H in 2 .. Max_H loop
                     declare
                        Used : Boolean := False;
                     begin
                        for J in 1 .. L.NH loop
                           if L.Harm (J) = H then
                              Used := True;
                              exit;
                           end if;
                        end loop;
                        if not Used then
                           L.Harm (Slot) := H;
                           Eval_Leg (L, F_In, M_Buf, Cand_CC);
                           if Cand_CC > Best_CC + Min_Gain then
                              Best_CC := Cand_CC;
                              Best_Slot := Slot;
                              Best_H := H;
                           end if;
                        end if;
                     end;
                  end loop;
                  L.Harm (Slot) := Old_H;
               end;
            end loop;
            exit when Best_Slot = 0;
            L.Harm (Best_Slot) := Best_H;
            Base_CC := Best_CC;
         end loop;
      end Block_C_Harm;

      CC0, CC1 : array (1 .. N_Legs) of Long_Float := (others => 0.0);
      Mean0, Mean1, DL0, DL1 : Long_Float;
      Th_Best : Real_Vector (1 .. NP);
      Step_Cur : Long_Float := Init_Step;
      LStep_Cur : Long_Float := Init_LStep;
   begin
      Ada.Text_IO.Put_Line
        ("REFINE: " & N_Legs'Img & " leg(s), lam=" & Fmt (Lam, 3)
         & ", homotopy=" & Boolean'Image (Do_Homotopy)
         & ", rounds=" & Rounds'Img & ", iters=" & Iters'Img);

      --  1. Build dLOD prior Gram matrix Phi_G from dlod3.dat
      declare
         DL_Dat : constant String := GEM.Getenv ("DLOD_DAT", "../dlod3.dat");
         DL_Raw : constant Data_Pairs := Make_Data (DL_Dat);
         Stride : constant Integer := Integer'Max (1, DL_Raw'Length / 2000);
         N_Sub  : constant Integer := (DL_Raw'Length + Stride - 1) / Stride;
         Sub_T  : Data_Pairs (1 .. N_Sub);
         B_Ptr  : Mat_Acc := new Real_Matrix (1 .. N_Sub, 1 .. NP);
         B_Mat  : Real_Matrix renames B_Ptr.all;
         Unit_AP : Long_Periods_Amp_Phase (1 .. NLP) :=
           (others => (Amplitude => 0.0, Phase => 0.0));
         Y_Len  : constant Long_Float := Year_Length (D.B.Year);
      begin
         for I in 1 .. N_Sub loop
            Sub_T (I) := DL_Raw (DL_Raw'First + (I - 1) * Stride);
         end loop;
         for J in 1 .. NLP loop
            --  For TIDES=POLY, dLOD3.dat constrains sub-annual terms only;
            --  multi-year nodal/perigee terms (Is_Long_Term) stay free of Phi_G.
            if (not In_Tidal_Mask (J))
              or else (GEM.Tidal_Poly.On and then GEM.Tidal_Poly.Is_Long_Term (J))
            then
               for I in 1 .. N_Sub loop
                  B_Mat (I, 2 * J - 1) := 0.0;
                  B_Mat (I, 2 * J)     := 0.0;
               end loop;
            else
               Unit_AP (J) := (Amplitude => 1.0, Phase => 0.0);
               declare
                  T1 : constant Data_Pairs :=
                    Tide_Sum (Template => Sub_T, Constituents => Unit_AP,
                              Periods => D.A.LP, Ref_Time => 0.0, Scaling => 1.0,
                              Cos_Phase => False, Year_Len => Y_Len);
               begin
                  for I in 1 .. N_Sub loop
                     B_Mat (I, 2 * J - 1) := T1 (I).Value;
                  end loop;
               end;
               Unit_AP (J) := (Amplitude => 1.0, Phase => Pi / 2.0);
               declare
                  T2 : constant Data_Pairs :=
                    Tide_Sum (Template => Sub_T, Constituents => Unit_AP,
                              Periods => D.A.LP, Ref_Time => 0.0, Scaling => 1.0,
                              Cos_Phase => False, Year_Len => Y_Len);
               begin
                  for I in 1 .. N_Sub loop
                     B_Mat (I, 2 * J) := T2 (I).Value;
                  end loop;
               end;
               Unit_AP (J) := (Amplitude => 0.0, Phase => 0.0);
            end if;
         end loop;

         --  Mean-center columns and form Phi_G = (1/N_Sub) * B^T B
         for C in 1 .. NP loop
            declare
               S : Long_Float := 0.0;
            begin
               for I in 1 .. N_Sub loop S := S + B_Mat (I, C); end loop;
               S := S / Long_Float (N_Sub);
               for I in 1 .. N_Sub loop B_Mat (I, C) := B_Mat (I, C) - S; end loop;
            end;
         end loop;
         for C1 in 1 .. NP loop
            for C2 in C1 .. NP loop
               declare
                  S : Long_Float := 0.0;
               begin
                  for I in 1 .. N_Sub loop
                     S := S + B_Mat (I, C1) * B_Mat (I, C2);
                  end loop;
                  Phi_G (C1, C2) := S / Long_Float (N_Sub);
                  Phi_G (C2, C1) := Phi_G (C1, C2);
               end;
            end loop;
         end loop;
         Free_Mat (B_Ptr);
      end;

      LPAP_To_Theta (GEM.LTE.LPRef (1 .. NLP), Th_Ref);
      --  Normalize Phi_G so Th_Ref^T * Phi_G * Th_Ref = 1.0 (matches 1 - dLOD_CC scale)
      declare
         Ref_Var : constant Long_Float := Th_Ref * (Phi_G * Th_Ref);
         N5_Ridge : constant Long_Float := GEM.Getenv ("POLY_N5_RIDGE", 0.05);
      begin
         if Ref_Var > 1.0e-24 then
            Phi_G := (1.0 / Ref_Var) * Phi_G;
         end if;
         --  Add light L2 ridge on multi-year N5 terms so they remain free of
         --  the detrended dlod3.dat signal without overfitting short windows.
         if GEM.Tidal_Poly.On and then N5_Ridge > 0.0 then
            for J in 1 .. NLP loop
               if In_Tidal_Mask (J) and then GEM.Tidal_Poly.Is_Long_Term (J) then
                  Phi_G (2 * J - 1, 2 * J - 1) := N5_Ridge;
                  Phi_G (2 * J,     2 * J)     := N5_Ridge;
               end if;
            end loop;
         end if;
      end;
      LPAP_To_Theta (D.B.LPAP, Th_0);
      Th_Best := Th_0;

      for J in 1 .. NLP loop
         if not In_Tidal_Mask (J) then
            Th_0    (2 * J - 1) := 0.0;
            Th_0    (2 * J)     := 0.0;
            Th_Best (2 * J - 1) := 0.0;
            Th_Best (2 * J)     := 0.0;
            Th_Ref  (2 * J - 1) := 0.0;
            Th_Ref  (2 * J)     := 0.0;
            X_Scl   (2 * J - 1) := 1.0e-3;
            X_Scl   (2 * J)     := 1.0e-3;
            Free_M  (2 * J - 1) := False;
            Free_M  (2 * J)     := False;
         else
            declare
               Amp_R : constant Long_Float :=
                 Sqrt (Th_Ref (2 * J - 1) ** 2 + Th_Ref (2 * J) ** 2);
               Amp_0 : constant Long_Float :=
                 Sqrt (Th_0 (2 * J - 1) ** 2 + Th_0 (2 * J) ** 2);
               Sc : constant Long_Float :=
                 (if GEM.Tidal_Poly.On and then GEM.Tidal_Poly.Is_Long_Term (J)
                  then Long_Float'Max (Long_Float'Max (Amp_R, Amp_0), 0.05)
                  else Long_Float'Max (Long_Float'Max (Amp_R, Amp_0), 1.0e-3));
            begin
               X_Scl (2 * J - 1) := Sc;
               X_Scl (2 * J)     := Sc;
               if (not GEM.Tidal_Poly.On) and then Is_Fixed (D.A.LP (J)) then
                  Free_M (2 * J - 1) := False;
                  Free_M (2 * J)     := False;
               else
                  N_Free := N_Free + 2;
               end if;
            end;
         end if;
      end loop;

      --  2. Load each leg and compute exact analytic pre-Bessel Jacobian J
      for K in 1 .. N_Legs loop
         if Multi_Leg then
            GEM.Set_Leg (K);
         else
            GEM.Set_Leg (0);
         end if;
         declare
            Idx_File : constant String := GEM.Getenv ("CLIMATE_INDEX", "nino4.dat");
            SPY_K    : constant Long_Float := GEM.Getenv ("SAMPLING", SPY);
            Raw_Data : constant Data_Pairs := Make_Data (Idx_File);
            N : constant Integer := Raw_Data'Length;
            L : Leg_State renames Legs (K);
            Found : Boolean := False;
            Zero_AP : constant Long_Periods_Amp_Phase (1 .. NLP) :=
              (others => (Amplitude => 0.0, Phase => 0.0));
            Unit_AP : Long_Periods_Amp_Phase (1 .. NLP) := Zero_AP;
            Max_Diff : Long_Float := 0.0;
         begin
            L.N := N;
            L.P := new Shared.Param_S'(D);
            if Multi_Leg then
               Shared.Read_Leg (K, L.P.all, Found, Leg_P);
            end if;
            L.T      := new Real_Vector (1 .. N);
            L.Data   := new Real_Vector (1 .. N);
            L.Mask   := new Real_Vector (1 .. N);
            L.F_Zero := new Real_Vector (1 .. N);
            L.F_Cur  := new Real_Vector (1 .. N);
            L.J      := new Real_Matrix (1 .. N, 1 .. NP);

            for I in 1 .. N loop
               L.T (I)    := Raw_Data (Raw_Data'First + I - 1).Date;
               L.Data (I) := Raw_Data (Raw_Data'First + I - 1).Value;
            end loop;
            if F9_N > 0 then
               Apply_F9_Exact (L.T.all, L.Data.all, F9_N);
            end if;

            L.LW := Long_Float'Max (0.0, GEM.Getenv ("LEG_WEIGHT", 1.0));
            L.N_Train := 0;
            for I in 1 .. N loop
               declare
                  Ti : constant Long_Float := L.T (I);
                  In_Win : constant Boolean := (Ti >= Train_Start and then Ti <= Train_End);
                  Use_Row : constant Boolean :=
                    (L.Data (I) /= 0.0) and then (if Exclude_On then not In_Win else In_Win);
               begin
                  if Use_Row then
                     L.Mask (I) := 1.0;
                     L.N_Train := L.N_Train + 1;
                  else
                     L.Mask (I) := 0.0;
                  end if;
               end;
            end loop;
            L.Acc_Ref := L.T (1);
            L.SPY_K   := SPY_K;
            L.NM      := Integer'Min (GEM.Getenv ("NM", NM_Cfg), NLT);
            L.NH      := Count_NH_Str (GEM.Getenv ("NH", "1"));
            L.IR_Lag  :=
              (if IR_Lag_Env > 0 then IR_Lag_Env
               else Integer'Max (1, Integer (SPY_K)));
            L.Diff_Lag := Integer'Max (0, GEM.Getenv ("LEG_DIFF", 0));
            L.HP_K := (if Integer'(GEM.Getenv ("LEG_LP", 0)) > 0 then -Integer'(GEM.Getenv ("LEG_LP", 0))   -- LEG_LP: low-pass
                       else Integer'Max (0, GEM.Getenv ("LEG_HP", 0)));
            L.CW_On   := (L.P.CW1 /= 0.0);
            L.CW_Freq :=
              Year_Length (L.P.B.Year) / (GEM.LTE.Draconic / 2.0)
              - Long_Float'Floor (Year_Length (L.P.B.Year) / (GEM.LTE.Draconic / 2.0));
            L.Ann_Freq := L.P.AnnF;
            L.ImpA := L.P.B.ImpA; L.ImpB := L.P.B.ImpB;
            L.BesK := L.P.B.besK; L.Offs := L.P.B.Offset;
            L.BG   := L.P.B.bg;   L.BG2  := L.P.B.bg2;
            L.IR   := (if L.Diff_Lag > 0 then 0.0 else L.P.B.IR);
            for J in 1 .. L.NM loop
               L.LT (J) := L.P.B.LT (J);
            end loop;
            L.Harm := L.P.C;

            --  Exact baseline forcing F_Cur (with real lagC & init) + 104-column
            --  analytic J (with lagC=0, init=0); F_Zero := F_Cur - J * Th_0 so
            --  F_Zero + J * Th = F_Cur + J * (Th - Th_0) is exact locally!
            L.F_Cur.all :=
              Calc_Pre_Bessel (Raw_Data, D.A.LP, D.B.LPAP, L.P.B, L.P.B.init,
                               Strict_IDate, IDate, SPY_K, Impulse_Only, Imp_Mod12,
                               Impulse_Exact => Impulse_Exact, Use_LagC => True);
            for J in 1 .. NLP loop
               if not In_Tidal_Mask (J) then
                  for I in 1 .. N loop
                     L.J (I, 2 * J - 1) := 0.0;
                     L.J (I, 2 * J)     := 0.0;
                  end loop;
               else
                  Unit_AP (J) := (Amplitude => 1.0, Phase => 0.0);
                  declare
                     C1 : constant Real_Vector :=
                       Calc_Pre_Bessel (Raw_Data, D.A.LP, Unit_AP, L.P.B, 0.0,
                                        Strict_IDate, IDate, SPY_K, Impulse_Only, Imp_Mod12,
                                        Impulse_Exact => Impulse_Exact, Use_LagC => False);
                  begin
                     for I in 1 .. N loop L.J (I, 2 * J - 1) := C1 (I); end loop;
                  end;
                  Unit_AP (J) := (Amplitude => 1.0, Phase => Pi / 2.0);
                  declare
                     C2 : constant Real_Vector :=
                       Calc_Pre_Bessel (Raw_Data, D.A.LP, Unit_AP, L.P.B, 0.0,
                                        Strict_IDate, IDate, SPY_K, Impulse_Only, Imp_Mod12,
                                        Impulse_Exact => Impulse_Exact, Use_LagC => False);
                  begin
                     for I in 1 .. N loop L.J (I, 2 * J) := C2 (I); end loop;
                  end;
                  Unit_AP (J) := (Amplitude => 0.0, Phase => 0.0);
               end if;
            end loop;

            L.F_Zero.all := L.F_Cur.all - L.J.all * Th_0;

            --  Verify analytic J via a 1e-4 perturbation spot-check on col 1
            declare
               Th_P : Real_Vector := Th_0;
               AP_P : Long_Periods_Amp_Phase := D.B.LPAP;
               H_Sc : constant Long_Float := 1.0e-4;
               M_Buf : Real_Vector (1 .. N);
            begin
               Th_P (1) := Th_0 (1) + H_Sc;
               Theta_To_LPAP (Th_P, AP_P);
               declare
                  F_Pert : constant Real_Vector :=
                    Calc_Pre_Bessel (Raw_Data, D.A.LP, AP_P, L.P.B, L.P.B.init,
                                     Strict_IDate, IDate, SPY_K, Impulse_Only, Imp_Mod12,
                                     Impulse_Exact => Impulse_Exact, Use_LagC => True);
                  F_Lin  : constant Real_Vector := L.F_Zero.all + L.J.all * Th_P;
               begin
                  for I in 1 .. N loop
                     Max_Diff := Long_Float'Max (Max_Diff, abs (F_Pert (I) - F_Lin (I)) / H_Sc);
                  end loop;
               end;
               Eval_Leg (L, L.F_Cur.all, M_Buf, CC0 (K));
            end;
            if K = 1 then
               Ada.Text_IO.Put_Line
                 ("  analytic J verified (leg 1 spot-check max diff = "
                  & Fmt (Max_Diff, 9) & ")");
            end if;
         end;
      end loop;
      GEM.Set_Leg (0);

      Mean0 := 0.0;
      for K in 1 .. N_Legs loop Mean0 := Mean0 + Wn (Legs (K)) * CC0 (K); end loop;
      Mean0 := Mean0 / Long_Float (N_Legs);
      DL0 := DLOD_CC (Th_0);
      Ada.Text_IO.Put_Line
        ("  baseline mean=" & Fmt (Mean0) & " dLOD=" & Fmt (DL0)
         & "  [" & Fmt (Long_Float (Ada.Calendar.Clock - T_Start), 2) & " s]");

      --  2b. Optional global search over the Meeus constants (REFINE_MEEUS_SEARCH seconds)
      if Meeus_Search > 0.0 then
         Block_S_Meeus_Search (Th_Best, Meeus_Search);
      end if;

      --  3. Optional coarse-to-fine FWI homotopy
      if Do_Homotopy then
         if Do_Meeus then
            declare
               M_Lams  : constant array (1 .. 3) of Long_Float :=
                 (Long_Float'Max (Meeus_Lam * 50.0, 0.5),
                  Long_Float'Max (Meeus_Lam * 10.0, 0.1),
                  Meeus_Lam);
               M_Steps : constant array (1 .. 3) of Long_Float :=
                 (Meeus_Step * 0.5, Meeus_Step * 0.75, Meeus_Step);
            begin
               for St in M_Lams'Range loop
                  Block_M_Meeus (Th_Best, M_Lams (St), M_Steps (St), Integer'Max (3, Iters / 2));
                  if Do_Per_Leg then
                     if Multi_Leg and then Leg_P = Shared.Own_None then
                        Block_B_Shared (Th_Best, LStep_Cur);
                     else
                        for K in 1 .. N_Legs loop
                           Block_B_Leg (K, Th_Best, LStep_Cur);
                        end loop;
                     end if;
                  end if;
                  Ada.Text_IO.Put_Line
                    ("  meeus homotopy stage" & St'Img & " (lam=" & Fmt (M_Lams (St), 4)
                     & "): mean=" & Fmt (Eval_Mean_CC (Th_Best))
                     & "  [" & Fmt (Long_Float (Ada.Calendar.Clock - T_Start), 2) & " s]");
               end loop;
            end;
         elsif not Lpap_Inert then
            declare
               K_Stages : constant array (1 .. 3) of Long_Float := (0.35, 0.90, 2.50);
               S_Stages : constant array (1 .. 3) of Long_Float := (3.0,  2.5,  2.0);
            begin
               for St in K_Stages'Range loop
                  Block_A_GN (Th_Best, H_Lam, S_Stages (St), Iters, Kmax => K_Stages (St));
                  Ada.Text_IO.Put_Line
                    ("  homotopy stage" & St'Img & " (|k|<=" & Fmt (K_Stages (St), 2)
                     & ", lam=" & Fmt (H_Lam, 2) & "): full-spec mean="
                     & Fmt (Eval_Mean_CC (Th_Best)) & " dLOD=" & Fmt (DLOD_CC (Th_Best)));
               end loop;
            end;
         end if;
      end if;

      --  4. Alternating Block C (harm) + Block A (lpap) / Block M (meeus) + Block B (per-leg / shared)
      for Rnd in 1 .. Rounds loop
         if Do_Harm then
            if Multi_Leg and then Leg_P = Shared.Own_None then
               Block_C_Harm_Shared (Th_Best);
            else
               for K in 1 .. N_Legs loop
                  Block_C_Harm (K, Th_Best);
               end loop;
            end if;
         end if;

         declare
            Pre_M : constant Long_Float := Eval_Mean_CC (Th_Best);
         begin
            if Freeze_Manifold then
               null;
            elsif Do_Meeus then
               Block_M_Meeus (Th_Best, Meeus_Lam, Meeus_Step, Integer'Max (4, Iters / 2));
            elsif not Lpap_Inert then
               Block_A_GN (Th_Best, Lam, Step_Cur, Iters);
            end if;
            if Do_Per_Leg then
               if Multi_Leg and then Leg_P = Shared.Own_None then
                  Block_B_Shared (Th_Best, LStep_Cur);
               else
                  for K in 1 .. N_Legs loop
                     Block_B_Leg (K, Th_Best, LStep_Cur);
                  end loop;
               end if;
            end if;
            if Leg_Dyn then
               for K in 1 .. N_Legs loop
                  Block_D_Leg_Dyn (K, Th_Best, Leg_Dyn_Lam);
               end loop;
            end if;
            Mean1 := Eval_Mean_CC (Th_Best);
            if Mean1 > Pre_M then
               Step_Cur  := Long_Float'Min (Step_Cur * 1.5, 2.0);
               LStep_Cur := Long_Float'Min (LStep_Cur * 1.5, 0.25);
            else
               Step_Cur  := Long_Float'Max (Step_Cur * 0.5, 0.02);
               LStep_Cur := Long_Float'Max (LStep_Cur * 0.5, 0.005);
            end if;
            Ada.Text_IO.Put_Line
              ("  round" & Rnd'Img & ": mean " & Fmt (Pre_M) & " -> " & Fmt (Mean1)
               & " dLOD=" & Fmt (DLOD_CC (Th_Best))
               & "  [" & Fmt (Long_Float (Ada.Calendar.Clock - T_Start), 2) & " s]");
         end;
      end loop;

      --  4b. Optional 1D coordinate tune of per-leg Ann_Freq (REFINE_ANNF=TRUE)
      if Tune_AnnF then
         for K in 1 .. N_Legs loop
            declare
               L      : Leg_State renames Legs (K);
               F      : constant Real_Vector := L.F_Zero.all + L.J.all * Th_Best;
               M      : Real_Vector (1 .. L.N);
               Best_F : Long_Float := L.Ann_Freq;
               Best_C : Long_Float;
               C_Try  : Long_Float;
               Step_F : Long_Float := 0.002;
            begin
               Eval_Leg (L, F, M, Best_C);
               --  Coarse scan across [0.980, 1.020] in 0.002 steps, then refine
               for S in -10 .. 10 loop
                  L.Ann_Freq := 1.0 + Long_Float (S) * 0.002;
                  Eval_Leg (L, F, M, C_Try);
                  if C_Try > Best_C then
                     Best_C := C_Try;
                     Best_F := L.Ann_Freq;
                  end if;
               end loop;
               --  Local bisection polish down to 1e-4 /yr
               for It in 1 .. 5 loop
                  Step_F := Step_F * 0.5;
                  for Dir in -1 .. 1 loop
                     if Dir /= 0 then
                        L.Ann_Freq := Best_F + Long_Float (Dir) * Step_F;
                        Eval_Leg (L, F, M, C_Try);
                        if C_Try > Best_C then
                           Best_C := C_Try;
                           Best_F := L.Ann_Freq;
                        end if;
                     end if;
                  end loop;
               end loop;
               L.Ann_Freq := Best_F;
               Ada.Text_IO.Put_Line
                 ("  leg" & K'Img & " tuned annF=" & Fmt (Best_F, 5)
                  & " -> CC=" & Fmt (Best_C));
            end;
         end loop;
      end if;

      --  5. Final scores and apply
      Mean1 := 0.0;
      for K in 1 .. N_Legs loop
         declare
            L : Leg_State renames Legs (K);
            F : constant Real_Vector := L.F_Zero.all + L.J.all * Th_Best;
            M : Real_Vector (1 .. L.N);
         begin
            Eval_Leg (L, F, M, CC1 (K));
            Mean1 := Mean1 + Wn (L) * CC1 (K);
         end;
      end loop;
      Mean1 := Mean1 / Long_Float (N_Legs);
      DL1 := DLOD_CC (Th_Best);

      Ada.Text_IO.Put ("REFINE per-leg:");
      for K in 1 .. N_Legs loop
         Ada.Text_IO.Put (" " & Fmt (CC0 (K)) & "->" & Fmt (CC1 (K)));
      end loop;
      Ada.Text_IO.New_Line;
      Ada.Text_IO.Put_Line
        ("REFINE summary: mean " & Fmt (Mean0) & " -> " & Fmt (Mean1)
         & "; dLOD " & Fmt (DL0) & " -> " & Fmt (DL1)
         & "  [total " & Fmt (Long_Float (Ada.Calendar.Clock - T_Start), 2) & " s]");

      if Do_Apply and then Mean1 > Mean0 then
         Theta_To_LPAP (Th_Best, D.B.LPAP);
         --  Update leg 1 scalars on primary D
         D.B.ImpA := Legs (1).ImpA; D.B.ImpB := Legs (1).ImpB;
         D.B.besK := (if Besk_Tie and then Legs (1).BesK /= 0.0
                      then Legs (1).LT (Legs (1).NM) else Legs (1).BesK);
         D.B.Offset := Legs (1).Offs;
         D.B.bg   := Legs (1).BG;   D.B.IR := Legs (1).IR;
         for J in 1 .. Legs (1).NM loop
            D.B.LT (J) := Legs (1).LT (J);
         end loop;
         D.C := Legs (1).Harm;
         D.AnnF := Legs (1).Ann_Freq;

         if Ada.Directories.Exists ("lt.exe.p") then
            Ada.Directories.Copy_File ("lt.exe.p", "lt.exe.p.pre_refine");
         end if;
         Shared.Save (D);

         if Multi_Leg and then Leg_P /= Shared.Own_None then
            for K in 1 .. N_Legs loop
               declare
                  L : Leg_State renames Legs (K);
                  Img : constant String :=
                    Ada.Strings.Fixed.Trim (Integer'Image (K), Ada.Strings.Both);
                  Fn : constant String := "lt.exe.p." & Img;
               begin
                  if Ada.Directories.Exists (Fn) then
                     Ada.Directories.Copy_File (Fn, Fn & ".pre_refine");
                  end if;
                  Theta_To_LPAP (Th_Best, L.P.B.LPAP);
                  L.P.B.ImpA := L.ImpA; L.P.B.ImpB := L.ImpB;
                  L.P.B.besK := (if Besk_Tie and then L.BesK /= 0.0
                                 then L.LT (L.NM) else L.BesK);
                  L.P.B.Offset := L.Offs;
                  L.P.B.bg   := L.BG;   L.P.B.IR := L.IR;
                  for J in 1 .. L.NM loop
                     L.P.B.LT (J) := L.LT (J);
                  end loop;
                  L.P.C := L.Harm;
                  L.P.AnnF := L.Ann_Freq;
                  Shared.Write_Leg (K, L.P.all, Leg_P);
               end;
            end loop;
         end if;
         Ada.Text_IO.Put_Line ("REFINE applied: updated lt.exe.p (backups *.pre_refine)");
      end if;
   end Run;

end GEM.LTE.Primitives.Refine;
