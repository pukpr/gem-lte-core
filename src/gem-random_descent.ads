generic
   with function Fixed (Value : in Long_Float) return Boolean is <>;
   Set_Range : in Positive;
   Harmonic_Range : in Positive;
package GEM.Random_Descent is

   -- Instantiated with an array, i.e set of floats
   -- any values in Fixed are not modified

   type LF_Array is
     array
       (Positive range <>) of Long_Float; -- this could be in generic formal

   -- This is essentially a gradient descent probe, with a step length that has
   -- a damped exponential PDF, i.e Markov. So it does +/- random steps that
   -- are scaled by the Spread parameter.
   procedure Markov
     (Set : in out LF_Array;  -- Randomly selects from param set
      Ref : out LF_Array;     -- returns the unchanged set
      Spread : in Long_Float;
      Cal : in LF_Array);     -- Calibrated starting point

   procedure Markov
     (Value : in out Long_Float;  -- Randomly selects from param set
      Ref : out Long_Float;     -- returns the unchanged set
      Spread : in Long_Float;
      Cal : in Long_Float);

   procedure Dump (Set : in LF_Array);

   procedure Random_Harmonic (Index : in out Positive; Ref : out Positive);
   procedure Random_Harmonic (Index : in out Ns; Ref : out Ns);

   --  Unconditional harmonic redraw: unlike Random_Harmonic (which only
   --  mutates probabilistically — gated by FLIP/FIX, meant for the search's
   --  own periodic exploration), this always draws a fresh multiplier from
   --  2 .. Harmonic_Range. For correctness-recovery use (e.g. escaping a
   --  harmonic that collides with a base period), where the caller needs a
   --  guaranteed change, not a "maybe" one.
   procedure Force_Harmonic (Index : out Positive);

   -- Random number generator reset, otherwise it will start from fixed seed
   procedure Reset;

   --  Indices Lo .. Hi of Set are never picked by Markov (default none). Used to keep the search off
   --  parameters that cannot change the result, e.g. the lpap table under TIDES=MEEUS_*.
   procedure Set_Skip (Lo, Hi : Natural);

   function Small_Random (Last : in Long_Float) return Long_Float;

   --  Snap Value to whichever entry of Candidates it is closest to. Used
   --  to constrain a specific slice of the search (e.g. the ltep/winding
   --  entries) to a caller-supplied canonical set -- backbone harmonics
   --  and subharmonics -- WITHOUT changing Markov itself (which stays
   --  generic/unconstrained for every other parameter). Candidates must
   --  be non-empty; Value is returned unchanged if it is.
   function Nearest_In_Set
     (Value : in Long_Float; Candidates : in LF_Array) return Long_Float;

end GEM.Random_Descent;
