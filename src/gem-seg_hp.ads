--  LEG_HP K: segment-aware high-pass, x(i) - mean (x (i-h .. i-h+K-1)), h = K/2, with the
--  window clamped (edge-padded) inside the segment holding i. Segments are split at
--  Start (IDATE) and Split (TRAIN_END): no window mixes the pre-IDATE transient, training
--  and held-out samples. Rows before Start are set to 0 (like the first L rows of LEG_DIFF). Linear, so
--  applying it to every basis column and to the model output is exact. The data file of a
--  LEG_HP leg must hold the same transform of the raw index (run_multi.py seg_hp).
--  LEG_LP K: the complementary low-pass (the window mean itself); passed as K_Signed = -K.
--  HP + LP = identity on every in-segment row, so an HP and an LP twin split the signal.
package GEM.Seg_HP is
   type Vec is array (Positive range <>) of Long_Float;
   procedure Apply (X : in out Vec; T : in Vec; K_Signed : in Integer; Split : in Long_Float;
                    Start : in Long_Float := Long_Float'First);
end GEM.Seg_HP;
