module Kuiper.Float8E8M0.Base

(* All assumptions about FP8 E8M0 (OCP E8M0 scale, CUDA __nv_fp8_e8m0).

   An unsigned power of two: bits b encode 2^(b-127), and 0xFF is NaN.
   There is no zero and no sign, so this is a storage type with casts
   (Kuiper.Float.Casts), not a [scalar]. *)

new
val t : Type0

val to_bits : t -> UInt8.t
val of_bits : UInt8.t -> t
val to_bits_of_bits : (b : UInt8.t) ->
    Lemma (to_bits (of_bits b) == b) [SMTPat (to_bits (of_bits b))]
val of_bits_to_bits : (x : t) ->
    Lemma (of_bits (to_bits x) == x) [SMTPat (of_bits (to_bits x))]
