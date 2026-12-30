module Kuiper.Float8E8M0

open Kuiper.Sized

inline_for_extraction noextract
val t : Type0

inline_for_extraction noextract
val to_bits : t -> UInt8.t
inline_for_extraction noextract
val of_bits : UInt8.t -> t

val to_bits_of_bits (b : UInt8.t)
  : Lemma (to_bits (of_bits b) == b) [SMTPat (to_bits (of_bits b))]
val of_bits_to_bits (x : t)
  : Lemma (of_bits (to_bits x) == x) [SMTPat (of_bits (to_bits x))]

inline_for_extraction noextract
instance val is_sized : sized t

(* The value of a non-NaN scale. *)
let value (x : t{to_bits x <> 255uy}) : FStar.Math.Pow.rpos =
  FStar.Math.Pow.exp2 (FStar.Real.of_int (UInt8.v (to_bits x) - 127))

val lem_sizeof () : Lemma (Sized.size #t == 1sz)
