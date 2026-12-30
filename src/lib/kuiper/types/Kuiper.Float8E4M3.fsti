module Kuiper.Float8E4M3

open Kuiper.Floating.Base
open Kuiper.Approximates.Base

inline_for_extraction noextract
val t : Type0

inline_for_extraction noextract
instance val is_floating : floating t

instance val is_real_like : real_like t
instance val is_floating_real_like : floating_real_like t

inline_for_extraction noextract
val to_bits : t -> UInt8.t
inline_for_extraction noextract
val of_bits : UInt8.t -> t

val to_bits_of_bits (b : UInt8.t)
  : Lemma (to_bits (of_bits b) == b) [SMTPat (to_bits (of_bits b))]
val of_bits_to_bits (x : t)
  : Lemma (of_bits (to_bits x) == x) [SMTPat (of_bits (to_bits x))]

val lem_sizeof () : Lemma (Sized.size #t == 1sz)
