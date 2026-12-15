module Kuiper.Float8E4M3

open FStar.Tactics.Typeclasses { solve }
open Kuiper.Sized
open Kuiper.Canonical
open Kuiper.Scalars.Base
open Kuiper.Floating.Base
open Kuiper.Approximates.Base

open Kuiper.Float8E4M3.Base

let t = Float8E4M3.Base.t

inline_for_extraction noextract
instance is_sized : sized t = { size = 1sz; default = zero }

assume CanonicalSized : canonical is_sized

inline_for_extraction noextract
instance _ : scalar t = {
  is_sized = solve;
  add; mul; zero; one; lt; lte; eq;
}

inline_for_extraction noextract
instance is_floating : floating t = {
  is_scalar = solve;
  neg; sub; div; bit_eq;
  of_int; of_literal; of_int_zero; of_int_one;
  kind; is_zero;
  largest; infinity;
  kind_one; kind_zero; kind_largest; kind_infinity;
  zero_is_zero; one_is_nonzero;
  fexp; flog; sqrt; rsqrt; sin; cos; tan; asin; acos; atan;
  sinh; cosh; tanh; ceil; floor; round; fabs; erf; log2;
  log10; exp2; pow; atan2; fmin; fmax; fmod; copysign;
  fma;
}

(* Approximation semantics is assumed. *)
instance is_real_like          : real_like t = magic()
instance is_floating_real_like : floating_real_like t = magic()

inline_for_extraction noextract
let to_bits = Kuiper.Float8E4M3.Base.to_bits
inline_for_extraction noextract
let of_bits = Kuiper.Float8E4M3.Base.of_bits

let to_bits_of_bits b = Kuiper.Float8E4M3.Base.to_bits_of_bits b
let of_bits_to_bits x = Kuiper.Float8E4M3.Base.of_bits_to_bits x

let lem_sizeof () = ()
