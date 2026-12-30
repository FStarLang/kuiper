module Kuiper.Float8E8M0

open Kuiper.Sized

let t = Kuiper.Float8E8M0.Base.t

inline_for_extraction noextract
let to_bits = Kuiper.Float8E8M0.Base.to_bits
inline_for_extraction noextract
let of_bits = Kuiper.Float8E8M0.Base.of_bits

let to_bits_of_bits b = Kuiper.Float8E8M0.Base.to_bits_of_bits b
let of_bits_to_bits x = Kuiper.Float8E8M0.Base.of_bits_to_bits x

(* The default is 2^0 = 1. *)
inline_for_extraction noextract
instance is_sized : sized t = { size = 1sz; default = of_bits 127uy }

let lem_sizeof () = ()
