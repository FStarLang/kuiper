module Kuiper.Float32

#lang-pulse

open Pulse.Lib.Core
open Kuiper.Locs
open Kuiper.Floating.Base
open Kuiper.Approximates.Base
open Kuiper.Real
open Kuiper.Float.Realops
module Sqrt = FStar.Math.Sqrt
module Pow = FStar.Math.Pow
module Trig = Kuiper.Real.Trigonometry

inline_for_extraction noextract
val t : Type0

inline_for_extraction noextract
instance val is_floating : floating t

instance val is_real_like : real_like t
instance val is_floating_real_like : floating_real_like t

(* Exact comparison laws inherited from the trusted native binary32 interface. *)
val lt_ordered (x y : t)
  : Lemma
      (requires lt x y)
      (ensures ~(NaN? (kind x)) /\ ~(NaN? (kind y)))

val lt_transitive (x y z : t)
  : Lemma
      (requires lt x y /\ lt y z)
      (ensures lt x z)

inline_for_extraction noextract
val fexpm1 : t -> t
val fexpm1_models (x:t) (r:real)
  : Lemma (requires v_approximates x r)
          (ensures v_approximates (fexpm1 x) (r_expm1 r))
          [SMTPat (fexpm1 x); SMTPat (v_approximates x r)]

inline_for_extraction noextract
val flog1p : t -> t
val flog1p_models (x:t) (r:real{r >. 0.0R -. 1.0R})
  : Lemma (requires v_approximates x r)
          (ensures v_approximates (flog1p x) (r_log1p r))
          [SMTPat (flog1p x); SMTPat (v_approximates x r)]

(* GPU-only operations with explicit rounding and flush-to-zero behavior.
   As for the other floating operations, the checked real approximation
   contracts do not model rounding, FTZ, or numerical error bounds. *)
noextract
fn add_rn_ftz (x y : t)
  preserves gpu
  returns result : t
  ensures pure (
    forall (xr yr : real).
      v_approximates x xr /\ v_approximates y yr ==>
      v_approximates result (r_add xr yr))

noextract
fn fma_rn_ftz (x y z : t)
  preserves gpu
  returns result : t
  ensures pure (
    forall (xr yr zr : real).
      v_approximates x xr /\ v_approximates y yr /\ v_approximates z zr ==>
      v_approximates result (r_fma xr yr zr))

noextract
fn mul_rn_ftz (x y : t)
  preserves gpu
  returns result : t
  ensures pure (
    forall (xr yr : real).
      v_approximates x xr /\ v_approximates y yr ==>
      v_approximates result (r_mul xr yr))

noextract
fn exp2_approx_ftz (x : t)
  preserves gpu
  returns result : t
  ensures pure (
    forall (xr : real).
      v_approximates x xr ==>
      v_approximates result (r_exp2 xr))

noextract
fn rcp_approx_ftz (x : t)
  preserves gpu
  returns result : t
  ensures pure (
    forall (xr : real{xr =!= 0.0R}).
      v_approximates x xr ==>
      v_approximates result (r_rcp xr))

noextract
fn rsqrt_approx_ftz (x : t)
  preserves gpu
  returns result : t
  ensures pure (
    forall (xr : Sqrt.rpos).
      v_approximates x xr ==>
      v_approximates result (r_rsqrt xr))

(* Flush-to-zero, as done by PTX .ftz instructions and by CUDA code compiled
   with -ftz=true (implied by --use_fast_math): subnormals become zero of the
   same sign and other values are unchanged. Like the FTZ arithmetic above,
   flushing is a rounding effect, so the ideal value is kept. *)
noextract
val flush_ftz : t -> t

val flush_ftz_models (x : t) (r : real)
  : Lemma (requires v_approximates x r)
          (ensures v_approximates (flush_ftz x) r)
          [SMTPat (flush_ftz x); SMTPat (v_approximates x r)]

(* FTZ comparisons and min/max flush their operands (and, for min/max, the
   result) before the ordinary operation, matching setp.*.ftz.f32 and
   min/max.ftz.f32 bitwise. *)
noextract
let lt_ftz (x y : t) : bool = lt (flush_ftz x) (flush_ftz y)

noextract
let lte_ftz (x y : t) : bool = lte (flush_ftz x) (flush_ftz y)

noextract
let eq_ftz (x y : t) : bool = eq (flush_ftz x) (flush_ftz y)

noextract
let fmax_ftz (x y : t) : t = flush_ftz (fmax (flush_ftz x) (flush_ftz y))

noextract
let fmin_ftz (x y : t) : t = flush_ftz (fmin (flush_ftz x) (flush_ftz y))

val fmax_ftz_models (x y : t) (xr yr : real)
  : Lemma (requires v_approximates x xr /\ v_approximates y yr)
          (ensures v_approximates (fmax_ftz x y) (r_fmax xr yr))
          [SMTPat (fmax_ftz x y); SMTPat (v_approximates x xr);
           SMTPat (v_approximates y yr)]

val fmin_ftz_models (x y : t) (xr yr : real)
  : Lemma (requires v_approximates x xr /\ v_approximates y yr)
          (ensures v_approximates (fmin_ftz x y) (r_fmin xr yr))
          [SMTPat (fmin_ftz x y); SMTPat (v_approximates x xr);
           SMTPat (v_approximates y yr)]

(* Compare-and-select min/max with FTZ comparisons, as in CUDA compiled with
   --use_fast_math: `lt_ftz(y, x) ? y : x`. The selected operand is returned
   unflushed, so the bits are exactly those of the conditional (see the
   *_bit_eq laws). A plain conditional keeps the selected operand's own ideal
   value, which need not be the real minimum: a flushed comparison may pick
   the larger of two subnormals. Like fmin_ftz, these operations treat that
   choice as rounding and approximate the real min/max. *)
noextract
val select_min_ftz : t -> t -> t      (* lt_ftz y x ? y : x *)

noextract
val select_min_lte_ftz : t -> t -> t  (* lte_ftz y x ? y : x *)

noextract
val select_max_ftz : t -> t -> t      (* lt_ftz x y ? y : x *)

noextract
val select_max_lte_ftz : t -> t -> t  (* lte_ftz x y ? y : x *)

val select_min_ftz_bit_eq (x y : t)
  : Lemma (bit_eq (select_min_ftz x y) (if lt_ftz y x then y else x))
          [SMTPat (select_min_ftz x y)]

val select_min_lte_ftz_bit_eq (x y : t)
  : Lemma (bit_eq (select_min_lte_ftz x y) (if lte_ftz y x then y else x))
          [SMTPat (select_min_lte_ftz x y)]

val select_max_ftz_bit_eq (x y : t)
  : Lemma (bit_eq (select_max_ftz x y) (if lt_ftz x y then y else x))
          [SMTPat (select_max_ftz x y)]

val select_max_lte_ftz_bit_eq (x y : t)
  : Lemma (bit_eq (select_max_lte_ftz x y) (if lte_ftz x y then y else x))
          [SMTPat (select_max_lte_ftz x y)]

val select_min_ftz_models (x y : t) (xr yr : real)
  : Lemma (requires v_approximates x xr /\ v_approximates y yr)
          (ensures v_approximates (select_min_ftz x y) (r_fmin xr yr))
          [SMTPat (select_min_ftz x y); SMTPat (v_approximates x xr);
           SMTPat (v_approximates y yr)]

val select_min_lte_ftz_models (x y : t) (xr yr : real)
  : Lemma (requires v_approximates x xr /\ v_approximates y yr)
          (ensures v_approximates (select_min_lte_ftz x y) (r_fmin xr yr))
          [SMTPat (select_min_lte_ftz x y); SMTPat (v_approximates x xr);
           SMTPat (v_approximates y yr)]

val select_max_ftz_models (x y : t) (xr yr : real)
  : Lemma (requires v_approximates x xr /\ v_approximates y yr)
          (ensures v_approximates (select_max_ftz x y) (r_fmax xr yr))
          [SMTPat (select_max_ftz x y); SMTPat (v_approximates x xr);
           SMTPat (v_approximates y yr)]

val select_max_lte_ftz_models (x y : t) (xr yr : real)
  : Lemma (requires v_approximates x xr /\ v_approximates y yr)
          (ensures v_approximates (select_max_lte_ftz x y) (r_fmax xr yr))
          [SMTPat (select_max_lte_ftz x y); SMTPat (v_approximates x xr);
           SMTPat (v_approximates y yr)]

val pow_approx
  (x y : t)
  (xr : Pow.rpos)
  (yr : real)
  : Lemma
      (requires v_approximates x xr /\ v_approximates y yr)
      (ensures v_approximates (pow x y) (Pow.pow xr yr))

val sin_approx
  (x : t)
  (xr : real)
  : Lemma
      (requires v_approximates x xr)
      (ensures v_approximates (sin x) (Trig.sin xr))

val cos_approx
  (x : t)
  (xr : real)
  : Lemma
      (requires v_approximates x xr)
      (ensures v_approximates (cos x) (Trig.cos xr))

val lem_sizeof () : Lemma (Sized.size #t == 4sz)
