module Kuiper.Float8E4M3.Base

(* All assumptions about FP8 E4M3 (OCP float8_e4m3fn, CUDA __nv_fp8_e4m3).

   CUDA has no FP8 arithmetic: every operation converts to float, computes
   there, and converts back with round-to-nearest-even and saturation to
   the largest finite value (__NV_SATFINITE), as the __nv_fp8_e4m3
   constructors do. [neg] flips the sign bit.

   E4M3 has no infinity. [infinity] is 448, the value the saturating
   conversion gives for +inf; [kind infinity == Infinite] is only a label
   so that the [floating] laws stay uniform across types. *)

open Kuiper.Floating.Base

new
val t : Type0

(* The 8-bit representation. *)
val to_bits : t -> UInt8.t
val of_bits : UInt8.t -> t
val to_bits_of_bits : (b : UInt8.t) ->
    Lemma (to_bits (of_bits b) == b) [SMTPat (to_bits (of_bits b))]
val of_bits_to_bits : (x : t) ->
    Lemma (of_bits (to_bits x) == x) [SMTPat (of_bits (to_bits x))]

val zero : t
val one : t

val add : t -> t -> t
val mul : t -> t -> t

val lt : t -> t -> bool
val lte : t -> t -> bool
val eq : t -> t -> bool
inline_for_extraction let ieee_eq = eq
val bit_eq : t -> t -> bool

val neg : t -> t
val sub : t -> t -> t
val div : t -> t -> t

val of_int       : Int64.t -> t
val of_int_zero  : squash (of_int 0L == zero)
val of_int_one   : squash (of_int 1L == one)

(* Float literal from a string. Must be called with a concrete string;
   replaced during extraction with the corresponding C constant. *)
val of_literal : string -> t

val kind : t -> fkind
val is_zero : t -> GTot bool

val largest : t
val infinity : t

val kind_one      : squash (kind one == Finite)
val kind_zero     : squash (kind zero == Finite)
val kind_largest  : squash (kind largest  == Finite)
val kind_infinity : squash (kind infinity == Infinite)
val zero_is_zero : squash (is_zero zero)
val one_is_nonzero : squash (~(is_zero one))

val bit_eq_spec : (x:t) -> (y:t) ->
    Lemma (bit_eq x y <==> x == y)
          [SMTPat (bit_eq x y)]

val is_zero_spec : (x:t) ->
    Lemma (requires is_zero x)
          (ensures kind x == Finite)
          [SMTPat (is_zero x)]

val eq_spec : (x : t) -> (y : t) ->
    Lemma (eq x y <==>
      (~(NaN? (kind x)) /\ ~(NaN? (kind y)) /\
       (x == y \/ (is_zero x /\ is_zero y))))
          [SMTPat (eq x y)]

val lte_is_lt_or_eq : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)))
          (ensures lte x y <==> lt x y \/ eq x y)
          [SMTPat (lte x y)]

val neg_kind : (x : t) ->
    Lemma (ensures kind (neg x) == kind x)
          [SMTPat (neg x)]

val neg_is_zero : (x : t) ->
    Lemma (ensures is_zero (neg x) == is_zero x)
          [SMTPat (is_zero (neg x))]

val zero_sub_kind : (x : t) ->
    Lemma (ensures kind (zero `sub` x) == kind x)
          [SMTPat (zero `sub` x)]

val zero_sub_involutive : (x : t) ->
    Lemma (requires ~(NaN? (kind x)))
          (ensures eq (zero `sub` (zero `sub` x)) x)
          [SMTPat (zero `sub` (zero `sub` x))]

val lt_zero_sub_flip : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)))
          (ensures lt x y <==> lt (zero `sub` y) (zero `sub` x))
          [SMTPat (lt (zero `sub` y) (zero `sub` x))]

val zero_sub_is_neg : (x : t) ->
    Lemma (requires ~(NaN? (kind x)))
          (ensures eq (zero `sub` x) (neg x) /\
                   (~(is_zero x) ==> zero `sub` x == neg x))
          [SMTPat (zero `sub` x)]

val neg_neg : (x : t) ->
    Lemma (requires ~(NaN? (kind x)))
          (ensures eq (neg (neg x)) x)
          [SMTPat (neg (neg x))]

val lt_neg_flip : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)))
          (ensures lt x y <==> lt (neg y) (neg x))
          [SMTPat (lt x y)]

val negate_lt_is_lte : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)))
          (ensures lt x y <==> not (lte y x))
          [SMTPat (lt x y)]

val add_comm : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)) /\
                    ~(NaN? (kind (add x y))))
          (ensures add x y == add y x)
          [SMTPat (add x y)]

val mul_comm : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)) /\
                    ~(NaN? (kind (mul x y))))
          (ensures mul x y == mul y x)
          [SMTPat (mul x y)]

val add_zero : (x : t) ->
    Lemma (requires ~(NaN? (kind x)))
          (ensures eq (add x zero) x)
          [SMTPat (add x zero)]

val  mul_zero : (x : t) ->
    Lemma (requires Finite? (kind x))
          (ensures eq (mul x zero) zero)
          [SMTPat (mul x zero)]

val  mul_one : (x : t) ->
    Lemma (requires ~(NaN? (kind x)))
          (ensures mul x one == x)
          [SMTPat (mul x one)]

val sub_is_add_neg : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)) /\
                    ~(NaN? (kind (sub x y))))
          (ensures eq (sub x y) (add x (neg y)))
          [SMTPat (sub x y)]

val sub_is_add_zero_sub : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)) /\
                    ~(NaN? (kind (sub x y))))
          (ensures eq (sub x y) (add x (zero `sub` y)))
          [SMTPat (sub x y)]

val largest_val_spec : (x : t) ->
    Lemma (requires Finite? (kind x))
          (ensures lte x largest)
          [SMTPat (lte x largest)]

val infinity_val_spec : (x : t) ->
    Lemma (requires ~(NaN? (kind x)))
          (ensures lte x infinity)
          [SMTPat (lte x infinity)]

val fmax : t -> t -> t

val fmax_spec : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)))
          (ensures eq (fmax x y) (if lt x y then y else x))
          [SMTPat (fmax x y)]

val fexp : t -> t

(* Trusted special values of kpr_fp8e4m3exp: expf, rounded back to e4m3. *)
val exp_special_values (x : t)
  : Lemma (ensures
      ((is_zero x ==> fexp x == one) /\
       (x == neg infinity ==> fexp x == zero) /\
       (x == infinity ==> fexp x == infinity) /\
       (NaN? (kind x) ==> NaN? (kind (fexp x)))))
      [SMTPat (fexp x)]

val flog : t -> t
val fexpm1 : t -> t
val flog1p : t -> t
val sqrt : t -> t
val rsqrt : t -> t
val sin : t -> t
val cos : t -> t
val tan : t -> t
val asin : t -> t
val acos : t -> t
val atan : t -> t
val sinh : t -> t
val cosh : t -> t
val tanh : t -> t
val ceil : t -> t
val floor : t -> t
val round : t -> t
val fabs : t -> t
val erf : t -> t
val log2 : t -> t
val log10 : t -> t
val exp2 : t -> t
val pow : t -> t -> t
val atan2 : t -> t -> t
val fmin : t -> t -> t
val fmod : t -> t -> t
val copysign : t -> t -> t
val fma : t -> t -> t -> t
