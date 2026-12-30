module Kuiper.Float64.Base

(* Checked semantic operations over a runtime representation and an ideal real. *)

open Kuiper.Floating.Base

(* The semantic representation is hidden; it is not the native F* float type.
   Custard extracts it as the native binary64 type all the same: the record
   behind it is never extracted, since clients only see this interface, and
   [custard_float] maps this module's [zero], [one], [add], [sub], [mul],
   [div], [lt], [lte], [ieee_eq], [of_int] and [of_literal] to native
   operations.  The ideal component is ghost and has no runtime counterpart. *)
[@@FStar.Attributes.custard_float 64]
val t : Type0

val zero : t
val one : t
val add : t -> t -> t
val mul : t -> t -> t
val lt : t -> t -> bool
val lte : t -> t -> bool
(* Custard's float vocabulary spells IEEE equality [ieee_eq]; a bare [eq]
   would fall through to an external symbol, so [ieee_eq] has to be the
   declared name and [eq] the abbreviation. *)
val ieee_eq : t -> t -> bool
unfold let eq (x y : t) : bool = ieee_eq x y
(* Not in Custard's float vocabulary: no C operator compares representations. *)
[@@FStar.Attributes.custard_extern "kpr_f64_bit_eq";
   FStar.Attributes.custard_c_header "kuiper/float_bits.h"]
val bit_eq : t -> t -> bool
(* Native unary minus, not subtraction from positive zero. *)
[@@FStar.Attributes.custard_extern "kpr_f64_neg";
   FStar.Attributes.custard_c_header "kuiper/float_bits.h"]
val neg : t -> t
val sub : t -> t -> t
val div : t -> t -> t
val of_int : Int64.t -> t
val of_literal : string -> t
val of_int_zero : squash (of_int 0L == zero)
val of_int_one : squash (of_int 1L == one)

val kind : t -> fkind
val is_zero : t -> GTot bool
val bits : t -> GTot int

[@@FStar.Attributes.custard_extern "DBL_MAX";
   FStar.Attributes.custard_c_header "float.h"]
val largest : t

[@@FStar.Attributes.custard_extern "INFINITY";
   FStar.Attributes.custard_c_header "math.h"]
val infinity : t

val kind_one      : squash (kind one == Finite)
val kind_zero     : squash (kind zero == Finite)
val kind_largest  : squash (kind largest  == Finite)
val kind_infinity : squash (kind infinity == Infinite)
val zero_is_zero : squash (is_zero zero)
val one_is_nonzero : squash (~(is_zero one))

val bit_eq_spec : (x:t) -> (y:t) ->
    Lemma (bit_eq x y <==> bits x == bits y)
          [SMTPat (bit_eq x y)]

val bits_spec : (x:t) -> (y:t) ->
    Lemma (requires bits x == bits y)
          (ensures kind x == kind y /\ is_zero x == is_zero y)
          [SMTPat (bits x); SMTPat (bits y)]

val is_zero_spec : (x:t) ->
    Lemma (requires is_zero x)
          (ensures kind x == Finite)
          [SMTPat (is_zero x)]

val eq_spec : (x : t) -> (y : t) ->
    Lemma (eq x y <==>
      (~(NaN? (kind x)) /\ ~(NaN? (kind y)) /\
       (bit_eq x y \/ (is_zero x /\ is_zero y))))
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

[@@FStar.Attributes.custard_extern "fmax";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val fmax : t -> t -> t

val fmax_spec : (x : t) -> (y : t) ->
    Lemma (requires ~(NaN? (kind x)) /\ ~(NaN? (kind y)))
          (ensures eq (fmax x y) (if lt x y then y else x))
          [SMTPat (fmax x y)]

[@@FStar.Attributes.custard_extern "exp";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val fexp : t -> t

(* Trusted CUDA exp special values, separate from real approximation. *)
val exp_special_values (x : t)
  : Lemma (ensures
      ((is_zero x ==> bit_eq (fexp x) one) /\
       (bit_eq x (neg infinity) ==> bit_eq (fexp x) zero) /\
       (bit_eq x infinity ==> bit_eq (fexp x) infinity) /\
       (NaN? (kind x) ==> NaN? (kind (fexp x)))))
      [SMTPat (fexp x)]

[@@FStar.Attributes.custard_extern "log";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val flog : t -> t
[@@FStar.Attributes.custard_extern "expm1";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val fexpm1 : t -> t
[@@FStar.Attributes.custard_extern "log1p";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val flog1p : t -> t
[@@FStar.Attributes.custard_extern "sqrt";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val sqrt : t -> t
[@@FStar.Attributes.custard_extern "rsqrt";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val rsqrt : t -> t
[@@FStar.Attributes.custard_extern "sin";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val sin : t -> t
[@@FStar.Attributes.custard_extern "cos";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val cos : t -> t
[@@FStar.Attributes.custard_extern "tan";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val tan : t -> t
[@@FStar.Attributes.custard_extern "asin";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val asin : t -> t
[@@FStar.Attributes.custard_extern "acos";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val acos : t -> t
[@@FStar.Attributes.custard_extern "atan";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val atan : t -> t
[@@FStar.Attributes.custard_extern "sinh";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val sinh : t -> t
[@@FStar.Attributes.custard_extern "cosh";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val cosh : t -> t
[@@FStar.Attributes.custard_extern "tanh";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val tanh : t -> t
[@@FStar.Attributes.custard_extern "ceil";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val ceil : t -> t
[@@FStar.Attributes.custard_extern "floor";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val floor : t -> t
[@@FStar.Attributes.custard_extern "round";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val round : t -> t
[@@FStar.Attributes.custard_extern "fabs";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val fabs : t -> t
[@@FStar.Attributes.custard_extern "erf";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val erf : t -> t
[@@FStar.Attributes.custard_extern "log2";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val log2 : t -> t
[@@FStar.Attributes.custard_extern "log10";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val log10 : t -> t
[@@FStar.Attributes.custard_extern "exp2";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val exp2 : t -> t
[@@FStar.Attributes.custard_extern "pow";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val pow : t -> t -> t
[@@FStar.Attributes.custard_extern "atan2";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val atan2 : t -> t -> t
[@@FStar.Attributes.custard_extern "fmin";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val fmin : t -> t -> t
[@@FStar.Attributes.custard_extern "fmod";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val fmod : t -> t -> t
[@@FStar.Attributes.custard_extern "copysign";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val copysign : t -> t -> t
[@@FStar.Attributes.custard_extern "fma";
   FStar.Attributes.custard_c_header "kuiper/math.h"]
val fma : t -> t -> t -> t
