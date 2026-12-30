module Kuiper.Float8.Casts.Base

(* Casts between the FP8 types and the wider floats. These are all
   assumptions and are extracted primitively.

   FP8 to a wider float is exact. A wider float to E4M3/E5M2 rounds to
   nearest even and saturates to the largest finite value
   (__NV_SATFINITE), like the PTX cvt instruction and the CUDA
   constructors. A float to E8M0 rounds up to a power of two
   (cudaRoundPosInf) and saturates, like the __nv_fp8_e8m0 constructor. *)

#lang-pulse
open Kuiper
open Kuiper.Approximates.Base

module F16 = Kuiper.Float16
module BF16 = Kuiper.BFloat16
module F32 = Kuiper.Float32
module F64 = Kuiper.Float64
module E4M3 = Kuiper.Float8E4M3
module E5M2 = Kuiper.Float8E5M2
module E8M0 = Kuiper.Float8E8M0

val cast_e4m3_to_f16 : E4M3.t -> F16.t
val cast_e4m3_to_f16_ok :
  x:E4M3.t -> y:real -> Lemma (requires x %~ y) (ensures cast_e4m3_to_f16 x %~ y)
                             [SMTPat (cast_e4m3_to_f16 x %~ y)]

val cast_f16_to_e4m3 : F16.t -> E4M3.t
val cast_f16_to_e4m3_ok :
  x:F16.t -> y:real -> Lemma (requires x %~ y) (ensures cast_f16_to_e4m3 x %~ y)
                             [SMTPat (cast_f16_to_e4m3 x %~ y)]

val cast_e4m3_to_bf16 : E4M3.t -> BF16.t
val cast_e4m3_to_bf16_ok :
  x:E4M3.t -> y:real -> Lemma (requires x %~ y) (ensures cast_e4m3_to_bf16 x %~ y)
                             [SMTPat (cast_e4m3_to_bf16 x %~ y)]

val cast_bf16_to_e4m3 : BF16.t -> E4M3.t
val cast_bf16_to_e4m3_ok :
  x:BF16.t -> y:real -> Lemma (requires x %~ y) (ensures cast_bf16_to_e4m3 x %~ y)
                             [SMTPat (cast_bf16_to_e4m3 x %~ y)]

val cast_e4m3_to_f32 : E4M3.t -> F32.t
val cast_e4m3_to_f32_ok :
  x:E4M3.t -> y:real -> Lemma (requires x %~ y) (ensures cast_e4m3_to_f32 x %~ y)
                             [SMTPat (cast_e4m3_to_f32 x %~ y)]

val cast_f32_to_e4m3 : F32.t -> E4M3.t
val cast_f32_to_e4m3_ok :
  x:F32.t -> y:real -> Lemma (requires x %~ y) (ensures cast_f32_to_e4m3 x %~ y)
                             [SMTPat (cast_f32_to_e4m3 x %~ y)]

val cast_e4m3_to_f64 : E4M3.t -> F64.t
val cast_e4m3_to_f64_ok :
  x:E4M3.t -> y:real -> Lemma (requires x %~ y) (ensures cast_e4m3_to_f64 x %~ y)
                             [SMTPat (cast_e4m3_to_f64 x %~ y)]

val cast_f64_to_e4m3 : F64.t -> E4M3.t
val cast_f64_to_e4m3_ok :
  x:F64.t -> y:real -> Lemma (requires x %~ y) (ensures cast_f64_to_e4m3 x %~ y)
                             [SMTPat (cast_f64_to_e4m3 x %~ y)]

val cast_e5m2_to_f16 : E5M2.t -> F16.t
val cast_e5m2_to_f16_ok :
  x:E5M2.t -> y:real -> Lemma (requires x %~ y) (ensures cast_e5m2_to_f16 x %~ y)
                             [SMTPat (cast_e5m2_to_f16 x %~ y)]

val cast_f16_to_e5m2 : F16.t -> E5M2.t
val cast_f16_to_e5m2_ok :
  x:F16.t -> y:real -> Lemma (requires x %~ y) (ensures cast_f16_to_e5m2 x %~ y)
                             [SMTPat (cast_f16_to_e5m2 x %~ y)]

val cast_e5m2_to_bf16 : E5M2.t -> BF16.t
val cast_e5m2_to_bf16_ok :
  x:E5M2.t -> y:real -> Lemma (requires x %~ y) (ensures cast_e5m2_to_bf16 x %~ y)
                             [SMTPat (cast_e5m2_to_bf16 x %~ y)]

val cast_bf16_to_e5m2 : BF16.t -> E5M2.t
val cast_bf16_to_e5m2_ok :
  x:BF16.t -> y:real -> Lemma (requires x %~ y) (ensures cast_bf16_to_e5m2 x %~ y)
                             [SMTPat (cast_bf16_to_e5m2 x %~ y)]

val cast_e5m2_to_f32 : E5M2.t -> F32.t
val cast_e5m2_to_f32_ok :
  x:E5M2.t -> y:real -> Lemma (requires x %~ y) (ensures cast_e5m2_to_f32 x %~ y)
                             [SMTPat (cast_e5m2_to_f32 x %~ y)]

val cast_f32_to_e5m2 : F32.t -> E5M2.t
val cast_f32_to_e5m2_ok :
  x:F32.t -> y:real -> Lemma (requires x %~ y) (ensures cast_f32_to_e5m2 x %~ y)
                             [SMTPat (cast_f32_to_e5m2 x %~ y)]

val cast_e5m2_to_f64 : E5M2.t -> F64.t
val cast_e5m2_to_f64_ok :
  x:E5M2.t -> y:real -> Lemma (requires x %~ y) (ensures cast_e5m2_to_f64 x %~ y)
                             [SMTPat (cast_e5m2_to_f64 x %~ y)]

val cast_f64_to_e5m2 : F64.t -> E5M2.t
val cast_f64_to_e5m2_ok :
  x:F64.t -> y:real -> Lemma (requires x %~ y) (ensures cast_f64_to_e5m2 x %~ y)
                             [SMTPat (cast_f64_to_e5m2 x %~ y)]

(* E8M0 scales. A non-NaN scale converts exactly. *)
val cast_e8m0_to_f32 : E8M0.t -> F32.t
val cast_e8m0_to_f32_ok :
  x:E8M0.t{E8M0.to_bits x <> 255uy} ->
  Lemma (cast_e8m0_to_f32 x %~ E8M0.value x)
        [SMTPat (cast_e8m0_to_f32 x)]

val cast_f32_to_e8m0 : F32.t -> E8M0.t
