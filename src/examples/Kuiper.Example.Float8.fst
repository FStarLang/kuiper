module Kuiper.Example.Float8

(* Calls every FP8 operation and cast so extraction and CUDA compilation
   are exercised; test/Test_Kuiper_Example_Float8.cu checks the results. *)

#lang-pulse

open Kuiper
open Kuiper.Float.Casts
open Kuiper.Float8.Casts
module E4M3 = Kuiper.Float8E4M3
module E5M2 = Kuiper.Float8E5M2
module E8M0 = Kuiper.Float8E8M0
module C8 = Kuiper.Float8.Casts.Base

let e4m3_of_bits (b : u8) : E4M3.t = E4M3.of_bits b
let e4m3_to_bits (x : E4M3.t) : u8 = E4M3.to_bits x
let e4m3_add (x y : E4M3.t) : E4M3.t = add x y
let e4m3_sub (x y : E4M3.t) : E4M3.t = sub x y
let e4m3_mul (x y : E4M3.t) : E4M3.t = mul x y
let e4m3_div (x y : E4M3.t) : E4M3.t = div x y
let e4m3_neg (x : E4M3.t) : E4M3.t = neg x
let e4m3_lt (x y : E4M3.t) : bool = lt x y
let e4m3_eq (x y : E4M3.t) : bool = eq x y
let e4m3_bit_eq (x y : E4M3.t) : bool = bit_eq x y
let e4m3_sqrt (x : E4M3.t) : E4M3.t = sqrt x
let e4m3_of_int (n : Int64.t) : E4M3.t = of_int n
let e4m3_lit () : E4M3.t = of_literal "0.3"
let e4m3_one () : E4M3.t = one
let e4m3_largest () : E4M3.t = largest
let e4m3_infinity () : E4M3.t = infinity
let e4m3_to_f16 (x : E4M3.t) : f16 = fcast x
let e4m3_to_bf16 (x : E4M3.t) : bf16 = fcast x
let e4m3_to_f32 (x : E4M3.t) : f32 = fcast x
let e4m3_to_f64 (x : E4M3.t) : f64 = fcast x
let f16_to_e4m3 (x : f16) : E4M3.t = fcast x
let bf16_to_e4m3 (x : bf16) : E4M3.t = fcast x
let f32_to_e4m3 (x : f32) : E4M3.t = fcast x
let f64_to_e4m3 (x : f64) : E4M3.t = fcast x

let e5m2_of_bits (b : u8) : E5M2.t = E5M2.of_bits b
let e5m2_to_bits (x : E5M2.t) : u8 = E5M2.to_bits x
let e5m2_add (x y : E5M2.t) : E5M2.t = add x y
let e5m2_sub (x y : E5M2.t) : E5M2.t = sub x y
let e5m2_mul (x y : E5M2.t) : E5M2.t = mul x y
let e5m2_div (x y : E5M2.t) : E5M2.t = div x y
let e5m2_neg (x : E5M2.t) : E5M2.t = neg x
let e5m2_lt (x y : E5M2.t) : bool = lt x y
let e5m2_eq (x y : E5M2.t) : bool = eq x y
let e5m2_bit_eq (x y : E5M2.t) : bool = bit_eq x y
let e5m2_sqrt (x : E5M2.t) : E5M2.t = sqrt x
let e5m2_of_int (n : Int64.t) : E5M2.t = of_int n
let e5m2_lit () : E5M2.t = of_literal "0.3"
let e5m2_one () : E5M2.t = one
let e5m2_largest () : E5M2.t = largest
let e5m2_infinity () : E5M2.t = infinity
let e5m2_to_f16 (x : E5M2.t) : f16 = fcast x
let e5m2_to_bf16 (x : E5M2.t) : bf16 = fcast x
let e5m2_to_f32 (x : E5M2.t) : f32 = fcast x
let e5m2_to_f64 (x : E5M2.t) : f64 = fcast x
let f16_to_e5m2 (x : f16) : E5M2.t = fcast x
let bf16_to_e5m2 (x : bf16) : E5M2.t = fcast x
let f32_to_e5m2 (x : f32) : E5M2.t = fcast x
let f64_to_e5m2 (x : f64) : E5M2.t = fcast x

let e8m0_of_bits (b : u8) : E8M0.t = E8M0.of_bits b
let e8m0_to_bits (x : E8M0.t) : u8 = E8M0.to_bits x
let e8m0_to_f32 (x : E8M0.t) : f32 = C8.cast_e8m0_to_f32 x
let f32_to_e8m0 (x : f32) : E8M0.t = C8.cast_f32_to_e8m0 x
