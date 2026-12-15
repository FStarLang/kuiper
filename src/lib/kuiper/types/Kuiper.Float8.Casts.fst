module Kuiper.Float8.Casts

#lang-pulse
open Kuiper
open Kuiper.Approximates.Base
open Kuiper.Float.Casts
open Kuiper.Float8.Casts.Base
module F16 = Kuiper.Float16
module BF16 = Kuiper.BFloat16
module F32 = Kuiper.Float32
module F64 = Kuiper.Float64
module E4M3 = Kuiper.Float8E4M3
module E5M2 = Kuiper.Float8E5M2
inline_for_extraction noextract
instance c_e4m3_e4m3 : float_cast E4M3.t E4M3.t = { fcast = id }
inline_for_extraction noextract
instance c_e4m3_f16 : float_cast E4M3.t F16.t = { fcast = cast_e4m3_to_f16 }
inline_for_extraction noextract
instance c_f16_e4m3 : float_cast F16.t E4M3.t = { fcast = cast_f16_to_e4m3 }
inline_for_extraction noextract
instance c_e4m3_bf16 : float_cast E4M3.t BF16.t = { fcast = cast_e4m3_to_bf16 }
inline_for_extraction noextract
instance c_bf16_e4m3 : float_cast BF16.t E4M3.t = { fcast = cast_bf16_to_e4m3 }
inline_for_extraction noextract
instance c_e4m3_f32 : float_cast E4M3.t F32.t = { fcast = cast_e4m3_to_f32 }
inline_for_extraction noextract
instance c_f32_e4m3 : float_cast F32.t E4M3.t = { fcast = cast_f32_to_e4m3 }
inline_for_extraction noextract
instance c_e4m3_f64 : float_cast E4M3.t F64.t = { fcast = cast_e4m3_to_f64 }
inline_for_extraction noextract
instance c_f64_e4m3 : float_cast F64.t E4M3.t = { fcast = cast_f64_to_e4m3 }
inline_for_extraction noextract
instance c_e5m2_e5m2 : float_cast E5M2.t E5M2.t = { fcast = id }
inline_for_extraction noextract
instance c_e5m2_f16 : float_cast E5M2.t F16.t = { fcast = cast_e5m2_to_f16 }
inline_for_extraction noextract
instance c_f16_e5m2 : float_cast F16.t E5M2.t = { fcast = cast_f16_to_e5m2 }
inline_for_extraction noextract
instance c_e5m2_bf16 : float_cast E5M2.t BF16.t = { fcast = cast_e5m2_to_bf16 }
inline_for_extraction noextract
instance c_bf16_e5m2 : float_cast BF16.t E5M2.t = { fcast = cast_bf16_to_e5m2 }
inline_for_extraction noextract
instance c_e5m2_f32 : float_cast E5M2.t F32.t = { fcast = cast_e5m2_to_f32 }
inline_for_extraction noextract
instance c_f32_e5m2 : float_cast F32.t E5M2.t = { fcast = cast_f32_to_e5m2 }
inline_for_extraction noextract
instance c_e5m2_f64 : float_cast E5M2.t F64.t = { fcast = cast_e5m2_to_f64 }
inline_for_extraction noextract
instance c_f64_e5m2 : float_cast F64.t E5M2.t = { fcast = cast_f64_to_e5m2 }
