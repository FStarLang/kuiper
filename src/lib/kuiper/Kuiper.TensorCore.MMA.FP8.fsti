module Kuiper.TensorCore.MMA.FP8

#lang-pulse

open Kuiper
open Kuiper.Tensor
open Kuiper.Array2.Strided
open Kuiper.Spec.GEMM
open Kuiper.TensorCore.MMA
module E4M3 = Kuiper.Float8E4M3
module E5M2 = Kuiper.Float8E5M2

(* Assumed hardware interface for one
   mma.sync.aligned.m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32 operation
   (same-format A and B). Requires sm_89+. It shares the 16x8 FP32
   accumulator fragment of Kuiper.TensorCore.MMA (the m16n8k16 and m16n8k32
   accumulator layouts are the same), so fill, load_accum and store from that
   module apply. All 32 live threads of a warp must execute the same
   operation sequence convergently, with matching matrix views; participation
   and publication of input writes are not modelled. The gpu capability
   excludes CPU calls; it does not prove convergence. *)

(* Distinct hardware results. PTX leaves accumulation order, rounding and
   subnormal handling unspecified. *)
val emma_e4m3
  (mc : chest2 float 16 8)
  (ma : chest2 E4M3.t 16 32)
  (mb : chest2 E4M3.t 32 8)
  : chest2 float 16 8

val emma_e4m3_approx_lemma
  (mc : chest2 float 16 8)
  (ma : chest2 E4M3.t 16 32)
  (mb : chest2 E4M3.t 32 8)
  (rc : chest2 real 16 8)
  (ra : chest2 real 16 32)
  (rb : chest2 real 32 8)
  : Lemma (requires mc %~ rc /\ ma %~ ra /\ mb %~ rb)
          (ensures emma_e4m3 mc ma mb %~ matplus rc (matmul ra rb))

val emma_e5m2
  (mc : chest2 float 16 8)
  (ma : chest2 E5M2.t 16 32)
  (mb : chest2 E5M2.t 32 8)
  : chest2 float 16 8

val emma_e5m2_approx_lemma
  (mc : chest2 float 16 8)
  (ma : chest2 E5M2.t 16 32)
  (mb : chest2 E5M2.t 32 8)
  (rc : chest2 real 16 8)
  (ra : chest2 real 16 32)
  (rb : chest2 real 32 8)
  : Lemma (requires mc %~ rc /\ ma %~ ra /\ mb %~ rb)
          (ensures emma_e5m2 mc ma mb %~ matplus rc (matmul ra rb))

fn mma_sync_e4m3
  (#la : layout2 16 32) {| strided_row_major la |}
  (a : array2 E4M3.t la)
  (#lb : layout2 32 8) {| strided_col_major lb |}
  (b : array2 E4M3.t lb)
  (fr : fragment)
  (#fa #fb : perm)
  (#va : chest2 E4M3.t 16 32)
  (#vb : chest2 E4M3.t 32 8)
  (#vc : chest2 float 16 8)
  preserves gpu
  preserves a |-> Frac fa va
  preserves b |-> Frac fb vb
  requires fr |-> vc
  ensures fr |-> emma_e4m3 vc va vb

fn mma_sync_e5m2
  (#la : layout2 16 32) {| strided_row_major la |}
  (a : array2 E5M2.t la)
  (#lb : layout2 32 8) {| strided_col_major lb |}
  (b : array2 E5M2.t lb)
  (fr : fragment)
  (#fa #fb : perm)
  (#va : chest2 E5M2.t 16 32)
  (#vb : chest2 E5M2.t 32 8)
  (#vc : chest2 float 16 8)
  preserves gpu
  preserves a |-> Frac fa va
  preserves b |-> Frac fb vb
  requires fr |-> vc
  ensures fr |-> emma_e5m2 vc va vb

