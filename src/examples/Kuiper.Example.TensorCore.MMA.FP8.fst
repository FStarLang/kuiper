module Kuiper.Example.TensorCore.MMA.FP8

#lang-pulse

open Kuiper
open Kuiper.Tensor
open Kuiper.TensorCore.MMA
open Kuiper.TensorCore.MMA.FP8
open Kuiper.Tensor.Layout.Alg { l2_row_major as row_major, l2_col_major as col_major }
open Kuiper.Tensor.Tiling { subtile_layout }
module E4M3 = Kuiper.Float8E4M3
module E5M2 = Kuiper.Float8E5M2

inline_for_extraction noextract
instance c8 : concrete_sz 8 = { x = 8sz; }

(* The CUDA driver supplies collective execution; the gpu capability alone
   does not establish warp convergence or publication of input writes. *)
[@@CPrologue "inline"; CPrologue "__device__"]
fn multiply_e4m3
  (a : array2 E4M3.t (row_major 16 32))
  (b : array2 E4M3.t (col_major 32 8))
  (c : array2 float (row_major 16 8))
  (#va : chest2 E4M3.t 16 32)
  (#vb : chest2 E4M3.t 32 8)
  (#vc : chest2 float 16 8)
  preserves gpu
  preserves a |-> Frac (1.0R /. 32) va
  preserves b |-> Frac (1.0R /. 32) vb
  requires c |-> Frac (1.0R /. 32) vc
  ensures c |-> Frac (1.0R /. 32)
    (emma_e4m3 (const (16 @| 8 @| INil) (zero #float)) va vb)
{
  let fr = alloc_fragment ();
  fill fr zero;
  mma_sync_e4m3 a b fr;
  store fr c;
  with v. assert fr |-> v;
  drop_ (fr |-> v);
}

let a_layout = subtile_layout (row_major 32 64) 16 32 1 1
let b_layout = subtile_layout (col_major 64 16) 32 8 1 1
let c_layout = subtile_layout (row_major 32 16) 16 8 1 1

[@@CPrologue "inline"; CPrologue "__device__"]
fn accumulate_twice_e5m2
  (a : array2 E5M2.t a_layout)
  (b : array2 E5M2.t b_layout)
  (c : array2 float c_layout)
  (#va : chest2 E5M2.t 16 32)
  (#vb : chest2 E5M2.t 32 8)
  (#vc : chest2 float 16 8)
  preserves gpu
  preserves a |-> Frac (1.0R /. 32) va
  preserves b |-> Frac (1.0R /. 32) vb
  requires c |-> Frac (1.0R /. 32) vc
  ensures c |-> Frac (1.0R /. 32)
    (emma_e5m2 (emma_e5m2 vc va vb) va vb)
{
  let fr = alloc_fragment ();
  load_accum fr c;
  mma_sync_e5m2 a b fr;
  mma_sync_e5m2 a b fr;
  store fr c;
  with v. assert fr |-> v;
  drop_ (fr |-> v);
}
