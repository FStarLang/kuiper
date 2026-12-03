module Kuiper.Example.Float32FTZ

#lang-pulse

open Kuiper
module F32 = Kuiper.Float32
module SZ = Kuiper.SizeT
open Kuiper.Float.Realops { r_fmax, r_fmin }

(* ReLU as compiled with --use_fast_math, where fmaxf(x, 0.0f) is
   max.ftz.f32: positive subnormals give +0, which still approximates
   max(r, 0) because flushing keeps the ideal value. *)
inline_for_extraction noextract
let relu (x : f32) : f32 = F32.fmax_ftz x zero

let relu_models (x : f32) (r : real)
  : Lemma (requires x %~ r)
          (ensures relu x %~ r_fmax r 0.0R)
  = ()

let flushed_comparison_uses_flushed_operands (x y : f32)
  : Lemma (F32.lt_ftz x y == lt (F32.flush_ftz x) (F32.flush_ftz y))
  = ()

let relu_approximates
  (#n : nat)
  (values : lseq f32 n)
  (rs : seq real)
  (k : nat)
  : prop
  = len rs == n /\
    (forall (i : nat). i < k /\ i < n ==> (values @! i) %~ r_fmax (rs @! i) 0.0R)

inline_for_extraction noextract
fn relu_kernel
  (n : sz)
  (inputs outputs : larray f32 (SZ.v n))
  (#xs : erased (lseq f32 (SZ.v n)))
  (#rs : erased (seq real))
  (#before : erased (seq f32))
  preserves gpu ** inputs |-> xs
  requires outputs |-> before
  requires pure (len rs == SZ.v n /\
    (forall (i : nat). i < SZ.v n ==> (xs @! i) %~ (rs @! i)))
  ensures exists* (after : lseq f32 (SZ.v n)).
    outputs |-> after ** pure (relu_approximates after rs (SZ.v n))
{
  pts_to_len outputs;
  let mut i = 0sz;
  while (!i <^ n)
    invariant exists* (j : sz{j <= n}) (values : lseq f32 (SZ.v n)).
      i |-> j ** outputs |-> values **
      pure (relu_approximates values rs (SZ.v j))
    decreases (n - !i)
  {
    let j = !i;
    let x = inputs.(j);
    relu_models x (reveal rs @! SZ.v j);
    outputs.(j) <- relu x;
    i := j +^ 1sz;
  }
}

inline_for_extraction noextract
fn compare_kernel
  (n : sz{SZ.v n <= 214748364})
  (inputs : larray f32 (2 * SZ.v n))
  (outputs : larray f32 (5 * SZ.v n))
  (#xs : erased (lseq f32 (2 * SZ.v n)))
  (#before : erased (seq f32))
  preserves gpu ** inputs |-> xs
  requires outputs |-> before
  ensures exists* after. outputs |-> after
{
  let mut i = 0sz;
  while (!i <^ n)
    invariant exists* (j : sz{j <= n}). i |-> j
    invariant exists* values. outputs |-> values
    decreases (n - !i)
  {
    let j = !i;
    let x = inputs.(2sz *^ j);
    let y = inputs.(2sz *^ j +^ 1sz);
    pts_to_len outputs;
    outputs.(5sz *^ j) <- (if F32.lt_ftz x y then one else zero);
    outputs.(5sz *^ j +^ 1sz) <- (if F32.lte_ftz x y then one else zero);
    outputs.(5sz *^ j +^ 2sz) <- (if F32.eq_ftz x y then one else zero);
    outputs.(5sz *^ j +^ 3sz) <- F32.fmax_ftz x y;
    outputs.(5sz *^ j +^ 4sz) <- F32.fmin_ftz x y;
    i := !i +^ 1sz;
  }
}

(* Running minimum as compiled with --use_fast_math:
   `m = lt_ftz(v, m) ? v : m`. The flushed comparison can keep +0 over
   -1e-40, a rounding effect: the result still approximates the real min. *)
let flushed_select_is_conditional (x y : f32)
  : Lemma (bit_eq (F32.select_min_ftz x y) (if F32.lt_ftz y x then y else x))
  = ()

let rec min_upto (rs : seq real) (k : pos)
  : Tot real (decreases k)
  = if k > len rs then 0.0R
    else if k = 1 then rs @! 0
    else r_fmin (min_upto rs (k - 1)) (rs @! (k - 1))

inline_for_extraction noextract
fn min_kernel
  (n : sz{0 < SZ.v n})
  (inputs : larray f32 (SZ.v n))
  (output : larray f32 1)
  (#xs : erased (lseq f32 (SZ.v n)))
  (#rs : erased (seq real))
  (#before : erased (seq f32))
  preserves gpu ** inputs |-> xs
  requires output |-> before
  requires pure (len rs == SZ.v n /\
    (forall (i : nat). i < SZ.v n ==> (xs @! i) %~ (rs @! i)))
  ensures exists* (after : lseq f32 1).
    output |-> after ** pure ((after @! 0) %~ min_upto rs (SZ.v n))
{
  pts_to_len output;
  let mut m = inputs.(0sz);
  let mut i = 1sz;
  while (!i <^ n)
    invariant exists* (j : sz{0 < SZ.v j /\ j <= n}) (v : f32).
      i |-> j ** m |-> v ** pure (v %~ min_upto rs (SZ.v j))
    decreases (n - !i)
  {
    let j = !i;
    let x = inputs.(j);
    m := F32.select_min_ftz !m x;
    i := j +^ 1sz;
  };
  output.(0sz) <- !m;
}

inline_for_extraction noextract
fn select_kernel
  (n : sz{SZ.v n <= 214748364})
  (inputs : larray f32 (2 * SZ.v n))
  (outputs : larray f32 (4 * SZ.v n))
  (#xs : erased (lseq f32 (2 * SZ.v n)))
  (#before : erased (seq f32))
  preserves gpu ** inputs |-> xs
  requires outputs |-> before
  ensures exists* after. outputs |-> after
{
  let mut i = 0sz;
  while (!i <^ n)
    invariant exists* (j : sz{j <= n}). i |-> j
    invariant exists* values. outputs |-> values
    decreases (n - !i)
  {
    let j = !i;
    let x = inputs.(2sz *^ j);
    let y = inputs.(2sz *^ j +^ 1sz);
    pts_to_len outputs;
    outputs.(4sz *^ j) <- F32.select_min_ftz x y;
    outputs.(4sz *^ j +^ 1sz) <- F32.select_min_lte_ftz x y;
    outputs.(4sz *^ j +^ 2sz) <- F32.select_max_ftz x y;
    outputs.(4sz *^ j +^ 3sz) <- F32.select_max_lte_ftz x y;
    i := !i +^ 1sz;
  }
}

inline_for_extraction noextract
fn min_launch
  (n : sz{0 < SZ.v n})
  (inputs : larray f32 (SZ.v n))
  (output : larray f32 1)
  (#xs : erased (lseq f32 (SZ.v n)))
  (#before : erased (seq f32))
  preserves gpu ** inputs |-> xs
  requires output |-> before
  ensures exists* after. output |-> after
{
  min_kernel n inputs output #xs #(to_real_seq xs) #before;
}

inline_for_extraction noextract
fn relu_launch
  (n : sz)
  (inputs outputs : larray f32 (SZ.v n))
  (#xs : erased (lseq f32 (SZ.v n)))
  (#before : erased (seq f32))
  preserves gpu ** inputs |-> xs
  requires outputs |-> before
  ensures exists* after. outputs |-> after
{
  relu_kernel n inputs outputs #xs #(to_real_seq xs) #before;
}

instance send_global_array_contents
  (#a : Type0)
  (arr : array a{is_global arr})
  (#f : perm)
  (contents : seq a)
  : is_send_across gpu_of (Pulse.Lib.Array.pts_to arr #f contents)
  = Kuiper.Array.Core.is_send_pts_to arr #f contents

fn relu_array
  (n : sz)
  (inputs : larray f32 (SZ.v n){is_global inputs})
  (outputs : larray f32 (SZ.v n){is_global outputs})
  (#xs : erased (lseq f32 (SZ.v n)))
  preserves cpu ** on gpu_loc (inputs |-> xs)
  requires exists* before. on gpu_loc (outputs |-> before)
  ensures exists* after. on gpu_loc (outputs |-> after)
{
  with before. assert on gpu_loc (outputs |-> before);
  launch_kernel_1 (fun () -> relu_launch n inputs outputs #xs #before);
}

fn compare
  (n : sz{SZ.v n <= 214748364})
  (inputs : larray f32 (2 * SZ.v n){is_global inputs})
  (outputs : larray f32 (5 * SZ.v n){is_global outputs})
  (#xs : erased (lseq f32 (2 * SZ.v n)))
  preserves cpu ** on gpu_loc (inputs |-> xs)
  requires exists* before. on gpu_loc (outputs |-> before)
  ensures exists* after. on gpu_loc (outputs |-> after)
{
  with before. assert on gpu_loc (outputs |-> before);
  launch_kernel_1 (fun () -> compare_kernel n inputs outputs #xs #before);
}

fn min_array
  (n : sz{0 < SZ.v n})
  (inputs : larray f32 (SZ.v n){is_global inputs})
  (output : larray f32 1{is_global output})
  (#xs : erased (lseq f32 (SZ.v n)))
  preserves cpu ** on gpu_loc (inputs |-> xs)
  requires exists* before. on gpu_loc (output |-> before)
  ensures exists* after. on gpu_loc (output |-> after)
{
  with before. assert on gpu_loc (output |-> before);
  launch_kernel_1 (fun () -> min_launch n inputs output #xs #before);
}

fn select
  (n : sz{SZ.v n <= 214748364})
  (inputs : larray f32 (2 * SZ.v n){is_global inputs})
  (outputs : larray f32 (4 * SZ.v n){is_global outputs})
  (#xs : erased (lseq f32 (2 * SZ.v n)))
  preserves cpu ** on gpu_loc (inputs |-> xs)
  requires exists* before. on gpu_loc (outputs |-> before)
  ensures exists* after. on gpu_loc (outputs |-> after)
{
  with before. assert on gpu_loc (outputs |-> before);
  launch_kernel_1 (fun () -> select_kernel n inputs outputs #xs #before);
}
