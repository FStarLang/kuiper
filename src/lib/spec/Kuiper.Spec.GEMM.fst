module Kuiper.Spec.GEMM

open Kuiper
open Kuiper.Chest
open Kuiper.EMatrix
open Kuiper.EMatrix.Tiling
open Kuiper.Float.Casts
module Chest = Kuiper.Chest
open Kuiper.Shape

let lincomb_approx2
  (#et:Type) {| scalar et, real_like et |}
  (alpha beta : et) (alpha_r beta_r : real)
  : Lemma (requires alpha %~ alpha_r /\ beta %~ beta_r)
          (ensures approx2 (lincomb alpha beta) (lincomb alpha_r beta_r))
          [SMTPat (approx2 (lincomb alpha beta) (lincomb alpha_r beta_r))]
  = ()

let lincomb_to_approx2
  (#et_acc #et_cd : Type0)
  {| scalar et_acc, real_like et_acc |}
  {| scalar et_cd, real_like et_cd |}
  {| float_cast et_cd et_acc, float_cast et_acc et_cd |}
  (alpha beta : et_acc)
  : Lemma (approx2 (lincomb_to #et_acc #et_cd alpha beta)
                   (rlincomb (to_real alpha) (to_real beta)))
          [SMTPat (approx2 (lincomb_to #et_acc #et_cd alpha beta)
                           (rlincomb (to_real alpha) (to_real beta)))]
=
  lincomb_approx2
    alpha beta (to_real alpha) (to_real beta);
  ()

let rec __gmatmul_single
  (#t1 #t2 #t3 : Type)
  (z : t3)
  (mul : t1 -> t2 -> t3)
  (add : t3 -> t3 -> t3)
  (#rows #shared #columns : nat)
  (m1 : chest2 t1 rows shared)
  (m2 : chest2 t2 shared columns)
  (row : nat{row < rows})
  (col : nat{col < columns})
  (to : nat{to <= shared})
  : GTot t3 (decreases to)
  =
  if reveal to = 0 then z
  else (
    add
      (__gmatmul_single z mul add m1 m2 row col (to - 1))
      (mul (acc2 m1 row (to - 1))
           (acc2 m2 (to - 1) col))
  )

let rec __gmatmul_single_congr
  (#t1 #t2 #t3 : Type)
  (z : t3)
  (mul : t1 -> t2 -> t3)
  (add : t3 -> t3 -> t3)
  (#rows #shared #columns : nat)
  (m1 : chest2 t1 rows shared)
  (m2 : chest2 t2 shared columns)
  (#rows' #columns' : nat)
  (m1' : chest2 t1 rows' shared)
  (m2' : chest2 t2 shared columns')
  (row : nat{row < rows})
  (col : nat{col < columns})
  (row' : nat{row' < rows'})
  (col' : nat{col' < columns'})
  (to : nat{to <= shared})
  : Lemma (requires (forall k. 0 <= k /\ k < to ==>
                        acc2 m1 row k == acc2 m1' row' k /\
                        acc2 m2 k col == acc2 m2' k col'))
          (ensures (__gmatmul_single z mul add m1 m2 row col to
                    == __gmatmul_single z mul add m1' m2' row' col' to))
  = if reveal to = 0 then ()
    else (
     __gmatmul_single_congr z mul add m1 m2 m1' m2' row col row' col' (to - 1);
     ()
    )

let __gmatmul_single_zero_lemma
  (#t1 #t2 #t3 : Type)
  (z : t3)
  (mul : t1 -> t2 -> t3)
  (add : t3 -> t3 -> t3)
  (#rows #cols #shared: nat)
  (m1 : chest2 t1 rows shared)
  (m2 : chest2 t2 shared cols)
  (i : natlt rows)
  (j : natlt cols)
: Lemma
  (ensures z == (__gmatmul_single z mul add m1 m2 i j 0))
= ()

let __gmatmul_single_lemma
  (#t1 #t2 #t3 : Type)
  (z : t3)
  (mul : t1 -> t2 -> t3)
  (add : t3 -> t3 -> t3)
  (#rows #shared #columns : nat)
  (m1 : chest2 t1 rows shared)
  (m2 : chest2 t2 shared columns)
  (row : nat{row < rows})
  (col : nat{col < columns})
  (to : pos{to <= shared})
: Lemma
  (ensures
    __gmatmul_single z mul add m1 m2 row col to ==
    add
      (__gmatmul_single z mul add m1 m2 row col (to - 1))
      (mul (acc2 m1 row (to - 1))
           (acc2 m2 (to - 1) col)))
= ()

let matmul_zero_lemma
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (row col : nat{row < rows /\ col < columns})
: Lemma
  (ensures (
    __matmul_single m1 m2 row col 0 == zero
  ))
  = ()

let matmul_single_lemma
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (row : nat{row < rows})
  (col : nat{col < columns})
  (to : nat)
: Lemma
  (requires (0 < to /\ to <= shared))
  (ensures (
    __matmul_single m1 m2 row col to ==
    add
      (__matmul_single m1 m2 row col (to - 1))
      (mul (acc2 m1 row (to-1)) (acc2 m2 (to-1) col))
  ))
  = ()

let matmul_single_at
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (idx : nat{idx < rows * columns})
  : GTot et
=
  let row = idx / columns in
  let col = idx % columns in
  matmul_single m1 m2 row col

let matmul
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
: chest2 et rows columns
= Kuiper.Chest.mk (rows @| columns @| INil) fun (i, (j, ())) -> matmul_single m1 m2 i j

let lemma_matmul_index
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (i : nat{ i < rows })
  (j : nat{ j < columns })
: Lemma (acc2 (matmul m1 m2) i j == matmul_single m1 m2 i j)
= ()

#push-options "--z3rlimit 40"
let rec __matmul_single_tile
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (tm : pos{tm /? rows})
  (tn : pos{tn /? columns})
  (tk : pos{tk /? shared})
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (trow : natlt (rows / tm))
  (tcol : natlt (columns / tn))
  (to : nat{to <= shared / tk})
  : GTot (chest2 et tm tn) (decreases to)
  =
  if reveal to = 0 then const _ zero
  else (
    matplus
      (__matmul_single_tile tm tn tk m1 m2 trow tcol (to-1))
      (matmul (ematrix_subtile m1 tm tk trow (to-1))
              (ematrix_subtile m2 tk tn (to-1) tcol)))
#pop-options

let matmul_single_tile_zero_lemma
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (tm : pos{tm /? rows})
  (tn : pos{tn /? columns})
  (tk : pos{tk /? shared})
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (trow : natlt (rows / tm))
  (tcol : natlt (columns / tn))
: Lemma
  (ensures (
    __matmul_single_tile tm tn tk m1 m2 trow tcol 0 == const _ zero
  ))
  = ()

let matmul_single_tile_lemma
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (tm : pos{tm /? rows})
  (tn : pos{tn /? columns})
  (tk : pos{tk /? shared})
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (trow : natlt (rows / tm))
  (tcol : natlt (columns / tn))
  (to : nat{to <= shared / tk})
: Lemma
  (requires (0 < to /\ to <= shared))
  (ensures (
    __matmul_single_tile tm tn tk m1 m2 trow tcol to ==
    matplus
      (__matmul_single_tile tm tn tk m1 m2 trow tcol (to-1))
      (matmul (ematrix_subtile m1 tm tk trow (to-1))
              (ematrix_subtile m2 tk tn (to-1) tcol)))
  )
  = ()

let lemma_matmul_tile_index
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (i : nat{ i < rows })
  (j : nat{ j < columns })
: Lemma (acc2 (matmul m1 m2) i j == matmul_single m1 m2 i j)
= ()

let matmul_is_gemm
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : nat)
  (m0 : chest2 et rows columns)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  : Lemma (mmcomb comb2 m0 m1 m2 == matmul m1 m2)
          [SMTPat (mmcomb comb2 m0 m1 m2)]
  = assert equal (mmcomb comb2 m0 m1 m2) (matmul m1 m2)

(* If we take a full-width slice of A and a full-width slice of B, then
   the matmul of those slices is equal to the corresponding slice of the
   full matmul. *)
let __matmul_decompose_lemma
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : pos)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (trows : nat {trows /? rows})
  (tcolumns : nat {tcolumns /? columns})
  (i1 : natlt (rows / trows))
  (j1 : natlt (columns / tcolumns))
  (i2 : natlt trows)
  (j2 : natlt tcolumns)
  : Lemma
    (ensures
      acc2
        (matmul
          (ematrix_subtile m1 trows shared i1 0)
          (ematrix_subtile m2 shared tcolumns 0 j1))
        i2 j2
      ==
      acc2
        (ematrix_subtile
          (matmul m1 m2)
          trows tcolumns
          i1 j1)
        i2 j2)
  = calc (==) {
      acc2 (matmul (ematrix_subtile m1 trows shared i1 0)
                      (ematrix_subtile m2 shared tcolumns 0 j1))
           i2 j2;
      == {}
      matmul_single (ematrix_subtile m1 trows shared i1 0)
                    (ematrix_subtile m2 shared tcolumns 0 j1)
                    i2 j2;
      == {}
      __matmul_single
        (ematrix_subtile m1 trows shared i1 0)
        (ematrix_subtile m2 shared tcolumns 0 j1)
        i2 j2
        shared;
      == { __gmatmul_single_congr
            zero mul add
            (ematrix_subtile m1 trows shared i1 0)
            (ematrix_subtile m2 shared tcolumns 0 j1)
            m1 m2
            i2 j2
            (i1 * trows + i2) (j1 * tcolumns + j2) shared }
      __matmul_single
        m1
        m2
        (i1 * trows + i2)
        (j1 * tcolumns + j2)
        shared;
      == {}
      acc2 (matmul m1 m2)
           (i1 * trows + i2)
           (j1 * tcolumns + j2);
      == {}
      acc2 (ematrix_subtile (matmul m1 m2) trows tcolumns i1 j1)
           i2 j2;
  }

let matmul_decompose_lemma
  (#et:Type) {| scalar et |}
  (#rows #shared #columns : pos)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (trows : nat {trows /? rows})
  (tcolumns : nat {tcolumns /? columns})
  (i : natlt (rows / trows))
  (j : natlt (columns / tcolumns))
: Lemma
  (ensures
    matmul
      (ematrix_subtile m1 trows shared i 0)
      (ematrix_subtile m2 shared tcolumns 0 j)
    ==
    ematrix_subtile
      (matmul m1 m2)
      trows tcolumns
      i j)
= Classical.forall_intro_2 (__matmul_decompose_lemma m1 m2 trows tcolumns i j);
  assert (
    matmul
      (ematrix_subtile m1 trows shared i 0)
      (ematrix_subtile m2 shared tcolumns 0 j)
    `equal`
    ematrix_subtile
      (matmul m1 m2)
      trows tcolumns
      i j)

(* The bounds [(to-1)*tshared <= shared] and [(to-1)*tshared + k <= shared] arise in
   the *type* of __matmul_single_subtile_lemma' below, so they cannot be discharged
   by an assert in its body. They are nonlinear, so we prove them once here and
   expose them via a (narrowly triggered) SMT pattern. *)
let mul_tile_bound (shared tshared : pos) (t : nat)
  : Lemma (requires tshared /? shared /\ t <= shared / tshared)
          (ensures t * tshared <= shared /\
                   (t < shared / tshared ==> t * tshared + tshared <= shared))
          [SMTPat (t * tshared); SMTPat (shared / tshared)]
  = let q = shared / tshared in
    assert (tshared * q == shared);
    FStar.Math.Lemmas.lemma_mult_le_left tshared t q;
    FStar.Math.Lemmas.swap_mul tshared t;
    if t < q then begin
      FStar.Math.Lemmas.lemma_mult_le_left tshared (t + 1) q;
      FStar.Math.Lemmas.distributivity_add_right tshared t 1
    end

(* Similarly: [shared / tshared <= shared] is needed at several call sites and is
   not free for Z3 with a symbolic divisor. *)
let div_le_self (shared tshared : pos)
  : Lemma (requires tshared /? shared)
          (ensures shared / tshared <= shared)
          [SMTPat (shared / tshared)]
  = let q = shared / tshared in
    assert (tshared * q == shared);
    FStar.Math.Lemmas.lemma_mult_le_left q 1 tshared;
    FStar.Math.Lemmas.swap_mul q tshared

#push-options "--z3rlimit 40"
let rec __matmul_single_subtile_lemma'
  (#et : Type) {| scalar et |}
  (pf2 : (x: et -> squash (add x zero == x /\ add zero x == x)))
  (pf3 : (x: et -> y: et -> z: et -> squash (add x (add y z) == add (add x y) z)))
  (#rows #columns : nat)
  (#shared : pos)
  (trows : pos{trows /? rows})
  (tcols : pos{tcols /? columns})
  (tshared : pos{tshared /? shared})
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (i : nat{i < rows / trows})
  (j : nat{j < columns / tcols})
  (i' : natlt trows)
  (j' : natlt tcols)
  (to : natle (shared / tshared) { 0 < to })
  (k: natle tshared)
: Lemma
      (
          add (__matmul_single (ematrix_subtile m1 trows shared i 0)
              (ematrix_subtile m2 shared tcols 0 j)
              i'
              j'
              ((to - 1) * tshared))
          (__matmul_single
            (ematrix_subtile m1 trows tshared i (to - 1))
            (ematrix_subtile m2 tshared tcols (to - 1) j)
            i'
            j'
            k) ==
      __matmul_single (ematrix_subtile m1 trows shared i 0)
          (ematrix_subtile m2 shared tcols 0 j)
          i'
          j'
          ((to - 1) * tshared + k)
      )
= let m1' = (ematrix_subtile m1 trows tshared i (to - 1)) in
  let m2' = (ematrix_subtile m2 tshared tcols (to - 1) j) in
  let m10 = (ematrix_subtile m1 trows shared i 0) in
  let m20 = (ematrix_subtile m2 shared tcols 0 j) in
  let x = __matmul_single m10 m20 i' j' ((to - 1) * tshared) in
  if k = 0
  then begin
    matmul_zero_lemma m1' m2' i' j';
    pf2 x
  end
  else begin
    assert (k > 0);
    matmul_single_lemma m1' m2' i' j' k;
    matmul_single_lemma m10 m20 i' j' ((to - 1) * tshared + k);
    pf3 x (__matmul_single m1' m2' i' j' (k - 1)) (mul (acc2 m1' i' (k-1)) (acc2 m2' (k-1) j'));
    __matmul_single_subtile_lemma' pf2 pf3 trows tcols tshared m1 m2 i j i' j' to (k - 1)
  end

let __matmul_single_subtile_lemma
  (#et : Type) {| scalar et |}
  (pf2 : (x: et -> squash (add x zero == x /\ add zero x == x)))
  (pf3 : (x: et -> y: et -> z: et -> squash (add x (add y z) == add (add x y) z)))
  (#rows #columns : nat)
  (#shared : pos)
  (trows : pos{trows /? rows})
  (tcols : pos{tcols /? columns})
  (tshared : pos{tshared /? shared})
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (i : nat{i < rows / trows})
  (j : nat{j < columns / tcols})
  (i' : natlt trows)
  (j' : natlt tcols)
  (to : natle (shared / tshared) { 0 < to })
: Lemma
      (
          add (__matmul_single (ematrix_subtile m1 trows shared i 0)
              (ematrix_subtile m2 shared tcols 0 j)
              i'
              j'
              ((to - 1) * tshared))
          (acc2 (matmul (acc2 (ematrix_tiled m1 trows tshared) i (to - 1))
                  (acc2 (ematrix_tiled m2 tshared tcols) (to - 1) j))
              i'
              j') ==
      __matmul_single (ematrix_subtile m1 trows shared i 0)
          (ematrix_subtile m2 shared tcols 0 j)
          i'
          j'
          (to * tshared)
      )
= FStar.Math.Lemmas.distributivity_add_left (to - 1) 1 tshared;
  __matmul_single_subtile_lemma' pf2 pf3 trows tcols tshared m1 m2 i j i' j' to tshared
#pop-options

(* (to-1)*tshared is a nat and is bounded by shared. Both are nonlinear, and
   __matmul_tiles_lemma's else branch already sits near its rlimit, so prove
   them here in a minimal context instead of asserting them inline. *)
let tile_offset_bound
  (#shared : pos)
  (tshared : pos{tshared /? shared})
  (to : natle (shared / tshared){to > 0})
  : Lemma ((to - 1) * tshared >= 0 /\ (to - 1) * tshared <= shared)
  = FStar.Math.Lemmas.lemma_mult_le_right tshared 0 (to - 1);
    FStar.Math.Lemmas.lemma_mult_le_right tshared (to - 1) (shared / tshared)

#push-options "--z3rlimit 40"
let rec __matmul_tiles_lemma
  (#et : Type) {| scalar et |}
  (pf2 : (x:et -> squash (add x zero == x /\ add zero x == x)))  // zero is additive identity
  (pf3 : (x:et -> y:et -> z:et -> squash (add x (add y z) == add (add x y) z)))  // add is associative
  (#rows #columns : nat)
  (#shared : pos)
  (trows : pos{trows /? rows})
  (tcols : pos{tcols /? columns})
  (tshared : pos{tshared /? shared})
  (acc : chest2 et trows tcols)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (i : nat{i < rows/trows})
  (j : nat{j < columns/tcols})
  (i' : natlt trows)
  (j' : natlt tcols)
  (to : natle (shared / tshared))
  : Lemma (
      acc2 (__gmatmul_single acc matmul matplus
            (ematrix_tiled m1 trows tshared)
            (ematrix_tiled m2 tshared tcols)
            i j to)
           i' j'
      ==
      acc2 acc i' j'
      `add` __matmul_single (ematrix_subtile m1 trows shared i 0) (ematrix_subtile m2 shared tcols 0 j) i' j' (to * tshared)
  )
  = if to = 0 then (
      calc (==) {
        acc2 (__gmatmul_single acc matmul matplus
              (ematrix_tiled m1 trows tshared)
              (ematrix_tiled m2 tshared tcols)
              i j 0)
             i' j';
        == {}
        acc2 acc i' j';
        == { pf2 (acc2 acc i' j') }
        acc2 acc i' j'
        `add` zero;
      }
    ) else (
      tile_offset_bound #shared tshared to;
      calc (==) {
        acc2 (__gmatmul_single acc matmul matplus
              (ematrix_tiled m1 trows tshared)
              (ematrix_tiled m2 tshared tcols)
              i j to)
             i' j';
        == { matmul_single_tile_lemma trows tcols tshared m1 m2 i j to }
        acc2 (matplus
               (__gmatmul_single acc matmul matplus
                 (ematrix_tiled m1 trows tshared)
                 (ematrix_tiled m2 tshared tcols)
                 i j (to - 1))
               (matmul
                 (acc2 (ematrix_tiled m1 trows tshared) i (to - 1))
                 (acc2 (ematrix_tiled m2 tshared tcols) (to - 1) j)))
             i' j';
        == { (* distr acc2 *) }
        acc2 (__gmatmul_single acc matmul matplus
              (ematrix_tiled m1 trows tshared)
              (ematrix_tiled m2 tshared tcols)
              i j (to - 1))
             i' j'
        `add`
        acc2 (matmul
               (acc2 (ematrix_tiled m1 trows tshared) i (to - 1))
               (acc2 (ematrix_tiled m2 tshared tcols) (to - 1) j))
             i' j';
        == { __matmul_tiles_lemma pf2 pf3 trows tcols tshared acc m1 m2 i j i' j' (to - 1) }
        (acc2 acc i' j'
         `add` __matmul_single (ematrix_subtile m1 trows shared i 0) (ematrix_subtile m2 shared tcols 0 j) i' j' ((to - 1) * tshared))
        `add`
        acc2 (matmul
               (acc2 (ematrix_tiled m1 trows tshared) i (to - 1))
               (acc2 (ematrix_tiled m2 tshared tcols) (to - 1) j))
             i' j';
        == { pf3 (acc2 acc i' j')
                 (__matmul_single (ematrix_subtile m1 trows shared i 0) (ematrix_subtile m2 shared tcols 0 j) i' j' ((to - 1) * tshared))
                 (acc2 (matmul
                         (acc2 (ematrix_tiled m1 trows tshared) i (to - 1))
                         (acc2 (ematrix_tiled m2 tshared tcols) (to - 1) j))
                       i' j') }
        acc2 acc i' j'
        `add`
         (__matmul_single (ematrix_subtile m1 trows shared i 0) (ematrix_subtile m2 shared tcols 0 j) i' j' ((to - 1) * tshared)
          `add`
          acc2 (matmul
                (acc2 (ematrix_tiled m1 trows tshared) i (to - 1))
                (acc2 (ematrix_tiled m2 tshared tcols) (to - 1) j))
              i' j');
        == { __matmul_single_subtile_lemma pf2 pf3 trows tcols tshared m1 m2 i j i' j' to }
        acc2 acc i' j'
        `add` __matmul_single (ematrix_subtile m1 trows shared i 0) (ematrix_subtile m2 shared tcols 0 j) i' j' (to * tshared);
      }
    )

let matmul_tiles_lemma
  (#et : Type) {| scalar et |}
  (pf2 : (x:et -> squash (add x zero == x /\ add zero x == x)))  // zero is additive identity
  (pf3 : (x:et -> y:et -> z:et -> squash (add x (add y z) == add (add x y) z)))  // add is associative
  (#rows #columns : nat)
  (#shared : pos)
  (trows : pos{trows /? rows})
  (tcols : pos{tcols /? columns})
  (tshared : pos{tshared /? shared})
  (acc : chest2 et trows tcols)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (i : nat{i < rows/trows})
  (j : nat{j < columns/tcols})
: Lemma
  (ensures
    gmatmul_single acc matmul matplus
      (ematrix_tiled m1 trows tshared)
      (ematrix_tiled m2 tshared tcols)
      i j
    ==
    matplus acc (
      matmul
        (ematrix_subtile m1 trows shared i 0)
        (ematrix_subtile m2 shared tcols 0 j)
    ))
= let aux (i'j' : natlt trows & (natlt tcols & unit))
    : Lemma (
      ensures
        Chest.acc
          (gmatmul_single acc matmul matplus
            (ematrix_tiled m1 trows tshared)
            (ematrix_tiled m2 tshared tcols)
            i j)
          i'j'
        ==
        Chest.acc
          (matplus acc (
            matmul
              (ematrix_subtile m1 trows shared i 0)
              (ematrix_subtile m2 shared tcols 0 j)))
          i'j'
    )
  =
    (* [(shared/tshared) * tshared == shared] is needed to line up the last step
       of __matmul_tiles_lemma with [matmul_single]; nonlinear, so spell it out. *)
    FStar.Math.Lemmas.swap_mul (shared / tshared) tshared;
    assert ((shared / tshared) * tshared == shared);
    calc (==) {
      Chest.acc
        (gmatmul_single acc matmul matplus
            (ematrix_tiled m1 trows tshared)
            (ematrix_tiled m2 tshared tcols)
            i j)
        i'j';
      == { __matmul_tiles_lemma pf2 pf3 trows tcols tshared acc m1 m2 i j i'j'._1 i'j'._2._1 (shared / tshared) }
      Chest.acc acc i'j'
      `add` matmul_single (ematrix_subtile m1 trows shared i 0) (ematrix_subtile m2 shared tcols 0 j) i'j'._1 i'j'._2._1;
      == { }
      Chest.acc (
        matplus acc (
            matmul
              (ematrix_subtile m1 trows shared i 0)
              (ematrix_subtile m2 shared tcols 0 j)))
           i'j';
    }
  in
  Classical.forall_intro aux;
  assert (
    gmatmul_single acc matmul matplus
      (ematrix_tiled m1 trows tshared)
      (ematrix_tiled m2 tshared tcols)
      i j
    `equal`
    matplus acc (
      matmul
        (ematrix_subtile m1 trows shared i 0)
        (ematrix_subtile m2 shared tcols 0 j)
    ))

let bmatmul_is_bgemm
  (#et:Type) {| scalar et |}
  (#batch #rows #shared #columns : nat)
  (m0 : chest3 et batch rows columns)
  (m1 : chest3 et batch rows shared)
  (m2 : chest3 et batch shared columns)
  : Lemma (bmmcomb comb2 m0 m1 m2 == batched_matmul m1 m2)
  = let aux (ijk : natlt batch & (natlt rows & (natlt columns & unit)))
      : Lemma (Chest.acc (bmmcomb comb2 m0 m1 m2) ijk
               == Chest.acc (batched_matmul m1 m2) ijk)
      = let (i, (j, (k, ()))) = ijk in
        matmul_is_gemm (slice_page m0 i) (slice_page m1 i) (slice_page m2 i)
    in
    Classical.forall_intro aux;
    assert equal (bmmcomb comb2 m0 m1 m2) (batched_matmul m1 m2)
#pop-options

(* ===== General (multi-type, fused-map) GEMM spec: reduction lemmas ===== *)

(* Mapping a chest by the identity is the identity. *)
let chest_map_id (#r : nat) (#d : shape r) (#et : Type)
  (c : chest d et)
  : Lemma (chest_map (fun (x:et) -> x) c == c)
          [SMTPat (chest_map (fun (x:et) -> x) c)]
  = assert (chest_map (fun (x:et) -> x) c `equal` c)

let ggemm_single_id
  (#et : Type) {| scalar et |}
  (comb : binop et)
  (#rows #shared #columns : nat)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  (m0 : chest2 et rows columns)
  (row : nat{row < rows}) (col : nat{col < columns})
  : Lemma (ggemm_single (fun (x:et) -> x) (fun (x:et) -> x) comb m1 m2 m0 row col
           == gemm_single comb m1 m2 m0 row col)
          [SMTPat (ggemm_single (fun (x:et) -> x) (fun (x:et) -> x) comb m1 m2 m0 row col)]
  = ()

let gmmcomb_id
  (#et : Type) {| scalar et |}
  (comb : binop et)
  (#rows #shared #columns : nat)
  (m0 : chest2 et rows columns)
  (m1 : chest2 et rows shared)
  (m2 : chest2 et shared columns)
  : Lemma (gmmcomb (fun (x:et) -> x) (fun (x:et) -> x) comb m0 m1 m2
           == mmcomb comb m0 m1 m2)
          [SMTPat (gmmcomb (fun (x:et) -> x) (fun (x:et) -> x) comb m0 m1 m2)]
  = assert equal (gmmcomb (fun (x:et) -> x) (fun (x:et) -> x) comb m0 m1 m2)
                 (mmcomb comb m0 m1 m2)

let gbmmcomb_id
  (#et : Type) {| scalar et |}
  (comb : binop et)
  (#batch #rows #shared #cols : nat)
  (c : chest3 et batch rows cols)
  (a : chest3 et batch rows shared)
  (b : chest3 et batch shared cols)
  : Lemma (gbmmcomb (fun (x:et) -> x) (fun (x:et) -> x) comb c a b
           == bmmcomb comb c a b)
          [SMTPat (gbmmcomb (fun (x:et) -> x) (fun (x:et) -> x) comb c a b)]
  = let aux (i : natlt batch)
      : Lemma (gmmcomb (fun (x:et) -> x) (fun (x:et) -> x) comb
                 (slice_page c i) (slice_page a i) (slice_page b i)
               == mmcomb comb (slice_page c i) (slice_page a i) (slice_page b i))
      = gmmcomb_id comb (slice_page c i) (slice_page a i) (slice_page b i)
    in
    let aux3 (ijk : natlt batch & (natlt rows & (natlt cols & unit)))
      : Lemma (Chest.acc (gbmmcomb (fun (x:et) -> x) (fun (x:et) -> x) comb c a b) ijk
               == Chest.acc (bmmcomb comb c a b) ijk)
      = let (i, (j, (k, ()))) = ijk in
        aux i
    in
    Classical.forall_intro aux3;
    assert equal (gbmmcomb (fun (x:et) -> x) (fun (x:et) -> x) comb c a b)
                 (bmmcomb comb c a b)
