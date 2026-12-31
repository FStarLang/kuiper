module Kuiper.Example.Polymorphism1

(* Testing basic polymorphism *)

#lang-pulse

open Kuiper

// inline_for_extraction noextract
[@@CPrologue "__device__"; "KrmlPrivate"]
fn kswap
  (#t : Type0)
  (#v1 #v2 : erased t)
  (r1 r2 : ref t)
  requires gpu ** (r1 |-> v1 ** r2 |-> v2)
  ensures  gpu ** (r1 |-> v2 ** r2 |-> v1)
{
  let v1 = !r1;
  r1 := !r2;
  r2 := v1;
}

inline_for_extraction noextract
let kernel
  (#t : Type0)
  (#v1 #v2 : erased t)
  (r1 : ref t{visibility_of_ref r1 == gpu_of})
  (r2 : ref t{visibility_of_ref r2 == gpu_of})
  : kernel_desc
      (r1 |-> v1 ** r2 |-> v2)
      (r1 |-> v2 ** r2 |-> v1)
  =
  { f = (fun () -> kswap r1 r2);
    full_pre_sendable = solve;
    full_post_sendable = solve
  } |> k11_as_k1n |> k1n_as_kmn |> kmn_as_kfull

inline_for_extraction noextract
fn swap_via_gpu
  (#t : Type0)
  {| d : sized t |}
  (r1 r2 : Pulse.Lib.Reference.ref t)
  requires cpu ** (r1 |-> 'v1) ** (r2 |-> 'v2)
  ensures  cpu ** (r1 |-> 'v2) ** (r2 |-> 'v1)
{
  let gr1 = alloc0 #t ();
  let gr2 = alloc0 #t ();
  Kuiper.Ref.memcpy_host_to_device gr1 r1;
  Kuiper.Ref.memcpy_host_to_device gr2 r2;
  launch_sync (kernel #t #'v1 #'v2 gr1 gr2);
  Kuiper.Ref.memcpy_device_to_host r1 gr1;
  Kuiper.Ref.memcpy_device_to_host r2 gr2;
  free gr1;
  free gr2;
}


[@@CPrologue "__device__"; "KrmlPrivate"]
fn kswap_U64
  (r1 r2 : ref u64)
  ()
  requires gpu ** (r1 |-> 'v1) ** (r2 |-> 'v2)
  ensures  gpu ** (r1 |-> 'v2) ** (r2 |-> 'v1)
{
  kswap r1 r2
}

[@@CPrologue "__device__"; "KrmlPrivate"]
fn kswap_F32
  (r1 r2 : ref f32)
  requires gpu ** (r1 |-> 'v1) ** (r2 |-> 'v2)
  ensures  gpu ** (r1 |-> 'v2) ** (r2 |-> 'v1)
{
  kswap r1 r2
}

fn swap_U64
  (r1 r2 : Pulse.Lib.Reference.ref u64)
  requires cpu ** (r1 |-> 'v1) ** (r2 |-> 'v2)
  ensures  cpu ** (r1 |-> 'v2) ** (r2 |-> 'v1)
{
  swap_via_gpu r1 r2
}

fn swap_F32
  (r1 r2 : Pulse.Lib.Reference.ref f32)
  requires cpu ** (r1 |-> 'v1) ** (r2 |-> 'v2)
  ensures  cpu ** (r1 |-> 'v2) ** (r2 |-> 'v1)
{
  swap_via_gpu r1 r2
}
