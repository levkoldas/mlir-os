// Worker-local codec workspaces (guest/lib/compress/codecws.mlir).
//
// test_codec_ws_reuse: a released workspace serves the next request of its
// kind on the CPU (the same buffer comes back; a request larger than the
// cached one replaces it); repeated LZ4 (fast and hash-chain), Zstandard
// encodes and decodes are served from the slots (codec_ws_stat 0 grows by
// most of the calls, 1 by at most one per kind and CPU they ran on) and
// round-trip; a memory-pressure reclaim (pressure_reclaim) empties every
// slot: codec_ws_stat 2 drops to 0 and 3 grows by what was cached.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @codec_ws_get(i64, i64) -> !llvm.ptr
  llvm.func @codec_ws_put(i64, !llvm.ptr)
  llvm.func @codec_ws_stat(i64) -> i64
  llvm.func @deflate_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @inflate_stream(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @lz4_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @lz4_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @zstd_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @pressure_reclaim(i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // Text-like bytes: "word<k> " for k = i * 7 mod 97.
  func.func private @fill(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c26 = arith.constant 26 : i64
    %c97 = arith.constant 97 : i64
    %c32 = arith.constant 32 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %w = arith.divui %i, %c8 : i64
      %k0 = arith.muli %w, %c7 : i64
      %k = arith.remui %k0, %c97 : i64
      %pos = arith.remui %i, %c8 : i64
      %last = arith.cmpi eq, %pos, %c7 : i64
      %x = arith.addi %k, %pos : i64
      %l = arith.remui %x, %c26 : i64
      %ch = arith.addi %l, %c97 : i64
      %v = arith.select %last, %c32, %ch : i64
      %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = arith.trunci %v : i64 to i8
      llvm.store %b, %a : i8, !llvm.ptr
    }
    return
  }

  func.func @test_codec_ws_reuse() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c8 = arith.constant 8 : i64
    %c1000 = arith.constant 1000 : i64
    %c4000 = arith.constant 4000 : i64
    %n = arith.constant 65536 : i64
    %cap = arith.constant 70000 : i64
    %true = arith.constant true
    %kl = layout.constant @CWS_LZ4
    // A released workspace comes back for a request it covers (retried:
    // a migration between the calls may switch CPUs).
    %same = scf.for %t = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = llvm.call @codec_ws_get(%kl, %c1000) : (i64, i64) -> !llvm.ptr
      llvm.call @codec_ws_put(%kl, %p) : (i64, !llvm.ptr) -> ()
      %q = llvm.call @codec_ws_get(%kl, %c1000) : (i64, i64) -> !llvm.ptr
      %eq = llvm.icmp "eq" %p, %q : !llvm.ptr
      llvm.call @codec_ws_put(%kl, %q) : (i64, !llvm.ptr) -> ()
      %one = arith.extui %eq : i1 to i64
      %a2 = arith.addi %acc, %one : i64
      scf.yield %a2 : i64
    }
    %reused = arith.cmpi sgt, %same, %c0 : i64
    %a0 = func.call @t_expect(%c0, %reused, %c1) : (i64, i1, i64) -> i64
    // A larger request is never served by a smaller workspace: it is
    // written over its whole length.
    %big = llvm.call @codec_ws_get(%kl, %c4000) : (i64, i64) -> !llvm.ptr
    %z8 = arith.constant 7 : i8
    scf.for %i = %c0 to %c4000 step %c1 : i64 {
      %bp = llvm.getelementptr %big[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %z8, %bp : i8, !llvm.ptr
    }
    llvm.call @codec_ws_put(%kl, %big) : (i64, !llvm.ptr) -> ()
    // Codec calls are served from the slots and round-trip.
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %enc = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    func.call @fill(%src, %n) : (!llvm.ptr, i64) -> ()
    %h0 = llvm.call @codec_ws_stat(%c0) : (i64) -> i64
    %m0 = llvm.call @codec_ws_stat(%c1) : (i64) -> i64
    %ok = scf.for %t = %c0 to %c8 step %c1 iter_args(%good = %true) -> (i1) : i64 {
      %l1 = llvm.call @lz4_encode(%enc, %cap, %src, %n, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %d1 = llvm.call @lz4_decode(%dec, %n, %enc, %l1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e1 = func.call @t_memeq(%dec, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %l9 = llvm.call @lz4_encode(%enc, %cap, %src, %n, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %d9 = llvm.call @lz4_decode(%dec, %n, %enc, %l9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e9 = func.call @t_memeq(%dec, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %zl = llvm.call @zstd_encode(%enc, %cap, %src, %n, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %zd = llvm.call @zstd_decode(%dec, %n, %enc, %zl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ez = func.call @t_memeq(%dec, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %q1 = arith.cmpi eq, %d1, %n : i64
      %q9 = arith.cmpi eq, %d9, %n : i64
      %qz = arith.cmpi eq, %zd, %n : i64
      %x1 = arith.andi %q1, %e1 : i1
      %x9 = arith.andi %q9, %e9 : i1
      %xz = arith.andi %qz, %ez : i1
      %x19 = arith.andi %x1, %x9 : i1
      %x = arith.andi %x19, %xz : i1
      %g2 = arith.andi %good, %x : i1
      scf.yield %g2 : i1
    }
    %a1 = func.call @t_expect(%a0, %ok, %c2) : (i64, i1, i64) -> i64
    %h1 = llvm.call @codec_ws_stat(%c0) : (i64) -> i64
    %m1 = llvm.call @codec_ws_stat(%c1) : (i64) -> i64
    // 32 workspace requests (lz4 x2, zstd encode, zstd decode, 8 rounds).
    %dh = arith.subi %h1, %h0 : i64
    %dm = arith.subi %m1, %m0 : i64
    %c24 = arith.constant 24 : i64
    %hits = arith.cmpi sge, %dh, %c24 : i64
    %a2 = func.call @t_expect(%a1, %hits, %c3) : (i64, i1, i64) -> i64
    %c16 = arith.constant 16 : i64
    %few = arith.cmpi slt, %dm, %c16 : i64
    %a3 = func.call @t_expect(%a2, %few, %c4) : (i64, i1, i64) -> i64
    %c6 = arith.constant 6 : i64
    %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %again = scf.for %t = %c0 to %c8 step %c1 iter_args(%pass = %true) -> (i1) : i64 {
      %size = arith.subi %n, %t : i64
      %dl = llvm.call @deflate_encode(%enc, %cap, %src, %size, %c6, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
      %valid = arith.cmpi sgt, %dl, %c0 : i64
      %check = scf.if %valid -> (i1) {
        %got = llvm.call @inflate_stream(%dec, %n, %enc, %dl, %used, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %right = arith.cmpi eq, %got, %size : i64
        %samebytes = func.call @t_memeq(%dec, %src, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %both = arith.andi %right, %samebytes : i1
        scf.yield %both : i1
      } else {
        scf.yield %valid : i1
      }
      %next = arith.andi %pass, %check : i1
      scf.yield %next : i1
    }
    %h2 = llvm.call @codec_ws_stat(%c0) : (i64) -> i64
    %dh2 = arith.cmpi ugt, %h2, %h1 : i64
    %dgood = arith.andi %again, %dh2 : i1
    %ad = func.call @t_expect(%a3, %dgood, %c6) : (i64, i1, i64) -> i64
    // Pressure empties the slots.
    %held = llvm.call @codec_ws_stat(%c2) : (i64) -> i64
    %r0 = llvm.call @codec_ws_stat(%c3) : (i64) -> i64
    %pg = llvm.call @pressure_reclaim(%c3) : (i64) -> i64
    %held1 = llvm.call @codec_ws_stat(%c2) : (i64) -> i64
    %r1 = llvm.call @codec_ws_stat(%c3) : (i64) -> i64
    %some = arith.cmpi sgt, %held, %c0 : i64
    %empty = arith.cmpi eq, %held1, %c0 : i64
    %dr = arith.subi %r1, %r0 : i64
    %all = arith.cmpi sge, %dr, %held : i64
    %e01 = arith.andi %some, %empty : i1
    %e = arith.andi %e01, %all : i1
    %c5 = arith.constant 5 : i64
    %a4 = func.call @t_expect(%ad, %e, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %a4 : i64
  }
}
