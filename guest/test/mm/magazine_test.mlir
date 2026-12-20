// Magazine layer (guest/mm/magazine.mlir) against a counting backing layer.
//
// test_magazine_exchange: 4-round magazines, at most one full magazine in
// the depot, refills of 2.  A first get refills (rounds 100, 101); puts of
// 1..12 fill the loaded magazine, rotate it to previous, hand a full one to
// the depot and, with the depot at its bound, spill the previous one
// (4 rounds) and reuse it.  Gets then return 12, 11 .. 8 (LIFO, previous
// swapped in), 3 2 1 100 (the depot's full magazine) and a refill's 103,
// 102.  Draining frees all 3 magazines.
// test_magazine_nomem: when no magazine memory exists, single rounds go
// straight through refill and spill.
module {
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @mag_bytes(i64) -> i64
  llvm.func @mag_depot_init(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @mag_get(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
  llvm.func @mag_put(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @mag_pair_drain(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mag_depot_drain(!llvm.ptr) -> i64

  // Counters: next refill value, rounds spilled, magazines allocated and
  // freed.
  llvm.mlir.global internal @next_round(0 : i64) : i64
  llvm.mlir.global internal @spilled(0 : i64) : i64
  llvm.mlir.global internal @mags_new(0 : i64) : i64
  llvm.mlir.global internal @mags_freed(0 : i64) : i64

  func.func private @bump(%g: !llvm.ptr, %d: i64) -> i64 {
    %v = llvm.load %g : !llvm.ptr -> i64
    %n = arith.addi %v, %d : i64
    llvm.store %n, %g : i64, !llvm.ptr
    return %v : i64
  }
  func.func private @read(%g: !llvm.ptr) -> i64 {
    %v = llvm.load %g : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @refill(%ctx: !llvm.ptr, %arg: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @next_round : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @bump(%g, %c1) : (!llvm.ptr, i64) -> i64
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    return %n : i64
  }
  func.func private @spill(%ctx: !llvm.ptr, %arg: i64, %items: !llvm.ptr, %n: i64) {
    %g = llvm.mlir.addressof @spilled : !llvm.ptr
    %o = func.call @bump(%g, %n) : (!llvm.ptr, i64) -> i64
    return
  }
  func.func private @mnew(%ctx: !llvm.ptr, %rounds: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @mags_new : !llvm.ptr
    %o = func.call @bump(%g, %c1) : (!llvm.ptr, i64) -> i64
    %b = llvm.call @mag_bytes(%rounds) : (i64) -> i64
    %m = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    return %m : !llvm.ptr
  }
  func.func private @mnew_none(%ctx: !llvm.ptr, %rounds: i64) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    return %z : !llvm.ptr
  }
  func.func private @mfree(%ctx: !llvm.ptr, %rounds: i64, %m: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @mags_freed : !llvm.ptr
    %o = func.call @bump(%g, %c1) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return
  }

  func.func private @reset(%start: i64) {
    %c0 = arith.constant 0 : i64
    %g0 = llvm.mlir.addressof @next_round : !llvm.ptr
    llvm.store %start, %g0 : i64, !llvm.ptr
    %g1 = llvm.mlir.addressof @spilled : !llvm.ptr
    llvm.store %c0, %g1 : i64, !llvm.ptr
    %g2 = llvm.mlir.addressof @mags_new : !llvm.ptr
    llvm.store %c0, %g2 : i64, !llvm.ptr
    %g3 = llvm.mlir.addressof @mags_freed : !llvm.ptr
    llvm.store %c0, %g3 : i64, !llvm.ptr
    return
  }

  // Next round, or -1 on a miss.
  func.func private @mag_take(%d: !llvm.ptr, %pair: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ok = llvm.call @mag_get(%d, %pair, %slot) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %v = llvm.load %slot : !llvm.ptr -> i64
    %r = arith.select %ok, %v, %m1 : i64
    return %r : i64
  }

  func.func @test_magazine_exchange() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c13 = arith.constant 13 : i64
    %c100 = arith.constant 100 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @reset(%c100) : (i64) -> ()
    %dsz = layout.size @mag_depot
    %psz = layout.size @mag_pair
    %d = llvm.alloca %dsz x i8 {alignment = 64 : i64} : (i64) -> !llvm.ptr
    %pair = llvm.alloca %psz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %z, %pair, @mag_pair::@loaded : !llvm.ptr, !llvm.ptr
    layout.store %z, %pair, @mag_pair::@prev : !llvm.ptr, !llvm.ptr
    %fr = work.fn_addr @refill
    %fs = work.fn_addr @spill
    %fn = work.fn_addr @mnew
    %ff = work.fn_addr @mfree
    // arg = rounds, so mnew knows the magazine size.
    llvm.call @mag_depot_init(%d, %c4, %c1, %c2, %z, %c4, %fr, %fs, %fn, %ff) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %g0 = func.call @mag_take(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    %c101 = arith.constant 101 : i64
    %r0 = llvm.call @t_expect_eq(%c0, %g0, %c101, %c1) : (i64, i64, i64, i64) -> i64
    scf.for %v = %c1 to %c13 step %c1 : i64 {
      llvm.call @mag_put(%d, %pair, %v) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %gs = llvm.mlir.addressof @spilled : !llvm.ptr
    %sp = func.call @read(%gs) : (!llvm.ptr) -> i64
    %r1 = llvm.call @t_expect_eq(%r0, %sp, %c4, %c2) : (i64, i64, i64, i64) -> i64
    %gn = llvm.mlir.addressof @mags_new : !llvm.ptr
    %nn = func.call @read(%gn) : (!llvm.ptr) -> i64
    %r2 = llvm.call @t_expect_eq(%r1, %nn, %c3, %c3) : (i64, i64, i64, i64) -> i64
    // Expected gets, packed 8 bits each from the low byte: 12 11 10 9 8 3
    // 2 1, then 100 103 102.
    %want_lo = arith.constant 72623877037624076 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %r3 = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %r2) -> (i64) : i64 {
      %g = func.call @mag_take(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
      %sh = arith.muli %i, %c8 : i64
      %w0 = arith.shrui %want_lo, %sh : i64
      %w = arith.andi %w0, %c255 : i64
      %code = arith.addi %i, %c4 : i64
      %a = llvm.call @t_expect_eq(%acc, %g, %w, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a : i64
    }
    %h0 = func.call @mag_take(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    %h1 = func.call @mag_take(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    %h2 = func.call @mag_take(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    %c102 = arith.constant 102 : i64
    %c103 = arith.constant 103 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %r4 = llvm.call @t_expect_eq(%r3, %h0, %c100, %c20) : (i64, i64, i64, i64) -> i64
    %r5 = llvm.call @t_expect_eq(%r4, %h1, %c103, %c21) : (i64, i64, i64, i64) -> i64
    %r6 = llvm.call @t_expect_eq(%r5, %h2, %c102, %c22) : (i64, i64, i64, i64) -> i64
    %dp = llvm.call @mag_pair_drain(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    %dd = llvm.call @mag_depot_drain(%d) : (!llvm.ptr) -> i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %drained = arith.addi %dp, %dd : i64
    %r7 = llvm.call @t_expect_eq(%r6, %drained, %c0, %c23) : (i64, i64, i64, i64) -> i64
    %gf = llvm.mlir.addressof @mags_freed : !llvm.ptr
    %nf = func.call @read(%gf) : (!llvm.ptr) -> i64
    %r8 = llvm.call @t_expect_eq(%r7, %nf, %c3, %c24) : (i64, i64, i64, i64) -> i64
    %sp2 = func.call @read(%gs) : (!llvm.ptr) -> i64
    %r9 = llvm.call @t_expect_eq(%r8, %sp2, %c4, %c25) : (i64, i64, i64, i64) -> i64
    return %r9 : i64
  }

  func.func @test_magazine_nomem() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c50 = arith.constant 50 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @reset(%c50) : (i64) -> ()
    %dsz = layout.size @mag_depot
    %psz = layout.size @mag_pair
    %d = llvm.alloca %dsz x i8 {alignment = 64 : i64} : (i64) -> !llvm.ptr
    %pair = llvm.alloca %psz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %z, %pair, @mag_pair::@loaded : !llvm.ptr, !llvm.ptr
    layout.store %z, %pair, @mag_pair::@prev : !llvm.ptr, !llvm.ptr
    %fr = work.fn_addr @refill
    %fs = work.fn_addr @spill
    %fn = work.fn_addr @mnew_none
    %ff = work.fn_addr @mfree
    llvm.call @mag_depot_init(%d, %c4, %c0, %c4, %z, %c4, %fr, %fs, %fn, %ff) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %g0 = func.call @mag_take(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    %g1 = func.call @mag_take(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    %c51 = arith.constant 51 : i64
    %r0 = llvm.call @t_expect_eq(%c0, %g0, %c50, %c1) : (i64, i64, i64, i64) -> i64
    %r1 = llvm.call @t_expect_eq(%r0, %g1, %c51, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @mag_put(%d, %pair, %g0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @mag_put(%d, %pair, %g1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @mag_put(%d, %pair, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %gs = llvm.mlir.addressof @spilled : !llvm.ptr
    %sp = func.call @read(%gs) : (!llvm.ptr) -> i64
    %r2 = llvm.call @t_expect_eq(%r1, %sp, %c3, %c3) : (i64, i64, i64, i64) -> i64
    %dp = llvm.call @mag_pair_drain(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    %r3 = llvm.call @t_expect_eq(%r2, %dp, %c0, %c4) : (i64, i64, i64, i64) -> i64
    return %r3 : i64
  }
}
