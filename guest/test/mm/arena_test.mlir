// Region arena tests (mm/arena.mlir).
//
// test_arena: in an arena with 64-byte chunks an 8-byte then a 16-byte
//   (16-aligned) allocation are aligned and adjacent within one chunk;
//   releasing to a mark makes the next allocation reuse the same address;
//   a 1000-byte 64-aligned allocation gets its own chunk and, after a
//   release to the mark taken before it, the next small allocation is
//   back at the address it had before; a release to 0 rewinds everything.
// test_arena_scratch: sched_scratch returns the same arena on every call
//   of one task, a different one in another task, and the spawned task's
//   arena (with an allocation still in it) is reclaimed at its exit.
// test_arena_reclaim: memory pressure (pressure_reclaim, which runs the
//   arena shrinker) leaves a chunk holding a scope in progress alone, its
//   data intact; once the scope is released the chunk is freed (the arena
//   holds no chunk, the trimmed-bytes count grew) and the arena still
//   allocates afterwards.
module {
  llvm.func @pressure_reclaim(i64) -> i64
  llvm.func @arena_stat(i64) -> i64
  llvm.func @arena_new(i64) -> !llvm.ptr
  llvm.func @arena_alloc(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @arena_mark(!llvm.ptr) -> i64
  llvm.func @arena_release(!llvm.ptr, i64)
  llvm.func @arena_destroy(!llvm.ptr)
  llvm.func @sched_scratch() -> !llvm.ptr
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @addr(%p: !llvm.ptr) -> i64 {
    %q = llvm.ptrtoint %p : !llvm.ptr to i64
    return %q : i64
  }

  func.func @test_arena() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ar = llvm.call @arena_new(%c64) : (i64) -> !llvm.ptr
    %made = llvm.icmp "ne" %ar, %null : !llvm.ptr
    %e0 = llvm.call @t_expect(%c0, %made, %c1) : (i64, i1, i64) -> i64
    %a = llvm.call @arena_alloc(%ar, %c8, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %b = llvm.call @arena_alloc(%ar, %c16, %c16) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %ai = func.call @addr(%a) : (!llvm.ptr) -> i64
    %bi = func.call @addr(%b) : (!llvm.ptr) -> i64
    %bal = arith.andi %bi, %c15 : i64
    %e1 = llvm.call @t_expect_eq(%e0, %bal, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %gap = arith.subi %bi, %ai : i64
    %near = arith.cmpi ule, %gap, %c16 : i64
    %pos = arith.cmpi ugt, %bi, %ai : i64
    %adj = arith.andi %near, %pos : i1
    %e2 = llvm.call @t_expect(%e1, %adj, %c3) : (i64, i1, i64) -> i64
    // Scoped release reuses the space.
    %m = llvm.call @arena_mark(%ar) : (!llvm.ptr) -> i64
    %x = llvm.call @arena_alloc(%ar, %c8, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @arena_release(%ar, %m) : (!llvm.ptr, i64) -> ()
    %y = llvm.call @arena_alloc(%ar, %c8, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %xi = func.call @addr(%x) : (!llvm.ptr) -> i64
    %yi = func.call @addr(%y) : (!llvm.ptr) -> i64
    %e3 = llvm.call @t_expect_eq(%e2, %yi, %xi, %c4) : (i64, i64, i64, i64) -> i64
    llvm.call @arena_release(%ar, %m) : (!llvm.ptr, i64) -> ()
    // An oversized request gets its own chunk, freed by the release.
    %big = llvm.call @arena_alloc(%ar, %c1000, %c64) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %gi = func.call @addr(%big) : (!llvm.ptr) -> i64
    %gal = arith.andi %gi, %c63 : i64
    %gok = llvm.icmp "ne" %big, %null : !llvm.ptr
    %e4 = llvm.call @t_expect(%e3, %gok, %c5) : (i64, i1, i64) -> i64
    %e5 = llvm.call @t_expect_eq(%e4, %gal, %c0, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @arena_release(%ar, %m) : (!llvm.ptr, i64) -> ()
    %w = llvm.call @arena_alloc(%ar, %c8, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %wi = func.call @addr(%w) : (!llvm.ptr) -> i64
    %e6 = llvm.call @t_expect_eq(%e5, %wi, %xi, %c7) : (i64, i64, i64, i64) -> i64
    // Release to 0 rewinds to the first allocation.
    llvm.call @arena_release(%ar, %c0) : (!llvm.ptr, i64) -> ()
    %v = llvm.call @arena_alloc(%ar, %c8, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %vi = func.call @addr(%v) : (!llvm.ptr) -> i64
    %c9 = arith.constant 9 : i64
    %e7 = llvm.call @t_expect_eq(%e6, %vi, %ai, %c9) : (i64, i64, i64, i64) -> i64
    llvm.call @arena_destroy(%ar) : (!llvm.ptr) -> ()
    return %e7 : i64
  }

  // Child: its scratch arena differs from the parent's (passed in arg),
  // and an allocation is left in it for the exit path to reclaim.
  func.func private @scratch_child(%parent: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %s = llvm.call @sched_scratch() : () -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %s, %null : !llvm.ptr
    %other = llvm.icmp "ne" %s, %parent : !llvm.ptr
    %ok0 = arith.andi %some, %other : i1
    %p = llvm.call @arena_alloc(%s, %c64, %c64) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %pok = llvm.icmp "ne" %p, %null : !llvm.ptr
    %ok = arith.andi %ok0, %pok : i1
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }

  func.func @test_arena_scratch() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s1 = llvm.call @sched_scratch() : () -> !llvm.ptr
    %s2 = llvm.call @sched_scratch() : () -> !llvm.ptr
    %some = llvm.icmp "ne" %s1, %null : !llvm.ptr
    %e0 = llvm.call @t_expect(%c0, %some, %c1) : (i64, i1, i64) -> i64
    %same = llvm.icmp "eq" %s1, %s2 : !llvm.ptr
    %e1 = llvm.call @t_expect(%e0, %same, %c2) : (i64, i1, i64) -> i64
    %t = work.spawn @scratch_child(%s1) io
    %r = work.join %t
    %e2 = llvm.call @t_expect_eq(%e1, %r, %c0, %c3) : (i64, i64, i64, i64) -> i64
    return %e2 : i64
  }

  func.func @test_arena_reclaim() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %chunk = arith.constant 8192 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %a = llvm.call @arena_new(%chunk) : (i64) -> !llvm.ptr
    %m = llvm.call @arena_mark(%a) : (!llvm.ptr) -> i64
    %n = arith.constant 512 : i64
    %p = llvm.call @arena_alloc(%a, %n, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %tag = arith.constant 6148914691236517205 : i64
    llvm.store %tag, %p : i64, !llvm.ptr
    %lvl = arith.constant 2 : i64
    %r1 = llvm.call @pressure_reclaim(%lvl) : (i64) -> i64
    // The scope is live: chunk and data stay.
    %ch1 = layout.load %a, @arena::@chunk : !llvm.ptr -> !llvm.ptr
    %kept = llvm.icmp "ne" %ch1, %z : !llvm.ptr
    %e1 = llvm.call @t_expect(%c0, %kept, %c1) : (i64, i1, i64) -> i64
    %v = llvm.load %p : !llvm.ptr -> i64
    %e2 = llvm.call @t_expect_eq(%e1, %v, %tag, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @arena_release(%a, %m) : (!llvm.ptr, i64) -> ()
    // Released: the ordinary chunk is kept by release, trimmed by reclaim.
    %ch2 = layout.load %a, @arena::@chunk : !llvm.ptr -> !llvm.ptr
    %still = llvm.icmp "ne" %ch2, %z : !llvm.ptr
    %e3 = llvm.call @t_expect(%e2, %still, %c3) : (i64, i1, i64) -> i64
    %t0 = llvm.call @arena_stat(%c2) : (i64) -> i64
    %r2 = llvm.call @pressure_reclaim(%lvl) : (i64) -> i64
    %ch3 = layout.load %a, @arena::@chunk : !llvm.ptr -> !llvm.ptr
    %gone = llvm.icmp "eq" %ch3, %z : !llvm.ptr
    %e4 = llvm.call @t_expect(%e3, %gone, %c4) : (i64, i1, i64) -> i64
    %t1 = llvm.call @arena_stat(%c2) : (i64) -> i64
    %grew = arith.subi %t1, %t0 : i64
    %hdr = layout.size @arena_chunk
    %want = arith.addi %chunk, %hdr : i64
    %more = arith.cmpi uge, %grew, %want : i64
    %e5 = llvm.call @t_expect(%e4, %more, %c5) : (i64, i1, i64) -> i64
    %q = llvm.call @arena_alloc(%a, %n, %c8) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %q, %z : !llvm.ptr
    %c6 = arith.constant 6 : i64
    %e6 = llvm.call @t_expect(%e5, %ok, %c6) : (i64, i1, i64) -> i64
    llvm.call @arena_destroy(%a) : (!llvm.ptr) -> ()
    return %e6 : i64
  }
}
