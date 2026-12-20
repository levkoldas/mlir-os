// render/scratchalloc: greedy-by-size placement.  Requests (bytes,
// first..last): A 4096 [0, 1], B 1000 [1, 2], C 3000 [2, 3], D 100
// [0, 3].  Sizes round to 64 (B 1024, D 128).  Placed largest first:
// A at 0; C at 0 (its interval misses A's); B overlaps A and C, so at
// 4096; D overlaps all three: at 5120.  The block is 5248 bytes and the
// pointers are base + offset.  A second frame after a reset reuses the
// block; bad requests are -EINVAL.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @sa_new() -> !llvm.ptr
  llvm.func @sa_free(!llvm.ptr)
  llvm.func @sa_reset(!llvm.ptr)
  llvm.func @sa_request(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sa_commit(!llvm.ptr) -> i64
  llvm.func @sa_ptr(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // Offset of handle h's memory from handle base's.
  func.func private @off(%a: !llvm.ptr, %h: i64, %base: !llvm.ptr) -> i64 {
    %p = llvm.call @sa_ptr(%a, %h) : (!llvm.ptr, i64) -> !llvm.ptr
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %bi = llvm.ptrtoint %base : !llvm.ptr to i64
    %d = arith.subi %pi, %bi : i64
    return %d : i64
  }

  func.func @test_scratchalloc() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %c3000 = arith.constant 3000 : i64
    %c4096 = arith.constant 4096 : i64
    %c5120 = arith.constant 5120 : i64
    %c5248 = arith.constant 5248 : i64
    %einval = arith.constant -22 : i64
    %a = llvm.call @sa_new() : () -> !llvm.ptr
    %ha = llvm.call @sa_request(%a, %c4096, %c0, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %hb = llvm.call @sa_request(%a, %c1000, %c1, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %hc = llvm.call @sa_request(%a, %c3000, %c2, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
    %hd = llvm.call @sa_request(%a, %c100, %c0, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
    %top = llvm.call @sa_commit(%a) : (!llvm.ptr) -> i64
    %base = llvm.call @sa_ptr(%a, %ha) : (!llvm.ptr, i64) -> !llvm.ptr
    %ob = func.call @off(%a, %hb, %base) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %oc = func.call @off(%a, %hc, %base) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %od = func.call @off(%a, %hd, %base) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%c0, %hd, %c3, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %top, %c5248, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %oc, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %ob, %c4096, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %od, %c5120, %c5) : (i64, i64, i64, i64) -> i64
    // Next frame: two disjoint targets share offset 0 in the same block.
    llvm.call @sa_reset(%a) : (!llvm.ptr) -> ()
    %h0 = llvm.call @sa_request(%a, %c3000, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %h1 = llvm.call @sa_request(%a, %c4096, %c1, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %top2 = llvm.call @sa_commit(%a) : (!llvm.ptr) -> i64
    %base2 = llvm.call @sa_ptr(%a, %h1) : (!llvm.ptr, i64) -> !llvm.ptr
    %o0 = func.call @off(%a, %h0, %base2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bi = llvm.ptrtoint %base : !llvm.ptr to i64
    %b2i = llvm.ptrtoint %base2 : !llvm.ptr to i64
    %e6 = func.call @t_expect_eq(%e5, %h0, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %top2, %c4096, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %o0, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %b2i, %bi, %c9) : (i64, i64, i64, i64) -> i64
    %bad = llvm.call @sa_request(%a, %c100, %c3, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %bad, %einval, %c10) : (i64, i64, i64, i64) -> i64
    llvm.call @sa_free(%a) : (!llvm.ptr) -> ()
    return %e10 : i64
  }
}
