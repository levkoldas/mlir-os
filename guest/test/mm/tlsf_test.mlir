// TLSF pool (guest/mm/tlsf.mlir) and alloc_var (guest/mm/heap.mlir).
//
// test_tlsf_pool, on a private pool:
//   - blocks of 100, 5000 and 70000 bytes come from one area, 16-byte
//     aligned, disjoint (each filled with its own pattern and checked);
//   - the 70000-byte block uses less than 70000 * 17/16 + 48 bytes (good
//     fit: no power-of-two rounding);
//   - after freeing the 5000-byte block, a 4000-byte request takes the
//     same address (the smallest fitting list is searched first);
//   - two 1.5 MiB blocks need a second area; freeing everything keeps one
//     spare area and returns the other (areas 2 -> 1) with nothing in use.
// test_alloc_var: alloc_var serves 70000 bytes from the shared pool and
// free() returns it (the pool's blocks in use go back to the start count).
module {
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @alloc_var(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @tlsf_alloc(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @tlsf_free(!llvm.ptr)
  llvm.func @tlsf_stat(!llvm.ptr, i64) -> i64
  llvm.func @var_stat(i64) -> i64

  // True when the n bytes at p all equal v.
  func.func private @all_eq(%p: !llvm.ptr, %n: i64, %v: i8) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %t) -> (i1) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %e = arith.cmpi eq, %b, %v : i8
      %a = arith.andi %acc, %e : i1
      scf.yield %a : i1
    }
    return %r : i1
  }

  func.func private @aligned16(%p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c15 = arith.constant 15 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "ne" %p, %z : !llvm.ptr
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %m = arith.andi %pi, %c15 : i64
    %al = arith.cmpi eq, %m, %c0 : i64
    %r = arith.andi %nn, %al : i1
    return %r : i1
  }

  func.func @test_tlsf_pool() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %psz = layout.size @tlsf_pool
    %pool = llvm.call @alloc_zeroed(%psz) : (i64) -> !llvm.ptr
    %n100 = arith.constant 100 : i64
    %n5000 = arith.constant 5000 : i64
    %n70k = arith.constant 70000 : i64
    %a = llvm.call @tlsf_alloc(%pool, %n100) : (!llvm.ptr, i64) -> !llvm.ptr
    %b = llvm.call @tlsf_alloc(%pool, %n5000) : (!llvm.ptr, i64) -> !llvm.ptr
    %used0 = llvm.call @tlsf_stat(%pool, %c2) : (!llvm.ptr, i64) -> i64
    %c = llvm.call @tlsf_alloc(%pool, %n70k) : (!llvm.ptr, i64) -> !llvm.ptr
    %used1 = llvm.call @tlsf_stat(%pool, %c2) : (!llvm.ptr, i64) -> i64
    %aa = func.call @aligned16(%a) : (!llvm.ptr) -> i1
    %ba = func.call @aligned16(%b) : (!llvm.ptr) -> i1
    %ca = func.call @aligned16(%c) : (!llvm.ptr) -> i1
    %al0 = arith.andi %aa, %ba : i1
    %al = arith.andi %al0, %ca : i1
    %e1 = llvm.call @t_expect(%c0, %al, %c1) : (i64, i1, i64) -> i64
    %areas = llvm.call @tlsf_stat(%pool, %c0) : (!llvm.ptr, i64) -> i64
    %e2 = llvm.call @t_expect_eq(%e1, %areas, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %v1 = arith.constant 17 : i8
    %v2 = arith.constant 34 : i8
    %v3 = arith.constant 51 : i8
    %f1 = llvm.call @memset(%a, %v1, %n100) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %f2 = llvm.call @memset(%b, %v2, %n5000) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %f3 = llvm.call @memset(%c, %v3, %n70k) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %ok1 = func.call @all_eq(%a, %n100, %v1) : (!llvm.ptr, i64, i8) -> i1
    %ok2 = func.call @all_eq(%b, %n5000, %v2) : (!llvm.ptr, i64, i8) -> i1
    %ok3 = func.call @all_eq(%c, %n70k, %v3) : (!llvm.ptr, i64, i8) -> i1
    %ok12 = arith.andi %ok1, %ok2 : i1
    %ok = arith.andi %ok12, %ok3 : i1
    %c3 = arith.constant 3 : i64
    %e3 = llvm.call @t_expect(%e2, %ok, %c3) : (i64, i1, i64) -> i64
    // Good fit: the 70000-byte block's payload is below 70000 * 17/16.
    %got = arith.subi %used1, %used0 : i64
    %bound = arith.constant 74423 : i64
    %fit = arith.cmpi ult, %got, %bound : i64
    %ge = arith.cmpi uge, %got, %n70k : i64
    %fitok = arith.andi %fit, %ge : i1
    %c4 = arith.constant 4 : i64
    %e4 = llvm.call @t_expect(%e3, %fitok, %c4) : (i64, i1, i64) -> i64
    // Reuse of the freed 5000-byte block for 4000 bytes.
    llvm.call @tlsf_free(%b) : (!llvm.ptr) -> ()
    %n4000 = arith.constant 4000 : i64
    %d = llvm.call @tlsf_alloc(%pool, %n4000) : (!llvm.ptr, i64) -> !llvm.ptr
    %same = llvm.icmp "eq" %d, %b : !llvm.ptr
    %e5 = llvm.call @t_expect(%e4, %same, %c5) : (i64, i1, i64) -> i64
    // A second area for two 1.5 MiB blocks.
    %big = arith.constant 1572864 : i64
    %x = llvm.call @tlsf_alloc(%pool, %big) : (!llvm.ptr, i64) -> !llvm.ptr
    %y = llvm.call @tlsf_alloc(%pool, %big) : (!llvm.ptr, i64) -> !llvm.ptr
    %areas2 = llvm.call @tlsf_stat(%pool, %c0) : (!llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %e6 = llvm.call @t_expect_eq(%e5, %areas2, %c2, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @tlsf_free(%a) : (!llvm.ptr) -> ()
    llvm.call @tlsf_free(%c) : (!llvm.ptr) -> ()
    llvm.call @tlsf_free(%d) : (!llvm.ptr) -> ()
    llvm.call @tlsf_free(%x) : (!llvm.ptr) -> ()
    llvm.call @tlsf_free(%y) : (!llvm.ptr) -> ()
    %areas3 = llvm.call @tlsf_stat(%pool, %c0) : (!llvm.ptr, i64) -> i64
    %c7 = arith.constant 7 : i64
    %e7 = llvm.call @t_expect_eq(%e6, %areas3, %c1, %c7) : (i64, i64, i64, i64) -> i64
    %inuse = llvm.call @tlsf_stat(%pool, %c5) : (!llvm.ptr, i64) -> i64
    %c8 = arith.constant 8 : i64
    %e8 = llvm.call @t_expect_eq(%e7, %inuse, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %fb = llvm.call @tlsf_stat(%pool, %c6) : (!llvm.ptr, i64) -> i64
    %c9 = arith.constant 9 : i64
    %e9 = llvm.call @t_expect_eq(%e8, %fb, %c1, %c9) : (i64, i64, i64, i64) -> i64
    return %e9 : i64
  }

  func.func @test_alloc_var() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %before = llvm.call @var_stat(%c5) : (i64) -> i64
    %n = arith.constant 70000 : i64
    %p = llvm.call @alloc_var(%n) : (i64) -> !llvm.ptr
    %ok = func.call @aligned16(%p) : (!llvm.ptr) -> i1
    %e1 = llvm.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    %v = arith.constant 90 : i8
    %f = llvm.call @memset(%p, %v, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %during = llvm.call @var_stat(%c5) : (i64) -> i64
    %grew = arith.subi %during, %before : i64
    %e2 = llvm.call @t_expect_eq(%e1, %grew, %c1, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    %after = llvm.call @var_stat(%c5) : (i64) -> i64
    %c3 = arith.constant 3 : i64
    %e3 = llvm.call @t_expect_eq(%e2, %after, %before, %c3) : (i64, i64, i64, i64) -> i64
    return %e3 : i64
  }
}
