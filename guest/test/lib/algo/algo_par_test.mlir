// Parallel forms of the generic primitives against serial references in
// this file, and their timings.
//
// test_scan_par: inclusive and exclusive scans of pseudo-random i64 arrays
//   (lengths around @SCAN_BLOCK multiples and the cutoff, up to 1 Mi + 3)
//   equal the serial left-to-right scan element for element, totals too.
// test_fsum_par: kahan_sum_f64 of 1 Mi + 3
//   integers in +-2^20 offset by +2^60 / -2^60 in pairs (a naive sum
//   loses the small parts) is exactly the integer sum of the stored
//   values.
// test_runagg_par: run_total, run_sum and run_range_count of 600003
//   pseudo-random runs equal serial loops.
// test_algo_par_bench: scan, Kahan sum and run_sum from
//   4 Ki to 4 Mi elements, serial = the same call with preemption
//   disabled (the production serial path).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @scan_inclusive_i64(!llvm.ptr, i64) -> i64
  func.func private @scan_exclusive_i64(!llvm.ptr, i64) -> i64
  func.func private @kahan_sum_f64(!llvm.ptr, i64) -> f64
  func.func private @run_total(!llvm.ptr, i64) -> i64
  func.func private @run_sum(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @run_range_count(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @lens(dense<[0, 1, 16384, 32767, 32768, 32769, 49157, 1048579]> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @n_scan("scan_inclusive_i64\00")
  llvm.mlir.global internal constant @n_kahan("kahan_sum_f64\00")
  llvm.mlir.global internal constant @n_run("run_sum\00")

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  // Serial references.
  func.func private @ref_scan(%p: !llvm.ptr, %n: i64, %incl: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = func.call @ld(%p, %i) : (!llvm.ptr, i64) -> i64
      %s = arith.addi %acc, %x : i64
      %w = arith.select %incl, %s, %acc : i64
      func.call @st(%p, %i, %w) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %s : i64
    }
    return %t : i64
  }




  func.func @test_scan_par() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c2 = arith.constant 2 : i64
    %max = arith.constant 1048579 : i64
    %bytes = arith.muli %max, %c8 : i64
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %a = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %seed = arith.constant 99991 : i64
    func.call @t_fill_bytes(%src, %bytes, %seed) : (!llvm.ptr, i64, i64) -> ()
    %lens = llvm.mlir.addressof @lens : !llvm.ptr
    %c8n = arith.constant 8 : i64
    %r = scf.for %k = %c0 to %c8n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %n = func.call @ld(%lens, %k) : (!llvm.ptr, i64) -> i64
      %nb = arith.muli %n, %c8 : i64
      %code0 = arith.muli %k, %c4 : i64
      %x = scf.for %m = %c0 to %c2 step %c1 iter_args(%ac = %acc) -> (i64) : i64 {
        %incl = arith.cmpi eq, %m, %c0 : i64
        %u1 = llvm.call @memcpy(%a, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %u2 = llvm.call @memcpy(%b, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %t = scf.if %incl -> (i64) {
          %v = func.call @scan_inclusive_i64(%a, %n) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        } else {
          %v = func.call @scan_exclusive_i64(%a, %n) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        }
        %tr = func.call @ref_scan(%b, %n, %incl) : (!llvm.ptr, i64, i1) -> i64
        %m2 = arith.muli %m, %c2 : i64
        %e0 = arith.addi %code0, %m2 : i64
        %e1 = arith.addi %e0, %c1 : i64
        %y1 = func.call @t_expect_eq(%ac, %t, %tr, %e1) : (i64, i64, i64, i64) -> i64
        %same = func.call @t_memeq(%a, %b, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %e2 = arith.addi %e1, %c1 : i64
        %y2 = func.call @t_expect(%y1, %same, %e2) : (i64, i1, i64) -> i64
        scf.yield %y2 : i64
      }
      scf.yield %x : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // n doubles (top 52 bits of the generator's words, scaled to [-1, 1)).
  func.func private @fill_f64(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %scale = arith.constant 4.440892098500626e-16 : f64
    %bytes = arith.muli %n, %c8 : i64
    func.call @t_fill_bytes(%p, %bytes, %seed) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @ld(%p, %i) : (!llvm.ptr, i64) -> i64
      %w = arith.shrsi %v, %c12 : i64
      %f = arith.sitofp %w : i64 to f64
      %x = arith.mulf %f, %scale : f64
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %x, %q : f64, !llvm.ptr
    }
    return
  }

  func.func @test_fsum_par() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c44 = arith.constant 44 : i64
    %n = arith.constant 1048579 : i64
    %bytes = arith.muli %n, %c8 : i64
    %p = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %seed = arith.constant 424242 : i64
    func.call @fill_f64(%p, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    // Integers in +-2^20 (exact sum isum), every pair 2i, 2i+1 offset by
    // +2^60 and -2^60.
    %big = arith.constant 1.152921504606846976e18 : f64
    %isum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %x = llvm.load %q : !llvm.ptr -> f64
      %xi = arith.bitcast %x : f64 to i64
      %w = arith.shrsi %xi, %c44 : i64
      %wf = arith.sitofp %w : i64 to f64
      %odd0 = arith.andi %i, %c1 : i64
      %odd = arith.cmpi ne, %odd0, %c0 : i64
      %last = arith.subi %n, %c1 : i64
      %islast = arith.cmpi eq, %i, %last : i64
      %nb = arith.negf %big : f64
      %zero = arith.constant 0.0 : f64
      %off0 = arith.select %odd, %nb, %big : f64
      // The last element of an odd count has no partner.
      %oddn = arith.andi %n, %c1 : i64
      %nodd = arith.cmpi ne, %oddn, %c0 : i64
      %alone = arith.andi %islast, %nodd : i1
      %off = arith.select %alone, %zero, %off0 : f64
      %y = arith.addf %wf, %off : f64
      llvm.store %y, %q : f64, !llvm.ptr
      // Stored values are integers below 2^61 (w + 2^60 rounds to a
      // multiple of 256): their i64 sum is exact.
      %yi = arith.fptosi %y : f64 to i64
      %a = arith.addi %acc, %yi : i64
      scf.yield %a : i64
    }
    %k = func.call @kahan_sum_f64(%p, %n) : (!llvm.ptr, i64) -> f64
    %ki = arith.fptosi %k : f64 to i64
    %a2 = func.call @t_expect_eq(%c0, %ki, %isum, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  func.func @test_runagg_par() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c255 = arith.constant 255 : i64
    %n = arith.constant 600003 : i64
    %bytes = arith.muli %n, %c8 : i64
    %v = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %c = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %s1 = arith.constant 5 : i64
    %s2 = arith.constant 6 : i64
    func.call @t_fill_bytes(%v, %bytes, %s1) : (!llvm.ptr, i64, i64) -> ()
    func.call @t_fill_bytes(%c, %bytes, %s2) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %x = func.call @ld(%v, %i) : (!llvm.ptr, i64) -> i64
      %xs = arith.shrsi %x, %c40 : i64
      func.call @st(%v, %i, %xs) : (!llvm.ptr, i64, i64) -> ()
      %y = func.call @ld(%c, %i) : (!llvm.ptr, i64) -> i64
      %ys = arith.andi %y, %c255 : i64
      %y1 = arith.addi %ys, %c1 : i64
      func.call @st(%c, %i, %y1) : (!llvm.ptr, i64, i64) -> ()
    }
    %lo = arith.constant -1000000 : i64
    %hi = arith.constant 3000000 : i64
    %r:3 = scf.for %k = %c0 to %n step %c1 iter_args(%t = %c0, %s = %c0, %rc = %c0) -> (i64, i64, i64) : i64 {
      %x = func.call @ld(%v, %k) : (!llvm.ptr, i64) -> i64
      %y = func.call @ld(%c, %k) : (!llvm.ptr, i64) -> i64
      %t1 = arith.addi %t, %y : i64
      %m = arith.muli %x, %y : i64
      %s1x = arith.addi %s, %m : i64
      %ge = arith.cmpi sge, %x, %lo : i64
      %le = arith.cmpi sle, %x, %hi : i64
      %in = arith.andi %ge, %le : i1
      %add = arith.select %in, %y, %c0 : i64
      %rc1 = arith.addi %rc, %add : i64
      scf.yield %t1, %s1x, %rc1 : i64, i64, i64
    }
    %gt = func.call @run_total(%c, %n) : (!llvm.ptr, i64) -> i64
    %gs = func.call @run_sum(%v, %c, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %gr = func.call @run_range_count(%v, %c, %n, %lo, %hi) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %gt, %r#0, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %gs, %r#1, %c2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %gr, %r#2, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%v) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  // Bench callbacks; ctx = {p, n, q}.
  func.func private @cx(%ctx: !llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr) {
    %p = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %qp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %q = llvm.load %qp : !llvm.ptr -> !llvm.ptr
    return %p, %n, %q : !llvm.ptr, i64, !llvm.ptr
  }

  func.func private @b_scan_p(%ctx: !llvm.ptr) {
    %x:3 = func.call @cx(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr)
    %r = func.call @scan_inclusive_i64(%x#0, %x#1) : (!llvm.ptr, i64) -> i64
    return
  }

  func.func private @b_k_p(%ctx: !llvm.ptr) {
    %x:3 = func.call @cx(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr)
    %r = func.call @kahan_sum_f64(%x#0, %x#1) : (!llvm.ptr, i64) -> f64
    return
  }

  func.func private @b_run_p(%ctx: !llvm.ptr) {
    %x:3 = func.call @cx(%ctx) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr)
    %r = func.call @run_sum(%x#0, %x#2, %x#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  func.func @test_algo_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %lo = arith.constant 4096 : i64
    %top = arith.constant 4194304 : i64
    %bytes = arith.muli %top, %c8 : i64
    %p = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %q = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %s1 = arith.constant 11 : i64
    %s2 = arith.constant 12 : i64
    func.call @fill_f64(%p, %top, %s1) : (!llvm.ptr, i64, i64) -> ()
    func.call @t_fill_bytes(%q, %bytes, %s2) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %p, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %qp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %q, %qp : !llvm.ptr, !llvm.ptr
    %f2 = work.fn_addr @b_scan_p
    %f6 = work.fn_addr @b_k_p
    %f8 = work.fn_addr @b_run_p
    %m1 = llvm.mlir.addressof @n_scan : !llvm.ptr
    %m3 = llvm.mlir.addressof @n_kahan : !llvm.ptr
    %m4 = llvm.mlir.addressof @n_run : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      // The scans run on q (integers); the sums on p, run_sum on (q, q).
      llvm.store %q, %ctx : !llvm.ptr, !llvm.ptr
      %t1 = func.call @t_best3_serial_ns(%f2, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%f2, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m1, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %t7 = func.call @t_best3_serial_ns(%f8, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t8 = func.call @t_best3_ns(%f8, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m4, %n, %t7, %t8) : (!llvm.ptr, i64, i64, i64) -> ()
      llvm.store %p, %ctx : !llvm.ptr, !llvm.ptr
      %t5 = func.call @t_best3_serial_ns(%f6, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t6 = func.call @t_best3_ns(%f6, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m3, %n, %t5, %t6) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%q) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
