// DDSketch tests (lib/sketch/ddsketch.mlir).
//
// test_dds_accuracy  100k samples from three distributions (uniform on
//                    [1, 10^6]; log-uniform on [1, 2^48); 10% zeros and
//                    full-range 64-bit values): at 11 quantiles from 0.1%
//                    to the maximum the estimate is within the relative
//                    bound (alpha + 1e-8) x + 1/2 of the exact rank
//                    statistic (sorted copy).
// test_dds_merge     the same 100003-sample stream into one sketch and,
//                    round-robin, into four sketches merged into a fifth
//                    (in bucket ranges, then the rest, as core/trace.mlir)
//                    (one of them with samples still buffered): every
//                    permille quantile 0..1000 and the counts agree exactly.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sort_u64(!llvm.ptr, i64)
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @dds_add(!llvm.ptr, i64)
  llvm.func @dds_count(!llvm.ptr) -> i64
  llvm.func @dds_merge_bins(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @dds_merge_rest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @dds_quantile(!llvm.ptr, i64) -> i64

  func.func private @ddt_xorshift(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %a = arith.shli %x, %c7 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c9 : i64
    %x2 = arith.xori %x1, %b : i64
    return %x2 : i64
  }

  // Sample of distribution d from random word x.
  func.func private @ddt_sample(%d: i64, %x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c1e6 = arith.constant 1000000 : i64
    %isu = arith.cmpi eq, %d, %c0 : i64
    %islog = arith.cmpi eq, %d, %c1 : i64
    %u0 = arith.remui %x, %c1e6 : i64
    %u = arith.addi %u0, %c1 : i64
    %e = arith.remui %x, %c48 : i64
    %top = arith.shli %c1, %e : i64
    %lowm = arith.subi %top, %c1 : i64
    %r = arith.shrui %x, %c16 : i64
    %low = arith.andi %r, %lowm : i64
    %lg = arith.ori %top, %low : i64
    %t = arith.remui %r, %c10 : i64
    %zero = arith.cmpi eq, %t, %c0 : i64
    %wide = arith.select %zero, %c0, %x : i64
    %v0 = arith.select %islog, %lg, %wide : i64
    %v = arith.select %isu, %u, %v0 : i64
    return %v : i64
  }

  // Errors of distribution d (0 ok).
  func.func private @ddt_check(%d: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c999 = arith.constant 999 : i64
    %c1000 = arith.constant 1000 : i64
    %n = arith.constant 100000 : i64
    %seed = arith.constant 2685821657736338717 : i64
    %sz = layout.size @dds
    %s = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %bytes = arith.muli %n, %c8 : i64
    %vals = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %x = scf.for %i = %c0 to %n step %c1 iter_args(%y = %seed) -> (i64) : i64 {
      %y1 = func.call @ddt_xorshift(%y) : (i64) -> i64
      %v = func.call @ddt_sample(%d, %y1) : (i64, i64) -> i64
      llvm.call @dds_add(%s, %v) : (!llvm.ptr, i64) -> ()
      %p = llvm.getelementptr %vals[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
      scf.yield %y1 : i64
    }
    llvm.call @sort_u64(%vals, %n) : (!llvm.ptr, i64) -> ()
    %cnt = llvm.call @dds_count(%s) : (!llvm.ptr) -> i64
    %cok = arith.cmpi eq, %cnt, %n : i64
    %e0 = llvm.call @t_expect(%c0, %cok, %c1) : (i64, i1, i64) -> i64
    %ps = arith.constant dense<[1, 10, 50, 100, 250, 500, 750, 900, 990, 999, 1000]> : vector<11xi64>
    %c11 = arith.constant 11 : i64
    %alpha = arith.constant 0.01000001 : f64
    %half = arith.constant 0.5 : f64
    %e = scf.for %k = %c0 to %c11 step %c1 iter_args(%acc = %e0) -> (i64) : i64 {
      %ki = arith.index_cast %k : i64 to index
      %pm = vector.extract %ps[%ki] : i64 from vector<11xi64>
      %np = arith.muli %n, %pm : i64
      %np1 = arith.addi %np, %c999 : i64
      %rank = arith.divui %np1, %c1000 : i64
      %ri = arith.subi %rank, %c1 : i64
      %tp = llvm.getelementptr %vals[%ri] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %truth = llvm.load %tp : !llvm.ptr -> i64
      %q = llvm.call @dds_quantile(%s, %pm) : (!llvm.ptr, i64) -> i64
      %tf = arith.uitofp %truth : i64 to f64
      %qf = arith.uitofp %q : i64 to f64
      %diff = arith.subf %qf, %tf : f64
      %ad = math.absf %diff : f64
      %b0 = arith.mulf %tf, %alpha : f64
      %bound = arith.addf %b0, %half : f64
      %ok = arith.cmpf ole, %ad, %bound : f64
      %code = arith.addi %k, %c1 : i64
      %code2 = arith.muli %code, %c1000 : i64
      %code3 = arith.addi %code2, %d : i64
      %a1 = llvm.call @t_expect(%acc, %ok, %code3) : (i64, i1, i64) -> i64
      scf.yield %a1 : i64
    }
    llvm.call @free(%vals) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e : i64
  }

  func.func @test_dds_accuracy() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %e = scf.for %d = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %r = func.call @ddt_check(%d) : (i64) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      %a1 = llvm.call @t_expect(%acc, %ok, %r) : (i64, i1, i64) -> i64
      scf.yield %a1 : i64
    }
    return %e : i64
  }

  func.func @test_dds_merge() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c1001 = arith.constant 1001 : i64
    %n = arith.constant 100003 : i64
    %seed = arith.constant 4865540595714422341 : i64
    %sz = layout.size @dds
    %all = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %merged = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %parts_sz = arith.muli %sz, %c4 : i64
    %parts = llvm.call @alloc_zeroed(%parts_sz) : (i64) -> !llvm.ptr
    %x = scf.for %i = %c0 to %n step %c1 iter_args(%y = %seed) -> (i64) : i64 {
      %y1 = func.call @ddt_xorshift(%y) : (i64) -> i64
      %v = func.call @ddt_sample(%c1, %y1) : (i64, i64) -> i64
      llvm.call @dds_add(%all, %v) : (!llvm.ptr, i64) -> ()
      %j = arith.remui %i, %c4 : i64
      %off = arith.muli %j, %sz : i64
      %p = llvm.getelementptr %parts[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @dds_add(%p, %v) : (!llvm.ptr, i64) -> ()
      scf.yield %y1 : i64
    }
    // 100003 = 4 * 25000 + 3: parts 0..2 hold 25001 samples, one buffered.
    %pend0 = layout.load %parts, @dds::@npend : !llvm.ptr -> i64
    %buffered = arith.cmpi ne, %pend0, %c0 : i64
    %e0 = llvm.call @t_expect(%c0, %buffered, %c1) : (i64, i1, i64) -> i64
    // Split merge as core/trace.mlir does it: counts, then the buckets in
    // three ranges over every part, then the rest of each part.
    %cnts = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    scf.for %j = %c0 to %c4 step %c1 : i64 {
      %off = arith.muli %j, %sz : i64
      %p = llvm.getelementptr %parts[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pn = llvm.call @dds_count(%p) : (!llvm.ptr) -> i64
      %cp = llvm.getelementptr %cnts[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %pn, %cp : i64, !llvm.ptr
    }
    %nb = layout.constant @DDS_BUCKETS
    %b1 = arith.constant 1000 : i64
    %b2 = arith.constant 2000 : i64
    scf.for %j = %c0 to %c4 step %c1 : i64 {
      %off = arith.muli %j, %sz : i64
      %p = llvm.getelementptr %parts[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @dds_merge_bins(%merged, %p, %b1, %b2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      llvm.call @dds_merge_bins(%merged, %p, %c0, %b1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      llvm.call @dds_merge_bins(%merged, %p, %b2, %nb) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    scf.for %j = %c0 to %c4 step %c1 : i64 {
      %off = arith.muli %j, %sz : i64
      %p = llvm.getelementptr %parts[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp = llvm.getelementptr %cnts[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pn = llvm.load %cp : !llvm.ptr -> i64
      llvm.call @dds_merge_rest(%merged, %p, %pn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %na = llvm.call @dds_count(%all) : (!llvm.ptr) -> i64
    %nm = llvm.call @dds_count(%merged) : (!llvm.ptr) -> i64
    %ceq = arith.cmpi eq, %na, %nm : i64
    %e1 = llvm.call @t_expect(%e0, %ceq, %c2) : (i64, i1, i64) -> i64
    %e2 = scf.for %pm = %c0 to %c1001 step %c1 iter_args(%acc = %e1) -> (i64) : i64 {
      %qa = llvm.call @dds_quantile(%all, %pm) : (!llvm.ptr, i64) -> i64
      %qm = llvm.call @dds_quantile(%merged, %pm) : (!llvm.ptr, i64) -> i64
      %eq = arith.cmpi eq, %qa, %qm : i64
      %a1 = llvm.call @t_expect(%acc, %eq, %c3) : (i64, i1, i64) -> i64
      scf.yield %a1 : i64
    }
    llvm.call @free(%all) : (!llvm.ptr) -> ()
    llvm.call @free(%merged) : (!llvm.ptr) -> ()
    llvm.call @free(%parts) : (!llvm.ptr) -> ()
    return %e2 : i64
  }
}
