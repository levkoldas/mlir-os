// The GEMM Transform schedule (compiler/transforms/gemm.mlir with the
// autotuned gemm.tuned) on the guest: row bands as work.parallel_for tasks,
// packed A blocks and B panels in the caller's workspace, vector register
// tiles, scalar edge tiles.
//   test_gemm_packed  C += A B for 203 x 157 x 301 (no dimension a multiple
//       of any tile: edge rows, columns and k blocks) and 64 x 48 x 40 (the
//       audio high-pass's shape), A and B with row strides beyond their
//       widths, C prefilled: every element within (K + 2) u sum |a||b| + |c|
//       of an f64 reference (Higham, "Accuracy and Stability of Numerical
//       Algorithms", 2nd ed., section 3.1); gemm_workspace of no rows is 0.
//   test_gemm_bench  512 x 512 x 512: prints TSC cycles per multiply-add
//       (x 100), best of 3, for the reference loop nest (i, k, j order, so
//       LLVM vectorises its inner loop) and the scheduled GEMM:
//         bench: gemm 512^3 loops X.XX -> scheduled Y.YY cycles/MAC (x100)
//       and checks the two results agree.
module attributes {ring0.schedule = "gemm"} {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @gemm_workspace(i64, i64, i64) -> i64

  llvm.mlir.global internal constant @m_bench("bench: gemm 512^3 loops \00")
  llvm.mlir.global internal constant @m_arrow(" -> scheduled \00")
  llvm.mlir.global internal constant @m_unit(" cycles/MAC (x100)\0A\00")

  func.func private @gemm(%a: memref<?x?xf32, strided<[?, 1]>>, %b: memref<?x?xf32, strided<[?, 1]>>, %c: memref<?x?xf32, strided<[?, 1]>>, %ws: memref<?xf32>) {
    linalg.matmul ins(%a, %b : memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>) outs(%c : memref<?x?xf32, strided<[?, 1]>>)
    return
  }

  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @stf(%b: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }
  func.func private @mat(%p: !llvm.ptr, %rows: i64, %cols: i64, %ld: i64) -> memref<?x?xf32, strided<[?, 1]>> {
    %c1 = arith.constant 1 : i64
    %v = layout.view %p sizes(%rows, %cols) strides(%ld, %c1) : memref<?x?xf32, strided<[?, 1]>>
    return %v : memref<?x?xf32, strided<[?, 1]>>
  }
  // n pseudo-random f32 in [-1, 1) (64-bit LCG, Knuth MMIX constants).
  func.func private @noise(%b: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %half = arith.constant 8388608 : i64
    %scale = arith.constant 1.1920928955078125e-07 : f32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %h = arith.shrui %x2, %c40 : i64
      %s = arith.subi %h, %half : i64
      %f = arith.sitofp %s : i64 to f32
      %u = arith.mulf %f, %scale : f32
      func.call @stf(%b, %i, %u) : (!llvm.ptr, i64, f32) -> ()
      scf.yield %x2 : i64
    }
    return
  }
  // C += A B in the i, k, j order (inner loop unit stride in B and C).
  func.func private @ref_loops(%a: !llvm.ptr, %lda: i64, %b: !llvm.ptr, %ldb: i64, %c: !llvm.ptr, %ldc: i64, %m: i64, %n: i64, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %m step %c1 : i64 {
      %ar = arith.muli %i, %lda : i64
      %cr = arith.muli %i, %ldc : i64
      scf.for %l = %c0 to %k step %c1 : i64 {
        %ai = arith.addi %ar, %l : i64
        %av = func.call @ldf(%a, %ai) : (!llvm.ptr, i64) -> f32
        %br = arith.muli %l, %ldb : i64
        scf.for %j = %c0 to %n step %c1 : i64 {
          %bi = arith.addi %br, %j : i64
          %bv = func.call @ldf(%b, %bi) : (!llvm.ptr, i64) -> f32
          %ci = arith.addi %cr, %j : i64
          %cv = func.call @ldf(%c, %ci) : (!llvm.ptr, i64) -> f32
          %p = arith.mulf %av, %bv : f32
          %s = arith.addf %cv, %p : f32
          func.call @stf(%c, %ci, %s) : (!llvm.ptr, i64, f32) -> ()
        }
      }
    }
    return
  }

  // One M x N x K case: true when every element is within its bound.
  func.func private @check(%m: i64, %n: i64, %k: i64, %seed: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %u = arith.constant 5.9604644775390625e-08 : f64
    %lda = arith.addi %k, %c3 : i64
    %ldb = arith.addi %n, %c5 : i64
    %ab0 = arith.muli %m, %lda : i64
    %bb0 = arith.muli %k, %ldb : i64
    %cb0 = arith.muli %m, %n : i64
    %ab = arith.muli %ab0, %c4 : i64
    %bb = arith.muli %bb0, %c4 : i64
    %cb = arith.muli %cb0, %c4 : i64
    %a = llvm.call @alloc_zeroed(%ab) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc_zeroed(%bb) : (i64) -> !llvm.ptr
    %c = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
    %c0p = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
    %s1 = arith.addi %seed, %c1 : i64
    %s2 = arith.addi %seed, %c2 : i64
    func.call @noise(%a, %ab0, %seed) : (!llvm.ptr, i64, i64) -> ()
    func.call @noise(%b, %bb0, %s1) : (!llvm.ptr, i64, i64) -> ()
    func.call @noise(%c, %cb0, %s2) : (!llvm.ptr, i64, i64) -> ()
    func.call @noise(%c0p, %cb0, %s2) : (!llvm.ptr, i64, i64) -> ()
    %wsn = func.call @gemm_workspace(%m, %n, %k) : (i64, i64, i64) -> i64
    %wsb = arith.muli %wsn, %c4 : i64
    %wsp = llvm.call @alloc_zeroed(%wsb) : (i64) -> !llvm.ptr
    %ws = layout.view %wsp sizes(%wsn) strides(%c1) : memref<?xf32>
    %av = func.call @mat(%a, %m, %k, %lda) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
    %bv = func.call @mat(%b, %k, %n, %ldb) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
    %cv = func.call @mat(%c, %m, %n, %n) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
    func.call @gemm(%av, %bv, %cv, %ws) : (memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>, memref<?xf32>) -> ()
    %true = arith.constant true
    %k2 = arith.addi %k, %c2 : i64
    %kf = arith.sitofp %k2 : i64 to f64
    %ku = arith.mulf %kf, %u : f64
    %zero = arith.constant 0.0 : f64
    %ok = scf.for %i = %c0 to %m step %c1 iter_args(%okr = %true) -> (i1) : i64 {
      %okj = scf.for %j = %c0 to %n step %c1 iter_args(%o = %okr) -> (i1) : i64 {
        %ci0 = arith.muli %i, %n : i64
        %ci = arith.addi %ci0, %j : i64
        %c0v = func.call @ldf(%c0p, %ci) : (!llvm.ptr, i64) -> f32
        %c0d = arith.extf %c0v : f32 to f64
        %ac0 = math.absf %c0d : f64
        %sums:2 = scf.for %l = %c0 to %k step %c1 iter_args(%s = %c0d, %sa = %ac0) -> (f64, f64) : i64 {
          %ai0 = arith.muli %i, %lda : i64
          %ai = arith.addi %ai0, %l : i64
          %bi0 = arith.muli %l, %ldb : i64
          %bi = arith.addi %bi0, %j : i64
          %x = func.call @ldf(%a, %ai) : (!llvm.ptr, i64) -> f32
          %y = func.call @ldf(%b, %bi) : (!llvm.ptr, i64) -> f32
          %xd = arith.extf %x : f32 to f64
          %yd = arith.extf %y : f32 to f64
          %p = arith.mulf %xd, %yd : f64
          %ap = math.absf %p : f64
          %s1n = arith.addf %s, %p : f64
          %sa1 = arith.addf %sa, %ap : f64
          scf.yield %s1n, %sa1 : f64, f64
        }
        %got = func.call @ldf(%c, %ci) : (!llvm.ptr, i64) -> f32
        %gd = arith.extf %got : f32 to f64
        %d = arith.subf %gd, %sums#0 : f64
        %ad = math.absf %d : f64
        %bound = arith.mulf %ku, %sums#1 : f64
        %in = arith.cmpf ole, %ad, %bound : f64
        %o1 = arith.andi %o, %in : i1
        scf.yield %o1 : i1
      }
      scf.yield %okj : i1
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    llvm.call @free(%c0p) : (!llvm.ptr) -> ()
    llvm.call @free(%wsp) : (!llvm.ptr) -> ()
    return %ok : i1
  }

  func.func @test_gemm_packed() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %m = arith.constant 203 : i64
    %n = arith.constant 157 : i64
    %k = arith.constant 301 : i64
    %s1 = arith.constant 17 : i64
    %s2 = arith.constant 29 : i64
    %ok1 = func.call @check(%m, %n, %k, %s1) : (i64, i64, i64, i64) -> i1
    %a1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %ok2 = func.call @check(%c64, %c48, %c40, %s2) : (i64, i64, i64, i64) -> i1
    %a2 = func.call @t_expect(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
    // No rows, no bands, no workspace.
    %w = func.call @gemm_workspace(%c0, %c48, %c40) : (i64, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %w, %c0 : i64
    %a3 = func.call @t_expect(%a2, %ok3, %c3) : (i64, i1, i64) -> i64
    return %a3 : i64
  }

  // v / 100 with two decimals.
  func.func private @put_cents(%v: i64) {
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c48 = arith.constant 48 : i64
    %q = arith.divui %v, %c100 : i64
    %r = arith.remui %v, %c100 : i64
    llvm.call @putu64(%q) : (i64) -> ()
    %dot = arith.constant 46 : i8
    llvm.call @putc(%dot) : (i8) -> ()
    %t = arith.divui %r, %c10 : i64
    %o = arith.remui %r, %c10 : i64
    %t48 = arith.addi %t, %c48 : i64
    %o48 = arith.addi %o, %c48 : i64
    %t8 = arith.trunci %t48 : i64 to i8
    %o8 = arith.trunci %o48 : i64 to i8
    llvm.call @putc(%t8) : (i8) -> ()
    llvm.call @putc(%o8) : (i8) -> ()
    return
  }

  func.func @test_gemm_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %c512 = arith.constant 512 : i64
    %max = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %nn = arith.muli %c512, %c512 : i64
    %bytes = arith.muli %nn, %c4 : i64
    %a = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %cr = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %cs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %s1 = arith.constant 3 : i64
    %s2 = arith.constant 4 : i64
    func.call @noise(%a, %nn, %s1) : (!llvm.ptr, i64, i64) -> ()
    func.call @noise(%b, %nn, %s2) : (!llvm.ptr, i64, i64) -> ()
    %wsn = func.call @gemm_workspace(%c512, %c512, %c512) : (i64, i64, i64) -> i64
    %wsb = arith.muli %wsn, %c4 : i64
    %wsp = llvm.call @alloc_zeroed(%wsb) : (i64) -> !llvm.ptr
    %ws = layout.view %wsp sizes(%wsn) strides(%c1) : memref<?xf32>
    %av = func.call @mat(%a, %c512, %c512, %c512) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
    %bv = func.call @mat(%b, %c512, %c512, %c512) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
    %cv = func.call @mat(%cs, %c512, %c512, %c512) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
    %best:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%br = %max, %bs = %max) -> (i64, i64) : i64 {
      %zr = llvm.call @memset(%cr, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %zs = llvm.call @memset(%cs, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %t0 = native.rdtsc
      func.call @ref_loops(%a, %c512, %b, %c512, %cr, %c512, %c512, %c512, %c512) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> ()
      %t1 = native.rdtsc
      func.call @gemm(%av, %bv, %cv, %ws) : (memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>, memref<?xf32>) -> ()
      %t2 = native.rdtsc
      %dr = arith.subi %t1, %t0 : i64
      %ds = arith.subi %t2, %t1 : i64
      %br1 = arith.minui %br, %dr : i64
      %bs1 = arith.minui %bs, %ds : i64
      scf.yield %br1, %bs1 : i64, i64
    }
    %macs = arith.muli %nn, %c512 : i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    %r1 = arith.muli %best#0, %c100 : i64
    %r2 = arith.muli %r1, %c100 : i64
    %rc = arith.divui %r2, %macs : i64
    func.call @put_cents(%rc) : (i64) -> ()
    %ma = llvm.mlir.addressof @m_arrow : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    %v1 = arith.muli %best#1, %c100 : i64
    %v2 = arith.muli %v1, %c100 : i64
    %vc = arith.divui %v2, %macs : i64
    func.call @put_cents(%vc) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    // The two results agree: both add the products in increasing k, but
    // the scheduled kernel per K block into its accumulator; with |a|, |b|
    // < 1 the difference stays far below 2^-12.
    %u = arith.constant 2.44140625e-04 : f32
    %true = arith.constant true
    %same = scf.for %i = %c0 to %nn step %c1 iter_args(%o = %true) -> (i1) : i64 {
      %x = func.call @ldf(%cr, %i) : (!llvm.ptr, i64) -> f32
      %y = func.call @ldf(%cs, %i) : (!llvm.ptr, i64) -> f32
      %d = arith.subf %x, %y : f32
      %ad = math.absf %d : f32
      %in = arith.cmpf ole, %ad, %u : f32
      %o1 = arith.andi %o, %in : i1
      scf.yield %o1 : i1
    }
    %r = func.call @t_expect(%c0, %same, %c1) : (i64, i1, i64) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%cr) : (!llvm.ptr) -> ()
    llvm.call @free(%cs) : (!llvm.ptr) -> ()
    llvm.call @free(%wsp) : (!llvm.ptr) -> ()
    return %r : i64
  }
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
}
