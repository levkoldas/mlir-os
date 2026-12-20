// kahan_sum_f64 tests.
//
// test_reduce_known: small known sums, n = 0 / 1, and Neumaier's
//   {1, 1e100, 1, -1e100} case that plain Kahan summation gets wrong.
// test_reduce_exact: 2000 random arrays (length 0..300) of multiples of
//   2^-10 whose partial sums are all exactly representable, so the sum
//   must be the exact integer-derived one.
// test_reduce_large: 2^18 copies of 0.1 (exact sum = 2^18 * fl(0.1)):
//   it stays within a few ulps where naive summation drifts.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @kahan_sum_f64(!llvm.ptr, i64) -> f64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.mlir.global internal constant @rd_float(dense<[1.000000e+00, 1.000000e-08, -1.000000e+00, 1.000000e-08]> : tensor<4xf64>) : !llvm.array<4 x f64>
  llvm.mlir.global internal constant @rd_neumaier(dense<[1.000000e+00, 1.000000e+100, 1.000000e+00, -1.000000e+100]> : tensor<4xf64>) : !llvm.array<4 x f64>

  // |a - b| <= tol
  func.func private @near(%a: f64, %b: f64, %tol: f64) -> i1 {
    %d = arith.subf %a, %b : f64
    %nd = arith.negf %d : f64
    %lo = arith.cmpf ole, %nd, %tol : f64
    %hi = arith.cmpf ole, %d, %tol : f64
    %ok = arith.andi %lo, %hi : i1
    return %ok : i1
  }

  func.func @test_reduce_known() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %f0 = arith.constant 0.0 : f64
    %f1 = arith.constant 1.0 : f64
    %f2 = arith.constant 2.0 : f64
    %f136 = arith.constant 136.0 : f64
    %twoe8 = arith.constant 2.0e-08 : f64
    %tol = arith.constant 1.0e-22 : f64
    %ints = llvm.alloca %c16 x f64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %i1 = arith.addi %i, %c1 : i64
      %f = arith.uitofp %i1 : i64 to f64
      %q = llvm.getelementptr %ints[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %f, %q : f64, !llvm.ptr
    }
    %fl = llvm.mlir.addressof @rd_float : !llvm.ptr
    %nm = llvm.mlir.addressof @rd_neumaier : !llvm.ptr
    %k16 = llvm.call @kahan_sum_f64(%ints, %c16) : (!llvm.ptr, i64) -> f64
    %kf = llvm.call @kahan_sum_f64(%fl, %c4) : (!llvm.ptr, i64) -> f64
    %kn = llvm.call @kahan_sum_f64(%nm, %c4) : (!llvm.ptr, i64) -> f64
    %k0 = llvm.call @kahan_sum_f64(%ints, %c0) : (!llvm.ptr, i64) -> f64
    %k1v = llvm.call @kahan_sum_f64(%ints, %c1) : (!llvm.ptr, i64) -> f64
    %b2 = arith.cmpf oeq, %k16, %f136 : f64
    %b3 = func.call @near(%kf, %twoe8, %tol) : (f64, f64, f64) -> i1
    %b4 = arith.cmpf oeq, %kn, %f2 : f64
    %b5 = arith.cmpf oeq, %k0, %f0 : f64
    %b6 = arith.cmpf oeq, %k1v, %f1 : f64
    %e2 = func.call @t_expect(%c0, %b2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %b3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %b4, %c4) : (i64, i1, i64) -> i64
    %e5 = func.call @t_expect(%e4, %b5, %c5) : (i64, i1, i64) -> i64
    %e6 = func.call @t_expect(%e5, %b6, %c6) : (i64, i1, i64) -> i64
    return %e6 : i64
  }

  func.func private @xorshift(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  func.func @test_reduce_exact() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c21 = arith.constant 21 : i64
    %c301 = arith.constant 301 : i64
    %span = arith.constant 2097152 : i64
    %half = arith.constant 1048576 : i64
    %scale = arith.constant 9.765625e-04 : f64
    %trials = arith.constant 2000 : i64
    %buf = llvm.alloca %c301 x f64 : (i64) -> !llvm.ptr
    %seed = arith.constant 7919 : i64
    %res:2 = scf.for %k = %c0 to %trials step %c1 iter_args(%x = %seed, %err = %c0) -> (i64, i64) : i64 {
      %x1 = func.call @xorshift(%x) : (i64) -> i64
      %n = arith.remui %x1, %c301 : i64
      %fill:2 = scf.for %i = %c0 to %n step %c1 iter_args(%y = %x1, %s = %c0) -> (i64, i64) : i64 {
        %yn = func.call @xorshift(%y) : (i64) -> i64
        %u = arith.remui %yn, %span : i64
        %v = arith.subi %u, %half : i64
        %vf = arith.sitofp %v : i64 to f64
        %w = arith.mulf %vf, %scale : f64
        %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        llvm.store %w, %q : f64, !llvm.ptr
        %s1 = arith.addi %s, %v : i64
        scf.yield %yn, %s1 : i64, i64
      }
      %sf = arith.sitofp %fill#1 : i64 to f64
      %exact = arith.mulf %sf, %scale : f64
      %kh = llvm.call @kahan_sum_f64(%buf, %n) : (!llvm.ptr, i64) -> f64
      %okk = arith.cmpf oeq, %kh, %exact : f64
      // Code: trial + 1.
      %ck = arith.addi %k, %c1 : i64
      %e2 = func.call @t_expect(%err, %okk, %ck) : (i64, i1, i64) -> i64
      scf.yield %fill#0, %e2 : i64, i64
    }
    return %res#1 : i64
  }

  func.func @test_reduce_large() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %n = arith.constant 262144 : i64
    %tenth = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %tolp = arith.constant 1.0e-10 : f64
    %tolk = arith.constant 1.0e-11 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = arith.muli %n, %c8 : i64
    %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %bn = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %bn -> (i64) {
      %e = arith.constant 100 : i64
      scf.yield %e : i64
    } else {
      %naive = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (f64) : i64 {
        %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        llvm.store %tenth, %q : f64, !llvm.ptr
        %s1 = arith.addf %s, %tenth : f64
        scf.yield %s1 : f64
      }
      %nf = arith.uitofp %n : i64 to f64
      %exact = arith.mulf %nf, %tenth : f64
      %kh = llvm.call @kahan_sum_f64(%buf, %n) : (!llvm.ptr, i64) -> f64
      %b2 = func.call @near(%kh, %exact, %tolk) : (f64, f64, f64) -> i1
      // The naive loop must be measurably worse, or the test proves nothing.
      %b3n = func.call @near(%naive, %exact, %tolp) : (f64, f64, f64) -> i1
      %t = arith.constant true
      %b3 = arith.xori %b3n, %t : i1
      %e2 = func.call @t_expect(%c0, %b2, %c2) : (i64, i1, i64) -> i64
      %e3 = func.call @t_expect(%e2, %b3, %c3) : (i64, i1, i64) -> i64
      scf.yield %e3 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
