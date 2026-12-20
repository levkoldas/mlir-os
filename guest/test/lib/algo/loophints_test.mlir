// Vectorizer width decisions from MLIR (ring0.vectorize,
// compiler/lib/Transforms/LoopHints.cpp) on the f64 dot product of
// media/codec/flacenc.mlir's autocorrelation.
//   test_loop_hints_dot  sum a[i] b[i] over 4096 pseudo-random f64, three
//       forms of the same loop: unmarked (LLVM keeps the f64 reduction
//       scalar: it may not reassociate it), the hand-written single
//       vector<4xf64> accumulator flacenc used before, and the loop marked
//       ring0.vectorize (4 lanes x 8 accumulators).  Each result is within
//       n u sum |a b| of the sequential sum (u = 2^-53); prints TSC cycles
//       per element (x 100), best of 7:
//         bench: dot f64 scalar X.XX -> vector<4> Y.YY -> ring0.vectorize Z.ZZ cycles/element (x100)
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  llvm.mlir.global internal constant @m_bench("bench: dot f64 scalar \00")
  llvm.mlir.global internal constant @m_vec4(" -> vector<4> \00")
  llvm.mlir.global internal constant @m_hint(" -> ring0.vectorize \00")
  llvm.mlir.global internal constant @m_unit(" cycles/element (x100)\0A\00")

  func.func private @dot_plain(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (f64) : i64 {
      %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %x = llvm.load %pa : !llvm.ptr -> f64
      %y = llvm.load %pb : !llvm.ptr -> f64
      %p = arith.mulf %x, %y : f64
      %s1 = arith.addf %s, %p : f64
      scf.yield %s1 : f64
    }
    return %r : f64
  }

  func.func private @dot_hint(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (f64) : i64 {
      %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %x = llvm.load %pa : !llvm.ptr -> f64
      %y = llvm.load %pb : !llvm.ptr -> f64
      %p = arith.mulf %x, %y : f64
      %s1 = arith.addf %s, %p : f64
      scf.yield %s1 : f64
    } {ring0.vectorize}
    return %r : f64
  }

  // The hand-vectorised form: one vector<4xf64> accumulator, the tail
  // masked by padding.
  func.func private @dot_vec4(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> f64 {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %one = arith.constant 1 : i64
    %pad = arith.constant 0.0 : f64
    %z = arith.constant dense<0.0> : vector<4xf64>
    %av = layout.view %a sizes(%n) strides(%one) : memref<?xf64>
    %bv = layout.view %b sizes(%n) strides(%one) : memref<?xf64>
    %m4 = arith.constant -4 : index
    %ni = arith.index_cast %n : i64 to index
    %full = arith.andi %ni, %m4 : index
    %partial = arith.cmpi ult, %full, %ni : index
    %body = scf.for %i = %c0 to %full step %c4 iter_args(%acc = %z) -> (vector<4xf64>) {
      %x = vector.transfer_read %av[%i], %pad {in_bounds = [true]} : memref<?xf64>, vector<4xf64>
      %y = vector.transfer_read %bv[%i], %pad {in_bounds = [true]} : memref<?xf64>, vector<4xf64>
      %p = arith.mulf %x, %y : vector<4xf64>
      %s = arith.addf %acc, %p : vector<4xf64>
      scf.yield %s : vector<4xf64>
    }
    %tot = scf.if %partial -> (vector<4xf64>) {
      %x = vector.transfer_read %av[%full], %pad : memref<?xf64>, vector<4xf64>
      %y = vector.transfer_read %bv[%full], %pad : memref<?xf64>, vector<4xf64>
      %p = arith.mulf %x, %y : vector<4xf64>
      %s = arith.addf %body, %p : vector<4xf64>
      scf.yield %s : vector<4xf64>
    } else {
      scf.yield %body : vector<4xf64>
    }
    %r = vector.reduction <add>, %tot : vector<4xf64> into f64
    return %r : f64
  }

  // n pseudo-random f64 in [-1, 1) (64-bit LCG, Knuth MMIX constants).
  func.func private @noise(%b: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %scale = arith.constant 1.0842021724855044e-19 : f64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %f = arith.sitofp %x2 : i64 to f64
      %u = arith.mulf %f, %scale : f64
      %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %u, %p : f64, !llvm.ptr
      scf.yield %x2 : i64
    }
    return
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
  func.func private @per_elem(%cycles: i64, %n: i64) {
    %c100 = arith.constant 100 : i64
    %c10000 = arith.constant 10000 : i64
    %x = arith.muli %cycles, %c10000 : i64
    %q = arith.divui %x, %n : i64
    func.call @put_cents(%q) : (i64) -> ()
    return
  }

  func.func @test_loop_hints_dot() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %n = arith.constant 4096 : i64
    %max = arith.constant -1 : i64
    %nb = arith.muli %n, %c8 : i64
    %a = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %s1 = arith.constant 41 : i64
    %s2 = arith.constant 43 : i64
    func.call @noise(%a, %n, %s1) : (!llvm.ptr, i64, i64) -> ()
    func.call @noise(%b, %n, %s2) : (!llvm.ptr, i64, i64) -> ()
    %t:6 = scf.for %k = %c0 to %c7 step %c1 iter_args(%bp = %max, %bv = %max, %bh = %max, %rp0 = %c0, %rv0 = %c0, %rh0 = %c0) -> (i64, i64, i64, i64, i64, i64) : i64 {
      %t0 = native.rdtsc
      %rp = func.call @dot_plain(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> f64
      %t1 = native.rdtsc
      %rv = func.call @dot_vec4(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> f64
      %t2 = native.rdtsc
      %rh = func.call @dot_hint(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> f64
      %t3 = native.rdtsc
      %dp = arith.subi %t1, %t0 : i64
      %dv = arith.subi %t2, %t1 : i64
      %dh = arith.subi %t3, %t2 : i64
      %bp1 = arith.minui %bp, %dp : i64
      %bv1 = arith.minui %bv, %dv : i64
      %bh1 = arith.minui %bh, %dh : i64
      %ip = arith.bitcast %rp : f64 to i64
      %iv = arith.bitcast %rv : f64 to i64
      %ih = arith.bitcast %rh : f64 to i64
      scf.yield %bp1, %bv1, %bh1, %ip, %iv, %ih : i64, i64, i64, i64, i64, i64
    }
    // Bound: n u sum |a b|.
    %zero = arith.constant 0.0 : f64
    %sa = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (f64) : i64 {
      %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %x = llvm.load %pa : !llvm.ptr -> f64
      %y = llvm.load %pb : !llvm.ptr -> f64
      %p = arith.mulf %x, %y : f64
      %ap = math.absf %p : f64
      %s1n = arith.addf %s, %ap : f64
      scf.yield %s1n : f64
    }
    %u = arith.constant 1.1102230246251565e-16 : f64
    %nf = arith.sitofp %n : i64 to f64
    %nu = arith.mulf %nf, %u : f64
    %bound = arith.mulf %nu, %sa : f64
    %rp = arith.bitcast %t#3 : i64 to f64
    %rv = arith.bitcast %t#4 : i64 to f64
    %rh = arith.bitcast %t#5 : i64 to f64
    %ev = arith.subf %rv, %rp : f64
    %eh = arith.subf %rh, %rp : f64
    %aev = math.absf %ev : f64
    %aeh = math.absf %eh : f64
    %okv = arith.cmpf ole, %aev, %bound : f64
    %okh = arith.cmpf ole, %aeh, %bound : f64
    %r1 = func.call @t_expect(%c0, %okv, %c1) : (i64, i1, i64) -> i64
    %r2 = func.call @t_expect(%r1, %okh, %c2) : (i64, i1, i64) -> i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    func.call @per_elem(%t#0, %n) : (i64, i64) -> ()
    %m4 = llvm.mlir.addressof @m_vec4 : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    func.call @per_elem(%t#1, %n) : (i64, i64) -> ()
    %mh = llvm.mlir.addressof @m_hint : !llvm.ptr
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    func.call @per_elem(%t#2, %n) : (i64, i64) -> ()
    %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %r2 : i64
  }
}
