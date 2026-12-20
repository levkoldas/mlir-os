// approx dialect ops (compiler/include/ring0/Approx/ApproxOps.td, lowered
// by ring0-lower-math to the shortest polynomial of
// compiler/lib/Conversion/ApproxTables.inc that meets each op's contract)
// against the libm-free f64 math lowerings (within 1 ulp of f64,
// elementary_test.mlir) rounded to nothing: the error of an f32 result is
// |got - ref| / ulp_f32(ref), ulp_f32 the spacing of f32 at |ref| (2^-149
// below the normal range).  Every sweep takes every k-th f32 bit pattern
// of a range, both signs for sin/cos.
//   test_approx_sin_cos  the oscillator's contract (sin, cos within 4 ulp,
//       |x| <= 2 pi: guest/media/audio.mlir au_sine_run, render/meter.mlir
//       Hann window), the tightest reduced contract (3 ulp, |x| <= 1e6)
//       and the kernel-only one (sin within 1 ulp, |x| <= pi/4); sin(0) = 0,
//       cos(0) = 1, and odd/even symmetry exactly.
//   test_approx_log2  the meter's contract (8 ulp) and a 2-ulp one over
//       every exponent and densely over [1/2, 4); log2(1) = 0, log2(2^k) =
//       k exactly; +0 -> -inf, -1 -> NaN, +inf -> +inf, NaN -> NaN,
//       subnormals within the contract.
//   test_approx_vector  vector<8xf32> forms give the scalar forms' results
//       bit for bit.
// Prints the largest error of each sweep:
//   approx: <op> max X.XX ulp (x100)
// Returns 0 or the number of the first failed check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  llvm.mlir.global internal constant @m_head("approx: \00")
  llvm.mlir.global internal constant @m_max(" max (ulp x100) \00")
  llvm.mlir.global internal constant @n_sin4("sin/4\00")
  llvm.mlir.global internal constant @n_cos4("cos/4\00")
  llvm.mlir.global internal constant @n_sin3("sin/3\00")
  llvm.mlir.global internal constant @n_cos3("cos/3\00")
  llvm.mlir.global internal constant @n_sin1("sin/1\00")
  llvm.mlir.global internal constant @n_log8("log2/8\00")
  llvm.mlir.global internal constant @n_log2("log2/2\00")

  // Error of got in f32 ulps of ref.
  func.func private @ulps(%got: f32, %ref: f64) -> f64 {
    %c52 = arith.constant 52 : i64
    %mask = arith.constant 2047 : i64
    %c23 = arith.constant 23 : i64
    %g = arith.extf %got : f32 to f64
    %d = arith.subf %g, %ref : f64
    %ad = math.absf %d : f64
    %ar = math.absf %ref : f64
    %b = arith.bitcast %ar : f64 to i64
    %e = arith.shrui %b, %c52 : i64
    %eb = arith.andi %e, %mask : i64
    // ulp = 2^(e - 1023 - 23), at least 2^-149 (biased exponent 874).
    %ue0 = arith.subi %eb, %c23 : i64
    %floor = arith.constant 874 : i64
    %ue = arith.maxsi %ue0, %floor : i64
    %ub = arith.shli %ue, %c52 : i64
    %u = arith.bitcast %ub : i64 to f64
    %q = arith.divf %ad, %u : f64
    return %q : f64
  }

  // (approx result, f64 reference) of op w at x.
  func.func private @eval(%w: index, %x: f32) -> (f32, f64) {
    %xd = arith.extf %x : f32 to f64
    %zf = arith.constant 0.0 : f32
    %zd = arith.constant 0.0 : f64
    %r:2 = scf.index_switch %w -> f32, f64
    case 0 {
      %a = approx.sin %x ulp 4 bound 6.28318548 : f32
      %b = math.sin %xd : f64
      scf.yield %a, %b : f32, f64
    }
    case 1 {
      %a = approx.cos %x ulp 4 bound 6.28318548 : f32
      %b = math.cos %xd : f64
      scf.yield %a, %b : f32, f64
    }
    case 2 {
      %a = approx.sin %x ulp 3 bound 1.0e6 : f32
      %b = math.sin %xd : f64
      scf.yield %a, %b : f32, f64
    }
    case 3 {
      %a = approx.cos %x ulp 3 bound 1.0e6 : f32
      %b = math.cos %xd : f64
      scf.yield %a, %b : f32, f64
    }
    case 4 {
      %a = approx.sin %x ulp 1 bound 0.785398185 : f32
      %b = math.sin %xd : f64
      scf.yield %a, %b : f32, f64
    }
    case 5 {
      %a = approx.log2 %x ulp 8 : f32
      %b = math.log2 %xd : f64
      scf.yield %a, %b : f32, f64
    }
    case 6 {
      %a = approx.log2 %x ulp 2 : f32
      %b = math.log2 %xd : f64
      scf.yield %a, %b : f32, f64
    }
    default {
      scf.yield %zf, %zd : f32, f64
    }
    return %r#0, %r#1 : f32, f64
  }

  // Largest error of op w over n f32 patterns lo, lo + step, ...; also
  // over their negations when both.
  func.func private @sweep(%w: index, %lo: i32, %n: i32, %step: i32, %both: i1) -> f64 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %sign = arith.constant -2147483648 : i32
    %zero = arith.constant 0.0 : f64
    %m = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (f64) : i32 {
      %o = arith.muli %i, %step : i32
      %bits = arith.addi %lo, %o : i32
      %x = arith.bitcast %bits : i32 to f32
      %r:2 = func.call @eval(%w, %x) : (index, f32) -> (f32, f64)
      %e = func.call @ulps(%r#0, %r#1) : (f32, f64) -> f64
      %a1 = arith.maximumf %acc, %e : f64
      %a2 = scf.if %both -> (f64) {
        %nb = arith.ori %bits, %sign : i32
        %nx = arith.bitcast %nb : i32 to f32
        %s:2 = func.call @eval(%w, %nx) : (index, f32) -> (f32, f64)
        %ne = func.call @ulps(%s#0, %s#1) : (f32, f64) -> f64
        %mx = arith.maximumf %a1, %ne : f64
        scf.yield %mx : f64
      } else {
        scf.yield %a1 : f64
      }
      scf.yield %a2 : f64
    }
    return %m : f64
  }

  func.func private @report(%name: !llvm.ptr, %m: f64) {
    %h = llvm.mlir.addressof @m_head : !llvm.ptr
    %t = llvm.mlir.addressof @m_max : !llvm.ptr
    %c100 = arith.constant 100.0 : f64
    %nl = arith.constant 10 : i8
    llvm.call @puts(%h) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    llvm.call @puts(%t) : (!llvm.ptr) -> ()
    %s = arith.mulf %m, %c100 : f64
    %u = arith.fptoui %s : f64 to i64
    llvm.call @putu64(%u) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // Sweeps op w and checks its contract (tol ulp); returns e unchanged or
  // code when it was 0 and the contract fails.
  func.func private @check(%e: i64, %w: index, %name: !llvm.ptr, %lo: i32, %n: i32, %step: i32, %both: i1, %tol: f64, %code: i64) -> i64 {
    %m = func.call @sweep(%w, %lo, %n, %step, %both) : (index, i32, i32, i32, i1) -> f64
    func.call @report(%name, %m) : (!llvm.ptr, f64) -> ()
    %ok = arith.cmpf ole, %m, %tol : f64
    %r = func.call @t_expect(%e, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_approx_sin_cos() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %i0 = arith.constant 0 : index
    %i1 = arith.constant 1 : index
    %i2 = arith.constant 2 : index
    %i3 = arith.constant 3 : index
    %i4 = arith.constant 4 : index
    %true = arith.constant true
    // [2^-12, 2 pi]: bits 0x39800000 .. 0x40c90fdb, every 997th.
    %lo = arith.constant 0x39800000 : i32
    %n2pi = arith.constant 122597 : i32
    %s997 = arith.constant 997 : i32
    // [2^-12, 1e6]: up to 0x49742400, every 9973rd.
    %nbig = arith.constant 26839 : i32
    %s9973 = arith.constant 9973 : i32
    // [2^-12, pi/4]: up to 0x3f490fdb, every 499th.
    %nk = arith.constant 194515 : i32
    %s499 = arith.constant 499 : i32
    %t4 = arith.constant 4.0 : f64
    %t3 = arith.constant 3.0 : f64
    %t1 = arith.constant 1.0 : f64
    %ns4 = llvm.mlir.addressof @n_sin4 : !llvm.ptr
    %nc4 = llvm.mlir.addressof @n_cos4 : !llvm.ptr
    %ns3 = llvm.mlir.addressof @n_sin3 : !llvm.ptr
    %nc3 = llvm.mlir.addressof @n_cos3 : !llvm.ptr
    %ns1 = llvm.mlir.addressof @n_sin1 : !llvm.ptr
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %e1 = func.call @check(%c0, %i0, %ns4, %lo, %n2pi, %s997, %true, %t4, %k1) : (i64, index, !llvm.ptr, i32, i32, i32, i1, f64, i64) -> i64
    %e2 = func.call @check(%e1, %i1, %nc4, %lo, %n2pi, %s997, %true, %t4, %k2) : (i64, index, !llvm.ptr, i32, i32, i32, i1, f64, i64) -> i64
    %e3 = func.call @check(%e2, %i2, %ns3, %lo, %nbig, %s9973, %true, %t3, %k3) : (i64, index, !llvm.ptr, i32, i32, i32, i1, f64, i64) -> i64
    %e4 = func.call @check(%e3, %i3, %nc3, %lo, %nbig, %s9973, %true, %t3, %k4) : (i64, index, !llvm.ptr, i32, i32, i32, i1, f64, i64) -> i64
    %e5 = func.call @check(%e4, %i4, %ns1, %lo, %nk, %s499, %true, %t1, %k5) : (i64, index, !llvm.ptr, i32, i32, i32, i1, f64, i64) -> i64
    // sin(0) = 0, cos(0) = 1; sin(-x) = -sin(x), cos(-x) = cos(x).
    %z = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %x = arith.constant 2.5 : f32
    %nx = arith.negf %x : f32
    %s0 = approx.sin %z ulp 4 bound 6.28318548 : f32
    %c0f = approx.cos %z ulp 4 bound 6.28318548 : f32
    %sx = approx.sin %x ulp 4 bound 6.28318548 : f32
    %snx = approx.sin %nx ulp 4 bound 6.28318548 : f32
    %cx = approx.cos %x ulp 4 bound 6.28318548 : f32
    %cnx = approx.cos %nx ulp 4 bound 6.28318548 : f32
    %q0 = arith.cmpf oeq, %s0, %z : f32
    %q1 = arith.cmpf oeq, %c0f, %one : f32
    %nsx = arith.negf %sx : f32
    %q2 = arith.cmpf oeq, %snx, %nsx : f32
    %q3 = arith.cmpf oeq, %cnx, %cx : f32
    %q01 = arith.andi %q0, %q1 : i1
    %q23 = arith.andi %q2, %q3 : i1
    %q = arith.andi %q01, %q23 : i1
    %e6 = func.call @t_expect(%e5, %q, %k6) : (i64, i1, i64) -> i64
    return %e6 : i64
  }

  func.func @test_approx_log2() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %i5 = arith.constant 5 : index
    %i6 = arith.constant 6 : index
    %false = arith.constant false
    // Every positive finite exponent: bits 1 .. 0x7f7fffff, every 65521st.
    %one_b = arith.constant 1 : i32
    %nall = arith.constant 32647 : i32
    %s65521 = arith.constant 65521 : i32
    // [1/2, 4): 0x3f000000 .. 0x40800000, every 97th.
    %half_b = arith.constant 0x3f000000 : i32
    %nd = arith.constant 259441 : i32
    %s97 = arith.constant 97 : i32
    %t8 = arith.constant 8.0 : f64
    %t2 = arith.constant 2.0 : f64
    %n8 = llvm.mlir.addressof @n_log8 : !llvm.ptr
    %n2 = llvm.mlir.addressof @n_log2 : !llvm.ptr
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %e1 = func.call @check(%c0, %i5, %n8, %one_b, %nall, %s65521, %false, %t8, %k1) : (i64, index, !llvm.ptr, i32, i32, i32, i1, f64, i64) -> i64
    %e2 = func.call @check(%e1, %i5, %n8, %half_b, %nd, %s97, %false, %t8, %k2) : (i64, index, !llvm.ptr, i32, i32, i32, i1, f64, i64) -> i64
    %e3 = func.call @check(%e2, %i6, %n2, %one_b, %nall, %s65521, %false, %t2, %k3) : (i64, index, !llvm.ptr, i32, i32, i32, i1, f64, i64) -> i64
    %e4 = func.call @check(%e3, %i6, %n2, %half_b, %nd, %s97, %false, %t2, %k4) : (i64, index, !llvm.ptr, i32, i32, i32, i1, f64, i64) -> i64
    // Exact and special values.
    %one = arith.constant 1.0 : f32
    %p8 = arith.constant 256.0 : f32
    %pm = arith.constant 0.0009765625 : f32
    %z = arith.constant 0.0 : f32
    %m1 = arith.constant -1.0 : f32
    %inf = arith.constant 0x7F800000 : f32
    %ninf = arith.constant 0xFF800000 : f32
    %nan = arith.constant 0x7FC00000 : f32
    %w8 = arith.constant 8.0 : f32
    %wm10 = arith.constant -10.0 : f32
    %l1 = approx.log2 %one ulp 8 : f32
    %l256 = approx.log2 %p8 ulp 8 : f32
    %lm = approx.log2 %pm ulp 8 : f32
    %l0 = approx.log2 %z ulp 8 : f32
    %ln = approx.log2 %m1 ulp 8 : f32
    %li = approx.log2 %inf ulp 8 : f32
    %lnan = approx.log2 %nan ulp 8 : f32
    %q1 = arith.cmpf oeq, %l1, %z : f32
    %q2 = arith.cmpf oeq, %l256, %w8 : f32
    %q3 = arith.cmpf oeq, %lm, %wm10 : f32
    %q4 = arith.cmpf oeq, %l0, %ninf : f32
    %q5 = arith.cmpf uno, %ln, %ln : f32
    %q6 = arith.cmpf oeq, %li, %inf : f32
    %q7 = arith.cmpf uno, %lnan, %lnan : f32
    %a12 = arith.andi %q1, %q2 : i1
    %a34 = arith.andi %q3, %q4 : i1
    %a56 = arith.andi %q5, %q6 : i1
    %a1234 = arith.andi %a12, %a34 : i1
    %a567 = arith.andi %a56, %q7 : i1
    %all = arith.andi %a1234, %a567 : i1
    %e5 = func.call @t_expect(%e4, %all, %k5) : (i64, i1, i64) -> i64
    return %e5 : i64
  }

  func.func @test_approx_vector() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %i0 = arith.constant 0 : index
    %i1 = arith.constant 1 : index
    %i8 = arith.constant 8 : index
    %xs = arith.constant dense<[0.001, 0.5, 1.25, 2.0, 3.1415927, 4.5, -5.75, 6.25]> : vector<8xf32>
    %ys = arith.constant dense<[1.0e-30, 0.001, 0.7, 1.0, 1.5, 3.0, 1000.0, 3.0e38]> : vector<8xf32>
    %vs = approx.sin %xs ulp 4 bound 6.28318548 : vector<8xf32>
    %vc = approx.cos %xs ulp 3 bound 6.28318548 : vector<8xf32>
    %vl = approx.log2 %ys ulp 8 : vector<8xf32>
    %ok = scf.for %i = %i0 to %i8 step %i1 iter_args(%acc = %c0) -> (i64) {
      %x = vector.extract %xs[%i] : f32 from vector<8xf32>
      %y = vector.extract %ys[%i] : f32 from vector<8xf32>
      %s = approx.sin %x ulp 4 bound 6.28318548 : f32
      %c = approx.cos %x ulp 3 bound 6.28318548 : f32
      %l = approx.log2 %y ulp 8 : f32
      %a = vector.extract %vs[%i] : f32 from vector<8xf32>
      %b = vector.extract %vc[%i] : f32 from vector<8xf32>
      %d = vector.extract %vl[%i] : f32 from vector<8xf32>
      %ab = arith.bitcast %a : f32 to i32
      %sb = arith.bitcast %s : f32 to i32
      %bb = arith.bitcast %b : f32 to i32
      %cb = arith.bitcast %c : f32 to i32
      %db = arith.bitcast %d : f32 to i32
      %lb = arith.bitcast %l : f32 to i32
      %q1 = arith.cmpi eq, %ab, %sb : i32
      %q2 = arith.cmpi eq, %bb, %cb : i32
      %q3 = arith.cmpi eq, %db, %lb : i32
      %q12 = arith.andi %q1, %q2 : i1
      %q = arith.andi %q12, %q3 : i1
      %bad = arith.select %q, %c0, %c1 : i64
      %n = arith.addi %acc, %bad : i64
      scf.yield %n : i64
    }
    %same = arith.cmpi eq, %ok, %c0 : i64
    %e = func.call @t_expect(%c0, %same, %c1) : (i64, i1, i64) -> i64
    return %e : i64
  }
}
