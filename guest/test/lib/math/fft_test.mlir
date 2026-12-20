// fft_c32 / fft_r32 (lib/math/fft.mlir) against the direct DFT evaluated in
// f64 (twiddle angle 2 pi (t k mod n) / n from an n-entry table), for every
// generated length: complex 64, 128, 256, 512, 960, 1024, 2048, 4096 and
// real 128 .. 8192 plus 1920 (complex 960 = 2^6 3 5 inside).  Inputs are
// pseudo-random f32 in [-1, 1).  A transform passes when its relative
// error ||Y - X||_2 / ||X||_2 is at most 8 u ceil(log2 n) (u = 2^-24; the
// normwise bound c log2(n) u of N. J. Higham, "Accuracy and Stability of
// Numerical Algorithms", 2nd ed., section 24.1) and the inverse returns
// the input within the same relative bound.  Exact cases: an impulse's
// spectrum is all ones, a constant's is n at bin 0 and zero elsewhere;
// lengths without a plan are rejected.  Failure codes: 10 i + 1 status,
// 10 i + 2 forward error, 10 i + 3 round trip, for the i-th length.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @fft_c32(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @fft_r32(!llvm.ptr, !llvm.ptr, i64, i64) -> i64

  func.func private @ldf(%p: !llvm.ptr, %i: i64) -> f32 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %q : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @ldd(%p: !llvm.ptr, %i: i64) -> f64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v = llvm.load %q : !llvm.ptr -> f64
    return %v : f64
  }
  func.func private @std(%p: !llvm.ptr, %i: i64, %v: f64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    llvm.store %v, %q : f64, !llvm.ptr
    return
  }

  // count f32 values in [-1, 1) from a 64-bit LCG.
  func.func private @ft_fill(%p: !llvm.ptr, %count: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %scale = arith.constant 1.1920928955078125e-07 : f32
    %one = arith.constant 1.0 : f32
    %end = scf.for %i = %c0 to %count step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %m = arith.muli %s, %mul : i64
      %s2 = arith.addi %m, %inc : i64
      %top = arith.shrui %s2, %c40 : i64
      %f = arith.uitofp %top : i64 to f32
      %u = arith.mulf %f, %scale : f32
      %v = arith.subf %u, %one : f32
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %v, %q : f32, !llvm.ptr
      scf.yield %s2 : i64
    }
    return
  }

  // ref[k] (k < bins, complex f64) = sum_t x_t e^{-2 pi i t k / n}; x_t =
  // in[t] for real input, (in[2t], in[2t+1]) otherwise.
  func.func private @ft_dft(%in: !llvm.ptr, %ref: !llvm.ptr, %n: i64, %bins: i64, %real: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %twopi = arith.constant 6.283185307179586 : f64
    %tb = arith.muli %n, %c16 : i64
    %tab = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    %nf = arith.uitofp %n : i64 to f64
    %unit = arith.divf %twopi, %nf : f64
    scf.for %j = %c0 to %n step %c1 : i64 {
      %jf = arith.uitofp %j : i64 to f64
      %th = arith.mulf %jf, %unit : f64
      %c = math.cos %th : f64
      %s = math.sin %th : f64
      %j2 = arith.muli %j, %c2 : i64
      %j21 = arith.addi %j2, %c1 : i64
      func.call @std(%tab, %j2, %c) : (!llvm.ptr, i64, f64) -> ()
      func.call @std(%tab, %j21, %s) : (!llvm.ptr, i64, f64) -> ()
    }
    scf.for %k = %c0 to %bins step %c1 : i64 {
      %acc:3 = scf.for %t = %c0 to %n step %c1 iter_args(%re = %zero, %im = %zero, %idx = %c0) -> (f64, f64, i64) : i64 {
        %i2 = arith.muli %idx, %c2 : i64
        %i21 = arith.addi %i2, %c1 : i64
        %c = func.call @ldd(%tab, %i2) : (!llvm.ptr, i64) -> f64
        %s = func.call @ldd(%tab, %i21) : (!llvm.ptr, i64) -> f64
        %xr, %xi = scf.if %real -> (f64, f64) {
          %v = func.call @ldf(%in, %t) : (!llvm.ptr, i64) -> f32
          %vd = arith.extf %v : f32 to f64
          scf.yield %vd, %zero : f64, f64
        } else {
          %t2 = arith.muli %t, %c2 : i64
          %t21 = arith.addi %t2, %c1 : i64
          %a = func.call @ldf(%in, %t2) : (!llvm.ptr, i64) -> f32
          %b = func.call @ldf(%in, %t21) : (!llvm.ptr, i64) -> f32
          %ad = arith.extf %a : f32 to f64
          %bd = arith.extf %b : f32 to f64
          scf.yield %ad, %bd : f64, f64
        }
        // x e^{-i th} = (xr c + xi s, xi c - xr s)
        %rc = arith.mulf %xr, %c : f64
        %is = arith.mulf %xi, %s : f64
        %ic = arith.mulf %xi, %c : f64
        %rs = arith.mulf %xr, %s : f64
        %dr = arith.addf %rc, %is : f64
        %di = arith.subf %ic, %rs : f64
        %re2 = arith.addf %re, %dr : f64
        %im2 = arith.addf %im, %di : f64
        %idx1 = arith.addi %idx, %k : i64
        %wrap = arith.cmpi uge, %idx1, %n : i64
        %idx2 = arith.subi %idx1, %n : i64
        %idx3 = arith.select %wrap, %idx2, %idx1 : i64
        scf.yield %re2, %im2, %idx3 : f64, f64, i64
      }
      %k2 = arith.muli %k, %c2 : i64
      %k21 = arith.addi %k2, %c1 : i64
      func.call @std(%ref, %k2, %acc#0) : (!llvm.ptr, i64, f64) -> ()
      func.call @std(%ref, %k21, %acc#1) : (!llvm.ptr, i64, f64) -> ()
    }
    llvm.call @free(%tab) : (!llvm.ptr) -> ()
    return
  }

  // Bin k of a transform result: complex k, or the packed real layout.
  func.func private @ft_bin(%y: !llvm.ptr, %k: i64, %n: i64, %real: i1) -> (f64, f64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %zero = arith.constant 0.0 : f64
    %k2 = arith.muli %k, %c2 : i64
    %k21 = arith.addi %k2, %c1 : i64
    %nh = arith.shrui %n, %c1 : i64
    %first = arith.cmpi eq, %k, %c0 : i64
    %last = arith.cmpi eq, %k, %nh : i64
    %edge0 = arith.ori %first, %last : i1
    %edge = arith.andi %edge0, %real : i1
    %r:2 = scf.if %edge -> (f64, f64) {
      %at = arith.select %first, %c0, %c1 : i64
      %v = func.call @ldf(%y, %at) : (!llvm.ptr, i64) -> f32
      %vd = arith.extf %v : f32 to f64
      scf.yield %vd, %zero : f64, f64
    } else {
      %a = func.call @ldf(%y, %k2) : (!llvm.ptr, i64) -> f32
      %b = func.call @ldf(%y, %k21) : (!llvm.ptr, i64) -> f32
      %ad = arith.extf %a : f32 to f64
      %bd = arith.extf %b : f32 to f64
      scf.yield %ad, %bd : f64, f64
    }
    return %r#0, %r#1 : f64, f64
  }

  // ||y - ref|| / ||ref|| over `bins` bins.
  func.func private @ft_relerr(%y: !llvm.ptr, %ref: !llvm.ptr, %n: i64, %bins: i64, %real: i1) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %zero = arith.constant 0.0 : f64
    %acc:2 = scf.for %k = %c0 to %bins step %c1 iter_args(%e = %zero, %s = %zero) -> (f64, f64) : i64 {
      %gr, %gi = func.call @ft_bin(%y, %k, %n, %real) : (!llvm.ptr, i64, i64, i1) -> (f64, f64)
      %k2 = arith.muli %k, %c2 : i64
      %k21 = arith.addi %k2, %c1 : i64
      %rr = func.call @ldd(%ref, %k2) : (!llvm.ptr, i64) -> f64
      %ri = func.call @ldd(%ref, %k21) : (!llvm.ptr, i64) -> f64
      %dr = arith.subf %gr, %rr : f64
      %di = arith.subf %gi, %ri : f64
      %dr2 = arith.mulf %dr, %dr : f64
      %di2 = arith.mulf %di, %di : f64
      %rr2 = arith.mulf %rr, %rr : f64
      %ri2 = arith.mulf %ri, %ri : f64
      %d2 = arith.addf %dr2, %di2 : f64
      %r2 = arith.addf %rr2, %ri2 : f64
      %e1 = arith.addf %e, %d2 : f64
      %s1 = arith.addf %s, %r2 : f64
      scf.yield %e1, %s1 : f64, f64
    }
    %q = arith.divf %acc#0, %acc#1 : f64
    %r = math.sqrt %q : f64
    return %r : f64
  }

  // ||a - b|| / ||b|| over count f32 values.
  func.func private @ft_rt(%a: !llvm.ptr, %b: !llvm.ptr, %count: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %acc:2 = scf.for %i = %c0 to %count step %c1 iter_args(%e = %zero, %s = %zero) -> (f64, f64) : i64 {
      %x = func.call @ldf(%a, %i) : (!llvm.ptr, i64) -> f32
      %y = func.call @ldf(%b, %i) : (!llvm.ptr, i64) -> f32
      %xd = arith.extf %x : f32 to f64
      %yd = arith.extf %y : f32 to f64
      %d = arith.subf %xd, %yd : f64
      %d2 = arith.mulf %d, %d : f64
      %y2 = arith.mulf %yd, %yd : f64
      %e1 = arith.addf %e, %d2 : f64
      %s1 = arith.addf %s, %y2 : f64
      scf.yield %e1, %s1 : f64, f64
    }
    %q = arith.divf %acc#0, %acc#1 : f64
    %r = math.sqrt %q : f64
    return %r : f64
  }

  // 0, or code + 1 (status), + 2 (forward error), + 3 (round trip) for a
  // random transform of length n (real or complex).
  func.func private @ft_check(%n: i64, %real: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %u8 = arith.constant 4.76837158203125e-07 : f64
    %nh = arith.shrui %n, %c1 : i64
    %nh1 = arith.addi %nh, %c1 : i64
    %floats0 = arith.muli %n, %c2 : i64
    %floats = arith.select %real, %n, %floats0 : i64
    %bins = arith.select %real, %nh1, %n : i64
    %fb = arith.muli %floats, %c4 : i64
    %x = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %x0 = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %w = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %rb = arith.muli %bins, %c16 : i64
    %ref = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
    %seed = arith.addi %n, %code : i64
    func.call @ft_fill(%x, %floats, %seed) : (!llvm.ptr, i64, i64) -> ()
    %cp = llvm.call @memcpy(%x0, %x, %fb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @ft_dft(%x0, %ref, %n, %bins, %real) : (!llvm.ptr, !llvm.ptr, i64, i64, i1) -> ()
    // Forward of a copy (error against the DFT), forward + inverse of x
    // (round trip).
    %fwd = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %cp2 = llvm.call @memcpy(%fwd, %x0, %fb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %st = scf.if %real -> (i64) {
      %a = llvm.call @fft_r32(%fwd, %w, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %b = llvm.call @fft_r32(%x, %w, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %c = llvm.call @fft_r32(%x, %w, %n, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ab = arith.ori %a, %b : i64
      %abc = arith.ori %ab, %c : i64
      scf.yield %abc : i64
    } else {
      %a = llvm.call @fft_c32(%fwd, %w, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %b = llvm.call @fft_c32(%x, %w, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %c = llvm.call @fft_c32(%x, %w, %n, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ab = arith.ori %a, %b : i64
      %abc = arith.ori %ab, %c : i64
      scf.yield %abc : i64
    }
    %rt = func.call @ft_rt(%x, %x0, %floats) : (!llvm.ptr, !llvm.ptr, i64) -> f64
    %err = func.call @ft_relerr(%fwd, %ref, %n, %bins, %real) : (!llvm.ptr, !llvm.ptr, i64, i64, i1) -> f64
    // Bound 8 u ceil(log2 n).
    %nm1 = arith.subi %n, %c1 : i64
    %lz = math.ctlz %nm1 : i64
    %lg = arith.subi %c63, %lz : i64
    %lg1 = arith.addi %lg, %c1 : i64
    %lgf = arith.uitofp %lg1 : i64 to f64
    %bound = arith.mulf %u8, %lgf : f64
    %stok = arith.cmpi eq, %st, %c0 : i64
    %fok = arith.cmpf ole, %err, %bound : f64
    %rok = arith.cmpf ole, %rt, %bound : f64
    %r0 = arith.addi %code, %c1 : i64
    %e1 = arith.select %stok, %c0, %r0 : i64
    %r2 = arith.addi %code, %c2 : i64
    %r3 = arith.addi %r2, %c1 : i64
    %e2 = func.call @t_expect(%e1, %fok, %r2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %rok, %r3) : (i64, i1, i64) -> i64
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%x0) : (!llvm.ptr) -> ()
    llvm.call @free(%w) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @free(%fwd) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  llvm.mlir.global internal constant @complex_n(dense<[64, 128, 256, 512, 960, 1024, 2048, 4096]> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @real_n(dense<[128, 256, 512, 1024, 1920, 2048, 4096, 8192]> : tensor<8xi64>) : !llvm.array<8 x i64>

  func.func private @ft_all(%sizes: !llvm.ptr, %real: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %sizes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %p : !llvm.ptr -> i64
      %code = arith.muli %i, %c10 : i64
      %e = func.call @ft_check(%n, %real, %code) : (i64, i1, i64) -> i64
      %first = arith.cmpi eq, %acc, %c0 : i64
      %a1 = arith.select %first, %e, %acc : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  func.func @test_fft_c32_dft() -> i64 attributes {test.cases = "base", test.pure} {
    %f = arith.constant false
    %s = llvm.mlir.addressof @complex_n : !llvm.ptr
    %r = func.call @ft_all(%s, %f) : (!llvm.ptr, i1) -> i64
    return %r : i64
  }

  func.func @test_fft_r32_dft() -> i64 attributes {test.cases = "base", test.pure} {
    %t = arith.constant true
    %s = llvm.mlir.addressof @real_n : !llvm.ptr
    %r = func.call @ft_all(%s, %t) : (!llvm.ptr, i1) -> i64
    return %r : i64
  }

  // Exact transforms and argument validation.
  func.func @test_fft_exact() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %n = arith.constant 960 : i64
    %nb = arith.constant 7680 : i64
    %one = arith.constant 1.0 : f32
    %zero = arith.constant 0.0 : f32
    %x = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %w = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    // Impulse at t = 0: X[k] = 1 for every k.
    llvm.store %one, %x : f32, !llvm.ptr
    %s0 = llvm.call @fft_c32(%x, %w, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %twon = arith.muli %n, %c2 : i64
    %imp = scf.for %i = %c0 to %twon step %c1 iter_args(%ok = %s0) -> (i64) : i64 {
      %v = func.call @ldf(%x, %i) : (!llvm.ptr, i64) -> f32
      %odd0 = arith.andi %i, %c1 : i64
      %odd = arith.cmpi ne, %odd0, %c0 : i64
      %want = arith.select %odd, %zero, %one : f32
      %eq = arith.cmpf oeq, %v, %want : f32
      %bad = arith.select %eq, %ok, %c1 : i64
      scf.yield %bad : i64
    }
    %impbad = arith.cmpi ne, %imp, %c0 : i64
    %e1 = arith.select %impbad, %c1, %c0 : i64
    // Real constant 1 over 512: X[0] = 512, every other bin 0.
    %m = arith.constant 512 : i64
    scf.for %i = %c0 to %m step %c1 : i64 {
      %q = llvm.getelementptr %x[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %one, %q : f32, !llvm.ptr
    }
    %s1 = llvm.call @fft_r32(%x, %w, %m, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %k512 = arith.constant 512.0 : f32
    %cst = scf.for %i = %c0 to %m step %c1 iter_args(%ok = %s1) -> (i64) : i64 {
      %v = func.call @ldf(%x, %i) : (!llvm.ptr, i64) -> f32
      %first = arith.cmpi eq, %i, %c0 : i64
      %want = arith.select %first, %k512, %zero : f32
      %eq = arith.cmpf oeq, %v, %want : f32
      %bad = arith.select %eq, %ok, %c1 : i64
      scf.yield %bad : i64
    }
    %cok = arith.cmpi eq, %cst, %c0 : i64
    %e2 = func.call @t_expect(%e1, %cok, %c2) : (i64, i1, i64) -> i64
    // No plan: complex 100, real 63 (odd) and 1000 (500 has no plan).
    %einval = arith.constant -22 : i64
    %c100 = arith.constant 100 : i64
    %c63 = arith.constant 63 : i64
    %c1000 = arith.constant 1000 : i64
    %b1 = llvm.call @fft_c32(%x, %w, %c100, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %b2 = llvm.call @fft_r32(%x, %w, %c63, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %b3 = llvm.call @fft_r32(%x, %w, %c1000, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %v1 = arith.cmpi eq, %b1, %einval : i64
    %v2 = arith.cmpi eq, %b2, %einval : i64
    %v3 = arith.cmpi eq, %b3, %einval : i64
    %e3 = func.call @t_expect(%e2, %v1, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %v2, %c4) : (i64, i1, i64) -> i64
    %e5 = func.call @t_expect(%e4, %v3, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%w) : (!llvm.ptr) -> ()
    return %e5 : i64
  }
}
