// Mixed-radix fast Fourier transform (spec 37.5) on single-precision
// complex data, driven by the plans and twiddle tables `r0-gen fft`
// generates at build time (compiler/tools/r0-gen/Fft.cpp,
// build/out/gen/fft_plans.mlir) for the recurring lengths 64, 128, 256,
// 512, 960 (2^6 3 5: 20 ms at 48 kHz), 1024, 2048 and 4096:
//
//   fft_c32(data, work, n, inverse) -> 0 | -EINVAL (no plan for n)
//       in place on n interleaved complex f32 (re, im); work is scratch
//       for n complex values (not aliasing data)
//         forward (inverse = 0):  X[k] = sum_t x[t] e^{-2 pi i t k / n}
//         inverse (inverse != 0): x[t] = (1/n) sum_k X[k] e^{+2 pi i t k / n}
//   fft_r32(data, work, n, inverse) -> 0 | -EINVAL (n odd or no plan for
//       n/2)   real transform of n f32 values in place, through one complex
//       transform of length n/2 (fft_c32; the "n/2 complex trick": even
//       samples as real parts, odd as imaginary, then a split pass; E. O.
//       Brigham, "The Fast Fourier Transform", 1974, section 10-10).  The spectrum is
//       packed into the same n floats: data[0] = X[0], data[1] = X[n/2]
//       (both real), data[2k], data[2k+1] = X[k] for 0 < k < n/2; the
//       inverse takes that layout back to the n samples (scaled 1/n, so it
//       is the exact inverse).  work holds n/2 complex values.
//
// Algorithm: self-sorting Stockham transform (T. G. Stockham, AFIPS 1966;
// mixed-radix form after C. Temperton, "Self-sorting mixed-radix fast
// Fourier transforms", J. Comput. Phys. 52, 1983), decimation in frequency
// (J. W. Cooley and J. W. Tukey, Math. Comp. 19, 1965).  Stage (p, s, m)
// of the plan maps x to y, ping-ponging between data and work:
//   y[k + s (p q + t)] = w_{pm}^{q t} sum_{r<p} x[k + s (q + r m)] w_p^{r t}
// so the output is in natural order without a bit-reversal pass.  Radix
// codelets 2, 3, 4 and 5 (the 5-point one with the cos/sin(2 pi/5) and
// (4 pi/5) constants, as in FFTW's generated codelets: M. Frigo, "A fast
// Fourier transform compiler", PLDI 1999) run four complex values per
// vector<8xf32> step along k, all sharing one broadcast twiddle; the plan
// puts radix 4 first so every stride s after the first stage is a multiple
// of 4 and only the first stage (s = 1) uses masked two-lane transfers.
// The inverse conjugates the twiddles and codelet constants by sign
// vectors instead of a second table.  A plan with an odd number of stages
// first copies data to work, so the last stage always lands in data.
//
// Accuracy: Cooley-Tukey FFTs are normwise stable, ||Y - X|| <= c log2(n)
// u ||X|| (N. J. Higham, "Accuracy and Stability of Numerical Algorithms",
// 2nd ed., section 24.1; u = 2^-24, twiddles correctly rounded);
// guest/test/lib/math/fft_test.mlir checks 8 u ceil(log2 n) against an f64
// direct DFT for every generated length.
// Time O(n log n) (n sum_stages p operations), extra space: the caller's
// work buffer; tables 12 n + 16 bytes per generated length.
//
// Production users: the audio meter's spectrum (render/meter.mlir,
// fft_r32 at 512) and partitioned convolution (media/convolve.mlir,
// fft_r32 at 2B), both through fft_c32.
module {
  llvm.mlir.global external constant @fft_plan_count() : i64
  llvm.mlir.global external constant @fft_plans() : !llvm.array<0 x i64>
  llvm.mlir.global external constant @fft_tw() : !llvm.array<0 x f32>
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  //===-- plans ---------------------------------------------------------===//

  // The plan record for complex length n (r0-gen fft: 36 i64 words), or
  // null.  O(number of plans).
  func.func private @plan(%n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rec = arith.constant 36 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @fft_plan_count : !llvm.ptr
    %cnt = llvm.load %cg : !llvm.ptr -> i64
    %pl = llvm.mlir.addressof @fft_plans : !llvm.ptr
    %r = scf.for %i = %c0 to %cnt step %c1 iter_args(%f = %null) -> (!llvm.ptr) : i64 {
      %o = arith.muli %i, %rec : i64
      %p = llvm.getelementptr %pl[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %v, %n : i64
      %f1 = arith.select %hit, %p, %f : !llvm.ptr
      scf.yield %f1 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @pw(%rec: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %rec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Complex twiddle j of the table: (re, im).
  func.func private @tw(%j: i64) -> (f32, f32) {
    %c1 = arith.constant 1 : i64
    %t = llvm.mlir.addressof @fft_tw : !llvm.ptr
    %j2 = arith.shli %j, %c1 : i64
    %pr = llvm.getelementptr %t[%j2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %pi = llvm.getelementptr %pr[1] : (!llvm.ptr) -> !llvm.ptr, f32
    %re = llvm.load %pr : !llvm.ptr -> f32
    %im = llvm.load %pi : !llvm.ptr -> f32
    return %re, %im : f32, f32
  }

  //===-- complex arithmetic on four interleaved lanes ------------------===//
  // A vector<8xf32> holds four complex values (re, im).  nv = (d, -d, ...)
  // and jv = (-d, d, ...) for the transform direction d (-1 forward, +1
  // inverse).

  func.func private @swap(%a: vector<8xf32>) -> vector<8xf32> {
    %s = vector.shuffle %a, %a [1, 0, 3, 2, 5, 4, 7, 6] : vector<8xf32>, vector<8xf32>
    return %s : vector<8xf32>
  }

  // d i a.
  func.func private @muli(%a: vector<8xf32>, %jv: vector<8xf32>) -> vector<8xf32> {
    %s = func.call @swap(%a) : (vector<8xf32>) -> vector<8xf32>
    %r = arith.mulf %s, %jv : vector<8xf32>
    return %r : vector<8xf32>
  }

  // a w for the broadcast twiddle (wr, wi): wrv = wr, wiv = wi nv (the
  // conjugate for the inverse).
  func.func private @cmul(%a: vector<8xf32>, %wrv: vector<8xf32>, %wiv: vector<8xf32>) -> vector<8xf32> {
    %s = func.call @swap(%a) : (vector<8xf32>) -> vector<8xf32>
    %x = arith.mulf %a, %wrv : vector<8xf32>
    %y = arith.mulf %s, %wiv : vector<8xf32>
    %r = arith.addf %x, %y : vector<8xf32>
    return %r : vector<8xf32>
  }

  // Twiddle t (1 <= t < p) of column q of a stage whose table starts at
  // complex entry `base`, as (wrv, wiv).
  func.func private @twv(%base: i64, %q: index, %p: i64, %t: i64, %nv: vector<8xf32>) -> (vector<8xf32>, vector<8xf32>) {
    %c1 = arith.constant 1 : i64
    %qi = arith.index_cast %q : index to i64
    %pm1 = arith.subi %p, %c1 : i64
    %row = arith.muli %qi, %pm1 : i64
    %o0 = arith.addi %base, %row : i64
    %o1 = arith.addi %o0, %t : i64
    %o = arith.subi %o1, %c1 : i64
    %wr, %wi = func.call @tw(%o) : (i64) -> (f32, f32)
    %wrv = vector.broadcast %wr : f32 to vector<8xf32>
    %wib = vector.broadcast %wi : f32 to vector<8xf32>
    %wiv = arith.mulf %wib, %nv : vector<8xf32>
    return %wrv, %wiv : vector<8xf32>, vector<8xf32>
  }

  func.func private @ld(%v: memref<?xf32>, %i: index, %mask: vector<8xi1>) -> vector<8xf32> {
    %z = arith.constant dense<0.0> : vector<8xf32>
    %r = vector.maskedload %v[%i], %mask, %z : memref<?xf32>, vector<8xi1>, vector<8xf32> into vector<8xf32>
    return %r : vector<8xf32>
  }

  func.func private @st(%v: memref<?xf32>, %i: index, %mask: vector<8xi1>, %x: vector<8xf32>) {
    vector.maskedstore %v[%i], %mask, %x : memref<?xf32>, vector<8xi1>, vector<8xf32>
    return
  }

  //===-- codelets: one column of four lanes ----------------------------===//
  // Input r of the column at float index xo + r xs, output t at yo + t ys.

  func.func private @col2(%x: memref<?xf32>, %y: memref<?xf32>, %xo: index, %xs: index, %yo: index, %ys: index, %mask: vector<8xi1>, %w1r: vector<8xf32>, %w1i: vector<8xf32>) {
    %i1 = arith.addi %xo, %xs : index
    %a0 = func.call @ld(%x, %xo, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a1 = func.call @ld(%x, %i1, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %b0 = arith.addf %a0, %a1 : vector<8xf32>
    %d1 = arith.subf %a0, %a1 : vector<8xf32>
    %b1 = func.call @cmul(%d1, %w1r, %w1i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %o1 = arith.addi %yo, %ys : index
    func.call @st(%y, %yo, %mask, %b0) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o1, %mask, %b1) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    return
  }

  // b1, b2 = a0 - (a1 + a2)/2 -+ d i (sqrt(3)/2)(a1 - a2).
  func.func private @col3(%x: memref<?xf32>, %y: memref<?xf32>, %xo: index, %xs: index, %yo: index, %ys: index, %mask: vector<8xi1>, %jv: vector<8xf32>, %w1r: vector<8xf32>, %w1i: vector<8xf32>, %w2r: vector<8xf32>, %w2i: vector<8xf32>) {
    %half = arith.constant dense<0.5> : vector<8xf32>
    %s3 = arith.constant dense<0.866025403784438646763723170752936183> : vector<8xf32>
    %i1 = arith.addi %xo, %xs : index
    %i2 = arith.addi %i1, %xs : index
    %a0 = func.call @ld(%x, %xo, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a1 = func.call @ld(%x, %i1, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a2 = func.call @ld(%x, %i2, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %s = arith.addf %a1, %a2 : vector<8xf32>
    %d = arith.subf %a1, %a2 : vector<8xf32>
    %b0 = arith.addf %a0, %s : vector<8xf32>
    %hs = arith.mulf %s, %half : vector<8xf32>
    %t1 = arith.subf %a0, %hs : vector<8xf32>
    %id = func.call @muli(%d, %jv) : (vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %u = arith.mulf %id, %s3 : vector<8xf32>
    %c1 = arith.addf %t1, %u : vector<8xf32>
    %c2 = arith.subf %t1, %u : vector<8xf32>
    %b1 = func.call @cmul(%c1, %w1r, %w1i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %b2 = func.call @cmul(%c2, %w2r, %w2i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %o1 = arith.addi %yo, %ys : index
    %o2 = arith.addi %o1, %ys : index
    func.call @st(%y, %yo, %mask, %b0) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o1, %mask, %b1) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o2, %mask, %b2) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    return
  }

  // b0 = (a0 + a2) + (a1 + a3), b2 = (a0 + a2) - (a1 + a3),
  // b1, b3 = (a0 - a2) +- d i (a1 - a3).
  func.func private @col4(%x: memref<?xf32>, %y: memref<?xf32>, %xo: index, %xs: index, %yo: index, %ys: index, %mask: vector<8xi1>, %jv: vector<8xf32>, %w1r: vector<8xf32>, %w1i: vector<8xf32>, %w2r: vector<8xf32>, %w2i: vector<8xf32>, %w3r: vector<8xf32>, %w3i: vector<8xf32>) {
    %i1 = arith.addi %xo, %xs : index
    %i2 = arith.addi %i1, %xs : index
    %i3 = arith.addi %i2, %xs : index
    %a0 = func.call @ld(%x, %xo, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a1 = func.call @ld(%x, %i1, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a2 = func.call @ld(%x, %i2, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a3 = func.call @ld(%x, %i3, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %s02 = arith.addf %a0, %a2 : vector<8xf32>
    %d02 = arith.subf %a0, %a2 : vector<8xf32>
    %s13 = arith.addf %a1, %a3 : vector<8xf32>
    %d13 = arith.subf %a1, %a3 : vector<8xf32>
    %j = func.call @muli(%d13, %jv) : (vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %b0 = arith.addf %s02, %s13 : vector<8xf32>
    %c2 = arith.subf %s02, %s13 : vector<8xf32>
    %c1 = arith.addf %d02, %j : vector<8xf32>
    %c3 = arith.subf %d02, %j : vector<8xf32>
    %b1 = func.call @cmul(%c1, %w1r, %w1i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %b2 = func.call @cmul(%c2, %w2r, %w2i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %b3 = func.call @cmul(%c3, %w3r, %w3i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %o1 = arith.addi %yo, %ys : index
    %o2 = arith.addi %o1, %ys : index
    %o3 = arith.addi %o2, %ys : index
    func.call @st(%y, %yo, %mask, %b0) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o1, %mask, %b1) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o2, %mask, %b2) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o3, %mask, %b3) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    return
  }

  // With u1 = a1 + a4, v1 = a1 - a4, u2 = a2 + a3, v2 = a2 - a3,
  // c1 = cos(2 pi/5), c2 = cos(4 pi/5), s1 = sin(2 pi/5), s2 = sin(4 pi/5):
  // b0 = a0 + u1 + u2, b1, b4 = a0 + c1 u1 + c2 u2 +- d i (s1 v1 + s2 v2),
  // b2, b3 = a0 + c2 u1 + c1 u2 +- d i (s2 v1 - s1 v2).
  func.func private @col5(%x: memref<?xf32>, %y: memref<?xf32>, %xo: index, %xs: index, %yo: index, %ys: index, %mask: vector<8xi1>, %jv: vector<8xf32>, %w1r: vector<8xf32>, %w1i: vector<8xf32>, %w2r: vector<8xf32>, %w2i: vector<8xf32>, %w3r: vector<8xf32>, %w3i: vector<8xf32>, %w4r: vector<8xf32>, %w4i: vector<8xf32>) {
    %k1 = arith.constant dense<0.309016994374947424102293417182819059> : vector<8xf32>
    %k2 = arith.constant dense<-0.809016994374947424102293417182819059> : vector<8xf32>
    %q1 = arith.constant dense<0.951056516295153572116439333379382143> : vector<8xf32>
    %q2 = arith.constant dense<0.587785252292473129168705954639072769> : vector<8xf32>
    %i1 = arith.addi %xo, %xs : index
    %i2 = arith.addi %i1, %xs : index
    %i3 = arith.addi %i2, %xs : index
    %i4 = arith.addi %i3, %xs : index
    %a0 = func.call @ld(%x, %xo, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a1 = func.call @ld(%x, %i1, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a2 = func.call @ld(%x, %i2, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a3 = func.call @ld(%x, %i3, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %a4 = func.call @ld(%x, %i4, %mask) : (memref<?xf32>, index, vector<8xi1>) -> vector<8xf32>
    %u1 = arith.addf %a1, %a4 : vector<8xf32>
    %v1 = arith.subf %a1, %a4 : vector<8xf32>
    %u2 = arith.addf %a2, %a3 : vector<8xf32>
    %v2 = arith.subf %a2, %a3 : vector<8xf32>
    %u12 = arith.addf %u1, %u2 : vector<8xf32>
    %b0 = arith.addf %a0, %u12 : vector<8xf32>
    %p11 = arith.mulf %k1, %u1 : vector<8xf32>
    %p22 = arith.mulf %k2, %u2 : vector<8xf32>
    %p21 = arith.mulf %k2, %u1 : vector<8xf32>
    %p12 = arith.mulf %k1, %u2 : vector<8xf32>
    %r1a = arith.addf %p11, %p22 : vector<8xf32>
    %r2a = arith.addf %p21, %p12 : vector<8xf32>
    %r1 = arith.addf %a0, %r1a : vector<8xf32>
    %r2 = arith.addf %a0, %r2a : vector<8xf32>
    %m11 = arith.mulf %q1, %v1 : vector<8xf32>
    %m22 = arith.mulf %q2, %v2 : vector<8xf32>
    %m21 = arith.mulf %q2, %v1 : vector<8xf32>
    %m12 = arith.mulf %q1, %v2 : vector<8xf32>
    %j1 = arith.addf %m11, %m22 : vector<8xf32>
    %j2 = arith.subf %m21, %m12 : vector<8xf32>
    %ij1 = func.call @muli(%j1, %jv) : (vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %ij2 = func.call @muli(%j2, %jv) : (vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %c1 = arith.addf %r1, %ij1 : vector<8xf32>
    %c4 = arith.subf %r1, %ij1 : vector<8xf32>
    %c2 = arith.addf %r2, %ij2 : vector<8xf32>
    %c3 = arith.subf %r2, %ij2 : vector<8xf32>
    %b1 = func.call @cmul(%c1, %w1r, %w1i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %b2 = func.call @cmul(%c2, %w2r, %w2i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %b3 = func.call @cmul(%c3, %w3r, %w3i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %b4 = func.call @cmul(%c4, %w4r, %w4i) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
    %o1 = arith.addi %yo, %ys : index
    %o2 = arith.addi %o1, %ys : index
    %o3 = arith.addi %o2, %ys : index
    %o4 = arith.addi %o3, %ys : index
    func.call @st(%y, %yo, %mask, %b0) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o1, %mask, %b1) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o2, %mask, %b2) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o3, %mask, %b3) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    func.call @st(%y, %o4, %mask, %b4) : (memref<?xf32>, index, vector<8xi1>, vector<8xf32>) -> ()
    return
  }

  //===-- stages --------------------------------------------------------===//

  // Column geometry of (q, k) for radix p: (xo, xs, yo, ys) in floats.
  func.func private @geom(%p: index, %s: index, %m: index, %q: index, %k: index) -> (index, index, index, index) {
    %c2 = arith.constant 2 : index
    %k2 = arith.muli %k, %c2 : index
    %s2 = arith.muli %s, %c2 : index
    %qs = arith.muli %q, %s2 : index
    %xo = arith.addi %qs, %k2 : index
    %xs = arith.muli %m, %s2 : index
    %pq = arith.muli %qs, %p : index
    %yo = arith.addi %pq, %k2 : index
    return %xo, %xs, %yo, %s2 : index, index, index, index
  }

  // Lanes (four complex values) of the column step at k: all of them when
  // s is a multiple of 4, else min(4, s - k) complex values.
  func.func private @lanes(%s: index, %k: index) -> vector<8xi1> {
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %left = arith.subi %s, %k : index
    %n = arith.minui %left, %c4 : index
    %f = arith.muli %n, %c2 : index
    %mask = vector.create_mask %f : vector<8xi1>
    return %mask : vector<8xi1>
  }

  // One stage: radix p, stride s, m columns, twiddles from complex entry tw.
  func.func private @stage(%x: memref<?xf32>, %y: memref<?xf32>, %p64: i64, %s64: i64, %m64: i64, %tw: i64, %nv: vector<8xf32>, %jv: vector<8xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %t1 = arith.constant 1 : i64
    %t2 = arith.constant 2 : i64
    %t3 = arith.constant 3 : i64
    %t4 = arith.constant 4 : i64
    %all = arith.constant dense<true> : vector<8xi1>
    %p = arith.index_cast %p64 : i64 to index
    %s = arith.index_cast %s64 : i64 to index
    %m = arith.index_cast %m64 : i64 to index
    %s4 = arith.remui %s, %c4 : index
    %wide = arith.cmpi eq, %s4, %c0 : index
    scf.for %q = %c0 to %m step %c1 {
      %w1r, %w1i = func.call @twv(%tw, %q, %p64, %t1, %nv) : (i64, index, i64, i64, vector<8xf32>) -> (vector<8xf32>, vector<8xf32>)
      scf.index_switch %p
      case 2 {
        scf.for %k = %c0 to %s step %c4 {
          %xo, %xs, %yo, %ys = func.call @geom(%p, %s, %m, %q, %k) : (index, index, index, index, index) -> (index, index, index, index)
          %mask = scf.if %wide -> (vector<8xi1>) {
            scf.yield %all : vector<8xi1>
          } else {
            %mk = func.call @lanes(%s, %k) : (index, index) -> vector<8xi1>
            scf.yield %mk : vector<8xi1>
          }
          func.call @col2(%x, %y, %xo, %xs, %yo, %ys, %mask, %w1r, %w1i) : (memref<?xf32>, memref<?xf32>, index, index, index, index, vector<8xi1>, vector<8xf32>, vector<8xf32>) -> ()
        }
        scf.yield
      }
      case 3 {
        %w2r, %w2i = func.call @twv(%tw, %q, %p64, %t2, %nv) : (i64, index, i64, i64, vector<8xf32>) -> (vector<8xf32>, vector<8xf32>)
        scf.for %k = %c0 to %s step %c4 {
          %xo, %xs, %yo, %ys = func.call @geom(%p, %s, %m, %q, %k) : (index, index, index, index, index) -> (index, index, index, index)
          %mask = scf.if %wide -> (vector<8xi1>) {
            scf.yield %all : vector<8xi1>
          } else {
            %mk = func.call @lanes(%s, %k) : (index, index) -> vector<8xi1>
            scf.yield %mk : vector<8xi1>
          }
          func.call @col3(%x, %y, %xo, %xs, %yo, %ys, %mask, %jv, %w1r, %w1i, %w2r, %w2i) : (memref<?xf32>, memref<?xf32>, index, index, index, index, vector<8xi1>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) -> ()
        }
        scf.yield
      }
      case 4 {
        %w2r, %w2i = func.call @twv(%tw, %q, %p64, %t2, %nv) : (i64, index, i64, i64, vector<8xf32>) -> (vector<8xf32>, vector<8xf32>)
        %w3r, %w3i = func.call @twv(%tw, %q, %p64, %t3, %nv) : (i64, index, i64, i64, vector<8xf32>) -> (vector<8xf32>, vector<8xf32>)
        scf.for %k = %c0 to %s step %c4 {
          %xo, %xs, %yo, %ys = func.call @geom(%p, %s, %m, %q, %k) : (index, index, index, index, index) -> (index, index, index, index)
          %mask = scf.if %wide -> (vector<8xi1>) {
            scf.yield %all : vector<8xi1>
          } else {
            %mk = func.call @lanes(%s, %k) : (index, index) -> vector<8xi1>
            scf.yield %mk : vector<8xi1>
          }
          func.call @col4(%x, %y, %xo, %xs, %yo, %ys, %mask, %jv, %w1r, %w1i, %w2r, %w2i, %w3r, %w3i) : (memref<?xf32>, memref<?xf32>, index, index, index, index, vector<8xi1>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) -> ()
        }
        scf.yield
      }
      default {
        %w2r, %w2i = func.call @twv(%tw, %q, %p64, %t2, %nv) : (i64, index, i64, i64, vector<8xf32>) -> (vector<8xf32>, vector<8xf32>)
        %w3r, %w3i = func.call @twv(%tw, %q, %p64, %t3, %nv) : (i64, index, i64, i64, vector<8xf32>) -> (vector<8xf32>, vector<8xf32>)
        %w4r, %w4i = func.call @twv(%tw, %q, %p64, %t4, %nv) : (i64, index, i64, i64, vector<8xf32>) -> (vector<8xf32>, vector<8xf32>)
        scf.for %k = %c0 to %s step %c4 {
          %xo, %xs, %yo, %ys = func.call @geom(%p, %s, %m, %q, %k) : (index, index, index, index, index) -> (index, index, index, index)
          %mask = scf.if %wide -> (vector<8xi1>) {
            scf.yield %all : vector<8xi1>
          } else {
            %mk = func.call @lanes(%s, %k) : (index, index) -> vector<8xi1>
            scf.yield %mk : vector<8xi1>
          }
          func.call @col5(%x, %y, %xo, %xs, %yo, %ys, %mask, %jv, %w1r, %w1i, %w2r, %w2i, %w3r, %w3i, %w4r, %w4i) : (memref<?xf32>, memref<?xf32>, index, index, index, index, vector<8xi1>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) -> ()
        }
        scf.yield
      }
    }
    return
  }

  // The unscaled transform of n complex values in data by plan rec (the
  // plan generator emits radices 2, 3, 4 and 5 only; 5 is the default
  // case); inverse conjugates.
  func.func private @run(%rec: !llvm.ptr, %data: !llvm.ptr, %work: !llvm.ptr, %n: i64, %inverse: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %fwd = arith.constant dense<[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]> : vector<8xf32>
    %inv = arith.constant dense<[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]> : vector<8xf32>
    %nv = arith.select %inverse, %inv, %fwd : vector<8xf32>
    %jv = arith.negf %nv : vector<8xf32>
    %floats = arith.muli %n, %c2 : i64
    %dv = layout.view %data sizes(%floats) strides(%c1) : memref<?xf32>
    %wv = layout.view %work sizes(%floats) strides(%c1) : memref<?xf32>
    %stages = func.call @pw(%rec, %c1) : (!llvm.ptr, i64) -> i64
    %odd0 = arith.andi %stages, %c1 : i64
    %odd = arith.cmpi ne, %odd0, %c0 : i64
    scf.if %odd {
      %bytes = arith.muli %n, %c8 : i64
      %cp = llvm.call @memcpy(%work, %data, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %src0 = arith.select %odd, %wv, %dv : memref<?xf32>
    %dst0 = arith.select %odd, %dv, %wv : memref<?xf32>
    %end:2 = scf.for %i = %c0 to %stages step %c1 iter_args(%src = %src0, %dst = %dst0) -> (memref<?xf32>, memref<?xf32>) : i64 {
      %i4 = arith.muli %i, %c4 : i64
      %b0 = arith.addi %i4, %c4 : i64
      %b1 = arith.addi %b0, %c1 : i64
      %b2 = arith.addi %b1, %c1 : i64
      %b3 = arith.addi %b2, %c1 : i64
      %p = func.call @pw(%rec, %b0) : (!llvm.ptr, i64) -> i64
      %s = func.call @pw(%rec, %b1) : (!llvm.ptr, i64) -> i64
      %m = func.call @pw(%rec, %b2) : (!llvm.ptr, i64) -> i64
      %tw = func.call @pw(%rec, %b3) : (!llvm.ptr, i64) -> i64
      func.call @stage(%src, %dst, %p, %s, %m, %tw, %nv, %jv) : (memref<?xf32>, memref<?xf32>, i64, i64, i64, i64, vector<8xf32>, vector<8xf32>) -> ()
      scf.yield %dst, %src : memref<?xf32>, memref<?xf32>
    }
    return
  }

  // x[0 .. count) *= g, eight floats per step.
  func.func private @scale(%x: !llvm.ptr, %count: i64, %g: f32) {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %one = arith.constant 1 : i64
    %pad = arith.constant 0.0 : f32
    %v = layout.view %x sizes(%count) strides(%one) : memref<?xf32>
    %ni = arith.index_cast %count : i64 to index
    %gv = vector.broadcast %g : f32 to vector<8xf32>
    scf.for %i = %c0 to %ni step %c8 {
      %a = vector.transfer_read %v[%i], %pad : memref<?xf32>, vector<8xf32>
      %b = arith.mulf %a, %gv : vector<8xf32>
      vector.transfer_write %b, %v[%i] : vector<8xf32>, memref<?xf32>
    }
    return
  }

  func.func @fft_c32(%data: !llvm.ptr, %work: !llvm.ptr, %n: i64, %inverse: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %one = arith.constant 1.0 : f32
    %rec = func.call @plan(%n) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %rec, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%einval : i64), ^go
  ^go:
    %inv = arith.cmpi ne, %inverse, %c0 : i64
    func.call @run(%rec, %data, %work, %n, %inv) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> ()
    scf.if %inv {
      %nf = arith.uitofp %n : i64 to f32
      %g = arith.divf %one, %nf : f32
      %count = arith.muli %n, %c2 : i64
      func.call @scale(%data, %count, %g) : (!llvm.ptr, i64, f32) -> ()
    }
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- real transforms -----------------------------------------------===//

  func.func private @ldc(%d: !llvm.ptr, %k: i64) -> (f32, f32) {
    %c1 = arith.constant 1 : i64
    %k2 = arith.shli %k, %c1 : i64
    %pr = llvm.getelementptr %d[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %pi = llvm.getelementptr %pr[1] : (!llvm.ptr) -> !llvm.ptr, f32
    %re = llvm.load %pr : !llvm.ptr -> f32
    %im = llvm.load %pi : !llvm.ptr -> f32
    return %re, %im : f32, f32
  }

  func.func private @stc(%d: !llvm.ptr, %k: i64, %re: f32, %im: f32) {
    %c1 = arith.constant 1 : i64
    %k2 = arith.shli %k, %c1 : i64
    %pr = llvm.getelementptr %d[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %pi = llvm.getelementptr %pr[1] : (!llvm.ptr) -> !llvm.ptr, f32
    llvm.store %re, %pr : f32, !llvm.ptr
    llvm.store %im, %pi : f32, !llvm.ptr
    return
  }

  // Forward split of Z = FFT_N(x[2j] + i x[2j+1]) (N = n/2, W = e^{-i pi/N}):
  // with A = Z[k], B = conj Z[N-k], Fe = (A + B)/2, Fo = -i (A - B)/2,
  // X[k] = Fe + W^k Fo and X[N-k] = conj(Fe - W^k Fo); X[0], X[N] =
  // Re Z[0] +- Im Z[0].
  func.func private @split_fwd(%d: !llvm.ptr, %nh: i64, %rtw: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %half = arith.constant 0.5 : f32
    %z0r, %z0i = func.call @ldc(%d, %c0) : (!llvm.ptr, i64) -> (f32, f32)
    %x0 = arith.addf %z0r, %z0i : f32
    %xn = arith.subf %z0r, %z0i : f32
    func.call @stc(%d, %c0, %x0, %xn) : (!llvm.ptr, i64, f32, f32) -> ()
    %q = arith.shrui %nh, %c1 : i64
    %qe = arith.addi %q, %c1 : i64
    scf.for %k = %c1 to %qe step %c1 : i64 {
      %j = arith.subi %nh, %k : i64
      %ar, %ai = func.call @ldc(%d, %k) : (!llvm.ptr, i64) -> (f32, f32)
      %br, %bi0 = func.call @ldc(%d, %j) : (!llvm.ptr, i64) -> (f32, f32)
      %bi = arith.negf %bi0 : f32
      %sr = arith.addf %ar, %br : f32
      %si = arith.addf %ai, %bi : f32
      %fer = arith.mulf %sr, %half : f32
      %fei = arith.mulf %si, %half : f32
      %dr = arith.subf %ar, %br : f32
      %di = arith.subf %ai, %bi : f32
      // Fo = -i D / 2 = (Di / 2, -Dr / 2).
      %for = arith.mulf %di, %half : f32
      %dh = arith.mulf %dr, %half : f32
      %foi = arith.negf %dh : f32
      %wi_k = arith.addi %rtw, %k : i64
      %wr, %wi = func.call @tw(%wi_k) : (i64) -> (f32, f32)
      %p1 = arith.mulf %wr, %for : f32
      %p2 = arith.mulf %wi, %foi : f32
      %p3 = arith.mulf %wr, %foi : f32
      %p4 = arith.mulf %wi, %for : f32
      %tr = arith.subf %p1, %p2 : f32
      %ti = arith.addf %p3, %p4 : f32
      %xkr = arith.addf %fer, %tr : f32
      %xki = arith.addf %fei, %ti : f32
      %xjr = arith.subf %fer, %tr : f32
      %xji = arith.subf %ti, %fei : f32
      func.call @stc(%d, %j, %xjr, %xji) : (!llvm.ptr, i64, f32, f32) -> ()
      func.call @stc(%d, %k, %xkr, %xki) : (!llvm.ptr, i64, f32, f32) -> ()
    }
    return
  }

  // Inverse of split_fwd (h = 1/2; the complex inverse that follows
  // scales by 1/N): Fe = h (A + B), Fo = h (A - B) conj W^k (A = X[k],
  // B = conj X[N-k]), Z[k] = Fe + i Fo, Z[N-k] = conj Fe + i conj Fo;
  // Z[0] = h (X0 + XN) + i h (X0 - XN).
  func.func private @split_inv(%d: !llvm.ptr, %nh: i64, %rtw: i64, %h: f32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %x0, %xn = func.call @ldc(%d, %c0) : (!llvm.ptr, i64) -> (f32, f32)
    %s0 = arith.addf %x0, %xn : f32
    %d0 = arith.subf %x0, %xn : f32
    %z0r = arith.mulf %s0, %h : f32
    %z0i = arith.mulf %d0, %h : f32
    func.call @stc(%d, %c0, %z0r, %z0i) : (!llvm.ptr, i64, f32, f32) -> ()
    %q = arith.shrui %nh, %c1 : i64
    %qe = arith.addi %q, %c1 : i64
    scf.for %k = %c1 to %qe step %c1 : i64 {
      %j = arith.subi %nh, %k : i64
      %ar, %ai = func.call @ldc(%d, %k) : (!llvm.ptr, i64) -> (f32, f32)
      %br, %bi0 = func.call @ldc(%d, %j) : (!llvm.ptr, i64) -> (f32, f32)
      %bi = arith.negf %bi0 : f32
      %sr = arith.addf %ar, %br : f32
      %si = arith.addf %ai, %bi : f32
      %fer = arith.mulf %sr, %h : f32
      %fei = arith.mulf %si, %h : f32
      %dr0 = arith.subf %ar, %br : f32
      %di0 = arith.subf %ai, %bi : f32
      %dr = arith.mulf %dr0, %h : f32
      %di = arith.mulf %di0, %h : f32
      %wi_k = arith.addi %rtw, %k : i64
      %wr, %wi = func.call @tw(%wi_k) : (i64) -> (f32, f32)
      // Fo = D conj W = (Dr wr + Di wi, Di wr - Dr wi).
      %p1 = arith.mulf %dr, %wr : f32
      %p2 = arith.mulf %di, %wi : f32
      %p3 = arith.mulf %di, %wr : f32
      %p4 = arith.mulf %dr, %wi : f32
      %for = arith.addf %p1, %p2 : f32
      %foi = arith.subf %p3, %p4 : f32
      %zkr = arith.subf %fer, %foi : f32
      %zki = arith.addf %fei, %for : f32
      %zjr = arith.addf %fer, %foi : f32
      %zji = arith.subf %for, %fei : f32
      func.call @stc(%d, %j, %zjr, %zji) : (!llvm.ptr, i64, f32, f32) -> ()
      func.call @stc(%d, %k, %zkr, %zki) : (!llvm.ptr, i64, f32, f32) -> ()
    }
    return
  }

  func.func @fft_r32(%data: !llvm.ptr, %work: !llvm.ptr, %n: i64, %inverse: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %odd0 = arith.andi %n, %c1 : i64
    %odd = arith.cmpi ne, %odd0, %c0 : i64
    cf.cond_br %odd, ^ret(%einval : i64), ^find
  ^find:
    %nh = arith.shrui %n, %c1 : i64
    %rec = func.call @plan(%nh) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %rec, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%einval : i64), ^go
  ^go:
    %rtw = func.call @pw(%rec, %c2) : (!llvm.ptr, i64) -> i64
    %inv = arith.cmpi ne, %inverse, %c0 : i64
    %st = scf.if %inv -> (i64) {
      %h = arith.constant 0.5 : f32
      func.call @split_inv(%data, %nh, %rtw, %h) : (!llvm.ptr, i64, i64, f32) -> ()
      %e = func.call @fft_c32(%data, %work, %nh, %inverse) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %e : i64
    } else {
      %e = func.call @fft_c32(%data, %work, %nh, %inverse) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      func.call @split_fwd(%data, %nh, %rtw) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %e : i64
    }
    cf.br ^ret(%st : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
