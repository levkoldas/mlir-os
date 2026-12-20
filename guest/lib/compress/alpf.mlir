// ALP: exact encoding of binary64 values as small integers (A. Afroozeh,
// L. Kuffo and P. Boncz, "ALP: Adaptive Lossless floating-Point
// Compression", SIGMOD 2024; [F17]).
//
// A value v is written as the integer d = round(v * 10^e * 10^-f) for an
// exponent e and factor f (0 <= f <= e <= 18) and decoded as
// d * 10^f * 10^-e, each product one IEEE multiply by a table constant
// (10^k exact for k <= 18 and the nearest double to 10^-k, the reference
// implementation's EXP_ARR/FRAC_ARR).  d is kept only when decoding it gives
// back the identical 64-bit pattern of v; every other value is an
// exception stored verbatim (its bits and its u16 position) and its d slot
// takes the block's first encoded value, so it does not widen the
// frame-of-reference bit packing the digits go through next
// (lib/compress/ffor.mlir).  The bit-pattern test makes the scheme exact
// for every input: -0.0 (round gives +0), NaNs of any payload and the
// infinities (outside the |x| < 2^51 range where rounding is exact),
// subnormals and values without a short decimal form all become
// exceptions.  Rounding is the reference's fast_round: (x + 2^52 + 2^51) -
// (2^52 + 2^51) rounds |x| < 2^51 to the nearest integer, ties to even,
// with two IEEE additions (no libm call, no x87 state).
//
// Choice of (e, f), the paper's two-level sampling: alpf_sample takes up to
// 8 blocks of 1024 values spread over its input (a 64 KiB column chunk,
// the store's row group) and, for 32 values spread over each, searches all
// 190 (e, f) pairs for the smallest estimated size (sample count x bit
// width of the encoded digits + 80 bits per exception); the at most 5 pairs
// that won most often are the candidates.  alpf_encode then estimates only
// those candidates on 32 values of its block and encodes the block with
// the best.  Ties prefer the larger exponent, then the larger factor (the
// search order).
//
// API (src/out: f64 arrays as raw 64-bit words; digits: i64; xbits: u64;
// xpos: u16; n <= 1024 for one block):
//   alpf_sample(src, n, cands) -> k        cands[0..k) = e | f << 8, k <= 5
//   alpf_encode(src, n, cands, k, digits, xbits, xpos, efp) -> exceptions
//       digits[0..n) and the exceptions; *efp = e | f << 8 (k >= 1)
//   alpf_decode(digits, n, ef, xbits, xpos, nexc, out) -> 0 | -1 (an
//       exception position >= n or e/f out of range); out may be digits
// Complexity: sample O(8 x 190 x 32) per call, encode O(5 x 32 + n),
// decode O(n + exceptions) (16-lane vector multiplies); O(1) extra space.
module {
  llvm.mlir.global internal constant @alp_f10(dense<[1.0e0, 1.0e1, 1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10, 1.0e11, 1.0e12, 1.0e13, 1.0e14, 1.0e15, 1.0e16, 1.0e17, 1.0e18]> : tensor<19xf64>) {alignment = 8 : i64} : !llvm.array<19 x f64>
  llvm.mlir.global internal constant @alp_if10(dense<[1.0e0, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8, 1.0e-9, 1.0e-10, 1.0e-11, 1.0e-12, 1.0e-13, 1.0e-14, 1.0e-15, 1.0e-16, 1.0e-17, 1.0e-18]> : tensor<19xf64>) {alignment = 8 : i64} : !llvm.array<19 x f64>

  func.func private @f10(%k: i64) -> f64 {
    %g = llvm.mlir.addressof @alp_f10 : !llvm.ptr
    %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v = llvm.load %p : !llvm.ptr -> f64
    return %v : f64
  }
  func.func private @if10(%k: i64) -> f64 {
    %g = llvm.mlir.addressof @alp_if10 : !llvm.ptr
    %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v = llvm.load %p : !llvm.ptr -> f64
    return %v : f64
  }
  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // (d, kept) for the value with bits vb under 10^e (fe), 10^-f (iff),
  // decoded with 10^f (ff) and 10^-e (ife).
  func.func private @enc1(%vb: i64, %fe: f64, %iff: f64, %ff: f64, %ife: f64) -> (i64, i1) {
    %lim = arith.constant 2251799813685248.0 : f64
    %nlim = arith.constant -2251799813685248.0 : f64
    %magic = arith.constant 6755399441055744.0 : f64
    %zf = arith.constant 0.0 : f64
    %v = arith.bitcast %vb : i64 to f64
    %x0 = arith.mulf %v, %fe : f64
    %x = arith.mulf %x0, %iff : f64
    %a = arith.cmpf olt, %x, %lim : f64
    %b = arith.cmpf ogt, %x, %nlim : f64
    %inr = arith.andi %a, %b : i1
    %xs = arith.select %inr, %x, %zf : f64
    %r0 = arith.addf %xs, %magic : f64
    %r = arith.subf %r0, %magic : f64
    %d = arith.fptosi %r : f64 to i64
    %df = arith.sitofp %d : i64 to f64
    %y0 = arith.mulf %df, %ff : f64
    %y = arith.mulf %y0, %ife : f64
    %yb = arith.bitcast %y : f64 to i64
    %same = arith.cmpi eq, %yb, %vb : i64
    %ok = arith.andi %inr, %same : i1
    return %d, %ok : i64, i1
  }

  // Estimated bits for ns values at stride `stride` from src under (e, f).
  func.func private @cost(%src: !llvm.ptr, %ns: i64, %stride: i64, %e: i64, %f: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %imin = arith.constant -9223372036854775808 : i64
    %fe = func.call @f10(%e) : (i64) -> f64
    %iff = func.call @if10(%f) : (i64) -> f64
    %ff = func.call @f10(%f) : (i64) -> f64
    %ife = func.call @if10(%e) : (i64) -> f64
    %r:3 = scf.for %s = %c0 to %ns step %c1 iter_args(%mn = %imax, %mx = %imin, %x = %c0) -> (i64, i64, i64) : i64 {
      %i = arith.muli %s, %stride : i64
      %vb = func.call @ld(%src, %i) : (!llvm.ptr, i64) -> i64
      %d, %ok = func.call @enc1(%vb, %fe, %iff, %ff, %ife) : (i64, f64, f64, f64, f64) -> (i64, i1)
      %mn1 = arith.minsi %mn, %d : i64
      %mx1 = arith.maxsi %mx, %d : i64
      %mn2 = arith.select %ok, %mn1, %mn : i64
      %mx2 = arith.select %ok, %mx1, %mx : i64
      %x1 = arith.addi %x, %c1 : i64
      %x2 = arith.select %ok, %x, %x1 : i64
      scf.yield %mn2, %mx2, %x2 : i64, i64, i64
    }
    %any = arith.cmpi slt, %r#2, %ns : i64
    %span = arith.subi %r#1, %r#0 : i64
    %lz = math.ctlz %span : i64
    %w0 = arith.subi %c64, %lz : i64
    %w = arith.select %any, %w0, %c0 : i64
    %bw = arith.muli %ns, %w : i64
    %bx = arith.muli %r#2, %c80 : i64
    %t = arith.addi %bw, %bx : i64
    return %t : i64
  }
  // Sample count and stride for n values: (min(n, 32), n / that).
  func.func private @samples(%n: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %ns = arith.minui %n, %c32 : i64
    %ns1 = arith.maxui %ns, %c1 : i64
    %st = arith.divui %n, %ns1 : i64
    return %ns, %st : i64, i64
  }
  // Best (e | f << 8) over all pairs for the sample of n values at src.
  func.func private @best_all(%src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %ns, %st = func.call @samples(%n) : (i64) -> (i64, i64)
    %r:2 = scf.for %ei = %c0 to %c19 step %c1 iter_args(%bc = %imax, %bp = %c0) -> (i64, i64) : i64 {
      %e = arith.subi %c18, %ei : i64
      %e1 = arith.addi %e, %c1 : i64
      %q:2 = scf.for %fi = %c0 to %e1 step %c1 iter_args(%bc2 = %bc, %bp2 = %bp) -> (i64, i64) : i64 {
        %f = arith.subi %e, %fi : i64
        %c = func.call @cost(%src, %ns, %st, %e, %f) : (!llvm.ptr, i64, i64, i64, i64) -> (i64)
        %better = arith.cmpi slt, %c, %bc2 : i64
        %fs = arith.shli %f, %c8 : i64
        %pair = arith.ori %e, %fs : i64
        %nc = arith.select %better, %c, %bc2 : i64
        %np = arith.select %better, %pair, %bp2 : i64
        scf.yield %nc, %np : i64, i64
      }
      scf.yield %q#0, %q#1 : i64, i64
    }
    return %r#1 : i64
  }
  // Search rank of a pair: larger e, then larger f, ranks higher.
  func.func private @rank(%pair: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %e = arith.andi %pair, %c255 : i64
    %f = arith.shrui %pair, %c8 : i64
    %eh = arith.shli %e, %c5 : i64
    %r = arith.ori %eh, %f : i64
    return %r : i64
  }

  func.func @alpf_sample(%src: !llvm.ptr, %n: i64, %cands: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c1023 = arith.constant 1023 : i64
    %c1024 = arith.constant 1024 : i64
    %cm1 = arith.constant -1 : i64
    %best = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n1 = arith.addi %n, %c1023 : i64
    %nblk = arith.divui %n1, %c1024 : i64
    %nb = arith.minui %nblk, %c8 : i64
    scf.for %b = %c0 to %nb step %c1 : i64 {
      %bm = arith.muli %b, %nblk : i64
      %bi = arith.divui %bm, %nb : i64
      %first = arith.muli %bi, %c1024 : i64
      %left = arith.subi %n, %first : i64
      %m = arith.minui %left, %c1024 : i64
      %p = llvm.getelementptr %src[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pair = func.call @best_all(%p, %m) : (!llvm.ptr, i64) -> i64
      %q = llvm.getelementptr %best[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %pair, %q : i64, !llvm.ptr
    }
    // The at most 5 most frequent winners (ties: higher rank).
    %k = scf.for %t = %c0 to %c5 step %c1 iter_args(%kk = %c0) -> (i64) : i64 {
      %pick:2 = scf.for %i = %c0 to %nb step %c1 iter_args(%bp = %cm1, %bs = %cm1) -> (i64, i64) : i64 {
        %pi = func.call @ld(%best, %i) : (!llvm.ptr, i64) -> i64
        %live = arith.cmpi ne, %pi, %cm1 : i64
        %cnt = scf.for %j = %c0 to %nb step %c1 iter_args(%c = %c0) -> (i64) : i64 {
          %pj = func.call @ld(%best, %j) : (!llvm.ptr, i64) -> i64
          %eq = arith.cmpi eq, %pj, %pi : i64
          %c2 = arith.addi %c, %c1 : i64
          %c3 = arith.select %eq, %c2, %c : i64
          scf.yield %c3 : i64
        }
        %rk = func.call @rank(%pi) : (i64) -> i64
        %score = arith.shli %cnt, %c8 : i64
        %sc = arith.ori %score, %rk : i64
        %better0 = arith.cmpi sgt, %sc, %bs : i64
        %better = arith.andi %live, %better0 : i1
        %np = arith.select %better, %pi, %bp : i64
        %ns = arith.select %better, %sc, %bs : i64
        scf.yield %np, %ns : i64, i64
      }
      %found = arith.cmpi ne, %pick#0, %cm1 : i64
      %k2 = scf.if %found -> (i64) {
        %q = llvm.getelementptr %cands[%kk] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %pick#0, %q : i64, !llvm.ptr
        scf.for %i = %c0 to %nb step %c1 : i64 {
          %pi = func.call @ld(%best, %i) : (!llvm.ptr, i64) -> i64
          %eq = arith.cmpi eq, %pi, %pick#0 : i64
          scf.if %eq {
            %qi = llvm.getelementptr %best[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %cm1, %qi : i64, !llvm.ptr
          }
        }
        %k3 = arith.addi %kk, %c1 : i64
        scf.yield %k3 : i64
      } else {
        scf.yield %kk : i64
      }
      scf.yield %k2 : i64
    }
    return %k : i64
  }

  func.func @alpf_encode(%src: !llvm.ptr, %n: i64, %cands: !llvm.ptr, %k: i64, %digits: !llvm.ptr, %xbits: !llvm.ptr, %xpos: !llvm.ptr, %efp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %ns, %st = func.call @samples(%n) : (i64) -> (i64, i64)
    %pair0 = llvm.load %cands : !llvm.ptr -> i64
    %ch:2 = scf.for %i = %c0 to %k step %c1 iter_args(%bc = %imax, %bp = %pair0) -> (i64, i64) : i64 {
      %pi = func.call @ld(%cands, %i) : (!llvm.ptr, i64) -> i64
      %e = arith.andi %pi, %c255 : i64
      %f = arith.shrui %pi, %c8 : i64
      %c = func.call @cost(%src, %ns, %st, %e, %f) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %better = arith.cmpi slt, %c, %bc : i64
      %nc = arith.select %better, %c, %bc : i64
      %np = arith.select %better, %pi, %bp : i64
      scf.yield %nc, %np : i64, i64
    }
    llvm.store %ch#1, %efp : i64, !llvm.ptr
    %e = arith.andi %ch#1, %c255 : i64
    %f = arith.shrui %ch#1, %c8 : i64
    %fe = func.call @f10(%e) : (i64) -> f64
    %iff = func.call @if10(%f) : (i64) -> f64
    %ff = func.call @f10(%f) : (i64) -> f64
    %ife = func.call @if10(%e) : (i64) -> f64
    %fl = arith.constant false
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %c0, %fill = %c0, %have = %fl) -> (i64, i64, i1) : i64 {
      %vb = func.call @ld(%src, %i) : (!llvm.ptr, i64) -> i64
      %d, %ok = func.call @enc1(%vb, %fe, %iff, %ff, %ife) : (i64, f64, f64, f64, f64) -> (i64, i1)
      %pd = llvm.getelementptr %digits[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %dv = arith.select %ok, %d, %c0 : i64
      llvm.store %dv, %pd : i64, !llvm.ptr
      %x2 = scf.if %ok -> (i64) {
        scf.yield %x : i64
      } else {
        %pb = llvm.getelementptr %xbits[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %vb, %pb : i64, !llvm.ptr
        %pp = llvm.getelementptr %xpos[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %i16 = arith.trunci %i : i64 to i16
        llvm.store %i16, %pp : i16, !llvm.ptr
        %x1 = arith.addi %x, %c1 : i64
        scf.yield %x1 : i64
      }
      %first = arith.cmpi eq, %have, %fl : i1
      %take = arith.andi %first, %ok : i1
      %fill2 = arith.select %take, %d, %fill : i64
      %have2 = arith.ori %have, %ok : i1
      scf.yield %x2, %fill2, %have2 : i64, i64, i1
    }
    scf.for %j = %c0 to %r#0 step %c1 : i64 {
      %pp = llvm.getelementptr %xpos[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %p16 = llvm.load %pp : !llvm.ptr -> i16
      %p = arith.extui %p16 : i16 to i64
      %pd = llvm.getelementptr %digits[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %r#1, %pd : i64, !llvm.ptr
    }
    return %r#0 : i64
  }

  func.func @alpf_decode(%digits: !llvm.ptr, %n: i64, %ef: i64, %xbits: !llvm.ptr, %xpos: !llvm.ptr, %nexc: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %e = arith.andi %ef, %c255 : i64
    %f = arith.shrui %ef, %c8 : i64
    %eok = arith.cmpi ule, %e, %c18 : i64
    %fok = arith.cmpi ule, %f, %e : i64
    %ok = arith.andi %eok, %fok : i1
    %r = scf.if %ok -> (i64) {
      %ff = func.call @f10(%f) : (i64) -> f64
      %ife = func.call @if10(%e) : (i64) -> f64
      %ffv = vector.broadcast %ff : f64 to vector<16xf64>
      %ifev = vector.broadcast %ife : f64 to vector<16xf64>
      %rows = arith.divui %n, %c16 : i64
      scf.for %j = %c0 to %rows step %c1 : i64 {
        %o = arith.muli %j, %c16 : i64
        %p = llvm.getelementptr %digits[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %q = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %d = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> vector<16xi64>
        %df = arith.sitofp %d : vector<16xi64> to vector<16xf64>
        %y0 = arith.mulf %df, %ffv : vector<16xf64>
        %y = arith.mulf %y0, %ifev : vector<16xf64>
        llvm.store %y, %q {alignment = 8 : i64} : vector<16xf64>, !llvm.ptr
      }
      %t0 = arith.muli %rows, %c16 : i64
      scf.for %i = %t0 to %n step %c1 : i64 {
        %d = func.call @ld(%digits, %i) : (!llvm.ptr, i64) -> i64
        %df = arith.sitofp %d : i64 to f64
        %y0 = arith.mulf %df, %ff : f64
        %y = arith.mulf %y0, %ife : f64
        %q = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        llvm.store %y, %q : f64, !llvm.ptr
      }
      %bad = scf.for %j = %c0 to %nexc step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %pp = llvm.getelementptr %xpos[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %p16 = llvm.load %pp : !llvm.ptr -> i16
        %p = arith.extui %p16 : i16 to i64
        %in = arith.cmpi ult, %p, %n : i64
        %b2 = scf.if %in -> (i64) {
          %vb = func.call @ld(%xbits, %j) : (!llvm.ptr, i64) -> i64
          %q = llvm.getelementptr %out[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %vb, %q : i64, !llvm.ptr
          scf.yield %b : i64
        } else {
          scf.yield %cm1 : i64
        }
        scf.yield %b2 : i64
      }
      scf.yield %bad : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
}
