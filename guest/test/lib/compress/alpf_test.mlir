// ALP f64 encoding tests (guest/lib/compress/alpf.mlir with
// guest/lib/compress/ffor.mlir packing the digits).
//
// test_alpf_roundtrip: every block below goes through alpf_sample,
//   alpf_encode, frame-of-reference packing of the digits, unpacking and
//   alpf_decode, and must come back with the identical 64-bit patterns:
//   two-decimal values (few exceptions: at most 1/16 of the block), mixed
//   decimal precisions, a partial block of 37 values, random bit patterns,
//   and @specials, whose first entries (-0.0, NaNs with payloads and sign,
//   the infinities, the smallest and largest subnormals) must be
//   exceptions while +0.0 and short decimals such as 0.1, 3.14159, 1.5
//   need not be.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @ffor_frame(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @ffor_width(i64, i64) -> i64
  llvm.func @ffor_pack(!llvm.ptr, i64, i64, i64, !llvm.ptr)
  llvm.func @ffor_unpack(!llvm.ptr, i64, i64, !llvm.ptr)
  llvm.func @alpf_sample(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @alpf_encode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alpf_decode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64

  // -0.0, +0.0, NaN payload 0x1234, signalling NaN, -NaN, +inf, -inf,
  // smallest and largest subnormal, 0.1, 3.14159, 1e300, -1e-300, DBL_MAX,
  // DBL_MIN, 2^63, 1.5, -2.25, 100.0, -0.5.
  llvm.mlir.global internal constant @specials(dense<[-9223372036854775808, 0, 9221120237041095220, 9218868437227405313, -2251799813685248, 9218868437227405312, -4503599627370496, 1, 4503599627370495, 4591870180066957722, 4614256650576692846, 9094988921128908188, -9104749988965452967, 9218868437227405311, 4503599627370496, 4890909195324358656, 4609434218613702656, -4611123068473966592, 4636737291354636288, -4620693217682128896]> : tensor<20xi64>) {alignment = 8 : i64} : !llvm.array<20 x i64>

  func.func private @xs(%x: i64) -> i64 {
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

  // Round trip of n values at src through ALP and packing; scratch work
  // (5 x 8 KiB).  (0 | 1 mismatch | 2 decode error, exceptions); xpos
  // keeps the exception positions.
  func.func private @rt(%src: !llvm.ptr, %n: i64, %work: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %k8 = arith.constant 8192 : i64
    %k16 = arith.constant 16384 : i64
    %k24 = arith.constant 24576 : i64
    %k32 = arith.constant 32768 : i64
    %digits = llvm.getelementptr %work[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %xbits = llvm.getelementptr %work[%k8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pk = llvm.getelementptr %work[%k16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %out = llvm.getelementptr %work[%k24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %xpos = llvm.getelementptr %work[%k32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cands = llvm.alloca %c5 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %efp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fr = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %k = llvm.call @alpf_sample(%src, %n, %cands) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %nexc = llvm.call @alpf_encode(%src, %n, %cands, %k, %digits, %xbits, %xpos, %efp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @ffor_frame(%digits, %n, %fr) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %mn = llvm.load %fr : !llvm.ptr -> i64
    %fr1 = llvm.getelementptr %fr[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %mx = llvm.load %fr1 : !llvm.ptr -> i64
    %w = llvm.call @ffor_width(%mn, %mx) : (i64, i64) -> i64
    llvm.call @ffor_pack(%digits, %n, %mn, %w, %pk) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    llvm.call @ffor_unpack(%pk, %w, %mn, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %ef = llvm.load %efp : !llvm.ptr -> i64
    %d = llvm.call @alpf_decode(%out, %n, %ef, %xbits, %xpos, %nexc, %out) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %dok = arith.cmpi eq, %d, %c0 : i64
    %nb = arith.muli %n, %c8 : i64
    %mc = llvm.call @memcmp(%out, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %same = arith.cmpi eq, %mc, %z32 : i32
    %r0 = arith.select %same, %c0, %c1 : i64
    %r = arith.select %dok, %r0, %c2 : i64
    return %r, %nexc : i64, i64
  }
  // True when position p is among the nexc exception positions.
  func.func private @is_exc(%work: !llvm.ptr, %nexc: i64, %p: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k32 = arith.constant 32768 : i64
    %xpos = llvm.getelementptr %work[%k32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %f = arith.constant false
    %r = scf.for %j = %c0 to %nexc step %c1 iter_args(%hit = %f) -> (i1) : i64 {
      %q = llvm.getelementptr %xpos[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v = llvm.load %q : !llvm.ptr -> i16
      %v64 = arith.extui %v : i16 to i64
      %eq = arith.cmpi eq, %v64, %p : i64
      %h = arith.ori %hit, %eq : i1
      scf.yield %h : i1
    }
    return %r : i1
  }

  func.func @test_alpf_roundtrip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c20 = arith.constant 20 : i64
    %c37 = arith.constant 37 : i64
    %c64 = arith.constant 64 : i64
    %c1024 = arith.constant 1024 : i64
    %c8k = arith.constant 8192 : i64
    %wsz = arith.constant 34816 : i64
    %src = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %work = llvm.call @alloc(%wsz) : (i64) -> !llvm.ptr
    %seed = arith.constant 7046029254386353131 : i64
    %hundred = arith.constant 100.0 : f64
    // Two-decimal values in [-5000, 5000).
    %x1 = scf.for %i = %c0 to %c1024 step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %y = func.call @xs(%x) : (i64) -> i64
      %m = arith.constant 1000000 : i64
      %h = arith.constant 500000 : i64
      %r0 = arith.remui %y, %m : i64
      %r = arith.subi %r0, %h : i64
      %rf = arith.sitofp %r : i64 to f64
      %v = arith.divf %rf, %hundred : f64
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %v, %p : f64, !llvm.ptr
      scf.yield %y : i64
    }
    %r1:2 = func.call @rt(%src, %c1024, %work) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %ok1 = arith.cmpi eq, %r1#0, %c0 : i64
    %a1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %few = arith.cmpi ule, %r1#1, %c64 : i64
    %a2 = llvm.call @t_expect(%a1, %few, %c2) : (i64, i1, i64) -> i64
    // Mixed precisions: k / 10^(i mod 7).
    %x2 = scf.for %i = %c0 to %c1024 step %c1 iter_args(%x = %x1) -> (i64) : i64 {
      %y = func.call @xs(%x) : (i64) -> i64
      %m = arith.constant 100000000 : i64
      %r = arith.remui %y, %m : i64
      %rf = arith.sitofp %r : i64 to f64
      %e = arith.remui %i, %c7 : i64
      %ten = arith.constant 10.0 : f64
      %one = arith.constant 1.0 : f64
      %d = scf.for %j = %c0 to %e step %c1 iter_args(%a = %one) -> (f64) : i64 {
        %am = arith.mulf %a, %ten : f64
        scf.yield %am : f64
      }
      %v = arith.divf %rf, %d : f64
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %v, %p : f64, !llvm.ptr
      scf.yield %y : i64
    }
    %r2:2 = func.call @rt(%src, %c1024, %work) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %ok2 = arith.cmpi eq, %r2#0, %c0 : i64
    %a3 = llvm.call @t_expect(%a2, %ok2, %c3) : (i64, i1, i64) -> i64
    // A partial block.
    %r3:2 = func.call @rt(%src, %c37, %work) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %ok3 = arith.cmpi eq, %r3#0, %c0 : i64
    %a4 = llvm.call @t_expect(%a3, %ok3, %c4) : (i64, i1, i64) -> i64
    // Random bit patterns (mostly exceptions).
    %x3 = scf.for %i = %c0 to %c1024 step %c1 iter_args(%x = %x2) -> (i64) : i64 {
      %y = func.call @xs(%x) : (i64) -> i64
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %y, %p : i64, !llvm.ptr
      scf.yield %y : i64
    }
    %r4:2 = func.call @rt(%src, %c1024, %work) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %ok4 = arith.cmpi eq, %r4#0, %c0 : i64
    %a5 = llvm.call @t_expect(%a4, %ok4, %c5) : (i64, i1, i64) -> i64
    // Specials: bit-exact, the first nine but +0.0 are exceptions.
    %sp = llvm.mlir.addressof @specials : !llvm.ptr
    %c160 = arith.constant 160 : i64
    %mcp = llvm.call @memcpy(%src, %sp, %c160) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r5:2 = func.call @rt(%src, %c20, %work) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %ok5 = arith.cmpi eq, %r5#0, %c0 : i64
    %a6 = llvm.call @t_expect(%a5, %ok5, %c6) : (i64, i1, i64) -> i64
    %t = arith.constant true
    %exc = scf.for %p = %c0 to %c9 step %c1 iter_args(%all = %t) -> (i1) : i64 {
      %is1 = arith.cmpi eq, %p, %c1 : i64
      %e = func.call @is_exc(%work, %r5#1, %p) : (!llvm.ptr, i64, i64) -> i1
      %ok = arith.ori %is1, %e : i1
      %a = arith.andi %all, %ok : i1
      scf.yield %a : i1
    }
    %a7 = llvm.call @t_expect(%a6, %exc, %c7) : (i64, i1, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%work) : (!llvm.ptr) -> ()
    return %a7 : i64
  }
}
