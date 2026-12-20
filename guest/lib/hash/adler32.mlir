// Adler-32 (RFC 1950 section 8.2): a = 1 + sum of bytes, b = sum of the
// running a values, both mod 65521; result b << 16 | a.
//
//   adler32(adler, data, len) -> adler   zlib convention: start with 1,
//                                        pass a previous result to continue
//   adler32_combine(a1, a2, len2) -> the Adler-32 of A then B from a1 of A,
//       a2 of B and B's length (zlib's adler32_combine: a = a1 + a2 - 1,
//       b = b1 + b2 + len2 (a1 - 1), mod 65521), so independently summed
//       pieces combine in O(1)
//
// Sums are reduced once per 5552 bytes (zlib NMAX: the largest n with
// 255 n (n + 1) / 2 + (n + 1)(65520) < 2^32), 16 bytes per vector step
// (adler_run; test_codec_seq_bench, cache-resident, one CPU of a loaded
// host: bytewise 2.0 GB/s, vector 8.3 GB/s).  Inputs of at least @ADLER_PAR_MIN
// bytes are cut into @CHK_PIECE-byte pieces summed from 1 in parallel
// (work.parallel_for, one piece per iteration) and folded left to right
// into the incoming value with adler32_combine (which holds for any
// starting state, not only 1: both sums are affine in it); smaller inputs,
// and callers that may not block, run the serial kernel alone, which is
// also each piece's kernel.
//
// Measured (test_checksum_par_bench, serial = the same pieces one after
// another, method in guest/layout/libpar.mlir; speedup = serial / parallel
// time by input size): 64K 1.02, 128K 1.06, 256K 1.02, 512K 0.94, 1M 0.86, 2M
// 0.34, 4M 0.99, 8M 0.96, 16M 4.28. Crossover, the cutoff: 64 KiB
// (@ADLER_PAR_MIN).
// Work O(n), span O(n / P + n / @CHK_PIECE); space O(n / @CHK_PIECE) on
// the parallel path, O(1) otherwise.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_may_block() -> i1

  // Sixteen bytes per step (the vector formulation of zlib-ng's and
  // Chromium's adler32_simd): per chunk of at most NMAX bytes, lane i of A
  // sums the bytes at i mod 16, B the bytes weighted 16 - i, and P adds up
  // A before each block, so the chunk's b grows by 16 nb a0 + 16 sum(P) +
  // sum(B) and a by sum(A); the lanes stay below 2^24 (P <= 347^2 / 2 255).
  // The last < 16 bytes of the input go one at a time.
  func.func private @adler_run(%adler: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %m16 = arith.constant -16 : i64
    %nmax = arith.constant 5552 : i64
    %mod = arith.constant 65521 : i64
    %lo = arith.constant 65535 : i64
    %zv = arith.constant dense<0> : vector<16xi32>
    %wv = arith.constant dense<[16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]> : vector<16xi32>
    %a64 = arith.extui %adler : i32 to i64
    %a0 = arith.andi %a64, %lo : i64
    %b0 = arith.shrui %a64, %c16 : i64
    %nv = arith.andi %n, %m16 : i64
    // Whole 16-byte blocks, NMAX bytes (347 blocks) per reduction.
    %vr:3 = scf.while (%off = %c0, %a = %a0, %b = %b0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %off, %nv : i64
      scf.condition(%more) %off, %a, %b : i64, i64, i64
    } do {
    ^bb0(%off: i64, %a: i64, %b: i64):
      %e0 = arith.addi %off, %nmax : i64
      %e1 = arith.andi %e0, %m16 : i64
      %end = arith.minui %e1, %nv : i64
      %acc:3 = scf.for %i = %off to %end step %c16 iter_args(%va = %zv, %vb = %zv, %vp = %zv)
          -> (vector<16xi32>, vector<16xi32>, vector<16xi32>) : i64 {
        %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v8 = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> vector<16xi8>
        %w = arith.extui %v8 : vector<16xi8> to vector<16xi32>
        %vp1 = arith.addi %vp, %va : vector<16xi32>
        %va1 = arith.addi %va, %w : vector<16xi32>
        %ww = arith.muli %w, %wv : vector<16xi32>
        %vb1 = arith.addi %vb, %ww : vector<16xi32>
        scf.yield %va1, %vb1, %vp1 : vector<16xi32>, vector<16xi32>, vector<16xi32>
      }
      %sa = vector.reduction <add>, %acc#0 : vector<16xi32> into i32
      %sb = vector.reduction <add>, %acc#1 : vector<16xi32> into i32
      %sp = vector.reduction <add>, %acc#2 : vector<16xi32> into i32
      %sa64 = arith.extui %sa : i32 to i64
      %sb64 = arith.extui %sb : i32 to i64
      %sp64 = arith.extui %sp : i32 to i64
      %len = arith.subi %end, %off : i64
      %t0 = arith.muli %len, %a : i64
      %t1 = arith.shli %sp64, %c4 : i64
      %t2 = arith.addi %t0, %t1 : i64
      %t3 = arith.addi %t2, %sb64 : i64
      %b1 = arith.addi %b, %t3 : i64
      %a1 = arith.addi %a, %sa64 : i64
      %am = arith.remui %a1, %mod : i64
      %bm = arith.remui %b1, %mod : i64
      scf.yield %end, %am, %bm : i64, i64, i64
    }
    %s:2 = scf.for %i = %nv to %n step %c1 iter_args(%x = %vr#1, %y = %vr#2) -> (i64, i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %vz = arith.extui %v : i8 to i64
      %x1 = arith.addi %x, %vz : i64
      %y1 = arith.addi %y, %x1 : i64
      scf.yield %x1, %y1 : i64, i64
    }
    %am = arith.remui %s#0, %mod : i64
    %bm = arith.remui %s#1, %mod : i64
    %bs = arith.shli %bm, %c16 : i64
    %res = arith.ori %bs, %am : i64
    %t = arith.trunci %res : i64 to i32
    return %t : i32
  }

  // adler continued over [p, p + n) from the parallel pieces; ok false
  // when the per-piece array could not be allocated (nothing computed).
  func.func private @adler_par(%adler: i32, %p: !llvm.ptr, %n: i64) -> (i32, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %one = arith.constant 1 : i32
    %piece = layout.constant @CHK_PIECE
    %np0 = arith.addi %n, %piece : i64
    %np1 = arith.subi %np0, %c1 : i64
    %np = arith.divui %np1, %piece : i64
    %bytes = arith.muli %np, %c4 : i64
    %sums = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %sums, %null : !llvm.ptr
    %r = scf.if %ok -> (i32) {
      work.parallel_for %c0 to %np grain %c1 {
      ^bb0(%i: i64):
        %lo = arith.muli %i, %piece : i64
        %hi0 = arith.addi %lo, %piece : i64
        %hi = arith.minui %hi0, %n : i64
        %len = arith.subi %hi, %lo : i64
        %q = llvm.getelementptr %p[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s = func.call @adler_run(%one, %q, %len) : (i32, !llvm.ptr, i64) -> i32
        %sp = llvm.getelementptr %sums[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %s, %sp : i32, !llvm.ptr
        work.parallel_yield
      }
      %t = scf.for %i = %c0 to %np step %c1 iter_args(%acc = %adler) -> (i32) : i64 {
        %lo = arith.muli %i, %piece : i64
        %hi0 = arith.addi %lo, %piece : i64
        %hi = arith.minui %hi0, %n : i64
        %len = arith.subi %hi, %lo : i64
        %sp = llvm.getelementptr %sums[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %s = llvm.load %sp : !llvm.ptr -> i32
        %c = func.call @adler32_combine(%acc, %s, %len) : (i32, i32, i64) -> i32
        scf.yield %c : i32
      }
      llvm.call @free(%sums) : (!llvm.ptr) -> ()
      scf.yield %t : i32
    } else {
      scf.yield %adler : i32
    }
    return %r, %ok : i32, i1
  }

  func.func @adler32(%adler: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %min = layout.constant @ADLER_PAR_MIN
    %big = arith.cmpi uge, %n, %min : i64
    %par = scf.if %big -> (i1) {
      %m = llvm.call @sched_may_block() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %pr:2 = scf.if %par -> (i32, i1) {
      %x:2 = func.call @adler_par(%adler, %p, %n) : (i32, !llvm.ptr, i64) -> (i32, i1)
      scf.yield %x#0, %x#1 : i32, i1
    } else {
      %f = arith.constant false
      scf.yield %adler, %f : i32, i1
    }
    %r = scf.if %pr#1 -> (i32) {
      scf.yield %pr#0 : i32
    } else {
      %x = func.call @adler_run(%adler, %p, %n) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %x : i32
    }
    return %r : i32
  }

  func.func @adler32_combine(%a1: i32, %a2: i32, %len2: i64) -> i32 {
    %c16 = arith.constant 16 : i64
    %mod = arith.constant 65521 : i64
    %lo = arith.constant 65535 : i64
    %c1 = arith.constant 1 : i64
    %x1 = arith.extui %a1 : i32 to i64
    %x2 = arith.extui %a2 : i32 to i64
    %s1 = arith.andi %x1, %lo : i64
    %s2 = arith.andi %x2, %lo : i64
    %t1 = arith.shrui %x1, %c16 : i64
    %t2 = arith.shrui %x2, %c16 : i64
    %rem = arith.remui %len2, %mod : i64
    // a = s1 + s2 - 1 (mod 65521)
    %as0 = arith.addi %s1, %s2 : i64
    %as1 = arith.addi %as0, %mod : i64
    %as2 = arith.subi %as1, %c1 : i64
    %a = arith.remui %as2, %mod : i64
    // b = t1 + t2 + rem (s1 - 1) (mod 65521), kept positive
    %rs = arith.muli %rem, %s1 : i64
    %rsm = arith.remui %rs, %mod : i64
    %b0 = arith.addi %rsm, %t1 : i64
    %b1 = arith.addi %b0, %t2 : i64
    %b2 = arith.addi %b1, %mod : i64
    %b3 = arith.subi %b2, %rem : i64
    %b = arith.remui %b3, %mod : i64
    %bs = arith.shli %b, %c16 : i64
    %r = arith.ori %bs, %a : i64
    %t = arith.trunci %r : i64 to i32
    return %t : i32
  }
}
