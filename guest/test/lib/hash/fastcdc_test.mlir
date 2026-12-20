// FastCDC tests.  Buffers come from the 64-bit LCG s = s * 6364136223846793005
// + 1442695040888963407 (Knuth MMIX), one byte = s >> 56 per step; A is
// 256 KiB from seed 1, P is 1000 bytes from seed 2.  Chunking uses
// min 2048, normal 8192, max 65536 throughout.
//
// test_fastcdc_shift: boundaries are content-defined: chunking P ++ A and
//   shifting its boundaries back by 1000 shares >= 80% of A's boundaries.
// test_fastcdc_bounds: every chunk of A and of P ++ A except the last lies
//   in [min, max]; inputs of at most min bytes are one chunk.
// test_fastcdc_kat: regression vector: A's 31 boundary offsets, computed
//   once by an independent Python model of guest/lib/hash/fastcdc.mlir
//   hashing one byte at a time (Gear = splitmix64(i), masks spread over
//   bits 63..16, cut after the matching byte), so it also pins the
//   two-bytes-per-step loop to the byte-at-a-time definition.
module {
  llvm.func @fastcdc_cut(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @fc_kat(dense<[9283, 17841, 26078, 39533, 48420, 60017, 62240, 73927, 82723, 91579, 102673, 116983, 125880, 136976, 145923, 150631, 156537, 160495, 166888, 169129, 179624, 188648, 198009, 207774, 216990, 226545, 230839, 234751, 245124, 253351, 262144]> : tensor<31xi64>) {addr_space = 0 : i32} : !llvm.array<31 x i64>

  func.func private @fc_gen(%buf: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %m = arith.muli %s, %mul : i64
      %s1 = arith.addi %m, %inc : i64
      %hi = arith.shrui %s1, %c56 : i64
      %b = arith.trunci %hi : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
      scf.yield %s1 : i64
    }
    return
  }

  // Chunks buf[0, n) and stores each chunk's end offset into out; returns
  // (boundary count, 0 when every chunk but the last is in [min, max]).
  func.func private @fc_bounds(%buf: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %min = arith.constant 2048 : i64
    %nrm = arith.constant 8192 : i64
    %max = arith.constant 65536 : i64
    %r:3 = scf.while (%off = %c0, %cnt = %c0, %bad = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %off, %n : i64
      scf.condition(%more) %off, %cnt, %bad : i64, i64, i64
    } do {
    ^bb0(%o: i64, %k: i64, %b: i64):
      %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rem = arith.subi %n, %o : i64
      %len = llvm.call @fastcdc_cut(%p, %rem, %min, %nrm, %max) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %end = arith.addi %o, %len : i64
      %op = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %end, %op : i64, !llvm.ptr
      %last = arith.cmpi eq, %end, %n : i64
      %lo = arith.cmpi uge, %len, %min : i64
      %hi = arith.cmpi ule, %len, %max : i64
      %pos = arith.cmpi ugt, %len, %c0 : i64
      %in = arith.andi %lo, %hi : i1
      %ok0 = arith.ori %in, %last : i1
      %ok = arith.andi %ok0, %pos : i1
      %b1 = arith.addi %b, %c1 : i64
      %nb = arith.select %ok, %b, %b1 : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %end, %k1, %nb : i64, i64, i64
    }
    return %r#1, %r#2 : i64, i64
  }

  // Builds A (at a + 1000) and P (at a); returns the 1000 + 256 KiB block.
  func.func private @fc_input() -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c1000 = arith.constant 1000 : i64
    %na = arith.constant 262144 : i64
    %tot = arith.constant 263144 : i64
    %buf = llvm.call @alloc(%tot) : (i64) -> !llvm.ptr
    func.call @fc_gen(%buf, %c1000, %c2) : (!llvm.ptr, i64, i64) -> ()
    %a = llvm.getelementptr %buf[1000] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @fc_gen(%a, %na, %c1) : (!llvm.ptr, i64, i64) -> ()
    return %buf : !llvm.ptr
  }

  func.func @test_fastcdc_shift() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c1000 = arith.constant 1000 : i64
    %c8k = arith.constant 8192 : i64
    %na = arith.constant 262144 : i64
    %tot = arith.constant 263144 : i64
    %buf = func.call @fc_input() : () -> !llvm.ptr
    %a = llvm.getelementptr %buf[1000] : (!llvm.ptr) -> !llvm.ptr, i8
    %ba = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %bb = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %ra:2 = func.call @fc_bounds(%a, %na, %ba) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %rb:2 = func.call @fc_bounds(%buf, %tot, %bb) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    // Merge the two ascending lists, B's shifted back by 1000.
    %m:3 = scf.while (%i = %c0, %j = %c0, %sh = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %mi = arith.cmpi ult, %i, %ra#0 : i64
      %mj = arith.cmpi ult, %j, %rb#0 : i64
      %go = arith.andi %mi, %mj : i1
      scf.condition(%go) %i, %j, %sh : i64, i64, i64
    } do {
    ^bb0(%ii: i64, %jj: i64, %s: i64):
      %pa = llvm.getelementptr %ba[%ii] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %va = llvm.load %pa : !llvm.ptr -> i64
      %pb = llvm.getelementptr %bb[%jj] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %vb0 = llvm.load %pb : !llvm.ptr -> i64
      %vb = arith.subi %vb0, %c1000 : i64
      %eq = arith.cmpi eq, %va, %vb : i64
      %lt = arith.cmpi slt, %va, %vb : i64
      %le = arith.cmpi sle, %va, %vb : i64
      %ge = arith.cmpi sge, %va, %vb : i64
      %i1 = arith.addi %ii, %c1 : i64
      %j1 = arith.addi %jj, %c1 : i64
      %s1 = arith.addi %s, %c1 : i64
      %ni = arith.select %le, %i1, %ii : i64
      %nj = arith.select %ge, %j1, %jj : i64
      %ns = arith.select %eq, %s1, %s : i64
      scf.yield %ni, %nj, %ns : i64, i64, i64
    }
    %s5 = arith.muli %m#2, %c5 : i64
    %n4 = arith.muli %ra#0, %c4 : i64
    %enough = arith.cmpi uge, %s5, %n4 : i64
    %many = arith.cmpi ugt, %ra#0, %c4 : i64
    %r1 = func.call @t_expect(%c0, %many, %c1) : (i64, i1, i64) -> i64
    %c2 = arith.constant 2 : i64
    %r2 = func.call @t_expect(%r1, %enough, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%ba) : (!llvm.ptr) -> ()
    llvm.call @free(%bb) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r2 : i64
  }

  func.func @test_fastcdc_bounds() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c100 = arith.constant 100 : i64
    %min = arith.constant 2048 : i64
    %nrm = arith.constant 8192 : i64
    %max = arith.constant 65536 : i64
    %c8k = arith.constant 8192 : i64
    %na = arith.constant 262144 : i64
    %tot = arith.constant 263144 : i64
    %buf = func.call @fc_input() : () -> !llvm.ptr
    %a = llvm.getelementptr %buf[1000] : (!llvm.ptr) -> !llvm.ptr, i8
    %bo = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %ra:2 = func.call @fc_bounds(%a, %na, %bo) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %r1 = func.call @t_expect_eq(%c0, %ra#1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %rb:2 = func.call @fc_bounds(%buf, %tot, %bo) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %r2 = func.call @t_expect_eq(%r1, %rb#1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %l1 = llvm.call @fastcdc_cut(%a, %min, %min, %nrm, %max) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %l1, %min, %c3) : (i64, i64, i64, i64) -> i64
    %l2 = llvm.call @fastcdc_cut(%a, %c100, %min, %nrm, %max) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r4 = func.call @t_expect_eq(%r3, %l2, %c100, %c4) : (i64, i64, i64, i64) -> i64
    // A cut never exceeds max even when no cut point is found before it.
    %l3 = llvm.call @fastcdc_cut(%a, %na, %min, %nrm, %c8k) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %okm = arith.cmpi ule, %l3, %c8k : i64
    %r5 = func.call @t_expect(%r4, %okm, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%bo) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r5 : i64
  }

  func.func @test_fastcdc_kat() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c31 = arith.constant 31 : i64
    %c100 = arith.constant 100 : i64
    %c8k = arith.constant 8192 : i64
    %na = arith.constant 262144 : i64
    %buf = func.call @fc_input() : () -> !llvm.ptr
    %a = llvm.getelementptr %buf[1000] : (!llvm.ptr) -> !llvm.ptr, i8
    %bo = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %ra:2 = func.call @fc_bounds(%a, %na, %bo) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %r1 = func.call @t_expect_eq(%c0, %ra#0, %c31, %c1) : (i64, i64, i64, i64) -> i64
    %kat = llvm.mlir.addressof @fc_kat : !llvm.ptr
    %n = arith.minui %ra#0, %c31 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %r1) -> (i64) : i64 {
      %gp = llvm.getelementptr %bo[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %g = llvm.load %gp : !llvm.ptr -> i64
      %wp = llvm.getelementptr %kat[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %wp : !llvm.ptr -> i64
      %code = arith.addi %c100, %i : i64
      %a2 = func.call @t_expect_eq(%acc, %g, %w, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a2 : i64
    }
    llvm.call @free(%bo) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
