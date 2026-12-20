// The instruction paths of crc32_seq (PCLMULQDQ folding) and crc32c_seq
// (three interleaved CRC32 streams over 3 x 8 KiB and 3 x 256-byte blocks,
// one stream for the rest) against slicing-by-8 over the same polynomial's
// r0-gen tables, the reference the known-answer tests pin.
//
// test_crc_paths: every length 0..1600 at byte offsets 0..3 of a buffer of
//   mix64 bytes, and the lengths around the block boundaries (767, 768,
//   769, 24575, 24576, 24577, 24576 + 768 +- 1, 2 x 24576 + 3 x 768 + 5,
//   77777, 131072), each from a seed that varies with the length; returns
//   0, or 2 n + 1 (crc32) / 2 n + 2 (crc32c) for the first failing length n.
module {
  func.func private @crc32_seq(i32, !llvm.ptr, i64) -> i32
  func.func private @crc32c_seq(i32, !llvm.ptr, i64) -> i32
  func.func private @crc32_slice8(!llvm.ptr, i32, !llvm.ptr, i64) -> i32
  func.func private @mix64(i64) -> i64
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  llvm.mlir.global external constant @CRC32C_T() {addr_space = 0 : i32} : !llvm.array<2048 x i32>
  llvm.mlir.global external constant @CRC32_IEEE_T() {addr_space = 0 : i32} : !llvm.array<2048 x i32>
  llvm.mlir.global internal constant @big(dense<[767, 768, 769, 24575, 24576, 24577, 25343, 25344, 25345, 51461, 77777, 131072]> : tensor<12xi64>) {addr_space = 0 : i32} : !llvm.array<12 x i64>

  // 0 when both CRCs of p[0, n) from seed agree with the tables, else
  // 2 n + 1 (crc32) or 2 n + 2 (crc32c).
  func.func private @check(%p: !llvm.ptr, %n: i64, %seed: i32) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ones = arith.constant -1 : i32
    %ti = llvm.mlir.addressof @CRC32_IEEE_T : !llvm.ptr
    %tc = llvm.mlir.addressof @CRC32C_T : !llvm.ptr
    %inv = arith.xori %seed, %ones : i32
    %ri = func.call @crc32_slice8(%ti, %inv, %p, %n) : (!llvm.ptr, i32, !llvm.ptr, i64) -> i32
    %wi = arith.xori %ri, %ones : i32
    %rc = func.call @crc32_slice8(%tc, %inv, %p, %n) : (!llvm.ptr, i32, !llvm.ptr, i64) -> i32
    %wc = arith.xori %rc, %ones : i32
    %gi = func.call @crc32_seq(%seed, %p, %n) : (i32, !llvm.ptr, i64) -> i32
    %gc = func.call @crc32c_seq(%seed, %p, %n) : (i32, !llvm.ptr, i64) -> i32
    %oki = arith.cmpi eq, %gi, %wi : i32
    %okc = arith.cmpi eq, %gc, %wc : i32
    %n2 = arith.muli %n, %c2 : i64
    %ei = arith.addi %n2, %c1 : i64
    %ec = arith.addi %n2, %c2 : i64
    %e1 = arith.select %okc, %c0, %ec : i64
    %e = arith.select %oki, %e1, %ei : i64
    return %e : i64
  }

  func.func @test_crc_paths() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c1601 = arith.constant 1601 : i64
    %blen = arith.constant 131076 : i64
    %buf = func.call @alloc(%blen) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %blen step %c1 : i64 {
      %h = func.call @mix64(%i) : (i64) -> i64
      %b = arith.trunci %h : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %small = scf.for %n = %c0 to %c1601 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %a2 = scf.for %o = %c0 to %c4 step %c1 iter_args(%a = %acc) -> (i64) : i64 {
        %q = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %no = arith.addi %n, %o : i64
        %sx = func.call @mix64(%no) : (i64) -> i64
        %seed = arith.trunci %sx : i64 to i32
        %e = func.call @check(%q, %n, %seed) : (!llvm.ptr, i64, i32) -> i64
        %none = arith.cmpi eq, %a, %c0 : i64
        %a1 = arith.select %none, %e, %a : i64
        scf.yield %a1 : i64
      }
      scf.yield %a2 : i64
    }
    %g = llvm.mlir.addressof @big : !llvm.ptr
    %all = scf.for %k = %c0 to %c12 step %c1 iter_args(%acc = %small) -> (i64) : i64 {
      %lp = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %lp : !llvm.ptr -> i64
      %q = llvm.getelementptr %buf[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sx = func.call @mix64(%n) : (i64) -> i64
      %seed = arith.trunci %sx : i64 to i32
      %e = func.call @check(%q, %n, %seed) : (!llvm.ptr, i64, i32) -> i64
      %none = arith.cmpi eq, %acc, %c0 : i64
      %a1 = arith.select %none, %e, %acc : i64
      scf.yield %a1 : i64
    }
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %all : i64
  }
}
