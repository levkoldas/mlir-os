// Store extent codecs (guest/store/extent.mlir) and the data-dialect raw
// codec they use.
//
// test_extent_codecs: a compressible 64 KiB chunk is stored with every codec
// option (LZ4 levels 1 and 9, Zstandard levels 3 and 19) and decodes to the
// same bytes; random bytes fall back to raw; a raw extent whose stored
// length differs from its logical length is rejected with -EBADMSG.
// test_data_raw: `data.extent_encode/decode raw` copy when the data fits and
// return -1 without writing when it does not.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @extent_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @extent_decode(i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64

  // Fills n bytes: `random` = xorshift64 bytes, else a repeating sentence.
  func.func private @fill(%p: !llvm.ptr, %n: i64, %random: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c26 = arith.constant 26 : i64
    %c97 = arith.constant 97 : i64
    %seed = arith.constant 88172645463325252 : i64
    %end = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %a = arith.shli %x, %c13 : i64
      %x1 = arith.xori %x, %a : i64
      %b = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %b : i64
      %d = arith.shli %x2, %c17 : i64
      %x3 = arith.xori %x2, %d : i64
      %m = arith.remui %i, %c9 : i64
      %t = arith.muli %m, %c7 : i64
      %u = arith.remui %t, %c26 : i64
      %letter = arith.addi %u, %c97 : i64
      %v = arith.select %random, %x3, %letter : i64
      %byte = arith.trunci %v : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %byte, %q : i8, !llvm.ptr
      scf.yield %x3 : i64
    }
    return
  }

  // Encodes n bytes of src with option opt and decodes them back; returns 0
  // when the codec is `want` and the round trip is exact, else 1 + the
  // codec seen.
  func.func private @roundtrip(%src: !llvm.ptr, %n: i64, %opt: i64, %want: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %enc = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %cp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %stored = llvm.call @extent_encode(%src, %n, %opt, %enc, %cp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %codec = llvm.load %cp : !llvm.ptr -> i64
    %d = llvm.call @extent_decode(%codec, %enc, %stored, %dec, %n) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %cmp = llvm.call @memcmp(%dec, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %okc = arith.cmpi eq, %codec, %want : i64
    %okd = arith.cmpi eq, %d, %c0 : i64
    %oke = arith.cmpi eq, %cmp, %z32 : i32
    %a = arith.andi %okc, %okd : i1
    %ok = arith.andi %a, %oke : i1
    %bad = arith.addi %codec, %c1 : i64
    %r = arith.select %ok, %c0, %bad : i64
    return %r : i64
  }

  func.func @test_extent_codecs() -> i64 attributes {test.pure} {
    %n = arith.constant 65536 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %true = arith.constant true
    %text = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %rand = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    func.call @fill(%text, %n, %false) : (!llvm.ptr, i64, i1) -> ()
    func.call @fill(%rand, %n, %true) : (!llvm.ptr, i64, i1) -> ()
    %kl = layout.constant @COPT_LZ4
    %kh = layout.constant @COPT_LZ4HC
    %kz = layout.constant @COPT_ZSTD
    %kc = layout.constant @COPT_COLD
    %lz = func.call @roundtrip(%text, %n, %kl, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %hc = func.call @roundtrip(%text, %n, %kh, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %zs = func.call @roundtrip(%text, %n, %kz, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %cold = func.call @roundtrip(%text, %n, %kc, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %raw = func.call @roundtrip(%rand, %n, %kl, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    // Raw extent of n bytes claimed to hold n - 1 logical bytes.
    %nm1 = arith.subi %n, %c1 : i64
    %short = llvm.call @extent_decode(%c0, %rand, %n, %text, %nm1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%text) : (!llvm.ptr) -> ()
    llvm.call @free(%rand) : (!llvm.ptr) -> ()
    // Codes: 10 + x LZ4, 20 + x cold, 30 + x raw, 50 + x LZ4 level 9, 60 + x
    // Zstandard level 3 (x = 1 + codec seen), 40 short accepted.
    %ebad = arith.constant -74 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %okshort = arith.cmpi eq, %short, %ebad : i64
    %r6 = arith.select %okshort, %c0, %c40 : i64
    %okzs = arith.cmpi eq, %zs, %c0 : i64
    %ezs = arith.addi %c60, %zs : i64
    %r5 = arith.select %okzs, %r6, %ezs : i64
    %okhc = arith.cmpi eq, %hc, %c0 : i64
    %ehc = arith.addi %c50, %hc : i64
    %r4 = arith.select %okhc, %r5, %ehc : i64
    %okraw = arith.cmpi eq, %raw, %c0 : i64
    %eraw = arith.addi %c30, %raw : i64
    %r3 = arith.select %okraw, %r4, %eraw : i64
    %okcold = arith.cmpi eq, %cold, %c0 : i64
    %ecold = arith.addi %c20, %cold : i64
    %r2 = arith.select %okcold, %r3, %ecold : i64
    %oklz = arith.cmpi eq, %lz, %c0 : i64
    %elz = arith.addi %c10, %lz : i64
    %r1 = arith.select %oklz, %r2, %elz : i64
    return %r1 : i64
  }

  func.func @test_data_raw() -> i64 attributes {test.pure} {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c15 = arith.constant 15 : i64
    %src = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %dst = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %false = arith.constant false
    func.call @fill(%src, %c16, %false) : (!llvm.ptr, i64, i1) -> ()
    %fillb = arith.constant 90 : i8
    "llvm.intr.memset"(%dst, %fillb, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    // Does not fit: -1, nothing written.
    %e0 = data.extent_encode raw %dst, %c15, %src, %c16
    %b0 = llvm.load %dst : !llvm.ptr -> i8
    // Fits: the length, an exact copy; and back.
    %e1 = data.extent_encode raw %dst, %c16, %src, %c16
    %d0 = data.extent_decode raw %out, %c15, %dst, %c16
    %d1 = data.extent_decode raw %out, %c16, %dst, %c16
    %cmp = llvm.call @memcmp(%out, %src, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %m1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %o0 = arith.cmpi eq, %e0, %m1 : i64
    %o1 = arith.cmpi eq, %b0, %fillb : i8
    %o2 = arith.cmpi eq, %e1, %c16 : i64
    %o3 = arith.cmpi eq, %d0, %m1 : i64
    %o4 = arith.cmpi eq, %d1, %c16 : i64
    %o5 = arith.cmpi eq, %cmp, %z32 : i32
    %a = arith.andi %o0, %o1 : i1
    %b = arith.andi %o2, %o3 : i1
    %c = arith.andi %o4, %o5 : i1
    %ab = arith.andi %a, %b : i1
    %ok = arith.andi %ab, %c : i1
    %c0 = arith.constant 0 : i64
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }
}
