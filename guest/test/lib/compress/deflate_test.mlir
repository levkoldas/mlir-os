// DEFLATE codec tests (guest/lib/compress/deflate.mlir).
//
// Host vectors: raw DEFLATE streams of @sample produced by CPython's zlib
// module (zlib-ng 1.3.1 compat, compressobj(level, DEFLATED, -15)) at levels 0 (stored),
// 1, 6 and 9.  Malformed streams are hand-assembled per RFC 1951 and were
// checked to be rejected by zlib with the matching reason: @badhuff
// (over-subscribed code-length code, "invalid code lengths set"), @toofar
// (fixed block: 'a', then length 3 distance 2, "invalid distance too far
// back"), @badtype (BTYPE 11, "invalid block type"), @storedbad (LEN/NLEN not
// complements, "invalid stored block lengths"); @trunc is the level-6 stream
// cut in half.  @ababa is the same fixed block as @toofar with 'a','b' before
// the match and must decode to "ababa".
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @inflate_stream(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @sample("DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. ")
  llvm.mlir.global internal constant @raw0("\01\08\01\F7\FEDEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. ")
  llvm.mlir.global internal constant @raw1("rqu\03\CC\C71\C4U\A1$\B5\B8D\A1,5\B9$\BF\C8J\A1$#U\A1\B0439[!\A9(\BF<O!-\BFB!\AB4\B7\A0X!\BF,\B5\08,\9D\93XU\A9\90\92\9F\AE\A70<L\00\00")
  llvm.mlir.global internal constant @raw6("squ\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\B8\0C\0B\13\00")
  llvm.mlir.global internal constant @raw9("squ\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\B8\0C\0B\13\00")
  llvm.mlir.global internal constant @badhuff("\05\E0\93$I\92$I\92\00\00\00")
  llvm.mlir.global internal constant @toofar("K\04B\00")
  llvm.mlir.global internal constant @ababa_z("KL\02B\00")
  llvm.mlir.global internal constant @ababa("ababa")
  llvm.mlir.global internal constant @badtype("\07")
  llvm.mlir.global internal constant @storedbad("\01\05\00\00\00abcde")
  llvm.mlir.global internal constant @trunc("squ\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA")

  // Decodes src[0, n) with inflate into a buffer of cap bytes; 0 when the
  // result is want[0, wn), else code.
  func.func private @decode_is(%src: !llvm.ptr, %n: i64, %cap: i64, %want: !llvm.ptr, %wn: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1a = arith.addi %cap, %c1 : i64
    %out = llvm.call @alloc(%c1a) : (i64) -> !llvm.ptr
    %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @inflate_stream(%out, %cap, %src, %n, %used, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %len = arith.cmpi eq, %k, %wn : i64
    %r = scf.if %len -> (i64) {
      %eq = func.call @t_memeq(%out, %want, %wn) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %v = arith.select %eq, %c0, %code : i64
      scf.yield %v : i64
    } else {
      scf.yield %code : i64
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Decodes src[0, n) with inflate (cap bytes of output); 0 when it fails
  // with exactly err, else code.
  func.func private @decode_err(%src: !llvm.ptr, %n: i64, %cap: i64, %err: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1a = arith.addi %cap, %c1 : i64
    %out = llvm.call @alloc(%c1a) : (i64) -> !llvm.ptr
    %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @inflate_stream(%out, %cap, %src, %n, %used, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %k, %err : i64
    %r = arith.select %ok, %c0, %code : i64
    return %r : i64
  }
  // Streams produced by the host zlib inflate to the original.
  func.func @test_deflate_host_streams() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %s0 = llvm.mlir.addressof @raw0 : !llvm.ptr
    %w0 = llvm.mlir.addressof @sample : !llvm.ptr
    %n0 = arith.constant 269 : i64
    %cap0 = arith.constant 264 : i64
    %wl0 = arith.constant 264 : i64
    %k0 = arith.constant 1 : i64
    %r0 = func.call @decode_is(%s0, %n0, %cap0, %w0, %wl0, %k0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %r0, %acc0 : i64
    %acc1 = func.call @t_expect(%acc0, %ok0, %r0) : (i64, i1, i64) -> i64
    %s1 = llvm.mlir.addressof @raw1 : !llvm.ptr
    %w1 = llvm.mlir.addressof @sample : !llvm.ptr
    %n1 = arith.constant 69 : i64
    %cap1 = arith.constant 264 : i64
    %wl1 = arith.constant 264 : i64
    %k1 = arith.constant 2 : i64
    %r1 = func.call @decode_is(%s1, %n1, %cap1, %w1, %wl1, %k1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %acc0 : i64
    %acc2 = func.call @t_expect(%acc1, %ok1, %r1) : (i64, i1, i64) -> i64
    %s2 = llvm.mlir.addressof @raw6 : !llvm.ptr
    %w2 = llvm.mlir.addressof @sample : !llvm.ptr
    %n2 = arith.constant 68 : i64
    %cap2 = arith.constant 264 : i64
    %wl2 = arith.constant 264 : i64
    %k2 = arith.constant 3 : i64
    %r2 = func.call @decode_is(%s2, %n2, %cap2, %w2, %wl2, %k2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %r2, %acc0 : i64
    %acc3 = func.call @t_expect(%acc2, %ok2, %r2) : (i64, i1, i64) -> i64
    %s3 = llvm.mlir.addressof @raw9 : !llvm.ptr
    %w3 = llvm.mlir.addressof @sample : !llvm.ptr
    %n3 = arith.constant 68 : i64
    %cap3 = arith.constant 264 : i64
    %wl3 = arith.constant 264 : i64
    %k3 = arith.constant 4 : i64
    %r3 = func.call @decode_is(%s3, %n3, %cap3, %w3, %wl3, %k3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %r3, %acc0 : i64
    %acc4 = func.call @t_expect(%acc3, %ok3, %r3) : (i64, i1, i64) -> i64
    %s4 = llvm.mlir.addressof @ababa_z : !llvm.ptr
    %w4 = llvm.mlir.addressof @ababa : !llvm.ptr
    %n4 = arith.constant 5 : i64
    %cap4 = arith.constant 5 : i64
    %wl4 = arith.constant 5 : i64
    %k4 = arith.constant 5 : i64
    %r4 = func.call @decode_is(%s4, %n4, %cap4, %w4, %wl4, %k4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok4 = arith.cmpi eq, %r4, %acc0 : i64
    %acc5 = func.call @t_expect(%acc4, %ok4, %r4) : (i64, i1, i64) -> i64
    return %acc5 : i64
  }

  // Malformed or oversized input fails with the documented error.
  func.func @test_deflate_reject() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %s0 = llvm.mlir.addressof @badhuff : !llvm.ptr
    %n0 = arith.constant 12 : i64
    %cap0 = arith.constant 64 : i64
    %e0 = arith.constant -4 : i64
    %k0 = arith.constant 1 : i64
    %r0 = func.call @decode_err(%s0, %n0, %cap0, %e0, %k0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %r0, %acc0 : i64
    %acc1 = func.call @t_expect(%acc0, %ok0, %r0) : (i64, i1, i64) -> i64
    %s1 = llvm.mlir.addressof @toofar : !llvm.ptr
    %n1 = arith.constant 4 : i64
    %cap1 = arith.constant 64 : i64
    %e1 = arith.constant -6 : i64
    %k1 = arith.constant 2 : i64
    %r1 = func.call @decode_err(%s1, %n1, %cap1, %e1, %k1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %acc0 : i64
    %acc2 = func.call @t_expect(%acc1, %ok1, %r1) : (i64, i1, i64) -> i64
    %s2 = llvm.mlir.addressof @badtype : !llvm.ptr
    %n2 = arith.constant 1 : i64
    %cap2 = arith.constant 64 : i64
    %e2 = arith.constant -3 : i64
    %k2 = arith.constant 3 : i64
    %r2 = func.call @decode_err(%s2, %n2, %cap2, %e2, %k2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %r2, %acc0 : i64
    %acc3 = func.call @t_expect(%acc2, %ok2, %r2) : (i64, i1, i64) -> i64
    %s3 = llvm.mlir.addressof @storedbad : !llvm.ptr
    %n3 = arith.constant 10 : i64
    %cap3 = arith.constant 64 : i64
    %e3 = arith.constant -3 : i64
    %k3 = arith.constant 4 : i64
    %r3 = func.call @decode_err(%s3, %n3, %cap3, %e3, %k3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %r3, %acc0 : i64
    %acc4 = func.call @t_expect(%acc3, %ok3, %r3) : (i64, i1, i64) -> i64
    %s4 = llvm.mlir.addressof @trunc : !llvm.ptr
    %n4 = arith.constant 34 : i64
    %cap4 = arith.constant 264 : i64
    %e4 = arith.constant -2 : i64
    %k4 = arith.constant 5 : i64
    %r4 = func.call @decode_err(%s4, %n4, %cap4, %e4, %k4) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok4 = arith.cmpi eq, %r4, %acc0 : i64
    %acc5 = func.call @t_expect(%acc4, %ok4, %r4) : (i64, i1, i64) -> i64
    %s5 = llvm.mlir.addressof @raw6 : !llvm.ptr
    %n5 = arith.constant 68 : i64
    %cap5 = arith.constant 263 : i64
    %e5 = arith.constant -1 : i64
    %k5 = arith.constant 6 : i64
    %r5 = func.call @decode_err(%s5, %n5, %cap5, %e5, %k5) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok5 = arith.cmpi eq, %r5, %acc0 : i64
    %acc6 = func.call @t_expect(%acc5, %ok5, %r5) : (i64, i1, i64) -> i64
    return %acc6 : i64
  }

}
