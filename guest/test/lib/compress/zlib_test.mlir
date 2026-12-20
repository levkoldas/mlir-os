// zlib container tests (guest/lib/compress/zlib.mlir).
//
// Host vectors: @sample compressed by CPython zlib.compress (zlib-ng 1.3.1
// compat) at levels 1, 6 and 9.  Corruptions: @badadler flips an Adler-32
// bit, @dict sets FDICT (header 0x78 0xBB, valid check bits), @method uses
// CM = 9, @trail appends a byte after the trailer, @short drops the last two
// trailer bytes.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @zlib_decode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @sample("DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. ")
  llvm.mlir.global internal constant @z1("x\01squ\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\0C\0F\13\00\D6\F5\5C\A5")
  llvm.mlir.global internal constant @z6("x\9Csqu\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\B8\0C\0B\13\00\D6\F5\5C\A5")
  llvm.mlir.global internal constant @z9("x\DAsqu\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\B8\0C\0B\13\00\D6\F5\5C\A5")
  llvm.mlir.global internal constant @badadler("x\9Csqu\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\B8\0C\0B\13\00\D6\F5\5C\A4")
  llvm.mlir.global internal constant @dict("x\BBsqu\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\B8\0C\0B\13\00\D6\F5\5C\A5")
  llvm.mlir.global internal constant @method("y\9Csqu\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\B8\0C\0B\13\00\D6\F5\5C\A5")
  llvm.mlir.global internal constant @trail("x\9Csqu\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\B8\0C\0B\13\00\D6\F5\5C\A5\00")
  llvm.mlir.global internal constant @short("x\9Csqu\F3q\0CqU(I-.Q(KM.\C9/\B2R(\C9HU(,\CDL\CEVH*\CA/\CFSH\CB\AFP\C8*\CD-(V\C8/K-\02K\E7$VU*\A4\E4\A7\EB)\B8\0C\0B\13\00\D6\F5")

  // Decodes src[0, n) with zlib_decode into a buffer of cap bytes; 0 when the
  // result is want[0, wn), else code.
  func.func private @decode_is(%src: !llvm.ptr, %n: i64, %cap: i64, %want: !llvm.ptr, %wn: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1a = arith.addi %cap, %c1 : i64
    %out = llvm.call @alloc(%c1a) : (i64) -> !llvm.ptr
    %znull = llvm.mlir.zero : !llvm.ptr
    %zzero = arith.constant 0 : i64
    %k = llvm.call @zlib_decode(%out, %cap, %src, %n, %znull, %zzero) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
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

  // Decodes src[0, n) with zlib_decode (cap bytes of output); 0 when it fails
  // with exactly err, else code.
  func.func private @decode_err(%src: !llvm.ptr, %n: i64, %cap: i64, %err: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1a = arith.addi %cap, %c1 : i64
    %out = llvm.call @alloc(%c1a) : (i64) -> !llvm.ptr
    %znull = llvm.mlir.zero : !llvm.ptr
    %zzero = arith.constant 0 : i64
    %k = llvm.call @zlib_decode(%out, %cap, %src, %n, %znull, %zzero) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %k, %err : i64
    %r = arith.select %ok, %c0, %code : i64
    return %r : i64
  }
  // Streams produced by the host decode to the original.
  func.func @test_zlib_host_streams() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %s0 = llvm.mlir.addressof @z1 : !llvm.ptr
    %w0 = llvm.mlir.addressof @sample : !llvm.ptr
    %n0 = arith.constant 73 : i64
    %cap0 = arith.constant 264 : i64
    %wl0 = arith.constant 264 : i64
    %k0 = arith.constant 1 : i64
    %r0 = func.call @decode_is(%s0, %n0, %cap0, %w0, %wl0, %k0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %r0, %acc0 : i64
    %acc1 = func.call @t_expect(%acc0, %ok0, %r0) : (i64, i1, i64) -> i64
    %s1 = llvm.mlir.addressof @z6 : !llvm.ptr
    %w1 = llvm.mlir.addressof @sample : !llvm.ptr
    %n1 = arith.constant 74 : i64
    %cap1 = arith.constant 264 : i64
    %wl1 = arith.constant 264 : i64
    %k1 = arith.constant 2 : i64
    %r1 = func.call @decode_is(%s1, %n1, %cap1, %w1, %wl1, %k1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %acc0 : i64
    %acc2 = func.call @t_expect(%acc1, %ok1, %r1) : (i64, i1, i64) -> i64
    %s2 = llvm.mlir.addressof @z9 : !llvm.ptr
    %w2 = llvm.mlir.addressof @sample : !llvm.ptr
    %n2 = arith.constant 74 : i64
    %cap2 = arith.constant 264 : i64
    %wl2 = arith.constant 264 : i64
    %k2 = arith.constant 3 : i64
    %r2 = func.call @decode_is(%s2, %n2, %cap2, %w2, %wl2, %k2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %r2, %acc0 : i64
    %acc3 = func.call @t_expect(%acc2, %ok2, %r2) : (i64, i1, i64) -> i64
    return %acc3 : i64
  }

  // Corrupt streams fail with the documented error.
  func.func @test_zlib_reject() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %s0 = llvm.mlir.addressof @badadler : !llvm.ptr
    %n0 = arith.constant 74 : i64
    %cap0 = arith.constant 264 : i64
    %e0 = arith.constant -9 : i64
    %k0 = arith.constant 1 : i64
    %r0 = func.call @decode_err(%s0, %n0, %cap0, %e0, %k0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %r0, %acc0 : i64
    %acc1 = func.call @t_expect(%acc0, %ok0, %r0) : (i64, i1, i64) -> i64
    %s1 = llvm.mlir.addressof @dict : !llvm.ptr
    %n1 = arith.constant 74 : i64
    %cap1 = arith.constant 264 : i64
    %e1 = arith.constant -8 : i64
    %k1 = arith.constant 2 : i64
    %r1 = func.call @decode_err(%s1, %n1, %cap1, %e1, %k1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %acc0 : i64
    %acc2 = func.call @t_expect(%acc1, %ok1, %r1) : (i64, i1, i64) -> i64
    %s2 = llvm.mlir.addressof @method : !llvm.ptr
    %n2 = arith.constant 74 : i64
    %cap2 = arith.constant 264 : i64
    %e2 = arith.constant -8 : i64
    %k2 = arith.constant 3 : i64
    %r2 = func.call @decode_err(%s2, %n2, %cap2, %e2, %k2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %r2, %acc0 : i64
    %acc3 = func.call @t_expect(%acc2, %ok2, %r2) : (i64, i1, i64) -> i64
    %s3 = llvm.mlir.addressof @trail : !llvm.ptr
    %n3 = arith.constant 75 : i64
    %cap3 = arith.constant 264 : i64
    %e3 = arith.constant -8 : i64
    %k3 = arith.constant 4 : i64
    %r3 = func.call @decode_err(%s3, %n3, %cap3, %e3, %k3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %r3, %acc0 : i64
    %acc4 = func.call @t_expect(%acc3, %ok3, %r3) : (i64, i1, i64) -> i64
    %s4 = llvm.mlir.addressof @short : !llvm.ptr
    %n4 = arith.constant 72 : i64
    %cap4 = arith.constant 264 : i64
    %e4 = arith.constant -2 : i64
    %k4 = arith.constant 5 : i64
    %r4 = func.call @decode_err(%s4, %n4, %cap4, %e4, %k4) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok4 = arith.cmpi eq, %r4, %acc0 : i64
    %acc5 = func.call @t_expect(%acc4, %ok4, %r4) : (i64, i1, i64) -> i64
    return %acc5 : i64
  }

}
