// AES tests.  Known answers from FIPS-197: appendix C.1-C.3 (AES-128/192/256
// example vectors, plaintext 00112233...eeff, encrypted with unaligned
// buffers) and appendix A.1-A.3 (last round key of the key
// expansion examples).  Bad key lengths are rejected.
module {
  llvm.func @aes_key_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @aes_encrypt_block(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.mlir.global internal constant @pt0("\00\11\22\33\44\55\66\77\88\99\AA\BB\CC\DD\EE\FF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key1("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct2("\69\C4\E0\D8\6A\7B\04\30\D8\CD\B7\80\70\B4\C5\5A") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key3("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct4("\DD\A9\7C\A4\86\4C\DF\E0\6E\AF\70\A0\EC\0D\71\91") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key5("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct6("\8E\A2\B7\CA\51\67\45\BF\EA\FC\49\90\4B\49\60\89") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @xkey7("\2B\7E\15\16\28\AE\D2\A6\AB\F7\15\88\09\CF\4F\3C") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @xlast8("\D0\14\F9\A8\C9\EE\25\89\E1\3F\0C\C8\B6\63\0C\A6") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @xkey9("\8E\73\B0\F7\DA\0E\64\52\C8\10\F3\2B\80\90\79\E5\62\F8\EA\D2\52\2C\6B\7B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @xlast10("\E9\8B\A0\6F\44\8C\77\3C\8E\CC\72\04\01\00\22\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @xkey11("\60\3D\EB\10\15\CA\71\BE\2B\73\AE\F0\85\7D\77\81\1F\35\2C\07\3B\61\08\D7\2D\98\10\A3\09\14\DF\F4") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @xlast12("\FE\48\90\D1\E6\18\8D\0B\04\6D\F3\44\70\6C\63\1E") {addr_space = 0 : i32}

  // 0 on success; 1 key rejected, 2 wrong ciphertext.
  func.func private @aes_kat(%key: !llvm.ptr, %klen: i64, %pt: !llvm.ptr, %ct: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i32
    %ks = llvm.alloca %one x !llvm.array<248 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %buf = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %z32 = arith.constant 0 : i32
    %ir = llvm.call @aes_key_init(%ks, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %iok = arith.cmpi eq, %ir, %c0 : i64
    %r = scf.if %iok -> (i64) {
      %in = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %out = llvm.getelementptr %buf[19] : (!llvm.ptr) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%in, %pt, %c16) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @aes_encrypt_block(%ks, %out, %in) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %e = llvm.call @memcmp(%out, %ct, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %ebad = arith.cmpi ne, %e, %z32 : i32
      %r2 = arith.select %ebad, %c2, %c0 : i64
      scf.yield %r2 : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  // 0 when the last round key of the expansion of key equals exp.
  func.func private @aes_lastkey(%key: !llvm.ptr, %klen: i64, %exp: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i32
    %ks = llvm.alloca %one x !llvm.array<248 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %z32 = arith.constant 0 : i32
    %ir = llvm.call @aes_key_init(%ks, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %iok = arith.cmpi eq, %ir, %c0 : i64
    %r = scf.if %iok -> (i64) {
      %np = llvm.getelementptr %ks[30] : (!llvm.ptr) -> !llvm.ptr, i64
      %nr = llvm.load %np : !llvm.ptr -> i64
      %off = arith.muli %nr, %c16 : i64
      %lk = llvm.getelementptr %ks[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.call @memcmp(%lk, %exp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %bad = arith.cmpi ne, %d, %z32 : i32
      %rr = arith.select %bad, %c2, %c0 : i64
      scf.yield %rr : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  func.func @test_aes_fips197_128() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key1 : !llvm.ptr
    %p = llvm.mlir.addressof @pt0 : !llvm.ptr
    %c = llvm.mlir.addressof @ct2 : !llvm.ptr
    %kl = arith.constant 16 : i64
    %r = func.call @aes_kat(%k, %kl, %p, %c) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_aes_fips197_192() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key3 : !llvm.ptr
    %p = llvm.mlir.addressof @pt0 : !llvm.ptr
    %c = llvm.mlir.addressof @ct4 : !llvm.ptr
    %kl = arith.constant 24 : i64
    %r = func.call @aes_kat(%k, %kl, %p, %c) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_aes_fips197_256() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key5 : !llvm.ptr
    %p = llvm.mlir.addressof @pt0 : !llvm.ptr
    %c = llvm.mlir.addressof @ct6 : !llvm.ptr
    %kl = arith.constant 32 : i64
    %r = func.call @aes_kat(%k, %kl, %p, %c) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_aes_key_expansion() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %zero = arith.constant 0 : i64
    %k0 = llvm.mlir.addressof @xkey7 : !llvm.ptr
    %e0 = llvm.mlir.addressof @xlast8 : !llvm.ptr
    %l0 = arith.constant 16 : i64
    %r0 = func.call @aes_lastkey(%k0, %l0, %e0) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %base0 = arith.constant 16 : i64
    %code0 = arith.addi %base0, %r0 : i64
    %bad0 = arith.cmpi ne, %r0, %zero : i64
    %fresh0 = arith.cmpi eq, %acc0, %zero : i64
    %take0 = arith.andi %bad0, %fresh0 : i1
    %acc1 = arith.select %take0, %code0, %acc0 : i64
    %k1 = llvm.mlir.addressof @xkey9 : !llvm.ptr
    %e1 = llvm.mlir.addressof @xlast10 : !llvm.ptr
    %l1 = arith.constant 24 : i64
    %r1 = func.call @aes_lastkey(%k1, %l1, %e1) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %base1 = arith.constant 32 : i64
    %code1 = arith.addi %base1, %r1 : i64
    %bad1 = arith.cmpi ne, %r1, %zero : i64
    %fresh1 = arith.cmpi eq, %acc1, %zero : i64
    %take1 = arith.andi %bad1, %fresh1 : i1
    %acc2 = arith.select %take1, %code1, %acc1 : i64
    %k2 = llvm.mlir.addressof @xkey11 : !llvm.ptr
    %e2 = llvm.mlir.addressof @xlast12 : !llvm.ptr
    %l2 = arith.constant 32 : i64
    %r2 = func.call @aes_lastkey(%k2, %l2, %e2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %base2 = arith.constant 48 : i64
    %code2 = arith.addi %base2, %r2 : i64
    %bad2 = arith.cmpi ne, %r2, %zero : i64
    %fresh2 = arith.cmpi eq, %acc2, %zero : i64
    %take2 = arith.andi %bad2, %fresh2 : i1
    %acc3 = arith.select %take2, %code2, %acc2 : i64
    return %acc3 : i64
  }

  func.func @test_aes_bad_key_length() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %ks = llvm.alloca %one x !llvm.array<248 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %k = llvm.mlir.addressof @pt0 : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %m1 = arith.constant -1 : i64
    %a = llvm.call @aes_key_init(%ks, %k, %c20) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %b = llvm.call @aes_key_init(%ks, %k, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %oa = arith.cmpi eq, %a, %m1 : i64
    %ob = arith.cmpi eq, %b, %m1 : i64
    %ok = arith.andi %oa, %ob : i1
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }
}
