// AES-GCM tests.  Known answers from NIST CAVP gcmtestvectors.zip
// (csrc.nist.gov, SP 800-38D): gcmEncryptExtIV128.rsp / gcmEncryptExtIV256.rsp
// [IVlen = 96, Taglen = 128] cases with PTlen/AADlen 0/0, 128/128, 408/384,
// 104/720 (AES-128) and 0/128, 256/160, 408/720 (AES-256), and
// gcmDecrypt128.rsp cases PTlen 408/AADlen 160 (authentic) and PTlen
// 128/AADlen 128 marked FAIL.  Each vector is sealed through an
// algo.aead_init context (crypto/aead.mlir), opened with a gcm_init context
// and with another algo.aead context, and opened again with one tag bit
// flipped, which must be rejected without writing plaintext.  The aggregated 8-block GHASH
// path (1000-byte message, 300-byte AAD) is checked against the tag
// computed by pyca/cryptography 50.0.2 AESGCM for the same inputs.
module {
  llvm.func @gcm_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @gcm_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  llvm.func @gcm_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.mlir.global internal constant @key0("\11\75\4C\D7\2A\EC\30\9B\F5\2F\76\87\21\2E\89\57") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @iv1("\3C\81\9D\9A\9B\ED\08\76\15\03\0B\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad2("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt3("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct4("\25\03\27\C6\74\AA\F4\77\AE\F2\67\57\48\CF\69\71") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key5("\C9\39\CC\13\39\7C\1D\37\DE\6A\E0\E1\CB\7C\42\3C") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @iv6("\B3\D8\CC\01\7C\BB\89\B3\9E\0F\67\E2") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad7("\24\82\56\02\BD\12\A9\84\E0\09\2D\3E\44\8E\DA\5F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt8("\C3\B3\C4\1F\11\3A\31\B7\3D\9A\5C\D4\32\10\30\69") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct9("\93\FE\7D\9E\9B\FD\10\34\8A\56\06\E5\CA\FA\73\54\00\32\A1\DC\85\F1\C9\78\69\25\A2\E7\1D\82\72\DD") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key10("\3C\50\62\28\68\F4\50\AA\09\28\99\0C\15\E1\EB\36") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @iv11("\81\1D\52\90\76\8D\57\E7\D8\7B\B6\C7") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad12("\DA\E2\C7\E0\A3\D3\FD\2B\C0\4E\CA\19\B1\51\78\A0\03\B5\CF\84\89\0C\28\C2\A6\15\F2\0F\8A\DB\42\7F\70\69\8C\12\B2\EF\87\78\0C\11\93\FB\B8\CD\16\74") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt13("\ED\D0\A8\F8\28\33\E9\19\74\0F\E2\BF\9E\DE\CF\4A\C8\6C\72\DC\89\49\0C\EF\7B\69\83\AA\AF\99\FC\85\6C\5C\C8\7D\63\F9\8A\7C\86\1B\F3\27\1F\EA\6D\A8\6A\15\AB") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct14("\A5\14\25\B0\60\8D\3B\4B\46\D4\EC\05\CA\1D\DA\F0\2B\DD\20\89\AE\05\54\EC\FB\2A\1C\84\C6\3D\82\DC\71\DD\B9\AB\1B\1F\0B\49\DE\2A\D2\7C\2B\51\73\E7\00\0A\A6\BD\9B\5E\FC\A4\80\08\CD\97\3A\4F\7D\2C\72\38\44") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key15("\E5\B1\E7\A9\4E\9E\1F\DA\08\73\57\1E\EC\71\34\29") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @iv16("\5D\DD\E8\29\A8\17\13\34\6A\F8\E5\B7") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad17("\B0\CE\75\DA\42\7F\BA\93\DA\6D\34\55\B2\B4\40\A8\77\59\9A\6D\8D\6D\2D\66\EE\90\B5\CF\9A\33\BA\AA\83\29\A9\FF\AA\C2\90\E8\E3\3F\2A\F2\54\8C\2A\8A\18\1B\3D\4D\9F\8F\AC\86\0C\C2\6B\0D\26\B9\CC\53\BC\9F\40\5A\FA\73\60\5E\BE\B3\76\F2\D1\D7\FC\B0\65\BA\B9\2F\20\F2\95\55\6A\DE") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt18("\85\00\69\E5\ED\76\8B\5D\C9\ED\7A\D4\85") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct19("\C2\11\D9\07\9D\55\62\65\9D\B0\1E\17\D1\88\48\93\FB\03\5D\3D\72\37\D4\7C\36\3D\E6\2B\B3") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key20("\78\DC\4E\0A\AF\52\D9\35\C3\C0\1E\EA\57\42\8F\00\CA\1F\D4\75\F5\DA\86\A4\9C\8D\D7\3D\68\C8\E2\23") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @iv21("\D7\9C\F2\2D\50\4C\C7\93\C3\FB\6C\8A") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad22("\B9\6B\AA\8C\1C\75\A6\71\BF\B2\D0\8D\06\BE\5F\36") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt23("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct24("\3E\5D\48\6A\A2\E3\0B\22\E0\40\B8\57\23\A0\6E\76") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key25("\58\53\C0\20\94\6B\35\F2\C5\8E\C4\27\15\2B\84\04\20\C4\00\29\63\6A\DC\BB\02\74\71\37\8C\FD\DE\0F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @iv26("\EE\C3\13\DD\07\CC\1B\3E\6B\06\8A\47") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad27("\13\89\B5\22\C2\4A\77\41\81\70\05\53\F0\24\6B\BA\BD\D3\8D\6F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt28("\CE\74\58\E5\6A\EF\90\61\CB\0C\42\EC\23\15\56\5E\61\68\F5\A6\24\9F\FD\31\61\0B\6D\17\AB\64\93\5E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct29("\EA\DC\3B\87\66\A7\7D\ED\1A\58\CB\72\7E\CA\2A\97\90\49\6C\29\86\54\CD\A7\8F\EB\F0\DA\16\B6\90\3B\3D\49\A5\B3\2F\DE\7E\AF\CC\E9\00\79\21\7F\FB\57") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key30("\14\85\79\A3\CB\CA\86\D5\52\0D\66\C0\EC\71\CA\5F\7E\41\BA\78\E5\6D\C6\EE\BD\56\6F\ED\54\7F\E6\91") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @iv31("\B0\8A\5E\A1\92\74\99\C6\EC\BF\D4\E0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad32("\E4\F9\63\F0\15\FF\BB\99\EE\33\49\BB\AF\7E\8E\8E\6C\2A\71\C2\30\A4\8F\9D\59\86\0A\29\09\1D\27\47\E0\1A\5C\A5\72\34\7E\24\7D\25\F5\6B\A7\AE\8E\05\CD\E2\BE\3C\97\93\12\92\C0\23\70\20\8E\CD\09\7E\F6\92\68\7F\EC\F2\F4\19\D3\20\01\62\A6\48\0A\57\DA\D4\08\A0\DF\EB\49\2E\2C\5D") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt33("\9D\0B\15\FD\F1\BD\59\5F\91\F8\B3\AB\C0\F7\DE\C9\27\DF\D4\79\99\35\A1\79\5D\9C\E0\0C\9B\87\94\34\42\0F\E4\2C\27\5A\7C\D7\B3\9D\63\8F\B8\1C\A5\2B\49\DC\41") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct34("\20\97\E3\72\95\0A\5E\93\83\C6\75\E8\9E\EA\1C\31\4F\99\91\59\F5\61\13\44\B2\98\CD\A4\5E\62\84\37\16\F2\15\F8\2E\E6\63\91\9C\64\00\2A\5C\19\8D\78\78\FD\3F\AD\BE\CD\B0\D5\C2\22\4D\80\4D\28\86\FF\9A\57\60") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key35("\AF\57\F4\2C\60\C0\FC\5A\09\AD\B8\1A\B8\6C\A1\C3") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @iv36("\A2\DC\01\87\1F\37\02\5D\C0\FC\9A\79") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad37("\41\DC\38\98\89\45\FC\B4\4F\AF\2E\F7\2D\00\61\28\9E\F8\EF\D8") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt38("\38\03\A0\72\7E\EB\0A\DE\44\1E\0E\C1\07\16\1D\ED\2D\42\5E\C0\D1\02\F2\1F\51\BF\2C\F9\94\7C\7E\C4\AA\72\79\5B\2F\69\B0\41\59\6E\88\17\D0\A3\C1\6F\8F\AD\EB") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct39("\B9\A5\35\86\4F\48\EA\7B\6B\13\67\91\49\78\F9\BF\A0\87\D8\54\BB\0E\26\9B\ED\8D\27\9D\2E\EA\12\10\E4\89\47\33\8B\22\F9\BA\D0\90\93\27\6A\33\1E\9C\79\C7\F4\4F\71\E7\2B\DE\00\18\F5\55\C5\AD\CC\E0\62\E0\05") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @longtag("\03\56\B5\25\7B\04\B3\8F\54\63\10\E0\7A\06\8F\9D") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key40("\86\7F\C5\D5\47\6D\50\08\F0\70\3D\81\E3\62\22\55") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @iv41("\22\94\55\29\DF\F9\47\C3\C9\26\4D\F7") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad42("\26\1A\9E\FD\4F\32\BC\3D\07\C1\15\B4\ED\CF\8A\DF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct43("\1C\78\50\25\E5\A2\67\8E\4B\29\B2\92\76\E3\95\BB\87\FD\F1\26\18\46\16\4A\95\0C\37\A3\F2\EE\A1\7D") {addr_space = 0 : i32}

  // 0 on success; 1 seal failed, 2 wrong ciphertext/tag, 3 init failed,
  // 4 open rejected, 5 wrong plaintext, 6 tampered tag accepted,
  // 7 rejected open wrote plaintext, 8 algo.aead_open rejected or wrong.
  func.func private @gcm_kat(%klen: i64, %key: !llvm.ptr, %iv: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %pt: !llvm.ptr, %plen: i64, %exp: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i32
    %ctx = llvm.alloca %one x !llvm.array<376 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %sealed = llvm.alloca %one x !llvm.array<128 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %opened = llvm.alloca %one x !llvm.array<128 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %opened1 = llvm.alloca %one x !llvm.array<128 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %z32 = arith.constant 0 : i32
    %m1 = arith.constant -1 : i32
    %is128 = arith.cmpi eq, %klen, %c16 : i64
    %sok = scf.if %is128 -> (i1) {
      %s_ctx = algo.aead_init aes128gcm %key
      %s = algo.aead_seal %s_ctx, %iv, %aad, %alen, %pt, %plen, %sealed
      algo.aead_free %s_ctx
      scf.yield %s : i1
    } else {
      %s_ctx = algo.aead_init aes256gcm %key
      %s = algo.aead_seal %s_ctx, %iv, %aad, %alen, %pt, %plen, %sealed
      algo.aead_free %s_ctx
      scf.yield %s : i1
    }
    %total = arith.addi %plen, %c16 : i64
    %cmp = llvm.call @memcmp(%sealed, %exp, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %ir = llvm.call @gcm_init(%ctx, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %or = llvm.call @gcm_open(%ctx, %iv, %aad, %alen, %exp, %total, %opened) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    %pc = llvm.call @memcmp(%opened, %pt, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %ook = scf.if %is128 -> (i1) {
      %o_ctx = algo.aead_init aes128gcm %key
      %o = algo.aead_open %o_ctx, %iv, %aad, %alen, %exp, %total, %opened1
      algo.aead_free %o_ctx
      scf.yield %o : i1
    } else {
      %o_ctx = algo.aead_init aes256gcm %key
      %o = algo.aead_open %o_ctx, %iv, %aad, %alen, %exp, %total, %opened1
      algo.aead_free %o_ctx
      scf.yield %o : i1
    }
    %pc1 = llvm.call @memcmp(%opened1, %pt, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %pc1ok = arith.cmpi eq, %pc1, %z32 : i32
    %o8 = arith.andi %ook, %pc1ok : i1
    // Flip the lowest bit of the last tag byte; prefill the output.
    %fill = arith.constant -91 : i8
    "llvm.intr.memset"(%opened, %fill, %c128) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %last = arith.subi %total, %c1 : i64
    %lp = llvm.getelementptr %sealed[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb = llvm.load %lp : !llvm.ptr -> i8
    %bit = arith.constant 1 : i8
    %fl = arith.xori %lb, %bit : i8
    llvm.store %fl, %lp : i8, !llvm.ptr
    %tr = llvm.call @gcm_open(%ctx, %iv, %aad, %alen, %sealed, %total, %opened) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    %b0 = llvm.load %opened : !llvm.ptr -> i8
    %e7 = arith.cmpi ne, %b0, %fill : i8
    %e6 = arith.cmpi ne, %tr, %m1 : i32
    %e5 = arith.cmpi ne, %pc, %z32 : i32
    %e4 = arith.cmpi ne, %or, %z32 : i32
    %e3 = arith.cmpi ne, %ir, %c0 : i64
    %e2 = arith.cmpi ne, %cmp, %z32 : i32
    %true = arith.constant true
    %e1 = arith.xori %sok, %true : i1
    %c8 = arith.constant 8 : i64
    %r8 = arith.select %o8, %c0, %c8 : i64
    %r7 = arith.select %e7, %c7, %r8 : i64
    %r6 = arith.select %e6, %c6, %r7 : i64
    %r5 = arith.select %e5, %c5, %r6 : i64
    %r4 = arith.select %e4, %c4, %r5 : i64
    %r3 = arith.select %e3, %c3, %r4 : i64
    %r2 = arith.select %e2, %c2, %r3 : i64
    %r1 = arith.select %e1, %c1, %r2 : i64
    return %r1 : i64
  }

  func.func @test_gcm_nist_aes128_empty() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key0 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv1 : !llvm.ptr
    %a = llvm.mlir.addressof @aad2 : !llvm.ptr
    %p = llvm.mlir.addressof @pt3 : !llvm.ptr
    %c = llvm.mlir.addressof @ct4 : !llvm.ptr
    %kl = arith.constant 16 : i64
    %al = arith.constant 0 : i64
    %pl = arith.constant 0 : i64
    %r = func.call @gcm_kat(%kl, %k, %iv, %a, %al, %p, %pl, %c) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_gcm_nist_aes128_block() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key5 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv6 : !llvm.ptr
    %a = llvm.mlir.addressof @aad7 : !llvm.ptr
    %p = llvm.mlir.addressof @pt8 : !llvm.ptr
    %c = llvm.mlir.addressof @ct9 : !llvm.ptr
    %kl = arith.constant 16 : i64
    %al = arith.constant 16 : i64
    %pl = arith.constant 16 : i64
    %r = func.call @gcm_kat(%kl, %k, %iv, %a, %al, %p, %pl, %c) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_gcm_nist_aes128_partial() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key10 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv11 : !llvm.ptr
    %a = llvm.mlir.addressof @aad12 : !llvm.ptr
    %p = llvm.mlir.addressof @pt13 : !llvm.ptr
    %c = llvm.mlir.addressof @ct14 : !llvm.ptr
    %kl = arith.constant 16 : i64
    %al = arith.constant 48 : i64
    %pl = arith.constant 51 : i64
    %r = func.call @gcm_kat(%kl, %k, %iv, %a, %al, %p, %pl, %c) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_gcm_nist_aes128_long_aad() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key15 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv16 : !llvm.ptr
    %a = llvm.mlir.addressof @aad17 : !llvm.ptr
    %p = llvm.mlir.addressof @pt18 : !llvm.ptr
    %c = llvm.mlir.addressof @ct19 : !llvm.ptr
    %kl = arith.constant 16 : i64
    %al = arith.constant 90 : i64
    %pl = arith.constant 13 : i64
    %r = func.call @gcm_kat(%kl, %k, %iv, %a, %al, %p, %pl, %c) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_gcm_nist_aes256_aad_only() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key20 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv21 : !llvm.ptr
    %a = llvm.mlir.addressof @aad22 : !llvm.ptr
    %p = llvm.mlir.addressof @pt23 : !llvm.ptr
    %c = llvm.mlir.addressof @ct24 : !llvm.ptr
    %kl = arith.constant 32 : i64
    %al = arith.constant 16 : i64
    %pl = arith.constant 0 : i64
    %r = func.call @gcm_kat(%kl, %k, %iv, %a, %al, %p, %pl, %c) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_gcm_nist_aes256_blocks() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key25 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv26 : !llvm.ptr
    %a = llvm.mlir.addressof @aad27 : !llvm.ptr
    %p = llvm.mlir.addressof @pt28 : !llvm.ptr
    %c = llvm.mlir.addressof @ct29 : !llvm.ptr
    %kl = arith.constant 32 : i64
    %al = arith.constant 20 : i64
    %pl = arith.constant 32 : i64
    %r = func.call @gcm_kat(%kl, %k, %iv, %a, %al, %p, %pl, %c) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_gcm_nist_aes256_partial() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key30 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv31 : !llvm.ptr
    %a = llvm.mlir.addressof @aad32 : !llvm.ptr
    %p = llvm.mlir.addressof @pt33 : !llvm.ptr
    %c = llvm.mlir.addressof @ct34 : !llvm.ptr
    %kl = arith.constant 32 : i64
    %al = arith.constant 90 : i64
    %pl = arith.constant 51 : i64
    %r = func.call @gcm_kat(%kl, %k, %iv, %a, %al, %p, %pl, %c) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_gcm_nist_aes128_decrypt() -> i64 attributes {test.pure} {
    %k = llvm.mlir.addressof @key35 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv36 : !llvm.ptr
    %a = llvm.mlir.addressof @aad37 : !llvm.ptr
    %p = llvm.mlir.addressof @pt38 : !llvm.ptr
    %c = llvm.mlir.addressof @ct39 : !llvm.ptr
    %kl = arith.constant 16 : i64
    %al = arith.constant 20 : i64
    %pl = arith.constant 51 : i64
    %r = func.call @gcm_kat(%kl, %k, %iv, %a, %al, %p, %pl, %c) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_gcm_nist_aes128_decrypt_fail() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %out = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %k = llvm.mlir.addressof @key40 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv41 : !llvm.ptr
    %a = llvm.mlir.addressof @aad42 : !llvm.ptr
    %c = llvm.mlir.addressof @ct43 : !llvm.ptr
    %al = arith.constant 16 : i64
    %cl = arith.constant 32 : i64
    %short = arith.constant 15 : i64
    %r_ctx = algo.aead_init aes128gcm %k
    %r = algo.aead_open %r_ctx, %iv, %a, %al, %c, %cl, %out
    algo.aead_free %r_ctx
    %s_ctx = algo.aead_init aes128gcm %k
    %s = algo.aead_open %s_ctx, %iv, %a, %al, %c, %short, %out
    algo.aead_free %s_ctx
    %either = arith.ori %r, %s : i1
    %true = arith.constant true
    %ok = arith.xori %either, %true : i1
    %z = arith.constant 0 : i64
    %f = arith.constant 1 : i64
    %res = arith.select %ok, %z, %f : i64
    return %res : i64
  }

  // Fills n bytes with (7 i + 3) mod 256.
  func.func private @pattern(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c3 = arith.constant 3 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %m = arith.muli %i, %c7 : i64
      %v = arith.addi %m, %c3 : i64
      %b = arith.trunci %v : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
    }
    return
  }

  // 1000-byte message with 300-byte AAD (aggregated path on both) has the
  // reference tag and round-trips.
  func.func @test_gcm_long_roundtrip() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %ctx = llvm.alloca %one x !llvm.array<376 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %msg = llvm.alloca %one x !llvm.array<1000 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %aad = llvm.alloca %one x !llvm.array<300 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %sealed = llvm.alloca %one x !llvm.array<1016 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %back = llvm.alloca %one x !llvm.array<1000 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %n = arith.constant 1000 : i64
    %an = arith.constant 300 : i64
    %sn = arith.constant 1016 : i64
    %kl = arith.constant 32 : i64
    func.call @pattern(%msg, %n) : (!llvm.ptr, i64) -> ()
    func.call @pattern(%aad, %an) : (!llvm.ptr, i64) -> ()
    %k = llvm.mlir.addressof @key25 : !llvm.ptr
    %iv = llvm.mlir.addressof @iv41 : !llvm.ptr
    %ir = llvm.call @gcm_init(%ctx, %k, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sr = llvm.call @gcm_seal(%ctx, %iv, %aad, %an, %msg, %n, %sealed) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    %same = llvm.call @memcmp(%sealed, %msg, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %tagp = llvm.getelementptr %sealed[1000] : (!llvm.ptr) -> !llvm.ptr, i8
    %reft = llvm.mlir.addressof @longtag : !llvm.ptr
    %c16t = arith.constant 16 : i64
    %tc = llvm.call @memcmp(%tagp, %reft, %c16t) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %or = llvm.call @gcm_open(%ctx, %iv, %aad, %an, %sealed, %sn, %back) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    %pc = llvm.call @memcmp(%back, %msg, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    // Changing one AAD byte must be rejected.
    %ap = llvm.getelementptr %aad[299] : (!llvm.ptr) -> !llvm.ptr, i8
    %ab = llvm.load %ap : !llvm.ptr -> i8
    %bit = arith.constant 128 : i8
    %abx = arith.xori %ab, %bit : i8
    llvm.store %abx, %ap : i8, !llvm.ptr
    %tr = llvm.call @gcm_open(%ctx, %iv, %aad, %an, %sealed, %sn, %back) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    %c0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %m1 = arith.constant -1 : i32
    %o1 = arith.cmpi eq, %ir, %c0 : i64
    %o2 = arith.cmpi eq, %sr, %z32 : i32
    %o3 = arith.cmpi ne, %same, %z32 : i32
    %o4 = arith.cmpi eq, %or, %z32 : i32
    %o5 = arith.cmpi eq, %pc, %z32 : i32
    %o6 = arith.cmpi eq, %tr, %m1 : i32
    %x1 = arith.andi %o1, %o2 : i1
    %x2 = arith.andi %o3, %o4 : i1
    %x3 = arith.andi %o5, %o6 : i1
    %x4 = arith.andi %x1, %x2 : i1
    %ok0 = arith.andi %x4, %x3 : i1
    %o7 = arith.cmpi eq, %tc, %z32 : i32
    %ok = arith.andi %ok0, %o7 : i1
    %f = arith.constant 1 : i64
    %r = arith.select %ok, %c0, %f : i64
    return %r : i64
  }
}
