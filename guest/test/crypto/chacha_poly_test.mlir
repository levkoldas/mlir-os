// ChaCha20-Poly1305 AEAD tests: the RFC 8439 §2.8.2 example (seal; ciphertext
// and tag d31a8d34... / 1ae10b59...), the appendix A.5 decryption vector
// (open), and rejection without output when a tag bit, a ciphertext bit or
// an AAD bit is flipped or the input is shorter than a tag.
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.mlir.global internal constant @key0("\80\81\82\83\84\85\86\87\88\89\8A\8B\8C\8D\8E\8F\90\91\92\93\94\95\96\97\98\99\9A\9B\9C\9D\9E\9F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce1("\07\00\00\00\40\41\42\43\44\45\46\47") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad2("\50\51\52\53\C0\C1\C2\C3\C4\C5\C6\C7") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt3("\4C\61\64\69\65\73\20\61\6E\64\20\47\65\6E\74\6C\65\6D\65\6E\20\6F\66\20\74\68\65\20\63\6C\61\73\73\20\6F\66\20\27\39\39\3A\20\49\66\20\49\20\63\6F\75\6C\64\20\6F\66\66\65\72\20\79\6F\75\20\6F\6E\6C\79\20\6F\6E\65\20\74\69\70\20\66\6F\72\20\74\68\65\20\66\75\74\75\72\65\2C\20\73\75\6E\73\63\72\65\65\6E\20\77\6F\75\6C\64\20\62\65\20\69\74\2E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sealed4("\D3\1A\8D\34\64\8E\60\DB\7B\86\AF\BC\53\EF\7E\C2\A4\AD\ED\51\29\6E\08\FE\A9\E2\B5\A7\36\EE\62\D6\3D\BE\A4\5E\8C\A9\67\12\82\FA\FB\69\DA\92\72\8B\1A\71\DE\0A\9E\06\0B\29\05\D6\A5\B6\7E\CD\3B\36\92\DD\BD\7F\2D\77\8B\8C\98\03\AE\E3\28\09\1B\58\FA\B3\24\E4\FA\D6\75\94\55\85\80\8B\48\31\D7\BC\3F\F4\DE\F0\8E\4B\7A\9D\E5\76\D2\65\86\CE\C6\4B\61\16\1A\E1\0B\59\4F\09\E2\6A\7E\90\2E\CB\D0\60\06\91") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key5("\1C\92\40\A5\EB\55\D3\8A\F3\33\88\86\04\F6\B5\F0\47\39\17\C1\40\2B\80\09\9D\CA\5C\BC\20\70\75\C0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce6("\00\00\00\00\01\02\03\04\05\06\07\08") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @aad7("\F3\33\88\86\00\00\00\00\00\00\4E\91") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct8("\64\A0\86\15\75\86\1A\F4\60\F0\62\C7\9B\E6\43\BD\5E\80\5C\FD\34\5C\F3\89\F1\08\67\0A\C7\6C\8C\B2\4C\6C\FC\18\75\5D\43\EE\A0\9E\E9\4E\38\2D\26\B0\BD\B7\B7\3C\32\1B\01\00\D4\F0\3B\7F\35\58\94\CF\33\2F\83\0E\71\0B\97\CE\98\C8\A8\4A\BD\0B\94\81\14\AD\17\6E\00\8D\33\BD\60\F9\82\B1\FF\37\C8\55\97\97\A0\6E\F4\F0\EF\61\C1\86\32\4E\2B\35\06\38\36\06\90\7B\6A\7C\02\B0\F9\F6\15\7B\53\C8\67\E4\B9\16\6C\76\7B\80\4D\46\A5\9B\52\16\CD\E7\A4\E9\90\40\C5\A4\04\33\22\5E\E2\82\A1\B0\A0\6C\52\3E\AF\45\34\D7\F8\3F\A1\15\5B\00\47\71\8C\BC\54\6A\0D\07\2B\04\B3\56\4E\EA\1B\42\22\73\F5\48\27\1A\0B\B2\31\60\53\FA\76\99\19\55\EB\D6\31\59\43\4E\CE\BB\4E\46\6D\AE\5A\10\73\A6\72\76\27\09\7A\10\49\E6\17\D9\1D\36\10\94\FA\68\F0\FF\77\98\71\30\30\5B\EA\BA\2E\DA\04\DF\99\7B\71\4D\6C\6F\2C\29\A6\AD\5C\B4\02\2B\02\70\9B\EE\AD\9D\67\89\0C\BB\22\39\23\36\FE\A1\85\1F\38") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt9("\49\6E\74\65\72\6E\65\74\2D\44\72\61\66\74\73\20\61\72\65\20\64\72\61\66\74\20\64\6F\63\75\6D\65\6E\74\73\20\76\61\6C\69\64\20\66\6F\72\20\61\20\6D\61\78\69\6D\75\6D\20\6F\66\20\73\69\78\20\6D\6F\6E\74\68\73\20\61\6E\64\20\6D\61\79\20\62\65\20\75\70\64\61\74\65\64\2C\20\72\65\70\6C\61\63\65\64\2C\20\6F\72\20\6F\62\73\6F\6C\65\74\65\64\20\62\79\20\6F\74\68\65\72\20\64\6F\63\75\6D\65\6E\74\73\20\61\74\20\61\6E\79\20\74\69\6D\65\2E\20\49\74\20\69\73\20\69\6E\61\70\70\72\6F\70\72\69\61\74\65\20\74\6F\20\75\73\65\20\49\6E\74\65\72\6E\65\74\2D\44\72\61\66\74\73\20\61\73\20\72\65\66\65\72\65\6E\63\65\20\6D\61\74\65\72\69\61\6C\20\6F\72\20\74\6F\20\63\69\74\65\20\74\68\65\6D\20\6F\74\68\65\72\20\74\68\61\6E\20\61\73\20\2F\E2\80\9C\77\6F\72\6B\20\69\6E\20\70\72\6F\67\72\65\73\73\2E\2F\E2\80\9D") {addr_space = 0 : i32}

  func.func @test_chacha_poly_seal() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %out = llvm.alloca %one x !llvm.array<130 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %k = llvm.mlir.addressof @key0 : !llvm.ptr
    %n = llvm.mlir.addressof @nonce1 : !llvm.ptr
    %a = llvm.mlir.addressof @aad2 : !llvm.ptr
    %p = llvm.mlir.addressof @pt3 : !llvm.ptr
    %x = llvm.mlir.addressof @sealed4 : !llvm.ptr
    %al = arith.constant 12 : i64
    %pl = arith.constant 114 : i64
    %tl = arith.constant 130 : i64
    %o1_ctx = algo.aead_init chacha20poly1305 %k
    %o1 = algo.aead_seal %o1_ctx, %n, %a, %al, %p, %pl, %out
    algo.aead_free %o1_ctx
    %d = llvm.call @memcmp(%out, %x, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %o2 = arith.cmpi eq, %d, %z : i32
    %ok = arith.andi %o1, %o2 : i1
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %res = arith.select %ok, %c0, %c1 : i64
    return %res : i64
  }

  func.func @test_chacha_poly_open() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %out = llvm.alloca %one x !llvm.array<265 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %k = llvm.mlir.addressof @key5 : !llvm.ptr
    %n = llvm.mlir.addressof @nonce6 : !llvm.ptr
    %a = llvm.mlir.addressof @aad7 : !llvm.ptr
    %c = llvm.mlir.addressof @ct8 : !llvm.ptr
    %p = llvm.mlir.addressof @pt9 : !llvm.ptr
    %al = arith.constant 12 : i64
    %cl = arith.constant 281 : i64
    %pl = arith.constant 265 : i64
    %o1_ctx = algo.aead_init chacha20poly1305 %k
    %o1 = algo.aead_open %o1_ctx, %n, %a, %al, %c, %cl, %out
    algo.aead_free %o1_ctx
    %d = llvm.call @memcmp(%out, %p, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %o2 = arith.cmpi eq, %d, %z : i32
    %ok = arith.andi %o1, %o2 : i1
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %res = arith.select %ok, %c0, %c1 : i64
    return %res : i64
  }

  // Opens a copy of the §2.8.2 sealed message with byte `at` XOR `bit`
  // (at < 0: the AAD's first byte instead); 0 when rejected and the output
  // was not written.
  func.func private @tamper(%at: i64, %bit: i8, %len: i64) -> i64 {
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x !llvm.array<130 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %aad = llvm.alloca %one x !llvm.array<12 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %out = llvm.alloca %one x !llvm.array<130 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %k = llvm.mlir.addressof @key0 : !llvm.ptr
    %n = llvm.mlir.addressof @nonce1 : !llvm.ptr
    %a = llvm.mlir.addressof @aad2 : !llvm.ptr
    %x = llvm.mlir.addressof @sealed4 : !llvm.ptr
    %al = arith.constant 12 : i64
    %tl = arith.constant 130 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c130 = arith.constant 130 : i64
    "llvm.intr.memcpy"(%buf, %x, %tl) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    "llvm.intr.memcpy"(%aad, %a, %al) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %fill = arith.constant 90 : i8
    "llvm.intr.memset"(%out, %fill, %c130) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %inaad = arith.cmpi slt, %at, %c0 : i64
    %idx = arith.select %inaad, %c0, %at : i64
    %base = arith.select %inaad, %aad, %buf : !llvm.ptr
    %q = llvm.getelementptr %base[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %nv = arith.xori %v, %bit : i8
    llvm.store %nv, %q : i8, !llvm.ptr
    %acc_ctx = algo.aead_init chacha20poly1305 %k
    %acc = algo.aead_open %acc_ctx, %n, %aad, %al, %buf, %len, %out
    algo.aead_free %acc_ctx
    %b0 = llvm.load %out : !llvm.ptr -> i8
    %true = arith.constant true
    %rej = arith.xori %acc, %true : i1
    %untouched = arith.cmpi eq, %b0, %fill : i8
    %e1 = arith.select %untouched, %c0, %c2 : i64
    %res = arith.select %rej, %e1, %c1 : i64
    return %res : i64
  }

  func.func @test_chacha_poly_reject() -> i64 attributes {test.pure} {
    %tl = arith.constant 130 : i64
    %short = arith.constant 15 : i64
    %tag0 = arith.constant 114 : i64
    %tlast = arith.constant 129 : i64
    %ct = arith.constant 7 : i64
    %ad = arith.constant -1 : i64
    %b1 = arith.constant 1 : i8
    %b80 = arith.constant -128 : i8
    %b4 = arith.constant 4 : i8
    %z = arith.constant 0 : i8
    %r1 = func.call @tamper(%tag0, %b1, %tl) : (i64, i8, i64) -> i64
    %r2 = func.call @tamper(%tlast, %b80, %tl) : (i64, i8, i64) -> i64
    %r3 = func.call @tamper(%ct, %b4, %tl) : (i64, i8, i64) -> i64
    %r4 = func.call @tamper(%ad, %b1, %tl) : (i64, i8, i64) -> i64
    %r5 = func.call @tamper(%ct, %z, %short) : (i64, i8, i64) -> i64
    %c4 = arith.constant 4 : i64
    %s2 = arith.shli %r2, %c4 : i64
    %c8 = arith.constant 8 : i64
    %s3 = arith.shli %r3, %c8 : i64
    %c12 = arith.constant 12 : i64
    %s4 = arith.shli %r4, %c12 : i64
    %c16 = arith.constant 16 : i64
    %s5 = arith.shli %r5, %c16 : i64
    %o1 = arith.ori %r1, %s2 : i64
    %o2 = arith.ori %o1, %s3 : i64
    %o3 = arith.ori %o2, %s4 : i64
    %o4 = arith.ori %o3, %s5 : i64
    return %o4 : i64
  }
}
