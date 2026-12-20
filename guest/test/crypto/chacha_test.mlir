// ChaCha20 tests: RFC 8439 appendix A.1 (block function, 5 vectors), A.2
// (encryption, 3 vectors, out-of-place and in place) and A.4 (Poly1305 key
// generation = first 32 bytes of block 0).  A failing vector i reports
// 16 (i + 1) + code.  test_chacha_lanes checks the eight- and four-lane
// kernels of chacha20_xor (every group size and a partial tail, starting
// near a counter wrap) against chacha20_block, which A.1 pins down.
module {
  llvm.func @chacha20_block(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr)
  llvm.func @chacha20_xor(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.mlir.global internal constant @key0("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce1("\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ks2("\76\B8\E0\AD\A0\F1\3D\90\40\5D\6A\E5\53\86\BD\28\BD\D2\19\B8\A0\8D\ED\1A\A8\36\EF\CC\8B\77\0D\C7\DA\41\59\7C\51\57\48\8D\77\24\E0\3F\B8\D8\4A\37\6A\43\B8\F4\15\18\A1\1C\C3\87\B6\69\B2\EE\65\86") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key3("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce4("\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ks5("\9F\07\E7\BE\55\51\38\7A\98\BA\97\7C\73\2D\08\0D\CB\0F\29\A0\48\E3\65\69\12\C6\53\3E\32\EE\7A\ED\29\B7\21\76\9C\E6\4E\43\D5\71\33\B0\74\D8\39\D5\31\ED\1F\28\51\0A\FB\45\AC\E1\0A\1F\4B\79\4D\6F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key6("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce7("\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ks8("\3A\EB\52\24\EC\F8\49\92\9B\9D\82\8D\B1\CE\D4\DD\83\20\25\E8\01\8B\81\60\B8\22\84\F3\C9\49\AA\5A\8E\CA\00\BB\B4\A7\3B\DA\D1\92\B5\C4\2F\73\F2\FD\4E\27\36\44\C8\B3\61\25\A6\4A\DD\EB\00\6C\13\A0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key9("\00\FF\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce10("\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ks11("\72\D5\4D\FB\F1\2E\C4\4B\36\26\92\DF\94\13\7F\32\8F\EA\8D\A7\39\90\26\5E\C1\BB\BE\A1\AE\9A\F0\CA\13\B2\5A\A2\6C\B4\A6\48\CB\9B\9D\1B\E6\5B\2C\09\24\A6\6C\54\D5\45\EC\1B\73\74\F4\87\2E\99\F0\96") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key12("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce13("\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ks14("\C2\C6\4D\37\8C\D5\36\37\4A\E2\04\B9\EF\93\3F\CD\1A\8B\22\88\B3\DF\A4\96\72\AB\76\5B\54\EE\27\C7\8A\97\0E\0E\95\5C\14\F3\A8\8E\74\1B\97\C2\86\F7\5F\8F\C2\99\E8\14\83\62\FA\19\8A\39\53\1B\ED\6D") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key15("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce16("\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt17("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct18("\76\B8\E0\AD\A0\F1\3D\90\40\5D\6A\E5\53\86\BD\28\BD\D2\19\B8\A0\8D\ED\1A\A8\36\EF\CC\8B\77\0D\C7\DA\41\59\7C\51\57\48\8D\77\24\E0\3F\B8\D8\4A\37\6A\43\B8\F4\15\18\A1\1C\C3\87\B6\69\B2\EE\65\86") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key19("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce20("\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt21("\41\6E\79\20\73\75\62\6D\69\73\73\69\6F\6E\20\74\6F\20\74\68\65\20\49\45\54\46\20\69\6E\74\65\6E\64\65\64\20\62\79\20\74\68\65\20\43\6F\6E\74\72\69\62\75\74\6F\72\20\66\6F\72\20\70\75\62\6C\69\63\61\74\69\6F\6E\20\61\73\20\61\6C\6C\20\6F\72\20\70\61\72\74\20\6F\66\20\61\6E\20\49\45\54\46\20\49\6E\74\65\72\6E\65\74\2D\44\72\61\66\74\20\6F\72\20\52\46\43\20\61\6E\64\20\61\6E\79\20\73\74\61\74\65\6D\65\6E\74\20\6D\61\64\65\20\77\69\74\68\69\6E\20\74\68\65\20\63\6F\6E\74\65\78\74\20\6F\66\20\61\6E\20\49\45\54\46\20\61\63\74\69\76\69\74\79\20\69\73\20\63\6F\6E\73\69\64\65\72\65\64\20\61\6E\20\22\49\45\54\46\20\43\6F\6E\74\72\69\62\75\74\69\6F\6E\22\2E\20\53\75\63\68\20\73\74\61\74\65\6D\65\6E\74\73\20\69\6E\63\6C\75\64\65\20\6F\72\61\6C\20\73\74\61\74\65\6D\65\6E\74\73\20\69\6E\20\49\45\54\46\20\73\65\73\73\69\6F\6E\73\2C\20\61\73\20\77\65\6C\6C\20\61\73\20\77\72\69\74\74\65\6E\20\61\6E\64\20\65\6C\65\63\74\72\6F\6E\69\63\20\63\6F\6D\6D\75\6E\69\63\61\74\69\6F\6E\73\20\6D\61\64\65\20\61\74\20\61\6E\79\20\74\69\6D\65\20\6F\72\20\70\6C\61\63\65\2C\20\77\68\69\63\68\20\61\72\65\20\61\64\64\72\65\73\73\65\64\20\74\6F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct22("\A3\FB\F0\7D\F3\FA\2F\DE\4F\37\6C\A2\3E\82\73\70\41\60\5D\9F\4F\4F\57\BD\8C\FF\2C\1D\4B\79\55\EC\2A\97\94\8B\D3\72\29\15\C8\F3\D3\37\F7\D3\70\05\0E\9E\96\D6\47\B7\C3\9F\56\E0\31\CA\5E\B6\25\0D\40\42\E0\27\85\EC\EC\FA\4B\4B\B5\E8\EA\D0\44\0E\20\B6\E8\DB\09\D8\81\A7\C6\13\2F\42\0E\52\79\50\42\BD\FA\77\73\D8\A9\05\14\47\B3\29\1C\E1\41\1C\68\04\65\55\2A\A6\C4\05\B7\76\4D\5E\87\BE\A8\5A\D0\0F\84\49\ED\8F\72\D0\D6\62\AB\05\26\91\CA\66\42\4B\C8\6D\2D\F8\0E\A4\1F\43\AB\F9\37\D3\25\9D\C4\B2\D0\DF\B4\8A\6C\91\39\DD\D7\F7\69\66\E9\28\E6\35\55\3B\A7\6C\5C\87\9D\7B\35\D4\9E\B2\E6\2B\08\71\CD\AC\63\89\39\E2\5E\8A\1E\0E\F9\D5\28\0F\A8\CA\32\8B\35\1C\3C\76\59\89\CB\CF\3D\AA\8B\6C\CC\3A\AF\9F\39\79\C9\2B\37\20\FC\88\DC\95\ED\84\A1\BE\05\9C\64\99\B9\FD\A2\36\E7\E8\18\B0\4B\0B\C3\9C\1E\87\6B\19\3B\FE\55\69\75\3F\88\12\8C\C0\8A\AA\9B\63\D1\A1\6F\80\EF\25\54\D7\18\9C\41\1F\58\69\CA\52\C5\B8\3F\A3\6F\F2\16\B9\C1\D3\00\62\BE\BC\FD\2D\C5\BC\E0\91\19\34\FD\A7\9A\86\F6\E6\98\CE\D7\59\C3\FF\9B\64\77\33\8F\3D\A4\F9\CD\85\14\EA\99\82\CC\AF\B3\41\B2\38\4D\D9\02\F3\D1\AB\7A\C6\1D\D2\9C\6F\21\BA\5B\86\2F\37\30\E3\7C\FD\C4\FD\80\6C\22\F2\21") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key23("\1C\92\40\A5\EB\55\D3\8A\F3\33\88\86\04\F6\B5\F0\47\39\17\C1\40\2B\80\09\9D\CA\5C\BC\20\70\75\C0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce24("\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @pt25("\27\54\77\61\73\20\62\72\69\6C\6C\69\67\2C\20\61\6E\64\20\74\68\65\20\73\6C\69\74\68\79\20\74\6F\76\65\73\0A\44\69\64\20\67\79\72\65\20\61\6E\64\20\67\69\6D\62\6C\65\20\69\6E\20\74\68\65\20\77\61\62\65\3A\0A\41\6C\6C\20\6D\69\6D\73\79\20\77\65\72\65\20\74\68\65\20\62\6F\72\6F\67\6F\76\65\73\2C\0A\41\6E\64\20\74\68\65\20\6D\6F\6D\65\20\72\61\74\68\73\20\6F\75\74\67\72\61\62\65\2E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ct26("\62\E6\34\7F\95\ED\87\A4\5F\FA\E7\42\6F\27\A1\DF\5F\B6\91\10\04\4C\0D\73\11\8E\FF\A9\5B\01\E5\CF\16\6D\3D\F2\D7\21\CA\F9\B2\1E\5F\B1\4C\61\68\71\FD\84\C5\4F\9D\65\B2\83\19\6C\7F\E4\F6\05\53\EB\F3\9C\64\02\C4\22\34\E3\2A\35\6B\3E\76\43\12\A6\1A\55\32\05\57\16\EA\D6\96\25\68\F8\7D\3F\3F\77\04\C6\A8\D1\BC\D1\BF\4D\50\D6\15\4B\6D\A7\31\B1\87\B5\8D\FD\72\8A\FA\36\75\7A\79\7A\C1\88\D1") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key27("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce28("\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @otk29("\76\B8\E0\AD\A0\F1\3D\90\40\5D\6A\E5\53\86\BD\28\BD\D2\19\B8\A0\8D\ED\1A\A8\36\EF\CC\8B\77\0D\C7") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key30("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce31("\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @otk32("\EC\FA\25\4F\84\5F\64\74\73\D3\CB\14\0D\A9\E8\76\06\CB\33\06\6C\44\7B\87\BC\26\66\DD\E3\FB\B7\39") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key33("\1C\92\40\A5\EB\55\D3\8A\F3\33\88\86\04\F6\B5\F0\47\39\17\C1\40\2B\80\09\9D\CA\5C\BC\20\70\75\C0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce34("\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @otk35("\96\5E\3B\C6\F9\EC\7E\D9\56\08\08\F4\D2\29\F9\4B\13\7F\F2\75\CA\9B\3F\CB\DD\59\DE\AA\D2\33\10\AE") {addr_space = 0 : i32}

  func.func private @block_kat(%key: !llvm.ptr, %ctr: i32, %nonce: !llvm.ptr, %exp: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x !llvm.array<65 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %out = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @chacha20_block(%out, %key, %ctr, %nonce) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> ()
    %c64 = arith.constant 64 : i64
    %d = llvm.call @memcmp(%out, %exp, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %bad = arith.cmpi ne, %d, %z : i32
    %r = arith.extui %bad : i1 to i64
    return %r : i64
  }

  // 1 wrong ciphertext, 2 wrong in-place ciphertext.
  func.func private @xor_kat(%key: !llvm.ptr, %ctr: i32, %nonce: !llvm.ptr, %pt: !llvm.ptr, %len: i64, %exp: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i32
    %out = llvm.alloca %one x !llvm.array<512 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %buf = llvm.alloca %one x !llvm.array<512 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    llvm.call @chacha20_xor(%out, %pt, %len, %key, %ctr, %nonce) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr) -> ()
    %d1 = llvm.call @memcmp(%out, %exp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    "llvm.intr.memcpy"(%buf, %pt, %len) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @chacha20_xor(%buf, %buf, %len, %key, %ctr, %nonce) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr) -> ()
    %d2 = llvm.call @memcmp(%buf, %exp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %b1 = arith.cmpi ne, %d1, %z : i32
    %b2 = arith.cmpi ne, %d2, %z : i32
    %r2 = arith.select %b2, %c2, %c0 : i64
    %r1 = arith.select %b1, %c1, %r2 : i64
    return %r1 : i64
  }

  func.func private @keygen_kat(%key: !llvm.ptr, %nonce: !llvm.ptr, %exp: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i32
    %out = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %z32 = arith.constant 0 : i32
    llvm.call @chacha20_block(%out, %key, %z32, %nonce) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> ()
    %c32 = arith.constant 32 : i64
    %d = llvm.call @memcmp(%out, %exp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %bad = arith.cmpi ne, %d, %z32 : i32
    %r = arith.extui %bad : i1 to i64
    return %r : i64
  }

  func.func @test_chacha_block() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %zero = arith.constant 0 : i64
    %k0 = llvm.mlir.addressof @key0 : !llvm.ptr
    %n0 = llvm.mlir.addressof @nonce1 : !llvm.ptr
    %x0 = llvm.mlir.addressof @ks2 : !llvm.ptr
    %c0 = arith.constant 0 : i32
    %r0 = func.call @block_kat(%k0, %c0, %n0, %x0) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i64
    %base0 = arith.constant 16 : i64
    %code0 = arith.addi %base0, %r0 : i64
    %bad0 = arith.cmpi ne, %r0, %zero : i64
    %fresh0 = arith.cmpi eq, %acc0, %zero : i64
    %take0 = arith.andi %bad0, %fresh0 : i1
    %acc1 = arith.select %take0, %code0, %acc0 : i64
    %k1 = llvm.mlir.addressof @key3 : !llvm.ptr
    %n1 = llvm.mlir.addressof @nonce4 : !llvm.ptr
    %x1 = llvm.mlir.addressof @ks5 : !llvm.ptr
    %c1 = arith.constant 1 : i32
    %r1 = func.call @block_kat(%k1, %c1, %n1, %x1) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i64
    %base1 = arith.constant 32 : i64
    %code1 = arith.addi %base1, %r1 : i64
    %bad1 = arith.cmpi ne, %r1, %zero : i64
    %fresh1 = arith.cmpi eq, %acc1, %zero : i64
    %take1 = arith.andi %bad1, %fresh1 : i1
    %acc2 = arith.select %take1, %code1, %acc1 : i64
    %k2 = llvm.mlir.addressof @key6 : !llvm.ptr
    %n2 = llvm.mlir.addressof @nonce7 : !llvm.ptr
    %x2 = llvm.mlir.addressof @ks8 : !llvm.ptr
    %c2 = arith.constant 1 : i32
    %r2 = func.call @block_kat(%k2, %c2, %n2, %x2) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i64
    %base2 = arith.constant 48 : i64
    %code2 = arith.addi %base2, %r2 : i64
    %bad2 = arith.cmpi ne, %r2, %zero : i64
    %fresh2 = arith.cmpi eq, %acc2, %zero : i64
    %take2 = arith.andi %bad2, %fresh2 : i1
    %acc3 = arith.select %take2, %code2, %acc2 : i64
    %k3 = llvm.mlir.addressof @key9 : !llvm.ptr
    %n3 = llvm.mlir.addressof @nonce10 : !llvm.ptr
    %x3 = llvm.mlir.addressof @ks11 : !llvm.ptr
    %c3 = arith.constant 2 : i32
    %r3 = func.call @block_kat(%k3, %c3, %n3, %x3) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i64
    %base3 = arith.constant 64 : i64
    %code3 = arith.addi %base3, %r3 : i64
    %bad3 = arith.cmpi ne, %r3, %zero : i64
    %fresh3 = arith.cmpi eq, %acc3, %zero : i64
    %take3 = arith.andi %bad3, %fresh3 : i1
    %acc4 = arith.select %take3, %code3, %acc3 : i64
    %k4 = llvm.mlir.addressof @key12 : !llvm.ptr
    %n4 = llvm.mlir.addressof @nonce13 : !llvm.ptr
    %x4 = llvm.mlir.addressof @ks14 : !llvm.ptr
    %c4 = arith.constant 0 : i32
    %r4 = func.call @block_kat(%k4, %c4, %n4, %x4) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i64
    %base4 = arith.constant 80 : i64
    %code4 = arith.addi %base4, %r4 : i64
    %bad4 = arith.cmpi ne, %r4, %zero : i64
    %fresh4 = arith.cmpi eq, %acc4, %zero : i64
    %take4 = arith.andi %bad4, %fresh4 : i1
    %acc5 = arith.select %take4, %code4, %acc4 : i64
    return %acc5 : i64
  }

  func.func @test_chacha_encrypt() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %zero = arith.constant 0 : i64
    %k0 = llvm.mlir.addressof @key15 : !llvm.ptr
    %n0 = llvm.mlir.addressof @nonce16 : !llvm.ptr
    %p0 = llvm.mlir.addressof @pt17 : !llvm.ptr
    %x0 = llvm.mlir.addressof @ct18 : !llvm.ptr
    %c0 = arith.constant 0 : i32
    %l0 = arith.constant 64 : i64
    %r0 = func.call @xor_kat(%k0, %c0, %n0, %p0, %l0, %x0) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base0 = arith.constant 16 : i64
    %code0 = arith.addi %base0, %r0 : i64
    %bad0 = arith.cmpi ne, %r0, %zero : i64
    %fresh0 = arith.cmpi eq, %acc0, %zero : i64
    %take0 = arith.andi %bad0, %fresh0 : i1
    %acc1 = arith.select %take0, %code0, %acc0 : i64
    %k1 = llvm.mlir.addressof @key19 : !llvm.ptr
    %n1 = llvm.mlir.addressof @nonce20 : !llvm.ptr
    %p1 = llvm.mlir.addressof @pt21 : !llvm.ptr
    %x1 = llvm.mlir.addressof @ct22 : !llvm.ptr
    %c1 = arith.constant 1 : i32
    %l1 = arith.constant 375 : i64
    %r1 = func.call @xor_kat(%k1, %c1, %n1, %p1, %l1, %x1) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base1 = arith.constant 32 : i64
    %code1 = arith.addi %base1, %r1 : i64
    %bad1 = arith.cmpi ne, %r1, %zero : i64
    %fresh1 = arith.cmpi eq, %acc1, %zero : i64
    %take1 = arith.andi %bad1, %fresh1 : i1
    %acc2 = arith.select %take1, %code1, %acc1 : i64
    %k2 = llvm.mlir.addressof @key23 : !llvm.ptr
    %n2 = llvm.mlir.addressof @nonce24 : !llvm.ptr
    %p2 = llvm.mlir.addressof @pt25 : !llvm.ptr
    %x2 = llvm.mlir.addressof @ct26 : !llvm.ptr
    %c2 = arith.constant 42 : i32
    %l2 = arith.constant 127 : i64
    %r2 = func.call @xor_kat(%k2, %c2, %n2, %p2, %l2, %x2) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base2 = arith.constant 48 : i64
    %code2 = arith.addi %base2, %r2 : i64
    %bad2 = arith.cmpi ne, %r2, %zero : i64
    %fresh2 = arith.cmpi eq, %acc2, %zero : i64
    %take2 = arith.andi %bad2, %fresh2 : i1
    %acc3 = arith.select %take2, %code2, %acc2 : i64
    return %acc3 : i64
  }

  func.func @test_chacha_poly1305_keygen() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %zero = arith.constant 0 : i64
    %k0 = llvm.mlir.addressof @key27 : !llvm.ptr
    %n0 = llvm.mlir.addressof @nonce28 : !llvm.ptr
    %x0 = llvm.mlir.addressof @otk29 : !llvm.ptr
    %r0 = func.call @keygen_kat(%k0, %n0, %x0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %base0 = arith.constant 16 : i64
    %code0 = arith.addi %base0, %r0 : i64
    %bad0 = arith.cmpi ne, %r0, %zero : i64
    %fresh0 = arith.cmpi eq, %acc0, %zero : i64
    %take0 = arith.andi %bad0, %fresh0 : i1
    %acc1 = arith.select %take0, %code0, %acc0 : i64
    %k1 = llvm.mlir.addressof @key30 : !llvm.ptr
    %n1 = llvm.mlir.addressof @nonce31 : !llvm.ptr
    %x1 = llvm.mlir.addressof @otk32 : !llvm.ptr
    %r1 = func.call @keygen_kat(%k1, %n1, %x1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %base1 = arith.constant 32 : i64
    %code1 = arith.addi %base1, %r1 : i64
    %bad1 = arith.cmpi ne, %r1, %zero : i64
    %fresh1 = arith.cmpi eq, %acc1, %zero : i64
    %take1 = arith.andi %bad1, %fresh1 : i1
    %acc2 = arith.select %take1, %code1, %acc1 : i64
    %k2 = llvm.mlir.addressof @key33 : !llvm.ptr
    %n2 = llvm.mlir.addressof @nonce34 : !llvm.ptr
    %x2 = llvm.mlir.addressof @otk35 : !llvm.ptr
    %r2 = func.call @keygen_kat(%k2, %n2, %x2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %base2 = arith.constant 48 : i64
    %code2 = arith.addi %base2, %r2 : i64
    %bad2 = arith.cmpi ne, %r2, %zero : i64
    %fresh2 = arith.cmpi eq, %acc2, %zero : i64
    %take2 = arith.andi %bad2, %fresh2 : i1
    %acc3 = arith.select %take2, %code2, %acc2 : i64
    return %acc3 : i64
  }

  // chacha20_xor over n bytes of zeros from counter c equals the
  // concatenated chacha20_block outputs c, c + 1, ...
  func.func private @lanes_one(%key: !llvm.ptr, %nonce: !llvm.ptr, %c: i32, %n: i64, %buf: !llvm.ptr, %ref: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%buf, %z, %n) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    llvm.call @chacha20_xor(%buf, %buf, %n, %key, %c, %nonce) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr) -> ()
    %one = arith.constant 1 : i32
    %e = scf.for %off = %c0 to %n step %c64 iter_args(%ctr = %c) -> (i32) : i64 {
      %rp = llvm.getelementptr %ref[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @chacha20_block(%rp, %key, %ctr, %nonce) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> ()
      %nx = arith.addi %ctr, %one : i32
      scf.yield %nx : i32
    }
    %d = llvm.call @memcmp(%buf, %ref, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %ok = arith.cmpi eq, %d, %z32 : i32
    return %ok : i1
  }

  func.func @test_chacha_lanes() -> i64 attributes {test.cases = "base,cpu-novex,cpu-legacy", test.pure} {
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x !llvm.array<1856 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %ref = llvm.alloca %one x !llvm.array<1856 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %key = llvm.mlir.addressof @key9 : !llvm.ptr
    %nonce = llvm.mlir.addressof @nonce1 : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    // 1793 = 3 x 512 + 256 + 1: three eight-block steps, one four-block
    // step and a one-byte tail; counter 2^32 - 5 wraps inside the first
    // step.
    %cw = arith.constant -5 : i32
    %n1 = arith.constant 1793 : i64
    %ok1 = func.call @lanes_one(%key, %nonce, %cw, %n1, %buf, %ref) : (!llvm.ptr, !llvm.ptr, i32, i64, !llvm.ptr, !llvm.ptr) -> i1
    %c7 = arith.constant 7 : i32
    %n2 = arith.constant 255 : i64
    %ok2 = func.call @lanes_one(%key, %nonce, %c7, %n2, %buf, %ref) : (!llvm.ptr, !llvm.ptr, i32, i64, !llvm.ptr, !llvm.ptr) -> i1
    %n3 = arith.constant 512 : i64
    %ok3 = func.call @lanes_one(%key, %nonce, %one, %n3, %buf, %ref) : (!llvm.ptr, !llvm.ptr, i32, i64, !llvm.ptr, !llvm.ptr) -> i1
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %r1 = arith.select %ok3, %c0, %c3 : i64
    %r2 = arith.select %ok2, %r1, %c2 : i64
    %r3 = arith.select %ok1, %r2, %c1 : i64
    return %r3 : i64
  }
}
