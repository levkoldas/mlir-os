// Poly1305 tests: RFC 8439 appendix A.3 vectors #1-#11 (including the
// reduction edge cases #5-#11), each in one update; vector #3 (375
// bytes) fed in uneven pieces through init/update/final; the state is
// wiped by final.  A failing vector i reports 16 (i + 1) + code.
module {
  llvm.func @poly1305_init(!llvm.ptr, !llvm.ptr)
  llvm.func @poly1305_update(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @poly1305_final(!llvm.ptr, !llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.mlir.global internal constant @key0("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg1("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag2("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key3("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\36\E5\F6\B5\C5\E0\60\70\F0\EF\CA\96\22\7A\86\3E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg4("\41\6E\79\20\73\75\62\6D\69\73\73\69\6F\6E\20\74\6F\20\74\68\65\20\49\45\54\46\20\69\6E\74\65\6E\64\65\64\20\62\79\20\74\68\65\20\43\6F\6E\74\72\69\62\75\74\6F\72\20\66\6F\72\20\70\75\62\6C\69\63\61\74\69\6F\6E\20\61\73\20\61\6C\6C\20\6F\72\20\70\61\72\74\20\6F\66\20\61\6E\20\49\45\54\46\20\49\6E\74\65\72\6E\65\74\2D\44\72\61\66\74\20\6F\72\20\52\46\43\20\61\6E\64\20\61\6E\79\20\73\74\61\74\65\6D\65\6E\74\20\6D\61\64\65\20\77\69\74\68\69\6E\20\74\68\65\20\63\6F\6E\74\65\78\74\20\6F\66\20\61\6E\20\49\45\54\46\20\61\63\74\69\76\69\74\79\20\69\73\20\63\6F\6E\73\69\64\65\72\65\64\20\61\6E\20\22\49\45\54\46\20\43\6F\6E\74\72\69\62\75\74\69\6F\6E\22\2E\20\53\75\63\68\20\73\74\61\74\65\6D\65\6E\74\73\20\69\6E\63\6C\75\64\65\20\6F\72\61\6C\20\73\74\61\74\65\6D\65\6E\74\73\20\69\6E\20\49\45\54\46\20\73\65\73\73\69\6F\6E\73\2C\20\61\73\20\77\65\6C\6C\20\61\73\20\77\72\69\74\74\65\6E\20\61\6E\64\20\65\6C\65\63\74\72\6F\6E\69\63\20\63\6F\6D\6D\75\6E\69\63\61\74\69\6F\6E\73\20\6D\61\64\65\20\61\74\20\61\6E\79\20\74\69\6D\65\20\6F\72\20\70\6C\61\63\65\2C\20\77\68\69\63\68\20\61\72\65\20\61\64\64\72\65\73\73\65\64\20\74\6F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag5("\36\E5\F6\B5\C5\E0\60\70\F0\EF\CA\96\22\7A\86\3E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key6("\36\E5\F6\B5\C5\E0\60\70\F0\EF\CA\96\22\7A\86\3E\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg7("\41\6E\79\20\73\75\62\6D\69\73\73\69\6F\6E\20\74\6F\20\74\68\65\20\49\45\54\46\20\69\6E\74\65\6E\64\65\64\20\62\79\20\74\68\65\20\43\6F\6E\74\72\69\62\75\74\6F\72\20\66\6F\72\20\70\75\62\6C\69\63\61\74\69\6F\6E\20\61\73\20\61\6C\6C\20\6F\72\20\70\61\72\74\20\6F\66\20\61\6E\20\49\45\54\46\20\49\6E\74\65\72\6E\65\74\2D\44\72\61\66\74\20\6F\72\20\52\46\43\20\61\6E\64\20\61\6E\79\20\73\74\61\74\65\6D\65\6E\74\20\6D\61\64\65\20\77\69\74\68\69\6E\20\74\68\65\20\63\6F\6E\74\65\78\74\20\6F\66\20\61\6E\20\49\45\54\46\20\61\63\74\69\76\69\74\79\20\69\73\20\63\6F\6E\73\69\64\65\72\65\64\20\61\6E\20\22\49\45\54\46\20\43\6F\6E\74\72\69\62\75\74\69\6F\6E\22\2E\20\53\75\63\68\20\73\74\61\74\65\6D\65\6E\74\73\20\69\6E\63\6C\75\64\65\20\6F\72\61\6C\20\73\74\61\74\65\6D\65\6E\74\73\20\69\6E\20\49\45\54\46\20\73\65\73\73\69\6F\6E\73\2C\20\61\73\20\77\65\6C\6C\20\61\73\20\77\72\69\74\74\65\6E\20\61\6E\64\20\65\6C\65\63\74\72\6F\6E\69\63\20\63\6F\6D\6D\75\6E\69\63\61\74\69\6F\6E\73\20\6D\61\64\65\20\61\74\20\61\6E\79\20\74\69\6D\65\20\6F\72\20\70\6C\61\63\65\2C\20\77\68\69\63\68\20\61\72\65\20\61\64\64\72\65\73\73\65\64\20\74\6F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag8("\F3\47\7E\7C\D9\54\17\AF\89\A6\B8\79\4C\31\0C\F0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key9("\1C\92\40\A5\EB\55\D3\8A\F3\33\88\86\04\F6\B5\F0\47\39\17\C1\40\2B\80\09\9D\CA\5C\BC\20\70\75\C0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg10("\27\54\77\61\73\20\62\72\69\6C\6C\69\67\2C\20\61\6E\64\20\74\68\65\20\73\6C\69\74\68\79\20\74\6F\76\65\73\0A\44\69\64\20\67\79\72\65\20\61\6E\64\20\67\69\6D\62\6C\65\20\69\6E\20\74\68\65\20\77\61\62\65\3A\0A\41\6C\6C\20\6D\69\6D\73\79\20\77\65\72\65\20\74\68\65\20\62\6F\72\6F\67\6F\76\65\73\2C\0A\41\6E\64\20\74\68\65\20\6D\6F\6D\65\20\72\61\74\68\73\20\6F\75\74\67\72\61\62\65\2E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag11("\45\41\66\9A\7E\AA\EE\61\E7\08\DC\7C\BC\C5\EB\62") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key12("\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg13("\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag14("\03\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key15("\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg16("\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag17("\03\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key18("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg19("\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\F0\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\11\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag20("\05\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key21("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg22("\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FB\FE\FE\FE\FE\FE\FE\FE\FE\FE\FE\FE\FE\FE\FE\FE\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag23("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key24("\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg25("\FD\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag26("\FA\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key27("\01\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg28("\E3\35\94\D7\50\5E\43\B9\00\00\00\00\00\00\00\00\33\94\D7\50\5E\43\79\CD\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag29("\14\00\00\00\00\00\00\00\55\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @key30("\01\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg31("\E3\35\94\D7\50\5E\43\B9\00\00\00\00\00\00\00\00\33\94\D7\50\5E\43\79\CD\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tag32("\13\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}

  func.func private @mac_kat(%key: !llvm.ptr, %msg: !llvm.ptr, %len: i64, %exp: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i32
    %tag = llvm.alloca %one x !llvm.array<17 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %t1 = llvm.getelementptr %tag[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %sz = layout.size @poly1305_state
    %st = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @poly1305_init(%st, %key) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @poly1305_update(%st, %msg, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_final(%st, %t1) : (!llvm.ptr, !llvm.ptr) -> ()
    %c16 = arith.constant 16 : i64
    %d = llvm.call @memcmp(%t1, %exp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %bad = arith.cmpi ne, %d, %z : i32
    %r = arith.extui %bad : i1 to i64
    return %r : i64
  }

  func.func @test_poly1305_rfc8439() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %zero = arith.constant 0 : i64
    %k0 = llvm.mlir.addressof @key0 : !llvm.ptr
    %m0 = llvm.mlir.addressof @msg1 : !llvm.ptr
    %x0 = llvm.mlir.addressof @tag2 : !llvm.ptr
    %l0 = arith.constant 64 : i64
    %r0 = func.call @mac_kat(%k0, %m0, %l0, %x0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base0 = arith.constant 16 : i64
    %code0 = arith.addi %base0, %r0 : i64
    %bad0 = arith.cmpi ne, %r0, %zero : i64
    %fresh0 = arith.cmpi eq, %acc0, %zero : i64
    %take0 = arith.andi %bad0, %fresh0 : i1
    %acc1 = arith.select %take0, %code0, %acc0 : i64
    %k1 = llvm.mlir.addressof @key3 : !llvm.ptr
    %m1 = llvm.mlir.addressof @msg4 : !llvm.ptr
    %x1 = llvm.mlir.addressof @tag5 : !llvm.ptr
    %l1 = arith.constant 375 : i64
    %r1 = func.call @mac_kat(%k1, %m1, %l1, %x1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base1 = arith.constant 32 : i64
    %code1 = arith.addi %base1, %r1 : i64
    %bad1 = arith.cmpi ne, %r1, %zero : i64
    %fresh1 = arith.cmpi eq, %acc1, %zero : i64
    %take1 = arith.andi %bad1, %fresh1 : i1
    %acc2 = arith.select %take1, %code1, %acc1 : i64
    %k2 = llvm.mlir.addressof @key6 : !llvm.ptr
    %m2 = llvm.mlir.addressof @msg7 : !llvm.ptr
    %x2 = llvm.mlir.addressof @tag8 : !llvm.ptr
    %l2 = arith.constant 375 : i64
    %r2 = func.call @mac_kat(%k2, %m2, %l2, %x2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base2 = arith.constant 48 : i64
    %code2 = arith.addi %base2, %r2 : i64
    %bad2 = arith.cmpi ne, %r2, %zero : i64
    %fresh2 = arith.cmpi eq, %acc2, %zero : i64
    %take2 = arith.andi %bad2, %fresh2 : i1
    %acc3 = arith.select %take2, %code2, %acc2 : i64
    %k3 = llvm.mlir.addressof @key9 : !llvm.ptr
    %m3 = llvm.mlir.addressof @msg10 : !llvm.ptr
    %x3 = llvm.mlir.addressof @tag11 : !llvm.ptr
    %l3 = arith.constant 127 : i64
    %r3 = func.call @mac_kat(%k3, %m3, %l3, %x3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base3 = arith.constant 64 : i64
    %code3 = arith.addi %base3, %r3 : i64
    %bad3 = arith.cmpi ne, %r3, %zero : i64
    %fresh3 = arith.cmpi eq, %acc3, %zero : i64
    %take3 = arith.andi %bad3, %fresh3 : i1
    %acc4 = arith.select %take3, %code3, %acc3 : i64
    %k4 = llvm.mlir.addressof @key12 : !llvm.ptr
    %m4 = llvm.mlir.addressof @msg13 : !llvm.ptr
    %x4 = llvm.mlir.addressof @tag14 : !llvm.ptr
    %l4 = arith.constant 16 : i64
    %r4 = func.call @mac_kat(%k4, %m4, %l4, %x4) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base4 = arith.constant 80 : i64
    %code4 = arith.addi %base4, %r4 : i64
    %bad4 = arith.cmpi ne, %r4, %zero : i64
    %fresh4 = arith.cmpi eq, %acc4, %zero : i64
    %take4 = arith.andi %bad4, %fresh4 : i1
    %acc5 = arith.select %take4, %code4, %acc4 : i64
    %k5 = llvm.mlir.addressof @key15 : !llvm.ptr
    %m5 = llvm.mlir.addressof @msg16 : !llvm.ptr
    %x5 = llvm.mlir.addressof @tag17 : !llvm.ptr
    %l5 = arith.constant 16 : i64
    %r5 = func.call @mac_kat(%k5, %m5, %l5, %x5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base5 = arith.constant 96 : i64
    %code5 = arith.addi %base5, %r5 : i64
    %bad5 = arith.cmpi ne, %r5, %zero : i64
    %fresh5 = arith.cmpi eq, %acc5, %zero : i64
    %take5 = arith.andi %bad5, %fresh5 : i1
    %acc6 = arith.select %take5, %code5, %acc5 : i64
    %k6 = llvm.mlir.addressof @key18 : !llvm.ptr
    %m6 = llvm.mlir.addressof @msg19 : !llvm.ptr
    %x6 = llvm.mlir.addressof @tag20 : !llvm.ptr
    %l6 = arith.constant 48 : i64
    %r6 = func.call @mac_kat(%k6, %m6, %l6, %x6) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base6 = arith.constant 112 : i64
    %code6 = arith.addi %base6, %r6 : i64
    %bad6 = arith.cmpi ne, %r6, %zero : i64
    %fresh6 = arith.cmpi eq, %acc6, %zero : i64
    %take6 = arith.andi %bad6, %fresh6 : i1
    %acc7 = arith.select %take6, %code6, %acc6 : i64
    %k7 = llvm.mlir.addressof @key21 : !llvm.ptr
    %m7 = llvm.mlir.addressof @msg22 : !llvm.ptr
    %x7 = llvm.mlir.addressof @tag23 : !llvm.ptr
    %l7 = arith.constant 48 : i64
    %r7 = func.call @mac_kat(%k7, %m7, %l7, %x7) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base7 = arith.constant 128 : i64
    %code7 = arith.addi %base7, %r7 : i64
    %bad7 = arith.cmpi ne, %r7, %zero : i64
    %fresh7 = arith.cmpi eq, %acc7, %zero : i64
    %take7 = arith.andi %bad7, %fresh7 : i1
    %acc8 = arith.select %take7, %code7, %acc7 : i64
    %k8 = llvm.mlir.addressof @key24 : !llvm.ptr
    %m8 = llvm.mlir.addressof @msg25 : !llvm.ptr
    %x8 = llvm.mlir.addressof @tag26 : !llvm.ptr
    %l8 = arith.constant 16 : i64
    %r8 = func.call @mac_kat(%k8, %m8, %l8, %x8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base8 = arith.constant 144 : i64
    %code8 = arith.addi %base8, %r8 : i64
    %bad8 = arith.cmpi ne, %r8, %zero : i64
    %fresh8 = arith.cmpi eq, %acc8, %zero : i64
    %take8 = arith.andi %bad8, %fresh8 : i1
    %acc9 = arith.select %take8, %code8, %acc8 : i64
    %k9 = llvm.mlir.addressof @key27 : !llvm.ptr
    %m9 = llvm.mlir.addressof @msg28 : !llvm.ptr
    %x9 = llvm.mlir.addressof @tag29 : !llvm.ptr
    %l9 = arith.constant 64 : i64
    %r9 = func.call @mac_kat(%k9, %m9, %l9, %x9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base9 = arith.constant 160 : i64
    %code9 = arith.addi %base9, %r9 : i64
    %bad9 = arith.cmpi ne, %r9, %zero : i64
    %fresh9 = arith.cmpi eq, %acc9, %zero : i64
    %take9 = arith.andi %bad9, %fresh9 : i1
    %acc10 = arith.select %take9, %code9, %acc9 : i64
    %k10 = llvm.mlir.addressof @key30 : !llvm.ptr
    %m10 = llvm.mlir.addressof @msg31 : !llvm.ptr
    %x10 = llvm.mlir.addressof @tag32 : !llvm.ptr
    %l10 = arith.constant 48 : i64
    %r10 = func.call @mac_kat(%k10, %m10, %l10, %x10) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base10 = arith.constant 176 : i64
    %code10 = arith.addi %base10, %r10 : i64
    %bad10 = arith.cmpi ne, %r10, %zero : i64
    %fresh10 = arith.cmpi eq, %acc10, %zero : i64
    %take10 = arith.andi %bad10, %fresh10 : i1
    %acc11 = arith.select %take10, %code10, %acc10 : i64
    return %acc11 : i64
  }

  func.func @test_poly1305_streaming() -> i64 attributes {test.pure} {
    %one = arith.constant 1 : i32
    %sz = layout.size @poly1305_state
    %st = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tag = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %zeros = llvm.alloca %sz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %k = llvm.mlir.addressof @key6 : !llvm.ptr
    %m = llvm.mlir.addressof @msg7 : !llvm.ptr
    %x = llvm.mlir.addressof @tag8 : !llvm.ptr
    llvm.call @poly1305_init(%st, %k) : (!llvm.ptr, !llvm.ptr) -> ()
    // Pieces 1, 15, 17, 100, 0, 242 = 375 bytes.
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c33 = arith.constant 33 : i64
    %c100 = arith.constant 100 : i64
    %c133 = arith.constant 133 : i64
    %c242 = arith.constant 242 : i64
    %p1 = llvm.getelementptr %m[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %p16 = llvm.getelementptr %m[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %p33 = llvm.getelementptr %m[33] : (!llvm.ptr) -> !llvm.ptr, i8
    %p133 = llvm.getelementptr %m[133] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @poly1305_update(%st, %m, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_update(%st, %p1, %c15) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_update(%st, %p16, %c17) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_update(%st, %p33, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_update(%st, %p133, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_update(%st, %p133, %c242) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_final(%st, %tag) : (!llvm.ptr, !llvm.ptr) -> ()
    %d = llvm.call @memcmp(%tag, %x, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z8 = arith.constant 0 : i8
    "llvm.intr.memset"(%zeros, %z8, %sz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %w = llvm.call @memcmp(%st, %zeros, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %b1 = arith.cmpi ne, %d, %z : i32
    %b2 = arith.cmpi ne, %w, %z : i32
    %c2 = arith.constant 2 : i64
    %r2 = arith.select %b2, %c2, %c0 : i64
    %r1 = arith.select %b1, %c1, %r2 : i64
    return %r1 : i64
  }

  // The AVX2 four-lane path (updates of 256 bytes or more) against tags
  // computed on the host with exact integer arithmetic (Python, the
  // RFC 8439 section 2.5.1 definition): key 00..1f over 4099 bytes
  // (7 i + 3) mod 256 in one update (1), in pieces of 15 bytes, which never
  // reach the lanes (2), and as 1000 + 2000 + 1099 bytes, where lanes start
  // from a nonzero h behind a pending partial block (3); key ff..ff (r with
  // every clamped bit set) over 4096 bytes ff, the largest limbs (4).
  llvm.mlir.global internal constant @ltag1("\2C\17\89\91\08\90\5B\B0\B2\49\EB\DC\6B\01\E1\D4") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ltag2("\28\27\27\9B\4C\1D\3E\6B\93\28\62\38\19\9E\13\1A") {addr_space = 0 : i32}

  func.func private @long_tag(%key: !llvm.ptr, %m: !llvm.ptr, %len: i64, %piece: i64, %exp: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %one = arith.constant 1 : i32
    %tag = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %sz = layout.size @poly1305_state
    %st = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @poly1305_init(%st, %key) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %off = %c0 to %len step %piece : i64 {
      %left = arith.subi %len, %off : i64
      %short = arith.cmpi ult, %left, %piece : i64
      %n = arith.select %short, %left, %piece : i64
      %p = llvm.getelementptr %m[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @poly1305_update(%st, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    llvm.call @poly1305_final(%st, %tag) : (!llvm.ptr, !llvm.ptr) -> ()
    %d = llvm.call @memcmp(%tag, %exp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %ok = arith.cmpi eq, %d, %z : i32
    return %ok : i1
  }

  func.func @test_poly1305_long() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c1000 = arith.constant 1000 : i64
    %c2000 = arith.constant 2000 : i64
    %c4096 = arith.constant 4096 : i64
    %c4099 = arith.constant 4099 : i64
    %c4112 = arith.constant 4112 : i64
    %one = arith.constant 1 : i32
    %buf = llvm.call @alloc_zeroed(%c4112) : (i64) -> !llvm.ptr
    %key = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %b = arith.trunci %i : i64 to i8
      %p = llvm.getelementptr %key[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    scf.for %i = %c0 to %c4099 step %c1 : i64 {
      %a = arith.muli %i, %c7 : i64
      %v = arith.addi %a, %c3 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %t1 = llvm.mlir.addressof @ltag1 : !llvm.ptr
    %ok1 = func.call @long_tag(%key, %buf, %c4099, %c4099, %t1) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %ok2 = func.call @long_tag(%key, %buf, %c4099, %c15, %t1) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i1
    // 1000 + 2000 + 1099: the second and third updates start mid-block.
    %sz = layout.size @poly1305_state
    %st = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tag = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    llvm.call @poly1305_init(%st, %key) : (!llvm.ptr, !llvm.ptr) -> ()
    %p1 = llvm.getelementptr %buf[1000] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %buf[3000] : (!llvm.ptr) -> !llvm.ptr, i8
    %c1099 = arith.constant 1099 : i64
    llvm.call @poly1305_update(%st, %buf, %c1000) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_update(%st, %p1, %c2000) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_update(%st, %p2, %c1099) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_final(%st, %tag) : (!llvm.ptr, !llvm.ptr) -> ()
    %c16 = arith.constant 16 : i64
    %d3 = llvm.call @memcmp(%tag, %t1, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %ok3 = arith.cmpi eq, %d3, %z : i32
    %ff = arith.constant -1 : i8
    "llvm.intr.memset"(%buf, %ff, %c4112) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memset"(%key, %ff, %c32) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %t2 = llvm.mlir.addressof @ltag2 : !llvm.ptr
    %ok4 = func.call @long_tag(%key, %buf, %c4096, %c4096, %t2) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i1
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %r4 = arith.select %ok4, %c0, %c4 : i64
    %r3 = arith.select %ok3, %r4, %c3 : i64
    %r2 = arith.select %ok2, %r3, %c2 : i64
    %r1 = arith.select %ok1, %r2, %c1 : i64
    return %r1 : i64
  }
}
