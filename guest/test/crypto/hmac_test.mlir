// Known-answer tests for crypto/hmac (HMAC-SHA256/384, HKDF-SHA256/384).  Each test returns the 1-based index of the first
// failing check, 0 when all pass.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @hmac_sha256(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @hkdf_sha256(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @hkdf_expand(i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @hkdf_extract(i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @hmac_sha384(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  // RFC 4231 test cases 1, 2, 6 for HMAC-SHA-384.
  llvm.mlir.global internal constant @hmac_sha384_tc1("\AF\D0\39\44\D8\48\95\62\6B\08\25\F4\AB\46\90\7F\15\F9\DA\DB\E4\10\1E\C6\82\AA\03\4C\7C\EB\C5\9C\FA\EA\9E\A9\07\6E\DE\7F\4A\F1\52\E8\B2\FA\9C\B6") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hmac_sha384_tc2("\AF\45\D2\E3\76\48\40\31\61\7F\78\D2\B5\8A\6B\1B\9C\7E\F4\64\F5\A0\1B\47\E4\2E\C3\73\63\22\44\5E\8E\22\40\CA\5E\69\E2\C7\8B\32\39\EC\FA\B2\16\49") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hmac_sha384_tc6("\4E\CE\08\44\85\81\3E\90\88\D2\C6\3A\04\1B\C5\B4\4F\9E\F1\01\2A\2B\58\8F\3C\D1\1F\05\03\3A\C4\C6\0C\2E\F6\AB\40\30\FE\82\96\24\8D\F1\63\F4\49\52") {addr_space = 0 : i32}
  // HKDF-SHA384 over the RFC 5869 test case 1 inputs (no RFC publishes
  // SHA-384 outputs): PRK and 42-byte OKM from Python `cryptography` HKDF.
  llvm.mlir.global internal constant @hkdf384_prk("\70\4B\39\99\07\79\CE\1D\C5\48\05\2C\7D\C3\9F\30\35\70\DD\13\FB\39\F7\AC\C5\64\68\0B\EF\80\E8\DE\C7\0E\E9\A7\E1\F3\E2\93\EF\68\EC\EB\07\2A\5A\DE") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf384_okm("\9B\50\97\A8\60\38\B8\05\30\90\76\A4\4B\3A\9F\38\06\3E\25\B5\16\DC\BF\36\9F\39\4C\FA\B4\36\85\F7\48\B6\45\77\63\E4\F0\20\4F\C5") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc1_key("\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc1_data("\48\69\20\54\68\65\72\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hmac_sha256_tc1("\B0\34\4C\61\D8\DB\38\53\5C\A8\AF\CE\AF\0B\F1\2B\88\1D\C2\00\C9\83\3D\A7\26\E9\37\6C\2E\32\CF\F7") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc2_key("\4A\65\66\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc2_data("\77\68\61\74\20\64\6F\20\79\61\20\77\61\6E\74\20\66\6F\72\20\6E\6F\74\68\69\6E\67\3F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hmac_sha256_tc2("\5B\DC\C1\46\BF\60\75\4E\6A\04\24\26\08\95\75\C7\5A\00\3F\08\9D\27\39\83\9D\EC\58\B9\64\EC\38\43") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc3_key("\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc3_data("\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD\DD") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hmac_sha256_tc3("\77\3E\A9\1E\36\80\0E\46\85\4D\B8\EB\D0\91\81\A7\29\59\09\8B\3E\F8\C1\22\D9\63\55\14\CE\D5\65\FE") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc4_key("\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc4_data("\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD\CD") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hmac_sha256_tc4("\82\55\8A\38\9A\44\3C\0E\A4\CC\81\98\99\F2\08\3A\85\F0\FA\A3\E5\78\F8\07\7A\2E\3F\F4\67\29\66\5B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc6_key("\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc6_data("\54\65\73\74\20\55\73\69\6E\67\20\4C\61\72\67\65\72\20\54\68\61\6E\20\42\6C\6F\63\6B\2D\53\69\7A\65\20\4B\65\79\20\2D\20\48\61\73\68\20\4B\65\79\20\46\69\72\73\74") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hmac_sha256_tc6("\60\E4\31\59\1E\E0\B6\7F\0D\8A\26\AA\CB\F5\B7\7F\8E\0B\C6\21\37\28\C5\14\05\46\04\0F\0E\E3\7F\54") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc7_key("\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA\AA") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tc7_data("\54\68\69\73\20\69\73\20\61\20\74\65\73\74\20\75\73\69\6E\67\20\61\20\6C\61\72\67\65\72\20\74\68\61\6E\20\62\6C\6F\63\6B\2D\73\69\7A\65\20\6B\65\79\20\61\6E\64\20\61\20\6C\61\72\67\65\72\20\74\68\61\6E\20\62\6C\6F\63\6B\2D\73\69\7A\65\20\64\61\74\61\2E\20\54\68\65\20\6B\65\79\20\6E\65\65\64\73\20\74\6F\20\62\65\20\68\61\73\68\65\64\20\62\65\66\6F\72\65\20\62\65\69\6E\67\20\75\73\65\64\20\62\79\20\74\68\65\20\48\4D\41\43\20\61\6C\67\6F\72\69\74\68\6D\2E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hmac_sha256_tc7("\9B\09\FF\A7\1B\94\2F\CB\27\63\5F\BC\D5\B0\E9\44\BF\DC\63\64\4F\07\13\93\8A\7F\51\53\5C\3A\35\E2") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf1_ikm("\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf1_salt("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf1_info("\F0\F1\F2\F3\F4\F5\F6\F7\F8\F9") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf1_okm("\3C\B2\5F\25\FA\AC\D5\7A\90\43\4F\64\D0\36\2F\2A\2D\2D\0A\90\CF\1A\5A\4C\5D\B0\2D\56\EC\C4\C5\BF\34\00\72\08\D5\B8\87\18\58\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf2_ikm("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F\20\21\22\23\24\25\26\27\28\29\2A\2B\2C\2D\2E\2F\30\31\32\33\34\35\36\37\38\39\3A\3B\3C\3D\3E\3F\40\41\42\43\44\45\46\47\48\49\4A\4B\4C\4D\4E\4F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf2_salt("\60\61\62\63\64\65\66\67\68\69\6A\6B\6C\6D\6E\6F\70\71\72\73\74\75\76\77\78\79\7A\7B\7C\7D\7E\7F\80\81\82\83\84\85\86\87\88\89\8A\8B\8C\8D\8E\8F\90\91\92\93\94\95\96\97\98\99\9A\9B\9C\9D\9E\9F\A0\A1\A2\A3\A4\A5\A6\A7\A8\A9\AA\AB\AC\AD\AE\AF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf2_info("\B0\B1\B2\B3\B4\B5\B6\B7\B8\B9\BA\BB\BC\BD\BE\BF\C0\C1\C2\C3\C4\C5\C6\C7\C8\C9\CA\CB\CC\CD\CE\CF\D0\D1\D2\D3\D4\D5\D6\D7\D8\D9\DA\DB\DC\DD\DE\DF\E0\E1\E2\E3\E4\E5\E6\E7\E8\E9\EA\EB\EC\ED\EE\EF\F0\F1\F2\F3\F4\F5\F6\F7\F8\F9\FA\FB\FC\FD\FE\FF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf2_okm("\B1\1E\39\8D\C8\03\27\A1\C8\E7\F7\8C\59\6A\49\34\4F\01\2E\DA\2D\4E\FA\D8\A0\50\CC\4C\19\AF\A9\7C\59\04\5A\99\CA\C7\82\72\71\CB\41\C6\5E\59\0E\09\DA\32\75\60\0C\2F\09\B8\36\77\93\A9\AC\A3\DB\71\CC\30\C5\81\79\EC\3E\87\C1\4C\01\D5\C1\F3\43\4F\1D\87") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf3_ikm("\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf3_salt("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf3_info("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @hkdf3_okm("\8D\A4\E7\75\A5\63\C1\8F\71\5F\80\2A\06\3C\5A\31\B8\A1\1F\5C\5E\E1\87\9E\C3\45\4E\5F\3C\73\8D\2D\9D\20\13\95\FA\A4\B6\1A\96\C8") {addr_space = 0 : i32}

  // RFC 4231 HMAC-SHA256 test cases 1, 2, 3, 4, 6, 7.
  func.func @test_hmac_sha256_rfc4231() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %t2k = arith.constant 64 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %t3a = llvm.mlir.addressof @tc1_key : !llvm.ptr
    %t4a = llvm.mlir.addressof @tc1_data : !llvm.ptr
    %t5k = arith.constant 20 : i64
    %t6k = arith.constant 8 : i64
    func.call @hmac_sha256(%t1out, %t3a, %t5k, %t4a, %t6k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t7a = llvm.mlir.addressof @hmac_sha256_tc1 : !llvm.ptr
    %t8n = arith.constant 32 : i64
    %t9r = llvm.call @memcmp(%t1out, %t7a, %t8n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t10c = arith.cmpi eq, %t9r, %z32 : i32
    %t11idx = arith.constant 1 : i64
    %t12z = arith.cmpi eq, %fail0, %c0 : i64
    %t13nok = arith.xori %t10c, %true : i1
    %t14b = arith.andi %t12z, %t13nok : i1
    %t15fail = arith.select %t14b, %t11idx, %fail0 : i64
    %t16a = llvm.mlir.addressof @tc2_key : !llvm.ptr
    %t17a = llvm.mlir.addressof @tc2_data : !llvm.ptr
    %t18k = arith.constant 4 : i64
    %t19k = arith.constant 28 : i64
    func.call @hmac_sha256(%t1out, %t16a, %t18k, %t17a, %t19k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t20a = llvm.mlir.addressof @hmac_sha256_tc2 : !llvm.ptr
    %t21n = arith.constant 32 : i64
    %t22r = llvm.call @memcmp(%t1out, %t20a, %t21n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t23c = arith.cmpi eq, %t22r, %z32 : i32
    %t24idx = arith.constant 2 : i64
    %t25z = arith.cmpi eq, %t15fail, %c0 : i64
    %t26nok = arith.xori %t23c, %true : i1
    %t27b = arith.andi %t25z, %t26nok : i1
    %t28fail = arith.select %t27b, %t24idx, %t15fail : i64
    %t29a = llvm.mlir.addressof @tc3_key : !llvm.ptr
    %t30a = llvm.mlir.addressof @tc3_data : !llvm.ptr
    %t31k = arith.constant 20 : i64
    %t32k = arith.constant 50 : i64
    func.call @hmac_sha256(%t1out, %t29a, %t31k, %t30a, %t32k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t33a = llvm.mlir.addressof @hmac_sha256_tc3 : !llvm.ptr
    %t34n = arith.constant 32 : i64
    %t35r = llvm.call @memcmp(%t1out, %t33a, %t34n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t36c = arith.cmpi eq, %t35r, %z32 : i32
    %t37idx = arith.constant 3 : i64
    %t38z = arith.cmpi eq, %t28fail, %c0 : i64
    %t39nok = arith.xori %t36c, %true : i1
    %t40b = arith.andi %t38z, %t39nok : i1
    %t41fail = arith.select %t40b, %t37idx, %t28fail : i64
    %t42a = llvm.mlir.addressof @tc4_key : !llvm.ptr
    %t43a = llvm.mlir.addressof @tc4_data : !llvm.ptr
    %t44k = arith.constant 25 : i64
    %t45k = arith.constant 50 : i64
    func.call @hmac_sha256(%t1out, %t42a, %t44k, %t43a, %t45k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t46a = llvm.mlir.addressof @hmac_sha256_tc4 : !llvm.ptr
    %t47n = arith.constant 32 : i64
    %t48r = llvm.call @memcmp(%t1out, %t46a, %t47n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t49c = arith.cmpi eq, %t48r, %z32 : i32
    %t50idx = arith.constant 4 : i64
    %t51z = arith.cmpi eq, %t41fail, %c0 : i64
    %t52nok = arith.xori %t49c, %true : i1
    %t53b = arith.andi %t51z, %t52nok : i1
    %t54fail = arith.select %t53b, %t50idx, %t41fail : i64
    %t55a = llvm.mlir.addressof @tc6_key : !llvm.ptr
    %t56a = llvm.mlir.addressof @tc6_data : !llvm.ptr
    %t57k = arith.constant 131 : i64
    %t58k = arith.constant 54 : i64
    func.call @hmac_sha256(%t1out, %t55a, %t57k, %t56a, %t58k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t59a = llvm.mlir.addressof @hmac_sha256_tc6 : !llvm.ptr
    %t60n = arith.constant 32 : i64
    %t61r = llvm.call @memcmp(%t1out, %t59a, %t60n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t62c = arith.cmpi eq, %t61r, %z32 : i32
    %t63idx = arith.constant 5 : i64
    %t64z = arith.cmpi eq, %t54fail, %c0 : i64
    %t65nok = arith.xori %t62c, %true : i1
    %t66b = arith.andi %t64z, %t65nok : i1
    %t67fail = arith.select %t66b, %t63idx, %t54fail : i64
    %t68a = llvm.mlir.addressof @tc7_key : !llvm.ptr
    %t69a = llvm.mlir.addressof @tc7_data : !llvm.ptr
    %t70k = arith.constant 131 : i64
    %t71k = arith.constant 152 : i64
    func.call @hmac_sha256(%t1out, %t68a, %t70k, %t69a, %t71k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t72a = llvm.mlir.addressof @hmac_sha256_tc7 : !llvm.ptr
    %t73n = arith.constant 32 : i64
    %t74r = llvm.call @memcmp(%t1out, %t72a, %t73n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t75c = arith.cmpi eq, %t74r, %z32 : i32
    %t76idx = arith.constant 6 : i64
    %t77z = arith.cmpi eq, %t67fail, %c0 : i64
    %t78nok = arith.xori %t75c, %true : i1
    %t79b = arith.andi %t77z, %t78nok : i1
    %t80fail = arith.select %t79b, %t76idx, %t67fail : i64
    return %t80fail : i64
  }

  // RFC 5869 appendix A test cases 1-3 (HKDF-SHA256); L = 8161 > 255 * 32 is rejected.
  func.func @test_hmac_hkdf_rfc5869() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %t2k = arith.constant 96 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %t4k = arith.constant 42 : i64
    %t5a = llvm.mlir.addressof @hkdf1_salt : !llvm.ptr
    %t6k = arith.constant 13 : i64
    %t7a = llvm.mlir.addressof @hkdf1_ikm : !llvm.ptr
    %t8k = arith.constant 22 : i64
    %t9a = llvm.mlir.addressof @hkdf1_info : !llvm.ptr
    %t10k = arith.constant 10 : i64
    %t3r = func.call @hkdf_sha256(%t1out, %t4k, %t5a, %t6k, %t7a, %t8k, %t9a, %t10k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %t12k = arith.constant 42 : i64
    %t11c = arith.cmpi eq, %t3r, %t12k : i64
    %t13idx = arith.constant 1 : i64
    %t14z = arith.cmpi eq, %fail0, %c0 : i64
    %t15nok = arith.xori %t11c, %true : i1
    %t16b = arith.andi %t14z, %t15nok : i1
    %t17fail = arith.select %t16b, %t13idx, %fail0 : i64
    %t18a = llvm.mlir.addressof @hkdf1_okm : !llvm.ptr
    %t19n = arith.constant 42 : i64
    %t20r = llvm.call @memcmp(%t1out, %t18a, %t19n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t21c = arith.cmpi eq, %t20r, %z32 : i32
    %t22idx = arith.constant 2 : i64
    %t23z = arith.cmpi eq, %t17fail, %c0 : i64
    %t24nok = arith.xori %t21c, %true : i1
    %t25b = arith.andi %t23z, %t24nok : i1
    %t26fail = arith.select %t25b, %t22idx, %t17fail : i64
    %t28k = arith.constant 82 : i64
    %t29a = llvm.mlir.addressof @hkdf2_salt : !llvm.ptr
    %t30k = arith.constant 80 : i64
    %t31a = llvm.mlir.addressof @hkdf2_ikm : !llvm.ptr
    %t32k = arith.constant 80 : i64
    %t33a = llvm.mlir.addressof @hkdf2_info : !llvm.ptr
    %t34k = arith.constant 80 : i64
    %t27r = func.call @hkdf_sha256(%t1out, %t28k, %t29a, %t30k, %t31a, %t32k, %t33a, %t34k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %t36k = arith.constant 82 : i64
    %t35c = arith.cmpi eq, %t27r, %t36k : i64
    %t37idx = arith.constant 3 : i64
    %t38z = arith.cmpi eq, %t26fail, %c0 : i64
    %t39nok = arith.xori %t35c, %true : i1
    %t40b = arith.andi %t38z, %t39nok : i1
    %t41fail = arith.select %t40b, %t37idx, %t26fail : i64
    %t42a = llvm.mlir.addressof @hkdf2_okm : !llvm.ptr
    %t43n = arith.constant 82 : i64
    %t44r = llvm.call @memcmp(%t1out, %t42a, %t43n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t45c = arith.cmpi eq, %t44r, %z32 : i32
    %t46idx = arith.constant 4 : i64
    %t47z = arith.cmpi eq, %t41fail, %c0 : i64
    %t48nok = arith.xori %t45c, %true : i1
    %t49b = arith.andi %t47z, %t48nok : i1
    %t50fail = arith.select %t49b, %t46idx, %t41fail : i64
    %t52k = arith.constant 42 : i64
    %t53a = llvm.mlir.addressof @hkdf3_salt : !llvm.ptr
    %t54k = arith.constant 0 : i64
    %t55a = llvm.mlir.addressof @hkdf3_ikm : !llvm.ptr
    %t56k = arith.constant 22 : i64
    %t57a = llvm.mlir.addressof @hkdf3_info : !llvm.ptr
    %t58k = arith.constant 0 : i64
    %t51r = func.call @hkdf_sha256(%t1out, %t52k, %t53a, %t54k, %t55a, %t56k, %t57a, %t58k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %t60k = arith.constant 42 : i64
    %t59c = arith.cmpi eq, %t51r, %t60k : i64
    %t61idx = arith.constant 5 : i64
    %t62z = arith.cmpi eq, %t50fail, %c0 : i64
    %t63nok = arith.xori %t59c, %true : i1
    %t64b = arith.andi %t62z, %t63nok : i1
    %t65fail = arith.select %t64b, %t61idx, %t50fail : i64
    %t66a = llvm.mlir.addressof @hkdf3_okm : !llvm.ptr
    %t67n = arith.constant 42 : i64
    %t68r = llvm.call @memcmp(%t1out, %t66a, %t67n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t69c = arith.cmpi eq, %t68r, %z32 : i32
    %t70idx = arith.constant 6 : i64
    %t71z = arith.cmpi eq, %t65fail, %c0 : i64
    %t72nok = arith.xori %t69c, %true : i1
    %t73b = arith.andi %t71z, %t72nok : i1
    %t74fail = arith.select %t73b, %t70idx, %t65fail : i64
    %t76k = arith.constant 8161 : i64
    %t77a = llvm.mlir.addressof @hkdf1_ikm : !llvm.ptr
    %t78a = llvm.mlir.addressof @hkdf1_info : !llvm.ptr
    %t79k = arith.constant 10 : i64
    %t75hl = arith.constant 32 : i64
    %t75r = func.call @hkdf_expand(%t75hl, %t1out, %t76k, %t77a, %t78a, %t79k) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %t81k = arith.constant -1 : i64
    %t80c = arith.cmpi eq, %t75r, %t81k : i64
    %t82idx = arith.constant 7 : i64
    %t83z = arith.cmpi eq, %t74fail, %c0 : i64
    %t84nok = arith.xori %t80c, %true : i1
    %t85b = arith.andi %t83z, %t84nok : i1
    %t86fail = arith.select %t85b, %t82idx, %t74fail : i64
    return %t86fail : i64
  }

  // RFC 4231 HMAC-SHA384 test cases 1, 2 and 6 (key longer than the block).
  func.func @test_hmac_sha384_rfc4231() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c28 = arith.constant 28 : i64
    %c48 = arith.constant 48 : i64
    %c54 = arith.constant 54 : i64
    %c131 = arith.constant 131 : i64
    %out = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %k1 = llvm.mlir.addressof @tc1_key : !llvm.ptr
    %d1 = llvm.mlir.addressof @tc1_data : !llvm.ptr
    %e1 = llvm.mlir.addressof @hmac_sha384_tc1 : !llvm.ptr
    func.call @hmac_sha384(%out, %k1, %c20, %d1, %c8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %a1_eq = func.call @t_memeq(%out, %e1, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect(%c0, %a1_eq, %c1) : (i64, i1, i64) -> i64
    %k2 = llvm.mlir.addressof @tc2_key : !llvm.ptr
    %d2 = llvm.mlir.addressof @tc2_data : !llvm.ptr
    %e2 = llvm.mlir.addressof @hmac_sha384_tc2 : !llvm.ptr
    func.call @hmac_sha384(%out, %k2, %c4, %d2, %c28) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %a2_eq = func.call @t_memeq(%out, %e2, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %a2_eq, %c2) : (i64, i1, i64) -> i64
    %k6 = llvm.mlir.addressof @tc6_key : !llvm.ptr
    %d6 = llvm.mlir.addressof @tc6_data : !llvm.ptr
    %e6 = llvm.mlir.addressof @hmac_sha384_tc6 : !llvm.ptr
    func.call @hmac_sha384(%out, %k6, %c131, %d6, %c54) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %a3_eq = func.call @t_memeq(%out, %e6, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @t_expect(%a2, %a3_eq, %c3) : (i64, i1, i64) -> i64
    return %a3 : i64
  }

  // HKDF-SHA384: extract and expand over the RFC 5869 case 1 inputs, and
  // the L > 255 * 48 rejection.
  func.func @test_hmac_hkdf_sha384() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c22 = arith.constant 22 : i64
    %c42 = arith.constant 42 : i64
    %c48 = arith.constant 48 : i64
    %c12241 = arith.constant 12241 : i64
    %m1 = arith.constant -1 : i64
    %prk = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %okm = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ikm = llvm.mlir.addressof @hkdf1_ikm : !llvm.ptr
    %salt = llvm.mlir.addressof @hkdf1_salt : !llvm.ptr
    %info = llvm.mlir.addressof @hkdf1_info : !llvm.ptr
    %eprk = llvm.mlir.addressof @hkdf384_prk : !llvm.ptr
    %eokm = llvm.mlir.addressof @hkdf384_okm : !llvm.ptr
    func.call @hkdf_extract(%c48, %prk, %salt, %c13, %ikm, %c22) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %a1_eq = func.call @t_memeq(%prk, %eprk, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect(%c0, %a1_eq, %c1) : (i64, i1, i64) -> i64
    %n = func.call @hkdf_expand(%c48, %okm, %c42, %prk, %info, %c10) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a2_eq = func.call @t_memeq(%okm, %eokm, %c42) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %a2_eq, %c2) : (i64, i1, i64) -> i64
    %nok = arith.cmpi ne, %n, %c42 : i64
    %a3 = arith.select %nok, %c2, %a2 : i64
    %big = func.call @hkdf_expand(%c48, %okm, %c12241, %prk, %info, %c10) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %bok = arith.cmpi eq, %big, %m1 : i64
    %a0 = arith.cmpi eq, %a3, %c0 : i64
    %t = arith.constant true
    %nbok = arith.xori %bok, %t : i1
    %fx = arith.andi %a0, %nbok : i1
    %r = arith.select %fx, %c3, %a3 : i64
    return %r : i64
  }

}
