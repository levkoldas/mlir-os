// Known-answer tests for crypto/sha256: NIST CAVP SHA byte-oriented
// vectors (shabytetestvectors.zip, csrc.nist.gov) and the FIPS 180-2
// million-"a" examples.  Each test returns the 1-based index of the first
// failing check, 0 when all pass.
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha256_init(!llvm.ptr)
  func.func private @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha256_final(!llvm.ptr, !llvm.ptr)
  llvm.mlir.global internal constant @sha256_msg0("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_md0("\E3\B0\C4\42\98\FC\1C\14\9A\FB\F4\C8\99\6F\B9\24\27\AE\41\E4\64\9B\93\4C\A4\95\99\1B\78\52\B8\55") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_msg1("\B4\19\0E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_md1("\DF\F2\E7\30\91\F6\C0\5E\52\88\96\C4\C8\31\B9\44\86\53\DC\2F\F0\43\52\8F\67\69\43\7B\C7\B9\75\C2") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_msg2("\3E\BF\B0\6D\B8\C3\8D\5B\A0\37\F1\36\3E\11\85\50\AA\D9\46\06\E2\68\35\A0\1A\F0\50\78\53\3C\C2\5F\2F\39\57\3C\04\B6\32\F6\2F\68\C2\94\AB\31\F2\A3\E2\A1\A0\D8\C2\BE\51") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_md2("\65\95\A2\EF\53\7A\69\BA\85\83\DF\BF\7F\5B\EC\0A\B1\F9\3C\E4\C8\EE\19\16\EF\F4\4A\93\AF\57\49\C4") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_msg3("\2D\52\44\7D\12\44\D2\EB\C2\86\50\E7\B0\56\54\BA\D3\5B\3A\68\EE\DC\7F\85\15\30\6B\49\6D\75\F3\E7\33\85\DD\1B\00\26\25\02\4B\81\A0\2F\2F\D6\DF\FB\6E\6D\56\1C\B7\D0\BD\7A") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_md3("\CF\B8\8D\6F\AF\2D\E3\A6\9D\36\19\5A\CE\C2\E2\55\E2\AF\2B\7D\93\39\97\F3\48\E0\9F\6C\E5\75\83\60") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_msg4("\E2\F7\6E\97\60\6A\87\2E\31\74\39\F1\A0\3F\CD\92\E6\32\E5\BD\4E\7C\BC\4E\97\F1\AF\C1\9A\16\FD\E9\2D\77\CB\E5\46\41\6B\51\64\0C\DD\B9\2A\F9\96\53\4D\FD\81\ED\B1\7C\44\24\CF\1A\C4\D7\5A\CE\EB") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_md4("\18\04\1B\D4\66\50\83\00\1F\BA\8C\54\11\D2\D7\48\E8\AB\BF\DC\DF\D9\21\8C\B0\2B\68\A7\8E\7D\4C\23") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_msg5("\5A\86\B7\37\EA\EA\8E\E9\76\A0\A2\4D\A6\3E\7E\D7\EE\FA\D1\8A\10\1C\12\11\E2\B3\65\0C\51\87\C2\A8\A6\50\54\72\08\25\1F\6D\42\37\E6\61\C7\BF\4C\77\F3\35\39\03\94\C3\7F\A1\A9\F9\BE\83\6A\C2\85\09") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_md5("\42\E6\1E\17\4F\BB\38\97\D6\DD\6C\EF\3D\D2\80\2F\E6\7B\33\19\53\B0\61\14\A6\5C\77\28\59\DF\C1\AA") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_msg6("\45\11\01\25\0E\C6\F2\66\52\24\9D\59\DC\97\4B\73\61\D5\71\A8\10\1C\DF\D3\6A\BA\3B\58\54\D3\AE\08\6B\5F\DD\45\97\72\1B\66\E3\C0\DC\5D\8C\60\6D\96\57\D0\E3\23\28\3A\52\17\D1\F5\3F\2F\28\4F\57\B8\5C\8A\61\AC\89\24\71\1F\89\5C\5E\D9\0E\F1\77\45\ED\2D\72\8A\BD\22\A5\F7\A1\34\79\A4\62\D7\1B\56\C1\9A\74\A4\0B\65\5C\58\ED\FE\0A\18\8A\D2\CF\46\CB\F3\05\24\F6\5D\42\3C\83\7D\D1\FF\2B\F4\62\AC\41\98\00\73\45\BB\44\DB\B7\B1\C8\61\29\8C\DF\61\98\2A\83\3A\FC\72\8F\AE\1E\DA\2F\87\AA\2C\94\80\85\8B\EC") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_md6("\3C\59\3A\A5\39\FD\CD\AE\51\6C\DF\2F\15\00\0F\66\34\18\5C\88\F5\05\B3\97\75\FB\9A\B1\37\A1\0A\A2") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_msg7("\E5\09\8B\6A\0B\1C\FC\57\C6\A7\65\37\10\4A\39\C4\8B\AE\CB\15\C6\BB\B4\6F\BB\0B\74\5F\9C\9E\5C\05\CF\CF\AB\B3\37\86\F7\B7\B5\B0\CE\74\EE\EC\9E\B8\4F\87\D2\49\4F\AB\3E\C1\F4\D3\BD\9C\99\82\18\90\EE\35\2A\1D\40\96\42\64\FB\F2\C9\3C\6D\ED\25\83\CC\75\DC\B2\7B\F4\FD\B4\89\CA\BC\F9\7B\FA\5C\C6\4B\23\52\CF\B0\B3\A7\07\A0\57\9E\B7\13\B6\97\CD\0B\5E\33\77\D1\FE\B9\F1\81\D7\B8\9C\C8\6D\EE\4F\ED\82\69\F1\0E\44\EC\48\AD\C6\94\0C\6B\AD\BB\40\12\2C\1D\C2\D9\32\39\20\E4\E1\FB\AD\0B\43\97\D4\DC\38\B8\AD\E3\B3\DA\CE\29\26\F4\64\FA\3B\5B\82\EB\C5\E3\B8\1C\F6\47\E8\BB\D2\CB\55\C9\E3\1F\FD\21\2F\87\29\B6\67\39\42\1C\61\06\E6\4A\C8\3D\3B\9E\13\CD\83\21\B3\A9\F1\0D\91\71\BB\8C\B7\4E\71\C3\4D\1E\8D\0F\C8\D1\4B\8E\5E\12\BB\E2\BD\2A\14\31\FC\22\4B\70\D2\28\E4\E2\06\35\09\DB\26\EC\D9\CA\7C\C4\02\76\3E\69\92\88\05\60\0A\4A\80\EA\B4\AE\6A\2C\37\92\B9\8C\69\42\19\5E\64\3F\98\C0\DC\3F\A3\C2\B0\74\31\CB\BE\11\3E\38\FC\0B\7B\45\C5\1C\44\31\70\0E\D2\9D\27\36\B2\36\F6\3F\75\93\23\29\AA\60\BE\90\09\BD\78\32\F1\E1\B9\AC\15\03\EC\84\72\7A\1E\6C\84\23\C7\C5\B9\03\E7\63\26\2D\55\90\78\E6\54\53\2E\08\68\F2\06\A4\68\B5\B5\EB\D3\ED\DB\4F\67\35\36\E5\F0\F8\16\0E\5F\33\11\56\1B\7C\F7\9C\9C\44\09\74\35\59\65\C9\31\AE\C5\C7\22\5F\69\F7\76\F0\52\AC\4B\D6\B1\9F\85\38\9F\D6\1D\F6\0E\CA\BB\EB\00\C8\88\6F\F7\98\3D\20\AC\5D\81\E3\03\BC\71\25\3F\40\80\67\72\FD\81\F9\38\74\02\05\A5\B7\DC\D0\7C\CE\08\3D\A2\58\B4\93\D2\75\96\7F\91\E4\81\5D\65\69\36\B3\42\72\7C\FE\45\F9\73\B2\A5\AC\25\7C\E6\4C\5E\CA\4F\53\BE\8D\9F\D9\0C\3D\FC\B8\CD\1E\2C\EF\15\C3\07\44\9E\D0\2C\2E\17\04\F4\F1\BE\76\A4\0B\31\1E\E7\CF\81\98\7B\50\89\25\2A\80\7E\F3\FC\99\C7\9E\AB\BC\0E\F6\57\D8\97\03\7B\CE\D0\46\20\D3\2A\42\50\15\28\3B\CE\A1\B5\3E\04\84\BB\61\3D\30\F1\4C\14\22\F5\F8\2C\C2\9A\B7\22\8B\83\75\C0\6B\F1\3D\74\6D\D9\FF\00\95\3A\90\72\0B\AD\F2\57\7D\3E\D6\2C\BE\7A\5F\15\B3\C9\29\D2\6F\FE\8A\EE\9D\2D\17\39\1E\BC\6A\79\F4\BD\23\5D\5F\7B\2D\B2\45\53\43\D9\D7\C6\B2\79\72\CC\60\71\C3\6A\0D\11\2F\86\D9\89\72\FB\06\A1\86\E9\00\AB\C6\4E\9A\B6\53\DB\9B\05\B7\00\79\C0\C8\4A\64\E8\CF\EE\86\90\EA\A6\8A\4B\AF\BB\5B\E1\12\63\2E\46\89\4E\C2\CC\6E\7C\E6\97\A4\51\3D\51\7D\EB\3E\20\DB\B3\7E\D5\96\32\32\67\1E\27\EF\9F\62\D6\B5\14\F0\A2\2C\5A\5D\DE\2D\77\E7\E1\84\96\59\58\F5\00\2F\E1\7D\47\FB\D5\D9\C4\07\64\4D\44\3C\E8\9E\FF\42\73\60\CA\E9\AA\78\8D\C8\D7\D9\F6\24\39\91\6F\13\9F\09\4E\E0\35\88\4C\B2\9D\FA\39\69\41\F0\EE\C9\E8\E7\82\DA\88\CD\C1\8E\5B\C1\D9\A5\35\1B\57\CE\15\AC\52\0F\FA\47\E6\66\F8\7F\E5\B1\8A\B3\C8\CB\2A\48\EC\F8\1F\36\FB\83\97\C6\A7\A5\F5\9A\9F\A9\6C\ED\BB\4E\CD\1C\7A\6D\9D\65\AF\DB\6B\EF\77\91\60\0B\6E\0A\18\BA\23\ED\B0\6F\C9\EC\21\16\2F\EC\CC\54\F2\66\56\11\F1\0D\B5\34\01\B1\8B\AD\E2\63\B3\B9\72\DA\1A\61\21\15\D1\44\A5\42\60\97\EF\DF\5C\6A\5D\1F\3C\2D\31\8F\68\72\42\F9\93\F5\F1\88\4B\D9\5F\2E\CE\34\DD\43\20\CE\A4\6F\5A\26\C7\C9\45\B6\65\40\27\78\23\3B\DD\A9\D9\7C\2A\CD\8C\4A\4F\F3\9D\CF\DC\3A\3F\BF\C5\94\2E\3A\B8\CA\9F\F4\AE\C1\72\93\C1\FB\AF\58\3D\60\30\02\F9\3F\9B\EF\E8\90\94\85\EB\7C\30\D0\E9\1F\AC\6C\22\8C\5F\A6\C0\11\ED\DE\AF\BD\BE\30\AF\20\AE\53\A8\52\06\C0\3D\37\AC\17\A3\00\96\BF\B4\F5\84\CD\3F\72\EF\28\A3\30\3C\EA\9C\C6\36\09\5C\70\BB\36\DE\0E\B5\05\77\70\4D\4F\AE\D0\5B\D5\4D\A0\20") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_md7("\33\80\C8\DA\E5\C0\B6\8B\B2\64\B7\57\E2\45\1C\21\CB\E2\B8\99\FE\7A\87\1A\B1\BA\E6\04\1F\48\E7\AD") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha256_million_a("\CD\C7\6E\5C\99\14\FB\92\81\A1\C7\E2\84\D7\3E\67\F1\80\9A\48\A4\97\20\0E\04\6D\39\CC\C7\11\2C\D0") {addr_space = 0 : i32}

  // NIST CAVP SHABYTE SHA256ShortMsg/LongMsg.rsp, message lengths 0, 3, 55, 56, 63, 64, 163, 1054 bytes.
  func.func @test_sha256_cavp() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %t2k = arith.constant 64 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %t3a = llvm.mlir.addressof @sha256_msg0 : !llvm.ptr
    %t4a = llvm.mlir.addressof @sha256_md0 : !llvm.ptr
    %t5k = arith.constant 0 : i64
    func.call @sha256_digest(%t1out, %t3a, %t5k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t6n = arith.constant 32 : i64
    %t7r = llvm.call @memcmp(%t1out, %t4a, %t6n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t8c = arith.cmpi eq, %t7r, %z32 : i32
    %t9idx = arith.constant 1 : i64
    %t10z = arith.cmpi eq, %fail0, %c0 : i64
    %t11nok = arith.xori %t8c, %true : i1
    %t12b = arith.andi %t10z, %t11nok : i1
    %t13fail = arith.select %t12b, %t9idx, %fail0 : i64
    %t14a = llvm.mlir.addressof @sha256_msg1 : !llvm.ptr
    %t15a = llvm.mlir.addressof @sha256_md1 : !llvm.ptr
    %t16k = arith.constant 3 : i64
    func.call @sha256_digest(%t1out, %t14a, %t16k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t17n = arith.constant 32 : i64
    %t18r = llvm.call @memcmp(%t1out, %t15a, %t17n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t19c = arith.cmpi eq, %t18r, %z32 : i32
    %t20idx = arith.constant 2 : i64
    %t21z = arith.cmpi eq, %t13fail, %c0 : i64
    %t22nok = arith.xori %t19c, %true : i1
    %t23b = arith.andi %t21z, %t22nok : i1
    %t24fail = arith.select %t23b, %t20idx, %t13fail : i64
    %t25a = llvm.mlir.addressof @sha256_msg2 : !llvm.ptr
    %t26a = llvm.mlir.addressof @sha256_md2 : !llvm.ptr
    %t27k = arith.constant 55 : i64
    func.call @sha256_digest(%t1out, %t25a, %t27k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t28n = arith.constant 32 : i64
    %t29r = llvm.call @memcmp(%t1out, %t26a, %t28n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t30c = arith.cmpi eq, %t29r, %z32 : i32
    %t31idx = arith.constant 3 : i64
    %t32z = arith.cmpi eq, %t24fail, %c0 : i64
    %t33nok = arith.xori %t30c, %true : i1
    %t34b = arith.andi %t32z, %t33nok : i1
    %t35fail = arith.select %t34b, %t31idx, %t24fail : i64
    %t36a = llvm.mlir.addressof @sha256_msg3 : !llvm.ptr
    %t37a = llvm.mlir.addressof @sha256_md3 : !llvm.ptr
    %t38k = arith.constant 56 : i64
    func.call @sha256_digest(%t1out, %t36a, %t38k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t39n = arith.constant 32 : i64
    %t40r = llvm.call @memcmp(%t1out, %t37a, %t39n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t41c = arith.cmpi eq, %t40r, %z32 : i32
    %t42idx = arith.constant 4 : i64
    %t43z = arith.cmpi eq, %t35fail, %c0 : i64
    %t44nok = arith.xori %t41c, %true : i1
    %t45b = arith.andi %t43z, %t44nok : i1
    %t46fail = arith.select %t45b, %t42idx, %t35fail : i64
    %t47a = llvm.mlir.addressof @sha256_msg4 : !llvm.ptr
    %t48a = llvm.mlir.addressof @sha256_md4 : !llvm.ptr
    %t49k = arith.constant 63 : i64
    func.call @sha256_digest(%t1out, %t47a, %t49k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t50n = arith.constant 32 : i64
    %t51r = llvm.call @memcmp(%t1out, %t48a, %t50n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t52c = arith.cmpi eq, %t51r, %z32 : i32
    %t53idx = arith.constant 5 : i64
    %t54z = arith.cmpi eq, %t46fail, %c0 : i64
    %t55nok = arith.xori %t52c, %true : i1
    %t56b = arith.andi %t54z, %t55nok : i1
    %t57fail = arith.select %t56b, %t53idx, %t46fail : i64
    %t58a = llvm.mlir.addressof @sha256_msg5 : !llvm.ptr
    %t59a = llvm.mlir.addressof @sha256_md5 : !llvm.ptr
    %t60k = arith.constant 64 : i64
    func.call @sha256_digest(%t1out, %t58a, %t60k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t61n = arith.constant 32 : i64
    %t62r = llvm.call @memcmp(%t1out, %t59a, %t61n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t63c = arith.cmpi eq, %t62r, %z32 : i32
    %t64idx = arith.constant 6 : i64
    %t65z = arith.cmpi eq, %t57fail, %c0 : i64
    %t66nok = arith.xori %t63c, %true : i1
    %t67b = arith.andi %t65z, %t66nok : i1
    %t68fail = arith.select %t67b, %t64idx, %t57fail : i64
    %t69a = llvm.mlir.addressof @sha256_msg6 : !llvm.ptr
    %t70a = llvm.mlir.addressof @sha256_md6 : !llvm.ptr
    %t71k = arith.constant 163 : i64
    func.call @sha256_digest(%t1out, %t69a, %t71k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t72n = arith.constant 32 : i64
    %t73r = llvm.call @memcmp(%t1out, %t70a, %t72n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t74c = arith.cmpi eq, %t73r, %z32 : i32
    %t75idx = arith.constant 7 : i64
    %t76z = arith.cmpi eq, %t68fail, %c0 : i64
    %t77nok = arith.xori %t74c, %true : i1
    %t78b = arith.andi %t76z, %t77nok : i1
    %t79fail = arith.select %t78b, %t75idx, %t68fail : i64
    %t80a = llvm.mlir.addressof @sha256_msg7 : !llvm.ptr
    %t81a = llvm.mlir.addressof @sha256_md7 : !llvm.ptr
    %t82k = arith.constant 1054 : i64
    func.call @sha256_digest(%t1out, %t80a, %t82k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t83n = arith.constant 32 : i64
    %t84r = llvm.call @memcmp(%t1out, %t81a, %t83n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t85c = arith.cmpi eq, %t84r, %z32 : i32
    %t86idx = arith.constant 8 : i64
    %t87z = arith.cmpi eq, %t79fail, %c0 : i64
    %t88nok = arith.xori %t85c, %true : i1
    %t89b = arith.andi %t87z, %t88nok : i1
    %t90fail = arith.select %t89b, %t86idx, %t79fail : i64
    return %t90fail : i64
  }

  // FIPS 180-2 appendix B.3/C.3/D.3: one million repetitions of "a", one-shot and streamed in chunks of 1..200 bytes.
  func.func @test_sha256_million_a() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %big = arith.constant 1000000 : i64
    %buf = func.call @alloc(%big) : (i64) -> !llvm.ptr
    %ach = arith.constant 97 : i8
    %m0 = llvm.call @memset(%buf, %ach, %big) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t2k = arith.constant 64 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha256_digest(%t1out, %buf, %big) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t3a = llvm.mlir.addressof @sha256_million_a : !llvm.ptr
    %t4n = arith.constant 32 : i64
    %t5r = llvm.call @memcmp(%t1out, %t3a, %t4n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t6c = arith.cmpi eq, %t5r, %z32 : i32
    %t7idx = arith.constant 1 : i64
    %t8z = arith.cmpi eq, %fail0, %c0 : i64
    %t9nok = arith.xori %t6c, %true : i1
    %t10b = arith.andi %t8z, %t9nok : i1
    %t11fail = arith.select %t10b, %t7idx, %fail0 : i64
    %t13k = arith.constant 112 : i64
    %t12ctx = llvm.alloca %t13k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha256_init(%t12ctx) : (!llvm.ptr) -> ()
    %c1 = arith.constant 1 : i64
    %c200 = arith.constant 200 : i64
    %fed:2 = scf.while (%off = %c0, %step = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %off, %big : i64
      scf.condition(%more) %off, %step : i64, i64
    } do {
    ^bb0(%off: i64, %step: i64):
      %left = arith.subi %big, %off : i64
      %n = arith.minui %step, %left : i64
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @sha256_update(%t12ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %off2 = arith.addi %off, %n : i64
      %s1 = arith.remui %step, %c200 : i64
      %step2 = arith.addi %s1, %c1 : i64
      scf.yield %off2, %step2 : i64, i64
    }
    %t15k = arith.constant 64 : i64
    %t14out = llvm.alloca %t15k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha256_final(%t12ctx, %t14out) : (!llvm.ptr, !llvm.ptr) -> ()
    %t16n = arith.constant 32 : i64
    %t17r = llvm.call @memcmp(%t14out, %t3a, %t16n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t18c = arith.cmpi eq, %t17r, %z32 : i32
    %t19idx = arith.constant 2 : i64
    %t20z = arith.cmpi eq, %t11fail, %c0 : i64
    %t21nok = arith.xori %t18c, %true : i1
    %t22b = arith.andi %t20z, %t21nok : i1
    %t23fail = arith.select %t22b, %t19idx, %t11fail : i64
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %t23fail : i64
  }
}
