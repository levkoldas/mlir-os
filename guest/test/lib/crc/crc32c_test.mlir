// Tests for lib/crc/crc32c (SSE4.2 instruction path and slicing-by-8
// fallback).  Each test returns the 1-based index of the first failing
// check, 0 when all pass.
module {
  func.func private @crc32c(i32, !llvm.ptr, i64) -> i32
  func.func private @crc32_slice8(!llvm.ptr, i32, !llvm.ptr, i64) -> i32
  func.func private @mix64(i64) -> i64
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  llvm.mlir.global external constant @CRC32C_T() {addr_space = 0 : i32} : !llvm.array<2048 x i32>
  llvm.mlir.global internal constant @check_input("\31\32\33\34\35\36\37\38\39") {addr_space = 0 : i32}

  // Check value of "123456789" (CRC-32/ISCSI, Greg Cook CRC catalogue / RFC 3720); an empty update returns the seed.
  func.func @test_crc32c_check() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %t2k = arith.constant 0 : i32
    %t3a = llvm.mlir.addressof @check_input : !llvm.ptr
    %t4k = arith.constant 9 : i64
    %t1r = func.call @crc32c(%t2k, %t3a, %t4k) : (i32, !llvm.ptr, i64) -> i32
    %t6k = arith.constant -486108541 : i32
    %t5c = arith.cmpi eq, %t1r, %t6k : i32
    %t7idx = arith.constant 1 : i64
    %t8z = arith.cmpi eq, %fail0, %c0 : i64
    %t9nok = arith.xori %t5c, %true : i1
    %t10b = arith.andi %t8z, %t9nok : i1
    %t11fail = arith.select %t10b, %t7idx, %fail0 : i64
    %t13k = arith.constant -486108541 : i32
    %t14a = llvm.mlir.addressof @check_input : !llvm.ptr
    %t15k = arith.constant 0 : i64
    %t12r = func.call @crc32c(%t13k, %t14a, %t15k) : (i32, !llvm.ptr, i64) -> i32
    %t17k = arith.constant -486108541 : i32
    %t16c = arith.cmpi eq, %t12r, %t17k : i32
    %t18idx = arith.constant 2 : i64
    %t19z = arith.cmpi eq, %t11fail, %c0 : i64
    %t20nok = arith.xori %t16c, %true : i1
    %t21b = arith.andi %t19z, %t20nok : i1
    %t22fail = arith.select %t21b, %t18idx, %t11fail : i64
    return %t22fail : i64
  }

  // Prefixes of a 4099-byte buffer (byte i = mix64(i) & 0xff) and chained updates split at 1, 5, 8, 1000 bytes; expected values computed on the host with the bitwise reference CRC.
  func.func @test_crc32c_buffers() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %blen = arith.constant 4099 : i64
    %buf = func.call @alloc(%blen) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %blen step %c1 : i64 {
      %h = func.call @mix64(%i) : (i64) -> i64
      %b = arith.trunci %h : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %t2k = arith.constant 0 : i32
    %t3k = arith.constant 1 : i64
    %t1r = func.call @crc32c(%t2k, %buf, %t3k) : (i32, !llvm.ptr, i64) -> i32
    %t5k = arith.constant 1383945041 : i32
    %t4c = arith.cmpi eq, %t1r, %t5k : i32
    %t6idx = arith.constant 1 : i64
    %t7z = arith.cmpi eq, %fail0, %c0 : i64
    %t8nok = arith.xori %t4c, %true : i1
    %t9b = arith.andi %t7z, %t8nok : i1
    %t10fail = arith.select %t9b, %t6idx, %fail0 : i64
    %t12k = arith.constant 0 : i32
    %t13k = arith.constant 7 : i64
    %t11r = func.call @crc32c(%t12k, %buf, %t13k) : (i32, !llvm.ptr, i64) -> i32
    %t15k = arith.constant 1205146738 : i32
    %t14c = arith.cmpi eq, %t11r, %t15k : i32
    %t16idx = arith.constant 2 : i64
    %t17z = arith.cmpi eq, %t10fail, %c0 : i64
    %t18nok = arith.xori %t14c, %true : i1
    %t19b = arith.andi %t17z, %t18nok : i1
    %t20fail = arith.select %t19b, %t16idx, %t10fail : i64
    %t22k = arith.constant 0 : i32
    %t23k = arith.constant 8 : i64
    %t21r = func.call @crc32c(%t22k, %buf, %t23k) : (i32, !llvm.ptr, i64) -> i32
    %t25k = arith.constant 358478543 : i32
    %t24c = arith.cmpi eq, %t21r, %t25k : i32
    %t26idx = arith.constant 3 : i64
    %t27z = arith.cmpi eq, %t20fail, %c0 : i64
    %t28nok = arith.xori %t24c, %true : i1
    %t29b = arith.andi %t27z, %t28nok : i1
    %t30fail = arith.select %t29b, %t26idx, %t20fail : i64
    %t32k = arith.constant 0 : i32
    %t33k = arith.constant 9 : i64
    %t31r = func.call @crc32c(%t32k, %buf, %t33k) : (i32, !llvm.ptr, i64) -> i32
    %t35k = arith.constant -1507859306 : i32
    %t34c = arith.cmpi eq, %t31r, %t35k : i32
    %t36idx = arith.constant 4 : i64
    %t37z = arith.cmpi eq, %t30fail, %c0 : i64
    %t38nok = arith.xori %t34c, %true : i1
    %t39b = arith.andi %t37z, %t38nok : i1
    %t40fail = arith.select %t39b, %t36idx, %t30fail : i64
    %t42k = arith.constant 0 : i32
    %t43k = arith.constant 63 : i64
    %t41r = func.call @crc32c(%t42k, %buf, %t43k) : (i32, !llvm.ptr, i64) -> i32
    %t45k = arith.constant -295772526 : i32
    %t44c = arith.cmpi eq, %t41r, %t45k : i32
    %t46idx = arith.constant 5 : i64
    %t47z = arith.cmpi eq, %t40fail, %c0 : i64
    %t48nok = arith.xori %t44c, %true : i1
    %t49b = arith.andi %t47z, %t48nok : i1
    %t50fail = arith.select %t49b, %t46idx, %t40fail : i64
    %t52k = arith.constant 0 : i32
    %t53k = arith.constant 64 : i64
    %t51r = func.call @crc32c(%t52k, %buf, %t53k) : (i32, !llvm.ptr, i64) -> i32
    %t55k = arith.constant 78598684 : i32
    %t54c = arith.cmpi eq, %t51r, %t55k : i32
    %t56idx = arith.constant 6 : i64
    %t57z = arith.cmpi eq, %t50fail, %c0 : i64
    %t58nok = arith.xori %t54c, %true : i1
    %t59b = arith.andi %t57z, %t58nok : i1
    %t60fail = arith.select %t59b, %t56idx, %t50fail : i64
    %t62k = arith.constant 0 : i32
    %t63k = arith.constant 65 : i64
    %t61r = func.call @crc32c(%t62k, %buf, %t63k) : (i32, !llvm.ptr, i64) -> i32
    %t65k = arith.constant -806885661 : i32
    %t64c = arith.cmpi eq, %t61r, %t65k : i32
    %t66idx = arith.constant 7 : i64
    %t67z = arith.cmpi eq, %t60fail, %c0 : i64
    %t68nok = arith.xori %t64c, %true : i1
    %t69b = arith.andi %t67z, %t68nok : i1
    %t70fail = arith.select %t69b, %t66idx, %t60fail : i64
    %t72k = arith.constant 0 : i32
    %t73k = arith.constant 4096 : i64
    %t71r = func.call @crc32c(%t72k, %buf, %t73k) : (i32, !llvm.ptr, i64) -> i32
    %t75k = arith.constant -132313363 : i32
    %t74c = arith.cmpi eq, %t71r, %t75k : i32
    %t76idx = arith.constant 8 : i64
    %t77z = arith.cmpi eq, %t70fail, %c0 : i64
    %t78nok = arith.xori %t74c, %true : i1
    %t79b = arith.andi %t77z, %t78nok : i1
    %t80fail = arith.select %t79b, %t76idx, %t70fail : i64
    %t82k = arith.constant 0 : i32
    %t83k = arith.constant 4099 : i64
    %t81r = func.call @crc32c(%t82k, %buf, %t83k) : (i32, !llvm.ptr, i64) -> i32
    %t85k = arith.constant -292667833 : i32
    %t84c = arith.cmpi eq, %t81r, %t85k : i32
    %t86idx = arith.constant 9 : i64
    %t87z = arith.cmpi eq, %t80fail, %c0 : i64
    %t88nok = arith.xori %t84c, %true : i1
    %t89b = arith.andi %t87z, %t88nok : i1
    %t90fail = arith.select %t89b, %t86idx, %t80fail : i64
    %t92k = arith.constant 0 : i32
    %t93k = arith.constant 1 : i64
    %t91r = func.call @crc32c(%t92k, %buf, %t93k) : (i32, !llvm.ptr, i64) -> i32
    %t95k = arith.constant 1 : i64
    %t94p = llvm.getelementptr %buf[%t95k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t97k = arith.constant 4098 : i64
    %t96r = func.call @crc32c(%t91r, %t94p, %t97k) : (i32, !llvm.ptr, i64) -> i32
    %t99k = arith.constant -292667833 : i32
    %t98c = arith.cmpi eq, %t96r, %t99k : i32
    %t100idx = arith.constant 10 : i64
    %t101z = arith.cmpi eq, %t90fail, %c0 : i64
    %t102nok = arith.xori %t98c, %true : i1
    %t103b = arith.andi %t101z, %t102nok : i1
    %t104fail = arith.select %t103b, %t100idx, %t90fail : i64
    %t106k = arith.constant 0 : i32
    %t107k = arith.constant 5 : i64
    %t105r = func.call @crc32c(%t106k, %buf, %t107k) : (i32, !llvm.ptr, i64) -> i32
    %t109k = arith.constant 5 : i64
    %t108p = llvm.getelementptr %buf[%t109k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t111k = arith.constant 4094 : i64
    %t110r = func.call @crc32c(%t105r, %t108p, %t111k) : (i32, !llvm.ptr, i64) -> i32
    %t113k = arith.constant -292667833 : i32
    %t112c = arith.cmpi eq, %t110r, %t113k : i32
    %t114idx = arith.constant 11 : i64
    %t115z = arith.cmpi eq, %t104fail, %c0 : i64
    %t116nok = arith.xori %t112c, %true : i1
    %t117b = arith.andi %t115z, %t116nok : i1
    %t118fail = arith.select %t117b, %t114idx, %t104fail : i64
    %t120k = arith.constant 0 : i32
    %t121k = arith.constant 8 : i64
    %t119r = func.call @crc32c(%t120k, %buf, %t121k) : (i32, !llvm.ptr, i64) -> i32
    %t123k = arith.constant 8 : i64
    %t122p = llvm.getelementptr %buf[%t123k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t125k = arith.constant 4091 : i64
    %t124r = func.call @crc32c(%t119r, %t122p, %t125k) : (i32, !llvm.ptr, i64) -> i32
    %t127k = arith.constant -292667833 : i32
    %t126c = arith.cmpi eq, %t124r, %t127k : i32
    %t128idx = arith.constant 12 : i64
    %t129z = arith.cmpi eq, %t118fail, %c0 : i64
    %t130nok = arith.xori %t126c, %true : i1
    %t131b = arith.andi %t129z, %t130nok : i1
    %t132fail = arith.select %t131b, %t128idx, %t118fail : i64
    %t134k = arith.constant 0 : i32
    %t135k = arith.constant 1000 : i64
    %t133r = func.call @crc32c(%t134k, %buf, %t135k) : (i32, !llvm.ptr, i64) -> i32
    %t137k = arith.constant 1000 : i64
    %t136p = llvm.getelementptr %buf[%t137k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t139k = arith.constant 3099 : i64
    %t138r = func.call @crc32c(%t133r, %t136p, %t139k) : (i32, !llvm.ptr, i64) -> i32
    %t141k = arith.constant -292667833 : i32
    %t140c = arith.cmpi eq, %t138r, %t141k : i32
    %t142idx = arith.constant 13 : i64
    %t143z = arith.cmpi eq, %t132fail, %c0 : i64
    %t144nok = arith.xori %t140c, %true : i1
    %t145b = arith.andi %t143z, %t144nok : i1
    %t146fail = arith.select %t145b, %t142idx, %t132fail : i64
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %t146fail : i64
  }

  // The table fallback (slicing-by-8 over CRC32C_T) gives the reference values and agrees with crc32c whichever path it selected.
  func.func @test_crc32c_table_path() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %blen = arith.constant 4099 : i64
    %buf = func.call @alloc(%blen) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %blen step %c1 : i64 {
      %h = func.call @mix64(%i) : (i64) -> i64
      %b = arith.trunci %h : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %tab = llvm.mlir.addressof @CRC32C_T : !llvm.ptr
    %t2k = arith.constant -1 : i32
    %t3k = arith.constant 9 : i64
    %t1r = func.call @crc32_slice8(%tab, %t2k, %buf, %t3k) : (!llvm.ptr, i32, !llvm.ptr, i64) -> i32
    %t5k = arith.constant -1 : i32
    %t4x = arith.xori %t1r, %t5k : i32
    %t7k = arith.constant -1507859306 : i32
    %t6c = arith.cmpi eq, %t4x, %t7k : i32
    %t8idx = arith.constant 1 : i64
    %t9z = arith.cmpi eq, %fail0, %c0 : i64
    %t10nok = arith.xori %t6c, %true : i1
    %t11b = arith.andi %t9z, %t10nok : i1
    %t12fail = arith.select %t11b, %t8idx, %fail0 : i64
    %t14k = arith.constant 0 : i32
    %t15k = arith.constant 9 : i64
    %t13h = func.call @crc32c(%t14k, %buf, %t15k) : (i32, !llvm.ptr, i64) -> i32
    %t16c = arith.cmpi eq, %t13h, %t4x : i32
    %t17idx = arith.constant 2 : i64
    %t18z = arith.cmpi eq, %t12fail, %c0 : i64
    %t19nok = arith.xori %t16c, %true : i1
    %t20b = arith.andi %t18z, %t19nok : i1
    %t21fail = arith.select %t20b, %t17idx, %t12fail : i64
    %t23k = arith.constant -1 : i32
    %t24k = arith.constant 64 : i64
    %t22r = func.call @crc32_slice8(%tab, %t23k, %buf, %t24k) : (!llvm.ptr, i32, !llvm.ptr, i64) -> i32
    %t26k = arith.constant -1 : i32
    %t25x = arith.xori %t22r, %t26k : i32
    %t28k = arith.constant 78598684 : i32
    %t27c = arith.cmpi eq, %t25x, %t28k : i32
    %t29idx = arith.constant 3 : i64
    %t30z = arith.cmpi eq, %t21fail, %c0 : i64
    %t31nok = arith.xori %t27c, %true : i1
    %t32b = arith.andi %t30z, %t31nok : i1
    %t33fail = arith.select %t32b, %t29idx, %t21fail : i64
    %t35k = arith.constant 0 : i32
    %t36k = arith.constant 64 : i64
    %t34h = func.call @crc32c(%t35k, %buf, %t36k) : (i32, !llvm.ptr, i64) -> i32
    %t37c = arith.cmpi eq, %t34h, %t25x : i32
    %t38idx = arith.constant 4 : i64
    %t39z = arith.cmpi eq, %t33fail, %c0 : i64
    %t40nok = arith.xori %t37c, %true : i1
    %t41b = arith.andi %t39z, %t40nok : i1
    %t42fail = arith.select %t41b, %t38idx, %t33fail : i64
    %t44k = arith.constant -1 : i32
    %t45k = arith.constant 4099 : i64
    %t43r = func.call @crc32_slice8(%tab, %t44k, %buf, %t45k) : (!llvm.ptr, i32, !llvm.ptr, i64) -> i32
    %t47k = arith.constant -1 : i32
    %t46x = arith.xori %t43r, %t47k : i32
    %t49k = arith.constant -292667833 : i32
    %t48c = arith.cmpi eq, %t46x, %t49k : i32
    %t50idx = arith.constant 5 : i64
    %t51z = arith.cmpi eq, %t42fail, %c0 : i64
    %t52nok = arith.xori %t48c, %true : i1
    %t53b = arith.andi %t51z, %t52nok : i1
    %t54fail = arith.select %t53b, %t50idx, %t42fail : i64
    %t56k = arith.constant 0 : i32
    %t57k = arith.constant 4099 : i64
    %t55h = func.call @crc32c(%t56k, %buf, %t57k) : (i32, !llvm.ptr, i64) -> i32
    %t58c = arith.cmpi eq, %t55h, %t46x : i32
    %t59idx = arith.constant 6 : i64
    %t60z = arith.cmpi eq, %t54fail, %c0 : i64
    %t61nok = arith.xori %t58c, %true : i1
    %t62b = arith.andi %t60z, %t61nok : i1
    %t63fail = arith.select %t62b, %t59idx, %t54fail : i64
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %t63fail : i64
  }
}
