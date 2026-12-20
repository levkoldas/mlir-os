// Tests for lib/hash/mix.  Each test returns the 1-based index of the
// first failing check, 0 when all pass.
module {
  func.func private @mix64(i64) -> i64
  func.func private @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @fnv_a("\61") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @fnv_foobar("\66\6F\6F\62\61\72") {addr_space = 0 : i32}

  // FNV-1a 64 test vectors (draft-eastlake-fnv / isthe.com fnv test suite): "" = cbf29ce484222325, "a" = af63dc4c8601ec8c, "foobar" = 85944171f73967e8.
  func.func @test_mix_fnv1a64() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %t2a = llvm.mlir.addressof @fnv_a : !llvm.ptr
    %t3k = arith.constant 0 : i64
    %t1r = func.call @fnv1a64(%t2a, %t3k) : (!llvm.ptr, i64) -> i64
    %t5k = arith.constant -3750763034362895579 : i64
    %t4c = arith.cmpi eq, %t1r, %t5k : i64
    %t6idx = arith.constant 1 : i64
    %t7z = arith.cmpi eq, %fail0, %c0 : i64
    %t8nok = arith.xori %t4c, %true : i1
    %t9b = arith.andi %t7z, %t8nok : i1
    %t10fail = arith.select %t9b, %t6idx, %fail0 : i64
    %t12a = llvm.mlir.addressof @fnv_a : !llvm.ptr
    %t13k = arith.constant 1 : i64
    %t11r = func.call @fnv1a64(%t12a, %t13k) : (!llvm.ptr, i64) -> i64
    %t15k = arith.constant -5808556873153909620 : i64
    %t14c = arith.cmpi eq, %t11r, %t15k : i64
    %t16idx = arith.constant 2 : i64
    %t17z = arith.cmpi eq, %t10fail, %c0 : i64
    %t18nok = arith.xori %t14c, %true : i1
    %t19b = arith.andi %t17z, %t18nok : i1
    %t20fail = arith.select %t19b, %t16idx, %t10fail : i64
    %t22a = llvm.mlir.addressof @fnv_foobar : !llvm.ptr
    %t23k = arith.constant 6 : i64
    %t21r = func.call @fnv1a64(%t22a, %t23k) : (!llvm.ptr, i64) -> i64
    %t25k = arith.constant -8821353812377114648 : i64
    %t24c = arith.cmpi eq, %t21r, %t25k : i64
    %t26idx = arith.constant 3 : i64
    %t27z = arith.cmpi eq, %t20fail, %c0 : i64
    %t28nok = arith.xori %t24c, %true : i1
    %t29b = arith.andi %t27z, %t28nok : i1
    %t30fail = arith.select %t29b, %t26idx, %t20fail : i64
    return %t30fail : i64
  }

  // First three outputs of splitmix64 seeded with 0 (Vigna, prng.di.unimi.it/splitmix64.c): e220a8397b1dcdaf, 6e789e6aa1b965f4, 06c45d188009454f; mix64(0) = 0.
  func.func @test_mix_mix64() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %t2k = arith.constant -7046029254386353131 : i64
    %t1r = func.call @mix64(%t2k) : (i64) -> i64
    %t4k = arith.constant -2152535657050944081 : i64
    %t3c = arith.cmpi eq, %t1r, %t4k : i64
    %t5idx = arith.constant 1 : i64
    %t6z = arith.cmpi eq, %fail0, %c0 : i64
    %t7nok = arith.xori %t3c, %true : i1
    %t8b = arith.andi %t6z, %t7nok : i1
    %t9fail = arith.select %t8b, %t5idx, %fail0 : i64
    %t11k = arith.constant 4354685564936845354 : i64
    %t10r = func.call @mix64(%t11k) : (i64) -> i64
    %t13k = arith.constant 7960286522194355700 : i64
    %t12c = arith.cmpi eq, %t10r, %t13k : i64
    %t14idx = arith.constant 2 : i64
    %t15z = arith.cmpi eq, %t9fail, %c0 : i64
    %t16nok = arith.xori %t12c, %true : i1
    %t17b = arith.andi %t15z, %t16nok : i1
    %t18fail = arith.select %t17b, %t14idx, %t9fail : i64
    %t20k = arith.constant -2691343689449507777 : i64
    %t19r = func.call @mix64(%t20k) : (i64) -> i64
    %t22k = arith.constant 487617019471545679 : i64
    %t21c = arith.cmpi eq, %t19r, %t22k : i64
    %t23idx = arith.constant 3 : i64
    %t24z = arith.cmpi eq, %t18fail, %c0 : i64
    %t25nok = arith.xori %t21c, %true : i1
    %t26b = arith.andi %t24z, %t25nok : i1
    %t27fail = arith.select %t26b, %t23idx, %t18fail : i64
    %t29k = arith.constant 0 : i64
    %t28r = func.call @mix64(%t29k) : (i64) -> i64
    %t31k = arith.constant 0 : i64
    %t30c = arith.cmpi eq, %t28r, %t31k : i64
    %t32idx = arith.constant 4 : i64
    %t33z = arith.cmpi eq, %t27fail, %c0 : i64
    %t34nok = arith.xori %t30c, %true : i1
    %t35b = arith.andi %t33z, %t34nok : i1
    %t36fail = arith.select %t35b, %t32idx, %t27fail : i64
    return %t36fail : i64
  }
}
