// RUN: r0-gen tests %S/Inputs/tests -o %t && FileCheck %s < %t && r0-opt %t > /dev/null
// RUN: not r0-gen tests %S/Inputs/tests-bad -o %t.bad 2>&1 | FileCheck %s --check-prefix=BAD
// Public test_* functions of type () -> i64 are registered, sorted by name,
// with their test.cases attribute (null when absent), test.timeout_ms
// (0 when absent) and the flags of the unit attributes test.pure (bit 0)
// and test.exclusive (bit 1).
// CHECK: registry of 2 tests
// CHECK: llvm.func @test_a() -> i64
// CHECK: @r0_test_name0("test_a\00")
// CHECK: @r0_test_cases0("net,smp\00")
// CHECK: llvm.func @test_b() -> i64
// CHECK-NOT: helper_test_c
// CHECK-NOT: r0_test_cases1
// CHECK: @r0_test_count(2 : i64)
// CHECK: @r0_tests() {{.*}} : !llvm.array<2 x struct<(ptr, ptr, ptr, i64, i64)>>
// CHECK: llvm.mlir.addressof @r0_test_cases0
// CHECK: llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.mlir.constant(2 : i64) : i64
// CHECK: llvm.mlir.zero : !llvm.ptr
// CHECK: llvm.mlir.constant(120000 : i64) : i64
// CHECK: llvm.mlir.constant(3 : i64) : i64
// BAD-DAG: error: test function 'test_args' must be public with type () -> i64
// BAD-DAG: error: test function 'test_hidden' must be public with type () -> i64
// BAD-DAG: error: test.timeout_ms of 'test_slow' must be a positive i64
// BAD-DAG: error: test.timeout_ms of 'test_late' must be a positive i64
// BAD-DAG: error: test.exclusive of 'test_shared' must be a unit attribute
// BAD-DAG: error: test.pure of 'test_impure' must be a unit attribute
