// RUN: r0-gen profdump -o %t && FileCheck %s < %t && r0-opt %t > /dev/null
// r0_prof_dump: one "PRF SECTION <address> <counters>" console line when
// the counter section is not empty, then this CPU halts for good (the host
// reads the section through QMP).
// CHECK: PGO counter hand-off
// CHECK-DAG: llvm.mlir.global external @__r0_prf_cnts_start() {{.*}} : i8
// CHECK-DAG: llvm.mlir.global external @__r0_prf_cnts_end() {{.*}} : i8
// CHECK-DAG: llvm.mlir.global internal constant @prf_section("PRF SECTION")
// CHECK: func.func @r0_prof_dump()
// CHECK: scf.if
// CHECK: llvm.call @serial_panic_write
// CHECK-NEXT: native.cli
// CHECK-NEXT: scf.while
// CHECK-NEXT: native.hlt
