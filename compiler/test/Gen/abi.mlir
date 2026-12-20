// RUN: r0-gen abi --lds %S/Inputs/abi/link.ld %S/Inputs/abi/lib.mlir %S/Inputs/abi/app.mlir %S/Inputs/abi/test.mlir
// RUN: not r0-gen abi --lds %S/Inputs/abi/link.ld %S/Inputs/abi/lib.mlir %S/Inputs/abi/app.mlir %S/Inputs/abi/bad.mlir | FileCheck %s --check-prefix=BAD
// RUN: r0-gen abi --unused guest/test %S/Inputs/abi/lib.mlir %S/Inputs/abi/app.mlir %S/Inputs/abi/test.mlir %S/Inputs/abi/lib.mlir %S/Inputs/abi/boot.mlir | FileCheck %s --check-prefix=UNUSED

// BAD-DAG: abi: 'used' declared as !llvm.func<i64 (i32)> in guest/bad.mlir, defined as !llvm.func<i64 (i64)> in guest/lib.mlir
// BAD-DAG: abi: 'missing' is declared in guest/bad.mlir but never defined
// BAD-DAG: abi: 'nobody' is defined 2 times: guest/lib.mlir guest/bad.mlir
// BAD-DAG: abi: 'table' declared as !llvm.array<0 x i32> in guest/bad.mlir, defined as !llvm.array<3 x i64> in guest/lib.mlir

// Public symbols outside guest/test that only tests (or nobody) reference.
// lib.mlir is given twice (one source lowered into two images) and read once;
// boot.mlir (production image only) makes `main` production-used.
// UNUSED-NOT: guest/app.mlir:
// UNUSED: guest/lib.mlir:
// UNUSED-NEXT:   asm_user
// UNUSED-NEXT:   nobody
// UNUSED-NEXT:   only_test
// UNUSED-NEXT:   table
// UNUSED-NOT: {{used|helper}}
