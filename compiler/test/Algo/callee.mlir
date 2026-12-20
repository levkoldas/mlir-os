// RUN: r0-opt %s --ring0-lower-library -split-input-file -verify-diagnostics | FileCheck %s

// Lowered inside the callee's own module: a func.call to the definition.
// CHECK-LABEL: func.func @crc32c
// CHECK-LABEL: func.func @user
// CHECK: call @crc32c(%{{.*}}, %{{.*}}, %{{.*}}) : (i32, !llvm.ptr, i64) -> i32
// CHECK-NOT: llvm.func @crc32c
func.func @crc32c(%s: i32, %p: !llvm.ptr, %n: i64) -> i32 {
  return %s : i32
}
func.func @user(%s: i32, %p: !llvm.ptr, %n: i64) -> i32 {
  %c = algo.crc crc32c %s, %p, %n
  return %c : i32
}

// -----

// A callee whose signature differs from the op's ABI is rejected.
func.func private @sort_u64_par(!llvm.ptr)
func.func @bad(%p: !llvm.ptr, %n: i64) {
  // expected-error@+1 {{guest function 'sort_u64_par' has type '(!llvm.ptr) -> ()', the lowering needs '(!llvm.ptr, i64) -> ()'}}
  algo.sort %p, %n
  return
}

// -----

llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64) -> i32
func.func @bad_llvm(%p: !llvm.ptr, %n: i64) {
  // expected-error@+1 {{guest function 'sha256_digest' has type}}
  algo.hash sha256 %p, %p, %n
  return
}
