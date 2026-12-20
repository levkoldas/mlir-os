// RUN: r0-opt %s | r0-opt | FileCheck %s

// CHECK: layout.const @K = 7
layout.const @K = 7
// CHECK: layout.struct @s align 16 expect_size 32 {
// CHECK-NEXT: layout.field @a : i8
// CHECK-NEXT: layout.field @b : !llvm.ptr count 2
// CHECK-NEXT: layout.field @c : @t count @K
layout.struct @s align 16 expect_size 32 {
  layout.field @a : i8
  layout.field @b : !llvm.ptr count 2
  layout.field @c : @t count @K
}

// CHECK-LABEL: func.func @uses
func.func @uses(%p: !llvm.ptr, %g: !llvm.ptr<256>, %i: i64, %v: i32) -> i64 {
  // CHECK: layout.addr %{{.*}}, @s::@b[%{{.*}}] : !llvm.ptr
  %a = layout.addr %p, @s::@b[%i] : !llvm.ptr
  // CHECK: layout.addr %{{.*}}, @s::@a : !llvm.ptr<256>
  %b = layout.addr %g, @s::@a : !llvm.ptr<256>
  // CHECK: layout.load %{{.*}}, @s::@w atomic acquire : !llvm.ptr -> i32
  %l = layout.load %p, @s::@w atomic acquire : !llvm.ptr -> i32
  // CHECK: layout.store %{{.*}}, %{{.*}}, @s::@w[%{{.*}}] : i32, !llvm.ptr
  layout.store %v, %p, @s::@w[%i] : i32, !llvm.ptr
  // CHECK: layout.size @s
  %n = layout.size @s
  // CHECK: layout.offset @s::@b
  %o = layout.offset @s::@b
  // CHECK: layout.constant @K
  %k = layout.constant @K
  return %n : i64
}
