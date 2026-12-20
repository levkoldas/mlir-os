// RUN: r0-opt %s | r0-opt | FileCheck %s

// CHECK-LABEL: func.func @q
func.func @q(%q: !llvm.ptr, %h: i16, %p: i1) -> i32 {
  // CHECK: io.vq_publish %{{.*}}, %{{.*}}, %{{.*}}
  io.vq_publish %q, %h, %p
  // CHECK: %{{.*}} = io.vq_kick %{{.*}}, %{{.*}}
  %n = io.vq_kick %q, %p
  // CHECK: io.vq_reap %{{.*}}, %{{.*}}
  %head, %len, %ok = io.vq_reap %q, %p
  return %len : i32
}
