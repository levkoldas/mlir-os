// RUN: r0-opt %s --ring0-lower-library -split-input-file -verify-diagnostics | FileCheck %s

// Each op branches once on the ring layout operand.
// CHECK-LABEL: func.func @q(
// CHECK-SAME: %[[P:[a-z0-9]+]]: i1) -> i32
// CHECK: llvm.cond_br %[[P]], ^[[PP:.*]], ^[[PS:.*]]
// CHECK: ^[[PP]]:
// CHECK: llvm.call @vq_packed_publish
// CHECK: ^[[PS]]:
// CHECK: llvm.call @vq_split_publish
// CHECK: llvm.cond_br %[[P]]
// CHECK: %[[KP:.*]] = llvm.call @vq_packed_kick({{.*}}) : (!llvm.ptr) -> i1
// CHECK: llvm.br ^[[K:.*]](%[[KP]] : i1)
// CHECK: %[[KS:.*]] = llvm.call @vq_split_kick({{.*}}) : (!llvm.ptr) -> i1
// CHECK: llvm.br ^[[K]](%[[KS]] : i1)
// CHECK: ^[[K]](%[[N:.*]]: i1):
// CHECK: llvm.cond_br %[[P]]
// CHECK: %[[A:.*]] = llvm.call @vq_packed_reap
// CHECK: llvm.br ^[[M:.*]](%[[A]] : i64)
// CHECK: %[[B:.*]] = llvm.call @vq_split_reap
// CHECK: llvm.br ^[[M]](%[[B]] : i64)
// CHECK: ^[[M]](%[[R:.*]]: i64):
// CHECK: llvm.icmp "ne" %[[R]]
// CHECK: llvm.trunc %[[R]] : i64 to i16
// CHECK: llvm.lshr %[[R]]
func.func @q(%q: !llvm.ptr, %h: i16, %packed: i1) -> i32 {
  io.vq_publish %q, %h, %packed
  %n = io.vq_kick %q, %packed
  %head, %len, %ok = io.vq_reap %q, %packed
  return %len : i32
}

// -----

func.func @nested(%q: !llvm.ptr, %packed: i1, %c: i1) {
  scf.if %c {
    // expected-error@+1 {{must be in CFG form (run convert-scf-to-cf)}}
    %n = io.vq_kick %q, %packed
  }
  return
}
