// RUN: r0-opt %s --ring0-lower-work | FileCheck %s
// RUN: r0-opt %s --ring0-lower-work --convert-func-to-llvm --convert-cf-to-llvm --convert-arith-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=IR

// A reduction with a dynamic bound is outlined into body(env, lo, hi) ->
// partial and handed to the runtime with its combiner; the chunk loop
// carries LLVM's parallel-loop metadata (access group on every access).
// CHECK-LABEL: func.func @sum
// CHECK: %[[COST:.*]] = llvm.mlir.constant(3 : i64) : i64
// CHECK: %[[K:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.call @work_parallel_reduce(%{{.*}}, %{{.*}}, %{{.*}}, %arg0, %{{.*}}, %[[COST]], %[[K]])
// CHECK-LABEL: func.func private @sum__preduce(%{{.*}}: !llvm.ptr, %{{.*}}: i64, %{{.*}}: i64) -> i64
// CHECK: llvm.load {{.*}}access_groups
// CHECK: llvm.add
// CHECK: llvm.br {{.*}}loop_annotation
// IR: load i64, ptr {{.*}}!llvm.access.group
// IR: !{!"llvm.loop.parallel_accesses"
func.func @sum(%n: i64, %p: !llvm.ptr) -> i64 {
  %c0 = arith.constant 0 : i64
  %r = work.parallel_reduce addi %c0 to %n {
  ^bb0(%i: i64):
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    work.reduce_yield %v
  }
  return %r : i64
}

// Constant bounds whose static work is within the serial budget run
// inline: no outlined body, no runtime call (valid in a continuation).
// CHECK-LABEL: func.func @small
// CHECK-NOT: work_parallel
// CHECK: llvm.intr.umax
// CHECK: return
func.func @small() -> i64 {
  %c0 = arith.constant 0 : i64
  %c64 = arith.constant 64 : i64
  %r = work.parallel_reduce maxui %c0 to %c64 {
  ^bb0(%i: i64):
    work.reduce_yield %i
  }
  return %r : i64
}

// An explicit grain keeps constant bounds within the budget out of the
// static cut-off: the grain is the author's stealable unit (the static
// cost cannot see the work inside calls).
// CHECK-LABEL: func.func @small_grain
// CHECK: llvm.call @work_parallel_reduce(
// CHECK: llvm.call @work_parallel_for(
// CHECK: return
func.func @small_grain(%p: !llvm.ptr) -> i64 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %r = work.parallel_reduce maxui %c0 to %c2 grain %c1 {
  ^bb0(%i: i64):
    work.reduce_yield %i
  }
  work.parallel_for %c0 to %c2 grain %c1 {
  ^bb0(%i: i64):
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %i, %q : i64, !llvm.ptr
    work.parallel_yield
  }
  return %r : i64
}
// CHECK-LABEL: func.func @cont
// CHECK-NOT: work_parallel_for
// CHECK: llvm.store
func.func @cont(%p: !llvm.ptr) attributes {work.continuation} {
  %c0 = arith.constant 0 : i64
  %c8 = arith.constant 8 : i64
  work.parallel_for %c0 to %c8 {
  ^bb0(%i: i64):
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %i, %q : i64, !llvm.ptr
    work.parallel_yield
  }
  return
}

// SDF firings call their kernels; the mode dispatch is one switch with
// -EINVAL for an unknown mode.
// CHECK-LABEL: llvm.func @step
// CHECK: llvm.call @k(%arg0, %arg1, %arg1)
// CHECK: llvm.switch %arg2 : i64, ^[[BAD:.*]] [
// CHECK: llvm.mlir.constant(-22 : i64)
// CHECK: llvm.call @m0(
// CHECK: llvm.call @m1(
llvm.func @k(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
llvm.func @m0(!llvm.ptr, !llvm.ptr) -> i64
llvm.func @m1(!llvm.ptr, !llvm.ptr) -> i64
llvm.func @step(%c: !llvm.ptr, %s: !llvm.ptr, %mode: i64) -> i64 {
  work.fire @k(%c) ports(%s, %s) consume [2] produce [1]
  %r = work.mode_dispatch %mode [@m0, @m1] (%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
  llvm.return %r : i64
}
