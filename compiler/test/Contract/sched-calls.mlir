// RUN: r0-opt %s --ring0-contract -split-input-file -verify-diagnostics

// Outside guest/sched and guest/core, scheduler entry points are reached
// through the work dialect.
module {
  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @f(%fn: !llvm.ptr, %a: !llvm.ptr) {
    %c = llvm.mlir.constant(1 : i32) : i32
    // expected-error@+1 {{direct call to @sched_spawn outside guest/sched and guest/core; use work.spawn/work.join/work.wait/work.wake}}
    %t = llvm.call @sched_spawn(%fn, %a, %c) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    llvm.return
  }
} loc("guest/net/x.mlir":1:1)

// -----

module {
  func.func private @wait_wake(!llvm.ptr, i64)
  func.func @g(%w: !llvm.ptr, %v: i64) {
    // expected-error@+1 {{direct call to @wait_wake outside guest/sched and guest/core; use work.spawn/work.join/work.wait/work.wake}}
    func.call @wait_wake(%w, %v) : (!llvm.ptr, i64) -> ()
    return
  }
} loc("guest/test/net/y_test.mlir":1:1)

// -----

// The scheduler itself and its tests call them directly.
module {
  llvm.func @wait_block(!llvm.ptr) -> i64
  llvm.func @h(%w: !llvm.ptr) -> i64 {
    %v = llvm.call @wait_block(%w) : (!llvm.ptr) -> i64
    llvm.return %v : i64
  }
} loc("guest/test/sched/z_test.mlir":1:1)

// -----

module {
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.func @k(%t: !llvm.ptr) -> i64 {
    %v = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
    llvm.return %v : i64
  }
} loc("guest/core/w.mlir":1:1)
