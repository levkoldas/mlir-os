// RUN: r0-opt %s -split-input-file -verify-diagnostics

func.func private @c(!llvm.ptr) attributes {work.continuation}
func.func @spawn_continuation(%a: !llvm.ptr) -> !llvm.ptr {
  // expected-error@+1 {{'c' is a work.continuation function; use work.start}}
  %t = work.spawn @c(%a) io
  return %t : !llvm.ptr
}

// -----

func.func private @f(!llvm.ptr) -> i64
func.func @start_task(%a: !llvm.ptr) -> i1 {
  // expected-error@+1 {{'f' is not a work.continuation function}}
  %ok = work.start @f(%a) io
  return %ok : i1
}

// -----

func.func private @g(i64) -> i64
func.func @spawn_type(%a: !llvm.ptr) -> !llvm.ptr {
  // expected-error@+1 {{'g' must have type (!llvm.ptr) -> i64}}
  %t = work.spawn @g(%a) batch
  return %t : !llvm.ptr
}

// -----

func.func @missing(%a: !llvm.ptr) -> !llvm.ptr {
  // expected-error@+1 {{'nowhere' does not name a func.func}}
  %t = work.spawn @nowhere(%a) batch
  return %t : !llvm.ptr
}

// -----

func.func @f() -> !llvm.ptr {
  // expected-error@+1 {{'nope' does not name a func.func or llvm.func}}
  %p = work.fn_addr @nope
  return %p : !llvm.ptr
}

// -----

llvm.mlir.global internal @g(0 : i64) : i64
func.func @f() -> !llvm.ptr {
  // expected-error@+1 {{'g' does not name a func.func or llvm.func}}
  %p = work.fn_addr @g
  return %p : !llvm.ptr
}

// -----

func.func @f() -> !llvm.ptr {
  // expected-error@+1 {{field must be @percpu::@<field>, got @task::@x}}
  %p = work.percpu_ref @task::@x
  return %p : !llvm.ptr
}

// -----

func.func @pfor_arg(%n: i64) {
  // expected-error@+1 {{body must take the iteration number as one i64 argument}}
  work.parallel_for %n to %n {
  ^bb0(%i: i32):
    work.parallel_yield
  }
  return
}

// -----

func.func private @g(i64) -> i64
func.func @group_spawn_type(%a: !llvm.ptr) {
  %g = work.group_new
  // expected-error@+1 {{'g' must have type (!llvm.ptr) -> i64}}
  work.group_spawn %g, @g(%a) batch
  return
}

// -----

func.func private @g(!llvm.ptr) -> i64
func.func @spawn_both(%a: !llvm.ptr, %c: i64) -> !llvm.ptr {
  // expected-error@+1 {{takes either 'on' (pinned) or 'near' (preferred), not both}}
  %t = work.spawn @g(%a) io on %c near %c
  return %t : !llvm.ptr
}

// -----

func.func @check_in_task() {
  // expected-error@+1 {{is only valid in a work.continuation function}}
  work.yield_check every 4
  return
}

// -----

llvm.func @k(!llvm.ptr, !llvm.ptr) -> i64
llvm.func @rates(%c: !llvm.ptr, %s: !llvm.ptr) {
  // expected-error@+1 {{has 1 ports but 2 rates}}
  work.fire @k(%c) ports(%s) consume [1] produce [1]
  llvm.return
}

// -----

llvm.func @k2(!llvm.ptr) -> i64
llvm.func @arity(%c: !llvm.ptr, %s: !llvm.ptr) {
  // expected-error@+1 {{kernel 'k2' must take 2 pointers (ctx, ports) and return i64}}
  work.fire @k2(%c) ports(%s) consume [1] produce []
  llvm.return
}

// -----

func.func @reduce_args(%n: i64) -> i64 {
  // expected-error@+1 {{body must take the iteration number as one i64 argument}}
  %r = work.parallel_reduce addi %n to %n {
  ^bb0(%i: i32):
    %z = arith.constant 0 : i64
    work.reduce_yield %z
  }
  return %r : i64
}

// -----

func.func private @plain_cont(%a: !llvm.ptr) attributes {work.continuation} {
  return
}
func.func @handoff_not_resume(%s: !llvm.ptr, %k: i64) -> i1 {
  // expected-error@+1 {{'plain_cont' is not the resume form of a continuation}}
  %e = work.handoff @plain_cont(%s, %k) io
  return %e : i1
}

// -----

func.func private @two(%s: !llvm.ptr, %k: i64) attributes {work.continuation, work.resume_points = 2 : i64} {
  return
}
func.func @handoff_range(%s: !llvm.ptr) -> i1 {
  %c3 = arith.constant 3 : i64
  // expected-error@+1 {{point 3 is not in 1..2}}
  %e = work.handoff @two(%s, %c3) io
  return %e : i1
}

// -----

func.func private @task_fn(%a: !llvm.ptr) -> i64 {
  %c = arith.constant 0 : i64
  return %c : i64
}
func.func @run_task(%a: !llvm.ptr) {
  // expected-error@+1 {{'task_fn' is not a work.continuation function}}
  work.run @task_fn(%a) io
  return
}
