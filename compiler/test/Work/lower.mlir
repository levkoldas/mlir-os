// RUN: r0-opt %s --ring0-lower-work | FileCheck %s
// RUN: r0-opt %s --ring0-lower-work --convert-func-to-llvm --convert-cf-to-llvm --convert-arith-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | opt -passes='default<O2>' -S | FileCheck %s --check-prefix=SPLIT

// CHECK-LABEL: func.func @stackful
// CHECK: %[[T:.*]] = llvm.call @sched_spawn(%{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
// CHECK: llvm.call @sched_spawn_continuation(%{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32) -> i1
// CHECK: llvm.call @sched_join(%[[T]]) : (!llvm.ptr) -> i64
// CHECK: llvm.call @wait_block(%{{.*}}) : (!llvm.ptr) -> i64
// CHECK: llvm.call @wait_wake(%{{.*}}, %{{.*}}) : (!llvm.ptr, i64) -> ()
// CHECK: llvm.call @sched_yield() : () -> ()
// CHECK: llvm.intr.coro.resume
// CHECK: llvm.call_intrinsic "llvm.coro.done"
// CHECK: llvm.call_intrinsic "llvm.coro.destroy"
func.func @stackful(%o: !llvm.ptr, %v: i64) -> !llvm.ptr {
  %t = work.spawn @plain(%o) io
  %ok = work.start @waiter(%o) interactive
  %r = work.join %t
  %w = work.wait %o
  work.wake %o, %w
  work.yield
  work.resume %o
  %d = work.is_done %o
  work.destroy %o
  return %o : !llvm.ptr
}
func.func private @plain(!llvm.ptr) -> i64

// A pinned spawn passes the CPU as a fourth argument.
// CHECK-LABEL: func.func @pinned
// CHECK-SAME: (%[[O:.*]]: !llvm.ptr, %[[CPU:.*]]: i64)
// CHECK: %[[C:.*]] = llvm.mlir.constant(2 : i32) : i32
// CHECK: llvm.call @sched_spawn_on(%{{.*}}, %[[O]], %[[C]], %[[CPU]]) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
func.func @pinned(%o: !llvm.ptr, %cpu: i64) -> !llvm.ptr {
  %t = work.spawn @plain(%o) batch on %cpu
  return %t : !llvm.ptr
}

// A preferred CPU passes it the same way to sched_spawn_near.
// CHECK-LABEL: func.func @near
// CHECK-SAME: (%[[O:.*]]: !llvm.ptr, %[[CPU:.*]]: i64)
// CHECK: %[[C:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK: llvm.call @sched_spawn_near(%{{.*}}, %[[O]], %[[C]], %[[CPU]]) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
func.func @near(%o: !llvm.ptr, %cpu: i64) -> !llvm.ptr {
  %t = work.spawn @plain(%o) io near %cpu
  return %t : !llvm.ptr
}

// A continuation: the ramp allocates the frame (returning null when that
// fails) and suspends before the body; waits and yields are suspension
// points; the return is the final suspension.
// CHECK-LABEL: func.func @waiter(%{{.*}}: !llvm.ptr) -> !llvm.ptr
// CHECK-SAME: passthrough = ["presplitcoroutine"]
// CHECK: llvm.intr.coro.id
// CHECK: %[[MEM:.*]] = llvm.call @work_frame_alloc
// CHECK: llvm.icmp "eq" %[[MEM]]
// CHECK: llvm.cond_br
// CHECK: return %{{.*}} : !llvm.ptr
// CHECK: llvm.intr.coro.begin
// CHECK: llvm.mlir.none
// CHECK: llvm.intr.coro.suspend
// CHECK: llvm.switch
// CHECK: llvm.intr.coro.save
// CHECK: llvm.call @wait_register
// CHECK: llvm.cond_br
// CHECK: llvm.intr.coro.suspend
// CHECK: llvm.switch
// CHECK: llvm.call @wait_value
// CHECK: llvm.intr.coro.save
// CHECK: llvm.call @work_frame_ready
// CHECK: llvm.intr.coro.suspend
// CHECK: llvm.intr.coro.free
// CHECK: llvm.call @work_frame_free
// CHECK: llvm.intr.coro.end
// CHECK: return %{{.*}} : !llvm.ptr
// CHECK-NOT: work.continuation
func.func @waiter(%a: !llvm.ptr) attributes {work.continuation} {
  %x = llvm.load %a : !llvm.ptr -> i64
  %obj = llvm.mlir.addressof @slot : !llvm.ptr
  %v = work.wait %obj
  %s = arith.addi %v, %x : i64
  work.yield
  llvm.store %s, %obj : i64, !llvm.ptr
  return
}
llvm.mlir.global internal @slot(0 : i64) : i64

// A continuation declared here and defined elsewhere is a ramp too.
// CHECK-LABEL: func.func private @elsewhere(!llvm.ptr) -> !llvm.ptr
func.func private @elsewhere(!llvm.ptr) attributes {work.continuation}
func.func @start_elsewhere(%a: !llvm.ptr) -> i1 {
  %ok = work.start @elsewhere(%a) batch
  return %ok : i1
}

// After CoroSplit the ramp only allocates and initialises the frame; the
// resume and destroy clones exist and the frame holds the value live across
// the wait (%x) and the sum live across the yield, but no other locals.
// SPLIT-LABEL: define {{.*}}ptr @waiter(ptr
// SPLIT: call ptr @work_frame_alloc(i64 [[SIZE:[0-9]+]])
// SPLIT: icmp eq ptr
// SPLIT-NOT: call {{.*}}@wait_register
// SPLIT: ret ptr
// SPLIT: define internal void @waiter.resume(
// SPLIT: call {{.*}}i1 @wait_register
// SPLIT: call {{.*}}i64 @wait_value
// SPLIT: call void @work_frame_ready
// SPLIT: define internal void @waiter.destroy(
// SPLIT: call void @work_frame_free

// Groups: calls; the stackful wait releases the group.
// CHECK-LABEL: func.func @group_task
// CHECK: %[[G:.*]] = llvm.call @work_group_new() : () -> !llvm.ptr
// CHECK: %[[C:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK: llvm.call @work_group_spawn(%[[G]], %{{.*}}, %{{.*}}, %[[C]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32) -> ()
// CHECK: llvm.call @work_group_wait(%[[G]]) : (!llvm.ptr) -> ()
func.func @group_task(%o: !llvm.ptr) {
  %g = work.group_new
  work.group_spawn %g, @plain(%o) io
  work.group_wait %g
  return
}

// In a continuation the wait is a suspension point: seal, then register
// on the group's wait object unless every child is done; the group is
// released after the resume.
// CHECK-LABEL: func.func @group_cont(%{{.*}}: !llvm.ptr) -> !llvm.ptr
// CHECK: llvm.call @work_group_new
// CHECK: llvm.intr.coro.save
// CHECK: %[[D:.*]] = llvm.call @work_group_seal
// CHECK: llvm.cond_br %[[D]]
// CHECK: llvm.call @work_group_waitobj
// CHECK: llvm.call @wait_register
// CHECK: llvm.intr.coro.suspend
// CHECK: llvm.call @work_group_free
func.func @group_cont(%o: !llvm.ptr) attributes {work.continuation} {
  %g = work.group_new
  work.group_spawn %g, @plain(%o) batch
  work.group_wait %g
  return
}

// A parallel loop: the body is outlined over [lo, hi) with its captures
// in an entry-block environment; constants are cloned, not captured.
// CHECK-LABEL: func.func @pfor(
// CHECK-SAME: %[[P:.*]]: !llvm.ptr, %[[N:.*]]: i64, %[[K:.*]]: i64)
// CHECK: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK: %[[ENV:.*]] = llvm.alloca %[[ONE]] x !llvm.struct<(i64, ptr)>
// CHECK: %[[F0:.*]] = llvm.getelementptr %[[ENV]][0, 0]
// CHECK: llvm.store %[[K]], %[[F0]]
// CHECK: %[[F1:.*]] = llvm.getelementptr %[[ENV]][0, 1]
// CHECK: llvm.store %[[P]], %[[F1]]
// CHECK: %[[FN:.*]] = constant @pfor__pfor
// CHECK: %[[BODY:.*]] = builtin.unrealized_conversion_cast %[[FN]]
// CHECK: %[[G0:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: %[[COST:.*]] = llvm.mlir.constant({{[0-9]+}} : i64) : i64
// CHECK: %[[CLS:.*]] = llvm.mlir.constant(-1 : i64) : i64
// CHECK: llvm.call @work_parallel_for(%[[BODY]], %[[ENV]], %{{.*}}, %[[N]], %[[G0]], %[[COST]], %[[CLS]])
// CHECK-NOT: work.parallel
// CHECK-LABEL: func.func private @pfor__pfor(
// CHECK-SAME: %[[E:.*]]: !llvm.ptr, %[[LO:.*]]: i64, %[[HI:.*]]: i64)
// CHECK: arith.constant 3 : i64
// CHECK: llvm.load
// CHECK: llvm.load
// CHECK: llvm.br ^[[HEAD:.*]](%[[LO]] : i64)
// CHECK: ^[[HEAD]](%[[IV:.*]]: i64):
// CHECK: %[[MORE:.*]] = llvm.icmp "slt" %[[IV]], %[[HI]]
// CHECK: llvm.cond_br %[[MORE]]
// CHECK: arith.muli
// CHECK: llvm.br ^[[LATCH:.*]](%{{.*}} : i64)
// CHECK: ^[[LATCH]](%[[J:.*]]: i64):
// CHECK: llvm.add %[[J]]
// CHECK: return
func.func @pfor(%p: !llvm.ptr, %n: i64, %k: i64) {
  %c0 = arith.constant 0 : i64
  %c3 = arith.constant 3 : i64
  work.parallel_for %c0 to %n {
  ^bb0(%i: i64):
    %a = arith.muli %i, %c3 : i64
    %b = arith.addi %a, %k : i64
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %b, %q : i64, !llvm.ptr
    work.parallel_yield
  }
  return
}

// A task class chosen for the split-off tasks is passed as its number.
// CHECK-LABEL: func.func @pfor_class(
// CHECK: %[[ICLS:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.call @work_parallel_for({{.*}}, %[[ICLS]])
func.func @pfor_class(%p: !llvm.ptr, %n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  work.parallel_for %c0 to %n grain %c1 class interactive {
  ^bb0(%i: i64):
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %i, %q : i64, !llvm.ptr
    work.parallel_yield
  }
  return
}

// A blocking loop calls the eager runtime entry (no cost operand) and is
// outlined even with constant bounds inside the static serial budget.
// CHECK-LABEL: func.func @pfor_blocking(
// CHECK: %[[BCLS:.*]] = llvm.mlir.constant(-1 : i64) : i64
// CHECK: llvm.call @work_parallel_for_blocking(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[BCLS]]) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
// CHECK-LABEL: func.func private @pfor_blocking__pfor(
func.func @pfor_blocking(%p: !llvm.ptr) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  work.parallel_for %c0 to %c2 grain %c1 blocking {
  ^bb0(%i: i64):
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %i, %q : i64, !llvm.ptr
    work.parallel_yield
  }
  return
}

// Nested loops: the outer one is outlined first, so the inner loop's
// environment lives in the outlined body's frame.
// CHECK-LABEL: func.func @nest(
// CHECK: llvm.call @work_parallel_for
// CHECK-LABEL: func.func private @nest__pfor(
// CHECK: llvm.alloca
// CHECK: llvm.call @work_parallel_for
// CHECK-LABEL: func.func private @nest__pfor__pfor(
func.func @nest(%p: !llvm.ptr, %n: i64) {
  %c0 = arith.constant 0 : i64
  work.parallel_for %c0 to %n {
  ^bb0(%i: i64):
    work.parallel_for %c0 to %n {
    ^bb0(%j: i64):
      %s = arith.addi %i, %j : i64
      %q = llvm.getelementptr %p[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %s, %q : i64, !llvm.ptr
      work.parallel_yield
    }
    work.parallel_yield
  }
  return
}
