// RUN: r0-opt %s --ring0-split-continuations | FileCheck %s
// RUN: r0-opt %s --ring0-split-continuations | FileCheck %s --check-prefix=TAIL
// RUN: r0-opt %s --ring0-split-continuations --ring0-lower-work --convert-func-to-llvm --convert-cf-to-llvm --convert-arith-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | opt -passes='default<O2>' -S | FileCheck %s --check-prefix=IR

// work.run becomes a call of the inline clone for its class; the original
// continuation, now unreferenced, is gone.
// CHECK-LABEL: func.func @starter
// CHECK: call @cont__run_io(%{{.*}}) : (!llvm.ptr) -> ()
// CHECK-NOT: work.run
func.func @starter(%o: !llvm.ptr) {
  work.run @cont(%o) io
  return
}

// A continuation also started by work.start keeps its original form.
// CHECK-LABEL: func.func @both
// CHECK: work.start @twice
// CHECK: call @twice__run_batch
// CHECK: call @twice__run_batch
// CHECK: func.func private @twice(%{{.*}}: !llvm.ptr) attributes {work.continuation}
func.func @both(%o: !llvm.ptr) -> i1 {
  %ok = work.start @twice(%o) batch
  work.run @twice(%o) batch
  work.run @twice(%o) batch
  return %ok : i1
}

// No suspension point: the inline clone is the whole body, no resume form.
// TAIL-NOT: @twice__resume
// TAIL: func.func private @twice__run_batch
// TAIL-NOT: work.handoff
// TAIL: return
func.func private @twice(%o: !llvm.ptr) attributes {work.continuation} {
  %c2 = arith.constant 2 : i64
  llvm.store %c2, %o : i64, !llvm.ptr
  return
}

// Values crossing a block: %o (slot 0), %p (slot 8), %v (slot 16); the
// constant is rematerialised instead.
func.func private @cont(%o: !llvm.ptr) attributes {work.continuation} {
  %c1 = arith.constant 1 : i64
  %p = llvm.getelementptr %o[8] : (!llvm.ptr) -> !llvm.ptr, i8
  %v = work.wait %o
  %s = arith.addi %v, %c1 : i64
  llvm.store %s, %p : i64, !llvm.ptr
  work.yield
  llvm.store %v, %p : i64, !llvm.ptr
  return
}

// CHECK-NOT: func.func private @cont(

// Resume form: copies the record, then enters at the point.
// CHECK-LABEL: func.func private @cont__resume
// CHECK-SAME: (%[[SPILL:[a-z0-9]+]]: !llvm.ptr, %[[K:[a-z0-9]+]]: i64)
// CHECK-SAME: attributes {work.continuation, work.resume_points = 2 : i64}
// CHECK: %[[N:.*]] = llvm.mlir.constant(24 : i64) : i64
// CHECK: %[[AREA:.*]] = llvm.alloca %[[N]] x i8 {alignment = 8 : i64}
// CHECK: "llvm.intr.memcpy"(%[[AREA]], %[[SPILL]], %[[N]]) <{isVolatile = false}>
// CHECK: cf.switch %[[K]] : i64, [
// CHECK-NEXT: default: ^[[TRAP:[a-z0-9]+]],
// CHECK-NEXT: 1: ^[[P1:[a-z0-9]+]],
// CHECK-NEXT: 2: ^[[P2:[a-z0-9]+]]
// CHECK: ^[[P1]]:
// CHECK: %[[OA:.*]] = llvm.getelementptr inbounds %[[AREA]][0]
// CHECK: %[[O:.*]] = llvm.load %[[OA]] : !llvm.ptr -> !llvm.ptr
// CHECK: %[[V:.*]] = work.wait %[[O]]
// CHECK: llvm.getelementptr inbounds %[[AREA]][16]
// CHECK: llvm.store %[[V]]
// CHECK: ^[[P2]]:
// CHECK-NEXT: work.yield
// CHECK: ^[[TRAP]]:
// CHECK-NEXT: llvm.unreachable

// Inline clone: poll, fast path without the point, otherwise spill the
// dominating values and hand off; without a frame, wait in place.
// CHECK-LABEL: func.func private @cont__run_io
// CHECK-SAME: (%[[A:.*]]: !llvm.ptr)
// CHECK-NOT: work.continuation
// CHECK: %[[SP:.*]] = llvm.alloca
// CHECK: %[[RDY:.*]] = llvm.call @wait_signalled(%[[A]]) : (!llvm.ptr) -> i1
// CHECK: cf.cond_br %[[RDY]], ^[[FAST:[a-z0-9]+]], ^[[TRY:[a-z0-9]+]]
// CHECK: ^[[TRY]]:
// CHECK: llvm.store %[[A]]
// CHECK: llvm.store
// CHECK: %[[C1:.*]] = arith.constant 1 : i64
// CHECK: %[[IN:.*]] = work.handoff @cont__resume(%[[SP]], %[[C1]]) io
// CHECK: cf.cond_br %[[IN]], ^[[DONE:[a-z0-9]+]], ^[[SLOW:[a-z0-9]+]]
// CHECK: ^[[DONE]]:
// CHECK-NEXT: return
// CHECK: ^[[FAST]]:
// CHECK: llvm.call @wait_value(%[[A]]) : (!llvm.ptr) -> i64
// CHECK: ^[[SLOW]]:
// CHECK: work.wait %[[A]]
// CHECK: work.handoff @cont__resume(%[[SP]], %{{.*}}) io
// CHECK: work.yield

// After CoroSplit and O2: the frame comes from the resume form's ramp,
// called by work_frame_enter; the inline clone allocates none itself.
// IR-LABEL: define {{.*}}ptr @cont__resume(ptr {{.*}}, i64 {{.*}})
// IR: call ptr @work_frame_alloc(
// IR-LABEL: define void @cont__run_io(
// IR-NOT: @work_frame_alloc
// IR: call i1 @wait_signalled(
// IR-NOT: @work_frame_alloc
// IR: call i1 @work_frame_enter(ptr nonnull @cont__resume, ptr nonnull %{{.*}}, i64 1, i32 1)
// IR-NOT: @work_frame_alloc
// IR: call i64 @wait_block(
// IR-NOT: @work_frame_alloc
// IR: call i1 @work_frame_enter(ptr nonnull @cont__resume, ptr nonnull %{{.*}}, i64 2, i32 1)
// IR-NOT: @work_frame_alloc
// IR-LABEL: define void @twice__run_batch(
