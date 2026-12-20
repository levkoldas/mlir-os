// RUN: r0-opt %s --convert-scf-to-cf --ring0-split-continuations | FileCheck %s

// A suspension point that is the first op of a block with arguments (the
// before-region of an scf.while after scf-to-cf) is split off into a block
// of its own: the resume form's dispatch enters there without operands and
// the loop variable crosses into it through its spill slot.  The dispatch
// used to branch to the argument block with no operands (invalid IR).
// CHECK-LABEL: func.func private @loop__resume
// CHECK: %[[AREA:.*]] = llvm.alloca
// CHECK: cf.switch %{{.*}} : i64, [
// CHECK-NEXT: default: ^[[TRAP:bb[0-9]+]],
// CHECK-NEXT: 1: ^[[POINT:bb[0-9]+]]
// CHECK: ^{{bb[0-9]+}}(%[[I:.*]]: i64):
// CHECK-NEXT: %[[S:.*]] = llvm.getelementptr inbounds %[[AREA]][8]
// CHECK-NEXT: llvm.store %[[I]], %[[S]]
// CHECK-NEXT: cf.br ^[[POINT]]
// CHECK: ^[[POINT]]:
// CHECK: work.wait
// CHECK: %[[L:.*]] = llvm.getelementptr inbounds %[[AREA]][8]
// CHECK-NEXT: llvm.load %[[L]] : !llvm.ptr -> i64
// CHECK-LABEL: func.func private @loop__run_io
// CHECK: work.handoff @loop__resume
func.func @starter(%o: !llvm.ptr) {
  work.run @loop(%o) io
  return
}
func.func private @loop(%o: !llvm.ptr) attributes {work.continuation} {
  %c0 = arith.constant 0 : i64
  %c10 = arith.constant 10 : i64
  %r = scf.while (%i = %c0) : (i64) -> i64 {
    %v = work.wait %o
    %n = arith.addi %i, %v : i64
    %more = arith.cmpi slt, %n, %c10 : i64
    scf.condition(%more) %n : i64
  } do {
  ^bb0(%j: i64):
    scf.yield %j : i64
  }
  llvm.store %r, %o : i64, !llvm.ptr
  return
}
