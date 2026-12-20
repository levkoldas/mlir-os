// RUN: r0-opt --ring0-stack-lifetimes --split-input-file %s | FileCheck %s

// Straight line: a is dead before b is first used; c spans both.  Each
// object is live from its first to its last use.
// CHECK-LABEL: llvm.func @disjoint
// CHECK: %[[A:.*]] = llvm.alloca
// CHECK: %[[B:.*]] = llvm.alloca
// CHECK: %[[C:.*]] = llvm.alloca
// CHECK: llvm.intr.lifetime.start %[[C]]
// CHECK-NEXT: llvm.store %{{.*}}, %[[C]]
// CHECK-NEXT: llvm.intr.lifetime.start %[[A]]
// CHECK-NEXT: llvm.store %{{.*}}, %[[A]]
// CHECK-NEXT: llvm.load %[[A]]
// CHECK-NEXT: llvm.intr.lifetime.end %[[A]]
// CHECK-NEXT: llvm.intr.lifetime.start %[[B]]
// CHECK-NEXT: llvm.store %{{.*}}, %[[B]]
// CHECK-NEXT: llvm.load %[[B]]
// CHECK-NEXT: llvm.intr.lifetime.end %[[B]]
// CHECK-NEXT: llvm.load %[[C]]
// CHECK-NEXT: llvm.intr.lifetime.end %[[C]]
llvm.func @disjoint(%v: i64) -> i64 {
  %n8 = llvm.mlir.constant(8 : i64) : i64
  %n4 = llvm.mlir.constant(4 : i64) : i64
  %n1 = llvm.mlir.constant(1 : i64) : i64
  %a = llvm.alloca %n8 x i64 : (i64) -> !llvm.ptr
  %b = llvm.alloca %n4 x i64 : (i64) -> !llvm.ptr
  %c = llvm.alloca %n1 x i64 : (i64) -> !llvm.ptr
  llvm.store %v, %c : i64, !llvm.ptr
  llvm.store %v, %a : i64, !llvm.ptr
  %x = llvm.load %a : !llvm.ptr -> i64
  llvm.store %x, %b : i64, !llvm.ptr
  %y = llvm.load %b : !llvm.ptr -> i64
  %z = llvm.load %c : !llvm.ptr -> i64
  %s = llvm.add %y, %z : i64
  llvm.return %s : i64
}

// -----

// a is used before, in and after the loop: started before its first use,
// live through the loop, ended after its last use.  b is used only in the
// loop body and carries no value across iterations, but the back edge
// reaches its uses again, so it is started at the loop's entry (the end of
// the preheader) and ended where the loop exits.  c is used only after the
// loop.  A pointer passed to a function that only loads through it does
// not escape.
// CHECK-LABEL: llvm.func @loop
// CHECK: %[[A:.*]] = llvm.alloca
// CHECK: %[[B:.*]] = llvm.alloca
// CHECK: %[[C:.*]] = llvm.alloca
// CHECK: llvm.intr.lifetime.start %[[A]]
// CHECK-NEXT: llvm.store %{{.*}}, %[[A]]
// CHECK-NEXT: llvm.intr.lifetime.start %[[B]]
// CHECK-NEXT: llvm.br ^[[HEAD:.*]](
// CHECK: ^[[HEAD]](
// CHECK-NOT: lifetime
// CHECK: llvm.cond_br
// CHECK-NEXT: ^bb{{[0-9]+}}:
// CHECK-NEXT: llvm.intr.lifetime.end %[[B]]
// CHECK-NEXT: llvm.intr.lifetime.start %[[C]]
// CHECK-NEXT: llvm.store %{{.*}}, %[[C]]
// CHECK-NEXT: llvm.load %[[A]]
// CHECK-NEXT: llvm.intr.lifetime.end %[[A]]
// CHECK-NEXT: llvm.load %[[C]]
// CHECK-NEXT: llvm.intr.lifetime.end %[[C]]
llvm.func internal @peek(%p: !llvm.ptr) -> i64 {
  %v = llvm.load %p : !llvm.ptr -> i64
  llvm.return %v : i64
}
llvm.func @loop(%v: i64, %n: i64) -> i64 {
  %one = llvm.mlir.constant(1 : i64) : i64
  %a = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  %b = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  %c = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  llvm.store %v, %a : i64, !llvm.ptr
  llvm.br ^head(%one : i64)
^head(%i: i64):
  %x = llvm.call @peek(%a) : (!llvm.ptr) -> i64
  llvm.store %x, %b : i64, !llvm.ptr
  %y = llvm.load %b : !llvm.ptr -> i64
  %j = llvm.add %i, %y : i64
  %cond = llvm.icmp "slt" %j, %n : i64
  llvm.cond_br %cond, ^head(%j : i64), ^exit
^exit:
  llvm.store %j, %c : i64, !llvm.ptr
  %r = llvm.load %a : !llvm.ptr -> i64
  %s = llvm.load %c : !llvm.ptr -> i64
  %t = llvm.add %r, %s : i64
  llvm.return %t : i64
}

// -----

// A value carried across a loop's iterations through the object stays
// intact: the loop reads a before writing it, so a is live on the back edge
// and its only start is before the loop (never inside it, which would make
// the carried value poison).
// CHECK-LABEL: llvm.func @carried
// CHECK: %[[A:.*]] = llvm.alloca
// CHECK: llvm.intr.lifetime.start %[[A]]
// CHECK-NEXT: llvm.store %{{.*}}, %[[A]]
// CHECK-NEXT: llvm.br ^[[HEAD:.*]]
// CHECK: ^[[HEAD]]:
// CHECK-NOT: lifetime.start
// CHECK: llvm.cond_br
// CHECK: llvm.intr.lifetime.end %[[A]]
llvm.func @carried(%n: i64) -> i64 {
  %one = llvm.mlir.constant(1 : i64) : i64
  %a = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  llvm.store %one, %a : i64, !llvm.ptr
  llvm.br ^head
^head:
  %x = llvm.load %a : !llvm.ptr -> i64
  %y = llvm.add %x, %x : i64
  llvm.store %y, %a : i64, !llvm.ptr
  %c = llvm.icmp "slt" %y, %n : i64
  llvm.cond_br %c, ^head, ^exit
^exit:
  %r = llvm.load %a : !llvm.ptr -> i64
  llvm.return %r : i64
}

// -----

// One branch uses the object and the other does not: it ends at the start
// of the join it reaches no use from, on every path that had it live.
// CHECK-LABEL: llvm.func @branch
// CHECK: %[[A:.*]] = llvm.alloca
// CHECK: llvm.cond_br
// CHECK: llvm.intr.lifetime.start %[[A]]
// CHECK-NEXT: llvm.store
// CHECK-NEXT: llvm.load
// CHECK-NEXT: llvm.intr.lifetime.end %[[A]]
// CHECK-NOT: lifetime
// CHECK: llvm.return
llvm.func @branch(%c: i1, %v: i64) -> i64 {
  %one = llvm.mlir.constant(1 : i64) : i64
  %a = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  llvm.cond_br %c, ^use, ^join(%v : i64)
^use:
  llvm.store %v, %a : i64, !llvm.ptr
  %x = llvm.load %a : !llvm.ptr -> i64
  llvm.br ^join(%x : i64)
^join(%r: i64):
  llvm.return %r : i64
}

// -----

// Escaping addresses get no markers: one is stored to memory, the other
// passed to an external function.
// CHECK-LABEL: llvm.func @escape
// CHECK-NOT: lifetime
// CHECK: llvm.return
llvm.func @ext(!llvm.ptr)
llvm.func @escape(%g: !llvm.ptr) {
  %one = llvm.mlir.constant(1 : i64) : i64
  %a = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  %b = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  llvm.store %a, %g : !llvm.ptr, !llvm.ptr
  llvm.call @ext(%b) : (!llvm.ptr) -> ()
  llvm.return
}
