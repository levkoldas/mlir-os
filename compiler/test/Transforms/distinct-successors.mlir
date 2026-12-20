// RUN: r0-opt %s --ring0-distinct-successors | FileCheck %s
// Translation is reproducible: two runs of mlir-translate on the pass's
// output give the same LLVM IR.
// RUN: r0-opt %s --ring0-distinct-successors -o %t.mlir
// RUN: mlir-translate --mlir-to-llvmir %t.mlir -o %t.1.ll
// RUN: mlir-translate --mlir-to-llvmir %t.mlir -o %t.2.ll
// RUN: mlir-translate --mlir-to-llvmir %t.mlir -o %t.3.ll
// RUN: diff %t.1.ll %t.2.ll
// RUN: diff %t.1.ll %t.3.ll

// Cases 1, 3 and 4 share ^join with different arguments: the first keeps
// the edge, the later two get forwarding blocks right after the switch's
// block, in case order, each branching on with its case's arguments.
// ^plain has no arguments and is left repeated.
// CHECK-LABEL: llvm.func @sw
// CHECK: llvm.switch %arg0 : i64, ^bb4 [
// CHECK-NEXT: 0: ^bb4,
// CHECK-NEXT: 1: ^bb3(%{{.*}} : i64),
// CHECK-NEXT: 2: ^bb4,
// CHECK-NEXT: 3: ^bb1,
// CHECK-NEXT: 4: ^bb2
// CHECK: ^bb1:
// CHECK-NEXT: llvm.br ^bb3(%[[B:.*]] : i64)
// CHECK: ^bb2:
// CHECK-NEXT: llvm.br ^bb3(%[[C:.*]] : i64)
// CHECK: ^bb3(%{{.*}}: i64):
llvm.func @sw(%x: i64) -> i64 {
  %a = llvm.mlir.constant(1 : i64) : i64
  %b = llvm.mlir.constant(2 : i64) : i64
  %c = llvm.mlir.constant(3 : i64) : i64
  llvm.switch %x : i64, ^plain [
    0: ^plain,
    1: ^join(%a : i64),
    2: ^plain,
    3: ^join(%b : i64),
    4: ^join(%c : i64)
  ]
^join(%v: i64):
  llvm.return %v : i64
^plain:
  %z = llvm.mlir.constant(0 : i64) : i64
  llvm.return %z : i64
}

// A conditional branch with both edges to one block: the false edge is
// forwarded.
// CHECK-LABEL: llvm.func @cond
// CHECK: llvm.cond_br %arg0, ^bb2(%{{.*}} : i64), ^bb1
// CHECK: ^bb1:
// CHECK-NEXT: llvm.br ^bb2(
llvm.func @cond(%p: i1) -> i64 {
  %a = llvm.mlir.constant(1 : i64) : i64
  %b = llvm.mlir.constant(2 : i64) : i64
  llvm.cond_br %p, ^join(%a : i64), ^join(%b : i64)
^join(%v: i64):
  llvm.return %v : i64
}
