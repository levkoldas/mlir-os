// Layout representations: reordered and packed placement, the access
// alignment a packed field gets, "auto" selection against the field access
// plan, and an "auto" struct a pinned (expect_size) struct embeds.
// RUN: r0-opt --ring0-lower-layout="defs=%S/Inputs/repr plan=%S/Inputs/repr.plan" %s | FileCheck %s
// RUN: not r0-opt --ring0-lower-layout="defs=%S/Inputs/repr plan=%S/Inputs/repr.plan" %S/Inputs/repr-atomic.mlir 2>&1 | FileCheck %s --check-prefix=ATOMIC
// ATOMIC: atomic access to field @pk::@b aligned to only 1

// CHECK-LABEL: func.func @sizes
// CHECK: %[[A:.*]] = llvm.mlir.constant(24 : i64)
// CHECK: %[[B:.*]] = llvm.mlir.constant(16 : i64)
// CHECK: %[[C:.*]] = llvm.mlir.constant(10 : i64)
// CHECK: %[[D:.*]] = llvm.mlir.constant(144 : i64)
// CHECK: return %[[A]], %[[B]], %[[C]], %[[D]]
func.func @sizes() -> (i64, i64, i64, i64) {
  %a = layout.size @nat
  %b = layout.size @re
  %c = layout.size @pk
  %d = layout.size @au
  return %a, %b, %c, %d : i64, i64, i64, i64
}

// CHECK-LABEL: func.func @offsets
// reordered: b 0, a 8, c 9; packed: b 1; auto picks hot-first: x 0, y 8,
// cold 16; the embedded auto struct keeps y at 136.
// CHECK: %[[RA:.*]] = llvm.mlir.constant(8 : i64)
// CHECK: %[[RC:.*]] = llvm.mlir.constant(9 : i64)
// CHECK: %[[PB:.*]] = llvm.mlir.constant(1 : i64)
// CHECK: %[[AY:.*]] = llvm.mlir.constant(8 : i64)
// CHECK: %[[AC:.*]] = llvm.mlir.constant(16 : i64)
// CHECK: %[[EY:.*]] = llvm.mlir.constant(136 : i64)
// CHECK: return %[[RA]], %[[RC]], %[[PB]], %[[AY]], %[[AC]], %[[EY]]
func.func @offsets() -> (i64, i64, i64, i64, i64, i64) {
  %ra = layout.offset @re::@a
  %rc = layout.offset @re::@c
  %pb = layout.offset @pk::@b
  %ay = layout.offset @au::@y
  %ac = layout.offset @au::@cold
  %ey = layout.offset @emb::@y
  return %ra, %rc, %pb, %ay, %ac, %ey : i64, i64, i64, i64, i64, i64
}

// A packed field is loaded at the alignment its offset guarantees.
// CHECK-LABEL: func.func @packed_load
// CHECK: llvm.load %{{.*}} {alignment = 1 : i64} : !llvm.ptr -> i64
func.func @packed_load(%p: !llvm.ptr) -> i64 {
  %v = layout.load %p, @pk::@b : !llvm.ptr -> i64
  return %v : i64
}
