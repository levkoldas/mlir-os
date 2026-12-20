// RUN: r0-opt --ring0-eqsat --split-input-file %s | FileCheck %s

// Strength reduction and constant reassociation: x*8 + 1 + 2 becomes
// (x << 3) + 3; the multiply and the inner add disappear.
// CHECK-LABEL: func.func @arith
// CHECK-DAG: %[[C3:.*]] = arith.constant 3 : i64
// CHECK-DAG: %[[SH:.*]] = arith.shli %arg0, %{{.*}} : i64
// CHECK: %[[R:.*]] = arith.addi %[[SH]], %[[C3]] : i64
// CHECK-NOT: arith.muli
// CHECK: return %[[R]]
func.func @arith(%x: i64) -> i64 {
  %c8 = arith.constant 8 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %m = arith.muli %x, %c8 : i64
  %a = arith.addi %m, %c1 : i64
  %b = arith.addi %a, %c2 : i64
  return %b : i64
}

// -----

// x - x, x ^ x, (x | 0) & -1 and a select on a constant fold away.
// CHECK-LABEL: func.func @identities
// CHECK-DAG: %[[Z:.*]] = arith.constant 0 : i32
// CHECK-NOT: arith.subi
// CHECK-NOT: arith.xori
// CHECK-NOT: arith.select
// CHECK: return %[[Z]], %[[Z]], %arg0, %arg1
func.func @identities(%x: i32, %y: i32) -> (i32, i32, i32, i32) {
  %c0 = arith.constant 0 : i32
  %m1 = arith.constant -1 : i32
  %t = arith.constant true
  %s = arith.subi %x, %x : i32
  %r = arith.xori %x, %x : i32
  %o = arith.ori %x, %c0 : i32
  %a = arith.andi %o, %m1 : i32
  %sel = arith.select %t, %y, %x : i32
  return %s, %r, %a, %sel : i32, i32, i32, i32
}

// -----

// Store-to-load forwarding through the memory state token, and a second
// load of a field past a store to a disjoint field (same base, bytes 8..16
// vs 0..8) reuses the first load.
// CHECK-LABEL: func.func @forward
// CHECK: %[[F0:.*]] = llvm.load %arg0 : !llvm.ptr -> i64
// CHECK: llvm.store %arg1, %{{.*}} : i64, !llvm.ptr
// CHECK-NOT: llvm.load
// CHECK: %[[S1:.*]] = arith.addi %[[F0]], %[[F0]]
// CHECK: %[[S:.*]] = arith.addi %[[S1]], %arg1
// CHECK: return %[[S]]
func.func @forward(%p: !llvm.ptr, %v: i64) -> i64 {
  %a = llvm.load %p : !llvm.ptr -> i64
  %q = llvm.getelementptr %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.store %v, %q : i64, !llvm.ptr
  %b = llvm.load %p : !llvm.ptr -> i64
  %c = llvm.load %q : !llvm.ptr -> i64
  %s1 = arith.addi %a, %b : i64
  %s = arith.addi %s1, %c : i64
  return %s : i64
}

// -----

// Nested constant GEPs fold into one; overlapping stores block forwarding.
// CHECK-LABEL: func.func @overlap
// CHECK: llvm.getelementptr %arg0[12] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK: llvm.store
// CHECK: llvm.store
// CHECK: %[[L:.*]] = llvm.load
// CHECK: return %[[L]]
func.func @overlap(%p: !llvm.ptr, %v: i64, %w: i32) -> i64 {
  %q = llvm.getelementptr %p[4] : (!llvm.ptr) -> !llvm.ptr, i8
  %r = llvm.getelementptr %q[8] : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.store %v, %r : i64, !llvm.ptr
  %s = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.store %w, %s : i32, !llvm.ptr
  %l = llvm.load %r : !llvm.ptr -> i64
  return %l : i64
}

// -----

// An operation with unknown effects (a call) renews every state: no
// forwarding across it.  A volatile load is never modelled.
// CHECK-LABEL: func.func @barrier
// CHECK: llvm.store
// CHECK: call @opaque
// CHECK: %[[L:.*]] = llvm.load %arg0
// CHECK: llvm.load volatile %arg0
// CHECK: llvm.load volatile %arg0
func.func private @opaque()
func.func @barrier(%p: !llvm.ptr, %v: i64) -> (i64, i64, i64) {
  llvm.store %v, %p : i64, !llvm.ptr
  func.call @opaque() : () -> ()
  %l = llvm.load %p : !llvm.ptr -> i64
  %x = llvm.load volatile %p : !llvm.ptr -> i64
  %y = llvm.load volatile %p : !llvm.ptr -> i64
  return %l, %x, %y : i64, i64, i64
}

// -----

// Per-resource effect tokens: a plain store does not touch
// native.cpuid_state, so the second CPUID is the first; xsetbv writes it,
// so the third stays.
// CHECK-LABEL: func.func @cpuid
// CHECK: %{{.*}}, %[[A:[^,]*]], %{{.*}}, %{{.*}} = native.cpuid
// CHECK: llvm.store
// CHECK-NOT: native.cpuid
// CHECK: native.xsetbv
// CHECK: %{{.*}}, %[[C:[^,]*]], %{{.*}}, %{{.*}} = native.cpuid
// CHECK: return %[[A]], %[[A]], %[[C]]
func.func @cpuid(%l: i32, %p: !llvm.ptr, %v: i64) -> (i32, i32, i32) {
  %a:4 = native.cpuid %l, %l
  llvm.store %v, %p : i64, !llvm.ptr
  %b:4 = native.cpuid %l, %l
  native.xsetbv %l, %v
  %c:4 = native.cpuid %l, %l
  return %a#1, %b#1, %c#1 : i32, i32, i32
}

// -----

// Division by a power of two becomes a shift, remainder a mask; a
// division by a variable stays.
// CHECK-LABEL: func.func @divs
// CHECK: arith.divui %arg0, %arg1
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK-DAG: arith.shrui %arg0
// CHECK-DAG: arith.andi %arg0
func.func @divs(%x: i64, %y: i64, %p: !llvm.ptr) -> (i64, i64) {
  %c16 = arith.constant 16 : i64
  %q = arith.divui %x, %y : i64
  %d = arith.divui %x, %c16 : i64
  %r = arith.remui %x, %c16 : i64
  llvm.store %d, %p : i64, !llvm.ptr
  return %q, %r : i64, i64
}

// -----

// Rewritten arithmetic drops poison flags: the reassociated sum is a plain
// add even though the original adds were nsw.
// CHECK-LABEL: func.func @flags
// CHECK: %[[R:.*]] = arith.addi %arg0, %{{.*}} : i32
// CHECK-NOT: overflow
// CHECK: return %[[R]]
func.func @flags(%x: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %a = arith.addi %x, %c1 overflow<nsw> : i32
  %b = arith.addi %a, %c1 overflow<nsw> : i32
  return %b : i32
}

// -----

// Per-resource device effects (spec 40.1): port and MMIO accesses touch
// their own device resources and do not write memory, so the second load
// of %p is the first across outb, inb, mmio_store, mmio_load and rdtsc
// (with one global memory resource each of them renewed the memory state
// and both loads stayed).  The device accesses keep their order, and two
// rdtsc reads stay two values.  A plain store still forces the third load.
// CHECK-LABEL: func.func @device
// CHECK: %[[A:.*]] = llvm.load %arg0
// CHECK-NEXT: native.outb
// CHECK-NEXT: native.inb
// CHECK-NEXT: native.mmio_store
// CHECK-NEXT: native.mmio_load
// CHECK-NEXT: %[[T0:.*]] = native.rdtsc
// CHECK-NEXT: %[[T1:.*]] = native.rdtsc
// CHECK-NEXT: llvm.store
// CHECK-NEXT: %[[C:.*]] = llvm.load %arg0
// CHECK: return %[[A]], %[[A]], %[[C]], %[[T0]], %[[T1]]
func.func @device(%p: !llvm.ptr, %port: i16, %v: i8, %m: !llvm.ptr, %w: i32, %q: !llvm.ptr) -> (i64, i64, i64, i64, i64) {
  %a = llvm.load %p : !llvm.ptr -> i64
  native.outb %port, %v
  %x = native.inb %port
  native.mmio_store %m, %w : i32
  %y = native.mmio_load %m : i32
  %t0 = native.rdtsc
  %t1 = native.rdtsc
  %b = llvm.load %p : !llvm.ptr -> i64
  llvm.store %a, %q : i64, !llvm.ptr
  %c = llvm.load %p : !llvm.ptr -> i64
  return %a, %b, %c, %t0, %t1 : i64, i64, i64, i64, i64
}

// -----

// ring0::AliasAnalysis (registered into mlir::AliasAnalysis): a store
// through a parameter cannot reach an alloca of the function, so the load
// of the alloca is the value stored there before (ring0-eqsat's own
// disambiguation needs two identified objects and keeps the load).  A
// constant global is written by no store, so its second load is its first
// across a store through a loaded pointer.  A mutable global may be the
// parameter's target: both of its loads stay.
llvm.mlir.global internal constant @tab(dense<[1, 2]> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
llvm.mlir.global internal @var(0 : i64) {alignment = 8 : i64} : i64
// CHECK-LABEL: func.func @alias
// CHECK: %[[A:.*]] = llvm.alloca
// CHECK: llvm.store %arg1, %[[A]]
// CHECK: llvm.store %arg2, %arg0
// CHECK: %[[T:.*]] = llvm.load %{{.*}} : !llvm.ptr -> i64
// CHECK: %[[Q:.*]] = llvm.load %arg3 : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.store %arg2, %[[Q]]
// CHECK: %[[V0:.*]] = llvm.load %[[G:.*]] : !llvm.ptr -> i64
// CHECK: llvm.store %arg1, %arg0
// CHECK: %[[V1:.*]] = llvm.load %[[G]] : !llvm.ptr -> i64
// CHECK: return %arg1, %[[T]], %[[T]], %[[V0]], %[[V1]]
func.func @alias(%p: !llvm.ptr, %v: i64, %w: i64, %pp: !llvm.ptr) -> (i64, i64, i64, i64, i64) {
  %c1 = arith.constant 1 : i64
  %a = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
  llvm.store %v, %a : i64, !llvm.ptr
  llvm.store %w, %p : i64, !llvm.ptr
  %x = llvm.load %a : !llvm.ptr -> i64
  %t = llvm.mlir.addressof @tab : !llvm.ptr
  %t1 = llvm.getelementptr %t[8] : (!llvm.ptr) -> !llvm.ptr, i8
  %y0 = llvm.load %t1 : !llvm.ptr -> i64
  %q = llvm.load %pp : !llvm.ptr -> !llvm.ptr
  llvm.store %w, %q : i64, !llvm.ptr
  %y1 = llvm.load %t1 : !llvm.ptr -> i64
  %g = llvm.mlir.addressof @var : !llvm.ptr
  %v0 = llvm.load %g : !llvm.ptr -> i64
  llvm.store %v, %p : i64, !llvm.ptr
  %v1 = llvm.load %g : !llvm.ptr -> i64
  return %x, %y0, %y1, %v0, %v1 : i64, i64, i64, i64, i64
}
