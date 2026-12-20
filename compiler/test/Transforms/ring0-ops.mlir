// RUN: r0-opt %s --transform-interpreter --split-input-file | FileCheck %s

// pack_panels: the A block is packed right after its subview (hoisted out
// of the j loop by LICM), the B panel inside j, both into the band's region
// of the workspace; the size function is defined from the tile bounds.
// CHECK-LABEL: func.func private @ws_size(
// CHECK-SAME: attributes {ring0.pack_bounds = [32, 16, 64]}
// CHECK: arith.minui %{{.*}}, %c32
// CHECK: arith.minui %{{.*}}, %c16
// CHECK: arith.minui %{{.*}}, %c64
// CHECK: arith.ceildivui
// CHECK-LABEL: func.func @pack(
// CHECK-SAME: %[[WS:[^ ]+]]: memref<?xf32>)
// CHECK: scf.forall (%[[T:[^)]+]]) in
// CHECK: %[[BASE:[^ ]+]] = arith.muli %[[T]]
// CHECK: scf.for
// CHECK: %[[PA:[^ ]+]] = memref.reinterpret_cast %[[WS]] to offset: [%[[BASE]]]
// CHECK: linalg.copy ins(%{{.*}}) outs(%[[PA]]
// CHECK: scf.for
// CHECK: %[[PB:[^ ]+]] = memref.reinterpret_cast %[[WS]]
// CHECK: linalg.copy ins(%{{.*}}) outs(%[[PB]]
// CHECK: linalg.matmul ins(%[[PA]], %[[PB]] : {{.*}})
func.func private @ws_size(i64, i64, i64) -> i64
func.func @pack(%a: memref<?x?xf32, strided<[?, 1]>>, %b: memref<?x?xf32, strided<[?, 1]>>, %c: memref<?x?xf32, strided<[?, 1]>>, %ws: memref<?xf32>) {
  linalg.matmul ins(%a, %b : memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>) outs(%c : memref<?x?xf32, strided<[?, 1]>>)
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %band, %bands = transform.structured.tile_using_forall %mm tile_sizes [32, 0, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %block, %l:2 = transform.structured.tile_using_for %band tile_sizes [0, 16, 64] interchange = [0, 2, 1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.apply_licm to %l#1 : !transform.any_op
    %copies = transform.ring0.pack_panels %block in %bands workspace(3) size_fn(@ws_size) : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

// tiles_to_tasks + choose_queue: the band loop becomes a parallel loop of
// one tile per unit, on the queue of the function's latency class.
// CHECK-LABEL: func.func @tasks(
// CHECK: %[[N:[^ ]+]] = arith.index_cast %{{.*}} : index to i64
// CHECK: work.parallel_for %{{.*}} to %[[N]] grain %{{.*}} class interactive {
// CHECK: ^bb0(%[[I:[^:]+]]: i64):
// CHECK: arith.index_cast %[[I]] : i64 to index
// CHECK: linalg.fill
// CHECK: work.parallel_yield
// CHECK-NOT: scf.forall
func.func @tasks(%c: memref<?x?xf32>) attributes {ring0.latency = "interactive"} {
  %z = arith.constant 0.0 : f32
  linalg.fill ins(%z : f32) outs(%c : memref<?x?xf32>)
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["linalg.fill"]} in %root : (!transform.any_op) -> !transform.any_op
    %t, %loop = transform.structured.tile_using_forall %f tile_sizes [8, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %tasks = transform.ring0.tiles_to_tasks %loop : (!transform.any_op) -> !transform.any_op
    transform.ring0.choose_queue %tasks : !transform.any_op
    transform.yield
  }
}

// -----

// Without a latency class the runtime keeps its choice.
// CHECK-LABEL: func.func @default_queue(
// CHECK: work.parallel_for %{{.*}} to %{{.*}} grain %{{.*}} {
func.func @default_queue(%c: memref<?xf32>) {
  %z = arith.constant 0.0 : f32
  linalg.fill ins(%z : f32) outs(%c : memref<?xf32>)
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["linalg.fill"]} in %root : (!transform.any_op) -> !transform.any_op
    %t, %loop = transform.structured.tile_using_forall %f tile_sizes [64] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %tasks = transform.ring0.tiles_to_tasks %loop : (!transform.any_op) -> !transform.any_op
    transform.ring0.choose_queue %tasks : !transform.any_op
    transform.yield
  }
}

// -----

// outline_cold on the scf.if ops a PDL pattern matches (ring0.cold plus the
// ring0_cold_region constraint): constants are cloned, other values become
// arguments, results come back from the call.
// CHECK-LABEL: func.func private @cold__cold0(
// CHECK-SAME: %[[P:[^:]+]]: !llvm.ptr) -> i64
// CHECK-SAME: llvm.passthrough = ["cold", "noinline"]
// CHECK: arith.constant 5 : i64
// CHECK: llvm.load %[[P]]
// CHECK-LABEL: func.func @cold(
// CHECK: scf.if %{{.*}} -> (i64) {
// CHECK: %[[R:[^ ]+]] = func.call @cold__cold0(%{{.*}}) : (!llvm.ptr) -> i64
// CHECK: scf.yield %[[R]]
// CHECK-NOT: ring0.cold
// An scf.if without the mark stays.
// CHECK-LABEL: func.func @warm(
// CHECK-NOT: func.call
func.func @cold(%p: !llvm.ptr, %x: i1) -> i64 {
  %c5 = arith.constant 5 : i64
  %r = scf.if %x -> i64 {
    %v = llvm.load %p : !llvm.ptr -> i64
    %w = arith.addi %v, %c5 : i64
    scf.yield %w : i64
  } else {
    scf.yield %c5 : i64
  } {ring0.cold}
  return %r : i64
}
func.func @warm(%p: !llvm.ptr, %x: i1) {
  scf.if %x {
    %v = llvm.load %p : !llvm.ptr -> i64
    llvm.store %v, %p : i64, !llvm.ptr
  }
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    transform.with_pdl_patterns %root : !transform.any_op {
    ^bb0(%r: !transform.any_op):
      pdl.pattern @cold_if : benefit(1) {
        %cond = pdl.operands
        %types = pdl.types
        %mark = pdl.attribute
        %op = pdl.operation "scf.if"(%cond : !pdl.range<value>) {"ring0.cold" = %mark} -> (%types : !pdl.range<type>)
        pdl.apply_native_constraint "ring0_cold_region"(%op : !pdl.operation)
        pdl.rewrite %op with "transform.dialect"
      }
      transform.sequence %r : !transform.any_op failures(propagate) {
      ^bb1(%s: !transform.any_op):
        %cold = transform.pdl_match @cold_if in %s : (!transform.any_op) -> !transform.any_op
        %fns, %calls = transform.ring0.outline_cold %cold : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      }
    }
    transform.yield
  }
}

// -----

// The constraint rejects a cold region in a continuation: nothing matches.
// CHECK-LABEL: func.func @cont(
// CHECK: scf.if
// CHECK-NOT: func.call
// CHECK: ring0.cold
func.func @cont(%p: !llvm.ptr, %x: i1) attributes {work.continuation} {
  scf.if %x {
    llvm.store %x, %p : i1, !llvm.ptr
  } {ring0.cold}
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    transform.with_pdl_patterns %root : !transform.any_op {
    ^bb0(%r: !transform.any_op):
      pdl.pattern @cold_if : benefit(1) {
        %cond = pdl.operands
        %types = pdl.types
        %mark = pdl.attribute
        %op = pdl.operation "scf.if"(%cond : !pdl.range<value>) {"ring0.cold" = %mark} -> (%types : !pdl.range<type>)
        pdl.apply_native_constraint "ring0_cold_region"(%op : !pdl.operation)
        pdl.rewrite %op with "transform.dialect"
      }
      transform.sequence %r : !transform.any_op failures(propagate) {
      ^bb1(%s: !transform.any_op):
        %cold = transform.pdl_match @cold_if in %s : (!transform.any_op) -> !transform.any_op
        %fns, %calls = transform.ring0.outline_cold %cold : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      }
    }
    transform.yield
  }
}
