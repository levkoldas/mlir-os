// RUN: r0-opt %s --transform-interpreter --split-input-file --verify-diagnostics

func.func @not_matmul(%c: memref<?xf32>, %ws: memref<?xf32>) {
  %z = arith.constant 0.0 : f32
  linalg.fill ins(%z : f32) outs(%c : memref<?xf32>)
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["linalg.fill"]} in %root : (!transform.any_op) -> !transform.any_op
    %t, %loop = transform.structured.tile_using_forall %f tile_sizes [8] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    // expected-error @below {{expects linalg.matmul on buffers}}
    %c = transform.ring0.pack_panels %t in %loop workspace(1) size_fn(@ws) : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

func.func @no_band(%a: memref<?x?xf32>, %b: memref<?x?xf32>, %c: memref<?x?xf32>, %ws: memref<?xf32>) {
  linalg.matmul ins(%a, %b : memref<?x?xf32>, memref<?x?xf32>) outs(%c : memref<?x?xf32>)
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %fn = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{matmul is not inside a normalised band loop of `bands`}}
    %c = transform.ring0.pack_panels %mm in %fn workspace(3) size_fn(@ws) : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

func.func @bad_workspace(%a: memref<?x?xf32>, %b: memref<?x?xf32>, %c: memref<?x?xf32>, %ws: memref<?xf64>) {
  linalg.matmul ins(%a, %b : memref<?x?xf32>, memref<?x?xf32>) outs(%c : memref<?x?xf32>)
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %band, %bands = transform.structured.tile_using_forall %mm tile_sizes [8, 0, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    // expected-error @below {{workspace must be a memref<?xT> of the operands' type}}
    %c = transform.ring0.pack_panels %band in %bands workspace(3) size_fn(@ws) : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

func.func @not_forall(%c: memref<?xf32>) {
  %z = arith.constant 0.0 : f32
  linalg.fill ins(%z : f32) outs(%c : memref<?xf32>)
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["linalg.fill"]} in %root : (!transform.any_op) -> !transform.any_op
    %t, %loop = transform.structured.tile_using_for %f tile_sizes [8] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    // expected-error @below {{expects a 1-D scf.forall from 0 step 1 without outputs}}
    %tasks = transform.ring0.tiles_to_tasks %loop : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}

// -----

func.func @bad_latency(%c: memref<?xf32>) attributes {ring0.latency = "fast"} {
  %z = arith.constant 0.0 : f32
  linalg.fill ins(%z : f32) outs(%c : memref<?xf32>)
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["linalg.fill"]} in %root : (!transform.any_op) -> !transform.any_op
    %t, %loop = transform.structured.tile_using_forall %f tile_sizes [8] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %tasks = transform.ring0.tiles_to_tasks %loop : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{unknown ring0.latency "fast"}}
    transform.ring0.choose_queue %tasks : !transform.any_op
    transform.yield
  }
}

// -----

func.func @cold_cont(%p: !llvm.ptr, %x: i1) attributes {work.continuation} {
  scf.if %x {
    llvm.store %x, %p : i1, !llvm.ptr
  }
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %i = transform.structured.match ops{["scf.if"]} in %root : (!transform.any_op) -> !transform.any_op
    // expected-error @below {{cold region in a continuation or holding work ops}}
    %fns, %calls = transform.ring0.outline_cold %i : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
