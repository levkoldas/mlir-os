// RUN: r0-opt %s -split-input-file -verify-diagnostics

func.func @persist_load() {
  // expected-error@+1 {{persistence orders stores only}}
  io.device_fence load_load persistent
  return
}

// -----

func.func @map_none(%d: !llvm.ptr, %sg: !llvm.ptr, %o: !llvm.ptr) -> i64 {
  %c0 = arith.constant 0 : i64
  // expected-error@+1 {{maps no element}}
  %s = io.dma_map_sg %d, %sg to_device %c0 into %o
  return %s : i64
}

// -----

func.func @submit_empty(%q: !llvm.ptr, %sg: !llvm.ptr, %t: i64) -> i64 {
  %c0 = arith.constant 0 : i64
  // expected-error@+1 {{request has no element}}
  %s = io.submit %q, %sg out %c0 in %c0 token %t
  return %s : i64
}

// -----

func.func @twice(%a: !llvm.ptr, %l: i64) {
  %s0 = io.sg_new : !io.sg<2>
  // expected-error@+1 {{span operand must be consumed at most once on every path, found 2 consumers that may both run}}
  %s1 = io.sg_push %s0, %a, %l : !io.sg<2>
  %s2 = io.sg_push %s0, %a, %l : !io.sg<2>
  return
}

// -----

// expected-error@+1 {{inline element count must be in [1, 64], got 0}}
func.func private @cap(!io.sg<0>)
