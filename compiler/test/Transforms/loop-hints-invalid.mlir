// RUN: r0-opt %s --ring0-loop-hints --split-input-file --verify-diagnostics

func.func @not_unit(%p: !llvm.ptr, %n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  // expected-error@+1 {{ring0.vectorize must be a unit attribute}}
  scf.for %i = %c0 to %n step %c1 : i64 {
    %x = llvm.load %p : !llvm.ptr -> i8
    llvm.store %x, %p : i8, !llvm.ptr
  } {ring0.vectorize = 8 : i64}
  return
}

// -----

func.func @vector_body(%p: !llvm.ptr, %n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  // expected-error@+1 {{ring0.vectorize on a loop that already uses vector values}}
  scf.for %i = %c0 to %n step %c1 : i64 {
    %x = llvm.load %p : !llvm.ptr -> vector<4xf32>
    llvm.store %x, %p : vector<4xf32>, !llvm.ptr
  } {ring0.vectorize}
  return
}

// -----

func.func @nothing(%n: i64) -> i64 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  // expected-error@+1 {{ring0.vectorize on a loop without scalar loads, stores or reductions}}
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
    %b = arith.addi %a, %i : i64
    scf.yield %b : i64
  } {ring0.vectorize}
  return %r : i64
}
