// RUN: r0-opt %s --ring0-lower-work -split-input-file -verify-diagnostics

// expected-error@+1 {{work.continuation functions must return nothing}}
func.func @returns_value() -> i64 attributes {work.continuation} {
  %c = arith.constant 0 : i64
  return %c : i64
}

// -----

func.func @nested(%c: i1, %o: !llvm.ptr) attributes {work.continuation} {
  scf.if %c {
    // expected-error@+1 {{in a continuation must be in CFG form}}
    %v = work.wait %o
  }
  return
}

// -----

func.func @nested_yield(%c: i1) attributes {work.continuation} {
  scf.if %c {
    // expected-error@+1 {{in a continuation must be in CFG form}}
    work.yield
  }
  return
}

// -----

func.func @joins(%t: !llvm.ptr) attributes {work.continuation} {
  // expected-error@+1 {{in a continuation would block its executor}}
  %r = work.join %t
  return
}

// -----

func.func @cont(%a: !llvm.ptr) attributes {work.continuation} {
  return
}
func.func @caller(%a: !llvm.ptr) {
  // expected-error@+1 {{may reference a work.continuation function only via work.start}}
  call @cont(%a) : (!llvm.ptr) -> ()
  return
}

// -----

func.func @pfor_in_continuation(%n: i64) attributes {work.continuation} {
  // expected-error@+1 {{in a continuation would block its executor}}
  work.parallel_for %n to %n {
  ^bb0(%i: i64):
    work.parallel_yield
  }
  return
}

// -----

func.func @pfor_tensor(%n: i64, %x: tensor<4xi64>) {
  // expected-error@+1 {{captures a value of type 'tensor<4xi64>', which has no LLVM layout}}
  work.parallel_for %n to %n {
  ^bb0(%i: i64):
    %c0 = arith.constant 0 : index
    %y = tensor.extract %x[%c0] : tensor<4xi64>
    work.parallel_yield
  }
  return
}
