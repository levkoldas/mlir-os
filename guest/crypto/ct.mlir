// Constant-time helpers for secret data (tag checks, key selection).
//
//   ct_memeq(a, b, n) -> i64   1 when the n bytes are equal, else 0
//   ct_select(bit, x, y) -> i64  x when bit = 1, y when bit = 0
//   ct_wipe(p, n)              zeroise n bytes of secret data with volatile
//                              stores the optimiser cannot elide
//
//
// ct_memeq touches every byte and OR-accumulates the differences, so its
// running time depends only on n, never on where the inputs differ; the
// result is derived arithmetically without a data-dependent branch.  Both
// ct_memeq and ct_wipe work a 64-bit word at a time (unaligned volatile
// accesses) and finish the n mod 8 tail bytewise.
// O(n) time, O(1) space.
module {
  func.func @ct_memeq(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c63 = arith.constant 63 : i64
    %words = arith.shrui %n, %c3 : i64
    %wacc = scf.for %i = %c0 to %words step %c1 iter_args(%d = %c0) -> (i64) : i64 {
      %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %va = llvm.load volatile %pa {alignment = 1 : i64} : !llvm.ptr -> i64
      %vb = llvm.load volatile %pb {alignment = 1 : i64} : !llvm.ptr -> i64
      %x = arith.xori %va, %vb : i64
      %nd = arith.ori %d, %x : i64
      scf.yield %nd : i64
    }
    %tail = arith.shli %words, %c3 : i64
    %acc = scf.for %i = %tail to %n step %c1 iter_args(%d = %wacc) -> (i64) : i64 {
      %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %va = llvm.load volatile %pa : !llvm.ptr -> i8
      %vb = llvm.load volatile %pb : !llvm.ptr -> i8
      %x = arith.xori %va, %vb : i8
      %x64 = arith.extui %x : i8 to i64
      %nd = arith.ori %d, %x64 : i64
      scf.yield %nd : i64
    }
    // (acc | -acc) >> 63 is 1 exactly when acc != 0.
    %neg = arith.subi %c0, %acc : i64
    %any = arith.ori %acc, %neg : i64
    %ne = arith.shrui %any, %c63 : i64
    %r = arith.xori %ne, %c1 : i64
    return %r : i64
  }


  func.func @ct_select(%bit: i64, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %b = native.value_barrier %bit : i64
    %mask = arith.subi %c0, %b : i64
    %d = arith.xori %x, %y : i64
    %md = arith.andi %d, %mask : i64
    %r = arith.xori %y, %md : i64
    return %r : i64
  }

  func.func @ct_wipe(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %z = arith.constant 0 : i8
    %words = arith.shrui %n, %c3 : i64
    scf.for %i = %c0 to %words step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store volatile %c0, %q {alignment = 1 : i64} : i64, !llvm.ptr
    }
    %tail = arith.shli %words, %c3 : i64
    scf.for %i = %tail to %n step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store volatile %z, %q : i8, !llvm.ptr
    }
    return
  }
}
