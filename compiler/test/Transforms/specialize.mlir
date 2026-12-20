// RUN: r0-opt %s --ring0-specialize | FileCheck %s
// RUN: r0-opt %s --ring0-specialize | FileCheck %s --check-prefix=GONE

// @kernel's mode bit 1 selects a store, bit 2 a doubled value; @row passes
// its own static mode on with bit 4 (an unused bit) set.  Each mode called
// gets one copy with the mode branches gone; the general functions are
// deleted; identical static values share a copy.

// GONE-NOT: @kernel(
// GONE-NOT: @row(
// GONE-NOT: @pick(

// Mode 0: nothing.
// CHECK-LABEL: func.func private @kernel.s4(%arg0: !llvm.ptr, %arg1: i64)
// CHECK-NEXT: return

// Mode 1: store only.
// CHECK-LABEL: func.func private @kernel.s5(%arg0: !llvm.ptr, %arg1: i64)
// CHECK-NOT: scf.if
// CHECK-NOT: arith.muli
// CHECK: llvm.store %arg1, %arg0
// CHECK-NEXT: return

// Mode 3: store of the doubled value.
// CHECK-LABEL: func.func private @kernel.s7(%arg0: !llvm.ptr, %arg1: i64)
// CHECK-NOT: scf.if
// CHECK: %[[D:.*]] = arith.muli %arg1
// CHECK: llvm.store %[[D]], %arg0
// CHECK-NEXT: return

// CHECK-LABEL: func.func private @row.s0(
// CHECK: scf.for
// CHECK: func.call @kernel.s4(%{{.*}}, %{{.*}}) : (!llvm.ptr, i64) -> ()
// CHECK-LABEL: func.func private @row.s1(
// CHECK: func.call @kernel.s5(
// CHECK-LABEL: func.func private @row.s3(
// CHECK: func.call @kernel.s7(

func.func private @kernel(%p: !llvm.ptr, %v: i64, %mode: i64 {ring0.static}) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %s = arith.andi %mode, %c1 : i64
  %store = arith.cmpi ne, %s, %c0 : i64
  scf.if %store {
    %d = arith.andi %mode, %c2 : i64
    %dbl = arith.cmpi ne, %d, %c0 : i64
    %x = scf.if %dbl -> (i64) {
      %m = arith.muli %v, %c2 : i64
      scf.yield %m : i64
    } else {
      scf.yield %v : i64
    }
    llvm.store %x, %p : i64, !llvm.ptr
  }
  return
}

func.func private @row(%p: !llvm.ptr, %n: i64, %mode: i64 {ring0.static}) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c4 = arith.constant 4 : i64
  %m = arith.ori %mode, %c4 : i64
  scf.for %i = %c0 to %n step %c1 : i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    func.call @kernel(%q, %i, %m) : (!llvm.ptr, i64, i64) -> ()
  }
  return
}

// CHECK-LABEL: func.func @entry(
// CHECK: scf.index_switch
// CHECK: call @row.s1(%arg0, %arg1) : (!llvm.ptr, i64) -> ()
// CHECK: call @row.s3(%arg0, %arg1) : (!llvm.ptr, i64) -> ()
// CHECK: call @row.s0(%arg0, %arg1) : (!llvm.ptr, i64) -> ()
// CHECK: call @row.s1(%arg0, %arg1) : (!llvm.ptr, i64) -> ()
func.func @entry(%p: !llvm.ptr, %n: i64, %sel: index) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c3 = arith.constant 3 : i64
  scf.index_switch %sel
  case 0 {
    func.call @row(%p, %n, %c1) : (!llvm.ptr, i64, i64) -> ()
    scf.yield
  }
  case 1 {
    func.call @row(%p, %n, %c3) : (!llvm.ptr, i64, i64) -> ()
    scf.yield
  }
  default {
    func.call @row(%p, %n, %c0) : (!llvm.ptr, i64, i64) -> ()
    scf.yield
  }
  func.call @row(%p, %n, %c1) : (!llvm.ptr, i64, i64) -> ()
  return
}

// A cf.cond_br on a static value branches straight to its successor.
// CHECK-LABEL: func.func private @pick.s0(%arg0: i64) -> i64
// CHECK-NOT: cf.cond_br
// CHECK: return %arg0
func.func private @pick(%v: i64, %neg: i1 {ring0.static}) -> i64 {
  cf.cond_br %neg, ^n, ^p
^n:
  %c0 = arith.constant 0 : i64
  %r = arith.subi %c0, %v : i64
  return %r : i64
^p:
  return %v : i64
}

// CHECK-LABEL: func.func @use_pick(
// CHECK: call @pick.s0(%arg0)
// CHECK: call @pick.s1(%arg0)
func.func @use_pick(%v: i64) -> (i64, i64) {
  %f = arith.constant false
  %t = arith.constant true
  %a = func.call @pick(%v, %f) : (i64, i1) -> i64
  %b = func.call @pick(%v, %t) : (i64, i1) -> i64
  return %a, %b : i64, i64
}
