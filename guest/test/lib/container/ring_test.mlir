// ring tests: a 4-slot ring of i64 records keeps 1..4 of 1..6 (two
// refused and counted), pops in FIFO order and reports empty afterwards;
// a second fill after draining behaves the same and counts on; counters
// keep working across many wraps.
module {
  func.func private @ring_init(!llvm.ptr, !llvm.ptr, i64, i64)
  func.func private @ring_push(!llvm.ptr, !llvm.ptr) -> i1
  func.func private @ring_pop(!llvm.ptr, !llvm.ptr) -> i1
  func.func private @ring_dropped(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // Pushes 1..6 into the 4-slot ring; returns the number of accepted
  // pushes.
  func.func private @fill(%r: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %n = scf.for %i = %c1 to %c7 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      llvm.store %i, %v : i64, !llvm.ptr
      %ok = func.call @ring_push(%r, %v) : (!llvm.ptr, !llvm.ptr) -> i1
      %one = arith.extui %ok : i1 to i64
      %a = arith.addi %acc, %one : i64
      scf.yield %a : i64
    }
    return %n : i64
  }

  // Pops 4 records expecting first, first+1, ...; then expects empty.
  func.func private @drain(%acc0: i64, %r: !llvm.ptr, %v: !llvm.ptr, %first: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %true = arith.constant true
    %a = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %acc0) -> (i64) : i64 {
      %got = func.call @ring_pop(%r, %v) : (!llvm.ptr, !llvm.ptr) -> i1
      %x = llvm.load %v : !llvm.ptr -> i64
      %want = arith.addi %first, %i : i64
      %a1 = func.call @t_expect(%acc, %got, %code) : (i64, i1, i64) -> i64
      %a2 = func.call @t_expect_eq(%a1, %x, %want, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %a2 : i64
    }
    %more = func.call @ring_pop(%r, %v) : (!llvm.ptr, !llvm.ptr) -> i1
    %empty = arith.xori %more, %true : i1
    %c100 = arith.constant 100 : i64
    %ec = arith.addi %code, %c100 : i64
    %b = func.call @t_expect(%a, %empty, %ec) : (i64, i1, i64) -> i64
    return %b : i64
  }

  func.func @test_ring_fifo() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %c1000 = arith.constant 1000 : i64
    %rsz = layout.size @ring
    %r = llvm.alloca %rsz x i8 {alignment = 64 : i64} : (i64) -> !llvm.ptr
    %slots = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %v = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c8b = arith.constant 8 : i64
    func.call @ring_init(%r, %slots, %c8b, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    // 4 accepted, 2 refused, 1..4 kept.
    %n1 = func.call @fill(%r, %v) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %n1, %c4, %c1) : (i64, i64, i64, i64) -> i64
    %d1 = func.call @ring_dropped(%r) : (!llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a1, %d1, %c2, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @drain(%a3, %r, %v, %c1, %c4) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // Again after the drain: 4 accepted, the drop count goes on to 4.
    %n2 = func.call @fill(%r, %v) : (!llvm.ptr, !llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %n2, %c4, %c5) : (i64, i64, i64, i64) -> i64
    %d2 = func.call @ring_dropped(%r) : (!llvm.ptr) -> i64
    %c7 = arith.constant 7 : i64
    %a6 = func.call @t_expect_eq(%a5, %d2, %c4, %c6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @drain(%a6, %r, %v, %c1, %c7) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // Many wraps: push/pop pairs keep FIFO order past the slot count.
    %bad = scf.for %i = %c0 to %c1000 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      llvm.store %i, %v : i64, !llvm.ptr
      %ok = func.call @ring_push(%r, %v) : (!llvm.ptr, !llvm.ptr) -> i1
      %z = arith.constant 0 : i64
      llvm.store %z, %v : i64, !llvm.ptr
      %got = func.call @ring_pop(%r, %v) : (!llvm.ptr, !llvm.ptr) -> i1
      %x = llvm.load %v : !llvm.ptr -> i64
      %same = arith.cmpi eq, %x, %i : i64
      %g1 = arith.andi %ok, %got : i1
      %g = arith.andi %g1, %same : i1
      %one = arith.extui %g : i1 to i64
      %miss = arith.subi %c1, %one : i64
      %a = arith.addi %acc, %miss : i64
      scf.yield %a : i64
    }
    %c8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %bad, %c0, %c8) : (i64, i64, i64, i64) -> i64
    return %a8 : i64
  }
}
