// ilist tests (guest/lib/container/ilist.mlir).
//
// test_ilist_ops: a zero-filled head is empty; push a, b, c and push_back
// d give c b a d; removing b from the middle, pop and removing the last node
// return c and d; a removed node is unlinked; splicing [e f] behind [a] gives a e f and
// empties the source; popping everything leaves an empty list.
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @il_init(!llvm.ptr)
  llvm.func @il_empty(!llvm.ptr) -> i1
  llvm.func @il_push(!llvm.ptr, !llvm.ptr)
  llvm.func @il_push_back(!llvm.ptr, !llvm.ptr)
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_pop(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_last(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_next(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @il_splice_back(!llvm.ptr, !llvm.ptr)
  llvm.func @il_linked(!llvm.ptr) -> i1
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  // Index of node n in the array at base (16-byte nodes).
  // Nodes on h (a walk with il_first / il_next).
  func.func private @count(%h: !llvm.ptr) -> i64 {
    %z = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    %r:2 = scf.while (%n = %first, %k = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %n, %z : !llvm.ptr
      scf.condition(%more) %n, %k : !llvm.ptr, i64
    } do {
    ^bb0(%n: !llvm.ptr, %k: i64):
      %x = llvm.call @il_next(%h, %n) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %x, %k1 : !llvm.ptr, i64
    }
    return %r#1 : i64
  }

  func.func private @idx(%base: !llvm.ptr, %n: !llvm.ptr) -> i64 {
    %b = llvm.ptrtoint %base : !llvm.ptr to i64
    %p = llvm.ptrtoint %n : !llvm.ptr to i64
    %d = arith.subi %p, %b : i64
    %c16 = layout.size @ilist_node
    %i = arith.divsi %d, %c16 : i64
    return %i : i64
  }
  func.func private @node(%base: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c16 = layout.size @ilist_node
    %o = arith.muli %i, %c16 : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @test_ilist_ops() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    // Nodes 0..5 = a..f, 6 = head h, 7 = head s.
    %mem = llvm.alloca %c1 x !llvm.array<16 x i64> : (i64) -> !llvm.ptr
    %zb = arith.constant 0 : i8
    %bytes = arith.constant 128 : i64
    %u = llvm.call @memset(%mem, %zb, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %a = func.call @node(%mem, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %b = func.call @node(%mem, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %c = func.call @node(%mem, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %d = func.call @node(%mem, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = func.call @node(%mem, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %f = func.call @node(%mem, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    %h = func.call @node(%mem, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
    %c7 = arith.constant 7 : i64
    %s = func.call @node(%mem, %c7) : (!llvm.ptr, i64) -> !llvm.ptr

    %e0 = llvm.call @il_empty(%h) : (!llvm.ptr) -> i1
    %r0 = llvm.call @t_expect(%c0, %e0, %c1) : (i64, i1, i64) -> i64
    %p0 = llvm.call @il_pop(%h) : (!llvm.ptr) -> !llvm.ptr
    %p0n = llvm.icmp "eq" %p0, %z : !llvm.ptr
    %r1 = llvm.call @t_expect(%r0, %p0n, %c2) : (i64, i1, i64) -> i64

    llvm.call @il_push(%h, %a) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @il_push(%h, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @il_push(%h, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @il_push_back(%h, %d) : (!llvm.ptr, !llvm.ptr) -> ()
    // Order c b a d, encoded base 8 front to back: 2 1 0 3.
    %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    %ord:2 = scf.while (%n = %first, %acc = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %n, %z : !llvm.ptr
      scf.condition(%more) %n, %acc : !llvm.ptr, i64
    } do {
    ^bb0(%n: !llvm.ptr, %acc: i64):
      %i = func.call @idx(%mem, %n) : (!llvm.ptr, !llvm.ptr) -> i64
      %sh = arith.muli %acc, %c8 : i64
      %acc1 = arith.addi %sh, %i : i64
      %x = llvm.call @il_next(%h, %n) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %x, %acc1 : !llvm.ptr, i64
    }
    %want = arith.constant 1091 : i64   // 2*512 + 1*64 + 0*8 + 3
    %r2 = llvm.call @t_expect_eq(%r1, %ord#1, %want, %c3) : (i64, i64, i64, i64) -> i64
    %n4 = func.call @count(%h) : (!llvm.ptr) -> i64
    %r3 = llvm.call @t_expect_eq(%r2, %n4, %c4, %c4) : (i64, i64, i64, i64) -> i64

    llvm.call @il_remove(%b) : (!llvm.ptr) -> ()
    %bl = llvm.call @il_linked(%b) : (!llvm.ptr) -> i1
    %bnl = arith.xori %bl, %true : i1
    %r4 = llvm.call @t_expect(%r3, %bnl, %c5) : (i64, i1, i64) -> i64
    %al = llvm.call @il_linked(%a) : (!llvm.ptr) -> i1
    %r5 = llvm.call @t_expect(%r4, %al, %c6) : (i64, i1, i64) -> i64
    %pc = llvm.call @il_pop(%h) : (!llvm.ptr) -> !llvm.ptr
    %pci = func.call @idx(%mem, %pc) : (!llvm.ptr, !llvm.ptr) -> i64
    %r6 = llvm.call @t_expect_eq(%r5, %pci, %c2, %c7) : (i64, i64, i64, i64) -> i64
    %pd = llvm.call @il_last(%h) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @il_remove(%pd) : (!llvm.ptr) -> ()
    %pdi = func.call @idx(%mem, %pd) : (!llvm.ptr, !llvm.ptr) -> i64
    %r7 = llvm.call @t_expect_eq(%r6, %pdi, %c3, %c8) : (i64, i64, i64, i64) -> i64

    // Splice [e f] (an explicitly initialised head) behind [a].
    llvm.call @il_init(%s) : (!llvm.ptr) -> ()
    llvm.call @il_push_back(%s, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @il_push_back(%s, %f) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @il_splice_back(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    %se = llvm.call @il_empty(%s) : (!llvm.ptr) -> i1
    %c9 = arith.constant 9 : i64
    %r8 = llvm.call @t_expect(%r7, %se, %c9) : (i64, i1, i64) -> i64
    %n3 = func.call @count(%h) : (!llvm.ptr) -> i64
    %c10 = arith.constant 10 : i64
    %r9 = llvm.call @t_expect_eq(%r8, %n3, %c3, %c10) : (i64, i64, i64, i64) -> i64
    %last = llvm.call @il_last(%h) : (!llvm.ptr) -> !llvm.ptr
    %lasti = func.call @idx(%mem, %last) : (!llvm.ptr, !llvm.ptr) -> i64
    %c11 = arith.constant 11 : i64
    %r10 = llvm.call @t_expect_eq(%r9, %lasti, %c5, %c11) : (i64, i64, i64, i64) -> i64
    %q0 = llvm.call @il_pop(%h) : (!llvm.ptr) -> !llvm.ptr
    %q1 = llvm.call @il_pop(%h) : (!llvm.ptr) -> !llvm.ptr
    %q2 = llvm.call @il_pop(%h) : (!llvm.ptr) -> !llvm.ptr
    %q0i = func.call @idx(%mem, %q0) : (!llvm.ptr, !llvm.ptr) -> i64
    %q1i = func.call @idx(%mem, %q1) : (!llvm.ptr, !llvm.ptr) -> i64
    %q2i = func.call @idx(%mem, %q2) : (!llvm.ptr, !llvm.ptr) -> i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %r11 = llvm.call @t_expect_eq(%r10, %q0i, %c0, %c12) : (i64, i64, i64, i64) -> i64
    %r12 = llvm.call @t_expect_eq(%r11, %q1i, %c4, %c13) : (i64, i64, i64, i64) -> i64
    %r13 = llvm.call @t_expect_eq(%r12, %q2i, %c5, %c14) : (i64, i64, i64, i64) -> i64
    %eh = llvm.call @il_empty(%h) : (!llvm.ptr) -> i1
    %c15 = arith.constant 15 : i64
    %r14 = llvm.call @t_expect(%r13, %eh, %c15) : (i64, i1, i64) -> i64
    return %r14 : i64
  }
}
