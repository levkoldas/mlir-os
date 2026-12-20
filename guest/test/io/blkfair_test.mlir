// io/blkfair.mlir: deficit round robin order for equal-cost requests,
// cost-weighted credit, class masks, requeue and the back-merge peek/take.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @bf_init(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @bf_enqueue(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @bf_requeue(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @bf_dequeue(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bf_count(!llvm.ptr) -> i64
  llvm.func @bf_peek(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bf_take(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bf_class_count(!llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64

  // Node i of an array of nodes {@bf_node, class tag}.
  func.func private @node(%a: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, i64)>
    return %p : !llvm.ptr
  }
  func.func private @tag(%n: !llvm.ptr) -> i64 {
    %p = llvm.getelementptr %n[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i64)>
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @put(%bf: !llvm.ptr, %n: !llvm.ptr, %cls: i64, %cost: i64) -> i64 {
    %p = llvm.getelementptr %n[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i64)>
    llvm.store %cls, %p : i64, !llvm.ptr
    %r = llvm.call @bf_enqueue(%bf, %cls, %n, %cost) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // Class tag of the next node (-1 when empty).
  func.func private @next_tag(%bf: !llvm.ptr, %mask: i64) -> i64 {
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @bf_dequeue(%bf, %mask) : (!llvm.ptr, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %n, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %m1 : i64
    } else {
      %t = func.call @tag(%n) : (!llvm.ptr) -> i64
      scf.yield %t : i64
    }
    return %r : i64
  }

  // Quanta 4:2:1 with unit costs: each round serves 4, 2, 1 requests of
  // classes 0, 1, 2; emptied classes drop out.
  func.func @test_blkfair_drr_order() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c24 = arith.constant 24 : i64
    %bfsz = layout.size @bf
    %c576 = arith.constant 576 : i64
    %m1 = arith.constant -1 : i64
    %want = arith.constant dense<[0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 0, 1, 1, 2, 1, 1, 2, 1, 1, 2, 2, 2, 2, 2]> : vector<24xi64>
    %bf = llvm.call @alloc_zeroed(%bfsz) : (i64) -> !llvm.ptr
    %nodes = llvm.call @alloc_zeroed(%c576) : (i64) -> !llvm.ptr
    llvm.call @bf_init(%bf, %c4, %c2, %c1, %c2) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    // Interleaved arrival: request k goes to class k mod 3.
    %c3 = arith.constant 3 : i64
    %errs = scf.for %k = %c0 to %c24 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %n = func.call @node(%nodes, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %cls = arith.remui %k, %c3 : i64
      %r = func.call @put(%bf, %n, %cls, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %bad = arith.cmpi ne, %r, %c0 : i64
      %b = arith.extui %bad : i1 to i64
      %e1 = arith.addi %e, %b : i64
      scf.yield %e1 : i64
    }
    %wrong = scf.for %i = %c0 to %c24 step %c1 iter_args(%w = %c0) -> (i64) : i64 {
      %t = func.call @next_tag(%bf, %c15) : (!llvm.ptr, i64) -> i64
      %ii = arith.index_cast %i : i64 to index
      %x = vector.extract %want[%ii] : i64 from vector<24xi64>
      %bad = arith.cmpi ne, %t, %x : i64
      %b = arith.extui %bad : i1 to i64
      %w1 = arith.addi %w, %b : i64
      scf.yield %w1 : i64
    }
    %end = func.call @next_tag(%bf, %c15) : (!llvm.ptr, i64) -> i64
    %empty = arith.cmpi eq, %end, %m1 : i64
    %left = llvm.call @bf_count(%bf) : (!llvm.ptr) -> i64
    %drained = arith.cmpi eq, %left, %c0 : i64
    // Class 4 does not exist.
    %bogus = llvm.call @bf_enqueue(%bf, %c4, %nodes, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %einval = arith.constant -22 : i64
    %refused = arith.cmpi eq, %bogus, %einval : i64
    %ok0 = arith.cmpi eq, %errs, %c0 : i64
    %ok1 = arith.cmpi eq, %wrong, %c0 : i64
    %a0 = arith.andi %ok0, %ok1 : i1
    %a1 = arith.andi %a0, %empty : i1
    %a2 = arith.andi %a1, %drained : i1
    %ok = arith.andi %a2, %refused : i1
    llvm.call @free(%nodes) : (!llvm.ptr) -> ()
    llvm.call @free(%bf) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }

  // A cost-8 request in class 0 (quantum 4) waits two rounds while class 1
  // (quantum 2) sends unit requests; masks exclude classes; a requeued node
  // comes back first.
  func.func @test_blkfair_cost_mask_requeue() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %bfsz = layout.size @bf
    %c240 = arith.constant 240 : i64
    %m1 = arith.constant -1 : i64
    %bf = llvm.call @alloc_zeroed(%bfsz) : (i64) -> !llvm.ptr
    %nodes = llvm.call @alloc_zeroed(%c240) : (i64) -> !llvm.ptr
    llvm.call @bf_init(%bf, %c4, %c2, %c1, %c2) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %n0 = func.call @node(%nodes, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %n1 = func.call @node(%nodes, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %n2 = func.call @node(%nodes, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %n3 = func.call @node(%nodes, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %e0 = func.call @put(%bf, %n0, %c0, %c8) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e1 = func.call @put(%bf, %n1, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e2 = func.call @put(%bf, %n2, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e3 = func.call @put(%bf, %n3, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %t0 = func.call @next_tag(%bf, %c15) : (!llvm.ptr, i64) -> i64
    %t1 = func.call @next_tag(%bf, %c15) : (!llvm.ptr, i64) -> i64
    %t2 = func.call @next_tag(%bf, %c15) : (!llvm.ptr, i64) -> i64
    %t3 = func.call @next_tag(%bf, %c15) : (!llvm.ptr, i64) -> i64
    %k0 = arith.cmpi eq, %t0, %c1 : i64
    %k1 = arith.cmpi eq, %t1, %c1 : i64
    %k2 = arith.cmpi eq, %t2, %c0 : i64
    %k3 = arith.cmpi eq, %t3, %c1 : i64
    // Class 3 is masked off: nothing eligible until the mask admits it.
    %n4 = func.call @node(%nodes, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %e4 = func.call @put(%bf, %n4, %c3, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %t4 = func.call @next_tag(%bf, %c7) : (!llvm.ptr, i64) -> i64
    %k4 = arith.cmpi eq, %t4, %m1 : i64
    %got = llvm.call @bf_dequeue(%bf, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
    %k5 = llvm.icmp "eq" %got, %n4 : !llvm.ptr
    // Requeue puts it back in front of later arrivals of its class.
    %n5 = func.call @node(%nodes, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %e5 = func.call @put(%bf, %n5, %c3, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @bf_requeue(%bf, %c3, %got) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %again = llvm.call @bf_dequeue(%bf, %c15) : (!llvm.ptr, i64) -> !llvm.ptr
    %k6 = llvm.icmp "eq" %again, %n4 : !llvm.ptr
    %last = llvm.call @bf_dequeue(%bf, %c15) : (!llvm.ptr, i64) -> !llvm.ptr
    %k7 = llvm.icmp "eq" %last, %n5 : !llvm.ptr
    %left = llvm.call @bf_count(%bf) : (!llvm.ptr) -> i64
    %k8 = arith.cmpi eq, %left, %c0 : i64
    %s0 = arith.ori %e0, %e1 : i64
    %s1 = arith.ori %s0, %e2 : i64
    %s2 = arith.ori %s1, %e3 : i64
    %s3 = arith.ori %s2, %e4 : i64
    %s4 = arith.ori %s3, %e5 : i64
    %k9 = arith.cmpi eq, %s4, %c0 : i64
    %a0 = arith.andi %k0, %k1 : i1
    %a1 = arith.andi %a0, %k2 : i1
    %a2 = arith.andi %a1, %k3 : i1
    %a3 = arith.andi %a2, %k4 : i1
    %a4 = arith.andi %a3, %k5 : i1
    %a5 = arith.andi %a4, %k6 : i1
    %a6 = arith.andi %a5, %k7 : i1
    %a7 = arith.andi %a6, %k8 : i1
    %ok = arith.andi %a7, %k9 : i1
    llvm.call @free(%nodes) : (!llvm.ptr) -> ()
    llvm.call @free(%bf) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }
  // bf_peek shows a class head without removing it; bf_take removes heads
  // in FIFO order outside the round robin; the other classes keep theirs.
  func.func @test_blkfair_peek_take() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c96 = arith.constant 96 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bfsz = layout.size @bf
    %bf = llvm.call @alloc_zeroed(%bfsz) : (i64) -> !llvm.ptr
    %nodes = llvm.call @alloc_zeroed(%c96) : (i64) -> !llvm.ptr
    llvm.call @bf_init(%bf, %c4, %c4, %c4, %c4) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %a = func.call @node(%nodes, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %b = func.call @node(%nodes, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @node(%nodes, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %e0 = func.call @put(%bf, %a, %c1, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e1 = func.call @put(%bf, %b, %c1, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e2 = func.call @put(%bf, %o, %c2, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %p0 = llvm.call @bf_peek(%bf, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %k1 = llvm.icmp "eq" %p0, %a : !llvm.ptr
    %n0 = llvm.call @bf_count(%bf) : (!llvm.ptr) -> i64
    %k2 = arith.cmpi eq, %n0, %c3 : i64
    %t0 = llvm.call @bf_take(%bf, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %k3 = llvm.icmp "eq" %t0, %a : !llvm.ptr
    %p1 = llvm.call @bf_peek(%bf, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %k4 = llvm.icmp "eq" %p1, %b : !llvm.ptr
    %t1 = llvm.call @bf_take(%bf, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %k5 = llvm.icmp "eq" %t1, %b : !llvm.ptr
    %p2 = llvm.call @bf_peek(%bf, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %k6 = llvm.icmp "eq" %p2, %null : !llvm.ptr
    %cc = llvm.call @bf_class_count(%bf, %c1) : (!llvm.ptr, i64) -> i64
    %k7 = arith.cmpi eq, %cc, %c0 : i64
    // The other class is untouched and still dequeues.
    %d = llvm.call @bf_dequeue(%bf, %c15) : (!llvm.ptr, i64) -> !llvm.ptr
    %k8 = llvm.icmp "eq" %d, %o : !llvm.ptr
    %n1 = llvm.call @bf_count(%bf) : (!llvm.ptr) -> i64
    %k9 = arith.cmpi eq, %n1, %c0 : i64
    %s0 = arith.ori %e0, %e1 : i64
    %s1 = arith.ori %s0, %e2 : i64
    %k10 = arith.cmpi eq, %s1, %c0 : i64
    %r1 = func.call @t_expect(%acc0, %k1, %c1) : (i64, i1, i64) -> i64
    %r2 = func.call @t_expect(%r1, %k2, %c2) : (i64, i1, i64) -> i64
    %r3 = func.call @t_expect(%r2, %k3, %c3) : (i64, i1, i64) -> i64
    %r4 = func.call @t_expect(%r3, %k4, %c4) : (i64, i1, i64) -> i64
    %c5 = arith.constant 5 : i64
    %r5 = func.call @t_expect(%r4, %k5, %c5) : (i64, i1, i64) -> i64
    %c6 = arith.constant 6 : i64
    %r6 = func.call @t_expect(%r5, %k6, %c6) : (i64, i1, i64) -> i64
    %c7 = arith.constant 7 : i64
    %r7 = func.call @t_expect(%r6, %k7, %c7) : (i64, i1, i64) -> i64
    %c8 = arith.constant 8 : i64
    %r8 = func.call @t_expect(%r7, %k8, %c8) : (i64, i1, i64) -> i64
    %c9 = arith.constant 9 : i64
    %r9 = func.call @t_expect(%r8, %k9, %c9) : (i64, i1, i64) -> i64
    %c10 = arith.constant 10 : i64
    %r10 = func.call @t_expect(%r9, %k10, %c10) : (i64, i1, i64) -> i64
    llvm.call @free(%nodes) : (!llvm.ptr) -> ()
    llvm.call @free(%bf) : (!llvm.ptr) -> ()
    return %r10 : i64
  }
}
