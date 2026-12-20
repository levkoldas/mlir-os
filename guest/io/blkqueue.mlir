// Per-queue block request accounting (spec §15.4): a depth limit on the
// commands a request queue keeps in flight and the in-flight list in
// submission order, so the oldest outstanding command (the one a timeout
// is measured against) is the list head.
//
// The limit starts at the queue's ring size: roughly R x L commands must be
// in flight to sustain R operations per second at service time L (spec
// §15.4); the ring bounds what the device can see at once, and a smaller
// limit keeps latency-sensitive classes from queueing behind a deep bulk
// backlog.  The caller serialises every call (the owning queue's lock).
//
//   bq_init(bq, depth)                 depth >= 1
//   bq_full(bq) -> i1                  in flight >= depth
//   bq_start(bq, node, now_ns)         count a command as in flight
//   bq_finish(bq, node)                it completed (any order)
//   bq_oldest(bq) -> start ns | -1     submission time of the oldest command
//   bq_inflight / bq_depth / bq_completed / bq_peak (bq) -> i64
//   bq_set_depth(bq, depth)            new limit (>= 1); commands already in
//                                      flight beyond it drain normally
//
// Object @bq, node @bq_node (embedded in the command): guest/layout/blk.mlir.
module {


  func.func @bq_init(%bq: !llvm.ptr, %depth: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = arith.maxui %depth, %c1 : i64
    layout.store %d, %bq, @bq::@depth : i64, !llvm.ptr
    layout.store %c0, %bq, @bq::@inflight : i64, !llvm.ptr
    layout.store %null, %bq, @bq::@head : !llvm.ptr, !llvm.ptr
    layout.store %null, %bq, @bq::@tail : !llvm.ptr, !llvm.ptr
    layout.store %c0, %bq, @bq::@completed : i64, !llvm.ptr
    layout.store %c0, %bq, @bq::@peak : i64, !llvm.ptr
    return
  }

  func.func @bq_full(%bq: !llvm.ptr) -> i1 {
    %d = layout.load %bq, @bq::@depth : !llvm.ptr -> i64
    %n = layout.load %bq, @bq::@inflight : !llvm.ptr -> i64
    %r = arith.cmpi uge, %n, %d : i64
    return %r : i1
  }

  // Appends node at the tail (newest).
  func.func @bq_start(%bq: !llvm.ptr, %node: !llvm.ptr, %now: i64) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tail = layout.load %bq, @bq::@tail : !llvm.ptr -> !llvm.ptr
    layout.store %tail, %node, @bq_node::@prev : !llvm.ptr, !llvm.ptr
    layout.store %null, %node, @bq_node::@next : !llvm.ptr, !llvm.ptr
    layout.store %now, %node, @bq_node::@start : i64, !llvm.ptr
    %nul1 = llvm.mlir.zero : !llvm.ptr
    %empty = llvm.icmp "eq" %tail, %nul1 : !llvm.ptr
    scf.if %empty {
      layout.store %node, %bq, @bq::@head : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %node, %tail, @bq_node::@next : !llvm.ptr, !llvm.ptr
    }
    layout.store %node, %bq, @bq::@tail : !llvm.ptr, !llvm.ptr
    %n = layout.load %bq, @bq::@inflight : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %bq, @bq::@inflight : i64, !llvm.ptr
    %pk = layout.load %bq, @bq::@peak : !llvm.ptr -> i64
    %pk1 = arith.maxui %pk, %n1 : i64
    layout.store %pk1, %bq, @bq::@peak : i64, !llvm.ptr
    return
  }

  func.func @bq_finish(%bq: !llvm.ptr, %node: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %prev = layout.load %node, @bq_node::@prev : !llvm.ptr -> !llvm.ptr
    %next = layout.load %node, @bq_node::@next : !llvm.ptr -> !llvm.ptr
    %nul2 = llvm.mlir.zero : !llvm.ptr
    %nop = llvm.icmp "eq" %prev, %nul2 : !llvm.ptr
    scf.if %nop {
      layout.store %next, %bq, @bq::@head : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %next, %prev, @bq_node::@next : !llvm.ptr, !llvm.ptr
    }
    %nul3 = llvm.mlir.zero : !llvm.ptr
    %non = llvm.icmp "eq" %next, %nul3 : !llvm.ptr
    scf.if %non {
      layout.store %prev, %bq, @bq::@tail : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %prev, %next, @bq_node::@prev : !llvm.ptr, !llvm.ptr
    }
    layout.store %null, %node, @bq_node::@prev : !llvm.ptr, !llvm.ptr
    layout.store %null, %node, @bq_node::@next : !llvm.ptr, !llvm.ptr
    %n = layout.load %bq, @bq::@inflight : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %bq, @bq::@inflight : i64, !llvm.ptr
    %d = layout.load %bq, @bq::@completed : !llvm.ptr -> i64
    %d1 = arith.addi %d, %c1 : i64
    layout.store %d1, %bq, @bq::@completed : i64, !llvm.ptr
    return
  }

  func.func @bq_oldest(%bq: !llvm.ptr) -> i64 {
    %m1 = arith.constant -1 : i64
    %h = layout.load %bq, @bq::@head : !llvm.ptr -> !llvm.ptr
    %nul4 = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %h, %nul4 : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %m1 : i64
    } else {
      %t = layout.load %h, @bq_node::@start : !llvm.ptr -> i64
      scf.yield %t : i64
    }
    return %r : i64
  }

  func.func @bq_set_depth(%bq: !llvm.ptr, %depth: i64) {
    %c1 = arith.constant 1 : i64
    %d = arith.maxui %depth, %c1 : i64
    layout.store %d, %bq, @bq::@depth : i64, !llvm.ptr
    return
  }

  func.func @bq_depth(%bq: !llvm.ptr) -> i64 {
    %v = layout.load %bq, @bq::@depth : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @bq_inflight(%bq: !llvm.ptr) -> i64 {
    %v = layout.load %bq, @bq::@inflight : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @bq_completed(%bq: !llvm.ptr) -> i64 {
    %v = layout.load %bq, @bq::@completed : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @bq_peak(%bq: !llvm.ptr) -> i64 {
    %v = layout.load %bq, @bq::@peak : !llvm.ptr -> i64
    return %v : i64
  }
}
