// Per-class fair sharing of a block queue (spec §15.4): deficit round robin
// (Shreedhar & Varghese 1995) over four request classes, cost in sectors.
//
// Classes: 0 synchronous reads (latency-sensitive misses), 1 synchronous
// writes, flushes and commit dependencies, 2 bulk asynchronous transfers,
// 3 speculative read-ahead.  Each round credits every backlogged class its
// quantum; a class sends its head request while the request's cost fits its
// deficit.  A class that empties forfeits its deficit, so idle classes do
// not bank credit.  When no head fits, the number of whole rounds needed for
// the first one to fit is credited at once (O(classes), no spinning through
// empty rounds).  The `mask` argument of bf_dequeue excludes classes that
// are capped elsewhere (read-ahead may not take every request slot, spec
// §15.3).  The caller serialises every call.  io/blk.mlir queues requests
// here and materialises commands from them at dispatch; a back merge
// (Linux blk-mq attempt_back_merge) takes the next request of the class
// with bf_peek/bf_take.  Every operation is O(classes).
//
//   bf_init(bf, q0, q1, q2, q3)          quanta in sectors (>= 1)
//   bf_enqueue(bf, class, node, cost) -> 0 | -EINVAL (class >= 4)
//   bf_requeue(bf, class, node)          put back a dequeued node at the
//                                        head of its class and refund its
//                                        cost (it was not served)
//   bf_dequeue(bf, mask) -> node | null  next node of a class in mask
//   bf_peek(bf, class) -> node | null    head of a class
//   bf_take(bf, class) -> node           remove that head, charging its
//                                        cost to the class deficit
//   bf_count(bf) -> queued nodes, bf_class_count(bf, class) -> nodes
//
// Object @bf, node @bf_node (embedded in the request): guest/layout/blk.mlir.
module {

  // Class record of class c.

  func.func @bf_init(%bf: !llvm.ptr, %q0: i64, %q1: i64, %q2: i64, %q3: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ncls = layout.constant @BLKFAIR_CLASSES
    %null = llvm.mlir.zero : !llvm.ptr
    // The first round starts at class 0.
    %c3 = arith.constant 3 : i64
    layout.store %c3, %bf, @bf::@pos : i64, !llvm.ptr
    layout.store %c0, %bf, @bf::@queued : i64, !llvm.ptr
    scf.for %c = %c0 to %ncls step %c1 : i64 {
      %r = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
      %is0 = arith.cmpi eq, %c, %c0 : i64
      %is1 = arith.cmpi eq, %c, %c1 : i64
      %c2 = arith.constant 2 : i64
      %is2 = arith.cmpi eq, %c, %c2 : i64
      %qa = arith.select %is2, %q2, %q3 : i64
      %qb = arith.select %is1, %q1, %qa : i64
      %q = arith.select %is0, %q0, %qb : i64
      %qq = arith.maxui %q, %c1 : i64
      layout.store %null, %r, @bf_class::@head : !llvm.ptr, !llvm.ptr
      layout.store %null, %r, @bf_class::@tail : !llvm.ptr, !llvm.ptr
      layout.store %c0, %r, @bf_class::@count : i64, !llvm.ptr
      layout.store %c0, %r, @bf_class::@deficit : i64, !llvm.ptr
      layout.store %qq, %r, @bf_class::@quantum : i64, !llvm.ptr
    }
    return
  }

  func.func @bf_enqueue(%bf: !llvm.ptr, %c: i64, %node: !llvm.ptr, %cost: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ncls = layout.constant @BLKFAIR_CLASSES
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = arith.cmpi ult, %c, %ncls : i64
    %r = scf.if %ok -> (i64) {
      %k = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
      layout.store %null, %node, @bf_node::@next : !llvm.ptr, !llvm.ptr
      layout.store %cost, %node, @bf_node::@cost : i64, !llvm.ptr
      %tail = layout.load %k, @bf_class::@tail : !llvm.ptr -> !llvm.ptr
      %nul1 = llvm.mlir.zero : !llvm.ptr
      %empty = llvm.icmp "eq" %tail, %nul1 : !llvm.ptr
      scf.if %empty {
        layout.store %node, %k, @bf_class::@head : !llvm.ptr, !llvm.ptr
      } else {
        layout.store %node, %tail, @bf_node::@next : !llvm.ptr, !llvm.ptr
      }
      layout.store %node, %k, @bf_class::@tail : !llvm.ptr, !llvm.ptr
      %bv2 = layout.load %k, @bf_class::@count : !llvm.ptr -> i64
      %bn2 = arith.addi %bv2, %c1 : i64
      layout.store %bn2, %k, @bf_class::@count : i64, !llvm.ptr
      %bv3 = layout.load %bf, @bf::@queued : !llvm.ptr -> i64
      %bn3 = arith.addi %bv3, %c1 : i64
      layout.store %bn3, %bf, @bf::@queued : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @bf_requeue(%bf: !llvm.ptr, %c: i64, %node: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %k = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
    %head = layout.load %k, @bf_class::@head : !llvm.ptr -> !llvm.ptr
    layout.store %head, %node, @bf_node::@next : !llvm.ptr, !llvm.ptr
    %nul4 = llvm.mlir.zero : !llvm.ptr
    %empty = llvm.icmp "eq" %head, %nul4 : !llvm.ptr
    scf.if %empty {
      layout.store %node, %k, @bf_class::@tail : !llvm.ptr, !llvm.ptr
    }
    layout.store %node, %k, @bf_class::@head : !llvm.ptr, !llvm.ptr
    %cost = layout.load %node, @bf_node::@cost : !llvm.ptr -> i64
    %bv5 = layout.load %k, @bf_class::@deficit : !llvm.ptr -> i64
    %bn5 = arith.addi %bv5, %cost : i64
    layout.store %bn5, %k, @bf_class::@deficit : i64, !llvm.ptr
    %bv6 = layout.load %k, @bf_class::@count : !llvm.ptr -> i64
    %bn6 = arith.addi %bv6, %c1 : i64
    layout.store %bn6, %k, @bf_class::@count : i64, !llvm.ptr
    %bv7 = layout.load %bf, @bf::@queued : !llvm.ptr -> i64
    %bn7 = arith.addi %bv7, %c1 : i64
    layout.store %bn7, %bf, @bf::@queued : i64, !llvm.ptr
    return
  }

  // Class c is in mask and backlogged.
  func.func private @eligible(%bf: !llvm.ptr, %c: i64, %mask: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %b = arith.shrui %mask, %c : i64
    %bit = arith.andi %b, %c1 : i64
    %inmask = arith.cmpi ne, %bit, %c0 : i64
    %k = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
    %n = layout.load %k, @bf_class::@count : !llvm.ptr -> i64
    %busy = arith.cmpi ne, %n, %c0 : i64
    %r = arith.andi %inmask, %busy : i1
    return %r : i1
  }

  func.func private @scan(%bf: !llvm.ptr, %mask: i64, %alone: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ncls = layout.constant @BLKFAIR_CLASSES
    %m1 = arith.constant -1 : i64
    %rr = layout.load %bf, @bf::@pos : !llvm.ptr -> i64
    %found = scf.for %i = %c0 to %ncls step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %have = arith.cmpi sge, %f, %c0 : i64
      %r = scf.if %have -> (i64) {
        scf.yield %f : i64
      } else {
        %s = arith.addi %rr, %i : i64
        %c = arith.andi %s, %c3 : i64
        %el = func.call @eligible(%bf, %c, %mask) : (!llvm.ptr, i64, i64) -> i1
        %rr2 = scf.if %el -> (i64) {
          %k = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
          %h = layout.load %k, @bf_class::@head : !llvm.ptr -> !llvm.ptr
          %cost = layout.load %h, @bf_node::@cost : !llvm.ptr -> i64
          %def = layout.load %k, @bf_class::@deficit : !llvm.ptr -> i64
          %fits = arith.cmpi ule, %cost, %def : i64
          %serve = arith.ori %alone, %fits : i1
          %v = arith.select %serve, %c, %m1 : i64
          scf.yield %v : i64
        } else {
          scf.yield %m1 : i64
        }
        scf.yield %rr2 : i64
      }
      scf.yield %r : i64
    }
    return %found : i64
  }

  // Credits every eligible class the whole rounds needed until the first
  // head fits; false when no class is eligible.
  func.func private @credit(%bf: !llvm.ptr, %mask: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ncls = layout.constant @BLKFAIR_CLASSES
    %max = arith.constant -1 : i64
    %rounds = scf.for %c = %c0 to %ncls step %c1 iter_args(%best = %max) -> (i64) : i64 {
      %el = func.call @eligible(%bf, %c, %mask) : (!llvm.ptr, i64, i64) -> i1
      %r = scf.if %el -> (i64) {
        %k = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
        %h = layout.load %k, @bf_class::@head : !llvm.ptr -> !llvm.ptr
        %cost = layout.load %h, @bf_node::@cost : !llvm.ptr -> i64
        %def = layout.load %k, @bf_class::@deficit : !llvm.ptr -> i64
        %q = layout.load %k, @bf_class::@quantum : !llvm.ptr -> i64
        %short0 = arith.subi %cost, %def : i64
        %pos = arith.cmpi ugt, %cost, %def : i64
        %short = arith.select %pos, %short0, %c0 : i64
        %qm1 = arith.subi %q, %c1 : i64
        %num = arith.addi %short, %qm1 : i64
        %need = arith.divui %num, %q : i64
        %m = arith.minui %best, %need : i64
        scf.yield %m : i64
      } else {
        scf.yield %best : i64
      }
      scf.yield %r : i64
    }
    %any = arith.cmpi ne, %rounds, %max : i64
    scf.if %any {
      scf.for %c = %c0 to %ncls step %c1 : i64 {
        %el = func.call @eligible(%bf, %c, %mask) : (!llvm.ptr, i64, i64) -> i1
        scf.if %el {
          %k = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
          %q = layout.load %k, @bf_class::@quantum : !llvm.ptr -> i64
          %add = arith.muli %rounds, %q : i64
          %bv8 = layout.load %k, @bf_class::@deficit : !llvm.ptr -> i64
          %bn8 = arith.addi %bv8, %add : i64
          layout.store %bn8, %k, @bf_class::@deficit : i64, !llvm.ptr
        }
      }
    }
    return %any : i1
  }

  func.func @bf_dequeue(%bf: !llvm.ptr, %mask: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %bf, @bf::@queued : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %empty, ^none, ^pick
  ^none:
    return %null : !llvm.ptr
  ^pick:
    %alone = arith.cmpi eq, %n, %c1 : i64
    %s0 = func.call @scan(%bf, %mask, %alone) : (!llvm.ptr, i64, i1) -> i64
    %miss = arith.cmpi slt, %s0, %c0 : i64
    %many = arith.cmpi ugt, %n, %c1 : i64
    %need = arith.andi %miss, %many : i1
    %s = scf.if %need -> (i64) {
      %credited = func.call @credit(%bf, %mask) : (!llvm.ptr, i64) -> i1
      %s1 = scf.if %credited -> (i64) {
        // A new round starts after the class that ended the last one.
        %c3r = arith.constant 3 : i64
        %rr = layout.load %bf, @bf::@pos : !llvm.ptr -> i64
        %rr1 = arith.addi %rr, %c1 : i64
        %rr2 = arith.andi %rr1, %c3r : i64
        layout.store %rr2, %bf, @bf::@pos : i64, !llvm.ptr
        %x = func.call @scan(%bf, %mask, %alone) : (!llvm.ptr, i64, i1) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %s1 : i64
    } else {
      scf.yield %s0 : i64
    }
    %none = arith.cmpi slt, %s, %c0 : i64
    cf.cond_br %none, ^none, ^serve
  ^serve:
    layout.store %s, %bf, @bf::@pos : i64, !llvm.ptr
    %h = func.call @bf_take(%bf, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    return %h : !llvm.ptr
  }

  // Head of class c without removing it; null when the class is empty.
  func.func @bf_peek(%bf: !llvm.ptr, %c: i64) -> !llvm.ptr {
    %k = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
    %h = layout.load %k, @bf_class::@head : !llvm.ptr -> !llvm.ptr
    return %h : !llvm.ptr
  }

  // Removes the head of class c (non-empty) outside the round-robin order,
  // charging its cost to the class deficit (saturating at 0; an emptied
  // class forfeits it).
  func.func @bf_take(%bf: !llvm.ptr, %c: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %k = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
    %h = layout.load %k, @bf_class::@head : !llvm.ptr -> !llvm.ptr
    %next = layout.load %h, @bf_node::@next : !llvm.ptr -> !llvm.ptr
    layout.store %next, %k, @bf_class::@head : !llvm.ptr, !llvm.ptr
    %last = llvm.icmp "eq" %next, %null : !llvm.ptr
    scf.if %last {
      layout.store %null, %k, @bf_class::@tail : !llvm.ptr, !llvm.ptr
    }
    %cost = layout.load %h, @bf_node::@cost : !llvm.ptr -> i64
    %def = layout.load %k, @bf_class::@deficit : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %cost, %def : i64
    %d1 = arith.subi %def, %cost : i64
    %d2 = arith.select %over, %c0, %d1 : i64
    %d3 = arith.select %last, %c0, %d2 : i64
    layout.store %d3, %k, @bf_class::@deficit : i64, !llvm.ptr
    %n = layout.load %k, @bf_class::@count : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %k, @bf_class::@count : i64, !llvm.ptr
    %q = layout.load %bf, @bf::@queued : !llvm.ptr -> i64
    %q1 = arith.subi %q, %c1 : i64
    layout.store %q1, %bf, @bf::@queued : i64, !llvm.ptr
    layout.store %null, %h, @bf_node::@next : !llvm.ptr, !llvm.ptr
    return %h : !llvm.ptr
  }

  func.func @bf_count(%bf: !llvm.ptr) -> i64 {
    %v = layout.load %bf, @bf::@queued : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @bf_class_count(%bf: !llvm.ptr, %c: i64) -> i64 {
    %k = layout.addr %bf, @bf::@classes[%c] : !llvm.ptr
    %v = layout.load %k, @bf_class::@count : !llvm.ptr -> i64
    return %v : i64
  }
}
