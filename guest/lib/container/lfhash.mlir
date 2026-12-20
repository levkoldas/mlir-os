// Lock-free hash set over Harris lists with SCOT traversals (spec 39.2,
// 39.3: an index pool read by preemptible tasks while it keeps changing).
//
// Buckets: 2^bits heads, a key's bucket by Fibonacci hashing (the high bits
// of key x 0x9E3779B97F4A7C15).  Each bucket is T. L. Harris's sorted
// lock-free list ("A Pragmatic Implementation of Non-Blocking
// Linked-Lists", DISC 2001): removal first marks the member's next link
// (bit 0: logically deleted), then a CAS on its predecessor unlinks it; a
// traversal passes over chains of marked nodes optimistically and unlinks
// a whole chain with one CAS.  Searches never write.
//
// Reclamation: each set has its own domain (sync/crystal.mlir), so its
// readers and its retired nodes never involve another pool's.  Harris's
// optimistic traversal is unsafe with hazard-style reservations as such
// (a reservation made on a node of an already unlinked chain protects
// nothing); SCOT (M. A. H. Arovi and R. Nikolaev, "Fixing Non-blocking
// Data Structures for Better Compatibility with Memory Reclamation
// Schemes", PPoPP 2026, Figure 5) makes it safe: slot LFH_PREV holds the
// last node that was not deleted, LFH_UNSAFE the first deleted one after
// it, and at every step inside a marked chain the traversal checks that
// the last safe node still links to that first deleted node, restarting
// from the bucket head when not.  A chain is only ever unlinked whole from
// a safe predecessor, so while the check holds, nothing of it was retired.
// The node unlinked by a CAS is retired by the thread whose CAS unlinked
// it, through the set's release function fn(obj) after the domain's grace.
// Protections and retirements are `sync` ops (spec 39.4): a chain's
// retirements reach the domain as one batch (ring0-lower-sync buffers the
// retirements of retire_chain's loop).
//
// Members embed an @lfh_node (key set by the caller before insertion).  A
// node lfh_find returns stays protected (slot LFH_CURR of the caller's
// record) until the record's next set operation or cr_release: the caller
// takes its own reference before then if it keeps the member.
//
// Costs: expected O(1 + n / 2^bits) per operation, each traversal step a
// domain protection (a load and compare while the era stands); a failed
// SCOT check restarts the bucket.
//
//   lfh_new(bits, fn) -> set | null      2^bits buckets, bits 1..20
//   lfh_dom(set) -> its domain           cr_acquire / cr_release records
//   lfh_insert(set, rec, node, obj) -> 0 | -EEXIST
//   lfh_find(set, rec, key) -> node | null
//   lfh_remove(set, rec, key) -> removed   retired: fn(obj) follows
//   lfh_count(set) -> members
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @cr_new() -> !llvm.ptr
  llvm.func @cr_birth(!llvm.ptr, !llvm.ptr, !llvm.ptr)

  func.func @lfh_new(%bits: i64, %fn: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lo = arith.cmpi ult, %bits, %c1 : i64
    %hi = arith.cmpi ugt, %bits, %c20 : i64
    %bad = arith.ori %lo, %hi : i1
    cf.cond_br %bad, ^ret(%z : !llvm.ptr), ^alloc
  ^alloc:
    %n = arith.shli %c1, %bits : i64
    %hb = arith.muli %n, %c8 : i64
    %hdr = layout.size @lfh
    %sz = arith.addi %hdr, %hb : i64
    %s = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %s, %z : !llvm.ptr
    cf.cond_br %oom, ^ret(%z : !llvm.ptr), ^dom
  ^dom:
    %d = llvm.call @cr_new() : () -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %z : !llvm.ptr
    cf.cond_br %nod, ^nodom, ^fill
  ^nodom:
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    cf.br ^ret(%z : !llvm.ptr)
  ^fill:
    layout.store %d, %s, @lfh::@dom : !llvm.ptr, !llvm.ptr
    layout.store %bits, %s, @lfh::@bits : i64, !llvm.ptr
    layout.store %fn, %s, @lfh::@fn : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%s : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @lfh_dom(%s: !llvm.ptr) -> !llvm.ptr {
    %d = layout.load %s, @lfh::@dom : !llvm.ptr -> !llvm.ptr
    return %d : !llvm.ptr
  }

  func.func @lfh_count(%s: !llvm.ptr) -> i64 {
    %n = layout.load %s, @lfh::@count atomic monotonic : !llvm.ptr -> i64
    return %n : i64
  }

  // The head link of key's bucket.
  func.func private @bucket(%s: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %c64 = arith.constant 64 : i64
    %c8 = arith.constant 8 : i64
    %phi = arith.constant -7046029254386353131 : i64
    %bits = layout.load %s, @lfh::@bits : !llvm.ptr -> i64
    %h = arith.muli %key, %phi : i64
    %sh = arith.subi %c64, %bits : i64
    %i = arith.shrui %h, %sh : i64
    %hdr = layout.size @lfh
    %o = arith.muli %i, %c8 : i64
    %o2 = arith.addi %o, %hdr : i64
    %p = llvm.getelementptr %s[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @marked(%p: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %i = llvm.ptrtoint %p : !llvm.ptr to i64
    %b = arith.andi %i, %c1 : i64
    %r = arith.cmpi eq, %b, %c1 : i64
    return %r : i1
  }

  func.func private @unmark(%p: !llvm.ptr) -> !llvm.ptr {
    %m = arith.constant -2 : i64
    %i = llvm.ptrtoint %p : !llvm.ptr to i64
    %u = arith.andi %i, %m : i64
    %r = llvm.inttoptr %u : i64 to !llvm.ptr
    return %r : !llvm.ptr
  }

  // Retires the unlinked chain from `from` up to (not including) `to`.
  func.func private @retire_chain(%s: !llvm.ptr, %from: !llvm.ptr, %to: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %d = layout.load %s, @lfh::@dom : !llvm.ptr -> !llvm.ptr
    %fn = layout.load %s, @lfh::@fn : !llvm.ptr -> !llvm.ptr
    %cp = layout.addr %s, @lfh::@count : !llvm.ptr
    %e = scf.while (%n = %from) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %n, %to : !llvm.ptr
      scf.condition(%more) %n : !llvm.ptr
    } do {
    ^bb0(%n: !llvm.ptr):
      %nx0 = layout.load %n, @lfh_node::@next atomic acquire : !llvm.ptr -> !llvm.ptr
      %nx = func.call @unmark(%nx0) : (!llvm.ptr) -> !llvm.ptr
      %cr = layout.addr %n, @lfh_node::@cr : !llvm.ptr
      %o = llvm.atomicrmw sub %cp, %c1 monotonic : !llvm.ptr, i64
      sync.retire crystal(%d) %cr fn %fn
      scf.yield %nx : !llvm.ptr
    }
    return
  }

  // Harris's search with SCOT checks (Arovi and Nikolaev, Figure 5 left).
  // Returns (found, prev link, curr, next): prev the link of the last safe
  // node (or the bucket head) and curr the first unmarked node with a key
  // >= key, or null.  Unless srch, a marked chain between them is unlinked
  // and retired first.
  func.func private @find(%s: !llvm.ptr, %rec: !llvm.ptr, %key: i64, %srch: i1)
      -> (i1, !llvm.ptr, !llvm.ptr, !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %snext = layout.constant @LFH_NEXT
    %scurr = layout.constant @LFH_CURR
    %sprev = layout.constant @LFH_PREV
    %sunsafe = layout.constant @LFH_UNSAFE
    %d = layout.load %s, @lfh::@dom : !llvm.ptr -> !llvm.ptr
    %head = func.call @bucket(%s, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    cf.br ^restart
  ^restart:
    %c0p = sync.protect crystal(%d) %rec[%scurr], %head
    sync.dup crystal(%d) %rec[%scurr] to [%sunsafe]
    cf.br ^loop(%head, %c0p, %c0p : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^loop(%prev: !llvm.ptr, %curr: !llvm.ptr, %pn: !llvm.ptr):
    %end = llvm.icmp "eq" %curr, %z : !llvm.ptr
    cf.cond_br %end, ^done(%prev, %curr, %z, %pn : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr), ^step
  ^step:
    %np = layout.addr %curr, @lfh_node::@next : !llvm.ptr
    %next = sync.protect crystal(%d) %rec[%snext], %np
    %m = func.call @marked(%next) : (!llvm.ptr) -> i1
    cf.cond_br %m, ^danger, ^safe
  ^safe:
    %ck = layout.load %curr, @lfh_node::@key : !llvm.ptr -> i64
    %ge = arith.cmpi uge, %ck, %key : i64
    cf.cond_br %ge, ^done(%prev, %curr, %next, %pn : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr), ^pass_safe
  ^pass_safe:
    // curr is the last safe node, next the candidate first unsafe one.
    sync.dup crystal(%d) %rec[%scurr] to [%sprev]
    sync.dup crystal(%d) %rec[%snext] to [%sunsafe]
    sync.dup crystal(%d) %rec[%snext] to [%scurr]
    cf.br ^loop(%np, %next, %next : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^danger:
    // Inside a marked chain: the last safe node must still link to its
    // first node, else part of the chain may be gone.
    %v = llvm.load %prev atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %moved = llvm.icmp "ne" %v, %pn : !llvm.ptr
    cf.cond_br %moved, ^restart, ^pass_danger
  ^pass_danger:
    %un = func.call @unmark(%next) : (!llvm.ptr) -> !llvm.ptr
    sync.dup crystal(%d) %rec[%snext] to [%scurr]
    cf.br ^loop(%prev, %un, %pn : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^done(%p: !llvm.ptr, %c: !llvm.ptr, %n: !llvm.ptr, %pn2: !llvm.ptr):
    %chain = llvm.icmp "ne" %pn2, %c : !llvm.ptr
    %some = llvm.icmp "ne" %pn2, %z : !llvm.ptr
    %write = arith.xori %srch, %true : i1
    %w0 = arith.andi %chain, %some : i1
    %unlink = arith.andi %w0, %write : i1
    cf.cond_br %unlink, ^cas(%p, %c, %n, %pn2 : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr), ^ret(%p, %c, %n : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^cas(%p2: !llvm.ptr, %c2: !llvm.ptr, %n2: !llvm.ptr, %pn3: !llvm.ptr):
    %pair = llvm.cmpxchg %p2, %pn3, %c2 seq_cst seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %ok, ^unlinked(%p2, %c2, %n2, %pn3 : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr), ^restart
  ^unlinked(%p3: !llvm.ptr, %c3: !llvm.ptr, %n3: !llvm.ptr, %pn4: !llvm.ptr):
    func.call @retire_chain(%s, %pn4, %c3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret(%p3, %c3, %n3 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^ret(%rp: !llvm.ptr, %rc: !llvm.ptr, %rn: !llvm.ptr):
    %has = llvm.icmp "ne" %rc, %z : !llvm.ptr
    %found = scf.if %has -> (i1) {
      %k = layout.load %rc, @lfh_node::@key : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %k, %key : i64
      scf.yield %eq : i1
    } else {
      scf.yield %false : i1
    }
    return %found, %rp, %rc, %rn : i1, !llvm.ptr, !llvm.ptr, !llvm.ptr
  }

  func.func @lfh_insert(%s: !llvm.ptr, %rec: !llvm.ptr, %node: !llvm.ptr, %obj: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %eexist = arith.constant -17 : i64
    %d = layout.load %s, @lfh::@dom : !llvm.ptr -> !llvm.ptr
    %key = layout.load %node, @lfh_node::@key : !llvm.ptr -> i64
    %cr = layout.addr %node, @lfh_node::@cr : !llvm.ptr
    llvm.call @cr_birth(%d, %cr, %obj) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    cf.br ^try
  ^try:
    %f:4 = func.call @find(%s, %rec, %key, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> (i1, !llvm.ptr, !llvm.ptr, !llvm.ptr)
    cf.cond_br %f#0, ^ret(%eexist : i64), ^link
  ^link:
    layout.store %f#2, %node, @lfh_node::@next : !llvm.ptr, !llvm.ptr
    %pair = llvm.cmpxchg %f#1, %f#2, %node seq_cst seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %ok, ^added, ^try
  ^added:
    %cp = layout.addr %s, @lfh::@count : !llvm.ptr
    %o = llvm.atomicrmw add %cp, %c1 monotonic : !llvm.ptr, i64
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @lfh_find(%s: !llvm.ptr, %rec: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %f:4 = func.call @find(%s, %rec, %key, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> (i1, !llvm.ptr, !llvm.ptr, !llvm.ptr)
    %r = arith.select %f#0, %f#2, %z : !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @lfh_remove(%s: !llvm.ptr, %rec: !llvm.ptr, %key: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    cf.br ^try
  ^try:
    %f:4 = func.call @find(%s, %rec, %key, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> (i1, !llvm.ptr, !llvm.ptr, !llvm.ptr)
    cf.cond_br %f#0, ^mark, ^ret(%false : i1)
  ^mark:
    // Logical deletion: mark curr's next link.
    %np = layout.addr %f#2, @lfh_node::@next : !llvm.ptr
    %ni = llvm.ptrtoint %f#3 : !llvm.ptr to i64
    %mi = arith.ori %ni, %c1 : i64
    %mp = llvm.inttoptr %mi : i64 to !llvm.ptr
    %pair = llvm.cmpxchg %np, %f#3, %mp seq_cst seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %ok, ^unlink, ^try
  ^unlink:
    // Physical deletion; on failure a search unlinks and retires it.
    %p2 = llvm.cmpxchg %f#1, %f#2, %f#3 seq_cst seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %ok2 = llvm.extractvalue %p2[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %ok2, ^retire, ^clean
  ^retire:
    func.call @retire_chain(%s, %f#2, %f#3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret(%true : i1)
  ^clean:
    %g:4 = func.call @find(%s, %rec, %key, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> (i1, !llvm.ptr, !llvm.ptr, !llvm.ptr)
    cf.br ^ret(%true : i1)
  ^ret(%r: i1):
    return %r : i1
  }
}
