// Pool-local era reclamation (spec 6.3, 39.2-39.3): the lock-free
// Crystalline-L scheme of R. Nikolaev and B. Ravindran, "A Family of Fast
// and Memory Efficient Lock- and Wait-Free Reclamation" (PLDI 2024), whose
// core is Hyaline-S ("Snapshot-Free, Transparent, and Robust Memory
// Reclamation for Lock-Free Data Structures", PLDI 2021), one domain per
// pool.
//
// Why next to hazard pointers (sync/hazard.mlir).  A hazard pointer costs
// a sequentially consistent store and a reload per protected pointer, so
// a traversal pays a full fence per node; an era reservation is re-stored
// only when the domain's era has moved since the slot's last protection,
// so a traversal mostly pays one load and a compare per node
// (test_cr_bench measures both on the same list: "bench: protect").  Like
// hazard pointers, and unlike QSBR (sync/rcu.mlir), a stalled reader
// holds back only what it may still reach: retired nodes born no later
// than its reserved era, never newer ones.  Task records stay on hazard
// pointers (one protection per operation); traversal-heavy indexes take a
// domain (lib/container/lfhash.mlir).
//
// Pool-local lifetime (spec 39.3, 42.9).  Every domain has its own era
// clock, records and retire batches, and reclamation in one domain never
// looks at another's readers: a reader stalled in one index pool retains
// nothing of any other pool, and no pool waits on a global epoch.
//
// Protocol.  Objects embed a @cr_node; cr_birth stamps it with the
// domain's era before the object is published, and every CR_ERA_FREQ
// births on a CPU advance the era.  A reader holds a record (a task's, not
// a CPU's: it may be preempted or migrate) of CR_SLOTS slots, each one
// protected pointer at a time.  cr_protect(rec, slot, src) loads *src and
// the era and returns once the era equals the slot's reservation; when it
// does not, the slot's list of retired nodes is detached and released and
// the slot reserves the current era (seq_cst) before the load is redone.
// So a returned pointer was reachable while its slot reserved an era no
// earlier than its birth.  cr_dup copies one slot's reservation to another
// (SCOT's dup).
//
// Retirement batches per CPU (interrupts disabled): a batch is sent once
// it holds CR_BATCH_MIN nodes and at least one more node than there are
// slots that reserve an era at or after the batch's oldest birth.  One
// node goes onto each such slot's list (CAS; a slot that went inactive is
// skipped); the batch's first-retired node keeps the count of insertions,
// started at CR_BIAS and adjusted by (inserted - CR_BIAS) once they are
// all done, so readers' decrements cannot reach 0 early.  A reader that
// leaves a slot (cr_release, or a new reservation) walks its list and
// decrements each node's batch; whoever brings a batch to 0 frees every
// node of it (fn(obj)).  A batch no slot can reach goes at once.
// Retention: a stalled reader keeps at most the batches retired while it
// reserved an era at or after their oldest birth, and each CPU at most one
// batch of max(CR_BATCH_MIN, slots in use + 1) nodes.
//
// Costs: cr_protect O(1) while the era stands; a new reservation
// O(nodes released); cr_retire O(n) for n nodes plus O(records x
// CR_SLOTS) per batch sent; cr_birth O(1).
//
// Callers write the `sync` ops (spec 39.4, compiler/lib/Conversion/
// LowerSync.cpp): sync.acquire / protect / dup / release / retire
// crystal(%dom) lower to the calls below, and ring0-lower-sync hands the
// retirements of one loop or one block to a single cr_retire.
//
//   cr_new() -> dom | null                     domains live as long as
//                                              their pool (never freed)
//   cr_acquire(dom) -> rec | null              null: CR_MAX_RECORDS in use
//   cr_protect(dom, rec, slot, src) -> ptr     *src protected in slot
//   cr_dup(dom, rec, from, to)                 to protects what from does
//   cr_release(dom, rec)                       ends every protection
//   cr_birth(dom, node, obj)                   before obj is published
//   cr_retire(dom, nodes, n, fn)               nodes[0..n) after their
//                                              objects are unlinked
//   cr_flush(dom) -> 1 sent | 0                sends this CPU's batch now
//   cr_stat(dom, k) -> 0 retired, 1 freed, 2 era, 3 records
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @cpu_id() -> i64

  func.func private @cpu_of(%d: !llvm.ptr, %cpu: i64) -> !llvm.ptr {
    %hdr = layout.size @cr_dom
    %sz = layout.size @cr_cpu
    %o = arith.muli %cpu, %sz : i64
    %o2 = arith.addi %o, %hdr : i64
    %p = llvm.getelementptr %d[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @cr_new() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hdr = layout.size @cr_dom
    %csz = layout.size @cr_cpu
    %n = layout.constant @MAX_CPUS
    %all = arith.muli %csz, %n : i64
    %sz = arith.addi %hdr, %all : i64
    %d = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %d, %z : !llvm.ptr
    scf.if %ok {
      layout.store %c1, %d, @cr_dom::@era : i64, !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %cs = func.call @cpu_of(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %m1, %cs, @cr_cpu::@min_birth : i64, !llvm.ptr
      }
    }
    return %d : !llvm.ptr
  }

  //===-- batches -----------------------------------------------------------===//

  // Frees every node of the batch whose refs node is r.
  func.func private @free_batch(%d: !llvm.ptr, %r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %h = layout.load %r, @cr_node::@link : !llvm.ptr -> !llvm.ptr
    %fin:2 = scf.while (%n = %h, %k = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %n, %z : !llvm.ptr
      scf.condition(%more) %n, %k : !llvm.ptr, i64
    } do {
    ^bb0(%n: !llvm.ptr, %k: i64):
      %nx = layout.load %n, @cr_node::@next : !llvm.ptr -> !llvm.ptr
      %obj = layout.load %n, @cr_node::@obj : !llvm.ptr -> !llvm.ptr
      %fn = layout.load %n, @cr_node::@fn : !llvm.ptr -> !llvm.ptr
      llvm.call %fn(%obj) : !llvm.ptr, (!llvm.ptr) -> ()
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %nx, %k1 : !llvm.ptr, i64
    }
    %fp = layout.addr %d, @cr_dom::@freed : !llvm.ptr
    %o = llvm.atomicrmw add %fp, %fin#1 monotonic : !llvm.ptr, i64
    return
  }

  // Releases a detached slot list: one reference per node on its batch.
  func.func private @traverse(%d: !llvm.ptr, %l: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %inact = layout.constant @CR_INACTIVE
    %z = llvm.mlir.zero : !llvm.ptr
    %li = llvm.ptrtoint %l : !llvm.ptr to i64
    %real = arith.cmpi ugt, %li, %inact : i64
    %l0 = arith.select %real, %l, %z : !llvm.ptr
    %e = scf.while (%n = %l0) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %n, %z : !llvm.ptr
      scf.condition(%more) %n : !llvm.ptr
    } do {
    ^bb0(%n: !llvm.ptr):
      %nx = layout.load %n, @cr_node::@link : !llvm.ptr -> !llvm.ptr
      %ri = layout.load %n, @cr_node::@ref : !llvm.ptr -> i64
      %r = llvm.inttoptr %ri : i64 to !llvm.ptr
      %rp = layout.addr %r, @cr_node::@ref : !llvm.ptr
      %old = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
      %last = arith.cmpi eq, %old, %c1 : i64
      scf.if %last {
        func.call @free_batch(%d, %r) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield %nx : !llvm.ptr
    }
    return
  }

  // Sends batch cs when it has a node for every slot that may reach it
  // (interrupts disabled).  Returns whether it went.
  func.func private @try_retire(%d: !llvm.ptr, %cs: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %true = arith.constant true
    %inact = layout.constant @CR_INACTIVE
    %nslots = layout.constant @CR_SLOTS
    %bias = layout.constant @CR_BIAS
    %head = layout.load %cs, @cr_cpu::@head : !llvm.ptr -> !llvm.ptr
    %refs = layout.load %cs, @cr_cpu::@refs : !llvm.ptr -> !llvm.ptr
    %minb = layout.load %cs, @cr_cpu::@min_birth : !llvm.ptr -> i64
    // Assign one node per reaching slot (curr: the next unassigned node;
    // the refs node is never assigned).
    llvm.fence seq_cst
    %rh = layout.load %d, @cr_dom::@records atomic acquire : !llvm.ptr -> !llvm.ptr
    %walk:3 = scf.while (%r = %rh, %curr = %head, %ok = %true) : (!llvm.ptr, !llvm.ptr, i1) -> (!llvm.ptr, !llvm.ptr, i1) {
      %more = llvm.icmp "ne" %r, %z : !llvm.ptr
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %r, %curr, %ok : !llvm.ptr, !llvm.ptr, i1
    } do {
    ^bb0(%r: !llvm.ptr, %curr: !llvm.ptr, %ok: i1):
      %res:2 = scf.for %j = %c0 to %nslots step %c1 iter_args(%cu = %curr, %k = %ok) -> (!llvm.ptr, i1) : i64 {
        %sp = layout.addr %r, @cr_rec::@slots[%j] : !llvm.ptr
        %lp = layout.addr %sp, @cr_slot::@list : !llvm.ptr
        %l = llvm.load %lp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %li = llvm.ptrtoint %l : !llvm.ptr to i64
        %active = arith.cmpi ne, %li, %inact : i64
        %era = layout.load %sp, @cr_slot::@era atomic seq_cst : !llvm.ptr -> i64
        %reach = arith.cmpi uge, %era, %minb : i64
        %want = arith.andi %active, %reach : i1
        %use = arith.andi %want, %k : i1
        %short = llvm.icmp "eq" %cu, %refs : !llvm.ptr
        %fail = arith.andi %use, %short : i1
        %assign = arith.xori %short, %true : i1
        %doit = arith.andi %use, %assign : i1
        %nx = scf.if %doit -> (!llvm.ptr) {
          layout.store %sp, %cu, @cr_node::@link : !llvm.ptr, !llvm.ptr
          %n2 = layout.load %cu, @cr_node::@next : !llvm.ptr -> !llvm.ptr
          scf.yield %n2 : !llvm.ptr
        } else {
          scf.yield %cu : !llvm.ptr
        }
        %nf = arith.xori %fail, %true : i1
        %k2 = arith.andi %k, %nf : i1
        scf.yield %nx, %k2 : !llvm.ptr, i1
      }
      %nr = layout.load %r, @cr_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nr, %res#0, %res#1 : !llvm.ptr, !llvm.ptr, i1
    }
    scf.if %walk#2 {
      // Detach the batch from the CPU, then insert.
      layout.store %z, %cs, @cr_cpu::@head : !llvm.ptr, !llvm.ptr
      layout.store %z, %cs, @cr_cpu::@refs : !llvm.ptr, !llvm.ptr
      layout.store %c0, %cs, @cr_cpu::@count : i64, !llvm.ptr
      layout.store %m1, %cs, @cr_cpu::@min_birth : i64, !llvm.ptr
      layout.store %head, %refs, @cr_node::@link : !llvm.ptr, !llvm.ptr
      layout.store %bias, %refs, @cr_node::@ref : i64, !llvm.ptr
      %refi = llvm.ptrtoint %refs : !llvm.ptr to i64
      %ins:2 = scf.while (%n = %head, %cnt = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
        %more = llvm.icmp "ne" %n, %walk#1 : !llvm.ptr
        scf.condition(%more) %n, %cnt : !llvm.ptr, i64
      } do {
      ^bb0(%n: !llvm.ptr, %cnt: i64):
        %sp = layout.load %n, @cr_node::@link : !llvm.ptr -> !llvm.ptr
        %nx = layout.load %n, @cr_node::@next : !llvm.ptr -> !llvm.ptr
        layout.store %refi, %n, @cr_node::@ref : i64, !llvm.ptr
        %lp = layout.addr %sp, @cr_slot::@list : !llvm.ptr
        %l0 = llvm.load %lp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %res:2 = scf.while (%l = %l0) : (!llvm.ptr) -> (i1, !llvm.ptr) {
          %li = llvm.ptrtoint %l : !llvm.ptr to i64
          %gone = arith.cmpi eq, %li, %inact : i64
          %ok = scf.if %gone -> (i1) {
            scf.yield %false : i1
          } else {
            layout.store %l, %n, @cr_node::@link : !llvm.ptr, !llvm.ptr
            %pair = llvm.cmpxchg %lp, %l, %n acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %w = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
            scf.yield %w : i1
          }
          %live = arith.xori %gone, %true : i1
          %lost = arith.xori %ok, %true : i1
          %again = arith.andi %live, %lost : i1
          %nl = scf.if %again -> (!llvm.ptr) {
            %c = llvm.load %lp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
            scf.yield %c : !llvm.ptr
          } else {
            scf.yield %l : !llvm.ptr
          }
          scf.condition(%again) %ok, %nl : i1, !llvm.ptr
        } do {
        ^bb0(%ok: i1, %nl: !llvm.ptr):
          scf.yield %nl : !llvm.ptr
        }
        %addi = arith.extui %res#0 : i1 to i64
        %cnt1 = arith.addi %cnt, %addi : i64
        scf.yield %nx, %cnt1 : !llvm.ptr, i64
      }
      %delta = arith.subi %ins#1, %bias : i64
      %rp = layout.addr %refs, @cr_node::@ref : !llvm.ptr
      %old = llvm.atomicrmw add %rp, %delta acq_rel : !llvm.ptr, i64
      %now = arith.addi %old, %delta : i64
      %zero = arith.cmpi eq, %now, %c0 : i64
      scf.if %zero {
        func.call @free_batch(%d, %refs) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return %walk#2 : i1
  }

  //===-- records and protection --------------------------------------------===//

  func.func @cr_acquire(%d: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %nslots = layout.constant @CR_SLOTS
    %inact = layout.constant @CR_INACTIVE
    %inp = llvm.inttoptr %inact : i64 to !llvm.ptr
    %h0 = layout.load %d, @cr_dom::@records atomic acquire : !llvm.ptr -> !llvm.ptr
    // An inactive record first.
    %found = scf.while (%r = %h0) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %r, %z : !llvm.ptr
      %claimed = scf.if %more -> (i1) {
        %ap = layout.addr %r, @cr_rec::@active : !llvm.ptr
        %a = llvm.load %ap atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %free = arith.cmpi eq, %a, %c0 : i64
        %won = scf.if %free -> (i1) {
          %pair = llvm.cmpxchg %ap, %c0, %c1 acquire monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          %w = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
          scf.yield %w : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.yield %won : i1
      } else {
        scf.yield %true : i1
      }
      %go = arith.xori %claimed, %true : i1
      scf.condition(%go) %r : !llvm.ptr
    } do {
    ^bb0(%r: !llvm.ptr):
      %nx = layout.load %r, @cr_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    %have = llvm.icmp "ne" %found, %z : !llvm.ptr
    %rec = scf.if %have -> (!llvm.ptr) {
      scf.yield %found : !llvm.ptr
    } else {
      %ng = layout.addr %d, @cr_dom::@nrecords : !llvm.ptr
      %max = layout.constant @CR_MAX_RECORDS
      %n = llvm.atomicrmw add %ng, %c1 seq_cst : !llvm.ptr, i64
      %full = arith.cmpi sge, %n, %max : i64
      %r = scf.if %full -> (!llvm.ptr) {
        %o = llvm.atomicrmw sub %ng, %c1 seq_cst : !llvm.ptr, i64
        scf.yield %z : !llvm.ptr
      } else {
        %sz = layout.size @cr_rec
        %nr = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
        %oom = llvm.icmp "eq" %nr, %z : !llvm.ptr
        scf.if %oom {
          %o = llvm.atomicrmw sub %ng, %c1 seq_cst : !llvm.ptr, i64
        } else {
          scf.for %j = %c0 to %nslots step %c1 : i64 {
            %sp = layout.addr %nr, @cr_rec::@slots[%j] : !llvm.ptr
            layout.store %inp, %sp, @cr_slot::@list : !llvm.ptr, !llvm.ptr
          }
          layout.store %c1, %nr, @cr_rec::@active : i64, !llvm.ptr
          %g = layout.addr %d, @cr_dom::@records : !llvm.ptr
          %t = arith.constant true
          %h1 = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
          %e = scf.while (%h = %h1) : (!llvm.ptr) -> !llvm.ptr {
            layout.store %h, %nr, @cr_rec::@next : !llvm.ptr, !llvm.ptr
            %pair = llvm.cmpxchg %g, %h, %nr release monotonic {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %cur = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
            %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
            %again = arith.xori %ok, %t : i1
            scf.condition(%again) %cur : !llvm.ptr
          } do {
          ^bb0(%seen: !llvm.ptr):
            scf.yield %seen : !llvm.ptr
          }
        }
        scf.yield %nr : !llvm.ptr
      }
      scf.yield %r : !llvm.ptr
    }
    // Activate the slots: no era reserved, an empty list.
    %ok = llvm.icmp "ne" %rec, %z : !llvm.ptr
    scf.if %ok {
      scf.for %j = %c0 to %nslots step %c1 : i64 {
        %sp = layout.addr %rec, @cr_rec::@slots[%j] : !llvm.ptr
        layout.store %c0, %sp, @cr_slot::@era : i64, !llvm.ptr
        %lp = layout.addr %sp, @cr_slot::@list : !llvm.ptr
        llvm.store %z, %lp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      }
    }
    return %rec : !llvm.ptr
  }

  // Slot sp leaves its reservation for era e: its list is released.
  func.func private @reserve(%d: !llvm.ptr, %sp: !llvm.ptr, %e: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    %lp = layout.addr %sp, @cr_slot::@list : !llvm.ptr
    %l = llvm.atomicrmw xchg %lp, %z acq_rel : !llvm.ptr, !llvm.ptr
    func.call @traverse(%d, %l) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %e, %sp, @cr_slot::@era atomic seq_cst : i64, !llvm.ptr
    return
  }

  func.func @cr_protect(%d: !llvm.ptr, %rec: !llvm.ptr, %slot: i64, %src: !llvm.ptr) -> !llvm.ptr {
    %true = arith.constant true
    %sp = layout.addr %rec, @cr_rec::@slots[%slot] : !llvm.ptr
    %ep = layout.addr %d, @cr_dom::@era : !llvm.ptr
    %prev0 = layout.load %sp, @cr_slot::@era : !llvm.ptr -> i64
    %r:2 = scf.while (%prev = %prev0) : (i64) -> (i64, !llvm.ptr) {
      %p = llvm.load %src atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %cur = llvm.load %ep atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %same = arith.cmpi eq, %cur, %prev : i64
      %again = arith.xori %same, %true : i1
      scf.condition(%again) %cur, %p : i64, !llvm.ptr
    } do {
    ^bb0(%cur: i64, %p: !llvm.ptr):
      func.call @reserve(%d, %sp, %cur) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %cur : i64
    }
    return %r#1 : !llvm.ptr
  }

  func.func @cr_dup(%d: !llvm.ptr, %rec: !llvm.ptr, %from: i64, %to: i64) {
    %fp = layout.addr %rec, @cr_rec::@slots[%from] : !llvm.ptr
    %tp = layout.addr %rec, @cr_rec::@slots[%to] : !llvm.ptr
    %e = layout.load %fp, @cr_slot::@era : !llvm.ptr -> i64
    %t = layout.load %tp, @cr_slot::@era : !llvm.ptr -> i64
    %diff = arith.cmpi ne, %e, %t : i64
    scf.if %diff {
      func.call @reserve(%d, %tp, %e) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @cr_release(%d: !llvm.ptr, %rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nslots = layout.constant @CR_SLOTS
    %inact = layout.constant @CR_INACTIVE
    %inp = llvm.inttoptr %inact : i64 to !llvm.ptr
    scf.for %j = %c0 to %nslots step %c1 : i64 {
      %sp = layout.addr %rec, @cr_rec::@slots[%j] : !llvm.ptr
      %lp = layout.addr %sp, @cr_slot::@list : !llvm.ptr
      %l = llvm.atomicrmw xchg %lp, %inp acq_rel : !llvm.ptr, !llvm.ptr
      func.call @traverse(%d, %l) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    layout.store %c0, %rec, @cr_rec::@active atomic release : i64, !llvm.ptr
    return
  }

  //===-- births and retirement ---------------------------------------------===//

  func.func @cr_birth(%d: !llvm.ptr, %node: !llvm.ptr, %obj: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %freq = layout.constant @CR_ERA_FREQ
    %ep = layout.addr %d, @cr_dom::@era : !llvm.ptr
    %e = llvm.load %ep atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    layout.store %e, %node, @cr_node::@birth : i64, !llvm.ptr
    layout.store %obj, %node, @cr_node::@obj : !llvm.ptr, !llvm.ptr
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %cs = func.call @cpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %b = layout.load %cs, @cr_cpu::@births : !llvm.ptr -> i64
    %b1 = arith.addi %b, %c1 : i64
    layout.store %b1, %cs, @cr_cpu::@births : i64, !llvm.ptr
    %m = arith.remui %b1, %freq : i64
    %step = arith.cmpi eq, %m, %c0 : i64
    scf.if %step {
      %o = llvm.atomicrmw add %ep, %c1 seq_cst : !llvm.ptr, i64
    }
    native.irq_restore %fl
    return
  }

  // Appends nodes[0..n) to this CPU's batch under one interrupt save, one
  // CPU lookup and one count update, then sends the batch when due.
  func.func @cr_retire(%d: !llvm.ptr, %nodes: !llvm.ptr, %n: i64, %fn: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %bmin = layout.constant @CR_BATCH_MIN
    %nslots = layout.constant @CR_SLOTS
    %rp = layout.addr %d, @cr_dom::@retired : !llvm.ptr
    %o = llvm.atomicrmw add %rp, %n monotonic : !llvm.ptr, i64
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %cs = func.call @cpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %np = llvm.getelementptr %nodes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %node = llvm.load %np : !llvm.ptr -> !llvm.ptr
      layout.store %fn, %node, @cr_node::@fn : !llvm.ptr, !llvm.ptr
      %birth = layout.load %node, @cr_node::@birth : !llvm.ptr -> i64
      %h = layout.load %cs, @cr_cpu::@head : !llvm.ptr -> !llvm.ptr
      %first = llvm.icmp "eq" %h, %z : !llvm.ptr
      scf.if %first {
        layout.store %node, %cs, @cr_cpu::@refs : !llvm.ptr, !llvm.ptr
      }
      layout.store %h, %node, @cr_node::@next : !llvm.ptr, !llvm.ptr
      layout.store %node, %cs, @cr_cpu::@head : !llvm.ptr, !llvm.ptr
      %mb = layout.load %cs, @cr_cpu::@min_birth : !llvm.ptr -> i64
      %mb1 = arith.minui %mb, %birth : i64
      layout.store %mb1, %cs, @cr_cpu::@min_birth : i64, !llvm.ptr
    }
    %cnt = layout.load %cs, @cr_cpu::@count : !llvm.ptr -> i64
    %cnt1 = arith.addi %cnt, %n : i64
    layout.store %cnt1, %cs, @cr_cpu::@count : i64, !llvm.ptr
    %nr = layout.load %d, @cr_dom::@nrecords atomic monotonic : !llvm.ptr -> i64
    %slots = arith.muli %nr, %nslots : i64
    %need0 = arith.addi %slots, %c1 : i64
    %need = arith.maxui %need0, %bmin : i64
    %due = arith.cmpi uge, %cnt1, %need : i64
    scf.if %due {
      %sent = func.call @try_retire(%d, %cs) : (!llvm.ptr, !llvm.ptr) -> i1
    }
    native.irq_restore %fl
    return
  }

  func.func @cr_flush(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %cs = func.call @cpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %h = layout.load %cs, @cr_cpu::@head : !llvm.ptr -> !llvm.ptr
    %some = llvm.icmp "ne" %h, %z : !llvm.ptr
    %r = scf.if %some -> (i64) {
      %sent = func.call @try_retire(%d, %cs) : (!llvm.ptr, !llvm.ptr) -> i1
      %s = arith.extui %sent : i1 to i64
      scf.yield %s : i64
    } else {
      scf.yield %c0 : i64
    }
    native.irq_restore %fl
    return %r : i64
  }

  func.func @cr_stat(%d: !llvm.ptr, %k: i64) -> i64 {
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = layout.load %d, @cr_dom::@retired atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 1 {
      %v = layout.load %d, @cr_dom::@freed atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = layout.load %d, @cr_dom::@era atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    default {
      %v = layout.load %d, @cr_dom::@nrecords atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
}
