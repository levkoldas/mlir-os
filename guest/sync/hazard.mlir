// Hazard pointers (spec 6.3, 39.2-39.4): reclamation that stays bounded
// when a reader stalls (M. M. Michael, "Hazard Pointers: Safe Memory
// Reclamation for Lock-Free Objects", IEEE TPDS 15(6), 2004).
//
// QSBR RCU (sync/rcu.mlir) frees nothing while any CPU is inside a read
// section, so one reader the host descheduled (or a long one) holds back
// every retired object.  Here a reader announces each pointer it uses in
// a hazard slot of a record it owns; reclamation frees every retired
// object no slot names, so a stalled reader retains only the objects it
// protects.  Records belong to tasks, not CPUs: a task may be preempted
// or migrate while it holds one (spec 39.4).
//
// Protocol.  hp_protect(rec, slot, src) loads *src, publishes the value
// in the slot (seq_cst) and re-reads *src until both agree: once it
// returns p, p was still reachable from src after the hazard was visible,
// so a remover that unlinks p afterwards and then retires it will see the
// hazard in its scan (the scan's loads are seq_cst too).  Records live on a
// lock-free list and are never freed; hp_acquire reuses an inactive one
// (CAS on @active) or pushes a new one, at most HP_MAX_RECORDS.
//
// Retire lists are per CPU (@hp_list, pushed with interrupts disabled):
// hp_retire(obj, node, fn) links the @hp_node embedded in obj; once the
// CPU's list holds 2 * HP_SLOTS * records + HP_SCAN_MIN objects it is
// scanned: the hazards of all records are collected into a hash set on
// the stack (open addressing, a power-of-two table of at least twice the
// records' hazards: at most 1024 words for HP_SLOTS * HP_MAX_RECORDS =
// 512) and every retired object absent from it is released with fn(obj).
// At most H = HP_SLOTS * records objects survive a scan, so a scan frees
// at least half the list and reclamation costs O(1) expected amortized
// per object (Michael's bound with hashing: O(H + R) per scan of R
// retired objects); memory retained by stalled readers is at most H
// objects plus each CPU's threshold.  A free function may itself retire
// (it runs inside the scan): the scan detaches the list first and puts
// the objects it keeps back in front of anything retired meanwhile.
// Idle CPUs scan their list before halting (sched/idle.mlir), so
// reclamation work stays off busy CPUs; a heap drain (heap_drain_all,
// mm/heap.mlir) has every CPU scan its list from its timer interrupt.
// fn always runs with interrupts disabled.
//
// Callers write the `sync` ops (spec 39.4, compiler/lib/Conversion/
// LowerSync.cpp): sync.acquire / protect / clear / release / retire hazard
// lower to these calls, after ring0-lower-sync removed the protections
// whose source cannot hold a retirable object.
//
//   hp_acquire() -> rec | null    null: HP_MAX_RECORDS records in use
//   hp_protect(rec, slot, src) -> ptr      hp_clear(rec, slot)
//   hp_release(rec)               clears its slots, returns it for reuse
//   hp_retire(obj, node, fn)      node: obj's @hp_node; fn(obj) frees it
//   hp_reclaim() -> freed         scan this CPU's list now
module {
  llvm.mlir.global internal @records(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @nrecords(0 : i64) {alignment = 8 : i64} : i64
  // @hp_list per CPU.
  llvm.mlir.global internal @lists(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @cpu_id() -> i64

  func.func private @list_of(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @lists : !llvm.ptr
    %sz = layout.size @hp_list
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @head() -> !llvm.ptr {
    %g = llvm.mlir.addressof @records : !llvm.ptr
    %h = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %h : !llvm.ptr
  }

  func.func @hp_acquire() -> !llvm.ptr {
    %true_a = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %h0 = func.call @head() : () -> !llvm.ptr
    // An inactive record first.
    %found = scf.while (%r = %h0) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %r, %z : !llvm.ptr
      %claimed = scf.if %more -> (i1) {
        %ap = layout.addr %r, @hp_rec::@active : !llvm.ptr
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
        %t = arith.constant true
        scf.yield %t : i1
      }
      %go = arith.xori %claimed, %true_a : i1
      scf.condition(%go) %r : !llvm.ptr
    } do {
    ^bb0(%r: !llvm.ptr):
      %nx = layout.load %r, @hp_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    %have = llvm.icmp "ne" %found, %z : !llvm.ptr
    %res = scf.if %have -> (!llvm.ptr) {
      scf.yield %found : !llvm.ptr
    } else {
      %ng = llvm.mlir.addressof @nrecords : !llvm.ptr
      %max = layout.constant @HP_MAX_RECORDS
      %n = llvm.atomicrmw add %ng, %c1 seq_cst : !llvm.ptr, i64
      %full = arith.cmpi sge, %n, %max : i64
      %r = scf.if %full -> (!llvm.ptr) {
        %o = llvm.atomicrmw sub %ng, %c1 seq_cst : !llvm.ptr, i64
        scf.yield %z : !llvm.ptr
      } else {
        %sz = layout.size @hp_rec
        %rec = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
        %oom = llvm.icmp "eq" %rec, %z : !llvm.ptr
        scf.if %oom {
          %o = llvm.atomicrmw sub %ng, %c1 seq_cst : !llvm.ptr, i64
        } else {
          layout.store %c1, %rec, @hp_rec::@active : i64, !llvm.ptr
          %g = llvm.mlir.addressof @records : !llvm.ptr
          %t = arith.constant true
          %h1 = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
          %e = scf.while (%h = %h1) : (!llvm.ptr) -> !llvm.ptr {
            layout.store %h, %rec, @hp_rec::@next : !llvm.ptr, !llvm.ptr
            %pair = llvm.cmpxchg %g, %h, %rec release monotonic {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %cur = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
            %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
            %again = arith.xori %ok, %t : i1
            scf.condition(%again) %cur : !llvm.ptr
          } do {
          ^bb0(%seen: !llvm.ptr):
            scf.yield %seen : !llvm.ptr
          }
        }
        scf.yield %rec : !llvm.ptr
      }
      scf.yield %r : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  func.func @hp_protect(%rec: !llvm.ptr, %slot: i64, %src: !llvm.ptr) -> !llvm.ptr {
    %sp = layout.addr %rec, @hp_rec::@slots[%slot] : !llvm.ptr
    %p0 = llvm.load %src atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %p = scf.while (%p = %p0) : (!llvm.ptr) -> !llvm.ptr {
      llvm.store %p, %sp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %q = llvm.load %src atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %moved = llvm.icmp "ne" %p, %q : !llvm.ptr
      scf.condition(%moved) %q : !llvm.ptr
    } do {
    ^bb0(%q: !llvm.ptr):
      scf.yield %q : !llvm.ptr
    }
    return %p : !llvm.ptr
  }

  func.func @hp_clear(%rec: !llvm.ptr, %slot: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    %sp = layout.addr %rec, @hp_rec::@slots[%slot] : !llvm.ptr
    llvm.store %z, %sp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @hp_release(%rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @HP_SLOTS
    scf.for %i = %c0 to %n step %c1 : i64 {
      func.call @hp_clear(%rec, %i) : (!llvm.ptr, i64) -> ()
    }
    layout.store %c0, %rec, @hp_rec::@active atomic release : i64, !llvm.ptr
    return
  }

  // Hazard set of a scan: open addressing with linear probing over a
  // power-of-two table of words, 0 empty (Michael 2004 §3 suggests a hash
  // table for O(1) expected lookups), slot by Fibonacci hashing (Knuth
  // TAOCP 6.4) on the top `bits` bits.
  func.func private @hset_slot(%p: i64, %bits: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %phi = arith.constant -7046029254386353131 : i64
    %h = arith.muli %p, %phi : i64
    %sh = arith.subi %c64, %bits : i64
    %i = arith.shrui %h, %sh : i64
    return %i : i64
  }

  // Inserts p != 0 (a duplicate is kept once).
  func.func private @hset_add(%t: !llvm.ptr, %mask: i64, %bits: i64, %p: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %i0 = func.call @hset_slot(%p, %bits) : (i64, i64) -> i64
    %e = scf.while (%i = %i0) : (i64) -> i64 {
      %sp = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %sp : !llvm.ptr -> i64
      %empty = arith.cmpi eq, %v, %c0 : i64
      %same = arith.cmpi eq, %v, %p : i64
      scf.if %empty {
        llvm.store %p, %sp : i64, !llvm.ptr
      }
      %stop = arith.ori %empty, %same : i1
      %true = arith.constant true
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      %im = arith.andi %i1, %mask : i64
      scf.yield %im : i64
    }
    return
  }

  // True when p is in the set.
  func.func private @hset_has(%t: !llvm.ptr, %mask: i64, %bits: i64, %p: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %i0 = func.call @hset_slot(%p, %bits) : (i64, i64) -> i64
    %r:2 = scf.while (%i = %i0) : (i64) -> (i64, i1) {
      %sp = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %sp : !llvm.ptr -> i64
      %empty = arith.cmpi eq, %v, %c0 : i64
      %same = arith.cmpi eq, %v, %p : i64
      %stop = arith.ori %empty, %same : i1
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %i, %same : i64, i1
    } do {
    ^bb0(%i: i64, %s: i1):
      %i1 = arith.addi %i, %c1 : i64
      %im = arith.andi %i1, %mask : i64
      scf.yield %im : i64
    }
    return %r#1 : i1
  }

  // Scans list `l` (interrupts disabled): frees every retired object no
  // hazard names; returns how many.  The list is detached first and the
  // objects it keeps go back in front of whatever the free functions
  // retired meanwhile (a free function may retire: it runs here, on this
  // CPU, and pushes onto the detached head).
  func.func private @scan(%l: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %slots = layout.constant @HP_SLOTS
    llvm.fence seq_cst
    %h0 = func.call @head() : () -> !llvm.ptr
    // Every record reachable from h0 was counted before it was pushed, so
    // a table of at least twice the hazards they hold, a power of two of
    // at least 16 words, keeps the load factor at or below 1/2.
    %ng = llvm.mlir.addressof @nrecords : !llvm.ptr
    %nr = llvm.load %ng atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %nh = arith.muli %nr, %slots : i64
    %twice = arith.shli %nh, %c1 : i64
    %c16 = arith.constant 16 : i64
    %want = arith.maxui %twice, %c16 : i64
    %w1 = arith.subi %want, %c1 : i64
    %lz = math.ctlz %w1 : i64
    %bits = arith.subi %c64, %lz : i64
    %tsize = arith.shli %c1, %bits : i64
    %mask = arith.subi %tsize, %c1 : i64
    %tbl = llvm.alloca %tsize x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c8 = arith.constant 8 : i64
    %tbytes = arith.muli %tsize, %c8 : i64
    %zb = arith.constant 0 : i8
    "llvm.intr.memset"(%tbl, %zb, %tbytes) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %e = scf.while (%r = %h0) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %r, %z : !llvm.ptr
      scf.condition(%more) %r : !llvm.ptr
    } do {
    ^bb0(%r: !llvm.ptr):
      scf.for %s = %c0 to %slots step %c1 : i64 {
        %sp = layout.addr %r, @hp_rec::@slots[%s] : !llvm.ptr
        %v = llvm.load %sp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %vi = llvm.ptrtoint %v : !llvm.ptr to i64
        %set = arith.cmpi ne, %vi, %c0 : i64
        scf.if %set {
          func.call @hset_add(%tbl, %mask, %bits, %vi) : (!llvm.ptr, i64, i64, i64) -> ()
        }
      }
      %nx = layout.load %r, @hp_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    // Walk the detached list: free the unprotected, keep the rest (kept
    // list built by prepending; its first node is its tail).
    %hp = layout.addr %l, @hp_list::@head : !llvm.ptr
    %list = llvm.load %hp : !llvm.ptr -> !llvm.ptr
    llvm.store %z, %hp : !llvm.ptr, !llvm.ptr
    %out:4 = scf.while (%x = %list, %kept = %z, %tail = %z, %freed = %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) {
      %more = llvm.icmp "ne" %x, %z : !llvm.ptr
      scf.condition(%more) %x, %kept, %tail, %freed : !llvm.ptr, !llvm.ptr, !llvm.ptr, i64
    } do {
    ^bb0(%x: !llvm.ptr, %kept: !llvm.ptr, %tail: !llvm.ptr, %freed: i64):
      %nx = layout.load %x, @hp_node::@next : !llvm.ptr -> !llvm.ptr
      %obj = layout.load %x, @hp_node::@obj : !llvm.ptr -> !llvm.ptr
      %oi = llvm.ptrtoint %obj : !llvm.ptr to i64
      %held = func.call @hset_has(%tbl, %mask, %bits, %oi) : (!llvm.ptr, i64, i64, i64) -> i1
      %r:3 = scf.if %held -> (!llvm.ptr, !llvm.ptr, i64) {
        layout.store %kept, %x, @hp_node::@next : !llvm.ptr, !llvm.ptr
        %first = llvm.icmp "eq" %kept, %z : !llvm.ptr
        %nt = arith.select %first, %x, %tail : !llvm.ptr
        scf.yield %x, %nt, %freed : !llvm.ptr, !llvm.ptr, i64
      } else {
        %fn = layout.load %x, @hp_node::@fn : !llvm.ptr -> !llvm.ptr
        llvm.call %fn(%obj) : !llvm.ptr, (!llvm.ptr) -> ()
        %f1 = arith.addi %freed, %c1 : i64
        scf.yield %kept, %tail, %f1 : !llvm.ptr, !llvm.ptr, i64
      }
      scf.yield %nx, %r#0, %r#1, %r#2 : !llvm.ptr, !llvm.ptr, !llvm.ptr, i64
    }
    %anykept = llvm.icmp "ne" %out#1, %z : !llvm.ptr
    scf.if %anykept {
      %cur = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      layout.store %cur, %out#2, @hp_node::@next : !llvm.ptr, !llvm.ptr
      llvm.store %out#1, %hp : !llvm.ptr, !llvm.ptr
    }
    // The count includes what the free functions retired meanwhile.
    %cnt = layout.load %l, @hp_list::@count : !llvm.ptr -> i64
    %left = arith.subi %cnt, %out#3 : i64
    layout.store %left, %l, @hp_list::@count : i64, !llvm.ptr
    return %out#3 : i64
  }

  func.func @hp_retire(%obj: !llvm.ptr, %node: !llvm.ptr, %fn: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    layout.store %obj, %node, @hp_node::@obj : !llvm.ptr, !llvm.ptr
    layout.store %fn, %node, @hp_node::@fn : !llvm.ptr, !llvm.ptr
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %l = func.call @list_of(%cpu) : (i64) -> !llvm.ptr
    %h = layout.load %l, @hp_list::@head : !llvm.ptr -> !llvm.ptr
    layout.store %h, %node, @hp_node::@next : !llvm.ptr, !llvm.ptr
    layout.store %node, %l, @hp_list::@head : !llvm.ptr, !llvm.ptr
    %n = layout.load %l, @hp_list::@count : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %l, @hp_list::@count : i64, !llvm.ptr
    %ng = llvm.mlir.addressof @nrecords : !llvm.ptr
    %nr = llvm.load %ng atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %slots = layout.constant @HP_SLOTS
    %h0 = arith.muli %nr, %slots : i64
    %h2 = arith.muli %h0, %c2 : i64
    %min = layout.constant @HP_SCAN_MIN
    %th = arith.addi %h2, %min : i64
    %due = arith.cmpi sge, %n1, %th : i64
    scf.if %due {
      %f = func.call @scan(%l) : (!llvm.ptr) -> i64
    }
    native.irq_restore %fl
    return
  }

  // Scans this CPU's retire list now (the idle loop before halting).
  func.func @hp_reclaim() -> i64 {
    %c0 = arith.constant 0 : i64
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %l = func.call @list_of(%cpu) : (i64) -> !llvm.ptr
    %n = layout.load %l, @hp_list::@count : !llvm.ptr -> i64
    %some = arith.cmpi ne, %n, %c0 : i64
    %r = scf.if %some -> (i64) {
      %f = func.call @scan(%l) : (!llvm.ptr) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    native.irq_restore %fl
    return %r : i64
  }
}
