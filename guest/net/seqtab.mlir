// Read-optimised key/value tables for the per-packet lookups of the
// network stack (spec §10.4): the ARP cache (net/arp.mlir), the IPv6
// neighbor cache (net/ip6.mlir) and the path-MTU estimates
// (net/route.mlir).  Every transmitted packet looks up its next hop's MAC
// address and its destination's path MTU on whatever CPU sends it, while
// entries change only when ARP / ND / ICMP messages arrive; a lock (or an
// LRU list update) on the read side would serialise all transmitting
// CPUs on one cache line.
//
// Design: a fixed power-of-two array of slots, open addressing with a
// probe window of SEQTAB_PROBE slots from the key's Fibonacci-hash home
// (Knuth, TAOCP vol. 3 §6.4, multiplicative hashing), and one sequence
// counter per slot (Lameter's seqlock, with the fences of Boehm, "Can
// seqlocks get along with programming language memory models?", MSPC
// 2012; the per-entry form of Linux's neighbour `ha_lock` read sections).
// A reader loads a slot's counter (acquire; it waits out an odd one),
// then key and value words (atomic monotonic), then an acquire fence and
// the counter again: a change means a writer overlapped, and it rereads
// that slot.  Readers write nothing shared, take no lock and do not mask
// interrupts, so lookups scale with the number of CPUs.  Writers
// serialise on the table's lock (interrupts masked) and change one slot
// between two counter increments.  An empty table (@live = 0) answers
// with one load.
//
// Replacement: a key goes to its own slot in the window, else a free one,
// else the one with the lowest caller-supplied stamp (ARP and the path
// MTU use the expiry time, the neighbor cache the last confirmation): an
// approximate LRU as in Linux's neighbour garbage collection, which ages
// entries by their `confirmed` / `updated` times instead of keeping an
// exact recency list (an exact list would make every read a write).
// Tables are sized at twice the entries they are expected to hold, so a
// full window is rare.
//
//   seqtab_create(slots, vwords) -> t | null   slots a power of two >= 8
//   seqtab_get(t, key, out) -> i1     key present: its vwords value words
//                                      copied to out
//   seqtab_put(t, key, val, stamp, create) -> 1 inserted | 0 replaced |
//       -1 absent (create false: only an existing entry is updated, the
//       RFC 826 merge rule)
//   seqtab_del(t, key) -> i1
//   seqtab_clear(t)
// Measured (test_seqtab, 4 vCPUs pinned and SCHED_RR): 29 ns per lookup
// on one CPU, 33 ns per lookup with 4 CPUs looking up at once.
// Costs: get O(SEQTAB_PROBE * vwords) loads, no stores; put / del
// O(SEQTAB_PROBE + vwords) under the lock; clear O(slots).  Space: 64 +
// slots * (32 + 8 * vwords) bytes.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)

  func.func private @stride(%t: !llvm.ptr) -> i64 {
    %c8 = arith.constant 8 : i64
    %vw = layout.load %t, @seqtab::@vwords : !llvm.ptr -> i64
    %ss = layout.size @seqtab_slot
    %vb = arith.muli %vw, %c8 : i64
    %s = arith.addi %ss, %vb : i64
    return %s : i64
  }

  // Fibonacci hashing: the high bits of key * 2^64 / phi, folded down.
  func.func private @home(%key: i64) -> i64 {
    %phi = arith.constant -7046029254386353131 : i64
    %c32 = arith.constant 32 : i64
    %h = arith.muli %key, %phi : i64
    %hi = arith.shrui %h, %c32 : i64
    %x = arith.xori %h, %hi : i64
    // Non-negative, so h + j (j < SEQTAB_PROBE) stays a non-negative slot
    // number (slot numbers < 0 mean "none" in find / put).
    %c1 = arith.constant 1 : i64
    %r = arith.shrui %x, %c1 : i64
    return %r : i64
  }

  func.func private @slotp(%t: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %m = layout.load %t, @seqtab::@mask : !llvm.ptr -> i64
    %j = arith.andi %i, %m : i64
    %st = func.call @stride(%t) : (!llvm.ptr) -> i64
    %hs = layout.size @seqtab
    %o0 = arith.muli %j, %st : i64
    %o = arith.addi %hs, %o0 : i64
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @vals(%s: !llvm.ptr) -> !llvm.ptr {
    %ss = layout.size @seqtab_slot
    %p = llvm.getelementptr %s[%ss] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @seqtab_create(%n: i64, %vw: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ss = layout.size @seqtab_slot
    %hs = layout.size @seqtab
    %vb = arith.muli %vw, %c8 : i64
    %st = arith.addi %ss, %vb : i64
    %sb = arith.muli %n, %st : i64
    %all = arith.addi %hs, %sb : i64
    %t = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %got {
      %m = arith.subi %n, %c1 : i64
      layout.store %m, %t, @seqtab::@mask : i64, !llvm.ptr
      layout.store %vw, %t, @seqtab::@vwords : i64, !llvm.ptr
    }
    return %t : !llvm.ptr
  }

  // One read section on slot s: true when it holds key (value copied to
  // out).  Retried while a writer overlaps it.
  func.func private @read_slot(%s: !llvm.ptr, %key: i64, %vw: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %v = func.call @vals(%s) : (!llvm.ptr) -> !llvm.ptr
    %sq = layout.addr %s, @seqtab_slot::@seq : !llvm.ptr
    %hit = scf.while : () -> i1 {
      %s0 = scf.while : () -> i64 {
        %x = llvm.load %sq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %o = arith.andi %x, %c1 : i64
        %odd = arith.cmpi ne, %o, %c0 : i64
        scf.condition(%odd) %x : i64
      } do {
      ^bb0(%u: i64):
        native.pause
        scf.yield
      }
      %used = layout.load %s, @seqtab_slot::@used atomic monotonic : !llvm.ptr -> i64
      %k = layout.load %s, @seqtab_slot::@key atomic monotonic : !llvm.ptr -> i64
      %u1 = arith.cmpi ne, %used, %c0 : i64
      %ke = arith.cmpi eq, %k, %key : i64
      %m = arith.andi %u1, %ke : i1
      scf.if %m {
        scf.for %i = %c0 to %vw step %c1 : i64 {
          %src = llvm.getelementptr %v[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %w = llvm.load %src atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          %dst = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %w, %dst {alignment = 8 : i64} : i64, !llvm.ptr
        }
      }
      llvm.fence acquire
      %s1 = llvm.load %sq atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %moved = arith.cmpi ne, %s1, %s0 : i64
      scf.condition(%moved) %m : i1
    } do {
    ^bb0(%u: i1):
      scf.yield
    }
    return %hit : i1
  }

  func.func @seqtab_get(%t: !llvm.ptr, %key: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %w = layout.constant @SEQTAB_PROBE
    %live = layout.load %t, @seqtab::@live atomic monotonic : !llvm.ptr -> i64
    %any = arith.cmpi ne, %live, %c0 : i64
    %r = scf.if %any -> (i1) {
      %vw = layout.load %t, @seqtab::@vwords : !llvm.ptr -> i64
      %h = func.call @home(%key) : (i64) -> i64
      %f = scf.for %j = %c0 to %w step %c1 iter_args(%found = %false) -> (i1) : i64 {
        %n = scf.if %found -> (i1) {
          scf.yield %found : i1
        } else {
          %i = arith.addi %h, %j : i64
          %s = func.call @slotp(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %x = func.call @read_slot(%s, %key, %vw, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
          scf.yield %x : i1
        }
        scf.yield %n : i1
      }
      scf.yield %f : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  func.func private @write_begin(%s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %sq = layout.addr %s, @seqtab_slot::@seq : !llvm.ptr
    %x = llvm.load %sq atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %n = arith.addi %x, %c1 : i64
    llvm.store %n, %sq atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.fence release
    return
  }

  func.func private @write_end(%s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %sq = layout.addr %s, @seqtab_slot::@seq : !llvm.ptr
    %x = llvm.load %sq atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %n = arith.addi %x, %c1 : i64
    llvm.store %n, %sq atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @live_add(%t: !llvm.ptr, %d: i64) {
    %l = layout.load %t, @seqtab::@live : !llvm.ptr -> i64
    %n = arith.addi %l, %d : i64
    layout.store %n, %t, @seqtab::@live atomic monotonic : i64, !llvm.ptr
    return
  }

  // Slot of key in its window, -1 when absent.  Under the lock.
  func.func private @find(%t: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %w = layout.constant @SEQTAB_PROBE
    %h = func.call @home(%key) : (i64) -> i64
    %r = scf.for %j = %c0 to %w step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %i = arith.addi %h, %j : i64
      %s = func.call @slotp(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %used = layout.load %s, @seqtab_slot::@used : !llvm.ptr -> i64
      %k = layout.load %s, @seqtab_slot::@key : !llvm.ptr -> i64
      %u1 = arith.cmpi ne, %used, %c0 : i64
      %ke = arith.cmpi eq, %k, %key : i64
      %m = arith.andi %u1, %ke : i1
      %none = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %m, %none : i1
      %n = arith.select %take, %i, %f : i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func @seqtab_put(%t: !llvm.ptr, %key: i64, %val: !llvm.ptr, %stamp: i64, %create: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %w = layout.constant @SEQTAB_PROBE
    %lk = layout.addr %t, @seqtab::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %own = func.call @find(%t, %key) : (!llvm.ptr, i64) -> i64
    %h = func.call @home(%key) : (i64) -> i64
    // First free slot of the window, and the lowest-stamped used one.
    %pick:3 = scf.for %j = %c0 to %w step %c1 iter_args(%fr = %m1, %old = %h, %os = %m1) -> (i64, i64, i64) : i64 {
      %i = arith.addi %h, %j : i64
      %s = func.call @slotp(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %used = layout.load %s, @seqtab_slot::@used : !llvm.ptr -> i64
      %st = layout.load %s, @seqtab_slot::@stamp : !llvm.ptr -> i64
      %free = arith.cmpi eq, %used, %c0 : i64
      %nfr = arith.cmpi slt, %fr, %c0 : i64
      %tfr = arith.andi %free, %nfr : i1
      %fr1 = arith.select %tfr, %i, %fr : i64
      %first = arith.cmpi eq, %j, %c0 : i64
      %lower = arith.cmpi slt, %st, %os : i64
      %better = arith.ori %first, %lower : i1
      %old1 = arith.select %better, %i, %old : i64
      %os1 = arith.select %better, %st, %os : i64
      scf.yield %fr1, %old1, %os1 : i64, i64, i64
    }
    %hown = arith.cmpi sge, %own, %c0 : i64
    %hfr = arith.cmpi sge, %pick#0, %c0 : i64
    %ins = arith.select %hfr, %pick#0, %pick#1 : i64
    %ins1 = arith.select %create, %ins, %m1 : i64
    %target = arith.select %hown, %own, %ins1 : i64
    %go = arith.cmpi sge, %target, %c0 : i64
    scf.if %go {
      %s = func.call @slotp(%t, %target) : (!llvm.ptr, i64) -> !llvm.ptr
      %was = layout.load %s, @seqtab_slot::@used : !llvm.ptr -> i64
      %vw = layout.load %t, @seqtab::@vwords : !llvm.ptr -> i64
      %v = func.call @vals(%s) : (!llvm.ptr) -> !llvm.ptr
      func.call @write_begin(%s) : (!llvm.ptr) -> ()
      layout.store %c1, %s, @seqtab_slot::@used atomic monotonic : i64, !llvm.ptr
      layout.store %key, %s, @seqtab_slot::@key atomic monotonic : i64, !llvm.ptr
      layout.store %stamp, %s, @seqtab_slot::@stamp atomic monotonic : i64, !llvm.ptr
      scf.for %i = %c0 to %vw step %c1 : i64 {
        %src = llvm.getelementptr %val[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %src {alignment = 8 : i64} : !llvm.ptr -> i64
        %dst = llvm.getelementptr %v[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %x, %dst atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      func.call @write_end(%s) : (!llvm.ptr) -> ()
      %new = arith.cmpi eq, %was, %c0 : i64
      scf.if %new {
        func.call @live_add(%t, %c1) : (!llvm.ptr, i64) -> ()
      }
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %r0 = arith.select %go, %c1, %m1 : i64
    %r = arith.select %hown, %c0, %r0 : i64
    return %r : i64
  }

  // Empties slot s.  Under the lock, s used.
  func.func private @drop(%t: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    func.call @write_begin(%s) : (!llvm.ptr) -> ()
    layout.store %c0, %s, @seqtab_slot::@used atomic monotonic : i64, !llvm.ptr
    func.call @write_end(%s) : (!llvm.ptr) -> ()
    func.call @live_add(%t, %m1) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @seqtab_del(%t: !llvm.ptr, %key: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %lk = layout.addr %t, @seqtab::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %i = func.call @find(%t, %key) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi sge, %i, %c0 : i64
    scf.if %has {
      %s = func.call @slotp(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @drop(%t, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %has : i1
  }

  func.func @seqtab_clear(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lk = layout.addr %t, @seqtab::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %m = layout.load %t, @seqtab::@mask : !llvm.ptr -> i64
    %n = arith.addi %m, %c1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = func.call @slotp(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %used = layout.load %s, @seqtab_slot::@used : !llvm.ptr -> i64
      %u = arith.cmpi ne, %used, %c0 : i64
      scf.if %u {
        func.call @drop(%t, %s) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }
}
