// SCQ, the Scalable Circular Queue (R. Nikolaev, "A Scalable, Portable, and
// Memory-Efficient Lock-Free FIFO Queue", DISC 2019, Figure 8): a bounded
// lock-free MPMC FIFO of indices 0 .. n - 1 (n = 1 << order) in a ring of
// 2n 64-bit entries.  Enqueue and dequeue each take a ticket with one
// fetch-and-add on the tail or head counter and settle their entry with
// one CAS or one atomic AND, so contending producers and consumers do not
// serialise on a lock or retry a CAS on a shared counter (the scalability
// argument of LCRQ, without its CAS2 and its per-ring memory).  A
// dequeuer that finds its entry empty marks it so a late enqueuer of that
// cycle skips it (the entry's cycle advances, or it becomes "unsafe"),
// and the threshold counter (3n - 1 after every enqueue, decremented by
// each failing dequeue) bounds how long dequeuers keep probing an empty
// queue, which makes the whole algorithm lock-free (livelock-free) and
// keeps Head from running arbitrarily far ahead of Tail.  The queue never
// overflows as long as at most n distinct indices circulate, which is how
// it is used: as the free list of a pool of n objects.
//
// Entry encoding (so all-zero memory is an empty queue and needs no
// initialisation): with R = 2n, bits [0, order + 1) hold index ^ (R - 1)
// (0 is the paper's empty index, ⊥ = R - 1), bit order + 1 is set when the
// entry is unsafe (the paper's IsSafe inverted) and the bits above hold
// cycle + 1 (so a zero entry has cycle -1, older than every ticket's cycle
// >= 0); ticket counters start at 0 and the threshold is stored plus one
// (0 = the paper's -1, empty).  Consuming an entry clears its index bits
// with an atomic AND (the paper's atomic OR of ⊥).  Consecutive tickets
// map to entries on different cache lines (Cache_Remap: the 3 low bits of
// the position become the high bits).
//
// Production caller: the virtio-net packet buffer pool (net/netdrv.mlir),
// allocated and freed on every CPU and in completion interrupts.
//
// API (q: a zeroed @scq header followed by 2 << order zeroed 8-byte
// entries; order >= 2):
//   scq_enqueue(q, order, index)        index < 1 << order
//   scq_dequeue(q, order) -> index | -1 (empty)
// Both are lock-free and safe from interrupt context.
//
// Complexity: O(1) amortised per operation (one fetch-and-add, one
// CAS/AND, plus retries bounded by contention); a dequeue on an empty
// queue returns after O(1) once the threshold is exhausted.  Space
// 16n + 192 bytes.
module {
  // Entry address of ticket position j (Cache_Remap).
  func.func private @slot(%q: !llvm.ptr, %order: i64, %t: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %o1 = arith.addi %order, %c1 : i64
    %r = arith.shli %c1, %o1 : i64
    %im = arith.subi %r, %c1 : i64
    %j = arith.andi %t, %im : i64
    %lo = arith.andi %j, %c7 : i64
    %sh = arith.subi %o1, %c3 : i64
    %hi = arith.shli %lo, %sh : i64
    %rest = arith.shrui %j, %c3 : i64
    %k = arith.ori %hi, %rest : i64
    %hs = layout.size @scq
    %ring = llvm.getelementptr %q[%hs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p = llvm.getelementptr %ring[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func @scq_enqueue(%q: !llvm.ptr, %order: i64, %idx: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %o1 = arith.addi %order, %c1 : i64
    %cs = arith.addi %order, %c2 : i64
    %r = arith.shli %c1, %o1 : i64
    %im = arith.subi %r, %c1 : i64
    %sb = arith.shli %c1, %o1 : i64
    %n = arith.shli %c1, %order : i64
    %n3 = arith.muli %n, %c3 : i64
    %enc = arith.xori %idx, %im : i64
    %tp = layout.addr %q, @scq::@tail : !llvm.ptr
    %hp = layout.addr %q, @scq::@head : !llvm.ptr
    scf.while : () -> () {
      %t = llvm.atomicrmw add %tp, %c1 seq_cst : !llvm.ptr, i64
      %ct = arith.shrui %t, %o1 : i64
      %ep = func.call @slot(%q, %order, %t) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %e0 = llvm.load %ep atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      // status: 0 retry the CAS with a fresh entry, 1 stored, 2 next ticket
      %res:2 = scf.while (%e = %e0, %st = %c0) : (i64, i64) -> (i64, i64) {
        %again = arith.cmpi eq, %st, %c0 : i64
        scf.condition(%again) %e, %st : i64, i64
      } do {
      ^bb0(%e: i64, %st: i64):
        %ce = arith.shrui %e, %cs : i64
        %s = arith.andi %e, %im : i64
        %older = arith.cmpi ule, %ce, %ct : i64
        %empty = arith.cmpi eq, %s, %c0 : i64
        %u = arith.andi %e, %sb : i64
        %safe = arith.cmpi eq, %u, %c0 : i64
        %cand = arith.andi %older, %empty : i1
        %out:2 = scf.if %cand -> (i64, i64) {
          %ok = scf.if %safe -> (i1) {
            %true = arith.constant true
            scf.yield %true : i1
          } else {
            %h = llvm.load %hp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
            %le = arith.cmpi ule, %h, %t : i64
            scf.yield %le : i1
          }
          %o2:2 = scf.if %ok -> (i64, i64) {
            %ct1 = arith.addi %ct, %c1 : i64
            %cy = arith.shli %ct1, %cs : i64
            %new = arith.ori %cy, %enc : i64
            %x = llvm.cmpxchg %ep, %e, %new seq_cst seq_cst : !llvm.ptr, i64
            %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
            %cur = llvm.extractvalue %x[0] : !llvm.struct<(i64, i1)>
            %ns = arith.select %won, %c1, %c0 : i64
            scf.yield %cur, %ns : i64, i64
          } else {
            scf.yield %e, %c2 : i64, i64
          }
          scf.yield %o2#0, %o2#1 : i64, i64
        } else {
          scf.yield %e, %c2 : i64, i64
        }
        scf.yield %out#0, %out#1 : i64, i64
      }
      %stored = arith.cmpi eq, %res#1, %c1 : i64
      %more = arith.cmpi ne, %res#1, %c1 : i64
      scf.if %stored {
        %th = layout.load %q, @scq::@threshold atomic seq_cst : !llvm.ptr -> i64
        %reset = arith.cmpi ne, %th, %n3 : i64
        scf.if %reset {
          layout.store %n3, %q, @scq::@threshold atomic seq_cst : i64, !llvm.ptr
        }
      }
      scf.condition(%more)
    } do {
      scf.yield
    }
    return
  }

  // Moves Tail up to Head after dequeuers overtook it (Figure 8 catchup).
  func.func private @catchup(%q: !llvm.ptr, %tail0: i64, %head0: i64) {
    %tp = layout.addr %q, @scq::@tail : !llvm.ptr
    %hp = layout.addr %q, @scq::@head : !llvm.ptr
    scf.while (%t = %tail0, %h = %head0) : (i64, i64) -> (i64, i64) {
      %x = llvm.cmpxchg %tp, %t, %h seq_cst seq_cst : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      %more = scf.if %won -> (i1) {
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        %h2 = llvm.load %hp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
        %t2 = llvm.load %tp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
        %lt = arith.cmpi ult, %t2, %h2 : i64
        scf.yield %lt : i1
      }
      %h3 = llvm.load %hp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %t3 = llvm.load %tp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.condition(%more) %t3, %h3 : i64, i64
    } do {
    ^bb0(%t: i64, %h: i64):
      scf.yield %t, %h : i64, i64
    }
    return
  }

  func.func @scq_dequeue(%q: !llvm.ptr, %order: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %o1 = arith.addi %order, %c1 : i64
    %cs = arith.addi %order, %c2 : i64
    %r = arith.shli %c1, %o1 : i64
    %im = arith.subi %r, %c1 : i64
    %nim = arith.xori %im, %m1 : i64
    %sb = arith.shli %c1, %o1 : i64
    %tp = layout.addr %q, @scq::@tail : !llvm.ptr
    %hp = layout.addr %q, @scq::@head : !llvm.ptr
    %thp = layout.addr %q, @scq::@threshold : !llvm.ptr
    %th0 = llvm.load %thp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %empty0 = arith.cmpi sle, %th0, %c0 : i64
    %res = scf.if %empty0 -> (i64) {
      scf.yield %m1 : i64
    } else {
      // Outer state: (result, done).
      %o:2 = scf.while (%v = %m1, %done = %c0) : (i64, i64) -> (i64, i64) {
        %go = arith.cmpi eq, %done, %c0 : i64
        scf.condition(%go) %v, %done : i64, i64
      } do {
      ^bb0(%v: i64, %done: i64):
        %h = llvm.atomicrmw add %hp, %c1 seq_cst : !llvm.ptr, i64
        %ch = arith.shrui %h, %o1 : i64
        %ch1 = arith.addi %ch, %c1 : i64
        %ep = func.call @slot(%q, %order, %h) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %e0 = llvm.load %ep atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
        // Inner: (entry, status) status 0 retry, 1 taken (value in entry),
        // 2 not taken.
        %in:2 = scf.while (%e = %e0, %st = %c0) : (i64, i64) -> (i64, i64) {
          %again = arith.cmpi eq, %st, %c0 : i64
          scf.condition(%again) %e, %st : i64, i64
        } do {
        ^bb0(%e: i64, %st: i64):
          %ce = arith.shrui %e, %cs : i64
          %same = arith.cmpi eq, %ce, %ch1 : i64
          %out:2 = scf.if %same -> (i64, i64) {
            %old = llvm.atomicrmw _and %ep, %nim seq_cst : !llvm.ptr, i64
            %s = arith.andi %e, %im : i64
            %idx = arith.xori %s, %im : i64
            scf.yield %idx, %c1 : i64, i64
          } else {
            %s = arith.andi %e, %im : i64
            %isempty = arith.cmpi eq, %s, %c0 : i64
            %cy = arith.shli %ch1, %cs : i64
            %su = arith.andi %e, %sb : i64
            %advance = arith.ori %cy, %su : i64
            %unsafe = arith.ori %e, %sb : i64
            %new = arith.select %isempty, %advance, %unsafe : i64
            %older = arith.cmpi ule, %ce, %ch : i64
            %o3:2 = scf.if %older -> (i64, i64) {
              %x = llvm.cmpxchg %ep, %e, %new seq_cst seq_cst : !llvm.ptr, i64
              %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
              %cur = llvm.extractvalue %x[0] : !llvm.struct<(i64, i1)>
              %ns = arith.select %won, %c2, %c0 : i64
              scf.yield %cur, %ns : i64, i64
            } else {
              scf.yield %e, %c2 : i64, i64
            }
            scf.yield %o3#0, %o3#1 : i64, i64
          }
          scf.yield %out#0, %out#1 : i64, i64
        }
        %taken = arith.cmpi eq, %in#1, %c1 : i64
        %step:2 = scf.if %taken -> (i64, i64) {
          scf.yield %in#0, %c1 : i64, i64
        } else {
          %t = llvm.load %tp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
          %h1 = arith.addi %h, %c1 : i64
          %behind = arith.cmpi ule, %t, %h1 : i64
          %s2:2 = scf.if %behind -> (i64, i64) {
            func.call @catchup(%q, %t, %h1) : (!llvm.ptr, i64, i64) -> ()
            %x = llvm.atomicrmw sub %thp, %c1 seq_cst : !llvm.ptr, i64
            scf.yield %m1, %c1 : i64, i64
          } else {
            %old = llvm.atomicrmw sub %thp, %c1 seq_cst : !llvm.ptr, i64
            %gone = arith.cmpi sle, %old, %c1 : i64
            %d = arith.select %gone, %c1, %c0 : i64
            scf.yield %m1, %d : i64, i64
          }
          scf.yield %s2#0, %s2#1 : i64, i64
        }
        scf.yield %step#0, %step#1 : i64, i64
      }
      scf.yield %o#0 : i64
    }
    return %res : i64
  }
}
