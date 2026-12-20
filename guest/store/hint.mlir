// Application cache hints (spec §15.6): per-object advice that the read
// path and the chunk cache honour, set with obj_hint and kept in RAM only.
//   stream    reads of the object do not fill the chunk cache (a hit is
//             still used): a media stream or a scan leaves the working set
//             alone, as extent_load_nocache does for streaming decode
//   prio p    reuse priority 0..3: a chunk entering the cache is recorded as
//             p more accesses (policy and TinyLFU sketch), so it survives
//             eviction and wins admission over chunks read once
//   pin t     chunks read stay resident t ms even when their policy evicts
//             them (store/cache.mlir keeps at most capacity / 2 of them
//             per shard outside the policy; cache_tick ends expired pins)
//   prefetch k  after a read, the next k chunks are loaded into the cache
//             in the background (one batch task per object at a time,
//             obj_prefetch); a read of a chunk still loading joins its
//             in-flight load (store/extent.mlir coalescing)
// The hints of an object are one packed word (guest/layout/hint.mlir).
// Readers never take a lock: st_hint_word looks the object up in a
// read-only snapshot map (@store::@hints_rd, object id -> word without the
// busy bit) inside an RCU read-side section (sync/rcu.mlir, QSBR; McKenney
// and Slingwine 1998), one acquire load and a probe, so concurrent readers
// on every CPU share nothing writable.  Writers (obj_hint, the prefetch
// claim and its end) are rare and serialise on @store::@hints_lock over the
// authoritative table (@hint_tab: hash map object id -> slot, dense slot
// array {id, word}).  obj_hint rebuilds the snapshot from the slot array,
// publishes it with one exchange and frees the old one after a grace period
// (synchronize_rcu, outside the lock); the busy bit of a running prefetch
// lives only in the table, so claiming and ending prefetches never
// republishes.  A store without hints has a null snapshot (one atomic
// load per read).  A word whose hints are all cleared is removed (unless a
// prefetch of the object is running: its busy bit keeps it in the table
// until the task ends).  Hints of a deleted object linger until cleared or
// unmount; object ids are never reused.
//
//   obj_hint(st, id, kind, value) -> 0 | -EINVAL (kind or value out of
//       range) | -ENOMEM: @HINT_STREAM 0/1, @HINT_PRIO 0..3, @HINT_PIN
//       ms (< 2^24), @HINT_PREFETCH 0..@HINT_PREFETCH_MAX chunks; 0 clears
//   st_hint_word(st, id) -> the object's packed hint word (0: none)
//   st_prefetch(st, id, first, n): loads chunks [first, first + n) of a
//       hinted object in a batch task unless one is running for it
//   st_hints_free(st): waits for running prefetches, frees the table and
//       the snapshot (st_destroy)
// Complexity: st_hint_word O(1) expected, lock-free; obj_hint O(h) for h
// hinted objects (the snapshot rebuild) plus a grace period; the prefetch
// claim and end O(1) expected under the hint lock.  Space: 20 bytes per
// hinted object in each of the table map and the snapshot, 16 in the slot
// array.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @rcu_read_lock()
  llvm.func @rcu_read_unlock()
  llvm.func @synchronize_rcu()
  llvm.func @obj_prefetch(!llvm.ptr, i64, i64, i64) -> i64

  func.func private @h_lock(%s: !llvm.ptr) -> i64 {
    %l = layout.addr %s, @store::@hints_lock : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return %fl : i64
  }
  func.func private @h_unlock(%s: !llvm.ptr, %fl: i64) {
    %l = layout.addr %s, @store::@hints_lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }
  // ---- authoritative table (hint lock held) ---------------------------------
  // The slot index + 1 of oid in table t, 0 when absent.
  func.func private @t_slot(%t: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %slot = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %c0, %slot : i64, !llvm.ptr
    %m = layout.load %t, @hint_tab::@map : !llvm.ptr -> !llvm.ptr
    %f = llvm.call @hm_get(%m, %oid, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %w = llvm.load %slot : !llvm.ptr -> i64
    return %w : i64
  }
  func.func private @t_ent(%t: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %vec = layout.load %t, @hint_tab::@vec : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %vec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
    return %p : !llvm.ptr
  }
  // The word of oid in table t (null: none), 0 when absent.
  func.func private @h_get(%t: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %k = func.call @t_slot(%t, %oid) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi ne, %k, %c0 : i64
      %w = scf.if %has -> (i64) {
        %i = arith.subi %k, %c1 : i64
        %e = func.call @t_ent(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %wp = llvm.getelementptr %e[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %wp : !llvm.ptr -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %w : i64
    }
    return %r : i64
  }
  // Stores word w for oid in table t; an empty word is removed (the last
  // slot moves into its place).  0 | -ENOMEM.
  func.func private @h_set(%t: !llvm.ptr, %oid: i64, %w: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = layout.load %t, @hint_tab::@map : !llvm.ptr -> !llvm.ptr
    %k = func.call @t_slot(%t, %oid) : (!llvm.ptr, i64) -> i64
    %has = arith.cmpi ne, %k, %c0 : i64
    %empty = arith.cmpi eq, %w, %c0 : i64
    %r = scf.if %has -> (i64) {
      %i = arith.subi %k, %c1 : i64
      %e = func.call @t_ent(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.if %empty {
        %n = layout.load %t, @hint_tab::@n : !llvm.ptr -> i64
        %last = arith.subi %n, %c1 : i64
        %moved = arith.cmpi ne, %i, %last : i64
        scf.if %moved {
          %le = func.call @t_ent(%t, %last) : (!llvm.ptr, i64) -> !llvm.ptr
          %cp = llvm.call @memcpy(%e, %le, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %lo = llvm.load %e : !llvm.ptr -> i64
          // An existing key: the update does not grow the map.
          %pu = llvm.call @hm_put(%m, %lo, %k) : (!llvm.ptr, i64, i64) -> i64
        }
        %d = llvm.call @hm_del(%m, %oid) : (!llvm.ptr, i64) -> i64
        layout.store %last, %t, @hint_tab::@n : i64, !llvm.ptr
      } else {
        %wp = llvm.getelementptr %e[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %w, %wp : i64, !llvm.ptr
      }
      scf.yield %c0 : i64
    } else {
      %x = scf.if %empty -> (i64) {
        scf.yield %c0 : i64
      } else {
        %n = layout.load %t, @hint_tab::@n : !llvm.ptr -> i64
        %cap = layout.load %t, @hint_tab::@cap : !llvm.ptr -> i64
        %full = arith.cmpi eq, %n, %cap : i64
        %room = scf.if %full -> (i1) {
          %dbl = arith.muli %cap, %c2 : i64
          %ncap = arith.maxui %dbl, %c8 : i64
          %bytes = arith.muli %ncap, %c16 : i64
          %nv = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
          %ok = llvm.icmp "ne" %nv, %null : !llvm.ptr
          scf.if %ok {
            %old = layout.load %t, @hint_tab::@vec : !llvm.ptr -> !llvm.ptr
            %ob = arith.muli %n, %c16 : i64
            %cp = llvm.call @memcpy(%nv, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %hadv = llvm.icmp "ne" %old, %null : !llvm.ptr
            scf.if %hadv {
              llvm.call @free(%old) : (!llvm.ptr) -> ()
            }
            layout.store %nv, %t, @hint_tab::@vec : !llvm.ptr, !llvm.ptr
            layout.store %ncap, %t, @hint_tab::@cap : i64, !llvm.ptr
          }
          scf.yield %ok : i1
        } else {
          %tr = arith.constant true
          scf.yield %tr : i1
        }
        %y = scf.if %room -> (i64) {
          %n1 = arith.addi %n, %c1 : i64
          %p = llvm.call @hm_put(%m, %oid, %n1) : (!llvm.ptr, i64, i64) -> i64
          %bad = arith.cmpi slt, %p, %c0 : i64
          %z = scf.if %bad -> (i64) {
            scf.yield %enomem : i64
          } else {
            %e = func.call @t_ent(%t, %n) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %oid, %e : i64, !llvm.ptr
            %wp = llvm.getelementptr %e[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %w, %wp : i64, !llvm.ptr
            layout.store %n1, %t, @hint_tab::@n : i64, !llvm.ptr
            scf.yield %c0 : i64
          }
          scf.yield %z : i64
        } else {
          scf.yield %enomem : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  // The table, created on first use (hint lock held); null on -ENOMEM.
  func.func private @h_tab(%s: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %s, @store::@hints : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %t, %null : !llvm.ptr
    %r = scf.if %have -> (!llvm.ptr) {
      scf.yield %t : !llvm.ptr
    } else {
      %tsz = layout.size @hint_tab
      %nt = llvm.call @alloc(%tsz) : (i64) -> !llvm.ptr
      %m = llvm.call @hm_create(%c16) : (i64) -> !llvm.ptr
      %okt = llvm.icmp "ne" %nt, %null : !llvm.ptr
      %okm = llvm.icmp "ne" %m, %null : !llvm.ptr
      %ok = arith.andi %okt, %okm : i1
      %x = scf.if %ok -> (!llvm.ptr) {
        layout.store %m, %nt, @hint_tab::@map : !llvm.ptr, !llvm.ptr
        layout.store %null, %nt, @hint_tab::@vec : !llvm.ptr, !llvm.ptr
        layout.store %c0, %nt, @hint_tab::@n : i64, !llvm.ptr
        layout.store %c0, %nt, @hint_tab::@cap : i64, !llvm.ptr
        layout.store %nt, %s, @store::@hints : !llvm.ptr, !llvm.ptr
        scf.yield %nt : !llvm.ptr
      } else {
        scf.if %okt {
          llvm.call @free(%nt) : (!llvm.ptr) -> ()
        }
        scf.if %okm {
          llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %null : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // ---- reader snapshot ----------------------------------------------------------
  // A snapshot of table t: object id -> word without the busy bit, for the
  // words with any hint.  (map | null, 0 | -ENOMEM); a table without hints
  // gives (null, 0).
  func.func private @snap_build(%t: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kb = layout.constant @HINTW_BUSY
    %nb = arith.xori %kb, %cm1 : i64
    %n = layout.load %t, @hint_tab::@n : !llvm.ptr -> i64
    %live = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %e = func.call @t_ent(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %wp = llvm.getelementptr %e[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %wp : !llvm.ptr -> i64
      %v = arith.andi %w, %nb : i64
      %some = arith.cmpi ne, %v, %c0 : i64
      %one = arith.extui %some : i1 to i64
      %k2 = arith.addi %k, %one : i64
      scf.yield %k2 : i64
    }
    %none = arith.cmpi eq, %live, %c0 : i64
    %r:2 = scf.if %none -> (!llvm.ptr, i64) {
      scf.yield %null, %c0 : !llvm.ptr, i64
    } else {
      %sz = arith.maxui %live, %c16 : i64
      %m = llvm.call @hm_create(%sz) : (i64) -> !llvm.ptr
      %nom = llvm.icmp "eq" %m, %null : !llvm.ptr
      %x:2 = scf.if %nom -> (!llvm.ptr, i64) {
        scf.yield %null, %enomem : !llvm.ptr, i64
      } else {
        %err = scf.for %i = %c0 to %n step %c1 iter_args(%er = %c0) -> (i64) : i64 {
          %e = func.call @t_ent(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %oid = llvm.load %e : !llvm.ptr -> i64
          %wp = llvm.getelementptr %e[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %w = llvm.load %wp : !llvm.ptr -> i64
          %v = arith.andi %w, %nb : i64
          %some = arith.cmpi ne, %v, %c0 : i64
          %y = scf.if %some -> (i64) {
            %p = llvm.call @hm_put(%m, %oid, %v) : (!llvm.ptr, i64, i64) -> i64
            %bad = arith.cmpi slt, %p, %c0 : i64
            %z = arith.select %bad, %enomem, %er : i64
            scf.yield %z : i64
          } else {
            scf.yield %er : i64
          }
          scf.yield %y : i64
        }
        %ok = arith.cmpi eq, %err, %c0 : i64
        %y:2 = scf.if %ok -> (!llvm.ptr, i64) {
          scf.yield %m, %c0 : !llvm.ptr, i64
        } else {
          llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
          scf.yield %null, %err : !llvm.ptr, i64
        }
        scf.yield %y#0, %y#1 : !llvm.ptr, i64
      }
      scf.yield %x#0, %x#1 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  func.func @obj_hint(%s: !llvm.ptr, %oid: i64, %kind: i64, %value: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kpm = layout.constant @HINT_PRIO_MAX
    %knm = layout.constant @HINT_PIN_MAX
    %kfm = layout.constant @HINT_PREFETCH_MAX
    // Field shift, mask and maximum of the kind.
    %ps = layout.constant @HINTW_PRIO_SHIFT
    %pm = layout.constant @HINTW_PRIO_MASK
    %ns = layout.constant @HINTW_PIN_SHIFT
    %nm = layout.constant @HINTW_PIN_MASK
    %fs = layout.constant @HINTW_PF_SHIFT
    %fm = layout.constant @HINTW_PF_MASK
    %is1 = arith.cmpi eq, %kind, %c1 : i64
    %is2 = arith.cmpi eq, %kind, %c2 : i64
    %is3 = arith.cmpi eq, %kind, %c3 : i64
    %sh1 = arith.select %is1, %ps, %c0 : i64
    %sh2 = arith.select %is2, %ns, %sh1 : i64
    %shift = arith.select %is3, %fs, %sh2 : i64
    %mk1 = arith.select %is1, %pm, %c1 : i64
    %mk2 = arith.select %is2, %nm, %mk1 : i64
    %mask = arith.select %is3, %fm, %mk2 : i64
    %mx1 = arith.select %is1, %kpm, %c1 : i64
    %mx2 = arith.select %is2, %knm, %mx1 : i64
    %max = arith.select %is3, %kfm, %mx2 : i64
    %kok = arith.cmpi ule, %kind, %c3 : i64
    %vok = arith.cmpi ule, %value, %max : i64
    %ok = arith.andi %kok, %vok : i1
    %r = scf.if %ok -> (i64) {
      %fl = func.call @h_lock(%s) : (!llvm.ptr) -> i64
      %t = func.call @h_tab(%s) : (!llvm.ptr) -> !llvm.ptr
      %not = llvm.icmp "eq" %t, %null : !llvm.ptr
      %x:2 = scf.if %not -> (i64, !llvm.ptr) {
        scf.yield %enomem, %null : i64, !llvm.ptr
      } else {
        %w = func.call @h_get(%t, %oid) : (!llvm.ptr, i64) -> i64
        %fmask = arith.shli %mask, %shift : i64
        %keep = arith.xori %fmask, %cm1 : i64
        %w0 = arith.andi %w, %keep : i64
        %v = arith.shli %value, %shift : i64
        %w1 = arith.ori %w0, %v : i64
        %e = func.call @h_set(%t, %oid, %w1) : (!llvm.ptr, i64, i64) -> i64
        %eok = arith.cmpi eq, %e, %c0 : i64
        %y:2 = scf.if %eok -> (i64, !llvm.ptr) {
          %nm2:2 = func.call @snap_build(%t) : (!llvm.ptr) -> (!llvm.ptr, i64)
          %bok = arith.cmpi eq, %nm2#1, %c0 : i64
          %z:2 = scf.if %bok -> (i64, !llvm.ptr) {
            %rp = layout.addr %s, @store::@hints_rd : !llvm.ptr
            %old = llvm.atomicrmw xchg %rp, %nm2#0 acq_rel : !llvm.ptr, !llvm.ptr
            scf.yield %c0, %old : i64, !llvm.ptr
          } else {
            // Back to the published state.
            %u = func.call @h_set(%t, %oid, %w) : (!llvm.ptr, i64, i64) -> i64
            scf.yield %nm2#1, %null : i64, !llvm.ptr
          }
          scf.yield %z#0, %z#1 : i64, !llvm.ptr
        } else {
          scf.yield %e, %null : i64, !llvm.ptr
        }
        scf.yield %y#0, %y#1 : i64, !llvm.ptr
      }
      func.call @h_unlock(%s, %fl) : (!llvm.ptr, i64) -> ()
      // The replaced snapshot goes once no reader can still be in it.
      %hadold = llvm.icmp "ne" %x#1, %null : !llvm.ptr
      scf.if %hadold {
        llvm.call @synchronize_rcu() : () -> ()
        llvm.call @hm_destroy(%x#1) : (!llvm.ptr) -> ()
      }
      scf.yield %x#0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @st_hint_word(%s: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rp = layout.addr %s, @store::@hints_rd : !llvm.ptr
    %m0 = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %m0, %null : !llvm.ptr
    %r = scf.if %have -> (i64) {
      %slot = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      llvm.store %c0, %slot : i64, !llvm.ptr
      llvm.call @rcu_read_lock() : () -> ()
      %m = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %still = llvm.icmp "ne" %m, %null : !llvm.ptr
      scf.if %still {
        %f = llvm.call @hm_get(%m, %oid, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      }
      llvm.call @rcu_read_unlock() : () -> ()
      %w = llvm.load %slot : !llvm.ptr -> i64
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Ends a prefetch: clears the object's busy bit.
  func.func private @pf_done(%s: !llvm.ptr, %oid: i64) {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %kb = layout.constant @HINTW_BUSY
    %fl = func.call @h_lock(%s) : (!llvm.ptr) -> i64
    %t = layout.load %s, @store::@hints : !llvm.ptr -> !llvm.ptr
    %w = func.call @h_get(%t, %oid) : (!llvm.ptr, i64) -> i64
    %nb = arith.xori %kb, %cm1 : i64
    %w1 = arith.andi %w, %nb : i64
    // Clearing shrinks the word or deletes it: neither allocates.
    %e = func.call @h_set(%t, %oid, %w1) : (!llvm.ptr, i64, i64) -> i64
    func.call @h_unlock(%s, %fl) : (!llvm.ptr, i64) -> ()
    %pa = layout.addr %s, @store::@pf_active : !llvm.ptr
    %o = llvm.atomicrmw sub %pa, %c1 acq_rel : !llvm.ptr, i64
    return
  }
  func.func private @pf_task(%job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = layout.load %job, @pf_job::@st : !llvm.ptr -> !llvm.ptr
    %oid = layout.load %job, @pf_job::@oid : !llvm.ptr -> i64
    %first = layout.load %job, @pf_job::@first : !llvm.ptr -> i64
    %n = layout.load %job, @pf_job::@n : !llvm.ptr -> i64
    %l = llvm.call @obj_prefetch(%s, %oid, %first, %n) : (!llvm.ptr, i64, i64, i64) -> i64
    llvm.call @free(%job) : (!llvm.ptr) -> ()
    func.call @pf_done(%s, %oid) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  // Called by a read of an object whose (snapshot) word asks for prefetch.
  func.func @st_prefetch(%s: !llvm.ptr, %oid: i64, %first: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kb = layout.constant @HINTW_BUSY
    %some = arith.cmpi ne, %n, %c0 : i64
    scf.if %some {
      %jsz = layout.size @pf_job
      %job = llvm.call @alloc(%jsz) : (i64) -> !llvm.ptr
      %hasjob = llvm.icmp "ne" %job, %null : !llvm.ptr
      %fl = func.call @h_lock(%s) : (!llvm.ptr) -> i64
      %t = layout.load %s, @store::@hints : !llvm.ptr -> !llvm.ptr
      %w = func.call @h_get(%t, %oid) : (!llvm.ptr, i64) -> i64
      %b = arith.andi %w, %kb : i64
      %idle = arith.cmpi eq, %b, %c0 : i64
      %hinted = arith.cmpi ne, %w, %c0 : i64
      %i0 = arith.andi %idle, %hinted : i1
      %claim = arith.andi %i0, %hasjob : i1
      scf.if %claim {
        // The word is present: setting a bit updates it in place.
        %w1 = arith.ori %w, %kb : i64
        %e = func.call @h_set(%t, %oid, %w1) : (!llvm.ptr, i64, i64) -> i64
        %pa = layout.addr %s, @store::@pf_active : !llvm.ptr
        %o = llvm.atomicrmw add %pa, %c1 acq_rel : !llvm.ptr, i64
      }
      func.call @h_unlock(%s, %fl) : (!llvm.ptr, i64) -> ()
      scf.if %claim {
        layout.store %s, %job, @pf_job::@st : !llvm.ptr, !llvm.ptr
        layout.store %oid, %job, @pf_job::@oid : i64, !llvm.ptr
        layout.store %first, %job, @pf_job::@first : i64, !llvm.ptr
        layout.store %n, %job, @pf_job::@n : i64, !llvm.ptr
        %tk = work.spawn @pf_task(%job) batch
      } else {
        scf.if %hasjob {
          llvm.call @free(%job) : (!llvm.ptr) -> ()
        }
      }
    }
    return
  }

  func.func @st_hints_free(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ms = arith.constant 1000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pa = layout.addr %s, @store::@pf_active : !llvm.ptr
    scf.while : () -> () {
      %n = llvm.load %pa atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %busy = arith.cmpi ne, %n, %c0 : i64
      scf.condition(%busy)
    } do {
      %x = llvm.call @sleep_ns(%ms) : (i64) -> i1
      scf.yield
    }
    // Unmount: no reader is left.
    %rp = layout.addr %s, @store::@hints_rd : !llvm.ptr
    %m = llvm.atomicrmw xchg %rp, %null acq_rel : !llvm.ptr, !llvm.ptr
    %hm = llvm.icmp "ne" %m, %null : !llvm.ptr
    scf.if %hm {
      llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
    }
    %t = layout.load %s, @store::@hints : !llvm.ptr -> !llvm.ptr
    %ht = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %ht {
      %tm = layout.load %t, @hint_tab::@map : !llvm.ptr -> !llvm.ptr
      llvm.call @hm_destroy(%tm) : (!llvm.ptr) -> ()
      %v = layout.load %t, @hint_tab::@vec : !llvm.ptr -> !llvm.ptr
      %hv = llvm.icmp "ne" %v, %null : !llvm.ptr
      scf.if %hv {
        llvm.call @free(%v) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%t) : (!llvm.ptr) -> ()
      layout.store %null, %s, @store::@hints : !llvm.ptr, !llvm.ptr
    }
    return
  }
}
