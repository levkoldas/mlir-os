// Decoded image cache (spec 17.5, 7.5, 39.3): the fitted pixels of images
// the `view` command decoded (apps/cmd_media.mlir), so showing one again
// takes a lookup instead of a read and a decode.
//
// Index: a lock-free hash set (lib/container/lfhash.mlir) keyed by a hash
// of (id, width, height), id being the encoded file's XXH64 (media/view.mlir),
// so a changed object is simply another image; lookups never take a lock and run on any
// task, which may be preempted inside one.  The set has its own
// reclamation domain (sync/crystal.mlir), so a stalled viewer retains only
// cache entries, never another pool's memory.  Entries are immutable
// assets in GRP_ASSET (mm/group.mlir): pixels written once before
// insertion, kept until evicted.
//
// Lifetime: an entry's count holds one reference for the set and one per
// holder.  imgc_get finds the entry under the domain's protection (a
// `sync.acquire` / `sync.release` scope, spec 39.4) and
// takes a reference only if the count is not 0 (the set's reference is
// dropped only after the removal's grace period, so a protected entry
// still has it); imgc_unref frees the entry at 0.  Removal retires the
// node through the domain with imgc_unref as its release, so the set's
// reference goes only once no reader can still be traversing the node.
//
// Eviction: entries are listed in insertion order (FIFO, IMGC_FIFO
// entries) with their pixel bytes; an insertion that takes the listed
// bytes above IMGC_BYTES (32 MiB) or fills the list removes the oldest
// until it fits.  A hash collision between different (id, w, h) is a miss
// (and the second image is not cached).
// Costs: lookups O(1) expected (one bucket of a 256-bucket set), inserts
// O(1) plus the copy of the pixels and the evictions.
//
//   imgc_get(id, w, h) -> entry | null      with a reference
//   imgc_put(id, w, h, px) -> entry | null  copies w x h words; with a
//       reference; null without memory
//   imgc_px(entry) -> pixels                imgc_unref(entry)
//   imgc_stat(k) -> 0 entries, 1 listed bytes, 2 hits, 3 misses,
//       4 evicted, 5 nodes retired, 6 nodes freed, 7 era of its domain
//       (`mem pools`)
module {
  llvm.mlir.global internal @imgc_state(dense<0> : tensor<520xi64>) {alignment = 64 : i64} : !llvm.array<520 x i64>
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @grp_alloc(i64, i64) -> !llvm.ptr
  llvm.func @lfh_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @lfh_dom(!llvm.ptr) -> !llvm.ptr
  llvm.func @lfh_insert(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @lfh_find(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @lfh_remove(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @lfh_count(!llvm.ptr) -> i64
  llvm.func @cr_flush(!llvm.ptr) -> i64
  llvm.func @cr_stat(!llvm.ptr, i64) -> i64

  func.func private @st() -> !llvm.ptr {
    %p = llvm.mlir.addressof @imgc_state : !llvm.ptr
    return %p : !llvm.ptr
  }

  // The set, created on first use under the lock (null without memory).
  func.func private @set() -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %s = func.call @st() : () -> !llvm.ptr
    %cur = layout.load %s, @imgc::@set atomic acquire : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cur, %z : !llvm.ptr
    %r = scf.if %have -> (!llvm.ptr) {
      scf.yield %cur : !llvm.ptr
    } else {
      %lp = layout.addr %s, @imgc::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lp) : (!llvm.ptr) -> i64
      %now = layout.load %s, @imgc::@set : !llvm.ptr -> !llvm.ptr
      %first = llvm.icmp "eq" %now, %z : !llvm.ptr
      %w = scf.if %first -> (!llvm.ptr) {
        %bits = arith.constant 8 : i64
        %fn = work.fn_addr @imgc_unref
        %n = llvm.call @lfh_new(%bits, %fn) : (i64, !llvm.ptr) -> !llvm.ptr
        layout.store %n, %s, @imgc::@set atomic release : !llvm.ptr, !llvm.ptr
        scf.yield %n : !llvm.ptr
      } else {
        scf.yield %now : !llvm.ptr
      }
      llvm.call @spin_unlock_irqrestore(%lp, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %w : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // splitmix64 of (id, w, h).
  func.func private @key(%id: i64, %w: i64, %h: i64) -> i64 {
    %c48 = arith.constant 48 : i64
    %c32 = arith.constant 32 : i64
    %c30 = arith.constant 30 : i64
    %c27 = arith.constant 27 : i64
    %c31 = arith.constant 31 : i64
    %g = arith.constant -7046029254386353131 : i64
    %m1 = arith.constant -4658895280553007687 : i64
    %m2 = arith.constant -7723592293110705685 : i64
    %ws = arith.shli %w, %c48 : i64
    %hs = arith.shli %h, %c32 : i64
    %a = arith.xori %id, %ws : i64
    %b = arith.xori %a, %hs : i64
    %z0 = arith.addi %b, %g : i64
    %s1 = arith.shrui %z0, %c30 : i64
    %x1 = arith.xori %z0, %s1 : i64
    %z1 = arith.muli %x1, %m1 : i64
    %s2 = arith.shrui %z1, %c27 : i64
    %x2 = arith.xori %z1, %s2 : i64
    %z2 = arith.muli %x2, %m2 : i64
    %s3 = arith.shrui %z2, %c31 : i64
    %z3 = arith.xori %z2, %s3 : i64
    return %z3 : i64
  }

  func.func private @bump(%field: i64) {
    %c1 = arith.constant 1 : i64
    %s = func.call @st() : () -> !llvm.ptr
    %fi = arith.index_cast %field : i64 to index
    %p = scf.index_switch %fi -> !llvm.ptr
    case 2 {
      %q = layout.addr %s, @imgc::@hits : !llvm.ptr
      scf.yield %q : !llvm.ptr
    }
    case 3 {
      %q = layout.addr %s, @imgc::@misses : !llvm.ptr
      scf.yield %q : !llvm.ptr
    }
    default {
      %q = layout.addr %s, @imgc::@evicted : !llvm.ptr
      scf.yield %q : !llvm.ptr
    }
    %o = llvm.atomicrmw add %p, %c1 monotonic : !llvm.ptr, i64
    return
  }

  // A reference on e unless its count already reached 0.
  func.func private @ref_if_live(%e: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %rp = layout.addr %e, @imgc_ent::@refs : !llvm.ptr
    %r0 = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %res:2 = scf.while (%r = %r0) : (i64) -> (i1, i64) {
      %dead = arith.cmpi eq, %r, %c0 : i64
      %out:2 = scf.if %dead -> (i1, i1) {
        %f = arith.constant false
        scf.yield %f, %f : i1, i1
      } else {
        %r1 = arith.addi %r, %c1 : i64
        %pair = llvm.cmpxchg %rp, %r, %r1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        %lost = arith.xori %ok, %true : i1
        scf.yield %lost, %ok : i1, i1
      }
      %cur = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.condition(%out#0) %out#1, %cur : i1, i64
    } do {
    ^bb0(%got: i1, %cur: i64):
      scf.yield %cur : i64
    }
    return %res#0 : i1
  }

  func.func @imgc_unref(%e: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %e, @imgc_ent::@refs : !llvm.ptr
    %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %o, %c1 : i64
    scf.if %last {
      llvm.call @free(%e) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @imgc_px(%e: !llvm.ptr) -> !llvm.ptr {
    %hdr = layout.size @imgc_ent
    %p = llvm.getelementptr %e[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @imgc_get(%id: i64, %w: i64, %h: i64) -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %false = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %s = func.call @set() : () -> !llvm.ptr
    %nos = llvm.icmp "eq" %s, %z : !llvm.ptr
    cf.cond_br %nos, ^ret(%z : !llvm.ptr), ^look
  ^look:
    %d = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
    %rec = sync.acquire crystal(%d)
    %norec = llvm.icmp "eq" %rec, %z : !llvm.ptr
    cf.cond_br %norec, ^ret(%z : !llvm.ptr), ^find
  ^find:
    %k = func.call @key(%id, %w, %h) : (i64, i64, i64) -> i64
    %n = llvm.call @lfh_find(%s, %rec, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %found = llvm.icmp "ne" %n, %z : !llvm.ptr
    %ok = scf.if %found -> (i1) {
      %eid = layout.load %n, @imgc_ent::@id : !llvm.ptr -> i64
      %ew = layout.load %n, @imgc_ent::@w : !llvm.ptr -> i64
      %eh = layout.load %n, @imgc_ent::@h : !llvm.ptr -> i64
      %m0 = arith.cmpi eq, %eid, %id : i64
      %m1 = arith.cmpi eq, %ew, %w : i64
      %m2 = arith.cmpi eq, %eh, %h : i64
      %m01 = arith.andi %m0, %m1 : i1
      %same = arith.andi %m01, %m2 : i1
      %got = scf.if %same -> (i1) {
        %r = func.call @ref_if_live(%n) : (!llvm.ptr) -> i1
        scf.yield %r : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %got : i1
    } else {
      scf.yield %false : i1
    }
    sync.release crystal(%d) %rec
    %which = arith.select %ok, %c2, %c3 : i64
    func.call @bump(%which) : (i64) -> ()
    %res = arith.select %ok, %n, %z : !llvm.ptr
    cf.br ^ret(%res : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @imgc_put(%id: i64, %w: i64, %h: i64, %px: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = func.call @set() : () -> !llvm.ptr
    %nos = llvm.icmp "eq" %s, %z : !llvm.ptr
    cf.cond_br %nos, ^ret(%z : !llvm.ptr), ^alloc
  ^alloc:
    %n = arith.muli %w, %h : i64
    %bytes = arith.muli %n, %c4 : i64
    %hdr = layout.size @imgc_ent
    %sz = arith.addi %hdr, %bytes : i64
    %asset = layout.constant @GRP_ASSET
    %e = llvm.call @grp_alloc(%asset, %sz) : (i64, i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %e, %z : !llvm.ptr
    cf.cond_br %oom, ^ret(%z : !llvm.ptr), ^fill
  ^fill:
    %k = func.call @key(%id, %w, %h) : (i64, i64, i64) -> i64
    layout.store %k, %e, @lfh_node::@key : i64, !llvm.ptr
    layout.store %c2, %e, @imgc_ent::@refs : i64, !llvm.ptr
    layout.store %id, %e, @imgc_ent::@id : i64, !llvm.ptr
    layout.store %w, %e, @imgc_ent::@w : i64, !llvm.ptr
    layout.store %h, %e, @imgc_ent::@h : i64, !llvm.ptr
    layout.store %bytes, %e, @imgc_ent::@bytes : i64, !llvm.ptr
    %dst = func.call @imgc_px(%e) : (!llvm.ptr) -> !llvm.ptr
    %cp = llvm.call @memcpy(%dst, %px, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %d = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
    %rec = sync.acquire crystal(%d)
    %norec = llvm.icmp "eq" %rec, %z : !llvm.ptr
    cf.cond_br %norec, ^drop(%e : !llvm.ptr), ^insert
  ^insert:
    %ri = llvm.call @lfh_insert(%s, %rec, %e, %e) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %added = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %added, ^list, ^dup
  ^dup:
    // Present already (or a colliding key): keep ours out of the set.
    sync.release crystal(%d) %rec
    layout.store %c1, %e, @imgc_ent::@refs : i64, !llvm.ptr
    cf.br ^ret(%e : !llvm.ptr)
  ^list:
    // Append (key, bytes); take the oldest off while over the budget or
    // the list is full, then remove them outside the lock.
    %st = func.call @st() : () -> !llvm.ptr
    %lp = layout.addr %st, @imgc::@lock : !llvm.ptr
    %cap = layout.constant @IMGC_FIFO
    %budget = layout.constant @IMGC_BYTES
    %mask = arith.subi %cap, %c1 : i64
    %vict = llvm.alloca %cap x i64 : (i64) -> !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lp) : (!llvm.ptr) -> i64
    %t0 = layout.load %st, @imgc::@tail : !llvm.ptr -> i64
    %ti = arith.andi %t0, %mask : i64
    %ti2 = arith.muli %ti, %c2 : i64
    %ti3 = arith.addi %ti2, %c1 : i64
    layout.store %k, %st, @imgc::@fifo[%ti2] : i64, !llvm.ptr
    layout.store %bytes, %st, @imgc::@fifo[%ti3] : i64, !llvm.ptr
    %t1 = arith.addi %t0, %c1 : i64
    layout.store %t1, %st, @imgc::@tail : i64, !llvm.ptr
    %l0 = layout.load %st, @imgc::@listed : !llvm.ptr -> i64
    %l1 = arith.addi %l0, %bytes : i64
    %h0 = layout.load %st, @imgc::@head : !llvm.ptr -> i64
    %ev:3 = scf.while (%hh = %h0, %l = %l1, %nv = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %count = arith.subi %t1, %hh : i64
      %over = arith.cmpi ugt, %l, %budget : i64
      %full = arith.cmpi ugt, %count, %cap : i64
      %more = arith.cmpi ugt, %count, %c1 : i64
      %need = arith.ori %over, %full : i1
      %go = arith.andi %need, %more : i1
      scf.condition(%go) %hh, %l, %nv : i64, i64, i64
    } do {
    ^bb0(%hh: i64, %l: i64, %nv: i64):
      %hi = arith.andi %hh, %mask : i64
      %hi2 = arith.muli %hi, %c2 : i64
      %hi3 = arith.addi %hi2, %c1 : i64
      %vk = layout.load %st, @imgc::@fifo[%hi2] : !llvm.ptr -> i64
      %vb = layout.load %st, @imgc::@fifo[%hi3] : !llvm.ptr -> i64
      %vp = llvm.getelementptr %vict[%nv] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %vk, %vp : i64, !llvm.ptr
      %h1 = arith.addi %hh, %c1 : i64
      %l2 = arith.subi %l, %vb : i64
      %nv1 = arith.addi %nv, %c1 : i64
      scf.yield %h1, %l2, %nv1 : i64, i64, i64
    }
    layout.store %ev#0, %st, @imgc::@head : i64, !llvm.ptr
    layout.store %ev#1, %st, @imgc::@listed : i64, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lp, %fl) : (!llvm.ptr, i64) -> ()
    scf.for %i = %c0 to %ev#2 step %c1 : i64 {
      %vp = llvm.getelementptr %vict[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %vk = llvm.load %vp : !llvm.ptr -> i64
      %gone = llvm.call @lfh_remove(%s, %rec, %vk) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %c4e = arith.constant 4 : i64
      func.call @bump(%c4e) : (i64) -> ()
    }
    sync.release crystal(%d) %rec
    // Send this CPU's batch of removed entries now: evicted pixels go
    // back once no reader can reach them, not when more removals follow.
    %some = arith.cmpi ne, %ev#2, %c0 : i64
    scf.if %some {
      %f = llvm.call @cr_flush(%d) : (!llvm.ptr) -> i64
    }
    cf.br ^ret(%e : !llvm.ptr)
  ^drop(%e2: !llvm.ptr):
    llvm.call @free(%e2) : (!llvm.ptr) -> ()
    cf.br ^ret(%z : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @imgc_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = func.call @st() : () -> !llvm.ptr
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %set = layout.load %s, @imgc::@set atomic acquire : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %set, %z : !llvm.ptr
      %n = scf.if %has -> (i64) {
        %c = llvm.call @lfh_count(%set) : (!llvm.ptr) -> i64
        scf.yield %c : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %n : i64
    }
    case 1 {
      %v = layout.load %s, @imgc::@listed : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = layout.load %s, @imgc::@hits atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 3 {
      %v = layout.load %s, @imgc::@misses atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 4 {
      %v = layout.load %s, @imgc::@evicted atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    default {
      // The set's reclamation domain: 5 retired, 6 freed, 7 era.
      %set = layout.load %s, @imgc::@set atomic acquire : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %set, %z : !llvm.ptr
      %v = scf.if %has -> (i64) {
        %d = llvm.call @lfh_dom(%set) : (!llvm.ptr) -> !llvm.ptr
        %c5 = arith.constant 5 : i64
        %kk = arith.subi %k, %c5 : i64
        %x = llvm.call @cr_stat(%d, %kk) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }
}
