// Resident object heads (spec §12.2: "once an object is resident, a caller
// uses a direct pointer to its head entry; repeated operations do not
// resolve the persistent id through a global service; object-head lookup
// uses a sharded flat hash table").
//
// The live head of an object (object tree entry (oid, 0, live), @ohead) is
// mirrored in RAM in a per-shard table: an open-addressing Robin Hood hash
// map (lib/container/hashmap.mlir, flat arrays, expected O(1) probes)
// from object id to a resident head record (@hrec), so the table is
// sharded exactly like the store (one table per shard, guarded by that
// shard's lock; different shards never contend).  The persistent tree stays
// authoritative: every update of a live head goes through st_head_put /
// st_head_del, which change the tree first and mirror the result only when
// the tree update succeeded, so the table never holds a value the tree
// does not.  Only object heads (record type 0) are mirrored; snapshot
// records are read from the tree.
//
// Replacement is SIEVE (Y. Zhang, J. Yang, Y. Yue, Y. Vigfusson, K. V.
// Rashmi, "SIEVE is Simpler than LRU: an Efficient Turn-Key Eviction
// Algorithm for Web Caches", NSDI 2024): records sit in a queue in
// insertion order, a hit sets the record's visited bit and moves nothing;
// when the table holds @HEADS_MAX records an insertion moves the hand from
// where it stopped towards the newest record (wrapping to the oldest),
// clearing visited bits and sparing pinned records, and evicts the first
// unvisited, unpinned one; retained records keep their place, so new
// records that are not reused leave before old popular ones are examined
// again.  O(1) amortised per insertion (every bit cleared was set by a
// hit).  Measured against the CLOCK it replaced (records moved to the back
// on a second chance), test_store_heads_policy, misses per 10000 lookups
// over 3 x @HEADS_MAX objects: Zipf 1654 -> 1542, Zipf with
// sequential passes 3072 -> 2359.
//
// Direct pointers: obj_head_pin returns the resident record of a live
// object with its pin count raised; while pinned it is never evicted, and
// it stays valid after the object is deleted (marked dead, unlinked from
// the table, freed by the last unpin).  The holder reads the current size
// and modification time straight from the record (atomic loads: updates
// happen under the shard lock) with no lookup; obj_head_view (store/
// object.mlir) reads through one, and the shell's `obj read` pins the
// object it streams (apps/cmd_obj.mlir).
//
// Records: @hrec, @htab (guest/layout/object.mlir).
// Store-internal API (sh = shard; "locked": shard lock held):
//   st_head_get(sh, oid, out32) -> 1 found (live head copied) | 0 | -errno
//       (locked)
//   st_head_put(sh, oid, head32) -> bpt_put result (locked): the live head
//   st_head_del(sh, oid) -> bpt_del result (locked)
//   st_heads_free(sh)                       unmount: every record freed
//       (pinned ones are owned by their holders, which the unmount
//       contract requires to have unpinned them)
//   st_heads_stat(st, k) -> 0 resident records, 1 hits, 2 misses (all
//       shards)
//   st_head_note(sh, oid, what, out) -> i1   (locked) counts an access of a
//       resident head (what 0 read, 1 write) and, out non-null, stores the
//       decayed counts {reads, writes}; false (out zeroed) when the head is
//       not resident.  The counts halve every @FREQ_HALF_NS of store time
//       (exponentially decayed access frequencies, the aging of LFU-family
//       caches, e.g. Einziger et al. TinyLFU, ACM TOS 2017, applied to one
//       object); store/object.mlir chooses its overwrite representation
//       from them (spec §14.3).
// Public:
//   obj_head_pin(st, oid) -> record | null (no such live object, or out of
//       memory: the caller falls back to lookups)
//   obj_head_unpin(st, rec)
//   obj_head_size(rec) -> size | -ENOENT (deleted since pinned)
// Complexity: get/put/del O(1) expected plus the tree operation on a miss
// or update; space 64 bytes + 20-byte map slot per resident head, at most
// @HEADS_MAX per shard.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  llvm.func @il_push_back(!llvm.ptr, !llvm.ptr)
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_pop(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_next(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @st_now(!llvm.ptr) -> i64

  func.func private @otree(%sh: !llvm.ptr) -> !llvm.ptr {
    %ko = layout.constant @TREE_OBJ
    %t = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
    return %t : !llvm.ptr
  }
  // The shard's table, created on first use; null when out of memory.
  func.func private @htab(%sh: !llvm.ptr) -> !llvm.ptr {
    %c64 = arith.constant 64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %tab = layout.load %sh, @shard::@heads : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %tab, %z : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      %sz = layout.size @htab
      %nt = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %m = llvm.call @hm_create(%c64) : (i64) -> !llvm.ptr
      %b1 = llvm.icmp "eq" %nt, %z : !llvm.ptr
      %b2 = llvm.icmp "eq" %m, %z : !llvm.ptr
      %bad = arith.ori %b1, %b2 : i1
      %x = scf.if %bad -> (!llvm.ptr) {
        scf.if %b1 {
        } else {
          llvm.call @free(%nt) : (!llvm.ptr) -> ()
        }
        scf.if %b2 {
        } else {
          llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %z : !llvm.ptr
      } else {
        layout.store %m, %nt, @htab::@map : !llvm.ptr, !llvm.ptr
        layout.store %nt, %sh, @shard::@heads : !llvm.ptr, !llvm.ptr
        scf.yield %nt : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %tab : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Resident record of oid or null.
  func.func private @hfind(%tab: !llvm.ptr, %oid: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = layout.load %tab, @htab::@map : !llvm.ptr -> !llvm.ptr
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %g = llvm.call @hm_get(%m, %oid, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi eq, %g, %c1 : i64
    %v = llvm.load %slot : !llvm.ptr -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    %r = arith.select %hit, %p, %z : !llvm.ptr
    return %r : !llvm.ptr
  }
  // Takes rec out of the table; frees it unless pinned (then marks it dead
  // for its holders).
  func.func private @hdrop(%tab: !llvm.ptr, %rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = layout.load %tab, @htab::@map : !llvm.ptr -> !llvm.ptr
    %oid = layout.load %rec, @hrec::@oid : !llvm.ptr -> i64
    %d = llvm.call @hm_del(%m, %oid) : (!llvm.ptr, i64) -> i64
    // The hand moves past a record that leaves.
    %ring = layout.addr %tab, @htab::@ring : !llvm.ptr
    %hand = layout.load %tab, @htab::@hand : !llvm.ptr -> !llvm.ptr
    %at = llvm.icmp "eq" %hand, %rec : !llvm.ptr
    scf.if %at {
      %nx = llvm.call @il_next(%ring, %rec) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      layout.store %nx, %tab, @htab::@hand : !llvm.ptr, !llvm.ptr
    }
    llvm.call @il_remove(%rec) : (!llvm.ptr) -> ()
    %n = layout.load %tab, @htab::@n : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %tab, @htab::@n : i64, !llvm.ptr
    %pins = layout.load %rec, @hrec::@pins : !llvm.ptr -> i64
    %free = arith.cmpi eq, %pins, %c0 : i64
    scf.if %free {
      llvm.call @free(%rec) : (!llvm.ptr) -> ()
    } else {
      layout.store %c1, %rec, @hrec::@dead atomic release : i64, !llvm.ptr
    }
    return
  }
  // SIEVE sweep: makes room for one record when the table is full.  Every
  // record is examined at most twice (a second visit finds its bit
  // clear), so 2n steps find a victim unless every record is pinned.
  func.func private @hevict(%tab: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t = arith.constant true
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @HEADS_MAX
    %ring = layout.addr %tab, @htab::@ring : !llvm.ptr
    %n0 = layout.load %tab, @htab::@n : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n0, %max : i64
    %steps = arith.muli %n0, %c2 : i64
    %h0 = layout.load %tab, @htab::@hand : !llvm.ptr -> !llvm.ptr
    %w:3 = scf.while (%i = %c0, %cur = %h0, %go = %full) : (i64, !llvm.ptr, i1) -> (i64, !llvm.ptr, i1) {
      %more = arith.cmpi ult, %i, %steps : i64
      %c = arith.andi %go, %more : i1
      scf.condition(%c) %i, %cur, %go : i64, !llvm.ptr, i1
    } do {
    ^bb0(%i0: i64, %cur0: !llvm.ptr, %g0: i1):
      // Past the newest record: the oldest again.
      %wrap = llvm.icmp "eq" %cur0, %null : !llvm.ptr
      %rec = scf.if %wrap -> (!llvm.ptr) {
        %first = llvm.call @il_first(%ring) : (!llvm.ptr) -> !llvm.ptr
        scf.yield %first : !llvm.ptr
      } else {
        scf.yield %cur0 : !llvm.ptr
      }
      %pins = layout.load %rec, @hrec::@pins : !llvm.ptr -> i64
      %ref = layout.load %rec, @hrec::@ref : !llvm.ptr -> i64
      %pinned = arith.cmpi ne, %pins, %c0 : i64
      %refd = arith.cmpi ne, %ref, %c0 : i64
      %spare = arith.ori %pinned, %refd : i1
      %nx = llvm.call @il_next(%ring, %rec) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.if %spare {
        layout.store %c0, %rec, @hrec::@ref : i64, !llvm.ptr
      } else {
        // hdrop moves the hand past the victim.
        layout.store %rec, %tab, @htab::@hand : !llvm.ptr, !llvm.ptr
        func.call @hdrop(%tab, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %i1 = arith.addi %i0, %c1 : i64
      scf.yield %i1, %nx, %spare : i64, !llvm.ptr, i1
    }
    // The sweep stopped without a victim (every record pinned): the hand
    // stays where it got to.
    scf.if %w#2 {
      layout.store %w#1, %tab, @htab::@hand : !llvm.ptr, !llvm.ptr
    }
    return
  }
  // Inserts a record for oid with head hv; null when out of memory or the
  // table is full of pinned records.
  func.func private @hinsert(%tab: !llvm.ptr, %oid: i64, %hv: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @HEADS_MAX
    func.call @hevict(%tab) : (!llvm.ptr) -> ()
    %n = layout.load %tab, @htab::@n : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %max : i64
    %r = scf.if %room -> (!llvm.ptr) {
      %sz = layout.size @hrec
      %rec = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %rec, %z : !llvm.ptr
      %x = scf.if %none -> (!llvm.ptr) {
        scf.yield %z : !llvm.ptr
      } else {
        layout.store %oid, %rec, @hrec::@oid : i64, !llvm.ptr
        %hd = layout.addr %rec, @hrec::@head : !llvm.ptr
        %m0 = llvm.call @memcpy(%hd, %hv, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %m = layout.load %tab, @htab::@map : !llvm.ptr -> !llvm.ptr
        %pv = llvm.ptrtoint %rec : !llvm.ptr to i64
        %p = llvm.call @hm_put(%m, %oid, %pv) : (!llvm.ptr, i64, i64) -> i64
        %ok = arith.cmpi sge, %p, %c0 : i64
        %y = scf.if %ok -> (!llvm.ptr) {
          %ring = layout.addr %tab, @htab::@ring : !llvm.ptr
          llvm.call @il_push_back(%ring, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
          %n1 = arith.addi %n, %c1 : i64
          layout.store %n1, %tab, @htab::@n : i64, !llvm.ptr
          scf.yield %rec : !llvm.ptr
        } else {
          llvm.call @free(%rec) : (!llvm.ptr) -> ()
          scf.yield %z : !llvm.ptr
        }
        scf.yield %y : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Record type of a head (low byte of @ohead::@kind; 0: object).
  func.func private @is_obj(%hv: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %k = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
    %ty = arith.andi %k, %c255 : i64
    %r = arith.cmpi eq, %ty, %c0 : i64
    return %r : i1
  }
  // Copies a record's head to out with atomic word loads (pinned holders
  // read without the lock).
  func.func private @hcopy(%rec: !llvm.ptr, %out: !llvm.ptr) {
    %hd = layout.addr %rec, @hrec::@head : !llvm.ptr
    %s = layout.load %hd, @ohead::@size atomic monotonic : !llvm.ptr -> i64
    %m = layout.load %hd, @ohead::@mtime atomic monotonic : !llvm.ptr -> i64
    %k = layout.load %hd, @ohead::@kind atomic monotonic : !llvm.ptr -> i64
    %b = layout.load %hd, @ohead::@birth atomic monotonic : !llvm.ptr -> i64
    layout.store %s, %out, @ohead::@size : i64, !llvm.ptr
    layout.store %m, %out, @ohead::@mtime : i64, !llvm.ptr
    layout.store %k, %out, @ohead::@kind : i64, !llvm.ptr
    layout.store %b, %out, @ohead::@birth : i64, !llvm.ptr
    return
  }
  // Overwrites a record's head with atomic word stores (shard lock held).
  func.func private @hset(%rec: !llvm.ptr, %hv: !llvm.ptr) {
    %hd = layout.addr %rec, @hrec::@head : !llvm.ptr
    %s = layout.load %hv, @ohead::@size : !llvm.ptr -> i64
    %m = layout.load %hv, @ohead::@mtime : !llvm.ptr -> i64
    %k = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
    %b = layout.load %hv, @ohead::@birth : !llvm.ptr -> i64
    layout.store %s, %hd, @ohead::@size atomic monotonic : i64, !llvm.ptr
    layout.store %m, %hd, @ohead::@mtime atomic monotonic : i64, !llvm.ptr
    layout.store %k, %hd, @ohead::@kind atomic monotonic : i64, !llvm.ptr
    layout.store %b, %hd, @ohead::@birth atomic monotonic : i64, !llvm.ptr
    return
  }

  func.func @st_head_get(%sh: !llvm.ptr, %oid: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %tab = func.call @htab(%sh) : (!llvm.ptr) -> !llvm.ptr
    %notab = llvm.icmp "eq" %tab, %z : !llvm.ptr
    %rec = scf.if %notab -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %x = func.call @hfind(%tab, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    %miss = llvm.icmp "eq" %rec, %z : !llvm.ptr
    %r = scf.if %miss -> (i64) {
      %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %g = llvm.call @bpt_get(%t, %oid, %c0, %live, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      scf.if %notab {
      } else {
        %ms = layout.load %tab, @htab::@misses : !llvm.ptr -> i64
        %ms1 = arith.addi %ms, %c1 : i64
        layout.store %ms1, %tab, @htab::@misses : i64, !llvm.ptr
        %found = arith.cmpi eq, %g, %c1 : i64
        %obj = func.call @is_obj(%out) : (!llvm.ptr) -> i1
        %ins = arith.andi %found, %obj : i1
        scf.if %ins {
          %n = func.call @hinsert(%tab, %oid, %out) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
        }
      }
      scf.yield %g : i64
    } else {
      func.call @hcopy(%rec, %out) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %c1, %rec, @hrec::@ref : i64, !llvm.ptr
      %hs = layout.load %tab, @htab::@hits : !llvm.ptr -> i64
      %hs1 = arith.addi %hs, %c1 : i64
      layout.store %hs1, %tab, @htab::@hits : i64, !llvm.ptr
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  func.func @st_head_put(%sh: !llvm.ptr, %oid: i64, %hv: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %live = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.call @bpt_put(%t, %oid, %c0, %live, %hv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %p, %c0 : i64
    scf.if %ok {
      %tab = func.call @htab(%sh) : (!llvm.ptr) -> !llvm.ptr
      %notab = llvm.icmp "eq" %tab, %z : !llvm.ptr
      scf.if %notab {
      } else {
        %rec = func.call @hfind(%tab, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
        %none = llvm.icmp "eq" %rec, %z : !llvm.ptr
        %obj = func.call @is_obj(%hv) : (!llvm.ptr) -> i1
        scf.if %none {
          scf.if %obj {
            %n = func.call @hinsert(%tab, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
          }
        } else {
          scf.if %obj {
            func.call @hset(%rec, %hv) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            func.call @hdrop(%tab, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
          }
        }
      }
    }
    return %p : i64
  }

  func.func @st_head_del(%sh: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %d = llvm.call @bpt_del(%t, %oid, %c0, %live) : (!llvm.ptr, i64, i64, i64) -> i64
    %gone = arith.cmpi eq, %d, %c1 : i64
    %tab = layout.load %sh, @shard::@heads : !llvm.ptr -> !llvm.ptr
    %hastab = llvm.icmp "ne" %tab, %z : !llvm.ptr
    %go = arith.andi %gone, %hastab : i1
    scf.if %go {
      %rec = func.call @hfind(%tab, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %rec, %z : !llvm.ptr
      scf.if %has {
        func.call @hdrop(%tab, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return %d : i64
  }

  func.func @st_head_note(%sh: !llvm.ptr, %oid: i64, %what: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %tab = layout.load %sh, @shard::@heads : !llvm.ptr -> !llvm.ptr
    %hastab = llvm.icmp "ne" %tab, %z : !llvm.ptr
    %rec = scf.if %hastab -> (!llvm.ptr) {
      %x = func.call @hfind(%tab, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %has = llvm.icmp "ne" %rec, %z : !llvm.ptr
    %wantout = llvm.icmp "ne" %out, %z : !llvm.ptr
    scf.if %has {
      %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
      %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
      %t0 = layout.load %rec, @hrec::@tdecay : !llvm.ptr -> i64
      %half = layout.constant @FREQ_HALF_NS
      %age = arith.subi %now, %t0 : i64
      %nh0 = arith.divui %age, %half : i64
      // At most 32 halvings matter (counts are far below 2^32).
      %nh = arith.minui %nh0, %c32 : i64
      %rd0 = layout.load %rec, @hrec::@reads : !llvm.ptr -> i64
      %wr0 = layout.load %rec, @hrec::@writes : !llvm.ptr -> i64
      %rd1 = arith.shrui %rd0, %nh : i64
      %wr1 = arith.shrui %wr0, %nh : i64
      %step = arith.muli %nh, %half : i64
      %t1 = arith.addi %t0, %step : i64
      %fresh = arith.cmpi eq, %t0, %c0 : i64
      %t2 = arith.select %fresh, %now, %t1 : i64
      %isw = arith.cmpi eq, %what, %c1 : i64
      %rinc = arith.select %isw, %c0, %c1 : i64
      %winc = arith.select %isw, %c1, %c0 : i64
      %rd = arith.addi %rd1, %rinc : i64
      %wr = arith.addi %wr1, %winc : i64
      layout.store %rd, %rec, @hrec::@reads : i64, !llvm.ptr
      layout.store %wr, %rec, @hrec::@writes : i64, !llvm.ptr
      layout.store %t2, %rec, @hrec::@tdecay : i64, !llvm.ptr
      scf.if %wantout {
        llvm.store %rd, %out : i64, !llvm.ptr
        %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %wr, %o1 : i64, !llvm.ptr
      }
    } else {
      scf.if %wantout {
        llvm.store %c0, %out : i64, !llvm.ptr
        %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %c0, %o1 : i64, !llvm.ptr
      }
    }
    return %has : i1
  }

  func.func @st_heads_free(%sh: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %tab = layout.load %sh, @shard::@heads : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %tab, %z : !llvm.ptr
    scf.if %has {
      %ring = layout.addr %tab, @htab::@ring : !llvm.ptr
      %w = scf.while (%go = %has) : (i1) -> i1 {
        scf.condition(%go) %go : i1
      } do {
      ^bb0(%g: i1):
        %rec = llvm.call @il_pop(%ring) : (!llvm.ptr) -> !llvm.ptr
        %more = llvm.icmp "ne" %rec, %z : !llvm.ptr
        scf.if %more {
          llvm.call @free(%rec) : (!llvm.ptr) -> ()
        }
        scf.yield %more : i1
      }
      %m = layout.load %tab, @htab::@map : !llvm.ptr -> !llvm.ptr
      llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
      llvm.call @free(%tab) : (!llvm.ptr) -> ()
      layout.store %z, %sh, @shard::@heads : !llvm.ptr, !llvm.ptr
    }
    return
  }

  func.func @st_heads_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %tab = layout.load %sh, @shard::@heads : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %tab, %z : !llvm.ptr
      %v = scf.if %has -> (i64) {
        %ki = arith.index_cast %k : i64 to index
        %x = scf.index_switch %ki -> i64
        case 0 {
          %y = layout.load %tab, @htab::@n : !llvm.ptr -> i64
          scf.yield %y : i64
        }
        case 1 {
          %y = layout.load %tab, @htab::@hits : !llvm.ptr -> i64
          scf.yield %y : i64
        }
        default {
          %y = layout.load %tab, @htab::@misses : !llvm.ptr -> i64
          scf.yield %y : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %a2 = arith.addi %acc, %v : i64
      scf.yield %a2 : i64
    }
    return %sum : i64
  }

  func.func @obj_head_pin(%s: !llvm.ptr, %oid: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %shard = arith.shrui %oid, %c56 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %shard, %n : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
      %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %g = func.call @st_head_get(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %found = arith.cmpi eq, %g, %c1 : i64
      %obj = func.call @is_obj(%hv) : (!llvm.ptr) -> i1
      %live = arith.andi %found, %obj : i1
      %rec = scf.if %live -> (!llvm.ptr) {
        %tab = layout.load %sh, @shard::@heads : !llvm.ptr -> !llvm.ptr
        %hastab = llvm.icmp "ne" %tab, %z : !llvm.ptr
        %x = scf.if %hastab -> (!llvm.ptr) {
          %y = func.call @hfind(%tab, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.yield %y : !llvm.ptr
        } else {
          scf.yield %z : !llvm.ptr
        }
        %has = llvm.icmp "ne" %x, %z : !llvm.ptr
        scf.if %has {
          %p = layout.load %x, @hrec::@pins : !llvm.ptr -> i64
          %p1 = arith.addi %p, %c1 : i64
          layout.store %p1, %x, @hrec::@pins : i64, !llvm.ptr
        }
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      scf.yield %rec : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @obj_head_unpin(%s: !llvm.ptr, %rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %oid = layout.load %rec, @hrec::@oid : !llvm.ptr -> i64
    %shard = arith.shrui %oid, %c56 : i64
    %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %p = layout.load %rec, @hrec::@pins : !llvm.ptr -> i64
    %p1 = arith.subi %p, %c1 : i64
    layout.store %p1, %rec, @hrec::@pins : i64, !llvm.ptr
    %dead = layout.load %rec, @hrec::@dead : !llvm.ptr -> i64
    %isdead = arith.cmpi ne, %dead, %c0 : i64
    %last = arith.cmpi eq, %p1, %c0 : i64
    %free = arith.andi %isdead, %last : i1
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    scf.if %free {
      llvm.call @free(%rec) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @obj_head_size(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %dead = layout.load %rec, @hrec::@dead atomic acquire : !llvm.ptr -> i64
    %isdead = arith.cmpi ne, %dead, %c0 : i64
    %hd = layout.addr %rec, @hrec::@head : !llvm.ptr
    %sz = layout.load %hd, @ohead::@size atomic monotonic : !llvm.ptr -> i64
    %r = arith.select %isdead, %enoent, %sz : i64
    return %r : i64
  }
}
