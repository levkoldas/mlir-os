// Resident name index (spec §12.3: "use ART as the general starting
// layout for hot mutable string indexes in RAM where prefix queries
// matter ... a small collection should remain a small vector until growth
// justifies a larger structure").
//
// The folder view (store/view.mlir) keeps the entries of directory d in
// the name tree of d's shard (d >> 56).  This module mirrors, in RAM, the
// directories that were looked up or listed, and those a mount preloads:
// a mirrored directory holds all its entries (it is loaded with one range
// scan of its key range, @NAMES_LOAD_BATCH entries per shard-lock hold),
// so lookups, negative lookups and prefix listings of it are answered
// without touching the tree.  A directory starts as a
// sorted vector of at most @NDIR_VEC (16) entries (binary search with
// memcmp; one cache-resident array, the representation small directories
// keep) and is promoted to an Adaptive Radix Tree (lib/container/art.mlir;
// Leis, Kemper, Neumann, ICDE 2013) when an insert would exceed it; it
// stays an ART until evicted.  Directory records are found through a
// Swiss-table hash map (lib/container/hashmap.mlir) by directory id.
// Every shard has its own mirror (@resid::@names[shard]: table, SIEVE
// ring, counters, its share @NAMES_MAX / shards of the resident entries),
// so directories of different shards are looked up, updated and loaded
// under different locks, in parallel.
//
// Coherence: a shard's mirror and its name tree are guarded by the shard's
// lock.  The tree is authoritative; every view update changes the tree first and
// mirrors the result under the same lock hold only when the tree update
// succeeded (st_names_put / st_names_del), as store/heads.mlir does for
// object heads.  A mirror update that fails (no memory) drops the whole
// directory, so a resident directory is always complete.  While a load
// runs (between batches the lock is released) the record is in the table
// as @NDIR_LOADING: concurrent updates apply to it, lookups of it read the
// tree, and the next batch continues after the last key copied, so the
// finished record equals the tree.  Only directory key ranges are
// mirrored: origin keys (store/origin.mlir) start with a tag byte that no
// directory id starts with.  Name entries are not versioned, so snapshots
// never change them.
//
// Mount preload: each shard's mount task (store/store_sb.mlir mount_shard,
// one parallel loop iteration per shard) scans the directory key range of
// its name tree once, in key order, and mirrors whole directories until
// the next one would exceed the shard's share; the rest load on first use.
// The preload is a warm cache: out of memory ends it early (those
// directories load on demand), a tree read error fails the mount.
//
// Replacement: at most @NAMES_MAX / shards resident entries per shard,
// evicted a whole directory at a time by SIEVE (Zhang et al., NSDI 2024;
// as store/heads.mlir): a use sets the directory's reference bit, the
// hand sweeps from where it stopped towards the newest directory, clears
// bits and evicts unreferenced directories, which leaves retained ones in
// place (test_store_names_policy, directory misses per 10000 lookups
// against the CLOCK it replaced: Zipf 3656 -> 3526, with sequential passes
// 4007 -> 3880).  A directory larger than the cap is never
// mirrored (its load is abandoned; the view reads the tree).
//
// Store-internal API (st = mounted store; dir a directory id whose shard
// dir >> 56 exists; "locked": that shard's lock held):
//   st_resid_init(st) -> 0 | -ENOMEM  (st_create; also the tracing
//       collection's RAM state, store/gc.mlir)    st_resid_free(st)
//   st_names_get(st, dir, name, n, count) -> oid | -ENOENT | -EAGAIN (not
//       resident)  (locked); count: note a hit or a miss
//   st_names_put(st, dir, name, n, oid), st_names_del(st, dir, name, n),
//       st_names_drop(st, dir)  (locked) after the tree changed
//   st_names_load(st, dir) -> 0 resident | -EAGAIN (another task loads it,
//       or too large) | -ENOMEM | err from the tree  (takes the lock)
//   st_names_batch(st, dir, lo, lolen, skip, pfx, ents, max) -> n | -EAGAIN
//       (locked): up to max @view_ent entries of a resident directory in
//       name order, names >= lo (> lo when skip) that start with
//       lo[0, pfx)
//   st_names_preload(st, shard) -> 0 | err from the tree  (mount, takes the
//       lock)
//   st_names_stat(st, k) -> 0 hits 1 misses 2 promotions, summed over the
//       shards (store_stat 42-44)
// Complexity (k = name length, n entries of the directory): get, put and
// del O(log 16) comparisons while small, O(k) ART steps after promotion;
// load O(n) plus the tree scan; preload O(m) for the m entries it mirrors
// plus the scan; batch O(k + m) for m entries; eviction O(1) amortised per
// directory.  Space: 184 bytes per directory, 16 + k bytes per
// small-vector entry or ART leaf plus the ART's inner nodes, 128 bytes per
// shard.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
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
  llvm.func @art_new() -> !llvm.ptr
  llvm.func @art_free(!llvm.ptr)
  llvm.func @art_put(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @art_get(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @art_del(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @art_scan(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_vscan(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @st_pager_init(!llvm.ptr)
  llvm.func @st_pager_begin(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @st_pager_end(!llvm.ptr)
  llvm.func @st_pager_missed(!llvm.ptr) -> i1
  llvm.func @st_pager_fill(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_pager_free(!llvm.ptr)
  llvm.func @st_gc_free(!llvm.ptr)
  llvm.func @store_shards(!llvm.ptr) -> i64

  // The mirror of a shard.
  func.func private @smir(%s: !llvm.ptr, %shard: i64) -> !llvm.ptr {
    %r = layout.load %s, @store::@resid : !llvm.ptr -> !llvm.ptr
    %m = layout.addr %r, @resid::@names[%shard] : !llvm.ptr
    return %m : !llvm.ptr
  }
  // The mirror of a directory's shard.
  func.func private @mir(%s: !llvm.ptr, %dir: i64) -> !llvm.ptr {
    %c56 = arith.constant 56 : i64
    %sh = arith.shrui %dir, %c56 : i64
    %m = func.call @smir(%s, %sh) : (!llvm.ptr, i64) -> !llvm.ptr
    return %m : !llvm.ptr
  }
  // memcmp order of (a, al) and (b, bl): < 0, 0, > 0.
  func.func private @kcmp(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %m = arith.minui %al, %bl : i64
    %c = llvm.call @memcmp(%a, %b, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %c64 = arith.extsi %c : i32 to i64
    %lt = arith.cmpi ult, %al, %bl : i64
    %gt = arith.cmpi ugt, %al, %bl : i64
    %l0 = arith.select %gt, %c1, %c0 : i64
    %l = arith.select %lt, %cm1, %l0 : i64
    %same = arith.cmpi eq, %c64, %c0 : i64
    %r = arith.select %same, %l, %c64 : i64
    return %r : i64
  }
  func.func private @ename(%e: !llvm.ptr) -> !llvm.ptr {
    %r = llvm.getelementptr %e[16] : (!llvm.ptr) -> !llvm.ptr, i8
    return %r : !llvm.ptr
  }
  func.func private @vslot(%rec: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %rec, @ndir::@vec[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @vent(%rec: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = func.call @vslot(%rec, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.load %p : !llvm.ptr -> !llvm.ptr
    return %e : !llvm.ptr
  }
  // Entry e against (name, n).
  func.func private @ecmp(%e: !llvm.ptr, %name: !llvm.ptr, %n: i64) -> i64 {
    %el = layout.load %e, @nent::@len : !llvm.ptr -> i64
    %ep = func.call @ename(%e) : (!llvm.ptr) -> !llvm.ptr
    %c = func.call @kcmp(%ep, %el, %name, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %c : i64
  }
  // Small vector: the first index whose name is >= (name, n), and whether
  // it equals it.
  func.func private @vlower(%rec: !llvm.ptr, %name: !llvm.ptr, %n: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cnt = layout.load %rec, @ndir::@n : !llvm.ptr -> i64
    %w:2 = scf.while (%lo = %c0, %hi = %cnt) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi ult, %lo, %hi : i64
      scf.condition(%go) %lo, %hi : i64, i64
    } do {
    ^bb0(%lo1: i64, %hi1: i64):
      %s = arith.addi %lo1, %hi1 : i64
      %mid = arith.shrui %s, %c1 : i64
      %e = func.call @vent(%rec, %mid) : (!llvm.ptr, i64) -> !llvm.ptr
      %c = func.call @ecmp(%e, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %below = arith.cmpi slt, %c, %c0 : i64
      %mid1 = arith.addi %mid, %c1 : i64
      %nlo = arith.select %below, %mid1, %lo1 : i64
      %nhi = arith.select %below, %hi1, %mid : i64
      scf.yield %nlo, %nhi : i64, i64
    }
    %in = arith.cmpi ult, %w#0, %cnt : i64
    %eq = scf.if %in -> (i1) {
      %e = func.call @vent(%rec, %w#0) : (!llvm.ptr, i64) -> !llvm.ptr
      %c = func.call @ecmp(%e, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %z = arith.cmpi eq, %c, %c0 : i64
      scf.yield %z : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %w#0, %eq : i64, i1
  }

  // ---- one directory --------------------------------------------------------
  func.func private @dget(%rec: !llvm.ptr, %name: !llvm.ptr, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %rec, @ndir::@art : !llvm.ptr -> !llvm.ptr
    %big = llvm.icmp "ne" %t, %z : !llvm.ptr
    %r = scf.if %big -> (i64) {
      %ob = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %g = llvm.call @art_get(%t, %name, %n, %ob) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %o = llvm.load %ob : !llvm.ptr -> i64
      %f = arith.cmpi eq, %g, %c1 : i64
      %x = arith.select %f, %o, %enoent : i64
      scf.yield %x : i64
    } else {
      %i, %f = func.call @vlower(%rec, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i1)
      %x = scf.if %f -> (i64) {
        %e = func.call @vent(%rec, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %o = layout.load %e, @nent::@oid : !llvm.ptr -> i64
        scf.yield %o : i64
      } else {
        scf.yield %enoent : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @add_entries(%m: !llvm.ptr, %rec: !llvm.ptr, %k: i64) {
    %n = layout.load %rec, @ndir::@n : !llvm.ptr -> i64
    %n1 = arith.addi %n, %k : i64
    layout.store %n1, %rec, @ndir::@n : i64, !llvm.ptr
    %e = layout.load %m, @nmirror::@entries : !llvm.ptr -> i64
    %e1 = arith.addi %e, %k : i64
    layout.store %e1, %m, @nmirror::@entries : i64, !llvm.ptr
    return
  }
  // A new small-vector entry; null when out of memory.
  func.func private @mkent(%name: !llvm.ptr, %n: i64, %oid: i64) -> !llvm.ptr {
    %c16 = arith.constant 16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = arith.addi %n, %c16 : i64
    %e = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %e, %z : !llvm.ptr
    scf.if %ok {
      layout.store %oid, %e, @nent::@oid : i64, !llvm.ptr
      layout.store %n, %e, @nent::@len : i64, !llvm.ptr
      %p = func.call @ename(%e) : (!llvm.ptr) -> !llvm.ptr
      %c = llvm.call @memcpy(%p, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %e : !llvm.ptr
  }
  // The small vector's entries and (name, oid) in a new ART: the tree, or
  // null when out of memory (vector unchanged).
  func.func private @promote(%rec: !llvm.ptr, %name: !llvm.ptr, %n: i64, %oid: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @art_new() : () -> !llvm.ptr
    %ok = llvm.icmp "ne" %t, %z : !llvm.ptr
    %r = scf.if %ok -> (!llvm.ptr) {
      %cnt = layout.load %rec, @ndir::@n : !llvm.ptr -> i64
      %bad = scf.for %i = %c0 to %cnt step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %e = func.call @vent(%rec, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %el = layout.load %e, @nent::@len : !llvm.ptr -> i64
        %eo = layout.load %e, @nent::@oid : !llvm.ptr -> i64
        %ep = func.call @ename(%e) : (!llvm.ptr) -> !llvm.ptr
        %p = llvm.call @art_put(%t, %ep, %el, %eo) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %b2 = arith.minsi %b, %p : i64
        scf.yield %b2 : i64
      }
      %p = llvm.call @art_put(%t, %name, %n, %oid) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %b3 = arith.minsi %bad, %p : i64
      %fail = arith.cmpi slt, %b3, %c0 : i64
      %x = scf.if %fail -> (!llvm.ptr) {
        llvm.call @art_free(%t) : (!llvm.ptr) -> ()
        scf.yield %z : !llvm.ptr
      } else {
        scf.for %i = %c0 to %cnt step %c1 : i64 {
          %e = func.call @vent(%rec, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%e) : (!llvm.ptr) -> ()
        }
        scf.yield %t : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Inserts or replaces (name, n) -> oid: 0 | -ENOMEM (unchanged).
  func.func private @dput(%m: !llvm.ptr, %rec: !llvm.ptr, %name: !llvm.ptr, %n: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %rec, @ndir::@art : !llvm.ptr -> !llvm.ptr
    %big = llvm.icmp "ne" %t, %z : !llvm.ptr
    %r = scf.if %big -> (i64) {
      %p = llvm.call @art_put(%t, %name, %n, %oid) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %new = arith.cmpi eq, %p, %c0 : i64
      scf.if %new {
        func.call @add_entries(%m, %rec, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      %bad = arith.cmpi slt, %p, %c0 : i64
      %x = arith.select %bad, %p, %c0 : i64
      scf.yield %x : i64
    } else {
      %i, %f = func.call @vlower(%rec, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i1)
      %x = scf.if %f -> (i64) {
        %e = func.call @vent(%rec, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %oid, %e, @nent::@oid : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        %cnt = layout.load %rec, @ndir::@n : !llvm.ptr -> i64
        %cap = layout.constant @NDIR_VEC
        %room = arith.cmpi ult, %cnt, %cap : i64
        %y = scf.if %room -> (i64) {
          %e = func.call @mkent(%name, %n, %oid) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %eok = llvm.icmp "ne" %e, %z : !llvm.ptr
          %w = scf.if %eok -> (i64) {
            %src = func.call @vslot(%rec, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %i1 = arith.addi %i, %c1 : i64
            %dst = func.call @vslot(%rec, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
            %mv = arith.subi %cnt, %i : i64
            %mvb = arith.muli %mv, %c8 : i64
            %mm = llvm.call @memmove(%dst, %src, %mvb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            llvm.store %e, %src : !llvm.ptr, !llvm.ptr
            func.call @add_entries(%m, %rec, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            scf.yield %c0 : i64
          } else {
            scf.yield %enomem : i64
          }
          scf.yield %w : i64
        } else {
          %nt = func.call @promote(%rec, %name, %n, %oid) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
          %tok = llvm.icmp "ne" %nt, %z : !llvm.ptr
          %w = scf.if %tok -> (i64) {
            layout.store %nt, %rec, @ndir::@art : !llvm.ptr, !llvm.ptr
            func.call @add_entries(%m, %rec, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %pr = layout.load %m, @nmirror::@promotions : !llvm.ptr -> i64
            %pr1 = arith.addi %pr, %c1 : i64
            layout.store %pr1, %m, @nmirror::@promotions : i64, !llvm.ptr
            scf.yield %c0 : i64
          } else {
            scf.yield %enomem : i64
          }
          scf.yield %w : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @ddel(%m: !llvm.ptr, %rec: !llvm.ptr, %name: !llvm.ptr, %n: i64) {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %rec, @ndir::@art : !llvm.ptr -> !llvm.ptr
    %big = llvm.icmp "ne" %t, %z : !llvm.ptr
    scf.if %big {
      %d = llvm.call @art_del(%t, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %gone = arith.cmpi eq, %d, %c1 : i64
      scf.if %gone {
        func.call @add_entries(%m, %rec, %cm1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
    } else {
      %i, %f = func.call @vlower(%rec, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i1)
      scf.if %f {
        %e = func.call @vent(%rec, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @free(%e) : (!llvm.ptr) -> ()
        %cnt = layout.load %rec, @ndir::@n : !llvm.ptr -> i64
        %dst = func.call @vslot(%rec, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %i1 = arith.addi %i, %c1 : i64
        %src = func.call @vslot(%rec, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
        %mv0 = arith.subi %cnt, %i : i64
        %mv = arith.subi %mv0, %c1 : i64
        %mvb = arith.muli %mv, %c8 : i64
        %mm = llvm.call @memmove(%dst, %src, %mvb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        func.call @add_entries(%m, %rec, %cm1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    return
  }
  // Frees the record's entries.
  func.func private @dclear(%m: !llvm.ptr, %rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %rec, @ndir::@art : !llvm.ptr -> !llvm.ptr
    %big = llvm.icmp "ne" %t, %z : !llvm.ptr
    %cnt = layout.load %rec, @ndir::@n : !llvm.ptr -> i64
    scf.if %big {
      llvm.call @art_free(%t) : (!llvm.ptr) -> ()
      layout.store %z, %rec, @ndir::@art : !llvm.ptr, !llvm.ptr
    } else {
      scf.for %i = %c0 to %cnt step %c1 : i64 {
        %e = func.call @vent(%rec, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @free(%e) : (!llvm.ptr) -> ()
      }
    }
    %neg = arith.subi %c0, %cnt : i64
    func.call @add_entries(%m, %rec, %neg) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  // Takes the record out of the table and the ring.
  func.func private @dunlink(%m: !llvm.ptr, %rec: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %map = layout.load %m, @nmirror::@dirs : !llvm.ptr -> !llvm.ptr
    %dir = layout.load %rec, @ndir::@dir : !llvm.ptr -> i64
    %d = llvm.call @hm_del(%map, %dir) : (!llvm.ptr, i64) -> i64
    // The hand moves past a directory that leaves.
    %ring = layout.addr %m, @nmirror::@ring : !llvm.ptr
    %hand = layout.load %m, @nmirror::@hand : !llvm.ptr -> !llvm.ptr
    %at = llvm.icmp "eq" %hand, %rec : !llvm.ptr
    scf.if %at {
      %nx = llvm.call @il_next(%ring, %rec) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      layout.store %nx, %m, @nmirror::@hand : !llvm.ptr, !llvm.ptr
    }
    llvm.call @il_remove(%rec) : (!llvm.ptr) -> ()
    %n = layout.load %m, @nmirror::@ndirs : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %m, @nmirror::@ndirs : i64, !llvm.ptr
    return
  }
  // Drops a directory; a loading record is left to its loader (dead).
  func.func private @ddrop(%m: !llvm.ptr, %rec: !llvm.ptr) {
    func.call @dclear(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @dunlink(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    %st = layout.load %rec, @ndir::@state : !llvm.ptr -> i64
    %ld = layout.constant @NDIR_LOADING
    %loading = arith.cmpi eq, %st, %ld : i64
    scf.if %loading {
      %dead = layout.constant @NDIR_DEAD
      layout.store %dead, %rec, @ndir::@state : i64, !llvm.ptr
    } else {
      llvm.call @free(%rec) : (!llvm.ptr) -> ()
    }
    return
  }
  // The loader's own record, abandoned.
  func.func private @dabort(%m: !llvm.ptr, %rec: !llvm.ptr) {
    func.call @dclear(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @dunlink(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    return
  }
  func.func private @dfind(%m: !llvm.ptr, %dir: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %map = layout.load %m, @nmirror::@dirs : !llvm.ptr -> !llvm.ptr
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %g = llvm.call @hm_get(%map, %dir, %slot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi eq, %g, %c1 : i64
    %v = llvm.load %slot : !llvm.ptr -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    %r = arith.select %hit, %p, %z : !llvm.ptr
    return %r : !llvm.ptr
  }
  // A new loading record for dir; null when out of memory.
  func.func private @dnew(%m: !llvm.ptr, %dir: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @ndir
    %rec = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %rec, %z : !llvm.ptr
    %r = scf.if %ok -> (!llvm.ptr) {
      layout.store %dir, %rec, @ndir::@dir : i64, !llvm.ptr
      %ld = layout.constant @NDIR_LOADING
      layout.store %ld, %rec, @ndir::@state : i64, !llvm.ptr
      %map = layout.load %m, @nmirror::@dirs : !llvm.ptr -> !llvm.ptr
      %pv = llvm.ptrtoint %rec : !llvm.ptr to i64
      %p = llvm.call @hm_put(%map, %dir, %pv) : (!llvm.ptr, i64, i64) -> i64
      %pok = arith.cmpi sge, %p, %c0 : i64
      %x = scf.if %pok -> (!llvm.ptr) {
        %ring = layout.addr %m, @nmirror::@ring : !llvm.ptr
        llvm.call @il_push_back(%ring, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
        %n = layout.load %m, @nmirror::@ndirs : !llvm.ptr -> i64
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %m, @nmirror::@ndirs : i64, !llvm.ptr
        scf.yield %rec : !llvm.ptr
      } else {
        llvm.call @free(%rec) : (!llvm.ptr) -> ()
        scf.yield %z : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // SIEVE sweep: evicts unreferenced complete directories other than keep
  // until the entries fit the mirror's cap (or every candidate was
  // spared).  The hand continues from where the last sweep stopped
  // towards the newest directory, wrapping to the oldest; a spared
  // directory keeps its place and loses its reference bit.
  func.func private @evict(%m: !llvm.ptr, %keep: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %max = layout.load %m, @nmirror::@cap : !llvm.ptr -> i64
    %done = layout.constant @NDIR_COMPLETE
    %ring = layout.addr %m, @nmirror::@ring : !llvm.ptr
    %nd = layout.load %m, @nmirror::@ndirs : !llvm.ptr -> i64
    %steps0 = arith.muli %nd, %c2 : i64
    %steps = arith.addi %steps0, %c1 : i64
    %h0 = layout.load %m, @nmirror::@hand : !llvm.ptr -> !llvm.ptr
    %e:2 = scf.while (%i = %c0, %cur = %h0) : (i64, !llvm.ptr) -> (i64, !llvm.ptr) {
      %ents = layout.load %m, @nmirror::@entries : !llvm.ptr -> i64
      %over = arith.cmpi ugt, %ents, %max : i64
      %more = arith.cmpi ult, %i, %steps : i64
      %go = arith.andi %over, %more : i1
      scf.condition(%go) %i, %cur : i64, !llvm.ptr
    } do {
    ^bb0(%i1: i64, %cur1: !llvm.ptr):
      %wrap = llvm.icmp "eq" %cur1, %z : !llvm.ptr
      %rec = scf.if %wrap -> (!llvm.ptr) {
        %first = llvm.call @il_first(%ring) : (!llvm.ptr) -> !llvm.ptr
        scf.yield %first : !llvm.ptr
      } else {
        scf.yield %cur1 : !llvm.ptr
      }
      %none = llvm.icmp "eq" %rec, %z : !llvm.ptr
      %next:2 = scf.if %none -> (i64, !llvm.ptr) {
        scf.yield %steps, %z : i64, !llvm.ptr
      } else {
        %nx = llvm.call @il_next(%ring, %rec) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %st = layout.load %rec, @ndir::@state : !llvm.ptr -> i64
        %ref = layout.load %rec, @ndir::@ref : !llvm.ptr -> i64
        %iskeep = llvm.icmp "eq" %rec, %keep : !llvm.ptr
        %complete = arith.cmpi eq, %st, %done : i64
        %refd = arith.cmpi ne, %ref, %c0 : i64
        %busy = arith.cmpi ne, %st, %done : i64
        %s1 = arith.ori %iskeep, %busy : i1
        %spare = arith.ori %s1, %refd : i1
        scf.if %spare {
          scf.if %complete {
            layout.store %c0, %rec, @ndir::@ref : i64, !llvm.ptr
          }
        } else {
          func.call @ddrop(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %i2 = arith.addi %i1, %c1 : i64
        scf.yield %i2, %nx : i64, !llvm.ptr
      }
      scf.yield %next#0, %next#1 : i64, !llvm.ptr
    }
    layout.store %e#1, %m, @nmirror::@hand : !llvm.ptr, !llvm.ptr
    return
  }

  // ---- store-internal API ---------------------------------------------------
  // Frees a shard mirror's directories and table (null table: never made).
  func.func private @mfree(%m: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %ring = layout.addr %m, @nmirror::@ring : !llvm.ptr
    scf.while : () -> () {
      %rec = llvm.call @il_pop(%ring) : (!llvm.ptr) -> !llvm.ptr
      %more = llvm.icmp "ne" %rec, %z : !llvm.ptr
      scf.if %more {
        func.call @dclear(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
        llvm.call @free(%rec) : (!llvm.ptr) -> ()
      }
      scf.condition(%more)
    } do {
      scf.yield
    }
    layout.store %z, %m, @nmirror::@hand : !llvm.ptr, !llvm.ptr
    %map = layout.load %m, @nmirror::@dirs : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %map, %z : !llvm.ptr
    scf.if %has {
      llvm.call @hm_destroy(%map) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func @st_resid_init(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @resid
    %r = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %b1 = llvm.icmp "eq" %r, %z : !llvm.ptr
    %x = scf.if %b1 -> (i64) {
      scf.yield %enomem : i64
    } else {
      %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
      %all = layout.constant @NAMES_MAX
      %cap = arith.divui %all, %ns : i64
      %bad = scf.for %i = %c0 to %ns step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %m = layout.addr %r, @resid::@names[%i] : !llvm.ptr
        %map = llvm.call @hm_create(%c64) : (i64) -> !llvm.ptr
        layout.store %map, %m, @nmirror::@dirs : !llvm.ptr, !llvm.ptr
        layout.store %cap, %m, @nmirror::@cap : i64, !llvm.ptr
        %none = llvm.icmp "eq" %map, %z : !llvm.ptr
        %b2 = arith.select %none, %c1, %b : i64
        scf.yield %b2 : i64
      }
      %failed = arith.cmpi ne, %bad, %c0 : i64
      %y = scf.if %failed -> (i64) {
        scf.for %i = %c0 to %ns step %c1 : i64 {
          %m = layout.addr %r, @resid::@names[%i] : !llvm.ptr
          func.call @mfree(%m) : (!llvm.ptr) -> ()
        }
        llvm.call @free(%r) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      } else {
        layout.store %r, %s, @store::@resid : !llvm.ptr, !llvm.ptr
        scf.yield %c0 : i64
      }
      scf.yield %y : i64
    }
    return %x : i64
  }
  func.func @st_resid_free(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r = layout.load %s, @store::@resid : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %r, %z : !llvm.ptr
    scf.if %has {
      %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
      scf.for %i = %c0 to %ns step %c1 : i64 {
        %m = layout.addr %r, @resid::@names[%i] : !llvm.ptr
        func.call @mfree(%m) : (!llvm.ptr) -> ()
      }
      llvm.call @st_gc_free(%s) : (!llvm.ptr) -> ()
      llvm.call @free(%r) : (!llvm.ptr) -> ()
      layout.store %z, %s, @store::@resid : !llvm.ptr, !llvm.ptr
    }
    return
  }
  func.func @st_names_get(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64, %count: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @mir(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %rec = func.call @dfind(%m, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %rec, %z : !llvm.ptr
    %ok = scf.if %has -> (i1) {
      %st = layout.load %rec, @ndir::@state : !llvm.ptr -> i64
      %done = layout.constant @NDIR_COMPLETE
      %c = arith.cmpi eq, %st, %done : i64
      scf.yield %c : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %ok -> (i64) {
      layout.store %c1, %rec, @ndir::@ref : i64, !llvm.ptr
      %o = func.call @dget(%rec, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %o : i64
    } else {
      scf.yield %eagain : i64
    }
    scf.if %count {
      %h = layout.load %m, @nmirror::@hits : !llvm.ptr -> i64
      %ms = layout.load %m, @nmirror::@misses : !llvm.ptr -> i64
      %h1 = arith.addi %h, %c1 : i64
      %ms1 = arith.addi %ms, %c1 : i64
      %h2 = arith.select %ok, %h1, %h : i64
      %ms2 = arith.select %ok, %ms, %ms1 : i64
      layout.store %h2, %m, @nmirror::@hits : i64, !llvm.ptr
      layout.store %ms2, %m, @nmirror::@misses : i64, !llvm.ptr
    }
    return %r : i64
  }
  func.func @st_names_put(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64, %oid: i64) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @mir(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %max = layout.load %m, @nmirror::@cap : !llvm.ptr -> i64
    %rec = func.call @dfind(%m, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %rec, %z : !llvm.ptr
    scf.if %has {
      %p = func.call @dput(%m, %rec, %name, %n, %oid) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %bad = arith.cmpi slt, %p, %c0 : i64
      scf.if %bad {
        func.call @ddrop(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        func.call @evict(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
        %ents = layout.load %m, @nmirror::@entries : !llvm.ptr -> i64
        %over = arith.cmpi ugt, %ents, %max : i64
        scf.if %over {
          func.call @ddrop(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }
    return
  }
  func.func @st_names_del(%s: !llvm.ptr, %dir: i64, %name: !llvm.ptr, %n: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @mir(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %rec = func.call @dfind(%m, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %rec, %z : !llvm.ptr
    scf.if %has {
      func.call @ddel(%m, %rec, %name, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }
  func.func @st_names_drop(%s: !llvm.ptr, %dir: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @mir(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %rec = func.call @dfind(%m, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %rec, %z : !llvm.ptr
    scf.if %has {
      func.call @ddrop(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }
  // bpt_vscan callback of a directory load (@nload_cx): mirrors the entry,
  // stepping over the previous batch's last key; stops (1) after
  // @NAMES_LOAD_BATCH entries or on an error.
  func.func private @cb_load(%cx: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %vp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %z32 = arith.constant 0 : i32
    %skip = layout.load %cx, @nload_cx::@skip : !llvm.ptr -> i64
    %ll = layout.load %cx, @nload_cx::@llen : !llvm.ptr -> i64
    %last = layout.addr %cx, @nload_cx::@last[%c0] : !llvm.ptr
    %sk = arith.cmpi ne, %skip, %c0 : i64
    %eql = arith.cmpi eq, %kl, %ll : i64
    %maybe = arith.andi %sk, %eql : i1
    %same = scf.if %maybe -> (i1) {
      %c = llvm.call @memcmp(%kp, %last, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %c, %z32 : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %same -> (i64) {
      scf.yield %c0 : i64
    } else {
      %n = layout.load %cx, @nload_cx::@n : !llvm.ptr -> i64
      %max = layout.constant @NAMES_LOAD_BATCH
      %full = arith.cmpi uge, %n, %max : i64
      %x = scf.if %full -> (i64) {
        scf.yield %c1 : i64
      } else {
        %m = layout.load %cx, @nload_cx::@m : !llvm.ptr -> !llvm.ptr
        %rec = layout.load %cx, @nload_cx::@rec : !llvm.ptr -> !llvm.ptr
        %oid = llvm.load %vp : !llvm.ptr -> i64
        %np = llvm.getelementptr %kp[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %nl = arith.subi %kl, %c8 : i64
        %p = func.call @dput(%m, %rec, %np, %nl, %oid) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %bad = arith.cmpi slt, %p, %c0 : i64
        %y = scf.if %bad -> (i64) {
          layout.store %p, %cx, @nload_cx::@err : i64, !llvm.ptr
          scf.yield %c1 : i64
        } else {
          %mc = llvm.call @memcpy(%last, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          layout.store %kl, %cx, @nload_cx::@llen : i64, !llvm.ptr
          %n1 = arith.addi %n, %c1 : i64
          layout.store %n1, %cx, @nload_cx::@n : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @st_names_load(%s: !llvm.ptr, %dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %ff = arith.constant -1 : i8
    %z = llvm.mlir.zero : !llvm.ptr
    %lo = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %hi = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %cxsz = layout.size @nload_cx
    %cx = llvm.alloca %cxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nmax = layout.constant @VIEW_NAME_MAX
    %hil = arith.addi %nmax, %c8 : i64
    %be = llvm.intr.bswap(%dir) : (i64) -> i64
    llvm.store %be, %lo {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %be, %hi {alignment = 1 : i64} : i64, !llvm.ptr
    scf.for %i = %c8 to %hil step %c1 : i64 {
      %p = llvm.getelementptr %hi[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %ff, %p : i8, !llvm.ptr
    }
    %c56 = arith.constant 56 : i64
    %shi = arith.shrui %dir, %c56 : i64
    %sh = layout.load %s, @store::@shards[%shi] : !llvm.ptr -> !llvm.ptr
    %ti = layout.constant @TREE_NAME
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %m = func.call @mir(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %fp = work.fn_addr @cb_load
    %done = layout.constant @NDIR_COMPLETE
    %dead = layout.constant @NDIR_DEAD
    %max = layout.load %m, @nmirror::@cap : !llvm.ptr -> i64
    // Node reads of the scan happen with the lock dropped (store_log.mlir
    // pager): a deferred read ends the batch like a full one, the node is
    // read unlocked and the next batch starts after the last entry loaded
    // (between batches the directory is open to its writers anyway).  The
    // reader epoch keeps deferred addresses valid.
    %pgsz = layout.size @st_pager
    %pg = llvm.alloca %pgsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @st_pager_init(%pg) : (!llvm.ptr) -> ()
    %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    llvm.call @st_pager_begin(%sh, %pg, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %rec0 = func.call @dfind(%m, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %had = llvm.icmp "ne" %rec0, %z : !llvm.ptr
    %r = scf.if %had -> (i64) {
      %st = layout.load %rec0, @ndir::@state : !llvm.ptr -> i64
      %ok = arith.cmpi eq, %st, %done : i64
      %x = arith.select %ok, %c0, %eagain : i64
      scf.yield %x : i64
    } else {
      %rec = func.call @dnew(%m, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %rec, %z : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        layout.store %m, %cx, @nload_cx::@m : !llvm.ptr, !llvm.ptr
        layout.store %rec, %cx, @nload_cx::@rec : !llvm.ptr, !llvm.ptr
        layout.store %c0, %cx, @nload_cx::@skip : i64, !llvm.ptr
        layout.store %c0, %cx, @nload_cx::@llen : i64, !llvm.ptr
        // (low key length, status: 1 more, else the result)
        %w:2 = scf.while (%lol = %c8, %st = %c1) : (i64, i64) -> (i64, i64) {
          %go = arith.cmpi eq, %st, %c1 : i64
          scf.condition(%go) %lol, %st : i64, i64
        } do {
        ^bb0(%lol1: i64, %st1: i64):
          %rs = layout.load %rec, @ndir::@state : !llvm.ptr -> i64
          %isdead = arith.cmpi eq, %rs, %dead : i64
          %o:2 = scf.if %isdead -> (i64, i64) {
            llvm.call @free(%rec) : (!llvm.ptr) -> ()
            scf.yield %lol1, %eagain : i64, i64
          } else {
            layout.store %c0, %cx, @nload_cx::@n : i64, !llvm.ptr
            layout.store %c0, %cx, @nload_cx::@err : i64, !llvm.ptr
            %sc0 = llvm.call @bpt_vscan(%t, %lo, %lol1, %hi, %hil, %fp, %cx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
            %pm = llvm.call @st_pager_missed(%pg) : (!llvm.ptr) -> i1
            %sc = scf.if %pm -> (i64) {
              %f = llvm.call @st_pager_fill(%sh, %pg) : (!llvm.ptr, !llvm.ptr) -> i64
              %fbad = arith.cmpi slt, %f, %c0 : i64
              %fv = arith.select %fbad, %f, %c1 : i64
              scf.yield %fv : i64
            } else {
              scf.yield %sc0 : i64
            }
            %err = layout.load %cx, @nload_cx::@err : !llvm.ptr -> i64
            %scbad = arith.cmpi slt, %sc, %c0 : i64
            %e = arith.select %scbad, %sc, %err : i64
            %failed = arith.cmpi slt, %e, %c0 : i64
            %o2:2 = scf.if %failed -> (i64, i64) {
              func.call @dabort(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
              scf.yield %lol1, %e : i64, i64
            } else {
              func.call @evict(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
              %ents = layout.load %m, @nmirror::@entries : !llvm.ptr -> i64
              %big = arith.cmpi ugt, %ents, %max : i64
              %o3:2 = scf.if %big -> (i64, i64) {
                func.call @dabort(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
                scf.yield %lol1, %eagain : i64, i64
              } else {
                %more = arith.cmpi eq, %sc, %c1 : i64
                %o4:2 = scf.if %more -> (i64, i64) {
                  %ll = layout.load %cx, @nload_cx::@llen : !llvm.ptr -> i64
                  %last = layout.addr %cx, @nload_cx::@last[%c0] : !llvm.ptr
                  %mc = llvm.call @memcpy(%lo, %last, %ll) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                  layout.store %c1, %cx, @nload_cx::@skip : i64, !llvm.ptr
                  // Before any entry (a deferred read in the first batch)
                  // the scan starts at the directory again.
                  %some = arith.cmpi ne, %ll, %c0 : i64
                  %nlol = arith.select %some, %ll, %lol1 : i64
                  // Let the view's other users in between batches.
                  llvm.call @st_pager_end(%sh) : (!llvm.ptr) -> ()
                  llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
                  llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
                  llvm.call @st_pager_begin(%sh, %pg, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
                  scf.yield %nlol, %c1 : i64, i64
                } else {
                  layout.store %done, %rec, @ndir::@state : i64, !llvm.ptr
                  layout.store %c1, %rec, @ndir::@ref : i64, !llvm.ptr
                  scf.yield %lol1, %c0 : i64, i64
                }
                scf.yield %o4#0, %o4#1 : i64, i64
              }
              scf.yield %o3#0, %o3#1 : i64, i64
            }
            scf.yield %o2#0, %o2#1 : i64, i64
          }
          scf.yield %o#0, %o#1 : i64, i64
        }
        scf.yield %w#1 : i64
      }
      scf.yield %x : i64
    }
    llvm.call @st_pager_end(%sh) : (!llvm.ptr) -> ()
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
    llvm.call @st_pager_free(%pg) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // Copies one entry into the batch (@nbatch_cx); 1 when full.
  func.func private @bput(%cx: !llvm.ptr, %name: !llvm.ptr, %n: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = layout.load %cx, @nbatch_cx::@n : !llvm.ptr -> i64
    %max = layout.load %cx, @nbatch_cx::@max : !llvm.ptr -> i64
    %ents = layout.load %cx, @nbatch_cx::@ents : !llvm.ptr -> !llvm.ptr
    %esz = layout.size @view_ent
    %o = arith.muli %k, %esz : i64
    %e = llvm.getelementptr %ents[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %oid, %e, @view_ent::@oid : i64, !llvm.ptr
    layout.store %n, %e, @view_ent::@nlen : i64, !llvm.ptr
    %np = layout.addr %e, @view_ent::@name[%c0] : !llvm.ptr
    %m = llvm.call @memcpy(%np, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %k1 = arith.addi %k, %c1 : i64
    layout.store %k1, %cx, @nbatch_cx::@n : i64, !llvm.ptr
    %full = arith.cmpi uge, %k1, %max : i64
    %r = arith.select %full, %c1, %c0 : i64
    return %r : i64
  }
  // art_scan callback of st_names_batch.
  func.func private @cb_copy(%cx: !llvm.ptr, %k: !llvm.ptr, %kl: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %skip = layout.load %cx, @nbatch_cx::@skip : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %skip, %z : !llvm.ptr
    %same = scf.if %hs -> (i1) {
      %sl = layout.load %cx, @nbatch_cx::@slen : !llvm.ptr -> i64
      %c = func.call @kcmp(%k, %kl, %skip, %sl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e = arith.cmpi eq, %c, %c0 : i64
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %same -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = func.call @bput(%cx, %k, %kl, %v) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @st_names_batch(%s: !llvm.ptr, %dir: i64, %lo: !llvm.ptr, %lol: i64, %skip: i1, %pfx: i64, %ents: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %eagain = arith.constant -11 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = func.call @mir(%s, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %rec = func.call @dfind(%m, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %rec, %z : !llvm.ptr
    %ok = scf.if %has -> (i1) {
      %st = layout.load %rec, @ndir::@state : !llvm.ptr -> i64
      %done = layout.constant @NDIR_COMPLETE
      %c = arith.cmpi eq, %st, %done : i64
      scf.yield %c : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %ok -> (i64) {
      layout.store %c1, %rec, @ndir::@ref : i64, !llvm.ptr
      %csz = layout.size @nbatch_cx
      %cx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %ents, %cx, @nbatch_cx::@ents : !llvm.ptr, !llvm.ptr
      layout.store %c0, %cx, @nbatch_cx::@n : i64, !llvm.ptr
      layout.store %max, %cx, @nbatch_cx::@max : i64, !llvm.ptr
      %sp = arith.select %skip, %lo, %z : !llvm.ptr
      layout.store %sp, %cx, @nbatch_cx::@skip : !llvm.ptr, !llvm.ptr
      layout.store %lol, %cx, @nbatch_cx::@slen : i64, !llvm.ptr
      %t = layout.load %rec, @ndir::@art : !llvm.ptr -> !llvm.ptr
      %big = llvm.icmp "ne" %t, %z : !llvm.ptr
      %x = scf.if %big -> (i64) {
        %fp = work.fn_addr @cb_copy
        %sc = llvm.call @art_scan(%t, %lo, %lol, %pfx, %fp, %cx) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %scbad = arith.cmpi slt, %sc, %c0 : i64
        %n = layout.load %cx, @nbatch_cx::@n : !llvm.ptr -> i64
        // No memory for the scan's stack: the caller reads the tree.
        %y = arith.select %scbad, %eagain, %n : i64
        scf.yield %y : i64
      } else {
        %i, %f = func.call @vlower(%rec, %lo, %lol) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i1)
        %step = arith.andi %f, %skip : i1
        %i1 = arith.addi %i, %c1 : i64
        %start = arith.select %step, %i1, %i : i64
        %cnt = layout.load %rec, @ndir::@n : !llvm.ptr -> i64
        // (index, status: 0 go on, 1 stop)
        %w:2 = scf.while (%j = %start, %stop = %c0) : (i64, i64) -> (i64, i64) {
          %in = arith.cmpi ult, %j, %cnt : i64
          %run = arith.cmpi eq, %stop, %c0 : i64
          %go = arith.andi %in, %run : i1
          scf.condition(%go) %j, %stop : i64, i64
        } do {
        ^bb0(%j1: i64, %s1: i64):
          %e = func.call @vent(%rec, %j1) : (!llvm.ptr, i64) -> !llvm.ptr
          %el = layout.load %e, @nent::@len : !llvm.ptr -> i64
          %ep = func.call @ename(%e) : (!llvm.ptr) -> !llvm.ptr
          %long = arith.cmpi uge, %el, %pfx : i64
          %inp = scf.if %long -> (i1) {
            %c = llvm.call @memcmp(%ep, %lo, %pfx) : (!llvm.ptr, !llvm.ptr, i64) -> i32
            %eq = arith.cmpi eq, %c, %z32 : i32
            scf.yield %eq : i1
          } else {
            %f2 = arith.constant false
            scf.yield %f2 : i1
          }
          %s2 = scf.if %inp -> (i64) {
            %eo = layout.load %e, @nent::@oid : !llvm.ptr -> i64
            %b = func.call @bput(%cx, %ep, %el, %eo) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            scf.yield %b : i64
          } else {
            scf.yield %c1 : i64
          }
          %j2 = arith.addi %j1, %c1 : i64
          scf.yield %j2, %s2 : i64, i64
        }
        %n = layout.load %cx, @nbatch_cx::@n : !llvm.ptr -> i64
        scf.yield %n : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %eagain : i64
    }
    return %r : i64
  }
  func.func @st_names_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r0 = layout.load %s, @store::@resid : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %r0, %z : !llvm.ptr
    %bad = arith.cmpi ugt, %k, %c2 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = scf.if %none -> (i64) {
        scf.yield %c0 : i64
      } else {
        %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
        %sum = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %m = layout.addr %r0, @resid::@names[%i] : !llvm.ptr
          %ki = arith.index_cast %k : i64 to index
          %v = scf.index_switch %ki -> i64
          case 0 {
            %y = layout.load %m, @nmirror::@hits atomic monotonic : !llvm.ptr -> i64
            scf.yield %y : i64
          }
          case 1 {
            %y = layout.load %m, @nmirror::@misses atomic monotonic : !llvm.ptr -> i64
            scf.yield %y : i64
          }
          default {
            %y = layout.load %m, @nmirror::@promotions atomic monotonic : !llvm.ptr -> i64
            scf.yield %y : i64
          }
          %a2 = arith.addi %acc, %v : i64
          scf.yield %a2 : i64
        }
        scf.yield %sum : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // ---- mount preload --------------------------------------------------------
  // A preloaded record is complete and unreferenced (SIEVE evicts it before
  // directories in use).
  func.func private @dfinish(%rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %done = layout.constant @NDIR_COMPLETE
    layout.store %done, %rec, @ndir::@state : i64, !llvm.ptr
    layout.store %c0, %rec, @ndir::@ref : i64, !llvm.ptr
    return
  }
  // bpt_vscan callback of st_names_preload (@nload_cx: m, rec): an entry of
  // another directory finishes the current record and starts a new one;
  // stops (1), abandoning the partial record, when the entry would exceed
  // the mirror's cap or memory runs out.
  func.func private @cb_preload(%cx: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %vp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = layout.load %cx, @nload_cx::@m : !llvm.ptr -> !llvm.ptr
    %rec0 = layout.load %cx, @nload_cx::@rec : !llvm.ptr -> !llvm.ptr
    %be = llvm.load %kp {alignment = 1 : i64} : !llvm.ptr -> i64
    %dir = llvm.intr.bswap(%be) : (i64) -> i64
    %oid = llvm.load %vp {alignment = 1 : i64} : !llvm.ptr -> i64
    %has = llvm.icmp "ne" %rec0, %z : !llvm.ptr
    %same = scf.if %has -> (i1) {
      %d0 = layout.load %rec0, @ndir::@dir : !llvm.ptr -> i64
      %e = arith.cmpi eq, %d0, %dir : i64
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %rec = scf.if %same -> (!llvm.ptr) {
      scf.yield %rec0 : !llvm.ptr
    } else {
      scf.if %has {
        func.call @dfinish(%rec0) : (!llvm.ptr) -> ()
      }
      %nr = func.call @dnew(%m, %dir) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %nr, %cx, @nload_cx::@rec : !llvm.ptr, !llvm.ptr
      scf.yield %nr : !llvm.ptr
    }
    %norec = llvm.icmp "eq" %rec, %z : !llvm.ptr
    %r = scf.if %norec -> (i64) {
      scf.yield %c1 : i64
    } else {
      %ents = layout.load %m, @nmirror::@entries : !llvm.ptr -> i64
      %cap = layout.load %m, @nmirror::@cap : !llvm.ptr -> i64
      %full = arith.cmpi uge, %ents, %cap : i64
      %p = scf.if %full -> (i64) {
        %enospc = arith.constant -28 : i64
        scf.yield %enospc : i64
      } else {
        %np = llvm.getelementptr %kp[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %nl = arith.subi %kl, %c8 : i64
        %x = func.call @dput(%m, %rec, %np, %nl, %oid) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      }
      %stop = arith.cmpi slt, %p, %c0 : i64
      scf.if %stop {
        func.call @dabort(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %z, %cx, @nload_cx::@rec : !llvm.ptr, !llvm.ptr
      }
      %y = arith.select %stop, %c1, %c0 : i64
      scf.yield %y : i64
    }
    return %r : i64
  }
  func.func @st_names_preload(%s: !llvm.ptr, %shard: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c256 = arith.constant 256 : i64
    %ff = arith.constant -1 : i8
    %z = llvm.mlir.zero : !llvm.ptr
    %lo = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %hi = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %cxsz = layout.size @nload_cx
    %cx = llvm.alloca %cxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // [shard << 56, shard << 56 | 2^56 - 1] || 0xFF...: every directory of
    // the shard (origin keys start with a tag byte above any shard).
    %first = arith.shli %shard, %c56 : i64
    %befirst = llvm.intr.bswap(%first) : (i64) -> i64
    llvm.store %befirst, %lo {alignment = 1 : i64} : i64, !llvm.ptr
    %nmax = layout.constant @VIEW_NAME_MAX
    %hil = arith.addi %nmax, %c8 : i64
    %sb = arith.trunci %shard : i64 to i8
    llvm.store %sb, %hi : i8, !llvm.ptr
    scf.for %i = %c1 to %hil step %c1 : i64 {
      %p = llvm.getelementptr %hi[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %ff, %p : i8, !llvm.ptr
    }
    %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
    %ti = layout.constant @TREE_NAME
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %m = func.call @smir(%s, %shard) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %m, %cx, @nload_cx::@m : !llvm.ptr, !llvm.ptr
    layout.store %z, %cx, @nload_cx::@rec : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @cb_preload
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %sc = llvm.call @bpt_vscan(%t, %lo, %c8, %hi, %hil, %fp, %cx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %rec = layout.load %cx, @nload_cx::@rec : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %rec, %z : !llvm.ptr
    scf.if %has {
      // The scan ended with this directory complete, or failed.
      %failed = arith.cmpi slt, %sc, %c0 : i64
      scf.if %failed {
        func.call @dabort(%m, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        func.call @dfinish(%rec) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %bad = arith.cmpi slt, %sc, %c0 : i64
    %r = arith.select %bad, %sc, %c0 : i64
    return %r : i64
  }
}
