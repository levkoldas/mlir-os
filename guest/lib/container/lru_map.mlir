// Bounded LRU cache, u64 key -> fixed-size value bytes, with per-entry
// expiry, sharded by key with one irq-safe spinlock per shard (callable
// from any task or interrupt context).  Recency order inside a shard is
// the classic hash table + doubly linked list arrangement (as in
// memcached's LRU; see D. E. Knuth, TAOCP vol. 1, sec. 2.2.5 for the
// doubly linked list): the key index is the Swiss-table hash map of
// lib/container/hashmap.mlir (key -> slot number), the recency list is
// threaded through a fixed slot array by slot number.
//
// Sharding (the segmented LRU of memcached / Caffeine's striping, and
// Linux's per-bucket-locked LRU maps, BPF_F_NO_COMMON_LRU): a map of cap
// entries has S = min(next_pow2(cpu_count), largest power of two <=
// cap / @LRU_SHARD_MIN) shards (S >= 1), shard i holding cap / S entries
// (the first cap mod S shards one more), so lookups from different CPUs
// mostly take different locks.  A key's shard is ((h >> 32) * S) >> 32
// for h = mix64(key) (Lemire's multiply-shift on the high half; the hash
// map uses the low bits of the same hash, so a shard's keys still spread
// over its table).  Eviction is LRU within the key's shard: an
// approximation of global LRU that is exact when S = 1 (maps under
// 2 @LRU_SHARD_MIN entries, or one CPU).
//
// Records (guest/layout/lru_map.mlir): @lru_map (S and the shard pointers
// that follow it), @lru_shard, and per slot an @lru_slot header followed
// by the value bytes (stride = 32 + val_size rounded up to 8).  Free slots
// are chained through @lru_slot::@next.
//
// No allocation after lru_create: a shard's index is created with room
// for the shard's cap keys and never holds more, and a hash map that
// stays within its created capacity purges tombstones in place, so a put
// in interrupt context neither allocates nor fails.
//
// API:
//   lru_create(cap, val_size) -> m | null   cap >= 1, 0 <= val_size <=
//                                           2^40; null on bad arguments or
//                                           allocation failure (nothing
//                                           leaked)
//   lru_destroy(m)
//   lru_put(m, key, val_ptr, expires_ns)
//       inserts or updates (value copied from val_ptr, expiry replaced); the
//       entry becomes MRU in its shard; inserting into a full shard evicts
//       that shard's LRU entry.  expires_ns 0 = never.
//   lru_get(m, key, out_ptr, now_ns) -> 1 | 0
//       1: present and now_ns < expires_ns (or no expiry); the value is
//       copied to out_ptr when it is non-null and the entry becomes MRU.
//       0: absent, or expired (now_ns >= expires_ns, unsigned), in which
//       case the entry is removed.
//
// Complexity: put/get expected O(1) (mix64, hash map lookup plus O(1)
// list splices) plus O(val_size) copying, one shard lock each; create
// O(cap + S); space cap * (stride + 20) + O(S) bytes.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  llvm.func @mix64(i64) -> i64
  llvm.mlir.global external @cpu_count() : i64

  // Header of slot s of shard m.
  func.func private @lru_slot(%m: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %base = layout.load %m, @lru_shard::@slots : !llvm.ptr -> !llvm.ptr
    %stride = layout.load %m, @lru_shard::@stride : !llvm.ptr -> i64
    %off = arith.muli %s, %stride : i64
    %p = llvm.getelementptr %base[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @lru_value(%sp: !llvm.ptr) -> !llvm.ptr {
    %sz = layout.size @lru_slot
    %v = llvm.getelementptr %sp[%sz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %v : !llvm.ptr
  }

  func.func private @lru_lock(%m: !llvm.ptr) -> i64 {
    %fl = native.irq_save
    %lk = layout.addr %m, @lru_shard::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    return %fl : i64
  }

  func.func private @lru_unlock(%m: !llvm.ptr, %fl: i64) {
    %lk = layout.addr %m, @lru_shard::@lock : !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  // Removes slot `s` from the recency list.
  func.func private @lru_unlink(%m: !llvm.ptr, %s: i64) {
    %c0 = arith.constant 0 : i64
    %sp = func.call @lru_slot(%m, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %prev = layout.load %sp, @lru_slot::@prev : !llvm.ptr -> i64
    %next = layout.load %sp, @lru_slot::@next : !llvm.ptr -> i64
    %nop = arith.cmpi slt, %prev, %c0 : i64
    scf.if %nop {
      layout.store %next, %m, @lru_shard::@head : i64, !llvm.ptr
    } else {
      %pp = func.call @lru_slot(%m, %prev) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %next, %pp, @lru_slot::@next : i64, !llvm.ptr
    }
    %non = arith.cmpi slt, %next, %c0 : i64
    scf.if %non {
      layout.store %prev, %m, @lru_shard::@tail : i64, !llvm.ptr
    } else {
      %np = func.call @lru_slot(%m, %next) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %prev, %np, @lru_slot::@prev : i64, !llvm.ptr
    }
    return
  }

  // Links slot `s` in as the MRU entry.
  func.func private @lru_push_front(%m: !llvm.ptr, %s: i64) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %sp = func.call @lru_slot(%m, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %head = layout.load %m, @lru_shard::@head : !llvm.ptr -> i64
    layout.store %cm1, %sp, @lru_slot::@prev : i64, !llvm.ptr
    layout.store %head, %sp, @lru_slot::@next : i64, !llvm.ptr
    %empty = arith.cmpi slt, %head, %c0 : i64
    scf.if %empty {
      layout.store %s, %m, @lru_shard::@tail : i64, !llvm.ptr
    } else {
      %hp = func.call @lru_slot(%m, %head) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %s, %hp, @lru_slot::@prev : i64, !llvm.ptr
    }
    layout.store %s, %m, @lru_shard::@head : i64, !llvm.ptr
    return
  }

  // Drops the entry in slot `s`: index, list, free list, len.
  func.func private @lru_remove(%m: !llvm.ptr, %s: i64) {
    %c1 = arith.constant 1 : i64
    %sp = func.call @lru_slot(%m, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %key = layout.load %sp, @lru_slot::@key : !llvm.ptr -> i64
    %h = layout.load %m, @lru_shard::@index : !llvm.ptr -> !llvm.ptr
    %gone = llvm.call @hm_del(%h, %key) : (!llvm.ptr, i64) -> i64
    func.call @lru_unlink(%m, %s) : (!llvm.ptr, i64) -> ()
    %free = layout.load %m, @lru_shard::@free : !llvm.ptr -> i64
    layout.store %free, %sp, @lru_slot::@next : i64, !llvm.ptr
    layout.store %s, %m, @lru_shard::@free : i64, !llvm.ptr
    %len = layout.load %m, @lru_shard::@len : !llvm.ptr -> i64
    %nlen = arith.subi %len, %c1 : i64
    layout.store %nlen, %m, @lru_shard::@len : i64, !llvm.ptr
    return
  }

  // Slot of `key`, or -1 when absent (caller holds the lock).
  func.func private @lru_find(%m: !llvm.ptr, %key: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %tmp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %h = layout.load %m, @lru_shard::@index : !llvm.ptr -> !llvm.ptr
    %f = llvm.call @hm_get(%h, %key, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %s = llvm.load %tmp : !llvm.ptr -> i64
    %found = arith.cmpi eq, %f, %c1 : i64
    %r = arith.select %found, %s, %cm1 : i64
    return %r : i64
  }

  // A shard of cap >= 1 entries of vs value bytes, or null (nothing
  // leaked).
  func.func private @shard_create(%cap: i64, %vs: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %cm1 = arith.constant -1 : i64
    %cm8 = arith.constant -8 : i64
    %total = arith.constant 4611686018427387904 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vr0 = arith.addi %vs, %c7 : i64
    %vr = arith.andi %vr0, %cm8 : i64
    %hsz = layout.size @lru_slot
    %stride = arith.addi %vr, %hsz : i64
    %limit = arith.divui %total, %stride : i64
    %fits = arith.cmpi ule, %cap, %limit : i64
    cf.cond_br %fits, ^shard, ^ret(%null : !llvm.ptr)
  ^shard:
    %ssz = layout.size @lru_shard
    %m = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %mok = llvm.icmp "ne" %m, %null : !llvm.ptr
    cf.cond_br %mok, ^slots, ^ret(%null : !llvm.ptr)
  ^slots:
    %bytes = arith.muli %cap, %stride : i64
    %slots = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %sok = llvm.icmp "ne" %slots, %null : !llvm.ptr
    cf.cond_br %sok, ^index, ^noslots
  ^noslots:
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^index:
    %h = llvm.call @hm_create(%cap) : (i64) -> !llvm.ptr
    %hok = llvm.icmp "ne" %h, %null : !llvm.ptr
    cf.cond_br %hok, ^fill, ^noindex
  ^noindex:
    llvm.call @free(%slots) : (!llvm.ptr) -> ()
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^fill:
    layout.store %h, %m, @lru_shard::@index : !llvm.ptr, !llvm.ptr
    layout.store %slots, %m, @lru_shard::@slots : !llvm.ptr, !llvm.ptr
    layout.store %cap, %m, @lru_shard::@cap : i64, !llvm.ptr
    layout.store %vs, %m, @lru_shard::@val_size : i64, !llvm.ptr
    layout.store %stride, %m, @lru_shard::@stride : i64, !llvm.ptr
    layout.store %cm1, %m, @lru_shard::@head : i64, !llvm.ptr
    layout.store %cm1, %m, @lru_shard::@tail : i64, !llvm.ptr
    layout.store %c0, %m, @lru_shard::@free : i64, !llvm.ptr
    %last = arith.subi %cap, %c1 : i64
    scf.for %s = %c0 to %cap step %c1 : i64 {
      %slot = func.call @lru_slot(%m, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %nx = arith.addi %s, %c1 : i64
      %islast = arith.cmpi eq, %s, %last : i64
      %link = arith.select %islast, %cm1, %nx : i64
      layout.store %link, %slot, @lru_slot::@next : i64, !llvm.ptr
    }
    cf.br ^ret(%m : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func private @shard_destroy(%m: !llvm.ptr) {
    %h = layout.load %m, @lru_shard::@index : !llvm.ptr -> !llvm.ptr
    llvm.call @hm_destroy(%h) : (!llvm.ptr) -> ()
    %slots = layout.load %m, @lru_shard::@slots : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%slots) : (!llvm.ptr) -> ()
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return
  }

  func.func private @shard_put(%m: !llvm.ptr, %key: i64, %val: !llvm.ptr, %exp: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fl = func.call @lru_lock(%m) : (!llvm.ptr) -> i64
    %vs = layout.load %m, @lru_shard::@val_size : !llvm.ptr -> i64
    %s = func.call @lru_find(%m, %key) : (!llvm.ptr, i64) -> i64
    %present = arith.cmpi sge, %s, %c0 : i64
    scf.if %present {
      %sp = func.call @lru_slot(%m, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %vp = func.call @lru_value(%sp) : (!llvm.ptr) -> !llvm.ptr
      %d = llvm.call @memcpy(%vp, %val, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %exp, %sp, @lru_slot::@expires : i64, !llvm.ptr
      func.call @lru_unlink(%m, %s) : (!llvm.ptr, i64) -> ()
      func.call @lru_push_front(%m, %s) : (!llvm.ptr, i64) -> ()
    } else {
      %len = layout.load %m, @lru_shard::@len : !llvm.ptr -> i64
      %cap = layout.load %m, @lru_shard::@cap : !llvm.ptr -> i64
      %full = arith.cmpi eq, %len, %cap : i64
      scf.if %full {
        %tail = layout.load %m, @lru_shard::@tail : !llvm.ptr -> i64
        func.call @lru_remove(%m, %tail) : (!llvm.ptr, i64) -> ()
      }
      %ns = layout.load %m, @lru_shard::@free : !llvm.ptr -> i64
      %np = func.call @lru_slot(%m, %ns) : (!llvm.ptr, i64) -> !llvm.ptr
      %nfree = layout.load %np, @lru_slot::@next : !llvm.ptr -> i64
      layout.store %nfree, %m, @lru_shard::@free : i64, !llvm.ptr
      // The index holds at most cap keys, its created room: no allocation.
      %h = layout.load %m, @lru_shard::@index : !llvm.ptr -> !llvm.ptr
      %hr = llvm.call @hm_put(%h, %key, %ns) : (!llvm.ptr, i64, i64) -> i64
      layout.store %key, %np, @lru_slot::@key : i64, !llvm.ptr
      layout.store %exp, %np, @lru_slot::@expires : i64, !llvm.ptr
      %nvp = func.call @lru_value(%np) : (!llvm.ptr) -> !llvm.ptr
      %d2 = llvm.call @memcpy(%nvp, %val, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @lru_push_front(%m, %ns) : (!llvm.ptr, i64) -> ()
      %nlen0 = layout.load %m, @lru_shard::@len : !llvm.ptr -> i64
      %nlen = arith.addi %nlen0, %c1 : i64
      layout.store %nlen, %m, @lru_shard::@len : i64, !llvm.ptr
    }
    func.call @lru_unlock(%m, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @shard_get(%m: !llvm.ptr, %key: i64, %out: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fl = func.call @lru_lock(%m) : (!llvm.ptr) -> i64
    %s = func.call @lru_find(%m, %key) : (!llvm.ptr, i64) -> i64
    %present = arith.cmpi sge, %s, %c0 : i64
    %r = scf.if %present -> (i64) {
      %sp = func.call @lru_slot(%m, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %exp = layout.load %sp, @lru_slot::@expires : !llvm.ptr -> i64
      %timed = arith.cmpi ne, %exp, %c0 : i64
      %late = arith.cmpi uge, %now, %exp : i64
      %expired = arith.andi %timed, %late : i1
      %r1 = scf.if %expired -> (i64) {
        func.call @lru_remove(%m, %s) : (!llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        %want = llvm.icmp "ne" %out, %null : !llvm.ptr
        scf.if %want {
          %vs = layout.load %m, @lru_shard::@val_size : !llvm.ptr -> i64
          %vp = func.call @lru_value(%sp) : (!llvm.ptr) -> !llvm.ptr
          %d = llvm.call @memcpy(%out, %vp, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        func.call @lru_unlink(%m, %s) : (!llvm.ptr, i64) -> ()
        func.call @lru_push_front(%m, %s) : (!llvm.ptr, i64) -> ()
        scf.yield %c1 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @lru_unlock(%m, %fl) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // Shard of key in map m.
  func.func private @shard_of(%m: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %c32 = arith.constant 32 : i64
    %ns = layout.load %m, @lru_map::@nshards : !llvm.ptr -> i64
    %h = llvm.call @mix64(%key) : (i64) -> i64
    %hi = arith.shrui %h, %c32 : i64
    %x = arith.muli %hi, %ns : i64
    %i = arith.shrui %x, %c32 : i64
    %arr = layout.load %m, @lru_map::@shards : !llvm.ptr -> !llvm.ptr
    %q = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %sh = llvm.load %q : !llvm.ptr -> !llvm.ptr
    return %sh : !llvm.ptr
  }

  func.func @lru_create(%cap: i64, %vs: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %vmax = arith.constant 1099511627776 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %false = arith.constant false
    %capok = arith.cmpi sgt, %cap, %c0 : i64
    %vlo = arith.cmpi sge, %vs, %c0 : i64
    %vhi = arith.cmpi sle, %vs, %vmax : i64
    %vok = arith.andi %vlo, %vhi : i1
    %args = arith.andi %capok, %vok : i1
    cf.cond_br %args, ^count, ^ret(%null : !llvm.ptr)
  ^count:
    // S: powers of two up to next_pow2(cpu_count) and cap / SHARD_MIN.
    %cpg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cpg : !llvm.ptr -> i64
    %smin = layout.constant @LRU_SHARD_MIN
    %lim = arith.divui %cap, %smin : i64
    %ns = scf.while (%s = %c1) : (i64) -> i64 {
      %s2 = arith.shli %s, %c1 : i64
      %cpu_ok = arith.cmpi ult, %s, %ncpu : i64
      %cap_ok = arith.cmpi ule, %s2, %lim : i64
      %more = arith.andi %cpu_ok, %cap_ok : i1
      scf.condition(%more) %s : i64
    } do {
    ^bb0(%s: i64):
      %s2 = arith.shli %s, %c1 : i64
      scf.yield %s2 : i64
    }
    %hsz = layout.size @lru_map
    %pb = arith.muli %ns, %c8 : i64
    %mb = arith.addi %hsz, %pb : i64
    %m = llvm.call @alloc_zeroed(%mb) : (i64) -> !llvm.ptr
    %mok = llvm.icmp "ne" %m, %null : !llvm.ptr
    cf.cond_br %mok, ^shards, ^ret(%null : !llvm.ptr)
  ^shards:
    %arr = llvm.getelementptr %m[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %ns, %m, @lru_map::@nshards : i64, !llvm.ptr
    layout.store %arr, %m, @lru_map::@shards : !llvm.ptr, !llvm.ptr
    %base = arith.divui %cap, %ns : i64
    %extra = arith.remui %cap, %ns : i64
    %all = scf.for %i = %c0 to %ns step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %more = arith.cmpi ult, %i, %extra : i64
      %add = arith.extui %more : i1 to i64
      %ci = arith.addi %base, %add : i64
      %got = scf.if %ok -> (i1) {
        %sh = func.call @shard_create(%ci, %vs) : (i64, i64) -> !llvm.ptr
        %q = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %sh, %q : !llvm.ptr, !llvm.ptr
        %y = llvm.icmp "ne" %sh, %null : !llvm.ptr
        scf.yield %y : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %got : i1
    }
    cf.cond_br %all, ^ret(%m : !llvm.ptr), ^undo
  ^undo:
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %q = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %sh = llvm.load %q : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %sh, %null : !llvm.ptr
      scf.if %has {
        func.call @shard_destroy(%sh) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @lru_destroy(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = layout.load %m, @lru_map::@nshards : !llvm.ptr -> i64
    %arr = layout.load %m, @lru_map::@shards : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %q = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %sh = llvm.load %q : !llvm.ptr -> !llvm.ptr
      func.call @shard_destroy(%sh) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return
  }

  func.func @lru_put(%m: !llvm.ptr, %key: i64, %val: !llvm.ptr, %exp: i64) {
    %sh = func.call @shard_of(%m, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @shard_put(%sh, %key, %val, %exp) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  func.func @lru_get(%m: !llvm.ptr, %key: i64, %out: !llvm.ptr, %now: i64) -> i64 {
    %sh = func.call @shard_of(%m, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = func.call @shard_get(%sh, %key, %out, %now) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
}
