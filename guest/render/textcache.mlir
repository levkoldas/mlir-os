// Text caches: bounded caches (SIEVE eviction) of reference-counted,
// immutable values keyed by byte strings, shared by every CPU.  The text
// renderer keeps two of them apart from its rasterised glyph masks (spec
// §16.3): decoded glyph outlines (render/glyphoutline.mlir, keyed by font
// and glyph, shared across sizes) and shaped runs (render/shaper.mlir,
// keyed by font chain, size, script, direction, language and the text).
//
// Eviction is SIEVE (Y. Zhang, J. Yang, Y. Yue, Y. Vigfusson and K. V.
// Rashmi, "SIEVE is Simpler than LRU", NSDI 2024): entries sit in a
// doubly linked list in insertion order (new ones at the head; D. E.
// Knuth, TAOCP vol. 1, 2.2.5), a hit only sets the entry's visited flag
// (no store when it is set already, so a hot entry's hits do not write),
// and the eviction hand walks from where it stopped towards the head
// (wrapping to the tail), clearing visited flags, and evicts the first
// unvisited unpinned entry.  The index is lib/container/hashmap.mlir's
// Swiss table from the caller's 64-bit key hash to a slot number, created
// with room for every slot so it never doubles (a tombstone purge
// rebuilds it at its size); the list is threaded through a fixed slot
// array (@tc_slot: hash, key, value, size, pins, list links).
// Sharding (lock striping, as memcached's and Caffeine's striped
// caches): the cache is S independent shards, S the smallest power of two
// >= 4 x the CPUs (at most 64, halved while a shard would hold under 16
// entries or 64 KiB), a key going to the shard of its hash's top bits;
// each shard has its own spin lock, list, hand, index and bounds (cap / S
// entries, max_bytes / S bytes; @tc_shard, 64-byte aligned, so shards
// share no line).  With P CPUs looking up random keys, a lookup finds its
// shard's lock taken with probability about (P - 1) / S <= 1/4.  With the
// LRU list this replaced, every hit relinked the list and the release
// took the lock again: on 4 vCPUs 131072 hits took longer than on one
// (the lock and list lines moved between CPUs on every hit: 15.9 / 20.1
// ms, CPUS=1 / 4, test_text_cache_shards, KVM with the vCPUs RT-pinned);
// now 12.9 / 6.1 ms (2.1x).  Eviction
// order is per shard, an approximation of global SIEVE with the same
// bounds.  A slot handle is shard * (cap / S) + the shard's slot.  Hits are
// O(1) expected plus the key comparison.
//
//   text_cache_new(cap, max_bytes) -> cache | null (cap, max_bytes > 0;
//       null when out of memory)
//   text_cache_get(c, hash, key, klen, &value) -> slot >= 0 with the value
//       pinned, or -1 when absent; the entry is marked visited
//   text_cache_put(c, hash, key, klen, value, vbytes, &value_out) -> slot
//       >= 0, pinned: the cache owns value (allocated with alloc, freed
//       with free on eviction), or, when another CPU inserted the same key
//       first, frees value and returns that entry (value_out says which);
//       -ENOSPC when the bounds cannot be met without evicting a pinned
//       entry, vbytes exceeds max_bytes or klen exceeds 2^31 - 1, -ENOMEM: the caller still owns
//       value then
//   text_cache_release(c, slot)
// put is O(1) expected plus the evictions it makes; space: cap slots of
// 64 bytes, the index, the keys and the values.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64

  func.func private @slot(%c: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %base = layout.load %c, @tc_shard::@slots : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @tc_slot
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @shard_new(%cap: i64, %maxb: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cp = arith.cmpi sgt, %cap, %c0 : i64
    %bp = arith.cmpi sgt, %maxb, %c0 : i64
    %args = arith.andi %cp, %bp : i1
    cf.cond_br %args, ^mk, ^fail
  ^mk:
    %csz = layout.size @tc_shard
    %ssz = layout.size @tc_slot
    %sb = arith.muli %cap, %ssz : i64
    %c = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %slots = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
    %ix = llvm.call @hm_create(%cap) : (i64) -> !llvm.ptr
    %k1 = llvm.icmp "ne" %c, %null : !llvm.ptr
    %k2 = llvm.icmp "ne" %slots, %null : !llvm.ptr
    %k3 = llvm.icmp "ne" %ix, %null : !llvm.ptr
    %k12 = arith.andi %k1, %k2 : i1
    %all = arith.andi %k12, %k3 : i1
    cf.cond_br %all, ^init, ^undo
  ^init:
    layout.store %ix, %c, @tc_shard::@index : !llvm.ptr, !llvm.ptr
    layout.store %cap, %c, @tc_shard::@cap : i64, !llvm.ptr
    layout.store %maxb, %c, @tc_shard::@max_bytes : i64, !llvm.ptr
    layout.store %cm1, %c, @tc_shard::@head : i64, !llvm.ptr
    layout.store %cm1, %c, @tc_shard::@tail : i64, !llvm.ptr
    layout.store %cm1, %c, @tc_shard::@hand : i64, !llvm.ptr
    layout.store %slots, %c, @tc_shard::@slots : !llvm.ptr, !llvm.ptr
    // Free list 0 -> 1 -> ... -> cap - 1 through @next.
    %last = arith.subi %cap, %c1 : i64
    scf.for %i = %c0 to %cap step %c1 : i64 {
      %s = func.call @slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %i1 = arith.addi %i, %c1 : i64
      %end = arith.cmpi eq, %i, %last : i64
      %nx = arith.select %end, %cm1, %i1 : i64
      layout.store %nx, %s, @tc_slot::@next : i64, !llvm.ptr
    }
    layout.store %c0, %c, @tc_shard::@free : i64, !llvm.ptr
    return %c : !llvm.ptr
  ^undo:
    scf.if %k1 {
      llvm.call @free(%c) : (!llvm.ptr) -> ()
    }
    scf.if %k2 {
      llvm.call @free(%slots) : (!llvm.ptr) -> ()
    }
    scf.if %k3 {
      llvm.call @hm_destroy(%ix) : (!llvm.ptr) -> ()
    }
    cf.br ^fail
  ^fail:
    return %null : !llvm.ptr
  }

  //===-- entry list (lock held) ----------------------------------------===//

  func.func private @unlink(%c: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %s = func.call @slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %p = layout.load %s, @tc_slot::@prev : !llvm.ptr -> i64
    %n = layout.load %s, @tc_slot::@next : !llvm.ptr -> i64
    %hp = arith.cmpi sge, %p, %c0 : i64
    scf.if %hp {
      %ps = func.call @slot(%c, %p) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %n, %ps, @tc_slot::@next : i64, !llvm.ptr
    } else {
      layout.store %n, %c, @tc_shard::@head : i64, !llvm.ptr
    }
    %hn = arith.cmpi sge, %n, %c0 : i64
    scf.if %hn {
      %ns = func.call @slot(%c, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %p, %ns, @tc_slot::@prev : i64, !llvm.ptr
    } else {
      layout.store %p, %c, @tc_shard::@tail : i64, !llvm.ptr
    }
    return
  }

  func.func private @push_front(%c: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %s = func.call @slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %h = layout.load %c, @tc_shard::@head : !llvm.ptr -> i64
    layout.store %cm1, %s, @tc_slot::@prev : i64, !llvm.ptr
    layout.store %h, %s, @tc_slot::@next : i64, !llvm.ptr
    %hh = arith.cmpi sge, %h, %c0 : i64
    scf.if %hh {
      %hs = func.call @slot(%c, %h) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %i, %hs, @tc_slot::@prev : i64, !llvm.ptr
    } else {
      layout.store %i, %c, @tc_shard::@tail : i64, !llvm.ptr
    }
    layout.store %i, %c, @tc_shard::@head : i64, !llvm.ptr
    return
  }

  // Removes entry i (unpinned): index, list, key and value; the slot joins
  // the free list.
  func.func private @drop(%c: !llvm.ptr, %i: i64) {
    %s = func.call @slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %ix = layout.load %c, @tc_shard::@index : !llvm.ptr -> !llvm.ptr
    %h = layout.load %s, @tc_slot::@hash : !llvm.ptr -> i64
    %d = llvm.call @hm_del(%ix, %h) : (!llvm.ptr, i64) -> i64
    // The hand never rests on a removed entry.
    %hand = layout.load %c, @tc_shard::@hand : !llvm.ptr -> i64
    %athand = arith.cmpi eq, %hand, %i : i64
    scf.if %athand {
      %ip = layout.load %s, @tc_slot::@prev : !llvm.ptr -> i64
      layout.store %ip, %c, @tc_shard::@hand : i64, !llvm.ptr
    }
    func.call @unlink(%c, %i) : (!llvm.ptr, i64) -> ()
    %k = layout.load %s, @tc_slot::@key : !llvm.ptr -> !llvm.ptr
    %v = layout.load %s, @tc_slot::@value : !llvm.ptr -> !llvm.ptr
    %vb = layout.load %s, @tc_slot::@vbytes : !llvm.ptr -> i64
    llvm.call @free(%k) : (!llvm.ptr) -> ()
    llvm.call @free(%v) : (!llvm.ptr) -> ()
    %b = layout.load %c, @tc_shard::@bytes : !llvm.ptr -> i64
    %b1 = arith.subi %b, %vb : i64
    layout.store %b1, %c, @tc_shard::@bytes : i64, !llvm.ptr
    %n = layout.load %c, @tc_shard::@count : !llvm.ptr -> i64
    %c1 = arith.constant 1 : i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %c, @tc_shard::@count : i64, !llvm.ptr
    %fr = layout.load %c, @tc_shard::@free : !llvm.ptr -> i64
    layout.store %fr, %s, @tc_slot::@next : i64, !llvm.ptr
    layout.store %i, %c, @tc_shard::@free : i64, !llvm.ptr
    return
  }

  // The SIEVE victim: from the hand towards the head (wrapping to the
  // tail), clearing visited flags, the first entry neither visited nor
  // pinned; -1 when two rounds find none (every entry pinned).  The hand
  // stays at the victim's predecessor.
  func.func private @victim(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %n = layout.load %c, @tc_shard::@count : !llvm.ptr -> i64
    %n2 = arith.muli %n, %c2 : i64
    %limit = arith.addi %n2, %c1 : i64
    %h0 = layout.load %c, @tc_shard::@hand : !llvm.ptr -> i64
    %t0 = layout.load %c, @tc_shard::@tail : !llvm.ptr -> i64
    %nohand = arith.cmpi slt, %h0, %c0 : i64
    %i0 = arith.select %nohand, %t0, %h0 : i64
    // (position, steps left, found)
    %r:3 = scf.while (%i = %i0, %k = %limit, %v = %cm1) : (i64, i64, i64) -> (i64, i64, i64) {
      %some = arith.cmpi sge, %i, %c0 : i64
      %left = arith.cmpi sgt, %k, %c0 : i64
      %none = arith.cmpi slt, %v, %c0 : i64
      %a = arith.andi %some, %left : i1
      %go = arith.andi %a, %none : i1
      scf.condition(%go) %i, %k, %v : i64, i64, i64
    } do {
    ^bb0(%i: i64, %k: i64, %v: i64):
      %s = func.call @slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %refs = layout.load %s, @tc_slot::@refs atomic acquire : !llvm.ptr -> i64
      %pinned = arith.cmpi ne, %refs, %c0 : i64
      %vis = layout.load %s, @tc_slot::@visited : !llvm.ptr -> i32
      %seen = arith.cmpi ne, %vis, %z32 : i32
      scf.if %seen {
        layout.store %z32, %s, @tc_slot::@visited : i32, !llvm.ptr
      }
      %keep = arith.ori %pinned, %seen : i1
      %p = layout.load %s, @tc_slot::@prev : !llvm.ptr -> i64
      %past = arith.cmpi slt, %p, %c0 : i64
      %t = layout.load %c, @tc_shard::@tail : !llvm.ptr -> i64
      %next = arith.select %past, %t, %p : i64
      %k1 = arith.subi %k, %c1 : i64
      %found = arith.select %keep, %cm1, %i : i64
      scf.yield %next, %k1, %found : i64, i64, i64
    }
    %got = arith.cmpi sge, %r#2, %c0 : i64
    scf.if %got {
      %vs = func.call @slot(%c, %r#2) : (!llvm.ptr, i64) -> !llvm.ptr
      %vp = layout.load %vs, @tc_slot::@prev : !llvm.ptr -> i64
      layout.store %vp, %c, @tc_shard::@hand : i64, !llvm.ptr
    }
    return %r#2 : i64
  }

  // Entry with hash h whose key equals key[0..klen), or -1; also returns
  // the slot indexed under h (-1 when none).
  func.func private @find(%c: !llvm.ptr, %h: i64, %key: !llvm.ptr, %klen: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %ix = layout.load %c, @tc_shard::@index : !llvm.ptr -> !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %got = llvm.call @hm_get(%ix, %h, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %has = arith.cmpi ne, %got, %c0 : i64
    cf.cond_br %has, ^cmp, ^none
  ^cmp:
    %i = llvm.load %out : !llvm.ptr -> i64
    %s = func.call @slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %kl32 = layout.load %s, @tc_slot::@klen : !llvm.ptr -> i32
    %kl = arith.extui %kl32 : i32 to i64
    %k = layout.load %s, @tc_slot::@key : !llvm.ptr -> !llvm.ptr
    %same_len = arith.cmpi eq, %kl, %klen : i64
    cf.cond_br %same_len, ^bytes, ^other(%i : i64)
  ^bytes:
    %d = llvm.call @memcmp(%k, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %eq = arith.cmpi eq, %d, %z32 : i32
    cf.cond_br %eq, ^hit(%i : i64), ^other(%i : i64)
  ^hit(%hi: i64):
    return %hi, %hi : i64, i64
  ^other(%oi: i64):
    return %cm1, %oi : i64, i64
  ^none:
    return %cm1, %cm1 : i64, i64
  }

  //===-- API -----------------------------------------------------------===//

  func.func private @shard_get(%c: !llvm.ptr, %h: i64, %key: !llvm.ptr, %klen: i64, %vout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lock = layout.addr %c, @tc_shard::@lock : !llvm.ptr
    llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
    %f:2 = func.call @find(%c, %h, %key, %klen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i64)
    %hit = arith.cmpi sge, %f#0, %c0 : i64
    scf.if %hit {
      %s = func.call @slot(%c, %f#0) : (!llvm.ptr, i64) -> !llvm.ptr
      %rp = layout.addr %s, @tc_slot::@refs : !llvm.ptr
      %r0 = llvm.atomicrmw add %rp, %c1 monotonic : !llvm.ptr, i64
      %v = layout.load %s, @tc_slot::@value : !llvm.ptr -> !llvm.ptr
      llvm.store %v, %vout : !llvm.ptr, !llvm.ptr
      %vis = layout.load %s, @tc_slot::@visited : !llvm.ptr -> i32
      %z32 = arith.constant 0 : i32
      %fresh = arith.cmpi eq, %vis, %z32 : i32
      scf.if %fresh {
        %one32 = arith.constant 1 : i32
        layout.store %one32, %s, @tc_slot::@visited : i32, !llvm.ptr
      }
    }
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    return %f#0 : i64
  }

  func.func private @shard_put(%c: !llvm.ptr, %h: i64, %key: !llvm.ptr, %klen: i64, %val: !llvm.ptr, %vb: i64, %vout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %maxb = layout.load %c, @tc_shard::@max_bytes : !llvm.ptr -> i64
    %vfits = arith.cmpi sle, %vb, %maxb : i64
    // Key lengths are kept in 31 bits (@tc_slot::@klen).
    %kmax = arith.constant 2147483647 : i64
    %kfits = arith.cmpi ule, %klen, %kmax : i64
    %fits = arith.andi %vfits, %kfits : i1
    cf.cond_br %fits, ^alloc, ^nospc_nolock
  ^alloc:
    %k1 = arith.maxsi %klen, %c1 : i64
    %kc = llvm.call @alloc(%k1) : (i64) -> !llvm.ptr
    %kok = llvm.icmp "ne" %kc, %null : !llvm.ptr
    cf.cond_br %kok, ^locked, ^nomem
  ^locked:
    %cp = llvm.call @memcpy(%kc, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %lock = layout.addr %c, @tc_shard::@lock : !llvm.ptr
    llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
    %f:2 = func.call @find(%c, %h, %key, %klen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i64)
    %dup = arith.cmpi sge, %f#0, %c0 : i64
    cf.cond_br %dup, ^existing, ^collide
  ^existing:
    // Inserted by another CPU meanwhile: keep that entry.
    %es = func.call @slot(%c, %f#0) : (!llvm.ptr, i64) -> !llvm.ptr
    %erp = layout.addr %es, @tc_slot::@refs : !llvm.ptr
    %er0 = llvm.atomicrmw add %erp, %c1 monotonic : !llvm.ptr, i64
    %ev = layout.load %es, @tc_slot::@value : !llvm.ptr -> !llvm.ptr
    llvm.store %ev, %vout : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    llvm.call @free(%kc) : (!llvm.ptr) -> ()
    llvm.call @free(%val) : (!llvm.ptr) -> ()
    return %f#0 : i64
  ^collide:
    // Another key under the same hash: replaced unless pinned.
    %other = arith.cmpi sge, %f#1, %c0 : i64
    cf.cond_br %other, ^replace, ^room
  ^replace:
    %os = func.call @slot(%c, %f#1) : (!llvm.ptr, i64) -> !llvm.ptr
    %orf = layout.load %os, @tc_slot::@refs atomic acquire : !llvm.ptr -> i64
    %opin = arith.cmpi ne, %orf, %c0 : i64
    cf.cond_br %opin, ^nospc, ^dropold
  ^dropold:
    func.call @drop(%c, %f#1) : (!llvm.ptr, i64) -> ()
    cf.br ^room
  ^room:
    // Evict until one more entry of vb bytes fits both bounds.
    %cap = layout.load %c, @tc_shard::@cap : !llvm.ptr -> i64
    %ok = scf.while (%go = %c0) : (i64) -> i1 {
      %n = layout.load %c, @tc_shard::@count : !llvm.ptr -> i64
      %b = layout.load %c, @tc_shard::@bytes : !llvm.ptr -> i64
      %nb = arith.addi %b, %vb : i64
      %full = arith.cmpi sge, %n, %cap : i64
      %over = arith.cmpi sgt, %nb, %maxb : i64
      %need = arith.ori %full, %over : i1
      // 1: evicted one, look again; 0: fits; -1: only pinned entries left.
      %st = scf.if %need -> (i64) {
        %x = func.call @victim(%c) : (!llvm.ptr) -> i64
        %can = arith.cmpi sge, %x, %c0 : i64
        scf.if %can {
          func.call @drop(%c, %x) : (!llvm.ptr, i64) -> ()
        }
        %cm1 = arith.constant -1 : i64
        %r = arith.select %can, %c1, %cm1 : i64
        scf.yield %r : i64
      } else {
        scf.yield %c0 : i64
      }
      %cont = arith.cmpi eq, %st, %c1 : i64
      %fine = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%cont) %fine : i1
    } do {
    ^bb0(%d: i1):
      scf.yield %c0 : i64
    }
    cf.cond_br %ok, ^insert, ^nospc
  ^insert:
    %i = layout.load %c, @tc_shard::@free : !llvm.ptr -> i64
    %s = func.call @slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %nf = layout.load %s, @tc_slot::@next : !llvm.ptr -> i64
    %ix = layout.load %c, @tc_shard::@index : !llvm.ptr -> !llvm.ptr
    %pr = llvm.call @hm_put(%ix, %h, %i) : (!llvm.ptr, i64, i64) -> i64
    %pok = arith.cmpi sge, %pr, %c0 : i64
    cf.cond_br %pok, ^link, ^nomem_locked
  ^link:
    layout.store %nf, %c, @tc_shard::@free : i64, !llvm.ptr
    layout.store %h, %s, @tc_slot::@hash : i64, !llvm.ptr
    layout.store %kc, %s, @tc_slot::@key : !llvm.ptr, !llvm.ptr
    %kl32 = arith.trunci %klen : i64 to i32
    layout.store %kl32, %s, @tc_slot::@klen : i32, !llvm.ptr
    %z32i = arith.constant 0 : i32
    layout.store %z32i, %s, @tc_slot::@visited : i32, !llvm.ptr
    layout.store %val, %s, @tc_slot::@value : !llvm.ptr, !llvm.ptr
    layout.store %vb, %s, @tc_slot::@vbytes : i64, !llvm.ptr
    layout.store %c1, %s, @tc_slot::@refs : i64, !llvm.ptr
    func.call @push_front(%c, %i) : (!llvm.ptr, i64) -> ()
    %n0 = layout.load %c, @tc_shard::@count : !llvm.ptr -> i64
    %n1 = arith.addi %n0, %c1 : i64
    layout.store %n1, %c, @tc_shard::@count : i64, !llvm.ptr
    %b0 = layout.load %c, @tc_shard::@bytes : !llvm.ptr -> i64
    %b1 = arith.addi %b0, %vb : i64
    layout.store %b1, %c, @tc_shard::@bytes : i64, !llvm.ptr
    llvm.store %val, %vout : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    return %i : i64
  ^nomem_locked:
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    llvm.call @free(%kc) : (!llvm.ptr) -> ()
    return %enomem : i64
  ^nospc:
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    llvm.call @free(%kc) : (!llvm.ptr) -> ()
    return %enospc : i64
  ^nospc_nolock:
    return %enospc : i64
  ^nomem:
    return %enomem : i64
  }

  func.func private @shard_release(%c: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %s = func.call @slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %rp = layout.addr %s, @tc_slot::@refs : !llvm.ptr
    %r0 = llvm.atomicrmw sub %rp, %c1 release : !llvm.ptr, i64
    return
  }
  //===-- shards --------------------------------------------------------===//

  // The shard of key hash h: its top bits (the shard's Swiss table uses
  // the low ones).
  func.func private @shard_of(%c: !llvm.ptr, %h: i64) -> (!llvm.ptr, i64) {
    %c58 = arith.constant 58 : i64
    %mask = layout.load %c, @text_cache::@mask : !llvm.ptr -> i64
    %top = arith.shrui %h, %c58 : i64
    %k = arith.andi %top, %mask : i64
    %sh = layout.load %c, @text_cache::@shards : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %sh[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %s = llvm.load %p : !llvm.ptr -> !llvm.ptr
    return %s, %k : !llvm.ptr, i64
  }

  func.func @text_cache_new(%cap: i64, %maxb: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cp = arith.cmpi sgt, %cap, %c0 : i64
    %bp = arith.cmpi sgt, %maxb, %c0 : i64
    %args = arith.andi %cp, %bp : i1
    cf.cond_br %args, ^size, ^fail
  ^size:
    // Shards: the smallest power of two >= 4 x the CPUs, at most 64 (the
    // hash's top 6 bits), halved while a shard would hold fewer than 16
    // entries or 64 KiB.
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu1 = llvm.load %cg : !llvm.ptr -> i64
    %c4s = arith.constant 4 : i64
    %ncpu = arith.muli %ncpu1, %c4s : i64
    %minb = arith.constant 65536 : i64
    %p2 = scf.while (%k = %c1) : (i64) -> i64 {
      %less = arith.cmpi slt, %k, %ncpu : i64
      %room = arith.cmpi slt, %k, %c64 : i64
      %go = arith.andi %less, %room : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %k2 = arith.shli %k, %c1 : i64
      scf.yield %k2 : i64
    }
    %ns = scf.while (%k = %p2) : (i64) -> i64 {
      %big = arith.cmpi sgt, %k, %c1 : i64
      %pc = arith.divui %cap, %k : i64
      %pb = arith.divui %maxb, %k : i64
      %fewc = arith.cmpi slt, %pc, %c16 : i64
      %fewb = arith.cmpi slt, %pb, %minb : i64
      %few = arith.ori %fewc, %fewb : i1
      %go = arith.andi %big, %few : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %k2 = arith.shrui %k, %c1 : i64
      scf.yield %k2 : i64
    }
    %nsm = arith.subi %ns, %c1 : i64
    %pc0 = arith.addi %cap, %nsm : i64
    %per = arith.divui %pc0, %ns : i64
    %perb = arith.divui %maxb, %ns : i64
    %hsz = layout.size @text_cache
    %c = llvm.call @alloc_zeroed(%hsz) : (i64) -> !llvm.ptr
    %ab = arith.muli %ns, %c8 : i64
    %arr = llvm.call @alloc_zeroed(%ab) : (i64) -> !llvm.ptr
    %k1 = llvm.icmp "ne" %c, %null : !llvm.ptr
    %k2 = llvm.icmp "ne" %arr, %null : !llvm.ptr
    %ok0 = arith.andi %k1, %k2 : i1
    cf.cond_br %ok0, ^shards, ^undo
  ^shards:
    layout.store %nsm, %c, @text_cache::@mask : i64, !llvm.ptr
    layout.store %per, %c, @text_cache::@per : i64, !llvm.ptr
    layout.store %arr, %c, @text_cache::@shards : !llvm.ptr, !llvm.ptr
    %made = scf.for %k = %c0 to %ns step %c1 iter_args(%all = %ok0) -> (i1) : i64 {
      %sh = func.call @shard_new(%per, %perb) : (i64, i64) -> !llvm.ptr
      %p = llvm.getelementptr %arr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %sh, %p : !llvm.ptr, !llvm.ptr
      %got = llvm.icmp "ne" %sh, %null : !llvm.ptr
      %a2 = arith.andi %all, %got : i1
      scf.yield %a2 : i1
    }
    cf.cond_br %made, ^ok, ^undo
  ^ok:
    return %c : !llvm.ptr
  ^undo:
    // Every shard made so far is empty: its parts go back.
    scf.if %k2 {
      scf.for %k = %c0 to %ns step %c1 : i64 {
        %p = llvm.getelementptr %arr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %sh = llvm.load %p : !llvm.ptr -> !llvm.ptr
        %got = llvm.icmp "ne" %sh, %null : !llvm.ptr
        scf.if %got {
          %ix = layout.load %sh, @tc_shard::@index : !llvm.ptr -> !llvm.ptr
          %sl = layout.load %sh, @tc_shard::@slots : !llvm.ptr -> !llvm.ptr
          llvm.call @hm_destroy(%ix) : (!llvm.ptr) -> ()
          llvm.call @free(%sl) : (!llvm.ptr) -> ()
          llvm.call @free(%sh) : (!llvm.ptr) -> ()
        }
      }
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
    }
    scf.if %k1 {
      llvm.call @free(%c) : (!llvm.ptr) -> ()
    }
    cf.br ^fail
  ^fail:
    return %null : !llvm.ptr
  }

  // Slot handles are shard * per + the shard's slot.
  func.func @text_cache_get(%c: !llvm.ptr, %h: i64, %key: !llvm.ptr, %klen: i64, %vout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %sh, %k = func.call @shard_of(%c, %h) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %r = func.call @shard_get(%sh, %h, %key, %klen, %vout) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %r, %c0 : i64
    %per = layout.load %c, @text_cache::@per : !llvm.ptr -> i64
    %base = arith.muli %k, %per : i64
    %g = arith.addi %base, %r : i64
    %res = arith.select %ok, %g, %r : i64
    return %res : i64
  }

  func.func @text_cache_put(%c: !llvm.ptr, %h: i64, %key: !llvm.ptr, %klen: i64, %val: !llvm.ptr, %vb: i64, %vout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %sh, %k = func.call @shard_of(%c, %h) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %r = func.call @shard_put(%sh, %h, %key, %klen, %val, %vb, %vout) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %r, %c0 : i64
    %per = layout.load %c, @text_cache::@per : !llvm.ptr -> i64
    %base = arith.muli %k, %per : i64
    %g = arith.addi %base, %r : i64
    %res = arith.select %ok, %g, %r : i64
    return %res : i64
  }

  func.func @text_cache_release(%c: !llvm.ptr, %i: i64) {
    %per = layout.load %c, @text_cache::@per : !llvm.ptr -> i64
    %k = arith.divui %i, %per : i64
    %l = arith.remui %i, %per : i64
    %arr = layout.load %c, @text_cache::@shards : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %arr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %sh = llvm.load %p : !llvm.ptr -> !llvm.ptr
    func.call @shard_release(%sh, %l) : (!llvm.ptr, i64) -> ()
    return
  }
}
