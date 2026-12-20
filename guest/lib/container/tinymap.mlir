// Inline tiny map: a u64 -> u64 map for collections that are usually a
// handful of entries and occasionally hundreds (spec 26.3), such as the
// streams of one QUIC or HTTP/3 connection.
//
// Representation (layout @tinymap, guest/layout/tinymap.mlir): the keys
// and the values in two parallel dense arrays, the first TM_INLINE (8) of
// each inside the instance (LLVM's SmallVector/SmallDenseMap and Abseil's
// InlinedVector: no allocation for the common small case; a zeroed instance
// is an empty map).  Beyond that both move to heap arrays that double.
// Lookup compares the key with eight keys at a time (vector<8xi64>
// equality: two vpcmpeqq on AVX2, a movmsk to a lane mask, cttz for the
// position) and stops at the first hit; the keys are contiguous, so n keys
// cost n / 8 cache lines and no pointer is followed.  A linear scan beats
// hashing only while it is short: above TM_SCAN (32) entries a Swiss table
// (hashmap.mlir) maps key -> position and answers lookups in O(1)
// expected; it is dropped again at TM_SCAN / 2 entries (hysteresis, so a
// map oscillating around the threshold does not rebuild it on every
// change).
//
// Measured (test_tinymap_bench, guest/test/lib/container/tinymap_test.mlir:
// 64 maps, random map and key per lookup, ns per lookup, fastest of 15
// rounds): the scan costs 6.4 ns from 1 to 8 entries and 7.6 ns at 16; the
// indexed lookup is a Swiss lookup plus the value load, 12-14 ns, so the
// scan stays ahead up to about 32 entries (a scan-only run measured 21.7
// against 32.3 ns from 32 to 48 entries on a loaded host).  Against what it
// replaced: the QUIC stream table (pointers, every stream's id loaded) 3.4
// ns at 1 stream, 8.3 at 8, 16 at 16, 1.8 us at 256; the HTTP/3 stream
// list 2.0 ns at 1, 6.4 at 8, 15 at 16, 7.9 us at 256.  The tiny map is
// 3-4 ns slower below 8 entries and equal or faster from 8 on, with no
// linear worst case.
//
// Removal moves the last entry into the hole (swap-remove), so positions
// 0..n-1 stay dense: iteration is a plain loop over tm_len, and a loop may
// remove the entry at its position with tm_del_at and revisit that position.
// Storage never shrinks before tm_clear.
//
// API (m: a @tinymap, zeroed before first use):
//   tm_len(m) -> n                    entries, at positions 0..n-1
//   tm_val(m, i) -> value             0 <= i < n
//   tm_get(m, key, miss) -> key's value | miss
//   tm_put(m, key, val) -> 0 inserted | 1 updated | -1 no memory (map
//       unchanged)
//   tm_del_at(m, i)                   removes position i; the last entry
//       moves to i
//   tm_del(m, key) -> 1 removed | 0 absent
//   tm_clear(m)                       frees the heap arrays and the index;
//       m is empty again
//
// Complexity: tm_get O(n / 8) vector compares for n <= TM_SCAN, else
// O(1) expected; tm_put amortised O(1) plus the lookup (doubling; building
// the index is O(TM_SCAN) once per crossing); tm_del_at O(1) expected.
// Space: 168-byte instance, 16 bytes per entry on the heap beyond 8, plus
// the index (17 bytes per slot) above TM_SCAN.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64

  // The key and value arrays: the heap ones once allocated, else inline.
  func.func private @karr(%m: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = layout.load %m, @tinymap::@keys : !llvm.ptr -> !llvm.ptr
    %i = layout.addr %m, @tinymap::@ikeys : !llvm.ptr
    %heap = llvm.icmp "ne" %h, %null : !llvm.ptr
    %r = llvm.select %heap, %h, %i : i1, !llvm.ptr
    return %r : !llvm.ptr
  }
  func.func private @varr(%m: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = layout.load %m, @tinymap::@vals : !llvm.ptr -> !llvm.ptr
    %i = layout.addr %m, @tinymap::@ivals : !llvm.ptr
    %heap = llvm.icmp "ne" %h, %null : !llvm.ptr
    %r = llvm.select %heap, %h, %i : i1, !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @tm_len(%m: !llvm.ptr) -> i64 {
    %n = layout.load %m, @tinymap::@n : !llvm.ptr -> i64
    return %n : i64
  }
  func.func @tm_val(%m: !llvm.ptr, %i: i64) -> i64 {
    %a = func.call @varr(%m) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Position of key among k[0, n), or -1.  The arrays hold a multiple of 8
  // entries (8 inline, doubling from 16), so every 8-key load is in bounds;
  // lanes at n or above are masked off.
  func.func private @scan(%k: !llvm.ptr, %n: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %m1 = arith.constant -1 : i64
    %splat = vector.broadcast %key : i64 to vector<8xi64>
    %r:2 = scf.while (%base = %c0, %found = %m1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %base, %n : i64
      %none = arith.cmpi slt, %found, %c0 : i64
      %go = arith.andi %more, %none : i1
      scf.condition(%go) %base, %found : i64, i64
    } do {
    ^bb0(%b: i64, %f: i64):
      %p = llvm.getelementptr %k[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> vector<8xi64>
      %e = arith.cmpi eq, %v, %splat : vector<8xi64>
      %m8 = llvm.bitcast %e : vector<8xi1> to i8
      %m = arith.extui %m8 : i8 to i64
      %rem = arith.subi %n, %b : i64
      %part = arith.cmpi ult, %rem, %c8 : i64
      %sh = arith.shli %c1, %rem : i64
      %low = arith.subi %sh, %c1 : i64
      %lim = arith.select %part, %low, %c255 : i64
      %hits = arith.andi %m, %lim : i64
      %hit = arith.cmpi ne, %hits, %c0 : i64
      %j = math.cttz %hits : i64
      %at = arith.addi %b, %j : i64
      %f2 = arith.select %hit, %at, %f : i64
      %b2 = arith.addi %b, %c8 : i64
      scf.yield %b2, %f2 : i64, i64
    }
    return %r#1 : i64
  }

  // Position of key, or -1.
  func.func private @tm_find(%m: !llvm.ptr, %key: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ix = layout.load %m, @tinymap::@index : !llvm.ptr -> !llvm.ptr
    %indexed = llvm.icmp "ne" %ix, %null : !llvm.ptr
    %r = scf.if %indexed -> (i64) {
      %got = llvm.call @hm_get(%ix, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %hit = arith.cmpi eq, %got, %c1 : i64
      %pos = llvm.load %out : !llvm.ptr -> i64
      %v = arith.select %hit, %pos, %m1 : i64
      scf.yield %v : i64
    } else {
      %n = layout.load %m, @tinymap::@n : !llvm.ptr -> i64
      %k = func.call @karr(%m) : (!llvm.ptr) -> !llvm.ptr
      %v = func.call @scan(%k, %n, %key) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Up to TM_SCAN entries the scan answers (an index kept in the
  // hysteresis band below TM_SCAN is not consulted); above, the index.
  func.func @tm_get(%m: !llvm.ptr, %key: i64, %miss: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %scanmax = layout.constant @TM_SCAN
    %n = layout.load %m, @tinymap::@n : !llvm.ptr -> i64
    %small = arith.cmpi sle, %n, %scanmax : i64
    %r = scf.if %small -> (i64) {
      %k = func.call @karr(%m) : (!llvm.ptr) -> !llvm.ptr
      %pos = func.call @scan(%k, %n, %key) : (!llvm.ptr, i64, i64) -> i64
      %have = arith.cmpi sge, %pos, %c0 : i64
      %v = scf.if %have -> (i64) {
        %va = func.call @varr(%m) : (!llvm.ptr) -> !llvm.ptr
        %vp = llvm.getelementptr %va[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %vp : !llvm.ptr -> i64
        scf.yield %x : i64
      } else {
        scf.yield %miss : i64
      }
      scf.yield %v : i64
    } else {
      %ix = layout.load %m, @tinymap::@index : !llvm.ptr -> !llvm.ptr
      %got = llvm.call @hm_get(%ix, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %hit = arith.cmpi eq, %got, %c1 : i64
      %pos = llvm.load %out : !llvm.ptr -> i64
      %v = scf.if %hit -> (i64) {
        %va = func.call @varr(%m) : (!llvm.ptr) -> !llvm.ptr
        %vp = llvm.getelementptr %va[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %vp : !llvm.ptr -> i64
        scf.yield %x : i64
      } else {
        scf.yield %miss : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Room for one more entry: the arrays double when full (inline 8, then
  // 16, 32, ...).  false when out of memory (nothing changed).
  func.func private @reserve(%m: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %inl = layout.constant @TM_INLINE
    %n = layout.load %m, @tinymap::@n : !llvm.ptr -> i64
    %hc = layout.load %m, @tinymap::@cap : !llvm.ptr -> i64
    %onheap = arith.cmpi ne, %hc, %c0 : i64
    %cap = arith.select %onheap, %hc, %inl : i64
    %full = arith.cmpi eq, %n, %cap : i64
    %r = scf.if %full -> (i1) {
      %ncap = arith.muli %cap, %c2 : i64
      %bytes = arith.muli %ncap, %c8 : i64
      %nk = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %nv = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %okk = llvm.icmp "ne" %nk, %null : !llvm.ptr
      %okv = llvm.icmp "ne" %nv, %null : !llvm.ptr
      %ok = arith.andi %okk, %okv : i1
      scf.if %ok {
        %ok_k = func.call @karr(%m) : (!llvm.ptr) -> !llvm.ptr
        %ok_v = func.call @varr(%m) : (!llvm.ptr) -> !llvm.ptr
        %used = arith.muli %n, %c8 : i64
        %x = llvm.call @memcpy(%nk, %ok_k, %used) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %y = llvm.call @memcpy(%nv, %ok_v, %used) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.if %onheap {
          llvm.call @free(%ok_k) : (!llvm.ptr) -> ()
          llvm.call @free(%ok_v) : (!llvm.ptr) -> ()
        }
        layout.store %nk, %m, @tinymap::@keys : !llvm.ptr, !llvm.ptr
        layout.store %nv, %m, @tinymap::@vals : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %m, @tinymap::@cap : i64, !llvm.ptr
      } else {
        llvm.call @free(%nk) : (!llvm.ptr) -> ()
        llvm.call @free(%nv) : (!llvm.ptr) -> ()
      }
      scf.yield %ok : i1
    } else {
      scf.yield %t : i1
    }
    return %r : i1
  }

  // A Swiss index of keys[0, n) (positions as values), or null when out of
  // memory.
  func.func private @build_index(%k: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cap = arith.muli %n, %c2 : i64
    %ix = llvm.call @hm_create(%cap) : (i64) -> !llvm.ptr
    %made = llvm.icmp "ne" %ix, %null : !llvm.ptr
    %r = scf.if %made -> (!llvm.ptr) {
      %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %p = llvm.getelementptr %k[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %key = llvm.load %p : !llvm.ptr -> i64
        %s = llvm.call @hm_put(%ix, %key, %i) : (!llvm.ptr, i64, i64) -> i64
        %f = arith.cmpi slt, %s, %c0 : i64
        %fi = arith.extui %f : i1 to i64
        %b2 = arith.ori %b, %fi : i64
        scf.yield %b2 : i64
      }
      %failed = arith.cmpi ne, %bad, %c0 : i64
      %v = scf.if %failed -> (!llvm.ptr) {
        llvm.call @hm_destroy(%ix) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      } else {
        scf.yield %ix : !llvm.ptr
      }
      scf.yield %v : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @tm_put(%m: !llvm.ptr, %key: i64, %val: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pos = func.call @tm_find(%m, %key) : (!llvm.ptr, i64) -> i64
    %have = arith.cmpi sge, %pos, %c0 : i64
    cf.cond_br %have, ^update, ^insert
  ^update:
    %va = func.call @varr(%m) : (!llvm.ptr) -> !llvm.ptr
    %vp = llvm.getelementptr %va[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %val, %vp : i64, !llvm.ptr
    return %c1 : i64
  ^insert:
    %room = func.call @reserve(%m) : (!llvm.ptr) -> i1
    cf.cond_br %room, ^index, ^nomem
  ^index:
    %n = layout.load %m, @tinymap::@n : !llvm.ptr -> i64
    %k = func.call @karr(%m) : (!llvm.ptr) -> !llvm.ptr
    %v = func.call @varr(%m) : (!llvm.ptr) -> !llvm.ptr
    %kp = llvm.getelementptr %k[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %vp2 = llvm.getelementptr %v[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %key, %kp : i64, !llvm.ptr
    llvm.store %val, %vp2 : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    %ix = layout.load %m, @tinymap::@index : !llvm.ptr -> !llvm.ptr
    %indexed = llvm.icmp "ne" %ix, %null : !llvm.ptr
    %scanmax = layout.constant @TM_SCAN
    %big = arith.cmpi sgt, %n1, %scanmax : i64
    %ok = scf.if %indexed -> (i1) {
      %s = llvm.call @hm_put(%ix, %key, %n) : (!llvm.ptr, i64, i64) -> i64
      %fine = arith.cmpi sge, %s, %c0 : i64
      scf.yield %fine : i1
    } else {
      %t = arith.constant true
      %b = scf.if %big -> (i1) {
        %nix = func.call @build_index(%k, %n1) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %nix, %m, @tinymap::@index : !llvm.ptr, !llvm.ptr
        %built = llvm.icmp "ne" %nix, %null : !llvm.ptr
        scf.yield %built : i1
      } else {
        scf.yield %t : i1
      }
      scf.yield %b : i1
    }
    cf.cond_br %ok, ^done, ^nomem
  ^done:
    layout.store %n1, %m, @tinymap::@n : i64, !llvm.ptr
    return %c0 : i64
  ^nomem:
    return %m1 : i64
  }

  func.func @tm_del_at(%m: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %m, @tinymap::@n : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    %k = func.call @karr(%m) : (!llvm.ptr) -> !llvm.ptr
    %v = func.call @varr(%m) : (!llvm.ptr) -> !llvm.ptr
    %kp = llvm.getelementptr %k[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %vp = llvm.getelementptr %v[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %key = llvm.load %kp : !llvm.ptr -> i64
    %ix = layout.load %m, @tinymap::@index : !llvm.ptr -> !llvm.ptr
    %indexed = llvm.icmp "ne" %ix, %null : !llvm.ptr
    scf.if %indexed {
      %d = llvm.call @hm_del(%ix, %key) : (!llvm.ptr, i64) -> i64
    }
    %moved = arith.cmpi ne, %i, %last : i64
    scf.if %moved {
      %lkp = llvm.getelementptr %k[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %lvp = llvm.getelementptr %v[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %lk = llvm.load %lkp : !llvm.ptr -> i64
      %lv = llvm.load %lvp : !llvm.ptr -> i64
      llvm.store %lk, %kp : i64, !llvm.ptr
      llvm.store %lv, %vp : i64, !llvm.ptr
      scf.if %indexed {
        // An update of a present key: hm_put allocates nothing.
        %u = llvm.call @hm_put(%ix, %lk, %i) : (!llvm.ptr, i64, i64) -> i64
      }
    }
    layout.store %last, %m, @tinymap::@n : i64, !llvm.ptr
    %scanmax = layout.constant @TM_SCAN
    %half = arith.divui %scanmax, %c2 : i64
    %small = arith.cmpi sle, %last, %half : i64
    %drop = arith.andi %indexed, %small : i1
    scf.if %drop {
      llvm.call @hm_destroy(%ix) : (!llvm.ptr) -> ()
      layout.store %null, %m, @tinymap::@index : !llvm.ptr, !llvm.ptr
    }
    return
  }

  func.func @tm_del(%m: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %pos = func.call @tm_find(%m, %key) : (!llvm.ptr, i64) -> i64
    %have = arith.cmpi sge, %pos, %c0 : i64
    scf.if %have {
      func.call @tm_del_at(%m, %pos) : (!llvm.ptr, i64) -> ()
    }
    %r = arith.extui %have : i1 to i64
    return %r : i64
  }

  func.func @tm_clear(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hk = layout.load %m, @tinymap::@keys : !llvm.ptr -> !llvm.ptr
    %hv = layout.load %m, @tinymap::@vals : !llvm.ptr -> !llvm.ptr
    %ix = layout.load %m, @tinymap::@index : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%hk) : (!llvm.ptr) -> ()
    llvm.call @free(%hv) : (!llvm.ptr) -> ()
    %indexed = llvm.icmp "ne" %ix, %null : !llvm.ptr
    scf.if %indexed {
      llvm.call @hm_destroy(%ix) : (!llvm.ptr) -> ()
    }
    layout.store %c0, %m, @tinymap::@n : i64, !llvm.ptr
    layout.store %c0, %m, @tinymap::@cap : i64, !llvm.ptr
    layout.store %null, %m, @tinymap::@keys : !llvm.ptr, !llvm.ptr
    layout.store %null, %m, @tinymap::@vals : !llvm.ptr, !llvm.ptr
    layout.store %null, %m, @tinymap::@index : !llvm.ptr, !llvm.ptr
    return
  }
}
