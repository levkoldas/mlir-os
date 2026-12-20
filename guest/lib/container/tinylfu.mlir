// TinyLFU frequency sketch for cache admission (Einziger, Friedman, Manes,
// "TinyLFU: A Highly Efficient Cache Admission Policy", ACM Transactions on
// Storage 13(4), 2017; the sketch Caffeine's W-TinyLFU uses, Manes,
// github.com/ben-manes/caffeine FrequencySketch).  It approximates how often
// each i64 key was accessed during the last W accesses, so an admission
// policy can let a new item into a full cache only when it is accessed more
// often than the item it would displace (store/cache.mlir).
//
// Structure:
//   * a count-min sketch (Cormode, Muthukrishnan, "An improved data stream
//     summary: the count-min sketch and its applications", J. Algorithms
//     55(1), 2005) of @TLFU_ROWS rows of `width` 4-bit saturating counters
//     (15 max), packed 16 to a u64, laid out in 64-byte blocks of 8 words
//     as Caffeine's FrequencySketch (since 3.1): h1 = mix64(key) picks
//     the key's block, and byte i of h2 = mix64(h1) its row-i counter
//     inside it (word 2 i + bit 0, nibble bits 1..4), so one access
//     touches one cache line instead of one line per row.  Updates are
//     conservative ("minimal increment", TinyLFU §3.4.2:
//     only the counters equal to the current minimum grow), which keeps
//     the overestimate of count-min smaller;
//   * aging (TinyLFU §3.3 "reset"): after W = 10 x capacity recorded
//     accesses every counter is halved (one shift and mask per word) and
//     the doorkeeper is cleared, so the sketch reflects recent frequency;
//   * a doorkeeper (TinyLFU §3.4.2): a blocked Bloom filter (one 512-bit
//     block per key, chosen by the high half of h1, its @TLFU_DOOR_K bits
//     from 9-bit slices of h2's bits 28..63; Putze, Sanders, Singler, JEA
//     2009, as lib/container/bloom.mlir) in front of the counters.  A key's first access within
//     a sample only sets its doorkeeper bits; later ones increment the
//     counters.  One-hit wonders, the bulk of a scan, thus never reach the
//     counters, which may be small.  An estimate adds 1 when the key passes
//     the doorkeeper.
// This is a different structure from a plain count-min sketch (no aging,
// wide counters): the 4-bit saturating counters, periodic halving and the
// doorkeeper are what make it an admission filter.
//
// Sizing (tlfu_create(capacity)): width = 2^ceil(log2(max(4 cap, 64)))
// counters per row (2 width bytes for the table, width / 32 blocks), W =
// 10 cap, doorkeeper 2^ceil(log2(max(8 W, 512))) bits (8 bits per sampled
// key: about 2.6% false positives with 4 bits in a 512-bit block, 2.4%
// unblocked).  Not thread-safe: callers serialise
// (the cache calls it under its shard lock).
//
// API:
//   tlfu_create(capacity) -> ptr | null (capacity < 1 or out of memory)
//   tlfu_destroy(t)
//   tlfu_record(t, key)                one access
//   tlfu_estimate(t, key) -> 0..16     frequency in the current sample
//   tlfu_admit(t, cand, victim) -> i1  estimate(cand) > estimate(victim)
//   tlfu_resets(t) -> agings done
//
// Complexity: record and estimate O(rows + doorkeeper bits) = O(1), two
// cache lines (counter block, doorkeeper block); an
// aging pass O(width) words every W accesses, O(1) amortised.  Space
// 2 width + doorkeeper bits / 8 + 64 bytes (about 24 bytes per entry of
// capacity).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @mix64(i64) -> i64

  // Smallest power of two >= max(n, lo).
  func.func private @tl_pow2(%n: i64, %lo: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %want = arith.maxui %n, %lo : i64
    %p = scf.while (%x = %c1) : (i64) -> i64 {
      %small = arith.cmpi ult, %x, %want : i64
      scf.condition(%small) %x : i64
    } do {
    ^bb0(%y: i64):
      %y2 = arith.shli %y, %c1 : i64
      scf.yield %y2 : i64
    }
    return %p : i64
  }

  func.func private @tl_hash(%key: i64) -> (i64, i64) {
    %h1 = llvm.call @mix64(%key) : (i64) -> i64
    %h2 = llvm.call @mix64(%h1) : (i64) -> i64
    return %h1, %h2 : i64, i64
  }

  // Word and bit shift of row i's counter for the hash pair: word 2 i +
  // (byte i of h2 & 1) of h1's block, nibble (byte i of h2 >> 1) & 15.
  func.func private @tl_slot(%t: !llvm.ptr, %h1: i64, %h2: i64, %i: i64) -> (!llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c15 = arith.constant 15 : i64
    %bm = layout.load %t, @tlfu::@bmask : !llvm.ptr -> i64
    %tab = layout.load %t, @tlfu::@table : !llvm.ptr -> !llvm.ptr
    %blk = arith.andi %h1, %bm : i64
    %base = arith.shli %blk, %c3 : i64
    %i8 = arith.shli %i, %c3 : i64
    %h = arith.shrui %h2, %i8 : i64
    %off = arith.andi %h, %c1 : i64
    %h1s = arith.shrui %h, %c1 : i64
    %n = arith.andi %h1s, %c15 : i64
    %i2 = arith.shli %i, %c1 : i64
    %w0 = arith.addi %base, %i2 : i64
    %w = arith.addi %w0, %off : i64
    %sh = arith.shli %n, %c2 : i64
    %p = llvm.getelementptr inbounds %tab[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p, %sh : !llvm.ptr, i64
  }

  func.func private @tl_min(%t: !llvm.ptr, %h1: i64, %h2: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %rows = layout.constant @TLFU_ROWS
    %top = layout.constant @TLFU_MAX
    %m = scf.for %i = %c0 to %rows step %c1 iter_args(%acc = %top) -> (i64) : i64 {
      %p, %sh = func.call @tl_slot(%t, %h1, %h2, %i) : (!llvm.ptr, i64, i64, i64) -> (!llvm.ptr, i64)
      %w = llvm.load %p : !llvm.ptr -> i64
      %s = arith.shrui %w, %sh : i64
      %v = arith.andi %s, %c15 : i64
      %a = arith.minui %acc, %v : i64
      scf.yield %a : i64
    }
    return %m : i64
  }

  // True when every doorkeeper bit of the key was set; sets them when set.
  // The bits lie in the 512-bit block (h1 >> 32) & dbmask, at 9-bit
  // slices of h2 from bit 28 on.
  func.func private @tl_door(%t: !llvm.ptr, %h1: i64, %h2: i64, %set: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c511 = arith.constant 511 : i64
    %true = arith.constant true
    %k = layout.constant @TLFU_DOOR_K
    %dbm = layout.load %t, @tlfu::@dbmask : !llvm.ptr -> i64
    %door = layout.load %t, @tlfu::@door : !llvm.ptr -> !llvm.ptr
    %hi = arith.shrui %h1, %c32 : i64
    %blk = arith.andi %hi, %dbm : i64
    %base = arith.shli %blk, %c3 : i64
    %all = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %i9 = arith.muli %i, %c9 : i64
      %s = arith.addi %i9, %c28 : i64
      %hs = arith.shrui %h2, %s : i64
      %b = arith.andi %hs, %c511 : i64
      %wi0 = arith.shrui %b, %c6 : i64
      %wi = arith.addi %base, %wi0 : i64
      %bi = arith.andi %b, %c63 : i64
      %m = arith.shli %c1, %bi : i64
      %p = llvm.getelementptr inbounds %door[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %p : !llvm.ptr -> i64
      %hit = arith.andi %w, %m : i64
      %on = arith.cmpi ne, %hit, %c0 : i64
      scf.if %set {
        %w2 = arith.ori %w, %m : i64
        llvm.store %w2, %p : i64, !llvm.ptr
      }
      %a = arith.andi %acc, %on : i1
      scf.yield %a : i1
    }
    return %all : i1
  }

  // Halves every counter and clears the doorkeeper.
  func.func private @tl_age(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %z8 = arith.constant 0 : i8
    %low3 = arith.constant 8608480567731124087 : i64
    %tab = layout.load %t, @tlfu::@table : !llvm.ptr -> !llvm.ptr
    %nw = layout.load %t, @tlfu::@words : !llvm.ptr -> i64
    scf.for %i = %c0 to %nw step %c1 : i64 {
      %p = llvm.getelementptr %tab[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %p : !llvm.ptr -> i64
      %h = arith.shrui %w, %c1 : i64
      %v = arith.andi %h, %low3 : i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    %dbm = layout.load %t, @tlfu::@dbmask : !llvm.ptr -> i64
    %blocks = arith.addi %dbm, %c1 : i64
    %c6 = arith.constant 6 : i64
    %bytes = arith.shli %blocks, %c6 : i64
    %door = layout.load %t, @tlfu::@door : !llvm.ptr -> !llvm.ptr
    %m = llvm.call @memset(%door, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %a = layout.load %t, @tlfu::@adds : !llvm.ptr -> i64
    %a2 = arith.shrui %a, %c1 : i64
    layout.store %a2, %t, @tlfu::@adds : i64, !llvm.ptr
    %r = layout.load %t, @tlfu::@resets : !llvm.ptr -> i64
    %r1 = arith.addi %r, %c1 : i64
    layout.store %r1, %t, @tlfu::@resets : i64, !llvm.ptr
    return
  }

  // ---- API -------------------------------------------------------------------

  func.func @tlfu_create(%cap: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %maxcap = arith.constant 1099511627776 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %low = arith.cmpi ult, %cap, %c1 : i64
    %high = arith.cmpi ugt, %cap, %maxcap : i64
    %bad = arith.ori %low, %high : i1
    %res = scf.if %bad -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %c4cap = arith.muli %cap, %c4 : i64
      %width = func.call @tl_pow2(%c4cap, %c64) : (i64, i64) -> i64
      // rows x width nibbles = width words (4 rows / 16 per word x 4).
      %words = arith.divui %width, %c4 : i64
      %tbytes = arith.muli %words, %c8 : i64
      %sample = arith.muli %cap, %c10 : i64
      %s8 = arith.muli %sample, %c8 : i64
      %dbits = func.call @tl_pow2(%s8, %c512) : (i64, i64) -> i64
      %dbytes = arith.shrui %dbits, %c3 : i64
      %tsz = layout.size @tlfu
      %t = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
      %tab = llvm.call @alloc_zeroed(%tbytes) : (i64) -> !llvm.ptr
      %door = llvm.call @alloc_zeroed(%dbytes) : (i64) -> !llvm.ptr
      %n0 = llvm.icmp "eq" %t, %null : !llvm.ptr
      %n1 = llvm.icmp "eq" %tab, %null : !llvm.ptr
      %n2 = llvm.icmp "eq" %door, %null : !llvm.ptr
      %o1 = arith.ori %n0, %n1 : i1
      %any = arith.ori %o1, %n2 : i1
      %r = scf.if %any -> (!llvm.ptr) {
        scf.if %n0 {
        } else {
          llvm.call @free(%t) : (!llvm.ptr) -> ()
        }
        scf.if %n1 {
        } else {
          llvm.call @free(%tab) : (!llvm.ptr) -> ()
        }
        scf.if %n2 {
        } else {
          llvm.call @free(%door) : (!llvm.ptr) -> ()
        }
        scf.yield %null : !llvm.ptr
      } else {
        // width / 32 counter blocks (>= 2), dbits / 512 doorkeeper blocks.
        %c5 = arith.constant 5 : i64
        %c9 = arith.constant 9 : i64
        %nb = arith.shrui %width, %c5 : i64
        %bm = arith.subi %nb, %c1 : i64
        %ndb = arith.shrui %dbits, %c9 : i64
        %dbm = arith.subi %ndb, %c1 : i64
        layout.store %tab, %t, @tlfu::@table : !llvm.ptr, !llvm.ptr
        layout.store %bm, %t, @tlfu::@bmask : i64, !llvm.ptr
        layout.store %door, %t, @tlfu::@door : !llvm.ptr, !llvm.ptr
        layout.store %dbm, %t, @tlfu::@dbmask : i64, !llvm.ptr
        layout.store %sample, %t, @tlfu::@sample : i64, !llvm.ptr
        layout.store %words, %t, @tlfu::@words : i64, !llvm.ptr
        scf.yield %t : !llvm.ptr
      }
      scf.yield %r : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  func.func @tlfu_destroy(%t: !llvm.ptr) {
    %tab = layout.load %t, @tlfu::@table : !llvm.ptr -> !llvm.ptr
    %door = layout.load %t, @tlfu::@door : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%tab) : (!llvm.ptr) -> ()
    llvm.call @free(%door) : (!llvm.ptr) -> ()
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }

  func.func @tlfu_record(%t: !llvm.ptr, %key: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %true = arith.constant true
    %rows = layout.constant @TLFU_ROWS
    %top = layout.constant @TLFU_MAX
    %h1, %h2 = func.call @tl_hash(%key) : (i64) -> (i64, i64)
    %seen = func.call @tl_door(%t, %h1, %h2, %true) : (!llvm.ptr, i64, i64, i1) -> i1
    scf.if %seen {
      %m = func.call @tl_min(%t, %h1, %h2) : (!llvm.ptr, i64, i64) -> i64
      %room = arith.cmpi ult, %m, %top : i64
      scf.if %room {
        scf.for %i = %c0 to %rows step %c1 : i64 {
          %p, %sh = func.call @tl_slot(%t, %h1, %h2, %i) : (!llvm.ptr, i64, i64, i64) -> (!llvm.ptr, i64)
          %w = llvm.load %p : !llvm.ptr -> i64
          %s = arith.shrui %w, %sh : i64
          %v = arith.andi %s, %c15 : i64
          %low = arith.cmpi eq, %v, %m : i64
          scf.if %low {
            %one = arith.shli %c1, %sh : i64
            %w2 = arith.addi %w, %one : i64
            llvm.store %w2, %p : i64, !llvm.ptr
          }
        }
      }
    }
    %a = layout.load %t, @tlfu::@adds : !llvm.ptr -> i64
    %a1 = arith.addi %a, %c1 : i64
    layout.store %a1, %t, @tlfu::@adds : i64, !llvm.ptr
    %w0 = layout.load %t, @tlfu::@sample : !llvm.ptr -> i64
    %due = arith.cmpi uge, %a1, %w0 : i64
    scf.if %due {
      func.call @tl_age(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @tlfu_estimate(%t: !llvm.ptr, %key: i64) -> i64 {
    %f = arith.constant false
    %h1, %h2 = func.call @tl_hash(%key) : (i64) -> (i64, i64)
    %m = func.call @tl_min(%t, %h1, %h2) : (!llvm.ptr, i64, i64) -> i64
    %d = func.call @tl_door(%t, %h1, %h2, %f) : (!llvm.ptr, i64, i64, i1) -> i1
    %e = arith.extui %d : i1 to i64
    %r = arith.addi %m, %e : i64
    return %r : i64
  }

  func.func @tlfu_admit(%t: !llvm.ptr, %cand: i64, %victim: i64) -> i1 {
    %ec = func.call @tlfu_estimate(%t, %cand) : (!llvm.ptr, i64) -> i64
    %ev = func.call @tlfu_estimate(%t, %victim) : (!llvm.ptr, i64) -> i64
    %r = arith.cmpi ugt, %ec, %ev : i64
    return %r : i1
  }

  func.func @tlfu_resets(%t: !llvm.ptr) -> i64 {
    %r = layout.load %t, @tlfu::@resets : !llvm.ptr -> i64
    return %r : i64
  }
}
