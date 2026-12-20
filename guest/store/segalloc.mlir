// Segment allocation (spec §14.5, §41.7, §41.9): a shared pool of free
// segments, per-shard caches refilled in batches, and a relocation reserve
// sized from the number of shards that can relocate at once.
//
// Pool.  The authoritative free set is a bitmap over the segment table
// (@segalloc::@map, bit set = free and in the pool), so finding free
// segments costs one cttz per word instead of a walk over segment entries.
// Every free segment is either in the pool or in exactly one shard's cache
// (@shard::@segcache, at most @SEG_BATCH); @store::@free_segs counts both,
// so the cleaning trigger and store_stat 2 see every free segment.
//
// Batched refill (decentralised allocation after DeLFS, OSDI 2026, F13,
// and the per-CPU magazines of Bonwick and Adams, USENIX ATC 2001): a
// shard whose cache is empty takes up to @SEG_BATCH pool segments in one
// bitmap pass, starting at its own region of the table (shard i at
// i / shards of it) so a shard's segments cluster, and later opens pop its
// cache.  The batch shrinks as the pool shrinks (pool beyond the reserve,
// split over twice the shards), so caches never hold space a scarce
// volume needs: when the pool is empty a shard takes a segment from
// another shard's cache instead (a steal), so a free segment anywhere
// still satisfies an open.
//
// Reserve (spec §41.9: "include an absolute minimum derived from that unit
// and maximum concurrent critical operations"): the relocation unit is one
// segment of cleaner output per relocating shard, and every shard can
// relocate at once (store/cleaner.mlir runs one task per shard), so
// writers leave min(shards, max(1, segments / 8)) free segments to
// relocation; a cleaner or relocating shard needs one.
//
// Free-space summary (approximate, read without the lock): free segments
// (pool and caches), cached segments, and the free bytes of sealed
// segments filed in the victim bins (store/segacct.mlir), which the
// maintenance task uses to skip cleaning passes that cannot free anything.
//
// All calls hold the segment lock (st_seg_lock) except init, rebuild and
// free (single-threaded create, mount and destroy) and the stat reads.
//   st_segalloc_init(st) -> 0 | -ENOMEM   every segment free (st_create)
//   st_segalloc_rebuild(st)   the pool from the segment states (mount)
//   st_segalloc_free(st)
//   st_seg_take(sh, need) -> segment | -ENOSPC   a free segment for shard
//       sh when at least `need` are free (st_seg_need); the caller opens it
//   st_seg_need(sh, relocating) -> segments that must be free to open one
//   st_seg_freed(st, seg)     seg became free: back into the pool
//   st_segalloc_stat(st, k) -> 0 cached segments, 1 reserve, 2 refills,
//       3 steals, 4 reclaimable bytes in the victim bins | -EINVAL
// Complexity: take O(1) from the cache, a refill O(words) bitmap words
// plus O(@SEG_BATCH), a steal O(shards x @SEG_BATCH); freed O(1); rebuild
// O(segments).  Space: one bit per segment plus @SEG_BATCH words per
// shard.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @st_seg_ent(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @st_seg_refresh(!llvm.ptr)

  func.func private @sa(%s: !llvm.ptr) -> !llvm.ptr {
    %a = layout.addr %s, @store::@segalloc : !llvm.ptr
    return %a : !llvm.ptr
  }
  // The pool word holding segment i's bit and the bit's mask.
  func.func private @bit(%s: !llvm.ptr, %i: i64) -> (!llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %a = func.call @sa(%s) : (!llvm.ptr) -> !llvm.ptr
    %map = layout.load %a, @segalloc::@map : !llvm.ptr -> !llvm.ptr
    %w = arith.shrui %i, %c6 : i64
    %p = llvm.getelementptr %map[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %b = arith.andi %i, %c63 : i64
    %m = arith.shli %c1, %b : i64
    return %p, %m : !llvm.ptr, i64
  }
  func.func @st_seg_freed(%s: !llvm.ptr, %i: i64) {
    %b:2 = func.call @bit(%s, %i) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %w = llvm.load %b#0 : !llvm.ptr -> i64
    %w2 = arith.ori %w, %b#1 : i64
    llvm.store %w2, %b#0 : i64, !llvm.ptr
    return
  }

  func.func @st_seg_need(%sh: !llvm.ptr, %relocating: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %a = func.call @sa(%s) : (!llvm.ptr) -> !llvm.ptr
    %res = layout.load %a, @segalloc::@reserve : !llvm.ptr -> i64
    %w = arith.addi %res, %c1 : i64
    %r = arith.select %relocating, %c1, %w : i64
    return %r : i64
  }

  // Moves up to k pool segments into shard sh's (empty) cache, scanning
  // the bitmap from segment `from` and wrapping.  Returns how many.
  func.func private @refill(%s: !llvm.ptr, %sh: !llvm.ptr, %k: i64, %from: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %a = func.call @sa(%s) : (!llvm.ptr) -> !llvm.ptr
    %map = layout.load %a, @segalloc::@map : !llvm.ptr -> !llvm.ptr
    %nw = layout.load %a, @segalloc::@words : !llvm.ptr -> i64
    %w0 = arith.shrui %from, %c6 : i64
    %r:2 = scf.while (%j = %c0, %got = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %j, %nw : i64
      %want = arith.cmpi ult, %got, %k : i64
      %go = arith.andi %more, %want : i1
      scf.condition(%go) %j, %got : i64, i64
    } do {
    ^bb0(%j1: i64, %g1: i64):
      %wa = arith.addi %w0, %j1 : i64
      %wi = arith.remui %wa, %nw : i64
      %p = llvm.getelementptr %map[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %word = llvm.load %p : !llvm.ptr -> i64
      // Take the word's lowest set bits while the batch has room.
      %t:2 = scf.while (%x = %word, %g = %g1) : (i64, i64) -> (i64, i64) {
        %nz = arith.cmpi ne, %x, %c0 : i64
        %room = arith.cmpi ult, %g, %k : i64
        %go = arith.andi %nz, %room : i1
        scf.condition(%go) %x, %g : i64, i64
      } do {
      ^bb0(%x1: i64, %g2: i64):
        %tz = math.cttz %x1 : i64
        %base = arith.shli %wi, %c6 : i64
        %seg = arith.addi %base, %tz : i64
        layout.store %seg, %sh, @shard::@segcache[%g2] : i64, !llvm.ptr
        %xm1 = arith.subi %x1, %c1 : i64
        %x2 = arith.andi %x1, %xm1 : i64
        %g3 = arith.addi %g2, %c1 : i64
        scf.yield %x2, %g3 : i64, i64
      }
      llvm.store %t#0, %p : i64, !llvm.ptr
      %j2 = arith.addi %j1, %c1 : i64
      scf.yield %j2, %t#1 : i64, i64
    }
    %ca = layout.load %a, @segalloc::@cached : !llvm.ptr -> i64
    %ca2 = arith.addi %ca, %r#1 : i64
    layout.store %ca2, %a, @segalloc::@cached : i64, !llvm.ptr
    %rf = layout.load %a, @segalloc::@refills : !llvm.ptr -> i64
    %rf2 = arith.addi %rf, %c1 : i64
    layout.store %rf2, %a, @segalloc::@refills : i64, !llvm.ptr
    return %r#1 : i64
  }

  // Pops the last occupied slot of shard sh's cache: segment | -1.
  func.func private @pop(%sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %kb = layout.constant @SEG_BATCH
    %r = scf.for %q = %c0 to %kb step %c1 iter_args(%got = %cm1) -> (i64) : i64 {
      %none = arith.cmpi slt, %got, %c0 : i64
      %ri = arith.subi %kb, %q : i64
      %i = arith.subi %ri, %c1 : i64
      %v = layout.load %sh, @shard::@segcache[%i] : !llvm.ptr -> i64
      %has = arith.cmpi sge, %v, %c0 : i64
      %take = arith.andi %none, %has : i1
      scf.if %take {
        layout.store %cm1, %sh, @shard::@segcache[%i] : i64, !llvm.ptr
      }
      %g = arith.select %take, %v, %got : i64
      scf.yield %g : i64
    }
    return %r : i64
  }

  func.func @st_seg_take(%sh: !llvm.ptr, %need: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %enospc = arith.constant -28 : i64
    %kb = layout.constant @SEG_BATCH
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %a = func.call @sa(%s) : (!llvm.ptr) -> !llvm.ptr
    %nf = layout.load %s, @store::@free_segs : !llvm.ptr -> i64
    %few = arith.cmpi ult, %nf, %need : i64
    %r = scf.if %few -> (i64) {
      scf.yield %enospc : i64
    } else {
      %own = func.call @pop(%sh) : (!llvm.ptr) -> i64
      %hit = arith.cmpi sge, %own, %c0 : i64
      %seg = scf.if %hit -> (i64) {
        %ca = layout.load %a, @segalloc::@cached : !llvm.ptr -> i64
        %ca2 = arith.subi %ca, %c1 : i64
        layout.store %ca2, %a, @segalloc::@cached : i64, !llvm.ptr
        scf.yield %own : i64
      } else {
        %ca = layout.load %a, @segalloc::@cached : !llvm.ptr -> i64
        %pool = arith.subi %nf, %ca : i64
        %haspool = arith.cmpi sgt, %pool, %c0 : i64
        %y = scf.if %haspool -> (i64) {
          // Batch: the pool beyond the reserve split over twice the shards,
          // clamped to [1, @SEG_BATCH].
          %res = layout.load %a, @segalloc::@reserve : !llvm.ptr -> i64
          %ns = layout.load %s, @store::@nshards : !llvm.ptr -> i64
          %spare0 = arith.subi %pool, %res : i64
          %pos = arith.cmpi sgt, %spare0, %c0 : i64
          %spare = arith.select %pos, %spare0, %c0 : i64
          %ns2 = arith.muli %ns, %c2 : i64
          %k0 = arith.divui %spare, %ns2 : i64
          %k1 = arith.maxui %k0, %c1 : i64
          %k = arith.minui %k1, %kb : i64
          %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
          %n = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
          %f0 = arith.muli %idx, %n : i64
          %from = arith.divui %f0, %ns : i64
          %got = func.call @refill(%s, %sh, %k, %from) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %p = func.call @pop(%sh) : (!llvm.ptr) -> i64
          %ok = arith.cmpi sge, %p, %c0 : i64
          scf.if %ok {
            %cb = layout.load %a, @segalloc::@cached : !llvm.ptr -> i64
            %cb2 = arith.subi %cb, %c1 : i64
            layout.store %cb2, %a, @segalloc::@cached : i64, !llvm.ptr
          }
          scf.yield %p : i64
        } else {
          // Every free segment sits in some shard's cache: take one.
          %ns = layout.load %s, @store::@nshards : !llvm.ptr -> i64
          %st = scf.for %i = %c0 to %ns step %c1 iter_args(%got = %cm1) -> (i64) : i64 {
            %none = arith.cmpi slt, %got, %c0 : i64
            %x = scf.if %none -> (i64) {
              %o = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
              %v = func.call @pop(%o) : (!llvm.ptr) -> i64
              scf.yield %v : i64
            } else {
              scf.yield %got : i64
            }
            scf.yield %x : i64
          }
          %ok = arith.cmpi sge, %st, %c0 : i64
          scf.if %ok {
            %cb = layout.load %a, @segalloc::@cached : !llvm.ptr -> i64
            %cb2 = arith.subi %cb, %c1 : i64
            layout.store %cb2, %a, @segalloc::@cached : i64, !llvm.ptr
            %sl = layout.load %a, @segalloc::@steals : !llvm.ptr -> i64
            %sl2 = arith.addi %sl, %c1 : i64
            layout.store %sl2, %a, @segalloc::@steals : i64, !llvm.ptr
          }
          scf.yield %st : i64
        }
        scf.yield %y : i64
      }
      %got = arith.cmpi sge, %seg, %c0 : i64
      scf.if %got {
        %nf1 = arith.subi %nf, %c1 : i64
        layout.store %nf1, %s, @store::@free_segs : i64, !llvm.ptr
      }
      %e = arith.select %got, %seg, %enospc : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // Shard caches emptied and the pool rebuilt from the segment states
  // (free: state 0); the reserve from the shard count and table size.
  func.func @st_segalloc_rebuild(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %kb = layout.constant @SEG_BATCH
    %a = func.call @sa(%s) : (!llvm.ptr) -> !llvm.ptr
    %map = layout.load %a, @segalloc::@map : !llvm.ptr -> !llvm.ptr
    %nw = layout.load %a, @segalloc::@words : !llvm.ptr -> i64
    %bytes = arith.muli %nw, %c8 : i64
    "llvm.intr.memset"(%map, %z8, %bytes) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %n = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %e = llvm.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %state = layout.load %e, @seg::@state : !llvm.ptr -> i64
      %free = arith.cmpi eq, %state, %c0 : i64
      scf.if %free {
        func.call @st_seg_freed(%s, %i) : (!llvm.ptr, i64) -> ()
      }
    }
    %ns = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      scf.for %q = %c0 to %kb step %c1 : i64 {
        layout.store %cm1, %sh, @shard::@segcache[%q] : i64, !llvm.ptr
      }
    }
    layout.store %c0, %a, @segalloc::@cached : i64, !llvm.ptr
    %n8 = arith.divui %n, %c8 : i64
    %r0 = arith.maxui %n8, %c1 : i64
    %res = arith.minui %r0, %ns : i64
    layout.store %res, %a, @segalloc::@reserve : i64, !llvm.ptr
    return
  }

  func.func @st_segalloc_init(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    %c6 = arith.constant 6 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @sa(%s) : (!llvm.ptr) -> !llvm.ptr
    %n = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
    %n63 = arith.addi %n, %c63 : i64
    %nw = arith.shrui %n63, %c6 : i64
    %bytes = arith.muli %nw, %c8 : i64
    %map = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %map, %null : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      scf.yield %enomem : i64
    } else {
      layout.store %map, %a, @segalloc::@map : !llvm.ptr, !llvm.ptr
      layout.store %nw, %a, @segalloc::@words : i64, !llvm.ptr
      func.call @st_segalloc_rebuild(%s) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @st_segalloc_free(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @sa(%s) : (!llvm.ptr) -> !llvm.ptr
    %map = layout.load %a, @segalloc::@map : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %map, %null : !llvm.ptr
    scf.if %has {
      llvm.call @free(%map) : (!llvm.ptr) -> ()
      layout.store %null, %a, @segalloc::@map : !llvm.ptr, !llvm.ptr
    }
    return
  }

  func.func @st_segalloc_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %a = func.call @sa(%s) : (!llvm.ptr) -> !llvm.ptr
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = layout.load %a, @segalloc::@cached atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 1 {
      %v = layout.load %a, @segalloc::@reserve atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = layout.load %a, @segalloc::@refills atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 3 {
      %v = layout.load %a, @segalloc::@steals atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 4 {
      %sc = layout.load %s, @store::@segacct : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %sc, %null : !llvm.ptr
      %v = scf.if %has -> (i64) {
        llvm.call @st_seg_refresh(%s) : (!llvm.ptr) -> ()
        %x = layout.load %sc, @segacct::@free_bytes atomic monotonic : !llvm.ptr -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    }
    default {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
