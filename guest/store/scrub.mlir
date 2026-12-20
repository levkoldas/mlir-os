// Full-payload redundancy and scrubbing (spec §13.6): an optional second
// copy of every extent and a background verification pass.
//
// Redundancy.  With @SB_MIRROR set (store_set_mirror; superblock flags,
// written by a checkpoint) every extent appended by a write is appended a
// second time to the shard's mirror placement stream (store/object.mlir
// objw_check, @PLACE_MIRROR), so the two copies lie in different segments;
// the descriptor names it in @extent::@mirror.  The copies are identical
// stored bytes under the descriptor's CRC32C.  Every reader verifies the
// CRC and falls back to the second copy when the first is unreadable or
// damaged (store/extent.mlir extent_read_stored), the cleaner moves each
// copy out of a victim to its own stream and gives a single-copy extent its
// second copy on the way (store/cleaner.mlir), and every copy is part of
// the live accounting, segment summaries and frees (store/store_log.mlir,
// store_sb.mlir).  This is RAID-1 mirroring at extent granularity (Patterson,
// Gibson, Katz, "A Case for Redundant Arrays of Inexpensive Disks (RAID)",
// SIGMOD 1988) inside one device: it survives latent sector errors and
// torn or misdirected writes of one copy, not the loss of the device.
//
// Scrubbing.  store_scrub reads every extent of every shard (both copies,
// from the device: bypassing the chunk cache and the segments' RAM
// images), verifies each against the CRC32C and repairs
// what it can: a damaged primary is rewritten from a good second copy into
// the hot stream, a damaged or missing second copy (missing: @SB_MIRROR on)
// from a good primary into the mirror stream; the descriptor is updated in
// place only when it still names the copies read (a concurrent cleaner
// move wins), old copies are freed after the next commit, and each shard
// that changed commits.  An extent with no good copy is counted as lost
// and left as it is (its reads fail with -EBADMSG).  Each damaged copy
// posts EV_STORE_DEGRADED (a = its LBA) and each lost extent
// EV_STORE_ERROR (a = its LBA, b = -EBADMSG) on the event bus
// (core/evbus.mlir).  An extent with a copy whose device write has not
// completed yet (beyond its segment's @seg::@written: appended since the
// last commit, or its commit's range write still in flight) is skipped
// and counted (store_stat 85): its bytes exist only in RAM, and the next
// scrub verifies them on the device.  Reads run inside the reader epoch,
// so no copy is reused while it is being read.
//
// API (st = mounted store):
//   store_set_mirror(st, on) -> 0 | err   durable when it returns
//   store_scrub(st) -> 0 | err            counters: store_stat 22 extents
//       scrubbed, 23 damaged copies found (by scrubs and reads), 24 copies
//       rewritten (repairs and new second copies), 25 extents lost, 26
//       reads served by a second copy, 85 extents skipped (a copy not
//       yet written)
// Store-internal:
//   st_mirror_on(st) -> i1
// Complexity: a scrub reads every stored byte once per copy, O(stored
// bytes) device reads plus O(extents log n) tree updates for repairs; RAM
// one descriptor array per shard (72 bytes per extent) and one 64 KiB
// buffer pair.
module {
  llvm.func @ext_inline(!llvm.ptr) -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @st_mres_take(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_mres_free(!llvm.ptr, !llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @st_seg_of(i64) -> i64
  llvm.func @st_seg_ent(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @st_seg_base(i64) -> i64
  llvm.func @st_read_dev(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @st_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_free(!llvm.ptr, i64, i64)
  llvm.func @st_ext_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_ext_put(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_sum_extent(!llvm.ptr, i64, i64) -> i64
  llvm.func @st_commit(!llvm.ptr, i64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @store_checkpoint(!llvm.ptr) -> i64
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64

  func.func @st_mirror_on(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %k = layout.constant @SB_MIRROR
    %f = layout.load %s, @store::@flags atomic acquire : !llvm.ptr -> i64
    %b = arith.andi %f, %k : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }
  func.func @store_set_mirror(%s: !llvm.ptr, %on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %k = layout.constant @SB_MIRROR
    %f = layout.load %s, @store::@flags : !llvm.ptr -> i64
    %fon = arith.ori %f, %k : i64
    %nk = arith.constant -9 : i64
    %foff = arith.andi %f, %nk : i64
    %ison = arith.cmpi ne, %on, %c0 : i64
    %nf = arith.select %ison, %fon, %foff : i64
    layout.store %nf, %s, @store::@flags atomic release : i64, !llvm.ptr
    %r = llvm.call @store_checkpoint(%s) : (!llvm.ptr) -> i64
    return %r : i64
  }

  // Extent-table scan callback: appends {eid, descriptor} (@victim_ext) to
  // the growable array of @clean_cx (vec, n, cap, esize).
  // Inline extents (@EXT_INLINE) have no device copy to verify.
  func.func private @cb_take(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %inl = llvm.call @ext_inline(%v) : (!llvm.ptr) -> i1
    %r = scf.if %inl -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = func.call @cb_take_dev(%cx, %k, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @cb_take_dev(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vx = layout.size @victim_ext
    %esz = layout.size @extent
    %n = layout.load %cx, @clean_cx::@n : !llvm.ptr -> i64
    %cap = layout.load %cx, @clean_cx::@cap : !llvm.ptr -> i64
    %full = arith.cmpi eq, %n, %cap : i64
    %ok = scf.if %full -> (i1) {
      %dbl = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %dbl, %c64 : i64
      %bytes = arith.muli %ncap, %vx : i64
      %np = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %good = llvm.icmp "ne" %np, %null : !llvm.ptr
      scf.if %good {
        %old = layout.load %cx, @clean_cx::@vec : !llvm.ptr -> !llvm.ptr
        %had = llvm.icmp "ne" %old, %null : !llvm.ptr
        scf.if %had {
          %ob = arith.muli %n, %vx : i64
          %m = llvm.call @memcpy(%np, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%old) : (!llvm.ptr) -> ()
        }
        layout.store %np, %cx, @clean_cx::@vec : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %cx, @clean_cx::@cap : i64, !llvm.ptr
      }
      scf.yield %good : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    %r = scf.if %ok -> (i64) {
      %vec = layout.load %cx, @clean_cx::@vec : !llvm.ptr -> !llvm.ptr
      %o = arith.muli %n, %vx : i64
      %e = llvm.getelementptr %vec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eid = layout.load %k, @okey::@k0 : !llvm.ptr -> i64
      layout.store %eid, %e, @victim_ext::@eid : i64, !llvm.ptr
      %dd = layout.addr %e, @victim_ext::@desc : !llvm.ptr
      %m = llvm.call @memcpy(%dd, %v, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %cx, @clean_cx::@n : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }
  // True when the device writes of copy [a, a + n) completed (its
  // segment's @seg::@written covers it; acquire, no segment lock).
  func.func private @copy_written(%s: !llvm.ptr, %a: i64, %n: i64) -> i1 {
    %seg = llvm.call @st_seg_of(%a) : (i64) -> i64
    %e = llvm.call @st_seg_ent(%s, %seg) : (!llvm.ptr, i64) -> !llvm.ptr
    %base = llvm.call @st_seg_base(%seg) : (i64) -> i64
    %w = layout.load %e, @seg::@written atomic acquire : !llvm.ptr -> i64
    %o = arith.subi %a, %base : i64
    %end = arith.addi %o, %n : i64
    %r = arith.cmpi ule, %end, %w : i64
    return %r : i1
  }
  // Reads one copy (address a, stored bytes n) from the device into buf
  // (never the segment's RAM image); true when it reads and matches crc.
  func.func private @copy_ok(%s: !llvm.ptr, %a: i64, %buf: !llvm.ptr, %n: i64, %crc: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %z32 = arith.constant 0 : i32
    %rd = llvm.call @st_read_dev(%s, %a, %buf, %n, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %rok = arith.cmpi eq, %rd, %c0 : i64
    %r = scf.if %rok -> (i1) {
      %c = algo.crc crc32c %z32, %buf, %n
      %c64 = arith.extui %c : i32 to i64
      %e = arith.cmpi eq, %c64, %crc : i64
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  // Rewrites the copies of extent eid (shard lock held): a new primary from
  // `good` when fixp, a new second copy when fixm.  Only while the
  // descriptor still names the copies read (od).  Copies rewritten | err.
  func.func private @repair_locked(%s: !llvm.ptr, %sh: !llvm.ptr, %eid: i64, %od: !llvm.ptr, %good: !llvm.ptr, %fixp: i1, %fixm: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %m32 = arith.constant 4294967295 : i64
    %esz = layout.size @extent
    %cur = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %g = llvm.call @st_ext_get(%sh, %eid, %cur) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %olba = layout.load %od, @extent::@lba : !llvm.ptr -> i64
    %omir = layout.load %od, @extent::@mirror : !llvm.ptr -> i64
    %clba = layout.load %cur, @extent::@lba : !llvm.ptr -> i64
    %cmir = layout.load %cur, @extent::@mirror : !llvm.ptr -> i64
    %there = arith.cmpi sgt, %g, %c0 : i64
    %s1 = arith.cmpi eq, %clba, %olba : i64
    %s2 = arith.cmpi eq, %cmir, %omir : i64
    %s12 = arith.andi %s1, %s2 : i1
    %same = arith.andi %there, %s12 : i1
    %r = scf.if %same -> (i64) {
      %sl = layout.load %cur, @extent::@sizes : !llvm.ptr -> i64
      %n = arith.andi %sl, %m32 : i64
      %khot = layout.constant @PLACE_HOT
      %kmir = layout.constant @PLACE_MIRROR
      %a = scf.if %fixp -> (i64) {
        %x = llvm.call @st_append(%sh, %khot, %good, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %olba : i64
      }
      %aok = arith.cmpi sgt, %a, %c0 : i64
      %m = scf.if %aok -> (i64) {
        %y = scf.if %fixm -> (i64) {
          %x = llvm.call @st_append(%sh, %kmir, %good, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %omir : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %mok0 = arith.cmpi sge, %m, %c0 : i64
      %ok = arith.andi %aok, %mok0 : i1
      %x = scf.if %ok -> (i64) {
        %sa = scf.if %fixp -> (i64) {
          %y = llvm.call @st_sum_extent(%sh, %eid, %a) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %c0 : i64
        }
        %sb = scf.if %fixm -> (i64) {
          %y = llvm.call @st_sum_extent(%sh, %eid, %m) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %c0 : i64
        }
        %sab = arith.minsi %sa, %sb : i64
        %sok = arith.cmpi eq, %sab, %c0 : i64
        %p = scf.if %sok -> (i64) {
          layout.store %a, %cur, @extent::@lba : i64, !llvm.ptr
          layout.store %m, %cur, @extent::@mirror : i64, !llvm.ptr
          %y = llvm.call @st_ext_put(%sh, %eid, %cur) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %sab : i64
        }
        %pneg = arith.cmpi slt, %p, %c0 : i64
        scf.if %pneg {
          scf.if %fixp {
            llvm.call @st_free(%sh, %a, %n) : (!llvm.ptr, i64, i64) -> ()
          }
          scf.if %fixm {
            llvm.call @st_free(%sh, %m, %n) : (!llvm.ptr, i64, i64) -> ()
          }
        } else {
          scf.if %fixp {
            llvm.call @st_free(%sh, %olba, %n) : (!llvm.ptr, i64, i64) -> ()
          }
          %hadm = arith.cmpi ne, %omir, %c0 : i64
          %fm = arith.andi %fixm, %hadm : i1
          scf.if %fm {
            llvm.call @st_free(%sh, %omir, %n) : (!llvm.ptr, i64, i64) -> ()
          }
        }
        %bp = arith.extui %fixp : i1 to i64
        %bm = arith.extui %fixm : i1 to i64
        %cnt = arith.addi %bp, %bm : i64
        %y = arith.select %pneg, %p, %cnt : i64
        scf.yield %y : i64
      } else {
        %fa = arith.andi %aok, %fixp : i1
        scf.if %fa {
          llvm.call @st_free(%sh, %a, %n) : (!llvm.ptr, i64, i64) -> ()
        }
        %err = arith.select %aok, %m, %a : i64
        scf.yield %err : i64
      }
      scf.yield %x : i64
    } else {
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %x = arith.select %gbad, %g, %c0 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // One reserve buffer (store/mres.mlir st_mres_take; a task never holds
  // two, so a taker that waits is always served).
  func.func private @take_buf(%s: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %out : !llvm.ptr, !llvm.ptr
    %got = llvm.call @st_mres_take(%s, %c1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %b = llvm.load %out : !llvm.ptr -> !llvm.ptr
    return %b : !llvm.ptr
  }
  // Verdict bits of one extent (verify phase -> repair phase).
  //   1: rewrite the primary   2: write a (new) second copy
  //   4: the primary is the good copy (else the second copy)
  // Verifies extents [lo, hi) of the scan array vec (@victim_ext) with one
  // reserve buffer (take_buf: each verifying task holds exactly one,
  // so takers that wait can always be served): reads each copy, checks its
  // CRC32C, counts and leaves the extent's repair verdict in verd[j].
  // Returns 0.
  func.func private @verify_block(%s: !llvm.ptr, %vec: !llvm.ptr, %verd: !llvm.ptr, %lo: i64, %hi: i64, %mon64: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tr = arith.constant true
    %vx = layout.size @victim_ext
    %mon = arith.trunci %mon64 : i64 to i1
    %buf = func.call @take_buf(%s) : (!llvm.ptr) -> !llvm.ptr
    scf.for %j = %lo to %hi step %c1 : i64 {
      %eo = arith.muli %j, %vx : i64
      %e = llvm.getelementptr %vec[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = layout.addr %e, @victim_ext::@desc : !llvm.ptr
      %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
      %mir = layout.load %d, @extent::@mirror : !llvm.ptr -> i64
      %sl = layout.load %d, @extent::@sizes : !llvm.ptr -> i64
      %stored = arith.andi %sl, %m32 : i64
      %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
      %want = arith.shrui %cc, %c32 : i64
      %hasm = arith.cmpi ne, %mir, %c0 : i64
      // Only copies whose device writes completed are verified (store/
      // store_log.mlir @seg::@written), from the device itself: bytes still
      // in flight are counted as skipped (store_stat 85) and verified by a
      // later scrub.
      %okw0 = func.call @copy_written(%s, %lba, %stored) : (!llvm.ptr, i64, i64) -> i1
      %okw1 = scf.if %hasm -> (i1) {
        %x = func.call @copy_written(%s, %mir, %stored) : (!llvm.ptr, i64, i64) -> i1
        scf.yield %x : i1
      } else {
        scf.yield %tr : i1
      }
      %ondev = arith.andi %okw0, %okw1 : i1
      scf.if %ondev {
        %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
        %okp = func.call @copy_ok(%s, %lba, %buf, %stored, %want) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
        %okm = scf.if %hasm -> (i1) {
          %x = func.call @copy_ok(%s, %mir, %buf, %stored, %want) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
          scf.yield %x : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
        %sa = layout.addr %s, @store::@scrubbed : !llvm.ptr
        %so = llvm.atomicrmw add %sa, %c1 monotonic : !llvm.ptr, i64
        %badp = arith.xori %okp, %tr : i1
        %nokm = arith.xori %okm, %tr : i1
        %badm = arith.andi %hasm, %nokm : i1
        %nbp = arith.extui %badp : i1 to i64
        %nbm = arith.extui %badm : i1 to i64
        %nbad = arith.addi %nbp, %nbm : i64
        %ba = layout.addr %s, @store::@bad_copies : !llvm.ptr
        %bo = llvm.atomicrmw add %ba, %nbad monotonic : !llvm.ptr, i64
        %lost = arith.andi %badp, %nokm : i1
        scf.if %lost {
          %la = layout.addr %s, @store::@lost : !llvm.ptr
          %lo2 = llvm.atomicrmw add %la, %c1 monotonic : !llvm.ptr, i64
        }
        // On the event bus (core/evbus.mlir): each damaged copy, and an
        // extent left without a good one.
        %kdeg = layout.constant @EV_STORE_DEGRADED
        scf.if %badp {
          %ep = llvm.call @evbus_post(%kdeg, %lba, %c0, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        }
        scf.if %badm {
          %em = llvm.call @evbus_post(%kdeg, %mir, %c0, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        }
        scf.if %lost {
          %kerr = layout.constant @EV_STORE_ERROR
          %ebadmsg = arith.constant -74 : i64
          %el = llvm.call @evbus_post(%kerr, %lba, %ebadmsg, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        }
        // Repairs: primary from the second copy; second copy from the
        // primary (damaged, or missing under @SB_MIRROR).
        %fixp = arith.andi %badp, %okm : i1
        %nohasm = arith.xori %hasm, %tr : i1
        %want2 = arith.andi %nohasm, %mon : i1
        %needm = arith.ori %badm, %want2 : i1
        %fixm = arith.andi %needm, %okp : i1
        %vp = arith.extui %fixp : i1 to i64
        %vm0 = arith.extui %fixm : i1 to i64
        %vm = arith.muli %vm0, %c2 : i64
        %vg0 = arith.extui %okp : i1 to i64
        %vg = arith.muli %vg0, %c4 : i64
        %v1 = arith.ori %vp, %vm : i64
        %v = arith.ori %v1, %vg : i64
        %v8 = arith.trunci %v : i64 to i8
        %vq = llvm.getelementptr %verd[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v8, %vq : i8, !llvm.ptr
      } else {
        %ska = layout.addr %s, @store::@scrub_skipped : !llvm.ptr
        %sko = llvm.atomicrmw add %ska, %c1 monotonic : !llvm.ptr, i64
        %z8 = arith.constant 0 : i8
        %vq0 = llvm.getelementptr %verd[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %z8, %vq0 : i8, !llvm.ptr
      }
    }
    llvm.call @st_mres_free(%s, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  }
  // Scrubs one shard: the extent table is copied under the lock, then
  // verified as parallel tasks of @SCRUB_BLOCK extents each (work.
  // parallel_for over the blocks; a shard of one block is verified in the
  // caller, the measured cutoff) that leave a verdict per extent, and the
  // repairs are applied in extent order by one serial pass: the good copy is
  // read again (it may have changed since) and rewritten under the shard
  // lock (repair_locked).  0 | err (the first error in block order, then the
  // first repair error).
  func.func private @scrub_shard(%s: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %cmax = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    %cxsz = layout.size @clean_cx
    %cx = llvm.alloca %cxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %null, %cx, @clean_cx::@vec : !llvm.ptr, !llvm.ptr
    layout.store %c0, %cx, @clean_cx::@n : i64, !llvm.ptr
    layout.store %c0, %cx, @clean_cx::@cap : i64, !llvm.ptr
    %ke = layout.constant @TREE_EXT
    %t = layout.addr %sh, @shard::@trees[%ke] : !llvm.ptr
    %fp = work.fn_addr @cb_take
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %sc = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %cmax, %cmax, %cmax, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %vec = layout.load %cx, @clean_cx::@vec : !llvm.ptr -> !llvm.ptr
    %n = layout.load %cx, @clean_cx::@n : !llvm.ptr -> i64
    %vx = layout.size @victim_ext
    %mon = func.call @st_mirror_on(%s) : (!llvm.ptr) -> i1
    %mon64 = arith.extui %mon : i1 to i64
    %scok = arith.cmpi eq, %sc, %c0 : i64
    %n1 = arith.maxui %n, %c1 : i64
    %verd = llvm.call @alloc_zeroed(%n1) : (i64) -> !llvm.ptr
    %nov = llvm.icmp "eq" %verd, %null : !llvm.ptr
    %r0 = scf.if %nov -> (i64) {
      scf.yield %enomem : i64
    } else {
      // Verify phase.
      %blk = layout.constant @SCRUB_BLOCK
      %bm1 = arith.subi %blk, %c1 : i64
      %nr = arith.addi %n, %bm1 : i64
      %nb = arith.divui %nr, %blk : i64
      %several = arith.cmpi ugt, %nb, %c1 : i64
      %ve = scf.if %several -> (i64) {
        %eb = arith.muli %nb, %c8 : i64
        %errs = llvm.call @alloc_zeroed(%eb) : (i64) -> !llvm.ptr
        %noe = llvm.icmp "eq" %errs, %null : !llvm.ptr
        %x = scf.if %noe -> (i64) {
          scf.yield %enomem : i64
        } else {
          work.parallel_for %c0 to %nb grain %c1 {
          ^bb0(%b: i64):
            %lo = arith.muli %b, %blk : i64
            %hi0 = arith.addi %lo, %blk : i64
            %hi = arith.minui %hi0, %n : i64
            %eb2 = func.call @verify_block(%s, %vec, %verd, %lo, %hi, %mon64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
            %ep = llvm.getelementptr %errs[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %eb2, %ep : i64, !llvm.ptr
            work.parallel_yield
          }
          %fe = scf.for %b = %c0 to %nb step %c1 iter_args(%err = %c0) -> (i64) : i64 {
            %ep = llvm.getelementptr %errs[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %eb2 = llvm.load %ep : !llvm.ptr -> i64
            %none = arith.cmpi eq, %err, %c0 : i64
            %e2 = arith.select %none, %eb2, %err : i64
            scf.yield %e2 : i64
          }
          llvm.call @free(%errs) : (!llvm.ptr) -> ()
          scf.yield %fe : i64
        }
        scf.yield %x : i64
      } else {
        %x = func.call @verify_block(%s, %vec, %verd, %c0, %n, %mon64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      // Repair phase, in extent order.
      %vok = arith.cmpi eq, %ve, %c0 : i64
      %go = arith.andi %vok, %scok : i1
      %rep:2 = scf.if %go -> (i64, i64) {
        %fixes = scf.for %j = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
          %vq = llvm.getelementptr %verd[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v8 = llvm.load %vq : !llvm.ptr -> i8
          %v = arith.extui %v8 : i8 to i64
          %c3 = arith.constant 3 : i64
          %need = arith.andi %v, %c3 : i64
          %has = arith.cmpi ne, %need, %c0 : i64
          %one = arith.extui %has : i1 to i64
          %k2 = arith.addi %k, %one : i64
          scf.yield %k2 : i64
        }
        %anyfix = arith.cmpi ne, %fixes, %c0 : i64
        %y:2 = scf.if %anyfix -> (i64, i64) {
          %buf = func.call @take_buf(%s) : (!llvm.ptr) -> !llvm.ptr
          %res:2 = scf.for %j = %c0 to %n step %c1 iter_args(%err = %c0, %chg = %c0) -> (i64, i64) : i64 {
            %vq = llvm.getelementptr %verd[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %v8 = llvm.load %vq : !llvm.ptr -> i8
            %v = arith.extui %v8 : i8 to i64
            %bp = arith.andi %v, %c1 : i64
            %bmm = arith.andi %v, %c2 : i64
            %bg = arith.andi %v, %c4 : i64
            %fixp = arith.cmpi ne, %bp, %c0 : i64
            %fixm = arith.cmpi ne, %bmm, %c0 : i64
            %gp = arith.cmpi ne, %bg, %c0 : i64
            %any = arith.ori %fixp, %fixm : i1
            %ok = arith.cmpi eq, %err, %c0 : i64
            %doit = arith.andi %any, %ok : i1
            %out:2 = scf.if %doit -> (i64, i64) {
              %eo = arith.muli %j, %vx : i64
              %e = llvm.getelementptr %vec[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %eid = layout.load %e, @victim_ext::@eid : !llvm.ptr -> i64
              %d = layout.addr %e, @victim_ext::@desc : !llvm.ptr
              %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
              %mir = layout.load %d, @extent::@mirror : !llvm.ptr -> i64
              %sl = layout.load %d, @extent::@sizes : !llvm.ptr -> i64
              %stored = arith.andi %sl, %m32 : i64
              %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
              %want = arith.shrui %cc, %c32 : i64
              %src = arith.select %gp, %lba, %mir : i64
              %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
              %still = func.call @copy_ok(%s, %src, %buf, %stored, %want) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
              %rr = scf.if %still -> (i64) {
                llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
                %x = func.call @repair_locked(%s, %sh, %eid, %d, %buf, %fixp, %fixm) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1, i1) -> i64
                llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
                scf.yield %x : i64
              } else {
                scf.yield %c0 : i64
              }
              llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
              %rbad = arith.cmpi slt, %rr, %c0 : i64
              %rpos = arith.cmpi sgt, %rr, %c0 : i64
              scf.if %rpos {
                %wa = layout.addr %s, @store::@rewritten : !llvm.ptr
                %wo = llvm.atomicrmw add %wa, %rr monotonic : !llvm.ptr, i64
              }
              %e2 = arith.select %rbad, %rr, %c0 : i64
              %cnt = arith.select %rpos, %rr, %c0 : i64
              %chg2 = arith.addi %chg, %cnt : i64
              scf.yield %e2, %chg2 : i64, i64
            } else {
              scf.yield %err, %chg : i64, i64
            }
            scf.yield %out#0, %out#1 : i64, i64
          }
          llvm.call @st_mres_free(%s, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
          scf.yield %res#0, %res#1 : i64, i64
        } else {
          scf.yield %c0, %c0 : i64, i64
        }
        scf.yield %y#0, %y#1 : i64, i64
      } else {
        scf.yield %ve, %c0 : i64, i64
      }
      %changed = arith.cmpi ne, %rep#1, %c0 : i64
      %cm = scf.if %changed -> (i64) {
        %x = llvm.call @st_commit(%s, %i) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %y = arith.minsi %rep#0, %cm : i64
      llvm.call @free(%verd) : (!llvm.ptr) -> ()
      scf.yield %y : i64
    }
    %hv = llvm.icmp "ne" %vec, %null : !llvm.ptr
    scf.if %hv {
      llvm.call @free(%vec) : (!llvm.ptr) -> ()
    }
    %r = arith.select %scok, %r0, %sc : i64
    return %r : i64
  }
  // Scrubs every shard, one task per shard (work.parallel_for, grain 1;
  // shards share nothing but the reserve buffers and the counters).  The
  // most negative shard result.
  func.func @store_scrub(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %bytes = arith.muli %n, %c8 : i64
    %errs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %noe = llvm.icmp "eq" %errs, %null : !llvm.ptr
    %r = scf.if %noe -> (i64) {
      scf.yield %enomem : i64
    } else {
      work.parallel_for %c0 to %n grain %c1 {
      ^bb0(%i: i64):
        %x = func.call @scrub_shard(%s, %i) : (!llvm.ptr, i64) -> i64
        %ep = llvm.getelementptr %errs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %x, %ep : i64, !llvm.ptr
        work.parallel_yield
      }
      %m = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %ep = llvm.getelementptr %errs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %ep : !llvm.ptr -> i64
        %e = arith.minsi %err, %x : i64
        scf.yield %e : i64
      }
      llvm.call @free(%errs) : (!llvm.ptr) -> ()
      scf.yield %m : i64
    }
    return %r : i64
  }
}
