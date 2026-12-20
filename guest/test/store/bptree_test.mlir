// Copy-on-write B+tree tests over an in-RAM fake device.
//
// Fake device (layout @tb_dev, guest/layout/bptree_testdev.mlir; ctx of its
// own callback table @tb_dev::@ops): slots of written image copies, per-slot
// flags (bit 0 written, bit 1 released), counters.
// alloc hands out 4096 * slot for slots 1, 2, ...; write stores a copy
// once per slot (a second write to a slot is an error) after checking the
// image's crc32c; read copies a written slot back; release must name a
// written slot that was not released before.  Any violation counts in
// errors.  Released images are kept, so an older root can still be loaded.
//
// test_bptree_ops: vsize 32, 20000 keys (mix64(i), i, 0): inserts, gets
//   (and absent gets), flush, replace every even key, delete every third
//   (1 for present, 0 for already deleted), count field, gets against the
//   model, full and sub-range scans (order, values, exact count), a scan
//   stopped by its callback, 64 bpt_first_ge probes against a brute-force
//   search, a second flush and bpt_clear.
// test_bptree_cow: vsize 64, 10000 keys (height >= 3) flushed to root A;
//   replacing one value releases exactly the height nodes of its path in
//   A, a re-flush writes exactly height nodes; A loaded into a second tree
//   still shows the old value everywhere (gets, full and sub-range scans,
//   all of its nodes), the live tree and root B loaded into a third the
//   new one; loading reads nothing (one root handle, no image); a full walk
//   of a loaded tree visits every node and leaves only what was resident
//   before; a flipped byte in A's last child makes the walk and lookups
//   routed through it fail with -74 while other lookups work and nothing
//   leaks, a flipped byte in A's root, a wrong vsize and a wrong tree tag
//   fail the first lookup with -74, and loading into a non-empty tree is
//   -22.
// test_bptree_delete_all: vsize 64, 6000 keys (0x1234, mix64(i), i);
//   flush, delete half in a permuted order, flush, absent deletes change
//   nothing, then delete the rest: root null, no RAM nodes, and every
//   written node was released exactly once.
// test_bptree_touch: vsize 48, 8000 keys flushed; bpt_touch of the
//   addresses of slots 5..8 (as the segment cleaner passes them from a
//   segment summary) shadows exactly those nodes and their ancestors, the
//   next flush rewrites exactly them elsewhere, no clean node stays in the
//   range, touching the now stale addresses again shadows nothing, and the
//   content (RAM, new root and old root loaded back) is unchanged.
// test_bptree_lazy: vsize 32, 20000 keys flushed to root A, loaded into a
//   tree capped at 8 resident images: every lookup is right, at most 8
//   images stay resident after each one, evicted images are read again
//   (device reads above the node count, cache_stat 8 grows), a full scan
//   sees every entry without changing the residency, replacing every 7th
//   and deleting every 11th key keeps the dirty nodes resident until the
//   flush brings the count back under the cap, root B matches the model,
//   and bpt_clear frees every handle and image.
// test_bptree_batch: vsize 32, 6000 keys (7, 2i, 0) put one by one, then
//   one batch of 6000 keys (7, i, 0), prepared as a bulk load
//   (bpt_bulk_prep, bpt_bulk_put) that does not fall into a gap, so the
//   batch edit applies: it reports exactly the 3000 odd keys as new, every
//   key below 6000 carries the batch value, the keys from 6000 up keep
//   theirs, a scan sees 9000 keys strictly ascending, an unsorted
//   bpt_put_batch is -22 and changes nothing, and the tree flushes
//   cleanly.
// test_bptree_vkeys: byte keys (bpt_v*), vsize 16 (value {key index,
//   mix64(4 index + version)}), 2000 keys of 1..200 bytes: four 1-byte and
//   four 2-byte keys, then families by index mod 4, each ending in the
//   index as 3 big-endian bytes: a fixed pattern A (3..200 bytes, long
//   shared prefixes), a pattern B of 153..160 bytes (150 shared bytes,
//   inserted first so full leaves carry a long prefix), pseudo-random
//   bytes, and B's first 60..159 bytes followed by random ones (keys that
//   break the B leaves' prefix: prefix-boundary splits).  Lengths 0 and
//   256 are -22 for put, get, del, first_ge and scan bounds (a 0-byte
//   first_ge probe of the empty tree is 0); inserts, height >= 3, every
//   3rd key replaced, every 5th deleted (twice: 1, then 0), gets against
//   the model and absent 255-byte probes, a full and a sub-range
//   bpt_vscan with exactly the live keys strictly ascending, 193
//   bpt_vfirst_ge probes (a key, its first half, the key + 0xFF, 255 x
//   0xFF) against a brute-force search, flush and bpt_load into a second
//   tree with the same scan, gets and height >= 3, and deleting every key
//   in a permuted order leaves no node.
// The node-count and height thresholds of the word-key tests (> 64 and
// > 32 nodes for 20000 keys, height >= 3 for 6000..10000 keys) hold
// unchanged with byte-capacity slotted pages: a leaf of 24-byte word keys
// holds about 45 (vsize 64) to 70 (vsize 32) entries of 3 + 24 - P bytes
// plus the value, as many as the fixed layout's 46..127-entry nodes give
// these trees, so no expectation needed adjusting.
// test_bptree_shadow_batch: vsize 32, 10000 keys flushed; 256 random
//   replaces flushed after every 1, 16 and 256 updates: a flush per update
//   shadows (copies) exactly the height nodes of the path per update, while
//   batching between flushes changes dirty nodes in place, so 256 updates
//   per flush copy under a quarter of that; prints node copies per 1000
//   updates and ns per update (puts and flushes) for each batch (spec §2.4:
//   why ConTree's per-update path-copying cost does not arise here); every
//   update writes a fresh value, and a put of the stored value afterwards
//   replaces (1) without shadowing a node.
module {
  llvm.mlir.global internal constant @m_shadow("bptree shadow: batch, copies per 1000 updates, ns per update: \00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @now_ns() -> i64
  // test_bptree_vkeys keys 0..7: four 1-byte and four 2-byte keys.
  llvm.mlir.global internal constant @vk_short("\00A\80\FF\00\00AB\80\FF\FF\FF")
  llvm.func @bpt_init(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put_batch(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @bpt_bulk_put(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_bulk_prep(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_first_ge(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_flush(!llvm.ptr, i64, i64) -> i64
  llvm.func @bpt_load(!llvm.ptr, i64) -> i64
  llvm.func @bpt_clear(!llvm.ptr)
  llvm.func @bpt_nodes(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_touch(!llvm.ptr, i64) -> i64
  llvm.func @bpt_vget(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_vput(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_vdel(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @bpt_vscan(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_vfirst_ge(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @cache_stat(i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @mix64(i64) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64

  // ---- fake device ---------------------------------------------------------

  // Any dirty node: the root handle has no written address.
  func.func private @tree_dirty(%t: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %root, %null : !llvm.ptr
    %d = scf.if %has -> (i1) {
      %a = layout.load %root, @bpt_node::@addr : !llvm.ptr -> i64
      %z = arith.cmpi eq, %a, %c0 : i64
      scf.yield %z : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %d : i1
  }

  func.func private @tb_slot_ok(%d: !llvm.ptr, %a: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c4095 = arith.constant 4095 : i64
    %low = arith.andi %a, %c4095 : i64
    %al = arith.cmpi eq, %low, %c0 : i64
    %s = arith.shrui %a, %c12 : i64
    %ge1 = arith.cmpi uge, %s, %c1 : i64
    %next = layout.load %d, @tb_dev::@next : !llvm.ptr -> i64
    %le = arith.cmpi ule, %s, %next : i64
    %a1 = arith.andi %al, %ge1 : i1
    %r = arith.andi %a1, %le : i1
    return %r : i1
  }

  func.func private @tb_release(%d: !llvm.ptr, %a: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %false = arith.constant false
    %ok = func.call @tb_slot_ok(%d, %a) : (!llvm.ptr, i64) -> i1
    %good = scf.if %ok -> (i1) {
      %flags = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
      %s = arith.shrui %a, %c12 : i64
      %lw1 = llvm.getelementptr %flags[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f = llvm.load %lw1 : !llvm.ptr -> i64
      %w = arith.andi %f, %c1 : i64
      %r = arith.andi %f, %c2 : i64
      %wr = arith.cmpi ne, %w, %c0 : i64
      %nr = arith.cmpi eq, %r, %c0 : i64
      %g = arith.andi %wr, %nr : i1
      scf.if %g {
        %f2 = arith.ori %f, %c2 : i64
        %lw2 = llvm.getelementptr %flags[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %f2, %lw2 : i64, !llvm.ptr
      }
      scf.yield %g : i1
    } else {
      scf.yield %false : i1
    }
    scf.if %good {
      %lw3 = layout.load %d, @tb_dev::@releases : !llvm.ptr -> i64
      %lw4 = arith.addi %lw3, %c1 : i64
      layout.store %lw4, %d, @tb_dev::@releases : i64, !llvm.ptr
    } else {
      %lw5 = layout.load %d, @tb_dev::@errors : !llvm.ptr -> i64
      %lw6 = arith.addi %lw5, %c1 : i64
      layout.store %lw6, %d, @tb_dev::@errors : i64, !llvm.ptr
    }
    return
  }

  func.func private @tb_read(%d: !llvm.ptr, %a: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %eio = arith.constant -5 : i64
    %ok = func.call @tb_slot_ok(%d, %a) : (!llvm.ptr, i64) -> i1
    %r = scf.if %ok -> (i64) {
      %flags = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
      %s = arith.shrui %a, %c12 : i64
      %lw7 = llvm.getelementptr %flags[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f = llvm.load %lw7 : !llvm.ptr -> i64
      %w = arith.andi %f, %c1 : i64
      %wr = arith.cmpi ne, %w, %c0 : i64
      %r2 = scf.if %wr -> (i64) {
        %slots = layout.load %d, @tb_dev::@slots : !llvm.ptr -> !llvm.ptr
        %lw8 = llvm.getelementptr %slots[%s] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %img = llvm.load %lw8 : !llvm.ptr -> !llvm.ptr
        %m = llvm.call @memcpy(%buf, %img, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        // Atomic: the read-ahead of bpt_nodes reads concurrently.
        %rdp = layout.addr %d, @tb_dev::@reads : !llvm.ptr
        %lw10 = llvm.atomicrmw add %rdp, %c1 monotonic : !llvm.ptr, i64
        scf.yield %c0 : i64
      } else {
        %erp = layout.addr %d, @tb_dev::@errors : !llvm.ptr
        %lw12 = llvm.atomicrmw add %erp, %c1 monotonic : !llvm.ptr, i64
        scf.yield %eio : i64
      }
      scf.yield %r2 : i64
    } else {
      %erp2 = layout.addr %d, @tb_dev::@errors : !llvm.ptr
      %lw14 = llvm.atomicrmw add %erp2, %c1 monotonic : !llvm.ptr, i64
      scf.yield %eio : i64
    }
    return %r : i64
  }

  func.func private @tb_alloc(%d: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %enospc = arith.constant -28 : i64
    %next = layout.load %d, @tb_dev::@next : !llvm.ptr -> i64
    %n1 = arith.addi %next, %c1 : i64
    %cap = layout.load %d, @tb_dev::@cap : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n1, %cap : i64
    %r = scf.if %full -> (i64) {
      scf.yield %enospc : i64
    } else {
      layout.store %n1, %d, @tb_dev::@next : i64, !llvm.ptr
      %a = arith.shli %n1, %c12 : i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  func.func private @tb_write(%d: !llvm.ptr, %a: i64, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %z32 = arith.constant 0 : i32
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %ok = func.call @tb_slot_ok(%d, %a) : (!llvm.ptr, i64) -> i1
    %fresh = scf.if %ok -> (i1) {
      %flags = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
      %s = arith.shrui %a, %c12 : i64
      %lw15 = llvm.getelementptr %flags[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f = llvm.load %lw15 : !llvm.ptr -> i64
      %w = arith.andi %f, %c1 : i64
      %nw = arith.cmpi eq, %w, %c0 : i64
      scf.yield %nw : i1
    } else {
      scf.yield %false : i1
    }
    %p = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %okp = llvm.icmp "ne" %p, %null : !llvm.ptr
    %go = arith.andi %fresh, %okp : i1
    %r = scf.if %go -> (i64) {
      %m = llvm.call @memcpy(%p, %img, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %stored = layout.load %p, @bpt_img::@crc : !llvm.ptr -> i32
      layout.store %z32, %p, @bpt_img::@crc : i32, !llvm.ptr
      %crc = algo.crc crc32c %z32, %p, %c4096
      layout.store %stored, %p, @bpt_img::@crc : i32, !llvm.ptr
      %bad = arith.cmpi ne, %crc, %stored : i32
      scf.if %bad {
        %erq = layout.addr %d, @tb_dev::@errors : !llvm.ptr
        %lw17 = llvm.atomicrmw add %erq, %c1 monotonic : !llvm.ptr, i64
      }
      %slots = layout.load %d, @tb_dev::@slots : !llvm.ptr -> !llvm.ptr
      %flags2 = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
      %s2 = arith.shrui %a, %c12 : i64
      %lw18 = llvm.getelementptr %slots[%s2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %p, %lw18 : !llvm.ptr, !llvm.ptr
      %lw19 = llvm.getelementptr %flags2[%s2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f2 = llvm.load %lw19 : !llvm.ptr -> i64
      %f3 = arith.ori %f2, %c1 : i64
      %lw20 = llvm.getelementptr %flags2[%s2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %f3, %lw20 : i64, !llvm.ptr
      // Atomic: bpt_flush writes concurrently.
      %wrq = layout.addr %d, @tb_dev::@writes : !llvm.ptr
      %lw22 = llvm.atomicrmw add %wrq, %c1 monotonic : !llvm.ptr, i64
      scf.yield %c0 : i64
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
      %erq2 = layout.addr %d, @tb_dev::@errors : !llvm.ptr
      %lw24 = llvm.atomicrmw add %erq2, %c1 monotonic : !llvm.ptr, i64
      scf.yield %eio : i64
    }
    return %r : i64
  }

  func.func private @tb_dev_new() -> !llvm.ptr {
    %c96 = arith.constant 96 : i64
    %c4096 = arith.constant 4096 : i64
    %c32768 = arith.constant 32768 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = llvm.call @alloc_zeroed(%c96) : (i64) -> !llvm.ptr
    %slots = llvm.call @alloc_zeroed(%c32768) : (i64) -> !llvm.ptr
    %flags = llvm.call @alloc_zeroed(%c32768) : (i64) -> !llvm.ptr
    %okd = llvm.icmp "ne" %d, %null : !llvm.ptr
    %oks = llvm.icmp "ne" %slots, %null : !llvm.ptr
    %okf = llvm.icmp "ne" %flags, %null : !llvm.ptr
    %ok1 = arith.andi %okd, %oks : i1
    %ok = arith.andi %ok1, %okf : i1
    scf.if %ok {
      layout.store %slots, %d, @tb_dev::@slots : !llvm.ptr, !llvm.ptr
      layout.store %flags, %d, @tb_dev::@flags : !llvm.ptr, !llvm.ptr
      layout.store %c4096, %d, @tb_dev::@cap : i64, !llvm.ptr
      %p0 = work.fn_addr @tb_release
      %lw25 = layout.addr %d, @tb_dev::@ops : !llvm.ptr
      layout.store %p0, %lw25, @bpt_ops::@release : !llvm.ptr, !llvm.ptr
      %p1 = work.fn_addr @tb_read
      %lw26 = layout.addr %d, @tb_dev::@ops : !llvm.ptr
      layout.store %p1, %lw26, @bpt_ops::@read : !llvm.ptr, !llvm.ptr
      %p2 = work.fn_addr @tb_alloc
      %lw27 = layout.addr %d, @tb_dev::@ops : !llvm.ptr
      layout.store %p2, %lw27, @bpt_ops::@alloc : !llvm.ptr, !llvm.ptr
      %p3 = work.fn_addr @tb_write
      %lw28 = layout.addr %d, @tb_dev::@ops : !llvm.ptr
      layout.store %p3, %lw28, @bpt_ops::@write : !llvm.ptr, !llvm.ptr
    } else {
      llvm.call @free(%flags) : (!llvm.ptr) -> ()
      llvm.call @free(%slots) : (!llvm.ptr) -> ()
      llvm.call @free(%d) : (!llvm.ptr) -> ()
    }
    %r = arith.select %ok, %d, %null : !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func private @tb_dev_free(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %slots = layout.load %d, @tb_dev::@slots : !llvm.ptr -> !llvm.ptr
    %flags = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %c4096 step %c1 : i64 {
      %lw29 = llvm.getelementptr %slots[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %lw29 : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%flags) : (!llvm.ptr) -> ()
    llvm.call @free(%slots) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }

  func.func private @tb_ops(%d: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %d, @tb_dev::@ops : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @tb_flag(%d: !llvm.ptr, %s: i64) -> i64 {
    %flags = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
    %lw30 = llvm.getelementptr %flags[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %f = llvm.load %lw30 : !llvm.ptr -> i64
    return %f : i64
  }

  func.func private @tb_slot_img(%d: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %slots = layout.load %d, @tb_dev::@slots : !llvm.ptr -> !llvm.ptr
    %lw31 = llvm.getelementptr %slots[%s] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %p = llvm.load %lw31 : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Released slots in [lo, hi).
  func.func private @tb_rel_count(%d: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %r = scf.for %s = %lo to %hi step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %f = func.call @tb_flag(%d, %s) : (!llvm.ptr, i64) -> i64
      %b = arith.andi %f, %c2 : i64
      %rel = arith.cmpi ne, %b, %c0 : i64
      %one = arith.extui %rel : i1 to i64
      %acc2 = arith.addi %acc, %one : i64
      scf.yield %acc2 : i64
    }
    return %r : i64
  }

  // Written slots never released.
  func.func private @tb_unreleased(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %next = layout.load %d, @tb_dev::@next : !llvm.ptr -> i64
    %end = arith.addi %next, %c1 : i64
    %r = scf.for %s = %c1 to %end step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %f = func.call @tb_flag(%d, %s) : (!llvm.ptr, i64) -> i64
      %b = arith.andi %f, %c3 : i64
      %live = arith.cmpi eq, %b, %c1 : i64
      %one = arith.extui %live : i1 to i64
      %acc2 = arith.addi %acc, %one : i64
      scf.yield %acc2 : i64
    }
    return %r : i64
  }

  // ---- keys, values, tree shape ----------------------------------------------

  // Value word j of key (k0, k1) in version tag.
  func.func private @tb_word(%k0: i64, %k1: i64, %tag: i64, %j: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %a = arith.shli %k1, %c4 : i64
    %b = arith.shli %j, %c1 : i64
    %s1 = arith.addi %a, %b : i64
    %s2 = arith.addi %s1, %tag : i64
    %h = llvm.call @mix64(%s2) : (i64) -> i64
    %x = arith.addi %k0, %h : i64
    %w = llvm.call @mix64(%x) : (i64) -> i64
    return %w : i64
  }

  func.func private @tb_fill(%buf: !llvm.ptr, %k0: i64, %k1: i64, %tag: i64, %vs: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %nw = arith.shrui %vs, %c3 : i64
    scf.for %j = %c0 to %nw step %c1 : i64 {
      %w = func.call @tb_word(%k0, %k1, %tag, %j) : (i64, i64, i64, i64) -> i64
      %lw32 = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %w, %lw32 : i64, !llvm.ptr
    }
    return
  }

  func.func private @tb_vok(%buf: !llvm.ptr, %k0: i64, %k1: i64, %tag: i64, %vs: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %nw = arith.shrui %vs, %c3 : i64
    %ok = scf.for %j = %c0 to %nw step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %w = func.call @tb_word(%k0, %k1, %tag, %j) : (i64, i64, i64, i64) -> i64
      %lw33 = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %lw33 : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %v, %w : i64
      %acc2 = arith.andi %acc, %eq : i1
      scf.yield %acc2 : i1
    }
    return %ok : i1
  }

  // (a0, a1, a2) > (b0, b1, b2), unsigned lexicographic.
  func.func private @tb_kgt(%a0: i64, %a1: i64, %a2: i64, %b0: i64, %b1: i64, %b2: i64) -> i1 {
    %gt2 = arith.cmpi ugt, %a2, %b2 : i64
    %eq1 = arith.cmpi eq, %a1, %b1 : i64
    %gt1 = arith.cmpi ugt, %a1, %b1 : i64
    %eq0 = arith.cmpi eq, %a0, %b0 : i64
    %gt0 = arith.cmpi ugt, %a0, %b0 : i64
    %t1 = arith.andi %eq1, %gt2 : i1
    %r1 = arith.ori %gt1, %t1 : i1
    %t0 = arith.andi %eq0, %r1 : i1
    %r0 = arith.ori %gt0, %t0 : i1
    return %r0 : i1
  }

  // Height of a non-empty RAM tree (root handle -> image -> level).
  func.func private @tb_height(%t: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %img = layout.load %root, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %l = layout.load %img, @bpt_img::@level : !llvm.ptr -> i16
    %l64 = arith.extui %l : i16 to i64
    %h = arith.addi %l64, %c1 : i64
    return %h : i64
  }

  // Nodes of h's subtree whose address lies in [lo, hi) or that have such a
  // descendant (from the documented handle/image layout).
  func.func private @tb_expect_touch(%h: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %l = layout.load %img, @bpt_img::@level : !llvm.ptr -> i16
    %n16 = layout.load %img, @bpt_img::@count : !llvm.ptr -> i16
    %n = arith.extui %n16 : i16 to i64
    %z16 = arith.constant 0 : i16
    %inner = arith.cmpi ne, %l, %z16 : i16
    %sub = scf.if %inner -> (i64) {
      %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
      %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %lw34 = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %kid = llvm.load %lw34 : !llvm.ptr -> !llvm.ptr
        %k = func.call @tb_expect_touch(%kid, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
        %acc2 = arith.addi %acc, %k : i64
        scf.yield %acc2 : i64
      }
      scf.yield %s : i64
    } else {
      scf.yield %c0 : i64
    }
    %a = layout.load %h, @bpt_node::@addr : !llvm.ptr -> i64
    %ge = arith.cmpi uge, %a, %lo : i64
    %lt = arith.cmpi ult, %a, %hi : i64
    %inr = arith.andi %ge, %lt : i1
    %below = arith.cmpi ne, %sub, %c0 : i64
    %self = arith.ori %inr, %below : i1
    %one = arith.extui %self : i1 to i64
    %r = arith.addi %sub, %one : i64
    return %r : i64
  }

  // ---- callbacks -------------------------------------------------------------

  // Scan checker context (@tb_scan, 16 words): count, previous key, has
  // previous, errors, state (per index k1: 0 absent, 1 + value tag) or
  // null, vsize, stop after this many entries (0 never), stop value,
  // state length, expected k2, allowed k0 range.  With a state,
  // keys are (mix64(k1), k1, k2).
  func.func private @tb_sc_init(%c: !llvm.ptr, %state: !llvm.ptr, %vs: i64, %n: i64, %k2: i64, %lo0: i64, %hi0: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %c0, %c, @tb_scan::@count : i64, !llvm.ptr
    layout.store %c0, %c, @tb_scan::@has : i64, !llvm.ptr
    layout.store %c0, %c, @tb_scan::@errors : i64, !llvm.ptr
    layout.store %state, %c, @tb_scan::@state : !llvm.ptr, !llvm.ptr
    layout.store %vs, %c, @tb_scan::@vsize : i64, !llvm.ptr
    layout.store %c0, %c, @tb_scan::@stop : i64, !llvm.ptr
    layout.store %c0, %c, @tb_scan::@stopv : i64, !llvm.ptr
    layout.store %n, %c, @tb_scan::@slen : i64, !llvm.ptr
    layout.store %k2, %c, @tb_scan::@k2 : i64, !llvm.ptr
    layout.store %lo0, %c, @tb_scan::@lo0 : i64, !llvm.ptr
    layout.store %hi0, %c, @tb_scan::@hi0 : i64, !llvm.ptr
    return
  }

  func.func private @tb_scan_cb(%c: !llvm.ptr, %kp: !llvm.ptr, %vp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %cnt0 = layout.load %c, @tb_scan::@count : !llvm.ptr -> i64
    %cnt = arith.addi %cnt0, %c1 : i64
    layout.store %cnt, %c, @tb_scan::@count : i64, !llvm.ptr
    %lw35 = llvm.getelementptr %kp[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k0 = llvm.load %lw35 : !llvm.ptr -> i64
    %lw36 = llvm.getelementptr %kp[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k1 = llvm.load %lw36 : !llvm.ptr -> i64
    %lw37 = llvm.getelementptr %kp[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %k2 = llvm.load %lw37 : !llvm.ptr -> i64
    %p0 = layout.load %c, @tb_scan::@prev[%c0] : !llvm.ptr -> i64
    %p1 = layout.load %c, @tb_scan::@prev[%c1] : !llvm.ptr -> i64
    %p2 = layout.load %c, @tb_scan::@prev[%c2] : !llvm.ptr -> i64
    %has = layout.load %c, @tb_scan::@has : !llvm.ptr -> i64
    %first = arith.cmpi eq, %has, %c0 : i64
    %gt = func.call @tb_kgt(%k0, %k1, %k2, %p0, %p1, %p2) : (i64, i64, i64, i64, i64, i64) -> i1
    %order = arith.ori %first, %gt : i1
    %lo0 = layout.load %c, @tb_scan::@lo0 : !llvm.ptr -> i64
    %hi0 = layout.load %c, @tb_scan::@hi0 : !llvm.ptr -> i64
    %ge = arith.cmpi uge, %k0, %lo0 : i64
    %le = arith.cmpi ule, %k0, %hi0 : i64
    %range = arith.andi %ge, %le : i1
    %state = layout.load %c, @tb_scan::@state : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %state, %null : !llvm.ptr
    %vok = scf.if %hs -> (i1) {
      %n = layout.load %c, @tb_scan::@slen : !llvm.ptr -> i64
      %inr = arith.cmpi ult, %k1, %n : i64
      %v = scf.if %inr -> (i1) {
        %lw38 = llvm.getelementptr %state[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %s = llvm.load %lw38 : !llvm.ptr -> i64
        %live = arith.cmpi ne, %s, %c0 : i64
        %kk0 = llvm.call @mix64(%k1) : (i64) -> i64
        %same0 = arith.cmpi eq, %k0, %kk0 : i64
        %ek2 = layout.load %c, @tb_scan::@k2 : !llvm.ptr -> i64
        %same2 = arith.cmpi eq, %k2, %ek2 : i64
        %tag = arith.subi %s, %c1 : i64
        %vs = layout.load %c, @tb_scan::@vsize : !llvm.ptr -> i64
        %vv = func.call @tb_vok(%vp, %k0, %k1, %tag, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %a1 = arith.andi %live, %same0 : i1
        %a2 = arith.andi %a1, %same2 : i1
        %a3 = arith.andi %a2, %vv : i1
        scf.yield %a3 : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %v : i1
    } else {
      scf.yield %true : i1
    }
    %ok1 = arith.andi %order, %range : i1
    %ok = arith.andi %ok1, %vok : i1
    %bad = arith.xori %ok, %true : i1
    scf.if %bad {
      %lw39 = layout.load %c, @tb_scan::@errors : !llvm.ptr -> i64
      %lw40 = arith.addi %lw39, %c1 : i64
      layout.store %lw40, %c, @tb_scan::@errors : i64, !llvm.ptr
    }
    layout.store %k0, %c, @tb_scan::@prev[%c0] : i64, !llvm.ptr
    layout.store %k1, %c, @tb_scan::@prev[%c1] : i64, !llvm.ptr
    layout.store %k2, %c, @tb_scan::@prev[%c2] : i64, !llvm.ptr
    layout.store %c1, %c, @tb_scan::@has : i64, !llvm.ptr
    %stop = layout.load %c, @tb_scan::@stop : !llvm.ptr -> i64
    %sv = layout.load %c, @tb_scan::@stopv : !llvm.ptr -> i64
    %armed = arith.cmpi ne, %stop, %c0 : i64
    %reached = arith.cmpi eq, %cnt, %stop : i64
    %hit = arith.andi %armed, %reached : i1
    %r = arith.select %hit, %sv, %c0 : i64
    return %r : i64
  }

  // Walk context (@tb_walk, 8 words): nodes, address range [lo, hi),
  // nodes in that range.
  func.func private @tb_wc_init(%c: !llvm.ptr, %lo: i64, %hi: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %c, @tb_walk::@nodes : i64, !llvm.ptr
    layout.store %lo, %c, @tb_walk::@lo : i64, !llvm.ptr
    layout.store %hi, %c, @tb_walk::@hi : i64, !llvm.ptr
    layout.store %c0, %c, @tb_walk::@inrange : i64, !llvm.ptr
    return
  }

  func.func private @tb_node_cb(%c: !llvm.ptr, %a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lw41 = layout.load %c, @tb_walk::@nodes : !llvm.ptr -> i64
    %lw42 = arith.addi %lw41, %c1 : i64
    layout.store %lw42, %c, @tb_walk::@nodes : i64, !llvm.ptr
    %lo = layout.load %c, @tb_walk::@lo : !llvm.ptr -> i64
    %hi = layout.load %c, @tb_walk::@hi : !llvm.ptr -> i64
    %ge = arith.cmpi uge, %a, %lo : i64
    %lt = arith.cmpi ult, %a, %hi : i64
    %inr = arith.andi %ge, %lt : i1
    scf.if %inr {
      %lw43 = layout.load %c, @tb_walk::@inrange : !llvm.ptr -> i64
      %lw44 = arith.addi %lw43, %c1 : i64
      layout.store %lw44, %c, @tb_walk::@inrange : i64, !llvm.ptr
    }
    return %c0 : i64
  }


  // bpt_touch of every slot address in [lo, hi): the sum of the nodes
  // shadowed, or the first error.
  func.func private @tb_touch_slots(%t: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %r = scf.for %sl = %lo to %hi step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ok = arith.cmpi sge, %acc, %c0 : i64
      %a2 = scf.if %ok -> (i64) {
        %a = arith.shli %sl, %c12 : i64
        %k = llvm.call @bpt_touch(%t, %a) : (!llvm.ptr, i64) -> i64
        %bad = arith.cmpi slt, %k, %c0 : i64
        %sum = arith.addi %acc, %k : i64
        %x = arith.select %bad, %k, %sum : i64
        scf.yield %x : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  // Inserts keys (mix64(i), i, k2), i < n, with tag-0 values; state[i] = 1.
  // Returns the number of puts that did not report 0.
  func.func private @tb_fill_tree(%t: !llvm.ptr, %state: !llvm.ptr, %n: i64, %k2: i64, %vs: i64, %val: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %k0 = llvm.call @mix64(%i) : (i64) -> i64
      func.call @tb_fill(%val, %k0, %i, %c0, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %r = llvm.call @bpt_put(%t, %k0, %i, %k2, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %lw45 = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c1, %lw45 : i64, !llvm.ptr
      %bad = arith.cmpi ne, %r, %c0 : i64
      %b = arith.extui %bad : i1 to i64
      %acc2 = arith.addi %acc, %b : i64
      scf.yield %acc2 : i64
    }
    return %e : i64
  }

  // Live keys (state != 0) with lo0 <= mix64(i) <= hi0.
  func.func private @tb_live_in(%state: !llvm.ptr, %n: i64, %lo0: i64, %hi0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %lw46 = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %lw46 : !llvm.ptr -> i64
      %live = arith.cmpi ne, %s, %c0 : i64
      %k0 = llvm.call @mix64(%i) : (i64) -> i64
      %ge = arith.cmpi uge, %k0, %lo0 : i64
      %le = arith.cmpi ule, %k0, %hi0 : i64
      %a1 = arith.andi %live, %ge : i1
      %a2 = arith.andi %a1, %le : i1
      %one = arith.extui %a2 : i1 to i64
      %acc2 = arith.addi %acc, %one : i64
      scf.yield %acc2 : i64
    }
    return %r : i64
  }

  // Probes bpt_first_ge(t, (p0, p1, 0)) against a brute-force search of the
  // model (keys (mix64(i), i, 0)); 0 when they agree.
  func.func private @tb_fge_one(%t: !llvm.ptr, %state: !llvm.ptr, %n: i64, %vs: i64, %p0: i64, %p1: i64, %kout: !llvm.ptr, %vout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %best:2 = scf.for %i = %c0 to %n step %c1 iter_args(%bi = %m1, %b0 = %c0) -> (i64, i64) : i64 {
      %lw47 = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %lw47 : !llvm.ptr -> i64
      %live = arith.cmpi ne, %s, %c0 : i64
      %k0 = llvm.call @mix64(%i) : (i64) -> i64
      %gt0 = arith.cmpi ugt, %k0, %p0 : i64
      %eq0 = arith.cmpi eq, %k0, %p0 : i64
      %ge1 = arith.cmpi uge, %i, %p1 : i64
      %e1 = arith.andi %eq0, %ge1 : i1
      %ge = arith.ori %gt0, %e1 : i1
      %none = arith.cmpi slt, %bi, %c0 : i64
      %lt0 = arith.cmpi ult, %k0, %b0 : i64
      %eqb = arith.cmpi eq, %k0, %b0 : i64
      %lti = arith.cmpi ult, %i, %bi : i64
      %e2 = arith.andi %eqb, %lti : i1
      %smaller = arith.ori %lt0, %e2 : i1
      %better = arith.ori %none, %smaller : i1
      %a1 = arith.andi %live, %ge : i1
      %take = arith.andi %a1, %better : i1
      %nbi = arith.select %take, %i, %bi : i64
      %nb0 = arith.select %take, %k0, %b0 : i64
      scf.yield %nbi, %nb0 : i64, i64
    }
    %r = llvm.call @bpt_first_ge(%t, %p0, %p1, %c0, %kout, %vout) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %found = arith.cmpi sge, %best#0, %c0 : i64
    %ok = scf.if %found -> (i1) {
      %r1 = arith.cmpi eq, %r, %c1 : i64
      %lw48 = llvm.getelementptr %kout[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o0 = llvm.load %lw48 : !llvm.ptr -> i64
      %lw49 = llvm.getelementptr %kout[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o1 = llvm.load %lw49 : !llvm.ptr -> i64
      %lw50 = llvm.getelementptr %kout[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o2 = llvm.load %lw50 : !llvm.ptr -> i64
      %q0 = arith.cmpi eq, %o0, %best#1 : i64
      %q1 = arith.cmpi eq, %o1, %best#0 : i64
      %q2 = arith.cmpi eq, %o2, %c0 : i64
      %lw51 = llvm.getelementptr %state[%best#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %lw51 : !llvm.ptr -> i64
      %tag = arith.subi %s, %c1 : i64
      %v = func.call @tb_vok(%vout, %best#1, %best#0, %tag, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %a1 = arith.andi %r1, %q0 : i1
      %a2 = arith.andi %a1, %q1 : i1
      %a3 = arith.andi %a2, %q2 : i1
      %a4 = arith.andi %a3, %v : i1
      scf.yield %a4 : i1
    } else {
      %r0 = arith.cmpi eq, %r, %c0 : i64
      scf.yield %r0 : i1
    }
    %true = arith.constant true
    %bad = arith.xori %ok, %true : i1
    %b = arith.extui %bad : i1 to i64
    return %b : i64
  }

  // ---- tests -------------------------------------------------------------------

  func.func @test_bptree_ops() -> i64 attributes {test.pure} {
    %tbtag = arith.constant 23130 : i64
    %tbcap = arith.constant 4096 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c77 = arith.constant 77 : i64
    %c619 = arith.constant 619 : i64
    %c1000 = arith.constant 1000 : i64
    %c2000 = arith.constant 2000 : i64
    %n = arith.constant 20000 : i64
    %nlive = arith.constant 13333 : i64
    %vs = arith.constant 32 : i64
    %max = arith.constant -1 : i64
    %ra = arith.constant 4611686018427387904 : i64
    %rb = arith.constant 9223372036854775807 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %val = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %kout = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sc = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dev = func.call @tb_dev_new() : () -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %res = scf.if %nodev -> (i64) {
      %c100 = arith.constant 100 : i64
      scf.yield %c100 : i64
    } else {
      %nb = arith.muli %n, %c8 : i64
      %state = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %ops = func.call @tb_ops(%dev) : (!llvm.ptr) -> !llvm.ptr
      llvm.call @bpt_init(%t, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      // Inserts and gets.
      %e1 = func.call @tb_fill_tree(%t, %state, %n, %c0, %vs, %val) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok1 = arith.cmpi eq, %e1, %c0 : i64
      // Built in RAM below the cap: every node resident (and dirty).
      %nodes0 = layout.load %t, @bpt_tree::@nodes : !llvm.ptr -> i64
      %res0 = layout.load %t, @bpt_tree::@resident : !llvm.ptr -> i64
      %ok2a = arith.cmpi eq, %nodes0, %res0 : i64
      %ok2b = arith.cmpi ugt, %nodes0, %c64 : i64
      %ok2 = arith.andi %ok2a, %ok2b : i1
      %e2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %k0 = llvm.call @mix64(%i) : (i64) -> i64
        %r = llvm.call @bpt_get(%t, %k0, %i, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %f = arith.cmpi eq, %r, %c1 : i64
        %v = func.call @tb_vok(%val, %k0, %i, %c0, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %ra2 = llvm.call @bpt_get(%t, %k0, %i, %c1, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %abs = arith.cmpi eq, %ra2, %c0 : i64
        %g1 = arith.andi %f, %v : i1
        %g = arith.andi %g1, %abs : i1
        %bad = arith.xori %g, %true : i1
        %b = arith.extui %bad : i1 to i64
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %ok3 = arith.cmpi eq, %e2, %c0 : i64
      // First flush: every node written once.
      %root1 = llvm.call @bpt_flush(%t, %c1, %c1000) : (!llvm.ptr, i64, i64) -> i64
      %ok4a = arith.cmpi sgt, %root1, %c0 : i64
      %d1 = func.call @tree_dirty(%t) : (!llvm.ptr) -> i1
      %ok4b = arith.xori %d1, %true : i1
      %w1 = layout.load %dev, @tb_dev::@writes : !llvm.ptr -> i64
      %nodes1 = layout.load %t, @bpt_tree::@nodes : !llvm.ptr -> i64
      %ok4c = arith.cmpi eq, %w1, %nodes1 : i64
      %ok4d = arith.andi %ok4a, %ok4b : i1
      %ok4 = arith.andi %ok4d, %ok4c : i1
      // Replace every even key (tag 1).
      %e3 = scf.for %i3 = %c0 to %n step %c1 iter_args(%acc3 = %c0) -> (i64) : i64 {
        %odd = arith.andi %i3, %c1 : i64
        %even = arith.cmpi eq, %odd, %c0 : i64
        %b3 = scf.if %even -> (i64) {
          %k0 = llvm.call @mix64(%i3) : (i64) -> i64
          func.call @tb_fill(%val, %k0, %i3, %c1, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          %r = llvm.call @bpt_put(%t, %k0, %i3, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          %lw52 = llvm.getelementptr %state[%i3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %c2, %lw52 : i64, !llvm.ptr
          %bad = arith.cmpi ne, %r, %c1 : i64
          %b = arith.extui %bad : i1 to i64
          scf.yield %b : i64
        } else {
          scf.yield %c0 : i64
        }
        %acc4 = arith.addi %acc3, %b3 : i64
        scf.yield %acc4 : i64
      }
      %ok5 = arith.cmpi eq, %e3, %c0 : i64
      // Delete every third key, then again every sixth (now absent).
      %e4 = scf.for %i4 = %c0 to %n step %c1 iter_args(%acc5 = %c0) -> (i64) : i64 {
        %m3 = arith.remui %i4, %c3 : i64
        %hit = arith.cmpi eq, %m3, %c0 : i64
        %b4 = scf.if %hit -> (i64) {
          %k0 = llvm.call @mix64(%i4) : (i64) -> i64
          %r = llvm.call @bpt_del(%t, %k0, %i4, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
          %lw53 = llvm.getelementptr %state[%i4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %c0, %lw53 : i64, !llvm.ptr
          %bad = arith.cmpi ne, %r, %c1 : i64
          %b = arith.extui %bad : i1 to i64
          scf.yield %b : i64
        } else {
          scf.yield %c0 : i64
        }
        %acc6 = arith.addi %acc5, %b4 : i64
        scf.yield %acc6 : i64
      }
      %ok6 = arith.cmpi eq, %e4, %c0 : i64
      %e5 = scf.for %i5 = %c0 to %n step %c6 iter_args(%acc7 = %c0) -> (i64) : i64 {
        %k0 = llvm.call @mix64(%i5) : (i64) -> i64
        %r = llvm.call @bpt_del(%t, %k0, %i5, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        %bad = arith.cmpi ne, %r, %c0 : i64
        %b = arith.extui %bad : i1 to i64
        %acc8 = arith.addi %acc7, %b : i64
        scf.yield %acc8 : i64
      }
      %ok7 = arith.cmpi eq, %e5, %c0 : i64
      %live = func.call @tb_live_in(%state, %n, %c0, %max) : (!llvm.ptr, i64, i64, i64) -> i64
      %ok8 = arith.cmpi eq, %live, %nlive : i64
      // Gets against the model.
      %e6 = scf.for %i6 = %c0 to %n step %c1 iter_args(%acc9 = %c0) -> (i64) : i64 {
        %k0 = llvm.call @mix64(%i6) : (i64) -> i64
        %lw54 = llvm.getelementptr %state[%i6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %s = llvm.load %lw54 : !llvm.ptr -> i64
        %r = llvm.call @bpt_get(%t, %k0, %i6, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %lv = arith.cmpi ne, %s, %c0 : i64
        %exp = arith.extui %lv : i1 to i64
        %okr = arith.cmpi eq, %r, %exp : i64
        %vchk = scf.if %lv -> (i1) {
          %tag = arith.subi %s, %c1 : i64
          %v = func.call @tb_vok(%val, %k0, %i6, %tag, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
          scf.yield %v : i1
        } else {
          scf.yield %true : i1
        }
        %g = arith.andi %okr, %vchk : i1
        %bad = arith.xori %g, %true : i1
        %b = arith.extui %bad : i1 to i64
        %acc10 = arith.addi %acc9, %b : i64
        scf.yield %acc10 : i64
      }
      %ok9 = arith.cmpi eq, %e6, %c0 : i64
      // Full scan.
      %cbp = work.fn_addr @tb_scan_cb
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c0, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %s1 = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %max, %max, %max, %cbp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn1 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se1 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %q1 = arith.cmpi eq, %s1, %c0 : i64
      %q2 = arith.cmpi eq, %sn1, %live : i64
      %q3 = arith.cmpi eq, %se1, %c0 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %ok10 = arith.andi %q12, %q3 : i1
      // Sub-range scan: k0 in [2^62, 2^63 - 1].
      %exp2 = func.call @tb_live_in(%state, %n, %ra, %rb) : (!llvm.ptr, i64, i64, i64) -> i64
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c0, %ra, %rb) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %s2 = llvm.call @bpt_scan(%t, %ra, %c0, %c0, %rb, %max, %max, %cbp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn2 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se2 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %q4 = arith.cmpi eq, %s2, %c0 : i64
      %q5 = arith.cmpi eq, %sn2, %exp2 : i64
      %q6 = arith.cmpi eq, %se2, %c0 : i64
      %q7 = arith.cmpi sgt, %exp2, %c0 : i64
      %q45 = arith.andi %q4, %q5 : i1
      %q456 = arith.andi %q45, %q6 : i1
      %ok11 = arith.andi %q456, %q7 : i1
      // A callback result stops the scan.
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c0, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      layout.store %c10, %sc, @tb_scan::@stop : i64, !llvm.ptr
      layout.store %c77, %sc, @tb_scan::@stopv : i64, !llvm.ptr
      %s3 = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %max, %max, %max, %cbp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn3 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se3 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %q8 = arith.cmpi eq, %s3, %c77 : i64
      %q9 = arith.cmpi eq, %sn3, %c10 : i64
      %q10 = arith.cmpi eq, %se3, %c0 : i64
      %q89 = arith.andi %q8, %q9 : i1
      %ok12 = arith.andi %q89, %q10 : i1
      // bpt_first_ge: exact keys (present or deleted) and just above them.
      %e7 = scf.for %q = %c0 to %c64 step %c1 iter_args(%acc11 = %c0) -> (i64) : i64 {
        %qm = arith.muli %q, %c619 : i64
        %j = arith.remui %qm, %n : i64
        %kj = llvm.call @mix64(%j) : (i64) -> i64
        %b1 = func.call @tb_fge_one(%t, %state, %n, %vs, %kj, %j, %kout, %val) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %kj1 = arith.addi %kj, %c1 : i64
        %b2 = func.call @tb_fge_one(%t, %state, %n, %vs, %kj1, %c0, %kout, %val) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %a1 = arith.addi %acc11, %b1 : i64
        %a2 = arith.addi %a1, %b2 : i64
        scf.yield %a2 : i64
      }
      %ok13 = arith.cmpi eq, %e7, %c0 : i64
      %rf = llvm.call @bpt_first_ge(%t, %max, %max, %max, %kout, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %ok14 = arith.cmpi eq, %rf, %c0 : i64
      // Second flush, device accounting, clear.
      %root2 = llvm.call @bpt_flush(%t, %c2, %c2000) : (!llvm.ptr, i64, i64) -> i64
      %d2 = func.call @tree_dirty(%t) : (!llvm.ptr) -> i1
      %q11 = arith.cmpi sgt, %root2, %c0 : i64
      %q12b = arith.cmpi ne, %root2, %root1 : i64
      %q13 = arith.xori %d2, %true : i1
      %q1112 = arith.andi %q11, %q12b : i1
      %ok15 = arith.andi %q1112, %q13 : i1
      %errs = layout.load %dev, @tb_dev::@errors : !llvm.ptr -> i64
      %ok16 = arith.cmpi eq, %errs, %c0 : i64
      llvm.call @bpt_clear(%t) : (!llvm.ptr) -> ()
      %nodes2 = layout.load %t, @bpt_tree::@nodes : !llvm.ptr -> i64
      %res3 = layout.load %t, @bpt_tree::@resident : !llvm.ptr -> i64
      %rt = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
      %q14 = arith.cmpi eq, %nodes2, %c0 : i64
      %q15 = arith.cmpi eq, %res3, %c0 : i64
      %q16 = llvm.icmp "eq" %rt, %null : !llvm.ptr
      %q1415 = arith.andi %q14, %q15 : i1
      %ok17 = arith.andi %q1415, %q16 : i1
      llvm.call @free(%state) : (!llvm.ptr) -> ()
      func.call @tb_dev_free(%dev) : (!llvm.ptr) -> ()
      %r1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
      %r2 = llvm.call @t_expect(%r1, %ok2, %c2) : (i64, i1, i64) -> i64
      %r3 = llvm.call @t_expect(%r2, %ok3, %c3) : (i64, i1, i64) -> i64
      %r4 = llvm.call @t_expect(%r3, %ok4, %c4) : (i64, i1, i64) -> i64
      %r5 = llvm.call @t_expect(%r4, %ok5, %c5) : (i64, i1, i64) -> i64
      %r6 = llvm.call @t_expect(%r5, %ok6, %c6) : (i64, i1, i64) -> i64
      %c7 = arith.constant 7 : i64
      %r7 = llvm.call @t_expect(%r6, %ok7, %c7) : (i64, i1, i64) -> i64
      %r8 = llvm.call @t_expect(%r7, %ok8, %c8) : (i64, i1, i64) -> i64
      %r9 = llvm.call @t_expect(%r8, %ok9, %c9) : (i64, i1, i64) -> i64
      %r10 = llvm.call @t_expect(%r9, %ok10, %c10) : (i64, i1, i64) -> i64
      %c11 = arith.constant 11 : i64
      %r11 = llvm.call @t_expect(%r10, %ok11, %c11) : (i64, i1, i64) -> i64
      %c12 = arith.constant 12 : i64
      %r12 = llvm.call @t_expect(%r11, %ok12, %c12) : (i64, i1, i64) -> i64
      %c13 = arith.constant 13 : i64
      %r13 = llvm.call @t_expect(%r12, %ok13, %c13) : (i64, i1, i64) -> i64
      %c14 = arith.constant 14 : i64
      %r14 = llvm.call @t_expect(%r13, %ok14, %c14) : (i64, i1, i64) -> i64
      %c15 = arith.constant 15 : i64
      %r15 = llvm.call @t_expect(%r14, %ok15, %c15) : (i64, i1, i64) -> i64
      %r16 = llvm.call @t_expect(%r15, %ok16, %c16) : (i64, i1, i64) -> i64
      %c17 = arith.constant 17 : i64
      %r17 = llvm.call @t_expect(%r16, %ok17, %c17) : (i64, i1, i64) -> i64
      scf.yield %r17 : i64
    }
    return %res : i64
  }

  func.func @test_bptree_cow() -> i64 attributes {test.pure} {
    %tbtag = arith.constant 23130 : i64
    %tbcap = arith.constant 4096 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %n = arith.constant 10000 : i64
    %vs = arith.constant 64 : i64
    %m = arith.constant 4321 : i64
    %max = arith.constant -1 : i64
    %ra = arith.constant 4611686018427387904 : i64
    %rb = arith.constant 9223372036854775807 : i64
    %ebadmsg = arith.constant -74 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %t1sz = layout.size @bpt_tree
    %t1 = llvm.alloca %t1sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t2sz = layout.size @bpt_tree
    %t2 = llvm.alloca %t2sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t3sz = layout.size @bpt_tree
    %t3 = llvm.alloca %t3sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %val = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sc = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %wc = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dev = func.call @tb_dev_new() : () -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %res = scf.if %nodev -> (i64) {
      scf.yield %c100 : i64
    } else {
      %nb = arith.muli %n, %c8 : i64
      %state = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %ops = func.call @tb_ops(%dev) : (!llvm.ptr) -> !llvm.ptr
      %scp = work.fn_addr @tb_scan_cb
      %ncp = work.fn_addr @tb_node_cb
      llvm.call @bpt_init(%t1, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %e1 = func.call @tb_fill_tree(%t1, %state, %n, %c7, %vs, %val) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok1 = arith.cmpi eq, %e1, %c0 : i64
      // Root A: every node written once, root header carries gen/time.
      %rootA = llvm.call @bpt_flush(%t1, %c1, %c100) : (!llvm.ptr, i64, i64) -> i64
      %nodes1 = layout.load %t1, @bpt_tree::@nodes : !llvm.ptr -> i64
      %w1 = layout.load %dev, @tb_dev::@writes : !llvm.ptr -> i64
      %d1 = func.call @tree_dirty(%t1) : (!llvm.ptr) -> i1
      %a1 = arith.cmpi sgt, %rootA, %c0 : i64
      %a2 = arith.cmpi eq, %w1, %nodes1 : i64
      %a3 = arith.xori %d1, %true : i1
      %a12 = arith.andi %a1, %a2 : i1
      %ok2 = arith.andi %a12, %a3 : i1
      %sA = arith.shrui %rootA, %c12 : i64
      %imgA = func.call @tb_slot_img(%dev, %sA) : (!llvm.ptr, i64) -> !llvm.ptr
      %gen = layout.load %imgA, @bpt_img::@gen : !llvm.ptr -> i64
      %tim = layout.load %imgA, @bpt_img::@time : !llvm.ptr -> i64
      %a4 = arith.cmpi eq, %gen, %c1 : i64
      %a5 = arith.cmpi eq, %tim, %c100 : i64
      %ok3 = arith.andi %a4, %a5 : i1
      %height = func.call @tb_height(%t1) : (!llvm.ptr) -> i64
      %ok4 = arith.cmpi uge, %height, %c3 : i64
      func.call @tb_wc_init(%wc, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %nw1 = llvm.call @bpt_nodes(%t1, %ncp, %wc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %clean1 = layout.load %wc, @tb_walk::@nodes : !llvm.ptr -> i64
      %ok5a = arith.cmpi eq, %clean1, %nodes1 : i64
      %ok5b = arith.cmpi eq, %nw1, %c0 : i64
      %ok5 = arith.andi %ok5a, %ok5b : i1
      // Replace key m: exactly its path in A is released.
      %rel0 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %k0m = llvm.call @mix64(%m) : (i64) -> i64
      func.call @tb_fill(%val, %k0m, %m, %c1, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %rp = llvm.call @bpt_put(%t1, %k0m, %m, %c7, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %rel1 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %drel = arith.subi %rel1, %rel0 : i64
      %sA1 = arith.addi %sA, %c1 : i64
      %relA = func.call @tb_rel_count(%dev, %c1, %sA1) : (!llvm.ptr, i64, i64) -> i64
      %fA = func.call @tb_flag(%dev, %sA) : (!llvm.ptr, i64) -> i64
      %fA2 = arith.andi %fA, %c2 : i64
      %d2 = func.call @tree_dirty(%t1) : (!llvm.ptr) -> i1
      %b1 = arith.cmpi eq, %rp, %c1 : i64
      %b2 = arith.cmpi eq, %drel, %height : i64
      %b3 = arith.cmpi eq, %relA, %height : i64
      %b4 = arith.cmpi ne, %fA2, %c0 : i64
      %b12 = arith.andi %b1, %b2 : i1
      %b123 = arith.andi %b12, %b3 : i1
      %b1234 = arith.andi %b123, %b4 : i1
      %ok6 = arith.andi %b1234, %d2 : i1
      func.call @tb_wc_init(%wc, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %nw2 = llvm.call @bpt_nodes(%t1, %ncp, %wc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %clean2 = layout.load %wc, @tb_walk::@nodes : !llvm.ptr -> i64
      %nh = arith.subi %nodes1, %height : i64
      %ok7a = arith.cmpi eq, %clean2, %nh : i64
      %ok7b = arith.cmpi eq, %nw2, %c0 : i64
      %ok7 = arith.andi %ok7a, %ok7b : i1
      // Re-flush writes exactly the path.
      %w2 = layout.load %dev, @tb_dev::@writes : !llvm.ptr -> i64
      %rootB = llvm.call @bpt_flush(%t1, %c2, %c200) : (!llvm.ptr, i64, i64) -> i64
      %w3 = layout.load %dev, @tb_dev::@writes : !llvm.ptr -> i64
      %dw = arith.subi %w3, %w2 : i64
      %d3 = func.call @tree_dirty(%t1) : (!llvm.ptr) -> i1
      %g1 = arith.cmpi sgt, %rootB, %c0 : i64
      %g2 = arith.cmpi ne, %rootB, %rootA : i64
      %g3 = arith.cmpi eq, %dw, %height : i64
      %g4 = arith.xori %d3, %true : i1
      %g12 = arith.andi %g1, %g2 : i1
      %g123 = arith.andi %g12, %g3 : i1
      %ok8 = arith.andi %g123, %g4 : i1
      // Snapshot A loaded into t2 keeps the old value.  The load reads
      // nothing: one root handle, no image.
      llvm.call @bpt_init(%t2, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %rd0 = layout.load %dev, @tb_dev::@reads : !llvm.ptr -> i64
      %rl = llvm.call @bpt_load(%t2, %rootA) : (!llvm.ptr, i64) -> i64
      %rd1 = layout.load %dev, @tb_dev::@reads : !llvm.ptr -> i64
      %res2 = layout.load %t2, @bpt_tree::@resident : !llvm.ptr -> i64
      %nodes2 = layout.load %t2, @bpt_tree::@nodes : !llvm.ptr -> i64
      %d4 = func.call @tree_dirty(%t2) : (!llvm.ptr) -> i1
      %h1 = arith.cmpi eq, %rl, %c0 : i64
      %h2a = arith.cmpi eq, %res2, %c0 : i64
      %h2b = arith.cmpi eq, %rd1, %rd0 : i64
      %h2 = arith.andi %h2a, %h2b : i1
      %h3 = arith.cmpi eq, %nodes2, %c1 : i64
      %h4 = arith.xori %d4, %true : i1
      %h12 = arith.andi %h1, %h2 : i1
      %h123 = arith.andi %h12, %h3 : i1
      %ok9 = arith.andi %h123, %h4 : i1
      %gg2 = llvm.call @bpt_get(%t2, %k0m, %m, %c7, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %vv2 = func.call @tb_vok(%val, %k0m, %m, %c0, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %gg1 = llvm.call @bpt_get(%t1, %k0m, %m, %c7, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %vv1 = func.call @tb_vok(%val, %k0m, %m, %c1, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %i1 = arith.cmpi eq, %gg2, %c1 : i64
      %i2 = arith.cmpi eq, %gg1, %c1 : i64
      %i12 = arith.andi %i1, %vv2 : i1
      %i123 = arith.andi %i12, %i2 : i1
      %ok10 = arith.andi %i123, %vv1 : i1
      %rel2 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %ok11 = arith.cmpi eq, %rel2, %rel1 : i64
      // Root B loaded into t3: the new value; t2 (A) lacks absent keys.
      llvm.call @bpt_init(%t3, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %rlb = llvm.call @bpt_load(%t3, %rootB) : (!llvm.ptr, i64) -> i64
      %dg2 = llvm.call @bpt_get(%t3, %k0m, %m, %c7, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %dv2 = func.call @tb_vok(%val, %k0m, %m, %c1, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %dg3 = llvm.call @bpt_get(%t2, %k0m, %m, %c8, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %j1 = arith.cmpi eq, %rlb, %c0 : i64
      %j2 = arith.cmpi eq, %dg2, %c1 : i64
      %j3 = arith.cmpi eq, %dg3, %c0 : i64
      %j12 = arith.andi %j1, %dv2 : i1
      %j123 = arith.andi %j12, %j2 : i1
      %ok12 = arith.andi %j123, %j3 : i1
      // B has as many nodes as A (only the path was rewritten), all clean;
      // the walk lets go of what it read: only the get's path stays.
      func.call @tb_wc_init(%wc, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %nw3 = llvm.call @bpt_nodes(%t3, %ncp, %wc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %bn = layout.load %wc, @tb_walk::@nodes : !llvm.ptr -> i64
      %bram = layout.load %t3, @bpt_tree::@resident : !llvm.ptr -> i64
      %d5 = func.call @tree_dirty(%t3) : (!llvm.ptr) -> i1
      %k1a = arith.cmpi eq, %bn, %nodes1 : i64
      %k1b = arith.cmpi eq, %nw3, %c0 : i64
      %k1 = arith.andi %k1a, %k1b : i1
      %k2 = arith.cmpi eq, %bram, %height : i64
      %k3 = arith.xori %d5, %true : i1
      %k12 = arith.andi %k1, %k2 : i1
      %ok13 = arith.andi %k12, %k3 : i1
      // Scans of A (old values): full and sub-range.
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c7, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %ss2 = llvm.call @bpt_scan(%t2, %c0, %c0, %c0, %max, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn2 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se2 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %l1 = arith.cmpi eq, %ss2, %c0 : i64
      %l2 = arith.cmpi eq, %sn2, %n : i64
      %l3 = arith.cmpi eq, %se2, %c0 : i64
      %l12 = arith.andi %l1, %l2 : i1
      %ok14 = arith.andi %l12, %l3 : i1
      %exp = func.call @tb_live_in(%state, %n, %ra, %rb) : (!llvm.ptr, i64, i64, i64) -> i64
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c7, %ra, %rb) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %ds3 = llvm.call @bpt_scan(%t2, %ra, %c0, %c0, %rb, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %dn3 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %de3 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %o1 = arith.cmpi eq, %ds3, %c0 : i64
      %o2 = arith.cmpi eq, %dn3, %exp : i64
      %o3 = arith.cmpi eq, %de3, %c0 : i64
      %o4 = arith.cmpi sgt, %exp, %c0 : i64
      %o12 = arith.andi %o1, %o2 : i1
      %o123 = arith.andi %o12, %o3 : i1
      %ok15 = arith.andi %o123, %o4 : i1
      // Scans of B and of the live tree show the new value.
      %lw55 = llvm.getelementptr %state[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c2, %lw55 : i64, !llvm.ptr
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c7, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %ds2 = llvm.call @bpt_scan(%t3, %c0, %c0, %c0, %max, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %dn2 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %de2 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c7, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %ss1 = llvm.call @bpt_scan(%t1, %c0, %c0, %c0, %max, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn1 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se1 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %p1 = arith.cmpi eq, %ds2, %c0 : i64
      %p2 = arith.cmpi eq, %dn2, %n : i64
      %p3 = arith.cmpi eq, %de2, %c0 : i64
      %p4 = arith.cmpi eq, %ss1, %c0 : i64
      %p5 = arith.cmpi eq, %sn1, %n : i64
      %p6 = arith.cmpi eq, %se1, %c0 : i64
      %p12 = arith.andi %p1, %p2 : i1
      %p123 = arith.andi %p12, %p3 : i1
      %p1234 = arith.andi %p123, %p4 : i1
      %p12345 = arith.andi %p1234, %p5 : i1
      %ok16 = arith.andi %p12345, %p6 : i1
      // A in RAM: every node of the written tree, every entry.
      func.call @tb_wc_init(%wc, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %nw4 = llvm.call @bpt_nodes(%t2, %ncp, %wc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %wn = layout.load %wc, @tb_walk::@nodes : !llvm.ptr -> i64
      %u2 = arith.cmpi eq, %wn, %nodes1 : i64
      %u3 = arith.cmpi eq, %nw4, %c0 : i64
      %ok17 = arith.andi %u2, %u3 : i1
      llvm.call @bpt_clear(%t3) : (!llvm.ptr) -> ()
      // Corrupt A's last child (written just before A): the load reads
      // nothing and succeeds; the full walk meets the bad image (-74) and
      // leaves nothing resident.
      %sC = arith.subi %sA, %c1 : i64
      %imgC = func.call @tb_slot_img(%dev, %sC) : (!llvm.ptr, i64) -> !llvm.ptr
      %bpC = llvm.getelementptr %imgC[200] : (!llvm.ptr) -> !llvm.ptr, i8
      %byC = llvm.load %bpC : !llvm.ptr -> i8
      %x5a = arith.constant 90 : i8
      %byCx = arith.xori %byC, %x5a : i8
      llvm.store %byCx, %bpC : i8, !llvm.ptr
      llvm.call @bpt_init(%t3, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %rc = llvm.call @bpt_load(%t3, %rootA) : (!llvm.ptr, i64) -> i64
      func.call @tb_wc_init(%wc, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %rcw = llvm.call @bpt_nodes(%t3, %ncp, %wc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %r3root = layout.load %t3, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
      %r3n = layout.load %t3, @bpt_tree::@nodes : !llvm.ptr -> i64
      %r3r = layout.load %t3, @bpt_tree::@resident : !llvm.ptr -> i64
      %v1a = arith.cmpi eq, %rc, %c0 : i64
      %v1b = arith.cmpi eq, %rcw, %ebadmsg : i64
      %v1 = arith.andi %v1a, %v1b : i1
      %v2 = llvm.icmp "ne" %r3root, %null : !llvm.ptr
      %v3 = arith.cmpi eq, %r3n, %c1 : i64
      %v4 = arith.cmpi eq, %r3r, %c0 : i64
      %v12 = arith.andi %v1, %v2 : i1
      %v123 = arith.andi %v12, %v3 : i1
      %ok18 = arith.andi %v123, %v4 : i1
      // A lookup routed through the bad node fails, one through another
      // child works, and the walk fails again the same way.
      %gb = llvm.call @bpt_get(%t3, %max, %max, %max, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %gg = llvm.call @bpt_get(%t3, %c0, %c0, %c0, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %rcb = llvm.call @bpt_nodes(%t3, %ncp, %wc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %w19a = arith.cmpi eq, %gb, %ebadmsg : i64
      %w19b = arith.cmpi eq, %gg, %c0 : i64
      %w19c = arith.cmpi eq, %rcb, %ebadmsg : i64
      %w19ab = arith.andi %w19a, %w19b : i1
      %ok19 = arith.andi %w19ab, %w19c : i1
      llvm.store %byC, %bpC : i8, !llvm.ptr
      func.call @tb_wc_init(%wc, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      %rc2 = llvm.call @bpt_nodes(%t3, %ncp, %wc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %cnt3 = layout.load %wc, @tb_walk::@nodes : !llvm.ptr -> i64
      %y1 = arith.cmpi eq, %rc2, %c0 : i64
      %y2 = arith.cmpi eq, %cnt3, %nodes1 : i64
      %ok20 = arith.andi %y1, %y2 : i1
      llvm.call @bpt_clear(%t3) : (!llvm.ptr) -> ()
      // Corrupt root A, a wrong vsize, a wrong tree tag: the load succeeds
      // and the first lookup fails; a non-empty tree refuses bpt_load.
      %bpA = llvm.getelementptr %imgA[300] : (!llvm.ptr) -> !llvm.ptr, i8
      %byA = llvm.load %bpA : !llvm.ptr -> i8
      %one8 = arith.constant 1 : i8
      %byAx = arith.xori %byA, %one8 : i8
      llvm.store %byAx, %bpA : i8, !llvm.ptr
      %dl4 = llvm.call @bpt_load(%t3, %rootA) : (!llvm.ptr, i64) -> i64
      %dg4 = llvm.call @bpt_get(%t3, %c0, %c0, %c0, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      llvm.store %byA, %bpA : i8, !llvm.ptr
      llvm.call @bpt_clear(%t3) : (!llvm.ptr) -> ()
      llvm.call @bpt_init(%t3, %c32, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %dl5 = llvm.call @bpt_load(%t3, %rootA) : (!llvm.ptr, i64) -> i64
      %dg5 = llvm.call @bpt_get(%t3, %c0, %c0, %c0, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      llvm.call @bpt_clear(%t3) : (!llvm.ptr) -> ()
      %tag2 = arith.addi %tbtag, %c1 : i64
      llvm.call @bpt_init(%t3, %vs, %ops, %dev, %tag2, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %dl6 = llvm.call @bpt_load(%t3, %rootA) : (!llvm.ptr, i64) -> i64
      %dg6 = llvm.call @bpt_get(%t3, %c0, %c0, %c0, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %rl2 = llvm.call @bpt_load(%t2, %rootB) : (!llvm.ptr, i64) -> i64
      %dl45 = arith.ori %dl4, %dl5 : i64
      %dl456 = arith.ori %dl45, %dl6 : i64
      %z0 = arith.cmpi eq, %dl456, %c0 : i64
      %z1 = arith.cmpi eq, %dg4, %ebadmsg : i64
      %z2a = arith.cmpi eq, %dg5, %ebadmsg : i64
      %z2b = arith.cmpi eq, %dg6, %ebadmsg : i64
      %z2 = arith.andi %z2a, %z2b : i1
      %z3 = arith.cmpi eq, %rl2, %einval : i64
      %z01 = arith.andi %z0, %z1 : i1
      %z12 = arith.andi %z01, %z2 : i1
      %ok21 = arith.andi %z12, %z3 : i1
      llvm.call @bpt_clear(%t1) : (!llvm.ptr) -> ()
      llvm.call @bpt_clear(%t2) : (!llvm.ptr) -> ()
      llvm.call @bpt_clear(%t3) : (!llvm.ptr) -> ()
      %errs = layout.load %dev, @tb_dev::@errors : !llvm.ptr -> i64
      %ok22 = arith.cmpi eq, %errs, %c0 : i64
      llvm.call @free(%state) : (!llvm.ptr) -> ()
      func.call @tb_dev_free(%dev) : (!llvm.ptr) -> ()
      %r1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
      %r2 = llvm.call @t_expect(%r1, %ok2, %c2) : (i64, i1, i64) -> i64
      %r3 = llvm.call @t_expect(%r2, %ok3, %c3) : (i64, i1, i64) -> i64
      %r4 = llvm.call @t_expect(%r3, %ok4, %c4) : (i64, i1, i64) -> i64
      %r5 = llvm.call @t_expect(%r4, %ok5, %c5) : (i64, i1, i64) -> i64
      %r6 = llvm.call @t_expect(%r5, %ok6, %c6) : (i64, i1, i64) -> i64
      %r7 = llvm.call @t_expect(%r6, %ok7, %c7) : (i64, i1, i64) -> i64
      %r8 = llvm.call @t_expect(%r7, %ok8, %c8) : (i64, i1, i64) -> i64
      %c9 = arith.constant 9 : i64
      %r9 = llvm.call @t_expect(%r8, %ok9, %c9) : (i64, i1, i64) -> i64
      %c10 = arith.constant 10 : i64
      %r10 = llvm.call @t_expect(%r9, %ok10, %c10) : (i64, i1, i64) -> i64
      %c11 = arith.constant 11 : i64
      %r11 = llvm.call @t_expect(%r10, %ok11, %c11) : (i64, i1, i64) -> i64
      %r12 = llvm.call @t_expect(%r11, %ok12, %c12) : (i64, i1, i64) -> i64
      %c13 = arith.constant 13 : i64
      %r13 = llvm.call @t_expect(%r12, %ok13, %c13) : (i64, i1, i64) -> i64
      %c14 = arith.constant 14 : i64
      %r14 = llvm.call @t_expect(%r13, %ok14, %c14) : (i64, i1, i64) -> i64
      %c15 = arith.constant 15 : i64
      %r15 = llvm.call @t_expect(%r14, %ok15, %c15) : (i64, i1, i64) -> i64
      %r16 = llvm.call @t_expect(%r15, %ok16, %c16) : (i64, i1, i64) -> i64
      %c17 = arith.constant 17 : i64
      %r17 = llvm.call @t_expect(%r16, %ok17, %c17) : (i64, i1, i64) -> i64
      %c18 = arith.constant 18 : i64
      %r18 = llvm.call @t_expect(%r17, %ok18, %c18) : (i64, i1, i64) -> i64
      %c19 = arith.constant 19 : i64
      %r19 = llvm.call @t_expect(%r18, %ok19, %c19) : (i64, i1, i64) -> i64
      %c20 = arith.constant 20 : i64
      %r20 = llvm.call @t_expect(%r19, %ok20, %c20) : (i64, i1, i64) -> i64
      %c21 = arith.constant 21 : i64
      %r21 = llvm.call @t_expect(%r20, %ok21, %c21) : (i64, i1, i64) -> i64
      %c22 = arith.constant 22 : i64
      %r22 = llvm.call @t_expect(%r21, %ok22, %c22) : (i64, i1, i64) -> i64
      scf.yield %r22 : i64
    }
    return %res : i64
  }

  func.func @test_bptree_delete_all() -> i64 attributes {test.pure} {
    %tbtag = arith.constant 23130 : i64
    %tbcap = arith.constant 4096 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %n = arith.constant 6000 : i64
    %half = arith.constant 3000 : i64
    %stride = arith.constant 1237 : i64
    %kc = arith.constant 4660 : i64
    %vs = arith.constant 64 : i64
    %max = arith.constant -1 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %val = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sc = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dev = func.call @tb_dev_new() : () -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %res = scf.if %nodev -> (i64) {
      %c100 = arith.constant 100 : i64
      scf.yield %c100 : i64
    } else {
      %ops = func.call @tb_ops(%dev) : (!llvm.ptr) -> !llvm.ptr
      llvm.call @bpt_init(%t, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      // Keys (0x1234, mix64(i), i): order decided by words 1 and 2.
      %e1 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %k1 = llvm.call @mix64(%i) : (i64) -> i64
        func.call @tb_fill(%val, %k1, %i, %c0, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %r = llvm.call @bpt_put(%t, %kc, %k1, %i, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %bad = arith.cmpi ne, %r, %c0 : i64
        %b = arith.extui %bad : i1 to i64
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %ok1 = arith.cmpi eq, %e1, %c0 : i64
      %height = func.call @tb_height(%t) : (!llvm.ptr) -> i64
      %ok2 = arith.cmpi uge, %height, %c3 : i64
      %root1 = llvm.call @bpt_flush(%t, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %ok3 = arith.cmpi sgt, %root1, %c0 : i64
      // Delete half in the order i = j * 1237 mod n.
      %e2 = scf.for %j = %c0 to %half step %c1 iter_args(%acc3 = %c0) -> (i64) : i64 {
        %jm = arith.muli %j, %stride : i64
        %i2 = arith.remui %jm, %n : i64
        %k1 = llvm.call @mix64(%i2) : (i64) -> i64
        %r = llvm.call @bpt_del(%t, %kc, %k1, %i2) : (!llvm.ptr, i64, i64, i64) -> i64
        %bad = arith.cmpi ne, %r, %c1 : i64
        %b = arith.extui %bad : i1 to i64
        %acc4 = arith.addi %acc3, %b : i64
        scf.yield %acc4 : i64
      }
      %rest = arith.subi %n, %half : i64
      %ok4 = arith.cmpi eq, %e2, %c0 : i64
      %root2 = llvm.call @bpt_flush(%t, %c2, %c2) : (!llvm.ptr, i64, i64) -> i64
      %d1 = func.call @tree_dirty(%t) : (!llvm.ptr) -> i1
      %g1 = arith.cmpi sgt, %root2, %c0 : i64
      %g2 = arith.xori %d1, %true : i1
      %ok5 = arith.andi %g1, %g2 : i1
      // Deleting absent keys shadows nothing.
      %rel0 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %e3 = scf.for %j3 = %c0 to %c64 step %c1 iter_args(%acc5 = %c0) -> (i64) : i64 {
        %jm = arith.muli %j3, %stride : i64
        %i3 = arith.remui %jm, %n : i64
        %k1 = llvm.call @mix64(%i3) : (i64) -> i64
        %r = llvm.call @bpt_del(%t, %kc, %k1, %i3) : (!llvm.ptr, i64, i64, i64) -> i64
        %bad = arith.cmpi ne, %r, %c0 : i64
        %b = arith.extui %bad : i1 to i64
        %acc6 = arith.addi %acc5, %b : i64
        scf.yield %acc6 : i64
      }
      %rel1 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %d2 = func.call @tree_dirty(%t) : (!llvm.ptr) -> i1
      %h1 = arith.cmpi eq, %e3, %c0 : i64
      %h2 = arith.cmpi eq, %rel1, %rel0 : i64
      %h3 = arith.xori %d2, %true : i1
      %h12 = arith.andi %h1, %h2 : i1
      %ok6 = arith.andi %h12, %h3 : i1
      // Ordered scan of the survivors.
      %scp = work.fn_addr @tb_scan_cb
      func.call @tb_sc_init(%sc, %null, %vs, %n, %c0, %kc, %kc) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %s1 = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %max, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %q1 = arith.cmpi eq, %s1, %c0 : i64
      %q2 = arith.cmpi eq, %sn, %rest : i64
      %q3 = arith.cmpi eq, %se, %c0 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %ok7 = arith.andi %q12, %q3 : i1
      // Gets: deleted keys absent, survivors intact.
      %e4 = scf.for %j4 = %c0 to %n step %c1 iter_args(%acc7 = %c0) -> (i64) : i64 {
        %jm = arith.muli %j4, %stride : i64
        %i4 = arith.remui %jm, %n : i64
        %k1 = llvm.call @mix64(%i4) : (i64) -> i64
        %r = llvm.call @bpt_get(%t, %kc, %k1, %i4, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %gone = arith.cmpi ult, %j4, %half : i64
        %exp = arith.select %gone, %c0, %c1 : i64
        %okr = arith.cmpi eq, %r, %exp : i64
        %v = scf.if %gone -> (i1) {
          scf.yield %true : i1
        } else {
          %vv = func.call @tb_vok(%val, %k1, %i4, %c0, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
          scf.yield %vv : i1
        }
        %g = arith.andi %okr, %v : i1
        %bad = arith.xori %g, %true : i1
        %b = arith.extui %bad : i1 to i64
        %acc8 = arith.addi %acc7, %b : i64
        scf.yield %acc8 : i64
      }
      %ok8 = arith.cmpi eq, %e4, %c0 : i64
      // Delete the rest.
      %e5 = scf.for %j5 = %half to %n step %c1 iter_args(%acc9 = %c0) -> (i64) : i64 {
        %jm = arith.muli %j5, %stride : i64
        %i5 = arith.remui %jm, %n : i64
        %k1 = llvm.call @mix64(%i5) : (i64) -> i64
        %r = llvm.call @bpt_del(%t, %kc, %k1, %i5) : (!llvm.ptr, i64, i64, i64) -> i64
        %bad = arith.cmpi ne, %r, %c1 : i64
        %b = arith.extui %bad : i1 to i64
        %acc10 = arith.addi %acc9, %b : i64
        scf.yield %acc10 : i64
      }
      %ok9 = arith.cmpi eq, %e5, %c0 : i64
      %rt = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
      %nodes = layout.load %t, @bpt_tree::@nodes : !llvm.ptr -> i64
      %res3 = layout.load %t, @bpt_tree::@resident : !llvm.ptr -> i64
      %d3 = func.call @tree_dirty(%t) : (!llvm.ptr) -> i1
      %u1 = llvm.icmp "eq" %rt, %null : !llvm.ptr
      %u2 = arith.cmpi eq, %nodes, %c0 : i64
      %u3 = arith.cmpi eq, %res3, %c0 : i64
      %u4 = arith.xori %d3, %true : i1
      %u12 = arith.andi %u1, %u2 : i1
      %u123 = arith.andi %u12, %u3 : i1
      %ok10 = arith.andi %u123, %u4 : i1
      %rf = llvm.call @bpt_flush(%t, %c3, %c3) : (!llvm.ptr, i64, i64) -> i64
      %ok11 = arith.cmpi eq, %rf, %c0 : i64
      // Every written node was released exactly once.
      %unrel = func.call @tb_unreleased(%dev) : (!llvm.ptr) -> i64
      %writes = layout.load %dev, @tb_dev::@writes : !llvm.ptr -> i64
      %rels = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %errs = layout.load %dev, @tb_dev::@errors : !llvm.ptr -> i64
      %w1 = arith.cmpi eq, %unrel, %c0 : i64
      %w2 = arith.cmpi eq, %writes, %rels : i64
      %w3 = arith.cmpi sgt, %writes, %c0 : i64
      %w4 = arith.cmpi eq, %errs, %c0 : i64
      %w12 = arith.andi %w1, %w2 : i1
      %w123 = arith.andi %w12, %w3 : i1
      %ok12 = arith.andi %w123, %w4 : i1
      func.call @tb_dev_free(%dev) : (!llvm.ptr) -> ()
      %r1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
      %r2 = llvm.call @t_expect(%r1, %ok2, %c2) : (i64, i1, i64) -> i64
      %r3 = llvm.call @t_expect(%r2, %ok3, %c3) : (i64, i1, i64) -> i64
      %r4 = llvm.call @t_expect(%r3, %ok4, %c4) : (i64, i1, i64) -> i64
      %r5 = llvm.call @t_expect(%r4, %ok5, %c5) : (i64, i1, i64) -> i64
      %r6 = llvm.call @t_expect(%r5, %ok6, %c6) : (i64, i1, i64) -> i64
      %r7 = llvm.call @t_expect(%r6, %ok7, %c7) : (i64, i1, i64) -> i64
      %r8 = llvm.call @t_expect(%r7, %ok8, %c8) : (i64, i1, i64) -> i64
      %r9 = llvm.call @t_expect(%r8, %ok9, %c9) : (i64, i1, i64) -> i64
      %r10 = llvm.call @t_expect(%r9, %ok10, %c10) : (i64, i1, i64) -> i64
      %r11 = llvm.call @t_expect(%r10, %ok11, %c11) : (i64, i1, i64) -> i64
      %r12 = llvm.call @t_expect(%r11, %ok12, %c12) : (i64, i1, i64) -> i64
      scf.yield %r12 : i64
    }
    return %res : i64
  }

  func.func @test_bptree_touch() -> i64 attributes {test.pure} {
    %tbtag = arith.constant 23130 : i64
    %tbcap = arith.constant 4096 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %n = arith.constant 8000 : i64
    %vs = arith.constant 48 : i64
    %max = arith.constant -1 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %val = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sc = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %wc = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dev = func.call @tb_dev_new() : () -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %res = scf.if %nodev -> (i64) {
      %c100 = arith.constant 100 : i64
      scf.yield %c100 : i64
    } else {
      %nb = arith.muli %n, %c8 : i64
      %state = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %ops = func.call @tb_ops(%dev) : (!llvm.ptr) -> !llvm.ptr
      %scp = work.fn_addr @tb_scan_cb
      %ncp = work.fn_addr @tb_node_cb
      llvm.call @bpt_init(%t, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %e1 = func.call @tb_fill_tree(%t, %state, %n, %c3, %vs, %val) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %rootA = llvm.call @bpt_flush(%t, %c1, %c10) : (!llvm.ptr, i64, i64) -> i64
      %height = func.call @tb_height(%t) : (!llvm.ptr) -> i64
      %a1 = arith.cmpi eq, %e1, %c0 : i64
      %a2 = arith.cmpi sgt, %rootA, %c0 : i64
      %a3 = arith.cmpi uge, %height, %c3 : i64
      %a12 = arith.andi %a1, %a2 : i1
      %ok1 = arith.andi %a12, %a3 : i1
      // Relocate slots 5..8 (the first leaves written).
      %lo = arith.shli %c5, %c12 : i64
      %hi = arith.shli %c9, %c12 : i64
      %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
      %expect = func.call @tb_expect_touch(%root, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
      %rel0 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %w0 = layout.load %dev, @tb_dev::@writes : !llvm.ptr -> i64
      %r = func.call @tb_touch_slots(%t, %c5, %c9) : (!llvm.ptr, i64, i64) -> i64
      %rel1 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %drel = arith.subi %rel1, %rel0 : i64
      %inr = func.call @tb_rel_count(%dev, %c5, %c9) : (!llvm.ptr, i64, i64) -> i64
      %sA = arith.shrui %rootA, %c12 : i64
      %fA = func.call @tb_flag(%dev, %sA) : (!llvm.ptr, i64) -> i64
      %fA2 = arith.andi %fA, %c2 : i64
      %d1 = func.call @tree_dirty(%t) : (!llvm.ptr) -> i1
      %b1 = arith.cmpi eq, %r, %expect : i64
      %b2 = arith.cmpi ugt, %r, %c4 : i64
      %b3 = arith.cmpi eq, %drel, %r : i64
      %b4 = arith.cmpi eq, %inr, %c4 : i64
      %b5 = arith.cmpi ne, %fA2, %c0 : i64
      %b12 = arith.andi %b1, %b2 : i1
      %b123 = arith.andi %b12, %b3 : i1
      %b1234 = arith.andi %b123, %b4 : i1
      %b12345 = arith.andi %b1234, %b5 : i1
      %ok2 = arith.andi %b12345, %d1 : i1
      %nodes = layout.load %t, @bpt_tree::@nodes : !llvm.ptr -> i64
      func.call @tb_wc_init(%wc, %lo, %hi) : (!llvm.ptr, i64, i64) -> ()
      %nw5 = llvm.call @bpt_nodes(%t, %ncp, %wc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %cl1 = layout.load %wc, @tb_walk::@nodes : !llvm.ptr -> i64
      %in1 = layout.load %wc, @tb_walk::@inrange : !llvm.ptr -> i64
      %nr = arith.subi %nodes, %r : i64
      %g1 = arith.cmpi eq, %cl1, %nr : i64
      %g2 = arith.cmpi eq, %in1, %c0 : i64
      %g3 = arith.cmpi eq, %nw5, %c0 : i64
      %g12 = arith.andi %g1, %g2 : i1
      %ok3 = arith.andi %g12, %g3 : i1
      // The next flush rewrites exactly the touched nodes elsewhere.
      %rootB = llvm.call @bpt_flush(%t, %c2, %c20) : (!llvm.ptr, i64, i64) -> i64
      %w1 = layout.load %dev, @tb_dev::@writes : !llvm.ptr -> i64
      %dw = arith.subi %w1, %w0 : i64
      %d2 = func.call @tree_dirty(%t) : (!llvm.ptr) -> i1
      %h1 = arith.cmpi sgt, %rootB, %c0 : i64
      %h2 = arith.cmpi ne, %rootB, %rootA : i64
      %h3 = arith.cmpi eq, %dw, %r : i64
      %h4 = arith.xori %d2, %true : i1
      %h12 = arith.andi %h1, %h2 : i1
      %h123 = arith.andi %h12, %h3 : i1
      %ok4 = arith.andi %h123, %h4 : i1
      func.call @tb_wc_init(%wc, %lo, %hi) : (!llvm.ptr, i64, i64) -> ()
      %nw6 = llvm.call @bpt_nodes(%t, %ncp, %wc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %cl2 = layout.load %wc, @tb_walk::@nodes : !llvm.ptr -> i64
      %in2 = layout.load %wc, @tb_walk::@inrange : !llvm.ptr -> i64
      %i1 = arith.cmpi eq, %cl2, %nodes : i64
      %i2 = arith.cmpi eq, %in2, %c0 : i64
      %i3 = arith.cmpi eq, %nw6, %c0 : i64
      %i12 = arith.andi %i1, %i2 : i1
      %ok5 = arith.andi %i12, %i3 : i1
      // Content unchanged: RAM tree, new root and old root loaded back.
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c3, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %s1 = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %max, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn1 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se1 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c3, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %tlsz = layout.size @bpt_tree
    %tl = llvm.alloca %tlsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      llvm.call @bpt_init(%tl, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %lb = llvm.call @bpt_load(%tl, %rootB) : (!llvm.ptr, i64) -> i64
      %s2s = llvm.call @bpt_scan(%tl, %c0, %c0, %c0, %max, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @bpt_clear(%tl) : (!llvm.ptr) -> ()
      %s2 = arith.ori %lb, %s2s : i64
      %sn2 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se2 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c3, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %la = llvm.call @bpt_load(%tl, %rootA) : (!llvm.ptr, i64) -> i64
      %s3s = llvm.call @bpt_scan(%tl, %c0, %c0, %c0, %max, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @bpt_clear(%tl) : (!llvm.ptr) -> ()
      %s3 = arith.ori %la, %s3s : i64
      %sn3 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se3 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %j1 = arith.cmpi eq, %s1, %c0 : i64
      %j2 = arith.cmpi eq, %sn1, %n : i64
      %j3 = arith.cmpi eq, %se1, %c0 : i64
      %j4 = arith.cmpi eq, %s2, %c0 : i64
      %j5 = arith.cmpi eq, %sn2, %n : i64
      %j6 = arith.cmpi eq, %se2, %c0 : i64
      %j7 = arith.cmpi eq, %s3, %c0 : i64
      %j8 = arith.cmpi eq, %sn3, %n : i64
      %j9 = arith.cmpi eq, %se3, %c0 : i64
      %j12 = arith.andi %j1, %j2 : i1
      %j123 = arith.andi %j12, %j3 : i1
      %ok6 = arith.andi %j123, %j4 : i1
      %j56 = arith.andi %j5, %j6 : i1
      %j567 = arith.andi %j56, %j7 : i1
      %j5678 = arith.andi %j567, %j8 : i1
      %ok7 = arith.andi %j5678, %j9 : i1
      // Nothing left in the range.
      %r2 = func.call @tb_touch_slots(%t, %c5, %c9) : (!llvm.ptr, i64, i64) -> i64
      %rel2 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %d3 = func.call @tree_dirty(%t) : (!llvm.ptr) -> i1
      %k1 = arith.cmpi eq, %r2, %c0 : i64
      %k2 = arith.cmpi eq, %rel2, %rel1 : i64
      %k3 = arith.xori %d3, %true : i1
      %k12 = arith.andi %k1, %k2 : i1
      %ok8 = arith.andi %k12, %k3 : i1
      // Point lookups after relocation.
      %e2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %k0 = llvm.call @mix64(%i) : (i64) -> i64
        %rg = llvm.call @bpt_get(%t, %k0, %i, %c3, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %f = arith.cmpi eq, %rg, %c1 : i64
        %v = func.call @tb_vok(%val, %k0, %i, %c0, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %g = arith.andi %f, %v : i1
        %bad = arith.xori %g, %true : i1
        %b = arith.extui %bad : i1 to i64
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %ok9 = arith.cmpi eq, %e2, %c0 : i64
      %errs = layout.load %dev, @tb_dev::@errors : !llvm.ptr -> i64
      %ok10 = arith.cmpi eq, %errs, %c0 : i64
      llvm.call @bpt_clear(%t) : (!llvm.ptr) -> ()
      llvm.call @free(%state) : (!llvm.ptr) -> ()
      func.call @tb_dev_free(%dev) : (!llvm.ptr) -> ()
      %r1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
      %rr2 = llvm.call @t_expect(%r1, %ok2, %c2) : (i64, i1, i64) -> i64
      %r3 = llvm.call @t_expect(%rr2, %ok3, %c3) : (i64, i1, i64) -> i64
      %r4 = llvm.call @t_expect(%r3, %ok4, %c4) : (i64, i1, i64) -> i64
      %r5 = llvm.call @t_expect(%r4, %ok5, %c5) : (i64, i1, i64) -> i64
      %r6 = llvm.call @t_expect(%r5, %ok6, %c6) : (i64, i1, i64) -> i64
      %r7 = llvm.call @t_expect(%r6, %ok7, %c7) : (i64, i1, i64) -> i64
      %r8 = llvm.call @t_expect(%r7, %ok8, %c8) : (i64, i1, i64) -> i64
      %r9 = llvm.call @t_expect(%r8, %ok9, %c9) : (i64, i1, i64) -> i64
      %r10 = llvm.call @t_expect(%r9, %ok10, %c10) : (i64, i1, i64) -> i64
      scf.yield %r10 : i64
    }
    return %res : i64
  }

  func.func @test_bptree_lazy() -> i64 {
    %tbtag = arith.constant 23130 : i64
    %tbcap = arith.constant 4096 : i64
    %cap = arith.constant 8 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %n = arith.constant 20000 : i64
    %vs = arith.constant 32 : i64
    %max = arith.constant -1 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t1 = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t2 = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t3 = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %val = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sc = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dev = func.call @tb_dev_new() : () -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %res = scf.if %nodev -> (i64) {
      %c100 = arith.constant 100 : i64
      scf.yield %c100 : i64
    } else {
      %nb = arith.muli %n, %c8 : i64
      %state = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %ops = func.call @tb_ops(%dev) : (!llvm.ptr) -> !llvm.ptr
      %scp = work.fn_addr @tb_scan_cb
      llvm.call @bpt_init(%t1, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %e1 = func.call @tb_fill_tree(%t1, %state, %n, %c0, %vs, %val) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %rootA = llvm.call @bpt_flush(%t1, %c1, %c10) : (!llvm.ptr, i64, i64) -> i64
      %nodes1 = layout.load %t1, @bpt_tree::@nodes : !llvm.ptr -> i64
      %a1 = arith.cmpi eq, %e1, %c0 : i64
      %a2 = arith.cmpi sgt, %rootA, %c0 : i64
      %cap4 = arith.muli %cap, %c4 : i64
      %a3 = arith.cmpi ugt, %nodes1, %cap4 : i64
      %a12 = arith.andi %a1, %a2 : i1
      %ok1 = arith.andi %a12, %a3 : i1
      // Root A in a tree capped at 8 images: every lookup right, the
      // resident count back under the cap after each one, and evicted
      // images read again.
      llvm.call @bpt_init(%t2, %vs, %ops, %dev, %tbtag, %cap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %l = llvm.call @bpt_load(%t2, %rootA) : (!llvm.ptr, i64) -> i64
      %rd0 = layout.load %dev, @tb_dev::@reads : !llvm.ptr -> i64
      %ev0 = llvm.call @cache_stat(%c8) : (i64) -> i64
      %g:2 = scf.for %i = %c0 to %n step %c1 iter_args(%bad = %c0, %mx = %c0) -> (i64, i64) : i64 {
        %k0 = llvm.call @mix64(%i) : (i64) -> i64
        %r = llvm.call @bpt_get(%t2, %k0, %i, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %f = arith.cmpi eq, %r, %c1 : i64
        %v = func.call @tb_vok(%val, %k0, %i, %c0, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %fv = arith.andi %f, %v : i1
        %wrong = arith.xori %fv, %true : i1
        %b = arith.extui %wrong : i1 to i64
        %bad2 = arith.addi %bad, %b : i64
        %rs = layout.load %t2, @bpt_tree::@resident : !llvm.ptr -> i64
        %mx2 = arith.maxui %mx, %rs : i64
        scf.yield %bad2, %mx2 : i64, i64
      }
      %rd1 = layout.load %dev, @tb_dev::@reads : !llvm.ptr -> i64
      %ev1 = llvm.call @cache_stat(%c8) : (i64) -> i64
      %b1 = arith.cmpi eq, %l, %c0 : i64
      %b2 = arith.cmpi eq, %g#0, %c0 : i64
      %b3 = arith.cmpi ule, %g#1, %cap : i64
      %b4 = arith.cmpi ugt, %g#1, %c0 : i64
      %b12 = arith.andi %b1, %b2 : i1
      %b123 = arith.andi %b12, %b3 : i1
      %ok2 = arith.andi %b123, %b4 : i1
      %drd = arith.subi %rd1, %rd0 : i64
      %c1a = arith.cmpi ugt, %drd, %nodes1 : i64
      %c1b = arith.cmpi ugt, %ev1, %ev0 : i64
      %ok3 = arith.andi %c1a, %c1b : i1
      // A full scan sees every entry and leaves the residency as it was.
      %resb = layout.load %t2, @bpt_tree::@resident : !llvm.ptr -> i64
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c0, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %s1 = llvm.call @bpt_scan(%t2, %c0, %c0, %c0, %max, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn1 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se1 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %resa = layout.load %t2, @bpt_tree::@resident : !llvm.ptr -> i64
      %d1 = arith.cmpi eq, %s1, %c0 : i64
      %d2 = arith.cmpi eq, %sn1, %n : i64
      %d3 = arith.cmpi eq, %se1, %c0 : i64
      %d4 = arith.cmpi eq, %resa, %resb : i64
      %d12 = arith.andi %d1, %d2 : i1
      %d123 = arith.andi %d12, %d3 : i1
      %ok4 = arith.andi %d123, %d4 : i1
      // Updates in the capped tree: every 7th key replaced (tag 1), every
      // 11th deleted.  Dirty nodes are never evicted; after the flush the
      // cap holds again.
      %e2 = scf.for %i = %c0 to %n step %c7 iter_args(%acc = %c0) -> (i64) : i64 {
        %k0 = llvm.call @mix64(%i) : (i64) -> i64
        func.call @tb_fill(%val, %k0, %i, %c1, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %r = llvm.call @bpt_put(%t2, %k0, %i, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %sp = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %c2, %sp : i64, !llvm.ptr
        %bad = arith.cmpi ne, %r, %c1 : i64
        %b = arith.extui %bad : i1 to i64
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %e3 = scf.for %i = %c0 to %n step %c11 iter_args(%acc = %c0) -> (i64) : i64 {
        %k0 = llvm.call @mix64(%i) : (i64) -> i64
        %r = llvm.call @bpt_del(%t2, %k0, %i, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        %sp = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %c0, %sp : i64, !llvm.ptr
        %bad = arith.cmpi ne, %r, %c1 : i64
        %b = arith.extui %bad : i1 to i64
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %dirty = func.call @tree_dirty(%t2) : (!llvm.ptr) -> i1
      %resd = layout.load %t2, @bpt_tree::@resident : !llvm.ptr -> i64
      %rootB = llvm.call @bpt_flush(%t2, %c2, %c20) : (!llvm.ptr, i64, i64) -> i64
      %resf = layout.load %t2, @bpt_tree::@resident : !llvm.ptr -> i64
      %f1 = arith.cmpi eq, %e2, %c0 : i64
      %f2 = arith.cmpi eq, %e3, %c0 : i64
      %f3 = arith.cmpi ugt, %resd, %cap : i64
      %f4 = arith.cmpi sgt, %rootB, %c0 : i64
      %f5 = arith.cmpi ule, %resf, %cap : i64
      %f12 = arith.andi %f1, %f2 : i1
      %f123 = arith.andi %f12, %dirty : i1
      %f1234 = arith.andi %f123, %f3 : i1
      %f12345 = arith.andi %f1234, %f4 : i1
      %ok5 = arith.andi %f12345, %f5 : i1
      // Root B loaded into an uncapped tree matches the model.
      llvm.call @bpt_init(%t3, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %lb = llvm.call @bpt_load(%t3, %rootB) : (!llvm.ptr, i64) -> i64
      func.call @tb_sc_init(%sc, %state, %vs, %n, %c0, %c0, %max) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %s3 = llvm.call @bpt_scan(%t3, %c0, %c0, %c0, %max, %max, %max, %scp, %sc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn3 = layout.load %sc, @tb_scan::@count : !llvm.ptr -> i64
      %se3 = layout.load %sc, @tb_scan::@errors : !llvm.ptr -> i64
      %live = func.call @tb_live_in(%state, %n, %c0, %max) : (!llvm.ptr, i64, i64, i64) -> i64
      %h1 = arith.cmpi eq, %lb, %c0 : i64
      %h2 = arith.cmpi eq, %s3, %c0 : i64
      %h3 = arith.cmpi eq, %sn3, %live : i64
      %h4 = arith.cmpi eq, %se3, %c0 : i64
      %h12 = arith.andi %h1, %h2 : i1
      %h123 = arith.andi %h12, %h3 : i1
      %ok6 = arith.andi %h123, %h4 : i1
      // Clearing frees every handle and image.
      llvm.call @bpt_clear(%t2) : (!llvm.ptr) -> ()
      %n2 = layout.load %t2, @bpt_tree::@nodes : !llvm.ptr -> i64
      %r2 = layout.load %t2, @bpt_tree::@resident : !llvm.ptr -> i64
      %i1 = arith.cmpi eq, %n2, %c0 : i64
      %i2 = arith.cmpi eq, %r2, %c0 : i64
      %ok7 = arith.andi %i1, %i2 : i1
      llvm.call @bpt_clear(%t1) : (!llvm.ptr) -> ()
      llvm.call @bpt_clear(%t3) : (!llvm.ptr) -> ()
      %errs = layout.load %dev, @tb_dev::@errors : !llvm.ptr -> i64
      %ok8 = arith.cmpi eq, %errs, %c0 : i64
      llvm.call @free(%state) : (!llvm.ptr) -> ()
      func.call @tb_dev_free(%dev) : (!llvm.ptr) -> ()
      %x1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
      %x2 = llvm.call @t_expect(%x1, %ok2, %c2) : (i64, i1, i64) -> i64
      %x3 = llvm.call @t_expect(%x2, %ok3, %c3) : (i64, i1, i64) -> i64
      %x4 = llvm.call @t_expect(%x3, %ok4, %c4) : (i64, i1, i64) -> i64
      %x5 = llvm.call @t_expect(%x4, %ok5, %c5) : (i64, i1, i64) -> i64
      %x6 = llvm.call @t_expect(%x5, %ok6, %c6) : (i64, i1, i64) -> i64
      %x7 = llvm.call @t_expect(%x6, %ok7, %c7) : (i64, i1, i64) -> i64
      %x8 = llvm.call @t_expect(%x7, %ok8, %c8) : (i64, i1, i64) -> i64
      scf.yield %x8 : i64
    }
    return %res : i64
  }

  // Scan check: cx {count, last k1 + 1, ordered}.
  func.func private @tb_order_cb(%c: !llvm.ptr, %kp: !llvm.ptr, %vp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.load %c : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %c : i64, !llvm.ptr
    %lp = llvm.getelementptr %c[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %last = llvm.load %lp : !llvm.ptr -> i64
    %k1p = llvm.getelementptr %kp[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %k1 = llvm.load %k1p : !llvm.ptr -> i64
    %k11 = arith.addi %k1, %c1 : i64
    llvm.store %k11, %lp : i64, !llvm.ptr
    %ok = arith.cmpi uge, %k1, %last : i64
    scf.if %ok {
    } else {
      %op = llvm.getelementptr %c[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c0, %op : i64, !llvm.ptr
    }
    return %c0 : i64
  }
  func.func @test_bptree_batch() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,store,viommu", test.pure} {
    %tbtag = arith.constant 23131 : i64
    %tbcap = arith.constant 4096 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c56 = arith.constant 56 : i64
    %vs = arith.constant 32 : i64
    %nold = arith.constant 3000 : i64
    %nb = arith.constant 6000 : i64
    %all = arith.constant 12000 : i64
    %max = arith.constant -1 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %val = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cx = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dev = func.call @tb_dev_new() : () -> !llvm.ptr
    %rb = arith.muli %nb, %c56 : i64
    %recs = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %recs, %null : !llvm.ptr
    %nomem = arith.ori %n1, %n2 : i1
    %res = scf.if %nomem -> (i64) {
      %c100 = arith.constant 100 : i64
      scf.yield %c100 : i64
    } else {
      %ops = func.call @tb_ops(%dev) : (!llvm.ptr) -> !llvm.ptr
      llvm.call @bpt_init(%t, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %e0 = scf.for %i = %c0 to %nb step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %k = arith.muli %i, %c2 : i64
        func.call @tb_fill(%val, %c7, %k, %c1, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %p = llvm.call @bpt_put(%t, %c7, %k, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %e2 = arith.ori %e, %p : i64
        scf.yield %e2 : i64
      }
      %a0 = llvm.call @t_expect(%c0, %true, %c1) : (i64, i1, i64) -> i64
      %okp = arith.cmpi eq, %e0, %c0 : i64
      %a1 = llvm.call @t_expect(%a0, %okp, %c2) : (i64, i1, i64) -> i64
      scf.for %i = %c0 to %nb step %c1 : i64 {
        %o = arith.muli %i, %c56 : i64
        %rp = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %c7, %rp : i64, !llvm.ptr
        %r1 = llvm.getelementptr %rp[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %i, %r1 : i64, !llvm.ptr
        %r2 = llvm.getelementptr %rp[2] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %c0, %r2 : i64, !llvm.ptr
        %rv = llvm.getelementptr %rp[24] : (!llvm.ptr) -> !llvm.ptr, i8
        func.call @tb_fill(%rv, %c7, %i, %c5, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
      // Unsorted (records 1 and 0 swapped through a reversed view): -22.
      %r1p = llvm.getelementptr %recs[%c56] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k1p = llvm.getelementptr %r1p[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c0, %k1p : i64, !llvm.ptr
      %bad = llvm.call @bpt_put_batch(%t, %recs, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.store %c1, %k1p : i64, !llvm.ptr
      %einval = arith.constant -22 : i64
      %q1 = arith.cmpi eq, %bad, %einval : i64
      %a2 = llvm.call @t_expect(%a1, %q1, %c3) : (i64, i1, i64) -> i64
      %pre = llvm.call @bpt_bulk_prep(%t, %recs, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ins = llvm.call @bpt_bulk_put(%t, %recs, %nb, %pre) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %q2 = arith.cmpi eq, %ins, %nold : i64
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %q2, %c4) : (i64, i1, i64) -> i64
      %good = scf.for %k = %c0 to %all step %c1 iter_args(%ok = %true) -> (i1) : i64 {
        %lt = arith.cmpi ult, %k, %nb : i64
        %odd0 = arith.andi %k, %c1 : i64
        %odd = arith.cmpi ne, %odd0, %c0 : i64
        %present = arith.ori %lt, %odd : i1
        %even = arith.xori %odd, %true : i1
        %exists = arith.ori %lt, %even : i1
        %g = llvm.call @bpt_get(%t, %c7, %k, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %tag = arith.select %lt, %c5, %c1 : i64
        %vok = func.call @tb_vok(%val, %c7, %k, %tag, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %found = arith.cmpi eq, %g, %c1 : i64
        %miss = arith.cmpi eq, %g, %c0 : i64
        %okp1 = arith.andi %found, %vok : i1
        %r = arith.select %exists, %okp1, %miss : i1
        %ok2 = arith.andi %ok, %r : i1
        scf.yield %ok2 : i1
      }
      %c6 = arith.constant 6 : i64
      %a4 = llvm.call @t_expect(%a3, %good, %c6) : (i64, i1, i64) -> i64
      llvm.store %c0, %cx : i64, !llvm.ptr
      %lp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c0, %lp : i64, !llvm.ptr
      %op = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c1, %op : i64, !llvm.ptr
      %fp = work.fn_addr @tb_order_cb
      %sr = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %max, %max, %max, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %cnt = llvm.load %cx : !llvm.ptr -> i64
      %ord = llvm.load %op : !llvm.ptr -> i64
      %n9000 = arith.constant 9000 : i64
      %s1 = arith.cmpi eq, %cnt, %n9000 : i64
      %s2 = arith.cmpi eq, %ord, %c1 : i64
      %s3 = arith.cmpi eq, %sr, %c0 : i64
      %s12 = arith.andi %s1, %s2 : i1
      %sok = arith.andi %s12, %s3 : i1
      %a5 = llvm.call @t_expect(%a4, %sok, %c7) : (i64, i1, i64) -> i64
      %fl = llvm.call @bpt_flush(%t, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %flok = arith.cmpi sgt, %fl, %c0 : i64
      %a6 = llvm.call @t_expect(%a5, %flok, %c8) : (i64, i1, i64) -> i64
      llvm.call @bpt_clear(%t) : (!llvm.ptr) -> ()
      func.call @tb_dev_free(%dev) : (!llvm.ptr) -> ()
      scf.yield %a6 : i64
    }
    %hr = llvm.icmp "ne" %recs, %null : !llvm.ptr
    scf.if %hr {
      llvm.call @free(%recs) : (!llvm.ptr) -> ()
    }
    return %res : i64
  }

  // ---- byte keys -------------------------------------------------------------

  // Byte j of the pseudo-random string of key i: big-endian byte j mod 8
  // of mix64(64 i + j / 8 + 12345).
  func.func private @vk_rnd(%i: i64, %j: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %seed = arith.constant 12345 : i64
    %w = arith.shrui %j, %c3 : i64
    %b = arith.muli %i, %c64 : i64
    %s = arith.addi %b, %w : i64
    %s2 = arith.addi %s, %seed : i64
    %x = llvm.call @mix64(%s2) : (i64) -> i64
    %jb = arith.andi %j, %c7 : i64
    %sh0 = arith.muli %jb, %c8 : i64
    %sh = arith.subi %c56, %sh0 : i64
    %y = arith.shrui %x, %sh : i64
    %r = arith.andi %y, %c255 : i64
    return %r : i64
  }

  // Key i of test_bptree_vkeys into buf (see the header); its length.
  func.func private @vk_key(%i: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c37 = arith.constant 37 : i64
    %c40 = arith.constant 40 : i64
    %c60 = arith.constant 60 : i64
    %c91 = arith.constant 91 : i64
    %c100 = arith.constant 100 : i64
    %c153 = arith.constant 153 : i64
    %c198 = arith.constant 198 : i64
    %c200 = arith.constant 200 : i64
    %c255 = arith.constant 255 : i64
    %short = arith.cmpi ult, %i, %c8 : i64
    %r = scf.if %short -> (i64) {
      %tab = llvm.mlir.addressof @vk_short : !llvm.ptr
      %two = arith.cmpi uge, %i, %c4 : i64
      %l = arith.select %two, %c2, %c1 : i64
      %i4 = arith.subi %i, %c4 : i64
      %o2 = arith.muli %i4, %c2 : i64
      %o2b = arith.addi %o2, %c4 : i64
      %off = arith.select %two, %o2b, %i : i64
      %src = llvm.getelementptr %tab[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%buf, %src, %l) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %l : i64
    } else {
      %m = llvm.call @mix64(%i) : (i64) -> i64
      %f = arith.andi %i, %c3 : i64
      %m198 = arith.remui %m, %c198 : i64
      %l0 = arith.addi %m198, %c3 : i64
      %m8 = arith.remui %m, %c8 : i64
      %l1 = arith.addi %m8, %c153 : i64
      %ms20 = arith.shrui %m, %c20 : i64
      %k0 = arith.remui %ms20, %c100 : i64
      %k = arith.addi %k0, %c60 : i64
      %ms40 = arith.shrui %m, %c40 : i64
      %e30 = arith.remui %ms40, %c30 : i64
      %l3a = arith.addi %k, %c3 : i64
      %l3b = arith.addi %l3a, %e30 : i64
      %l3 = arith.minui %l3b, %c200 : i64
      %is1 = arith.cmpi eq, %f, %c1 : i64
      %is2 = arith.cmpi eq, %f, %c2 : i64
      %is3 = arith.cmpi eq, %f, %c3 : i64
      %la = arith.select %is1, %l1, %l0 : i64
      %len = arith.select %is3, %l3, %la : i64
      %body = arith.subi %len, %c3 : i64
      scf.for %j = %c0 to %body step %c1 : i64 {
        %ja = arith.muli %j, %c37 : i64
        %ja2 = arith.addi %ja, %c11 : i64
        %a = arith.andi %ja2, %c255 : i64
        %jbm = arith.muli %j, %c91 : i64
        %jb2 = arith.addi %jbm, %c200 : i64
        %b = arith.andi %jb2, %c255 : i64
        %rj = func.call @vk_rnd(%i, %j) : (i64, i64) -> i64
        %jk = arith.subi %j, %k : i64
        %rk = func.call @vk_rnd(%i, %jk) : (i64, i64) -> i64
        %inb = arith.cmpi ult, %j, %k : i64
        %v3 = arith.select %inb, %b, %rk : i64
        %v2 = arith.select %is2, %rj, %v3 : i64
        %v1 = arith.select %is1, %b, %v2 : i64
        %is0 = arith.cmpi eq, %f, %c0 : i64
        %v = arith.select %is0, %a, %v1 : i64
        %v8 = arith.trunci %v : i64 to i8
        %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v8, %p : i8, !llvm.ptr
      }
      %t0 = arith.shrui %i, %c16 : i64
      %t1 = arith.shrui %i, %c8 : i64
      %t08 = arith.trunci %t0 : i64 to i8
      %t18 = arith.trunci %t1 : i64 to i8
      %t28 = arith.trunci %i : i64 to i8
      %p0 = llvm.getelementptr %buf[%body] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %t08, %p0 : i8, !llvm.ptr
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %t18, %p1 : i8, !llvm.ptr
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %t28, %p2 : i8, !llvm.ptr
      scf.yield %len : i64
    }
    return %r : i64
  }

  // Value of key i in version tag: {i, mix64(4 i + tag)}.
  func.func private @vk_val(%buf: !llvm.ptr, %i: i64, %tag: i64) {
    %c4 = arith.constant 4 : i64
    llvm.store %i, %buf : i64, !llvm.ptr
    %x = arith.muli %i, %c4 : i64
    %x2 = arith.addi %x, %tag : i64
    %w = llvm.call @mix64(%x2) : (i64) -> i64
    %p = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w, %p : i64, !llvm.ptr
    return
  }

  func.func private @vk_vok(%buf: !llvm.ptr, %i: i64, %tag: i64) -> i1 {
    %c4 = arith.constant 4 : i64
    %v0 = llvm.load %buf : !llvm.ptr -> i64
    %p = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %v1 = llvm.load %p : !llvm.ptr -> i64
    %x = arith.muli %i, %c4 : i64
    %x2 = arith.addi %x, %tag : i64
    %w = llvm.call @mix64(%x2) : (i64) -> i64
    %e0 = arith.cmpi eq, %v0, %i : i64
    %e1 = arith.cmpi eq, %v1, %w : i64
    %r = arith.andi %e0, %e1 : i1
    return %r : i1
  }

  // Byte strings in unsigned lexicographic order: -1, 0 or 1.
  func.func private @vk_cmp(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i64 {
    %m1 = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i32
    %m = arith.minui %al, %bl : i64
    %c = llvm.call @memcmp(%a, %b, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %clt = arith.cmpi slt, %c, %z : i32
    %cgt = arith.cmpi sgt, %c, %z : i32
    %lt = arith.cmpi ult, %al, %bl : i64
    %gt = arith.cmpi ugt, %al, %bl : i64
    %g = arith.select %gt, %c1, %c0 : i64
    %l = arith.select %lt, %m1, %g : i64
    %g2 = arith.select %cgt, %c1, %l : i64
    %r = arith.select %clt, %m1, %g2 : i64
    return %r : i64
  }

  // Model key i: its bytes.
  func.func private @vk_at(%keys: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c256 = arith.constant 256 : i64
    %o = arith.muli %i, %c256 : i64
    %p = llvm.getelementptr %keys[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @vk_len(%klens: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %klens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %l = llvm.load %p : !llvm.ptr -> i64
    return %l : i64
  }

  // Live model keys k with lo <= k <= hi (hi null: no upper bound).
  func.func private @vk_live_in(%keys: !llvm.ptr, %klens: !llvm.ptr, %state: !llvm.ptr, %n: i64, %lo: !llvm.ptr, %lol: i64, %hi: !llvm.ptr, %hil: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %nohi = llvm.icmp "eq" %hi, %null : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %sp = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %sp : !llvm.ptr -> i64
      %live = arith.cmpi ne, %s, %c0 : i64
      %in = scf.if %live -> (i1) {
        %kp = func.call @vk_at(%keys, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %kl = func.call @vk_len(%klens, %i) : (!llvm.ptr, i64) -> i64
        %c = func.call @vk_cmp(%kp, %kl, %lo, %lol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ge = arith.cmpi sge, %c, %c0 : i64
        %le = scf.if %nohi -> (i1) {
          scf.yield %true : i1
        } else {
          %c2 = func.call @vk_cmp(%kp, %kl, %hi, %hil) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %x = arith.cmpi sle, %c2, %c0 : i64
          scf.yield %x : i1
        }
        %both = arith.andi %ge, %le : i1
        scf.yield %both : i1
      } else {
        scf.yield %false : i1
      }
      %one = arith.extui %in : i1 to i64
      %acc2 = arith.addi %acc, %one : i64
      scf.yield %acc2 : i64
    }
    return %r : i64
  }

  func.func private @vk_sc_init(%c: !llvm.ptr, %keys: !llvm.ptr, %klens: !llvm.ptr, %state: !llvm.ptr, %n: i64, %prev: !llvm.ptr, %lo: !llvm.ptr, %lol: i64, %hi: !llvm.ptr, %hil: i64) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    layout.store %keys, %c, @tb_vscan::@keys : !llvm.ptr, !llvm.ptr
    layout.store %klens, %c, @tb_vscan::@klens : !llvm.ptr, !llvm.ptr
    layout.store %state, %c, @tb_vscan::@state : !llvm.ptr, !llvm.ptr
    layout.store %n, %c, @tb_vscan::@n : i64, !llvm.ptr
    layout.store %c0, %c, @tb_vscan::@count : i64, !llvm.ptr
    layout.store %c0, %c, @tb_vscan::@errors : i64, !llvm.ptr
    layout.store %prev, %c, @tb_vscan::@prev : !llvm.ptr, !llvm.ptr
    layout.store %m1, %c, @tb_vscan::@prevlen : i64, !llvm.ptr
    layout.store %lo, %c, @tb_vscan::@lo : !llvm.ptr, !llvm.ptr
    layout.store %lol, %c, @tb_vscan::@lolen : i64, !llvm.ptr
    layout.store %hi, %c, @tb_vscan::@hi : !llvm.ptr, !llvm.ptr
    layout.store %hil, %c, @tb_vscan::@hilen : i64, !llvm.ptr
    return
  }

  // bpt_vscan checker: the value names the model key (word 0) and its
  // version, the key equals that live model key, keys strictly ascend and
  // lie in [lo, hi].
  func.func private @vk_scan_cb(%c: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %vp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %cnt0 = layout.load %c, @tb_vscan::@count : !llvm.ptr -> i64
    %cnt = arith.addi %cnt0, %c1 : i64
    layout.store %cnt, %c, @tb_vscan::@count : i64, !llvm.ptr
    %idx = llvm.load %vp : !llvm.ptr -> i64
    %n = layout.load %c, @tb_vscan::@n : !llvm.ptr -> i64
    %inr = arith.cmpi ult, %idx, %n : i64
    %eok = scf.if %inr -> (i1) {
      %state = layout.load %c, @tb_vscan::@state : !llvm.ptr -> !llvm.ptr
      %keys = layout.load %c, @tb_vscan::@keys : !llvm.ptr -> !llvm.ptr
      %klens = layout.load %c, @tb_vscan::@klens : !llvm.ptr -> !llvm.ptr
      %sp = llvm.getelementptr %state[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %sp : !llvm.ptr -> i64
      %live = arith.cmpi ne, %s, %c0 : i64
      %tag = arith.subi %s, %c1 : i64
      %vok = func.call @vk_vok(%vp, %idx, %tag) : (!llvm.ptr, i64, i64) -> i1
      %el = func.call @vk_len(%klens, %idx) : (!llvm.ptr, i64) -> i64
      %samel = arith.cmpi eq, %el, %kl : i64
      %eq = scf.if %samel -> (i1) {
        %kb = func.call @vk_at(%keys, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
        %mc = llvm.call @memcmp(%kp, %kb, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %e = arith.cmpi eq, %mc, %z : i32
        scf.yield %e : i1
      } else {
        scf.yield %false : i1
      }
      %a1 = arith.andi %live, %vok : i1
      %a2 = arith.andi %a1, %eq : i1
      scf.yield %a2 : i1
    } else {
      scf.yield %false : i1
    }
    %prev = layout.load %c, @tb_vscan::@prev : !llvm.ptr -> !llvm.ptr
    %pl = layout.load %c, @tb_vscan::@prevlen : !llvm.ptr -> i64
    %first = arith.cmpi slt, %pl, %c0 : i64
    %asc = scf.if %first -> (i1) {
      scf.yield %true : i1
    } else {
      %cp = func.call @vk_cmp(%prev, %pl, %kp, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %lt = arith.cmpi slt, %cp, %c0 : i64
      scf.yield %lt : i1
    }
    %lo = layout.load %c, @tb_vscan::@lo : !llvm.ptr -> !llvm.ptr
    %lol = layout.load %c, @tb_vscan::@lolen : !llvm.ptr -> i64
    %cl = func.call @vk_cmp(%kp, %kl, %lo, %lol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ge = arith.cmpi sge, %cl, %c0 : i64
    %hi = layout.load %c, @tb_vscan::@hi : !llvm.ptr -> !llvm.ptr
    %hil = layout.load %c, @tb_vscan::@hilen : !llvm.ptr -> i64
    %nohi = llvm.icmp "eq" %hi, %null : !llvm.ptr
    %le = scf.if %nohi -> (i1) {
      scf.yield %true : i1
    } else {
      %ch = func.call @vk_cmp(%kp, %kl, %hi, %hil) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %x = arith.cmpi sle, %ch, %c0 : i64
      scf.yield %x : i1
    }
    %o1 = arith.andi %eok, %asc : i1
    %o2 = arith.andi %o1, %ge : i1
    %ok = arith.andi %o2, %le : i1
    %bad = arith.xori %ok, %true : i1
    scf.if %bad {
      %e0 = layout.load %c, @tb_vscan::@errors : !llvm.ptr -> i64
      %e1 = arith.addi %e0, %c1 : i64
      layout.store %e1, %c, @tb_vscan::@errors : i64, !llvm.ptr
    }
    %m = llvm.call @memcpy(%prev, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %kl, %c, @tb_vscan::@prevlen : i64, !llvm.ptr
    return %c0 : i64
  }

  // bpt_vfirst_ge(t, p, pl) against a brute-force search of the model;
  // 0 when they agree.
  func.func private @vk_fge_one(%t: !llvm.ptr, %keys: !llvm.ptr, %klens: !llvm.ptr, %state: !llvm.ptr, %n: i64, %p: !llvm.ptr, %pl: i64, %kout: !llvm.ptr, %klout: !llvm.ptr, %vout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %best = scf.for %i = %c0 to %n step %c1 iter_args(%bi = %m1) -> (i64) : i64 {
      %sp = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %sp : !llvm.ptr -> i64
      %live = arith.cmpi ne, %s, %c0 : i64
      %take = scf.if %live -> (i1) {
        %kp = func.call @vk_at(%keys, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %kl = func.call @vk_len(%klens, %i) : (!llvm.ptr, i64) -> i64
        %c = func.call @vk_cmp(%kp, %kl, %p, %pl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ge = arith.cmpi sge, %c, %c0 : i64
        %t2 = scf.if %ge -> (i1) {
          %none = arith.cmpi slt, %bi, %c0 : i64
          %better = scf.if %none -> (i1) {
            scf.yield %true : i1
          } else {
            %bp = func.call @vk_at(%keys, %bi) : (!llvm.ptr, i64) -> !llvm.ptr
            %bl = func.call @vk_len(%klens, %bi) : (!llvm.ptr, i64) -> i64
            %cb = func.call @vk_cmp(%kp, %kl, %bp, %bl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %lt = arith.cmpi slt, %cb, %c0 : i64
            scf.yield %lt : i1
          }
          scf.yield %better : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %t2 : i1
      } else {
        scf.yield %false : i1
      }
      %nb = arith.select %take, %i, %bi : i64
      scf.yield %nb : i64
    }
    llvm.store %m1, %klout : i64, !llvm.ptr
    %r = llvm.call @bpt_vfirst_ge(%t, %p, %pl, %kout, %klout, %vout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %found = arith.cmpi sge, %best, %c0 : i64
    %ok = scf.if %found -> (i1) {
      %r1 = arith.cmpi eq, %r, %c1 : i64
      %bl = func.call @vk_len(%klens, %best) : (!llvm.ptr, i64) -> i64
      %ol = llvm.load %klout : !llvm.ptr -> i64
      %samel = arith.cmpi eq, %ol, %bl : i64
      %same = scf.if %samel -> (i1) {
        %bp = func.call @vk_at(%keys, %best) : (!llvm.ptr, i64) -> !llvm.ptr
        %mc = llvm.call @memcmp(%kout, %bp, %bl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %e = arith.cmpi eq, %mc, %z : i32
        scf.yield %e : i1
      } else {
        scf.yield %false : i1
      }
      %sp = llvm.getelementptr %state[%best] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %sp : !llvm.ptr -> i64
      %tag = arith.subi %s, %c1 : i64
      %v = func.call @vk_vok(%vout, %best, %tag) : (!llvm.ptr, i64, i64) -> i1
      %a1 = arith.andi %r1, %same : i1
      %a2 = arith.andi %a1, %v : i1
      scf.yield %a2 : i1
    } else {
      %r0 = arith.cmpi eq, %r, %c0 : i64
      scf.yield %r0 : i1
    }
    %bad = arith.xori %ok, %true : i1
    %b = arith.extui %bad : i1 to i64
    return %b : i64
  }

  // Gets of every model key from t: found exactly when live, with the
  // value of its version.  Returns the number of mismatches.
  func.func private @vk_gets(%t: !llvm.ptr, %keys: !llvm.ptr, %klens: !llvm.ptr, %state: !llvm.ptr, %n: i64, %val: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %kp = func.call @vk_at(%keys, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kl = func.call @vk_len(%klens, %i) : (!llvm.ptr, i64) -> i64
      %sp = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %sp : !llvm.ptr -> i64
      %g = llvm.call @bpt_vget(%t, %kp, %kl, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %lv = arith.cmpi ne, %s, %c0 : i64
      %exp = arith.extui %lv : i1 to i64
      %okr = arith.cmpi eq, %g, %exp : i64
      %vchk = scf.if %lv -> (i1) {
        %tag = arith.subi %s, %c1 : i64
        %v = func.call @vk_vok(%val, %i, %tag) : (!llvm.ptr, i64, i64) -> i1
        scf.yield %v : i1
      } else {
        scf.yield %true : i1
      }
      %ok = arith.andi %okr, %vchk : i1
      %bad = arith.xori %ok, %true : i1
      %b = arith.extui %bad : i1 to i64
      %acc2 = arith.addi %acc, %b : i64
      scf.yield %acc2 : i64
    }
    return %r : i64
  }

  // Puts key i (version tag) and records it in the model; 1 when the put
  // did not report want.
  func.func private @vk_put(%t: !llvm.ptr, %keys: !llvm.ptr, %klens: !llvm.ptr, %state: !llvm.ptr, %i: i64, %tag: i64, %want: i64, %val: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %kp = func.call @vk_at(%keys, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %kl = func.call @vk_len(%klens, %i) : (!llvm.ptr, i64) -> i64
    func.call @vk_val(%val, %i, %tag) : (!llvm.ptr, i64, i64) -> ()
    %r = llvm.call @bpt_vput(%t, %kp, %kl, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %s = arith.addi %tag, %c1 : i64
    %sp = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %s, %sp : i64, !llvm.ptr
    %bad = arith.cmpi ne, %r, %want : i64
    %b = arith.extui %bad : i1 to i64
    return %b : i64
  }

  func.func @test_bptree_vkeys() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,store,viommu", test.pure} {
    %tbtag = arith.constant 23132 : i64
    %tbcap = arith.constant 4096 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c619 = arith.constant 619 : i64
    %c1237 = arith.constant 1237 : i64
    %c1500 = arith.constant 1500 : i64
    %n = arith.constant 2000 : i64
    %vs = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %z8 = arith.constant 0 : i8
    %ff8 = arith.constant -1 : i8
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t1 = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t2 = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %val = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %prev = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %kout = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %klout = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %scsz = layout.size @tb_vscan
    %sc = llvm.alloca %scsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dev = func.call @tb_dev_new() : () -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %res = scf.if %nodev -> (i64) {
      scf.yield %c100 : i64
    } else {
      %kbytes = arith.muli %n, %c256 : i64
      %keys = llvm.call @alloc(%kbytes) : (i64) -> !llvm.ptr
      %nb = arith.muli %n, %c8 : i64
      %klens = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %state = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %kp = func.call @vk_at(%keys, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %l = func.call @vk_key(%i, %kp) : (i64, !llvm.ptr) -> i64
        %lp = llvm.getelementptr %klens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %l, %lp : i64, !llvm.ptr
      }
      %ops = func.call @tb_ops(%dev) : (!llvm.ptr) -> !llvm.ptr
      %scp = work.fn_addr @vk_scan_cb
      llvm.call @bpt_init(%t1, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      // Key lengths outside 1..255 (scan bounds and probes 0..255).
      %x1 = llvm.call @bpt_vput(%t1, %keys, %c0, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %x2 = llvm.call @bpt_vput(%t1, %keys, %c256, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %x3 = llvm.call @bpt_vget(%t1, %keys, %c0, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %x4 = llvm.call @bpt_vdel(%t1, %keys, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %x5 = llvm.call @bpt_vfirst_ge(%t1, %keys, %c256, %kout, %klout, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %x6 = llvm.call @bpt_vscan(%t1, %keys, %c256, %null, %c0, %scp, %sc) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %x7 = llvm.call @bpt_vfirst_ge(%t1, %keys, %c0, %kout, %klout, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %y1 = arith.cmpi eq, %x1, %einval : i64
      %y2 = arith.cmpi eq, %x2, %einval : i64
      %y3 = arith.cmpi eq, %x3, %einval : i64
      %y4 = arith.cmpi eq, %x4, %einval : i64
      %y5 = arith.cmpi eq, %x5, %einval : i64
      %y6 = arith.cmpi eq, %x6, %einval : i64
      %y7 = arith.cmpi eq, %x7, %c0 : i64
      %rt0 = layout.load %t1, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
      %y8 = llvm.icmp "eq" %rt0, %null : !llvm.ptr
      %y12 = arith.andi %y1, %y2 : i1
      %y34 = arith.andi %y3, %y4 : i1
      %y56 = arith.andi %y5, %y6 : i1
      %y78 = arith.andi %y7, %y8 : i1
      %y1234 = arith.andi %y12, %y34 : i1
      %y5678 = arith.andi %y56, %y78 : i1
      %ok1 = arith.andi %y1234, %y5678 : i1
      // Inserts: the long-prefix family first, so its full leaves meet the
      // keys that break their prefix.
      %e1 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %f = arith.andi %i, %c3 : i64
        %is1 = arith.cmpi eq, %f, %c1 : i64
        %big = arith.cmpi uge, %i, %c8 : i64
        %fam = arith.andi %is1, %big : i1
        %b = scf.if %fam -> (i64) {
          %x = func.call @vk_put(%t1, %keys, %klens, %state, %i, %c0, %c0, %val) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %e2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %f = arith.andi %i, %c3 : i64
        %is1 = arith.cmpi eq, %f, %c1 : i64
        %big = arith.cmpi uge, %i, %c8 : i64
        %fam = arith.andi %is1, %big : i1
        %b = scf.if %fam -> (i64) {
          scf.yield %c0 : i64
        } else {
          %x = func.call @vk_put(%t1, %keys, %klens, %state, %i, %c0, %c0, %val) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          scf.yield %x : i64
        }
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %e12 = arith.addi %e1, %e2 : i64
      %ok2 = arith.cmpi eq, %e12, %c0 : i64
      %height = func.call @tb_height(%t1) : (!llvm.ptr) -> i64
      %ok3 = arith.cmpi uge, %height, %c3 : i64
      // Replace every 3rd key, delete every 5th (then again: absent).
      %e3 = scf.for %i = %c0 to %n step %c3 iter_args(%acc = %c0) -> (i64) : i64 {
        %x = func.call @vk_put(%t1, %keys, %klens, %state, %i, %c1, %c1, %val) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %acc2 = arith.addi %acc, %x : i64
        scf.yield %acc2 : i64
      }
      %e4 = scf.for %i = %c0 to %n step %c5 iter_args(%acc = %c0) -> (i64) : i64 {
        %kp = func.call @vk_at(%keys, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %kl = func.call @vk_len(%klens, %i) : (!llvm.ptr, i64) -> i64
        %r = llvm.call @bpt_vdel(%t1, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %r2 = llvm.call @bpt_vdel(%t1, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %sp = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %c0, %sp : i64, !llvm.ptr
        %g1 = arith.cmpi eq, %r, %c1 : i64
        %g2 = arith.cmpi eq, %r2, %c0 : i64
        %g = arith.andi %g1, %g2 : i1
        %bad = arith.xori %g, %true : i1
        %b = arith.extui %bad : i1 to i64
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %e34 = arith.addi %e3, %e4 : i64
      %ok4 = arith.cmpi eq, %e34, %c0 : i64
      // Gets against the model, and 255-byte probes (no key is longer
      // than 200 bytes) that are absent.
      %e5 = func.call @vk_gets(%t1, %keys, %klens, %state, %n, %val) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %e6 = scf.for %i = %c0 to %n step %c7 iter_args(%acc = %c0) -> (i64) : i64 {
        %kp = func.call @vk_at(%keys, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %kl = func.call @vk_len(%klens, %i) : (!llvm.ptr, i64) -> i64
        %m = llvm.call @memcpy(%pb, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %tp = llvm.getelementptr %pb[%kl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %tl = arith.subi %c255, %kl : i64
        %ms = llvm.call @memset(%tp, %z8, %tl) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %r = llvm.call @bpt_vget(%t1, %pb, %c255, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %bad = arith.cmpi ne, %r, %c0 : i64
        %b = arith.extui %bad : i1 to i64
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %e56 = arith.addi %e5, %e6 : i64
      %ok5 = arith.cmpi eq, %e56, %c0 : i64
      // Full ordered scan: exactly the live keys, ascending.
      %live = func.call @vk_live_in(%keys, %klens, %state, %n, %pb, %c0, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      func.call @vk_sc_init(%sc, %keys, %klens, %state, %n, %prev, %pb, %c0, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %s1 = llvm.call @bpt_vscan(%t1, %pb, %c0, %null, %c0, %scp, %sc) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn1 = layout.load %sc, @tb_vscan::@count : !llvm.ptr -> i64
      %se1 = layout.load %sc, @tb_vscan::@errors : !llvm.ptr -> i64
      %q1 = arith.cmpi eq, %s1, %c0 : i64
      %q2 = arith.cmpi eq, %sn1, %live : i64
      %q3 = arith.cmpi eq, %se1, %c0 : i64
      %q4 = arith.cmpi sgt, %live, %c0 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q34 = arith.andi %q3, %q4 : i1
      %ok6 = arith.andi %q12, %q34 : i1
      // Sub-range scan between keys 100 and 1500.
      %ka = func.call @vk_at(%keys, %c100) : (!llvm.ptr, i64) -> !llvm.ptr
      %la = func.call @vk_len(%klens, %c100) : (!llvm.ptr, i64) -> i64
      %kb = func.call @vk_at(%keys, %c1500) : (!llvm.ptr, i64) -> !llvm.ptr
      %lb = func.call @vk_len(%klens, %c1500) : (!llvm.ptr, i64) -> i64
      %cab = func.call @vk_cmp(%ka, %la, %kb, %lb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %swap = arith.cmpi sgt, %cab, %c0 : i64
      %lo = arith.select %swap, %kb, %ka : !llvm.ptr
      %lol = arith.select %swap, %lb, %la : i64
      %hi = arith.select %swap, %ka, %kb : !llvm.ptr
      %hil = arith.select %swap, %la, %lb : i64
      %exp2 = func.call @vk_live_in(%keys, %klens, %state, %n, %lo, %lol, %hi, %hil) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      func.call @vk_sc_init(%sc, %keys, %klens, %state, %n, %prev, %lo, %lol, %hi, %hil) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %s2 = llvm.call @bpt_vscan(%t1, %lo, %lol, %hi, %hil, %scp, %sc) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn2 = layout.load %sc, @tb_vscan::@count : !llvm.ptr -> i64
      %se2 = layout.load %sc, @tb_vscan::@errors : !llvm.ptr -> i64
      %w1 = arith.cmpi eq, %s2, %c0 : i64
      %w2 = arith.cmpi eq, %sn2, %exp2 : i64
      %w3 = arith.cmpi eq, %se2, %c0 : i64
      %w4 = arith.cmpi sgt, %exp2, %c0 : i64
      %w12 = arith.andi %w1, %w2 : i1
      %w34 = arith.andi %w3, %w4 : i1
      %ok7 = arith.andi %w12, %w34 : i1
      // bpt_vfirst_ge: a key (present or deleted), its first half, the key
      // followed by 0xFF, and the 255-byte maximum.
      %e7 = scf.for %q = %c0 to %c64 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %qm = arith.muli %q, %c619 : i64
        %j = arith.remui %qm, %n : i64
        %kj = func.call @vk_at(%keys, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %lj = func.call @vk_len(%klens, %j) : (!llvm.ptr, i64) -> i64
        %b1 = func.call @vk_fge_one(%t1, %keys, %klens, %state, %n, %kj, %lj, %kout, %klout, %val) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %half = arith.shrui %lj, %c1 : i64
        %b2 = func.call @vk_fge_one(%t1, %keys, %klens, %state, %n, %kj, %half, %kout, %klout, %val) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %m = llvm.call @memcpy(%pb, %kj, %lj) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %tp = llvm.getelementptr %pb[%lj] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %ff8, %tp : i8, !llvm.ptr
        %lj1 = arith.addi %lj, %c1 : i64
        %b3 = func.call @vk_fge_one(%t1, %keys, %klens, %state, %n, %pb, %lj1, %kout, %klout, %val) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %a1 = arith.addi %acc, %b1 : i64
        %a2 = arith.addi %a1, %b2 : i64
        %a3 = arith.addi %a2, %b3 : i64
        scf.yield %a3 : i64
      }
      %msx = llvm.call @memset(%pb, %ff8, %c255) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %b4 = func.call @vk_fge_one(%t1, %keys, %klens, %state, %n, %pb, %c255, %kout, %klout, %val) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %e8 = arith.addi %e7, %b4 : i64
      %ok8 = arith.cmpi eq, %e8, %c0 : i64
      // Flush, then the root loaded into a second tree holds everything.
      %root = llvm.call @bpt_flush(%t1, %c1, %c100) : (!llvm.ptr, i64, i64) -> i64
      %d1 = func.call @tree_dirty(%t1) : (!llvm.ptr) -> i1
      llvm.call @bpt_init(%t2, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %ld = llvm.call @bpt_load(%t2, %root) : (!llvm.ptr, i64) -> i64
      func.call @vk_sc_init(%sc, %keys, %klens, %state, %n, %prev, %pb, %c0, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %s3 = llvm.call @bpt_vscan(%t2, %pb, %c0, %null, %c0, %scp, %sc) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %sn3 = layout.load %sc, @tb_vscan::@count : !llvm.ptr -> i64
      %se3 = layout.load %sc, @tb_vscan::@errors : !llvm.ptr -> i64
      %e9 = func.call @vk_gets(%t2, %keys, %klens, %state, %n, %val) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %h2 = func.call @tb_height(%t2) : (!llvm.ptr) -> i64
      %v1 = arith.cmpi sgt, %root, %c0 : i64
      %v2 = arith.xori %d1, %true : i1
      %v3 = arith.cmpi eq, %ld, %c0 : i64
      %v4 = arith.cmpi eq, %s3, %c0 : i64
      %v5 = arith.cmpi eq, %sn3, %live : i64
      %v6 = arith.cmpi eq, %se3, %c0 : i64
      %v7 = arith.cmpi eq, %e9, %c0 : i64
      %v8 = arith.cmpi uge, %h2, %c3 : i64
      %v12 = arith.andi %v1, %v2 : i1
      %v34 = arith.andi %v3, %v4 : i1
      %v56 = arith.andi %v5, %v6 : i1
      %v78 = arith.andi %v7, %v8 : i1
      %v1234 = arith.andi %v12, %v34 : i1
      %v5678 = arith.andi %v56, %v78 : i1
      %ok9 = arith.andi %v1234, %v5678 : i1
      // Deleting every key in a permuted order empties the tree.
      %e10 = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %jm = arith.muli %j, %c1237 : i64
        %i = arith.remui %jm, %n : i64
        %kp = func.call @vk_at(%keys, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %kl = func.call @vk_len(%klens, %i) : (!llvm.ptr, i64) -> i64
        %sp = llvm.getelementptr %state[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %s = llvm.load %sp : !llvm.ptr -> i64
        %lv = arith.cmpi ne, %s, %c0 : i64
        %exp = arith.extui %lv : i1 to i64
        %r = llvm.call @bpt_vdel(%t1, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        llvm.store %c0, %sp : i64, !llvm.ptr
        %bad = arith.cmpi ne, %r, %exp : i64
        %b = arith.extui %bad : i1 to i64
        %acc2 = arith.addi %acc, %b : i64
        scf.yield %acc2 : i64
      }
      %rt = layout.load %t1, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
      %nodes = layout.load %t1, @bpt_tree::@nodes : !llvm.ptr -> i64
      %u1 = arith.cmpi eq, %e10, %c0 : i64
      %u2 = llvm.icmp "eq" %rt, %null : !llvm.ptr
      %u3 = arith.cmpi eq, %nodes, %c0 : i64
      %u12 = arith.andi %u1, %u2 : i1
      %ok10 = arith.andi %u12, %u3 : i1
      llvm.call @bpt_clear(%t1) : (!llvm.ptr) -> ()
      llvm.call @bpt_clear(%t2) : (!llvm.ptr) -> ()
      %errs = layout.load %dev, @tb_dev::@errors : !llvm.ptr -> i64
      %ok11 = arith.cmpi eq, %errs, %c0 : i64
      llvm.call @free(%state) : (!llvm.ptr) -> ()
      llvm.call @free(%klens) : (!llvm.ptr) -> ()
      llvm.call @free(%keys) : (!llvm.ptr) -> ()
      func.call @tb_dev_free(%dev) : (!llvm.ptr) -> ()
      %r1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
      %r2 = llvm.call @t_expect(%r1, %ok2, %c2) : (i64, i1, i64) -> i64
      %r3 = llvm.call @t_expect(%r2, %ok3, %c3) : (i64, i1, i64) -> i64
      %r4 = llvm.call @t_expect(%r3, %ok4, %c4) : (i64, i1, i64) -> i64
      %r5 = llvm.call @t_expect(%r4, %ok5, %c5) : (i64, i1, i64) -> i64
      %r6 = llvm.call @t_expect(%r5, %ok6, %c6) : (i64, i1, i64) -> i64
      %r7 = llvm.call @t_expect(%r6, %ok7, %c7) : (i64, i1, i64) -> i64
      %r8 = llvm.call @t_expect(%r7, %ok8, %c8) : (i64, i1, i64) -> i64
      %r9 = llvm.call @t_expect(%r8, %ok9, %c9) : (i64, i1, i64) -> i64
      %r10 = llvm.call @t_expect(%r9, %ok10, %c10) : (i64, i1, i64) -> i64
      %r11 = llvm.call @t_expect(%r10, %ok11, %c11) : (i64, i1, i64) -> i64
      scf.yield %r11 : i64
    }
    return %res : i64
  }
  func.func @test_bptree_shadow_batch() -> i64 {
    %tbtag = arith.constant 23130 : i64
    %tbcap = arith.constant 4096 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c100 = arith.constant 100 : i64
    %c256 = arith.constant 256 : i64
    %c1000 = arith.constant 1000 : i64
    %n = arith.constant 10000 : i64
    %vs = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %val = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dev = func.call @tb_dev_new() : () -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %res = scf.if %nodev -> (i64) {
      scf.yield %c100 : i64
    } else {
      %nb = arith.muli %n, %c8 : i64
      %state = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %ops = func.call @tb_ops(%dev) : (!llvm.ptr) -> !llvm.ptr
      llvm.call @bpt_init(%t, %vs, %ops, %dev, %tbtag, %tbcap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %e1 = func.call @tb_fill_tree(%t, %state, %n, %c0, %vs, %val) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %r0 = llvm.call @bpt_flush(%t, %c1, %c100) : (!llvm.ptr, i64, i64) -> i64
      %h = func.call @tb_height(%t) : (!llvm.ptr) -> i64
      %ok0 = arith.cmpi eq, %e1, %c0 : i64
      %ok1 = arith.cmpi sgt, %r0, %c0 : i64
      %ok01 = arith.andi %ok0, %ok1 : i1
      %a0 = llvm.call @t_expect(%c0, %ok01, %c1) : (i64, i1, i64) -> i64
      // Per batch size: (node copies, errors).
      %bs = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      llvm.store %c1, %bs : i64, !llvm.ptr
      %b1 = llvm.getelementptr %bs[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c16, %b1 : i64, !llvm.ptr
      %b2 = llvm.getelementptr %bs[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c256, %b2 : i64, !llvm.ptr
      %copies = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %fin:2 = scf.for %p = %c0 to %c3 step %c1 iter_args(%errs = %c0, %gen = %c2) -> (i64, i64) : i64 {
        %bp = llvm.getelementptr %bs[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %b = llvm.load %bp : !llvm.ptr -> i64
        %rel0 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
        %t0 = llvm.call @now_ns() : () -> i64
        %w:2 = scf.for %u = %c0 to %c256 step %c1 iter_args(%e = %errs, %g = %gen) -> (i64, i64) : i64 {
          %p1000 = arith.muli %p, %c1000 : i64
          %seed = arith.addi %u, %p1000 : i64
          %x = llvm.call @mix64(%seed) : (i64) -> i64
          %i = arith.remui %x, %n : i64
          %k0 = llvm.call @mix64(%i) : (i64) -> i64
          // A fresh value per update (a key drawn twice changes again).
          %tag = arith.addi %seed, %c1 : i64
          func.call @tb_fill(%val, %k0, %i, %tag, %vs) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          %r = llvm.call @bpt_put(%t, %k0, %i, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          %rep = arith.cmpi eq, %r, %c1 : i64
          %u1 = arith.addi %u, %c1 : i64
          %m = arith.remui %u1, %b : i64
          %due = arith.cmpi eq, %m, %c0 : i64
          %g2 = scf.if %due -> (i64) {
            %f = llvm.call @bpt_flush(%t, %g, %c100) : (!llvm.ptr, i64, i64) -> i64
            %gn = arith.addi %g, %c1 : i64
            scf.yield %gn : i64
          } else {
            scf.yield %g : i64
          }
          %bad = arith.xori %rep, %ok01 : i1
          %be = arith.extui %bad : i1 to i64
          %e2 = arith.addi %e, %be : i64
          scf.yield %e2, %g2 : i64, i64
        }
        %t1 = llvm.call @now_ns() : () -> i64
        %rel1 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
        %cp = arith.subi %rel1, %rel0 : i64
        %cpp = llvm.getelementptr %copies[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %cp, %cpp : i64, !llvm.ptr
        %dt = arith.subi %t1, %t0 : i64
        %nsu = arith.divui %dt, %c256 : i64
        %cpk0 = arith.muli %cp, %c1000 : i64
        %cpk = arith.divui %cpk0, %c256 : i64
        %ms = llvm.mlir.addressof @m_shadow : !llvm.ptr
        %msp = llvm.mlir.addressof @m_sp : !llvm.ptr
        llvm.call @puts(%ms) : (!llvm.ptr) -> ()
        llvm.call @putu64(%b) : (i64) -> ()
        llvm.call @puts(%msp) : (!llvm.ptr) -> ()
        llvm.call @putu64(%cpk) : (i64) -> ()
        llvm.call @puts(%msp) : (!llvm.ptr) -> ()
        llvm.call @putu64(%nsu) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
        scf.yield %w#0, %w#1 : i64, i64
      }
      %a1 = llvm.call @t_expect(%a0, %ok01, %c2) : (i64, i1, i64) -> i64
      %noerr = arith.cmpi eq, %fin#0, %c0 : i64
      %a2 = llvm.call @t_expect(%a1, %noerr, %c3) : (i64, i1, i64) -> i64
      // One flush per update: the whole path each time.
      %c0p = llvm.load %copies : !llvm.ptr -> i64
      %want = arith.muli %h, %c256 : i64
      %e0 = arith.cmpi eq, %c0p, %want : i64
      %a3 = llvm.call @t_expect(%a2, %e0, %c4) : (i64, i1, i64) -> i64
      %c2p = llvm.load %b2 : !llvm.ptr -> i64
      %cb2p = llvm.getelementptr %copies[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %cb2 = llvm.load %cb2p : !llvm.ptr -> i64
      %cb24 = arith.muli %cb2, %c4 : i64
      %fewer = arith.cmpi ult, %cb24, %c0p : i64
      %c5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %fewer, %c5) : (i64, i1, i64) -> i64
      // Putting the stored value again replaces it (1) and shadows nothing.
      %k00 = llvm.call @mix64(%c0) : (i64) -> i64
      %relx = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %gx = llvm.call @bpt_get(%t, %k00, %c0, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %px = llvm.call @bpt_put(%t, %k00, %c0, %c0, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %rely = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %okg = arith.cmpi eq, %gx, %c1 : i64
      %okp = arith.cmpi eq, %px, %c1 : i64
      %okr = arith.cmpi eq, %relx, %rely : i64
      %oks0 = arith.andi %okg, %okp : i1
      %oks = arith.andi %oks0, %okr : i1
      %c6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %oks, %c6) : (i64, i1, i64) -> i64
      llvm.call @bpt_clear(%t) : (!llvm.ptr) -> ()
      llvm.call @free(%state) : (!llvm.ptr) -> ()
      func.call @tb_dev_free(%dev) : (!llvm.ptr) -> ()
      scf.yield %a5 : i64
    }
    return %res : i64
  }
}
