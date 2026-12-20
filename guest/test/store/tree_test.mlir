// B+tree parallel flush and bulk load tests (store/bptree.mlir bpt_flush,
// bpt_put_batch, bpt_bulk_prep, bpt_bulk_put; store/collection.mlir
// coll_load).
//
// RAM device (layout @tb_dev, guest/layout/bptree_testdev.mlir; td_*): a
// contiguous arena of cap 4 KiB slots; alloc hands out slots 1, 2, ...;
// write copies an image into its slot once (a second write to a slot is an
// error) and may run concurrently (bpt_flush); read copies a written slot
// back (bpt_dread verifies magic, crc32c and shape); release must name a
// written slot not released before.  Violations count in @errors.
//
// test_bptree_bulk: vsize 16; 3000 keys (1, i, 0) and 3000 keys (3, i, 0)
//   put one by one into tree A and a reference tree B; then into A as one
//   batch each (prepared outside: bpt_bulk_prep and bpt_bulk_put, marked
//   P; else bpt_put_batch), into B as single puts: 40000 keys (2, i, 0)
//   (P; a gap at a leaf end, bounded by a
//   separator), 5000 keys (0, i, 0) (before every key: gap child 0 on
//   every level), 7000 keys (4, i, 0) (P; after every key), 1000 keys
//   (1, 1500, 1 + j) (a gap inside one leaf: its entries before and after
//   the gap), 600 keys (2, 2i, 0) with new values (P; no gap: the batch
//   edit replaces them, 0 new) and 100 keys (5, i, 0) (P; below the bulk
//   cutoff: the batch edit inserts them).  Each reports its new keys; A holds
//   fewer nodes than B (bulk leaves are packed, single puts split at the
//   midpoint); full scans of A and B are identical (keys, values, order)
//   and every key of B is found in A with its value; A flushes (in
//   parallel: hundreds of dirty nodes), its root loaded into a fresh tree
//   (every node read back and verified) scans identically; bpt_touch of
//   every node address of that tree in walk order (parents first) shadows
//   exactly that node (its exact key 0 routes to it), the re-flush and its
//   scan are again identical, and the device saw no error.
// test_store_bulk_remount: a fresh 2-shard store; coll_load of 100000
//   keys 1000 + 3i (oid i + 7) into collection 9 of shard 1, then 1000
//   keys 0..999 (before) and 5000 keys 400000 + i (after; gaps of the
//   now large tree), a load overlapping the first range is -17; commit,
//   simulated power loss and mount (the mount walk reads and verifies
//   every node: magic, crc32c, shape); coll_get finds all 106000 keys with
//   their oids and coll_scan returns exactly them in key order.
// test_bptree_par_bench: serial against parallel for the cutoffs of
//   guest/layout/bptree.mlir (@bpt_tree::@par_min, @bulk_min set per run),
//   minimum of 5 rounds each, printed: for bulk loads of 128 L records
//   (keys (1, i, 0), vsize 16) into an empty tree, L = 8 .. 512: the dirty
//   node count, bpt_flush serial and parallel ns, the bulk load (prep and
//   link) serial and parallel ns and the batch edit ns; and for batches of
//   16 .. 1024 records into the gap of a flushed 40000-key tree, the bulk
//   load ns against the batch edit ns.
// test_bptree_lookup_bench: insert, hit and miss ns per operation on a
//   resident 40000-key tree of dense or random word keys (in-node search).
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_big("bptree bench: leaves, dirty nodes, flush serial ns, flush parallel ns, bulk serial ns, bulk parallel ns, batch edit ns: \00")
  llvm.mlir.global internal constant @m_small("bptree bench: gap batch records, bulk ns, batch edit ns: \00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_look("bptree lookup bench: keys, layout (0 dense, 1 random), insert ns, hit ns, miss ns per op: \00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @mix64(i64) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @bpt_init(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put_batch(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @bpt_bulk_put(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_bulk_prep(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_flush(!llvm.ptr, i64, i64) -> i64
  llvm.func @bpt_load(!llvm.ptr, i64) -> i64
  llvm.func @bpt_clear(!llvm.ptr)
  llvm.func @bpt_nodes(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_touch(!llvm.ptr, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @coll_load(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @coll_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64

  // ---- RAM device ------------------------------------------------------------

  func.func private @td_slot(%d: !llvm.ptr, %a: i64) -> i64 {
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
    %ok = arith.andi %a1, %le : i1
    %m1 = arith.constant -1 : i64
    %r = arith.select %ok, %s, %m1 : i64
    return %r : i64
  }

  func.func private @td_err(%d: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %p = layout.addr %d, @tb_dev::@errors : !llvm.ptr
    %o = llvm.atomicrmw add %p, %c1 monotonic : !llvm.ptr, i64
    return
  }

  func.func private @td_alloc(%d: !llvm.ptr) -> i64 {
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

  // Called concurrently by bpt_flush (distinct slots).
  func.func private @td_write(%d: !llvm.ptr, %a: i64, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %eio = arith.constant -5 : i64
    %false = arith.constant false
    %s = func.call @td_slot(%d, %a) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %s, %c0 : i64
    %flags = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
    %fresh = scf.if %ok -> (i1) {
      %fp = llvm.getelementptr %flags[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f = llvm.load %fp : !llvm.ptr -> i64
      %z = arith.cmpi eq, %f, %c0 : i64
      scf.yield %z : i1
    } else {
      scf.yield %false : i1
    }
    %r = scf.if %fresh -> (i64) {
      %arena = layout.load %d, @tb_dev::@slots : !llvm.ptr -> !llvm.ptr
      %o = arith.muli %s, %c4096 : i64
      %p = llvm.getelementptr %arena[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%p, %img, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %fp = llvm.getelementptr %flags[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c1, %fp : i64, !llvm.ptr
      %wp = layout.addr %d, @tb_dev::@writes : !llvm.ptr
      %w = llvm.atomicrmw add %wp, %c1 monotonic : !llvm.ptr, i64
      scf.yield %c0 : i64
    } else {
      func.call @td_err(%d) : (!llvm.ptr) -> ()
      scf.yield %eio : i64
    }
    return %r : i64
  }

  func.func private @td_read(%d: !llvm.ptr, %a: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %eio = arith.constant -5 : i64
    %false = arith.constant false
    %s = func.call @td_slot(%d, %a) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %s, %c0 : i64
    %flags = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
    %wr = scf.if %ok -> (i1) {
      %fp = llvm.getelementptr %flags[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f = llvm.load %fp : !llvm.ptr -> i64
      %w = arith.andi %f, %c1 : i64
      %y = arith.cmpi ne, %w, %c0 : i64
      scf.yield %y : i1
    } else {
      scf.yield %false : i1
    }
    %r = scf.if %wr -> (i64) {
      %arena = layout.load %d, @tb_dev::@slots : !llvm.ptr -> !llvm.ptr
      %o = arith.muli %s, %c4096 : i64
      %p = llvm.getelementptr %arena[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%buf, %p, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %rp = layout.addr %d, @tb_dev::@reads : !llvm.ptr
      %x = llvm.atomicrmw add %rp, %c1 monotonic : !llvm.ptr, i64
      scf.yield %c0 : i64
    } else {
      func.call @td_err(%d) : (!llvm.ptr) -> ()
      scf.yield %eio : i64
    }
    return %r : i64
  }

  func.func private @td_release(%d: !llvm.ptr, %a: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %false = arith.constant false
    %s = func.call @td_slot(%d, %a) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %s, %c0 : i64
    %flags = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
    %good = scf.if %ok -> (i1) {
      %fp = llvm.getelementptr %flags[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %f = llvm.load %fp : !llvm.ptr -> i64
      %live = arith.cmpi eq, %f, %c1 : i64
      scf.if %live {
        llvm.store %c3, %fp : i64, !llvm.ptr
      }
      scf.yield %live : i1
    } else {
      scf.yield %false : i1
    }
    scf.if %good {
      %n = layout.load %d, @tb_dev::@releases : !llvm.ptr -> i64
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %d, @tb_dev::@releases : i64, !llvm.ptr
    } else {
      func.call @td_err(%d) : (!llvm.ptr) -> ()
    }
    return
  }

  // A device of cap slots, or null.
  func.func private @td_new(%cap: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %c4096 = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dsz = layout.size @tb_dev
    %d = llvm.call @alloc_zeroed(%dsz) : (i64) -> !llvm.ptr
    %ab = arith.muli %cap, %c4096 : i64
    %arena = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %fb = arith.muli %cap, %c8 : i64
    %flags = llvm.call @alloc_zeroed(%fb) : (i64) -> !llvm.ptr
    %o1 = llvm.icmp "ne" %d, %null : !llvm.ptr
    %o2 = llvm.icmp "ne" %arena, %null : !llvm.ptr
    %o3 = llvm.icmp "ne" %flags, %null : !llvm.ptr
    %o12 = arith.andi %o1, %o2 : i1
    %ok = arith.andi %o12, %o3 : i1
    scf.if %ok {
      layout.store %arena, %d, @tb_dev::@slots : !llvm.ptr, !llvm.ptr
      layout.store %flags, %d, @tb_dev::@flags : !llvm.ptr, !llvm.ptr
      layout.store %cap, %d, @tb_dev::@cap : i64, !llvm.ptr
      %ops = layout.addr %d, @tb_dev::@ops : !llvm.ptr
      %p0 = work.fn_addr @td_release
      %p1 = work.fn_addr @td_read
      %p2 = work.fn_addr @td_alloc
      %p3 = work.fn_addr @td_write
      layout.store %p0, %ops, @bpt_ops::@release : !llvm.ptr, !llvm.ptr
      layout.store %p1, %ops, @bpt_ops::@read : !llvm.ptr, !llvm.ptr
      layout.store %p2, %ops, @bpt_ops::@alloc : !llvm.ptr, !llvm.ptr
      layout.store %p3, %ops, @bpt_ops::@write : !llvm.ptr, !llvm.ptr
    } else {
      llvm.call @free(%flags) : (!llvm.ptr) -> ()
      llvm.call @free(%arena) : (!llvm.ptr) -> ()
      llvm.call @free(%d) : (!llvm.ptr) -> ()
    }
    %r = arith.select %ok, %d, %null : !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func private @td_free(%d: !llvm.ptr) {
    %arena = layout.load %d, @tb_dev::@slots : !llvm.ptr -> !llvm.ptr
    %flags = layout.load %d, @tb_dev::@flags : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%arena) : (!llvm.ptr) -> ()
    llvm.call @free(%flags) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }

  // Tree t on device d: vsize 16, resident cap 2^20 (no eviction).
  func.func private @td_tree(%d: !llvm.ptr, %t: !llvm.ptr) {
    %c16 = arith.constant 16 : i64
    %tag = arith.constant 23131 : i64
    %cap = arith.constant 1048576 : i64
    %ops = layout.addr %d, @tb_dev::@ops : !llvm.ptr
    llvm.call @bpt_init(%t, %c16, %ops, %d, %tag, %cap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }

  // ---- records -----------------------------------------------------------------

  // Value word 0 of key (k0, k1, k2) in version ver (word 1 is k1 + ver).
  func.func private @td_val(%k0: i64, %k1: i64, %k2: i64, %ver: i64) -> i64 {
    %m0 = arith.constant 1000003 : i64
    %m1 = arith.constant 7919 : i64
    %m2 = arith.constant 31 : i64
    %a = arith.muli %k0, %m0 : i64
    %b = arith.muli %k1, %m1 : i64
    %c = arith.muli %k2, %m2 : i64
    %ab = arith.addi %a, %b : i64
    %abc = arith.addi %ab, %c : i64
    %x = arith.addi %abc, %ver : i64
    %r = llvm.call @mix64(%x) : (i64) -> i64
    return %r : i64
  }

  // n records of stride 40: key i = (k0, k1 + i * s1, k2 + i * s2), value
  // in version ver.  Null when out of memory.
  func.func private @td_recs(%k0: i64, %k1: i64, %s1: i64, %k2: i64, %s2: i64, %n: i64, %ver: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = arith.muli %n, %c40 : i64
    %recs = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %recs, %null : !llvm.ptr
    scf.if %ok {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %o = arith.muli %i, %c40 : i64
        %rp = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d1 = arith.muli %i, %s1 : i64
        %w1 = arith.addi %k1, %d1 : i64
        %d2 = arith.muli %i, %s2 : i64
        %w2 = arith.addi %k2, %d2 : i64
        %v0 = func.call @td_val(%k0, %w1, %w2, %ver) : (i64, i64, i64, i64) -> i64
        %v1 = arith.addi %w1, %ver : i64
        llvm.store %k0, %rp : i64, !llvm.ptr
        %p1 = llvm.getelementptr %rp[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %w1, %p1 : i64, !llvm.ptr
        %p2 = llvm.getelementptr %rp[2] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %w2, %p2 : i64, !llvm.ptr
        %p3 = llvm.getelementptr %rp[3] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %v0, %p3 : i64, !llvm.ptr
        %p4 = llvm.getelementptr %rp[4] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %v1, %p4 : i64, !llvm.ptr
      }
    }
    return %recs : !llvm.ptr
  }

  // Puts the n records one by one: failed puts.
  func.func private @td_put_all(%t: !llvm.ptr, %recs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %c40 : i64
      %rp = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k0 = llvm.load %rp : !llvm.ptr -> i64
      %p1 = llvm.getelementptr %rp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %k1 = llvm.load %p1 : !llvm.ptr -> i64
      %p2 = llvm.getelementptr %rp[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %k2 = llvm.load %p2 : !llvm.ptr -> i64
      %vp = llvm.getelementptr %rp[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %p = llvm.call @bpt_put(%t, %k0, %k1, %k2, %vp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %neg = arith.cmpi slt, %p, %c0 : i64
      %one = arith.extui %neg : i1 to i64
      %b2 = arith.addi %bad, %one : i64
      scf.yield %b2 : i64
    }
    return %r : i64
  }

  // The n records of key (k0, k1 + i s1, k2 + i s2) into t as one batch,
  // prepared outside (prep 1: bpt_bulk_prep, bpt_bulk_put) or not
  // (bpt_put_batch), and one by one into ref.  The batch result, or -1000
  // for failed reference puts.
  func.func private @td_batch(%t: !llvm.ptr, %ref: !llvm.ptr, %k0: i64, %k1: i64, %s1: i64, %k2: i64, %s2: i64, %n: i64, %ver: i64, %prep: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %fail = arith.constant -1000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %recs = func.call @td_recs(%k0, %k1, %s1, %k2, %s2, %n, %ver) : (i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %recs, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %pp = arith.cmpi ne, %prep, %c0 : i64
      %b = scf.if %pp -> (i64) {
        %pre = llvm.call @bpt_bulk_prep(%t, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %x = llvm.call @bpt_bulk_put(%t, %recs, %n, %pre) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = llvm.call @bpt_put_batch(%t, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      %bad = func.call @td_put_all(%ref, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @free(%recs) : (!llvm.ptr) -> ()
      %refbad = arith.cmpi ne, %bad, %c0 : i64
      %v = arith.select %refbad, %fail, %b : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // ---- scans -------------------------------------------------------------------

  // Scan context (i64 words): 0 entries seen, 1 mismatches, 2 capacity,
  // 3 mode (0 record, 1 compare), 4 the 40-byte entry array.
  func.func private @td_scan_cb(%cx: !llvm.ptr, %kp: !llvm.ptr, %vp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c40 = arith.constant 40 : i64
    %z32 = arith.constant 0 : i32
    %idx = llvm.load %cx : !llvm.ptr -> i64
    %mp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %capp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %capp : !llvm.ptr -> i64
    %modep = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %mode = llvm.load %modep : !llvm.ptr -> i64
    %ap = llvm.getelementptr %cx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %arr = llvm.load %ap : !llvm.ptr -> !llvm.ptr
    %inr = arith.cmpi ult, %idx, %cap : i64
    %miss = scf.if %inr -> (i64) {
      %o = arith.muli %idx, %c40 : i64
      %e = llvm.getelementptr %arr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ev = llvm.getelementptr %e[24] : (!llvm.ptr) -> !llvm.ptr, i8
      %rec = arith.cmpi eq, %mode, %c0 : i64
      %x = scf.if %rec -> (i64) {
        %m1 = llvm.call @memcpy(%e, %kp, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %m2 = llvm.call @memcpy(%ev, %vp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %c0 : i64
      } else {
        %d1 = llvm.call @memcmp(%e, %kp, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %d2 = llvm.call @memcmp(%ev, %vp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %n1 = arith.cmpi ne, %d1, %z32 : i32
        %n2 = arith.cmpi ne, %d2, %z32 : i32
        %ne = arith.ori %n1, %n2 : i1
        %y = arith.extui %ne : i1 to i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c1 : i64
    }
    %m = llvm.load %mp : !llvm.ptr -> i64
    %m2b = arith.addi %m, %miss : i64
    llvm.store %m2b, %mp : i64, !llvm.ptr
    %idx1 = arith.addi %idx, %c1 : i64
    llvm.store %idx1, %cx : i64, !llvm.ptr
    return %c0 : i64
  }

  // Full scan of t recording into (mode 0) or comparing with (mode 1) the
  // cap-entry array arr: (entries, mismatches + 1 if the scan failed).
  func.func private @td_scan(%t: !llvm.ptr, %arr: !llvm.ptr, %cap: i64, %mode: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %max = arith.constant -1 : i64
    %cx = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %c0, %cx : i64, !llvm.ptr
    %mp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %mp : i64, !llvm.ptr
    %capp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cap, %capp : i64, !llvm.ptr
    %modep = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %mode, %modep : i64, !llvm.ptr
    %ap = llvm.getelementptr %cx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %arr, %ap : !llvm.ptr, !llvm.ptr
    %cb = work.fn_addr @td_scan_cb
    %r = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %max, %max, %max, %cb, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %n = llvm.load %cx : !llvm.ptr -> i64
    %m = llvm.load %mp : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    %one = arith.extui %bad : i1 to i64
    %m2 = arith.addi %m, %one : i64
    return %n, %m2 : i64, i64
  }

  // Every entry of the n-entry array is found in t with its value: misses.
  func.func private @td_gets(%t: !llvm.ptr, %arr: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %z32 = arith.constant 0 : i32
    %out = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %c40 : i64
      %e = llvm.getelementptr %arr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k0 = llvm.load %e : !llvm.ptr -> i64
      %p1 = llvm.getelementptr %e[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %k1 = llvm.load %p1 : !llvm.ptr -> i64
      %p2 = llvm.getelementptr %e[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %k2 = llvm.load %p2 : !llvm.ptr -> i64
      %g = llvm.call @bpt_get(%t, %k0, %k1, %k2, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ev = llvm.getelementptr %e[24] : (!llvm.ptr) -> !llvm.ptr, i8
      %d = llvm.call @memcmp(%ev, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %found = arith.cmpi eq, %g, %c1 : i64
      %same = arith.cmpi eq, %d, %z32 : i32
      %ok = arith.andi %found, %same : i1
      %one = arith.extui %ok : i1 to i64
      %miss = arith.subi %c1, %one : i64
      %b2 = arith.addi %bad, %miss : i64
      scf.yield %b2 : i64
    }
    return %r : i64
  }

  // bpt_nodes callback: appends addr to the array (context word 0 count,
  // 1 capacity, 2 the array).
  func.func private @td_node_cb(%cx: !llvm.ptr, %a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.load %cx : !llvm.ptr -> i64
    %capp = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %capp : !llvm.ptr -> i64
    %ap = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %arr = llvm.load %ap : !llvm.ptr -> !llvm.ptr
    %room = arith.cmpi ult, %n, %cap : i64
    scf.if %room {
      %p = llvm.getelementptr %arr[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %a, %p : i64, !llvm.ptr
    }
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %cx : i64, !llvm.ptr
    return %c0 : i64
  }

  // ---- test_bptree_bulk --------------------------------------------------------

  func.func @test_bptree_bulk() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,store,viommu", test.timeout_ms = 300000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c100 = arith.constant 100 : i64
    %c600 = arith.constant 600 : i64
    %c1000 = arith.constant 1000 : i64
    %c1500 = arith.constant 1500 : i64
    %c3000 = arith.constant 3000 : i64
    %c5000 = arith.constant 5000 : i64
    %c7000 = arith.constant 7000 : i64
    %c40000 = arith.constant 40000 : i64
    %cap = arith.constant 8192 : i64
    %total = arith.constant 59100 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %ta = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tb = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tc = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dev = func.call @td_new(%cap) : (i64) -> !llvm.ptr
    %ab = arith.muli %total, %c40 : i64
    %arr = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %addrs = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %o1 = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %o2 = llvm.icmp "ne" %arr, %null : !llvm.ptr
    %o3 = llvm.icmp "ne" %addrs, %null : !llvm.ptr
    %o12 = arith.andi %o1, %o2 : i1
    %ok = arith.andi %o12, %o3 : i1
    %res = scf.if %ok -> (i64) {
      func.call @td_tree(%dev, %ta) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @td_tree(%dev, %tb) : (!llvm.ptr, !llvm.ptr) -> ()
      // Base keys, one by one into both.
      %r1 = func.call @td_recs(%c1, %c0, %c1, %c0, %c0, %c3000, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %r3 = func.call @td_recs(%c3, %c0, %c1, %c0, %c0, %c3000, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %b1 = func.call @td_put_all(%ta, %r1, %c3000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b2 = func.call @td_put_all(%tb, %r1, %c3000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b3 = func.call @td_put_all(%ta, %r3, %c3000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %b4 = func.call @td_put_all(%tb, %r3, %c3000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @free(%r1) : (!llvm.ptr) -> ()
      llvm.call @free(%r3) : (!llvm.ptr) -> ()
      %b12 = arith.addi %b1, %b2 : i64
      %b34 = arith.addi %b3, %b4 : i64
      %bb = arith.addi %b12, %b34 : i64
      %a0 = llvm.call @t_expect_eq(%c0, %bb, %c0, %c1) : (i64, i64, i64, i64) -> i64
      // The batches.
      %g1 = func.call @td_batch(%ta, %tb, %c2, %c0, %c1, %c0, %c0, %c40000, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %a1 = llvm.call @t_expect_eq(%a0, %g1, %c40000, %c2) : (i64, i64, i64, i64) -> i64
      %g2 = func.call @td_batch(%ta, %tb, %c0, %c0, %c1, %c0, %c0, %c5000, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %g2, %c5000, %c3) : (i64, i64, i64, i64) -> i64
      %g3 = func.call @td_batch(%ta, %tb, %c4, %c0, %c1, %c0, %c0, %c7000, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %a3 = llvm.call @t_expect_eq(%a2, %g3, %c7000, %c4) : (i64, i64, i64, i64) -> i64
      %g4 = func.call @td_batch(%ta, %tb, %c1, %c1500, %c0, %c1, %c1, %c1000, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %a4 = llvm.call @t_expect_eq(%a3, %g4, %c1000, %c5) : (i64, i64, i64, i64) -> i64
      %g5 = func.call @td_batch(%ta, %tb, %c2, %c0, %c2, %c0, %c0, %c600, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %k6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect_eq(%a4, %g5, %c0, %k6) : (i64, i64, i64, i64) -> i64
      %g6 = func.call @td_batch(%ta, %tb, %c5, %c0, %c1, %c0, %c0, %c100, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %k7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %g6, %c100, %k7) : (i64, i64, i64, i64) -> i64
      // Packed bulk leaves: fewer nodes than single puts make.
      %na = layout.load %ta, @bpt_tree::@nodes : !llvm.ptr -> i64
      %nb = layout.load %tb, @bpt_tree::@nodes : !llvm.ptr -> i64
      %fewer = arith.cmpi ult, %na, %nb : i64
      %k8 = arith.constant 8 : i64
      %a7 = llvm.call @t_expect(%a6, %fewer, %k8) : (i64, i1, i64) -> i64
      // Identical scans, every key found.
      %sb:2 = func.call @td_scan(%tb, %arr, %total, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
      %sa:2 = func.call @td_scan(%ta, %arr, %total, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
      %k9 = arith.constant 9 : i64
      %k10 = arith.constant 10 : i64
      %k11 = arith.constant 11 : i64
      %a8 = llvm.call @t_expect_eq(%a7, %sb#0, %total, %k9) : (i64, i64, i64, i64) -> i64
      %a9 = llvm.call @t_expect_eq(%a8, %sa#0, %total, %k10) : (i64, i64, i64, i64) -> i64
      %mm = arith.addi %sa#1, %sb#1 : i64
      %a10 = llvm.call @t_expect_eq(%a9, %mm, %c0, %k11) : (i64, i64, i64, i64) -> i64
      %miss = func.call @td_gets(%ta, %arr, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %k12 = arith.constant 12 : i64
      %a11 = llvm.call @t_expect_eq(%a10, %miss, %c0, %k12) : (i64, i64, i64, i64) -> i64
      // Flush, load into a fresh tree: every node read back and verified.
      %root = llvm.call @bpt_flush(%ta, %c1, %c100) : (!llvm.ptr, i64, i64) -> i64
      %rok = arith.cmpi sgt, %root, %c0 : i64
      %k13 = arith.constant 13 : i64
      %a12 = llvm.call @t_expect(%a11, %rok, %k13) : (i64, i1, i64) -> i64
      func.call @td_tree(%dev, %tc) : (!llvm.ptr, !llvm.ptr) -> ()
      %ld = llvm.call @bpt_load(%tc, %root) : (!llvm.ptr, i64) -> i64
      %sc:2 = func.call @td_scan(%tc, %arr, %total, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
      %k14 = arith.constant 14 : i64
      %k15 = arith.constant 15 : i64
      %a13 = llvm.call @t_expect_eq(%a12, %sc#0, %total, %k14) : (i64, i64, i64, i64) -> i64
      %ldm = arith.addi %sc#1, %ld : i64
      %a14 = llvm.call @t_expect_eq(%a13, %ldm, %c0, %k15) : (i64, i64, i64, i64) -> i64
      // Every node's key 0 routes bpt_touch to it (parents first).
      %ncx = llvm.alloca %c4 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      llvm.store %c0, %ncx : i64, !llvm.ptr
      %ncap = llvm.getelementptr %ncx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %total, %ncap : i64, !llvm.ptr
      %narr = llvm.getelementptr %ncx[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %addrs, %narr : !llvm.ptr, !llvm.ptr
      %ncb = work.fn_addr @td_node_cb
      %nw = llvm.call @bpt_nodes(%tc, %ncb, %ncx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %nn = llvm.load %ncx : !llvm.ptr -> i64
      %rel0 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %touched = scf.for %i = %c0 to %nn step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %ap = llvm.getelementptr %addrs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a = llvm.load %ap : !llvm.ptr -> i64
        %x = llvm.call @bpt_touch(%tc, %a) : (!llvm.ptr, i64) -> i64
        %one = arith.cmpi eq, %x, %c1 : i64
        %y = arith.extui %one : i1 to i64
        %acc2 = arith.addi %acc, %y : i64
        scf.yield %acc2 : i64
      }
      %rel1 = layout.load %dev, @tb_dev::@releases : !llvm.ptr -> i64
      %rels = arith.subi %rel1, %rel0 : i64
      %many = arith.cmpi ugt, %nn, %c100 : i64
      %t1 = arith.cmpi eq, %touched, %nn : i64
      %t2 = arith.cmpi eq, %rels, %nn : i64
      %t3 = arith.cmpi eq, %nw, %c0 : i64
      %t12 = arith.andi %t1, %t2 : i1
      %t123 = arith.andi %t12, %t3 : i1
      %tok = arith.andi %t123, %many : i1
      %k16 = arith.constant 16 : i64
      %a15 = llvm.call @t_expect(%a14, %tok, %k16) : (i64, i1, i64) -> i64
      %root2 = llvm.call @bpt_flush(%tc, %c2, %c100) : (!llvm.ptr, i64, i64) -> i64
      %r2ok = arith.cmpi sgt, %root2, %c0 : i64
      %sd:2 = func.call @td_scan(%tc, %arr, %total, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
      %s1 = arith.cmpi eq, %sd#0, %total : i64
      %s2 = arith.cmpi eq, %sd#1, %c0 : i64
      %s12 = arith.andi %s1, %s2 : i1
      %sok = arith.andi %s12, %r2ok : i1
      %k17 = arith.constant 17 : i64
      %a16 = llvm.call @t_expect(%a15, %sok, %k17) : (i64, i1, i64) -> i64
      %errs = layout.load %dev, @tb_dev::@errors : !llvm.ptr -> i64
      %k18 = arith.constant 18 : i64
      %a17 = llvm.call @t_expect_eq(%a16, %errs, %c0, %k18) : (i64, i64, i64, i64) -> i64
      llvm.call @bpt_clear(%ta) : (!llvm.ptr) -> ()
      llvm.call @bpt_clear(%tb) : (!llvm.ptr) -> ()
      llvm.call @bpt_clear(%tc) : (!llvm.ptr) -> ()
      scf.yield %a17 : i64
    } else {
      scf.yield %c100 : i64
    }
    llvm.call @free(%arr) : (!llvm.ptr) -> ()
    llvm.call @free(%addrs) : (!llvm.ptr) -> ()
    scf.if %o1 {
      func.call @td_free(%dev) : (!llvm.ptr) -> ()
    }
    return %res : i64
  }

  // ---- test_store_bulk_remount ---------------------------------------------------

  // n keys base + i * step with oids oidbase + i.
  func.func private @sb_keys(%keys: !llvm.ptr, %oids: !llvm.ptr, %n: i64, %base: i64, %step: i64, %oidbase: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %d = arith.muli %i, %step : i64
      %k = arith.addi %base, %d : i64
      %o = arith.addi %oidbase, %i : i64
      %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %op = llvm.getelementptr %oids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k, %kp : i64, !llvm.ptr
      llvm.store %o, %op : i64, !llvm.ptr
    }
    return
  }

  // Keys found with their oids in shard 1, collection 9: misses.
  func.func private @sb_gets(%st: !llvm.ptr, %keys: !llvm.ptr, %oids: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %op = llvm.getelementptr %oids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %o = llvm.load %op : !llvm.ptr -> i64
      %g = llvm.call @coll_get(%st, %c1, %c9, %k) : (!llvm.ptr, i64, i64, i64) -> i64
      %ne = arith.cmpi ne, %g, %o : i64
      %one = arith.extui %ne : i1 to i64
      %b2 = arith.addi %bad, %one : i64
      scf.yield %b2 : i64
    }
    return %r : i64
  }

  func.func @test_store_bulk_remount() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c1000 = arith.constant 1000 : i64
    %c5000 = arith.constant 5000 : i64
    %c100000 = arith.constant 100000 : i64
    %c400000 = arith.constant 400000 : i64
    %ctot = arith.constant 106000 : i64
    %max = arith.constant -1 : i64
    %f = arith.constant false
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %fr = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %fr, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %kb = arith.muli %ctot, %c8 : i64
      %keys = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
      %oids = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
      %skeys = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
      %soids = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
      // The three key sets in key order: [0, 1000), 1000 + 3i, 400000 + i.
      %k1 = llvm.getelementptr %keys[%c1000] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o1 = llvm.getelementptr %oids[%c1000] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %c101000 = arith.constant 101000 : i64
      %k2 = llvm.getelementptr %keys[%c101000] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o2 = llvm.getelementptr %oids[%c101000] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      func.call @sb_keys(%keys, %oids, %c1000, %c0, %c1, %c7) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
      %ob1 = arith.addi %c1000, %c7 : i64
      func.call @sb_keys(%k1, %o1, %c100000, %c1000, %c3, %ob1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
      %ob2 = arith.addi %c101000, %c7 : i64
      func.call @sb_keys(%k2, %o2, %c5000, %c400000, %c1, %ob2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
      %l1 = llvm.call @coll_load(%st, %c1, %c9, %k1, %o1, %c100000) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %l2 = llvm.call @coll_load(%st, %c1, %c9, %keys, %oids, %c1000) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %l3 = llvm.call @coll_load(%st, %c1, %c9, %k2, %o2, %c5000) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %l4 = llvm.call @coll_load(%st, %c1, %c9, %k1, %o1, %c10) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %a1 = llvm.call @t_expect_eq(%a0, %l1, %c100000, %c2) : (i64, i64, i64, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %l2, %c1000, %c3) : (i64, i64, i64, i64) -> i64
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %l3, %c5000, %k4) : (i64, i64, i64, i64) -> i64
      %eexist = arith.constant -17 : i64
      %k5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect_eq(%a3, %l4, %eexist, %k5) : (i64, i64, i64, i64) -> i64
      %cm = llvm.call @store_commit(%st, %c1) : (!llvm.ptr, i64) -> i64
      %k6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect_eq(%a4, %cm, %c0, %k6) : (i64, i64, i64, i64) -> i64
      // Power loss after the commit; the mount walk verifies every node.
      %rm = llvm.call @stt_remount(%st, %f, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %a6 = llvm.call @t_expect_eq(%a5, %rm, %c0, %c7) : (i64, i64, i64, i64) -> i64
      %okm = arith.cmpi eq, %rm, %c0 : i64
      %res = scf.if %okm -> (i64) {
        %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %miss = func.call @sb_gets(%st2, %keys, %oids, %ctot) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        %a7 = llvm.call @t_expect_eq(%a6, %miss, %c0, %c8) : (i64, i64, i64, i64) -> i64
        %cap = arith.addi %ctot, %c1 : i64
        %ns = llvm.call @coll_scan(%st2, %c1, %c9, %c0, %max, %c0, %skeys, %soids, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %a8 = llvm.call @t_expect_eq(%a7, %ns, %ctot, %c9) : (i64, i64, i64, i64) -> i64
        %same = scf.for %i = %c0 to %ctot step %c1 iter_args(%acc = %t) -> (i1) : i64 {
          %p1 = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %p2 = llvm.getelementptr %skeys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %p3 = llvm.getelementptr %oids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %p4 = llvm.getelementptr %soids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v1 = llvm.load %p1 : !llvm.ptr -> i64
          %v2 = llvm.load %p2 : !llvm.ptr -> i64
          %v3 = llvm.load %p3 : !llvm.ptr -> i64
          %v4 = llvm.load %p4 : !llvm.ptr -> i64
          %e1 = arith.cmpi eq, %v1, %v2 : i64
          %e2 = arith.cmpi eq, %v3, %v4 : i64
          %e12 = arith.andi %e1, %e2 : i1
          %acc2 = arith.andi %acc, %e12 : i1
          scf.yield %acc2 : i1
        }
        %a9 = llvm.call @t_expect(%a8, %same, %c10) : (i64, i1, i64) -> i64
        %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
        %k11 = arith.constant 11 : i64
        %a10 = llvm.call @t_expect_eq(%a9, %u, %c0, %k11) : (i64, i64, i64, i64) -> i64
        scf.yield %a10 : i64
      } else {
        scf.yield %a6 : i64
      }
      llvm.call @free(%keys) : (!llvm.ptr) -> ()
      llvm.call @free(%oids) : (!llvm.ptr) -> ()
      llvm.call @free(%skeys) : (!llvm.ptr) -> ()
      llvm.call @free(%soids) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    }
    return %r : i64
  }

  // ---- test_bptree_par_bench ---------------------------------------------------

  // One bulk load of n records (1, i, 0) into a fresh tree on a fresh
  // device with the cutoffs pmin (nodes) and bmin (records), then a flush
  // with pmin2: (load ns, flush ns, dirty nodes before the flush), or a
  // negative load ns on any error.
  func.func private @pb_round(%n: i64, %pmin: i64, %bmin: i64, %pmin2: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // Slots: a batch-edit leaf holds at least 64 records here (half of a
    // full one), so n / 32 covers the leaves and the internal nodes.
    %c32 = arith.constant 32 : i64
    %q = arith.divui %n, %c32 : i64
    %cap = arith.addi %q, %c128 : i64
    %dev = func.call @td_new(%cap) : (i64) -> !llvm.ptr
    %recs = func.call @td_recs(%c1, %c0, %c1, %c0, %c0, %n, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %okd = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %okr = llvm.icmp "ne" %recs, %null : !llvm.ptr
    %ok = arith.andi %okd, %okr : i1
    %r:3 = scf.if %ok -> (i64, i64, i64) {
      func.call @td_tree(%dev, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %pmin, %t, @bpt_tree::@par_min : i64, !llvm.ptr
      layout.store %bmin, %t, @bpt_tree::@bulk_min : i64, !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %b = llvm.call @bpt_put_batch(%t, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %nodes = layout.load %t, @bpt_tree::@nodes : !llvm.ptr -> i64
      layout.store %pmin2, %t, @bpt_tree::@par_min : i64, !llvm.ptr
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %root = llvm.call @bpt_flush(%t, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %errs = layout.load %dev, @tb_dev::@errors : !llvm.ptr -> i64
      llvm.call @bpt_clear(%t) : (!llvm.ptr) -> ()
      %bok = arith.cmpi eq, %b, %n : i64
      %rok = arith.cmpi sgt, %root, %c0 : i64
      %eok = arith.cmpi eq, %errs, %c0 : i64
      %g1 = arith.andi %bok, %rok : i1
      %good = arith.andi %g1, %eok : i1
      %ld = arith.subi %t1, %t0 : i64
      %fl = arith.subi %t3, %t2 : i64
      %ldv = arith.select %good, %ld, %m1 : i64
      scf.yield %ldv, %fl, %nodes : i64, i64, i64
    } else {
      scf.yield %m1, %c0, %c0 : i64, i64, i64
    }
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    scf.if %okd {
      func.call @td_free(%dev) : (!llvm.ptr) -> ()
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // A gap batch of n records (2, i, 0) into the flushed tree at root on
  // device d (40000 keys (1, i, 0) and (3, i, 0)), loaded into a fresh
  // tree with the bulk cutoff bmin: ns, or -1 on an error.
  func.func private @pb_gap(%d: !llvm.ptr, %root: i64, %n: i64, %bmin: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %recs = func.call @td_recs(%c2, %c0, %c1, %c0, %c0, %n, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %recs, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      func.call @td_tree(%d, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %bmin, %t, @bpt_tree::@bulk_min : i64, !llvm.ptr
      %ld = llvm.call @bpt_load(%t, %root) : (!llvm.ptr, i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %b = llvm.call @bpt_put_batch(%t, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @bpt_clear(%t) : (!llvm.ptr) -> ()
      %bok = arith.cmpi eq, %b, %n : i64
      %lok = arith.cmpi eq, %ld, %c0 : i64
      %good = arith.andi %bok, %lok : i1
      %dt = arith.subi %t1, %t0 : i64
      %v = arith.select %good, %dt, %m1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %m1 : i64
    }
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Minimum of two round times; -1 (an error) stays.
  func.func private @pb_min(%a: i64, %b: i64) -> i64 {
    %m1 = arith.constant -1 : i64
    %bad = arith.cmpi eq, %b, %m1 : i64
    %abad = arith.cmpi eq, %a, %m1 : i64
    %eb = arith.ori %bad, %abad : i1
    %mn = arith.minui %a, %b : i64
    %r = arith.select %eb, %m1, %mn : i64
    return %r : i64
  }

  func.func private @pb_say(%v: i64) {
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    return
  }

  func.func @test_bptree_par_bench() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,store,viommu", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %c20000 = arith.constant 20000 : i64
    %m1 = arith.constant -1 : i64
    %huge = arith.constant 4611686018427387904 : i64
    // Minimum of no rounds yet (an error, -1, stays sticky).
    %inf = arith.constant 9223372036854775807 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %mbig = llvm.mlir.addressof @m_big : !llvm.ptr
    %msmall = llvm.mlir.addressof @m_small : !llvm.ptr
    // Bulk loads and flushes of L = 8 .. 512 leaves' worth.
    %e1:2 = scf.while (%l = %c8, %err = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ule, %l, %c512 : i64
      scf.condition(%more) %l, %err : i64, i64
    } do {
    ^bb0(%l2: i64, %err2: i64):
      %n = arith.muli %l2, %c128 : i64
      %m:6 = scf.for %k = %c0 to %c5 step %c1 iter_args(%fs = %inf, %fp = %inf, %bs = %inf, %bp = %inf, %be = %inf, %nd = %c0) -> (i64, i64, i64, i64, i64, i64) : i64 {
        // Serial: build and flush in the caller.
        %s:3 = func.call @pb_round(%n, %huge, %c1, %huge) : (i64, i64, i64, i64) -> (i64, i64, i64)
        // Parallel: both as parallel loops.
        %p:3 = func.call @pb_round(%n, %c1, %c1, %c1) : (i64, i64, i64, i64) -> (i64, i64, i64)
        // The batch edit (no bulk load), flushed in parallel.
        %e:3 = func.call @pb_round(%n, %c1, %huge, %c1) : (i64, i64, i64, i64) -> (i64, i64, i64)
        %fs2 = func.call @pb_min(%fs, %s#1) : (i64, i64) -> i64
        %fp2 = func.call @pb_min(%fp, %p#1) : (i64, i64) -> i64
        %bs2 = func.call @pb_min(%bs, %s#0) : (i64, i64) -> i64
        %bp2 = func.call @pb_min(%bp, %p#0) : (i64, i64) -> i64
        %be2 = func.call @pb_min(%be, %e#0) : (i64, i64) -> i64
        scf.yield %fs2, %fp2, %bs2, %bp2, %be2, %p#2 : i64, i64, i64, i64, i64, i64
      }
      llvm.call @puts(%mbig) : (!llvm.ptr) -> ()
      llvm.call @putu64(%l2) : (i64) -> ()
      func.call @pb_say(%m#5) : (i64) -> ()
      func.call @pb_say(%m#0) : (i64) -> ()
      func.call @pb_say(%m#1) : (i64) -> ()
      func.call @pb_say(%m#2) : (i64) -> ()
      func.call @pb_say(%m#3) : (i64) -> ()
      func.call @pb_say(%m#4) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
      %b1 = arith.cmpi eq, %m#2, %m1 : i64
      %b2 = arith.cmpi eq, %m#3, %m1 : i64
      %b3 = arith.cmpi eq, %m#4, %m1 : i64
      %b12 = arith.ori %b1, %b2 : i1
      %bad = arith.ori %b12, %b3 : i1
      %one = arith.extui %bad : i1 to i64
      %err3 = arith.addi %err2, %one : i64
      %l3 = arith.muli %l2, %c2 : i64
      scf.yield %l3, %err3 : i64, i64
    }
    // Gap batches into a flushed 40000-key tree.
    %tsz = layout.size @bpt_tree
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %capd = arith.constant 4096 : i64
    %dev = func.call @td_new(%capd) : (i64) -> !llvm.ptr
    %okd = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %e2 = scf.if %okd -> (i64) {
      func.call @td_tree(%dev, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      %ra = func.call @td_recs(%c1, %c0, %c1, %c0, %c0, %c20000, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %rb = func.call @td_recs(%c3, %c0, %c1, %c0, %c0, %c20000, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      %ba = llvm.call @bpt_put_batch(%t, %ra, %c20000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %bb = llvm.call @bpt_put_batch(%t, %rb, %c20000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @free(%ra) : (!llvm.ptr) -> ()
      llvm.call @free(%rb) : (!llvm.ptr) -> ()
      %root = llvm.call @bpt_flush(%t, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      llvm.call @bpt_clear(%t) : (!llvm.ptr) -> ()
      %rok = arith.cmpi sgt, %root, %c0 : i64
      %bok1 = arith.cmpi eq, %ba, %c20000 : i64
      %bok2 = arith.cmpi eq, %bb, %c20000 : i64
      %bk = arith.andi %bok1, %bok2 : i1
      %base = arith.andi %rok, %bk : i1
      %x = scf.if %base -> (i64) {
        %y:2 = scf.while (%n = %c16, %err = %c0) : (i64, i64) -> (i64, i64) {
          %more = arith.cmpi ule, %n, %c1024 : i64
          scf.condition(%more) %n, %err : i64, i64
        } do {
        ^bb0(%n2: i64, %err2: i64):
          %mm:2 = scf.for %k = %c0 to %c5 step %c1 iter_args(%bk2 = %inf, %ed = %inf) -> (i64, i64) : i64 {
            %tb = func.call @pb_gap(%dev, %root, %n2, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
            %te = func.call @pb_gap(%dev, %root, %n2, %huge) : (!llvm.ptr, i64, i64, i64) -> i64
            %b3 = func.call @pb_min(%bk2, %tb) : (i64, i64) -> i64
            %e3 = func.call @pb_min(%ed, %te) : (i64, i64) -> i64
            scf.yield %b3, %e3 : i64, i64
          }
          llvm.call @puts(%msmall) : (!llvm.ptr) -> ()
          llvm.call @putu64(%n2) : (i64) -> ()
          func.call @pb_say(%mm#0) : (i64) -> ()
          func.call @pb_say(%mm#1) : (i64) -> ()
          llvm.call @putc(%nl) : (i8) -> ()
          %x1 = arith.cmpi eq, %mm#0, %m1 : i64
          %x2 = arith.cmpi eq, %mm#1, %m1 : i64
          %xb = arith.ori %x1, %x2 : i1
          %one = arith.extui %xb : i1 to i64
          %err3 = arith.addi %err2, %one : i64
          %n3 = arith.muli %n2, %c2 : i64
          scf.yield %n3, %err3 : i64, i64
        }
        scf.yield %y#1 : i64
      } else {
        scf.yield %c1 : i64
      }
      // Device errors are not checked here: every round loads the same
      // root and releases the path it rebuilds again.
      func.call @td_free(%dev) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %c1 : i64
    }
    %a0 = llvm.call @t_expect_eq(%c0, %e1#1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %a1 = llvm.call @t_expect_eq(%a0, %e2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    return %a1 : i64
  }
  // ns per op of n bpt_get calls (key (1, f(i), k2)): f = i * dense +
  // mix64(i) * (1 - dense); found keys counted into *hits.
  func.func private @lb_gets(%t: !llvm.ptr, %n: i64, %rnd: i64, %k2: i64, %hits: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %vb = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    // Probes in a permuted order: index (i * 7919) mod n.
    %p = arith.constant 7919 : i64
    %h = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ip = arith.muli %i, %p : i64
      %j = arith.remui %ip, %n : i64
      %f = func.call @lb_key(%j, %rnd) : (i64, i64) -> i64
      %g = llvm.call @bpt_get(%t, %c1, %f, %k2, %vb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a = arith.addi %acc, %g : i64
      scf.yield %a : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    llvm.store %h, %hits : i64, !llvm.ptr
    %d = arith.subi %t1, %t0 : i64
    %r = arith.divui %d, %n : i64
    return %r : i64
  }
  func.func private @lb_key(%i: i64, %rnd: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m = llvm.call @mix64(%i) : (i64) -> i64
    %isr = arith.cmpi ne, %rnd, %c0 : i64
    %r = arith.select %isr, %m, %i : i64
    return %r : i64
  }

  // test_bptree_lookup_bench: in-node search cost.  A resident tree of
  // 40000 word keys (1, i, 0) (dense: long shared prefixes) or (1,
  // mix64(i), 0) (random), inserted one by one in that order, then 40000
  // lookups of present keys in a permuted order and 40000 of absent ones
  // (k2 = 1), minimum of 5 rounds; prints insert, hit and miss ns per op.
  func.func @test_bptree_lookup_bench() -> i64 attributes {test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %n = arith.constant 40000 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %mlook = llvm.mlir.addressof @m_look : !llvm.ptr
    %tsz = layout.size @bpt_tree
    %t = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vb = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %capd = arith.constant 16 : i64
    %dev = func.call @td_new(%capd) : (i64) -> !llvm.ptr
    %okd = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %res = scf.if %okd -> (i64) {
      %err = scf.for %rnd = %c0 to %c2 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %m:4 = scf.for %k = %c0 to %c5 step %c1 iter_args(%ti = %inf, %th = %inf, %tm = %inf, %bad = %c0) -> (i64, i64, i64, i64) : i64 {
          func.call @td_tree(%dev, %t) : (!llvm.ptr, !llvm.ptr) -> ()
          %t0 = llvm.call @monotonic_ns() : () -> i64
          %pe = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
            %f = func.call @lb_key(%i, %rnd) : (i64, i64) -> i64
            llvm.store %f, %vb : i64, !llvm.ptr
            %p = llvm.call @bpt_put(%t, %c1, %f, %c0, %vb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
            %a = arith.ori %acc, %p : i64
            scf.yield %a : i64
          }
          %t1 = llvm.call @monotonic_ns() : () -> i64
          %di = arith.subi %t1, %t0 : i64
          %ins = arith.divui %di, %n : i64
          %hit = func.call @lb_gets(%t, %n, %rnd, %c0, %hp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          %nh = llvm.load %hp : !llvm.ptr -> i64
          %miss = func.call @lb_gets(%t, %n, %rnd, %c1, %hp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          %nm = llvm.load %hp : !llvm.ptr -> i64
          llvm.call @bpt_clear(%t) : (!llvm.ptr) -> ()
          %okh = arith.cmpi eq, %nh, %n : i64
          %okm = arith.cmpi eq, %nm, %c0 : i64
          %okp = arith.cmpi eq, %pe, %c0 : i64
          %o1 = arith.andi %okh, %okm : i1
          %o2 = arith.andi %o1, %okp : i1
          %b1 = arith.extui %o2 : i1 to i64
          %b2 = arith.xori %b1, %c1 : i64
          %bad2 = arith.ori %bad, %b2 : i64
          %ti2 = arith.minui %ti, %ins : i64
          %th2 = arith.minui %th, %hit : i64
          %tm2 = arith.minui %tm, %miss : i64
          scf.yield %ti2, %th2, %tm2, %bad2 : i64, i64, i64, i64
        }
        llvm.call @puts(%mlook) : (!llvm.ptr) -> ()
        llvm.call @putu64(%n) : (i64) -> ()
        func.call @pb_say(%rnd) : (i64) -> ()
        func.call @pb_say(%m#0) : (i64) -> ()
        func.call @pb_say(%m#1) : (i64) -> ()
        func.call @pb_say(%m#2) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
        %e2 = arith.ori %e, %m#3 : i64
        scf.yield %e2 : i64
      }
      func.call @td_free(%dev) : (!llvm.ptr) -> ()
      scf.yield %err : i64
    } else {
      scf.yield %c1 : i64
    }
    %a0 = llvm.call @t_expect_eq(%c0, %res, %c0, %c1) : (i64, i64, i64, i64) -> i64
    return %a0 : i64
  }
}
