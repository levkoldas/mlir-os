// Helpers shared by the store tests (no tests here).
//
//   stt_byte(seed, kind, i) -> byte i of the deterministic content
//       (seed, kind): kind 0 pseudo-random (incompressible), 1 runs of
//       128-byte repeats (LZ4-compressible), 2 sparse (mostly zero)
//   stt_fill(buf, off, len, seed, kind)   bytes [off, off + len) into buf
//   stt_check(buf, off, len, seed, kind) -> 0 | first mismatch index + 1
//   stt_disk(serial) -> block device | null
//   stt_fresh(dev, shards, pmoff, pmlen, out) -> 0 | err   format + mount
//   stt_remount(st, sync, out) -> 0 | err   unmount (sync or simulated
//       power loss) and mount the same device again
//   stt_say(msg, v)                        puts msg, putu64 v, newline
//   stt_refcheck(st, nout) -> number of extents whose refcount differs from
//       the chunk versions (live and history, every object tree) and the
//       dictionary registry entries (store/dict.mlir) naming
//       them, plus names of missing extents; *nout = extents in the
//       tables (all shards).  Walks the RAM trees under each shard lock.
module {
  llvm.func @mix64(i64) -> i64
  llvm.func @blk_find(!llvm.ptr) -> !llvm.ptr
  llvm.func @store_format(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @store_mount(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @store_shards(!llvm.ptr) -> i64

  func.func @stt_byte(%seed: i64, %kind: i64, %i: i64) -> i8 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c511 = arith.constant 511 : i64
    %golden = arith.constant -7046029254386353131 : i64
    %j = arith.shrui %i, %c3 : i64
    %ki = arith.index_cast %kind : i64 to index
    %w = scf.index_switch %ki -> i64
    case 1 {
      %r = arith.shrui %j, %c4 : i64
      %x = arith.addi %seed, %r : i64
      %m = llvm.call @mix64(%x) : (i64) -> i64
      scf.yield %m : i64
    }
    case 2 {
      %low = arith.andi %j, %c511 : i64
      %hit = arith.cmpi eq, %low, %c0 : i64
      %x = arith.addi %seed, %j : i64
      %m = llvm.call @mix64(%x) : (i64) -> i64
      %v = arith.select %hit, %m, %c0 : i64
      scf.yield %v : i64
    }
    default {
      %g = arith.muli %j, %golden : i64
      %x = arith.xori %seed, %g : i64
      %m = llvm.call @mix64(%x) : (i64) -> i64
      scf.yield %m : i64
    }
    %b = arith.andi %i, %c7 : i64
    %sh = arith.shli %b, %c3 : i64
    %v = arith.shrui %w, %sh : i64
    %r = arith.trunci %v : i64 to i8
    return %r : i8
  }
  func.func @stt_fill(%buf: !llvm.ptr, %off: i64, %len: i64, %seed: i64, %kind: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %len step %c1 : i64 {
      %a = arith.addi %off, %i : i64
      %b = func.call @stt_byte(%seed, %kind, %a) : (i64, i64, i64) -> i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    return
  }
  func.func @stt_check(%buf: !llvm.ptr, %off: i64, %len: i64, %seed: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %len step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %bad, %c0 : i64
      %b2 = scf.if %ok -> (i64) {
        %a = arith.addi %off, %i : i64
        %want = func.call @stt_byte(%seed, %kind, %a) : (i64, i64, i64) -> i8
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %got = llvm.load %p : !llvm.ptr -> i8
        %eq = arith.cmpi eq, %got, %want : i8
        %i1 = arith.addi %i, %c1 : i64
        %x = arith.select %eq, %c0, %i1 : i64
        scf.yield %x : i64
      } else {
        scf.yield %bad : i64
      }
      scf.yield %b2 : i64
    }
    return %r : i64
  }
  func.func @stt_disk(%serial: !llvm.ptr) -> !llvm.ptr {
    %d = llvm.call @blk_find(%serial) : (!llvm.ptr) -> !llvm.ptr
    return %d : !llvm.ptr
  }
  func.func @stt_fresh(%dev: !llvm.ptr, %shards: i64, %pmoff: i64, %pmlen: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %f = llvm.call @store_format(%dev, %shards, %pmoff, %pmlen) : (!llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %f, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %m = llvm.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %m : i64
    } else {
      scf.yield %f : i64
    }
    return %r : i64
  }
  func.func @stt_remount(%st: !llvm.ptr, %sync: i1, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %dev = layout.load %st, @store::@dev : !llvm.ptr -> !llvm.ptr
    %u = llvm.call @store_unmount(%st, %sync) : (!llvm.ptr, i1) -> i64
    %ok = arith.cmpi eq, %u, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %m = llvm.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %m : i64
    } else {
      scf.yield %u : i64
    }
    return %r : i64
  }
  func.func @stt_say(%msg: !llvm.ptr, %v: i64) {
    %nl = arith.constant 10 : i8
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // ---- reference audit ----------------------------------------------------------
  // Context: @stt_rc (guest/layout/store_test.mlir).
  func.func private @rc_add(%cx: !llvm.ptr, %eid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = layout.load %cx, @stt_rc::@map : !llvm.ptr -> !llvm.ptr
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %v : i64, !llvm.ptr
    %g = llvm.call @hm_get(%m, %eid, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %n = llvm.load %v : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    %p = llvm.call @hm_put(%m, %eid, %n1) : (!llvm.ptr, i64, i64) -> i64
    // hm_put returns 0 for a new key: one more named extent.
    %new = arith.cmpi eq, %p, %c0 : i64
    %d = arith.extui %new : i1 to i64
    %k = layout.load %cx, @stt_rc::@named : !llvm.ptr -> i64
    %k1 = arith.addi %k, %d : i64
    layout.store %k1, %cx, @stt_rc::@named : i64, !llvm.ptr
    return
  }
  // Object-tree entry: chunk versions (key word 1 in [1, 2^63)) name their
  // base and delta extents.
  func.func private @rc_obj(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %lk = arith.constant -9223372036854775808 : i64
    %k1 = layout.load %k, @okey::@k1 : !llvm.ptr -> i64
    %nz = arith.cmpi ne, %k1, %c0 : i64
    %below = arith.cmpi ult, %k1, %lk : i64
    %chunk = arith.andi %nz, %below : i1
    scf.if %chunk {
      %base = layout.load %v, @chunk_val::@base : !llvm.ptr -> i64
      %delta = layout.load %v, @chunk_val::@delta : !llvm.ptr -> i64
      %hb = arith.cmpi ne, %base, %c0 : i64
      scf.if %hb {
        func.call @rc_add(%cx, %base) : (!llvm.ptr, i64) -> ()
      }
      %hd = arith.cmpi ne, %delta, %c0 : i64
      scf.if %hd {
        func.call @rc_add(%cx, %delta) : (!llvm.ptr, i64) -> ()
      }
    }
    return %c0 : i64
  }
  // Dictionary registry entry (store/dict.mlir): the live entry names its
  // pinned extent.
  func.func private @rc_dict(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %live = arith.constant -1 : i64
    %death = layout.load %k, @coll_key::@sub : !llvm.ptr -> i64
    %islive = arith.cmpi eq, %death, %live : i64
    scf.if %islive {
      %eid = layout.load %v, @coll_val::@oid : !llvm.ptr -> i64
      func.call @rc_add(%cx, %eid) : (!llvm.ptr, i64) -> ()
    }
    return %c0 : i64
  }
  // Extent-table entry: refcount against the names counted.
  func.func private @rc_ext(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = layout.load %cx, @stt_rc::@map : !llvm.ptr -> !llvm.ptr
    %eid = layout.load %k, @okey::@k0 : !llvm.ptr -> i64
    %refs = layout.load %v, @extent::@refs : !llvm.ptr -> i64
    %cnt = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %cnt : i64, !llvm.ptr
    %g = llvm.call @hm_get(%m, %eid, %cnt) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %n = llvm.load %cnt : !llvm.ptr -> i64
    %same = arith.cmpi eq, %n, %refs : i64
    %named = arith.cmpi ne, %g, %c0 : i64
    %t = arith.constant true
    %mis = arith.xori %same, %t : i1
    %mi = arith.extui %mis : i1 to i64
    %mm = arith.extui %named : i1 to i64
    %e = layout.load %cx, @stt_rc::@mismatches : !llvm.ptr -> i64
    %e1 = arith.addi %e, %mi : i64
    layout.store %e1, %cx, @stt_rc::@mismatches : i64, !llvm.ptr
    %x = layout.load %cx, @stt_rc::@extents : !llvm.ptr -> i64
    %x1 = arith.addi %x, %c1 : i64
    layout.store %x1, %cx, @stt_rc::@extents : i64, !llvm.ptr
    %y = layout.load %cx, @stt_rc::@matched : !llvm.ptr -> i64
    %y1 = arith.addi %y, %mm : i64
    layout.store %y1, %cx, @stt_rc::@matched : i64, !llvm.ptr
    return %c0 : i64
  }
  // Composite reference entry (store/cdc.mlir): one reference on its piece.
  func.func private @rc_comp(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %pid = llvm.load %v : !llvm.ptr -> i64
    func.call @rc_add(%cx, %pid) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  }
  func.func @stt_refcheck(%st: !llvm.ptr, %nout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %cmax = arith.constant -1 : i64
    %n = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
    %fop = work.fn_addr @rc_obj
    %fep = work.fn_addr @rc_ext
    %rcsz = layout.size @stt_rc
    %cx = llvm.alloca %rcsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%bad = %c0, %ext = %c0) -> (i64, i64) : i64 {
      %m = llvm.call @hm_create(%c256) : (i64) -> !llvm.ptr
      layout.store %m, %cx, @stt_rc::@map : !llvm.ptr, !llvm.ptr
      layout.store %c0, %cx, @stt_rc::@mismatches : i64, !llvm.ptr
      layout.store %c0, %cx, @stt_rc::@extents : i64, !llvm.ptr
      layout.store %c0, %cx, @stt_rc::@matched : i64, !llvm.ptr
      layout.store %c0, %cx, @stt_rc::@named : i64, !llvm.ptr
      %sh = layout.load %st, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %ti0 = layout.constant @TREE_OBJ
      %t0 = layout.addr %sh, @shard::@trees[%ti0] : !llvm.ptr
      %ti1 = layout.constant @TREE_EXT
      %t1 = layout.addr %sh, @shard::@trees[%ti1] : !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %a = llvm.call @bpt_scan(%t0, %c0, %c0, %c0, %cmax, %cmax, %cmax, %fop, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %first = arith.cmpi eq, %i, %c0 : i64
      scf.if %first {
        %ti2 = layout.constant @TREE_COLL
        %t2 = layout.addr %sh, @shard::@trees[%ti2] : !llvm.ptr
        %kd = layout.constant @DICT_COLL
        %fdp = work.fn_addr @rc_dict
        %dsc = llvm.call @bpt_scan(%t2, %kd, %c0, %c0, %kd, %cmax, %cmax, %fdp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      }
      %tis = layout.constant @TREE_SIDX
      %ts = layout.addr %sh, @shard::@trees[%tis] : !llvm.ptr
      %kci = layout.constant @COMP_IDX
      %fcp = work.fn_addr @rc_comp
      %csc = llvm.call @bpt_scan(%ts, %kci, %c0, %c0, %kci, %cmax, %cmax, %fcp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %b = llvm.call @bpt_scan(%t1, %c0, %c0, %c0, %cmax, %cmax, %cmax, %fep, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %mis = layout.load %cx, @stt_rc::@mismatches : !llvm.ptr -> i64
      %ne = layout.load %cx, @stt_rc::@extents : !llvm.ptr -> i64
      %matched = layout.load %cx, @stt_rc::@matched : !llvm.ptr -> i64
      // Named extents missing from the table.
      %named = layout.load %cx, @stt_rc::@named : !llvm.ptr -> i64
      %missing = arith.subi %named, %matched : i64
      llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
      %b1 = arith.addi %bad, %mis : i64
      %b2 = arith.addi %b1, %missing : i64
      %e2 = arith.addi %ext, %ne : i64
      scf.yield %b2, %e2 : i64, i64
    }
    llvm.store %res#1, %nout : i64, !llvm.ptr
    return %res#0 : i64
  }
}
