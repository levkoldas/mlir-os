// Background content-defined deduplication (spec §34.5).
//
// Write-time deduplication shares whole 64 KiB chunks whose fingerprints
// and bytes match (store/object.mlir).  Bytes that recur at shifted
// offsets (backups, versions of a file with an insertion) never form equal
// fixed chunks; content-defined chunking finds them.  Objects queued with
// obj_cdc_mark are processed in the background once cold (maintenance
// task, st_cdc_maint), or at once by store_cdc_dedup:
//
//   1. each chunk's decoded bytes are cut into pieces by FastCDC (Xia et
//      al., USENIX ATC 2016; lib/hash/fastcdc.mlir) with bounds
//      @CDC_MIN/@CDC_NORMAL/@CDC_MAX, so cut points follow the content
//      and survive shifts;
//   2. each piece's BLAKE3-128 fingerprint (keyed on an encrypted volume,
//      store/crypt.mlir st_fp) is looked up in the shard's
//      persistent candidate index (@FP_IDX, store/store_log.mlir); a
//      candidate of the same length whose decoded bytes compare equal
//      (memcmp: the fingerprint only nominates) is shared, as is an equal
//      earlier piece of the same chunk;
//   (steps 1-2, with the decode, run for every chunk of a round of
//   @CDC_ROUND as parallel tasks without the shard lock, each into its own
//   plan; the rounds' plans are then installed one at a time in chunk
//   order, and a new piece equal to one an earlier chunk of the round
//   created is shared with it then, as the serial pass would have found it
//   in the index)
//   3. the chunk becomes a composite extent (@CODEC_COMPOSITE) even when
//      nothing matched yet (the first copy of backup-like data establishes
//      the pieces later copies find): its stored bytes are
//      the list of @cdc_ref slices (piece id, offset, length) and each new
//      piece is an ordinary compressed (and, on an encrypted volume,
//      sealed) extent indexed under its own fingerprint, so later chunks
//      and later objects find it.  The composite keeps the chunk's
//      fingerprint, so whole-chunk deduplication still finds it.
//
// References.  A composite holds one reference per list entry on its piece
// extent, recorded as (@COMP_IDX, composite id, slot) -> piece id in the
// shard's index tree, in the same commit as the composite: the
// fingerprint, location and reference metadata of a shared piece are
// written once (the GogetaFS lesson, Peng et al. FAST 2025: no second,
// separately persisted mapping).  Dropping a composite (store_log.mlir
// ext_forget) releases them (st_cdc_release).  The conversion installs the
// composite as the chunk's live version under the shard lock after
// checking the chunk did not change since it was read (otherwise it is
// skipped); a snapshot that sees the old version keeps it (install_chunk).
// Reads assemble a composite from its pieces (cdc_assemble, called by
// extent.mlir); the cleaner relocates a composite's list unchanged and
// never recompresses or seals it (it holds ids, not data); a composite is
// never shared into another shard (its piece ids are shard-local): such a
// clone copies the chunk (object.mlir, -EXDEV).
//
// API (st = mounted store):
//   obj_cdc_mark(st, oid) -> 0 | err        queue oid for the background pass
//   store_cdc_dedup(st, oid) -> bytes now shared | err, committed (byte
//       objects only: a typed asset, whose chunks are larger than the
//       @CDC_PIECES pieces of one chunk can describe, is -EINVAL)
//   st_cdc_pending(st) -> i1                some queue may hold entries
//   st_cdc_maint(st)                        maintenance: queued cold objects
//   ext_composite(desc) -> i1
//   cdc_assemble(st, shard, list, n, dst, llen) -> 0 | -EBADMSG | err
//   st_cdc_release(sh, ceid)                shard locked: drop the pieces
// st_cdc_maint processes every shard's queue as its own task.
// Complexity: per chunk O(L) for the cut and the fingerprints of L bytes,
// one O(log n) index probe and at most one decode and compare per piece,
// on P CPUs; the in-round sharing O(pieces x round pieces) comparisons of
// fingerprints per chunk; a composite read decodes its (at most
// @CDC_PIECES) pieces, each cached.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_now(!llvm.ptr) -> i64
  llvm.func @st_cold_age(!llvm.ptr) -> i64
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_ext_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_ext_ref(!llvm.ptr, i64, i64) -> i64
  llvm.func @st_ext_add(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_fp_find(!llvm.ptr, i64) -> i64
  llvm.func @st_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_mirror_on(!llvm.ptr) -> i1
  llvm.func @st_crypt_on(!llvm.ptr) -> i1
  llvm.func @st_seal(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @extent_load(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_fp(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @extent_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @extent_incompressible(!llvm.ptr, i64) -> i1
  llvm.func @ext_inline(!llvm.ptr) -> i1
  llvm.func @install_chunk(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @sidx_put_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sidx_del_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sidx_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @fastcdc_cut(!llvm.ptr, i64, i64, i64, i64) -> i64

  func.func @ext_composite(%d: !llvm.ptr) -> i1 {
    %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
    %km = layout.constant @EXT_CODEC_MASK
    %id = arith.andi %cc, %km : i64
    %kc = layout.constant @CODEC_COMPOSITE
    %r = arith.cmpi eq, %id, %kc : i64
    return %r : i1
  }
  func.func private @sidx_tree(%sh: !llvm.ptr) -> !llvm.ptr {
    %ti = layout.constant @TREE_SIDX
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    return %t : !llvm.ptr
  }
  func.func private @otree(%sh: !llvm.ptr) -> !llvm.ptr {
    %ti = layout.constant @TREE_OBJ
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    return %t : !llvm.ptr
  }

  // ---- reads -----------------------------------------------------------------
  func.func @cdc_assemble(%s: !llvm.ptr, %shard: i64, %list: !llvm.ptr, %n: i64, %dst: !llvm.ptr, %llen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c65536 = arith.constant 65536 : i64
    %ebad = arith.constant -74 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
    %nref = arith.shrui %n, %c4 : i64
    %tmp = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %esz = layout.size @extent
    %pd = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %notmp = llvm.icmp "eq" %tmp, %null : !llvm.ptr
    %r = scf.if %notmp -> (i64) {
      scf.yield %enomem : i64
    } else {
      %c1 = arith.constant 1 : i64
      %res:2 = scf.for %j = %c0 to %nref step %c1 iter_args(%pos = %c0, %err = %c0) -> (i64, i64) : i64 {
        %ok = arith.cmpi eq, %err, %c0 : i64
        %o:2 = scf.if %ok -> (i64, i64) {
          %ro = arith.muli %j, %c16 : i64
          %rp = llvm.getelementptr %list[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %eid = layout.load %rp, @cdc_ref::@eid : !llvm.ptr -> i64
          %off32 = layout.load %rp, @cdc_ref::@off : !llvm.ptr -> i32
          %len32 = layout.load %rp, @cdc_ref::@len : !llvm.ptr -> i32
          %off = arith.extui %off32 : i32 to i64
          %len = arith.extui %len32 : i32 to i64
          llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
          %g = llvm.call @st_ext_get(%sh, %eid, %pd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
          %found = arith.cmpi sgt, %g, %c0 : i64
          %x:2 = scf.if %found -> (i64, i64) {
            %l = llvm.call @extent_load(%s, %shard, %eid, %pd, %tmp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
            %end = arith.addi %off, %len : i64
            %fits0 = arith.cmpi ule, %end, %l : i64
            %lok = arith.cmpi sge, %l, %c0 : i64
            %npos = arith.addi %pos, %len : i64
            %fits1 = arith.cmpi ule, %npos, %llen : i64
            %f01 = arith.andi %fits0, %fits1 : i1
            %fits = arith.andi %f01, %lok : i1
            %y:2 = scf.if %fits -> (i64, i64) {
              %dp = llvm.getelementptr %dst[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %sp = llvm.getelementptr %tmp[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %m = llvm.call @memcpy(%dp, %sp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              scf.yield %npos, %c0 : i64, i64
            } else {
              %e = arith.select %lok, %ebad, %l : i64
              scf.yield %pos, %e : i64, i64
            }
            scf.yield %y#0, %y#1 : i64, i64
          } else {
            %gbad = arith.cmpi slt, %g, %c0 : i64
            %e = arith.select %gbad, %g, %ebad : i64
            scf.yield %pos, %e : i64, i64
          }
          scf.yield %x#0, %x#1 : i64, i64
        } else {
          scf.yield %pos, %err : i64, i64
        }
        scf.yield %o#0, %o#1 : i64, i64
      }
      llvm.call @free(%tmp) : (!llvm.ptr) -> ()
      %full = arith.cmpi eq, %res#0, %llen : i64
      %e2 = arith.select %full, %c0, %ebad : i64
      %bad = arith.cmpi ne, %res#1, %c0 : i64
      %e3 = arith.select %bad, %res#1, %e2 : i64
      scf.yield %e3 : i64
    }
    return %r : i64
  }

  // ---- references ------------------------------------------------------------
  // bpt_scan callback: appends the piece id (value) to cx {buf, n, cap}.
  func.func private @cb_piece(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %buf = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %cap = llvm.load %cp : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %cap : i64
    %r = scf.if %room -> (i64) {
      %pid = llvm.load %v : !llvm.ptr -> i64
      %pp = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %pid, %pp : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %np : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %enospc : i64
    }
    return %r : i64
  }
  func.func @st_cdc_release(%sh: !llvm.ptr, %ceid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %kci = layout.constant @COMP_IDX
    %t = func.call @sidx_tree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %cap = layout.constant @CDC_PIECES
    %ids = llvm.alloca %cap x i64 : (i64) -> !llvm.ptr
    %cx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %ids, %cx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %np : i64, !llvm.ptr
    llvm.store %cap, %cp : i64, !llvm.ptr
    %fp = work.fn_addr @cb_piece
    %sc = llvm.call @bpt_scan(%t, %kci, %ceid, %c0, %kci, %ceid, %cm1, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %n = llvm.load %np : !llvm.ptr -> i64
    scf.for %j = %c0 to %n step %c1 : i64 {
      %d = llvm.call @bpt_del(%t, %kci, %ceid, %j) : (!llvm.ptr, i64, i64, i64) -> i64
      %pp = llvm.getelementptr %ids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pid = llvm.load %pp : !llvm.ptr -> i64
      %x = llvm.call @st_ext_ref(%sh, %pid, %cm1) : (!llvm.ptr, i64, i64) -> i64
    }
    layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    return
  }

  // ---- conversion ------------------------------------------------------------
  // Appends n bytes (and the mirror copy) for descriptor d: 0 | err.
  func.func private @put_bytes(%s: !llvm.ptr, %sh: !llvm.ptr, %b: !llvm.ptr, %n: i64, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %kc = layout.constant @PLACE_COLD
    %a = llvm.call @st_append(%sh, %kc, %b, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %aok = arith.cmpi sgt, %a, %c0 : i64
    %r = scf.if %aok -> (i64) {
      layout.store %a, %d, @extent::@lba : i64, !llvm.ptr
      %mon = llvm.call @st_mirror_on(%s) : (!llvm.ptr) -> i1
      %m = scf.if %mon -> (i64) {
        %km = layout.constant @PLACE_MIRROR
        %x = llvm.call @st_append(%sh, %km, %b, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %mok = arith.cmpi sge, %m, %c0 : i64
      %mm = arith.select %mok, %m, %c0 : i64
      layout.store %mm, %d, @extent::@mirror : i64, !llvm.ptr
      %e = arith.select %mok, %c0, %m : i64
      scf.yield %e : i64
    } else {
      scf.yield %a : i64
    }
    return %r : i64
  }
  // Fills a new extent descriptor (stored bytes b[0, n), logical llen).
  func.func private @fill_desc(%d: !llvm.ptr, %b: !llvm.ptr, %n: i64, %llen: i64, %codec: i64, %fp0: i64, %fp1: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %z32 = arith.constant 0 : i32
    %crc = algo.crc crc32c %z32, %b, %n
    %crc64 = arith.extui %crc : i32 to i64
    %ch = arith.shli %crc64, %c32 : i64
    %cw = arith.ori %codec, %ch : i64
    %lh = arith.shli %llen, %c32 : i64
    %sz = arith.ori %n, %lh : i64
    layout.store %sz, %d, @extent::@sizes : i64, !llvm.ptr
    layout.store %cw, %d, @extent::@codec : i64, !llvm.ptr
    layout.store %c1, %d, @extent::@refs : i64, !llvm.ptr
    layout.store %now, %d, @extent::@birth : i64, !llvm.ptr
    layout.store %fp0, %d, @extent::@fp[%c0] : i64, !llvm.ptr
    layout.store %fp1, %d, @extent::@fp[%c1] : i64, !llvm.ptr
    return
  }
  func.func private @piece_at(%ps: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %psz = layout.size @cdc_piece
    %o = arith.muli %j, %psz : i64
    %p = llvm.getelementptr %ps[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @free_pieces(%ps: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    scf.for %j = %c0 to %n step %c1 : i64 {
      %p = func.call @piece_at(%ps, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %b = layout.load %p, @cdc_piece::@buf : !llvm.ptr -> !llvm.ptr
      %h = llvm.icmp "ne" %b, %null : !llvm.ptr
      scf.if %h {
        llvm.call @free(%b) : (!llvm.ptr) -> ()
      }
    }
    return
  }
  // Cuts the decoded chunk into pieces, finds their shared copies and
  // encodes the new ones: (pieces, shared bytes) | (0, err).
  func.func private @plan_chunk(%s: !llvm.ptr, %sh: !llvm.ptr, %shard: i64, %chunk: !llvm.ptr, %llen: i64, %ps: !llvm.ptr, %tmp: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %m32 = arith.constant 4294967295 : i64
    %z32 = arith.constant 0 : i32
    %f = arith.constant false
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kmin = layout.constant @CDC_MIN
    %knorm = layout.constant @CDC_NORMAL
    %kmax = layout.constant @CDC_MAX
    %pmax = layout.constant @CDC_PIECES
    %esz = layout.size @extent
    %cd = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // Cut and fingerprint.
    // (end, pieces, first fingerprint error: keyed while the volume is
    // encrypted, store/crypt.mlir st_fp, -EACCES locked).
    %cut:3 = scf.while (%pos = %c0, %np = %c0, %fe = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %pos, %llen : i64
      %room = arith.cmpi ult, %np, %pmax : i64
      %fok = arith.cmpi eq, %fe, %c0 : i64
      %go0 = arith.andi %more, %room : i1
      %go = arith.andi %go0, %fok : i1
      scf.condition(%go) %pos, %np, %fe : i64, i64, i64
    } do {
    ^bb0(%p2: i64, %n2: i64, %fe2: i64):
      %src = llvm.getelementptr %chunk[%p2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left = arith.subi %llen, %p2 : i64
      %len = llvm.call @fastcdc_cut(%src, %left, %kmin, %knorm, %kmax) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %pc = func.call @piece_at(%ps, %n2) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %p2, %pc, @cdc_piece::@off : i64, !llvm.ptr
      layout.store %len, %pc, @cdc_piece::@len : i64, !llvm.ptr
      layout.store %c0, %pc, @cdc_piece::@eid : i64, !llvm.ptr
      layout.store %cm1, %pc, @cdc_piece::@local : i64, !llvm.ptr
      layout.store %null, %pc, @cdc_piece::@buf : !llvm.ptr, !llvm.ptr
      layout.store %c0, %pc, @cdc_piece::@slen : i64, !llvm.ptr
      %fpp = layout.addr %pc, @cdc_piece::@fp : !llvm.ptr
      %fx = llvm.call @st_fp(%s, %src, %len, %fpp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %p3 = arith.addi %p2, %len : i64
      %n3 = arith.addi %n2, %c1 : i64
      scf.yield %p3, %n3, %fx : i64, i64, i64
    }
    %complete = arith.cmpi eq, %cut#0, %llen : i64
    %crypt = llvm.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
    // Match and encode.
    %res:2 = scf.for %j = %c0 to %cut#1 step %c1 iter_args(%shared = %c0, %err = %cut#2) -> (i64, i64) : i64 {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %o:2 = scf.if %ok -> (i64, i64) {
        %pc = func.call @piece_at(%ps, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %off = layout.load %pc, @cdc_piece::@off : !llvm.ptr -> i64
        %len = layout.load %pc, @cdc_piece::@len : !llvm.ptr -> i64
        %fp0 = layout.load %pc, @cdc_piece::@fp[%c0] : !llvm.ptr -> i64
        %fp1 = layout.load %pc, @cdc_piece::@fp[%c1] : !llvm.ptr -> i64
        %src = llvm.getelementptr %chunk[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        // An equal earlier piece of this chunk.
        %loc = scf.for %i = %c0 to %j step %c1 iter_args(%l = %cm1) -> (i64) : i64 {
          %none = arith.cmpi slt, %l, %c0 : i64
          %x = scf.if %none -> (i64) {
            %qi = func.call @piece_at(%ps, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %li = layout.load %qi, @cdc_piece::@len : !llvm.ptr -> i64
            %fi0 = layout.load %qi, @cdc_piece::@fp[%c0] : !llvm.ptr -> i64
            %fi1 = layout.load %qi, @cdc_piece::@fp[%c1] : !llvm.ptr -> i64
            %e0 = arith.cmpi eq, %li, %len : i64
            %e1 = arith.cmpi eq, %fi0, %fp0 : i64
            %e2 = arith.cmpi eq, %fi1, %fp1 : i64
            %e01 = arith.andi %e0, %e1 : i1
            %cand = arith.andi %e01, %e2 : i1
            %same = scf.if %cand -> (i1) {
              %oi = layout.load %qi, @cdc_piece::@off : !llvm.ptr -> i64
              %si = llvm.getelementptr %chunk[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %mc = llvm.call @memcmp(%si, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
              %eq = arith.cmpi eq, %mc, %z32 : i32
              scf.yield %eq : i1
            } else {
              scf.yield %f : i1
            }
            %y = arith.select %same, %i, %l : i64
            scf.yield %y : i64
          } else {
            scf.yield %l : i64
          }
          scf.yield %x : i64
        }
        layout.store %loc, %pc, @cdc_piece::@local : i64, !llvm.ptr
        %islocal = arith.cmpi sge, %loc, %c0 : i64
        %x:2 = scf.if %islocal -> (i64, i64) {
          %s2 = arith.addi %shared, %len : i64
          scf.yield %s2, %c0 : i64, i64
        } else {
          // A shared copy elsewhere in the shard.
          llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
          %cand = llvm.call @st_fp_find(%sh, %fp0) : (!llvm.ptr, i64) -> i64
          %hc = arith.cmpi ne, %cand, %c0 : i64
          %g = scf.if %hc -> (i64) {
            %y = llvm.call @st_ext_get(%sh, %cand, %cd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
            scf.yield %y : i64
          } else {
            scf.yield %c0 : i64
          }
          llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
          %found = arith.cmpi sgt, %g, %c0 : i64
          %sz = layout.load %cd, @extent::@sizes : !llvm.ptr -> i64
          %cl = arith.shrui %sz, %c32 : i64
          %cf1 = layout.load %cd, @extent::@fp[%c1] : !llvm.ptr -> i64
          %comp = func.call @ext_composite(%cd) : (!llvm.ptr) -> i1
          %tr = arith.constant true
          %ncomp = arith.xori %comp, %tr : i1
          %m0 = arith.cmpi eq, %cl, %len : i64
          %m1 = arith.cmpi eq, %cf1, %fp1 : i64
          %m01 = arith.andi %m0, %m1 : i1
          %mf = arith.andi %m01, %found : i1
          %maybe = arith.andi %mf, %ncomp : i1
          %eq = scf.if %maybe -> (i1) {
            %l = llvm.call @extent_load(%s, %shard, %cand, %cd, %tmp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
            %lok = arith.cmpi eq, %l, %len : i64
            %e = scf.if %lok -> (i1) {
              %mc = llvm.call @memcmp(%tmp, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
              %z = arith.cmpi eq, %mc, %z32 : i32
              scf.yield %z : i1
            } else {
              scf.yield %f : i1
            }
            scf.yield %e : i1
          } else {
            scf.yield %f : i1
          }
          %y:2 = scf.if %eq -> (i64, i64) {
            layout.store %cand, %pc, @cdc_piece::@eid : i64, !llvm.ptr
            %s2 = arith.addi %shared, %len : i64
            scf.yield %s2, %c0 : i64, i64
          } else {
            // A new piece: encoded now, outside the shard lock.
            %ov = layout.constant @SEAL_OVERHEAD
            %cap = arith.addi %len, %ov : i64
            %enc = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
            %ne = llvm.icmp "eq" %enc, %null : !llvm.ptr
            %z:2 = scf.if %ne -> (i64, i64) {
              scf.yield %shared, %enomem : i64, i64
            } else {
              %cw = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
              llvm.store %c0, %cw : i64, !llvm.ptr
              %inc = llvm.call @extent_incompressible(%src, %len) : (!llvm.ptr, i64) -> i1
              %kl = layout.constant @COPT_LZ4
              %kr = layout.constant @COPT_RAW
              %opt = arith.select %inc, %kr, %kl : i64
              %el = llvm.call @extent_encode(%src, %len, %opt, %enc, %cw) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
              %codec0 = llvm.load %cw : !llvm.ptr -> i64
              %w:2 = scf.if %crypt -> (!llvm.ptr, i64) {
                %sb = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
                %nsb = llvm.icmp "eq" %sb, %null : !llvm.ptr
                %v:2 = scf.if %nsb -> (!llvm.ptr, i64) {
                  scf.yield %enc, %enomem : !llvm.ptr, i64
                } else {
                  %sn = llvm.call @st_seal(%s, %enc, %el, %sb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
                  llvm.call @free(%enc) : (!llvm.ptr) -> ()
                  scf.yield %sb, %sn : !llvm.ptr, i64
                }
                scf.yield %v#0, %v#1 : !llvm.ptr, i64
              } else {
                scf.yield %enc, %el : !llvm.ptr, i64
              }
              layout.store %w#0, %pc, @cdc_piece::@buf : !llvm.ptr, !llvm.ptr
              %ks = layout.constant @EXT_SEALED
              %sf = arith.select %crypt, %ks, %c0 : i64
              %codec = arith.ori %codec0, %sf : i64
              layout.store %codec, %pc, @cdc_piece::@codec : i64, !llvm.ptr
              %wok = arith.cmpi sgt, %w#1, %c0 : i64
              %wl = arith.select %wok, %w#1, %c0 : i64
              layout.store %wl, %pc, @cdc_piece::@slen : i64, !llvm.ptr
              %we = arith.select %wok, %c0, %w#1 : i64
              scf.yield %shared, %we : i64, i64
            }
            scf.yield %z#0, %z#1 : i64, i64
          }
          scf.yield %y#0, %y#1 : i64, i64
        }
        scf.yield %x#0, %x#1 : i64, i64
      } else {
        scf.yield %shared, %err : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    %ebad = arith.constant -74 : i64
    %fperr = arith.cmpi ne, %cut#2, %c0 : i64
    %short = arith.select %fperr, %cut#2, %ebad : i64
    %e1 = arith.select %complete, %res#1, %short : i64
    %bad = arith.cmpi ne, %e1, %c0 : i64
    %rn = arith.select %bad, %c0, %cut#1 : i64
    %rs = arith.select %bad, %e1, %res#0 : i64
    return %rn, %rs : i64, i64
  }
  // Shard locked, plan ready: takes the piece references, writes the new
  // pieces and the composite, installs it.  0 | err (references taken
  // are released on failure).
  func.func private @commit_chunk(%s: !llvm.ptr, %sh: !llvm.ptr, %oid: i64, %c: i64, %val: !llvm.ptr, %bd: !llvm.ptr, %llen: i64, %ps: !llvm.ptr, %np: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
    %esz = layout.size @extent
    %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lb = arith.muli %np, %c16 : i64
    %list = llvm.call @alloc(%lb) : (i64) -> !llvm.ptr
    %nl = llvm.icmp "eq" %list, %null : !llvm.ptr
    %r = scf.if %nl -> (i64) {
      scf.yield %enomem : i64
    } else {
      // (pieces referenced so far, error)
      %refs:2 = scf.for %j = %c0 to %np step %c1 iter_args(%k = %c0, %err = %c0) -> (i64, i64) : i64 {
        %ok = arith.cmpi eq, %err, %c0 : i64
        %o:2 = scf.if %ok -> (i64, i64) {
          %pc = func.call @piece_at(%ps, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %len = layout.load %pc, @cdc_piece::@len : !llvm.ptr -> i64
          %eid = layout.load %pc, @cdc_piece::@eid : !llvm.ptr -> i64
          %loc = layout.load %pc, @cdc_piece::@local : !llvm.ptr -> i64
          %islocal = arith.cmpi sge, %loc, %c0 : i64
          %isold = arith.cmpi ne, %eid, %c0 : i64
          %pid = scf.if %islocal -> (i64) {
            %lp = func.call @piece_at(%ps, %loc) : (!llvm.ptr, i64) -> !llvm.ptr
            %le = layout.load %lp, @cdc_piece::@eid : !llvm.ptr -> i64
            %x = llvm.call @st_ext_ref(%sh, %le, %c1) : (!llvm.ptr, i64, i64) -> i64
            %xok = arith.cmpi sgt, %x, %c0 : i64
            %y = arith.select %xok, %le, %x : i64
            scf.yield %y : i64
          } else {
            %y = scf.if %isold -> (i64) {
              %x = llvm.call @st_ext_ref(%sh, %eid, %c1) : (!llvm.ptr, i64, i64) -> i64
              %xok = arith.cmpi sgt, %x, %c0 : i64
              %z = arith.select %xok, %eid, %x : i64
              scf.yield %z : i64
            } else {
              %b = layout.load %pc, @cdc_piece::@buf : !llvm.ptr -> !llvm.ptr
              %sl = layout.load %pc, @cdc_piece::@slen : !llvm.ptr -> i64
              %cw = layout.load %pc, @cdc_piece::@codec : !llvm.ptr -> i64
              %fp0 = layout.load %pc, @cdc_piece::@fp[%c0] : !llvm.ptr -> i64
              %fp1 = layout.load %pc, @cdc_piece::@fp[%c1] : !llvm.ptr -> i64
              func.call @fill_desc(%d, %b, %sl, %len, %cw, %fp0, %fp1, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
              %a = func.call @put_bytes(%s, %sh, %b, %sl, %d) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
              %aok = arith.cmpi eq, %a, %c0 : i64
              %z = scf.if %aok -> (i64) {
                %x = llvm.call @st_ext_add(%sh, %d) : (!llvm.ptr, !llvm.ptr) -> i64
                scf.yield %x : i64
              } else {
                scf.yield %a : i64
              }
              // Later equal pieces of this chunk share it.
              %zok = arith.cmpi sgt, %z, %c0 : i64
              scf.if %zok {
                layout.store %z, %pc, @cdc_piece::@eid : i64, !llvm.ptr
              }
              scf.yield %z : i64
            }
            scf.yield %y : i64
          }
          %pok = arith.cmpi sgt, %pid, %c0 : i64
          %w:2 = scf.if %pok -> (i64, i64) {
            %ro = arith.muli %j, %c16 : i64
            %rp = llvm.getelementptr %list[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            layout.store %pid, %rp, @cdc_ref::@eid : i64, !llvm.ptr
            %z32 = arith.constant 0 : i32
            layout.store %z32, %rp, @cdc_ref::@off : i32, !llvm.ptr
            %l32 = arith.trunci %len : i64 to i32
            layout.store %l32, %rp, @cdc_ref::@len : i32, !llvm.ptr
            %k2 = arith.addi %k, %c1 : i64
            scf.yield %k2, %c0 : i64, i64
          } else {
            scf.yield %k, %pid : i64, i64
          }
          scf.yield %w#0, %w#1 : i64, i64
        } else {
          scf.yield %k, %err : i64, i64
        }
        scf.yield %o#0, %o#1 : i64, i64
      }
      %refok = arith.cmpi eq, %refs#1, %c0 : i64
      %x = scf.if %refok -> (i64) {
        // The composite: the list, the chunk's fingerprint.
        %kc = layout.constant @CODEC_COMPOSITE
        %f0 = layout.load %bd, @extent::@fp[%c0] : !llvm.ptr -> i64
        %f1 = layout.load %bd, @extent::@fp[%c1] : !llvm.ptr -> i64
        func.call @fill_desc(%d, %list, %lb, %llen, %kc, %f0, %f1, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
        %a = func.call @put_bytes(%s, %sh, %list, %lb, %d) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %aok = arith.cmpi eq, %a, %c0 : i64
        %ce = scf.if %aok -> (i64) {
          %y = llvm.call @st_ext_add(%sh, %d) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %a : i64
        }
        %ceok = arith.cmpi sgt, %ce, %c0 : i64
        %y = scf.if %ceok -> (i64) {
          %kci = layout.constant @COMP_IDX
          %t = func.call @sidx_tree(%sh) : (!llvm.ptr) -> !llvm.ptr
          %pv = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          %ie = scf.for %j = %c0 to %np step %c1 iter_args(%e = %c0) -> (i64) : i64 {
            %ro = arith.muli %j, %c16 : i64
            %rp = llvm.getelementptr %list[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %pid = layout.load %rp, @cdc_ref::@eid : !llvm.ptr -> i64
            llvm.store %pid, %pv : i64, !llvm.ptr
            %p = llvm.call @bpt_put(%t, %kci, %ce, %j, %pv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
            %pbad = arith.cmpi slt, %p, %c0 : i64
            %e2 = arith.select %pbad, %p, %e : i64
            scf.yield %e2 : i64
          }
          %ieok = arith.cmpi eq, %ie, %c0 : i64
          %z = scf.if %ieok -> (i64) {
            %vsz = layout.size @chunk_val
            %nv = llvm.alloca %vsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
            %m = llvm.call @memcpy(%nv, %val, %vsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            layout.store %ce, %nv, @chunk_val::@base : i64, !llvm.ptr
            %ins = llvm.call @install_chunk(%sh, %oid, %c, %nv) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
            %insok = arith.cmpi eq, %ins, %c0 : i64
            scf.if %insok {
            } else {
              // Not installed: the composite (and its piece references) go.
              %rr = llvm.call @st_ext_ref(%sh, %ce, %cm1) : (!llvm.ptr, i64, i64) -> i64
            }
            scf.yield %ins : i64
          } else {
            %rr = llvm.call @st_ext_ref(%sh, %ce, %cm1) : (!llvm.ptr, i64, i64) -> i64
            scf.yield %ie : i64
          }
          scf.yield %z : i64
        } else {
          // Release the piece references taken.
          scf.for %j = %c0 to %np step %c1 : i64 {
            %ro = arith.muli %j, %c16 : i64
            %rp = llvm.getelementptr %list[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %pid = layout.load %rp, @cdc_ref::@eid : !llvm.ptr -> i64
            %rr = llvm.call @st_ext_ref(%sh, %pid, %cm1) : (!llvm.ptr, i64, i64) -> i64
          }
          scf.yield %ce : i64
        }
        scf.yield %y : i64
      } else {
        scf.for %j = %c0 to %refs#0 step %c1 : i64 {
          %ro = arith.muli %j, %c16 : i64
          %rp = llvm.getelementptr %list[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pid = layout.load %rp, @cdc_ref::@eid : !llvm.ptr -> i64
          %rr = llvm.call @st_ext_ref(%sh, %pid, %cm1) : (!llvm.ptr, i64, i64) -> i64
        }
        scf.yield %refs#1 : i64
      }
      llvm.call @free(%list) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    }
    layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    return %r : i64
  }
  // Phase 1 of chunk c (no lock held across the work): reads the chunk's
  // record and base descriptor under the lock, decodes the base extent and
  // plans its pieces (plan_chunk) into plan p (@cdc_plan: its own decoded
  // copy and piece array, both kept for phase 2).  @np 0 when the chunk is
  // left alone (absent, inline, already composite, too small) or on an
  // error (@res).
  func.func private @plan_one(%s: !llvm.ptr, %sh: !llvm.ptr, %shard: i64, %oid: i64, %c: i64, %p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c65536 = arith.constant 65536 : i64
    %live = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %ebad = arith.constant -74 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %val = layout.addr %p, @cdc_plan::@val : !llvm.ptr
    %bd = layout.addr %p, @cdc_plan::@bd : !llvm.ptr
    layout.store %c0, %p, @cdc_plan::@np : i64, !llvm.ptr
    layout.store %c0, %p, @cdc_plan::@res : i64, !llvm.ptr
    layout.store %c0, %p, @cdc_plan::@done : i64, !llvm.ptr
    layout.store %null, %p, @cdc_plan::@ps : !llvm.ptr, !llvm.ptr
    layout.store %null, %p, @cdc_plan::@chunk : !llvm.ptr, !llvm.ptr
    %k1 = arith.addi %c, %c1 : i64
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %g = llvm.call @bpt_get(%t, %oid, %k1, %live, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %base = layout.load %val, @chunk_val::@base : !llvm.ptr -> i64
    %delta = layout.load %val, @chunk_val::@delta : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %g, %c0 : i64
    %hb = arith.cmpi ne, %base, %c0 : i64
    %nd = arith.cmpi eq, %delta, %c0 : i64
    %h0 = arith.andi %has, %hb : i1
    %h1 = arith.andi %h0, %nd : i1
    %gd = scf.if %h1 -> (i64) {
      %x = llvm.call @st_ext_get(%sh, %base, %bd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %gbad = arith.cmpi slt, %g, %c0 : i64
    %gdbad = arith.cmpi slt, %gd, %c0 : i64
    %found = arith.cmpi sgt, %gd, %c0 : i64
    %e0 = arith.select %gdbad, %gd, %c0 : i64
    %e1 = arith.select %gbad, %g, %e0 : i64
    layout.store %e1, %p, @cdc_plan::@res : i64, !llvm.ptr
    %ok = arith.cmpi eq, %e1, %c0 : i64
    %go0 = arith.andi %ok, %found : i1
    %inl = llvm.call @ext_inline(%bd) : (!llvm.ptr) -> i1
    %comp = func.call @ext_composite(%bd) : (!llvm.ptr) -> i1
    %sz = layout.load %bd, @extent::@sizes : !llvm.ptr -> i64
    %llen = arith.shrui %sz, %c32 : i64
    %kmin = layout.constant @CDC_MIN
    %two = arith.muli %kmin, %c2 : i64
    %small = arith.cmpi ult, %llen, %two : i64
    %s0 = arith.ori %inl, %comp : i1
    %skip = arith.ori %s0, %small : i1
    %tr = arith.constant true
    %nskip = arith.xori %skip, %tr : i1
    %go = arith.andi %go0, %nskip : i1
    scf.if %go {
      layout.store %llen, %p, @cdc_plan::@llen : i64, !llvm.ptr
      %chunk = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
      %tmp = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
      %pmax = layout.constant @CDC_PIECES
      %psz = layout.size @cdc_piece
      %pb = arith.muli %pmax, %psz : i64
      %ps = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
      layout.store %chunk, %p, @cdc_plan::@chunk : !llvm.ptr, !llvm.ptr
      layout.store %ps, %p, @cdc_plan::@ps : !llvm.ptr, !llvm.ptr
      %n1 = llvm.icmp "eq" %chunk, %null : !llvm.ptr
      %n2 = llvm.icmp "eq" %tmp, %null : !llvm.ptr
      %n3 = llvm.icmp "eq" %ps, %null : !llvm.ptr
      %n12 = arith.ori %n1, %n2 : i1
      %nomem = arith.ori %n12, %n3 : i1
      scf.if %nomem {
        layout.store %enomem, %p, @cdc_plan::@res : i64, !llvm.ptr
      } else {
        %l = llvm.call @extent_load(%s, %shard, %base, %bd, %chunk) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %lok = arith.cmpi eq, %l, %llen : i64
        scf.if %lok {
          %np, %sh2 = func.call @plan_chunk(%s, %sh, %shard, %chunk, %llen, %ps, %tmp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
          layout.store %np, %p, @cdc_plan::@np : i64, !llvm.ptr
          layout.store %sh2, %p, @cdc_plan::@res : i64, !llvm.ptr
        } else {
          %lbad = arith.cmpi slt, %l, %c0 : i64
          %e = arith.select %lbad, %l, %ebad : i64
          layout.store %e, %p, @cdc_plan::@res : i64, !llvm.ptr
        }
      }
      func.call @free_opt(%tmp) : (!llvm.ptr) -> ()
    }
    return
  }
  // Phase 2, serial in chunk order: a new piece of plan p equal to a piece
  // an earlier chunk of this round created (its descriptor id set by that
  // chunk's commit while its buffer is still held: same fingerprint and
  // length, bytes compared in both decoded copies) is shared instead, as
  // the serial pass would have found it in the index.  The shared bytes
  // gained.
  func.func private @round_share(%plans: !llvm.ptr, %j: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %plsz = layout.size @cdc_plan
    %po = arith.muli %j, %plsz : i64
    %p = llvm.getelementptr %plans[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ps = layout.load %p, @cdc_plan::@ps : !llvm.ptr -> !llvm.ptr
    %chunk = layout.load %p, @cdc_plan::@chunk : !llvm.ptr -> !llvm.ptr
    %np = layout.load %p, @cdc_plan::@np : !llvm.ptr -> i64
    %gain = scf.for %q = %c0 to %np step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %pc = func.call @piece_at(%ps, %q) : (!llvm.ptr, i64) -> !llvm.ptr
      %b = layout.load %pc, @cdc_piece::@buf : !llvm.ptr -> !llvm.ptr
      %isnew = llvm.icmp "ne" %b, %null : !llvm.ptr
      %g = scf.if %isnew -> (i64) {
        %len = layout.load %pc, @cdc_piece::@len : !llvm.ptr -> i64
        %off = layout.load %pc, @cdc_piece::@off : !llvm.ptr -> i64
        %fp0 = layout.load %pc, @cdc_piece::@fp[%c0] : !llvm.ptr -> i64
        %fp1 = layout.load %pc, @cdc_piece::@fp[%c1] : !llvm.ptr -> i64
        %src = llvm.getelementptr %chunk[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        // The first matching created piece of an earlier committed plan.
        %hit = scf.for %i = %c0 to %j step %c1 iter_args(%h = %c0) -> (i64) : i64 {
          %none = arith.cmpi eq, %h, %c0 : i64
          %io = arith.muli %i, %plsz : i64
          %pi = llvm.getelementptr %plans[%io] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %dn = layout.load %pi, @cdc_plan::@done : !llvm.ptr -> i64
          %did = arith.cmpi ne, %dn, %c0 : i64
          %look = arith.andi %none, %did : i1
          %x = scf.if %look -> (i64) {
            %ips = layout.load %pi, @cdc_plan::@ps : !llvm.ptr -> !llvm.ptr
            %ich = layout.load %pi, @cdc_plan::@chunk : !llvm.ptr -> !llvm.ptr
            %inp = layout.load %pi, @cdc_plan::@np : !llvm.ptr -> i64
            %y = scf.for %r = %c0 to %inp step %c1 iter_args(%hh = %c0) -> (i64) : i64 {
              %free0 = arith.cmpi eq, %hh, %c0 : i64
              %qc = func.call @piece_at(%ips, %r) : (!llvm.ptr, i64) -> !llvm.ptr
              %qb = layout.load %qc, @cdc_piece::@buf : !llvm.ptr -> !llvm.ptr
              %qe = layout.load %qc, @cdc_piece::@eid : !llvm.ptr -> i64
              %ql = layout.load %qc, @cdc_piece::@len : !llvm.ptr -> i64
              %q0 = layout.load %qc, @cdc_piece::@fp[%c0] : !llvm.ptr -> i64
              %q1 = layout.load %qc, @cdc_piece::@fp[%c1] : !llvm.ptr -> i64
              %made = llvm.icmp "ne" %qb, %null : !llvm.ptr
              %has = arith.cmpi sgt, %qe, %c0 : i64
              %e0 = arith.cmpi eq, %ql, %len : i64
              %e1 = arith.cmpi eq, %q0, %fp0 : i64
              %e2 = arith.cmpi eq, %q1, %fp1 : i64
              %a0 = arith.andi %made, %has : i1
              %a1 = arith.andi %e0, %e1 : i1
              %a2 = arith.andi %a1, %e2 : i1
              %a3 = arith.andi %a0, %a2 : i1
              %cand = arith.andi %a3, %free0 : i1
              %same = scf.if %cand -> (i1) {
                %qo = layout.load %qc, @cdc_piece::@off : !llvm.ptr -> i64
                %qs = llvm.getelementptr %ich[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %mc = llvm.call @memcmp(%qs, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
                %eq = arith.cmpi eq, %mc, %z32 : i32
                scf.yield %eq : i1
              } else {
                scf.yield %f : i1
              }
              %v = arith.select %same, %qe, %hh : i64
              scf.yield %v : i64
            }
            scf.yield %y : i64
          } else {
            scf.yield %h : i64
          }
          scf.yield %x : i64
        }
        %matched = arith.cmpi ne, %hit, %c0 : i64
        %add = scf.if %matched -> (i64) {
          llvm.call @free(%b) : (!llvm.ptr) -> ()
          layout.store %null, %pc, @cdc_piece::@buf : !llvm.ptr, !llvm.ptr
          layout.store %hit, %pc, @cdc_piece::@eid : i64, !llvm.ptr
          scf.yield %len : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %add : i64
      } else {
        scf.yield %c0 : i64
      }
      %acc1 = arith.addi %acc, %g : i64
      scf.yield %acc1 : i64
    }
    return %gain : i64
  }
  // Phase 2 of plan j (shard lock taken here): installs the composite when
  // the chunk is unchanged since phase 1 read it and every shared copy is
  // still there; shared bytes (0 when left alone) | err.
  func.func private @commit_one(%s: !llvm.ptr, %sh: !llvm.ptr, %oid: i64, %c: i64, %p: !llvm.ptr, %shared: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %live = arith.constant -1 : i64
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %val = layout.addr %p, @cdc_plan::@val : !llvm.ptr
    %bd = layout.addr %p, @cdc_plan::@bd : !llvm.ptr
    %llen = layout.load %p, @cdc_plan::@llen : !llvm.ptr -> i64
    %ps = layout.load %p, @cdc_plan::@ps : !llvm.ptr -> !llvm.ptr
    %np = layout.load %p, @cdc_plan::@np : !llvm.ptr -> i64
    %vsz = layout.size @chunk_val
    %val2 = llvm.alloca %vsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %esz = layout.size @extent
    %cd = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %k1 = arith.addi %c, %c1 : i64
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    // The chunk must be unchanged, every shared copy still there.
    %g2 = llvm.call @bpt_get(%t, %oid, %k1, %live, %val2) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %tr = arith.constant true
    %same = scf.for %wi = %c0 to %c4 step %c1 iter_args(%a = %tr) -> (i1) : i64 {
      %ap = llvm.getelementptr %val[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bp = llvm.getelementptr %val2[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %av = llvm.load %ap : !llvm.ptr -> i64
      %bv = llvm.load %bp : !llvm.ptr -> i64
      %e = arith.cmpi eq, %av, %bv : i64
      %a2 = arith.andi %a, %e : i1
      scf.yield %a2 : i1
    }
    %g2ok = arith.cmpi sgt, %g2, %c0 : i64
    %unch = arith.andi %same, %g2ok : i1
    %there = scf.for %j = %c0 to %np step %c1 iter_args(%a = %unch) -> (i1) : i64 {
      %pc = func.call @piece_at(%ps, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %eid = layout.load %pc, @cdc_piece::@eid : !llvm.ptr -> i64
      %old = arith.cmpi ne, %eid, %c0 : i64
      %chk = arith.andi %a, %old : i1
      %ok = scf.if %chk -> (i1) {
        %x = llvm.call @st_ext_get(%sh, %eid, %cd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %e = arith.cmpi sgt, %x, %c0 : i64
        scf.yield %e : i1
      } else {
        scf.yield %a : i1
      }
      scf.yield %ok : i1
    }
    %u = scf.if %there -> (i64) {
      %cm = func.call @commit_chunk(%s, %sh, %oid, %c, %val, %bd, %llen, %ps, %np) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %cmok = arith.cmpi eq, %cm, %c0 : i64
      scf.if %cmok {
        layout.store %c1, %p, @cdc_plan::@done : i64, !llvm.ptr
      }
      %rv = arith.select %cmok, %shared, %cm : i64
      scf.yield %rv : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    return %u : i64
  }
  // Releases round plans [0, n): their decoded copies and pieces.
  func.func private @free_plans(%plans: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %plsz = layout.size @cdc_plan
    scf.for %j = %c0 to %n step %c1 : i64 {
      %po = arith.muli %j, %plsz : i64
      %p = llvm.getelementptr %plans[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ps = layout.load %p, @cdc_plan::@ps : !llvm.ptr -> !llvm.ptr
      %np = layout.load %p, @cdc_plan::@np : !llvm.ptr -> i64
      %hp = llvm.icmp "ne" %ps, %null : !llvm.ptr
      scf.if %hp {
        func.call @free_pieces(%ps, %np) : (!llvm.ptr, i64) -> ()
        llvm.call @free(%ps) : (!llvm.ptr) -> ()
      }
      %ch = layout.load %p, @cdc_plan::@chunk : !llvm.ptr -> !llvm.ptr
      func.call @free_opt(%ch) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func private @free_opt(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %h {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  // The object's chunks in rounds of @CDC_ROUND: phase 1 plans them as
  // parallel tasks (plan_one, grain @CDC_PLAN_GRAIN chunks: the measured
  // cutoff, test_store_cdc_par_bench), phase 2 installs them in chunk
  // order under the shard lock (round_share, commit_one).  (shared bytes,
  // first error in chunk order).
  func.func private @dedup_chunks(%s: !llvm.ptr, %sh: !llvm.ptr, %shard: i64, %oid: i64, %nc: i64, %plans: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %kr = layout.constant @CDC_ROUND
    %grain = layout.constant @CDC_PLAN_GRAIN
    %plsz = layout.size @cdc_plan
    %r:3 = scf.while (%c0r = %c0, %tot = %c0, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %c0r, %nc : i64
      %fine = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %fine : i1
      scf.condition(%go) %c0r, %tot, %err : i64, i64, i64
    } do {
    ^bb0(%cb: i64, %tot: i64, %err: i64):
      %left = arith.subi %nc, %cb : i64
      %n = arith.minui %left, %kr : i64
      work.parallel_for %c0 to %n grain %grain {
      ^bb0(%j: i64):
        %po = arith.muli %j, %plsz : i64
        %p = llvm.getelementptr %plans[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c = arith.addi %cb, %j : i64
        func.call @plan_one(%s, %sh, %shard, %oid, %c, %p) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
        work.parallel_yield
      }
      %res:2 = scf.for %j = %c0 to %n step %c1 iter_args(%t2 = %tot, %e2 = %c0) -> (i64, i64) : i64 {
        %ok = arith.cmpi eq, %e2, %c0 : i64
        %o:2 = scf.if %ok -> (i64, i64) {
          %po = arith.muli %j, %plsz : i64
          %p = llvm.getelementptr %plans[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %np = layout.load %p, @cdc_plan::@np : !llvm.ptr -> i64
          %pr = layout.load %p, @cdc_plan::@res : !llvm.ptr -> i64
          %bad = arith.cmpi slt, %pr, %c0 : i64
          %work = arith.cmpi ne, %np, %c0 : i64
          %nbad = arith.xori %bad, %true : i1
          %doit = arith.andi %work, %nbad : i1
          %v = scf.if %doit -> (i64) {
            %more = func.call @round_share(%plans, %j) : (!llvm.ptr, i64) -> i64
            %sh2 = arith.addi %pr, %more : i64
            %c = arith.addi %cb, %j : i64
            %x = func.call @commit_one(%s, %sh, %oid, %c, %p, %sh2) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
            scf.yield %x : i64
          } else {
            %x = arith.select %bad, %pr, %c0 : i64
            scf.yield %x : i64
          }
          %vbad = arith.cmpi slt, %v, %c0 : i64
          %tt = arith.addi %t2, %v : i64
          %t3 = arith.select %vbad, %t2, %tt : i64
          %e3 = arith.select %vbad, %v, %c0 : i64
          scf.yield %t3, %e3 : i64, i64
        } else {
          scf.yield %t2, %e2 : i64, i64
        }
        scf.yield %o#0, %o#1 : i64, i64
      }
      func.call @free_plans(%plans, %n) : (!llvm.ptr, i64) -> ()
      %cn = arith.addi %cb, %n : i64
      scf.yield %cn, %res#0, %res#1 : i64, i64, i64
    }
    return %r#1, %r#2 : i64, i64
  }
  func.func @store_cdc_dedup(%s: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c56 = arith.constant 56 : i64
    %c65535 = arith.constant 65535 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %shard = arith.shrui %oid, %c56 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %inr = arith.cmpi ult, %shard, %ns : i64
    %r = scf.if %inr -> (i64) {
      %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
      %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %hsz = layout.size @ohead
      %hv = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %g = llvm.call @bpt_get(%t, %oid, %c0, %live, %hv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %kind = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
      %size = layout.load %hv, @ohead::@size : !llvm.ptr -> i64
      %found = arith.cmpi sgt, %g, %c0 : i64
      // Kind word 0: a byte object with 64 KiB chunks.  Typed assets
      // (larger chunks, store/object.mlir obj_create_kind) are -EINVAL.
      %isobj = arith.cmpi eq, %kind, %c0 : i64
      %obj = arith.andi %found, %isobj : i1
      %x = scf.if %obj -> (i64) {
        %kr = layout.constant @CDC_ROUND
        %plsz = layout.size @cdc_plan
        %pb = arith.muli %kr, %plsz : i64
        %plans = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
        %nomem = llvm.icmp "eq" %plans, %null : !llvm.ptr
        %y = scf.if %nomem -> (i64) {
          scf.yield %enomem : i64
        } else {
          %su = arith.addi %size, %c65535 : i64
          %nc = arith.shrui %su, %c16 : i64
          %res:2 = func.call @dedup_chunks(%s, %sh, %shard, %oid, %nc, %plans) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, i64)
          llvm.call @free(%plans) : (!llvm.ptr) -> ()
          %any = arith.cmpi sgt, %res#0, %c0 : i64
          %cm = scf.if %any -> (i64) {
            %z = llvm.call @store_commit(%s, %shard) : (!llvm.ptr, i64) -> i64
            scf.yield %z : i64
          } else {
            scf.yield %c0 : i64
          }
          %bad = arith.cmpi ne, %res#1, %c0 : i64
          %cbad = arith.cmpi slt, %cm, %c0 : i64
          %e1 = arith.select %cbad, %cm, %res#0 : i64
          %e2 = arith.select %bad, %res#1, %e1 : i64
          scf.yield %e2 : i64
        }
        scf.yield %y : i64
      } else {
        %gbad = arith.cmpi slt, %g, %c0 : i64
        %e0 = arith.select %found, %einval, %enoent : i64
        %e = arith.select %gbad, %g, %e0 : i64
        scf.yield %e : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // ---- background queue ------------------------------------------------------
  func.func @obj_cdc_mark(%s: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c56 = arith.constant 56 : i64
    %einval = arith.constant -22 : i64
    %shard = arith.shrui %oid, %c56 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %inr = arith.cmpi ult, %shard, %ns : i64
    %r = scf.if %inr -> (i64) {
      %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
      %kq = layout.constant @CDC_IDX
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %p = llvm.call @sidx_put_locked(%sh, %kq, %c0, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      // After the entry: a pass that set @cdc_empty before it scans it.
      layout.store %c0, %s, @store::@cdc_empty atomic release : i64, !llvm.ptr
      %pbad = arith.cmpi slt, %p, %c0 : i64
      %x = arith.select %pbad, %p, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  // Maintenance of shard i: up to 4 queued objects whose last write is
  // older than the cold age are processed and leave the queue (deleted
  // objects leave it too).
  // (Returns whether the queue held entries.)
  func.func private @cdc_maint_shard(%s: !llvm.ptr, %i: i64, %now: i64, %cold: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %kq = layout.constant @CDC_IDX
    %keys = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %oids = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %hsz = layout.size @ohead
    %hv = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @sidx_scan(%s, %i, %kq, %c0, %c0, %c0, %keys, %oids, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %nn = arith.maxsi %n, %c0 : i64
    %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    scf.for %j = %c0 to %nn step %c1 : i64 {
      %op = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %oid = llvm.load %op : !llvm.ptr -> i64
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %g = llvm.call @bpt_get(%t, %oid, %c0, %live, %hv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %mt = layout.load %hv, @ohead::@mtime : !llvm.ptr -> i64
      %age = arith.subi %now, %mt : i64
      %late = arith.cmpi ugt, %now, %mt : i64
      %old0 = arith.cmpi uge, %age, %cold : i64
      %isold = arith.andi %late, %old0 : i1
      %gone = arith.cmpi eq, %g, %c0 : i64
      %go = arith.ori %isold, %gone : i1
      scf.if %go {
        %d = scf.if %gone -> (i64) {
          scf.yield %enoent : i64
        } else {
          %x = func.call @store_cdc_dedup(%s, %oid) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %u = llvm.call @sidx_del_locked(%sh, %kq, %c0, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      }
    }
    // An error counts as entries: the next tick retries.
    %held = arith.cmpi ne, %n, %c0 : i64
    return %held : i1
  }
  // Maintenance: every shard's queue as its own task (shards share no
  // pieces, store/cdc.mlir header).  @cdc_empty is set before the scans
  // and cleared by any shard whose queue held entries (or by a mark), so
  // it stays set only once every queue was seen empty.
  func.func @st_cdc_maint(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
    %cold = llvm.call @st_cold_age(%s) : (!llvm.ptr) -> i64
    %ep = layout.addr %s, @store::@cdc_empty : !llvm.ptr
    %old = llvm.atomicrmw xchg %ep, %c1 acq_rel : !llvm.ptr, i64
    work.parallel_for %c0 to %ns grain %c1 {
    ^bb0(%i: i64):
      %held = func.call @cdc_maint_shard(%s, %i, %now, %cold) : (!llvm.ptr, i64, i64, i64) -> i1
      scf.if %held {
        llvm.store %c0, %ep atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      work.parallel_yield
    }
    return
  }
  // Some queue may hold entries (none seen empty since the last mark).
  func.func @st_cdc_pending(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %e = layout.load %s, @store::@cdc_empty atomic acquire : !llvm.ptr -> i64
    %p = arith.cmpi eq, %e, %c0 : i64
    return %p : i1
  }
}
