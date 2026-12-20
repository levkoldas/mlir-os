// Object metadata tests on the scratch disk "r0store" (case store).
//
// test_store_origin: obj_import gives a new object with origin (vol, rid);
//   a second import of the same origin returns the same object truncated
//   to 0 bytes; obj_origin reports the origin, a local object none;
//   obj_by_origin finds it; vol 0 and the volume's own uuid are -EINVAL;
//   the origin survives a remount; deleting the object removes it.
// test_store_heads: repeated obj_size calls are served by the resident
//   head table (store_stat 61 hits grow, 62 misses do not); writes,
//   appends and truncations are visible through it at once; views
//   through a pinned head (obj_head_view) follow the object's size and
//   report -ENOENT after the object is deleted while pinned; deleted
//   objects are gone from the table (obj_size -ENOENT, obj_head_pin
//   null); a remount starts with an empty table and reads the same sizes.
// test_store_assets: an image asset of 300 KiB is written as 3 chunks
//   (128 KiB) and an audio asset of 600 KiB as 3 (256 KiB), a byte object
//   of 300 KiB as 5 (64 KiB; a chunk is a new extent or a deduplicated
//   reference); reads, overwrites across chunk
//   boundaries, truncation, append, chunk views, clones (same class),
//   range clones and cross-shard clones keep the bytes exact; typed
//   descriptors round-trip, are refused on byte objects, survive a remount
//   and go with the object.
// test_store_overwrite: twelve small overwrites of a write-hot object
//   build a delta chain up to @DELTA_DEPTH_MAX records, after which the
//   chunk is rewritten (store_stat 63 counts the refusal, 65 the raw
//   rewrite of the write-hot chunk); a read-hot object's (64 reads) small overwrite
//   is rewritten instead of taking a delta (64); the bytes stay exact and
//   survive a remount (a mismatch after it prints the object, read result,
//   size and damaged byte range).
// test_store_direct_runs: a 1 MiB write of incompressible bytes places its
//   16 extents in the direct stream (store_stat 66) and reading it back
//   uses run reads (67, 68: at least 8 chunks per run read on average);
//   the bytes are exact before and after a commit and remount, and after
//   an overwrite of the middle.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_check(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @obj_import(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @obj_origin(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_by_origin(!llvm.ptr, i64, i64) -> i64
  llvm.func @obj_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_truncate(!llvm.ptr, i64, i64) -> i64
  llvm.func @obj_head_pin(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @obj_head_unpin(!llvm.ptr, !llvm.ptr)
  llvm.func @obj_head_view(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @obj_read_view(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @cache_release(!llvm.ptr)
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @obj_create_kind(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_class(!llvm.ptr, i64) -> i64
  llvm.func @obj_clone(!llvm.ptr, i64) -> i64
  llvm.func @obj_clone_to(!llvm.ptr, i64, i64) -> i64
  llvm.func @obj_clone_range(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @obj_asset_set(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_asset_get(!llvm.ptr, i64, !llvm.ptr) -> i64

  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("meta test: failed check \00")
  llvm.mlir.global internal constant @m_ow_obj("overwrite: mismatch in object (0 write-hot, 1 read-hot) \00")
  llvm.mlir.global internal constant @m_ow_rd("overwrite: obj_read returned \00")
  llvm.mlir.global internal constant @m_ow_sz("overwrite: obj_size \00")
  llvm.mlir.global internal constant @m_ow_off("overwrite: first differing byte at \00")
  llvm.mlir.global internal constant @m_ow_end("overwrite: last differing byte at \00")
  llvm.mlir.global internal constant @m_ow_cnt("overwrite: differing bytes \00")

  // Fresh 2-shard volume on r0store into *out: 0, else the skip/failure
  // status in *status (dev missing: t_skip).
  func.func private @fresh(%out: !llvm.ptr) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r:2 = scf.if %none -> (i1, i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      %f = arith.constant false
      scf.yield %f, %skipped : i1, i64
    } else {
      %fr = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %fr, %c0 : i64
      %st = arith.select %ok, %c0, %c1 : i64
      scf.yield %ok, %st : i1, i64
    }
    return %r#0, %r#1 : i1, i64
  }
  func.func private @done(%st: !llvm.ptr, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
    %bad = arith.cmpi ne, %acc, %c0 : i64
    scf.if %bad {
      %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @stt_say(%mf, %acc) : (!llvm.ptr, i64) -> ()
    }
    return %acc : i64
  }

  func.func @test_store_origin() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c100 = arith.constant 100 : i64
    %t = arith.constant true
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %vol = arith.constant 81985529216486895 : i64
    %rid = arith.constant 4242 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %buf = llvm.call @alloc(%c100) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%buf, %c0, %c100, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %a = llvm.call @obj_import(%st, %vol, %rid, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %aok = arith.cmpi sge, %a, %c0 : i64
      %a0 = llvm.call @t_expect(%c0, %aok, %c1) : (i64, i1, i64) -> i64
      %w = llvm.call @obj_write(%st, %a, %c0, %buf, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %c2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect_eq(%a0, %w, %c100, %c2) : (i64, i64, i64, i64) -> i64
      // Re-import: the same object, emptied.
      %b = llvm.call @obj_import(%st, %vol, %rid, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %c3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect_eq(%a1, %b, %a, %c3) : (i64, i64, i64, i64) -> i64
      %sz = llvm.call @obj_size(%st, %a) : (!llvm.ptr, i64) -> i64
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %sz, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %w2 = llvm.call @obj_write(%st, %a, %c0, %buf, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      // Origins: imported vs local.
      %ob = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      %og = llvm.call @obj_origin(%st, %a, %ob) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ov = llvm.load %ob : !llvm.ptr -> i64
      %orp = llvm.getelementptr %ob[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %or = llvm.load %orp : !llvm.ptr -> i64
      %q1 = arith.cmpi eq, %og, %c1 : i64
      %q2 = arith.cmpi eq, %ov, %vol : i64
      %q3 = arith.cmpi eq, %or, %rid : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q = arith.andi %q12, %q3 : i1
      %c5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %q, %c5) : (i64, i1, i64) -> i64
      %l = llvm.call @obj_create(%st, %c0, %buf, %c100) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %lg = llvm.call @obj_origin(%st, %l, %ob) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %c6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect_eq(%a4, %lg, %c0, %c6) : (i64, i64, i64, i64) -> i64
      // Invalid volumes.
      %e1 = llvm.call @obj_import(%st, %c0, %rid, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %own = layout.load %st, @store::@uuid : !llvm.ptr -> i64
      %e2 = llvm.call @obj_import(%st, %own, %rid, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %v1 = arith.cmpi eq, %e1, %einval : i64
      %v2 = arith.cmpi eq, %e2, %einval : i64
      %v = arith.andi %v1, %v2 : i1
      %a6 = llvm.call @t_expect(%a5, %v, %c7) : (i64, i1, i64) -> i64
      // Durable across a remount.
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %f2 = llvm.call @obj_by_origin(%st2, %vol, %rid) : (!llvm.ptr, i64, i64) -> i64
      %c8 = arith.constant 8 : i64
      %a7 = llvm.call @t_expect_eq(%a6, %f2, %a, %c8) : (i64, i64, i64, i64) -> i64
      %rb = llvm.call @alloc(%c100) : (i64) -> !llvm.ptr
      %rd = llvm.call @obj_read(%st2, %a, %c0, %rb, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ck = llvm.call @stt_check(%rb, %c0, %c100, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      llvm.call @free(%rb) : (!llvm.ptr) -> ()
      %rdok = arith.cmpi eq, %rd, %c100 : i64
      %ckok = arith.cmpi eq, %ck, %c0 : i64
      %rq = arith.andi %rdok, %ckok : i1
      %c9 = arith.constant 9 : i64
      %a8 = llvm.call @t_expect(%a7, %rq, %c9) : (i64, i1, i64) -> i64
      // Deletion drops the origin.
      %d = llvm.call @obj_delete(%st2, %a) : (!llvm.ptr, i64) -> i64
      %f3 = llvm.call @obj_by_origin(%st2, %vol, %rid) : (!llvm.ptr, i64, i64) -> i64
      %g3 = llvm.call @obj_origin(%st2, %a, %ob) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %d0 = arith.cmpi eq, %d, %c0 : i64
      %d1 = arith.cmpi eq, %f3, %enoent : i64
      %d2 = arith.cmpi eq, %g3, %c0 : i64
      %d01 = arith.andi %d0, %d1 : i1
      %dq = arith.andi %d01, %d2 : i1
      %c10 = arith.constant 10 : i64
      %a9 = llvm.call @t_expect(%a8, %dq, %c10) : (i64, i1, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %x = func.call @done(%st2, %a9) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  func.func @test_store_heads() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c60 = arith.constant 60 : i64
    %c61 = arith.constant 61 : i64
    %c62 = arith.constant 62 : i64
    %c100 = arith.constant 100 : i64
    %c150 = arith.constant 150 : i64
    %c4000 = arith.constant 4000 : i64
    %t = arith.constant true
    %enoent = arith.constant -2 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %buf = llvm.call @alloc(%c4000) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%buf, %c0, %c4000, %c3, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %a = llvm.call @obj_create(%st, %c1, %buf, %c100) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %h0 = llvm.call @store_stat(%st, %c61) : (!llvm.ptr, i64) -> i64
      %m0 = llvm.call @store_stat(%st, %c62) : (!llvm.ptr, i64) -> i64
      %bad = scf.for %i = %c0 to %c10 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
        %z = llvm.call @obj_size(%st, %a) : (!llvm.ptr, i64) -> i64
        %ne = arith.cmpi ne, %z, %c100 : i64
        %x = arith.extui %ne : i1 to i64
        %n2 = arith.addi %n, %x : i64
        scf.yield %n2 : i64
      }
      %h1 = llvm.call @store_stat(%st, %c61) : (!llvm.ptr, i64) -> i64
      %m1 = llvm.call @store_stat(%st, %c62) : (!llvm.ptr, i64) -> i64
      %res = llvm.call @store_stat(%st, %c60) : (!llvm.ptr, i64) -> i64
      %dh = arith.subi %h1, %h0 : i64
      %dm = arith.subi %m1, %m0 : i64
      %q1 = arith.cmpi eq, %bad, %c0 : i64
      %q2 = arith.cmpi uge, %dh, %c10 : i64
      %q3 = arith.cmpi eq, %dm, %c0 : i64
      %q4 = arith.cmpi sge, %res, %c1 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q34 = arith.andi %q3, %q4 : i1
      %q = arith.andi %q12, %q34 : i1
      %a0 = llvm.call @t_expect(%c0, %q, %c1) : (i64, i1, i64) -> i64
      // Updates through the table.
      %sx = llvm.call @obj_head_pin(%st, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      %w = llvm.call @obj_write(%st, %a, %c100, %buf, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %s1 = llvm.call @obj_size(%st, %a) : (!llvm.ptr, i64) -> i64
      %ap = llvm.call @obj_append(%st, %a, %buf, %c100) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %s2 = llvm.call @obj_size(%st, %a) : (!llvm.ptr, i64) -> i64
      %rb = llvm.call @alloc(%c4000) : (i64) -> !llvm.ptr
      %sr = func.call @hview(%st, %sx, %c0, %rb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %tr = llvm.call @obj_truncate(%st, %a, %c150) : (!llvm.ptr, i64, i64) -> i64
      %s3 = llvm.call @obj_size(%st, %a) : (!llvm.ptr, i64) -> i64
      %sr2 = func.call @hview(%st, %sx, %c0, %rb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %c200 = arith.constant 200 : i64
      %c300 = arith.constant 300 : i64
      %u1 = arith.cmpi eq, %s1, %c200 : i64
      %u2 = arith.cmpi eq, %s2, %c300 : i64
      %u3 = arith.cmpi eq, %sr, %c300 : i64
      %u4 = arith.cmpi eq, %s3, %c150 : i64
      %u5 = arith.cmpi eq, %sr2, %c150 : i64
      %u12 = arith.andi %u1, %u2 : i1
      %u34 = arith.andi %u3, %u4 : i1
      %u1234 = arith.andi %u12, %u34 : i1
      %u = arith.andi %u1234, %u5 : i1
      %c2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect(%a0, %u, %c2) : (i64, i1, i64) -> i64
      // Deleted under an open stream.
      %d = llvm.call @obj_delete(%st, %a) : (!llvm.ptr, i64) -> i64
      %sr3 = func.call @hview(%st, %sx, %c0, %rb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      llvm.call @obj_head_unpin(%st, %sx) : (!llvm.ptr, !llvm.ptr) -> ()
      %s4 = llvm.call @obj_size(%st, %a) : (!llvm.ptr, i64) -> i64
      %none = llvm.call @obj_head_pin(%st, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      %zp = llvm.mlir.zero : !llvm.ptr
      %v1 = arith.cmpi eq, %d, %c0 : i64
      %v2 = arith.cmpi eq, %sr3, %enoent : i64
      %v3 = arith.cmpi eq, %s4, %enoent : i64
      %v4 = llvm.icmp "eq" %none, %zp : !llvm.ptr
      %v12 = arith.andi %v1, %v2 : i1
      %v34 = arith.andi %v3, %v4 : i1
      %v = arith.andi %v12, %v34 : i1
      %a2 = llvm.call @t_expect(%a1, %v, %c3) : (i64, i1, i64) -> i64
      // A remount reads the same sizes from the trees.
      %b = llvm.call @obj_create(%st, %c0, %buf, %c4000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %e0 = llvm.call @store_stat(%st2, %c60) : (!llvm.ptr, i64) -> i64
      %bs = llvm.call @obj_size(%st2, %b) : (!llvm.ptr, i64) -> i64
      %as = llvm.call @obj_size(%st2, %a) : (!llvm.ptr, i64) -> i64
      %w1 = arith.cmpi eq, %e0, %c0 : i64
      %w2 = arith.cmpi eq, %bs, %c4000 : i64
      %w3 = arith.cmpi eq, %as, %enoent : i64
      %w12 = arith.andi %w1, %w2 : i1
      %ww = arith.andi %w12, %w3 : i1
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %ww, %c4) : (i64, i1, i64) -> i64
      llvm.call @free(%rb) : (!llvm.ptr) -> ()
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %x = func.call @done(%st2, %a3) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  // Bytes [0, n) of oid equal the reference buffer ref: 1 | 0.
  func.func private @same(%st: !llvm.ptr, %oid: i64, %ref: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %cap = arith.maxui %n, %c1 : i64
    %b = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %oid, %c0, %b, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %sz = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
    %m = llvm.call @memcmp(%b, %ref, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    %q1 = arith.cmpi eq, %rd, %n : i64
    %q2 = arith.cmpi eq, %sz, %n : i64
    %q3 = arith.cmpi eq, %m, %z32 : i32
    %q12 = arith.andi %q1, %q2 : i1
    %q = arith.andi %q12, %q3 : i1
    return %q : i1
  }
  // `same` with a report: on a mismatch prints the object tag, obj_read's
  // result, obj_size, the first and last differing offsets and the count
  // of differing bytes, so a failure names the damaged range.
  func.func private @same_diag(%st: !llvm.ptr, %oid: i64, %ref: !llvm.ptr, %n: i64, %tag: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %cap = arith.maxui %n, %c1 : i64
    %b = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %oid, %c0, %b, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %sz = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
    %d:3 = scf.for %i = %c0 to %n step %c1 iter_args(%f = %cm1, %l = %cm1, %k = %c0) -> (i64, i64, i64) : i64 {
      %pa = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %ref[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %va = llvm.load %pa : !llvm.ptr -> i8
      %vb = llvm.load %pb : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %va, %vb : i8
      %first = arith.cmpi slt, %f, %c0 : i64
      %setf = arith.andi %ne, %first : i1
      %f2 = arith.select %setf, %i, %f : i64
      %l2 = arith.select %ne, %i, %l : i64
      %k1 = arith.addi %k, %c1 : i64
      %k2 = arith.select %ne, %k1, %k : i64
      scf.yield %f2, %l2, %k2 : i64, i64, i64
    }
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    %q1 = arith.cmpi eq, %rd, %n : i64
    %q2 = arith.cmpi eq, %sz, %n : i64
    %q3 = arith.cmpi eq, %d#2, %c0 : i64
    %q12 = arith.andi %q1, %q2 : i1
    %q = arith.andi %q12, %q3 : i1
    %t = arith.constant true
    %nq = arith.xori %q, %t : i1
    scf.if %nq {
      %m0 = llvm.mlir.addressof @m_ow_obj : !llvm.ptr
      llvm.call @stt_say(%m0, %tag) : (!llvm.ptr, i64) -> ()
      %m1 = llvm.mlir.addressof @m_ow_rd : !llvm.ptr
      llvm.call @stt_say(%m1, %rd) : (!llvm.ptr, i64) -> ()
      %m2 = llvm.mlir.addressof @m_ow_sz : !llvm.ptr
      llvm.call @stt_say(%m2, %sz) : (!llvm.ptr, i64) -> ()
      %m3 = llvm.mlir.addressof @m_ow_off : !llvm.ptr
      llvm.call @stt_say(%m3, %d#0) : (!llvm.ptr, i64) -> ()
      %m4 = llvm.mlir.addressof @m_ow_end : !llvm.ptr
      llvm.call @stt_say(%m4, %d#1) : (!llvm.ptr, i64) -> ()
      %m5 = llvm.mlir.addressof @m_ow_cnt : !llvm.ptr
      llvm.call @stt_say(%m5, %d#2) : (!llvm.ptr, i64) -> ()
    }
    return %q : i1
  }
  // Chunks stored by creating an object of `class` with n bytes of buf:
  // new extents (store_stat 6) plus chunks that deduplicated against an
  // existing extent (store_stat 4).  The objects share their bytes (the
  // byte object's 44 KiB tail chunk equals the image's), so a chunk may be
  // a reference rather than a new extent; both count once.
  func.func private @mk_count(%st: !llvm.ptr, %class: i64, %buf: !llvm.ptr, %n: i64, %oid_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %e0 = llvm.call @store_stat(%st, %c6) : (!llvm.ptr, i64) -> i64
    %u0 = llvm.call @store_stat(%st, %c4) : (!llvm.ptr, i64) -> i64
    %o = llvm.call @obj_create_kind(%st, %c0, %class, %buf, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    llvm.store %o, %oid_out : i64, !llvm.ptr
    %e1 = llvm.call @store_stat(%st, %c6) : (!llvm.ptr, i64) -> i64
    %u1 = llvm.call @store_stat(%st, %c4) : (!llvm.ptr, i64) -> i64
    %de = arith.subi %e1, %e0 : i64
    %du = arith.subi %u1, %u0 : i64
    %d = arith.addi %de, %du : i64
    return %d : i64
  }
  func.func @test_store_assets() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %t = arith.constant true
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %n300 = arith.constant 307200 : i64
    %n600 = arith.constant 614400 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %ref = llvm.call @alloc(%n600) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%ref, %c0, %n600, %c9, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %ki = layout.constant @ASSET_IMAGE
      %ka = layout.constant @ASSET_AUDIO
      %kb = layout.constant @ASSET_BYTES
      // Chunk sizes by class: random bytes are stored raw, one extent (or
      // deduplicated reference) per chunk.
      %ni = func.call @mk_count(%st, %ki, %ref, %n300, %idp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %img = llvm.load %idp : !llvm.ptr -> i64
      %na = func.call @mk_count(%st, %ka, %ref, %n600, %idp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %aud = llvm.load %idp : !llvm.ptr -> i64
      %nb = func.call @mk_count(%st, %kb, %ref, %n300, %idp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %byt = llvm.load %idp : !llvm.ptr -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %ni, %c3, %c1) : (i64, i64, i64, i64) -> i64
      %c2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect_eq(%a0, %na, %c3, %c2) : (i64, i64, i64, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %nb, %c5, %c3) : (i64, i64, i64, i64) -> i64
      %ci = llvm.call @obj_class(%st, %img) : (!llvm.ptr, i64) -> i64
      %ca = llvm.call @obj_class(%st, %aud) : (!llvm.ptr, i64) -> i64
      %cb = llvm.call @obj_class(%st, %byt) : (!llvm.ptr, i64) -> i64
      %v1 = arith.cmpi eq, %ci, %ki : i64
      %v2 = arith.cmpi eq, %ca, %ka : i64
      %v3 = arith.cmpi eq, %cb, %kb : i64
      %s1 = func.call @same(%st, %img, %ref, %n300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %s2 = func.call @same(%st, %aud, %ref, %n600) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %v12 = arith.andi %v1, %v2 : i1
      %v3s = arith.andi %v3, %s1 : i1
      %v123 = arith.andi %v12, %v3s : i1
      %v = arith.andi %v123, %s2 : i1
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %v, %c4) : (i64, i1, i64) -> i64
      // Overwrite across the 128 KiB boundary (small: a delta in chunk 0,
      // and a rewrite of chunk 1), truncate inside chunk 1, append.
      %o1 = arith.constant 131000 : i64
      %w1n = arith.constant 1000 : i64
      %src = llvm.getelementptr %ref[%c9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w1 = llvm.call @obj_write(%st, %img, %o1, %src, %w1n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %dst = llvm.getelementptr %ref[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mm = llvm.call @memmove(%dst, %src, %w1n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %s3 = func.call @same(%st, %img, %ref, %n300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %n200 = arith.constant 204800 : i64
      %tr = llvm.call @obj_truncate(%st, %img, %n200) : (!llvm.ptr, i64, i64) -> i64
      %s4 = func.call @same(%st, %img, %ref, %n200) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %n100 = arith.constant 102400 : i64
      %tail = llvm.getelementptr %ref[%n200] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ap = llvm.call @obj_append(%st, %img, %tail, %n100) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %s5 = func.call @same(%st, %img, %ref, %n300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      // Views through 128 KiB chunks.
      %sb = llvm.call @alloc(%n300) : (i64) -> !llvm.ptr
      %c7000 = arith.constant 7000 : i64
      %sr:2 = scf.while (%o = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %o, %n300 : i64
        %okk = arith.cmpi eq, %e, %c0 : i64
        %go = arith.andi %more, %okk : i1
        scf.condition(%go) %o, %e : i64, i64
      } do {
      ^bb0(%o2: i64, %e2: i64):
        %p = llvm.getelementptr %sb[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %k = func.call @vcopy(%st, %img, %o2, %p) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %kb2 = arith.cmpi sle, %k, %c0 : i64
        %o3 = arith.addi %o2, %k : i64
        %e3 = arith.select %kb2, %c1, %c0 : i64
        scf.yield %o3, %e3 : i64, i64
      }
      %z32 = arith.constant 0 : i32
      %smc = llvm.call @memcmp(%sb, %ref, %n300) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      llvm.call @free(%sb) : (!llvm.ptr) -> ()
      %s6 = arith.cmpi eq, %smc, %z32 : i32
      %u1 = arith.andi %s3, %s4 : i1
      %u2 = arith.andi %s5, %s6 : i1
      %u = arith.andi %u1, %u2 : i1
      %c5x = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %u, %c5x) : (i64, i1, i64) -> i64
      // Clones keep the class and the bytes; a range clone between two
      // image assets shares, one into a byte object copies; both exact.
      %cl = llvm.call @obj_clone(%st, %img) : (!llvm.ptr, i64) -> i64
      %ct = llvm.call @obj_clone_to(%st, %img, %c1) : (!llvm.ptr, i64, i64) -> i64
      %ccl = llvm.call @obj_class(%st, %cl) : (!llvm.ptr, i64) -> i64
      %cct = llvm.call @obj_class(%st, %ct) : (!llvm.ptr, i64) -> i64
      %s7 = func.call @same(%st, %cl, %ref, %n300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %s8 = func.call @same(%st, %ct, %ref, %n300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %z = llvm.mlir.zero : !llvm.ptr
      %img2 = llvm.call @obj_create_kind(%st, %c0, %ki, %z, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %crg = llvm.call @obj_clone_range(%st, %img, %c0, %img2, %c0, %n300) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %s9 = func.call @same(%st, %img2, %ref, %n300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %byt2 = llvm.call @obj_create_kind(%st, %c1, %kb, %z, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %crb = llvm.call @obj_clone_range(%st, %img, %c0, %byt2, %c0, %n300) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %s10 = func.call @same(%st, %byt2, %ref, %n300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %x1 = arith.cmpi eq, %ccl, %ki : i64
      %x2 = arith.cmpi eq, %cct, %ki : i64
      %x3 = arith.cmpi eq, %crg, %c0 : i64
      %x4 = arith.cmpi eq, %crb, %c0 : i64
      %x12 = arith.andi %x1, %x2 : i1
      %x34 = arith.andi %x3, %x4 : i1
      %x78 = arith.andi %s7, %s8 : i1
      %x910 = arith.andi %s9, %s10 : i1
      %xa = arith.andi %x12, %x34 : i1
      %xb = arith.andi %x78, %x910 : i1
      %x = arith.andi %xa, %xb : i1
      %c6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %x, %c6) : (i64, i1, i64) -> i64
      // Typed descriptors.
      %dsz = layout.size @asset_desc
      %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %d2 = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %f3 = arith.constant 3 : i64
      %w640 = arith.constant 640 : i64
      %h480 = arith.constant 480 : i64
      %c4b = arith.constant 4 : i64
      layout.store %f3, %d, @asset_desc::@fmt : i64, !llvm.ptr
      layout.store %w640, %d, @asset_desc::@a : i64, !llvm.ptr
      layout.store %h480, %d, @asset_desc::@b : i64, !llvm.ptr
      layout.store %c4b, %d, @asset_desc::@c : i64, !llvm.ptr
      %g0 = llvm.call @obj_asset_get(%st, %img, %d2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ps = llvm.call @obj_asset_set(%st, %img, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %pb = llvm.call @obj_asset_set(%st, %byt, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %big = arith.constant 16777216 : i64
      layout.store %big, %d2, @asset_desc::@a : i64, !llvm.ptr
      %pr = llvm.call @obj_asset_set(%st, %aud, %d2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %g1 = llvm.call @obj_asset_get(%st2, %img, %d2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %gf = layout.load %d2, @asset_desc::@fmt : !llvm.ptr -> i64
      %ga = layout.load %d2, @asset_desc::@a : !llvm.ptr -> i64
      %gb = layout.load %d2, @asset_desc::@b : !llvm.ptr -> i64
      %gc = layout.load %d2, @asset_desc::@c : !llvm.ptr -> i64
      %s11 = func.call @same(%st2, %img, %ref, %n300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %ci2 = llvm.call @obj_class(%st2, %img) : (!llvm.ptr, i64) -> i64
      %y1 = arith.cmpi eq, %g0, %c0 : i64
      %y2 = arith.cmpi eq, %ps, %c0 : i64
      %y3 = arith.cmpi eq, %pb, %einval : i64
      %y4 = arith.cmpi eq, %pr, %einval : i64
      %y5 = arith.cmpi eq, %g1, %c1 : i64
      %y6 = arith.cmpi eq, %gf, %f3 : i64
      %y7 = arith.cmpi eq, %ga, %w640 : i64
      %y8 = arith.cmpi eq, %gb, %h480 : i64
      %y9 = arith.cmpi eq, %gc, %c4b : i64
      %y10 = arith.cmpi eq, %ci2, %ki : i64
      %ya = arith.andi %y1, %y2 : i1
      %yb = arith.andi %y3, %y4 : i1
      %yc = arith.andi %y5, %y6 : i1
      %yd = arith.andi %y7, %y8 : i1
      %ye = arith.andi %y9, %y10 : i1
      %yab = arith.andi %ya, %yb : i1
      %ycd = arith.andi %yc, %yd : i1
      %yabcd = arith.andi %yab, %ycd : i1
      %ye2 = arith.andi %ye, %s11 : i1
      %y = arith.andi %yabcd, %ye2 : i1
      %c7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect(%a5, %y, %c7) : (i64, i1, i64) -> i64
      %dl = llvm.call @obj_delete(%st2, %img) : (!llvm.ptr, i64) -> i64
      %g2 = llvm.call @obj_asset_get(%st2, %img, %d2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %z1 = arith.cmpi eq, %dl, %c0 : i64
      %z2 = arith.cmpi eq, %g2, %enoent : i64
      %zz = arith.andi %z1, %z2 : i1
      %c8 = arith.constant 8 : i64
      %a7 = llvm.call @t_expect(%a6, %zz, %c8) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      %xx = func.call @done(%st2, %a7) : (!llvm.ptr, i64) -> i64
      scf.yield %xx : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  func.func @test_store_overwrite() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %c20 = arith.constant 20 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %n64k = arith.constant 65536 : i64
    %t = arith.constant true
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %ref = llvm.call @alloc(%n64k) : (i64) -> !llvm.ptr
      %ref2 = llvm.call @alloc(%n64k) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%ref, %c0, %n64k, %c5, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      llvm.call @stt_fill(%ref2, %c0, %n64k, %c5, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %a = llvm.call @obj_create(%st, %c0, %ref, %n64k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %b = llvm.call @obj_create(%st, %c1, %ref2, %n64k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %d0 = llvm.call @store_stat(%st, %c63) : (!llvm.ptr, i64) -> i64
      %w0 = llvm.call @store_stat(%st, %c65) : (!llvm.ptr, i64) -> i64
      // Twelve 100-byte overwrites at 1000 i + 7 (write-hot, never read).
      scf.for %i = %c0 to %c12 step %c1 : i64 {
        %o0 = arith.muli %i, %c1000 : i64
        %c7 = arith.constant 7 : i64
        %o = arith.addi %o0, %c7 : i64
        %src = llvm.getelementptr %ref[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %w = llvm.call @obj_write(%st, %a, %o, %src, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %dst = llvm.getelementptr %ref[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.call @memmove(%dst, %src, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %d1 = llvm.call @store_stat(%st, %c63) : (!llvm.ptr, i64) -> i64
      %w1 = llvm.call @store_stat(%st, %c65) : (!llvm.ptr, i64) -> i64
      %s1 = func.call @same(%st, %a, %ref, %n64k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %dd = arith.subi %d1, %d0 : i64
      %dw = arith.subi %w1, %w0 : i64
      %q1 = arith.cmpi uge, %dd, %c1 : i64
      %q2 = arith.cmpi uge, %dw, %c1 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q = arith.andi %q12, %s1 : i1
      %a0 = llvm.call @t_expect(%c0, %q, %c1) : (i64, i1, i64) -> i64
      // Read-hot: twenty reads, then one small overwrite.
      %rb = llvm.call @alloc(%n64k) : (i64) -> !llvm.ptr
      // 64 reads: still read-hot after three halvings (3 s on a slow host).
      scf.for %i = %c0 to %c64 step %c1 : i64 {
        %x = llvm.call @obj_read(%st, %b, %c0, %rb, %n64k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      }
      llvm.call @free(%rb) : (!llvm.ptr) -> ()
      %h0 = llvm.call @store_stat(%st, %c64) : (!llvm.ptr, i64) -> i64
      %c300 = arith.constant 300 : i64
      %src2 = llvm.getelementptr %ref2[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %wb = llvm.call @obj_write(%st, %b, %c300, %src2, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %dst2 = llvm.getelementptr %ref2[%c300] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m2 = llvm.call @memmove(%dst2, %src2, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %h1 = llvm.call @store_stat(%st, %c64) : (!llvm.ptr, i64) -> i64
      %s2 = func.call @same(%st, %b, %ref2, %n64k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %dh = arith.subi %h1, %h0 : i64
      %u1 = arith.cmpi eq, %dh, %c1 : i64
      %u = arith.andi %u1, %s2 : i1
      %c2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect(%a0, %u, %c2) : (i64, i1, i64) -> i64
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %s3 = func.call @same_diag(%st2, %a, %ref, %n64k, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
      %s4 = func.call @same_diag(%st2, %b, %ref2, %n64k, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i1
      %v = arith.andi %s3, %s4 : i1
      %c3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect(%a1, %v, %c3) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      llvm.call @free(%ref2) : (!llvm.ptr) -> ()
      %x = func.call @done(%st2, %a2) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  func.func @test_store_direct_runs() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c66 = arith.constant 66 : i64
    %c67 = arith.constant 67 : i64
    %c68 = arith.constant 68 : i64
    %n1m = arith.constant 1048576 : i64
    %t = arith.constant true
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %ref = llvm.call @alloc(%n1m) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%ref, %c0, %n1m, %c11, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %d0 = llvm.call @store_stat(%st, %c66) : (!llvm.ptr, i64) -> i64
      %a = llvm.call @obj_create(%st, %c0, %ref, %n1m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %d1 = llvm.call @store_stat(%st, %c66) : (!llvm.ptr, i64) -> i64
      %dd = arith.subi %d1, %d0 : i64
      %a0 = llvm.call @t_expect_eq(%c0, %dd, %c16, %c1) : (i64, i64, i64, i64) -> i64
      %r0 = llvm.call @store_stat(%st, %c67) : (!llvm.ptr, i64) -> i64
      %k0 = llvm.call @store_stat(%st, %c68) : (!llvm.ptr, i64) -> i64
      %s1 = func.call @same(%st, %a, %ref, %n1m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %r1 = llvm.call @store_stat(%st, %c67) : (!llvm.ptr, i64) -> i64
      %k1 = llvm.call @store_stat(%st, %c68) : (!llvm.ptr, i64) -> i64
      %dr = arith.subi %r1, %r0 : i64
      %dk = arith.subi %k1, %k0 : i64
      %c8 = arith.constant 8 : i64
      %dr8 = arith.muli %dr, %c8 : i64
      %q1 = arith.cmpi uge, %dr, %c1 : i64
      %q2 = arith.cmpi eq, %dk, %c16 : i64
      %q3 = arith.cmpi uge, %dk, %dr8 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q123 = arith.andi %q12, %q3 : i1
      %q = arith.andi %q123, %s1 : i1
      %a1 = llvm.call @t_expect(%a0, %q, %c2) : (i64, i1, i64) -> i64
      // Durable through a commit and a remount (a new mount misses the
      // chunk cache, so the runs come from the device).
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %r2 = llvm.call @store_stat(%st2, %c67) : (!llvm.ptr, i64) -> i64
      %s2 = func.call @same(%st2, %a, %ref, %n1m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %r3 = llvm.call @store_stat(%st2, %c67) : (!llvm.ptr, i64) -> i64
      %u1 = arith.cmpi ugt, %r3, %r2 : i64
      %u = arith.andi %u1, %s2 : i1
      %c3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect(%a1, %u, %c3) : (i64, i1, i64) -> i64
      // Overwrite 300 KiB in the middle (direct again), read through runs.
      %n300 = arith.constant 307200 : i64
      %o = arith.constant 300000 : i64
      %src = llvm.getelementptr %ref[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = llvm.call @obj_write(%st2, %a, %o, %src, %n300) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %dst = llvm.getelementptr %ref[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mv = llvm.call @memmove(%dst, %src, %n300) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %s3 = func.call @same(%st2, %a, %ref, %n1m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %s3, %c4) : (i64, i1, i64) -> i64
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      %x = func.call @done(%st2, %a3) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  // Bytes of the view at off through the pinned head rec, copied to dst.
  func.func private @hview(%st: !llvm.ptr, %rec: !llvm.ptr, %off: i64, %dst: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = llvm.call @obj_head_view(%st, %rec, %off, %c0, %pp, %rp) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    func.call @vdone(%n, %pp, %rp, %dst) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %n : i64
  }
  // Bytes of the view of oid at off, copied to dst.
  func.func private @vcopy(%st: !llvm.ptr, %oid: i64, %off: i64, %dst: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = llvm.call @obj_read_view(%st, %oid, %off, %c0, %pp, %rp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    func.call @vdone(%n, %pp, %rp, %dst) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %n : i64
  }
  // Copies n > 0 view bytes to dst and drops the view's reference.
  func.func private @vdone(%n: i64, %pp: !llvm.ptr, %rp: !llvm.ptr, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    scf.if %some {
      %v = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %r = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %mc = llvm.call @memmove(%dst, %v, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @cache_release(%r) : (!llvm.ptr) -> ()
    }
    return
  }
}
