// Resident name index and tracing collection tests on the scratch disk
// "r0store" (case store).
//
// test_store_names: a directory's first lookup mirrors it (store_stat 43
//   counts the miss), later lookups and a negative lookup are answered
//   from RAM (42 hits, 43 unchanged); growing it past 16 entries promotes
//   its small vector to an ART (44 + 1) and every name still resolves;
//   unlink, rename within the directory and into another mirrored one are
//   visible at once without misses; prefix listings of the ART directory
//   (in batches of @VIEW_BATCH) and of a small one return exactly the
//   names with the prefix in name order, a full listing every name; after
//   a remount (counters zero but one promotion: the mount preloads every
//   shard's mirror, the ART directory included) the same lookups and
//   listings give the same answers, without a miss.
// test_store_gc: a ROOT collection reaches object A, whose own collection
//   points to B, whose collection points back to A (a reachable cycle);
//   C and D point to each other and E points nowhere; A to E are members
//   of a TRACED collection, F only of a NONE one.  A tracing collection
//   marks 3 ids (the root and A, B), deletes C, D and E (store_stat 45-47)
//   with C's own collection, keeps A, B and F.  The policies survive a
//   remount; giving up the root (policy NONE) lets the next collection
//   delete A and B, and F stays.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @coll_set_policy(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @coll_policy(!llvm.ptr, i64, i64) -> i64
  llvm.func @store_trace_gc(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @view_mkdir(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_link(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @view_unlink(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_rename(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_lookup(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_list(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @view_list_prefix(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64

  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("names test: failed check \00")
  llvm.mlir.global internal constant @w_d("d")
  llvm.mlir.global internal constant @w_e("e")
  llvm.mlir.global internal constant @w_x("x")
  llvm.mlir.global internal constant @w_y("y")
  llvm.mlir.global internal constant @w_b("b")
  llvm.mlir.global internal constant @w_xa("xa")
  llvm.mlir.global internal constant @w_xb("xb")
  llvm.mlir.global internal constant @w_zz("zz")
  llvm.mlir.global internal constant @w_m08("m08")
  llvm.mlir.global internal constant @w_n1("n1")
  llvm.mlir.global internal constant @w_n2("n2")

  // Fresh 2-shard volume on r0store into *out: (true, 0), else (false,
  // skip or failure status).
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

  // ---- names ----------------------------------------------------------------
  // "n" and two decimal digits of i into buf; the length 3.
  func.func private @nm(%buf: !llvm.ptr, %i: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 110 : i8
    llvm.store %n, %buf : i8, !llvm.ptr
    %hi = arith.divui %i, %c10 : i64
    %lo = arith.remui %i, %c10 : i64
    %h = arith.addi %hi, %c48 : i64
    %l = arith.addi %lo, %c48 : i64
    %h8 = arith.trunci %h : i64 to i8
    %l8 = arith.trunci %l : i64 to i8
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %h8, %p1 : i8, !llvm.ptr
    llvm.store %l8, %p2 : i8, !llvm.ptr
    return %c3 : i64
  }
  // Looks up "n<i>" in dir: acc, or code when it is not want.
  func.func private @look(%acc: i64, %st: !llvm.ptr, %dir: i64, %i: i64, %want: i64, %code: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %buf = llvm.alloca %c1 x !llvm.array<4 x i8> : (i64) -> !llvm.ptr
    %n = func.call @nm(%buf, %i) : (!llvm.ptr, i64) -> i64
    %o = llvm.call @view_lookup(%st, %dir, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r = llvm.call @t_expect_eq(%acc, %o, %want, %code) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }
  func.func private @link(%acc: i64, %st: !llvm.ptr, %dir: i64, %i: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %buf = llvm.alloca %c1 x !llvm.array<4 x i8> : (i64) -> !llvm.ptr
    %n = func.call @nm(%buf, %i) : (!llvm.ptr, i64) -> i64
    %oid = arith.addi %i, %c256 : i64
    %l = llvm.call @view_link(%st, %dir, %buf, %n, %oid) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r = llvm.call @t_expect_eq(%acc, %l, %c0, %code) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }
  // Listing recorder.  cx words: 0 entries, 1 order failures, 2 previous
  // name length (-1 none); bytes 24..279 the previous name; words 35..
  // the first 64 object ids.
  func.func private @cb_rec(%cx: !llvm.ptr, %oid: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %z32 = arith.constant 0 : i32
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %prev = llvm.getelementptr %cx[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %cnt = llvm.load %cx : !llvm.ptr -> i64
    %pl = llvm.load %p2 : !llvm.ptr -> i64
    %first = arith.cmpi slt, %pl, %c0 : i64
    %ok = scf.if %first -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %m = arith.minui %pl, %n : i64
      %c = llvm.call @memcmp(%prev, %name, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %lt = arith.cmpi slt, %c, %z32 : i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      %shorter = arith.cmpi ult, %pl, %n : i64
      %tie = arith.andi %eq, %shorter : i1
      %o = arith.ori %lt, %tie : i1
      scf.yield %o : i1
    }
    scf.if %ok {
    } else {
      %b = llvm.load %p1 : !llvm.ptr -> i64
      %b1 = arith.addi %b, %c1 : i64
      llvm.store %b1, %p1 : i64, !llvm.ptr
    }
    %mc = llvm.call @memcpy(%prev, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %n, %p2 : i64, !llvm.ptr
    %room = arith.cmpi ult, %cnt, %c64 : i64
    scf.if %room {
      %c35 = arith.constant 35 : i64
      %at = arith.addi %cnt, %c35 : i64
      %q = llvm.getelementptr %cx[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %oid, %q : i64, !llvm.ptr
    }
    %cnt1 = arith.addi %cnt, %c1 : i64
    llvm.store %cnt1, %cx : i64, !llvm.ptr
    return %c0 : i64
  }
  // Lists dir (prefix pfx, plen) into cx: acc, or code + (0 result, 1
  // count, 2 order, 3 ids: want first, first + 1, ... when step is 1).
  func.func private @list(%acc: i64, %st: !llvm.ptr, %dir: i64, %pfx: !llvm.ptr, %plen: i64, %cx: !llvm.ptr, %want: i64, %first: i64, %step: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c35 = arith.constant 35 : i64
    %cm1 = arith.constant -1 : i64
    llvm.store %c0, %cx : i64, !llvm.ptr
    %p1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %p1 : i64, !llvm.ptr
    llvm.store %cm1, %p2 : i64, !llvm.ptr
    %fp = work.fn_addr @cb_rec
    %n = llvm.call @view_list_prefix(%st, %dir, %pfx, %plen, %fp, %cx) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %a0 = llvm.call @t_expect_eq(%acc, %n, %want, %code) : (i64, i64, i64, i64) -> i64
    %cnt = llvm.load %cx : !llvm.ptr -> i64
    %k1 = arith.addi %code, %c1 : i64
    %a1 = llvm.call @t_expect_eq(%a0, %cnt, %want, %k1) : (i64, i64, i64, i64) -> i64
    %bad = llvm.load %p1 : !llvm.ptr -> i64
    %k2 = arith.addi %code, %c2 : i64
    %a2 = llvm.call @t_expect_eq(%a1, %bad, %c0, %k2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.addi %code, %c3 : i64
    %ids = arith.muli %cnt, %step : i64
    %a3 = scf.for %j = %c0 to %ids step %c1 iter_args(%a = %a2) -> (i64) : i64 {
      %at = arith.addi %j, %c35 : i64
      %q = llvm.getelementptr %cx[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.load %q : !llvm.ptr -> i64
      %w = arith.addi %first, %j : i64
      %e = llvm.call @t_expect_eq(%a, %o, %w, %k3) : (i64, i64, i64, i64) -> i64
      scf.yield %e : i64
    }
    return %a3 : i64
  }

  func.func @test_store_names() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c15 = arith.constant 15 : i64
    %c30 = arith.constant 30 : i64
    %k42 = arith.constant 42 : i64
    %k43 = arith.constant 43 : i64
    %k44 = arith.constant 44 : i64
    %enoent = arith.constant -2 : i64
    %t = arith.constant true
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %c1k = arith.constant 1024 : i64
      %cx = llvm.call @alloc_zeroed(%c1k) : (i64) -> !llvm.ptr
      %wd = llvm.mlir.addressof @w_d : !llvm.ptr
      %d = llvm.call @view_mkdir(%st, %c0, %wd, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %dok = arith.cmpi sgt, %d, %c0 : i64
      %a0 = llvm.call @t_expect(%c0, %dok, %c1) : (i64, i1, i64) -> i64
      %a1 = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %a0) -> (i64) : i64 {
        %x = func.call @link(%a, %st, %d, %i, %c2) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      // First lookup: a miss that mirrors the directory.
      %m0 = llvm.call @store_stat(%st, %k43) : (!llvm.ptr, i64) -> i64
      %v103 = arith.constant 259 : i64
      %a2 = func.call @look(%a1, %st, %d, %c3, %v103, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %m1 = llvm.call @store_stat(%st, %k43) : (!llvm.ptr, i64) -> i64
      %m0p = arith.addi %m0, %c1 : i64
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %m1, %m0p, %c4) : (i64, i64, i64, i64) -> i64
      // Hits, a negative one included.
      %h1 = llvm.call @store_stat(%st, %k42) : (!llvm.ptr, i64) -> i64
      %v105 = arith.constant 261 : i64
      %a4 = func.call @look(%a3, %st, %d, %c5, %v105, %c5) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %wzz = llvm.mlir.addressof @w_zz : !llvm.ptr
      %nz = llvm.call @view_lookup(%st, %d, %wzz, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %c6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect_eq(%a4, %nz, %enoent, %c6) : (i64, i64, i64, i64) -> i64
      %h2 = llvm.call @store_stat(%st, %k42) : (!llvm.ptr, i64) -> i64
      %h1p = arith.addi %h1, %c2 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %h2, %h1p, %c7) : (i64, i64, i64, i64) -> i64
      %m2 = llvm.call @store_stat(%st, %k43) : (!llvm.ptr, i64) -> i64
      %a7 = llvm.call @t_expect_eq(%a6, %m2, %m1, %c8) : (i64, i64, i64, i64) -> i64
      // Growth past 16 entries: one promotion.
      %p0 = llvm.call @store_stat(%st, %k44) : (!llvm.ptr, i64) -> i64
      %a8 = scf.for %i = %c10 to %c30 step %c1 iter_args(%a = %a7) -> (i64) : i64 {
        %x = func.call @link(%a, %st, %d, %i, %c9) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      %p1 = llvm.call @store_stat(%st, %k44) : (!llvm.ptr, i64) -> i64
      %p0p = arith.addi %p0, %c1 : i64
      %a9 = llvm.call @t_expect_eq(%a8, %p1, %p0p, %c10) : (i64, i64, i64, i64) -> i64
      %c256 = arith.constant 256 : i64
      %c11 = arith.constant 11 : i64
      %a10 = scf.for %i = %c0 to %c30 step %c1 iter_args(%a = %a9) -> (i64) : i64 {
        %w = arith.addi %i, %c256 : i64
        %x = func.call @look(%a, %st, %d, %i, %w, %c11) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      %m3 = llvm.call @store_stat(%st, %k43) : (!llvm.ptr, i64) -> i64
      %c12 = arith.constant 12 : i64
      %a11 = llvm.call @t_expect_eq(%a10, %m3, %m1, %c12) : (i64, i64, i64, i64) -> i64
      // Unlink and renames, visible at once.
      %nb = llvm.alloca %c1 x !llvm.array<4 x i8> : (i64) -> !llvm.ptr
      %n7 = func.call @nm(%nb, %c7) : (!llvm.ptr, i64) -> i64
      %u = llvm.call @view_unlink(%st, %d, %nb, %n7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %v107 = arith.constant 263 : i64
      %c13 = arith.constant 13 : i64
      %a12 = llvm.call @t_expect_eq(%a11, %u, %v107, %c13) : (i64, i64, i64, i64) -> i64
      %c14 = arith.constant 14 : i64
      %a13 = func.call @look(%a12, %st, %d, %c7, %enoent, %c14) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %n8 = func.call @nm(%nb, %c8) : (!llvm.ptr, i64) -> i64
      %wm08 = llvm.mlir.addressof @w_m08 : !llvm.ptr
      %rn = llvm.call @view_rename(%st, %d, %nb, %n8, %d, %wm08, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %a14 = llvm.call @t_expect_eq(%a13, %rn, %c0, %c15) : (i64, i64, i64, i64) -> i64
      %c16 = arith.constant 16 : i64
      %a15 = func.call @look(%a14, %st, %d, %c8, %enoent, %c16) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %lm = llvm.call @view_lookup(%st, %d, %wm08, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %v108 = arith.constant 264 : i64
      %c17 = arith.constant 17 : i64
      %a16 = llvm.call @t_expect_eq(%a15, %lm, %v108, %c17) : (i64, i64, i64, i64) -> i64
      %we = llvm.mlir.addressof @w_e : !llvm.ptr
      %e = llvm.call @view_mkdir(%st, %c0, %we, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %eok = arith.cmpi sgt, %e, %c0 : i64
      %c18 = arith.constant 18 : i64
      %a17 = llvm.call @t_expect(%a16, %eok, %c18) : (i64, i1, i64) -> i64
      %wy = llvm.mlir.addressof @w_y : !llvm.ptr
      %ly = llvm.call @view_lookup(%st, %e, %wy, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %c19 = arith.constant 19 : i64
      %a18 = llvm.call @t_expect_eq(%a17, %ly, %enoent, %c19) : (i64, i64, i64, i64) -> i64
      %n9 = func.call @nm(%nb, %c9) : (!llvm.ptr, i64) -> i64
      %wx = llvm.mlir.addressof @w_x : !llvm.ptr
      %rn2 = llvm.call @view_rename(%st, %d, %nb, %n9, %e, %wx, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %c20 = arith.constant 20 : i64
      %a19 = llvm.call @t_expect_eq(%a18, %rn2, %c0, %c20) : (i64, i64, i64, i64) -> i64
      %m4 = llvm.call @store_stat(%st, %k43) : (!llvm.ptr, i64) -> i64
      %lx = llvm.call @view_lookup(%st, %e, %wx, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %v109 = arith.constant 265 : i64
      %c21 = arith.constant 21 : i64
      %a20 = llvm.call @t_expect_eq(%a19, %lx, %v109, %c21) : (i64, i64, i64, i64) -> i64
      %c22 = arith.constant 22 : i64
      %a21 = func.call @look(%a20, %st, %d, %c9, %enoent, %c22) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %m5 = llvm.call @store_stat(%st, %k43) : (!llvm.ptr, i64) -> i64
      %c23 = arith.constant 23 : i64
      %a22 = llvm.call @t_expect_eq(%a21, %m5, %m4, %c23) : (i64, i64, i64, i64) -> i64
      // A small directory's prefix listing: x, xa, xb (not b).
      %wxa = llvm.mlir.addressof @w_xa : !llvm.ptr
      %wxb = llvm.mlir.addressof @w_xb : !llvm.ptr
      %wb = llvm.mlir.addressof @w_b : !llvm.ptr
      %v200 = arith.constant 266 : i64
      %v201 = arith.constant 267 : i64
      %v202 = arith.constant 300 : i64
      %l1 = llvm.call @view_link(%st, %e, %wxa, %c2, %v200) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %l2 = llvm.call @view_link(%st, %e, %wxb, %c2, %v201) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %l3 = llvm.call @view_link(%st, %e, %wb, %c1, %v202) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %l12 = arith.minsi %l1, %l2 : i64
      %l123 = arith.minsi %l12, %l3 : i64
      %c24 = arith.constant 24 : i64
      %a23 = llvm.call @t_expect_eq(%a22, %l123, %c0, %c24) : (i64, i64, i64, i64) -> i64
      %c100 = arith.constant 100 : i64
      %a24 = func.call @list(%a23, %st, %e, %wx, %c1, %cx, %c3, %v109, %c1, %c100) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      // The ART directory: prefixes n1 and n2, then everything (two
      // batches of @VIEW_BATCH).
      %wn1 = llvm.mlir.addressof @w_n1 : !llvm.ptr
      %wn2 = llvm.mlir.addressof @w_n2 : !llvm.ptr
      %v110 = arith.constant 266 : i64
      %v120 = arith.constant 276 : i64
      %c110 = arith.constant 110 : i64
      %a25 = func.call @list(%a24, %st, %d, %wn1, %c2, %cx, %c10, %v110, %c1, %c110) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %c120 = arith.constant 120 : i64
      %a26 = func.call @list(%a25, %st, %d, %wn2, %c2, %cx, %c10, %v120, %c1, %c120) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %c28 = arith.constant 28 : i64
      %c130 = arith.constant 130 : i64
      %a27 = func.call @list(%a26, %st, %d, %wd, %c0, %cx, %c28, %v108, %c0, %c130) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      %c35 = arith.constant 35 : i64
      %fo = llvm.getelementptr %cx[%c35] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %first = llvm.load %fo : !llvm.ptr -> i64
      %c25 = arith.constant 25 : i64
      %a28 = llvm.call @t_expect_eq(%a27, %first, %v108, %c25) : (i64, i64, i64, i64) -> i64
      // Remount: a preloaded mirror, the same answers.
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %c26 = arith.constant 26 : i64
      %a29 = llvm.call @t_expect_eq(%a28, %rm, %c0, %c26) : (i64, i64, i64, i64) -> i64
      %rmok = arith.cmpi eq, %rm, %c0 : i64
      %res = scf.if %rmok -> (i64) {
        %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %h0 = llvm.call @store_stat(%st2, %k42) : (!llvm.ptr, i64) -> i64
        %q0 = llvm.call @store_stat(%st2, %k44) : (!llvm.ptr, i64) -> i64
        %mz = llvm.call @store_stat(%st2, %k43) : (!llvm.ptr, i64) -> i64
        %hm = arith.addi %h0, %mz : i64
        %c27 = arith.constant 27 : i64
        %b00 = llvm.call @t_expect_eq(%a29, %hm, %c0, %c27) : (i64, i64, i64, i64) -> i64
        %c28e = arith.constant 28 : i64
        %b0 = llvm.call @t_expect_eq(%b00, %q0, %c1, %c28e) : (i64, i64, i64, i64) -> i64
        %v115 = arith.constant 271 : i64
        %c31 = arith.constant 31 : i64
        %b1 = func.call @look(%b0, %st2, %d, %c15, %v115, %c31) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
        %c32 = arith.constant 32 : i64
        %b2 = func.call @look(%b1, %st2, %d, %c7, %enoent, %c32) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
        %lm2 = llvm.call @view_lookup(%st2, %d, %wm08, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %c33 = arith.constant 33 : i64
        %b3a = llvm.call @t_expect_eq(%b2, %lm2, %v108, %c33) : (i64, i64, i64, i64) -> i64
        %mz2 = llvm.call @store_stat(%st2, %k43) : (!llvm.ptr, i64) -> i64
        %c29e = arith.constant 29 : i64
        %b3 = llvm.call @t_expect_eq(%b3a, %mz2, %c0, %c29e) : (i64, i64, i64, i64) -> i64
        %c140 = arith.constant 140 : i64
        %b4 = func.call @list(%b3, %st2, %d, %wn1, %c2, %cx, %c10, %v110, %c1, %c140) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
        %c150 = arith.constant 150 : i64
        %b5 = func.call @list(%b4, %st2, %d, %wd, %c0, %cx, %c28, %v108, %c0, %c150) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
        %c160 = arith.constant 160 : i64
        %b6 = func.call @list(%b5, %st2, %e, %wx, %c1, %cx, %c3, %v109, %c1, %c160) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
        %fin = func.call @done(%st2, %b6) : (!llvm.ptr, i64) -> i64
        scf.yield %fin : i64
      } else {
        scf.yield %a29 : i64
      }
      llvm.call @free(%cx) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  // ---- tracing collection ---------------------------------------------------
  func.func private @mk(%st: !llvm.ptr, %shard: i64, %seed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c100 = arith.constant 100 : i64
    %buf = llvm.call @alloc(%c100) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %c100, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %shard, %buf, %c100) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %id : i64
  }
  // acc, or code unless obj_size(oid) says live (live) or -ENOENT (!live).
  func.func private @alive(%acc: i64, %st: !llvm.ptr, %oid: i64, %live: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %s = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
    %is = arith.cmpi sge, %s, %c0 : i64
    %gone = arith.cmpi eq, %s, %enoent : i64
    %ok = arith.select %live, %is, %gone : i1
    %r = llvm.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }
  // coll_put that must succeed (0 inserted).
  func.func private @put(%acc: i64, %st: !llvm.ptr, %shard: i64, %coll: i64, %key: i64, %oid: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %p = llvm.call @coll_put(%st, %shard, %coll, %key, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r = llvm.call @t_expect_eq(%acc, %p, %c0, %code) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }
  func.func @test_store_gc() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c56 = arith.constant 56 : i64
    %enoent = arith.constant -2 : i64
    %t = arith.constant true
    %f = arith.constant false
    %root = arith.constant 77 : i64
    %traced = arith.constant 88 : i64
    %plain = arith.constant 99 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %res = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      %oa = func.call @mk(%st, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
      %ob = func.call @mk(%st, %c1, %c2) : (!llvm.ptr, i64, i64) -> i64
      %oc = func.call @mk(%st, %c0, %c3) : (!llvm.ptr, i64, i64) -> i64
      %od = func.call @mk(%st, %c1, %c4) : (!llvm.ptr, i64, i64) -> i64
      %oe = func.call @mk(%st, %c0, %c5) : (!llvm.ptr, i64, i64) -> i64
      %c6 = arith.constant 6 : i64
      %of = func.call @mk(%st, %c1, %c6) : (!llvm.ptr, i64, i64) -> i64
      %proot = layout.constant @CPOL_ROOT
      %ptraced = layout.constant @CPOL_TRACED
      %pnone = layout.constant @CPOL_NONE
      %s1 = llvm.call @coll_set_policy(%st, %c0, %root, %proot) : (!llvm.ptr, i64, i64, i64) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %s1, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %s2 = llvm.call @coll_set_policy(%st, %c0, %traced, %ptraced) : (!llvm.ptr, i64, i64, i64) -> i64
      %a1 = llvm.call @t_expect_eq(%a0, %s2, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %a2 = func.call @put(%a1, %st, %c0, %traced, %c1, %oa, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %a3 = func.call @put(%a2, %st, %c0, %traced, %c2, %ob, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %a4 = func.call @put(%a3, %st, %c0, %traced, %c3, %oc, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %a5 = func.call @put(%a4, %st, %c0, %traced, %c4, %od, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %a6 = func.call @put(%a5, %st, %c0, %traced, %c5, %oe, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      // Root -> A; A <-> B; C <-> D; F only in a NONE collection.
      %a7 = func.call @put(%a6, %st, %c0, %root, %c1, %oa, %c4) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %sa = arith.shrui %oa, %c56 : i64
      %sb = arith.shrui %ob, %c56 : i64
      %sc = arith.shrui %oc, %c56 : i64
      %sd = arith.shrui %od, %c56 : i64
      %a8 = func.call @put(%a7, %st, %sa, %oa, %c1, %ob, %c5) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %a9 = func.call @put(%a8, %st, %sb, %ob, %c1, %oa, %c6) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %c7 = arith.constant 7 : i64
      %a10 = func.call @put(%a9, %st, %sc, %oc, %c1, %od, %c7) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %c8 = arith.constant 8 : i64
      %a11 = func.call @put(%a10, %st, %sd, %od, %c1, %oc, %c8) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %c9 = arith.constant 9 : i64
      %a12 = func.call @put(%a11, %st, %c1, %plain, %c1, %of, %c9) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %g = llvm.call @store_trace_gc(%st, %res) : (!llvm.ptr, !llvm.ptr) -> i64
      %c10 = arith.constant 10 : i64
      %a13 = llvm.call @t_expect_eq(%a12, %g, %c3, %c10) : (i64, i64, i64, i64) -> i64
      %mk = llvm.load %res : !llvm.ptr -> i64
      %r1 = llvm.getelementptr %res[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %sw = llvm.load %r1 : !llvm.ptr -> i64
      %c11 = arith.constant 11 : i64
      %a14 = llvm.call @t_expect_eq(%a13, %sw, %c3, %c11) : (i64, i64, i64, i64) -> i64
      %c12 = arith.constant 12 : i64
      %a15 = llvm.call @t_expect_eq(%a14, %mk, %c3, %c12) : (i64, i64, i64, i64) -> i64
      %c13 = arith.constant 13 : i64
      %a16 = func.call @alive(%a15, %st, %oa, %t, %c13) : (i64, !llvm.ptr, i64, i1, i64) -> i64
      %c14 = arith.constant 14 : i64
      %a17 = func.call @alive(%a16, %st, %ob, %t, %c14) : (i64, !llvm.ptr, i64, i1, i64) -> i64
      %c15 = arith.constant 15 : i64
      %a18 = func.call @alive(%a17, %st, %oc, %f, %c15) : (i64, !llvm.ptr, i64, i1, i64) -> i64
      %c16 = arith.constant 16 : i64
      %a19 = func.call @alive(%a18, %st, %od, %f, %c16) : (i64, !llvm.ptr, i64, i1, i64) -> i64
      %c17 = arith.constant 17 : i64
      %a20 = func.call @alive(%a19, %st, %oe, %f, %c17) : (i64, !llvm.ptr, i64, i1, i64) -> i64
      %c18 = arith.constant 18 : i64
      %a21 = func.call @alive(%a20, %st, %of, %t, %c18) : (i64, !llvm.ptr, i64, i1, i64) -> i64
      // C's own collection (its edge to D) went with it.
      %ce = llvm.call @coll_get(%st, %sc, %oc, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      %c19 = arith.constant 19 : i64
      %a22 = llvm.call @t_expect_eq(%a21, %ce, %enoent, %c19) : (i64, i64, i64, i64) -> i64
      %k45 = arith.constant 45 : i64
      %k47 = arith.constant 47 : i64
      %cy = llvm.call @store_stat(%st, %k45) : (!llvm.ptr, i64) -> i64
      %c20 = arith.constant 20 : i64
      %a23 = llvm.call @t_expect_eq(%a22, %cy, %c1, %c20) : (i64, i64, i64, i64) -> i64
      %ts = llvm.call @store_stat(%st, %k47) : (!llvm.ptr, i64) -> i64
      %c21 = arith.constant 21 : i64
      %a24 = llvm.call @t_expect_eq(%a23, %ts, %c3, %c21) : (i64, i64, i64, i64) -> i64
      // The policies survive a remount.
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %c22 = arith.constant 22 : i64
      %a25 = llvm.call @t_expect_eq(%a24, %rm, %c0, %c22) : (i64, i64, i64, i64) -> i64
      %rmok = arith.cmpi eq, %rm, %c0 : i64
      %fin = scf.if %rmok -> (i64) {
        %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %q1 = llvm.call @coll_policy(%st2, %c0, %root) : (!llvm.ptr, i64, i64) -> i64
        %c23 = arith.constant 23 : i64
        %b0 = llvm.call @t_expect_eq(%a25, %q1, %proot, %c23) : (i64, i64, i64, i64) -> i64
        %q2 = llvm.call @coll_policy(%st2, %c0, %traced) : (!llvm.ptr, i64, i64) -> i64
        %c24 = arith.constant 24 : i64
        %b1 = llvm.call @t_expect_eq(%b0, %q2, %ptraced, %c24) : (i64, i64, i64, i64) -> i64
        %q3 = llvm.call @coll_policy(%st2, %c1, %plain) : (!llvm.ptr, i64, i64) -> i64
        %c25 = arith.constant 25 : i64
        %b2 = llvm.call @t_expect_eq(%b1, %q3, %pnone, %c25) : (i64, i64, i64, i64) -> i64
        // Giving up the root lets A and B go; F stays.
        %s3 = llvm.call @coll_set_policy(%st2, %c0, %root, %pnone) : (!llvm.ptr, i64, i64, i64) -> i64
        %c26 = arith.constant 26 : i64
        %b3 = llvm.call @t_expect_eq(%b2, %s3, %c0, %c26) : (i64, i64, i64, i64) -> i64
        %g2 = llvm.call @store_trace_gc(%st2, %res) : (!llvm.ptr, !llvm.ptr) -> i64
        %c27 = arith.constant 27 : i64
        %b4 = llvm.call @t_expect_eq(%b3, %g2, %c2, %c27) : (i64, i64, i64, i64) -> i64
        %c28 = arith.constant 28 : i64
        %b5 = func.call @alive(%b4, %st2, %oa, %f, %c28) : (i64, !llvm.ptr, i64, i1, i64) -> i64
        %c29 = arith.constant 29 : i64
        %b6 = func.call @alive(%b5, %st2, %ob, %f, %c29) : (i64, !llvm.ptr, i64, i1, i64) -> i64
        %c30 = arith.constant 30 : i64
        %b7 = func.call @alive(%b6, %st2, %of, %t, %c30) : (i64, !llvm.ptr, i64, i1, i64) -> i64
        %q4 = llvm.call @coll_policy(%st2, %c0, %root) : (!llvm.ptr, i64, i64) -> i64
        %c31 = arith.constant 31 : i64
        %b8 = llvm.call @t_expect_eq(%b7, %q4, %pnone, %c31) : (i64, i64, i64, i64) -> i64
        %x = func.call @done(%st2, %b8) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %a25 : i64
      }
      scf.yield %fin : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }
}
