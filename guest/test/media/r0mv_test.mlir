// media/r0mv: remuxing the AVI and GIF fixtures (media/avi_test.mlir,
// media/codec/gif_anim_test.mlir) into store objects with r0mv_write and
// reading them back with video_open / r0mv_open: identical frame timing,
// key frames, flags and unit bytes, units never crossing a 64 KiB store
// chunk, audio interleaved by pts after the video at equal times, and
// rejection of a corrupt or truncated file.  Needs the video case's store
// disk.  Each test returns 0 or the number of the first failed check.
// test_r0mv_write_par: a synthetic MJPEG track of 160 units of 3-61 KiB of
// pseudo-random bytes in memory, written with r0mv_write (units copied in
// groups by a blocking parallel loop) and, as the serial reference, with
// the former per-unit copy (an obj_create of the same header and index,
// then one read and one obj_write per unit in presentation order) into a
// second object: both objects are byte-identical and every unit reads
// back at its index offset; prints "bench r0mv_write n <bytes> serial_us
// .. par_us .." with the best of three alternating rounds of each.
module {
  llvm.mlir.global external constant @vfx_mjpeg_avi() : !llvm.array<19178 x i8>
  llvm.mlir.global external constant @vfx_legacy_avi() : !llvm.array<9124 x i8>
  llvm.mlir.global external constant @vfx_dispose_gif() : !llvm.array<461 x i8>
  llvm.mlir.global internal constant @m_nostore("no store\00")
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @msrc_store(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @msrc_read(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @video_open(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @video_track_free(!llvm.ptr)
  llvm.func @r0mv_write(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @t_msrc_mem(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @t_fail(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @mix64(i64) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  llvm.mlir.global internal constant @n_wr("r0mv_write\00")

  func.func private @vf(%base: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @vframe
    %o = arith.muli %i, %sz : i64
    %e = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }

  // Unit i of the two lists: same size, pts, key, flags and bytes; the
  // second's placed by the 64 KiB rule.  Codes base .. base + 3.
  func.func private @same_unit(%acc: i64, %f1: !llvm.ptr, %s1: !llvm.ptr, %f2: !llvm.ptr, %s2: !llvm.ptr, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %chunk = arith.constant 65536 : i64
    %mask = arith.constant 65535 : i64
    %sz1 = layout.load %f1, @vframe::@size : !llvm.ptr -> i64
    %sz2 = layout.load %f2, @vframe::@size : !llvm.ptr -> i64
    %p1 = layout.load %f1, @vframe::@pts : !llvm.ptr -> i64
    %p2 = layout.load %f2, @vframe::@pts : !llvm.ptr -> i64
    %k1 = layout.load %f1, @vframe::@key : !llvm.ptr -> i64
    %k2 = layout.load %f2, @vframe::@key : !llvm.ptr -> i64
    %l1 = layout.load %f1, @vframe::@flags : !llvm.ptr -> i64
    %l2 = layout.load %f2, @vframe::@flags : !llvm.ptr -> i64
    %o1 = layout.load %f1, @vframe::@off : !llvm.ptr -> i64
    %o2 = layout.load %f2, @vframe::@off : !llvm.ptr -> i64
    %a1 = func.call @t_expect_eq(%acc, %sz2, %sz1, %base) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %p2, %p1, %base) : (i64, i64, i64, i64) -> i64
    %b1 = arith.addi %base, %c1 : i64
    %a3 = func.call @t_expect_eq(%a2, %k2, %k1, %b1) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %l2, %l1, %b1) : (i64, i64, i64, i64) -> i64
    %in = arith.andi %o2, %mask : i64
    %end = arith.addi %in, %sz2 : i64
    %nocross = arith.cmpi ule, %end, %chunk : i64
    %b2 = arith.addi %base, %c2 : i64
    %a5 = func.call @t_expect(%a4, %nocross, %b2) : (i64, i1, i64) -> i64
    %n = arith.maxui %sz1, %c1 : i64
    %x = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %y = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %r1 = llvm.call @msrc_read(%s1, %o1, %x, %sz1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r2 = llvm.call @msrc_read(%s2, %o2, %y, %sz1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %m = llvm.call @memcmp(%x, %y, %sz1) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %eq = arith.cmpi eq, %m, %z : i32
    %r1ok = arith.cmpi eq, %r1, %sz1 : i64
    %r2ok = arith.cmpi eq, %r2, %sz1 : i64
    %rok = arith.andi %r1ok, %r2ok : i1
    %same = arith.andi %eq, %rok : i1
    %b3 = arith.addi %base, %c3 : i64
    %a6 = func.call @t_expect(%a5, %same, %b3) : (i64, i1, i64) -> i64
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%y) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  // Stores buf[0, len) as an object, remuxes it and compares the tracks.
  // Returns (acc, r0mv object id).  Codes: base + 1 opening, + 2 writing,
  // + 3 reopening, + 4 header fields, + 5.. units.
  func.func private @remux(%acc0: i64, %st: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %base: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %r0mv = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ssz = layout.size @msrc
    %s1 = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %s2 = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tp = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %tp2 = llvm.getelementptr %tp[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %id = llvm.call @obj_create(%st, %c0, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rs = llvm.call @msrc_store(%s1, %st, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ro = llvm.call @video_open(%s1, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %e1 = arith.ori %rs, %ro : i64
    %b1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect_eq(%acc0, %e1, %c0, %b1) : (i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    cf.cond_br %ok1, ^write, ^ret(%a1, %c0 : i64, i64)
  ^write:
    %t1 = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %nid = llvm.call @r0mv_write(%t1, %s1, %st, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %wok = arith.cmpi sge, %nid, %c0 : i64
    %b2 = arith.addi %base, %c2 : i64
    %a2 = func.call @t_expect(%a1, %wok, %b2) : (i64, i1, i64) -> i64
    cf.cond_br %wok, ^reopen, ^free1(%a2, %c0 : i64, i64)
  ^reopen:
    %rs2 = llvm.call @msrc_store(%s2, %st, %nid) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ro2 = llvm.call @video_open(%s2, %tp2) : (!llvm.ptr, !llvm.ptr) -> i64
    %e2 = arith.ori %rs2, %ro2 : i64
    %b3 = arith.addi %base, %c3 : i64
    %a3 = func.call @t_expect_eq(%a2, %e2, %c0, %b3) : (i64, i64, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    cf.cond_br %ok2, ^compare, ^free1(%a3, %nid : i64, i64)
  ^compare:
    %t2 = llvm.load %tp2 : !llvm.ptr -> !llvm.ptr
    %b4 = arith.addi %base, %c4 : i64
    %ct = layout.load %t2, @vtrack::@container : !llvm.ptr -> i64
    %a4 = func.call @t_expect_eq(%a3, %ct, %r0mv, %b4) : (i64, i64, i64, i64) -> i64
    %cd1 = layout.load %t1, @vtrack::@codec : !llvm.ptr -> i64
    %cd2 = layout.load %t2, @vtrack::@codec : !llvm.ptr -> i64
    %w1 = layout.load %t1, @vtrack::@w : !llvm.ptr -> i64
    %w2 = layout.load %t2, @vtrack::@w : !llvm.ptr -> i64
    %h1 = layout.load %t1, @vtrack::@h : !llvm.ptr -> i64
    %h2 = layout.load %t2, @vtrack::@h : !llvm.ptr -> i64
    %n1 = layout.load %t1, @vtrack::@n : !llvm.ptr -> i64
    %n2 = layout.load %t2, @vtrack::@n : !llvm.ptr -> i64
    %d1 = layout.load %t1, @vtrack::@duration : !llvm.ptr -> i64
    %d2 = layout.load %t2, @vtrack::@duration : !llvm.ptr -> i64
    %lp1 = layout.load %t1, @vtrack::@loop : !llvm.ptr -> i64
    %lp2 = layout.load %t2, @vtrack::@loop : !llvm.ptr -> i64
    %an1 = layout.load %t1, @vtrack::@an : !llvm.ptr -> i64
    %an2 = layout.load %t2, @vtrack::@an : !llvm.ptr -> i64
    %pl1 = layout.load %t1, @vtrack::@priv_len : !llvm.ptr -> i64
    %pl2 = layout.load %t2, @vtrack::@priv_len : !llvm.ptr -> i64
    %ar1 = layout.load %t1, @vtrack::@arate : !llvm.ptr -> i64
    %ar2 = layout.load %t2, @vtrack::@arate : !llvm.ptr -> i64
    %x1 = func.call @t_expect_eq(%a4, %cd2, %cd1, %b4) : (i64, i64, i64, i64) -> i64
    %x2 = func.call @t_expect_eq(%x1, %w2, %w1, %b4) : (i64, i64, i64, i64) -> i64
    %x3 = func.call @t_expect_eq(%x2, %h2, %h1, %b4) : (i64, i64, i64, i64) -> i64
    %x4 = func.call @t_expect_eq(%x3, %n2, %n1, %b4) : (i64, i64, i64, i64) -> i64
    %x5 = func.call @t_expect_eq(%x4, %d2, %d1, %b4) : (i64, i64, i64, i64) -> i64
    %x6 = func.call @t_expect_eq(%x5, %lp2, %lp1, %b4) : (i64, i64, i64, i64) -> i64
    %x7 = func.call @t_expect_eq(%x6, %an2, %an1, %b4) : (i64, i64, i64, i64) -> i64
    %x8 = func.call @t_expect_eq(%x7, %pl2, %pl1, %b4) : (i64, i64, i64, i64) -> i64
    %x9 = func.call @t_expect_eq(%x8, %ar2, %ar1, %b4) : (i64, i64, i64, i64) -> i64
    %pv1 = layout.load %t1, @vtrack::@priv : !llvm.ptr -> !llvm.ptr
    %pv2 = layout.load %t2, @vtrack::@priv : !llvm.ptr -> !llvm.ptr
    %pm = llvm.call @memcmp(%pv1, %pv2, %pl1) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %peq = arith.cmpi eq, %pm, %z : i32
    %x10 = func.call @t_expect(%x9, %peq, %b4) : (i64, i1, i64) -> i64
    %fr1 = layout.load %t1, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %fr2 = layout.load %t2, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %b5 = arith.addi %base, %c5 : i64
    %x11 = scf.for %i = %c0 to %n1 step %c1 iter_args(%acc = %x10) -> (i64) : i64 {
      %f1 = func.call @vf(%fr1, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %f2 = func.call @vf(%fr2, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %r = func.call @same_unit(%acc, %f1, %s1, %f2, %s2, %b5) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %r : i64
    }
    %au1 = layout.load %t1, @vtrack::@audio : !llvm.ptr -> !llvm.ptr
    %au2 = layout.load %t2, @vtrack::@audio : !llvm.ptr -> !llvm.ptr
    %b9 = arith.addi %base, %c9 : i64
    %x12 = scf.for %j = %c0 to %an1 step %c1 iter_args(%acc = %x11) -> (i64) : i64 {
      %f1 = func.call @vf(%au1, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %f2 = func.call @vf(%au2, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %r = func.call @same_unit(%acc, %f1, %s1, %f2, %s2, %b9) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      // Interleaving: audio chunk j follows video frame j (same pts).
      %vf2 = func.call @vf(%fr2, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %vo = layout.load %vf2, @vframe::@off : !llvm.ptr -> i64
      %ao = layout.load %f2, @vframe::@off : !llvm.ptr -> i64
      %after = arith.cmpi ugt, %ao, %vo : i64
      %c13 = arith.constant 13 : i64
      %b13 = arith.addi %base, %c13 : i64
      %r2 = func.call @t_expect(%r, %after, %b13) : (i64, i1, i64) -> i64
      scf.yield %r2 : i64
    }
    llvm.call @video_track_free(%t2) : (!llvm.ptr) -> ()
    cf.br ^free1(%x12, %nid : i64, i64)
  ^free1(%y: i64, %yid: i64):
    llvm.call @video_track_free(%t1) : (!llvm.ptr) -> ()
    %del = llvm.call @obj_delete(%st, %id) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%y, %yid : i64, i64)
  ^ret(%r: i64, %rid: i64):
    return %r, %rid : i64, i64
  }

  // Units of the synthetic track: n video frames, unit i of
  // 3 KiB + mix64(i) mod 58 KiB bytes at offset off(i) of one buffer.
  func.func private @wp_track(%trk: !llvm.ptr, %frames: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c64 = arith.constant 64 : i64
    %base = arith.constant 3072 : i64
    %span = arith.constant 59392 : i64
    %period = arith.constant 40000000 : i64
    %fsz = layout.size @vframe
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%off = %c0, %mx = %c0) -> (i64, i64) : i64 {
      %h = llvm.call @mix64(%i) : (i64) -> i64
      %m = arith.remui %h, %span : i64
      %sz = arith.addi %base, %m : i64
      %fo = arith.muli %i, %fsz : i64
      %f = llvm.getelementptr %frames[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pts = arith.muli %i, %period : i64
      layout.store %off, %f, @vframe::@off : i64, !llvm.ptr
      layout.store %sz, %f, @vframe::@size : i64, !llvm.ptr
      layout.store %pts, %f, @vframe::@pts : i64, !llvm.ptr
      layout.store %i, %f, @vframe::@key : i64, !llvm.ptr
      layout.store %c5, %f, @vframe::@flags : i64, !llvm.ptr
      %o2 = arith.addi %off, %sz : i64
      %mx2 = arith.maxui %mx, %sz : i64
      scf.yield %o2, %mx2 : i64, i64
    }
    layout.store %c1, %trk, @vtrack::@codec : i64, !llvm.ptr
    layout.store %c64, %trk, @vtrack::@w : i64, !llvm.ptr
    layout.store %c64, %trk, @vtrack::@h : i64, !llvm.ptr
    layout.store %n, %trk, @vtrack::@n : i64, !llvm.ptr
    %cm1 = arith.constant -1 : i64
    layout.store %cm1, %trk, @vtrack::@loop : i64, !llvm.ptr
    %dur = arith.muli %n, %period : i64
    layout.store %dur, %trk, @vtrack::@duration : i64, !llvm.ptr
    layout.store %r#1, %trk, @vtrack::@max_unit : i64, !llvm.ptr
    layout.store %frames, %trk, @vtrack::@frames : !llvm.ptr, !llvm.ptr
    return %r#0 : i64
  }

  func.func @test_r0mv_write_par() -> i64 attributes {test.cases = "video", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %c96 = arith.constant 96 : i64
    %n = arith.constant 160 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %nost -> (i64) {
      %m = llvm.mlir.addressof @m_nostore : !llvm.ptr
      %f = llvm.call @t_fail(%m) : (!llvm.ptr) -> i64
      scf.yield %f : i64
    } else {
      %tsz = layout.size @vtrack
      %trk = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      "llvm.intr.memset"(%trk, %z8, %tsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %fsz = layout.size @vframe
      %fb = arith.muli %n, %fsz : i64
      %frames = llvm.call @alloc(%fb) : (i64) -> !llvm.ptr
      %bytes = func.call @wp_track(%trk, %frames, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %data = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %words = arith.divui %bytes, %c8 : i64
      scf.for %i = %c0 to %words step %c1 : i64 {
        %h = llvm.call @mix64(%i) : (i64) -> i64
        %p = llvm.getelementptr %data[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %h, %p {alignment = 1 : i64} : i64, !llvm.ptr
      }
      %msz = layout.size @msrc
      %src = llvm.alloca %msz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      llvm.call @t_msrc_mem(%src, %data, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      // Three alternating rounds (r0mv_write, then the serial reference),
      // the best time of each kept.
      %big = arith.constant 9223372036854775807 : i64
      %acc:4 = scf.for %round = %c0 to %c3 step %c1 iter_args(%err = %c0, %bs = %big, %bp = %big, %fs = %c0) -> (i64, i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %id = llvm.call @r0mv_write(%trk, %src, %st, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %okw = arith.cmpi sge, %id, %c0 : i64
      %e0 = func.call @t_expect(%err, %okw, %c1) : (i64, i1, i64) -> i64
      %res:4 = scf.if %okw -> (i64, i64, i64, i64) {
        %fsize = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
        %file = llvm.call @alloc(%fsize) : (i64) -> !llvm.ptr
        %got = llvm.call @obj_read(%st, %id, %c0, %file, %fsize) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %e1 = func.call @t_expect_eq(%e0, %got, %fsize, %c2) : (i64, i64, i64, i64) -> i64
        // Serial reference: header and index as written, then the units
        // one read and one write at a time.
        %ioffp = llvm.getelementptr %file[%c56] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ioff = llvm.load %ioffp {alignment = 1 : i64} : !llvm.ptr -> i64
        %ib = arith.muli %n, %c32 : i64
        %hdrlen = arith.addi %ioff, %ib : i64
        %mx = layout.load %trk, @vtrack::@max_unit : !llvm.ptr -> i64
        %ub = llvm.call @alloc(%mx) : (i64) -> !llvm.ptr
        %t2 = llvm.call @monotonic_ns() : () -> i64
        %id2 = llvm.call @obj_create(%st, %c0, %file, %hdrlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.for %k = %c0 to %n step %c1 : i64 {
          %eo0 = arith.muli %k, %c32 : i64
          %eo = arith.addi %ioff, %eo0 : i64
          %ep = llvm.getelementptr %file[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %at = llvm.load %ep {alignment = 1 : i64} : !llvm.ptr -> i64
          %fo = arith.muli %k, %fsz : i64
          %f = llvm.getelementptr %frames[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %off = layout.load %f, @vframe::@off : !llvm.ptr -> i64
          %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
          %rd = llvm.call @msrc_read(%src, %off, %ub, %sz) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %w = llvm.call @obj_write(%st, %id2, %at, %ub, %sz) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        }
        %t3 = llvm.call @monotonic_ns() : () -> i64
        // Every unit as written by r0mv_write.
        %e2 = scf.for %k = %c0 to %n step %c1 iter_args(%e = %e1) -> (i64) : i64 {
          %eo0 = arith.muli %k, %c32 : i64
          %eo = arith.addi %ioff, %eo0 : i64
          %ep = llvm.getelementptr %file[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %at = llvm.load %ep {alignment = 1 : i64} : !llvm.ptr -> i64
          %fo = arith.muli %k, %fsz : i64
          %f = llvm.getelementptr %frames[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %off = layout.load %f, @vframe::@off : !llvm.ptr -> i64
          %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
          %up = llvm.getelementptr %file[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %sp = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %cm = llvm.call @memcmp(%up, %sp, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %z = arith.constant 0 : i32
          %same = arith.cmpi eq, %cm, %z : i32
          %e3 = func.call @t_expect(%e, %same, %c3) : (i64, i1, i64) -> i64
          scf.yield %e3 : i64
        }
        %s2 = llvm.call @obj_size(%st, %id2) : (!llvm.ptr, i64) -> i64
        %file2 = llvm.call @alloc(%fsize) : (i64) -> !llvm.ptr
        %g2 = llvm.call @obj_read(%st, %id2, %c0, %file2, %fsize) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %e4 = func.call @t_expect_eq(%e2, %s2, %fsize, %c4) : (i64, i64, i64, i64) -> i64
        %cm2 = llvm.call @memcmp(%file, %file2, %fsize) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z2 = arith.constant 0 : i32
        %same2 = arith.cmpi eq, %cm2, %z2 : i32
        %c5 = arith.constant 5 : i64
        %e5 = func.call @t_expect(%e4, %same2, %c5) : (i64, i1, i64) -> i64
        %ts = arith.subi %t3, %t2 : i64
        %tp = arith.subi %t1, %t0 : i64
        %d1 = llvm.call @obj_delete(%st, %id) : (!llvm.ptr, i64) -> i64
        %d2 = llvm.call @obj_delete(%st, %id2) : (!llvm.ptr, i64) -> i64
        llvm.call @free(%file) : (!llvm.ptr) -> ()
        llvm.call @free(%file2) : (!llvm.ptr) -> ()
        llvm.call @free(%ub) : (!llvm.ptr) -> ()
        %bs1 = arith.minsi %bs, %ts : i64
        %bp1 = arith.minsi %bp, %tp : i64
        scf.yield %e5, %bs1, %bp1, %fsize : i64, i64, i64, i64
      } else {
        scf.yield %e0, %bs, %bp, %fs : i64, i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2, %res#3 : i64, i64, i64, i64
      }
      %nm = llvm.mlir.addressof @n_wr : !llvm.ptr
      func.call @t_bench_line(%nm, %acc#3, %acc#1, %acc#2) : (!llvm.ptr, i64, i64, i64) -> ()
      %res = arith.addi %acc#0, %c0 : i64
      llvm.call @free(%data) : (!llvm.ptr) -> ()
      llvm.call @free(%frames) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    }
    return %r : i64
  }

  func.func @test_r0mv_remux() -> i64 attributes {test.cases = "video"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %c60 = arith.constant 60 : i64
    %c96 = arith.constant 96 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^nostore, ^run
  ^nostore:
    %m = llvm.mlir.addressof @m_nostore : !llvm.ptr
    %f = llvm.call @t_fail(%m) : (!llvm.ptr) -> i64
    return %f : i64
  ^run:
    %mj = llvm.mlir.addressof @vfx_mjpeg_avi : !llvm.ptr
    %mjl = arith.constant 19178 : i64
    %lg = llvm.mlir.addressof @vfx_legacy_avi : !llvm.ptr
    %lgl = arith.constant 9124 : i64
    %gf = llvm.mlir.addressof @vfx_dispose_gif : !llvm.ptr
    %gfl = arith.constant 461 : i64
    %a1, %id1 = func.call @remux(%c0, %st, %mj, %mjl, %c0) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
    %a2, %id2 = func.call @remux(%a1, %st, %lg, %lgl, %c20) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
    %a3, %id3 = func.call @remux(%a2, %st, %gf, %gfl, %c40) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
    // The GIF's r0mv read from memory: accepted as written, then refused
    // with a bad version and when cut short.
    %size = llvm.call @obj_size(%st, %id3) : (!llvm.ptr, i64) -> i64
    %sz1 = arith.maxsi %size, %c96 : i64
    %buf = llvm.call @alloc(%sz1) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %id3, %c0, %buf, %sz1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ssz = layout.size @msrc
    %src = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.call @t_msrc_mem(%src, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r1 = llvm.call @video_open(%src, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %b1 = arith.addi %c60, %c1 : i64
    %a4 = func.call @t_expect_eq(%a3, %r1, %c0, %b1) : (i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    scf.if %ok1 {
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      llvm.call @video_track_free(%t) : (!llvm.ptr) -> ()
    }
    %cut = arith.subi %size, %c1 : i64
    llvm.call @t_msrc_mem(%src, %buf, %cut) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r2 = llvm.call @video_open(%src, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %b2 = arith.addi %c60, %c4 : i64
    %a5 = func.call @t_expect_eq(%a4, %r2, %einval, %b2) : (i64, i64, i64, i64) -> i64
    %vp = llvm.getelementptr %buf[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %two = arith.constant 2 : i8
    llvm.store %two, %vp : i8, !llvm.ptr
    llvm.call @t_msrc_mem(%src, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r3 = llvm.call @video_open(%src, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %b3 = arith.addi %c60, %c5 : i64
    %a6 = func.call @t_expect_eq(%a5, %r3, %einval, %b3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %d1 = llvm.call @obj_delete(%st, %id1) : (!llvm.ptr, i64) -> i64
    %d2 = llvm.call @obj_delete(%st, %id2) : (!llvm.ptr, i64) -> i64
    %d3 = llvm.call @obj_delete(%st, %id3) : (!llvm.ptr, i64) -> i64
    return %a6 : i64
  }
}
