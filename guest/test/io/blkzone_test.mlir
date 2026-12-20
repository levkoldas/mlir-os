// virtio-blk SECURE_ERASE, LIFETIME, ZONED and topology-aligned splits
// (io/blk.mlir) against tools/vhost/blk_backend.py, a host-managed zoned
// disk with serial "r0zoned" (verify case storage-zoned): 64 zones of 2048
// sectors, zones 0-3 conventional, max 2 open / 3 active zones, appends of
// at most 64 sectors, size_max 4096, seg_max 8, 4 KiB physical blocks,
// secure erase in pieces of at most 64 sectors aligned to 8.  The case's
// check() reads the back-end log for what the device saw.
module {
  llvm.mlir.global internal constant @s_zoned("r0zoned\00")
  llvm.mlir.global internal constant @msg_none("blkzone test: no r0zoned disk\0A\00")
  llvm.mlir.global internal constant @l_resetall("blk zone r0zoned reset-all\00")
  llvm.mlir.global internal constant @o_resetall("r0zoned: reset-all\0A\00")
  llvm.mlir.global internal constant @l_open("blk zone r0zoned open 12288\00")
  llvm.mlir.global internal constant @o_open("r0zoned: open 12288\0A\00")
  llvm.mlir.global internal constant @l_zones("blk zones r0zoned 12288 2\00")
  llvm.mlir.global internal constant @o_zones("12288 cap 2048 wp 12288 seq-req exp-open\0A14336 cap 2048 wp 14336 seq-req empty\0A\00")
  llvm.mlir.global internal constant @l_append("blk append r0zoned 12288 hello zoned world\00")
  llvm.mlir.global internal constant @o_append("r0zoned: appended 1 sectors at 12288\0A\00")
  llvm.mlir.global internal constant @l_read("blk read r0zoned 12288 | head 1\00")
  llvm.mlir.global internal constant @o_read("00600000  68 65 6c 6c 6f 20 7a 6f  6e 65 64 20 77 6f 72 6c  |hello zoned worl|\0A\00")
  llvm.mlir.global internal constant @l_zones2("blk zones r0zoned 0 1\00")
  llvm.mlir.global internal constant @o_zones2("0 cap 2048 wp 2048 conv not-wp\0A\00")
  llvm.mlir.global internal constant @l_life("blk life r0zoned\00")
  llvm.mlir.global internal constant @o_life("r0zoned: pre_eol_info 1 typ_a 3 typ_b 2\0A\00")
  llvm.mlir.global internal constant @l_erase("blk erase r0zoned 2000 8\00")
  llvm.mlir.global internal constant @o_erase("r0zoned: erased 8 sectors at 2000\0A\00")
  llvm.mlir.global internal constant @l_badzone("blk zone r0zoned close 0\00")
  llvm.mlir.global internal constant @l_cache("blk cache r0zoned writethrough\00")
  llvm.mlir.global internal constant @o_badzone("blk zone: EINVAL\0A\00")
  llvm.mlir.global internal constant @o_cache("blk cache: EOPNOTSUPP\0A\00")
  llvm.mlir.global internal constant @l_show("blk r0zoned\00")
  llvm.mlir.global internal constant @n_geo("  geometry 128/16/64 chs, physical block 4096 B, alignment 0 B, io min 4096 B opt 65536 B\0A\00")
  llvm.mlir.global internal constant @n_cache("  cache writeback, secure erase 64 sectors x 1, alignment 8\0A\00")
  llvm.mlir.global internal constant @n_zoned("  zoned host-managed, 64 zones of 2048 sectors, open 2, active 3, append 64 sectors\0A\00")
  // blk_attr 0..17 the back-end's configuration gives.
  llvm.mlir.global internal constant @want_attrs(dense<[128, 16, 64, 4096, 0, 4096, 65536, 1, 64, 1, 8, 1, 2048, 64, 2, 3, 64, 512]> : tensor<18xi64>) : !llvm.array<18 x i64>
  llvm.mlir.global internal constant @n_feat(" lifetime secure_erase zoned \00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @sched_yield()
  llvm.func @t_skip(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @blk_find(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_features(!llvm.ptr) -> i64
  llvm.func @blk_attr(!llvm.ptr, i64) -> i64
  llvm.func @blk_stat(!llvm.ptr, i64) -> i64
  llvm.func @blk_lifetime(!llvm.ptr) -> i64
  llvm.func @blk_set_write_cache(!llvm.ptr, i64) -> i64
  llvm.func @blk_req_init(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr)
  llvm.func @blk_submit(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @blk_sync(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @blk_dev_discard(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_dev_secure_erase(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_zone_report(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @blk_zone_mgmt(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_zone_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64

  //===-- helpers -------------------------------------------------------===//

  func.func private @zdev() -> !llvm.ptr {
    %s = llvm.mlir.addressof @s_zoned : !llvm.ptr
    %d = llvm.call @blk_find(%s) : (!llvm.ptr) -> !llvm.ptr
    return %d : !llvm.ptr
  }
  func.func private @skip() -> i64 {
    %why = llvm.mlir.addressof @msg_none : !llvm.ptr
    %r = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %r : i64
  }
  // Byte x of pattern `seed`.
  func.func private @pat(%seed: i64, %x: i64) -> i8 {
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %a = arith.muli %x, %c7 : i64
    %s = arith.shrui %x, %c9 : i64
    %b = arith.muli %s, %c13 : i64
    %v0 = arith.addi %seed, %a : i64
    %v = arith.addi %v0, %b : i64
    %r = arith.trunci %v : i64 to i8
    return %r : i8
  }
  func.func private @fill(%buf: !llvm.ptr, %len: i64, %seed: i64, %off: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %j = %c0 to %len step %c1 : i64 {
      %x = arith.addi %off, %j : i64
      %v = func.call @pat(%seed, %x) : (i64, i64) -> i8
      %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v, %p : i8, !llvm.ptr
    }
    return
  }
  // buf[0, len) holds pattern `seed` from byte offset `off` (seed -1: zeros).
  func.func private @holds(%buf: !llvm.ptr, %len: i64, %seed: i64, %off: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %zero = arith.cmpi eq, %seed, %m1 : i64
    %bad = scf.for %j = %c0 to %len step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %x = arith.addi %off, %j : i64
      %v0 = func.call @pat(%seed, %x) : (i64, i64) -> i8
      %v = arith.select %zero, %z8, %v0 : i8
      %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %g = llvm.load %p : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %g, %v : i8
      %n = arith.extui %ne : i1 to i64
      %b1 = arith.addi %b, %n : i64
      scf.yield %b1 : i64
    }
    %ok = arith.cmpi eq, %bad, %c0 : i64
    return %ok : i1
  }
  // Zone i of a report array (@blk_zone records).
  func.func private @zrec(%out: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @blk_zone
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // The NUL-terminated needle occurs in hay[0, n).
  func.func private @contains(%hay: !llvm.ptr, %n: i64, %needle: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %l = llvm.call @strlen(%needle) : (!llvm.ptr) -> i64
    %fits = arith.cmpi uge, %n, %l : i64
    %r = scf.if %fits -> (i1) {
      %last = arith.subi %n, %l : i64
      %end = arith.addi %last, %c1 : i64
      %f = scf.for %i = %c0 to %end step %c1 iter_args(%acc = %false) -> (i1) : i64 {
        %p = llvm.getelementptr %hay[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.call @memcmp(%p, %needle, %l) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %d, %z32 : i32
        %a = arith.ori %acc, %eq : i1
        scf.yield %a : i1
      }
      scf.yield %f : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }
  func.func private @count_cb(%req: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %ctx = layout.load %req, @blk_req::@ctx : !llvm.ptr -> !llvm.ptr
    %old = llvm.atomicrmw sub %ctx, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  //===-- tests ---------------------------------------------------------===//

  // Every feature and limit the back-end offers is negotiated and
  // reported; GET_LIFETIME answers the back-end's estimates; the cache mode
  // cannot be set without CONFIG_WCE.
  func.func @test_blkz_limits() -> i64 attributes {test.cases = "storage-zoned"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c18 = arith.constant 18 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @zdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %s = func.call @skip() : () -> i64
      scf.yield %s : i64
    } else {
      // GEOMETRY | TOPOLOGY | LIFETIME | SECURE_ERASE | ZONED
      %mask = arith.constant 230416 : i64
      %f = llvm.call @blk_features(%dev) : (!llvm.ptr) -> i64
      %fm = arith.andi %f, %mask : i64
      %k0 = arith.cmpi eq, %fm, %mask : i64
      %a0 = func.call @t_expect(%acc0, %k0, %c1) : (i64, i1, i64) -> i64
      // Expected blk_attr values 0..17.
      %want = llvm.mlir.addressof @want_attrs : !llvm.ptr
      %acc = scf.for %k = %c0 to %c18 step %c1 iter_args(%a = %a0) -> (i64) : i64 {
        %wp = llvm.getelementptr %want[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<18 x i64>
        %w = llvm.load %wp : !llvm.ptr -> i64
        %g = llvm.call @blk_attr(%dev, %k) : (!llvm.ptr, i64) -> i64
        %c2 = arith.constant 2 : i64
        %code = arith.addi %k, %c2 : i64
        %eq = arith.cmpi eq, %g, %w : i64
        %a1 = func.call @t_expect(%a, %eq, %code) : (i64, i1, i64) -> i64
        scf.yield %a1 : i64
      }
      %life = llvm.call @blk_lifetime(%dev) : (!llvm.ptr) -> i64
      %lw = arith.constant 8590131201 : i64
      %k20 = arith.cmpi eq, %life, %lw : i64
      %c20 = arith.constant 20 : i64
      %a20 = func.call @t_expect(%acc, %k20, %c20) : (i64, i1, i64) -> i64
      %wb = llvm.call @blk_set_write_cache(%dev, %c0) : (!llvm.ptr, i64) -> i64
      %eopnotsupp = arith.constant -95 : i64
      %k21 = arith.cmpi eq, %wb, %eopnotsupp : i64
      %c21 = arith.constant 21 : i64
      %a21 = func.call @t_expect(%a20, %k21, %c21) : (i64, i1, i64) -> i64
      scf.yield %a21 : i64
    }
    return %r : i64
  }

  // 64 one-KiB buffers written at sector 2 of a conventional zone: with
  // seg_max 8 the request needs several commands, and the first ends at
  // sector 16 (a 4 KiB physical block boundary) instead of 18, so every
  // later command starts aligned (the case checks the back-end log: OUT
  // sector=2 sectors=14 segs=7, then sector=16 sectors=16).
  func.func @test_blkz_split() -> i64 attributes {test.cases = "storage-zoned"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c1024 = arith.constant 1024 : i64
    %n = arith.constant 64 : i64
    %ns = arith.constant 128 : i64
    %bytes = arith.constant 65536 : i64
    %seed = arith.constant 7 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @zdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %s = func.call @skip() : () -> i64
      scf.yield %s : i64
    } else {
      %w = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      func.call @fill(%w, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %spansz = layout.size @sg
      %sb = arith.muli %n, %spansz : i64
      %spans = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %o = arith.muli %i, %c1024 : i64
        %p = llvm.getelementptr %w[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @sg_set(%spans, %i, %p, %c1024) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
      %reqsz = layout.size @blk_req
      %req = llvm.call @alloc_zeroed(%reqsz) : (i64) -> !llvm.ptr
      %sp0 = llvm.call @blk_stat(%dev, %c2) : (!llvm.ptr, i64) -> i64
      llvm.call @blk_req_init(%req, %c1, %c2, %spans, %n, %ns, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      %st = llvm.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
      %k1 = arith.cmpi eq, %st, %c0 : i64
      %a1 = func.call @t_expect(%acc0, %k1, %c1) : (i64, i1, i64) -> i64
      %sp1 = llvm.call @blk_stat(%dev, %c2) : (!llvm.ptr, i64) -> i64
      %k2 = arith.cmpi ugt, %sp1, %sp0 : i64
      %a2 = func.call @t_expect(%a1, %k2, %c2) : (i64, i1, i64) -> i64
      %got = llvm.call @blk_dev_rw(%dev, %c0, %c2, %rd, %bytes) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k3 = arith.cmpi eq, %got, %bytes : i64
      %a3 = func.call @t_expect(%a2, %k3, %c3) : (i64, i1, i64) -> i64
      %k4 = func.call @holds(%rd, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %a4 = func.call @t_expect(%a3, %k4, %c4) : (i64, i1, i64) -> i64
      llvm.call @free(%req) : (!llvm.ptr) -> ()
      llvm.call @free(%spans) : (!llvm.ptr) -> ()
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      scf.yield %a4 : i64
    }
    return %r : i64
  }

  // SECURE_ERASE of 150 sectors from 1003: pieces of at most 64 sectors
  // whose ends fall on the 8-sector alignment (1003+61, 1064+64,
  // 1128+25); exactly the range reads back as zeros.  DISCARD, not
  // offered, is refused.
  func.func @test_blkz_secure_erase() -> i64 attributes {test.cases = "storage-zoned"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %base = arith.constant 1000 : i64
    %from = arith.constant 1003 : i64
    %cnt = arith.constant 150 : i64
    %bytes = arith.constant 102400 : i64
    %head = arith.constant 1536 : i64
    %mid = arith.constant 76800 : i64
    %tailoff = arith.constant 78336 : i64
    %tail = arith.constant 24064 : i64
    %seed = arith.constant 19 : i64
    %m1 = arith.constant -1 : i64
    %eopnotsupp = arith.constant -95 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @zdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %s = func.call @skip() : () -> i64
      scf.yield %s : i64
    } else {
      %w = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      func.call @fill(%w, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %wr = llvm.call @blk_dev_rw(%dev, %c1, %base, %w, %bytes) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k1 = arith.cmpi eq, %wr, %c0 : i64
      %a1 = func.call @t_expect(%acc0, %k1, %c1) : (i64, i1, i64) -> i64
      %se = llvm.call @blk_dev_secure_erase(%dev, %from, %cnt) : (!llvm.ptr, i64, i64) -> i64
      %k2 = arith.cmpi eq, %se, %c0 : i64
      %a2 = func.call @t_expect(%a1, %k2, %c2) : (i64, i1, i64) -> i64
      %got = llvm.call @blk_dev_rw(%dev, %c0, %base, %rd, %bytes) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k3 = arith.cmpi eq, %got, %bytes : i64
      %a3 = func.call @t_expect(%a2, %k3, %c3) : (i64, i1, i64) -> i64
      %k4 = func.call @holds(%rd, %head, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %a4 = func.call @t_expect(%a3, %k4, %c4) : (i64, i1, i64) -> i64
      %pm = llvm.getelementptr %rd[%head] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k5 = func.call @holds(%pm, %mid, %m1, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %a5 = func.call @t_expect(%a4, %k5, %c5) : (i64, i1, i64) -> i64
      %pt = llvm.getelementptr %rd[%tailoff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k6 = func.call @holds(%pt, %tail, %seed, %tailoff) : (!llvm.ptr, i64, i64, i64) -> i1
      %a6 = func.call @t_expect(%a5, %k6, %c6) : (i64, i1, i64) -> i64
      %d = llvm.call @blk_dev_discard(%dev, %base, %c8) : (!llvm.ptr, i64, i64) -> i64
      %k7 = arith.cmpi eq, %d, %eopnotsupp : i64
      %a7 = func.call @t_expect(%a6, %k7, %c7) : (i64, i1, i64) -> i64
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      scf.yield %a7 : i64
    }
    return %r : i64
  }

  // Report, write pointer, append, open / close / finish / reset and the
  // device's zone status codes as errnos: ZONE_UNALIGNED_WP -EIO,
  // ZONE_ACTIVE_RESOURCE -EOVERFLOW, ZONE_OPEN_RESOURCE -ETOOMANYREFS,
  // ZONE_INVALID_CMD -EINVAL; a write across a zone boundary and zone ops
  // off a zone start are refused by the driver.
  func.func @test_blkz_zone_ops() -> i64 attributes {test.cases = "storage-zoned"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c15 = arith.constant 15 : i64
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %c22 = arith.constant 22 : i64
    %c24 = arith.constant 24 : i64
    %c26 = arith.constant 26 : i64
    %c1024 = arith.constant 1024 : i64
    %c2048 = arith.constant 2048 : i64
    %c4096 = arith.constant 4096 : i64
    %c8192 = arith.constant 8192 : i64
    %z4 = arith.constant 8192 : i64
    %z5 = arith.constant 10240 : i64
    %z6 = arith.constant 12288 : i64
    %z7 = arith.constant 14336 : i64
    %eio = arith.constant -5 : i64
    %einval = arith.constant -22 : i64
    %eoverflow = arith.constant -75 : i64
    %etoomany = arith.constant -109 : i64
    %seed = arith.constant 29 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @zdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %s = func.call @skip() : () -> i64
      scf.yield %s : i64
    } else {
      %zsz = layout.size @blk_zone
      %ob = arith.muli %zsz, %c8 : i64
      %out = llvm.call @alloc_zeroed(%ob) : (i64) -> !llvm.ptr
      %w = llvm.call @alloc(%c8192) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc_zeroed(%c8192) : (i64) -> !llvm.ptr
      func.call @fill(%w, %c8192, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      // 1: the first 8 zones, conventional then sequential and empty.
      %n = llvm.call @blk_zone_report(%dev, %c0, %out, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %k1 = arith.cmpi eq, %n, %c8 : i64
      %a1 = func.call @t_expect(%acc0, %k1, %c1) : (i64, i1, i64) -> i64
      %r0 = func.call @zrec(%out, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %t0 = layout.load %r0, @blk_zone::@type : !llvm.ptr -> i64
      %s0 = layout.load %r0, @blk_zone::@state : !llvm.ptr -> i64
      %r4 = func.call @zrec(%out, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
      %st4 = layout.load %r4, @blk_zone::@start : !llvm.ptr -> i64
      %t4 = layout.load %r4, @blk_zone::@type : !llvm.ptr -> i64
      %s4 = layout.load %r4, @blk_zone::@state : !llvm.ptr -> i64
      %wp4 = layout.load %r4, @blk_zone::@wp : !llvm.ptr -> i64
      %cap4 = layout.load %r4, @blk_zone::@cap : !llvm.ptr -> i64
      %q0 = arith.cmpi eq, %t0, %c1 : i64
      %q1 = arith.cmpi eq, %s0, %c0 : i64
      %q2 = arith.cmpi eq, %st4, %z4 : i64
      %q3 = arith.cmpi eq, %t4, %c2 : i64
      %q4 = arith.cmpi eq, %s4, %c1 : i64
      %q5 = arith.cmpi eq, %wp4, %z4 : i64
      %q6 = arith.cmpi eq, %cap4, %c2048 : i64
      %q01 = arith.andi %q0, %q1 : i1
      %q23 = arith.andi %q2, %q3 : i1
      %q45 = arith.andi %q4, %q5 : i1
      %q0123 = arith.andi %q01, %q23 : i1
      %q456 = arith.andi %q45, %q6 : i1
      %k2 = arith.andi %q0123, %q456 : i1
      %a2 = func.call @t_expect(%a1, %k2, %c2) : (i64, i1, i64) -> i64
      // 3, 4: a write at the write pointer opens the zone implicitly.
      %wr = llvm.call @blk_dev_rw(%dev, %c1, %z4, %w, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k3 = arith.cmpi eq, %wr, %c0 : i64
      %c3 = arith.constant 3 : i64
      %a3 = func.call @t_expect(%a2, %k3, %c3) : (i64, i1, i64) -> i64
      %n2 = llvm.call @blk_zone_report(%dev, %z4, %out, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %wpa = layout.load %out, @blk_zone::@wp : !llvm.ptr -> i64
      %sta = layout.load %out, @blk_zone::@state : !llvm.ptr -> i64
      %z4p = arith.addi %z4, %c8 : i64
      %u0 = arith.cmpi eq, %n2, %c1 : i64
      %u1 = arith.cmpi eq, %wpa, %z4p : i64
      %u2 = arith.cmpi eq, %sta, %c2 : i64
      %u01 = arith.andi %u0, %u1 : i1
      %k4 = arith.andi %u01, %u2 : i1
      %a4 = func.call @t_expect(%a3, %k4, %c4) : (i64, i1, i64) -> i64
      // 5: a write behind the write pointer: ZONE_UNALIGNED_WP.
      %wr2 = llvm.call @blk_dev_rw(%dev, %c1, %z4, %w, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k5 = arith.cmpi eq, %wr2, %eio : i64
      %c5 = arith.constant 5 : i64
      %a5 = func.call @t_expect(%a4, %k5, %c5) : (i64, i1, i64) -> i64
      // 6: a write across the zone 4 / 5 boundary never reaches the device.
      %cross = arith.subi %z5, %c8 : i64
      %wr3 = llvm.call @blk_dev_rw(%dev, %c1, %cross, %w, %c8192) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k6 = arith.cmpi eq, %wr3, %einval : i64
      %c6 = arith.constant 6 : i64
      %a6 = func.call @t_expect(%a5, %k6, %c6) : (i64, i1, i64) -> i64
      // 7, 8: two appends land where the device chose, one after the other.
      %ap1 = llvm.call @blk_zone_append(%dev, %z5, %w, %c1024) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %w2 = llvm.getelementptr %w[%c1024] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ap2 = llvm.call @blk_zone_append(%dev, %z5, %w2, %c1024) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %k7 = arith.cmpi eq, %ap1, %z5 : i64
      %c7 = arith.constant 7 : i64
      %a7 = func.call @t_expect(%a6, %k7, %c7) : (i64, i1, i64) -> i64
      %z5p = arith.addi %z5, %c2 : i64
      %k8 = arith.cmpi eq, %ap2, %z5p : i64
      %a8 = func.call @t_expect(%a7, %k8, %c8) : (i64, i1, i64) -> i64
      // 9: they read back in order.
      %rr = llvm.call @blk_dev_rw(%dev, %c0, %z5, %rd, %c2048) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %v0 = arith.cmpi eq, %rr, %c2048 : i64
      %v1 = func.call @holds(%rd, %c2048, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %k9 = arith.andi %v0, %v1 : i1
      %c9 = arith.constant 9 : i64
      %a9 = func.call @t_expect(%a8, %k9, %c9) : (i64, i1, i64) -> i64
      // 10, 11: appends off a zone start or beyond max_append_sectors.
      %z5o = arith.addi %z5, %c1 : i64
      %ap3 = llvm.call @blk_zone_append(%dev, %z5o, %w, %c1024) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %k10 = arith.cmpi eq, %ap3, %einval : i64
      %c10 = arith.constant 10 : i64
      %a10 = func.call @t_expect(%a9, %k10, %c10) : (i64, i1, i64) -> i64
      %big = arith.constant 33792 : i64
      %wbig = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
      %ap4 = llvm.call @blk_zone_append(%dev, %z5, %wbig, %big) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%wbig) : (!llvm.ptr) -> ()
      %k11 = arith.cmpi eq, %ap4, %einval : i64
      %c11 = arith.constant 11 : i64
      %a11 = func.call @t_expect(%a10, %k11, %c11) : (i64, i1, i64) -> i64
      // 12: zones 4 and 5 are implicitly open (the limit is 2): opening 6
      // closes one of them.
      %o6 = llvm.call @blk_zone_mgmt(%dev, %c18, %z6) : (!llvm.ptr, i64, i64) -> i64
      %k12 = arith.cmpi eq, %o6, %c0 : i64
      %c12 = arith.constant 12 : i64
      %a12 = func.call @t_expect(%a11, %k12, %c12) : (i64, i1, i64) -> i64
      // 13: three zones are active: an empty zone cannot open.
      %o7 = llvm.call @blk_zone_mgmt(%dev, %c18, %z7) : (!llvm.ptr, i64, i64) -> i64
      %k13 = arith.cmpi eq, %o7, %eoverflow : i64
      %c13 = arith.constant 13 : i64
      %a13 = func.call @t_expect(%a12, %k13, %c13) : (i64, i1, i64) -> i64
      // 14, 15: with 5 and 6 explicitly open, closed zone 4 cannot open.
      %o5 = llvm.call @blk_zone_mgmt(%dev, %c18, %z5) : (!llvm.ptr, i64, i64) -> i64
      %k14 = arith.cmpi eq, %o5, %c0 : i64
      %c14 = arith.constant 14 : i64
      %a14 = func.call @t_expect(%a13, %k14, %c14) : (i64, i1, i64) -> i64
      %o4 = llvm.call @blk_zone_mgmt(%dev, %c18, %z4) : (!llvm.ptr, i64, i64) -> i64
      %k15 = arith.cmpi eq, %o4, %etoomany : i64
      %a15 = func.call @t_expect(%a14, %k15, %c15) : (i64, i1, i64) -> i64
      // 16, 17: close 6, finish 5; a write to the full zone 5 is an
      // invalid zone command.
      %cl6 = llvm.call @blk_zone_mgmt(%dev, %c20, %z6) : (!llvm.ptr, i64, i64) -> i64
      %fi5 = llvm.call @blk_zone_mgmt(%dev, %c22, %z5) : (!llvm.ptr, i64, i64) -> i64
      %f0 = arith.cmpi eq, %cl6, %c0 : i64
      %f1 = arith.cmpi eq, %fi5, %c0 : i64
      %k16 = arith.andi %f0, %f1 : i1
      %a16 = func.call @t_expect(%a15, %k16, %c16) : (i64, i1, i64) -> i64
      %z5w = arith.addi %z5, %c4 : i64
      %wr4 = llvm.call @blk_dev_rw(%dev, %c1, %z5w, %w, %c1024) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k17 = arith.cmpi eq, %wr4, %einval : i64
      %c17 = arith.constant 17 : i64
      %a17 = func.call @t_expect(%a16, %k17, %c17) : (i64, i1, i64) -> i64
      // 18: reset zone 4: empty again at its start.
      %rs4 = llvm.call @blk_zone_mgmt(%dev, %c24, %z4) : (!llvm.ptr, i64, i64) -> i64
      %n3 = llvm.call @blk_zone_report(%dev, %z4, %out, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %wpb = layout.load %out, @blk_zone::@wp : !llvm.ptr -> i64
      %stb = layout.load %out, @blk_zone::@state : !llvm.ptr -> i64
      %x0 = arith.cmpi eq, %rs4, %c0 : i64
      %x1 = arith.cmpi eq, %wpb, %z4 : i64
      %x2 = arith.cmpi eq, %stb, %c1 : i64
      %x01 = arith.andi %x0, %x1 : i1
      %k18 = arith.andi %x01, %x2 : i1
      %a18 = func.call @t_expect(%a17, %k18, %c18) : (i64, i1, i64) -> i64
      // 19: a zone op on a conventional zone (device), 20: off a zone start
      // (driver), 21: not a zone op.
      %oc = llvm.call @blk_zone_mgmt(%dev, %c18, %c0) : (!llvm.ptr, i64, i64) -> i64
      %k19 = arith.cmpi eq, %oc, %einval : i64
      %c19 = arith.constant 19 : i64
      %a19 = func.call @t_expect(%a18, %k19, %c19) : (i64, i1, i64) -> i64
      %z4o = arith.addi %z4, %c1 : i64
      %oo = llvm.call @blk_zone_mgmt(%dev, %c18, %z4o) : (!llvm.ptr, i64, i64) -> i64
      %k20 = arith.cmpi eq, %oo, %einval : i64
      %a20 = func.call @t_expect(%a19, %k20, %c20) : (i64, i1, i64) -> i64
      %on = llvm.call @blk_zone_mgmt(%dev, %c1, %z4) : (!llvm.ptr, i64, i64) -> i64
      %k21 = arith.cmpi eq, %on, %einval : i64
      %c21 = arith.constant 21 : i64
      %a21 = func.call @t_expect(%a20, %k21, %c21) : (i64, i1, i64) -> i64
      // 22: reset-all empties every sequential zone.
      %ra = llvm.call @blk_zone_mgmt(%dev, %c26, %c0) : (!llvm.ptr, i64, i64) -> i64
      %n4 = llvm.call @blk_zone_report(%dev, %z4, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %emp = scf.for %i = %c0 to %c4 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %zr = func.call @zrec(%out, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %s = layout.load %zr, @blk_zone::@state : !llvm.ptr -> i64
        %ne = arith.cmpi ne, %s, %c1 : i64
        %x = arith.extui %ne : i1 to i64
        %e1 = arith.addi %e, %x : i64
        scf.yield %e1 : i64
      }
      %y0 = arith.cmpi eq, %ra, %c0 : i64
      %y1 = arith.cmpi eq, %n4, %c4 : i64
      %y2 = arith.cmpi eq, %emp, %c0 : i64
      %y01 = arith.andi %y0, %y1 : i1
      %k22 = arith.andi %y01, %y2 : i1
      %a22 = func.call @t_expect(%a21, %k22, %c22) : (i64, i1, i64) -> i64
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      scf.yield %a22 : i64
    }
    return %r : i64
  }

  // 16 asynchronous sequential 4 KiB writes into one sequential zone.  The
  // back-end processes each batch of requests last-first, so two writes to
  // the zone in flight together would fail with ZONE_UNALIGNED_WP; the
  // driver keeps one command per zone in flight (blk_stat 10 counts the
  // waits) and merges the waiting writes, so all succeed in fewer
  // commands, the write pointer ends 128 sectors in and the data is there.
  func.func @test_blkz_order() -> i64 attributes {test.cases = "storage-zoned"} {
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
    %c24 = arith.constant 24 : i64
    %c4096 = arith.constant 4096 : i64
    %bytes = arith.constant 65536 : i64
    %zone = arith.constant 16384 : i64
    %seed = arith.constant 37 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @zdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %s = func.call @skip() : () -> i64
      scf.yield %s : i64
    } else {
      %w = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      func.call @fill(%w, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %reqsz = layout.size @blk_req
      %spansz = layout.size @sg
      %rb = arith.muli %c16, %reqsz : i64
      %sb = arith.muli %c16, %spansz : i64
      %reqs = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
      %spans = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
      %cnt = llvm.call @alloc_zeroed(%c8) : (i64) -> !llvm.ptr
      llvm.store %c16, %cnt atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %cbp = work.fn_addr @count_cb
      %zw0 = llvm.call @blk_stat(%dev, %c10) : (!llvm.ptr, i64) -> i64
      %cm0 = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %subfail = scf.for %k = %c0 to %c16 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %ro = arith.muli %k, %reqsz : i64
        %req = llvm.getelementptr %reqs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %so = arith.muli %k, %spansz : i64
        %span = llvm.getelementptr %spans[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bo = arith.muli %k, %c4096 : i64
        %b = llvm.getelementptr %w[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @sg_set(%span, %c0, %b, %c4096) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %off = arith.muli %k, %c8 : i64
        %sector = arith.addi %zone, %off : i64
        llvm.call @blk_req_init(%req, %c1, %sector, %span, %c1, %c8, %cbp, %cnt) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        %rc = llvm.call @blk_submit(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
        %bad = arith.cmpi ne, %rc, %c0 : i64
        scf.if %bad {
          func.call @count_cb(%req) : (!llvm.ptr) -> ()
        }
        %x = arith.extui %bad : i1 to i64
        %e1 = arith.addi %e, %x : i64
        scf.yield %e1 : i64
      }
      scf.while : () -> () {
        %left = llvm.load %cnt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %more = arith.cmpi ne, %left, %c0 : i64
        scf.condition(%more)
      } do {
        llvm.call @sched_yield() : () -> ()
        scf.yield
      }
      %stfail = scf.for %k = %c0 to %c16 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %ro = arith.muli %k, %reqsz : i64
        %req = llvm.getelementptr %reqs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %st = layout.load %req, @blk_req::@status atomic acquire : !llvm.ptr -> i64
        %ne = arith.cmpi ne, %st, %c0 : i64
        %x = arith.extui %ne : i1 to i64
        %e1 = arith.addi %e, %x : i64
        scf.yield %e1 : i64
      }
      %fails = arith.addi %subfail, %stfail : i64
      %k1 = arith.cmpi eq, %fails, %c0 : i64
      %a1 = func.call @t_expect(%acc0, %k1, %c1) : (i64, i1, i64) -> i64
      %zw1 = llvm.call @blk_stat(%dev, %c10) : (!llvm.ptr, i64) -> i64
      %cm1 = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %k2 = arith.cmpi ugt, %zw1, %zw0 : i64
      %a2 = func.call @t_expect(%a1, %k2, %c2) : (i64, i1, i64) -> i64
      %dc = arith.subi %cm1, %cm0 : i64
      %k3 = arith.cmpi ult, %dc, %c16 : i64
      %a3 = func.call @t_expect(%a2, %k3, %c3) : (i64, i1, i64) -> i64
      %zsz = layout.size @blk_zone
      %out = llvm.call @alloc_zeroed(%zsz) : (i64) -> !llvm.ptr
      %n = llvm.call @blk_zone_report(%dev, %zone, %out, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %wp = layout.load %out, @blk_zone::@wp : !llvm.ptr -> i64
      %c128 = arith.constant 128 : i64
      %wpw = arith.addi %zone, %c128 : i64
      %p0 = arith.cmpi eq, %n, %c1 : i64
      %p1 = arith.cmpi eq, %wp, %wpw : i64
      %k4 = arith.andi %p0, %p1 : i1
      %a4 = func.call @t_expect(%a3, %k4, %c4) : (i64, i1, i64) -> i64
      %got = llvm.call @blk_dev_rw(%dev, %c0, %zone, %rd, %bytes) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %g0 = arith.cmpi eq, %got, %bytes : i64
      %g1 = func.call @holds(%rd, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %k5 = arith.andi %g0, %g1 : i1
      %a5 = func.call @t_expect(%a4, %k5, %c5) : (i64, i1, i64) -> i64
      %rs = llvm.call @blk_zone_mgmt(%dev, %c24, %zone) : (!llvm.ptr, i64, i64) -> i64
      %k6 = arith.cmpi eq, %rs, %c0 : i64
      %a6 = func.call @t_expect(%a5, %k6, %c6) : (i64, i1, i64) -> i64
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      llvm.call @free(%cnt) : (!llvm.ptr) -> ()
      llvm.call @free(%spans) : (!llvm.ptr) -> ()
      llvm.call @free(%reqs) : (!llvm.ptr) -> ()
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      scf.yield %a6 : i64
    }
    return %r : i64
  }

  // The shell's `blk` family on the zoned disk: device limits, zone
  // report, open, append and the dump of what was appended, lifetime,
  // secure erase; refused requests fail with their error in the text.
  func.func @test_blkz_shell() -> i64 attributes {test.cases = "storage-zoned"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 8192 : i64
    %acc0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @zdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %s = func.call @skip() : () -> i64
      scf.yield %s : i64
    } else {
      %l1 = llvm.mlir.addressof @l_resetall : !llvm.ptr
      %o1 = llvm.mlir.addressof @o_resetall : !llvm.ptr
      %k1 = func.call @t_sh_expect(%l1, %c0, %o1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a1 = func.call @t_expect(%acc0, %k1, %c1) : (i64, i1, i64) -> i64
      %l2 = llvm.mlir.addressof @l_open : !llvm.ptr
      %o2 = llvm.mlir.addressof @o_open : !llvm.ptr
      %k2 = func.call @t_sh_expect(%l2, %c0, %o2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c2 = arith.constant 2 : i64
      %a2 = func.call @t_expect(%a1, %k2, %c2) : (i64, i1, i64) -> i64
      %l3 = llvm.mlir.addressof @l_zones : !llvm.ptr
      %o3 = llvm.mlir.addressof @o_zones : !llvm.ptr
      %k3 = func.call @t_sh_expect(%l3, %c0, %o3) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c3 = arith.constant 3 : i64
      %a3 = func.call @t_expect(%a2, %k3, %c3) : (i64, i1, i64) -> i64
      %l4 = llvm.mlir.addressof @l_append : !llvm.ptr
      %o4 = llvm.mlir.addressof @o_append : !llvm.ptr
      %k4 = func.call @t_sh_expect(%l4, %c0, %o4) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c4 = arith.constant 4 : i64
      %a4 = func.call @t_expect(%a3, %k4, %c4) : (i64, i1, i64) -> i64
      %l5 = llvm.mlir.addressof @l_read : !llvm.ptr
      %o5 = llvm.mlir.addressof @o_read : !llvm.ptr
      %k5 = func.call @t_sh_expect(%l5, %c0, %o5) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c5 = arith.constant 5 : i64
      %a5 = func.call @t_expect(%a4, %k5, %c5) : (i64, i1, i64) -> i64
      %l6 = llvm.mlir.addressof @l_zones2 : !llvm.ptr
      %o6 = llvm.mlir.addressof @o_zones2 : !llvm.ptr
      %k6 = func.call @t_sh_expect(%l6, %c0, %o6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c6 = arith.constant 6 : i64
      %a6 = func.call @t_expect(%a5, %k6, %c6) : (i64, i1, i64) -> i64
      %l7 = llvm.mlir.addressof @l_life : !llvm.ptr
      %o7 = llvm.mlir.addressof @o_life : !llvm.ptr
      %k7 = func.call @t_sh_expect(%l7, %c0, %o7) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c7 = arith.constant 7 : i64
      %a7 = func.call @t_expect(%a6, %k7, %c7) : (i64, i1, i64) -> i64
      %l8 = llvm.mlir.addressof @l_erase : !llvm.ptr
      %o8 = llvm.mlir.addressof @o_erase : !llvm.ptr
      %k8 = func.call @t_sh_expect(%l8, %c0, %o8) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c8 = arith.constant 8 : i64
      %a8 = func.call @t_expect(%a7, %k8, %c8) : (i64, i1, i64) -> i64
      %oe = llvm.mlir.addressof @o_badzone : !llvm.ptr
      %l9 = llvm.mlir.addressof @l_badzone : !llvm.ptr
      %k9 = func.call @t_sh_expect(%l9, %c1, %oe) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c9 = arith.constant 9 : i64
      %a9 = func.call @t_expect(%a8, %k9, %c9) : (i64, i1, i64) -> i64
      %l10 = llvm.mlir.addressof @l_cache : !llvm.ptr
      %oc = llvm.mlir.addressof @o_cache : !llvm.ptr
      %k10 = func.call @t_sh_expect(%l10, %c1, %oc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c10 = arith.constant 10 : i64
      %a10 = func.call @t_expect(%a9, %k10, %c10) : (i64, i1, i64) -> i64
      // The device listing names the limits and the zone model.
      %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %ls = llvm.mlir.addressof @l_show : !llvm.ptr
      %st, %len = func.call @t_sh_capture(%ls, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %ng = llvm.mlir.addressof @n_geo : !llvm.ptr
      %nc = llvm.mlir.addressof @n_cache : !llvm.ptr
      %nz = llvm.mlir.addressof @n_zoned : !llvm.ptr
      %nf = llvm.mlir.addressof @n_feat : !llvm.ptr
      %h0 = arith.cmpi eq, %st, %c0 : i64
      %h1 = func.call @contains(%out, %len, %ng) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %h2 = func.call @contains(%out, %len, %nc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %h3 = func.call @contains(%out, %len, %nz) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %h4 = func.call @contains(%out, %len, %nf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      %c11 = arith.constant 11 : i64
      %a11 = func.call @t_expect(%a10, %h0, %c11) : (i64, i1, i64) -> i64
      %c12 = arith.constant 12 : i64
      %a12 = func.call @t_expect(%a11, %h1, %c12) : (i64, i1, i64) -> i64
      %c13 = arith.constant 13 : i64
      %a13 = func.call @t_expect(%a12, %h2, %c13) : (i64, i1, i64) -> i64
      %c14 = arith.constant 14 : i64
      %a14 = func.call @t_expect(%a13, %h3, %c14) : (i64, i1, i64) -> i64
      %c15 = arith.constant 15 : i64
      %a15 = func.call @t_expect(%a14, %h4, %c15) : (i64, i1, i64) -> i64
      %k16 = func.call @t_sh_expect(%l1, %c0, %o1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %c16 = arith.constant 16 : i64
      %a16 = func.call @t_expect(%a15, %k16, %c16) : (i64, i1, i64) -> i64
      scf.yield %a16 : i64
    }
    return %r : i64
  }

  // The data behind BLK_ZONES_PER_RANGE (io/blk.mlir zones_init): k
  // zones from zone 0 reported by one task (one ZONE_REPORT of k zones,
  // as an unsplit scan) and as two ranges of k/2 by tasks on CPUs 0 and 1
  // (each submitting on its CPU's queue, as zones_init's ranges do), for
  // k = 2, 4, 8, 16, 32 and 64; best of 5 each: "bench: blk zone scan <k>
  // zones one <cycles> two <cycles>".  Every report must return its
  // zones.
  llvm.mlir.global internal constant @m_zs("bench: blk zone scan \00")
  llvm.mlir.global internal constant @m_z1(" zones one \00")
  llvm.mlir.global internal constant @m_z2(" two \00")
  llvm.mlir.global internal constant @m_zc(" cycles\0A\00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  // a = {dev, first zone, zones, result}: one report of those zones.
  func.func private @zrange_task(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %zsec = arith.constant 2048 : i64
    %di = llvm.load %a : !llvm.ptr -> i64
    %dev = llvm.inttoptr %di : i64 to !llvm.ptr
    %p1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %z0 = llvm.load %p1 : !llvm.ptr -> i64
    %n = llvm.load %p2 : !llvm.ptr -> i64
    %zsz = layout.size @blk_zone
    %bytes = arith.muli %n, %zsz : i64
    %out = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %sec = arith.muli %z0, %zsec : i64
    %r = llvm.call @blk_zone_report(%dev, %sec, %out, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.store %r, %p3 : i64, !llvm.ptr
    return %c0 : i64
  }
  // Cycles to report zones [0, k) in `parts` (1 or 2) ranges, best of 5;
  // ok out: every report returned its range's zones.
  func.func private @zscan_timed(%dev: !llvm.ptr, %k: i64, %parts: i64, %ok: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %max = arith.constant 9223372036854775807 : i64
    %true = arith.constant true
    %args = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %di = llvm.ptrtoint %dev : !llvm.ptr to i64
    %per = arith.divui %k, %parts : i64
    %res:2 = scf.for %r = %c0 to %c5 step %c1 iter_args(%b = %max, %good = %true) -> (i64, i1) : i64 {
      %t0 = native.rdtsc
      scf.for %p = %c0 to %parts step %c1 : i64 {
        %o = arith.muli %p, %c4 : i64
        %a = llvm.getelementptr %args[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %z0 = arith.muli %p, %per : i64
        llvm.store %di, %a : i64, !llvm.ptr
        llvm.store %z0, %a1 : i64, !llvm.ptr
        llvm.store %per, %a2 : i64, !llvm.ptr
        %t = work.spawn @zrange_task(%a) io on %p
        %tp = llvm.getelementptr %ts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
      }
      %g = scf.for %p = %c0 to %parts step %c1 iter_args(%gg = %good) -> (i1) : i64 {
        %tp = llvm.getelementptr %ts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %j = work.join %t
        %o = arith.muli %p, %c4 : i64
        %o3 = arith.addi %o, %c2 : i64
        %o4 = arith.addi %o3, %c1 : i64
        %ep = llvm.getelementptr %args[%o4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %e = llvm.load %ep : !llvm.ptr -> i64
        %full = arith.cmpi eq, %e, %per : i64
        %g1 = arith.andi %gg, %full : i1
        scf.yield %g1 : i1
      }
      %t1 = native.rdtsc
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minui %b, %dt : i64
      scf.yield %b1, %g : i64, i1
    }
    %okv = arith.extui %res#1 : i1 to i64
    llvm.store %okv, %ok : i64, !llvm.ptr
    return %res#0 : i64
  }
  func.func @test_blkz_scan_split() -> i64 attributes {test.cases = "storage-zoned"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @zdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %s = func.call @skip() : () -> i64
      scf.yield %s : i64
    } else {
      %okp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %m0 = llvm.mlir.addressof @m_zs : !llvm.ptr
      %m1 = llvm.mlir.addressof @m_z1 : !llvm.ptr
      %m2 = llvm.mlir.addressof @m_z2 : !llvm.ptr
      %m3 = llvm.mlir.addressof @m_zc : !llvm.ptr
      %acc = scf.for %i = %c0 to %c6 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %i1 = arith.addi %i, %c1 : i64
        %k = arith.shli %c1, %i1 : i64
        %one = func.call @zscan_timed(%dev, %k, %c1, %okp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %ok1 = llvm.load %okp : !llvm.ptr -> i64
        %two = func.call @zscan_timed(%dev, %k, %c2, %okp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %ok2 = llvm.load %okp : !llvm.ptr -> i64
        llvm.call @puts(%m0) : (!llvm.ptr) -> ()
        llvm.call @putu64(%k) : (i64) -> ()
        llvm.call @puts(%m1) : (!llvm.ptr) -> ()
        llvm.call @putu64(%one) : (i64) -> ()
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        llvm.call @putu64(%two) : (i64) -> ()
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        %both = arith.andi %ok1, %ok2 : i64
        %good = arith.cmpi eq, %both, %c1 : i64
        %a1 = func.call @t_expect(%a, %good, %i1) : (i64, i1, i64) -> i64
        scf.yield %a1 : i64
      }
      scf.yield %acc : i64
    }
    return %r : i64
  }
}
