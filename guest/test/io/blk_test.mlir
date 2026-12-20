// virtio-blk driver against the device (io/blk.mlir), including the
// F_CONFIG_WCE cache mode (test_blk_write_cache).  Every test writes
// only to the scratch disk with serial "r0test" (tools/verify.sh cases
// storage and storage-mq attach it after the store disk) and skips
// without touching anything when that disk is absent.
module {
  llvm.mlir.global internal constant @s_test("r0test\00")
  llvm.mlir.global internal constant @msg_none("blk test: no r0test disk\0A\00")
  llvm.mlir.global internal constant @msg_small("blk test: r0test disk too small\0A\00")
  llvm.mlir.global internal constant @msg_ra1("blk: 4 read-ahead streams x 1 MiB: one task \00")
  llvm.mlir.global internal constant @msg_ra2(" ns, a task per stream \00")
  llvm.mlir.global internal constant @msg_ra3(" ns; reads served by read-ahead \00")
  llvm.mlir.global internal constant @msg_ra4("\0A\00")
  llvm.mlir.global internal constant @msg_raw1("blk: 2 writers x 128 x 4 KiB beside 4 read-ahead streams, best of 3: writers \00")
  llvm.mlir.global internal constant @msg_raw2(" us, readers \00")
  llvm.mlir.global internal constant @msg_raw3(" us\0A\00")
  llvm.mlir.global internal constant @msg_pool1("blk: 600 reads beyond the command pools: \00")
  llvm.mlir.global internal constant @msg_pool2(" us, doorbells \00")
  llvm.mlir.global internal constant @skip_oneq("blk test: r0test disk has one queue\00")
  llvm.mlir.global internal constant @msg_mq("blk mq: queues \00")
  llvm.mlir.global internal constant @msg_cpus(" cpus \00")
  llvm.mlir.global internal constant @msg_used(" queues used \00")
  llvm.mlir.global internal constant @msg_fail("blk test: failed step \00")
  llvm.mlir.global internal constant @tag_blk("RING0BLK")
  llvm.mlir.global internal constant @l_read("blk read r0test 100 | head 1\00")
  llvm.mlir.global internal constant @o_read("0000c800  52 49 4e 47 30 42 4c 4b  00 00 00 00 00 00 00 00  |RING0BLK........|\0A\00")
  llvm.mlir.global internal constant @l_zero("blk zero r0test 100 1\00")
  llvm.mlir.global internal constant @o_zero("r0test: zeroed 1 sectors at 100\0A\00")
  llvm.mlir.global internal constant @o_read0("0000c800  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|\0A\00")
  llvm.mlir.global internal constant @l_discard("blk discard r0test 200 8\00")
  llvm.mlir.global internal constant @o_discard("r0test: discarded 8 sectors at 200\0A\00")
  llvm.mlir.global internal constant @l_tmo("blk timeout r0test 15000\00")
  llvm.mlir.global internal constant @o_tmo("r0test: timeout 15000 ms\0A\00")
  llvm.mlir.global internal constant @l_aff("blk affinity r0test 0 0\00")
  llvm.mlir.global internal constant @o_aff("r0test: queue 0 -> cpu 0\0A\00")
  llvm.mlir.global internal constant @l_show("blk r0test\00")
  llvm.mlir.global internal constant @o_show(" r0test 32768 sectors, block 512 B, queues ")
  llvm.mlir.global internal constant @l_nodev("blk nosuchdisk\00")
  llvm.mlir.global internal constant @l_bad("blk read r0test 0 9\00")
  llvm.mlir.global internal constant @o_nodev("blk: ENODEV\0A\00")
  llvm.mlir.global internal constant @o_bad("blk read: EINVAL\0A\00")
  llvm.mlir.global internal constant @l_wt("blk cache r0test writethrough\00")
  llvm.mlir.global internal constant @o_wt("r0test: cache writethrough\0A\00")
  llvm.mlir.global internal constant @l_wbq("blk cache r0test\00")
  llvm.mlir.global internal constant @o_wb("r0test: cache writeback\0A\00")
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @sched_yield()
  llvm.func @blk_find(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_main() -> !llvm.ptr
  llvm.func @blk_serial(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_capacity(!llvm.ptr) -> i64
  llvm.func @blk_features(!llvm.ptr) -> i64
  llvm.func @blk_queue_count(!llvm.ptr) -> i64
  llvm.func @blk_queue_stat(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_stat(!llvm.ptr, i64) -> i64
  llvm.func @blk_vq(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  llvm.func @vq_set_owner(!llvm.ptr, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @blk_set_timeout(!llvm.ptr, i64)
  llvm.func @blk_check_timeouts(!llvm.ptr) -> i64
  llvm.func @blk_req_init(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr)
  llvm.func @blk_submit(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @blk_sync(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @blk_dev_flush(!llvm.ptr) -> i64
  llvm.func @blk_dev_discard(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_dev_write_zeroes(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_timeout(!llvm.ptr) -> i64
  llvm.func @blk_attr(!llvm.ptr, i64) -> i64
  llvm.func @blk_set_write_cache(!llvm.ptr, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)

  //===-- helpers -------------------------------------------------------===//

  func.func private @testdev() -> !llvm.ptr {
    %s = llvm.mlir.addressof @s_test : !llvm.ptr
    %d = llvm.call @blk_find(%s) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    return %d : !llvm.ptr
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
  func.func private @pattern_ok(%buf: !llvm.ptr, %len: i64, %seed: i64, %off: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bad = scf.for %j = %c0 to %len step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %x = arith.addi %off, %j : i64
      %v = func.call @pat(%seed, %x) : (i64, i64) -> i8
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
  func.func private @iszero(%buf: !llvm.ptr, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %bad = scf.for %j = %c0 to %len step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %g = llvm.load %p : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %g, %z8 : i8
      %n = arith.extui %ne : i1 to i64
      %b1 = arith.addi %b, %n : i64
      scf.yield %b1 : i64
    }
    %ok = arith.cmpi eq, %bad, %c0 : i64
    return %ok : i1
  }
  func.func private @req_status(%req: !llvm.ptr) -> i64 {
    %v = layout.load %req, @blk_req::@status atomic acquire : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @set_class(%req: !llvm.ptr, %cls: i64) {
    layout.store %cls, %req, @blk_req::@class : i64, !llvm.ptr
    return
  }
  // Prints the failing step and returns 1 (passes 0 through).
  func.func private @verdict(%failed_at: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bad = arith.cmpi ne, %failed_at, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_fail : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%failed_at) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    %r = arith.select %bad, %c1, %c0 : i64
    return %r : i64
  }
  // First failing step of a list of checks (0 when all hold).
  func.func private @first_bad(%k1: i1, %k2: i1, %k3: i1, %k4: i1, %k5: i1, %k6: i1, %k7: i1, %k8: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %r8 = arith.select %k8, %c0, %c8 : i64
    %r7 = arith.select %k7, %r8, %c7 : i64
    %r6 = arith.select %k6, %r7, %c6 : i64
    %r5 = arith.select %k5, %r6, %c5 : i64
    %r4 = arith.select %k4, %r5, %c4 : i64
    %r3 = arith.select %k3, %r4, %c3 : i64
    %r2 = arith.select %k2, %r3, %c2 : i64
    %r1 = arith.select %k1, %r2, %c1 : i64
    return %r1 : i64
  }

  //===-- basic I/O -----------------------------------------------------===//

  // Single- and multi-buffer transfers, GET_ID, argument checks, and a read
  // on the main (store) disk.
  func.func @test_blk_rw() -> i64 attributes {test.cases = "iommu,iommu-fs,overlap,storage,storage-mq,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %c2048 = arith.constant 2048 : i64
    %c3072 = arith.constant 3072 : i64
    %c4096 = arith.constant 4096 : i64
    %sec = arith.constant 256 : i64
    %seed = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %w = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      func.call @fill(%w, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %wr = llvm.call @blk_dev_rw(%dev, %c1, %sec, %w, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k1 = arith.cmpi eq, %wr, %c0 : i64
      %rr = llvm.call @blk_dev_rw(%dev, %c0, %sec, %rd, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k2a = arith.cmpi eq, %rr, %c4096 : i64
      %k2b = func.call @pattern_ok(%rd, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %k2 = arith.andi %k2a, %k2b : i1
      // Three buffers (1 KiB, 2 KiB, 1 KiB) read the same 4 KiB.
      %rd2 = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %spans = llvm.call @alloc_zeroed(%c100) : (i64) -> !llvm.ptr
      %p1 = llvm.getelementptr %rd2[%c1024] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p2 = llvm.getelementptr %rd2[%c3072] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c2 = arith.constant 2 : i64
      func.call @sg_set(%spans, %c0, %rd2, %c1024) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sg_set(%spans, %c1, %p1, %c2048) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sg_set(%spans, %c2, %p2, %c1024) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %req = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      llvm.call @blk_req_init(%req, %c0, %sec, %spans, %c3, %c8, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      %st = llvm.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
      %k3a = arith.cmpi eq, %st, %c4096 : i64
      %k3b = func.call @pattern_ok(%rd2, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %k3 = arith.andi %k3a, %k3b : i1
      // GET_ID gave the serial blk_find matched; capacity is the 16 MiB
      // image.
      %cap = llvm.call @blk_capacity(%dev) : (!llvm.ptr) -> i64
      %c32768 = arith.constant 32768 : i64
      %k4 = arith.cmpi eq, %cap, %c32768 : i64
      // Argument checks: unknown op, length not a sector multiple, past
      // the end.
      llvm.call @blk_req_init(%req, %c7, %sec, %spans, %c3, %c8, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      %bad1 = llvm.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
      %bad2 = llvm.call @blk_dev_rw(%dev, %c0, %sec, %rd, %c100) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %endsec = arith.subi %cap, %c1 : i64
      %bad3 = llvm.call @blk_dev_rw(%dev, %c0, %endsec, %rd, %c1024) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k5a = arith.cmpi eq, %bad1, %einval : i64
      %k5b = arith.cmpi eq, %bad2, %einval : i64
      %k5c = arith.cmpi eq, %bad3, %einval : i64
      %k5d = arith.andi %k5a, %k5b : i1
      %k5 = arith.andi %k5d, %k5c : i1
      // The main disk (the store's) answers reads too.
      %main = llvm.call @blk_main() : () -> !llvm.ptr
      %mr = llvm.call @blk_dev_rw(%main, %c0, %c0, %rd, %c512) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k6 = arith.cmpi eq, %mr, %c512 : i64
      func.call @sg_set(%spans, %c0, %rd, %c4096) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %k7 = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %true) -> (i1) : i64 {
        func.call @fill(%rd, %c4096, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
        llvm.call @blk_req_init(%req, %c0, %sec, %spans, %c1, %c8, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        func.call @set_class(%req, %c3) : (!llvm.ptr, i64) -> ()
        %poll = arith.cmpi eq, %i, %c1 : i64
        %n = scf.if %poll -> (i64) {
          %fl = native.irq_save
          %r = llvm.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
          native.irq_restore %fl
          scf.yield %r : i64
        } else {
          %r = llvm.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %r : i64
        }
        %lenok = arith.cmpi eq, %n, %c4096 : i64
        %dataok = func.call @pattern_ok(%rd, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
        %ok = arith.andi %lenok, %dataok : i1
        %pass = arith.andi %ok, %acc : i1
        scf.yield %pass : i1
      }
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %k5, %k6, %k7, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      llvm.call @free(%req) : (!llvm.ptr) -> ()
      llvm.call @free(%spans) : (!llvm.ptr) -> ()
      llvm.call @free(%rd2) : (!llvm.ptr) -> ()
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // 300 one-sector buffers exceed the device's seg_max (queue size - 2),
  // so the write is split into several commands that fan in.
  func.func @test_blk_split() -> i64 attributes {test.cases = "iommu,iommu-fs,overlap,storage,storage-mq,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c512 = arith.constant 512 : i64
    %n = arith.constant 300 : i64
    %bytes = arith.constant 153600 : i64
    %sec = arith.constant 1024 : i64
    %seed = arith.constant 11 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %w = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      func.call @fill(%w, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %spansz = layout.size @sg
      %sb = arith.muli %n, %spansz : i64
      %spans = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %o = arith.muli %i, %c512 : i64
        %p = llvm.getelementptr %w[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @sg_set(%spans, %i, %p, %c512) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
      %splits0 = llvm.call @blk_stat(%dev, %c2) : (!llvm.ptr, i64) -> i64
      %req = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      %c1w = arith.constant 1 : i64
      llvm.call @blk_req_init(%req, %c1w, %sec, %spans, %n, %n, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      %st = llvm.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
      %k1 = arith.cmpi eq, %st, %c0 : i64
      %splits1 = llvm.call @blk_stat(%dev, %c2) : (!llvm.ptr, i64) -> i64
      %k2 = arith.cmpi ugt, %splits1, %splits0 : i64
      %rr = llvm.call @blk_dev_rw(%dev, %c0, %sec, %rd, %bytes) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k3 = arith.cmpi eq, %rr, %bytes : i64
      %k4 = func.call @pattern_ok(%rd, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %true, %true, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      llvm.call @free(%req) : (!llvm.ptr) -> ()
      llvm.call @free(%spans) : (!llvm.ptr) -> ()
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // WRITE_ZEROES and DISCARD (the drive uses discard=unmap) read back as
  // zeros; FLUSH completes on a device with a volatile cache.
  func.func @test_blk_zeroes_discard_flush() -> i64 attributes {test.cases = "iommu,iommu-fs,overlap,storage,storage-mq,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c4096 = arith.constant 4096 : i64
    %s1 = arith.constant 2048 : i64
    %s2 = arith.constant 4096 : i64
    %seed = arith.constant 23 : i64
    %fflush = arith.constant 512 : i64
    %fdisc = arith.constant 8192 : i64
    %fwz = arith.constant 16384 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %f = llvm.call @blk_features(%dev) : (!llvm.ptr) -> i64
      %need0 = arith.ori %fflush, %fdisc : i64
      %need = arith.ori %need0, %fwz : i64
      %have = arith.andi %f, %need : i64
      %k1 = arith.cmpi eq, %have, %need : i64
      %w = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      func.call @fill(%w, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %a = llvm.call @blk_dev_rw(%dev, %c1, %s1, %w, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %z = llvm.call @blk_dev_write_zeroes(%dev, %s1, %c8) : (!llvm.ptr, i64, i64) -> i64
      %b = llvm.call @blk_dev_rw(%dev, %c0, %s1, %rd, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k2a = arith.cmpi eq, %a, %c0 : i64
      %k2b = arith.cmpi eq, %z, %c0 : i64
      %k2c = arith.cmpi eq, %b, %c4096 : i64
      %k2d = func.call @iszero(%rd, %c4096) : (!llvm.ptr, i64) -> i1
      %k2e = arith.andi %k2a, %k2b : i1
      %k2f = arith.andi %k2c, %k2d : i1
      %k2 = arith.andi %k2e, %k2f : i1
      %a2 = llvm.call @blk_dev_rw(%dev, %c1, %s2, %w, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %b2 = llvm.call @blk_dev_rw(%dev, %c0, %s2, %rd, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k3 = func.call @pattern_ok(%rd, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %d = llvm.call @blk_dev_discard(%dev, %s2, %c8) : (!llvm.ptr, i64, i64) -> i64
      %b3 = llvm.call @blk_dev_rw(%dev, %c0, %s2, %rd, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k4a = arith.cmpi eq, %d, %c0 : i64
      %k4b = func.call @iszero(%rd, %c4096) : (!llvm.ptr, i64) -> i1
      %k4 = arith.andi %k4a, %k4b : i1
      %fl = llvm.call @blk_dev_flush(%dev) : (!llvm.ptr) -> i64
      %k5 = arith.cmpi eq, %fl, %c0 : i64
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %k5, %true, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }


  // Cache mode (F_CONFIG_WCE): QEMU starts writeback, so FLUSH reaches the
  // device (counter 12); in writethrough mode FLUSH completes without a
  // device command; leaving writeback flushes once; back to writeback.
  func.func @test_blk_write_cache() -> i64 attributes {test.cases = "iommu,iommu-fs,overlap,storage,storage-mq,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %s1 = arith.constant 6144 : i64
    %seed = arith.constant 29 : i64
    %fwce = arith.constant 2048 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %f = llvm.call @blk_features(%dev) : (!llvm.ptr) -> i64
      %hw = arith.andi %f, %fwce : i64
      %k1 = arith.cmpi ne, %hw, %c0 : i64
      %m0 = llvm.call @blk_attr(%dev, %c7) : (!llvm.ptr, i64) -> i64
      %k2 = arith.cmpi eq, %m0, %c1 : i64
      %n0 = llvm.call @blk_stat(%dev, %c12) : (!llvm.ptr, i64) -> i64
      %fl0 = llvm.call @blk_dev_flush(%dev) : (!llvm.ptr) -> i64
      %n1 = llvm.call @blk_stat(%dev, %c12) : (!llvm.ptr, i64) -> i64
      %d1 = arith.subi %n1, %n0 : i64
      %k3a = arith.cmpi eq, %d1, %c1 : i64
      %k3b = arith.cmpi eq, %fl0, %c0 : i64
      %k3 = arith.andi %k3a, %k3b : i1
      %sw = llvm.call @blk_set_write_cache(%dev, %c0) : (!llvm.ptr, i64) -> i64
      %m1 = llvm.call @blk_attr(%dev, %c7) : (!llvm.ptr, i64) -> i64
      %n2 = llvm.call @blk_stat(%dev, %c12) : (!llvm.ptr, i64) -> i64
      %d2 = arith.subi %n2, %n1 : i64
      %k4a = arith.cmpi eq, %sw, %c0 : i64
      %k4b = arith.cmpi eq, %m1, %c0 : i64
      %k4c = arith.cmpi eq, %d2, %c1 : i64
      %k4ab = arith.andi %k4a, %k4b : i1
      %k4 = arith.andi %k4ab, %k4c : i1
      %w = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      func.call @fill(%w, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %a = llvm.call @blk_dev_rw(%dev, %c1, %s1, %w, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %fl1 = llvm.call @blk_dev_flush(%dev) : (!llvm.ptr) -> i64
      %n3 = llvm.call @blk_stat(%dev, %c12) : (!llvm.ptr, i64) -> i64
      %b = llvm.call @blk_dev_rw(%dev, %c0, %s1, %rd, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k5a = arith.cmpi eq, %n3, %n2 : i64
      %k5b = arith.cmpi eq, %fl1, %c0 : i64
      %k5c = func.call @pattern_ok(%rd, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %k5ab = arith.andi %k5a, %k5b : i1
      %k5 = arith.andi %k5ab, %k5c : i1
      %sb = llvm.call @blk_set_write_cache(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %fl2 = llvm.call @blk_dev_flush(%dev) : (!llvm.ptr) -> i64
      %n4 = llvm.call @blk_stat(%dev, %c12) : (!llvm.ptr, i64) -> i64
      %d4 = arith.subi %n4, %n3 : i64
      %m2 = llvm.call @blk_attr(%dev, %c7) : (!llvm.ptr, i64) -> i64
      %k6a = arith.cmpi eq, %sb, %c0 : i64
      %k6b = arith.cmpi eq, %d4, %c1 : i64
      %k6c = arith.cmpi eq, %m2, %c1 : i64
      %k6ab = arith.andi %k6a, %k6b : i1
      %k6 = arith.andi %k6ab, %k6c : i1
      %true = arith.constant true
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %k5, %k6, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- multiqueue ----------------------------------------------------===//

  // Shared state (80 B): 0 device, 8 requests (1000 @blk_req), 16 spans
  // (1000 x 16 B), 24 write buffers, 32 read buffers (1000 x 512 B),
  // 40 tasks, 48 CPU mask, 56 errors, 64 requests, 72 first sector.
  // Completion counter (16 B): remaining, done.
  func.func private @mq_count_cb(%req: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %ctx = layout.load %req, @blk_req::@ctx : !llvm.ptr -> !llvm.ptr
    %old = llvm.atomicrmw sub %ctx, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      %dp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c1, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  func.func private @sget(%s: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @sgetp(%s: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }

  // One phase of one task: submit every request k = idx (mod tasks)
  // asynchronously, wait for all, return how many failed or mismatched.
  func.func private @mq_phase(%s: !llvm.ptr, %idx: i64, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %spansz = layout.size @sg
    %reqsz = layout.size @blk_req
    %c512 = arith.constant 512 : i64
    %dev = func.call @sgetp(%s, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %reqs = func.call @sgetp(%s, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %spans = func.call @sgetp(%s, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %wbuf = func.call @sgetp(%s, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %rbuf = func.call @sgetp(%s, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %nt = func.call @sget(%s, %c5) : (!llvm.ptr, i64) -> i64
    %c8i = arith.constant 8 : i64
    %total = func.call @sget(%s, %c8i) : (!llvm.ptr, i64) -> i64
    %c9i = arith.constant 9 : i64
    %base = func.call @sget(%s, %c9i) : (!llvm.ptr, i64) -> i64
    %isin = arith.cmpi eq, %op, %c0 : i64
    %bufs = arith.select %isin, %rbuf, %wbuf : !llvm.ptr
    %cls = arith.select %isin, %c0, %c2 : i64
    // My share of the requests.
    %left = arith.subi %total, %idx : i64
    %ntm1 = arith.subi %nt, %c1 : i64
    %left1 = arith.addi %left, %ntm1 : i64
    %mine = arith.divui %left1, %nt : i64
    %cnt = llvm.alloca %c1 x !llvm.array<2 x i64> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    llvm.store %mine, %cnt : i64, !llvm.ptr
    %dp = llvm.getelementptr %cnt[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %dp : i64, !llvm.ptr
    %cbp = work.fn_addr @mq_count_cb
    %subfail = scf.for %k = %idx to %total step %nt iter_args(%e = %c0) -> (i64) : i64 {
      %ro = arith.muli %k, %reqsz : i64
      %req = llvm.getelementptr %reqs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %so = arith.muli %k, %spansz : i64
      %span = llvm.getelementptr %spans[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bo = arith.muli %k, %c512 : i64
      %buf = llvm.getelementptr %bufs[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @sg_set(%span, %c0, %buf, %c512) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %sector = arith.addi %base, %k : i64
      llvm.call @blk_req_init(%req, %op, %sector, %span, %c1, %c1, %cbp, %cnt) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      func.call @set_class(%req, %cls) : (!llvm.ptr, i64) -> ()
      %rc = llvm.call @blk_submit(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %rc, %c0 : i64
      scf.if %bad {
        func.call @mq_count_cb(%req) : (!llvm.ptr) -> ()
      }
      %b = arith.extui %bad : i1 to i64
      %e1 = arith.addi %e, %b : i64
      scf.yield %e1 : i64
    }
    scf.while : () -> () {
      %d = llvm.load %dp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %notyet = arith.cmpi eq, %d, %c0 : i64
      scf.condition(%notyet)
    } do {
      llvm.call @sched_yield() : () -> ()
      scf.yield
    }
    %want = arith.select %isin, %c512, %c0 : i64
    %seed = arith.constant 41 : i64
    %verfail = scf.for %k = %idx to %total step %nt iter_args(%e = %c0) -> (i64) : i64 {
      %ro = arith.muli %k, %reqsz : i64
      %req = llvm.getelementptr %reqs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %st = func.call @req_status(%req) : (!llvm.ptr) -> i64
      %stok = arith.cmpi eq, %st, %want : i64
      %bo = arith.muli %k, %c512 : i64
      %buf = llvm.getelementptr %bufs[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %off = arith.muli %k, %c512 : i64
      %dok = scf.if %isin -> (i1) {
        %x = func.call @pattern_ok(%buf, %c512, %seed, %off) : (!llvm.ptr, i64, i64, i64) -> i1
        scf.yield %x : i1
      } else {
        %t = arith.constant true
        scf.yield %t : i1
      }
      %good = arith.andi %stok, %dok : i1
      %b = arith.select %good, %c0, %c1 : i64
      %e1 = arith.addi %e, %b : i64
      scf.yield %e1 : i64
    }
    %all = arith.addi %subfail, %verfail : i64
    return %all : i64
  }

  // Task body: let idle CPUs steal the task, then write and read back.
  func.func private @mq_task(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c63 = arith.constant 63 : i64
    %spin = arith.constant 3000000 : i64
    %s = func.call @sgetp(%arg, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %idx = func.call @sget(%arg, %c1) : (!llvm.ptr, i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %until = arith.addi %t0, %spin : i64
    scf.while : () -> () {
      %now = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %now, %until : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    %cpu = llvm.call @cpu_id() : () -> i64
    %cb = arith.minui %cpu, %c63 : i64
    %bit = arith.shli %c1, %cb : i64
    %mp = llvm.getelementptr %s[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw _or %mp, %bit acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %c1w = arith.constant 1 : i64
    %e1 = func.call @mq_phase(%s, %idx, %c1w) : (!llvm.ptr, i64, i64) -> i64
    %e2 = func.call @mq_phase(%s, %idx, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e = arith.addi %e1, %e2 : i64
    %ep = llvm.getelementptr %s[%c7] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o2 = llvm.atomicrmw add %ep, %e acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return %c0 : i64
  }

  func.func private @popcount(%x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %n = scf.for %i = %c0 to %c64 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %s = arith.shrui %x, %i : i64
      %b = arith.andi %s, %c1 : i64
      %a1 = arith.addi %a, %b : i64
      scf.yield %a1 : i64
    }
    return %n : i64
  }

  // 1000 one-sector writes then reads, submitted concurrently by tasks
  // spread over every CPU; every block reads back what was written and,
  // with several queues, completions arrive on more than one queue.
  func.func @test_blk_mq() -> i64 attributes {test.cases = "iommu,iommu-fs,storage-mq,viommu"} {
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
    %c16 = arith.constant 16 : i64
    %c80 = arith.constant 80 : i64
    %reqsz = layout.size @blk_req
    %c512 = arith.constant 512 : i64
    %total = arith.constant 1000 : i64
    %base = arith.constant 16384 : i64
    %seed = arith.constant 41 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %nq0 = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %q = llvm.call @blk_queue_count(%dev) : (!llvm.ptr) -> i64
      scf.yield %q : i64
    }
    %single = arith.cmpi ule, %nq0, %c1 : i64
    %r = scf.if %single -> (i64) {
      %wnone = llvm.mlir.addressof @msg_none : !llvm.ptr
      %woneq = llvm.mlir.addressof @skip_oneq : !llvm.ptr
      %why = llvm.select %none, %wnone, %woneq : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %cpus = llvm.load %gc : !llvm.ptr -> i64
      %nt0 = arith.muli %cpus, %c2 : i64
      %nt = arith.maxui %nt0, %c4 : i64
      %nq = llvm.call @blk_queue_count(%dev) : (!llvm.ptr) -> i64
      %rb = arith.muli %total, %reqsz : i64
      %spansz = layout.size @sg
      %sb = arith.muli %total, %spansz : i64
      %db = arith.muli %total, %c512 : i64
      %s = llvm.call @alloc_zeroed(%c80) : (i64) -> !llvm.ptr
      %reqs = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
      %spans = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
      %wbuf = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
      %rbuf = llvm.call @alloc_zeroed(%db) : (i64) -> !llvm.ptr
      func.call @fill(%wbuf, %db, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %p0 = llvm.getelementptr %s[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %dev, %p0 : !llvm.ptr, !llvm.ptr
      %p1 = llvm.getelementptr %s[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %reqs, %p1 : !llvm.ptr, !llvm.ptr
      %p2 = llvm.getelementptr %s[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %spans, %p2 : !llvm.ptr, !llvm.ptr
      %p3 = llvm.getelementptr %s[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %wbuf, %p3 : !llvm.ptr, !llvm.ptr
      %p4 = llvm.getelementptr %s[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %rbuf, %p4 : !llvm.ptr, !llvm.ptr
      %p5 = llvm.getelementptr %s[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %nt, %p5 : i64, !llvm.ptr
      %p8 = llvm.getelementptr %s[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %total, %p8 : i64, !llvm.ptr
      %p9 = llvm.getelementptr %s[%c9] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %base, %p9 : i64, !llvm.ptr
      // Completed commands per queue before the run.
      %qb = arith.muli %nq, %c8 : i64
      %before = llvm.call @alloc_zeroed(%qb) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %nq step %c1 : i64 {
        %v = llvm.call @blk_queue_stat(%dev, %i, %c0) : (!llvm.ptr, i64, i64) -> i64
        %p = llvm.getelementptr %before[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %p : i64, !llvm.ptr
      }
      %tb = arith.muli %nt, %c8 : i64
      %tasks = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
      %ab = arith.muli %nt, %c16 : i64
      %args = llvm.call @alloc_zeroed(%ab) : (i64) -> !llvm.ptr
      %fnp = work.fn_addr @mq_task
      %batch = arith.constant 2 : i32
      scf.for %i = %c0 to %nt step %c1 : i64 {
        %a = arith.muli %i, %c2 : i64
        %ap = llvm.getelementptr %args[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %s, %ap : !llvm.ptr, !llvm.ptr
        %ai = llvm.getelementptr %ap[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %i, %ai : i64, !llvm.ptr
        %t = work.spawn @mq_task(%ap) batch
        %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
      }
      scf.for %i = %c0 to %nt step %c1 : i64 {
        %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %j = work.join %t
      }
      %errs = func.call @sget(%s, %c7) : (!llvm.ptr, i64) -> i64
      %mask = func.call @sget(%s, %c6) : (!llvm.ptr, i64) -> i64
      %ncpu = func.call @popcount(%mask) : (i64) -> i64
      %used = scf.for %i = %c0 to %nq step %c1 iter_args(%u = %c0) -> (i64) : i64 {
        %v = llvm.call @blk_queue_stat(%dev, %i, %c0) : (!llvm.ptr, i64, i64) -> i64
        %p = llvm.getelementptr %before[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %b = llvm.load %p : !llvm.ptr -> i64
        %more = arith.cmpi ugt, %v, %b : i64
        %x = arith.extui %more : i1 to i64
        %u1 = arith.addi %u, %x : i64
        scf.yield %u1 : i64
      }
      %m = llvm.mlir.addressof @msg_mq : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%nq) : (i64) -> ()
      %mc = llvm.mlir.addressof @msg_cpus : !llvm.ptr
      llvm.call @puts(%mc) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ncpu) : (i64) -> ()
      %mu = llvm.mlir.addressof @msg_used : !llvm.ptr
      llvm.call @puts(%mu) : (!llvm.ptr) -> ()
      llvm.call @putu64(%used) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      %k1 = arith.cmpi eq, %errs, %c0 : i64
      // Tasks ran on several CPUs when there are several.
      %multicpu = arith.cmpi ugt, %cpus, %c1 : i64
      %spread = arith.cmpi ugt, %ncpu, %c1 : i64
      %k2 = arith.select %multicpu, %spread, %true : i1
      // Several queues saw completions when several exist and CPUs did.
      %multiq = arith.cmpi ugt, %nq, %c1 : i64
      %qspread = arith.cmpi ugt, %used, %c1 : i64
      %need = arith.andi %multiq, %spread : i1
      %k3 = arith.select %need, %qspread, %true : i1
      %fb = func.call @first_bad(%k1, %k2, %k3, %true, %true, %true, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      llvm.call @free(%args) : (!llvm.ptr) -> ()
      llvm.call @free(%tasks) : (!llvm.ptr) -> ()
      llvm.call @free(%before) : (!llvm.ptr) -> ()
      llvm.call @free(%rbuf) : (!llvm.ptr) -> ()
      llvm.call @free(%wbuf) : (!llvm.ptr) -> ()
      llvm.call @free(%spans) : (!llvm.ptr) -> ()
      llvm.call @free(%reqs) : (!llvm.ptr) -> ()
      llvm.call @free(%s) : (!llvm.ptr) -> ()
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- read-ahead ----------------------------------------------------===//

  // Expected byte pattern of sector s in the read-ahead region: sectors
  // [S+24, S+32) were rewritten with seed 99 midway, the rest is seed 77.
  func.func private @ra_check(%buf: !llvm.ptr, %s: i64, %base: i64) -> i1 {
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %s77 = arith.constant 77 : i64
    %s99 = arith.constant 99 : i64
    %rel = arith.subi %s, %base : i64
    %ge = arith.cmpi uge, %rel, %c24 : i64
    %lt = arith.cmpi ult, %rel, %c32 : i64
    %new = arith.andi %ge, %lt : i1
    %relnew = arith.subi %rel, %c24 : i64
    %r0 = arith.select %new, %relnew, %rel : i64
    %seed = arith.select %new, %s99, %s77 : i64
    %off = arith.muli %r0, %c512 : i64
    %ok = func.call @pattern_ok(%buf, %c1024, %seed, %off) : (!llvm.ptr, i64, i64, i64) -> i1
    return %ok : i1
  }

  // Sequential 2-sector reads are served from read-ahead (copied or
  // coalesced with the prefetch); a write in the middle of the stream
  // invalidates the prefetched copy.
  func.func @test_blk_readahead() -> i64 attributes {test.cases = "iommu,iommu-fs,overlap,storage,storage-mq,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c1024 = arith.constant 1024 : i64
    %c4096 = arith.constant 4096 : i64
    %c32k = arith.constant 32768 : i64
    %base = arith.constant 8192 : i64
    %s77 = arith.constant 77 : i64
    %s99 = arith.constant 99 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %w = llvm.call @alloc(%c32k) : (i64) -> !llvm.ptr
      %w2 = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
      func.call @fill(%w, %c32k, %s77, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @fill(%w2, %c4096, %s99, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %c1w = arith.constant 1 : i64
      %a = llvm.call @blk_dev_rw(%dev, %c1w, %base, %w, %c32k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k1 = arith.cmpi eq, %a, %c0 : i64
      %h0 = llvm.call @blk_stat(%dev, %c3) : (!llvm.ptr, i64) -> i64
      %j0 = llvm.call @blk_stat(%dev, %c6) : (!llvm.ptr, i64) -> i64
      %i0 = llvm.call @blk_stat(%dev, %c4) : (!llvm.ptr, i64) -> i64
      %bad = scf.for %i = %c0 to %c32 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %mid = arith.cmpi eq, %i, %c10 : i64
        scf.if %mid {
          %s24 = arith.addi %base, %c24 : i64
          %x = llvm.call @blk_dev_rw(%dev, %c1w, %s24, %w2, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        }
        %off = arith.muli %i, %c2 : i64
        %s = arith.addi %base, %off : i64
        %got = llvm.call @blk_dev_rw(%dev, %c0, %s, %rd, %c1024) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %lenok = arith.cmpi eq, %got, %c1024 : i64
        %dok = func.call @ra_check(%rd, %s, %base) : (!llvm.ptr, i64, i64) -> i1
        %good = arith.andi %lenok, %dok : i1
        %x1 = arith.select %good, %c0, %c1 : i64
        %b1 = arith.addi %b, %x1 : i64
        scf.yield %b1 : i64
      }
      %k2 = arith.cmpi eq, %bad, %c0 : i64
      %h1 = llvm.call @blk_stat(%dev, %c3) : (!llvm.ptr, i64) -> i64
      %j1 = llvm.call @blk_stat(%dev, %c6) : (!llvm.ptr, i64) -> i64
      %i1 = llvm.call @blk_stat(%dev, %c4) : (!llvm.ptr, i64) -> i64
      %hits = arith.subi %h1, %h0 : i64
      %joins = arith.subi %j1, %j0 : i64
      %served = arith.addi %hits, %joins : i64
      %k3 = arith.cmpi ugt, %i1, %i0 : i64
      %k4 = arith.cmpi ugt, %served, %c4 : i64
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %true, %true, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w2) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- timeout -------------------------------------------------------===//

  func.func private @flag_cb(%req: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %ctx = layout.load %req, @blk_req::@ctx : !llvm.ptr -> !llvm.ptr
    llvm.store %c1, %ctx atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // With a 1 ns timeout a read posted with interrupts off (its queue
  // interrupting this CPU) is overdue at once: the check resets the device, the read completes with -ETIMEDOUT,
  // and the re-initialised device serves I/O again.
  func.func @test_blk_timeout() -> i64 attributes {test.cases = "iommu,iommu-fs,overlap,storage,storage-mq,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %c4096 = arith.constant 4096 : i64
    %attempts = arith.constant 50 : i64
    %etimedout = arith.constant -110 : i64
    %ten = arith.constant 10000000000 : i64
    %sec = arith.constant 512 : i64
    %seed = arith.constant 3 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %span = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
      %req = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      %flag = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
      func.call @sg_set(%span, %c0, %buf, %c4096) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %resets0 = llvm.call @blk_stat(%dev, %c5) : (!llvm.ptr, i64) -> i64
      %one_ns = arith.constant 1 : i64
      llvm.call @blk_set_timeout(%dev, %one_ns) : (!llvm.ptr, i64) -> ()
      %cbp = work.fn_addr @flag_cb
      %got:2 = scf.while (%n = %c0, %hit = %false) : (i64, i1) -> (i64, i1) {
        %more = arith.cmpi ult, %n, %attempts : i64
        %miss = arith.xori %hit, %true : i1
        %go = arith.andi %more, %miss : i1
        scf.condition(%go) %n, %hit : i64, i1
      } do {
      ^bb0(%n0: i64, %h0: i1):
        llvm.store %c0, %flag atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        llvm.call @blk_req_init(%req, %c0, %c64, %span, %c1, %c8, %cbp, %flag) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        %fl = native.irq_save
        // This CPU's queue interrupts this CPU, so nothing reaps the read
        // before the check.
        %cpu = llvm.call @cpu_id() : () -> i64
        %nq = llvm.call @blk_queue_count(%dev) : (!llvm.ptr) -> i64
        %qi = arith.remui %cpu, %nq : i64
        %vq = llvm.call @blk_vq(%dev, %qi) : (!llvm.ptr, i64) -> !llvm.ptr
        %c9 = arith.constant 9 : i64
        %owner = llvm.call @vq_stat(%vq, %c9) : (!llvm.ptr, i64) -> i64
        %moved = arith.cmpi ne, %owner, %cpu : i64
        scf.if %moved {
          %mv = llvm.call @vq_set_owner(%vq, %cpu) : (!llvm.ptr, i64) -> i64
        }
        %rc = llvm.call @blk_submit(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
        %chk = llvm.call @blk_check_timeouts(%dev) : (!llvm.ptr) -> i64
        native.irq_restore %fl
        %posted = arith.cmpi eq, %rc, %c0 : i64
        scf.if %posted {
          scf.while : () -> () {
            %d = llvm.load %flag atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
            %notyet = arith.cmpi eq, %d, %c0 : i64
            scf.condition(%notyet)
          } do {
            native.pause
            scf.yield
          }
        }
        %st = func.call @req_status(%req) : (!llvm.ptr) -> i64
        %to = arith.cmpi eq, %st, %etimedout : i64
        %hit1 = arith.andi %posted, %to : i1
        %n1 = arith.addi %n0, %c1 : i64
        scf.yield %n1, %hit1 : i64, i1
      }
      llvm.call @blk_set_timeout(%dev, %ten) : (!llvm.ptr, i64) -> ()
      %resets1 = llvm.call @blk_stat(%dev, %c5) : (!llvm.ptr, i64) -> i64
      %k1 = arith.andi %got#1, %true : i1
      %k2 = arith.cmpi ugt, %resets1, %resets0 : i64
      // The device works after the reset.
      %w = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      func.call @fill(%w, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %c1w = arith.constant 1 : i64
      %a = llvm.call @blk_dev_rw(%dev, %c1w, %sec, %w, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %b = llvm.call @blk_dev_rw(%dev, %c0, %sec, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k3a = arith.cmpi eq, %a, %c0 : i64
      %k3b = arith.cmpi eq, %b, %c4096 : i64
      %k3c = func.call @pattern_ok(%buf, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %k3d = arith.andi %k3a, %k3b : i1
      %k3 = arith.andi %k3d, %k3c : i1
      %fb = func.call @first_bad(%k1, %k2, %k3, %true, %true, %true, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      llvm.call @free(%flag) : (!llvm.ptr) -> ()
      llvm.call @free(%req) : (!llvm.ptr) -> ()
      llvm.call @free(%span) : (!llvm.ptr) -> ()
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The shell's `blk` command on the scratch disk: a sector dump, the
  // same sector zeroed (WRITE_ZEROES) and dumped again, a discard, the
  // timeout setting, moving queue 0's interrupt to CPU 0, the device line
  // (after "blk<index>"), and failures (unknown device, too many sectors)
  // that print their error in the session's text.
  func.func @test_blk_shell() -> i64 attributes {test.cases = "iommu,iommu-fs,overlap,storage,storage-mq,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c43 = arith.constant 43 : i64
    %c100 = arith.constant 100 : i64
    %c512 = arith.constant 512 : i64
    %cap = arith.constant 4096 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      // Sector 100: "RING0BLK", then zeroes.
      %w = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      %tag = llvm.mlir.addressof @tag_blk : !llvm.ptr
      "llvm.intr.memcpy"(%w, %tag, %c8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %wr = llvm.call @blk_dev_rw(%dev, %c1, %c100, %w, %c512) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      %k1a = arith.cmpi eq, %wr, %c0 : i64
      %lr = llvm.mlir.addressof @l_read : !llvm.ptr
      %or = llvm.mlir.addressof @o_read : !llvm.ptr
      %k1b = func.call @t_sh_expect(%lr, %c0, %or) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %lz = llvm.mlir.addressof @l_zero : !llvm.ptr
      %oz = llvm.mlir.addressof @o_zero : !llvm.ptr
      %k1c = func.call @t_sh_expect(%lz, %c0, %oz) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %or0 = llvm.mlir.addressof @o_read0 : !llvm.ptr
      %k1d = func.call @t_sh_expect(%lr, %c0, %or0) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %ld = llvm.mlir.addressof @l_discard : !llvm.ptr
      %od = llvm.mlir.addressof @o_discard : !llvm.ptr
      %k1e = func.call @t_sh_expect(%ld, %c0, %od) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %k1ab = arith.andi %k1a, %k1b : i1
      %k1cd = arith.andi %k1c, %k1d : i1
      %k1abcd = arith.andi %k1ab, %k1cd : i1
      %k1 = arith.andi %k1abcd, %k1e : i1
      %old = llvm.call @blk_timeout(%dev) : (!llvm.ptr) -> i64
      %lt = llvm.mlir.addressof @l_tmo : !llvm.ptr
      %ot = llvm.mlir.addressof @o_tmo : !llvm.ptr
      %k2a = func.call @t_sh_expect(%lt, %c0, %ot) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %now = llvm.call @blk_timeout(%dev) : (!llvm.ptr) -> i64
      %ns15 = arith.constant 15000000000 : i64
      %k2b = arith.cmpi eq, %now, %ns15 : i64
      llvm.call @blk_set_timeout(%dev, %old) : (!llvm.ptr, i64) -> ()
      %k2 = arith.andi %k2a, %k2b : i1
      %la = llvm.mlir.addressof @l_aff : !llvm.ptr
      %oa = llvm.mlir.addressof @o_aff : !llvm.ptr
      %k3a = func.call @t_sh_expect(%la, %c0, %oa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %vq = llvm.call @blk_vq(%dev, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %cpu = llvm.call @vq_stat(%vq, %c9) : (!llvm.ptr, i64) -> i64
      %k3b = arith.cmpi eq, %cpu, %c0 : i64
      %k3 = arith.andi %k3a, %k3b : i1
      %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %ls = llvm.mlir.addressof @l_show : !llvm.ptr
      %sst, %slen = func.call @t_sh_capture(%ls, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %c4 = arith.constant 4 : i64
      %at4 = llvm.getelementptr %out[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %os = llvm.mlir.addressof @o_show : !llvm.ptr
      %d = llvm.call @memcmp(%at4, %os, %c43) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %k4a = arith.cmpi eq, %d, %z32 : i32
      %k4b = arith.cmpi eq, %sst, %c0 : i64
      %long = arith.cmpi ugt, %slen, %c100 : i64
      %k4ab = arith.andi %k4a, %k4b : i1
      %k4 = arith.andi %k4ab, %long : i1
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      %ln = llvm.mlir.addressof @l_nodev : !llvm.ptr
      %oe = llvm.mlir.addressof @o_nodev : !llvm.ptr
      %k5 = func.call @t_sh_expect(%ln, %c1, %oe) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %lb = llvm.mlir.addressof @l_bad : !llvm.ptr
      %ob = llvm.mlir.addressof @o_bad : !llvm.ptr
      %k6 = func.call @t_sh_expect(%lb, %c1, %ob) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %k5, %k6, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  //===-- geometry, topology, cache, merging, command pool --------------===//

  // The storage case gives r0test cyls=32 heads=16 secs=64,
  // physical_block_size=4096, min_io_size=8192, opt_io_size=65536 and
  // config-wce: GEOMETRY, TOPOLOGY and CONFIG_WCE are negotiated and their
  // values reported.
  func.func @test_blk_topology() -> i64 attributes {test.cases = "storage"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c18 = arith.constant 18 : i64
    %fneed = arith.constant 3088 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %f = llvm.call @blk_features(%dev) : (!llvm.ptr) -> i64
      %have = arith.andi %f, %fneed : i64
      %k1 = arith.cmpi eq, %have, %fneed : i64
      %cy = llvm.call @blk_attr(%dev, %c0) : (!llvm.ptr, i64) -> i64
      %hd = llvm.call @blk_attr(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %sc = llvm.call @blk_attr(%dev, %c2) : (!llvm.ptr, i64) -> i64
      %c32 = arith.constant 32 : i64
      %c16 = arith.constant 16 : i64
      %c64 = arith.constant 64 : i64
      %g1 = arith.cmpi eq, %cy, %c32 : i64
      %g2 = arith.cmpi eq, %hd, %c16 : i64
      %g3 = arith.cmpi eq, %sc, %c64 : i64
      %g12 = arith.andi %g1, %g2 : i1
      %k2 = arith.andi %g12, %g3 : i1
      %pbs = llvm.call @blk_attr(%dev, %c3) : (!llvm.ptr, i64) -> i64
      %ao = llvm.call @blk_attr(%dev, %c4) : (!llvm.ptr, i64) -> i64
      %c4096 = arith.constant 4096 : i64
      %t1 = arith.cmpi eq, %pbs, %c4096 : i64
      %t2 = arith.cmpi eq, %ao, %c0 : i64
      %k3 = arith.andi %t1, %t2 : i1
      %mio = llvm.call @blk_attr(%dev, %c5) : (!llvm.ptr, i64) -> i64
      %oio = llvm.call @blk_attr(%dev, %c6) : (!llvm.ptr, i64) -> i64
      %c8192 = arith.constant 8192 : i64
      %c65536 = arith.constant 65536 : i64
      %t3 = arith.cmpi eq, %mio, %c8192 : i64
      %t4 = arith.cmpi eq, %oio, %c65536 : i64
      %k4 = arith.andi %t3, %t4 : i1
      %wb = llvm.call @blk_attr(%dev, %c7) : (!llvm.ptr, i64) -> i64
      %k5 = arith.cmpi eq, %wb, %c1 : i64
      %bad = llvm.call @blk_attr(%dev, %c18) : (!llvm.ptr, i64) -> i64
      %k6 = arith.cmpi eq, %bad, %einval : i64
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %k5, %k6, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // CONFIG_WCE: `blk cache r0test writethrough` writes the writeback field;
  // a FLUSH then completes without a device command (blk_stat 11), and
  // after switching back to writeback it reaches the device again.
  func.func @test_blk_cache() -> i64 attributes {test.cases = "storage"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c11 = arith.constant 11 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %lwt = llvm.mlir.addressof @l_wt : !llvm.ptr
      %owt = llvm.mlir.addressof @o_wt : !llvm.ptr
      %k1 = func.call @t_sh_expect(%lwt, %c0, %owt) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %wb0 = llvm.call @blk_attr(%dev, %c7) : (!llvm.ptr, i64) -> i64
      %k2 = arith.cmpi eq, %wb0, %c0 : i64
      %cmd0 = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %sk0 = llvm.call @blk_stat(%dev, %c11) : (!llvm.ptr, i64) -> i64
      %fl0 = llvm.call @blk_dev_flush(%dev) : (!llvm.ptr) -> i64
      %cmd1 = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %sk1 = llvm.call @blk_stat(%dev, %c11) : (!llvm.ptr, i64) -> i64
      %a1 = arith.cmpi eq, %fl0, %c0 : i64
      %a2 = arith.cmpi eq, %cmd1, %cmd0 : i64
      %sk0p = arith.addi %sk0, %c1 : i64
      %a3 = arith.cmpi eq, %sk1, %sk0p : i64
      %a12 = arith.andi %a1, %a2 : i1
      %k3 = arith.andi %a12, %a3 : i1
      %sw = llvm.call @blk_set_write_cache(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %wb1 = llvm.call @blk_attr(%dev, %c7) : (!llvm.ptr, i64) -> i64
      %b1 = arith.cmpi eq, %sw, %c0 : i64
      %b2 = arith.cmpi eq, %wb1, %c1 : i64
      %k4 = arith.andi %b1, %b2 : i1
      %cmd2 = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %fl1 = llvm.call @blk_dev_flush(%dev) : (!llvm.ptr) -> i64
      %cmd3 = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %d1 = arith.cmpi eq, %fl1, %c0 : i64
      %cmd2p = arith.addi %cmd2, %c1 : i64
      %d2 = arith.cmpi eq, %cmd3, %cmd2p : i64
      %k5 = arith.andi %d1, %d2 : i1
      %lq = llvm.mlir.addressof @l_wbq : !llvm.ptr
      %owb = llvm.mlir.addressof @o_wb : !llvm.ptr
      %k6 = func.call @t_sh_expect(%lq, %c0, %owb) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %k5, %k6, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Waits for the counter mq_count_cb counts down (16 B: remaining, done).
  func.func private @wait_count(%cnt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %dp = llvm.getelementptr %cnt[1] : (!llvm.ptr) -> !llvm.ptr, i64
    scf.while : () -> () {
      %d = llvm.load %dp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %notyet = arith.cmpi eq, %d, %c0 : i64
      scf.condition(%notyet)
    } do {
      llvm.call @sched_yield() : () -> ()
      scf.yield
    }
    return
  }

  // Submits n asynchronous one-buffer requests of `bytes` each: request k
  // at sector base + k * stride, buffer buf + k * bytes; waits for all and
  // returns how many did not end with status `want`.
  func.func private @burst(%dev: !llvm.ptr, %op: i64, %n: i64, %base: i64, %stride: i64, %buf: !llvm.ptr, %bytes: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %reqsz = layout.size @blk_req
    %spansz = layout.size @sg
    %rb = arith.muli %n, %reqsz : i64
    %sb = arith.muli %n, %spansz : i64
    %reqs = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
    %spans = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
    %cnt = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    llvm.store %n, %cnt : i64, !llvm.ptr
    %cbp = work.fn_addr @mq_count_cb
    %ns = arith.shrui %bytes, %c9 : i64
    %subfail = scf.for %k = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %ro = arith.muli %k, %reqsz : i64
      %req = llvm.getelementptr %reqs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %so = arith.muli %k, %spansz : i64
      %span = llvm.getelementptr %spans[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bo = arith.muli %k, %bytes : i64
      %b = llvm.getelementptr %buf[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @sg_set(%span, %c0, %b, %bytes) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %off = arith.muli %k, %stride : i64
      %sector = arith.addi %base, %off : i64
      llvm.call @blk_req_init(%req, %op, %sector, %span, %c1, %ns, %cbp, %cnt) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      func.call @set_class(%req, %c2) : (!llvm.ptr, i64) -> ()
      %rc = llvm.call @blk_submit(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %rc, %c0 : i64
      scf.if %bad {
        func.call @mq_count_cb(%req) : (!llvm.ptr) -> ()
      }
      %x = arith.extui %bad : i1 to i64
      %e1 = arith.addi %e, %x : i64
      scf.yield %e1 : i64
    }
    func.call @wait_count(%cnt) : (!llvm.ptr) -> ()
    %stfail = scf.for %k = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %ro = arith.muli %k, %reqsz : i64
      %req = llvm.getelementptr %reqs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %st = func.call @req_status(%req) : (!llvm.ptr) -> i64
      %ne = arith.cmpi ne, %st, %want : i64
      %x = arith.extui %ne : i1 to i64
      %e1 = arith.addi %e, %x : i64
      scf.yield %e1 : i64
    }
    llvm.call @free(%cnt) : (!llvm.ptr) -> ()
    llvm.call @free(%spans) : (!llvm.ptr) -> ()
    llvm.call @free(%reqs) : (!llvm.ptr) -> ()
    %all = arith.addi %subfail, %stfail : i64
    return %all : i64
  }

  // 16 adjacent asynchronous 4 KiB writes: the first goes out at once, the
  // rest gather on the plugged queue and are merged, so the device sees
  // fewer commands than requests (blk_stat 1, 8), and the data reads back
  // unchanged.
  func.func @test_blk_merge() -> i64 attributes {test.cases = "storage,storage-mq"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %n = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %bytes = arith.constant 65536 : i64
    %base = arith.constant 20480 : i64
    %seed = arith.constant 61 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %w = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      func.call @fill(%w, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %cmd0 = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %m0 = llvm.call @blk_stat(%dev, %c8) : (!llvm.ptr, i64) -> i64
      %fails = func.call @burst(%dev, %c1, %n, %base, %c8, %w, %c4096, %c0) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      %k1 = arith.cmpi eq, %fails, %c0 : i64
      %cmd1 = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %m1 = llvm.call @blk_stat(%dev, %c8) : (!llvm.ptr, i64) -> i64
      %dc = arith.subi %cmd1, %cmd0 : i64
      %k2 = arith.cmpi ult, %dc, %n : i64
      %k3 = arith.cmpi ugt, %m1, %m0 : i64
      %got = llvm.call @blk_dev_rw(%dev, %c0, %base, %rd, %bytes) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k4 = arith.cmpi eq, %got, %bytes : i64
      %k5 = func.call @pattern_ok(%rd, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %k5, %true, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Doorbells rung on the device's queues so far (vq_stat 0).
  func.func private @doorbells(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nq = llvm.call @blk_queue_count(%dev) : (!llvm.ptr) -> i64
    %d = scf.for %q = %c0 to %nq step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %vq = llvm.call @blk_vq(%dev, %q) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.call @vq_stat(%vq, %c0) : (!llvm.ptr, i64) -> i64
      %a = arith.addi %acc, %x : i64
      scf.yield %a : i64
    }
    return %d : i64
  }

  // 600 asynchronous non-adjacent one-sector reads at once exceed every
  // queue's command pool (one slot per ring entry): the excess waits in the
  // backlog for slots, every read returns its data, and afterwards every
  // slot is free again and nothing is in flight.  Prints the burst's time
  // and the doorbells it rang (each completion re-dispatches the backlog:
  // io/blk.mlir blk_vq_done).
  func.func @test_blk_pool() -> i64 attributes {test.cases = "storage,storage-mq"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %n = arith.constant 600 : i64
    %span = arith.constant 614400 : i64
    %base = arith.constant 24576 : i64
    %seed = arith.constant 67 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      // 1200 sectors of pattern; reads take every other sector.
      %w = llvm.call @alloc(%span) : (i64) -> !llvm.ptr
      func.call @fill(%w, %span, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %wr = llvm.call @blk_dev_rw(%dev, %c1, %base, %w, %span) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %k1 = arith.cmpi eq, %wr, %c0 : i64
      %rbytes = arith.muli %n, %c512 : i64
      %rd = llvm.call @alloc_zeroed(%rbytes) : (i64) -> !llvm.ptr
      %db0 = func.call @doorbells(%dev) : (!llvm.ptr) -> i64
      %bt0 = llvm.call @monotonic_ns() : () -> i64
      %fails = func.call @burst(%dev, %c0, %n, %base, %c2, %rd, %c512, %c512) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      %bt1 = llvm.call @monotonic_ns() : () -> i64
      %db1 = func.call @doorbells(%dev) : (!llvm.ptr) -> i64
      %mp1 = llvm.mlir.addressof @msg_pool1 : !llvm.ptr
      llvm.call @puts(%mp1) : (!llvm.ptr) -> ()
      %bns = arith.subi %bt1, %bt0 : i64
      %c1000 = arith.constant 1000 : i64
      %bus = arith.divui %bns, %c1000 : i64
      llvm.call @putu64(%bus) : (i64) -> ()
      %mp2 = llvm.mlir.addressof @msg_pool2 : !llvm.ptr
      llvm.call @puts(%mp2) : (!llvm.ptr) -> ()
      %dbn = arith.subi %db1, %db0 : i64
      llvm.call @putu64(%dbn) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      %k2 = arith.cmpi eq, %fails, %c0 : i64
      %bad = scf.for %k = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %o = arith.muli %k, %c512 : i64
        %p = llvm.getelementptr %rd[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %src = arith.muli %k, %c1024 : i64
        %ok = func.call @pattern_ok(%p, %c512, %seed, %src) : (!llvm.ptr, i64, i64, i64) -> i1
        %x = arith.select %ok, %c0, %c1 : i64
        %e1 = arith.addi %e, %x : i64
        scf.yield %e1 : i64
      }
      %k3 = arith.cmpi eq, %bad, %c0 : i64
      %nq = llvm.call @blk_queue_count(%dev) : (!llvm.ptr) -> i64
      %qbad = scf.for %q = %c0 to %nq step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %depth = llvm.call @blk_queue_stat(%dev, %q, %c2) : (!llvm.ptr, i64, i64) -> i64
        %free = llvm.call @blk_queue_stat(%dev, %q, %c9) : (!llvm.ptr, i64, i64) -> i64
        %infl = llvm.call @blk_queue_stat(%dev, %q, %c3) : (!llvm.ptr, i64, i64) -> i64
        %peak = llvm.call @blk_queue_stat(%dev, %q, %c1) : (!llvm.ptr, i64, i64) -> i64
        %a = arith.cmpi ne, %free, %depth : i64
        %b = arith.cmpi ne, %infl, %c0 : i64
        %c = arith.cmpi ugt, %peak, %depth : i64
        %ab = arith.ori %a, %b : i1
        %abc = arith.ori %ab, %c : i1
        %x = arith.extui %abc : i1 to i64
        %e1 = arith.addi %e, %x : i64
        scf.yield %e1 : i64
      }
      %k4 = arith.cmpi eq, %qbad, %c0 : i64
      %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %true, %true, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      %v = func.call @verdict(%fb) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- read-ahead streams under concurrency --------------------------===//

  // Reader of one stream: a = {dev, first sector, chunks, seed, failures}:
  // sequential 32 KiB reads checked against the pattern written there.
  func.func private @ra_reader(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c32k = arith.constant 32768 : i64
    %di = llvm.load %a : !llvm.ptr -> i64
    %dev = llvm.inttoptr %di : i64 to !llvm.ptr
    %p1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %first = llvm.load %p1 : !llvm.ptr -> i64
    %k = llvm.load %p2 : !llvm.ptr -> i64
    %seed = llvm.load %p3 : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%c32k) : (i64) -> !llvm.ptr
    %bad = scf.for %i = %c0 to %k step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %so = arith.muli %i, %c64 : i64
      %s = arith.addi %first, %so : i64
      %got = llvm.call @blk_dev_rw(%dev, %c0, %s, %buf, %c32k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %lenok = arith.cmpi eq, %got, %c32k : i64
      %off = arith.muli %i, %c32k : i64
      %dok = func.call @pattern_ok(%buf, %c32k, %seed, %off) : (!llvm.ptr, i64, i64, i64) -> i1
      %good = arith.andi %lenok, %dok : i1
      %x = arith.select %good, %c0, %c1 : i64
      %b1 = arith.addi %b, %x : i64
      scf.yield %b1 : i64
    }
    llvm.store %bad, %p4 : i64, !llvm.ptr
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Writes stream i's pattern (k chunks of 32 KiB from firsts[i], seed
  // 500 + i): also invalidates read-ahead data there.  Failures.
  func.func private @ra_prep(%dev: !llvm.ptr, %firsts: !llvm.ptr, %p: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c500 = arith.constant 500 : i64
    %c32k = arith.constant 32768 : i64
    %bytes = arith.muli %k, %c32k : i64
    %w = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %bad = scf.for %i = %c0 to %p step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %fp = llvm.getelementptr %firsts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %first = llvm.load %fp : !llvm.ptr -> i64
      %seed = arith.addi %c500, %i : i64
      func.call @fill(%w, %bytes, %seed, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %c1w = arith.constant 1 : i64
      %x = llvm.call @blk_dev_rw(%dev, %c1w, %first, %w, %bytes) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %f = arith.cmpi ne, %x, %c0 : i64
      %fi = arith.extui %f : i1 to i64
      %b1 = arith.addi %b, %fi : i64
      scf.yield %b1 : i64
    }
    llvm.call @free(%w) : (!llvm.ptr) -> ()
    return %bad : i64
  }

  // Readers of streams [0, p): `tasks` 1 (one task reads them one after
  // another) or p (one task per stream, CPU i mod CPUs, all at once).
  // Failures; elapsed ns in *ns.
  func.func private @ra_run(%dev: !llvm.ptr, %firsts: !llvm.ptr, %p: i64, %k: i64, %par: i1, %ns: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c500 = arith.constant 500 : i64
    %args = llvm.alloca %c40 x i64 : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    %di = llvm.ptrtoint %dev : !llvm.ptr to i64
    %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %gc : !llvm.ptr -> i64
    scf.for %i = %c0 to %p step %c1 : i64 {
      %b = arith.muli %i, %c5 : i64
      %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %a3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %fp = llvm.getelementptr %firsts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %first = llvm.load %fp : !llvm.ptr -> i64
      %seed = arith.addi %c500, %i : i64
      llvm.store %di, %a : i64, !llvm.ptr
      llvm.store %first, %a1 : i64, !llvm.ptr
      llvm.store %k, %a2 : i64, !llvm.ptr
      llvm.store %seed, %a3 : i64, !llvm.ptr
    }
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.if %par {
      scf.for %i = %c0 to %p step %c1 : i64 {
        %b = arith.muli %i, %c5 : i64
        %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %cpu = arith.remui %i, %ncpu : i64
        %t = work.spawn @ra_reader(%a) io on %cpu
        %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
      }
      scf.for %i = %c0 to %p step %c1 : i64 {
        %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %r = work.join %t
      }
    } else {
      scf.for %i = %c0 to %p step %c1 : i64 {
        %b = arith.muli %i, %c5 : i64
        %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r = func.call @ra_reader(%a) : (!llvm.ptr) -> i64
      }
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    llvm.store %dt, %ns : i64, !llvm.ptr
    %f = scf.for %i = %c0 to %p step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = arith.muli %i, %c5 : i64
      %b4 = arith.addi %b, %c4 : i64
      %fp = llvm.getelementptr %args[%b4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %fp : !llvm.ptr -> i64
      %acc1 = arith.addi %acc, %x : i64
      scf.yield %acc1 : i64
    }
    return %f : i64
  }

  // Regions (1 MiB = 2^11 sectors) from 1 on whose hash picks each of the
  // 4 stream slots once, their first sectors into firsts[slot]; returns
  // the first sector past the regions examined.
  func.func private @ra_firsts(%firsts: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c62 = arith.constant 62 : i64
    %gold = arith.constant -7046029254386353131 : i64
    %sel:2 = scf.while (%reg = %c1, %seen = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ne, %seen, %c15 : i64
      scf.condition(%more) %reg, %seen : i64, i64
    } do {
    ^bb0(%rg: i64, %sn: i64):
      %h = arith.muli %rg, %gold : i64
      %slot = arith.shrui %h, %c62 : i64
      %bit = arith.shli %c1, %slot : i64
      %has = arith.andi %sn, %bit : i64
      %fresh = arith.cmpi eq, %has, %c0 : i64
      scf.if %fresh {
        %fp = llvm.getelementptr %firsts[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %sec = arith.shli %rg, %c11 : i64
        llvm.store %sec, %fp : i64, !llvm.ptr
      }
      %sn1 = arith.ori %sn, %bit : i64
      %rg1 = arith.addi %rg, %c1 : i64
      scf.yield %rg1, %sn1 : i64, i64
    }
    %top = arith.shli %sel#0, %c11 : i64
    return %top : i64
  }

  // Read-ahead streams under concurrency: 4 sequential streams in 1 MiB
  // regions that hash to different stream slots (one per slot), each
  // 32 x 32 KiB of a written pattern, read by one task one stream after
  // another and, after the pattern is written again (invalidating the
  // prefetched generations), by one task per stream at once: every byte
  // matches, the streams were served from read-ahead (hits and coalesced
  // reads grew), and both times are printed (the copies of a parallel run
  // happen on the readers' CPUs, outside the stream locks).
  func.func @test_blk_ra_parallel() -> i64 attributes {test.cases = "storage,storage-mq"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %true = arith.constant true
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %firsts = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %top = func.call @ra_firsts(%firsts) : (!llvm.ptr) -> i64
      %cap = llvm.call @blk_capacity(%dev) : (!llvm.ptr) -> i64
      %fits = arith.cmpi ule, %top, %cap : i64
      %res = scf.if %fits -> (i64) {
        %ns = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %w1 = func.call @ra_prep(%dev, %firsts, %c4, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %h0 = llvm.call @blk_stat(%dev, %c3) : (!llvm.ptr, i64) -> i64
        %j0 = llvm.call @blk_stat(%dev, %c6) : (!llvm.ptr, i64) -> i64
        %f1 = func.call @ra_run(%dev, %firsts, %c4, %c32, %false, %ns) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, !llvm.ptr) -> i64
        %t1 = llvm.load %ns : !llvm.ptr -> i64
        %w2 = func.call @ra_prep(%dev, %firsts, %c4, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %fp = func.call @ra_run(%dev, %firsts, %c4, %c32, %true, %ns) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, !llvm.ptr) -> i64
        %tp = llvm.load %ns : !llvm.ptr -> i64
        %h1 = llvm.call @blk_stat(%dev, %c3) : (!llvm.ptr, i64) -> i64
        %j1 = llvm.call @blk_stat(%dev, %c6) : (!llvm.ptr, i64) -> i64
        %hits = arith.subi %h1, %h0 : i64
        %joins = arith.subi %j1, %j0 : i64
        %served = arith.addi %hits, %joins : i64
        %k1 = arith.cmpi eq, %w1, %c0 : i64
        %k2 = arith.cmpi eq, %f1, %c0 : i64
        %k3 = arith.cmpi eq, %w2, %c0 : i64
        %k4 = arith.cmpi eq, %fp, %c0 : i64
        %k5 = arith.cmpi ugt, %served, %c32 : i64
        %fb = func.call @first_bad(%k1, %k2, %k3, %k4, %k5, %true, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
        %m1 = llvm.mlir.addressof @msg_ra1 : !llvm.ptr
        llvm.call @puts(%m1) : (!llvm.ptr) -> ()
        llvm.call @putu64(%t1) : (i64) -> ()
        %m2 = llvm.mlir.addressof @msg_ra2 : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        llvm.call @putu64(%tp) : (i64) -> ()
        %m3 = llvm.mlir.addressof @msg_ra3 : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        llvm.call @putu64(%served) : (i64) -> ()
        %m4 = llvm.mlir.addressof @msg_ra4 : !llvm.ptr
        llvm.call @puts(%m4) : (!llvm.ptr) -> ()
        %v = func.call @verdict(%fb) : (i64) -> i64
        scf.yield %v : i64
      } else {
        %why = llvm.mlir.addressof @msg_small : !llvm.ptr
        %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
        scf.yield %skipped : i64
      }
      scf.yield %res : i64
    }
    return %r : i64
  }

  // Writer of a = {dev, first sector, writes, seed, failures, ns}: n
  // writes of 4 KiB one after another from the first sector (a pattern of
  // its seed); its elapsed ns into a[5].
  func.func private @ra_writer(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c4k = arith.constant 4096 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %di = llvm.load %a : !llvm.ptr -> i64
    %dev = llvm.inttoptr %di : i64 to !llvm.ptr
    %p1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %p5 = llvm.getelementptr %a[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %first = llvm.load %p1 : !llvm.ptr -> i64
    %n = llvm.load %p2 : !llvm.ptr -> i64
    %seed = llvm.load %p3 : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%c4k) : (i64) -> !llvm.ptr
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %off = arith.muli %i, %c4k : i64
      func.call @fill(%buf, %c4k, %seed, %off) : (!llvm.ptr, i64, i64, i64) -> ()
      %so = arith.muli %i, %c8 : i64
      %s = arith.addi %first, %so : i64
      %w = llvm.call @blk_dev_rw(%dev, %c1, %s, %buf, %c4k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %f = arith.cmpi ne, %w, %c0 : i64
      %x = arith.extui %f : i1 to i64
      %b1 = arith.addi %b, %x : i64
      scf.yield %b1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.store %bad, %p4 : i64, !llvm.ptr
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    llvm.store %dt, %p5 : i64, !llvm.ptr
    return %c0 : i64
  }

  // Reads 32 KiB chunk i of stream 0 (first sector s0, seed seed) and
  // checks it.
  func.func private @ra_chunk_ok(%dev: !llvm.ptr, %s0: i64, %i: i64, %seed: i64, %buf: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %c32k = arith.constant 32768 : i64
    %so = arith.muli %i, %c64 : i64
    %s = arith.addi %s0, %so : i64
    %got = llvm.call @blk_dev_rw(%dev, %c0, %s, %buf, %c32k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %lenok = arith.cmpi eq, %got, %c32k : i64
    %off = arith.muli %i, %c32k : i64
    %dok = func.call @pattern_ok(%buf, %c32k, %seed, %off) : (!llvm.ptr, i64, i64, i64) -> i1
    %ok = arith.andi %lenok, %dok : i1
    return %ok : i1
  }

  // Writers next to read-ahead streams (io/blk.mlir ra_invalidate): two
  // writer tasks write 128 x 4 KiB each (one half each) into the disk's last MiB, outside
  // every stream's region and prefetch window, while one reader task per
  // stream reads the 4 streams of test_blk_ra_parallel (3 rounds, each
  // after the streams' pattern is written again): every byte read
  // matches and every write succeeds.  Then on stream 0: after 4
  // sequential chunk reads, a write elsewhere leaves its read-ahead in
  // place (chunk 4 is served from it: hits plus coalesced reads grow) and
  // a write into its window (chunk 6, new bytes) takes it out (chunk 5
  // reads the old bytes, chunk 6 the new ones).  Prints the best round's
  // writer and reader times.
  func.func @test_blk_ra_writers() -> i64 attributes {test.cases = "storage,storage-mq"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %c500 = arith.constant 500 : i64
    %c700 = arith.constant 700 : i64
    %c900 = arith.constant 900 : i64
    %c1000 = arith.constant 1000 : i64
    %c1024 = arith.constant 1024 : i64
    %c2048 = arith.constant 2048 : i64
    %c4k = arith.constant 4096 : i64
    %c32k = arith.constant 32768 : i64
    %max = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %dev = func.call @testdev() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %firsts = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %top = func.call @ra_firsts(%firsts) : (!llvm.ptr) -> i64
      %cap = llvm.call @blk_capacity(%dev) : (!llvm.ptr) -> i64
      %wbase = arith.subi %cap, %c2048 : i64
      %reach = arith.addi %top, %c2048 : i64
      %fits = arith.cmpi ule, %reach, %wbase : i64
      %res = scf.if %fits -> (i64) {
        %di = llvm.ptrtoint %dev : !llvm.ptr to i64
        %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
        %ncpu = llvm.load %gc : !llvm.ptr -> i64
        // 4 reader records of 5 words, 2 writer records of 6.
        %c32w = arith.constant 32 : i64
        %args = llvm.alloca %c32w x i64 : (i64) -> !llvm.ptr
        %wargs = llvm.getelementptr %args[20] : (!llvm.ptr) -> !llvm.ptr, i64
        %ts = llvm.alloca %c6 x !llvm.ptr : (i64) -> !llvm.ptr
        // (failures, best writers ns, best readers ns)
        %rounds:3 = scf.for %k = %c0 to %c3 step %c1 iter_args(%bad = %c0, %bw = %max, %br = %max) -> (i64, i64, i64) : i64 {
          %wp = func.call @ra_prep(%dev, %firsts, %c4, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %t0 = llvm.call @monotonic_ns() : () -> i64
          scf.for %i = %c0 to %c4 step %c1 : i64 {
            %b = arith.muli %i, %c5 : i64
            %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
            %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
            %a3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
            %fp = llvm.getelementptr %firsts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %first = llvm.load %fp : !llvm.ptr -> i64
            %seed = arith.addi %c500, %i : i64
            llvm.store %di, %a : i64, !llvm.ptr
            llvm.store %first, %a1 : i64, !llvm.ptr
            llvm.store %c32, %a2 : i64, !llvm.ptr
            llvm.store %seed, %a3 : i64, !llvm.ptr
            %cpu = arith.remui %i, %ncpu : i64
            %t = work.spawn @ra_reader(%a) io on %cpu
            %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
          }
          scf.for %i = %c0 to %c2 step %c1 : i64 {
            %b = arith.muli %i, %c6 : i64
            %a = llvm.getelementptr %wargs[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
            %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
            %a3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
            %half = arith.muli %i, %c1024 : i64
            %first = arith.addi %wbase, %half : i64
            %seed = arith.addi %c700, %i : i64
            llvm.store %di, %a : i64, !llvm.ptr
            llvm.store %first, %a1 : i64, !llvm.ptr
            llvm.store %c128, %a2 : i64, !llvm.ptr
            llvm.store %seed, %a3 : i64, !llvm.ptr
            %t = work.spawn @ra_writer(%a) io
            %j = arith.addi %i, %c4 : i64
            %tp = llvm.getelementptr %ts[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
          }
          scf.for %i = %c0 to %c4 step %c1 : i64 {
            %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
            %x = work.join %t
          }
          %t1 = llvm.call @monotonic_ns() : () -> i64
          %wmax = scf.for %i = %c0 to %c2 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
            %j = arith.addi %i, %c4 : i64
            %tp = llvm.getelementptr %ts[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
            %x = work.join %t
            %b = arith.muli %i, %c6 : i64
            %a = llvm.getelementptr %wargs[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %a5 = llvm.getelementptr %a[5] : (!llvm.ptr) -> !llvm.ptr, i64
            %ns = llvm.load %a5 : !llvm.ptr -> i64
            %m1 = arith.maxui %m, %ns : i64
            scf.yield %m1 : i64
          }
          // Failures of the prep, the readers and the writers.
          %fr = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %wp) -> (i64) : i64 {
            %b = arith.muli %i, %c5 : i64
            %b4 = arith.addi %b, %c4 : i64
            %fp = llvm.getelementptr %args[%b4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %x = llvm.load %fp : !llvm.ptr -> i64
            %acc1 = arith.addi %acc, %x : i64
            scf.yield %acc1 : i64
          }
          %fw = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %fr) -> (i64) : i64 {
            %b = arith.muli %i, %c6 : i64
            %b4 = arith.addi %b, %c4 : i64
            %fp = llvm.getelementptr %wargs[%b4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %x = llvm.load %fp : !llvm.ptr -> i64
            %acc1 = arith.addi %acc, %x : i64
            scf.yield %acc1 : i64
          }
          %bad1 = arith.addi %bad, %fw : i64
          %dr = arith.subi %t1, %t0 : i64
          %bw1 = arith.minui %bw, %wmax : i64
          %br1 = arith.minui %br, %dr : i64
          scf.yield %bad1, %bw1, %br1 : i64, i64, i64
        }
        // Stream 0: read-ahead kept across a write elsewhere, dropped by
        // a write into its window.
        %s0 = llvm.load %firsts : !llvm.ptr -> i64
        %buf = llvm.call @alloc(%c32k) : (i64) -> !llvm.ptr
        %seq = scf.for %i = %c0 to %c4 step %c1 iter_args(%ok = %true) -> (i1) : i64 {
          %g = func.call @ra_chunk_ok(%dev, %s0, %i, %c500, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
          %ok1 = arith.andi %ok, %g : i1
          scf.yield %ok1 : i1
        }
        %h0 = llvm.call @blk_stat(%dev, %c3) : (!llvm.ptr, i64) -> i64
        %j0 = llvm.call @blk_stat(%dev, %c6) : (!llvm.ptr, i64) -> i64
        %c1w = arith.constant 1 : i64
        func.call @fill(%buf, %c4k, %c700, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
        %we = llvm.call @blk_dev_rw(%dev, %c1w, %wbase, %buf, %c4k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %g4 = func.call @ra_chunk_ok(%dev, %s0, %c4, %c500, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
        %h1 = llvm.call @blk_stat(%dev, %c3) : (!llvm.ptr, i64) -> i64
        %j1 = llvm.call @blk_stat(%dev, %c6) : (!llvm.ptr, i64) -> i64
        %hj0 = arith.addi %h0, %j0 : i64
        %hj1 = arith.addi %h1, %j1 : i64
        %kept = arith.cmpi ugt, %hj1, %hj0 : i64
        %c6c = arith.constant 6 : i64
        %o6 = arith.muli %c6c, %c32k : i64
        func.call @fill(%buf, %c32k, %c900, %o6) : (!llvm.ptr, i64, i64, i64) -> ()
        %c64 = arith.constant 64 : i64
        %so6 = arith.muli %c6c, %c64 : i64
        %s6 = arith.addi %s0, %so6 : i64
        %we6 = llvm.call @blk_dev_rw(%dev, %c1w, %s6, %buf, %c32k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %g5 = func.call @ra_chunk_ok(%dev, %s0, %c5, %c500, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
        %g6 = func.call @ra_chunk_ok(%dev, %s0, %c6c, %c900, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i1
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %k1 = arith.cmpi eq, %rounds#0, %c0 : i64
        %wok = arith.cmpi eq, %we, %c0 : i64
        %we6ok = arith.cmpi eq, %we6, %c0 : i64
        %k3 = arith.andi %g4, %wok : i1
        %k6 = arith.andi %g6, %we6ok : i1
        %fb = func.call @first_bad(%k1, %seq, %k3, %kept, %g5, %k6, %true, %true) : (i1, i1, i1, i1, i1, i1, i1, i1) -> i64
        %m1 = llvm.mlir.addressof @msg_raw1 : !llvm.ptr
        llvm.call @puts(%m1) : (!llvm.ptr) -> ()
        %wus = arith.divui %rounds#1, %c1000 : i64
        llvm.call @putu64(%wus) : (i64) -> ()
        %m2 = llvm.mlir.addressof @msg_raw2 : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        %rus = arith.divui %rounds#2, %c1000 : i64
        llvm.call @putu64(%rus) : (i64) -> ()
        %m4 = llvm.mlir.addressof @msg_raw3 : !llvm.ptr
        llvm.call @puts(%m4) : (!llvm.ptr) -> ()
        %v = func.call @verdict(%fb) : (i64) -> i64
        scf.yield %v : i64
      } else {
        %why = llvm.mlir.addressof @msg_small : !llvm.ptr
        %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
        scf.yield %skipped : i64
      }
      scf.yield %res : i64
    }
    return %r : i64
  }
}
