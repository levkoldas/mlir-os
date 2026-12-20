// The shell's block device command (guest/apps/commands.txt) over the
// virtio-blk driver (io/blk.mlir).  `fn(stage context) -> status` over the
// shell's output API (apps/shell.mlir); bad arguments print the usage line
// @sh_usage_blk, a missing device fails with ENODEV, a failed request with
// its errno name.
//
//   blk                          every virtio-blk device: serial, capacity,
//                                block size, queues, timeout, negotiated
//                                features, geometry and topology, cache
//                                mode, secure-erase and zone limits,
//                                request counters and per queue its
//                                interrupt (CPU, vector, count), doorbells,
//                                blkqueue / blkfair state and free command
//                                slots
//   blk <dev>                    one device; <dev> is its index or serial
//   blk read <dev> <sector> [n]  n (1..8, default 1) 512-byte sectors as a
//                                hexdump -C style dump at device offsets
//   blk timeout <dev> [ms]       the command timeout (set when ms given)
//   blk affinity <dev> <q> <cpu> moves queue q's interrupt to cpu
//                                (vq_set_owner), as Linux smp_affinity
//   blk discard <dev> <sector> <n>
//   blk zero <dev> <sector> <n>
//   blk erase <dev> <sector> <n> DISCARD / WRITE_ZEROES / SECURE_ERASE of n
//                                512-byte sectors (util-linux blkdiscard,
//                                blkdiscard -z, blkdiscard -s);
//                                EOPNOTSUPP without the feature
//   blk cache <dev> [writeback|writethrough]
//                                the cache mode (set with CONFIG_WCE), as
//                                Linux /sys/block/<dev>/queue/write_cache
//   blk life <dev>               GET_LIFETIME: pre_eol_info and the two
//                                lifetime estimates (eMMC/UFS encoding)
//   blk zones <dev> [sector [n]] ZONE_REPORT of n zones (default 16, at
//                                most 64) from the one holding sector
//                                (util-linux blkzone report): start,
//                                capacity, write pointer, type, condition
//   blk zone <dev> open|close|finish|reset <sector>
//   blk zone <dev> reset-all     zone management (blkzone open/close/
//                                finish/reset)
//   blk append <dev> <sector> <text>
//                                ZONE_APPEND of the text (NUL-padded to
//                                whole sectors) to the zone starting at
//                                sector; prints where the device wrote it
// Listings are O(devices x queues); zones O(n).
module {
  llvm.mlir.global external constant @sh_usage_blk() : !llvm.array<0 x i8>
  llvm.mlir.global external @cpu_count() : i64

  llvm.mlir.global internal constant @s_blk("blk\00")
  llvm.mlir.global internal constant @s_dash("-\00")
  llvm.mlir.global internal constant @s_discard("discard\00")
  llvm.mlir.global internal constant @s_zero("zero\00")
  llvm.mlir.global internal constant @s_erase("erase\00")
  // Subcommands and their argument counts (inclusive bounds, argv[0] is
  // "blk").
  llvm.mlir.global internal constant @w_blk("read\00timeout\00affinity\00discard\00zero\00erase\00cache\00life\00zones\00zone\00append\00\00")
  llvm.mlir.global internal constant @a_blk(dense<[4, 5, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 3, 4, 3, 3, 3, 5, 4, 5, 5, 255]> : tensor<22xi64>) : !llvm.array<22 x i64>
  llvm.mlir.global internal constant @w_cache("writethrough\00writeback\00\00")
  llvm.mlir.global internal constant @w_zone("open\00close\00finish\00reset\00reset-all\00\00")
  llvm.mlir.global internal constant @zone_ops(dense<[18, 20, 22, 24, 26]> : tensor<5xi64>) : !llvm.array<5 x i64>

  llvm.mlir.global internal constant @b_sectors(" sectors, block \00")
  llvm.mlir.global internal constant @b_queues(" B, queues \00")
  llvm.mlir.global internal constant @b_timeout(", timeout \00")
  llvm.mlir.global internal constant @b_ms(" ms\0A\00")
  llvm.mlir.global internal constant @b_features("  features:\00")
  llvm.mlir.global internal constant @b_geometry("  geometry \00")
  llvm.mlir.global internal constant @b_pbs(" chs, physical block \00")
  llvm.mlir.global internal constant @b_align(" B, alignment \00")
  llvm.mlir.global internal constant @b_iomin(" B, io min \00")
  llvm.mlir.global internal constant @b_ioopt(" B opt \00")
  llvm.mlir.global internal constant @b_bnl(" B\0A\00")
  llvm.mlir.global internal constant @b_cache("  cache \00")
  llvm.mlir.global internal constant @b_wback("writeback\00")
  llvm.mlir.global internal constant @b_wthru("writethrough\00")
  llvm.mlir.global internal constant @b_secure(", secure erase \00")
  llvm.mlir.global internal constant @b_sx(" sectors x \00")
  llvm.mlir.global internal constant @b_salign(", alignment \00")
  llvm.mlir.global internal constant @b_zhm("  zoned host-managed, \00")
  llvm.mlir.global internal constant @b_zha("  zoned host-aware (as a regular disk)\0A\00")
  llvm.mlir.global internal constant @b_zof(" zones of \00")
  llvm.mlir.global internal constant @b_zopen(" sectors, open \00")
  llvm.mlir.global internal constant @b_zactive(", active \00")
  llvm.mlir.global internal constant @b_zappend(", append \00")
  llvm.mlir.global internal constant @b_secnl(" sectors\0A\00")
  llvm.mlir.global internal constant @b_requests("  requests \00")
  llvm.mlir.global internal constant @b_commands(" commands \00")
  llvm.mlir.global internal constant @b_split(" split \00")
  llvm.mlir.global internal constant @b_failed(" failed \00")
  llvm.mlir.global internal constant @b_timeouts(" timeouts \00")
  llvm.mlir.global internal constant @b_rahits(" readahead hits \00")
  llvm.mlir.global internal constant @b_prefetch(" prefetches \00")
  llvm.mlir.global internal constant @b_coalesced(" coalesced \00")
  llvm.mlir.global internal constant @b_merged(" merged \00")
  llvm.mlir.global internal constant @b_plugs(" plug timeouts \00")
  llvm.mlir.global internal constant @b_zwaits(" zone waits \00")
  llvm.mlir.global internal constant @b_fskips(" flushes skipped \00")
  llvm.mlir.global internal constant @b_queue("  queue \00")
  llvm.mlir.global internal constant @b_cpu(": cpu \00")
  llvm.mlir.global internal constant @b_vector(" vector \00")
  llvm.mlir.global internal constant @b_irqs(" irqs \00")
  llvm.mlir.global internal constant @b_doorbells(" doorbells \00")
  llvm.mlir.global internal constant @b_completed(" completed \00")
  llvm.mlir.global internal constant @b_inflight(" inflight \00")
  llvm.mlir.global internal constant @b_peak(" peak \00")
  llvm.mlir.global internal constant @b_depth(" depth \00")
  llvm.mlir.global internal constant @b_free(" free \00")
  llvm.mlir.global internal constant @b_backlog(" backlog \00")
  llvm.mlir.global internal constant @b_settimeout(": timeout \00")
  llvm.mlir.global internal constant @b_setcache(": cache \00")
  llvm.mlir.global internal constant @b_moved(": queue \00")
  llvm.mlir.global internal constant @b_tocpu(" -> cpu \00")
  llvm.mlir.global internal constant @b_readfail("blk read\00")
  llvm.mlir.global internal constant @b_afffail("blk affinity\00")
  llvm.mlir.global internal constant @b_cachefail("blk cache\00")
  llvm.mlir.global internal constant @b_lifefail("blk life\00")
  llvm.mlir.global internal constant @b_zonesfail("blk zones\00")
  llvm.mlir.global internal constant @b_zonefail("blk zone\00")
  llvm.mlir.global internal constant @b_appendfail("blk append\00")
  llvm.mlir.global internal constant @b_discarded(": discarded \00")
  llvm.mlir.global internal constant @b_zeroed(": zeroed \00")
  llvm.mlir.global internal constant @b_erased(": erased \00")
  llvm.mlir.global internal constant @b_at(" sectors at \00")
  llvm.mlir.global internal constant @b_preeol(": pre_eol_info \00")
  llvm.mlir.global internal constant @b_typa(" typ_a \00")
  llvm.mlir.global internal constant @b_typb(" typ_b \00")
  llvm.mlir.global internal constant @b_zcap(" cap \00")
  llvm.mlir.global internal constant @b_zwp(" wp \00")
  llvm.mlir.global internal constant @b_appended(": appended \00")
  // Negotiated feature bits worth naming (virtio 1.3 §5.2.3, §6) and their
  // names in 16-byte slots.
  llvm.mlir.global internal constant @blk_fbits(dense<[1, 2, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 33, 34]> : tensor<18xi64>) : !llvm.array<18 x i64>
  llvm.mlir.global internal constant @blk_fnames("size_max\00\00\00\00\00\00\00\00seg_max\00\00\00\00\00\00\00\00\00geometry\00\00\00\00\00\00\00\00ro\00\00\00\00\00\00\00\00\00\00\00\00\00\00blk_size\00\00\00\00\00\00\00\00flush\00\00\00\00\00\00\00\00\00\00\00topology\00\00\00\00\00\00\00\00config_wce\00\00\00\00\00\00mq\00\00\00\00\00\00\00\00\00\00\00\00\00\00discard\00\00\00\00\00\00\00\00\00write_zeroes\00\00\00\00lifetime\00\00\00\00\00\00\00\00secure_erase\00\00\00\00zoned\00\00\00\00\00\00\00\00\00\00\00indirect_desc\00\00\00event_idx\00\00\00\00\00\00\00access_platform\00ring_packed\00\00\00\00\00")
  // Zone types (1..3) and conditions (codes 0..15) in 12-byte slots.
  llvm.mlir.global internal constant @zt_names("?\00\00\00\00\00\00\00\00\00\00\00conv\00\00\00\00\00\00\00\00seq-req\00\00\00\00\00seq-pref\00\00\00\00")
  llvm.mlir.global internal constant @zs_names("not-wp\00\00\00\00\00\00empty\00\00\00\00\00\00\00imp-open\00\00\00\00exp-open\00\00\00\00closed\00\00\00\00\00\00?\00\00\00\00\00\00\00\00\00\00\00?\00\00\00\00\00\00\00\00\00\00\00?\00\00\00\00\00\00\00\00\00\00\00?\00\00\00\00\00\00\00\00\00\00\00?\00\00\00\00\00\00\00\00\00\00\00?\00\00\00\00\00\00\00\00\00\00\00?\00\00\00\00\00\00\00\00\00\00\00?\00\00\00\00\00\00\00\00\00\00\00read-only\00\00\00full\00\00\00\00\00\00\00\00offline\00\00\00\00\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @blk_count() -> i64
  llvm.func @blk_at(i64) -> !llvm.ptr
  llvm.func @blk_find(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_serial(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_capacity(!llvm.ptr) -> i64
  llvm.func @blk_block_size(!llvm.ptr) -> i64
  llvm.func @blk_queue_count(!llvm.ptr) -> i64
  llvm.func @blk_features(!llvm.ptr) -> i64
  llvm.func @blk_attr(!llvm.ptr, i64) -> i64
  llvm.func @blk_timeout(!llvm.ptr) -> i64
  llvm.func @blk_set_timeout(!llvm.ptr, i64)
  llvm.func @blk_stat(!llvm.ptr, i64) -> i64
  llvm.func @blk_queue_stat(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_vq(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @blk_dev_discard(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_dev_write_zeroes(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_dev_secure_erase(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_set_write_cache(!llvm.ptr, i64) -> i64
  llvm.func @blk_lifetime(!llvm.ptr) -> i64
  llvm.func @blk_zone_report(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @blk_zone_mgmt(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_zone_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  llvm.func @vq_set_owner(!llvm.ptr, i64) -> i64

  //===-- output helpers ----------------------------------------------------===//

  llvm.func @sh_puthexpad(!llvm.ptr, i64, i64) -> i64
  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @sh_arg_word(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @sh_word_nth(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @sh_arg_shape(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  func.func private @chr(%ctx: !llvm.ptr, %c: i8) {
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @num(%ctx: !llvm.ptr, %v: i64) {
    %r = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  // label then value
  func.func private @field(%ctx: !llvm.ptr, %label: !llvm.ptr, %v: i64) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
    return
  }
  //===-- blk ---------------------------------------------------------------===//

  func.func private @blk_usage(%ctx: !llvm.ptr) -> i64 {
    %u = llvm.mlir.addressof @sh_usage_blk : !llvm.ptr
    %r = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // Device named by argument i (index or serial): (device | null, index).
  func.func private @blk_arg(%ctx: !llvm.ptr, %i: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %v, %e = func.call @sh_arg_u64(%ctx, %i) : (!llvm.ptr, i64) -> (i64, i64)
    %isnum = arith.cmpi eq, %e, %c0 : i64
    %d, %idx = scf.if %isnum -> (!llvm.ptr, i64) {
      %x = llvm.call @blk_at(%v) : (i64) -> !llvm.ptr
      scf.yield %x, %v : !llvm.ptr, i64
    } else {
      %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.call @blk_find(%a) : (!llvm.ptr) -> !llvm.ptr
      %n = llvm.call @blk_count() : () -> i64
      %k = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %y = llvm.call @blk_at(%j) : (i64) -> !llvm.ptr
        %same = llvm.icmp "eq" %y, %x : !llvm.ptr
        %z = arith.select %same, %j, %acc : i64
        scf.yield %z : i64
      }
      scf.yield %x, %k : !llvm.ptr, i64
    }
    return %d, %idx : !llvm.ptr, i64
  }

  // The device's serial, or blk<index> when it has none.
  func.func private @blk_label(%ctx: !llvm.ptr, %dev: !llvm.ptr, %idx: i64) {
    %z8 = arith.constant 0 : i8
    %s = llvm.call @blk_serial(%dev) : (!llvm.ptr) -> !llvm.ptr
    %b = llvm.load %s : !llvm.ptr -> i8
    %has = arith.cmpi ne, %b, %z8 : i8
    scf.if %has {
      func.call @str(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %bl = llvm.mlir.addressof @s_blk : !llvm.ptr
      func.call @field(%ctx, %bl, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @blk_show(%ctx: !llvm.ptr, %dev: !llvm.ptr, %idx: i64) {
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
    %c16 = arith.constant 16 : i64
    %million = arith.constant 1000000 : i64
    %sp = arith.constant 32 : i8
    %slash = arith.constant 47 : i8
    %z8 = arith.constant 0 : i8
    %bl = llvm.mlir.addressof @s_blk : !llvm.ptr
    func.call @field(%ctx, %bl, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
    %s = llvm.call @blk_serial(%dev) : (!llvm.ptr) -> !llvm.ptr
    %b0 = llvm.load %s : !llvm.ptr -> i8
    %has = arith.cmpi ne, %b0, %z8 : i8
    %dash = llvm.mlir.addressof @s_dash : !llvm.ptr
    %ser = arith.select %has, %s, %dash : !llvm.ptr
    func.call @str(%ctx, %ser) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
    %cap = llvm.call @blk_capacity(%dev) : (!llvm.ptr) -> i64
    func.call @num(%ctx, %cap) : (!llvm.ptr, i64) -> ()
    %bs = llvm.call @blk_block_size(%dev) : (!llvm.ptr) -> i64
    %l1 = llvm.mlir.addressof @b_sectors : !llvm.ptr
    func.call @field(%ctx, %l1, %bs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %nq = llvm.call @blk_queue_count(%dev) : (!llvm.ptr) -> i64
    %l2 = llvm.mlir.addressof @b_queues : !llvm.ptr
    func.call @field(%ctx, %l2, %nq) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tns = llvm.call @blk_timeout(%dev) : (!llvm.ptr) -> i64
    %tms = arith.divui %tns, %million : i64
    %l3 = llvm.mlir.addressof @b_timeout : !llvm.ptr
    func.call @field(%ctx, %l3, %tms) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %l4 = llvm.mlir.addressof @b_ms : !llvm.ptr
    func.call @str(%ctx, %l4) : (!llvm.ptr, !llvm.ptr) -> ()
    // Features.
    %l5 = llvm.mlir.addressof @b_features : !llvm.ptr
    func.call @str(%ctx, %l5) : (!llvm.ptr, !llvm.ptr) -> ()
    %f = llvm.call @blk_features(%dev) : (!llvm.ptr) -> i64
    %fb = llvm.mlir.addressof @blk_fbits : !llvm.ptr
    %fn = llvm.mlir.addressof @blk_fnames : !llvm.ptr
    %c18 = arith.constant 18 : i64
    scf.for %i = %c0 to %c18 step %c1 : i64 {
      %bp = llvm.getelementptr %fb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bit = llvm.load %bp : !llvm.ptr -> i64
      %m = arith.shli %c1, %bit : i64
      %on0 = arith.andi %f, %m : i64
      %on = arith.cmpi ne, %on0, %c0 : i64
      scf.if %on {
        %o = arith.muli %i, %c16 : i64
        %np = llvm.getelementptr %fn[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        func.call @str(%ctx, %np) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    func.call @blk_show_limits(%ctx, %dev) : (!llvm.ptr, !llvm.ptr) -> ()
    // Request counters.
    %s0 = llvm.call @blk_stat(%dev, %c0) : (!llvm.ptr, i64) -> i64
    %s1 = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
    %s2 = llvm.call @blk_stat(%dev, %c2) : (!llvm.ptr, i64) -> i64
    %s3 = llvm.call @blk_stat(%dev, %c3) : (!llvm.ptr, i64) -> i64
    %s4 = llvm.call @blk_stat(%dev, %c4) : (!llvm.ptr, i64) -> i64
    %s5 = llvm.call @blk_stat(%dev, %c5) : (!llvm.ptr, i64) -> i64
    %s6 = llvm.call @blk_stat(%dev, %c6) : (!llvm.ptr, i64) -> i64
    %s7 = llvm.call @blk_stat(%dev, %c7) : (!llvm.ptr, i64) -> i64
    %r0 = llvm.mlir.addressof @b_requests : !llvm.ptr
    func.call @field(%ctx, %r0, %s0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r1 = llvm.mlir.addressof @b_commands : !llvm.ptr
    func.call @field(%ctx, %r1, %s1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r2 = llvm.mlir.addressof @b_split : !llvm.ptr
    func.call @field(%ctx, %r2, %s2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r7 = llvm.mlir.addressof @b_failed : !llvm.ptr
    func.call @field(%ctx, %r7, %s7) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r5 = llvm.mlir.addressof @b_timeouts : !llvm.ptr
    func.call @field(%ctx, %r5, %s5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r3 = llvm.mlir.addressof @b_rahits : !llvm.ptr
    func.call @field(%ctx, %r3, %s3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r4 = llvm.mlir.addressof @b_prefetch : !llvm.ptr
    func.call @field(%ctx, %r4, %s4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r6 = llvm.mlir.addressof @b_coalesced : !llvm.ptr
    func.call @field(%ctx, %r6, %s6) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %c11 = arith.constant 11 : i64
    %s8 = llvm.call @blk_stat(%dev, %c8) : (!llvm.ptr, i64) -> i64
    %s9 = llvm.call @blk_stat(%dev, %c9) : (!llvm.ptr, i64) -> i64
    %s10 = llvm.call @blk_stat(%dev, %c10) : (!llvm.ptr, i64) -> i64
    %s11 = llvm.call @blk_stat(%dev, %c11) : (!llvm.ptr, i64) -> i64
    %r8 = llvm.mlir.addressof @b_merged : !llvm.ptr
    func.call @field(%ctx, %r8, %s8) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r9 = llvm.mlir.addressof @b_plugs : !llvm.ptr
    func.call @field(%ctx, %r9, %s9) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r10 = llvm.mlir.addressof @b_zwaits : !llvm.ptr
    func.call @field(%ctx, %r10, %s10) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r11 = llvm.mlir.addressof @b_fskips : !llvm.ptr
    func.call @field(%ctx, %r11, %s11) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // Queues.
    scf.for %q = %c0 to %nq step %c1 : i64 {
      %vq = llvm.call @blk_vq(%dev, %q) : (!llvm.ptr, i64) -> !llvm.ptr
      %lq = llvm.mlir.addressof @b_queue : !llvm.ptr
      func.call @field(%ctx, %lq, %q) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %cpu = llvm.call @vq_stat(%vq, %c9) : (!llvm.ptr, i64) -> i64
      %lc = llvm.mlir.addressof @b_cpu : !llvm.ptr
      func.call @field(%ctx, %lc, %cpu) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %vec = llvm.call @vq_stat(%vq, %c10) : (!llvm.ptr, i64) -> i64
      %lv = llvm.mlir.addressof @b_vector : !llvm.ptr
      func.call @field(%ctx, %lv, %vec) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %irqs = llvm.call @vq_stat(%vq, %c1) : (!llvm.ptr, i64) -> i64
      %li = llvm.mlir.addressof @b_irqs : !llvm.ptr
      func.call @field(%ctx, %li, %irqs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %db = llvm.call @vq_stat(%vq, %c0) : (!llvm.ptr, i64) -> i64
      %ld = llvm.mlir.addressof @b_doorbells : !llvm.ptr
      func.call @field(%ctx, %ld, %db) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %done = llvm.call @blk_queue_stat(%dev, %q, %c0) : (!llvm.ptr, i64, i64) -> i64
      %lk = llvm.mlir.addressof @b_completed : !llvm.ptr
      func.call @field(%ctx, %lk, %done) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %infl = llvm.call @blk_queue_stat(%dev, %q, %c3) : (!llvm.ptr, i64, i64) -> i64
      %lf = llvm.mlir.addressof @b_inflight : !llvm.ptr
      func.call @field(%ctx, %lf, %infl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %peak = llvm.call @blk_queue_stat(%dev, %q, %c1) : (!llvm.ptr, i64, i64) -> i64
      %lp = llvm.mlir.addressof @b_peak : !llvm.ptr
      func.call @field(%ctx, %lp, %peak) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %depth = llvm.call @blk_queue_stat(%dev, %q, %c2) : (!llvm.ptr, i64, i64) -> i64
      %lde = llvm.mlir.addressof @b_depth : !llvm.ptr
      func.call @field(%ctx, %lde, %depth) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %free = llvm.call @blk_queue_stat(%dev, %q, %c9) : (!llvm.ptr, i64, i64) -> i64
      %lfr = llvm.mlir.addressof @b_free : !llvm.ptr
      func.call @field(%ctx, %lfr, %free) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      // Backlog per blkfair class: read/write/bulk/readahead.
      %lb = llvm.mlir.addressof @b_backlog : !llvm.ptr
      func.call @str(%ctx, %lb) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.for %cl = %c0 to %c4 step %c1 : i64 {
        %later = arith.cmpi ugt, %cl, %c0 : i64
        scf.if %later {
          func.call @chr(%ctx, %slash) : (!llvm.ptr, i8) -> ()
        }
        %k = arith.addi %cl, %c5 : i64
        %v = llvm.call @blk_queue_stat(%dev, %q, %k) : (!llvm.ptr, i64, i64) -> i64
        func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return
  }

  // Classic hexdump -C lines of buf[0, n), offsets from `base`.
  func.func private @hexdump(%ctx: !llvm.ptr, %buf: !llvm.ptr, %n: i64, %base: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %sp = arith.constant 32 : i8
    %bar = arith.constant 124 : i8
    %dot = arith.constant 46 : i8
    %lo = arith.constant 32 : i8
    %hi = arith.constant 126 : i8
    scf.for %off = %c0 to %n step %c16 : i64 {
      %a = arith.addi %base, %off : i64
      %hexpad1 = llvm.call @sh_puthexpad(%ctx, %a, %c8) : (!llvm.ptr, i64, i64) -> i64
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      %left = arith.subi %n, %off : i64
      %m = arith.minui %left, %c16 : i64
      scf.for %j = %c0 to %c16 step %c1 : i64 {
        %in = arith.cmpi ult, %j, %m : i64
        scf.if %in {
          %i = arith.addi %off, %j : i64
          %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %p : !llvm.ptr -> i8
          %bw = arith.extui %b : i8 to i64
          %hexpad2 = llvm.call @sh_puthexpad(%ctx, %bw, %c2) : (!llvm.ptr, i64, i64) -> i64
        } else {
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        }
        func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        %half = arith.cmpi eq, %j, %c7 : i64
        scf.if %half {
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        }
      }
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      func.call @chr(%ctx, %bar) : (!llvm.ptr, i8) -> ()
      scf.for %j = %c0 to %m step %c1 : i64 {
        %i = arith.addi %off, %j : i64
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %ge = arith.cmpi uge, %b, %lo : i8
        %le = arith.cmpi ule, %b, %hi : i8
        %pr = arith.andi %ge, %le : i1
        %c = arith.select %pr, %b, %dot : i8
        func.call @chr(%ctx, %c) : (!llvm.ptr, i8) -> ()
      }
      func.call @chr(%ctx, %bar) : (!llvm.ptr, i8) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return
  }

  // blk read <dev> <sector> [n]
  func.func private @blk_read_cmd(%ctx: !llvm.ptr, %dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sec, %e1 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %given = arith.cmpi eq, %argc, %c5 : i64
    %cnt, %e2 = scf.if %given -> (i64, i64) {
      %v, %e = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %v, %e : i64, i64
    } else {
      scf.yield %c1, %c0 : i64, i64
    }
    %bad1 = arith.cmpi ne, %e1, %c0 : i64
    %bad2 = arith.cmpi ne, %e2, %c0 : i64
    %zero = arith.cmpi eq, %cnt, %c0 : i64
    %big = arith.cmpi ugt, %cnt, %c8 : i64
    %b12 = arith.ori %bad1, %bad2 : i1
    %bz = arith.ori %zero, %big : i1
    %bad = arith.ori %b12, %bz : i1
    %name = llvm.mlir.addressof @b_readfail : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %name, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %len = arith.shli %cnt, %c9 : i64
      %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
      %got_z = llvm.mlir.zero : !llvm.ptr
      %got_oom = llvm.icmp "eq" %buf, %got_z : !llvm.ptr
      %got = scf.if %got_oom -> (i64) {
        %got_e = arith.constant -12 : i64
        scf.yield %got_e : i64
      } else {
        %got_v = llvm.call @blk_dev_rw(%dev, %c0, %sec, %buf, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %got_v : i64
      }
      %failed = arith.cmpi slt, %got, %c0 : i64
      %rr = scf.if %failed -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %name, %got) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %base = arith.shli %sec, %c9 : i64
        func.call @hexdump(%ctx, %buf, %got, %base) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        scf.yield %c0 : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // blk timeout <dev> [ms]
  func.func private @blk_timeout_cmd(%ctx: !llvm.ptr, %dev: !llvm.ptr, %idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %million = arith.constant 1000000 : i64
    // ms * 10^6 must fit in 63 bits.
    %maxms = arith.constant 9223372036854 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %set = arith.cmpi eq, %argc, %c4 : i64
    %err = scf.if %set -> (i64) {
      %ms, %e = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
      %pe = arith.cmpi ne, %e, %c0 : i64
      %z = arith.cmpi eq, %ms, %c0 : i64
      %big = arith.cmpi ugt, %ms, %maxms : i64
      %b0 = arith.ori %pe, %z : i1
      %bad = arith.ori %b0, %big : i1
      scf.if %bad {
      } else {
        %ns = arith.muli %ms, %million : i64
        llvm.call @blk_set_timeout(%dev, %ns) : (!llvm.ptr, i64) -> ()
      }
      %x = arith.select %bad, %einval, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %failed = arith.cmpi ne, %err, %c0 : i64
    %r = scf.if %failed -> (i64) {
      %name = llvm.mlir.addressof @s_blk : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      func.call @blk_label(%ctx, %dev, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %tns = llvm.call @blk_timeout(%dev) : (!llvm.ptr) -> i64
      %tms = arith.divui %tns, %million : i64
      %l = llvm.mlir.addressof @b_settimeout : !llvm.ptr
      func.call @field(%ctx, %l, %tms) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l2 = llvm.mlir.addressof @b_ms : !llvm.ptr
      func.call @str(%ctx, %l2) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // blk affinity <dev> <queue> <cpu>
  func.func private @blk_affinity_cmd(%ctx: !llvm.ptr, %dev: !llvm.ptr, %idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %q, %e1 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %cpu, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
    %nq = llvm.call @blk_queue_count(%dev) : (!llvm.ptr) -> i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %p1 = arith.cmpi ne, %e1, %c0 : i64
    %p2 = arith.cmpi ne, %e2, %c0 : i64
    %r1 = arith.cmpi uge, %q, %nq : i64
    %r2 = arith.cmpi uge, %cpu, %ncpu : i64
    %b1 = arith.ori %p1, %p2 : i1
    %b2 = arith.ori %r1, %r2 : i1
    %bad = arith.ori %b1, %b2 : i1
    %err = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %vq = llvm.call @blk_vq(%dev, %q) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.call @vq_set_owner(%vq, %cpu) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    %failed = arith.cmpi ne, %err, %c0 : i64
    %r = scf.if %failed -> (i64) {
      %name = llvm.mlir.addressof @b_afffail : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      func.call @blk_label(%ctx, %dev, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l1 = llvm.mlir.addressof @b_moved : !llvm.ptr
      func.call @field(%ctx, %l1, %q) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l2 = llvm.mlir.addressof @b_tocpu : !llvm.ptr
      func.call @field(%ctx, %l2, %cpu) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // blk discard|zero|erase <dev> <sector> <n>; mode 0 discard, 1 zero,
  // 2 secure erase.
  func.func private @blk_range_cmd(%ctx: !llvm.ptr, %dev: !llvm.ptr, %idx: i64, %mode: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %sec, %e1 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %n, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
    %p1 = arith.cmpi ne, %e1, %c0 : i64
    %p2 = arith.cmpi ne, %e2, %c0 : i64
    %nz = arith.cmpi eq, %n, %c0 : i64
    %b0 = arith.ori %p1, %p2 : i1
    %bad = arith.ori %b0, %nz : i1
    %iszero = arith.cmpi eq, %mode, %c1 : i64
    %isdisc = arith.cmpi eq, %mode, %c0 : i64
    %err = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = scf.if %isdisc -> (i64) {
        %y = llvm.call @blk_dev_discard(%dev, %sec, %n) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        %x2 = scf.if %iszero -> (i64) {
          %y = llvm.call @blk_dev_write_zeroes(%dev, %sec, %n) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          %y = llvm.call @blk_dev_secure_erase(%dev, %sec, %n) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %y : i64
        }
        scf.yield %x2 : i64
      }
      scf.yield %x : i64
    }
    %failed = arith.cmpi ne, %err, %c0 : i64
    %r = scf.if %failed -> (i64) {
      %sd = llvm.mlir.addressof @s_discard : !llvm.ptr
      %sz = llvm.mlir.addressof @s_zero : !llvm.ptr
      %se = llvm.mlir.addressof @s_erase : !llvm.ptr
      %n0 = arith.select %iszero, %sz, %se : !llvm.ptr
      %name = arith.select %isdisc, %sd, %n0 : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      func.call @blk_label(%ctx, %dev, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %ld = llvm.mlir.addressof @b_discarded : !llvm.ptr
      %lz = llvm.mlir.addressof @b_zeroed : !llvm.ptr
      %le = llvm.mlir.addressof @b_erased : !llvm.ptr
      %l0 = arith.select %iszero, %lz, %le : !llvm.ptr
      %l = arith.select %isdisc, %ld, %l0 : !llvm.ptr
      func.call @field(%ctx, %l, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %la = llvm.mlir.addressof @b_at : !llvm.ptr
      func.call @field(%ctx, %la, %sec) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Geometry, topology, cache mode, secure-erase and zone limits.
  func.func private @blk_show_limits(%ctx: !llvm.ptr, %dev: !llvm.ptr) {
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
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %slash = arith.constant 47 : i8
    %cyl = llvm.call @blk_attr(%dev, %c0) : (!llvm.ptr, i64) -> i64
    %hd = llvm.call @blk_attr(%dev, %c1) : (!llvm.ptr, i64) -> i64
    %sc = llvm.call @blk_attr(%dev, %c2) : (!llvm.ptr, i64) -> i64
    %pbs = llvm.call @blk_attr(%dev, %c3) : (!llvm.ptr, i64) -> i64
    %ao = llvm.call @blk_attr(%dev, %c4) : (!llvm.ptr, i64) -> i64
    %mio = llvm.call @blk_attr(%dev, %c5) : (!llvm.ptr, i64) -> i64
    %oio = llvm.call @blk_attr(%dev, %c6) : (!llvm.ptr, i64) -> i64
    %lg = llvm.mlir.addressof @b_geometry : !llvm.ptr
    func.call @field(%ctx, %lg, %cyl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @chr(%ctx, %slash) : (!llvm.ptr, i8) -> ()
    func.call @num(%ctx, %hd) : (!llvm.ptr, i64) -> ()
    func.call @chr(%ctx, %slash) : (!llvm.ptr, i8) -> ()
    func.call @num(%ctx, %sc) : (!llvm.ptr, i64) -> ()
    %lp = llvm.mlir.addressof @b_pbs : !llvm.ptr
    func.call @field(%ctx, %lp, %pbs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %la = llvm.mlir.addressof @b_align : !llvm.ptr
    func.call @field(%ctx, %la, %ao) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lmi = llvm.mlir.addressof @b_iomin : !llvm.ptr
    func.call @field(%ctx, %lmi, %mio) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lop = llvm.mlir.addressof @b_ioopt : !llvm.ptr
    func.call @field(%ctx, %lop, %oio) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lbn = llvm.mlir.addressof @b_bnl : !llvm.ptr
    func.call @str(%ctx, %lbn) : (!llvm.ptr, !llvm.ptr) -> ()
    // Cache mode and secure erase.
    %wb = llvm.call @blk_attr(%dev, %c7) : (!llvm.ptr, i64) -> i64
    %lc = llvm.mlir.addressof @b_cache : !llvm.ptr
    func.call @str(%ctx, %lc) : (!llvm.ptr, !llvm.ptr) -> ()
    %on = arith.cmpi ne, %wb, %c0 : i64
    %lwb = llvm.mlir.addressof @b_wback : !llvm.ptr
    %lwt = llvm.mlir.addressof @b_wthru : !llvm.ptr
    %lm = arith.select %on, %lwb, %lwt : !llvm.ptr
    func.call @str(%ctx, %lm) : (!llvm.ptr, !llvm.ptr) -> ()
    %sem = llvm.call @blk_attr(%dev, %c8) : (!llvm.ptr, i64) -> i64
    %hasse = arith.cmpi ne, %sem, %c0 : i64
    scf.if %hasse {
      %ses = llvm.call @blk_attr(%dev, %c9) : (!llvm.ptr, i64) -> i64
      %sea = llvm.call @blk_attr(%dev, %c10) : (!llvm.ptr, i64) -> i64
      %l1 = llvm.mlir.addressof @b_secure : !llvm.ptr
      func.call @field(%ctx, %l1, %sem) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l2 = llvm.mlir.addressof @b_sx : !llvm.ptr
      func.call @field(%ctx, %l2, %ses) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l3 = llvm.mlir.addressof @b_salign : !llvm.ptr
      func.call @field(%ctx, %l3, %sea) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // Zones.
    %model = llvm.call @blk_attr(%dev, %c11) : (!llvm.ptr, i64) -> i64
    %hm = arith.cmpi eq, %model, %c1 : i64
    %ha = arith.cmpi eq, %model, %c2 : i64
    scf.if %hm {
      %zs = llvm.call @blk_attr(%dev, %c12) : (!llvm.ptr, i64) -> i64
      %nz = llvm.call @blk_attr(%dev, %c13) : (!llvm.ptr, i64) -> i64
      %mo = llvm.call @blk_attr(%dev, %c14) : (!llvm.ptr, i64) -> i64
      %ma = llvm.call @blk_attr(%dev, %c15) : (!llvm.ptr, i64) -> i64
      %mp = llvm.call @blk_attr(%dev, %c16) : (!llvm.ptr, i64) -> i64
      %l1 = llvm.mlir.addressof @b_zhm : !llvm.ptr
      func.call @field(%ctx, %l1, %nz) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l2 = llvm.mlir.addressof @b_zof : !llvm.ptr
      func.call @field(%ctx, %l2, %zs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l3 = llvm.mlir.addressof @b_zopen : !llvm.ptr
      func.call @field(%ctx, %l3, %mo) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l4 = llvm.mlir.addressof @b_zactive : !llvm.ptr
      func.call @field(%ctx, %l4, %ma) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l5 = llvm.mlir.addressof @b_zappend : !llvm.ptr
      func.call @field(%ctx, %l5, %mp) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l6 = llvm.mlir.addressof @b_secnl : !llvm.ptr
      func.call @str(%ctx, %l6) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    scf.if %ha {
      %l = llvm.mlir.addressof @b_zha : !llvm.ptr
      func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // blk cache <dev> [writeback|writethrough]
  func.func private @blk_cache_cmd(%ctx: !llvm.ptr, %dev: !llvm.ptr, %idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %set = arith.cmpi eq, %argc, %c4 : i64
    %err = scf.if %set -> (i64) {
      %w = llvm.mlir.addressof @w_cache : !llvm.ptr
      %k = func.call @sh_arg_word(%ctx, %c3, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %known = arith.cmpi sge, %k, %c0 : i64
      %x = scf.if %known -> (i64) {
        %y = llvm.call @blk_set_write_cache(%dev, %k) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %failed = arith.cmpi ne, %err, %c0 : i64
    %r = scf.if %failed -> (i64) {
      %name = llvm.mlir.addressof @b_cachefail : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      func.call @blk_label(%ctx, %dev, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l = llvm.mlir.addressof @b_setcache : !llvm.ptr
      func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
      %wb = llvm.call @blk_attr(%dev, %c7) : (!llvm.ptr, i64) -> i64
      %on = arith.cmpi ne, %wb, %c0 : i64
      %lwb = llvm.mlir.addressof @b_wback : !llvm.ptr
      %lwt = llvm.mlir.addressof @b_wthru : !llvm.ptr
      %lm = arith.select %on, %lwb, %lwt : !llvm.ptr
      func.call @str(%ctx, %lm) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // blk life <dev>
  func.func private @blk_life_cmd(%ctx: !llvm.ptr, %dev: !llvm.ptr, %idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m16 = arith.constant 65535 : i64
    %v = llvm.call @blk_lifetime(%dev) : (!llvm.ptr) -> i64
    %failed = arith.cmpi slt, %v, %c0 : i64
    %r = scf.if %failed -> (i64) {
      %name = llvm.mlir.addressof @b_lifefail : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %name, %v) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %pe = arith.andi %v, %m16 : i64
      %a0 = arith.shrui %v, %c16 : i64
      %a = arith.andi %a0, %m16 : i64
      %b0 = arith.shrui %v, %c32 : i64
      %b = arith.andi %b0, %m16 : i64
      func.call @blk_label(%ctx, %dev, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l1 = llvm.mlir.addressof @b_preeol : !llvm.ptr
      func.call @field(%ctx, %l1, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l2 = llvm.mlir.addressof @b_typa : !llvm.ptr
      func.call @field(%ctx, %l2, %a) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l3 = llvm.mlir.addressof @b_typb : !llvm.ptr
      func.call @field(%ctx, %l3, %b) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // A name from a table of 12-byte slots (index clamped to n - 1).
  func.func private @slot_name(%tbl: !llvm.ptr, %i: i64, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %in = arith.cmpi ult, %i, %n : i64
    %j = arith.select %in, %i, %c0 : i64
    %o = arith.muli %j, %c12 : i64
    %p = llvm.getelementptr %tbl[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // blk zones <dev> [sector [n]]
  func.func private @blk_zones_cmd(%ctx: !llvm.ptr, %dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %sp = arith.constant 32 : i8
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %hs = arith.cmpi uge, %argc, %c4 : i64
    %sec, %e1 = scf.if %hs -> (i64, i64) {
      %v, %e = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %v, %e : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %hn = arith.cmpi eq, %argc, %c5 : i64
    %n, %e2 = scf.if %hn -> (i64, i64) {
      %v, %e = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %v, %e : i64, i64
    } else {
      scf.yield %c16, %c0 : i64, i64
    }
    %p1 = arith.cmpi ne, %e1, %c0 : i64
    %p2 = arith.cmpi ne, %e2, %c0 : i64
    %nz = arith.cmpi eq, %n, %c0 : i64
    %big = arith.cmpi ugt, %n, %c64 : i64
    %b0 = arith.ori %p1, %p2 : i1
    %b1 = arith.ori %nz, %big : i1
    %bad = arith.ori %b0, %b1 : i1
    %name = llvm.mlir.addressof @b_zonesfail : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %name, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %zsz = layout.size @blk_zone
      %bytes = arith.muli %n, %zsz : i64
      %out = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %out, %null : !llvm.ptr
      %rr = scf.if %none -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %name, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %got = llvm.call @blk_zone_report(%dev, %sec, %out, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %failed = arith.cmpi slt, %got, %c0 : i64
        %x = scf.if %failed -> (i64) {
          %f = llvm.call @sh_fail(%ctx, %name, %got) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %ztn = llvm.mlir.addressof @zt_names : !llvm.ptr
          %zsn = llvm.mlir.addressof @zs_names : !llvm.ptr
          scf.for %i = %c0 to %got step %c1 : i64 {
            %o = arith.muli %i, %zsz : i64
            %z = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %start = layout.load %z, @blk_zone::@start : !llvm.ptr -> i64
            %cap = layout.load %z, @blk_zone::@cap : !llvm.ptr -> i64
            %wp = layout.load %z, @blk_zone::@wp : !llvm.ptr -> i64
            %t = layout.load %z, @blk_zone::@type : !llvm.ptr -> i64
            %s = layout.load %z, @blk_zone::@state : !llvm.ptr -> i64
            func.call @num(%ctx, %start) : (!llvm.ptr, i64) -> ()
            %l1 = llvm.mlir.addressof @b_zcap : !llvm.ptr
            func.call @field(%ctx, %l1, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %l2 = llvm.mlir.addressof @b_zwp : !llvm.ptr
            func.call @field(%ctx, %l2, %wp) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
            %c4n = arith.constant 4 : i64
            %tn = func.call @slot_name(%ztn, %t, %c4n) : (!llvm.ptr, i64, i64) -> !llvm.ptr
            func.call @str(%ctx, %tn) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
            %c16n = arith.constant 16 : i64
            %sn = func.call @slot_name(%zsn, %s, %c16n) : (!llvm.ptr, i64, i64) -> !llvm.ptr
            func.call @str(%ctx, %sn) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          scf.yield %c0 : i64
        }
        llvm.call @free(%out) : (!llvm.ptr) -> ()
        scf.yield %x : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // blk zone <dev> open|close|finish|reset <sector> | reset-all
  func.func private @blk_zone_cmd(%ctx: !llvm.ptr, %dev: !llvm.ptr, %idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %sp = arith.constant 32 : i8
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %w = llvm.mlir.addressof @w_zone : !llvm.ptr
    %k = func.call @sh_arg_word(%ctx, %c3, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %known = arith.cmpi sge, %k, %c0 : i64
    %isall = arith.cmpi eq, %k, %c4 : i64
    // reset-all takes no sector, the others one.
    %want = arith.select %isall, %c4, %c5 : i64
    %shape = arith.cmpi eq, %argc, %want : i64
    %okw = arith.andi %known, %shape : i1
    %sec, %e1 = scf.if %isall -> (i64, i64) {
      scf.yield %c0, %c0 : i64, i64
    } else {
      %v, %e = scf.if %okw -> (i64, i64) {
        %a, %b = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
        scf.yield %a, %b : i64, i64
      } else {
        scf.yield %c0, %einval : i64, i64
      }
      scf.yield %v, %e : i64, i64
    }
    %pe = arith.cmpi ne, %e1, %c0 : i64
    %true = arith.constant true
    %nokw = arith.xori %okw, %true : i1
    %bad = arith.ori %nokw, %pe : i1
    %err = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %ops = llvm.mlir.addressof @zone_ops : !llvm.ptr
      %opp = llvm.getelementptr %ops[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<5 x i64>
      %op = llvm.load %opp : !llvm.ptr -> i64
      %x = llvm.call @blk_zone_mgmt(%dev, %op, %sec) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    %failed = arith.cmpi ne, %err, %c0 : i64
    %r = scf.if %failed -> (i64) {
      %name = llvm.mlir.addressof @b_zonefail : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %name, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      func.call @blk_label(%ctx, %dev, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %colon = arith.constant 58 : i8
      func.call @chr(%ctx, %colon) : (!llvm.ptr, i8) -> ()
      func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
      %wn = func.call @sh_word_nth(%w, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @str(%ctx, %wn) : (!llvm.ptr, !llvm.ptr) -> ()
      %notall = arith.xori %isall, %true : i1
      scf.if %notall {
        func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        func.call @num(%ctx, %sec) : (!llvm.ptr, i64) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // blk append <dev> <sector> <text>...: the words joined by single spaces,
  // NUL-padded to whole sectors.
  func.func private @blk_append_cmd(%ctx: !llvm.ptr, %dev: !llvm.ptr, %idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c511 = arith.constant 511 : i64
    %sp = arith.constant 32 : i8
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @b_appendfail : !llvm.ptr
    %sec, %e1 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %pe = arith.cmpi ne, %e1, %c0 : i64
    %r = scf.if %pe -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %name, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
      %total = scf.for %i = %c4 to %argc step %c1 iter_args(%t = %c0) -> (i64) : i64 {
        %l = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
        %t1 = arith.addi %t, %l : i64
        %t2 = arith.addi %t1, %c1 : i64
        scf.yield %t2 : i64
      }
      %t0 = arith.addi %total, %c511 : i64
      %len = arith.andi %t0, %c511 : i64
      %padded = arith.subi %t0, %len : i64
      %buf = llvm.call @alloc_zeroed(%padded) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %rr = scf.if %none -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %name, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %end = scf.for %i = %c4 to %argc step %c1 iter_args(%at = %c0) -> (i64) : i64 {
          %later = arith.cmpi ugt, %i, %c4 : i64
          %at1 = scf.if %later -> (i64) {
            %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            llvm.store %sp, %p : i8, !llvm.ptr
            %x = arith.addi %at, %c1 : i64
            scf.yield %x : i64
          } else {
            scf.yield %at : i64
          }
          %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %l = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
          %dst = llvm.getelementptr %buf[%at1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          "llvm.intr.memcpy"(%dst, %a, %l) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %at2 = arith.addi %at1, %l : i64
          scf.yield %at2 : i64
        }
        %lba = llvm.call @blk_zone_append(%dev, %sec, %buf, %padded) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %failed = arith.cmpi slt, %lba, %c0 : i64
        %x = scf.if %failed -> (i64) {
          %f = llvm.call @sh_fail(%ctx, %name, %lba) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %n = arith.shrui %padded, %c9 : i64
          func.call @blk_label(%ctx, %dev, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %l1 = llvm.mlir.addressof @b_appended : !llvm.ptr
          func.call @field(%ctx, %l1, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %l2 = llvm.mlir.addressof @b_at : !llvm.ptr
          func.call @field(%ctx, %l2, %lba) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %x : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }


  // Subcommand k on the device named by argument 2.
  func.func private @blk_sub(%ctx: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d, %idx = func.call @blk_arg(%ctx, %c2) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      %name = llvm.mlir.addressof @s_blk : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %ki = arith.index_cast %k : i64 to index
      %x = scf.index_switch %ki -> i64
      case 0 {
        %v = func.call @blk_read_cmd(%ctx, %d) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 1 {
        %v = func.call @blk_timeout_cmd(%ctx, %d, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
      case 2 {
        %v = func.call @blk_affinity_cmd(%ctx, %d, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
      case 3 {
        %v = func.call @blk_range_cmd(%ctx, %d, %idx, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %v : i64
      }
      case 4 {
        %v = func.call @blk_range_cmd(%ctx, %d, %idx, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %v : i64
      }
      case 5 {
        %v = func.call @blk_range_cmd(%ctx, %d, %idx, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %v : i64
      }
      case 6 {
        %v = func.call @blk_cache_cmd(%ctx, %d, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
      case 7 {
        %v = func.call @blk_life_cmd(%ctx, %d, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
      case 8 {
        %v = func.call @blk_zones_cmd(%ctx, %d) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 9 {
        %v = func.call @blk_zone_cmd(%ctx, %d, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
      default {
        %v = func.call @blk_append_cmd(%ctx, %d, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_blk(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @s_blk : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %n = llvm.call @blk_count() : () -> i64
    %none = arith.cmpi eq, %n, %c0 : i64
    %r = scf.if %none -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %all = arith.cmpi eq, %argc, %c1 : i64
      %r1 = scf.if %all -> (i64) {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %d = llvm.call @blk_at(%i) : (i64) -> !llvm.ptr
          func.call @blk_show(%ctx, %d, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        scf.yield %c0 : i64
      } else {
        %w = llvm.mlir.addressof @w_blk : !llvm.ptr
        %a = llvm.mlir.addressof @a_blk : !llvm.ptr
        %k = func.call @sh_arg_word(%ctx, %c1, %w) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %issub = arith.cmpi sge, %k, %c0 : i64
        %r2 = scf.if %issub -> (i64) {
          %ok = func.call @sh_arg_shape(%ctx, %k, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
          %r3 = scf.if %ok -> (i64) {
            %x = func.call @blk_sub(%ctx, %k) : (!llvm.ptr, i64) -> i64
            scf.yield %x : i64
          } else {
            %u = func.call @blk_usage(%ctx) : (!llvm.ptr) -> i64
            scf.yield %u : i64
          }
          scf.yield %r3 : i64
        } else {
          %one = arith.cmpi eq, %argc, %c2 : i64
          %r4 = scf.if %one -> (i64) {
            %d, %idx = func.call @blk_arg(%ctx, %c1) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
            %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
            %r5 = scf.if %nod -> (i64) {
              %f = llvm.call @sh_fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              scf.yield %f : i64
            } else {
              func.call @blk_show(%ctx, %d, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
              scf.yield %c0 : i64
            }
            scf.yield %r5 : i64
          } else {
            %u = func.call @blk_usage(%ctx) : (!llvm.ptr) -> i64
            scf.yield %u : i64
          }
          scf.yield %r4 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }
}
