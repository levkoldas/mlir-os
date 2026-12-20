// virtio-balloon driver (virtio 1.2 §5.5).  Features requested:
// VIRTIO_BALLOON_F_STATS_VQ (1), DEFLATE_ON_OOM (2), FREE_PAGE_HINT (3)
// and PAGE_REPORTING (5); MUST_TELL_HOST (0) is not requested, so
// deflated pages are reused at once (§5.5.6.1).  PAGE_POISON (4) is not
// requested either: the driver neither writes a poison value to deflated
// pages nor initialises free pages before reporting them, which that
// feature would oblige it to (§5.5.3.1 "SHOULD clear", §5.5.6.6.1,
// §5.5.6.7.1); reported pages are uninitialised memory to it, so the
// device may discard them.  Queues, in order and present only with their
// feature (§5.5.2): inflateq, deflateq, statsq, free_page_vq,
// reporting_vq.  Configuration (§5.5.4): le32 num_pages at 0 (host
// target), le32 actual at 4 (written by the driver), le32
// free_page_hint_cmd_id at 8.  Pages are 4 KiB; inflate and deflate
// requests carry le32 page frame numbers, at most 256 per request.
//
// Pages given to the device come from the buddy allocator and stay
// allocated while the balloon holds them; their frame numbers are kept on
// a stack of 4 KiB chunk pages {next, count, u32 pfn[1020]}.  A worker
// round moves up to BAL_PIPE requests of 256 pages at once, one task each
// (pipeline, a blocking work.parallel_for: every request waits on the
// device, so the tasks start eagerly instead of by lazy splitting), in
// either direction.  Inflating, each batch takes its pages from every
// node in proportion to the node's free pages, one phys_alloc_batch (one
// node-lock hold) per node, sends them, and pushes them on the stack under
// @bal_slock, so the next batch's pages are taken while earlier requests
// are with the device (Linux's virtio_balloon fills one request while
// another is in flight; batching follows rmqueue_bulk).  Deflating, each
// batch pops its frame numbers under @bal_slock, tells the device and
// frees the pages per node with phys_free_batch, so frees overlap the
// other requests' device round trips.  test_balloon_host prints both
// times ("bench: balloon inflate", "bench: balloon deflate").
//
// A worker task (batch class, started by the probe) follows num_pages and
// the free page hint command.  It sleeps on @bal_wait, which the
// configuration-change interrupt (virtio_set_config_cb) signals, and moves
// up to BAL_PIPE x 256 pages towards the target per round while the
// target differs, writing `actual` when it changed.  It does not inflate
// while memory pressure is medium or worse (core/pressure.mlir); while a
// target is out of reach it retries after 100 ms.  With DEFLATE_ON_OOM the
// driver registers a pressure shrinker that deflates up to 1024 pages below
// the target and wakes the worker, which inflates back once the pressure
// allows.
//
// Free page hinting (§5.5.6.7, Linux virtio_balloon.c): when the device
// publishes a new command id (>= 2), the worker sends it on free_page_vq,
// isolates free blocks of order >= 9 (mm/phys.mlir phys_report_take, with
// already reported blocks) and hands each to the device as a writable
// buffer until the queue is full, no block is left or the device writes
// STOP (0), then sends STOP.  The blocks stay isolated until the device
// writes DONE (1), when they return to the allocator.  The guest prints
//   virtio-balloon: hinted <pages> pages, cmd id <id>
// Free page reporting (§5.5.6.6, Linux mm/page_reporting.c): a reporter
// task hands free blocks of order >= 9 to the device on reporting_vq,
// 32 per request (phys_report_take), and returns them marked REPORTED
// (phys_report_put), so they are not reported again until they merge or
// are allocated.  A free that creates such a block arms a 2 s wheel timer
// (phys_report_register), which wakes the reporter: frees are batched as
// Linux's PAGE_REPORTING_DELAY does.  After each pass that reported pages
// the guest prints
//   virtio-balloon: reported <pages> pages, total <pages>
//
// Fixed-memory configuration: the boot argument balloon=off (core/cmdline
// boot_arg) keeps the device bound with the same features but stops
// routine activity.  What remains follows the normative text of §5.5.6:
// with STATS_VQ negotiated the driver MUST keep one statistics buffer
// available and MUST make a new one available whenever the device used
// one, so statistics requests are still answered (they are device-driven:
// nothing is sent unless the host polls).  Following num_pages is only a
// SHOULD (§5.5.6.1), so no worker is started: the balloon stays empty,
// `actual` stays 0 and DEFLATE_ON_OOM has nothing to give back (no
// shrinker).  Free page reporting is a MAY (§5.5.6.7.1): no reporter task.
// Free page hinting rounds are started by the driver (§5.5.6.5.1: hinting
// starts with the driver's command id buffer, supplying pages is a SHOULD),
// so none is started and the device's command ids are left unanswered.
// The probe prints "virtio-balloon: routine activity off (balloon=off)".
//
// Statistics (§5.5.6.3): one buffer of {le16 tag, le64 value} records stays
// with the device; each time the device returns it the callback (interrupt
// context) refills it and hands it back.  Reported: MEMFREE (4) = free
// pages, MEMTOT (5) = RAM minus balloon, AVAIL (6) = free pages plus the
// chunk cache's bytes (store/cache.mlir, all reclaimable by cache_shrink),
// all in bytes.
//
//   balloon_probe(pci) -> 0|err        bind the first balloon (device_init);
//                                      -EBUSY for a second one
//   balloon_remove(pci) -> 0|-ENODEV   unbind the bound balloon pci
//                                      (device_remove, below)
//   balloon_pages() -> pages held|-ENODEV
//   balloon_target() -> num_pages|-ENODEV
//   balloon_actual() -> configuration `actual`|-ENODEV
//   balloon_stats_requests() -> statistics requests answered
//   balloon_features() -> negotiated feature bits|-ENODEV
//   balloon_reported_pages() -> pages reported free to the device
//   balloon_hinted_pages() -> pages hinted free to the device
//   balloon_hint_rounds() -> hinting rounds the device ended with DONE
//   balloon_shrink(ctx, level) -> pages released (the pressure shrinker)
//   balloon_routine() -> false when balloon=off stopped routine activity
//
// Removal (hot-plug through device_remove, or a test): the stop request is
// set and the device closed (requests in flight end with -EIO, the
// statistics buffer comes back and stays), the device unpublished (the
// queries answer -ENODEV), the shrinker unregistered and the shrinker
// calls inside balloon_shrink waited for (io/drvusers.mlir: a count taken
// before the device is loaded), the reporting consumer unregistered and its timer cancelled,
// the worker and the reporter woken and joined, then every page the
// balloon held is freed (the device is gone; nobody can be told), hinted
// blocks still isolated go back to the allocator and the statistics and
// hinting buffers are freed.  A device probed later starts from an empty
// balloon.
module {
  llvm.mlir.global internal @bal_dev() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @bal_iq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @bal_dq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @bal_sq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @bal_stats() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // Top chunk of the frame number stack.
  llvm.mlir.global internal @bal_top() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @bal_feat(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // 1 while routine activity runs (no balloon=off), set by the probe.
  llvm.mlir.global internal @bal_routine(1 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @bal_k_balloon("balloon") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bal_v_off("off") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bal_msg_off("virtio-balloon: routine activity off (balloon=off)\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @bal_held(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_actual(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_busy(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_nstats(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_hq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @bal_rq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // Worker and reporter wait objects (sched/wait.mlir).
  llvm.mlir.global internal @bal_wait(dense<0> : tensor<4xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @bal_rwait(dense<0> : tensor<4xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<4 x i64>
  // Reporting delay timer (@wheel_timer, sched/wheel.mlir).
  llvm.mlir.global internal @bal_rtimer(dense<0> : tensor<6xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<6 x i64>
  llvm.mlir.global internal @bal_reported(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_hinted(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // Hinting: active command id, isolated blocks (@sg[ring size]) and their
  // count, the le32 command id buffers {start, stop} the device reads.
  llvm.mlir.global internal @bal_hint_active(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // Hinting rounds ended by DONE.
  llvm.mlir.global internal @bal_hint_rounds(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_hint_sg() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @bal_hint_n(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_hint_ids() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal constant @bal_msg_rep("virtio-balloon: reported \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bal_msg_total(" pages, total \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bal_msg_hint("virtio-balloon: hinted \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bal_msg_cmd(" pages, cmd id \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bal_msg("virtio-balloon: features \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bal_bad("virtio-balloon: setup failed \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bal_err("virtio-balloon: request failed \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @bal_gone("virtio-balloon: removed\0A\00") {addr_space = 0 : i32}
  // Removal: the stop request the worker and the reporter check after each
  // wake-up, their task handles (joined by balloon_remove), the shrinker
  // calls inside balloon_shrink, whether the shrinker is registered and
  // whether the reporting timer was initialised (once: a late notification
  // may still arm it after a removal).
  llvm.mlir.global internal @bal_stop(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_worker_t() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @bal_reporter_t() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // Guards the page stack while inflate's batches push concurrently.
  llvm.mlir.global internal @bal_slock(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.mlir.global internal @bal_users(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_shrinker(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @bal_rtimer_ready(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @wheel_cancel(!llvm.ptr) -> i64
  llvm.func @pressure_unregister(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_failed(!llvm.ptr) -> i1
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_write32(!llvm.ptr, i64, i64)
  llvm.func @virtio_set_config_cb(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @vq_post_out(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  llvm.func @phys_report_register(!llvm.ptr, !llvm.ptr)
  llvm.func @phys_report_take(!llvm.ptr, i64, i1) -> i64
  llvm.func @phys_report_put(!llvm.ptr, i64, i1)
  llvm.func @cache_stat(i64) -> i64
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @wheel_timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @wheel_add(!llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_alloc_batch(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @phys_free_batch(i64, !llvm.ptr, i64)
  llvm.func @phys_node_free_pages(i64) -> i64
  llvm.func @phys_node_of(i64) -> i64
  llvm.func @phys_free(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.mlir.global external @acpi_numa_nodes() : i64
  llvm.func @phys_free_pages() -> i64
  llvm.func @pressure_total_pages() -> i64
  llvm.func @pressure_level() -> i64
  llvm.func @pressure_register(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.func @boot_arg(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32

  //===-- frame number stack --------------------------------------------===//

  // Free slots in the top chunk (0 without one).
  func.func private @top_room() -> i64 {
    %c0 = arith.constant 0 : i64
    %cap = layout.constant @BAL_CHUNK_PFNS
    %null = llvm.mlir.zero : !llvm.ptr
    %gt = llvm.mlir.addressof @bal_top : !llvm.ptr
    %top = llvm.load %gt : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %top, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %n = layout.load %top, @bal_chunk::@count : !llvm.ptr -> i64
      %room = arith.subi %cap, %n : i64
      scf.yield %room : i64
    }
    return %r : i64
  }

  // Makes room for k (<= 1020) pushes; false when out of memory.
  func.func private @reserve(%k: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %room = func.call @top_room() : () -> i64
    %enough = arith.cmpi uge, %room, %k : i64
    %r = scf.if %enough -> (i1) {
      scf.yield %true : i1
    } else {
      %page = llvm.call @phys_alloc(%c0, %c0) : (i64, i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %page, %null : !llvm.ptr
      scf.if %got {
        %gt = llvm.mlir.addressof @bal_top : !llvm.ptr
        %top = llvm.load %gt : !llvm.ptr -> !llvm.ptr
        layout.store %top, %page, @bal_chunk::@next : !llvm.ptr, !llvm.ptr
        layout.store %c0, %page, @bal_chunk::@count : i64, !llvm.ptr
        llvm.store %page, %gt : !llvm.ptr, !llvm.ptr
      }
      scf.yield %got : i1
    }
    return %r : i1
  }

  func.func private @push(%pfn: i64) {
    %c1 = arith.constant 1 : i64
    %gt = llvm.mlir.addressof @bal_top : !llvm.ptr
    %top = llvm.load %gt : !llvm.ptr -> !llvm.ptr
    %n = layout.load %top, @bal_chunk::@count : !llvm.ptr -> i64
    %p32 = arith.trunci %pfn : i64 to i32
    layout.store %p32, %top, @bal_chunk::@pfn[%n] : i32, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %top, @bal_chunk::@count : i64, !llvm.ptr
    return
  }

  // Pops a frame number; -1 when the stack is empty.  Emptied chunks are
  // returned to the allocator.
  func.func private @pop() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gt = llvm.mlir.addressof @bal_top : !llvm.ptr
    // Drop empty chunks first.
    %top = scf.while : () -> !llvm.ptr {
      %t = llvm.load %gt : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %t, %null : !llvm.ptr
      %empty = scf.if %none -> (i1) {
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        %n = layout.load %t, @bal_chunk::@count : !llvm.ptr -> i64
        %z = arith.cmpi eq, %n, %c0 : i64
        scf.yield %z : i1
      }
      scf.condition(%empty) %t : !llvm.ptr
    } do {
    ^bb0(%t: !llvm.ptr):
      %next = layout.load %t, @bal_chunk::@next : !llvm.ptr -> !llvm.ptr
      llvm.store %next, %gt : !llvm.ptr, !llvm.ptr
      llvm.call @phys_free(%t) : (!llvm.ptr) -> ()
      scf.yield
    }
    %none = llvm.icmp "eq" %top, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %neg : i64
    } else {
      %n = layout.load %top, @bal_chunk::@count : !llvm.ptr -> i64
      %n1 = arith.subi %n, %c1 : i64
      layout.store %n1, %top, @bal_chunk::@count : i64, !llvm.ptr
      %p32 = layout.load %top, @bal_chunk::@pfn[%n1] : !llvm.ptr -> i32
      %p = arith.extui %p32 : i32 to i64
      scf.yield %p : i64
    }
    return %r : i64
  }

  //===-- inflate / deflate ---------------------------------------------===//

  func.func private @report(%e: i64) {
    %c0 = arith.constant 0 : i64
    %nl = arith.constant 10 : i8
    %m = llvm.mlir.addressof @bal_err : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %e : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // Sends the k (> 0) frame numbers in req on q (1 s); used length or error.
  func.func private @send(%q: !llvm.ptr, %req: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = arith.muli %k, %c4 : i64
    %second = arith.constant 1000000000 : i64
    %r = func.call @vq_request(%q, %req, %bytes, %null, %c0, %c0, %second) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }

  // Takes up to n order-0 pages for the balloon into out[] (pointers):
  // from every node in proportion to its free pages, each node's share
  // with one phys_alloc_batch (one node-lock hold), then whatever is
  // still missing from the nodes in order.  Returns how many.  O(nodes +
  // n) with O(nodes) lock holds, instead of n phys_alloc calls on node 0.
  func.func private @take_pages(%out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %nn0 = llvm.load %ng : !llvm.ptr -> i64
    %nn = arith.maxui %nn0, %c1 : i64
    %tot0 = llvm.call @phys_free_pages() : () -> i64
    %tot = arith.maxui %tot0, %c1 : i64
    %got = scf.for %node = %c0 to %nn step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %f = llvm.call @phys_node_free_pages(%node) : (i64) -> i64
      %m = arith.muli %n, %f : i64
      %share0 = arith.divui %m, %tot : i64
      %left = arith.subi %n, %acc : i64
      %share = arith.minui %share0, %left : i64
      %some = arith.cmpi ne, %share, %c0 : i64
      %k = scf.if %some -> (i64) {
        %dst = llvm.getelementptr %out[%acc] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %g = llvm.call @phys_alloc_batch(%node, %c0, %dst, %share) : (i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %g : i64
      } else {
        scf.yield %c0 : i64
      }
      %a = arith.addi %acc, %k : i64
      scf.yield %a : i64
    }
    %all = scf.for %node = %c0 to %nn step %c1 iter_args(%acc = %got) -> (i64) : i64 {
      %left = arith.subi %n, %acc : i64
      %some = arith.cmpi ne, %left, %c0 : i64
      %k = scf.if %some -> (i64) {
        %dst = llvm.getelementptr %out[%acc] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %g = llvm.call @phys_alloc_batch(%node, %c0, %dst, %left) : (i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %g : i64
      } else {
        scf.yield %c0 : i64
      }
      %a = arith.addi %acc, %k : i64
      scf.yield %a : i64
    }
    return %all : i64
  }

  // Frees the k pages whose frame numbers are in req[] (u32): grouped by
  // node, each node's pages with one phys_free_batch.  tmp holds k
  // pointers.  O(nodes x k) grouping, O(nodes) lock holds.
  func.func private @free_pages(%req: !llvm.ptr, %k: i64, %tmp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %ng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %nn0 = llvm.load %ng : !llvm.ptr -> i64
    %nn = arith.maxui %nn0, %c1 : i64
    scf.for %node = %c0 to %nn step %c1 : i64 {
      %m = scf.for %j = %c0 to %k step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %sp = llvm.getelementptr %req[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p32 = llvm.load %sp : !llvm.ptr -> i32
        %pfn = arith.extui %p32 : i32 to i64
        %a = arith.shli %pfn, %c12 : i64
        %pn = llvm.call @phys_node_of(%a) : (i64) -> i64
        %mine = arith.cmpi eq, %pn, %node : i64
        %a1 = scf.if %mine -> (i64) {
          %p = llvm.inttoptr %a : i64 to !llvm.ptr
          %tp = llvm.getelementptr %tmp[%acc] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %p, %tp : !llvm.ptr, !llvm.ptr
          %n1 = arith.addi %acc, %c1 : i64
          scf.yield %n1 : i64
        } else {
          scf.yield %acc : i64
        }
        scf.yield %a1 : i64
      }
      %some = arith.cmpi ne, %m, %c0 : i64
      scf.if %some {
        llvm.call @phys_free_batch(%node, %tmp, %m) : (i64, !llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // One inflate request of up to n (<= 256) pages (one of inflate's
  // pipelined batches): takes the pages (take_pages), sends their frame
  // numbers, then pushes them on the page stack under @bal_slock (or
  // frees them when the request failed).  Pages moved or error.
  func.func private @inflate_batch(%n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %enomem = arith.constant -12 : i64
    %reqsize = arith.constant 1024 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %req = llvm.call @alloc(%reqsize) : (i64) -> !llvm.ptr
    %pb = arith.muli %n, %c8 : i64
    %ptrs = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
    %noreq = llvm.icmp "eq" %req, %null : !llvm.ptr
    %nop = llvm.icmp "eq" %ptrs, %null : !llvm.ptr
    %fail = arith.ori %noreq, %nop : i1
    %r = scf.if %fail -> (i64) {
      scf.yield %enomem : i64
    } else {
      %k = func.call @take_pages(%ptrs, %n) : (!llvm.ptr, i64) -> i64
      scf.for %j = %c0 to %k step %c1 : i64 {
        %pp = llvm.getelementptr %ptrs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %a = llvm.ptrtoint %p : !llvm.ptr to i64
        %pfn = arith.shrui %a, %c12 : i64
        %p32 = arith.trunci %pfn : i64 to i32
        %sp = llvm.getelementptr %req[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %p32, %sp : i32, !llvm.ptr
      }
      %some = arith.cmpi ugt, %k, %c0 : i64
      %rr = scf.if %some -> (i64) {
        %gq = llvm.mlir.addressof @bal_iq : !llvm.ptr
        %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %s = func.call @send(%q, %req, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %sent = arith.cmpi sge, %s, %c0 : i64
        %kept = scf.if %sent -> (i1) {
          %lk = llvm.mlir.addressof @bal_slock : !llvm.ptr
          llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
          %room = func.call @reserve(%k) : (i64) -> i1
          scf.if %room {
            scf.for %j = %c0 to %k step %c1 : i64 {
              %sp = llvm.getelementptr %req[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %p32 = llvm.load %sp : !llvm.ptr -> i32
              %pfn = arith.extui %p32 : i32 to i64
              func.call @push(%pfn) : (i64) -> ()
            }
          }
          llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
          scf.yield %room : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %res = scf.if %kept -> (i64) {
          %gh = llvm.mlir.addressof @bal_held : !llvm.ptr
          %old = llvm.atomicrmw add %gh, %k acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
          scf.yield %k : i64
        } else {
          // Not sent, or no room to record them: without MUST_TELL_HOST
          // the pages are usable again either way.
          func.call @free_pages(%req, %k, %ptrs) : (!llvm.ptr, i64, !llvm.ptr) -> ()
          %e = arith.select %sent, %enomem, %s : i64
          func.call @report(%e) : (i64) -> ()
          scf.yield %e : i64
        }
        scf.yield %res : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %rr : i64
    }
    scf.if %noreq {
    } else {
      llvm.call @free(%req) : (!llvm.ptr) -> ()
    }
    scf.if %nop {
    } else {
      llvm.call @free(%ptrs) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Moves up to n pages (grow: to the device, else back from it) as
  // requests of up to 256 pages, BAL_PIPE (the caller's n) in flight at
  // once: one task per request (blocking work.parallel_for: each waits on
  // the device, so the tasks start eagerly), so a batch's pages are taken
  // (inflate) or freed (deflate) while the requests before it are with the
  // device.  Pages moved, or the first error when none moved.
  func.func private @pipeline(%n: i64, %grow: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %batch = arith.constant 256 : i64
    %b255 = arith.constant 255 : i64
    %n1 = arith.addi %n, %b255 : i64
    %nb = arith.divui %n1, %batch : i64
    %acc = llvm.alloca %c1 x !llvm.array<2 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %errp = llvm.getelementptr %acc[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %acc : i64, !llvm.ptr
    llvm.store %c0, %errp : i64, !llvm.ptr
    work.parallel_for %c0 to %nb grain %c1 blocking {
    ^bb0(%i: i64):
      %off = arith.muli %i, %batch : i64
      %rest = arith.subi %n, %off : i64
      %m = arith.minui %rest, %batch : i64
      %x = scf.if %grow -> (i64) {
        %y = func.call @inflate_batch(%m) : (i64) -> i64
        scf.yield %y : i64
      } else {
        %y = func.call @deflate_batch(%m) : (i64) -> i64
        scf.yield %y : i64
      }
      %ok = arith.cmpi sge, %x, %c0 : i64
      scf.if %ok {
        %o = llvm.atomicrmw add %acc, %x monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      } else {
        %o = llvm.cmpxchg %errp, %c0, %x monotonic monotonic : !llvm.ptr, i64
      }
      work.parallel_yield
    }
    %moved = llvm.load %acc : !llvm.ptr -> i64
    %err = llvm.load %errp : !llvm.ptr -> i64
    %none = arith.cmpi eq, %moved, %c0 : i64
    %bad = arith.cmpi ne, %err, %c0 : i64
    %e = arith.andi %none, %bad : i1
    %r = arith.select %e, %err, %moved : i64
    return %r : i64
  }

  // One deflate request of up to n (<= 256) pages (one of pipeline's
  // batches): pops their frame numbers under @bal_slock (one hold), tells
  // the device and frees them per node with phys_free_batch (without
  // MUST_TELL_HOST the pages are reusable even when the request fails).
  // Pages moved or error.
  func.func private @deflate_batch(%n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %reqsize = arith.constant 1024 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %req = llvm.call @alloc(%reqsize) : (i64) -> !llvm.ptr
    %pb = arith.muli %n, %c8 : i64
    %tmp = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
    %noreq = llvm.icmp "eq" %req, %null : !llvm.ptr
    %notmp = llvm.icmp "eq" %tmp, %null : !llvm.ptr
    %fail = arith.ori %noreq, %notmp : i1
    %r = scf.if %fail -> (i64) {
      scf.yield %enomem : i64
    } else {
      %lk = llvm.mlir.addressof @bal_slock : !llvm.ptr
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %k = scf.while (%i = %c0) : (i64) -> i64 {
        %more = arith.cmpi ult, %i, %n : i64
        %got = scf.if %more -> (i1) {
          %pfn = func.call @pop() : () -> i64
          %ok = arith.cmpi sge, %pfn, %c0 : i64
          scf.if %ok {
            %p32 = arith.trunci %pfn : i64 to i32
            %sp = llvm.getelementptr %req[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            llvm.store %p32, %sp : i32, !llvm.ptr
          }
          scf.yield %ok : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%got) %i : i64
      } do {
      ^bb0(%i: i64):
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      }
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      %some = arith.cmpi ugt, %k, %c0 : i64
      %rr = scf.if %some -> (i64) {
        %gq = llvm.mlir.addressof @bal_dq : !llvm.ptr
        %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %s = func.call @send(%q, %req, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @free_pages(%req, %k, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        %gh = llvm.mlir.addressof @bal_held : !llvm.ptr
        %old = llvm.atomicrmw sub %gh, %k acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %sent = arith.cmpi sge, %s, %c0 : i64
        %res = scf.if %sent -> (i64) {
          scf.yield %k : i64
        } else {
          func.call @report(%s) : (i64) -> ()
          scf.yield %s : i64
        }
        scf.yield %res : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    }
    scf.if %noreq {
    } else {
      llvm.call @free(%req) : (!llvm.ptr) -> ()
    }
    scf.if %notmp {
    } else {
      llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Exclusive use of the page stack (worker and shrinker).
  func.func private @try_own() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @bal_busy : !llvm.ptr
    %res = llvm.cmpxchg %g, %c0, %c1 acq_rel monotonic : !llvm.ptr, i64
    %ok = llvm.extractvalue %res[1] : !llvm.struct<(i64, i1)>
    return %ok : i1
  }
  func.func private @release() {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @bal_busy : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Writes `actual` when it differs from the last value written.
  func.func private @publish_actual(%dev: !llvm.ptr) {
    %oactual = layout.offset @bal_cfg::@actual
    %gh = llvm.mlir.addressof @bal_held : !llvm.ptr
    %held = llvm.load %gh atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ga = llvm.mlir.addressof @bal_actual : !llvm.ptr
    %last = llvm.load %ga atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %changed = arith.cmpi ne, %held, %last : i64
    scf.if %changed {
      llvm.call @virtio_cfg_write32(%dev, %oactual, %held) : (!llvm.ptr, i64, i64) -> ()
      llvm.store %held, %ga atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  // One step towards num_pages; pages moved (0: nothing to do or blocked).
  func.func private @step(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %batch = arith.constant 256 : i64
    %onum = layout.offset @bal_cfg::@num_pages
    %target = llvm.call @virtio_cfg_read32(%dev, %onum) : (!llvm.ptr, i64) -> i64
    %gh = llvm.mlir.addressof @bal_held : !llvm.ptr
    %held = llvm.load %gh atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %grow = arith.cmpi ult, %held, %target : i64
    %shrink = arith.cmpi ugt, %held, %target : i64
    %r = scf.if %grow -> (i64) {
      %lvl = llvm.call @pressure_level() : () -> i64
      %calm = arith.cmpi slt, %lvl, %c2 : i64
      %rr = scf.if %calm -> (i64) {
        %want = arith.subi %target, %held : i64
        %pipe = layout.constant @BAL_PIPE
        %most = arith.muli %pipe, %batch : i64
        %n = arith.minui %want, %most : i64
        %t = arith.constant true
        %x = func.call @pipeline(%n, %t) : (i64, i1) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      %rr = scf.if %shrink -> (i64) {
        %want = arith.subi %held, %target : i64
        %pipe = layout.constant @BAL_PIPE
        %most = arith.muli %pipe, %batch : i64
        %n2 = arith.minui %want, %most : i64
        %f = arith.constant false
        %x = func.call @pipeline(%n2, %f) : (i64, i1) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Configuration change (interrupt context): wake the worker.
  func.func private @cfg_changed(%ctx: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %w = llvm.mlir.addressof @bal_wait : !llvm.ptr
    work.wake %w, %c1
    return
  }

  func.func private @wake_timeout(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  // Sleeps on w (re-armed by the caller before it looked) until it is
  // signalled or `ns` passed.
  func.func private @wait_for(%w: !llvm.ptr, %ns: i64) {
    %c1 = arith.constant 1 : i64
    %tm = llvm.alloca %c1 x !llvm.array<6 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tf = work.fn_addr @wake_timeout
    llvm.call @timer_init(%tm, %tf, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %ns : i64
    %armed = llvm.call @timer_add(%tm, %dl) : (!llvm.ptr, i64) -> i1
    %v = work.wait %w
    %c = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
    return
  }

  // Worker task: free page hinting and the inflate / deflate target, one
  // round per wake-up; asleep on @bal_wait while there is nothing to do.
  func.func private @worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %retry_ns = arith.constant 100000000 : i64
    %onum = layout.offset @bal_cfg::@num_pages
    %gd = llvm.mlir.addressof @bal_dev : !llvm.ptr
    %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %w = llvm.mlir.addressof @bal_wait : !llvm.ptr
    %gh = llvm.mlir.addressof @bal_held : !llvm.ptr
    %gst = llvm.mlir.addressof @bal_stop : !llvm.ptr
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      // Removal: stop after the wake-up (the remover sets the request,
      // then wakes, so the request is seen here or the wait returns).
      %st = llvm.load %gst atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %go = arith.cmpi eq, %st, %c0 : i64
      scf.if %go {
      %failed = llvm.call @virtio_failed(%dev) : (!llvm.ptr) -> i1
      %moved = scf.if %failed -> (i64) {
        scf.yield %c0 : i64
      } else {
        func.call @hint_step(%dev) : (!llvm.ptr) -> ()
        %own = func.call @try_own() : () -> i1
        %m = scf.if %own -> (i64) {
          %x = func.call @step(%dev) : (!llvm.ptr) -> i64
          func.call @publish_actual(%dev) : (!llvm.ptr) -> ()
          func.call @release() : () -> ()
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %m : i64
      }
      %active = arith.cmpi sgt, %moved, %c0 : i64
      scf.if %active {
      } else {
        // Idle until the next configuration change, or retry later while
        // the target is out of reach (pressure, no memory, the shrinker
        // holding the stack).
        %target = llvm.call @virtio_cfg_read32(%dev, %onum) : (!llvm.ptr, i64) -> i64
        %held = llvm.load %gh atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %off = arith.cmpi ne, %target, %held : i64
        %stuck = arith.xori %failed, %true : i1
        %retry = arith.andi %off, %stuck : i1
        scf.if %retry {
          func.call @wait_for(%w, %retry_ns) : (!llvm.ptr, i64) -> ()
        } else {
          %v = work.wait %w
        }
      }
      }
      scf.condition(%go)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  //===-- free page hinting ---------------------------------------------===//

  func.func private @print_count(%m: !llvm.ptr, %a: i64, %m2: !llvm.ptr, %b: i64) {
    %nl = arith.constant 10 : i8
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%a) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%b) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // Pages in n @sg block entries.
  func.func private @sg_pages(%sg: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %esz = layout.size @sg
    %t = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %esz : i64
      %e = llvm.getelementptr %sg[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %len = layout.load %e, @sg::@len : !llvm.ptr -> i64
      %p = arith.shrui %len, %c12 : i64
      %a = arith.addi %acc, %p : i64
      scf.yield %a : i64
    }
    return %t : i64
  }

  // Returns the hinted blocks to the allocator.
  func.func private @hint_return() {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %gn = llvm.mlir.addressof @bal_hint_n : !llvm.ptr
    %n = llvm.load %gn : !llvm.ptr -> i64
    %gs = llvm.mlir.addressof @bal_hint_sg : !llvm.ptr
    %sg = llvm.load %gs : !llvm.ptr -> !llvm.ptr
    llvm.call @phys_report_put(%sg, %n, %false) : (!llvm.ptr, i64, i1) -> ()
    llvm.store %c0, %gn : i64, !llvm.ptr
    return
  }

  // free_page_vq completions: the device consumed a command id or a hint
  // (the hinted blocks stay isolated until DONE).
  func.func private @hint_used(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    return
  }

  // Follows free_page_hint_cmd_id (worker context): DONE returns the
  // hinted blocks; a new command id (>= 2) runs one hinting round.
  func.func private @hint_step(%dev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ghq = llvm.mlir.addressof @bal_hq : !llvm.ptr
    %q = llvm.load %ghq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %q, %null : !llvm.ptr
    scf.if %has {
      %ocmd = layout.offset @bal_cfg::@free_page_hint_cmd_id
      %cmd = llvm.call @virtio_cfg_read32(%dev, %ocmd) : (!llvm.ptr, i64) -> i64
      %ga = llvm.mlir.addressof @bal_hint_active : !llvm.ptr
      %act = llvm.load %ga : !llvm.ptr -> i64
      %done = arith.cmpi eq, %cmd, %c1 : i64
      %isnew = arith.cmpi uge, %cmd, %c2 : i64
      %differs = arith.cmpi ne, %cmd, %act : i64
      %start = arith.andi %isnew, %differs : i1
      // DONE ends the round once (the id stays DONE until the next one).
      %ended = arith.cmpi ne, %act, %c1 : i64
      %fin = arith.andi %done, %ended : i1
      scf.if %fin {
        func.call @hint_return() : () -> ()
        llvm.store %c1, %ga : i64, !llvm.ptr
        %gr = llvm.mlir.addressof @bal_hint_rounds : !llvm.ptr
        %ro = llvm.atomicrmw add %gr, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      }
      scf.if %start {
        // A new round: blocks of an unfinished one go back first.
        func.call @hint_return() : () -> ()
        llvm.store %cmd, %ga : i64, !llvm.ptr
        %gid = llvm.mlir.addressof @bal_hint_ids : !llvm.ptr
        %ids = llvm.load %gid : !llvm.ptr -> !llvm.ptr
        %c32 = arith.trunci %cmd : i64 to i32
        llvm.store %c32, %ids : i32, !llvm.ptr
        %sent = func.call @vq_post_out(%q, %ids, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %gs = llvm.mlir.addressof @bal_hint_sg : !llvm.ptr
        %sg = llvm.load %gs : !llvm.ptr -> !llvm.ptr
        // Two slots stay free for the command ids.
        %size = llvm.call @vq_stat(%q, %c7) : (!llvm.ptr, i64) -> i64
        %cap = arith.subi %size, %c2 : i64
        %esz = layout.size @sg
        %ok = arith.cmpi eq, %sent, %c0 : i64
        %n = scf.while (%k = %c0, %go = %ok) : (i64, i1) -> i64 {
          scf.condition(%go) %k : i64
        } do {
        ^bb0(%k: i64):
          %room = arith.cmpi ult, %k, %cap : i64
          %now = llvm.call @virtio_cfg_read32(%dev, %ocmd) : (!llvm.ptr, i64) -> i64
          %same = arith.cmpi eq, %now, %cmd : i64
          %live = arith.andi %room, %same : i1
          %next:2 = scf.if %live -> (i64, i1) {
            %o = arith.muli %k, %esz : i64
            %e = llvm.getelementptr %sg[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %got = llvm.call @phys_report_take(%e, %c1, %true) : (!llvm.ptr, i64, i1) -> i64
            %some = arith.cmpi ne, %got, %c0 : i64
            %r:2 = scf.if %some -> (i64, i1) {
              %a = layout.load %e, @sg::@addr : !llvm.ptr -> i64
              %len = layout.load %e, @sg::@len : !llvm.ptr -> i64
              %bp = llvm.inttoptr %a : i64 to !llvm.ptr
              %pr = func.call @vq_post_in(%q, %bp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              %posted = arith.cmpi eq, %pr, %c0 : i64
              %false = arith.constant false
              scf.if %posted {
              } else {
                llvm.call @phys_report_put(%e, %c1, %false) : (!llvm.ptr, i64, i1) -> ()
              }
              %k1 = arith.addi %k, %c1 : i64
              %kk = arith.select %posted, %k1, %k : i64
              scf.yield %kk, %posted : i64, i1
            } else {
              %f = arith.constant false
              scf.yield %k, %f : i64, i1
            }
            scf.yield %r#0, %r#1 : i64, i1
          } else {
            %f = arith.constant false
            scf.yield %k, %f : i64, i1
          }
          scf.yield %next#0, %next#1 : i64, i1
        }
        %gn = llvm.mlir.addressof @bal_hint_n : !llvm.ptr
        llvm.store %n, %gn : i64, !llvm.ptr
        %stop = llvm.getelementptr %ids[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %z32 = arith.constant 0 : i32
        llvm.store %z32, %stop : i32, !llvm.ptr
        %st = func.call @vq_post_out(%q, %stop, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %pages = func.call @sg_pages(%sg, %n) : (!llvm.ptr, i64) -> i64
        %gh = llvm.mlir.addressof @bal_hinted : !llvm.ptr
        %old = llvm.atomicrmw add %gh, %pages acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %m1 = llvm.mlir.addressof @bal_msg_hint : !llvm.ptr
        %m2 = llvm.mlir.addressof @bal_msg_cmd : !llvm.ptr
        func.call @print_count(%m1, %pages, %m2, %cmd) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
    }
    return
  }

  //===-- free page reporting -------------------------------------------===//

  // phys_report_register callback (any context): report in 2 s.
  func.func private @report_kick(%ctx: !llvm.ptr) {
    %delay = arith.constant 2000 : i64
    %t = llvm.mlir.addressof @bal_rtimer : !llvm.ptr
    %r = llvm.call @wheel_add(%t, %delay) : (!llvm.ptr, i64) -> i64
    return
  }

  // Delay timer (interrupt context): wake the reporter.
  func.func private @report_fire(%w: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    work.wake %w, %c1
    return
  }

  // Reporter task: a pass over the free lists after the probe and after
  // every notification (2 s after the free that caused it).
  func.func private @reporter(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %true = arith.constant true
    %false = arith.constant false
    %timeout = arith.constant 5000000000 : i64
    %delay = arith.constant 2000000000 : i64
    %grq = llvm.mlir.addressof @bal_rq : !llvm.ptr
    %q = llvm.load %grq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %w = llvm.mlir.addressof @bal_rwait : !llvm.ptr
    %esz = layout.size @sg
    %bytes = arith.muli %c32, %esz : i64
    %sg = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %gt = llvm.mlir.addressof @bal_reported : !llvm.ptr
    %gst = llvm.mlir.addressof @bal_stop : !llvm.ptr
    scf.while : () -> () {
      %s = llvm.call @sleep_ns(%delay) : (i64) -> i1
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %st = llvm.load %gst atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %run = arith.cmpi eq, %st, %c0 : i64
      scf.if %run {
      %pass = scf.while (%acc = %c0, %go = %true) : (i64, i1) -> i64 {
        scf.condition(%go) %acc : i64
      } do {
      ^bb0(%acc: i64):
        %n = llvm.call @phys_report_take(%sg, %c32, %false) : (!llvm.ptr, i64, i1) -> i64
        %some = arith.cmpi ne, %n, %c0 : i64
        %r:2 = scf.if %some -> (i64, i1) {
          %u = llvm.call @vq_call(%q, %sg, %c0, %n, %timeout) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
          %ok = arith.cmpi sge, %u, %c0 : i64
          %pages = func.call @sg_pages(%sg, %n) : (!llvm.ptr, i64) -> i64
          llvm.call @phys_report_put(%sg, %n, %ok) : (!llvm.ptr, i64, i1) -> ()
          scf.if %ok {
          } else {
            func.call @report(%u) : (i64) -> ()
          }
          %add = arith.select %ok, %pages, %c0 : i64
          %a1 = arith.addi %acc, %add : i64
          scf.yield %a1, %ok : i64, i1
        } else {
          scf.yield %acc, %false : i64, i1
        }
        scf.yield %r#0, %r#1 : i64, i1
      }
      %any = arith.cmpi ne, %pass, %c0 : i64
      scf.if %any {
        %old = llvm.atomicrmw add %gt, %pass acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %tot = arith.addi %old, %pass : i64
        %m1 = llvm.mlir.addressof @bal_msg_rep : !llvm.ptr
        %m2 = llvm.mlir.addressof @bal_msg_total : !llvm.ptr
        func.call @print_count(%m1, %pass, %m2, %tot) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
      %v = work.wait %w
      }
      scf.condition(%run)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  // Pressure shrinker (DEFLATE_ON_OOM): deflates up to 1024 pages; waits up
  // to 100 ms for the worker to finish its batch.
  func.func @balloon_shrink(%ctx: !llvm.ptr, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %batch = arith.constant 256 : i64
    %ms = arith.constant 1000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Counted inside before the device is loaded (balloon_remove unpublishes
    // it, then waits for none inside).
    %gu = llvm.mlir.addressof @bal_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gd = llvm.mlir.addressof @bal_dev : !llvm.ptr
    %dev = llvm.load %gd atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %gf = llvm.mlir.addressof @bal_feat : !llvm.ptr
    %feat = llvm.load %gf {alignment = 8 : i64} : !llvm.ptr -> i64
    %oomb = arith.andi %feat, %c4 : i64
    %nooom = arith.cmpi eq, %oomb, %c0 : i64
    %skip = arith.ori %nodev, %nooom : i1
    %r = scf.if %skip -> (i64) {
      scf.yield %c0 : i64
    } else {
      %own:2 = scf.while (%k = %c0) : (i64) -> (i1, i64) {
        %o = func.call @try_own() : () -> i1
        %late = arith.cmpi uge, %k, %c100 : i64
        %stop = arith.ori %o, %late : i1
        %true = arith.constant true
        %cont = arith.xori %stop, %true : i1
        scf.condition(%cont) %o, %k : i1, i64
      } do {
      ^bb0(%o: i1, %k2: i64):
        %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
        %k3 = arith.addi %k2, %c1 : i64
        scf.yield %k3 : i64
      }
      %rr = scf.if %own#0 -> (i64) {
        %all = arith.constant 1024 : i64
        %f = arith.constant false
        %x = func.call @pipeline(%all, %f) : (i64, i1) -> i64
        %total = arith.maxsi %x, %c0 : i64
        func.call @publish_actual(%dev) : (!llvm.ptr) -> ()
        func.call @release() : () -> ()
        // The held pages are below the target now: the worker re-inflates
        // once the pressure allows it.
        %w = llvm.mlir.addressof @bal_wait : !llvm.ptr
        work.wake %w, %c1
        scf.yield %total : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  //===-- statistics ----------------------------------------------------===//

  func.func private @stat(%buf: !llvm.ptr, %i: i64, %tag: i64, %val: i64) {
    %c0 = arith.constant 0 : i64
    %tp = layout.addr %buf, @bal_stats::@stat[%i] : !llvm.ptr
    %t16 = arith.trunci %tag : i64 to i16
    layout.store %t16, %tp, @bal_stat::@tag : i16, !llvm.ptr
    %vp = layout.addr %tp, @bal_stat::@val[%c0] : !llvm.ptr
    llvm.store %val, %vp {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  // Refills the statistics buffer and hands it to the device.
  func.func private @stats_post(%q: !llvm.ptr, %buf: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %free = llvm.call @phys_free_pages() : () -> i64
    %total = llvm.call @pressure_total_pages() : () -> i64
    %gh = llvm.mlir.addressof @bal_held : !llvm.ptr
    %held = llvm.load %gh atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %tp = arith.subi %total, %held : i64
    %fb = arith.shli %free, %c12 : i64
    %tb = arith.shli %tp, %c12 : i64
    func.call @stat(%buf, %c0, %c4, %fb) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @stat(%buf, %c1, %c5, %tb) : (!llvm.ptr, i64, i64, i64) -> ()
    %c3 = arith.constant 3 : i64
    %cached = llvm.call @cache_stat(%c3) : (i64) -> i64
    %cpos = arith.maxsi %cached, %c0 : i64
    %ab = arith.addi %fb, %cpos : i64
    func.call @stat(%buf, %c2, %c6, %ab) : (!llvm.ptr, i64, i64, i64) -> ()
    %len = layout.size @bal_stats
    %s = func.call @vq_post_out(%q, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi ne, %s, %c0 : i64
    scf.if %failed {
      func.call @report(%s) : (i64) -> ()
    }
    return
  }

  // statsq callback: the device wants fresh numbers (or a reset returned
  // the buffer).
  func.func private @stats_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gs = llvm.mlir.addressof @bal_sq : !llvm.ptr
    %q = llvm.load %gs atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
    %used = arith.cmpi sge, %len, %c0 : i64
    scf.if %used {
      %g = llvm.mlir.addressof @bal_nstats : !llvm.ptr
      %old = llvm.atomicrmw add %g, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    }
    // The closed device returns it with -EIO: it stays with the driver.
    %eio = arith.constant -5 : i64
    %dead = arith.cmpi eq, %len, %eio : i64
    scf.if %dead {
    } else {
      func.call @stats_post(%q, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  //===-- probe and queries ---------------------------------------------===//

  // The boot argument balloon=off.
  func.func private @off_boot() -> i1 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %key = llvm.mlir.addressof @bal_k_balloon : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %v = llvm.call @boot_arg(%key, %c7, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %v, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %n = llvm.load %lenp : !llvm.ptr -> i64
      %n3 = arith.cmpi eq, %n, %c3 : i64
      %r2 = scf.if %n3 -> (i1) {
        %off = llvm.mlir.addressof @bal_v_off : !llvm.ptr
        %d = llvm.call @memcmp(%v, %off, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %d, %z32 : i32
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %r2 : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @balloon_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %true0 = arith.constant true
    // STATS_VQ (1) | DEFLATE_ON_OOM (2) | FREE_PAGE_HINT (3) |
    // PAGE_REPORTING (5)
    %wanted = arith.constant 46 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @bal_dev : !llvm.ptr
    %old = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %o = llvm.call @virtio_open(%pci, %wanted, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
        %sb = arith.andi %feat, %c2 : i64
        %hasstats = arith.cmpi ne, %sb, %c0 : i64
        %iq = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %dq = llvm.call @vq_create(%dev, %c1, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %sq = scf.if %hasstats -> (!llvm.ptr) {
          %cb = work.fn_addr @stats_done
          %q = llvm.call @vq_create(%dev, %c2, %c0, %cb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %q : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        // Later queues are numbered after the present ones (§5.5.2).
        %c8 = arith.constant 8 : i64
        %c32 = arith.constant 32 : i64
        %nstats = arith.extui %hasstats : i1 to i64
        %hidx = arith.addi %c2, %nstats : i64
        %hb = arith.andi %feat, %c8 : i64
        %hashint = arith.cmpi ne, %hb, %c0 : i64
        %hq = scf.if %hashint -> (!llvm.ptr) {
          %cb = work.fn_addr @hint_used
          %q = llvm.call @vq_create(%dev, %hidx, %c0, %cb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %q : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        %nhint = arith.extui %hashint : i1 to i64
        %ridx = arith.addi %hidx, %nhint : i64
        %rb = arith.andi %feat, %c32 : i64
        %hasrep = arith.cmpi ne, %rb, %c0 : i64
        %rq = scf.if %hasrep -> (!llvm.ptr) {
          %q = llvm.call @vq_create(%dev, %ridx, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %q : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        // Hinting state: an @sg per ring entry and the command id buffers.
        %hok = scf.if %hashint -> (i1) {
          %hq0 = llvm.icmp "ne" %hq, %null : !llvm.ptr
          %r5 = scf.if %hq0 -> (i1) {
            %c7 = arith.constant 7 : i64
            %size = llvm.call @vq_stat(%hq, %c7) : (!llvm.ptr, i64) -> i64
            %esz = layout.size @sg
            %sgb = arith.muli %size, %esz : i64
            %hsg = llvm.call @alloc_zeroed(%sgb) : (i64) -> !llvm.ptr
            %ids = llvm.call @alloc_zeroed(%c8) : (i64) -> !llvm.ptr
            %g1 = llvm.mlir.addressof @bal_hint_sg : !llvm.ptr
            llvm.store %hsg, %g1 : !llvm.ptr, !llvm.ptr
            %g2 = llvm.mlir.addressof @bal_hint_ids : !llvm.ptr
            llvm.store %ids, %g2 : !llvm.ptr, !llvm.ptr
            %a1 = llvm.icmp "ne" %hsg, %null : !llvm.ptr
            %a2 = llvm.icmp "ne" %ids, %null : !llvm.ptr
            %a3 = arith.andi %a1, %a2 : i1
            scf.yield %a3 : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.yield %r5 : i1
        } else {
          %t1 = arith.constant true
          scf.yield %t1 : i1
        }
        %rok0 = llvm.icmp "ne" %rq, %null : !llvm.ptr
        %norep = arith.xori %hasrep, %true0 : i1
        %rok = arith.ori %rok0, %norep : i1
        %ccb = work.fn_addr @cfg_changed
        llvm.call @virtio_set_config_cb(%dev, %ccb, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        %iok = llvm.icmp "ne" %iq, %null : !llvm.ptr
        %dok = llvm.icmp "ne" %dq, %null : !llvm.ptr
        %sok0 = llvm.icmp "ne" %sq, %null : !llvm.ptr
        %true = arith.constant true
        %nostats = arith.xori %hasstats, %true : i1
        %sok = arith.ori %sok0, %nostats : i1
        %slen = layout.size @bal_stats
        %sbuf = llvm.call @alloc_zeroed(%slen) : (i64) -> !llvm.ptr
        %bok = llvm.icmp "ne" %sbuf, %null : !llvm.ptr
        %q1 = arith.andi %iok, %dok : i1
        %q2 = arith.andi %q1, %sok : i1
        %q3 = arith.andi %q2, %hok : i1
        %q4 = arith.andi %q3, %rok : i1
        %qok = arith.andi %q4, %bok : i1
        %r3 = scf.if %qok -> (i64) {
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %ok = arith.cmpi eq, %d, %c0 : i64
          scf.if %ok {
            %gf = llvm.mlir.addressof @bal_feat : !llvm.ptr
            llvm.store %feat, %gf {alignment = 8 : i64} : i64, !llvm.ptr
            %gi = llvm.mlir.addressof @bal_iq : !llvm.ptr
            %gdq = llvm.mlir.addressof @bal_dq : !llvm.ptr
            %gs = llvm.mlir.addressof @bal_sq : !llvm.ptr
            %gb = llvm.mlir.addressof @bal_stats : !llvm.ptr
            llvm.store %iq, %gi atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %dq, %gdq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %sq, %gs atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %sbuf, %gb atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %ghq = llvm.mlir.addressof @bal_hq : !llvm.ptr
            llvm.store %hq, %ghq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %grq = llvm.mlir.addressof @bal_rq : !llvm.ptr
            llvm.store %rq, %grq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            scf.if %hasstats {
              func.call @stats_post(%sq, %sbuf) : (!llvm.ptr, !llvm.ptr) -> ()
            }
            %off = func.call @off_boot() : () -> i1
            %routine = arith.xori %off, %true0 : i1
            %ob = arith.andi %feat, %c4 : i64
            %oom0 = arith.cmpi ne, %ob, %c0 : i64
            %oom = arith.andi %oom0, %routine : i1
            scf.if %oom {
              %sp = work.fn_addr @balloon_shrink
              %reg = llvm.call @pressure_register(%sp, %null) : (!llvm.ptr, !llvm.ptr) -> i64
              %regd = arith.cmpi eq, %reg, %c0 : i64
              %regv = arith.extui %regd : i1 to i64
              %gsh = llvm.mlir.addressof @bal_shrinker : !llvm.ptr
              llvm.store %regv, %gsh atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            }
            %rep_on = arith.andi %hasrep, %routine : i1
            scf.if %off {
              %gr = llvm.mlir.addressof @bal_routine : !llvm.ptr
              llvm.store %c0, %gr atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %mo = llvm.mlir.addressof @bal_msg_off : !llvm.ptr
              llvm.call @puts(%mo) : (!llvm.ptr) -> ()
            } else {
              %t = work.spawn @worker(%null) batch
              %gwt = llvm.mlir.addressof @bal_worker_t : !llvm.ptr
              llvm.store %t, %gwt : !llvm.ptr, !llvm.ptr
            }
            scf.if %rep_on {
              %rw = llvm.mlir.addressof @bal_rwait : !llvm.ptr
              %rt = llvm.mlir.addressof @bal_rtimer : !llvm.ptr
              %rf = work.fn_addr @report_fire
              %grr = llvm.mlir.addressof @bal_rtimer_ready : !llvm.ptr
              %ready = llvm.load %grr : !llvm.ptr -> i64
              %first = arith.cmpi eq, %ready, %c0 : i64
              scf.if %first {
                llvm.call @wheel_timer_init(%rt, %rf, %rw) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
                llvm.store %c1, %grr : i64, !llvm.ptr
              }
              %rk = work.fn_addr @report_kick
              llvm.call @phys_report_register(%rk, %null) : (!llvm.ptr, !llvm.ptr) -> ()
              %tr = work.spawn @reporter(%null) batch
              %grt = llvm.mlir.addressof @bal_reporter_t : !llvm.ptr
              llvm.store %tr, %grt : !llvm.ptr, !llvm.ptr
            }
          }
          scf.yield %d : i64
        } else {
          scf.if %bok {
            llvm.call @free(%sbuf) : (!llvm.ptr) -> ()
          }
          scf.yield %enomem : i64
        }
        %vfail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %vfail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %ok = arith.cmpi eq, %rr, %c0 : i64
      scf.if %ok {
        %m = llvm.mlir.addressof @bal_msg : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %gf = llvm.mlir.addressof @bal_feat : !llvm.ptr
        %f = llvm.load %gf {alignment = 8 : i64} : !llvm.ptr -> i64
        llvm.call @puthex(%f) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      } else {
        %m = llvm.mlir.addressof @bal_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func private @dev() -> !llvm.ptr {
    %gd = llvm.mlir.addressof @bal_dev : !llvm.ptr
    %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %dev : !llvm.ptr
  }

  func.func @balloon_pages() -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev() : () -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %gh = llvm.mlir.addressof @bal_held : !llvm.ptr
    %h = llvm.load %gh atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = arith.select %nod, %enodev, %h : i64
    return %r : i64
  }

  func.func private @cfg(%off: i64) -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev() : () -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %enodev : i64
    } else {
      %v = llvm.call @virtio_cfg_read32(%d, %off) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @balloon_target() -> i64 {
    %o = layout.offset @bal_cfg::@num_pages
    %r = func.call @cfg(%o) : (i64) -> i64
    return %r : i64
  }

  func.func @balloon_actual() -> i64 {
    %o = layout.offset @bal_cfg::@actual
    %r = func.call @cfg(%o) : (i64) -> i64
    return %r : i64
  }

  func.func @balloon_stats_requests() -> i64 {
    %g = llvm.mlir.addressof @bal_nstats : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @balloon_features() -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dev() : () -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %gf = llvm.mlir.addressof @bal_feat : !llvm.ptr
    %f = llvm.load %gf {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = arith.select %nod, %enodev, %f : i64
    return %r : i64
  }

  func.func @balloon_reported_pages() -> i64 {
    %g = llvm.mlir.addressof @bal_reported : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @balloon_hint_rounds() -> i64 {
    %g = llvm.mlir.addressof @bal_hint_rounds : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @balloon_hinted_pages() -> i64 {
    %g = llvm.mlir.addressof @bal_hinted : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @balloon_routine() -> i1 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @bal_routine : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %on = arith.cmpi ne, %v, %c0 : i64
    return %on : i1
  }

  func.func @balloon_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @bal_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      %gst = llvm.mlir.addressof @bal_stop : !llvm.ptr
      llvm.store %c1, %gst atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      llvm.store %null, %gd atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gsh = llvm.mlir.addressof @bal_shrinker : !llvm.ptr
      %sh = llvm.load %gsh atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %hassh = arith.cmpi ne, %sh, %c0 : i64
      scf.if %hassh {
        %sp = work.fn_addr @balloon_shrink
        %u = llvm.call @pressure_unregister(%sp, %null) : (!llvm.ptr, !llvm.ptr) -> i64
        llvm.store %c0, %gsh atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      %gu = llvm.mlir.addressof @bal_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      // The reporter: no more notifications, no pending delay.
      %grt = llvm.mlir.addressof @bal_reporter_t : !llvm.ptr
      %rt = llvm.load %grt : !llvm.ptr -> !llvm.ptr
      %hasrt = llvm.icmp "ne" %rt, %null : !llvm.ptr
      scf.if %hasrt {
        llvm.call @phys_report_register(%null, %null) : (!llvm.ptr, !llvm.ptr) -> ()
        %tm = llvm.mlir.addressof @bal_rtimer : !llvm.ptr
        %x = llvm.call @wheel_cancel(%tm) : (!llvm.ptr) -> i64
        %rw = llvm.mlir.addressof @bal_rwait : !llvm.ptr
        work.wake %rw, %c1
        %j = work.join %rt
        llvm.store %null, %grt : !llvm.ptr, !llvm.ptr
      }
      %gwt = llvm.mlir.addressof @bal_worker_t : !llvm.ptr
      %wt = llvm.load %gwt : !llvm.ptr -> !llvm.ptr
      %haswt = llvm.icmp "ne" %wt, %null : !llvm.ptr
      scf.if %haswt {
        %w = llvm.mlir.addressof @bal_wait : !llvm.ptr
        work.wake %w, %c1
        %j = work.join %wt
        llvm.store %null, %gwt : !llvm.ptr, !llvm.ptr
      }
      // Every page the balloon held comes back.
      scf.while : () -> () {
        %pfn = func.call @pop() : () -> i64
        %got = arith.cmpi sge, %pfn, %c0 : i64
        scf.if %got {
          %a = arith.shli %pfn, %c12 : i64
          %pg = llvm.inttoptr %a : i64 to !llvm.ptr
          llvm.call @phys_free(%pg) : (!llvm.ptr) -> ()
        }
        scf.condition(%got)
      } do {
        scf.yield
      }
      %gh = llvm.mlir.addressof @bal_held : !llvm.ptr
      llvm.store %c0, %gh atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %ga = llvm.mlir.addressof @bal_actual : !llvm.ptr
      llvm.store %c0, %ga atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      // Hinting: isolated blocks back, buffers freed.
      %ghs = llvm.mlir.addressof @bal_hint_sg : !llvm.ptr
      %hsg = llvm.load %ghs : !llvm.ptr -> !llvm.ptr
      %hashint = llvm.icmp "ne" %hsg, %null : !llvm.ptr
      scf.if %hashint {
        func.call @hint_return() : () -> ()
        llvm.call @free(%hsg) : (!llvm.ptr) -> ()
        llvm.store %null, %ghs : !llvm.ptr, !llvm.ptr
      }
      %gid = llvm.mlir.addressof @bal_hint_ids : !llvm.ptr
      %ids = llvm.load %gid : !llvm.ptr -> !llvm.ptr
      %hasids = llvm.icmp "ne" %ids, %null : !llvm.ptr
      scf.if %hasids {
        llvm.call @free(%ids) : (!llvm.ptr) -> ()
      }
      llvm.store %null, %gid : !llvm.ptr, !llvm.ptr
      %gha = llvm.mlir.addressof @bal_hint_active : !llvm.ptr
      llvm.store %c0, %gha : i64, !llvm.ptr
      %gb = llvm.mlir.addressof @bal_stats : !llvm.ptr
      %sbuf = llvm.load %gb atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%sbuf) : (!llvm.ptr) -> ()
      llvm.store %null, %gb atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gi = llvm.mlir.addressof @bal_iq : !llvm.ptr
      %gdq = llvm.mlir.addressof @bal_dq : !llvm.ptr
      %gs = llvm.mlir.addressof @bal_sq : !llvm.ptr
      %ghq = llvm.mlir.addressof @bal_hq : !llvm.ptr
      %grq = llvm.mlir.addressof @bal_rq : !llvm.ptr
      llvm.store %null, %gi atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gdq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gs atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %ghq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %grq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gf = llvm.mlir.addressof @bal_feat : !llvm.ptr
      llvm.store %c0, %gf {alignment = 8 : i64} : i64, !llvm.ptr
      %gro = llvm.mlir.addressof @bal_routine : !llvm.ptr
      llvm.store %c1, %gro atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %gbusy = llvm.mlir.addressof @bal_busy : !llvm.ptr
      llvm.store %c0, %gbusy atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %c0, %gst atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      %m = llvm.mlir.addressof @bal_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
