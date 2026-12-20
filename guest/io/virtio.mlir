// Virtio PCI transport (virtio 1.2 §4.1, modern interface only) and the
// virtqueue API every device driver uses.  Ring layouts live in
// io/vring.mlir; this module drives them through the `io` dialect
// (io.vq_publish / io.vq_kick / io.vq_reap, given the queue's ring layout).
//
// Device bring-up (§3.1.1): virtio_open resets the device (writes status 0
// and polls until it reads back 0, at most 1 s; otherwise the device gets
// FAILED and the open fails with -ETIMEDOUT), turns bus mastering on only
// after the reset (state the firmware left cannot cause DMA), then
// OR-accumulates
// ACKNOWLEDGE, DRIVER, negotiates the 64-bit feature set, sets FEATURES_OK
// and re-reads it (-EIO when the device refuses).  VIRTIO_F_VERSION_1 is
// required.  The transport accepts, when offered: VIRTIO_RING_F_INDIRECT_DESC
// (28), VIRTIO_F_EVENT_IDX (29), VIRTIO_F_ACCESS_PLATFORM (33: the device's
// DMA goes through the platform IOMMU, §6.1), VIRTIO_F_RING_PACKED (34,
// every queue of the device then uses the packed layout) and
// VIRTIO_F_RING_RESET (40, per-queue reset, below); the driver's `wanted`
// mask adds device-specific bits.  With ACCESS_PLATFORM the
// device joins its IOMMU group's DMA domain (dma_attach, io/dma.mlir)
// right after FEATURES_OK, and every device address its queues carry comes
// from the DMA API (io/vring.mlir); without it the device uses physical
// addresses (§6.1: it bypasses the IOMMU) and its endpoint joins the
// virtio-iommu bypass domain (dma_bypass), so its MSI writes pass.  The driver creates its queues,
// then virtio_driver_ok sets DRIVER_OK.
//
// Interrupts (§4.1.5.1.2; the vector plan of Linux vp_find_vqs_msix):
// the MSI-X table is function-masked during setup and every entry masked;
// each entry has a @vq_vec (its vector, the queues it serves, migration
// state).  Entry 0 is the configuration-change vector, routed to the opening CPU; its handler
// runs the callback set with virtio_set_config_cb.  With nq + 1 entries or
// more queue i owns entry i + 1; otherwise queues share entries 1 ..
// msix-1 round-robin (i mod (msix - 1)) and a one-entry table serves the
// queues on entry 0 as well.  The first queue on an entry routes it to its
// owner CPU (io/msix.mlir allocates the vector; the entry targets that
// CPU's APIC id); later queues join the entry's list.  An entry routed for
// a queue created with owner_cpu -1 starts on the creating CPU and moves
// (vq_set_owner) to the CPU of its first submission after DRIVER_OK.  The
// handler (vec_irq) takes every queue of its list whose reaping flag is
// free, puts it in poll mode (its interrupt suppressed: event index /
// DISABLE flags), reaps it once and wakes the entry's poll task; it never
// polls itself.  Cost per interrupt: O(queues on the entry) plus the
// completions.  A function without MSI-X (QEMU's virtio-rtc-pci has none)
// raises no interrupts: configuration changes go unsignalled and its
// queues, like a queue without a device (vq_alloc), are polled (vq_reap,
// vq_call).
//
// Completion polling (spec §8.3; NAPI, Salim, Olsson and Kuznetsov,
// "Beyond Softnet", USENIX ALS 2001, run in a kernel thread as Linux
// threaded NAPI does, commit 29863d41bb6e, 2021; budget by competing load
// as in hybrid polling, Le Moal, "I/O Latency Optimization with Polling",
// Vault 2017).  Each MSI-X entry has a poll task (an I/O-class task,
// spawned when the entry's first queue is created, or, when that happened
// where a spawn is impossible (no task, interrupts off), by the first
// submission made from task context; until then, or if the spawn fails,
// the entry stays interrupt-driven).  A round runs in
// that task, preemptible, in windows of the entry's adaptive budget
// (virtio_poll_budget_next: from 20 us; on a CPU without other runnable
// work doubled after a window that found work and halved after an empty
// one; with `load` other runnable tasks on the CPU, the run-queue count
// plus the deque, divided by load + 1 or 2 (load + 1), never grown;
// within [1 us, 200 us]); every queue is reaped with interrupts disabled,
// so callbacks see the same context as in vec_irq, and the task yields
// (sched_yield) after each window so other runnable work runs between
// polls.  The round ends after two consecutive empty windows or 200 us,
// marks itself over, then re-arms each queue (taking its reaping flag,
// yielding while a reaper or reset holds it) and reaps what raced with
// that; an interrupt arriving meanwhile requests the next round.  While a
// queue is in poll mode vq_reap leaves its interrupt suppressed.  The
// round's polling time goes to the idle path (io/haltpoll.mlir), which
// then does not poll for the same completions.  Cost per window:
// O(queues on the entry) plus the completions.

// Requests.  A request is a scatter list (lib/container/sgspan.mlir: @sg
// {addr, len} elements, a buffer pointer stored as its address): n_out
// device-readable followed by n_in device-writable buffers, mapped for the
// device while in flight.  vq_call_dma takes elements holding device
// addresses the caller mapped itself (dma_map) and leaves them mapped.  Each
// in-flight chain head maps to {token, kind} in the queue's in-flight
// table; completion of an asynchronous request calls the queue callback
// cb(ctx, token, len) with the used length (>= 0) or a negative errno
// (-ETIMEDOUT for requests collected by a device or queue reset, -EIO when
// the device failed).  Callbacks run in the reaping context (interrupt or
// poller) without the queue lock held and may submit.  A used element that
// names a head not in flight is counted and reported; nothing is freed for
// it.  Completions are taken off the ring in batches of up to
// VQ_REAP_BATCH (32) under one hold of the queue lock and dispatched
// after it is dropped.
//
// Synchronous waits go through a waiter (@vq_waiter): result, wait object
// and timer.  vq_wait sleeps on it with a timer at the deadline when the
// caller may block and the queue has a vector, else it polls the queue.
//
// Consumer cancel (spec §42.8: completion and cancellation are different
// events): vq_cancel detaches a request in flight (asynchronous or a
// waiter, by token) from its consumer.  Its chain stays posted; when the
// device returns it, or a reset collects it, the chain is unmapped and
// release(rctx, token, len) runs exactly once instead of the callback or
// the waiter, so the consumer's buffers live exactly as long as the device
// may use them.  The release lives per head (@vq::@rel, and in the drain
// array once collected).  vq_call_dma with a release gives up this way
// at its timeout (io/rng.mlir uses it); a second give-up while another
// cancelled request of the queue is outstanding, or a device reporting
// DEVICE_NEEDS_RESET, means the queue is stuck and recovers it.
//
// Timeouts count unstolen time (vq_wait_unstolen): a synchronous request's
// deadline moves later by the largest KVM steal time any vCPU accrued
// since the request was posted (core/clock.mlir kvm_steal_snap /
// kvm_steal_max_since, the stall detectors' rule), so a host that starves
// the VM or QEMU's device thread (seen: a virtio-sound control request
// past its 1 s on a host stealing 20 s per vCPU over 25 s) does not make a
// slow device look dead, while a device that never answers still times out
// after the same amount of time the host did not steal.  Without KVM steal
// time the deadline is plain monotonic time.
// Timeouts never abandon a posted chain: vq_call's timeout recovers its
// queue (vq_recover): with VIRTIO_F_RING_RESET only that queue is reset
// (vq_reset), otherwise, or when the device reports DEVICE_NEEDS_RESET
// (§2.1.2: an error state only a device reset clears, e.g. after a DMA
// fault), the device (virtio_reset).  The device state
// RUNNING / RESETTING / FAILED / QRESET admits one reset at a time
// (compare-and-swap from RUNNING); a caller that finds a device reset in
// progress waits for it (on the device's wait object when it may sleep,
// else spinning) and returns its outcome; one that finds a queue reset
// waits for it and then starts its own.
//
// Queue reset (VIRTIO_F_RING_RESET, virtio 1.2 §2.6.1, the queue_reset
// register of §4.1.4.3.2; Linux vp_modern_set_queue_reset): the caller
// moves the device to QRESET, freezes the queue and collects its requests
// into its drain array, selects the queue, writes 1 to queue_reset and
// polls until queue_reset and queue_enable read 0 (at most 1 s; the
// device presents 1 while the reset is in progress), empties the ring
// (its chains unmapped, indirect tables freed), programs the queue again
// with the same size, rings and MSI-X entry, enables it, returns to
// RUNNING and completes the collected requests with -ETIMEDOUT, the
// convention of a device reset, so consumers need no second error path.
// The device's other queues keep running throughout; their collected
// requests of an earlier device reset keep being delivered (delivery
// stops only for the queue being reset, whose reset delivers them).  If
// the device does not finish the queue reset or refuses the queue back,
// the reset continues device-wide.  Cost: O(queue size) plus the device's
// latency.
//
// Device reset (virtio_reset): it freezes every queue and moves every
// in-flight request into the
// queue's drain array (one entry per descriptor head, allocated with the
// queue, so recovery allocates nothing), resets the device (status 0 read
// back), only then empties the rings and frees their indirect tables,
// re-initialises the device with the same features, queues and vectors (a
// device refusing an entry it took before fails the reset) and leaves
// RESETTING.  The collected requests are completed after that, with
// -ETIMEDOUT, so their callbacks may submit, call vq_call and reset the
// device again.  While its drain array holds collected requests a queue
// accepts a submission only while collected plus in-flight requests stay
// below the queue size (-EAGAIN beyond), so the array never needs more
// than one entry per head, and a callback that reposts the request it is
// given (a receive buffer after a reset) finds the room its delivery
// freed.  Delivery
// stops when another reset begins (that reset delivers the rest once it has
// stopped the device).  If the reset does not complete or the
// re-initialisation fails, the device is torn down like virtio_close
// (below) and the collected requests complete with -EIO.
//
// Teardown (virtio_close; a driver's probe that fails after virtio_open,
// or a failed reset): the device is reset (virtio_close only; a failed
// reset already tried), gets the FAILED status and loses bus mastering, so
// it can no longer reach memory; every MSI-X entry is masked and the
// function's interrupt-remapping entries freed; each queue is closed (no
// submitter, kicker or reaper touches its ring again), its vector released
// and its ring freed (vring_free; the in-flight chains unmapped); last, a
// translated device leaves its DMA domain (dma_detach: the IOMMU blocks it
// from then on; the domain still maps the rings until they are freed).
// Requests still in flight complete with -EIO after that.  The device and
// queue objects stay allocated, FAILED: a driver may still hold them, and
// every submission returns -EIO.  Bus mastering goes off before the rings
// are freed because a device whose reset failed may still be running.
//
// API (errors are negative errno values):
//   virtio_open(pci, wanted, out) -> 0|err    *out = vdev
//   virtio_features(vdev) -> negotiated bits   virtio_pci(vdev) -> pci dev
//   virtio_num_queues(vdev) -> n               virtio_failed(vdev) -> i1
//   virtio_cfg_read{8,16,32,64}(vdev, off), virtio_cfg_write{8,32}(vdev,
//       off, v)                                device configuration space
//   vq_create(vdev, index, owner_cpu, cb, ctx) -> vq (null when the queue
//       does not exist or memory runs out); before virtio_driver_ok.  cb may
//       be null for a queue that only carries vq_call requests.  owner_cpu
//       -1: the vector follows the first CPU submitting after DRIVER_OK
//   virtio_driver_ok(vdev) -> 0|-EIO
//   vq_submit(vq, sg, n_out, n_in, token) -> 0|-EINVAL|-ENOSPC|-ENOMEM|
//       -EAGAIN (queue frozen by a reset, or the requests a reset
//       collected and has not delivered fill the queue with those in
//       flight)|-EIO (device failed)|DMA errno
//   vq_kick(vq)                                doorbell if the device wants it
//   vq_reap(vq) -> completions run
//   vq_call(vq, sg, n_out, n_in, timeout_ns) -> used len|err   synchronous:
//       blocks the calling task (interrupt-driven) or polls when it cannot
//       block (no task, interrupts off, preemption off, no vector); a
//       timeout (unstolen time, above) recovers the queue and returns
//       -ETIMEDOUT
//   vq_wait_unstolen(vq, waiter, timeout_ns) -> i1   vq_wait until the
//       request completed or timeout_ns of unstolen time passed since the
//       call; true when still pending (drivers' own waits, snd's periods)
//   vq_call_dma(vq, dsg, n_out, n_in, timeout_ns, release, rctx) -> used
//       len|-ECANCELED|err   vq_call of premapped elements; with a release
//       it gives up at the timeout (vq_cancel; -ECANCELED: release(rctx,
//       token, len) runs exactly once later, the caller keeps its buffers
//       until then), with null it recovers the queue as vq_call does
//   vq_cancel(vq, token, release, rctx) -> i1   consumer cancel (above):
//       true when a request with that token was in flight; false when it
//       completed (its callback or waiter ran or is running).  O(N)
//   vq_reset(vq) -> 0|-EIO|-EOPNOTSUPP|-ENODEV   per-queue reset (above)
//   vq_request(vq, out, olen, in, ilen, min_used, timeout_ns) -> used len|
//       err   vq_call of one optional device-readable and one optional
//       device-writable buffer; -EIO when fewer than min_used bytes came back
//   virtio_status_errno(status, errnos, n) -> 0|errno   device status code
//       through the driver's table errnos[0..n) (i64; entry 0 is 0), -EIO
//       outside it
//   vq_post_in(vq, buf, len) / vq_post_out(vq, buf, len) -> 0|err   one
//       asynchronous buffer (token = buf), kicked when accepted
//   vq_waiter_init(w), vq_waiter_complete(w, v)   a driver's own waiter
//       (@vq_waiter) and its completion (result, signal, done)
//   vq_wait(vq, w, deadline_ns) -> expired   wait for w's request (above)
//   vq_waiter_result(w) -> result   once the completer is done with w
//   vq_set_owner(vq, cpu) -> 0|err             move the queue's vector (with
//       every queue sharing its entry): the entry is re-pointed at a new
//       vector on cpu, completions are reaped, and the old vector is
//       released one tick later on its CPU
//   virtio_set_config_cb(vdev, cb, ctx)        cb(ctx) on configuration
//       change interrupts (interrupt context; may also run spuriously
//       when entry 0 serves queues too; never without MSI-X)
//   virtio_reset(vdev) -> 0|-EIO               the recovery above
//   virtio_close(vdev)                         the teardown above (once;
//       later calls return at once)
//   vq_alloc(vdev, index, size, mode, flags, cb, ctx) -> vq   ring and
//       bookkeeping only, no device programming (vq_create's first step)
//   vq_stat(vq, k) -> counter k (see vq_stat)
//   virtio_reset_poll(read_fn, ctx, timeout_ns) -> 0|-ETIMEDOUT
//   virtio_poll_budget_next(budget_ns, found, load) -> next budget (above)
//   virtio_shm_map(vdev, shmid, memtype, &len) -> va|null   shared memory
//       region shmid (virtio 1.2 §4.1.4.7: VIRTIO_PCI_CAP_SHARED_MEMORY_CFG
//       capabilities, cfg_type 8, struct virtio_pci_cap64 {bar, id, 64-bit
//       offset and length}, recorded by io/pci.mlir) identity-mapped with
//       memory type memtype (MEMTYPE_*, layout/x86.mlir) through
//       paging_map (mm/paging.mlir; 64-bit BARs above 4 GiB have no
//       mapping until then, a window below it changes type); len gets the
//       region length.  Null when the device has no region shmid or it
//       cannot be mapped.  O(regions + pages).  Spec 3.3/7.4: a GPU
//       driver maps virtio-gpu's host-visible region (shmid 1,
//       VIRTIO_GPU_SHM_ID_HOST_VISIBLE) once and places blob resources
//       inside it (RESOURCE_MAP_BLOB offsets), choosing the type from the
//       device's map_info: VIRTIO_GPU_MAP_CACHE_CACHED -> MEMTYPE_WB,
//       _WC -> MEMTYPE_WC, _UNCACHED -> MEMTYPE_UC.
//
// Device object: `layout.struct @vdev` (guest/layout/vdev.mlir).
// Queue object: `layout.struct @vq` (guest/layout/vq.mlir, io/vring.mlir).
module {
  // Devices past DRIVER_OK, for CPU hotplug (virtio_cpu_offline): slot 0
  // the lock, then up to 64 device pointers.
  llvm.mlir.global internal @live(dense<0> : tensor<65xi64>) {alignment = 64 : i64} : !llvm.array<65 x i64>
  llvm.mlir.global internal constant @msg_badid("virtio: used id not in flight, queue \00")
  llvm.mlir.global internal constant @msg_reset("virtio: resetting device \00")
  llvm.mlir.global internal constant @msg_qreset("virtio: resetting queue \00")
  llvm.mlir.global internal constant @msg_qreset_of(" of device \00")
  llvm.mlir.global internal constant @msg_failed("virtio: device failed \00")
  llvm.mlir.global internal constant @msg_detach("virtio: dma detach failed, error \00")
  llvm.mlir.global internal constant @msg_teardown("virtio: teardown failed, error \00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @paging_map(i64, i64, i64) -> i64
  llvm.func @trace_vq_submit(!llvm.ptr, i64)
  llvm.func @trace_vq_complete(!llvm.ptr, i64, i64)
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @kvm_steal_snap(!llvm.ptr)
  llvm.func @kvm_unstolen_ns(!llvm.ptr, i64) -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @sched_may_block() -> i1
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @wheel_timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @wheel_add(!llvm.ptr, i64) -> i64
  llvm.func @wheel_add_on(!llvm.ptr, i64, i64) -> i64
  llvm.func @lapic_read(i64) -> i32
  llvm.func @pci_enable(!llvm.ptr)
  llvm.func @pci_bus_master(!llvm.ptr, i1)
  llvm.func @pci_msix_count(!llvm.ptr) -> i64
  llvm.func @pci_msix_enable(!llvm.ptr, i1)
  llvm.func @pci_msix_mask(!llvm.ptr, i64)
  llvm.func @pci_msix_set(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @irq_vector_alloc(i64) -> i64
  llvm.func @irq_vector_free(i64, i64)
  llvm.func @irq_register(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @vring_alloc(!llvm.ptr) -> i64
  llvm.func @vring_reset(!llvm.ptr)
  llvm.func @vring_free(!llvm.ptr) -> i64
  llvm.func @pci_msix_release(!llvm.ptr) -> i64
  llvm.func @vring_add(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @dma_attach(!llvm.ptr) -> i64
  llvm.func @dma_bypass(!llvm.ptr) -> i64
  llvm.func @dma_translated(!llvm.ptr) -> i1
  llvm.func @dma_detach(!llvm.ptr) -> i64
  llvm.func @vring_enable_cb(!llvm.ptr) -> i1
  llvm.func @vring_disable_cb(!llvm.ptr)
  llvm.func @vring_used_pending(!llvm.ptr) -> i1
  llvm.func @sched_yield()
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @deque_size(!llvm.ptr) -> i64
  func.func private @sched_rq(i64) -> !llvm.ptr
  func.func private @sched_dq(i64) -> !llvm.ptr
  func.func private @sched_queued(!llvm.ptr) -> i64
  llvm.func @haltpoll_note_poll(i64, i64)
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)

  // Common configuration registers (§4.1.4.3).
  // Register at byte `off` (layout.offset @virtio_common_cfg::@...).
  func.func private @cc(%v: !llvm.ptr, %off: i64) -> !llvm.ptr {
    %b = layout.load %v, @vdev::@common : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @cc_r8(%v: !llvm.ptr, %off: i64) -> i64 {
    %p = func.call @cc(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = native.mmio_load %p : i8
    %r = arith.extui %x : i8 to i64
    return %r : i64
  }
  func.func private @cc_w8(%v: !llvm.ptr, %off: i64, %x: i64) {
    %p = func.call @cc(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = arith.trunci %x : i64 to i8
    native.mmio_store %p, %t : i8
    return
  }
  func.func private @cc_r16(%v: !llvm.ptr, %off: i64) -> i64 {
    %p = func.call @cc(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = native.mmio_load %p : i16
    %r = arith.extui %x : i16 to i64
    return %r : i64
  }
  func.func private @cc_w16(%v: !llvm.ptr, %off: i64, %x: i64) {
    %p = func.call @cc(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = arith.trunci %x : i64 to i16
    native.mmio_store %p, %t : i16
    return
  }
  func.func private @cc_r32(%v: !llvm.ptr, %off: i64) -> i64 {
    %p = func.call @cc(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = native.mmio_load %p : i32
    %r = arith.extui %x : i32 to i64
    return %r : i64
  }
  func.func private @cc_w32(%v: !llvm.ptr, %off: i64, %x: i64) {
    %p = func.call @cc(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = arith.trunci %x : i64 to i32
    native.mmio_store %p, %t : i32
    return
  }
  // 64-bit register as two 32-bit halves, low first (§4.1.3.1).
  func.func private @cc_w64(%v: !llvm.ptr, %off: i64, %x: i64) {
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    func.call @cc_w32(%v, %off, %x) : (!llvm.ptr, i64, i64) -> ()
    %hi = arith.shrui %x, %c32 : i64
    %o4 = arith.addi %off, %c4 : i64
    func.call @cc_w32(%v, %o4, %hi) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @status_or(%v: !llvm.ptr, %bits: i64) {
    %reg1 = layout.offset @virtio_common_cfg::@device_status
    %s = func.call @cc_r8(%v, %reg1) : (!llvm.ptr, i64) -> i64
    %n = arith.ori %s, %bits : i64
    %reg2 = layout.offset @virtio_common_cfg::@device_status
    func.call @cc_w8(%v, %reg2, %n) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  //===-- reset ---------------------------------------------------------===//

  // Polls read_fn(ctx) until it returns 0 or `timeout_ns` elapses.
  func.func @virtio_reset_poll(%rd: !llvm.ptr, %ctx: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %etimedout = arith.constant -110 : i64
    %true = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %deadline = arith.addi %t0, %timeout : i64
    %r = scf.while (%x = %c0) : (i64) -> i64 {
      %s = llvm.call %rd(%ctx) : !llvm.ptr, (!llvm.ptr) -> i64
      %zero = arith.cmpi eq, %s, %c0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sgt, %now, %deadline : i64
      %stop = arith.ori %zero, %late : i1
      %res = arith.select %zero, %c0, %etimedout : i64
      %cont = arith.xori %stop, %true : i1
      scf.condition(%cont) %res : i64
    } do {
    ^bb0(%y: i64):
      native.pause
      scf.yield %y : i64
    }
    return %r : i64
  }

  func.func private @status_reader(%common: !llvm.ptr) -> i64 {
    %p = layout.addr %common, @virtio_common_cfg::@device_status : !llvm.ptr
    %x = native.mmio_load %p : i8
    %r = arith.extui %x : i8 to i64
    return %r : i64
  }

  // Device reset (§4.1.4.3.1): write 0, wait for the read-back of 0 (1 s).
  // On timeout the device is given the FAILED status.
  func.func private @device_reset(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c128 = arith.constant 128 : i64
    %reg3 = layout.offset @virtio_common_cfg::@device_status
    func.call @cc_w8(%v, %reg3, %c0) : (!llvm.ptr, i64, i64) -> ()
    %common = layout.load %v, @vdev::@common : !llvm.ptr -> !llvm.ptr
    %rp = work.fn_addr @status_reader
    %second = arith.constant 1000000000 : i64
    %r = func.call @virtio_reset_poll(%rp, %common, %second) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    scf.if %bad {
      func.call @status_or(%v, %c128) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }

  //===-- features ------------------------------------------------------===//

  func.func private @device_features(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %reg4 = layout.offset @virtio_common_cfg::@device_feature_select
    func.call @cc_w32(%v, %reg4, %c0) : (!llvm.ptr, i64, i64) -> ()
    %reg5 = layout.offset @virtio_common_cfg::@device_feature
    %lo = func.call @cc_r32(%v, %reg5) : (!llvm.ptr, i64) -> i64
    %reg6 = layout.offset @virtio_common_cfg::@device_feature_select
    func.call @cc_w32(%v, %reg6, %c1) : (!llvm.ptr, i64, i64) -> ()
    %reg7 = layout.offset @virtio_common_cfg::@device_feature
    %hi = func.call @cc_r32(%v, %reg7) : (!llvm.ptr, i64) -> i64
    %h = arith.shli %hi, %c32 : i64
    %r = arith.ori %h, %lo : i64
    return %r : i64
  }

  // Writes the negotiated features, sets FEATURES_OK and checks that the
  // device kept it (§3.1.1 steps 4-6).  0 or -EIO (device given FAILED).
  func.func private @features_ok(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %f = layout.load %v, @vdev::@features : !llvm.ptr -> i64
    %reg8 = layout.offset @virtio_common_cfg::@driver_feature_select
    func.call @cc_w32(%v, %reg8, %c0) : (!llvm.ptr, i64, i64) -> ()
    %reg9 = layout.offset @virtio_common_cfg::@driver_feature
    func.call @cc_w32(%v, %reg9, %f) : (!llvm.ptr, i64, i64) -> ()
    %reg10 = layout.offset @virtio_common_cfg::@driver_feature_select
    func.call @cc_w32(%v, %reg10, %c1) : (!llvm.ptr, i64, i64) -> ()
    %hi = arith.shrui %f, %c32 : i64
    %reg11 = layout.offset @virtio_common_cfg::@driver_feature
    func.call @cc_w32(%v, %reg11, %hi) : (!llvm.ptr, i64, i64) -> ()
    func.call @status_or(%v, %c8) : (!llvm.ptr, i64) -> ()
    %reg12 = layout.offset @virtio_common_cfg::@device_status
    %s = func.call @cc_r8(%v, %reg12) : (!llvm.ptr, i64) -> i64
    %k = arith.andi %s, %c8 : i64
    %ok = arith.cmpi ne, %k, %c0 : i64
    %r = scf.if %ok -> (i64) {
      scf.yield %c0 : i64
    } else {
      %c128 = arith.constant 128 : i64
      func.call @status_or(%v, %c128) : (!llvm.ptr, i64) -> ()
      %eio = arith.constant -5 : i64
      scf.yield %eio : i64
    }
    return %r : i64
  }

  //===-- open ----------------------------------------------------------===//

  // Takes a translated device out of its DMA domain (the IOMMU blocks it
  // from then on; the domain's last device tears the domain down).  A
  // refusal is reported.
  func.func private @leave_domain(%pci: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %tr = llvm.call @dma_translated(%pci) : (!llvm.ptr) -> i1
    scf.if %tr {
      %dd = llvm.call @dma_detach(%pci) : (!llvm.ptr) -> i64
      %dbad = arith.cmpi ne, %dd, %c0 : i64
      scf.if %dbad {
        %md = llvm.mlir.addressof @msg_detach : !llvm.ptr
        llvm.call @puts(%md) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %dd : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
    }
    return
  }

  // Bring-up after the reset (§3.1.1 steps 2-6 and the transport's setup):
  // ACKNOWLEDGE and DRIVER, feature negotiation, the DMA domain, the queue
  // table and the MSI-X table.  0 or an error; a failure after joining a
  // DMA domain leaves it again.
  func.func private @open_init(%v: !llvm.ptr, %wanted: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %pci = layout.load %v, @vdev::@pci : !llvm.ptr -> !llvm.ptr
    func.call @status_or(%v, %c1) : (!llvm.ptr, i64) -> ()
    func.call @status_or(%v, %c2) : (!llvm.ptr, i64) -> ()
    %devf = func.call @device_features(%v) : (!llvm.ptr) -> i64
    %v1 = arith.constant 4294967296 : i64
    %hv1 = arith.andi %devf, %v1 : i64
    %modern = arith.cmpi ne, %hv1, %c0 : i64
    %r = scf.if %modern -> (i64) {
      // INDIRECT_DESC | EVENT_IDX | VERSION_1 | ACCESS_PLATFORM |
      // RING_PACKED | RING_RESET
      %transport = arith.constant 1130381705216 : i64
      %acc = arith.ori %wanted, %transport : i64
      %feat = arith.andi %devf, %acc : i64
      layout.store %feat, %v, @vdev::@features : i64, !llvm.ptr
      %fo = func.call @features_ok(%v) : (!llvm.ptr) -> i64
      %fok = arith.cmpi eq, %fo, %c0 : i64
      %r2 = scf.if %fok -> (i64) {
        // ACCESS_PLATFORM: into the IOMMU group's DMA domain; otherwise
        // its endpoint bypasses the IOMMU (dma_bypass).
        %ap = arith.constant 8589934592 : i64
        %apb = arith.andi %feat, %ap : i64
        %plat = arith.cmpi ne, %apb, %c0 : i64
        %da = scf.if %plat -> (i64) {
          %x = llvm.call @dma_attach(%pci) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          %x = llvm.call @dma_bypass(%pci) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        }
        %dok = arith.cmpi sge, %da, %c0 : i64
        %r3 = scf.if %dok -> (i64) {
          %reg13 = layout.offset @virtio_common_cfg::@num_queues
          %nq = func.call @cc_r16(%v, %reg13) : (!llvm.ptr, i64) -> i64
          layout.store %nq, %v, @vdev::@nq : i64, !llvm.ptr
          %nq1 = arith.maxui %nq, %c1 : i64
          %qb = arith.muli %nq1, %c8 : i64
          %qa = llvm.call @alloc_zeroed(%qb) : (i64) -> !llvm.ptr
          %null1 = llvm.mlir.zero : !llvm.ptr
          %qnull = llvm.icmp "eq" %qa, %null1 : !llvm.ptr
          %r4 = scf.if %qnull -> (i64) {
            func.call @leave_domain(%pci) : (!llvm.ptr) -> ()
            scf.yield %enomem : i64
          } else {
            layout.store %qa, %v, @vdev::@queues : !llvm.ptr, !llvm.ptr
            %vi = func.call @vectors_init(%v) : (!llvm.ptr) -> i64
            %vbad = arith.cmpi ne, %vi, %c0 : i64
            scf.if %vbad {
              llvm.call @free(%qa) : (!llvm.ptr) -> ()
              layout.store %null1, %v, @vdev::@queues : !llvm.ptr, !llvm.ptr
              func.call @leave_domain(%pci) : (!llvm.ptr) -> ()
            }
            scf.yield %vi : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %da : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %fo : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  //===-- interrupt vectors ---------------------------------------------===//

  // @vq_vec of MSI-X table entry e.
  func.func private @vec_at(%v: !llvm.ptr, %e: i64) -> !llvm.ptr {
    %vecs = layout.load %v, @vdev::@vecs : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @vq_vec
    %o = arith.muli %e, %sz : i64
    %p = llvm.getelementptr %vecs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Table entry of queue `index` (Linux vp_find_vqs_msix): entry 0 is the
  // configuration-change vector; with nq + 1 entries or more queue i owns
  // entry i + 1, otherwise the queues share entries 1 .. msix-1 round-robin
  // (i mod (msix - 1)), and a one-entry table serves everything on entry 0.
  func.func private @entry_for(%v: !llvm.ptr, %index: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %mx = layout.load %v, @vdev::@msix : !llvm.ptr -> i64
    %nq = layout.load %v, @vdev::@nq : !llvm.ptr -> i64
    %nq1 = arith.addi %nq, %c1 : i64
    %own = arith.cmpi ule, %nq1, %mx : i64
    %eown = arith.addi %index, %c1 : i64
    %mx1 = arith.subi %mx, %c1 : i64
    %div = arith.maxui %mx1, %c1 : i64
    %m = arith.remui %index, %div : i64
    %eshared = arith.addi %m, %c1 : i64
    %multi = arith.cmpi uge, %mx, %c2 : i64
    %es = arith.select %multi, %eshared, %c0 : i64
    %e = arith.select %own, %eown, %es : i64
    return %e : i64
  }

  // Points the device's configuration-change interrupt at entry 0
  // (§4.1.4.3: config_msix_vector, read back).  0 or -EIO when the device
  // refuses it.
  func.func private @config_program(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %reg = layout.offset @virtio_common_cfg::@config_msix_vector
    func.call @cc_w16(%v, %reg, %c0) : (!llvm.ptr, i64, i64) -> ()
    %rb = func.call @cc_r16(%v, %reg) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %rb, %c0 : i64
    %r = arith.select %ok, %c0, %eio : i64
    return %r : i64
  }

  // MSI-X setup (§4.1.5.1.2): the table enabled function-masked with every
  // entry masked, one @vq_vec per entry, entry 0 routed to this CPU as the
  // configuration-change vector.  A function without MSI-X gets NO_VECTOR
  // for configuration changes and polled queues.  0, -ENOMEM, or the
  // routing / programming error with everything undone.
  func.func private @vectors_init(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = layout.load %v, @vdev::@pci : !llvm.ptr -> !llvm.ptr
    %mx = llvm.call @pci_msix_count(%pci) : (!llvm.ptr) -> i64
    layout.store %mx, %v, @vdev::@msix : i64, !llvm.ptr
    %none = arith.cmpi eq, %mx, %c0 : i64
    %r = scf.if %none -> (i64) {
      // No MSI-X capability: no interrupts, the queues are polled.
      %novec = arith.constant 65535 : i64
      %reg = layout.offset @virtio_common_cfg::@config_msix_vector
      func.call @cc_w16(%v, %reg, %novec) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %c0 : i64
    } else {
      %sz = layout.size @vq_vec
      %bytes = arith.muli %mx, %sz : i64
      %vecs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %vnull = llvm.icmp "eq" %vecs, %null : !llvm.ptr
      %rr = scf.if %vnull -> (i64) {
        scf.yield %enomem : i64
      } else {
        layout.store %vecs, %v, @vdev::@vecs : !llvm.ptr, !llvm.ptr
        llvm.call @pci_msix_enable(%pci, %true) : (!llvm.ptr, i1) -> ()
        %rf = work.fn_addr @retire_fire
        scf.for %e = %c0 to %mx step %c1 : i64 {
          llvm.call @pci_msix_mask(%pci, %e) : (!llvm.ptr, i64) -> ()
          %vec = func.call @vec_at(%v, %e) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %v, %vec, @vq_vec::@vdev : !llvm.ptr, !llvm.ptr
          layout.store %e, %vec, @vq_vec::@entry : i64, !llvm.ptr
          %rt = layout.addr %vec, @vq_vec::@retire : !llvm.ptr
          llvm.call @wheel_timer_init(%rt, %rf, %vec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
          %b0 = layout.constant @VQ_POLL_START_NS
          layout.store %b0, %vec, @vq_vec::@budget : i64, !llvm.ptr
        }
        %cfg = func.call @vec_at(%v, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %c1, %cfg, @vq_vec::@config : i64, !llvm.ptr
        %cpu = llvm.call @cpu_id() : () -> i64
        %rt = func.call @route(%cfg, %cpu) : (!llvm.ptr, i64) -> i64
        %routed = arith.cmpi eq, %rt, %c0 : i64
        %res = scf.if %routed -> (i64) {
          %cp = func.call @config_program(%v) : (!llvm.ptr) -> i64
          %cbad = arith.cmpi ne, %cp, %c0 : i64
          scf.if %cbad {
            func.call @unroute(%cfg) : (!llvm.ptr) -> ()
          }
          scf.yield %cp : i64
        } else {
          scf.yield %rt : i64
        }
        %bad = arith.cmpi ne, %res, %c0 : i64
        scf.if %bad {
          %rel = llvm.call @pci_msix_release(%pci) : (!llvm.ptr) -> i64
          func.call @report_err(%rel) : (i64) -> ()
          layout.store %null, %v, @vdev::@vecs : !llvm.ptr, !llvm.ptr
          llvm.call @free(%vecs) : (!llvm.ptr) -> ()
        }
        scf.yield %res : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Installs the configuration-change callback cb(ctx) (null: none).  It
  // runs in interrupt context (entry 0's handler) and must not block; with
  // a one-entry table that entry also serves the queues, so cb may run
  // without a configuration change and must re-read what it needs.
  func.func @virtio_set_config_cb(%v: !llvm.ptr, %cb: !llvm.ptr, %ctx: !llvm.ptr) {
    layout.store %ctx, %v, @vdev::@cfg_ctx : !llvm.ptr, !llvm.ptr
    layout.store %cb, %v, @vdev::@cfg_cb atomic release : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @virtio_open(%pci: !llvm.ptr, %wanted: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c128 = arith.constant 128 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %common = layout.load %pci, @pci::@common_cfg : !llvm.ptr -> i64
    %notify = layout.load %pci, @pci::@notify_cfg : !llvm.ptr -> i64
    %hc = arith.cmpi ne, %common, %c0 : i64
    %hn = arith.cmpi ne, %notify, %c0 : i64
    %caps = arith.andi %hc, %hn : i1
    %r = scf.if %caps -> (i64) {
      llvm.call @pci_enable(%pci) : (!llvm.ptr) -> ()
      %size = layout.size @vdev
      %v = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
      %null2 = llvm.mlir.zero : !llvm.ptr
      %vnull = llvm.icmp "eq" %v, %null2 : !llvm.ptr
      %rr = scf.if %vnull -> (i64) {
        scf.yield %enomem : i64
      } else {
        %running = layout.constant @VDEV_RUNNING
        layout.store %running, %v, @vdev::@state : i64, !llvm.ptr
        layout.store %pci, %v, @vdev::@pci : !llvm.ptr, !llvm.ptr
        %commonp = llvm.inttoptr %common : i64 to !llvm.ptr
        layout.store %commonp, %v, @vdev::@common : !llvm.ptr, !llvm.ptr
        layout.store %notify, %v, @vdev::@notify : i64, !llvm.ptr
        %m32 = layout.load %pci, @pci::@notify_mult : !llvm.ptr -> i32
        %mult = arith.extui %m32 : i32 to i64
        layout.store %mult, %v, @vdev::@notify_mult : i64, !llvm.ptr
        %isr = layout.load %pci, @pci::@isr_cfg : !llvm.ptr -> i64
        layout.store %isr, %v, @vdev::@isr : i64, !llvm.ptr
        %cfg = layout.load %pci, @pci::@device_cfg : !llvm.ptr -> i64
        %cfgp = llvm.inttoptr %cfg : i64 to !llvm.ptr
        layout.store %cfgp, %v, @vdev::@device_cfg : !llvm.ptr, !llvm.ptr
        %t32 = layout.load %pci, @pci::@virtio_type : !llvm.ptr -> i32
        %ty = arith.extui %t32 : i32 to i64
        layout.store %ty, %v, @vdev::@type : i64, !llvm.ptr
        %w = layout.addr %v, @vdev::@reset_wait : !llvm.ptr
        llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
        %rs = func.call @device_reset(%v) : (!llvm.ptr) -> i64
        %rsok = arith.cmpi eq, %rs, %c0 : i64
        %r3 = scf.if %rsok -> (i64) {
          %bmon = arith.constant true
          llvm.call @pci_bus_master(%pci, %bmon) : (!llvm.ptr, i1) -> ()
          %ni = func.call @open_init(%v, %wanted) : (!llvm.ptr, i64) -> i64
          %ok = arith.cmpi eq, %ni, %c0 : i64
          scf.if %ok {
            llvm.store %v, %out : !llvm.ptr, !llvm.ptr
            // The hot-plug driver (io/pciehp.mlir) closes it on removal.
            layout.store %v, %pci, @pci::@vdev atomic release : !llvm.ptr, !llvm.ptr
          } else {
            // A failed bring-up leaves the device FAILED and unable to DMA.
            func.call @status_or(%v, %c128) : (!llvm.ptr, i64) -> ()
            %bmoff = arith.constant false
            llvm.call @pci_bus_master(%pci, %bmoff) : (!llvm.ptr, i1) -> ()
          }
          scf.yield %ni : i64
        } else {
          scf.yield %rs : i64
        }
        %failed = arith.cmpi ne, %r3, %c0 : i64
        scf.if %failed {
          llvm.call @free(%v) : (!llvm.ptr) -> ()
        }
        scf.yield %r3 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  func.func @virtio_features(%v: !llvm.ptr) -> i64 {
    %f = layout.load %v, @vdev::@features : !llvm.ptr -> i64
    return %f : i64
  }
  func.func @virtio_pci(%v: !llvm.ptr) -> !llvm.ptr {
    %p = layout.load %v, @vdev::@pci : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func @virtio_shm_map(%v: !llvm.ptr, %shmid: i64, %memtype: i64, %lenp: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = layout.load %v, @vdev::@pci : !llvm.ptr -> !llvm.ptr
    %n = layout.load %pci, @pci::@nshm : !llvm.ptr -> i64
    %slot = scf.for %i = %c0 to %n step %c1 iter_args(%f = %neg) -> (i64) : i64 {
      %e = layout.addr %pci, @pci::@shm[%i] : !llvm.ptr
      %id = layout.load %e, @pci_shm::@id : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %id, %shmid : i64
      %r = arith.select %hit, %i, %f : i64
      scf.yield %r : i64
    }
    %found = arith.cmpi ne, %slot, %neg : i64
    %r = scf.if %found -> (!llvm.ptr) {
      %e = layout.addr %pci, @pci::@shm[%slot] : !llvm.ptr
      %addr = layout.load %e, @pci_shm::@addr : !llvm.ptr -> i64
      %len = layout.load %e, @pci_shm::@len : !llvm.ptr -> i64
      %m = llvm.call @paging_map(%addr, %len, %memtype) : (i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %m, %c0 : i64
      %p = scf.if %ok -> (!llvm.ptr) {
        llvm.store %len, %lenp : i64, !llvm.ptr
        %va = llvm.inttoptr %addr : i64 to !llvm.ptr
        scf.yield %va : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  func.func @virtio_num_queues(%v: !llvm.ptr) -> i64 {
    %n = layout.load %v, @vdev::@nq : !llvm.ptr -> i64
    return %n : i64
  }
  func.func @virtio_failed(%v: !llvm.ptr) -> i1 {
    %failed = layout.constant @VDEV_FAILED
    %s = layout.load %v, @vdev::@state atomic acquire : !llvm.ptr -> i64
    %r = arith.cmpi eq, %s, %failed : i64
    return %r : i1
  }

  // Device configuration space (§4.1.4.6).
  func.func private @cfgp(%v: !llvm.ptr, %off: i64) -> !llvm.ptr {
    %b = layout.load %v, @vdev::@device_cfg : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func @virtio_cfg_read8(%v: !llvm.ptr, %off: i64) -> i64 {
    %p = func.call @cfgp(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = native.mmio_load %p : i8
    %r = arith.extui %x : i8 to i64
    return %r : i64
  }
  func.func @virtio_cfg_read16(%v: !llvm.ptr, %off: i64) -> i64 {
    %p = func.call @cfgp(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = native.mmio_load %p : i16
    %r = arith.extui %x : i16 to i64
    return %r : i64
  }
  func.func @virtio_cfg_read32(%v: !llvm.ptr, %off: i64) -> i64 {
    %p = func.call @cfgp(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = native.mmio_load %p : i32
    %r = arith.extui %x : i32 to i64
    return %r : i64
  }
  // Two 32-bit reads inside an unchanged config_generation (§4.1.4.3.1).
  func.func @virtio_cfg_read64(%v: !llvm.ptr, %off: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c0 = arith.constant 0 : i64
    %r = scf.while (%x = %c0) : (i64) -> i64 {
      %reg15 = layout.offset @virtio_common_cfg::@config_generation
      %g0 = func.call @cc_r8(%v, %reg15) : (!llvm.ptr, i64) -> i64
      %lo = func.call @virtio_cfg_read32(%v, %off) : (!llvm.ptr, i64) -> i64
      %o4 = arith.addi %off, %c4 : i64
      %hi = func.call @virtio_cfg_read32(%v, %o4) : (!llvm.ptr, i64) -> i64
      %reg16 = layout.offset @virtio_common_cfg::@config_generation
      %g1 = func.call @cc_r8(%v, %reg16) : (!llvm.ptr, i64) -> i64
      %h = arith.shli %hi, %c32 : i64
      %val = arith.ori %h, %lo : i64
      %changed = arith.cmpi ne, %g0, %g1 : i64
      scf.condition(%changed) %val : i64
    } do {
    ^bb0(%y: i64):
      scf.yield %y : i64
    }
    return %r : i64
  }
  func.func @virtio_cfg_write8(%v: !llvm.ptr, %off: i64, %x: i64) {
    %p = func.call @cfgp(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = arith.trunci %x : i64 to i8
    native.mmio_store %p, %t : i8
    return
  }
  func.func @virtio_cfg_write32(%v: !llvm.ptr, %off: i64, %x: i64) {
    %p = func.call @cfgp(%v, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = arith.trunci %x : i64 to i32
    native.mmio_store %p, %t : i32
    return
  }

  //===-- queues --------------------------------------------------------===//

  // Single-reaper flag (@vq::@reaping): only its holder consumes used elements.
  func.func private @reap_try(%q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p = layout.addr %q, @vq::@reaping : !llvm.ptr
    %x = llvm.cmpxchg %p, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %ok = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    return %ok : i1
  }
  func.func private @reap_release(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %p = layout.addr %q, @vq::@reaping : !llvm.ptr
    llvm.store %c0, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  // Whether q's ring was freed (virtio_close).  Every write of q's flags
  // happens with q's reaping flag held, so the holder of the reaping flag
  // or the queue lock reads them safely.
  func.func private @closed(%q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %cl = layout.constant @VQ_CLOSED
    %f = layout.load %q, @vq::@flags : !llvm.ptr -> i64
    %b = arith.andi %f, %cl : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }
  // reap_try for a queue that still has a ring: a closed queue is never
  // reaped.
  func.func private @reap_try_open(%q: !llvm.ptr) -> i1 {
    %false = arith.constant false
    %true = arith.constant true
    %mine = func.call @reap_try(%q) : (!llvm.ptr) -> i1
    %r = scf.if %mine -> (i1) {
      %shut = func.call @closed(%q) : (!llvm.ptr) -> i1
      scf.if %shut {
        func.call @reap_release(%q) : (!llvm.ptr) -> ()
      }
      %open = arith.xori %shut, %true : i1
      scf.yield %open : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Ring, reset drain array (one entry per head) and bookkeeping for a
  // queue of `size` entries; mode 0 split, 1 packed; flags bit 0 EVENT_IDX,
  // bit 1 INDIRECT_DESC.  No device registers are touched.  Null when out
  // of memory.
  func.func @vq_alloc(%v: !llvm.ptr, %index: i64, %size: i64, %mode: i64, %flags: i64, %cb: !llvm.ptr, %ctx: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %qbytes = layout.size @vq
    %q = llvm.call @alloc_zeroed(%qbytes) : (i64) -> !llvm.ptr
    %ebytes = layout.size @vq_drained
    %dbytes = arith.muli %size, %ebytes : i64
    %drain = llvm.call @alloc(%dbytes) : (i64) -> !llvm.ptr
    %null3 = llvm.mlir.zero : !llvm.ptr
    %qnull = llvm.icmp "eq" %q, %null3 : !llvm.ptr
    %null4 = llvm.mlir.zero : !llvm.ptr
    %dnull = llvm.icmp "eq" %drain, %null4 : !llvm.ptr
    %short = arith.ori %qnull, %dnull : i1
    %r = scf.if %short -> (!llvm.ptr) {
      llvm.call @free(%q) : (!llvm.ptr) -> ()
      llvm.call @free(%drain) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    } else {
      layout.store %v, %q, @vq::@vdev : !llvm.ptr, !llvm.ptr
      layout.store %index, %q, @vq::@index : i64, !llvm.ptr
      layout.store %size, %q, @vq::@size : i64, !llvm.ptr
      layout.store %mode, %q, @vq::@mode : i64, !llvm.ptr
      layout.store %flags, %q, @vq::@flags : i64, !llvm.ptr
      layout.store %cb, %q, @vq::@cb : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %q, @vq::@ctx : !llvm.ptr, !llvm.ptr
      layout.store %drain, %q, @vq::@drain : !llvm.ptr, !llvm.ptr
      // The DMA device when the device's addresses are translated.
      %null5 = llvm.mlir.zero : !llvm.ptr
      %vn = llvm.icmp "eq" %v, %null5 : !llvm.ptr
      %dmadev = scf.if %vn -> (!llvm.ptr) {
        scf.yield %null : !llvm.ptr
      } else {
        %pci = func.call @virtio_pci(%v) : (!llvm.ptr) -> !llvm.ptr
        %tr = llvm.call @dma_translated(%pci) : (!llvm.ptr) -> i1
        %x = llvm.select %tr, %pci, %null : i1, !llvm.ptr
        scf.yield %x : !llvm.ptr
      }
      layout.store %dmadev, %q, @vq::@dma_dev : !llvm.ptr, !llvm.ptr
      %a = llvm.call @vring_alloc(%q) : (!llvm.ptr) -> i64
      %ok = arith.cmpi eq, %a, %c0 : i64
      %rr = scf.if %ok -> (!llvm.ptr) {
        scf.yield %q : !llvm.ptr
      } else {
        llvm.call @free(%drain) : (!llvm.ptr) -> ()
        llvm.call @free(%q) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Routes entry vec's interrupt to `cpu`: a fresh vector on that CPU, the
  // handler registered, the entry pointed at the CPU's APIC id
  // (pci_msix_set masks the entry while it rewrites the message).  Updates
  // vec only on success; a failure releases the vector.
  func.func private @route(%vec: !llvm.ptr, %cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %apic = llvm.call @cpu_apic_id(%cpu) : (i64) -> i64
    %xapic = arith.cmpi ule, %apic, %c255 : i64
    %r = scf.if %xapic -> (i64) {
      %vn = llvm.call @irq_vector_alloc(%cpu) : (i64) -> i64
      %got = arith.cmpi sge, %vn, %c0 : i64
      %rr = scf.if %got -> (i64) {
        %hp = work.fn_addr @vec_irq
        %reg = llvm.call @irq_register(%cpu, %vn, %hp, %vec) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %regok = arith.cmpi eq, %reg, %c0 : i64
        %set = scf.if %regok -> (i64) {
          %v = layout.load %vec, @vq_vec::@vdev : !llvm.ptr -> !llvm.ptr
          %pci = func.call @virtio_pci(%v) : (!llvm.ptr) -> !llvm.ptr
          %entry = layout.load %vec, @vq_vec::@entry : !llvm.ptr -> i64
          %x = llvm.call @pci_msix_set(%pci, %entry, %apic, %vn) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %reg : i64
        }
        %ok = arith.cmpi eq, %set, %c0 : i64
        scf.if %ok {
          layout.store %cpu, %vec, @vq_vec::@cpu : i64, !llvm.ptr
          layout.store %vn, %vec, @vq_vec::@vector : i64, !llvm.ptr
        } else {
          llvm.call @irq_vector_free(%cpu, %vn) : (i64, i64) -> ()
        }
        scf.yield %set : i64
      } else {
        scf.yield %vn : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func private @unroute(%vec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %vn = layout.load %vec, @vq_vec::@vector : !llvm.ptr -> i64
    %has = arith.cmpi ne, %vn, %c0 : i64
    scf.if %has {
      %cpu = layout.load %vec, @vq_vec::@cpu : !llvm.ptr -> i64
      llvm.call @irq_vector_free(%cpu, %vn) : (i64, i64) -> ()
    }
    layout.store %c0, %vec, @vq_vec::@vector : i64, !llvm.ptr
    return
  }

  // Appends q to the queues served by vec (published with release: the
  // entry's handler may be walking the list).
  func.func private @vec_link(%vec: !llvm.ptr, %q: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %vec, @vq_vec::@queues atomic acquire : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %head, %null : !llvm.ptr
    scf.if %empty {
      layout.store %q, %vec, @vq_vec::@queues atomic release : !llvm.ptr, !llvm.ptr
    } else {
      %tail = scf.while (%t = %head) : (!llvm.ptr) -> !llvm.ptr {
        %n = layout.load %t, @vq::@vec_next atomic acquire : !llvm.ptr -> !llvm.ptr
        %more = llvm.icmp "ne" %n, %null : !llvm.ptr
        scf.condition(%more) %t : !llvm.ptr
      } do {
      ^bb0(%t1: !llvm.ptr):
        %n1 = layout.load %t1, @vq::@vec_next atomic acquire : !llvm.ptr -> !llvm.ptr
        scf.yield %n1 : !llvm.ptr
      }
      layout.store %q, %tail, @vq::@vec_next atomic release : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // Frees a queue vq_create could not bring up (never seen by the device
  // as enabled, never linked to an entry).
  func.func private @vq_discard(%q: !llvm.ptr) {
    %r = llvm.call @vring_free(%q) : (!llvm.ptr) -> i64
    func.call @report_err(%r) : (i64) -> ()
    %d = layout.load %q, @vq::@drain : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    llvm.call @free(%q) : (!llvm.ptr) -> ()
    return
  }

  // Programs queue q into the device (§4.1.5.1.3): size, ring addresses,
  // notify address, its MSI-X entry (@vq::@vec; NO_VECTOR without one),
  // enable.  False, the queue left disabled, when the device does not
  // accept the entry (reads back NO_VECTOR).
  func.func private @program_queue(%v: !llvm.ptr, %q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %idx = layout.load %q, @vq::@index : !llvm.ptr -> i64
    %reg17 = layout.offset @virtio_common_cfg::@queue_select
    func.call @cc_w16(%v, %reg17, %idx) : (!llvm.ptr, i64, i64) -> ()
    %size = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %reg18 = layout.offset @virtio_common_cfg::@queue_size
    func.call @cc_w16(%v, %reg18, %size) : (!llvm.ptr, i64, i64) -> ()
    // Device addresses: the ring's DMA address plus each area's offset.
    %base0 = layout.load %q, @vq::@ring_daddr : !llvm.ptr -> i64
    %pdp = layout.load %q, @vq::@desc : !llvm.ptr -> !llvm.ptr
    %pdrp = layout.load %q, @vq::@driver_area : !llvm.ptr -> !llvm.ptr
    %pdvp = layout.load %q, @vq::@device_area : !llvm.ptr -> !llvm.ptr
    %pd = llvm.ptrtoint %pdp : !llvm.ptr to i64
    %pdr = llvm.ptrtoint %pdrp : !llvm.ptr to i64
    %pdv = llvm.ptrtoint %pdvp : !llvm.ptr to i64
    %odr = arith.subi %pdr, %pd : i64
    %odv = arith.subi %pdv, %pd : i64
    %d = arith.addi %base0, %c0 : i64
    %dr = arith.addi %base0, %odr : i64
    %dv = arith.addi %base0, %odv : i64
    %reg19 = layout.offset @virtio_common_cfg::@queue_desc
    func.call @cc_w64(%v, %reg19, %d) : (!llvm.ptr, i64, i64) -> ()
    %reg20 = layout.offset @virtio_common_cfg::@queue_driver
    func.call @cc_w64(%v, %reg20, %dr) : (!llvm.ptr, i64, i64) -> ()
    %reg21 = layout.offset @virtio_common_cfg::@queue_device
    func.call @cc_w64(%v, %reg21, %dv) : (!llvm.ptr, i64, i64) -> ()
    %reg22 = layout.offset @virtio_common_cfg::@queue_notify_off
    %noff = func.call @cc_r16(%v, %reg22) : (!llvm.ptr, i64) -> i64
    %base = layout.load %v, @vdev::@notify : !llvm.ptr -> i64
    %mult = layout.load %v, @vdev::@notify_mult : !llvm.ptr -> i64
    %o = arith.muli %noff, %mult : i64
    %na = arith.addi %base, %o : i64
    %nap = llvm.inttoptr %na : i64 to !llvm.ptr
    layout.store %nap, %q, @vq::@notify : !llvm.ptr, !llvm.ptr
    %novec = arith.constant 65535 : i64
    %vec = layout.load %q, @vq::@vec : !llvm.ptr -> !llvm.ptr
    %vnull = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %vec, %vnull : !llvm.ptr
    %entry = scf.if %none -> (i64) {
      scf.yield %novec : i64
    } else {
      %e = layout.load %vec, @vq_vec::@entry : !llvm.ptr -> i64
      scf.yield %e : i64
    }
    %reg23 = layout.offset @virtio_common_cfg::@queue_msix_vector
    func.call @cc_w16(%v, %reg23, %entry) : (!llvm.ptr, i64, i64) -> ()
    %rb = func.call @cc_r16(%v, %reg23) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %rb, %entry : i64
    scf.if %ok {
      %reg25 = layout.offset @virtio_common_cfg::@queue_enable
      func.call @cc_w16(%v, %reg25, %c1) : (!llvm.ptr, i64, i64) -> ()
    }
    return %ok : i1
  }

  func.func @vq_create(%v: !llvm.ptr, %index: i64, %cpu: i64, %cb: !llvm.ptr, %ctx: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c256 = arith.constant 256 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %nq = layout.load %v, @vdev::@nq : !llvm.ptr -> i64
    %exists = arith.cmpi ult, %index, %nq : i64
    %r = scf.if %exists -> (!llvm.ptr) {
      %reg26 = layout.offset @virtio_common_cfg::@queue_select
      func.call @cc_w16(%v, %reg26, %index) : (!llvm.ptr, i64, i64) -> ()
      %reg27 = layout.offset @virtio_common_cfg::@queue_size
      %max = func.call @cc_r16(%v, %reg27) : (!llvm.ptr, i64) -> i64
      %present = arith.cmpi ne, %max, %c0 : i64
      %rr = scf.if %present -> (!llvm.ptr) {
        %feat = layout.load %v, @vdev::@features : !llvm.ptr -> i64
        %c34 = arith.constant 34 : i64
        %c29 = arith.constant 29 : i64
        %c28 = arith.constant 28 : i64
        %pb = arith.shrui %feat, %c34 : i64
        %mode = arith.andi %pb, %c1 : i64
        %eb = arith.shrui %feat, %c29 : i64
        %ev = arith.andi %eb, %c1 : i64
        %ib = arith.shrui %feat, %c28 : i64
        %ind0 = arith.andi %ib, %c1 : i64
        %ind = arith.shli %ind0, %c1 : i64
        %flags = arith.ori %ev, %ind : i64
        %s0 = arith.minui %max, %c256 : i64
        // Split queue sizes are powers of two: round down.
        %p2 = scf.while (%p = %c1) : (i64) -> i64 {
          %p2x = arith.muli %p, %c2 : i64
          %fits = arith.cmpi ule, %p2x, %s0 : i64
          scf.condition(%fits) %p : i64
        } do {
        ^bb0(%p: i64):
          %p2y = arith.muli %p, %c2 : i64
          scf.yield %p2y : i64
        }
        %packed = arith.cmpi ne, %mode, %c0 : i64
        %size = arith.select %packed, %s0, %p2 : i64
        %q = func.call @vq_alloc(%v, %index, %size, %mode, %flags, %cb, %ctx) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %null6 = llvm.mlir.zero : !llvm.ptr
        %qnull = llvm.icmp "eq" %q, %null6 : !llvm.ptr
        %qok = arith.xori %qnull, %true : i1
        %mxc = layout.load %v, @vdev::@msix : !llvm.ptr -> i64
        %hasmx = arith.cmpi ne, %mxc, %c0 : i64
        %polled = arith.xori %hasmx, %true : i1
        %qpoll = arith.andi %qok, %polled : i1
        %qvec = arith.andi %qok, %hasmx : i1
        %rp = scf.if %qpoll -> (!llvm.ptr) {
          %p = func.call @program_queue(%v, %q) : (!llvm.ptr, !llvm.ptr) -> i1
          %res = scf.if %p -> (!llvm.ptr) {
            %armed = llvm.call @vring_enable_cb(%q) : (!llvm.ptr) -> i1
            %ab8 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
            %slot = llvm.getelementptr %ab8[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %q, %slot : !llvm.ptr, !llvm.ptr
            scf.yield %q : !llvm.ptr
          } else {
            func.call @vq_discard(%q) : (!llvm.ptr) -> ()
            scf.yield %null : !llvm.ptr
          }
          scf.yield %res : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        %rq = scf.if %qvec -> (!llvm.ptr) {
          %entry = func.call @entry_for(%v, %index) : (!llvm.ptr, i64) -> i64
          %vec = func.call @vec_at(%v, %entry) : (!llvm.ptr, i64) -> !llvm.ptr
          // The first queue on an entry routes it: owner_cpu -1 puts it on
          // this CPU until the first submission after DRIVER_OK
          // (owner_follow).  Later queues share the entry's CPU.
          %cur = layout.load %vec, @vq_vec::@vector : !llvm.ptr -> i64
          %fresh = arith.cmpi eq, %cur, %c0 : i64
          %rt = scf.if %fresh -> (i64) {
            %follow = arith.cmpi slt, %cpu, %c0 : i64
            %here = llvm.call @cpu_id() : () -> i64
            %rcpu = arith.select %follow, %here, %cpu : i64
            %x = func.call @route(%vec, %rcpu) : (!llvm.ptr, i64) -> i64
            %pend = arith.extui %follow : i1 to i64
            layout.store %pend, %vec, @vq_vec::@owner_pending : i64, !llvm.ptr
            scf.yield %x : i64
          } else {
            scf.yield %c0 : i64
          }
          %routed = arith.cmpi eq, %rt, %c0 : i64
          %up = scf.if %routed -> (i1) {
            layout.store %vec, %q, @vq::@vec : !llvm.ptr, !llvm.ptr
            %p = func.call @program_queue(%v, %q) : (!llvm.ptr, !llvm.ptr) -> i1
            scf.yield %p : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          %res = scf.if %up -> (!llvm.ptr) {
            %armed = llvm.call @vring_enable_cb(%q) : (!llvm.ptr) -> i1
            func.call @vec_link(%vec, %q) : (!llvm.ptr, !llvm.ptr) -> ()
            // The entry's poll task now, while the driver sets up (probe
            // runs in a task), not later from the I/O path.
            func.call @poll_start(%q) : (!llvm.ptr) -> ()
            %ab7 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
            %slot = llvm.getelementptr %ab7[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %q, %slot : !llvm.ptr, !llvm.ptr
            scf.yield %q : !llvm.ptr
          } else {
            func.call @vq_discard(%q) : (!llvm.ptr) -> ()
            scf.yield %null : !llvm.ptr
          }
          scf.yield %res : !llvm.ptr
        } else {
          scf.yield %rp : !llvm.ptr
        }
        scf.yield %rq : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @virtio_driver_ok(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    func.call @status_or(%v, %c4) : (!llvm.ptr, i64) -> ()
    layout.store %c1, %v, @vdev::@driver_ok : i64, !llvm.ptr
    %nolive = llvm.mlir.zero : !llvm.ptr
    func.call @live_set(%nolive, %v) : (!llvm.ptr, !llvm.ptr) -> ()
    %mx = layout.load %v, @vdev::@msix : !llvm.ptr -> i64
    %hasmx = arith.cmpi ne, %mx, %c0 : i64
    scf.if %hasmx {
      %pci = func.call @virtio_pci(%v) : (!llvm.ptr) -> !llvm.ptr
      %false = arith.constant false
      llvm.call @pci_msix_enable(%pci, %false) : (!llvm.ptr, i1) -> ()
    }
    // DEVICE_NEEDS_RESET (64) or FAILED (128) after DRIVER_OK: unusable.
    %reg28 = layout.offset @virtio_common_cfg::@device_status
    %s = func.call @cc_r8(%v, %reg28) : (!llvm.ptr, i64) -> i64
    %badbits = arith.constant 192 : i64
    %b = arith.andi %s, %badbits : i64
    %ok = arith.cmpi eq, %b, %c0 : i64
    %eio = arith.constant -5 : i64
    %r = arith.select %ok, %c0, %eio : i64
    return %r : i64
  }

  //===-- submission ----------------------------------------------------===//

  // kind 1: asynchronous (queue callback), kind 2: vq_call waiter;
  // premapped 1: sg holds device addresses.
  func.func private @submit_kind(%q: !llvm.ptr, %sg: !llvm.ptr, %nout: i64, %nin: i64, %token: i64, %kind: i64, %premapped: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1h = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %eio = arith.constant -5 : i64
    %eagain = arith.constant -11 : i64
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    %v = layout.load %q, @vq::@vdev : !llvm.ptr -> !llvm.ptr
    %null8 = llvm.mlir.zero : !llvm.ptr
    %vnull = llvm.icmp "eq" %v, %null8 : !llvm.ptr
    %failed = scf.if %vnull -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %f = func.call @virtio_failed(%v) : (!llvm.ptr) -> i1
      scf.yield %f : i1
    }
    // Frozen by a reset, or collected requests still being delivered with
    // no room left for this one: collected plus in-flight requests stay
    // below the queue size, so a later reset's collection fits the drain
    // array (one entry per head).  A callback resubmitting the request it
    // was just given (a receive buffer reposted after a reset) finds the
    // room its delivery freed by taking its entry out of the array.
    %qf = layout.load %q, @vq::@flags : !llvm.ptr -> i64
    %fz = arith.andi %qf, %c4 : i64
    %isfz = arith.cmpi ne, %fz, %c0 : i64
    %nd = layout.load %q, @vq::@drained : !llvm.ptr -> i64
    %nh = layout.load %q, @vq::@heads : !llvm.ptr -> i64
    %qsz = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %held = arith.addi %nd, %nh : i64
    %collecting = arith.cmpi ne, %nd, %c0 : i64
    %nospace = arith.cmpi uge, %held, %qsz : i64
    %pend = arith.andi %collecting, %nospace : i1
    %frozen = arith.ori %isfz, %pend : i1
    %r = scf.if %failed -> (i64) {
      scf.yield %eio : i64
    } else {
      %rr = scf.if %frozen -> (i64) {
        scf.yield %eagain : i64
      } else {
        %h = llvm.call @vring_add(%q, %sg, %nout, %nin, %premapped) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        %ok = arith.cmpi sge, %h, %c0 : i64
        scf.if %ok {
          %ab9 = layout.load %q, @vq::@token : !llvm.ptr -> !llvm.ptr
          %tp = llvm.getelementptr %ab9[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %token, %tp : i64, !llvm.ptr
          %ab10 = layout.load %q, @vq::@kind : !llvm.ptr -> !llvm.ptr
          %kp = llvm.getelementptr %ab10[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %kind, %kp : i64, !llvm.ptr
          %nh0 = layout.load %q, @vq::@heads : !llvm.ptr -> i64
          %nh1 = arith.addi %nh0, %c1h : i64
          layout.store %nh1, %q, @vq::@heads : i64, !llvm.ptr
          %h16 = arith.trunci %h : i64 to i16
          %mode = layout.load %q, @vq::@mode : !llvm.ptr -> i64
          %packed = arith.cmpi ne, %mode, %c0 : i64
          llvm.call @trace_vq_submit(%q, %h) : (!llvm.ptr, i64) -> ()
          io.vq_publish %q, %h16, %packed
        }
        %res = arith.select %ok, %c0, %h : i64
        scf.yield %res : i64
      }
      scf.yield %rr : i64
    }
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    %posted = arith.cmpi eq, %r, %c0 : i64
    scf.if %posted {
      func.call @owner_follow(%q) : (!llvm.ptr) -> ()
      func.call @poll_start(%q) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // A queue created with owner_cpu -1 moves its entry's interrupt to the
  // CPU of its first submission after DRIVER_OK, once: the CPU that uses
  // the queue takes its completions.  One acquire load per submission
  // otherwise.  The move (owner_move) neither reaps nor sleeps, so a
  // submitter holding its own lock, which its completion callback takes,
  // cannot deadlock; while an earlier vq_set_owner's vector is still being
  // retired the move waits for a later submission.
  func.func private @owner_follow(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vec = layout.load %q, @vq::@vec : !llvm.ptr -> !llvm.ptr
    %hasvec = llvm.icmp "ne" %vec, %null : !llvm.ptr
    scf.if %hasvec {
      %p = layout.load %vec, @vq_vec::@owner_pending atomic acquire : !llvm.ptr -> i64
      %pending = arith.cmpi ne, %p, %c0 : i64
      scf.if %pending {
        %v = layout.load %vec, @vq_vec::@vdev : !llvm.ptr -> !llvm.ptr
        %dok = layout.load %v, @vdev::@driver_ok : !llvm.ptr -> i64
        %rv = layout.load %vec, @vq_vec::@retire_vec atomic acquire : !llvm.ptr -> i64
        %on = arith.cmpi ne, %dok, %c0 : i64
        %idle = arith.cmpi eq, %rv, %c0 : i64
        %live = arith.andi %on, %idle : i1
        scf.if %live {
          %pp = layout.addr %vec, @vq_vec::@owner_pending : !llvm.ptr
          %x = llvm.cmpxchg %pp, %c1, %c0 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
          scf.if %won {
            %cpu = llvm.call @cpu_id() : () -> i64
            %own = layout.load %vec, @vq_vec::@cpu : !llvm.ptr -> i64
            %other = arith.cmpi ne, %cpu, %own : i64
            scf.if %other {
              %rc = func.call @owner_move(%vec, %cpu) : (!llvm.ptr, i64) -> i64
            }
          }
        }
      }
    }
    return
  }

  func.func @vq_submit(%q: !llvm.ptr, %sg: !llvm.ptr, %nout: i64, %nin: i64, %token: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = func.call @submit_kind(%q, %sg, %nout, %nin, %token, %c1, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // The decision (event suppression, io.vq_kick) under the queue lock, the
  // doorbell after it is dropped: the notify write is an MMIO exit to the
  // host, and holding the lock (interrupts off) across it would stall the
  // queue's other submitters and its reaper for that long (Linux
  // virtqueue_kick_prepare under the driver's lock, virtqueue_notify
  // outside it).  The notify register only names the queue, so doorbells
  // of concurrent kickers need no order among themselves.
  func.func @vq_kick(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    %shut = func.call @closed(%q) : (!llvm.ptr) -> i1
    %need = scf.if %shut -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %mode = layout.load %q, @vq::@mode : !llvm.ptr -> i64
      %packed = arith.cmpi ne, %mode, %c0 : i64
      %n = io.vq_kick %q, %packed
      scf.yield %n : i1
    }
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %need {
      %np = layout.load %q, @vq::@notify : !llvm.ptr -> !llvm.ptr
      %idx = layout.load %q, @vq::@index : !llvm.ptr -> i64
      %i16 = arith.trunci %idx : i64 to i16
      native.mmio_store %np, %i16 : i16
      %db = layout.addr %q, @vq::@doorbells : !llvm.ptr
      %o = llvm.atomicrmw add %db, %c1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    }
    return
  }

  //===-- completion ----------------------------------------------------===//

  // Takes up to VQ_REAP_BATCH used elements off q's ring under one hold of
  // the queue lock into out (@vq_used[VQ_REAP_BATCH]) and clears their
  // in-flight entries; returns how many.  An element whose head was not in
  // flight gets kind 0 (counted here, reported by reap_batch).
  func.func private @reap_take(%q: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %max = layout.constant @VQ_REAP_BATCH
    %usz = layout.size @vq_used
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    %mode = layout.load %q, @vq::@mode : !llvm.ptr -> i64
    %packed = arith.cmpi ne, %mode, %c0 : i64
    %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %kinds = layout.load %q, @vq::@kind : !llvm.ptr -> !llvm.ptr
    %toks = layout.load %q, @vq::@token : !llvm.ptr -> !llvm.ptr
    %rels = layout.load %q, @vq::@rel : !llvm.ptr -> !llvm.ptr
    %rsz = layout.size @vq_rel
    %null = llvm.mlir.zero : !llvm.ptr
    %taken = scf.while (%k = %c0) : (i64) -> i64 {
      %room = arith.cmpi ult, %k, %max : i64
      %next:2 = scf.if %room -> (i64, i1) {
        %head, %len32, %ok = io.vq_reap %q, %packed
        %k1 = scf.if %ok -> (i64) {
          %h64 = arith.extui %head : i16 to i64
          %len = arith.extui %len32 : i32 to i64
          llvm.call @trace_vq_complete(%q, %h64, %len) : (!llvm.ptr, i64, i64) -> ()
          %inrange = arith.cmpi ult, %h64, %n : i64
          %kind, %tok, %rf, %rc = scf.if %inrange -> (i64, i64, !llvm.ptr, !llvm.ptr) {
            %kp = llvm.getelementptr %kinds[%h64] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %kv = llvm.load %kp : !llvm.ptr -> i64
            %tp = llvm.getelementptr %toks[%h64] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %tv = llvm.load %tp : !llvm.ptr -> i64
            %ro = arith.muli %h64, %rsz : i64
            %rp = llvm.getelementptr %rels[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %fv = layout.load %rp, @vq_rel::@fn : !llvm.ptr -> !llvm.ptr
            %cv = layout.load %rp, @vq_rel::@ctx : !llvm.ptr -> !llvm.ptr
            llvm.store %c0, %kp : i64, !llvm.ptr
            llvm.store %c0, %tp : i64, !llvm.ptr
            scf.yield %kv, %tv, %fv, %cv : i64, i64, !llvm.ptr, !llvm.ptr
          } else {
            scf.yield %c0, %c0, %null, %null : i64, i64, !llvm.ptr, !llvm.ptr
          }
          %nokind = arith.cmpi eq, %kind, %c0 : i64
          scf.if %nokind {
            %bo = layout.load %q, @vq::@bad_ids : !llvm.ptr -> i64
            %bn = arith.addi %bo, %c1 : i64
            layout.store %bn, %q, @vq::@bad_ids : i64, !llvm.ptr
          } else {
            %ho = layout.load %q, @vq::@heads : !llvm.ptr -> i64
            %hn = arith.subi %ho, %c1 : i64
            layout.store %hn, %q, @vq::@heads : i64, !llvm.ptr
          }
          %o = arith.muli %k, %usz : i64
          %e = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %kind, %e, @vq_used::@kind : i64, !llvm.ptr
          layout.store %tok, %e, @vq_used::@token : i64, !llvm.ptr
          layout.store %len, %e, @vq_used::@len : i64, !llvm.ptr
          layout.store %rf, %e, @vq_used::@rel : !llvm.ptr, !llvm.ptr
          layout.store %rc, %e, @vq_used::@rel_ctx : !llvm.ptr, !llvm.ptr
          %kk = arith.addi %k, %c1 : i64
          scf.yield %kk : i64
        } else {
          scf.yield %k : i64
        }
        scf.yield %k1, %ok : i64, i1
      } else {
        scf.yield %k, %false : i64, i1
      }
      scf.condition(%next#1) %next#0 : i64
    } do {
    ^bb0(%k: i64):
      scf.yield %k : i64
    }
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    return %taken : i64
  }

  // Delivers one completion; `len` is the used length or a negative errno.
  // A cancelled request (kind 3) goes to its release function instead of
  // the consumer (vq_cancel); its chain is already unmapped.
  func.func private @complete(%q: !llvm.ptr, %kind: i64, %token: i64, %len: i64, %rel: !llvm.ptr, %rctx: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %bo14 = layout.load %q, @vq::@completions : !llvm.ptr -> i64
    %bn14 = arith.addi %bo14, %c1 : i64
    layout.store %bn14, %q, @vq::@completions : i64, !llvm.ptr
    %gone = arith.cmpi eq, %kind, %c3 : i64
    scf.if %gone {
      %cp = layout.addr %q, @vq::@cancelled : !llvm.ptr
      %co = llvm.atomicrmw sub %cp, %c1 acq_rel : !llvm.ptr, i64
      llvm.call %rel(%rctx, %token, %len) : !llvm.ptr, (!llvm.ptr, i64, i64) -> ()
    }
    %async = arith.cmpi eq, %kind, %c1 : i64
    scf.if %async {
      %cb = layout.load %q, @vq::@cb : !llvm.ptr -> !llvm.ptr
      %ctx = layout.load %q, @vq::@ctx : !llvm.ptr -> !llvm.ptr
      llvm.call %cb(%ctx, %token, %len) : !llvm.ptr, (!llvm.ptr, i64, i64) -> ()
    }
    %sync = arith.cmpi eq, %kind, %c2 : i64
    scf.if %sync {
      %w = llvm.inttoptr %token : i64 to !llvm.ptr
      func.call @vq_waiter_complete(%w, %len) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Consumes every used element (caller holds the reaping flag): batches of
  // up to VQ_REAP_BATCH taken under one lock hold (reap_take), dispatched
  // without the lock, until a batch comes back short.  One lock round trip
  // per batch instead of per element; the batch lives on the stack
  // (VQ_REAP_BATCH * 40 bytes).  Returns the completions delivered.
  func.func private @reap_batch(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %max = layout.constant @VQ_REAP_BATCH
    %usz = layout.size @vq_used
    %bytes = arith.muli %max, %usz : i64
    %arr = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %total = scf.while (%t = %c0, %go = %true) : (i64, i1) -> i64 {
      scf.condition(%go) %t : i64
    } do {
    ^bb0(%t1: i64):
      // The reaping flag makes this the only consumer, so an empty used
      // ring is seen without the queue lock: an idle poll window costs a
      // load, not a lock round trip contending with the submitters.
      %pend = llvm.call @vring_used_pending(%q) : (!llvm.ptr) -> i1
      %n = scf.if %pend -> (i64) {
        %x = func.call @reap_take(%q, %arr) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %d = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %o = arith.muli %i, %usz : i64
        %e = llvm.getelementptr %arr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %kind = layout.load %e, @vq_used::@kind : !llvm.ptr -> i64
        %live = arith.cmpi ne, %kind, %c0 : i64
        %a = scf.if %live -> (i64) {
          %tok = layout.load %e, @vq_used::@token : !llvm.ptr -> i64
          %len = layout.load %e, @vq_used::@len : !llvm.ptr -> i64
          %rel = layout.load %e, @vq_used::@rel : !llvm.ptr -> !llvm.ptr
          %rctx = layout.load %e, @vq_used::@rel_ctx : !llvm.ptr -> !llvm.ptr
          func.call @complete(%q, %kind, %tok, %len, %rel, %rctx) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
          %a1 = arith.addi %acc, %c1 : i64
          scf.yield %a1 : i64
        } else {
          %m = llvm.mlir.addressof @msg_badid : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          %idx = layout.load %q, @vq::@index : !llvm.ptr -> i64
          llvm.call @putu64(%idx) : (i64) -> ()
          %nl = arith.constant 10 : i8
          llvm.call @putc(%nl) : (i8) -> ()
          scf.yield %acc : i64
        }
        scf.yield %a : i64
      }
      %t2 = arith.addi %t1, %d : i64
      %full = arith.cmpi eq, %n, %max : i64
      scf.yield %t2, %full : i64, i1
    }
    return %total : i64
  }

  // Reaps every pending completion and re-arms the queue's interrupt
  // (unless the queue is in poll mode).
  // Returns the number of completions delivered by this call (0 when
  // another reaper is active, which re-checks after it lets go, or the
  // queue is closed).
  func.func @vq_reap(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %total = scf.while (%t = %c0) : (i64) -> i64 {
      %mine = func.call @reap_try_open(%q) : (!llvm.ptr) -> i1
      %r:2 = scf.if %mine -> (i64, i1) {
        %n = func.call @reap_batch(%q) : (!llvm.ptr) -> i64
        // A queue in poll mode keeps its interrupt suppressed: its poll
        // round re-arms it (unpoll).
        %pm = layout.load %q, @vq::@polled atomic monotonic : !llvm.ptr -> i64
        %free = arith.cmpi eq, %pm, %c0 : i64
        scf.if %free {
          %p = llvm.call @vring_enable_cb(%q) : (!llvm.ptr) -> i1
        }
        func.call @reap_release(%q) : (!llvm.ptr) -> ()
        %again = llvm.call @vring_used_pending(%q) : (!llvm.ptr) -> i1
        %t1 = arith.addi %t, %n : i64
        scf.yield %t1, %again : i64, i1
      } else {
        scf.yield %t, %false : i64, i1
      }
      scf.condition(%r#1) %r#0 : i64
    } do {
    ^bb0(%t2: i64):
      scf.yield %t2 : i64
    }
    return %total : i64
  }

  //===-- completion polling (spec §8.3) --------------------------------===//

  // Reaps every queue of vec in poll mode (@vq::@polled); the completions
  // delivered.  Each queue is reaped with interrupts disabled, so its
  // callbacks run as they do in vec_irq; the caller stays preemptible
  // between queues.
  func.func private @reap_polled(%vec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %first = layout.load %vec, @vq_vec::@queues atomic acquire : !llvm.ptr -> !llvm.ptr
    %out:2 = scf.while (%q = %first, %t = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.condition(%more) %q, %t : !llvm.ptr, i64
    } do {
    ^bb0(%q1: !llvm.ptr, %t1: i64):
      %fl = native.irq_save
      %mine = func.call @reap_try_open(%q1) : (!llvm.ptr) -> i1
      %n = scf.if %mine -> (i64) {
        %p = layout.load %q1, @vq::@polled atomic monotonic : !llvm.ptr -> i64
        %held = arith.cmpi ne, %p, %c0 : i64
        %k = scf.if %held -> (i64) {
          %x = func.call @reap_batch(%q1) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        func.call @reap_release(%q1) : (!llvm.ptr) -> ()
        scf.yield %k : i64
      } else {
        scf.yield %c0 : i64
      }
      native.irq_restore %fl
      %t2 = arith.addi %t1, %n : i64
      %nx = layout.load %q1, @vq::@vec_next atomic acquire : !llvm.ptr -> !llvm.ptr
      scf.yield %nx, %t2 : !llvm.ptr, i64
    }
    return %out#1 : i64
  }

  // Runnable work competing with the caller for its CPU: tasks queued on
  // the CPU's run queue plus items on its deque (sched/eevdf.mlir,
  // sched/distribute.mlir).  O(1).
  func.func private @cpu_load() -> i64 {
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %n = func.call @sched_queued(%rq) : (!llvm.ptr) -> i64
    %dq = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %k = llvm.call @deque_size(%dq) : (!llvm.ptr) -> i64
    %r = arith.addi %n, %k : i64
    return %r : i64
  }

  // Adaptive poll budget (spec §8.3).  On a CPU without other runnable
  // work (load 0): doubled after a window that found work, halved after an
  // empty one.  With `load` other runnable tasks the budget never grows: it
  // is divided by load + 1 after a window that found work and by
  // 2 (load + 1) after an empty one, so polling yields the CPU to competing
  // work the more of it there is.  Within [VQ_POLL_MIN_NS, VQ_POLL_MAX_NS].
  // O(1).
  func.func @virtio_poll_budget_next(%budget: i64, %found: i1, %load: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %lo = layout.constant @VQ_POLL_MIN_NS
    %hi = layout.constant @VQ_POLL_MAX_NS
    %up0 = arith.muli %budget, %c2 : i64
    %up = arith.minui %up0, %hi : i64
    %dn0 = arith.divui %budget, %c2 : i64
    %dn = arith.maxui %dn0, %lo : i64
    %alone = arith.select %found, %up, %dn : i64
    %l1 = arith.addi %load, %c1 : i64
    %d2 = arith.muli %l1, %c2 : i64
    %div = arith.select %found, %l1, %d2 : i64
    %sh0 = arith.divui %budget, %div : i64
    %sh1 = arith.minui %sh0, %hi : i64
    %shared = arith.maxui %sh1, %lo : i64
    %idle = arith.cmpi eq, %load, %c0 : i64
    %r = arith.select %idle, %alone, %shared : i64
    return %r : i64
  }

  // MSI-X handler of one table entry (interrupt context, interrupts off).
  // Entry 0 first runs the configuration-change callback.  With the
  // entry's poll task running (poll_main), every queue the entry serves
  // whose reaping flag is free is put in poll mode (@vq::@polled, its
  // device interrupts suppressed), reaped once, and a poll round is
  // requested (poll_state 0 -> 1, the task woken); the polling itself runs
  // in the task, preemptible, never here.  Without a poll task (no
  // submission from task context yet, or its spawn failed) each queue is
  // reaped and re-armed (vq_reap).  Cost: O(queues on the entry) plus the
  // completions.
  func.func private @vec_irq(%vec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %ip = layout.addr %vec, @vq_vec::@irqs : !llvm.ptr
    %io = llvm.atomicrmw add %ip, %c1 monotonic : !llvm.ptr, i64
    %cpu = llvm.call @cpu_id() : () -> i64
    layout.store %cpu, %vec, @vq_vec::@irq_cpu : i64, !llvm.ptr
    %cfg = layout.load %vec, @vq_vec::@config : !llvm.ptr -> i64
    %iscfg = arith.cmpi ne, %cfg, %c0 : i64
    scf.if %iscfg {
      %v = layout.load %vec, @vq_vec::@vdev : !llvm.ptr -> !llvm.ptr
      %cb = layout.load %v, @vdev::@cfg_cb atomic acquire : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %cb, %null : !llvm.ptr
      scf.if %some {
        %ctx = layout.load %v, @vdev::@cfg_ctx : !llvm.ptr -> !llvm.ptr
        llvm.call %cb(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
      }
    }
    %task = layout.load %vec, @vq_vec::@poll_task atomic acquire : !llvm.ptr -> !llvm.ptr
    %hast = llvm.icmp "ne" %task, %null : !llvm.ptr
    %st = layout.load %vec, @vq_vec::@poll_stop atomic acquire : !llvm.ptr -> i64
    %live = arith.cmpi eq, %st, %c0 : i64
    %poll = arith.andi %hast, %live : i1
    %first = layout.load %vec, @vq_vec::@queues atomic acquire : !llvm.ptr -> !llvm.ptr
    %take:2 = scf.while (%q = %first, %any = %false) : (!llvm.ptr, i1) -> (!llvm.ptr, i1) {
      %more = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.condition(%more) %q, %any : !llvm.ptr, i1
    } do {
    ^bb0(%q1: !llvm.ptr, %a1: i1):
      %got = scf.if %poll -> (i1) {
        %mine = func.call @reap_try_open(%q1) : (!llvm.ptr) -> i1
        scf.if %mine {
          layout.store %c1, %q1, @vq::@polled atomic monotonic : i64, !llvm.ptr
          llvm.call @vring_disable_cb(%q1) : (!llvm.ptr) -> ()
          %n0 = func.call @reap_batch(%q1) : (!llvm.ptr) -> i64
          func.call @reap_release(%q1) : (!llvm.ptr) -> ()
        }
        scf.yield %mine : i1
      } else {
        %n1 = func.call @vq_reap(%q1) : (!llvm.ptr) -> i64
        scf.yield %false : i1
      }
      %a2 = arith.ori %a1, %got : i1
      %nx = layout.load %q1, @vq::@vec_next atomic acquire : !llvm.ptr -> !llvm.ptr
      scf.yield %nx, %a2 : !llvm.ptr, i1
    }
    scf.if %take#1 {
      %sp = layout.addr %vec, @vq_vec::@poll_state : !llvm.ptr
      %x = llvm.cmpxchg %sp, %c0, %c1 seq_cst seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      scf.if %won {
        %pw = layout.addr %vec, @vq_vec::@poll_wait : !llvm.ptr
        work.wake %pw, %c1
      }
    }
    return
  }

  // One poll round of entry vec (its poll task; spec §8.3, the NAPI poll
  // loop run in a kernel thread as Linux threaded NAPI does, cf. Salim,
  // Olsson and Kuznetsov, "Beyond Softnet", USENIX ALS 2001, and Linux
  // commit 29863d41bb6e "net: implement threaded-able napi poll loop
  // support", 2021).  Windows of the entry's adaptive budget reap the
  // queues in poll mode (no PAUSE: KVM pause-loop exiting would deschedule
  // the vCPU); after each window the budget follows
  // virtio_poll_budget_next with the CPU's competing load and the task
  // yields (sched_yield), so other runnable work runs between windows.  The
  // round ends after VQ_POLL_EMPTY consecutive empty windows, once
  // VQ_POLL_MAX_NS have passed, or when the device is torn down.  Then the
  // round is marked over (poll_state 0) before every queue leaves poll
  // mode with its interrupt re-armed: an interrupt arriving in between
  // requests a new round.  The time spent polling is reported to the idle
  // path (haltpoll_note_poll, io/haltpoll.mlir) so it does not poll for the
  // same completions again.  Cost per window: O(queues on the entry) plus
  // the completions.
  func.func private @poll_round(%vec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %emax = layout.constant @VQ_POLL_EMPTY
    %tmax = layout.constant @VQ_POLL_MAX_NS
    %rp = layout.addr %vec, @vq_vec::@poll_rounds : !llvm.ptr
    %ro = llvm.atomicrmw add %rp, %c1 monotonic : !llvm.ptr, i64
    %b0 = layout.load %vec, @vq_vec::@budget : !llvm.ptr -> i64
    %ts = llvm.call @monotonic_ns() : () -> i64
    %stop = arith.addi %ts, %tmax : i64
    %w:3 = scf.while (%empty = %c0, %b = %b0, %spent = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %eok = arith.cmpi ult, %empty, %emax : i64
      %tn = llvm.call @monotonic_ns() : () -> i64
      %tok = arith.cmpi slt, %tn, %stop : i64
      %sv = layout.load %vec, @vq_vec::@poll_stop atomic acquire : !llvm.ptr -> i64
      %live = arith.cmpi eq, %sv, %c0 : i64
      %g0 = arith.andi %eok, %tok : i1
      %go = arith.andi %g0, %live : i1
      scf.condition(%go) %empty, %b, %spent : i64, i64, i64
    } do {
    ^bb0(%e1: i64, %b1: i64, %s1: i64):
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %end0 = arith.addi %t0, %b1 : i64
      %end = arith.minsi %end0, %stop : i64
      %found, %load, %t1 = scf.while : () -> (i1, i64, i64) {
        %k = func.call @reap_polled(%vec) : (!llvm.ptr) -> i64
        %hit = arith.cmpi ne, %k, %c0 : i64
        %runnable = func.call @cpu_load() : () -> i64
        %progress = arith.ori %k, %runnable : i64
        %idle = arith.cmpi eq, %progress, %c0 : i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %within = arith.cmpi slt, %now, %end : i64
        %again = arith.andi %idle, %within : i1
        scf.condition(%again) %hit, %runnable, %now : i1, i64, i64
      } do {
      ^bb0(%f: i1, %l: i64, %t: i64):
        scf.yield
      }
      %dt = arith.subi %t1, %t0 : i64
      %s2 = arith.addi %s1, %dt : i64
      %busy = arith.cmpi ne, %load, %c0 : i64
      %wp = layout.addr %vec, @vq_vec::@poll_windows : !llvm.ptr
      %wo = llvm.atomicrmw add %wp, %c1 monotonic : !llvm.ptr, i64
      scf.if %busy {
        %bp = layout.addr %vec, @vq_vec::@poll_busy : !llvm.ptr
        %bo = llvm.atomicrmw add %bp, %c1 monotonic : !llvm.ptr, i64
      }
      %e2p = arith.addi %e1, %c1 : i64
      %misses = arith.select %found, %c0, %e2p : i64
      %e2 = arith.select %busy, %emax, %misses : i64
      %b2 = func.call @virtio_poll_budget_next(%b1, %found, %load) : (i64, i1, i64) -> i64
      %more = arith.cmpi ult, %e2, %emax : i64
      scf.if %more {
        llvm.call @sched_yield() : () -> ()
      }
      scf.yield %e2, %b2, %s2 : i64, i64, i64
    }
    layout.store %w#1, %vec, @vq_vec::@budget : i64, !llvm.ptr
    // Round over before the queues leave poll mode (see above); the fence
    // orders it before the reads of @vq::@polled (vec_irq stores polled,
    // then compare-and-swaps poll_state).
    layout.store %c0, %vec, @vq_vec::@poll_state atomic release : i64, !llvm.ptr
    llvm.fence seq_cst
    %first = layout.load %vec, @vq_vec::@queues atomic acquire : !llvm.ptr -> !llvm.ptr
    %done = scf.while (%q0 = %first) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %q0, %null : !llvm.ptr
      scf.condition(%more) %q0 : !llvm.ptr
    } do {
    ^bb0(%q: !llvm.ptr):
      %p = layout.load %q, @vq::@polled atomic monotonic : !llvm.ptr -> i64
      %held = arith.cmpi ne, %p, %c0 : i64
      scf.if %held {
        func.call @unpoll(%q) : (!llvm.ptr) -> ()
      }
      %nx = layout.load %q, @vq::@vec_next atomic acquire : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    func.call @reap_list(%vec) : (!llvm.ptr) -> ()
    %cpu = llvm.call @cpu_id() : () -> i64
    llvm.call @haltpoll_note_poll(%cpu, %w#2) : (i64, i64) -> ()
    return
  }

  // Takes q out of poll mode: its reaping flag is taken (yielding while a
  // reaper or a reset holds it), its interrupt re-armed unless the queue
  // was closed.
  func.func private @unpoll(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    scf.while : () -> () {
      %got = func.call @reap_try(%q) : (!llvm.ptr) -> i1
      %again = arith.xori %got, %true : i1
      scf.if %again {
        llvm.call @sched_yield() : () -> ()
      }
      scf.condition(%again)
    } do {
      scf.yield
    }
    %shut = func.call @closed(%q) : (!llvm.ptr) -> i1
    layout.store %c0, %q, @vq::@polled atomic monotonic : i64, !llvm.ptr
    scf.if %shut {
    } else {
      %fl = native.irq_save
      %p = llvm.call @vring_enable_cb(%q) : (!llvm.ptr) -> i1
      native.irq_restore %fl
    }
    func.call @reap_release(%q) : (!llvm.ptr) -> ()
    return
  }

  // The poll task of entry vec (an I/O-class task, spawned by poll_start):
  // sleeps on the entry's wait object until vec_irq requests a round, runs
  // it (poll_round), and exits once the device was torn down (poll_stop).
  func.func private @poll_main(%vec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %pw = layout.addr %vec, @vq_vec::@poll_wait : !llvm.ptr
    scf.while : () -> () {
      %sv = layout.load %vec, @vq_vec::@poll_stop atomic acquire : !llvm.ptr -> i64
      %live = arith.cmpi eq, %sv, %c0 : i64
      scf.condition(%live)
    } do {
      llvm.call @wait_reset(%pw) : (!llvm.ptr) -> ()
      llvm.fence seq_cst
      %st = layout.load %vec, @vq_vec::@poll_state atomic acquire : !llvm.ptr -> i64
      %sv = layout.load %vec, @vq_vec::@poll_stop atomic acquire : !llvm.ptr -> i64
      %idle = arith.cmpi eq, %st, %c0 : i64
      %live = arith.cmpi eq, %sv, %c0 : i64
      %sleep = arith.andi %idle, %live : i1
      scf.if %sleep {
        %v = work.wait %pw
      } else {
        scf.if %live {
          func.call @poll_round(%vec) : (!llvm.ptr) -> ()
          llvm.call @sched_yield() : () -> ()
        }
      }
      scf.yield
    }
    return %c0 : i64
  }

  // Starts the poll task of q's entry, once, from vq_create or else the
  // first submission made where the caller may block (task context: a
  // spawn allocates).  One acquire load per submission otherwise.
  func.func private @poll_start(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vec = layout.load %q, @vq::@vec : !llvm.ptr -> !llvm.ptr
    %hasvec = llvm.icmp "ne" %vec, %null : !llvm.ptr
    scf.if %hasvec {
      %s = layout.load %vec, @vq_vec::@poll_started atomic acquire : !llvm.ptr -> i64
      %none = arith.cmpi eq, %s, %c0 : i64
      scf.if %none {
        %may = llvm.call @sched_may_block() : () -> i1
        scf.if %may {
          %sp = layout.addr %vec, @vq_vec::@poll_started : !llvm.ptr
          %x = llvm.cmpxchg %sp, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
          scf.if %won {
            %t = work.spawn @poll_main(%vec) io
            %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
            scf.if %ok {
              llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
              layout.store %t, %vec, @vq_vec::@poll_task atomic release : !llvm.ptr, !llvm.ptr
            }
          }
        }
      }
    }
    return
  }

  // vq_reap of every queue vec serves.
  func.func private @reap_list(%vec: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %first = layout.load %vec, @vq_vec::@queues atomic acquire : !llvm.ptr -> !llvm.ptr
    %done = scf.while (%q0 = %first) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %q0, %null : !llvm.ptr
      scf.condition(%more) %q0 : !llvm.ptr
    } do {
    ^bb0(%q: !llvm.ptr):
      %n = func.call @vq_reap(%q) : (!llvm.ptr) -> i64
      %nx = layout.load %q, @vq::@vec_next atomic acquire : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    return
  }

  //===-- synchronous requests ------------------------------------------===//

  func.func @vq_wait_unstolen(%q: !llvm.ptr, %w: !llvm.ptr, %timeout: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %res = layout.load %w, @vq_waiter::@result atomic acquire : !llvm.ptr -> i64
    %waiting = arith.cmpi eq, %res, %pending : i64
    cf.cond_br %waiting, ^wait, ^done
  ^done:
    %false = arith.constant false
    return %false : i1
  ^wait:
    %ncpu = layout.constant @MAX_CPUS
    %snap = llvm.alloca %ncpu x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @kvm_steal_snap(%snap) : (!llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %base = arith.addi %t0, %timeout : i64
    %cap = arith.constant 60000000000 : i64
    %limit = arith.maxsi %cap, %timeout : i64
    %r:2 = scf.while (%deadline = %base) : (i64) -> (i64, i1) {
      %expired = func.call @vq_wait(%q, %w, %deadline) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %next = scf.if %expired -> (i64) {
        %now = llvm.call @monotonic_ns() : () -> i64
        %wall = arith.subi %now, %t0 : i64
        %ran = llvm.call @kvm_unstolen_ns(%snap, %wall) : (!llvm.ptr, i64) -> i64
        %left = arith.subi %timeout, %ran : i64
        %room = arith.subi %limit, %wall : i64
        %rest = arith.minsi %left, %room : i64
        %more = arith.cmpi sgt, %rest, %c0 : i64
        %dl = arith.addi %now, %rest : i64
        %v = arith.select %more, %dl, %c0 : i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %again = arith.cmpi ne, %next, %c0 : i64
      scf.condition(%again) %next, %expired : i64, i1
    } do {
    ^bb0(%s1: i64, %e1: i1):
      scf.yield %s1 : i64
    }
    return %r#1 : i1
  }

  // Waiter of one request (@vq_waiter; vq_call's record lives on its
  // caller's stack, a driver may embed one in its own completion slot).
  // The completer stores the result, signals the wait object, then stores
  // `done`, its last touch: a waiter that re-arms the wait object (vq_wait)
  // and then still sees the result pending is woken by the signal that
  // follows, and the record may be reused or freed once `done` is set
  // (vq_waiter_result).
  func.func @vq_waiter_init(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %pending = arith.constant -9223372036854775808 : i64
    // @vq_waiter::@wait is at offset 0: the record is its wait object.
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    layout.store %pending, %w, @vq_waiter::@result : i64, !llvm.ptr
    layout.store %c0, %w, @vq_waiter::@done : i64, !llvm.ptr
    return
  }

  func.func @vq_waiter_complete(%w: !llvm.ptr, %v: i64) {
    %c1 = arith.constant 1 : i64
    layout.store %v, %w, @vq_waiter::@result atomic release : i64, !llvm.ptr
    work.wake %w, %v
    layout.store %c1, %w, @vq_waiter::@done atomic release : i64, !llvm.ptr
    return
  }

  // Spins until the completer is done with w; returns the result.
  func.func @vq_waiter_result(%w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    scf.while : () -> () {
      %d = layout.load %w, @vq_waiter::@done atomic acquire : !llvm.ptr -> i64
      %busy = arith.cmpi eq, %d, %c0 : i64
      scf.condition(%busy)
    } do {
      native.pause
      scf.yield
    }
    %r = layout.load %w, @vq_waiter::@result atomic acquire : !llvm.ptr -> i64
    return %r : i64
  }

  func.func private @waiter_timeout_fire(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  // Waits until w's request on q completed or `deadline` (monotonic ns)
  // passed: asleep on w with a timer at the deadline when the caller may
  // block and q has a vector, else polling q (vq_reap).  Returns true when
  // the result is still pending (the request stays posted).  The timer is
  // cancelled before returning (timer_cancel waits for a running callback).
  func.func @vq_wait(%q: !llvm.ptr, %w: !llvm.ptr, %deadline: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %true = arith.constant true
    %false = arith.constant false
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    %r0 = layout.load %w, @vq_waiter::@result atomic acquire : !llvm.ptr -> i64
    %waiting = arith.cmpi eq, %r0, %pending : i64
    %expired = scf.if %waiting -> (i1) {
      %may = llvm.call @sched_may_block() : () -> i1
      %vn = func.call @vector_of(%q) : (!llvm.ptr) -> i64
      %hasvec = arith.cmpi ne, %vn, %c0 : i64
      %canblock = arith.andi %may, %hasvec : i1
      %t = layout.addr %w, @vq_waiter::@timer : !llvm.ptr
      %armed = scf.if %canblock -> (i1) {
        %tfp = work.fn_addr @waiter_timeout_fire
        llvm.call @timer_init(%t, %tfp, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        %ok = llvm.call @timer_add(%t, %deadline) : (!llvm.ptr, i64) -> i1
        scf.yield %ok : i1
      } else {
        scf.yield %false : i1
      }
      scf.if %armed {
        %wv = work.wait %w
        %cancelled = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
      } else {
        scf.while : () -> () {
          %res = layout.load %w, @vq_waiter::@result atomic acquire : !llvm.ptr -> i64
          %still = arith.cmpi eq, %res, %pending : i64
          %now = llvm.call @monotonic_ns() : () -> i64
          %over = arith.cmpi sgt, %now, %deadline : i64
          %nover = arith.xori %over, %true : i1
          %cont = arith.andi %still, %nover : i1
          scf.condition(%cont)
        } do {
          %n = func.call @vq_reap(%q) : (!llvm.ptr) -> i64
          native.pause
          scf.yield
        }
      }
      %res = layout.load %w, @vq_waiter::@result atomic acquire : !llvm.ptr -> i64
      %e = arith.cmpi eq, %res, %pending : i64
      scf.yield %e : i1
    } else {
      scf.yield %false : i1
    }
    return %expired : i1
  }

  func.func @vq_call(%q: !llvm.ptr, %sg: !llvm.ptr, %nout: i64, %nin: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @call_kind(%q, %sg, %nout, %nin, %timeout, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // vq_call of premapped elements.  With a release function the caller
  // gives up at the timeout instead of recovering the queue: the request is
  // cancelled (vq_cancel) and -ECANCELED returned at once;
  // release(rctx, token, len) then runs exactly once, when the late
  // completion arrives or a reset collects the request, and the caller
  // keeps its premapped buffers until then.  A request that completed
  // before it could be cancelled returns its result as usual (release
  // never runs).  A queue with another cancelled request still outstanding
  // is stuck: it is recovered (vq_recover), which releases both; so is one
  // whose device reports DEVICE_NEEDS_RESET.  A null
  // release recovers the queue at the timeout, as vq_call does.
  func.func @vq_call_dma(%q: !llvm.ptr, %dsg: !llvm.ptr, %nout: i64, %nin: i64, %timeout: i64, %rel: !llvm.ptr, %rctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = func.call @call_kind(%q, %dsg, %nout, %nin, %timeout, %c1, %rel, %rctx) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // Whether q's device reports DEVICE_NEEDS_RESET (status bit 64, §2.1.2:
  // it entered an error state, e.g. a DMA fault, which only a device reset
  // clears).  False for a detached queue.
  func.func private @needs_reset(%q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %v = layout.load %q, @vq::@vdev : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %vnull = llvm.icmp "eq" %v, %null : !llvm.ptr
    %r = scf.if %vnull -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %reg = layout.offset @virtio_common_cfg::@device_status
      %st = func.call @cc_r8(%v, %reg) : (!llvm.ptr, i64) -> i64
      %b = arith.andi %st, %c64 : i64
      %x = arith.cmpi ne, %b, %c0 : i64
      scf.yield %x : i1
    }
    return %r : i1
  }

  // Recovery of a queue whose request timed out: the queue alone (vq_reset)
  // when the device negotiated VIRTIO_F_RING_RESET and does not report
  // DEVICE_NEEDS_RESET, else the device (virtio_reset); a detached queue
  // completes its requests itself (fail_all).  Every request in flight on
  // q when it began completes.
  func.func private @vq_recover(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c40 = arith.constant 40 : i64
    %c1 = arith.constant 1 : i64
    %v = layout.load %q, @vq::@vdev : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %vnull = llvm.icmp "eq" %v, %null : !llvm.ptr
    %r = scf.if %vnull -> (i64) {
      func.call @fail_all(%q) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %f = layout.load %v, @vdev::@features : !llvm.ptr -> i64
      %fb = arith.shrui %f, %c40 : i64
      %rb = arith.andi %fb, %c1 : i64
      %qr0 = arith.cmpi ne, %rb, %c0 : i64
      %broken = func.call @needs_reset(%q) : (!llvm.ptr) -> i1
      %t = arith.constant true
      %ok = arith.xori %broken, %t : i1
      %qr = arith.andi %qr0, %ok : i1
      %x = scf.if %qr -> (i64) {
        %y = func.call @vq_reset(%q) : (!llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        %y = func.call @virtio_reset(%v) : (!llvm.ptr) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @call_kind(%q: !llvm.ptr, %sg: !llvm.ptr, %nout: i64, %nin: i64, %timeout: i64, %premapped: i64, %rel: !llvm.ptr, %rctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %wsz = layout.size @vq_waiter
    %w = llvm.alloca %wsz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @vq_waiter_init(%w) : (!llvm.ptr) -> ()
    %wi = llvm.ptrtoint %w : !llvm.ptr to i64
    %s = func.call @submit_kind(%q, %sg, %nout, %nin, %wi, %c2, %premapped) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %posted = arith.cmpi eq, %s, %c0 : i64
    %r = scf.if %posted -> (i64) {
      func.call @vq_kick(%q) : (!llvm.ptr) -> ()
      %expired = func.call @vq_wait_unstolen(%q, %w, %timeout) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %null17 = llvm.mlir.zero : !llvm.ptr
      %canrel = llvm.icmp "ne" %rel, %null17 : !llvm.ptr
      %giveup = arith.andi %expired, %canrel : i1
      // The caller gives up: detach the waiter (vq_cancel).  False when
      // the completion is already being delivered.
      %gone = scf.if %giveup -> (i1) {
        %c = func.call @vq_cancel(%q, %wi, %rel, %rctx) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i1
        scf.yield %c : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %recover = scf.if %gone -> (i1) {
        // Another abandoned request still outstanding, or a device in an
        // error state: the queue is stuck.
        %n = layout.load %q, @vq::@cancelled atomic acquire : !llvm.ptr -> i64
        %stuck = arith.cmpi ugt, %n, %c1 : i64
        %broken = func.call @needs_reset(%q) : (!llvm.ptr) -> i1
        %x = arith.ori %stuck, %broken : i1
        scf.yield %x : i1
      } else {
        %t = arith.constant true
        %rescue = arith.xori %canrel, %t : i1
        %y = arith.andi %expired, %rescue : i1
        scf.yield %y : i1
      }
      // Every outcome of the recovery means it collected the request:
      // 0 (it completes with -ETIMEDOUT) or -EIO (the device failed; it
      // completes with -EIO).  No outcome leaves it in the ring, so the
      // wait below ends.
      scf.if %recover {
        %rr = func.call @vq_recover(%q) : (!llvm.ptr) -> i64
      }
      %res = scf.if %gone -> (i64) {
        %ecanceled = arith.constant -125 : i64
        scf.yield %ecanceled : i64
      } else {
        // The completion (device, reset, or a reaper finishing on another
        // CPU) sets `done` last.
        %x = func.call @vq_waiter_result(%w) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %s : i64
    }
    return %r : i64
  }

  // One request of an optional device-readable buffer `out` (olen bytes,
  // none when 0) and an optional device-writable buffer `in` (ilen bytes),
  // through vq_call.  The used length, -EIO when the device wrote fewer
  // than `min_used` bytes, or vq_call's error.
  func.func @vq_request(%q: !llvm.ptr, %out: !llvm.ptr, %olen: i64, %in: !llvm.ptr, %ilen: i64, %min: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %eio = arith.constant -5 : i64
    %esz = layout.size @sg
    %bytes = arith.muli %esz, %c2 : i64
    %sg = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hasout = arith.cmpi ne, %olen, %c0 : i64
    %hasin = arith.cmpi ne, %ilen, %c0 : i64
    %nout = arith.select %hasout, %c1, %c0 : i64
    %nin = arith.select %hasin, %c1, %c0 : i64
    scf.if %hasout {
      func.call @sg_set(%sg, %c0, %out, %olen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    scf.if %hasin {
      func.call @sg_set(%sg, %nout, %in, %ilen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %r = func.call @vq_call(%q, %sg, %nout, %nin, %timeout) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi sge, %r, %c0 : i64
    %few = arith.cmpi slt, %r, %min : i64
    %short = arith.andi %ok, %few : i1
    %res = arith.select %short, %eio, %r : i64
    return %res : i64
  }

  // Device status code -> 0 or a negative errno through the driver's table
  // errnos[0..n) (entry 0 is OK, so 0); a code outside it is -EIO.
  func.func @virtio_status_errno(%status: i64, %errnos: !llvm.ptr, %n: i64) -> i64 {
    %eio = arith.constant -5 : i64
    %known = arith.cmpi ult, %status, %n : i64
    %r = scf.if %known -> (i64) {
      %p = llvm.getelementptr %errnos[%status] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %e = llvm.load %p : !llvm.ptr -> i64
      scf.yield %e : i64
    } else {
      scf.yield %eio : i64
    }
    return %r : i64
  }

  // Posts one buffer (n_out = 1 device-readable, else device-writable) as
  // an asynchronous request whose token is the buffer's address, and kicks
  // the queue when it was accepted.  0 or vq_submit's error.
  func.func private @post(%q: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %nout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %esz = layout.size @sg
    %sg = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%sg, %c0, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %nin = arith.subi %c1, %nout : i64
    %tok = llvm.ptrtoint %buf : !llvm.ptr to i64
    %r = func.call @vq_submit(%q, %sg, %nout, %nin, %tok) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      func.call @vq_kick(%q) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  func.func @vq_post_in(%q: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @post(%q, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func @vq_post_out(%q: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = func.call @post(%q, %buf, %len, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  //===-- consumer cancel (spec §42.8) ----------------------------------===//

  // Marks the first request of q with this token, asynchronous (kind 1) or
  // a waiter (kind 2), in flight or collected by a reset and not yet
  // delivered, as cancelled (kind 3) with release/rctx; true when found.
  // q's lock held.
  func.func private @cancel_in(%q: !llvm.ptr, %token: i64, %rel: !llvm.ptr, %rctx: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %false = arith.constant false
    %shut = func.call @closed(%q) : (!llvm.ptr) -> i1
    // The in-flight table (gone once the ring was freed).
    %n0 = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %n = arith.select %shut, %c0, %n0 : i64
    %kinds = layout.load %q, @vq::@kind : !llvm.ptr -> !llvm.ptr
    %toks = layout.load %q, @vq::@token : !llvm.ptr -> !llvm.ptr
    %rels = layout.load %q, @vq::@rel : !llvm.ptr -> !llvm.ptr
    %rsz = layout.size @vq_rel
    %hit = scf.for %h = %c0 to %n step %c1 iter_args(%f = %false) -> (i1) : i64 {
      %r = scf.if %f -> (i1) {
        scf.yield %f : i1
      } else {
        %kp = llvm.getelementptr %kinds[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %kp : !llvm.ptr -> i64
        %tp = llvm.getelementptr %toks[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %t = llvm.load %tp : !llvm.ptr -> i64
        %k1 = arith.cmpi eq, %k, %c1 : i64
        %k2 = arith.cmpi eq, %k, %c2 : i64
        %live = arith.ori %k1, %k2 : i1
        %same = arith.cmpi eq, %t, %token : i64
        %m = arith.andi %live, %same : i1
        scf.if %m {
          llvm.store %c3, %kp : i64, !llvm.ptr
          %ro = arith.muli %h, %rsz : i64
          %rp = llvm.getelementptr %rels[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %rel, %rp, @vq_rel::@fn : !llvm.ptr, !llvm.ptr
          layout.store %rctx, %rp, @vq_rel::@ctx : !llvm.ptr, !llvm.ptr
        }
        scf.yield %m : i1
      }
      scf.yield %r : i1
    }
    // A request a reset collected and has not delivered yet.
    %nd = layout.load %q, @vq::@drained : !llvm.ptr -> i64
    %arr = layout.load %q, @vq::@drain : !llvm.ptr -> !llvm.ptr
    %esz = layout.size @vq_drained
    %any = scf.for %i = %c0 to %nd step %c1 iter_args(%f = %hit) -> (i1) : i64 {
      %r = scf.if %f -> (i1) {
        scf.yield %f : i1
      } else {
        %o = arith.muli %i, %esz : i64
        %e = llvm.getelementptr %arr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %k = layout.load %e, @vq_drained::@kind : !llvm.ptr -> i64
        %t = layout.load %e, @vq_drained::@token : !llvm.ptr -> i64
        %k1 = arith.cmpi eq, %k, %c1 : i64
        %k2 = arith.cmpi eq, %k, %c2 : i64
        %live = arith.ori %k1, %k2 : i1
        %same = arith.cmpi eq, %t, %token : i64
        %m = arith.andi %live, %same : i1
        scf.if %m {
          layout.store %c3, %e, @vq_drained::@kind : i64, !llvm.ptr
          layout.store %rel, %e, @vq_drained::@rel : !llvm.ptr, !llvm.ptr
          layout.store %rctx, %e, @vq_drained::@rel_ctx : !llvm.ptr, !llvm.ptr
        }
        scf.yield %m : i1
      }
      scf.yield %r : i1
    }
    return %any : i1
  }

  // Consumer cancel (spec §42.8: completion and cancellation are different
  // events).  The first request of q in flight (or collected by a reset and
  // not yet delivered) with this token, asynchronous or a waiter, is
  // detached from its consumer: its completion, whenever the device returns
  // it or a reset collects it, unmaps its chain and calls
  // release(rctx, token, len) exactly once instead of the queue callback or
  // the waiter.  True when such a request was found; false when none is in
  // flight (it completed: its callback or waiter has run or is running).
  // Tokens should be unique among q's requests in flight.  O(queue size)
  // under the queue lock.
  func.func @vq_cancel(%q: !llvm.ptr, %token: i64, %rel: !llvm.ptr, %rctx: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    %hit = func.call @cancel_in(%q, %token, %rel, %rctx) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i1
    scf.if %hit {
      %cp = layout.addr %q, @vq::@cancelled : !llvm.ptr
      %co = llvm.atomicrmw add %cp, %c1 acq_rel : !llvm.ptr, i64
    }
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    return %hit : i1
  }

  //===-- reset and recovery --------------------------------------------===//

  // Freezes q and moves every in-flight request into its drain array (the
  // caller holds q's reaping flag); the ring itself is left untouched for
  // the device.  The array has room: collected plus in-flight requests
  // stay below the queue size (submit_kind), at most one per head.
  func.func private @drain(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %frozen = layout.constant @VQ_FROZEN
    %esz = layout.size @vq_drained
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    %f = layout.load %q, @vq::@flags : !llvm.ptr -> i64
    %f2 = arith.ori %f, %frozen : i64
    layout.store %f2, %q, @vq::@flags : i64, !llvm.ptr
    %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %arr = layout.load %q, @vq::@drain : !llvm.ptr -> !llvm.ptr
    %start = layout.load %q, @vq::@drained : !llvm.ptr -> i64
    %count = scf.for %h = %c0 to %n step %c1 iter_args(%i = %start) -> (i64) : i64 {
      %ab18 = layout.load %q, @vq::@kind : !llvm.ptr -> !llvm.ptr
      %kp = llvm.getelementptr %ab18[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %live = arith.cmpi ne, %k, %c0 : i64
      %i2 = scf.if %live -> (i64) {
        %ab19 = layout.load %q, @vq::@token : !llvm.ptr -> !llvm.ptr
        %tp = llvm.getelementptr %ab19[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %t = llvm.load %tp : !llvm.ptr -> i64
        %o = arith.muli %i, %esz : i64
        %e = llvm.getelementptr %arr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %k, %e, @vq_drained::@kind : i64, !llvm.ptr
        layout.store %t, %e, @vq_drained::@token : i64, !llvm.ptr
        %rels = layout.load %q, @vq::@rel : !llvm.ptr -> !llvm.ptr
        %rsz = layout.size @vq_rel
        %ro = arith.muli %h, %rsz : i64
        %rp = llvm.getelementptr %rels[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rf = layout.load %rp, @vq_rel::@fn : !llvm.ptr -> !llvm.ptr
        %rc = layout.load %rp, @vq_rel::@ctx : !llvm.ptr -> !llvm.ptr
        layout.store %rf, %e, @vq_drained::@rel : !llvm.ptr, !llvm.ptr
        layout.store %rc, %e, @vq_drained::@rel_ctx : !llvm.ptr, !llvm.ptr
        llvm.store %c0, %kp : i64, !llvm.ptr
        llvm.store %c0, %tp : i64, !llvm.ptr
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      } else {
        scf.yield %i : i64
      }
      scf.yield %i2 : i64
    }
    layout.store %count, %q, @vq::@drained : i64, !llvm.ptr
    layout.store %c0, %q, @vq::@heads : i64, !llvm.ptr
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Empties q's ring and frees its indirect tables; only once no device
  // can read them (detached queue, or after the device reset completed).
  func.func private @ring_reset(%q: !llvm.ptr) {
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    llvm.call @vring_reset(%q) : (!llvm.ptr) -> ()
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @thaw(%q: !llvm.ptr) {
    %m1 = arith.constant -1 : i64
    %frozen = layout.constant @VQ_FROZEN
    %m = arith.xori %frozen, %m1 : i64
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    %f = layout.load %q, @vq::@flags : !llvm.ptr -> i64
    %f2 = arith.andi %f, %m : i64
    layout.store %f2, %q, @vq::@flags : i64, !llvm.ptr
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @reap_acquire(%q: !llvm.ptr) {
    scf.while : () -> () {
      %got = func.call @reap_try(%q) : (!llvm.ptr) -> i1
      %true = arith.constant true
      %again = arith.xori %got, %true : i1
      scf.condition(%again)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  // Completes q's collected requests, newest first: -EIO once its device
  // failed, else -ETIMEDOUT.  Each one is taken under the queue lock, so a
  // request is completed once even when several resets deliver at the same
  // time.  Stops (false) while a reset of the device is in progress: that
  // reset delivers the rest once it has stopped the device.  Stops too
  // (but true: the device's other queues go on) while q itself is being
  // reset (VDEV_QRESET with q frozen): that queue reset delivers the rest.
  // v is q's device, null for a detached queue.
  func.func private @deliver_queue(%q: !llvm.ptr, %v: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %eio = arith.constant -5 : i64
    %etimedout = arith.constant -110 : i64
    %running = layout.constant @VDEV_RUNNING
    %resetting = layout.constant @VDEV_RESETTING
    %failed = layout.constant @VDEV_FAILED
    %esz = layout.size @vq_drained
    %null20 = llvm.mlir.zero : !llvm.ptr
    %vnull = llvm.icmp "eq" %v, %null20 : !llvm.ptr
    %res:2 = scf.while (%again = %true, %open = %true) : (i1, i1) -> (i1, i1) {
      scf.condition(%again) %again, %open : i1, i1
    } do {
    ^bb0(%a: i1, %o: i1):
      %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
      %s = scf.if %vnull -> (i64) {
        scf.yield %running : i64
      } else {
        %x = layout.load %v, @vdev::@state atomic acquire : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      %devstop = arith.cmpi eq, %s, %resetting : i64
      %qreset = layout.constant @VDEV_QRESET
      %qr = arith.cmpi eq, %s, %qreset : i64
      %qf = layout.load %q, @vq::@flags : !llvm.ptr -> i64
      %frz = layout.constant @VQ_FROZEN
      %fb = arith.andi %qf, %frz : i64
      %isfz = arith.cmpi ne, %fb, %c0 : i64
      %qstop = arith.andi %qr, %isfz : i1
      %stop = arith.ori %devstop, %qstop : i1
      %go = arith.xori %stop, %true : i1
      %open1 = arith.xori %devstop, %true : i1
      %n = layout.load %q, @vq::@drained : !llvm.ptr -> i64
      %some = arith.cmpi ne, %n, %c0 : i64
      %take = arith.andi %some, %go : i1
      %k, %t, %rf, %rc = scf.if %take -> (i64, i64, !llvm.ptr, !llvm.ptr) {
        %n1 = arith.subi %n, %c1 : i64
        layout.store %n1, %q, @vq::@drained : i64, !llvm.ptr
        %arr = layout.load %q, @vq::@drain : !llvm.ptr -> !llvm.ptr
        %off = arith.muli %n1, %esz : i64
        %e = llvm.getelementptr %arr[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %k0 = layout.load %e, @vq_drained::@kind : !llvm.ptr -> i64
        %t0 = layout.load %e, @vq_drained::@token : !llvm.ptr -> i64
        %f0 = layout.load %e, @vq_drained::@rel : !llvm.ptr -> !llvm.ptr
        %x0 = layout.load %e, @vq_drained::@rel_ctx : !llvm.ptr -> !llvm.ptr
        scf.yield %k0, %t0, %f0, %x0 : i64, i64, !llvm.ptr, !llvm.ptr
      } else {
        scf.yield %c0, %c0, %null20, %null20 : i64, i64, !llvm.ptr, !llvm.ptr
      }
      func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
      scf.if %take {
        %dead = arith.cmpi eq, %s, %failed : i64
        %err = arith.select %dead, %eio, %etimedout : i64
        func.call @complete(%q, %k, %t, %err, %rf, %rc) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield %take, %open1 : i1, i1
    }
    return %res#1 : i1
  }

  // Delivers the collected requests of every queue of v (deliver_queue).
  func.func private @deliver(%v: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %nq = layout.load %v, @vdev::@nq : !llvm.ptr -> i64
    %open = scf.for %i = %c0 to %nq step %c1 iter_args(%go = %true) -> (i1) : i64 {
      %g = scf.if %go -> (i1) {
        %ab21 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
        %qp = llvm.getelementptr %ab21[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %q = llvm.load %qp : !llvm.ptr -> !llvm.ptr
        %null22 = llvm.mlir.zero : !llvm.ptr
        %qn = llvm.icmp "eq" %q, %null22 : !llvm.ptr
        %x = scf.if %qn -> (i1) {
          scf.yield %true : i1
        } else {
          %d = func.call @deliver_queue(%q, %v) : (!llvm.ptr, !llvm.ptr) -> i1
          scf.yield %d : i1
        }
        scf.yield %x : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %g : i1
    }
    return
  }

  // Detached queue (no device): collect every in-flight request, reset the
  // ring and complete them with -ETIMEDOUT.
  func.func private @fail_all(%q: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @reap_acquire(%q) : (!llvm.ptr) -> ()
    func.call @drain(%q) : (!llvm.ptr) -> ()
    func.call @ring_reset(%q) : (!llvm.ptr) -> ()
    func.call @thaw(%q) : (!llvm.ptr) -> ()
    func.call @reap_release(%q) : (!llvm.ptr) -> ()
    %d = func.call @deliver_queue(%q, %null) : (!llvm.ptr, !llvm.ptr) -> i1
    return
  }

  // Waits until no reset of v (device or queue) is in progress and returns
  // the state seen then (RUNNING or FAILED): asleep on the reset wait
  // object when the caller may sleep, else spinning.
  func.func private @reset_wait(%v: !llvm.ptr) -> i64 {
    %running = layout.constant @VDEV_RUNNING
    %failed = layout.constant @VDEV_FAILED
    %w = layout.addr %v, @vdev::@reset_wait : !llvm.ptr
    %sleep = llvm.call @sched_may_block() : () -> i1
    %s = scf.while : () -> i64 {
      %x = layout.load %v, @vdev::@state atomic acquire : !llvm.ptr -> i64
      %run = arith.cmpi eq, %x, %running : i64
      %dead = arith.cmpi eq, %x, %failed : i64
      %quiet = arith.ori %run, %dead : i1
      %t = arith.constant true
      %busy = arith.xori %quiet, %t : i1
      scf.condition(%busy) %x : i64
    } do {
    ^bb0(%y: i64):
      scf.if %sleep {
        %wv = work.wait %w
      } else {
        native.pause
      }
      scf.yield
    }
    return %s : i64
  }

  // Reports a teardown step that failed (negative errno).
  func.func private @report_err(%e: i64) {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_teardown : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %pos = arith.subi %c0, %e : i64
      llvm.call @putu64(%pos) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return
  }

  // Closes q for good (the caller holds its reaping flag): no submitter,
  // kicker or reaper touches its ring again, its vector is released and its
  // ring freed.
  func.func private @close_queue(%q: !llvm.ptr) {
    %cl = layout.constant @VQ_CLOSED
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    %f = layout.load %q, @vq::@flags : !llvm.ptr -> i64
    %f2 = arith.ori %f, %cl : i64
    layout.store %f2, %q, @vq::@flags : i64, !llvm.ptr
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    %r = llvm.call @vring_free(%q) : (!llvm.ptr) -> i64
    func.call @report_err(%r) : (i64) -> ()
    return
  }

  // The teardown of the header, after the device's reset was tried; the
  // caller holds every queue's reaping flag (their requests are collected).
  // Replaces device `old` in the live table by `new` (null removes it; old
  // null takes a free slot).  64 slots; a device beyond them is not moved
  // off an offline CPU.
  func.func private @live_set(%old: !llvm.ptr, %new: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c65 = arith.constant 65 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @live : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%g) : (!llvm.ptr) -> ()
    // Drop any earlier entry of `new` (a device re-entering DRIVER_OK).
    %want = scf.for %i = %c1 to %c65 step %c1 iter_args(%w = %old) -> (!llvm.ptr) : i64 {
      %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %e = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %dup = llvm.icmp "eq" %e, %new : !llvm.ptr
      %real = llvm.icmp "ne" %new, %z : !llvm.ptr
      %d = arith.andi %dup, %real : i1
      scf.if %d {
        llvm.store %z, %p : !llvm.ptr, !llvm.ptr
      }
      scf.yield %w : !llvm.ptr
    }
    %rep = llvm.icmp "eq" %old, %new : !llvm.ptr
    %look = arith.select %rep, %z, %old : !llvm.ptr
    %done = scf.for %i = %c1 to %c65 step %c1 iter_args(%d = %rep) -> (i1) : i64 {
      %r = scf.if %d -> (i1) {
        scf.yield %d : i1
      } else {
        %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %e = llvm.load %p : !llvm.ptr -> !llvm.ptr
        %hit = llvm.icmp "eq" %e, %look : !llvm.ptr
        scf.if %hit {
          llvm.store %new, %p : !llvm.ptr, !llvm.ptr
        }
        scf.yield %hit : i1
      }
      scf.yield %r : i1
    }
    llvm.call @spin_unlock(%g) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  // CPU hotplug (sched/hotplug.mlir, task context): every MSI-X entry of a
  // live device whose vector is on `cpu` moves to `to` with all the
  // queues it serves (vq_set_owner).  The configuration-change entry stays:
  // with no queue on it, its rare interrupt still runs on `cpu`.
  // O(devices * entries).
  func.func @virtio_cpu_offline(%cpu: i64, %to: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c65 = arith.constant 65 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @live : !llvm.ptr
    scf.for %i = %c1 to %c65 step %c1 : i64 {
      %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %v, %z : !llvm.ptr
      scf.if %has {
        %mx = layout.load %v, @vdev::@msix : !llvm.ptr -> i64
        %vecs = layout.load %v, @vdev::@vecs : !llvm.ptr -> !llvm.ptr
        %hv = llvm.icmp "ne" %vecs, %z : !llvm.ptr
        %n = arith.select %hv, %mx, %c0 : i64
        %vsz = layout.size @vq_vec
        scf.for %e = %c0 to %n step %c1 : i64 {
          %o = arith.muli %e, %vsz : i64
          %vec = llvm.getelementptr %vecs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %vc = layout.load %vec, @vq_vec::@cpu atomic acquire : !llvm.ptr -> i64
          %vn = layout.load %vec, @vq_vec::@vector atomic acquire : !llvm.ptr -> i64
          %q = layout.load %vec, @vq_vec::@queues : !llvm.ptr -> !llvm.ptr
          %here = arith.cmpi eq, %vc, %cpu : i64
          %routed = arith.cmpi ne, %vn, %c0 : i64
          %hq = llvm.icmp "ne" %q, %z : !llvm.ptr
          %a = arith.andi %here, %routed : i1
          %go = arith.andi %a, %hq : i1
          scf.if %go {
            %r = func.call @vq_set_owner(%q, %to) : (!llvm.ptr, i64) -> i64
          }
        }
      }
    }
    return
  }

  func.func private @teardown(%v: !llvm.ptr) {
    %zl = llvm.mlir.zero : !llvm.ptr
    func.call @live_set(%v, %zl) : (!llvm.ptr, !llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %false = arith.constant false
    %nl = arith.constant 10 : i8
    func.call @status_or(%v, %c128) : (!llvm.ptr, i64) -> ()
    %mf = llvm.mlir.addressof @msg_failed : !llvm.ptr
    llvm.call @puts(%mf) : (!llvm.ptr) -> ()
    %ty = layout.load %v, @vdev::@type : !llvm.ptr -> i64
    llvm.call @putu64(%ty) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %pci = layout.load %v, @vdev::@pci : !llvm.ptr -> !llvm.ptr
    llvm.call @pci_bus_master(%pci, %false) : (!llvm.ptr, i1) -> ()
    %rel = llvm.call @pci_msix_release(%pci) : (!llvm.ptr) -> i64
    func.call @report_err(%rel) : (i64) -> ()
    %nq = layout.load %v, @vdev::@nq : !llvm.ptr -> i64
    scf.for %i = %c0 to %nq step %c1 : i64 {
      %ab23 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
      %qp = llvm.getelementptr %ab23[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.load %qp : !llvm.ptr -> !llvm.ptr
      %null24 = llvm.mlir.zero : !llvm.ptr
      %qn = llvm.icmp "eq" %q, %null24 : !llvm.ptr
      scf.if %qn {
      } else {
        func.call @close_queue(%q) : (!llvm.ptr) -> ()
      }
    }
    %mx = layout.load %v, @vdev::@msix : !llvm.ptr -> i64
    scf.for %e = %c0 to %mx step %c1 : i64 {
      %vec = func.call @vec_at(%v, %e) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @unroute(%vec) : (!llvm.ptr) -> ()
      // The entry's poll task ends its round and exits.
      layout.store %c1, %vec, @vq_vec::@poll_stop atomic release : i64, !llvm.ptr
      %pw = layout.addr %vec, @vq_vec::@poll_wait : !llvm.ptr
      work.wake %pw, %c1
    }
    func.call @leave_domain(%pci) : (!llvm.ptr) -> ()
    return
  }

  // The reset proper, by the caller that moved v to RESETTING (see the
  // header).  0, or -EIO when the device is FAILED.
  func.func private @reset_owned(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %eio = arith.constant -5 : i64
    %nl = arith.constant 10 : i8
    %running = layout.constant @VDEV_RUNNING
    %failed = layout.constant @VDEV_FAILED
    %ms = llvm.mlir.addressof @msg_reset : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    %ty = layout.load %v, @vdev::@type : !llvm.ptr -> i64
    llvm.call @putu64(%ty) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %rn = layout.load %v, @vdev::@resets : !llvm.ptr -> i64
    %rn1 = arith.addi %rn, %c1 : i64
    layout.store %rn1, %v, @vdev::@resets : i64, !llvm.ptr
    %nq = layout.load %v, @vdev::@nq : !llvm.ptr -> i64
    scf.for %i = %c0 to %nq step %c1 : i64 {
      %ab25 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
      %qp = llvm.getelementptr %ab25[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.load %qp : !llvm.ptr -> !llvm.ptr
      %null26 = llvm.mlir.zero : !llvm.ptr
      %qn = llvm.icmp "eq" %q, %null26 : !llvm.ptr
      scf.if %qn {
      } else {
        func.call @reap_acquire(%q) : (!llvm.ptr) -> ()
        func.call @drain(%q) : (!llvm.ptr) -> ()
      }
    }
    %rs = func.call @device_reset(%v) : (!llvm.ptr) -> i64
    %rsok = arith.cmpi eq, %rs, %c0 : i64
    %ri = scf.if %rsok -> (i64) {
      // The device no longer touches the rings: empty them.
      scf.for %i = %c0 to %nq step %c1 : i64 {
        %ab27 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
        %qp = llvm.getelementptr %ab27[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %q = llvm.load %qp : !llvm.ptr -> !llvm.ptr
        %null28 = llvm.mlir.zero : !llvm.ptr
        %qn = llvm.icmp "eq" %q, %null28 : !llvm.ptr
        scf.if %qn {
        } else {
          func.call @ring_reset(%q) : (!llvm.ptr) -> ()
        }
      }
      func.call @status_or(%v, %c1) : (!llvm.ptr, i64) -> ()
      func.call @status_or(%v, %c2) : (!llvm.ptr, i64) -> ()
      %fo = func.call @features_ok(%v) : (!llvm.ptr) -> i64
      %fok = arith.cmpi eq, %fo, %c0 : i64
      %up = scf.if %fok -> (i64) {
        %mxr = layout.load %v, @vdev::@msix : !llvm.ptr -> i64
        %hasmxr = arith.cmpi ne, %mxr, %c0 : i64
        %cp = scf.if %hasmxr -> (i64) {
          %x = func.call @config_program(%v) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %true = arith.constant true
        %qs = scf.for %i = %c0 to %nq step %c1 iter_args(%all = %true) -> (i1) : i64 {
          %ab29 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
          %qp = llvm.getelementptr %ab29[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %q = llvm.load %qp : !llvm.ptr -> !llvm.ptr
          %null30 = llvm.mlir.zero : !llvm.ptr
          %qn = llvm.icmp "eq" %q, %null30 : !llvm.ptr
          %a = scf.if %qn -> (i1) {
            scf.yield %all : i1
          } else {
            %ok = func.call @program_queue(%v, %q) : (!llvm.ptr, !llvm.ptr) -> i1
            %p = llvm.call @vring_enable_cb(%q) : (!llvm.ptr) -> i1
            %a1 = arith.andi %all, %ok : i1
            scf.yield %a1 : i1
          }
          scf.yield %a : i1
        }
        %cok = arith.cmpi eq, %cp, %c0 : i64
        %good = arith.andi %cok, %qs : i1
        %dok = layout.load %v, @vdev::@driver_ok : !llvm.ptr -> i64
        %was = arith.cmpi ne, %dok, %c0 : i64
        %live = arith.andi %good, %was : i1
        scf.if %live {
          func.call @status_or(%v, %c4) : (!llvm.ptr, i64) -> ()
        }
        %res = arith.select %good, %c0, %eio : i64
        scf.yield %res : i64
      } else {
        scf.yield %fo : i64
      }
      scf.yield %up : i64
    } else {
      scf.yield %rs : i64
    }
    // A device that could not be brought back is torn down (it may still
    // run: bus mastering goes off first).
    %bad = arith.cmpi ne, %ri, %c0 : i64
    scf.if %bad {
      func.call @teardown(%v) : (!llvm.ptr) -> ()
    }
    // Leave RESETTING before the queues reopen: a request submitted from
    // now on is not one this reset collected.
    %state = arith.select %bad, %failed, %running : i64
    layout.store %state, %v, @vdev::@state atomic release : i64, !llvm.ptr
    %w = layout.addr %v, @vdev::@reset_wait : !llvm.ptr
    work.wake %w, %state
    scf.for %i = %c0 to %nq step %c1 : i64 {
      %ab31 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
      %qp = llvm.getelementptr %ab31[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.load %qp : !llvm.ptr -> !llvm.ptr
      %null32 = llvm.mlir.zero : !llvm.ptr
      %qn = llvm.icmp "eq" %q, %null32 : !llvm.ptr
      scf.if %qn {
      } else {
        func.call @thaw(%q) : (!llvm.ptr) -> ()
        func.call @reap_release(%q) : (!llvm.ptr) -> ()
      }
    }
    func.call @deliver(%v) : (!llvm.ptr) -> ()
    %res = arith.select %bad, %eio, %c0 : i64
    return %res : i64
  }

  // Moves v from RUNNING to `resetting` (VDEV_RESETTING, or VDEV_QRESET
  // for a queue reset); true when this caller did.  The wait object is
  // re-armed at once, preemption off: a caller that sees the new state
  // before the re-arm finds the previous reset's signal and spins only for
  // these instructions.
  func.func private @reset_take(%v: !llvm.ptr, %resetting: i64) -> i1 {
    %running = layout.constant @VDEV_RUNNING
    %sp = layout.addr %v, @vdev::@state : !llvm.ptr
    %w = layout.addr %v, @vdev::@reset_wait : !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    %x = llvm.cmpxchg %sp, %running, %resetting acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    scf.if %won {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    }
    llvm.call @preempt_enable() : () -> ()
    return %won : i1
  }

  // Device recovery (see the header): 0, or -EIO when the device could not
  // be brought back or had failed before.
  func.func @virtio_reset(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %true = arith.constant true
    %false = arith.constant false
    %running = layout.constant @VDEV_RUNNING
    %resetting = layout.constant @VDEV_RESETTING
    %failed = layout.constant @VDEV_FAILED
    %out:2 = scf.while (%done = %false, %res = %c0) : (i1, i64) -> (i1, i64) {
      %more = arith.xori %done, %true : i1
      scf.condition(%more) %done, %res : i1, i64
    } do {
    ^bb0(%d: i1, %r0: i64):
      %s = layout.load %v, @vdev::@state atomic acquire : !llvm.ptr -> i64
      %idle = arith.cmpi eq, %s, %running : i64
      %qreset = layout.constant @VDEV_QRESET
      %qbusy = arith.cmpi eq, %s, %qreset : i64
      %step:2 = scf.if %idle -> (i1, i64) {
        %won = func.call @reset_take(%v, %resetting) : (!llvm.ptr, i64) -> i1
        %y = scf.if %won -> (i64) {
          %z = func.call @reset_owned(%v) : (!llvm.ptr) -> i64
          scf.yield %z : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %won, %y : i1, i64
      } else {
        %r:2 = scf.if %qbusy -> (i1, i64) {
          // A queue reset collects only its queue's requests: wait for
          // it, then reset the device.
          %e = func.call @reset_wait(%v) : (!llvm.ptr) -> i64
          scf.yield %false, %c0 : i1, i64
        } else {
          // In progress: its outcome is this caller's (a request in
          // flight when it began is among those it collects).
          %busy = arith.cmpi eq, %s, %resetting : i64
          %end = scf.if %busy -> (i64) {
            %e = func.call @reset_wait(%v) : (!llvm.ptr) -> i64
            scf.yield %e : i64
          } else {
            scf.yield %s : i64
          }
          %dead = arith.cmpi eq, %end, %failed : i64
          %y = arith.select %dead, %eio, %c0 : i64
          scf.yield %true, %y : i1, i64
        }
        scf.yield %r#0, %r#1 : i1, i64
      }
      scf.yield %step#0, %step#1 : i1, i64
    }
    return %out#1 : i64
  }

  // queue_reset | queue_enable of the selected queue (0 once a queue reset
  // has completed, virtio 1.2 §4.1.4.3.2).
  func.func private @qreset_reader(%common: !llvm.ptr) -> i64 {
    %rp = layout.addr %common, @virtio_common_cfg::@queue_reset : !llvm.ptr
    %ep = layout.addr %common, @virtio_common_cfg::@queue_enable : !llvm.ptr
    %r = native.mmio_load %rp : i16
    %e = native.mmio_load %ep : i16
    %x = arith.ori %r, %e : i16
    %y = arith.extui %x : i16 to i64
    return %y : i64
  }

  // The queue reset proper, by the caller that moved v to QRESET (see the
  // header): q frozen and its requests collected, queue_reset written and
  // polled (1 s), the ring emptied, the queue programmed again with its
  // MSI-X entry and enabled; RUNNING again, then the collected requests
  // complete with -ETIMEDOUT.  When the device does not finish the reset or
  // refuses the queue back, the reset continues device-wide (reset_owned,
  // which collects q's requests too).  0 or -EIO.
  func.func private @qreset_owned(%v: !llvm.ptr, %q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %running = layout.constant @VDEV_RUNNING
    %resetting = layout.constant @VDEV_RESETTING
    %idx = layout.load %q, @vq::@index : !llvm.ptr -> i64
    %ms = llvm.mlir.addressof @msg_qreset : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%idx) : (i64) -> ()
    %mo = llvm.mlir.addressof @msg_qreset_of : !llvm.ptr
    llvm.call @puts(%mo) : (!llvm.ptr) -> ()
    %ty = layout.load %v, @vdev::@type : !llvm.ptr -> i64
    llvm.call @putu64(%ty) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %rn = layout.load %q, @vq::@resets : !llvm.ptr -> i64
    %rn1 = arith.addi %rn, %c1 : i64
    layout.store %rn1, %q, @vq::@resets : i64, !llvm.ptr
    func.call @reap_acquire(%q) : (!llvm.ptr) -> ()
    func.call @drain(%q) : (!llvm.ptr) -> ()
    %sel = layout.offset @virtio_common_cfg::@queue_select
    func.call @cc_w16(%v, %sel, %idx) : (!llvm.ptr, i64, i64) -> ()
    %qrs = layout.offset @virtio_common_cfg::@queue_reset
    func.call @cc_w16(%v, %qrs, %c1) : (!llvm.ptr, i64, i64) -> ()
    %common = layout.load %v, @vdev::@common : !llvm.ptr -> !llvm.ptr
    %rd = work.fn_addr @qreset_reader
    %second = arith.constant 1000000000 : i64
    %pr = func.call @virtio_reset_poll(%rd, %common, %second) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %stopped = arith.cmpi eq, %pr, %c0 : i64
    %up = scf.if %stopped -> (i1) {
      // The device no longer uses the ring: empty it, hand it back.
      func.call @ring_reset(%q) : (!llvm.ptr) -> ()
      %ok = func.call @program_queue(%v, %q) : (!llvm.ptr, !llvm.ptr) -> i1
      %pm = layout.load %q, @vq::@polled atomic monotonic : !llvm.ptr -> i64
      %polled = arith.cmpi ne, %pm, %c0 : i64
      scf.if %polled {
        llvm.call @vring_disable_cb(%q) : (!llvm.ptr) -> ()
      } else {
        %a = llvm.call @vring_enable_cb(%q) : (!llvm.ptr) -> i1
      }
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %up -> (i64) {
      layout.store %running, %v, @vdev::@state atomic release : i64, !llvm.ptr
      %w = layout.addr %v, @vdev::@reset_wait : !llvm.ptr
      work.wake %w, %running
      func.call @thaw(%q) : (!llvm.ptr) -> ()
      func.call @reap_release(%q) : (!llvm.ptr) -> ()
      %d = func.call @deliver_queue(%q, %v) : (!llvm.ptr, !llvm.ptr) -> i1
      scf.yield %c0 : i64
    } else {
      // Device-wide: q stays frozen with its requests collected.
      func.call @reap_release(%q) : (!llvm.ptr) -> ()
      layout.store %resetting, %v, @vdev::@state atomic release : i64, !llvm.ptr
      %x = func.call @reset_owned(%v) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Per-queue reset (VIRTIO_F_RING_RESET, virtio 1.2 §2.6.1 and the
  // queue_reset register of §4.1.4.3.2; see the header): 0 once every
  // request in flight on q when it began completed (-ETIMEDOUT), -EIO when
  // the device failed, -EOPNOTSUPP without RING_RESET, -ENODEV for a
  // detached queue.  A device reset in progress is waited for and its
  // outcome returned (it collects q's requests); another queue's reset is
  // waited for first.  The device's other queues keep running.  Cost:
  // O(queue size) plus the device's reset latency.
  func.func @vq_reset(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %true = arith.constant true
    %false = arith.constant false
    %eio = arith.constant -5 : i64
    %enodev = arith.constant -19 : i64
    %eopnotsupp = arith.constant -95 : i64
    %running = layout.constant @VDEV_RUNNING
    %resetting = layout.constant @VDEV_RESETTING
    %qreset = layout.constant @VDEV_QRESET
    %failed = layout.constant @VDEV_FAILED
    %null = llvm.mlir.zero : !llvm.ptr
    %v = layout.load %q, @vq::@vdev : !llvm.ptr -> !llvm.ptr
    %vnull = llvm.icmp "eq" %v, %null : !llvm.ptr
    %r = scf.if %vnull -> (i64) {
      scf.yield %enodev : i64
    } else {
      %f = layout.load %v, @vdev::@features : !llvm.ptr -> i64
      %fb = arith.shrui %f, %c40 : i64
      %rb = arith.andi %fb, %c1 : i64
      %has = arith.cmpi ne, %rb, %c0 : i64
      %rr = scf.if %has -> (i64) {
        %out:2 = scf.while (%done = %false, %res = %c0) : (i1, i64) -> (i1, i64) {
          %more = arith.xori %done, %true : i1
          scf.condition(%more) %done, %res : i1, i64
        } do {
        ^bb0(%d: i1, %r0: i64):
          %s = layout.load %v, @vdev::@state atomic acquire : !llvm.ptr -> i64
          %idle = arith.cmpi eq, %s, %running : i64
          %step:2 = scf.if %idle -> (i1, i64) {
            %won = func.call @reset_take(%v, %qreset) : (!llvm.ptr, i64) -> i1
            %y = scf.if %won -> (i64) {
              %z = func.call @qreset_owned(%v, %q) : (!llvm.ptr, !llvm.ptr) -> i64
              scf.yield %z : i64
            } else {
              scf.yield %c0 : i64
            }
            scf.yield %won, %y : i1, i64
          } else {
            %dead = arith.cmpi eq, %s, %failed : i64
            %devr = arith.cmpi eq, %s, %resetting : i64
            %y:2 = scf.if %dead -> (i1, i64) {
              scf.yield %true, %eio : i1, i64
            } else {
              // A device reset's outcome is this caller's; after another
              // queue's reset, try again.
              %e = func.call @reset_wait(%v) : (!llvm.ptr) -> i64
              %edead = arith.cmpi eq, %e, %failed : i64
              %ev = arith.select %edead, %eio, %c0 : i64
              scf.yield %devr, %ev : i1, i64
            }
            scf.yield %y#0, %y#1 : i1, i64
          }
          scf.yield %step#0, %step#1 : i1, i64
        }
        scf.yield %out#1 : i64
      } else {
        scf.yield %eopnotsupp : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // virtio_close by the caller that moved v to RESETTING: every request in
  // flight collected, the device reset (if it does not acknowledge, the
  // teardown still stops its DMA first), torn down and FAILED, then the
  // collected requests completed with -EIO.
  func.func private @close_owned(%v: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %failed = layout.constant @VDEV_FAILED
    %nq = layout.load %v, @vdev::@nq : !llvm.ptr -> i64
    scf.for %i = %c0 to %nq step %c1 : i64 {
      %ab33 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
      %qp = llvm.getelementptr %ab33[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.load %qp : !llvm.ptr -> !llvm.ptr
      %null34 = llvm.mlir.zero : !llvm.ptr
      %qn = llvm.icmp "eq" %q, %null34 : !llvm.ptr
      scf.if %qn {
      } else {
        func.call @reap_acquire(%q) : (!llvm.ptr) -> ()
        func.call @drain(%q) : (!llvm.ptr) -> ()
      }
    }
    %rs = func.call @device_reset(%v) : (!llvm.ptr) -> i64
    func.call @teardown(%v) : (!llvm.ptr) -> ()
    layout.store %failed, %v, @vdev::@state atomic release : i64, !llvm.ptr
    %w = layout.addr %v, @vdev::@reset_wait : !llvm.ptr
    work.wake %w, %failed
    scf.for %i = %c0 to %nq step %c1 : i64 {
      %ab35 = layout.load %v, @vdev::@queues : !llvm.ptr -> !llvm.ptr
      %qp = llvm.getelementptr %ab35[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %q = llvm.load %qp : !llvm.ptr -> !llvm.ptr
      %null36 = llvm.mlir.zero : !llvm.ptr
      %qn = llvm.icmp "eq" %q, %null36 : !llvm.ptr
      scf.if %qn {
      } else {
        func.call @reap_release(%q) : (!llvm.ptr) -> ()
      }
    }
    func.call @deliver(%v) : (!llvm.ptr) -> ()
    return
  }

  // Tears v down (see the header) unless it is FAILED already, which it
  // only becomes through the teardown; a reset in progress is waited for.
  func.func @virtio_close(%v: !llvm.ptr) {
    %true = arith.constant true
    %false = arith.constant false
    %running = layout.constant @VDEV_RUNNING
    %resetting = layout.constant @VDEV_RESETTING
    scf.while (%done = %false) : (i1) -> () {
      %more = arith.xori %done, %true : i1
      scf.condition(%more)
    } do {
      %s = layout.load %v, @vdev::@state atomic acquire : !llvm.ptr -> i64
      %idle = arith.cmpi eq, %s, %running : i64
      %d = scf.if %idle -> (i1) {
        %won = func.call @reset_take(%v, %resetting) : (!llvm.ptr, i64) -> i1
        scf.if %won {
          func.call @close_owned(%v) : (!llvm.ptr) -> ()
        }
        scf.yield %won : i1
      } else {
        // A device or queue reset in progress is waited for; FAILED is
        // closed already.
        %failed = layout.constant @VDEV_FAILED
        %busy = arith.cmpi ne, %s, %failed : i64
        scf.if %busy {
          %e = func.call @reset_wait(%v) : (!llvm.ptr) -> i64
        }
        %closed = arith.xori %busy, %true : i1
        scf.yield %closed : i1
      }
      scf.yield %d : i1
    }
    return
  }

  //===-- interrupt migration -------------------------------------------===//

  // Retirement timer of entry vec (on the CPU of the vector it moved away
  // from): releases that vector unless an interrupt on it is still pending
  // in this CPU's local APIC (IRR, 0x200 + 0x10 * (vector / 32)), in which
  // case it lets that one through first and looks again one tick later.
  // Every message the device sent to it before the move reached the local
  // APIC before the move finished (pci_msix_set's read-back of the entry),
  // and until it is released the vector keeps its handler (vec_irq on vec).
  func.func private @retire_fire(%vec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c31 = arith.constant 31 : i64
    %irr = arith.constant 512 : i64
    %cpu = layout.load %vec, @vq_vec::@retire_cpu : !llvm.ptr -> i64
    %vn = layout.load %vec, @vq_vec::@retire_vec : !llvm.ptr -> i64
    %wi = arith.shrui %vn, %c5 : i64
    %wo = arith.shli %wi, %c4 : i64
    %off = arith.addi %irr, %wo : i64
    %word = llvm.call @lapic_read(%off) : (i64) -> i32
    %w64 = arith.extui %word : i32 to i64
    %bit = arith.andi %vn, %c31 : i64
    %sh = arith.shrui %w64, %bit : i64
    %p = arith.andi %sh, %c1 : i64
    %pending = arith.cmpi ne, %p, %c0 : i64
    scf.if %pending {
      // Re-arming from its own callback: the node is not pending.
      %t = layout.addr %vec, @vq_vec::@retire : !llvm.ptr
      %rr = llvm.call @wheel_add(%t, %c1) : (!llvm.ptr, i64) -> i64
    } else {
      llvm.call @irq_vector_free(%cpu, %vn) : (i64, i64) -> ()
      layout.store %c0, %vec, @vq_vec::@retire_vec atomic release : i64, !llvm.ptr
    }
    return
  }

  // Moves q's interrupt to `cpu`: the entry q is served by (with every
  // other queue sharing it) gets a new vector there, the MSI-X entry is
  // re-pointed at it (masked while rewritten), whatever completed meanwhile
  // is reaped, and the old vector is released one tick later on its own
  // CPU (retire_fire).  A previous move's vector still awaiting release is
  // waited for first (asleep when the caller may sleep).
  func.func @vq_set_owner(%q: !llvm.ptr, %cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ms = arith.constant 1000000 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vec = layout.load %q, @vq::@vec : !llvm.ptr -> !llvm.ptr
    %no = llvm.icmp "eq" %vec, %null : !llvm.ptr
    %r = scf.if %no -> (i64) {
      scf.yield %enodev : i64
    } else {
      %sleep = llvm.call @sched_may_block() : () -> i1
      scf.while : () -> () {
        %rv = layout.load %vec, @vq_vec::@retire_vec atomic acquire : !llvm.ptr -> i64
        %busy = arith.cmpi ne, %rv, %c0 : i64
        scf.condition(%busy)
      } do {
        scf.if %sleep {
          %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
        } else {
          native.pause
        }
        scf.yield
      }
      %rt = func.call @owner_move(%vec, %cpu) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %rt, %c0 : i64
      scf.if %ok {
        func.call @reap_list(%vec) : (!llvm.ptr) -> ()
      }
      scf.yield %rt : i64
    }
    return %r : i64
  }

  // The move itself (no vector awaiting release): route vec to cpu, then
  // retire the old vector one tick later on its CPU.  Reaps nothing: a
  // message the device raised while pci_msix_set had the entry masked stays
  // pending in the entry and goes to the new vector when it is unmasked,
  // and the old vector keeps its handler until it is released.
  func.func private @owner_move(%vec: !llvm.ptr, %cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %oldcpu = layout.load %vec, @vq_vec::@cpu : !llvm.ptr -> i64
    %oldvec = layout.load %vec, @vq_vec::@vector : !llvm.ptr -> i64
    %rt = func.call @route(%vec, %cpu) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %rt, %c0 : i64
    scf.if %ok {
      layout.store %oldcpu, %vec, @vq_vec::@retire_cpu : i64, !llvm.ptr
      layout.store %oldvec, %vec, @vq_vec::@retire_vec atomic release : i64, !llvm.ptr
      // The node is idle: retire_vec was 0, so its last callback is done.
      %t = layout.addr %vec, @vq_vec::@retire : !llvm.ptr
      %a = llvm.call @wheel_add_on(%t, %c1, %oldcpu) : (!llvm.ptr, i64, i64) -> i64
    }
    return %rt : i64
  }

  // Field of the entry serving q, `none` without one.
  func.func private @vec_field(%q: !llvm.ptr, %k: i64, %none: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %vec = layout.load %q, @vq::@vec : !llvm.ptr -> !llvm.ptr
    %no = llvm.icmp "eq" %vec, %null : !llvm.ptr
    %r = scf.if %no -> (i64) {
      scf.yield %none : i64
    } else {
      %ki = arith.index_cast %k : i64 to index
      %x = scf.index_switch %ki -> i64
      case 0 {
        %y = layout.load %vec, @vq_vec::@irqs atomic monotonic : !llvm.ptr -> i64
        scf.yield %y : i64
      }
      case 1 {
        %y = layout.load %vec, @vq_vec::@irq_cpu : !llvm.ptr -> i64
        scf.yield %y : i64
      }
      case 2 {
        %y = layout.load %vec, @vq_vec::@cpu : !llvm.ptr -> i64
        scf.yield %y : i64
      }
      case 3 {
        %y = layout.load %vec, @vq_vec::@vector : !llvm.ptr -> i64
        scf.yield %y : i64
      }
      case 5 {
        %y = layout.load %vec, @vq_vec::@poll_rounds atomic monotonic : !llvm.ptr -> i64
        scf.yield %y : i64
      }
      case 6 {
        %y = layout.load %vec, @vq_vec::@poll_windows atomic monotonic : !llvm.ptr -> i64
        scf.yield %y : i64
      }
      case 7 {
        %y = layout.load %vec, @vq_vec::@poll_busy atomic monotonic : !llvm.ptr -> i64
        scf.yield %y : i64
      }
      case 8 {
        %y = layout.load %vec, @vq_vec::@budget : !llvm.ptr -> i64
        scf.yield %y : i64
      }
      default {
        %y = layout.load %vec, @vq_vec::@entry : !llvm.ptr -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Vector of q's entry, 0 when it has none.
  func.func private @vector_of(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %r = func.call @vec_field(%q, %c3, %c0) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Queue counters: 0 doorbells rung, 1 interrupts of its MSI-X entry, 2
  // CPU of the entry's last interrupt, 3 completions, 4 bad used ids, 5
  // indirect chains, 6 free descriptors, 7 size, 8 mode (1 packed), 9 CPU
  // of its vector, 10 vector (0 none), 11 MSI-X entry (-1 none), 12 unmap
  // failures, 13 ring device address, 14 queue resets (vq_reset), 15 poll
  // rounds, 16 poll windows, 17 poll windows that saw other runnable work
  // on their CPU, 18 poll budget ns, 19 cancelled requests whose release is
  // still due.  Counters 1, 2, 9 and 15-18 are those of the entry, shared
  // by every queue it serves (0 without one).
  func.func @vq_stat(%q: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %x = layout.load %q, @vq::@doorbells : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 1 {
      %x = func.call @vec_field(%q, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 2 {
      %x = func.call @vec_field(%q, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 3 {
      %x = layout.load %q, @vq::@completions : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 4 {
      %x = layout.load %q, @vq::@bad_ids : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 5 {
      %x = layout.load %q, @vq::@indirect_chains : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 6 {
      %x = layout.load %q, @vq::@free : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 7 {
      %x = layout.load %q, @vq::@size : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 8 {
      %x = layout.load %q, @vq::@mode : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 9 {
      %x = func.call @vec_field(%q, %c2, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 10 {
      %x = func.call @vec_field(%q, %c3, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 11 {
      %x = func.call @vec_field(%q, %c4, %m1) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 12 {
      %x = layout.load %q, @vq::@unmap_failures : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 13 {
      %x = layout.load %q, @vq::@ring_daddr : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 14 {
      %x = layout.load %q, @vq::@resets : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 15 {
      %k5 = arith.constant 5 : i64
      %x = func.call @vec_field(%q, %k5, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 16 {
      %k6 = arith.constant 6 : i64
      %x = func.call @vec_field(%q, %k6, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 17 {
      %k7 = arith.constant 7 : i64
      %x = func.call @vec_field(%q, %k7, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 18 {
      %k8 = arith.constant 8 : i64
      %x = func.call @vec_field(%q, %k8, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    case 19 {
      %x = layout.load %q, @vq::@cancelled atomic acquire : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    default {
      scf.yield %m1 : i64
    }
    return %r : i64
  }
}
