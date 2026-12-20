// virtio-blk driver (virtio 1.2 §5.2; virtio 1.3 §5.2 for SECURE_ERASE,
// ZONED and LIFETIME; spec §15.1, §15.3, §15.4).  Reference: Linux
// drivers/block/virtio_blk.c.
//
// Every virtio-blk function is bound (up to 8 devices).  Negotiated when
// offered: VIRTIO_BLK_F_SIZE_MAX (1), F_SEG_MAX (2), F_GEOMETRY (4), F_RO
// (5), F_BLK_SIZE (6), F_FLUSH (9), F_TOPOLOGY (10), F_CONFIG_WCE (11),
// F_MQ (12), F_DISCARD (13), F_WRITE_ZEROES (14), F_LIFETIME (15),
// F_SECURE_ERASE (16), F_ZONED (17), plus the transport's INDIRECT_DESC /
// EVENT_IDX / RING_PACKED.  With F_MQ the driver creates min(num_queues,
// CPUs) request queues before DRIVER_OK (§5.2.5) as a queue set
// (io/vqset.mlir): a CPU submits on queue cpu mod nq (vqset_index, O(1));
// each queue is created with owner -1, so its MSI-X vector (created on CPU
// 0, the only CPU online at probe time) moves to the first CPU that submits
// on it (io/virtio.mlir).
//
// Configuration (§5.2.4), read at probe: capacity, size_max, seg_max,
// blk_size; the geometry (cylinders, heads, sectors: reported, blk_attr);
// the topology (physical block = blk_size << physical_block_exp, alignment
// offset, min_io_size and opt_io_size, in logical blocks, kept in bytes);
// the cache mode (§5.2.5: the writeback field with CONFIG_WCE, else
// writeback exactly when FLUSH was negotiated); the discard, write-zeroes
// and secure-erase limits; the zoned characteristics (zone_sectors,
// max_open_zones, max_active_zones, max_append_sectors, write_granularity,
// model).
//
// Requests are asynchronous.  A request (@blk_req, caller-owned) holds op,
// sector (512-byte units), buffers ({ptr base, i64 len} array) and their
// count, nsectors, cb(req), ctx, status, class (blkfair: 0 read, 1 sync
// write/flush, 2 bulk, 3 read-ahead) and driver-private fields.  Ops
// (VIRTIO_BLK_T_*): 0 IN, 1 OUT, 4 FLUSH, 8 GET_ID, 10 GET_LIFETIME, 11
// DISCARD, 13 WRITE_ZEROES, 14 SECURE_ERASE, 15 ZONE_APPEND, 16
// ZONE_REPORT, 18 ZONE_OPEN, 20 ZONE_CLOSE, 22 ZONE_FINISH, 24 ZONE_RESET,
// 26 ZONE_RESET_ALL.  IN/OUT/ZONE_APPEND buffers are multiples of 512
// bytes summing to nsectors * 512; GET_ID takes one buffer of at least 20
// bytes, GET_LIFETIME one of at least 6 (struct virtio_blk_lifetime),
// ZONE_REPORT one of at least 128 (report header and one descriptor);
// FLUSH, DISCARD, WRITE_ZEROES, SECURE_ERASE and the zone management ops
// take none (nsectors counts the range).  Sector and length must be
// multiples of the device's logical block size; zone management ops name a
// zone start (ZONE_RESET_ALL ignores the sector).  blk_submit returns 0
// when the request was accepted; cb(req) then runs exactly once (possibly
// before blk_submit returns, possibly in interrupt context) after status
// holds the result: bytes transferred for IN, 20 for GET_ID, the sector
// the device wrote for ZONE_APPEND, 0 otherwise, or a negative errno: -EIO
// device error (also ZONE_UNALIGNED_WP, as Linux maps it), -EOPNOTSUPP
// refused or not negotiated, -EINVAL bad request or ZONE_INVALID_CMD,
// -ETOOMANYREFS ZONE_OPEN_RESOURCE, -EOVERFLOW ZONE_ACTIVE_RESOURCE (the
// Linux BLK_STS_ZONE_*_RESOURCE errnos), -EROFS, -ETIMEDOUT abandoned by a
// device reset.
//
// Cache (§5.2.5, §5.2.6.2; spec §13.3 FUA-like writes): in writeback mode
// a completed write may sit in a volatile cache until FLUSH; in
// writethrough mode a write completes only once it is durable, the
// guarantee a per-request FUA gives, for every write (virtio-blk has no
// FUA bit; store_set_fua uses this mode).  FLUSH reaches the device only
// in writeback mode (blk_stat 12); in writethrough mode, or without
// F_FLUSH, it completes at once (blk_stat 11), like Linux's write-through
// queues.  blk_set_write_cache writes the writeback field (needs
// CONFIG_WCE), flushing first when it leaves writeback mode, so every
// write completed before the switch is durable when it returns, and reads
// it back.
//
// Queueing (spec §15.4; the request / tag split of Linux blk-mq):
// blk_submit puts the request in its CPU's queue backlog (io/blkfair.mlir,
// under its class, cost = sectors of its next command).  Dispatch takes
// requests in deficit-round-robin order while the queue has a free command
// slot and builds one device command {header, data..., status} from the
// request's cursor.  The slots are a per-queue pool, preallocated at probe:
// as many as the ring has entries (the queue depth, io/blkqueue.mlir), each
// with room for min(seg_max, BLK_CMD_SEGS = 32) data segments, so neither
// submission nor completion allocates (Linux keeps 2 inline sg entries per
// tag and chains more from a mempool).  A request that needs more commands
// (seg_max, size_max, the discard / write-zeroes / secure-erase maxima)
// returns to the backlog with its cursor: IN/OUT split points fall on
// physical-block boundaries offset by the alignment offset (Linux
// get_max_io_size), secure-erase pieces end on
// secure_erase_sector_alignment.  A command the ring refuses (-ENOSPC,
// -EAGAIN) is kept and posted first next time.  Read-ahead commands may
// hold at most a quarter of the depth (spec §15.3).
//
// Merging (Linux blk-mq back merge, attempt_back_merge) and plugging (the
// bounded delay of Linux's pre-2.6.39 per-queue plug, q->unplug_delay and
// unplug_thresh): an IN/OUT command whose request ends in it takes the
// requests next in the same class that continue it (same op, the next
// sector, same zone, not started) while its segments fit (blk_stat 8).  An
// asynchronous IN/OUT request arriving while the queue has commands in
// flight plugs the queue: dispatch is held so adjacent requests gather,
// until the next completion on the queue, BLK_PLUG_NS (50 us, the queue's
// timer; blk_stat 9), BLK_PLUG_REQS (32) backlogged requests, or a
// synchronous (blk_sync) or non-mergeable request, whichever comes first.
// An idle queue dispatches at once, so an isolated request never waits.
//
// Zoned devices (virtio 1.3 §5.2.6.3; Linux zone write plugging,
// block/blk-zoned.c): a host-managed model gets the zone API; a
// host-aware one is presented as a regular disk (as Linux does).  At probe
// a zone report records every zone's type.  Writes (OUT, WRITE_ZEROES) and
// ZONE_OPEN / CLOSE / FINISH / RESET aimed at a sequential-write-required
// zone are serialised per zone: one such command in flight per zone,
// later ones wait in submission order (blk_stat 10), so the device never
// sees them reordered.  A write may not cross a zone boundary (-EINVAL).
// ZONE_APPEND targets a zone start, must fit one command and
// max_append_sectors, is not serialised (the device picks the position)
// and completes with the sector written.  ZONE_RESET_ALL is not ordered
// against writes in flight.
//
// Read-ahead (spec §15.3): io/readahead.mlir detects sequential reads per
// stream: RA_STREAMS (4) slots per device, a read joining the slot whose
// stream ends where it starts, else the slot its 1 MiB region hashes to
// (the per-stream state of Linux's file_ra_state, without files).  A
// detected stream prefetches the window following the read into a new
// generation of max(128 KiB, 2 x opt_io) bytes (at most 1 MiB; Linux
// blk_queue_io_opt), the window ending on a physical-block boundary.  A
// generation (@ra_gen) is reference counted and, once valid, immutable:
// it is published as its slot's current generation, and a slot's spinlock
// (interrupts off) covers only the stream state, the generation pointer
// and taking a reference.  A read covered by the valid generation takes a
// reference and copies after the lock, in its own submission context, so
// readers of a device copy on their own CPUs at once; a read covered by
// the prefetch in flight joins it, and at its completion every joined
// reader takes a reference and copies in its own context: inline when it
// submitted on the completing CPU (or is the only one), else in a task
// started near the CPU it submitted from (sched_spawn_near).  A
// generation whose last reference goes becomes its slot's spare (its
// buffer stays mapped for the device) or is freed.  Writes, discards,
// zeroing, secure erase and zone resets overlapping a valid generation
// take it out of its slot (readers holding it finish their copies); a
// prefetch in flight is marked stale and not kept.  The writer looks at a
// slot under its lock only when the slot's published span (@ra_slot::
// @span, the current generation's sectors in one word, stored with the
// generation pointer under the lock and loaded with acquire) overlaps the
// write, so writes beside the streams take no slot lock.  Measured
// (test_blk_ra_writers: two writer tasks, 128 x 4 KiB each outside every
// stream, beside one reader task per stream of 4; 6 interleaved rounds
// of one boot with every slot locked and one with the span check, 4
// vCPUs pinned to host E-cores 16-19 under SCHED_RR, medians of the best
// of 3 per boot): writers 35.9 -> 30.2 ms (faster in 5 of 6 rounds),
// readers 22.8 -> 21.9 ms.  The device may
// reorder commands in flight, so a prefetch issued while any write-type
// request is pending (submitted, not completed: @blk_dev::@writes_pending)
// is not kept either: such a write may reach the media after the prefetch
// read it.  Writes submitted after the issue find the published span; the
// count is taken after the publication, behind a full fence, and the
// writer counts itself (seq_cst) before it loads the span, so every write
// is caught by one of the two.  (A prefetch used to be dropped whenever any
// write anywhere on the device completed while it was in flight, which
// discarded prefetches next to unrelated writes whenever the device was
// slow.)  Costs: O(RA_STREAMS) slot choice, O(1)
// under the lock, the copy O(bytes) outside it; O(RA_STREAMS) lock-free
// span loads per write.
//
// Timeouts (§8.4): a command outstanding longer than the device timeout
// (10 s, blk_set_timeout; the shell's `blk timeout`) resets the device
// through virtio_reset, which completes every posted command with
// -ETIMEDOUT after the device stopped using its buffers; the backlog is
// then dispatched to the re-initialised queues.  Checks run in a
// per-device watchdog task (spawned at the first submission from task
// context; it sleeps while nothing is in flight) and in blk_sync's polling
// loop.  A probe that fails after the device was opened closes it, stops
// and joins the watchdog (its GET_ID may have started one) and frees the
// device's queues, command pools and zone states (blk_release).
//
// API (errors are negative errno values):
//   blk_probe(pci) -> 0|err          device_init; -EBUSY beyond 8 devices;
//                                    boot probes of several disks run at
//                                    once and number them in PCI order
//                                    (device_turn, io/device.mlir)
//   blk_count() -> n, blk_at(i) -> dev|null, blk_main() -> first device
//   blk_find(serial) -> dev|null     by GET_ID serial (NUL-terminated)
//   blk_capacity / blk_block_size / blk_queue_count / blk_features (dev)
//   blk_serial(dev) -> NUL-terminated serial
//   blk_attr(dev, k) -> value|-EINVAL: 0 cylinders, 1 heads, 2 sectors per
//       track, 3 physical block bytes, 4 alignment offset bytes, 5 min_io
//       bytes, 6 opt_io bytes, 7 writeback (1) / writethrough (0), 8
//       secure-erase sectors per segment, 9 secure-erase segments, 10
//       secure-erase alignment (sectors), 11 zone model (0 none, 1 host
//       managed, 2 host aware), 12 zone sectors, 13 zones, 14 max open
//       zones, 15 max active zones, 16 max append sectors, 17 write
//       granularity bytes
//   blk_req_init(req, op, sector, bufs, nbufs, nsectors, cb, ctx)
//   blk_submit(dev, req) -> 0|err    asynchronous (above)
//   blk_sync(dev, req) -> status     submit and wait (blocks the task when
//                                    it may sleep, else polls)
//   blk_dev_rw(dev, op, sector, buf, len) -> bytes read (IN) | 0 | err
//   blk_dev_flush(dev), blk_dev_discard(dev, sector, n),
//   blk_dev_write_zeroes(dev, sector, n),
//   blk_dev_secure_erase(dev, sector, n) -> 0|err
//   blk_set_write_cache(dev, on) -> 0|-EOPNOTSUPP|-EIO (device kept its mode)
//   blk_lifetime(dev) -> pre_eol_info | typ_a << 16 | typ_b << 32 | err
//   blk_zone_report(dev, sector, zones, max) -> n|err  the zones from the
//       one holding `sector` on, as @blk_zone records
//   blk_zone_mgmt(dev, op, sector) -> 0|err  op 18/20/22/24/26 (above)
//   blk_zone_append(dev, sector, buf, len) -> written sector|err
//   blk_set_timeout(dev, ns), blk_timeout(dev) -> ns,
//   blk_check_timeouts(dev) -> 1 reset done | 0
//   blk_stat(dev, k): 0 requests, 1 commands, 2 split requests,
//       3 read-ahead hits, 4 read-ahead prefetches, 5 timeout resets,
//       6 coalesced reads, 7 failed requests, 8 merged requests, 9 plugs
//       ended by the timer, 10 requests that waited for their zone, 11
//       flushes completed without the device, 12 FLUSH commands sent to the
//       device
//   blk_queue_stat(dev, q, k): 0 completed commands, 1 peak in flight,
//       2 depth (command slots), 3 commands in flight, 4 requests in the
//       blkfair backlog, 5 + c of them in class c (c < 4), 9 free command
//       slots
//   blk_vq(dev, q) -> virtqueue
//   blk_set_ra_max(dev, sectors) -> limit applied: the read-ahead window
//       limit of every stream, clamped to [8, the generation size]
//   blk_set_depth(dev, depth) -> limit applied to queue 0: every queue's
//       in-flight command limit, clamped to [1, its command slots]
//   (the store's joint controller, store/ctl.mlir, sets both)
// The shell's `blk` command (apps/cmd_blk.mlir) lists devices, their
// geometry, topology, cache mode, secure-erase and zone limits, queues and
// these counters; reads, discards, zeroes and secure-erases sectors; sets
// the timeout and the cache mode; reports the lifetime; reports, opens,
// closes, finishes and resets zones and appends to them; moves a queue's
// interrupt (vq_set_owner on blk_vq).
//
// Costs: blk_submit O(buffers); dispatch O(classes + segments) per command
// (a merge O(segments) per merged request); completion O(requests of the
// command); zone serialisation O(1) with 32 bytes per zone of a
// host-managed device; probe O(zones) for the zone report, issued as
// min(queues, ceil(zones / BLK_ZONES_PER_RANGE = 64)) disjoint zone ranges
// reported concurrently, one task per queue (zones_init; inline below two
// ranges: up to 64 zones are one report, measured in layout/blk.mlir).
//
// Records (device, queue, command, request, zones): guest/layout/blk.mlir.
module {
  llvm.mlir.global internal @blk_devs(dense<0> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @blk_ndev(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_ready("blk: ready \00")
  llvm.mlir.global internal constant @msg_sectors(" sectors, queues \00")
  llvm.mlir.global internal constant @msg_fail("blk: setup failed \00")
  // Per op code (< 27): kind (bits 0-3: 1 IN/OUT, 2 range, 3 single
  // command, 4 zone management, 5 ZONE_APPEND) | 16 changes the media | 32
  // serialised on a sequential zone | 64 host-managed only | 128 the
  // device writes data.
  llvm.mlir.global internal constant @blk_ops(dense<[129, 49, 0, 0, 3, 0, 0, 0, 131, 0, 131, 18, 0, 50, 18, 85, 195, 0, 100, 0, 100, 0, 116, 0, 116, 0, 84]> : tensor<27xi64>) : !llvm.array<27 x i64>
  // Device status (§5.2.6) -> errno: OK, IOERR, UNSUPP, ZONE_INVALID_CMD,
  // ZONE_UNALIGNED_WP, ZONE_OPEN_RESOURCE, ZONE_ACTIVE_RESOURCE.
  llvm.mlir.global internal constant @blk_errnos(dense<[0, -5, -95, -22, -5, -109, -75]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @device_turn(!llvm.ptr)
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read8(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read16(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read64(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_write8(!llvm.ptr, i64, i64)
  llvm.func @virtio_reset(!llvm.ptr) -> i64
  func.func private @virtio_status_errno(i64, !llvm.ptr, i64) -> i64
  func.func private @vqset_size(!llvm.ptr, i64, i64) -> i64
  func.func private @vqset_new(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vqset_index(!llvm.ptr) -> i64
  func.func private @vqset_count(!llvm.ptr) -> i64
  func.func private @vqset_vq(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @vq_reap(!llvm.ptr) -> i64
  func.func private @vq_waiter_init(!llvm.ptr)
  func.func private @vq_wait(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @vq_waiter_result(!llvm.ptr) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  llvm.func @bq_init(!llvm.ptr, i64)
  llvm.func @bq_set_depth(!llvm.ptr, i64)
  llvm.func @bq_full(!llvm.ptr) -> i1
  llvm.func @bq_start(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @bq_finish(!llvm.ptr, !llvm.ptr)
  llvm.func @bq_oldest(!llvm.ptr) -> i64
  llvm.func @bq_depth(!llvm.ptr) -> i64
  llvm.func @bq_inflight(!llvm.ptr) -> i64
  llvm.func @bq_completed(!llvm.ptr) -> i64
  llvm.func @bq_peak(!llvm.ptr) -> i64
  llvm.func @bf_init(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @bf_enqueue(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @bf_requeue(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @bf_dequeue(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bf_peek(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bf_take(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bf_count(!llvm.ptr) -> i64
  llvm.func @bf_class_count(!llvm.ptr, i64) -> i64
  llvm.func @ra_init(!llvm.ptr, i64)
  llvm.func @ra_note(!llvm.ptr, i64, i64) -> i64
  llvm.func @sched_spawn_near(!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_may_block() -> i1
  func.func private @sched_rq(i64) -> !llvm.ptr
  func.func private @sched_queued(!llvm.ptr) -> i64
  func.func private @sched_dq(i64) -> !llvm.ptr
  llvm.func @deque_size(!llvm.ptr) -> i64
  func.func private @sched_need_resched_ptr() -> !llvm.ptr
  llvm.func @haltpoll_note_poll(i64, i64)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1

  //===-- helpers -------------------------------------------------------===//

  func.func private @stat_inc(%dev: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %p = layout.addr %dev, @blk_dev::@counters[%k] : !llvm.ptr
    %old = llvm.atomicrmw add %p, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }
  // Request queues (vqset_count of the device's set).
  func.func private @nqueues(%dev: !llvm.ptr) -> i64 {
    %set = layout.load %dev, @blk_dev::@vqs : !llvm.ptr -> !llvm.ptr
    %n = func.call @vqset_count(%set) : (!llvm.ptr) -> i64
    return %n : i64
  }
  func.func private @queue(%dev: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %a = layout.load %dev, @blk_dev::@queues : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %q = llvm.load %p : !llvm.ptr -> !llvm.ptr
    return %q : !llvm.ptr
  }
  // Element i of a request's buffer list (@sg, lib/container/sgspan.mlir).
  func.func private @span(%bufs: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @sg
    %o = arith.muli %i, %sz : i64
    %e = llvm.getelementptr %bufs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }
  func.func private @span_base(%bufs: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %e = func.call @span(%bufs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %a = layout.load %e, @sg::@addr : !llvm.ptr -> i64
    %b = llvm.inttoptr %a : i64 to !llvm.ptr
    return %b : !llvm.ptr
  }
  func.func private @span_len(%bufs: !llvm.ptr, %i: i64) -> i64 {
    %e = func.call @span(%bufs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %l = layout.load %e, @sg::@len : !llvm.ptr -> i64
    return %l : i64
  }
  // @blk_ops entry of op (0: unknown).
  func.func private @op_info(%op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c27 = arith.constant 27 : i64
    %in = arith.cmpi ult, %op, %c27 : i64
    %r = scf.if %in -> (i64) {
      %g = llvm.mlir.addressof @blk_ops : !llvm.ptr
      %p = llvm.getelementptr %g[0, %op] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<27 x i64>
      %v = llvm.load %p : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  func.func private @op_kind(%op: i64) -> i64 {
    %c15 = arith.constant 15 : i64
    %i = func.call @op_info(%op) : (i64) -> i64
    %k = arith.andi %i, %c15 : i64
    return %k : i64
  }
  func.func private @op_has(%op: i64, %bit: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %i = func.call @op_info(%op) : (i64) -> i64
    %b = arith.andi %i, %bit : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }
  // The request node embedded in a request, and back.
  func.func private @req_node(%req: !llvm.ptr) -> !llvm.ptr {
    %n = layout.addr %req, @blk_req::@bf_node : !llvm.ptr
    return %n : !llvm.ptr
  }
  func.func private @node_req(%node: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %o = layout.offset @blk_req::@bf_node
    %neg = arith.subi %c0, %o : i64
    %r = llvm.getelementptr %node[%neg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %r : !llvm.ptr
  }
  func.func private @cmd_sg(%cmd: !llvm.ptr) -> !llvm.ptr {
    %sz = layout.size @blk_cmd
    %sg = llvm.getelementptr %cmd[%sz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %sg : !llvm.ptr
  }
  // Request flags.
  func.func private @flag_set(%req: !llvm.ptr, %bit: i64) {
    %f = layout.load %req, @blk_req::@flags : !llvm.ptr -> i64
    %f1 = arith.ori %f, %bit : i64
    layout.store %f1, %req, @blk_req::@flags : i64, !llvm.ptr
    return
  }

  //===-- command pool --------------------------------------------------===//

  // Carves `n` command slots of `size` bytes from one allocation into the
  // queue's free list; false without memory.
  func.func private @pool_init(%q: !llvm.ptr, %n: i64, %size: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = arith.muli %n, %size : i64
    %slab = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %slab, %null : !llvm.ptr
    scf.if %ok {
      %head = scf.for %i = %c0 to %n step %c1 iter_args(%h = %null) -> (!llvm.ptr) : i64 {
        %o = arith.muli %i, %size : i64
        %cmd = llvm.getelementptr %slab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %h, %cmd, @blk_cmd::@link : !llvm.ptr, !llvm.ptr
        scf.yield %cmd : !llvm.ptr
      }
      layout.store %slab, %q, @blk_queue::@pool : !llvm.ptr, !llvm.ptr
      layout.store %head, %q, @blk_queue::@free : !llvm.ptr, !llvm.ptr
      layout.store %n, %q, @blk_queue::@nfree : i64, !llvm.ptr
      layout.store %n, %q, @blk_queue::@npool : i64, !llvm.ptr
      layout.store %size, %q, @blk_queue::@cmdsz : i64, !llvm.ptr
    }
    return %ok : i1
  }
  // A free slot (the caller checked nfree > 0; queue lock held).
  func.func private @pool_get(%q: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %cmd = layout.load %q, @blk_queue::@free : !llvm.ptr -> !llvm.ptr
    %next = layout.load %cmd, @blk_cmd::@link : !llvm.ptr -> !llvm.ptr
    layout.store %next, %q, @blk_queue::@free : !llvm.ptr, !llvm.ptr
    %n = layout.load %q, @blk_queue::@nfree : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %q, @blk_queue::@nfree : i64, !llvm.ptr
    return %cmd : !llvm.ptr
  }
  func.func private @pool_put(%q: !llvm.ptr, %cmd: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %head = layout.load %q, @blk_queue::@free : !llvm.ptr -> !llvm.ptr
    layout.store %head, %cmd, @blk_cmd::@link : !llvm.ptr, !llvm.ptr
    layout.store %cmd, %q, @blk_queue::@free : !llvm.ptr, !llvm.ptr
    %n = layout.load %q, @blk_queue::@nfree : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %q, @blk_queue::@nfree : i64, !llvm.ptr
    return
  }

  //===-- completion ----------------------------------------------------===//

  // Final status of a request whose pieces all completed; runs its callback.
  func.func private @req_finish(%req: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c512 = arith.constant 512 : i64
    %err = layout.load %req, @blk_req::@error atomic acquire : !llvm.ptr -> i64
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %ns = layout.load %req, @blk_req::@nsectors : !llvm.ptr -> i64
    %res = layout.load %req, @blk_req::@result : !llvm.ptr -> i64
    %bytes = arith.muli %ns, %c512 : i64
    %isin = arith.cmpi eq, %op, %c0 : i64
    %isid = arith.cmpi eq, %op, %c8 : i64
    %isapp = arith.cmpi eq, %op, %c15 : i64
    %v0 = arith.select %isapp, %res, %c0 : i64
    %v1 = arith.select %isid, %c20, %v0 : i64
    %okv = arith.select %isin, %bytes, %v1 : i64
    %failed = arith.cmpi slt, %err, %c0 : i64
    %st = arith.select %failed, %err, %okv : i64
    scf.if %failed {
      %dev = layout.load %req, @blk_req::@dev : !llvm.ptr -> !llvm.ptr
      func.call @stat_inc(%dev, %c7) : (!llvm.ptr, i64) -> ()
    }
    // An op that changes the media is no longer pending (blk_submit
    // counted it; read-ahead issue looks at the count).
    %isw = func.call @op_has(%op, %c16) : (i64, i64) -> i1
    scf.if %isw {
      %m1o = arith.constant -1 : i64
      %devw = layout.load %req, @blk_req::@dev : !llvm.ptr -> !llvm.ptr
      %gp = layout.addr %devw, @blk_dev::@writes_pending : !llvm.ptr
      %o = llvm.atomicrmw add %gp, %m1o acq_rel : !llvm.ptr, i64
    }
    %cb = layout.load %req, @blk_req::@cb : !llvm.ptr -> !llvm.ptr
    layout.store %st, %req, @blk_req::@status atomic release : i64, !llvm.ptr
    llvm.call %cb(%req) : !llvm.ptr, (!llvm.ptr) -> ()
    return
  }

  // One piece of `req` finished with `err` (0 or a negative errno).
  func.func private @piece_done(%req: !llvm.ptr, %err: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %bad = arith.cmpi slt, %err, %c0 : i64
    scf.if %bad {
      %fa1 = layout.addr %req, @blk_req::@error : !llvm.ptr
      %cx1 = llvm.cmpxchg %fa1, %c0, %err acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %first = llvm.extractvalue %cx1[1] : !llvm.struct<(i64, i1)>
    }
    %fa2 = layout.addr %req, @blk_req::@pending : !llvm.ptr
    %old = llvm.atomicrmw add %fa2, %m1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      func.call @req_finish(%req) : (!llvm.ptr) -> ()
    }
    return
  }

  // Every request of a command (the @mnext chain from `req`) finished with
  // err; a ZONE_APPEND learns the sector the device wrote.
  func.func private @complete_chain(%req: !llvm.ptr, %err: i64, %op: i64, %zsec: i64) {
    %c0 = arith.constant 0 : i64
    %c15 = arith.constant 15 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %isapp = arith.cmpi eq, %op, %c15 : i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %setres = arith.andi %isapp, %ok : i1
    %x = scf.while (%r = %req) : (!llvm.ptr) -> !llvm.ptr {
      %nn = llvm.icmp "ne" %r, %null : !llvm.ptr
      scf.condition(%nn) %r : !llvm.ptr
    } do {
    ^bb0(%r0: !llvm.ptr):
      %next = layout.load %r0, @blk_req::@mnext : !llvm.ptr -> !llvm.ptr
      scf.if %setres {
        layout.store %zsec, %r0, @blk_req::@result : i64, !llvm.ptr
      }
      func.call @piece_done(%r0, %err) : (!llvm.ptr, i64) -> ()
      scf.yield %next : !llvm.ptr
    }
    return
  }

  // Result of a completed command given the used length (or errno): the
  // status byte through @blk_errnos; a used length beyond the device-written
  // bytes plus the status byte, or none, is -EIO.
  func.func private @cmd_result(%cmd: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %eio = arith.constant -5 : i64
    %z8 = arith.constant 0 : i8
    %failed = arith.cmpi slt, %len, %c0 : i64
    %sp = layout.addr %cmd, @blk_cmd::@status : !llvm.ptr
    %st = llvm.load %sp : !llvm.ptr -> i8
    %st64 = arith.extui %st : i8 to i64
    %exp = layout.load %cmd, @blk_cmd::@written : !llvm.ptr -> i64
    %maxu = arith.addi %exp, %c1 : i64
    %none = arith.cmpi eq, %len, %c0 : i64
    %over = arith.cmpi ugt, %len, %maxu : i64
    %badlen = arith.ori %none, %over : i1
    %ok = arith.cmpi eq, %st, %z8 : i8
    %tab = llvm.mlir.addressof @blk_errnos : !llvm.ptr
    %e1 = func.call @virtio_status_errno(%st64, %tab, %c7) : (i64, !llvm.ptr, i64) -> i64
    %okv = arith.select %badlen, %eio, %c0 : i64
    %v = arith.select %ok, %okv, %e1 : i64
    %r = arith.select %failed, %len, %v : i64
    return %r : i64
  }

  //===-- zones ---------------------------------------------------------===//

  func.func private @zstate(%dev: !llvm.ptr, %z: i64) -> !llvm.ptr {
    %a = layout.load %dev, @blk_dev::@zones : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @blk_zstate
    %o = arith.muli %z, %sz : i64
    %p = llvm.getelementptr %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Zone a request is serialised on: a write or zone management op of a
  // host-managed device aimed at a sequential-write-required zone; -1
  // otherwise.
  func.func private @zone_of(%dev: !llvm.ptr, %req: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %model = layout.load %dev, @blk_dev::@zmodel : !llvm.ptr -> i64
    %zones = layout.load %dev, @blk_dev::@zones : !llvm.ptr -> !llvm.ptr
    %hm = arith.cmpi eq, %model, %c1 : i64
    %have = llvm.icmp "ne" %zones, %null : !llvm.ptr
    %ser = func.call @op_has(%op, %c32) : (i64, i64) -> i1
    %a = arith.andi %hm, %have : i1
    %b = arith.andi %a, %ser : i1
    %r = scf.if %b -> (i64) {
      %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
      %zs = layout.load %dev, @blk_dev::@zsectors : !llvm.ptr -> i64
      %nz = layout.load %dev, @blk_dev::@nzones : !llvm.ptr -> i64
      %z = arith.divui %sector, %zs : i64
      %in = arith.cmpi ult, %z, %nz : i64
      %v = scf.if %in -> (i64) {
        %st = func.call @zstate(%dev, %z) : (!llvm.ptr, i64) -> !llvm.ptr
        %t = layout.load %st, @blk_zstate::@type : !llvm.ptr -> i64
        %swr = arith.cmpi eq, %t, %c2 : i64
        %x = arith.select %swr, %z, %m1 : i64
        scf.yield %x : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  // Dispatch of a dequeued request (its queue's lock held): true when its
  // zone is free or already its own (the request then holds it), else the
  // request waits in the zone's FIFO.
  func.func private @zone_admit(%dev: !llvm.ptr, %req: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %z = layout.load %req, @blk_req::@zone : !llvm.ptr -> i64
    %none = arith.cmpi slt, %z, %c0 : i64
    %r = scf.if %none -> (i1) {
      scf.yield %true : i1
    } else {
      %l = layout.addr %dev, @blk_dev::@zlock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
      %st = func.call @zstate(%dev, %z) : (!llvm.ptr, i64) -> !llvm.ptr
      %h = layout.load %st, @blk_zstate::@holder : !llvm.ptr -> !llvm.ptr
      %free = llvm.icmp "eq" %h, %null : !llvm.ptr
      %mine = llvm.icmp "eq" %h, %req : !llvm.ptr
      %ok = arith.ori %free, %mine : i1
      scf.if %ok {
        layout.store %req, %st, @blk_zstate::@holder : !llvm.ptr, !llvm.ptr
      } else {
        %node = func.call @req_node(%req) : (!llvm.ptr) -> !llvm.ptr
        layout.store %null, %node, @bf_node::@next : !llvm.ptr, !llvm.ptr
        %tail = layout.load %st, @blk_zstate::@wtail : !llvm.ptr -> !llvm.ptr
        %empty = llvm.icmp "eq" %tail, %null : !llvm.ptr
        scf.if %empty {
          layout.store %node, %st, @blk_zstate::@whead : !llvm.ptr, !llvm.ptr
        } else {
          layout.store %node, %tail, @bf_node::@next : !llvm.ptr, !llvm.ptr
        }
        layout.store %node, %st, @blk_zstate::@wtail : !llvm.ptr, !llvm.ptr
      }
      func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
      %waits = arith.xori %ok, %true : i1
      scf.if %waits {
        func.call @stat_inc(%dev, %c10) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %ok : i1
    }
    return %r : i1
  }

  //===-- dispatch ------------------------------------------------------===//

  // Backlog cost of a request's next command (sectors): the rest of an
  // IN/OUT/ZONE_APPEND transfer up to what one command can carry, 8 for a
  // range, 1 for the rest.
  func.func private @req_cost(%dev: !llvm.ptr, %req: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %kind = func.call @op_kind(%op) : (i64) -> i64
    %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
    %ns = layout.load %req, @blk_req::@nsectors : !llvm.ptr -> i64
    %cur = layout.load %req, @blk_req::@cur : !llvm.ptr -> i64
    %segcap = layout.load %dev, @blk_dev::@segcap : !llvm.ptr -> i64
    %sizemax = layout.load %dev, @blk_dev::@size_max : !llvm.ptr -> i64
    %done = arith.subi %cur, %sector : i64
    %rest = arith.subi %ns, %done : i64
    %cb = arith.muli %segcap, %sizemax : i64
    %cs = arith.shrui %cb, %c9 : i64
    %r0 = arith.minui %rest, %cs : i64
    %r1 = arith.maxui %r0, %c1 : i64
    %isrw = arith.cmpi eq, %kind, %c1 : i64
    %isapp = arith.cmpi eq, %kind, %c5 : i64
    %data = arith.ori %isrw, %isapp : i1
    %isrange = arith.cmpi eq, %kind, %c2 : i64
    %o = arith.select %isrange, %c8, %c1 : i64
    %r = arith.select %data, %r1, %o : i64
    return %r : i64
  }

  // Data pieces of the next command from span (si, so): at most segmax
  // pieces of at most sizemax bytes, `limit` bytes in all.  Returns
  // (pieces, bytes, next si, next so).
  func.func private @plan_rw(%bufs: !llvm.ptr, %nbufs: i64, %si: i64, %so: i64, %segmax: i64, %sizemax: i64, %limit: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r:4 = scf.while (%np = %c0, %by = %c0, %i = %si, %o = %so) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %room = arith.cmpi ult, %np, %segmax : i64
      %left = arith.cmpi ult, %i, %nbufs : i64
      %under = arith.cmpi ult, %by, %limit : i64
      %g0 = arith.andi %room, %left : i1
      %go = arith.andi %g0, %under : i1
      scf.condition(%go) %np, %by, %i, %o : i64, i64, i64, i64
    } do {
    ^bb0(%np0: i64, %by0: i64, %i0: i64, %o0: i64):
      %len = func.call @span_len(%bufs, %i0) : (!llvm.ptr, i64) -> i64
      %rest = arith.subi %len, %o0 : i64
      %p0 = arith.minui %rest, %sizemax : i64
      %lim = arith.subi %limit, %by0 : i64
      %piece = arith.minui %p0, %lim : i64
      %o1 = arith.addi %o0, %piece : i64
      %done = arith.cmpi eq, %o1, %len : i64
      %i1 = arith.addi %i0, %c1 : i64
      %ni = arith.select %done, %i1, %i0 : i64
      %no = arith.select %done, %c0, %o1 : i64
      %np1 = arith.addi %np0, %c1 : i64
      %by1 = arith.addi %by0, %piece : i64
      scf.yield %np1, %by1, %ni, %no : i64, i64, i64, i64
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // Writes the np pieces plan_rw chose from (si, so) into sg slots
  // slot0.. by the same rule.
  func.func private @fill_rw(%sg: !llvm.ptr, %slot0: i64, %bufs: !llvm.ptr, %si: i64, %so: i64, %np: i64, %sizemax: i64, %limit: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %end:3 = scf.for %j = %c0 to %np step %c1 iter_args(%pi = %si, %po = %so, %by = %c0) -> (i64, i64, i64) : i64 {
      %base = func.call @span_base(%bufs, %pi) : (!llvm.ptr, i64) -> !llvm.ptr
      %len = func.call @span_len(%bufs, %pi) : (!llvm.ptr, i64) -> i64
      %rest = arith.subi %len, %po : i64
      %p0 = arith.minui %rest, %sizemax : i64
      %lim = arith.subi %limit, %by : i64
      %piece = arith.minui %p0, %lim : i64
      %addr = llvm.getelementptr %base[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %slot = arith.addi %slot0, %j : i64
      func.call @sg_set(%sg, %slot, %addr, %piece) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %po1 = arith.addi %po, %piece : i64
      %done = arith.cmpi eq, %po1, %len : i64
      %pi1 = arith.addi %pi, %c1 : i64
      %npi = arith.select %done, %pi1, %pi : i64
      %npo = arith.select %done, %c0, %po1 : i64
      %by1 = arith.addi %by, %piece : i64
      scf.yield %npi, %npo, %by1 : i64, i64, i64
    }
    return
  }

  // Back merge (queue lock held): requests next in line that continue the
  // command's transfer [.., end) with the same op, in the same zone of a
  // host-managed device, not started, whose whole data fits the segments
  // left.  Next in line is the head of `req`'s class, or for a
  // zone-serialised request the head of its zone's waiters (they queued
  // behind it).  Returns (segments, bytes) used after the merges.
  func.func private @merge_back(%dev: !llvm.ptr, %q: !llvm.ptr, %req: !llvm.ptr, %sg: !llvm.ptr, %used0: i64, %bytes0: i64, %start: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %big = arith.constant 9223372036854775807 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %bf = layout.addr %q, @blk_queue::@bf : !llvm.ptr
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %cls = layout.load %req, @blk_req::@class : !llvm.ptr -> i64
    %segcap = layout.load %dev, @blk_dev::@segcap : !llvm.ptr -> i64
    %sizemax = layout.load %dev, @blk_dev::@size_max : !llvm.ptr -> i64
    %model = layout.load %dev, @blk_dev::@zmodel : !llvm.ptr -> i64
    %zs0 = layout.load %dev, @blk_dev::@zsectors : !llvm.ptr -> i64
    %zs = arith.maxui %zs0, %c1 : i64
    %hm = arith.cmpi eq, %model, %c1 : i64
    %zone0 = arith.divui %start, %zs : i64
    %rz = layout.load %req, @blk_req::@zone : !llvm.ptr -> i64
    %zoned = arith.cmpi sge, %rz, %c0 : i64
    %zl = layout.addr %dev, @blk_dev::@zlock : !llvm.ptr
    %zst = scf.if %zoned -> (!llvm.ptr) {
      %x = func.call @zstate(%dev, %rz) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %zfl = scf.if %zoned -> (i64) {
      %x = func.call @spin_lock_irqsave(%zl) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %r:4 = scf.while (%used = %used0, %bytes = %bytes0, %tail = %req, %go = %true) : (i64, i64, !llvm.ptr, i1) -> (i64, i64, !llvm.ptr, i1) {
      scf.condition(%go) %used, %bytes, %tail, %go : i64, i64, !llvm.ptr, i1
    } do {
    ^bb0(%u0: i64, %b0: i64, %t0: !llvm.ptr, %g0: i1):
      %node = scf.if %zoned -> (!llvm.ptr) {
        %x = layout.load %zst, @blk_zstate::@whead : !llvm.ptr -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      } else {
        %x = llvm.call @bf_peek(%bf, %cls) : (!llvm.ptr, i64) -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      }
      %empty = llvm.icmp "eq" %node, %null : !llvm.ptr
      %room = arith.subi %segcap, %u0 : i64
      %noroom = arith.cmpi eq, %room, %c0 : i64
      %stop0 = arith.ori %empty, %noroom : i1
      %res:4 = scf.if %stop0 -> (i64, i64, !llvm.ptr, i1) {
        scf.yield %u0, %b0, %t0, %false : i64, i64, !llvm.ptr, i1
      } else {
        %s = func.call @node_req(%node) : (!llvm.ptr) -> !llvm.ptr
        %sop = layout.load %s, @blk_req::@op : !llvm.ptr -> i64
        %ssec = layout.load %s, @blk_req::@sector : !llvm.ptr -> i64
        %sfl = layout.load %s, @blk_req::@flags : !llvm.ptr -> i64
        %sbufs = layout.load %s, @blk_req::@bufs : !llvm.ptr -> !llvm.ptr
        %snb = layout.load %s, @blk_req::@nbufs : !llvm.ptr -> i64
        %sns = layout.load %s, @blk_req::@nsectors : !llvm.ptr -> i64
        %secs = arith.shrui %b0, %c9 : i64
        %end = arith.addi %start, %secs : i64
        %sameop = arith.cmpi eq, %sop, %op : i64
        %next = arith.cmpi eq, %ssec, %end : i64
        %st0 = arith.andi %sfl, %c6 : i64
        %fresh = arith.cmpi eq, %st0, %c0 : i64
        %szone = arith.divui %ssec, %zs : i64
        %samez0 = arith.cmpi eq, %szone, %zone0 : i64
        %nothm = arith.xori %hm, %true : i1
        %samez = arith.ori %samez0, %nothm : i1
        %k0 = arith.andi %sameop, %next : i1
        %k1 = arith.andi %fresh, %samez : i1
        %cand = arith.andi %k0, %k1 : i1
        %out:4 = scf.if %cand -> (i64, i64, !llvm.ptr, i1) {
          %np, %by, %si, %so = func.call @plan_rw(%sbufs, %snb, %c0, %c0, %room, %sizemax, %big) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
          %fits = arith.cmpi eq, %si, %snb : i64
          %o2:4 = scf.if %fits -> (i64, i64, !llvm.ptr, i1) {
            scf.if %zoned {
              %nx = layout.load %node, @bf_node::@next : !llvm.ptr -> !llvm.ptr
              layout.store %nx, %zst, @blk_zstate::@whead : !llvm.ptr, !llvm.ptr
              %lastw = llvm.icmp "eq" %nx, %null : !llvm.ptr
              scf.if %lastw {
                layout.store %null, %zst, @blk_zstate::@wtail : !llvm.ptr, !llvm.ptr
              }
            } else {
              %taken = llvm.call @bf_take(%bf, %cls) : (!llvm.ptr, i64) -> !llvm.ptr
            }
            %slot0 = arith.addi %u0, %c1 : i64
            func.call @fill_rw(%sg, %slot0, %sbufs, %c0, %c0, %np, %sizemax, %big) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
            layout.store %s, %t0, @blk_req::@mnext : !llvm.ptr, !llvm.ptr
            layout.store %null, %s, @blk_req::@mnext : !llvm.ptr, !llvm.ptr
            func.call @flag_set(%s, %c6) : (!llvm.ptr, i64) -> ()
            layout.store %snb, %s, @blk_req::@si : i64, !llvm.ptr
            %send = arith.addi %ssec, %sns : i64
            layout.store %send, %s, @blk_req::@cur : i64, !llvm.ptr
            func.call @stat_inc(%dev, %c8) : (!llvm.ptr, i64) -> ()
            %u1 = arith.addi %u0, %np : i64
            %b1 = arith.addi %b0, %by : i64
            scf.yield %u1, %b1, %s, %true : i64, i64, !llvm.ptr, i1
          } else {
            scf.yield %u0, %b0, %t0, %false : i64, i64, !llvm.ptr, i1
          }
          scf.yield %o2#0, %o2#1, %o2#2, %o2#3 : i64, i64, !llvm.ptr, i1
        } else {
          scf.yield %u0, %b0, %t0, %false : i64, i64, !llvm.ptr, i1
        }
        scf.yield %out#0, %out#1, %out#2, %out#3 : i64, i64, !llvm.ptr, i1
      }
      scf.yield %res#0, %res#1, %res#2, %res#3 : i64, i64, !llvm.ptr, i1
    }
    scf.if %zoned {
      func.call @spin_unlock_irqrestore(%zl, %zfl) : (!llvm.ptr, i64) -> ()
    }
    return %r#0, %r#1 : i64, i64
  }

  // IN / OUT: the next command from the request's cursor, split at seg cap
  // and size_max; a split that is not the last piece ends on a physical
  // block boundary (offset by the alignment offset) when one lies inside
  // the piece.  Returns whether the request is fully built.
  func.func private @build_rw(%dev: !llvm.ptr, %q: !llvm.ptr, %req: !llvm.ptr, %cmd: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %big = arith.constant 9223372036854775807 : i64
    %true = arith.constant true
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %bufs = layout.load %req, @blk_req::@bufs : !llvm.ptr -> !llvm.ptr
    %nbufs = layout.load %req, @blk_req::@nbufs : !llvm.ptr -> i64
    %si = layout.load %req, @blk_req::@si : !llvm.ptr -> i64
    %so = layout.load %req, @blk_req::@so : !llvm.ptr -> i64
    %cur = layout.load %req, @blk_req::@cur : !llvm.ptr -> i64
    %cls = layout.load %req, @blk_req::@class : !llvm.ptr -> i64
    %segcap = layout.load %dev, @blk_dev::@segcap : !llvm.ptr -> i64
    %sizemax = layout.load %dev, @blk_dev::@size_max : !llvm.ptr -> i64
    %pbs = layout.load %dev, @blk_dev::@pbs : !llvm.ptr -> i64
    %aob = layout.load %dev, @blk_dev::@align_off : !llvm.ptr -> i64
    %isin = arith.cmpi eq, %op, %c0 : i64
    %np0, %by0, %si0, %so0 = func.call @plan_rw(%bufs, %nbufs, %si, %so, %segcap, %sizemax, %big) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %more0 = arith.cmpi ult, %si0, %nbufs : i64
    %limit = scf.if %more0 -> (i64) {
      %pbs0 = arith.shrui %pbs, %c9 : i64
      %pbss = arith.maxui %pbs0, %c1 : i64
      %ao0 = arith.shrui %aob, %c9 : i64
      %ao = arith.remui %ao0, %pbss : i64
      %secs0 = arith.shrui %by0, %c9 : i64
      %end0 = arith.addi %cur, %secs0 : i64
      %e1 = arith.addi %end0, %pbss : i64
      %e2 = arith.subi %e1, %ao : i64
      %rem = arith.remui %e2, %pbss : i64
      %bnd = arith.subi %end0, %rem : i64
      %unal = arith.cmpi ne, %rem, %c0 : i64
      %inside = arith.cmpi ugt, %bnd, %cur : i64
      %adjust = arith.andi %unal, %inside : i1
      %tsec = arith.subi %bnd, %cur : i64
      %tbytes = arith.shli %tsec, %c9 : i64
      %lim = arith.select %adjust, %tbytes, %big : i64
      scf.yield %lim : i64
    } else {
      scf.yield %big : i64
    }
    %trim = arith.cmpi ne, %limit, %big : i64
    %np, %by, %si1, %so1 = scf.if %trim -> (i64, i64, i64, i64) {
      %a, %b, %c, %d = func.call @plan_rw(%bufs, %nbufs, %si, %so, %segcap, %sizemax, %limit) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      scf.yield %a, %b, %c, %d : i64, i64, i64, i64
    } else {
      scf.yield %np0, %by0, %si0, %so0 : i64, i64, i64, i64
    }
    %sg = func.call @cmd_sg(%cmd) : (!llvm.ptr) -> !llvm.ptr
    %hdrb = layout.size @blk_hdr
    func.call @sg_set(%sg, %c0, %cmd, %hdrb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @fill_rw(%sg, %c1, %bufs, %si, %so, %np, %sizemax, %limit) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %hdr = layout.addr %cmd, @blk_cmd::@hdr : !llvm.ptr
    layout.store %cur, %hdr, @blk_hdr::@sector : i64, !llvm.ptr
    %more = arith.cmpi ult, %si1, %nbufs : i64
    %last = arith.xori %more, %true : i1
    %notra = arith.cmpi ne, %cls, %c3 : i64
    %bf = layout.addr %q, @blk_queue::@bf : !llvm.ptr
    %queued = llvm.call @bf_count(%bf) : (!llvm.ptr) -> i64
    %waiting = arith.cmpi ne, %queued, %c0 : i64
    %zone = layout.load %req, @blk_req::@zone : !llvm.ptr -> i64
    %zoned = arith.cmpi sge, %zone, %c0 : i64
    %possible = arith.ori %waiting, %zoned : i1
    %eligible = arith.andi %last, %notra : i1
    %canmerge = arith.andi %eligible, %possible : i1
    %used, %bytes = scf.if %canmerge -> (i64, i64) {
      %u, %b = func.call @merge_back(%dev, %q, %req, %sg, %np, %by, %cur) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i64)
      scf.yield %u, %b : i64, i64
    } else {
      scf.yield %np, %by : i64, i64
    }
    %slot = arith.addi %used, %c1 : i64
    %st = layout.addr %cmd, @blk_cmd::@status : !llvm.ptr
    func.call @sg_set(%sg, %slot, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %nout = arith.select %isin, %c1, %slot : i64
    %nin = arith.select %isin, %slot, %c1 : i64
    layout.store %nout, %cmd, @blk_cmd::@n_out : i64, !llvm.ptr
    layout.store %nin, %cmd, @blk_cmd::@n_in : i64, !llvm.ptr
    layout.store %used, %cmd, @blk_cmd::@nseg : i64, !llvm.ptr
    %exp = arith.select %isin, %bytes, %c0 : i64
    layout.store %exp, %cmd, @blk_cmd::@written : i64, !llvm.ptr
    layout.store %si1, %req, @blk_req::@si : i64, !llvm.ptr
    layout.store %so1, %req, @blk_req::@so : i64, !llvm.ptr
    %secs = arith.shrui %by, %c9 : i64
    %cur1 = arith.addi %cur, %secs : i64
    layout.store %cur1, %req, @blk_req::@cur : i64, !llvm.ptr
    return %last : i1
  }

  // DISCARD / WRITE_ZEROES / SECURE_ERASE: one {sector, count, flags 0}
  // segment of at most the device maximum; a secure-erase piece that is not
  // the last ends on secure_erase_sector_alignment when it can.
  func.func private @build_range(%dev: !llvm.ptr, %req: !llvm.ptr, %cmd: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %z32 = arith.constant 0 : i32
    %u32max = arith.constant 4294967295 : i64
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
    %count = layout.load %req, @blk_req::@nsectors : !llvm.ptr -> i64
    %cur = layout.load %req, @blk_req::@cur : !llvm.ptr -> i64
    %isdisc = arith.cmpi eq, %op, %c11 : i64
    %isse = arith.cmpi eq, %op, %c14 : i64
    %md = layout.load %dev, @blk_dev::@max_discard : !llvm.ptr -> i64
    %mz = layout.load %dev, @blk_dev::@max_wzeroes : !llvm.ptr -> i64
    %ms = layout.load %dev, @blk_dev::@se_max : !llvm.ptr -> i64
    %ma = arith.select %isdisc, %md, %mz : i64
    %m0 = arith.select %isse, %ms, %ma : i64
    %zero = arith.cmpi eq, %m0, %c0 : i64
    %m1 = arith.select %zero, %u32max, %m0 : i64
    %max = arith.minui %m1, %u32max : i64
    %end = arith.addi %sector, %count : i64
    %left = arith.subi %end, %cur : i64
    %n0 = arith.minui %left, %max : i64
    %al = layout.load %dev, @blk_dev::@se_align : !llvm.ptr -> i64
    %al1 = arith.maxui %al, %c1 : i64
    %e0 = arith.addi %cur, %n0 : i64
    %rem = arith.remui %e0, %al1 : i64
    %b = arith.subi %e0, %rem : i64
    %short = arith.cmpi ult, %n0, %left : i64
    %inside = arith.cmpi ugt, %b, %cur : i64
    %a0 = arith.andi %isse, %short : i1
    %trim = arith.andi %a0, %inside : i1
    %nb = arith.subi %b, %cur : i64
    %n = arith.select %trim, %nb, %n0 : i64
    %seg = layout.addr %cmd, @blk_cmd::@dseg : !llvm.ptr
    layout.store %cur, %seg, @blk_dseg::@sector : i64, !llvm.ptr
    %n32 = arith.trunci %n : i64 to i32
    layout.store %n32, %seg, @blk_dseg::@sectors : i32, !llvm.ptr
    layout.store %z32, %seg, @blk_dseg::@flags : i32, !llvm.ptr
    %sg = func.call @cmd_sg(%cmd) : (!llvm.ptr) -> !llvm.ptr
    %st = layout.addr %cmd, @blk_cmd::@status : !llvm.ptr
    %hdrb = layout.size @blk_hdr
    %segb = layout.size @blk_dseg
    func.call @sg_set(%sg, %c0, %cmd, %hdrb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c1, %seg, %segb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c2, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    layout.store %c2, %cmd, @blk_cmd::@n_out : i64, !llvm.ptr
    layout.store %c1, %cmd, @blk_cmd::@n_in : i64, !llvm.ptr
    %cur1 = arith.addi %cur, %n : i64
    layout.store %cur1, %req, @blk_req::@cur : i64, !llvm.ptr
    %done = arith.cmpi eq, %cur1, %end : i64
    return %done : i1
  }

  // FLUSH, GET_ID (20 device-written bytes), GET_LIFETIME (6), ZONE_REPORT
  // (the whole buffer) and the zone management ops: one command.
  func.func private @build_single(%req: !llvm.ptr, %cmd: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c26 = arith.constant 26 : i64
    %c128 = arith.constant 128 : i64
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
    %isid = arith.cmpi eq, %op, %c8 : i64
    %islt = arith.cmpi eq, %op, %c10 : i64
    %isrep = arith.cmpi eq, %op, %c16 : i64
    %isall = arith.cmpi eq, %op, %c26 : i64
    %data = func.call @op_has(%op, %c128) : (i64, i64) -> i1
    // ZONE_REPORT and the zone ops name a sector; ZONE_RESET_ALL and the
    // rest use 0.
    %kind = func.call @op_kind(%op) : (i64) -> i64
    %c4 = arith.constant 4 : i64
    %iszm = arith.cmpi eq, %kind, %c4 : i64
    %named0 = arith.ori %iszm, %isrep : i1
    %true = arith.constant true
    %notall = arith.xori %isall, %true : i1
    %named = arith.andi %named0, %notall : i1
    %hsec = arith.select %named, %sector, %c0 : i64
    %hdr = layout.addr %cmd, @blk_cmd::@hdr : !llvm.ptr
    layout.store %hsec, %hdr, @blk_hdr::@sector : i64, !llvm.ptr
    %sg = func.call @cmd_sg(%cmd) : (!llvm.ptr) -> !llvm.ptr
    %st = layout.addr %cmd, @blk_cmd::@status : !llvm.ptr
    %hdrb = layout.size @blk_hdr
    func.call @sg_set(%sg, %c0, %cmd, %hdrb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    scf.if %data {
      %bufs = layout.load %req, @blk_req::@bufs : !llvm.ptr -> !llvm.ptr
      %base = func.call @span_base(%bufs, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %blen = func.call @span_len(%bufs, %c0) : (!llvm.ptr, i64) -> i64
      %l0 = arith.select %islt, %c6, %blen : i64
      %len = arith.select %isid, %c20, %l0 : i64
      func.call @sg_set(%sg, %c1, %base, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sg_set(%sg, %c2, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      layout.store %c2, %cmd, @blk_cmd::@n_in : i64, !llvm.ptr
      layout.store %len, %cmd, @blk_cmd::@written : i64, !llvm.ptr
    } else {
      func.call @sg_set(%sg, %c1, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      layout.store %c1, %cmd, @blk_cmd::@n_in : i64, !llvm.ptr
    }
    layout.store %c1, %cmd, @blk_cmd::@n_out : i64, !llvm.ptr
    return
  }

  // ZONE_APPEND: the whole transfer in one command (validated to fit); the
  // device writes the sector it chose, then the status byte, into the
  // 9 bytes @zsector..@status.
  func.func private @build_append(%dev: !llvm.ptr, %req: !llvm.ptr, %cmd: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %big = arith.constant 9223372036854775807 : i64
    %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
    %bufs = layout.load %req, @blk_req::@bufs : !llvm.ptr -> !llvm.ptr
    %nbufs = layout.load %req, @blk_req::@nbufs : !llvm.ptr -> i64
    %ns = layout.load %req, @blk_req::@nsectors : !llvm.ptr -> i64
    %segcap = layout.load %dev, @blk_dev::@segcap : !llvm.ptr -> i64
    %sizemax = layout.load %dev, @blk_dev::@size_max : !llvm.ptr -> i64
    %np, %by, %si, %so = func.call @plan_rw(%bufs, %nbufs, %c0, %c0, %segcap, %sizemax, %big) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %hdr = layout.addr %cmd, @blk_cmd::@hdr : !llvm.ptr
    layout.store %sector, %hdr, @blk_hdr::@sector : i64, !llvm.ptr
    %sg = func.call @cmd_sg(%cmd) : (!llvm.ptr) -> !llvm.ptr
    %hdrb = layout.size @blk_hdr
    func.call @sg_set(%sg, %c0, %cmd, %hdrb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @fill_rw(%sg, %c1, %bufs, %c0, %c0, %np, %sizemax, %big) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %slot = arith.addi %np, %c1 : i64
    %zp = layout.addr %cmd, @blk_cmd::@zsector : !llvm.ptr
    func.call @sg_set(%sg, %slot, %zp, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    layout.store %slot, %cmd, @blk_cmd::@n_out : i64, !llvm.ptr
    layout.store %c1, %cmd, @blk_cmd::@n_in : i64, !llvm.ptr
    layout.store %np, %cmd, @blk_cmd::@nseg : i64, !llvm.ptr
    layout.store %c8, %cmd, @blk_cmd::@written : i64, !llvm.ptr
    layout.store %nbufs, %req, @blk_req::@si : i64, !llvm.ptr
    %end = arith.addi %sector, %ns : i64
    layout.store %end, %req, @blk_req::@cur : i64, !llvm.ptr
    return
  }

  // Builds the request's next command into the free slot `cmd` (queue lock
  // held).  The request's build hold passes to the command that completes
  // its build; an earlier command adds a pending count, and the request
  // goes back to the backlog with its cursor (a zone-serialised one waits
  // for its command instead: zone_release re-queues it).
  func.func private @build_cmd(%dev: !llvm.ptr, %q: !llvm.ptr, %req: !llvm.ptr, %cmd: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %cls = layout.load %req, @blk_req::@class : !llvm.ptr -> i64
    %zone = layout.load %req, @blk_req::@zone : !llvm.ptr -> i64
    %hdr = layout.addr %cmd, @blk_cmd::@hdr : !llvm.ptr
    %t32 = arith.trunci %op : i64 to i32
    layout.store %t32, %hdr, @blk_hdr::@type : i32, !llvm.ptr
    layout.store %z32, %hdr, @blk_hdr::@ioprio : i32, !llvm.ptr
    layout.store %c0, %cmd, @blk_cmd::@zsector : i64, !llvm.ptr
    layout.store %c0, %cmd, @blk_cmd::@status : i64, !llvm.ptr
    layout.store %req, %cmd, @blk_cmd::@req : !llvm.ptr, !llvm.ptr
    layout.store %q, %cmd, @blk_cmd::@queue : !llvm.ptr, !llvm.ptr
    layout.store %cls, %cmd, @blk_cmd::@class : i64, !llvm.ptr
    layout.store %c0, %cmd, @blk_cmd::@nseg : i64, !llvm.ptr
    layout.store %c0, %cmd, @blk_cmd::@written : i64, !llvm.ptr
    layout.store %zone, %cmd, @blk_cmd::@zone : i64, !llvm.ptr
    layout.store %null, %req, @blk_req::@mnext : !llvm.ptr, !llvm.ptr
    %kind = func.call @op_kind(%op) : (i64) -> i64
    %isrw = arith.cmpi eq, %kind, %c1 : i64
    %isrange = arith.cmpi eq, %kind, %c2 : i64
    %isapp = arith.cmpi eq, %kind, %c5 : i64
    %done = scf.if %isrw -> (i1) {
      %d = func.call @build_rw(%dev, %q, %req, %cmd) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
      scf.yield %d : i1
    } else {
      %d2 = scf.if %isrange -> (i1) {
        %d = func.call @build_range(%dev, %req, %cmd) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
        scf.yield %d : i1
      } else {
        scf.if %isapp {
          func.call @build_append(%dev, %req, %cmd) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        } else {
          func.call @build_single(%req, %cmd) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        scf.yield %true : i1
      }
      scf.yield %d2 : i1
    }
    %flags = layout.load %req, @blk_req::@flags : !llvm.ptr -> i64
    %st0 = arith.andi %flags, %c2 : i64
    %first = arith.cmpi eq, %st0, %c0 : i64
    %more = arith.xori %done, %true : i1
    %split = arith.andi %first, %more : i1
    scf.if %split {
      func.call @stat_inc(%dev, %c2) : (!llvm.ptr, i64) -> ()
    }
    %fb = arith.select %done, %c4, %c0 : i64
    %f1 = arith.ori %flags, %c2 : i64
    %f2 = arith.ori %f1, %fb : i64
    layout.store %f2, %req, @blk_req::@flags : i64, !llvm.ptr
    func.call @stat_inc(%dev, %c1) : (!llvm.ptr, i64) -> ()
    scf.if %more {
      %pp = layout.addr %req, @blk_req::@pending : !llvm.ptr
      %old = llvm.atomicrmw add %pp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %free = arith.cmpi slt, %zone, %c0 : i64
      scf.if %free {
        %bf = layout.addr %q, @blk_queue::@bf : !llvm.ptr
        %node = func.call @req_node(%req) : (!llvm.ptr) -> !llvm.ptr
        %cost = func.call @req_cost(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
        %e = llvm.call @bf_enqueue(%bf, %cls, %node, %cost) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      }
    }
    return
  }

  // The next command to post (queue lock held): (command | null, keep
  // dispatching).  None while the queue is plugged, at its depth limit or
  // out of slots, or the backlog (within the read-ahead cap) is empty; a
  // request that must wait for its zone yields none but lets dispatch
  // continue.
  func.func private @next_cmd(%dev: !llvm.ptr, %q: !llvm.ptr) -> (!llvm.ptr, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %plugged = layout.load %q, @blk_queue::@plugged : !llvm.ptr -> i64
    %nfree = layout.load %q, @blk_queue::@nfree : !llvm.ptr -> i64
    %bq = layout.addr %q, @blk_queue::@bq : !llvm.ptr
    %full = llvm.call @bq_full(%bq) : (!llvm.ptr) -> i1
    %isplug = arith.cmpi ne, %plugged, %c0 : i64
    %nofree = arith.cmpi eq, %nfree, %c0 : i64
    %stop0 = arith.ori %isplug, %nofree : i1
    %stop = arith.ori %stop0, %full : i1
    %r:2 = scf.if %stop -> (!llvm.ptr, i1) {
      scf.yield %null, %false : !llvm.ptr, i1
    } else {
      %bf = layout.addr %q, @blk_queue::@bf : !llvm.ptr
      %depth = llvm.call @bq_depth(%bq) : (!llvm.ptr) -> i64
      %pf = layout.load %q, @blk_queue::@ra_inflight : !llvm.ptr -> i64
      %quarter = arith.divui %depth, %c4 : i64
      %cap = arith.maxui %quarter, %c1 : i64
      %pfok = arith.cmpi ult, %pf, %cap : i64
      %mask = arith.select %pfok, %c15, %c7 : i64
      %node = llvm.call @bf_dequeue(%bf, %mask) : (!llvm.ptr, i64) -> !llvm.ptr
      %empty = llvm.icmp "eq" %node, %null : !llvm.ptr
      %x:2 = scf.if %empty -> (!llvm.ptr, i1) {
        scf.yield %null, %false : !llvm.ptr, i1
      } else {
        %req = func.call @node_req(%node) : (!llvm.ptr) -> !llvm.ptr
        %ok = func.call @zone_admit(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i1
        %y:2 = scf.if %ok -> (!llvm.ptr, i1) {
          %cmd = func.call @pool_get(%q) : (!llvm.ptr) -> !llvm.ptr
          func.call @build_cmd(%dev, %q, %req, %cmd) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
          scf.yield %cmd, %true : !llvm.ptr, i1
        } else {
          scf.yield %null, %true : !llvm.ptr, i1
        }
        scf.yield %y#0, %y#1 : !llvm.ptr, i1
      }
      scf.yield %x#0, %x#1 : !llvm.ptr, i1
    }
    return %r#0, %r#1 : !llvm.ptr, i1
  }

  // Posts a built command (queue lock held).  Returns the dispatch state
  // after it: (posted, failed list, watchdog wake, keep dispatching).
  func.func private @post_cmd(%q: !llvm.ptr, %cmd: !llvm.ptr, %now: i64, %n0: i64, %f0: !llvm.ptr, %w0: i1) -> (i64, !llvm.ptr, i1, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %enospc = arith.constant -28 : i64
    %eagain = arith.constant -11 : i64
    %true = arith.constant true
    %false = arith.constant false
    %vq = layout.load %q, @blk_queue::@vq : !llvm.ptr -> !llvm.ptr
    %dev = layout.load %q, @blk_queue::@dev : !llvm.ptr -> !llvm.ptr
    %bq = layout.addr %q, @blk_queue::@bq : !llvm.ptr
    %cls = layout.load %cmd, @blk_cmd::@class : !llvm.ptr -> i64
    %sg = func.call @cmd_sg(%cmd) : (!llvm.ptr) -> !llvm.ptr
    %nout = layout.load %cmd, @blk_cmd::@n_out : !llvm.ptr -> i64
    %nin = layout.load %cmd, @blk_cmd::@n_in : !llvm.ptr -> i64
    %tok = llvm.ptrtoint %cmd : !llvm.ptr to i64
    %rc = io.submit %vq, %sg out %nout in %nin token %tok
    %posted = arith.cmpi eq, %rc, %c0 : i64
    %nospc = arith.cmpi eq, %rc, %enospc : i64
    %again = arith.cmpi eq, %rc, %eagain : i64
    %later = arith.ori %nospc, %again : i1
    %o:4 = scf.if %posted -> (i64, !llvm.ptr, i1, i1) {
      %bnode = layout.addr %cmd, @blk_cmd::@bq_node : !llvm.ptr
      llvm.call @bq_start(%bq, %bnode, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %ispf = arith.cmpi eq, %cls, %c3 : i64
      scf.if %ispf {
        %pf = layout.load %q, @blk_queue::@ra_inflight : !llvm.ptr -> i64
        %pf1 = arith.addi %pf, %c1 : i64
        layout.store %pf1, %q, @blk_queue::@ra_inflight : i64, !llvm.ptr
      }
      %fa5 = layout.addr %dev, @blk_dev::@inflight : !llvm.ptr
      %was = llvm.atomicrmw add %fa5, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
      %first = arith.cmpi eq, %was, %c0 : i64
      %w1 = arith.ori %w0, %first : i1
      %n1 = arith.addi %n0, %c1 : i64
      scf.yield %n1, %f0, %w1, %true : i64, !llvm.ptr, i1, i1
    } else {
      %o2:4 = scf.if %later -> (i64, !llvm.ptr, i1, i1) {
        layout.store %cmd, %q, @blk_queue::@stalled : !llvm.ptr, !llvm.ptr
        scf.yield %n0, %f0, %w0, %false : i64, !llvm.ptr, i1, i1
      } else {
        layout.store %rc, %cmd, @blk_cmd::@status : i64, !llvm.ptr
        layout.store %f0, %cmd, @blk_cmd::@link : !llvm.ptr, !llvm.ptr
        scf.yield %n0, %cmd, %w0, %true : i64, !llvm.ptr, i1, i1
      }
      scf.yield %o2#0, %o2#1, %o2#2, %o2#3 : i64, !llvm.ptr, i1, i1
    }
    return %o#0, %o#1, %o#2, %o#3 : i64, !llvm.ptr, i1, i1
  }

  // Posts commands while slots, the ring and the backlog allow (queue lock
  // held), the stalled command first.  Returns (posted, failed list,
  // watchdog wake needed).
  func.func private @dispatch(%q: !llvm.ptr) -> (i64, !llvm.ptr, i1) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %bf = layout.addr %q, @blk_queue::@bf : !llvm.ptr
    %waiting = llvm.call @bf_count(%bf) : (!llvm.ptr) -> i64
    %plug = layout.load %q, @blk_queue::@plugged : !llvm.ptr -> i64
    %stalled = layout.load %q, @blk_queue::@stalled : !llvm.ptr -> !llvm.ptr
    %queued = arith.cmpi ne, %waiting, %c0 : i64
    %open = arith.cmpi eq, %plug, %c0 : i64
    %build = arith.andi %queued, %open : i1
    %retry = llvm.icmp "ne" %stalled, %null : !llvm.ptr
    %ready = arith.ori %build, %retry : i1
    cf.cond_br %ready, ^dispatch, ^idle
  ^idle:
    return %c0, %null, %false : i64, !llvm.ptr, i1
  ^dispatch:
    %dev = layout.load %q, @blk_queue::@dev : !llvm.ptr -> !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %res:4 = scf.while (%n = %c0, %failed = %null, %wake = %false, %go = %true) : (i64, !llvm.ptr, i1, i1) -> (i64, !llvm.ptr, i1, i1) {
      scf.condition(%go) %n, %failed, %wake, %go : i64, !llvm.ptr, i1, i1
    } do {
    ^bb0(%n0: i64, %f0: !llvm.ptr, %w0: i1, %g0: i1):
      %st = layout.load %q, @blk_queue::@stalled : !llvm.ptr -> !llvm.ptr
      %hasst = llvm.icmp "ne" %st, %null : !llvm.ptr
      %cmd, %more = scf.if %hasst -> (!llvm.ptr, i1) {
        layout.store %null, %q, @blk_queue::@stalled : !llvm.ptr, !llvm.ptr
        scf.yield %st, %true : !llvm.ptr, i1
      } else {
        %x, %y = func.call @next_cmd(%dev, %q) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, i1)
        scf.yield %x, %y : !llvm.ptr, i1
      }
      %none = llvm.icmp "eq" %cmd, %null : !llvm.ptr
      %out:4 = scf.if %none -> (i64, !llvm.ptr, i1, i1) {
        scf.yield %n0, %f0, %w0, %more : i64, !llvm.ptr, i1, i1
      } else {
        %p:4 = func.call @post_cmd(%q, %cmd, %now, %n0, %f0, %w0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> (i64, !llvm.ptr, i1, i1)
        scf.yield %p#0, %p#1, %p#2, %p#3 : i64, !llvm.ptr, i1, i1
      }
      %left = llvm.call @bf_count(%bf) : (!llvm.ptr) -> i64
      %pending = arith.cmpi ne, %left, %c0 : i64
      %again = arith.andi %out#3, %pending : i1
      scf.yield %out#0, %out#1, %out#2, %again : i64, !llvm.ptr, i1, i1
    }
    return %res#0, %res#1, %res#2 : i64, !llvm.ptr, i1
  }

  // A zone-serialised command of `req` completed (no queue lock held): the
  // zone passes to `req` again when it has more to build, else to the
  // first waiter; that request re-enters its queue's backlog (a waiter at
  // the head, refunded: it was never served) and the queue dispatches.
  func.func private @zone_release(%dev: !llvm.ptr, %req: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %z = layout.load %req, @blk_req::@zone : !llvm.ptr -> i64
    %flags = layout.load %req, @blk_req::@flags : !llvm.ptr -> i64
    %b0 = arith.andi %flags, %c4 : i64
    %built = arith.cmpi ne, %b0, %c0 : i64
    %l = layout.addr %dev, @blk_dev::@zlock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    %st = func.call @zstate(%dev, %z) : (!llvm.ptr, i64) -> !llvm.ptr
    %next = scf.if %built -> (!llvm.ptr) {
      %wn = layout.load %st, @blk_zstate::@whead : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %wn, %null : !llvm.ptr
      %w = scf.if %none -> (!llvm.ptr) {
        scf.yield %null : !llvm.ptr
      } else {
        %nx = layout.load %wn, @bf_node::@next : !llvm.ptr -> !llvm.ptr
        layout.store %nx, %st, @blk_zstate::@whead : !llvm.ptr, !llvm.ptr
        %last = llvm.icmp "eq" %nx, %null : !llvm.ptr
        scf.if %last {
          layout.store %null, %st, @blk_zstate::@wtail : !llvm.ptr, !llvm.ptr
        }
        %wr = func.call @node_req(%wn) : (!llvm.ptr) -> !llvm.ptr
        scf.yield %wr : !llvm.ptr
      }
      scf.yield %w : !llvm.ptr
    } else {
      scf.yield %req : !llvm.ptr
    }
    layout.store %next, %st, @blk_zstate::@holder : !llvm.ptr, !llvm.ptr
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    %some = llvm.icmp "ne" %next, %null : !llvm.ptr
    scf.if %some {
      %q = layout.load %next, @blk_req::@queue : !llvm.ptr -> !llvm.ptr
      %bf = layout.addr %q, @blk_queue::@bf : !llvm.ptr
      %cls = layout.load %next, @blk_req::@class : !llvm.ptr -> i64
      %node = func.call @req_node(%next) : (!llvm.ptr) -> !llvm.ptr
      %fq = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
      scf.if %built {
        llvm.call @bf_requeue(%bf, %cls, %node) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      } else {
        %cost = func.call @req_cost(%dev, %next) : (!llvm.ptr, !llvm.ptr) -> i64
        %e = llvm.call @bf_enqueue(%bf, %cls, %node, %cost) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      }
      %n, %failed, %wake = func.call @dispatch(%q) : (!llvm.ptr) -> (i64, !llvm.ptr, i1)
      func.call @spin_unlock_irqrestore(%q, %fq) : (!llvm.ptr, i64) -> ()
      func.call @after_dispatch(%q, %n, %failed, %wake) : (!llvm.ptr, i64, !llvm.ptr, i1) -> ()
    }
    return
  }

  // A command's work is over with `err` (no queue lock held; its slot is
  // already back in the pool): its zone moves on, its requests complete.
  func.func private @cmd_finished(%dev: !llvm.ptr, %req: !llvm.ptr, %zone: i64, %err: i64, %op: i64, %zsec: i64) {
    %c0 = arith.constant 0 : i64
    %ser = arith.cmpi sge, %zone, %c0 : i64
    scf.if %ser {
      func.call @zone_release(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @complete_chain(%req, %err, %op, %zsec) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  // Commands that could not be posted (linked through @link): each fails
  // its requests with the submission error kept in @blk_cmd::@status.
  func.func private @fail_list(%q: !llvm.ptr, %head: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = layout.load %q, @blk_queue::@dev : !llvm.ptr -> !llvm.ptr
    %last = scf.while (%c = %head) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      scf.condition(%more) %c : !llvm.ptr
    } do {
    ^bb0(%cmd: !llvm.ptr):
      %next = layout.load %cmd, @blk_cmd::@link : !llvm.ptr -> !llvm.ptr
      %rc = layout.load %cmd, @blk_cmd::@status : !llvm.ptr -> i64
      %req = layout.load %cmd, @blk_cmd::@req : !llvm.ptr -> !llvm.ptr
      %zone = layout.load %cmd, @blk_cmd::@zone : !llvm.ptr -> i64
      %hdr = layout.addr %cmd, @blk_cmd::@hdr : !llvm.ptr
      %t32 = layout.load %hdr, @blk_hdr::@type : !llvm.ptr -> i32
      %op = arith.extui %t32 : i32 to i64
      %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
      func.call @pool_put(%q, %cmd) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
      %z0 = arith.constant 0 : i64
      func.call @cmd_finished(%dev, %req, %zone, %rc, %op, %z0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
      scf.yield %next : !llvm.ptr
    }
    return
  }

  // What follows a dispatch once the queue lock is released.
  func.func private @after_dispatch(%q: !llvm.ptr, %n: i64, %failed: !llvm.ptr, %wake: i1) {
    %c0 = arith.constant 0 : i64
    %any = arith.cmpi ne, %n, %c0 : i64
    scf.if %any {
      %vq = layout.load %q, @blk_queue::@vq : !llvm.ptr -> !llvm.ptr
      io.notify %vq
    }
    scf.if %wake {
      %dev = layout.load %q, @blk_queue::@dev : !llvm.ptr -> !llvm.ptr
      %listening = arith.constant 1 : i64
      %state = layout.load %dev, @blk_dev::@wd_started atomic seq_cst : !llvm.ptr -> i64
      %idle = arith.cmpi eq, %state, %listening : i64
      scf.if %idle {
        %w = layout.addr %dev, @blk_dev::@watchdog : !llvm.ptr
        work.wake %w, %c0
      }
    }
    func.call @fail_list(%q, %failed) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Unplugs the queue and dispatches.
  func.func private @kick_queue(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    layout.store %c0, %q, @blk_queue::@plugged : i64, !llvm.ptr
    %n, %failed, %wake = func.call @dispatch(%q) : (!llvm.ptr) -> (i64, !llvm.ptr, i1)
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    func.call @after_dispatch(%q, %n, %failed, %wake) : (!llvm.ptr, i64, !llvm.ptr, i1) -> ()
    return
  }

  // Plug timer (interrupt context): the bound expired.
  func.func private @plug_expired(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    layout.store %c0, %q, @blk_queue::@armed : i64, !llvm.ptr
    %was = layout.load %q, @blk_queue::@plugged : !llvm.ptr -> i64
    layout.store %c0, %q, @blk_queue::@plugged : i64, !llvm.ptr
    %n, %failed, %wake = func.call @dispatch(%q) : (!llvm.ptr) -> (i64, !llvm.ptr, i1)
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    func.call @after_dispatch(%q, %n, %failed, %wake) : (!llvm.ptr, i64, !llvm.ptr, i1) -> ()
    %ended = arith.cmpi ne, %was, %c0 : i64
    scf.if %ended {
      %dev = layout.load %q, @blk_queue::@dev : !llvm.ptr -> !llvm.ptr
      func.call @stat_inc(%dev, %c9) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Virtqueue callback: cmd completed with used length `len` (or errno).
  // A completion unplugs the queue.
  func.func private @blk_vq_done(%q: !llvm.ptr, %token: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %cmd = llvm.inttoptr %token : i64 to !llvm.ptr
    %dev = layout.load %q, @blk_queue::@dev : !llvm.ptr -> !llvm.ptr
    %bq = layout.addr %q, @blk_queue::@bq : !llvm.ptr
    %bnode = layout.addr %cmd, @blk_cmd::@bq_node : !llvm.ptr
    %cls = layout.load %cmd, @blk_cmd::@class : !llvm.ptr -> i64
    %err = func.call @cmd_result(%cmd, %len) : (!llvm.ptr, i64) -> i64
    %req = layout.load %cmd, @blk_cmd::@req : !llvm.ptr -> !llvm.ptr
    %zone = layout.load %cmd, @blk_cmd::@zone : !llvm.ptr -> i64
    %zsec = layout.load %cmd, @blk_cmd::@zsector : !llvm.ptr -> i64
    %hdr = layout.addr %cmd, @blk_cmd::@hdr : !llvm.ptr
    %t32 = layout.load %hdr, @blk_hdr::@type : !llvm.ptr -> i32
    %op = arith.extui %t32 : i32 to i64
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    llvm.call @bq_finish(%bq, %bnode) : (!llvm.ptr, !llvm.ptr) -> ()
    %ispf = arith.cmpi eq, %cls, %c3 : i64
    scf.if %ispf {
      %pf = layout.load %q, @blk_queue::@ra_inflight : !llvm.ptr -> i64
      %pf1 = arith.subi %pf, %c1 : i64
      layout.store %pf1, %q, @blk_queue::@ra_inflight : i64, !llvm.ptr
    }
    func.call @pool_put(%q, %cmd) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %c0, %q, @blk_queue::@plugged : i64, !llvm.ptr
    %n, %failed, %wake = func.call @dispatch(%q) : (!llvm.ptr) -> (i64, !llvm.ptr, i1)
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    %fa7 = layout.addr %dev, @blk_dev::@inflight : !llvm.ptr
    %was = llvm.atomicrmw add %fa7, %m1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    func.call @after_dispatch(%q, %n, %failed, %wake) : (!llvm.ptr, i64, !llvm.ptr, i1) -> ()
    func.call @cmd_finished(%dev, %req, %zone, %err, %op, %zsec) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  //===-- submission ----------------------------------------------------===//

  // Queues a request on q and dispatches unless the queue stays plugged:
  // an asynchronous IN/OUT request (not read-ahead) arriving while commands
  // are in flight plugs the queue (arming the BLK_PLUG_NS timer) until
  // BLK_PLUG_REQS requests are backlogged; any other request unplugs it.
  func.func private @enqueue_req(%q: !llvm.ptr, %req: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %false = arith.constant false
    %dev = layout.load %q, @blk_queue::@dev : !llvm.ptr -> !llvm.ptr
    %bf = layout.addr %q, @blk_queue::@bf : !llvm.ptr
    %bq = layout.addr %q, @blk_queue::@bq : !llvm.ptr
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %cls = layout.load %req, @blk_req::@class : !llvm.ptr -> i64
    %flags = layout.load %req, @blk_req::@flags : !llvm.ptr -> i64
    %kind = func.call @op_kind(%op) : (i64) -> i64
    %isrw = arith.cmpi eq, %kind, %c1 : i64
    %notra = arith.cmpi ne, %cls, %c3 : i64
    %sb = arith.andi %flags, %c1 : i64
    %async = arith.cmpi eq, %sb, %c0 : i64
    %m0 = arith.andi %isrw, %notra : i1
    %mergeable = arith.andi %m0, %async : i1
    %node = func.call @req_node(%req) : (!llvm.ptr) -> !llvm.ptr
    %cost = func.call @req_cost(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
    %plugreqs = layout.constant @BLK_PLUG_REQS
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    %e = llvm.call @bf_enqueue(%bf, %cls, %node, %cost) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %infl = llvm.call @bq_inflight(%bq) : (!llvm.ptr) -> i64
    %busy = arith.cmpi ne, %infl, %c0 : i64
    %queued = llvm.call @bf_count(%bf) : (!llvm.ptr) -> i64
    %under = arith.cmpi ult, %queued, %plugreqs : i64
    %p0 = arith.andi %mergeable, %busy : i1
    %plug = arith.andi %p0, %under : i1
    %pv = arith.extui %plug : i1 to i64
    layout.store %pv, %q, @blk_queue::@plugged : i64, !llvm.ptr
    %armed = layout.load %q, @blk_queue::@armed : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %armed, %c0 : i64
    %arm = arith.andi %plug, %idle : i1
    scf.if %arm {
      layout.store %c1, %q, @blk_queue::@armed : i64, !llvm.ptr
    }
    %n, %failed, %wake = func.call @dispatch(%q) : (!llvm.ptr) -> (i64, !llvm.ptr, i1)
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    func.call @after_dispatch(%q, %n, %failed, %wake) : (!llvm.ptr, i64, !llvm.ptr, i1) -> ()
    scf.if %arm {
      %t = layout.addr %q, @blk_queue::@timer : !llvm.ptr
      %now = llvm.call @monotonic_ns() : () -> i64
      %bound = layout.constant @BLK_PLUG_NS
      %dl = arith.addi %now, %bound : i64
      %ok = llvm.call @timer_add(%t, %dl) : (!llvm.ptr, i64) -> i1
      %fail = arith.xori %ok, %true : i1
      scf.if %fail {
        // No timer without memory: do not hold the queue.
        %f2 = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
        layout.store %c0, %q, @blk_queue::@armed : i64, !llvm.ptr
        func.call @spin_unlock_irqrestore(%q, %f2) : (!llvm.ptr, i64) -> ()
        func.call @kick_queue(%q) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // This CPU's queue.
  func.func private @pick_queue(%dev: !llvm.ptr) -> !llvm.ptr {
    %set = layout.load %dev, @blk_dev::@vqs : !llvm.ptr -> !llvm.ptr
    %qi = func.call @vqset_index(%set) : (!llvm.ptr) -> i64
    %q = func.call @queue(%dev, %qi) : (!llvm.ptr, i64) -> !llvm.ptr
    return %q : !llvm.ptr
  }

  // Starts a validated request on this CPU's queue: the build hold
  // (pending 1), an empty cursor and its zone.
  func.func private @submit_device(%dev: !llvm.ptr, %req: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
    %flags = layout.load %req, @blk_req::@flags : !llvm.ptr -> i64
    %f1 = arith.andi %flags, %c1 : i64
    layout.store %f1, %req, @blk_req::@flags : i64, !llvm.ptr
    layout.store %c0, %req, @blk_req::@si : i64, !llvm.ptr
    layout.store %c0, %req, @blk_req::@so : i64, !llvm.ptr
    layout.store %sector, %req, @blk_req::@cur : i64, !llvm.ptr
    layout.store %c0, %req, @blk_req::@result : i64, !llvm.ptr
    layout.store %null, %req, @blk_req::@mnext : !llvm.ptr, !llvm.ptr
    %z = func.call @zone_of(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
    layout.store %z, %req, @blk_req::@zone : i64, !llvm.ptr
    layout.store %c1, %req, @blk_req::@pending atomic release : i64, !llvm.ptr
    %q = func.call @pick_queue(%dev) : (!llvm.ptr) -> !llvm.ptr
    layout.store %q, %req, @blk_req::@queue : !llvm.ptr, !llvm.ptr
    func.call @enqueue_req(%q, %req) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  //===-- read-ahead ----------------------------------------------------===//

  // Stream slot i of the device.
  func.func private @ra_slot_at(%dev: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %s = layout.addr %dev, @blk_dev::@ra_slots[%i] : !llvm.ptr
    return %s : !llvm.ptr
  }

  // The stream slot of a read at `sector`: the slot whose stream ends
  // there (it continues; a lock-free peek, only a hint), else the slot of
  // its 1 MiB region (Fibonacci hash).
  func.func private @ra_slot_for(%dev: !llvm.ptr, %sector: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %m1 = arith.constant -1 : i64
    %gold = arith.constant -7046029254386353131 : i64
    %n = layout.constant @RA_STREAMS
    %bits = layout.constant @RA_STREAM_BITS
    %hit = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %s = func.call @ra_slot_at(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ra = layout.addr %s, @ra_slot::@ra : !llvm.ptr
      %le = layout.load %ra, @ra::@last_end atomic monotonic : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %le, %sector : i64
      %none = arith.cmpi slt, %acc, %c0 : i64
      %take = arith.andi %eq, %none : i1
      %x = arith.select %take, %i, %acc : i64
      scf.yield %x : i64
    }
    %region = arith.shrui %sector, %c11 : i64
    %h = arith.muli %region, %gold : i64
    %c64 = arith.constant 64 : i64
    %sh = arith.subi %c64, %bits : i64
    %hi = arith.shrui %h, %sh : i64
    %found = arith.cmpi sge, %hit, %c0 : i64
    %i = arith.select %found, %hit, %hi : i64
    %s = func.call @ra_slot_at(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func private @slot_lock(%s: !llvm.ptr) -> i64 {
    %l = layout.addr %s, @ra_slot::@lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    return %fl : i64
  }
  func.func private @slot_unlock(%s: !llvm.ptr, %fl: i64) {
    %l = layout.addr %s, @ra_slot::@lock : !llvm.ptr
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }
  // Makes g (null: none) slot s's generation and publishes its sectors in
  // @span (slot lock held), which ra_invalidate reads without the lock.
  func.func private @slot_set_gen(%s: !llvm.ptr, %g: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %g, %s, @ra_slot::@gen : !llvm.ptr, !llvm.ptr
    %has = llvm.icmp "ne" %g, %null : !llvm.ptr
    %span = scf.if %has -> (i64) {
      %f = layout.load %g, @ra_gen::@first : !llvm.ptr -> i64
      %n = layout.load %g, @ra_gen::@sectors : !llvm.ptr -> i64
      %sh = layout.constant @RA_SPAN_SHIFT
      %fs = arith.shli %f, %sh : i64
      %v = arith.ori %fs, %n : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    layout.store %span, %s, @ra_slot::@span atomic release : i64, !llvm.ptr
    return
  }

  // A generation for slot s: its spare (the last one released) or a new
  // one with a buffer of the device's read-ahead capacity; null without
  // memory.
  func.func private @gen_new(%dev: !llvm.ptr, %s: !llvm.ptr) -> !llvm.ptr {
    %c512 = arith.constant 512 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sp = layout.addr %s, @ra_slot::@spare : !llvm.ptr
    %g0 = llvm.atomicrmw xchg %sp, %null acq_rel {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %have = llvm.icmp "ne" %g0, %null : !llvm.ptr
    %g = scf.if %have -> (!llvm.ptr) {
      scf.yield %g0 : !llvm.ptr
    } else {
      %gsz = layout.size @ra_gen
      %cap = layout.load %dev, @blk_dev::@ra_cap : !llvm.ptr -> i64
      %bytes = arith.muli %cap, %c512 : i64
      %x = llvm.call @alloc_zeroed(%gsz) : (i64) -> !llvm.ptr
      %b = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %xn = llvm.icmp "eq" %x, %null : !llvm.ptr
      %bn = llvm.icmp "eq" %b, %null : !llvm.ptr
      %bad = arith.ori %xn, %bn : i1
      %y = scf.if %bad -> (!llvm.ptr) {
        llvm.call @free(%x) : (!llvm.ptr) -> ()
        llvm.call @free(%b) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      } else {
        layout.store %b, %x, @ra_gen::@buf : !llvm.ptr, !llvm.ptr
        layout.store %dev, %x, @ra_gen::@dev : !llvm.ptr, !llvm.ptr
        layout.store %s, %x, @ra_gen::@slot : !llvm.ptr, !llvm.ptr
        scf.yield %x : !llvm.ptr
      }
      scf.yield %y : !llvm.ptr
    }
    return %g : !llvm.ptr
  }

  // Drops a reference on generation g; the last one keeps it as its slot's
  // spare (its buffer stays mapped for the device) or frees it.
  func.func private @gen_put(%g: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rp = layout.addr %g, @ra_gen::@refs : !llvm.ptr
    %old = llvm.atomicrmw sub %rp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      %s = layout.load %g, @ra_gen::@slot : !llvm.ptr -> !llvm.ptr
      %sp = layout.addr %s, @ra_slot::@spare : !llvm.ptr
      %cx = llvm.cmpxchg %sp, %null, %g acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %kept = llvm.extractvalue %cx[1] : !llvm.struct<(ptr, i1)>
      scf.if %kept {
      } else {
        %b = layout.load %g, @ra_gen::@buf : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%b) : (!llvm.ptr) -> ()
        llvm.call @free(%g) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Copies the request's span data out of generation g (a reference held;
  // no lock: the generation is immutable once valid).
  func.func private @ra_copy(%g: !llvm.ptr, %req: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c512 = arith.constant 512 : i64
    %buf = layout.load %g, @ra_gen::@buf : !llvm.ptr -> !llvm.ptr
    %start = layout.load %g, @ra_gen::@first : !llvm.ptr -> i64
    %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
    %bufs = layout.load %req, @blk_req::@bufs : !llvm.ptr -> !llvm.ptr
    %nbufs = layout.load %req, @blk_req::@nbufs : !llvm.ptr -> i64
    %ds = arith.subi %sector, %start : i64
    %off0 = arith.muli %ds, %c512 : i64
    %end = scf.for %i = %c0 to %nbufs step %c1 iter_args(%off = %off0) -> (i64) : i64 {
      %base = func.call @span_base(%bufs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %len = func.call @span_len(%bufs, %i) : (!llvm.ptr, i64) -> i64
      %src = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp = llvm.call @memcpy(%base, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %off1 = arith.addi %off, %len : i64
      scf.yield %off1 : i64
    }
    return
  }

  // [sector, sector + n) lies inside generation g's range.
  func.func private @ra_covers(%g: !llvm.ptr, %sector: i64, %n: i64) -> i1 {
    %start = layout.load %g, @ra_gen::@first : !llvm.ptr -> i64
    %len = layout.load %g, @ra_gen::@sectors : !llvm.ptr -> i64
    %rend = arith.addi %start, %len : i64
    %end = arith.addi %sector, %n : i64
    %a = arith.cmpi uge, %sector, %start : i64
    %b = arith.cmpi ule, %end, %rend : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // Serves a read from its stream's valid generation (a reference taken
  // under the slot lock, the copy after it, in the caller's context) or
  // attaches it to the prefetch in flight.  Returns (handled, completed
  // now).
  func.func private @ra_try(%dev: !llvm.ptr, %s: !llvm.ptr, %req: !llvm.ptr) -> (i1, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
    %n = layout.load %req, @blk_req::@nsectors : !llvm.ptr -> i64
    %span = layout.load %s, @ra_slot::@span atomic acquire : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %span, %c0 : i64
    cf.cond_br %empty, ^miss, ^look
  ^miss:
    return %false, %false : i1, i1
  ^look:
    %fl = func.call @slot_lock(%s) : (!llvm.ptr) -> i64
    %g = layout.load %s, @ra_slot::@gen : !llvm.ptr -> !llvm.ptr
    %hasg = llvm.icmp "ne" %g, %null : !llvm.ptr
    %hj:2 = scf.if %hasg -> (i1, i1) {
      %state = layout.load %g, @ra_gen::@state : !llvm.ptr -> i64
      %stale = layout.load %g, @ra_gen::@stale : !llvm.ptr -> i64
      %cov = func.call @ra_covers(%g, %sector, %n) : (!llvm.ptr, i64, i64) -> i1
      %valid = arith.cmpi eq, %state, %c2 : i64
      %inflight = arith.cmpi eq, %state, %c1 : i64
      %fresh = arith.cmpi eq, %stale, %c0 : i64
      %hit = arith.andi %valid, %cov : i1
      %j0 = arith.andi %inflight, %fresh : i1
      %join = arith.andi %j0, %cov : i1
      scf.if %hit {
        %rp = layout.addr %g, @ra_gen::@refs : !llvm.ptr
        %o = llvm.atomicrmw add %rp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      }
      scf.if %join {
        %cpu = llvm.call @cpu_id() : () -> i64
        layout.store %cpu, %req, @blk_req::@cpu : i64, !llvm.ptr
        layout.store %g, %req, @blk_req::@ra : !llvm.ptr, !llvm.ptr
        %w = layout.load %g, @ra_gen::@waiters : !llvm.ptr -> !llvm.ptr
        layout.store %w, %req, @blk_req::@next : !llvm.ptr, !llvm.ptr
        layout.store %req, %g, @ra_gen::@waiters : !llvm.ptr, !llvm.ptr
      }
      scf.yield %hit, %join : i1, i1
    } else {
      scf.yield %false, %false : i1, i1
    }
    func.call @slot_unlock(%s, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %hj#0 {
      func.call @ra_copy(%g, %req) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @gen_put(%g) : (!llvm.ptr) -> ()
      func.call @stat_inc(%dev, %c3) : (!llvm.ptr, i64) -> ()
    }
    scf.if %hj#1 {
      func.call @stat_inc(%dev, %c6) : (!llvm.ptr, i64) -> ()
    }
    %handled = arith.ori %hj#0, %hj#1 : i1
    return %handled, %hj#0 : i1, i1
  }

  // A coalesced reader's copy and completion (its reference on the
  // generation dropped), on the CPU it submitted from when the prefetch
  // completed elsewhere (a detached task).
  func.func private @ra_serve(%w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = layout.load %w, @blk_req::@ra : !llvm.ptr -> !llvm.ptr
    func.call @ra_copy(%g, %w) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @gen_put(%g) : (!llvm.ptr) -> ()
    layout.store %c0, %w, @blk_req::@error atomic release : i64, !llvm.ptr
    func.call @req_finish(%w) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Prefetch completion: the generation becomes valid (unless stale,
  // overwritten or failed: then it leaves its slot); each coalesced reader
  // takes a reference and copies in its own context: here when it
  // submitted on this CPU (or it is the only one), else in a task near its
  // CPU, so N readers copy on N CPUs.
  func.func private @ra_done(%rq: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %g = layout.load %rq, @blk_req::@ctx : !llvm.ptr -> !llvm.ptr
    %dev = layout.load %g, @ra_gen::@dev : !llvm.ptr -> !llvm.ptr
    %s = layout.load %g, @ra_gen::@slot : !llvm.ptr -> !llvm.ptr
    %st = layout.load %rq, @blk_req::@status atomic acquire : !llvm.ptr -> i64
    %ok = arith.cmpi sge, %st, %c0 : i64
    %fl = func.call @slot_lock(%s) : (!llvm.ptr) -> i64
    %stale = layout.load %g, @ra_gen::@stale : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %stale, %c0 : i64
    %keep = arith.andi %ok, %fresh : i1
    %ns = arith.select %keep, %c2, %c0 : i64
    layout.store %ns, %g, @ra_gen::@state : i64, !llvm.ptr
    %waiters = layout.load %g, @ra_gen::@waiters : !llvm.ptr -> !llvm.ptr
    layout.store %null, %g, @ra_gen::@waiters : !llvm.ptr, !llvm.ptr
    %cur = layout.load %s, @ra_slot::@gen : !llvm.ptr -> !llvm.ptr
    %mine = llvm.icmp "eq" %cur, %g : !llvm.ptr
    %nk = arith.xori %keep, %true : i1
    %leave = arith.andi %nk, %mine : i1
    scf.if %leave {
      func.call @slot_set_gen(%s, %null) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @slot_unlock(%s, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %leave {
      func.call @gen_put(%g) : (!llvm.ptr) -> ()
    }
    %err = arith.select %ok, %c0, %st : i64
    %nowait = llvm.icmp "eq" %waiters, %null : !llvm.ptr
    %some = arith.xori %nowait, %true : i1
    %look = arith.andi %ok, %some : i1
    %one = scf.if %look -> (i1) {
      %nw = layout.load %waiters, @blk_req::@next : !llvm.ptr -> !llvm.ptr
      %single = llvm.icmp "eq" %nw, %null : !llvm.ptr
      scf.yield %single : i1
    } else {
      scf.yield %true : i1
    }
    %here = llvm.call @cpu_id() : () -> i64
    %y = scf.while (%w = %waiters) : (!llvm.ptr) -> !llvm.ptr {
      %nn = llvm.icmp "eq" %w, %null : !llvm.ptr
      %more = arith.xori %nn, %true : i1
      scf.condition(%more) %w : !llvm.ptr
    } do {
    ^bb0(%w1: !llvm.ptr):
      %nx = layout.load %w1, @blk_req::@next : !llvm.ptr -> !llvm.ptr
      scf.if %ok {
        %rp = layout.addr %g, @ra_gen::@refs : !llvm.ptr
        %o = llvm.atomicrmw add %rp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %wc = layout.load %w1, @blk_req::@cpu : !llvm.ptr -> i64
        %local = arith.cmpi eq, %wc, %here : i64
        %inl = arith.ori %local, %one : i1
        %spawned = scf.if %inl -> (i1) {
          %f = arith.constant false
          scf.yield %f : i1
        } else {
          %fp = work.fn_addr @ra_serve
          %io = arith.constant 1 : i32
          %t = llvm.call @sched_spawn_near(%fp, %w1, %io, %wc) : (!llvm.ptr, !llvm.ptr, i32, i64) -> !llvm.ptr
          %got = llvm.icmp "ne" %t, %null : !llvm.ptr
          scf.if %got {
            llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
          }
          scf.yield %got : i1
        }
        %self = arith.xori %spawned, %true : i1
        scf.if %self {
          %r = func.call @ra_serve(%w1) : (!llvm.ptr) -> i64
        }
      } else {
        layout.store %err, %w1, @blk_req::@error atomic release : i64, !llvm.ptr
        func.call @req_finish(%w1) : (!llvm.ptr) -> ()
      }
      scf.yield %nx : !llvm.ptr
    }
    // The prefetch request's own reference.
    func.call @gen_put(%g) : (!llvm.ptr) -> ()
    return
  }

  // After a demand read of [sector, sector + n): extend its stream and
  // prefetch the window that follows when the stream's generation does not
  // already hold at least half of it.  The slot lock covers the stream
  // state only; the generation is prepared and submitted outside it.
  func.func private @ra_after(%dev: !llvm.ptr, %s: !llvm.ptr, %sector: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c512 = arith.constant 512 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %ra = layout.addr %s, @ra_slot::@ra : !llvm.ptr
    %cap = layout.load %dev, @blk_dev::@capacity : !llvm.ptr -> i64
    %pbs = layout.load %dev, @blk_dev::@pbs : !llvm.ptr -> i64
    %aob = layout.load %dev, @blk_dev::@align_off : !llvm.ptr -> i64
    %tgt = arith.addi %sector, %n : i64
    %fl = func.call @slot_lock(%s) : (!llvm.ptr) -> i64
    %ramax = layout.load %ra, @ra::@max : !llvm.ptr -> i64
    %w0 = llvm.call @ra_note(%ra, %sector, %n) : (!llvm.ptr, i64, i64) -> i64
    %skip = arith.cmpi eq, %w0, %c0 : i64
    cf.cond_br %skip, ^done, ^window
  ^done:
    func.call @slot_unlock(%s, %fl) : (!llvm.ptr, i64) -> ()
    return
  ^window:
    %g = layout.load %s, @ra_slot::@gen : !llvm.ptr -> !llvm.ptr
    %hasg = llvm.icmp "ne" %g, %null : !llvm.ptr
    %gs:3 = scf.if %hasg -> (i64, i64, i64) {
      %st = layout.load %g, @ra_gen::@state : !llvm.ptr -> i64
      %f = layout.load %g, @ra_gen::@first : !llvm.ptr -> i64
      %l = layout.load %g, @ra_gen::@sectors : !llvm.ptr -> i64
      scf.yield %st, %f, %l : i64, i64, i64
    } else {
      scf.yield %c0, %c0, %c0 : i64, i64, i64
    }
    %inside = arith.cmpi ult, %tgt, %cap : i64
    %room = arith.subi %cap, %tgt : i64
    %room0 = arith.select %inside, %room, %c0 : i64
    %w1 = arith.minui %w0, %ramax : i64
    %w2 = arith.minui %w1, %room0 : i64
    // The window ends on a physical block boundary (offset by the
    // alignment offset) when one lies inside it.
    %pbs0 = arith.shrui %pbs, %c9 : i64
    %pbss = arith.maxui %pbs0, %c1 : i64
    %ao0 = arith.shrui %aob, %c9 : i64
    %ao = arith.remui %ao0, %pbss : i64
    %e0 = arith.addi %tgt, %w2 : i64
    %e1 = arith.addi %e0, %pbss : i64
    %e2 = arith.subi %e1, %ao : i64
    %rem = arith.remui %e2, %pbss : i64
    %ea = arith.subi %e0, %rem : i64
    %fits = arith.cmpi ugt, %ea, %tgt : i64
    %wa = arith.subi %ea, %tgt : i64
    %w = arith.select %fits, %wa, %w2 : i64
    %valid = arith.cmpi eq, %gs#0, %c2 : i64
    %rend = arith.addi %gs#1, %gs#2 : i64
    %ge = arith.cmpi uge, %tgt, %gs#1 : i64
    %lt = arith.cmpi ult, %tgt, %rend : i64
    %inbuf0 = arith.andi %ge, %lt : i1
    %inbuf = arith.andi %inbuf0, %valid : i1
    %have0 = arith.subi %rend, %tgt : i64
    %have = arith.select %inbuf, %have0, %c0 : i64
    %half = arith.divui %w, %c2 : i64
    %short = arith.cmpi ult, %have, %half : i64
    %want0 = arith.cmpi ne, %w, %c0 : i64
    %busy0 = arith.cmpi eq, %gs#0, %c1 : i64
    %iss = layout.load %s, @ra_slot::@issuing : !llvm.ptr -> i64
    %busy1 = arith.cmpi ne, %iss, %c0 : i64
    %busy = arith.ori %busy0, %busy1 : i1
    %idle = arith.xori %busy, %true : i1
    %want1 = arith.andi %want0, %idle : i1
    %issue = arith.andi %want1, %short : i1
    scf.if %issue {
      layout.store %c1, %s, @ra_slot::@issuing : i64, !llvm.ptr
    }
    func.call @slot_unlock(%s, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %issue {
      %ng = func.call @gen_new(%dev, %s) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %oom = llvm.icmp "eq" %ng, %null : !llvm.ptr
      scf.if %oom {
        %f2 = func.call @slot_lock(%s) : (!llvm.ptr) -> i64
        layout.store %c0, %s, @ra_slot::@issuing : i64, !llvm.ptr
        func.call @slot_unlock(%s, %f2) : (!llvm.ptr, i64) -> ()
      } else {
        // References: the slot's and the prefetch request's.
        layout.store %c2, %ng, @ra_gen::@refs : i64, !llvm.ptr
        layout.store %c1, %ng, @ra_gen::@state : i64, !llvm.ptr
        layout.store %c0, %ng, @ra_gen::@stale : i64, !llvm.ptr
        layout.store %null, %ng, @ra_gen::@waiters : !llvm.ptr, !llvm.ptr
        layout.store %tgt, %ng, @ra_gen::@first : i64, !llvm.ptr
        layout.store %w, %ng, @ra_gen::@sectors : i64, !llvm.ptr
        %f2 = func.call @slot_lock(%s) : (!llvm.ptr) -> i64
        %old = layout.load %s, @ra_slot::@gen : !llvm.ptr -> !llvm.ptr
        func.call @slot_set_gen(%s, %ng) : (!llvm.ptr, !llvm.ptr) -> ()
        // A write submitted before the generation was published and not
        // complete yet may reach the device after the prefetch read: the
        // prefetch is then not kept.  Writes submitted later find the
        // published span (ra_invalidate marks it stale).  Publication,
        // fence, count here against count (a seq_cst add), span load
        // there: one of the two sees the other.
        llvm.fence seq_cst
        %wpp = layout.addr %dev, @blk_dev::@writes_pending : !llvm.ptr
        %wpn = llvm.load %wpp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %wbusy = arith.cmpi ne, %wpn, %c0 : i64
        scf.if %wbusy {
          layout.store %c1, %ng, @ra_gen::@stale : i64, !llvm.ptr
        }
        layout.store %c0, %s, @ra_slot::@issuing : i64, !llvm.ptr
        func.call @slot_unlock(%s, %f2) : (!llvm.ptr, i64) -> ()
        %hasold = llvm.icmp "ne" %old, %null : !llvm.ptr
        scf.if %hasold {
          func.call @gen_put(%old) : (!llvm.ptr) -> ()
        }
        %rq = layout.addr %ng, @ra_gen::@req : !llvm.ptr
        %span = layout.addr %ng, @ra_gen::@span : !llvm.ptr
        %buf = layout.load %ng, @ra_gen::@buf : !llvm.ptr -> !llvm.ptr
        %bytes = arith.muli %w, %c512 : i64
        func.call @sg_set(%span, %c0, %buf, %bytes) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %cbp = work.fn_addr @ra_done
        func.call @blk_req_init(%rq, %c0, %tgt, %span, %c1, %w, %cbp, %ng) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        layout.store %c3, %rq, @blk_req::@class : i64, !llvm.ptr
        layout.store %dev, %rq, @blk_req::@dev : !llvm.ptr, !llvm.ptr
        layout.store %c0, %rq, @blk_req::@error : i64, !llvm.ptr
        %c4s = arith.constant 4 : i64
        func.call @stat_inc(%dev, %c4s) : (!llvm.ptr, i64) -> ()
        func.call @submit_device(%dev, %rq) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  // A write-type request over [sector, sector + n) invalidates overlapping
  // read-ahead data in every stream: a valid generation leaves its slot
  // (readers holding it finish their copies), one in flight is marked
  // stale.  A slot whose published span (@ra_slot::@span, a seq_cst
  // load after the caller counted the write pending) does not overlap is skipped without its lock: the span changes
  // only with @gen under the lock, so the load sees the generation a
  // locked look would have seen at some instant of the call.
  func.func private @ra_invalidate(%dev: !llvm.ptr, %sector: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ns = layout.constant @RA_STREAMS
    %sh = layout.constant @RA_SPAN_SHIFT
    %one = arith.shli %c1, %sh : i64
    %cmask = arith.subi %one, %c1 : i64
    %end = arith.addi %sector, %n : i64
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %s = func.call @ra_slot_at(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %span = layout.load %s, @ra_slot::@span atomic seq_cst : !llvm.ptr -> i64
      %sf = arith.shrui %span, %sh : i64
      %sn = arith.andi %span, %cmask : i64
      %se = arith.addi %sf, %sn : i64
      %sa = arith.cmpi ult, %sector, %se : i64
      %sb = arith.cmpi ult, %sf, %end : i64
      %maybe = arith.andi %sa, %sb : i1
      scf.if %maybe {
        %fl = func.call @slot_lock(%s) : (!llvm.ptr) -> i64
        %g = layout.load %s, @ra_slot::@gen : !llvm.ptr -> !llvm.ptr
        %hasg = llvm.icmp "ne" %g, %null : !llvm.ptr
        %drop = scf.if %hasg -> (i1) {
          %state = layout.load %g, @ra_gen::@state : !llvm.ptr -> i64
          %start = layout.load %g, @ra_gen::@first : !llvm.ptr -> i64
          %len = layout.load %g, @ra_gen::@sectors : !llvm.ptr -> i64
          %rend = arith.addi %start, %len : i64
          %a = arith.cmpi ult, %sector, %rend : i64
          %b = arith.cmpi ult, %start, %end : i64
          %ov = arith.andi %a, %b : i1
          %valid = arith.cmpi eq, %state, %c2 : i64
          %busy = arith.cmpi eq, %state, %c1 : i64
          %d = arith.andi %ov, %valid : i1
          %mark = arith.andi %ov, %busy : i1
          scf.if %d {
            func.call @slot_set_gen(%s, %null) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          scf.if %mark {
            layout.store %c1, %g, @ra_gen::@stale : i64, !llvm.ptr
          }
          scf.yield %d : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        func.call @slot_unlock(%s, %fl) : (!llvm.ptr, i64) -> ()
        scf.if %drop {
          func.call @gen_put(%g) : (!llvm.ptr) -> ()
        }
      }
    }
    return
  }

  //===-- timeouts ------------------------------------------------------===//

  func.func @blk_check_timeouts(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %false = arith.constant false
    %nq = func.call @nqueues(%dev) : (!llvm.ptr) -> i64
    %to = layout.load %dev, @blk_dev::@timeout atomic acquire : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %expired = scf.for %i = %c0 to %nq step %c1 iter_args(%acc = %false) -> (i1) : i64 {
      %q = func.call @queue(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %bq = layout.addr %q, @blk_queue::@bq : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
      %old = llvm.call @bq_oldest(%bq) : (!llvm.ptr) -> i64
      func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
      %has = arith.cmpi sge, %old, %c0 : i64
      %age = arith.subi %now, %old : i64
      %late = arith.cmpi sgt, %age, %to : i64
      %e = arith.andi %has, %late : i1
      %a = arith.ori %acc, %e : i1
      scf.yield %a : i1
    }
    %r = scf.if %expired -> (i64) {
      %fa16 = layout.addr %dev, @blk_dev::@recovering : !llvm.ptr
      %cx16 = llvm.cmpxchg %fa16, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %cx16[1] : !llvm.struct<(i64, i1)>
      %rr = scf.if %won -> (i64) {
        func.call @stat_inc(%dev, %c5) : (!llvm.ptr, i64) -> ()
        %vdev = layout.load %dev, @blk_dev::@vdev : !llvm.ptr -> !llvm.ptr
        %rc = llvm.call @virtio_reset(%vdev) : (!llvm.ptr) -> i64
        scf.for %i = %c0 to %nq step %c1 : i64 {
          %q = func.call @queue(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @kick_queue(%q) : (!llvm.ptr) -> ()
        }
        layout.store %c0, %dev, @blk_dev::@recovering atomic release : i64, !llvm.ptr
        %bad = arith.cmpi slt, %rc, %c0 : i64
        %v = arith.select %bad, %rc, %c1 : i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Watchdog task: sleeps while nothing is in flight, otherwise checks the
  // oldest command every quarter timeout; returns once @wd_stop is set
  // (blk_release sets it, then wakes and joins the task).  The stop flag is
  // read after the wait object is reset, so the stopper's wake is not lost.
  func.func private @blk_watchdog(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %ms = arith.constant 1000000 : i64
    %listening = arith.constant 1 : i64
    %timed = arith.constant 2 : i64
    %w = layout.addr %dev, @blk_dev::@watchdog : !llvm.ptr
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      layout.store %listening, %dev, @blk_dev::@wd_started atomic seq_cst : i64, !llvm.ptr
      %stop = layout.load %dev, @blk_dev::@wd_stop atomic acquire : !llvm.ptr -> i64
      %run = arith.cmpi eq, %stop, %c0 : i64
      scf.condition(%run)
    } do {
      %n = layout.load %dev, @blk_dev::@inflight atomic seq_cst : !llvm.ptr -> i64
      %idle = arith.cmpi eq, %n, %c0 : i64
      scf.if %idle {
        %v = work.wait %w
      } else {
        layout.store %timed, %dev, @blk_dev::@wd_started atomic release : i64, !llvm.ptr
        %to = layout.load %dev, @blk_dev::@timeout atomic acquire : !llvm.ptr -> i64
        %q = arith.divui %to, %c4 : i64
        %period = arith.maxui %q, %ms : i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %dl = arith.addi %now, %period : i64
        %v, %late = work.await %w until %dl
        %r = func.call @blk_check_timeouts(%dev) : (!llvm.ptr) -> i64
      }
      scf.yield
    }
    return %c0 : i64
  }

  func.func private @watchdog_start(%dev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %st = layout.load %dev, @blk_dev::@wd_started atomic acquire : !llvm.ptr -> i64
    %none = arith.cmpi eq, %st, %c0 : i64
    scf.if %none {
      %can = llvm.call @sched_may_block() : () -> i1
      scf.if %can {
        %fa17 = layout.addr %dev, @blk_dev::@wd_started : !llvm.ptr
        %cx17 = llvm.cmpxchg %fa17, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %cx17[1] : !llvm.struct<(i64, i1)>
        scf.if %won {
          %t = work.spawn @blk_watchdog(%dev) io
          %null = llvm.mlir.zero : !llvm.ptr
          %failed = llvm.icmp "eq" %t, %null : !llvm.ptr
          scf.if %failed {
            layout.store %c0, %dev, @blk_dev::@wd_started atomic release : i64, !llvm.ptr
          } else {
            layout.store %t, %dev, @blk_dev::@wd_task atomic release : !llvm.ptr, !llvm.ptr
          }
        }
      }
    }
    return
  }

  func.func @blk_set_timeout(%dev: !llvm.ptr, %ns: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %ns, %dev, @blk_dev::@timeout atomic release : i64, !llvm.ptr
    %w = layout.addr %dev, @blk_dev::@watchdog : !llvm.ptr
    work.wake %w, %c0
    return
  }

  func.func @blk_timeout(%dev: !llvm.ptr) -> i64 {
    %v = layout.load %dev, @blk_dev::@timeout atomic acquire : !llvm.ptr -> i64
    return %v : i64
  }

  //===-- public request API --------------------------------------------===//

  func.func @blk_req_init(%req: !llvm.ptr, %op: i64, %sector: i64, %bufs: !llvm.ptr, %nbufs: i64, %nsectors: i64, %cb: !llvm.ptr, %ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pending = arith.constant -9223372036854775808 : i64
    layout.store %op, %req, @blk_req::@op : i64, !llvm.ptr
    layout.store %sector, %req, @blk_req::@sector : i64, !llvm.ptr
    layout.store %bufs, %req, @blk_req::@bufs : !llvm.ptr, !llvm.ptr
    layout.store %nbufs, %req, @blk_req::@nbufs : i64, !llvm.ptr
    layout.store %nsectors, %req, @blk_req::@nsectors : i64, !llvm.ptr
    layout.store %cb, %req, @blk_req::@cb : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %req, @blk_req::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %pending, %req, @blk_req::@status : i64, !llvm.ptr
    layout.store %c0, %req, @blk_req::@flags : i64, !llvm.ptr
    %isin = arith.cmpi eq, %op, %c0 : i64
    %cls = arith.select %isin, %c0, %c1 : i64
    layout.store %cls, %req, @blk_req::@class : i64, !llvm.ptr
    return
  }

  // Checks a request against the device; 0 or the errno it fails with.
  func.func private @validate(%dev: !llvm.ptr, %req: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c26 = arith.constant 26 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c511 = arith.constant 511 : i64
    %c512 = arith.constant 512 : i64
    %fro = arith.constant 32 : i64
    %fdisc = arith.constant 8192 : i64
    %fwz = arith.constant 16384 : i64
    %flife = arith.constant 32768 : i64
    %fse = arith.constant 65536 : i64
    %einval = arith.constant -22 : i64
    %erofs = arith.constant -30 : i64
    %eopnotsupp = arith.constant -95 : i64
    %true = arith.constant true
    %false = arith.constant false
    %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
    %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
    %bufs = layout.load %req, @blk_req::@bufs : !llvm.ptr -> !llvm.ptr
    %nbufs = layout.load %req, @blk_req::@nbufs : !llvm.ptr -> i64
    %ns = layout.load %req, @blk_req::@nsectors : !llvm.ptr -> i64
    %cb = layout.load %req, @blk_req::@cb : !llvm.ptr -> !llvm.ptr
    %cls = layout.load %req, @blk_req::@class : !llvm.ptr -> i64
    %feat = layout.load %dev, @blk_dev::@features : !llvm.ptr -> i64
    %cap = layout.load %dev, @blk_dev::@capacity : !llvm.ptr -> i64
    %bsz = layout.load %dev, @blk_dev::@block_size : !llvm.ptr -> i64
    %segcap = layout.load %dev, @blk_dev::@segcap : !llvm.ptr -> i64
    %sizemax = layout.load %dev, @blk_dev::@size_max : !llvm.ptr -> i64
    %model = layout.load %dev, @blk_dev::@zmodel : !llvm.ptr -> i64
    %zs0 = layout.load %dev, @blk_dev::@zsectors : !llvm.ptr -> i64
    %zmapp = layout.load %dev, @blk_dev::@zmax_append : !llvm.ptr -> i64
    %zs = arith.maxui %zs0, %c1 : i64
    %hm = arith.cmpi eq, %model, %c1 : i64
    %kind = func.call @op_kind(%op) : (i64) -> i64
    %known = arith.cmpi ne, %kind, %c0 : i64
    %rw = arith.cmpi eq, %kind, %c1 : i64
    %range = arith.cmpi eq, %kind, %c2 : i64
    %single = arith.cmpi eq, %kind, %c3 : i64
    %zmgmt = arith.cmpi eq, %kind, %c4 : i64
    %isapp = arith.cmpi eq, %kind, %c5 : i64
    %isid = arith.cmpi eq, %op, %c8 : i64
    %islt = arith.cmpi eq, %op, %c10 : i64
    %isdisc = arith.cmpi eq, %op, %c11 : i64
    %iswz = arith.cmpi eq, %op, %c13 : i64
    %isse = arith.cmpi eq, %op, %c14 : i64
    %isrep = arith.cmpi eq, %op, %c16 : i64
    %isall = arith.cmpi eq, %op, %c26 : i64
    %data = arith.ori %rw, %isapp : i1
    %ranged = arith.ori %data, %range : i1
    %nul10 = llvm.mlir.zero : !llvm.ptr
    %nocb = llvm.icmp "eq" %cb, %nul10 : !llvm.ptr
    %badcls = arith.cmpi uge, %cls, %c4 : i64
    // Range checks for IN/OUT/ZONE_APPEND and the range ops.
    %end = arith.addi %sector, %ns : i64
    %wrap = arith.cmpi ult, %end, %sector : i64
    %past = arith.cmpi ugt, %end, %cap : i64
    %zero = arith.cmpi eq, %ns, %c0 : i64
    %bpos = arith.muli %sector, %c512 : i64
    %blen = arith.muli %ns, %c512 : i64
    %bm1 = arith.subi %bsz, %c1 : i64
    %ma = arith.andi %bpos, %bm1 : i64
    %mb = arith.andi %blen, %bm1 : i64
    %mis0 = arith.ori %ma, %mb : i64
    %mis = arith.cmpi ne, %mis0, %c0 : i64
    %r0 = arith.ori %wrap, %past : i1
    %r1 = arith.ori %r0, %zero : i1
    %badrange0 = arith.ori %r1, %mis : i1
    %badrange = arith.andi %badrange0, %ranged : i1
    // Data buffers: multiples of 512 summing to nsectors * 512; the
    // pieces size_max cuts them into (ZONE_APPEND: one command's worth).
    %sizemax1 = arith.maxui %sizemax, %c1 : i64
    %smm1 = arith.subi %sizemax1, %c1 : i64
    %sum:3 = scf.for %i = %c0 to %nbufs step %c1 iter_args(%s = %c0, %bad = %c0, %pc = %c0) -> (i64, i64, i64) : i64 {
      %l = func.call @span_len(%bufs, %i) : (!llvm.ptr, i64) -> i64
      %b = func.call @span_base(%bufs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %frac = arith.andi %l, %c511 : i64
      %fr = arith.cmpi ne, %frac, %c0 : i64
      %lz = arith.cmpi eq, %l, %c0 : i64
      %nul11 = llvm.mlir.zero : !llvm.ptr
      %bn = llvm.icmp "eq" %b, %nul11 : !llvm.ptr
      %x0 = arith.ori %fr, %lz : i1
      %x1 = arith.ori %x0, %bn : i1
      %xi = arith.extui %x1 : i1 to i64
      %bad1 = arith.ori %bad, %xi : i64
      %s1 = arith.addi %s, %l : i64
      %pc1 = scf.if %isapp -> (i64) {
        %lp = arith.addi %l, %smm1 : i64
        %pieces = arith.divui %lp, %sizemax1 : i64
        %count = arith.addi %pc, %pieces : i64
        scf.yield %count : i64
      } else {
        scf.yield %pc : i64
      }
      scf.yield %s1, %bad1, %pc1 : i64, i64, i64
    }
    %sumbad = arith.cmpi ne, %sum#0, %blen : i64
    %spanbad = arith.cmpi ne, %sum#1, %c0 : i64
    %nobufs = arith.cmpi eq, %nbufs, %c0 : i64
    %bufbad0 = arith.ori %sumbad, %spanbad : i1
    %bufbad1 = arith.ori %bufbad0, %nobufs : i1
    %bufbad = arith.andi %bufbad1, %data : i1
    %i0 = arith.ori %nocb, %badcls : i1
    %i1 = arith.ori %i0, %badrange : i1
    %i2 = arith.ori %i1, %bufbad : i1
    %read = arith.cmpi eq, %op, %c0 : i64
    cf.cond_br %read, ^in, ^other
  ^in:
    %rc = arith.select %i2, %einval, %c0 : i64
    return %rc : i64
  ^other:
    // ZONE_APPEND: a zone start, within max_append_sectors and one command.
    %zrem = arith.remui %sector, %zs : i64
    %notstart = arith.cmpi ne, %zrem, %c0 : i64
    %toolong = arith.cmpi ugt, %ns, %zmapp : i64
    %toomany = arith.cmpi ugt, %sum#2, %segcap : i64
    %a0 = arith.ori %notstart, %toolong : i1
    %a1 = arith.ori %a0, %toomany : i1
    %appbad = arith.andi %a1, %isapp : i1
    // A write (OUT, WRITE_ZEROES) of a host-managed device stays in one
    // zone.
    %isout = arith.cmpi eq, %op, %c1 : i64
    %wrop0 = arith.select %rw, %isout, %iswz : i1
    %endm1 = arith.subi %end, %c1 : i64
    %za = arith.divui %sector, %zs : i64
    %zb = arith.divui %endm1, %zs : i64
    %cross0 = arith.cmpi ne, %za, %zb : i64
    %cross1 = arith.andi %cross0, %hm : i1
    %cross2 = arith.andi %cross1, %wrop0 : i1
    %cross3 = arith.xori %zero, %true : i1
    %crossbad = arith.andi %cross2, %cross3 : i1
    // Zone management: a zone start inside the device (RESET_ALL: any).
    %inside = arith.cmpi ult, %sector, %cap : i64
    %outside = arith.xori %inside, %true : i1
    %zm0 = arith.ori %notstart, %outside : i1
    %notall = arith.xori %isall, %true : i1
    %zm1 = arith.andi %zm0, %notall : i1
    %zmbad = arith.andi %zm1, %zmgmt : i1
    // One device-written buffer: GET_ID >= 20 bytes, GET_LIFETIME >= 6,
    // ZONE_REPORT >= 128 (header and one descriptor) at a sector inside.
    %one = arith.cmpi eq, %nbufs, %c1 : i64
    %idlen = scf.if %one -> (i64) {
      %l = func.call @span_len(%bufs, %c0) : (!llvm.ptr, i64) -> i64
      scf.yield %l : i64
    } else {
      scf.yield %c0 : i64
    }
    %need0 = arith.select %isrep, %c128, %c0 : i64
    %need1 = arith.select %islt, %c6, %need0 : i64
    %need = arith.select %isid, %c20, %need1 : i64
    %short = arith.cmpi ult, %idlen, %need : i64
    %repout = arith.andi %isrep, %outside : i1
    %sb0 = arith.ori %short, %repout : i1
    %sbad = arith.andi %sb0, %single : i1
    %i3 = arith.ori %i2, %sbad : i1
    %i4 = arith.ori %i3, %appbad : i1
    %i5 = arith.ori %i4, %crossbad : i1
    %i6 = arith.ori %i5, %zmbad : i1
    %unk = arith.xori %known, %true : i1
    %invalid = arith.ori %i6, %unk : i1
    // Device capabilities.
    %c16b = arith.constant 16 : i64
    %c64b = arith.constant 64 : i64
    %media = func.call @op_has(%op, %c16b) : (i64, i64) -> i1
    %hmonly = func.call @op_has(%op, %c64b) : (i64, i64) -> i1
    %ro0 = arith.andi %feat, %fro : i64
    %ro = arith.cmpi ne, %ro0, %c0 : i64
    %rofail = arith.andi %ro, %media : i1
    %hd0 = arith.andi %feat, %fdisc : i64
    %hz0 = arith.andi %feat, %fwz : i64
    %hl0 = arith.andi %feat, %flife : i64
    %hs0 = arith.andi %feat, %fse : i64
    %nod = arith.cmpi eq, %hd0, %c0 : i64
    %noz = arith.cmpi eq, %hz0, %c0 : i64
    %nol = arith.cmpi eq, %hl0, %c0 : i64
    %nos = arith.cmpi eq, %hs0, %c0 : i64
    %u0 = arith.andi %isdisc, %nod : i1
    %u1 = arith.andi %iswz, %noz : i1
    %u2 = arith.andi %islt, %nol : i1
    %u3 = arith.andi %isse, %nos : i1
    %nothm = arith.xori %hm, %true : i1
    %u4 = arith.andi %hmonly, %nothm : i1
    %u01 = arith.ori %u0, %u1 : i1
    %u23 = arith.ori %u2, %u3 : i1
    %u03 = arith.ori %u01, %u23 : i1
    %unsupp = arith.ori %u03, %u4 : i1
    // A zone op without the host-managed model is refused, not judged.
    %inv2 = arith.xori %u4, %true : i1
    %invalid2 = arith.andi %invalid, %inv2 : i1
    %e1 = arith.select %rofail, %erofs, %c0 : i64
    %e2 = arith.select %unsupp, %eopnotsupp, %e1 : i64
    %e3 = arith.select %invalid2, %einval, %e2 : i64
    return %e3 : i64
  }

  func.func @blk_submit(%dev: !llvm.ptr, %req: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c26 = arith.constant 26 : i64
    %fflush = arith.constant 512 : i64
    %enodev = arith.constant -19 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %nul12 = llvm.mlir.zero : !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %nul12 : !llvm.ptr
    %r = scf.if %nodev -> (i64) {
      scf.yield %enodev : i64
    } else {
      %v = func.call @validate(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %v, %c0 : i64
      %rr = scf.if %ok -> (i64) {
        func.call @stat_inc(%dev, %c0) : (!llvm.ptr, i64) -> ()
        layout.store %pending, %req, @blk_req::@status : i64, !llvm.ptr
        layout.store %c0, %req, @blk_req::@error : i64, !llvm.ptr
        layout.store %c0, %req, @blk_req::@pending : i64, !llvm.ptr
        layout.store %c0, %req, @blk_req::@result : i64, !llvm.ptr
        layout.store %dev, %req, @blk_req::@dev : !llvm.ptr, !llvm.ptr
        func.call @watchdog_start(%dev) : (!llvm.ptr) -> ()
        %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
        %sector = layout.load %req, @blk_req::@sector : !llvm.ptr -> i64
        %ns = layout.load %req, @blk_req::@nsectors : !llvm.ptr -> i64
        %cls = layout.load %req, @blk_req::@class : !llvm.ptr -> i64
        %feat = layout.load %dev, @blk_dev::@features : !llvm.ptr -> i64
        %wb = layout.load %dev, @blk_dev::@writeback atomic acquire : !llvm.ptr -> i64
        %hf0 = arith.andi %feat, %fflush : i64
        %noflush = arith.cmpi eq, %hf0, %c0 : i64
        %wthru = arith.cmpi eq, %wb, %c0 : i64
        %nocache = arith.ori %noflush, %wthru : i1
        %isfl = arith.cmpi eq, %op, %c4 : i64
        %trivial = arith.andi %isfl, %nocache : i1
        %sentfl = arith.xori %nocache, %isfl : i1
        %realfl = arith.andi %isfl, %sentfl : i1
        scf.if %realfl {
          %k12 = arith.constant 12 : i64
          func.call @stat_inc(%dev, %k12) : (!llvm.ptr, i64) -> ()
        }
        %isin = arith.cmpi eq, %op, %c0 : i64
        %notpf = arith.cmpi ne, %cls, %c3 : i64
        %demand = arith.andi %isin, %notpf : i1
        %media = func.call @op_has(%op, %c16) : (i64, i64) -> i1
        scf.if %trivial {
          // No volatile write cache to flush (writethrough).
          func.call @stat_inc(%dev, %c11) : (!llvm.ptr, i64) -> ()
          func.call @req_finish(%req) : (!llvm.ptr) -> ()
        } else {
          scf.if %demand {
            %slot = func.call @ra_slot_for(%dev, %sector) : (!llvm.ptr, i64) -> !llvm.ptr
            %handled, %now = func.call @ra_try(%dev, %slot, %req) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i1, i1)
            scf.if %handled {
              scf.if %now {
                func.call @req_finish(%req) : (!llvm.ptr) -> ()
              }
            } else {
              func.call @submit_device(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> ()
            }
            func.call @ra_after(%dev, %slot, %sector, %ns) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
          } else {
            scf.if %media {
              // Pending from here to req_finish: a prefetch issued
              // meanwhile is not kept (ra_after).
              %wpp = layout.addr %dev, @blk_dev::@writes_pending : !llvm.ptr
              %wpo = llvm.atomicrmw add %wpp, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
              // A zone op or append may touch its whole zone; RESET_ALL
              // every zone.
              %kind = func.call @op_kind(%op) : (i64) -> i64
              %iszm = arith.cmpi eq, %kind, %c4 : i64
              %isapp = arith.cmpi eq, %kind, %c5 : i64
              %wz = arith.ori %iszm, %isapp : i1
              %isall = arith.cmpi eq, %op, %c26 : i64
              %zs0 = layout.load %dev, @blk_dev::@zsectors : !llvm.ptr -> i64
              %zs = arith.maxui %zs0, %c1 : i64
              %cap = layout.load %dev, @blk_dev::@capacity : !llvm.ptr -> i64
              %zr = arith.remui %sector, %zs : i64
              %z0 = arith.subi %sector, %zr : i64
              %s1 = arith.select %wz, %z0, %sector : i64
              %n1 = arith.select %wz, %zs, %ns : i64
              %s2 = arith.select %isall, %c0, %s1 : i64
              %n2 = arith.select %isall, %cap, %n1 : i64
              func.call @ra_invalidate(%dev, %s2, %n2) : (!llvm.ptr, i64, i64) -> ()
            }
            func.call @submit_device(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> ()
          }
        }
        scf.yield %c0 : i64
      } else {
        scf.yield %v : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- synchronous helpers -------------------------------------------===//

  // Waiter: @vq_waiter (io/virtio.mlir) completed with the request status.
  func.func private @sync_cb(%req: !llvm.ptr) {
    %w = layout.load %req, @blk_req::@ctx : !llvm.ptr -> !llvm.ptr
    %st = layout.load %req, @blk_req::@status atomic acquire : !llvm.ptr -> i64
    io.complete %w, %st
    return
  }

  func.func private @poll_read(%vq: !llvm.ptr, %w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %budget = layout.constant @VQ_POLL_MAX_NS
    %interval = layout.constant @VQ_POLL_MIN_NS
    %start = llvm.call @monotonic_ns() : () -> i64
    %limit = arith.addi %start, %budget : i64
    cf.br ^check(%start : i64)
  ^check(%next: i64):
    %done = layout.load %w, @vq_waiter::@done atomic acquire : !llvm.ptr -> i64
    %pending = arith.cmpi eq, %done, %c0 : i64
    cf.cond_br %pending, ^clock, ^exit
  ^clock:
    %now = llvm.call @monotonic_ns() : () -> i64
    %due = arith.cmpi sge, %now, %next : i64
    cf.cond_br %due, ^check_load, ^check(%next : i64)
  ^check_load:
    %cpu = llvm.call @cpu_id() : () -> i64
    %rq = func.call @sched_rq(%cpu) : (i64) -> !llvm.ptr
    %dq = func.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %n = func.call @sched_queued(%rq) : (!llvm.ptr) -> i64
    %k = llvm.call @deque_size(%dq) : (!llvm.ptr) -> i64
    %nrp = func.call @sched_need_resched_ptr() : () -> !llvm.ptr
    %nr = llvm.load %nrp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %queued = arith.ori %n, %k : i64
    %busy = arith.ori %queued, %nr : i64
    %idle = arith.cmpi eq, %busy, %c0 : i64
    %before = arith.cmpi slt, %now, %limit : i64
    %go = arith.andi %idle, %before : i1
    cf.cond_br %go, ^reap, ^stop
  ^reap:
    %fl = native.irq_save
    %reaped = llvm.call @vq_reap(%vq) : (!llvm.ptr) -> i64
    native.irq_restore %fl
    %later = arith.addi %now, %interval : i64
    cf.br ^check(%later : i64)
  ^stop:
    %spent = arith.subi %now, %start : i64
    llvm.call @haltpoll_note_poll(%cpu, %spent) : (i64, i64) -> ()
    return
  ^exit:
    return
  }

  func.func private @sync_wait(%dev: !llvm.ptr, %req: !llvm.ptr, %w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %ms = arith.constant 1000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %submitted = layout.load %req, @blk_req::@queue : !llvm.ptr -> !llvm.ptr
    %direct = llvm.icmp "ne" %submitted, %null : !llvm.ptr
    %q = scf.if %direct -> (!llvm.ptr) {
      scf.yield %submitted : !llvm.ptr
    } else {
      %local = func.call @pick_queue(%dev) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %local : !llvm.ptr
    }
    %vq = layout.load %q, @blk_queue::@vq : !llvm.ptr -> !llvm.ptr
    %may = llvm.call @sched_may_block() : () -> i1
    %vec = llvm.call @vq_stat(%vq, %c10) : (!llvm.ptr, i64) -> i64
    %hasvec = arith.cmpi ne, %vec, %c0 : i64
    %task = layout.load %dev, @blk_dev::@wd_task atomic acquire : !llvm.ptr -> !llvm.ptr
    %watched = llvm.icmp "ne" %task, %null : !llvm.ptr
    %irq = arith.andi %may, %hasvec : i1
    %sleep = arith.andi %irq, %watched : i1
    scf.if %sleep {
      %op = layout.load %req, @blk_req::@op : !llvm.ptr -> i64
      %read = arith.cmpi eq, %op, %c0 : i64
      %inflight = layout.load %dev, @blk_dev::@inflight atomic acquire : !llvm.ptr -> i64
      %single = arith.cmpi eq, %inflight, %c1 : i64
      %alone = arith.andi %single, %direct : i1
      %poll = arith.andi %alone, %read : i1
      scf.if %poll {
        func.call @poll_read(%vq, %w) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %done = layout.load %w, @vq_waiter::@done atomic acquire : !llvm.ptr -> i64
      %pending = arith.cmpi eq, %done, %c0 : i64
      scf.if %pending {
        %v = work.wait %w
      }
    } else {
      %nq = func.call @nqueues(%dev) : (!llvm.ptr) -> i64
      scf.while : () -> () {
        %now = llvm.call @monotonic_ns() : () -> i64
        %slice = arith.addi %now, %ms : i64
        %expired = func.call @vq_wait(%vq, %w, %slice) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.condition(%expired)
      } do {
        scf.for %i = %c0 to %nq step %c1 : i64 {
          %qq = func.call @queue(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %vv = layout.load %qq, @blk_queue::@vq : !llvm.ptr -> !llvm.ptr
          %n = llvm.call @vq_reap(%vv) : (!llvm.ptr) -> i64
        }
        %t = func.call @blk_check_timeouts(%dev) : (!llvm.ptr) -> i64
        scf.yield
      }
    }
    return
  }

  func.func @blk_sync(%dev: !llvm.ptr, %req: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %req, @blk_req::@queue : !llvm.ptr, !llvm.ptr
    %wb = layout.size @vq_waiter
    %w = llvm.alloca %wb x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @vq_waiter_init(%w) : (!llvm.ptr) -> ()
    %cbp = work.fn_addr @sync_cb
    layout.store %cbp, %req, @blk_req::@cb : !llvm.ptr, !llvm.ptr
    layout.store %w, %req, @blk_req::@ctx : !llvm.ptr, !llvm.ptr
    // Synchronous: the request unplugs its queue.
    func.call @flag_set(%req, %c1) : (!llvm.ptr, i64) -> ()
    %rc = func.call @blk_submit(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %done = layout.load %w, @vq_waiter::@done atomic acquire : !llvm.ptr -> i64
      %pending = arith.cmpi eq, %done, %c0 : i64
      scf.if %pending {
        func.call @sync_wait(%dev, %req, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      }
      %st = func.call @vq_waiter_result(%w) : (!llvm.ptr) -> i64
      scf.yield %st : i64
    } else {
      scf.yield %rc : i64
    }
    return %r : i64
  }


  // One buffer of `len` bytes (a multiple of 512).
  func.func @blk_dev_rw(%dev: !llvm.ptr, %op: i64, %sector: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c511 = arith.constant 511 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %frac = arith.andi %len, %c511 : i64
    %bad = arith.cmpi ne, %frac, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      // A one-buffer span: ring0-lower-span makes it one @sg on the stack.
      %s0 = io.sg_new : !io.sg<1>
      %s1 = io.sg_push %s0, %buf, %len : !io.sg<1>
      %span = io.sg_data %s1 : !io.sg<1>
      %nspan = io.sg_len %s1 : !io.sg<1>
      %reqb = layout.size @blk_req
      %req = llvm.alloca %reqb x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %ns = arith.shrui %len, %c9 : i64
      func.call @blk_req_init(%req, %op, %sector, %span, %nspan, %ns, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      %st = func.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %st : i64
    }
    return %r : i64
  }

  // A data-less op (FLUSH, DISCARD, WRITE_ZEROES, SECURE_ERASE, zone
  // management) over [sector, sector + n).
  func.func private @dev_cmd(%dev: !llvm.ptr, %op: i64, %sector: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %reqb = layout.size @blk_req
    %req = llvm.alloca %reqb x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @blk_req_init(%req, %op, %sector, %null, %c0, %n, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    %st = func.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
    return %st : i64
  }

  // One device-written buffer of `len` bytes for op (GET_LIFETIME,
  // ZONE_REPORT); the request status.
  func.func private @dev_query(%dev: !llvm.ptr, %op: i64, %sector: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s0 = io.sg_new : !io.sg<1>
    %s1 = io.sg_push %s0, %buf, %len : !io.sg<1>
    %span = io.sg_data %s1 : !io.sg<1>
    %nspan = io.sg_len %s1 : !io.sg<1>
    %reqb = layout.size @blk_req
    %req = llvm.alloca %reqb x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @blk_req_init(%req, %op, %sector, %span, %nspan, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    %st = func.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
    return %st : i64
  }

  func.func @blk_dev_flush(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %r = func.call @dev_cmd(%dev, %c4, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }
  func.func @blk_dev_discard(%dev: !llvm.ptr, %sector: i64, %n: i64) -> i64 {
    %c11 = arith.constant 11 : i64
    %r = func.call @dev_cmd(%dev, %c11, %sector, %n) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }
  func.func @blk_dev_write_zeroes(%dev: !llvm.ptr, %sector: i64, %n: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %r = func.call @dev_cmd(%dev, %c13, %sector, %n) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }
  func.func @blk_dev_secure_erase(%dev: !llvm.ptr, %sector: i64, %n: i64) -> i64 {
    %c14 = arith.constant 14 : i64
    %r = func.call @dev_cmd(%dev, %c14, %sector, %n) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }

  // Cache mode (§5.2.5): writes the writeback field and reads it back;
  // leaving writeback mode flushes the volatile cache first.
  func.func @blk_set_write_cache(%dev: !llvm.ptr, %on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %fflush = arith.constant 512 : i64
    %fwce = arith.constant 2048 : i64
    %eio = arith.constant -5 : i64
    %eopnotsupp = arith.constant -95 : i64
    %feat = layout.load %dev, @blk_dev::@features : !llvm.ptr -> i64
    %w0 = arith.andi %feat, %fwce : i64
    %nowce = arith.cmpi eq, %w0, %c0 : i64
    %r = scf.if %nowce -> (i64) {
      scf.yield %eopnotsupp : i64
    } else {
      %want0 = arith.cmpi ne, %on, %c0 : i64
      %want = arith.extui %want0 : i1 to i64
      %cur = layout.load %dev, @blk_dev::@writeback atomic acquire : !llvm.ptr -> i64
      %f0 = arith.andi %feat, %fflush : i64
      %hasfl = arith.cmpi ne, %f0, %c0 : i64
      %wasb = arith.cmpi ne, %cur, %c0 : i64
      %leave0 = arith.andi %wasb, %hasfl : i1
      %true = arith.constant true
      %towt = arith.xori %want0, %true : i1
      %flush = arith.andi %leave0, %towt : i1
      %rc = scf.if %flush -> (i64) {
        %x = func.call @blk_dev_flush(%dev) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %failed = arith.cmpi slt, %rc, %c0 : i64
      %rr = scf.if %failed -> (i64) {
        scf.yield %rc : i64
      } else {
        %vdev = layout.load %dev, @blk_dev::@vdev : !llvm.ptr -> !llvm.ptr
        llvm.call @virtio_cfg_write8(%vdev, %c32, %want) : (!llvm.ptr, i64, i64) -> ()
        %v = llvm.call @virtio_cfg_read8(%vdev, %c32) : (!llvm.ptr, i64) -> i64
        %on1 = arith.cmpi ne, %v, %c0 : i64
        %now = arith.extui %on1 : i1 to i64
        layout.store %now, %dev, @blk_dev::@writeback atomic release : i64, !llvm.ptr
        %same = arith.cmpi eq, %now, %want : i64
        %x = arith.select %same, %c0, %eio : i64
        scf.yield %x : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // GET_LIFETIME (§5.2.6): pre_eol_info | typ_a << 16 | typ_b << 32.
  func.func @blk_lifetime(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @blk_lifetime
    %buf = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %st = func.call @dev_query(%dev, %c10, %c0, %buf, %sz) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %st, %c0 : i64
      %pe16 = layout.load %buf, @blk_lifetime::@pre_eol : !llvm.ptr -> i16
      %a16 = layout.load %buf, @blk_lifetime::@typ_a : !llvm.ptr -> i16
      %b16 = layout.load %buf, @blk_lifetime::@typ_b : !llvm.ptr -> i16
      %pe = arith.extui %pe16 : i16 to i64
      %a = arith.extui %a16 : i16 to i64
      %b = arith.extui %b16 : i16 to i64
      %as = arith.shli %a, %c16 : i64
      %bs = arith.shli %b, %c32 : i64
      %v0 = arith.ori %pe, %as : i64
      %v = arith.ori %v0, %bs : i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %x = arith.select %bad, %st, %v : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // ZONE_REPORT (virtio 1.3 §5.2.6.3): up to `max` zones from the one
  // holding `sector`, as @blk_zone records; the number reported.
  func.func @blk_zone_report(%dev: !llvm.ptr, %sector: i64, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %zero = arith.cmpi eq, %max, %c0 : i64
    %r = scf.if %zero -> (i64) {
      scf.yield %einval : i64
    } else {
      %hsz = layout.size @blk_zone_rhdr
      %dsz = layout.size @blk_zone_desc
      %body = arith.muli %max, %dsz : i64
      %bytes = arith.addi %hsz, %body : i64
      %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %rr = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        %st = func.call @dev_query(%dev, %c16, %sector, %buf, %bytes) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %bad = arith.cmpi slt, %st, %c0 : i64
        %x = scf.if %bad -> (i64) {
          scf.yield %st : i64
        } else {
          %nr = layout.load %buf, @blk_zone_rhdr::@nr_zones : !llvm.ptr -> i64
          %n = arith.minui %nr, %max : i64
          %zsz = layout.size @blk_zone
          scf.for %i = %c0 to %n step %c1 : i64 {
            %do = arith.muli %i, %dsz : i64
            %doff = arith.addi %hsz, %do : i64
            %d = llvm.getelementptr %buf[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %zo = arith.muli %i, %zsz : i64
            %z = llvm.getelementptr %out[%zo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %start = layout.load %d, @blk_zone_desc::@start : !llvm.ptr -> i64
            %cap = layout.load %d, @blk_zone_desc::@cap : !llvm.ptr -> i64
            %wp = layout.load %d, @blk_zone_desc::@wp : !llvm.ptr -> i64
            %t8 = layout.load %d, @blk_zone_desc::@type : !llvm.ptr -> i8
            %s8 = layout.load %d, @blk_zone_desc::@state : !llvm.ptr -> i8
            %t = arith.extui %t8 : i8 to i64
            %s = arith.extui %s8 : i8 to i64
            layout.store %start, %z, @blk_zone::@start : i64, !llvm.ptr
            layout.store %cap, %z, @blk_zone::@cap : i64, !llvm.ptr
            layout.store %wp, %z, @blk_zone::@wp : i64, !llvm.ptr
            layout.store %t, %z, @blk_zone::@type : i64, !llvm.ptr
            layout.store %s, %z, @blk_zone::@state : i64, !llvm.ptr
          }
          scf.yield %n : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %x : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // ZONE_OPEN (18), ZONE_CLOSE (20), ZONE_FINISH (22), ZONE_RESET (24) of
  // the zone starting at `sector`, or ZONE_RESET_ALL (26).
  func.func @blk_zone_mgmt(%dev: !llvm.ptr, %op: i64, %sector: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %kind = func.call @op_kind(%op) : (i64) -> i64
    %zm = arith.cmpi eq, %kind, %c4 : i64
    %r = scf.if %zm -> (i64) {
      %x = func.call @dev_cmd(%dev, %op, %sector, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // ZONE_APPEND of one buffer (a multiple of 512 bytes) to the zone
  // starting at `sector`; the sector the device wrote it at.
  func.func @blk_zone_append(%dev: !llvm.ptr, %sector: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c15 = arith.constant 15 : i64
    %r = func.call @blk_dev_rw(%dev, %c15, %sector, %buf, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  //===-- device registry and queries -----------------------------------===//

  func.func @blk_count() -> i64 {
    %g = llvm.mlir.addressof @blk_ndev : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @blk_at(%i: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @blk_count() : () -> i64
    %ok = arith.cmpi ult, %i, %n : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %g = llvm.mlir.addressof @blk_devs : !llvm.ptr
      %p = llvm.getelementptr %g[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
      %v = llvm.load %p : !llvm.ptr -> !llvm.ptr
      scf.yield %v : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @blk_main() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %d = func.call @blk_at(%c0) : (i64) -> !llvm.ptr
    return %d : !llvm.ptr
  }

  // NUL-terminated strings a and b are equal (b at most 24 bytes).
  func.func private @streq(%a: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %z8 = arith.constant 0 : i8
    %true = arith.constant true
    %false = arith.constant false
    %r:3 = scf.while (%i = %c0, %eq = %true, %go = %true) : (i64, i1, i1) -> (i64, i1, i1) {
      %in = arith.cmpi ult, %i, %c24 : i64
      %g = arith.andi %go, %in : i1
      scf.condition(%g) %i, %eq, %go : i64, i1, i1
    } do {
    ^bb0(%i0: i64, %e0: i1, %g0: i1):
      %pa = llvm.getelementptr %a[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %b[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %xa = llvm.load %pa : !llvm.ptr -> i8
      %xb = llvm.load %pb : !llvm.ptr -> i8
      %same = arith.cmpi eq, %xa, %xb : i8
      %end = arith.cmpi eq, %xa, %z8 : i8
      %stop0 = arith.xori %same, %true : i1
      %stop = arith.ori %stop0, %end : i1
      %cont = arith.xori %stop, %true : i1
      %i1 = arith.addi %i0, %c1 : i64
      scf.yield %i1, %same, %cont : i64, i1, i1
    }
    return %r#1 : i1
  }

  func.func @blk_find(%serial: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @blk_count() : () -> i64
    %found = scf.for %i = %c0 to %n step %c1 iter_args(%f = %null) -> (!llvm.ptr) : i64 {
      %nul13 = llvm.mlir.zero : !llvm.ptr
      %have = llvm.icmp "eq" %f, %nul13 : !llvm.ptr
      %r = scf.if %have -> (!llvm.ptr) {
        %d = func.call @blk_at(%i) : (i64) -> !llvm.ptr
        %s = layout.addr %d, @blk_dev::@serial : !llvm.ptr
        %eq = func.call @streq(%serial, %s) : (!llvm.ptr, !llvm.ptr) -> i1
        %v = arith.select %eq, %d, %null : !llvm.ptr
        scf.yield %v : !llvm.ptr
      } else {
        scf.yield %f : !llvm.ptr
      }
      scf.yield %r : !llvm.ptr
    }
    return %found : !llvm.ptr
  }

  func.func @blk_capacity(%dev: !llvm.ptr) -> i64 {
    %v = layout.load %dev, @blk_dev::@capacity : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @blk_block_size(%dev: !llvm.ptr) -> i64 {
    %v = layout.load %dev, @blk_dev::@block_size : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @blk_queue_count(%dev: !llvm.ptr) -> i64 {
    %v = func.call @nqueues(%dev) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func @blk_features(%dev: !llvm.ptr) -> i64 {
    %v = layout.load %dev, @blk_dev::@features : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @blk_serial(%dev: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %dev, @blk_dev::@serial : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func @blk_vq(%dev: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = func.call @queue(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %vq = layout.load %q, @blk_queue::@vq : !llvm.ptr -> !llvm.ptr
    return %vq : !llvm.ptr
  }
  func.func @blk_set_ra_max(%dev: !llvm.ptr, %sectors: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cap = layout.load %dev, @blk_dev::@ra_cap : !llvm.ptr -> i64
    %lo = arith.maxui %sectors, %c8 : i64
    %v = arith.minui %lo, %cap : i64
    %ns = layout.constant @RA_STREAMS
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %s = func.call @ra_slot_at(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ra = layout.addr %s, @ra_slot::@ra : !llvm.ptr
      %fl = func.call @slot_lock(%s) : (!llvm.ptr) -> i64
      layout.store %v, %ra, @ra::@max : i64, !llvm.ptr
      func.call @slot_unlock(%s, %fl) : (!llvm.ptr, i64) -> ()
    }
    return %v : i64
  }
  func.func @blk_set_depth(%dev: !llvm.ptr, %depth: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nq = func.call @nqueues(%dev) : (!llvm.ptr) -> i64
    %first = scf.for %i = %c0 to %nq step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = func.call @queue(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
      %n = layout.load %q, @blk_queue::@npool : !llvm.ptr -> i64
      %lo = arith.maxui %depth, %c1 : i64
      %v = arith.minui %lo, %n : i64
      %bq = layout.addr %q, @blk_queue::@bq : !llvm.ptr
      llvm.call @bq_set_depth(%bq, %v) : (!llvm.ptr, i64) -> ()
      func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
      %is0 = arith.cmpi eq, %i, %c0 : i64
      %a = arith.select %is0, %v, %acc : i64
      scf.yield %a : i64
    }
    return %first : i64
  }

  func.func @blk_stat(%dev: !llvm.ptr, %k: i64) -> i64 {
    %v = layout.load %dev, @blk_dev::@counters[%k] atomic acquire : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @blk_attr(%dev: !llvm.ptr, %k: i64) -> i64 {
    %c18 = arith.constant 18 : i64
    %einval = arith.constant -22 : i64
    %in = arith.cmpi ult, %k, %c18 : i64
    %r = scf.if %in -> (i64) {
      %vals = llvm.alloca %c18 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %v0 = layout.load %dev, @blk_dev::@cyls : !llvm.ptr -> i64
      %v1 = layout.load %dev, @blk_dev::@heads : !llvm.ptr -> i64
      %v2 = layout.load %dev, @blk_dev::@secs : !llvm.ptr -> i64
      %v3 = layout.load %dev, @blk_dev::@pbs : !llvm.ptr -> i64
      %v4 = layout.load %dev, @blk_dev::@align_off : !llvm.ptr -> i64
      %v5 = layout.load %dev, @blk_dev::@min_io : !llvm.ptr -> i64
      %v6 = layout.load %dev, @blk_dev::@opt_io : !llvm.ptr -> i64
      %v7 = layout.load %dev, @blk_dev::@writeback atomic acquire : !llvm.ptr -> i64
      %v8 = layout.load %dev, @blk_dev::@se_max : !llvm.ptr -> i64
      %v9 = layout.load %dev, @blk_dev::@se_seg : !llvm.ptr -> i64
      %v10 = layout.load %dev, @blk_dev::@se_align : !llvm.ptr -> i64
      %v11 = layout.load %dev, @blk_dev::@zmodel : !llvm.ptr -> i64
      %v12 = layout.load %dev, @blk_dev::@zsectors : !llvm.ptr -> i64
      %v13 = layout.load %dev, @blk_dev::@nzones : !llvm.ptr -> i64
      %v14 = layout.load %dev, @blk_dev::@zmax_open : !llvm.ptr -> i64
      %v15 = layout.load %dev, @blk_dev::@zmax_active : !llvm.ptr -> i64
      %v16 = layout.load %dev, @blk_dev::@zmax_append : !llvm.ptr -> i64
      %v17 = layout.load %dev, @blk_dev::@zgran : !llvm.ptr -> i64
      %p0 = llvm.getelementptr %vals[0] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v0, %p0 : i64, !llvm.ptr
      %p1 = llvm.getelementptr %vals[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v1, %p1 : i64, !llvm.ptr
      %p2 = llvm.getelementptr %vals[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v2, %p2 : i64, !llvm.ptr
      %p3 = llvm.getelementptr %vals[3] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v3, %p3 : i64, !llvm.ptr
      %p4 = llvm.getelementptr %vals[4] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v4, %p4 : i64, !llvm.ptr
      %p5 = llvm.getelementptr %vals[5] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v5, %p5 : i64, !llvm.ptr
      %p6 = llvm.getelementptr %vals[6] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v6, %p6 : i64, !llvm.ptr
      %p7 = llvm.getelementptr %vals[7] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v7, %p7 : i64, !llvm.ptr
      %p8 = llvm.getelementptr %vals[8] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v8, %p8 : i64, !llvm.ptr
      %p9 = llvm.getelementptr %vals[9] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v9, %p9 : i64, !llvm.ptr
      %p10 = llvm.getelementptr %vals[10] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v10, %p10 : i64, !llvm.ptr
      %p11 = llvm.getelementptr %vals[11] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v11, %p11 : i64, !llvm.ptr
      %p12 = llvm.getelementptr %vals[12] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v12, %p12 : i64, !llvm.ptr
      %p13 = llvm.getelementptr %vals[13] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v13, %p13 : i64, !llvm.ptr
      %p14 = llvm.getelementptr %vals[14] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v14, %p14 : i64, !llvm.ptr
      %p15 = llvm.getelementptr %vals[15] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v15, %p15 : i64, !llvm.ptr
      %p16 = llvm.getelementptr %vals[16] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v16, %p16 : i64, !llvm.ptr
      %p17 = llvm.getelementptr %vals[17] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %v17, %p17 : i64, !llvm.ptr
      %pk = llvm.getelementptr %vals[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %pk : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @blk_queue_stat(%dev: !llvm.ptr, %i: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %q = func.call @queue(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %bq = layout.addr %q, @blk_queue::@bq : !llvm.ptr
    %bf = layout.addr %q, @blk_queue::@bf : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
    %a = llvm.call @bq_completed(%bq) : (!llvm.ptr) -> i64
    %b = llvm.call @bq_peak(%bq) : (!llvm.ptr) -> i64
    %c = llvm.call @bq_depth(%bq) : (!llvm.ptr) -> i64
    %d = llvm.call @bq_inflight(%bq) : (!llvm.ptr) -> i64
    %free = layout.load %q, @blk_queue::@nfree : !llvm.ptr -> i64
    %cls = arith.subi %k, %c5 : i64
    %iscls = arith.cmpi ult, %cls, %c4 : i64
    %backlog = scf.if %iscls -> (i64) {
      %v = llvm.call @bf_class_count(%bf, %cls) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      %v = llvm.call @bf_count(%bf) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %is1 = arith.cmpi eq, %k, %c1 : i64
    %is2 = arith.cmpi eq, %k, %c2 : i64
    %is3 = arith.cmpi eq, %k, %c3 : i64
    %is9 = arith.cmpi eq, %k, %c9 : i64
    %x9 = arith.select %is9, %free, %backlog : i64
    %x3 = arith.select %is3, %d, %x9 : i64
    %x2 = arith.select %is2, %c, %x3 : i64
    %x1 = arith.select %is1, %b, %x2 : i64
    %x0 = arith.select %is0, %a, %x1 : i64
    return %x0 : i64
  }

  //===-- probe ---------------------------------------------------------===//

  // Creates up to `nq` (vqset_size) request queues as the device's queue
  // set; returns how many exist.  The @blk_queue objects come first: each
  // is its virtqueue's callback context.
  func.func private @make_queues(%dev: !llvm.ptr, %vdev: !llvm.ptr, %nq: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %qsize = layout.size @blk_queue
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %q0 = arith.constant 256 : i64
    %q1 = arith.constant 128 : i64
    %q2 = arith.constant 64 : i64
    %q3 = arith.constant 32 : i64
    %arr = layout.load %dev, @blk_dev::@queues : !llvm.ptr -> !llvm.ptr
    %cbp = work.fn_addr @blk_vq_done
    %tfn = work.fn_addr @plug_expired
    %got:2 = scf.while (%k = %c0, %go = %true) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi ult, %k, %nq : i64
      %g = arith.andi %more, %go : i1
      scf.condition(%g) %k, %go : i64, i1
    } do {
    ^bb0(%k0: i64, %g0: i1):
      %q = llvm.call @alloc_zeroed(%qsize) : (i64) -> !llvm.ptr
      %qn = llvm.icmp "eq" %q, %null : !llvm.ptr
      %res:2 = scf.if %qn -> (i64, i1) {
        scf.yield %k0, %false : i64, i1
      } else {
        %slot = llvm.getelementptr %arr[%k0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %q, %slot : !llvm.ptr, !llvm.ptr
        %k1 = arith.addi %k0, %c1 : i64
        scf.yield %k1, %true : i64, i1
      }
      scf.yield %res#0, %res#1 : i64, i1
    }
    %have = arith.cmpi ugt, %got#0, %c0 : i64
    %set = scf.if %have -> (!llvm.ptr) {
      %s = func.call @vqset_new(%vdev, %c0, %got#0, %cbp, %arr) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %s : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %noset = llvm.icmp "eq" %set, %null : !llvm.ptr
    %made = scf.if %noset -> (i64) {
      scf.yield %c0 : i64
    } else {
      %n = func.call @vqset_count(%set) : (!llvm.ptr) -> i64
      scf.yield %n : i64
    }
    layout.store %set, %dev, @blk_dev::@vqs : !llvm.ptr, !llvm.ptr
    scf.for %k = %c0 to %made step %c1 : i64 {
      %q = func.call @queue(%dev, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %vq = func.call @vqset_vq(%set, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %vq, %q, @blk_queue::@vq : !llvm.ptr, !llvm.ptr
      layout.store %dev, %q, @blk_queue::@dev : !llvm.ptr, !llvm.ptr
      layout.store %k, %q, @blk_queue::@index : i64, !llvm.ptr
      %size = llvm.call @vq_stat(%vq, %c7) : (!llvm.ptr, i64) -> i64
      %bq = layout.addr %q, @blk_queue::@bq : !llvm.ptr
      llvm.call @bq_init(%bq, %size) : (!llvm.ptr, i64) -> ()
      %bf = layout.addr %q, @blk_queue::@bf : !llvm.ptr
      llvm.call @bf_init(%bf, %q0, %q1, %q2, %q3) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %t = layout.addr %q, @blk_queue::@timer : !llvm.ptr
      llvm.call @timer_init(%t, %tfn, %q) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    // Queue objects beyond the queues the device gave.
    scf.for %k = %made to %got#0 step %c1 : i64 {
      %slot = llvm.getelementptr %arr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %q = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%q) : (!llvm.ptr) -> ()
      llvm.store %null, %slot : !llvm.ptr, !llvm.ptr
    }
    return %made : i64
  }

  // Each queue's command pool: as many slots as its depth (ring size),
  // each with room for segcap data segments.  False without memory.
  func.func private @make_pools(%dev: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %segcap = layout.load %dev, @blk_dev::@segcap : !llvm.ptr -> i64
    %n2 = arith.addi %segcap, %c2 : i64
    %sgb = layout.size @sg
    %sgs = arith.muli %n2, %sgb : i64
    %cb = layout.size @blk_cmd
    %size = arith.addi %cb, %sgs : i64
    %nq = func.call @nqueues(%dev) : (!llvm.ptr) -> i64
    %ok = scf.for %i = %c0 to %nq step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %r = scf.if %acc -> (i1) {
        %q = func.call @queue(%dev, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %bq = layout.addr %q, @blk_queue::@bq : !llvm.ptr
        %depth = llvm.call @bq_depth(%bq) : (!llvm.ptr) -> i64
        %x = func.call @pool_init(%q, %depth, %size) : (!llvm.ptr, i64, i64) -> i1
        scf.yield %x : i1
      } else {
        scf.yield %acc : i1
      }
      scf.yield %r : i1
    }
    return %ok : i1
  }

  // Device configuration (§5.2.4).
  func.func private @read_config(%dev: !llvm.ptr, %vdev: !llvm.ptr, %f: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c36 = arith.constant 36 : i64
    %c48 = arith.constant 48 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %c68 = arith.constant 68 : i64
    %c72 = arith.constant 72 : i64
    %c76 = arith.constant 76 : i64
    %c80 = arith.constant 80 : i64
    %c84 = arith.constant 84 : i64
    %c88 = arith.constant 88 : i64
    %c92 = arith.constant 92 : i64
    %c512 = arith.constant 512 : i64
    %fsize = arith.constant 2 : i64
    %fseg = arith.constant 4 : i64
    %fgeo = arith.constant 16 : i64
    %fbs = arith.constant 64 : i64
    %fflush = arith.constant 512 : i64
    %ftopo = arith.constant 1024 : i64
    %fwce = arith.constant 2048 : i64
    %fdisc = arith.constant 8192 : i64
    %fwz = arith.constant 16384 : i64
    %fse = arith.constant 65536 : i64
    %fzoned = arith.constant 131072 : i64
    %big = arith.constant 1073741824 : i64
    %m512 = arith.constant -512 : i64
    %cap = llvm.call @virtio_cfg_read64(%vdev, %c0) : (!llvm.ptr, i64) -> i64
    layout.store %cap, %dev, @blk_dev::@capacity : i64, !llvm.ptr
    layout.store %f, %dev, @blk_dev::@features : i64, !llvm.ptr
    %hs0 = arith.andi %f, %fsize : i64
    %hs = arith.cmpi ne, %hs0, %c0 : i64
    %sm = scf.if %hs -> (i64) {
      %v = llvm.call @virtio_cfg_read32(%vdev, %c8) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %big : i64
    }
    %sm1 = arith.andi %sm, %m512 : i64
    %sm2 = arith.maxui %sm1, %c512 : i64
    layout.store %sm2, %dev, @blk_dev::@size_max : i64, !llvm.ptr
    %hg0 = arith.andi %f, %fseg : i64
    %hg = arith.cmpi ne, %hg0, %c0 : i64
    %vq0 = func.call @queue(%dev, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %vqp = layout.load %vq0, @blk_queue::@vq : !llvm.ptr -> !llvm.ptr
    %c7 = arith.constant 7 : i64
    %ring = llvm.call @vq_stat(%vqp, %c7) : (!llvm.ptr, i64) -> i64
    %ringseg = arith.subi %ring, %c2 : i64
    %c126 = arith.constant 126 : i64
    %dflt = arith.minui %ringseg, %c126 : i64
    %sg = scf.if %hg -> (i64) {
      %v = llvm.call @virtio_cfg_read32(%vdev, %c12) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %dflt : i64
    }
    %sg1 = arith.maxui %sg, %c1 : i64
    layout.store %sg1, %dev, @blk_dev::@seg_max : i64, !llvm.ptr
    %segs = layout.constant @BLK_CMD_SEGS
    %segcap = arith.minui %sg1, %segs : i64
    layout.store %segcap, %dev, @blk_dev::@segcap : i64, !llvm.ptr
    // GEOMETRY: cylinders (le16), heads, sectors (u8).
    %hgeo0 = arith.andi %f, %fgeo : i64
    %hgeo = arith.cmpi ne, %hgeo0, %c0 : i64
    scf.if %hgeo {
      %cy = llvm.call @virtio_cfg_read16(%vdev, %c16) : (!llvm.ptr, i64) -> i64
      %hd = llvm.call @virtio_cfg_read8(%vdev, %c18) : (!llvm.ptr, i64) -> i64
      %se = llvm.call @virtio_cfg_read8(%vdev, %c19) : (!llvm.ptr, i64) -> i64
      layout.store %cy, %dev, @blk_dev::@cyls : i64, !llvm.ptr
      layout.store %hd, %dev, @blk_dev::@heads : i64, !llvm.ptr
      layout.store %se, %dev, @blk_dev::@secs : i64, !llvm.ptr
    }
    %hb0 = arith.andi %f, %fbs : i64
    %hb = arith.cmpi ne, %hb0, %c0 : i64
    %bs = scf.if %hb -> (i64) {
      %v = llvm.call @virtio_cfg_read32(%vdev, %c20) : (!llvm.ptr, i64) -> i64
      %v1 = arith.maxui %v, %c512 : i64
      scf.yield %v1 : i64
    } else {
      scf.yield %c512 : i64
    }
    layout.store %bs, %dev, @blk_dev::@block_size : i64, !llvm.ptr
    // TOPOLOGY: physical_block_exp, alignment_offset (u8), min_io_size
    // (le16), opt_io_size (le32), in logical blocks.
    %ht0 = arith.andi %f, %ftopo : i64
    %ht = arith.cmpi ne, %ht0, %c0 : i64
    %pbs, %ao, %mio, %oio = scf.if %ht -> (i64, i64, i64, i64) {
      %exp = llvm.call @virtio_cfg_read8(%vdev, %c24) : (!llvm.ptr, i64) -> i64
      %al = llvm.call @virtio_cfg_read8(%vdev, %c25) : (!llvm.ptr, i64) -> i64
      %mi = llvm.call @virtio_cfg_read16(%vdev, %c26) : (!llvm.ptr, i64) -> i64
      %oi = llvm.call @virtio_cfg_read32(%vdev, %c28) : (!llvm.ptr, i64) -> i64
      %c15 = arith.constant 15 : i64
      %e = arith.minui %exp, %c15 : i64
      %p = arith.shli %bs, %e : i64
      %a = arith.muli %al, %bs : i64
      %m = arith.muli %mi, %bs : i64
      %o = arith.muli %oi, %bs : i64
      scf.yield %p, %a, %m, %o : i64, i64, i64, i64
    } else {
      scf.yield %bs, %c0, %c0, %c0 : i64, i64, i64, i64
    }
    layout.store %pbs, %dev, @blk_dev::@pbs : i64, !llvm.ptr
    layout.store %ao, %dev, @blk_dev::@align_off : i64, !llvm.ptr
    layout.store %mio, %dev, @blk_dev::@min_io : i64, !llvm.ptr
    layout.store %oio, %dev, @blk_dev::@opt_io : i64, !llvm.ptr
    // Cache mode (§5.2.5).
    %hw0 = arith.andi %f, %fwce : i64
    %hw = arith.cmpi ne, %hw0, %c0 : i64
    %hf0 = arith.andi %f, %fflush : i64
    %hf = arith.cmpi ne, %hf0, %c0 : i64
    %wb = scf.if %hw -> (i1) {
      %v = llvm.call @virtio_cfg_read8(%vdev, %c32) : (!llvm.ptr, i64) -> i64
      %on = arith.cmpi ne, %v, %c0 : i64
      scf.yield %on : i1
    } else {
      scf.yield %hf : i1
    }
    %wb64 = arith.extui %wb : i1 to i64
    layout.store %wb64, %dev, @blk_dev::@writeback : i64, !llvm.ptr
    %hd0 = arith.andi %f, %fdisc : i64
    %hd = arith.cmpi ne, %hd0, %c0 : i64
    %md = scf.if %hd -> (i64) {
      %v = llvm.call @virtio_cfg_read32(%vdev, %c36) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    layout.store %md, %dev, @blk_dev::@max_discard : i64, !llvm.ptr
    %hz0 = arith.andi %f, %fwz : i64
    %hz = arith.cmpi ne, %hz0, %c0 : i64
    %mz = scf.if %hz -> (i64) {
      %v = llvm.call @virtio_cfg_read32(%vdev, %c48) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    layout.store %mz, %dev, @blk_dev::@max_wzeroes : i64, !llvm.ptr
    // SECURE_ERASE limits.
    %hse0 = arith.andi %f, %fse : i64
    %hse = arith.cmpi ne, %hse0, %c0 : i64
    scf.if %hse {
      %a = llvm.call @virtio_cfg_read32(%vdev, %c60) : (!llvm.ptr, i64) -> i64
      %b = llvm.call @virtio_cfg_read32(%vdev, %c64) : (!llvm.ptr, i64) -> i64
      %c = llvm.call @virtio_cfg_read32(%vdev, %c68) : (!llvm.ptr, i64) -> i64
      layout.store %a, %dev, @blk_dev::@se_max : i64, !llvm.ptr
      layout.store %b, %dev, @blk_dev::@se_seg : i64, !llvm.ptr
      layout.store %c, %dev, @blk_dev::@se_align : i64, !llvm.ptr
    }
    // ZONED characteristics; host-aware is presented as a regular disk.
    %hzn0 = arith.andi %f, %fzoned : i64
    %hzn = arith.cmpi ne, %hzn0, %c0 : i64
    scf.if %hzn {
      %model = llvm.call @virtio_cfg_read8(%vdev, %c92) : (!llvm.ptr, i64) -> i64
      %zs = llvm.call @virtio_cfg_read32(%vdev, %c72) : (!llvm.ptr, i64) -> i64
      %mo = llvm.call @virtio_cfg_read32(%vdev, %c76) : (!llvm.ptr, i64) -> i64
      %ma = llvm.call @virtio_cfg_read32(%vdev, %c80) : (!llvm.ptr, i64) -> i64
      %mp = llvm.call @virtio_cfg_read32(%vdev, %c84) : (!llvm.ptr, i64) -> i64
      %wg = llvm.call @virtio_cfg_read32(%vdev, %c88) : (!llvm.ptr, i64) -> i64
      layout.store %model, %dev, @blk_dev::@zmodel : i64, !llvm.ptr
      layout.store %zs, %dev, @blk_dev::@zsectors : i64, !llvm.ptr
      layout.store %mo, %dev, @blk_dev::@zmax_open : i64, !llvm.ptr
      layout.store %ma, %dev, @blk_dev::@zmax_active : i64, !llvm.ptr
      layout.store %mp, %dev, @blk_dev::@zmax_append : i64, !llvm.ptr
      layout.store %wg, %dev, @blk_dev::@zgran : i64, !llvm.ptr
      %nz0 = arith.cmpi ne, %zs, %c0 : i64
      scf.if %nz0 {
        %zm1 = arith.subi %zs, %c1 : i64
        %t = arith.addi %cap, %zm1 : i64
        %nz = arith.divui %t, %zs : i64
        layout.store %nz, %dev, @blk_dev::@nzones : i64, !llvm.ptr
      }
    }
    return
  }

  // GET_ID (§5.2.6): the serial, NUL-padded to 20 bytes (empty when the
  // device refuses the request).
  func.func private @read_serial(%dev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
    %sgb = layout.size @sg
    %span = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%span, %c0, %buf, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %reqb = layout.size @blk_req
    %req = llvm.alloca %reqb x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @blk_req_init(%req, %c8, %c0, %span, %c1, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    %st = func.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %st, %c20 : i64
    scf.if %ok {
      %dst = layout.addr %dev, @blk_dev::@serial : !llvm.ptr
      %cp = llvm.call @memcpy(%dst, %buf, %c20) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return
  }

  // Zone types of zones [z0, z1) into the device's zone state: ZONE_REPORT
  // requests of up to 64 zones from z0 on, each starting after the last
  // zone the previous one reported.  0 or the error.  Only states in
  // [z0, z1) are written, so ranges scanned concurrently stay disjoint.
  func.func private @zones_scan(%dev: !llvm.ptr, %z0: i64, %z1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %eio = arith.constant -5 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %zs = layout.load %dev, @blk_dev::@zsectors : !llvm.ptr -> i64
    %zsz = layout.size @blk_zone
    %obytes = arith.muli %c64, %zsz : i64
    %out = llvm.call @alloc(%obytes) : (i64) -> !llvm.ptr
    %no = llvm.icmp "eq" %out, %null : !llvm.ptr
    %r = scf.if %no -> (i64) {
      scf.yield %enomem : i64
    } else {
      %res:2 = scf.while (%z = %z0, %err = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %z, %z1 : i64
        %ok = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %more, %ok : i1
        scf.condition(%go) %z, %err : i64, i64
      } do {
      ^bb0(%za: i64, %e0: i64):
        %sec = arith.muli %za, %zs : i64
        %left = arith.subi %z1, %za : i64
        %max = arith.minui %left, %c64 : i64
        %n = func.call @blk_zone_report(%dev, %sec, %out, %max) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %bad = arith.cmpi sle, %n, %c0 : i64
        %x:2 = scf.if %bad -> (i64, i64) {
          %neg = arith.cmpi slt, %n, %c0 : i64
          %e = arith.select %neg, %n, %eio : i64
          scf.yield %za, %e : i64, i64
        } else {
          %next = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %za) -> (i64) : i64 {
            %o = arith.muli %j, %zsz : i64
            %d = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %start = layout.load %d, @blk_zone::@start : !llvm.ptr -> i64
            %t = layout.load %d, @blk_zone::@type : !llvm.ptr -> i64
            %zi = arith.divui %start, %zs : i64
            %lo = arith.cmpi uge, %zi, %z0 : i64
            %hi = arith.cmpi ult, %zi, %z1 : i64
            %in = arith.andi %lo, %hi : i1
            scf.if %in {
              %st = func.call @zstate(%dev, %zi) : (!llvm.ptr, i64) -> !llvm.ptr
              layout.store %t, %st, @blk_zstate::@type : i64, !llvm.ptr
            }
            %zi1 = arith.addi %zi, %c1 : i64
            %a = arith.maxui %acc, %zi1 : i64
            scf.yield %a : i64
          }
          // A report that does not advance is a device error.
          %stuck = arith.cmpi ule, %next, %za : i64
          %e = arith.select %stuck, %eio, %c0 : i64
          scf.yield %next, %e : i64, i64
        }
        scf.yield %x#0, %x#1 : i64, i64
      }
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      scf.yield %res#1 : i64
    }
    return %r : i64
  }

  // One range of the probe's zone scan (a task): a = {dev, first zone,
  // end zone, result}.
  func.func private @zones_scan_task(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %di = llvm.load %a : !llvm.ptr -> i64
    %dev = llvm.inttoptr %di : i64 to !llvm.ptr
    %p1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %z0 = llvm.load %p1 : !llvm.ptr -> i64
    %z1 = llvm.load %p2 : !llvm.ptr -> i64
    %e = func.call @zones_scan(%dev, %z0, %z1) : (!llvm.ptr, i64, i64) -> i64
    llvm.store %e, %p3 : i64, !llvm.ptr
    return %c0 : i64
  }

  // Host-managed device: the per-zone state, its types from zone reports.
  // The zones are split into R = min(queues, ceil(zones /
  // BLK_ZONES_PER_RANGE)) disjoint ranges whose reports run concurrently,
  // range k as a task on CPU k, so it submits on queue k (vqset: CPU c uses
  // queue c mod queues); R < 2 (one queue, or at most 64 zones: one
  // report) scans inline.  Probe latency
  // O(zones / (64 R)) report round trips instead of O(zones / 64).  0 or
  // the first range's error that fails the probe.
  func.func private @zones_init(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %eio = arith.constant -5 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %model = layout.load %dev, @blk_dev::@zmodel : !llvm.ptr -> i64
    %hm = arith.cmpi eq, %model, %c1 : i64
    %r = scf.if %hm -> (i64) {
      %zs = layout.load %dev, @blk_dev::@zsectors : !llvm.ptr -> i64
      %nz = layout.load %dev, @blk_dev::@nzones : !llvm.ptr -> i64
      %nozs = arith.cmpi eq, %zs, %c0 : i64
      %r1 = scf.if %nozs -> (i64) {
        scf.yield %eio : i64
      } else {
        %stsz = layout.size @blk_zstate
        %bytes = arith.muli %nz, %stsz : i64
        %arr = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
        %na = llvm.icmp "eq" %arr, %null : !llvm.ptr
        %r2 = scf.if %na -> (i64) {
          scf.yield %enomem : i64
        } else {
          layout.store %arr, %dev, @blk_dev::@zones : !llvm.ptr, !llvm.ptr
          %nq = func.call @nqueues(%dev) : (!llvm.ptr) -> i64
          %zpr = layout.constant @BLK_ZONES_PER_RANGE
          %zpr1 = arith.subi %zpr, %c1 : i64
          %nzr = arith.addi %nz, %zpr1 : i64
          %rz = arith.divui %nzr, %zpr : i64
          %nr = arith.minui %nq, %rz : i64
          %inline = arith.cmpi ult, %nr, %c2 : i64
          %e = scf.if %inline -> (i64) {
            %x = func.call @zones_scan(%dev, %c0, %nz) : (!llvm.ptr, i64, i64) -> i64
            scf.yield %x : i64
          } else {
            // Range k: zones [k nz / R, (k + 1) nz / R).
            %words = arith.muli %nr, %c4 : i64
            %w8 = arith.constant 8 : i64
            %abytes = arith.muli %words, %w8 : i64
            %args = llvm.call @alloc(%abytes) : (i64) -> !llvm.ptr
            %tbytes = arith.muli %nr, %w8 : i64
            %ts = llvm.call @alloc(%tbytes) : (i64) -> !llvm.ptr
            %an = llvm.icmp "eq" %args, %null : !llvm.ptr
            %tn = llvm.icmp "eq" %ts, %null : !llvm.ptr
            %mn = arith.ori %an, %tn : i1
            %y = scf.if %mn -> (i64) {
              llvm.call @free(%args) : (!llvm.ptr) -> ()
              llvm.call @free(%ts) : (!llvm.ptr) -> ()
              scf.yield %enomem : i64
            } else {
              %di = llvm.ptrtoint %dev : !llvm.ptr to i64
              scf.for %k = %c0 to %nr step %c1 : i64 {
                %k1 = arith.addi %k, %c1 : i64
                %lo0 = arith.muli %k, %nz : i64
                %lo = arith.divui %lo0, %nr : i64
                %hi0 = arith.muli %k1, %nz : i64
                %hi = arith.divui %hi0, %nr : i64
                %b = arith.muli %k, %c4 : i64
                %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
                %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
                %a3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
                llvm.store %di, %a : i64, !llvm.ptr
                llvm.store %lo, %a1 : i64, !llvm.ptr
                llvm.store %hi, %a2 : i64, !llvm.ptr
                llvm.store %c0, %a3 : i64, !llvm.ptr
                %t = work.spawn @zones_scan_task(%a) io on %k
                %tp = llvm.getelementptr %ts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
              }
              %first = scf.for %k = %c0 to %nr step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
                %tp = llvm.getelementptr %ts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
                %j = work.join %t
                %b = arith.muli %k, %c4 : i64
                %o = arith.addi %b, %c2 : i64
                %o3 = arith.addi %o, %c1 : i64
                %ep = llvm.getelementptr %args[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                %ek = llvm.load %ep : !llvm.ptr -> i64
                %fresh = arith.cmpi eq, %acc, %c0 : i64
                %v = arith.select %fresh, %ek, %acc : i64
                scf.yield %v : i64
              }
              llvm.call @free(%args) : (!llvm.ptr) -> ()
              llvm.call @free(%ts) : (!llvm.ptr) -> ()
              scf.yield %first : i64
            }
            scf.yield %y : i64
          }
          scf.yield %e : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Frees what a failed probe allocated, after virtio_close (which
  // completed every request the device held, so no callback runs on the
  // queues again): the watchdog task is stopped and joined, each queue's
  // plug timer cancelled, its command pool and the queue freed, then the
  // queue array, the zone states and dev.  arr holds nq queue pointers
  // (null past the queues made); dev or arr may be null.  The probe issues
  // no data reads, so no read-ahead generation exists yet.
  func.func private @blk_release(%dev: !llvm.ptr, %arr: !llvm.ptr, %nq: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hasdev = llvm.icmp "ne" %dev, %null : !llvm.ptr
    scf.if %hasdev {
      %t = layout.load %dev, @blk_dev::@wd_task atomic acquire : !llvm.ptr -> !llvm.ptr
      %hast = llvm.icmp "ne" %t, %null : !llvm.ptr
      scf.if %hast {
        layout.store %c1, %dev, @blk_dev::@wd_stop atomic seq_cst : i64, !llvm.ptr
        %w = layout.addr %dev, @blk_dev::@watchdog : !llvm.ptr
        work.wake %w, %c0
        %j = work.join %t
      }
      %z = layout.load %dev, @blk_dev::@zones : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%z) : (!llvm.ptr) -> ()
    }
    %hasarr = llvm.icmp "ne" %arr, %null : !llvm.ptr
    scf.if %hasarr {
      scf.for %i = %c0 to %nq step %c1 : i64 {
        %slot = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %q = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %hasq = llvm.icmp "ne" %q, %null : !llvm.ptr
        scf.if %hasq {
          %tm = layout.addr %q, @blk_queue::@timer : !llvm.ptr
          %was = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
          %pool = layout.load %q, @blk_queue::@pool : !llvm.ptr -> !llvm.ptr
          llvm.call @free(%pool) : (!llvm.ptr) -> ()
          llvm.call @free(%q) : (!llvm.ptr) -> ()
        }
      }
    }
    llvm.call @free(%arr) : (!llvm.ptr) -> ()
    llvm.call @free(%dev) : (!llvm.ptr) -> ()
    return
  }

  func.func @blk_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c34 = arith.constant 34 : i64
    %devsize = layout.size @blk_dev
    %ramin = arith.constant 131072 : i64
    %ramaxb = arith.constant 1048576 : i64
    %timeout = arith.constant 10000000000 : i64
    %fmq = arith.constant 4096 : i64
    // SIZE_MAX | SEG_MAX | GEOMETRY | RO | BLK_SIZE | FLUSH | TOPOLOGY |
    // CONFIG_WCE | MQ | DISCARD | WRITE_ZEROES | LIFETIME | SECURE_ERASE |
    // ZONED
    %wanted = arith.constant 261750 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %gn = llvm.mlir.addressof @blk_ndev : !llvm.ptr
    %ndev = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %full = arith.cmpi uge, %ndev, %c8 : i64
    %r = scf.if %full -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %o = llvm.call @virtio_open(%pci, %wanted, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %vdev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %f = llvm.call @virtio_features(%vdev) : (!llvm.ptr) -> i64
        %hmq0 = arith.andi %f, %fmq : i64
        %hmq = arith.cmpi ne, %hmq0, %c0 : i64
        %nqc = scf.if %hmq -> (i64) {
          %v = llvm.call @virtio_cfg_read16(%vdev, %c34) : (!llvm.ptr, i64) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %c1 : i64
        }
        %nq = func.call @vqset_size(%vdev, %c0, %nqc) : (!llvm.ptr, i64, i64) -> i64
        %dev = llvm.call @alloc_zeroed(%devsize) : (i64) -> !llvm.ptr
        %qb = arith.muli %nq, %c8 : i64
        %arr = llvm.call @alloc_zeroed(%qb) : (i64) -> !llvm.ptr
        %n_a = llvm.icmp "eq" %dev, %null : !llvm.ptr
        %n_b = llvm.icmp "eq" %arr, %null : !llvm.ptr
        %nomem = arith.ori %n_a, %n_b : i1
        %r3 = scf.if %nomem -> (i64) {
          scf.yield %enomem : i64
        } else {
          layout.store %vdev, %dev, @blk_dev::@vdev : !llvm.ptr, !llvm.ptr
          layout.store %arr, %dev, @blk_dev::@queues : !llvm.ptr, !llvm.ptr
          %made = func.call @make_queues(%dev, %vdev, %nq) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %some = arith.cmpi ne, %made, %c0 : i64
          %r4 = scf.if %some -> (i64) {
            func.call @read_config(%dev, %vdev, %f) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            // Read-ahead generations: max(128 KiB, 2 x opt_io), at most
            // 1 MiB, allocated per stream on demand.
            %oio = layout.load %dev, @blk_dev::@opt_io : !llvm.ptr -> i64
            %two = arith.muli %oio, %c2 : i64
            %rb0 = arith.maxui %two, %ramin : i64
            %rabytes = arith.minui %rb0, %ramaxb : i64
            %pools = func.call @make_pools(%dev) : (!llvm.ptr) -> i1
            %true = arith.constant true
            %short = arith.xori %pools, %true : i1
            %r5 = scf.if %short -> (i64) {
              scf.yield %enomem : i64
            } else {
              layout.store %timeout, %dev, @blk_dev::@timeout : i64, !llvm.ptr
              %ramax = arith.shrui %rabytes, %c9 : i64
              %nst = layout.constant @RA_STREAMS
              %c1s = arith.constant 1 : i64
              scf.for %si = %c0 to %nst step %c1s : i64 {
                %sl = func.call @ra_slot_at(%dev, %si) : (!llvm.ptr, i64) -> !llvm.ptr
                %ra = layout.addr %sl, @ra_slot::@ra : !llvm.ptr
                llvm.call @ra_init(%ra, %ramax) : (!llvm.ptr, i64) -> ()
              }
              layout.store %ramax, %dev, @blk_dev::@ra_cap : i64, !llvm.ptr
              %wd = layout.addr %dev, @blk_dev::@watchdog : !llvm.ptr
              llvm.call @wait_init(%wd) : (!llvm.ptr) -> ()
              %d = llvm.call @virtio_driver_ok(%vdev) : (!llvm.ptr) -> i64
              %dok = arith.cmpi eq, %d, %c0 : i64
              %r6 = scf.if %dok -> (i64) {
                func.call @read_serial(%dev) : (!llvm.ptr) -> ()
                %zr = func.call @zones_init(%dev) : (!llvm.ptr) -> i64
                %zok = arith.cmpi eq, %zr, %c0 : i64
                // Numbered in PCI order: boot probes of several disks run
                // at once and publish in turn (io/device.mlir).
                %pub = scf.if %zok -> (i64) {
                  llvm.call @device_turn(%pci) : (!llvm.ptr) -> ()
                  %nd = llvm.load %gn atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
                  %room = arith.cmpi ult, %nd, %c8 : i64
                  %pr = scf.if %room -> (i64) {
                    %gd = llvm.mlir.addressof @blk_devs : !llvm.ptr
                    %slot = llvm.getelementptr %gd[0, %nd] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
                    llvm.store %dev, %slot : !llvm.ptr, !llvm.ptr
                    %n1d = arith.addi %nd, %c1 : i64
                    llvm.store %n1d, %gn atomic release {alignment = 8 : i64} : i64, !llvm.ptr
                    %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
                    llvm.call @puts(%m) : (!llvm.ptr) -> ()
                    %ser = layout.addr %dev, @blk_dev::@serial : !llvm.ptr
                    llvm.call @puts(%ser) : (!llvm.ptr) -> ()
                    %sp = arith.constant 32 : i8
                    llvm.call @putc(%sp) : (i8) -> ()
                    %cap = func.call @blk_capacity(%dev) : (!llvm.ptr) -> i64
                    llvm.call @putu64(%cap) : (i64) -> ()
                    %m2 = llvm.mlir.addressof @msg_sectors : !llvm.ptr
                    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
                    llvm.call @putu64(%made) : (i64) -> ()
                    llvm.call @putc(%nl) : (i8) -> ()
                    scf.yield %c0 : i64
                  } else {
                    scf.yield %ebusy : i64
                  }
                  scf.yield %pr : i64
                } else {
                  scf.yield %zr : i64
                }
                scf.yield %pub : i64
              } else {
                scf.yield %d : i64
              }
              scf.yield %r6 : i64
            }
            scf.yield %r5 : i64
          } else {
            scf.yield %enomem : i64
          }
          scf.yield %r4 : i64
        }
        %vfail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %vfail {
          llvm.call @virtio_close(%vdev) : (!llvm.ptr) -> ()
          func.call @blk_release(%dev, %arr, %nq) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %bad = arith.cmpi ne, %rr, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @msg_fail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }
}
