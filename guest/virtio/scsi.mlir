// virtio-scsi driver (virtio 1.2 §5.6): control queue 0 (task management
// and asynchronous notification), event queue 1 (asynchronous events),
// request queues 2 .. 1 + n (SCSI commands).  Negotiated when offered:
// VIRTIO_SCSI_F_INOUT (0, bidirectional chains) and VIRTIO_SCSI_F_HOTPLUG
// (1, the device reports transport resets for hot-plugged/unplugged LUNs).
//
// Queue model (§5.6.2, io/vqset.mlir): n = min(num_queues
// (@virtio_scsi_config), CPUs) request queues, created before DRIVER_OK; a
// command goes to the submitting CPU's queue (cpu mod n, Linux blk-mq's
// map), whose MSI-X vector follows the first CPU submitting on it.  Picking
// the queue is O(1); a command costs one vq_submit and one completion
// callback.  The device may complete commands of different queues in any
// order (§5.6.6: queues are independent), which synchronous callers never
// observe.
//
// After DRIVER_OK the probe turns write-back caching on for LUN 0 of
// target 0: MODE SENSE(10) of the caching mode page (08h, SBC-4 7.5.5),
// and MODE SELECT(10) with WCE set when it is clear (CDBs from
// lib/parse/mode{sense,select}10.mlir); it prints "scsi: write cache on"
// or the error.
//
// Records (requests, responses, events, CDBs, parameter data, sense, the
// configuration) are in layout/scsi.mlir.
//
// Commands (§5.6.6.1): the 51-byte virtio_scsi_cmd_req @scsi_cmd_req
// (cdb_size 32), data-out, the 108-byte virtio_scsi_cmd_resp
// @scsi_cmd_resp, data-in, submitted with the caller's @vq_waiter as the
// token; the request queues' callback completes it.  Eight @scsi_event
// buffers stay posted on the event queue; each event is counted and the
// buffer reposted, also when a device reset handed it back (-ETIMEDOUT),
// so events keep arriving after error handling reset the device.
//
// Sense (SPC-5 §4.4): CHECK CONDITION carries fixed-format (70h/71h,
// §4.4.3) or descriptor-format (72h/73h, §4.4.2) sense data, reduced by
// scsi_sense_parse to key/ASC/ASCQ.  Policy (scsi_sense_action, after
// Linux scsi_check_sense): UNIT ATTENTION (key 6: power-on, reset,
// parameters changed, SPC-5 §5.14) and ABORTED COMMAND (Bh) retry at
// once; NOT READY "becoming ready" (2, 04h/01h) and the statuses BUSY /
// TASK SET FULL retry after 100 ms; at most SCSI_RETRIES (5) attempts.
// Failures: NO SENSE / RECOVERED ERROR succeed, NOT READY "medium not
// present" (3Ah) -ENOMEDIUM, other NOT READY -EIO, MEDIUM ERROR (3)
// -ENODATA (Linux BLK_STS_MEDIUM), HARDWARE ERROR (4) -EIO, ILLEGAL
// REQUEST (5) -EOPNOTSUPP for an invalid operation code (20h) else
// -EINVAL, DATA PROTECT (7) -EROFS, MISCOMPARE (Eh) -EILSEQ, the rest
// -EIO.  O(1) per sense.
//
// Command timeout and error handling (Linux scsi_eh order: abort, device
// reset, target reset, host reset; SAM-5 §7 task management): a command
// still pending SCSI_CMD_TIMEOUT (2 s) after submission is queried (QUERY
// TASK: FUNCTION SUCCEEDED when the logical unit still holds it), then the
// ladder runs ABORT TASK (tag), LOGICAL UNIT RESET, I_T NEXUS RESET; a
// level succeeds when its TMF answers FUNCTION COMPLETE or FUNCTION
// SUCCEEDED and the command completes within SCSI_EH_WAIT (10 s).  When
// no level succeeds the device is reset (virtio_reset, which collects the
// command).  The command fails with -ETIMEDOUT either way (not retried);
// the driver prints "scsi: command <tag> timed out, recovered by <level>"
// and counts (scsi_eh_stat).  TMFs wait SCSI_TMF_TIMEOUT (10 s): QEMU
// answers ABORT TASK only once the aborted request has finished.
//
// Addresses: `addr` = (target << 16) | lun, encoded in the request's lun
// field (@scsi_lun) as {1, target, 0x40 | lun >> 8, lun & 0xff, 0, 0, 0, 0}
// (§5.6.6.1, flat space addressing).
//
//   scsi_probe(pci) -> 0|err        bind the first SCSI host (device_init);
//                                   -EBUSY for a second one
//   scsi_remove(pci) -> 0|-ENODEV   unbind the bound host pci
//                                   (device_remove): the device is closed
//                                   (commands in flight end with -EIO, the
//                                   event buffers come back), the request
//                                   queue set unpublished (later commands
//                                   get -ENODEV), the commands inside
//                                   scsi_cmd_once waited for (a counter
//                                   taken before the set is loaded), then
//                                   the set and the event buffers freed
//   scsi_present() -> i1
//   scsi_cmd(req, resp, data, len, dir) -> used len|err   one raw command
//                                   with the sense retries above: dir 0 no
//                                   data, 1 data from the device, 2 data to
//                                   the device; -ENODEV without a device,
//                                   -EINVAL bad dir, -EIO when the device
//                                   wrote nothing, -ETIMEDOUT after error
//                                   handling, or the submission error
//   scsi_exec(addr, cdb, cdblen, data, len, dir) -> 0|err   a command on
//                                   addr: -EIO for a response other than
//                                   VIRTIO_SCSI_S_OK, the sense errno for
//                                   CHECK CONDITION (-EIO once retries are
//                                   exhausted or the sense is malformed),
//                                   -EBUSY for BUSY / TASK SET FULL /
//                                   RESERVATION CONFLICT, -EIO for other
//                                   statuses
//   scsi_exec_sense(addr, cdb, cdblen, data, len, dir, sense) -> 0|err
//                                   the same; sense (@scsi_sense_info, may
//                                   be null) gets the parsed sense of a
//                                   CHECK CONDITION, key 0 otherwise
//   scsi_sense_parse(buf, len, out) -> 0|-EINVAL   fixed or descriptor
//                                   format into @scsi_sense_info; -EINVAL
//                                   for another response code or fewer
//                                   than 14 (fixed) / 4 (descriptor) bytes
//   scsi_sense_action(info) -> 2 retry after a delay | 1 retry | 0 | errno
//   Block API (blocks of the LUN's logical block size):
//   scsi_capacity(addr, out) -> 0|err   READ CAPACITY (16): out =
//                                   @scsi_capacity_out {blocks, block bytes}
//   scsi_read / scsi_write(addr, lba, buf, nblocks) -> 0|err   READ/WRITE
//                                   (16); -EINVAL beyond 65535 blocks
//   scsi_sync(addr) -> 0|err        SYNCHRONIZE CACHE (10)
//   Task management and notification (control queue, §5.6.6.2):
//   scsi_tmf(addr, subtype, tag) -> TMF response|err   subtypes ABORT
//                                   TASK 0, ABORT TASK SET 1, CLEAR ACA 2,
//                                   CLEAR TASK SET 3, I_T NEXUS RESET 4,
//                                   LOGICAL UNIT RESET 5, QUERY TASK 6,
//                                   QUERY TASK SET 7; responses FUNCTION
//                                   COMPLETE 0, BAD_TARGET 3, FUNCTION
//                                   SUCCEEDED 10, FUNCTION REJECTED 11,
//                                   INCORRECT LUN 12, ...; -EINVAL for a
//                                   subtype above 7
//   scsi_an(addr, type, events, actual) -> response|err   AN_QUERY 1 /
//                                   AN_SUBSCRIBE 2 of the event mask
//                                   (§5.6.6.2.2: OPERATIONAL_CHANGE 2,
//                                   POWER_MGMT 4, EXTERNAL_REQUEST 8,
//                                   MEDIA_CHANGE 16, MULTI_HOST 32,
//                                   DEVICE_BUSY 64); *actual = event_actual
//   scsi_eh(addr, tag) -> level     the TMF ladder alone for task tag: 1
//                                   ABORT TASK, 2 LOGICAL UNIT RESET, 3 I_T
//                                   NEXUS RESET performed, 4 none (O(1)
//                                   TMFs)
//   scsi_eh_stat(k) -> count|-EINVAL   0 commands timed out, 1 QUERY TASK
//                                   found them, 2..4 recovered by ladder
//                                   level 1..3, 5 device resets
//   scsi_events() -> events received on the event queue
//   scsi_events_posted() -> event buffers the device holds (8 while bound)
//   scsi_reset() -> 0|-ENODEV|-EIO   reset the device (virtio_reset, the
//                                   error handling's last level; commands
//                                   in flight end with -ETIMEDOUT)
//   scsi_queues() -> request queue set (io/vqset.mlir) | null without a
//                                   device
//   CDB builders (into a zeroed 16-byte CDB): scsi_cdb_rw16(cdb, write,
//   lba, n), scsi_cdb_read_capacity16(cdb, alloc), scsi_cdb_sync10(cdb),
//   scsi_cdb_tur(cdb);  scsi_cap16_parse(buf, len, out) -> 0|-EINVAL
module {
  llvm.mlir.global internal @scsi_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scsi_ctlq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scsi_evq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // Request queue set (io/vqset.mlir), published after DRIVER_OK.
  llvm.mlir.global internal @scsi_reqs() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scsi_evbufs() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @scsi_nevents(0 : i64) {alignment = 8 : i64} : i64
  // Event buffers posted and not yet returned by the device.
  llvm.mlir.global internal @scsi_evposted(0 : i64) {alignment = 8 : i64} : i64
  // Commands inside scsi_cmd_once (scsi_remove waits for none).
  llvm.mlir.global internal @scsi_users(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @scsi_tag(0 : i64) {alignment = 8 : i64} : i64
  // scsi_eh_stat counters.
  llvm.mlir.global internal @scsi_eh_stats() {alignment = 8 : i64} : !llvm.array<6 x i64> {
    %0 = llvm.mlir.zero : !llvm.array<6 x i64>
    llvm.return %0 : !llvm.array<6 x i64>
  }
  llvm.mlir.global internal constant @scsi_eh_msg("scsi: command \00")
  llvm.mlir.global internal constant @scsi_eh_by(" timed out, recovered by \00")
  llvm.mlir.global internal constant @scsi_eh_l1("ABORT TASK\0A\00")
  llvm.mlir.global internal constant @scsi_eh_l2("LOGICAL UNIT RESET\0A\00")
  llvm.mlir.global internal constant @scsi_eh_l3("I_T NEXUS RESET\0A\00")
  llvm.mlir.global internal constant @scsi_eh_l4("device reset\0A\00")
  llvm.mlir.global internal constant @scsi_msg("scsi: virtio-scsi ready\0A\00")
  llvm.mlir.global internal constant @scsi_wce("scsi: write cache on\0A\00")
  llvm.mlir.global internal constant @scsi_wce_bad("scsi: caching mode page failed, error -\00")
  llvm.mlir.global internal constant @scsi_bad("scsi: virtio-scsi setup failed\0A\00")
  llvm.mlir.global internal constant @scsi_gone("scsi: virtio-scsi removed\0A\00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @mode_sense10_cdb(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @mode_select10_cdb(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_reset(!llvm.ptr) -> i64
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_kick(!llvm.ptr)
  func.func private @vq_waiter_init(!llvm.ptr)
  func.func private @vq_waiter_complete(!llvm.ptr, i64)
  func.func private @vq_wait_unstolen(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @vq_waiter_result(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  func.func private @vqset_new(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vqset_pick(!llvm.ptr) -> !llvm.ptr
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @be32_ld(!llvm.ptr) -> i64
  func.func private @be64_ld(!llvm.ptr) -> i64
  func.func private @be32_st(!llvm.ptr, i64)
  func.func private @be64_st(!llvm.ptr, i64)

  func.func private @load_q(%g: !llvm.ptr) -> !llvm.ptr {
    %q = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %q : !llvm.ptr
  }

  //===-- CDB builders --------------------------------------------------===//

  // READ (16) 0x88 / WRITE (16) 0x8A: @scsi_cdb16 with LBA and length.
  func.func @scsi_cdb_rw16(%cdb: !llvm.ptr, %write: i1, %lba: i64, %n: i64) {
    %rd = arith.constant -120 : i8
    %wr = arith.constant -118 : i8
    %op = arith.select %write, %wr, %rd : i8
    layout.store %op, %cdb, @scsi_cdb16::@op : i8, !llvm.ptr
    %lp = layout.addr %cdb, @scsi_cdb16::@lba : !llvm.ptr
    func.call @be64_st(%lp, %lba) : (!llvm.ptr, i64) -> ()
    %np = layout.addr %cdb, @scsi_cdb16::@len : !llvm.ptr
    func.call @be32_st(%np, %n) : (!llvm.ptr, i64) -> ()
    return
  }
  // SERVICE ACTION IN (16) 0x9E / READ CAPACITY (16) 0x10: @scsi_cdb16
  // with the allocation length in @len.
  func.func @scsi_cdb_read_capacity16(%cdb: !llvm.ptr, %alloc: i64) {
    %op = arith.constant -98 : i8
    %sa = arith.constant 16 : i8
    layout.store %op, %cdb, @scsi_cdb16::@op : i8, !llvm.ptr
    layout.store %sa, %cdb, @scsi_cdb16::@action : i8, !llvm.ptr
    %np = layout.addr %cdb, @scsi_cdb16::@len : !llvm.ptr
    func.call @be32_st(%np, %alloc) : (!llvm.ptr, i64) -> ()
    return
  }
  // SYNCHRONIZE CACHE (10) 0x35 over the whole medium (LBA 0, length 0).
  func.func @scsi_cdb_sync10(%cdb: !llvm.ptr) {
    %op = arith.constant 53 : i8
    layout.store %op, %cdb, @scsi_cdb16::@op : i8, !llvm.ptr
    return
  }
  // TEST UNIT READY 0x00.
  func.func @scsi_cdb_tur(%cdb: !llvm.ptr) {
    %op = arith.constant 0 : i8
    layout.store %op, %cdb, @scsi_cdb16::@op : i8, !llvm.ptr
    return
  }
  // READ CAPACITY (16) parameter data (SBC-4 5.20.2, @scsi_cap16): needs
  // the bytes through @block_len.
  func.func @scsi_cap16_parse(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = layout.offset @scsi_cap16::@prot
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi uge, %len, %c12 : i64
    %r = scf.if %ok -> (i64) {
      %lp = layout.addr %buf, @scsi_cap16::@last_lba : !llvm.ptr
      %last = func.call @be64_ld(%lp) : (!llvm.ptr) -> i64
      %bp = layout.addr %buf, @scsi_cap16::@block_len : !llvm.ptr
      %bl = func.call @be32_ld(%bp) : (!llvm.ptr) -> i64
      %n = arith.addi %last, %c1 : i64
      layout.store %n, %out, @scsi_capacity_out::@blocks : i64, !llvm.ptr
      layout.store %bl, %out, @scsi_capacity_out::@block_bytes : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- probe and events ----------------------------------------------===//

  // Posts event buffer b (@scsi_event, device-writable; token = buffer),
  // counted in @scsi_evposted when the queue takes it.
  func.func private @ev_post_buf(%q: !llvm.ptr, %b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = layout.size @scsi_event
    %r = func.call @vq_post_in(%q, %b, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %g = llvm.mlir.addressof @scsi_evposted : !llvm.ptr
      %o = llvm.atomicrmw add %g, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    }
    return %r : i64
  }

  // Posts event buffer i of @scsi_evbufs.
  func.func private @ev_post(%q: !llvm.ptr, %i: i64) -> i64 {
    %c16 = layout.size @scsi_event
    %gb = llvm.mlir.addressof @scsi_evbufs : !llvm.ptr
    %bufs = llvm.load %gb : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %i, %c16 : i64
    %b = llvm.getelementptr %bufs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = func.call @ev_post_buf(%q, %b) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // Event queue callback: counts a delivered event and reposts the buffer
  // whatever the outcome (a reset's -ETIMEDOUT hands it back to a device
  // that holds no event buffer any more; on a closed device, -EIO, the
  // post fails and nothing holds the buffer).
  func.func private @scsi_event(%ctx: !llvm.ptr, %token: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gp = llvm.mlir.addressof @scsi_evposted : !llvm.ptr
    %p = llvm.atomicrmw sub %gp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %got = arith.cmpi sgt, %len, %c0 : i64
    scf.if %got {
      %g = llvm.mlir.addressof @scsi_nevents : !llvm.ptr
      %o = llvm.atomicrmw add %g, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    }
    %gq = llvm.mlir.addressof @scsi_evq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %live = llvm.icmp "ne" %q, %null : !llvm.ptr
    scf.if %live {
      %b = llvm.inttoptr %token : i64 to !llvm.ptr
      %rc = func.call @ev_post_buf(%q, %b) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    return
  }

  func.func @scsi_events_posted() -> i64 {
    %g = llvm.mlir.addressof @scsi_evposted : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @scsi_reset() -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gu = llvm.mlir.addressof @scsi_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gs = llvm.mlir.addressof @scsi_reqs : !llvm.ptr
    %set = llvm.load %gs atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %set, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %gd = llvm.mlir.addressof @scsi_dev : !llvm.ptr
      %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %x = llvm.call @virtio_reset(%dev) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Request queue callback: token = the submitter's @vq_waiter, len = the
  // used length or the errno of a request a device reset collected.
  func.func private @scsi_done(%ctx: !llvm.ptr, %token: i64, %len: i64) {
    %w = llvm.inttoptr %token : i64 to !llvm.ptr
    func.call @vq_waiter_complete(%w, %len) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @scsi_events() -> i64 {
    %g = llvm.mlir.addressof @scsi_nevents : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @scsi_queues() -> !llvm.ptr {
    %g = llvm.mlir.addressof @scsi_reqs : !llvm.ptr
    %s = func.call @load_q(%g) : (!llvm.ptr) -> !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func @scsi_present() -> i1 {
    %s = func.call @scsi_queues() : () -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %r = llvm.icmp "ne" %s, %null : !llvm.ptr
    return %r : i1
  }

  func.func @scsi_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %evsz = layout.size @scsi_event
    %c128 = arith.muli %evsz, %c8 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @scsi_reqs : !llvm.ptr
    %old = func.call @load_q(%gq) : (!llvm.ptr) -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      // VIRTIO_SCSI_F_INOUT (0) | VIRTIO_SCSI_F_HOTPLUG (1).
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %o = llvm.call @virtio_open(%pci, %c3, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %evp = work.fn_addr @scsi_event
        %ctl = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %evt = llvm.call @vq_create(%dev, %c1, %c0, %evp, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %onq = layout.offset @virtio_scsi_config::@num_queues
        %nq = llvm.call @virtio_cfg_read32(%dev, %onq) : (!llvm.ptr, i64) -> i64
        %donep = work.fn_addr @scsi_done
        %set = func.call @vqset_new(%dev, %c2, %nq, %donep, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %bufs = llvm.call @alloc_zeroed(%c128) : (i64) -> !llvm.ptr
        %ctlok = llvm.icmp "ne" %ctl, %null : !llvm.ptr
        %evtok = llvm.icmp "ne" %evt, %null : !llvm.ptr
        %qok0 = llvm.icmp "ne" %set, %null : !llvm.ptr
        %bok = llvm.icmp "ne" %bufs, %null : !llvm.ptr
        %qok1 = arith.andi %ctlok, %evtok : i1
        %qok2 = arith.andi %qok1, %qok0 : i1
        %qok = arith.andi %qok2, %bok : i1
        %r3 = scf.if %qok -> (i64) {
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          scf.if %dok {
            %gb = llvm.mlir.addressof @scsi_evbufs : !llvm.ptr
            llvm.store %bufs, %gb : !llvm.ptr, !llvm.ptr
            %ge = llvm.mlir.addressof @scsi_evq : !llvm.ptr
            llvm.store %evt, %ge atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            // Event buffers may be posted after DRIVER_OK (§5.6.6.3).
            scf.for %i = %c0 to %c8 step %c1 : i64 {
              %e = func.call @ev_post(%evt, %i) : (!llvm.ptr, i64) -> i64
            }
            %gd = llvm.mlir.addressof @scsi_dev : !llvm.ptr
            llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %gc = llvm.mlir.addressof @scsi_ctlq : !llvm.ptr
            llvm.store %ctl, %gc : !llvm.ptr, !llvm.ptr
            llvm.store %set, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          }
          scf.yield %d : i64
        } else {
          scf.yield %enomem : i64
        }
        %closefail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %closefail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
          scf.if %qok0 {
            llvm.call @free(%set) : (!llvm.ptr) -> ()
          }
          scf.if %bok {
            llvm.call @free(%bufs) : (!llvm.ptr) -> ()
          }
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %ok = arith.cmpi eq, %rr, %c0 : i64
      scf.if %ok {
        %m = llvm.mlir.addressof @scsi_msg : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        // Write-back caching on LUN 0 of target 0 (SBC-4 7.5.5).
        %w = func.call @scsi_write_cache_on(%c0) : (i64) -> i64
        %wok = arith.cmpi eq, %w, %c0 : i64
        scf.if %wok {
          %m2 = llvm.mlir.addressof @scsi_wce : !llvm.ptr
          llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        } else {
          %m2 = llvm.mlir.addressof @scsi_wce_bad : !llvm.ptr
          llvm.call @puts(%m2) : (!llvm.ptr) -> ()
          %we = arith.subi %c0, %w : i64
          llvm.call @putu64(%we) : (i64) -> ()
          %nl = arith.constant 10 : i8
          llvm.call @putc(%nl) : (i8) -> ()
        }
      } else {
        %m = llvm.mlir.addressof @scsi_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- commands ------------------------------------------------------===//

  func.func private @scsi_cmd_once(%req: !llvm.ptr, %resp: !llvm.ptr, %data: !llvm.ptr, %len: i64, %dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ocdb = layout.offset @scsi_cmd_req::@cdb
    %cdbsz = layout.constant @SCSI_CDB_SIZE
    %c51 = arith.addi %ocdb, %cdbsz : i64
    %c108 = layout.size @scsi_cmd_resp
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Counted inside before the queue set is loaded (scsi_remove frees it
    // once no command is inside).
    %gu = llvm.mlir.addressof @scsi_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gset = llvm.mlir.addressof @scsi_reqs : !llvm.ptr
    %set = llvm.load %gset atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %set, %null : !llvm.ptr
    %baddir = arith.cmpi ugt, %dir, %c2 : i64
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %rr = scf.if %baddir -> (i64) {
        scf.yield %einval : i64
      } else {
        %sg_n = arith.constant 3 : i64
        %sg_esz = layout.size @sg
        %sg_bytes = arith.muli %sg_n, %sg_esz : i64
        %sg = llvm.alloca %sg_bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        func.call @sg_set(%sg, %c0, %req, %c51) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %none = arith.cmpi eq, %dir, %c0 : i64
        %toDev = arith.cmpi eq, %dir, %c2 : i64
        %counts:2 = scf.if %none -> (i64, i64) {
          func.call @sg_set(%sg, %c1, %resp, %c108) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
          scf.yield %c1, %c1 : i64, i64
        } else {
          %co:2 = scf.if %toDev -> (i64, i64) {
            func.call @sg_set(%sg, %c1, %data, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
            func.call @sg_set(%sg, %c2, %resp, %c108) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
            scf.yield %c2, %c1 : i64, i64
          } else {
            func.call @sg_set(%sg, %c1, %resp, %c108) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
            func.call @sg_set(%sg, %c2, %data, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
            scf.yield %c1, %c2 : i64, i64
          }
          scf.yield %co#0, %co#1 : i64, i64
        }
        %q = func.call @vqset_pick(%set) : (!llvm.ptr) -> !llvm.ptr
        %wsz = layout.size @vq_waiter
        %w = llvm.alloca %wsz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        func.call @vq_waiter_init(%w) : (!llvm.ptr) -> ()
        %wi = llvm.ptrtoint %w : !llvm.ptr to i64
        %sub = llvm.call @vq_submit(%q, %sg, %counts#0, %counts#1, %wi) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        %posted = arith.cmpi eq, %sub, %c0 : i64
        %used = scf.if %posted -> (i64) {
          llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
          // SCSI_CMD_TIMEOUT
          %timeout = arith.constant 2000000000 : i64
          %expired = func.call @vq_wait_unstolen(%q, %w, %timeout) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          scf.if %expired {
            func.call @eh_command(%req, %q, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
          }
          // Error handling made the command complete (or a device reset
          // collected it): wait for the callback to be done with w.
          %u = func.call @vq_waiter_result(%w) : (!llvm.ptr) -> i64
          %etimedout = arith.constant -110 : i64
          %u2 = arith.select %expired, %etimedout, %u : i64
          scf.yield %u2 : i64
        } else {
          scf.yield %sub : i64
        }
        %wrote = arith.cmpi ne, %used, %c0 : i64
        %res = arith.select %wrote, %used, %eio : i64
        scf.yield %res : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Retry decision for a finished attempt: 0 done, 1 retry at once, 2
  // retry after 100 ms (scsi_sense_action for CHECK CONDITION; BUSY 08h
  // and TASK SET FULL 28h, SAM-5 §5.3.1, retry after the delay).
  func.func private @cmd_action(%res: i64, %resp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %done = arith.cmpi sge, %res, %c0 : i64
    %st8 = layout.load %resp, @scsi_cmd_resp::@status : !llvm.ptr -> i8
    %rs8 = layout.load %resp, @scsi_cmd_resp::@response : !llvm.ptr -> i8
    %st = arith.extui %st8 : i8 to i64
    %rs = arith.extui %rs8 : i8 to i64
    %okresp = arith.cmpi eq, %rs, %c0 : i64
    %live = arith.andi %done, %okresp : i1
    %cc = arith.cmpi eq, %st, %c2 : i64
    %busy0 = arith.cmpi eq, %st, %c8 : i64
    %busy1 = arith.cmpi eq, %st, %c40 : i64
    %busy = arith.ori %busy0, %busy1 : i1
    %a = scf.if %live -> (i64) {
      %a1 = scf.if %cc -> (i64) {
        %isz = layout.size @scsi_sense_info
        %info = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %n = func.call @resp_sense(%resp, %info) : (!llvm.ptr, !llvm.ptr) -> i64
        %parsed = arith.cmpi eq, %n, %c0 : i64
        %a2 = scf.if %parsed -> (i64) {
          %v = func.call @scsi_sense_action(%info) : (!llvm.ptr) -> i64
          %pos = arith.cmpi sgt, %v, %c0 : i64
          %v2 = arith.select %pos, %v, %c0 : i64
          scf.yield %v2 : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %a2 : i64
      } else {
        %a3 = arith.select %busy, %c2, %c0 : i64
        scf.yield %a3 : i64
      }
      scf.yield %a1 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %a : i64
  }

  func.func @scsi_cmd(%req: !llvm.ptr, %resp: !llvm.ptr, %data: !llvm.ptr, %len: i64, %dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    // SCSI_RETRIES attempts in all.
    %last = arith.constant 4 : i64
    %r:2 = scf.while (%try = %c0) : (i64) -> (i64, i64) {
      %res = func.call @scsi_cmd_once(%req, %resp, %data, %len, %dir) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %act = func.call @cmd_action(%res, %resp) : (i64, !llvm.ptr) -> i64
      %want = arith.cmpi ne, %act, %c0 : i64
      %more = arith.cmpi ult, %try, %last : i64
      %again = arith.andi %want, %more : i1
      %slow = arith.cmpi eq, %act, %c2 : i64
      %nap = arith.andi %again, %slow : i1
      scf.if %nap {
        %ms100 = arith.constant 100000000 : i64
        %s = llvm.call @sleep_ns(%ms100) : (i64) -> i1
      }
      scf.condition(%again) %try, %res : i64, i64
    } do {
    ^bb0(%try: i64, %res: i64):
      %n = arith.addi %try, %c1 : i64
      scf.yield %n : i64
    }
    return %r#1 : i64
  }

  //===-- sense ---------------------------------------------------------===//

  // Byte i of p, zero-extended.
  func.func private @byte(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  func.func @scsi_sense_parse(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c15 = arith.constant 15 : i64
    %c127 = arith.constant 127 : i64
    %x70 = arith.constant 112 : i64
    %x72 = arith.constant 114 : i64
    %einval = arith.constant -22 : i64
    %has = arith.cmpi uge, %len, %c1 : i64
    %r = scf.if %has -> (i64) {
      %b0 = func.call @byte(%buf, %c0) : (!llvm.ptr, i64) -> i64
      %rc = arith.andi %b0, %c127 : i64
      %cur = arith.andi %rc, %c1 : i64
      %base = arith.subi %rc, %cur : i64
      %fixed = arith.cmpi eq, %base, %x70 : i64
      %desc = arith.cmpi eq, %base, %x72 : i64
      %fk = layout.offset @scsi_sense::@key
      %fa = layout.offset @scsi_sense::@asc
      %fq = layout.offset @scsi_sense::@ascq
      %dk = layout.offset @scsi_sense_desc::@key
      %da = layout.offset @scsi_sense_desc::@asc
      %dq = layout.offset @scsi_sense_desc::@ascq
      %ko = arith.select %fixed, %fk, %dk : i64
      %ao = arith.select %fixed, %fa, %da : i64
      %qo = arith.select %fixed, %fq, %dq : i64
      %need = arith.addi %qo, %c1 : i64
      %known = arith.ori %fixed, %desc : i1
      %enough = arith.cmpi uge, %len, %need : i64
      %ok = arith.andi %known, %enough : i1
      %rr = scf.if %ok -> (i64) {
        %kb = func.call @byte(%buf, %ko) : (!llvm.ptr, i64) -> i64
        %key = arith.andi %kb, %c15 : i64
        %asc = func.call @byte(%buf, %ao) : (!llvm.ptr, i64) -> i64
        %ascq = func.call @byte(%buf, %qo) : (!llvm.ptr, i64) -> i64
        %dbit = arith.select %desc, %c2, %c0 : i64
        %flags = arith.ori %cur, %dbit : i64
        layout.store %key, %out, @scsi_sense_info::@key : i64, !llvm.ptr
        layout.store %asc, %out, @scsi_sense_info::@asc : i64, !llvm.ptr
        layout.store %ascq, %out, @scsi_sense_info::@ascq : i64, !llvm.ptr
        layout.store %flags, %out, @scsi_sense_info::@flags : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // The sense of a response (sense_len bytes, at most the 96 of @sense).
  func.func private @resp_sense(%resp: !llvm.ptr, %info: !llvm.ptr) -> i64 {
    %max = arith.constant 96 : i64
    %n32 = layout.load %resp, @scsi_cmd_resp::@sense_len : !llvm.ptr -> i32
    %n0 = arith.extui %n32 : i32 to i64
    %n = arith.minui %n0, %max : i64
    %sp = layout.addr %resp, @scsi_cmd_resp::@sense : !llvm.ptr
    %r = func.call @scsi_sense_parse(%sp, %n, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @scsi_sense_action(%info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %x20 = arith.constant 32 : i64
    %x3a = arith.constant 58 : i64
    %eio = arith.constant -5 : i64
    %key = layout.load %info, @scsi_sense_info::@key : !llvm.ptr -> i64
    %asc = layout.load %info, @scsi_sense_info::@asc : !llvm.ptr -> i64
    %ascq = layout.load %info, @scsi_sense_info::@ascq : !llvm.ptr -> i64
    %idx = arith.index_cast %key : i64 to index
    %r = scf.index_switch %idx -> i64
    case 0 {
      scf.yield %c0 : i64
    }
    case 1 {
      scf.yield %c0 : i64
    }
    case 2 {
      // NOT READY: 04h/01h logical unit is in process of becoming ready.
      %a4 = arith.cmpi eq, %asc, %c4 : i64
      %q1 = arith.cmpi eq, %ascq, %c1 : i64
      %becoming = arith.andi %a4, %q1 : i1
      %nomedium = arith.cmpi eq, %asc, %x3a : i64
      %enomedium = arith.constant -123 : i64
      %e = arith.select %nomedium, %enomedium, %eio : i64
      %v = arith.select %becoming, %c2, %e : i64
      scf.yield %v : i64
    }
    case 3 {
      %enodata = arith.constant -61 : i64
      scf.yield %enodata : i64
    }
    case 5 {
      %badop = arith.cmpi eq, %asc, %x20 : i64
      %eopnotsupp = arith.constant -95 : i64
      %einval = arith.constant -22 : i64
      %v = arith.select %badop, %eopnotsupp, %einval : i64
      scf.yield %v : i64
    }
    case 6 {
      scf.yield %c1 : i64
    }
    case 7 {
      %erofs = arith.constant -30 : i64
      scf.yield %erofs : i64
    }
    case 11 {
      scf.yield %c1 : i64
    }
    case 14 {
      %eilseq = arith.constant -84 : i64
      scf.yield %eilseq : i64
    }
    default {
      scf.yield %eio : i64
    }
    return %r : i64
  }

  // @scsi_lun field for addr = (target << 16) | lun.
  func.func private @put_lun(%p: !llvm.ptr, %addr: i64) {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %c63 = arith.constant 63 : i64
    %target0 = arith.shrui %addr, %c16 : i64
    %target = arith.andi %target0, %c255 : i64
    %lun = arith.andi %addr, %c255 : i64
    %hi0 = arith.shrui %addr, %c8 : i64
    %hi1 = arith.andi %hi0, %c63 : i64
    %hi = arith.ori %hi1, %c64 : i64
    %one = arith.constant 1 : i8
    %t8 = arith.trunci %target : i64 to i8
    %h8 = arith.trunci %hi : i64 to i8
    %l8 = arith.trunci %lun : i64 to i8
    layout.store %one, %p, @scsi_lun::@method : i8, !llvm.ptr
    layout.store %t8, %p, @scsi_lun::@target : i8, !llvm.ptr
    layout.store %h8, %p, @scsi_lun::@lun_hi : i8, !llvm.ptr
    layout.store %l8, %p, @scsi_lun::@lun_lo : i8, !llvm.ptr
    return
  }

  func.func private @next_tag() -> i64 {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @scsi_tag : !llvm.ptr
    %o = llvm.atomicrmw add %g, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %t = arith.addi %o, %c1 : i64
    return %t : i64
  }

  func.func @scsi_exec(%addr: i64, %cdb: !llvm.ptr, %cdblen: i64, %data: !llvm.ptr, %len: i64, %dir: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @scsi_exec_sense(%addr, %cdb, %cdblen, %data, %len, %dir, %null) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // The outcome of a finished command (response, status, sense) -> 0|err;
  // the parsed sense goes to info.
  func.func private @cmd_errno(%resp: !llvm.ptr, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c40 = arith.constant 40 : i64
    %eio = arith.constant -5 : i64
    %ebusy = arith.constant -16 : i64
    %st8 = layout.load %resp, @scsi_cmd_resp::@status : !llvm.ptr -> i8
    %rs8 = layout.load %resp, @scsi_cmd_resp::@response : !llvm.ptr -> i8
    %st = arith.extui %st8 : i8 to i64
    %rs = arith.extui %rs8 : i8 to i64
    %okresp = arith.cmpi eq, %rs, %c0 : i64
    %good = arith.cmpi eq, %st, %c0 : i64
    %cc = arith.cmpi eq, %st, %c2 : i64
    %b0 = arith.cmpi eq, %st, %c8 : i64
    %b1 = arith.cmpi eq, %st, %c24 : i64
    %b2 = arith.cmpi eq, %st, %c40 : i64
    %b01 = arith.ori %b0, %b1 : i1
    %busy = arith.ori %b01, %b2 : i1
    %r = scf.if %okresp -> (i64) {
      %r1 = scf.if %cc -> (i64) {
        %p = func.call @resp_sense(%resp, %info) : (!llvm.ptr, !llvm.ptr) -> i64
        %parsed = arith.cmpi eq, %p, %c0 : i64
        %r2 = scf.if %parsed -> (i64) {
          %a = func.call @scsi_sense_action(%info) : (!llvm.ptr) -> i64
          // Positive: retries exhausted.
          %pos = arith.cmpi sgt, %a, %c0 : i64
          %v = arith.select %pos, %eio, %a : i64
          scf.yield %v : i64
        } else {
          scf.yield %eio : i64
        }
        scf.yield %r2 : i64
      } else {
        %e = arith.select %busy, %ebusy, %eio : i64
        %v = arith.select %good, %c0, %e : i64
        scf.yield %v : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %eio : i64
    }
    return %r : i64
  }

  func.func @scsi_exec_sense(%addr: i64, %cdb: !llvm.ptr, %cdblen: i64, %data: !llvm.ptr, %len: i64, %dir: i64, %sense: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = layout.constant @SCSI_CDB_SIZE
    %c64 = layout.size @scsi_cmd_req
    %c128 = layout.size @scsi_cmd_resp
    %isz = layout.size @scsi_sense_info
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %local = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %given = llvm.icmp "ne" %sense, %null : !llvm.ptr
    %info = llvm.select %given, %sense, %local : i1, !llvm.ptr
    %z8 = arith.constant 0 : i8
    %zi = llvm.call @memset(%info, %z8, %isz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %long = arith.cmpi ugt, %cdblen, %c32 : i64
    %r = scf.if %long -> (i64) {
      scf.yield %einval : i64
    } else {
      %req = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
      %resp = llvm.call @alloc_zeroed(%c128) : (i64) -> !llvm.ptr
      %n1 = llvm.icmp "eq" %req, %null : !llvm.ptr
      %n2 = llvm.icmp "eq" %resp, %null : !llvm.ptr
      %nomem = arith.ori %n1, %n2 : i1
      %rr = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        %lunp = layout.addr %req, @scsi_cmd_req::@lun : !llvm.ptr
        func.call @put_lun(%lunp, %addr) : (!llvm.ptr, i64) -> ()
        %tag = func.call @next_tag() : () -> i64
        layout.store %tag, %req, @scsi_cmd_req::@id : i64, !llvm.ptr
        %cp = layout.addr %req, @scsi_cmd_req::@cdb : !llvm.ptr
        %x = llvm.call @memcpy(%cp, %cdb, %cdblen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %u = func.call @scsi_cmd(%req, %resp, %data, %len, %dir) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %failed = arith.cmpi slt, %u, %c0 : i64
        %res = scf.if %failed -> (i64) {
          scf.yield %u : i64
        } else {
          %e = func.call @cmd_errno(%resp, %info) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %e : i64
        }
        scf.yield %res : i64
      }
      scf.if %n1 {
      } else {
        llvm.call @free(%req) : (!llvm.ptr) -> ()
      }
      scf.if %n2 {
      } else {
        llvm.call @free(%resp) : (!llvm.ptr) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- block API -----------------------------------------------------===//

  func.func @scsi_capacity(%addr: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = layout.size @scsi_cdb16
    %c32 = layout.size @scsi_cap16
    %cdb = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z8 = arith.constant 0 : i8
    %a = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    func.call @scsi_cdb_read_capacity16(%cdb, %c32) : (!llvm.ptr, i64) -> ()
    %buf = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
    %rc = func.call @scsi_exec(%addr, %cdb, %c16, %buf, %c32, %c1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %p = func.call @scsi_cap16_parse(%buf, %c32, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %rc : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // READ/WRITE (16) of n blocks; the buffer holds n * block size bytes.
  func.func private @scsi_rw(%addr: i64, %write: i1, %lba: i64, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = layout.size @scsi_cdb16
    %max = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %zero = arith.cmpi eq, %n, %c0 : i64
    %big = arith.cmpi ugt, %n, %max : i64
    %bad = arith.ori %zero, %big : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %capsz = layout.size @scsi_capacity_out
      %cap = llvm.alloca %capsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %rc = func.call @scsi_capacity(%addr, %cap) : (i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %rc, %c0 : i64
      %rr = scf.if %ok -> (i64) {
        %blocks = layout.load %cap, @scsi_capacity_out::@blocks : !llvm.ptr -> i64
        %bs = layout.load %cap, @scsi_capacity_out::@block_bytes : !llvm.ptr -> i64
        %end = arith.addi %lba, %n : i64
        %past = arith.cmpi ugt, %end, %blocks : i64
        %res = scf.if %past -> (i64) {
          scf.yield %einval : i64
        } else {
          %cdb = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %z8 = arith.constant 0 : i8
          %a = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          func.call @scsi_cdb_rw16(%cdb, %write, %lba, %n) : (!llvm.ptr, i1, i64, i64) -> ()
          %len = arith.muli %n, %bs : i64
          %dir = arith.select %write, %c2, %c1 : i64
          %e = func.call @scsi_exec(%addr, %cdb, %c16, %buf, %len, %dir) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          scf.yield %e : i64
        }
        scf.yield %res : i64
      } else {
        scf.yield %rc : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @scsi_read(%addr: i64, %lba: i64, %buf: !llvm.ptr, %n: i64) -> i64 {
    %false = arith.constant false
    %r = func.call @scsi_rw(%addr, %false, %lba, %buf, %n) : (i64, i1, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func @scsi_write(%addr: i64, %lba: i64, %buf: !llvm.ptr, %n: i64) -> i64 {
    %true = arith.constant true
    %r = func.call @scsi_rw(%addr, %true, %lba, %buf, %n) : (i64, i1, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @scsi_sync(%addr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c16 = layout.size @scsi_cdb16
    %null = llvm.mlir.zero : !llvm.ptr
    %cdb = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z8 = arith.constant 0 : i8
    %a = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    func.call @scsi_cdb_sync10(%cdb) : (!llvm.ptr) -> ()
    %r = func.call @scsi_exec(%addr, %cdb, %c10, %null, %c0, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  //===-- task management -----------------------------------------------===//

  // @scsi_tmf_req (type 0 VIRTIO_SCSI_T_TMF) out, {response u8} in;
  // SCSI_TMF_TIMEOUT (10 s), past which vq_request resets the device.
  func.func @scsi_tmf(%addr: i64, %subtype: i64, %tag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c24 = layout.size @scsi_tmf_req
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gc = llvm.mlir.addressof @scsi_ctlq : !llvm.ptr
    %q = llvm.load %gc : !llvm.ptr -> !llvm.ptr
    %rq = func.call @scsi_queues() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %rq, %null : !llvm.ptr
    %bad = arith.cmpi ugt, %subtype, %c7 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %r1 = scf.if %bad -> (i64) {
        scf.yield %einval : i64
      } else {
        %req = llvm.alloca %c24 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %resp = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
        %z8 = arith.constant 0 : i8
        %zr = llvm.call @memset(%req, %z8, %c24) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %st = arith.trunci %subtype : i64 to i32
        layout.store %st, %req, @scsi_tmf_req::@subtype : i32, !llvm.ptr
        %lp = layout.addr %req, @scsi_tmf_req::@lun : !llvm.ptr
        func.call @put_lun(%lp, %addr) : (!llvm.ptr, i64) -> ()
        layout.store %tag, %req, @scsi_tmf_req::@id : i64, !llvm.ptr
        %ff = arith.constant -1 : i8
        llvm.store %ff, %resp : i8, !llvm.ptr
        %timeout = arith.constant 10000000000 : i64
        %u = func.call @vq_request(%q, %req, %c24, %resp, %c1, %c1, %timeout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
        %b = llvm.load %resp : !llvm.ptr -> i8
        %bv = arith.extui %b : i8 to i64
        %failed = arith.cmpi slt, %u, %c0 : i64
        %res = arith.select %failed, %u, %bv : i64
        scf.yield %res : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // @scsi_an_req out, @scsi_an_resp in (5 bytes written).
  func.func @scsi_an(%addr: i64, %type: i64, %events: i64, %actual: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c16 = layout.size @scsi_an_req
    %c8 = layout.size @scsi_an_resp
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gc = llvm.mlir.addressof @scsi_ctlq : !llvm.ptr
    %q = llvm.load %gc : !llvm.ptr -> !llvm.ptr
    %rq = func.call @scsi_queues() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %rq, %null : !llvm.ptr
    %t1 = arith.cmpi eq, %type, %c1 : i64
    %t2 = arith.cmpi eq, %type, %c2 : i64
    %tok = arith.ori %t1, %t2 : i1
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %r1 = scf.if %tok -> (i64) {
        %req = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %resp = llvm.alloca %c8 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %z8 = arith.constant 0 : i8
        %zr = llvm.call @memset(%req, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %zs = llvm.call @memset(%resp, %z8, %c8) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %ty = arith.trunci %type : i64 to i32
        layout.store %ty, %req, @scsi_an_req::@type : i32, !llvm.ptr
        %lp = layout.addr %req, @scsi_an_req::@lun : !llvm.ptr
        func.call @put_lun(%lp, %addr) : (!llvm.ptr, i64) -> ()
        %ev = arith.trunci %events : i64 to i32
        layout.store %ev, %req, @scsi_an_req::@event_requested : i32, !llvm.ptr
        %ff = arith.constant -1 : i8
        layout.store %ff, %resp, @scsi_an_resp::@response : i8, !llvm.ptr
        %timeout = arith.constant 10000000000 : i64
        %u = func.call @vq_request(%q, %req, %c16, %resp, %c8, %c5, %timeout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
        %failed = arith.cmpi slt, %u, %c0 : i64
        %res = scf.if %failed -> (i64) {
          scf.yield %u : i64
        } else {
          %a32 = layout.load %resp, @scsi_an_resp::@event_actual : !llvm.ptr -> i32
          %a = arith.extui %a32 : i32 to i64
          llvm.store %a, %actual : i64, !llvm.ptr
          %b = layout.load %resp, @scsi_an_resp::@response : !llvm.ptr -> i8
          %bv = arith.extui %b : i8 to i64
          scf.yield %bv : i64
        }
        scf.yield %res : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  //===-- error handling ------------------------------------------------===//

  // FUNCTION COMPLETE (0) or FUNCTION SUCCEEDED (10): the TMF was performed.
  func.func private @tmf_done(%r: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %a = arith.cmpi eq, %r, %c0 : i64
    %b = arith.cmpi eq, %r, %c10 : i64
    %o = arith.ori %a, %b : i1
    return %o : i1
  }

  func.func private @eh_count(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @scsi_eh_stats : !llvm.ptr
    %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw add %p, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  func.func @scsi_eh_stat(%k: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ule, %k, %c5 : i64
    %r = scf.if %ok -> (i64) {
      %g = llvm.mlir.addressof @scsi_eh_stats : !llvm.ptr
      %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // The ladder: level 1 ABORT TASK (tag), 2 LOGICAL UNIT RESET, 3 I_T
  // NEXUS RESET.  A level succeeds when its TMF was performed and, with a
  // pending command (w non-null, on queue q), that command completes within
  // SCSI_EH_WAIT.  Returns the first level that succeeded, 4 for none.
  func.func private @eh_ladder(%addr: i64, %tag: i64, %q: !llvm.ptr, %w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %res:2 = scf.while (%lvl = %c1) : (i64) -> (i64, i64) {
      %is1 = arith.cmpi eq, %lvl, %c1 : i64
      %is2 = arith.cmpi eq, %lvl, %c2 : i64
      %s23 = arith.select %is2, %c5, %c4 : i64
      %sub = arith.select %is1, %c0, %s23 : i64
      %t = func.call @scsi_tmf(%addr, %sub, %tag) : (i64, i64, i64) -> i64
      %done = func.call @tmf_done(%t) : (i64) -> i1
      %ok = scf.if %done -> (i1) {
        %nocmd = llvm.icmp "eq" %w, %null : !llvm.ptr
        %fin = scf.if %nocmd -> (i1) {
          scf.yield %true : i1
        } else {
          // SCSI_EH_WAIT
          %wait = arith.constant 10000000000 : i64
          %exp = func.call @vq_wait_unstolen(%q, %w, %wait) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          %got = arith.xori %exp, %true : i1
          scf.yield %got : i1
        }
        scf.yield %fin : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %last = arith.cmpi eq, %lvl, %c3 : i64
      %out = arith.select %ok, %lvl, %c4 : i64
      %stop = arith.ori %ok, %last : i1
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %lvl, %out : i64, i64
    } do {
    ^bb0(%l: i64, %o: i64):
      %n = arith.addi %l, %c1 : i64
      scf.yield %n : i64
    }
    return %res#1 : i64
  }

  func.func @scsi_eh(%addr: i64, %tag: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @eh_ladder(%addr, %tag, %null, %null) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // A command (req) still pending on q after SCSI_CMD_TIMEOUT: QUERY TASK,
  // the ladder, a device reset when the ladder fails; counted and printed.
  func.func private @eh_command(%req: !llvm.ptr, %q: !llvm.ptr, %w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    // addr back from the request's @scsi_lun.
    %t8 = layout.load %req, @scsi_lun::@target : !llvm.ptr -> i8
    %h8 = layout.load %req, @scsi_lun::@lun_hi : !llvm.ptr -> i8
    %l8 = layout.load %req, @scsi_lun::@lun_lo : !llvm.ptr -> i8
    %t = arith.extui %t8 : i8 to i64
    %h0 = arith.extui %h8 : i8 to i64
    %l = arith.extui %l8 : i8 to i64
    %h = arith.andi %h0, %c63 : i64
    %ts = arith.shli %t, %c16 : i64
    %hs = arith.shli %h, %c8 : i64
    %a0 = arith.ori %ts, %hs : i64
    %addr = arith.ori %a0, %l : i64
    %tag = layout.load %req, @scsi_cmd_req::@id : !llvm.ptr -> i64
    func.call @eh_count(%c0) : (i64) -> ()
    %qt = func.call @scsi_tmf(%addr, %c6, %tag) : (i64, i64, i64) -> i64
    %held = arith.cmpi eq, %qt, %c10 : i64
    scf.if %held {
      func.call @eh_count(%c1) : (i64) -> ()
    }
    %lvl = func.call @eh_ladder(%addr, %tag, %q, %w) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %failed = arith.cmpi eq, %lvl, %c4 : i64
    scf.if %failed {
      %x = func.call @scsi_reset() : () -> i64
    }
    %k = arith.addi %lvl, %c1 : i64
    func.call @eh_count(%k) : (i64) -> ()
    %m = llvm.mlir.addressof @scsi_eh_msg : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%tag) : (i64) -> ()
    %m2 = llvm.mlir.addressof @scsi_eh_by : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %n1 = llvm.mlir.addressof @scsi_eh_l1 : !llvm.ptr
    %n2 = llvm.mlir.addressof @scsi_eh_l2 : !llvm.ptr
    %n3 = llvm.mlir.addressof @scsi_eh_l3 : !llvm.ptr
    %n4 = llvm.mlir.addressof @scsi_eh_l4 : !llvm.ptr
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %is1 = arith.cmpi eq, %lvl, %c1 : i64
    %is2 = arith.cmpi eq, %lvl, %c2 : i64
    %is3 = arith.cmpi eq, %lvl, %c3 : i64
    %p3 = llvm.select %is3, %n3, %n4 : i1, !llvm.ptr
    %p2 = llvm.select %is2, %n2, %p3 : i1, !llvm.ptr
    %p1 = llvm.select %is1, %n1, %p2 : i1, !llvm.ptr
    llvm.call @puts(%p1) : (!llvm.ptr) -> ()
    return
  }

  // Caching mode page (08h, SBC-4 7.5.5) of addr: MODE SENSE(10) of the
  // current values without block descriptors; when WCE (byte 2 bit 2) is
  // clear, MODE SELECT(10) (PF = 1) writes the page back with WCE set.
  // 0 | -EIO (malformed page) | -ENOMEM | scsi_exec error.  O(1).
  func.func private @scsi_write_cache_on(%addr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %eio = arith.constant -5 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c128) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %oom -> (i64) {
      scf.yield %enomem : i64
    } else {
      %cdb = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      %x0 = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %page = arith.constant 8 : i64
      %e0 = llvm.call @mode_sense10_cdb(%cdb, %c0, %page, %c0, %c64, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %s = func.call @scsi_exec(%addr, %cdb, %c10, %buf, %c64, %c1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %sok = arith.cmpi eq, %s, %c0 : i64
      %r2 = scf.if %sok -> (i64) {
        // Header: block descriptor length at bytes 6..7 (big-endian).
        %b6p = llvm.getelementptr %buf[6] : (!llvm.ptr) -> !llvm.ptr, i8
        %b7p = llvm.getelementptr %buf[7] : (!llvm.ptr) -> !llvm.ptr, i8
        %b6 = llvm.load %b6p : !llvm.ptr -> i8
        %b7 = llvm.load %b7p : !llvm.ptr -> i8
        %b6w = arith.extui %b6 : i8 to i64
        %b7w = arith.extui %b7 : i8 to i64
        %hi = arith.shli %b6w, %c8 : i64
        %bdl = arith.ori %hi, %b7w : i64
        %po = arith.addi %c8, %bdl : i64
        %pp = llvm.getelementptr %buf[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %roomhdr = arith.addi %po, %c2 : i64
        %fits0 = arith.cmpi ule, %roomhdr, %c64 : i64
        %r3 = scf.if %fits0 -> (i64) {
          %code8 = llvm.load %pp : !llvm.ptr -> i8
          %plp = llvm.getelementptr %pp[1] : (!llvm.ptr) -> !llvm.ptr, i8
          %pl8 = llvm.load %plp : !llvm.ptr -> i8
          %code = arith.extui %code8 : i8 to i64
          %pl = arith.extui %pl8 : i8 to i64
          %c63 = arith.constant 63 : i64
          %pc = arith.andi %code, %c63 : i64
          %isc = arith.cmpi eq, %pc, %page : i64
          %end = arith.addi %roomhdr, %pl : i64
          %fits = arith.cmpi ule, %end, %c64 : i64
          %long = arith.cmpi uge, %pl, %c1 : i64
          %g0 = arith.andi %isc, %fits : i1
          %good = arith.andi %g0, %long : i1
          %r4 = scf.if %good -> (i64) {
            %fp = llvm.getelementptr %pp[2] : (!llvm.ptr) -> !llvm.ptr, i8
            %f8 = llvm.load %fp : !llvm.ptr -> i8
            %wce = arith.constant 4 : i8
            %on8 = arith.andi %f8, %wce : i8
            %z = arith.constant 0 : i8
            %on = arith.cmpi ne, %on8, %z : i8
            %r5 = scf.if %on -> (i64) {
              scf.yield %c0 : i64
            } else {
              // Parameter list at buf + 64: 8-byte header (all zero for
              // MODE SELECT), then the page with PS cleared and WCE set.
              %sel = llvm.getelementptr %buf[64] : (!llvm.ptr) -> !llvm.ptr, i8
              %dst = llvm.getelementptr %sel[8] : (!llvm.ptr) -> !llvm.ptr, i8
              %plen = arith.addi %pl, %c2 : i64
              %x1 = llvm.call @memcpy(%dst, %pp, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              %m63 = arith.constant 63 : i8
              %cc = arith.andi %code8, %m63 : i8
              llvm.store %cc, %dst : i8, !llvm.ptr
              %nf = arith.ori %f8, %wce : i8
              %dfp = llvm.getelementptr %dst[2] : (!llvm.ptr) -> !llvm.ptr, i8
              llvm.store %nf, %dfp : i8, !llvm.ptr
              %total = arith.addi %plen, %c8 : i64
              %x2 = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
              %e1 = llvm.call @mode_select10_cdb(%cdb, %total, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
              %w = func.call @scsi_exec(%addr, %cdb, %c10, %sel, %total, %c2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
              scf.yield %w : i64
            }
            scf.yield %r5 : i64
          } else {
            scf.yield %eio : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %eio : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %s : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @scsi_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @scsi_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gq = llvm.mlir.addressof @scsi_reqs : !llvm.ptr
      %set = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @scsi_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      llvm.call @free(%set) : (!llvm.ptr) -> ()
      %gb = llvm.mlir.addressof @scsi_evbufs : !llvm.ptr
      %bufs = llvm.load %gb : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%bufs) : (!llvm.ptr) -> ()
      llvm.store %null, %gb : !llvm.ptr, !llvm.ptr
      %ge = llvm.mlir.addressof @scsi_evq : !llvm.ptr
      llvm.store %null, %ge atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gp = llvm.mlir.addressof @scsi_evposted : !llvm.ptr
      llvm.store %c0, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %gc = llvm.mlir.addressof @scsi_ctlq : !llvm.ptr
      llvm.store %null, %gc atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %m = llvm.mlir.addressof @scsi_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
