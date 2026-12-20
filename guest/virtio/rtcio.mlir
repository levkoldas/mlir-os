// virtio-rtc driver (RTC device, device id 17; virtio 1.4 §5.23 "RTC
// Device", not part of virtio 1.2; Linux include/uapi/linux/virtio_rtc.h).
// The kernel's wall-clock source and, with VIRTIO_RTC_F_ALARM, its alarm.
//
// Queues: requestq (0) carries one request block and one response block
// of 24 bytes each per message (the largest messages, SET_ALARM and the
// READ_ALARM response, are 24 bytes; the device ignores the space past a
// shorter message, §5.23.6.2).  VIRTIO_RTC_F_ALARM (bit 0) is negotiated
// when offered; the alarmq (1) then exists and keeps RTC_ALARM_BUFS (4)
// driver-posted 16-byte notification buffers, reposted as they complete.
// Both queues get interrupts (with a one-entry MSI-X table they share it).
//
// Messages (little endian; records and constants in layout/rtcio.mlir):
// request head {le16 msg_type, 6 reserved}, response head {u8 status,
// 7 reserved}.
//   CFG 0x1000 -> le16 num_clocks at 8 (clock ids 0 .. num_clocks-1)
//   CLOCK_CAP 0x1001 (le16 clock_id at 8) -> u8 type at 8 (UTC 0, TAI 1,
//       MONOTONIC 2, UTC_SMEARED 3, UTC_MAYBE_SMEARED 4), u8 smearing at 9,
//       u8 flags at 10 (ALARM_CAP 1)
//   READ 0x0001 (le16 clock_id at 8) -> le64 reading in ns at 8
//   READ_ALARM 0x1003 (le16 clock_id at 8) -> le64 alarm_time at 8, u8
//       flags at 16 (ALARM_ENABLED 1)
//   SET_ALARM 0x1004 (le64 alarm_time at 8, le16 clock_id at 16, u8 flags
//       at 18) -> head only
//   SET_ALARM_ENABLED 0x1005 (le16 clock_id at 8, u8 flags at 10) -> head
//   alarmq NOTIF_ALARM 0x2000 {head, le16 clock_id at 8}
// Response status: OK 0, EOPNOTSUPP 2, ENODEV 3, EINVAL 4, EIO 5; mapped
// to 0, -EOPNOTSUPP, -ENODEV, -EINVAL, -EIO (anything else -EIO).  A
// response shorter than its head is -EIO; an OK response shorter than its
// message's response (rtc_resp_need: CFG, CLOCK_CAP, READ 16 bytes,
// READ_ALARM 24, SET_ALARM / SET_ALARM_ENABLED 8) is -EIO too, so a
// truncated answer never reads as a zero clock or alarm (Linux
// viortc_msg_xfer checks the actual response size the same way).
//
// Probe discovers the clocks, takes the first UTC-family clock (types 0, 3,
// 4) as the wall clock, disables the alarm of every alarm-capable clock
// (SET_ALARM time 0, flags 0) before posting the alarmq buffers (§5.23.6.6:
// alarms the device retained across the reset neither fire nor leak), then
// steps the wall clock to its first sample and starts the resync task.
//
// Wall clock (NTP-style slewing, RFC 5905 §11.3 / ntpd's 500 ppm limit).
// State: base (ns UTC), base_mono (monotonic ns) and offset (ns still to be
// slewed in).  The reading at monotonic time m, d = m - base_mono, is
//   wall(m) = base + d + rtc_slew(offset, d)
//   rtc_slew(o, d) = sign(o) * min(|o|, max(d, 0) / RTC_SLEW_DIV)
// so the correction advances by at most 1 ns per 2000 ns (500 ppm) until
// the whole offset is in, after |o| * 2000 ns.  wall is non-decreasing in m
// for fixed state (d grows by 1 for every <= 1 ns the correction can
// subtract).  A sync reads the device clock between two monotonic samples
// (midpoint = the reading's monotonic time), then, under the writer lock,
// takes m_p = monotonic now, extrapolates the device reading to m_p and
// rebases at m_p: base = wall(m_p) with the old state, base_mono = m_p,
// offset = device(m_p) - base.  The clock is continuous at the rebase point
// and never steps; only the first sync (at probe) steps to the device.
// The task started by probe resyncs every RTC_RESYNC_NS (60 s); between
// resyncs the clock runs on the monotonic clock, so a frequency error f of
// the monotonic clock leaves at most 60 s * f of offset to slew out
// (|f| < 500 ppm converges).  The state is published with core/sync.mlir's
// seqlock (Boehm's fences); readers copy it and sample the monotonic
// clock inside the read section, so a reader never evaluates the previous
// state at a time after the rebase point (up to the reordering of the TSC
// read around the fences, under 1 ns at the <= 1000 ppm rate difference).
// Costs: rtc_wall_ns O(1), lock-free (retries only while a writer
// publishes); rtc_sync one device request plus O(1) under the lock;
// rtc_slew O(1).
//
// Removal (rtc_remove): the device is closed (posted alarmq buffers
// complete with an error and are freed), its queues unpublished (requests
// answer -ENODEV, rtc_clocks -ENODEV, the alarm calls -ENODEV), a pending
// alarm callback is dropped (it never runs), the resync task is stopped
// (stop flag, then its wait object is signalled: it sleeps on that object
// with a timer at the next resync, so it leaves at once) and joined, and
// the requests inside are drained; then the driver is unbound.  The wall
// clock keeps running on the monotonic clock from its last sync
// (rtc_wall_ns still answers); a device added later steps it to its own
// reading at probe, like the first one.
//
// Alarm: one alarm on the wall clock.  rtc_set_alarm records (cb, ctx) and
// sends SET_ALARM with ALARM_ENABLED; the device notifies when its clock
// reaches the time (at once when it already has).  The alarmq completion
// handler (interrupt context: no blocking, no allocation that may sleep,
// no device request) takes the recorded callback, clears it (one call per
// rtc_set_alarm) and calls cb(ctx).  A notification for an expiration
// that the device reported concurrently with replacing the alarm may call
// the new cb early (§5.23.6.6: obsolete expirations are unspecified); cb
// may check rtc_wall_ns() against its own time.
//
//   rtc_probe(pci) -> 0|err           bind the first RTC (device_init);
//                                     -EBUSY for a second one
//   rtc_remove(pci) -> 0|-ENODEV      release the bound RTC pci
//                                     (device_remove, io/device.mlir; below)
//   rtc_resp_need(type) -> bytes      response size of message type
//   rtc_resp_errno(status, got, need) -> 0|err   the outcome of a response
//                                     of got bytes with status (above)
//   rtc_clocks() -> n|-ENODEV         number of device clocks
//   rtc_clock_type(id) -> type|err    CLOCK_CAP of clock id
//   rtc_read(id) -> ns|err            READ of clock id
//   rtc_wall_clock() -> id|-ENODEV    the clock used as wall clock
//   rtc_sync() -> 0|err               re-sample the wall clock and slew
//                                     toward it (the resync task's step)
//   rtc_wall_ns() -> ns since 1970-01-01 UTC | -ENODEV (no UTC clock)
//   rtc_slew(offset, elapsed) -> ns of offset applied after elapsed ns
//   rtc_set_alarm(ns_utc, cb, ctx) -> 0|err   cb: (ctx) -> (), called once
//                                     from interrupt context when the wall
//                                     clock reaches ns_utc; -EOPNOTSUPP
//                                     without ALARM (or the wall clock has
//                                     no ALARM_CAP), -ENODEV without a
//                                     wall clock
//   rtc_alarm_disable() -> 0|err      SET_ALARM_ENABLED off; no cb after it
//   rtc_alarm_read(out) -> 0|err      READ_ALARM: out[0] = alarm time,
//                                     out[1] = 1 enabled / 0 (two i64)
module {
  llvm.mlir.global internal @rtc_vq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @rtc_aq() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @rtc_nclocks(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // The bound device, the requests inside @call (io/drvusers.mlir), the
  // resync task, its stop flag and the wait object it sleeps on.
  llvm.mlir.global internal @rtc_dev() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @rtc_users(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @rtc_task() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @rtc_stop(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @rtc_resync_wait(dense<0> : tensor<4xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @rtc_gone("virtio-rtc: removed\0A\00") {addr_space = 0 : i32}
  // Wall clock id (-1 none; published after the first sync), 1 when the
  // alarm works on it.
  llvm.mlir.global internal @rtc_wall_id(-1 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @rtc_alarm_ok(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // Wall-clock state (seqlock of core/sync.mlir, writers under rtc_lock):
  // base, base_mono, offset; synced once the first sync stepped the clock.
  llvm.mlir.global internal @rtc_seq(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.mlir.global internal @rtc_base(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @rtc_base_mono(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @rtc_offset(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @rtc_synced(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @rtc_lock(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  // Pending alarm callback (null: none) and its context, under
  // rtc_alarm_lock.
  llvm.mlir.global internal @rtc_alarm_lock(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.mlir.global internal @rtc_alarm_cb() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @rtc_alarm_ctx() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal constant @rtc_msg("virtio-rtc: clocks \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rtc_msg_utc(", utc clock \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rtc_msg_alarm(", alarm\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rtc_bad("virtio-rtc: setup failed \00") {addr_space = 0 : i32}
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @virtio_status_errno(i64, !llvm.ptr, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @seq_write_begin(!llvm.ptr)
  llvm.func @seq_write_end(!llvm.ptr)
  llvm.func @seq_read_begin(!llvm.ptr) -> i32
  llvm.func @seq_read_retry(!llvm.ptr, i32) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  // Device status byte -> 0 or negative errno (indexed by status).
  llvm.mlir.global internal constant @rtc_errnos(dense<[0, -5, -95, -19, -22]> : tensor<5xi64>) {addr_space = 0 : i32} : !llvm.array<5 x i64>

  // Response bytes message type `type` gets back (the head alone for
  // SET_ALARM, SET_ALARM_ENABLED and unknown types).
  func.func @rtc_resp_need(%type: i64) -> i64 {
    %head = layout.offset @rtc_resp::@data
    %c16 = arith.constant 16 : i64
    %c24 = layout.size @rtc_resp
    %read = layout.constant @RTC_REQ_READ
    %cfg = layout.constant @RTC_REQ_CFG
    %cap = layout.constant @RTC_REQ_CLOCK_CAP
    %ra = layout.constant @RTC_REQ_READ_ALARM
    %is_r = arith.cmpi eq, %type, %read : i64
    %is_c = arith.cmpi eq, %type, %cfg : i64
    %is_k = arith.cmpi eq, %type, %cap : i64
    %is_a = arith.cmpi eq, %type, %ra : i64
    %rc = arith.ori %is_r, %is_c : i1
    %short = arith.ori %rc, %is_k : i1
    %n0 = arith.select %short, %c16, %head : i64
    %n = arith.select %is_a, %c24, %n0 : i64
    return %n : i64
  }

  // A response of got bytes (>= the head) with status: the status errno,
  // or -EIO when an OK response is shorter than need.
  func.func @rtc_resp_errno(%st: i64, %got: i64, %need: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %tab = llvm.mlir.addressof @rtc_errnos : !llvm.ptr
    %n = arith.constant 5 : i64
    %e = func.call @virtio_status_errno(%st, %tab, %n) : (i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %short = arith.cmpi ult, %got, %need : i64
    %trunc = arith.andi %ok, %short : i1
    %r = arith.select %trunc, %eio, %e : i64
    return %r : i64
  }

  // One request on q: req is a 24-byte request block, resp receives the
  // response (up to 24 bytes; past `got` it is left as it was).  Both are
  // the caller's buffers, typically on its stack: the request is
  // synchronous and a timeout recovers the queue before returning, so the
  // device never touches them afterwards (io/vring.mlir translates stack
  // pages).  0 or the status / transport errno.
  func.func private @xfer(%q: !llvm.ptr, %req: !llvm.ptr, %resp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %reqlen = layout.size @rtc_req
    %resplen = layout.size @rtc_resp
    // At least the response head must have been written.
    %head = layout.offset @rtc_resp::@data
    %timeout = arith.constant 2000000000 : i64
    %got = func.call @vq_request(%q, %req, %reqlen, %resp, %resplen, %head, %timeout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %err = arith.cmpi slt, %got, %c0 : i64
    %r = scf.if %err -> (i64) {
      scf.yield %got : i64
    } else {
      %st8 = layout.load %resp, @rtc_resp::@status : !llvm.ptr -> i8
      %st = arith.extui %st8 : i8 to i64
      %t16 = layout.load %req, @rtc_req::@type : !llvm.ptr -> i16
      %t = arith.extui %t16 : i16 to i64
      %need = func.call @rtc_resp_need(%t) : (i64) -> i64
      %e = func.call @rtc_resp_errno(%st, %got, %need) : (i64, i64, i64) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // xfer on the requestq; -ENODEV before probe bound one.
  func.func private @call(%req: !llvm.ptr, %resp: !llvm.ptr) -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gu = llvm.mlir.addressof @rtc_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @rtc_vq : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %x = func.call @xfer(%q, %req, %resp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Request {type, clock id at 8, flags at 10} into resp.
  func.func private @ask(%type: i64, %clock: i64, %flags: i64, %resp: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %len = layout.size @rtc_req
    %req = llvm.alloca %c1 x !llvm.array<3 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%req, %z8, %len) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %t16 = arith.trunci %type : i64 to i16
    layout.store %t16, %req, @rtc_req::@type : i16, !llvm.ptr
    %k16 = arith.trunci %clock : i64 to i16
    layout.store %k16, %req, @rtc_req::@clock : i16, !llvm.ptr
    %f8 = arith.trunci %flags : i64 to i8
    layout.store %f8, %req, @rtc_req::@flags : i8, !llvm.ptr
    %r = func.call @call(%req, %resp) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // SET_ALARM {time, clock, flags}.
  func.func private @set_alarm(%time: i64, %clock: i64, %flags: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %len = layout.size @rtc_req_alarm
    %req = llvm.alloca %c1 x !llvm.array<3 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %resp = llvm.alloca %c1 x !llvm.array<3 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%req, %z8, %len) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %type = layout.constant @RTC_REQ_SET_ALARM
    %t16 = arith.trunci %type : i64 to i16
    layout.store %t16, %req, @rtc_req_alarm::@type : i16, !llvm.ptr
    layout.store %time, %req, @rtc_req_alarm::@time : i64, !llvm.ptr
    %k16 = arith.trunci %clock : i64 to i16
    layout.store %k16, %req, @rtc_req_alarm::@clock : i16, !llvm.ptr
    %f8 = arith.trunci %flags : i64 to i8
    layout.store %f8, %req, @rtc_req_alarm::@flags : i8, !llvm.ptr
    %r = func.call @call(%req, %resp) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // CLOCK_CAP of clock id: type | flags << 8, or the error.
  func.func private @clock_cap(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %resp = llvm.alloca %c1 x !llvm.array<3 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %type = layout.constant @RTC_REQ_CLOCK_CAP
    %e = func.call @ask(%type, %id, %c0, %resp) : (i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %t8 = layout.load %resp, @rtc_resp_cap::@type : !llvm.ptr -> i8
      %f8 = layout.load %resp, @rtc_resp_cap::@flags : !llvm.ptr -> i8
      %t = arith.extui %t8 : i8 to i64
      %f = arith.extui %f8 : i8 to i64
      %fs = arith.shli %f, %c8 : i64
      %v = arith.ori %t, %fs : i64
      scf.yield %v : i64
    } else {
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @rtc_clocks() -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @rtc_vq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %gn = llvm.mlir.addressof @rtc_nclocks : !llvm.ptr
    %n = llvm.load %gn {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = arith.select %noq, %enodev, %n : i64
    return %r : i64
  }

  func.func @rtc_clock_type(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %cap = func.call @clock_cap(%id) : (i64) -> i64
    %bad = arith.cmpi slt, %cap, %c0 : i64
    %t = arith.andi %cap, %c255 : i64
    %r = arith.select %bad, %cap, %t : i64
    return %r : i64
  }

  func.func @rtc_read(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %resp = llvm.alloca %c1 x !llvm.array<3 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %type = layout.constant @RTC_REQ_READ
    %e = func.call @ask(%type, %id, %c0, %resp) : (i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %w = layout.load %resp, @rtc_resp::@data : !llvm.ptr -> i64
      scf.yield %w : i64
    } else {
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @rtc_wall_clock() -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %gid = llvm.mlir.addressof @rtc_wall_id : !llvm.ptr
    %id = llvm.load %gid atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %none = arith.cmpi slt, %id, %c0 : i64
    %r = arith.select %none, %enodev, %id : i64
    return %r : i64
  }

  // Correction applied `elapsed` ns into slewing `offset` ns at 500 ppm:
  // sign(offset) * min(|offset|, max(elapsed, 0) / RTC_SLEW_DIV).
  func.func @rtc_slew(%o: i64, %e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %div = layout.constant @RTC_SLEW_DIV
    %ep = arith.maxsi %e, %c0 : i64
    %lim = arith.divui %ep, %div : i64
    %neg = arith.cmpi slt, %o, %c0 : i64
    %no = arith.subi %c0, %o : i64
    %abs = arith.select %neg, %no, %o : i64
    %m = arith.minui %abs, %lim : i64
    %nm = arith.subi %c0, %m : i64
    %r = arith.select %neg, %nm, %m : i64
    return %r : i64
  }

  // wall(now) for the state (base, base_mono, offset).
  func.func private @wall_at(%b: i64, %bm: i64, %o: i64, %now: i64) -> i64 {
    %d = arith.subi %now, %bm : i64
    %s = func.call @rtc_slew(%o, %d) : (i64, i64) -> i64
    %w0 = arith.addi %b, %d : i64
    %w = arith.addi %w0, %s : i64
    return %w : i64
  }

  // Samples clock id and rebases the wall clock on it (the first time:
  // steps to it).
  func.func private @sync(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    // The monotonic sample is the midpoint of the request.
    %m0 = llvm.call @monotonic_ns() : () -> i64
    %v = func.call @rtc_read(%id) : (i64) -> i64
    %m1 = llvm.call @monotonic_ns() : () -> i64
    %bad = arith.cmpi slt, %v, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %v : i64
    } else {
      %d = arith.subi %m1, %m0 : i64
      %h = arith.shrui %d, %c1 : i64
      %mid = arith.addi %m0, %h : i64
      %lk = llvm.mlir.addressof @rtc_lock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %gs = llvm.mlir.addressof @rtc_seq : !llvm.ptr
      llvm.call @seq_write_begin(%gs) : (!llvm.ptr) -> ()
      // The rebase time is taken after the odd count is visible.
      llvm.fence seq_cst
      %mp = llvm.call @monotonic_ns() : () -> i64
      %gb = llvm.mlir.addressof @rtc_base : !llvm.ptr
      %gm = llvm.mlir.addressof @rtc_base_mono : !llvm.ptr
      %go = llvm.mlir.addressof @rtc_offset : !llvm.ptr
      %gy = llvm.mlir.addressof @rtc_synced : !llvm.ptr
      %b = llvm.load %gb {alignment = 8 : i64} : !llvm.ptr -> i64
      %bm = llvm.load %gm {alignment = 8 : i64} : !llvm.ptr -> i64
      %o = llvm.load %go {alignment = 8 : i64} : !llvm.ptr -> i64
      %y = llvm.load %gy {alignment = 8 : i64} : !llvm.ptr -> i64
      %since = arith.subi %mp, %mid : i64
      %dev = arith.addi %v, %since : i64
      %cur = func.call @wall_at(%b, %bm, %o, %mp) : (i64, i64, i64, i64) -> i64
      %first = arith.cmpi eq, %y, %c0 : i64
      %nb = arith.select %first, %dev, %cur : i64
      %off = arith.subi %dev, %cur : i64
      %no = arith.select %first, %c0, %off : i64
      llvm.store %nb, %gb atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %mp, %gm atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %no, %go atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %c1, %gy {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.call @seq_write_end(%gs) : (!llvm.ptr) -> ()
      func.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @rtc_sync() -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %gid = llvm.mlir.addressof @rtc_wall_id : !llvm.ptr
    %id = llvm.load %gid atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %none = arith.cmpi slt, %id, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %x = func.call @sync(%id) : (i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Seqlock reader: the state and the monotonic time from one section.
  func.func @rtc_wall_ns() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %gid = llvm.mlir.addressof @rtc_wall_id : !llvm.ptr
    %id = llvm.load %gid atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %none = arith.cmpi slt, %id, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %gs = llvm.mlir.addressof @rtc_seq : !llvm.ptr
      %gb = llvm.mlir.addressof @rtc_base : !llvm.ptr
      %gm = llvm.mlir.addressof @rtc_base_mono : !llvm.ptr
      %go = llvm.mlir.addressof @rtc_offset : !llvm.ptr
      %st:4 = scf.while : () -> (i64, i64, i64, i64) {
        %s = llvm.call @seq_read_begin(%gs) : (!llvm.ptr) -> i32
        %b = llvm.load %gb atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %m = llvm.load %gm atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %o = llvm.load %go atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %retry = llvm.call @seq_read_retry(%gs, %s) : (!llvm.ptr, i32) -> i1
        scf.condition(%retry) %b, %m, %o, %now : i64, i64, i64, i64
      } do {
      ^bb0(%b2: i64, %m2: i64, %o2: i64, %n2: i64):
        scf.yield
      }
      %w = func.call @wall_at(%st#0, %st#1, %st#2, %st#3) : (i64, i64, i64, i64) -> i64
      scf.yield %w : i64
    }
    return %r : i64
  }

  // The wall clock id when the alarm works on it, else -ENODEV (no wall
  // clock, or no device: rtc_remove) or -EOPNOTSUPP.
  func.func private @alarm_clock() -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gid = llvm.mlir.addressof @rtc_wall_id : !llvm.ptr
    %id = llvm.load %gid atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ga = llvm.mlir.addressof @rtc_alarm_ok : !llvm.ptr
    %ok = llvm.load %ga atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %gq = llvm.mlir.addressof @rtc_vq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %noid = arith.cmpi slt, %id, %c0 : i64
    %none = arith.ori %noid, %noq : i1
    %no = arith.cmpi eq, %ok, %c0 : i64
    %r0 = arith.select %no, %eopnotsupp, %id : i64
    %r = arith.select %none, %enodev, %r0 : i64
    return %r : i64
  }

  // Records the alarm callback (cb null: none).
  func.func private @alarm_arm(%cb: !llvm.ptr, %ctx: !llvm.ptr) {
    %lk = llvm.mlir.addressof @rtc_alarm_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %gc = llvm.mlir.addressof @rtc_alarm_cb : !llvm.ptr
    %gx = llvm.mlir.addressof @rtc_alarm_ctx : !llvm.ptr
    llvm.store %cb, %gc {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %ctx, %gx {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    func.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Alarm expiration (interrupt context): takes the callback, then calls it.
  func.func private @alarm_fire() {
    %null = llvm.mlir.zero : !llvm.ptr
    %lk = llvm.mlir.addressof @rtc_alarm_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %gc = llvm.mlir.addressof @rtc_alarm_cb : !llvm.ptr
    %gx = llvm.mlir.addressof @rtc_alarm_ctx : !llvm.ptr
    %cb = llvm.load %gc {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %ctx = llvm.load %gx {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    llvm.store %null, %gc {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    func.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %have = llvm.icmp "ne" %cb, %null : !llvm.ptr
    scf.if %have {
      llvm.call %cb(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
    }
    return
  }

  // Posts a @rtc_notif buffer on the alarmq (token = buffer); frees it when
  // the queue refuses it.
  func.func private @alarm_post(%q: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %len = layout.size @rtc_notif
    %r = func.call @vq_post_in(%q, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Alarmq completion (interrupt context): a NOTIF_ALARM for the wall
  // clock fires the alarm; the buffer is reposted either way.
  func.func private @alarm_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
    %need = layout.offset @rtc_notif::@pad
    %got = arith.cmpi sge, %len, %need : i64
    scf.if %got {
      %t16 = layout.load %buf, @rtc_notif::@type : !llvm.ptr -> i16
      %k16 = layout.load %buf, @rtc_notif::@clock : !llvm.ptr -> i16
      %t = arith.extui %t16 : i16 to i64
      %k = arith.extui %k16 : i16 to i64
      %alarm = layout.constant @RTC_NOTIF_ALARM
      %isal = arith.cmpi eq, %t, %alarm : i64
      %gid = llvm.mlir.addressof @rtc_wall_id : !llvm.ptr
      %id = llvm.load %gid atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %k, %id : i64
      %fire = arith.andi %isal, %mine : i1
      scf.if %fire {
        func.call @alarm_fire() : () -> ()
      }
    }
    %gq = llvm.mlir.addressof @rtc_aq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    // Null: a failed probe closed the device.
    %null = llvm.mlir.zero : !llvm.ptr
    %gone = llvm.icmp "eq" %q, %null : !llvm.ptr
    scf.if %gone {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    } else {
      %p = func.call @alarm_post(%q, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    return
  }

  func.func @rtc_set_alarm(%ns: i64, %cb: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %id = func.call @alarm_clock() : () -> i64
    %no = arith.cmpi slt, %id, %c0 : i64
    %r = scf.if %no -> (i64) {
      scf.yield %id : i64
    } else {
      // Recorded first: the notification may beat the response.
      func.call @alarm_arm(%cb, %ctx) : (!llvm.ptr, !llvm.ptr) -> ()
      %on = layout.constant @RTC_FLAG_ALARM_ENABLED
      %e = func.call @set_alarm(%ns, %id, %on) : (i64, i64, i64) -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      scf.if %bad {
        func.call @alarm_arm(%null, %null) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @rtc_alarm_disable() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %id = func.call @alarm_clock() : () -> i64
    %no = arith.cmpi slt, %id, %c0 : i64
    %r = scf.if %no -> (i64) {
      scf.yield %id : i64
    } else {
      func.call @alarm_arm(%null, %null) : (!llvm.ptr, !llvm.ptr) -> ()
      %resp = llvm.alloca %c1 x !llvm.array<3 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %type = layout.constant @RTC_REQ_SET_ALARM_ENABLED
      %e = func.call @ask(%type, %id, %c0, %resp) : (i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @rtc_alarm_read(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %id = func.call @alarm_clock() : () -> i64
    %no = arith.cmpi slt, %id, %c0 : i64
    %r = scf.if %no -> (i64) {
      scf.yield %id : i64
    } else {
      %resp = llvm.alloca %c1 x !llvm.array<3 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %type = layout.constant @RTC_REQ_READ_ALARM
      %e = func.call @ask(%type, %id, %c0, %resp) : (i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      scf.if %ok {
        %t = layout.load %resp, @rtc_resp::@data : !llvm.ptr -> i64
        %f8 = layout.load %resp, @rtc_resp::@flags : !llvm.ptr -> i8
        %f = arith.extui %f8 : i8 to i64
        %en = layout.constant @RTC_FLAG_ALARM_ENABLED
        %fb = arith.andi %f, %en : i64
        %set = arith.cmpi ne, %fb, %c0 : i64
        %on = arith.extui %set : i1 to i64
        %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %t, %out {alignment = 8 : i64} : i64, !llvm.ptr
        llvm.store %on, %o1 {alignment = 8 : i64} : i64, !llvm.ptr
      }
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func private @resync_timeout(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  // Resync task (batch): rtc_sync every RTC_RESYNC_NS until rtc_remove
  // sets the stop flag.  It sleeps on @rtc_resync_wait (re-armed before
  // the flag is read, so the remover's signal ends the sleep) with a timer
  // at the next resync.  Runs in task context because the request blocks
  // until the device answers.
  func.func private @resync_main(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %period = layout.constant @RTC_RESYNC_NS
    %w = llvm.mlir.addressof @rtc_resync_wait : !llvm.ptr
    %gs = llvm.mlir.addressof @rtc_stop : !llvm.ptr
    %tsz = layout.size @timer
    %tm = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tf = work.fn_addr @resync_timeout
    llvm.call @timer_init(%tm, %tf, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %s0 = llvm.load %gs atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %run = arith.cmpi eq, %s0, %c0 : i64
      scf.condition(%run)
    } do {
      %now = llvm.call @monotonic_ns() : () -> i64
      %due = arith.addi %now, %period : i64
      %armed = llvm.call @timer_add(%tm, %due) : (!llvm.ptr, i64) -> i1
      scf.if %armed {
        %v = work.wait %w
        %c = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
      } else {
        // No timer (out of memory): a plain sleep, the stop seen after it.
        %s = llvm.call @sleep_ns(%period) : (i64) -> i1
      }
      %s1 = llvm.load %gs atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %go = arith.cmpi eq, %s1, %c0 : i64
      scf.if %go {
        %e = func.call @rtc_sync() : () -> i64
      }
      scf.yield
    }
    return %c0 : i64
  }

  // After DRIVER_OK: clocks, wall clock, alarm reset, alarmq buffers, the
  // first (stepping) sync and the resync task.  `alarm`: ALARM negotiated.
  func.func private @setup(%alarm: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %enomem = arith.constant -12 : i64
    %neg1 = arith.constant -1 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %resp = llvm.alloca %c1 x !llvm.array<3 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cfg = layout.constant @RTC_REQ_CFG
    %e = func.call @ask(%cfg, %c0, %c0, %resp) : (i64, i64, i64, !llvm.ptr) -> i64
    %eok = arith.cmpi eq, %e, %c0 : i64
    %r = scf.if %eok -> (i64) {
      %n16 = layout.load %resp, @rtc_resp_cfg::@num_clocks : !llvm.ptr -> i16
      %nc = arith.extui %n16 : i16 to i64
      %gn = llvm.mlir.addressof @rtc_nclocks : !llvm.ptr
      llvm.store %nc, %gn {alignment = 8 : i64} : i64, !llvm.ptr
      %capbit = layout.constant @RTC_FLAG_ALARM_CAP
      // (wall clock id, its ALARM_CAP, first error of the alarm resets)
      %scan:3 = scf.for %i = %c0 to %nc step %c1 iter_args(%w = %neg1, %wcap = %c0, %err = %c0) -> (i64, i64, i64) : i64 {
        %cap = func.call @clock_cap(%i) : (i64) -> i64
        %known = arith.cmpi sge, %cap, %c0 : i64
        %t = arith.andi %cap, %c255 : i64
        %f = arith.shrui %cap, %c8 : i64
        %fa = arith.andi %f, %capbit : i64
        %hascap0 = arith.cmpi ne, %fa, %c0 : i64
        %hascap = arith.andi %hascap0, %known : i1
        %utc = arith.cmpi eq, %t, %c0 : i64
        %sm = arith.cmpi eq, %t, %c3 : i64
        %msm = arith.cmpi eq, %t, %c4 : i64
        %u1 = arith.ori %utc, %sm : i1
        %u2 = arith.ori %u1, %msm : i1
        %u = arith.andi %u2, %known : i1
        %have = arith.cmpi sge, %w, %c0 : i64
        %t0 = arith.constant true
        %free = arith.xori %have, %t0 : i1
        %pick = arith.andi %u, %free : i1
        %nw = arith.select %pick, %i, %w : i64
        %capv = arith.extui %hascap : i1 to i64
        %nwcap = arith.select %pick, %capv, %wcap : i64
        %reset = arith.andi %alarm, %hascap : i1
        %re = scf.if %reset -> (i64) {
          %x = func.call @set_alarm(%c0, %i, %c0) : (i64, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %first = arith.cmpi eq, %err, %c0 : i64
        %nerr = arith.select %first, %re, %err : i64
        scf.yield %nw, %nwcap, %nerr : i64, i64, i64
      }
      %rok = arith.cmpi eq, %scan#2, %c0 : i64
      %r2 = scf.if %rok -> (i64) {
        %posted = scf.if %alarm -> (i64) {
          %gaq = llvm.mlir.addressof @rtc_aq : !llvm.ptr
          %aq = llvm.load %gaq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
          %len = layout.size @rtc_notif
          %nb = layout.constant @RTC_ALARM_BUFS
          %pe = scf.for %i = %c0 to %nb step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
            %buf = llvm.call @alloc_zeroed(%len) : (i64) -> !llvm.ptr
            %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
            %x = scf.if %nobuf -> (i64) {
              scf.yield %enomem : i64
            } else {
              %p = func.call @alarm_post(%aq, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
              scf.yield %p : i64
            }
            %firstp = arith.cmpi eq, %acc, %c0 : i64
            %acc1 = arith.select %firstp, %x, %acc : i64
            scf.yield %acc1 : i64
          }
          scf.yield %pe : i64
        } else {
          scf.yield %c0 : i64
        }
        %pok = arith.cmpi eq, %posted, %c0 : i64
        %r3 = scf.if %pok -> (i64) {
          %haswall = arith.cmpi sge, %scan#0, %c0 : i64
          %s = scf.if %haswall -> (i64) {
            %x = func.call @sync(%scan#0) : (i64) -> i64
            %sok = arith.cmpi eq, %x, %c0 : i64
            scf.if %sok {
              %alv = arith.extui %alarm : i1 to i64
              %aok = arith.andi %alv, %scan#1 : i64
              %ga = llvm.mlir.addressof @rtc_alarm_ok : !llvm.ptr
              llvm.store %aok, %ga atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %gid = llvm.mlir.addressof @rtc_wall_id : !llvm.ptr
              llvm.store %scan#0, %gid atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %gst = llvm.mlir.addressof @rtc_stop : !llvm.ptr
              llvm.store %c0, %gst atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
              %task = work.spawn @resync_main(%null) batch
              %gt = llvm.mlir.addressof @rtc_task : !llvm.ptr
              llvm.store %task, %gt {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            }
            scf.yield %x : i64
          } else {
            // No UTC clock: no wall clock (a removed device's is dropped).
            %gid = llvm.mlir.addressof @rtc_wall_id : !llvm.ptr
            llvm.store %neg1, %gid atomic release {alignment = 8 : i64} : i64, !llvm.ptr
            scf.yield %c0 : i64
          }
          %m = llvm.mlir.addressof @rtc_msg : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          llvm.call @putu64(%nc) : (i64) -> ()
          scf.if %haswall {
            %m2 = llvm.mlir.addressof @rtc_msg_utc : !llvm.ptr
            llvm.call @puts(%m2) : (!llvm.ptr) -> ()
            llvm.call @putu64(%scan#0) : (i64) -> ()
          }
          scf.if %alarm {
            %m3 = llvm.mlir.addressof @rtc_msg_alarm : !llvm.ptr
            llvm.call @puts(%m3) : (!llvm.ptr) -> ()
          }
          llvm.call @putc(%nl) : (i8) -> ()
          scf.yield %s : i64
        } else {
          scf.yield %posted : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %scan#2 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @rtc_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %nl = arith.constant 10 : i8
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @rtc_vq : !llvm.ptr
    %gaq = llvm.mlir.addressof @rtc_aq : !llvm.ptr
    %old = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %wanted = layout.constant @RTC_F_ALARM
      %o = llvm.call @virtio_open(%pci, %wanted, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %f = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
        %fa = arith.andi %f, %wanted : i64
        %alarm = arith.cmpi ne, %fa, %c0 : i64
        // requestq: only vq_request is used, so it needs no callback.
        %q = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %aq = scf.if %alarm -> (!llvm.ptr) {
          %cb = work.fn_addr @alarm_done
          %x = llvm.call @vq_create(%dev, %c1, %c0, %cb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %x : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
        %anull = llvm.icmp "eq" %aq, %null : !llvm.ptr
        %abad = arith.andi %alarm, %anull : i1
        %aok = arith.xori %abad, %true : i1
        %allok = arith.andi %qok, %aok : i1
        %r3 = scf.if %allok -> (i64) {
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          %r4 = scf.if %dok -> (i64) {
            llvm.store %aq, %gaq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %s = func.call @setup(%alarm) : (i1) -> i64
            %sok = arith.cmpi eq, %s, %c0 : i64
            scf.if %sok {
              %gd = llvm.mlir.addressof @rtc_dev : !llvm.ptr
              llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            }
            scf.yield %s : i64
          } else {
            scf.yield %d : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %enomem : i64
        }
        %closefail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %closefail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
          llvm.store %null, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          llvm.store %null, %gaq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        %m = llvm.mlir.addressof @rtc_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @rtc_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @rtc_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gq = llvm.mlir.addressof @rtc_vq : !llvm.ptr
      %gaq = llvm.mlir.addressof @rtc_aq : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gaq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      // No alarm callback runs any more.
      %ga = llvm.mlir.addressof @rtc_alarm_ok : !llvm.ptr
      llvm.store %c0, %ga atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      func.call @alarm_arm(%null, %null) : (!llvm.ptr, !llvm.ptr) -> ()
      // The resync task leaves its sleep and is joined.
      %gst = llvm.mlir.addressof @rtc_stop : !llvm.ptr
      %c1 = arith.constant 1 : i64
      llvm.store %c1, %gst atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      %w = llvm.mlir.addressof @rtc_resync_wait : !llvm.ptr
      work.wake %w, %c0
      %gt = llvm.mlir.addressof @rtc_task : !llvm.ptr
      %task = llvm.load %gt {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %hast = llvm.icmp "ne" %task, %null : !llvm.ptr
      scf.if %hast {
        %j = work.join %task
        llvm.store %null, %gt {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      }
      %gu = llvm.mlir.addressof @rtc_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      // The next device steps the wall clock (its first sync).
      %lk = llvm.mlir.addressof @rtc_lock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %gy = llvm.mlir.addressof @rtc_synced : !llvm.ptr
      llvm.store %c0, %gy {alignment = 8 : i64} : i64, !llvm.ptr
      func.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      %gn = llvm.mlir.addressof @rtc_nclocks : !llvm.ptr
      llvm.store %c0, %gn {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %m = llvm.mlir.addressof @rtc_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
