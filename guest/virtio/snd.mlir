// virtio-sound driver (virtio 1.2 §5.14, control elements from virtio 1.3
// §5.14.6.10).  One owner for the device: snd_probe binds the first sound
// device and creates its four queues: control (0), event (1), tx (2,
// playback) and rx (3, capture).  VIRTIO_SND_F_CTLS (bit 0) is requested;
// QEMU's built-in virtio-sound-pci does not offer it, vhost-user-snd-pci
// with controls=on passes on its back-end's offer.
//
// Control requests (§5.14.6) are synchronous (vq_request, 1 s): a request
// starts with le32 code, the response with le32 status: OK 0x8000,
// BAD_MSG 0x8001, NOT_SUPP 0x8002, IO_ERR 0x8003.  The probe reads the
// configuration {le32 jacks, streams, chmaps} and caches PCM_INFO of every
// stream; JACK_INFO and CHMAP_INFO are queried when the configuration
// announces jacks or channel maps (a NOT_SUPP answer is kept and returned
// by snd_jack_info / snd_chmap_info).
//
// PCM streams (§5.14.6.6): open = PCM_SET_PARAMS (playback: the caller's
// 2..SND_PLAY_MAX_PERIODS periods of 20 ms; capture: 4) + PCM_PREPARE; close = PCM_STOP + PCM_RELEASE.  I/O messages (§5.14.6.8)
// carry one period: {le32 stream_id} (device-readable), the period data
// (readable for playback, writable for capture) and the device-writable
// struct virtio_snd_pcm_status {le32 status, le32 latency_bytes}.  The
// capture data buffer and its status are one contiguous region, so the
// status is found right after the bytes the device wrote (a short period
// puts it inside the data buffer).  Playback starts (PCM_START) as soon as
// every period is queued, or at close; snd_play_write blocks for the oldest
// period when all are queued and the write needs another one.  A paced
// writer (media/mediasched.mlir) never blocks: snd_play_free collects the
// periods the device has completed without waiting and reports how many
// whole periods can be written.  A period the device does not complete
// within the buffer time + 1 s of time the host did not steal
// (io/virtio.mlir vq_wait_unstolen; control requests time out the same
// way, through vq_request) resets the device (virtio_reset): every queued
// period then completes with -ETIMEDOUT and the stream fails.
//
// Playback statistics (reset by snd_play_open, kept after close) are
// gathered in the tx completion callback: completed periods, underruns (a
// period completed after PCM_START, outside the closing drain, while no
// further period was queued: the device ran out of guest data) and the
// maximum completion lateness (interval between consecutive completions,
// the first one measured from PCM_START, minus the period time).
//
// Capture queues every period at open and starts at once; snd_capture_read
// blocks for the next period up to its timeout, which leaves the periods
// queued (no reset: the device holds capture buffers until it has data).
//
// Events (§5.14.6.1): eight 8-byte {le32 type, le32 data} buffers stay
// posted on the event queue; JACK_CONNECTED 0x1000 / JACK_DISCONNECTED
// 0x1001 update the jack bitmap, PCM_PERIOD_ELAPSED 0x1100 and PCM_XRUN
// 0x1101 are counted, and so is CTL_NOTIFY 0x1200 {le16 control_id, le16
// mask}, whose INFO bit (1) marks the control's cached information stale.
// A buffer completed by a device reset is re-posted at the next stream
// open.
//
// Control elements (with VIRTIO_SND_F_CTLS; configuration field controls
// at offset 12): the probe caches CTL_INFO (0x0300) of every control
// (96-byte virtio_snd_ctl_info).  snd_ctl_info answers from the cache and
// re-queries a control marked stale by a CTL_NOTIFY first (the cache entry
// is replaced under @snd_ctl_lock; O(1) per control).  Values are never
// cached: CTL_READ (0x0302) and CTL_WRITE (0x0303) move one 512-byte
// virtio_snd_ctl_value; CTL_ENUM_ITEMS (0x0301) returns the 44-byte item
// names of an ENUMERATED control; CTL_TLV_READ / WRITE / COMMAND (0x0304 ..
// 0x0306) move ALSA TLV data (type, length, payload words) after the
// request head or the response status.
//
// API (errors are negative errno values):
//   snd_probe(pci) -> 0|err          -EBUSY for a second device
//   snd_remove(pci) -> 0|-ENODEV     unbind the bound device pci
//       (device_remove): the device is closed (queued periods and control
//       requests end with -EIO), its queues and configuration unpublished
//       (later calls get -ENODEV), the readers of the cached item
//       information waited for (io/drvusers.mlir: a user count taken
//       before they look for the device) and the caches freed.  An
//       open stream stays its owner's: its periods fail, and its close
//       frees it without commands (the stream's queue is not the
//       published one any more);
//       a re-added device opens new streams once that close happened
//   snd_available() -> i1
//   snd_config(k) -> jacks (0), streams (1), chmaps (2), controls (3; 0
//       without VIRTIO_SND_F_CTLS)
//   snd_pcm_info(stream, out) -> 0|-EINVAL|-ENODEV   32-byte
//       virtio_snd_pcm_info {le32 hda_fn_nid, le32 features, le64 formats,
//       le64 rates, u8 direction, u8 channels_min, u8 channels_max, pad[5]}
//       (media/sink.mlir negotiates the playback format from it)
//   snd_pcm_rate_hz(i) -> Hz of VIRTIO_SND_PCM_RATE_* bit i | -EINVAL
//   snd_pcm_format(fmt) -> bytes | bits << 8 | kind << 16 of
//       VIRTIO_SND_PCM_FMT_* fmt (kind 0 signed, 1 unsigned, 2 FLOAT,
//       3 FLOAT64, 4 mu-law, 5 A-law); 0 without linear samples
//   snd_jack_info(jack, out) -> 0|err    24-byte virtio_snd_jack_info
//   snd_chmap_info(map, out) -> 0|err    24-byte virtio_snd_chmap_info
//   snd_play_open(rate_hz, channels, format, periods) -> 0|err   format
//       is a VIRTIO_SND_PCM_FMT_* value (5 = S16); periods the queue depth
//       in 20 ms periods, 2..SND_PLAY_MAX_PERIODS (guest/layout/snd.mlir):
//       4 (80 ms) for interactive playback, deeper for playback whose
//       latency does not matter, so a longer host stall of the vCPUs or of
//       the device's own timer is absorbed; -EINVAL for an unknown rate, a
//       non-linear format or a depth out of range, -EOPNOTSUPP when the output stream does not
//       support the combination, -EBUSY when playback is open
//   snd_play_write(buf, frames) -> frames|err   copies through the master
//       gain (media/volume.mlir au_gain_copy: a memcpy at unity, the
//       stream's own 10 ms ramp after a volume or mute change)
//   snd_play_free() -> whole periods writable without blocking|err   never
//       waits: completed periods are collected (status checked) first
//   snd_play_stat(k) -> periods completed (0), underruns (1), maximum
//       completion lateness in ns (2), periods submitted (3), monotonic
//       time of the last completion or of PCM_START (4); -EINVAL for
//       another k
//   snd_play_close() -> 0|err        drains, stops, releases
//   snd_capture_open(rate_hz, channels, format) -> 0|err
//   snd_capture_read(buf, frames, timeout_ns) -> frames (>0)|-ETIMEDOUT|err
//   snd_capture_close() -> 0|err
//   snd_event_count(k) -> jack connected (0), disconnected (1), period
//       elapsed (2), xrun (3), control notify (4) events seen
//   snd_ctl_info(id, out) -> 0|-EINVAL|-ENODEV|err   96-byte
//       virtio_snd_ctl_info (refreshed first when a notify made it stale)
//   snd_ctl_enum_items(id, out, max) -> items|err   up to max 44-byte item
//       names of an ENUMERATED control (-EINVAL for another type)
//   snd_ctl_read(id, out) -> 0|err       512-byte virtio_snd_ctl_value
//   snd_ctl_write(id, value) -> 0|err    512-byte virtio_snd_ctl_value
//   snd_ctl_tlv(code, id, buf, len) -> bytes|err   TLV_READ (0x0304: up to
//       len bytes into buf, returns how many the device wrote), TLV_WRITE
//       (0x0305) and TLV_COMMAND (0x0306: len bytes from buf, returns 0);
//       -EINVAL for another code
//   snd_jack_connected(jack) -> i1
//   snd_event_dispatch(ev)           applies one 8-byte event (the event
//       queue's handler; exposed for tests)
// Raw requests (device status code, or err from the transport):
//   snd_query(code, start, count, size, resp, resplen)   item information
//   snd_pcm_set_params(stream, buffer_bytes, period_bytes, channels,
//       format, rate_index)
//   snd_pcm_cmd(code, stream)        PREPARE 0x102, RELEASE 0x103,
//                                    START 0x104, STOP 0x105
//   snd_status(code) -> 0|err        OK 0, BAD_MSG -EINVAL, NOT_SUPP
//       -EOPNOTSUPP, IO_ERR and anything else -EIO, negative passes through
//
// Stream object (@snd_stream), period slot (@snd_slot) and the wire
// records: guest/layout/snd.mlir.
module {
  llvm.mlir.global internal constant @msg_ready("snd: streams \00")
  llvm.mlir.global internal constant @msg_fail("snd: setup failed, error \00")
  llvm.mlir.global internal constant @msg_jack("snd: jack info error \00")
  llvm.mlir.global internal constant @msg_chmap("snd: chmap info error \00")
  llvm.mlir.global internal constant @msg_ctl("snd: control info error \00")
  llvm.mlir.global internal constant @msg_ctls(", controls \00")
  llvm.mlir.global internal constant @msg_reset("snd: period timed out, device reset\0A\00")
  llvm.mlir.global internal constant @msg_gone("snd: removed\0A\00")
  llvm.mlir.global internal @snd_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_ctrlq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_evq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_txq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_rxq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_play_s() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_cap_s() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // PCM_INFO, JACK_INFO and CHMAP_INFO responses (status word first).
  llvm.mlir.global internal @snd_pcm_resp() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_jack_resp() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_chmap_resp() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_jack_err(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @snd_chmap_err(0 : i64) {alignment = 8 : i64} : i64
  // jacks, streams, chmaps, controls.
  llvm.mlir.global internal @snd_cfg(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // CTL_INFO response (status word, then @snd_ctl_info per control), the
  // error of its query, and a bitmap (one bit per control) of entries a
  // CTL_NOTIFY with the INFO bit made stale.
  llvm.mlir.global internal @snd_ctl_resp() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_ctl_err(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @snd_ctl_stale() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @snd_ctl_lock(0 : i64) {alignment = 8 : i64} : i64
  // Callers inside info_item / snd_ctl_info (io/drvusers.mlir: counted
  // before the control queue is loaded; snd_remove drains them before it
  // frees the caches).
  llvm.mlir.global internal @snd_users(0 : i64) {alignment = 8 : i64} : i64
  // Event buffers (@snd_events), and their state (1 posted, 0 idle).
  llvm.mlir.global internal @snd_ev_buf(dense<0> : tensor<64xi8>) {alignment = 8 : i64} : !llvm.array<64 x i8>
  llvm.mlir.global internal @snd_ev_state(dense<0> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @snd_ev_count(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  llvm.mlir.global internal @snd_jacks_on(0 : i64) {alignment = 8 : i64} : i64
  // Playback statistics: 0 completed periods, 1 underruns, 2 maximum
  // completion lateness (ns), 3 periods submitted, 4 time of the last
  // completion (or of PCM_START), 5 period time (ns), 6 draining (close),
  // 7 started.  Written by the tx completion callback (one reaper at a
  // time) and the stream owner; read with atomic loads.
  llvm.mlir.global internal @snd_play_st(dense<0> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_reset(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_kick(!llvm.ptr)
  llvm.func @vq_reap(!llvm.ptr) -> i64
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @vq_waiter_init(!llvm.ptr)
  func.func private @vq_waiter_complete(!llvm.ptr, i64)
  func.func private @vq_wait(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @vq_wait_unstolen(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @vq_waiter_result(!llvm.ptr) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @au_gain_init(!llvm.ptr, i64)
  llvm.func @au_gain_copy(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64

  //===-- helpers -------------------------------------------------------===//

  func.func private @store_rel(%p: !llvm.ptr, %v: i64) {
    llvm.store %v, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @loadg(%g: !llvm.ptr) -> !llvm.ptr {
    %q = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %q : !llvm.ptr
  }
  func.func private @print_err(%m: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %nl = arith.constant 10 : i8
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %e : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  //===-- control requests ----------------------------------------------===//

  func.func @snd_status(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok = arith.constant 32768 : i64
    %bad = arith.constant 32769 : i64
    %nsup = arith.constant 32770 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %eio = arith.constant -5 : i64
    %isok = arith.cmpi eq, %code, %ok : i64
    %isbad = arith.cmpi eq, %code, %bad : i64
    %isns = arith.cmpi eq, %code, %nsup : i64
    %neg = arith.cmpi slt, %code, %c0 : i64
    %a = arith.select %isns, %eopnotsupp, %eio : i64
    %b = arith.select %isbad, %einval, %a : i64
    %c = arith.select %neg, %code, %b : i64
    %r = arith.select %isok, %c0, %c : i64
    return %r : i64
  }

  // One control request: device status code or err.
  func.func private @ctrl(%req: !llvm.ptr, %reqlen: i64, %resp: !llvm.ptr, %resplen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %second = arith.constant 1000000000 : i64
    %gq = llvm.mlir.addressof @snd_ctrlq : !llvm.ptr
    %q = func.call @loadg(%gq) : (!llvm.ptr) -> !llvm.ptr
    %noq_z = llvm.mlir.zero : !llvm.ptr
    %noq = llvm.icmp "eq" %q, %noq_z : !llvm.ptr
    cf.cond_br %noq, ^nodev, ^go
  ^go:
    // A response shorter than its status word is -EIO.
    %hlen = layout.size @snd_hdr
    %got = func.call @vq_request(%q, %req, %reqlen, %resp, %resplen, %hlen, %second) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %err = arith.cmpi slt, %got, %c0 : i64
    %code32 = layout.load %resp, @snd_hdr::@code : !llvm.ptr -> i32
    %code = arith.extui %code32 : i32 to i64
    %r = arith.select %err, %got, %code : i64
    return %r : i64
  ^nodev:
    return %enodev : i64
  }

  // Request of `len` bytes with a @snd_hdr response on this stack (the
  // request is synchronous; a timeout resets the device before vq_request
  // returns; io/vring.mlir translates stack pages).
  func.func private @simple(%req: !llvm.ptr, %len: i64) -> i64 {
    %hlen = layout.size @snd_hdr
    %z32 = arith.constant 0 : i32
    %resp = llvm.alloca %hlen x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %z32, %resp, @snd_hdr::@code : i32, !llvm.ptr
    %r = func.call @ctrl(%req, %len, %resp, %hlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Item information request (§5.14.6.2): {hdr code, le32 start_id,
  // le32 count, le32 size}; resp holds the status and count * size bytes.
  func.func @snd_query(%code: i64, %start: i64, %count: i64, %size: i64, %resp: !llvm.ptr, %resplen: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %req = llvm.alloca %c1 x !llvm.array<4 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %code32 = arith.trunci %code : i64 to i32
    layout.store %code32, %req, @snd_query_info::@code : i32, !llvm.ptr
    %start_id32 = arith.trunci %start : i64 to i32
    layout.store %start_id32, %req, @snd_query_info::@start_id : i32, !llvm.ptr
    %count32 = arith.trunci %count : i64 to i32
    layout.store %count32, %req, @snd_query_info::@count : i32, !llvm.ptr
    %size32 = arith.trunci %size : i64 to i32
    layout.store %size32, %req, @snd_query_info::@size : i32, !llvm.ptr
    %len = layout.size @snd_query_info
    %r = func.call @ctrl(%req, %len, %resp, %resplen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // PCM_SET_PARAMS (0x0101): {hdr code, le32 stream_id, le32 buffer_bytes,
  // le32 period_bytes, le32 features, u8 channels, u8 format, u8 rate,
  // u8 padding}.
  func.func @snd_pcm_set_params(%stream: i64, %buf: i64, %period: i64, %ch: i64, %fmt: i64, %rate: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %code = arith.constant 257 : i64
    %req = llvm.alloca %c1 x !llvm.array<6 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %code32 = arith.trunci %code : i64 to i32
    layout.store %code32, %req, @snd_pcm_set_params::@code : i32, !llvm.ptr
    %stream_id32 = arith.trunci %stream : i64 to i32
    layout.store %stream_id32, %req, @snd_pcm_set_params::@stream_id : i32, !llvm.ptr
    %buffer_bytes32 = arith.trunci %buf : i64 to i32
    layout.store %buffer_bytes32, %req, @snd_pcm_set_params::@buffer_bytes : i32, !llvm.ptr
    %period_bytes32 = arith.trunci %period : i64 to i32
    layout.store %period_bytes32, %req, @snd_pcm_set_params::@period_bytes : i32, !llvm.ptr
    %features32 = arith.trunci %c0 : i64 to i32
    layout.store %features32, %req, @snd_pcm_set_params::@features : i32, !llvm.ptr
    %ch8 = arith.trunci %ch : i64 to i8
    %fmt8 = arith.trunci %fmt : i64 to i8
    %rate8 = arith.trunci %rate : i64 to i8
    %z8 = arith.constant 0 : i8
    layout.store %ch8, %req, @snd_pcm_set_params::@channels : i8, !llvm.ptr
    layout.store %fmt8, %req, @snd_pcm_set_params::@format : i8, !llvm.ptr
    layout.store %rate8, %req, @snd_pcm_set_params::@rate : i8, !llvm.ptr
    layout.store %z8, %req, @snd_pcm_set_params::@padding : i8, !llvm.ptr
    %len = layout.size @snd_pcm_set_params
    %r = func.call @simple(%req, %len) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }

  // {hdr code, le32 stream_id}: PREPARE, RELEASE, START, STOP.
  func.func @snd_pcm_cmd(%code: i64, %stream: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %req = llvm.alloca %c1 x !llvm.array<2 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %code32 = arith.trunci %code : i64 to i32
    layout.store %code32, %req, @snd_pcm_hdr::@code : i32, !llvm.ptr
    %stream_id32 = arith.trunci %stream : i64 to i32
    layout.store %stream_id32, %req, @snd_pcm_hdr::@stream_id : i32, !llvm.ptr
    %len = layout.size @snd_pcm_hdr
    %r = func.call @simple(%req, %len) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }

  //===-- device state --------------------------------------------------===//

  func.func @snd_available() -> i1 {
    %gq = llvm.mlir.addressof @snd_ctrlq : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %q, %n_z : !llvm.ptr
    %true = arith.constant true
    %r = arith.xori %n, %true : i1
    return %r : i1
  }

  func.func @snd_config(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %ok = arith.cmpi ule, %k, %c3 : i64
    %r = scf.if %ok -> (i64) {
      %g = llvm.mlir.addressof @snd_cfg : !llvm.ptr
      %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Item `i` of a cached info response (`cfgk` names the count), or the
  // error the query ended with.
  func.func private @info_item(%g: !llvm.ptr, %errg: !llvm.ptr, %cfgk: i64, %i: i64, %size: i64, %out: !llvm.ptr) -> i64 {
    %drvu1 = llvm.mlir.addressof @snd_users : !llvm.ptr
    llvm.call @drv_enter(%drvu1) : (!llvm.ptr) -> ()
    %r = func.call @info_item_in(%g, %errg, %cfgk, %i, %size, %out) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %drvu2 = llvm.mlir.addressof @snd_users : !llvm.ptr
    llvm.call @drv_exit(%drvu2) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func private @info_item_in(%g: !llvm.ptr, %errg: !llvm.ptr, %cfgk: i64, %i: i64, %size: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %avail = func.call @snd_available() : () -> i1
    cf.cond_br %avail, ^check, ^nodev
  ^check:
    %n = func.call @snd_config(%cfgk) : (i64) -> i64
    %inr = arith.cmpi ult, %i, %n : i64
    cf.cond_br %inr, ^err, ^inval
  ^err:
    %e = llvm.load %errg : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^ret(%e : i64), ^copy
  ^copy:
    %resp = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %hlen = layout.size @snd_hdr
    %o = arith.muli %i, %size : i64
    %o4 = arith.addi %o, %hlen : i64
    %src = llvm.getelementptr %resp[%o4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = llvm.call @memcpy(%out, %src, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  ^inval:
    return %einval : i64
  ^nodev:
    return %enodev : i64
  }

  llvm.mlir.global internal @snd_pcm_err(0 : i64) {alignment = 8 : i64} : i64

  func.func @snd_pcm_info(%stream: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %sz = layout.size @snd_pcm_info
    %g = llvm.mlir.addressof @snd_pcm_resp : !llvm.ptr
    %e = llvm.mlir.addressof @snd_pcm_err : !llvm.ptr
    %r = func.call @info_item(%g, %e, %c1, %stream, %sz, %out) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @snd_jack_info(%jack: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %sz = layout.size @snd_jack_info
    %g = llvm.mlir.addressof @snd_jack_resp : !llvm.ptr
    %e = llvm.mlir.addressof @snd_jack_err : !llvm.ptr
    %r = func.call @info_item(%g, %e, %c0, %jack, %sz, %out) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @snd_chmap_info(%map: i64, %out: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %sz = layout.size @snd_chmap_info
    %g = llvm.mlir.addressof @snd_chmap_resp : !llvm.ptr
    %e = llvm.mlir.addressof @snd_chmap_err : !llvm.ptr
    %r = func.call @info_item(%g, %e, %c2, %map, %sz, %out) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Queries `count` items of `size` bytes into a fresh response stored at
  // g; a failed query leaves its error at errg.  0 or -ENOMEM.
  func.func private @cache_query(%code: i64, %count: i64, %size: i64, %g: !llvm.ptr, %errg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %hlen = layout.size @snd_hdr
    %body = arith.muli %count, %size : i64
    %len = arith.addi %body, %hlen : i64
    %resp = llvm.call @alloc_zeroed(%len) : (i64) -> !llvm.ptr
    %nr_z = llvm.mlir.zero : !llvm.ptr
    %nr = llvm.icmp "eq" %resp, %nr_z : !llvm.ptr
    cf.cond_br %nr, ^nomem, ^go
  ^go:
    %st = func.call @snd_query(%code, %c0, %count, %size, %resp, %len) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %e = func.call @snd_status(%st) : (i64) -> i64
    llvm.store %e, %errg : i64, !llvm.ptr
    llvm.store %resp, %g : !llvm.ptr, !llvm.ptr
    return %c0 : i64
  ^nomem:
    return %enomem : i64
  }

  //===-- control elements ----------------------------------------------===//

  // Sets the stale bit of control id (event callback; ids beyond the
  // configuration are ignored).
  func.func private @ctl_mark_stale(%id: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %n = func.call @snd_config(%c3) : (i64) -> i64
    %gs = llvm.mlir.addressof @snd_ctl_stale : !llvm.ptr
    %bm = func.call @loadg(%gs) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %bm, %z : !llvm.ptr
    %inr = arith.cmpi ult, %id, %n : i64
    %go = arith.andi %has, %inr : i1
    scf.if %go {
      %w = arith.shrui %id, %c6 : i64
      %b = arith.andi %id, %c63 : i64
      %bit = arith.shli %c1, %b : i64
      %p = llvm.getelementptr %bm[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.atomicrmw _or %p, %bit acq_rel : !llvm.ptr, i64
    }
    return
  }

  // Clears the stale bit of control id; true when it was set.
  func.func private @ctl_take_stale(%id: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %m1 = arith.constant -1 : i64
    %gs = llvm.mlir.addressof @snd_ctl_stale : !llvm.ptr
    %bm = func.call @loadg(%gs) : (!llvm.ptr) -> !llvm.ptr
    %w = arith.shrui %id, %c6 : i64
    %b = arith.andi %id, %c63 : i64
    %bit = arith.shli %c1, %b : i64
    %nb = arith.xori %bit, %m1 : i64
    %p = llvm.getelementptr %bm[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw _and %p, %nb acq_rel : !llvm.ptr, i64
    %was = arith.andi %o, %bit : i64
    %r = arith.cmpi ne, %was, %c0 : i64
    return %r : i1
  }

  // -ENODEV without a device, -EINVAL for an id beyond the controls, the
  // error of the probe's CTL_INFO query, else 0.
  func.func private @ctl_check(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %avail = func.call @snd_available() : () -> i1
    cf.cond_br %avail, ^check, ^nodev
  ^check:
    %n = func.call @snd_config(%c3) : (i64) -> i64
    %inr = arith.cmpi ult, %id, %n : i64
    cf.cond_br %inr, ^err, ^inval
  ^err:
    %ge = llvm.mlir.addressof @snd_ctl_err : !llvm.ptr
    %e = llvm.load %ge atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %e : i64
  ^inval:
    return %einval : i64
  ^nodev:
    return %enodev : i64
  }

  func.func @snd_ctl_info(%id: i64, %out: !llvm.ptr) -> i64 {
    %drvu3 = llvm.mlir.addressof @snd_users : !llvm.ptr
    llvm.call @drv_enter(%drvu3) : (!llvm.ptr) -> ()
    %r = func.call @ctl_info_in(%id, %out) : (i64, !llvm.ptr) -> i64
    %drvu4 = llvm.mlir.addressof @snd_users : !llvm.ptr
    llvm.call @drv_exit(%drvu4) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func private @ctl_info_in(%id: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %code = arith.constant 768 : i64
    %e = func.call @ctl_check(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^ret(%e : i64), ^fresh
  ^fresh:
    %isz = layout.size @snd_ctl_info
    %hlen = layout.size @snd_hdr
    %lk = llvm.mlir.addressof @snd_ctl_lock : !llvm.ptr
    %gr = llvm.mlir.addressof @snd_ctl_resp : !llvm.ptr
    %resp = func.call @loadg(%gr) : (!llvm.ptr) -> !llvm.ptr
    %o = arith.muli %id, %isz : i64
    %o4 = arith.addi %o, %hlen : i64
    %ent = llvm.getelementptr %resp[%o4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %stale = func.call @ctl_take_stale(%id) : (i64) -> i1
    cf.cond_br %stale, ^requery, ^copy
  ^requery:
    %len = arith.addi %isz, %hlen : i64
    %tmp = llvm.call @alloc_zeroed(%len) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %tmp, %z : !llvm.ptr
    cf.cond_br %nomem, ^restale(%enomem : i64), ^query
  ^query:
    %st = func.call @snd_query(%code, %id, %c1, %isz, %tmp, %len) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %qe = func.call @snd_status(%st) : (i64) -> i64
    %qok = arith.cmpi eq, %qe, %c0 : i64
    scf.if %qok {
      %src = llvm.getelementptr %tmp[%hlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %d = llvm.call @memcpy(%ent, %src, %isz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    cf.cond_br %qok, ^copy, ^restale(%qe : i64)
  ^restale(%re: i64):
    func.call @ctl_mark_stale(%id) : (i64) -> ()
    cf.br ^ret(%re : i64)
  ^copy:
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %d2 = llvm.call @memcpy(%out, %ent, %isz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Request {code, control_id} + optional payload; response status +
  // optional payload.  Device status mapped (snd_status); the used length
  // minus the status word on success.
  func.func private @ctl_req(%code: i64, %id: i64, %pay: !llvm.ptr, %plen: i64, %rpay: !llvm.ptr, %rlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %second = arith.constant 1000000000 : i64
    %hsz = layout.size @snd_ctl_hdr
    %ssz = layout.size @snd_hdr
    %qlen = arith.addi %hsz, %plen : i64
    %alen = arith.addi %ssz, %rlen : i64
    %req = llvm.call @alloc_zeroed(%qlen) : (i64) -> !llvm.ptr
    %resp = llvm.call @alloc_zeroed(%alen) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nq = llvm.icmp "eq" %req, %z : !llvm.ptr
    %nr = llvm.icmp "eq" %resp, %z : !llvm.ptr
    %nomem = arith.ori %nq, %nr : i1
    cf.cond_br %nomem, ^oom, ^fill
  ^oom:
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    return %enomem : i64
  ^fill:
    %code32 = arith.trunci %code : i64 to i32
    %id32 = arith.trunci %id : i64 to i32
    layout.store %code32, %req, @snd_ctl_hdr::@code : i32, !llvm.ptr
    layout.store %id32, %req, @snd_ctl_hdr::@control_id : i32, !llvm.ptr
    %hasp = arith.cmpi sgt, %plen, %c0 : i64
    scf.if %hasp {
      %dst = llvm.getelementptr %req[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.call @memcpy(%dst, %pay, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %gq = llvm.mlir.addressof @snd_ctrlq : !llvm.ptr
    %q = func.call @loadg(%gq) : (!llvm.ptr) -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %z : !llvm.ptr
    %got = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %g = func.call @vq_request(%q, %req, %qlen, %resp, %alen, %ssz, %second) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %g : i64
    }
    %terr = arith.cmpi slt, %got, %c0 : i64
    %st32 = layout.load %resp, @snd_hdr::@code : !llvm.ptr -> i32
    %st = arith.extui %st32 : i32 to i64
    %code_or_err = arith.select %terr, %got, %st : i64
    %e = func.call @snd_status(%code_or_err) : (i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %body = arith.subi %got, %ssz : i64
    %n = arith.minsi %body, %rlen : i64
    %hasr = arith.cmpi sgt, %rlen, %c0 : i64
    %copy = arith.andi %ok, %hasr : i1
    scf.if %copy {
      %src = llvm.getelementptr %resp[%ssz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.call @memcpy(%rpay, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %n, %e : i64
    return %r : i64
  }

  func.func @snd_ctl_enum_items(%id: i64, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %code = arith.constant 769 : i64
    %info = llvm.alloca %c3 x !llvm.array<4 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = func.call @snd_ctl_info(%id, %info) : (i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^ret(%e : i64), ^type
  ^type:
    %t32 = layout.load %info, @snd_ctl_info::@type : !llvm.ptr -> i32
    %t = arith.extui %t32 : i32 to i64
    %isenum = arith.cmpi eq, %t, %c3 : i64
    cf.cond_br %isenum, ^items, ^ret(%einval : i64)
  ^items:
    %v = layout.addr %info, @snd_ctl_info::@value : !llvm.ptr
    %n32 = llvm.load %v : !llvm.ptr -> i32
    %n = arith.extui %n32 : i32 to i64
    %nsz = layout.constant @SND_CTL_NAME
    %all = arith.muli %n, %nsz : i64
    %none = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %none, ^ret(%c0 : i64), ^alloc
  ^alloc:
    %buf = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nob = llvm.icmp "eq" %buf, %z : !llvm.ptr
    cf.cond_br %nob, ^ret(%enomem : i64), ^req
  ^req:
    %got = func.call @ctl_req(%code, %id, %z, %c0, %buf, %all) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %gok = arith.cmpi sge, %got, %c0 : i64
    %k = arith.minui %n, %max : i64
    %kb = arith.muli %k, %nsz : i64
    scf.if %gok {
      %d = llvm.call @memcpy(%out, %buf, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %r = arith.select %gok, %n, %got : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @snd_ctl_read(%id: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %code = arith.constant 770 : i64
    %e = func.call @ctl_check(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^ret(%e : i64), ^go
  ^go:
    %vsz = layout.constant @SND_CTL_VALUE
    %z = llvm.mlir.zero : !llvm.ptr
    %got = func.call @ctl_req(%code, %id, %z, %c0, %out, %vsz) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %got, %c0 : i64
    %r = arith.select %ok, %c0, %got : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @snd_ctl_write(%id: i64, %val: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %code = arith.constant 771 : i64
    %e = func.call @ctl_check(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^ret(%e : i64), ^go
  ^go:
    %vsz = layout.constant @SND_CTL_VALUE
    %z = llvm.mlir.zero : !llvm.ptr
    %got = func.call @ctl_req(%code, %id, %val, %vsz, %z, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %got, %c0 : i64
    %r = arith.select %ok, %c0, %got : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @snd_ctl_tlv(%code: i64, %id: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %tlv_read = arith.constant 772 : i64
    %tlv_cmd = arith.constant 774 : i64
    %ge = arith.cmpi uge, %code, %tlv_read : i64
    %le = arith.cmpi ule, %code, %tlv_cmd : i64
    %known = arith.andi %ge, %le : i1
    %neg = arith.cmpi slt, %len, %c0 : i64
    %true = arith.constant true
    %okl = arith.xori %neg, %true : i1
    %valid = arith.andi %known, %okl : i1
    cf.cond_br %valid, ^check, ^ret(%einval : i64)
  ^check:
    %e = func.call @ctl_check(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^ret(%e : i64), ^go
  ^go:
    %z = llvm.mlir.zero : !llvm.ptr
    %isread = arith.cmpi eq, %code, %tlv_read : i64
    %r = scf.if %isread -> (i64) {
      %g = func.call @ctl_req(%code, %id, %z, %c0, %buf, %len) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %g : i64
    } else {
      %g = func.call @ctl_req(%code, %id, %buf, %len, %z, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %g, %c0 : i64
      %x = arith.select %ok, %c0, %g : i64
      scf.yield %x : i64
    }
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- events --------------------------------------------------------===//

  func.func private @count_event(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @snd_ev_count : !llvm.ptr
    %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw add %p, %c1 seq_cst : !llvm.ptr, i64
    return
  }

  func.func @snd_event_dispatch(%ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %t32 = layout.load %ev, @snd_event::@type : !llvm.ptr -> i32
    %d32 = layout.load %ev, @snd_event::@data : !llvm.ptr -> i32
    %t = arith.extui %t32 : i32 to i64
    %data = arith.extui %d32 : i32 to i64
    %jg = llvm.mlir.addressof @snd_jacks_on : !llvm.ptr
    %inr = arith.cmpi ult, %data, %c64 : i64
    %sh = arith.select %inr, %data, %c0 : i64
    %one = arith.shli %c1, %sh : i64
    %bit = arith.select %inr, %one, %c0 : i64
    %ti = arith.index_cast %t : i64 to index
    scf.index_switch %ti
    case 4096 {
      %o = llvm.atomicrmw _or %jg, %bit seq_cst : !llvm.ptr, i64
      func.call @count_event(%c0) : (i64) -> ()
      scf.yield
    }
    case 4097 {
      %m1 = arith.constant -1 : i64
      %nb = arith.xori %bit, %m1 : i64
      %o = llvm.atomicrmw _and %jg, %nb seq_cst : !llvm.ptr, i64
      func.call @count_event(%c1) : (i64) -> ()
      scf.yield
    }
    case 4352 {
      func.call @count_event(%c2) : (i64) -> ()
      scf.yield
    }
    case 4353 {
      func.call @count_event(%c3) : (i64) -> ()
      scf.yield
    }
    case 4608 {
      // CTL_NOTIFY: data = control_id | mask << 16.
      %c4 = arith.constant 4 : i64
      %c16 = arith.constant 16 : i64
      %ffff = arith.constant 65535 : i64
      %id = arith.andi %data, %ffff : i64
      %mask = arith.shrui %data, %c16 : i64
      %ib = arith.andi %mask, %c2 : i64
      %info = arith.cmpi ne, %ib, %c0 : i64
      scf.if %info {
        func.call @ctl_mark_stale(%id) : (i64) -> ()
      }
      func.call @count_event(%c4) : (i64) -> ()
      scf.yield
    }
    default {
      scf.yield
    }
    return
  }

  func.func @snd_event_count(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %ok = arith.cmpi ule, %k, %c4 : i64
    %r = scf.if %ok -> (i64) {
      %g = llvm.mlir.addressof @snd_ev_count : !llvm.ptr
      %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @snd_jack_connected(%jack: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %jg = llvm.mlir.addressof @snd_jacks_on : !llvm.ptr
    %v = llvm.load %jg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %inr = arith.cmpi ult, %jack, %c64 : i64
    %sh = arith.select %inr, %jack, %c0 : i64
    %s = arith.shrui %v, %sh : i64
    %b = arith.andi %s, %c1 : i64
    %on = arith.cmpi ne, %b, %c0 : i64
    %r = arith.andi %on, %inr : i1
    return %r : i1
  }

  // Posts event buffer i (state 0 -> 1) with vq_post_in (token = the
  // buffer's address); nothing when it is already posted, state back to 0
  // when the queue refused it.
  func.func private @post_event(%q: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sg_ = llvm.mlir.addressof @snd_ev_state : !llvm.ptr
    %sp = llvm.getelementptr %sg_[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x = llvm.cmpxchg %sp, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    scf.if %won {
      %bg = llvm.mlir.addressof @snd_ev_buf : !llvm.ptr
      %b = layout.addr %bg, @snd_events::@ev[%i] : !llvm.ptr
      %esz = layout.size @snd_event
      %s = func.call @vq_post_in(%q, %b, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %failed = arith.cmpi ne, %s, %c0 : i64
      scf.if %failed {
        func.call @store_rel(%sp, %c0) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Posts every idle event buffer.
  func.func private @post_events() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gq = llvm.mlir.addressof @snd_evq : !llvm.ptr
    %q = func.call @loadg(%gq) : (!llvm.ptr) -> !llvm.ptr
    %noq_z = llvm.mlir.zero : !llvm.ptr
    %noq = llvm.icmp "eq" %q, %noq_z : !llvm.ptr
    scf.if %noq {
    } else {
      %nev = layout.constant @SND_EVENTS
      scf.for %i = %c0 to %nev step %c1 : i64 {
        func.call @post_event(%q, %i) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Event queue completion (token = buffer address, its index derived from
  // it): dispatch and re-post; a buffer completed with an error (device
  // reset) stays idle until post_events.
  func.func private @event_cb(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %bg = llvm.mlir.addressof @snd_ev_buf : !llvm.ptr
    %base = llvm.ptrtoint %bg : !llvm.ptr to i64
    %off = arith.subi %tok, %base : i64
    %esz = layout.size @snd_event
    %i = arith.divui %off, %esz : i64
    %b = llvm.inttoptr %tok : i64 to !llvm.ptr
    %sg_ = llvm.mlir.addressof @snd_ev_state : !llvm.ptr
    %sp = llvm.getelementptr %sg_[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %full = arith.cmpi sge, %len, %esz : i64
    scf.if %full {
      func.call @snd_event_dispatch(%b) : (!llvm.ptr) -> ()
    }
    func.call @store_rel(%sp, %c0) : (!llvm.ptr, i64) -> ()
    %ok = arith.cmpi sge, %len, %c0 : i64
    scf.if %ok {
      %gq = llvm.mlir.addressof @snd_evq : !llvm.ptr
      %q = func.call @loadg(%gq) : (!llvm.ptr) -> !llvm.ptr
      func.call @post_event(%q, %i) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- period slots --------------------------------------------------===//

  // tx/rx completion: token is the slot, completed through its waiter
  // (vq_waiter_complete: result, wake-up, then done as the last touch).
  func.func private @xfer_cb(%ctx: !llvm.ptr, %token: i64, %len: i64) {
    %slot = llvm.inttoptr %token : i64 to !llvm.ptr
    %w = layout.addr %slot, @snd_slot::@waiter : !llvm.ptr
    func.call @vq_waiter_complete(%w, %len) : (!llvm.ptr, i64) -> ()
    return
  }

  // Playback statistics (@snd_play_st).
  func.func private @pst(%k: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @snd_play_st : !llvm.ptr
    %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @pst_get(%k: i64) -> i64 {
    %p = func.call @pst(%k) : (i64) -> !llvm.ptr
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @pst_set(%k: i64, %v: i64) {
    %p = func.call @pst(%k) : (i64) -> !llvm.ptr
    llvm.store %v, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @pst_add(%k: i64, %d: i64) {
    %p = func.call @pst(%k) : (i64) -> !llvm.ptr
    %o = llvm.atomicrmw add %p, %d acq_rel : !llvm.ptr, i64
    return
  }

  // tx completion: playback statistics, then the period completion.  The
  // submitted count is raised before a period is posted, so a completion
  // that sees no period left queued is a real underrun.
  func.func private @tx_cb(%ctx: !llvm.ptr, %token: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %ok = arith.cmpi sge, %len, %c0 : i64
    scf.if %ok {
      func.call @pst_add(%c0, %c1) : (i64, i64) -> ()
      %done = func.call @pst_get(%c0) : (i64) -> i64
      %started = func.call @pst_get(%c7) : (i64) -> i64
      %on = arith.cmpi ne, %started, %c0 : i64
      scf.if %on {
        %now = llvm.call @monotonic_ns() : () -> i64
        %last = func.call @pst_get(%c4) : (i64) -> i64
        %period = func.call @pst_get(%c5) : (i64) -> i64
        %gap = arith.subi %now, %last : i64
        %late = arith.subi %gap, %period : i64
        %max = func.call @pst_get(%c2) : (i64) -> i64
        %worse = arith.cmpi sgt, %late, %max : i64
        scf.if %worse {
          func.call @pst_set(%c2, %late) : (i64, i64) -> ()
        }
        func.call @pst_set(%c4, %now) : (i64, i64) -> ()
        %sub = func.call @pst_get(%c3) : (i64) -> i64
        %queued = arith.subi %sub, %done : i64
        %empty = arith.cmpi sle, %queued, %c0 : i64
        %drain = func.call @pst_get(%c6) : (i64) -> i64
        %live = arith.cmpi eq, %drain, %c0 : i64
        %under = arith.andi %empty, %live : i1
        scf.if %under {
          func.call @pst_add(%c1, %c1) : (i64, i64) -> ()
        }
      }
    }
    func.call @xfer_cb(%ctx, %token, %len) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Waits up to timeout_ns for the slot's completion (vq_wait: blocking
  // when the caller may block and the queue has a vector, polling the
  // queue otherwise).  Returns the used length or the completion error.
  // On timeout: with `reset` the device is reset, which completes the slot
  // with -ETIMEDOUT; without it INT64_MIN is returned and the slot stays
  // queued (a later wait re-arms it).
  func.func private @slot_wait(%q: !llvm.ptr, %slot: !llvm.ptr, %timeout: i64, %reset: i1) -> i64 {
    %pending = arith.constant -9223372036854775808 : i64
    %true = arith.constant true
    %w = layout.addr %slot, @snd_slot::@waiter : !llvm.ptr
    // A wait that resets the device judges it dead only after timeout of
    // time the host did not steal (io/virtio.mlir vq_wait_unstolen); a
    // caller's own wait limit (capture) is plain monotonic time.
    %expired = scf.if %reset -> (i1) {
      %x = func.call @vq_wait_unstolen(%q, %w, %timeout) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %x : i1
    } else {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %deadline = arith.addi %t0, %timeout : i64
      %x = func.call @vq_wait(%q, %w, %deadline) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %x : i1
    }
    %keep = arith.xori %reset, %true : i1
    %left = arith.andi %expired, %keep : i1
    cf.cond_br %left, ^left, ^collect
  ^collect:
    scf.if %expired {
      %m = llvm.mlir.addressof @msg_reset : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %gd = llvm.mlir.addressof @snd_dev : !llvm.ptr
      %dev = llvm.load %gd : !llvm.ptr -> !llvm.ptr
      %rr = llvm.call @virtio_reset(%dev) : (!llvm.ptr) -> i64
    }
    // The completion (device, or the reset's -ETIMEDOUT) sets done last.
    %r = func.call @vq_waiter_result(%w) : (!llvm.ptr) -> i64
    return %r : i64
  ^left:
    return %pending : i64
  }

  func.func private @slot_at(%s: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %n = layout.load %s, @snd_stream::@periods : !llvm.ptr -> i64
    %k = arith.remui %i, %n : i64
    %slots = layout.load %s, @snd_stream::@slots : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @snd_slot
    %o = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %slots[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Queues one period: playback {hdr, nbytes of data} + status, capture
  // {hdr} + period data + status.  0 or err (the slot is then idle).
  func.func private @slot_submit(%s: !llvm.ptr, %slot: !llvm.ptr, %nbytes: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sid = layout.load %s, @snd_stream::@sid : !llvm.ptr -> i64
    %dir = layout.load %s, @snd_stream::@dir : !llvm.ptr -> i64
    %period = layout.load %s, @snd_stream::@period : !llvm.ptr -> i64
    %q = layout.load %s, @snd_stream::@q : !llvm.ptr -> !llvm.ptr
    %data = layout.load %slot, @snd_slot::@data : !llvm.ptr -> !llvm.ptr
    %hdr = layout.addr %slot, @snd_slot::@xfer : !llvm.ptr
    %sid32 = arith.trunci %sid : i64 to i32
    layout.store %sid32, %hdr, @snd_pcm_xfer::@stream_id : i32, !llvm.ptr
    %status = llvm.getelementptr %data[%period] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w = layout.addr %slot, @snd_slot::@waiter : !llvm.ptr
    func.call @vq_waiter_init(%w) : (!llvm.ptr) -> ()
    %c3 = arith.constant 3 : i64
    %esz = layout.size @sg
    %sgb = arith.muli %c3, %esz : i64
    %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hlen = layout.size @snd_pcm_xfer
    %stlen = layout.size @snd_pcm_status
    func.call @sg_set(%sg, %c0, %hdr, %hlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c1, %data, %nbytes) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c2, %status, %stlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %out = arith.cmpi eq, %dir, %c0 : i64
    %nout = arith.select %out, %c2, %c1 : i64
    %nin = arith.select %out, %c1, %c2 : i64
    %tok = llvm.ptrtoint %slot : !llvm.ptr to i64
    %m1 = arith.constant -1 : i64
    scf.if %out {
      func.call @pst_add(%c3, %c1) : (i64, i64) -> ()
    }
    %r = llvm.call @vq_submit(%q, %sg, %nout, %nin, %tok) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    }
    %nok = arith.cmpi ne, %r, %c0 : i64
    %undo = arith.andi %out, %nok : i1
    scf.if %undo {
      func.call @pst_add(%c3, %m1) : (i64, i64) -> ()
    }
    return %r : i64
  }

  // Bytes of a completed period from its used length: playback 0, capture
  // the data the device wrote; the status that follows them must be OK.
  func.func private @slot_result(%s: !llvm.ptr, %slot: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %err = arith.cmpi slt, %len, %c0 : i64
    cf.cond_br %err, ^ret(%len : i64), ^len
  ^len:
    %stlen = layout.size @snd_pcm_status
    %short = arith.cmpi ult, %len, %stlen : i64
    cf.cond_br %short, ^ret(%eio : i64), ^status
  ^status:
    %dir = layout.load %s, @snd_stream::@dir : !llvm.ptr -> i64
    %period = layout.load %s, @snd_stream::@period : !llvm.ptr -> i64
    %data = layout.load %slot, @snd_slot::@data : !llvm.ptr -> !llvm.ptr
    %out = arith.cmpi eq, %dir, %c0 : i64
    %got = arith.subi %len, %stlen : i64
    %nbytes = arith.select %out, %c0, %got : i64
    %over = arith.cmpi ugt, %nbytes, %period : i64
    cf.cond_br %over, ^ret(%eio : i64), ^code
  ^code:
    %sto = arith.select %out, %period, %nbytes : i64
    // The status follows the bytes the device wrote: possibly unaligned.
    %stp = llvm.getelementptr %data[%sto] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sfp = layout.addr %stp, @snd_pcm_status::@status : !llvm.ptr
    %st32 = llvm.load %sfp {alignment = 1 : i64} : !llvm.ptr -> i32
    %st = arith.extui %st32 : i32 to i64
    %e = func.call @snd_status(%st) : (i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %r = arith.select %ok, %nbytes, %e : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- streams -------------------------------------------------------===//

  // The one table of VIRTIO_SND_PCM_FMT_* formats (§5.14.6.6.3):
  // container bytes | valid bits << 8 | kind << 16, kind 0 signed
  // integer, 1 unsigned integer, 2 FLOAT, 3 FLOAT64, 4 mu-law, 5 A-law.
  // MU_LAW 1, A_LAW 2, S8 3, U8 4 | S16 5, U16 6 | S18_3..U24_3 7-12 |
  // S20..U24 13-16, S32 17, U32 18, FLOAT 19 | FLOAT64 20.  IMA_ADPCM,
  // DSD and IEC958 frames are not linear sample arrays: 0.
  func.func @snd_pcm_format(%fmt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %fi = arith.index_cast %fmt : i64 to index
    %r = scf.index_switch %fi -> i64
    case 1 {
      %v = arith.constant 264193 : i64
      scf.yield %v : i64
    }
    case 2 {
      %v = arith.constant 329729 : i64
      scf.yield %v : i64
    }
    case 3 {
      %v = arith.constant 2049 : i64
      scf.yield %v : i64
    }
    case 4 {
      %v = arith.constant 67585 : i64
      scf.yield %v : i64
    }
    case 5 {
      %v = arith.constant 4098 : i64
      scf.yield %v : i64
    }
    case 6 {
      %v = arith.constant 69634 : i64
      scf.yield %v : i64
    }
    case 7 {
      %v = arith.constant 4611 : i64
      scf.yield %v : i64
    }
    case 8 {
      %v = arith.constant 70147 : i64
      scf.yield %v : i64
    }
    case 9 {
      %v = arith.constant 5123 : i64
      scf.yield %v : i64
    }
    case 10 {
      %v = arith.constant 70659 : i64
      scf.yield %v : i64
    }
    case 11 {
      %v = arith.constant 6147 : i64
      scf.yield %v : i64
    }
    case 12 {
      %v = arith.constant 71683 : i64
      scf.yield %v : i64
    }
    case 13 {
      %v = arith.constant 5124 : i64
      scf.yield %v : i64
    }
    case 14 {
      %v = arith.constant 70660 : i64
      scf.yield %v : i64
    }
    case 15 {
      %v = arith.constant 6148 : i64
      scf.yield %v : i64
    }
    case 16 {
      %v = arith.constant 71684 : i64
      scf.yield %v : i64
    }
    case 17 {
      %v = arith.constant 8196 : i64
      scf.yield %v : i64
    }
    case 18 {
      %v = arith.constant 73732 : i64
      scf.yield %v : i64
    }
    case 19 {
      %v = arith.constant 139268 : i64
      scf.yield %v : i64
    }
    case 20 {
      %v = arith.constant 213000 : i64
      scf.yield %v : i64
    }
    default { scf.yield %c0 : i64 }
    return %r : i64
  }

  // Container bytes of a format, 0 without linear samples.
  func.func private @format_bytes(%fmt: i64) -> i64 {
    %c255 = arith.constant 255 : i64
    %d = func.call @snd_pcm_format(%fmt) : (i64) -> i64
    %r = arith.andi %d, %c255 : i64
    return %r : i64
  }

  // Rate in Hz of VIRTIO_SND_PCM_RATE_* index i (§5.14.6.6.2: 5512 ..
  // 384000), or -EINVAL.
  func.func @snd_pcm_rate_hz(%i: i64) -> i64 {
    %c14 = arith.constant 14 : i64
    %einval = arith.constant -22 : i64
    %rates = arith.constant dense<[5512, 8000, 11025, 16000, 22050, 32000, 44100, 48000, 64000, 88200, 96000, 176400, 192000, 384000]> : vector<14xi64>
    %known = arith.cmpi ult, %i, %c14 : i64
    cf.cond_br %known, ^get, ^ret(%einval : i64)
  ^get:
    %ii = arith.index_cast %i : i64 to index
    %v = vector.extract %rates[%ii] : i64 from vector<14xi64>
    cf.br ^ret(%v : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // VIRTIO_SND_PCM_RATE_* index of a rate in Hz, or -1.
  func.func private @rate_index(%hz: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    %m1 = arith.constant -1 : i64
    %r = scf.for %i = %c0 to %c14 step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %v = func.call @snd_pcm_rate_hz(%i) : (i64) -> i64
      %hit = arith.cmpi eq, %v, %hz : i64
      %none = arith.cmpi slt, %acc, %c0 : i64
      %take = arith.andi %hit, %none : i1
      %a = arith.select %take, %i, %acc : i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  // First stream of direction `dir` whose cached PCM_INFO accepts the
  // parameters; -ENODEV without such a stream, -EOPNOTSUPP when one exists
  // but supports none of them.
  func.func private @pick_stream(%dir: i64, %ch: i64, %fmt: i64, %ri: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %eopnotsupp = arith.constant -95 : i64
    %hlen = layout.size @snd_hdr
    %isz = layout.size @snd_pcm_info
    %n = func.call @snd_config(%c1) : (i64) -> i64
    %g = llvm.mlir.addressof @snd_pcm_resp : !llvm.ptr
    %resp = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %enodev) -> (i64) : i64 {
      // Item i follows the status word: its 8-byte fields are unaligned.
      %io = arith.muli %i, %isz : i64
      %base = arith.addi %io, %hlen : i64
      %item = llvm.getelementptr %resp[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %fp = layout.addr %item, @snd_pcm_info::@formats : !llvm.ptr
      %rp = layout.addr %item, @snd_pcm_info::@rates : !llvm.ptr
      %formats = llvm.load %fp {alignment = 1 : i64} : !llvm.ptr -> i64
      %rates = llvm.load %rp {alignment = 1 : i64} : !llvm.ptr -> i64
      %d8 = layout.load %item, @snd_pcm_info::@direction : !llvm.ptr -> i8
      %cmin8 = layout.load %item, @snd_pcm_info::@channels_min : !llvm.ptr -> i8
      %cmax8 = layout.load %item, @snd_pcm_info::@channels_max : !llvm.ptr -> i8
      %d = arith.extui %d8 : i8 to i64
      %cmin = arith.extui %cmin8 : i8 to i64
      %cmax = arith.extui %cmax8 : i8 to i64
      %fb = arith.shrui %formats, %fmt : i64
      %fbit = arith.andi %fb, %c1 : i64
      %rb = arith.shrui %rates, %ri : i64
      %rbit = arith.andi %rb, %c1 : i64
      %fok = arith.cmpi ne, %fbit, %c0 : i64
      %rok = arith.cmpi ne, %rbit, %c0 : i64
      %chlo = arith.cmpi uge, %ch, %cmin : i64
      %chhi = arith.cmpi ule, %ch, %cmax : i64
      %a0 = arith.andi %fok, %rok : i1
      %a1 = arith.andi %chlo, %chhi : i1
      %fits = arith.andi %a0, %a1 : i1
      %isdir = arith.cmpi eq, %d, %dir : i64
      %found = arith.cmpi sge, %acc, %c0 : i64
      %take = arith.andi %isdir, %fits : i1
      %cand = arith.select %take, %i, %eopnotsupp : i64
      %seen = arith.select %isdir, %cand, %acc : i64
      %better = arith.cmpi eq, %acc, %enodev : i64
      %upd = arith.ori %better, %take : i1
      %next0 = arith.select %upd, %seen, %acc : i64
      %next = arith.select %found, %acc, %next0 : i64
      scf.yield %next : i64
    }
    return %r : i64
  }

  // Frees a stream's period buffers and the stream.
  func.func private @stream_free(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %s, @snd_stream::@periods : !llvm.ptr -> i64
    %slots = layout.load %s, @snd_stream::@slots : !llvm.ptr -> !llvm.ptr
    %ns_z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %slots, %ns_z : !llvm.ptr
    scf.if %ns {
    } else {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %slot = func.call @slot_at(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %d = layout.load %slot, @snd_slot::@data : !llvm.ptr -> !llvm.ptr
        %nd_z = llvm.mlir.zero : !llvm.ptr
        %nd = llvm.icmp "eq" %d, %nd_z : !llvm.ptr
        scf.if %nd {
        } else {
          llvm.call @free(%d) : (!llvm.ptr) -> ()
        }
      }
      llvm.call @free(%slots) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return
  }

  // Common open: claims the direction's stream global, sets the
  // parameters (`periods` periods of 20 ms) and prepares the stream.
  func.func private @stream_open(%g: !llvm.ptr, %dir: i64, %hz: i64, %ch: i64, %fmt: i64, %periods: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c50 = arith.constant 50 : i64
    %c255 = arith.constant 255 : i64
    %prepare = arith.constant 258 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %avail = func.call @snd_available() : () -> i1
    cf.cond_br %avail, ^args, ^nodev
  ^args:
    %sb = func.call @format_bytes(%fmt) : (i64) -> i64
    %ri = func.call @rate_index(%hz) : (i64) -> i64
    %nofmt = arith.cmpi eq, %sb, %c0 : i64
    %norate = arith.cmpi slt, %ri, %c0 : i64
    %noch = arith.cmpi eq, %ch, %c0 : i64
    %bigch = arith.cmpi ugt, %ch, %c255 : i64
    %bad0 = arith.ori %nofmt, %norate : i1
    %bad1 = arith.ori %noch, %bigch : i1
    %bad = arith.ori %bad0, %bad1 : i1
    cf.cond_br %bad, ^inval, ^pick
  ^pick:
    %sid = func.call @pick_stream(%dir, %ch, %fmt, %ri) : (i64, i64, i64, i64) -> i64
    %nos = arith.cmpi slt, %sid, %c0 : i64
    cf.cond_br %nos, ^ret(%sid : i64), ^alloc
  ^alloc:
    %fb = arith.muli %sb, %ch : i64
    %pf0 = arith.divui %hz, %c50 : i64
    %pf1 = arith.cmpi eq, %pf0, %c0 : i64
    %pf = arith.select %pf1, %c1, %pf0 : i64
    %period = arith.muli %pf, %fb : i64
    %ssz = layout.size @snd_stream
    %s = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %ns_z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %ns_z : !llvm.ptr
    cf.cond_br %ns, ^ret(%enomem : i64), ^slots
  ^slots:
    %slsz = layout.size @snd_slot
    %sl = arith.muli %periods, %slsz : i64
    %slots = llvm.call @alloc_zeroed(%sl) : (i64) -> !llvm.ptr
    layout.store %sid, %s, @snd_stream::@sid : i64, !llvm.ptr
    layout.store %dir, %s, @snd_stream::@dir : i64, !llvm.ptr
    layout.store %fb, %s, @snd_stream::@frame_bytes : i64, !llvm.ptr
    layout.store %period, %s, @snd_stream::@period : i64, !llvm.ptr
    layout.store %periods, %s, @snd_stream::@periods : i64, !llvm.ptr
    layout.store %slots, %s, @snd_stream::@slots : !llvm.ptr, !llvm.ptr
    layout.store %fmt, %s, @snd_stream::@fmt : i64, !llvm.ptr
    %out = arith.cmpi eq, %dir, %c0 : i64
    scf.if %out {
      %gs = layout.addr %s, @snd_stream::@gain : !llvm.ptr
      llvm.call @au_gain_init(%gs, %hz) : (!llvm.ptr, i64) -> ()
    }
    %gt = llvm.mlir.addressof @snd_txq : !llvm.ptr
    %gr = llvm.mlir.addressof @snd_rxq : !llvm.ptr
    %gq = arith.select %out, %gt, %gr : !llvm.ptr
    %q = func.call @loadg(%gq) : (!llvm.ptr) -> !llvm.ptr
    layout.store %q, %s, @snd_stream::@q : !llvm.ptr, !llvm.ptr
    %nsl_z = llvm.mlir.zero : !llvm.ptr
    %nsl = llvm.icmp "eq" %slots, %nsl_z : !llvm.ptr
    cf.cond_br %nsl, ^free(%enomem : i64), ^data
  ^data:
    %stlen = layout.size @snd_pcm_status
    %dlen = arith.addi %period, %stlen : i64
    %missing = scf.for %i = %c0 to %periods step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %slot = func.call @slot_at(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %d = llvm.call @alloc_zeroed(%dlen) : (i64) -> !llvm.ptr
      layout.store %d, %slot, @snd_slot::@data : !llvm.ptr, !llvm.ptr
      %nd_z = llvm.mlir.zero : !llvm.ptr
      %nd = llvm.icmp "eq" %d, %nd_z : !llvm.ptr
      %inc = arith.select %nd, %c1, %c0 : i64
      %a = arith.addi %acc, %inc : i64
      scf.yield %a : i64
    }
    %anymiss = arith.cmpi ne, %missing, %c0 : i64
    cf.cond_br %anymiss, ^free(%enomem : i64), ^claim
  ^claim:
    %x = llvm.cmpxchg %g, %null, %s acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %won = llvm.extractvalue %x[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %won, ^params, ^free(%ebusy : i64)
  ^params:
    func.call @post_events() : () -> ()
    %buf = arith.muli %period, %periods : i64
    %st = func.call @snd_pcm_set_params(%sid, %buf, %period, %ch, %fmt, %ri) : (i64, i64, i64, i64, i64, i64) -> i64
    %e1 = func.call @snd_status(%st) : (i64) -> i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    cf.cond_br %ok1, ^prep, ^unclaim(%e1 : i64)
  ^prep:
    %st2 = func.call @snd_pcm_cmd(%prepare, %sid) : (i64, i64) -> i64
    %e2 = func.call @snd_status(%st2) : (i64) -> i64
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    cf.cond_br %ok2, ^ret(%c0 : i64), ^unclaim(%e2 : i64)
  ^unclaim(%ue: i64):
    llvm.store %null, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    cf.br ^free(%ue : i64)
  ^free(%fe: i64):
    func.call @stream_free(%s) : (!llvm.ptr) -> ()
    cf.br ^ret(%fe : i64)
  ^ret(%r: i64):
    return %r : i64
  ^inval:
    return %einval : i64
  ^nodev:
    return %enodev : i64
  }

  // PCM_START once; 0 or err.
  func.func private @stream_start(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %start = arith.constant 260 : i64
    %st0 = layout.load %s, @snd_stream::@started : !llvm.ptr -> i64
    %running = arith.cmpi ne, %st0, %c0 : i64
    cf.cond_br %running, ^ret(%c0 : i64), ^go
  ^go:
    %sid = layout.load %s, @snd_stream::@sid : !llvm.ptr -> i64
    %st = func.call @snd_pcm_cmd(%start, %sid) : (i64, i64) -> i64
    %e = func.call @snd_status(%st) : (i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %dir = layout.load %s, @snd_stream::@dir : !llvm.ptr -> i64
    %play = arith.cmpi eq, %dir, %c0 : i64
    %pstart = arith.andi %ok, %play : i1
    scf.if %ok {
      layout.store %c1, %s, @snd_stream::@started : i64, !llvm.ptr
    }
    scf.if %pstart {
      %c4 = arith.constant 4 : i64
      %c7 = arith.constant 7 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      func.call @pst_set(%c4, %now) : (i64, i64) -> ()
      func.call @pst_set(%c7, %c1) : (i64, i64) -> ()
    }
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Waits for the oldest queued playback period (up to the buffer time +
  // 1 s) and checks its status.
  func.func private @play_collect(%s: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %second = arith.constant 1000000000 : i64
    %true = arith.constant true
    %n = layout.load %s, @snd_stream::@periods : !llvm.ptr -> i64
    %pns = func.call @pst_get(%c5) : (i64) -> i64
    %buffer_time = arith.muli %n, %pns : i64
    %head = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
    %slot = func.call @slot_at(%s, %head) : (!llvm.ptr, i64) -> !llvm.ptr
    %q = layout.load %s, @snd_stream::@q : !llvm.ptr -> !llvm.ptr
    %tmo = arith.addi %second, %buffer_time : i64
    %len = func.call @slot_wait(%q, %slot, %tmo, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
    %r = func.call @slot_result(%s, %slot, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %h1 = arith.addi %head, %c1 : i64
    layout.store %h1, %s, @snd_stream::@head : i64, !llvm.ptr
    %bad = arith.cmpi slt, %r, %c0 : i64
    scf.if %bad {
      layout.store %r, %s, @snd_stream::@failed : i64, !llvm.ptr
    }
    %e = arith.select %bad, %r, %c0 : i64
    return %e : i64
  }

  // Statistics restart with the stream; nothing is queued yet.
  func.func @snd_play_open(%hz: i64, %ch: i64, %fmt: i64, %periods: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %max = layout.constant @SND_PLAY_MAX_PERIODS
    %lo = arith.cmpi slt, %periods, %c2 : i64
    %hi = arith.cmpi sgt, %periods, %max : i64
    %bad = arith.ori %lo, %hi : i1
    cf.cond_br %bad, ^inval, ^open
  ^inval:
    return %einval : i64
  ^open:
    %g = llvm.mlir.addressof @snd_play_s : !llvm.ptr
    %r = func.call @stream_open(%g, %c0, %hz, %ch, %fmt, %periods) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %c1 = arith.constant 1 : i64
      %c5 = arith.constant 5 : i64
      %c8 = arith.constant 8 : i64
      %c50 = arith.constant 50 : i64
      %sec = arith.constant 1000000000 : i64
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        func.call @pst_set(%k, %c0) : (i64, i64) -> ()
      }
      %pf0 = arith.divui %hz, %c50 : i64
      %pf = arith.maxui %pf0, %c1 : i64
      %pns0 = arith.muli %pf, %sec : i64
      %pns = arith.divui %pns0, %hz : i64
      func.call @pst_set(%c5, %pns) : (i64, i64) -> ()
    }
    return %r : i64
  }

  // Collects every completed period at the head without waiting and
  // returns the whole periods a write can fill without blocking.
  func.func @snd_play_free() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %g = llvm.mlir.addressof @snd_play_s : !llvm.ptr
    %s = func.call @loadg(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns_z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %ns_z : !llvm.ptr
    cf.cond_br %ns, ^ret(%einval : i64), ^reap
  ^reap:
    %q = layout.load %s, @snd_stream::@q : !llvm.ptr -> !llvm.ptr
    %reaped = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    %err = scf.while (%e = %c0) : (i64) -> i64 {
      %head = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
      %tail = layout.load %s, @snd_stream::@tail : !llvm.ptr -> i64
      %any = arith.cmpi ult, %head, %tail : i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %any, %clean : i1
      %done = scf.if %go -> (i1) {
        %slot = func.call @slot_at(%s, %head) : (!llvm.ptr, i64) -> !llvm.ptr
        %sw = layout.addr %slot, @snd_slot::@waiter : !llvm.ptr
        %d = layout.load %sw, @vq_waiter::@done atomic acquire : !llvm.ptr -> i64
        %fin = arith.cmpi ne, %d, %c0 : i64
        scf.yield %fin : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      scf.condition(%done) %e : i64
    } do {
    ^bb0(%e1: i64):
      %head = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
      %slot = func.call @slot_at(%s, %head) : (!llvm.ptr, i64) -> !llvm.ptr
      %sw = layout.addr %slot, @snd_slot::@waiter : !llvm.ptr
      %len = layout.load %sw, @vq_waiter::@result atomic acquire : !llvm.ptr -> i64
      %r = func.call @slot_result(%s, %slot, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %h1 = arith.addi %head, %c1 : i64
      layout.store %h1, %s, @snd_stream::@head : i64, !llvm.ptr
      %bad = arith.cmpi slt, %r, %c0 : i64
      scf.if %bad {
        layout.store %r, %s, @snd_stream::@failed : i64, !llvm.ptr
      }
      %e2 = arith.select %bad, %r, %c0 : i64
      scf.yield %e2 : i64
    }
    %failed = layout.load %s, @snd_stream::@failed : !llvm.ptr -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    cf.cond_br %isf, ^ret(%failed : i64), ^count
  ^count:
    %n = layout.load %s, @snd_stream::@periods : !llvm.ptr -> i64
    %head2 = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
    %tail2 = layout.load %s, @snd_stream::@tail : !llvm.ptr -> i64
    %off = layout.load %s, @snd_stream::@off : !llvm.ptr -> i64
    %queued = arith.subi %tail2, %head2 : i64
    %part = arith.cmpi ne, %off, %c0 : i64
    %pb = arith.select %part, %c1, %c0 : i64
    %used = arith.addi %queued, %pb : i64
    %free = arith.subi %n, %used : i64
    cf.br ^ret(%free : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @snd_play_stat(%k: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %known = arith.cmpi ult, %k, %c5 : i64
    cf.cond_br %known, ^get, ^bad
  ^get:
    %v = func.call @pst_get(%k) : (i64) -> i64
    return %v : i64
  ^bad:
    return %einval : i64
  }

  // Copies frames into a playback period through the master gain.
  func.func private @gain_copy(%s: !llvm.ptr, %dst: !llvm.ptr, %src: !llvm.ptr, %frames: i64) {
    %fmt = layout.load %s, @snd_stream::@fmt : !llvm.ptr -> i64
    %fb = layout.load %s, @snd_stream::@frame_bytes : !llvm.ptr -> i64
    %sb = func.call @format_bytes(%fmt) : (i64) -> i64
    %ch = arith.divui %fb, %sb : i64
    %g = layout.addr %s, @snd_stream::@gain : !llvm.ptr
    llvm.call @au_gain_copy(%g, %fmt, %dst, %src, %frames, %ch) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @snd_play_write(%buf: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %g = llvm.mlir.addressof @snd_play_s : !llvm.ptr
    %s = func.call @loadg(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns_z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %ns_z : !llvm.ptr
    cf.cond_br %ns, ^ret(%einval : i64), ^state
  ^state:
    %failed = layout.load %s, @snd_stream::@failed : !llvm.ptr -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    cf.cond_br %isf, ^ret(%failed : i64), ^go
  ^go:
    %fb = layout.load %s, @snd_stream::@frame_bytes : !llvm.ptr -> i64
    %period = layout.load %s, @snd_stream::@period : !llvm.ptr -> i64
    %n = layout.load %s, @snd_stream::@periods : !llvm.ptr -> i64
    %bytes = arith.muli %frames, %fb : i64
    %wrote, %res = scf.while (%done = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %done, %bytes : i64
      %clean = arith.cmpi eq, %err, %c0 : i64
      %cont = arith.andi %more, %clean : i1
      scf.condition(%cont) %done, %err : i64, i64
    } do {
    ^bb0(%d: i64, %e0: i64):
      %head = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
      %tail = layout.load %s, @snd_stream::@tail : !llvm.ptr -> i64
      %off = layout.load %s, @snd_stream::@off : !llvm.ptr -> i64
      %queued = arith.subi %tail, %head : i64
      %full = arith.cmpi eq, %queued, %n : i64
      %fresh = arith.cmpi eq, %off, %c0 : i64
      %block = arith.andi %full, %fresh : i1
      %w = scf.if %block -> (i64) {
        %sr = func.call @stream_start(%s) : (!llvm.ptr) -> i64
        %sok = arith.cmpi eq, %sr, %c0 : i64
        %cr = scf.if %sok -> (i64) {
          %x = func.call @play_collect(%s) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %sr : i64
        }
        scf.yield %cr : i64
      } else {
        scf.yield %c0 : i64
      }
      %wok = arith.cmpi eq, %w, %c0 : i64
      %nd, %ne = scf.if %wok -> (i64, i64) {
        %slot = func.call @slot_at(%s, %tail) : (!llvm.ptr, i64) -> !llvm.ptr
        %data = layout.load %slot, @snd_slot::@data : !llvm.ptr -> !llvm.ptr
        %room = arith.subi %period, %off : i64
        %left = arith.subi %bytes, %d : i64
        %lt = arith.cmpi ult, %left, %room : i64
        %chunk = arith.select %lt, %left, %room : i64
        %dst = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %src = llvm.getelementptr %buf[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        // The master gain rides on this copy (media/volume.mlir; a
        // memcpy at unity).  Chunks are whole frames: the period and
        // every offset are multiples of the frame.
        %nfr = arith.divui %chunk, %fb : i64
        func.call @gain_copy(%s, %dst, %src, %nfr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        %off1 = arith.addi %off, %chunk : i64
        %d1 = arith.addi %d, %chunk : i64
        %whole = arith.cmpi eq, %off1, %period : i64
        %se = scf.if %whole -> (i64) {
          %sb = func.call @slot_submit(%s, %slot, %period) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %subok = arith.cmpi eq, %sb, %c0 : i64
          %st = scf.if %subok -> (i64) {
            %t1 = arith.addi %tail, %c1 : i64
            layout.store %t1, %s, @snd_stream::@tail : i64, !llvm.ptr
            layout.store %c0, %s, @snd_stream::@off : i64, !llvm.ptr
            %h1 = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
            %q1 = arith.subi %t1, %h1 : i64
            %filled = arith.cmpi eq, %q1, %n : i64
            %sr = scf.if %filled -> (i64) {
              %x = func.call @stream_start(%s) : (!llvm.ptr) -> i64
              scf.yield %x : i64
            } else {
              scf.yield %c0 : i64
            }
            scf.yield %sr : i64
          } else {
            scf.yield %sb : i64
          }
          scf.yield %st : i64
        } else {
          layout.store %off1, %s, @snd_stream::@off : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %d1, %se : i64, i64
      } else {
        scf.yield %d, %w : i64, i64
      }
      scf.yield %nd, %ne : i64, i64
    }
    cf.br ^ret(%res : i64)
  ^ret(%r: i64):
    %neg = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %neg, ^out(%r : i64), ^frames
  ^frames:
    cf.br ^out(%frames : i64)
  ^out(%x: i64):
    return %x : i64
  }

  // STOP (when started) and RELEASE; the first error.
  func.func private @stream_stop_release(%s: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    // A stream of a removed device (its queue is no longer the
    // direction's published one) has nothing left to stop.
    %q = layout.load %s, @snd_stream::@q : !llvm.ptr -> !llvm.ptr
    %dir = layout.load %s, @snd_stream::@dir : !llvm.ptr -> i64
    %in = arith.cmpi eq, %dir, %c1 : i64
    %gt = llvm.mlir.addressof @snd_txq : !llvm.ptr
    %gr = llvm.mlir.addressof @snd_rxq : !llvm.ptr
    %g = llvm.select %in, %gr, %gt : i1, !llvm.ptr
    %cur = func.call @loadg(%g) : (!llvm.ptr) -> !llvm.ptr
    %live = llvm.icmp "eq" %cur, %q : !llvm.ptr
    %r = scf.if %live -> (i64) {
      %x = func.call @stream_stop_release_in(%s) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  func.func private @stream_stop_release_in(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %stop = arith.constant 261 : i64
    %release = arith.constant 259 : i64
    %sid = layout.load %s, @snd_stream::@sid : !llvm.ptr -> i64
    %started = layout.load %s, @snd_stream::@started : !llvm.ptr -> i64
    %on = arith.cmpi ne, %started, %c0 : i64
    %e1 = scf.if %on -> (i64) {
      %st = func.call @snd_pcm_cmd(%stop, %sid) : (i64, i64) -> i64
      %e = func.call @snd_status(%st) : (i64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %st2 = func.call @snd_pcm_cmd(%release, %sid) : (i64, i64) -> i64
    %e2 = func.call @snd_status(%st2) : (i64) -> i64
    %first = arith.cmpi ne, %e1, %c0 : i64
    %r = arith.select %first, %e1, %e2 : i64
    return %r : i64
  }

  func.func @snd_play_close() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @snd_play_s : !llvm.ptr
    %s = func.call @loadg(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns_z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %ns_z : !llvm.ptr
    cf.cond_br %ns, ^inval, ^tail
  ^inval:
    return %einval : i64
  ^tail:
    // The drain empties the queue on purpose: no underruns from here on.
    %c6 = arith.constant 6 : i64
    func.call @pst_set(%c6, %c1) : (i64, i64) -> ()
    // The partial last period.
    %off = layout.load %s, @snd_stream::@off : !llvm.ptr -> i64
    %fail0 = layout.load %s, @snd_stream::@failed : !llvm.ptr -> i64
    %part = arith.cmpi ne, %off, %c0 : i64
    %clean0 = arith.cmpi eq, %fail0, %c0 : i64
    %flush = arith.andi %part, %clean0 : i1
    %e0 = scf.if %flush -> (i64) {
      %tail = layout.load %s, @snd_stream::@tail : !llvm.ptr -> i64
      %slot = func.call @slot_at(%s, %tail) : (!llvm.ptr, i64) -> !llvm.ptr
      %sb = func.call @slot_submit(%s, %slot, %off) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %sb, %c0 : i64
      scf.if %ok {
        %t1 = arith.addi %tail, %c1 : i64
        layout.store %t1, %s, @snd_stream::@tail : i64, !llvm.ptr
      }
      scf.yield %sb : i64
    } else {
      scf.yield %fail0 : i64
    }
    layout.store %c0, %s, @snd_stream::@off : i64, !llvm.ptr
    %head0 = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
    %tail0 = layout.load %s, @snd_stream::@tail : !llvm.ptr -> i64
    %any = arith.cmpi ult, %head0, %tail0 : i64
    %e1 = scf.if %any -> (i64) {
      %x = func.call @stream_start(%s) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    // Every queued period completes (played, or failed by a reset).
    %e2 = scf.while (%acc = %c0) : (i64) -> i64 {
      %h = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
      %t = layout.load %s, @snd_stream::@tail : !llvm.ptr -> i64
      %more = arith.cmpi ult, %h, %t : i64
      scf.condition(%more) %acc : i64
    } do {
    ^bb0(%a: i64):
      %x = func.call @play_collect(%s) : (!llvm.ptr) -> i64
      %first = arith.cmpi ne, %a, %c0 : i64
      %n = arith.select %first, %a, %x : i64
      scf.yield %n : i64
    }
    %e3 = func.call @stream_stop_release(%s) : (!llvm.ptr) -> i64
    llvm.store %null, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    func.call @stream_free(%s) : (!llvm.ptr) -> ()
    %b0 = arith.cmpi ne, %e0, %c0 : i64
    %b1 = arith.cmpi ne, %e1, %c0 : i64
    %b2 = arith.cmpi ne, %e2, %c0 : i64
    %r2 = arith.select %b2, %e2, %e3 : i64
    %r1 = arith.select %b1, %e1, %r2 : i64
    %r = arith.select %b0, %e0, %r1 : i64
    return %r : i64
  }

  func.func @snd_capture_open(%hz: i64, %ch: i64, %fmt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %g = llvm.mlir.addressof @snd_cap_s : !llvm.ptr
    %r = func.call @stream_open(%g, %c1, %hz, %ch, %fmt, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^queue, ^ret(%r : i64)
  ^queue:
    %s = func.call @loadg(%g) : (!llvm.ptr) -> !llvm.ptr
    %n = layout.load %s, @snd_stream::@periods : !llvm.ptr -> i64
    %period = layout.load %s, @snd_stream::@period : !llvm.ptr -> i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %clean = arith.cmpi eq, %acc, %c0 : i64
      %x = scf.if %clean -> (i64) {
        %slot = func.call @slot_at(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %sb = func.call @slot_submit(%s, %slot, %period) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %sok = arith.cmpi eq, %sb, %c0 : i64
        scf.if %sok {
          %t1 = arith.addi %i, %c1 : i64
          layout.store %t1, %s, @snd_stream::@tail : i64, !llvm.ptr
        }
        scf.yield %sb : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %x : i64
    }
    %qok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %qok, ^start, ^undo(%e : i64)
  ^start:
    %sr = func.call @stream_start(%s) : (!llvm.ptr) -> i64
    %sok2 = arith.cmpi eq, %sr, %c0 : i64
    cf.cond_br %sok2, ^ret(%c0 : i64), ^undo(%sr : i64)
  ^undo(%ue: i64):
    %ce = func.call @snd_capture_close() : () -> i64
    cf.br ^ret(%ue : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Collects the head capture period: 0 when it holds data now, 1 when
  // the read should end without error, or err.  Blocks (up to timeout)
  // only when nothing was copied yet (`first`).
  func.func private @cap_collect(%s: !llvm.ptr, %slot: !llvm.ptr, %first: i1, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %eio = arith.constant -5 : i64
    %etimedout = arith.constant -110 : i64
    %false = arith.constant false
    %sw = layout.addr %slot, @snd_slot::@waiter : !llvm.ptr
    %cur = layout.load %sw, @vq_waiter::@result atomic acquire : !llvm.ptr -> i64
    %ready = arith.cmpi ne, %cur, %pending : i64
    %try = arith.ori %ready, %first : i1
    cf.cond_br %try, ^wait, ^ret(%c1 : i64)
  ^wait:
    %q = layout.load %s, @snd_stream::@q : !llvm.ptr -> !llvm.ptr
    %len = func.call @slot_wait(%q, %slot, %timeout, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
    %tmo = arith.cmpi eq, %len, %pending : i64
    cf.cond_br %tmo, ^ret(%etimedout : i64), ^result
  ^result:
    %nb = func.call @slot_result(%s, %slot, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    // A period returned without data while the stream runs is an error.
    %empty = arith.cmpi eq, %nb, %c0 : i64
    %nb1 = arith.select %empty, %eio, %nb : i64
    %bad = arith.cmpi slt, %nb1, %c0 : i64
    cf.cond_br %bad, ^failed(%nb1 : i64), ^hold
  ^hold:
    layout.store %nb1, %s, @snd_stream::@held : i64, !llvm.ptr
    layout.store %c1, %s, @snd_stream::@collected : i64, !llvm.ptr
    layout.store %c0, %s, @snd_stream::@off : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^failed(%e: i64):
    layout.store %e, %s, @snd_stream::@failed : i64, !llvm.ptr
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Copies up to `left` bytes from the held head period to dst; a drained
  // period is queued again.  (bytes copied, 0 or the re-queue error).
  func.func private @cap_take(%s: !llvm.ptr, %slot: !llvm.ptr, %dst: !llvm.ptr, %left: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %avail = layout.load %s, @snd_stream::@held : !llvm.ptr -> i64
    %off = layout.load %s, @snd_stream::@off : !llvm.ptr -> i64
    %data = layout.load %slot, @snd_slot::@data : !llvm.ptr -> !llvm.ptr
    %rest = arith.subi %avail, %off : i64
    %lt = arith.cmpi ult, %left, %rest : i64
    %chunk = arith.select %lt, %left, %rest : i64
    %src = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%dst, %src, %chunk) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %off1 = arith.addi %off, %chunk : i64
    layout.store %off1, %s, @snd_stream::@off : i64, !llvm.ptr
    %drained = arith.cmpi eq, %off1, %avail : i64
    cf.cond_br %drained, ^requeue, ^ret(%c0 : i64)
  ^requeue:
    layout.store %c0, %s, @snd_stream::@collected : i64, !llvm.ptr
    layout.store %c0, %s, @snd_stream::@off : i64, !llvm.ptr
    %head = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
    %h1 = arith.addi %head, %c1 : i64
    layout.store %h1, %s, @snd_stream::@head : i64, !llvm.ptr
    %period = layout.load %s, @snd_stream::@period : !llvm.ptr -> i64
    %sb = func.call @slot_submit(%s, %slot, %period) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sok = arith.cmpi eq, %sb, %c0 : i64
    cf.cond_br %sok, ^queued, ^failed
  ^queued:
    %tail = layout.load %s, @snd_stream::@tail : !llvm.ptr -> i64
    %t1 = arith.addi %tail, %c1 : i64
    layout.store %t1, %s, @snd_stream::@tail : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^failed:
    layout.store %sb, %s, @snd_stream::@failed : i64, !llvm.ptr
    cf.br ^ret(%sb : i64)
  ^ret(%e: i64):
    return %chunk, %e : i64, i64
  }

  // Reads whole frames: blocks (up to timeout) for the first period, then
  // takes what has completed already.  Errors after some data was copied
  // are kept in the stream and returned by the next call.
  func.func @snd_capture_read(%buf: !llvm.ptr, %frames: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %g = llvm.mlir.addressof @snd_cap_s : !llvm.ptr
    %s = func.call @loadg(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns_z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %ns_z : !llvm.ptr
    cf.cond_br %ns, ^ret(%einval : i64), ^state
  ^state:
    %failed = layout.load %s, @snd_stream::@failed : !llvm.ptr -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    cf.cond_br %isf, ^ret(%failed : i64), ^go
  ^go:
    %fb = layout.load %s, @snd_stream::@frame_bytes : !llvm.ptr -> i64
    %want = arith.muli %frames, %fb : i64
    // Loop state: bytes copied, status (0 go on, 1 stop, <0 error).
    %got, %st = scf.while (%d = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %d, %want : i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %cont = arith.andi %more, %clean : i1
      scf.condition(%cont) %d, %e : i64, i64
    } do {
    ^bb0(%d: i64, %e0: i64):
      %head = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
      %slot = func.call @slot_at(%s, %head) : (!llvm.ptr, i64) -> !llvm.ptr
      %have = layout.load %s, @snd_stream::@collected : !llvm.ptr -> i64
      %need = arith.cmpi eq, %have, %c0 : i64
      %first = arith.cmpi eq, %d, %c0 : i64
      %ce = scf.if %need -> (i64) {
        %x = func.call @cap_collect(%s, %slot, %first, %timeout) : (!llvm.ptr, !llvm.ptr, i1, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %held = arith.cmpi eq, %ce, %c0 : i64
      %nd, %ne = scf.if %held -> (i64, i64) {
        %dst = llvm.getelementptr %buf[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %left = arith.subi %want, %d : i64
        %n, %te = func.call @cap_take(%s, %slot, %dst, %left) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
        %d1 = arith.addi %d, %n : i64
        scf.yield %d1, %te : i64, i64
      } else {
        scf.yield %d, %ce : i64, i64
      }
      scf.yield %nd, %ne : i64, i64
    }
    %some = arith.cmpi ne, %got, %c0 : i64
    %fr = arith.divui %got, %fb : i64
    %neg = arith.cmpi slt, %st, %c0 : i64
    %r0 = arith.select %neg, %st, %fr : i64
    %r = arith.select %some, %fr, %r0 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @snd_capture_close() -> i64 {
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %second = arith.constant 1000000000 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @snd_cap_s : !llvm.ptr
    %s = func.call @loadg(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns_z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %ns_z : !llvm.ptr
    cf.cond_br %ns, ^inval, ^go
  ^inval:
    return %einval : i64
  ^go:
    // RELEASE returns every queued capture period (§5.14.6.6.5.1).
    %e1 = func.call @stream_stop_release(%s) : (!llvm.ptr) -> i64
    %q = layout.load %s, @snd_stream::@q : !llvm.ptr -> !llvm.ptr
    %head = layout.load %s, @snd_stream::@head : !llvm.ptr -> i64
    %have = layout.load %s, @snd_stream::@collected : !llvm.ptr -> i64
    %tail = layout.load %s, @snd_stream::@tail : !llvm.ptr -> i64
    %from = arith.addi %head, %have : i64
    scf.for %i = %from to %tail step %c1 : i64 {
      %slot = func.call @slot_at(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %len = func.call @slot_wait(%q, %slot, %second, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
    }
    llvm.store %null, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    func.call @stream_free(%s) : (!llvm.ptr) -> ()
    return %e1 : i64
  }

  //===-- probe ---------------------------------------------------------===//

  func.func private @setup(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %jack_info = arith.constant 1 : i64
    %pcm_info = arith.constant 256 : i64
    %chmap_info = arith.constant 512 : i64
    // Config (@snd_cfg, §5.14.4).
    %oj = layout.offset @snd_cfg::@jacks
    %os = layout.offset @snd_cfg::@streams
    %oc = layout.offset @snd_cfg::@chmaps
    %jacks = llvm.call @virtio_cfg_read32(%dev, %oj) : (!llvm.ptr, i64) -> i64
    %streams = llvm.call @virtio_cfg_read32(%dev, %os) : (!llvm.ptr, i64) -> i64
    %chmaps = llvm.call @virtio_cfg_read32(%dev, %oc) : (!llvm.ptr, i64) -> i64
    %cfg = llvm.mlir.addressof @snd_cfg : !llvm.ptr
    %p0 = llvm.getelementptr %cfg[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %cfg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %cfg[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %jacks, %p0 : i64, !llvm.ptr
    llvm.store %streams, %p1 : i64, !llvm.ptr
    llvm.store %chmaps, %p2 : i64, !llvm.ptr
    // controls exists only with VIRTIO_SND_F_CTLS (bit 0).
    %c1 = arith.constant 1 : i64
    %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
    %ctlsb = arith.andi %feat, %c1 : i64
    %ctls = arith.cmpi ne, %ctlsb, %c0 : i64
    %controls = scf.if %ctls -> (i64) {
      %ocl = layout.offset @snd_cfg::@controls
      %x = llvm.call @virtio_cfg_read32(%dev, %ocl) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %p3 = llvm.getelementptr %cfg[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %gp = llvm.mlir.addressof @snd_pcm_resp : !llvm.ptr
    %gpe = llvm.mlir.addressof @snd_pcm_err : !llvm.ptr
    %pisz = layout.size @snd_pcm_info
    %r1 = func.call @cache_query(%pcm_info, %streams, %pisz, %gp, %gpe) : (i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    cf.cond_br %ok1, ^pcmst, ^out(%r1 : i64)
  ^pcmst:
    %pe = llvm.load %gpe : !llvm.ptr -> i64
    %pok = arith.cmpi eq, %pe, %c0 : i64
    cf.cond_br %pok, ^jacks, ^out(%pe : i64)
  ^jacks:
    %hasj = arith.cmpi ne, %jacks, %c0 : i64
    %rj = scf.if %hasj -> (i64) {
      %gj = llvm.mlir.addressof @snd_jack_resp : !llvm.ptr
      %gje = llvm.mlir.addressof @snd_jack_err : !llvm.ptr
      %jisz = layout.size @snd_jack_info
      %x = func.call @cache_query(%jack_info, %jacks, %jisz, %gj, %gje) : (i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %je = llvm.load %gje : !llvm.ptr -> i64
      %jbad = arith.cmpi ne, %je, %c0 : i64
      scf.if %jbad {
        %m = llvm.mlir.addressof @msg_jack : !llvm.ptr
        func.call @print_err(%m, %je) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %okj = arith.cmpi eq, %rj, %c0 : i64
    cf.cond_br %okj, ^chmaps, ^out(%rj : i64)
  ^chmaps:
    %hasc = arith.cmpi ne, %chmaps, %c0 : i64
    %rc = scf.if %hasc -> (i64) {
      %gc = llvm.mlir.addressof @snd_chmap_resp : !llvm.ptr
      %gce = llvm.mlir.addressof @snd_chmap_err : !llvm.ptr
      %cisz = layout.size @snd_chmap_info
      %x = func.call @cache_query(%chmap_info, %chmaps, %cisz, %gc, %gce) : (i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %ce = llvm.load %gce : !llvm.ptr -> i64
      %cbad = arith.cmpi ne, %ce, %c0 : i64
      scf.if %cbad {
        %m = llvm.mlir.addressof @msg_chmap : !llvm.ptr
        func.call @print_err(%m, %ce) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %okc = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %okc, ^controls, ^out(%rc : i64)
  ^controls:
    // CTL_INFO of every control and the stale bitmap; the controls count
    // is published last (snd_config(3)), so readers see both set up.
    %hasctl = arith.cmpi ne, %controls, %c0 : i64
    %rk = scf.if %hasctl -> (i64) {
      %gk = llvm.mlir.addressof @snd_ctl_resp : !llvm.ptr
      %gke = llvm.mlir.addressof @snd_ctl_err : !llvm.ptr
      %kisz = layout.size @snd_ctl_info
      %ctl_info = arith.constant 768 : i64
      %x = func.call @cache_query(%ctl_info, %controls, %kisz, %gk, %gke) : (i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %c63 = arith.constant 63 : i64
      %c8 = arith.constant 8 : i64
      %c6 = arith.constant 6 : i64
      %w0 = arith.addi %controls, %c63 : i64
      %words = arith.shrui %w0, %c6 : i64
      %bytes = arith.muli %words, %c8 : i64
      %bm = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %nobm = llvm.icmp "eq" %bm, %z : !llvm.ptr
      %gs = llvm.mlir.addressof @snd_ctl_stale : !llvm.ptr
      llvm.store %bm, %gs atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %ke = llvm.load %gke : !llvm.ptr -> i64
      %kbad = arith.cmpi ne, %ke, %c0 : i64
      scf.if %kbad {
        %m = llvm.mlir.addressof @msg_ctl : !llvm.ptr
        func.call @print_err(%m, %ke) : (!llvm.ptr, i64) -> ()
      }
      %enomem = arith.constant -12 : i64
      %y = arith.select %nobm, %enomem, %x : i64
      scf.yield %y : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.store %controls, %p3 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %okk = arith.cmpi eq, %rk, %c0 : i64
    cf.cond_br %okk, ^events, ^out(%rk : i64)
  ^events:
    func.call @post_events() : () -> ()
    %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%streams) : (i64) -> ()
    %mc = llvm.mlir.addressof @msg_ctls : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%controls) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  func.func @snd_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gc = llvm.mlir.addressof @snd_ctrlq : !llvm.ptr
    %ge = llvm.mlir.addressof @snd_evq : !llvm.ptr
    %gt = llvm.mlir.addressof @snd_txq : !llvm.ptr
    %gr = llvm.mlir.addressof @snd_rxq : !llvm.ptr
    %gd = llvm.mlir.addressof @snd_dev : !llvm.ptr
    %old = func.call @loadg(%gc) : (!llvm.ptr) -> !llvm.ptr
    %free_z = llvm.mlir.zero : !llvm.ptr
    %free = llvm.icmp "eq" %old, %free_z : !llvm.ptr
    cf.cond_br %free, ^open, ^busy
  ^open:
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    // VIRTIO_SND_F_CTLS (0).
    %o = llvm.call @virtio_open(%pci, %c1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %opened = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %opened, ^queues, ^fail(%o : i64)
  ^queues:
    %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %evp = work.fn_addr @event_cb
    %xp = work.fn_addr @xfer_cb
    %tp = work.fn_addr @tx_cb
    %cq = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %eq = llvm.call @vq_create(%dev, %c1, %c0, %evp, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %tq = llvm.call @vq_create(%dev, %c2, %c0, %tp, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %rq = llvm.call @vq_create(%dev, %c3, %c0, %xp, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %n0_z = llvm.mlir.zero : !llvm.ptr
    %n0 = llvm.icmp "eq" %cq, %n0_z : !llvm.ptr
    %n1_z = llvm.mlir.zero : !llvm.ptr
    %n1 = llvm.icmp "eq" %eq, %n1_z : !llvm.ptr
    %n2_z = llvm.mlir.zero : !llvm.ptr
    %n2 = llvm.icmp "eq" %tq, %n2_z : !llvm.ptr
    %n3_z = llvm.mlir.zero : !llvm.ptr
    %n3 = llvm.icmp "eq" %rq, %n3_z : !llvm.ptr
    %a0 = arith.ori %n0, %n1 : i1
    %a1 = arith.ori %n2, %n3 : i1
    %noq = arith.ori %a0, %a1 : i1
    cf.cond_br %noq, ^close(%enomem : i64), ^ok
  ^ok:
    %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
    %dok = arith.cmpi eq, %d, %c0 : i64
    cf.cond_br %dok, ^publish, ^close(%d : i64)
  ^publish:
    llvm.store %dev, %gd {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %eq, %ge atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %tq, %gt atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %rq, %gr atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %cq, %gc atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %s = func.call @setup(%dev) : (!llvm.ptr) -> i64
    %sok = arith.cmpi eq, %s, %c0 : i64
    cf.cond_br %sok, ^done, ^unpublish(%s : i64)
  ^unpublish(%e: i64):
    llvm.store %null, %gc atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %null, %ge atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %null, %gt atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %null, %gr atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    cf.br ^close(%e : i64)
  ^close(%cerr: i64):
    llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
    cf.br ^fail(%cerr : i64)
  ^done:
    return %c0 : i64
  ^fail(%err: i64):
    %m = llvm.mlir.addressof @msg_fail : !llvm.ptr
    func.call @print_err(%m, %err) : (!llvm.ptr, i64) -> ()
    return %err : i64
  ^busy:
    return %ebusy : i64
  }

  func.func @snd_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @snd_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gc = llvm.mlir.addressof @snd_ctrlq : !llvm.ptr
      %ge = llvm.mlir.addressof @snd_evq : !llvm.ptr
      %gt = llvm.mlir.addressof @snd_txq : !llvm.ptr
      %gr = llvm.mlir.addressof @snd_rxq : !llvm.ptr
      llvm.store %null, %gc atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %ge atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gt atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gr atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @snd_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      %gcfg = llvm.mlir.addressof @snd_cfg : !llvm.ptr
      scf.for %k = %c0 to %c4 step %c1 : i64 {
        %pk = llvm.getelementptr %gcfg[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %c0, %pk atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      %gp = llvm.mlir.addressof @snd_pcm_resp : !llvm.ptr
      %gj = llvm.mlir.addressof @snd_jack_resp : !llvm.ptr
      %gm = llvm.mlir.addressof @snd_chmap_resp : !llvm.ptr
      %gk = llvm.mlir.addressof @snd_ctl_resp : !llvm.ptr
      %gs = llvm.mlir.addressof @snd_ctl_stale : !llvm.ptr
      func.call @drop(%gp) : (!llvm.ptr) -> ()
      func.call @drop(%gj) : (!llvm.ptr) -> ()
      func.call @drop(%gm) : (!llvm.ptr) -> ()
      func.call @drop(%gk) : (!llvm.ptr) -> ()
      func.call @drop(%gs) : (!llvm.ptr) -> ()
      // The event buffers came back with the close (idle again).
      %sg = llvm.mlir.addressof @snd_ev_state : !llvm.ptr
      %nev = layout.constant @SND_EVENTS
      scf.for %i = %c0 to %nev step %c1 : i64 {
        %sp = llvm.getelementptr %sg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        func.call @store_rel(%sp, %c0) : (!llvm.ptr, i64) -> ()
      }
      %gjo = llvm.mlir.addressof @snd_jacks_on : !llvm.ptr
      func.call @store_rel(%gjo, %c0) : (!llvm.ptr, i64) -> ()
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %m = llvm.mlir.addressof @msg_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  // Frees the buffer global g points to (if any) and clears g.
  func.func private @drop(%g: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %b = func.call @loadg(%g) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %b, %null : !llvm.ptr
    scf.if %has {
      llvm.call @free(%b) : (!llvm.ptr) -> ()
    }
    llvm.store %null, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    return
  }
}
