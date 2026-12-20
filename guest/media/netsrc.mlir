// Network audio source (spec 18.4: "a network stream may need a jitter
// buffer and clock-rate estimation"): RTP (RFC 3550) carrying L16 audio
// (RFC 3551 §4.5.11: 16-bit signed big-endian samples, interleaved, the
// RTP clock at the sampling rate), received on a UDP port into a jitter
// buffer that the playback chain (media/source.mlir) pulls on the
// player's deadline task.  The stream's rate and channels are the
// receiver's configuration, as an SDP rtpmap (RFC 4566) would give them:
// `play --net` uses L16/48000/2.
//
// Packets: version 2; the CSRC list, a header extension and padding are
// skipped; the first packet fixes the SSRC (others are dropped as bad); the
// payload must be a whole number of frames, at most @JB_SAMPLES samples.
// Sequence numbers and timestamps are extended to 64 bits against the
// highest received ones (RFC 3550 Appendix A.1: the 16-bit / 32-bit
// difference taken as signed).
//
// Jitter buffer (@rtp_jb, guest/layout/stream.mlir): @JB_SLOTS = 128 slots
// indexed by extended sequence number modulo 128, each holding one
// packet's samples as native S16 (5 ms packets give 640 ms of reordering
// range).  Insertion (the UDP receive callback, O(payload)): a packet
// older than the playout point is dropped as late, a sequence number
// already present as a duplicate, one 128 or more ahead as an overflow; a
// packet below the highest sequence number is counted as reordered and
// still placed in order.  Playout (jb_read, O(frames)) walks sequence
// numbers from the playout point: a present packet is copied out; a
// missing one with later packets present is lost and concealed for one
// packet duration, by repeating the previous packet the first time and
// with silence for further consecutive losses (packet repetition, C.
// Perkins, O. Hodson, V. Hardman, "A Survey of Packet Loss Recovery
// Techniques for Streaming Audio", IEEE Network 1998); an empty buffer is
// an underrun: silence, and playout pauses to rebuffer.  Adaptive playout
// delay: playback (re)starts once the buffered media (highest timestamp +
// its frames - playout timestamp) reaches
//   target = max(2 P, B + P + 4 J),   capped at 64 P,
// where P is the packet duration, B the frames of one read (the period
// the consumer takes at once) and J the interarrival jitter of RFC 3550
// §6.4.1 / A.8 (J += (|D| - J) / 16 over consecutive arrivals, in
// timestamp units), the mean-deviation playout rule of R. Ramjee, J.
// Kurose, D. Towsley, H. Schulzrinne, "Adaptive Playout Mechanisms for
// Packetized Audio Applications in Wide-Area Networks", INFOCOM 1994 with
// the jitter term at 4 deviations.  Buffer control: over windows of 50
// reads (1 s of 20 ms periods) the least buffered level is tracked.
//
// Sender clock estimation (@rtp_rate): network delay is one-sided
// queueing on top of a fixed path delay, so the estimator follows the
// packets that queued least, as in minimum filtering of one-way delays
// (V. Paxson, "On Calibrating Measurements of Packet Transit Times",
// SIGMETRICS 1998) and the lower-envelope skew estimate of S. B. Moon,
// P. Skelly, D. Towsley, "Estimation and Removal of Clock Skew from
// Network Delay Measurements", INFOCOM 1999.  Arrivals are grouped into
// 500 ms windows; each window keeps the (arrival time x in seconds,
// extended timestamp y) of its packet with the least transit x - y /
// nominal; the last @RATE_WINDOWS = 128 windows (64 s) are kept in a ring,
// and the estimate is the lower envelope of those minima and the current
// window's, arrival time over timestamp (media/drift.mlir skew_envelope:
// the edge of their lower convex hull spanning the mean timestamp, Moon et
// al.'s optimum): its slope is local seconds per sender tick, and the
// ratio 1 / (slope nominal) the sender clock relative to the local
// monotonic clock.  A start-up burst or a congested stretch delays most
// packets of a window but rarely all of them, so it barely moves a
// window's minimum; a stall that delays every packet of a window or two
// (the receiving vCPU or QEMU's network thread descheduled by the host)
// lifts those minima above the envelope, where they do not move it.  A
// least-squares fit over the minima tilted with them: audio-net's 8 s
// stream from a +300 ppm sender read -1661 ppm on a host stealing seconds
// per vCPU.  O(1) per packet, O(128) per estimate, 2 KiB of state (and
// 3 KiB of stack per estimate); the ring makes the estimate follow a
// slowly changing sender clock.
//
// API (errors are negative errno values):
//   rtp_rate_init(e, nominal_hz f64)       rtp_rate_update(e, ns, ts)
//   rtp_rate_ratio(e) -> f64   sender / local clock rate (1.0 before
//       two windows)
//   jb_new(rate_hz, channels) -> jb|null   jb_free(jb)
//   jb_put(jb, pkt, len, arrival_ns) -> 0 accepted | 1 duplicate | 2 late
//       | 3 overflow | -EINVAL malformed or foreign SSRC
//   jb_read(jb, out f32, frames) -> frames of stream audio (played or
//       concealed); the rest of out is silence
//   jb_stat(jb, k) -> received (0), lost (1), late (2), duplicate (3),
//       reordered (4), overflow (5), bad (6), concealed frames (7),
//       underrun frames (8), skipped frames (9), jitter J in timestamp
//       units (10), target delay in frames (11); -EINVAL for another k
//   jb_ratio(jb) -> f64      the sender clock estimate
//   jb_clock(jb) -> f64
//   netsrc_new(port, rate_hz, channels, out) -> 0|-ENOMEM|udp_bind err
//       *out = a source: a UDP socket bound to port whose receive
//       callback timestamps (monotonic_ns) and inserts every datagram
//   netsrc_read(src, out f32, frames) -> frames|-ENODATA   jb_read; the
//       stream has ended (-ENODATA) after 1 s without a packet once one
//       arrived, or 30 s without any
//   netsrc_clock(src) -> f64   jb_clock of its jitter buffer: the clock
//       fn the playback chain steers its resampler with (au_chain_steer)
//   netsrc_jb(src) -> jb     netsrc_free(src)   closes the socket, waits
//       for a grace period (no callback in flight), frees
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @synchronize_rcu()
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_set_callback(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @au_from_s16(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @skew_envelope(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> f64
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64

  //===-- clock estimator (@rtp_rate) -----------------------------------===//

  func.func @rtp_rate_init(%e: !llvm.ptr, %nominal: f64) {
    %z8 = arith.constant 0 : i8
    %m1 = arith.constant -1 : i64
    %sz = layout.size @rtp_rate
    %m = llvm.call @memset(%e, %z8, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %nominal, %e, @rtp_rate::@nominal : f64, !llvm.ptr
    layout.store %m1, %e, @rtp_rate::@win : i64, !llvm.ptr
    return
  }

  func.func @rtp_rate_update(%e: !llvm.ptr, %t: i64, %ts: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = arith.constant 1.0e-9 : f64
    %wns = arith.constant 500000000 : i64
    %n0 = layout.load %e, @rtp_rate::@n : !llvm.ptr -> i64
    %first = arith.cmpi eq, %n0, %c0 : i64
    scf.if %first {
      layout.store %t, %e, @rtp_rate::@x0 : i64, !llvm.ptr
      layout.store %ts, %e, @rtp_rate::@y0 : i64, !llvm.ptr
    }
    %n = arith.addi %n0, %c1 : i64
    layout.store %n, %e, @rtp_rate::@n : i64, !llvm.ptr
    %x0 = layout.load %e, @rtp_rate::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %e, @rtp_rate::@y0 : !llvm.ptr -> i64
    %dxi = arith.subi %t, %x0 : i64
    %dyi = arith.subi %ts, %y0 : i64
    %xf = arith.sitofp %dxi : i64 to f64
    %x = arith.mulf %xf, %ns : f64
    %y = arith.sitofp %dyi : i64 to f64
    %nom = layout.load %e, @rtp_rate::@nominal : !llvm.ptr -> f64
    %ys = arith.divf %y, %nom : f64
    %d = arith.subf %x, %ys : f64
    // Arrivals before the first one count in window 0.
    %dpos = arith.maxsi %dxi, %c0 : i64
    %w = arith.divsi %dpos, %wns : i64
    %win = layout.load %e, @rtp_rate::@win : !llvm.ptr -> i64
    %newer = arith.cmpi sgt, %w, %win : i64
    scf.if %newer {
      // Close the current window (none before the first packet).
      %had = arith.cmpi sge, %win, %c0 : i64
      scf.if %had {
        %cap = layout.constant @RATE_WINDOWS
        %head = layout.load %e, @rtp_rate::@head : !llvm.ptr -> i64
        %cnt = layout.load %e, @rtp_rate::@count : !llvm.ptr -> i64
        %cx = layout.load %e, @rtp_rate::@cx : !llvm.ptr -> f64
        %cy = layout.load %e, @rtp_rate::@cy : !llvm.ptr -> f64
        %px = layout.addr %e, @rtp_rate::@wx[%head] : !llvm.ptr
        %py = layout.addr %e, @rtp_rate::@wy[%head] : !llvm.ptr
        llvm.store %cx, %px : f64, !llvm.ptr
        llvm.store %cy, %py : f64, !llvm.ptr
        %h1 = arith.addi %head, %c1 : i64
        %h2 = arith.remui %h1, %cap : i64
        layout.store %h2, %e, @rtp_rate::@head : i64, !llvm.ptr
        %c1n = arith.addi %cnt, %c1 : i64
        %c2n = arith.minsi %c1n, %cap : i64
        layout.store %c2n, %e, @rtp_rate::@count : i64, !llvm.ptr
      }
      layout.store %w, %e, @rtp_rate::@win : i64, !llvm.ptr
      layout.store %x, %e, @rtp_rate::@cx : f64, !llvm.ptr
      layout.store %y, %e, @rtp_rate::@cy : f64, !llvm.ptr
      layout.store %d, %e, @rtp_rate::@cd : f64, !llvm.ptr
    } else {
      %cd = layout.load %e, @rtp_rate::@cd : !llvm.ptr -> f64
      %less = arith.cmpf olt, %d, %cd : f64
      %current = arith.cmpi eq, %w, %win : i64
      %better = arith.andi %current, %less : i1
      scf.if %better {
        layout.store %x, %e, @rtp_rate::@cx : f64, !llvm.ptr
        layout.store %y, %e, @rtp_rate::@cy : f64, !llvm.ptr
        layout.store %d, %e, @rtp_rate::@cd : f64, !llvm.ptr
      }
    }
    return
  }

  func.func @rtp_rate_ratio(%e: !llvm.ptr) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %one = arith.constant 1.0 : f64
    %zero = arith.constant 0.0 : f64
    %cap = layout.constant @RATE_WINDOWS
    %cnt = layout.load %e, @rtp_rate::@count : !llvm.ptr -> i64
    %nom = layout.load %e, @rtp_rate::@nominal : !llvm.ptr -> f64
    %enough = arith.cmpi sgt, %cnt, %c0 : i64
    cf.cond_br %enough, ^fit, ^ret(%one : f64)
  ^fit:
    %cap1 = arith.addi %cap, %c1 : i64
    %ts = llvm.alloca %cap1 x f64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ar = llvm.alloca %cap1 x f64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hull = llvm.alloca %cap1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %head = layout.load %e, @rtp_rate::@head : !llvm.ptr -> i64
    %h0 = arith.addi %head, %cap : i64
    %h1 = arith.subi %h0, %cnt : i64
    %oldest = arith.remui %h1, %cap : i64
    %m = arith.addi %cnt, %c1 : i64
    %points:2 = scf.for %k = %c0 to %m step %c1 iter_args(%n = %c0, %last = %zero) -> (i64, f64) : i64 {
      %current = arith.cmpi eq, %k, %cnt : i64
      %x, %y = scf.if %current -> (f64, f64) {
        %cx = layout.load %e, @rtp_rate::@cx : !llvm.ptr -> f64
        %cy = layout.load %e, @rtp_rate::@cy : !llvm.ptr -> f64
        scf.yield %cx, %cy : f64, f64
      } else {
        %s0 = arith.addi %oldest, %k : i64
        %s = arith.remui %s0, %cap : i64
        %px = layout.addr %e, @rtp_rate::@wx[%s] : !llvm.ptr
        %py = layout.addr %e, @rtp_rate::@wy[%s] : !llvm.ptr
        %wx = llvm.load %px : !llvm.ptr -> f64
        %wy = llvm.load %py : !llvm.ptr -> f64
        scf.yield %wx, %wy : f64, f64
      }
      %first = arith.cmpi eq, %n, %c0 : i64
      %newer = arith.cmpf ogt, %y, %last : f64
      %keep = arith.ori %first, %newer : i1
      %next, %stamp = scf.if %keep -> (i64, f64) {
        %pa = llvm.getelementptr %ar[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %pt = llvm.getelementptr %ts[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        llvm.store %x, %pa : f64, !llvm.ptr
        llvm.store %y, %pt : f64, !llvm.ptr
        %inc = arith.addi %n, %c1 : i64
        scf.yield %inc, %y : i64, f64
      } else {
        scf.yield %n, %last : i64, f64
      }
      scf.yield %next, %stamp : i64, f64
    }
    %slope = llvm.call @skew_envelope(%ts, %ar, %c0, %points#0, %cap1, %hull) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> f64
    %pos = arith.cmpf ogt, %slope, %zero : f64
    %valid = arith.cmpf ogt, %nom, %zero : f64
    %ok = arith.andi %pos, %valid : i1
    cf.cond_br %ok, ^ratio, ^ret(%one : f64)
  ^ratio:
    %sn = arith.mulf %slope, %nom : f64
    %q = arith.divf %one, %sn : f64
    cf.br ^ret(%q : f64)
  ^ret(%r: f64):
    return %r : f64
  }

  //===-- jitter buffer (@rtp_jb) ---------------------------------------===//

  func.func private @slot(%jb: !llvm.ptr, %seq: i64) -> !llvm.ptr {
    %n = layout.constant @JB_SLOTS
    %slots = layout.load %jb, @rtp_jb::@slots : !llvm.ptr -> !llvm.ptr
    %i = arith.remui %seq, %n : i64
    %sz = layout.size @jb_slot
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %slots[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @bump(%jb: !llvm.ptr, %k: i64, %d: i64) {
    %p = layout.addr %jb, @rtp_jb::@stat[%k] : !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    %v1 = arith.addi %v, %d : i64
    llvm.store %v1, %p : i64, !llvm.ptr
    return
  }

  func.func @jb_new(%rate: i64, %ch: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %bad0 = arith.cmpi sle, %rate, %c0 : i64
    %bad1 = arith.cmpi slt, %ch, %c1 : i64
    %max = layout.constant @JB_SAMPLES
    %bad2 = arith.cmpi sgt, %ch, %max : i64
    %b01 = arith.ori %bad0, %bad1 : i1
    %bad = arith.ori %b01, %bad2 : i1
    cf.cond_br %bad, ^ret(%z : !llvm.ptr), ^make
  ^make:
    %jsz = layout.size @rtp_jb
    %jb = llvm.call @alloc_zeroed(%jsz) : (i64) -> !llvm.ptr
    %nj = llvm.icmp "eq" %jb, %z : !llvm.ptr
    cf.cond_br %nj, ^ret(%z : !llvm.ptr), ^slots
  ^slots:
    %n = layout.constant @JB_SLOTS
    %ssz = layout.size @jb_slot
    %bytes = arith.muli %n, %ssz : i64
    %slots = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %ns = llvm.icmp "eq" %slots, %z : !llvm.ptr
    cf.cond_br %ns, ^nomem, ^init
  ^nomem:
    llvm.call @free(%jb) : (!llvm.ptr) -> ()
    cf.br ^ret(%z : !llvm.ptr)
  ^init:
    layout.store %slots, %jb, @rtp_jb::@slots : !llvm.ptr, !llvm.ptr
    layout.store %rate, %jb, @rtp_jb::@rate : i64, !llvm.ptr
    layout.store %ch, %jb, @rtp_jb::@channels : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = func.call @slot(%jb, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %m1, %s, @jb_slot::@seq : i64, !llvm.ptr
    }
    %est = layout.addr %jb, @rtp_jb::@est : !llvm.ptr
    %rf = arith.sitofp %rate : i64 to f64
    func.call @rtp_rate_init(%est, %rf) : (!llvm.ptr, f64) -> ()
    cf.br ^ret(%jb : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  func.func @jb_free(%jb: !llvm.ptr) {
    %slots = layout.load %jb, @rtp_jb::@slots : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%slots) : (!llvm.ptr) -> ()
    llvm.call @free(%jb) : (!llvm.ptr) -> ()
    return
  }

  // Extends a `bits`-bit counter against the 64-bit reference: ref plus
  // the signed difference of the low bits.
  func.func private @extend(%v: i64, %ref: i64, %bits: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %one = arith.shli %c1, %bits : i64
    %mask = arith.subi %one, %c1 : i64
    %bits1 = arith.subi %bits, %c1 : i64
    %half = arith.shli %c1, %bits1 : i64
    %lo = arith.andi %ref, %mask : i64
    %d0 = arith.subi %v, %lo : i64
    %d1 = arith.addi %d0, %half : i64
    %d2 = arith.andi %d1, %mask : i64
    %d = arith.subi %d2, %half : i64
    %r = arith.addi %ref, %d : i64
    return %r : i64
  }

  // RTP header: (payload offset, payload length, seq, ts, ssrc), offset -1
  // when malformed.
  func.func private @rtp_parse(%p: !llvm.ptr, %len: i64) -> (i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c192 = arith.constant 192 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %short = arith.cmpi slt, %len, %c12 : i64
    cf.cond_br %short, ^bad, ^hdr
  ^hdr:
    %b0p = llvm.getelementptr %p[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %b08 = llvm.load %b0p : !llvm.ptr -> i8
    %b0 = arith.extui %b08 : i8 to i64
    %ver = arith.andi %b0, %c192 : i64
    %v2 = arith.cmpi eq, %ver, %c128 : i64
    cf.cond_br %v2, ^fields, ^bad
  ^fields:
    %sp = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %tp = llvm.getelementptr %p[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %ip = llvm.getelementptr %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %seq = func.call @be16_ld(%sp) : (!llvm.ptr) -> i64
    %ts = func.call @be32_ld(%tp) : (!llvm.ptr) -> i64
    %ssrc = func.call @be32_ld(%ip) : (!llvm.ptr) -> i64
    %cc = arith.andi %b0, %c15 : i64
    %ccb = arith.muli %cc, %c4 : i64
    %off0 = arith.addi %c12, %ccb : i64
    %xb = arith.andi %b0, %c16 : i64
    %hasx = arith.cmpi ne, %xb, %c0 : i64
    %pb = arith.andi %b0, %c32 : i64
    %haspad = arith.cmpi ne, %pb, %c0 : i64
    // Header extension: 4 bytes {profile, length in words} + length words.
    %xend = arith.addi %off0, %c4 : i64
    %xfits = arith.cmpi sle, %xend, %len : i64
    %off1 = scf.if %hasx -> (i64) {
      %r = scf.if %xfits -> (i64) {
        %lo = arith.addi %off0, %c2 : i64
        %lp = llvm.getelementptr %p[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %words = func.call @be16_ld(%lp) : (!llvm.ptr) -> i64
        %wb = arith.muli %words, %c4 : i64
        %o = arith.addi %xend, %wb : i64
        scf.yield %o : i64
      } else {
        %big = arith.addi %len, %c1 : i64
        scf.yield %big : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %off0 : i64
    }
    %hfits = arith.cmpi sle, %off1, %len : i64
    cf.cond_br %hfits, ^pad, ^bad
  ^pad:
    %end = scf.if %haspad -> (i64) {
      %last = arith.subi %len, %c1 : i64
      %pp = llvm.getelementptr %p[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pn8 = llvm.load %pp : !llvm.ptr -> i8
      %pn = arith.extui %pn8 : i8 to i64
      %e = arith.subi %len, %pn : i64
      scf.yield %e : i64
    } else {
      scf.yield %len : i64
    }
    %pfits = arith.cmpi sge, %end, %off1 : i64
    cf.cond_br %pfits, ^ok, ^bad
  ^ok:
    %plen = arith.subi %end, %off1 : i64
    return %off1, %plen, %seq, %ts, %ssrc : i64, i64, i64, i64, i64
  ^bad:
    return %m1, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64
  }

  // RFC 3550 A.8 jitter update and the clock estimator, for an accepted
  // packet (lock held).
  func.func private @timing(%jb: !llvm.ptr, %ts: i64, %now: i64, %first: i1) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %sec = arith.constant 1000000000 : i64
    %est = layout.addr %jb, @rtp_jb::@est : !llvm.ptr
    func.call @rtp_rate_update(%est, %now, %ts) : (!llvm.ptr, i64, i64) -> ()
    %rate = layout.load %jb, @rtp_jb::@rate : !llvm.ptr -> i64
    %x0 = layout.load %est, @rtp_rate::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %est, @rtp_rate::@y0 : !llvm.ptr -> i64
    %dt = arith.subi %now, %x0 : i64
    %dr = arith.muli %dt, %rate : i64
    %arr = arith.divsi %dr, %sec : i64
    %rel = arith.subi %ts, %y0 : i64
    %transit = arith.subi %arr, %rel : i64
    %last = layout.load %jb, @rtp_jb::@transit : !llvm.ptr -> i64
    layout.store %transit, %jb, @rtp_jb::@transit : i64, !llvm.ptr
    scf.if %first {
    } else {
      %d0 = arith.subi %transit, %last : i64
      %nd = arith.subi %c0, %d0 : i64
      %d = arith.maxsi %d0, %nd : i64
      %j = layout.load %jb, @rtp_jb::@jitter : !llvm.ptr -> i64
      %j8 = arith.addi %j, %c8 : i64
      %js = arith.shrsi %j8, %c4 : i64
      %inc = arith.subi %d, %js : i64
      %j1 = arith.addi %j, %inc : i64
      layout.store %j1, %jb, @rtp_jb::@jitter : i64, !llvm.ptr
    }
    layout.store %now, %jb, @rtp_jb::@last_rx atomic release : i64, !llvm.ptr
    return
  }

  func.func @jb_put(%jb: !llvm.ptr, %pkt: !llvm.ptr, %len: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %s16 = arith.constant 65536 : i64
    %s32 = arith.constant 4294967296 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ch = layout.load %jb, @rtp_jb::@channels : !llvm.ptr -> i64
    %off, %plen, %seq, %ts, %ssrc = func.call @rtp_parse(%pkt, %len) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
    %fb = arith.muli %ch, %c2 : i64
    %frames = arith.divui %plen, %fb : i64
    %whole0 = arith.remui %plen, %fb : i64
    %whole = arith.cmpi eq, %whole0, %c0 : i64
    %some = arith.cmpi sgt, %frames, %c0 : i64
    %maxs = layout.constant @JB_SAMPLES
    %count = arith.muli %frames, %ch : i64
    %fits = arith.cmpi sle, %count, %maxs : i64
    %parsed = arith.cmpi sge, %off, %c0 : i64
    %v0 = arith.andi %parsed, %whole : i1
    %v1 = arith.andi %some, %fits : i1
    %valid = arith.andi %v0, %v1 : i1
    %lk = layout.addr %jb, @rtp_jb::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    cf.cond_br %valid, ^which, ^bad
  ^which:
    %have = layout.load %jb, @rtp_jb::@have : !llvm.ptr -> i64
    %isfirst = arith.cmpi eq, %have, %c0 : i64
    cf.cond_br %isfirst, ^first, ^next
  ^first:
    %es0 = arith.addi %seq, %s16 : i64
    %et0 = arith.addi %ts, %s32 : i64
    layout.store %c1, %jb, @rtp_jb::@have : i64, !llvm.ptr
    layout.store %ssrc, %jb, @rtp_jb::@ssrc : i64, !llvm.ptr
    layout.store %es0, %jb, @rtp_jb::@max_seq : i64, !llvm.ptr
    layout.store %es0, %jb, @rtp_jb::@rseq : i64, !llvm.ptr
    layout.store %et0, %jb, @rtp_jb::@play_ts : i64, !llvm.ptr
    %end0 = arith.addi %et0, %frames : i64
    layout.store %end0, %jb, @rtp_jb::@end_ts : i64, !llvm.ptr
    cf.br ^store(%es0, %et0, %true : i64, i64, i1)
  ^next:
    %own = layout.load %jb, @rtp_jb::@ssrc : !llvm.ptr -> i64
    %same = arith.cmpi eq, %own, %ssrc : i64
    cf.cond_br %same, ^place, ^bad
  ^place:
    %maxseq = layout.load %jb, @rtp_jb::@max_seq : !llvm.ptr -> i64
    %endts = layout.load %jb, @rtp_jb::@end_ts : !llvm.ptr -> i64
    %es = func.call @extend(%seq, %maxseq, %c16) : (i64, i64, i64) -> i64
    %et = func.call @extend(%ts, %endts, %c32) : (i64, i64, i64) -> i64
    %rseq = layout.load %jb, @rtp_jb::@rseq : !llvm.ptr -> i64
    %late = arith.cmpi slt, %es, %rseq : i64
    cf.cond_br %late, ^drop(%c2 : i64), ^ahead
  ^ahead:
    %n = layout.constant @JB_SLOTS
    %lim = arith.addi %rseq, %n : i64
    %over = arith.cmpi sge, %es, %lim : i64
    cf.cond_br %over, ^drop(%c3 : i64), ^dup
  ^dup:
    %s = func.call @slot(%jb, %es) : (!llvm.ptr, i64) -> !llvm.ptr
    %held = layout.load %s, @jb_slot::@seq : !llvm.ptr -> i64
    %isdup = arith.cmpi eq, %held, %es : i64
    cf.cond_br %isdup, ^drop(%c1 : i64), ^order
  ^order:
    %reord = arith.cmpi slt, %es, %maxseq : i64
    scf.if %reord {
      func.call @bump(%jb, %c4, %c1) : (!llvm.ptr, i64, i64) -> ()
    }
    %mx = arith.maxsi %maxseq, %es : i64
    layout.store %mx, %jb, @rtp_jb::@max_seq : i64, !llvm.ptr
    %pe = arith.addi %et, %frames : i64
    %me = arith.maxsi %endts, %pe : i64
    layout.store %me, %jb, @rtp_jb::@end_ts : i64, !llvm.ptr
    cf.br ^store(%es, %et, %false : i64, i64, i1)
  ^store(%xs: i64, %xt: i64, %isf: i1):
    %sl = func.call @slot(%jb, %xs) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %xs, %sl, @jb_slot::@seq : i64, !llvm.ptr
    layout.store %xt, %sl, @jb_slot::@ts : i64, !llvm.ptr
    layout.store %frames, %sl, @jb_slot::@frames : i64, !llvm.ptr
    %pcm = layout.addr %sl, @jb_slot::@pcm : !llvm.ptr
    %pay = llvm.getelementptr %pkt[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.for %i = %c0 to %count step %c1 : i64 {
      %bo = arith.muli %i, %c2 : i64
      %bp = llvm.getelementptr %pay[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = func.call @be16_ld(%bp) : (!llvm.ptr) -> i64
      %h = arith.trunci %v : i64 to i16
      %dp = llvm.getelementptr %pcm[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %h, %dp : i16, !llvm.ptr
    }
    layout.store %frames, %jb, @rtp_jb::@pkt_frames : i64, !llvm.ptr
    func.call @timing(%jb, %xt, %now, %isf) : (!llvm.ptr, i64, i64, i1) -> ()
    func.call @bump(%jb, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^drop(%why: i64):
    // late (2) -> stat 2, duplicate (1) -> stat 3, overflow (3) -> stat 5
    %isdupl = arith.cmpi eq, %why, %c1 : i64
    %isov = arith.cmpi eq, %why, %c3 : i64
    %k0 = arith.select %isdupl, %c3, %c2 : i64
    %k = arith.select %isov, %c5, %k0 : i64
    func.call @bump(%jb, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %why : i64
  ^bad:
    func.call @bump(%jb, %c6, %c1) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %einval : i64
  }

  // Playout target in frames for reads of `block` frames (lock held).
  func.func private @target(%jb: !llvm.ptr, %block: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %pk = layout.load %jb, @rtp_jb::@pkt_frames : !llvm.ptr -> i64
    %j16 = layout.load %jb, @rtp_jb::@jitter : !llvm.ptr -> i64
    %j = arith.shrsi %j16, %c4 : i64
    %j4 = arith.muli %j, %c4 : i64
    %a0 = arith.addi %block, %pk : i64
    %a = arith.addi %a0, %j4 : i64
    %b = arith.muli %pk, %c2 : i64
    %t0 = arith.maxsi %a, %b : i64
    %cap = arith.muli %pk, %c64 : i64
    %t = arith.minsi %t0, %cap : i64
    return %t : i64
  }

  // Copies k frames starting at frame `from` of slot s to out (f32).
  func.func private @copy_out(%s: !llvm.ptr, %from: i64, %k: i64, %ch: i64, %out: !llvm.ptr) {
    %pcm = layout.addr %s, @jb_slot::@pcm : !llvm.ptr
    %so = arith.muli %from, %ch : i64
    %src = llvm.getelementptr %pcm[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %n = arith.muli %k, %ch : i64
    llvm.call @au_from_s16(%src, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @jb_read(%jb: !llvm.ptr, %out: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %z8 = arith.constant 0 : i8
    %ch = layout.load %jb, @rtp_jb::@channels : !llvm.ptr -> i64
    %lk = layout.addr %jb, @rtp_jb::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    layout.store %frames, %jb, @rtp_jb::@block : i64, !llvm.ptr
    %have = layout.load %jb, @rtp_jb::@have : !llvm.ptr -> i64
    %started = arith.cmpi ne, %have, %c0 : i64
    %tgt = func.call @target(%jb, %frames) : (!llvm.ptr, i64) -> i64
    %pk = layout.load %jb, @rtp_jb::@pkt_frames : !llvm.ptr -> i64
    // (Re)start once the target is buffered.
    %end = layout.load %jb, @rtp_jb::@end_ts : !llvm.ptr -> i64
    %pts = layout.load %jb, @rtp_jb::@play_ts : !llvm.ptr -> i64
    %buffered = arith.subi %end, %pts : i64
    %enough = arith.cmpi sge, %buffered, %tgt : i64
    %pl0 = layout.load %jb, @rtp_jb::@playing : !llvm.ptr -> i64
    %was = arith.cmpi ne, %pl0, %c0 : i64
    %st0 = arith.andi %started, %enough : i1
    %play = arith.ori %was, %st0 : i1
    %plv = arith.extui %play : i1 to i64
    layout.store %plv, %jb, @rtp_jb::@playing : i64, !llvm.ptr
    scf.if %play {
      layout.store %c1, %jb, @rtp_jb::@begun : i64, !llvm.ptr
    }
    // Buffer control: over windows of 50 reads (1 s of 20 ms periods)
    // track the least buffered level; at a window's end its distance from
    // the target becomes the excess jb_clock steers by, and a gross excess
    // (more than 16 packets) skips the oldest packet.
    %c50 = arith.constant 50 : i64
    %reads0 = layout.load %jb, @rtp_jb::@reads : !llvm.ptr -> i64
    %low0 = layout.load %jb, @rtp_jb::@low : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %reads0, %c0 : i64
    %lowm = arith.minsi %low0, %buffered : i64
    %low1 = arith.select %fresh, %buffered, %lowm : i64
    %reads1 = arith.addi %reads0, %c1 : i64
    %full = arith.cmpi sge, %reads1, %c50 : i64
    %c16 = arith.constant 16 : i64
    %p16 = arith.muli %pk, %c16 : i64
    %hi = arith.addi %tgt, %p16 : i64
    %gross = arith.cmpi sgt, %low1, %hi : i64
    %sk0 = arith.andi %full, %gross : i1
    %skip = arith.andi %play, %sk0 : i1
    %wend = arith.andi %play, %full : i1
    scf.if %wend {
      %ex = arith.subi %low1, %tgt : i64
      layout.store %ex, %jb, @rtp_jb::@excess : i64, !llvm.ptr
    }
    // Rebuffering starts over at the target: no excess to steer by.
    %tru = arith.constant true
    %idle = arith.xori %play, %tru : i1
    scf.if %idle {
      layout.store %c0, %jb, @rtp_jb::@excess : i64, !llvm.ptr
    }
    %rdn = arith.select %full, %c0, %reads1 : i64
    %rn2 = arith.select %play, %rdn, %c0 : i64
    layout.store %rn2, %jb, @rtp_jb::@reads : i64, !llvm.ptr
    layout.store %low1, %jb, @rtp_jb::@low : i64, !llvm.ptr
    scf.if %skip {
      %rseq = layout.load %jb, @rtp_jb::@rseq : !llvm.ptr -> i64
      %roff = layout.load %jb, @rtp_jb::@roff : !llvm.ptr -> i64
      %s = func.call @slot(%jb, %rseq) : (!llvm.ptr, i64) -> !llvm.ptr
      %sq = layout.load %s, @jb_slot::@seq : !llvm.ptr -> i64
      %here = arith.cmpi eq, %sq, %rseq : i64
      %sf = layout.load %s, @jb_slot::@frames : !llvm.ptr -> i64
      %len = arith.select %here, %sf, %pk : i64
      %rest0 = arith.subi %len, %roff : i64
      %rest = arith.maxsi %rest0, %c0 : i64
      %pts1 = arith.addi %pts, %rest : i64
      layout.store %pts1, %jb, @rtp_jb::@play_ts : i64, !llvm.ptr
      %r1 = arith.addi %rseq, %c1 : i64
      layout.store %r1, %jb, @rtp_jb::@rseq : i64, !llvm.ptr
      layout.store %c0, %jb, @rtp_jb::@roff : i64, !llvm.ptr
      func.call @bump(%jb, %c9, %rest) : (!llvm.ptr, i64, i64) -> ()
    }
    // Playout: (frames written, still playing).
    %res:2 = scf.while (%i = %c0, %on = %plv) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %i, %frames : i64
      %live = arith.cmpi ne, %on, %c0 : i64
      %go = arith.andi %more, %live : i1
      scf.condition(%go) %i, %on : i64, i64
    } do {
    ^bb0(%i1: i64, %on1: i64):
      %rseq = layout.load %jb, @rtp_jb::@rseq : !llvm.ptr -> i64
      %roff = layout.load %jb, @rtp_jb::@roff : !llvm.ptr -> i64
      %maxseq = layout.load %jb, @rtp_jb::@max_seq : !llvm.ptr -> i64
      %pts2 = layout.load %jb, @rtp_jb::@play_ts : !llvm.ptr -> i64
      %s = func.call @slot(%jb, %rseq) : (!llvm.ptr, i64) -> !llvm.ptr
      %sq = layout.load %s, @jb_slot::@seq : !llvm.ptr -> i64
      %here = arith.cmpi eq, %sq, %rseq : i64
      %later = arith.cmpi sgt, %maxseq, %rseq : i64
      %want = arith.subi %frames, %i1 : i64
      %io = arith.muli %i1, %ch : i64
      %dst = llvm.getelementptr %out[%io] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %step:2 = scf.if %here -> (i64, i64) {
        // A packet that arrived while its loss was being concealed plays
        // from the concealment's position.
        %sf = layout.load %s, @jb_slot::@frames : !llvm.ptr -> i64
        %left = arith.subi %sf, %roff : i64
        %k0 = arith.minsi %want, %left : i64
        %k = arith.maxsi %k0, %c0 : i64
        %cp = arith.cmpi sgt, %k, %c0 : i64
        scf.if %cp {
          func.call @copy_out(%s, %roff, %k, %ch, %dst) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
        }
        %roff1 = arith.addi %roff, %k : i64
        %done = arith.cmpi sge, %roff1, %sf : i64
        %r1 = arith.addi %rseq, %c1 : i64
        %rn = arith.select %done, %r1, %rseq : i64
        %ro = arith.select %done, %c0, %roff1 : i64
        layout.store %rn, %jb, @rtp_jb::@rseq : i64, !llvm.ptr
        layout.store %ro, %jb, @rtp_jb::@roff : i64, !llvm.ptr
        scf.if %done {
          layout.store %c0, %jb, @rtp_jb::@conceal_run : i64, !llvm.ptr
        }
        scf.yield %k, %c1 : i64, i64
      } else {
        %x:2 = scf.if %later -> (i64, i64) {
          // Lost: one packet duration of the previous packet (first loss
          // of a run, while its slot still holds it) or silence.
          %left0 = arith.subi %pk, %roff : i64
          %left = arith.maxsi %left0, %c1 : i64
          %k = arith.minsi %want, %left : i64
          %run = layout.load %jb, @rtp_jb::@conceal_run : !llvm.ptr -> i64
          %rprev = arith.subi %rseq, %c1 : i64
          %ps = func.call @slot(%jb, %rprev) : (!llvm.ptr, i64) -> !llvm.ptr
          %psq = layout.load %ps, @jb_slot::@seq : !llvm.ptr -> i64
          %pf = layout.load %ps, @jb_slot::@frames : !llvm.ptr -> i64
          %first = arith.cmpi eq, %run, %c0 : i64
          %prev = arith.cmpi eq, %psq, %rprev : i64
          %end1 = arith.addi %roff, %k : i64
          %fitp = arith.cmpi sle, %end1, %pf : i64
          %r0 = arith.andi %first, %prev : i1
          %rep = arith.andi %r0, %fitp : i1
          scf.if %rep {
            func.call @copy_out(%ps, %roff, %k, %ch, %dst) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
          } else {
            %ns = arith.muli %k, %ch : i64
            %nb = arith.muli %ns, %c4 : i64
            %m = llvm.call @memset(%dst, %z8, %nb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          }
          func.call @bump(%jb, %c7, %k) : (!llvm.ptr, i64, i64) -> ()
          %roff1 = arith.addi %roff, %k : i64
          %done = arith.cmpi sge, %roff1, %pk : i64
          scf.if %done {
            %r1 = arith.addi %rseq, %c1 : i64
            %run1 = arith.addi %run, %c1 : i64
            layout.store %r1, %jb, @rtp_jb::@rseq : i64, !llvm.ptr
            layout.store %c0, %jb, @rtp_jb::@roff : i64, !llvm.ptr
            layout.store %run1, %jb, @rtp_jb::@conceal_run : i64, !llvm.ptr
            func.call @bump(%jb, %c1, %c1) : (!llvm.ptr, i64, i64) -> ()
          } else {
            layout.store %roff1, %jb, @rtp_jb::@roff : i64, !llvm.ptr
          }
          scf.yield %k, %c1 : i64, i64
        } else {
          // Underrun: rebuffer.
          layout.store %c0, %jb, @rtp_jb::@playing : i64, !llvm.ptr
          scf.yield %c0, %c0 : i64, i64
        }
        scf.yield %x#0, %x#1 : i64, i64
      }
      %pts3 = arith.addi %pts2, %step#0 : i64
      layout.store %pts3, %jb, @rtp_jb::@play_ts : i64, !llvm.ptr
      %i2 = arith.addi %i1, %step#0 : i64
      scf.yield %i2, %step#1 : i64, i64
    }
    %got = arith.addi %res#0, %c0 : i64
    %rest = arith.subi %frames, %got : i64
    %ro = arith.muli %got, %ch : i64
    %rp = llvm.getelementptr %out[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %rs = arith.muli %rest, %ch : i64
    %rb = arith.muli %rs, %c4 : i64
    %m = llvm.call @memset(%rp, %z8, %rb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    // Silence once playback has begun counts as underrun.
    %some = arith.cmpi sgt, %rest, %c0 : i64
    %bg = layout.load %jb, @rtp_jb::@begun : !llvm.ptr -> i64
    %begun = arith.cmpi ne, %bg, %c0 : i64
    %u = arith.andi %some, %begun : i1
    scf.if %u {
      func.call @bump(%jb, %c8, %rest) : (!llvm.ptr, i64, i64) -> ()
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %got : i64
  }

  func.func @jb_stat(%jb: !llvm.ptr, %k: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %lt = arith.cmpi ult, %k, %c10 : i64
    cf.cond_br %lt, ^stat, ^more
  ^stat:
    %v = layout.load %jb, @rtp_jb::@stat[%k] : !llvm.ptr -> i64
    return %v : i64
  ^more:
    %lk = layout.addr %jb, @rtp_jb::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %j16 = layout.load %jb, @rtp_jb::@jitter : !llvm.ptr -> i64
    %j = arith.shrsi %j16, %c4 : i64
    %b = layout.load %jb, @rtp_jb::@block : !llvm.ptr -> i64
    %t = func.call @target(%jb, %b) : (!llvm.ptr, i64) -> i64
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %is10 = arith.cmpi eq, %k, %c10 : i64
    %is11 = arith.cmpi eq, %k, %c11 : i64
    %a = arith.select %is11, %t, %einval : i64
    %r = arith.select %is10, %j, %a : i64
    return %r : i64
  }

  func.func @jb_ratio(%jb: !llvm.ptr) -> f64 {
    %lk = layout.addr %jb, @rtp_jb::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %est = layout.addr %jb, @rtp_jb::@est : !llvm.ptr
    %r = func.call @rtp_rate_ratio(%est) : (!llvm.ptr) -> f64
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %r : f64
  }

  func.func @jb_clock(%jb: !llvm.ptr) -> f64 {
    %one = arith.constant 1.0 : f64
    %tau = arith.constant 10.0 : f64
    %r = func.call @jb_ratio(%jb) : (!llvm.ptr) -> f64
    // excess and rate are written by the reader, the caller's own task.
    %ex = layout.load %jb, @rtp_jb::@excess : !llvm.ptr -> i64
    %rate = layout.load %jb, @rtp_jb::@rate : !llvm.ptr -> i64
    %zero = arith.constant 0 : i64
    %block = layout.load %jb, @rtp_jb::@block : !llvm.ptr -> i64
    %above = arith.maxsi %ex, %zero : i64
    %phase = arith.minsi %above, %block : i64
    %error = arith.subi %ex, %phase : i64
    %exf = arith.sitofp %error : i64 to f64
    %rf = arith.sitofp %rate : i64 to f64
    %span = arith.mulf %rf, %tau : f64
    %q = arith.divf %exf, %span : f64
    %k = arith.addf %one, %q : f64
    %c = arith.mulf %r, %k : f64
    return %c : f64
  }

  //===-- network source (@netsrc) --------------------------------------===//

  // UDP receive callback: timestamp and insert.
  func.func private @netsrc_rx(%ns: !llvm.ptr, %sock: !llvm.ptr, %data: !llvm.ptr, %len: i64, %from: !llvm.ptr, %port: i64) {
    %now = llvm.call @monotonic_ns() : () -> i64
    %jb = layout.load %ns, @netsrc::@jb : !llvm.ptr -> !llvm.ptr
    %r = func.call @jb_put(%jb, %data, %len, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return
  }

  func.func @netsrc_new(%port: i64, %rate: i64, %ch: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %idle = arith.constant 1000000000 : i64
    %first = arith.constant 30000000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %jb = func.call @jb_new(%rate, %ch) : (i64, i64) -> !llvm.ptr
    %nj = llvm.icmp "eq" %jb, %z : !llvm.ptr
    cf.cond_br %nj, ^ret(%enomem : i64), ^make
  ^make:
    %sz = layout.size @netsrc
    %ns = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nn = llvm.icmp "eq" %ns, %z : !llvm.ptr
    cf.cond_br %nn, ^fail_jb(%enomem : i64), ^sock
  ^sock:
    layout.store %jb, %ns, @netsrc::@jb : !llvm.ptr, !llvm.ptr
    layout.store %port, %ns, @netsrc::@port : i64, !llvm.ptr
    layout.store %idle, %ns, @netsrc::@idle_ns : i64, !llvm.ptr
    layout.store %first, %ns, @netsrc::@first_ns : i64, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    layout.store %now, %ns, @netsrc::@start : i64, !llvm.ptr
    %s = llvm.call @udp_open() : () -> !llvm.ptr
    %nos = llvm.icmp "eq" %s, %z : !llvm.ptr
    cf.cond_br %nos, ^fail_ns(%enomem : i64), ^bind
  ^bind:
    // The callback is set before the bind publishes the socket.
    %fp = work.fn_addr @netsrc_rx
    llvm.call @udp_set_callback(%s, %fp, %ns) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %b = llvm.call @udp_bind(%s, %z, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bok = arith.cmpi eq, %b, %c0 : i64
    cf.cond_br %bok, ^done, ^fail_sock(%b : i64)
  ^done:
    layout.store %s, %ns, @netsrc::@sock : !llvm.ptr, !llvm.ptr
    llvm.store %ns, %out : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^fail_sock(%e1: i64):
    llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
    llvm.call @synchronize_rcu() : () -> ()
    cf.br ^fail_ns(%e1 : i64)
  ^fail_ns(%e2: i64):
    llvm.call @free(%ns) : (!llvm.ptr) -> ()
    cf.br ^fail_jb(%e2 : i64)
  ^fail_jb(%e3: i64):
    func.call @jb_free(%jb) : (!llvm.ptr) -> ()
    cf.br ^ret(%e3 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @netsrc_clock(%ns: !llvm.ptr) -> f64 {
    %jb = layout.load %ns, @netsrc::@jb : !llvm.ptr -> !llvm.ptr
    %r = func.call @jb_clock(%jb) : (!llvm.ptr) -> f64
    return %r : f64
  }

  func.func @netsrc_jb(%ns: !llvm.ptr) -> !llvm.ptr {
    %jb = layout.load %ns, @netsrc::@jb : !llvm.ptr -> !llvm.ptr
    return %jb : !llvm.ptr
  }

  func.func @netsrc_read(%ns: !llvm.ptr, %out: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodata = arith.constant -61 : i64
    %jb = layout.load %ns, @netsrc::@jb : !llvm.ptr -> !llvm.ptr
    %got = func.call @jb_read(%jb, %out, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %none = arith.cmpi eq, %got, %c0 : i64
    cf.cond_br %none, ^idle, ^ret(%got : i64)
  ^idle:
    %now = llvm.call @monotonic_ns() : () -> i64
    %last = layout.load %jb, @rtp_jb::@last_rx atomic acquire : !llvm.ptr -> i64
    %never = arith.cmpi eq, %last, %c0 : i64
    %start = layout.load %ns, @netsrc::@start : !llvm.ptr -> i64
    %idle = layout.load %ns, @netsrc::@idle_ns : !llvm.ptr -> i64
    %first = layout.load %ns, @netsrc::@first_ns : !llvm.ptr -> i64
    %since = arith.select %never, %start, %last : i64
    %limit = arith.select %never, %first, %idle : i64
    %quiet = arith.subi %now, %since : i64
    %over = arith.cmpi sgt, %quiet, %limit : i64
    %r = arith.select %over, %enodata, %c0 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @netsrc_free(%ns: !llvm.ptr) {
    %s = layout.load %ns, @netsrc::@sock : !llvm.ptr -> !llvm.ptr
    llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
    llvm.call @synchronize_rcu() : () -> ()
    %jb = layout.load %ns, @netsrc::@jb : !llvm.ptr -> !llvm.ptr
    func.call @jb_free(%jb) : (!llvm.ptr) -> ()
    llvm.call @free(%ns) : (!llvm.ptr) -> ()
    return
  }
}
