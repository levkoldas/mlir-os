// SNTPv4 client (RFC 5905 §14, which obsoletes RFC 4330; on-wire protocol
// of RFC 5905 §8) and the civil
// (UTC) clock (spec §20.5: monotonic deadlines never see civil
// corrections; the civil clock estimates offset and drift and slews).
//
// Timestamps (RFC 5905 §6): 64-bit NTP format, seconds since 1900 in the
// high word.  Era rule: seconds with the top bit clear lie in 2036-2104.
//   ntp_from_unix_ns(ns) -> NTP timestamp (ns >= 0; fraction rounded)
//   ntp_to_unix_ns(ts) -> ns since 1970 (rounded; exact inverse of the
//       above for every ns in era 0/1)
// Messages (RFC 5905 §7.3, §8):
//   sntp_build_query(buf, cap, tx) -> 48 | -EMSGSIZE   LI 0, VN 4, mode 3,
//       everything zero except the transmit timestamp tx
//   sntp_parse_reply(msg, len, tx, out2) -> 0 | -EAGAIN (not a reply to
//       this query: shorter than 48 bytes, mode != 4 or originate != tx) |
//       -EACCES (kiss-o'-death DENY or RSTR) | -EBUSY (kiss-o'-death
//       RATE) | -EIO (other kiss codes, LI 3 = unsynchronised, stratum
//       > 15, zero transmit timestamp).  out2 = {receive T2, transmit T3}.
//       Kiss codes are the reference id of a stratum-0 reply (RFC 5905
//       §7.4).
//   sntp_offset(t1, t2, t3, t4) = ((t2 - t1) + (t3 - t4)) / 2
//   sntp_delay(t1, t2, t3, t4) = (t4 - t1) - (t3 - t2)
//       (RFC 5905 §8, ns, division truncating toward zero)
//
// Civil clock state (64 B): 0 synced, 8 base_mono, 16 base_civil,
// 24 freq_ppb, 32 slew_ppb, 40 slew_end (mono), 48 previous update (mono),
// 56 updates.
//   civil_at(s, mono) = base_civil + d + d * freq_ppb / 1e9
//                       + min(d, slew_end - base_mono) * slew_ppb / 1e9,
//       d = mono - base_mono; -ENODATA before the first update.  O(1), no
//       overflow for any d (whole seconds and the remainder are scaled
//       separately).
//   civil_apply(s, mono, local, offset) -> 0 stepped | 1 slewed.  `local`
//       is the clock reading at `mono` that `offset` was measured against.
//       First update or |offset| > 128 ms: step to local + offset.
//       Otherwise rebase at (mono, local) and slew the offset out at
//       500 ppm (|offset| * 2000 ns); when the previous slew has finished,
//       the residual offset over the interval since the previous update is
//       frequency error: freq_ppb += offset * 1e9 / interval, clamped to
//       +-500 ppm.
//   A zeroed state is unsynchronised.
// The global clock is published with core/sync's seqlock (writers
// serialised by a spinlock); readers copy it and evaluate civil_at.
//   civil_ns() -> ns since 1970 UTC: the synchronised clock; before the
//       first synchronisation rtc_wall_ns() when that is >= 0, else
//       -ENODATA.
//   sntp_sync(server16, port, timeout_ns) -> 0 | -EINVAL (timeout <= 0) |
//       -ENOMEM | -ETIMEDOUT | -EACCES / -EBUSY (kiss-o'-death, as
//       sntp_parse_reply) | -EIO (rejected reply or negative delay) |
//       UDP error.  T1/T4 are read on the local timeline (synchronised
//       clock, else monotonic + RTC offset, else monotonic); the transmitted
//       T1 carries 24 random low fraction bits (RFC 5905 §8 origin check
//       against blind spoofing) while the offset uses the exact T1.  Only
//       replies from server16 `port` are considered.
//   sntp_start() -> 0 | -EBUSY (running) | -ENOMEM
//       batch task: sntp_sync against the server in effect (net_ntp,
//       net/route.mlir: the configured one, else DHCP option 42) every
//       64 s, doubling to 1024 s; RATE also doubles the interval and
//       waits it out, DENY / RSTR stop all queries to that server (RFC
//       5905 §7.4) until another one is in effect; no server or any other
//       error retries after 16 s.
//   sntp_stat(k) -> 0 last offset ns, 1 last delay ns, 2 clock updates,
//       3 freq_ppb, 4 last background error (0 after a success); -EINVAL.
// The first update since boot posts EV_NTP_SYNC on the event bus
// (core/evbus.mlir: a = the offset applied in ns, b = the civil time in
// Unix seconds).
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @be64_ld(!llvm.ptr) -> i64
  llvm.func @be64_st(!llvm.ptr, i64)
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_connect(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_recvfrom(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @net_ntp(!llvm.ptr) -> i64
  llvm.func @rtc_wall_ns() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @seq_write_begin(!llvm.ptr)
  llvm.func @seq_write_end(!llvm.ptr)
  llvm.func @seq_read_begin(!llvm.ptr) -> i32
  llvm.func @seq_read_retry(!llvm.ptr, i32) -> i1

  llvm.mlir.global internal @clk(dense<0> : tensor<8xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @clk_seq(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.mlir.global internal @clk_lock(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  // Last offset, last delay, last background error.
  llvm.mlir.global internal @sntp_stats(dense<0> : tensor<3xi64>) {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.array<3 x i64>
  llvm.mlir.global internal @sntp_running(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64

  func.func private @stat_put(%k: i64, %v: i64) {
    %g = llvm.mlir.addressof @sntp_stats : !llvm.ptr
    %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @ntp_from_unix_ns(%ns: i64) -> i64 {
    %cns = arith.constant 1000000000 : i64
    %chalf = arith.constant 500000000 : i64
    %cep = arith.constant 2208988800 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %secs = arith.divui %ns, %cns : i64
    %rem = arith.remui %ns, %cns : i64
    %s1 = arith.addi %secs, %cep : i64
    %s32 = arith.andi %s1, %m32 : i64
    %r1 = arith.shli %rem, %c32 : i64
    %r2 = arith.addi %r1, %chalf : i64
    %frac = arith.divui %r2, %cns : i64
    %hi = arith.shli %s32, %c32 : i64
    %ts = arith.ori %hi, %frac : i64
    return %ts : i64
  }

  func.func @ntp_to_unix_ns(%ts: i64) -> i64 {
    %cns = arith.constant 1000000000 : i64
    %cep = arith.constant 2208988800 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %c2_31 = arith.constant 2147483648 : i64
    %c2_32 = arith.constant 4294967296 : i64
    %s = arith.shrui %ts, %c32 : i64
    %f = arith.andi %ts, %m32 : i64
    %era1 = arith.cmpi ult, %s, %c2_31 : i64
    %s1 = arith.addi %s, %c2_32 : i64
    %se = arith.select %era1, %s1, %s : i64
    %su = arith.subi %se, %cep : i64
    %whole = arith.muli %su, %cns : i64
    %fn = arith.muli %f, %cns : i64
    %fr = arith.addi %fn, %c2_31 : i64
    %part = arith.shrui %fr, %c32 : i64
    %r = arith.addi %whole, %part : i64
    return %r : i64
  }

  func.func @sntp_build_query(%buf: !llvm.ptr, %cap: i64, %tx: i64) -> i64 {
    %c48 = layout.size @sntp_msg
    %z8 = arith.constant 0 : i8
    %hdr = arith.constant 35 : i8
    %emsgsize = arith.constant -90 : i64
    %small = arith.cmpi slt, %cap, %c48 : i64
    %r = scf.if %small -> (i64) {
      scf.yield %emsgsize : i64
    } else {
      %z = llvm.call @memset(%buf, %z8, %c48) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      layout.store %hdr, %buf, @sntp_msg::@li_vn_mode : i8, !llvm.ptr
      %tp = layout.addr %buf, @sntp_msg::@tx_ts : !llvm.ptr
      llvm.call @be64_st(%tp, %tx) : (!llvm.ptr, i64) -> ()
      scf.yield %c48 : i64
    }
    return %r : i64
  }

  func.func @sntp_parse_reply(%m: !llvm.ptr, %len: i64, %tx: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c48 = layout.size @sntp_msg
    %eagain = arith.constant -11 : i64
    %eio = arith.constant -5 : i64
    %big = arith.cmpi sge, %len, %c48 : i64
    %r = scf.if %big -> (i64) {
      %b0b = layout.load %m, @sntp_msg::@li_vn_mode : !llvm.ptr -> i8
      %b0 = arith.extui %b0b : i8 to i64
      %mode = arith.andi %b0, %c7 : i64
      %m4 = arith.cmpi eq, %mode, %c4 : i64
      %po = layout.addr %m, @sntp_msg::@org_ts : !llvm.ptr
      %org = llvm.call @be64_ld(%po) : (!llvm.ptr) -> i64
      %mine = arith.cmpi eq, %org, %tx : i64
      %ours = arith.andi %m4, %mine : i1
      %r2 = scf.if %ours -> (i64) {
        %li = arith.shrui %b0, %c6 : i64
        %alarm = arith.cmpi eq, %li, %c3 : i64
        %stratumb = layout.load %m, @sntp_msg::@stratum : !llvm.ptr -> i8
        %stratum = arith.extui %stratumb : i8 to i64
        %kod = arith.cmpi eq, %stratum, %c0 : i64
        %high = arith.cmpi ugt, %stratum, %c15 : i64
        %pt = layout.addr %m, @sntp_msg::@tx_ts : !llvm.ptr
        %t3 = llvm.call @be64_ld(%pt) : (!llvm.ptr) -> i64
        %t3z = arith.cmpi eq, %t3, %c0 : i64
        %b1 = arith.ori %alarm, %kod : i1
        %b2 = arith.ori %b1, %high : i1
        %bad = arith.ori %b2, %t3z : i1
        %r3 = scf.if %bad -> (i64) {
          // Kiss-o'-Death (RFC 5905 §7.4): the code is the reference id.
          %pid = layout.addr %m, @sntp_msg::@ref_id : !llvm.ptr
          %kc = llvm.call @be32_ld(%pid) : (!llvm.ptr) -> i64
          %deny = arith.constant 1145392729 : i64
          %rstr = arith.constant 1381192786 : i64
          %rate = arith.constant 1380013125 : i64
          %eacces = arith.constant -13 : i64
          %ebusy = arith.constant -16 : i64
          %isd = arith.cmpi eq, %kc, %deny : i64
          %isr = arith.cmpi eq, %kc, %rstr : i64
          %isa = arith.cmpi eq, %kc, %rate : i64
          %stop = arith.ori %isd, %isr : i1
          %k1 = arith.select %isa, %ebusy, %eio : i64
          %k2 = arith.select %stop, %eacces, %k1 : i64
          %e = arith.select %kod, %k2, %eio : i64
          scf.yield %e : i64
        } else {
          %pr = layout.addr %m, @sntp_msg::@rx_ts : !llvm.ptr
          %t2 = llvm.call @be64_ld(%pr) : (!llvm.ptr) -> i64
          layout.store %t2, %out, @sntp_times::@t2 : i64, !llvm.ptr
          layout.store %t3, %out, @sntp_times::@t3 : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %eagain : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %eagain : i64
    }
    return %r : i64
  }

  func.func @sntp_offset(%t1: i64, %t2: i64, %t3: i64, %t4: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %a = arith.subi %t2, %t1 : i64
    %b = arith.subi %t3, %t4 : i64
    %s = arith.addi %a, %b : i64
    %r = arith.divsi %s, %c2 : i64
    return %r : i64
  }

  func.func @sntp_delay(%t1: i64, %t2: i64, %t3: i64, %t4: i64) -> i64 {
    %a = arith.subi %t4, %t1 : i64
    %b = arith.subi %t3, %t2 : i64
    %r = arith.subi %a, %b : i64
    return %r : i64
  }

  // v * ppb / 1e9 without overflow for any v (|ppb| <= 1e9).
  func.func private @scale(%v: i64, %ppb: i64) -> i64 {
    %cns = arith.constant 1000000000 : i64
    %q = arith.divsi %v, %cns : i64
    %rm = arith.remsi %v, %cns : i64
    %a = arith.muli %q, %ppb : i64
    %b0 = arith.muli %rm, %ppb : i64
    %b = arith.divsi %b0, %cns : i64
    %r = arith.addi %a, %b : i64
    return %r : i64
  }

  func.func @civil_at(%s: !llvm.ptr, %mono: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodata = arith.constant -61 : i64
    %syn = layout.load %s, @sntp_civil::@synced : !llvm.ptr -> i64
    %has = arith.cmpi ne, %syn, %c0 : i64
    %r = scf.if %has -> (i64) {
      %bm = layout.load %s, @sntp_civil::@base_mono : !llvm.ptr -> i64
      %bc = layout.load %s, @sntp_civil::@base_civil : !llvm.ptr -> i64
      %fq = layout.load %s, @sntp_civil::@freq_ppb : !llvm.ptr -> i64
      %sl = layout.load %s, @sntp_civil::@slew_ppb : !llvm.ptr -> i64
      %se = layout.load %s, @sntp_civil::@slew_end : !llvm.ptr -> i64
      %d = arith.subi %mono, %bm : i64
      %ft = func.call @scale(%d, %fq) : (i64, i64) -> i64
      %dur = arith.subi %se, %bm : i64
      %sd = arith.minsi %d, %dur : i64
      %st = func.call @scale(%sd, %sl) : (i64, i64) -> i64
      %v1 = arith.addi %bc, %d : i64
      %v2 = arith.addi %v1, %ft : i64
      %v3 = arith.addi %v2, %st : i64
      scf.yield %v3 : i64
    } else {
      scf.yield %enodata : i64
    }
    return %r : i64
  }

  func.func @civil_apply(%s: !llvm.ptr, %mono: i64, %local: i64, %off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2000 = arith.constant 2000 : i64
    %cns = arith.constant 1000000000 : i64
    %cstep = arith.constant 128000000 : i64
    %cmax = arith.constant 500000 : i64
    %cmin = arith.constant -500000 : i64
    %syn = layout.load %s, @sntp_civil::@synced : !llvm.ptr -> i64
    %n = layout.load %s, @sntp_civil::@updates : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    %neg = arith.cmpi slt, %off, %c0 : i64
    %noff = arith.subi %c0, %off : i64
    %mag = arith.select %neg, %noff, %off : i64
    %fresh = arith.cmpi eq, %syn, %c0 : i64
    %big = arith.cmpi sgt, %mag, %cstep : i64
    %step = arith.ori %fresh, %big : i1
    %r = scf.if %step -> (i64) {
      %tgt = arith.addi %local, %off : i64
      layout.store %c1, %s, @sntp_civil::@synced : i64, !llvm.ptr
      layout.store %mono, %s, @sntp_civil::@base_mono : i64, !llvm.ptr
      layout.store %tgt, %s, @sntp_civil::@base_civil : i64, !llvm.ptr
      layout.store %c0, %s, @sntp_civil::@slew_ppb : i64, !llvm.ptr
      layout.store %mono, %s, @sntp_civil::@slew_end : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      %prev = layout.load %s, @sntp_civil::@prev_update : !llvm.ptr -> i64
      %send = layout.load %s, @sntp_civil::@slew_end : !llvm.ptr -> i64
      %fq = layout.load %s, @sntp_civil::@freq_ppb : !llvm.ptr -> i64
      %dt = arith.subi %mono, %prev : i64
      %done = arith.cmpi sle, %send, %mono : i64
      %pos = arith.cmpi sgt, %dt, %c0 : i64
      %est = arith.andi %done, %pos : i1
      %nf = scf.if %est -> (i64) {
        %on = arith.muli %off, %cns : i64
        %adj = arith.divsi %on, %dt : i64
        %f1 = arith.addi %fq, %adj : i64
        %f2 = arith.minsi %f1, %cmax : i64
        %f3 = arith.maxsi %f2, %cmin : i64
        scf.yield %f3 : i64
      } else {
        scf.yield %fq : i64
      }
      %rate = arith.select %neg, %cmin, %cmax : i64
      %dur = arith.muli %mag, %c2000 : i64
      %end = arith.addi %mono, %dur : i64
      layout.store %nf, %s, @sntp_civil::@freq_ppb : i64, !llvm.ptr
      layout.store %mono, %s, @sntp_civil::@base_mono : i64, !llvm.ptr
      layout.store %local, %s, @sntp_civil::@base_civil : i64, !llvm.ptr
      layout.store %rate, %s, @sntp_civil::@slew_ppb : i64, !llvm.ptr
      layout.store %end, %s, @sntp_civil::@slew_end : i64, !llvm.ptr
      scf.yield %c1 : i64
    }
    layout.store %mono, %s, @sntp_civil::@prev_update : i64, !llvm.ptr
    layout.store %n1, %s, @sntp_civil::@updates : i64, !llvm.ptr
    return %r : i64
  }

  // Seqlock reader: consistent copy of the global clock into dst (64 B).
  func.func private @clk_snapshot(%dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %sz = layout.size @sntp_civil
    %nw = arith.divui %sz, %c8 : i64
    %gs = llvm.mlir.addressof @clk_seq : !llvm.ptr
    %gc = llvm.mlir.addressof @clk : !llvm.ptr
    scf.while : () -> () {
      %s0 = llvm.call @seq_read_begin(%gs) : (!llvm.ptr) -> i32
      scf.for %i = %c0 to %nw step %c1 : i64 {
        %sp = llvm.getelementptr %gc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %dp = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %dp : i64, !llvm.ptr
      }
      %retry = llvm.call @seq_read_retry(%gs, %s0) : (!llvm.ptr, i32) -> i1
      scf.condition(%retry)
    } do {
      scf.yield
    }
    return
  }

  // Applies one measurement to the global clock (writer side).
  func.func private @clk_update(%mono: i64, %local: i64, %off: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %sz = layout.size @sntp_civil
    %nw = arith.divui %sz, %c8 : i64
    %gs = llvm.mlir.addressof @clk_seq : !llvm.ptr
    %gc = llvm.mlir.addressof @clk : !llvm.ptr
    %gl = llvm.mlir.addressof @clk_lock : !llvm.ptr
    %cur = llvm.alloca %nw x i64 : (i64) -> !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%gl) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %nw step %c1 : i64 {
      %sp = llvm.getelementptr %gc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %sp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %dp = llvm.getelementptr %cur[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %dp : i64, !llvm.ptr
    }
    %was = layout.load %cur, @sntp_civil::@synced : !llvm.ptr -> i64
    %mode = func.call @civil_apply(%cur, %mono, %local, %off) : (!llvm.ptr, i64, i64, i64) -> i64
    llvm.call @seq_write_begin(%gs) : (!llvm.ptr) -> ()
    scf.for %j = %c0 to %nw step %c1 : i64 {
      %sp2 = llvm.getelementptr %cur[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v2 = llvm.load %sp2 : !llvm.ptr -> i64
      %dp2 = llvm.getelementptr %gc[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v2, %dp2 atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    }
    llvm.call @seq_write_end(%gs) : (!llvm.ptr) -> ()
    llvm.call @spin_unlock(%gl) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    // The first synchronisation since boot goes on the event bus.
    %first = arith.cmpi eq, %was, %c0 : i64
    scf.if %first {
      %k = layout.constant @EV_NTP_SYNC
      %civil = arith.addi %local, %off : i64
      %sec = arith.constant 1000000000 : i64
      %secs = arith.divsi %civil, %sec : i64
      %null = llvm.mlir.zero : !llvm.ptr
      %e = llvm.call @evbus_post(%k, %off, %secs, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    }
    return
  }

  func.func @civil_ns() -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %enodata = arith.constant -61 : i64
    %sz = layout.size @sntp_civil
    %nw = arith.divui %sz, %c8 : i64
    %snap = llvm.alloca %nw x i64 : (i64) -> !llvm.ptr
    func.call @clk_snapshot(%snap) : (!llvm.ptr) -> ()
    %syn = layout.load %snap, @sntp_civil::@synced : !llvm.ptr -> i64
    %has = arith.cmpi ne, %syn, %c0 : i64
    %r = scf.if %has -> (i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %v = func.call @civil_at(%snap, %now) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      %w = llvm.call @rtc_wall_ns() : () -> i64
      %ok = arith.cmpi sge, %w, %c0 : i64
      %v2 = arith.select %ok, %w, %enodata : i64
      scf.yield %v2 : i64
    }
    return %r : i64
  }

  // Local timeline reading at mono: the snapshot's civil clock when
  // synchronised, else mono + rtc_off.
  func.func private @local_at(%snap: !llvm.ptr, %mono: i64, %rtc_off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %syn = layout.load %snap, @sntp_civil::@synced : !llvm.ptr -> i64
    %has = arith.cmpi ne, %syn, %c0 : i64
    %r = scf.if %has -> (i64) {
      %v = func.call @civil_at(%snap, %mono) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      %v2 = arith.addi %mono, %rtc_off : i64
      scf.yield %v2 : i64
    }
    return %r : i64
  }

  // One exchange on connected socket s; w is 256 B of scratch:
  // packet 0..128, clock snapshot 128, from address 192, {T2, T3} 208,
  // source port 224.
  func.func private @exchange(%s: !llvm.ptr, %srv: !llvm.ptr, %sport: i64, %timeout: i64, %w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    // The packet area is everything before the snapshot.
    %c128 = layout.offset @sntp_scratch::@snap
    %clow = arith.constant 16777215 : i64
    %chigh = arith.constant -16777216 : i64
    %eagain = arith.constant -11 : i64
    %eio = arith.constant -5 : i64
    %etime = arith.constant -110 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %snap = layout.addr %w, @sntp_scratch::@snap : !llvm.ptr
    %from = layout.addr %w, @sntp_scratch::@from : !llvm.ptr
    %t23 = layout.addr %w, @sntp_scratch::@times : !llvm.ptr
    %pp = layout.addr %w, @sntp_scratch::@port : !llvm.ptr
    func.call @clk_snapshot(%snap) : (!llvm.ptr) -> ()
    %syn = layout.load %snap, @sntp_civil::@synced : !llvm.ptr -> i64
    %has = arith.cmpi ne, %syn, %c0 : i64
    %roff = scf.if %has -> (i64) {
      scf.yield %c0 : i64
    } else {
      %wall = llvm.call @rtc_wall_ns() : () -> i64
      %m0 = llvm.call @monotonic_ns() : () -> i64
      %rok = arith.cmpi sge, %wall, %c0 : i64
      %d = arith.subi %wall, %m0 : i64
      %o = arith.select %rok, %d, %c0 : i64
      scf.yield %o : i64
    }
    %mono1 = llvm.call @monotonic_ns() : () -> i64
    %l1 = func.call @local_at(%snap, %mono1, %roff) : (!llvm.ptr, i64, i64) -> i64
    %ntp1 = func.call @ntp_from_unix_ns(%l1) : (i64) -> i64
    %rnd = llvm.call @rng_u64() : () -> i64
    %lo = arith.andi %rnd, %clow : i64
    %hi = arith.andi %ntp1, %chigh : i64
    %tx = arith.ori %hi, %lo : i64
    %ql = func.call @sntp_build_query(%w, %c128, %tx) : (!llvm.ptr, i64, i64) -> i64
    %sent = llvm.call @udp_sendto(%s, %z, %c0, %w, %ql) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sbad = arith.cmpi slt, %sent, %c0 : i64
    %r = scf.if %sbad -> (i64) {
      scf.yield %sent : i64
    } else {
      %dl = arith.addi %mono1, %timeout : i64
      // (status, mono4): status 1 keeps waiting.
      %lp:2 = scf.while (%st = %c1, %m4 = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi eq, %st, %c1 : i64
        scf.condition(%more) %st, %m4 : i64, i64
      } do {
      ^bb0(%st0: i64, %m40: i64):
        %now = llvm.call @monotonic_ns() : () -> i64
        %rem = arith.subi %dl, %now : i64
        %over = arith.cmpi sle, %rem, %c0 : i64
        %nx:2 = scf.if %over -> (i64, i64) {
          scf.yield %etime, %m40 : i64, i64
        } else {
          %n = llvm.call @udp_recvfrom(%s, %w, %c128, %from, %pp, %rem) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
          %mono4 = llvm.call @monotonic_ns() : () -> i64
          %nbad = arith.cmpi slt, %n, %c0 : i64
          %rs = scf.if %nbad -> (i64) {
            scf.yield %n : i64
          } else {
            %same = llvm.call @ipa_eq(%from, %srv) : (!llvm.ptr, !llvm.ptr) -> i1
            %port = layout.load %w, @sntp_scratch::@port : !llvm.ptr -> i64
            %psrv = arith.cmpi eq, %port, %sport : i64
            %src = arith.andi %same, %psrv : i1
            %pr = scf.if %src -> (i64) {
              %v = func.call @sntp_parse_reply(%w, %n, %tx, %t23) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
              scf.yield %v : i64
            } else {
              scf.yield %eagain : i64
            }
            %foreign = arith.cmpi eq, %pr, %eagain : i64
            %ps = arith.select %foreign, %c1, %pr : i64
            scf.yield %ps : i64
          }
          scf.yield %rs, %mono4 : i64, i64
        }
        scf.yield %nx#0, %nx#1 : i64, i64
      }
      %ok = arith.cmpi eq, %lp#0, %c0 : i64
      %r2 = scf.if %ok -> (i64) {
        %l4 = func.call @local_at(%snap, %lp#1, %roff) : (!llvm.ptr, i64, i64) -> i64
        %n2 = layout.load %t23, @sntp_times::@t2 : !llvm.ptr -> i64
        %n3 = layout.load %t23, @sntp_times::@t3 : !llvm.ptr -> i64
        %t2 = func.call @ntp_to_unix_ns(%n2) : (i64) -> i64
        %t3 = func.call @ntp_to_unix_ns(%n3) : (i64) -> i64
        %off = func.call @sntp_offset(%l1, %t2, %t3, %l4) : (i64, i64, i64, i64) -> i64
        %del = func.call @sntp_delay(%l1, %t2, %t3, %l4) : (i64, i64, i64, i64) -> i64
        %dneg = arith.cmpi slt, %del, %c0 : i64
        %r3 = scf.if %dneg -> (i64) {
          scf.yield %eio : i64
        } else {
          func.call @clk_update(%lp#1, %l4, %off) : (i64, i64, i64) -> ()
          %k0 = arith.constant 0 : i64
          func.call @stat_put(%k0, %off) : (i64, i64) -> ()
          func.call @stat_put(%c1, %del) : (i64, i64) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %lp#0 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @sntp_sync(%srv: !llvm.ptr, %port: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %wsz = layout.size @sntp_scratch
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %tbad = arith.cmpi sle, %timeout, %c0 : i64
    %r = scf.if %tbad -> (i64) {
      scf.yield %einval : i64
    } else {
      %s = llvm.call @udp_open() : () -> !llvm.ptr
      %si = llvm.ptrtoint %s : !llvm.ptr to i64
      %nos = arith.cmpi eq, %si, %c0 : i64
      %r2 = scf.if %nos -> (i64) {
        scf.yield %enomem : i64
      } else {
        %cn = llvm.call @udp_connect(%s, %srv, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %cbad = arith.cmpi slt, %cn, %c0 : i64
        %r3 = scf.if %cbad -> (i64) {
          scf.yield %cn : i64
        } else {
          %w = llvm.call @alloc_zeroed(%wsz) : (i64) -> !llvm.ptr
          %wi = llvm.ptrtoint %w : !llvm.ptr to i64
          %now = arith.cmpi eq, %wi, %c0 : i64
          %r4 = scf.if %now -> (i64) {
            scf.yield %enomem : i64
          } else {
            %e = func.call @exchange(%s, %srv, %port, %timeout, %w) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
            llvm.call @free(%w) : (!llvm.ptr) -> ()
            scf.yield %e : i64
          }
          scf.yield %r4 : i64
        }
        llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @sntp_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %ssz = layout.size @sntp_civil
    %nw = arith.divui %ssz, %c8 : i64
    %snap = llvm.alloca %nw x i64 : (i64) -> !llvm.ptr
    func.call @clk_snapshot(%snap) : (!llvm.ptr) -> ()
    %n = layout.load %snap, @sntp_civil::@updates : !llvm.ptr -> i64
    %fq = layout.load %snap, @sntp_civil::@freq_ppb : !llvm.ptr -> i64
    %g = llvm.mlir.addressof @sntp_stats : !llvm.ptr
    %is4 = arith.cmpi eq, %k, %c4 : i64
    %lt2 = arith.cmpi ult, %k, %c2 : i64
    %direct = arith.ori %lt2, %is4 : i1
    %r = scf.if %direct -> (i64) {
      %idx = arith.select %is4, %c2, %k : i64
      %p = llvm.getelementptr %g[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      %is2 = arith.cmpi eq, %k, %c2 : i64
      %is3 = arith.cmpi eq, %k, %c3 : i64
      %v3 = arith.select %is3, %fq, %einval : i64
      %v2 = arith.select %is2, %n, %v3 : i64
      scf.yield %v2 : i64
    }
    return %r : i64
  }

  // Background synchronisation task (arg: @sntp_task_arg, freed here).
  // Ends only when sleep_ns cannot arm a timer (-ENOMEM).
  func.func private @sntp_main(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c5s = arith.constant 5000000000 : i64
    %c16s = arith.constant 16000000000 : i64
    %c64s = arith.constant 64000000000 : i64
    %cmax = arith.constant 1024000000000 : i64
    %enomem = arith.constant -12 : i64
    %c1 = arith.constant 1 : i64
    %eacces = arith.constant -13 : i64
    %ebusy = arith.constant -16 : i64
    %addr = layout.addr %a, @sntp_task_arg::@addr : !llvm.ptr
    // The server that answered DENY / RSTR (valid while %dn is 1).
    %den = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %den : i64, !llvm.ptr
    %den8 = llvm.getelementptr %den[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %den8 : i64, !llvm.ptr
    %lp:3 = scf.while (%ivl = %c64s, %res = %c0, %dn = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi eq, %res, %c0 : i64
      scf.condition(%more) %ivl, %res, %dn : i64, i64, i64
    } do {
    ^bb0(%ivl0: i64, %res0: i64, %dn0: i64):
      // The server in effect now (configured, else DHCP option 42).
      %port = llvm.call @net_ntp(%addr) : (!llvm.ptr) -> i64
      %have = arith.cmpi sge, %port, %c0 : i64
      %hd = arith.cmpi ne, %dn0, %c0 : i64
      %same = llvm.call @ipa_eq(%addr, %den) : (!llvm.ptr, !llvm.ptr) -> i1
      %barred = arith.andi %hd, %same : i1
      %r2 = scf.if %have -> (i64) {
        // RFC 5905 §7.4: no more packets to a server that sent DENY or
        // RSTR (until another server is in effect).
        %y = scf.if %barred -> (i64) {
          scf.yield %eacces : i64
        } else {
          %z = func.call @sntp_sync(%addr, %port, %c5s) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %z : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %port : i64
      }
      %ok = arith.cmpi eq, %r2, %c0 : i64
      %denied = arith.cmpi eq, %r2, %eacces : i64
      %slow = arith.cmpi eq, %r2, %ebusy : i64
      scf.if %denied {
        llvm.call @ipa_copy(%den, %addr) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %ndn = arith.select %denied, %c1, %dn0 : i64
      func.call @stat_put(%c2, %r2) : (i64, i64) -> ()
      // Success and RATE double the interval (RATE: poll less often,
      // RFC 5905 §7.4); a denied server is looked at again after the
      // interval in case another one took over; other errors retry after
      // 16 s.
      %dbl = arith.muli %ivl0, %c2 : i64
      %capd = arith.minsi %dbl, %cmax : i64
      %grow = arith.ori %ok, %slow : i1
      %nivl = arith.select %grow, %capd, %ivl0 : i64
      %keep = arith.ori %grow, %denied : i1
      %sl0 = arith.select %slow, %capd, %ivl0 : i64
      %sl = arith.select %keep, %sl0, %c16s : i64
      %slept = llvm.call @sleep_ns(%sl) : (i64) -> i1
      %nres = arith.select %slept, %c0, %enomem : i64
      scf.yield %nivl, %nres, %ndn : i64, i64, i64
    }
    func.call @stat_put(%c2, %lp#1) : (i64, i64) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @sntp_running : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %lp#1 : i64
  }

  func.func @sntp_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %asz = layout.size @sntp_task_arg
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %g = llvm.mlir.addressof @sntp_running : !llvm.ptr
    %x = llvm.cmpxchg %g, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    %r = scf.if %won -> (i64) {
      %a = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
      %ai = llvm.ptrtoint %a : !llvm.ptr to i64
      %nomem = arith.cmpi eq, %ai, %c0 : i64
      %r3 = scf.if %nomem -> (i64) {
        llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.yield %enomem : i64
      } else {
        %t = work.spawn @sntp_main(%a) batch
        %ti = llvm.ptrtoint %t : !llvm.ptr to i64
        %fail = arith.cmpi eq, %ti, %c0 : i64
        scf.if %fail {
          llvm.call @free(%a) : (!llvm.ptr) -> ()
          llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        }
        %rr = arith.select %fail, %enomem, %c0 : i64
        scf.yield %rr : i64
      }
      scf.yield %r3 : i64
    } else {
      scf.yield %ebusy : i64
    }
    return %r : i64
  }
}
