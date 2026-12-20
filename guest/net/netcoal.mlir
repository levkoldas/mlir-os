// virtio-net notification coalescing with adaptive interrupt moderation
// (virtio 1.3 §5.1.6.5.6 Notifications Coalescing; spec §10.2).
//
// Negotiated by net/netdrv.mlir: VIRTIO_NET_F_VQ_NOTF_COAL (52) gives
// per-virtqueue parameters (VIRTIO_NET_CTRL_NOTF_COAL class 6, VQ_SET 2
// {le16 vq_index, le16 reserved, le32 max_packets, le32 max_usecs}, VQ_GET
// 3 {le16 vq_index, le16 reserved} answered with {le32 max_packets, le32
// max_usecs} after the ack); VIRTIO_NET_F_NOTF_COAL (53) alone gives only
// the global TX_SET 0 / RX_SET 1 {le32 max_packets, le32 max_usecs}.  The
// device holds a queue's used-buffer notification until max_packets
// buffers completed or max_usecs passed since the first of them.
//
// Transmit: one static setting at start, the net_dim default transmit
// profile {8 us, 64 packets} (TX_SET, or VQ_SET on every transmit queue
// with VQ_NOTF_COAL only).
//
// Receive: adaptive moderation after Linux net_dim (lib/dim/net_dim.c,
// "DIM: Dynamic Interrupt Moderation", Tal Gilboa, netdev 2.1, 2017).  Each
// receive queue samples {interrupts of its MSI-X entry, frames, bytes} as
// its receive task polls (netcoal_rx_sample); after 64 interrupts
// (DIM_NEVENTS) it computes frames/ms, bytes/ms and interrupts/ms over the
// window and compares them with the previous window (a change counts when
// it exceeds 10 %: bytes/ms first, then frames/ms, then fewer
// interrupts/ms is better).  The tuner walks the RX EQE profile table
// max_usecs {1, 8, 64, 128, 256} (net_dim's NET_DIM_RX_EQE_PROFILES,
// starting at index 1): it keeps stepping in its direction while the rate
// improves, turns when it does not, parks "on top" between two profiles it
// oscillated over (leaving when the rate changes) and parks "tired" for 10
// windows after 10 steps.  max_packets is 64 in every profile (net_dim's
// 256 capped at half the 128 receive buffers netdrv keeps posted, so the
// device signals before the ring drains).  A changed profile is applied
// with VQ_SET to that queue; with NOTF_COAL only, queue 0's tuner drives
// RX_SET for every queue.  Setting explicit parameters (net_coal_set) stops
// a queue's tuner, like `ethtool -C adaptive-rx off rx-usecs ...`.
//
// Control commands are serialised by a sleeping flag (they block on the
// control queue), so a tuner decision never overtakes an explicit setting.
// Costs: O(1) per poll sample and per window decision, one control command
// per profile change; O(pairs) commands at start.
//
// API (errors are negative errno values):
//   netcoal_start() -> 0|err    after DRIVER_OK and steering (netdrv
//       net_probe): transmit setting, initial receive profile; 0 without
//       either feature (coalescing stays off)
//   netcoal_rx_sample(pair, frames, bytes)   from net_rx_poll (the pair's
//       receive task, the single consumer)
//   net_coal_set(pair, usecs, packets) -> 0|err   explicit receive
//       parameters for pair (all pairs with NOTF_COAL only); usecs < 0
//       re-enables the tuner; -EOPNOTSUPP without coalescing, -EINVAL for a
//       pair out of range or a value above 2^32 - 1, -EIO when the device
//       refused
//   net_coal_get(pair, out4) -> 0|err   out4 = {max_usecs, max_packets,
//       adaptive, profile index}; the parameters are read back from the
//       device with VQ_GET (the driver's last RX_SET with NOTF_COAL only)
module {
  llvm.mlir.global internal @nc_mode(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @nc_busy(0 : i64) {alignment = 8 : i64} : i64
  // MAX_CPUS (64) @net_coal records of 192 bytes, one per pair.
  llvm.mlir.global internal @nc_state(dense<0> : tensor<1536xi64>) {alignment = 64 : i64} : !llvm.array<1536 x i64>
  llvm.mlir.global internal constant @nc_usecs(dense<[1, 8, 64, 128, 256]> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @nc_fail("net: coalescing update failed \00")
  llvm.func @net_ctrl(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @net_ctrl_reply(i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @net_features() -> i64
  llvm.func @net_pairs() -> i64
  llvm.func @net_pair_stat(i64, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  //===-- state and serialisation -------------------------------------===//

  func.func private @st(%k: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @nc_state : !llvm.ptr
    %sz = layout.size @net_coal
    %o = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @lock() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nap = arith.constant 20000 : i64
    %true = arith.constant true
    %g = llvm.mlir.addressof @nc_busy : !llvm.ptr
    scf.while : () -> () {
      %pair = llvm.cmpxchg %g, %c0, %c1 acquire monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
      %busy = arith.xori %ok, %true : i1
      scf.if %busy {
        %s = llvm.call @sleep_ns(%nap) : (i64) -> i1
      }
      scf.condition(%busy)
    } do {
      scf.yield
    }
    return
  }

  func.func private @unlock() {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @nc_busy : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  //===-- control commands (§5.1.6.5.6) -------------------------------===//

  // TX_SET / RX_SET (vq ignored) or VQ_SET of queue vq.
  func.func private @coal_set(%cmd: i64, %vq: i64, %pkts: i64, %usecs: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %buf = llvm.alloca %c12 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %isvq = arith.cmpi eq, %cmd, %c2 : i64
    scf.if %isvq {
      %v16 = arith.trunci %vq : i64 to i16
      llvm.store %v16, %buf {alignment = 1 : i64} : i16, !llvm.ptr
      %z16 = arith.constant 0 : i16
      %r = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %z16, %r {alignment = 1 : i64} : i16, !llvm.ptr
    }
    %c0 = arith.constant 0 : i64
    %pp = arith.select %isvq, %c4, %c0 : i64
    %pk = llvm.getelementptr %buf[%pp] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p32 = arith.trunci %pkts : i64 to i32
    llvm.store %p32, %pk {alignment = 1 : i64} : i32, !llvm.ptr
    %up = arith.addi %pp, %c4 : i64
    %us = llvm.getelementptr %buf[%up] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u32 = arith.trunci %usecs : i64 to i32
    llvm.store %u32, %us {alignment = 1 : i64} : i32, !llvm.ptr
    %len = arith.select %isvq, %c12, %c8 : i64
    %e = llvm.call @net_ctrl(%c6, %cmd, %buf, %len) : (i64, i64, !llvm.ptr, i64) -> i64
    return %e : i64
  }

  // Receive parameters of pair k: VQ_SET of receiveq k (mode 2) or RX_SET
  // (mode 1); recorded in the queue's state on success.
  func.func private @rx_apply(%mode: i64, %k: i64, %usecs: i64, %pkts: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %pervq = arith.cmpi eq, %mode, %c2 : i64
    %cmd = arith.select %pervq, %c2, %c1 : i64
    %vq = arith.muli %k, %c2 : i64
    %e = func.call @coal_set(%cmd, %vq, %pkts, %usecs) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    scf.if %ok {
      %q = arith.select %pervq, %k, %c0 : i64
      %s = func.call @st(%q) : (i64) -> !llvm.ptr
      layout.store %usecs, %s, @net_coal::@usecs : i64, !llvm.ptr
      layout.store %pkts, %s, @net_coal::@pkts : i64, !llvm.ptr
    }
    return %e : i64
  }

  func.func private @profile_usecs(%ix: i64) -> i64 {
    %g = llvm.mlir.addressof @nc_usecs : !llvm.ptr
    %p = llvm.getelementptr %g[0, %ix] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<5 x i64>
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  //===-- start ---------------------------------------------------------===//

  func.func @netcoal_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %fvq = arith.constant 4503599627370496 : i64
    %fgl = arith.constant 9007199254740992 : i64
    %feat = llvm.call @net_features() : () -> i64
    %np = llvm.call @net_pairs() : () -> i64
    %vqb = arith.andi %feat, %fvq : i64
    %glb = arith.andi %feat, %fgl : i64
    %hasvq = arith.cmpi ne, %vqb, %c0 : i64
    %hasgl = arith.cmpi ne, %glb, %c0 : i64
    %m1 = arith.select %hasgl, %c1, %c0 : i64
    %mode = arith.select %hasvq, %c2, %m1 : i64
    %off = arith.cmpi eq, %mode, %c0 : i64
    %r = scf.if %off -> (i64) {
      scf.yield %c0 : i64
    } else {
      // Transmit: net_dim's default TX profile {8 us, 64 packets}.
      %etx = scf.if %hasgl -> (i64) {
        %e = func.call @coal_set(%c0, %c0, %c64, %c8) : (i64, i64, i64, i64) -> i64
        scf.yield %e : i64
      } else {
        %e = scf.for %k = %c0 to %np step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %bad = arith.cmpi ne, %acc, %c0 : i64
          %x = scf.if %bad -> (i64) {
            scf.yield %acc : i64
          } else {
            %v2 = arith.muli %k, %c2 : i64
            %vq = arith.addi %v2, %c1 : i64
            %y = func.call @coal_set(%c2, %vq, %c64, %c8) : (i64, i64, i64, i64) -> i64
            scf.yield %y : i64
          }
          scf.yield %x : i64
        }
        scf.yield %e : i64
      }
      // Receive: tuners at profile 1, going right.
      %one = arith.cmpi eq, %mode, %c1 : i64
      %nq = arith.select %one, %c1, %np : i64
      %u1 = func.call @profile_usecs(%c1) : (i64) -> i64
      %erx = scf.for %k = %c0 to %nq step %c1 iter_args(%acc = %etx) -> (i64) : i64 {
        %s = func.call @st(%k) : (i64) -> !llvm.ptr
        layout.store %c1, %s, @net_coal::@ix : i64, !llvm.ptr
        layout.store %c2, %s, @net_coal::@tune : i64, !llvm.ptr
        layout.store %c1, %s, @net_coal::@adaptive atomic release : i64, !llvm.ptr
        %bad = arith.cmpi ne, %acc, %c0 : i64
        %x = scf.if %bad -> (i64) {
          scf.yield %acc : i64
        } else {
          %y = func.call @rx_apply(%mode, %k, %u1, %c64) : (i64, i64, i64, i64) -> i64
          scf.yield %y : i64
        }
        scf.yield %x : i64
      }
      %ok = arith.cmpi eq, %erx, %c0 : i64
      scf.if %ok {
        %gm = llvm.mlir.addressof @nc_mode : !llvm.ptr
        llvm.store %mode, %gm atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      scf.yield %erx : i64
    }
    return %r : i64
  }

  //===-- net_dim tuner ---------------------------------------------------===//

  // 100 * |v - r| / r > 10 (IS_SIGNIFICANT_DIFF), false for r = 0.
  func.func private @sig(%v: i64, %r: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %gt = arith.cmpi ugt, %v, %r : i64
    %d1 = arith.subi %v, %r : i64
    %d2 = arith.subi %r, %v : i64
    %d = arith.select %gt, %d1, %d2 : i64
    %nz = arith.cmpi ne, %r, %c0 : i64
    %one = arith.constant 1 : i64
    %rr = arith.maxui %r, %one : i64
    %h = arith.muli %d, %c100 : i64
    %q = arith.divui %h, %rr : i64
    %big = arith.cmpi ugt, %q, %c10 : i64
    %s = arith.andi %nz, %big : i1
    return %s : i1
  }

  // net_dim_stats_compare: 1 better, -1 worse, 0 same.
  func.func private @compare(%s: !llvm.ptr, %pp: i64, %bp: i64, %ep: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %ppp = layout.load %s, @net_coal::@p_ppms : !llvm.ptr -> i64
    %pbp = layout.load %s, @net_coal::@p_bpms : !llvm.ptr -> i64
    %pep = layout.load %s, @net_coal::@p_epms : !llvm.ptr -> i64
    %se = func.call @sig(%ep, %pep) : (i64, i64) -> i1
    %elt = arith.cmpi ult, %ep, %pep : i64
    %ec = arith.select %elt, %c1, %m1 : i64
    %r0 = arith.select %se, %ec, %c0 : i64
    %pz = arith.cmpi eq, %ppp, %c0 : i64
    %pnz = arith.cmpi ne, %pp, %c0 : i64
    %pnew = arith.select %pnz, %c1, %c0 : i64
    %sp = func.call @sig(%pp, %ppp) : (i64, i64) -> i1
    %pgt = arith.cmpi ugt, %pp, %ppp : i64
    %pc = arith.select %pgt, %c1, %m1 : i64
    %r1a = arith.select %sp, %pc, %r0 : i64
    %r1 = arith.select %pz, %pnew, %r1a : i64
    %bz = arith.cmpi eq, %pbp, %c0 : i64
    %bnz = arith.cmpi ne, %bp, %c0 : i64
    %bnew = arith.select %bnz, %c1, %c0 : i64
    %sb = func.call @sig(%bp, %pbp) : (i64, i64) -> i1
    %bgt = arith.cmpi ugt, %bp, %pbp : i64
    %bc = arith.select %bgt, %c1, %m1 : i64
    %r2a = arith.select %sb, %bc, %r1 : i64
    %r2 = arith.select %bz, %bnew, %r2a : i64
    return %r2 : i64
  }

  // net_dim_step: 0 stepped, 1 too tired, 2 on the table's edge.
  func.func private @step(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %t = layout.load %s, @net_coal::@tired : !llvm.ptr -> i64
    %tt = arith.cmpi eq, %t, %c10 : i64
    %r = scf.if %tt -> (i64) {
      scf.yield %c1 : i64
    } else {
      %t1 = arith.addi %t, %c1 : i64
      layout.store %t1, %s, @net_coal::@tired : i64, !llvm.ptr
      %tune = layout.load %s, @net_coal::@tune : !llvm.ptr -> i64
      %ix = layout.load %s, @net_coal::@ix : !llvm.ptr -> i64
      %right = arith.cmpi eq, %tune, %c2 : i64
      %x = scf.if %right -> (i64) {
        %edge = arith.cmpi eq, %ix, %c4 : i64
        %y = scf.if %edge -> (i64) {
          scf.yield %c2 : i64
        } else {
          %i1 = arith.addi %ix, %c1 : i64
          layout.store %i1, %s, @net_coal::@ix : i64, !llvm.ptr
          %n = layout.load %s, @net_coal::@steps_r : !llvm.ptr -> i64
          %n1 = arith.addi %n, %c1 : i64
          layout.store %n1, %s, @net_coal::@steps_r : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %y : i64
      } else {
        %edge = arith.cmpi eq, %ix, %c0 : i64
        %y = scf.if %edge -> (i64) {
          scf.yield %c2 : i64
        } else {
          %i1 = arith.subi %ix, %c1 : i64
          layout.store %i1, %s, @net_coal::@ix : i64, !llvm.ptr
          %n = layout.load %s, @net_coal::@steps_l : !llvm.ptr -> i64
          %n1 = arith.addi %n, %c1 : i64
          layout.store %n1, %s, @net_coal::@steps_l : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // dim_park_on_top (tired 0) / dim_park_tired (tired kept): steps cleared.
  func.func private @park(%s: !llvm.ptr, %top: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %c0, %s, @net_coal::@steps_r : i64, !llvm.ptr
    layout.store %c0, %s, @net_coal::@steps_l : i64, !llvm.ptr
    %tune = arith.select %top, %c0, %c1 : i64
    layout.store %tune, %s, @net_coal::@tune : i64, !llvm.ptr
    scf.if %top {
      layout.store %c0, %s, @net_coal::@tired : i64, !llvm.ptr
    }
    return
  }

  // net_dim_exit_parking: go left unless at profile 0, and step.
  func.func private @exit_parking(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ix = layout.load %s, @net_coal::@ix : !llvm.ptr -> i64
    %nz = arith.cmpi ne, %ix, %c0 : i64
    %tune = arith.select %nz, %c3, %c2 : i64
    layout.store %tune, %s, @net_coal::@tune : i64, !llvm.ptr
    %r = func.call @step(%s) : (!llvm.ptr) -> i64
    return
  }

  // net_dim_decision for the window's rates; true when the profile changed.
  func.func private @decide(%s: !llvm.ptr, %pp: i64, %bp: i64, %ep: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %false = arith.constant false
    %tune0 = layout.load %s, @net_coal::@tune : !llvm.ptr -> i64
    %ix0 = layout.load %s, @net_coal::@ix : !llvm.ptr -> i64
    %ti = arith.index_cast %tune0 : i64 to index
    scf.index_switch %ti
    case 0 {
      %c = func.call @compare(%s, %pp, %bp, %ep) : (!llvm.ptr, i64, i64, i64) -> i64
      %ch = arith.cmpi ne, %c, %c0 : i64
      scf.if %ch {
        func.call @exit_parking(%s) : (!llvm.ptr) -> ()
      }
      scf.yield
    }
    case 1 {
      %t = layout.load %s, @net_coal::@tired : !llvm.ptr -> i64
      %t1 = arith.subi %t, %c1 : i64
      layout.store %t1, %s, @net_coal::@tired : i64, !llvm.ptr
      %done = arith.cmpi eq, %t1, %c0 : i64
      scf.if %done {
        func.call @exit_parking(%s) : (!llvm.ptr) -> ()
      }
      scf.yield
    }
    default {
      %c = func.call @compare(%s, %pp, %bp, %ep) : (!llvm.ptr, i64, i64, i64) -> i64
      %notbetter = arith.cmpi ne, %c, %c1 : i64
      // dim_turn: reverse, clearing the steps of the new direction.
      scf.if %notbetter {
        %right = arith.cmpi eq, %tune0, %c2 : i64
        scf.if %right {
          layout.store %c3, %s, @net_coal::@tune : i64, !llvm.ptr
          layout.store %c0, %s, @net_coal::@steps_l : i64, !llvm.ptr
        } else {
          layout.store %c2, %s, @net_coal::@tune : i64, !llvm.ptr
          layout.store %c0, %s, @net_coal::@steps_r : i64, !llvm.ptr
        }
      }
      // dim_on_top: one step back after more than one step out.
      %tune = layout.load %s, @net_coal::@tune : !llvm.ptr -> i64
      %sr = layout.load %s, @net_coal::@steps_r : !llvm.ptr -> i64
      %sl = layout.load %s, @net_coal::@steps_l : !llvm.ptr -> i64
      %goright = arith.cmpi eq, %tune, %c2 : i64
      %slm = arith.cmpi ugt, %sl, %c1 : i64
      %sr1 = arith.cmpi eq, %sr, %c1 : i64
      %srm = arith.cmpi ugt, %sr, %c1 : i64
      %sl1 = arith.cmpi eq, %sl, %c1 : i64
      %topr = arith.andi %slm, %sr1 : i1
      %topl = arith.andi %srm, %sl1 : i1
      %top = arith.select %goright, %topr, %topl : i1
      scf.if %top {
        func.call @park(%s, %true) : (!llvm.ptr, i1) -> ()
      } else {
        %r = func.call @step(%s) : (!llvm.ptr) -> i64
        %edge = arith.cmpi eq, %r, %c2 : i64
        %tired = arith.cmpi eq, %r, %c1 : i64
        scf.if %edge {
          func.call @park(%s, %true) : (!llvm.ptr, i1) -> ()
        }
        scf.if %tired {
          func.call @park(%s, %false) : (!llvm.ptr, i1) -> ()
        }
      }
      scf.yield
    }
    %tune1 = layout.load %s, @net_coal::@tune : !llvm.ptr -> i64
    %wastop = arith.cmpi eq, %tune0, %c0 : i64
    %istop = arith.cmpi eq, %tune1, %c0 : i64
    %stay = arith.andi %wastop, %istop : i1
    %keep = arith.xori %stay, %true : i1
    scf.if %keep {
      layout.store %pp, %s, @net_coal::@p_ppms : i64, !llvm.ptr
      layout.store %bp, %s, @net_coal::@p_bpms : i64, !llvm.ptr
      layout.store %ep, %s, @net_coal::@p_epms : i64, !llvm.ptr
    }
    %ix1 = layout.load %s, @net_coal::@ix : !llvm.ptr -> i64
    %changed = arith.cmpi ne, %ix1, %ix0 : i64
    return %changed : i1
  }

  // ceil(n * 1000 / us).
  func.func private @per_ms(%n: i64, %us: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c1000 = arith.constant 1000 : i64
    %a = arith.muli %n, %c1000 : i64
    %b = arith.addi %a, %us : i64
    %b1 = arith.subi %b, %c1 : i64
    %q = arith.divui %b1, %us : i64
    return %q : i64
  }

  func.func private @window_open(%s: !llvm.ptr, %ev: i64, %now: i64) {
    %c1 = arith.constant 1 : i64
    %p = layout.load %s, @net_coal::@pkts_ctr : !llvm.ptr -> i64
    %b = layout.load %s, @net_coal::@bytes_ctr : !llvm.ptr -> i64
    layout.store %ev, %s, @net_coal::@s_ev : i64, !llvm.ptr
    layout.store %p, %s, @net_coal::@s_pkts : i64, !llvm.ptr
    layout.store %b, %s, @net_coal::@s_bytes : i64, !llvm.ptr
    layout.store %now, %s, @net_coal::@s_us : i64, !llvm.ptr
    layout.store %c1, %s, @net_coal::@measuring : i64, !llvm.ptr
    return
  }

  func.func @netcoal_rx_sample(%k: i64, %n: i64, %bytes: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %gm = llvm.mlir.addressof @nc_mode : !llvm.ptr
    %mode = llvm.load %gm atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %pervq = arith.cmpi eq, %mode, %c2 : i64
    %glob = arith.cmpi eq, %mode, %c1 : i64
    %k0 = arith.cmpi eq, %k, %c0 : i64
    %g0 = arith.andi %glob, %k0 : i1
    %tuned = arith.ori %pervq, %g0 : i1
    scf.if %tuned {
      %s = func.call @st(%k) : (i64) -> !llvm.ptr
      %p0 = layout.load %s, @net_coal::@pkts_ctr : !llvm.ptr -> i64
      %p1 = arith.addi %p0, %n : i64
      layout.store %p1, %s, @net_coal::@pkts_ctr : i64, !llvm.ptr
      %b0 = layout.load %s, @net_coal::@bytes_ctr : !llvm.ptr -> i64
      %b1 = arith.addi %b0, %bytes : i64
      layout.store %b1, %s, @net_coal::@bytes_ctr : i64, !llvm.ptr
      %ad = layout.load %s, @net_coal::@adaptive atomic acquire : !llvm.ptr -> i64
      %on = arith.cmpi ne, %ad, %c0 : i64
      scf.if %on {
        %ev = llvm.call @net_pair_stat(%k, %c3) : (i64, i64) -> i64
        %ns = llvm.call @monotonic_ns() : () -> i64
        %now = arith.divui %ns, %c1000 : i64
        %meas = layout.load %s, @net_coal::@measuring : !llvm.ptr -> i64
        %open = arith.cmpi ne, %meas, %c0 : i64
        scf.if %open {
          %sev = layout.load %s, @net_coal::@s_ev : !llvm.ptr -> i64
          %nev = arith.subi %ev, %sev : i64
          %full = arith.cmpi uge, %nev, %c64 : i64
          scf.if %full {
            %sus = layout.load %s, @net_coal::@s_us : !llvm.ptr -> i64
            %dt = arith.subi %now, %sus : i64
            %timed = arith.cmpi ugt, %dt, %c0 : i64
            scf.if %timed {
              %sp = layout.load %s, @net_coal::@s_pkts : !llvm.ptr -> i64
              %sb = layout.load %s, @net_coal::@s_bytes : !llvm.ptr -> i64
              %dp = arith.subi %p1, %sp : i64
              %db = arith.subi %b1, %sb : i64
              %pp = func.call @per_ms(%dp, %dt) : (i64, i64) -> i64
              %bp = func.call @per_ms(%db, %dt) : (i64, i64) -> i64
              %ep = func.call @per_ms(%nev, %dt) : (i64, i64) -> i64
              %ch = func.call @decide(%s, %pp, %bp, %ep) : (!llvm.ptr, i64, i64, i64) -> i1
              scf.if %ch {
                func.call @lock() : () -> ()
                %ad2 = layout.load %s, @net_coal::@adaptive atomic acquire : !llvm.ptr -> i64
                %still = arith.cmpi ne, %ad2, %c0 : i64
                scf.if %still {
                  %ix = layout.load %s, @net_coal::@ix : !llvm.ptr -> i64
                  %u = func.call @profile_usecs(%ix) : (i64) -> i64
                  %e = func.call @rx_apply(%mode, %k, %u, %c64) : (i64, i64, i64, i64) -> i64
                  %bad = arith.cmpi ne, %e, %c0 : i64
                  scf.if %bad {
                    %m = llvm.mlir.addressof @nc_fail : !llvm.ptr
                    llvm.call @puts(%m) : (!llvm.ptr) -> ()
                    llvm.call @putu64(%e) : (i64) -> ()
                    %nl = arith.constant 10 : i8
                    llvm.call @putc(%nl) : (i8) -> ()
                  }
                }
                func.call @unlock() : () -> ()
              }
            }
            func.call @window_open(%s, %ev, %now) : (!llvm.ptr, i64, i64) -> ()
          }
        } else {
          func.call @window_open(%s, %ev, %now) : (!llvm.ptr, i64, i64) -> ()
        }
      } else {
        layout.store %c0, %s, @net_coal::@measuring : i64, !llvm.ptr
      }
    }
    return
  }

  //===-- explicit parameters and read-back ------------------------------===//

  // -EOPNOTSUPP without coalescing, -EINVAL for a pair out of range, else
  // 0 and the state index (pair, 0 with NOTF_COAL only) in *q.
  func.func private @check(%k: i64, %q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %eop = arith.constant -95 : i64
    %einval = arith.constant -22 : i64
    %gm = llvm.mlir.addressof @nc_mode : !llvm.ptr
    %mode = llvm.load %gm atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %np = llvm.call @net_pairs() : () -> i64
    %off = arith.cmpi eq, %mode, %c0 : i64
    %inr = arith.cmpi ult, %k, %np : i64
    %pervq = arith.cmpi eq, %mode, %c2 : i64
    %qi = arith.select %pervq, %k, %c0 : i64
    llvm.store %qi, %q : i64, !llvm.ptr
    %e1 = arith.select %inr, %c0, %einval : i64
    %e = arith.select %off, %eop, %e1 : i64
    return %e : i64
  }

  func.func @net_coal_set(%k: i64, %usecs: i64, %pkts: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %max = arith.constant 4294967295 : i64
    %q = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %e0 = func.call @check(%k, %q) : (i64, !llvm.ptr) -> i64
    %adapt = arith.cmpi slt, %usecs, %c0 : i64
    %ubig = arith.cmpi sgt, %usecs, %max : i64
    %pbig = arith.cmpi ugt, %pkts, %max : i64
    %true = arith.constant true
    %explicit = arith.xori %adapt, %true : i1
    %big0 = arith.andi %explicit, %pbig : i1
    %big = arith.ori %ubig, %big0 : i1
    %e1 = arith.select %big, %einval, %e0 : i64
    %go = arith.cmpi eq, %e1, %c0 : i64
    %r = scf.if %go -> (i64) {
      %qi = llvm.load %q : !llvm.ptr -> i64
      %s = func.call @st(%qi) : (i64) -> !llvm.ptr
      %gm = llvm.mlir.addressof @nc_mode : !llvm.ptr
      %mode = llvm.load %gm atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      func.call @lock() : () -> ()
      %e = scf.if %adapt -> (i64) {
        %ix = layout.load %s, @net_coal::@ix : !llvm.ptr -> i64
        %u = func.call @profile_usecs(%ix) : (i64) -> i64
        %x = func.call @rx_apply(%mode, %k, %u, %c64) : (i64, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %x, %c0 : i64
        scf.if %ok {
          layout.store %c1, %s, @net_coal::@adaptive atomic release : i64, !llvm.ptr
        }
        scf.yield %x : i64
      } else {
        layout.store %c0, %s, @net_coal::@adaptive atomic release : i64, !llvm.ptr
        %x = func.call @rx_apply(%mode, %k, %usecs, %pkts) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      func.call @unlock() : () -> ()
      scf.yield %e : i64
    } else {
      scf.yield %e1 : i64
    }
    return %r : i64
  }

  func.func @net_coal_get(%k: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %q = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %e0 = func.call @check(%k, %q) : (i64, !llvm.ptr) -> i64
    %go = arith.cmpi eq, %e0, %c0 : i64
    %r = scf.if %go -> (i64) {
      %qi = llvm.load %q : !llvm.ptr -> i64
      %s = func.call @st(%qi) : (i64) -> !llvm.ptr
      %gm = llvm.mlir.addressof @nc_mode : !llvm.ptr
      %mode = llvm.load %gm atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %pervq = arith.cmpi eq, %mode, %c2 : i64
      %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
      func.call @lock() : () -> ()
      %e = scf.if %pervq -> (i64) {
        %req = llvm.alloca %c4 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
        %res = llvm.alloca %c8 x i8 {alignment = 4 : i64} : (i64) -> !llvm.ptr
        %vq = arith.muli %k, %c2 : i64
        %v16 = arith.trunci %vq : i64 to i16
        llvm.store %v16, %req {alignment = 1 : i64} : i16, !llvm.ptr
        %z16 = arith.constant 0 : i16
        %rp = llvm.getelementptr %req[2] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %z16, %rp {alignment = 1 : i64} : i16, !llvm.ptr
        %x = llvm.call @net_ctrl_reply(%c6, %c3, %req, %c4, %res, %c8) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %x, %c0 : i64
        scf.if %ok {
          %p32 = llvm.load %res {alignment = 1 : i64} : !llvm.ptr -> i32
          %up = llvm.getelementptr %res[4] : (!llvm.ptr) -> !llvm.ptr, i8
          %u32 = llvm.load %up {alignment = 1 : i64} : !llvm.ptr -> i32
          %p = arith.extui %p32 : i32 to i64
          %u = arith.extui %u32 : i32 to i64
          llvm.store %u, %out : i64, !llvm.ptr
          llvm.store %p, %o1 : i64, !llvm.ptr
        }
        scf.yield %x : i64
      } else {
        %u = layout.load %s, @net_coal::@usecs : !llvm.ptr -> i64
        %p = layout.load %s, @net_coal::@pkts : !llvm.ptr -> i64
        llvm.store %u, %out : i64, !llvm.ptr
        llvm.store %p, %o1 : i64, !llvm.ptr
        scf.yield %c0 : i64
      }
      %ad = layout.load %s, @net_coal::@adaptive atomic acquire : !llvm.ptr -> i64
      %ix = layout.load %s, @net_coal::@ix : !llvm.ptr -> i64
      llvm.store %ad, %o2 : i64, !llvm.ptr
      llvm.store %ix, %o3 : i64, !llvm.ptr
      func.call @unlock() : () -> ()
      scf.yield %e : i64
    } else {
      scf.yield %e0 : i64
    }
    return %r : i64
  }
}
