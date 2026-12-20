// virtio-net notification coalescing (net/netcoal.mlir, virtio 1.3
// §5.1.6.5.6) against tools/vhost/net_backend.py as the whole device
// (verify cases net-rss with 4 pairs and net-rss10 with 10, which offer
// VQ_NOTF_COAL and NOTF_COAL).
//
// test_netcoal_device: an IP protocol 254 (RFC 3692) "R0CB" request makes the
// back-end send a burst of 64 frames back to back to one receive queue
// (the RSS hash of the fixed addresses).  The test learns that queue from
// a 1-frame burst, then counts the receive queue's interrupts
// (net_pair_stat kind 3) for a 64-frame burst with coalescing off (VQ_SET
// {0, 0} on every pair; printed only: it depends on how fast the receive
// task polls) and with {1 s, 64 packets} on every pair, read back through
// VQ_GET (net_coal_get) for every pair (pairs >= 8 included).  Coalesced,
// the device signals when the 64th completion arrives, so the burst takes
// at most 2 interrupts (one more when other frames shared the window and
// the timer flushes them).  Finally the tuners are re-enabled (adaptive =
// 1 read back).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_gateway4() -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @net_features() -> i64
  llvm.func @net_pairs() -> i64
  llvm.func @net_pair_stat(i64, i64) -> i64
  llvm.func @net_coal_set(i64, i64, i64) -> i64
  llvm.func @net_coal_get(i64, !llvm.ptr) -> i64
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @ip_register_proto(i64, !llvm.ptr) -> i64
  llvm.func @ip_output(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_novq("netcoal: no VQ_NOTF_COAL\00")
  llvm.mlir.global internal constant @m_off("netcoal: burst irqs off \00")
  llvm.mlir.global internal constant @m_on(" on \00")
  llvm.mlir.global internal constant @m_q(" queue \00")
  // Burst frames received and the pair of the last one.
  llvm.mlir.global internal @cb_got(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cb_pair(0 : i64) {alignment = 8 : i64} : i64

  // IP protocol 254 handler (receive task): counts "R0CB" frames.
  func.func private @cb_input(%pkt: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %end = arith.addi %l4, %c12 : i64
    %long = arith.cmpi ule, %end, %len : i64
    scf.if %long {
      %pl = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %magic = llvm.call @be32_ld(%pl) : (!llvm.ptr) -> i64
      %want = arith.constant 1378894658 : i64
      %is = arith.cmpi eq, %magic, %want : i64
      scf.if %is {
        %rx = layout.load %pkt, @pkt::@class : !llvm.ptr -> i64
        %gp = llvm.mlir.addressof @cb_pair : !llvm.ptr
        llvm.store %rx, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %gg = llvm.mlir.addressof @cb_got : !llvm.ptr
        %o = llvm.atomicrmw add %gg, %c1 acq_rel : !llvm.ptr, i64
      }
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return
  }

  // Asks the back-end for n frames and waits up to 3 s for them; returns
  // the frames received.
  func.func private @burst(%n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gg = llvm.mlir.addressof @cb_got : !llvm.ptr
    llvm.store %c0, %gg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %dst = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %gw = llvm.call @t_gateway4() : () -> i64
    llvm.call @ipa_set4(%dst, %gw) : (!llvm.ptr, i64) -> ()
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %have {
      %d = llvm.call @pkt_put(%p, %c12) : (!llvm.ptr, i64) -> !llvm.ptr
      %magic = arith.constant 1378894658 : i64
      llvm.call @be32_st(%d, %magic) : (!llvm.ptr, i64) -> ()
      %d4 = llvm.getelementptr %d[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%d4, %n) : (!llvm.ptr, i64) -> ()
      %d8 = llvm.getelementptr %d[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%d8, %c0) : (!llvm.ptr, i64) -> ()
      %proto = arith.constant 254 : i64
      %x = llvm.call @ip_output(%p, %null, %dst, %proto, %m1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    }
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %limit = arith.constant 3000000000 : i64
    %until = arith.addi %t0, %limit : i64
    %ms = arith.constant 1000000 : i64
    scf.while : () -> () {
      %got = llvm.load %gg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %short = arith.cmpi ult, %got, %n : i64
      %intime = arith.cmpi slt, %now, %until : i64
      %more = arith.andi %short, %intime : i1
      scf.if %more {
        %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      }
      scf.condition(%more)
    } do {
      scf.yield
    }
    // Let the last notification land before the counters are read.
    %settle = arith.constant 20000000 : i64
    %s2 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %got = llvm.load %gg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %got : i64
  }

  // net_coal_set on every pair; the first error.
  func.func private @set_all(%usecs: i64, %pkts: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %e = scf.for %k = %c0 to %np step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = llvm.call @net_coal_set(%k, %usecs, %pkts) : (i64, i64, i64) -> i64
      %first = arith.cmpi eq, %acc, %c0 : i64
      %n = arith.select %first, %x, %acc : i64
      scf.yield %n : i64
    }
    return %e : i64
  }

  // Interrupts of pair k's receive queue during a 64-frame burst.
  func.func private @burst_irqs(%k: i64, %acc: i64, %code: i64) -> (i64, i64) {
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %i0 = llvm.call @net_pair_stat(%k, %c3) : (i64, i64) -> i64
    %got = func.call @burst(%c64) : (i64) -> i64
    %i1 = llvm.call @net_pair_stat(%k, %c3) : (i64, i64) -> i64
    %a = func.call @t_expect_eq(%acc, %got, %c64, %code) : (i64, i64, i64, i64) -> i64
    %d = arith.subi %i1, %i0 : i64
    return %d, %a : i64, i64
  }

  func.func @test_netcoal_device() -> i64 attributes {test.cases = "net-rss,net-rss10", test.timeout_ms = 60000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %feat = llvm.call @net_features() : () -> i64
    %fvq = arith.constant 4503599627370496 : i64
    %vb = arith.andi %feat, %fvq : i64
    %hasvq = arith.cmpi ne, %vb, %c0 : i64
    %r = scf.if %hasvq -> (i64) {
      %t = arith.constant 20000000000 : i64
      %w = llvm.call @dhcp_wait(%t) : (i64) -> i64
      %a0 = func.call @t_expect_eq(%c0, %w, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %fp = work.fn_addr @cb_input
      %proto = arith.constant 254 : i64
      %reg = llvm.call @ip_register_proto(%proto, %fp) : (i64, !llvm.ptr) -> i64
      %a1 = func.call @t_expect_eq(%a0, %reg, %c0, %c2) : (i64, i64, i64, i64) -> i64
      // Which receive queue the burst lands on.
      %g1 = func.call @burst(%c1) : (i64) -> i64
      %a2 = func.call @t_expect_eq(%a1, %g1, %c1, %c3) : (i64, i64, i64, i64) -> i64
      %gp = llvm.mlir.addressof @cb_pair : !llvm.ptr
      %k = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      // Coalescing off.
      %s0 = func.call @set_all(%c0, %c0) : (i64, i64) -> i64
      %a3 = func.call @t_expect_eq(%a2, %s0, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %c5 = arith.constant 5 : i64
      %off:2 = func.call @burst_irqs(%k, %a3, %c5) : (i64, i64, i64) -> (i64, i64)
      // {1 s, 64 packets}, read back from the device.
      %us = arith.constant 1000000 : i64
      %s1 = func.call @set_all(%us, %c64) : (i64, i64) -> i64
      %c6 = arith.constant 6 : i64
      %a4 = func.call @t_expect_eq(%off#1, %s1, %c0, %c6) : (i64, i64, i64, i64) -> i64
      %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %ge = llvm.call @net_coal_get(%k, %out) : (i64, !llvm.ptr) -> i64
      %c7 = arith.constant 7 : i64
      %a5 = func.call @t_expect_eq(%a4, %ge, %c0, %c7) : (i64, i64, i64, i64) -> i64
      %gu = llvm.load %out : !llvm.ptr -> i64
      %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %gpk = llvm.load %o1 : !llvm.ptr -> i64
      %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %gad = llvm.load %o2 : !llvm.ptr -> i64
      %c8 = arith.constant 8 : i64
      %a6 = func.call @t_expect_eq(%a5, %gu, %us, %c8) : (i64, i64, i64, i64) -> i64
      %c9 = arith.constant 9 : i64
      %a7 = func.call @t_expect_eq(%a6, %gpk, %c64, %c9) : (i64, i64, i64, i64) -> i64
      %c10 = arith.constant 10 : i64
      %a8 = func.call @t_expect_eq(%a7, %gad, %c0, %c10) : (i64, i64, i64, i64) -> i64
      %c11 = arith.constant 11 : i64
      %on:2 = func.call @burst_irqs(%k, %a8, %c11) : (i64, i64, i64) -> (i64, i64)
      // Held for 64 completions (1 s timer): one notification when the
      // 64th frame completes, at most one more when other frames shared
      // the window; off, the count depends on how fast the receive task
      // polls, so it is only printed.
      %held = arith.cmpi ule, %on#0, %c2 : i64
      %c12 = arith.constant 12 : i64
      %a9a = func.call @t_expect(%on#1, %held, %c12) : (i64, i1, i64) -> i64
      // Every pair (pairs >= 8 too: the coalescing state covers MAX_CPUS)
      // reads back the explicit setting.
      %np0 = llvm.call @net_pairs() : () -> i64
      %c17 = arith.constant 17 : i64
      %a9 = scf.for %j = %c0 to %np0 step %c1 iter_args(%acc = %a9a) -> (i64) : i64 {
        %gj = llvm.call @net_coal_get(%j, %out) : (i64, !llvm.ptr) -> i64
        %uj = llvm.load %out : !llvm.ptr -> i64
        %pj = llvm.load %o1 : !llvm.ptr -> i64
        %dj = llvm.load %o2 : !llvm.ptr -> i64
        %e1 = arith.cmpi eq, %gj, %c0 : i64
        %e2 = arith.cmpi eq, %uj, %us : i64
        %e3 = arith.cmpi eq, %pj, %c64 : i64
        %e4 = arith.cmpi eq, %dj, %c0 : i64
        %e12 = arith.andi %e1, %e2 : i1
        %e34 = arith.andi %e3, %e4 : i1
        %ej = arith.andi %e12, %e34 : i1
        %n = func.call @t_expect(%acc, %ej, %c17) : (i64, i1, i64) -> i64
        scf.yield %n : i64
      }
      // A pair out of range; the tuners back on.
      %np = llvm.call @net_pairs() : () -> i64
      %bad = llvm.call @net_coal_set(%np, %c0, %c0) : (i64, i64, i64) -> i64
      %einval = arith.constant -22 : i64
      %c13 = arith.constant 13 : i64
      %a10 = func.call @t_expect_eq(%a9, %bad, %einval, %c13) : (i64, i64, i64, i64) -> i64
      %s2 = func.call @set_all(%m1, %m1) : (i64, i64) -> i64
      %c14 = arith.constant 14 : i64
      %a11 = func.call @t_expect_eq(%a10, %s2, %c0, %c14) : (i64, i64, i64, i64) -> i64
      %ge2 = llvm.call @net_coal_get(%k, %out) : (i64, !llvm.ptr) -> i64
      %gad2 = llvm.load %o2 : !llvm.ptr -> i64
      %c15 = arith.constant 15 : i64
      %a12 = func.call @t_expect_eq(%a11, %gad2, %c1, %c15) : (i64, i64, i64, i64) -> i64
      %c16 = arith.constant 16 : i64
      %a13 = func.call @t_expect_eq(%a12, %ge2, %c0, %c16) : (i64, i64, i64, i64) -> i64
      %m = llvm.mlir.addressof @m_off : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%off#0) : (i64) -> ()
      %mo = llvm.mlir.addressof @m_on : !llvm.ptr
      llvm.call @puts(%mo) : (!llvm.ptr) -> ()
      llvm.call @putu64(%on#0) : (i64) -> ()
      %mq = llvm.mlir.addressof @m_q : !llvm.ptr
      llvm.call @puts(%mq) : (!llvm.ptr) -> ()
      llvm.call @putu64(%k) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      scf.yield %a13 : i64
    } else {
      %why = llvm.mlir.addressof @m_novq : !llvm.ptr
      %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }
}
