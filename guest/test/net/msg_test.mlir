// Private message transport (guest/net/msg.mlir) over the UDP stack's
// local delivery (our own address), and against the host peer
// tools/noise_peer.py in verify cases msg and msg-loss.
//
// test_msg_loopback   two endpoints on this machine: handshake on first
//     send, both directions, endpoint learning, errors, multi-fragment
//     messages up to the 1 MiB maximum, an empty message, two concurrent
//     senders delivered independently, receive views; prints the 1 MiB
//     transfer time ("msg: 1 MiB loopback ...", fragment bursts sealed by
//     aead_seal_batch)
// test_msg_wire       the test plays an IK initiator X itself (noise.mlir
//     and a plain UDP socket) against one endpoint, so it controls the
//     wire: replayed, tampered, reordered, too-old and misaddressed
//     transport packets, a replayed init, the endpoint's reply and its ACKs
// test_msg_reasm      X sends a 5-fragment message with fragments 1 and 3
//     held back: SACK ranges, no delivery while incomplete, delivery once
//     complete, a duplicate fragment acknowledged but not delivered again,
//     an authentic duplicate in a datagram above MSG_PKT_MAX rejected
//     without an ACK, the grant after the unscheduled prefix, an abandoned
//     message
// test_msg_retx       the endpoint sends to X, which drops chosen
//     fragments: a middle fragment comes back by SACK fast retransmit
//     (no timeout), a tail fragment by the retransmission timeout
// test_msg_grant      the endpoint sends 100 KB to X, which grants
//     16 KiB, then 50000 bytes, then everything: the sender never starts a
//     fragment beyond the grant
// test_msg_host_peer  verify case msg only (test.cases): prints the static
//     key, echoes every message from the host peer until "R0-MSG-END"
// test_msg_loss_peer  verify case msg-loss only: the same under 10%
//     datagram loss in both directions; the endpoint must have
//     retransmitted
// Without a configured network (every case but net, net-user, overlap,
// msg and msg-loss) the tests report that and pass.
module {
  llvm.func @net_pairs() -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @net_mtu() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_recvfrom(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @le32_ld(!llvm.ptr) -> i64
  llvm.func @le64_ld(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @x25519_base(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @noise_ik_init(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @noise_ik_write1(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_ik_read2(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_split(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @noise_hs_wipe(!llvm.ptr)
  llvm.func @noise_cs_take_aead(!llvm.ptr) -> !llvm.ptr
  llvm.func @noise_cs_clear(!llvm.ptr)
  llvm.func @noise_aead_seal(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_aead_open(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @msg_init(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @msg_close(!llvm.ptr)
  llvm.func @msg_public_key(!llvm.ptr, !llvm.ptr)
  llvm.func @msg_add_peer(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @msg_send(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @msg_recv_view(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @msg_release(!llvm.ptr)
  llvm.func @msg_stat(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @m_xfer("msg: 1 MiB loopback message sent and acknowledged in \00")
  llvm.mlir.global internal constant @m_us(" us\0A\00")
  llvm.mlir.global internal constant @m_nodev("msg: no network device\0A\00")
  llvm.mlir.global internal constant @m_key("msg: static key \00")
  llvm.mlir.global internal constant @m_echo("msg: host peer messages echoed \00")
  llvm.mlir.global internal constant @m_retx("msg: fragments sent \00")
  llvm.mlir.global internal constant @m_retx2(" retransmitted \00")
  llvm.mlir.global internal constant @m_retx3(" timeouts \00")
  llvm.mlir.global internal constant @m_retx4(" sack-lost \00")
  llvm.mlir.global internal constant @hexd("0123456789abcdef")
  llvm.mlir.global internal constant @label("ring0-msg/1")
  llvm.mlir.global internal constant @hello("hello over noise!")
  llvm.mlir.global internal constant @pong("pong")
  llvm.mlir.global internal constant @endmsg("R0-MSG-END")
  llvm.mlir.global internal constant @x_priv("\4A\3A\CB\FD\B1\63\DE\C6\51\DF\A3\19\4D\EC\E6\76\D4\37\02\9C\62\A4\08\B4\C5\EA\91\14\24\6E\48\93")
  llvm.mlir.global internal constant @host_pub("\6B\C3\82\2A\2A\A7\F4\E6\98\1D\65\38\69\2B\3C\DF\3E\6D\F9\EE\A6\ED\26\9E\B4\1D\93\C2\27\57\B7\5A")
  llvm.mlir.global internal constant @ts1("\40\00\00\00\65\53\F1\0A\00\00\00\05")
  llvm.mlir.global internal constant @nobody("\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F\20")

  // 1 when a network device is bound and DHCP configured an address
  // within 20 s; 0 without a device; -1 when DHCP failed.
  func.func private @ready() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %none = arith.cmpi eq, %np, %c0 : i64
    %r = scf.if %none -> (i64) {
      %m = llvm.mlir.addressof @m_nodev : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %t = arith.constant 20000000000 : i64
      %w = llvm.call @dhcp_wait(%t) : (i64) -> i64
      %ok = arith.cmpi eq, %w, %c0 : i64
      %v = arith.select %ok, %c1, %m1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Test result when the network is not up: pass without a device, fail
  // when DHCP failed.
  func.func private @not_ready(%st: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fail = arith.cmpi slt, %st, %c0 : i64
    %v = arith.select %fail, %c1, %c0 : i64
    return %v : i64
  }

  func.func private @fill(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %m = arith.muli %i, %c7 : i64
      %v = arith.addi %m, %seed : i64
      %b = arith.trunci %v : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
    }
    return
  }

  // The next message on ep within timeout: 0 when it has want's n bytes
  // and came from pub, else 1 (the view is released either way).
  func.func private @recv_is(%ep: !llvm.ptr, %pub: !llvm.ptr, %want: !llvm.ptr, %n: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %from = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %got = llvm.call @msg_recv_view(%ep, %from, %vp, %timeout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %some = arith.cmpi sge, %got, %c0 : i64
    %r = scf.if %some -> (i64) {
      %v = llvm.load %vp : !llvm.ptr -> !llvm.ptr
      %len = arith.cmpi eq, %got, %n : i64
      %same = scf.if %len -> (i1) {
        %a = llvm.call @t_memeq(%v, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %b = llvm.call @t_memeq(%from, %pub, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %ab = arith.andi %a, %b : i1
        scf.yield %ab : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      llvm.call @msg_release(%v) : (!llvm.ptr) -> ()
      %bad = arith.select %same, %c0, %c1 : i64
      scf.yield %bad : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  // The next message's length (or the msg_recv_view error), released.
  func.func private @recv_len(%ep: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %from = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %got = llvm.call @msg_recv_view(%ep, %from, %vp, %timeout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %some = arith.cmpi sge, %got, %c0 : i64
    scf.if %some {
      %v = llvm.load %vp : !llvm.ptr -> !llvm.ptr
      llvm.call @msg_release(%v) : (!llvm.ptr) -> ()
    }
    return %got : i64
  }

  // Sending task: msg_send of a @msg_wt_send (freed here); returns its
  // result to work.join.
  func.func private @send_task(%a: !llvm.ptr) -> i64 {
    %ep = layout.load %a, @msg_wt_send::@ep : !llvm.ptr -> !llvm.ptr
    %pub = layout.load %a, @msg_wt_send::@pub : !llvm.ptr -> !llvm.ptr
    %buf = layout.load %a, @msg_wt_send::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %a, @msg_wt_send::@len : !llvm.ptr -> i64
    %t = layout.load %a, @msg_wt_send::@timeout : !llvm.ptr -> i64
    %r = llvm.call @msg_send(%ep, %pub, %buf, %len, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func private @spawn_send(%ep: !llvm.ptr, %pub: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %t: i64) -> !llvm.ptr {
    %sz = layout.size @msg_wt_send
    %a = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    layout.store %ep, %a, @msg_wt_send::@ep : !llvm.ptr, !llvm.ptr
    layout.store %pub, %a, @msg_wt_send::@pub : !llvm.ptr, !llvm.ptr
    layout.store %buf, %a, @msg_wt_send::@buf : !llvm.ptr, !llvm.ptr
    layout.store %len, %a, @msg_wt_send::@len : i64, !llvm.ptr
    layout.store %t, %a, @msg_wt_send::@timeout : i64, !llvm.ptr
    %task = work.spawn @send_task(%a) io
    return %task : !llvm.ptr
  }

  //===-- two endpoints -------------------------------------------------===//

  func.func @test_msg_loopback() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c32 = arith.constant 32 : i64
    %c50 = arith.constant 50 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %null = llvm.mlir.zero : !llvm.ptr
      %sec = arith.constant 1000000000 : i64
      %ten = arith.constant 10000000000 : i64
      %mib = arith.constant 1048576 : i64
      %big = arith.constant 307200 : i64
      %me = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %my = llvm.call @net_addr4() : () -> i64
      llvm.call @ipa_set4(%me, %my) : (!llvm.ptr, i64) -> ()
      %apub = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
      %bpub = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
      %tx = llvm.call @alloc(%mib) : (i64) -> !llvm.ptr
      %tx2 = llvm.call @alloc(%mib) : (i64) -> !llvm.ptr
      %pa = arith.constant 19100 : i64
      %pb = arith.constant 19101 : i64
      %a = llvm.call @msg_init(%null, %pa) : (!llvm.ptr, i64) -> !llvm.ptr
      %b = llvm.call @msg_init(%null, %pb) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @msg_public_key(%a, %apub) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @msg_public_key(%b, %bpub) : (!llvm.ptr, !llvm.ptr) -> ()
      // A knows B's endpoint; B learns A's from the handshake.
      %e1 = llvm.call @msg_add_peer(%a, %bpub, %me, %pb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %e2 = llvm.call @msg_add_peer(%b, %apub, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %e12 = arith.ori %e1, %e2 : i64
      %r1 = llvm.call @t_expect_eq(%c0, %e12, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %e3 = llvm.call @msg_add_peer(%a, %bpub, %me, %pb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %eexist = arith.constant -17 : i64
      %k2 = arith.constant 2 : i64
      %r2 = llvm.call @t_expect_eq(%r1, %e3, %eexist, %k2) : (i64, i64, i64, i64) -> i64
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %s0 = llvm.call @msg_send(%b, %apub, %hello, %c5, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %edest = arith.constant -89 : i64
      %r3 = llvm.call @t_expect_eq(%r2, %s0, %edest, %c3) : (i64, i64, i64, i64) -> i64
      %nobody = llvm.mlir.addressof @nobody : !llvm.ptr
      %s1 = llvm.call @msg_send(%a, %nobody, %hello, %c5, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %enoent = arith.constant -2 : i64
      %k4 = arith.constant 4 : i64
      %r4 = llvm.call @t_expect_eq(%r3, %s1, %enoent, %k4) : (i64, i64, i64, i64) -> i64
      // First send: IK handshake, then the message, acknowledged.
      %s2 = llvm.call @msg_send(%a, %bpub, %hello, %c17, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r5 = llvm.call @t_expect_eq(%r4, %s2, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %d6 = func.call @recv_is(%b, %apub, %hello, %c17, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k6 = arith.constant 6 : i64
      %r6 = llvm.call @t_expect_eq(%r5, %d6, %c0, %k6) : (i64, i64, i64, i64) -> i64
      // The reverse direction rides B's confirmed responder session.
      %s3 = llvm.call @msg_send(%b, %apub, %hello, %c5, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r7 = llvm.call @t_expect_eq(%r6, %s3, %c0, %c7) : (i64, i64, i64, i64) -> i64
      %d8 = func.call @recv_is(%a, %bpub, %hello, %c5, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k8 = arith.constant 8 : i64
      %r8 = llvm.call @t_expect_eq(%r7, %d8, %c0, %k8) : (i64, i64, i64, i64) -> i64
      %ahs = llvm.call @msg_stat(%a, %c3) : (!llvm.ptr, i64) -> i64
      %k9 = arith.constant 9 : i64
      %r9 = llvm.call @t_expect_eq(%r8, %ahs, %c1, %k9) : (i64, i64, i64, i64) -> i64
      %k2s = arith.constant 2 : i64
      %bans = llvm.call @msg_stat(%b, %k2s) : (!llvm.ptr, i64) -> i64
      %k10 = arith.constant 10 : i64
      %r10 = llvm.call @t_expect_eq(%r9, %bans, %c1, %k10) : (i64, i64, i64, i64) -> i64
      // 300 KiB A -> B (218 fragments at MTU 1500) and the 1 MiB maximum
      // B -> A, byte-exact.
      %seed = arith.constant 11 : i64
      func.call @fill(%tx, %mib, %seed) : (!llvm.ptr, i64, i64) -> ()
      %s4 = llvm.call @msg_send(%a, %bpub, %tx, %big, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k11 = arith.constant 11 : i64
      %r11 = llvm.call @t_expect_eq(%r10, %s4, %c0, %k11) : (i64, i64, i64, i64) -> i64
      %d12 = func.call @recv_is(%b, %apub, %tx, %big, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k12 = arith.constant 12 : i64
      %r12 = llvm.call @t_expect_eq(%r11, %d12, %c0, %k12) : (i64, i64, i64, i64) -> i64
      %tm0 = llvm.call @monotonic_ns() : () -> i64
      %s5 = llvm.call @msg_send(%b, %apub, %tx, %mib, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %tm1 = llvm.call @monotonic_ns() : () -> i64
      %tmd = arith.subi %tm1, %tm0 : i64
      %k1000 = arith.constant 1000 : i64
      %tmus = arith.divui %tmd, %k1000 : i64
      %mx = llvm.mlir.addressof @m_xfer : !llvm.ptr
      llvm.call @puts(%mx) : (!llvm.ptr) -> ()
      llvm.call @putu64(%tmus) : (i64) -> ()
      %mxu = llvm.mlir.addressof @m_us : !llvm.ptr
      llvm.call @puts(%mxu) : (!llvm.ptr) -> ()
      %k13 = arith.constant 13 : i64
      %r13 = llvm.call @t_expect_eq(%r12, %s5, %c0, %k13) : (i64, i64, i64, i64) -> i64
      %d14 = func.call @recv_is(%a, %bpub, %tx, %mib, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k14 = arith.constant 14 : i64
      %r14 = llvm.call @t_expect_eq(%r13, %d14, %c0, %k14) : (i64, i64, i64, i64) -> i64
      %over = arith.addi %mib, %c1 : i64
      %s6 = llvm.call @msg_send(%a, %bpub, %tx, %over, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %emsgsize = arith.constant -90 : i64
      %k15 = arith.constant 15 : i64
      %r15 = llvm.call @t_expect_eq(%r14, %s6, %emsgsize, %k15) : (i64, i64, i64, i64) -> i64
      %s7 = llvm.call @msg_send(%a, %bpub, %tx, %c5, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %einval = arith.constant -22 : i64
      %k16 = arith.constant 16 : i64
      %r16 = llvm.call @t_expect_eq(%r15, %s7, %einval, %k16) : (i64, i64, i64, i64) -> i64
      // An empty message.
      %s8 = llvm.call @msg_send(%a, %bpub, %tx, %c0, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %n8 = func.call @recv_len(%b, %sec) : (!llvm.ptr, i64) -> i64
      %s8n = arith.ori %s8, %n8 : i64
      %k17 = arith.constant 17 : i64
      %r17 = llvm.call @t_expect_eq(%r16, %s8n, %c0, %k17) : (i64, i64, i64, i64) -> i64
      // Two concurrent senders A -> B: 100 KB and 3 bytes, each delivered
      // on its own.
      %hund = arith.constant 102400 : i64
      %seed2 = arith.constant 5 : i64
      func.call @fill(%tx2, %hund, %seed2) : (!llvm.ptr, i64, i64) -> ()
      %t1 = func.call @spawn_send(%a, %bpub, %tx2, %hund, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
      %t2 = func.call @spawn_send(%a, %bpub, %hello, %c3, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
      %j1 = work.join %t1
      %j2 = work.join %t2
      %j12 = arith.ori %j1, %j2 : i64
      %k18 = arith.constant 18 : i64
      %r18 = llvm.call @t_expect_eq(%r17, %j12, %c0, %k18) : (i64, i64, i64, i64) -> i64
      %from = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %vp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %two = arith.constant 2 : i64
      %seen = scf.for %i = %c0 to %two step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %n = llvm.call @msg_recv_view(%b, %from, %vp, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        %some = arith.cmpi sge, %n, %c0 : i64
        %bits = scf.if %some -> (i64) {
          %v = llvm.load %vp : !llvm.ptr -> !llvm.ptr
          %isbig = arith.cmpi eq, %n, %hund : i64
          %issmall = arith.cmpi eq, %n, %c3 : i64
          %okb = scf.if %isbig -> (i1) {
            %q = llvm.call @t_memeq(%v, %tx2, %hund) : (!llvm.ptr, !llvm.ptr, i64) -> i1
            scf.yield %q : i1
          } else {
            %q = llvm.call @t_memeq(%v, %hello, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
            %q2 = arith.andi %q, %issmall : i1
            scf.yield %q2 : i1
          }
          llvm.call @msg_release(%v) : (!llvm.ptr) -> ()
          %bit = arith.select %isbig, %c1, %two : i64
          %z = arith.select %okb, %bit, %c0 : i64
          scf.yield %z : i64
        } else {
          scf.yield %c0 : i64
        }
        %acc2 = arith.ori %acc, %bits : i64
        scf.yield %acc2 : i64
      }
      %k19 = arith.constant 19 : i64
      %r19 = llvm.call @t_expect_eq(%r18, %seen, %c3, %k19) : (i64, i64, i64, i64) -> i64
      // 50 messages of 1 to 48834 bytes A -> B arrive complete.
      %step = arith.constant 997 : i64
      %bad = scf.for %i = %c0 to %c50 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %m = arith.muli %i, %step : i64
        %len = arith.addi %m, %c1 : i64
        func.call @fill(%tx, %len, %i) : (!llvm.ptr, i64, i64) -> ()
        %s = llvm.call @msg_send(%a, %bpub, %tx, %len, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %d = func.call @recv_is(%b, %apub, %tx, %len, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %oks = arith.cmpi eq, %s, %c0 : i64
        %okd = arith.cmpi eq, %d, %c0 : i64
        %o = arith.andi %oks, %okd : i1
        %one = arith.extui %o : i1 to i64
        %miss = arith.subi %c1, %one : i64
        %acc2 = arith.addi %acc, %miss : i64
        scf.yield %acc2 : i64
      }
      %k20 = arith.constant 20 : i64
      %r20 = llvm.call @t_expect_eq(%r19, %bad, %c0, %k20) : (i64, i64, i64, i64) -> i64
      // Empty inbox: poll, then a 50 ms timeout.
      %n9 = func.call @recv_len(%b, %c0) : (!llvm.ptr, i64) -> i64
      %eagain = arith.constant -11 : i64
      %k21 = arith.constant 21 : i64
      %r21 = llvm.call @t_expect_eq(%r20, %n9, %eagain, %k21) : (i64, i64, i64, i64) -> i64
      %ms50 = arith.constant 50000000 : i64
      %n10 = func.call @recv_len(%b, %ms50) : (!llvm.ptr, i64) -> i64
      %etime = arith.constant -110 : i64
      %k22 = arith.constant 22 : i64
      %r22 = llvm.call @t_expect_eq(%r21, %n10, %etime, %k22) : (i64, i64, i64, i64) -> i64
      // Nothing was rejected on the way; A's messages were all
      // acknowledged (1 + 1 + 1 + 2 + 50 sent, none failed).
      %rej = llvm.call @msg_stat(%b, %c1) : (!llvm.ptr, i64) -> i64
      %k23 = arith.constant 23 : i64
      %r23 = llvm.call @t_expect_eq(%r22, %rej, %c0, %k23) : (i64, i64, i64, i64) -> i64
      %asent = llvm.call @msg_stat(%a, %c7) : (!llvm.ptr, i64) -> i64
      %want = arith.constant 55 : i64
      %k24 = arith.constant 24 : i64
      %r24 = llvm.call @t_expect_eq(%r23, %asent, %want, %k24) : (i64, i64, i64, i64) -> i64
      %k18s = arith.constant 18 : i64
      %afail = llvm.call @msg_stat(%a, %k18s) : (!llvm.ptr, i64) -> i64
      %k25 = arith.constant 25 : i64
      %r25 = llvm.call @t_expect_eq(%r24, %afail, %c0, %k25) : (i64, i64, i64, i64) -> i64
      llvm.call @msg_close(%a) : (!llvm.ptr) -> ()
      llvm.call @msg_close(%b) : (!llvm.ptr) -> ()
      // The ports are free again.
      %a2 = llvm.call @msg_init(%null, %pa) : (!llvm.ptr, i64) -> !llvm.ptr
      %again = llvm.icmp "ne" %a2, %null : !llvm.ptr
      %k26 = arith.constant 26 : i64
      %r26 = llvm.call @t_expect(%r25, %again, %k26) : (i64, i1, i64) -> i64
      scf.if %again {
        llvm.call @msg_close(%a2) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%me) : (!llvm.ptr) -> ()
      llvm.call @free(%apub) : (!llvm.ptr) -> ()
      llvm.call @free(%bpub) : (!llvm.ptr) -> ()
      llvm.call @free(%tx) : (!llvm.ptr) -> ()
      llvm.call @free(%tx2) : (!llvm.ptr) -> ()
      scf.yield %r26 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- the wire ------------------------------------------------------===//

  // X's next transport counter.
  func.func private @wt_ctr(%st: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c = layout.load %st, @msg_wt::@ctr : !llvm.ptr -> i64
    %c2 = arith.addi %c, %c1 : i64
    layout.store %c2, %st, @msg_wt::@ctr : i64, !llvm.ptr
    return %c : i64
  }

  // Transport packet [3][bidx][ctr][frame][seal(payload)] built in st.pkt
  // and, with send, sent to the endpoint; returns its length.
  func.func private @wt_seal(%st: !llvm.ptr, %fr: !llvm.ptr, %flen: i64, %pt: !llvm.ptr, %plen: i64, %ctr: i64, %send: i1) -> i64 {
    %c16 = arith.constant 16 : i64
    %t3 = arith.constant 3 : i8
    %pkt = layout.load %st, @msg_wt::@pkt : !llvm.ptr -> !llvm.ptr
    %hs = layout.addr %pkt, @msg_wire_hdr::@hs : !llvm.ptr
    %tp = layout.addr %hs, @msg_hs_hdr::@type : !llvm.ptr
    llvm.store %t3, %tp : i8, !llvm.ptr
    %bidx = layout.load %st, @msg_wt::@bidx : !llvm.ptr -> i64
    %ip = layout.addr %hs, @msg_hs_hdr::@index : !llvm.ptr
    %b32 = arith.trunci %bidx : i64 to i32
    llvm.store %b32, %ip {alignment = 1 : i64} : i32, !llvm.ptr
    %cp = layout.addr %pkt, @msg_wire_hdr::@ctr : !llvm.ptr
    llvm.store %ctr, %cp {alignment = 1 : i64} : i64, !llvm.ptr
    %hw = layout.size @msg_wire_hdr
    %fp = llvm.getelementptr %pkt[%hw] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%fp, %fr, %flen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %out = llvm.getelementptr %fp[%flen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %xsa = layout.load %st, @msg_wt::@xsa : !llvm.ptr -> !llvm.ptr
    %x = llvm.call @noise_aead_seal(%xsa, %ctr, %fp, %flen, %pt, %plen, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a = arith.addi %hw, %flen : i64
    %b = arith.addi %a, %plen : i64
    %n = arith.addi %b, %c16 : i64
    %sock = layout.load %st, @msg_wt::@sock : !llvm.ptr -> !llvm.ptr
    %me = layout.addr %st, @msg_wt::@me : !llvm.ptr
    %port = layout.load %st, @msg_wt::@port_b : !llvm.ptr -> i64
    scf.if %send {
      %s = llvm.call @udp_sendto(%sock, %me, %port, %pkt, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    }
    return %n : i64
  }

  // DATA fragment [off, off + plen) of X's message seq (mlen bytes, low
  // mark low) under counter ctr, sent.
  func.func private @wt_data(%st: !llvm.ptr, %seq: i64, %low: i64, %mlen: i64, %off: i64, %pt: !llvm.ptr, %plen: i64, %ctr: i64) -> i64 {
    %true = arith.constant true
    %n = func.call @wt_data_pkt(%st, %seq, %low, %mlen, %off, %pt, %plen, %ctr, %true) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64, i1) -> i64
    return %n : i64
  }

  // The same, built in st.pkt and sent only with send.
  func.func private @wt_data_pkt(%st: !llvm.ptr, %seq: i64, %low: i64, %mlen: i64, %off: i64, %pt: !llvm.ptr, %plen: i64, %ctr: i64, %send: i1) -> i64 {
    %one = arith.constant 1 : i8
    %zero = arith.constant 0 : i8
    %hf = layout.size @msg_data_frame
    %f = llvm.alloca %hf x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %kp = layout.addr %f, @msg_data_frame::@kind : !llvm.ptr
    llvm.store %one, %kp : i8, !llvm.ptr
    %flp = layout.addr %f, @msg_data_frame::@flags : !llvm.ptr
    llvm.store %zero, %flp : i8, !llvm.ptr
    %inc = layout.load %st, @msg_wt::@inc : !llvm.ptr -> i64
    %i32 = arith.trunci %inc : i64 to i32
    %ip = layout.addr %f, @msg_data_frame::@inc : !llvm.ptr
    llvm.store %i32, %ip {alignment = 1 : i64} : i32, !llvm.ptr
    %sp = layout.addr %f, @msg_data_frame::@seq : !llvm.ptr
    llvm.store %seq, %sp {alignment = 1 : i64} : i64, !llvm.ptr
    %lp = layout.addr %f, @msg_data_frame::@low : !llvm.ptr
    llvm.store %low, %lp {alignment = 1 : i64} : i64, !llvm.ptr
    %l32 = arith.trunci %mlen : i64 to i32
    %lnp = layout.addr %f, @msg_data_frame::@len : !llvm.ptr
    llvm.store %l32, %lnp {alignment = 1 : i64} : i32, !llvm.ptr
    %o32 = arith.trunci %off : i64 to i32
    %op = layout.addr %f, @msg_data_frame::@off : !llvm.ptr
    llvm.store %o32, %op {alignment = 1 : i64} : i32, !llvm.ptr
    %n = func.call @wt_seal(%st, %f, %hf, %pt, %plen, %ctr, %send) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i1) -> i64
    return %n : i64
  }

  // ACK from X for the endpoint's message seq of incarnation inc: grant
  // and n (1 or 2) ranges [lo1, hi1), [lo2, hi2).
  func.func private @wt_ack(%st: !llvm.ptr, %inc: i64, %seq: i64, %grant: i64, %lo1: i64, %hi1: i64, %lo2: i64, %hi2: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %two = arith.constant 2 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %fh = layout.size @msg_ack_frame
    %ss = layout.size @msg_sack
    %ss2 = arith.addi %ss, %ss : i64
    %tot = arith.addi %fh, %ss2 : i64
    %f = llvm.alloca %tot x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %kp = layout.addr %f, @msg_ack_frame::@kind : !llvm.ptr
    llvm.store %two, %kp : i8, !llvm.ptr
    %n8 = arith.trunci %n : i64 to i8
    %np = layout.addr %f, @msg_ack_frame::@n : !llvm.ptr
    llvm.store %n8, %np : i8, !llvm.ptr
    %i32 = arith.trunci %inc : i64 to i32
    %ip = layout.addr %f, @msg_ack_frame::@inc : !llvm.ptr
    llvm.store %i32, %ip {alignment = 1 : i64} : i32, !llvm.ptr
    %sp = layout.addr %f, @msg_ack_frame::@seq : !llvm.ptr
    llvm.store %seq, %sp {alignment = 1 : i64} : i64, !llvm.ptr
    %g32 = arith.trunci %grant : i64 to i32
    %gp = layout.addr %f, @msg_ack_frame::@grant : !llvm.ptr
    llvm.store %g32, %gp {alignment = 1 : i64} : i32, !llvm.ptr
    %r1 = llvm.getelementptr %f[%fh] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = llvm.getelementptr %r1[%ss] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a1 = arith.trunci %lo1 : i64 to i32
    %b1 = arith.trunci %hi1 : i64 to i32
    %a2 = arith.trunci %lo2 : i64 to i32
    %b2 = arith.trunci %hi2 : i64 to i32
    %p1 = layout.addr %r1, @msg_sack::@lo : !llvm.ptr
    llvm.store %a1, %p1 {alignment = 1 : i64} : i32, !llvm.ptr
    %q1 = layout.addr %r1, @msg_sack::@hi : !llvm.ptr
    llvm.store %b1, %q1 {alignment = 1 : i64} : i32, !llvm.ptr
    %p2 = layout.addr %r2, @msg_sack::@lo : !llvm.ptr
    llvm.store %a2, %p2 {alignment = 1 : i64} : i32, !llvm.ptr
    %q2 = layout.addr %r2, @msg_sack::@hi : !llvm.ptr
    llvm.store %b2, %q2 {alignment = 1 : i64} : i32, !llvm.ptr
    %rl = arith.muli %n, %ss : i64
    %flen = arith.addi %fh, %rl : i64
    %ctr = func.call @wt_ctr(%st) : (!llvm.ptr) -> i64
    %true = arith.constant true
    %x = func.call @wt_seal(%st, %f, %flen, %null, %c0, %ctr, %true) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i1) -> i64
    return
  }

  // The next transport packet from the endpoint into st.rx, authenticated
  // and decrypted in place: its frame kind (1 DATA, 2 ACK; the frame at
  // rx + 13, a DATA payload after it, st.plen bytes), -1 malformed, -2 bad
  // tag, or the udp_recvfrom error.
  func.func private @wt_frame(%st: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %c16 = arith.constant 16 : i64
    %c2048 = arith.constant 2048 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hw = layout.size @msg_wire_hdr
    %hf = layout.size @msg_data_frame
    %ha = layout.size @msg_ack_frame
    %ss = layout.size @msg_sack
    %rx = layout.load %st, @msg_wt::@rx : !llvm.ptr -> !llvm.ptr
    %sock = layout.load %st, @msg_wt::@sock : !llvm.ptr -> !llvm.ptr
    %n = llvm.call @udp_recvfrom(%sock, %rx, %c2048, %null, %null, %timeout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %t0 = arith.addi %hw, %ha : i64
    %min = arith.addi %t0, %c16 : i64
    %err = arith.cmpi slt, %n, %c0 : i64
    %short = arith.cmpi slt, %n, %min : i64
    %r = scf.if %err -> (i64) {
      scf.yield %n : i64
    } else {
      %r1 = scf.if %short -> (i64) {
        scf.yield %m1 : i64
      } else {
        %tb = llvm.load %rx : !llvm.ptr -> i8
        %ty = arith.extui %tb : i8 to i64
        %f = llvm.getelementptr %rx[%hw] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %kb = llvm.load %f : !llvm.ptr -> i8
        %kind = arith.extui %kb : i8 to i64
        %np = layout.addr %f, @msg_ack_frame::@n : !llvm.ptr
        %nb = llvm.load %np : !llvm.ptr -> i8
        %k = arith.extui %nb : i8 to i64
        %rl = arith.muli %k, %ss : i64
        %alen = arith.addi %ha, %rl : i64
        %isd = arith.cmpi eq, %kind, %c1 : i64
        %isa = arith.cmpi eq, %kind, %c2 : i64
        %ist = arith.cmpi eq, %ty, %c3 : i64
        %da = arith.ori %isd, %isa : i1
        %ok = arith.andi %da, %ist : i1
        %flen = arith.select %isd, %hf, %alen : i64
        %r2 = scf.if %ok -> (i64) {
          %cp = layout.addr %rx, @msg_wire_hdr::@ctr : !llvm.ptr
          %ctr = llvm.call @le64_ld(%cp) : (!llvm.ptr) -> i64
          %ct = llvm.getelementptr %f[%flen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %h2 = arith.addi %hw, %flen : i64
          %ctlen = arith.subi %n, %h2 : i64
          %xra = layout.load %st, @msg_wt::@xra : !llvm.ptr -> !llvm.ptr
          %p = llvm.call @noise_aead_open(%xra, %ctr, %f, %flen, %ct, %ctlen, %ct) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          layout.store %p, %st, @msg_wt::@plen : i64, !llvm.ptr
          %auth = arith.cmpi sge, %p, %c0 : i64
          %v = arith.select %auth, %kind, %m2 : i64
          scf.yield %v : i64
        } else {
          scf.yield %m1 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // A field of the last frame received (rx + 13).
  func.func private @wt_frame_ptr(%st: !llvm.ptr) -> !llvm.ptr {
    %hw = layout.size @msg_wire_hdr
    %rx = layout.load %st, @msg_wt::@rx : !llvm.ptr -> !llvm.ptr
    %f = llvm.getelementptr %rx[%hw] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %f : !llvm.ptr
  }

  // The next DATA fragment from the endpoint (ACKs skipped): its offset,
  // or a negative error.
  func.func private @wt_next_data(%st: !llvm.ptr, %timeout: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %start = arith.constant 0 : i64
    %k = scf.while (%v = %c2) : (i64) -> i64 {
      %ack = arith.cmpi eq, %v, %c2 : i64
      scf.condition(%ack) %v : i64
    } do {
    ^bb0(%v0: i64):
      %x = func.call @wt_frame(%st, %timeout) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    %isd = arith.cmpi eq, %k, %c1 : i64
    %r = scf.if %isd -> (i64) {
      %f = func.call @wt_frame_ptr(%st) : (!llvm.ptr) -> !llvm.ptr
      %op = layout.addr %f, @msg_data_frame::@off : !llvm.ptr
      %off = llvm.call @le32_ld(%op) : (!llvm.ptr) -> i64
      scf.yield %off : i64
    } else {
      scf.yield %k : i64
    }
    return %r : i64
  }

  // Endpoint b on port pb with X as its peer, X's socket on ps and the IK
  // handshake X -> b (session keys into st).  0, or the failing step.
  func.func private @wt_setup(%st: !llvm.ptr, %pb: i64, %ps: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c52 = arith.constant 52 : i64
    %c57 = arith.constant 57 : i64
    %c108 = arith.constant 108 : i64
    %c113 = arith.constant 113 : i64
    %c256 = arith.constant 256 : i64
    %c2048 = arith.constant 2048 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sec = arith.constant 1000000000 : i64
    %hsz = layout.size @noise_hs
    %splitsz = layout.size @msg_split
    %hl = layout.size @msg_hs_hdr
    %me = layout.addr %st, @msg_wt::@me : !llvm.ptr
    %my = llvm.call @net_addr4() : () -> i64
    llvm.call @ipa_set4(%me, %my) : (!llvm.ptr, i64) -> ()
    layout.store %pb, %st, @msg_wt::@port_b : i64, !llvm.ptr
    %incv = arith.constant 305419896 : i64
    layout.store %incv, %st, @msg_wt::@inc : i64, !llvm.ptr
    layout.store %c0, %st, @msg_wt::@ctr : i64, !llvm.ptr
    %pkt = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %rx = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %init = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
    layout.store %pkt, %st, @msg_wt::@pkt : !llvm.ptr, !llvm.ptr
    layout.store %rx, %st, @msg_wt::@rx : !llvm.ptr, !llvm.ptr
    layout.store %init, %st, @msg_wt::@init : !llvm.ptr, !llvm.ptr
    %b = llvm.call @msg_init(%null, %pb) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %b, %st, @msg_wt::@ep : !llvm.ptr, !llvm.ptr
    %bpub = layout.addr %st, @msg_wt::@bpub : !llvm.ptr
    llvm.call @msg_public_key(%b, %bpub) : (!llvm.ptr, !llvm.ptr) -> ()
    %xpub = layout.addr %st, @msg_wt::@xpub : !llvm.ptr
    %xpriv = llvm.mlir.addressof @x_priv : !llvm.ptr
    %x0 = llvm.call @x25519_base(%xpub, %xpriv) : (!llvm.ptr, !llvm.ptr) -> i64
    %e1 = llvm.call @msg_add_peer(%b, %xpub, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r1 = llvm.call @t_expect_eq(%c0, %e1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %s = llvm.call @udp_open() : () -> !llvm.ptr
    layout.store %s, %st, @msg_wt::@sock : !llvm.ptr, !llvm.ptr
    %e2 = llvm.call @udp_bind(%s, %null, %ps) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r2 = llvm.call @t_expect_eq(%r1, %e2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Init: [1][sidx] e, ENC(s), ENC(ts) with prologue label || header.
    %sidx = arith.constant 287454020 : i64
    %t1 = arith.constant 1 : i8
    llvm.store %t1, %init : i8, !llvm.ptr
    %ip = layout.addr %init, @msg_hs_hdr::@index : !llvm.ptr
    %s32 = arith.trunci %sidx : i64 to i32
    llvm.store %s32, %ip {alignment = 1 : i64} : i32, !llvm.ptr
    %pro = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lab = llvm.mlir.addressof @label : !llvm.ptr
    %u1 = llvm.call @memcpy(%pro, %lab, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %pro11 = llvm.getelementptr %pro[11] : (!llvm.ptr) -> !llvm.ptr, i8
    %u2 = llvm.call @memcpy(%pro11, %init, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %hs = llvm.call @alloc_zeroed(%hsz) : (i64) -> !llvm.ptr
    %e3 = llvm.call @noise_ik_init(%hs, %c1, %pro, %c16, %xpriv, %bpub, %null) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ts = llvm.mlir.addressof @ts1 : !llvm.ptr
    %ib = llvm.getelementptr %init[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n1 = llvm.call @noise_ik_write1(%hs, %ts, %c12, %ib) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = llvm.call @t_expect_eq(%r2, %n1, %c108, %c3) : (i64, i64, i64, i64) -> i64
    %x1 = llvm.call @udp_sendto(%s, %me, %pb, %init, %c113) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %n2 = llvm.call @udp_recvfrom(%s, %rx, %c2048, %null, %null, %sec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r4 = llvm.call @t_expect_eq(%r3, %n2, %c57, %c4) : (i64, i64, i64, i64) -> i64
    %rip = layout.addr %rx, @msg_hs_hdr::@index : !llvm.ptr
    %ridx = llvm.call @le32_ld(%rip) : (!llvm.ptr) -> i64
    %r5 = llvm.call @t_expect_eq(%r4, %ridx, %sidx, %c5) : (i64, i64, i64, i64) -> i64
    %p4 = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %rb = llvm.getelementptr %rx[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @noise_ik_read2(%hs, %rb, %c52, %p4) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k6 = arith.constant 6 : i64
    %r6 = llvm.call @t_expect_eq(%r5, %m, %c4, %k6) : (i64, i64, i64, i64) -> i64
    %bidx = llvm.call @le32_ld(%p4) : (!llvm.ptr) -> i64
    layout.store %bidx, %st, @msg_wt::@bidx : i64, !llvm.ptr
    %cs = llvm.call @alloc_zeroed(%splitsz) : (i64) -> !llvm.ptr
    %xs = layout.addr %cs, @msg_split::@send : !llvm.ptr
    %xr = layout.addr %cs, @msg_split::@recv : !llvm.ptr
    llvm.call @noise_split(%hs, %xs, %xr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %xsa = llvm.call @noise_cs_take_aead(%xs) : (!llvm.ptr) -> !llvm.ptr
    %xra = llvm.call @noise_cs_take_aead(%xr) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @noise_cs_clear(%xs) : (!llvm.ptr) -> ()
    llvm.call @noise_cs_clear(%xr) : (!llvm.ptr) -> ()
    layout.store %xsa, %st, @msg_wt::@xsa : !llvm.ptr, !llvm.ptr
    layout.store %xra, %st, @msg_wt::@xra : !llvm.ptr, !llvm.ptr
    llvm.call @free(%cs) : (!llvm.ptr) -> ()
    llvm.call @noise_hs_wipe(%hs) : (!llvm.ptr) -> ()
    llvm.call @free(%hs) : (!llvm.ptr) -> ()
    return %r6 : i64
  }

  func.func private @wt_teardown(%st: !llvm.ptr) {
    %b = layout.load %st, @msg_wt::@ep : !llvm.ptr -> !llvm.ptr
    llvm.call @msg_close(%b) : (!llvm.ptr) -> ()
    %s = layout.load %st, @msg_wt::@sock : !llvm.ptr -> !llvm.ptr
    llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
    %xsa = layout.load %st, @msg_wt::@xsa : !llvm.ptr -> !llvm.ptr
    %xra = layout.load %st, @msg_wt::@xra : !llvm.ptr -> !llvm.ptr
    algo.aead_free %xsa
    algo.aead_free %xra
    %pkt = layout.load %st, @msg_wt::@pkt : !llvm.ptr -> !llvm.ptr
    %rx = layout.load %st, @msg_wt::@rx : !llvm.ptr -> !llvm.ptr
    %init = layout.load %st, @msg_wt::@init : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%pkt) : (!llvm.ptr) -> ()
    llvm.call @free(%rx) : (!llvm.ptr) -> ()
    llvm.call @free(%init) : (!llvm.ptr) -> ()
    return
  }

  // X sends the 1-byte message seq (byte = ctr) under counter ctr and
  // waits up to wait_ns for the endpoint to deliver it: the delivered byte
  // (its ACK drained), or the msg_recv_view error.
  func.func private @probe(%st: !llvm.ptr, %ctr: i64, %seq: i64, %wait: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %pt = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %b = arith.trunci %ctr : i64 to i8
    llvm.store %b, %pt : i8, !llvm.ptr
    %n = func.call @wt_data(%st, %seq, %c0, %c1, %c0, %pt, %c1, %ctr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %got = func.call @recv_first(%st, %wait) : (!llvm.ptr, i64) -> i64
    return %got : i64
  }

  // The first byte of the endpoint's next message (its ACK to X drained),
  // or the msg_recv_view error.
  func.func private @recv_first(%st: !llvm.ptr, %wait: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %sec = arith.constant 1000000000 : i64
    %ep = layout.load %st, @msg_wt::@ep : !llvm.ptr -> !llvm.ptr
    %from = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = llvm.call @msg_recv_view(%ep, %from, %vp, %wait) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %v = scf.if %some -> (i64) {
      %p = llvm.load %vp : !llvm.ptr -> !llvm.ptr
      %b = llvm.load %p : !llvm.ptr -> i8
      %w = arith.extui %b : i8 to i64
      llvm.call @msg_release(%p) : (!llvm.ptr) -> ()
      %k = func.call @wt_frame(%st, %sec) : (!llvm.ptr, i64) -> i64
      scf.yield %w : i64
    } else {
      scf.yield %n : i64
    }
    return %v : i64
  }

  func.func @test_msg_wire() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c113 = arith.constant 113 : i64
    %c2048 = arith.constant 2048 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %null = llvm.mlir.zero : !llvm.ptr
      %sec = arith.constant 1000000000 : i64
      %short = arith.constant 100000000 : i64
      %etime = arith.constant -110 : i64
      %wsz = layout.size @msg_wt
      %w = llvm.call @alloc_zeroed(%wsz) : (i64) -> !llvm.ptr
      %pb = arith.constant 19102 : i64
      %ps = arith.constant 19103 : i64
      %r6 = func.call @wt_setup(%w, %pb, %ps) : (!llvm.ptr, i64, i64) -> i64
      %b = layout.load %w, @msg_wt::@ep : !llvm.ptr -> !llvm.ptr
      %rej0 = llvm.call @msg_stat(%b, %c1) : (!llvm.ptr, i64) -> i64
      // Counter 0 (message 10) is delivered.
      %c10s = arith.constant 10 : i64
      %g0 = func.call @probe(%w, %c0, %c10s, %sec) : (!llvm.ptr, i64, i64, i64) -> i64
      %k8 = arith.constant 8 : i64
      %r8 = llvm.call @t_expect_eq(%r6, %g0, %c0, %k8) : (i64, i64, i64, i64) -> i64
      // The same packet again is a replay.
      %pkt = layout.load %w, @msg_wt::@pkt : !llvm.ptr -> !llvm.ptr
      %s = layout.load %w, @msg_wt::@sock : !llvm.ptr -> !llvm.ptr
      %me = layout.addr %w, @msg_wt::@me : !llvm.ptr
      %hw = layout.size @msg_wire_hdr
      %hf = layout.size @msg_data_frame
      %c17 = arith.constant 17 : i64
      %t0 = arith.addi %hw, %hf : i64
      %plen1 = arith.addi %t0, %c17 : i64
      %x2 = llvm.call @udp_sendto(%s, %me, %pb, %pkt, %plen1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %g1 = func.call @recv_first(%w, %short) : (!llvm.ptr, i64) -> i64
      %k9 = arith.constant 9 : i64
      %r9 = llvm.call @t_expect_eq(%r8, %g1, %etime, %k9) : (i64, i64, i64, i64) -> i64
      // Counter 1 with a flipped ciphertext bit is rejected and does not
      // consume the counter.
      %one8 = arith.constant 1 : i8
      %pt1 = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
      llvm.store %one8, %pt1 : i8, !llvm.ptr
      %c11s = arith.constant 11 : i64
      %nosend = arith.constant false
      %n3 = func.call @wt_data_pkt(%w, %c11s, %c0, %c1, %c0, %pt1, %c1, %c1, %nosend) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64, i1) -> i64
      %ctp = llvm.getelementptr %pkt[%t0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cb = llvm.load %ctp : !llvm.ptr -> i8
      %cbx = arith.xori %cb, %one8 : i8
      llvm.store %cbx, %ctp : i8, !llvm.ptr
      %x3 = llvm.call @udp_sendto(%s, %me, %pb, %pkt, %n3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %g2 = func.call @recv_first(%w, %short) : (!llvm.ptr, i64) -> i64
      %k10 = arith.constant 10 : i64
      %r10 = llvm.call @t_expect_eq(%r9, %g2, %etime, %k10) : (i64, i64, i64, i64) -> i64
      %g3 = func.call @probe(%w, %c1, %c11s, %sec) : (!llvm.ptr, i64, i64, i64) -> i64
      %k11 = arith.constant 11 : i64
      %r11 = llvm.call @t_expect_eq(%r10, %g3, %c1, %k11) : (i64, i64, i64, i64) -> i64
      // Out of order within the window: 4, 2, 3.
      %c12s = arith.constant 12 : i64
      %c13s = arith.constant 13 : i64
      %c14s = arith.constant 14 : i64
      %g4 = func.call @probe(%w, %c4, %c12s, %sec) : (!llvm.ptr, i64, i64, i64) -> i64
      %k12 = arith.constant 12 : i64
      %r12 = llvm.call @t_expect_eq(%r11, %g4, %c4, %k12) : (i64, i64, i64, i64) -> i64
      %g5 = func.call @probe(%w, %c2, %c13s, %sec) : (!llvm.ptr, i64, i64, i64) -> i64
      %k13 = arith.constant 13 : i64
      %r13 = llvm.call @t_expect_eq(%r12, %g5, %c2, %k13) : (i64, i64, i64, i64) -> i64
      %g6 = func.call @probe(%w, %c3, %c14s, %sec) : (!llvm.ptr, i64, i64, i64) -> i64
      %k14 = arith.constant 14 : i64
      %r14 = llvm.call @t_expect_eq(%r13, %g6, %c3, %k14) : (i64, i64, i64, i64) -> i64
      // Jump to 5000: 10 is now outside the 1984-counter window, 3100 is
      // inside (once).
      %c5000 = arith.constant 5000 : i64
      %c15s = arith.constant 15 : i64
      %g7 = func.call @probe(%w, %c5000, %c15s, %sec) : (!llvm.ptr, i64, i64, i64) -> i64
      %b5000 = arith.constant 136 : i64
      %k15 = arith.constant 15 : i64
      %r15 = llvm.call @t_expect_eq(%r14, %g7, %b5000, %k15) : (i64, i64, i64, i64) -> i64
      %c10 = arith.constant 10 : i64
      %c16s = arith.constant 16 : i64
      %g8 = func.call @probe(%w, %c10, %c16s, %short) : (!llvm.ptr, i64, i64, i64) -> i64
      %k16 = arith.constant 16 : i64
      %r16 = llvm.call @t_expect_eq(%r15, %g8, %etime, %k16) : (i64, i64, i64, i64) -> i64
      %c3100 = arith.constant 3100 : i64
      %c17s = arith.constant 17 : i64
      %g9 = func.call @probe(%w, %c3100, %c17s, %sec) : (!llvm.ptr, i64, i64, i64) -> i64
      %b3100 = arith.constant 28 : i64
      %k17 = arith.constant 17 : i64
      %r17 = llvm.call @t_expect_eq(%r16, %g9, %b3100, %k17) : (i64, i64, i64, i64) -> i64
      %c18s = arith.constant 18 : i64
      %g10 = func.call @probe(%w, %c3100, %c18s, %short) : (!llvm.ptr, i64, i64, i64) -> i64
      %k18 = arith.constant 18 : i64
      %r18 = llvm.call @t_expect_eq(%r17, %g10, %etime, %k18) : (i64, i64, i64, i64) -> i64
      // An index naming no session.
      %bidx = layout.load %w, @msg_wt::@bidx : !llvm.ptr -> i64
      %flip = arith.constant 256 : i64
      %wrong = arith.xori %bidx, %flip : i64
      layout.store %wrong, %w, @msg_wt::@bidx : i64, !llvm.ptr
      %c6 = arith.constant 6 : i64
      %c19s = arith.constant 19 : i64
      %g11 = func.call @probe(%w, %c6, %c19s, %short) : (!llvm.ptr, i64, i64, i64) -> i64
      layout.store %bidx, %w, @msg_wt::@bidx : i64, !llvm.ptr
      %k19 = arith.constant 19 : i64
      %r19 = llvm.call @t_expect_eq(%r18, %g11, %etime, %k19) : (i64, i64, i64, i64) -> i64
      %rej1 = llvm.call @msg_stat(%b, %c1) : (!llvm.ptr, i64) -> i64
      %drej = arith.subi %rej1, %rej0 : i64
      %k20 = arith.constant 20 : i64
      %r20 = llvm.call @t_expect_eq(%r19, %drej, %c5, %k20) : (i64, i64, i64, i64) -> i64
      // The endpoint answers over its now confirmed responder session to
      // the learned endpoint (our socket); msg_send returns once X ACKs.
      %pong = llvm.mlir.addressof @pong : !llvm.ptr
      %xpub = layout.addr %w, @msg_wt::@xpub : !llvm.ptr
      %five = arith.constant 5000000000 : i64
      // X's own counters continue above every one used so far.
      %c5500 = arith.constant 5500 : i64
      layout.store %c5500, %w, @msg_wt::@ctr : i64, !llvm.ptr
      %t = func.call @spawn_send(%b, %xpub, %pong, %c4, %five) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
      %off = func.call @wt_next_data(%w, %sec) : (!llvm.ptr, i64) -> i64
      %k21 = arith.constant 21 : i64
      %r21 = llvm.call @t_expect_eq(%r20, %off, %c0, %k21) : (i64, i64, i64, i64) -> i64
      %f = func.call @wt_frame_ptr(%w) : (!llvm.ptr) -> !llvm.ptr
      %pl = llvm.getelementptr %f[%hf] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %plen = layout.load %w, @msg_wt::@plen : !llvm.ptr -> i64
      %eqp = llvm.call @t_memeq(%pl, %pong, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %is4 = arith.cmpi eq, %plen, %c4 : i64
      %okp = arith.andi %eqp, %is4 : i1
      %k22 = arith.constant 22 : i64
      %r22 = llvm.call @t_expect(%r21, %okp, %k22) : (i64, i1, i64) -> i64
      %rip = layout.load %w, @msg_wt::@rx : !llvm.ptr -> !llvm.ptr
      %ixp = layout.addr %rip, @msg_hs_hdr::@index : !llvm.ptr
      %ridx2 = llvm.call @le32_ld(%ixp) : (!llvm.ptr) -> i64
      %sidx = arith.constant 287454020 : i64
      %k23 = arith.constant 23 : i64
      %r23 = llvm.call @t_expect_eq(%r22, %ridx2, %sidx, %k23) : (i64, i64, i64, i64) -> i64
      %ip = layout.addr %f, @msg_data_frame::@inc : !llvm.ptr
      %binc = llvm.call @le32_ld(%ip) : (!llvm.ptr) -> i64
      %sp = layout.addr %f, @msg_data_frame::@seq : !llvm.ptr
      %bseq = llvm.call @le64_ld(%sp) : (!llvm.ptr) -> i64
      func.call @wt_ack(%w, %binc, %bseq, %c4, %c0, %c4, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %j = work.join %t
      %k24 = arith.constant 24 : i64
      %r24 = llvm.call @t_expect_eq(%r23, %j, %c0, %k24) : (i64, i64, i64, i64) -> i64
      %bhs = llvm.call @msg_stat(%b, %c3) : (!llvm.ptr, i64) -> i64
      %k25 = arith.constant 25 : i64
      %r25 = llvm.call @t_expect_eq(%r24, %bhs, %c0, %k25) : (i64, i64, i64, i64) -> i64
      // A replayed init (same timestamp) gets no answer and leaves the
      // session intact.
      %hrej0 = llvm.call @msg_stat(%b, %c4) : (!llvm.ptr, i64) -> i64
      %init = layout.load %w, @msg_wt::@init : !llvm.ptr -> !llvm.ptr
      %x4 = llvm.call @udp_sendto(%s, %me, %pb, %init, %c113) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %half = arith.constant 300000000 : i64
      %n6 = llvm.call @udp_recvfrom(%s, %rip, %c2048, %null, %null, %half) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %k26 = arith.constant 26 : i64
      %r26 = llvm.call @t_expect_eq(%r25, %n6, %etime, %k26) : (i64, i64, i64, i64) -> i64
      %hrej1 = llvm.call @msg_stat(%b, %c4) : (!llvm.ptr, i64) -> i64
      %dh = arith.subi %hrej1, %hrej0 : i64
      %k27 = arith.constant 27 : i64
      %r27 = llvm.call @t_expect_eq(%r26, %dh, %c1, %k27) : (i64, i64, i64, i64) -> i64
      %c5001 = arith.constant 5001 : i64
      %c20s = arith.constant 20 : i64
      %g12 = func.call @probe(%w, %c5001, %c20s, %sec) : (!llvm.ptr, i64, i64, i64) -> i64
      %b5001 = arith.constant 137 : i64
      %k28 = arith.constant 28 : i64
      %r28 = llvm.call @t_expect_eq(%r27, %g12, %b5001, %k28) : (i64, i64, i64, i64) -> i64
      func.call @wt_teardown(%w) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      scf.yield %r28 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The last ACK's grant, range count and first two ranges.
  func.func private @wt_ack_fields(%st: !llvm.ptr) -> (i64, i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %ha = layout.size @msg_ack_frame
    %ss = layout.size @msg_sack
    %f = func.call @wt_frame_ptr(%st) : (!llvm.ptr) -> !llvm.ptr
    %gp = layout.addr %f, @msg_ack_frame::@grant : !llvm.ptr
    %g = llvm.call @le32_ld(%gp) : (!llvm.ptr) -> i64
    %np = layout.addr %f, @msg_ack_frame::@n : !llvm.ptr
    %nb = llvm.load %np : !llvm.ptr -> i8
    %n = arith.extui %nb : i8 to i64
    %r1 = llvm.getelementptr %f[%ha] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = llvm.getelementptr %r1[%ss] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l1p = layout.addr %r1, @msg_sack::@lo : !llvm.ptr
    %h1p = layout.addr %r1, @msg_sack::@hi : !llvm.ptr
    %l2p = layout.addr %r2, @msg_sack::@lo : !llvm.ptr
    %h2p = layout.addr %r2, @msg_sack::@hi : !llvm.ptr
    %l1 = llvm.call @le32_ld(%l1p) : (!llvm.ptr) -> i64
    %h1 = llvm.call @le32_ld(%h1p) : (!llvm.ptr) -> i64
    %l2 = llvm.call @le32_ld(%l2p) : (!llvm.ptr) -> i64
    %h2 = llvm.call @le32_ld(%h2p) : (!llvm.ptr) -> i64
    return %g, %n, %l1, %h1, %l2, %h2 : i64, i64, i64, i64, i64, i64
  }

  // X sends fragment [off, off + 1000) of its 5000-byte message 1 (from
  // data) and returns the kind of the endpoint's answer.
  func.func private @reasm_frag(%st: !llvm.ptr, %data: !llvm.ptr, %off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1000 = arith.constant 1000 : i64
    %c5000 = arith.constant 5000 : i64
    %sec = arith.constant 1000000000 : i64
    %p = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ctr = func.call @wt_ctr(%st) : (!llvm.ptr) -> i64
    %n = func.call @wt_data(%st, %c1, %c0, %c5000, %off, %p, %c1000, %ctr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %k = func.call @wt_frame(%st, %sec) : (!llvm.ptr, i64) -> i64
    return %k : i64
  }

  func.func @test_msg_reasm() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c1000 = arith.constant 1000 : i64
    %c2000 = arith.constant 2000 : i64
    %c3000 = arith.constant 3000 : i64
    %c4000 = arith.constant 4000 : i64
    %c5000 = arith.constant 5000 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %sec = arith.constant 1000000000 : i64
      %short = arith.constant 100000000 : i64
      %etime = arith.constant -110 : i64
      %eagain = arith.constant -11 : i64
      %wsz = layout.size @msg_wt
      %w = llvm.call @alloc_zeroed(%wsz) : (i64) -> !llvm.ptr
      %pb = arith.constant 19104 : i64
      %ps = arith.constant 19105 : i64
      %r6 = func.call @wt_setup(%w, %pb, %ps) : (!llvm.ptr, i64, i64) -> i64
      %b = layout.load %w, @msg_wt::@ep : !llvm.ptr -> !llvm.ptr
      %xpub = layout.addr %w, @msg_wt::@xpub : !llvm.ptr
      %data = llvm.call @alloc(%c5000) : (i64) -> !llvm.ptr
      %seed = arith.constant 3 : i64
      func.call @fill(%data, %c5000, %seed) : (!llvm.ptr, i64, i64) -> ()
      // Fragments 0, 2, 4 of message 1: each is ACKed, the last ACK lists
      // the three received ranges and grants the whole (short) message.
      %k0 = func.call @reasm_frag(%w, %data, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %k2 = func.call @reasm_frag(%w, %data, %c2000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %k4 = func.call @reasm_frag(%w, %data, %c4000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ks = arith.addi %k0, %k2 : i64
      %ks2 = arith.addi %ks, %k4 : i64
      %six = arith.constant 6 : i64
      %k7 = arith.constant 7 : i64
      %r7 = llvm.call @t_expect_eq(%r6, %ks2, %six, %k7) : (i64, i64, i64, i64) -> i64
      %a:6 = func.call @wt_ack_fields(%w) : (!llvm.ptr) -> (i64, i64, i64, i64, i64, i64)
      %k8 = arith.constant 8 : i64
      %r8 = llvm.call @t_expect_eq(%r7, %a#1, %c3, %k8) : (i64, i64, i64, i64) -> i64
      %k9 = arith.constant 9 : i64
      %r9 = llvm.call @t_expect_eq(%r8, %a#3, %c1000, %k9) : (i64, i64, i64, i64) -> i64
      %k10 = arith.constant 10 : i64
      %r10 = llvm.call @t_expect_eq(%r9, %a#4, %c2000, %k10) : (i64, i64, i64, i64) -> i64
      %k11 = arith.constant 11 : i64
      %r11 = llvm.call @t_expect_eq(%r10, %a#0, %c5000, %k11) : (i64, i64, i64, i64) -> i64
      // Incomplete: nothing delivered.
      %n1 = func.call @recv_len(%b, %short) : (!llvm.ptr, i64) -> i64
      %k12 = arith.constant 12 : i64
      %r12 = llvm.call @t_expect_eq(%r11, %n1, %etime, %k12) : (i64, i64, i64, i64) -> i64
      // The two missing fragments complete it: ACK [0, 5000), one
      // delivery with the exact bytes.
      %k1 = func.call @reasm_frag(%w, %data, %c1000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %k3 = func.call @reasm_frag(%w, %data, %c3000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %bb:6 = func.call @wt_ack_fields(%w) : (!llvm.ptr) -> (i64, i64, i64, i64, i64, i64)
      %one = arith.cmpi eq, %bb#1, %c1 : i64
      %all = arith.cmpi eq, %bb#3, %c5000 : i64
      %ack2 = arith.cmpi eq, %k3, %c2 : i64
      %o1 = arith.andi %one, %all : i1
      %o2 = arith.andi %o1, %ack2 : i1
      %k13 = arith.constant 13 : i64
      %r13 = llvm.call @t_expect(%r12, %o2, %k13) : (i64, i1, i64) -> i64
      %d14 = func.call @recv_is(%b, %xpub, %data, %c5000, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k14 = arith.constant 14 : i64
      %r14 = llvm.call @t_expect_eq(%r13, %d14, %c0, %k14) : (i64, i64, i64, i64) -> i64
      // A retransmitted fragment of the delivered message: ACKed as
      // complete, not delivered again.
      %dup0 = llvm.call @msg_stat(%b, %c12) : (!llvm.ptr, i64) -> i64
      %k5 = func.call @reasm_frag(%w, %data, %c2000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %c:6 = func.call @wt_ack_fields(%w) : (!llvm.ptr) -> (i64, i64, i64, i64, i64, i64)
      %is2 = arith.cmpi eq, %k5, %c2 : i64
      %full = arith.cmpi eq, %c#3, %c5000 : i64
      %o3 = arith.andi %is2, %full : i1
      %k15 = arith.constant 15 : i64
      %r15 = llvm.call @t_expect(%r14, %o3, %k15) : (i64, i1, i64) -> i64
      %n2 = func.call @recv_len(%b, %c0) : (!llvm.ptr, i64) -> i64
      %k16 = arith.constant 16 : i64
      %r16 = llvm.call @t_expect_eq(%r15, %n2, %eagain, %k16) : (i64, i64, i64, i64) -> i64
      %dup1 = llvm.call @msg_stat(%b, %c12) : (!llvm.ptr, i64) -> i64
      %ddup = arith.subi %dup1, %dup0 : i64
      %k17 = arith.constant 17 : i64
      %r17a = llvm.call @t_expect_eq(%r16, %ddup, %c1, %k17) : (i64, i64, i64, i64) -> i64
      // An authentic fragment of the delivered message in a datagram above
      // MSG_PKT_MAX (3000 payload bytes, which a duplicate would have been
      // decrypted into a 2 KiB scratch buffer for): rejected unread, no
      // ACK.
      %rej0 = llvm.call @msg_stat(%b, %c1) : (!llvm.ptr, i64) -> i64
      %small = layout.load %w, @msg_wt::@pkt : !llvm.ptr -> !llvm.ptr
      %c4096 = arith.constant 4096 : i64
      %wide = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      layout.store %wide, %w, @msg_wt::@pkt : !llvm.ptr, !llvm.ptr
      %ctrx = func.call @wt_ctr(%w) : (!llvm.ptr) -> i64
      %nx = func.call @wt_data(%w, %c1, %c0, %c5000, %c0, %data, %c3000, %ctrx) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      layout.store %small, %w, @msg_wt::@pkt : !llvm.ptr, !llvm.ptr
      llvm.call @free(%wide) : (!llvm.ptr) -> ()
      %kx = func.call @wt_frame(%w, %short) : (!llvm.ptr, i64) -> i64
      %rej1 = llvm.call @msg_stat(%b, %c1) : (!llvm.ptr, i64) -> i64
      %drej = arith.subi %rej1, %rej0 : i64
      %noack = arith.cmpi eq, %kx, %etime : i64
      %onerej = arith.cmpi eq, %drej, %c1 : i64
      %oversize = arith.andi %noack, %onerej : i1
      %k23 = arith.constant 23 : i64
      %r17 = llvm.call @t_expect(%r17a, %oversize, %k23) : (i64, i1, i64) -> i64
      // Message 2 (200000 bytes): after its 16 KiB unscheduled prefix the
      // grant is the received bytes + 32 KiB.
      %big = arith.constant 200000 : i64
      %pfx = arith.constant 16 : i64
      %kk = scf.for %i = %c0 to %pfx step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %off = arith.muli %i, %c1000 : i64
        %ctr = func.call @wt_ctr(%w) : (!llvm.ptr) -> i64
        %n = func.call @wt_data(%w, %c2, %c0, %big, %off, %data, %c1000, %ctr) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
        %k = func.call @wt_frame(%w, %sec) : (!llvm.ptr, i64) -> i64
        %a2 = arith.addi %acc, %k : i64
        scf.yield %a2 : i64
      }
      %thirty2 = arith.constant 32 : i64
      %k18 = arith.constant 18 : i64
      %r18 = llvm.call @t_expect_eq(%r17, %kk, %thirty2, %k18) : (i64, i64, i64, i64) -> i64
      %d:6 = func.call @wt_ack_fields(%w) : (!llvm.ptr) -> (i64, i64, i64, i64, i64, i64)
      %wantg = arith.constant 48768 : i64
      %k19 = arith.constant 19 : i64
      %r19 = llvm.call @t_expect_eq(%r18, %d#0, %wantg, %k19) : (i64, i64, i64, i64) -> i64
      // Message 3 with low mark 3: X gave message 2 up; message 3 is
      // delivered, and a late fragment of message 2 (sent before, with low
      // mark 2) is ACKed as done and not delivered.
      %ctr3 = func.call @wt_ctr(%w) : (!llvm.ptr) -> i64
      %n3 = func.call @wt_data(%w, %c3, %c3, %c1, %c0, %data, %c1, %ctr3) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      %d20 = func.call @recv_is(%b, %xpub, %data, %c1, %sec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k20 = arith.constant 20 : i64
      %r20 = llvm.call @t_expect_eq(%r19, %d20, %c0, %k20) : (i64, i64, i64, i64) -> i64
      %k3a = func.call @wt_frame(%w, %sec) : (!llvm.ptr, i64) -> i64
      %ctr4 = func.call @wt_ctr(%w) : (!llvm.ptr) -> i64
      %c20000 = arith.constant 20000 : i64
      %n4 = func.call @wt_data(%w, %c2, %c2, %big, %c20000, %data, %c1000, %ctr4) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      %k4a = func.call @wt_frame(%w, %sec) : (!llvm.ptr, i64) -> i64
      %e:6 = func.call @wt_ack_fields(%w) : (!llvm.ptr) -> (i64, i64, i64, i64, i64, i64)
      %done0 = arith.cmpi eq, %e#3, %big : i64
      %acked3 = arith.cmpi eq, %k3a, %c2 : i64
      %acked2 = arith.cmpi eq, %k4a, %c2 : i64
      %acked = arith.andi %acked3, %acked2 : i1
      %done = arith.andi %done0, %acked : i1
      %k21 = arith.constant 21 : i64
      %r21 = llvm.call @t_expect(%r20, %done, %k21) : (i64, i1, i64) -> i64
      %n5 = func.call @recv_len(%b, %short) : (!llvm.ptr, i64) -> i64
      %k22 = arith.constant 22 : i64
      %r22 = llvm.call @t_expect_eq(%r21, %n5, %etime, %k22) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%data) : (!llvm.ptr) -> ()
      func.call @wt_teardown(%w) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      scf.yield %r22 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The endpoint's fragment size towards X (IPv4): MTU - 20 - 8 - 59.
  func.func private @wt_fsz() -> i64 {
    %c87 = arith.constant 87 : i64
    %mtu = llvm.call @net_mtu() : () -> i64
    %f = arith.subi %mtu, %c87 : i64
    return %f : i64
  }

  // Confirms b's responder session with message 0 from X (delivered and
  // ACKed); 0 when it went through.
  func.func private @wt_confirm(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sec = arith.constant 1000000000 : i64
    %ctr = func.call @wt_ctr(%st) : (!llvm.ptr) -> i64
    %g = func.call @probe(%st, %ctr, %c0, %sec) : (!llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %g, %ctr : i64
    %v = arith.select %ok, %c0, %c1 : i64
    return %v : i64
  }

  // Receives n DATA fragments from the endpoint, each checked against
  // src (payload at its offset); returns the bitmask of fragment indices
  // received intact (fragment size fsz), and leaves the last frame in st.
  func.func private @wt_take(%st: !llvm.ptr, %src: !llvm.ptr, %n: i64, %fsz: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sec = arith.constant 1000000000 : i64
    %hf = layout.size @msg_data_frame
    %m = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %off = func.call @wt_next_data(%st, %sec) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %off, %c0 : i64
      %bit = scf.if %ok -> (i64) {
        %f = func.call @wt_frame_ptr(%st) : (!llvm.ptr) -> !llvm.ptr
        %pl = llvm.getelementptr %f[%hf] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %plen = layout.load %st, @msg_wt::@plen : !llvm.ptr -> i64
        %sp = llvm.getelementptr %src[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %same = llvm.call @t_memeq(%pl, %sp, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %idx = arith.divui %off, %fsz : i64
        %b = arith.shli %c1, %idx : i64
        %v = arith.select %same, %b, %c0 : i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %a2 = arith.ori %acc, %bit : i64
      scf.yield %a2 : i64
    }
    return %m : i64
  }

  // (incarnation, message ID) of the last DATA frame in st.
  func.func private @wt_data_id(%st: !llvm.ptr) -> (i64, i64) {
    %f = func.call @wt_frame_ptr(%st) : (!llvm.ptr) -> !llvm.ptr
    %ip = layout.addr %f, @msg_data_frame::@inc : !llvm.ptr
    %inc = llvm.call @le32_ld(%ip) : (!llvm.ptr) -> i64
    %sp = layout.addr %f, @msg_data_frame::@seq : !llvm.ptr
    %seq = llvm.call @le64_ld(%sp) : (!llvm.ptr) -> i64
    return %inc, %seq : i64, i64
  }

  func.func @test_msg_retx() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %sec = arith.constant 1000000000 : i64
      %two = arith.constant 2000000000 : i64
      %five = arith.constant 5000000000 : i64
      %wsz = layout.size @msg_wt
      %w = llvm.call @alloc_zeroed(%wsz) : (i64) -> !llvm.ptr
      %pb = arith.constant 19106 : i64
      %ps = arith.constant 19107 : i64
      %r6 = func.call @wt_setup(%w, %pb, %ps) : (!llvm.ptr, i64, i64) -> i64
      %cf = func.call @wt_confirm(%w) : (!llvm.ptr) -> i64
      %r7 = llvm.call @t_expect_eq(%r6, %cf, %c0, %c7) : (i64, i64, i64, i64) -> i64
      %b = layout.load %w, @msg_wt::@ep : !llvm.ptr -> !llvm.ptr
      %xpub = layout.addr %w, @msg_wt::@xpub : !llvm.ptr
      %fsz = func.call @wt_fsz() : () -> i64
      %len = arith.constant 8000 : i64
      %src = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
      %seed = arith.constant 9 : i64
      func.call @fill(%src, %len, %seed) : (!llvm.ptr, i64, i64) -> ()
      // 8000 bytes = 6 fragments, all in the unscheduled prefix and the
      // initial window: they arrive at once.
      %t = func.call @spawn_send(%b, %xpub, %src, %len, %five) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
      %mask = func.call @wt_take(%w, %src, %c6, %fsz) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %all6 = arith.constant 63 : i64
      %k8 = arith.constant 8 : i64
      %r8 = llvm.call @t_expect_eq(%r7, %mask, %all6, %k8) : (i64, i64, i64, i64) -> i64
      %id:2 = func.call @wt_data_id(%w) : (!llvm.ptr) -> (i64, i64)
      // X "lost" fragment 1: SACK [0, f) [2f, 8000).  Four fragments above
      // it were ACKed, so it comes back at once (DupThresh), with no
      // retransmission timeout.
      %f2 = arith.muli %fsz, %c2 : i64
      func.call @wt_ack(%w, %id#0, %id#1, %len, %c0, %fsz, %f2, %len, %c2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %again = func.call @wt_take(%w, %src, %c1, %fsz) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k9 = arith.constant 9 : i64
      %r9 = llvm.call @t_expect_eq(%r8, %again, %c2, %k9) : (i64, i64, i64, i64) -> i64
      %lost = llvm.call @msg_stat(%b, %c11) : (!llvm.ptr, i64) -> i64
      %k10 = arith.constant 10 : i64
      %r10 = llvm.call @t_expect_eq(%r9, %lost, %c1, %k10) : (i64, i64, i64, i64) -> i64
      %rto0 = llvm.call @msg_stat(%b, %c10) : (!llvm.ptr, i64) -> i64
      %k11 = arith.constant 11 : i64
      %r11 = llvm.call @t_expect_eq(%r10, %rto0, %c0, %k11) : (i64, i64, i64, i64) -> i64
      func.call @wt_ack(%w, %id#0, %id#1, %len, %c0, %len, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %j = work.join %t
      %k12 = arith.constant 12 : i64
      %r12 = llvm.call @t_expect_eq(%r11, %j, %c0, %k12) : (i64, i64, i64, i64) -> i64
      // A lost tail fragment: nothing after it can reveal the loss, so the
      // retransmission timeout resends it.
      %len2 = arith.constant 3000 : i64
      %t2 = func.call @spawn_send(%b, %xpub, %src, %len2, %five) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
      %mask2 = func.call @wt_take(%w, %src, %c3, %fsz) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %c7m = arith.constant 7 : i64
      %k13 = arith.constant 13 : i64
      %r13 = llvm.call @t_expect_eq(%r12, %mask2, %c7m, %k13) : (i64, i64, i64, i64) -> i64
      %id2:2 = func.call @wt_data_id(%w) : (!llvm.ptr) -> (i64, i64)
      func.call @wt_ack(%w, %id2#0, %id2#1, %len2, %c0, %f2, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %off = func.call @wt_next_data(%w, %two) : (!llvm.ptr, i64) -> i64
      %k14 = arith.constant 14 : i64
      %r14 = llvm.call @t_expect_eq(%r13, %off, %f2, %k14) : (i64, i64, i64, i64) -> i64
      %rto1 = llvm.call @msg_stat(%b, %c10) : (!llvm.ptr, i64) -> i64
      %k15 = arith.constant 15 : i64
      %r15 = llvm.call @t_expect_eq(%r14, %rto1, %c1, %k15) : (i64, i64, i64, i64) -> i64
      func.call @wt_ack(%w, %id2#0, %id2#1, %len2, %c0, %len2, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %j2 = work.join %t2
      %k16 = arith.constant 16 : i64
      %r16 = llvm.call @t_expect_eq(%r15, %j2, %c0, %k16) : (i64, i64, i64, i64) -> i64
      %retx = llvm.call @msg_stat(%b, %c9) : (!llvm.ptr, i64) -> i64
      %k17 = arith.constant 17 : i64
      %r17 = llvm.call @t_expect_eq(%r16, %retx, %c2, %k17) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%src) : (!llvm.ptr) -> ()
      func.call @wt_teardown(%w) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      scf.yield %r17 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // X takes the endpoint's DATA fragments until none arrives for idle ns
  // (or limit ns passed), ACKing each with [0, contiguous end) and grant.
  // Returns (highest fragment offset seen, contiguous end).
  func.func private @grant_round(%st: !llvm.ptr, %inc: i64, %seq: i64, %grant: i64, %hi0: i64, %idle: i64, %limit: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %until = arith.addi %t0, %limit : i64
    %res:3 = scf.while (%mx = %m1, %hi = %hi0, %go = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %before = arith.cmpi slt, %now, %until : i64
      %open = arith.cmpi ne, %go, %c0 : i64
      %more = arith.andi %before, %open : i1
      scf.condition(%more) %mx, %hi, %go : i64, i64, i64
    } do {
    ^bb0(%mx0: i64, %hi1: i64, %g0: i64):
      %off = func.call @wt_next_data(%st, %idle) : (!llvm.ptr, i64) -> i64
      %got = arith.cmpi sge, %off, %c0 : i64
      %o:3 = scf.if %got -> (i64, i64, i64) {
        %plen = layout.load %st, @msg_wt::@plen : !llvm.ptr -> i64
        %end = arith.addi %off, %plen : i64
        %adj = arith.cmpi sle, %off, %hi1 : i64
        %ext = arith.maxsi %hi1, %end : i64
        %hi2 = arith.select %adj, %ext, %hi1 : i64
        %mx2 = arith.maxsi %mx0, %off : i64
        func.call @wt_ack(%st, %inc, %seq, %grant, %c0, %hi2, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
        scf.yield %mx2, %hi2, %c1 : i64, i64, i64
      } else {
        scf.yield %mx0, %hi1, %c0 : i64, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
    }
    return %res#0, %res#1 : i64, i64
  }

  func.func @test_msg_grant() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %sec = arith.constant 1000000000 : i64
      %ten = arith.constant 10000000000 : i64
      %idle = arith.constant 150000000 : i64
      %limit = arith.constant 600000000 : i64
      %wsz = layout.size @msg_wt
      %w = llvm.call @alloc_zeroed(%wsz) : (i64) -> !llvm.ptr
      %pb = arith.constant 19108 : i64
      %ps = arith.constant 19109 : i64
      %r6 = func.call @wt_setup(%w, %pb, %ps) : (!llvm.ptr, i64, i64) -> i64
      %cf = func.call @wt_confirm(%w) : (!llvm.ptr) -> i64
      %r7 = llvm.call @t_expect_eq(%r6, %cf, %c0, %c7) : (i64, i64, i64, i64) -> i64
      %b = layout.load %w, @msg_wt::@ep : !llvm.ptr -> !llvm.ptr
      %xpub = layout.addr %w, @msg_wt::@xpub : !llvm.ptr
      %fsz = func.call @wt_fsz() : () -> i64
      %len = arith.constant 100000 : i64
      %src = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
      %seed = arith.constant 13 : i64
      func.call @fill(%src, %len, %seed) : (!llvm.ptr, i64, i64) -> ()
      %t = func.call @spawn_send(%b, %xpub, %src, %len, %ten) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
      // The first fragment names the message.
      %off0 = func.call @wt_next_data(%w, %sec) : (!llvm.ptr, i64) -> i64
      %k8 = arith.constant 8 : i64
      %r8 = llvm.call @t_expect_eq(%r7, %off0, %c0, %k8) : (i64, i64, i64, i64) -> i64
      %id:2 = func.call @wt_data_id(%w) : (!llvm.ptr) -> (i64, i64)
      %plen0 = layout.load %w, @msg_wt::@plen : !llvm.ptr -> i64
      // Grant 16384 (the unscheduled prefix): the sender stops at the last
      // fragment starting below it.
      %g1 = arith.constant 16384 : i64
      func.call @wt_ack(%w, %id#0, %id#1, %g1, %c0, %plen0, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %a:2 = func.call @grant_round(%w, %id#0, %id#1, %g1, %plen0, %idle, %limit) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64)
      %gm1 = arith.subi %g1, %c1 : i64
      %q1 = arith.divui %gm1, %fsz : i64
      %last1 = arith.muli %q1, %fsz : i64
      %k9 = arith.constant 9 : i64
      %r9 = llvm.call @t_expect_eq(%r8, %a#0, %last1, %k9) : (i64, i64, i64, i64) -> i64
      %waits = llvm.call @msg_stat(%b, %c16) : (!llvm.ptr, i64) -> i64
      %waited = arith.cmpi sgt, %waits, %c0 : i64
      %k10 = arith.constant 10 : i64
      %r10 = llvm.call @t_expect(%r9, %waited, %k10) : (i64, i1, i64) -> i64
      // Grant 50000.
      %g2 = arith.constant 50000 : i64
      func.call @wt_ack(%w, %id#0, %id#1, %g2, %c0, %a#1, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %b2:2 = func.call @grant_round(%w, %id#0, %id#1, %g2, %a#1, %idle, %limit) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64)
      %gm2 = arith.subi %g2, %c1 : i64
      %q2 = arith.divui %gm2, %fsz : i64
      %last2 = arith.muli %q2, %fsz : i64
      %k11 = arith.constant 11 : i64
      %r11 = llvm.call @t_expect_eq(%r10, %b2#0, %last2, %k11) : (i64, i64, i64, i64) -> i64
      // Everything.
      %three = arith.constant 3000000000 : i64
      func.call @wt_ack(%w, %id#0, %id#1, %len, %c0, %b2#1, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %c3:2 = func.call @grant_round(%w, %id#0, %id#1, %len, %b2#1, %idle, %three) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64)
      %k12 = arith.constant 12 : i64
      %r12 = llvm.call @t_expect_eq(%r11, %c3#1, %len, %k12) : (i64, i64, i64, i64) -> i64
      %j = work.join %t
      %k13 = arith.constant 13 : i64
      %r13 = llvm.call @t_expect_eq(%r12, %j, %c0, %k13) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%src) : (!llvm.ptr) -> ()
      func.call @wt_teardown(%w) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      scf.yield %r13 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- host peer (verify cases msg, msg-loss) ------------------------===//

  func.func private @put_key(%k: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %m = llvm.mlir.addressof @m_key : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %hd = llvm.mlir.addressof @hexd : !llvm.ptr
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %p = llvm.getelementptr %k[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      %hi = arith.shrui %v, %c4 : i64
      %lo = arith.andi %v, %c15 : i64
      %ph = llvm.getelementptr %hd[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %ph : !llvm.ptr -> i8
      llvm.call @putc(%ch) : (i8) -> ()
      %pl = llvm.getelementptr %hd[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cl = llvm.load %pl : !llvm.ptr -> i8
      llvm.call @putc(%cl) : (i8) -> ()
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // Echo service on port 19000 for tools/noise_peer.py (fixed host key):
  // every message goes back to its sender (straight from its receive
  // view) until "R0-MSG-END" or 180 s.  At least min messages must have
  // been echoed, every echo acknowledged, and with need_retx the endpoint
  // must have retransmitted.
  func.func private @echo_loop(%min: i64, %need_retx: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %st = func.call @ready() : () -> i64
    %r1 = llvm.call @t_expect_eq(%c0, %st, %c1, %c1) : (i64, i64, i64, i64) -> i64
    %null = llvm.mlir.zero : !llvm.ptr
    %port = arith.constant 19000 : i64
    %ep = llvm.call @msg_init(%null, %port) : (!llvm.ptr, i64) -> !llvm.ptr
    %pub = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %from = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.call @msg_public_key(%ep, %pub) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @put_key(%pub) : (!llvm.ptr) -> ()
    %host = llvm.mlir.addressof @host_pub : !llvm.ptr
    %e = llvm.call @msg_add_peer(%ep, %host, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r2 = llvm.call @t_expect_eq(%r1, %e, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %endm = llvm.mlir.addressof @endmsg : !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %limit = arith.constant 180000000000 : i64
    %dl = arith.addi %t0, %limit : i64
    %sendt = arith.constant 60000000000 : i64
    // state: (echoed, finished, failed sends)
    %res:3 = scf.while (%n = %c0, %fin = %c0, %bad = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %before = arith.cmpi slt, %now, %dl : i64
      %open = arith.cmpi eq, %fin, %c0 : i64
      %more = arith.andi %before, %open : i1
      scf.condition(%more) %n, %fin, %bad : i64, i64, i64
    } do {
    ^bb0(%n2: i64, %fin2: i64, %bad2: i64):
      %now2 = llvm.call @monotonic_ns() : () -> i64
      %left = arith.subi %dl, %now2 : i64
      %got = llvm.call @msg_recv_view(%ep, %from, %vp, %left) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %some = arith.cmpi sge, %got, %c0 : i64
      %out:3 = scf.if %some -> (i64, i64, i64) {
        %buf = llvm.load %vp : !llvm.ptr -> !llvm.ptr
        %is10 = arith.cmpi eq, %got, %c10 : i64
        %isend = scf.if %is10 -> (i1) {
          %eq = llvm.call @t_memeq(%buf, %endm, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          scf.yield %eq : i1
        } else {
          %false = arith.constant false
          scf.yield %false : i1
        }
        %o:3 = scf.if %isend -> (i64, i64, i64) {
          scf.yield %n2, %c1, %bad2 : i64, i64, i64
        } else {
          %x = llvm.call @msg_send(%ep, %from, %buf, %got, %sendt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %sent = arith.cmpi eq, %x, %c0 : i64
          %n3 = arith.addi %n2, %c1 : i64
          %b3 = arith.addi %bad2, %c1 : i64
          %nn = arith.select %sent, %n3, %n2 : i64
          %nb = arith.select %sent, %bad2, %b3 : i64
          scf.yield %nn, %fin2, %nb : i64, i64, i64
        }
        llvm.call @msg_release(%buf) : (!llvm.ptr) -> ()
        scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
      } else {
        scf.yield %n2, %fin2, %bad2 : i64, i64, i64
      }
      scf.yield %out#0, %out#1, %out#2 : i64, i64, i64
    }
    %nl = arith.constant 10 : i8
    %me = llvm.mlir.addressof @m_echo : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    llvm.call @putu64(%res#0) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %fs = llvm.call @msg_stat(%ep, %c8) : (!llvm.ptr, i64) -> i64
    %rt = llvm.call @msg_stat(%ep, %c9) : (!llvm.ptr, i64) -> i64
    %to = llvm.call @msg_stat(%ep, %c10) : (!llvm.ptr, i64) -> i64
    %sl = llvm.call @msg_stat(%ep, %c11) : (!llvm.ptr, i64) -> i64
    %m1 = llvm.mlir.addressof @m_retx : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%fs) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_retx2 : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%rt) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_retx3 : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%to) : (i64) -> ()
    %m4 = llvm.mlir.addressof @m_retx4 : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    llvm.call @putu64(%sl) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %r3 = llvm.call @t_expect_eq(%r2, %res#1, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %enough = arith.cmpi uge, %res#0, %min : i64
    %k4 = arith.constant 4 : i64
    %r4 = llvm.call @t_expect(%r3, %enough, %k4) : (i64, i1, i64) -> i64
    %k5 = arith.constant 5 : i64
    %r5 = llvm.call @t_expect_eq(%r4, %res#2, %c0, %k5) : (i64, i64, i64, i64) -> i64
    %true = arith.constant true
    %noretx = arith.xori %need_retx, %true : i1
    %did = arith.cmpi sgt, %rt, %c0 : i64
    %okr = arith.ori %noretx, %did : i1
    %k6 = arith.constant 6 : i64
    %r6 = llvm.call @t_expect(%r5, %okr, %k6) : (i64, i1, i64) -> i64
    llvm.call @msg_close(%ep) : (!llvm.ptr) -> ()
    return %r6 : i64
  }

  func.func @test_msg_host_peer() -> i64 attributes {test.cases = "msg", test.timeout_ms = 200000 : i64} {
    %c100 = arith.constant 100 : i64
    %false = arith.constant false
    %r = func.call @echo_loop(%c100, %false) : (i64, i1) -> i64
    return %r : i64
  }

  func.func @test_msg_loss_peer() -> i64 attributes {test.cases = "msg-loss", test.timeout_ms = 200000 : i64} {
    %c10 = arith.constant 10 : i64
    %true = arith.constant true
    %r = func.call @echo_loop(%c10, %true) : (i64, i1) -> i64
    return %r : i64
  }
}
