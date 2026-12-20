// TCP (RFC 9293; spec §11.2, §11.4): connection table, the state machine
// for arriving segments, connection timers and the operations behind the
// socket API (net/socket.mlir).  The sender side (send buffer, segment
// construction, ACK/SACK processing, RACK-TLP, RTO) is net/tcp_out.mlir,
// receive reassembly is net/tcp_rbuf.mlir, the RTT estimator and the
// pacing rate net/tcp_cc.mlir, the congestion controllers net/cc*.mlir.
//
// Connection table.  1024 hash buckets of singly linked TCBs, keyed like
// UDP (net/udp.mlir) by mix64 of (local port, remote address, remote port);
// listeners are hashed with a zero remote address and port.  Input looks up
// the exact 4-tuple (local address compared too) and then a listener for
// the destination port (bound to the destination address or to any).
// Segment input (tcp_input, tcp_icmp_error) looks up and processes a
// segment inside one RCU read-side section and takes no reference: the
// TCB's memory outlives the section (it is freed by call_rcu after a grace
// period once its last reference is gone), and the table's own reference
// is known to be held while, under the TCB lock, the TCB is still hashed
// (unhashing happens only in tcp_set_closed, with the lock held), so no
// shared counter is written per packet (spec §11.4).  Insertions and
// removals take only the locks of the buckets involved (TCP_TAB_STRIPES
// striped spinlocks, one 64-byte line each: bucket b uses stripe b mod
// TCP_TAB_STRIPES; two buckets are locked in stripe order) and publish
// with release stores, so connection set-up and tear-down on different
// CPUs (short HTTP / TLS connections) no longer serialise on one table
// lock.  O(1) expected per lookup.
//
// References: the table (while hashed), the user (socket handle; for a
// passively opened child the accept queue holds it until tcp_accept hands
// it out), an armed timer, a pending timer event, and a SYN-queue child's
// reference to its listener (taken under the listener's bucket lock
// while the listener is hashed).
//
// Listeners (spec §11.4): SYN processing takes no listener lock (the
// SYN-queue and accept counts are atomics on the listener, as in Linux's
// lockless listener since 4.4).  The accept queue is split into one
// sub-queue per CPU online at listen time (@tcp_acceptq, each with its
// own lock on its own cache line), after Pesterev, Strauss, Zeldovich &
// Morris, "Improving Network Connection Locality on Multicore Systems"
// (Affinity-Accept), EuroSys 2012: a child whose handshake completes on
// CPU c (the receive CPU of its flow under RSS / RPS) joins sub-queue
// c mod n, and an acceptor pops its own CPU's sub-queue first, then the
// others in turn (an empty sub-queue costs one load, no lock), so
// handshakes completing on different CPUs never contend and accepted
// connections tend to be served where their packets arrive.  The backlog
// check stays exact (one atomic accept count per listener).  Accept pop
// O(n) sub-queue probes worst case, join O(1).
//
// Locking.  Per-TCB spinlock (preemption off, interrupts on: no interrupt
// handler takes it).  Segments built under the lock are queued on the TCB
// and transmitted after it is dropped, so a looped-back segment never
// re-enters a locked TCB.  Order: TCB lock -> table lock; TCB lock ->
// listener accept-queue lock.  Segments to our own addresses go through
// a TCP worker (net/tcp_timer.mlir) instead of a nested ip_output call
// (bounded recursion).
//
// ISN (RFC 6528 §3): SipHash-2-4 of (local, remote address, ports) keyed
// with a random 128-bit secret, plus a 4 us clock.  Timestamp offsets per
// connection come from a second key (RFC 7323 §5.4).
//
// Buffers: the receive buffer starts at TCP_RCVBUF_INIT (256 KiB) and
// grows by dynamic right-sizing up to TCP_RCVBUF_MAX (6 MiB; see
// rcv_space_adjust) with window scale TCP_RCV_SHIFT = 7; 256 KiB send per
// connection; listeners have none.  MSS: path MTU (pmtu_get) minus 40 / 60
// header bytes, at least 536 / 1220; the send MSS is the smaller of that
// and the peer's MSS option (536 / 1220 without one).
//
// TCB: @tcp_conn in guest/layout/tcp_conn.mlir (field names and their
// meaning there; this module and net/tcp_out.mlir address it by name).
// Spec §11.4 split: @tcp_conn is the hot part (1024 bytes, 16 cache lines
// grouped by the path that uses them: lookup, sequence space, windows,
// buffers and scoreboard, RACK, deadlines, timer, congestion control, RTT,
// counters, waits); tcp_tcb_new allocates the separate cold block
// @tcp_cold (@cold) with it for listener and handshake state, keepalive,
// the connection-state wait, the Eifel / undo saves, urgent-byte delivery,
// ECN details and rare counters, and tcb_free_rcu frees both.  Rare paths
// (resets, SYN cookies and children, SYN-SENT, FIN, urgent data, undo,
// D-SACK, RTO and TLP, TIME-WAIT, closing) are noinline cold functions so
// the per-segment code stays compact.
// States: 0 CLOSED 1 LISTEN 2 SYN-SENT 3 SYN-RECEIVED 4 ESTABLISHED
// 5 FIN-WAIT-1 6 FIN-WAIT-2 7 CLOSE-WAIT 8 CLOSING 9 LAST-ACK 10 TIME-WAIT.
// Flags: 1 NODELAY 4 SACK 8 timestamps 16 window scale 32 FIN received
// 64 FIN queued 128 FIN sent 256 FIN acked 512 passive 1024 read shut
// 2048 orphan 4096 ACK now 8192 in recovery 16384 OOBINLINE
// 32768 no undo (network duplication seen) 65536 SYN acked
// 131072 TLP retransmitted 262144 listener 1048576 SYN retransmitted
// 2097152 recovery after an RTO 4194304 ECN negotiated 8388608 ECE
// pending (echoing a CE mark) 16777216 CWR pending.
//
// Parsed segment: @tcp_seg (guest/layout/tcp_conn.mlir), including the
// ECN field of the IP header.
// Loopback queue node: @tcp_lpnode; queues {lock, head, tail}: @tcp_queue.
//
// API:
//   tcp_init()                       idempotent; protocol 6 and the task
//   tcp_input(pkt)                   consumes pkt
//   tcp_stat(k): 0 segments in, 1 out, 2 bad, 3 RST for no connection,
//     4 retransmissions, 5 active opens, 6 passive opens, 7 resets sent,
//     8 challenge ACKs, 9 SYNs dropped (queues full), 10 allocation
//     failures, 11 output errors, 12 connections established, 13 timeouts,
//     14 challenge ACKs suppressed by the rate limit, 15 SYN cookies
//     sent, 16 connections opened from a SYN cookie
//   tcp_conn_count() -> live TCBs
//   tcp_set_output_hook(fn|null)     fn(pkt, src16, dst16) receives every
//     outgoing segment (the TCP header at the pkt's data offset) instead
//     of the loopback queue / ip_output; it passes on what it keeps
//     flowing with tcp_emit (the `net trace tcp` segment tracer)
//   tcp_emit(pkt, src16, dst16)      the normal way out (consumes pkt)
//   tcp_device_path(dst16) -> i1     segments to dst16 go to the network
//     device (no output hook, not a local address)
//   Socket operations that never block (t = TCB; the socket API of
//   net/socket.mlir documents them) and the primitives its blocking calls
//   use: tcp_listen(a16|null, port, backlog)
//     -> t|err, tcpi_connect(a16, port) -> t|err, tcpi_accept_pop(l, home) ->
//     child|0|err, tcp_accept_queues(l) -> n, tcpi_accept_wait(l, i) ->
//     wait object of sub-queue i, tcpi_read(t, buf, cap) -> n|0 EOF|-EAGAIN|err,
//     tcpi_read_view(t, sg[2]) -> n|0 EOF|-EAGAIN|err (the readable bytes
//     in place: one or two @sg pieces of the receive ring, valid until
//     the next tcp_recv_consume / tcpi_read), tcp_recv_consume(t, n),
//     tcpi_write(t, buf, len, urg) -> n (0 = buffer full)|-EAGAIN|err,
//     tcp_recv_oob(t, buf) -> 1|0|-EINVAL|-EAGAIN, tcp_urgent_mark(t)
//     -> bytes before the mark|-ENODATA, tcp_shutdown(t, how) ->
//     0|err, tcp_close(t), tcp_setopt(t, opt, val) -> 0|err,
//     tcp_info(t, out), tcp_peer(t, out16) -> port, tcpi_state(t),
//     tcpi_error(t) -> pending -errno|0, tcpi_wait(t, k) -> wait object
//     (0 rx, 1 tx, 2 state), tcpi_iotimeout(t) -> ns
//
// This part (net/tcp_conn.mlir): flags and counters, references, the
// loopback and output path, the connection table, the connection life
// cycle and the socket operations.  Arriving segments are net/tcp_in.mlir,
// timers and the TCP task net/tcp_timer.mlir.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @slab_zalloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @call_rcu(!llvm.ptr, !llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wheel_timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @mix64(i64) -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @be16_ld(!llvm.ptr) -> i64
  func.func private @tcp_worker_q(i64) -> !llvm.ptr
  llvm.func @siphash(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_linearize(!llvm.ptr) -> i64
  llvm.func @ip_output(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ipa_is_unspec(!llvm.ptr) -> i1
  llvm.func @net_addr_is_local(!llvm.ptr) -> i1
  llvm.func @net_src_for(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pmtu_get(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @rbuf_init(!llvm.ptr, i64) -> i64
  llvm.func @rbuf_free(!llvm.ptr)
  llvm.func @rbuf_view(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @rbuf_avail(!llvm.ptr) -> i64
  llvm.func @rbuf_window(!llvm.ptr) -> i64
  llvm.func @rbuf_size(!llvm.ptr) -> i64
  llvm.func @rbuf_nxt(!llvm.ptr) -> i64
  llvm.func @rbuf_ooo_end(!llvm.ptr) -> i64
  llvm.func @rbuf_head(!llvm.ptr) -> i64
  llvm.func @rbuf_skip(!llvm.ptr, i64) -> i64
  llvm.func @cc_init(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @cc_set(!llvm.ptr, i64, i64) -> i64
  llvm.func @cc_id(!llvm.ptr) -> i64
  llvm.func @cc_default() -> i64
  llvm.func @cc_cwnd(!llvm.ptr) -> i64
  llvm.func @cc_ssthresh(!llvm.ptr) -> i64
  llvm.func @cc_detail(!llvm.ptr, i64) -> i64
  llvm.func @rtt_init(!llvm.ptr)
  llvm.func @rtt_rto_ns(!llvm.ptr) -> i64
  llvm.func @rtt_srtt_ns(!llvm.ptr) -> i64
  llvm.func @rtt_rttvar_ns(!llvm.ptr) -> i64
  llvm.func @rtt_latest_ns(!llvm.ptr) -> i64
  llvm.func @tcpo_init_send(!llvm.ptr, i64) -> i64
  llvm.func @tcpo_free(!llvm.ptr)
  llvm.func @tcpo_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tcpo_output(!llvm.ptr, i64)
  llvm.func @tcpo_send_ack(!llvm.ptr)
  llvm.func @tcpo_send_rst(!llvm.ptr)
  llvm.func @tcpo_send_syn(!llvm.ptr)
  llvm.func @tcpo_mss_eff(!llvm.ptr) -> i64
  func.func private @tcp_timer_fire(!llvm.ptr)
  func.func private @tcp_timer_update(!llvm.ptr)
  func.func private @tcp_rcv_wnd(!llvm.ptr) -> i64
  func.func private @tcp_finish(!llvm.ptr, i64)
  func.func private @tcp_init()
  func.func private @tcp_rcv_space_adjust(!llvm.ptr, !llvm.ptr, i64)

  // TCP_TAB_STRIPES bucket locks, one per 64-byte line (bucket b is
  // guarded by stripe b mod TCP_TAB_STRIPES).
  llvm.mlir.global internal @tab_locks() {alignment = 64 : i64} : !llvm.array<16384 x i8> {
    %z = llvm.mlir.zero : !llvm.array<16384 x i8>
    llvm.return %z : !llvm.array<16384 x i8>
  }
  llvm.mlir.global internal @buckets(dense<0> : tensor<1024xi64>) {alignment = 8 : i64} : !llvm.array<1024 x i64>
  // Per-CPU counter block (core/pcpuctr.mlir), created on first use.
  llvm.mlir.global internal @stats() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  func.func private @stats_ctr() -> !llvm.ptr {
    %s = llvm.mlir.addressof @stats : !llvm.ptr
    %n = arith.constant 17 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  // SipHash keys: words 0-1 ISN, 2-3 timestamp offsets, 4-5 SYN cookies.
  llvm.mlir.global external @tcp_secret(dense<0> : tensor<6xi64>) {alignment = 8 : i64} : !llvm.array<6 x i64>
  // Live TCBs: per-CPU +1 at creation, -1 at release, summed on read.
  llvm.mlir.global internal @conns() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @conns_add(%d: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = llvm.mlir.addressof @conns : !llvm.ptr
    %c = func.call @pcpu_ctr_once(%s, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @pcpu_ctr_add(%c, %c0, %d) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  llvm.mlir.global internal @hook(0 : i64) {alignment = 8 : i64} : i64
  // The unspecified address (listener hash keys).
  llvm.mlir.global internal constant @zero_addr(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>

  //===-- flags and state -------------------------------------------------===//

  func.func @tcp_has(%t: !llvm.ptr, %bit: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %f = layout.load %t, @tcp_conn::@flags : !llvm.ptr -> i64
    %b = arith.andi %f, %bit : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }
  func.func @tcp_fset(%t: !llvm.ptr, %bit: i64) {
    %f = layout.load %t, @tcp_conn::@flags : !llvm.ptr -> i64
    %n = arith.ori %f, %bit : i64
    layout.store %n, %t, @tcp_conn::@flags : i64, !llvm.ptr
    return
  }
  func.func @tcp_fclr(%t: !llvm.ptr, %bit: i64) {
    %all = arith.constant -1 : i64
    %f = layout.load %t, @tcp_conn::@flags : !llvm.ptr -> i64
    %nb = arith.xori %bit, %all : i64
    %n = arith.andi %f, %nb : i64
    layout.store %n, %t, @tcp_conn::@flags : i64, !llvm.ptr
    return
  }
  func.func @tcp_state(%t: !llvm.ptr) -> i64 {
    %s = layout.load %t, @tcp_conn::@state : !llvm.ptr -> i64
    return %s : i64
  }
  func.func @tcp_set_state(%t: !llvm.ptr, %s: i64) {
    %c7 = arith.constant 7 : i64
    layout.store %s, %t, @tcp_conn::@state : i64, !llvm.ptr
    func.call @tcp_note_wake(%t, %c7) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func @tcp_sdiff(%a: i64, %b: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %d = arith.subi %a, %b : i64
    %s = arith.shli %d, %c32 : i64
    %r = arith.shrsi %s, %c32 : i64
    return %r : i64
  }

  func.func @tcp_count(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func @tcp_stat(%k: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %kk = arith.minui %k, %c16 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%g, %kk) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func @tcp_conn_count() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @conns : !llvm.ptr
    %c = func.call @pcpu_ctr_once(%g, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%c, %c0) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func @tcp_set_output_hook(%fn: !llvm.ptr) {
    %g = llvm.mlir.addressof @hook : !llvm.ptr
    %v = llvm.ptrtoint %fn : !llvm.ptr to i64
    llvm.store %v, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Whether segments to dst16 reach the network device (neither the
  // output hook nor the loopback queue takes them): only then may they be
  // GSO packets for the device to segment (net/tcp_out.mlir).
  func.func @tcp_device_path(%dst: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @hook : !llvm.ptr
    %h = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %unhooked = arith.cmpi eq, %h, %c0 : i64
    %local = llvm.call @net_addr_is_local(%dst) : (!llvm.ptr) -> i1
    %true = arith.constant true
    %remote = arith.xori %local, %true : i1
    %r = arith.andi %unhooked, %remote : i1
    return %r : i1
  }

  //===-- references ------------------------------------------------------===//

  func.func @tcp_ref_get(%t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %t, @tcp_conn::@refs : !llvm.ptr
    %o = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  func.func private @tcb_free_rcu(%t: !llvm.ptr) {
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %rb, %null : !llvm.ptr
    scf.if %has {
      llvm.call @rbuf_free(%rb) : (!llvm.ptr) -> ()
      llvm.call @free(%rb) : (!llvm.ptr) -> ()
    }
    llvm.call @tcpo_free(%t) : (!llvm.ptr) -> ()
    %cb = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %aq = layout.load %cb, @tcp_cold::@acceptq : !llvm.ptr -> !llvm.ptr
    %hasq = llvm.icmp "ne" %aq, %null : !llvm.ptr
    scf.if %hasq {
      llvm.call @free(%aq) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%cb) : (!llvm.ptr) -> ()
    %ccf = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
    %pb = layout.load %ccf, @cc::@priv : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%pb) : (!llvm.ptr) -> ()
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    func.call @conns_add(%m1) : (i64) -> ()
    return
  }

  func.func @tcp_ref_put(%t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %t, @tcp_conn::@refs : !llvm.ptr
    %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %o, %c1 : i64
    scf.if %last {
      %fp = work.fn_addr @tcb_free_rcu
      llvm.call @call_rcu(%fp, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  //===-- wakes and transmission ------------------------------------------===//

  func.func @tcp_note_wake(%t: !llvm.ptr, %bits: i64) {
    %w = layout.load %t, @tcp_conn::@wakes : !llvm.ptr -> i64
    %n = arith.ori %w, %bits : i64
    layout.store %n, %t, @tcp_conn::@wakes : i64, !llvm.ptr
    return
  }

  func.func @tcp_lock(%t: !llvm.ptr) {
    llvm.call @spin_lock(%t) : (!llvm.ptr) -> ()
    return
  }

  // A segment for a path that reads it as one buffer (the hook, the
  // loopback queue): payload referenced in the send ring (built while
  // the path was the device's, net/tcp_out.mlir) is copied in; false
  // (pkt dropped and counted as an output error) when it does not fit.
  func.func private @linear(%pkt: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c11 = arith.constant 11 : i64
    %r = llvm.call @pkt_linearize(%pkt) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
    } else {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      func.call @tcp_count(%c11) : (i64) -> ()
    }
    return %ok : i1
  }

  // Sends one segment from src16 to dst16 (consumes pkt): to the output
  // hook when one is installed, else tcp_emit.
  func.func @tcp_xmit(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @hook : !llvm.ptr
    %h = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %hooked = arith.cmpi ne, %h, %c0 : i64
    scf.if %hooked {
      %lin = func.call @linear(%pkt) : (!llvm.ptr) -> i1
      scf.if %lin {
        %fn = llvm.inttoptr %h : i64 to !llvm.ptr
        llvm.call %fn(%pkt, %src, %dst) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      }
    } else {
      func.call @tcp_emit(%pkt, %src, %dst) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // A segment's way out (consumes pkt): the loopback queue for a local
  // destination, else ip_output.
  func.func @tcp_emit(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c11 = arith.constant 11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %local = llvm.call @net_addr_is_local(%dst) : (!llvm.ptr) -> i1
    scf.if %local {
      // Loopback node: next, pkt, src (16), dst (16).
      %nsz = layout.size @tcp_lpnode
      %lin = func.call @linear(%pkt) : (!llvm.ptr) -> i1
      %n = scf.if %lin -> (!llvm.ptr) {
        %x = llvm.call @alloc(%nsz) : (i64) -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %ok = llvm.icmp "ne" %n, %null : !llvm.ptr
      %fail = arith.xori %ok, %lin : i1
      scf.if %ok {
        layout.store %null, %n, @tcp_lpnode::@next : !llvm.ptr, !llvm.ptr
        layout.store %pkt, %n, @tcp_lpnode::@pkt : !llvm.ptr, !llvm.ptr
        %sp = layout.addr %n, @tcp_lpnode::@src : !llvm.ptr
        llvm.call @ipa_copy(%sp, %src) : (!llvm.ptr, !llvm.ptr) -> ()
        %dp = layout.addr %n, @tcp_lpnode::@dst : !llvm.ptr
        llvm.call @ipa_copy(%dp, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
        // The worker of the flow: a symmetric hash of both endpoints, so
        // a connection's two directions and all its segments go to one
        // worker, in order (RPS-style spreading of loopback traffic).
        %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
        %lsp = llvm.call @be16_ld(%f) : (!llvm.ptr) -> i64
        %f2 = llvm.getelementptr %f[2] : (!llvm.ptr) -> !llvm.ptr, i8
        %ldp = llvm.call @be16_ld(%f2) : (!llvm.ptr) -> i64
        %hs = llvm.call @fnv1a64(%src, %c16) : (!llvm.ptr, i64) -> i64
        %hd = llvm.call @fnv1a64(%dst, %c16) : (!llvm.ptr, i64) -> i64
        %ha = arith.addi %hs, %hd : i64
        %pp = arith.addi %lsp, %ldp : i64
        %c32 = arith.constant 32 : i64
        %pps = arith.shli %pp, %c32 : i64
        %hx = arith.xori %ha, %pps : i64
        %h = llvm.call @mix64(%hx) : (i64) -> i64
        %wq = func.call @tcp_worker_q(%h) : (i64) -> !llvm.ptr
        %q = layout.addr %wq, @tcp_worker_q::@lpq : !llvm.ptr
        func.call @q_push(%q, %n) : (!llvm.ptr, !llvm.ptr) -> ()
        %w = layout.addr %wq, @tcp_worker_q::@wq : !llvm.ptr
        work.wake %w, %c0
      }
      // Linear but no node (a failed linearize already dropped it).
      scf.if %fail {
        llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
        func.call @tcp_count(%c11) : (i64) -> ()
      }
    } else {
      %r = llvm.call @ip_output(%pkt, %src, %dst, %c6, %c16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %bad = arith.cmpi slt, %r, %c0 : i64
      scf.if %bad {
        func.call @tcp_count(%c11) : (i64) -> ()
      }
    }
    return
  }

  // Interrupt-safe queue {lock, head, tail} linked through word 0.
  func.func private @q_push(%q: !llvm.ptr, %n: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%q) : (!llvm.ptr) -> ()
    %tail = layout.load %q, @tcp_queue::@tail : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %tail, %null : !llvm.ptr
    scf.if %empty {
      layout.store %n, %q, @tcp_queue::@head : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %n, %tail, @tcp_lpnode::@next : !llvm.ptr, !llvm.ptr
    }
    layout.store %n, %q, @tcp_queue::@tail : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%q) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }
  func.func @tcp_q_pop(%q: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%q) : (!llvm.ptr) -> ()
    %h = layout.load %q, @tcp_queue::@head : !llvm.ptr -> !llvm.ptr
    %some = llvm.icmp "ne" %h, %null : !llvm.ptr
    scf.if %some {
      %next = layout.load %h, @tcp_lpnode::@next : !llvm.ptr -> !llvm.ptr
      layout.store %next, %q, @tcp_queue::@head : !llvm.ptr, !llvm.ptr
      %none = llvm.icmp "eq" %next, %null : !llvm.ptr
      scf.if %none {
        layout.store %null, %q, @tcp_queue::@tail : !llvm.ptr, !llvm.ptr
      }
    }
    llvm.call @spin_unlock(%q) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return %h : !llvm.ptr
  }

  // Drops the TCB lock, then transmits the queued segments and performs
  // the pending wake-ups (1 rx, 2 tx, 4 state).
  func.func @tcp_unlock_tx(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %list = layout.load %t, @tcp_conn::@out_head : !llvm.ptr -> !llvm.ptr
    layout.store %null, %t, @tcp_conn::@out_head : !llvm.ptr, !llvm.ptr
    layout.store %null, %t, @tcp_conn::@out_tail : !llvm.ptr, !llvm.ptr
    %w = layout.load %t, @tcp_conn::@wakes : !llvm.ptr -> i64
    layout.store %c0, %t, @tcp_conn::@wakes : i64, !llvm.ptr
    llvm.call @spin_unlock(%t) : (!llvm.ptr) -> ()
    %src = layout.addr %t, @tcp_conn::@laddr : !llvm.ptr
    %dst = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
    %e = scf.while (%p = %list) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %p, %null : !llvm.ptr
      scf.condition(%more) %p : !llvm.ptr
    } do {
    ^bb0(%p: !llvm.ptr):
      %next = layout.load %p, @pkt::@next : !llvm.ptr -> !llvm.ptr
      func.call @tcp_xmit(%p, %src, %dst) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      scf.yield %next : !llvm.ptr
    }
    %wr = arith.andi %w, %c1 : i64
    %b1 = arith.cmpi ne, %wr, %c0 : i64
    scf.if %b1 {
      %o = layout.addr %t, @tcp_conn::@rx_wait : !llvm.ptr
      work.wake %o, %c0
    }
    %wt = arith.andi %w, %c2 : i64
    %b2 = arith.cmpi ne, %wt, %c0 : i64
    scf.if %b2 {
      %o = layout.addr %t, @tcp_conn::@tx_wait : !llvm.ptr
      work.wake %o, %c0
    }
    %ws = arith.andi %w, %c4 : i64
    %b3 = arith.cmpi ne, %ws, %c0 : i64
    scf.if %b3 {
      %cold1 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %o = layout.addr %cold1, @tcp_cold::@state_wait : !llvm.ptr
      work.wake %o, %c0
    }
    return
  }

  //===-- table -----------------------------------------------------------===//

  func.func private @hash(%lport: i64, %raddr: !llvm.ptr, %rport: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c29 = arith.constant 29 : i64
    %mask = arith.constant 1023 : i64
    %lo = llvm.load %raddr {alignment = 1 : i64} : !llvm.ptr -> i64
    %hp = llvm.getelementptr %raddr[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hi = llvm.load %hp {alignment = 1 : i64} : !llvm.ptr -> i64
    %hr = llvm.intr.fshl(%hi, %hi, %c29) : (i64, i64, i64) -> i64
    %pp = arith.shli %lport, %c16 : i64
    %ports = arith.ori %pp, %rport : i64
    %k1 = arith.xori %ports, %lo : i64
    %k = arith.xori %k1, %hr : i64
    %m = llvm.call @mix64(%k) : (i64) -> i64
    %b = arith.andi %m, %mask : i64
    return %b : i64
  }
  func.func private @bucket(%b: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @buckets : !llvm.ptr
    %p = llvm.getelementptr %g[0, %b] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<1024 x i64>
    return %p : !llvm.ptr
  }
  func.func @tcp_tcb_bucket(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lport = layout.load %t, @tcp_conn::@lport : !llvm.ptr -> i64
    %rport = layout.load %t, @tcp_conn::@rport : !llvm.ptr -> i64
    %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
    %b = func.call @hash(%lport, %ra, %rport) : (i64, !llvm.ptr, i64) -> i64
    return %b : i64
  }

  // The lock stripe of bucket b.
  func.func private @stripe(%b: i64) -> i64 {
    %n = layout.constant @TCP_TAB_STRIPES
    %c1 = arith.constant 1 : i64
    %m = arith.subi %n, %c1 : i64
    %s = arith.andi %b, %m : i64
    return %s : i64
  }
  func.func private @stripe_lock(%s: i64) -> !llvm.ptr {
    %c64 = arith.constant 64 : i64
    %g = llvm.mlir.addressof @tab_locks : !llvm.ptr
    %o = arith.muli %s, %c64 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Locks the buckets b1 and b2 (stripes in increasing order, once when
  // they share one).  Preemption off, interrupts on.
  func.func @tcp_tab_lock2(%b1: i64, %b2: i64) {
    %s1 = func.call @stripe(%b1) : (i64) -> i64
    %s2 = func.call @stripe(%b2) : (i64) -> i64
    %lo = arith.minui %s1, %s2 : i64
    %hi = arith.maxui %s1, %s2 : i64
    %l1 = func.call @stripe_lock(%lo) : (i64) -> !llvm.ptr
    llvm.call @spin_lock(%l1) : (!llvm.ptr) -> ()
    %two = arith.cmpi ne, %lo, %hi : i64
    scf.if %two {
      %l2 = func.call @stripe_lock(%hi) : (i64) -> !llvm.ptr
      llvm.call @spin_lock(%l2) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func @tcp_tab_unlock2(%b1: i64, %b2: i64) {
    %s1 = func.call @stripe(%b1) : (i64) -> i64
    %s2 = func.call @stripe(%b2) : (i64) -> i64
    %lo = arith.minui %s1, %s2 : i64
    %hi = arith.maxui %s1, %s2 : i64
    %two = arith.cmpi ne, %lo, %hi : i64
    scf.if %two {
      %l2 = func.call @stripe_lock(%hi) : (i64) -> !llvm.ptr
      llvm.call @spin_unlock(%l2) : (!llvm.ptr) -> ()
    }
    %l1 = func.call @stripe_lock(%lo) : (i64) -> !llvm.ptr
    llvm.call @spin_unlock(%l1) : (!llvm.ptr) -> ()
    return
  }

  // t's bucket locked.
  func.func @tcp_link(%t: !llvm.ptr) {
    %b = func.call @tcp_tcb_bucket(%t) : (!llvm.ptr) -> i64
    %bp = func.call @bucket(%b) : (i64) -> !llvm.ptr
    %head = llvm.load %bp : !llvm.ptr -> i64
    layout.store %head, %t, @tcp_conn::@hash_next : i64, !llvm.ptr
    %cold2 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    layout.store %b, %cold2, @tcp_cold::@bucket : i64, !llvm.ptr
    %ti = llvm.ptrtoint %t : !llvm.ptr to i64
    llvm.store %ti, %bp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Removes t from the table if hashed; drops the table's reference.
  func.func private @unhash(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    // The bucket changes only under t's lock (held by the caller,
    // tcp_set_closed) or before t is published.
    %cold3 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %b = layout.load %cold3, @tcp_cold::@bucket : !llvm.ptr -> i64
    %hashed = arith.cmpi sge, %b, %c0 : i64
    scf.if %hashed {
      func.call @tcp_tab_lock2(%b, %b) : (i64, i64) -> ()
      %bp = func.call @bucket(%b) : (i64) -> !llvm.ptr
      %ti = llvm.ptrtoint %t : !llvm.ptr to i64
      %next = layout.load %t, @tcp_conn::@hash_next : !llvm.ptr -> i64
      %slot = scf.while (%p = %bp) : (!llvm.ptr) -> !llvm.ptr {
        %v = llvm.load %p : !llvm.ptr -> i64
        %found = arith.cmpi eq, %v, %ti : i64
        %end = arith.cmpi eq, %v, %c0 : i64
        %stop = arith.ori %found, %end : i1
        %true = arith.constant true
        %more = arith.xori %stop, %true : i1
        scf.condition(%more) %p : !llvm.ptr
      } do {
      ^bb0(%p: !llvm.ptr):
        %v = llvm.load %p : !llvm.ptr -> i64
        %n = llvm.inttoptr %v : i64 to !llvm.ptr
        %np = layout.addr %n, @tcp_conn::@hash_next : !llvm.ptr
        scf.yield %np : !llvm.ptr
      }
      %v = llvm.load %slot : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %v, %ti : i64
      scf.if %hit {
        llvm.store %next, %slot atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
      %cold4 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %m1, %cold4, @tcp_cold::@bucket : i64, !llvm.ptr
      func.call @tcp_tab_unlock2(%b, %b) : (i64, i64) -> ()
    }
    scf.if %hashed {
      func.call @tcp_ref_put(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  // First TCB in bucket b matching; mode 0 = exact 4-tuple (not a
  // listener), 1 = listener on lport accepting laddr.  RCU or table lock.
  func.func @tcp_scan(%b: i64, %mode: i64, %laddr: !llvm.ptr, %lport: i64, %raddr: !llvm.ptr, %rport: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %lst = arith.constant 262144 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bp = func.call @bucket(%b) : (i64) -> !llvm.ptr
    %first = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r:2 = scf.while (%cur = %first, %hit = %c0) : (i64, i64) -> (i64, i64) {
      %nz = arith.cmpi ne, %cur, %c0 : i64
      %nh = arith.cmpi eq, %hit, %c0 : i64
      %more = arith.andi %nz, %nh : i1
      scf.condition(%more) %cur, %hit : i64, i64
    } do {
    ^bb0(%cur: i64, %hit: i64):
      %t = llvm.inttoptr %cur : i64 to !llvm.ptr
      %lp = layout.load %t, @tcp_conn::@lport : !llvm.ptr -> i64
      %isl = func.call @tcp_has(%t, %lst) : (!llvm.ptr, i64) -> i1
      %la = layout.addr %t, @tcp_conn::@laddr : !llvm.ptr
      %samelp = arith.cmpi eq, %lp, %lport : i64
      %exact = arith.cmpi eq, %mode, %c0 : i64
      %m = scf.if %exact -> (i1) {
        %rp = layout.load %t, @tcp_conn::@rport : !llvm.ptr -> i64
        %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
        %samerp = arith.cmpi eq, %rp, %rport : i64
        %true = arith.constant true
        %nl = arith.xori %isl, %true : i1
        %a = arith.andi %samelp, %samerp : i1
        %b2 = arith.andi %a, %nl : i1
        %x = scf.if %b2 -> (i1) {
          %e1 = llvm.call @ipa_eq(%ra, %raddr) : (!llvm.ptr, !llvm.ptr) -> i1
          %e2 = llvm.call @ipa_eq(%la, %laddr) : (!llvm.ptr, !llvm.ptr) -> i1
          %e = arith.andi %e1, %e2 : i1
          scf.yield %e : i1
        } else {
          %false = arith.constant false
          scf.yield %false : i1
        }
        scf.yield %x : i1
      } else {
        %a = arith.andi %samelp, %isl : i1
        %x = scf.if %a -> (i1) {
          %any = llvm.call @ipa_is_unspec(%la) : (!llvm.ptr) -> i1
          %e = llvm.call @ipa_eq(%la, %laddr) : (!llvm.ptr, !llvm.ptr) -> i1
          %o = arith.ori %any, %e : i1
          scf.yield %o : i1
        } else {
          %false = arith.constant false
          scf.yield %false : i1
        }
        scf.yield %x : i1
      }
      %next = layout.load %t, @tcp_conn::@hash_next atomic acquire : !llvm.ptr -> i64
      %nc = arith.select %m, %cur, %next : i64
      %mh = arith.extui %m : i1 to i64
      scf.yield %nc, %mh : i64, i64
    }
    %found = arith.cmpi ne, %r#1, %c0 : i64
    %tp = llvm.inttoptr %r#0 : i64 to !llvm.ptr
    %res = arith.select %found, %tp, %null : !llvm.ptr
    return %res : !llvm.ptr
  }

  // Exact connection, else listener; no reference: the caller is inside
  // an RCU read-side section and checks liveness under the TCB lock
  // (net/tcp_in.mlir).
  func.func @tcp_lookup(%laddr: !llvm.ptr, %lport: i64, %raddr: !llvm.ptr, %rport: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = func.call @hash(%lport, %raddr, %rport) : (i64, !llvm.ptr, i64) -> i64
    %e = func.call @tcp_scan(%b, %c0, %laddr, %lport, %raddr, %rport) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %ef = llvm.icmp "ne" %e, %null : !llvm.ptr
    %t = scf.if %ef -> (!llvm.ptr) {
      scf.yield %e : !llvm.ptr
    } else {
      %z = llvm.mlir.addressof @zero_addr : !llvm.ptr
      %lb = func.call @hash(%lport, %z, %c0) : (i64, !llvm.ptr, i64) -> i64
      %l = func.call @tcp_scan(%lb, %c1, %laddr, %lport, %z, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %l : !llvm.ptr
    }
    return %t : !llvm.ptr
  }

  //===-- connection life cycle -------------------------------------------===//

  // A zeroed TCB with its cold block (null when either allocation fails).
  func.func @tcp_tcb_new() -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %tcache = layout.constant @SLAB_TCP_CONN
    %csize = layout.size @tcp_cold
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %psize = layout.constant @CC_PRIV_BYTES
    %t0 = llvm.call @slab_zalloc(%tcache) : (i64) -> !llvm.ptr
    %cb = llvm.call @alloc_zeroed(%csize) : (i64) -> !llvm.ptr
    %pb = llvm.call @alloc_zeroed(%psize) : (i64) -> !llvm.ptr
    %okt = llvm.icmp "ne" %t0, %null : !llvm.ptr
    %okc = llvm.icmp "ne" %cb, %null : !llvm.ptr
    %okp = llvm.icmp "ne" %pb, %null : !llvm.ptr
    %ok0 = arith.andi %okt, %okc : i1
    %ok = arith.andi %ok0, %okp : i1
    %true = arith.constant true
    %bad = arith.xori %ok, %true : i1
    scf.if %bad {
      llvm.call @free(%t0) : (!llvm.ptr) -> ()
      llvm.call @free(%cb) : (!llvm.ptr) -> ()
      llvm.call @free(%pb) : (!llvm.ptr) -> ()
    }
    %t = llvm.select %ok, %t0, %null : i1, !llvm.ptr
    scf.if %ok {
      layout.store %cb, %t, @tcp_conn::@cold : !llvm.ptr, !llvm.ptr
      // The congestion controller: the system default until tcp_conn_setup
      // / tcpi_connect initialise it (or tcp_setopt picks another), its
      // private state in its own block.
      %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
      layout.store %pb, %cc, @cc::@priv : !llvm.ptr, !llvm.ptr
      %dflt = llvm.call @cc_default() : () -> i64
      layout.store %dflt, %cc, @cc::@id : i64, !llvm.ptr
      layout.store %m1, %cb, @tcp_cold::@bucket : i64, !llvm.ptr
      layout.store %m1, %t, @tcp_conn::@peer_fin_off : i64, !llvm.ptr
      layout.store %m1, %cb, @tcp_cold::@io_timeout : i64, !llvm.ptr
      // RACK.reo_wnd_mult = 1, RACK.dsack_round = None (RFC 8985 §6.2).
      layout.store %c1, %t, @tcp_conn::@reo_wnd_mult : i64, !llvm.ptr
      layout.store %m1, %t, @tcp_conn::@dsack_round : i64, !llvm.ptr
      %w1 = layout.addr %t, @tcp_conn::@rx_wait : !llvm.ptr
      llvm.call @wait_init(%w1) : (!llvm.ptr) -> ()
      %w2 = layout.addr %t, @tcp_conn::@tx_wait : !llvm.ptr
      llvm.call @wait_init(%w2) : (!llvm.ptr) -> ()
      %w3 = layout.addr %cb, @tcp_cold::@state_wait : !llvm.ptr
      llvm.call @wait_init(%w3) : (!llvm.ptr) -> ()
      %node = layout.addr %t, @tcp_conn::@node : !llvm.ptr
      %fp = work.fn_addr @tcp_timer_fire
      llvm.call @wheel_timer_init(%node, %fp, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %rs = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
      llvm.call @rtt_init(%rs) : (!llvm.ptr) -> ()
      func.call @conns_add(%c1) : (i64) -> ()
    }
    return %t : !llvm.ptr
  }

  // Frees a TCB that was never published.
  func.func @tcp_tcb_discard(%t: !llvm.ptr) {
    func.call @tcb_free_rcu(%t) : (!llvm.ptr) -> ()
    return
  }

  // SipHash-2-4 with secret words k, k + 1 of (local address, remote
  // address, local port, remote port[, extra 32-bit words x, y when
  // nx = 2]): 36 or 44 message bytes.
  func.func @tcp_tuple_hash(%la: !llvm.ptr, %ra: !llvm.ptr, %lp: i64, %rp: i64, %k: i64, %nx: i64, %x0: i64, %y0: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c36 = arith.constant 36 : i64
    %c40 = arith.constant 40 : i64
    %buf = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %x = llvm.call @memcpy(%buf, %la, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %b16 = llvm.getelementptr %buf[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %y = llvm.call @memcpy(%b16, %ra, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %b32 = llvm.getelementptr %buf[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%b32, %lp) : (!llvm.ptr, i64) -> ()
    %b34 = llvm.getelementptr %buf[%c34] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%b34, %rp) : (!llvm.ptr, i64) -> ()
    %b36 = llvm.getelementptr %buf[%c36] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%b36, %x0) : (!llvm.ptr, i64) -> ()
    %b40 = llvm.getelementptr %buf[%c40] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%b40, %y0) : (!llvm.ptr, i64) -> ()
    %extra = arith.muli %nx, %c4 : i64
    %len = arith.addi %c36, %extra : i64
    %g = llvm.mlir.addressof @tcp_secret : !llvm.ptr
    %k1i = arith.addi %k, %c1 : i64
    %p0 = llvm.getelementptr %g[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<6 x i64>
    %p1 = llvm.getelementptr %g[0, %k1i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<6 x i64>
    %k0 = llvm.load %p0 : !llvm.ptr -> i64
    %k1 = llvm.load %p1 : !llvm.ptr -> i64
    %h = llvm.call @siphash(%buf, %len, %k0, %k1, %c2, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %h : i64
  }

  // SipHash-2-4 of the connection's addresses and ports with key k.
  func.func private @conn_hash(%t: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %la = layout.addr %t, @tcp_conn::@laddr : !llvm.ptr
    %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
    %lp = layout.load %t, @tcp_conn::@lport : !llvm.ptr -> i64
    %rp = layout.load %t, @tcp_conn::@rport : !llvm.ptr -> i64
    %h = func.call @tcp_tuple_hash(%la, %ra, %lp, %rp, %k, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %h : i64
  }

  // ISN (RFC 6528) and timestamp offset of a TCB whose addresses are set.
  func.func @tcp_init_seq(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %tick = arith.constant 4000 : i64
    %mask = arith.constant 4294967295 : i64
    %f = func.call @conn_hash(%t, %c0) : (!llvm.ptr, i64) -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %m = arith.divui %now, %tick : i64
    %i0 = arith.addi %f, %m : i64
    %iss = arith.andi %i0, %mask : i64
    layout.store %iss, %t, @tcp_conn::@iss : i64, !llvm.ptr
    %o = func.call @conn_hash(%t, %c2) : (!llvm.ptr, i64) -> i64
    %om = arith.andi %o, %mask : i64
    layout.store %om, %t, @tcp_conn::@ts_off : i64, !llvm.ptr
    return
  }

  // MSS we advertise for the remote address.
  func.func private @base_mss(%t: !llvm.ptr) -> i64 {
    %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
    %r = func.call @tcp_mss_for(%ra) : (!llvm.ptr) -> i64
    return %r : i64
  }
  func.func @tcp_mss_for(%ra: !llvm.ptr) -> i64 {
    %c40 = arith.constant 40 : i64
    %c60 = arith.constant 60 : i64
    %min4 = arith.constant 536 : i64
    %min6 = arith.constant 1220 : i64
    %v4 = llvm.call @ipa_is4(%ra) : (!llvm.ptr) -> i1
    %mtu = llvm.call @pmtu_get(%ra) : (!llvm.ptr) -> i64
    %hdr = arith.select %v4, %c40, %c60 : i64
    %lo = arith.select %v4, %min4, %min6 : i64
    %m = arith.subi %mtu, %hdr : i64
    %r = arith.maxsi %m, %lo : i64
    return %r : i64
  }

  // Applies the peer's SYN options and sizes; allocates buffers on the
  // first call.  Returns 0 or -ENOMEM.
  func.func @tcp_conn_setup(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c728 = arith.constant 728 : i64
    %min4 = arith.constant 536 : i64
    %min6 = arith.constant 1220 : i64
    %cap = arith.constant 262144 : i64
    %enomem = arith.constant -12 : i64
    %f_sack = arith.constant 4 : i64
    %f_ts = arith.constant 8 : i64
    %f_ws = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %base = func.call @base_mss(%t) : (!llvm.ptr) -> i64
    layout.store %base, %t, @tcp_conn::@rcv_mss : i64, !llvm.ptr
    %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
    %v4 = llvm.call @ipa_is4(%ra) : (!llvm.ptr) -> i1
    %dflt = arith.select %v4, %min4, %min6 : i64
    %pm = layout.load %seg, @tcp_seg::@mss : !llvm.ptr -> i64
    %hasm = arith.cmpi ne, %pm, %c0 : i64
    %peer = arith.select %hasm, %pm, %dflt : i64
    %mss0 = arith.minui %peer, %base : i64
    %c64m = arith.constant 64 : i64
    %mss = arith.maxui %mss0, %c64m : i64
    layout.store %mss, %t, @tcp_conn::@snd_mss : i64, !llvm.ptr
    %ws = layout.load %seg, @tcp_seg::@wshift : !llvm.ptr -> i64
    %hasws = arith.cmpi sge, %ws, %c0 : i64
    scf.if %hasws {
      func.call @tcp_fset(%t, %f_ws) : (!llvm.ptr, i64) -> ()
      layout.store %ws, %t, @tcp_conn::@snd_shift : i64, !llvm.ptr
      %rsh = layout.constant @TCP_RCV_SHIFT
      layout.store %rsh, %t, @tcp_conn::@rcv_shift : i64, !llvm.ptr
    } else {
      func.call @tcp_fclr(%t, %f_ws) : (!llvm.ptr, i64) -> ()
      layout.store %c0, %t, @tcp_conn::@snd_shift : i64, !llvm.ptr
      layout.store %c0, %t, @tcp_conn::@rcv_shift : i64, !llvm.ptr
    }
    %sp = layout.load %seg, @tcp_seg::@sack_ok : !llvm.ptr -> i64
    %hassp = arith.cmpi ne, %sp, %c0 : i64
    scf.if %hassp {
      func.call @tcp_fset(%t, %f_sack) : (!llvm.ptr, i64) -> ()
    } else {
      func.call @tcp_fclr(%t, %f_sack) : (!llvm.ptr, i64) -> ()
    }
    %ts = layout.load %seg, @tcp_seg::@ts_ok : !llvm.ptr -> i64
    %hasts = arith.cmpi ne, %ts, %c0 : i64
    scf.if %hasts {
      func.call @tcp_fset(%t, %f_ts) : (!llvm.ptr, i64) -> ()
      %tv = layout.load %seg, @tcp_seg::@tsval : !llvm.ptr -> i64
      layout.store %tv, %t, @tcp_conn::@ts_recent : i64, !llvm.ptr
      layout.store %now, %t, @tcp_conn::@ts_recent_time : i64, !llvm.ptr
    } else {
      func.call @tcp_fclr(%t, %f_ts) : (!llvm.ptr, i64) -> ()
    }
    // ECN negotiation (RFC 3168 §6.1.1): an ECN-setup SYN carries ECE and
    // CWR, the ECN-setup SYN-ACK ECE alone; our SYN offered ECN unless it
    // had to be retransmitted (§6.1.1.1).
    %f_ecn = arith.constant 4194304 : i64
    %f_synretx = arith.constant 1048576 : i64
    %c64e = arith.constant 64 : i64
    %c192 = arith.constant 192 : i64
    %stc = layout.load %t, @tcp_conn::@state : !llvm.ptr -> i64
    %c2e = arith.constant 2 : i64
    %activec = arith.cmpi eq, %stc, %c2e : i64
    %sfl = layout.load %seg, @tcp_seg::@flags : !llvm.ptr -> i64
    %ecnb = arith.andi %sfl, %c192 : i64
    %synack_ecn = arith.cmpi eq, %ecnb, %c64e : i64
    %syn_ecn = arith.cmpi eq, %ecnb, %c192 : i64
    %retxs = func.call @tcp_has(%t, %f_synretx) : (!llvm.ptr, i64) -> i1
    %true_e = arith.constant true
    %fresh_syn = arith.xori %retxs, %true_e : i1
    %act_ok = arith.andi %synack_ecn, %fresh_syn : i1
    %ecn_ok = arith.select %activec, %act_ok, %syn_ecn : i1
    scf.if %ecn_ok {
      func.call @tcp_fset(%t, %f_ecn) : (!llvm.ptr, i64) -> ()
    } else {
      func.call @tcp_fclr(%t, %f_ecn) : (!llvm.ptr, i64) -> ()
    }
    %eff = llvm.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
    // The controller restarts with the negotiated segment size (its id was
    // chosen when the TCB was made, or by tcp_setopt since).
    %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
    %ccid = llvm.call @cc_id(%cc) : (!llvm.ptr) -> i64
    %ccpriv = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %cct = layout.constant @CC_TCP
    %ccs = layout.constant @CC_SACK
    %sackon = func.call @tcp_has(%t, %f_sack) : (!llvm.ptr, i64) -> i1
    %ccs1 = arith.select %sackon, %ccs, %c0 : i64
    %ccfl = arith.ori %cct, %ccs1 : i64
    llvm.call @cc_init(%cc, %ccpriv, %ccid, %eff, %ccfl, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    %rb0 = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %fresh = llvm.icmp "eq" %rb0, %null : !llvm.ptr
    %r = scf.if %fresh -> (i64) {
      %x = func.call @alloc_buffers(%t) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func private @alloc_buffers(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %cap = layout.constant @TCP_RCVBUF_INIT
    %rbsz = layout.size @tcp_rbuf
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rb = llvm.call @alloc_zeroed(%rbsz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %rb, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %e = llvm.call @rbuf_init(%rb, %cap) : (!llvm.ptr, i64) -> i64
      %eok = arith.cmpi eq, %e, %c0 : i64
      %x = scf.if %eok -> (i64) {
        layout.store %rb, %t, @tcp_conn::@rbuf : !llvm.ptr, !llvm.ptr
        // Dynamic right-sizing starts from ten segments per RTT (Linux
        // tcp_init_buffer_space: rcvq_space = 10 * advmss).
        %mss = layout.load %t, @tcp_conn::@rcv_mss : !llvm.ptr -> i64
        %sp0 = arith.muli %mss, %c10 : i64
        %cold8 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %sp0, %cold8, @tcp_cold::@rcvq_space : i64, !llvm.ptr
        %now = llvm.call @monotonic_ns() : () -> i64
        layout.store %now, %t, @tcp_conn::@rcvq_time : i64, !llvm.ptr
        %s = llvm.call @tcpo_init_send(%t, %cap) : (!llvm.ptr, i64) -> i64
        scf.yield %s : i64
      } else {
        llvm.call @free(%rb) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  // Leaves the listener's SYN queue (child in SYN-RECEIVED).
  func.func private @leave_synq(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cold9 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %m = layout.load %cold9, @tcp_cold::@in_synq : !llvm.ptr -> i64
    %member = arith.cmpi ne, %m, %c0 : i64
    scf.if %member {
      %cold10 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %c0, %cold10, @tcp_cold::@in_synq : i64, !llvm.ptr
      %cold11 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %l = layout.load %cold11, @tcp_cold::@listener : !llvm.ptr -> !llvm.ptr
      %cold12 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %qp = layout.addr %cold12, @tcp_cold::@synq : !llvm.ptr
      %o = llvm.atomicrmw sub %qp, %c1 acq_rel : !llvm.ptr, i64
      func.call @tcp_ref_put(%l) : (!llvm.ptr) -> ()
    }
    return
  }

  // Enters CLOSED (lock held): records err, stops timers, unhashes.  A
  // passive child that dies in SYN-RECEIVED releases its accept-queue
  // (owner) reference.
  func.func @tcp_set_closed(%t: !llvm.ptr, %err: i64) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %prev = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
    %open = arith.cmpi ne, %prev, %c0 : i64
    scf.if %open {
      %cold13 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %e0 = layout.load %cold13, @tcp_cold::@error : !llvm.ptr -> i64
      %noerr = arith.cmpi eq, %e0, %c0 : i64
      scf.if %noerr {
        %cold14 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %err, %cold14, @tcp_cold::@error : i64, !llvm.ptr
      }
      func.call @tcp_set_state(%t, %c0) : (!llvm.ptr, i64) -> ()
      %ndl = layout.constant @TCP_DEADLINES
    %due = layout.addr %t, @tcp_conn::@rto_due : !llvm.ptr
      scf.for %i = %c0 to %ndl step %c1 : i64 {
        %dp = llvm.getelementptr %due[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %c0, %dp : i64, !llvm.ptr
      }
      func.call @unhash(%t) : (!llvm.ptr) -> ()
      %cold15 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %m = layout.load %cold15, @tcp_cold::@in_synq : !llvm.ptr -> i64
      %insynq = arith.cmpi ne, %m, %c0 : i64
      scf.if %insynq {
        func.call @leave_synq(%t) : (!llvm.ptr) -> ()
        func.call @tcp_ref_put(%t) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  func.func @tcp_enter_timewait(%t: !llvm.ptr, %now: i64) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %msl2 = arith.constant 60000000000 : i64
    func.call @tcp_set_state(%t, %c10) : (!llvm.ptr, i64) -> ()
    %ndl = layout.constant @TCP_DEADLINES
    %due = layout.addr %t, @tcp_conn::@rto_due : !llvm.ptr
    scf.for %i = %c0 to %ndl step %c1 : i64 {
      %dp = llvm.getelementptr %due[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %dp : i64, !llvm.ptr
    }
    %d = arith.addi %now, %msl2 : i64
    layout.store %d, %t, @tcp_conn::@tw_due : i64, !llvm.ptr
    return
  }

  // Accept sub-queue i of listener l.
  func.func private @acceptq(%l: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %cold = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %base = layout.load %cold, @tcp_cold::@acceptq : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @tcp_acceptq
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // The sub-queue of the running CPU (Affinity-Accept: children are
  // queued where their handshake completed, the receive CPU of the flow,
  // and an acceptor looks at its own CPU's sub-queue first).
  func.func private @acceptq_home(%l: !llvm.ptr) -> i64 {
    %cold = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %nq = layout.load %cold, @tcp_cold::@accept_nq : !llvm.ptr -> i64
    %cp = work.percpu_ref @percpu::@cpu_id
    %cpu = llvm.load %cp : !llvm.ptr -> i64
    %i = arith.remui %cpu, %nq : i64
    return %i : i64
  }

  // A child reached ESTABLISHED: move it to the listener's accept queue
  // (the queue takes over the owner reference).  False when the listener
  // is closed: the child is reset and its owner reference dropped.
  func.func @tcp_join_accept(%t: !llvm.ptr) -> i1 attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cold16 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %l = layout.load %cold16, @tcp_cold::@listener : !llvm.ptr -> !llvm.ptr
    func.call @tcp_ref_get(%l) : (!llvm.ptr) -> ()
    func.call @leave_synq(%t) : (!llvm.ptr) -> ()
    %qi = func.call @acceptq_home(%l) : (!llvm.ptr) -> i64
    %q = func.call @acceptq(%l, %qi) : (!llvm.ptr, i64) -> !llvm.ptr
    %alk = layout.addr %q, @tcp_acceptq::@lock : !llvm.ptr
    llvm.call @spin_lock(%alk) : (!llvm.ptr) -> ()
    // listener_close sets accept_closed before it drains the sub-queues
    // under their locks: a child queued here is drained or refused.
    %cold18 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %closed = layout.load %cold18, @tcp_cold::@accept_closed atomic acquire : !llvm.ptr -> i64
    %open = arith.cmpi eq, %closed, %c0 : i64
    scf.if %open {
      %cold19 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %null, %cold19, @tcp_cold::@accept_next : !llvm.ptr, !llvm.ptr
      %tail = layout.load %q, @tcp_acceptq::@tail : !llvm.ptr -> !llvm.ptr
      %empty = llvm.icmp "eq" %tail, %null : !llvm.ptr
      scf.if %empty {
        layout.store %t, %q, @tcp_acceptq::@head atomic release : !llvm.ptr, !llvm.ptr
      } else {
        %cold22 = layout.load %tail, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %t, %cold22, @tcp_cold::@accept_next : !llvm.ptr, !llvm.ptr
      }
      layout.store %t, %q, @tcp_acceptq::@tail : !llvm.ptr, !llvm.ptr
      %cp = layout.addr %cold18, @tcp_cold::@accept_count : !llvm.ptr
      %o = llvm.atomicrmw add %cp, %c1 acq_rel : !llvm.ptr, i64
    }
    llvm.call @spin_unlock(%alk) : (!llvm.ptr) -> ()
    scf.if %open {
      // The sub-queue's own acceptor (tcp_accept with q >= 0), and any task
      // accepting on the whole listener (tcp_accept).
      %qw = layout.addr %q, @tcp_acceptq::@wait : !llvm.ptr
      work.wake %qw, %c0
      %cold26 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %w = layout.addr %cold26, @tcp_cold::@state_wait : !llvm.ptr
      work.wake %w, %c0
    }
    func.call @tcp_ref_put(%l) : (!llvm.ptr) -> ()
    %true = arith.constant true
    %shut = arith.xori %open, %true : i1
    scf.if %shut {
      llvm.call @tcpo_send_rst(%t) : (!llvm.ptr) -> ()
      %econnaborted = arith.constant -103 : i64
      func.call @tcp_set_closed(%t, %econnaborted) : (!llvm.ptr, i64) -> ()
      func.call @tcp_ref_put(%t) : (!llvm.ptr) -> ()
    }
    return %open : i1
  }

  //===-- operations for net/socket.mlir ---------------------------------===//

  func.func @tcpi_state(%t: !llvm.ptr) -> i64 {
    %v = layout.load %t, @tcp_conn::@state atomic acquire : !llvm.ptr -> i64
    return %v : i64
  }

  // Pending error of a connection (0 none; kept after reporting).
  func.func @tcpi_error(%t: !llvm.ptr) -> i64 {
    func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
    %cold27 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %e = layout.load %cold27, @tcp_cold::@error : !llvm.ptr -> i64
    llvm.call @spin_unlock(%t) : (!llvm.ptr) -> ()
    return %e : i64
  }

  // rx_wait and tx_wait are consecutive in the hot part; the state wait
  // is cold.
  func.func @tcpi_wait(%t: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %base = layout.offset @tcp_conn::@rx_wait
    %wsz = layout.size @tcp_wait
    %o0 = arith.muli %k, %wsz : i64
    %o = arith.addi %o0, %base : i64
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cb = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %sw = layout.addr %cb, @tcp_cold::@state_wait : !llvm.ptr
    %isst = arith.cmpi eq, %k, %c2 : i64
    %r = llvm.select %isst, %sw, %p : i1, !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @tcpi_iotimeout(%t: !llvm.ptr) -> i64 {
    %cold28 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v = layout.load %cold28, @tcp_cold::@io_timeout : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @tcp_listen(%a: !llvm.ptr, %port: i64, %backlog: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c65535 = arith.constant 65535 : i64
    %c128 = arith.constant 128 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %eaddrinuse = arith.constant -98 : i64
    %f_lst = arith.constant 262144 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @tcp_init() : () -> ()
    %z = arith.cmpi eq, %port, %c0 : i64
    %big = arith.cmpi ugt, %port, %c65535 : i64
    %bad = arith.ori %z, %big : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %t = func.call @tcp_tcb_new() : () -> !llvm.ptr
      %ok0 = llvm.icmp "ne" %t, %null : !llvm.ptr
      // One accept sub-queue per CPU online now (at most MAX_CPUS; later
      // CPUs share sub-queue cpu mod n).
      %ncp = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %ncpu = llvm.load %ncp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %maxc = layout.constant @MAX_CPUS
      %nq1 = arith.maxsi %ncpu, %c1 : i64
      %nq = arith.minsi %nq1, %maxc : i64
      %aq = scf.if %ok0 -> (!llvm.ptr) {
        %qsz = layout.size @tcp_acceptq
        %qb = arith.muli %nq, %qsz : i64
        %m = llvm.call @alloc_zeroed(%qb) : (i64) -> !llvm.ptr
        scf.yield %m : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %ok = llvm.icmp "ne" %aq, %null : !llvm.ptr
      %true0 = arith.constant true
      %noq = arith.xori %ok, %true0 : i1
      %drop = arith.andi %ok0, %noq : i1
      scf.if %drop {
        func.call @tcp_tcb_discard(%t) : (!llvm.ptr) -> ()
      }
      %x = scf.if %ok -> (i64) {
        %coldq = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %aq, %coldq, @tcp_cold::@acceptq : !llvm.ptr, !llvm.ptr
        layout.store %nq, %coldq, @tcp_cold::@accept_nq : i64, !llvm.ptr
        %la = layout.addr %t, @tcp_conn::@laddr : !llvm.ptr
        %hasa = llvm.icmp "ne" %a, %null : !llvm.ptr
        scf.if %hasa {
          llvm.call @ipa_copy(%la, %a) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        layout.store %port, %t, @tcp_conn::@lport : i64, !llvm.ptr
        %b0 = arith.maxsi %backlog, %c1 : i64
        %b1 = arith.minsi %b0, %c128 : i64
        %cold29 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %b1, %cold29, @tcp_cold::@backlog : i64, !llvm.ptr
        func.call @tcp_fset(%t, %f_lst) : (!llvm.ptr, i64) -> ()
        layout.store %c1, %t, @tcp_conn::@state : i64, !llvm.ptr
        layout.store %c2, %t, @tcp_conn::@refs : i64, !llvm.ptr
        %zz = llvm.mlir.addressof @zero_addr : !llvm.ptr
        %b = func.call @hash(%port, %zz, %c0) : (i64, !llvm.ptr, i64) -> i64
        func.call @tcp_tab_lock2(%b, %b) : (i64, i64) -> ()
        // A listener on the port conflicts when either side binds "any"
        // or both bind the same address.
        %any = llvm.call @ipa_is_unspec(%la) : (!llvm.ptr) -> i1
        %o = func.call @tcp_scan(%b, %c1, %la, %port, %zz, %c0) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
        %clash0 = llvm.icmp "ne" %o, %null : !llvm.ptr
        %clash1 = scf.if %any -> (i1) {
          %cnt = func.call @listeners_on(%b, %port) : (i64, i64) -> i64
          %some = arith.cmpi sgt, %cnt, %c0 : i64
          scf.yield %some : i1
        } else {
          scf.yield %clash0 : i1
        }
        %true = arith.constant true
        %free = arith.xori %clash1, %true : i1
        scf.if %free {
          func.call @tcp_link(%t) : (!llvm.ptr) -> ()
        }
        func.call @tcp_tab_unlock2(%b, %b) : (i64, i64) -> ()
        %y = scf.if %free -> (i64) {
          %ti = llvm.ptrtoint %t : !llvm.ptr to i64
          scf.yield %ti : i64
        } else {
          func.call @tcp_tcb_discard(%t) : (!llvm.ptr) -> ()
          scf.yield %eaddrinuse : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Listeners on `port` in bucket b (table lock held).
  func.func private @listeners_on(%b: i64, %port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f_lst = arith.constant 262144 : i64
    %bp = func.call @bucket(%b) : (i64) -> !llvm.ptr
    %first = llvm.load %bp : !llvm.ptr -> i64
    %r:2 = scf.while (%cur = %first, %n = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ne, %cur, %c0 : i64
      scf.condition(%more) %cur, %n : i64, i64
    } do {
    ^bb0(%cur: i64, %n: i64):
      %t = llvm.inttoptr %cur : i64 to !llvm.ptr
      %lp = layout.load %t, @tcp_conn::@lport : !llvm.ptr -> i64
      %isl = func.call @tcp_has(%t, %f_lst) : (!llvm.ptr, i64) -> i1
      %same = arith.cmpi eq, %lp, %port : i64
      %m = arith.andi %same, %isl : i1
      %mi = arith.extui %m : i1 to i64
      %n1 = arith.addi %n, %mi : i64
      %next = layout.load %t, @tcp_conn::@hash_next : !llvm.ptr -> i64
      scf.yield %next, %n1 : i64, i64
    }
    return %r#1 : i64
  }

  func.func @tcpi_connect(%a: !llvm.ptr, %port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c56 = arith.constant 56 : i64
    %c65535 = arith.constant 65535 : i64
    %c16384 = arith.constant 16384 : i64
    %c49152 = arith.constant 49152 : i64
    %tries = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %eaddrnotavail = arith.constant -99 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @tcp_init() : () -> ()
    %z = arith.cmpi eq, %port, %c0 : i64
    %big = arith.cmpi ugt, %port, %c65535 : i64
    %bad = arith.ori %z, %big : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %t = func.call @tcp_tcb_new() : () -> !llvm.ptr
      %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
      %x = scf.if %ok -> (i64) {
        %la = layout.addr %t, @tcp_conn::@laddr : !llvm.ptr
        %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
        llvm.call @ipa_copy(%ra, %a) : (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %port, %t, @tcp_conn::@rport : i64, !llvm.ptr
        %se = llvm.call @net_src_for(%a, %la) : (!llvm.ptr, !llvm.ptr) -> i64
        %srcok = arith.cmpi eq, %se, %c0 : i64
        %y = scf.if %srcok -> (i64) {
          layout.store %c2, %t, @tcp_conn::@state : i64, !llvm.ptr
          %base = func.call @base_mss(%t) : (!llvm.ptr) -> i64
          layout.store %base, %t, @tcp_conn::@rcv_mss : i64, !llvm.ptr
          layout.store %base, %t, @tcp_conn::@snd_mss : i64, !llvm.ptr
          %rsh = layout.constant @TCP_RCV_SHIFT
          layout.store %rsh, %t, @tcp_conn::@rcv_shift : i64, !llvm.ptr
          %be = func.call @alloc_buffers(%t) : (!llvm.ptr) -> i64
          %bok = arith.cmpi eq, %be, %c0 : i64
          %w = scf.if %bok -> (i64) {
            // Ephemeral port (RFC 6056 §3.3.1) unique for the 4-tuple:
            // each candidate is checked and claimed under the locks of its
            // connection bucket and its listener bucket only.
            %pick = scf.for %i = %c0 to %tries step %c1 iter_args(%f = %m1) -> (i64) : i64 {
              %none = arith.cmpi slt, %f, %c0 : i64
              %n = scf.if %none -> (i64) {
                %rv = llvm.call @rng_u64() : () -> i64
                %o = arith.remui %rv, %c16384 : i64
                %cand = arith.addi %c49152, %o : i64
                %b = func.call @hash(%cand, %ra, %port) : (i64, !llvm.ptr, i64) -> i64
                %zz = llvm.mlir.addressof @zero_addr : !llvm.ptr
                %lb = func.call @hash(%cand, %zz, %c0) : (i64, !llvm.ptr, i64) -> i64
                func.call @tcp_tab_lock2(%b, %lb) : (i64, i64) -> ()
                %e = func.call @tcp_scan(%b, %c0, %la, %cand, %ra, %port) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
                %ls = func.call @listeners_on(%lb, %cand) : (i64, i64) -> i64
                %free1 = llvm.icmp "eq" %e, %null : !llvm.ptr
                %free2 = arith.cmpi eq, %ls, %c0 : i64
                %free = arith.andi %free1, %free2 : i1
                scf.if %free {
                  layout.store %cand, %t, @tcp_conn::@lport : i64, !llvm.ptr
                  layout.store %c2, %t, @tcp_conn::@refs : i64, !llvm.ptr
                  func.call @tcp_link(%t) : (!llvm.ptr) -> ()
                }
                func.call @tcp_tab_unlock2(%b, %lb) : (i64, i64) -> ()
                %v = arith.select %free, %cand, %m1 : i64
                scf.yield %v : i64
              } else {
                scf.yield %f : i64
              }
              scf.yield %n : i64
            }
            %got = arith.cmpi sge, %pick, %c0 : i64
            %v = scf.if %got -> (i64) {
              func.call @tcp_count(%c5) : (i64) -> ()
              func.call @tcp_init_seq(%t) : (!llvm.ptr) -> ()
              func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
              %now = llvm.call @monotonic_ns() : () -> i64
              %cold30 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
              layout.store %now, %cold30, @tcp_cold::@syn_time : i64, !llvm.ptr
              llvm.call @tcpo_send_syn(%t) : (!llvm.ptr) -> ()
              func.call @tcp_timer_update(%t) : (!llvm.ptr) -> ()
              func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
              %ti = llvm.ptrtoint %t : !llvm.ptr to i64
              scf.yield %ti : i64
            } else {
              func.call @tcp_tcb_discard(%t) : (!llvm.ptr) -> ()
              scf.yield %eaddrnotavail : i64
            }
            scf.yield %v : i64
          } else {
            func.call @tcp_tcb_discard(%t) : (!llvm.ptr) -> ()
            scf.yield %be : i64
          }
          scf.yield %w : i64
        } else {
          func.call @tcp_tcb_discard(%t) : (!llvm.ptr) -> ()
          scf.yield %se : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Accept sub-queues of listener l, and the wait object of sub-queue i.
  func.func @tcp_accept_queues(%l: !llvm.ptr) -> i64 {
    %cold = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %nq = layout.load %cold, @tcp_cold::@accept_nq : !llvm.ptr -> i64
    return %nq : i64
  }
  func.func @tcpi_accept_wait(%l: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = func.call @acceptq(%l, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = layout.addr %q, @tcp_acceptq::@wait : !llvm.ptr
    return %w : !llvm.ptr
  }

  // Next established child of listener l: child (as i64), 0 none, or
  // -EINVAL when l is not listening.  Sub-queue home first (-1: the
  // running CPU's), then the others in turn (an empty one costs one load,
  // no lock).
  func.func @tcpi_accept_pop(%l: !llvm.ptr, %home0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cold = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %closed = layout.load %cold, @tcp_cold::@accept_closed atomic acquire : !llvm.ptr -> i64
    %isc = arith.cmpi ne, %closed, %c0 : i64
    %r = scf.if %isc -> (i64) {
      scf.yield %einval : i64
    } else {
      %nq = layout.load %cold, @tcp_cold::@accept_nq : !llvm.ptr -> i64
      %mine = func.call @acceptq_home(%l) : (!llvm.ptr) -> i64
      %cz = arith.constant 0 : i64
      %given = arith.cmpi sge, %home0, %cz : i64
      %home = arith.select %given, %home0, %mine : i64
      %got = scf.for %k = %c0 to %nq step %c1 iter_args(%f = %c0) -> (i64) : i64 {
        %none = arith.cmpi eq, %f, %c0 : i64
        %n = scf.if %none -> (i64) {
          %i0 = arith.addi %home, %k : i64
          %i = arith.remui %i0, %nq : i64
          %q = func.call @acceptq(%l, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %peek = layout.load %q, @tcp_acceptq::@head atomic monotonic : !llvm.ptr -> !llvm.ptr
          %some = llvm.icmp "ne" %peek, %null : !llvm.ptr
          %x = scf.if %some -> (i64) {
            %alk = layout.addr %q, @tcp_acceptq::@lock : !llvm.ptr
            llvm.call @spin_lock(%alk) : (!llvm.ptr) -> ()
            %h = layout.load %q, @tcp_acceptq::@head : !llvm.ptr -> !llvm.ptr
            %hs = llvm.icmp "ne" %h, %null : !llvm.ptr
            %y = scf.if %hs -> (i64) {
              %cold34 = layout.load %h, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
              %next = layout.load %cold34, @tcp_cold::@accept_next : !llvm.ptr -> !llvm.ptr
              layout.store %next, %q, @tcp_acceptq::@head atomic monotonic : !llvm.ptr, !llvm.ptr
              %empty = llvm.icmp "eq" %next, %null : !llvm.ptr
              scf.if %empty {
                layout.store %null, %q, @tcp_acceptq::@tail : !llvm.ptr, !llvm.ptr
              }
              %cp = layout.addr %cold, @tcp_cold::@accept_count : !llvm.ptr
              %o = llvm.atomicrmw add %cp, %m1 acq_rel : !llvm.ptr, i64
              %hi = llvm.ptrtoint %h : !llvm.ptr to i64
              scf.yield %hi : i64
            } else {
              scf.yield %c0 : i64
            }
            llvm.call @spin_unlock(%alk) : (!llvm.ptr) -> ()
            scf.yield %y : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %x : i64
        } else {
          scf.yield %f : i64
        }
        scf.yield %n : i64
      }
      scf.yield %got : i64
    }
    return %r : i64
  }

  // The readable span (lock held): at most cap bytes from the receive
  // ring into sg[2] (rbuf_view), stopping before the urgent mark (BSD
  // semantics); at the mark an out-of-band byte (no OOBINLINE) is skipped,
  // an inline one is read like data.  Returns n > 0, 0 at the end of the
  // stream, -EAGAIN or the pending error.
  func.func private @read_span(%t: !llvm.ptr, %sg: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %f_finrcvd = arith.constant 32 : i64
    %f_rdshut = arith.constant 1024 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %hasrb = llvm.icmp "ne" %rb, %null : !llvm.ptr
    %rdshut = func.call @tcp_has(%t, %f_rdshut) : (!llvm.ptr, i64) -> i1
    %r = scf.if %rdshut -> (i64) {
      scf.yield %c0 : i64
    } else {
      %n = scf.if %hasrb -> (i64) {
        %c2u = arith.constant 2 : i64
        %f_inline = arith.constant 16384 : i64
        %true = arith.constant true
        %ust = layout.load %t, @tcp_conn::@urg_state : !llvm.ptr -> i64
        %uoff = layout.load %t, @tcp_conn::@urg_off : !llvm.ptr -> i64
        %head0 = llvm.call @rbuf_head(%rb) : (!llvm.ptr) -> i64
        %inline = func.call @tcp_has(%t, %f_inline) : (!llvm.ptr, i64) -> i1
        %oob = arith.xori %inline, %true : i1
        %held = arith.cmpi sge, %ust, %c2u : i64
        %atmark = arith.cmpi eq, %head0, %uoff : i64
        %sk0 = arith.andi %held, %atmark : i1
        %skip = arith.andi %sk0, %oob : i1
        scf.if %skip {
          %k = llvm.call @rbuf_skip(%rb, %c1) : (!llvm.ptr, i64) -> i64
        }
        %head = llvm.call @rbuf_head(%rb) : (!llvm.ptr) -> i64
        %marked = arith.cmpi ne, %ust, %c0 : i64
        %before = arith.cmpi sgt, %uoff, %head : i64
        %ahead = arith.andi %marked, %before : i1
        %dist = arith.subi %uoff, %head : i64
        %lim = arith.minsi %cap, %dist : i64
        %want = arith.select %ahead, %lim, %cap : i64
        %x = llvm.call @rbuf_view(%rb, %want, %sg) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %got = arith.cmpi sgt, %n, %c0 : i64
      %x = scf.if %got -> (i64) {
        scf.yield %n : i64
      } else {
        %cold39 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %err = layout.load %cold39, @tcp_cold::@error : !llvm.ptr -> i64
        %haserr = arith.cmpi ne, %err, %c0 : i64
        %fin = func.call @tcp_has(%t, %f_finrcvd) : (!llvm.ptr, i64) -> i1
        %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
        %closed = arith.cmpi eq, %st, %c0 : i64
        %c2 = arith.constant 2 : i64
        %c3 = arith.constant 3 : i64
        %opening0 = arith.cmpi eq, %st, %c2 : i64
        %opening1 = arith.cmpi eq, %st, %c3 : i64
        %opening = arith.ori %opening0, %opening1 : i1
        %eof = arith.select %closed, %c0, %eagain : i64
        %v0 = arith.select %fin, %c0, %eof : i64
        %v1 = arith.select %opening, %eagain, %v0 : i64
        %v2 = arith.select %haserr, %err, %v1 : i64
        scf.yield %v2 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Releases n read bytes of the receive ring (lock held): the ring head
  // advances, dynamic right-sizing sees the progress and, once the peer's
  // view of the window has fallen below half the buffer and reading lets
  // the right edge move by at least 2 MSS, a window update goes out (RFC
  // 9293 §3.8.6.2.2).
  func.func private @read_release(%t: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %hasrb = llvm.icmp "ne" %rb, %null : !llvm.ptr
    %pos = arith.cmpi sgt, %n, %c0 : i64
    %go = arith.andi %hasrb, %pos : i1
    scf.if %go {
      %k = llvm.call @rbuf_skip(%rb, %n) : (!llvm.ptr, i64) -> i64
      %rnow = llvm.call @monotonic_ns() : () -> i64
      func.call @tcp_rcv_space_adjust(%t, %rb, %rnow) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %nx = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
      %w = llvm.call @rbuf_window(%rb) : (!llvm.ptr) -> i64
      %av = llvm.call @rbuf_avail(%rb) : (!llvm.ptr) -> i64
      %bufcap = arith.addi %w, %av : i64
      %edge = arith.addi %nx, %w : i64
      %adv = layout.load %t, @tcp_conn::@adv_edge : !llvm.ptr -> i64
      %mss = layout.load %t, @tcp_conn::@rcv_mss : !llvm.ptr -> i64
      %grow = arith.subi %edge, %adv : i64
      %two = arith.shli %mss, %c1 : i64
      %big = arith.cmpi sge, %grow, %two : i64
      %open = arith.subi %adv, %nx : i64
      %half = arith.shrui %bufcap, %c1 : i64
      %small = arith.cmpi slt, %open, %half : i64
      %wantwu = arith.andi %big, %small : i1
      %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
      %c4 = arith.constant 4 : i64
      %c6 = arith.constant 6 : i64
      %s1 = arith.cmpi sge, %st, %c4 : i64
      %s2 = arith.cmpi sle, %st, %c6 : i64
      %recv = arith.andi %s1, %s2 : i1
      %wu = arith.andi %wantwu, %recv : i1
      scf.if %wu {
        llvm.call @tcpo_send_ack(%t) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  func.func @tcpi_read(%t: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sgb = layout.size @sg
    %two = arith.constant 2 : i64
    %sgn = arith.muli %sgb, %two : i64
    %sg = llvm.alloca %sgn x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
    %n = func.call @read_span(%t, %sg, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %got = arith.cmpi sgt, %n, %c0 : i64
    scf.if %got {
      // The span's two pieces (the second one non-empty at the wrap).
      %e1 = llvm.getelementptr %sg[%sgb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a0 = layout.load %sg, @sg::@addr : !llvm.ptr -> i64
      %l0 = layout.load %sg, @sg::@len : !llvm.ptr -> i64
      %a1 = layout.load %e1, @sg::@addr : !llvm.ptr -> i64
      %l1 = layout.load %e1, @sg::@len : !llvm.ptr -> i64
      %p0 = llvm.inttoptr %a0 : i64 to !llvm.ptr
      %p1 = llvm.inttoptr %a1 : i64 to !llvm.ptr
      %x0 = llvm.call @memcpy(%buf, %p0, %l0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %d1 = llvm.getelementptr %buf[%l0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x1 = llvm.call @memcpy(%d1, %p1, %l1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @read_release(%t, %n) : (!llvm.ptr, i64) -> ()
    }
    func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
    return %n : i64
  }

  // Zero-copy read: the readable bytes stay in the receive ring and sg[2]
  // receives their one or two pieces (the second at the ring's wrap).  The
  // pieces stay valid and unchanged until the next tcp_recv_consume or
  // tcpi_read on t: arriving segments only write ring bytes beyond them,
  // and the ring moves (rbuf_grow) only on the reader's release path.
  func.func @tcpi_read_view(%t: !llvm.ptr, %sg: !llvm.ptr) -> i64 {
    %max = arith.constant 9223372036854775807 : i64
    func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
    %n = func.call @read_span(%t, %sg, %max) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @spin_unlock(%t) : (!llvm.ptr) -> ()
    return %n : i64
  }

  // Releases the first n bytes of the last view (n <= its length).
  func.func @tcp_recv_consume(%t: !llvm.ptr, %n: i64) {
    func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
    func.call @read_release(%t, %n) : (!llvm.ptr, i64) -> ()
    func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
    return
  }

  // urg != 0: when all of buf is queued, the urgent pointer SND.UP moves
  // to the end of the queued data (RFC 9293 §3.10.2 SEND with the urgent
  // flag; BSD send(MSG_OOB) makes the last byte urgent); len = 0 marks the
  // end of the data already queued, provided some of it is unacknowledged.
  func.func @tcpi_write(%t: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %urg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %eagain = arith.constant -11 : i64
    %epipe = arith.constant -32 : i64
    %f_finq = arith.constant 64 : i64
    func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
    %cold40 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %err = layout.load %cold40, @tcp_cold::@error : !llvm.ptr -> i64
    %haserr = arith.cmpi ne, %err, %c0 : i64
    %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
    %est = arith.cmpi eq, %st, %c4 : i64
    %cw = arith.cmpi eq, %st, %c7 : i64
    %can0 = arith.ori %est, %cw : i1
    %finq = func.call @tcp_has(%t, %f_finq) : (!llvm.ptr, i64) -> i1
    %true = arith.constant true
    %nfq = arith.xori %finq, %true : i1
    %can = arith.andi %can0, %nfq : i1
    %op0 = arith.cmpi eq, %st, %c2 : i64
    %op1 = arith.cmpi eq, %st, %c3 : i64
    %opening = arith.ori %op0, %op1 : i1
    %r = scf.if %haserr -> (i64) {
      scf.yield %err : i64
    } else {
      %x = scf.if %can -> (i64) {
        %n = llvm.call @tcpo_write(%t, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %all = arith.cmpi eq, %n, %len : i64
        %want = arith.cmpi ne, %urg, %c0 : i64
        %wr = layout.load %t, @tcp_conn::@wr : !llvm.ptr -> i64
        %una = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
        %unacked = arith.cmpi sgt, %wr, %una : i64
        %m0 = arith.andi %want, %all : i1
        %mark = arith.andi %m0, %unacked : i1
        scf.if %mark {
          layout.store %wr, %t, @tcp_conn::@snd_up : i64, !llvm.ptr
        }
        %some0 = arith.cmpi sgt, %n, %c0 : i64
        %some = arith.ori %some0, %mark : i1
        scf.if %some {
          %now = llvm.call @monotonic_ns() : () -> i64
          llvm.call @tcpo_output(%t, %now) : (!llvm.ptr, i64) -> ()
          func.call @tcp_timer_update(%t) : (!llvm.ptr) -> ()
        }
        scf.yield %n : i64
      } else {
        %v = arith.select %opening, %eagain, %epipe : i64
        scf.yield %v : i64
      }
      scf.yield %x : i64
    }
    func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // The out-of-band byte (BSD recv(MSG_OOB)): 1 with the byte in buf[0]
  // (once), -EINVAL with OOBINLINE or when there is none or it was read,
  // -EAGAIN while the urgent pointer is known but the byte has not
  // arrived, 0 when the stream ended without it.  Never blocks.
  func.func @tcp_recv_oob(%t: !llvm.ptr, %buf: !llvm.ptr) -> i64 attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %eagain = arith.constant -11 : i64
    %f_inline = arith.constant 16384 : i64
    %f_finrcvd = arith.constant 32 : i64
    func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
    %inline = func.call @tcp_has(%t, %f_inline) : (!llvm.ptr, i64) -> i1
    %ust = layout.load %t, @tcp_conn::@urg_state : !llvm.ptr -> i64
    %none = arith.cmpi eq, %ust, %c0 : i64
    %read = arith.cmpi eq, %ust, %c3 : i64
    %held = arith.cmpi eq, %ust, %c2 : i64
    %b0 = arith.ori %inline, %none : i1
    %bad = arith.ori %b0, %read : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = scf.if %held -> (i64) {
        %cold41 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %b = layout.load %cold41, @tcp_cold::@urg_byte : !llvm.ptr -> i64
        %b8 = arith.trunci %b : i64 to i8
        llvm.store %b8, %buf : i8, !llvm.ptr
        layout.store %c3, %t, @tcp_conn::@urg_state : i64, !llvm.ptr
        scf.yield %c1 : i64
      } else {
        %fin = func.call @tcp_has(%t, %f_finrcvd) : (!llvm.ptr, i64) -> i1
        %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
        %closed = arith.cmpi eq, %st, %c0 : i64
        %ended = arith.ori %fin, %closed : i1
        %v = arith.select %ended, %c0, %eagain : i64
        scf.yield %v : i64
      }
      scf.yield %x : i64
    }
    func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Bytes the reader can take before the urgent mark (0: at the mark,
  // BSD sockatmark; the urgent data still to read is this plus the
  // urgent byte, RFC 9293 §3.8.5 MUST-33), or -ENODATA without a mark
  // ahead.
  func.func @tcp_urgent_mark(%t: !llvm.ptr) -> i64 attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %enodata = arith.constant -61 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %hasrb = llvm.icmp "ne" %rb, %null : !llvm.ptr
    %ust = layout.load %t, @tcp_conn::@urg_state : !llvm.ptr -> i64
    %marked = arith.cmpi ne, %ust, %c0 : i64
    %go = arith.andi %hasrb, %marked : i1
    %r = scf.if %go -> (i64) {
      %uoff = layout.load %t, @tcp_conn::@urg_off : !llvm.ptr -> i64
      %head = llvm.call @rbuf_head(%rb) : (!llvm.ptr) -> i64
      %d = arith.subi %uoff, %head : i64
      %ahead = arith.cmpi sge, %d, %c0 : i64
      %v = arith.select %ahead, %d, %enodata : i64
      scf.yield %v : i64
    } else {
      scf.yield %enodata : i64
    }
    llvm.call @spin_unlock(%t) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // how: 0 read, 1 write (FIN), 2 both.
  func.func @tcp_shutdown(%t: !llvm.ptr, %how: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %einval = arith.constant -22 : i64
    %enotconn = arith.constant -107 : i64
    %f_rdshut = arith.constant 1024 : i64
    %f_finq = arith.constant 64 : i64
    %bad = arith.cmpi ugt, %how, %c2 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
      %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
      %conn = arith.cmpi sge, %st, %c4 : i64
      %x = scf.if %conn -> (i64) {
        %rd = arith.cmpi ne, %how, %c1 : i64
        scf.if %rd {
          func.call @tcp_fset(%t, %f_rdshut) : (!llvm.ptr, i64) -> ()
          func.call @tcp_note_wake(%t, %c1) : (!llvm.ptr, i64) -> ()
        }
        %wr = arith.cmpi ne, %how, %c0 : i64
        scf.if %wr {
          %est = arith.cmpi eq, %st, %c4 : i64
          %cw = arith.cmpi eq, %st, %c7 : i64
          scf.if %est {
            func.call @tcp_fset(%t, %f_finq) : (!llvm.ptr, i64) -> ()
            func.call @tcp_set_state(%t, %c5) : (!llvm.ptr, i64) -> ()
          }
          scf.if %cw {
            func.call @tcp_fset(%t, %f_finq) : (!llvm.ptr, i64) -> ()
            func.call @tcp_set_state(%t, %c9) : (!llvm.ptr, i64) -> ()
          }
          %now = llvm.call @monotonic_ns() : () -> i64
          func.call @tcp_finish(%t, %now) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %c0 : i64
      } else {
        scf.yield %enotconn : i64
      }
      func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Closes a listener: unhash, then reset every child waiting in its
  // accept queue and drop the queue's references.
  func.func private @listener_close(%l: !llvm.ptr) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %econnaborted = arith.constant -103 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @tcp_lock(%l) : (!llvm.ptr) -> ()
    func.call @tcp_set_closed(%l, %c0) : (!llvm.ptr, i64) -> ()
    func.call @tcp_unlock_tx(%l) : (!llvm.ptr) -> ()
    // Closed first, then every sub-queue drained under its lock (a
    // concurrent tcp_join_accept either queued before the drain or sees
    // the flag).  The drained lists are chained into one through
    // accept_next.
    %cold42 = layout.load %l, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    layout.store %c1, %cold42, @tcp_cold::@accept_closed atomic seq_cst : i64, !llvm.ptr
    %nq = layout.load %cold42, @tcp_cold::@accept_nq : !llvm.ptr -> i64
    %list = scf.for %i = %c0 to %nq step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %q = func.call @acceptq(%l, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %alk = layout.addr %q, @tcp_acceptq::@lock : !llvm.ptr
      llvm.call @spin_lock(%alk) : (!llvm.ptr) -> ()
      %h = layout.load %q, @tcp_acceptq::@head : !llvm.ptr -> !llvm.ptr
      %tl = layout.load %q, @tcp_acceptq::@tail : !llvm.ptr -> !llvm.ptr
      layout.store %null, %q, @tcp_acceptq::@head atomic monotonic : !llvm.ptr, !llvm.ptr
      layout.store %null, %q, @tcp_acceptq::@tail : !llvm.ptr, !llvm.ptr
      llvm.call @spin_unlock(%alk) : (!llvm.ptr) -> ()
      %some = llvm.icmp "ne" %h, %null : !llvm.ptr
      %nacc = scf.if %some -> (!llvm.ptr) {
        %tc = layout.load %tl, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %acc, %tc, @tcp_cold::@accept_next : !llvm.ptr, !llvm.ptr
        scf.yield %h : !llvm.ptr
      } else {
        scf.yield %acc : !llvm.ptr
      }
      scf.yield %nacc : !llvm.ptr
    }
    layout.store %c0, %cold42, @tcp_cold::@accept_count atomic monotonic : i64, !llvm.ptr
    %e = scf.while (%c = %list) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      scf.condition(%more) %c : !llvm.ptr
    } do {
    ^bb0(%c: !llvm.ptr):
      %cold48 = layout.load %c, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %next = layout.load %cold48, @tcp_cold::@accept_next : !llvm.ptr -> !llvm.ptr
      func.call @tcp_lock(%c) : (!llvm.ptr) -> ()
      %st = func.call @tcp_state(%c) : (!llvm.ptr) -> i64
      %live = arith.cmpi ne, %st, %c0 : i64
      scf.if %live {
        llvm.call @tcpo_send_rst(%c) : (!llvm.ptr) -> ()
      }
      func.call @tcp_set_closed(%c, %econnaborted) : (!llvm.ptr, i64) -> ()
      func.call @tcp_finish(%c, %c0) : (!llvm.ptr, i64) -> ()
      func.call @tcp_unlock_tx(%c) : (!llvm.ptr) -> ()
      func.call @tcp_ref_put(%c) : (!llvm.ptr) -> ()
      scf.yield %next : !llvm.ptr
    }
    return
  }

  // User close (RFC 9293 §3.10.4): graceful FIN, or RST when received
  // data is left unread (RFC 2525 §2.17); drops the user's reference.
  func.func @tcp_close(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %fw2tmo = arith.constant 60000000000 : i64
    %f_orphan = arith.constant 2048 : i64
    %f_finq = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st0 = func.call @tcpi_state(%t) : (!llvm.ptr) -> i64
    %lst = arith.cmpi eq, %st0, %c1 : i64
    scf.if %lst {
      func.call @listener_close(%t) : (!llvm.ptr) -> ()
    } else {
      func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
      func.call @tcp_fset(%t, %f_orphan) : (!llvm.ptr, i64) -> ()
      %now = llvm.call @monotonic_ns() : () -> i64
      %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
      %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
      %hasrb = llvm.icmp "ne" %rb, %null : !llvm.ptr
      %unread = scf.if %hasrb -> (i1) {
        %a = llvm.call @rbuf_avail(%rb) : (!llvm.ptr) -> i64
        %u = arith.cmpi sgt, %a, %c0 : i64
        scf.yield %u : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      %syn0 = arith.cmpi eq, %st, %c2 : i64
      %syn1 = arith.cmpi eq, %st, %c3 : i64
      %opening = arith.ori %syn0, %syn1 : i1
      %est = arith.cmpi eq, %st, %c4 : i64
      %cw = arith.cmpi eq, %st, %c7 : i64
      %fw2 = arith.cmpi eq, %st, %c6 : i64
      %conn = arith.ori %est, %cw : i1
      %abort1 = arith.andi %conn, %unread : i1
      %abort = arith.ori %abort1, %opening : i1
      scf.if %abort {
        %synsent = arith.cmpi eq, %st, %c2 : i64
        %true = arith.constant true
        %nss = arith.xori %synsent, %true : i1
        scf.if %nss {
          llvm.call @tcpo_send_rst(%t) : (!llvm.ptr) -> ()
        }
        func.call @tcp_set_closed(%t, %c0) : (!llvm.ptr, i64) -> ()
      } else {
        scf.if %est {
          func.call @tcp_fset(%t, %f_finq) : (!llvm.ptr, i64) -> ()
          func.call @tcp_set_state(%t, %c5) : (!llvm.ptr, i64) -> ()
        }
        scf.if %cw {
          func.call @tcp_fset(%t, %f_finq) : (!llvm.ptr, i64) -> ()
          func.call @tcp_set_state(%t, %c9) : (!llvm.ptr, i64) -> ()
        }
        scf.if %fw2 {
          %d = arith.addi %now, %fw2tmo : i64
          layout.store %d, %t, @tcp_conn::@tw_due : i64, !llvm.ptr
        }
      }
      func.call @tcp_finish(%t, %now) : (!llvm.ptr, i64) -> ()
      func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
    }
    func.call @tcp_ref_put(%t) : (!llvm.ptr) -> ()
    return
  }

  // opt 1 NODELAY (val != 0), 2 keepalive idle ms (0 off), 3 TLS transport
  // timeout ns (< 0 forever), 4 OOBINLINE (val != 0: the urgent byte stays
  // in the stream, RFC 6093 §6), 5 congestion controller id (cc_set).
  func.func @tcp_setopt(%t: !llvm.ptr, %opt: i64, %val: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ms = arith.constant 1000000 : i64
    %einval = arith.constant -22 : i64
    %f_nodelay = arith.constant 1 : i64
    %known0 = arith.cmpi uge, %opt, %c1 : i64
    %c5 = arith.constant 5 : i64
    %known1 = arith.cmpi ule, %opt, %c5 : i64
    %known = arith.andi %known0, %known1 : i1
    %r = scf.if %known -> (i64) {
      func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
      %now = llvm.call @monotonic_ns() : () -> i64
      %o1 = arith.cmpi eq, %opt, %c1 : i64
      %o2 = arith.cmpi eq, %opt, %c2 : i64
      %o3 = arith.cmpi eq, %opt, %c3 : i64
      scf.if %o1 {
        %on = arith.cmpi ne, %val, %c0 : i64
        scf.if %on {
          func.call @tcp_fset(%t, %f_nodelay) : (!llvm.ptr, i64) -> ()
        } else {
          func.call @tcp_fclr(%t, %f_nodelay) : (!llvm.ptr, i64) -> ()
        }
      }
      scf.if %o2 {
        %v = arith.maxsi %val, %c0 : i64
        %cold49 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %v, %cold49, @tcp_cold::@ka_idle_ms : i64, !llvm.ptr
        %on = arith.cmpi sgt, %v, %c0 : i64
        %idle = arith.muli %v, %ms : i64
        %last0 = layout.load %t, @tcp_conn::@last_rx : !llvm.ptr -> i64
        %never = arith.cmpi eq, %last0, %c0 : i64
        %last = arith.select %never, %now, %last0 : i64
        layout.store %last, %t, @tcp_conn::@last_rx : i64, !llvm.ptr
        %d = arith.addi %last, %idle : i64
        %due = arith.select %on, %d, %c0 : i64
        layout.store %due, %t, @tcp_conn::@ka_due : i64, !llvm.ptr
      }
      scf.if %o3 {
        %cold50 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %val, %cold50, @tcp_cold::@io_timeout : i64, !llvm.ptr
      }
      %c4 = arith.constant 4 : i64
      %o4 = arith.cmpi eq, %opt, %c4 : i64
      scf.if %o4 {
        %f_inline = arith.constant 16384 : i64
        %on = arith.cmpi ne, %val, %c0 : i64
        scf.if %on {
          func.call @tcp_fset(%t, %f_inline) : (!llvm.ptr, i64) -> ()
        } else {
          func.call @tcp_fclr(%t, %f_inline) : (!llvm.ptr, i64) -> ()
        }
      }
      // 5: congestion controller id (net/cc.mlir), switched mid-flow.
      %o5 = arith.cmpi eq, %opt, %c5 : i64
      %res = scf.if %o5 -> (i64) {
        %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
        %e = llvm.call @cc_set(%cc, %val, %now) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %c0 : i64
      }
      func.call @tcp_finish(%t, %now) : (!llvm.ptr, i64) -> ()
      func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @tcp_peer(%t: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %out, %null : !llvm.ptr
    scf.if %has {
      %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
      llvm.call @ipa_copy(%out, %ra) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %p = layout.load %t, @tcp_conn::@rport : !llvm.ptr -> i64
    return %p : i64
  }

  // out[TCP_INFO_WORDS = 35] (i64): 0 state, 1 send MSS, 2 cwnd, 3 ssthresh, 4 SRTT ns,
  // 5 RTTVAR ns, 6 RTO ns, 7 send window, 8 receive window, 9 bytes acked,
  // 10 bytes received, 11 segments out, 12 segments in, 13 retransmissions,
  // 14 options (1 timestamps, 2 SACK, 4 window scale, 8 ECN), 15 send
  // shift, 16 receive shift, 17 unacknowledged bytes, 18 recoveries,
  // 19 RTOs, 20 RACK.reo_wnd_mult, 21 D-SACK blocks received, 22 D-SACK
  // blocks sent, 23 spurious recoveries undone, 24 reo_wnd growth rounds,
  // 25 urgent pointers received, 26 CE-marked segments received, 27 cwnd
  // reductions for ECE, 28 receive buffer bytes, 29 receiver RTT ns,
  // 30, 31 the controller's cc_detail 0 / 1 (CUBIC W_max bytes / K ns,
  // BBR max_bw bytes/s / min_rtt ns, Vegas BaseRTT ns / Diff bytes,
  // LEDBAT base / queuing delay ns), 32 latest RTT sample ns,
  // 33 out-of-order span (bytes from the next expected byte to the end of
  // the highest buffered interval, 0 when none), 34 congestion controller
  // id (net/cc.mlir: 0 cubic, 1 newreno, 2 bbr, 3 vegas, 4 ledbat).
  func.func @tcp_info(%t: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %f_ts = arith.constant 8 : i64
    %f_sack = arith.constant 4 : i64
    %f_ws = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
    %rs = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
    %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
    %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
    %v1 = layout.load %t, @tcp_conn::@snd_mss : !llvm.ptr -> i64
    %v2 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %v3 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %v4 = llvm.call @rtt_srtt_ns(%rs) : (!llvm.ptr) -> i64
    %v5 = llvm.call @rtt_rttvar_ns(%rs) : (!llvm.ptr) -> i64
    %v6 = llvm.call @rtt_rto_ns(%rs) : (!llvm.ptr) -> i64
    %v7 = layout.load %t, @tcp_conn::@snd_wnd : !llvm.ptr -> i64
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %hasrb = llvm.icmp "ne" %rb, %null : !llvm.ptr
    %v8 = scf.if %hasrb -> (i64) {
      %w = func.call @tcp_rcv_wnd(%t) : (!llvm.ptr) -> i64
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    %v9 = layout.load %t, @tcp_conn::@bytes_acked : !llvm.ptr -> i64
    %v10 = layout.load %t, @tcp_conn::@bytes_rcvd : !llvm.ptr -> i64
    %v11 = layout.load %t, @tcp_conn::@segs_out : !llvm.ptr -> i64
    %v12 = layout.load %t, @tcp_conn::@segs_in : !llvm.ptr -> i64
    %v13 = layout.load %t, @tcp_conn::@retrans : !llvm.ptr -> i64
    %hts = func.call @tcp_has(%t, %f_ts) : (!llvm.ptr, i64) -> i1
    %hsk = func.call @tcp_has(%t, %f_sack) : (!llvm.ptr, i64) -> i1
    %hws = func.call @tcp_has(%t, %f_ws) : (!llvm.ptr, i64) -> i1
    %f_ecn = arith.constant 4194304 : i64
    %hec = func.call @tcp_has(%t, %f_ecn) : (!llvm.ptr, i64) -> i1
    %o1 = arith.select %hts, %c1, %c0 : i64
    %o2 = arith.select %hsk, %c2, %c0 : i64
    %o4 = arith.select %hws, %c4, %c0 : i64
    %o8 = arith.select %hec, %c8, %c0 : i64
    %o12 = arith.ori %o1, %o2 : i64
    %o124 = arith.ori %o12, %o4 : i64
    %v14 = arith.ori %o124, %o8 : i64
    %v15 = layout.load %t, @tcp_conn::@snd_shift : !llvm.ptr -> i64
    %v16 = layout.load %t, @tcp_conn::@rcv_shift : !llvm.ptr -> i64
    %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
    %n = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
    %v17 = arith.subi %n, %u : i64
    %cold51 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v18 = layout.load %cold51, @tcp_cold::@recoveries : !llvm.ptr -> i64
    %cold52 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v19 = layout.load %cold52, @tcp_cold::@rtos : !llvm.ptr -> i64
    %v20 = layout.load %t, @tcp_conn::@reo_wnd_mult : !llvm.ptr -> i64
    %cold53 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v21 = layout.load %cold53, @tcp_cold::@dsacks_rcvd : !llvm.ptr -> i64
    %cold54 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v22 = layout.load %cold54, @tcp_cold::@dsacks_sent : !llvm.ptr -> i64
    %cold55 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v23 = layout.load %cold55, @tcp_cold::@undone : !llvm.ptr -> i64
    %cold56 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v24 = layout.load %cold56, @tcp_cold::@reo_growth : !llvm.ptr -> i64
    %cold57 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v25 = layout.load %cold57, @tcp_cold::@urg_rcvd : !llvm.ptr -> i64
    %cold58 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v26 = layout.load %cold58, @tcp_cold::@ce_rcvd : !llvm.ptr -> i64
    %cold59 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %v27 = layout.load %cold59, @tcp_cold::@ecn_cuts : !llvm.ptr -> i64
    %v28 = scf.if %hasrb -> (i64) {
      %z = llvm.call @rbuf_size(%rb) : (!llvm.ptr) -> i64
      scf.yield %z : i64
    } else {
      scf.yield %c0 : i64
    }
    %v29 = layout.load %t, @tcp_conn::@rcv_rtt : !llvm.ptr -> i64
    %v30 = llvm.call @cc_detail(%cc, %c0) : (!llvm.ptr, i64) -> i64
    %v31 = llvm.call @cc_detail(%cc, %c1) : (!llvm.ptr, i64) -> i64
    %v34 = llvm.call @cc_id(%cc) : (!llvm.ptr) -> i64
    %v32 = llvm.call @rtt_latest_ns(%rs) : (!llvm.ptr) -> i64
    %v33 = scf.if %hasrb -> (i64) {
      %oe = llvm.call @rbuf_ooo_end(%rb) : (!llvm.ptr) -> i64
      %nx = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
      %sp = arith.subi %oe, %nx : i64
      scf.yield %sp : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
    func.call @put(%out, %c0, %st) : (!llvm.ptr, i64, i64) -> ()
    %i1 = arith.constant 1 : i64
    func.call @put(%out, %i1, %v1) : (!llvm.ptr, i64, i64) -> ()
    %i2 = arith.constant 2 : i64
    func.call @put(%out, %i2, %v2) : (!llvm.ptr, i64, i64) -> ()
    %i3 = arith.constant 3 : i64
    func.call @put(%out, %i3, %v3) : (!llvm.ptr, i64, i64) -> ()
    %i4 = arith.constant 4 : i64
    func.call @put(%out, %i4, %v4) : (!llvm.ptr, i64, i64) -> ()
    %i5 = arith.constant 5 : i64
    func.call @put(%out, %i5, %v5) : (!llvm.ptr, i64, i64) -> ()
    %i6 = arith.constant 6 : i64
    func.call @put(%out, %i6, %v6) : (!llvm.ptr, i64, i64) -> ()
    %i7 = arith.constant 7 : i64
    func.call @put(%out, %i7, %v7) : (!llvm.ptr, i64, i64) -> ()
    %i8 = arith.constant 8 : i64
    func.call @put(%out, %i8, %v8) : (!llvm.ptr, i64, i64) -> ()
    %i9 = arith.constant 9 : i64
    func.call @put(%out, %i9, %v9) : (!llvm.ptr, i64, i64) -> ()
    %i10 = arith.constant 10 : i64
    func.call @put(%out, %i10, %v10) : (!llvm.ptr, i64, i64) -> ()
    %i11 = arith.constant 11 : i64
    func.call @put(%out, %i11, %v11) : (!llvm.ptr, i64, i64) -> ()
    %i12 = arith.constant 12 : i64
    func.call @put(%out, %i12, %v12) : (!llvm.ptr, i64, i64) -> ()
    %i13 = arith.constant 13 : i64
    func.call @put(%out, %i13, %v13) : (!llvm.ptr, i64, i64) -> ()
    %i14 = arith.constant 14 : i64
    func.call @put(%out, %i14, %v14) : (!llvm.ptr, i64, i64) -> ()
    %i15 = arith.constant 15 : i64
    func.call @put(%out, %i15, %v15) : (!llvm.ptr, i64, i64) -> ()
    %i16 = arith.constant 16 : i64
    func.call @put(%out, %i16, %v16) : (!llvm.ptr, i64, i64) -> ()
    %i17 = arith.constant 17 : i64
    func.call @put(%out, %i17, %v17) : (!llvm.ptr, i64, i64) -> ()
    %i18 = arith.constant 18 : i64
    func.call @put(%out, %i18, %v18) : (!llvm.ptr, i64, i64) -> ()
    %i19 = arith.constant 19 : i64
    func.call @put(%out, %i19, %v19) : (!llvm.ptr, i64, i64) -> ()
    %i20 = arith.constant 20 : i64
    func.call @put(%out, %i20, %v20) : (!llvm.ptr, i64, i64) -> ()
    %i21 = arith.constant 21 : i64
    func.call @put(%out, %i21, %v21) : (!llvm.ptr, i64, i64) -> ()
    %i22 = arith.constant 22 : i64
    func.call @put(%out, %i22, %v22) : (!llvm.ptr, i64, i64) -> ()
    %i23 = arith.constant 23 : i64
    func.call @put(%out, %i23, %v23) : (!llvm.ptr, i64, i64) -> ()
    %i24 = arith.constant 24 : i64
    func.call @put(%out, %i24, %v24) : (!llvm.ptr, i64, i64) -> ()
    %i25 = arith.constant 25 : i64
    func.call @put(%out, %i25, %v25) : (!llvm.ptr, i64, i64) -> ()
    %i26 = arith.constant 26 : i64
    func.call @put(%out, %i26, %v26) : (!llvm.ptr, i64, i64) -> ()
    %i27 = arith.constant 27 : i64
    func.call @put(%out, %i27, %v27) : (!llvm.ptr, i64, i64) -> ()
    %i28 = arith.constant 28 : i64
    func.call @put(%out, %i28, %v28) : (!llvm.ptr, i64, i64) -> ()
    %i29 = arith.constant 29 : i64
    func.call @put(%out, %i29, %v29) : (!llvm.ptr, i64, i64) -> ()
    %i30 = arith.constant 30 : i64
    func.call @put(%out, %i30, %v30) : (!llvm.ptr, i64, i64) -> ()
    %i31 = arith.constant 31 : i64
    func.call @put(%out, %i31, %v31) : (!llvm.ptr, i64, i64) -> ()
    %i32 = arith.constant 32 : i64
    func.call @put(%out, %i32, %v32) : (!llvm.ptr, i64, i64) -> ()
    %i33 = arith.constant 33 : i64
    func.call @put(%out, %i33, %v33) : (!llvm.ptr, i64, i64) -> ()
    %i34 = arith.constant 34 : i64
    func.call @put(%out, %i34, %v34) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func private @put(%out: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
}
