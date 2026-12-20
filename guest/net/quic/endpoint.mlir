// QUIC endpoint (RFC 9000 §5.1, §5.2, §6, §8, §9, §10.3, §12.2, §14): UDP
// sockets (net/udp.mlir) serving any number of connections
// (net/quic/conn.mlir), as client, server or both, spread over worker
// shards.
//
// Shards (spec §11.2: connection state scheduled independently; §10.2
// queue affinity).  An endpoint has one shard until quic_ep_start, which
// runs N = min(CPUs, QUIC_MAX_SHARDS = 64 = MAX_CPUS) shards, shard i an
// I/O task started near CPU i (work.spawn near: it prefers CPU i, keeping
// its connections' state warm there, and an idle CPU takes it while CPU i
// is busy, instead of a pinned task waiting for its CPU).  A shard owns a
// disjoint set of connections: their
// list, timers (it sleeps until its own earliest connection deadline on
// its own wait object), transmission and application callbacks all run on
// its task only, so connection state needs no locks and the shards
// progress in parallel.  A polled endpoint (quic_ep_poll, never started)
// is shard 0 on the caller's task.
// Routing by connection ID (QUIC-LB, draft-ietf-quic-load-balancers-22
// §3, §4, §5.2, §6.4 "server process demultiplexing", plaintext server
// IDs): every connection ID we issue (RFC 9000 §5.1: our Source
// Connection IDs, NEW_CONNECTION_ID, preferred_address; Retry Source
// Connection IDs) is 8 bytes: first octet = config rotation 0b000 and the
// self-described length 7 (§3.3), one octet server ID = the owning shard,
// six random nonce octets.  A Destination Connection ID of 8 bytes with
// config rotation 0 and a server ID below N routes to that shard; any
// other (a client-chosen Initial or 0-RTT DCID, §4.1 "unroutable") is
// hashed (FNV-1a + splitmix64 of the DCID, modulo N): the stateless form
// of §4.3.2's table keyed by destination CID.  A client keeps that DCID
// for every Initial and 0-RTT packet until it learns ours, so its
// handshake reaches one shard, which creates the connection; the
// connection's IDs bring every later packet back there.  Within the
// shard a Destination Connection ID of ours finds its connection through
// the shard's ID map (@quic_shard::@cids, a u64 Swiss-table hash map of
// the 8 bytes, net/quic/conn_paths.mlir), O(1) expected per datagram; only
// a long header with an unknown ID scans the shard's connections for a
// client's original DCID.  (§4.3.1's
// 4-tuple fallback would put every connection a client opens from one
// socket on the same shard.)  Client
// connections (quic_ep_connect) go to shard 0 of a polled endpoint, on a
// started one to the shard with the fewest connections (ties rotate), and
// are handed over to that shard's next poll.
// Receive: every endpoint socket delivers through a UDP packet callback
// (udp_set_pkt_callback, rx_cb) that runs in the receive task of the CPU
// each datagram was steered to (RSS / RPS, net/steer.mlir), so the
// demultiplexing runs on every receive CPU in parallel.  For slot 0 (the
// port) and the preferred-address slot (shared) it routes by the
// Destination Connection ID (header parse, O(1)); a migration socket
// (quic_conn_migrate, opened and closed by its connection's shard) goes to
// that shard.  The packet itself (no copy) with its path and ECN field is
// queued on the owning shard's mailbox, a bounded lock-free MPSC queue of
// QUIC_MBOX_SLOTS = 64 entries (Vyukov's bounded queue, core/queue.mlir;
// a full mailbox drops, as the network may), and the shard is woken.  No
// shard relays another's traffic (the shard-0 demultiplexer, which
// funnelled all receive work through one CPU and copied every datagram,
// is gone; QUIC-LB "server process demultiplexing", draft-ietf-quic-
// load-balancers §6.4, done in the receive path as Linux reuseport BPF
// CID steering does).  Sends from all shards go out concurrently, each
// datagram with its own ECN codepoint (udp_sendto_ecn: no socket state,
// no lock); slot allocation on @sock_lock.  Stopping an endpoint closes
// its sockets and waits a grace period (synchronize_rcu) before it frees
// the shards, since a callback may still be routing to them.
// Endpoint-wide state is shared and synchronised: statistics are per-CPU
// counters (core/pcpuctr.mlir), the token/reset secret is read-only, the client token cache,
// the reset rate limit and configuration (limits, 0-RTT context, TLS
// template) vs. connection setup (quic_ep_cfg_lock) each have a spinlock;
// the Retry policy's load test reads every shard's published
// handshake count.
// Stateless reset detection (§10.3.1) without cross-shard access: a
// short-header datagram no connection of the routed shard knows is
// checked against that shard's connections' reset tokens, then handed to
// the next shard (kind 1, hop count) until one recognises it; the last
// one answers with our own stateless reset.
//
// Receive (per shard): each datagram's first packet header is parsed
// (8-byte connection IDs in short headers) and its Destination Connection
// ID looked up among the shard's connections' IDs (and original IDs, for
// retransmitted client Initials).  Coalesced packets (§12.2) are
// processed in order while their Destination Connection ID matches the
// first one; the datagram's path (socket, peer address and port, ECN
// codepoint, size) goes with them.  A short-header datagram that a
// connection cannot decrypt is checked against its stateless reset
// tokens.  Unknown IDs:
//   * a long header of another version in a datagram of at least 1200
//     bytes gets a Version Negotiation packet (§6.1) at a server;
//   * a server creates a connection only from an Initial in a datagram of
//     at least 1200 bytes with an ID of at least 8 bytes (§7.2, §14.1), up
//     to 64 connections.  Address validation (§8.1): an Initial token is
//     opened (net/quic/token.mlir).  A valid Retry token (10 s lifetime,
//     bound to address and port) validates the address and carries the
//     original Destination Connection ID and the Retry's Source Connection
//     ID into the transport parameters; an invalid Retry token closes the
//     new connection with INVALID_TOKEN (§8.1.3); a valid NEW_TOKEN token
//     (24 h, bound to the IP address, accepted once: a strike register)
//     validates the address; an invalid
//     NEW_TOKEN token or an undecryptable one is ignored.  Without a valid
//     token the Retry policy (quic_ep_set_retry) decides: 0 never, 1
//     always, 2 under load (at least 16 handshakes in progress or 48
//     connections over all shards) answer with a Retry (§17.2.5,
//     integrity tag RFC 9001 §5.8) and keep no state;
//   * any other short-header datagram goes through the reset detection
//     above and is answered with a stateless reset (§10.3) carrying the
//     token our reset key derives for its Destination Connection ID,
//     always shorter than the datagram that triggered it and at most 32
//     per 100 ms (§10.3.3);
//   * everything else is dropped.
// Poll (per shard): adopts handed-over connections (links them and sends
// their first flight before anything is received), waits for a datagram
// in its mailbox until its earliest connection timer
// (loss detection, ACK delay, idle, closing, path validation and the
// pacer's next release time, all exact deadlines through net_timed_wait
// and the timer heap) or the caller's limit unless it adopted or received
// something, processes up to 64 datagrams of the mailbox, runs
// expired timers, delivers application events, then sends every datagram
// the connections have ready (up to 64 per connection per poll, each to
// the path the connection chose: all built first, their 1-RTT packets
// sealed as AEAD batches, then sent in order) and frees closed
// connections.  The 1-RTT packets of consecutive mailbox datagrams for one
// connection reach it as one qc_recv_batch (up to QUIC_RX_BATCH,
// short_batch); the coalesced packets inside one datagram go one by one,
// a batch of one each, since each may install the keys of the next.
//
// Clients keep NEW_TOKEN tokens (§8.1.3) in a 16-entry cache keyed by the
// server's address and port; quic_ep_connect takes (and removes) a cached
// token for its server and sends it in its Initial packets.
//
// Loss injection: quic_ep_set_drop(ep, n) discards every n-th outgoing
// datagram (0 = none) to exercise loss recovery (shell `net loss`, and
// the loss variants of the loopback tests).
//
// Layouts (guest/layout/quic_endpoint.mlir): @quic_endpoint, @quic_shard,
// the mailbox entry @quic_mbox_ent; datagram path records @quic_rxi
// (received) and @quic_txd (to send), shared with net/quic/conn_paths.mlir
// and send.mlir.  Defaults: 1 MiB, 256 KiB, 100, 100, 30 s, Retry policy 2.
//
//   quic_ep_new(port, is_server, tls_cfg, app) -> ep | null
//   quic_ep_set_limits(ep, conn_window, stream_window, bidi, uni) -> 0 | err
//       (stream_window: a power of two from 4 KiB to 16 MiB, bidi and
//       uni >= 0 with bidi + uni <= QUIC_MAX_STREAMS (256, the stream
//       table), else -22); affects connections created afterwards
//   quic_ep_set_idle(ep, ms); quic_ep_set_drop(ep, n)
//   quic_ep_set_cc(ep, id) -> 0 | -22   congestion controller (net/cc.mlir
//       id, -1 the system default cc_default) of connections created
//       afterwards; a new path keeps its connection's controller
//   quic_ep_set_retry(ep, policy) -> 0 | -22      0 never, 1 always, 2 load
//   quic_ep_set_preferred(ep, port) -> 0 | err    server, before
//       quic_ep_start: offer preferred_address (our IPv4 address, port) on
//       a second socket
//   quic_ep_set_early_data(ep, enable, ctx, len) -> 0 | err   0-RTT (RFC
//       9001 §4.6): a server issues tickets allowing early data bound to
//       its transport limits and the application context ctx (e.g. the
//       HTTP/3 SETTINGS, copied); a client offers early data when its TLS
//       template holds a session that allows it
//   quic_ep_set_datagram(ep, max) -> 0 | -22    RFC 9221: connections
//       created afterwards advertise max_datagram_frame_size = max
//       (1..65535; 0 = no DATAGRAM support, the default) and accept DATAGRAM
//       frames up to it (net/quic/conn_frames.mlir); 0-RTT tickets bind the value
//   quic_ep_post(ep, fn, ctx) -> 0 | -16 (a call is still pending on some
//       shard): fn(ctx, shard) runs once on every shard's task in its next
//       poll (any task may post; blocked polls are woken); how other tasks
//       act on the connections of a started endpoint
//   quic_ep_each(shard, fn, ctx)   on the shard's task: fn(ctx, conn) for
//       every connection of that shard that is not closing
//   quic_ep_port(ep) -> local UDP port of slot 0
//   quic_ep_stat(ep, k) -> 0 received, 1 sent, 2 dropped by quic_ep_set_drop,
//       3 connections, 4 Version Negotiation sent, 5 Retry packets sent,
//       6 valid Retry tokens, 7 valid NEW_TOKEN tokens, 8 invalid tokens,
//       9 stateless resets sent, 10 stateless resets received, 11 0-RTT
//       accepted, 12 0-RTT rejected, 13 peer address changes (migration or
//       NAT rebinding), 14 paths validated, 15 0-RTT packets received,
//       16 shards, 17 PMTU probes acknowledged (DPLPMTUD, any
//       connection); 11/12 count at the side that decided (server) and at
//       the client that learnt the outcome | -22
//   quic_ep_shard_stat(ep, i, k) -> shard i: 0 connections, 1 connections
//       placed so far, 2 datagrams processed, 3 datagrams received through
//       its mailbox, 4 home CPU (-1 polled), 5 polls, 6 mailbox drops,
//       7 CPU of its last poll | -22
//   quic_ep_connect(ep, addr16, port) -> conn | null    client handshake:
//       the ClientHello is ready at once (and the 0-RTT key when it
//       offers early data, quic_conn_early 1); the shard's next poll sends
//       the first flight; on_established reports completion.  On a polled
//       endpoint the caller queues its early stream data before its next
//       quic_ep_poll, which sends it right behind the ClientHello (RFC
//       9001 §4.6.1), before any answer of the server is read (which would
//       move it to 1-RTT packets).  On a started endpoint the shard, woken
//       at once, adopts it and the caller acts on it through quic_ep_post
//   quic_conn_migrate(conn) -> 0 | err    client, on the connection's
//       shard: move the connection to a new local port (§9.2): a new
//       socket, a new connection ID, path validation, then the switch
//       (-EAGAIN no spare connection ID or handshake not confirmed, -EPERM
//       disable_active_migration, -EBUSY a validation is running)
//   quic_ep_poll(ep, timeout_ns)        timeout_ns >= 0; endpoints that are
//       not started
//   quic_ep_start(ep) -> 0 | -12;  quic_ep_stop(ep)  (stops the shard tasks
//       if started, reports on_closed for every remaining connection, frees
//       them, the sockets and ep; the TLS template stays the caller's and
//       no longer references our 0-RTT context)
// Used by net/quic/conn.mlir, conn_paths.mlir, recv.mlir and send.mlir:
//   quic_ep_token_store(ep, addr16, port, token, len)   client cache
//   quic_ep_new_token(ep, addr16, out, cap) -> len      server NEW_TOKEN
//   quic_ep_reset_token(ep, cid, len, out16)            our reset tokens
//   quic_ep_secret(ep) -> secret
//   quic_ep_conn_cid(conn, out8)        a new routable ID for conn's shard
//   quic_ep_count(ep, k)                statistic k (quic_ep_stat) += 1
//   quic_ep_cfg_lock(ep); quic_ep_cfg_unlock(ep)   around reading the
//       limits and copying the TLS template for a new connection
// Costs: routing O(1) per datagram in the receive task (no copy: the
// packet moves through the mailbox); lookup O(shard's connections x 4
// IDs) per datagram, reset detection O(connections x 4) over the shards it
// visits; token and reset work O(token) (one AEAD / HMAC).  Space: per
// shard a 2 KiB transmit buffer and a 64-entry mailbox (about 6 KiB).
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @mpsc_create(i64, i64) -> !llvm.ptr
  llvm.func @mpsc_destroy(!llvm.ptr)
  llvm.func @mpsc_push(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mpsc_pop(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @synchronize_rcu()
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  func.func private @mix64(i64) -> i64
  func.func private @fnv1a64(!llvm.ptr, i64) -> i64
  func.func private @hm_create(i64) -> !llvm.ptr
  func.func private @hm_destroy(!llvm.ptr)
  func.func private @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @qc_cids_link(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @qc_cids_unlink(!llvm.ptr)
  func.func private @udp_open() -> !llvm.ptr
  func.func private @udp_set_class(!llvm.ptr, i64) -> i64
  func.func private @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @udp_close(!llvm.ptr)
  func.func private @udp_sendto_ecn(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @udp_set_pkt_callback(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @udp_local_port(!llvm.ptr) -> i64
  func.func private @udp_set_dontfrag(!llvm.ptr, i64)
  func.func private @pcpu_ctr_new(i64) -> !llvm.ptr
  func.func private @pcpu_ctr_free(!llvm.ptr)
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  func.func private @tls_config_set_early_data(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls_config_gen(!llvm.ptr) -> i64
  func.func private @tls_config_dup(!llvm.ptr) -> !llvm.ptr
  func.func private @tls_config_ref(!llvm.ptr) -> !llvm.ptr
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @quic_parse_header(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @quic_write_vn(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_write_retry(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_secret_new() -> !llvm.ptr
  func.func private @quic_secret_free(!llvm.ptr)
  func.func private @quic_token_seal(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_token_open(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @tls_strike_use(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_reset_token(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  func.func private @quic_stateless_reset(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @qc_new(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  func.func private @qc_free(!llvm.ptr)
  func.func private @qc_fail(!llvm.ptr, i64, i64)
  func.func private @qc_match_odcid(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @qc_on_datagram(!llvm.ptr, !llvm.ptr)
  func.func private @qc_recv_batch(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  func.func private @qc_reset_check(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @qc_build_datagram(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_sealq_flush(!llvm.ptr) -> i64
  func.func private @qc_next_timeout(!llvm.ptr) -> i64
  func.func private @qc_on_timeout(!llvm.ptr, i64)
  func.func private @qc_dispatch(!llvm.ptr)
  func.func private @qc_state(!llvm.ptr) -> i64
  func.func private @qc_closing(!llvm.ptr) -> i1
  func.func private @qc_abort(!llvm.ptr)
  func.func private @qc_set_token(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qc_migrate(!llvm.ptr, i64) -> i64
  func.func private @qc_release_sockets(!llvm.ptr) -> i64
  func.func private @qc_owned_sockets(!llvm.ptr) -> i64

  func.func private @free_if(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %ok {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  // Socket of slot i (null when free).
  func.func private @sock(%ep: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %s = layout.load %ep, @quic_endpoint::@socks[%i] : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }
  func.func private @shard(%ep: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %s = layout.load %ep, @quic_endpoint::@shards[%i] : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }
  func.func private @nshards(%ep: !llvm.ptr) -> i64 {
    %p = layout.addr %ep, @quic_endpoint::@nshards : !llvm.ptr
    %n = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }
  // Atomic field += d.
  func.func private @bump(%p: !llvm.ptr, %d: i64) {
    %o = llvm.atomicrmw add %p, %d monotonic : !llvm.ptr, i64
    return
  }
  // Endpoint statistics: per-CPU counters (core/pcpuctr.mlir), since
  // receive callbacks and every shard count concurrently.
  func.func @quic_ep_count(%ep: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %st = layout.load %ep, @quic_endpoint::@stats : !llvm.ptr -> !llvm.ptr
    func.call @pcpu_ctr_add(%st, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func private @ep_stat_sum(%ep: !llvm.ptr, %k: i64) -> i64 {
    %st = layout.load %ep, @quic_endpoint::@stats : !llvm.ptr -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%st, %k) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func private @shard_count(%sh: !llvm.ptr, %d: i64) {
    %p = layout.addr %sh, @quic_shard::@nconns : !llvm.ptr
    func.call @bump(%p, %d) : (!llvm.ptr, i64) -> ()
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %c3 = arith.constant 3 : i64
    %st = layout.load %ep, @quic_endpoint::@stats : !llvm.ptr -> !llvm.ptr
    func.call @pcpu_ctr_add(%st, %c3, %d) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  //===-- shards -----------------------------------------------------===//

  // A shard record with its transmit buffer and its mailbox (an MPSC
  // queue of QUIC_MBOX_SLOTS @quic_mbox_ent: receive callbacks on any CPU
  // push, the shard pops); null when out of memory.
  func.func private @shard_new(%ep: !llvm.ptr, %idx: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %m1 = arith.constant -1 : i64
    %size = layout.size @quic_shard
    %dg = layout.constant @QUIC_DGRAM_BYTES
    %sh = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %sh, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%null : !llvm.ptr), ^bufs
  ^bufs:
    layout.store %ep, %sh, @quic_shard::@ep : !llvm.ptr, !llvm.ptr
    layout.store %idx, %sh, @quic_shard::@index : i64, !llvm.ptr
    layout.store %m1, %sh, @quic_shard::@cpu : i64, !llvm.ptr
    %w = layout.addr %sh, @quic_shard::@wait : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %tx = llvm.call @alloc(%dg) : (i64) -> !llvm.ptr
    layout.store %tx, %sh, @quic_shard::@txbuf : !llvm.ptr, !llvm.ptr
    %esz = layout.size @quic_mbox_ent
    %slots = layout.constant @QUIC_MBOX_SLOTS
    %mb = llvm.call @mpsc_create(%slots, %esz) : (i64, i64) -> !llvm.ptr
    layout.store %mb, %sh, @quic_shard::@mbox : !llvm.ptr, !llvm.ptr
    %c64 = arith.constant 64 : i64
    %cm = func.call @hm_create(%c64) : (i64) -> !llvm.ptr
    layout.store %cm, %sh, @quic_shard::@cids : !llvm.ptr, !llvm.ptr
    %n2 = llvm.icmp "eq" %tx, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %mb, %null : !llvm.ptr
    %n4 = llvm.icmp "eq" %cm, %null : !llvm.ptr
    %bad0 = arith.ori %n2, %n3 : i1
    %bad = arith.ori %bad0, %n4 : i1
    cf.cond_br %bad, ^undo, ^ret(%sh : !llvm.ptr)
  ^undo:
    func.call @shard_free(%sh) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }
  // No receive callback may reach sh any more (its sockets are closed and
  // a grace period passed): the datagrams still queued are freed.
  func.func private @shard_free(%sh: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tx = layout.load %sh, @quic_shard::@txbuf : !llvm.ptr -> !llvm.ptr
    %mb = layout.load %sh, @quic_shard::@mbox : !llvm.ptr -> !llvm.ptr
    func.call @free_if(%tx) : (!llvm.ptr) -> ()
    %ta = layout.load %sh, @quic_shard::@txarea : !llvm.ptr -> !llvm.ptr
    func.call @free_if(%ta) : (!llvm.ptr) -> ()
    %cm = layout.load %sh, @quic_shard::@cids : !llvm.ptr -> !llvm.ptr
    %hascm = llvm.icmp "ne" %cm, %null : !llvm.ptr
    scf.if %hascm {
      func.call @hm_destroy(%cm) : (!llvm.ptr) -> ()
    }
    %hasmb = llvm.icmp "ne" %mb, %null : !llvm.ptr
    scf.if %hasmb {
      %esz = layout.size @quic_mbox_ent
      %ent = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %t = arith.constant true
      scf.while (%go = %t) : (i1) -> () {
        scf.condition(%go)
      } do {
        %r = llvm.call @mpsc_pop(%mb, %ent) : (!llvm.ptr, !llvm.ptr) -> i64
        %got = arith.cmpi eq, %r, %c0 : i64
        scf.if %got {
          %pk = layout.load %ent, @quic_mbox_ent::@pkt : !llvm.ptr -> !llvm.ptr
          llvm.call @pkt_free(%pk) : (!llvm.ptr) -> ()
        }
        scf.yield %got : i1
      }
      llvm.call @mpsc_destroy(%mb) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%sh) : (!llvm.ptr) -> ()
    return
  }

  //===-- connection IDs and routing (QUIC-LB plaintext) --------------===//

  // A new 8-byte connection ID routing to shard idx: config rotation 0,
  // self-described length 7, server ID idx, 6 random nonce octets.
  func.func private @new_cid(%idx: i64, %out: !llvm.ptr) {
    %c6 = arith.constant 6 : i64
    %first = arith.constant 7 : i8
    llvm.store %first, %out : i8, !llvm.ptr
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %b = arith.trunci %idx : i64 to i8
    llvm.store %b, %p1 : i8, !llvm.ptr
    %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @rng_bytes(%p2, %c6) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func @quic_ep_conn_cid(%c: !llvm.ptr, %out: !llvm.ptr) {
    %sh = layout.load %c, @quic_conn::@shard : !llvm.ptr -> !llvm.ptr
    %idx = layout.load %sh, @quic_shard::@index : !llvm.ptr -> i64
    func.call @new_cid(%idx, %out) : (i64, !llvm.ptr) -> ()
    return
  }

  // Shard of a Destination Connection ID among n: its server ID when
  // routable (§4.1), else the ID's hash.
  func.func private @route(%dcid: !llvm.ptr, %dl: i64, %n: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %is8 = arith.cmpi eq, %dl, %c8 : i64
    %sid = scf.if %is8 -> (i64) {
      %b0 = llvm.load %dcid : !llvm.ptr -> i8
      %p1 = llvm.getelementptr %dcid[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %b1 = llvm.load %p1 : !llvm.ptr -> i8
      %v0 = arith.extui %b0 : i8 to i64
      %v1 = arith.extui %b1 : i8 to i64
      %cr = arith.shrui %v0, %c5 : i64
      %c0 = arith.constant 0 : i64
      %cr0 = arith.cmpi eq, %cr, %c0 : i64
      %inr = arith.cmpi ult, %v1, %n : i64
      %ok = arith.andi %cr0, %inr : i1
      %m1 = arith.constant -1 : i64
      %s = arith.select %ok, %v1, %m1 : i64
      scf.yield %s : i64
    } else {
      %m1 = arith.constant -1 : i64
      scf.yield %m1 : i64
    }
    %c0 = arith.constant 0 : i64
    %routable = arith.cmpi sge, %sid, %c0 : i64
    %r = scf.if %routable -> (i64) {
      scf.yield %sid : i64
    } else {
      %h = func.call @fnv1a64(%dcid, %dl) : (!llvm.ptr, i64) -> i64
      %m = func.call @mix64(%h) : (i64) -> i64
      %s = arith.remui %m, %n : i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  //===-- sockets ----------------------------------------------------===//

  // Opens a socket bound to port (0 = ephemeral) in a free slot, owned by
  // shard sh (its datagrams go to sh; closed there) or shared (sh null,
  // datagrams routed by connection ID); the slot index, or -EMFILE /
  // -ENOMEM / the bind error.
  func.func private @open_sock(%ep: !llvm.ptr, %port: i64, %sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %emfile = arith.constant -24 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lk = layout.addr %ep, @quic_endpoint::@sock_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %used = layout.load %ep, @quic_endpoint::@slot_used : !llvm.ptr -> i64
    %slot = scf.for %i = %c0 to %c8 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %b = arith.shli %c1, %i : i64
      %u = arith.andi %used, %b : i64
      %free = arith.cmpi eq, %u, %c0 : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %free, %none : i1
      %f2 = arith.select %take, %i, %f : i64
      scf.yield %f2 : i64
    }
    %full = arith.cmpi slt, %slot, %c0 : i64
    scf.if %full {
    } else {
      %b = arith.shli %c1, %slot : i64
      %u2 = arith.ori %used, %b : i64
      layout.store %u2, %ep, @quic_endpoint::@slot_used : i64, !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    cf.cond_br %full, ^ret(%emfile : i64), ^open
  ^open:
    %s = func.call @udp_open() : () -> !llvm.ptr
    %sn = llvm.icmp "eq" %s, %null : !llvm.ptr
    cf.cond_br %sn, ^release(%enomem : i64), ^bind
  ^bind:
    %qcls = layout.constant @TXC_QUIC
    %qc = func.call @udp_set_class(%s, %qcls) : (!llvm.ptr, i64) -> i64
    %r = func.call @udp_bind(%s, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rb = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %rb, ^unbind, ^ready
  ^unbind:
    func.call @udp_close(%s) : (!llvm.ptr) -> ()
    cf.br ^release(%r : i64)
  ^ready:
    %shared = llvm.icmp "eq" %sh, %null : !llvm.ptr
    func.call @udp_set_dontfrag(%s, %c1) : (!llvm.ptr, i64) -> ()
    %bit = arith.shli %c1, %slot : i64
    scf.if %shared {
      %sm = layout.load %ep, @quic_endpoint::@shared_slots : !llvm.ptr -> i64
      %sm2 = arith.ori %sm, %bit : i64
      layout.store %sm2, %ep, @quic_endpoint::@shared_slots : i64, !llvm.ptr
    } else {
      %om = layout.load %sh, @quic_shard::@own_slots : !llvm.ptr -> i64
      %om2 = arith.ori %om, %bit : i64
      layout.store %om2, %sh, @quic_shard::@own_slots : i64, !llvm.ptr
    }
    %sp = layout.addr %ep, @quic_endpoint::@socks[%slot] : !llvm.ptr
    llvm.store %s, %sp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %z = arith.cmpi eq, %slot, %c0 : i64
    scf.if %z {
      layout.store %s, %ep, @quic_endpoint::@sock0 : !llvm.ptr, !llvm.ptr
    }
    // Datagrams go to rx_cb in the receive task of the CPU each arrives
    // on, from now on.
    %cb = work.fn_addr @rx_cb
    func.call @udp_set_pkt_callback(%s, %cb, %ep) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret(%slot : i64)
  ^release(%e: i64):
    func.call @free_slot(%ep, %slot) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%e : i64)
  ^ret(%v: i64):
    return %v : i64
  }
  func.func private @free_slot(%ep: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %lk = layout.addr %ep, @quic_endpoint::@sock_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %used = layout.load %ep, @quic_endpoint::@slot_used : !llvm.ptr -> i64
    %b = arith.shli %c1, %i : i64
    %nb = arith.xori %b, %m1 : i64
    %u2 = arith.andi %used, %nb : i64
    layout.store %u2, %ep, @quic_endpoint::@slot_used : i64, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return
  }
  // Closes the socket of slot i (on its owner's task, or at stop).
  func.func private @close_sock(%ep: !llvm.ptr, %i: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %s = func.call @sock(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %have = llvm.icmp "ne" %s, %null : !llvm.ptr
    scf.if %have {
      %sp = layout.addr %ep, @quic_endpoint::@socks[%i] : !llvm.ptr
      llvm.store %null, %sp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      func.call @udp_close(%s) : (!llvm.ptr) -> ()
      func.call @free_slot(%ep, %i) : (!llvm.ptr, i64) -> ()
    }
    return
  }
  // Closes shard sh's sockets of a slot mask (slot 0 and the
  // preferred-address socket are shared and never in a connection's mask).
  func.func private @close_mask(%sh: !llvm.ptr, %m: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %mone = arith.constant -1 : i64
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c1 to %c8 step %c1 : i64 {
      %b = arith.shli %c1, %i : i64
      %h = arith.andi %m, %b : i64
      %set = arith.cmpi ne, %h, %c0 : i64
      scf.if %set {
        func.call @close_sock(%ep, %i) : (!llvm.ptr, i64) -> ()
        %om = layout.load %sh, @quic_shard::@own_slots : !llvm.ptr -> i64
        %nb = arith.xori %b, %mone : i64
        %om2 = arith.andi %om, %nb : i64
        layout.store %om2, %sh, @quic_shard::@own_slots : i64, !llvm.ptr
      }
    }
    return
  }

  // Sends one datagram on slot si with ECN codepoint ecn (per datagram,
  // udp_sendto_ecn: shards send on the shared sockets concurrently, with
  // no lock).  The udp_sendto_ecn result | -9 (no socket).
  func.func private @send(%ep: !llvm.ptr, %si: i64, %peer: !llvm.ptr, %port: i64, %buf: !llvm.ptr, %len: i64, %ecn: i64) -> i64 {
    %ebadf = arith.constant -9 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = func.call @sock(%ep, %si) : (!llvm.ptr, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %ebadf : i64
    } else {
      %x = func.call @udp_sendto_ecn(%s, %peer, %port, %buf, %len, %ecn) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Reply to a received datagram's path with ECN Not-ECT.
  func.func private @reply(%ep: !llvm.ptr, %rxi: !llvm.ptr, %buf: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %si = layout.load %rxi, @quic_rxi::@slot : !llvm.ptr -> i64
    %peer = layout.addr %rxi, @quic_rxi::@addr : !llvm.ptr
    %port = layout.load %rxi, @quic_rxi::@port : !llvm.ptr -> i64
    %r = func.call @send(%ep, %si, %peer, %port, %buf, %len, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return
  }

  //===-- configuration ----------------------------------------------===//

  func.func @quic_ep_new(%port: i64, %srv: i64, %cfg: !llvm.ptr, %app: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %size = layout.size @quic_endpoint
    %cent = layout.size @quic_token_cache
    %c16e = arith.constant 16 : i64
    %cache = arith.muli %cent, %c16e : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ep = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %en = llvm.icmp "eq" %ep, %null : !llvm.ptr
    cf.cond_br %en, ^none, ^init
  ^none:
    return %null : !llvm.ptr
  ^init:
    layout.store %srv, %ep, @quic_endpoint::@is_server : i64, !llvm.ptr
    layout.store %cfg, %ep, @quic_endpoint::@tls_cfg : !llvm.ptr, !llvm.ptr
    layout.store %app, %ep, @quic_endpoint::@app : !llvm.ptr, !llvm.ptr
    layout.store %c1, %ep, @quic_endpoint::@nshards : i64, !llvm.ptr
    %w = arith.constant 1048576 : i64
    %sw = arith.constant 262144 : i64
    %ms = arith.constant 100 : i64
    %idle = arith.constant 30000 : i64
    %two = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    layout.store %w, %ep, @quic_endpoint::@conn_window : i64, !llvm.ptr
    layout.store %sw, %ep, @quic_endpoint::@stream_window : i64, !llvm.ptr
    layout.store %ms, %ep, @quic_endpoint::@max_bidi : i64, !llvm.ptr
    layout.store %ms, %ep, @quic_endpoint::@max_uni : i64, !llvm.ptr
    layout.store %idle, %ep, @quic_endpoint::@idle_ms : i64, !llvm.ptr
    layout.store %two, %ep, @quic_endpoint::@retry_policy : i64, !llvm.ptr
    layout.store %m1, %ep, @quic_endpoint::@pref_slot : i64, !llvm.ptr
    layout.store %m1, %ep, @quic_endpoint::@cc_id : i64, !llvm.ptr
    %sh0 = func.call @shard_new(%ep, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %sh0, %ep, @quic_endpoint::@shards[%c0] : !llvm.ptr, !llvm.ptr
    %tc = llvm.call @alloc_zeroed(%cache) : (i64) -> !llvm.ptr
    %sec = func.call @quic_secret_new() : () -> !llvm.ptr
    %nst = arith.constant 17 : i64
    %st = func.call @pcpu_ctr_new(%nst) : (i64) -> !llvm.ptr
    layout.store %tc, %ep, @quic_endpoint::@token_cache : !llvm.ptr, !llvm.ptr
    layout.store %sec, %ep, @quic_endpoint::@secret : !llvm.ptr, !llvm.ptr
    layout.store %st, %ep, @quic_endpoint::@stats : !llvm.ptr, !llvm.ptr
    // A server's NEW_TOKEN tokens are single-use (strike register of
    // net/tls/config.mlir, TLS_STRIKE_BYTES).
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %strike = scf.if %issrv -> (!llvm.ptr) {
      %sb = arith.constant 98304 : i64
      %r = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
      scf.yield %r : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    layout.store %strike, %ep, @quic_endpoint::@token_strike : !llvm.ptr, !llvm.ptr
    %nstr = llvm.icmp "eq" %strike, %null : !llvm.ptr
    %n6 = arith.andi %issrv, %nstr : i1
    %n1 = llvm.icmp "eq" %sh0, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %tc, %null : !llvm.ptr
    %n4 = llvm.icmp "eq" %sec, %null : !llvm.ptr
    %n5 = llvm.icmp "eq" %st, %null : !llvm.ptr
    %b0 = arith.ori %n3, %n4 : i1
    %b1 = arith.ori %b0, %n5 : i1
    %b = arith.ori %b1, %n6 : i1
    %nb = arith.ori %n1, %b : i1
    cf.cond_br %nb, ^fail, ^sock
  ^sock:
    %r = func.call @open_sock(%ep, %port, %null) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %rb = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %rb, ^fail, ^done
  ^done:
    return %ep : !llvm.ptr
  ^fail:
    scf.if %n1 {
    } else {
      func.call @shard_free(%sh0) : (!llvm.ptr) -> ()
    }
    func.call @free_if(%tc) : (!llvm.ptr) -> ()
    func.call @free_if(%strike) : (!llvm.ptr) -> ()
    scf.if %n4 {
    } else {
      func.call @quic_secret_free(%sec) : (!llvm.ptr) -> ()
    }
    scf.if %n5 {
    } else {
      func.call @pcpu_ctr_free(%st) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%ep) : (!llvm.ptr) -> ()
    return %null : !llvm.ptr
  }

  func.func @quic_ep_cfg_lock(%ep: !llvm.ptr) {
    %lk = layout.addr %ep, @quic_endpoint::@cfg_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    return
  }
  func.func @quic_ep_cfg_unlock(%ep: !llvm.ptr) {
    %lk = layout.addr %ep, @quic_endpoint::@cfg_lock : !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return
  }

  // A reference to the endpoint's snapshot of its TLS template for a new
  // connection (released with tls_config_free); null without memory.  The
  // snapshot (tls_config_dup: own key material and 0-RTT context) is
  // taken again only when the template changed (tls_config_gen), so a
  // connection costs one atomic increment instead of a 5008-byte copy of
  // the configuration (ML-DSA private key included) and of its 0-RTT
  // context.
  func.func @quic_ep_tls_cfg(%ep: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @quic_ep_cfg_lock(%ep) : (!llvm.ptr) -> ()
    %tmpl = layout.load %ep, @quic_endpoint::@tls_cfg : !llvm.ptr -> !llvm.ptr
    %gen = func.call @tls_config_gen(%tmpl) : (!llvm.ptr) -> i64
    %snap = layout.load %ep, @quic_endpoint::@tls_snap : !llvm.ptr -> !llvm.ptr
    %sgen = layout.load %ep, @quic_endpoint::@tls_snap_gen : !llvm.ptr -> i64
    %none = llvm.icmp "eq" %snap, %null : !llvm.ptr
    %moved = arith.cmpi ne, %sgen, %gen : i64
    %stale = arith.ori %none, %moved : i1
    %cur = scf.if %stale -> (!llvm.ptr) {
      %fresh = func.call @tls_config_dup(%tmpl) : (!llvm.ptr) -> !llvm.ptr
      %ok = llvm.icmp "ne" %fresh, %null : !llvm.ptr
      scf.if %ok {
        scf.if %none {
        } else {
          func.call @tls_config_free(%snap) : (!llvm.ptr) -> ()
        }
        layout.store %fresh, %ep, @quic_endpoint::@tls_snap : !llvm.ptr, !llvm.ptr
        layout.store %gen, %ep, @quic_endpoint::@tls_snap_gen : i64, !llvm.ptr
      }
      scf.yield %fresh : !llvm.ptr
    } else {
      scf.yield %snap : !llvm.ptr
    }
    %have = llvm.icmp "ne" %cur, %null : !llvm.ptr
    scf.if %have {
      %r = func.call @tls_config_ref(%cur) : (!llvm.ptr) -> !llvm.ptr
    }
    func.call @quic_ep_cfg_unlock(%ep) : (!llvm.ptr) -> ()
    return %cur : !llvm.ptr
  }

  // Full 0-RTT context: the transport limits a resumed connection relies
  // on (RFC 9000 §7.4.1: initial_max_data, the stream window used for the
  // three initial_max_stream_data values, initial_max_streams bidi/uni;
  // RFC 9221 §3: max_datagram_frame_size) followed by the application
  // context, handed to TLS for the tickets
  // (RFC 9001 §4.6.1).  Called with the configuration lock held.
  func.func private @compose_early(%ep: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %en = layout.load %ep, @quic_endpoint::@zrtt_enabled : !llvm.ptr -> i64
    %alen = layout.load %ep, @quic_endpoint::@zrtt_app_len : !llvm.ptr -> i64
    %actx = layout.load %ep, @quic_endpoint::@zrtt_app : !llvm.ptr -> !llvm.ptr
    %tot = arith.addi %alen, %c40 : i64
    %full = llvm.call @alloc(%tot) : (i64) -> !llvm.ptr
    %fn = llvm.icmp "eq" %full, %null : !llvm.ptr
    cf.cond_br %fn, ^oom, ^fill
  ^oom:
    return %enomem : i64
  ^fill:
    %lim = layout.addr %ep, @quic_endpoint::@conn_window : !llvm.ptr
    %m = llvm.call @memcpy(%full, %lim, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %dgp = llvm.getelementptr %full[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %dgm = layout.load %ep, @quic_endpoint::@dgram_max : !llvm.ptr -> i64
    llvm.store %dgm, %dgp {alignment = 1 : i64} : i64, !llvm.ptr
    %tail = llvm.getelementptr %full[40] : (!llvm.ptr) -> !llvm.ptr, i8
    %hasa = arith.cmpi sgt, %alen, %c0 : i64
    scf.if %hasa {
      %m2 = llvm.call @memcpy(%tail, %actx, %alen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %cfg = layout.load %ep, @quic_endpoint::@tls_cfg : !llvm.ptr -> !llvm.ptr
    %r = func.call @tls_config_set_early_data(%cfg, %en, %full, %tot) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %r, %c0 : i64
    cf.cond_br %ok, ^keep, ^bad
  ^bad:
    llvm.call @free(%full) : (!llvm.ptr) -> ()
    return %r : i64
  ^keep:
    // The template now references the new context; the old one goes.
    %old = layout.load %ep, @quic_endpoint::@zrtt_ctx : !llvm.ptr -> !llvm.ptr
    func.call @free_if(%old) : (!llvm.ptr) -> ()
    layout.store %full, %ep, @quic_endpoint::@zrtt_ctx : !llvm.ptr, !llvm.ptr
    layout.store %tot, %ep, @quic_endpoint::@zrtt_ctx_len : i64, !llvm.ptr
    return %c0 : i64
  }
  // compose_early again when tickets carry a context already.
  func.func private @recompose(%ep: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ctx = layout.load %ep, @quic_endpoint::@zrtt_ctx : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %ctx, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = func.call @compose_early(%ep) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @quic_ep_set_limits(%ep: !llvm.ptr, %win: i64, %swin: i64, %bidi: i64, %uni: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %min = arith.constant 4096 : i64
    %max = arith.constant 16777216 : i64
    %einval = arith.constant -22 : i64
    %m1 = arith.subi %swin, %c1 : i64
    %and = arith.andi %swin, %m1 : i64
    %pow2 = arith.cmpi eq, %and, %c0 : i64
    %ge = arith.cmpi sge, %swin, %min : i64
    %le = arith.cmpi sle, %swin, %max : i64
    %wpos = arith.cmpi sgt, %win, %c0 : i64
    %a = arith.andi %pow2, %ge : i1
    %b = arith.andi %a, %le : i1
    %ok0 = arith.andi %b, %wpos : i1
    // Stream limits: the peer's streams open at once must fit the
    // connection's stream table (QUIC_MAX_STREAMS), or a legal stream of
    // the peer would fail the connection.
    %tbl = layout.constant @QUIC_MAX_STREAMS
    %bneg = arith.cmpi slt, %bidi, %c0 : i64
    %uneg = arith.cmpi slt, %uni, %c0 : i64
    %both = arith.addi %bidi, %uni : i64
    %over = arith.cmpi sgt, %both, %tbl : i64
    %s0 = arith.ori %bneg, %uneg : i1
    %sbad = arith.ori %s0, %over : i1
    %t = arith.constant true
    %sok = arith.xori %sbad, %t : i1
    %ok = arith.andi %ok0, %sok : i1
    cf.cond_br %ok, ^set, ^bad
  ^bad:
    return %einval : i64
  ^set:
    func.call @quic_ep_cfg_lock(%ep) : (!llvm.ptr) -> ()
    layout.store %win, %ep, @quic_endpoint::@conn_window : i64, !llvm.ptr
    layout.store %swin, %ep, @quic_endpoint::@stream_window : i64, !llvm.ptr
    layout.store %bidi, %ep, @quic_endpoint::@max_bidi : i64, !llvm.ptr
    layout.store %uni, %ep, @quic_endpoint::@max_uni : i64, !llvm.ptr
    // Tickets must bind the new limits too.
    %r = func.call @recompose(%ep) : (!llvm.ptr) -> i64
    func.call @quic_ep_cfg_unlock(%ep) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @quic_ep_set_early_data(%ep: !llvm.ptr, %en: i64, %ctx: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 4096 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %neg = arith.cmpi slt, %len, %c0 : i64
    %big = arith.cmpi sgt, %len, %max : i64
    %bad = arith.ori %neg, %big : i1
    cf.cond_br %bad, ^inval, ^copy
  ^inval:
    return %einval : i64
  ^copy:
    %sz = arith.maxsi %len, %c1 : i64
    %buf = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %bn = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %bn, ^oom, ^fill
  ^oom:
    return %enomem : i64
  ^fill:
    %has = arith.cmpi sgt, %len, %c0 : i64
    scf.if %has {
      %m = llvm.call @memcpy(%buf, %ctx, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    func.call @quic_ep_cfg_lock(%ep) : (!llvm.ptr) -> ()
    %old = layout.load %ep, @quic_endpoint::@zrtt_app : !llvm.ptr -> !llvm.ptr
    func.call @free_if(%old) : (!llvm.ptr) -> ()
    layout.store %buf, %ep, @quic_endpoint::@zrtt_app : !llvm.ptr, !llvm.ptr
    layout.store %len, %ep, @quic_endpoint::@zrtt_app_len : i64, !llvm.ptr
    %on = arith.cmpi ne, %en, %c0 : i64
    %env = arith.extui %on : i1 to i64
    layout.store %env, %ep, @quic_endpoint::@zrtt_enabled : i64, !llvm.ptr
    %r = func.call @compose_early(%ep) : (!llvm.ptr) -> i64
    func.call @quic_ep_cfg_unlock(%ep) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @quic_ep_set_cc(%ep: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %n = layout.constant @CC_COUNT
    %ge = arith.cmpi sge, %id, %m1 : i64
    %lt = arith.cmpi slt, %id, %n : i64
    %ok = arith.andi %ge, %lt : i1
    %r = scf.if %ok -> (i64) {
      layout.store %id, %ep, @quic_endpoint::@cc_id : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @quic_ep_set_idle(%ep: !llvm.ptr, %ms: i64) {
    layout.store %ms, %ep, @quic_endpoint::@idle_ms : i64, !llvm.ptr
    return
  }

  func.func @quic_ep_set_drop(%ep: !llvm.ptr, %n: i64) {
    layout.store %n, %ep, @quic_endpoint::@drop_every : i64, !llvm.ptr
    return
  }

  func.func @quic_ep_set_retry(%ep: !llvm.ptr, %mode: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %lo = arith.cmpi slt, %mode, %c0 : i64
    %hi = arith.cmpi sgt, %mode, %c2 : i64
    %bad = arith.ori %lo, %hi : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      layout.store %mode, %ep, @quic_endpoint::@retry_policy : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @quic_ep_set_preferred(%ep: !llvm.ptr, %port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %srv = layout.load %ep, @quic_endpoint::@is_server : !llvm.ptr -> i64
    %cur = layout.load %ep, @quic_endpoint::@pref_slot : !llvm.ptr -> i64
    %notsrv = arith.cmpi eq, %srv, %c0 : i64
    %p0 = arith.cmpi slt, %port, %c1 : i64
    %p1 = arith.cmpi sgt, %port, %max : i64
    %pb = arith.ori %p0, %p1 : i1
    %bad = arith.ori %notsrv, %pb : i1
    cf.cond_br %bad, ^inval, ^busy_q
  ^inval:
    return %einval : i64
  ^busy_q:
    %have = arith.cmpi sge, %cur, %c0 : i64
    %st = layout.load %ep, @quic_endpoint::@started : !llvm.ptr -> i64
    %run = arith.cmpi ne, %st, %c0 : i64
    %busy = arith.ori %have, %run : i1
    cf.cond_br %busy, ^isbusy, ^open
  ^isbusy:
    return %ebusy : i64
  ^open:
    %i = func.call @open_sock(%ep, %port, %null) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %i, %c0 : i64
    scf.if %ok {
      layout.store %i, %ep, @quic_endpoint::@pref_slot : i64, !llvm.ptr
      layout.store %port, %ep, @quic_endpoint::@pref_port : i64, !llvm.ptr
    }
    %r = arith.select %ok, %c0, %i : i64
    return %r : i64
  }

  func.func @quic_ep_set_datagram(%ep: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %lim = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %neg = arith.cmpi slt, %max, %c0 : i64
    %big = arith.cmpi sgt, %max, %lim : i64
    %bad = arith.ori %neg, %big : i1
    cf.cond_br %bad, ^inval, ^set
  ^inval:
    return %einval : i64
  ^set:
    func.call @quic_ep_cfg_lock(%ep) : (!llvm.ptr) -> ()
    layout.store %max, %ep, @quic_endpoint::@dgram_max : i64, !llvm.ptr
    // Tickets bind it too (RFC 9221 §3: a server accepting 0-RTT must not
    // lower it).
    %r = func.call @recompose(%ep) : (!llvm.ptr) -> i64
    func.call @quic_ep_cfg_unlock(%ep) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @quic_ep_port(%ep: !llvm.ptr) -> i64 {
    %s = layout.load %ep, @quic_endpoint::@sock0 : !llvm.ptr -> !llvm.ptr
    %p = func.call @udp_local_port(%s) : (!llvm.ptr) -> i64
    return %p : i64
  }

  func.func @quic_ep_stat(%ep: !llvm.ptr, %k: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %einval = arith.constant -22 : i64
    %isn = arith.cmpi eq, %k, %c16 : i64
    %ok0 = arith.cmpi ult, %k, %c16 : i64
    %pm = arith.cmpi eq, %k, %c17 : i64
    %ok = arith.ori %ok0, %pm : i1
    cf.cond_br %isn, ^shards, ^stat
  ^shards:
    %n = func.call @nshards(%ep) : (!llvm.ptr) -> i64
    return %n : i64
  ^stat:
    cf.cond_br %ok, ^load, ^bad
  ^load:
    // Counter 16 holds stat 17 (16 is the shard count).
    %ci = arith.select %pm, %c16, %k : i64
    %v = func.call @ep_stat_sum(%ep, %ci) : (!llvm.ptr, i64) -> i64
    return %v : i64
  ^bad:
    return %einval : i64
  }

  // Relaxed read of an i64 another shard writes.
  func.func private @peek(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @quic_ep_shard_stat(%ep: !llvm.ptr, %i: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %n = func.call @nshards(%ep) : (!llvm.ptr) -> i64
    %okc = arith.cmpi ult, %i, %n : i64
    cf.cond_br %okc, ^which, ^ret(%einval : i64)
  ^which:
    %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %p = layout.addr %sh, @quic_shard::@nconns : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 1 {
      %p = layout.addr %sh, @quic_shard::@placed : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 2 {
      %p = layout.addr %sh, @quic_shard::@dgrams : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 3 {
      %p = layout.addr %sh, @quic_shard::@handed : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 4 {
      %p = layout.addr %sh, @quic_shard::@cpu : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 5 {
      %p = layout.addr %sh, @quic_shard::@polls : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 6 {
      %p = layout.addr %sh, @quic_shard::@mbox_drops : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 7 {
      %p = layout.addr %sh, @quic_shard::@last_cpu : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    default {
      scf.yield %einval : i64
    }
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @quic_ep_secret(%ep: !llvm.ptr) -> !llvm.ptr {
    %s = layout.load %ep, @quic_endpoint::@secret : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func @quic_ep_reset_token(%ep: !llvm.ptr, %cid: !llvm.ptr, %len: i64, %out: !llvm.ptr) {
    %sec = func.call @quic_ep_secret(%ep) : (!llvm.ptr) -> !llvm.ptr
    func.call @quic_reset_token(%sec, %cid, %len, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    return
  }

  // NEW_TOKEN token for a client at addr (§8.1.3).
  func.func @quic_ep_new_token(%ep: !llvm.ptr, %addr: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sec = func.call @quic_ep_secret(%ep) : (!llvm.ptr) -> !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %n = func.call @quic_token_seal(%sec, %c1, %addr, %c0, %null, %c0, %null, %c0, %now, %out, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %n : i64
  }

  //===-- client token cache (@tc_lock) -------------------------------===//

  func.func private @cache_ent(%ep: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %esz = layout.size @quic_token_cache
    %t = layout.load %ep, @quic_endpoint::@token_cache : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %i, %esz : i64
    %e = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }
  // Entry index for (addr, port), or -1.
  func.func private @cache_find(%ep: !llvm.ptr, %addr: !llvm.ptr, %port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %n = arith.constant 16 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %e = func.call @cache_ent(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %used = layout.load %e, @quic_token_cache::@used : !llvm.ptr -> i64
      %u = arith.cmpi ne, %used, %c0 : i64
      %p = layout.load %e, @quic_token_cache::@port : !llvm.ptr -> i64
      %pm = arith.cmpi eq, %p, %port : i64
      %a = layout.addr %e, @quic_token_cache::@addr : !llvm.ptr
      %am0 = llvm.call @memcmp(%a, %addr, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %am = arith.cmpi eq, %am0, %z : i32
      %m0 = arith.andi %u, %pm : i1
      %m = arith.andi %m0, %am : i1
      %none = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %m, %none : i1
      %f2 = arith.select %take, %i, %f : i64
      scf.yield %f2 : i64
    }
    return %r : i64
  }

  func.func @quic_ep_token_store(%ep: !llvm.ptr, %addr: !llvm.ptr, %port: i64, %tok: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %n = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %fits0 = arith.cmpi sle, %len, %c128 : i64
    %pos = arith.cmpi sgt, %len, %c0 : i64
    %fits = arith.andi %fits0, %pos : i1
    scf.if %fits {
      %rnd = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.call @rng_bytes(%rnd, %c8) : (!llvm.ptr, i64) -> ()
      %rv0 = llvm.load %rnd : !llvm.ptr -> i64
      %c15 = arith.constant 15 : i64
      %rv = arith.andi %rv0, %c15 : i64
      %lk = layout.addr %ep, @quic_endpoint::@tc_lock : !llvm.ptr
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %hit = func.call @cache_find(%ep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %free = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
        %e = func.call @cache_ent(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %used = layout.load %e, @quic_token_cache::@used : !llvm.ptr -> i64
        %u = arith.cmpi eq, %used, %c0 : i64
        %none = arith.cmpi slt, %f, %c0 : i64
        %take = arith.andi %u, %none : i1
        %f2 = arith.select %take, %i, %f : i64
        scf.yield %f2 : i64
      }
      // Replace the server's entry, else a free one, else a random one.
      %havehit = arith.cmpi sge, %hit, %c0 : i64
      %havefree = arith.cmpi sge, %free, %c0 : i64
      %i1 = arith.select %havefree, %free, %rv : i64
      %idx = arith.select %havehit, %hit, %i1 : i64
      %e = func.call @cache_ent(%ep, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %c1, %e, @quic_token_cache::@used : i64, !llvm.ptr
      %a = layout.addr %e, @quic_token_cache::@addr : !llvm.ptr
      %m = llvm.call @memcpy(%a, %addr, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %port, %e, @quic_token_cache::@port : i64, !llvm.ptr
      layout.store %len, %e, @quic_token_cache::@len : i64, !llvm.ptr
      %t = layout.addr %e, @quic_token_cache::@token : !llvm.ptr
      %m2 = llvm.call @memcpy(%t, %tok, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    }
    return
  }

  // Takes the cached NEW_TOKEN token for (addr, port) into conn.
  func.func private @use_token(%ep: !llvm.ptr, %c: !llvm.ptr, %addr: !llvm.ptr, %port: i64) {
    %c0 = arith.constant 0 : i64
    %lk = layout.addr %ep, @quic_endpoint::@tc_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %i = func.call @cache_find(%ep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %hit = arith.cmpi sge, %i, %c0 : i64
    scf.if %hit {
      %e = func.call @cache_ent(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %len = layout.load %e, @quic_token_cache::@len : !llvm.ptr -> i64
      %t = layout.addr %e, @quic_token_cache::@token : !llvm.ptr
      %r = func.call @qc_set_token(%c, %t, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      // Tokens are used once (§8.1.3).
      layout.store %c0, %e, @quic_token_cache::@used : i64, !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return
  }

  //===-- transmission -----------------------------------------------===//

  // Sends every datagram the connection has ready (at most 64), each to
  // the path the connection chose for it.
  // Sends one built datagram (txd: its path) unless the loss injection
  // (quic_ep_set_drop) takes it; counts it.
  func.func private @send_dgram(%ep: !llvm.ptr, %txd: !llvm.ptr, %tx: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %peer = layout.addr %txd, @quic_txd::@addr : !llvm.ptr
    // The loss-injection hook (quic_ep_set_drop) counts offered datagrams
    // on the endpoint-wide counter only while it is on: without it no
    // shard touches that shared cache line per datagram.
    %every = layout.load %ep, @quic_endpoint::@drop_every : !llvm.ptr -> i64
    %on = arith.cmpi sgt, %every, %c0 : i64
    %drop = scf.if %on -> (i1) {
      %offp = layout.addr %ep, @quic_endpoint::@offered : !llvm.ptr
      %prev = llvm.atomicrmw add %offp, %c1 monotonic : !llvm.ptr, i64
      %cnt = arith.addi %prev, %c1 : i64
      %rem = arith.remui %cnt, %every : i64
      %hit = arith.cmpi eq, %rem, %c0 : i64
      scf.yield %hit : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.if %drop {
      func.call @quic_ep_count(%ep, %c2) : (!llvm.ptr, i64) -> ()
    } else {
      %si = layout.load %txd, @quic_txd::@slot : !llvm.ptr -> i64
      %ecn = layout.load %txd, @quic_txd::@ecn : !llvm.ptr -> i64
      %port = layout.load %txd, @quic_txd::@port : !llvm.ptr -> i64
      %r = func.call @send(%ep, %si, %peer, %port, %tx, %len, %ecn) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %ebadf = arith.constant -9 : i64
      %nosock = arith.cmpi eq, %r, %ebadf : i64
      %k = arith.select %nosock, %c2, %c1 : i64
      func.call @quic_ep_count(%ep, %k) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Up to 64 datagrams of connection c, in two phases (A8): every
  // datagram is built (frames, packet numbers, recovery records) serially
  // with its 1-RTT packet left unsealed in the seal queue, then the queue
  // is sealed as AEAD batches (quic_sealq_flush: inline multi-buffer,
  // parallel tasks or the device by crypto/offload.mlir's cost model) and
  // header-protected, and the datagrams go out in order.  The first
  // datagram of a group uses the shard's buffer, the others the shard's
  // flush area (@txarea, 134 KiB, allocated on its first flush).  A key update due while packets are queued (qc_build_datagram
  // -11) seals and sends those first.
  func.func private @flush(%sh: !llvm.ptr, %c: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %max = layout.constant @QUIC_SEALQ_MAX
    %eagain = arith.constant -11 : i64
    %cap = layout.constant @QUIC_DGRAM_BYTES
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %tx = layout.load %sh, @quic_shard::@txbuf : !llvm.ptr -> !llvm.ptr
    %qsz = layout.size @quic_sealq
    %tsz = layout.size @quic_txd
    // Area: seal queue, 64 path records, 64 lengths, 63 datagram buffers.
    %txds = arith.muli %max, %tsz : i64
    %lensz = arith.muli %max, %c8 : i64
    %maxm1 = arith.subi %max, %c1 : i64
    %bufs = arith.muli %maxm1, %cap : i64
    %a0 = arith.addi %qsz, %txds : i64
    %a1 = arith.addi %a0, %lensz : i64
    %asz = arith.addi %a1, %bufs : i64
    %have = layout.load %sh, @quic_shard::@txarea : !llvm.ptr -> !llvm.ptr
    %fresh = llvm.icmp "eq" %have, %null : !llvm.ptr
    %area = scf.if %fresh -> (!llvm.ptr) {
      %x = llvm.call @alloc(%asz) : (i64) -> !llvm.ptr
      layout.store %x, %sh, @quic_shard::@txarea : !llvm.ptr, !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %have : !llvm.ptr
    }
    %oom = llvm.icmp "eq" %area, %null : !llvm.ptr
    scf.if %oom {
      // Out of memory: one datagram at a time, sealed as it is built.
      %txsz = layout.size @quic_txd
      %txd = llvm.alloca %txsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %n = scf.while (%i = %c0, %go = %t) : (i64, i1) -> i64 {
        %more = arith.cmpi slt, %i, %max : i64
        %g = arith.andi %more, %go : i1
        scf.condition(%g) %i : i64
      } do {
      ^bb0(%i: i64):
        %len = func.call @qc_build_datagram(%c, %tx, %cap, %now, %txd, %null) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %some = arith.cmpi sgt, %len, %c0 : i64
        scf.if %some {
          func.call @send_dgram(%ep, %txd, %tx, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        }
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %some : i64, i1
      }
    } else {
      layout.store %c0, %area, @quic_sealq::@n : i64, !llvm.ptr
      %txda = llvm.getelementptr %area[%qsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lena = llvm.getelementptr %txda[%txds] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bufa = llvm.getelementptr %lena[%lensz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      // (slot in the current group, datagrams built in all, go on)
      %r:3 = scf.while (%k = %c0, %tot = %c0, %go = %t) : (i64, i64, i1) -> (i64, i64, i1) {
        %more = arith.cmpi slt, %tot, %max : i64
        %g = arith.andi %more, %go : i1
        scf.condition(%g) %k, %tot, %go : i64, i64, i1
      } do {
      ^bb0(%k: i64, %tot: i64, %go0: i1):
        %first = arith.cmpi eq, %k, %c0 : i64
        %bo0 = arith.subi %k, %c1 : i64
        %bo = arith.muli %bo0, %cap : i64
        %bi = llvm.getelementptr %bufa[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %buf = llvm.select %first, %tx, %bi : i1, !llvm.ptr
        %to = arith.muli %k, %tsz : i64
        %txd = llvm.getelementptr %txda[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %len = func.call @qc_build_datagram(%c, %buf, %cap, %now, %txd, %area) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %wait = arith.cmpi eq, %len, %eagain : i64
        %some = arith.cmpi sgt, %len, %c0 : i64
        scf.if %wait {
          func.call @flush_out(%ep, %area, %tx, %bufa, %txda, %lena, %k) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        }
        scf.if %some {
          %lp = llvm.getelementptr %lena[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %len, %lp : i64, !llvm.ptr
        }
        %k1 = arith.addi %k, %c1 : i64
        %kb = arith.select %some, %k1, %k : i64
        %kn = arith.select %wait, %c0, %kb : i64
        %t1 = arith.addi %tot, %c1 : i64
        %tn = arith.select %some, %t1, %tot : i64
        %cont = arith.ori %some, %wait : i1
        scf.yield %kn, %tn, %cont : i64, i64, i1
      }
      func.call @flush_out(%ep, %area, %tx, %bufa, %txda, %lena, %r#0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  // Seals the queue q and sends datagrams 0..n of the group in order
  // (datagram 0 in the shard buffer tx, k >= 1 at bufs + (k - 1) * cap;
  // path records at txds, lengths at lens).
  func.func private @flush_out(%ep: !llvm.ptr, %q: !llvm.ptr, %tx: !llvm.ptr, %bufs: !llvm.ptr, %txds: !llvm.ptr, %lens: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = layout.constant @QUIC_DGRAM_BYTES
    %tsz = layout.size @quic_txd
    %sr = func.call @quic_sealq_flush(%q) : (!llvm.ptr) -> i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %first = arith.cmpi eq, %k, %c0 : i64
      %bo0 = arith.subi %k, %c1 : i64
      %bo = arith.muli %bo0, %cap : i64
      %bi = llvm.getelementptr %bufs[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %buf = llvm.select %first, %tx, %bi : i1, !llvm.ptr
      %to = arith.muli %k, %tsz : i64
      %txd = llvm.getelementptr %txds[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %len = llvm.load %lp : !llvm.ptr -> i64
      func.call @send_dgram(%ep, %txd, %buf, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- the shard's connections --------------------------------------===//

  // The shard's connection of a Destination Connection ID: one of our
  // 8-byte IDs through the shard's map (net/quic/conn_paths.mlir), O(1)
  // expected; otherwise, for a long header only, a connection whose
  // client-chosen original DCID it is (a client's Initial and 0-RTT
  // packets before it switches to our ID), by a scan of the shard's
  // connections.  A short header always carries one of our IDs (§7.2).
  func.func private @find(%sh: !llvm.ptr, %cid: !llvm.ptr, %len: i64, %long: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %is8 = arith.cmpi eq, %len, %c8 : i64
    %mapped = scf.if %is8 -> (!llvm.ptr) {
      %map = layout.load %sh, @quic_shard::@cids : !llvm.ptr -> !llvm.ptr
      %k = llvm.load %cid {alignment = 1 : i64} : !llvm.ptr -> i64
      %vp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %h = func.call @hm_get(%map, %k, %vp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %hit = arith.cmpi ne, %h, %c0 : i64
      %v = llvm.load %vp : !llvm.ptr -> i64
      %vc = llvm.inttoptr %v : i64 to !llvm.ptr
      %r = llvm.select %hit, %vc, %null : i1, !llvm.ptr
      scf.yield %r : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %miss = llvm.icmp "eq" %mapped, %null : !llvm.ptr
    %scan = arith.andi %miss, %long : i1
    %res = scf.if %scan -> (!llvm.ptr) {
      %o = func.call @find_odcid(%sh, %cid, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %o : !llvm.ptr
    } else {
      scf.yield %mapped : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  func.func private @find_odcid(%sh: !llvm.ptr, %cid: !llvm.ptr, %len: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %sh, @quic_shard::@conns : !llvm.ptr -> !llvm.ptr
    %r:2 = scf.while (%c = %head, %found = %null) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      %got0 = llvm.icmp "eq" %found, %null : !llvm.ptr
      %go = arith.andi %more, %got0 : i1
      scf.condition(%go) %c, %found : !llvm.ptr, !llvm.ptr
    } do {
    ^bb0(%c: !llvm.ptr, %found: !llvm.ptr):
      %m = func.call @qc_match_odcid(%c, %cid, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %f2 = llvm.select %m, %c, %found : i1, !llvm.ptr
      %next = layout.load %c, @quic_conn::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %next, %f2 : !llvm.ptr, !llvm.ptr
    }
    return %r#1 : !llvm.ptr
  }

  // Links c into the shard's list and its IDs into the shard's map; a
  // connection whose IDs cannot enter the map (out of memory) closes with
  // INTERNAL_ERROR.
  func.func private @link(%sh: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %map = layout.load %sh, @quic_shard::@cids : !llvm.ptr -> !llvm.ptr
    %lr = func.call @qc_cids_link(%c, %map) : (!llvm.ptr, !llvm.ptr) -> i64
    %lbad = arith.cmpi ne, %lr, %c0 : i64
    scf.if %lbad {
      func.call @qc_fail(%c, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    %head = layout.load %sh, @quic_shard::@conns : !llvm.ptr -> !llvm.ptr
    layout.store %head, %c, @quic_conn::@next : !llvm.ptr, !llvm.ptr
    layout.store %c, %sh, @quic_shard::@conns : !llvm.ptr, !llvm.ptr
    func.call @shard_count(%sh, %c1) : (!llvm.ptr, i64) -> ()
    %pp = layout.addr %sh, @quic_shard::@placed : !llvm.ptr
    func.call @bump(%pp, %c1) : (!llvm.ptr, i64) -> ()
    return
  }

  // A stateless reset for one of the shard's connections (§10.3.1): true
  // when a connection recognised one of its peer's tokens in the datagram.
  func.func private @reset_lookup(%sh: !llvm.ptr, %data: !llvm.ptr, %n: i64) -> i1 {
    %f = arith.constant false
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %sh, @quic_shard::@conns : !llvm.ptr -> !llvm.ptr
    %r:2 = scf.while (%c = %head, %hit = %f) : (!llvm.ptr, i1) -> (!llvm.ptr, i1) {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      %nohit = arith.xori %hit, %t : i1
      %go = arith.andi %more, %nohit : i1
      scf.condition(%go) %c, %hit : !llvm.ptr, i1
    } do {
    ^bb0(%c: !llvm.ptr, %hit: i1):
      %m = func.call @qc_reset_check(%c, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %next = layout.load %c, @quic_conn::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %next, %m : !llvm.ptr, i1
    }
    return %r#1 : i1
  }

  // Stateless reset in answer to a short-header datagram for an unknown
  // connection ID (§10.3), within the endpoint-wide rate limit.
  func.func private @send_reset(%sh: !llvm.ptr, %dcid: !llvm.ptr, %dl: i64, %n: i64, %rxi: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c32 = arith.constant 32 : i64
    %win = arith.constant 100000000 : i64
    %cap = layout.constant @QUIC_DGRAM_BYTES
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %lk = layout.addr %ep, @quic_endpoint::@reset_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %start = layout.load %ep, @quic_endpoint::@reset_window : !llvm.ptr -> i64
    %age = arith.subi %now, %start : i64
    %new = arith.cmpi sge, %age, %win : i64
    scf.if %new {
      layout.store %now, %ep, @quic_endpoint::@reset_window : i64, !llvm.ptr
      layout.store %c0, %ep, @quic_endpoint::@resets_in_window : i64, !llvm.ptr
    }
    %cnt = layout.load %ep, @quic_endpoint::@resets_in_window : !llvm.ptr -> i64
    %room = arith.cmpi slt, %cnt, %c32 : i64
    %cnt1 = arith.addi %cnt, %c1 : i64
    %cnt2 = arith.select %room, %cnt1, %cnt : i64
    layout.store %cnt2, %ep, @quic_endpoint::@resets_in_window : i64, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    scf.if %room {
      %tx = layout.load %sh, @quic_shard::@txbuf : !llvm.ptr -> !llvm.ptr
      %sec = func.call @quic_ep_secret(%ep) : (!llvm.ptr) -> !llvm.ptr
      %len = func.call @quic_stateless_reset(%sec, %dcid, %dl, %n, %tx, %cap) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %some = arith.cmpi sgt, %len, %c0 : i64
      scf.if %some {
        func.call @reply(%ep, %rxi, %tx, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @quic_ep_count(%ep, %c9) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Handshakes in progress over all shards (each publishes its own).
  func.func private @handshaking(%ep: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = func.call @nshards(%ep) : (!llvm.ptr) -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %p = layout.addr %sh, @quic_shard::@handshaking : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      %k2 = arith.addi %k, %v : i64
      scf.yield %k2 : i64
    }
    return %r : i64
  }

  // Retry (§8.1.2, §17.2.5) for a client Initial: a token bound to the
  // client's address and port carrying the original Destination
  // Connection ID and a fresh Source Connection ID routing to this shard.
  func.func private @send_retry(%sh: !llvm.ptr, %hdr: !llvm.ptr, %rxi: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %tcap = arith.constant 160 : i64
    %cap = layout.constant @QUIC_DGRAM_BYTES
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %idx = layout.load %sh, @quic_shard::@index : !llvm.ptr -> i64
    %dcid = layout.load %hdr, @quic_hdr::@dcid : !llvm.ptr -> !llvm.ptr
    %dl = layout.load %hdr, @quic_hdr::@dcid_len : !llvm.ptr -> i64
    %scid = layout.load %hdr, @quic_hdr::@scid : !llvm.ptr -> !llvm.ptr
    %sl = layout.load %hdr, @quic_hdr::@scid_len : !llvm.ptr -> i64
    %rscid = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    func.call @new_cid(%idx, %rscid) : (i64, !llvm.ptr) -> ()
    %tok = llvm.alloca %tcap x i8 : (i64) -> !llvm.ptr
    %sec = func.call @quic_ep_secret(%ep) : (!llvm.ptr) -> !llvm.ptr
    %peer = layout.addr %rxi, @quic_rxi::@addr : !llvm.ptr
    %port = layout.load %rxi, @quic_rxi::@port : !llvm.ptr -> i64
    %tl = func.call @quic_token_seal(%sec, %c0, %peer, %port, %dcid, %dl, %rscid, %c8, %now, %tok, %tcap) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %tok_ok = arith.cmpi sgt, %tl, %c0 : i64
    scf.if %tok_ok {
      %tx = layout.load %sh, @quic_shard::@txbuf : !llvm.ptr -> !llvm.ptr
      %len = func.call @quic_write_retry(%tx, %cap, %scid, %sl, %rscid, %c8, %tok, %tl, %dcid, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sgt, %len, %c0 : i64
      scf.if %ok {
        func.call @reply(%ep, %rxi, %tx, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @quic_ep_count(%ep, %c5) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // A new server connection from a client Initial (address validation
  // and Retry, §8.1); null when none was created.
  func.func private @accept(%sh: !llvm.ptr, %hdr: !llvm.ptr, %rxi: !llvm.ptr, %now: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %m1 = arith.constant -1 : i64
    %true0 = arith.constant true
    %retry_life = arith.constant 10000000000 : i64
    %new_life = arith.constant 86400000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %dcid = layout.load %hdr, @quic_hdr::@dcid : !llvm.ptr -> !llvm.ptr
    %dl = layout.load %hdr, @quic_hdr::@dcid_len : !llvm.ptr -> i64
    %scid = layout.load %hdr, @quic_hdr::@scid : !llvm.ptr -> !llvm.ptr
    %sl = layout.load %hdr, @quic_hdr::@scid_len : !llvm.ptr -> i64
    %tok = layout.load %hdr, @quic_hdr::@token : !llvm.ptr -> !llvm.ptr
    %tl = layout.load %hdr, @quic_hdr::@token_len : !llvm.ptr -> i64
    %isz = layout.size @quic_token_info
    %info = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %m1, %info, @quic_token_info::@kind : i64, !llvm.ptr
    %peer = layout.addr %rxi, @quic_rxi::@addr : !llvm.ptr
    %port = layout.load %rxi, @quic_rxi::@port : !llvm.ptr -> i64
    %hastok = arith.cmpi sgt, %tl, %c0 : i64
    %kind = scf.if %hastok -> (i64) {
      %sec = func.call @quic_ep_secret(%ep) : (!llvm.ptr) -> !llvm.ptr
      %k = func.call @quic_token_open(%sec, %tok, %tl, %peer, %port, %now, %retry_life, %new_life, %info) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %m1 : i64
    }
    // A Retry token must name the connection ID the client now uses.
    %isretry = arith.cmpi eq, %kind, %c0 : i64
    %rl = layout.load %info, @quic_token_info::@rl : !llvm.ptr -> i64
    %rs = layout.addr %info, @quic_token_info::@rscid : !llvm.ptr
    %rlm = arith.cmpi eq, %rl, %dl : i64
    %rlm2 = arith.andi %rlm, %isretry : i1
    %rsm = scf.if %rlm2 -> (i1) {
      %x = llvm.call @memcmp(%rs, %dcid, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %e = arith.cmpi eq, %x, %z : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %retry_ok = arith.andi %isretry, %rsm : i1
    // A NEW_TOKEN token validates once (§8.1.4: not accepted multiple
    // times): its first 16 bytes (random nonce, ciphertext) are its id in
    // the endpoint's strike register until it expires; a second use, or a
    // full register window, leaves it unused (address not validated).
    %isnew0 = arith.cmpi eq, %kind, %c1 : i64
    %isnew = scf.if %isnew0 -> (i1) {
      %reg = layout.load %ep, @quic_endpoint::@token_strike : !llvm.ptr -> !llvm.ptr
      %issued = layout.load %info, @quic_token_info::@issued : !llvm.ptr -> i64
      %expiry = arith.addi %issued, %new_life : i64
      %su = func.call @tls_strike_use(%reg, %tok, %expiry, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %first = arith.cmpi eq, %su, %c0 : i64
      scf.yield %first : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %valid = arith.ori %retry_ok, %isnew : i1
    // Retry tokens that fail validation (expired, other address, other
    // connection ID) close the connection with INVALID_TOKEN (§8.1.3);
    // other unusable tokens are ignored.
    %tkind = layout.load %info, @quic_token_info::@kind : !llvm.ptr -> i64
    %wasretry = arith.cmpi eq, %tkind, %c0 : i64
    %notvalid = arith.xori %valid, %true0 : i1
    %badretry = arith.andi %wasretry, %notvalid : i1
    %badany = arith.andi %hastok, %notvalid : i1
    scf.if %badany {
      func.call @quic_ep_count(%ep, %c8) : (!llvm.ptr, i64) -> ()
    }
    scf.if %retry_ok {
      func.call @quic_ep_count(%ep, %c6) : (!llvm.ptr, i64) -> ()
    }
    scf.if %isnew {
      func.call @quic_ep_count(%ep, %c7) : (!llvm.ptr, i64) -> ()
    }
    %policy = layout.load %ep, @quic_endpoint::@retry_policy : !llvm.ptr -> i64
    %always = arith.cmpi eq, %policy, %c1 : i64
    %onload = arith.cmpi eq, %policy, %c2 : i64
    %hsn = func.call @handshaking(%ep) : (!llvm.ptr) -> i64
    %conns = func.call @ep_stat_sum(%ep, %c3) : (!llvm.ptr, i64) -> i64
    %h16 = arith.cmpi sge, %hsn, %c16 : i64
    %c48l = arith.cmpi sge, %conns, %c48 : i64
    %loaded0 = arith.ori %h16, %c48l : i1
    %loaded = arith.andi %onload, %loaded0 : i1
    %want = arith.ori %always, %loaded : i1
    %noretry = arith.xori %badretry, %true0 : i1
    %r0 = arith.andi %want, %notvalid : i1
    %doretry = arith.andi %r0, %noretry : i1
    cf.cond_br %doretry, ^retry, ^create
  ^retry:
    func.call @send_retry(%sh, %hdr, %rxi, %now) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return %null : !llvm.ptr
  ^create:
    %ti = llvm.select %valid, %info, %null : i1, !llvm.ptr
    %nc = func.call @qc_new(%sh, %c1, %rxi, %dcid, %dl, %scid, %sl, %ti) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %ncn = llvm.icmp "eq" %nc, %null : !llvm.ptr
    cf.cond_br %ncn, ^none, ^linknew
  ^none:
    return %null : !llvm.ptr
  ^linknew:
    func.call @link(%sh, %nc) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.if %badretry {
      %invalid_token = arith.constant 11 : i64
      func.call @qc_fail(%nc, %invalid_token, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    return %nc : !llvm.ptr
  }

  // A short-header datagram no connection of this shard knows (§10.3.1):
  // this shard's peers' reset tokens, then the next shard's (hops shards
  // have looked already; the packet itself moves on), the last one
  // answering with our own reset.  True when the packet was passed on.
  func.func private @unknown_short(%sh: !llvm.ptr, %ent: !llvm.ptr, %dcid: !llvm.ptr, %dl: i64, %now: i64, %hops: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %false = arith.constant false
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %data = layout.load %ent, @quic_mbox_ent::@data : !llvm.ptr -> !llvm.ptr
    %rxi = layout.addr %ent, @quic_mbox_ent::@rxi : !llvm.ptr
    %n = layout.load %rxi, @quic_rxi::@len : !llvm.ptr -> i64
    %was = func.call @reset_lookup(%sh, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    cf.cond_br %was, ^reset_in, ^next
  ^reset_in:
    func.call @quic_ep_count(%ep, %c10) : (!llvm.ptr, i64) -> ()
    return %false : i1
  ^next:
    %ns = func.call @nshards(%ep) : (!llvm.ptr) -> i64
    %h1 = arith.addi %hops, %c1 : i64
    %more = arith.cmpi slt, %h1, %ns : i64
    cf.cond_br %more, ^relay, ^reset_out
  ^relay:
    %idx = layout.load %sh, @quic_shard::@index : !llvm.ptr -> i64
    %i1 = arith.addi %idx, %c1 : i64
    %to = arith.remui %i1, %ns : i64
    %dst = func.call @shard(%ep, %to) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %c1, %ent, @quic_mbox_ent::@kind : i64, !llvm.ptr
    layout.store %h1, %ent, @quic_mbox_ent::@hops : i64, !llvm.ptr
    %moved = func.call @mbox_put(%dst, %ent) : (!llvm.ptr, !llvm.ptr) -> i1
    return %moved : i1
  ^reset_out:
    func.call @send_reset(%sh, %dcid, %dl, %n, %rxi, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
    return %false : i1
  }

  // One received datagram on this shard (mailbox entry ent: its packet,
  // payload and path).  True when the packet was passed on to another
  // shard (else the caller frees it).
  func.func private @datagram(%sh: !llvm.ptr, %ent: !llvm.ptr, %now: i64) -> i1 {
    %false = arith.constant false
    %data = layout.load %ent, @quic_mbox_ent::@data : !llvm.ptr -> !llvm.ptr
    %rxi = layout.addr %ent, @quic_mbox_ent::@rxi : !llvm.ptr
    %n = layout.load %rxi, @quic_rxi::@len : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %c1200 = arith.constant 1200 : i64
    %m2 = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hsz = layout.size @quic_hdr
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %dgp = layout.addr %sh, @quic_shard::@dgrams : !llvm.ptr
    func.call @bump(%dgp, %c1) : (!llvm.ptr, i64) -> ()
    %hdr = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = func.call @quic_parse_header(%data, %n, %c8, %hdr) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %srv = layout.load %ep, @quic_endpoint::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %big = arith.cmpi sge, %n, %c1200 : i64
    %isvn = arith.cmpi eq, %r, %m2 : i64
    %vn0 = arith.andi %isvn, %issrv : i1
    %vn = arith.andi %vn0, %big : i1
    cf.cond_br %vn, ^vn, ^check
  ^vn:
    %tx = layout.load %sh, @quic_shard::@txbuf : !llvm.ptr -> !llvm.ptr
    %vd = layout.load %hdr, @quic_hdr::@dcid : !llvm.ptr -> !llvm.ptr
    %vdl = layout.load %hdr, @quic_hdr::@dcid_len : !llvm.ptr -> i64
    %vs = layout.load %hdr, @quic_hdr::@scid : !llvm.ptr -> !llvm.ptr
    %vsl = layout.load %hdr, @quic_hdr::@scid_len : !llvm.ptr -> i64
    %vlen = func.call @quic_write_vn(%tx, %vs, %vsl, %vd, %vdl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @reply(%ep, %rxi, %tx, %vlen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @quic_ep_count(%ep, %c4) : (!llvm.ptr, i64) -> ()
    return %false : i1
  ^check:
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^drop, ^lookup
  ^drop:
    return %false : i1
  ^lookup:
    %dcid = layout.load %hdr, @quic_hdr::@dcid : !llvm.ptr -> !llvm.ptr
    %dl = layout.load %hdr, @quic_hdr::@dcid_len : !llvm.ptr -> i64
    %long = layout.load %hdr, @quic_hdr::@long : !llvm.ptr -> i64
    %islong = arith.cmpi ne, %long, %c0 : i64
    %c = func.call @find(%sh, %dcid, %dl, %islong) : (!llvm.ptr, !llvm.ptr, i64, i1) -> !llvm.ptr
    %none = llvm.icmp "eq" %c, %null : !llvm.ptr
    cf.cond_br %none, ^unknown, ^have(%c : !llvm.ptr)
  ^unknown:
    cf.cond_br %islong, ^new, ^short
  ^short:
    %moved = func.call @unknown_short(%sh, %ent, %dcid, %dl, %now, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    return %moved : i1
  ^new:
    %type = layout.load %hdr, @quic_hdr::@type : !llvm.ptr -> i64
    %c3 = arith.constant 3 : i64
    %count = func.call @ep_stat_sum(%ep, %c3) : (!llvm.ptr, i64) -> i64
    %isinit = arith.cmpi eq, %type, %c0 : i64
    %idok = arith.cmpi sge, %dl, %c8 : i64
    %room = arith.cmpi slt, %count, %c64 : i64
    %a2 = arith.andi %issrv, %isinit : i1
    %a3 = arith.andi %a2, %big : i1
    %a4 = arith.andi %a3, %idok : i1
    %acc = arith.andi %a4, %room : i1
    cf.cond_br %acc, ^create, ^drop
  ^create:
    %nc = func.call @accept(%sh, %hdr, %rxi, %now) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ncn = llvm.icmp "eq" %nc, %null : !llvm.ptr
    cf.cond_br %ncn, ^drop, ^have(%nc : !llvm.ptr)
  ^have(%conn: !llvm.ptr):
    func.call @qc_on_datagram(%conn, %rxi) : (!llvm.ptr, !llvm.ptr) -> ()
    // Coalesced packets with the same Destination Connection ID (at most
    // 8), in order; the first packet's result decides about a stateless
    // reset.
    %c8b = arith.constant 8 : i64
    %hall = arith.muli %hsz, %c8b : i64
    %hdrs = llvm.alloca %hall x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pkts = llvm.alloca %c8b x !llvm.ptr : (i64) -> !llvm.ptr
    %lens = llvm.alloca %c8b x i64 : (i64) -> !llvm.ptr
    %hdrps = llvm.alloca %c8b x !llvm.ptr : (i64) -> !llvm.ptr
    %rxis = llvm.alloca %c8b x !llvm.ptr : (i64) -> !llvm.ptr
    %rres = llvm.alloca %c8b x i64 : (i64) -> !llvm.ptr
    %t = arith.constant true
    %coll:3 = scf.while (%off = %c0, %go = %t, %k = %c0) : (i64, i1, i64) -> (i64, i1, i64) {
      %more = arith.cmpi slt, %off, %n : i64
      %roomk = arith.cmpi slt, %k, %c8b : i64
      %g0 = arith.andi %more, %go : i1
      %g = arith.andi %g0, %roomk : i1
      scf.condition(%g) %off, %go, %k : i64, i1, i64
    } do {
    ^bb0(%off: i64, %go0: i1, %k: i64):
      %p = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left = arith.subi %n, %off : i64
      %ho = arith.muli %k, %hsz : i64
      %h2 = llvm.getelementptr %hdrs[%ho] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pr = func.call @quic_parse_header(%p, %left, %c8, %h2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %pr, %c0 : i64
      %res:3 = scf.if %ok -> (i64, i1, i64) {
        %d2 = layout.load %h2, @quic_hdr::@dcid : !llvm.ptr -> !llvm.ptr
        %l2 = layout.load %h2, @quic_hdr::@dcid_len : !llvm.ptr -> i64
        %samel = arith.cmpi eq, %l2, %dl : i64
        %same = scf.if %samel -> (i1) {
          %m = llvm.call @memcmp(%d2, %dcid, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %z = arith.constant 0 : i32
          %e = arith.cmpi eq, %m, %z : i32
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %plen = layout.load %h2, @quic_hdr::@pkt_len : !llvm.ptr -> i64
        scf.if %same {
          %pp = llvm.getelementptr %pkts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %p, %pp : !llvm.ptr, !llvm.ptr
          %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %plen, %lp : i64, !llvm.ptr
          %hp = llvm.getelementptr %hdrps[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %h2, %hp : !llvm.ptr, !llvm.ptr
          %xp = llvm.getelementptr %rxis[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %rxi, %xp : !llvm.ptr, !llvm.ptr
          // Each coalesced packet completes before the next is prepared:
          // an Initial or Handshake packet's frames install the keys a
          // later packet of the same datagram is read with (the server's
          // 0-RTT keys from the ClientHello, the client's Handshake keys
          // from the ServerHello), and a datagram carries at most one
          // packet per key epoch, so there is nothing to batch here.
          // Batches are the 1-RTT packets of consecutive datagrams
          // (mbox_drain).
          %rp = llvm.getelementptr %rres[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %c1b = arith.constant 1 : i64
          func.call @qc_recv_batch(%conn, %c1b, %pp, %lp, %hp, %xp, %now, %rp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
        }
        %k1 = arith.addi %k, %c1 : i64
        %kk = arith.select %same, %k1, %k : i64
        %noff = arith.addi %off, %plen : i64
        scf.yield %noff, %same, %kk : i64, i1, i64
      } else {
        %f = arith.constant false
        scf.yield %off, %f, %k : i64, i1, i64
      }
      scf.yield %res#0, %res#1, %res#2 : i64, i1, i64
    }
    %anyp = arith.cmpi sgt, %coll#2, %c0 : i64
    %first = scf.if %anyp -> (i64) {
      %r0 = llvm.load %rres : !llvm.ptr -> i64
      scf.yield %r0 : i64
    } else {
      scf.yield %c0 : i64
    }
    // An undecryptable short-header datagram may be a stateless reset.
    %undec = arith.cmpi eq, %first, %m2 : i64
    %short = arith.xori %islong, %t : i1
    %maybe = arith.andi %undec, %short : i1
    scf.if %maybe {
      %hit = func.call @qc_reset_check(%conn, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.if %hit {
        func.call @quic_ep_count(%ep, %c10) : (!llvm.ptr, i64) -> ()
      }
    }
    return %false : i1
  }

  //===-- mailbox ----------------------------------------------------===//

  // Queues entry ent (its packet) on shard dst's mailbox and wakes dst;
  // false when the mailbox is full (dropped, as the network may; the
  // caller still owns the packet).
  func.func private @mbox_put(%dst: !llvm.ptr, %ent: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mb = layout.load %dst, @quic_shard::@mbox : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @mpsc_push(%mb, %ent) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %w = layout.addr %dst, @quic_shard::@wait : !llvm.ptr
      work.wake %w, %c1
    } else {
      %dp = layout.addr %dst, @quic_shard::@mbox_drops : !llvm.ptr
      func.call @bump(%dp, %c1) : (!llvm.ptr, i64) -> ()
    }
    return %ok : i1
  }

  // The slot of socket s in ep (-1: not ours any more).
  func.func private @slot_of(%ep: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %sp = layout.addr %ep, @quic_endpoint::@socks[%i] : !llvm.ptr
      %x = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %eq = llvm.icmp "eq" %x, %s : !llvm.ptr
      %n = arith.select %eq, %i, %f : i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // The shard that owns slot i: a connection's (migration) socket belongs
  // to that connection's shard; -1 when none does (being closed).
  func.func private @slot_owner(%ep: !llvm.ptr, %i: i64, %ns: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %bit = arith.shli %c1, %i : i64
    %r = scf.for %k = %c0 to %ns step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %sh = func.call @shard(%ep, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %op = layout.addr %sh, @quic_shard::@own_slots : !llvm.ptr
      %own = llvm.load %op atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %h = arith.andi %own, %bit : i64
      %is = arith.cmpi ne, %h, %c0 : i64
      %n = arith.select %is, %k, %f : i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // UDP packet callback of every endpoint socket (udp_set_pkt_callback):
  // runs in the receive task of the CPU the datagram was steered to, under
  // the RCU read lock.  It routes the datagram (QUIC-LB, the header's
  // Destination Connection ID, O(1); a connection's own socket to its
  // shard) and queues the packet itself, with no copy, on the owning
  // shard's lock-free mailbox.  Every receive CPU thus demultiplexes in
  // parallel; no shard relays another's traffic.  1: the packet is kept.
  func.func private @rx_cb(%ep: !llvm.ptr, %s: !llvm.ptr, %pkt: !llvm.ptr, %data: !llvm.ptr, %n: i64, %from: !llvm.ptr, %port: i64, %ecn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %slot = func.call @slot_of(%ep, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %ours = arith.cmpi sge, %slot, %c0 : i64
    cf.cond_br %ours, ^route, ^drop
  ^route:
    func.call @quic_ep_count(%ep, %c0) : (!llvm.ptr, i64) -> ()
    %ns = func.call @nshards(%ep) : (!llvm.ptr) -> i64
    %shm = layout.load %ep, @quic_endpoint::@shared_slots : !llvm.ptr -> i64
    %bit = arith.shli %c1, %slot : i64
    %sb = arith.andi %shm, %bit : i64
    %shared = arith.cmpi ne, %sb, %c0 : i64
    %to = scf.if %shared -> (i64) {
      %one = arith.cmpi eq, %ns, %c1 : i64
      %t = scf.if %one -> (i64) {
        scf.yield %c0 : i64
      } else {
        %hsz = layout.size @quic_hdr
        %hdr = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %r = func.call @quic_parse_header(%data, %n, %c8, %hdr) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        // Version Negotiation and malformed datagrams need no connection:
        // shard 0 answers or drops them.
        %bad = arith.cmpi ne, %r, %c0 : i64
        %x = scf.if %bad -> (i64) {
          scf.yield %c0 : i64
        } else {
          %dcid = layout.load %hdr, @quic_hdr::@dcid : !llvm.ptr -> !llvm.ptr
          %dl = layout.load %hdr, @quic_hdr::@dcid_len : !llvm.ptr -> i64
          %y = func.call @route(%dcid, %dl, %ns) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %y : i64
        }
        scf.yield %x : i64
      }
      scf.yield %t : i64
    } else {
      %o = func.call @slot_owner(%ep, %slot, %ns) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %o : i64
    }
    %has = arith.cmpi sge, %to, %c0 : i64
    cf.cond_br %has, ^queue, ^drop
  ^queue:
    %esz = layout.size @quic_mbox_ent
    %ent = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %pkt, %ent, @quic_mbox_ent::@pkt : !llvm.ptr, !llvm.ptr
    layout.store %data, %ent, @quic_mbox_ent::@data : !llvm.ptr, !llvm.ptr
    %rxi = layout.addr %ent, @quic_mbox_ent::@rxi : !llvm.ptr
    layout.store %slot, %rxi, @quic_rxi::@slot : i64, !llvm.ptr
    %ra = layout.addr %rxi, @quic_rxi::@addr : !llvm.ptr
    %m = llvm.call @memcpy(%ra, %from, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %port, %rxi, @quic_rxi::@port : i64, !llvm.ptr
    layout.store %ecn, %rxi, @quic_rxi::@ecn : i64, !llvm.ptr
    layout.store %n, %rxi, @quic_rxi::@len : i64, !llvm.ptr
    layout.store %c0, %ent, @quic_mbox_ent::@kind : i64, !llvm.ptr
    layout.store %c0, %ent, @quic_mbox_ent::@hops : i64, !llvm.ptr
    %dst = func.call @shard(%ep, %to) : (!llvm.ptr, i64) -> !llvm.ptr
    %kept = func.call @mbox_put(%dst, %ent) : (!llvm.ptr, !llvm.ptr) -> i1
    %k = arith.extui %kept : i1 to i64
    return %k : i64
  ^drop:
    return %c0 : i64
  }

  // Links and flushes the connections quic_ep_connect handed to this
  // shard (their first flight); how many.
  func.func private @adopt(%sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lk = layout.addr %sh, @quic_shard::@adopt_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %head = layout.load %sh, @quic_shard::@adopt : !llvm.ptr -> !llvm.ptr
    layout.store %null, %sh, @quic_shard::@adopt : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %r:2 = scf.while (%c = %head, %k = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      scf.condition(%more) %c, %k : !llvm.ptr, i64
    } do {
    ^bb0(%c: !llvm.ptr, %k: i64):
      %next = layout.load %c, @quic_conn::@next : !llvm.ptr -> !llvm.ptr
      func.call @link(%sh, %c) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @flush(%sh, %c, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %next, %k1 : !llvm.ptr, i64
    }
    return %r#1 : i64
  }

  // One mailbox entry processed alone (datagram / reset relay); its
  // packet is freed unless it moved on to another shard.
  func.func private @one_entry(%sh: !llvm.ptr, %ent: !llvm.ptr, %hdr: !llvm.ptr, %t: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %kind = layout.load %ent, @quic_mbox_ent::@kind : !llvm.ptr -> i64
    %relay = arith.cmpi ne, %kind, %c0 : i64
    %moved = scf.if %relay -> (i1) {
      %data = layout.load %ent, @quic_mbox_ent::@data : !llvm.ptr -> !llvm.ptr
      %rxi = layout.addr %ent, @quic_mbox_ent::@rxi : !llvm.ptr
      %n = layout.load %rxi, @quic_rxi::@len : !llvm.ptr -> i64
      %pr = func.call @quic_parse_header(%data, %n, %c8, %hdr) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %dcid = layout.load %hdr, @quic_hdr::@dcid : !llvm.ptr -> !llvm.ptr
      %dl = layout.load %hdr, @quic_hdr::@dcid_len : !llvm.ptr -> i64
      %hops = layout.load %ent, @quic_mbox_ent::@hops : !llvm.ptr -> i64
      %x = func.call @unknown_short(%sh, %ent, %dcid, %dl, %t, %hops) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      scf.yield %x : i1
    } else {
      %x = func.call @datagram(%sh, %ent, %t) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %x : i1
    }
    %true = arith.constant true
    %mine = arith.xori %moved, %true : i1
    scf.if %mine {
      %pk = layout.load %ent, @quic_mbox_ent::@pkt : !llvm.ptr -> !llvm.ptr
      llvm.call @pkt_free(%pk) : (!llvm.ptr) -> ()
    }
    return
  }

  // The connection of a 1-RTT (short header) datagram entry, by its
  // 8-byte Destination Connection ID; null for any other entry.
  func.func private @short_conn(%sh: !llvm.ptr, %ent: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kind = layout.load %ent, @quic_mbox_ent::@kind : !llvm.ptr -> i64
    %data = layout.load %ent, @quic_mbox_ent::@data : !llvm.ptr -> !llvm.ptr
    %rxi = layout.addr %ent, @quic_mbox_ent::@rxi : !llvm.ptr
    %n = layout.load %rxi, @quic_rxi::@len : !llvm.ptr -> i64
    %k0 = arith.cmpi eq, %kind, %c0 : i64
    %big = arith.cmpi sge, %n, %c9 : i64
    %ok0 = arith.andi %k0, %big : i1
    %r = scf.if %ok0 -> (!llvm.ptr) {
      %b0 = llvm.load %data : !llvm.ptr -> i8
      %hi = arith.constant -128 : i8
      %z8 = arith.constant 0 : i8
      %lb = arith.andi %b0, %hi : i8
      %short = arith.cmpi eq, %lb, %z8 : i8
      %c = scf.if %short -> (!llvm.ptr) {
        %d = llvm.getelementptr %data[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %f = arith.constant false
        %x = func.call @find(%sh, %d, %c8, %f) : (!llvm.ptr, !llvm.ptr, i64, i1) -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %c : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Entries [lo, hi) of ents: 1-RTT datagrams of connection c, received
  // in this order; their packets go to the connection as one batch
  // (qc_recv_batch: header protection and packet numbers serially, the
  // payloads as one AEAD open batch, frames in order).  A packet the
  // connection cannot decrypt may be a stateless reset.
  func.func private @short_batch(%sh: !llvm.ptr, %c: !llvm.ptr, %ents: !llvm.ptr, %lo: i64, %hi: i64, %t: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %m2 = arith.constant -2 : i64
    %esz = layout.size @quic_mbox_ent
    %hsz = layout.size @quic_hdr
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %dgp = layout.addr %sh, @quic_shard::@dgrams : !llvm.ptr
    %k = arith.subi %hi, %lo : i64
    %hall = arith.muli %hsz, %k : i64
    %hdrs = llvm.alloca %hall x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pkts = llvm.alloca %k x !llvm.ptr : (i64) -> !llvm.ptr
    %lens = llvm.alloca %k x i64 : (i64) -> !llvm.ptr
    %hdrps = llvm.alloca %k x !llvm.ptr : (i64) -> !llvm.ptr
    %rxis = llvm.alloca %k x !llvm.ptr : (i64) -> !llvm.ptr
    %res = llvm.alloca %k x i64 : (i64) -> !llvm.ptr
    // (packets collected)
    %m = scf.for %i = %c0 to %k step %c1 iter_args(%q = %c0) -> (i64) : i64 {
      %e0 = arith.addi %lo, %i : i64
      %eo = arith.muli %e0, %esz : i64
      %ent = llvm.getelementptr %ents[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @bump(%dgp, %c1) : (!llvm.ptr, i64) -> ()
      %data = layout.load %ent, @quic_mbox_ent::@data : !llvm.ptr -> !llvm.ptr
      %rxi = layout.addr %ent, @quic_mbox_ent::@rxi : !llvm.ptr
      %n = layout.load %rxi, @quic_rxi::@len : !llvm.ptr -> i64
      %ho = arith.muli %q, %hsz : i64
      %h = llvm.getelementptr %hdrs[%ho] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pr = func.call @quic_parse_header(%data, %n, %c8, %h) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %pr, %c0 : i64
      %q1 = scf.if %ok -> (i64) {
        func.call @qc_on_datagram(%c, %rxi) : (!llvm.ptr, !llvm.ptr) -> ()
        %plen = layout.load %h, @quic_hdr::@pkt_len : !llvm.ptr -> i64
        %pp = llvm.getelementptr %pkts[%q] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %data, %pp : !llvm.ptr, !llvm.ptr
        %lp = llvm.getelementptr %lens[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %plen, %lp : i64, !llvm.ptr
        %hp = llvm.getelementptr %hdrps[%q] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
        %xp = llvm.getelementptr %rxis[%q] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %rxi, %xp : !llvm.ptr, !llvm.ptr
        %qq = arith.addi %q, %c1 : i64
        scf.yield %qq : i64
      } else {
        scf.yield %q : i64
      }
      scf.yield %q1 : i64
    }
    %any = arith.cmpi sgt, %m, %c0 : i64
    scf.if %any {
      func.call @qc_recv_batch(%c, %m, %pkts, %lens, %hdrps, %rxis, %t, %res) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      scf.for %i = %c0 to %m step %c1 : i64 {
        %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r = llvm.load %rp : !llvm.ptr -> i64
        %undec = arith.cmpi eq, %r, %m2 : i64
        scf.if %undec {
          %pp = llvm.getelementptr %pkts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %d = llvm.load %pp : !llvm.ptr -> !llvm.ptr
          %xp = llvm.getelementptr %rxis[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %x = llvm.load %xp : !llvm.ptr -> !llvm.ptr
          %n = layout.load %x, @quic_rxi::@len : !llvm.ptr -> i64
          %hit = func.call @qc_reset_check(%c, %d, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          scf.if %hit {
            func.call @quic_ep_count(%ep, %c10) : (!llvm.ptr, i64) -> ()
          }
        }
      }
    }
    scf.for %i = %c0 to %k step %c1 : i64 {
      %e0 = arith.addi %lo, %i : i64
      %eo = arith.muli %e0, %esz : i64
      %ent = llvm.getelementptr %ents[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pk = layout.load %ent, @quic_mbox_ent::@pkt : !llvm.ptr -> !llvm.ptr
      llvm.call @pkt_free(%pk) : (!llvm.ptr) -> ()
    }
    return
  }

  // Processes up to `budget` queued datagrams; how many.  The mailbox is
  // taken QUIC_RX_BATCH entries at a time; consecutive 1-RTT datagrams of
  // one connection among them are received as one batch (their payloads
  // opened by one AEAD open batch: inline multi-buffer AES-GCM or
  // parallel tasks by the offload cost model, crypto/offload.mlir), as
  // Linux kTLS and WireGuard decrypt a flow's records together; every
  // other entry is processed alone, in order.  Each packet is freed after
  // processing unless it moved on to another shard.
  func.func private @mbox_drain(%sh: !llvm.ptr, %budget: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %qb = layout.constant @QUIC_RX_BATCH
    %mb = layout.load %sh, @quic_shard::@mbox : !llvm.ptr -> !llvm.ptr
    %hp = layout.addr %sh, @quic_shard::@handed : !llvm.ptr
    %hsz = layout.size @quic_hdr
    %hdr = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %esz = layout.size @quic_mbox_ent
    %eall = arith.muli %esz, %qb : i64
    %ents = llvm.alloca %eall x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t0 = arith.constant true
    %k:2 = scf.while (%k = %c0, %go = %t0) : (i64, i1) -> (i64, i1) {
      %room = arith.cmpi slt, %k, %budget : i64
      %g = arith.andi %room, %go : i1
      scf.condition(%g) %k, %go : i64, i1
    } do {
    ^bb0(%k: i64, %go: i1):
      // Up to QUIC_RX_BATCH entries.
      %got:2 = scf.while (%j = %c0, %more = %t0) : (i64, i1) -> (i64, i1) {
        %r = arith.cmpi slt, %j, %qb : i64
        %g = arith.andi %r, %more : i1
        scf.condition(%g) %j, %more : i64, i1
      } do {
      ^bb0(%j: i64, %more: i1):
        %eo = arith.muli %j, %esz : i64
        %e = llvm.getelementptr %ents[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %r = llvm.call @mpsc_pop(%mb, %e) : (!llvm.ptr, !llvm.ptr) -> i64
        %ok = arith.cmpi eq, %r, %c0 : i64
        %j1 = arith.addi %j, %c1 : i64
        %jn = arith.select %ok, %j1, %j : i64
        scf.yield %jn, %ok : i64, i1
      }
      %t = llvm.call @monotonic_ns() : () -> i64
      func.call @bump(%hp, %got#0) : (!llvm.ptr, i64) -> ()
      %done = scf.while (%i = %c0) : (i64) -> i64 {
        %r = arith.cmpi slt, %i, %got#0 : i64
        scf.condition(%r) %i : i64
      } do {
      ^bb0(%i: i64):
        %eo = arith.muli %i, %esz : i64
        %e = llvm.getelementptr %ents[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c = func.call @short_conn(%sh, %e) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %has = llvm.icmp "ne" %c, %null : !llvm.ptr
        // End of the run of the same connection's 1-RTT datagrams.
        %i1 = arith.addi %i, %c1 : i64
        %end = scf.if %has -> (i64) {
          %x = scf.while (%j = %i1) : (i64) -> i64 {
            %inr = arith.cmpi slt, %j, %got#0 : i64
            %same = scf.if %inr -> (i1) {
              %jo = arith.muli %j, %esz : i64
              %ej = llvm.getelementptr %ents[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %cj = func.call @short_conn(%sh, %ej) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
              %sm = llvm.icmp "eq" %cj, %c : !llvm.ptr
              scf.yield %sm : i1
            } else {
              scf.yield %inr : i1
            }
            scf.condition(%same) %j : i64
          } do {
          ^bb0(%j: i64):
            %j1 = arith.addi %j, %c1 : i64
            scf.yield %j1 : i64
          }
          scf.yield %x : i64
        } else {
          scf.yield %i1 : i64
        }
        %run = arith.subi %end, %i : i64
        %multi = arith.cmpi sge, %run, %c2 : i64
        scf.if %multi {
          func.call @short_batch(%sh, %c, %ents, %i, %end, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
        } else {
          func.call @one_entry(%sh, %e, %hdr, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        }
        %nx = arith.select %multi, %end, %i1 : i64
        scf.yield %nx : i64
      }
      %kk = arith.addi %k, %got#0 : i64
      %full = arith.cmpi eq, %got#0, %qb : i64
      scf.yield %kk, %full : i64, i1
    }
    return %k#0 : i64
  }

  //===-- polling ----------------------------------------------------===//

  // Earliest timer of the shard's connections (max = none).
  func.func private @next_timeout(%sh: !llvm.ptr) -> i64 {
    %max = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %sh, @quic_shard::@conns : !llvm.ptr -> !llvm.ptr
    %r:2 = scf.while (%c = %head, %t = %max) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      scf.condition(%more) %c, %t : !llvm.ptr, i64
    } do {
    ^bb0(%c: !llvm.ptr, %t: i64):
      %d = func.call @qc_next_timeout(%c) : (!llvm.ptr) -> i64
      %m = arith.minsi %t, %d : i64
      %next = layout.load %c, @quic_conn::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %next, %m : !llvm.ptr, i64
    }
    return %r#1 : i64
  }

  // Timers, application events and transmission for every connection of
  // the shard; closed connections are unlinked and freed with their
  // sockets; the handshake count is published.
  func.func private @service(%sh: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %head = layout.load %sh, @quic_shard::@conns : !llvm.ptr -> !llvm.ptr
    %prev0 = layout.addr %sh, @quic_shard::@conns : !llvm.ptr
    %r:3 = scf.while (%c = %head, %prev = %prev0, %hs = %c0) : (!llvm.ptr, !llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr, i64) {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      scf.condition(%more) %c, %prev, %hs : !llvm.ptr, !llvm.ptr, i64
    } do {
    ^bb0(%c: !llvm.ptr, %prev: !llvm.ptr, %hs: i64):
      %d = func.call @qc_next_timeout(%c) : (!llvm.ptr) -> i64
      %due = arith.cmpi sle, %d, %now : i64
      scf.if %due {
        func.call @qc_on_timeout(%c, %now) : (!llvm.ptr, i64) -> ()
      }
      func.call @qc_dispatch(%c) : (!llvm.ptr) -> ()
      func.call @flush(%sh, %c, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %rel = func.call @qc_release_sockets(%c) : (!llvm.ptr) -> i64
      func.call @close_mask(%sh, %rel) : (!llvm.ptr, i64) -> ()
      %next = layout.load %c, @quic_conn::@next : !llvm.ptr -> !llvm.ptr
      %st = func.call @qc_state(%c) : (!llvm.ptr) -> i64
      %dead = arith.cmpi eq, %st, %c5 : i64
      %inhs = arith.cmpi eq, %st, %c0 : i64
      %hsi = arith.extui %inhs : i1 to i64
      %hs2 = arith.addi %hs, %hsi : i64
      %np = scf.if %dead -> (!llvm.ptr) {
        llvm.store %next, %prev : !llvm.ptr, !llvm.ptr
        func.call @qc_cids_unlink(%c) : (!llvm.ptr) -> ()
        %own = func.call @qc_owned_sockets(%c) : (!llvm.ptr) -> i64
        func.call @close_mask(%sh, %own) : (!llvm.ptr, i64) -> ()
        func.call @qc_free(%c) : (!llvm.ptr) -> ()
        func.call @shard_count(%sh, %m1) : (!llvm.ptr, i64) -> ()
        scf.yield %prev : !llvm.ptr
      } else {
        %lp = layout.addr %c, @quic_conn::@next : !llvm.ptr
        scf.yield %lp : !llvm.ptr
      }
      scf.yield %next, %np, %hs2 : !llvm.ptr, !llvm.ptr, i64
    }
    %hp = layout.addr %sh, @quic_shard::@handshaking : !llvm.ptr
    llvm.store %r#2, %hp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Adopts the connections handed to the shard (their first flight goes
  // out before anything is received), then processes up to `budget`
  // datagrams of its mailbox (the receive callbacks queue every datagram
  // of its connections there); the count of connections and datagrams.
  func.func private @drain(%sh: !llvm.ptr, %budget: i64) -> i64 {
    %adopted = func.call @adopt(%sh) : (!llvm.ptr) -> i64
    %m = func.call @mbox_drain(%sh, %budget) : (!llvm.ptr, i64) -> i64
    %all = arith.addi %m, %adopted : i64
    return %all : i64
  }
  // Runs the call quic_ep_post left for this shard, on its task.
  func.func private @run_posted(%sh: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %lk = layout.addr %ep, @quic_endpoint::@post_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %fn = layout.load %sh, @quic_shard::@post_fn : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %sh, @quic_shard::@post_ctx : !llvm.ptr -> !llvm.ptr
    layout.store %null, %sh, @quic_shard::@post_fn : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %some = llvm.icmp "ne" %fn, %null : !llvm.ptr
    scf.if %some {
      llvm.call %fn(%ctx, %sh) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // One poll of a shard (see the header).
  func.func private @poll_shard(%sh: !llvm.ptr, %limit: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %w = layout.addr %sh, @quic_shard::@wait : !llvm.ptr
    %pp = layout.addr %sh, @quic_shard::@polls : !llvm.ptr
    func.call @bump(%pp, %c1) : (!llvm.ptr, i64) -> ()
    %cpu = llvm.call @cpu_id() : () -> i64
    %lcp = layout.addr %sh, @quic_shard::@last_cpu : !llvm.ptr
    llvm.store %cpu, %lcp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %next = func.call @next_timeout(%sh) : (!llvm.ptr) -> i64
    %w0 = arith.subi %next, %now : i64
    %w1 = arith.maxsi %w0, %c0 : i64
    %lim = arith.maxsi %limit, %c0 : i64
    %wait = arith.minsi %w1, %lim : i64
    // Re-armed before draining: an arrival after the drain wakes the wait.
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    %n0 = func.call @drain(%sh, %c64) : (!llvm.ptr, i64) -> i64
    %idle = arith.cmpi eq, %n0, %c0 : i64
    %block = arith.cmpi sgt, %wait, %c0 : i64
    %sleep = arith.andi %idle, %block : i1
    scf.if %sleep {
      %dl = arith.addi %now, %wait : i64
      %woke = llvm.call @net_timed_wait(%w, %dl) : (!llvm.ptr, i64) -> i1
      %n1 = func.call @drain(%sh, %c64) : (!llvm.ptr, i64) -> i64
    }
    func.call @run_posted(%sh) : (!llvm.ptr) -> ()
    func.call @service(%sh) : (!llvm.ptr) -> ()
    return
  }

  func.func @quic_ep_poll(%ep: !llvm.ptr, %limit: i64) {
    %c0 = arith.constant 0 : i64
    %sh = func.call @shard(%ep, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @poll_shard(%sh, %limit) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @quic_ep_post(%ep: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @nshards(%ep) : (!llvm.ptr) -> i64
    %lk = layout.addr %ep, @quic_endpoint::@post_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %busy = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %old = layout.load %sh, @quic_shard::@post_fn : !llvm.ptr -> !llvm.ptr
      %pend = llvm.icmp "ne" %old, %null : !llvm.ptr
      %pi = arith.extui %pend : i1 to i64
      %b2 = arith.ori %b, %pi : i64
      scf.yield %b2 : i64
    }
    %free = arith.cmpi eq, %busy, %c0 : i64
    scf.if %free {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %fn, %sh, @quic_shard::@post_fn : !llvm.ptr, !llvm.ptr
        layout.store %ctx, %sh, @quic_shard::@post_ctx : !llvm.ptr, !llvm.ptr
      }
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    // Wake blocked polls at once.
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %w = layout.addr %sh, @quic_shard::@wait : !llvm.ptr
      work.wake %w, %c1
    }
    %r = arith.select %free, %c0, %ebusy : i64
    return %r : i64
  }

  func.func @quic_ep_each(%sh: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) {
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %sh, @quic_shard::@conns : !llvm.ptr -> !llvm.ptr
    %end = scf.while (%c = %head) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      scf.condition(%more) %c : !llvm.ptr
    } do {
    ^bb0(%c: !llvm.ptr):
      %next = layout.load %c, @quic_conn::@next : !llvm.ptr -> !llvm.ptr
      %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
      %live = arith.xori %closing, %t : i1
      scf.if %live {
        llvm.call %fn(%ctx, %c) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield %next : !llvm.ptr
    }
    return
  }

  //===-- clients ----------------------------------------------------===//

  // Shard for a new client connection: the fewest connections, ties
  // rotating.
  func.func private @pick_shard(%ep: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 9223372036854775807 : i64
    %n = func.call @nshards(%ep) : (!llvm.ptr) -> i64
    %rrp = layout.addr %ep, @quic_endpoint::@rr : !llvm.ptr
    %start = llvm.atomicrmw add %rrp, %c1 monotonic : !llvm.ptr, i64
    %best:2 = scf.for %k = %c0 to %n step %c1 iter_args(%bi = %c0, %bn = %max) -> (i64, i64) : i64 {
      %s = arith.addi %start, %k : i64
      %i = arith.remui %s, %n : i64
      %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %p = layout.addr %sh, @quic_shard::@nconns : !llvm.ptr
      %v = func.call @peek(%p) : (!llvm.ptr) -> i64
      %less = arith.cmpi slt, %v, %bn : i64
      %bi2 = arith.select %less, %i, %bi : i64
      %bn2 = arith.select %less, %v, %bn : i64
      scf.yield %bi2, %bn2 : i64, i64
    }
    %r = func.call @shard(%ep, %best#0) : (!llvm.ptr, i64) -> !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @quic_ep_connect(%ep: !llvm.ptr, %addr: !llvm.ptr, %port: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rxsz = layout.size @quic_rxi
    %rxi = llvm.alloca %rxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %c0, %rxi, @quic_rxi::@slot : i64, !llvm.ptr
    %pa = layout.addr %rxi, @quic_rxi::@addr : !llvm.ptr
    %m = llvm.call @memcpy(%pa, %addr, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %port, %rxi, @quic_rxi::@port : i64, !llvm.ptr
    %st = layout.load %ep, @quic_endpoint::@started : !llvm.ptr -> i64
    %started = arith.cmpi ne, %st, %c0 : i64
    %sh0 = func.call @shard(%ep, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %sh = scf.if %started -> (!llvm.ptr) {
      %x = func.call @pick_shard(%ep) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %sh0 : !llvm.ptr
    }
    %c = func.call @qc_new(%sh, %c0, %rxi, %null, %c0, %null, %c0, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %null : !llvm.ptr
    scf.if %ok {
      func.call @use_token(%ep, %c, %addr, %port) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      // Handed over: the shard's next poll links it and sends its first
      // flight, with the stream data the caller queued meanwhile (0-RTT
      // data right behind the ClientHello, before any answer is read).
      %lk = layout.addr %sh, @quic_shard::@adopt_lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %head = layout.load %sh, @quic_shard::@adopt : !llvm.ptr -> !llvm.ptr
      layout.store %head, %c, @quic_conn::@next : !llvm.ptr, !llvm.ptr
      layout.store %c, %sh, @quic_shard::@adopt : !llvm.ptr, !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      scf.if %started {
        %w = layout.addr %sh, @quic_shard::@wait : !llvm.ptr
        work.wake %w, %c1
      }
    }
    return %c : !llvm.ptr
  }

  func.func @quic_conn_migrate(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
    %sh = layout.load %c, @quic_conn::@shard : !llvm.ptr -> !llvm.ptr
    %i = func.call @open_sock(%ep, %c0, %sh) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %i, %c0 : i64
    cf.cond_br %bad, ^err, ^go
  ^err:
    return %i : i64
  ^go:
    %r = func.call @qc_migrate(%c, %i) : (!llvm.ptr, i64) -> i64
    %f = arith.cmpi slt, %r, %c0 : i64
    scf.if %f {
      %b = arith.shli %c1, %i : i64
      func.call @close_mask(%sh, %b) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }

  //===-- start / stop -----------------------------------------------===//

  // Shard task: polls until a stop is requested.
  func.func private @shard_main(%sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %slice = arith.constant 100000000 : i64
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    %stopp = layout.addr %ep, @quic_endpoint::@stop : !llvm.ptr
    %done = scf.while (%go = %c0) : (i64) -> i64 {
      %v = llvm.load %stopp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %run = arith.cmpi eq, %v, %c0 : i64
      scf.condition(%run) %v : i64
    } do {
    ^bb0(%v: i64):
      func.call @poll_shard(%sh, %slice) : (!llvm.ptr, i64) -> ()
      scf.yield %v : i64
    }
    return %c0 : i64
  }

  // Stops and joins the shard tasks spawned so far.
  func.func private @stop_tasks(%ep: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = layout.constant @QUIC_MAX_SHARDS
    %null = llvm.mlir.zero : !llvm.ptr
    %stopp = layout.addr %ep, @quic_endpoint::@stop : !llvm.ptr
    llvm.store %c1, %stopp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %have = llvm.icmp "ne" %sh, %null : !llvm.ptr
      scf.if %have {
        %t = layout.load %sh, @quic_shard::@task : !llvm.ptr -> !llvm.ptr
        %run = llvm.icmp "ne" %t, %null : !llvm.ptr
        scf.if %run {
          %w = layout.addr %sh, @quic_shard::@wait : !llvm.ptr
          work.wake %w, %c1
          %r = work.join %t
          layout.store %null, %sh, @quic_shard::@task : !llvm.ptr, !llvm.ptr
        }
      }
    }
    llvm.store %c0, %stopp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @quic_ep_start(%ep: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cap = layout.constant @QUIC_MAX_SHARDS
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %n0 = arith.minsi %ncpu, %cap : i64
    %n = arith.maxsi %n0, %c1 : i64
    // Shards 1..n-1 first; nothing runs yet.
    %made = scf.for %i = %c1 to %n step %c1 iter_args(%ok = %c1) -> (i64) : i64 {
      %go = arith.cmpi ne, %ok, %c0 : i64
      %r = scf.if %go -> (i64) {
        %sh = func.call @shard_new(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %sp = layout.addr %ep, @quic_endpoint::@shards[%i] : !llvm.ptr
        llvm.store %sh, %sp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %got = llvm.icmp "ne" %sh, %null : !llvm.ptr
        %v = arith.extui %got : i1 to i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r : i64
    }
    %good = arith.cmpi ne, %made, %c0 : i64
    %nsp = layout.addr %ep, @quic_endpoint::@nshards : !llvm.ptr
    cf.cond_br %good, ^spawn, ^unshard
  ^spawn:
    // From here the receive callbacks route among n shards.
    llvm.store %n, %nsp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    layout.store %c1, %ep, @quic_endpoint::@started : i64, !llvm.ptr
    %spawned = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %c1) -> (i64) : i64 {
      %go = arith.cmpi ne, %ok, %c0 : i64
      %r = scf.if %go -> (i64) {
        %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %i, %sh, @quic_shard::@cpu : i64, !llvm.ptr
        // Shard i prefers CPU i (its connection state stays warm there)
        // but is not pinned: an idle CPU takes it while CPU i is busy.
        %t = work.spawn @shard_main(%sh) io near %i
        layout.store %t, %sh, @quic_shard::@task : !llvm.ptr, !llvm.ptr
        %got = llvm.icmp "ne" %t, %null : !llvm.ptr
        %v = arith.extui %got : i1 to i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r : i64
    }
    %sok = arith.cmpi ne, %spawned, %c0 : i64
    cf.cond_br %sok, ^ret(%c0 : i64), ^unstart
  ^unstart:
    func.call @stop_tasks(%ep) : (!llvm.ptr) -> ()
    layout.store %c0, %ep, @quic_endpoint::@started : i64, !llvm.ptr
    cf.br ^unshard
  ^unshard:
    // Back to the single polled shard 0 (its connections stay; those the
    // other shards took meanwhile end).  Receive callbacks that routed to
    // the other shards before this store have finished after a grace
    // period; then their mailboxes are freed with what they hold.
    llvm.store %c1, %nsp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @synchronize_rcu() : () -> ()
    scf.for %i = %c1 to %cap step %c1 : i64 {
      %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %have = llvm.icmp "ne" %sh, %null : !llvm.ptr
      scf.if %have {
        %conns = layout.load %sh, @quic_shard::@conns : !llvm.ptr -> !llvm.ptr
        func.call @drop_list(%conns) : (!llvm.ptr) -> ()
        %adopt = layout.load %sh, @quic_shard::@adopt : !llvm.ptr -> !llvm.ptr
        func.call @drop_list(%adopt) : (!llvm.ptr) -> ()
        %own = layout.load %sh, @quic_shard::@own_slots : !llvm.ptr -> i64
        func.call @close_mask(%sh, %own) : (!llvm.ptr, i64) -> ()
        llvm.call @synchronize_rcu() : () -> ()
        func.call @shard_free(%sh) : (!llvm.ptr) -> ()
        layout.store %null, %ep, @quic_endpoint::@shards[%i] : !llvm.ptr, !llvm.ptr
      }
    }
    %sh0 = func.call @shard(%ep, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %m1 = arith.constant -1 : i64
    layout.store %m1, %sh0, @quic_shard::@cpu : i64, !llvm.ptr
    cf.br ^ret(%enomem : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Aborts, reports and frees a list of connections.
  func.func private @drop_list(%head: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %end = scf.while (%c = %head) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      scf.condition(%more) %c : !llvm.ptr
    } do {
    ^bb0(%c: !llvm.ptr):
      %next = layout.load %c, @quic_conn::@next : !llvm.ptr -> !llvm.ptr
      func.call @qc_abort(%c) : (!llvm.ptr) -> ()
      func.call @qc_dispatch(%c) : (!llvm.ptr) -> ()
      func.call @qc_free(%c) : (!llvm.ptr) -> ()
      scf.yield %next : !llvm.ptr
    }
    return
  }

  func.func @quic_ep_stop(%ep: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cap = layout.constant @QUIC_MAX_SHARDS
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @stop_tasks(%ep) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %cap step %c1 : i64 {
      %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %have = llvm.icmp "ne" %sh, %null : !llvm.ptr
      scf.if %have {
        %conns = layout.load %sh, @quic_shard::@conns : !llvm.ptr -> !llvm.ptr
        func.call @drop_list(%conns) : (!llvm.ptr) -> ()
        %adopt = layout.load %sh, @quic_shard::@adopt : !llvm.ptr -> !llvm.ptr
        func.call @drop_list(%adopt) : (!llvm.ptr) -> ()
      }
    }
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      func.call @close_sock(%ep, %i) : (!llvm.ptr, i64) -> ()
    }
    // No receive callback runs for ep after a grace period.
    llvm.call @synchronize_rcu() : () -> ()
    scf.for %i = %c0 to %cap step %c1 : i64 {
      %sh = func.call @shard(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %have = llvm.icmp "ne" %sh, %null : !llvm.ptr
      scf.if %have {
        func.call @shard_free(%sh) : (!llvm.ptr) -> ()
      }
    }
    %tc = layout.load %ep, @quic_endpoint::@token_cache : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%tc) : (!llvm.ptr) -> ()
    %tsk = layout.load %ep, @quic_endpoint::@token_strike : !llvm.ptr -> !llvm.ptr
    func.call @free_if(%tsk) : (!llvm.ptr) -> ()
    %st = layout.load %ep, @quic_endpoint::@stats : !llvm.ptr -> !llvm.ptr
    func.call @pcpu_ctr_free(%st) : (!llvm.ptr) -> ()
    %sec = layout.load %ep, @quic_endpoint::@secret : !llvm.ptr -> !llvm.ptr
    func.call @quic_secret_free(%sec) : (!llvm.ptr) -> ()
    %actx = layout.load %ep, @quic_endpoint::@zrtt_app : !llvm.ptr -> !llvm.ptr
    func.call @free_if(%actx) : (!llvm.ptr) -> ()
    %snap = layout.load %ep, @quic_endpoint::@tls_snap : !llvm.ptr -> !llvm.ptr
    %hass = llvm.icmp "ne" %snap, %null : !llvm.ptr
    scf.if %hass {
      func.call @tls_config_free(%snap) : (!llvm.ptr) -> ()
    }
    // The caller's TLS template must not keep our 0-RTT context.
    %fctx = layout.load %ep, @quic_endpoint::@zrtt_ctx : !llvm.ptr -> !llvm.ptr
    %hasf = llvm.icmp "ne" %fctx, %null : !llvm.ptr
    scf.if %hasf {
      %cfg = layout.load %ep, @quic_endpoint::@tls_cfg : !llvm.ptr -> !llvm.ptr
      %r = func.call @tls_config_set_early_data(%cfg, %c0, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%fctx) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%ep) : (!llvm.ptr) -> ()
    return
  }
}
