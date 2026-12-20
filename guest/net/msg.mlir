// Private message transport (spec §11.1) for controlled peers: reliable
// messages of up to 1 MiB over UDP, authenticated and encrypted with
// Noise_IK_25519_ChaChaPoly_SHA256 (net/noise.mlir, Noise rev. 34).
// Identities are X25519 static key pairs; each endpoint knows its peers'
// static public keys in advance (IK: the initiator knows the responder's
// key, the responder accepts only initiators in its peer table).
//
// Wire format (all integers little-endian), byte 0 = type:
//   1 init      [1][sender index u32][e 32][ENC(s) 48][ENC(TAI64N) 28]
//               = 113 bytes, Noise message 1 with prologue
//               "ring0-msg/1" || bytes 0-4, so the header is authenticated
//   2 response  [2][receiver index u32][e 32][ENC(sender index u32) 20]
//               = 57 bytes, Noise message 2; the responder's index travels
//               encrypted in the payload
//   3 transport [3][receiver index u32][counter u64][frame][ENC(payload)]
//               [tag 16], at most MSG_PKT_MAX = 2048 bytes (longer ones are
//               malformed): ChaCha20-Poly1305 under the session's direction
//               key with the explicit nonce counter (Noise §11.4); the
//               frame is the associated data (authenticated, in clear), so
//               a fragment decrypts straight into its reassembly buffer
//   frames (@msg_data_frame, @msg_ack_frame, guest/layout/msg.mlir):
//     DATA [1][flags u8][inc u32][seq u64][low u64][len u32][off u32]
//          payload = bytes [off, off + n) of message seq (len bytes) of
//          sender incarnation inc; low = the sender's lowest incomplete
//          message ID; flags bit 0 = the sender holds credit it cannot use
//          (SIRD's sender-informed signal).  59 bytes of overhead.
//     ACK  [2][n u8][inc u32][seq u64][grant u32] n x [lo u32][hi u32]
//          no payload: received byte ranges (SACK, the first 16 in offset
//          order; [0, len) once the message was delivered) and the grant,
//          the byte offset below which the sender may start fragments.
// The 12-byte timestamp is TAI64N (8-byte big-endian 2^62 + 10 + Unix
// seconds, 4-byte big-endian nanoseconds) from civil_ns (monotonic_ns when
// no civil clock exists); a responder accepts an init only when its
// timestamp is newer than the last one from that peer, so a replayed init
// is ignored.
//
// Sessions.  A session index is (random 24 bits << 8) | (peer id << 2) |
// slot, so receive lookups are O(1).  Each peer has 4 session slots and 4
// roles holding at most one slot each: cur (sends), prev (the session cur
// replaced, still received), presp (a responder session not yet confirmed
// by a transport packet) and pinit (the slot reserved for the initiator's
// handshake in progress).  A responder session becomes cur when its first
// authentic transport packet arrives (so a replayed or forged init can
// never redirect the sending path); an initiator session becomes cur when
// the response authenticates.  Displaced sessions are freed after an RCU
// grace period (sync/rcu.mlir).  A session sends for 120 s or 2^60 packets
// (WireGuard REKEY_AFTER_TIME / REKEY_AFTER_MESSAGES); the next
// transmission then performs a new handshake.  Packets under a session
// older than 180 s are dropped (REJECT_AFTER_TIME).  Receive replay
// protection follows RFC 6479 (as in WireGuard): a 2048-bit ring bitmap of
// 64-bit blocks, so counters within 2048 - 64 = 1984 of the highest one
// seen are accepted once each, out of order, after the AEAD tag verified.
// Every transmission (also a retransmitted fragment) uses a fresh counter.
//
// Handshakes.  A transmission with no usable session starts one (one
// owner per peer; other senders wait for it): each attempt draws a fresh
// ephemeral key and index and sends an init, retransmitted with backoff
// 250 ms, 500 ms, ... 4 s until a response authenticates or the caller's
// timeout passes.  The peer's endpoint (address, port) may be unknown at
// msg_add_peer; it is learned, and later updated (roaming), from every
// authenticated init, response and transport packet.
//
// Messages (Homa, Montazeri et al., SIGCOMM 2018, and the Internet-Draft
// draft-ousterhout-tsvwg-homa; SIRD, Prasopoulos et al., NSDI 2025).  The
// sender numbers its messages per peer (seq, from 0; with a random
// nonzero 32-bit incarnation per msg_init, so a restarted endpoint is a new
// sender) and cuts a message into fragments of a fixed payload size per
// message: min(link MTU - IP (20 / 40) - UDP (8) - 59, 1989) bytes, byte
// offsets on the wire.  Every message is reassembled and delivered on its
// own as soon as all its bytes arrived: a lost fragment delays only its
// message (no head-of-line blocking across messages).
//   Receiver (per peer under rx_lock, in the receive task that owns the
//   flow): the first fragment of a new ID admits the message when the peer
//   has fewer than 32 messages in reassembly and the endpoint's 8 MiB
//   reassembly budget (in-progress plus delivered but unreleased messages)
//   holds its whole length; otherwise the fragment is dropped unacknowledged
//   and the sender retries after its RTO.  Received bytes are a range set
//   (lib/container/rangetree.mlir, at most 64 ranges, exact); each new or
//   duplicate fragment is answered at once with an ACK (SACK ranges and
//   grant).  A complete message moves to the endpoint inbox, its ID is
//   recorded in a 1024-bit window starting at the sender's low mark, so a
//   duplicate of it (seq < low or bit set) is acknowledged as [0, len) and
//   never delivered again (exactly-once delivery); messages below the low
//   mark that are still in reassembly were abandoned by the sender and are
//   freed.
//   Grants: the first 16 KiB of every message (the unscheduled prefix,
//   Homa's RTTbytes) are implicitly granted.  After each fragment the
//   receiver grants its messages in SRPT order (fewest remaining bytes
//   first, Homa §3.4) up to received + 32 KiB each, while the peer's
//   outstanding grants (granted, not yet received) stay within the peer's
//   credit.  The credit is SIRD's per-sender allocation: 128 KiB initially,
//   additive increase by fsz^2 / credit per fragment, multiplicative
//   decrease by 1/16 per fragment flagged sender-congested, within
//   [16 KiB, 1 MiB]; an ACK goes out for every message whose grant rose
//   (up to 4 per fragment).  The receiver's bottleneck is thus its memory
//   and credit; it does not claim to know the shared path.
//   Sender (msg_send's task drives its message; ACKs are applied in the
//   receive task under the peer's tx_lock, which wakes the task): a
//   fragment may start when its offset is below the grant, the message ID
//   is within 1024 of the peer's lowest incomplete ID, the peer's bytes in
//   flight stay within the congestion window (or nothing is in flight) and
//   the pacing clock allows it.  Shared-path control is per peer and
//   separate from the receiver's credit (SIRD §3): window from 16 KiB, slow
//   start up to ssthresh, then additive increase of one fragment per window
//   of ACKed bytes; a delay signal (an RTT sample above 2 min_rtt + 1 ms)
//   shrinks it by (rtt - target) / (2 rtt), a loss halves it (both at most
//   once per smoothed RTT), an RTO collapses it to 4 KiB; bounds 4 KiB to
//   4 MiB.  Departures are paced at 2 cwnd / srtt in slow start and 1.25
//   cwnd / srtt after (the QUIC / Linux factors), on exact timers
//   (net_timed_wait, sched/timer.mlir) with a 50 us batching tolerance.
//   Loss recovery: ACKed ranges mark fragments acknowledged; a fragment in
//   flight is declared lost when 3 fragments sent after it were ACKed
//   (DupThresh, RFC 6675) or when a fragment sent more than min_rtt / 4
//   after it was ACKed (RACK, RFC 8985 §6.2), and is retransmitted before
//   new data.  Retransmission timeout per message (RFC 6298: srtt, rttvar,
//   RTO = srtt + 4 rttvar within [50 ms, 4 s], 250 ms before a sample,
//   Karn's rule: only fragments sent once give samples, binary backoff up to
//   2^6, the backed-off timeout at most 4 s): all its fragments in flight
//   are declared lost; a message waiting for a grant with nothing in
//   flight resends its last fragment as a probe, whose ACK carries the
//   current grant.  A UDP send error counts as a loss (the fragment stays
//   in flight until loss recovery resends it).  msg_send returns 0 once
//   every fragment is acknowledged, i.e. the receiver delivered the
//   message to its inbox.
//
// Processing.  Datagrams arrive through the UDP socket callback (receive
// tasks, RCU read side): transport packets are verified, replay-checked
// and handled there (fragments, ACKs, grants); handshake messages are
// copied to the handshake mailbox of the endpoint's I/O-class worker task
// (at most 16 queued), which runs each queued message as a stealable
// batch-class task (up to 16 per round, joined before the next), so the
// X25519 work of several peers' handshakes (about 160 us per init or
// response) proceeds on idle CPUs in parallel, each peer's messages
// serialised by its peer lock (the handshake state is copied under it and
// the outcome installed under it after re-checking).
// Sending (A9): each round of msg_send's task collects every fragment the
// pacer and windows release at once (up to MSG_BURST = 16) and seals the
// burst as one aead_seal_batch (tx_burst; crypto/offload.mlir's cost
// model picks inline or parallel tasks, so no burst-size threshold of
// its own), then sends it in order.  Receiving stays per fragment: the
// UDP socket callback delivers one datagram at a time in the flow's
// receive task, replay checks and range-set updates are serial there, and
// batching the fragments a reap delivers together does not pay: opening
// 64 fragments of 1400 bytes (ChaCha20-Poly1305, test_offload_frag_rate,
// 4 vCPUs pinned to host CPUs 16-19 with SCHED_RR, three boots) one by
// one ran 122 / 138 / 136 MB/s, as batches of 16 on the calibrated cost
// model 113 / 143 / 132 MB/s (it keeps them inline: ChaCha20-Poly1305 has
// no multi-buffer kernel, so an inline batch is the same loop) and forced
// onto parallel tasks 57 / 120 / 163 MB/s (the task handoffs cost about
// what splitting 16 opens saves).  Measured (test_msg_loopback, heavily loaded host,
// load average ~120): a 1 MiB message sent and acknowledged over local
// delivery in 19.1 ms.
// Completed messages go to the endpoint inbox (at most 256 queued; a full
// inbox drops the completing fragment unacknowledged, so it is
// retransmitted).  Both mailboxes are bounded MPSC rings (core/queue.mlir,
// Vyukov's per-slot sequence numbers: O(1) lock-free posting from every
// receive task, one consumer) of node pointers.  No lost wake-up: a
// consumer re-arms its wait object (wait_reset), issues a seq_cst fence and
// checks its condition again before it waits; a producer changes the state
// (posting, or under the lock the consumer reads it with) before
// wait_wake, so either the consumer sees the change or the wake-up comes
// after the re-arm.  Each msg_send waits on its own message's wait object.
//
// Complexity: a fragment costs one AEAD pass (decrypting in place into the
// message buffer) plus O(log r) range-set work (r <= 64 ranges) and an
// O(k^2) SRPT grant pass over the peer's k <= 32 messages in reassembly; an
// ACK costs O(f) over the f fragments between the first unacknowledged
// one and the newest sent (loss detection) plus the ranges' fragments.
// Space: the receiver holds each message once (header 96 B + payload);
// the sender references the caller's buffer and keeps 16 B per fragment.
//
// Records (guest/layout/msg.mlir): endpoint @msg_ep (lock, socket, static
// key pair, peer count, closing flag, worker task, handshake mailbox and
// its wait object, inbox and its wait object, stats, port, incarnation,
// reassembly bytes, 64 peer pointers), peer @msg_peer (lock, id, public
// key, endpoint, role slots, 4 session pointers, pending initiator
// handshake, handshake owner flag and wait object, newest init timestamp,
// last completed initiator handshake; sender state under tx_lock;
// receiver state under rx_lock), session @msg_sess (indices, the two
// direction keys' ChaCha20-Poly1305 contexts (algo.aead_init, keyed once
// per session; a session whose contexts cannot be allocated is not
// created), send counter, creation time, replay lock, highest counter + 1
// and bitmap, initiator flag), @msg_out / @msg_frag (sender message),
// @msg_in (receiver message with its payload).
//
// API (errors are negative errno values):
//   msg_init(static_priv32|null, port) -> endpoint|null   null key: drawn
//       from rng_bytes; port 0: ephemeral
//   msg_close(ep)                  no other call on ep may be running and
//       every view must have been released
//   msg_public_key(ep, out32), msg_local_port(ep) -> port
//   msg_add_peer(ep, pub32, addr16|null, port) -> 0 | -EEXIST | -ENOSPC
//       (64 peers) | -ENOMEM; null address or port 0: endpoint learned on
//       contact
//   msg_send(ep, peer_pub32, buf, len, timeout_ns) -> 0 | -ENOENT (unknown
//       peer) | -EDESTADDRREQ (endpoint unknown) | -EMSGSIZE (len > 1 MiB)
//       | -EINVAL (timeout 0) | -ENOMEM | -ETIMEDOUT (handshake or
//       acknowledgement not complete in time; the receiver may still have
//       delivered it).  0: the peer delivered the message.  buf is read
//       until the call returns (no copy).  timeout < 0 waits forever; any
//       number of tasks may send concurrently, to one or several peers.
//   msg_recv_view(ep, from_pub_out32, ptr_out, timeout_ns) -> len |
//       -EAGAIN (timeout 0, nothing queued) | -ETIMEDOUT: the next
//       delivered message, *ptr_out = its bytes in the reassembly buffer
//       they were decrypted into (no copy), valid until msg_release.  One
//       receiver per endpoint.
//   msg_release(ptr)               frees a view and returns its bytes to
//       the endpoint's reassembly budget
//   msg_stat(ep, k): 0 messages delivered, 1 packets rejected (unknown or
//       expired session, bad tag, replay, malformed), 2 inits answered,
//       3 initiator handshakes completed, 4 handshake messages rejected,
//       5 inbox overflow, 6 handshake messages dropped (queue full or no
//       memory), 7 messages sent
//       (acknowledged), 8 data fragments sent, 9 fragments retransmitted,
//       10 retransmission timeouts, 11 fragments declared lost by SACK
//       (DupThresh / RACK), 12 duplicate fragments received, 13 ACKs sent,
//       14 ACKs received, 15 fragments refused by the reassembly budget,
//       16 sender waits for a grant, 17 congestion window reductions (loss
//       or delay), 18 sends failed (timeout), 19 sender-congested fragments
//       received
module {
  func.func private @pcpu_ctr_new(i64) -> !llvm.ptr
  func.func private @pcpu_ctr_free(!llvm.ptr)
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @label("ring0-msg/1")
  llvm.func @alloc(i64) -> !llvm.ptr
  func.func private @aead_new(i64, !llvm.ptr) -> !llvm.ptr
  func.func private @aead_free(!llvm.ptr)
  func.func private @aead_seal_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @mpsc_create(i64, i64) -> !llvm.ptr
  llvm.func @mpsc_destroy(!llvm.ptr)
  llvm.func @mpsc_push(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mpsc_pop(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @rcu_read_lock()
  llvm.func @rcu_read_unlock()
  llvm.func @call_rcu(!llvm.ptr, !llvm.ptr)
  llvm.func @synchronize_rcu()
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @civil_ns() -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @x25519_base(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @le32_ld(!llvm.ptr) -> i64
  llvm.func @le64_ld(!llvm.ptr) -> i64
  llvm.func @il_push_back(!llvm.ptr, !llvm.ptr)
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_next(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @rt_new(i64, i64) -> !llvm.ptr
  llvm.func @rt_free(!llvm.ptr)
  llvm.func @rt_add(!llvm.ptr, i64, i64) -> i64
  llvm.func @rt_remove(!llvm.ptr, i64, i64) -> i64
  llvm.func @rt_count(!llvm.ptr) -> i64
  llvm.func @rt_lo(!llvm.ptr, i64) -> i64
  llvm.func @rt_hi(!llvm.ptr, i64) -> i64
  llvm.func @rt_covers(!llvm.ptr, i64, i64) -> i1
  llvm.func @net_mtu() -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_set_class(!llvm.ptr, i64) -> i64
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_set_callback(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @udp_local_port(!llvm.ptr) -> i64
  llvm.func @noise_aead_seal(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_aead_open(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_ik_init(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @noise_ik_write1(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_ik_read1(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_ik_write2(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_ik_read2(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @noise_split(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @noise_hs_remote_static(!llvm.ptr) -> !llvm.ptr
  llvm.func @noise_hs_wipe(!llvm.ptr)
  llvm.func @noise_hs_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @noise_cs_take_aead(!llvm.ptr) -> !llvm.ptr
  llvm.func @noise_cs_clear(!llvm.ptr)

  //===-- helpers -------------------------------------------------------===//

  // Wire stores (little-endian, unaligned).
  func.func private @put8(%p: !llvm.ptr, %v: i64) {
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %p : i8, !llvm.ptr
    return
  }
  func.func private @put32(%p: !llvm.ptr, %v: i64) {
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %p {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }
  func.func private @put64(%p: !llvm.ptr, %v: i64) {
    llvm.store %v, %p {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @get8(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p : !llvm.ptr -> i8
    %w = arith.extui %v : i8 to i64
    return %w : i64
  }
  func.func private @stat(%ep: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %st = layout.load %ep, @msg_ep::@stats : !llvm.ptr -> !llvm.ptr
    func.call @pcpu_ctr_add(%st, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Address of a session slot / a peer pointer.
  func.func private @slot_ref(%peer: !llvm.ptr, %slot: i64) -> !llvm.ptr {
    %p = layout.addr %peer, @msg_peer::@sess[%slot] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @peer_at(%ep: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %v = layout.load %ep, @msg_ep::@peers[%id] : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }

  func.func private @sess_free(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %s, %null : !llvm.ptr
    scf.if %some {
      %sa = layout.load %s, @msg_sess::@send_aead : !llvm.ptr -> !llvm.ptr
      %ra = layout.load %s, @msg_sess::@recv_aead : !llvm.ptr -> !llvm.ptr
      algo.aead_free %sa
      algo.aead_free %ra
      %ssz = layout.size @msg_sess
      llvm.call @ct_wipe(%s, %ssz) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%s) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func private @sess_retire(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %s, %null : !llvm.ptr
    scf.if %some {
      %fp = work.fn_addr @sess_free
      llvm.call @call_rcu(%fp, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }
  func.func private @hs_free(%hs: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %hs, %null : !llvm.ptr
    scf.if %some {
      llvm.call @noise_hs_wipe(%hs) : (!llvm.ptr) -> ()
      llvm.call @free(%hs) : (!llvm.ptr) -> ()
    }
    return
  }

  // Takes the session out of a slot (peer lock held); null for slot -1.
  func.func private @slot_take(%peer: !llvm.ptr, %slot: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %valid = arith.cmpi sge, %slot, %c0 : i64
    %r = scf.if %valid -> (!llvm.ptr) {
      %ref = func.call @slot_ref(%peer, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = llvm.load %ref : !llvm.ptr -> !llvm.ptr
      llvm.store %null, %ref atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      scf.yield %s : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // First slot held by none of the three roles.
  func.func private @free_slot(%a: i64, %b: i64, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = layout.constant @MSG_SLOTS
    %none = arith.constant -1 : i64
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%f = %none) -> (i64) : i64 {
      %unset = arith.cmpi slt, %f, %c0 : i64
      %na = arith.cmpi ne, %i, %a : i64
      %nb = arith.cmpi ne, %i, %b : i64
      %nc = arith.cmpi ne, %i, %c : i64
      %x = arith.andi %na, %nb : i1
      %y = arith.andi %x, %nc : i1
      %take = arith.andi %unset, %y : i1
      %v = arith.select %take, %i, %f : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @new_index(%id: i64, %slot: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %mask = arith.constant 4294967040 : i64
    %r = llvm.call @rng_u64() : () -> i64
    %hi = arith.andi %r, %mask : i64
    %p = arith.shli %id, %c2 : i64
    %a = arith.ori %hi, %p : i64
    %idx = arith.ori %a, %slot : i64
    return %idx : i64
  }

  func.func private @find_peer(%ep: !llvm.ptr, %pub: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %ep, @msg_ep::@npeers atomic acquire : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%hit = %null) -> (!llvm.ptr) : i64 {
      %miss = llvm.icmp "eq" %hit, %null : !llvm.ptr
      %v = scf.if %miss -> (!llvm.ptr) {
        %p = func.call @peer_at(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = layout.addr %p, @msg_peer::@pub : !llvm.ptr
        %d = llvm.call @memcmp(%k, %pub, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z = arith.constant 0 : i32
        %eq = arith.cmpi eq, %d, %z : i32
        %s = arith.select %eq, %p, %null : !llvm.ptr
        scf.yield %s : !llvm.ptr
      } else {
        scf.yield %hit : !llvm.ptr
      }
      scf.yield %v : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Peer endpoint := (a16, port) (peer lock held).
  func.func private @set_endpoint(%peer: !llvm.ptr, %a: !llvm.ptr, %port: i64) {
    %pa = layout.addr %peer, @msg_peer::@addr : !llvm.ptr
    llvm.call @ipa_copy(%pa, %a) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %port, %peer, @msg_peer::@port : i64, !llvm.ptr
    return
  }

  // Copies the peer endpoint into a16; returns its port (0 = unknown).
  func.func private @get_endpoint(%peer: !llvm.ptr, %a: !llvm.ptr) -> i64 {
    %fl = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
    %pa = layout.addr %peer, @msg_peer::@addr : !llvm.ptr
    llvm.call @ipa_copy(%a, %pa) : (!llvm.ptr, !llvm.ptr) -> ()
    %port = layout.load %peer, @msg_peer::@port : !llvm.ptr -> i64
    llvm.call @spin_unlock_irqrestore(%peer, %fl) : (!llvm.ptr, i64) -> ()
    return %port : i64
  }

  // Fragment payload size towards address a: link MTU minus IPv4/IPv6,
  // UDP and transport overhead, at most what fits MSG_PKT_MAX.
  func.func private @frag_size(%a: !llvm.ptr) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %hw = layout.size @msg_wire_hdr
    %hf = layout.size @msg_data_frame
    %pmax = layout.constant @MSG_PKT_MAX
    %mtu = llvm.call @net_mtu() : () -> i64
    %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
    %ip = arith.select %v4, %c20, %c40 : i64
    %o1 = arith.addi %hw, %hf : i64
    %over = arith.addi %o1, %c16 : i64
    %m1 = arith.subi %mtu, %ip : i64
    %m2 = arith.subi %m1, %c8 : i64
    %m = arith.subi %m2, %over : i64
    %cap = arith.subi %pmax, %over : i64
    %r = arith.minsi %m, %cap : i64
    return %r : i64
  }

  // TAI64N of the civil clock (monotonic when there is none).
  func.func private @tai64n(%out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %bil = arith.constant 1000000000 : i64
    %base = arith.constant 4611686018427387914 : i64
    %civ = llvm.call @civil_ns() : () -> i64
    %ok = arith.cmpi sge, %civ, %c0 : i64
    %mono = llvm.call @monotonic_ns() : () -> i64
    %ns = arith.select %ok, %civ, %mono : i64
    %sec = arith.divui %ns, %bil : i64
    %frac = arith.remui %ns, %bil : i64
    %label = arith.addi %sec, %base : i64
    %be = llvm.intr.bswap(%label) : (i64) -> i64
    llvm.store %be, %out {alignment = 1 : i64} : i64, !llvm.ptr
    %f32 = arith.trunci %frac : i64 to i32
    %fbe = llvm.intr.bswap(%f32) : (i32) -> i32
    %p = llvm.getelementptr %out[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %fbe, %p {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }

  // Prologue "ring0-msg/1" || handshake header (5 bytes) into out.
  func.func private @prologue(%out: !llvm.ptr, %hdr: !llvm.ptr) {
    %c11 = arith.constant 11 : i64
    %hl = layout.size @msg_hs_hdr
    %l = llvm.mlir.addressof @label : !llvm.ptr
    %u = llvm.call @memcpy(%out, %l, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p = llvm.getelementptr %out[%c11] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @memcpy(%p, %hdr, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // Session from a completed handshake: the Split() keys' AEAD contexts;
  // null when out of memory.
  func.func private @sess_new(%hs: !llvm.ptr, %local: i64, %remote: i64, %initiator: i64) -> !llvm.ptr {
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %ssz = layout.size @msg_sess
    %csz = layout.size @msg_split
    %cs = llvm.alloca %csz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %zc = llvm.call @memset(%cs, %z8, %csz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %scs = layout.addr %cs, @msg_split::@send : !llvm.ptr
    %rcs = layout.addr %cs, @msg_split::@recv : !llvm.ptr
    llvm.call @noise_split(%hs, %scs, %rcs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %sa = llvm.call @noise_cs_take_aead(%scs) : (!llvm.ptr) -> !llvm.ptr
    %ra = llvm.call @noise_cs_take_aead(%rcs) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @noise_cs_clear(%scs) : (!llvm.ptr) -> ()
    llvm.call @noise_cs_clear(%rcs) : (!llvm.ptr) -> ()
    %s = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %ns = llvm.icmp "eq" %s, %null : !llvm.ptr
    %nsa = llvm.icmp "eq" %sa, %null : !llvm.ptr
    %nra = llvm.icmp "eq" %ra, %null : !llvm.ptr
    %b0 = arith.ori %ns, %nsa : i1
    %oom = arith.ori %b0, %nra : i1
    cf.cond_br %oom, ^fail, ^fill
  ^fail:
    algo.aead_free %sa
    algo.aead_free %ra
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %null : !llvm.ptr
  ^fill:
    layout.store %local, %s, @msg_sess::@local : i64, !llvm.ptr
    layout.store %remote, %s, @msg_sess::@remote : i64, !llvm.ptr
    layout.store %sa, %s, @msg_sess::@send_aead : !llvm.ptr, !llvm.ptr
    layout.store %ra, %s, @msg_sess::@recv_aead : !llvm.ptr, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    layout.store %now, %s, @msg_sess::@created : i64, !llvm.ptr
    layout.store %initiator, %s, @msg_sess::@initiator : i64, !llvm.ptr
    return %s : !llvm.ptr
  }

  // Posts node to mailbox q (an @mpsc of pointers) and wakes its consumer
  // waiting on w; false (nothing posted) when the mailbox is full.
  func.func private @mb_post(%q: !llvm.ptr, %node: !llvm.ptr, %w: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %node, %e : !llvm.ptr, !llvm.ptr
    %r = llvm.call @mpsc_push(%q, %e) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      llvm.fence seq_cst
      work.wake %w, %c0
    }
    return %ok : i1
  }

  // The next node of mailbox q, or null.
  func.func private @mb_take(%q: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %e = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = llvm.call @mpsc_pop(%q, %e) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %n = llvm.load %e : !llvm.ptr -> !llvm.ptr
    %node = arith.select %ok, %n, %null : !llvm.ptr
    return %node : !llvm.ptr
  }

  // The next node of mailbox q, or null after re-arming w (the consumer
  // then waits on w).
  func.func private @mb_take_or_arm(%q: !llvm.ptr, %w: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %n0 = func.call @mb_take(%q) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %n0, %null : !llvm.ptr
    %n = scf.if %none -> (!llvm.ptr) {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      llvm.fence seq_cst
      %n1 = func.call @mb_take(%q) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %n1 : !llvm.ptr
    } else {
      scf.yield %n0 : !llvm.ptr
    }
    return %n : !llvm.ptr
  }

  // RFC 6479 sliding window: true when counter ctr is fresh (and records
  // it).  t = ctr + 1 so that 0 means "nothing received".
  func.func private @replay_ok(%s: !llvm.ptr, %ctr: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %window = arith.constant 1984 : i64
    // REJECT_AFTER_MESSAGES = 2^64 - 2048 - 1.
    %limit = arith.constant -2049 : i64
    %lk = layout.addr %s, @msg_sess::@replay_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %max = layout.load %s, @msg_sess::@replay_max : !llvm.ptr -> i64
    %t = arith.addi %ctr, %c1 : i64
    %spent = arith.cmpi uge, %ctr, %limit : i64
    %tw = arith.addi %t, %window : i64
    %old = arith.cmpi ult, %tw, %max : i64
    %bad = arith.ori %spent, %old : i1
    %ok = scf.if %bad -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %idx = arith.shrui %t, %c6 : i64
      %ahead = arith.cmpi ugt, %t, %max : i64
      scf.if %ahead {
        %cur = arith.shrui %max, %c6 : i64
        %diff = arith.subi %idx, %cur : i64
        %top = arith.minui %diff, %c32 : i64
        %end = arith.addi %top, %c1 : i64
        scf.for %i = %c1 to %end step %c1 : i64 {
          %w = arith.addi %cur, %i : i64
          %wi = arith.andi %w, %c31 : i64
          layout.store %c0, %s, @msg_sess::@replay_bitmap[%wi] : i64, !llvm.ptr
        }
        layout.store %t, %s, @msg_sess::@replay_max : i64, !llvm.ptr
      }
      %word = arith.andi %idx, %c31 : i64
      %bit = arith.andi %t, %c63 : i64
      %v = layout.load %s, @msg_sess::@replay_bitmap[%word] : !llvm.ptr -> i64
      %m = arith.shli %c1, %bit : i64
      %seen = arith.andi %v, %m : i64
      %nv = arith.ori %v, %m : i64
      layout.store %nv, %s, @msg_sess::@replay_bitmap[%word] : i64, !llvm.ptr
      %fresh = arith.cmpi eq, %seen, %c0 : i64
      scf.yield %fresh : i1
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %ok : i1
  }

  // An authentic transport packet on peer slot: a pending responder
  // session becomes cur (its previous prev is retired) and the endpoint
  // follows the sender.
  func.func private @confirm(%peer: !llvm.ptr, %slot: i64, %from: !llvm.ptr, %port: i64) {
    %none = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
    %presp = layout.load %peer, @msg_peer::@presp : !llvm.ptr -> i64
    %pend = arith.cmpi eq, %presp, %slot : i64
    %victim = scf.if %pend -> (!llvm.ptr) {
      %oldprev = layout.load %peer, @msg_peer::@prev : !llvm.ptr -> i64
      %cur = layout.load %peer, @msg_peer::@cur : !llvm.ptr -> i64
      %v = func.call @slot_take(%peer, %oldprev) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %cur, %peer, @msg_peer::@prev : i64, !llvm.ptr
      layout.store %slot, %peer, @msg_peer::@cur atomic release : i64, !llvm.ptr
      layout.store %none, %peer, @msg_peer::@presp : i64, !llvm.ptr
      scf.yield %v : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    func.call @set_endpoint(%peer, %from, %port) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @spin_unlock_irqrestore(%peer, %fl) : (!llvm.ptr, i64) -> ()
    func.call @sess_retire(%victim) : (!llvm.ptr) -> ()
    return
  }

  // The peer's current sending session when younger than
  // REKEY_AFTER_TIME (120 s) and below REKEY_AFTER_MESSAGES (2^60
  // packets); null when a handshake is needed.  RCU read side.
  func.func private @send_sess(%peer: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %rekey_after = arith.constant 120000000000 : i64
    %rekey_msgs = arith.constant 1152921504606846976 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cur = layout.load %peer, @msg_peer::@cur atomic acquire : !llvm.ptr -> i64
    %has = arith.cmpi sge, %cur, %c0 : i64
    %s = scf.if %has -> (!llvm.ptr) {
      %ref = func.call @slot_ref(%peer, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = llvm.load %ref atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      scf.yield %v : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %live = llvm.icmp "ne" %s, %null : !llvm.ptr
    %r = scf.if %live -> (!llvm.ptr) {
      %born = layout.load %s, @msg_sess::@created : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %age = arith.subi %now, %born : i64
      %fresh = arith.cmpi slt, %age, %rekey_after : i64
      %ctr = layout.load %s, @msg_sess::@send_ctr atomic monotonic : !llvm.ptr -> i64
      %under = arith.cmpi ult, %ctr, %rekey_msgs : i64
      %ok = arith.andi %fresh, %under : i1
      %v = arith.select %ok, %s, %null : !llvm.ptr
      scf.yield %v : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Seals a transport packet under session s into pkt: header, frame
  // (fr, flen bytes, the associated data), ENC(payload pt, plen), tag.
  // Returns the packet length.
  func.func private @seal(%s: !llvm.ptr, %pkt: !llvm.ptr, %fr: !llvm.ptr, %flen: i64, %pt: !llvm.ptr, %plen: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %cp = layout.addr %s, @msg_sess::@send_ctr : !llvm.ptr
    %ctr = llvm.atomicrmw add %cp, %c1 monotonic : !llvm.ptr, i64
    %hs = layout.addr %pkt, @msg_wire_hdr::@hs : !llvm.ptr
    %tp = layout.addr %hs, @msg_hs_hdr::@type : !llvm.ptr
    func.call @put8(%tp, %c3) : (!llvm.ptr, i64) -> ()
    %remote = layout.load %s, @msg_sess::@remote : !llvm.ptr -> i64
    %ip = layout.addr %hs, @msg_hs_hdr::@index : !llvm.ptr
    func.call @put32(%ip, %remote) : (!llvm.ptr, i64) -> ()
    %np = layout.addr %pkt, @msg_wire_hdr::@ctr : !llvm.ptr
    func.call @put64(%np, %ctr) : (!llvm.ptr, i64) -> ()
    %hw = layout.size @msg_wire_hdr
    %fp = llvm.getelementptr %pkt[%hw] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%fp, %fr, %flen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %out = llvm.getelementptr %fp[%flen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sk = layout.load %s, @msg_sess::@send_aead : !llvm.ptr -> !llvm.ptr
    %x = llvm.call @noise_aead_seal(%sk, %ctr, %fp, %flen, %pt, %plen, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a = arith.addi %hw, %flen : i64
    %b = arith.addi %a, %plen : i64
    %n = arith.addi %b, %c16 : i64
    return %n : i64
  }

  //===-- receiver: reassembly, duplicates, grants ----------------------===//

  // Word and mask of message ID seq in the peer's completed-ID window.
  func.func private @done_bit(%peer: !llvm.ptr, %seq: i64) -> (!llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %w = layout.constant @MSG_SEQ_WINDOW
    %wm = arith.subi %w, %c1 : i64
    %b = arith.andi %seq, %wm : i64
    %wi = arith.shrui %b, %c6 : i64
    %p = layout.addr %peer, @msg_peer::@rx_done[%wi] : !llvm.ptr
    %bit = arith.andi %b, %c63 : i64
    %m = arith.shli %c1, %bit : i64
    return %p, %m : !llvm.ptr, i64
  }

  func.func private @clear_done(%peer: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      layout.store %c0, %peer, @msg_peer::@rx_done[%i] : i64, !llvm.ptr
    }
    return
  }

  // Frees inbound message e (unlinked) and returns its bytes to the
  // endpoint's reassembly budget.
  func.func private @in_free(%e: !llvm.ptr) {
    %rt = layout.load %e, @msg_in::@ranges : !llvm.ptr -> !llvm.ptr
    llvm.call @rt_free(%rt) : (!llvm.ptr) -> ()
    %ep = layout.load %e, @msg_in::@ep : !llvm.ptr -> !llvm.ptr
    %sz = layout.load %e, @msg_in::@size : !llvm.ptr -> i64
    %mp = layout.addr %ep, @msg_ep::@rx_mem : !llvm.ptr
    %o = llvm.atomicrmw sub %mp, %sz monotonic : !llvm.ptr, i64
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    return
  }

  // Unlinks e from the peer's reassembly list (rx_lock held).  @msg_in
  // starts with its list node, so a node is its record.
  func.func private @in_unlink(%peer: !llvm.ptr, %e: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %n = layout.addr %e, @msg_in::@node : !llvm.ptr
    llvm.call @il_remove(%n) : (!llvm.ptr) -> ()
    %k = layout.load %peer, @msg_peer::@rx_count : !llvm.ptr -> i64
    %k1 = arith.subi %k, %c1 : i64
    layout.store %k1, %peer, @msg_peer::@rx_count : i64, !llvm.ptr
    return
  }

  func.func private @in_link(%peer: !llvm.ptr, %e: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %h = layout.addr %peer, @msg_peer::@rx_list : !llvm.ptr
    %n = layout.addr %e, @msg_in::@node : !llvm.ptr
    llvm.call @il_push_back(%h, %n) : (!llvm.ptr, !llvm.ptr) -> ()
    %k = layout.load %peer, @msg_peer::@rx_count : !llvm.ptr -> i64
    %k1 = arith.addi %k, %c1 : i64
    layout.store %k1, %peer, @msg_peer::@rx_count : i64, !llvm.ptr
    return
  }

  // Frees the peer's messages in reassembly with an ID below low, or all
  // of them: their sender abandoned them (rx_lock held).
  func.func private @drop_below(%peer: !llvm.ptr, %low: i64, %all: i1) {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = layout.addr %peer, @msg_peer::@rx_list : !llvm.ptr
    %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    %u = scf.while (%n = %first) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %n, %null : !llvm.ptr
      scf.condition(%more) %n : !llvm.ptr
    } do {
    ^bb0(%e: !llvm.ptr):
      %nx = llvm.call @il_next(%h, %e) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %seq = layout.load %e, @msg_in::@seq : !llvm.ptr -> i64
      %below = arith.cmpi ult, %seq, %low : i64
      %kill = arith.ori %below, %all : i1
      scf.if %kill {
        func.call @in_unlink(%peer, %e) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @in_free(%e) : (!llvm.ptr) -> ()
      }
      scf.yield %nx : !llvm.ptr
    }
    return
  }

  // Follows the sender's incarnation and low mark (rx_lock held): a new
  // incarnation (a restarted sender) resets the window and frees its
  // predecessor's partial messages; a higher low mark slides the window
  // and frees messages the sender gave up.
  func.func private @sync_sender(%peer: !llvm.ptr, %inc: i64, %low: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %w = layout.constant @MSG_SEQ_WINDOW
    %rinc = layout.load %peer, @msg_peer::@rx_inc : !llvm.ptr -> i64
    %fresh = arith.cmpi ne, %rinc, %inc : i64
    scf.if %fresh {
      func.call @drop_below(%peer, %c0, %true) : (!llvm.ptr, i64, i1) -> ()
      func.call @clear_done(%peer) : (!llvm.ptr) -> ()
      layout.store %inc, %peer, @msg_peer::@rx_inc : i64, !llvm.ptr
      layout.store %low, %peer, @msg_peer::@rx_base : i64, !llvm.ptr
    } else {
      %base = layout.load %peer, @msg_peer::@rx_base : !llvm.ptr -> i64
      %adv = arith.cmpi ugt, %low, %base : i64
      scf.if %adv {
        %d = arith.subi %low, %base : i64
        %far = arith.cmpi uge, %d, %w : i64
        scf.if %far {
          func.call @clear_done(%peer) : (!llvm.ptr) -> ()
        } else {
          scf.for %i = %c0 to %d step %c1 : i64 {
            %q = arith.addi %base, %i : i64
            %pm:2 = func.call @done_bit(%peer, %q) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
            %v = llvm.load %pm#0 : !llvm.ptr -> i64
            %all = arith.constant -1 : i64
            %nm = arith.xori %pm#1, %all : i64
            %nv = arith.andi %v, %nm : i64
            llvm.store %nv, %pm#0 : i64, !llvm.ptr
          }
        }
        layout.store %low, %peer, @msg_peer::@rx_base : i64, !llvm.ptr
        func.call @drop_below(%peer, %low, %false) : (!llvm.ptr, i64, i1) -> ()
      }
    }
    return
  }

  // The peer's message seq in reassembly, or null (rx_lock held).
  func.func private @find_in(%peer: !llvm.ptr, %seq: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = layout.addr %peer, @msg_peer::@rx_list : !llvm.ptr
    %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    %r:2 = scf.while (%n = %first, %hit = %null) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
      %more = llvm.icmp "ne" %n, %null : !llvm.ptr
      %miss = llvm.icmp "eq" %hit, %null : !llvm.ptr
      %go = arith.andi %more, %miss : i1
      scf.condition(%go) %n, %hit : !llvm.ptr, !llvm.ptr
    } do {
    ^bb0(%e: !llvm.ptr, %h0: !llvm.ptr):
      %s = layout.load %e, @msg_in::@seq : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %s, %seq : i64
      %v = arith.select %eq, %e, %null : !llvm.ptr
      %nx = llvm.call @il_next(%h, %e) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %nx, %v : !llvm.ptr, !llvm.ptr
    }
    return %r#1 : !llvm.ptr
  }

  // Admits message seq of mlen bytes into reassembly: one allocation of
  // header + payload charged to the endpoint budget, an exact range set,
  // the unscheduled prefix granted.  Null when the peer has MSG_RX_MSGS
  // messages in reassembly, the budget is exhausted or memory runs out
  // (rx_lock held).
  func.func private @admit(%ep: !llvm.ptr, %peer: !llvm.ptr, %seq: i64, %mlen: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %maxn = layout.constant @MSG_RX_MSGS
    %budget = layout.constant @MSG_RX_MEM
    %nr = layout.constant @MSG_RX_RANGES
    %pol = layout.constant @RT_FAIL
    %un = layout.constant @MSG_UNSCHED
    %hsz = layout.size @msg_in
    %k = layout.load %peer, @msg_peer::@rx_count : !llvm.ptr -> i64
    %room = arith.cmpi ult, %k, %maxn : i64
    %r = scf.if %room -> (!llvm.ptr) {
      %size = arith.addi %hsz, %mlen : i64
      %mp = layout.addr %ep, @msg_ep::@rx_mem : !llvm.ptr
      %old = llvm.atomicrmw add %mp, %size monotonic : !llvm.ptr, i64
      %tot = arith.addi %old, %size : i64
      %fits = arith.cmpi ule, %tot, %budget : i64
      %r2 = scf.if %fits -> (!llvm.ptr) {
        %e = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        %rt = llvm.call @rt_new(%nr, %pol) : (i64, i64) -> !llvm.ptr
        %ne = llvm.icmp "eq" %e, %null : !llvm.ptr
        %nrt = llvm.icmp "eq" %rt, %null : !llvm.ptr
        %oom = arith.ori %ne, %nrt : i1
        %r3 = scf.if %oom -> (!llvm.ptr) {
          llvm.call @rt_free(%rt) : (!llvm.ptr) -> ()
          scf.if %nrt {
          } else {
            llvm.call @free(%e) : (!llvm.ptr) -> ()
          }
          %u = llvm.atomicrmw sub %mp, %size monotonic : !llvm.ptr, i64
          scf.yield %null : !llvm.ptr
        } else {
          layout.store %ep, %e, @msg_in::@ep : !llvm.ptr, !llvm.ptr
          layout.store %peer, %e, @msg_in::@peer : !llvm.ptr, !llvm.ptr
          layout.store %seq, %e, @msg_in::@seq : i64, !llvm.ptr
          layout.store %mlen, %e, @msg_in::@len : i64, !llvm.ptr
          %g = arith.minui %mlen, %un : i64
          layout.store %g, %e, @msg_in::@grant : i64, !llvm.ptr
          layout.store %c0, %e, @msg_in::@rcvd : i64, !llvm.ptr
          layout.store %rt, %e, @msg_in::@ranges : !llvm.ptr, !llvm.ptr
          layout.store %size, %e, @msg_in::@size : i64, !llvm.ptr
          layout.store %c0, %e, @msg_in::@mark : i64, !llvm.ptr
          func.call @in_link(%peer, %e) : (!llvm.ptr, !llvm.ptr) -> ()
          scf.yield %e : !llvm.ptr
        }
        scf.yield %r3 : !llvm.ptr
      } else {
        %u = llvm.atomicrmw sub %mp, %size monotonic : !llvm.ptr, i64
        scf.yield %null : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Bytes covered by a range set.
  func.func private @rt_bytes(%rt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.call @rt_count(%rt) : (!llvm.ptr) -> i64
    %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %lo = llvm.call @rt_lo(%rt, %i) : (!llvm.ptr, i64) -> i64
      %hi = llvm.call @rt_hi(%rt, %i) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %hi, %lo : i64
      %a = arith.addi %acc, %d : i64
      scf.yield %a : i64
    }
    return %s : i64
  }

  // ACK frame into slot b (@msg_ack_buf): message seq of incarnation inc,
  // the grant, and the first MSG_SACK_MAX ranges of rt, or [0, mlen) for
  // a delivered message (rt null).
  func.func private @ack_build(%b: !llvm.ptr, %inc: i64, %seq: i64, %grant: i64, %rt: !llvm.ptr, %mlen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %smax = layout.constant @MSG_SACK_MAX
    %fh = layout.size @msg_ack_frame
    %ssz = layout.size @msg_sack
    %f = layout.addr %b, @msg_ack_buf::@frame : !llvm.ptr
    %kp = layout.addr %f, @msg_ack_frame::@kind : !llvm.ptr
    func.call @put8(%kp, %c2) : (!llvm.ptr, i64) -> ()
    %ip = layout.addr %f, @msg_ack_frame::@inc : !llvm.ptr
    func.call @put32(%ip, %inc) : (!llvm.ptr, i64) -> ()
    %sp = layout.addr %f, @msg_ack_frame::@seq : !llvm.ptr
    func.call @put64(%sp, %seq) : (!llvm.ptr, i64) -> ()
    %gp = layout.addr %f, @msg_ack_frame::@grant : !llvm.ptr
    func.call @put32(%gp, %grant) : (!llvm.ptr, i64) -> ()
    %rs = llvm.getelementptr %f[%fh] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %done = llvm.icmp "eq" %rt, %null : !llvm.ptr
    %n = scf.if %done -> (i64) {
      %lp = layout.addr %rs, @msg_sack::@lo : !llvm.ptr
      func.call @put32(%lp, %c0) : (!llvm.ptr, i64) -> ()
      %hp = layout.addr %rs, @msg_sack::@hi : !llvm.ptr
      func.call @put32(%hp, %mlen) : (!llvm.ptr, i64) -> ()
      scf.yield %c1 : i64
    } else {
      %cnt = llvm.call @rt_count(%rt) : (!llvm.ptr) -> i64
      %k = arith.minui %cnt, %smax : i64
      scf.for %i = %c0 to %k step %c1 : i64 {
        %o = arith.muli %i, %ssz : i64
        %r = llvm.getelementptr %rs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lo = llvm.call @rt_lo(%rt, %i) : (!llvm.ptr, i64) -> i64
        %hi = llvm.call @rt_hi(%rt, %i) : (!llvm.ptr, i64) -> i64
        %lp = layout.addr %r, @msg_sack::@lo : !llvm.ptr
        func.call @put32(%lp, %lo) : (!llvm.ptr, i64) -> ()
        %hp = layout.addr %r, @msg_sack::@hi : !llvm.ptr
        func.call @put32(%hp, %hi) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %k : i64
    }
    %np = layout.addr %f, @msg_ack_frame::@n : !llvm.ptr
    func.call @put8(%np, %n) : (!llvm.ptr, i64) -> ()
    %rl = arith.muli %n, %ssz : i64
    %flen = arith.addi %fh, %rl : i64
    layout.store %flen, %b, @msg_ack_buf::@len : i64, !llvm.ptr
    return
  }

  // SIRD per-sender credit (rx_lock held): multiplicative decrease by 1/16
  // for a fragment flagged sender-congested, otherwise additive increase
  // by n^2 / credit (about one fragment per credit's worth of data).
  func.func private @credit_update(%ep: !llvm.ptr, %peer: !llvm.ptr, %congested: i1, %n: i64) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c19 = arith.constant 19 : i64
    %lo = layout.constant @MSG_CREDIT_MIN
    %hi = layout.constant @MSG_CREDIT_MAX
    %cr = layout.load %peer, @msg_peer::@rx_credit : !llvm.ptr -> i64
    %v = scf.if %congested -> (i64) {
      func.call @stat(%ep, %c19) : (!llvm.ptr, i64) -> ()
      %cut = arith.shrui %cr, %c4 : i64
      %d = arith.subi %cr, %cut : i64
      %m = arith.maxsi %d, %lo : i64
      scf.yield %m : i64
    } else {
      %sq = arith.muli %n, %n : i64
      %inc0 = arith.divui %sq, %cr : i64
      %inc = arith.maxui %inc0, %c1 : i64
      %a = arith.addi %cr, %inc : i64
      %m = arith.minsi %a, %hi : i64
      scf.yield %m : i64
    }
    layout.store %v, %peer, @msg_peer::@rx_credit : i64, !llvm.ptr
    return
  }

  // Homa-style grants in SRPT order within the peer's credit (rx_lock
  // held): every message in reassembly, fewest remaining bytes first, is
  // granted up to received + MSG_GRANT_STEP while the peer's outstanding
  // grants (granted, not received) stay within its credit.  ACK frames for
  // messages other than cur whose grant rose go to slots[0, max); returns
  // their number.  O(k^2) for k messages.
  func.func private @grant_pass(%peer: !llvm.ptr, %cur: !llvm.ptr, %inc: i64, %slots: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %big = arith.constant 9223372036854775807 : i64
    %step = layout.constant @MSG_GRANT_STEP
    %bsz = layout.size @msg_ack_buf
    %h = layout.addr %peer, @msg_peer::@rx_list : !llvm.ptr
    %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    // Outstanding grants.
    %out:2 = scf.while (%n = %first, %acc = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %n, %null : !llvm.ptr
      scf.condition(%more) %n, %acc : !llvm.ptr, i64
    } do {
    ^bb0(%e: !llvm.ptr, %a: i64):
      %g = layout.load %e, @msg_in::@grant : !llvm.ptr -> i64
      %rc = layout.load %e, @msg_in::@rcvd : !llvm.ptr -> i64
      %d = arith.subi %g, %rc : i64
      %dp = arith.maxsi %d, %c0 : i64
      %a2 = arith.addi %a, %dp : i64
      %nx = llvm.call @il_next(%h, %e) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %nx, %a2 : !llvm.ptr, i64
    }
    %credit = layout.load %peer, @msg_peer::@rx_credit : !llvm.ptr -> i64
    %avail0 = arith.subi %credit, %out#1 : i64
    %mk0 = layout.load %peer, @msg_peer::@rx_mark : !llvm.ptr -> i64
    %mark = arith.addi %mk0, %c1 : i64
    layout.store %mark, %peer, @msg_peer::@rx_mark : i64, !llvm.ptr
    %k = layout.load %peer, @msg_peer::@rx_count : !llvm.ptr -> i64
    %res:2 = scf.for %i = %c0 to %k step %c1 iter_args(%avail = %avail0, %nx = %c0) -> (i64, i64) : i64 {
      %has = arith.cmpi sgt, %avail, %c0 : i64
      %r:2 = scf.if %has -> (i64, i64) {
        // Unvisited message with the fewest remaining bytes.
        %best:3 = scf.while (%n = %first, %b = %null, %bl = %big) : (!llvm.ptr, !llvm.ptr, i64) -> (!llvm.ptr, !llvm.ptr, i64) {
          %more = llvm.icmp "ne" %n, %null : !llvm.ptr
          scf.condition(%more) %n, %b, %bl : !llvm.ptr, !llvm.ptr, i64
        } do {
        ^bb0(%e: !llvm.ptr, %b0: !llvm.ptr, %bl0: i64):
          %m = layout.load %e, @msg_in::@mark : !llvm.ptr -> i64
          %fresh = arith.cmpi ne, %m, %mark : i64
          %ln = layout.load %e, @msg_in::@len : !llvm.ptr -> i64
          %rc = layout.load %e, @msg_in::@rcvd : !llvm.ptr -> i64
          %left = arith.subi %ln, %rc : i64
          %less = arith.cmpi slt, %left, %bl0 : i64
          %take = arith.andi %fresh, %less : i1
          %b1 = arith.select %take, %e, %b0 : !llvm.ptr
          %bl1 = arith.select %take, %left, %bl0 : i64
          %nn = llvm.call @il_next(%h, %e) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %nn, %b1, %bl1 : !llvm.ptr, !llvm.ptr, i64
        }
        %found = llvm.icmp "ne" %best#1, %null : !llvm.ptr
        %r2:2 = scf.if %found -> (i64, i64) {
          layout.store %mark, %best#1, @msg_in::@mark : i64, !llvm.ptr
          %ln = layout.load %best#1, @msg_in::@len : !llvm.ptr -> i64
          %rc = layout.load %best#1, @msg_in::@rcvd : !llvm.ptr -> i64
          %g = layout.load %best#1, @msg_in::@grant : !llvm.ptr -> i64
          %t0 = arith.addi %rc, %step : i64
          %target = arith.minui %t0, %ln : i64
          %want = arith.subi %target, %g : i64
          %give = arith.minsi %want, %avail : i64
          %pos = arith.cmpi sgt, %give, %c0 : i64
          %r3:2 = scf.if %pos -> (i64, i64) {
            %g2 = arith.addi %g, %give : i64
            layout.store %g2, %best#1, @msg_in::@grant : i64, !llvm.ptr
            %av2 = arith.subi %avail, %give : i64
            %other = llvm.icmp "ne" %best#1, %cur : !llvm.ptr
            %room = arith.cmpi slt, %nx, %max : i64
            %emit = arith.andi %other, %room : i1
            %nx2 = scf.if %emit -> (i64) {
              %o = arith.muli %nx, %bsz : i64
              %sl = llvm.getelementptr %slots[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %seq = layout.load %best#1, @msg_in::@seq : !llvm.ptr -> i64
              %rt = layout.load %best#1, @msg_in::@ranges : !llvm.ptr -> !llvm.ptr
              func.call @ack_build(%sl, %inc, %seq, %g2, %rt, %ln) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
              %n1 = arith.addi %nx, %c1 : i64
              scf.yield %n1 : i64
            } else {
              scf.yield %nx : i64
            }
            scf.yield %av2, %nx2 : i64, i64
          } else {
            scf.yield %avail, %nx : i64, i64
          }
          scf.yield %r3#0, %r3#1 : i64, i64
        } else {
          scf.yield %avail, %nx : i64, i64
        }
        scf.yield %r2#0, %r2#1 : i64, i64
      } else {
        scf.yield %avail, %nx : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    return %res#1 : i64
  }

  // Seals ACK slot b under session s and sends it to (to, port).
  func.func private @ack_send(%ep: !llvm.ptr, %s: !llvm.ptr, %b: !llvm.ptr, %to: !llvm.ptr, %port: i64) {
    %c0 = arith.constant 0 : i64
    %c13 = arith.constant 13 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pmax = layout.constant @MSG_PKT_MAX
    %pkt = llvm.alloca %pmax x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %f = layout.addr %b, @msg_ack_buf::@frame : !llvm.ptr
    %flen = layout.load %b, @msg_ack_buf::@len : !llvm.ptr -> i64
    %n = func.call @seal(%s, %pkt, %f, %flen, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sock = layout.load %ep, @msg_ep::@sock atomic acquire : !llvm.ptr -> !llvm.ptr
    %x = llvm.call @udp_sendto(%sock, %to, %port, %pkt, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @stat(%ep, %c13) : (!llvm.ptr, i64) -> ()
    return
  }

  // DATA frame on session slot s of peer (receive task, RCU read side).
  // Returns 0 authentic, 1 rejected (bad tag, replay, malformed), 2 not
  // processed (no room in reassembly).  The fragment decrypts straight
  // into its message's buffer; every authentic fragment is acknowledged
  // (SACK + grant), duplicates included, and confirms the session before
  // anything is delivered (so the application's reply finds it current).
  func.func private @rx_frag(%ep: !llvm.ptr, %peer: !llvm.ptr, %s: !llvm.ptr, %slot: i64, %data: !llvm.ptr, %len: i64, %from: !llvm.ptr, %port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %mmax = layout.constant @MSG_MAX_LEN
    %win = layout.constant @MSG_SEQ_WINDOW
    %batch = layout.constant @MSG_ACK_BATCH
    %pmax = layout.constant @MSG_PKT_MAX
    %hw = layout.size @msg_wire_hdr
    %hf = layout.size @msg_data_frame
    %hin = layout.size @msg_in
    %bsz = layout.size @msg_ack_buf
    %nslots = arith.addi %batch, %c1 : i64
    %sbytes = arith.muli %nslots, %bsz : i64
    %slots = llvm.alloca %sbytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %scratch = llvm.alloca %pmax x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %extra = llvm.getelementptr %slots[%bsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = layout.addr %data, @msg_wire_hdr::@ctr : !llvm.ptr
    %ctr = llvm.call @le64_ld(%cp) : (!llvm.ptr) -> i64
    %f = llvm.getelementptr %data[%hw] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %flp = layout.addr %f, @msg_data_frame::@flags : !llvm.ptr
    %flags = func.call @get8(%flp) : (!llvm.ptr) -> i64
    %inp = layout.addr %f, @msg_data_frame::@inc : !llvm.ptr
    %inc = llvm.call @le32_ld(%inp) : (!llvm.ptr) -> i64
    %sqp = layout.addr %f, @msg_data_frame::@seq : !llvm.ptr
    %seq = llvm.call @le64_ld(%sqp) : (!llvm.ptr) -> i64
    %lwp = layout.addr %f, @msg_data_frame::@low : !llvm.ptr
    %low = llvm.call @le64_ld(%lwp) : (!llvm.ptr) -> i64
    %lnp = layout.addr %f, @msg_data_frame::@len : !llvm.ptr
    %mlen = llvm.call @le32_ld(%lnp) : (!llvm.ptr) -> i64
    %ofp = layout.addr %f, @msg_data_frame::@off : !llvm.ptr
    %off = llvm.call @le32_ld(%ofp) : (!llvm.ptr) -> i64
    %ct = llvm.getelementptr %f[%hf] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h2 = arith.addi %hw, %hf : i64
    %ctlen = arith.subi %len, %h2 : i64
    %plen = arith.subi %ctlen, %c16 : i64
    %end = arith.addi %off, %plen : i64
    %small = arith.cmpi ule, %mlen, %mmax : i64
    %inside = arith.cmpi ule, %end, %mlen : i64
    %lowok = arith.cmpi ule, %low, %seq : i64
    %s1 = arith.andi %small, %inside : i1
    %sane = arith.andi %s1, %lowok : i1
    %fb = arith.andi %flags, %c1 : i64
    %congested = arith.cmpi ne, %fb, %c0 : i64
    %rk = layout.load %s, @msg_sess::@recv_aead : !llvm.ptr -> !llvm.ptr
    %rxl = layout.addr %peer, @msg_peer::@rx_lock : !llvm.ptr
    cf.cond_br %sane, ^locked, ^bad
  ^bad:
    return %c1 : i64
  ^locked:
    %fl = llvm.call @spin_lock_irqsave(%rxl) : (!llvm.ptr) -> i64
    func.call @sync_sender(%peer, %inc, %low) : (!llvm.ptr, i64, i64) -> ()
    %base = layout.load %peer, @msg_peer::@rx_base : !llvm.ptr -> i64
    %old = arith.cmpi ult, %seq, %base : i64
    %rel = arith.subi %seq, %base : i64
    %ahead0 = arith.cmpi uge, %rel, %win : i64
    %notold = arith.xori %old, %true : i1
    %ahead = arith.andi %ahead0, %notold : i1
    %pm:2 = func.call @done_bit(%peer, %seq) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %dw = llvm.load %pm#0 : !llvm.ptr -> i64
    %db = arith.andi %dw, %pm#1 : i64
    %set = arith.cmpi ne, %db, %c0 : i64
    %inwin = arith.xori %ahead, %true : i1
    %d1 = arith.andi %set, %inwin : i1
    %delivered = arith.ori %old, %d1 : i1
    cf.cond_br %delivered, ^dup_done, ^live
  ^dup_done:
    // Already delivered (or abandoned by the sender): ACK [0, len).
    %r0 = llvm.call @noise_aead_open(%rk, %ctr, %f, %hf, %ct, %ctlen, %scratch) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = arith.cmpi sge, %r0, %c0 : i64
    %ok0 = scf.if %a0 -> (i1) {
      %fr = func.call @replay_ok(%s, %ctr) : (!llvm.ptr, i64) -> i1
      scf.yield %fr : i1
    } else {
      %f0 = arith.constant false
      scf.yield %f0 : i1
    }
    scf.if %ok0 {
      func.call @confirm(%peer, %slot, %from, %port) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @ack_build(%slots, %inc, %seq, %mlen, %null, %mlen) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
      func.call @stat(%ep, %c12) : (!llvm.ptr, i64) -> ()
    }
    %st0 = arith.select %ok0, %c0, %c1 : i64
    %n0 = arith.extui %ok0 : i1 to i64
    cf.br ^out(%st0, %n0, %c0 : i64, i64, i64)
  ^live:
    cf.cond_br %ahead, ^out(%c1, %c0, %c0 : i64, i64, i64), ^find
  ^find:
    %e0 = func.call @find_in(%peer, %seq) : (!llvm.ptr, i64) -> !llvm.ptr
    %isnew = llvm.icmp "eq" %e0, %null : !llvm.ptr
    %e = scf.if %isnew -> (!llvm.ptr) {
      %a = func.call @admit(%ep, %peer, %seq, %mlen) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
      scf.yield %a : !llvm.ptr
    } else {
      scf.yield %e0 : !llvm.ptr
    }
    %none = llvm.icmp "eq" %e, %null : !llvm.ptr
    cf.cond_br %none, ^full, ^have
  ^full:
    func.call @stat(%ep, %c15) : (!llvm.ptr, i64) -> ()
    cf.br ^out(%c2, %c0, %c0 : i64, i64, i64)
  ^have:
    %elen = layout.load %e, @msg_in::@len : !llvm.ptr -> i64
    %same = arith.cmpi eq, %elen, %mlen : i64
    cf.cond_br %same, ^check, ^out(%c1, %c0, %c0 : i64, i64, i64)
  ^check:
    %rt = layout.load %e, @msg_in::@ranges : !llvm.ptr -> !llvm.ptr
    %some = arith.cmpi sgt, %plen, %c0 : i64
    %cov = scf.if %some -> (i1) {
      %c = llvm.call @rt_covers(%rt, %off, %end) : (!llvm.ptr, i64, i64) -> i1
      scf.yield %c : i1
    } else {
      %f1 = arith.constant false
      scf.yield %f1 : i1
    }
    cf.cond_br %cov, ^dup_frag, ^fresh
  ^dup_frag:
    %r1 = llvm.call @noise_aead_open(%rk, %ctr, %f, %hf, %ct, %ctlen, %scratch) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = arith.cmpi sge, %r1, %c0 : i64
    %ok1 = scf.if %a1 -> (i1) {
      %fr = func.call @replay_ok(%s, %ctr) : (!llvm.ptr, i64) -> i1
      scf.yield %fr : i1
    } else {
      %f2 = arith.constant false
      scf.yield %f2 : i1
    }
    scf.if %ok1 {
      func.call @confirm(%peer, %slot, %from, %port) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %g1 = layout.load %e, @msg_in::@grant : !llvm.ptr -> i64
      func.call @ack_build(%slots, %inc, %seq, %g1, %rt, %mlen) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
      func.call @stat(%ep, %c12) : (!llvm.ptr, i64) -> ()
    }
    %st1 = arith.select %ok1, %c0, %c1 : i64
    %n1 = arith.extui %ok1 : i1 to i64
    cf.br ^out(%st1, %n1, %c0 : i64, i64, i64)
  ^fresh:
    %pl = llvm.getelementptr %e[%hin] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dst = llvm.getelementptr %pl[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = llvm.call @noise_aead_open(%rk, %ctr, %f, %hf, %ct, %ctlen, %dst) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a2 = arith.cmpi sge, %r2, %c0 : i64
    %ok2 = scf.if %a2 -> (i1) {
      %fr = func.call @replay_ok(%s, %ctr) : (!llvm.ptr, i64) -> i1
      scf.yield %fr : i1
    } else {
      %f3 = arith.constant false
      scf.yield %f3 : i1
    }
    cf.cond_br %ok2, ^store, ^forged
  ^forged:
    scf.if %isnew {
      func.call @in_unlink(%peer, %e) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @in_free(%e) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%c1, %c0, %c0 : i64, i64, i64)
  ^store:
    func.call @confirm(%peer, %slot, %from, %port) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %added = scf.if %some -> (i64) {
      %x = llvm.call @rt_add(%rt, %off, %end) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %kept = arith.cmpi sge, %added, %c0 : i64
    // A range set at its limit: the fragment is not kept (nor ACKed).
    cf.cond_br %kept, ^count, ^out(%c0, %c0, %c0 : i64, i64, i64)
  ^count:
    %rcvd = func.call @rt_bytes(%rt) : (!llvm.ptr) -> i64
    layout.store %rcvd, %e, @msg_in::@rcvd : i64, !llvm.ptr
    func.call @credit_update(%ep, %peer, %congested, %plen) : (!llvm.ptr, !llvm.ptr, i1, i64) -> ()
    %complete = arith.cmpi eq, %rcvd, %mlen : i64
    cf.cond_br %complete, ^deliver, ^partial
  ^deliver:
    // Off the list and without its range set before it becomes visible.
    layout.store %null, %e, @msg_in::@ranges : !llvm.ptr, !llvm.ptr
    func.call @in_unlink(%peer, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    %iq = layout.load %ep, @msg_ep::@inbox : !llvm.ptr -> !llvm.ptr
    %iw = layout.addr %ep, @msg_ep::@inbox_wait : !llvm.ptr
    %posted = func.call @mb_post(%iq, %e, %iw) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %posted, ^posted, ^overflow
  ^posted:
    llvm.call @rt_free(%rt) : (!llvm.ptr) -> ()
    %dw2 = llvm.load %pm#0 : !llvm.ptr -> i64
    %dw3 = arith.ori %dw2, %pm#1 : i64
    llvm.store %dw3, %pm#0 : i64, !llvm.ptr
    func.call @stat(%ep, %c0) : (!llvm.ptr, i64) -> ()
    func.call @ack_build(%slots, %inc, %seq, %mlen, %null, %mlen) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
    %nx1 = func.call @grant_pass(%peer, %null, %inc, %extra, %batch) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^out(%c0, %c1, %nx1 : i64, i64, i64)
  ^overflow:
    // Inbox full: the completing fragment is forgotten (retransmitted).
    layout.store %rt, %e, @msg_in::@ranges : !llvm.ptr, !llvm.ptr
    func.call @in_link(%peer, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    %y = llvm.call @rt_remove(%rt, %off, %end) : (!llvm.ptr, i64, i64) -> i64
    %rc2 = func.call @rt_bytes(%rt) : (!llvm.ptr) -> i64
    layout.store %rc2, %e, @msg_in::@rcvd : i64, !llvm.ptr
    func.call @stat(%ep, %c5) : (!llvm.ptr, i64) -> ()
    cf.br ^out(%c0, %c0, %c0 : i64, i64, i64)
  ^partial:
    %nx2 = func.call @grant_pass(%peer, %e, %inc, %extra, %batch) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %g2 = layout.load %e, @msg_in::@grant : !llvm.ptr -> i64
    func.call @ack_build(%slots, %inc, %seq, %g2, %rt, %mlen) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
    cf.br ^out(%c0, %c1, %nx2 : i64, i64, i64)
  ^out(%st: i64, %nmain: i64, %nextra: i64):
    llvm.call @spin_unlock_irqrestore(%rxl, %fl) : (!llvm.ptr, i64) -> ()
    %main = arith.cmpi ne, %nmain, %c0 : i64
    scf.if %main {
      func.call @ack_send(%ep, %s, %slots, %from, %port) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    scf.for %i = %c0 to %nextra step %c1 : i64 {
      %o = arith.muli %i, %bsz : i64
      %sl = llvm.getelementptr %extra[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @ack_send(%ep, %s, %sl, %from, %port) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return %st : i64
  }

  //===-- sender: loss recovery, congestion control, pacing -------------===//

  func.func private @frag_ptr(%m: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %fr = layout.load %m, @msg_out::@frags : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @msg_frag
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %fr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Payload bytes of fragment i.
  func.func private @frag_len(%m: !llvm.ptr, %i: i64) -> i64 {
    %fsz = layout.load %m, @msg_out::@fsz : !llvm.ptr -> i64
    %len = layout.load %m, @msg_out::@len : !llvm.ptr -> i64
    %o = arith.muli %i, %fsz : i64
    %rest = arith.subi %len, %o : i64
    %n = arith.minsi %rest, %fsz : i64
    return %n : i64
  }

  // Wakes every outbound message of the peer (tx_lock held): window,
  // pacing or low mark may now let them proceed.
  func.func private @wake_all(%peer: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = layout.addr %peer, @msg_peer::@tx_list : !llvm.ptr
    %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    %u = scf.while (%n = %first) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %n, %null : !llvm.ptr
      scf.condition(%more) %n : !llvm.ptr
    } do {
    ^bb0(%m: !llvm.ptr):
      %w = layout.addr %m, @msg_out::@wait : !llvm.ptr
      work.wake %w, %c0
      %nx = llvm.call @il_next(%h, %m) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    return
  }

  // The peer's outbound message seq, or null (tx_lock held).  @msg_out
  // starts with its list node, so a node is its record.
  func.func private @find_out(%peer: !llvm.ptr, %seq: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = layout.addr %peer, @msg_peer::@tx_list : !llvm.ptr
    %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    %r:2 = scf.while (%n = %first, %hit = %null) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
      %more = llvm.icmp "ne" %n, %null : !llvm.ptr
      %miss = llvm.icmp "eq" %hit, %null : !llvm.ptr
      %go = arith.andi %more, %miss : i1
      scf.condition(%go) %n, %hit : !llvm.ptr, !llvm.ptr
    } do {
    ^bb0(%m: !llvm.ptr, %h0: !llvm.ptr):
      %s = layout.load %m, @msg_out::@seq : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %s, %seq : i64
      %v = arith.select %eq, %m, %null : !llvm.ptr
      %nx = llvm.call @il_next(%h, %m) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %nx, %v : !llvm.ptr, !llvm.ptr
    }
    return %r#1 : !llvm.ptr
  }

  // Fragment i, in flight, is declared lost: it leaves the window and
  // queues for retransmission (tx_lock held).
  func.func private @mark_lost(%peer: !llvm.ptr, %m: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fp = func.call @frag_ptr(%m, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = func.call @frag_len(%m, %i) : (!llvm.ptr, i64) -> i64
    layout.store %c0, %fp, @msg_frag::@sent : i64, !llvm.ptr
    %nl = layout.load %m, @msg_out::@nlost : !llvm.ptr -> i64
    %nl1 = arith.addi %nl, %c1 : i64
    layout.store %nl1, %m, @msg_out::@nlost : i64, !llvm.ptr
    %mi = layout.load %m, @msg_out::@inflight : !llvm.ptr -> i64
    %mi1 = arith.subi %mi, %n : i64
    layout.store %mi1, %m, @msg_out::@inflight : i64, !llvm.ptr
    %pi = layout.load %peer, @msg_peer::@inflight : !llvm.ptr -> i64
    %pi1 = arith.subi %pi, %n : i64
    layout.store %pi1, %peer, @msg_peer::@inflight : i64, !llvm.ptr
    return
  }

  // RTT sample r (RFC 6298 §2: srtt, rttvar, RTO within [MSG_RTO_MIN,
  // MSG_RTO_MAX]) and the delay signal: a sample above 2 min_rtt + 1 ms
  // shrinks the window by (r - target) / (2 r), once per round trip
  // (tx_lock held).
  func.func private @rtt_sample(%ep: !llvm.ptr, %peer: !llvm.ptr, %r: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %rmin = layout.constant @MSG_RTO_MIN_NS
    %rmax = layout.constant @MSG_RTO_MAX_NS
    %slack = layout.constant @MSG_DELAY_SLACK_NS
    %wmin = layout.constant @MSG_CWND_MIN
    %s0 = layout.load %peer, @msg_peer::@srtt : !llvm.ptr -> i64
    %v0 = layout.load %peer, @msg_peer::@rttvar : !llvm.ptr -> i64
    %first = arith.cmpi eq, %s0, %c0 : i64
    %sv:2 = scf.if %first -> (i64, i64) {
      %h = arith.shrui %r, %c1 : i64
      scf.yield %r, %h : i64, i64
    } else {
      %d0 = arith.subi %s0, %r : i64
      %d1 = arith.subi %r, %s0 : i64
      %d = arith.maxsi %d0, %d1 : i64
      %v3 = arith.muli %v0, %c3 : i64
      %vs = arith.addi %v3, %d : i64
      %v = arith.divui %vs, %c4 : i64
      %s7 = arith.muli %s0, %c7 : i64
      %ss = arith.addi %s7, %r : i64
      %s = arith.divui %ss, %c8 : i64
      scf.yield %s, %v : i64, i64
    }
    layout.store %sv#0, %peer, @msg_peer::@srtt : i64, !llvm.ptr
    layout.store %sv#1, %peer, @msg_peer::@rttvar : i64, !llvm.ptr
    %k = arith.muli %sv#1, %c4 : i64
    %rto0 = arith.addi %sv#0, %k : i64
    %rto1 = arith.maxsi %rto0, %rmin : i64
    %rto = arith.minsi %rto1, %rmax : i64
    layout.store %rto, %peer, @msg_peer::@rto : i64, !llvm.ptr
    %m0 = layout.load %peer, @msg_peer::@min_rtt : !llvm.ptr -> i64
    %mr = arith.minsi %m0, %r : i64
    layout.store %mr, %peer, @msg_peer::@min_rtt : i64, !llvm.ptr
    %m2 = arith.muli %mr, %c2 : i64
    %target = arith.addi %m2, %slack : i64
    %high = arith.cmpi sgt, %r, %target : i64
    %rec = layout.load %peer, @msg_peer::@recover_until : !llvm.ptr -> i64
    %can = arith.cmpi sge, %now, %rec : i64
    %cut = arith.andi %high, %can : i1
    scf.if %cut {
      %cw = layout.load %peer, @msg_peer::@cwnd : !llvm.ptr -> i64
      %ex = arith.subi %r, %target : i64
      %p = arith.muli %cw, %ex : i64
      %r2 = arith.muli %r, %c2 : i64
      %dec = arith.divui %p, %r2 : i64
      %n0 = arith.subi %cw, %dec : i64
      %n = arith.maxsi %n0, %wmin : i64
      layout.store %n, %peer, @msg_peer::@cwnd : i64, !llvm.ptr
      layout.store %n, %peer, @msg_peer::@ssthresh : i64, !llvm.ptr
      %until = arith.addi %now, %sv#0 : i64
      layout.store %until, %peer, @msg_peer::@recover_until : i64, !llvm.ptr
      func.call @stat(%ep, %c17) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Window growth for newly ACKed bytes outside a reduction round trip:
  // slow start below ssthresh, then about one fragment per window.
  func.func private @cwnd_grow(%peer: !llvm.ptr, %newly: i64, %fsz: i64, %now: i64) {
    %c1 = arith.constant 1 : i64
    %wmax = layout.constant @MSG_CWND_MAX
    %rec = layout.load %peer, @msg_peer::@recover_until : !llvm.ptr -> i64
    %open = arith.cmpi sge, %now, %rec : i64
    scf.if %open {
      %cw = layout.load %peer, @msg_peer::@cwnd : !llvm.ptr -> i64
      %ss = layout.load %peer, @msg_peer::@ssthresh : !llvm.ptr -> i64
      %slow = arith.cmpi slt, %cw, %ss : i64
      %p = arith.muli %fsz, %newly : i64
      %ai0 = arith.divui %p, %cw : i64
      %ai = arith.maxui %ai0, %c1 : i64
      %inc = arith.select %slow, %newly, %ai : i64
      %n0 = arith.addi %cw, %inc : i64
      %n = arith.minsi %n0, %wmax : i64
      layout.store %n, %peer, @msg_peer::@cwnd : i64, !llvm.ptr
    }
    return
  }

  // Loss: the window halves, once per round trip.
  func.func private @cwnd_loss(%ep: !llvm.ptr, %peer: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c17 = arith.constant 17 : i64
    %wmin = layout.constant @MSG_CWND_MIN
    %rec = layout.load %peer, @msg_peer::@recover_until : !llvm.ptr -> i64
    %open = arith.cmpi sge, %now, %rec : i64
    scf.if %open {
      %cw = layout.load %peer, @msg_peer::@cwnd : !llvm.ptr -> i64
      %h = arith.shrui %cw, %c1 : i64
      %n = arith.maxsi %h, %wmin : i64
      layout.store %n, %peer, @msg_peer::@cwnd : i64, !llvm.ptr
      layout.store %n, %peer, @msg_peer::@ssthresh : i64, !llvm.ptr
      %srtt = layout.load %peer, @msg_peer::@srtt : !llvm.ptr -> i64
      %rto = layout.load %peer, @msg_peer::@rto : !llvm.ptr -> i64
      %none = arith.cmpi eq, %srtt, %c0 : i64
      %per = arith.select %none, %rto, %srtt : i64
      %until = arith.addi %now, %per : i64
      layout.store %until, %peer, @msg_peer::@recover_until : i64, !llvm.ptr
      func.call @stat(%ep, %c17) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Loss detection over m's fragments in [una, next) (tx_lock held): a
  // fragment in flight is lost when MSG_DUPTHRESH fragments above it were
  // ACKed and it was sent once (RFC 6675), or when a fragment sent more
  // than min_rtt / 4 after it was ACKed (RACK, RFC 8985 §6.2).  Returns the
  // number declared lost.
  func.func private @detect_loss(%ep: !llvm.ptr, %peer: !llvm.ptr, %m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c11 = arith.constant 11 : i64
    %acked = arith.constant -1 : i64
    %dup = layout.constant @MSG_DUPTHRESH
    %una = layout.load %m, @msg_out::@una : !llvm.ptr -> i64
    %next = layout.load %m, @msg_out::@next : !llvm.ptr -> i64
    %rack = layout.load %m, @msg_out::@rack_ts : !llvm.ptr -> i64
    %minr = layout.load %peer, @msg_peer::@min_rtt : !llvm.ptr -> i64
    %reo = arith.shrui %minr, %c2 : i64
    %n = arith.subi %next, %una : i64
    %top = arith.subi %next, %c1 : i64
    %r:2 = scf.for %j = %c0 to %n step %c1 iter_args(%cnt = %c0, %lost = %c0) -> (i64, i64) : i64 {
      %i = arith.subi %top, %j : i64
      %fp = func.call @frag_ptr(%m, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %sent = layout.load %fp, @msg_frag::@sent : !llvm.ptr -> i64
      %ntx = layout.load %fp, @msg_frag::@ntx : !llvm.ptr -> i64
      %isack = arith.cmpi eq, %sent, %acked : i64
      %ai = arith.extui %isack : i1 to i64
      %cnt2 = arith.addi %cnt, %ai : i64
      %flying = arith.cmpi sgt, %sent, %c0 : i64
      %once = arith.cmpi eq, %ntx, %c1 : i64
      %many = arith.cmpi sge, %cnt, %dup : i64
      %dl = arith.andi %once, %many : i1
      %lim = arith.addi %sent, %reo : i64
      %rl = arith.cmpi slt, %lim, %rack : i64
      %either = arith.ori %dl, %rl : i1
      %gone = arith.andi %flying, %either : i1
      scf.if %gone {
        func.call @mark_lost(%peer, %m, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @stat(%ep, %c11) : (!llvm.ptr, i64) -> ()
      }
      %gi = arith.extui %gone : i1 to i64
      %l2 = arith.addi %lost, %gi : i64
      scf.yield %cnt2, %l2 : i64, i64
    }
    return %r#1 : i64
  }

  // Fragments of m wholly inside the ACKed range [lo, hi) are
  // acknowledged (tx_lock held).  Returns (newly ACKed bytes, send time of
  // the newest fragment sent once among them or 0).
  func.func private @ack_range(%peer: !llvm.ptr, %m: !llvm.ptr, %lo: i64, %hi: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %acked = arith.constant -1 : i64
    %fsz = layout.load %m, @msg_out::@fsz : !llvm.ptr -> i64
    %len = layout.load %m, @msg_out::@len : !llvm.ptr -> i64
    %nfrag = layout.load %m, @msg_out::@nfrag : !llvm.ptr -> i64
    %una = layout.load %m, @msg_out::@una : !llvm.ptr -> i64
    %next = layout.load %m, @msg_out::@next : !llvm.ptr -> i64
    %fm1 = arith.subi %fsz, %c1 : i64
    %lo1 = arith.addi %lo, %fm1 : i64
    %i0 = arith.divui %lo1, %fsz : i64
    %all = arith.cmpi uge, %hi, %len : i64
    %q = arith.divui %hi, %fsz : i64
    %qm = arith.minui %q, %nfrag : i64
    %i1 = arith.select %all, %nfrag, %qm : i64
    %start = arith.maxui %i0, %una : i64
    %stop = arith.minui %i1, %next : i64
    %r:2 = scf.for %i = %start to %stop step %c1 iter_args(%newly = %c0, %best = %c0) -> (i64, i64) : i64 {
      %fp = func.call @frag_ptr(%m, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %sent = layout.load %fp, @msg_frag::@sent : !llvm.ptr -> i64
      %open = arith.cmpi ne, %sent, %acked : i64
      %o:2 = scf.if %open -> (i64, i64) {
        %n = func.call @frag_len(%m, %i) : (!llvm.ptr, i64) -> i64
        %flying = arith.cmpi sgt, %sent, %c0 : i64
        %b2 = scf.if %flying -> (i64) {
          %mi = layout.load %m, @msg_out::@inflight : !llvm.ptr -> i64
          %mi1 = arith.subi %mi, %n : i64
          layout.store %mi1, %m, @msg_out::@inflight : i64, !llvm.ptr
          %pi = layout.load %peer, @msg_peer::@inflight : !llvm.ptr -> i64
          %pi1 = arith.subi %pi, %n : i64
          layout.store %pi1, %peer, @msg_peer::@inflight : i64, !llvm.ptr
          %rk = layout.load %m, @msg_out::@rack_ts : !llvm.ptr -> i64
          %rk1 = arith.maxsi %rk, %sent : i64
          layout.store %rk1, %m, @msg_out::@rack_ts : i64, !llvm.ptr
          %ntx = layout.load %fp, @msg_frag::@ntx : !llvm.ptr -> i64
          %once = arith.cmpi eq, %ntx, %c1 : i64
          %newer = arith.cmpi sgt, %sent, %best : i64
          %take = arith.andi %once, %newer : i1
          %b3 = arith.select %take, %sent, %best : i64
          scf.yield %b3 : i64
        } else {
          // Declared lost but arrived after all.
          %nl = layout.load %m, @msg_out::@nlost : !llvm.ptr -> i64
          %nl1 = arith.subi %nl, %c1 : i64
          layout.store %nl1, %m, @msg_out::@nlost : i64, !llvm.ptr
          scf.yield %best : i64
        }
        layout.store %acked, %fp, @msg_frag::@sent : i64, !llvm.ptr
        %na = layout.load %m, @msg_out::@nacked : !llvm.ptr -> i64
        %na1 = arith.addi %na, %c1 : i64
        layout.store %na1, %m, @msg_out::@nacked : i64, !llvm.ptr
        %nw = arith.addi %newly, %n : i64
        scf.yield %nw, %b2 : i64, i64
      } else {
        scf.yield %newly, %best : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // ACK for outbound message seq (receive task): grant, SACK ranges (rs,
  // n of them), RTT sample, window, loss detection; wakes the peer's
  // senders.
  func.func private @apply_ack(%ep: !llvm.ptr, %peer: !llvm.ptr, %seq: i64, %grant: i64, %rs: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %acked = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ssz = layout.size @msg_sack
    %lk = layout.addr %peer, @msg_peer::@tx_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %m = func.call @find_out(%peer, %seq) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %m, %null : !llvm.ptr
    scf.if %has {
      %len = layout.load %m, @msg_out::@len : !llvm.ptr -> i64
      %g0 = layout.load %m, @msg_out::@grant : !llvm.ptr -> i64
      %gc = arith.minui %grant, %len : i64
      %g = arith.maxui %g0, %gc : i64
      layout.store %g, %m, @msg_out::@grant : i64, !llvm.ptr
      %now = llvm.call @monotonic_ns() : () -> i64
      %acc:2 = scf.for %k = %c0 to %n step %c1 iter_args(%newly = %c0, %best = %c0) -> (i64, i64) : i64 {
        %o = arith.muli %k, %ssz : i64
        %r = llvm.getelementptr %rs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lp = layout.addr %r, @msg_sack::@lo : !llvm.ptr
        %lo = llvm.call @le32_ld(%lp) : (!llvm.ptr) -> i64
        %hp = layout.addr %r, @msg_sack::@hi : !llvm.ptr
        %hi = llvm.call @le32_ld(%hp) : (!llvm.ptr) -> i64
        %x:2 = func.call @ack_range(%peer, %m, %lo, %hi) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
        %nw = arith.addi %newly, %x#0 : i64
        %b = arith.maxsi %best, %x#1 : i64
        scf.yield %nw, %b : i64, i64
      }
      // First unacknowledged fragment.
      %nfrag = layout.load %m, @msg_out::@nfrag : !llvm.ptr -> i64
      %una0 = layout.load %m, @msg_out::@una : !llvm.ptr -> i64
      %una = scf.while (%u = %una0) : (i64) -> i64 {
        %in = arith.cmpi ult, %u, %nfrag : i64
        %go = scf.if %in -> (i1) {
          %fp = func.call @frag_ptr(%m, %u) : (!llvm.ptr, i64) -> !llvm.ptr
          %sent = layout.load %fp, @msg_frag::@sent : !llvm.ptr -> i64
          %a = arith.cmpi eq, %sent, %acked : i64
          scf.yield %a : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%go) %u : i64
      } do {
      ^bb0(%u2: i64):
        %u3 = arith.addi %u2, %c1 : i64
        scf.yield %u3 : i64
      }
      layout.store %una, %m, @msg_out::@una : i64, !llvm.ptr
      %progress = arith.cmpi sgt, %acc#0, %c0 : i64
      scf.if %progress {
        layout.store %c0, %m, @msg_out::@backoff : i64, !llvm.ptr
        layout.store %now, %m, @msg_out::@last_act : i64, !llvm.ptr
      }
      %sampled = arith.cmpi sgt, %acc#1, %c0 : i64
      scf.if %sampled {
        %rtt = arith.subi %now, %acc#1 : i64
        func.call @rtt_sample(%ep, %peer, %rtt, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
      scf.if %progress {
        %fsz = layout.load %m, @msg_out::@fsz : !llvm.ptr -> i64
        func.call @cwnd_grow(%peer, %acc#0, %fsz, %now) : (!llvm.ptr, i64, i64, i64) -> ()
      }
      %lost = func.call @detect_loss(%ep, %peer, %m) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %anylost = arith.cmpi sgt, %lost, %c0 : i64
      scf.if %anylost {
        func.call @cwnd_loss(%ep, %peer, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      %na = layout.load %m, @msg_out::@nacked : !llvm.ptr -> i64
      %done = arith.cmpi eq, %na, %nfrag : i64
      scf.if %done {
        layout.store %c1, %m, @msg_out::@done : i64, !llvm.ptr
      }
      func.call @wake_all(%peer) : (!llvm.ptr) -> ()
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // ACK frame on session s (receive task): 0 authentic, 1 rejected.
  func.func private @rx_ack(%ep: !llvm.ptr, %peer: !llvm.ptr, %s: !llvm.ptr, %data: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %smax = layout.constant @MSG_SACK_MAX
    %hw = layout.size @msg_wire_hdr
    %fh = layout.size @msg_ack_frame
    %ssz = layout.size @msg_sack
    %null = llvm.mlir.zero : !llvm.ptr
    %f = llvm.getelementptr %data[%hw] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %np = layout.addr %f, @msg_ack_frame::@n : !llvm.ptr
    %n = func.call @get8(%np) : (!llvm.ptr) -> i64
    %rl = arith.muli %n, %ssz : i64
    %flen = arith.addi %fh, %rl : i64
    %t0 = arith.addi %hw, %flen : i64
    %want = arith.addi %t0, %c16 : i64
    %exact = arith.cmpi eq, %len, %want : i64
    %few = arith.cmpi ule, %n, %smax : i64
    %form = arith.andi %exact, %few : i1
    %r = scf.if %form -> (i64) {
      %cp = layout.addr %data, @msg_wire_hdr::@ctr : !llvm.ptr
      %ctr = llvm.call @le64_ld(%cp) : (!llvm.ptr) -> i64
      %tag = llvm.getelementptr %f[%flen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rk = layout.load %s, @msg_sess::@recv_aead : !llvm.ptr -> !llvm.ptr
      %scr = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %x = llvm.call @noise_aead_open(%rk, %ctr, %f, %flen, %tag, %c16, %scr) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %auth = arith.cmpi sge, %x, %c0 : i64
      %ok = scf.if %auth -> (i1) {
        %fr = func.call @replay_ok(%s, %ctr) : (!llvm.ptr, i64) -> i1
        scf.yield %fr : i1
      } else {
        %f0 = arith.constant false
        scf.yield %f0 : i1
      }
      scf.if %ok {
        func.call @stat(%ep, %c14) : (!llvm.ptr, i64) -> ()
        %ip = layout.addr %f, @msg_ack_frame::@inc : !llvm.ptr
        %inc = llvm.call @le32_ld(%ip) : (!llvm.ptr) -> i64
        %mine = layout.load %ep, @msg_ep::@inc : !llvm.ptr -> i64
        %ours = arith.cmpi eq, %inc, %mine : i64
        scf.if %ours {
          %sp = layout.addr %f, @msg_ack_frame::@seq : !llvm.ptr
          %seq = llvm.call @le64_ld(%sp) : (!llvm.ptr) -> i64
          %gp = layout.addr %f, @msg_ack_frame::@grant : !llvm.ptr
          %grant = llvm.call @le32_ld(%gp) : (!llvm.ptr) -> i64
          %rs = llvm.getelementptr %f[%fh] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @apply_ack(%ep, %peer, %seq, %grant, %rs, %n) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
        }
      }
      %v = arith.select %ok, %c0, %c1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  // The sender's next step for m (tx_lock held).  Returns (action, index,
  // wake time, DATA flags, low mark): action 0 delivered, 1 deadline
  // passed, 2 send fragment index (state already committed), 3 wait until
  // the wake time (INT64_MAX: until woken), 4 decide again, 5 send
  // fragment index as a probe.
  func.func private @decide(%ep: !llvm.ptr, %peer: !llvm.ptr, %m: !llvm.ptr, %deadline: i64) -> (i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %none = arith.constant -1 : i64
    %true = arith.constant true
    %win = layout.constant @MSG_SEQ_WINDOW
    %bmax = layout.constant @MSG_BACKOFF_MAX
    %wmin = layout.constant @MSG_CWND_MIN
    %pslack = layout.constant @MSG_PACE_SLACK_NS
    %now = llvm.call @monotonic_ns() : () -> i64
    %done = layout.load %m, @msg_out::@done : !llvm.ptr -> i64
    %isdone = arith.cmpi ne, %done, %c0 : i64
    cf.cond_br %isdone, ^ret(%c0, %none, %c0, %c0, %c0 : i64, i64, i64, i64, i64), ^live
  ^live:
    %late = arith.cmpi sge, %now, %deadline : i64
    cf.cond_br %late, ^ret(%c1, %none, %c0, %c0, %c0 : i64, i64, i64, i64, i64), ^state
  ^state:
    %fsz = layout.load %m, @msg_out::@fsz : !llvm.ptr -> i64
    %nfrag = layout.load %m, @msg_out::@nfrag : !llvm.ptr -> i64
    %len = layout.load %m, @msg_out::@len : !llvm.ptr -> i64
    %next = layout.load %m, @msg_out::@next : !llvm.ptr -> i64
    %una = layout.load %m, @msg_out::@una : !llvm.ptr -> i64
    %nlost = layout.load %m, @msg_out::@nlost : !llvm.ptr -> i64
    %grant = layout.load %m, @msg_out::@grant : !llvm.ptr -> i64
    %mfly = layout.load %m, @msg_out::@inflight : !llvm.ptr -> i64
    %seq = layout.load %m, @msg_out::@seq : !llvm.ptr -> i64
    %h = layout.addr %peer, @msg_peer::@tx_list : !llvm.ptr
    %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    %low = layout.load %first, @msg_out::@seq : !llvm.ptr -> i64
    %dist = arith.subi %seq, %low : i64
    %inwin = arith.cmpi ult, %dist, %win : i64
    %noff = arith.muli %next, %fsz : i64
    %nolost = arith.cmpi eq, %nlost, %c0 : i64
    %started = arith.cmpi sgt, %next, %c0 : i64
    %more = arith.cmpi ult, %next, %nfrag : i64
    %atgrant = arith.cmpi uge, %noff, %grant : i64
    %gb0 = arith.andi %nolost, %started : i1
    %gb1 = arith.andi %more, %atgrant : i1
    %gb = arith.andi %gb0, %gb1 : i1
    %flying = arith.cmpi sgt, %mfly, %c0 : i64
    %armed = arith.ori %flying, %gb : i1
    %rto = layout.load %peer, @msg_peer::@rto : !llvm.ptr -> i64
    %bo = layout.load %m, @msg_out::@backoff : !llvm.ptr -> i64
    %rmax = layout.constant @MSG_RTO_MAX_NS
    %rtob0 = arith.shli %rto, %bo : i64
    %rtob = arith.minsi %rtob0, %rmax : i64
    %last = layout.load %m, @msg_out::@last_act : !llvm.ptr -> i64
    %rto_at = arith.addi %last, %rtob : i64
    %due = arith.cmpi sge, %now, %rto_at : i64
    %expired = arith.andi %armed, %due : i1
    %big = arith.constant 9223372036854775807 : i64
    %timer = arith.select %armed, %rto_at, %big : i64
    %wake0 = arith.minsi %deadline, %timer : i64
    cf.cond_br %expired, ^rto, ^pick
  ^rto:
    // Retransmission timeout (RFC 6298 §5): back off, collapse the window,
    // declare everything in flight lost, or probe for a lost grant.
    func.call @stat(%ep, %c10) : (!llvm.ptr, i64) -> ()
    %bo1 = arith.addi %bo, %c1 : i64
    %bo2 = arith.minui %bo1, %bmax : i64
    layout.store %bo2, %m, @msg_out::@backoff : i64, !llvm.ptr
    layout.store %now, %m, @msg_out::@last_act : i64, !llvm.ptr
    %cw = layout.load %peer, @msg_peer::@cwnd : !llvm.ptr -> i64
    %half = arith.shrui %cw, %c1 : i64
    %ss = arith.maxsi %half, %wmin : i64
    layout.store %ss, %peer, @msg_peer::@ssthresh : i64, !llvm.ptr
    layout.store %wmin, %peer, @msg_peer::@cwnd : i64, !llvm.ptr
    %until = arith.addi %now, %rto : i64
    layout.store %until, %peer, @msg_peer::@recover_until : i64, !llvm.ptr
    cf.cond_br %flying, ^rto_lost, ^probe
  ^rto_lost:
    scf.for %i = %una to %next step %c1 : i64 {
      %fp = func.call @frag_ptr(%m, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %sent = layout.load %fp, @msg_frag::@sent : !llvm.ptr -> i64
      %fl = arith.cmpi sgt, %sent, %c0 : i64
      scf.if %fl {
        func.call @mark_lost(%peer, %m, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    cf.br ^ret(%c4, %none, %c0, %c0, %low : i64, i64, i64, i64, i64)
  ^probe:
    %pi = arith.subi %next, %c1 : i64
    func.call @stat(%ep, %c8) : (!llvm.ptr, i64) -> ()
    func.call @stat(%ep, %c9) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c5, %pi, %c0, %c0, %low : i64, i64, i64, i64, i64)
  ^pick:
    // Candidate: a lost fragment first, then the next new one in the
    // grant (the first fragment is always unscheduled).
    %lostidx = scf.if %nolost -> (i64) {
      scf.yield %none : i64
    } else {
      %li = scf.while (%i = %una) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %next : i64
        %go = scf.if %in -> (i1) {
          %fp = func.call @frag_ptr(%m, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %sent = layout.load %fp, @msg_frag::@sent : !llvm.ptr -> i64
          %ne = arith.cmpi ne, %sent, %c0 : i64
          scf.yield %ne : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%go) %i : i64
      } do {
      ^bb0(%i2: i64):
        %i3 = arith.addi %i2, %c1 : i64
        scf.yield %i3 : i64
      }
      %found = arith.cmpi ult, %li, %next : i64
      %v = arith.select %found, %li, %none : i64
      scf.yield %v : i64
    }
    %ingrant0 = arith.cmpi ult, %noff, %grant : i64
    %fresh0 = arith.cmpi eq, %next, %c0 : i64
    %ingrant = arith.ori %ingrant0, %fresh0 : i1
    %newok = arith.andi %more, %ingrant : i1
    %newidx = arith.select %newok, %next, %none : i64
    %haslost = arith.cmpi sge, %lostidx, %c0 : i64
    %cand0 = arith.select %haslost, %lostidx, %newidx : i64
    %cand = arith.select %inwin, %cand0, %none : i64
    %any = arith.cmpi sge, %cand, %c0 : i64
    cf.cond_br %any, ^gate, ^idle
  ^idle:
    scf.if %gb {
      func.call @stat(%ep, %c16) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^ret(%c3, %none, %wake0, %c0, %low : i64, i64, i64, i64, i64)
  ^gate:
    %flen = func.call @frag_len(%m, %cand) : (!llvm.ptr, i64) -> i64
    %pin = layout.load %peer, @msg_peer::@inflight : !llvm.ptr -> i64
    %cwnd = layout.load %peer, @msg_peer::@cwnd : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %pin, %c0 : i64
    %after = arith.addi %pin, %flen : i64
    %fits = arith.cmpi sle, %after, %cwnd : i64
    %cwok = arith.ori %empty, %fits : i1
    %ns = layout.load %peer, @msg_peer::@next_send : !llvm.ptr -> i64
    %soon = arith.addi %now, %pslack : i64
    %paceok = arith.cmpi sle, %ns, %soon : i64
    %go = arith.andi %cwok, %paceok : i1
    cf.cond_br %go, ^commit, ^blocked
  ^blocked:
    // Window: woken by ACKs; pacing: woken at the departure time.
    %pw = arith.minsi %wake0, %ns : i64
    %wk = arith.select %cwok, %pw, %wake0 : i64
    cf.br ^ret(%c3, %none, %wk, %c0, %low : i64, i64, i64, i64, i64)
  ^commit:
    %fp = func.call @frag_ptr(%m, %cand) : (!llvm.ptr, i64) -> !llvm.ptr
    %ntx = layout.load %fp, @msg_frag::@ntx : !llvm.ptr -> i64
    %relost = arith.cmpi ult, %cand, %next : i64
    scf.if %relost {
      %nl1 = arith.subi %nlost, %c1 : i64
      layout.store %nl1, %m, @msg_out::@nlost : i64, !llvm.ptr
    } else {
      %n1 = arith.addi %next, %c1 : i64
      layout.store %n1, %m, @msg_out::@next : i64, !llvm.ptr
    }
    %idle = arith.xori %flying, %true : i1
    scf.if %idle {
      layout.store %now, %m, @msg_out::@last_act : i64, !llvm.ptr
    }
    layout.store %now, %fp, @msg_frag::@sent : i64, !llvm.ptr
    %ntx1 = arith.addi %ntx, %c1 : i64
    layout.store %ntx1, %fp, @msg_frag::@ntx : i64, !llvm.ptr
    %mf1 = arith.addi %mfly, %flen : i64
    layout.store %mf1, %m, @msg_out::@inflight : i64, !llvm.ptr
    layout.store %after, %peer, @msg_peer::@inflight : i64, !llvm.ptr
    // Pacing: 2 cwnd / srtt in slow start, 1.25 cwnd / srtt after.
    %srtt = layout.load %peer, @msg_peer::@srtt : !llvm.ptr -> i64
    %ssth = layout.load %peer, @msg_peer::@ssthresh : !llvm.ptr -> i64
    %slow = arith.cmpi slt, %cwnd, %ssth : i64
    %d2 = arith.muli %cwnd, %c2 : i64
    %c5w = arith.muli %cwnd, %c5 : i64
    %d125 = arith.divui %c5w, %c4 : i64
    %div = arith.select %slow, %d2, %d125 : i64
    %num = arith.muli %flen, %srtt : i64
    %gap = arith.divui %num, %div : i64
    %base = arith.maxsi %ns, %now : i64
    %ns1 = arith.addi %base, %gap : i64
    layout.store %ns1, %peer, @msg_peer::@next_send : i64, !llvm.ptr
    func.call @stat(%ep, %c8) : (!llvm.ptr, i64) -> ()
    %retx = arith.cmpi sgt, %ntx, %c0 : i64
    scf.if %retx {
      func.call @stat(%ep, %c9) : (!llvm.ptr, i64) -> ()
    }
    // SIRD sender-informed signal: granted bytes not yet sent exceed what
    // the shared-path window lets out.
    %gl = arith.minui %grant, %len : i64
    %nn = layout.load %m, @msg_out::@next : !llvm.ptr -> i64
    %sentb0 = arith.muli %nn, %fsz : i64
    %sentb = arith.minui %sentb0, %len : i64
    %unused = arith.subi %gl, %sentb : i64
    %cong = arith.cmpi sgt, %unused, %cwnd : i64
    %flags = arith.extui %cong : i1 to i64
    cf.br ^ret(%c2, %cand, %c0, %flags, %low : i64, i64, i64, i64, i64)
  ^ret(%a: i64, %ix: i64, %wk2: i64, %fg: i64, %lw: i64):
    return %a, %ix, %wk2, %fg, %lw : i64, i64, i64, i64, i64
  }

  // Seals and sends fragments idx[0, k) of m (DATA flags fl[i], low
  // marks lo[i]) under the peer's current session: 0, or NEED when a
  // handshake is needed first (nothing sent).  The packets are built
  // serially with consecutive nonce counters, then sealed as one AEAD
  // batch (crypto/offload.mlir aead_seal_batch: inline, parallel tasks or
  // the device by its cost model, the shared fork rule), then sent in
  // order: the ordered encryption pipeline of WireGuard
  // (wg_packet_encrypt_worker), with the burst boundary keeping the order.
  // The batch seals with a private copy of the session's send key, taken
  // inside the RCU read-side section (which must not block), so parallel
  // sealing runs outside it.  A UDP send error counts as a loss (the
  // fragment stays in flight until loss recovery resends it).
  func.func private @tx_burst(%ep: !llvm.ptr, %peer: !llvm.ptr, %m: !llvm.ptr, %idx: !llvm.ptr, %fl: !llvm.ptr, %lo: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %need = arith.constant -4097 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pmax = layout.constant @MSG_PKT_MAX
    %hw = layout.size @msg_wire_hdr
    %hf = layout.size @msg_data_frame
    %jsz = layout.size @aead_job
    %all = arith.muli %k, %pmax : i64
    %pkts = llvm.call @alloc(%all) : (i64) -> !llvm.ptr
    %jall = arith.muli %k, %jsz : i64
    %jobs = llvm.call @alloc_zeroed(%jall) : (i64) -> !llvm.ptr
    %a = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %np = llvm.icmp "eq" %pkts, %null : !llvm.ptr
    %nj = llvm.icmp "eq" %jobs, %null : !llvm.ptr
    %oom = arith.ori %np, %nj : i1
    // Session, counters and the key copy under RCU.
    llvm.call @rcu_read_lock() : () -> ()
    %s = func.call @send_sess(%peer) : (!llvm.ptr) -> !llvm.ptr
    %live0 = llvm.icmp "ne" %s, %null : !llvm.ptr
    %t = arith.constant true
    %ok0 = arith.xori %oom, %t : i1
    %live = arith.andi %live0, %ok0 : i1
    %got:3 = scf.if %live -> (!llvm.ptr, i64, i64) {
      %cp = layout.addr %s, @msg_sess::@send_ctr : !llvm.ptr
      %ctr0 = llvm.atomicrmw add %cp, %k monotonic : !llvm.ptr, i64
      %remote = layout.load %s, @msg_sess::@remote : !llvm.ptr -> i64
      %sk = layout.load %s, @msg_sess::@send_aead : !llvm.ptr -> !llvm.ptr
      %kind = layout.load %sk, @aead_ctx::@kind : !llvm.ptr -> i64
      %key = layout.addr %sk, @aead_ctx::@key : !llvm.ptr
      %ctx = func.call @aead_new(%kind, %key) : (i64, !llvm.ptr) -> !llvm.ptr
      scf.yield %ctx, %ctr0, %remote : !llvm.ptr, i64, i64
    } else {
      scf.yield %null, %c0, %c0 : !llvm.ptr, i64, i64
    }
    llvm.call @rcu_read_unlock() : () -> ()
    %noctx = llvm.icmp "eq" %got#0, %null : !llvm.ptr
    %nomem = arith.andi %live, %noctx : i1
    %r = scf.if %noctx -> (i64) {
      // Out of memory: like a send error, loss recovery resends.
      %e = arith.select %nomem, %enomem, %need : i64
      %e2 = arith.select %oom, %enomem, %e : i64
      %nl = arith.xori %live0, %t : i1
      %e3 = arith.select %nl, %need, %e2 : i64
      scf.yield %e3 : i64
    } else {
      %inc = layout.load %ep, @msg_ep::@inc : !llvm.ptr -> i64
      %seq = layout.load %m, @msg_out::@seq : !llvm.ptr -> i64
      %len = layout.load %m, @msg_out::@len : !llvm.ptr -> i64
      %fsz = layout.load %m, @msg_out::@fsz : !llvm.ptr -> i64
      %buf = layout.load %m, @msg_out::@buf : !llvm.ptr -> !llvm.ptr
      scf.for %j = %c0 to %k step %c1 : i64 {
        %po = arith.muli %j, %pmax : i64
        %pkt = llvm.getelementptr %pkts[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ip = llvm.getelementptr %idx[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %i = llvm.load %ip : !llvm.ptr -> i64
        %flp0 = llvm.getelementptr %fl[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %flags = llvm.load %flp0 : !llvm.ptr -> i64
        %lop0 = llvm.getelementptr %lo[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %low = llvm.load %lop0 : !llvm.ptr -> i64
        %ctr = arith.addi %got#1, %j : i64
        %hs = layout.addr %pkt, @msg_wire_hdr::@hs : !llvm.ptr
        %tp = layout.addr %hs, @msg_hs_hdr::@type : !llvm.ptr
        func.call @put8(%tp, %c3) : (!llvm.ptr, i64) -> ()
        %rip = layout.addr %hs, @msg_hs_hdr::@index : !llvm.ptr
        func.call @put32(%rip, %got#2) : (!llvm.ptr, i64) -> ()
        %cnp = layout.addr %pkt, @msg_wire_hdr::@ctr : !llvm.ptr
        func.call @put64(%cnp, %ctr) : (!llvm.ptr, i64) -> ()
        %f = llvm.getelementptr %pkt[%hw] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %kp = layout.addr %f, @msg_data_frame::@kind : !llvm.ptr
        func.call @put8(%kp, %c1) : (!llvm.ptr, i64) -> ()
        %flp = layout.addr %f, @msg_data_frame::@flags : !llvm.ptr
        func.call @put8(%flp, %flags) : (!llvm.ptr, i64) -> ()
        %incp = layout.addr %f, @msg_data_frame::@inc : !llvm.ptr
        func.call @put32(%incp, %inc) : (!llvm.ptr, i64) -> ()
        %sp = layout.addr %f, @msg_data_frame::@seq : !llvm.ptr
        func.call @put64(%sp, %seq) : (!llvm.ptr, i64) -> ()
        %lp = layout.addr %f, @msg_data_frame::@low : !llvm.ptr
        func.call @put64(%lp, %low) : (!llvm.ptr, i64) -> ()
        %lnp = layout.addr %f, @msg_data_frame::@len : !llvm.ptr
        func.call @put32(%lnp, %len) : (!llvm.ptr, i64) -> ()
        %off = arith.muli %i, %fsz : i64
        %op = layout.addr %f, @msg_data_frame::@off : !llvm.ptr
        func.call @put32(%op, %off) : (!llvm.ptr, i64) -> ()
        %pt = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %n = func.call @frag_len(%m, %i) : (!llvm.ptr, i64) -> i64
        %out = llvm.getelementptr %f[%hf] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        // Noise nonce (rev. 34 §5.1, ChaChaPoly): 32 zero bits || LE64(n).
        %jo = arith.muli %j, %jsz : i64
        %job = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %nn = layout.addr %job, @aead_job::@nonce : !llvm.ptr
        func.call @put32(%nn, %c0) : (!llvm.ptr, i64) -> ()
        %nn4 = llvm.getelementptr %nn[4] : (!llvm.ptr) -> !llvm.ptr, i8
        func.call @put64(%nn4, %ctr) : (!llvm.ptr, i64) -> ()
        layout.store %f, %job, @aead_job::@aad : !llvm.ptr, !llvm.ptr
        layout.store %hf, %job, @aead_job::@aad_len : i64, !llvm.ptr
        layout.store %pt, %job, @aead_job::@in : !llvm.ptr, !llvm.ptr
        layout.store %n, %job, @aead_job::@len : i64, !llvm.ptr
        layout.store %out, %job, @aead_job::@out : !llvm.ptr, !llvm.ptr
      }
      %b = func.call @aead_seal_batch(%got#0, %jobs, %k, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      func.call @aead_free(%got#0) : (!llvm.ptr) -> ()
      %port = func.call @get_endpoint(%peer, %a) : (!llvm.ptr, !llvm.ptr) -> i64
      %sock = layout.load %ep, @msg_ep::@sock atomic acquire : !llvm.ptr -> !llvm.ptr
      %sealed = arith.cmpi sge, %b, %c0 : i64
      scf.if %sealed {
        scf.for %j = %c0 to %k step %c1 : i64 {
          %po = arith.muli %j, %pmax : i64
          %pkt = llvm.getelementptr %pkts[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %jo = arith.muli %j, %jsz : i64
          %job = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %n = layout.load %job, @aead_job::@len : !llvm.ptr -> i64
          %h1 = arith.addi %hw, %hf : i64
          %h2 = arith.addi %h1, %n : i64
          %tot = arith.addi %h2, %c16 : i64
          %x = llvm.call @udp_sendto(%sock, %a, %port, %pkt, %tot) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        }
      }
      scf.yield %c0 : i64
    }
    llvm.call @free(%jobs) : (!llvm.ptr) -> ()
    llvm.call @free(%pkts) : (!llvm.ptr) -> ()
    return %r : i64
  }

  //===-- handshake worker ----------------------------------------------===//
  // Init from (from, port): authenticate, check the peer and timestamp,
  // reserve the presp slot, answer, install the pending responder session.
  func.func private @process_init(%ep: !llvm.ptr, %msg: !llvm.ptr, %from: !llvm.ptr, %port: i64) {
    %hl = layout.size @msg_hs_hdr
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c52 = arith.constant 52 : i64
    %c57 = arith.constant 57 : i64
    %c108 = arith.constant 108 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hsz = layout.size @msg_hs
    %hs = llvm.call @alloc_zeroed(%hsz) : (i64) -> !llvm.ptr
    %hsok = llvm.icmp "ne" %hs, %null : !llvm.ptr
    cf.cond_br %hsok, ^go, ^oom
  ^oom:
    // No memory for the handshake state: dropped like a rejected init
    // (the initiator retransmits).
    func.call @stat(%ep, %c4) : (!llvm.ptr, i64) -> ()
    return
  ^go:
    %pkt = layout.addr %hs, @msg_hs::@pkt : !llvm.ptr
    %ts = layout.addr %hs, @msg_hs::@ts : !llvm.ptr
    %pro = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @prologue(%pro, %msg) : (!llvm.ptr, !llvm.ptr) -> ()
    %sk = layout.addr %ep, @msg_ep::@priv : !llvm.ptr
    %e0 = llvm.call @noise_ik_init(%hs, %c0, %pro, %c16, %sk, %null, %null) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %body = llvm.getelementptr %msg[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = llvm.call @noise_ik_read1(%hs, %body, %c108, %ts) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %auth = arith.cmpi eq, %n, %c12 : i64
    %answered = scf.if %auth -> (i1) {
      %rs = llvm.call @noise_hs_remote_static(%hs) : (!llvm.ptr) -> !llvm.ptr
      %peer = func.call @find_peer(%ep, %rs) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %known = llvm.icmp "ne" %peer, %null : !llvm.ptr
      %r1 = scf.if %known -> (i1) {
        %fl = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
        %last = layout.addr %peer, @msg_peer::@last_ts : !llvm.ptr
        %cmp = llvm.call @memcmp(%ts, %last, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z = arith.constant 0 : i32
        %newer = arith.cmpi sgt, %cmp, %z : i32
        %res:2 = scf.if %newer -> (i64, !llvm.ptr) {
          %u = llvm.call @memcpy(%last, %ts, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %presp = layout.load %peer, @msg_peer::@presp : !llvm.ptr -> i64
          %cur = layout.load %peer, @msg_peer::@cur : !llvm.ptr -> i64
          %prev = layout.load %peer, @msg_peer::@prev : !llvm.ptr -> i64
          %pinit = layout.load %peer, @msg_peer::@pinit : !llvm.ptr -> i64
          %fs = func.call @free_slot(%cur, %prev, %pinit) : (i64, i64, i64) -> i64
          %reuse = arith.cmpi sge, %presp, %c0 : i64
          %slot = arith.select %reuse, %presp, %fs : i64
          %v = func.call @slot_take(%peer, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %slot, %peer, @msg_peer::@presp : i64, !llvm.ptr
          scf.yield %slot, %v : i64, !llvm.ptr
        } else {
          %none = arith.constant -1 : i64
          scf.yield %none, %null : i64, !llvm.ptr
        }
        llvm.call @spin_unlock_irqrestore(%peer, %fl) : (!llvm.ptr, i64) -> ()
        func.call @sess_retire(%res#1) : (!llvm.ptr) -> ()
        %r2 = scf.if %newer -> (i1) {
          %id = layout.load %peer, @msg_peer::@id : !llvm.ptr -> i64
          %idx = func.call @new_index(%id, %res#0) : (i64, i64) -> i64
          %sp = layout.addr %msg, @msg_hs_hdr::@index : !llvm.ptr
          %sidx = llvm.call @le32_ld(%sp) : (!llvm.ptr) -> i64
          %t2 = arith.constant 2 : i8
          llvm.store %t2, %pkt : i8, !llvm.ptr
          %rp = layout.addr %pkt, @msg_hs_hdr::@index : !llvm.ptr
          func.call @put32(%rp, %sidx) : (!llvm.ptr, i64) -> ()
          %p4 = llvm.alloca %c8 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          func.call @put32(%p4, %idx) : (!llvm.ptr, i64) -> ()
          %out = llvm.getelementptr %pkt[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %m = llvm.call @noise_ik_write2(%hs, %p4, %c4, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          %wrote = arith.cmpi eq, %m, %c52 : i64
          scf.if %wrote {
            %sess = func.call @sess_new(%hs, %idx, %sidx, %c0) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
            %fl2 = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
            %ref = func.call @slot_ref(%peer, %res#0) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %sess, %ref atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            func.call @set_endpoint(%peer, %from, %port) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            llvm.call @spin_unlock_irqrestore(%peer, %fl2) : (!llvm.ptr, i64) -> ()
            func.call @stat(%ep, %c2) : (!llvm.ptr, i64) -> ()
            %sock = layout.load %ep, @msg_ep::@sock atomic acquire : !llvm.ptr -> !llvm.ptr
            %x = llvm.call @udp_sendto(%sock, %from, %port, %pkt, %c57) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          }
          scf.yield %wrote : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.yield %r2 : i1
      } else {
        %f2 = arith.constant false
        scf.yield %f2 : i1
      }
      scf.yield %r1 : i1
    } else {
      %f3 = arith.constant false
      scf.yield %f3 : i1
    }
    %t = arith.constant true
    %rej = arith.xori %answered, %t : i1
    scf.if %rej {
      func.call @stat(%ep, %c4) : (!llvm.ptr, i64) -> ()
    }
    func.call @hs_free(%hs) : (!llvm.ptr) -> ()
    return
  }

  // Response: completes the peer's pending initiator handshake when the
  // receiver index matches and message 2 authenticates.
  func.func private @process_resp(%ep: !llvm.ptr, %msg: !llvm.ptr, %from: !llvm.ptr, %port: i64) {
    %hl = layout.size @msg_hs_hdr
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c52 = arith.constant 52 : i64
    %c63 = arith.constant 63 : i64
    %c320 = layout.size @noise_hs
    %none = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rp = layout.addr %msg, @msg_hs_hdr::@index : !llvm.ptr
    %ridx = llvm.call @le32_ld(%rp) : (!llvm.ptr) -> i64
    %id0 = arith.shrui %ridx, %c2 : i64
    %id = arith.andi %id0, %c63 : i64
    %np = layout.load %ep, @msg_ep::@npeers atomic acquire : !llvm.ptr -> i64
    %known = arith.cmpi ult, %id, %np : i64
    %ok = scf.if %known -> (i1) {
      %peer = func.call @peer_at(%ep, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %copy = llvm.call @alloc_zeroed(%c320) : (i64) -> !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
      %hsp = layout.load %peer, @msg_peer::@hs atomic acquire : !llvm.ptr -> !llvm.ptr
      %pidx = layout.load %peer, @msg_peer::@hs_index : !llvm.ptr -> i64
      %hashs = llvm.icmp "ne" %hsp, %null : !llvm.ptr
      %same = arith.cmpi eq, %pidx, %ridx : i64
      // Without memory for the copy the response is dropped (the
      // handshake retransmits its init).
      %copyok = llvm.icmp "ne" %copy, %null : !llvm.ptr
      %match0 = arith.andi %hashs, %same : i1
      %match = arith.andi %match0, %copyok : i1
      scf.if %match {
        llvm.call @noise_hs_copy(%copy, %hsp) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      llvm.call @spin_unlock_irqrestore(%peer, %fl) : (!llvm.ptr, i64) -> ()
      %r1 = scf.if %match -> (i1) {
        %p4 = llvm.alloca %c8 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %body = llvm.getelementptr %msg[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.call @noise_ik_read2(%copy, %body, %c52, %p4) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %auth = arith.cmpi eq, %m, %c4 : i64
        %r2 = scf.if %auth -> (i1) {
          %remote = llvm.call @le32_ld(%p4) : (!llvm.ptr) -> i64
          %c1i = arith.constant 1 : i64
          %sess = func.call @sess_new(%copy, %ridx, %remote, %c1i) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
          %fl2 = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
          %hsq = layout.load %peer, @msg_peer::@hs atomic acquire : !llvm.ptr -> !llvm.ptr
          %pidx2 = layout.load %peer, @msg_peer::@hs_index : !llvm.ptr -> i64
          %has2 = llvm.icmp "ne" %hsq, %null : !llvm.ptr
          %same2 = arith.cmpi eq, %pidx2, %ridx : i64
          %still = arith.andi %has2, %same2 : i1
          %victim = scf.if %still -> (!llvm.ptr) {
            layout.store %null, %peer, @msg_peer::@hs atomic release : !llvm.ptr, !llvm.ptr
            %slot = arith.andi %ridx, %c3 : i64
            %oldprev = layout.load %peer, @msg_peer::@prev : !llvm.ptr -> i64
            %cur = layout.load %peer, @msg_peer::@cur : !llvm.ptr -> i64
            %v = func.call @slot_take(%peer, %oldprev) : (!llvm.ptr, i64) -> !llvm.ptr
            %ref = func.call @slot_ref(%peer, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %sess, %ref atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            layout.store %cur, %peer, @msg_peer::@prev : i64, !llvm.ptr
            layout.store %slot, %peer, @msg_peer::@cur atomic release : i64, !llvm.ptr
            layout.store %none, %peer, @msg_peer::@pinit : i64, !llvm.ptr
            func.call @stat(%ep, %c3) : (!llvm.ptr, i64) -> ()
            layout.store %ridx, %peer, @msg_peer::@done_index atomic release : i64, !llvm.ptr
            func.call @set_endpoint(%peer, %from, %port) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            scf.yield %v : !llvm.ptr
          } else {
            scf.yield %null : !llvm.ptr
          }
          llvm.call @spin_unlock_irqrestore(%peer, %fl2) : (!llvm.ptr, i64) -> ()
          scf.if %still {
            func.call @hs_free(%hsq) : (!llvm.ptr) -> ()
            func.call @sess_retire(%victim) : (!llvm.ptr) -> ()
            %w = layout.addr %peer, @msg_peer::@hs_wait : !llvm.ptr
            work.wake %w, %c0
          } else {
            func.call @sess_free(%sess) : (!llvm.ptr) -> ()
          }
          scf.yield %still : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.yield %r2 : i1
      } else {
        %f2 = arith.constant false
        scf.yield %f2 : i1
      }
      func.call @hs_free(%copy) : (!llvm.ptr) -> ()
      scf.yield %r1 : i1
    } else {
      %f3 = arith.constant false
      scf.yield %f3 : i1
    }
    %t = arith.constant true
    %rej = arith.xori %ok, %t : i1
    scf.if %rej {
      func.call @stat(%ep, %c4) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // One queued handshake message (a stealable task of the worker): the
  // init or response, then the node is freed.
  func.func private @hs_task(%node: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %t1 = arith.constant 1 : i8
    %hsz = layout.size @msg_hs_node
    %ep = layout.load %node, @msg_hs_node::@ep : !llvm.ptr -> !llvm.ptr
    %port = layout.load %node, @msg_hs_node::@port : !llvm.ptr -> i64
    %from = layout.addr %node, @msg_hs_node::@from : !llvm.ptr
    %msg = llvm.getelementptr %node[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ty = llvm.load %msg : !llvm.ptr -> i8
    %init = arith.cmpi eq, %ty, %t1 : i8
    scf.if %init {
      func.call @process_init(%ep, %msg, %from, %port) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      func.call @process_resp(%ep, %msg, %from, %port) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    llvm.call @free(%node) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Handshake worker, until msg_close: each round takes the queued
  // handshake messages (up to MSG_HS_FANOUT) and runs every one as a
  // batch-class task on this CPU's work-stealing deque, so idle CPUs steal
  // the X25519 work (about 160 us per message) while the worker runs one
  // itself at the join; messages of one peer serialise on its lock inside
  // process_init / process_resp.
  func.func private @worker(%ep: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %fan = layout.constant @MSG_HS_FANOUT
    %w = layout.addr %ep, @msg_ep::@hs_wait : !llvm.ptr
    %hq = layout.load %ep, @msg_ep::@hsq : !llvm.ptr -> !llvm.ptr
    %tasks = llvm.alloca %fan x !llvm.ptr : (i64) -> !llvm.ptr
    scf.while (%go = %true) : (i1) -> () {
      scf.condition(%go)
    } do {
      %node = func.call @mb_take_or_arm(%hq, %w) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %has = llvm.icmp "ne" %node, %null : !llvm.ptr
      // msg_close stores closing, fences and wakes: read after the re-arm.
      %closing = layout.load %ep, @msg_ep::@closing atomic acquire : !llvm.ptr -> i64
      %open = arith.cmpi eq, %closing, %c0 : i64
      %empty = arith.xori %has, %true : i1
      %idle = arith.andi %empty, %open : i1
      scf.if %has {
        %n:2 = scf.while (%k = %c0, %nd = %node) : (i64, !llvm.ptr) -> (i64, !llvm.ptr) {
          %room = arith.cmpi slt, %k, %fan : i64
          %some = llvm.icmp "ne" %nd, %null : !llvm.ptr
          %go2 = arith.andi %room, %some : i1
          scf.condition(%go2) %k, %nd : i64, !llvm.ptr
        } do {
        ^bb0(%k: i64, %nd: !llvm.ptr):
          layout.store %ep, %nd, @msg_hs_node::@ep : !llvm.ptr, !llvm.ptr
          %t = work.spawn @hs_task(%nd) batch
          %tp = llvm.getelementptr %tasks[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
          // Out of memory for the task: run it here.
          %none = llvm.icmp "eq" %t, %null : !llvm.ptr
          scf.if %none {
            %r = func.call @hs_task(%nd) : (!llvm.ptr) -> i64
          }
          %k1 = arith.addi %k, %c1 : i64
          %more = arith.cmpi slt, %k1, %fan : i64
          %nx = scf.if %more -> (!llvm.ptr) {
            %x = func.call @mb_take(%hq) : (!llvm.ptr) -> !llvm.ptr
            scf.yield %x : !llvm.ptr
          } else {
            scf.yield %null : !llvm.ptr
          }
          scf.yield %k1, %nx : i64, !llvm.ptr
        }
        scf.for %i = %c0 to %n#0 step %c1 : i64 {
          %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
          %some = llvm.icmp "ne" %t, %null : !llvm.ptr
          scf.if %some {
            %j = work.join %t
          }
        }
      }
      scf.if %idle {
        %v = work.wait %w
      }
      %more = arith.ori %has, %open : i1
      scf.yield %more : i1
    }
    return %c0 : i64
  }

  //===-- receive dispatch ----------------------------------------------===//

  // Transport packet (receive task, RCU read side): session lookup and age
  // check, then the frame (DATA or ACK); an authentic packet confirms a
  // pending responder session and updates the peer's endpoint (a DATA
  // frame before its message can be delivered).
  func.func private @rx_transport(%ep: !llvm.ptr, %data: !llvm.ptr, %len: i64, %from: !llvm.ptr, %port: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %reject_after = arith.constant 180000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hw = layout.size @msg_wire_hdr
    %hf = layout.size @msg_data_frame
    %ha = layout.size @msg_ack_frame
    %hs = layout.addr %data, @msg_wire_hdr::@hs : !llvm.ptr
    %idp = layout.addr %hs, @msg_hs_hdr::@index : !llvm.ptr
    %idx = llvm.call @le32_ld(%idp) : (!llvm.ptr) -> i64
    %id0 = arith.shrui %idx, %c2 : i64
    %id = arith.andi %id0, %c63 : i64
    %slot = arith.andi %idx, %c3 : i64
    %np = layout.load %ep, @msg_ep::@npeers atomic acquire : !llvm.ptr -> i64
    %known = arith.cmpi ult, %id, %np : i64
    %t0 = arith.addi %hw, %ha : i64
    %minlen = arith.addi %t0, %c16 : i64
    %long = arith.cmpi uge, %len, %minlen : i64
    // No sender builds a datagram above MSG_PKT_MAX (frag_size); the
    // receive paths decrypt a fragment they already hold into an
    // MSG_PKT_MAX scratch buffer, so a longer one is malformed.
    %pmax = layout.constant @MSG_PKT_MAX
    %fits = arith.cmpi ule, %len, %pmax : i64
    %sized = arith.andi %long, %fits : i1
    %go = arith.andi %sized, %known : i1
    %st = scf.if %go -> (i64) {
      %peer = func.call @peer_at(%ep, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %ref = func.call @slot_ref(%peer, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = llvm.load %ref atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %s, %null : !llvm.ptr
      %r1 = scf.if %has -> (i64) {
        %li = layout.load %s, @msg_sess::@local : !llvm.ptr -> i64
        %same = arith.cmpi eq, %li, %idx : i64
        %born = layout.load %s, @msg_sess::@created : !llvm.ptr -> i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %age = arith.subi %now, %born : i64
        %young = arith.cmpi slt, %age, %reject_after : i64
        %use = arith.andi %same, %young : i1
        %r2 = scf.if %use -> (i64) {
          %kp = llvm.getelementptr %data[%hw] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %kind = func.call @get8(%kp) : (!llvm.ptr) -> i64
          %isdata = arith.cmpi eq, %kind, %c1 : i64
          %isack = arith.cmpi eq, %kind, %c2 : i64
          %t1 = arith.addi %hw, %hf : i64
          %dmin = arith.addi %t1, %c16 : i64
          %dlong = arith.cmpi uge, %len, %dmin : i64
          %dok = arith.andi %isdata, %dlong : i1
          %r3 = scf.if %dok -> (i64) {
            %v = func.call @rx_frag(%ep, %peer, %s, %slot, %data, %len, %from, %port) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
            scf.yield %v : i64
          } else {
            %r4 = scf.if %isack -> (i64) {
              %v = func.call @rx_ack(%ep, %peer, %s, %data, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
              %auth = arith.cmpi eq, %v, %c0 : i64
              scf.if %auth {
                func.call @confirm(%peer, %slot, %from, %port) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
              }
              scf.yield %v : i64
            } else {
              scf.yield %c1 : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %c1 : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %c1 : i64
    }
    %rej = arith.cmpi eq, %st, %c1 : i64
    scf.if %rej {
      func.call @stat(%ep, %c1) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // UDP receive callback (receive task, RCU read side): transport packets
  // are handled here; well-formed handshake messages are copied to the
  // worker as @msg_hs_node + message.
  func.func private @on_dgram(%ep: !llvm.ptr, %sock: !llvm.ptr, %data: !llvm.ptr, %len: i64, %from: !llvm.ptr, %port: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c57 = arith.constant 57 : i64
    %c113 = arith.constant 113 : i64
    %hl = layout.size @msg_hs_hdr
    %some = arith.cmpi uge, %len, %hl : i64
    scf.if %some {
      %tp = layout.addr %data, @msg_hs_hdr::@type : !llvm.ptr
      %ty = func.call @get8(%tp) : (!llvm.ptr) -> i64
      %istp = arith.cmpi eq, %ty, %c3 : i64
      scf.if %istp {
        func.call @rx_transport(%ep, %data, %len, %from, %port) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      } else {
        %i1 = arith.cmpi eq, %ty, %c1 : i64
        %l1 = arith.cmpi eq, %len, %c113 : i64
        %k1 = arith.andi %i1, %l1 : i1
        %i2 = arith.cmpi eq, %ty, %c2 : i64
        %l2 = arith.cmpi eq, %len, %c57 : i64
        %k2 = arith.andi %i2, %l2 : i1
        %hs = arith.ori %k1, %k2 : i1
        scf.if %hs {
          %hsz = layout.size @msg_hs_node
          %sz = arith.addi %len, %hsz : i64
          %node = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
          %nnull = llvm.mlir.zero : !llvm.ptr
          %got = llvm.icmp "ne" %node, %nnull : !llvm.ptr
          %room = scf.if %got -> (i1) {
            layout.store %len, %node, @msg_hs_node::@len : i64, !llvm.ptr
            layout.store %port, %node, @msg_hs_node::@port : i64, !llvm.ptr
            %fa = layout.addr %node, @msg_hs_node::@from : !llvm.ptr
            llvm.call @ipa_copy(%fa, %from) : (!llvm.ptr, !llvm.ptr) -> ()
            %m = llvm.getelementptr %node[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %u = llvm.call @memcpy(%m, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %hq = layout.load %ep, @msg_ep::@hsq : !llvm.ptr -> !llvm.ptr
            %w = layout.addr %ep, @msg_ep::@hs_wait : !llvm.ptr
            %posted = func.call @mb_post(%hq, %node, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
            scf.yield %posted : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          // A full mailbox or no memory: the handshake message is dropped
          // (the initiator retransmits).
          scf.if %room {
          } else {
            llvm.call @free(%node) : (!llvm.ptr) -> ()
            func.call @stat(%ep, %c6) : (!llvm.ptr, i64) -> ()
          }
        } else {
          func.call @stat(%ep, %c4) : (!llvm.ptr, i64) -> ()
        }
      }
    }
    return
  }

  // IK handshake as initiator (the caller owns the peer's handshake):
  // attempts with a fresh ephemeral key and index, retransmitted after
  // 250 ms, 500 ms, ... 4 s, until a response completes (0) or the
  // deadline passes (-ETIMEDOUT).
  func.func private @handshake(%ep: !llvm.ptr, %peer: !llvm.ptr, %deadline: i64) -> i64 {
    %hl = layout.size @msg_hs_hdr
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c113 = arith.constant 113 : i64
    %none = arith.constant -1 : i64
    %wait = arith.constant -4096 : i64
    %etimedout = arith.constant -110 : i64
    %first = arith.constant 250000000 : i64
    %cap = arith.constant 4000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w = layout.addr %peer, @msg_peer::@hs_wait : !llvm.ptr
    %a = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pro = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %res:2 = scf.while (%bo = %first, %st = %wait) : (i64, i64) -> (i64, i64) {
      %again = arith.cmpi eq, %st, %wait : i64
      scf.condition(%again) %bo, %st : i64, i64
    } do {
    ^bb0(%bo2: i64, %st2: i64):
      %hsz = layout.size @msg_hs
      %hs = llvm.call @alloc_zeroed(%hsz) : (i64) -> !llvm.ptr
      %hsok = llvm.icmp "ne" %hs, %null : !llvm.ptr
      %att:2 = scf.if %hsok -> (i64, i64) {
      %pkt = layout.addr %hs, @msg_hs::@pkt : !llvm.ptr
      // Reserve the pinit slot (kept across attempts) and an index.
      %fl = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
      %pinit = layout.load %peer, @msg_peer::@pinit : !llvm.ptr -> i64
      %cur = layout.load %peer, @msg_peer::@cur : !llvm.ptr -> i64
      %prev = layout.load %peer, @msg_peer::@prev : !llvm.ptr -> i64
      %presp = layout.load %peer, @msg_peer::@presp : !llvm.ptr -> i64
      %fs = func.call @free_slot(%cur, %prev, %presp) : (i64, i64, i64) -> i64
      %kept = arith.cmpi sge, %pinit, %c0 : i64
      %slot = arith.select %kept, %pinit, %fs : i64
      layout.store %slot, %peer, @msg_peer::@pinit : i64, !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%peer, %fl) : (!llvm.ptr, i64) -> ()
      %id = layout.load %peer, @msg_peer::@id : !llvm.ptr -> i64
      %idx = func.call @new_index(%id, %slot) : (i64, i64) -> i64
      %t1 = arith.constant 1 : i8
      llvm.store %t1, %pkt : i8, !llvm.ptr
      %ip = layout.addr %pkt, @msg_hs_hdr::@index : !llvm.ptr
      func.call @put32(%ip, %idx) : (!llvm.ptr, i64) -> ()
      func.call @prologue(%pro, %pkt) : (!llvm.ptr, !llvm.ptr) -> ()
      %sk = layout.addr %ep, @msg_ep::@priv : !llvm.ptr
      %rs = layout.addr %peer, @msg_peer::@pub : !llvm.ptr
      %c1i = arith.constant 1 : i64
      %e0 = llvm.call @noise_ik_init(%hs, %c1i, %pro, %c16, %sk, %rs, %null) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      func.call @tai64n(%ts) : (!llvm.ptr) -> ()
      %body = llvm.getelementptr %pkt[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = llvm.call @noise_ik_write1(%hs, %ts, %c12, %body) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      // Publish; the previous attempt's state is dropped.
      %fl2 = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
      %old = layout.load %peer, @msg_peer::@hs atomic acquire : !llvm.ptr -> !llvm.ptr
      layout.store %hs, %peer, @msg_peer::@hs atomic release : !llvm.ptr, !llvm.ptr
      layout.store %idx, %peer, @msg_peer::@hs_index : i64, !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%peer, %fl2) : (!llvm.ptr, i64) -> ()
      func.call @hs_free(%old) : (!llvm.ptr) -> ()
      %port = func.call @get_endpoint(%peer, %a) : (!llvm.ptr, !llvm.ptr) -> i64
      %sock = layout.load %ep, @msg_ep::@sock atomic acquire : !llvm.ptr -> !llvm.ptr
      %x = llvm.call @udp_sendto(%sock, %a, %port, %pkt, %c113) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %next = arith.addi %now, %bo2 : i64
      %until = arith.minsi %next, %deadline : i64
      %woke = llvm.call @net_timed_wait(%w, %until) : (!llvm.ptr, i64) -> i1
      %didx = layout.load %peer, @msg_peer::@done_index atomic acquire : !llvm.ptr -> i64
      %done = arith.cmpi eq, %didx, %idx : i64
      %now2 = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sge, %now2, %deadline : i64
      %t = arith.constant true
      %notdone = arith.xori %done, %t : i1
      %giveup = arith.andi %notdone, %late : i1
      scf.if %giveup {
        %fl3 = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
        %p = layout.load %peer, @msg_peer::@hs atomic acquire : !llvm.ptr -> !llvm.ptr
        layout.store %null, %peer, @msg_peer::@hs atomic release : !llvm.ptr, !llvm.ptr
        layout.store %none, %peer, @msg_peer::@pinit : i64, !llvm.ptr
        llvm.call @spin_unlock_irqrestore(%peer, %fl3) : (!llvm.ptr, i64) -> ()
        func.call @hs_free(%p) : (!llvm.ptr) -> ()
      }
      %r0 = arith.select %giveup, %etimedout, %wait : i64
      %r = arith.select %done, %c0, %r0 : i64
      %b2 = arith.muli %bo2, %c2 : i64
      %nbo = arith.minsi %b2, %cap : i64
      scf.yield %nbo, %r : i64, i64
      } else {
        // No memory for an attempt's state: the send fails with -ENOMEM.
        %enomem = arith.constant -12 : i64
        scf.yield %bo2, %enomem : i64, i64
      }
      scf.yield %att#0, %att#1 : i64, i64
    }
    return %res#1 : i64
  }


  //===-- send ----------------------------------------------------------===//

  // A usable session is missing: run the handshake as the peer's owner, or
  // wait for the owner.  0 (try again) or -ETIMEDOUT.
  func.func private @need_session(%ep: !llvm.ptr, %peer: !llvm.ptr, %deadline: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %etimedout = arith.constant -110 : i64
    %forever_ns = arith.constant 9223372036854775807 : i64
    %w = layout.addr %peer, @msg_peer::@hs_wait : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %late = arith.cmpi sge, %now, %deadline : i64
    %r = scf.if %late -> (i64) {
      scf.yield %etimedout : i64
    } else {
      %fl = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
      %busy = layout.load %peer, @msg_peer::@hs_owner : !llvm.ptr -> i64
      %owner = arith.cmpi eq, %busy, %c0 : i64
      scf.if %owner {
        layout.store %c1, %peer, @msg_peer::@hs_owner : i64, !llvm.ptr
        llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      }
      llvm.call @spin_unlock_irqrestore(%peer, %fl) : (!llvm.ptr, i64) -> ()
      %v = scf.if %owner -> (i64) {
        %h = func.call @handshake(%ep, %peer, %deadline) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %fl2 = llvm.call @spin_lock_irqsave(%peer) : (!llvm.ptr) -> i64
        layout.store %c0, %peer, @msg_peer::@hs_owner : i64, !llvm.ptr
        llvm.call @spin_unlock_irqrestore(%peer, %fl2) : (!llvm.ptr, i64) -> ()
        work.wake %w, %c0
        scf.yield %h : i64
      } else {
        %forever = arith.cmpi eq, %deadline, %forever_ns : i64
        scf.if %forever {
          %b = work.wait %w
        } else {
          %b2 = llvm.call @net_timed_wait(%w, %deadline) : (!llvm.ptr, i64) -> i1
        }
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Drives outbound message m until it is acknowledged (0) or the
  // deadline passes (-ETIMEDOUT): decide under tx_lock, then send, wait or
  // handshake outside it.
  func.func private @deliver(%ep: !llvm.ptr, %peer: !llvm.ptr, %m: !llvm.ptr, %deadline: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %again = arith.constant -4096 : i64
    %need = arith.constant -4097 : i64
    %etimedout = arith.constant -110 : i64
    %forever_ns = arith.constant 9223372036854775807 : i64
    %w = layout.addr %m, @msg_out::@wait : !llvm.ptr
    %lk = layout.addr %peer, @msg_peer::@tx_lock : !llvm.ptr
    // One burst's fragment indices, DATA flags and low marks (entry-block
    // allocas: reused by every round).
    %bmax = layout.constant @MSG_BURST
    %idx = llvm.alloca %bmax x i64 : (i64) -> !llvm.ptr
    %flg = llvm.alloca %bmax x i64 : (i64) -> !llvm.ptr
    %low = llvm.alloca %bmax x i64 : (i64) -> !llvm.ptr
    %res = scf.while (%st = %again) : (i64) -> i64 {
      %more = arith.cmpi eq, %st, %again : i64
      scf.condition(%more) %st : i64
    } do {
    ^bb0(%st0: i64):
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      llvm.fence seq_cst
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %d:5 = func.call @decide(%ep, %peer, %m, %deadline) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      %act = arith.index_cast %d#0 : i64 to index
      %next = scf.index_switch %act -> i64
      case 0 {
        scf.yield %c0 : i64
      }
      case 1 {
        scf.yield %etimedout : i64
      }
      case 3 {
        %forever = arith.cmpi eq, %d#2, %forever_ns : i64
        scf.if %forever {
          %b = work.wait %w
        } else {
          %b2 = llvm.call @net_timed_wait(%w, %d#2) : (!llvm.ptr, i64) -> i1
        }
        scf.yield %again : i64
      }
      case 4 {
        scf.yield %again : i64
      }
      default {
        // 2 send, 5 probe: with a send, every further fragment decide
        // releases now joins the burst (up to MSG_BURST), sealed as one
        // batch and sent in order.
        llvm.store %d#1, %idx : i64, !llvm.ptr
        llvm.store %d#3, %flg : i64, !llvm.ptr
        llvm.store %d#4, %low : i64, !llvm.ptr
        %c2b = arith.constant 2 : i64
        %c1b = arith.constant 1 : i64
        %more0 = arith.cmpi eq, %d#0, %c2b : i64
        %k:2 = scf.while (%n = %c1b, %go = %more0) : (i64, i1) -> (i64, i1) {
          %room = arith.cmpi slt, %n, %bmax : i64
          %g = arith.andi %room, %go : i1
          scf.condition(%g) %n, %go : i64, i1
        } do {
        ^bb0(%n: i64, %go: i1):
          %fl3 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          %e:5 = func.call @decide(%ep, %peer, %m, %deadline) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64, i64, i64, i64)
          llvm.call @spin_unlock_irqrestore(%lk, %fl3) : (!llvm.ptr, i64) -> ()
          %snd = arith.cmpi eq, %e#0, %c2b : i64
          scf.if %snd {
            %ip = llvm.getelementptr %idx[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %e#1, %ip : i64, !llvm.ptr
            %fp = llvm.getelementptr %flg[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %e#3, %fp : i64, !llvm.ptr
            %lp = llvm.getelementptr %low[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %e#4, %lp : i64, !llvm.ptr
          }
          %n1 = arith.addi %n, %c1b : i64
          %nn = arith.select %snd, %n1, %n : i64
          scf.yield %nn, %snd : i64, i1
        }
        %r = func.call @tx_burst(%ep, %peer, %m, %idx, %flg, %low, %k#0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        %needs = arith.cmpi eq, %r, %need : i64
        %v = scf.if %needs -> (i64) {
          // Not sent: back to the retransmission queue, then a handshake.
          %fl2 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          scf.for %j = %c0 to %k#0 step %c1b : i64 {
            %ip = llvm.getelementptr %idx[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %i = llvm.load %ip : !llvm.ptr -> i64
            %fp = func.call @frag_ptr(%m, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %sent = layout.load %fp, @msg_frag::@sent : !llvm.ptr -> i64
            %fly = arith.cmpi sgt, %sent, %c0 : i64
            scf.if %fly {
              func.call @mark_lost(%peer, %m, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            }
          }
          llvm.call @spin_unlock_irqrestore(%lk, %fl2) : (!llvm.ptr, i64) -> ()
          %h = func.call @need_session(%ep, %peer, %deadline) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %ok = arith.cmpi eq, %h, %c0 : i64
          %v2 = arith.select %ok, %again, %h : i64
          scf.yield %v2 : i64
        } else {
          scf.yield %again : i64
        }
        scf.yield %v : i64
      }
      scf.yield %next : i64
    }
    return %res : i64
  }

  //===-- API -----------------------------------------------------------===//

  func.func @msg_init(%priv: !llvm.ptr, %port: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @msg_ep
    %ep = llvm.call @alloc_zeroed(%esz) : (i64) -> !llvm.ptr
    %epok = llvm.icmp "ne" %ep, %null : !llvm.ptr
    cf.cond_br %epok, ^go, ^oom
  ^oom:
    return %null : !llvm.ptr
  ^go:
    %sk = layout.addr %ep, @msg_ep::@priv : !llvm.ptr
    %given = llvm.icmp "ne" %priv, %null : !llvm.ptr
    scf.if %given {
      %u = llvm.call @memcpy(%sk, %priv, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      llvm.call @rng_bytes(%sk, %c32) : (!llvm.ptr, i64) -> ()
    }
    %pk = layout.addr %ep, @msg_ep::@pub : !llvm.ptr
    %ok = llvm.call @x25519_base(%pk, %sk) : (!llvm.ptr, !llvm.ptr) -> i64
    %rn = llvm.call @rng_u64() : () -> i64
    %r32 = arith.andi %rn, %m32 : i64
    %inc = arith.ori %r32, %c1 : i64
    layout.store %inc, %ep, @msg_ep::@inc : i64, !llvm.ptr
    %sock = llvm.call @udp_open() : () -> !llvm.ptr
    %hassock = llvm.icmp "ne" %sock, %null : !llvm.ptr
    %bound = scf.if %hassock -> (i1) {
      %e = llvm.call @udp_bind(%sock, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %mcls = layout.constant @TXC_MSG
      %mc = llvm.call @udp_set_class(%sock, %mcls) : (!llvm.ptr, i64) -> i64
      %b = arith.cmpi eq, %e, %c0 : i64
      scf.yield %b : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %icap = layout.constant @MSG_INBOX_CAP
    %hcap = layout.constant @MSG_HSQ_CAP
    %iq = llvm.call @mpsc_create(%icap, %c8) : (i64, i64) -> !llvm.ptr
    %hq = llvm.call @mpsc_create(%hcap, %c8) : (i64, i64) -> !llvm.ptr
    %nst = layout.constant @MSG_STATS
    %st = func.call @pcpu_ctr_new(%nst) : (i64) -> !llvm.ptr
    %hasi = llvm.icmp "ne" %iq, %null : !llvm.ptr
    %hash = llvm.icmp "ne" %hq, %null : !llvm.ptr
    %hasst = llvm.icmp "ne" %st, %null : !llvm.ptr
    %boxes0 = arith.andi %hasi, %hash : i1
    %boxes = arith.andi %boxes0, %hasst : i1
    %usable = arith.andi %bound, %boxes : i1
    %r = scf.if %usable -> (!llvm.ptr) {
      layout.store %st, %ep, @msg_ep::@stats : !llvm.ptr, !llvm.ptr
      layout.store %iq, %ep, @msg_ep::@inbox : !llvm.ptr, !llvm.ptr
      layout.store %hq, %ep, @msg_ep::@hsq : !llvm.ptr, !llvm.ptr
      layout.store %sock, %ep, @msg_ep::@sock atomic release : !llvm.ptr, !llvm.ptr
      %lp = llvm.call @udp_local_port(%sock) : (!llvm.ptr) -> i64
      layout.store %lp, %ep, @msg_ep::@port : i64, !llvm.ptr
      %ww = layout.addr %ep, @msg_ep::@hs_wait : !llvm.ptr
      llvm.call @wait_init(%ww) : (!llvm.ptr) -> ()
      %iw = layout.addr %ep, @msg_ep::@inbox_wait : !llvm.ptr
      llvm.call @wait_init(%iw) : (!llvm.ptr) -> ()
      %t = work.spawn @worker(%ep) io
      layout.store %t, %ep, @msg_ep::@worker atomic release : !llvm.ptr, !llvm.ptr
      %cbp = work.fn_addr @on_dgram
      llvm.call @udp_set_callback(%sock, %cbp, %ep) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      scf.yield %ep : !llvm.ptr
    } else {
      scf.if %hasi {
        llvm.call @mpsc_destroy(%iq) : (!llvm.ptr) -> ()
      }
      scf.if %hash {
        llvm.call @mpsc_destroy(%hq) : (!llvm.ptr) -> ()
      }
      scf.if %hasst {
        func.call @pcpu_ctr_free(%st) : (!llvm.ptr) -> ()
      }
      scf.if %hassock {
        llvm.call @udp_close(%sock) : (!llvm.ptr) -> ()
      }
      llvm.call @ct_wipe(%sk, %c32) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%ep) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @msg_close(%ep: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = layout.constant @MSG_SLOTS
    %c32 = arith.constant 32 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %sock = layout.load %ep, @msg_ep::@sock atomic acquire : !llvm.ptr -> !llvm.ptr
    // No callback runs once a grace period has passed after unhooking.
    llvm.call @udp_set_callback(%sock, %null, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @synchronize_rcu() : () -> ()
    layout.store %c1, %ep, @msg_ep::@closing atomic release : i64, !llvm.ptr
    llvm.fence seq_cst
    %w = layout.addr %ep, @msg_ep::@hs_wait : !llvm.ptr
    work.wake %w, %c0
    %t = layout.load %ep, @msg_ep::@worker atomic acquire : !llvm.ptr -> !llvm.ptr
    %j = work.join %t
    llvm.call @udp_close(%sock) : (!llvm.ptr) -> ()
    %iq = layout.load %ep, @msg_ep::@inbox : !llvm.ptr -> !llvm.ptr
    scf.while (%go = %true) : (i1) -> () {
      scf.condition(%go)
    } do {
      %node = func.call @mb_take(%iq) : (!llvm.ptr) -> !llvm.ptr
      %has = llvm.icmp "ne" %node, %null : !llvm.ptr
      scf.if %has {
        func.call @in_free(%node) : (!llvm.ptr) -> ()
      }
      scf.yield %has : i1
    }
    llvm.call @mpsc_destroy(%iq) : (!llvm.ptr) -> ()
    %hq = layout.load %ep, @msg_ep::@hsq : !llvm.ptr -> !llvm.ptr
    llvm.call @mpsc_destroy(%hq) : (!llvm.ptr) -> ()
    %np = layout.load %ep, @msg_ep::@npeers atomic acquire : !llvm.ptr -> i64
    scf.for %i = %c0 to %np step %c1 : i64 {
      %peer = func.call @peer_at(%ep, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @drop_below(%peer, %c0, %true) : (!llvm.ptr, i64, i1) -> ()
      %hs = layout.load %peer, @msg_peer::@hs atomic acquire : !llvm.ptr -> !llvm.ptr
      func.call @hs_free(%hs) : (!llvm.ptr) -> ()
      scf.for %k = %c0 to %c4 step %c1 : i64 {
        %s = func.call @slot_take(%peer, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %live = llvm.icmp "ne" %s, %null : !llvm.ptr
        scf.if %live {
          func.call @sess_free(%s) : (!llvm.ptr) -> ()
        }
      }
      llvm.call @free(%peer) : (!llvm.ptr) -> ()
    }
    %sk = layout.addr %ep, @msg_ep::@priv : !llvm.ptr
    llvm.call @ct_wipe(%sk, %c32) : (!llvm.ptr, i64) -> ()
    %stc = layout.load %ep, @msg_ep::@stats : !llvm.ptr -> !llvm.ptr
    func.call @pcpu_ctr_free(%stc) : (!llvm.ptr) -> ()
    llvm.call @free(%ep) : (!llvm.ptr) -> ()
    return
  }

  func.func @msg_public_key(%ep: !llvm.ptr, %out: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %pk = layout.addr %ep, @msg_ep::@pub : !llvm.ptr
    %u = llvm.call @memcpy(%out, %pk, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  func.func @msg_local_port(%ep: !llvm.ptr) -> i64 {
    %p = layout.load %ep, @msg_ep::@port : !llvm.ptr -> i64
    return %p : i64
  }

  func.func @msg_stat(%ep: !llvm.ptr, %k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %n = layout.constant @MSG_STATS
    %last = arith.subi %n, %c1 : i64
    %kk = arith.minui %k, %last : i64
    %st = layout.load %ep, @msg_ep::@stats : !llvm.ptr -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%st, %kk) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  func.func @msg_add_peer(%ep: !llvm.ptr, %pub: !llvm.ptr, %a: !llvm.ptr, %port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c64 = layout.constant @MSG_PEERS
    %none = arith.constant -1 : i64
    %big = arith.constant 9223372036854775807 : i64
    %eexist = arith.constant -17 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %psz = layout.size @msg_peer
    %peer = llvm.call @alloc_zeroed(%psz) : (i64) -> !llvm.ptr
    %peerok = llvm.icmp "ne" %peer, %null : !llvm.ptr
    cf.cond_br %peerok, ^go, ^oom
  ^oom:
    %enomem = arith.constant -12 : i64
    return %enomem : i64
  ^go:
    %k = layout.addr %peer, @msg_peer::@pub : !llvm.ptr
    %u = llvm.call @memcpy(%k, %pub, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %none, %peer, @msg_peer::@cur : i64, !llvm.ptr
    layout.store %none, %peer, @msg_peer::@prev : i64, !llvm.ptr
    layout.store %none, %peer, @msg_peer::@presp : i64, !llvm.ptr
    layout.store %none, %peer, @msg_peer::@pinit : i64, !llvm.ptr
    layout.store %none, %peer, @msg_peer::@done_index : i64, !llvm.ptr
    %cw = layout.constant @MSG_CWND_INIT
    %cwmax = layout.constant @MSG_CWND_MAX
    %rto = layout.constant @MSG_RTO_INIT_NS
    %cr = layout.constant @MSG_CREDIT_INIT
    layout.store %cw, %peer, @msg_peer::@cwnd : i64, !llvm.ptr
    layout.store %cwmax, %peer, @msg_peer::@ssthresh : i64, !llvm.ptr
    layout.store %rto, %peer, @msg_peer::@rto : i64, !llvm.ptr
    layout.store %big, %peer, @msg_peer::@min_rtt : i64, !llvm.ptr
    layout.store %cr, %peer, @msg_peer::@rx_credit : i64, !llvm.ptr
    %w = layout.addr %peer, @msg_peer::@hs_wait : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %hasa = llvm.icmp "ne" %a, %null : !llvm.ptr
    %hasp = arith.cmpi ne, %port, %c0 : i64
    %known = arith.andi %hasa, %hasp : i1
    scf.if %known {
      func.call @set_endpoint(%peer, %a, %port) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %fl = llvm.call @spin_lock_irqsave(%ep) : (!llvm.ptr) -> i64
    %dup = func.call @find_peer(%ep, %pub) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %isdup = llvm.icmp "ne" %dup, %null : !llvm.ptr
    %n = layout.load %ep, @msg_ep::@npeers : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %c64 : i64
    %r0 = arith.select %full, %enospc, %c0 : i64
    %r = arith.select %isdup, %eexist, %r0 : i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      layout.store %n, %peer, @msg_peer::@id : i64, !llvm.ptr
      layout.store %peer, %ep, @msg_ep::@peers[%n] atomic release : !llvm.ptr, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %ep, @msg_ep::@npeers atomic release : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%ep, %fl) : (!llvm.ptr, i64) -> ()
    %t = arith.constant true
    %bad = arith.xori %ok, %t : i1
    scf.if %bad {
      llvm.call @free(%peer) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  func.func @msg_send(%ep: !llvm.ptr, %pub: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %emsgsize = arith.constant -90 : i64
    %edestaddrreq = arith.constant -89 : i64
    %forever_ns = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mmax = layout.constant @MSG_MAX_LEN
    %un = layout.constant @MSG_UNSCHED
    %a = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %peer = func.call @find_peer(%ep, %pub) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %nopeer = llvm.icmp "eq" %peer, %null : !llvm.ptr
    cf.cond_br %nopeer, ^ret(%enoent : i64), ^args
  ^args:
    %big = arith.cmpi ugt, %len, %mmax : i64
    %zero = arith.cmpi eq, %timeout, %c0 : i64
    %e1 = arith.select %zero, %einval, %c0 : i64
    %e2 = arith.select %big, %emsgsize, %e1 : i64
    %bad = arith.cmpi ne, %e2, %c0 : i64
    cf.cond_br %bad, ^ret(%e2 : i64), ^addr
  ^addr:
    %port = func.call @get_endpoint(%peer, %a) : (!llvm.ptr, !llvm.ptr) -> i64
    %noep = arith.cmpi eq, %port, %c0 : i64
    cf.cond_br %noep, ^ret(%edestaddrreq : i64), ^start
  ^start:
    %fsz = func.call @frag_size(%a) : (!llvm.ptr) -> i64
    %fm1 = arith.subi %fsz, %c1 : i64
    %l1 = arith.addi %len, %fm1 : i64
    %nf0 = arith.divui %l1, %fsz : i64
    %nfrag = arith.maxui %nf0, %c1 : i64
    %osz = layout.size @msg_out
    %frsz = layout.size @msg_frag
    %fbytes = arith.muli %nfrag, %frsz : i64
    %m = llvm.call @alloc_zeroed(%osz) : (i64) -> !llvm.ptr
    %frags = llvm.call @alloc_zeroed(%fbytes) : (i64) -> !llvm.ptr
    %nm = llvm.icmp "eq" %m, %null : !llvm.ptr
    %nfr = llvm.icmp "eq" %frags, %null : !llvm.ptr
    %oom = arith.ori %nm, %nfr : i1
    cf.cond_br %oom, ^nomem, ^run
  ^nomem:
    scf.if %nm {
    } else {
      llvm.call @free(%m) : (!llvm.ptr) -> ()
    }
    scf.if %nfr {
    } else {
      llvm.call @free(%frags) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%enomem : i64)
  ^run:
    layout.store %buf, %m, @msg_out::@buf : !llvm.ptr, !llvm.ptr
    layout.store %len, %m, @msg_out::@len : i64, !llvm.ptr
    layout.store %fsz, %m, @msg_out::@fsz : i64, !llvm.ptr
    layout.store %nfrag, %m, @msg_out::@nfrag : i64, !llvm.ptr
    %g = arith.minui %len, %un : i64
    layout.store %g, %m, @msg_out::@grant : i64, !llvm.ptr
    layout.store %frags, %m, @msg_out::@frags : !llvm.ptr, !llvm.ptr
    %w = layout.addr %m, @msg_out::@wait : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %forever = arith.cmpi slt, %timeout, %c0 : i64
    %room = arith.subi %forever_ns, %t0 : i64
    %span = arith.minsi %timeout, %room : i64
    %dl0 = arith.addi %t0, %span : i64
    %deadline = arith.select %forever, %forever_ns, %dl0 : i64
    %lk = layout.addr %peer, @msg_peer::@tx_lock : !llvm.ptr
    %h = layout.addr %peer, @msg_peer::@tx_list : !llvm.ptr
    %node = layout.addr %m, @msg_out::@node : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %seq = layout.load %peer, @msg_peer::@next_seq : !llvm.ptr -> i64
    %seq1 = arith.addi %seq, %c1 : i64
    layout.store %seq1, %peer, @msg_peer::@next_seq : i64, !llvm.ptr
    layout.store %seq, %m, @msg_out::@seq : i64, !llvm.ptr
    llvm.call @il_push_back(%h, %node) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %r = func.call @deliver(%ep, %peer, %m, %deadline) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    // Leave: give back the window, let later messages past the low mark.
    %fl2 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    llvm.call @il_remove(%node) : (!llvm.ptr) -> ()
    %mi = layout.load %m, @msg_out::@inflight : !llvm.ptr -> i64
    %pi = layout.load %peer, @msg_peer::@inflight : !llvm.ptr -> i64
    %pi1 = arith.subi %pi, %mi : i64
    layout.store %pi1, %peer, @msg_peer::@inflight : i64, !llvm.ptr
    func.call @wake_all(%peer) : (!llvm.ptr) -> ()
    llvm.call @spin_unlock_irqrestore(%lk, %fl2) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%frags) : (!llvm.ptr) -> ()
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %r, %c0 : i64
    %k = arith.select %ok, %c7, %c18 : i64
    func.call @stat(%ep, %k) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @msg_recv_view(%ep: !llvm.ptr, %from: !llvm.ptr, %out: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %hsz = layout.size @msg_in
    %wait = arith.constant -4096 : i64
    %eagain = arith.constant -11 : i64
    %etimedout = arith.constant -110 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w = layout.addr %ep, @msg_ep::@inbox_wait : !llvm.ptr
    %iq = layout.load %ep, @msg_ep::@inbox : !llvm.ptr -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %deadline = arith.addi %t0, %timeout : i64
    %forever = arith.cmpi slt, %timeout, %c0 : i64
    %poll = arith.cmpi eq, %timeout, %c0 : i64
    %res = scf.while (%st = %wait) : (i64) -> i64 {
      %again = arith.cmpi eq, %st, %wait : i64
      scf.condition(%again) %st : i64
    } do {
    ^bb0(%st2: i64):
      %node = func.call @mb_take_or_arm(%iq, %w) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      %has = llvm.icmp "ne" %node, %null : !llvm.ptr
      %next = scf.if %has -> (i64) {
        %len = layout.load %node, @msg_in::@len : !llvm.ptr -> i64
        %peer = layout.load %node, @msg_in::@peer : !llvm.ptr -> !llvm.ptr
        %pk = layout.addr %peer, @msg_peer::@pub : !llvm.ptr
        %u = llvm.call @memcpy(%from, %pk, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %pl = llvm.getelementptr %node[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %pl, %out : !llvm.ptr, !llvm.ptr
        scf.yield %len : i64
      } else {
        %r2 = scf.if %poll -> (i64) {
          scf.yield %eagain : i64
        } else {
          %r3 = scf.if %forever -> (i64) {
            %b = work.wait %w
            scf.yield %wait : i64
          } else {
            %now = llvm.call @monotonic_ns() : () -> i64
            %late = arith.cmpi sge, %now, %deadline : i64
            %r4 = scf.if %late -> (i64) {
              scf.yield %etimedout : i64
            } else {
              %wk = llvm.call @net_timed_wait(%w, %deadline) : (!llvm.ptr, i64) -> i1
              scf.yield %wait : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %next : i64
    }
    return %res : i64
  }

  func.func @msg_release(%p: !llvm.ptr) {
    %hsz = layout.size @msg_in
    %z = arith.constant 0 : i64
    %neg = arith.subi %z, %hsz : i64
    %e = llvm.getelementptr %p[%neg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @in_free(%e) : (!llvm.ptr) -> ()
    return
  }
}
