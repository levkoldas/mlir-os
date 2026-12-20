// Private message transport records (guest/net/msg.mlir): endpoint, peer,
// session, outbound and inbound messages, handshake buffer, mailbox nodes
// and the wire headers.  Spin locks are the first word of their record
// (endpoint, peer) or a dedicated i64 field; wait objects are 32 bytes.
// Wire records are byte arrays (little-endian, unaligned: read with
// le32_ld/le64_ld, written with alignment-1 stores); their offsets match
// the wire format.
module {
  layout.const @MSG_PEERS = 64
  layout.const @MSG_SLOTS = 4
  layout.const @MSG_STATS = 20

  // Mailbox capacities (core/queue.mlir MPSC rings of node pointers).
  layout.const @MSG_INBOX_CAP = 256
  layout.const @MSG_HSQ_CAP = 16

  // Messages and fragments.
  layout.const @MSG_MAX_LEN = 1048576       // largest message (1 MiB)
  layout.const @MSG_PKT_MAX = 2048          // largest datagram the transport builds
  layout.const @MSG_BURST = 16              // fragments sealed as one batch (net/msg.mlir tx_burst)
  layout.const @MSG_SACK_MAX = 16           // SACK ranges per ACK frame
  layout.const @MSG_SEQ_WINDOW = 1024       // message IDs tracked for duplicates
  layout.const @MSG_ACK_BATCH = 4           // ACK frames sent per data fragment

  // Receiver (Homa / SIRD credit).
  layout.const @MSG_UNSCHED = 16384         // unscheduled prefix (RTTbytes)
  layout.const @MSG_GRANT_STEP = 32768      // grant beyond the received bytes
  layout.const @MSG_CREDIT_INIT = 131072    // per-peer credit (outstanding grants)
  layout.const @MSG_CREDIT_MIN = 16384
  layout.const @MSG_CREDIT_MAX = 1048576
  layout.const @MSG_RX_MEM = 8388608        // endpoint reassembly budget (bytes)
  layout.const @MSG_RX_MSGS = 32            // messages in reassembly per peer
  layout.const @MSG_RX_RANGES = 64          // received ranges per message

  // Sender (shared-path congestion control, RTO).
  layout.const @MSG_CWND_INIT = 16384
  layout.const @MSG_CWND_MIN = 4096
  layout.const @MSG_CWND_MAX = 4194304
  layout.const @MSG_RTO_INIT_NS = 250000000
  layout.const @MSG_RTO_MIN_NS = 50000000
  layout.const @MSG_RTO_MAX_NS = 4000000000
  layout.const @MSG_BACKOFF_MAX = 6
  layout.const @MSG_DELAY_SLACK_NS = 1000000  // delay target: 2 min_rtt + 1 ms
  layout.const @MSG_PACE_SLACK_NS = 50000     // pacing tolerance
  layout.const @MSG_DUPTHRESH = 3

  // Handshake message for the worker; the message (len bytes) follows.
  layout.struct @msg_hs_node expect_size 40 {
    layout.field @len : i64
    layout.field @port : i64
    layout.field @from : i8 count 16
    layout.field @ep : !llvm.ptr        // the endpoint (its handshake task)
  }

  // Handshake messages the worker runs as concurrent tasks per round.
  layout.const @MSG_HS_FANOUT = 16

  layout.struct @msg_ep expect_size 728 {
    layout.field @lock : i64
    layout.field @sock : !llvm.ptr
    layout.field @priv : i8 count 32          // static private key
    layout.field @pub : i8 count 32           // static public key
    layout.field @npeers : i64
    layout.field @closing : i64
    layout.field @worker : !llvm.ptr          // handshake worker task
    layout.field @hsq : !llvm.ptr             // handshake mailbox (@mpsc)
    layout.field @hs_wait : i64 count 4       // worker wait object
    layout.field @inbox : !llvm.ptr           // completed @msg_in (@mpsc)
    layout.field @inbox_wait : i64 count 4
    layout.field @stats : !llvm.ptr     // per-CPU counters (core/pcpuctr.mlir), MSG_STATS of them
    layout.field @port : i64
    layout.field @inc : i64                   // incarnation (random, nonzero)
    layout.field @rx_mem : i64                // reassembly bytes in use (atomic)
    layout.field @peers : !llvm.ptr count @MSG_PEERS
  }

  layout.struct @msg_peer expect_size 512 {
    layout.field @lock : i64
    layout.field @id : i64
    layout.field @pub : i8 count 32
    layout.field @addr : i8 count 16          // endpoint address
    layout.field @port : i64                  // endpoint port, 0 unknown
    layout.field @cur : i64                   // role slots, -1 none
    layout.field @prev : i64
    layout.field @presp : i64
    layout.field @pinit : i64
    layout.field @sess : !llvm.ptr count @MSG_SLOTS
    layout.field @hs : !llvm.ptr              // pending initiator handshake
    layout.field @hs_index : i64
    layout.field @hs_owner : i64              // handshake owner present
    layout.field @hs_wait : i64 count 4
    layout.field @last_ts : i8 count 12       // newest init TAI64N
    layout.field @pad0 : i8 count 4
    layout.field @done_index : i64            // last completed initiator handshake
    // Sender (tx_lock): outbound @msg_out in ID order, shared-path state.
    layout.field @tx_lock : i64
    layout.field @tx_list : @ilist_node
    layout.field @next_seq : i64              // next message ID
    layout.field @cwnd : i64                  // bytes
    layout.field @ssthresh : i64
    layout.field @inflight : i64              // bytes sent, not acked or lost
    layout.field @srtt : i64                  // ns, 0 before the first sample
    layout.field @rttvar : i64
    layout.field @min_rtt : i64
    layout.field @rto : i64
    layout.field @next_send : i64             // pacing: earliest next departure
    layout.field @recover_until : i64         // one reduction per round trip
    // Receiver (rx_lock): @msg_in in reassembly, duplicate window, credit.
    layout.field @rx_lock : i64
    layout.field @rx_list : @ilist_node
    layout.field @rx_count : i64
    layout.field @rx_inc : i64                // sender incarnation, 0 none
    layout.field @rx_base : i64               // sender's lowest incomplete ID
    layout.field @rx_credit : i64             // SIRD per-sender credit
    layout.field @rx_mark : i64               // SRPT pass stamp
    layout.field @rx_done : i64 count 16      // completed IDs, bit id mod 1024
  }

  layout.struct @msg_sess expect_size 336 {
    layout.field @local : i64
    layout.field @remote : i64
    layout.field @send_aead : !llvm.ptr       // ChaCha20-Poly1305 contexts (algo.aead_init)
    layout.field @recv_aead : !llvm.ptr
    layout.field @send_ctr : i64
    layout.field @created : i64               // monotonic ns
    layout.field @replay_lock : i64
    layout.field @replay_max : i64            // highest counter + 1
    layout.field @replay_bitmap : i64 count 32
    layout.field @initiator : i64
    layout.field @pad0 : i64
  }

  // Per-fragment sender state: sent = monotonic ns of the last
  // transmission (in flight), 0 not in flight (never sent or declared
  // lost), -1 acknowledged; ntx = transmissions so far.
  layout.struct @msg_frag expect_size 16 {
    layout.field @sent : i64
    layout.field @ntx : i64
  }

  // Outbound message (msg_send's task; on the peer's tx_list).  The
  // payload stays in the caller's buffer until it is acknowledged.
  layout.struct @msg_out expect_size 176 {
    layout.field @node : @ilist_node
    layout.field @seq : i64
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @fsz : i64                   // fragment payload bytes
    layout.field @nfrag : i64
    layout.field @grant : i64                 // bytes the receiver allows
    layout.field @next : i64                  // first never-sent fragment
    layout.field @una : i64                   // first unacknowledged fragment
    layout.field @nacked : i64
    layout.field @nlost : i64                 // fragments queued for retransmission
    layout.field @inflight : i64              // bytes of this message in peer inflight
    layout.field @rack_ts : i64               // newest send time of an acked fragment
    layout.field @backoff : i64               // RTO doublings
    layout.field @last_act : i64              // RTO reference time
    layout.field @done : i64
    layout.field @frags : !llvm.ptr           // @msg_frag per fragment
    layout.field @wait : i64 count 4
  }

  // Inbound message (reassembly, then the inbox, then the application's
  // view until msg_release); the payload (len bytes) follows.
  layout.struct @msg_in expect_size 96 {
    layout.field @node : @ilist_node
    layout.field @ep : !llvm.ptr
    layout.field @peer : !llvm.ptr
    layout.field @seq : i64
    layout.field @len : i64
    layout.field @grant : i64                 // bytes granted to the sender
    layout.field @rcvd : i64                  // bytes received
    layout.field @ranges : !llvm.ptr          // rangetree (RT_FAIL), null once complete
    layout.field @size : i64                  // bytes charged to @msg_ep::@rx_mem
    layout.field @mark : i64                  // SRPT pass stamp
    layout.field @pad0 : i64
  }

  // A handshake: Noise state, then the outgoing message: a response (57 B)
  // in @pkt or an init (113 B) running over @ts, which only the responder
  // uses (decrypted init timestamp).
  layout.struct @msg_hs expect_size 456 {
    layout.field @state : @noise_hs
    layout.field @pkt : i8 count 80
    layout.field @ts : i8 count 48
  }

  // noise_split output: the send and receive CipherStates.
  layout.struct @msg_split expect_size 112 {
    layout.field @send : @noise_cs
    layout.field @recv : @noise_cs
  }

  //===-- wire ----------------------------------------------------------===//

  // Every datagram starts with type (1 init, 2 response, 3 transport) and
  // a session index; handshake bodies follow at byte 5.
  layout.struct @msg_hs_hdr expect_size 5 {
    layout.field @type : i8
    layout.field @index : i8 count 4
  }

  // Transport packet: header, frame (authenticated as associated data),
  // encrypted payload, 16-byte tag.
  layout.struct @msg_wire_hdr expect_size 13 {
    layout.field @hs : @msg_hs_hdr            // type 3, receiver index
    layout.field @ctr : i8 count 8            // AEAD nonce counter
  }

  // DATA frame (kind 1): fragment [off, off + payload) of message seq
  // (len bytes) from the sender incarnation inc; low = the sender's lowest
  // incomplete message ID.  flags bit 0: sender holds unusable credit.
  layout.struct @msg_data_frame expect_size 30 {
    layout.field @kind : i8
    layout.field @flags : i8
    layout.field @inc : i8 count 4
    layout.field @seq : i8 count 8
    layout.field @low : i8 count 8
    layout.field @len : i8 count 4
    layout.field @off : i8 count 4
  }

  // ACK frame (kind 2) for message seq of incarnation inc: the grant
  // (bytes the sender may send) and n received byte ranges.
  layout.struct @msg_ack_frame expect_size 18 {
    layout.field @kind : i8
    layout.field @n : i8
    layout.field @inc : i8 count 4
    layout.field @seq : i8 count 8
    layout.field @grant : i8 count 4
  }

  // An ACK frame built under rx_lock and sent after it is dropped.
  layout.struct @msg_ack_buf expect_size 160 {
    layout.field @len : i64
    layout.field @frame : i8 count 152       // @msg_ack_frame + MSG_SACK_MAX @msg_sack
  }

  layout.struct @msg_sack expect_size 8 {
    layout.field @lo : i8 count 4
    layout.field @hi : i8 count 4
  }
}
