// QUIC packet, key, token, range-set and loss-recovery records
// (net/quic/packet.mlir, token.mlir, recovery.mlir, send.mlir).
module {
  // QUIC packet protection keys (QUIC_KEYS_BYTES, net/quic/packet.mlir).
  layout.struct @quic_keys expect_size 336 {
    layout.field @suite : i64  // TLS 1.3 suite, 0 none
    layout.field @hl : i64  // hash length
    layout.field @iv : i8 count 12
    layout.field @aead : !llvm.ptr  // algo.aead_init context, null none
    layout.field @hp : i8 count 248  // AES key object or ChaCha20 key
    layout.field @secret : i8 count 48  // traffic secret (key update)
  }

  // Parsed packet header (QUIC_HDR_BYTES); pointers into the datagram.
  layout.struct @quic_hdr expect_size 88 {
    layout.field @long : i64
    layout.field @type : i64  // long: 0 Initial, 1 0-RTT, 2 Handshake, 3 Retry; short: 4
    layout.field @version : i64
    layout.field @dcid : !llvm.ptr
    layout.field @dcid_len : i64
    layout.field @scid : !llvm.ptr
    layout.field @scid_len : i64
    layout.field @token : !llvm.ptr
    layout.field @token_len : i64
    layout.field @pn_off : i64
    layout.field @pkt_len : i64
  }

  // Endpoint token and reset secret (QUIC_SECRET_BYTES, net/quic/token.mlir).
  layout.struct @quic_secret expect_size 40 {
    layout.field @token_aead : !llvm.ptr  // ChaCha20-Poly1305 context of the token key
    layout.field @reset_key : i8 count 32
  }

  // Opened address-validation token (QUIC_TOKEN_INFO_BYTES).
  layout.struct @quic_token_info expect_size 80 {
    layout.field @odl : i64
    layout.field @odcid : i8 count 20
    layout.field @rl : i64
    layout.field @rscid : i8 count 20
    layout.field @issued : i64
    layout.field @kind : i64  // -1 undecryptable
  }

  // ACK range handed to qr_on_ack, largest first.
  layout.struct @quic_ack_range expect_size 16 {
    layout.field @smallest : i64
    layout.field @largest : i64
  }

  // ACK_ECN counts.
  layout.struct @quic_ecn_cnt expect_size 24 {
    layout.field @ect0 : i64
    layout.field @ect1 : i64
    layout.field @ce : i64
  }

  // Frame recorded for retransmission (kinds in net/quic/conn.mlir).
  layout.struct @quic_frame_rec expect_size 32 {
    layout.field @kind : i64
    layout.field @a : i64
    layout.field @b : i64
    layout.field @c : i64
  }

  // Sent packet record (RFC 9002 §A.1, net/quic/recovery.mlir).
  layout.struct @quic_sent expect_size 352 {
    layout.field @pn : i64
    layout.field @time : i64
    layout.field @size : i64
    layout.field @eliciting : i64
    layout.field @in_flight : i64
    layout.field @nframes : i64
    layout.field @used : i64
    layout.field @flags : i64  // bits 0-1 ECN codepoint, bit 2 0-RTT, bit 3 sent application-limited
    layout.field @frames : @quic_frame_rec count 8
    layout.field @snap : @cc_snap  // delivery-rate snapshot (net/cc.mlir)
  }

  // A packet planned into a datagram (qc_build_datagram).
  layout.struct @quic_plan expect_size 64 {
    layout.field @space : i64
    layout.field @pos : i64
    layout.field @pnlen : i64
    layout.field @pn : i64
    layout.field @plen : i64
    layout.field @eliciting : i64
    layout.field @hl : i64
    layout.field @zrtt : i64
  }

  // Packets built but not yet sealed (net/quic/packet.mlir
  // quic_sealq_*): each packet's keys, start, header length and packet
  // number length, and its AEAD job (nonce, AAD = header, payload in
  // place).  One 1-RTT packet per datagram of a flush (64 datagrams).
  layout.const @QUIC_SEALQ_MAX = 64
  layout.struct @quic_sealq expect_size 6152 {
    layout.field @n : i64
    layout.field @keys : !llvm.ptr count @QUIC_SEALQ_MAX
    layout.field @pkt : !llvm.ptr count @QUIC_SEALQ_MAX
    layout.field @hl : i64 count @QUIC_SEALQ_MAX
    layout.field @pnlen : i64 count @QUIC_SEALQ_MAX
    layout.field @jobs : @aead_job count @QUIC_SEALQ_MAX
  }

  // A received packet between the phases of net/quic/recv.mlir
  // qc_recv_batch: the read keys chosen, the decoded packet number, the
  // header length and its AEAD job.
  layout.struct @quic_rxp expect_size 88 {
    layout.field @keys : !llvm.ptr
    layout.field @pn : i64
    layout.field @hl : i64
    layout.field @job : @aead_job
  }

  // Up to 8 planned packets of one datagram.
  layout.struct @quic_plans expect_size 512 {
    layout.field @plan : @quic_plan count 8
  }

  // ACK ranges parsed from one ACK frame (at most 64).
  layout.struct @quic_ack_ranges expect_size 1024 {
    layout.field @r : @quic_ack_range count 64
  }
}
