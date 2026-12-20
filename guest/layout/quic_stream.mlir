// QUIC stream state (net/quic/stream.mlir).
module {
  // QUIC stream (net/quic/stream.mlir, RFC 9000 §2-4).
  layout.struct @quic_stream expect_size 256 {
    layout.field @id : i64
    layout.field @flags : i64  // bit 0 sendable, 1 receivable, 2 CRYPTO, 3 0-RTT data
    layout.field @sring : !llvm.ptr  // send ring
    layout.field @scap : i64
    layout.field @s_base : i64
    layout.field @s_end : i64
    layout.field @s_next : i64
    layout.field @s_max : i64
    layout.field @s_acked : !llvm.ptr  // acknowledged range set
    layout.field @s_retx : !llvm.ptr  // retransmission range set
    layout.field @s_finished : i64
    layout.field @fin_state : i64  // 0 to send, 1 in flight, 2 acknowledged
    layout.field @reset_state : i64  // 0 none, 1 to send, 2 in flight, 3 acknowledged
    layout.field @reset_code : i64
    layout.field @stop_rcvd : i64  // STOP_SENDING received: code + 1, 0 none
    layout.field @want_writable : i64
    layout.field @blocked_at : i64  // s_max at the last STREAM_DATA_BLOCKED (-1 none)
    layout.field @rring : !llvm.ptr
    layout.field @rcap : i64
    layout.field @r_read : i64
    layout.field @r_set : !llvm.ptr
    layout.field @final_size : i64  // -1 unknown
    layout.field @r_max : i64
    layout.field @r_highest : i64
    layout.field @reset_rcvd : i64  // 0 no, 1 to report, 2 reported
    layout.field @reset_rcvd_code : i64
    layout.field @fin_consumed : i64
    layout.field @msd_pending : i64
    layout.field @stop_state : i64  // 0 none, 1 to send, 2 in flight
    layout.field @stop_code : i64
    layout.field @events : i64  // bit 0 readable, bit 1 writable
    layout.field @r_credited : i64  // offset credited to connection flow control (qc_stream_consumed)
  }
}
