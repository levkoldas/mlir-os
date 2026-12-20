// Contexts of the QUIC tests (guest/test/net/quic).
module {
  // guest/test/net/quic/conn_test.mlir server context.
  layout.struct @qt_echo_srv expect_size 376 {
    layout.field @conn : !llvm.ptr
    layout.field @rx_bytes : i64
    layout.field @sha : !llvm.ptr
    layout.field @fin_seen : i64
    layout.field @paused : i64
    layout.field @buf : !llvm.ptr  // 64 KiB
    layout.field @pending : i64  // bytes pending echo
    layout.field @pend_off : i64
    layout.field @closed : i64
    layout.field @close_code : i64
    layout.field @close_app : i64
    layout.field @sid : i64
    layout.field @fin_sent : i64
    layout.field @ku_at_close : i64  // key updates at close
    layout.field @established : i64
    layout.field @early : i64  // the stream's data arrived in 0-RTT packets
    layout.field @stats : i64 count 31  // quic_conn_stat 0..30 at on_closed
  }

  // guest/test/net/quic/conn_test.mlir client context.
  layout.struct @qt_echo_cli expect_size 384 {
    layout.field @conn : !llvm.ptr
    layout.field @sid : i64
    layout.field @accepted : i64
    layout.field @total : i64
    layout.field @sha_sent : !llvm.ptr
    layout.field @sha_rcvd : !llvm.ptr
    layout.field @rx_bytes : i64
    layout.field @fin_rcvd : i64
    layout.field @established : i64
    layout.field @closed : i64
    layout.field @close_code : i64
    layout.field @sbuf : !llvm.ptr
    layout.field @rbuf : !llvm.ptr
    layout.field @close_app : i64
    layout.field @alpn_len : i64
    layout.field @opened : i64
    layout.field @stats : i64 count 31  // quic_conn_stat 0..30 at on_closed
    layout.field @early_at_close : i64  // quic_conn_early at on_closed
  }

  // guest/test/net/quic/zrtt_limits_test.mlir server context.
  layout.struct @qt_zrtt_srv expect_size 296 {
    layout.field @conn : !llvm.ptr
    layout.field @closed : i64
    layout.field @close_code : i64
    layout.field @close_app : i64
    layout.field @buf : !llvm.ptr  // 4 KiB
    layout.field @rcvd : i64 count 8
    layout.field @errors : i64 count 8  // pattern errors
    layout.field @fin : i64 count 8
    layout.field @replied : i64 count 8
  }

  // guest/test/net/quic/zrtt_limits_test.mlir client context.
  layout.struct @qt_zrtt_cli expect_size 384 {
    layout.field @conn : !llvm.ptr
    layout.field @closed : i64
    layout.field @close_code : i64
    layout.field @close_app : i64
    layout.field @buf : !llvm.ptr  // 4 KiB
    layout.field @nstreams : i64
    layout.field @per_stream : i64  // bytes per stream
    layout.field @started : i64
    layout.field @sid : i64 count 8
    layout.field @accepted : i64 count 8
    layout.field @reply : i64 count 8
    layout.field @reply_read : i64 count 8
    layout.field @reply_fin : i64 count 8
  }

  // guest/test/net/quic/qpack_test.mlir field collector.
  layout.struct @qt_collect expect_size 24 {
    layout.field @buf : !llvm.ptr
    layout.field @pos : i64
    layout.field @cap : i64
  }

  // guest/test/net/quic/dgram_test.mlir: connections reported by
  // on_established of an endpoint (server: up to 2; client: 1).
  layout.struct @qt_dgram expect_size 32 {
    layout.field @conns : !llvm.ptr count 2
    layout.field @n : i64
    layout.field @closed : i64
  }

  // guest/test/net/quic/h3_blocked_test.mlir: the HTTP/3 client context.
  layout.struct @qt_h3blk expect_size 192 {
    layout.field @conn : !llvm.ptr  // set by on_established
    layout.field @closed : i64
    layout.field @close_code : i64
    layout.field @rx : !llvm.ptr  // 4 KiB receive buffer
    layout.field @req_sid : i64  // the current request stream, -1 none
    layout.field @resp : !llvm.ptr  // its response bytes (64 KiB)
    layout.field @resp_len : i64
    layout.field @resp_fin : i64
    layout.field @resp_over : i64  // more than 64 KiB arrived
    layout.field @uni_seen : i64  // server unidirectional streams (bit sid / 4) whose type byte was read
    layout.field @ctrl_sid : i64  // the server's control stream, -1 before its type byte
    layout.field @ctrl_len : i64
    layout.field @ctrl : i8 count 64  // its first bytes after the type
    layout.field @settings : i64  // 1 SETTINGS parsed, -1 malformed or not first
    layout.field @qpack_cap : i64
    layout.field @qpack_blocked : i64
    layout.field @status : i64  // :status of the response
  }

  // guest/test/net/quic/shard_test.mlir server context (shared by the
  // server's shards: atomic updates).
  layout.struct @qt_shard_srv expect_size 40 {
    layout.field @ep : !llvm.ptr
    layout.field @seen : i64  // shards that ran a callback (bit mask)
    layout.field @cpu_bad : i64  // callbacks off their shard's CPU
    layout.field @calls : i64
    layout.field @shared_ctx : i64  // connections whose TLS copy uses the endpoint's 0-RTT context
  }

  // guest/test/net/quic/shard_test.mlir client state (shared by every
  // client connection, atomic) and per-connection context.
  layout.struct @qt_shard_cstate expect_size 16 {
    layout.field @done : i64  // echoes complete and correct
    layout.field @bad : i64  // echoes short, corrupt or not sent whole
  }
  layout.struct @qt_shard_cli expect_size 24 {
    layout.field @seed : i64
    layout.field @rx : i64
    layout.field @mism : i64  // mismatching bytes
  }
}
