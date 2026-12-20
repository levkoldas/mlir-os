// Test harness records of guest/test/net/tls/conn_test.mlir (pipes and
// the echo server's plumbing) and guest/test/net/tls/handshake_test.mlir
// (one handshake endpoint per side, side pairs).
module {
  // In-memory single-producer pipe (conn_test), indices on own lines.
  layout.struct @tls_test_pipe expect_size 65728 {
    layout.field @written : i64         // producer, release
    layout.field @pad0 : i8 count 56
    layout.field @read : i64            // consumer, release
    layout.field @pad1 : i8 count 56
    layout.field @closed : i64          // release
    layout.field @pad2 : i8 count 56
    layout.field @ring : i8 count 65536
  }

  // Transport context {out pipe, in pipe}.
  layout.struct @tls_test_link expect_size 16 {
    layout.field @out : !llvm.ptr
    layout.field @in : !llvm.ptr
  }

  // Server task argument.  mode 1: read nothing after the handshake
  // until the client sets go, recording the most records the connection
  // had opened as one batch (batch_max).
  layout.struct @tls_test_arg expect_size 40 {
    layout.field @cfg : !llvm.ptr
    layout.field @link : !llvm.ptr
    layout.field @mode : i64
    layout.field @go : i64              // release
    layout.field @batch_max : i64
  }

  // Echo server plumbing.
  layout.struct @tls_test_env expect_size 48 {
    layout.field @task : !llvm.ptr
    layout.field @client_link : !llvm.ptr
    layout.field @c2s : !llvm.ptr
    layout.field @s2c : !llvm.ptr
    layout.field @server_link : !llvm.ptr
    layout.field @arg : !llvm.ptr
  }

  // Two-certificate server chain for tls_config_set_cert (both tests).
  layout.struct @tls_test_chain expect_size 32 {
    layout.field @certs : @tls_cert count 2
  }

  layout.struct @tls_test_secret expect_size 48 {
    layout.field @bytes : i8 count 48
  }

  // Handshake endpoint (handshake_test); queues for levels 0/2/3.
  layout.struct @tls_test_side expect_size 456 {
    layout.field @hs : !llvm.ptr
    layout.field @queued : i64 count 3
    layout.field @bufs : !llvm.ptr count 3     // 64 KiB each
    layout.field @rd : @tls_test_secret count 4   // per level
    layout.field @wr : @tls_test_secret count 4
    layout.field @suite : i64
    layout.field @installed : i64       // secrets installed
  }

  // Client side, server side and the server's configuration reference.
  layout.struct @tls_test_pair expect_size 24 {
    layout.field @sides : !llvm.ptr count 2
    layout.field @cfg : !llvm.ptr
  }
}
