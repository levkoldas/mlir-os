// TLS connection over a byte stream of guest/net/tls/conn.mlir
// (TLS_CONN_BYTES = 536).
module {
  layout.struct @tls_conn expect_size 536 {
    layout.field @hs : !llvm.ptr
    layout.field @cfg : !llvm.ptr
    layout.field @tctx : !llvm.ptr
    layout.field @send_fn : !llvm.ptr
    layout.field @recv_fn : !llvm.ptr
    layout.field @rd : @tls_aead
    layout.field @wr : @tls_aead
    layout.field @rd_level : i64
    layout.field @wr_level : i64
    layout.field @inbuf : !llvm.ptr     // record input buffer (@in_cap bytes)
    layout.field @in_start : i64
    layout.field @in_end : i64
    layout.field @outbuf : !llvm.ptr    // record output buffer (@out_cap bytes)
    layout.field @out_len : i64
    layout.field @pt_off : i64          // plaintext of the last record:
    layout.field @pt_left : i64         // unread bytes at inbuf + pt_off
    layout.field @peer_closed : i64
    layout.field @we_closed : i64
    layout.field @error : i64
    layout.field @tfailed : i64         // transport failed
    layout.field @started : i64         // tls_hs_start done
    layout.field @out_cap : i64         // 20 KiB, 128.2 KiB once a write batched records
    layout.field @in_cap : i64          // 34 KiB, 130 KiB once a bulk record arrived
    // Records opened as one batch, delivered in order: entries
    // [rq_head, rq_n), each the plaintext offset in inbuf, its length or
    // error, content type and the record's own offset (to open it again
    // when the read key changed since the batch, rq_epoch vs rd_epoch).
    layout.field @rq_head : i64
    layout.field @rq_n : i64
    layout.field @rq_epoch : i64
    layout.field @rd_epoch : i64        // read keys installed so far
    layout.field @rq_off : i64 count @TLS_BATCH_RECORDS
    layout.field @rq_len : i64 count @TLS_BATCH_RECORDS
    layout.field @rq_type : i64 count @TLS_BATCH_RECORDS
    layout.field @rq_rec : i64 count @TLS_BATCH_RECORDS
  }
}
