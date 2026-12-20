// HTTP/3 client records (net/quic/h3client.mlir).
module {
  // HTTP/3 client stream record (net/quic/h3client.mlir).
  layout.struct @h3c_stream expect_size 80 {
    layout.field @id : i64  // -1 free
    layout.field @kind : i64
    layout.field @hdr_len : i64
    layout.field @hdr : i8 count 16
    layout.field @ftype : i64
    layout.field @fleft : i64
    layout.field @buf : !llvm.ptr
    layout.field @buf_len : i64
    layout.field @first_seen : i64
  }

  // HTTP/3 client connection with its current request (net/quic/h3client.mlir).
  layout.struct @h3c expect_size 1128 {
    layout.field @conn : !llvm.ptr
    layout.field @result : i64  // 0 running, 1 done, < 0 error
    layout.field @status : i64
    layout.field @body : !llvm.ptr
    layout.field @cap : i64
    layout.field @body_len : i64
    layout.field @dec : !llvm.ptr
    layout.field @enc : !llvm.ptr
    layout.field @ctrl_sid : i64
    layout.field @enc_sid : i64
    layout.field @dec_sid : i64
    layout.field @req_sid : i64  // -1 before SETTINGS
    layout.field @authority : !llvm.ptr
    layout.field @auth_len : i64
    layout.field @path : !llvm.ptr
    layout.field @path_len : i64
    layout.field @phase : i64  // 0 awaiting final HEADERS, 1 body, 2 blocked
    layout.field @err : i64
    layout.field @recs : @h3c_stream count 9  // 0-7 server unidirectional streams, 8 the request stream
    layout.field @rxbuf : !llvm.ptr
    layout.field @crit_seen : i64
    layout.field @cur_status : i64
    layout.field @held : !llvm.ptr
    layout.field @held_len : i64
    layout.field @held_fin : i64
    layout.field @settings_rcvd : i64
    layout.field @method : !llvm.ptr
    layout.field @method_len : i64
    layout.field @content : !llvm.ptr
    layout.field @content_len : i64
    layout.field @content_queued : i64
    layout.field @zrtt_sent : i64
    layout.field @retried : i64
    layout.field @ep : !llvm.ptr  // the connection's own client endpoint
    layout.field @cfg : !llvm.ptr  // TLS configuration we built (freed with the connection) | null
    layout.field @app : !llvm.ptr  // @quic_app of the endpoint
    layout.field @key : !llvm.ptr  // pool key: copy of the URL's authority
    layout.field @key_len : i64
    layout.field @addr : i8 count 16  // resolved server address
    layout.field @port : i64
    layout.field @closed : i64  // on_closed seen
    layout.field @draining : i64  // the server's GOAWAY arrived
    layout.field @goaway_id : i64  // its stream id
    layout.field @peer_dgram : i64  // the server sent SETTINGS_H3_DATAGRAM = 1
    layout.field @dgram_mode : i64  // the request is open (h3_request_open): datagrams are kept for it
    layout.field @keep_open : i64  // no FIN on the request stream yet
    layout.field @last_used : i64  // monotonic ns of the last request (LRU)
    layout.field @reused : i64  // the current request runs on a pooled connection
    layout.field @got_response : i64  // response bytes arrived for the current request
    layout.field @req : !llvm.ptr  // @h3_req of an open request
    layout.field @timeout : i64  // its timeout
  }

  // h3_request parameters and results (H3_REQ_BYTES).
  layout.struct @h3_req expect_size 160 {
    layout.field @tls : !llvm.ptr
    layout.field @flags : i64
    layout.field @timeout : i64
    layout.field @session : !llvm.ptr
    layout.field @session_out : !llvm.ptr
    layout.field @session_stored : i64
    layout.field @body_len : i64
    layout.field @qp_inserts_rcvd : i64
    layout.field @qp_refs_dec : i64
    layout.field @qp_inserts_sent : i64
    layout.field @qp_refs_enc : i64
    layout.field @qp_acks : i64
    layout.field @err : i64
    layout.field @zrtt : i64
    layout.field @method : !llvm.ptr
    layout.field @method_len : i64
    layout.field @content : !llvm.ptr
    layout.field @content_len : i64
    layout.field @retried : i64
    layout.field @reused : i64  // served on a pooled connection
  }
}
