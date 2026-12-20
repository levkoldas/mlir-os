// HTTP/3 server connection records (net/quic/h3.mlir).
module {
  // Field line handed to qpack_enc_section.
  layout.struct @qpack_field expect_size 32 {
    layout.field @name : !llvm.ptr
    layout.field @nlen : i64
    layout.field @value : !llvm.ptr
    layout.field @vlen : i64
  }

  // Parsed request (h3_request_parse).
  layout.struct @h3_req_info expect_size 32 {
    layout.field @pseudo : i64  // 1 :method, 2 :scheme, 4 :path, 8 :authority, 16 regular field seen
    layout.field @method : i64  // net/http.mlir method code (0 unknown token)
    layout.field @path : !llvm.ptr  // copy of :path up to '?' (alloc), null before it
    layout.field @path_len : i64
  }

  // h3_settings_parse output.
  layout.struct @h3_settings expect_size 24 {
    layout.field @qpack_cap : i64
    layout.field @qpack_blocked : i64
    layout.field @h3_datagram : i64  // SETTINGS_H3_DATAGRAM (RFC 9297 §2.1.1), 0 when absent
  }

  // Our control and QPACK stream ids (h3_open_uni_streams).
  layout.struct @h3_uni_sids expect_size 24 {
    layout.field @ctrl : i64
    layout.field @enc : i64
    layout.field @dec : i64
  }

  // HTTP/3 server connection (net/quic/h3.mlir).
  layout.struct @h3_conn expect_size 4408 {
    layout.field @conn : !llvm.ptr  // QUIC connection
    layout.field @streams : @tinymap  // stream id -> h3_stream
    layout.field @closing : i64
    layout.field @crit_seen : i64  // 1 control, 2 QPACK encoder, 4 QPACK decoder
    layout.field @next_req : i64  // client bidirectional stream id after the highest accepted one
    layout.field @draining : i64  // our GOAWAY was sent (RFC 9114 §5.2)
    layout.field @goaway_id : i64  // the stream id it carried
    layout.field @peer_goaway : i64  // the client's last GOAWAY push id + 1, 0 none
    layout.field @rxbuf : i8 count 4096
    layout.field @dec : !llvm.ptr
    layout.field @enc : !llvm.ptr
    layout.field @ctrl_sid : i64
    layout.field @enc_sid : i64
    layout.field @dec_sid : i64
    layout.field @qpack_seen : i64 count 6  // QPACK counters already added to h3_stat
  }

  // Response field lines built by h3_response_head.
  layout.struct @qpack_fields expect_size 128 {
    layout.field @f : @qpack_field count 4
  }

  // h3_frame_parse results.
  layout.struct @h3_frame_out expect_size 16 {
    layout.field @type : i64
    layout.field @len : i64
  }
}
