// HTTP/3 server stream state (net/quic/h3.mlir).
module {
  // HTTP/3 server stream (net/quic/h3.mlir).
  layout.struct @h3_stream expect_size 648 {
    layout.field @id : i64
    layout.field @kind : i64  // 0 request, 1 uni type unread, 2 control, 3 QPACK encoder, 4 ignored, 5 QPACK decoder
    layout.field @phase : i64  // 0 awaiting HEADERS, 1 responding, 2 finished, 3 blocked (not read), 4 collecting request content
    layout.field @ftype : i64
    layout.field @fleft : i64
    layout.field @hdr_len : i64
    layout.field @hdr : i8 count 16
    layout.field @buf : !llvm.ptr  // HEADERS / SETTINGS
    layout.field @buf_len : i64
    layout.field @rx_ended : i64
    layout.field @settings_seen : i64
    layout.field @held : !llvm.ptr  // blocked: the rest of the chunk read with the HEADERS frame (alloc) | null
    layout.field @held_len : i64
    layout.field @held_fin : i64  // blocked: the FIN was consumed
    layout.field @info : @h3_req_info
    layout.field @req : @http_req  // its body: the content buffer (HTTP_BODY_MAX), owned
    layout.field @resp : @http_resp
    layout.field @content_over : i64  // content beyond HTTP_BODY_MAX arrived
    layout.field @body_len : i64  // response body bytes to send (0 for HEAD)
    layout.field @body_sent : i64
    layout.field @head_len : i64
    layout.field @head_sent : i64
    layout.field @head : i8 count 288
  }
}
