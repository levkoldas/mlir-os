// HTTP/HTTPS server records owned by net/httpd.mlir: the state of one
// connection continuation and the listener.
module {
  // Connection state, owned by its continuation (freed when it ends).
  // Private to its module (allocated by layout.size, accessed only by
  // field), so its field order is the one ring0-lower-layout prices
  // cheapest against the access plan (repr "auto", spec 23.4).
  layout.struct @httpd_io repr "auto" {
    layout.field @sock : i64
    layout.field @cfg : !llvm.ptr        // TLS config, null = plain HTTP
    layout.field @tc : !llvm.ptr         // tls_conn (HTTPS) or null
    layout.field @https : i64            // 1 for HTTPS (stat index)
    layout.field @hs_done : i64          // TLS handshake finished
    layout.field @rx : !llvm.ptr         // receive buffer (32 KiB)
    layout.field @rx_len : i64
    layout.field @msg : !llvm.ptr        // @http_msg
    layout.field @tx : !llvm.ptr         // staging buffer (16 KiB)
    layout.field @out : !llvm.ptr        // bytes queued for the socket
    layout.field @out_len : i64
    layout.field @out_off : i64          // bytes of out already sent
    layout.field @out_cap : i64
    layout.field @phase : i64            // 0 head, 1 content, 2 response, 3 WebSocket
    layout.field @closing : i64          // close once out is sent
    layout.field @ka : i64               // keep-alive after this response
    layout.field @head_only : i64
    layout.field @mode : i64             // content: 1 Content-Length, 2 chunked
    layout.field @clen : i64
    layout.field @got : i64              // content bytes seen
    layout.field @path : !llvm.ptr       // path copy while content is read
    layout.field @body : !llvm.ptr       // request content (HTTP_BODY_MAX), on first use
    layout.field @chunk : @http_chunk
    layout.field @req : @http_req        // the request being served
    layout.field @resp : @http_resp      // its response (net/httproute.mlir)
    layout.field @sent : i64             // response body bytes queued
    layout.field @send_len : i64         // response body bytes to send
    layout.field @wsf : @ws_frame        // WebSocket frame header
    layout.field @mb : !llvm.ptr         // WebSocket message buffer
    layout.field @mcap : i64
    layout.field @mlen : i64             // message bytes before the frame
    layout.field @wstate : i64           // fragmentation state
    layout.field @mop : i64              // message opcode
    layout.field @in_frame : i64         // a data frame's payload is being read
    layout.field @fbase : i64
    layout.field @fplen : i64
    layout.field @fgot : i64
    layout.field @fkey : i64
    layout.field @fns : i64              // state after the frame
    layout.field @fop : i64              // message opcode with the frame
    layout.field @idle : i64             // idle timeout per wait (ns)
  }

  layout.struct @httpd_listener expect_size 72 {
    layout.field @sock : i64
    layout.field @cfg : !llvm.ptr        // HTTPS: set once by one acceptor
    layout.field @tls : i64              // 1: HTTPS
    layout.field @live : i64             // acceptors still running
    layout.field @cfg_state : i64        // 0 none, 1 an acceptor builds cfg
    layout.field @cfg_wait : i8 count 32 // signalled once cfg is set
  }

  // One acceptor task of a listener: its accept sub-queue.
  layout.struct @httpd_acceptor expect_size 16 {
    layout.field @listener : !llvm.ptr
    layout.field @queue : i64
  }
}
