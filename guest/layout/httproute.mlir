// HTTP request routing records (net/httproute.mlir), shared by the
// HTTP/1.1 server (net/httpd.mlir) and the HTTP/3 server
// (net/quic/h3.mlir).
module {
  layout.const @HTTP_ROUTES_MAX = 16
  // Request content a transport collects for a handler; larger is 413.
  layout.const @HTTP_BODY_MAX = 65536
  // Route path matching.
  layout.const @HTTP_MATCH_EXACT = 0
  layout.const @HTTP_MATCH_PREFIX = 1
  // Response content types (h3_response_head uses the same codes).
  layout.const @HTTP_CT_HTML = 0
  layout.const @HTTP_CT_OCTET = 1
  layout.const @HTTP_CT_TEXT = 2
  // Request protocol (LOCAL: an in-process caller, http_call).
  layout.const @HTTP_PROTO_LOCAL = 0
  layout.const @HTTP_PROTO_1 = 1
  layout.const @HTTP_PROTO_3 = 3

  // One route: the methods it serves (bit 1 << net/http.mlir method code),
  // its path and the handler (req, resp) -> 0 | -errno.
  layout.struct @http_route expect_size 40 {
    layout.field @methods : i64
    layout.field @match : i64           // HTTP_MATCH_*
    layout.field @path : !llvm.ptr      // not copied: static storage
    layout.field @path_len : i64
    layout.field @handler : !llvm.ptr
  }

  // The route table (one global instance).
  layout.struct @http_route_table expect_size 664 {
    layout.field @lock : i64
    layout.field @count : i64           // release-published after the entry
    layout.field @init : i64            // 0 none, 1 registering, 2 production routes registered
    layout.field @routes : @http_route count @HTTP_ROUTES_MAX
  }

  // A request as the transport hands it to a handler.
  layout.struct @http_req expect_size 64 {
    layout.field @proto : i64           // HTTP_PROTO_*
    layout.field @method : i64          // net/http.mlir method code
    layout.field @path : !llvm.ptr      // request target up to '?'
    layout.field @path_len : i64
    layout.field @body : !llvm.ptr      // request content (null when none)
    layout.field @body_len : i64
    layout.field @msg : !llvm.ptr       // HTTP/1.1 head (@http_msg), null otherwise
    layout.field @head : !llvm.ptr      // buffer the @http_msg offsets refer to
  }

  // The response a handler fills.  The body is `length` bytes produced by
  // http_resp_body: copied from `body`, or written by gen(resp, off, out, n).
  layout.struct @http_resp expect_size 104 {
    layout.field @status : i64
    layout.field @ctype : i64           // HTTP_CT_*
    layout.field @length : i64
    layout.field @body : !llvm.ptr
    layout.field @owned : i64           // body freed by http_resp_release
    layout.field @gen : !llvm.ptr       // body writer, or null
    layout.field @allow : i64           // 405: method mask for Allow
    layout.field @upgrade : i64         // 1: switch to WebSocket (HTTP/1.1, status 101)
    layout.field @hdrs : !llvm.ptr      // extra HTTP/1.1 field lines (NUL-terminated) or null
    layout.field @ws_accept : i8 count 28  // Sec-WebSocket-Accept when upgrade = 1
    layout.field @pad0 : i8 count 4
  }
}
