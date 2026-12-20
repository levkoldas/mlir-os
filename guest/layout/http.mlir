// HTTP/1.1 parser records owned by net/http.mlir: the incremental message
// (head parser state plus parsed fields), the field-line accumulator used
// while parsing one head, and the chunked transfer-coding decoder state.
// net/httpd.mlir and net/ws.mlir allocate them by size.
module {
  // One parsed field line: offsets into the caller's receive buffer.
  layout.struct @http_field expect_size 32 {
    layout.field @name_off : i64
    layout.field @name_len : i64
    layout.field @val_off : i64        // value without surrounding OWS
    layout.field @val_len : i64
  }

  // http_msg_init / http_msg_parse state.
  layout.struct @http_msg expect_size 2184 {
    layout.field @is_response : i64
    layout.field @scan_pos : i64
    layout.field @line_start : i64     // current line start
    layout.field @sl_start : i64       // start-line offset
    layout.field @sl_lf : i64          // start-line LF offset, -1 before it
    layout.field @nlines : i64         // field lines seen
    layout.field @head_len : i64       // 0 until parsed
    layout.field @error : i64
    layout.field @code : i64           // method code | status code
    layout.field @minor : i64          // version minor (0 or 1)
    layout.field @target_off : i64
    layout.field @target_len : i64
    layout.field @body_mode : i64      // 0 none, 1 Content-Length, 2 chunked, 3 until close
    layout.field @content_len : i64
    layout.field @keep_alive : i64
    layout.field @upgrade : i64        // Connection: upgrade
    layout.field @nfields : i64
    layout.field @fields : @http_field count 64
  }

  // Field-line accumulator (stack, one per parsed head).
  layout.struct @http_acc expect_size 80 {
    layout.field @have_cl : i64
    layout.field @cl : i64
    layout.field @have_te : i64
    layout.field @te_chunked : i64     // TE final coding is chunked
    layout.field @chunked_seen : i64
    layout.field @te_other : i64       // other coding present
    layout.field @close : i64
    layout.field @keep_alive : i64
    layout.field @upgrade : i64
    layout.field @hosts : i64          // Host lines
  }

  // Chunked decoder.
  layout.struct @http_chunk expect_size 32 {
    layout.field @state : i64
    layout.field @left : i64           // chunk bytes left
    layout.field @digits : i64         // size digits
    layout.field @aux : i64            // extension/trailer bytes
  }
}
