// WebSocket frame header record owned by net/ws.mlir: filled by
// ws_frame_parse, read by net/httpd.mlir's echo loop.
module {
  layout.struct @ws_frame expect_size 48 {
    layout.field @fin : i64
    layout.field @rsv : i64
    layout.field @opcode : i64
    layout.field @masked : i64
    layout.field @key : i64       // 4 key bytes in memory order, low 32 bits
    layout.field @len : i64       // payload length
  }
}
