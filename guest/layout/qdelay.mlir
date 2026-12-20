// CoDel state (guest/core/qdelay.mlir; RFC 8289 section 5.2).
module {
  layout.struct @codel expect_size 64 {
    layout.field @target_ns : i64
    layout.field @interval_ns : i64
    layout.field @first_above_time : i64
    layout.field @drop_next : i64       // 0 = no time set
    layout.field @count : i64
    layout.field @lastcount : i64
    layout.field @dropping : i64        // 0/1
    layout.field @phase : i64
  }
}
