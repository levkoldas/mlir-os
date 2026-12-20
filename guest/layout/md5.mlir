// MD5 streaming context (guest/lib/hash/md5.mlir, RFC 1321).
module {
  // h: chaining state A, B, C, D; total: message bytes so far; have: bytes
  // buffered in block (0..63).
  layout.struct @md5_ctx expect_size 96 {
    layout.field @h : i32 count 4
    layout.field @total : i64
    layout.field @have : i64
    layout.field @block : i8 count 64
  }
}
