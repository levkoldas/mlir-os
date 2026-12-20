// TLS presentation-language cursor of guest/net/tls/wire.mlir
// (TLS_RD_BYTES = 32), used as both reader {base, pos, end, err} and
// writer {base, pos, cap, err}; net/tls/hs_*.mlir allocates them.
module {
  layout.struct @tls_rd expect_size 32 {
    layout.field @base : !llvm.ptr
    layout.field @pos : i64
    layout.field @end : i64             // writer: capacity
    layout.field @err : i64             // sticky: 1 after any overrun
  }
}
