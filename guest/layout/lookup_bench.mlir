// Records of the lookup benchmarks (test/lib/container/tinymap_test.mlir,
// xarray_test.mlir).
module {
  // A keyed heap record in the shape of a QUIC or HTTP/3 stream or a GPU
  // backing record: the key in its first line, a list link, the rest of a
  // heap object.
  layout.struct @lkb_rec expect_size 256 {
    layout.field @id : i64
    layout.field @next : !llvm.ptr
    layout.field @body : i8 count 240
  }

  // The tiny-map benchmark's connections: per connection n record
  // pointers (recs), a list head, a tiny map and a Swiss table.
  layout.const @TMB_CONNS = 64
  layout.struct @tmb_bed expect_size 32 {
    layout.field @recs : !llvm.ptr
    layout.field @heads : !llvm.ptr
    layout.field @tms : !llvm.ptr
    layout.field @hms : !llvm.ptr
  }
}
