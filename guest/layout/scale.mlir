// Streaming area scaler state (guest/media/scale.mlir): one heap record per
// scale_area_new, followed in the same allocation by the horizontal sums of
// the last source row and the partial sums of the one destination row that
// spans into the next source row (dw x 4 i64 each, channels B, G, R, A).
module {
  layout.struct @scale_st {
    layout.field @dst : !llvm.ptr
    layout.field @dstride : i64          // bytes per destination row
    layout.field @sw : i64
    layout.field @sh : i64
    layout.field @dw : i64
    layout.field @dh : i64
    // Destination rows [y0, y1) and the source rows [first, end) they
    // need; `next` is the source row the next push delivers.
    layout.field @y0 : i64
    layout.field @y1 : i64
    layout.field @first : i64
    layout.field @end : i64
    layout.field @next : i64
    layout.field @hsum : !llvm.ptr
    layout.field @acc : !llvm.ptr
  }
}
