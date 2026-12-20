// Scatter-gather lists: arrays of `layout.struct @sg` {addr, len}
// (guest/layout/sg.mlir), the request ABI of vq_submit / vq_call
// (io/virtio.mlir: n_out device-readable elements followed by n_in
// device-writable ones, a buffer pointer stored as its address) and of the
// device-address lists of vq_call_dma and dma_map_sg.  The caller owns the
// array (usually `llvm.alloca N x i8` of N * layout.size @sg bytes).
//
// Spans (!io.sg<N>) build such arrays through the io dialect, and
// ring0-lower-span lowers them entirely inline (stack storage and an
// inline heap growth path), so they need no runtime function here.
//
// API:
//   sg_set(sg, i, base, len)        element i := {base, len}
//
// Complexity: O(1).
module {
  // Element i of the list.
  func.func private @elem(%sg: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @sg
    %o = arith.muli %i, %sz : i64
    %e = llvm.getelementptr %sg[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }

  func.func @sg_set(%sg: !llvm.ptr, %i: i64, %base: !llvm.ptr, %len: i64) {
    %e = func.call @elem(%sg, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %a = llvm.ptrtoint %base : !llvm.ptr to i64
    layout.store %a, %e, @sg::@addr : i64, !llvm.ptr
    layout.store %len, %e, @sg::@len : i64, !llvm.ptr
    return
  }
}
