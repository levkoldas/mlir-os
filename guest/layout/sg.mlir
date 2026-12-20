// Scatter-gather element (lib/container/sgspan.mlir): the request format of
// vq_submit / vq_call (a buffer pointer read as its address) and of
// vq_call_dma / dma_map_sg's device-address lists.
module {
  layout.struct @sg expect_size 16 {
    layout.field @addr : i64
    layout.field @len : i64
  }
}
