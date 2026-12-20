// Memory-pressure shrinker slot (guest/core/pressure.mlir); free while fn
// is null.
module {
  layout.const @MAX_SHRINKERS = 8
  layout.struct @shrinker expect_size 16 {
    layout.field @fn : !llvm.ptr        // fn(ctx, level) -> pages released
    layout.field @ctx : !llvm.ptr
  }
  // One shrinker call of a reclaim round (pressure_reclaim): the slot read
  // under the registry lock, then the pages it released.
  layout.struct @shrink_job expect_size 32 {
    layout.field @fn : !llvm.ptr
    layout.field @ctx : !llvm.ptr
    layout.field @level : i64
    layout.field @released : i64
  }
}
