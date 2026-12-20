// Resize-and-compress job records (guest/media/resize.mlir).
module {
  layout.const @RESIZE_BUDGET = 67108864 // bytes of tile buffers in flight
  layout.const @RESIZE_LEVEL = 6         // zlib level of the PNG
  // One resize, shared by the caller and its tile tasks.
  layout.struct @rsz_job expect_size 256 {
    layout.field @src : !llvm.ptr       // decoded source, sw x sh words
    layout.field @sw : i64
    layout.field @sh : i64
    layout.field @dst : !llvm.ptr       // dw x dh words
    layout.field @dw : i64
    layout.field @dh : i64
    layout.field @ct : i64              // PNG colour type
    layout.field @tiles : i64
    layout.field @plan : !llvm.ptr      // mm/aarena.mlir: filtered, deflated
    layout.field @cap1 : i64            // bytes of a tile's deflate buffer
    layout.field @out : !llvm.ptr       // the PNG being assembled
    layout.field @pos : i64             // where the next IDAT goes in @out
    layout.field @turn : i64            // the next tile to append
    layout.field @adler : i64           // Adler-32 of the tiles appended
    layout.field @cancelled : i64
    layout.field @err : i64             // first failure
    layout.field @pv : !llvm.ptr        // preview, pw x ph words, or null
    layout.field @pw : i64
    layout.field @ph : i64
    layout.field @shown_ns : i64        // last preview present
    layout.field @previews : i64
    layout.field @done : i64            // tiles finished
    layout.field @tv : !llvm.ptr        // the tiles' @rsz_tile records
    layout.field @pad : i64 count 9
  }
  // A tile task's argument.
  layout.struct @rsz_tile expect_size 64 {
    layout.field @job : !llvm.ptr
    layout.field @index : i64
    layout.field @inst : i64            // its plan instance
    layout.field @task : !llvm.ptr
    layout.field @turn : @wait          // signalled when its turn comes
  }
}
