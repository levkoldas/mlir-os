// System clipboard (guest/desktop/clipboard.mlir): the one text selection,
// an immutable reference-counted buffer swapped under a spin lock.
module {
  layout.const @CLIP_MAX = 1048576      // largest selection (bytes)

  // A selection's bytes follow the header; @refs counts the clipboard's
  // own reference and each reader copying it.
  layout.struct @clip_buf expect_size 16 {
    layout.field @refs : i64
    layout.field @len : i64
  }

  layout.struct @clipboard expect_size 16 {
    layout.field @lock : i64
    layout.field @buf : !llvm.ptr       // @clip_buf, null: empty
  }
}
