// Radix-tree id map (guest/lib/container/xarray.mlir).
module {
  layout.const @XA_SHIFT = 6       // index bits resolved per level
  layout.const @XA_SLOTS = 64      // slots per node (1 << XA_SHIFT)
  layout.const @XA_DEPTH = 11      // most levels: ceil(64 / XA_SHIFT)

  // Interior or leaf node.  Slot j covers the indices whose bits
  // [shift, shift + 6) equal j: a child node, or at shift 0 an entry.
  layout.struct @xa_node expect_size 528 {
    layout.field @shift : i64
    layout.field @count : i64          // non-null slots
    layout.field @slots : !llvm.ptr count @XA_SLOTS
  }

  // The map; zeroed it is empty.  The root covers [0, 64 << shift).
  layout.struct @xarray expect_size 16 {
    layout.field @head : !llvm.ptr     // root node, null when empty
    layout.field @shift : i64          // the root's shift
  }
}
