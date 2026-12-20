// Adaptive Radix Tree records (guest/lib/container/art.mlir).
module {
  // Inner node kinds (@art_hdr::@kind).
  layout.const @ART_N4 = 0
  layout.const @ART_N16 = 1
  layout.const @ART_N48 = 2
  layout.const @ART_N256 = 3
  // Prefix bytes stored in a node (the rest is read from a leaf).
  layout.const @ART_PREFIX = 8
  // Iteration frames: one per inner node on a path (keys <= 255 bytes).
  layout.const @ART_FRAMES = 258

  // Tree handle.
  layout.struct @art expect_size 16 {
    layout.field @root : !llvm.ptr        // inner node, tagged leaf or null
    layout.field @n : i64                 // keys
  }
  // Common header of every inner node.
  layout.struct @art_hdr expect_size 24 {
    layout.field @kind : i8               // @ART_N*
    layout.field @pad : i8
    layout.field @count : i16             // children (the terminal leaf not counted)
    layout.field @plen : i32              // compressed path length (may exceed @ART_PREFIX)
    layout.field @prefix : i8 count 8     // its first @ART_PREFIX bytes
    layout.field @term : !llvm.ptr        // tagged leaf whose key ends at this node, or null
  }
  layout.struct @art_n4 expect_size 64 {
    layout.field @hdr : @art_hdr
    layout.field @keys : i8 count 8       // sorted; 4 used
    layout.field @child : !llvm.ptr count 4
  }
  layout.struct @art_n16 expect_size 168 {
    layout.field @hdr : @art_hdr
    layout.field @keys : i8 count 16      // sorted
    layout.field @child : !llvm.ptr count 16
  }
  layout.struct @art_n48 expect_size 664 {
    layout.field @hdr : @art_hdr
    layout.field @index : i8 count 256    // key byte -> child slot + 1, 0 none
    layout.field @child : !llvm.ptr count 48
  }
  layout.struct @art_n256 expect_size 2072 {
    layout.field @hdr : @art_hdr
    layout.field @child : !llvm.ptr count 256
  }
  // Leaf (allocated with its key bytes after the record; referenced through
  // a pointer with bit 0 set).
  layout.struct @art_leaf expect_size 16 {
    layout.field @val : i64
    layout.field @len : i64
  }
  // Explicit-stack frame of iteration and destruction.
  layout.struct @art_frame expect_size 40 {
    layout.field @node : !llvm.ptr
    layout.field @depth : i64             // key bytes consumed below this node's prefix
    layout.field @pos : i64               // next key byte to visit, 256 done
    layout.field @tb : i64                // byte of the lower bound still being followed, -1 none
    layout.field @term : i64              // terminal leaf still to visit
  }
}
