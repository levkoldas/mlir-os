// B+tree module-private records (guest/store/bptree.mlir).
module {
  // Scan context of bpt_vfirst_ge.
  layout.struct @bpt_fge_ctx expect_size 32 {
    layout.field @kout : !llvm.ptr      // key output (@BPT_KEY_MAX bytes) or null
    layout.field @klout : !llvm.ptr     // key length output (i64) or null
    layout.field @vout : !llvm.ptr      // vsize-byte value output or null
    layout.field @vsize : i64
  }

  // Scan context of the word API: the caller's callback and context and
  // the decoded key words handed to it.
  layout.struct @bpt_wscan_ctx expect_size 40 {
    layout.field @cb : !llvm.ptr        // cb(cx, keywords, valptr) -> i64
    layout.field @cx : !llvm.ptr
    layout.field @k : i64 count 3       // native-endian key words
  }

  // A bulk-load input item (store/bptree.mlir bpt_bulk_*): the 24-byte
  // big-endian key and the payload (leaf: the vsize-byte value; internal:
  // the child handle).
  layout.struct @bpt_item expect_size 16 {
    layout.field @key : !llvm.ptr
    layout.field @pay : !llvm.ptr
  }

  // A prepared bulk load (bpt_bulk_prep): the leaves of the records,
  // built without the tree, waiting to be linked by bpt_bulk_put.
  layout.struct @bpt_bulk expect_size 40 {
    layout.field @n : i64               // records
    layout.field @nodes : i64           // leaves
    layout.field @hs : !llvm.ptr        // leaf handles (not yet counted in the tree)
    layout.field @keys : !llvm.ptr      // n encoded keys, 24 bytes each
    layout.field @starts : !llvm.ptr    // nodes + 1 first record indices
  }
}
