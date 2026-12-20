// Two-level segregated fit pool records (guest/mm/tlsf.mlir).
module {
  // Second-level lists per first-level class (2^TLSF_SL_LOG2).
  layout.const @TLSF_SL_LOG2 = 4
  layout.const @TLSF_SL_COUNT = 16
  // First-level classes: class 0 holds blocks below 256 bytes, class f > 0
  // blocks of [2^(f+7), 2^(f+8)); 15 classes cover blocks below 4 MiB.
  layout.const @TLSF_FL_COUNT = 15
  // An area is one naturally aligned 2 MiB buddy block (order 9).
  layout.const @TLSF_AREA_ORDER = 9
  layout.const @TLSF_AREA_BYTES = 2097152
  // Requests the shared variable-size pool (alloc_var) serves.
  layout.const @VAR_MAX = 262144
  // Lifetime groups (guest/mm/group.mlir): one TLSF pool each.
  layout.const @GRP_ASSET = 0            // immutable, long-lived assets
  layout.const @GRP_CHUNK = 1            // large compressed chunks
  layout.const @GRP_PINNED = 2           // pinned device / GPU resources
  layout.const @GRP_COUNT = 3
  layout.const @GRP_MAX = 1048576        // larger: whole page blocks
  // Block flags in the low bits of @tlsf_block::@size.
  layout.const @TLSF_FREE = 1
  layout.const @TLSF_PREV_FREE = 2

  // Block header; the payload follows.  next_free/prev_free exist only in
  // free blocks (they are the payload's first 16 bytes); prev_phys is
  // valid only while the previous physical block is free.
  layout.struct @tlsf_block expect_size 32 {
    layout.field @prev_phys : !llvm.ptr
    layout.field @size : i64            // whole block, flags in bits 0-1
    layout.field @next_free : !llvm.ptr
    layout.field @prev_free : !llvm.ptr
  }
  layout.const @TLSF_HDR = 16           // header bytes before the payload

  // Area header at the start of each area; blocks follow, then a
  // zero-sized sentinel header that is never free.
  layout.struct @tlsf_area expect_size 64 {
    layout.field @next : !llvm.ptr
    layout.field @prev : !llvm.ptr
    layout.field @pool : !llvm.ptr
    layout.field @pad : i64 count 5
  }

  // Pool control.
  layout.struct @tlsf_pool align 64 expect_size 2176 {
    layout.field @lock : i64
    layout.field @owner : i64          // node + 1 of a per-node pool, 0 shared
    layout.field @deferred : !llvm.ptr  // MPSC list of blocks freed remotely
    layout.field @fl_map : i64
    layout.field @sl_map : i64 count 15
    layout.field @areas : !llvm.ptr     // area list
    layout.field @nareas : i64
    layout.field @used_blocks : i64
    layout.field @used_bytes : i64      // payload bytes of used blocks
    layout.field @free_blocks : i64
    layout.field @free_bytes : i64      // bytes of free blocks
    layout.field @heads : !llvm.ptr count 240
  }
}
