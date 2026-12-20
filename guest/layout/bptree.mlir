// Copy-on-write B+tree records (guest/store/bptree.mlir): tree descriptor,
// callback table, RAM node handle and the on-disk node image header.
module {
  // A full walk (bpt_nodes) reads the children of an internal node ahead,
  // in parallel, once at least this many of them are not resident
  // (store/bptree.mlir bpt_prefetch).
  layout.const @BPT_PREFETCH_MIN = 2
  // Resident node images per tree in the object store (bpt_init cap).
  layout.const @BPT_RESIDENT_MAX = 4096
  // Longest key in bytes (keys are 1..@BPT_KEY_MAX bytes).
  layout.const @BPT_KEY_MAX = 255
  // Most entries of one node: (4096 - 40) / 11, an entry taking at least
  // a 2-byte slot, its suffix length byte and an 8-byte payload.  Sizes
  // the child handle array of a resident internal node.
  layout.const @BPT_FANOUT_MAX = 368
  // Most levels of a tree: a root image of a higher level fails
  // verification, an insert that would need one fails with -ENOSPC.
  layout.const @BPT_HEIGHT_MAX = 24
  // Parallel node work (store/bptree.mlir): bpt_flush finalises (child
  // addresses, crc32c, write) and a bulk load builds the nodes of one
  // level as parallel loop iterations from @bpt_tree::@par_min nodes on
  // (bpt_init: @BPT_PAR_MIN; fewer run in the caller), @BPT_PAR_GRAIN
  // nodes per stealable unit (test_bptree_par_bench measures both sides).
  layout.const @BPT_PAR_MIN = 64
  layout.const @BPT_PAR_GRAIN = 4
  // A sorted batch of at least @bpt_tree::@bulk_min records (bpt_init:
  // @BPT_BULK_MIN) that falls into one gap of the tree is bulk-built
  // (bpt_bulk_prep, bpt_put_batch): leaves packed from the sorted input,
  // parent levels from their separators; a smaller batch takes the
  // per-leaf batch edit, cheaper below it (test_bptree_par_bench,
  // 2026-12-03, 4 vCPUs, host load ~100: gap batch of 32 records 52.7 us
  // bulk vs 52.7 us edit, 64: 52.7 vs 61.8, 1024: 69 vs 474).  Flush,
  // same run: 65 dirty nodes 64.5 us serial vs 61.3 parallel, 259: 315
  // vs 184; leaf builds 259 leaves 614 vs 485 us.
  // Bulk-built nodes are filled to @BPT_BULK_FILL charged bytes (90 %,
  // PostgreSQL nbtsort's default leaf fillfactor), so the first inserts
  // after a load do not split every node at once.
  layout.const @BPT_BULK_MIN = 64
  layout.const @BPT_BULK_FILL = 3686

  // Tree descriptor (caller-owned).
  layout.struct @bpt_tree expect_size 104 {
    layout.field @root : !llvm.ptr      // root handle, null = empty
    layout.field @vsize : i64
    layout.field @ops : !llvm.ptr       // @bpt_ops
    layout.field @ctx : !llvm.ptr
    layout.field @tag : i64             // 16-bit tree tag stamped into images
    layout.field @cap : i64             // resident images kept after an operation
    layout.field @nodes : i64           // RAM node handles
    layout.field @resident : i64        // handles with an image in RAM
    layout.field @lru_head : !llvm.ptr  // most recently used clean resident node
    layout.field @lru_tail : !llvm.ptr  // least recently used
    layout.field @par_min : i64         // nodes from which flush and bulk builds run in parallel
    layout.field @bulk_min : i64        // records from which a gap batch is bulk-built
    layout.field @mods : i64            // modifying calls so far (bpt_mods)
  }

  // Callback table.
  layout.struct @bpt_ops expect_size 32 {
    layout.field @release : !llvm.ptr   // (ctx, addr)
    layout.field @read : !llvm.ptr      // (ctx, addr, buf) -> i64
    layout.field @alloc : !llvm.ptr     // (ctx) -> i64
    layout.field @write : !llvm.ptr     // (ctx, addr, image) -> i64
  }

  // RAM node handle.
  layout.struct @bpt_node expect_size 48 {
    layout.field @image : !llvm.ptr     // 4096-byte image, null = not resident
    layout.field @addr : i64            // written address, 0 = dirty
    layout.field @kids : !llvm.ptr      // resident internal: child handles; else null
    layout.field @level : i64           // expected image level, -1 any (root)
    layout.field @prev : !llvm.ptr      // LRU links (clean resident nodes only)
    layout.field @next : !llvm.ptr
  }

  // On-disk node image header (little-endian); the u16 slot array follows
  // at 40, the key prefix occupies the last @plen bytes of the page and
  // the entries [@lo, 4096 - @plen).
  layout.struct @bpt_img expect_size 40 {
    layout.field @magic : i32           // 0x4E423052
    layout.field @level : i16
    layout.field @count : i16
    layout.field @gen : i64
    layout.field @time : i64
    layout.field @vsize : i16
    layout.field @tag : i16             // tree tag (bpt_init)
    layout.field @crc : i32
    layout.field @plen : i16            // common key prefix length
    layout.field @lo : i16              // offset of the lowest entry
    layout.field @pad : i32
  }
}
