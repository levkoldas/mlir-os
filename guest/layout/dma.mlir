// DMA mapping records (io/dma.mlir): group slot, domain and its per-CPU
// part, mapping cache entry and its bounce slots, flush queue, unmap
// gather, reserved range.
module {
  // IOMMU group table (io/dma.mlir): slots and their states.
  layout.const @DMA_GROUPS = 256
  layout.const @DMA_GRP_BUILDING = 1    // claimed; its first device builds the domain
  layout.const @DMA_GRP_LIVE = 2        // @dom published
  layout.const @DMA_GRP_FAILED = 3      // building failed with @err
  layout.struct @dma_grp expect_size 40 {
    layout.field @key : i64             // group key (requester id of the group)
    layout.field @state : i64           // 0 free, DMA_GRP_*
    layout.field @dom : !llvm.ptr       // @dma_domain once LIVE
    layout.field @devices : i64         // devices holding the slot
    layout.field @err : i64             // errno once FAILED
  }

  layout.const @DMA_GRP_DYING = 4       // last device gone; dom_teardown runs
  // Mapping cache (one lock-free hash set for every domain, io/dma.mlir).
  layout.const @DMA_CACHE_BITS = 13     // 8192 buckets
  // @dma_entry::@state: references in the low 32 bits and the flags.
  layout.const @DMA_REFS = 4294967295
  layout.const @DMA_READY = 4294967296  // mapped; references may be taken
  layout.const @DMA_DEAD = 8589934592   // being removed by its owner
  layout.const @DMA_ONLRU = 17179869184 // on a CPU's idle list (@lru_cpu)
  // dma_map_sg / dma_unmap_sg keep the @viommu_run array of a list of up
  // to this many elements on the stack (the virtqueue's indirect limit;
  // 16 x 24 bytes), longer lists on the heap.
  layout.const @DMA_SG_STACK_RUNS = 16

  layout.struct @dma_domain expect_size 384 {
    layout.field @kind : i64            // 1 VT-d, 2 virtio-iommu
    layout.field @backend : i64         // VT-d domain pointer / virtio-iommu domain id
    layout.field @arena : !llvm.ptr     // transient IOVA arena (mm/iova.mlir)
    layout.field @gshift : i64          // granule shift
    layout.field @strict : i64
    layout.field @key : i64             // IOMMU group key
    layout.field @cpus : !llvm.ptr      // @dma_cpu [MAX_CPUS]
    layout.field @flush_start : i64
    layout.field @flush_finish : i64
    layout.field @timer_armed : i64
    layout.field @timer : i8 count 48   // flush timer (core timer object)
    layout.field @index : i64           // its IOMMU group slot (@dma_grp)
    layout.field @flushes : i64         // IOTLB flushes
    layout.field @superpages : i64      // bit 0 2 MiB, bit 1 1 GiB
    layout.field @backend_id : i64      // IOMMU domain id
    layout.field @elock : i64           // @entries
    layout.field @ident_end : i64       // identity window end, 0 none
    layout.field @entries : @ilist_node // every cache entry (teardown)
    layout.field @cached : i64          // cached blocks
    layout.field @bounce_chunks : i64
    layout.field @deferred : i64        // blocks freed after a deferred flush
    layout.field @resv : !llvm.ptr      // reserved ranges (@dma_resv array)
    layout.field @nresv : i64
    layout.field @pad : i64 count 3
    layout.field @depot : @mag_depot    // bounce slot magazines' depot
  }

  // A CPU's part of a domain: its idle LRU (most recently idle first,
  // evicted from the back), counters, flush queue and bounce magazines.
  layout.struct @dma_cpu align 64 expect_size 128 {
    layout.field @lock : i64            // @lru (interrupts off)
    layout.field @lru : @ilist_node
    layout.field @idle_entries : i64
    layout.field @idle_pages : i64
    layout.field @hits : i64
    layout.field @misses : i64
    layout.field @maps : i64
    layout.field @unmaps : i64
    layout.field @bounce_used : i64     // slots taken minus returned here
    layout.field @evictions : i64
    layout.field @fq : !llvm.ptr        // @dma_fq, allocated on first use
    layout.field @bpair : @mag_pair     // bounce slot magazines
    layout.field @pad : i64 count 2
  }

  // Mapping cache entry (a member of the cache set: @lfh_node first);
  // bounce chunks keep their slot records in @meta.
  layout.struct @dma_entry expect_size 152 {
    layout.field @node : @lfh_node      // key: slot index << 48 | pfn
    layout.field @state : i64           // references | DMA_READY/DEAD/ONLRU
    layout.field @block : i64           // block address
    layout.field @bytes : i64
    layout.field @flags : i64           // 1 pinned, 2 bounce chunk
    layout.field @dom : !llvm.ptr       // owning @dma_domain
    layout.field @lru_cpu : i64         // CPU whose idle list holds it
    layout.field @lru : @ilist_node     // that list (lib/container/ilist.mlir)
    layout.field @all : @ilist_node     // @dma_domain::@entries
    layout.field @meta : !llvm.ptr      // @dma_slot [32]
  }

  // Bounce slot: the 2 KiB slot at device address @addr and the original
  // buffer it copies.
  layout.struct @dma_slot expect_size 32 {
    layout.field @orig : !llvm.ptr
    layout.field @len : i64
    layout.field @dir : i64
    layout.field @addr : i64
  }

  layout.struct @dma_fq_ent expect_size 24 {
    layout.field @block : !llvm.ptr
    layout.field @order : i64
    layout.field @start : i64           // flush-start counter at queueing
  }

  // Per-CPU flush queue (ring of 128 entries).
  layout.struct @dma_fq expect_size 3096 {
    layout.field @lock : i32
    layout.field @pad : i32
    layout.field @head : i64
    layout.field @count : i64
    layout.field @ents : @dma_fq_ent count 128
  }

  layout.struct @dma_gather_ent expect_size 16 {
    layout.field @first : i64           // first granule
    layout.field @n : i64               // granules
  }

  // Unmap gather (caller-owned): up to 8 transient unmaps, one invalidation.
  layout.struct @dma_gather expect_size 152 {
    layout.field @count : i64
    layout.field @lo : i64              // lowest address
    layout.field @end : i64
    layout.field @ents : @dma_gather_ent count 8
  }

  // Reserved device address range [lo, end).
  layout.struct @dma_resv expect_size 16 {
    layout.field @lo : i64
    layout.field @end : i64
  }
}
