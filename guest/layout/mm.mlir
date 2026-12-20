// Memory-management records (guest/mm/phys.mlir, slab.mlir).
module {
  layout.const @PHYS_ORDERS = 19      // buddy orders 0..18
  // Page descriptor fields (guest/mm/phys.mlir).
  layout.const @DESC_NODE_SHIFT = 10  // bits 10-12: NUMA node
  layout.const @DESC_CLASS_SHIFT = 16 // bits 16-23: slab size class
  layout.const @DESC_SLAB_HOME_SHIFT = 29
  layout.const @DESC_TLSF = 16384     // bit 14: page of a TLSF area (mm/tlsf.mlir)
  // Bit 15 on the first page of a pageblock: the pageblock is MOVABLE
  // (else UNMOVABLE); kept, like the node bits, by every update.
  layout.const @DESC_PB_MOVABLE = 32768
  // Bit 24 on a LARGE head: a movable allocation, relocatable by the
  // relocator whose id (1..7) is in bits 25-27.
  layout.const @DESC_MOVABLE = 16777216
  layout.const @DESC_OWNER_SHIFT = 25
  layout.const @DESC_GROUP_ORDER = 4
  layout.const @DESC_TAIL = 268435456
  layout.const @PHYS_RELOCATORS = 8   // relocator ids 1..7
  // Smallest order free page reporting hands to the host (2 MiB, Linux's
  // pageblock_order on x86-64).
  layout.const @PHYS_REPORT_ORDER = 9
  // Mobility grouping unit (Linux pageblock_order).
  layout.const @PAGEBLOCK_ORDER = 9
  // Migrate types and free-list sets: unmovable, movable (boot RAM) and
  // hot (movable pageblocks of hot-added memory, the movable zone).
  layout.const @MT_UNMOVABLE = 0
  layout.const @MT_MOVABLE = 1
  layout.const @MT_HOT = 2
  layout.const @MT_COUNT = 3
  // Deferred initialisation (mm/phys.mlir header): boot RAM is set up in
  // chunks of 2^PHYS_CHUNK_ORDER pages (256 MiB: 256 KiB of descriptors,
  // about 0.9M TSC cycles of work measured).  phys_init does the first
  // PHYS_BOOT_CHUNKS on the BSP; phys_init_deferred the rest, a
  // work.parallel_for of grain one chunk.  Chunk state byte: pending,
  // claimed by its initialiser, ready (descriptors valid).
  layout.const @PHYS_CHUNK_ORDER = 16
  layout.const @PHYS_BOOT_CHUNKS = 1
  layout.const @PHYS_CHUNK_PENDING = 0
  layout.const @PHYS_CHUNK_CLAIMED = 1
  layout.const @PHYS_CHUNK_READY = 2
  // Per-node buddy state.
  layout.struct @phys_node align 64 expect_size 960 {
    layout.field @lock : !llvm.ptr      // MCS tail (core/sync.mlir)
    layout.field @free : i64            // free pages on the lists
    layout.field @lists : @ilist_node count 57   // free list per set and
                                        // order (set * 19 + order); node
                                        // at the start of each block
  }
  // TLB shootdown IPI vector (mm/tlb.mlir), above every device vector,
  // next to the scheduler timer (0xF0) and reschedule IPI (0xF1).
  layout.const @TLB_VECTOR = 243
  // Hot-added memory region (virtio-mem): descriptors exist per online
  // block.  Block states: 0 offline, 1 online, 2 isolated (being taken
  // offline: its free blocks are off the free lists), 3 retired (isolated
  // for good: phys_retire could not free every page).
  layout.const @PHYS_HOT_REGIONS = 4
  layout.struct @phys_hot expect_size 64 {
    layout.field @base_pfn : i64
    layout.field @npages : i64          // 0: slot unused
    layout.field @block_order : i64     // pages per block = 2^block_order
    layout.field @node : i64
    layout.field @descs : !llvm.ptr     // per block: descriptor array | null
    layout.field @state : !llvm.ptr     // per block: state byte
    layout.field @pad : i64 count 2
  }
  // Batch relocator (mm/phys.mlir migrate_block):
  //   prepare(ctx, olds, n, st) -> 0 | -errno: the allocations at the
  //     ascending physical addresses olds[0, n) become read-only to their
  //     users (no flush: the caller flushes once), st[i] = 0 to move, 1
  //     freed meanwhile
  //   commit(ctx, i, new_pa): allocation i was copied to new_pa; switch
  //     every reference to it
  //   done(ctx): after the caller's second flush; the batch ends
  layout.struct @phys_reloc expect_size 32 {
    layout.field @prepare : !llvm.ptr
    layout.field @commit : !llvm.ptr
    layout.field @done : !llvm.ptr
    layout.field @ctx : !llvm.ptr
  }
  // Allocations migrate_block copies per task (64 frames or more); the
  // copy phase forks from two grains (128 allocations) on.  Measured
  // (test_migrate_copy_grain: n 4 KiB frames copied inline and by a
  // parallel_for of grain g; base case, 4 vCPUs pinned on host CPUs 16-19
  // under SCHED_RR, host load average 35-45 with builds running, 3 boots,
  // best of 3; cycles): n = 64 serial 72-101 k, every grain 75-126 k (no
  // gain); n = 128 serial 131-213 k, g64 133-179 k (0.87x-1.36x), g32
  // 118-212 k; n = 256 serial 469-527 k, g64 322-447 k (0.62x-0.95x),
  // g128 297-584 k, g8-g32 348-517 k; n = 512 serial 822-1357 k, g64
  // 731-1038 k (0.54x-1.06x), g8-g32 771-960 k.  No grain wins
  // consistently over 64; from 128 allocations the fork wins in most
  // boots, below it never.
  layout.const @PHYS_MIGRATE_GRAIN = 64
  // Slab header at the start of each slab.
  layout.struct @slab_hdr expect_size 64 {
    layout.field @link : @ilist_node    // partial list
    layout.field @free : !llvm.ptr      // free-object list
    layout.field @inuse : i64
    layout.field @node : i64            // home node: whose partial list
    layout.field @issued : i64
    layout.field @pad : i64 count 2
  }
  layout.const @SLAB_CLASSES = 24     // generic size classes 0..23
  // Typed caches (spec 7.2) follow the generic classes: one cache per hot
  // object type, sized and aligned for that type (mm/slab.mlir).
  layout.const @SLAB_TASK = 24        // @task (sched/task.mlir)
  layout.const @SLAB_TCP_CONN = 25    // @tcp_conn (net/tcp_conn.mlir)
  layout.const @SLAB_CACHES = 26      // generic classes + typed caches
  // Magazines (guest/mm/magazine.mlir): 30 rounds, so a magazine is
  // exactly one object of the 256-byte class SLAB_MAG_CLASS.
  layout.const @SLAB_MAG_ROUNDS = 30
  layout.const @SLAB_MAG_CLASS = 11
  layout.const @SLAB_REFILL = 15
  // Geometry of a cache, set at slab_init and read-only after.
  layout.struct @slab_class align 64 expect_size 64 {
    layout.field @size : i64            // object stride (bytes)
    layout.field @order : i64           // slab order
    layout.field @per_slab : i64        // objects per slab
    layout.field @name : !llvm.ptr      // typed caches; null for generic
    layout.field @key : i64             // free-list link key (slab_init)
    layout.field @pad : i64 count 3
  }
  // Per cache and NUMA node (SLUB's kmem_cache_node with a per-node
  // depot, the "barn" of Linux 6.18 sheaves): the node's partial slabs
  // and magazine depot; slabs and inuse (objects handed out of the node's
  // slab layer, magazines included) are kept under slab_lock.
  layout.struct @slab_node align 64 expect_size 192 {
    layout.field @slab_lock : i64
    layout.field @partial : @ilist_node // slabs with free objects
    layout.field @slabs : i64           // slabs held
    layout.field @inuse : i64           // objects outside the slab layer
    layout.field @depot : @mag_depot
  }
  // Per-CPU page cache (guest/mm/pagecache.mlir).
  layout.const @PC_PAGES = 64
  layout.const @PC_BATCH = 32
  layout.struct @page_cache align 64 expect_size 576 {
    layout.field @count : i64
    layout.field @pages : !llvm.ptr count 64
  }
  // Bulk zeroing (mm/heap.mlir zero_bulk): buffers from ZERO_PAR_MIN
  // bytes zeroed by a work.parallel_for over ZERO_STRIPE stripes (2 MiB,
  // one large page) when the caller may block and another CPU is free
  // (sched_parallel_width >= 2); below it one memset.  Measured cutoff
  // (test_zero_bulk, base case, 4 vCPUs on a loaded 20-CPU i7-1370P host,
  // best of 3 per size, 3 boots, after idle CPUs were woken for
  // parallel_for halves): 1-4 MiB no gain in any boot (0.89x-1.05x: two
  // stripes, and a halted vCPU's wake-up costs a good part of one);
  // 8188 KiB 2.45x in 1 of 3; 16380 KiB 2.4x and 1.28x in 2 of 3; 32764
  // KiB 2.5x and 1.65x in 2 of 3; no gain at any size in the boot whose
  // other vCPUs the host was not running; 3 more boots with every host
  // CPU busy (up to 130 ms of steal per vCPU in a 20 ms test): 16380 and
  // 32764 KiB 0.83x-1.01x.  So from 8 MiB on, and only with a free CPU
  // (the parallel path wins on an idle host and costs little on a busy
  // one).
  layout.const @ZERO_PAR_MIN = 8388608
  layout.const @ZERO_STRIPE = 2097152
  // Per-CPU heap drain request (guest/mm/heap.mlir), own cache line.
  layout.struct @drain_req expect_size 64 {
    layout.field @pending : i64
    layout.field @pad : i64 count 7
  }
}
