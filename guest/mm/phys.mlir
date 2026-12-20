// Physical page allocator (spec 7.1): one binary buddy allocator per NUMA
// node over 4 KiB pages, orders 0..18 (4 KiB .. 1 GiB).
//
// Knuth's buddy system (TAOCP vol. 1, 2.5): allocation splits the smallest
// free block of sufficient order, freeing merges with the buddy at
// pfn ^ (1 << order) while it is free, of equal order and on the same node.
// O(MAX_ORDER) per operation.
//
// Per-page descriptor (u32, pfn-indexed array built at init):
//   bits 0-4 order, bit 5 FREE head, bit 6 LARGE allocated head,
//   bit 7 SLAB page; on LARGE heads bit 8 DMA: the block has been mapped by
//   the IOMMU mapping cache (io/dma.mlir), so freeing it first calls
//   dma_page_release; bit 9 DMA pool: buffers anywhere in the block may be
//   cached (dma_pool_mark); bits 10-12 the page's NUMA node (every page
//   below max_pfn, set once at init from the SRAT, kept by every update);
//   bit 13 REPORTED on FREE heads (see free page reporting below);
//   phys_desc_get/set/update hide and keep the node bits; phys_node_of reads them in O(1).  An
//   owner's update is a CAS loop or an atomic or/and (the pageblock type
//   of a pageblock's first page changes under a node lock meanwhile); the
//   buddy code's own updates of free blocks under the node lock are
//   relaxed stores, and the merge test reads the buddy's descriptor once.
// phys_block_of finds the allocated block containing an address (the DMA
// layer's lookup); phys_limit is the end of the descriptor-covered range.
// Free blocks are kept on per-node, per-order intrusive lists
// (lib/container/ilist.mlir) through an @ilist_node at the start of each
// free block.  Each node's lists and free count are guarded by its MCS
// queue lock (core/sync.mlir; the node in the locking function's frame),
// taken with interrupts off: every CPU allocates from its own node first,
// so a node lock is contended by all of that node's CPUs, and MCS hands
// it over in FIFO order with each waiter spinning on its own line.
// phys_check audits those lists node by node under the lock (every block
// a FREE head of its list's order, aligned, on its node, merged with its
// buddy; listed pages = free count): O(free blocks).
//
// Free page reporting (the scheme of Linux mm/page_reporting.c, used by
// virtio-balloon FREE_PAGE_REPORTING and FREE_PAGE_HINT): blocks of order
// >= PHYS_REPORT_ORDER (9, 2 MiB) are isolated from the free lists while a
// consumer hands them to the host (phys_report_take: they look allocated,
// LARGE|order, so no buddy merges with them) and given back afterwards
// (phys_report_put), marked REPORTED when the host discarded them (a
// block whose hot block was isolated meanwhile, by phys_offline or
// phys_retire, stays off the lists as any free into it does).  Each
// free list keeps unreported blocks before reported ones (frees and splits
// push at the head, reported blocks go to the tail; allocation pops the
// head), so a reporting scan stops at the first reported block: O(blocks
// taken + orders) per scan.  A merge or split clears REPORTED (the result
// holds memory the host still backs).  The consumer registers a callback
// (phys_report_register) that a free creating a block of order >=
// PHYS_REPORT_ORDER calls once (outside the node lock, possibly in
// interrupt context; it must only defer work), re-armed by every
// phys_report_take.
//
// Mobility grouping (spec 7.5 "keep immovable buffers from fragmenting
// all large-page candidates"; Gorman and Whitcroft, "The What, The Why and
// The Where To of Anti-Fragmentation", OLS 2006; Linux pageblock
// migratetypes): memory is typed per 2 MiB pageblock (PAGEBLOCK_ORDER), UNMOVABLE
// or MOVABLE (descriptor bit 15 of the pageblock's first page), and each
// node keeps free lists per type and order.  An allocation takes from its
// own type's lists (smallest order first); a movable allocation prefers
// hot-added memory (its own list set, Linux's ZONE_MOVABLE), so unplug
// finds that memory free or movable.  Only when its own lists are empty
// does an allocation fall back to the other type, taking the largest free
// block there
// (Linux __rmqueue_fallback): a block of a whole pageblock or more becomes
// the allocation's type, and an unmovable allocation that has to take a
// smaller piece claims its whole pageblock (its other free blocks move to
// the unmovable lists), so unmovable data gathers in as few pageblocks as
// possible and the rest stay whole or movable.  Boot RAM starts
// UNMOVABLE (nearly everything in this OS holds direct-map pointers);
// hot-added memory starts MOVABLE.  Movable allocations
// (phys_alloc_movable) name a relocator (phys_relocator_register): a
// batch relocator (prepare, commit, done; mm/mesh.mlir remaps its virtual
// spans) that lets migrate_block move all of an owner's allocations in a
// block as one batch, Linux migrate_pages_batch with batched TLB flushes
// (Huang Ying, 6.3): every source made read-only, one shootdown, the
// copies by parallel tasks of PHYS_MIGRATE_GRAIN allocations (Zi Yan's
// multithreaded folio copy), every reference switched, one more
// shootdown: two shootdowns per batch, not two per allocation.  Costs: own-type
// allocation O(MAX_ORDER); a fallback O(MAX_ORDER) plus O(pageblock)
// when it claims a pageblock.
//
// Hot-added memory (spec 22.2; virtio/mem.mlir): phys_hot_add registers a
// region of equally sized blocks (2 MiB or larger powers of two) above the
// boot RAM; phys_online gives a block a descriptor array and its pages to
// the free lists (merging never crosses a block); phys_offline takes a
// block back: under the node lock it refuses a block holding an unmovable
// allocation (-EBUSY) and otherwise isolates it (its free blocks leave the
// lists, frees into it stay off them), then moves every movable
// allocation through its relocator to memory outside the block, and
// finishes when every page is free (else the block goes back online).
// phys_retire takes a block back from a device that is gone (Linux
// offline_pages without the -EBUSY bail-out; virtio/mem.mlir's forced
// removal): it isolates the block whatever it holds, moves what has a
// relocator, and offlines it when every page is free; otherwise the block
// stays isolated for good (retired): its remaining allocations stay valid
// where they are, pages freed later never return to the lists, and a later
// phys_retire offlines it once they are all free.  phys_hot_remove
// unregisters a region whose blocks are all offline and releases its slot
// for the next phys_hot_add (the caller unmaps the range, paging_unmap).
// Slot changes and phys_stat's slot scans hold @hot_lock; descriptor
// lookups scan the slots without it, which is safe because they only ever
// name pages of blocks that have descriptors, and a region being removed
// has none.  Descriptor lookup beyond the boot range scans the (at most 4)
// regions: O(1); an address no descriptor covers reads as 0.
//
// Managed memory: PVH memmap RAM above 1 MiB, minus the kernel image
// [__image_start, __bss_end) and the descriptor array itself, added in
// maximal aligned blocks within runs of pages of one node (so no block
// spans two nodes).
//
// Deferred initialisation (Linux DEFERRED_STRUCT_PAGE_INIT: memmap init
// by padata workers, deferred_init_memmap, and deferred_grow_zone): boot
// RAM is split into chunks of 2^PHYS_CHUNK_ORDER pages (256 MiB, 256 KiB
// of descriptors).  A chunk is initialised range by range: its
// descriptors node run by node run, each run's end taken from the SRAT
// range boundaries (acpi_mem_run_end: O(SRAT ranges) per run, not a lookup
// per page) and filled in one store pass that also clears them (memset for
// node 0); then, published READY, its RAM outside the reserved intervals
// goes to the free lists in maximal aligned blocks, one node-lock hold per
// run.  phys_init does the first PHYS_BOOT_CHUNKS on the BSP;
// phys_init_deferred, first in system_start, the rest as a
// work.parallel_for of grain one chunk: the caller works through the
// chunks itself and lazy splitting (sched/pfor.mlir) hands halves to idle
// CPUs, so a crowded machine (or a host that is not running the other
// vCPUs) degrades to the serial loop instead of waiting on tasks queued
// behind busy CPUs.  A pending chunk's pages read as uncovered, so no
// merge reaches into it; the buddies of blocks on both sides of a chunk
// boundary merge when the later of the two is added, under the node lock.
// An allocation that finds every node empty while chunks are pending
// initialises one itself (phys_grow).  Costs: O(chunk pages / vector width
// + memmap entries x SRAT ranges) per chunk, O(chunks / CPUs) chunks per
// CPU; descriptor lookups of boot pfns pay one acquire load (and a chunk
// state byte above @ready_pfn) until every chunk is READY.  Measured
// (verify case numa: 6 GiB on two nodes, 4 vCPUs, 31 deferred chunks, the
// host at load ~88 on 20 CPUs, so most elapsed time is KVM steal time):
// the chunks are 27-30M TSC cycles of guest work in all (steal deducted),
// about 0.9M (0.4 ms) per chunk; phys_init_deferred took a median 199M
// cycles over 6 boots against 551M for the same chunks in a plain loop on
// the caller (29.8M against 49.7M in the least-stolen pair).  The boot
// chunk costs the BSP 1.1M cycles.  The earlier design (1 GiB chunks, one
// task per chunk spawned near its node) cost the BSP 50-150M cycles for
// its boot chunk, and its measured 0.79x set phys_init_deferred's elapsed
// time, inflated by steal, against seven times that boot chunk.
module {
  // @phys_node per NUMA node.
  llvm.mlir.global internal @nodes(dense<0> : tensor<960xi64>) {alignment = 64 : i64} : !llvm.array<960 x i64>
  // @phys_hot per hot-added region; @phys_reloc per relocator id.
  llvm.mlir.global internal @hot(dense<0> : tensor<32xi64>) {alignment = 64 : i64} : !llvm.array<32 x i64>
  llvm.mlir.global internal @relocs(dense<0> : tensor<32xi64>) {alignment = 64 : i64} : !llvm.array<32 x i64>
  llvm.mlir.global internal @reloc_lock(0 : i32) {alignment = 4 : i64} : i32
  // Guards hot-region slot changes against each other and phys_stat.
  llvm.mlir.global internal @hot_lock(0 : i32) {alignment = 4 : i64} : i32
  // Descriptor of every pfn no descriptor array covers (reads as 0).
  llvm.mlir.global internal @desc_none(0 : i32) {alignment = 4 : i64} : i32
  llvm.mlir.global internal @desc(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @max_pfn(0 : i64) {alignment = 8 : i64} : i64
  // Managed pages: boot RAM initialised so far plus online hot blocks
  // (phys_total_pages).
  llvm.mlir.global internal @managed_pages(0 : i64) {alignment = 8 : i64} : i64
  // Deferred initialisation (header): every boot pfn below @ready_pfn has
  // its descriptor; above it the state byte of its chunk (@chunks, one
  // per PHYS_CHUNK_ORDER pages after the descriptor array) says.
  // @deferred_left counts chunks not yet READY; @resv_end ends the
  // reserved [__image_start, descriptor area) interval.
  llvm.mlir.global internal @ready_pfn(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @chunks() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @nchunks(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @resv_end(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @deferred_left(0 : i64) {alignment = 64 : i64} : i64
  // Measurements (phys_stat 5-10): chunks initialised after phys_init,
  // TSC cycles phys_init_deferred took, TSC cycles those chunks took each
  // on its CPU (summed), host steal time meanwhile (ns, summed), TSC
  // cycles phys_init's boot chunks took on the BSP.
  llvm.mlir.global internal @deferred_chunks(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @deferred_cycles(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @deferred_work(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @deferred_steal(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @boot_cycles(0 : i64) {alignment = 8 : i64} : i64
  // Free page reporting: consumer callback cb(ctx), armed flag.
  llvm.mlir.global internal @report_cb() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @report_ctx() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @report_armed(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @boot_memmap() : i64
  llvm.mlir.global external @boot_memmap_entries() : i64
  llvm.mlir.global external @acpi_numa_nodes() : i64
  llvm.mlir.global external @__image_start() : i8
  llvm.mlir.global external @__bss_end() : i8
  llvm.mlir.global internal constant @msg_mm("mm: free pages=\00") : !llvm.array<16 x i8>
  llvm.mlir.global internal constant @msg_nodes(" nodes=\00") : !llvm.array<8 x i8>
  llvm.mlir.global internal constant @msg_deferred(" deferred chunks=\00") : !llvm.array<18 x i8>
  llvm.mlir.global internal constant @msg_nodesc("mm: no room for page descriptors, needed end\00")
  llvm.mlir.global internal constant @msg_uncovered("mm: descriptor update of an unmanaged page, pfn\00")
  llvm.func @r0_panic(!llvm.ptr, i64)

  llvm.func @mcs_lock(!llvm.ptr, !llvm.ptr)
  llvm.func @mcs_unlock(!llvm.ptr, !llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @tlb_shootdown()
  llvm.func @sched_may_block() -> i1
  llvm.func @dma_page_release(!llvm.ptr, i64) -> i1
  llvm.func @acpi_mem_node(i64) -> i64
  llvm.func @acpi_mem_run_end(i64) -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @il_push(!llvm.ptr, !llvm.ptr)
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_pop(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_empty(!llvm.ptr) -> i1
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_next(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @il_push_back(!llvm.ptr, !llvm.ptr)
  llvm.func @il_init(!llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)

  func.func private @node_base(%node: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @nodes : !llvm.ptr
    %sz = layout.size @phys_node
    %o = arith.muli %node, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Free list of `order` and migrate type `mt` on `node`.
  func.func private @list_head(%node: i64, %mt: i64, %order: i64) -> !llvm.ptr {
    %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
    %no = layout.constant @PHYS_ORDERS
    %r = arith.muli %mt, %no : i64
    %i = arith.addi %r, %order : i64
    %p = layout.addr %nb, @phys_node::@lists[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @hot_slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @hot : !llvm.ptr
    %sz = layout.size @phys_hot
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // The hot region holding pfn and the block index there, or (null, 0).
  func.func private @hot_find(%pfn: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @PHYS_HOT_REGIONS
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z, %blk = %c0) -> (!llvm.ptr, i64) : i64 {
      %h = func.call @hot_slot(%i) : (i64) -> !llvm.ptr
      %np = layout.load %h, @phys_hot::@npages : !llvm.ptr -> i64
      %base = layout.load %h, @phys_hot::@base_pfn : !llvm.ptr -> i64
      %bo = layout.load %h, @phys_hot::@block_order : !llvm.ptr -> i64
      %ge = arith.cmpi uge, %pfn, %base : i64
      %off = arith.subi %pfn, %base : i64
      %lt = arith.cmpi ult, %off, %np : i64
      %in = arith.andi %ge, %lt : i1
      %b = arith.shrui %off, %bo : i64
      %a2 = arith.select %in, %h, %acc : !llvm.ptr
      %b2 = arith.select %in, %b, %blk : i64
      scf.yield %a2, %b2 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  // Descriptor of pfn: the boot array below max_pfn, an online hot block's
  // array above, else @desc_none.
  func.func private @desc_ptr(%pfn: i64) -> !llvm.ptr {
    %none0 = llvm.mlir.addressof @desc_none : !llvm.ptr
    %rg = llvm.mlir.addressof @ready_pfn : !llvm.ptr
    %ready = llvm.load %rg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %fast = arith.cmpi ult, %pfn, %ready : i64
    %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
    %maxpfn = llvm.load %mp : !llvm.ptr -> i64
    %boot = arith.cmpi ult, %pfn, %maxpfn : i64
    %g = llvm.mlir.addressof @desc : !llvm.ptr
    %d = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %arrp = llvm.getelementptr %d[%pfn] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %r = scf.if %fast -> (!llvm.ptr) {
      scf.yield %arrp : !llvm.ptr
    } else {
    %r1 = scf.if %boot -> (!llvm.ptr) {
      // A boot pfn of a chunk still pending deferred initialisation reads
      // as uncovered until its chunk is READY.
      %corder = layout.constant @PHYS_CHUNK_ORDER
      %c = arith.shrui %pfn, %corder : i64
      %sp = func.call @chunk_state(%c) : (i64) -> !llvm.ptr
      %st = llvm.load %sp atomic acquire {alignment = 1 : i64} : !llvm.ptr -> i8
      %rd = layout.constant @PHYS_CHUNK_READY
      %rd8 = arith.trunci %rd : i64 to i8
      %ok = arith.cmpi eq, %st, %rd8 : i8
      %p = arith.select %ok, %arrp, %none0 : !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      %none = llvm.mlir.addressof @desc_none : !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %h, %blk = func.call @hot_find(%pfn) : (i64) -> (!llvm.ptr, i64)
      %found = llvm.icmp "ne" %h, %z : !llvm.ptr
      %q = scf.if %found -> (!llvm.ptr) {
        %ds = layout.load %h, @phys_hot::@descs : !llvm.ptr -> !llvm.ptr
        %sp = llvm.getelementptr %ds[%blk] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %arr = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %arr, %z : !llvm.ptr
        %base = layout.load %h, @phys_hot::@base_pfn : !llvm.ptr -> i64
        %bo = layout.load %h, @phys_hot::@block_order : !llvm.ptr -> i64
        %c1 = arith.constant 1 : i64
        %bp = arith.shli %c1, %bo : i64
        %bm = arith.subi %bp, %c1 : i64
        %off0 = arith.subi %pfn, %base : i64
        %off = arith.andi %off0, %bm : i64
        %e = llvm.getelementptr %arr[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = arith.select %has, %e, %none : !llvm.ptr
        scf.yield %v : !llvm.ptr
      } else {
        scf.yield %none : !llvm.ptr
      }
      scf.yield %q : !llvm.ptr
    }
    scf.yield %r1 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // A pfn some descriptor array covers.
  func.func private @covered(%pfn: i64) -> i1 {
    %p = func.call @desc_ptr(%pfn) : (i64) -> !llvm.ptr
    %none = llvm.mlir.addressof @desc_none : !llvm.ptr
    %c = llvm.icmp "ne" %p, %none : !llvm.ptr
    return %c : i1
  }
  // Descriptor pointer for an update; panics on an uncovered pfn.
  func.func private @desc_ptr_rw(%pfn: i64) -> !llvm.ptr {
    %p = func.call @desc_ptr(%pfn) : (i64) -> !llvm.ptr
    %none = llvm.mlir.addressof @desc_none : !llvm.ptr
    %bad = llvm.icmp "eq" %p, %none : !llvm.ptr
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_uncovered : !llvm.ptr
      llvm.call @r0_panic(%m, %pfn) : (!llvm.ptr, i64) -> ()
    }
    return %p : !llvm.ptr
  }
  // Descriptor bits every update keeps and phys_desc_get hides: the node
  // (bits 10-12) and the pageblock type (bit 15).
  func.func private @node_mask() -> i32 {
    %sh = layout.constant @DESC_NODE_SHIFT
    %m = arith.constant 7 : i64
    %v = arith.shli %m, %sh : i64
    %pb = layout.constant @DESC_PB_MOVABLE
    %v2 = arith.ori %v, %pb : i64
    %r = arith.trunci %v2 : i64 to i32
    return %r : i32
  }
  func.func @phys_desc_get(%pfn: i64) -> i64 {
    %p = func.call @desc_ptr(%pfn) : (i64) -> !llvm.ptr
    %v = llvm.load %p atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
    %nm = func.call @node_mask() : () -> i32
    %ones = arith.constant -1 : i32
    %keep = arith.xori %nm, %ones : i32
    %f = arith.andi %v, %keep : i32
    %r = arith.extui %f : i32 to i64
    return %r : i64
  }
  // Replaces every bit but the node and pageblock type, atomically (the
  // pageblock type of a pageblock's first page changes under the node lock
  // while the page may belong to an allocation another CPU updates).
  func.func @phys_desc_set(%pfn: i64, %v: i64) {
    %p = func.call @desc_ptr_rw(%pfn) : (i64) -> !llvm.ptr
    %nm = func.call @node_mask() : () -> i32
    %ones = arith.constant -1 : i32
    %keep = arith.xori %nm, %ones : i32
    %t = arith.trunci %v : i64 to i32
    %flags = arith.andi %t, %keep : i32
    %true_c = arith.constant true
    %old0 = llvm.load %p atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
    %done = scf.while (%old = %old0) : (i32) -> i32 {
      %node = arith.andi %old, %nm : i32
      %n = arith.ori %flags, %node : i32
      %pair = llvm.cmpxchg %p, %old, %n acq_rel monotonic : !llvm.ptr, i32
      %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i32, i1)>
      %cur = llvm.extractvalue %pair[0] : !llvm.struct<(i32, i1)>
      %again = arith.xori %ok, %true_c : i1
      scf.condition(%again) %cur : i32
    } do {
    ^bb0(%cur: i32):
      scf.yield %cur : i32
    }
    return
  }

  // phys_desc_set for a page of a free block (or of a block being taken
  // or freed) of `node`, whose lock the caller holds, or for a tail page of
  // an allocated block its owner holds: nobody else writes such a
  // descriptor except pb_claim on a pageblock's first page, which may run
  // under another node's lock when the pageblock straddles a node
  // boundary, so a first page keeps the CAS loop and every other page
  // takes a relaxed load and store (Linux updates free pages' flags with
  // plain stores under zone->lock).
  func.func private @desc_set_locked(%pfn: i64, %v: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pbo = layout.constant @PAGEBLOCK_ORDER
    %pbn = arith.shli %c1, %pbo : i64
    %pbm = arith.subi %pbn, %c1 : i64
    %low = arith.andi %pfn, %pbm : i64
    %first = arith.cmpi eq, %low, %c0 : i64
    scf.if %first {
      func.call @phys_desc_set(%pfn, %v) : (i64, i64) -> ()
    } else {
      %p = func.call @desc_ptr_rw(%pfn) : (i64) -> !llvm.ptr
      %nm = func.call @node_mask() : () -> i32
      %ones = arith.constant -1 : i32
      %keep = arith.xori %nm, %ones : i32
      %t = arith.trunci %v : i64 to i32
      %flags = arith.andi %t, %keep : i32
      %old = llvm.load %p atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
      %node = arith.andi %old, %nm : i32
      %n = arith.ori %flags, %node : i32
      llvm.store %n, %p atomic monotonic {alignment = 4 : i64} : i32, !llvm.ptr
    }
    return
  }

  func.func private @tails_set(%pfn: i64, %order: i64, %v: i64) {
    %c1 = arith.constant 1 : i64
    %n = arith.shli %c1, %order : i64
    %end = arith.addi %pfn, %n : i64
    %pbo = layout.constant @PAGEBLOCK_ORDER
    %pbn = arith.shli %c1, %pbo : i64
    %chunk = arith.minui %n, %pbn : i64
    %go = layout.constant @DESC_GROUP_ORDER
    %group = arith.shli %c1, %go : i64
    %last = arith.subi %group, %c1 : i64
    %grouped = arith.cmpi uge, %order, %go : i64
    %start = arith.select %grouped, %last, %c1 : i64
    %step = arith.select %grouped, %group, %c1 : i64
    %nm = func.call @node_mask() : () -> i32
    %ones = arith.constant -1 : i32
    %keep = arith.xori %nm, %ones : i32
    %t = arith.trunci %v : i64 to i32
    %flags = arith.andi %t, %keep : i32
    scf.for %c = %pfn to %end step %chunk : i64 {
      %p = func.call @desc_ptr_rw(%c) : (i64) -> !llvm.ptr
      scf.for %i = %start to %chunk step %step : i64 {
        %e = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %old = llvm.load %e atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
        %node = arith.andi %old, %nm : i32
        %new = arith.ori %flags, %node : i32
        llvm.store %new, %e atomic monotonic {alignment = 4 : i64} : i32, !llvm.ptr
      }
    }
    return
  }

  // Node bits of page pfn (before any block is formed there).
  func.func private @desc_set_node(%pfn: i64, %node: i64) {
    %p = func.call @desc_ptr_rw(%pfn) : (i64) -> !llvm.ptr
    %sh = layout.constant @DESC_NODE_SHIFT
    %v = arith.shli %node, %sh : i64
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %p : i32, !llvm.ptr
    return
  }

  // End of the pfn range the allocator manages (bytes); fixed after init.
  func.func @phys_limit() -> i64 {
    %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
    %m = llvm.load %mp : !llvm.ptr -> i64
    %c12 = arith.constant 12 : i64
    %r = arith.shli %m, %c12 : i64
    return %r : i64
  }

  // Atomically sets then clears descriptor bits (allocated-block flags only;
  // the buddy lists own every other bit).
  func.func @phys_desc_update(%pfn: i64, %set: i64, %clear: i64) {
    %p = func.call @desc_ptr_rw(%pfn) : (i64) -> !llvm.ptr
    %nm = func.call @node_mask() : () -> i32
    %ones = arith.constant -1 : i32
    %notnode = arith.xori %nm, %ones : i32
    %s32 = arith.trunci %set : i64 to i32
    %sf = arith.andi %s32, %notnode : i32
    %o = llvm.atomicrmw _or %p, %sf acq_rel : !llvm.ptr, i32
    %c32 = arith.trunci %clear : i64 to i32
    %cf = arith.andi %c32, %notnode : i32
    %keep = arith.xori %cf, %ones : i32
    %o2 = llvm.atomicrmw _and %p, %keep acq_rel : !llvm.ptr, i32
    return
  }

  // The allocated block containing physical address pa, as head_pfn << 5 |
  // order, or -1 when pa lies outside every allocated buddy block (reserved
  // memory, the kernel image, slab and TLSF pages, free pages, the inside of
  // a block isolated for free page reporting).  O(1).
  func.func @phys_block_of(%pa: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %neg = arith.constant -1 : i64
    %large = arith.constant 64 : i64
    %omask = arith.constant 31 : i64
    %tailbit = layout.constant @DESC_TAIL
    %pfn = arith.shrui %pa, %c12 : i64
    %local = func.call @phys_desc_get(%pfn) : (i64) -> i64
    %empty = arith.cmpi eq, %local, %c0 : i64
    %d = scf.if %empty -> (i64) {
      %go = layout.constant @DESC_GROUP_ORDER
      %group = arith.shli %one, %go : i64
      %mask = arith.subi %group, %one : i64
      %last = arith.ori %pfn, %mask : i64
      %marker = func.call @phys_desc_get(%last) : (i64) -> i64
      %tag = arith.andi %marker, %tailbit : i64
      %tail = arith.cmpi ne, %tag, %c0 : i64
      %order = arith.andi %marker, %omask : i64
      %covers = arith.cmpi uge, %order, %go : i64
      %valid = arith.andi %tail, %covers : i1
      %v = arith.select %valid, %marker, %c0 : i64
      scf.yield %v : i64
    } else {
      scf.yield %local : i64
    }
    %o = arith.andi %d, %omask : i64
    %tb = arith.andi %d, %tailbit : i64
    %istail = arith.cmpi ne, %tb, %c0 : i64
    %span = arith.shli %one, %o : i64
    %m = arith.subi %span, %one : i64
    %nm = arith.xori %m, %neg : i64
    %aligned = arith.andi %pfn, %nm : i64
    %head = arith.select %istail, %aligned, %pfn : i64
    %hd = scf.if %istail -> (i64) {
      %x = func.call @phys_desc_get(%head) : (i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %d : i64
    }
    %lg = arith.andi %hd, %large : i64
    %islg = arith.cmpi ne, %lg, %c0 : i64
    %ho = arith.andi %hd, %omask : i64
    %same = arith.cmpi eq, %ho, %o : i64
    %ok = arith.andi %islg, %same : i1
    %h = arith.shli %head, %c5 : i64
    %packed = arith.ori %h, %o : i64
    %r = arith.select %ok, %packed, %neg : i64
    return %r : i64
  }

  // NUMA node of a physical address (dense id of its SRAT memory range;
  // 0 otherwise): the descriptor's node bits where a descriptor exists,
  // else the SRAT.
  func.func @phys_node_of(%pa: i64) -> i64 {
    %c12 = arith.constant 12 : i64
    %pfn = arith.shrui %pa, %c12 : i64
    %covered = func.call @covered(%pfn) : (i64) -> i1
    %n = scf.if %covered -> (i64) {
      %p = func.call @desc_ptr(%pfn) : (i64) -> !llvm.ptr
      %v = llvm.load %p atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
      %sh0 = layout.constant @DESC_NODE_SHIFT
      %m7 = arith.constant 7 : i64
      %nm64 = arith.shli %m7, %sh0 : i64
      %nm = arith.trunci %nm64 : i64 to i32
      %b = arith.andi %v, %nm : i32
      %b64 = arith.extui %b : i32 to i64
      %sh = layout.constant @DESC_NODE_SHIFT
      %r = arith.shrui %b64, %sh : i64
      scf.yield %r : i64
    } else {
      %r = llvm.call @acpi_mem_node(%pa) : (i64) -> i64
      scf.yield %r : i64
    }
    return %n : i64
  }

  func.func private @add_free_count(%node: i64, %delta: i64) {
    %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
    %cp = layout.addr %nb, @phys_node::@free : !llvm.ptr
    %v = llvm.load %cp : !llvm.ptr -> i64
    %n = arith.addi %v, %delta : i64
    llvm.store %n, %cp : i64, !llvm.ptr
    return
  }

  // Largest order a free block at pfn may reach by merging: 18, or the
  // block order of a hot region (merges never cross a hot block).
  func.func private @merge_cap(%pfn: i64) -> i64 {
    %maxo = arith.constant 18 : i64
    %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
    %maxpfn = llvm.load %mp : !llvm.ptr -> i64
    %boot = arith.cmpi ult, %pfn, %maxpfn : i64
    %r = scf.if %boot -> (i64) {
      scf.yield %maxo : i64
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      %h, %blk = func.call @hot_find(%pfn) : (i64) -> (!llvm.ptr, i64)
      %found = llvm.icmp "ne" %h, %z : !llvm.ptr
      %bo = scf.if %found -> (i64) {
        %v = layout.load %h, @phys_hot::@block_order : !llvm.ptr -> i64
        %m = arith.minui %v, %maxo : i64
        scf.yield %m : i64
      } else {
        %c0 = arith.constant 0 : i64
        scf.yield %c0 : i64
      }
      scf.yield %bo : i64
    }
    return %r : i64
  }

  // Whether the free block at pfn of `order` can merge with its buddy on
  // `node`: below the merge cap, its buddy a FREE head of the same order
  // on the same node.  One descriptor load (the buddy's order, FREE and
  // node bits compared at once; an uncovered buddy reads @desc_none, 0),
  // as Linux page_is_buddy.  Caller holds the node lock.
  func.func private @mergeable(%node: i64, %pfn: i64, %order: i64) -> i1 {
    %one = arith.constant 1 : i64
    %maxo = func.call @merge_cap(%pfn) : (i64) -> i64
    %can = arith.cmpi ult, %order, %maxo : i64
    %merge = scf.if %can -> (i1) {
      %bit = arith.shli %one, %order : i64
      %buddy = arith.xori %pfn, %bit : i64
      %p = func.call @desc_ptr(%buddy) : (i64) -> !llvm.ptr
      %d32 = llvm.load %p atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
      %d = arith.extui %d32 : i32 to i64
      // Order (bits 0-4), FREE (bit 5) and node (bits 10-12).
      %sh = layout.constant @DESC_NODE_SHIFT
      %freebit = arith.constant 32 : i64
      %low = arith.constant 63 : i64
      %m7 = arith.constant 7 : i64
      %nm = arith.shli %m7, %sh : i64
      %mask = arith.ori %low, %nm : i64
      %nb = arith.shli %node, %sh : i64
      %w0 = arith.ori %order, %freebit : i64
      %want = arith.ori %w0, %nb : i64
      %got = arith.andi %d, %mask : i64
      %ok = arith.cmpi eq, %got, %want : i64
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %merge : i1
  }

  // Migrate type of the pageblock holding pfn (MT_UNMOVABLE/MT_MOVABLE).
  func.func private @pb_type(%pfn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pbo = layout.constant @PAGEBLOCK_ORDER
    %h0 = arith.shrui %pfn, %pbo : i64
    %head = arith.shli %h0, %pbo : i64
    %p = func.call @desc_ptr(%head) : (i64) -> !llvm.ptr
    %v = llvm.load %p atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
    %v64 = arith.extui %v : i32 to i64
    %bit = layout.constant @DESC_PB_MOVABLE
    %m = arith.andi %v64, %bit : i64
    %mov = arith.cmpi ne, %m, %c0 : i64
    %r = arith.select %mov, %c1, %c0 : i64
    return %r : i64
  }

  // Free-list set of a free block at pfn: unmovable pageblocks use set
  // MT_UNMOVABLE; movable ones MT_MOVABLE in boot RAM and MT_HOT in
  // hot-added memory.
  func.func private @list_set(%pfn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = func.call @pb_type(%pfn) : (i64) -> i64
    %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
    %maxpfn = llvm.load %mp : !llvm.ptr -> i64
    %hot = arith.cmpi uge, %pfn, %maxpfn : i64
    %hs = layout.constant @MT_HOT
    %mv = arith.select %hot, %hs, %t : i64
    %unmov = arith.cmpi eq, %t, %c0 : i64
    %r = arith.select %unmov, %c0, %mv : i64
    return %r : i64
  }

  // Sets the type of every pageblock overlapping [pfn, pfn + 2^order).
  func.func private @pb_claim(%pfn: i64, %order: i64, %mt: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pbo = layout.constant @PAGEBLOCK_ORDER
    %bit = layout.constant @DESC_PB_MOVABLE
    %bit32 = arith.trunci %bit : i64 to i32
    %ones = arith.constant -1 : i32
    %nbit = arith.xori %bit32, %ones : i32
    %h0 = arith.shrui %pfn, %pbo : i64
    %first = arith.shli %h0, %pbo : i64
    %n = arith.shli %c1, %order : i64
    %end = arith.addi %pfn, %n : i64
    %step = arith.shli %c1, %pbo : i64
    %mov = arith.cmpi ne, %mt, %c0 : i64
    scf.for %q = %first to %end step %step : i64 {
      %p = func.call @desc_ptr_rw(%q) : (i64) -> !llvm.ptr
      scf.if %mov {
        %o = llvm.atomicrmw _or %p, %bit32 acq_rel : !llvm.ptr, i32
      } else {
        %o = llvm.atomicrmw _and %p, %nbit acq_rel : !llvm.ptr, i32
      }
    }
    return
  }

  // Whether pfn lies in a hot block being taken offline or retired (its
  // free blocks stay off the free lists).
  func.func private @isolated(%pfn: i64) -> i1 {
    %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
    %maxpfn = llvm.load %mp : !llvm.ptr -> i64
    %boot = arith.cmpi ult, %pfn, %maxpfn : i64
    %r = scf.if %boot -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %z = llvm.mlir.zero : !llvm.ptr
      %h, %blk = func.call @hot_find(%pfn) : (i64) -> (!llvm.ptr, i64)
      %found = llvm.icmp "ne" %h, %z : !llvm.ptr
      %iso = scf.if %found -> (i1) {
        %st = layout.load %h, @phys_hot::@state : !llvm.ptr -> !llvm.ptr
        %sp = llvm.getelementptr %st[%blk] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %sp : !llvm.ptr -> i8
        %two = arith.constant 2 : i8
        %e = arith.cmpi uge, %v, %two : i8
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %iso : i1
    }
    return %r : i1
  }

  // Inserts the free block [pfn, pfn + 2^order) at the head of the list of
  // its pageblock's type and merges buddies; returns the order of the
  // resulting block.  In an isolated hot block the result stays off the
  // lists (and out of the free count).  Caller holds the node lock.
  func.func private @free_block(%node: i64, %pfn0: i64, %order0: i64) -> i64 {
    %pages = arith.constant 1 : i64
    %iso = func.call @isolated(%pfn0) : (i64) -> i1
    scf.if %iso {
    } else {
      %cnt = arith.shli %pages, %order0 : i64
      func.call @add_free_count(%node, %cnt) : (i64, i64) -> ()
    }
    %one = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %freebit = arith.constant 32 : i64
    %c12 = arith.constant 12 : i64
    %res:2 = scf.while (%pfn = %pfn0, %order = %order0) : (i64, i64) -> (i64, i64) {
      %merge = func.call @mergeable(%node, %pfn, %order) : (i64, i64, i64) -> i1
      scf.condition(%merge) %pfn, %order : i64, i64
    } do {
    ^bb0(%pfn: i64, %order: i64):
      %bit = arith.shli %one, %order : i64
      %buddy = arith.xori %pfn, %bit : i64
      %ba = arith.shli %buddy, %c12 : i64
      %bp = llvm.inttoptr %ba : i64 to !llvm.ptr
      llvm.call @il_remove(%bp) : (!llvm.ptr) -> ()
      func.call @desc_set_locked(%buddy, %c0) : (i64, i64) -> ()
      func.call @desc_set_locked(%pfn, %c0) : (i64, i64) -> ()
      %low = arith.minui %pfn, %buddy : i64
      %no = arith.addi %order, %one : i64
      scf.yield %low, %no : i64, i64
    }
    %d = arith.ori %res#1, %freebit : i64
    func.call @desc_set_locked(%res#0, %d) : (i64, i64) -> ()
    %a = arith.shli %res#0, %c12 : i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    scf.if %iso {
      llvm.call @il_init(%p) : (!llvm.ptr) -> ()
    } else {
      %mt = func.call @list_set(%res#0) : (i64) -> i64
      %head = func.call @list_head(%node, %mt, %res#1) : (i64, i64, i64) -> !llvm.ptr
      llvm.call @il_push(%head, %p) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %res#1 : i64
  }

  // A free just produced a block of `order` (no node lock held): the
  // reporting consumer's callback, once per arming.
  func.func private @report_note(%order: i64) {
    %c0 = arith.constant 0 : i64
    %min = layout.constant @PHYS_REPORT_ORDER
    %big = arith.cmpi uge, %order, %min : i64
    scf.if %big {
      %gc = llvm.mlir.addressof @report_cb : !llvm.ptr
      %cb = llvm.load %gc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %cb, %z : !llvm.ptr
      scf.if %has {
        %ga = llvm.mlir.addressof @report_armed : !llvm.ptr
        %old = llvm.atomicrmw xchg %ga, %c0 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %was = arith.cmpi ne, %old, %c0 : i64
        scf.if %was {
          %gx = llvm.mlir.addressof @report_ctx : !llvm.ptr
          %ctx = llvm.load %gx : !llvm.ptr -> !llvm.ptr
          llvm.call %cb(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
        }
      }
    }
    return
  }

  // Smallest order >= `order` whose (node, mt) list is not empty, or 19.
  func.func private @first_order(%node: i64, %mt: i64, %order: i64) -> i64 {
    %c19 = arith.constant 19 : i64
    %one = arith.constant 1 : i64
    %found = scf.while (%o = %order) : (i64) -> i64 {
      %inr = arith.cmpi ult, %o, %c19 : i64
      %empty = scf.if %inr -> (i1) {
        %h = func.call @list_head(%node, %mt, %o) : (i64, i64, i64) -> !llvm.ptr
        %e = llvm.call @il_empty(%h) : (!llvm.ptr) -> i1
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%empty) %o : i64
    } do {
    ^bb0(%o: i64):
      %n = arith.addi %o, %one : i64
      scf.yield %n : i64
    }
    return %found : i64
  }

  // Largest order >= `order` whose (node, mt) list is not empty, or 19.
  func.func private @last_order(%node: i64, %mt: i64, %order: i64) -> i64 {
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %one = arith.constant 1 : i64
    %r:2 = scf.while (%o = %c18, %got = %c19) : (i64, i64) -> (i64, i64) {
      %open = arith.cmpi eq, %got, %c19 : i64
      %inr = arith.cmpi sge, %o, %order : i64
      %go = arith.andi %open, %inr : i1
      scf.condition(%go) %o, %got : i64, i64
    } do {
    ^bb0(%o: i64, %got: i64):
      %h = func.call @list_head(%node, %mt, %o) : (i64, i64, i64) -> !llvm.ptr
      %e = llvm.call @il_empty(%h) : (!llvm.ptr) -> i1
      %g = arith.select %e, %got, %o : i64
      %n = arith.subi %o, %one : i64
      scf.yield %n, %g : i64, i64
    }
    return %r#1 : i64
  }

  // Moves every free block of the pageblock at pb (first pfn) to the lists
  // of type mt, walking its blocks head to head.  Node lock held.
  func.func private @pb_move_free(%node: i64, %pb: i64, %mt: i64) {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %freebit = arith.constant 32 : i64
    %ordered = arith.constant 192 : i64
    %omask = arith.constant 31 : i64
    %pbo = layout.constant @PAGEBLOCK_ORDER
    %n = arith.shli %one, %pbo : i64
    %end = arith.addi %pb, %n : i64
    %r = scf.while (%q = %pb) : (i64) -> i64 {
      %more = arith.cmpi ult, %q, %end : i64
      scf.condition(%more) %q : i64
    } do {
    ^bb0(%q: i64):
      %d = func.call @phys_desc_get(%q) : (i64) -> i64
      %fb = arith.andi %d, %freebit : i64
      %isfree = arith.cmpi ne, %fb, %c0 : i64
      %o = arith.andi %d, %omask : i64
      scf.if %isfree {
        %a = arith.shli %q, %c12 : i64
        %p = llvm.inttoptr %a : i64 to !llvm.ptr
        llvm.call @il_remove(%p) : (!llvm.ptr) -> ()
        %h = func.call @list_head(%node, %mt, %o) : (i64, i64, i64) -> !llvm.ptr
        llvm.call @il_push(%h, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      // Free, allocated (LARGE) and slab heads carry their order; any
      // other page is stepped over singly.
      %hb = arith.andi %d, %ordered : i64
      %head = arith.cmpi ne, %hb, %c0 : i64
      %head2 = arith.ori %head, %isfree : i1
      %span = arith.shli %one, %o : i64
      %step = arith.select %head2, %span, %one : i64
      %nq = arith.addi %q, %step : i64
      scf.yield %nq : i64
    }
    return
  }

  // Takes a block of `order` for migrate type `mt` from `node`, splitting
  // larger blocks; returns its pfn or -1.  Own type first (smallest order),
  // else the other type's largest block, claiming pageblocks as described
  // in the header.  Caller holds the node lock.
  func.func private @take_block(%node: i64, %order: i64, %mt: i64) -> i64 {
    %c19 = arith.constant 19 : i64
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %c12 = arith.constant 12 : i64
    %freebit = arith.constant 32 : i64
    %pbo = layout.constant @PAGEBLOCK_ORDER
    // Sets in preference order: a movable request takes the hot set, then
    // boot movable, then (fallback) unmovable; an unmovable request takes
    // the unmovable set, then (fallback) boot movable, then hot.
    %hotset = layout.constant @MT_HOT
    %ismov = arith.cmpi ne, %mt, %c0 : i64
    %s1 = arith.select %ismov, %hotset, %c0 : i64
    %s2 = layout.constant @MT_MOVABLE
    %s3 = arith.select %ismov, %c0, %hotset : i64
    %o1 = func.call @first_order(%node, %s1, %order) : (i64, i64, i64) -> i64
    %h1 = arith.cmpi ult, %o1, %c19 : i64
    %fo:2 = scf.if %h1 -> (i64, i64) {
      scf.yield %o1, %s1 : i64, i64
    } else {
      // Movable: boot movable is its own type (smallest first);
      // unmovable: a fallback (largest first).
      %o2s = func.call @first_order(%node, %s2, %order) : (i64, i64, i64) -> i64
      %o2l = func.call @last_order(%node, %s2, %order) : (i64, i64, i64) -> i64
      %o2 = arith.select %ismov, %o2s, %o2l : i64
      %h2 = arith.cmpi ult, %o2, %c19 : i64
      %r2:2 = scf.if %h2 -> (i64, i64) {
        scf.yield %o2, %s2 : i64, i64
      } else {
        %o3 = func.call @last_order(%node, %s3, %order) : (i64, i64, i64) -> i64
        scf.yield %o3, %s3 : i64, i64
      }
      scf.yield %r2#0, %r2#1 : i64, i64
    }
    %none = arith.cmpi uge, %fo#0, %c19 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %neg : i64
    } else {
      %h = func.call @list_head(%node, %fo#1, %fo#0) : (i64, i64, i64) -> !llvm.ptr
      %blk = llvm.call @il_pop(%h) : (!llvm.ptr) -> !llvm.ptr
      %a = llvm.ptrtoint %blk : !llvm.ptr to i64
      %pfn = arith.shrui %a, %c12 : i64
      func.call @desc_set_locked(%pfn, %c0) : (i64, i64) -> ()
      // A whole pageblock or more becomes this type; an unmovable
      // fallback into a smaller piece claims its pageblock.
      %whole = arith.cmpi uge, %fo#0, %pbo : i64
      %fromunmov = arith.cmpi eq, %fo#1, %c0 : i64
      %wantunmov = arith.cmpi eq, %mt, %c0 : i64
      %fell = arith.cmpi ne, %fromunmov, %wantunmov : i1
      %unmov = arith.cmpi eq, %mt, %c0 : i64
      %steal0 = arith.andi %fell, %unmov : i1
      scf.if %whole {
        func.call @pb_claim(%pfn, %fo#0, %mt) : (i64, i64, i64) -> ()
      } else {
        scf.if %steal0 {
          %pb0 = arith.shrui %pfn, %pbo : i64
          %pb = arith.shli %pb0, %pbo : i64
          func.call @pb_claim(%pb, %pbo, %mt) : (i64, i64, i64) -> ()
          func.call @pb_move_free(%node, %pb, %mt) : (i64, i64, i64) -> ()
        }
      }
      // Split down, returning the upper halves to their pageblocks' lists.
      %last = scf.while (%o = %fo#0) : (i64) -> i64 {
        %more = arith.cmpi ugt, %o, %order : i64
        scf.condition(%more) %o : i64
      } do {
      ^bb0(%o: i64):
        %lo = arith.subi %o, %one : i64
        %half = arith.shli %one, %lo : i64
        %hp = arith.addi %pfn, %half : i64
        %d = arith.ori %lo, %freebit : i64
        func.call @desc_set_locked(%hp, %d) : (i64, i64) -> ()
        %hmt = func.call @list_set(%hp) : (i64) -> i64
        %hh = func.call @list_head(%node, %hmt, %lo) : (i64, i64, i64) -> !llvm.ptr
        %ha = arith.shli %hp, %c12 : i64
        %hptr = llvm.inttoptr %ha : i64 to !llvm.ptr
        llvm.call @il_push(%hh, %hptr) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %lo : i64
      }
      %pages = arith.shli %one, %order : i64
      %negp = arith.subi %c0, %pages : i64
      func.call @add_free_count(%node, %negp) : (i64, i64) -> ()
      scf.yield %pfn : i64
    }
    return %r : i64
  }

  // A block of 2^order pages of migrate type mt from the first node, in
  // order from `node`, that has one; its pfn or -1.
  func.func private @take_any(%order: i64, %node: i64, %mt: i64) -> i64 {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %nn0 = llvm.load %ng : !llvm.ptr -> i64
    %one = arith.constant 1 : i64
    %nn = arith.maxui %nn0, %one : i64
    %c0 = arith.constant 0 : i64
    %neg = arith.constant -1 : i64
    %pfn = scf.for %k = %c0 to %nn step %one iter_args(%got = %neg) -> (i64) : i64 {
      %have = arith.cmpi ne, %got, %neg : i64
      %r = scf.if %have -> (i64) {
        scf.yield %got : i64
      } else {
        %s = arith.addi %node, %k : i64
        %n = arith.remui %s, %nn : i64
        %nb = func.call @node_base(%n) : (i64) -> !llvm.ptr
        %fl = native.irq_save
        %lk = layout.addr %nb, @phys_node::@lock : !llvm.ptr
        llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
        %p = func.call @take_block(%n, %order, %mt) : (i64, i64, i64) -> i64
        llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
        native.irq_restore %fl
        scf.yield %p : i64
      }
      scf.yield %r : i64
    }
    return %pfn : i64
  }

  // Allocates 2^order contiguous pages of migrate type mt, preferring
  // `node`; the head descriptor becomes `desc`.  Null when out of memory.
  // Every node empty while deferred chunks are pending: grows by one
  // (phys_grow) and retries, until one fits or none is left.
  func.func private @alloc_mt(%order: i64, %node: i64, %mt: i64, %desc: i64) -> !llvm.ptr {
    %neg = arith.constant -1 : i64
    %pfn = func.call @take_any(%order, %node, %mt) : (i64, i64, i64) -> i64
    %pfn2 = scf.while (%got = %pfn) : (i64) -> i64 {
      %miss = arith.cmpi eq, %got, %neg : i64
      %grew = scf.if %miss -> (i1) {
        %g = func.call @phys_grow(%node) : (i64) -> i1
        scf.yield %g : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%grew) %got : i64
    } do {
    ^bb0(%got: i64):
      %p = func.call @take_any(%order, %node, %mt) : (i64, i64, i64) -> i64
      scf.yield %p : i64
    }
    %fail = arith.cmpi eq, %pfn2, %neg : i64
    %res = scf.if %fail -> (!llvm.ptr) {
      %z = llvm.mlir.zero : !llvm.ptr
      scf.yield %z : !llvm.ptr
    } else {
      func.call @phys_desc_set(%pfn2, %desc) : (i64, i64) -> ()
      %tailbit = layout.constant @DESC_TAIL
      %tail = arith.ori %order, %tailbit : i64
      func.call @tails_set(%pfn2, %order, %tail) : (i64, i64, i64) -> ()
      %c12 = arith.constant 12 : i64
      %a = arith.shli %pfn2, %c12 : i64
      %p = llvm.inttoptr %a : i64 to !llvm.ptr
      scf.yield %p : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  // Allocates 2^order contiguous unmovable pages, preferring `node`; null
  // when out of memory.  The head descriptor records LARGE|order.
  func.func @phys_alloc(%order: i64, %node: i64) -> !llvm.ptr {
    %large = arith.constant 64 : i64
    %d = arith.ori %order, %large : i64
    %mt = layout.constant @MT_UNMOVABLE
    %p = func.call @alloc_mt(%order, %node, %mt, %d) : (i64, i64, i64, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Allocates 2^order contiguous movable pages owned by relocator `owner`
  // (phys_relocator_register), preferring `node`; null when out of memory.
  // phys_offline may move the block through the owner's relocator.
  func.func @phys_alloc_movable(%order: i64, %node: i64, %owner: i64) -> !llvm.ptr {
    %large = arith.constant 64 : i64
    %mv = layout.constant @DESC_MOVABLE
    %sh = layout.constant @DESC_OWNER_SHIFT
    %ow = arith.shli %owner, %sh : i64
    %d0 = arith.ori %order, %large : i64
    %d1 = arith.ori %d0, %mv : i64
    %d = arith.ori %d1, %ow : i64
    %mt = layout.constant @MT_MOVABLE
    %p = func.call @alloc_mt(%order, %node, %mt, %d) : (i64, i64, i64, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Takes up to n unmovable blocks of 2^order pages from `node` under one
  // lock acquisition (per-CPU page and kernel-stack caches refill in
  // batches, Linux's rmqueue_bulk); returns how many were stored to out[].
  // Each head descriptor records LARGE|order, as phys_alloc's.
  func.func @phys_alloc_batch(%node: i64, %order: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
    %fl = native.irq_save
    %lk = layout.addr %nb, @phys_node::@lock : !llvm.ptr
    llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %neg = arith.constant -1 : i64
    %large = arith.constant 64 : i64
    %mt = layout.constant @MT_UNMOVABLE
    %got = scf.while (%k = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %k, %n : i64
      %ok = scf.if %more -> (i1) {
        %pfn = func.call @take_block(%node, %order, %mt) : (i64, i64, i64) -> i64
        %has = arith.cmpi ne, %pfn, %neg : i64
        scf.if %has {
          %d = arith.ori %order, %large : i64
          func.call @desc_set_locked(%pfn, %d) : (i64, i64) -> ()
          %a = arith.shli %pfn, %c12 : i64
          %p = llvm.inttoptr %a : i64 to !llvm.ptr
          %slot = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %p, %slot : !llvm.ptr, !llvm.ptr
        }
        scf.yield %has : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%ok) %k : i64
    } do {
    ^bb0(%k: i64):
      %n2 = arith.addi %k, %c1 : i64
      scf.yield %n2 : i64
    }
    llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
    native.irq_restore %fl
    // Tails outside the lock: the blocks are the caller's now.
    %multi = arith.cmpi ne, %order, %c0 : i64
    scf.if %multi {
      %tailbit = layout.constant @DESC_TAIL
      %tail = arith.ori %order, %tailbit : i64
      scf.for %k = %c0 to %got step %c1 : i64 {
        %slot = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %a = llvm.ptrtoint %p : !llvm.ptr to i64
        %pfn = arith.shrui %a, %c12 : i64
        func.call @tails_set(%pfn, %order, %tail) : (i64, i64, i64) -> ()
      }
    }
    return %got : i64
  }

  // Returns n order-0 pages (all on `node`) under one lock acquisition.
  func.func @phys_free_batch(%node: i64, %pages: !llvm.ptr, %n: i64) {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
    %fl = native.irq_save
    %lk = layout.addr %nb, @phys_node::@lock : !llvm.ptr
    llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %top = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %slot = llvm.getelementptr %pages[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %a = llvm.ptrtoint %p : !llvm.ptr to i64
      %pfn = arith.shrui %a, %c12 : i64
      %o = func.call @free_block(%node, %pfn, %c0) : (i64, i64, i64) -> i64
      %m = arith.maxui %acc, %o : i64
      scf.yield %m : i64
    }
    llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
    native.irq_restore %fl
    func.call @report_note(%top) : (i64) -> ()
    return
  }

  // Frees a block returned by phys_alloc (order taken from its descriptor).
  func.func @phys_free(%p: !llvm.ptr) {
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %c12 = arith.constant 12 : i64
    %pfn = arith.shrui %a, %c12 : i64
    %d = func.call @phys_desc_get(%pfn) : (i64) -> i64
    %omask = arith.constant 31 : i64
    %order = arith.andi %d, %omask : i64
    func.call @phys_free_order(%p, %order) : (!llvm.ptr, i64) -> ()
    return
  }

  // Blocks a translated device may still reach (desc bit 8, set by the DMA
  // mapping cache) go through dma_page_release first, which revokes the
  // mappings and, under lazy invalidation, takes ownership of the block until
  // the IOTLB flush completes (returns true; it frees the block afterwards).
  func.func @phys_free_order(%p: !llvm.ptr, %order: i64) {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %c12 = arith.constant 12 : i64
    %pfn = arith.shrui %a, %c12 : i64
    %d = func.call @phys_desc_get(%pfn) : (i64) -> i64
    %c0f = arith.constant 0 : i64
    %large = arith.constant 64 : i64
    %dmabit = arith.constant 320 : i64
    %dm = arith.andi %d, %dmabit : i64
    %mapped = arith.cmpi eq, %dm, %dmabit : i64
    %taken = scf.if %mapped -> (i1) {
      %t = llvm.call @dma_page_release(%p, %order) : (!llvm.ptr, i64) -> i1
      scf.yield %t : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %release = arith.constant true
    %mine = arith.xori %taken, %release : i1
    scf.if %mine {
      // A LARGE block's tails go back to 0 (free pages carry no descriptor
      // but their head's) before the node lock is taken.
      %lg = arith.andi %d, %large : i64
      %islg = arith.cmpi ne, %lg, %c0f : i64
      scf.if %islg {
        func.call @tails_set(%pfn, %order, %c0f) : (i64, i64, i64) -> ()
      }
      %node = func.call @phys_node_of(%a) : (i64) -> i64
      %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
      %fl = native.irq_save
      %lk = layout.addr %nb, @phys_node::@lock : !llvm.ptr
      llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      %o = func.call @free_block(%node, %pfn, %order) : (i64, i64, i64) -> i64
      llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      native.irq_restore %fl
      func.call @report_note(%o) : (i64) -> ()
    }
    return
  }


  //===-- free page reporting -------------------------------------------===//

  // Registers the reporting consumer (one; a later call replaces it) and
  // arms its callback.
  func.func @phys_report_register(%cb: !llvm.ptr, %ctx: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %gx = llvm.mlir.addressof @report_ctx : !llvm.ptr
    llvm.store %ctx, %gx : !llvm.ptr, !llvm.ptr
    %ga = llvm.mlir.addressof @report_armed : !llvm.ptr
    llvm.store %c1, %ga atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %gc = llvm.mlir.addressof @report_cb : !llvm.ptr
    llvm.store %cb, %gc atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    return
  }

  // Isolates up to max free blocks of order >= PHYS_REPORT_ORDER, largest
  // orders first, into out (@sg[max]: physical address, bytes); `all`
  // also takes blocks already REPORTED (free page hinting), otherwise each
  // list's scan stops at its first reported block.  Re-arms the callback
  // first, so a block freed during or after the scan is notified.  Returns
  // how many were taken; they count as allocated until phys_report_put.
  func.func @phys_report_take(%out: !llvm.ptr, %max: i64, %all: i1) -> i64 {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c18 = arith.constant 18 : i64
    %large = arith.constant 64 : i64
    %repbit = arith.constant 8192 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %min = layout.constant @PHYS_REPORT_ORDER
    %ga = llvm.mlir.addressof @report_armed : !llvm.ptr
    llvm.store %c1, %ga atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %ng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %nn0 = llvm.load %ng : !llvm.ptr -> i64
    %nn = arith.maxui %nn0, %c1 : i64
    %norders = arith.subi %c18, %min : i64
    %span = arith.addi %norders, %c1 : i64
    %esz = layout.size @sg
    %total = scf.for %node = %c0 to %nn step %c1 iter_args(%n0 = %c0) -> (i64) : i64 {
      %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
      %fl = native.irq_save
      %lk = layout.addr %nb, @phys_node::@lock : !llvm.ptr
      llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      // Every list of both migrate types, largest orders first.
      %mtc = layout.constant @MT_COUNT
      %lists = arith.muli %span, %mtc : i64
      %nn1 = scf.for %i = %c0 to %lists step %c1 iter_args(%n1 = %n0) -> (i64) : i64 {
        %mt = arith.divui %i, %span : i64
        %oi = arith.remui %i, %span : i64
        %order = arith.subi %c18, %oi : i64
        %h = func.call @list_head(%node, %mt, %order) : (i64, i64, i64) -> !llvm.ptr
        %pages = arith.shli %c1, %order : i64
        %negp = arith.subi %c0, %pages : i64
        %bytes = arith.shli %pages, %c12 : i64
        %d = arith.ori %order, %large : i64
        %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
        %fin:2 = scf.while (%p = %first, %k = %n1) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
          %some = llvm.icmp "ne" %p, %z : !llvm.ptr
          %room = arith.cmpi ult, %k, %max : i64
          %go0 = arith.andi %some, %room : i1
          %go = scf.if %go0 -> (i1) {
            %a = llvm.ptrtoint %p : !llvm.ptr to i64
            %pfn = arith.shrui %a, %c12 : i64
            %dd = func.call @phys_desc_get(%pfn) : (i64) -> i64
            %rb = arith.andi %dd, %repbit : i64
            %rep = arith.cmpi ne, %rb, %c0 : i64
            %fresh = arith.xori %rep, %true : i1
            %take = arith.ori %fresh, %all : i1
            scf.yield %take : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%go) %p, %k : !llvm.ptr, i64
        } do {
        ^bb0(%p: !llvm.ptr, %k: i64):
          %next = llvm.call @il_next(%h, %p) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
          llvm.call @il_remove(%p) : (!llvm.ptr) -> ()
          %a = llvm.ptrtoint %p : !llvm.ptr to i64
          %pfn = arith.shrui %a, %c12 : i64
          func.call @phys_desc_set(%pfn, %d) : (i64, i64) -> ()
          func.call @add_free_count(%node, %negp) : (i64, i64) -> ()
          %o = arith.muli %k, %esz : i64
          %e = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %a, %e, @sg::@addr : i64, !llvm.ptr
          layout.store %bytes, %e, @sg::@len : i64, !llvm.ptr
          %k1 = arith.addi %k, %c1 : i64
          scf.yield %next, %k1 : !llvm.ptr, i64
        }
        scf.yield %fin#1 : i64
      }
      llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      native.irq_restore %fl
      scf.yield %nn1 : i64
    }
    return %total : i64
  }

  // Returns n blocks taken by phys_report_take (sg as filled there).
  // `reported`: the host discarded them; a block that cannot merge goes to
  // its list's tail marked REPORTED, otherwise it merges unreported.
  func.func @phys_report_put(%sg: !llvm.ptr, %n: i64, %reported: i1) {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %freebit = arith.constant 32 : i64
    %repbit = arith.constant 8192 : i64
    %true = arith.constant true
    %esz = layout.size @sg
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %esz : i64
      %e = llvm.getelementptr %sg[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a = layout.load %e, @sg::@addr : !llvm.ptr -> i64
      %len = layout.load %e, @sg::@len : !llvm.ptr -> i64
      %pages = arith.shrui %len, %c12 : i64
      %order = "llvm.intr.cttz"(%pages) <{is_zero_poison = true}> : (i64) -> i64
      %pfn = arith.shrui %a, %c12 : i64
      %node = func.call @phys_node_of(%a) : (i64) -> i64
      %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
      %fl = native.irq_save
      %lk = layout.addr %nb, @phys_node::@lock : !llvm.ptr
      llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      %m = func.call @mergeable(%node, %pfn, %order) : (i64, i64, i64) -> i1
      %alone = arith.xori %m, %true : i1
      // A hot block taken offline or retired while the host had the block
      // keeps it off the lists (free_block): only a block of live memory
      // goes back marked.
      %iso = func.call @isolated(%pfn) : (i64) -> i1
      %live = arith.xori %iso, %true : i1
      %mark0 = arith.andi %reported, %alone : i1
      %mark = arith.andi %mark0, %live : i1
      scf.if %mark {
        %d0 = arith.ori %order, %freebit : i64
        %d = arith.ori %d0, %repbit : i64
        func.call @desc_set_locked(%pfn, %d) : (i64, i64) -> ()
        %mt = func.call @list_set(%pfn) : (i64) -> i64
        %h = func.call @list_head(%node, %mt, %order) : (i64, i64, i64) -> !llvm.ptr
        %p = llvm.inttoptr %a : i64 to !llvm.ptr
        llvm.call @il_push_back(%h, %p) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @add_free_count(%node, %pages) : (i64, i64) -> ()
      } else {
        %fo = func.call @free_block(%node, %pfn, %order) : (i64, i64, i64) -> i64
      }
      llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      native.irq_restore %fl
    }
    return
  }

  //===-- relocators and hot-added memory --------------------------------===//

  // Registers a batch relocator for movable allocations (@phys_reloc:
  // prepare, commit, done; guest/layout/mm.mlir); returns its id (1..7) or
  // -ENOSPC.
  func.func @phys_relocator_register(%fn: !llvm.ptr, %commit: !llvm.ptr, %done: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @PHYS_RELOCATORS
    %lk = llvm.mlir.addressof @reloc_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %g = llvm.mlir.addressof @relocs : !llvm.ptr
    %sz = layout.size @phys_reloc
    %id = scf.for %i = %c1 to %n step %c1 iter_args(%acc = %enospc) -> (i64) : i64 {
      %o = arith.muli %i, %sz : i64
      %r = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %f = layout.load %r, @phys_reloc::@prepare : !llvm.ptr -> !llvm.ptr
      %empty = llvm.icmp "eq" %f, %z : !llvm.ptr
      %first = arith.cmpi slt, %acc, %c1 : i64
      %take = arith.andi %empty, %first : i1
      scf.if %take {
        layout.store %ctx, %r, @phys_reloc::@ctx : !llvm.ptr, !llvm.ptr
        layout.store %commit, %r, @phys_reloc::@commit : !llvm.ptr, !llvm.ptr
        layout.store %done, %r, @phys_reloc::@done : !llvm.ptr, !llvm.ptr
        layout.store %fn, %r, @phys_reloc::@prepare atomic release : !llvm.ptr, !llvm.ptr
      }
      %v = arith.select %take, %i, %acc : i64
      scf.yield %v : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %id : i64
  }

  // Registers the hot-added region [base, base + size) of blocks of
  // block_size bytes (a power of two of at least one pageblock; base and
  // size multiples of it) on `node`, above the boot RAM.  Every block
  // starts offline.  Returns 0, -EINVAL, -ENOSPC (4 regions) or -ENOMEM.
  func.func @phys_hot_add(%base: i64, %size: i64, %block_size: i64, %node: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pbo = layout.constant @PAGEBLOCK_ORDER
    %pbb0 = arith.shli %c1, %pbo : i64
    %pbb = arith.shli %pbb0, %c12 : i64
    %bm = arith.subi %block_size, %c1 : i64
    %pow0 = arith.andi %block_size, %bm : i64
    %pow = arith.cmpi eq, %pow0, %c0 : i64
    %big = arith.cmpi uge, %block_size, %pbb : i64
    %ba = arith.andi %base, %bm : i64
    %sa = arith.andi %size, %bm : i64
    %bal = arith.cmpi eq, %ba, %c0 : i64
    %sal = arith.cmpi eq, %sa, %c0 : i64
    %nz = arith.cmpi ne, %size, %c0 : i64
    %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
    %maxpfn = llvm.load %mp : !llvm.ptr -> i64
    %top = arith.shli %maxpfn, %c12 : i64
    %above = arith.cmpi uge, %base, %top : i64
    %v0 = arith.andi %pow, %big : i1
    %v1 = arith.andi %v0, %bal : i1
    %v2 = arith.andi %v1, %sal : i1
    %v3 = arith.andi %v2, %nz : i1
    %valid = arith.andi %v3, %above : i1
    %r = scf.if %valid -> (i64) {
      %nblocks = arith.divui %size, %block_size : i64
      %pbytes = arith.shli %nblocks, %c3 : i64
      %descs = llvm.call @alloc_zeroed(%pbytes) : (i64) -> !llvm.ptr
      %state = llvm.call @alloc_zeroed(%nblocks) : (i64) -> !llvm.ptr
      %d0 = llvm.icmp "eq" %descs, %z : !llvm.ptr
      %s0 = llvm.icmp "eq" %state, %z : !llvm.ptr
      %oom = arith.ori %d0, %s0 : i1
      %rr = scf.if %oom -> (i64) {
        scf.yield %enomem : i64
      } else {
        %lk = llvm.mlir.addressof @hot_lock : !llvm.ptr
        %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %n = layout.constant @PHYS_HOT_REGIONS
        %slot = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (!llvm.ptr) : i64 {
          %h = func.call @hot_slot(%i) : (i64) -> !llvm.ptr
          %np = layout.load %h, @phys_hot::@npages : !llvm.ptr -> i64
          %free = arith.cmpi eq, %np, %c0 : i64
          %none = llvm.icmp "eq" %acc, %z : !llvm.ptr
          %take = arith.andi %free, %none : i1
          %v = arith.select %take, %h, %acc : !llvm.ptr
          scf.yield %v : !llvm.ptr
        }
        %full = llvm.icmp "eq" %slot, %z : !llvm.ptr
        %r3 = scf.if %full -> (i64) {
          scf.yield %enospc : i64
        } else {
          %bpages = arith.shrui %block_size, %c12 : i64
          %bo = math.cttz %bpages : i64
          %bpfn = arith.shrui %base, %c12 : i64
          %npages = arith.shrui %size, %c12 : i64
          layout.store %bpfn, %slot, @phys_hot::@base_pfn : i64, !llvm.ptr
          layout.store %bo, %slot, @phys_hot::@block_order : i64, !llvm.ptr
          layout.store %node, %slot, @phys_hot::@node : i64, !llvm.ptr
          layout.store %descs, %slot, @phys_hot::@descs : !llvm.ptr, !llvm.ptr
          layout.store %state, %slot, @phys_hot::@state : !llvm.ptr, !llvm.ptr
          layout.store %npages, %slot, @phys_hot::@npages atomic release : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
        scf.yield %r3 : i64
      }
      %kept = arith.cmpi eq, %rr, %c0 : i64
      scf.if %kept {
      } else {
        llvm.call @free(%descs) : (!llvm.ptr) -> ()
        llvm.call @free(%state) : (!llvm.ptr) -> ()
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Unregisters the hot-added region starting at base, every block of it
  // offline, and releases its slot: 0, -EINVAL (no region starts at base)
  // or -EBUSY (a block is online, being taken offline or retired).
  // O(blocks).
  func.func @phys_hot_remove(%base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %z8 = arith.constant 0 : i8
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %bpfn = arith.shrui %base, %c12 : i64
    %lk = llvm.mlir.addressof @hot_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %n = layout.constant @PHYS_HOT_REGIONS
    %h = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (!llvm.ptr) : i64 {
      %s = func.call @hot_slot(%i) : (i64) -> !llvm.ptr
      %np = layout.load %s, @phys_hot::@npages : !llvm.ptr -> i64
      %b = layout.load %s, @phys_hot::@base_pfn : !llvm.ptr -> i64
      %used = arith.cmpi ne, %np, %c0 : i64
      %same = arith.cmpi eq, %b, %bpfn : i64
      %hit = arith.andi %used, %same : i1
      %v = arith.select %hit, %s, %acc : !llvm.ptr
      scf.yield %v : !llvm.ptr
    }
    %none = llvm.icmp "eq" %h, %z : !llvm.ptr
    %r:3 = scf.if %none -> (i64, !llvm.ptr, !llvm.ptr) {
      scf.yield %einval, %z, %z : i64, !llvm.ptr, !llvm.ptr
    } else {
      %np = layout.load %h, @phys_hot::@npages : !llvm.ptr -> i64
      %bo = layout.load %h, @phys_hot::@block_order : !llvm.ptr -> i64
      %nb = arith.shrui %np, %bo : i64
      %st = layout.load %h, @phys_hot::@state : !llvm.ptr -> !llvm.ptr
      %ds = layout.load %h, @phys_hot::@descs : !llvm.ptr -> !llvm.ptr
      %off = scf.for %b = %c0 to %nb step %c1 iter_args(%acc = %c1) -> (i64) : i64 {
        %sp = llvm.getelementptr %st[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %sv = llvm.load %sp : !llvm.ptr -> i8
        %o = arith.cmpi eq, %sv, %z8 : i8
        %a = arith.select %o, %acc, %c0 : i64
        scf.yield %a : i64
      }
      %all = arith.cmpi ne, %off, %c0 : i64
      %rr:3 = scf.if %all -> (i64, !llvm.ptr, !llvm.ptr) {
        layout.store %c0, %h, @phys_hot::@npages atomic release : i64, !llvm.ptr
        layout.store %z, %h, @phys_hot::@descs : !llvm.ptr, !llvm.ptr
        layout.store %z, %h, @phys_hot::@state : !llvm.ptr, !llvm.ptr
        scf.yield %c0, %ds, %st : i64, !llvm.ptr, !llvm.ptr
      } else {
        scf.yield %ebusy, %z, %z : i64, !llvm.ptr, !llvm.ptr
      }
      scf.yield %rr#0, %rr#1, %rr#2 : i64, !llvm.ptr, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%r#1) : (!llvm.ptr) -> ()
    llvm.call @free(%r#2) : (!llvm.ptr) -> ()
    return %r#0 : i64
  }

  // (region, block index, first pfn, pages) of the hot block starting at
  // pa, or region null when pa starts no hot block.
  func.func private @hot_block(%pa: i64) -> (!llvm.ptr, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pfn = arith.shrui %pa, %c12 : i64
    %h, %blk = func.call @hot_find(%pfn) : (i64) -> (!llvm.ptr, i64)
    %found = llvm.icmp "ne" %h, %z : !llvm.ptr
    %r:4 = scf.if %found -> (!llvm.ptr, i64, i64, i64) {
      %base = layout.load %h, @phys_hot::@base_pfn : !llvm.ptr -> i64
      %bo = layout.load %h, @phys_hot::@block_order : !llvm.ptr -> i64
      %off = arith.shli %blk, %bo : i64
      %p0 = arith.addi %base, %off : i64
      %pages = arith.shli %c1, %bo : i64
      %start = arith.cmpi eq, %p0, %pfn : i64
      %hh = arith.select %start, %h, %z : !llvm.ptr
      scf.yield %hh, %blk, %p0, %pages : !llvm.ptr, i64, i64, i64
    } else {
      scf.yield %z, %c0, %c0, %c0 : !llvm.ptr, i64, i64, i64
    }
    return %r#0, %r#1, %r#2, %r#3 : !llvm.ptr, i64, i64, i64
  }

  func.func private @block_state(%h: !llvm.ptr, %blk: i64) -> !llvm.ptr {
    %st = layout.load %h, @phys_hot::@state : !llvm.ptr -> !llvm.ptr
    %sp = llvm.getelementptr %st[%blk] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %sp : !llvm.ptr
  }

  // Gives the offline hot block starting at pa to the allocator: a
  // descriptor array (node bits, every pageblock MOVABLE), then its pages
  // to the free lists.  Returns 0, -EINVAL (no offline block starts at pa)
  // or -ENOMEM.
  func.func @phys_online(%pa: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %h, %blk, %pfn0, %pages = func.call @hot_block(%pa) : (i64) -> (!llvm.ptr, i64, i64, i64)
    %found = llvm.icmp "ne" %h, %z : !llvm.ptr
    %r = scf.if %found -> (i64) {
      %sp = func.call @block_state(%h, %blk) : (!llvm.ptr, i64) -> !llvm.ptr
      %st = llvm.load %sp : !llvm.ptr -> i8
      %z8 = arith.constant 0 : i8
      %off = arith.cmpi eq, %st, %z8 : i8
      %rr = scf.if %off -> (i64) {
        %bytes = arith.muli %pages, %c4 : i64
        %arr = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
        %oom = llvm.icmp "eq" %arr, %z : !llvm.ptr
        %r3 = scf.if %oom -> (i64) {
          scf.yield %enomem : i64
        } else {
          %node = layout.load %h, @phys_hot::@node : !llvm.ptr -> i64
          %sh = layout.constant @DESC_NODE_SHIFT
          %nb0 = arith.shli %node, %sh : i64
          %pbm = layout.constant @DESC_PB_MOVABLE
          %pbo = layout.constant @PAGEBLOCK_ORDER
          %pbp = arith.shli %c1, %pbo : i64
          %pbmask = arith.subi %pbp, %c1 : i64
          scf.for %k = %c0 to %pages step %c1 : i64 {
            %low = arith.andi %k, %pbmask : i64
            %isfirst = arith.cmpi eq, %low, %c0 : i64
            %withpb = arith.ori %nb0, %pbm : i64
            %v = arith.select %isfirst, %withpb, %nb0 : i64
            %v32 = arith.trunci %v : i64 to i32
            %e = llvm.getelementptr %arr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            llvm.store %v32, %e : i32, !llvm.ptr
          }
          %ds = layout.load %h, @phys_hot::@descs : !llvm.ptr -> !llvm.ptr
          %dp = llvm.getelementptr %ds[%blk] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %arr, %dp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          %lksz = layout.size @mcs_node
          %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
          %fl = native.irq_save
          %lk = layout.addr %nb, @phys_node::@lock : !llvm.ptr
          llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
          %one8 = arith.constant 1 : i8
          llvm.store %one8, %sp : i8, !llvm.ptr
          %end = arith.addi %pfn0, %pages : i64
          func.call @add_run(%node, %pfn0, %end) : (i64, i64, i64) -> ()
          llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
          native.irq_restore %fl
          %mg = llvm.mlir.addressof @managed_pages : !llvm.ptr
          %o = llvm.atomicrmw add %mg, %pages monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          scf.yield %c0 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Walks the block [pfn0, end) head to head: (an unmovable allocation or
  // unknown page is present, movable allocations, free pages).  Node lock
  // held.
  func.func private @scan_block(%pfn0: i64, %end: i64) -> (i1, i64, i64) {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %freebit = arith.constant 32 : i64
    %large = arith.constant 64 : i64
    %omask = arith.constant 31 : i64
    %mv = layout.constant @DESC_MOVABLE
    %false = arith.constant false
    %r:4 = scf.while (%q = %pfn0, %busy = %false, %nm = %c0, %nf = %c0) : (i64, i1, i64, i64) -> (i64, i1, i64, i64) {
      %more = arith.cmpi ult, %q, %end : i64
      scf.condition(%more) %q, %busy, %nm, %nf : i64, i1, i64, i64
    } do {
    ^bb0(%q: i64, %busy: i1, %nm: i64, %nf: i64):
      %d = func.call @phys_desc_get(%q) : (i64) -> i64
      %o = arith.andi %d, %omask : i64
      %span = arith.shli %one, %o : i64
      %fb = arith.andi %d, %freebit : i64
      %isfree = arith.cmpi ne, %fb, %c0 : i64
      %lb = arith.andi %d, %large : i64
      %islarge = arith.cmpi ne, %lb, %c0 : i64
      %mb = arith.andi %d, %mv : i64
      %ismov = arith.cmpi ne, %mb, %c0 : i64
      %movable = arith.andi %islarge, %ismov : i1
      %known = arith.ori %isfree, %movable : i1
      %true = arith.constant true
      %unknown = arith.xori %known, %true : i1
      %busy1 = arith.ori %busy, %unknown : i1
      %nm1 = arith.addi %nm, %one : i64
      %nm2 = arith.select %movable, %nm1, %nm : i64
      %nf1 = arith.addi %nf, %span : i64
      %nf2 = arith.select %isfree, %nf1, %nf : i64
      %step = arith.select %known, %span, %one : i64
      %nq = arith.addi %q, %step : i64
      scf.yield %nq, %busy1, %nm2, %nf2 : i64, i1, i64, i64
    }
    return %r#1, %r#2, %r#3 : i1, i64, i64
  }

  // Takes (isolate) or returns (unisolate) every free block of [pfn0, end)
  // off or onto the free lists.  Node lock held.
  func.func private @block_lists(%node: i64, %pfn0: i64, %end: i64, %take: i1) {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %freebit = arith.constant 32 : i64
    %omask = arith.constant 31 : i64
    %large = arith.constant 64 : i64
    %r = scf.while (%q = %pfn0) : (i64) -> i64 {
      %more = arith.cmpi ult, %q, %end : i64
      scf.condition(%more) %q : i64
    } do {
    ^bb0(%q: i64):
      %d = func.call @phys_desc_get(%q) : (i64) -> i64
      %o = arith.andi %d, %omask : i64
      %span = arith.shli %one, %o : i64
      %fb = arith.andi %d, %freebit : i64
      %isfree = arith.cmpi ne, %fb, %c0 : i64
      %lb = arith.andi %d, %large : i64
      %islarge = arith.cmpi ne, %lb, %c0 : i64
      %head = arith.ori %isfree, %islarge : i1
      scf.if %isfree {
        %a = arith.shli %q, %c12 : i64
        %p = llvm.inttoptr %a : i64 to !llvm.ptr
        llvm.call @il_remove(%p) : (!llvm.ptr) -> ()
        %neg = arith.subi %c0, %span : i64
        scf.if %take {
          func.call @add_free_count(%node, %neg) : (i64, i64) -> ()
        } else {
          %mt = func.call @list_set(%q) : (i64) -> i64
          %h = func.call @list_head(%node, %mt, %o) : (i64, i64, i64) -> !llvm.ptr
          llvm.call @il_push(%h, %p) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @add_free_count(%node, %span) : (i64, i64) -> ()
        }
      }
      %step = arith.select %head, %span, %one : i64
      %nq = arith.addi %q, %step : i64
      scf.yield %nq : i64
    }
    return
  }

  // Movable allocation heads of owner `owner` in the isolated block [pfn0,
  // end), in address order, into pfns[] / orders[] (null: count only);
  // returns how many.  Node lock not needed: the block is isolated.
  func.func private @movable_heads(%pfn0: i64, %end: i64, %owner: i64, %pfns: !llvm.ptr, %orders: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %large = arith.constant 64 : i64
    %freebit = arith.constant 32 : i64
    %omask = arith.constant 31 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %mv = layout.constant @DESC_MOVABLE
    %osh = layout.constant @DESC_OWNER_SHIFT
    %store = llvm.icmp "ne" %pfns, %z : !llvm.ptr
    %r:2 = scf.while (%q = %pfn0, %k = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %q, %end : i64
      scf.condition(%more) %q, %k : i64, i64
    } do {
    ^bb0(%q: i64, %k: i64):
      %d = func.call @phys_desc_get(%q) : (i64) -> i64
      %o = arith.andi %d, %omask : i64
      %span = arith.shli %one, %o : i64
      %lb = arith.andi %d, %large : i64
      %mb = arith.andi %d, %mv : i64
      %islarge = arith.cmpi ne, %lb, %c0 : i64
      %ismov = arith.cmpi ne, %mb, %c0 : i64
      %ow0 = arith.shrui %d, %osh : i64
      %ow = arith.andi %ow0, %c7 : i64
      %mine = arith.cmpi eq, %ow, %owner : i64
      %m0 = arith.andi %islarge, %ismov : i1
      %take = arith.andi %m0, %mine : i1
      scf.if %take {
        scf.if %store {
          %pp = llvm.getelementptr %pfns[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %op = llvm.getelementptr %orders[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %pa = arith.constant 12 : i64
          %a = arith.shli %q, %pa : i64
          llvm.store %a, %pp : i64, !llvm.ptr
          llvm.store %o, %op : i64, !llvm.ptr
        }
      }
      %k1 = arith.addi %k, %one : i64
      %kn = arith.select %take, %k1, %k : i64
      %fbb = arith.andi %d, %freebit : i64
      %isfree = arith.cmpi ne, %fbb, %c0 : i64
      %head = arith.ori %isfree, %islarge : i1
      %step = arith.select %head, %span, %one : i64
      %nq = arith.addi %q, %step : i64
      scf.yield %nq, %kn : i64, i64
    }
    return %r#1 : i64
  }

  // Copies allocation i of a batch: news[i] <- olds[i], 2^orders[i] pages,
  // unless st[i] says it was freed meanwhile.
  func.func private @migrate_copy(%olds: !llvm.ptr, %news: !llvm.ptr, %orders: !llvm.ptr, %st: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c4096 = arith.constant 4096 : i64
    %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    %go = arith.cmpi eq, %s, %c0 : i64
    scf.if %go {
      %op = llvm.getelementptr %olds[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %np = llvm.getelementptr %news[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ordp = llvm.getelementptr %orders[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.load %op : !llvm.ptr -> i64
      %n = llvm.load %np : !llvm.ptr -> i64
      %ord = llvm.load %ordp : !llvm.ptr -> i64
      %bytes = arith.shli %c4096, %ord : i64
      %src = llvm.inttoptr %o : i64 to !llvm.ptr
      %dst = llvm.inttoptr %n : i64 to !llvm.ptr
      %r = llvm.call @memcpy(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // Moves the movable allocations of relocator `owner` in the isolated
  // block [pfn0, end) as one batch (Linux migrate_pages_batch with
  // batched TLB flushes): new blocks outside it, prepare (every source
  // read-only), one shootdown, the copies (work.parallel_for over
  // PHYS_MIGRATE_GRAIN-allocation chunks when the caller may block),
  // commit each, one more shootdown, done; then the old blocks (or the
  // new ones of allocations freed meanwhile) are freed.  Two shootdowns
  // per batch instead of two per allocation.  0 or the first error.
  func.func private @migrate_owner(%node: i64, %pfn0: i64, %end: i64, %owner: i64, %rp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n0 = func.call @movable_heads(%pfn0, %end, %owner, %z, %z) : (i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %any = arith.cmpi ne, %n0, %c0 : i64
    %r = scf.if %any -> (i64) {
      %bytes = arith.muli %n0, %c8 : i64
      %olds = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %news = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %orders = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %st = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %b0 = llvm.icmp "eq" %olds, %z : !llvm.ptr
      %b1 = llvm.icmp "eq" %news, %z : !llvm.ptr
      %b2 = llvm.icmp "eq" %orders, %z : !llvm.ptr
      %b3 = llvm.icmp "eq" %st, %z : !llvm.ptr
      %o01 = arith.ori %b0, %b1 : i1
      %o23 = arith.ori %b2, %b3 : i1
      %oom = arith.ori %o01, %o23 : i1
      %res = scf.if %oom -> (i64) {
        scf.yield %enomem : i64
      } else {
        %n1 = func.call @movable_heads(%pfn0, %end, %owner, %olds, %orders) : (i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        // New blocks; a shortage moves the prefix that got one.
        %n = scf.while (%k = %c0) : (i64) -> i64 {
          %more = arith.cmpi ult, %k, %n1 : i64
          %ok = scf.if %more -> (i1) {
            %ordp = llvm.getelementptr %orders[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %ord = llvm.load %ordp : !llvm.ptr -> i64
            %nb = func.call @phys_alloc_movable(%ord, %node, %owner) : (i64, i64, i64) -> !llvm.ptr
            %got = llvm.icmp "ne" %nb, %z : !llvm.ptr
            scf.if %got {
              %np = llvm.getelementptr %news[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %na = llvm.ptrtoint %nb : !llvm.ptr to i64
              llvm.store %na, %np : i64, !llvm.ptr
            }
            scf.yield %got : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%ok) %k : i64
        } do {
        ^bb0(%k: i64):
          %k1 = arith.addi %k, %c1 : i64
          scf.yield %k1 : i64
        }
        %short = arith.cmpi ult, %n, %n1 : i64
        %some = arith.cmpi ne, %n, %c0 : i64
        %prep = layout.load %rp, @phys_reloc::@prepare atomic acquire : !llvm.ptr -> !llvm.ptr
        %commit = layout.load %rp, @phys_reloc::@commit : !llvm.ptr -> !llvm.ptr
        %done = layout.load %rp, @phys_reloc::@done : !llvm.ptr -> !llvm.ptr
        %ctx = layout.load %rp, @phys_reloc::@ctx : !llvm.ptr -> !llvm.ptr
        %pe = scf.if %some -> (i64) {
          %e = llvm.call %prep(%ctx, %olds, %n, %st) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %e : i64
        } else {
          scf.yield %c0 : i64
        }
        %prepared = arith.cmpi eq, %pe, %c0 : i64
        %run = arith.andi %prepared, %some : i1
        scf.if %run {
          llvm.call @tlb_shootdown() : () -> ()
          %g = layout.constant @PHYS_MIGRATE_GRAIN
          %g2 = arith.muli %g, %c1 : i64
          %two = arith.constant 2 : i64
          %pmin = arith.muli %g2, %two : i64
          %many = arith.cmpi uge, %n, %pmin : i64
          %may = llvm.call @sched_may_block() : () -> i1
          %par = arith.andi %many, %may : i1
          scf.if %par {
            work.parallel_for %c0 to %n grain %g {
            ^bb0(%i: i64):
              func.call @migrate_copy(%olds, %news, %orders, %st, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
              work.parallel_yield
            }
          } else {
            scf.for %i = %c0 to %n step %c1 : i64 {
              func.call @migrate_copy(%olds, %news, %orders, %st, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
            }
          }
          scf.for %i = %c0 to %n step %c1 : i64 {
            %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %s = llvm.load %sp : !llvm.ptr -> i64
            %mv = arith.cmpi eq, %s, %c0 : i64
            scf.if %mv {
              %np = llvm.getelementptr %news[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %na = llvm.load %np : !llvm.ptr -> i64
              llvm.call %commit(%ctx, %i, %na) : !llvm.ptr, (!llvm.ptr, i64, i64) -> ()
            }
          }
          llvm.call @tlb_shootdown() : () -> ()
          llvm.call %done(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
        }
        // Moved: the old block goes; freed meanwhile or not moved: the new.
        scf.for %i = %c0 to %n step %c1 : i64 {
          %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %s = llvm.load %sp : !llvm.ptr -> i64
          %mv0 = arith.cmpi eq, %s, %c0 : i64
          %mv = arith.andi %mv0, %run : i1
          %op = llvm.getelementptr %olds[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %np = llvm.getelementptr %news[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %ordp = llvm.getelementptr %orders[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o = llvm.load %op : !llvm.ptr -> i64
          %na = llvm.load %np : !llvm.ptr -> i64
          %ord = llvm.load %ordp : !llvm.ptr -> i64
          %v = arith.select %mv, %o, %na : i64
          %vp = llvm.inttoptr %v : i64 to !llvm.ptr
          func.call @phys_free_order(%vp, %ord) : (!llvm.ptr, i64) -> ()
        }
        %e1 = arith.select %short, %enomem, %c0 : i64
        %e2 = arith.select %prepared, %e1, %pe : i64
        scf.yield %e2 : i64
      }
      llvm.call @free(%olds) : (!llvm.ptr) -> ()
      llvm.call @free(%news) : (!llvm.ptr) -> ()
      llvm.call @free(%orders) : (!llvm.ptr) -> ()
      llvm.call @free(%st) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Moves every movable allocation of the isolated block [pfn0, end)
  // through its relocator into memory outside it, one batch per relocator
  // (migrate_owner).  A movable allocation without a relocator is pinned
  // (-EBUSY).  0 or the first error; the walk stops there unless `all`
  // (then it moves what it can).
  func.func private @migrate_block(%node: i64, %pfn0: i64, %end: i64, %all: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @PHYS_RELOCATORS
    %g = llvm.mlir.addressof @relocs : !llvm.ptr
    %sz = layout.size @phys_reloc
    %err = scf.for %owner = %c1 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %acc, %c0 : i64
      %go = arith.ori %ok, %all : i1
      %e = scf.if %go -> (i64) {
        %ro = arith.muli %owner, %sz : i64
        %rp = llvm.getelementptr %g[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %fn = layout.load %rp, @phys_reloc::@prepare atomic acquire : !llvm.ptr -> !llvm.ptr
        %nofn = llvm.icmp "eq" %fn, %z : !llvm.ptr
        %x = scf.if %nofn -> (i64) {
          %cnt = func.call @movable_heads(%pfn0, %end, %owner, %z, %z) : (i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
          %pinned = arith.cmpi ne, %cnt, %c0 : i64
          %v = arith.select %pinned, %ebusy, %c0 : i64
          scf.yield %v : i64
        } else {
          %v = func.call @migrate_owner(%node, %pfn0, %end, %owner, %rp) : (i64, i64, i64, i64, !llvm.ptr) -> i64
          scf.yield %v : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %first = arith.cmpi eq, %acc, %c0 : i64
      %ne = arith.select %first, %e, %acc : i64
      scf.yield %ne : i64
    }
    // Owner 0 marks a movable allocation registered with no relocator id.
    %cnt0 = func.call @movable_heads(%pfn0, %end, %c0, %z, %z) : (i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %pinned0 = arith.cmpi ne, %cnt0, %c0 : i64
    %first0 = arith.cmpi eq, %err, %c0 : i64
    %take = arith.andi %pinned0, %first0 : i1
    %r = arith.select %take, %ebusy, %err : i64
    return %r : i64
  }

  // Takes the hot block starting at pa back from the allocator (header).
  // Without `force` (phys_offline) only an online block, refused while it
  // holds unmovable data, back online when not every page could be freed:
  // 0, -EBUSY (an unmovable allocation, or a relocator refused), -ENOMEM
  // (no memory to move a movable allocation to) or -EINVAL.  With `force`
  // (phys_retire) an online or retired block, isolated whatever it holds,
  // retired when pages stay allocated: 0 offline, 1 retired, -EINVAL.
  func.func private @take_back(%pa: i64, %force: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %h, %blk, %pfn0, %pages = func.call @hot_block(%pa) : (i64) -> (!llvm.ptr, i64, i64, i64)
    %found = llvm.icmp "ne" %h, %z : !llvm.ptr
    %r = scf.if %found -> (i64) {
      %sp = func.call @block_state(%h, %blk) : (!llvm.ptr, i64) -> !llvm.ptr
      %st = llvm.load %sp : !llvm.ptr -> i8
      %one8 = arith.constant 1 : i8
      %two8 = arith.constant 2 : i8
      %three8 = arith.constant 3 : i8
      %z8 = arith.constant 0 : i8
      %online = arith.cmpi eq, %st, %one8 : i8
      %retired0 = arith.cmpi eq, %st, %three8 : i8
      %retired = arith.andi %retired0, %force : i1
      %eligible = arith.ori %online, %retired : i1
      %rr = scf.if %eligible -> (i64) {
        %node = layout.load %h, @phys_hot::@node : !llvm.ptr -> i64
        %end = arith.addi %pfn0, %pages : i64
        %lksz = layout.size @mcs_node
        %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
        %lk = layout.addr %nb, @phys_node::@lock : !llvm.ptr
        %true = arith.constant true
        %false = arith.constant false
        // 1. Refuse a block holding unmovable data (unless forced), else
        // isolate it (a retired block is isolated already).
        %fl = native.irq_save
        llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
        %busy, %nmov, %nfree = func.call @scan_block(%pfn0, %end) : (i64, i64) -> (i1, i64, i64)
        %unforced = arith.xori %force, %true : i1
        %refuse = arith.andi %busy, %unforced : i1
        %keep = arith.xori %refuse, %true : i1
        %isolate = arith.andi %keep, %online : i1
        scf.if %isolate {
          llvm.store %two8, %sp : i8, !llvm.ptr
          func.call @block_lists(%node, %pfn0, %end, %true) : (i64, i64, i64, i1) -> ()
        }
        llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
        native.irq_restore %fl
        %r4 = scf.if %refuse -> (i64) {
          scf.yield %ebusy : i64
        } else {
          // 2. Move the movable allocations out.
          %err = func.call @migrate_block(%node, %pfn0, %end, %force) : (i64, i64, i64, i1) -> i64
          // 3. Offline when every page is free, else back online (retired
          // when forced).
          %fl2 = native.irq_save
          llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
          %b2, %m2, %f2 = func.call @scan_block(%pfn0, %end) : (i64, i64) -> (i1, i64, i64)
          %allfree = arith.cmpi eq, %f2, %pages : i64
          %noerr = arith.cmpi eq, %err, %c0 : i64
          %clean = arith.ori %noerr, %force : i1
          %done = arith.andi %allfree, %clean : i1
          scf.if %done {
            llvm.store %z8, %sp : i8, !llvm.ptr
          } else {
            scf.if %force {
              llvm.store %three8, %sp : i8, !llvm.ptr
            } else {
              llvm.store %one8, %sp : i8, !llvm.ptr
              func.call @block_lists(%node, %pfn0, %end, %false) : (i64, i64, i64, i1) -> ()
            }
          }
          llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
          native.irq_restore %fl2
          // An online block leaves the managed pages, offline or retired.
          %leaves = arith.ori %done, %force : i1
          %count = arith.andi %leaves, %online : i1
          scf.if %count {
            %mg = llvm.mlir.addressof @managed_pages : !llvm.ptr
            %np = arith.subi %c0, %pages : i64
            %o = llvm.atomicrmw add %mg, %np monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          }
          %r5 = scf.if %done -> (i64) {
            %ds = layout.load %h, @phys_hot::@descs : !llvm.ptr -> !llvm.ptr
            %dp = llvm.getelementptr %ds[%blk] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %arr = llvm.load %dp : !llvm.ptr -> !llvm.ptr
            llvm.store %z, %dp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.call @free(%arr) : (!llvm.ptr) -> ()
            scf.yield %c0 : i64
          } else {
            %e = arith.select %noerr, %ebusy, %err : i64
            %v = arith.select %force, %c1, %e : i64
            scf.yield %v : i64
          }
          scf.yield %r5 : i64
        }
        scf.yield %r4 : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Takes the online hot block starting at pa back from the allocator
  // (take_back): 0, -EBUSY, -ENOMEM or -EINVAL.
  func.func @phys_offline(%pa: i64) -> i64 {
    %false = arith.constant false
    %r = func.call @take_back(%pa, %false) : (i64, i1) -> i64
    return %r : i64
  }

  // Takes the online or retired hot block starting at pa back for good
  // (take_back, header): 0 offline, 1 retired (pages it could not free
  // stay allocated where they are), -EINVAL (no online or retired block
  // starts at pa).
  func.func @phys_retire(%pa: i64) -> i64 {
    %true = arith.constant true
    %r = func.call @take_back(%pa, %true) : (i64, i1) -> i64
    return %r : i64
  }

  // Allocator accounting (spec 33.8): 0 managed pages (boot RAM plus
  // online hot blocks), 1 free pages, 2 MOVABLE and 3 UNMOVABLE pageblocks
  // with descriptors, 4 online hot blocks; deferred initialisation
  // (header): 5 chunks initialised after phys_init, 6 TSC cycles
  // phys_init_deferred took, 7 TSC cycles those chunks took (summed over
  // the CPUs that ran them), 8 chunks still pending, 9 host steal time in
  // ns while they ran (summed), 10 TSC cycles phys_init's boot chunks
  // took on the BSP.  O(pageblocks) for 2-3.
  func.func @phys_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ule, %k, %c10 : i64
    %r = scf.if %ok -> (i64) {
      %ki = arith.index_cast %k : i64 to index
      %v = scf.index_switch %ki -> i64
      case 0 {
        %t = func.call @phys_total_pages() : () -> i64
        scf.yield %t : i64
      }
      case 1 {
        %f = func.call @phys_free_pages() : () -> i64
        scf.yield %f : i64
      }
      case 4 {
        %n = layout.constant @PHYS_HOT_REGIONS
        %lk = llvm.mlir.addressof @hot_lock : !llvm.ptr
        %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %t = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %h = func.call @hot_slot(%i) : (i64) -> !llvm.ptr
          %np = layout.load %h, @phys_hot::@npages : !llvm.ptr -> i64
          %bo = layout.load %h, @phys_hot::@block_order : !llvm.ptr -> i64
          %nb = arith.shrui %np, %bo : i64
          %st = layout.load %h, @phys_hot::@state : !llvm.ptr -> !llvm.ptr
          %cnt = scf.for %b = %c0 to %nb step %c1 iter_args(%a2 = %acc) -> (i64) : i64 {
            %sp = llvm.getelementptr %st[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %sv = llvm.load %sp : !llvm.ptr -> i8
            %one8 = arith.constant 1 : i8
            %on = arith.cmpi eq, %sv, %one8 : i8
            %a3 = arith.addi %a2, %c1 : i64
            %a4 = arith.select %on, %a3, %a2 : i64
            scf.yield %a4 : i64
          }
          scf.yield %cnt : i64
        }
        llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
        scf.yield %t : i64
      }
      case 5 {
        %g = llvm.mlir.addressof @deferred_chunks : !llvm.ptr
        %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %v : i64
      }
      case 6 {
        %g = llvm.mlir.addressof @deferred_cycles : !llvm.ptr
        %v = llvm.load %g : !llvm.ptr -> i64
        scf.yield %v : i64
      }
      case 7 {
        %g = llvm.mlir.addressof @deferred_work : !llvm.ptr
        %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %v : i64
      }
      case 8 {
        %g = llvm.mlir.addressof @deferred_left : !llvm.ptr
        %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %v : i64
      }
      case 9 {
        %g = llvm.mlir.addressof @deferred_steal : !llvm.ptr
        %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %v : i64
      }
      case 10 {
        %g = llvm.mlir.addressof @boot_cycles : !llvm.ptr
        %v = llvm.load %g : !llvm.ptr -> i64
        scf.yield %v : i64
      }
      default {
        // Pageblock census over the boot range and every hot region.
        %pbo = layout.constant @PAGEBLOCK_ORDER
        %step = arith.shli %c1, %pbo : i64
        %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
        %maxpfn = llvm.load %mp : !llvm.ptr -> i64
        %c2 = arith.constant 2 : i64
        %movable = arith.cmpi eq, %k, %c2 : i64
        %mvt = arith.select %movable, %c1, %c0 : i64
        %boot = scf.for %q = %c0 to %maxpfn step %step iter_args(%acc = %c0) -> (i64) : i64 {
          %t = func.call @pb_type(%q) : (i64) -> i64
          %m = arith.cmpi eq, %t, %mvt : i64
          %a1 = arith.addi %acc, %c1 : i64
          %a2 = arith.select %m, %a1, %acc : i64
          scf.yield %a2 : i64
        }
        %n = layout.constant @PHYS_HOT_REGIONS
        %lk = llvm.mlir.addressof @hot_lock : !llvm.ptr
        %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %all = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %boot) -> (i64) : i64 {
          %h = func.call @hot_slot(%i) : (i64) -> !llvm.ptr
          %np = layout.load %h, @phys_hot::@npages : !llvm.ptr -> i64
          %base = layout.load %h, @phys_hot::@base_pfn : !llvm.ptr -> i64
          %end = arith.addi %base, %np : i64
          %cnt = scf.for %q = %base to %end step %step iter_args(%a2 = %acc) -> (i64) : i64 {
            %cov = func.call @covered(%q) : (i64) -> i1
            %t = func.call @pb_type(%q) : (i64) -> i64
            %m0 = arith.cmpi eq, %t, %mvt : i64
            %m = arith.andi %m0, %cov : i1
            %a3 = arith.addi %a2, %c1 : i64
            %a4 = arith.select %m, %a3, %a2 : i64
            scf.yield %a4 : i64
          }
          scf.yield %cnt : i64
        }
        llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
        scf.yield %all : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Free pages on `node` (balloon inflation spreads over nodes by it).
  func.func @phys_node_free_pages(%node: i64) -> i64 {
    %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
    %cp = layout.addr %nb, @phys_node::@free : !llvm.ptr
    %v = llvm.load %cp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // Pages handed to the allocator at boot (all nodes).
  func.func @phys_total_pages() -> i64 {
    %g = llvm.mlir.addressof @managed_pages : !llvm.ptr
    %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // Free pages across all nodes.
  func.func @phys_free_pages() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nodes = layout.constant @MAX_NODES
    // Static work (MAX_NODES iterations) within ring0-lower-work's serial
    // budget: an inline loop, so the allocator's callers never create a
    // task here.
    %t = work.parallel_reduce addi %c0 to %nodes {
    ^bb0(%n: i64):
      %nb = func.call @node_base(%n) : (i64) -> !llvm.ptr
      %cp = layout.addr %nb, @phys_node::@free : !llvm.ptr
      %v = llvm.load %cp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      work.reduce_yield %v
    }
    return %t : i64
  }

  // Free-list audit (shell `mem check`; Linux's DEBUG_VM free-page
  // checks): the invariants every buddy operation keeps under the node
  // lock.  Each listed block is a FREE head (not LARGE) of its list's
  // order, aligned to its size, on the list's node, and has no free buddy
  // it should have merged with (mergeable: a free buddy of its order on
  // its node within the merge cap); each node's listed pages sum to its
  // free count.  Each node is walked under its lock with interrupts off,
  // so the snapshot is consistent whatever the other CPUs allocate
  // meanwhile.  Returns the inconsistencies found (0: consistent) and
  // stores the number of free blocks walked to *blocks and their pages to
  // *pages.  O(free blocks + MAX_NODES x lists).
  func.func @phys_check(%blocks: !llvm.ptr, %pages: !llvm.ptr) -> i64 {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %freebit = arith.constant 32 : i64
    // Order, FREE, LARGE and SLAB bits.
    %headmask = arith.constant 255 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %nodes = layout.constant @MAX_NODES
    %mtc = layout.constant @MT_COUNT
    %orders = layout.constant @PHYS_ORDERS
    %lists = arith.muli %mtc, %orders : i64
    %res:3 = scf.for %node = %c0 to %nodes step %c1 iter_args(%bad = %c0, %nb = %c0, %np = %c0) -> (i64, i64, i64) : i64 {
      %base = func.call @node_base(%node) : (i64) -> !llvm.ptr
      %fl = native.irq_save
      %lk = layout.addr %base, @phys_node::@lock : !llvm.ptr
      llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      %walk:3 = scf.for %i = %c0 to %lists step %c1 iter_args(%b = %bad, %k = %c0, %pg = %c0) -> (i64, i64, i64) : i64 {
        %mt = arith.divui %i, %orders : i64
        %order = arith.remui %i, %orders : i64
        %h = func.call @list_head(%node, %mt, %order) : (i64, i64, i64) -> !llvm.ptr
        %size = arith.shli %c1, %order : i64
        %szm = arith.subi %size, %c1 : i64
        %want = arith.ori %order, %freebit : i64
        %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
        %w:4 = scf.while (%p = %first, %b2 = %b, %k2 = %k, %pg2 = %pg) : (!llvm.ptr, i64, i64, i64) -> (!llvm.ptr, i64, i64, i64) {
          %some = llvm.icmp "ne" %p, %z : !llvm.ptr
          scf.condition(%some) %p, %b2, %k2, %pg2 : !llvm.ptr, i64, i64, i64
        } do {
        ^bb0(%p: !llvm.ptr, %b2: i64, %k2: i64, %pg2: i64):
          %a = llvm.ptrtoint %p : !llvm.ptr to i64
          %pfn = arith.shrui %a, %c12 : i64
          %d = func.call @phys_desc_get(%pfn) : (i64) -> i64
          %dh = arith.andi %d, %headmask : i64
          %head = arith.cmpi eq, %dh, %want : i64
          %mis = arith.andi %pfn, %szm : i64
          %aligned = arith.cmpi eq, %mis, %c0 : i64
          %on = func.call @phys_node_of(%a) : (i64) -> i64
          %here = arith.cmpi eq, %on, %node : i64
          %merge = func.call @mergeable(%node, %pfn, %order) : (i64, i64, i64) -> i1
          %alone = arith.xori %merge, %true : i1
          %ok0 = arith.andi %head, %aligned : i1
          %ok1 = arith.andi %ok0, %here : i1
          %ok = arith.andi %ok1, %alone : i1
          %e = arith.select %ok, %c0, %c1 : i64
          %b3 = arith.addi %b2, %e : i64
          %k3 = arith.addi %k2, %c1 : i64
          %pg3 = arith.addi %pg2, %size : i64
          %nx = llvm.call @il_next(%h, %p) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
          scf.yield %nx, %b3, %k3, %pg3 : !llvm.ptr, i64, i64, i64
        }
        scf.yield %w#1, %w#2, %w#3 : i64, i64, i64
      }
      %cp = layout.addr %base, @phys_node::@free : !llvm.ptr
      %cnt = llvm.load %cp : !llvm.ptr -> i64
      llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      native.irq_restore %fl
      %same = arith.cmpi eq, %cnt, %walk#2 : i64
      %e = arith.select %same, %c0, %c1 : i64
      %b4 = arith.addi %walk#0, %e : i64
      %nb2 = arith.addi %nb, %walk#1 : i64
      %np2 = arith.addi %np, %walk#2 : i64
      scf.yield %b4, %nb2, %np2 : i64, i64, i64
    }
    llvm.store %res#1, %blocks : i64, !llvm.ptr
    llvm.store %res#2, %pages : i64, !llvm.ptr
    return %res#0 : i64
  }

  // Adds the pages [p0, pe), all of `node`, in maximal aligned blocks.
  func.func private @add_run(%node: i64, %p0: i64, %pe: i64) {
    %one = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %maxo = layout.constant @PHYS_ORDERS
    %top = arith.subi %maxo, %one : i64
    %r = scf.while (%pfn = %p0) : (i64) -> i64 {
      %more = arith.cmpi ult, %pfn, %pe : i64
      scf.condition(%more) %pfn : i64
    } do {
    ^bb0(%pfn: i64):
      // Largest order aligned at pfn that fits before pe.
      %o = scf.while (%k = %top) : (i64) -> i64 {
        %bit = arith.shli %one, %k : i64
        %m = arith.subi %bit, %one : i64
        %mis = arith.andi %pfn, %m : i64
        %aligned = arith.cmpi eq, %mis, %c0 : i64
        %end = arith.addi %pfn, %bit : i64
        %fits = arith.cmpi ule, %end, %pe : i64
        %ok = arith.andi %aligned, %fits : i1
        %pos = arith.cmpi ugt, %k, %c0 : i64
        %notok = arith.xori %ok, %true : i1
        %go = arith.andi %notok, %pos : i1
        scf.condition(%go) %k : i64
      } do {
      ^bb0(%k: i64):
        %n = arith.subi %k, %one : i64
        scf.yield %n : i64
      }
      %fo = func.call @free_block(%node, %pfn, %o) : (i64, i64, i64) -> i64
      %bit = arith.shli %one, %o : i64
      %n = arith.addi %pfn, %bit : i64
      scf.yield %n : i64
    }
    return
  }

  // Node of page s and the end of its run of pages on that node, capped at
  // hi: the SRAT boundaries above s (acpi_mem_run_end) end the run, so a
  // run costs O(SRAT memory ranges) whatever its length.
  func.func private @node_run(%s: i64, %hi: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %round = arith.constant 4095 : i64
    %neg = arith.constant -1 : i64
    %pa = arith.shli %s, %c12 : i64
    %node = llvm.call @acpi_mem_node(%pa) : (i64) -> i64
    %re = llvm.call @acpi_mem_run_end(%pa) : (i64) -> i64
    %none = arith.cmpi eq, %re, %neg : i64
    // A page whose start lies before the boundary belongs to this run.
    %r1 = arith.addi %re, %round : i64
    %rp = arith.shrui %r1, %c12 : i64
    %s1 = arith.addi %s, %c1 : i64
    %rp1 = arith.maxui %rp, %s1 : i64
    %e0 = arith.select %none, %hi, %rp1 : i64
    %e = arith.minui %e0, %hi : i64
    return %node, %e : i64, i64
  }

  // Adds [lo, hi) (page aligned) as free memory: each run of pages on one
  // node in maximal aligned blocks, under one hold of that node's lock.
  // Returns the pages added.
  func.func private @add_range(%lo: i64, %hi: i64) -> i64 {
    %lksz = layout.size @mcs_node
    %lkn = llvm.alloca %lksz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %p0 = arith.shrui %lo, %c12 : i64
    %pe = arith.shrui %hi, %c12 : i64
    %r:2 = scf.while (%s = %p0, %acc = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %s, %pe : i64
      scf.condition(%more) %s, %acc : i64, i64
    } do {
    ^bb0(%s: i64, %acc: i64):
      %node, %e = func.call @node_run(%s, %pe) : (i64, i64) -> (i64, i64)
      %nb = func.call @node_base(%node) : (i64) -> !llvm.ptr
      %fl = native.irq_save
      %lk = layout.addr %nb, @phys_node::@lock : !llvm.ptr
      llvm.call @mcs_lock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @add_run(%node, %s, %e) : (i64, i64, i64) -> ()
      llvm.call @mcs_unlock(%lk, %lkn) : (!llvm.ptr, !llvm.ptr) -> ()
      native.irq_restore %fl
      %n = arith.subi %e, %s : i64
      %a = arith.addi %acc, %n : i64
      scf.yield %e, %a : i64, i64
    }
    return %r#1 : i64
  }

  // Adds the part of [base, end) outside every reserved interval; returns
  // the pages added.
  func.func private @add_unreserved(%base: i64, %end: i64, %r0: i64, %r1: i64) -> i64 {
    // Reserved: [0, 1 MiB) and [r0, r1).
    %c0 = arith.constant 0 : i64
    %mib = arith.constant 1048576 : i64
    %lo = arith.maxui %base, %mib : i64
    %a_hi = arith.minui %end, %r0 : i64
    %b_lo = arith.maxui %lo, %r1 : i64
    %has_a = arith.cmpi ult, %lo, %a_hi : i64
    %na = scf.if %has_a -> (i64) {
      %n = func.call @add_range(%lo, %a_hi) : (i64, i64) -> i64
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    %has_b = arith.cmpi ult, %b_lo, %end : i64
    %nb = scf.if %has_b -> (i64) {
      %n = func.call @add_range(%b_lo, %end) : (i64, i64) -> i64
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    %t = arith.addi %na, %nb : i64
    return %t : i64
  }

  // Descriptors [s, e) of the boot array set to `node` (no block formed):
  // a memset for node 0, a vectorisable store loop otherwise.
  func.func private @desc_fill(%s: i64, %e: i64, %node: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %g = llvm.mlir.addressof @desc : !llvm.ptr
    %d = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %d[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %n = arith.subi %e, %s : i64
    %zero = arith.cmpi eq, %node, %c0 : i64
    scf.if %zero {
      %bytes = arith.muli %n, %c4 : i64
      %z8 = arith.constant 0 : i8
      %r = llvm.call @memset(%p, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    } else {
      %sh = layout.constant @DESC_NODE_SHIFT
      %v = arith.shli %node, %sh : i64
      %v32 = arith.trunci %v : i64 to i32
      scf.for %k = %c0 to %n step %c1 : i64 {
        %q = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v32, %q : i32, !llvm.ptr
      }
    }
    return
  }

  // State byte of boot chunk c (PHYS_CHUNK_*).
  func.func private @chunk_state(%c: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @chunks : !llvm.ptr
    %s = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %s[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Initialises boot chunk c (header, deferred initialisation): its
  // descriptors node run by node run, then (descriptors published READY)
  // its RAM outside the reserved intervals to the free lists, one node lock
  // hold per run.  The caller owns the chunk.  Returns the pages added.
  // O(chunk pages / vector width + memmap entries x SRAT ranges).
  func.func private @chunk_init(%c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %pmask = arith.constant -4096 : i64
    %round = arith.constant 4095 : i64
    %corder = layout.constant @PHYS_CHUNK_ORDER
    %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
    %maxpfn = llvm.load %mp : !llvm.ptr -> i64
    %lo = arith.shli %c, %corder : i64
    %cp = arith.shli %c1, %corder : i64
    %hi0 = arith.addi %lo, %cp : i64
    %hi = arith.minui %hi0, %maxpfn : i64
    %f = scf.while (%s = %lo) : (i64) -> i64 {
      %more = arith.cmpi ult, %s, %hi : i64
      scf.condition(%more) %s : i64
    } do {
    ^bb0(%s: i64):
      %node, %e = func.call @node_run(%s, %hi) : (i64, i64) -> (i64, i64)
      func.call @desc_fill(%s, %e, %node) : (i64, i64, i64) -> ()
      scf.yield %e : i64
    }
    %sp = func.call @chunk_state(%c) : (i64) -> !llvm.ptr
    %ready = layout.constant @PHYS_CHUNK_READY
    %r8 = arith.trunci %ready : i64 to i8
    llvm.store %r8, %sp atomic release {alignment = 1 : i64} : i8, !llvm.ptr
    %loa = arith.shli %lo, %c12 : i64
    %hia = arith.shli %hi, %c12 : i64
    %mmg = llvm.mlir.addressof @boot_memmap : !llvm.ptr
    %mm = llvm.load %mmg : !llvm.ptr -> i64
    %neg = llvm.mlir.addressof @boot_memmap_entries : !llvm.ptr
    %ne = llvm.load %neg : !llvm.ptr -> i64
    %is = llvm.mlir.addressof @__image_start : !llvm.ptr
    %r0 = llvm.ptrtoint %is : !llvm.ptr to i64
    %rg = llvm.mlir.addressof @resv_end : !llvm.ptr
    %r1 = llvm.load %rg : !llvm.ptr -> i64
    %pages = scf.for %i = %c0 to %ne step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %mesz_o = layout.size @memmap_entry
      %o = arith.muli %i, %mesz_o : i64
      %ea = arith.addi %mm, %o : i64
      %ep = llvm.inttoptr %ea : i64 to !llvm.ptr
      %ap_base = layout.addr %ep, @memmap_entry::@addr : !llvm.ptr
      %base = llvm.load %ap_base {alignment = 1 : i64} : !llvm.ptr -> i64
      %szp = layout.addr %ep, @memmap_entry::@size : !llvm.ptr
      %size = llvm.load %szp {alignment = 1 : i64} : !llvm.ptr -> i64
      %tp = layout.addr %ep, @memmap_entry::@type : !llvm.ptr
      %type = llvm.load %tp {alignment = 1 : i64} : !llvm.ptr -> i32
      %one32 = arith.constant 1 : i32
      %ram = arith.cmpi eq, %type, %one32 : i32
      %b1 = arith.addi %base, %round : i64
      %b0 = arith.andi %b1, %pmask : i64
      %e0 = arith.addi %base, %size : i64
      %e1 = arith.andi %e0, %pmask : i64
      %b = arith.maxui %b0, %loa : i64
      %e = arith.minui %e1, %hia : i64
      %some = arith.cmpi ult, %b, %e : i64
      %take = arith.andi %ram, %some : i1
      %n = scf.if %take -> (i64) {
        %v = func.call @add_unreserved(%b, %e, %r0, %r1) : (i64, i64, i64, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %a = arith.addi %acc, %n : i64
      scf.yield %a : i64
    }
    return %pages : i64
  }

  // Claims pending chunk c for its initialiser (one of phys_init_deferred's
  // tasks or an allocation growing memory): PENDING -> CLAIMED once.
  func.func private @chunk_claim(%c: i64) -> i1 {
    %sp = func.call @chunk_state(%c) : (i64) -> !llvm.ptr
    %pend = layout.constant @PHYS_CHUNK_PENDING
    %claim = layout.constant @PHYS_CHUNK_CLAIMED
    %p8 = arith.trunci %pend : i64 to i8
    %c8 = arith.trunci %claim : i64 to i8
    %pair = llvm.cmpxchg %sp, %p8, %c8 acq_rel monotonic : !llvm.ptr, i8
    %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i8, i1)>
    return %ok : i1
  }

  // Initialises the claimed deferred chunk c and accounts it (its pages;
  // the TSC cycles it took on this CPU and this vCPU's host steal time
  // meanwhile, phys_stat 7 and 9); the last one opens the descriptor fast
  // path for every boot pfn (@ready_pfn).
  func.func private @chunk_run(%c: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    %s0 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    %t0 = native.rdtsc
    %pages = func.call @chunk_init(%c) : (i64) -> i64
    %t1 = native.rdtsc
    %s1 = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
    %dt = arith.subi %t1, %t0 : i64
    // Without KVM steal time kvm_steal_ns is -1: nothing stolen counted.
    %known = arith.cmpi sge, %s0, %c0 : i64
    %ds0 = arith.subi %s1, %s0 : i64
    %ds1 = arith.maxsi %ds0, %c0 : i64
    %ds = arith.select %known, %ds1, %c0 : i64
    %wg = llvm.mlir.addressof @deferred_work : !llvm.ptr
    %ow = llvm.atomicrmw add %wg, %dt monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %sg = llvm.mlir.addressof @deferred_steal : !llvm.ptr
    %os = llvm.atomicrmw add %sg, %ds monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %mg = llvm.mlir.addressof @managed_pages : !llvm.ptr
    %o = llvm.atomicrmw add %mg, %pages monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %dc = llvm.mlir.addressof @deferred_chunks : !llvm.ptr
    %o2 = llvm.atomicrmw add %dc, %c1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %lg = llvm.mlir.addressof @deferred_left : !llvm.ptr
    %left = llvm.atomicrmw sub %lg, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %last = arith.cmpi eq, %left, %c1 : i64
    scf.if %last {
      %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
      %maxpfn = llvm.load %mp : !llvm.ptr -> i64
      %rg = llvm.mlir.addressof @ready_pfn : !llvm.ptr
      llvm.store %maxpfn, %rg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  // Deferred chunk initialised on demand (Linux deferred_grow_zone): an
  // allocation that found every node empty while chunks are pending
  // claims one, preferring a chunk that starts on `node`, and initialises
  // it itself.  False when no chunk was left to claim.  O(chunks) scan.
  func.func private @phys_grow(%node: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %neg = arith.constant -1 : i64
    %false = arith.constant false
    %lg = llvm.mlir.addressof @deferred_left : !llvm.ptr
    %left = llvm.load %lg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %any = arith.cmpi ne, %left, %c0 : i64
    %r = scf.if %any -> (i1) {
      %ng = llvm.mlir.addressof @nchunks : !llvm.ptr
      %n = llvm.load %ng : !llvm.ptr -> i64
      %corder = layout.constant @PHYS_CHUNK_ORDER
      %pend = layout.constant @PHYS_CHUNK_PENDING
      %p8 = arith.trunci %pend : i64 to i8
      // Pass 0 takes only chunks starting on `node`, pass 1 any.
      %c2 = arith.constant 2 : i64
      %got = scf.for %pass = %c0 to %c2 step %c1 iter_args(%g0 = %false) -> (i1) : i64 {
        %g1 = scf.if %g0 -> (i1) {
          scf.yield %g0 : i1
        } else {
          %own = arith.cmpi eq, %pass, %c0 : i64
          %pick = scf.for %c = %c0 to %n step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
            %sp = func.call @chunk_state(%c) : (i64) -> !llvm.ptr
            %st = llvm.load %sp atomic monotonic {alignment = 1 : i64} : !llvm.ptr -> i8
            %pending = arith.cmpi eq, %st, %p8 : i8
            %pfn = arith.shli %c, %corder : i64
            %pa = arith.shli %pfn, %c12 : i64
            %cn = llvm.call @acpi_mem_node(%pa) : (i64) -> i64
            %on = arith.cmpi eq, %cn, %node : i64
            %t = arith.constant true
            %nown = arith.xori %own, %t : i1
            %fits = arith.ori %on, %nown : i1
            %cand = arith.andi %pending, %fits : i1
            %first = arith.cmpi eq, %acc, %neg : i64
            %take = arith.andi %cand, %first : i1
            %v = arith.select %take, %c, %acc : i64
            scf.yield %v : i64
          }
          %has = arith.cmpi ne, %pick, %neg : i64
          %ok = scf.if %has -> (i1) {
            %cl = func.call @chunk_claim(%pick) : (i64) -> i1
            scf.if %cl {
              func.call @chunk_run(%pick) : (i64) -> ()
            }
            scf.yield %cl : i1
          } else {
            scf.yield %false : i1
          }
          scf.yield %ok : i1
        }
        scf.yield %g1 : i1
      }
      scf.yield %got : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Deferred page initialisation (header): every chunk phys_init left
  // pending (unless an allocation grew it meanwhile) as a
  // work.parallel_for of grain one chunk; returns once all are READY.  The
  // grain is the measured cutoff: a chunk is about 0.9M TSC cycles of work
  // against microseconds per split, so two pending chunks already split
  // when a CPU is idle, and one runs inline.  Called once, first in
  // system_start.
  func.func @phys_init_deferred() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lg = llvm.mlir.addressof @deferred_left : !llvm.ptr
    %left = llvm.load %lg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %any = arith.cmpi ne, %left, %c0 : i64
    scf.if %any {
      %t0 = native.rdtsc
      %ng = llvm.mlir.addressof @nchunks : !llvm.ptr
      %n = llvm.load %ng : !llvm.ptr -> i64
      %bc = layout.constant @PHYS_BOOT_CHUNKS
      %lo = arith.minui %bc, %n : i64
      work.parallel_for %lo to %n grain %c1 {
      ^bb0(%c: i64):
        %cl = func.call @chunk_claim(%c) : (i64) -> i1
        scf.if %cl {
          func.call @chunk_run(%c) : (i64) -> ()
        }
        work.parallel_yield
      }
      %t1 = native.rdtsc
      %dt = arith.subi %t1, %t0 : i64
      %dg = llvm.mlir.addressof @deferred_cycles : !llvm.ptr
      llvm.store %dt, %dg : i64, !llvm.ptr
    }
    return
  }

  // Boot half of the page allocator's initialisation (header): sizes the
  // descriptor array (and the chunk state bytes after it) from the PVH
  // memmap, places it after the kernel image, and initialises the first
  // PHYS_BOOT_CHUNKS chunks, enough for the BSP to reach the scheduler; the
  // rest stays pending for phys_init_deferred.
  func.func @phys_init() {
    %mmg = llvm.mlir.addressof @boot_memmap : !llvm.ptr
    %mm = llvm.load %mmg : !llvm.ptr -> i64
    %neg = llvm.mlir.addressof @boot_memmap_entries : !llvm.ptr
    %ne = llvm.load %neg : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %pmask = arith.constant -4096 : i64
    %round = arith.constant 4095 : i64
    // Highest RAM address -> number of page descriptors.
    %top = scf.for %i = %c0 to %ne step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %mesz_o = layout.size @memmap_entry
      %o = arith.muli %i, %mesz_o : i64
      %ea = arith.addi %mm, %o : i64
      %ep = llvm.inttoptr %ea : i64 to !llvm.ptr
      %ap_base = layout.addr %ep, @memmap_entry::@addr : !llvm.ptr
      %base = llvm.load %ap_base {alignment = 1 : i64} : !llvm.ptr -> i64
      %sp = layout.addr %ep, @memmap_entry::@size : !llvm.ptr
      %size = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> i64
      %tp = layout.addr %ep, @memmap_entry::@type : !llvm.ptr
      %type = llvm.load %tp {alignment = 1 : i64} : !llvm.ptr -> i32
      %one32 = arith.constant 1 : i32
      %ram = arith.cmpi eq, %type, %one32 : i32
      %e = arith.addi %base, %size : i64
      %t = arith.select %ram, %e, %c0 : i64
      %m = arith.maxui %acc, %t : i64
      scf.yield %m : i64
    }
    %npfn = arith.shrui %top, %c12 : i64
    %mp = llvm.mlir.addressof @max_pfn : !llvm.ptr
    llvm.store %npfn, %mp : i64, !llvm.ptr
    %corder = layout.constant @PHYS_CHUNK_ORDER
    %cp = arith.shli %c1, %corder : i64
    %cm = arith.subi %cp, %c1 : i64
    %nc0 = arith.addi %npfn, %cm : i64
    %nch = arith.shrui %nc0, %corder : i64
    // Descriptors, then one state byte per chunk, right after the image.
    %abytes = arith.muli %npfn, %c4 : i64
    %dbytes0 = arith.addi %abytes, %nch : i64
    %dbytes1 = arith.addi %dbytes0, %round : i64
    %dbytes = arith.andi %dbytes1, %pmask : i64
    %ie = llvm.mlir.addressof @__bss_end : !llvm.ptr
    %iei = llvm.ptrtoint %ie : !llvm.ptr to i64
    %da0 = arith.addi %iei, %round : i64
    %da = arith.andi %da0, %pmask : i64
    %dend = arith.addi %da, %dbytes : i64
    %fits = arith.cmpi ule, %dend, %top : i64
    scf.if %fits {
    } else {
      %m = llvm.mlir.addressof @msg_nodesc : !llvm.ptr
      llvm.call @r0_panic(%m, %dend) : (!llvm.ptr, i64) -> ()
    }
    %dg = llvm.mlir.addressof @desc : !llvm.ptr
    llvm.store %da, %dg : i64, !llvm.ptr
    %sa = arith.addi %da, %abytes : i64
    %sptr = llvm.inttoptr %sa : i64 to !llvm.ptr
    %z8 = arith.constant 0 : i8
    %zz = llvm.call @memset(%sptr, %z8, %nch) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %cg = llvm.mlir.addressof @chunks : !llvm.ptr
    llvm.store %sptr, %cg : !llvm.ptr, !llvm.ptr
    %ng = llvm.mlir.addressof @nchunks : !llvm.ptr
    llvm.store %nch, %ng : i64, !llvm.ptr
    %rg = llvm.mlir.addressof @resv_end : !llvm.ptr
    llvm.store %dend, %rg : i64, !llvm.ptr
    %bc = layout.constant @PHYS_BOOT_CHUNKS
    %boot = arith.minui %bc, %nch : i64
    %t0 = native.rdtsc
    %pages = scf.for %c = %c0 to %boot step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %n = func.call @chunk_init(%c) : (i64) -> i64
      %a = arith.addi %acc, %n : i64
      scf.yield %a : i64
    }
    %t1 = native.rdtsc
    %dt = arith.subi %t1, %t0 : i64
    %bcg = llvm.mlir.addressof @boot_cycles : !llvm.ptr
    llvm.store %dt, %bcg : i64, !llvm.ptr
    %left = arith.subi %nch, %boot : i64
    %lg = llvm.mlir.addressof @deferred_left : !llvm.ptr
    llvm.store %left, %lg : i64, !llvm.ptr
    %bp = arith.shli %boot, %corder : i64
    %rp = arith.minui %bp, %npfn : i64
    %rpg = llvm.mlir.addressof @ready_pfn : !llvm.ptr
    llvm.store %rp, %rpg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %mg = llvm.mlir.addressof @managed_pages : !llvm.ptr
    llvm.store %pages, %mg atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    %m1 = llvm.mlir.addressof @msg_mm : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%pages) : (i64) -> ()
    %m2 = llvm.mlir.addressof @msg_nodes : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %nng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %nodes = llvm.load %nng : !llvm.ptr -> i64
    llvm.call @putu64(%nodes) : (i64) -> ()
    %m3 = llvm.mlir.addressof @msg_deferred : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%left) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }
}
