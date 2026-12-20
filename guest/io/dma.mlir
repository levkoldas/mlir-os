// DMA mapping API (spec §7.4; the semantics of the Linux dma-mapping API,
// Documentation/core-api/dma-api.rst): drivers obtain the device addresses
// of the buffers they hand to a device here, never from physical addresses.
// The DMA device handle is the PCI record (io/pci.mlir); a null handle, or
// a device no IOMMU translates, gets physical addresses (identity, no
// allocation, nothing to undo).
//
// Domains.  dma_attach(pci) puts a device that uses the platform's DMA
// translation (virtio: VIRTIO_F_ACCESS_PLATFORM) into the DMA domain of its
// IOMMU group, creating the domain on first use:
//   - VT-d (io/vtd_*.mlir) when a DRHD unit translates the requester id, else
//   - virtio-iommu (virtio/iommu.mlir) when it manages the endpoint (ATTACH
//     answers -ENOENT for endpoints behind no virtio-iommu),
//   - otherwise the device stays direct.
// A device that addresses memory physically (virtio without
// VIRTIO_F_ACCESS_PLATFORM, §6.1: it bypasses the IOMMU) still issues its
// MSI writes through the IOMMU; dma_bypass(pci) attaches its endpoint to the
// virtio-iommu bypass domain (ATTACH_F_BYPASS, one domain shared by every
// such endpoint) once the global bypass is off, so they reach the
// interrupt controller.  VT-d never translates the interrupt address range
// (§3.14), so there it needs nothing.
// IOMMU groups (the isolation unit; Linux drivers/iommu/iommu.c
// pci_device_group): every requester id is its own group, except that the
// functions of a multi-function device share one when the function lacks
// PCIe Access Control Services with Source Validation, P2P Request
// Redirect, P2P Completion Redirect and Upstream Forwarding enabled (PCIe
// 6.0 §6.12: without them functions of one device may reach each other
// directly, bypassing the IOMMU).  The functions drivers bind (bus 0, the
// Q35 root complex) are root-complex integrated endpoints, which cannot
// route peer-to-peer requests around the IOMMU; behind bridges the
// requester ids seen by the IOMMU follow the DMAR device scopes
// (io/vtd_pt.mlir).  Each domain has its own page tables (VT-d) or device
// domain (virtio-iommu): a device reaches exactly the memory mapped for its
// group.  dma_detach(pci) takes a device out of its domain (a driver giving
// up a device: virtio reset failure); the last device's departure tears the
// domain down: page tables, domain id, IOVA arena, mapping cache, bounce
// pool, flush queues.  A virtio-iommu that was removed (its requests answer
// -ENODEV; viommu_remove fails the devices it translated) translates
// nothing any more, so leaving one of its domains succeeds without it.
// Concurrent attach and detach (device probes run in parallel): the
// global dma_lock covers only the IOMMU group table (DMA_GROUPS @dma_grp
// slots: lookup by group key, claiming a free slot, the group's device
// count), never IOMMU work.  A group's first device claims a slot in state
// BUILDING and builds the domain outside the lock (VT-d: domain id, page
// tables, IOVA arena, reserved ranges, its context entry and the
// invalidations; virtio-iommu: ATTACH, PROBE, the MSI doorbell map), then
// publishes it with a release store of LIVE (or FAILED and the errno: the
// per-domain state word); another device of the group waits on that word
// and attaches its own requester id outside the lock.  Detach clears the
// IOMMU side outside the lock and drops the device's hold; the last holder
// frees the slot under the lock and tears the domain down outside it.
// Cost under the lock: O(DMA_GROUPS) compares per attach, O(1) per
// detach.  Measured (test_dma_attach_parallel, iommu case, 4 CPUs, the
// attach and detach phases timed alone, median of 5 rounds, 3 boots one
// VM at a time, host load 19-30, 9-66 ms steal per boot): 8 distinct
// groups attached and detached one after another took 0.76-1.26 ms, as 8
// concurrent tasks 0.54-0.80 ms (1.41x-1.57x; the attach phase alone
// 1.52x-1.81x), although the VT-d context and IOTLB invalidations
// serialise in QEMU's queue.  Under heavy host overcommit (8-12 s of
// steal per vCPU in the boot) the concurrent phases lose (4.6 ms against
// 1.1 ms): their tasks wait on vCPUs the host is not running.
//
// Device address space of a translated domain:
//   [0, phys_limit)   the identity window: device address = physical
//                     address, used by the mapping cache and the bounce
//                     pool below (minus the IOMMU's reserved ranges);
//   [phys_limit, top) the transient IOVA arena (mm/iova.mlir).
// A buffer is mapped by the first of three paths that applies:
//   1. Mapping cache (persistent mappings of heap blocks; the "deferred
//      unmapping" of Linux's dma-iommu IOVA caching taken to whole blocks,
//      cf. Markuze, Morrison and Tsafrir, "True IOMMU Protection from DMA
//      Attacks", ASPLOS 2016 §3 on the cost of map/unmap and Amit et al.,
//      "vIOMMU: Efficient IOMMU Emulation", USENIX ATC 2011 §4 on optimistic
//      teardown).  A buffer that starts an allocated buddy block
//      (mm/phys.mlir phys_block_of: a heap allocation of 4 KiB or more, a
//      coherent ring), or lies anywhere in a block its owner designated as
//      a DMA pool (dma_pool_mark: the network packet pool's 2 MiB blocks),
//      maps the whole block read/write at its physical address, once;
//      later maps of buffers in that block take a reference without
//      touching the IOMMU.  A buffer in the middle of any other block (a
//      stack frame, a field of a larger object) is never cached: that
//      would expose the rest of its owner's allocation; like Linux's
//      bounce of unaligned buffers for untrusted devices
//      (drivers/iommu/dma-iommu.c, dev_use_swiotlb) it is bounced (2) or
//      mapped transiently (3).  Blocks
//      of 2 MiB and 1 GiB get superpage leaves (natural buddy alignment).
//      When the last reference goes the entry joins the idle LRU of the
//      CPU that dropped it (each CPU's list bounded at its share of 1024
//      entries / 16384 pages per domain, at least 64 / 1024); the list's
//      tail is evicted (unmapped with a synchronous invalidation) beyond
//      that.  The
//      block's descriptor gets the DMA bit, so freeing the block (heap
//      free, page_free, phys_free_order) calls dma_page_release: the
//      mappings in every domain are removed before the memory can be
//      reused.  Under lazy invalidation the block itself goes on the flush
//      queue and is freed only after the IOTLB invalidation that follows
//      the unmap has completed, so a stale IOTLB entry can only reach
//      memory that is still owned by the DMA layer; strict domains
//      invalidate before the free proceeds.  Cost per map/unmap on a hit:
//      O(1) expected (one lock-free lookup and one compare-and-exchange
//      of the reference count, below) plus O(MAX_ORDER) descriptor probes
//      to find the block.
//   2. Bounce pool (swiotlb-style; Linux kernel/dma/swiotlb.c): other
//      buffers of at most 2 KiB (slab objects, stack frames, the kernel
//      image) are copied into a 2 KiB slot of a per-domain pool of
//      64 KiB chunks (at most 64 chunks), each chunk mapped once through
//      the cache and pinned.  The buffer is copied in at map whatever the
//      direction and device-written data copied back at unmap (the whole
//      buffer, so bytes the device does not write must be the buffer's
//      own, not the slot's previous user's: Linux CVE-2022-0854, swiotlb
//      commit aa6f8dcbab47); the device never sees the
//      slab page that holds the buffer.  Free slots are rounds of per-CPU
//      magazines (mm/magazine.mlir) over a per-domain depot refilled one
//      chunk (32 slots) at a time; the slot is the caller's between map
//      and unmap, so both copies run outside every lock.  O(1) slot
//      allocation and release (amortised: one depot exchange per 32),
//      O(len) copy.
//   3. Transient mappings (everything else: large non-heap buffers, a full
//      bounce pool, a block crossing a reserved range): ceil((off + len) /
//      G) granules of arena IOVA (G = 4 KiB for VT-d, the virtio-iommu page
//      granule otherwise), up to 32 granules from the per-CPU IOVA caches
//      (iova_alloc_fast), larger ranges phase-aligned to 2 MiB / 1 GiB for
//      superpages.  Unmapping invalidates synchronously (the memory is not
//      the DMA layer's to hold back); a gather (dma_unmap_gather /
//      dma_gather_sync) batches up to 8 unmaps: VT-d clears their leaves
//      and issues one invalidation of their span, virtio-iommu sends one
//      batch of UNMAP requests (IOVA-contiguous ranges merged into one
//      request; viommu_unmap_batch: posted together, one kick, one wait).
// The access a mapping grants: cached blocks and bounce chunks are mapped
// read/write (they serve every direction for as long as they stay cached);
// transient mappings carry the direction (DMA_TO_DEVICE 1: device reads,
// DMA_FROM_DEVICE 2: device writes, DMA_BIDIRECTIONAL 3).  x86 DMA is
// cache-coherent, so no sync calls exist.  dma_map_sg maps the elements
// the identity window serves (cache, bounce) one by one and gives every
// other element its own transient range (callers release chains element
// by element: io/vring.mlir), then maps all transient elements as one
// batch per direction: VT-d writes their leaves (no round trip),
// virtio-iommu posts their MAP requests together with one kick and one
// wait (viommu_map_batch; Linux viommu_add_req / viommu_sync_req) instead
// of one round trip per element; dma_unmap_sg unmaps through one gather.
// MAP requests are not merged across elements: each element must stay
// unmappable on its own and an UNMAP must cover a mapping whole
// (§5.13.6.6); the UNMAP side merges contiguous ranges instead.
//
// Concurrency of the mapping paths (every CPU of a multi-queue device maps
// through one domain).  The mapping cache is one lock-free hash set
// (lib/container/lfhash.mlir: Harris lists with SCOT traversals, crystal
// reclamation) for every domain, keyed by group slot << 48 | block pfn;
// an entry's state word holds its reference count and READY, DEAD and
// ONLRU flags, changed only by compare-and-exchange (references by atomic
// add/sub).  A hit takes a reference while the entry is READY and not
// DEAD, under the entry's protection; a miss inserts an entry that is not
// READY (concurrent mappers of the block find it and wait), maps the
// block and publishes READY.  The idle LRU is per CPU (its own lock,
// interrupts off): an entry goes on the list of the CPU that dropped its
// last reference (ONLRU set while still unreferenced), a hit leaves it
// there (lazily: eviction skips and unlists revived entries), eviction
// sets DEAD only from an unreferenced live state.  Whoever sets DEAD owns
// the removal: unmap, invalidate, then unlink from the set (retired after
// the grace), so a block no longer found is unmapped everywhere.  Each
// domain also lists its entries (teardown) under a lock taken only on
// misses and removals.  Bounce slots come from per-CPU magazines (above).
// Counters are per CPU (@dma_cpu) and summed by dma_stat.  This is the
// shape of Linux's per-CPU IOVA rcache (Peleg, Morrison, Serebrin and
// Tsafrir, "Utilizing the IOMMU Scalably", USENIX ATC 2015) and swiotlb
// areas ("swiotlb: split up the global swiotlb lock", Linux 5.19), with
// the cache itself lock-free.  Measured (test_dma_cache_parallel, 4 CPUs,
// host load ~80; ns per map+unmap, 4 tasks as aggregate throughput):
// virtio-iommu, hits on one shared page 1076 (1 task) / 10462 (4 tasks:
// every task bounces the one entry's state line), 64-byte bounces 1041 /
// 548; VT-d, hits 20727 / 7130, bounces 16993 / 3525.
//
// IOTLB invalidation.  virtio-iommu: an UNMAP request completes the
// invalidation.  VT-d: eviction, transient unmaps and frees in strict mode
// invalidate the range (page-selective) before returning; frees in lazy
// mode (the default, as Linux iommu.strict=0) queue the block on the
// calling CPU's flush queue (128 entries).  A queued block is freed once a
// domain-wide invalidation that started after the unmap has finished
// (Linux iova_fq: the entry records the flush-start counter, flushes bump
// start before and finish after the invalidation; the entry is done when
// finish > its counter).  A full queue flushes at once; a 10 ms timer
// flushes whatever is pending.  dma_set_strict switches a domain;
// dma_sync flushes its queues now.  The boot argument iommu.strict=1
// (Linux's iommu.strict) makes dma_attach switch every translated device's
// domain to strict and log "dma: <rid> strict".
//
// Coherent memory: dma_alloc_coherent returns zeroed memory of whole
// granules (at least a page, so always a buddy block) mapped through the
// cache; dma_free_coherent drops the reference and frees it.
//
// API (errors are negative errno values):
//   dma_attach(pci) -> 1 translated | 0 direct | errno   (idempotent)
//   dma_bypass(pci) -> 0 | errno     a physically addressing device's
//                                      endpoint into the bypass domain
//   dma_detach(pci) -> 0 | -ENODEV (not translated) | IOMMU errno
//       (a removed virtio-iommu's -ENODEV counts as detached)
//   dma_translated(pci) -> i1
//   dma_map(pci, ptr, len, dir) -> device address | -EINVAL | -ENOSPC |
//       -ENOMEM | IOMMU errno
//   dma_unmap(pci, iova, len) -> 0 | errno
//   dma_map_sg(pci, sg, n, n_out, out) -> 0 | errno   sg: n @sg {buffer
//       address, len}; out: n @sg {device address, len}; the first n_out
//       elements device-readable, the rest device-writable; each element
//       is undone by dma_unmap_sg or dma_unmap_gather of its own range
//   dma_unmap_sg(pci, out, n) -> 0 | errno
//   dma_gather_init(g); dma_unmap_gather(pci, g, first, end) -> 0 | errno
//       unmaps the device addresses [first, end) of one dma_map;
//       dma_gather_sync(pci, g) -> 0 | errno.  A gather is a caller-owned
//       @dma_gather
//   dma_alloc_coherent(pci, len, out) -> ptr | null   *out = device address,
//       or the errno when null
//   dma_free_coherent(pci, ptr, len, iova) -> 0 | errno (memory kept on
//       error: the device may still reach it)
//   dma_set_strict(pci, on) -> 0 | -ENODEV     dma_sync(pci) -> 0 | errno
//   dma_iova_used(pci, iova) -> i1   iova mapped through the cache,
//       allocated, cached or reserved in the device's address space
//   dma_stat(pci, k) -> k: 0 maps, 1 unmaps, 2 IOTLB flushes, 3 kind (1
//       VT-d, 2 virtio-iommu), 4 IOMMU domain id, 5 free transient IOVA
//       granules, 6 group key, 7 granule shift, 8 cache hits, 9 cache
//       misses, 10 cached blocks, 11 evictions, 12 bounce chunks, 13 blocks
//       freed after a deferred flush, 14 identity window end (0: none),
//       15 bounce slots in use, 16 idle cached blocks (on the CPUs' idle
//       lists, revived ones until evicted), 17 free segments
//       of the domain's IOVA arena (fragmentation); -ENODEV when direct.
//       Key 18, IOVA arenas alive in the system (leaks show as a count
//       that does not return to its value before dma_attach), does not
//       depend on pci and is answered for any device
//   dma_pool_mark(block) -> 0 | -EINVAL   the heap block starting at block
//       becomes a DMA pool (until it is freed)
//   dma_page_release(block, order) -> i1   (mm/phys.mlir only) true when
//       the DMA layer took the block (freed after the IOTLB flush, or kept
//       because an unmap failed)
//
// Records (layout/dma.mlir): group slot @dma_grp, @dma_domain and its
// per-CPU part @dma_cpu, mapping cache entry @dma_entry (bounce chunks:
// @dma_slot records), per-CPU flush queue
// @dma_fq (ring of 128 {block, order, flush-start counter}), @dma_gather
// (up to 8 {first granule, granules}), reserved ranges @dma_resv.  The PCI
// record keeps its domain in @pci::@domain (null: direct).
// Lock order: dma_lock (the group table only), a domain's entry-list lock,
// a CPU's idle-list lock and flush queue lock are leaves held across no
// IOMMU work, except the flush queue lock across a full queue's flush;
// IOVA arena and IOMMU locks below them.
module {
  // IOMMU group table: DMA_GROUPS @dma_grp slots (dma_lock).
  llvm.mlir.global internal @grp_tab(dense<0> : tensor<1280xi64>) {alignment = 64 : i64} : !llvm.array<1280 x i64>
  llvm.mlir.global internal @dma_lock(0 : i64) {alignment = 8 : i64} : i64
  // The mapping cache of every domain (@lfh; keys ckey(slot, block)).
  llvm.mlir.global internal @cache_set() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // virtio-iommu bypass domain id (-1 until the first dma_bypass).
  llvm.mlir.global internal @bypass_dom(-1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_dom("dma: \00")
  llvm.mlir.global internal constant @m_strict(" strict\0A\00")
  llvm.mlir.global internal constant @k_strict("iommu.strict")
  llvm.func @boot_arg(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.mlir.global internal constant @m_vtd(" vt-d domain \00")
  llvm.mlir.global internal constant @m_vio(" virtio-iommu domain \00")
  llvm.mlir.global internal constant @m_grp(" group \00")
  llvm.mlir.global internal constant @m_fail("dma: attach failed, requester \00")
  llvm.mlir.global internal constant @m_err(" error \00")
  llvm.mlir.global internal constant @m_unmap("dma: unmap failed, error \00")
  llvm.mlir.global internal constant @m_freed("dma: block freed while mapped, address \00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @phys_block_of(i64) -> i64
  llvm.func @paging_translate(i64) -> i64
  llvm.func @phys_limit() -> i64
  llvm.func @phys_desc_update(i64, i64, i64)
  llvm.func @phys_desc_get(i64) -> i64
  llvm.func @phys_free_order(!llvm.ptr, i64)
  llvm.func @il_push(!llvm.ptr, !llvm.ptr)
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_last(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_linked(!llvm.ptr) -> i1
  llvm.func @lfh_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @lfh_dom(!llvm.ptr) -> !llvm.ptr
  llvm.func @lfh_insert(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @lfh_find(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @lfh_remove(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @mag_bytes(i64) -> i64
  llvm.func @mag_depot_init(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @mag_get(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
  llvm.func @mag_put(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @mag_pair_drain(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mag_depot_drain(!llvm.ptr) -> i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @cpu_id() -> i64
  llvm.func @sched_may_block() -> i1
  llvm.func @sched_yield()
  llvm.func @monotonic_ns() -> i64
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.func @pci_read32(i64, i64) -> i32
  llvm.func @iova_create(i64, i64) -> !llvm.ptr
  llvm.func @iova_destroy(!llvm.ptr)
  llvm.func @iova_alloc(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @iova_reserve(!llvm.ptr, i64, i64) -> i64
  llvm.func @iova_alloc_fast(!llvm.ptr, i64) -> i64
  llvm.func @iova_free_fast(!llvm.ptr, i64, i64) -> i64
  llvm.func @iova_find(!llvm.ptr, i64) -> i64
  llvm.func @iova_free_units(!llvm.ptr) -> i64
  llvm.func @iova_free_segments(!llvm.ptr) -> i64
  llvm.func @iova_live() -> i64
  llvm.func @vtd_owner(i64) -> i64
  llvm.func @vtd_domain_new(i64, !llvm.ptr) -> i64
  llvm.func @vtd_domain_free(!llvm.ptr) -> i64
  llvm.func @vtd_domain_attach(!llvm.ptr, i64) -> i64
  llvm.func @vtd_domain_detach(!llvm.ptr, i64) -> i64
  llvm.func @vtd_domain_width(!llvm.ptr) -> i64
  llvm.func @vtd_domain_superpages(!llvm.ptr) -> i64
  llvm.func @vtd_domain_id(!llvm.ptr) -> i64
  llvm.func @vtd_resv(i64, !llvm.ptr) -> i64
  llvm.func @vtd_map(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @vtd_unmap(!llvm.ptr, i64, i64) -> i64
  llvm.func @vtd_flush(!llvm.ptr, i64, i64) -> i64
  llvm.func @viommu_features() -> i64
  llvm.func @viommu_page_mask() -> i64
  llvm.func @viommu_input_range(!llvm.ptr)
  llvm.func @viommu_domain_alloc() -> i64
  llvm.func @viommu_attach(i64, i64, i64) -> i64
  llvm.func @viommu_detach(i64, i64) -> i64
  llvm.func @viommu_map(i64, i64, i64, i64, i64) -> i64
  llvm.func @viommu_unmap(i64, i64, i64) -> i64
  llvm.func @viommu_map_batch(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @viommu_unmap_batch(i64, !llvm.ptr, i64) -> i64
  llvm.func @viommu_probe_ep(i64, !llvm.ptr, i64) -> i64

  //===-- records ---------------------------------------------------------===//

  func.func private @bump(%q: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %o = llvm.atomicrmw add %q, %c1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }
  // Element i of a reserved-range array.
  func.func private @resv_at(%rl: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @dma_resv
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %rl[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Bounce slot i of a chunk's slot table.
  func.func private @slot_at(%meta: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @dma_slot
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %meta[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @nl() {
    %c = arith.constant 10 : i8
    llvm.call @putc(%c) : (i8) -> ()
    return
  }

  // Domain of a device (null: direct).
  func.func private @dom_of(%pci: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %pn = llvm.icmp "eq" %pci, %null : !llvm.ptr
    %r = scf.if %pn -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %q = layout.addr %pci, @pci::@domain : !llvm.ptr
      %d = llvm.load %q atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      scf.yield %d : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Requester id of a PCI record (bdf >> 8).
  func.func private @rid_of(%pci: !llvm.ptr) -> i64 {
    %c8 = arith.constant 8 : i64
    %b = layout.load %pci, @pci::@bdf : !llvm.ptr -> i32
    %bdf = arith.extui %b : i32 to i64
    %r = arith.shrui %bdf, %c8 : i64
    return %r : i64
  }

  func.func private @cfg32(%rid: i64, %off: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %bdf = arith.shli %rid, %c8 : i64
    %v = llvm.call @pci_read32(%bdf, %off) : (i64, i64) -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  //===-- IOMMU groups ------------------------------------------------------===//

  // True when function rid has an ACS extended capability (ID 0x000D) with
  // SV | RR | CR | UF enabled in its control register.
  func.func private @acs_isolated(%rid: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c29 = arith.constant 29 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %m16 = arith.constant 65535 : i64
    %m12 = arith.constant 4092 : i64
    %all = arith.constant 4294967295 : i64
    %true = arith.constant true
    %false = arith.constant false
    // Walk at most 64 capabilities from 0x100 (next pointer bits 31:20).
    %w:3 = scf.while (%off = %c256, %k = %c0, %hit = %false) : (i64, i64, i1) -> (i64, i64, i1) {
      %valid = arith.cmpi uge, %off, %c256 : i64
      %more = arith.cmpi ult, %k, %c64 : i64
      %nohit = arith.xori %hit, %true : i1
      %g0 = arith.andi %valid, %more : i1
      %go = arith.andi %g0, %nohit : i1
      scf.condition(%go) %off, %k, %hit : i64, i64, i1
    } do {
    ^bb0(%o: i64, %k2: i64, %h2: i1):
      %hdr = func.call @cfg32(%rid, %o) : (i64, i64) -> i64
      %none = arith.cmpi eq, %hdr, %all : i64
      %zero = arith.cmpi eq, %hdr, %c0 : i64
      %dead = arith.ori %none, %zero : i1
      %id = arith.andi %hdr, %m16 : i64
      %isacs = arith.cmpi eq, %id, %c13 : i64
      %nx0 = arith.shrui %hdr, %c20 : i64
      %nx = arith.andi %nx0, %m12 : i64
      %found = scf.if %isacs -> (i1) {
        %co = arith.addi %o, %c4 : i64
        %cr = func.call @cfg32(%rid, %co) : (i64, i64) -> i64
        %ctl = arith.shrui %cr, %c16 : i64
        %need = arith.andi %ctl, %c29 : i64
        %ok = arith.cmpi eq, %need, %c29 : i64
        scf.yield %ok : i1
      } else {
        scf.yield %false : i1
      }
      %stopo = arith.select %dead, %c0, %nx : i64
      %stop2 = arith.select %isacs, %c0, %stopo : i64
      %k3 = arith.addi %k2, %c1 : i64
      %h3 = arith.andi %found, %true : i1
      scf.yield %stop2, %k3, %h3 : i64, i64, i1
    }
    return %w#2 : i1
  }

  // Group key of rid: rid, or function 0 of its device when the device is
  // multi-function and the function is not ACS-isolated.
  func.func private @group_key(%rid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %mf = arith.constant 8388608 : i64
    %m8 = arith.constant -8 : i64
    %f0 = arith.andi %rid, %m8 : i64
    %hdr = func.call @cfg32(%f0, %c12) : (i64, i64) -> i64
    %mb = arith.andi %hdr, %mf : i64
    %multi = arith.cmpi ne, %mb, %c0 : i64
    %r = scf.if %multi -> (i64) {
      %iso = func.call @acs_isolated(%rid) : (i64) -> i1
      %k = arith.select %iso, %rid, %f0 : i64
      scf.yield %k : i64
    } else {
      scf.yield %rid : i64
    }
    return %r : i64
  }

  //===-- backends ----------------------------------------------------------===//

  func.func private @is_vtd(%d: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %k = layout.load %d, @dma_domain::@kind : !llvm.ptr -> i64
    %r = arith.cmpi eq, %k, %c1 : i64
    return %r : i1
  }

  func.func private @be_map(%d: !llvm.ptr, %iova: i64, %pa: i64, %len: i64, %prot: i64) -> i64 {
    %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
    %r = scf.if %v -> (i64) {
      %vdi = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
      %vd = llvm.inttoptr %vdi : i64 to !llvm.ptr
      %x = llvm.call @vtd_map(%vd, %iova, %pa, %len, %prot) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %id = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
      %x = llvm.call @viommu_map(%id, %iova, %pa, %len, %prot) : (i64, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @be_unmap(%d: !llvm.ptr, %iova: i64, %len: i64) -> i64 {
    %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
    %r = scf.if %v -> (i64) {
      %vdi = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
      %vd = llvm.inttoptr %vdi : i64 to !llvm.ptr
      %x = llvm.call @vtd_unmap(%vd, %iova, %len) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %id = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
      %x = llvm.call @viommu_unmap(%id, %iova, %len) : (i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // IOTLB invalidation of [iova, iova + len) (len 0: everything); VT-d only.
  func.func private @be_flush(%d: !llvm.ptr, %iova: i64, %len: i64) -> i64 {
    %vdi = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
    %vd = llvm.inttoptr %vdi : i64 to !llvm.ptr
    %x = llvm.call @vtd_flush(%vd, %iova, %len) : (!llvm.ptr, i64, i64) -> i64
    %bump452 = layout.addr %d, @dma_domain::@flushes : !llvm.ptr
    func.call @bump(%bump452) : (!llvm.ptr) -> ()
    return %x : i64
  }

  //===-- IOVA ranges -------------------------------------------------------===//

  // Allocates n granules; with superpage support and a long enough range the
  // IOVA gets the physical start's phase inside 1 GiB / 2 MiB.
  func.func private @range_alloc(%d: !llvm.ptr, %n: i64, %pgran: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %g1 = arith.constant 1073741824 : i64
    %m2 = arith.constant 2097152 : i64
    %a = layout.load %d, @dma_domain::@arena : !llvm.ptr -> !llvm.ptr
    %small = arith.cmpi ule, %n, %c32 : i64
    %r = scf.if %small -> (i64) {
      %x = llvm.call @iova_alloc_fast(%a, %n) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %g = layout.load %d, @dma_domain::@gshift : !llvm.ptr -> i64
      %sp = layout.load %d, @dma_domain::@superpages : !llvm.ptr -> i64
      %bytes = arith.shli %n, %g : i64
      %s1 = arith.andi %sp, %c2 : i64
      %s2 = arith.andi %sp, %c1 : i64
      %h1 = arith.cmpi ne, %s1, %c0 : i64
      %h2 = arith.cmpi ne, %s2, %c0 : i64
      %b1 = arith.cmpi uge, %bytes, %g1 : i64
      %b2 = arith.cmpi uge, %bytes, %m2 : i64
      %u1 = arith.andi %h1, %b1 : i1
      %u2 = arith.andi %h2, %b2 : i1
      %a1 = arith.shrui %g1, %g : i64
      %a2 = arith.shrui %m2, %g : i64
      %al2 = arith.select %u2, %a2, %c1 : i64
      %align = arith.select %u1, %a1, %al2 : i64
      %am = arith.subi %align, %c1 : i64
      %phase = arith.andi %pgran, %am : i64
      %x = llvm.call @iova_alloc(%a, %n, %align, %phase) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @range_free(%d: !llvm.ptr, %first: i64, %n: i64) {
    %a = layout.load %d, @dma_domain::@arena : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @iova_free_fast(%a, %first, %n) : (!llvm.ptr, i64, i64) -> i64
    return
  }

  // Granules [first, first + n) of device address range [lo, end).
  func.func private @granules(%d: !llvm.ptr, %lo: i64, %end: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %g = layout.load %d, @dma_domain::@gshift : !llvm.ptr -> i64
    %gs = arith.shli %c1, %g : i64
    %gm = arith.subi %gs, %c1 : i64
    %first = arith.shrui %lo, %g : i64
    %e0 = arith.addi %end, %gm : i64
    %last = arith.shrui %e0, %g : i64
    %n = arith.subi %last, %first : i64
    return %first, %n : i64, i64
  }

  //===-- flush queues (lazy mode) ----------------------------------------===//

  // Domain-wide invalidation bracketed by the start/finish counters.
  func.func private @fq_flush(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sp = layout.addr %d, @dma_domain::@flush_start : !llvm.ptr
    %fp = layout.addr %d, @dma_domain::@flush_finish : !llvm.ptr
    %o = llvm.atomicrmw add %sp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %r = func.call @be_flush(%d, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %o2 = llvm.atomicrmw add %fp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    }
    return %r : i64
  }

  // Frees the queued blocks a finished flush covers (queue lock held).
  func.func private @fq_reap(%d: !llvm.ptr, %q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c127 = arith.constant 127 : i64
    %fp = layout.addr %d, @dma_domain::@flush_finish : !llvm.ptr
    %fin = llvm.load %fp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %w = scf.while (%k = %c0) : (i64) -> i64 {
      %cnt = layout.load %q, @dma_fq::@count : !llvm.ptr -> i64
      %some = arith.cmpi ne, %cnt, %c0 : i64
      %go = scf.if %some -> (i1) {
        %h = layout.load %q, @dma_fq::@head : !llvm.ptr -> i64
        %ent = layout.addr %q, @dma_fq::@ents[%h] : !llvm.ptr
        %tag = layout.load %ent, @dma_fq_ent::@start : !llvm.ptr -> i64
        %done = arith.cmpi ult, %tag, %fin : i64
        scf.yield %done : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k2: i64):
      %h = layout.load %q, @dma_fq::@head : !llvm.ptr -> i64
      %ent = layout.addr %q, @dma_fq::@ents[%h] : !llvm.ptr
      %blk = layout.load %ent, @dma_fq_ent::@block : !llvm.ptr -> !llvm.ptr
      %order = layout.load %ent, @dma_fq_ent::@order : !llvm.ptr -> i64
      llvm.call @phys_free_order(%blk, %order) : (!llvm.ptr, i64) -> ()
      %bump576 = layout.addr %d, @dma_domain::@deferred : !llvm.ptr
      func.call @bump(%bump576) : (!llvm.ptr) -> ()
      %h1 = arith.addi %h, %c1 : i64
      %h2 = arith.andi %h1, %c127 : i64
      layout.store %h2, %q, @dma_fq::@head : i64, !llvm.ptr
      %cnt = layout.load %q, @dma_fq::@count : !llvm.ptr -> i64
      %cnt1 = arith.subi %cnt, %c1 : i64
      layout.store %cnt1, %q, @dma_fq::@count : i64, !llvm.ptr
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %k3 : i64
    }
    return
  }

  // Flushes and frees everything queued on every CPU.
  func.func private @fq_drain(%d: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ncpu = layout.constant @MAX_CPUS
    %r = func.call @fq_flush(%d) : (!llvm.ptr) -> i64
    scf.for %cpu = %c0 to %ncpu step %c1 : i64 {
      %cr = func.call @dcpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
      %qp = layout.addr %cr, @dma_cpu::@fq : !llvm.ptr
      %q = llvm.load %qp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %qn = llvm.icmp "eq" %q, %null : !llvm.ptr
      scf.if %qn {
      } else {
        %fl = func.call @spin_lock_irqsave(%q) : (!llvm.ptr) -> i64
        func.call @fq_reap(%d, %q) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @spin_unlock_irqrestore(%q, %fl) : (!llvm.ptr, i64) -> ()
      }
    }
    return %r : i64
  }

  // Flush-queue timer (interrupt context).
  func.func private @fq_timeout(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ap = layout.addr %d, @dma_domain::@timer_armed : !llvm.ptr
    llvm.store %c0, %ap atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %r = func.call @fq_drain(%d) : (!llvm.ptr) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_unmap : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %pos = arith.subi %c0, %r : i64
      llvm.call @putu64(%pos) : (i64) -> ()
      func.call @nl() : () -> ()
    }
    return
  }

  // Queues an unmapped block (its DMA bit already clear) on this CPU's
  // flush queue; it is freed once an invalidation that started after now
  // has finished.  When no queue can be allocated the domain is flushed and
  // the block freed at once.
  func.func private @fq_add(%d: !llvm.ptr, %blk: !llvm.ptr, %order: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %qbytes = layout.size @dma_fq
    %tmo = arith.constant 10000000 : i64
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %cr = func.call @dcpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %qp = layout.addr %cr, @dma_cpu::@fq : !llvm.ptr
    %q0 = llvm.load %qp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %qn = llvm.icmp "eq" %q0, %null : !llvm.ptr
    %q = scf.if %qn -> (!llvm.ptr) {
      %m = llvm.call @alloc_zeroed(%qbytes) : (i64) -> !llvm.ptr
      llvm.store %m, %qp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      scf.yield %m : !llvm.ptr
    } else {
      scf.yield %q0 : !llvm.ptr
    }
    %none = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %x = func.call @fq_flush(%d) : (!llvm.ptr) -> i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      scf.if %ok {
        llvm.call @phys_free_order(%blk, %order) : (!llvm.ptr, i64) -> ()
        %bump668 = layout.addr %d, @dma_domain::@deferred : !llvm.ptr
        func.call @bump(%bump668) : (!llvm.ptr) -> ()
      }
      scf.yield %x : i64
    } else {
      llvm.call @spin_lock(%q) : (!llvm.ptr) -> ()
      func.call @fq_reap(%d, %q) : (!llvm.ptr, !llvm.ptr) -> ()
      %cnt = layout.load %q, @dma_fq::@count : !llvm.ptr -> i64
      %full = arith.cmpi eq, %cnt, %c128 : i64
      %e = scf.if %full -> (i64) {
        %x = func.call @fq_flush(%d) : (!llvm.ptr) -> i64
        func.call @fq_reap(%d, %q) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %cnt2 = layout.load %q, @dma_fq::@count : !llvm.ptr -> i64
      %room = arith.cmpi ult, %cnt2, %c128 : i64
      scf.if %room {
        %h = layout.load %q, @dma_fq::@head : !llvm.ptr -> i64
        %t0 = arith.addi %h, %cnt2 : i64
        %t = arith.andi %t0, %c127 : i64
        %ent = layout.addr %q, @dma_fq::@ents[%t] : !llvm.ptr
        %sp = layout.addr %d, @dma_domain::@flush_start : !llvm.ptr
        %start = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        layout.store %blk, %ent, @dma_fq_ent::@block : !llvm.ptr, !llvm.ptr
        layout.store %order, %ent, @dma_fq_ent::@order : i64, !llvm.ptr
        layout.store %start, %ent, @dma_fq_ent::@start : i64, !llvm.ptr
        %cnt3 = arith.addi %cnt2, %c1 : i64
        layout.store %cnt3, %q, @dma_fq::@count : i64, !llvm.ptr
      }
      llvm.call @spin_unlock(%q) : (!llvm.ptr) -> ()
      scf.yield %e : i64
    }
    native.irq_restore %fl
    // Arm the flush timer when it is idle.
    %armp = layout.addr %d, @dma_domain::@timer_armed : !llvm.ptr
    %cx = llvm.cmpxchg %armp, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
    scf.if %won {
      %t = layout.addr %d, @dma_domain::@timer : !llvm.ptr
      %now = llvm.call @monotonic_ns() : () -> i64
      %dl = arith.addi %now, %tmo : i64
      %armed = llvm.call @timer_add(%t, %dl) : (!llvm.ptr, i64) -> i1
      %t2 = arith.constant true
      %notarmed = arith.xori %armed, %t2 : i1
      scf.if %notarmed {
        llvm.store %c0, %armp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
    }
    return %r : i64
  }

  //===-- domains -----------------------------------------------------------===//

  // A domain object with its per-CPU records (idle lists, counters, flush
  // queues, bounce magazines) and bounce depot; the reserved-range list rl
  // (n entries) becomes the domain's.
  func.func private @dom_new(%kind: i64, %backend: i64, %arena: !llvm.ptr, %gshift: i64, %key: i64, %idx: i64, %sp: i64, %bid: i64, %ident: i64, %rl: !llvm.ptr, %nrl: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %dsz = layout.size @dma_domain
    %csz = layout.size @dma_cpu
    %ncpu = layout.constant @MAX_CPUS
    %cb = arith.muli %csz, %ncpu : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = llvm.call @alloc_zeroed(%dsz) : (i64) -> !llvm.ptr
    %cs = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
    %b0 = llvm.icmp "eq" %d, %null : !llvm.ptr
    %b1 = llvm.icmp "eq" %cs, %null : !llvm.ptr
    %bad = arith.ori %b0, %b1 : i1
    %r = scf.if %bad -> (!llvm.ptr) {
      llvm.call @free(%d) : (!llvm.ptr) -> ()
      llvm.call @free(%cs) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    } else {
      layout.store %kind, %d, @dma_domain::@kind : i64, !llvm.ptr
      layout.store %backend, %d, @dma_domain::@backend : i64, !llvm.ptr
      layout.store %arena, %d, @dma_domain::@arena : !llvm.ptr, !llvm.ptr
      layout.store %gshift, %d, @dma_domain::@gshift : i64, !llvm.ptr
      layout.store %key, %d, @dma_domain::@key : i64, !llvm.ptr
      layout.store %idx, %d, @dma_domain::@index : i64, !llvm.ptr
      layout.store %cs, %d, @dma_domain::@cpus : !llvm.ptr, !llvm.ptr
      layout.store %sp, %d, @dma_domain::@superpages : i64, !llvm.ptr
      layout.store %bid, %d, @dma_domain::@backend_id : i64, !llvm.ptr
      layout.store %ident, %d, @dma_domain::@ident_end : i64, !llvm.ptr
      layout.store %rl, %d, @dma_domain::@resv : !llvm.ptr, !llvm.ptr
      layout.store %nrl, %d, @dma_domain::@nresv : i64, !llvm.ptr
      %t = layout.addr %d, @dma_domain::@timer : !llvm.ptr
      %tfp = work.fn_addr @fq_timeout
      llvm.call @timer_init(%t, %tfp, %d) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      // Bounce slots: magazines of 32 rounds (one chunk), unbounded depot,
      // refilled a chunk at a time.
      %dep = layout.addr %d, @dma_domain::@depot : !llvm.ptr
      %fr = work.fn_addr @bounce_refill
      %fs = work.fn_addr @bounce_spill
      %fn = work.fn_addr @bounce_mnew
      %ff = work.fn_addr @bounce_mfree
      llvm.call @mag_depot_init(%dep, %c32, %c0, %c32, %d, %c0, %fr, %fs, %fn, %ff) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      scf.yield %d : !llvm.ptr
    }
    return %r : !llvm.ptr
  }


  // Frees a domain object's own memory: flush queues, bounce magazines,
  // per-CPU records, reserved ranges (the IOMMU side is the caller's).
  func.func private @dom_mem_free(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ncpu = layout.constant @MAX_CPUS
    %dep = layout.addr %d, @dma_domain::@depot : !llvm.ptr
    scf.for %cpu = %c0 to %ncpu step %c1 : i64 {
      %c = func.call @dcpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
      %q = layout.load %c, @dma_cpu::@fq : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%q) : (!llvm.ptr) -> ()
      %pair = layout.addr %c, @dma_cpu::@bpair : !llvm.ptr
      %x = llvm.call @mag_pair_drain(%dep, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    %y = llvm.call @mag_depot_drain(%dep) : (!llvm.ptr) -> i64
    %cs = layout.load %d, @dma_domain::@cpus : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%cs) : (!llvm.ptr) -> ()
    %rl = layout.load %d, @dma_domain::@resv : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%rl) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }

  // Reserves the device addresses [lo, end) in arena a (granule shift g).
  func.func private @reserve(%a: !llvm.ptr, %g: i64, %lo: i64, %end: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %gs = arith.shli %c1, %g : i64
    %gm = arith.subi %gs, %c1 : i64
    %first = arith.shrui %lo, %g : i64
    %e0 = arith.addi %end, %gm : i64
    %last = arith.shrui %e0, %g : i64
    %n = arith.subi %last, %first : i64
    %r = llvm.call @iova_reserve(%a, %first, %n) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Identity window of a domain whose device addresses are units of 2^g
  // bytes in [first, last): its end in bytes (phys_limit rounded up to a
  // granule) when the window fits below last and first is the lowest
  // granule, else 0.
  func.func private @ident_end(%g: i64, %first: i64, %last: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lim = llvm.call @phys_limit() : () -> i64
    %gs = arith.shli %c1, %g : i64
    %gm = arith.subi %gs, %c1 : i64
    %l0 = arith.addi %lim, %gm : i64
    %units = arith.shrui %l0, %g : i64
    %below = arith.cmpi ult, %units, %last : i64
    %low = arith.cmpi ule, %first, %c1 : i64
    %ok = arith.andi %below, %low : i1
    %bytes = arith.shli %units, %g : i64
    %r = arith.select %ok, %bytes, %c0 : i64
    return %r : i64
  }

  // A VT-d domain for rid: identity window [0, phys_limit), transient IOVA
  // above it up to 2^width, vtd_resv ranges reserved.
  func.func private @vtd_dom(%rid: i64, %key: i64, %idx: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rv = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %n = llvm.call @vtd_domain_new(%rid, %vp) : (i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %n, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %vd = llvm.load %vp : !llvm.ptr -> !llvm.ptr
      %w = llvm.call @vtd_domain_width(%vd) : (!llvm.ptr) -> i64
      %top0 = arith.subi %w, %c12 : i64
      %top = arith.shli %c1, %top0 : i64
      %ident = func.call @ident_end(%c12, %c1, %top) : (i64, i64, i64) -> i64
      %iu = arith.shrui %ident, %c12 : i64
      %base = arith.maxui %iu, %c1 : i64
      %a = llvm.call @iova_create(%base, %top) : (i64, i64) -> !llvm.ptr
      // Reserved ranges: count, then record and reserve them.
      %nres = scf.while (%i = %c0) : (i64) -> i64 {
        %q = llvm.call @vtd_resv(%i, %rv) : (i64, !llvm.ptr) -> i64
        %has = arith.cmpi eq, %q, %c0 : i64
        scf.condition(%has) %i : i64
      } do {
      ^bb0(%i1: i64):
        %i2 = arith.addi %i1, %c1 : i64
        scf.yield %i2 : i64
      }
      %rsz = layout.size @dma_resv
      %nres1 = arith.addi %nres, %c1 : i64
      %rb = arith.muli %nres1, %rsz : i64
      %rl = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
      %an = llvm.icmp "eq" %a, %null : !llvm.ptr
      %rn = llvm.icmp "eq" %rl, %null : !llvm.ptr
      %nomem = arith.ori %an, %rn : i1
      %rr = scf.if %nomem -> (i64) {
        scf.if %an {
        } else {
          llvm.call @iova_destroy(%a) : (!llvm.ptr) -> ()
        }
        llvm.call @free(%rl) : (!llvm.ptr) -> ()
        %f = llvm.call @vtd_domain_free(%vd) : (!llvm.ptr) -> i64
        scf.yield %enomem : i64
      } else {
        %res = scf.for %k = %c0 to %nres step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %q = llvm.call @vtd_resv(%k, %rv) : (i64, !llvm.ptr) -> i64
          %lo = llvm.load %rv : !llvm.ptr -> i64
          %hp = llvm.getelementptr %rv[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %hi = llvm.load %hp : !llvm.ptr -> i64
          %re = func.call @resv_at(%rl, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %lo, %re, @dma_resv::@lo : i64, !llvm.ptr
          layout.store %hi, %re, @dma_resv::@end : i64, !llvm.ptr
          %clean = arith.cmpi eq, %err, %c0 : i64
          %y = scf.if %clean -> (i64) {
            %x = func.call @reserve(%a, %c12, %lo, %hi) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %err : i64
          }
          scf.yield %y : i64
        }
        %sp = llvm.call @vtd_domain_superpages(%vd) : (!llvm.ptr) -> i64
        %did = llvm.call @vtd_domain_id(%vd) : (!llvm.ptr) -> i64
        %vi = llvm.ptrtoint %vd : !llvm.ptr to i64
        %c1k = arith.constant 1 : i64
        %d = func.call @dom_new(%c1k, %vi, %a, %c12, %key, %idx, %sp, %did, %ident, %rl, %nres) : (i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
        %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
        %bad0 = arith.cmpi ne, %res, %c0 : i64
        %bad = arith.ori %bad0, %dn : i1
        %x = scf.if %bad -> (i64) {
          scf.if %dn {
            llvm.call @free(%rl) : (!llvm.ptr) -> ()
          } else {
            func.call @dom_mem_free(%d) : (!llvm.ptr) -> ()
          }
          llvm.call @iova_destroy(%a) : (!llvm.ptr) -> ()
          %f = llvm.call @vtd_domain_free(%vd) : (!llvm.ptr) -> i64
          %e = arith.select %bad0, %res, %enomem : i64
          scf.yield %e : i64
        } else {
          llvm.store %d, %out : !llvm.ptr, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %x : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %n : i64
    }
    return %r : i64
  }

  // A virtio-iommu domain with endpoint ep attached: device addresses from
  // the input range in page granules (identity window first when the range
  // starts at 0), PROBE's reserved regions reserved, and the x86
  // MSI doorbell 0xFEE00000-0xFEEFFFFF mapped write-only (identity) unless
  // PROBE reports it as an MSI bypass region.  -ENOENT: the virtio-iommu
  // does not manage ep.
  func.func private @vio_dom(%ep: i64, %key: i64, %idx: i64, %out: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %msilo = arith.constant 4276092928 : i64
    %msihi = arith.constant 4277141503 : i64
    %msilen = arith.constant 1048576 : i64
    %false = arith.constant false
    %rgsz = layout.size @viommu_range
    %rng = llvm.alloca %rgsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vrsz = layout.size @viommu_resv
    %regb = arith.muli %vrsz, %c8 : i64
    %regs = llvm.alloca %regb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %id = llvm.call @viommu_domain_alloc() : () -> i64
    %idok = arith.cmpi sge, %id, %c0 : i64
    %r = scf.if %idok -> (i64) {
      %at = llvm.call @viommu_attach(%id, %ep, %c0) : (i64, i64, i64) -> i64
      %atok = arith.cmpi eq, %at, %c0 : i64
      %rr = scf.if %atok -> (i64) {
        %psm = llvm.call @viommu_page_mask() : () -> i64
        %g = math.cttz %psm : i64
        llvm.call @viommu_input_range(%rng) : (!llvm.ptr) -> ()
        %s = layout.load %rng, @viommu_range::@first : !llvm.ptr -> i64
        %e = layout.load %rng, @viommu_range::@last : !llvm.ptr -> i64
        // Granules [max(start, 1 granule), min(end + 1, 2^48)).
        %first0 = arith.shrui %s, %g : i64
        %gs = arith.shli %c1, %g : i64
        %gm = arith.subi %gs, %c1 : i64
        %fadj = arith.andi %s, %gm : i64
        %fup = arith.cmpi ne, %fadj, %c0 : i64
        %first1 = arith.addi %first0, %c1 : i64
        %first2 = arith.select %fup, %first1, %first0 : i64
        %first = arith.maxui %first2, %c1 : i64
        %cap0 = arith.constant 48 : i64
        %capb = arith.subi %cap0, %g : i64
        %capu = arith.shli %c1, %capb : i64
        %last0 = arith.shrui %e, %g : i64
        %last1 = arith.addi %last0, %c1 : i64
        %wrap = arith.cmpi eq, %last1, %c0 : i64
        %last2 = arith.select %wrap, %capu, %last1 : i64
        %last = arith.minui %last2, %capu : i64
        %ident = func.call @ident_end(%g, %first, %last) : (i64, i64, i64) -> i64
        %iu = arith.shrui %ident, %g : i64
        %base = arith.maxui %iu, %first : i64
        %a = llvm.call @iova_create(%base, %last) : (i64, i64) -> !llvm.ptr
        // Up to 8 PROBE regions and the MSI doorbell.
        %rsz = layout.size @dma_resv
        %c9 = arith.constant 9 : i64
        %rlb = arith.muli %rsz, %c9 : i64
        %rl = llvm.call @alloc(%rlb) : (i64) -> !llvm.ptr
        %an = llvm.icmp "eq" %a, %null : !llvm.ptr
        %rln = llvm.icmp "eq" %rl, %null : !llvm.ptr
        %nomem = arith.ori %an, %rln : i1
        %x = scf.if %nomem -> (i64) {
          scf.if %an {
          } else {
            llvm.call @iova_destroy(%a) : (!llvm.ptr) -> ()
          }
          llvm.call @free(%rl) : (!llvm.ptr) -> ()
          %dt = llvm.call @viommu_detach(%id, %ep) : (i64, i64) -> i64
          scf.yield %enomem : i64
        } else {
          // Reserved regions (PROBE; -EOPNOTSUPP without the feature).
          %n = llvm.call @viommu_probe_ep(%ep, %regs, %c8) : (i64, !llvm.ptr, i64) -> i64
          %pos = arith.cmpi sgt, %n, %c0 : i64
          %cnt = arith.minsi %n, %c8 : i64
          %ub = arith.select %pos, %cnt, %c0 : i64
          %res:2 = scf.for %i = %c0 to %ub step %c1 iter_args(%err = %c0, %byp = %false) -> (i64, i1) : i64 {
            %ro = arith.muli %i, %vrsz : i64
            %p = llvm.getelementptr %regs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %sub = layout.load %p, @viommu_resv::@subtype : !llvm.ptr -> i64
            %lo = layout.load %p, @viommu_resv::@start : !llvm.ptr -> i64
            %hi = layout.load %p, @viommu_resv::@end : !llvm.ptr -> i64
            %end = arith.addi %hi, %c1 : i64
            %re = func.call @resv_at(%rl, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            layout.store %lo, %re, @dma_resv::@lo : i64, !llvm.ptr
            layout.store %end, %re, @dma_resv::@end : i64, !llvm.ptr
            %clean = arith.cmpi eq, %err, %c0 : i64
            %y = scf.if %clean -> (i64) {
              %z = func.call @reserve(%a, %g, %lo, %end) : (!llvm.ptr, i64, i64, i64) -> i64
              scf.yield %z : i64
            } else {
              scf.yield %err : i64
            }
            %msi = arith.cmpi eq, %sub, %c1 : i64
            %cs = arith.cmpi ule, %lo, %msilo : i64
            %ce = arith.cmpi uge, %hi, %msihi : i64
            %b0 = arith.andi %msi, %cs : i1
            %b1 = arith.andi %b0, %ce : i1
            %byp1 = arith.ori %byp, %b1 : i1
            scf.yield %y, %byp1 : i64, i1
          }
          %t = arith.constant true
          %nobyp = arith.xori %res#1, %t : i1
          %clean = arith.cmpi eq, %res#0, %c0 : i64
          %domsi = arith.andi %nobyp, %clean : i1
          %e2 = scf.if %domsi -> (i64) {
            %msiend = arith.addi %msilo, %msilen : i64
            %re = func.call @resv_at(%rl, %ub) : (!llvm.ptr, i64) -> !llvm.ptr
            layout.store %msilo, %re, @dma_resv::@lo : i64, !llvm.ptr
            layout.store %msiend, %re, @dma_resv::@end : i64, !llvm.ptr
            %z0 = func.call @reserve(%a, %g, %msilo, %msiend) : (!llvm.ptr, i64, i64, i64) -> i64
            %zok = arith.cmpi eq, %z0, %c0 : i64
            %z = scf.if %zok -> (i64) {
              %m = llvm.call @viommu_map(%id, %msilo, %msilo, %msilen, %c2) : (i64, i64, i64, i64, i64) -> i64
              scf.yield %m : i64
            } else {
              scf.yield %z0 : i64
            }
            scf.yield %z : i64
          } else {
            scf.yield %res#0 : i64
          }
          %c2k = arith.constant 2 : i64
          %msin = arith.extui %domsi : i1 to i64
          %nrl = arith.addi %ub, %msin : i64
          %d = func.call @dom_new(%c2k, %id, %a, %g, %key, %idx, %c0, %id, %ident, %rl, %nrl) : (i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
          %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
          %bad0 = arith.cmpi ne, %e2, %c0 : i64
          %bad = arith.ori %bad0, %dn : i1
          %w = scf.if %bad -> (i64) {
            scf.if %dn {
              llvm.call @free(%rl) : (!llvm.ptr) -> ()
            } else {
              func.call @dom_mem_free(%d) : (!llvm.ptr) -> ()
            }
            llvm.call @iova_destroy(%a) : (!llvm.ptr) -> ()
            %dt = llvm.call @viommu_detach(%id, %ep) : (i64, i64) -> i64
            %ee = arith.select %bad0, %e2, %enomem : i64
            scf.yield %ee : i64
          } else {
            llvm.store %d, %out : !llvm.ptr, !llvm.ptr
            scf.yield %c0 : i64
          }
          scf.yield %w : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %at : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %id : i64
    }
    return %r : i64
  }

  // "dma: requester R vt-d domain D group G".
  func.func private @say(%rid: i64, %d: !llvm.ptr) {
    %m = llvm.mlir.addressof @m_dom : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puthex(%rid) : (i64) -> ()
    %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
    %mv = llvm.mlir.addressof @m_vtd : !llvm.ptr
    %mo = llvm.mlir.addressof @m_vio : !llvm.ptr
    %mk = llvm.select %v, %mv, %mo : i1, !llvm.ptr
    llvm.call @puts(%mk) : (!llvm.ptr) -> ()
    %id = layout.load %d, @dma_domain::@backend_id : !llvm.ptr -> i64
    llvm.call @putu64(%id) : (i64) -> ()
    %mg = llvm.mlir.addressof @m_grp : !llvm.ptr
    llvm.call @puts(%mg) : (!llvm.ptr) -> ()
    %k = layout.load %d, @dma_domain::@key : !llvm.ptr -> i64
    llvm.call @puthex(%k) : (i64) -> ()
    func.call @nl() : () -> ()
    return
  }

  //===-- per-CPU records ---------------------------------------------------===//

  // CPU cpu's record of domain d.
  func.func private @dcpu_of(%d: !llvm.ptr, %cpu: i64) -> !llvm.ptr {
    %sz = layout.size @dma_cpu
    %o = arith.muli %cpu, %sz : i64
    %b = layout.load %d, @dma_domain::@cpus : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Adds v to counter field `off` of the calling CPU's record (an atomic
  // add on that CPU's own line: a migration in between only means another
  // CPU's line is touched once).
  func.func private @pc_add(%d: !llvm.ptr, %off: i64, %v: i64) {
    %cpu = llvm.call @cpu_id() : () -> i64
    %c = func.call @dcpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %p = llvm.getelementptr %c[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %o = llvm.atomicrmw add %p, %v monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // Sum of counter field `off` over every CPU's record.  O(MAX_CPUS).
  func.func private @pc_sum(%d: !llvm.ptr, %off: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @MAX_CPUS
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %c = func.call @dcpu_of(%d, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %p = llvm.getelementptr %c[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %a = arith.addi %acc, %v : i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  //===-- mapping cache (lock-free) -----------------------------------------===//

  // The cache set shared by every domain (null before the first domain).
  func.func private @cset() -> !llvm.ptr {
    %g = llvm.mlir.addressof @cache_set : !llvm.ptr
    %s = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }

  // Cache key of block pa in the domain of group slot idx.
  func.func private @ckey(%idx: i64, %pa: i64) -> i64 {
    %c12 = arith.constant 12 : i64
    %c48 = arith.constant 48 : i64
    %hi = arith.shli %idx, %c48 : i64
    %pfn = arith.shrui %pa, %c12 : i64
    %k = arith.ori %hi, %pfn : i64
    return %k : i64
  }

  // A crystal record of the cache set's domain (interrupts disabled by the
  // caller: at most one per CPU, so the domain's records never run out).
  func.func private @crec(%cd: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %rec = scf.while : () -> !llvm.ptr {
      %r = sync.acquire crystal(%cd)
      %none = llvm.icmp "eq" %r, %z : !llvm.ptr
      scf.condition(%none) %r : !llvm.ptr
    } do {
    ^bb0(%r: !llvm.ptr):
      native.pause
      scf.yield
    }
    return %rec : !llvm.ptr
  }

  // Removes key from the cache set: the entry is retired (entry_free after
  // the domain's grace).
  func.func private @cache_unlink(%key: i64) {
    %s = func.call @cset() : () -> !llvm.ptr
    %cd = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
    %fl = native.irq_save
    %rec = func.call @crec(%cd) : (!llvm.ptr) -> !llvm.ptr
    %x = llvm.call @lfh_remove(%s, %rec, %key) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    sync.release crystal(%cd) %rec
    native.irq_restore %fl
    return
  }

  // Release function of the cache set: an unlinked entry after its grace.
  func.func private @entry_free(%e: !llvm.ptr) {
    %meta = layout.load %e, @dma_entry::@meta : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%meta) : (!llvm.ptr) -> ()
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    return
  }

  // Domain d's list of its entries (teardown), under @elock.
  func.func private @elist_add(%d: !llvm.ptr, %e: !llvm.ptr) {
    %l = layout.addr %d, @dma_domain::@elock : !llvm.ptr
    %h = layout.addr %d, @dma_domain::@entries : !llvm.ptr
    %n = layout.addr %e, @dma_entry::@all : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    llvm.call @il_push(%h, %n) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }
  // The owner's last access to d (dom_teardown may free d after it).
  func.func private @elist_del(%d: !llvm.ptr, %e: !llvm.ptr) {
    %l = layout.addr %d, @dma_domain::@elock : !llvm.ptr
    %n = layout.addr %e, @dma_entry::@all : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    llvm.call @il_remove(%n) : (!llvm.ptr) -> ()
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Reference to the live entry of key: (2, e) taken, (1, null) the entry
  // is being mapped or removed (retry), (0, null) none.  The reference
  // (refs + 1 by compare-and-exchange) is taken under the entry's
  // protection, so it never lands on a retired entry.
  func.func private @find_ref(%key: i64) -> (i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ready = layout.constant @DMA_READY
    %dead = layout.constant @DMA_DEAD
    %s = func.call @cset() : () -> !llvm.ptr
    %cd = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
    %fl = native.irq_save
    %rec = func.call @crec(%cd) : (!llvm.ptr) -> !llvm.ptr
    %n = llvm.call @lfh_find(%s, %rec, %key) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %found = llvm.icmp "ne" %n, %null : !llvm.ptr
    %r = scf.if %found -> (i64) {
      %sp = layout.addr %n, @dma_entry::@state : !llvm.ptr
      %w = scf.while (%k = %c0) : (i64) -> i64 {
        %pend = arith.cmpi eq, %k, %c0 : i64
        scf.condition(%pend) %k : i64
      } do {
      ^bb0(%k2: i64):
        %st = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %rb = arith.andi %st, %ready : i64
        %db = arith.andi %st, %dead : i64
        %isr = arith.cmpi ne, %rb, %c0 : i64
        %isd = arith.cmpi ne, %db, %c0 : i64
        %nd = arith.xori %isd, %true : i1
        %live = arith.andi %isr, %nd : i1
        %x = scf.if %live -> (i64) {
          %st1 = arith.addi %st, %c1 : i64
          %cx = llvm.cmpxchg %sp, %st, %st1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
          %y = arith.select %won, %c2, %c0 : i64
          scf.yield %y : i64
        } else {
          scf.yield %c1 : i64
        }
        scf.yield %x : i64
      }
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    sync.release crystal(%cd) %rec
    native.irq_restore %fl
    %hit = arith.cmpi eq, %r, %c2 : i64
    %e = llvm.select %hit, %n, %null : i1, !llvm.ptr
    return %r, %e : i64, !llvm.ptr
  }

  // True when [lo, end) meets a reserved range of the domain.
  func.func private @resv_hit(%d: !llvm.ptr, %lo: i64, %end: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %rl = layout.load %d, @dma_domain::@resv : !llvm.ptr -> !llvm.ptr
    %n = layout.load %d, @dma_domain::@nresv : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%hit = %false) -> (i1) : i64 {
      %re = func.call @resv_at(%rl, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %rlo = layout.load %re, @dma_resv::@lo : !llvm.ptr -> i64
      %rend = layout.load %re, @dma_resv::@end : !llvm.ptr -> i64
      %a = arith.cmpi ult, %lo, %rend : i64
      %b = arith.cmpi ult, %rlo, %end : i64
      %ov = arith.andi %a, %b : i1
      %h = arith.ori %hit, %ov : i1
      scf.yield %h : i1
    }
    return %r : i1
  }

  // A reference on the block [pa, pa + bytes): 0 and the entry, -EBUSY
  // (the block meets a reserved range), -ENOMEM or the IOMMU's errno.  A
  // hit is one lookup and one compare-and-exchange; a miss inserts an
  // entry that is not READY (others finding it wait), maps the block and
  // publishes READY; a lost insertion race retries as a hit.
  func.func private @cache_get(%d: !llvm.ptr, %pa: i64, %bytes: i64) -> (i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %m1 = arith.constant -1 : i64
    %dmabit = arith.constant 256 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %eexist = arith.constant -17 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %ready = layout.constant @DMA_READY
    %dead = layout.constant @DMA_DEAD
    %idx = layout.load %d, @dma_domain::@index : !llvm.ptr -> i64
    %key = func.call @ckey(%idx, %pa) : (i64, i64) -> i64
    // (result, entry, done)
    %w:3 = scf.while (%res = %c0, %ent = %null, %done = %false) : (i64, !llvm.ptr, i1) -> (i64, !llvm.ptr, i1) {
      %go = arith.xori %done, %true : i1
      scf.condition(%go) %res, %ent, %done : i64, !llvm.ptr, i1
    } do {
    ^bb0(%r0: i64, %e0: !llvm.ptr, %d0: i1):
      %f:2 = func.call @find_ref(%key) : (i64) -> (i64, !llvm.ptr)
      %hit = arith.cmpi eq, %f#0, %c2 : i64
      %busy = arith.cmpi eq, %f#0, %c1 : i64
      %y:3 = scf.if %hit -> (i64, !llvm.ptr, i1) {
        %ho = layout.offset @dma_cpu::@hits
        func.call @pc_add(%d, %ho, %c1) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c0, %f#1, %true : i64, !llvm.ptr, i1
      } else {
        %z:3 = scf.if %busy -> (i64, !llvm.ptr, i1) {
          native.pause
          scf.yield %c0, %null, %false : i64, !llvm.ptr, i1
        } else {
          %end = arith.addi %pa, %bytes : i64
          %rh = func.call @resv_hit(%d, %pa, %end) : (!llvm.ptr, i64, i64) -> i1
          %v:3 = scf.if %rh -> (i64, !llvm.ptr, i1) {
            scf.yield %ebusy, %null, %true : i64, !llvm.ptr, i1
          } else {
            %esz = layout.size @dma_entry
            %e = llvm.call @alloc_zeroed(%esz) : (i64) -> !llvm.ptr
            %en = llvm.icmp "eq" %e, %null : !llvm.ptr
            %u:3 = scf.if %en -> (i64, !llvm.ptr, i1) {
              scf.yield %enomem, %null, %true : i64, !llvm.ptr, i1
            } else {
              layout.store %key, %e, @lfh_node::@key : i64, !llvm.ptr
              layout.store %c1, %e, @dma_entry::@state : i64, !llvm.ptr
              layout.store %pa, %e, @dma_entry::@block : i64, !llvm.ptr
              layout.store %bytes, %e, @dma_entry::@bytes : i64, !llvm.ptr
              layout.store %d, %e, @dma_entry::@dom : !llvm.ptr, !llvm.ptr
              %s = func.call @cset() : () -> !llvm.ptr
              %cd = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
              %fl = native.irq_save
              %rec = func.call @crec(%cd) : (!llvm.ptr) -> !llvm.ptr
              %ins = llvm.call @lfh_insert(%s, %rec, %e, %e) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              sync.release crystal(%cd) %rec
              native.irq_restore %fl
              %lost = arith.cmpi eq, %ins, %eexist : i64
              %t:3 = scf.if %lost -> (i64, !llvm.ptr, i1) {
                // Another CPU inserted the block first: use its entry.
                llvm.call @free(%e) : (!llvm.ptr) -> ()
                scf.yield %c0, %null, %false : i64, !llvm.ptr, i1
              } else {
                %m = func.call @be_map(%d, %pa, %pa, %bytes, %c3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
                %mok = arith.cmpi eq, %m, %c0 : i64
                %sp = layout.addr %e, @dma_entry::@state : !llvm.ptr
                %q:3 = scf.if %mok -> (i64, !llvm.ptr, i1) {
                  %pfn = arith.shrui %pa, %c12 : i64
                  llvm.call @phys_desc_update(%pfn, %dmabit, %c0) : (i64, i64, i64) -> ()
                  func.call @elist_add(%d, %e) : (!llvm.ptr, !llvm.ptr) -> ()
                  %cp = layout.addr %d, @dma_domain::@cached : !llvm.ptr
                  %o = llvm.atomicrmw add %cp, %c1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
                  %mo = layout.offset @dma_cpu::@misses
                  func.call @pc_add(%d, %mo, %c1) : (!llvm.ptr, i64, i64) -> ()
                  %o2 = llvm.atomicrmw _or %sp, %ready release {alignment = 8 : i64} : !llvm.ptr, i64
                  scf.yield %c0, %e, %true : i64, !llvm.ptr, i1
                } else {
                  // Waiters see DEAD, then the removal; the entry is retired.
                  llvm.store %dead, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
                  func.call @cache_unlink(%key) : (i64) -> ()
                  scf.yield %m, %null, %true : i64, !llvm.ptr, i1
                }
                scf.yield %q#0, %q#1, %q#2 : i64, !llvm.ptr, i1
              }
              scf.yield %t#0, %t#1, %t#2 : i64, !llvm.ptr, i1
            }
            scf.yield %u#0, %u#1, %u#2 : i64, !llvm.ptr, i1
          }
          scf.yield %v#0, %v#1, %v#2 : i64, !llvm.ptr, i1
        }
        scf.yield %z#0, %z#1, %z#2 : i64, !llvm.ptr, i1
      }
      scf.yield %y#0, %y#1, %y#2 : i64, !llvm.ptr, i1
    }
    return %w#0, %w#1 : i64, !llvm.ptr
  }

  // Unmaps a dead entry's block owned by the caller (it set DEAD),
  // invalidates (VT-d) and removes it from the cache (retired), then from
  // d's entry list (the caller's last access to d).  On an unmap error the
  // entry is live again (READY, unreferenced, on no idle list).
  func.func private @drop_entry(%d: !llvm.ptr, %e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %ready = layout.constant @DMA_READY
    %pa = layout.load %e, @dma_entry::@block : !llvm.ptr -> i64
    %bytes = layout.load %e, @dma_entry::@bytes : !llvm.ptr -> i64
    %u = func.call @be_unmap(%d, %pa, %bytes) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %u, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
      %f = scf.if %v -> (i64) {
        %x = func.call @be_flush(%d, %pa, %bytes) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      // Unmapped and invalidated before it leaves the cache: whoever no
      // longer finds the block may reuse its memory.
      %key = layout.load %e, @lfh_node::@key : !llvm.ptr -> i64
      func.call @cache_unlink(%key) : (i64) -> ()
      %cp = layout.addr %d, @dma_domain::@cached : !llvm.ptr
      %o = llvm.atomicrmw add %cp, %m1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      func.call @elist_del(%d, %e) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %f : i64
    } else {
      %sp = layout.addr %e, @dma_entry::@state : !llvm.ptr
      llvm.store %ready, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %u : i64
    }
    return %r : i64
  }

  func.func private @say_err(%e: i64) {
    %c0 = arith.constant 0 : i64
    %m = llvm.mlir.addressof @m_unmap : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %e : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    func.call @nl() : () -> ()
    return
  }

  // Takes entry e (ONLRU) off the idle list of CPU record c (its lock held).
  func.func private @lru_take(%c: !llvm.ptr, %e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %n = layout.addr %e, @dma_entry::@lru : !llvm.ptr
    %linked = llvm.call @il_linked(%n) : (!llvm.ptr) -> i1
    scf.if %linked {
      llvm.call @il_remove(%n) : (!llvm.ptr) -> ()
      %bytes = layout.load %e, @dma_entry::@bytes : !llvm.ptr -> i64
      %pages = arith.shrui %bytes, %c12 : i64
      %ie = layout.load %c, @dma_cpu::@idle_entries : !llvm.ptr -> i64
      %ie1 = arith.subi %ie, %c1 : i64
      layout.store %ie1, %c, @dma_cpu::@idle_entries : i64, !llvm.ptr
      %ip = layout.load %c, @dma_cpu::@idle_pages : !llvm.ptr -> i64
      %ip1 = arith.subi %ip, %pages : i64
      layout.store %ip1, %c, @dma_cpu::@idle_pages : i64, !llvm.ptr
    }
    return
  }

  // Idle LRU of the calling CPU (header): an entry whose last reference
  // went is marked ONLRU (while still unreferenced and live) and pushed;
  // the list is then trimmed from its tail to its share of the domain's
  // bound (1024 entries / 16384 pages over the CPUs), entries revived
  // meanwhile only leaving the list.  At most 8 victims (DEAD, owned by
  // the caller) are written to out for drop_entry outside the list lock;
  // their count is returned.  Interrupts are disabled by the caller.
  func.func private @lru_add(%d: !llvm.ptr, %e: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %c1024 = arith.constant 1024 : i64
    %c16k = arith.constant 16384 : i64
    %true = arith.constant true
    %false = arith.constant false
    %refm = layout.constant @DMA_REFS
    %dead = layout.constant @DMA_DEAD
    %onlru = layout.constant @DMA_ONLRU
    %cpu = llvm.call @cpu_id() : () -> i64
    %c = func.call @dcpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %lk = layout.addr %c, @dma_cpu::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    // lru_cpu before ONLRU: whoever sees ONLRU finds the right list.
    layout.store %cpu, %e, @dma_entry::@lru_cpu : i64, !llvm.ptr
    %sp = layout.addr %e, @dma_entry::@state : !llvm.ptr
    %claimed = scf.while (%k = %c0) : (i64) -> i64 {
      %pend = arith.cmpi eq, %k, %c0 : i64
      scf.condition(%pend) %k : i64
    } do {
    ^bb0(%k2: i64):
      %st = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %refs = arith.andi %st, %refm : i64
      %fl = arith.ori %dead, %onlru : i64
      %bad0 = arith.andi %st, %fl : i64
      %idle0 = arith.cmpi eq, %refs, %c0 : i64
      %clean = arith.cmpi eq, %bad0, %c0 : i64
      %idle = arith.andi %idle0, %clean : i1
      %x = scf.if %idle -> (i64) {
        %st1 = arith.ori %st, %onlru : i64
        %cx = llvm.cmpxchg %sp, %st, %st1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
        %y = arith.select %won, %c1, %c0 : i64
        scf.yield %y : i64
      } else {
        %c2 = arith.constant 2 : i64
        scf.yield %c2 : i64
      }
      scf.yield %x : i64
    }
    %push = arith.cmpi eq, %claimed, %c1 : i64
    scf.if %push {
      %h = layout.addr %c, @dma_cpu::@lru : !llvm.ptr
      %n = layout.addr %e, @dma_entry::@lru : !llvm.ptr
      llvm.call @il_push(%h, %n) : (!llvm.ptr, !llvm.ptr) -> ()
      %bytes = layout.load %e, @dma_entry::@bytes : !llvm.ptr -> i64
      %pages = arith.shrui %bytes, %c12 : i64
      %ie = layout.load %c, @dma_cpu::@idle_entries : !llvm.ptr -> i64
      %ie1 = arith.addi %ie, %c1 : i64
      layout.store %ie1, %c, @dma_cpu::@idle_entries : i64, !llvm.ptr
      %ip = layout.load %c, @dma_cpu::@idle_pages : !llvm.ptr -> i64
      %ip1 = arith.addi %ip, %pages : i64
      layout.store %ip1, %c, @dma_cpu::@idle_pages : i64, !llvm.ptr
    }
    // This CPU's share of the bound.
    %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %nc0 = llvm.load %gc : !llvm.ptr -> i64
    %nc = arith.maxui %nc0, %c1 : i64
    %me0 = arith.divui %c1024, %nc : i64
    %maxe = arith.maxui %me0, %c64 : i64
    %mp0 = arith.divui %c16k, %nc : i64
    %c1k = arith.constant 1024 : i64
    %maxp = arith.maxui %mp0, %c1k : i64
    %h = layout.addr %c, @dma_cpu::@lru : !llvm.ptr
    %nv = scf.while (%k = %c0) : (i64) -> i64 {
      %ie = layout.load %c, @dma_cpu::@idle_entries : !llvm.ptr -> i64
      %ip = layout.load %c, @dma_cpu::@idle_pages : !llvm.ptr -> i64
      %oe = arith.cmpi ugt, %ie, %maxe : i64
      %op = arith.cmpi ugt, %ip, %maxp : i64
      %over = arith.ori %oe, %op : i1
      %room = arith.cmpi ult, %k, %c8 : i64
      %go = arith.andi %over, %room : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k2: i64):
      %ln = llvm.call @il_last(%h) : (!llvm.ptr) -> !llvm.ptr
      %off = layout.offset @dma_entry::@lru
      %neg = arith.subi %c0, %off : i64
      %t = llvm.getelementptr %ln[%neg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @lru_take(%c, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      %tsp = layout.addr %t, @dma_entry::@state : !llvm.ptr
      // 1: victim (DEAD now, ours); 0: revived or dead elsewhere, ONLRU
      // cleared; -1: retry.
      %m1 = arith.constant -1 : i64
      %out1 = scf.while (%v = %m1) : (i64) -> i64 {
        %pend = arith.cmpi slt, %v, %c0 : i64
        scf.condition(%pend) %v : i64
      } do {
      ^bb0(%v2: i64):
        %st = llvm.load %tsp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %refs = arith.andi %st, %refm : i64
        %db = arith.andi %st, %dead : i64
        %idle = arith.cmpi eq, %refs, %c0 : i64
        %alive = arith.cmpi eq, %db, %c0 : i64
        %kill = arith.andi %idle, %alive : i1
        %nl = arith.xori %onlru, %m1 : i64
        %st0 = arith.andi %st, %nl : i64
        %stk = arith.ori %st0, %dead : i64
        %want = arith.select %kill, %stk, %st0 : i64
        %cx = llvm.cmpxchg %tsp, %st, %want acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
        %ki = arith.extui %kill : i1 to i64
        %r = arith.select %won, %ki, %m1 : i64
        scf.yield %r : i64
      }
      %victim = arith.cmpi eq, %out1, %c1 : i64
      %k3 = scf.if %victim -> (i64) {
        %vp = llvm.getelementptr %out[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %vp : !llvm.ptr, !llvm.ptr
        %k4 = arith.addi %k2, %c1 : i64
        scf.yield %k4 : i64
      } else {
        scf.yield %k2 : i64
      }
      scf.yield %k3 : i64
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %nv : i64
  }

  // Unmaps the victims lru_add collected (outside every lock).
  func.func private @evict(%d: !llvm.ptr, %vs: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %vp = llvm.getelementptr %vs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %e = llvm.load %vp : !llvm.ptr -> !llvm.ptr
      %x = func.call @drop_entry(%d, %e) : (!llvm.ptr, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %x, %c0 : i64
      scf.if %bad {
        func.call @say_err(%x) : (i64) -> ()
      } else {
        %eo = layout.offset @dma_cpu::@evictions
        func.call @pc_add(%d, %eo, %c1) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  //===-- bounce pool (per-CPU slot magazines) -------------------------------===//

  // Magazine refill: a new 64 KiB chunk (at most 64 per domain), mapped
  // through the cache and pinned; its 32 slot records become the rounds.
  // 0 when the pool is full or memory runs out.  Interrupts disabled
  // (inside mag_get).
  func.func private @bounce_refill(%d: !llvm.ptr, %arg: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %chunk = arith.constant 65536 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cp = layout.addr %d, @dma_domain::@bounce_chunks : !llvm.ptr
    %old = llvm.atomicrmw add %cp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %room = arith.cmpi ult, %old, %c64 : i64
    %r = scf.if %room -> (i64) {
      %ssz = layout.size @dma_slot
      %metab = arith.muli %ssz, %c32 : i64
      %mem = llvm.call @alloc_zeroed(%chunk) : (i64) -> !llvm.ptr
      %meta = llvm.call @alloc_zeroed(%metab) : (i64) -> !llvm.ptr
      %b0 = llvm.icmp "eq" %mem, %null : !llvm.ptr
      %b1 = llvm.icmp "eq" %meta, %null : !llvm.ptr
      %bad = arith.ori %b0, %b1 : i1
      %got = scf.if %bad -> (i64) {
        llvm.call @free(%mem) : (!llvm.ptr) -> ()
        llvm.call @free(%meta) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        %pa = llvm.ptrtoint %mem : !llvm.ptr to i64
        %st:2 = func.call @cache_get(%d, %pa, %chunk) : (!llvm.ptr, i64, i64) -> (i64, !llvm.ptr)
        %ok = arith.cmpi eq, %st#0, %c0 : i64
        %g = scf.if %ok -> (i64) {
          layout.store %c3, %st#1, @dma_entry::@flags : i64, !llvm.ptr
          layout.store %meta, %st#1, @dma_entry::@meta : !llvm.ptr, !llvm.ptr
          %k = arith.minui %n, %c32 : i64
          scf.for %i = %c0 to %c32 step %c1 : i64 {
            %sl = func.call @slot_at(%meta, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %so = arith.shli %i, %c11 : i64
            %sa = arith.addi %pa, %so : i64
            layout.store %sa, %sl, @dma_slot::@addr : i64, !llvm.ptr
          }
          scf.for %i = %c0 to %k step %c1 : i64 {
            %sl = func.call @slot_at(%meta, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %si = llvm.ptrtoint %sl : !llvm.ptr to i64
            %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %si, %op : i64, !llvm.ptr
          }
          scf.yield %k : i64
        } else {
          llvm.call @free(%mem) : (!llvm.ptr) -> ()
          llvm.call @free(%meta) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %g : i64
      }
      %none = arith.cmpi eq, %got, %c0 : i64
      scf.if %none {
        %o = llvm.atomicrmw add %cp, %m1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      }
      scf.yield %got : i64
    } else {
      %o = llvm.atomicrmw add %cp, %m1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Magazine spill (draining at teardown): slots go with their chunks.
  func.func private @bounce_spill(%d: !llvm.ptr, %arg: i64, %rounds: !llvm.ptr, %n: i64) {
    return
  }
  func.func private @bounce_mnew(%d: !llvm.ptr, %arg: i64) -> !llvm.ptr {
    %c32 = arith.constant 32 : i64
    %b = llvm.call @mag_bytes(%c32) : (i64) -> i64
    %m = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    return %m : !llvm.ptr
  }
  func.func private @bounce_mfree(%d: !llvm.ptr, %arg: i64, %m: !llvm.ptr) {
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return
  }

  // A 2 KiB slot holding a copy of [ptr, ptr + len): its device address,
  // or -ENOSPC when no slot can be had.  The slot comes from the calling
  // CPU's magazine (interrupts disabled for the pop only); it is the
  // caller's until bounce_put, so the copy runs outside every lock.  The
  // copy is made for every direction: a DMA_FROM_DEVICE buffer is copied
  // back whole at unmap, so the bytes the device leaves unwritten must be
  // the buffer's own, not the previous user's of the slot (Linux
  // CVE-2022-0854, swiotlb commit aa6f8dcbab47 "rework fix info leak with
  // DMA_FROM_DEVICE").
  func.func private @bounce_get(%d: !llvm.ptr, %ptr: !llvm.ptr, %len: i64, %dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %dep = layout.addr %d, @dma_domain::@depot : !llvm.ptr
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %c = func.call @dcpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %pair = layout.addr %c, @dma_cpu::@bpair : !llvm.ptr
    %got = llvm.call @mag_get(%dep, %pair, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    native.irq_restore %fl
    %r = scf.if %got -> (i64) {
      %si = llvm.load %out : !llvm.ptr -> i64
      %sl = llvm.inttoptr %si : i64 to !llvm.ptr
      layout.store %ptr, %sl, @dma_slot::@orig : !llvm.ptr, !llvm.ptr
      layout.store %len, %sl, @dma_slot::@len : i64, !llvm.ptr
      layout.store %dir, %sl, @dma_slot::@dir : i64, !llvm.ptr
      %addr = layout.load %sl, @dma_slot::@addr : !llvm.ptr -> i64
      %dst = llvm.inttoptr %addr : i64 to !llvm.ptr
      %u = llvm.call @memcpy(%dst, %ptr, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %bo = layout.offset @dma_cpu::@bounce_used
      func.call @pc_add(%d, %bo, %c1) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %addr : i64
    } else {
      scf.yield %enospc : i64
    }
    return %r : i64
  }

  // Releases slot record sl: device-written data is copied back to the
  // original buffer (outside every lock), then the slot goes to the
  // calling CPU's magazine.
  func.func private @bounce_put(%d: !llvm.ptr, %sl: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %orig = layout.load %sl, @dma_slot::@orig : !llvm.ptr -> !llvm.ptr
    %len = layout.load %sl, @dma_slot::@len : !llvm.ptr -> i64
    %dir = layout.load %sl, @dma_slot::@dir : !llvm.ptr -> i64
    %addr = layout.load %sl, @dma_slot::@addr : !llvm.ptr -> i64
    %fromdev = arith.andi %dir, %c2 : i64
    %cp = arith.cmpi ne, %fromdev, %c0 : i64
    scf.if %cp {
      %src = llvm.inttoptr %addr : i64 to !llvm.ptr
      %u = llvm.call @memcpy(%orig, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %dep = layout.addr %d, @dma_domain::@depot : !llvm.ptr
    %si = llvm.ptrtoint %sl : !llvm.ptr to i64
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %c = func.call @dcpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
    %pair = layout.addr %c, @dma_cpu::@bpair : !llvm.ptr
    llvm.call @mag_put(%dep, %pair, %si) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    native.irq_restore %fl
    %bo = layout.offset @dma_cpu::@bounce_used
    func.call @pc_add(%d, %bo, %m1) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // The unmap of a device address in the identity window: a bounce slot
  // (its record, 1), a dropped cache reference (2, eviction victims done)
  // or nothing mapped there (0).  Under the entry's protection: the flags,
  // the slot record, the reference drop and, when it was the last, the
  // move onto the calling CPU's idle list.
  func.func private @window_put(%d: !llvm.ptr, %a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %refm = layout.constant @DMA_REFS
    %onlru = layout.constant @DMA_ONLRU
    %b = llvm.call @phys_block_of(%a) : (i64) -> i64
    %isblk = arith.cmpi sge, %b, %c0 : i64
    %r = scf.if %isblk -> (i64) {
      %hpfn = arith.shrui %b, %c5 : i64
      %head = arith.shli %hpfn, %c12 : i64
      %idx = layout.load %d, @dma_domain::@index : !llvm.ptr -> i64
      %key = func.call @ckey(%idx, %head) : (i64, i64) -> i64
      %vs = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
      %s = func.call @cset() : () -> !llvm.ptr
      %cd = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
      %fl = native.irq_save
      %rec = func.call @crec(%cd) : (!llvm.ptr) -> !llvm.ptr
      %e = llvm.call @lfh_find(%s, %rec, %key) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %en = llvm.icmp "eq" %e, %null : !llvm.ptr
      // (kind, slot record, victims)
      %x:3 = scf.if %en -> (i64, !llvm.ptr, i64) {
        scf.yield %c0, %null, %c0 : i64, !llvm.ptr, i64
      } else {
        %f = layout.load %e, @dma_entry::@flags : !llvm.ptr -> i64
        %bb = arith.andi %f, %c2 : i64
        %bounce = arith.cmpi ne, %bb, %c0 : i64
        %y:3 = scf.if %bounce -> (i64, !llvm.ptr, i64) {
          %base = layout.load %e, @dma_entry::@block : !llvm.ptr -> i64
          %off = arith.subi %a, %base : i64
          %slot = arith.shrui %off, %c11 : i64
          %meta = layout.load %e, @dma_entry::@meta : !llvm.ptr -> !llvm.ptr
          %sl = func.call @slot_at(%meta, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.yield %c1, %sl, %c0 : i64, !llvm.ptr, i64
        } else {
          %sp = layout.addr %e, @dma_entry::@state : !llvm.ptr
          %old = llvm.atomicrmw sub %sp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
          %refs = arith.andi %old, %refm : i64
          %last = arith.cmpi eq, %refs, %c1 : i64
          %ol = arith.andi %old, %onlru : i64
          %off = arith.cmpi eq, %ol, %c0 : i64
          %pin = arith.andi %f, %c1 : i64
          %np = arith.cmpi eq, %pin, %c0 : i64
          %l0 = arith.andi %last, %off : i1
          %idle = arith.andi %l0, %np : i1
          %n = scf.if %idle -> (i64) {
            %k = func.call @lru_add(%d, %e, %vs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
            scf.yield %k : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %c2, %null, %n : i64, !llvm.ptr, i64
        }
        scf.yield %y#0, %y#1, %y#2 : i64, !llvm.ptr, i64
      }
      sync.release crystal(%cd) %rec
      native.irq_restore %fl
      %isb = arith.cmpi eq, %x#0, %c1 : i64
      scf.if %isb {
        func.call @bounce_put(%d, %x#1) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      func.call @evict(%d, %vs, %x#2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %x#0 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // True when block pa is in domain d's cache.
  func.func private @cached_in(%d: !llvm.ptr, %pa: i64) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %idx = layout.load %d, @dma_domain::@index : !llvm.ptr -> i64
    %key = func.call @ckey(%idx, %pa) : (i64, i64) -> i64
    %s = func.call @cset() : () -> !llvm.ptr
    %cd = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
    %fl = native.irq_save
    %rec = func.call @crec(%cd) : (!llvm.ptr) -> !llvm.ptr
    %e = llvm.call @lfh_find(%s, %rec, %key) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    sync.release crystal(%cd) %rec
    native.irq_restore %fl
    %r = llvm.icmp "ne" %e, %null : !llvm.ptr
    return %r : i1
  }

  //===-- API ---------------------------------------------------------------===//

  // The boot argument iommu.strict=1 (core/cmdline.mlir boot_arg).
  func.func private @strict_boot() -> i1 {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %one = arith.constant 49 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %key = llvm.mlir.addressof @k_strict : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %v = llvm.call @boot_arg(%key, %c12, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %v, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %n = llvm.load %lenp : !llvm.ptr -> i64
      %n1 = arith.cmpi eq, %n, %c1 : i64
      %b = llvm.load %v : !llvm.ptr -> i8
      %is1 = arith.cmpi eq, %b, %one : i8
      %y = arith.andi %n1, %is1 : i1
      scf.yield %y : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  //===-- IOMMU group table (dma_lock) --------------------------------------===//

  // Slot i of the group table.
  func.func private @grp_at(%i: i64) -> !llvm.ptr {
    %sz = layout.size @dma_grp
    %o = arith.muli %i, %sz : i64
    %g = llvm.mlir.addressof @grp_tab : !llvm.ptr
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // The slot of group `key` in use (building, live or failed; not dying),
  // or -1 (dma_lock held).  O(DMA_GROUPS).
  func.func private @grp_find(%key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @DMA_GROUPS
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %s = func.call @grp_at(%i) : (i64) -> !llvm.ptr
      %st = layout.load %s, @dma_grp::@state : !llvm.ptr -> i64
      %k = layout.load %s, @dma_grp::@key : !llvm.ptr -> i64
      %dying = layout.constant @DMA_GRP_DYING
      %u0 = arith.cmpi ne, %st, %c0 : i64
      %u1 = arith.cmpi ne, %st, %dying : i64
      %used = arith.andi %u0, %u1 : i1
      %same = arith.cmpi eq, %k, %key : i64
      %hit0 = arith.andi %used, %same : i1
      %none = arith.cmpi slt, %acc, %c0 : i64
      %hit = arith.andi %hit0, %none : i1
      %x = arith.select %hit, %i, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // A free slot, or -1 (dma_lock held).
  func.func private @grp_free_slot() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @DMA_GROUPS
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %s = func.call @grp_at(%i) : (i64) -> !llvm.ptr
      %st = layout.load %s, @dma_grp::@state : !llvm.ptr -> i64
      %free = arith.cmpi eq, %st, %c0 : i64
      %none = arith.cmpi slt, %acc, %c0 : i64
      %hit = arith.andi %free, %none : i1
      %x = arith.select %hit, %i, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Drops one device's hold on group slot i; the last one returns its live
  // domain to tear down (the slot DYING until grp_release), else null (a
  // failed slot is free at once).
  func.func private @grp_put(%i: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = func.call @grp_at(%i) : (i64) -> !llvm.ptr
    %l = llvm.mlir.addressof @dma_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    %n = layout.load %s, @dma_grp::@devices : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %s, @dma_grp::@devices : i64, !llvm.ptr
    %last = arith.cmpi eq, %n1, %c0 : i64
    %d = scf.if %last -> (!llvm.ptr) {
      %st = layout.load %s, @dma_grp::@state : !llvm.ptr -> i64
      %live = layout.constant @DMA_GRP_LIVE
      %isl = arith.cmpi eq, %st, %live : i64
      %dd = layout.load %s, @dma_grp::@dom : !llvm.ptr -> !llvm.ptr
      // A live domain's slot stays DYING until dom_teardown has removed
      // its cache entries (their keys carry the slot index).
      %dying = layout.constant @DMA_GRP_DYING
      %nst = arith.select %isl, %dying, %c0 : i64
      layout.store %nst, %s, @dma_grp::@state atomic release : i64, !llvm.ptr
      %x = llvm.select %isl, %dd, %null : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return %d : !llvm.ptr
  }

  // Frees group slot i after its domain's teardown.
  func.func private @grp_release(%i: i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = func.call @grp_at(%i) : (i64) -> !llvm.ptr
    %l = llvm.mlir.addressof @dma_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    layout.store %null, %s, @dma_grp::@dom : !llvm.ptr, !llvm.ptr
    layout.store %c0, %s, @dma_grp::@state atomic release : i64, !llvm.ptr
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Builds the DMA domain of the group in slot i for its first device rid
  // (outside dma_lock), attached to rid: 0 and the domain, 1 (direct: the
  // virtio-iommu does not manage rid) or an errno.
  func.func private @grp_build(%i: i64, %rid: i64, %key: i64, %byvtd: i1) -> (i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %out : !llvm.ptr, !llvm.ptr
    %x:2 = scf.if %byvtd -> (i64, !llvm.ptr) {
      %e = func.call @vtd_dom(%rid, %key, %i, %out) : (i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %y:2 = scf.if %ok -> (i64, !llvm.ptr) {
        %d = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %vdi = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
        %vd = llvm.inttoptr %vdi : i64 to !llvm.ptr
        %a = llvm.call @vtd_domain_attach(%vd, %rid) : (!llvm.ptr, i64) -> i64
        %aok = arith.cmpi eq, %a, %c0 : i64
        %z = scf.if %aok -> (!llvm.ptr) {
          scf.yield %d : !llvm.ptr
        } else {
          %ar = layout.load %d, @dma_domain::@arena : !llvm.ptr -> !llvm.ptr
          llvm.call @iova_destroy(%ar) : (!llvm.ptr) -> ()
          %f = llvm.call @vtd_domain_free(%vd) : (!llvm.ptr) -> i64
          func.call @dom_mem_free(%d) : (!llvm.ptr) -> ()
          scf.yield %null : !llvm.ptr
        }
        scf.yield %a, %z : i64, !llvm.ptr
      } else {
        scf.yield %e, %null : i64, !llvm.ptr
      }
      scf.yield %y#0, %y#1 : i64, !llvm.ptr
    } else {
      %e = func.call @vio_dom(%rid, %key, %i, %out) : (i64, i64, i64, !llvm.ptr) -> i64
      %d = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %unmanaged = arith.cmpi eq, %e, %enoent : i64
      %e2 = arith.select %unmanaged, %c1, %e : i64
      scf.yield %e2, %d : i64, !llvm.ptr
    }
    return %x#0, %x#1 : i64, !llvm.ptr
  }

  // Attaches rid to the live domain d of its group: 0 | errno.
  func.func private @be_attach(%d: !llvm.ptr, %rid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
    %a = scf.if %v -> (i64) {
      %vdi = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
      %vd = llvm.inttoptr %vdi : i64 to !llvm.ptr
      %x = llvm.call @vtd_domain_attach(%vd, %rid) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %id = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
      %x = llvm.call @viommu_attach(%id, %rid, %c0) : (i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %a : i64
  }

  // Waits for the creator of group slot s to publish it (state no longer
  // BUILDING): yields the CPU when the caller may block, else spins.
  func.func private @grp_wait(%s: !llvm.ptr) -> i64 {
    %building = layout.constant @DMA_GRP_BUILDING
    %st = scf.while : () -> i64 {
      %x = layout.load %s, @dma_grp::@state atomic acquire : !llvm.ptr -> i64
      %b = arith.cmpi eq, %x, %building : i64
      scf.condition(%b) %x : i64
    } do {
    ^bb0(%x: i64):
      %may = llvm.call @sched_may_block() : () -> i1
      scf.if %may {
        llvm.call @sched_yield() : () -> ()
      } else {
        native.pause
      }
      scf.yield
    }
    return %st : i64
  }

  func.func @dma_attach(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %have = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %hn = llvm.icmp "eq" %have, %null : !llvm.ptr
    %rid = func.call @rid_of(%pci) : (!llvm.ptr) -> i64
    // Which IOMMU, decided before any lock: VT-d when a unit translates
    // rid, else virtio-iommu when one is bound, else direct.
    %own = llvm.call @vtd_owner(%rid) : (i64) -> i64
    %byvtd = arith.cmpi sge, %own, %c0 : i64
    %vf = llvm.call @viommu_features() : () -> i64
    %vio = arith.cmpi ne, %vf, %c0 : i64
    %some = arith.ori %byvtd, %vio : i1
    %go = arith.andi %hn, %some : i1
    %r = scf.if %go -> (i64) {
      %key = func.call @group_key(%rid) : (i64) -> i64
      // dma_lock: the group table only (lookup, slot claim, device count).
      %l = llvm.mlir.addressof @dma_lock : !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
      // The mapping cache set, created with the first domain.
      %cs0 = func.call @cset() : () -> !llvm.ptr
      %nocs = llvm.icmp "eq" %cs0, %null : !llvm.ptr
      scf.if %nocs {
        %bits = layout.constant @DMA_CACHE_BITS
        %ef = work.fn_addr @entry_free
        %ns = llvm.call @lfh_new(%bits, %ef) : (i64, !llvm.ptr) -> !llvm.ptr
        %gcs = llvm.mlir.addressof @cache_set : !llvm.ptr
        llvm.store %ns, %gcs atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      }
      %csn = func.call @cset() : () -> !llvm.ptr
      %hascs = llvm.icmp "ne" %csn, %null : !llvm.ptr
      %i0 = func.call @grp_find(%key) : (i64) -> i64
      %fresh = arith.cmpi slt, %i0, %c0 : i64
      %claim:2 = scf.if %fresh -> (i64, i1) {
        %f0 = func.call @grp_free_slot() : () -> i64
        %m1 = arith.constant -1 : i64
        %f = arith.select %hascs, %f0, %m1 : i64
        %ok = arith.cmpi sge, %f, %c0 : i64
        scf.if %ok {
          %s = func.call @grp_at(%f) : (i64) -> !llvm.ptr
          %building = layout.constant @DMA_GRP_BUILDING
          layout.store %key, %s, @dma_grp::@key : i64, !llvm.ptr
          layout.store %c1, %s, @dma_grp::@devices : i64, !llvm.ptr
          layout.store %null, %s, @dma_grp::@dom : !llvm.ptr, !llvm.ptr
          layout.store %building, %s, @dma_grp::@state atomic release : i64, !llvm.ptr
        }
        scf.yield %f, %ok : i64, i1
      } else {
        %s = func.call @grp_at(%i0) : (i64) -> !llvm.ptr
        %n = layout.load %s, @dma_grp::@devices : !llvm.ptr -> i64
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %s, @dma_grp::@devices : i64, !llvm.ptr
        %f = arith.constant false
        scf.yield %i0, %f : i64, i1
      }
      func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
      %slot = arith.cmpi sge, %claim#0, %c0 : i64
      // 0 attached to d, 1 direct, < 0 error.
      %res:2 = scf.if %slot -> (i64, !llvm.ptr) {
        %s = func.call @grp_at(%claim#0) : (i64) -> !llvm.ptr
        %y:2 = scf.if %claim#1 -> (i64, !llvm.ptr) {
          // Creator: the domain is built and its first device attached
          // outside dma_lock; the state word publishes it.
          %b:2 = func.call @grp_build(%claim#0, %rid, %key, %byvtd) : (i64, i64, i64, i1) -> (i64, !llvm.ptr)
          %ok = arith.cmpi eq, %b#0, %c0 : i64
          scf.if %ok {
            layout.store %b#1, %s, @dma_grp::@dom : !llvm.ptr, !llvm.ptr
            %live = layout.constant @DMA_GRP_LIVE
            layout.store %live, %s, @dma_grp::@state atomic release : i64, !llvm.ptr
          } else {
            layout.store %b#0, %s, @dma_grp::@err : i64, !llvm.ptr
            %failed = layout.constant @DMA_GRP_FAILED
            layout.store %failed, %s, @dma_grp::@state atomic release : i64, !llvm.ptr
          }
          scf.yield %b#0, %b#1 : i64, !llvm.ptr
        } else {
          %st = func.call @grp_wait(%s) : (!llvm.ptr) -> i64
          %live = layout.constant @DMA_GRP_LIVE
          %isl = arith.cmpi eq, %st, %live : i64
          %z:2 = scf.if %isl -> (i64, !llvm.ptr) {
            %d = layout.load %s, @dma_grp::@dom : !llvm.ptr -> !llvm.ptr
            %a = func.call @be_attach(%d, %rid) : (!llvm.ptr, i64) -> i64
            scf.yield %a, %d : i64, !llvm.ptr
          } else {
            %e = layout.load %s, @dma_grp::@err : !llvm.ptr -> i64
            scf.yield %e, %null : i64, !llvm.ptr
          }
          scf.yield %z#0, %z#1 : i64, !llvm.ptr
        }
        %attached = arith.cmpi eq, %y#0, %c0 : i64
        scf.if %attached {
          %q = layout.addr %pci, @pci::@domain : !llvm.ptr
          llvm.store %y#1, %q atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        } else {
          // This device holds no part of the group: drop its hold (the
          // last holder of a failed group frees the slot).
          %td = func.call @grp_put(%claim#0) : (i64) -> !llvm.ptr
          %tdn = llvm.icmp "ne" %td, %null : !llvm.ptr
          scf.if %tdn {
            %z = func.call @dom_teardown(%td) : (!llvm.ptr) -> i64
          }
        }
        scf.yield %y#0, %y#1 : i64, !llvm.ptr
      } else {
        scf.yield %enospc, %null : i64, !llvm.ptr
      }
      %attached = arith.cmpi eq, %res#0, %c0 : i64
      scf.if %attached {
        func.call @say(%rid, %res#1) : (i64, !llvm.ptr) -> ()
        %strict = func.call @strict_boot() : () -> i1
        scf.if %strict {
          %sr = func.call @dma_set_strict(%pci, %strict) : (!llvm.ptr, i1) -> i64
          %md = llvm.mlir.addressof @m_dom : !llvm.ptr
          llvm.call @puts(%md) : (!llvm.ptr) -> ()
          llvm.call @puthex(%rid) : (i64) -> ()
          %ms = llvm.mlir.addressof @m_strict : !llvm.ptr
          llvm.call @puts(%ms) : (!llvm.ptr) -> ()
        }
      }
      %bad = arith.cmpi slt, %res#0, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @puts(%mf) : (!llvm.ptr) -> ()
        llvm.call @puthex(%rid) : (i64) -> ()
        %me = llvm.mlir.addressof @m_err : !llvm.ptr
        llvm.call @puts(%me) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %res#0 : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        func.call @nl() : () -> ()
      }
      // 1 translated, 0 direct, errno.
      %direct = arith.cmpi eq, %res#0, %c1 : i64
      %v0 = arith.select %direct, %c0, %res#0 : i64
      %v1 = arith.select %attached, %c1, %v0 : i64
      scf.yield %v1 : i64
    } else {
      // Attached already (1), or no IOMMU translates the device (0).
      %v = arith.select %hn, %c0, %c1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @dma_bypass(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %vf = llvm.call @viommu_features() : () -> i64
    %bc = arith.andi %vf, %c64 : i64
    %has = arith.cmpi ne, %bc, %c0 : i64
    %r = scf.if %has -> (i64) {
      // The shared bypass domain: the first caller's id is published by
      // compare-and-exchange (a racing caller's spare id stays unused).
      %g = llvm.mlir.addressof @bypass_dom : !llvm.ptr
      %d0 = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %none = arith.cmpi slt, %d0, %c0 : i64
      %d = scf.if %none -> (i64) {
        %n = llvm.call @viommu_domain_alloc() : () -> i64
        %ok = arith.cmpi sge, %n, %c0 : i64
        %x = scf.if %ok -> (i64) {
          %cx = llvm.cmpxchg %g, %m1, %n acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
          %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
          %cur = llvm.extractvalue %cx[0] : !llvm.struct<(i64, i1)>
          %y = arith.select %won, %n, %cur : i64
          scf.yield %y : i64
        } else {
          scf.yield %n : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %d0 : i64
      }
      %dok = arith.cmpi sge, %d, %c0 : i64
      %x = scf.if %dok -> (i64) {
        %rid = func.call @rid_of(%pci) : (!llvm.ptr) -> i64
        %a = llvm.call @viommu_attach(%d, %rid, %c1) : (i64, i64, i64) -> i64
        // -ENOENT: the virtio-iommu does not manage this endpoint.
        %unmanaged = arith.cmpi eq, %a, %enoent : i64
        %y = arith.select %unmanaged, %c0, %a : i64
        scf.yield %y : i64
      } else {
        scf.yield %d : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Tears down a domain whose last device has left (outside dma_lock; its
  // group slot is DYING: no attach finds it, page releases still may).
  // Every cache entry is taken (DEAD) and removed, or, when another CPU
  // owns its removal, waited for until that owner unlinked it; bounce
  // chunks are freed, cached blocks keep the DMA bit as a hint
  // (dma_page_release finds no domain caching them and clears it).  Then
  // pending deferred frees complete, the IOMMU side is released (VT-d:
  // IOTLB invalidated, tables and domain id freed), the IOVA arena and the
  // domain's memory go, and the slot is free again.
  func.func private @dom_teardown(%d: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %dmabit = arith.constant 256 : i64
    %t = layout.addr %d, @dma_domain::@timer : !llvm.ptr
    %tc = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
    %lk = layout.addr %d, @dma_domain::@elock : !llvm.ptr
    %h = layout.addr %d, @dma_domain::@entries : !llvm.ptr
    %off = layout.offset @dma_entry::@all
    %neg = arith.subi %c0, %off : i64
    scf.while : () -> () {
      %fl = func.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %n = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
      func.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      %more = llvm.icmp "ne" %n, %null : !llvm.ptr
      scf.if %more {
        %e = llvm.getelementptr %n[%neg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %key = layout.load %e, @lfh_node::@key : !llvm.ptr -> i64
        %k:2 = func.call @find_kill(%key) : (i64) -> (i64, !llvm.ptr)
        %mine = arith.cmpi eq, %k#0, %c2 : i64
        scf.if %mine {
          %fl2 = layout.load %e, @dma_entry::@flags : !llvm.ptr -> i64
          %bb = arith.andi %fl2, %c2 : i64
          %bounce = arith.cmpi ne, %bb, %c0 : i64
          func.call @cache_unlink(%key) : (i64) -> ()
          scf.if %bounce {
            // The chunk is this domain's alone: clear its DMA bit, free it.
            %pa = layout.load %e, @dma_entry::@block : !llvm.ptr -> i64
            %pfn = arith.shrui %pa, %c12 : i64
            llvm.call @phys_desc_update(%pfn, %c0, %dmabit) : (i64, i64, i64) -> ()
            %mem = llvm.inttoptr %pa : i64 to !llvm.ptr
            llvm.call @free(%mem) : (!llvm.ptr) -> ()
          }
          func.call @elist_del(%d, %e) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          // Its owner unlinks it when done.
          native.pause
        }
      }
      scf.condition(%more)
    } do {
      scf.yield
    }
    %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
    %fr = scf.if %v -> (i64) {
      %x = func.call @fq_drain(%d) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %be = scf.if %v -> (i64) {
      %vdi = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
      %vd = llvm.inttoptr %vdi : i64 to !llvm.ptr
      %x = llvm.call @vtd_domain_free(%vd) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      // virtio-iommu: the device destroys a domain with its last endpoint.
      scf.yield %c0 : i64
    }
    %a = layout.load %d, @dma_domain::@arena : !llvm.ptr -> !llvm.ptr
    llvm.call @iova_destroy(%a) : (!llvm.ptr) -> ()
    %i = layout.load %d, @dma_domain::@index : !llvm.ptr -> i64
    func.call @dom_mem_free(%d) : (!llvm.ptr) -> ()
    func.call @grp_release(%i) : (i64) -> ()
    %fok = arith.cmpi eq, %fr, %c0 : i64
    %r = arith.select %fok, %be, %fr : i64
    return %r : i64
  }

  func.func @dma_detach(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %dn -> (i64) {
      scf.yield %enodev : i64
    } else {
      // The IOMMU side outside dma_lock; the group table only to drop the
      // device's hold.
      %rid = func.call @rid_of(%pci) : (!llvm.ptr) -> i64
      %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
      %x = scf.if %v -> (i64) {
        %vdi = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
        %vd = llvm.inttoptr %vdi : i64 to !llvm.ptr
        %y = llvm.call @vtd_domain_detach(%vd, %rid) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        %id = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
        %y = llvm.call @viommu_detach(%id, %rid) : (i64, i64) -> i64
        %gone = arith.cmpi eq, %y, %enodev : i64
        %y2 = arith.select %gone, %c0, %y : i64
        scf.yield %y2 : i64
      }
      %ok = arith.cmpi eq, %x, %c0 : i64
      %res = scf.if %ok -> (i64) {
        %q = layout.addr %pci, @pci::@domain : !llvm.ptr
        llvm.store %null, %q atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %i = layout.load %d, @dma_domain::@index : !llvm.ptr -> i64
        %td = func.call @grp_put(%i) : (i64) -> !llvm.ptr
        %last = llvm.icmp "ne" %td, %null : !llvm.ptr
        %t = scf.if %last -> (i64) {
          %z = func.call @dom_teardown(%td) : (!llvm.ptr) -> i64
          scf.yield %z : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %t : i64
      } else {
        scf.yield %x : i64
      }
      scf.yield %res : i64
    }
    return %r : i64
  }

  func.func @dma_translated(%pci: !llvm.ptr) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %t = arith.constant true
    %r = arith.xori %dn, %t : i1
    return %r : i1
  }

  // Transient mapping of [pa, pa + len) in the arena.
  func.func private @map_transient(%d: !llvm.ptr, %pa: i64, %len: i64, %prot: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = layout.load %d, @dma_domain::@gshift : !llvm.ptr -> i64
    %end = arith.addi %pa, %len : i64
    %pfirst, %n = func.call @granules(%d, %pa, %end) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %u = func.call @range_alloc(%d, %n, %pfirst) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi sge, %u, %c0 : i64
    %x = scf.if %ok -> (i64) {
      %iova = arith.shli %u, %g : i64
      %base = arith.shli %pfirst, %g : i64
      %bytes = arith.shli %n, %g : i64
      %m = func.call @be_map(%d, %iova, %base, %bytes, %prot) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %mok = arith.cmpi eq, %m, %c0 : i64
      %y = scf.if %mok -> (i64) {
        %off = arith.subi %pa, %base : i64
        %dev = arith.addi %iova, %off : i64
        scf.yield %dev : i64
      } else {
        func.call @range_free(%d, %u, %n) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %m : i64
      }
      scf.yield %y : i64
    } else {
      scf.yield %u : i64
    }
    return %x : i64
  }

  // Cache or bounce mapping in the identity window: (device address or
  // errno, true) when one applied, (_, false) to map transiently.
  func.func private @map_window(%d: !llvm.ptr, %ptr: !llvm.ptr, %pa: i64, %len: i64, %dir: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %c31 = arith.constant 31 : i64
    %c2048 = arith.constant 2048 : i64
    %page = arith.constant 4096 : i64
    %ebusy = arith.constant -16 : i64
    %enospc = arith.constant -28 : i64
    %true = arith.constant true
    %false = arith.constant false
    %b = llvm.call @phys_block_of(%pa) : (i64) -> i64
    %isblk = arith.cmpi sge, %b, %c0 : i64
    %hpfn = arith.shrui %b, %c5 : i64
    %head = arith.shli %hpfn, %c12 : i64
    %order = arith.andi %b, %c31 : i64
    %bytes = arith.shli %page, %order : i64
    %end = arith.addi %pa, %len : i64
    %bend = arith.addi %head, %bytes : i64
    %fits = arith.cmpi ule, %end, %bend : i64
    %g = layout.load %d, @dma_domain::@gshift : !llvm.ptr -> i64
    %gs = arith.shli %c1, %g : i64
    %gran = arith.cmpi uge, %bytes, %gs : i64
    // The buffer starts its block (it is the allocation) or the block is
    // a designated DMA pool; anything else inside a block (a stack frame, a
    // field of a larger object) must not expose the rest of the block.
    %c0a = arith.andi %isblk, %fits : i1
    %c0b = arith.andi %c0a, %gran : i1
    %atstart = arith.cmpi eq, %pa, %head : i64
    %pooled = scf.if %c0b -> (i1) {
      %hd = llvm.call @phys_desc_get(%hpfn) : (i64) -> i64
      %poolbit = arith.constant 512 : i64
      %pb = arith.andi %hd, %poolbit : i64
      %isp = arith.cmpi ne, %pb, %c0 : i64
      scf.yield %isp : i1
    } else {
      scf.yield %false : i1
    }
    %owner = arith.ori %atstart, %pooled : i1
    %cacheable = arith.andi %c0b, %owner : i1
    %r:2 = scf.if %cacheable -> (i64, i1) {
      %st:2 = func.call @cache_get(%d, %head, %bytes) : (!llvm.ptr, i64, i64) -> (i64, !llvm.ptr)
      %ok = arith.cmpi eq, %st#0, %c0 : i64
      %busy = arith.cmpi eq, %st#0, %ebusy : i64
      %v = arith.select %ok, %pa, %st#0 : i64
      %done = arith.xori %busy, %true : i1
      scf.yield %v, %done : i64, i1
    } else {
      %small = arith.cmpi ule, %len, %c2048 : i64
      %y:2 = scf.if %small -> (i64, i1) {
        %x = func.call @bounce_get(%d, %ptr, %len, %dir) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %full = arith.cmpi eq, %x, %enospc : i64
        %done = arith.xori %full, %true : i1
        scf.yield %x, %done : i64, i1
      } else {
        scf.yield %c0, %false : i64, i1
      }
      scf.yield %y#0, %y#1 : i64, i1
    }
    return %r#0, %r#1 : i64, i1
  }

  // Physical address of a buffer: kernel stacks live above the identity
  // map (mm/paging.mlir) and are translated through the page tables (one
  // contiguous block per stack); negative when unmapped.
  func.func private @buf_pa(%ptr: !llvm.ptr) -> i64 {
    %va = llvm.ptrtoint %ptr : !llvm.ptr to i64
    %kb = layout.constant @KSTACK_BASE
    %onstack = arith.cmpi uge, %va, %kb : i64
    %pa = scf.if %onstack -> (i64) {
      %t = llvm.call @paging_translate(%va) : (i64) -> i64
      scf.yield %t : i64
    } else {
      scf.yield %va : i64
    }
    return %pa : i64
  }

  // Unmaps the runs runs[0..n) (@viommu_run) of domain d: VT-d clears
  // their leaves and invalidates their span once, virtio-iommu sends one
  // batch of UNMAPs.  0 or the first error.
  func.func private @be_unmap_runs(%d: !llvm.ptr, %runs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant -1 : i64
    %rsz = layout.size @viommu_run
    %none = arith.cmpi eq, %n, %c0 : i64
    %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = scf.if %v -> (i64) {
        %m:3 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0, %lo = %max, %hi = %c0) -> (i64, i64, i64) : i64 {
          %o = arith.muli %i, %rsz : i64
          %rp = llvm.getelementptr %runs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %iova = layout.load %rp, @viommu_run::@iova : !llvm.ptr -> i64
          %len = layout.load %rp, @viommu_run::@len : !llvm.ptr -> i64
          %e = func.call @be_unmap(%d, %iova, %len) : (!llvm.ptr, i64, i64) -> i64
          %clean = arith.cmpi eq, %err, %c0 : i64
          %e1 = arith.select %clean, %e, %err : i64
          %end = arith.addi %iova, %len : i64
          %lo1 = arith.minui %lo, %iova : i64
          %hi1 = arith.maxui %hi, %end : i64
          scf.yield %e1, %lo1, %hi1 : i64, i64, i64
        }
        %span = arith.subi %m#2, %m#1 : i64
        %f = func.call @be_flush(%d, %m#1, %span) : (!llvm.ptr, i64, i64) -> i64
        %clean = arith.cmpi eq, %m#0, %c0 : i64
        %e = arith.select %clean, %f, %m#0 : i64
        scf.yield %e : i64
      } else {
        %id = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
        %y = llvm.call @viommu_unmap_batch(%id, %runs, %n) : (i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Maps the runs runs[0..n) (@viommu_run {iova, pa, len}) of domain d
  // with access prot: VT-d writes each run's leaves (no round trip),
  // virtio-iommu sends them as one batch of MAP requests
  // (viommu_map_batch).  0, or an errno with none of them mapped.
  func.func private @be_map_runs(%d: !llvm.ptr, %runs: !llvm.ptr, %n: i64, %prot: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rsz = layout.size @viommu_run
    %none = arith.cmpi eq, %n, %c0 : i64
    %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = scf.if %v -> (i64) {
        // (error, runs mapped)
        %m:2 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0, %k = %c0) -> (i64, i64) : i64 {
          %clean = arith.cmpi eq, %err, %c0 : i64
          %y:2 = scf.if %clean -> (i64, i64) {
            %o = arith.muli %i, %rsz : i64
            %rp = llvm.getelementptr %runs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %iova = layout.load %rp, @viommu_run::@iova : !llvm.ptr -> i64
            %pa = layout.load %rp, @viommu_run::@pa : !llvm.ptr -> i64
            %len = layout.load %rp, @viommu_run::@len : !llvm.ptr -> i64
            %e = func.call @be_map(%d, %iova, %pa, %len, %prot) : (!llvm.ptr, i64, i64, i64, i64) -> i64
            %ok = arith.cmpi eq, %e, %c0 : i64
            %k1 = arith.addi %k, %c1 : i64
            %kk = arith.select %ok, %k1, %k : i64
            scf.yield %e, %kk : i64, i64
          } else {
            scf.yield %err, %k : i64, i64
          }
          scf.yield %y#0, %y#1 : i64, i64
        }
        %bad = arith.cmpi ne, %m#0, %c0 : i64
        scf.if %bad {
          %u = func.call @be_unmap_runs(%d, %runs, %m#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        }
        scf.yield %m#0 : i64
      } else {
        %id = layout.load %d, @dma_domain::@backend : !llvm.ptr -> i64
        %y = llvm.call @viommu_map_batch(%id, %runs, %n, %prot) : (i64, !llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @dma_map(%pci: !llvm.ptr, %ptr: !llvm.ptr, %len: i64, %dir: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %pa = func.call @buf_pa(%ptr) : (!llvm.ptr) -> i64
    %unmapped = arith.cmpi slt, %pa, %c0 : i64
    %res = scf.if %unmapped -> (i64) {
      scf.yield %einval : i64
    } else {
      %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
      %direct = llvm.icmp "eq" %d, %null : !llvm.ptr
      %r = scf.if %direct -> (i64) {
        scf.yield %pa : i64
      } else {
        %prot = arith.andi %dir, %c3 : i64
        %np = arith.cmpi eq, %prot, %c0 : i64
        %nl = arith.cmpi eq, %len, %c0 : i64
        %bad = arith.ori %np, %nl : i1
        %rr = scf.if %bad -> (i64) {
          scf.yield %einval : i64
        } else {
          %ident = layout.load %d, @dma_domain::@ident_end : !llvm.ptr -> i64
          %win = arith.cmpi ne, %ident, %c0 : i64
          %w:2 = scf.if %win -> (i64, i1) {
            %x:2 = func.call @map_window(%d, %ptr, %pa, %len, %prot) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i1)
            scf.yield %x#0, %x#1 : i64, i1
          } else {
            %f = arith.constant false
            scf.yield %c0, %f : i64, i1
          }
          %v = scf.if %w#1 -> (i64) {
            scf.yield %w#0 : i64
          } else {
            %x = func.call @map_transient(%d, %pa, %len, %prot) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %x : i64
          }
          %ok = arith.cmpi sge, %v, %c0 : i64
          scf.if %ok {
            %mo = layout.offset @dma_cpu::@maps
            %one = arith.constant 1 : i64
            func.call @pc_add(%d, %mo, %one) : (!llvm.ptr, i64, i64) -> ()
          }
          scf.yield %v : i64
        }
        scf.yield %rr : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @dma_gather_init(%gt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    layout.store %c0, %gt, @dma_gather::@count : i64, !llvm.ptr
    layout.store %m1, %gt, @dma_gather::@lo : i64, !llvm.ptr
    layout.store %c0, %gt, @dma_gather::@end : i64, !llvm.ptr
    return
  }

  // One invalidation over the gathered span, then the IOVAs are freed.
  func.func @dma_gather_sync(%pci: !llvm.ptr, %gt: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %cnt = layout.load %gt, @dma_gather::@count : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %cnt, %c0 : i64
    %skip = arith.ori %dn, %empty : i1
    %r = scf.if %skip -> (i64) {
      scf.yield %c0 : i64
    } else {
      %lo = layout.load %gt, @dma_gather::@lo : !llvm.ptr -> i64
      %hi = layout.load %gt, @dma_gather::@end : !llvm.ptr -> i64
      %len = arith.subi %hi, %lo : i64
      %f = func.call @be_flush(%d, %lo, %len) : (!llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %f, %c0 : i64
      scf.if %ok {
        scf.for %i = %c0 to %cnt step %c1 : i64 {
          %ge = layout.addr %gt, @dma_gather::@ents[%i] : !llvm.ptr
          %first = layout.load %ge, @dma_gather_ent::@first : !llvm.ptr -> i64
          %n = layout.load %ge, @dma_gather_ent::@n : !llvm.ptr -> i64
          func.call @range_free(%d, %first, %n) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      func.call @dma_gather_init(%gt) : (!llvm.ptr) -> ()
      scf.yield %f : i64
    }
    return %r : i64
  }

  // Unmaps the device addresses [first, end) of one dma_map: a cached
  // block loses a reference, a bounce slot is copied back and released, a
  // transient range is unmapped and (VT-d) gathered for invalidation.
  func.func @dma_unmap_gather(%pci: !llvm.ptr, %gt: !llvm.ptr, %first: i64, %end: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %dn -> (i64) {
      scf.yield %c0 : i64
    } else {
      %ident = layout.load %d, @dma_domain::@ident_end : !llvm.ptr -> i64
      %inwin = arith.cmpi ult, %first, %ident : i64
      %x = scf.if %inwin -> (i64) {
        %k = func.call @window_put(%d, %first) : (!llvm.ptr, i64) -> i64
        %none = arith.cmpi eq, %k, %c0 : i64
        %y = arith.select %none, %einval, %c0 : i64
        scf.yield %y : i64
      } else {
        %g = layout.load %d, @dma_domain::@gshift : !llvm.ptr -> i64
        %u, %n = func.call @granules(%d, %first, %end) : (!llvm.ptr, i64, i64) -> (i64, i64)
        %lo = arith.shli %u, %g : i64
        %bytes = arith.shli %n, %g : i64
        %e = func.call @be_unmap(%d, %lo, %bytes) : (!llvm.ptr, i64, i64) -> i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %y = scf.if %ok -> (i64) {
          %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
          %z = scf.if %v -> (i64) {
            %cnt = layout.load %gt, @dma_gather::@count : !llvm.ptr -> i64
            %gmax = arith.constant 8 : i64
            %full = arith.cmpi eq, %cnt, %gmax : i64
            %s = scf.if %full -> (i64) {
              %q = func.call @dma_gather_sync(%pci, %gt) : (!llvm.ptr, !llvm.ptr) -> i64
              scf.yield %q : i64
            } else {
              scf.yield %c0 : i64
            }
            %cnt2 = layout.load %gt, @dma_gather::@count : !llvm.ptr -> i64
            %ge = layout.addr %gt, @dma_gather::@ents[%cnt2] : !llvm.ptr
            layout.store %u, %ge, @dma_gather_ent::@first : i64, !llvm.ptr
            layout.store %n, %ge, @dma_gather_ent::@n : i64, !llvm.ptr
            %cnt3 = arith.addi %cnt2, %c1 : i64
            layout.store %cnt3, %gt, @dma_gather::@count : i64, !llvm.ptr
            %glo = layout.load %gt, @dma_gather::@lo : !llvm.ptr -> i64
            %ghi = layout.load %gt, @dma_gather::@end : !llvm.ptr -> i64
            %hi = arith.addi %lo, %bytes : i64
            %nlo = arith.minui %glo, %lo : i64
            %nhi = arith.maxui %ghi, %hi : i64
            layout.store %nlo, %gt, @dma_gather::@lo : i64, !llvm.ptr
            layout.store %nhi, %gt, @dma_gather::@end : i64, !llvm.ptr
            scf.yield %s : i64
          } else {
            // virtio-iommu: the UNMAP request completed the invalidation.
            func.call @range_free(%d, %u, %n) : (!llvm.ptr, i64, i64) -> ()
            scf.yield %c0 : i64
          }
          scf.yield %z : i64
        } else {
          scf.yield %e : i64
        }
        scf.yield %y : i64
      }
      %done = arith.cmpi eq, %x, %c0 : i64
      scf.if %done {
        %uo = layout.offset @dma_cpu::@unmaps
        func.call @pc_add(%d, %uo, %c1) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @dma_unmap(%pci: !llvm.ptr, %iova: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %gsz = layout.size @dma_gather
    %gt = llvm.alloca %gsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @dma_gather_init(%gt) : (!llvm.ptr) -> ()
    %end = arith.addi %iova, %len : i64
    %a = func.call @dma_unmap_gather(%pci, %gt, %iova, %end) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %b = func.call @dma_gather_sync(%pci, %gt) : (!llvm.ptr, !llvm.ptr) -> i64
    %aok = arith.cmpi eq, %a, %c0 : i64
    %r = arith.select %aok, %b, %a : i64
    return %r : i64
  }

  // The @viommu_run array of an n-element list: the caller's stack buffer
  // stk (DMA_SG_STACK_RUNS runs) when it fits, else the heap (null when
  // memory runs out), so the common short list allocates nothing.
  func.func private @runs_get(%stk: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %nstk = layout.constant @DMA_SG_STACK_RUNS
    %fits = arith.cmpi ule, %n, %nstk : i64
    %r = scf.if %fits -> (!llvm.ptr) {
      scf.yield %stk : !llvm.ptr
    } else {
      %rsz = layout.size @viommu_run
      %bytes = arith.muli %n, %rsz : i64
      %h = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      scf.yield %h : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  func.func private @runs_put(%stk: !llvm.ptr, %runs: !llvm.ptr) {
    %heap = llvm.icmp "ne" %runs, %stk : !llvm.ptr
    scf.if %heap {
      llvm.call @free(%runs) : (!llvm.ptr) -> ()
    }
    return
  }

  // sg: n @sg {buffer address, len}; out: n @sg {device address, len}
  // (lib/container/sgspan.mlir).  Elements are
  // mapped one by one; on an error the mapped ones are unmapped again.
  // Unmaps the n elements out[0..n) of a dma_map_sg.  VT-d: one gather
  // (leaves cleared, one invalidation of their span per 8).  virtio-iommu:
  // window elements are released one by one, the transient ranges go out
  // as one batch of UNMAPs (viommu_unmap_batch: IOVA-contiguous ranges
  // merged, one kick and one wait) and are freed after it.  O(n).
  func.func @dma_unmap_sg(%pci: !llvm.ptr, %out: !llvm.ptr, %n: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %esz = layout.size @sg
    // The runs of a short list live on the stack (runs_get).
    %rsz = layout.size @viommu_run
    %nstk = layout.constant @DMA_SG_STACK_RUNS
    %stkb = arith.muli %nstk, %rsz : i64
    %stk = llvm.alloca %stkb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %empty = arith.cmpi eq, %n, %c0 : i64
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %direct = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %empty -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = scf.if %direct -> (i64) {
        scf.yield %c0 : i64
      } else {
        %vtd = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
        %y = scf.if %vtd -> (i64) {
          %gsz = layout.size @dma_gather
          %gt = llvm.alloca %gsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          func.call @dma_gather_init(%gt) : (!llvm.ptr) -> ()
          %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
            %eo = arith.muli %i, %esz : i64
            %oe = llvm.getelementptr %out[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %ad = layout.load %oe, @sg::@addr : !llvm.ptr -> i64
            %l = layout.load %oe, @sg::@len : !llvm.ptr -> i64
            %end = arith.addi %ad, %l : i64
            %u = func.call @dma_unmap_gather(%pci, %gt, %ad, %end) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %clean = arith.cmpi eq, %err, %c0 : i64
            %e1 = arith.select %clean, %u, %err : i64
            scf.yield %e1 : i64
          }
          %b = func.call @dma_gather_sync(%pci, %gt) : (!llvm.ptr, !llvm.ptr) -> i64
          %eok = arith.cmpi eq, %e, %c0 : i64
          %z = arith.select %eok, %b, %e : i64
          scf.yield %z : i64
        } else {
          %runs = func.call @runs_get(%stk, %n) : (!llvm.ptr, i64) -> !llvm.ptr
          %nomem = llvm.icmp "eq" %runs, %null : !llvm.ptr
          %z = scf.if %nomem -> (i64) {
            scf.yield %enomem : i64
          } else {
            %ident = layout.load %d, @dma_domain::@ident_end : !llvm.ptr -> i64
            %g = layout.load %d, @dma_domain::@gshift : !llvm.ptr -> i64
            // (window errors, transient runs)
            %w:2 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0, %k = %c0) -> (i64, i64) : i64 {
              %eo = arith.muli %i, %esz : i64
              %oe = llvm.getelementptr %out[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %ad = layout.load %oe, @sg::@addr : !llvm.ptr -> i64
              %l = layout.load %oe, @sg::@len : !llvm.ptr -> i64
              %inwin = arith.cmpi ult, %ad, %ident : i64
              %res:2 = scf.if %inwin -> (i64, i64) {
                %cnt = func.call @window_put(%d, %ad) : (!llvm.ptr, i64) -> i64
                %none = arith.cmpi eq, %cnt, %c0 : i64
                %clean = arith.cmpi eq, %err, %c0 : i64
                %bad = arith.andi %none, %clean : i1
                %e1 = arith.select %bad, %einval, %err : i64
                %uo = layout.offset @dma_cpu::@unmaps
                func.call @pc_add(%d, %uo, %c1) : (!llvm.ptr, i64, i64) -> ()
                scf.yield %e1, %k : i64, i64
              } else {
                %end = arith.addi %ad, %l : i64
                %u, %ng = func.call @granules(%d, %ad, %end) : (!llvm.ptr, i64, i64) -> (i64, i64)
                %lo = arith.shli %u, %g : i64
                %len = arith.shli %ng, %g : i64
                %ro = arith.muli %k, %rsz : i64
                %rp = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                layout.store %lo, %rp, @viommu_run::@iova : i64, !llvm.ptr
                layout.store %c0, %rp, @viommu_run::@pa : i64, !llvm.ptr
                layout.store %len, %rp, @viommu_run::@len : i64, !llvm.ptr
                %k1 = arith.addi %k, %c1 : i64
                scf.yield %err, %k1 : i64, i64
              }
              scf.yield %res#0, %res#1 : i64, i64
            }
            %ue = func.call @be_unmap_runs(%d, %runs, %w#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %uok = arith.cmpi eq, %ue, %c0 : i64
            // Freed only once the device has dropped them (an unmap that
            // failed leaves its ranges allocated: never reused while maybe
            // still translated).
            scf.if %uok {
              scf.for %j = %c0 to %w#1 step %c1 : i64 {
                %ro = arith.muli %j, %rsz : i64
                %rp = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %lo = layout.load %rp, @viommu_run::@iova : !llvm.ptr -> i64
                %len = layout.load %rp, @viommu_run::@len : !llvm.ptr -> i64
                %u = arith.shrui %lo, %g : i64
                %ng = arith.shrui %len, %g : i64
                func.call @range_free(%d, %u, %ng) : (!llvm.ptr, i64, i64) -> ()
                %uo = layout.offset @dma_cpu::@unmaps
                func.call @pc_add(%d, %uo, %c1) : (!llvm.ptr, i64, i64) -> ()
              }
            }
            func.call @runs_put(%stk, %runs) : (!llvm.ptr, !llvm.ptr) -> ()
            %wok = arith.cmpi eq, %w#0, %c0 : i64
            %e = arith.select %wok, %ue, %w#0 : i64
            scf.yield %e : i64
          }
          scf.yield %z : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Maps the n elements sg[0..n) into out (header).  Pass 1 serves each
  // element from the identity window (cache, bounce) where one applies and
  // gives every other element its own transient range (granules allocated,
  // nothing mapped yet): runs[0..kr) for the device-readable elements,
  // runs[kr..k) for the writable ones.  Pass 2 maps each direction's runs
  // as one batch (be_map_runs: VT-d leaf writes, virtio-iommu one batch of
  // MAPs).  On an error everything mapped so far is undone.  O(n).
  func.func @dma_map_sg(%pci: !llvm.ptr, %sg: !llvm.ptr, %n: i64, %nout: i64, %out: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %false = arith.constant false
    %esz = layout.size @sg
    // The runs of a short list live on the stack (runs_get).
    %rsz = layout.size @viommu_run
    %nstk = layout.constant @DMA_SG_STACK_RUNS
    %stkb = arith.muli %nstk, %rsz : i64
    %stk = llvm.alloca %stkb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %empty = arith.cmpi eq, %n, %c0 : i64
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %direct = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %empty -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = scf.if %direct -> (i64) {
        // No translation: device address = physical address.
        %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %eo = arith.muli %i, %esz : i64
          %se = llvm.getelementptr %sg[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %oe = llvm.getelementptr %out[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ba = layout.load %se, @sg::@addr : !llvm.ptr -> i64
          %b = llvm.inttoptr %ba : i64 to !llvm.ptr
          %l = layout.load %se, @sg::@len : !llvm.ptr -> i64
          %pa = func.call @buf_pa(%b) : (!llvm.ptr) -> i64
          layout.store %pa, %oe, @sg::@addr : i64, !llvm.ptr
          layout.store %l, %oe, @sg::@len : i64, !llvm.ptr
          %bad = arith.cmpi slt, %pa, %c0 : i64
          %clean = arith.cmpi eq, %err, %c0 : i64
          %first = arith.andi %bad, %clean : i1
          %e1 = arith.select %first, %einval, %err : i64
          scf.yield %e1 : i64
        }
        scf.yield %e : i64
      } else {
        %runs = func.call @runs_get(%stk, %n) : (!llvm.ptr, i64) -> !llvm.ptr
        %nomem = llvm.icmp "eq" %runs, %null : !llvm.ptr
        %y = scf.if %nomem -> (i64) {
          scf.yield %enomem : i64
        } else {
          // Unset until mapped (the undo below releases only set ones).
          scf.for %i = %c0 to %n step %c1 : i64 {
            %eo = arith.muli %i, %esz : i64
            %oe = llvm.getelementptr %out[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            layout.store %m1, %oe, @sg::@addr : i64, !llvm.ptr
          }
          %ident = layout.load %d, @dma_domain::@ident_end : !llvm.ptr -> i64
          %win = arith.cmpi ne, %ident, %c0 : i64
          %g = layout.load %d, @dma_domain::@gshift : !llvm.ptr -> i64
          // Pass 1 over the readable elements, then the writable ones, so
          // each direction's runs are contiguous.  (elements done, runs,
          // readable runs, error)
          %p:4 = scf.for %i = %c0 to %n step %c1 iter_args(%done = %c0, %k = %c0, %kr = %c0, %err = %c0) -> (i64, i64, i64, i64) : i64 {
            %clean = arith.cmpi eq, %err, %c0 : i64
            %q:4 = scf.if %clean -> (i64, i64, i64, i64) {
              %eo = arith.muli %i, %esz : i64
              %se = llvm.getelementptr %sg[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %oe = llvm.getelementptr %out[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %ba = layout.load %se, @sg::@addr : !llvm.ptr -> i64
              %b = llvm.inttoptr %ba : i64 to !llvm.ptr
              %l = layout.load %se, @sg::@len : !llvm.ptr -> i64
              %rd = arith.cmpi ult, %i, %nout : i64
              %prot = arith.select %rd, %c1, %c2 : i64
              %pa = func.call @buf_pa(%b) : (!llvm.ptr) -> i64
              %unmapped = arith.cmpi slt, %pa, %c0 : i64
              %nl = arith.cmpi eq, %l, %c0 : i64
              %inval = arith.ori %unmapped, %nl : i1
              %z:4 = scf.if %inval -> (i64, i64, i64, i64) {
                scf.yield %done, %k, %kr, %einval : i64, i64, i64, i64
              } else {
                %wm:2 = scf.if %win -> (i64, i1) {
                  %t:2 = func.call @map_window(%d, %b, %pa, %l, %prot) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> (i64, i1)
                  scf.yield %t#0, %t#1 : i64, i1
                } else {
                  scf.yield %c0, %false : i64, i1
                }
                %v:4 = scf.if %wm#1 -> (i64, i64, i64, i64) {
                  %ok = arith.cmpi sge, %wm#0, %c0 : i64
                  %e1 = arith.select %ok, %c0, %wm#0 : i64
                  %dv = arith.select %ok, %wm#0, %m1 : i64
                  layout.store %dv, %oe, @sg::@addr : i64, !llvm.ptr
                  layout.store %l, %oe, @sg::@len : i64, !llvm.ptr
                  scf.if %ok {
                    %mo = layout.offset @dma_cpu::@maps
                    func.call @pc_add(%d, %mo, %c1) : (!llvm.ptr, i64, i64) -> ()
                  }
                  %d1 = arith.addi %done, %c1 : i64
                  %dd = arith.select %ok, %d1, %done : i64
                  scf.yield %dd, %k, %kr, %e1 : i64, i64, i64, i64
                } else {
                  %end = arith.addi %pa, %l : i64
                  %pf, %ng = func.call @granules(%d, %pa, %end) : (!llvm.ptr, i64, i64) -> (i64, i64)
                  %u = func.call @range_alloc(%d, %ng, %pf) : (!llvm.ptr, i64, i64) -> i64
                  %got = arith.cmpi sge, %u, %c0 : i64
                  %w:4 = scf.if %got -> (i64, i64, i64, i64) {
                    %iova = arith.shli %u, %g : i64
                    %base = arith.shli %pf, %g : i64
                    %len = arith.shli %ng, %g : i64
                    %ro = arith.muli %k, %rsz : i64
                    %rp = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                    layout.store %iova, %rp, @viommu_run::@iova : i64, !llvm.ptr
                    layout.store %base, %rp, @viommu_run::@pa : i64, !llvm.ptr
                    layout.store %len, %rp, @viommu_run::@len : i64, !llvm.ptr
                    %off = arith.subi %pa, %base : i64
                    %dev = arith.addi %iova, %off : i64
                    layout.store %dev, %oe, @sg::@addr : i64, !llvm.ptr
                    layout.store %l, %oe, @sg::@len : i64, !llvm.ptr
                    %k1 = arith.addi %k, %c1 : i64
                    %kr1 = arith.addi %kr, %c1 : i64
                    %krn = arith.select %rd, %kr1, %kr : i64
                    scf.yield %done, %k1, %krn, %c0 : i64, i64, i64, i64
                  } else {
                    scf.yield %done, %k, %kr, %u : i64, i64, i64, i64
                  }
                  scf.yield %w#0, %w#1, %w#2, %w#3 : i64, i64, i64, i64
                }
                scf.yield %v#0, %v#1, %v#2, %v#3 : i64, i64, i64, i64
              }
              scf.yield %z#0, %z#1, %z#2, %z#3 : i64, i64, i64, i64
            } else {
              scf.yield %done, %k, %kr, %err : i64, i64, i64, i64
            }
            scf.yield %q#0, %q#1, %q#2, %q#3 : i64, i64, i64, i64
          }
          // Pass 2: readable runs [0, kr), then writable [kr, k).  The
          // readable elements precede the writable ones, so their runs do.
          %ok1 = arith.cmpi eq, %p#3, %c0 : i64
          %e2 = scf.if %ok1 -> (i64) {
            %mr = func.call @be_map_runs(%d, %runs, %p#2, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %rok = arith.cmpi eq, %mr, %c0 : i64
            %e3 = scf.if %rok -> (i64) {
              %wo = arith.muli %p#2, %rsz : i64
              %wr = llvm.getelementptr %runs[%wo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %nw = arith.subi %p#1, %p#2 : i64
              %mw = func.call @be_map_runs(%d, %wr, %nw, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
              %wok = arith.cmpi eq, %mw, %c0 : i64
              scf.if %wok {
              } else {
                %u = func.call @be_unmap_runs(%d, %runs, %p#2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              }
              scf.yield %mw : i64
            } else {
              scf.yield %mr : i64
            }
            scf.yield %e3 : i64
          } else {
            scf.yield %p#3 : i64
          }
          %allok = arith.cmpi eq, %e2, %c0 : i64
          scf.if %allok {
            %mo = layout.offset @dma_cpu::@maps
            func.call @pc_add(%d, %mo, %p#1) : (!llvm.ptr, i64, i64) -> ()
          } else {
            // Undo: the transient ranges (none mapped any more) and the
            // window elements.
            scf.for %j = %c0 to %p#1 step %c1 : i64 {
              %ro = arith.muli %j, %rsz : i64
              %rp = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %iova = layout.load %rp, @viommu_run::@iova : !llvm.ptr -> i64
              %len = layout.load %rp, @viommu_run::@len : !llvm.ptr -> i64
              %u = arith.shrui %iova, %g : i64
              %ng = arith.shrui %len, %g : i64
              func.call @range_free(%d, %u, %ng) : (!llvm.ptr, i64, i64) -> ()
            }
            scf.for %i = %c0 to %n step %c1 : i64 {
              %eo = arith.muli %i, %esz : i64
              %oe = llvm.getelementptr %out[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %ad = layout.load %oe, @sg::@addr : !llvm.ptr -> i64
              %set = arith.cmpi sge, %ad, %c0 : i64
              %inw = arith.cmpi ult, %ad, %ident : i64
              %w = arith.andi %set, %inw : i1
              scf.if %w {
                %cnt = func.call @window_put(%d, %ad) : (!llvm.ptr, i64) -> i64
              }
            }
          }
          func.call @runs_put(%stk, %runs) : (!llvm.ptr, !llvm.ptr) -> ()
          scf.yield %e2 : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Bytes of a coherent buffer: whole granules (at least a page).
  func.func private @coherent_bytes(%pci: !llvm.ptr, %len: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %g0 = scf.if %dn -> (i64) {
      scf.yield %c12 : i64
    } else {
      %g = layout.load %d, @dma_domain::@gshift : !llvm.ptr -> i64
      scf.yield %g : i64
    }
    %g = arith.maxui %g0, %c12 : i64
    %gs = arith.shli %c1, %g : i64
    %gm = arith.subi %gs, %c1 : i64
    %b0 = arith.addi %len, %gm : i64
    %c0 = arith.constant 0 : i64
    %nm = arith.subi %c0, %gs : i64
    %b = arith.andi %b0, %nm : i64
    return %b : i64
  }

  func.func @dma_alloc_coherent(%pci: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = func.call @coherent_bytes(%pci, %len) : (!llvm.ptr, i64) -> i64
    %p = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %pn = llvm.icmp "eq" %p, %null : !llvm.ptr
    %r = scf.if %pn -> (!llvm.ptr) {
      llvm.store %enomem, %out : i64, !llvm.ptr
      scf.yield %null : !llvm.ptr
    } else {
      %iova = func.call @dma_map(%pci, %p, %bytes, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      llvm.store %iova, %out : i64, !llvm.ptr
      %bad = arith.cmpi slt, %iova, %c0 : i64
      %x = scf.if %bad -> (!llvm.ptr) {
        llvm.call @free(%p) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      } else {
        scf.yield %p : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @dma_free_coherent(%pci: !llvm.ptr, %p: !llvm.ptr, %len: i64, %iova: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bytes = func.call @coherent_bytes(%pci, %len) : (!llvm.ptr, i64) -> i64
    %r = func.call @dma_unmap(%pci, %iova, %bytes) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  func.func @dma_sync(%pci: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %v = scf.if %dn -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %x = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
      scf.yield %x : i1
    }
    %r = scf.if %v -> (i64) {
      %x = func.call @fq_drain(%d) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @dma_set_strict(%pci: !llvm.ptr, %on: i1) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %dn -> (i64) {
      scf.yield %enodev : i64
    } else {
      %v = arith.extui %on : i1 to i64
      %q = layout.addr %d, @dma_domain::@strict : !llvm.ptr
      llvm.store %v, %q atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %x = scf.if %on -> (i64) {
        %y = func.call @dma_sync(%pci) : (!llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Designates the heap block starting at p as a DMA pool (descriptor bit
  // 9, cleared when the block is freed): buffers anywhere inside it map
  // through the mapping cache.  -EINVAL unless p starts an allocated block.
  func.func @dma_pool_mark(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %poolbit = arith.constant 512 : i64
    %einval = arith.constant -22 : i64
    %pa = llvm.ptrtoint %p : !llvm.ptr to i64
    %b = llvm.call @phys_block_of(%pa) : (i64) -> i64
    %hpfn = arith.shrui %b, %c5 : i64
    %head = arith.shli %hpfn, %c12 : i64
    %isblk = arith.cmpi sge, %b, %c0 : i64
    %start = arith.cmpi eq, %head, %pa : i64
    %ok = arith.andi %isblk, %start : i1
    %r = scf.if %ok -> (i64) {
      llvm.call @phys_desc_update(%hpfn, %poolbit, %c0) : (i64, i64, i64) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @dma_iova_used(%pci: !llvm.ptr, %iova: i64) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %dn -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %ident = layout.load %d, @dma_domain::@ident_end : !llvm.ptr -> i64
      %inwin = arith.cmpi ult, %iova, %ident : i64
      %x = scf.if %inwin -> (i1) {
        %end = arith.addi %iova, %c1 : i64
        %rh = func.call @resv_hit(%d, %iova, %end) : (!llvm.ptr, i64, i64) -> i1
        %b = llvm.call @phys_block_of(%iova) : (i64) -> i64
        %isblk = arith.cmpi sge, %b, %c0 : i64
        %cached = scf.if %isblk -> (i1) {
          %hpfn = arith.shrui %b, %c5 : i64
          %head = arith.shli %hpfn, %c12 : i64
          %y = func.call @cached_in(%d, %head) : (!llvm.ptr, i64) -> i1
          scf.yield %y : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %y = arith.ori %rh, %cached : i1
        scf.yield %y : i1
      } else {
        %a = layout.load %d, @dma_domain::@arena : !llvm.ptr -> !llvm.ptr
        %g = layout.load %d, @dma_domain::@gshift : !llvm.ptr -> i64
        %u = arith.shrui %iova, %g : i64
        %k = llvm.call @iova_find(%a, %u) : (!llvm.ptr, i64) -> i64
        %used = arith.cmpi sgt, %k, %c0 : i64
        scf.yield %used : i1
      }
      scf.yield %x : i1
    }
    return %r : i1
  }

  func.func @dma_stat(%pci: !llvm.ptr, %k: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %global = arith.cmpi eq, %k, %c18 : i64
    %inr = arith.cmpi ule, %k, %c17 : i64
    %r = scf.if %global -> (i64) {
      %live = llvm.call @iova_live() : () -> i64
      scf.yield %live : i64
    } else {
      %d = func.call @dom_of(%pci) : (!llvm.ptr) -> !llvm.ptr
      %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
      %r1 = scf.if %dn -> (i64) {
        scf.yield %enodev : i64
      } else {
        %x = scf.if %inr -> (i64) {
          %free = arith.cmpi eq, %k, %c5 : i64
          %segs = arith.cmpi eq, %k, %c17 : i64
          %onarena = arith.ori %free, %segs : i1
          %y = scf.if %onarena -> (i64) {
            %a = layout.load %d, @dma_domain::@arena : !llvm.ptr -> !llvm.ptr
            %f = scf.if %free -> (i64) {
              %u = llvm.call @iova_free_units(%a) : (!llvm.ptr) -> i64
              scf.yield %u : i64
            } else {
              %g = llvm.call @iova_free_segments(%a) : (!llvm.ptr) -> i64
              scf.yield %g : i64
            }
            scf.yield %f : i64
          } else {
            // Counter field of each k (5 and 17 are handled above): keys
            // 0, 1, 8, 9, 11, 15, 16 are per-CPU counters (summed), the
            // others fields of the domain.
            %o2 = layout.offset @dma_domain::@flushes
            %o3 = layout.offset @dma_domain::@kind
            %o4 = layout.offset @dma_domain::@backend_id
            %o6 = layout.offset @dma_domain::@key
            %o7 = layout.offset @dma_domain::@gshift
            %o10 = layout.offset @dma_domain::@cached
            %o12 = layout.offset @dma_domain::@bounce_chunks
            %o13 = layout.offset @dma_domain::@deferred
            %o14 = layout.offset @dma_domain::@ident_end
            %p0 = layout.offset @dma_cpu::@maps
            %p1 = layout.offset @dma_cpu::@unmaps
            %p8 = layout.offset @dma_cpu::@hits
            %p9 = layout.offset @dma_cpu::@misses
            %p11 = layout.offset @dma_cpu::@evictions
            %p15 = layout.offset @dma_cpu::@bounce_used
            %p16 = layout.offset @dma_cpu::@idle_entries
            %offs = vector.from_elements %p0, %p1, %o2, %o3, %o4, %o3, %o6, %o7, %p8, %p9, %o10, %p11, %o12, %o13, %o14, %p15, %p16 : vector<17xi64>
            %ki = arith.index_cast %k : i64 to index
            %off = vector.extract %offs[%ki] : i64 from vector<17xi64>
            %pcmask = arith.constant 101123 : i64
            %one = arith.constant 1 : i64
            %bit = arith.shli %one, %k : i64
            %pcb = arith.andi %pcmask, %bit : i64
            %zero = arith.constant 0 : i64
            %percpu = arith.cmpi ne, %pcb, %zero : i64
            %v = scf.if %percpu -> (i64) {
              %sum = func.call @pc_sum(%d, %off) : (!llvm.ptr, i64) -> i64
              scf.yield %sum : i64
            } else {
              %q = llvm.getelementptr %d[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %w = llvm.load %q atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
              scf.yield %w : i64
            }
            scf.yield %v : i64
          }
          scf.yield %y : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %x : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  //===-- block release (mm/phys.mlir) --------------------------------------===//

  // Takes the live entry of key for removal: (2, e) the caller set DEAD
  // and owns it, (1, null) another owner is removing it or it is being
  // mapped (retry), (0, null) none.  An entry still referenced is a driver
  // freeing memory under DMA (reported).  An ONLRU entry is taken off its
  // CPU's idle list (that list's lock).
  func.func private @find_kill(%key: i64) -> (i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ready = layout.constant @DMA_READY
    %dead = layout.constant @DMA_DEAD
    %onlru = layout.constant @DMA_ONLRU
    %refm = layout.constant @DMA_REFS
    %s = func.call @cset() : () -> !llvm.ptr
    %cd = llvm.call @lfh_dom(%s) : (!llvm.ptr) -> !llvm.ptr
    %fl = native.irq_save
    %rec = func.call @crec(%cd) : (!llvm.ptr) -> !llvm.ptr
    %n = llvm.call @lfh_find(%s, %rec, %key) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %found = llvm.icmp "ne" %n, %null : !llvm.ptr
    // (outcome, state before)
    %r:2 = scf.if %found -> (i64, i64) {
      %sp = layout.addr %n, @dma_entry::@state : !llvm.ptr
      %w:2 = scf.while (%k = %m1, %o = %c0) : (i64, i64) -> (i64, i64) {
        %pend = arith.cmpi slt, %k, %c0 : i64
        scf.condition(%pend) %k, %o : i64, i64
      } do {
      ^bb0(%k2: i64, %o2: i64):
        %st = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %rb = arith.andi %st, %ready : i64
        %db = arith.andi %st, %dead : i64
        %isr = arith.cmpi ne, %rb, %c0 : i64
        %isd = arith.cmpi ne, %db, %c0 : i64
        %nd = arith.xori %isd, %true : i1
        %live = arith.andi %isr, %nd : i1
        %x:2 = scf.if %live -> (i64, i64) {
          %st1 = arith.ori %st, %dead : i64
          %cx = llvm.cmpxchg %sp, %st, %st1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
          %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
          %y = arith.select %won, %c2, %m1 : i64
          scf.yield %y, %st : i64, i64
        } else {
          scf.yield %c1, %st : i64, i64
        }
        scf.yield %x#0, %x#1 : i64, i64
      }
      scf.yield %w#0, %w#1 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %own = arith.cmpi eq, %r#0, %c2 : i64
    scf.if %own {
      %ol = arith.andi %r#1, %onlru : i64
      %on = arith.cmpi ne, %ol, %c0 : i64
      scf.if %on {
        %d = layout.load %n, @dma_entry::@dom : !llvm.ptr -> !llvm.ptr
        %cpu = layout.load %n, @dma_entry::@lru_cpu : !llvm.ptr -> i64
        %c = func.call @dcpu_of(%d, %cpu) : (!llvm.ptr, i64) -> !llvm.ptr
        %lk = layout.addr %c, @dma_cpu::@lock : !llvm.ptr
        llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
        func.call @lru_take(%c, %n) : (!llvm.ptr, !llvm.ptr) -> ()
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      }
    }
    sync.release crystal(%cd) %rec
    native.irq_restore %fl
    scf.if %own {
      %refs = arith.andi %r#1, %refm : i64
      %used = arith.cmpi ne, %refs, %c0 : i64
      scf.if %used {
        %pa = layout.load %n, @dma_entry::@block : !llvm.ptr -> i64
        %m = llvm.mlir.addressof @m_freed : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @puthex(%pa) : (i64) -> ()
        func.call @nl() : () -> ()
      }
    }
    %e = llvm.select %own, %n, %null : i1, !llvm.ptr
    return %r#0, %e : i64, !llvm.ptr
  }

  // Called by phys_free_order for a block with the DMA bit: removes the
  // block's mappings from every domain, without a global lock (the group
  // slots in use name the domains; each lookup is one cache probe).  One
  // lazy VT-d domain caching it: the block is unmapped, queued on the
  // flush queue and freed after the invalidation (true).  Otherwise each
  // mapping is unmapped and invalidated now and the caller frees the block
  // (false).  An unmap error keeps the block (true; reported): the device
  // may still reach it.  A removal another CPU owns (eviction, teardown) is
  // waited for: the block is free to reuse only once no domain has it.
  func.func @dma_page_release(%p: !llvm.ptr, %order: i64) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %m1 = arith.constant -1 : i64
    %dmabit = arith.constant 256 : i64
    %true = arith.constant true
    %false = arith.constant false
    %pa = llvm.ptrtoint %p : !llvm.ptr to i64
    %pfn = arith.shrui %pa, %c12 : i64
    %ng = layout.constant @DMA_GROUPS
    %s0 = func.call @cset() : () -> !llvm.ptr
    %noset = llvm.icmp "eq" %s0, %null : !llvm.ptr
    %kept = scf.if %noset -> (i1) {
      llvm.call @phys_desc_update(%pfn, %c0, %dmabit) : (i64, i64, i64) -> ()
      scf.yield %false : i1
    } else {
      // Domains caching the block.
      %cnt = scf.for %i = %c0 to %ng step %c1 iter_args(%n = %c0) -> (i64) : i64 {
        %s = func.call @grp_at(%i) : (i64) -> !llvm.ptr
        %st = layout.load %s, @dma_grp::@state atomic acquire : !llvm.ptr -> i64
        %used = arith.cmpi ne, %st, %c0 : i64
        %x = scf.if %used -> (i64) {
          %key = func.call @ckey(%i, %pa) : (i64, i64) -> i64
          %fs = func.call @cset() : () -> !llvm.ptr
          %cd = llvm.call @lfh_dom(%fs) : (!llvm.ptr) -> !llvm.ptr
          %fl = native.irq_save
          %rec = func.call @crec(%cd) : (!llvm.ptr) -> !llvm.ptr
          %e = llvm.call @lfh_find(%fs, %rec, %key) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          sync.release crystal(%cd) %rec
          native.irq_restore %fl
          %has = llvm.icmp "ne" %e, %null : !llvm.ptr
          %inc = arith.extui %has : i1 to i64
          %n1 = arith.addi %n, %inc : i64
          scf.yield %n1 : i64
        } else {
          scf.yield %n : i64
        }
        scf.yield %x : i64
      }
      %one = arith.cmpi eq, %cnt, %c1 : i64
      // (error, lazily taken)
      %w:2 = scf.for %i = %c0 to %ng step %c1 iter_args(%err = %c0, %lz = %false) -> (i64, i1) : i64 {
        %s = func.call @grp_at(%i) : (i64) -> !llvm.ptr
        %st = layout.load %s, @dma_grp::@state atomic acquire : !llvm.ptr -> i64
        %used = arith.cmpi ne, %st, %c0 : i64
        %y:2 = scf.if %used -> (i64, i1) {
          %key = func.call @ckey(%i, %pa) : (i64, i64) -> i64
          // Kill (or wait out another owner) until the key is gone; only
          // another owner's removal is retried: an unmap error (a negative
          // errno, the IOMMU gone) ends the loop with the block kept.
          %z:3 = scf.while (%res = %c0, %go = %true, %lz2 = %false) : (i64, i1, i1) -> (i64, i1, i1) {
            scf.condition(%go) %res, %go, %lz2 : i64, i1, i1
          } do {
          ^bb0(%r0: i64, %g0: i1, %l0: i1):
            %k:2 = func.call @find_kill(%key) : (i64) -> (i64, !llvm.ptr)
            %mine = arith.cmpi eq, %k#0, %c2 : i64
            %busy = arith.cmpi eq, %k#0, %c1 : i64
            %q:2 = scf.if %mine -> (i64, i1) {
              %d = layout.load %k#1, @dma_entry::@dom : !llvm.ptr -> !llvm.ptr
              %v = func.call @is_vtd(%d) : (!llvm.ptr) -> i1
              %sv = layout.load %d, @dma_domain::@strict atomic acquire : !llvm.ptr -> i64
              %ns = arith.cmpi eq, %sv, %c0 : i64
              %lz0 = arith.andi %v, %ns : i1
              %lazy = arith.andi %lz0, %one : i1
              %t:2 = scf.if %lazy -> (i64, i1) {
                %bytes = layout.load %k#1, @dma_entry::@bytes : !llvm.ptr -> i64
                %u = func.call @be_unmap(%d, %pa, %bytes) : (!llvm.ptr, i64, i64) -> i64
                %uok = arith.cmpi eq, %u, %c0 : i64
                scf.if %uok {
                  // Unmapped; freed only after the next domain flush.
                  func.call @cache_unlink(%key) : (i64) -> ()
                  llvm.call @phys_desc_update(%pfn, %c0, %dmabit) : (i64, i64, i64) -> ()
                  %fq = func.call @fq_add(%d, %p, %order) : (!llvm.ptr, !llvm.ptr, i64) -> i64
                  %qok = arith.cmpi eq, %fq, %c0 : i64
                  scf.if %qok {
                  } else {
                    func.call @say_err(%fq) : (i64) -> ()
                  }
                  %cp = layout.addr %d, @dma_domain::@cached : !llvm.ptr
                  %o = llvm.atomicrmw add %cp, %m1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
                  func.call @elist_del(%d, %k#1) : (!llvm.ptr, !llvm.ptr) -> ()
                } else {
                  %ready = layout.constant @DMA_READY
                  %sp = layout.addr %k#1, @dma_entry::@state : !llvm.ptr
                  llvm.store %ready, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
                  func.call @say_err(%u) : (i64) -> ()
                }
                // Kept either way: queued, or still mapped after an error.
                %ue = arith.select %uok, %c0, %u : i64
                scf.yield %ue, %true : i64, i1
              } else {
                %x = func.call @drop_entry(%d, %k#1) : (!llvm.ptr, !llvm.ptr) -> i64
                %bad = arith.cmpi ne, %x, %c0 : i64
                scf.if %bad {
                  func.call @say_err(%x) : (i64) -> ()
                }
                scf.yield %x, %false : i64, i1
              }
              scf.yield %t#0, %t#1 : i64, i1
            } else {
              scf.if %busy {
                native.pause
              }
              scf.yield %c0, %false : i64, i1
            }
            scf.yield %q#0, %busy, %q#1 : i64, i1, i1
          }
          %clean = arith.cmpi eq, %err, %c0 : i64
          %e2 = arith.select %clean, %z#0, %err : i64
          %lz3 = arith.ori %lz, %z#2 : i1
          scf.yield %e2, %lz3 : i64, i1
        } else {
          scf.yield %err, %lz : i64, i1
        }
        scf.yield %y#0, %y#1 : i64, i1
      }
      %ok = arith.cmpi eq, %w#0, %c0 : i64
      %nolz = arith.xori %w#1, %true : i1
      %clear = arith.andi %ok, %nolz : i1
      scf.if %clear {
        llvm.call @phys_desc_update(%pfn, %c0, %dmabit) : (i64, i64, i64) -> ()
      }
      %bad = arith.xori %ok, %true : i1
      %k = arith.ori %bad, %w#1 : i1
      scf.yield %k : i1
    }
    return %kept : i1
  }
}
