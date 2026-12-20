// Per-CPU cache of single pages (spec 7.1): up to 64 pages per CPU, refilled
// from and drained to the CPU's NUMA node 32 pages at a time, so the common
// page allocation takes no lock.  Pages of a remote node bypass the cache:
// when the CPU's node has no free page, page_alloc takes one through
// phys_alloc, which tries the nodes round-robin.  Each CPU touches only its
// own slots, with interrupts disabled.  No page of hot-added (removable)
// memory is ever cached: refills take unmovable blocks (phys_alloc_batch)
// and page_free takes back pages page_alloc handed out, so retiring a hot
// block (phys_retire) has no per-CPU cache to drain, unlike Linux's
// offline_pages with its per-CPU page lists.
module {
  // @page_cache per CPU, each on its own cache lines (64-byte stride).
  llvm.mlir.global internal @pc_slots(dense<0> : tensor<4608xi64>) {alignment = 64 : i64} : !llvm.array<4608 x i64>
  llvm.func @cpu_id() -> i64
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_alloc_batch(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @phys_free_batch(i64, !llvm.ptr, i64)
  llvm.func @phys_free_order(!llvm.ptr, i64)
  llvm.func @phys_node_of(i64) -> i64
  llvm.func @phys_desc_get(i64) -> i64
  llvm.func @phys_desc_update(i64, i64, i64)

  func.func private @my_slots() -> !llvm.ptr {
    %cpu = llvm.call @cpu_id() : () -> i64
    %g = llvm.mlir.addressof @pc_slots : !llvm.ptr
    %sz = layout.size @page_cache
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @my_node() -> i64 {
    %p = work.percpu_ref @percpu::@node
    %n = llvm.load %p : !llvm.ptr -> i64
    return %n : i64
  }

  // One 4 KiB page, or null when every node is out of memory.
  func.func @page_alloc() -> !llvm.ptr {
    %fl = native.irq_save
    %s = func.call @my_slots() : () -> !llvm.ptr
    %n0 = layout.load %s, @page_cache::@count : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %empty = arith.cmpi eq, %n0, %c0 : i64
    %n = scf.if %empty -> (i64) {
      %node = func.call @my_node() : () -> i64
      %arr = layout.addr %s, @page_cache::@pages : !llvm.ptr
      %c32 = layout.constant @PC_BATCH
      %o0 = arith.constant 0 : i64
      %got = llvm.call @phys_alloc_batch(%node, %o0, %arr, %c32) : (i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %got : i64
    } else {
      scf.yield %n0 : i64
    }
    %have = arith.cmpi ugt, %n, %c0 : i64
    %r = scf.if %have -> (!llvm.ptr) {
      %top = arith.subi %n, %c1 : i64
      %slot = layout.addr %s, @page_cache::@pages[%top] : !llvm.ptr
      %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      layout.store %top, %s, @page_cache::@count : i64, !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      layout.store %c0, %s, @page_cache::@count : i64, !llvm.ptr
      %node = func.call @my_node() : () -> i64
      %p = llvm.call @phys_alloc(%c0, %node) : (i64, i64) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    }
    native.irq_restore %fl
    return %r : !llvm.ptr
  }

  // A page the IOMMU mapping cache has touched (LARGE|DMA descriptor) is
  // handed to phys_free_order, which runs the DMA release protocol (and
  // whose buddy free resets the descriptor).
  func.func @page_free(%p: !llvm.ptr) {
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %c12d = arith.constant 12 : i64
    %pfn = arith.shrui %a, %c12d : i64
    %d = llvm.call @phys_desc_get(%pfn) : (i64) -> i64
    %dmabit = arith.constant 320 : i64
    %dm = arith.andi %d, %dmabit : i64
    %mapped = arith.cmpi eq, %dm, %dmabit : i64
    scf.if %mapped {
      %z = arith.constant 0 : i64
      llvm.call @phys_free_order(%p, %z) : (!llvm.ptr, i64) -> ()
    } else {
      // A cached page keeps its descriptor: drop the DMA-pool mark.
      %poolbit = arith.constant 512 : i64
      %pb = arith.andi %d, %poolbit : i64
      %c0p = arith.constant 0 : i64
      %pooled = arith.cmpi ne, %pb, %c0p : i64
      scf.if %pooled {
        llvm.call @phys_desc_update(%pfn, %c0p, %poolbit) : (i64, i64, i64) -> ()
      }
      func.call @page_cache_put(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @page_cache_put(%p: !llvm.ptr) {
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %pn = llvm.call @phys_node_of(%a) : (i64) -> i64
    %fl = native.irq_save
    %node = func.call @my_node() : () -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %local = arith.cmpi eq, %pn, %node : i64
    scf.if %local {
      %s = func.call @my_slots() : () -> !llvm.ptr
      %n = layout.load %s, @page_cache::@count : !llvm.ptr -> i64
      %c64 = layout.constant @PC_PAGES
      %full = arith.cmpi eq, %n, %c64 : i64
      %n2 = scf.if %full -> (i64) {
        // Drain the oldest 32 pages, then compact the rest down.
        %arr = layout.addr %s, @page_cache::@pages : !llvm.ptr
        %c32 = layout.constant @PC_BATCH
        llvm.call @phys_free_batch(%node, %arr, %c32) : (i64, !llvm.ptr, i64) -> ()
        scf.for %i = %c0 to %c32 step %c1 : i64 {
          %from = arith.addi %i, %c32 : i64
          %fp = llvm.getelementptr %arr[%from] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %fp : !llvm.ptr -> i64
          %tp = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %v, %tp : i64, !llvm.ptr
        }
        scf.yield %c32 : i64
      } else {
        scf.yield %n : i64
      }
      %slot = layout.addr %s, @page_cache::@pages[%n2] : !llvm.ptr
      llvm.store %p, %slot : !llvm.ptr, !llvm.ptr
      %n3 = arith.addi %n2, %c1 : i64
      layout.store %n3, %s, @page_cache::@count : i64, !llvm.ptr
    } else {
      llvm.call @phys_free_order(%p, %c0) : (!llvm.ptr, i64) -> ()
    }
    native.irq_restore %fl
    return
  }

  // Returns every page cached on this CPU to the buddy allocator.
  func.func @page_cache_drain() {
    %fl = native.irq_save
    %s = func.call @my_slots() : () -> !llvm.ptr
    %n = layout.load %s, @page_cache::@count : !llvm.ptr -> i64
    %node = func.call @my_node() : () -> i64
    %arr = layout.addr %s, @page_cache::@pages : !llvm.ptr
    llvm.call @phys_free_batch(%node, %arr, %n) : (i64, !llvm.ptr, i64) -> ()
    %c0 = arith.constant 0 : i64
    layout.store %c0, %s, @page_cache::@count : i64, !llvm.ptr
    native.irq_restore %fl
    return
  }
}
