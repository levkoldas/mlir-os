// General-purpose allocation (spec 7.2): requests up to 2 KiB come from the
// slab size classes, larger ones from whole naturally aligned page blocks
// (single pages through the per-CPU page cache).  alloc() does not clear
// memory; alloc_zeroed() does, through zero_bulk: from ZERO_PAR_MIN
// bytes a task that may block, with a parallel width of at least 2
// (sched/width.mlir: another CPU idle or searching, the host stealing
// under 20 %), zeroes 2 MiB stripes in parallel (work.parallel_for,
// ktask/padata_do_multithreaded style multithreaded clearing as in Linux's
// parallel boot-time hugetlb init), with streaming stores when the whole
// buffer reaches mem_nt_threshold; smaller buffers, a busy machine and
// atomic or interrupt context keep one memset (the measured cutoff:
// test_zero_bulk, see ZERO_PAR_MIN).  alloc_var(n) serves variable-size buffers
// of up to VAR_MAX bytes from the shared TLSF pool (mm/tlsf.mlir) with at
// most 1/16 internal fragmentation instead of power-of-two page rounding;
// its blocks are 16-byte aligned and not page aligned (never DMA ring or
// page-table memory).  free() finds the owner of an address: the meshing
// pool for its virtual region (mm/mesh.mlir), else the page descriptor
// (slab cache, TLSF area or page block); it panics on an address no
// allocator owns.
//
// heap_drain_all returns every CPU's cached and retired memory to the buddy
// allocator: each CPU (when its next timer tick sees the request; a CPU
// whose tick is stopped is interrupted for it: sched_poke_all,
// sched/idle.mlir) scans its hazard-pointer retire list (sync/hazard.mlir:
// finished tasks wait there until their CPU idles), frees its cached
// kernel stacks (sched/task.mlir), flushes its TLB for the stacks freed so
// far (kstack_tick) and drains its slab magazines and page cache (they are
// only touched with interrupts disabled on their CPU).  Freed stacks are
// recycled only once every CPU has flushed its TLB since (mm/paging.mlir),
// so when some are still retired after that round a second round, posted
// after the first completed, has every CPU flush, and kstack_reap returns
// them.  On return nothing freed before the call is still parked in a
// per-CPU cache, a retire list or the stack region (RCU callbacks run on
// their own grace periods, sync/rcu.mlir).  Cost: one or two rounds of
// O(CPUs) requests, each served within a tick.  An allocation that finds
// no memory and may block drains every CPU's caches this way and retries
// once, as Linux's direct reclaim does
// with drain_all_pages before it gives up (mm/page_alloc.c,
// __alloc_pages_direct_reclaim): free memory parked in other CPUs'
// magazines and page caches is not lost to a failing request.
module {
  llvm.mlir.global internal constant @msg_badfree("heap: free of an address it does not own:\00")
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @sc_for_size(i64) -> i64
  llvm.func @slab_alloc(i64) -> !llvm.ptr
  llvm.func @slab_free_desc(!llvm.ptr, i64)
  llvm.func @page_alloc() -> !llvm.ptr
  llvm.func @page_free(!llvm.ptr)
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_free_order(!llvm.ptr, i64)
  llvm.func @phys_desc_get(i64) -> i64
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memset_part(!llvm.ptr, i8, i64, i64)
  llvm.func @sched_membw_note(i64)
  llvm.func @slab_reclaim()
  llvm.func @page_cache_drain()
  llvm.func @cpu_id() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_may_block() -> i1
  func.func private @sched_parallel_ok() -> i1
  llvm.func @sched_poke_all()
  llvm.func @hp_reclaim() -> i64
  llvm.func @sched_stack_drain(i64)
  llvm.func @kstack_tick(i64)
  llvm.func @kstack_slots_drain()
  llvm.func @mesh_detach_cpu()
  llvm.func @kstack_reap() -> i1
  llvm.func @var_pool(i64) -> !llvm.ptr
  llvm.func @var_drain_all()
  llvm.func @tlsf_alloc(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @tlsf_free(!llvm.ptr)
  llvm.func @mesh_free(!llvm.ptr)
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @drain_req(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>

  // Smallest order with 2^order pages >= bytes: ceil(log2 pages) =
  // 64 - clz(pages - 1) (0 for one page, where clz(0) = 64).
  func.func private @pages_order(%bytes: i64) -> i64 {
    %c4095 = arith.constant 4095 : i64
    %c12 = arith.constant 12 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %b = arith.addi %bytes, %c4095 : i64
    %pages = arith.shrui %b, %c12 : i64
    %pm = arith.subi %pages, %c1 : i64
    %lz = math.ctlz %pm : i64
    %o = arith.subi %c64, %lz : i64
    return %o : i64
  }

  func.func @alloc(%size: i64) -> !llvm.ptr {
    %p = func.call @alloc_once(%size) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %p, %z : !llvm.ptr
    cf.cond_br %none, ^retry, ^done
  ^retry:
    %q = func.call @alloc_retry(%size) : (i64) -> !llvm.ptr
    return %q : !llvm.ptr
  ^done:
    return %p : !llvm.ptr
  }

  func.func private @alloc_retry(%size: i64) -> !llvm.ptr attributes {llvm.passthrough = ["noinline", "cold"]} {
    %may = llvm.call @sched_may_block() : () -> i1
    cf.cond_br %may, ^retry, ^fail
  ^retry:
    func.call @heap_drain_all() : () -> ()
    %p = func.call @alloc_once(%size) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  ^fail:
    %z = llvm.mlir.zero : !llvm.ptr
    return %z : !llvm.ptr
  }

  // One attempt from the size's allocator: slab class, page cache or
  // buddy block.
  func.func private @alloc_once(%n: i64) -> !llvm.ptr {
    %c2048 = arith.constant 2048 : i64
    %c4096 = arith.constant 4096 : i64
    %small = arith.cmpi ule, %n, %c2048 : i64
    %r = scf.if %small -> (!llvm.ptr) {
      %c = llvm.call @sc_for_size(%n) : (i64) -> i64
      %p = llvm.call @slab_alloc(%c) : (i64) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      %onepage = arith.cmpi ule, %n, %c4096 : i64
      %p = scf.if %onepage -> (!llvm.ptr) {
        %q = llvm.call @page_alloc() : () -> !llvm.ptr
        scf.yield %q : !llvm.ptr
      } else {
        %o = func.call @pages_order(%n) : (i64) -> i64
        %np = work.percpu_ref @percpu::@node
        %node = llvm.load %np : !llvm.ptr -> i64
        %q = llvm.call @phys_alloc(%o, %node) : (i64, i64) -> !llvm.ptr
        scf.yield %q : !llvm.ptr
      }
      scf.yield %p : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // A variable-size buffer of n <= VAR_MAX bytes (larger: alloc); freed
  // with free().
  func.func @alloc_var(%n: i64) -> !llvm.ptr {
    %max = layout.constant @VAR_MAX
    %small = arith.cmpi ule, %n, %max : i64
    %r = scf.if %small -> (!llvm.ptr) {
      %np = work.percpu_ref @percpu::@node
      %node = llvm.load %np : !llvm.ptr -> i64
      %pool = llvm.call @var_pool(%node) : (i64) -> !llvm.ptr
      %p = llvm.call @tlsf_alloc(%pool, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %p, %z : !llvm.ptr
      %q = scf.if %none -> (!llvm.ptr) {
        %may = llvm.call @sched_may_block() : () -> i1
        %q1 = scf.if %may -> (!llvm.ptr) {
          func.call @heap_drain_all() : () -> ()
          %q2 = llvm.call @tlsf_alloc(%pool, %n) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.yield %q2 : !llvm.ptr
        } else {
          scf.yield %z : !llvm.ptr
        }
        scf.yield %q1 : !llvm.ptr
      } else {
        scf.yield %p : !llvm.ptr
      }
      scf.yield %q : !llvm.ptr
    } else {
      %p = func.call @alloc(%n) : (i64) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Zeroes [p, p + n) for alloc_zeroed and grp_alloc_zeroed (header,
  // bulk zeroing): a task that may block, with a parallel width of at
  // least 2, splits n >= ZERO_PAR_MIN bytes into ZERO_STRIPE stripes
  // zeroed by work.parallel_for, each stripe with
  // memset_part (streaming stores when the whole buffer reaches
  // mem_nt_threshold) and its bytes charged to the CPU that wrote them
  // (sched_membw_note); smaller buffers and interrupt or atomic context
  // keep one memset, the measured cutoff.  O(n / CPUs) time with enough
  // idle CPUs, O(1) extra space.
  func.func @zero_bulk(%p: !llvm.ptr, %n: i64) {
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %min = layout.constant @ZERO_PAR_MIN
    %big = arith.cmpi uge, %n, %min : i64
    %par = scf.if %big -> (i1) {
      %w = func.call @sched_parallel_ok() : () -> i1
      scf.yield %w : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.if %par {
      %st = layout.constant @ZERO_STRIPE
      %sm = arith.subi %st, %c1 : i64
      %n1 = arith.addi %n, %sm : i64
      %ns = arith.divui %n1, %st : i64
      %c0 = arith.constant 0 : i64
      work.parallel_for %c0 to %ns grain %c1 {
      ^bb0(%i: i64):
        %off = arith.muli %i, %st : i64
        %rest = arith.subi %n, %off : i64
        %len = arith.minui %rest, %st : i64
        %d = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @memset_part(%d, %z8, %len, %n) : (!llvm.ptr, i8, i64, i64) -> ()
        llvm.call @sched_membw_note(%len) : (i64) -> ()
        work.parallel_yield
      }
    } else {
      %r = llvm.call @memset(%p, %z8, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    return
  }

  func.func @alloc_zeroed(%size: i64) -> !llvm.ptr {
    %p = func.call @alloc(%size) : (i64) -> !llvm.ptr
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi ne, %pi, %c0 : i64
    scf.if %ok {
      func.call @zero_bulk(%p, %size) : (!llvm.ptr, i64) -> ()
    }
    return %p : !llvm.ptr
  }

  func.func @free(%p: !llvm.ptr) {
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %c0 = arith.constant 0 : i64
    %nonnull = arith.cmpi ne, %a, %c0 : i64
    cf.cond_br %nonnull, ^classify, ^done
  ^classify:
    %c12 = arith.constant 12 : i64
    %mb = layout.constant @MESH_BASE
    %mp = layout.constant @MESH_PAGES
    %mbytes = arith.shli %mp, %c12 : i64
    %moff = arith.subi %a, %mb : i64
    %inmesh = arith.cmpi ult, %moff, %mbytes : i64
    cf.cond_br %inmesh, ^mesh, ^desc
  ^desc:
    %pfn = arith.shrui %a, %c12 : i64
    %d = llvm.call @phys_desc_get(%pfn) : (i64) -> i64
    %slabbit = arith.constant 128 : i64
    %tlsfbit = layout.constant @DESC_TLSF
    %kindmask = arith.ori %slabbit, %tlsfbit : i64
    %kind = arith.andi %d, %kindmask : i64
    %isslab = arith.cmpi eq, %kind, %slabbit : i64
    cf.cond_br %isslab, ^slab, ^other
  ^slab:
    llvm.call @slab_free_desc(%p, %d) : (!llvm.ptr, i64) -> ()
    return
  ^other:
    %tb = arith.andi %d, %tlsfbit : i64
    %istlsf = arith.cmpi ne, %tb, %c0 : i64
    cf.cond_br %istlsf, ^tlsf, ^pages
  ^pages:
    %largebit = arith.constant 64 : i64
    %lb = arith.andi %d, %largebit : i64
    %islarge = arith.cmpi ne, %lb, %c0 : i64
    %pageoff = arith.constant 4095 : i64
    %off = arith.andi %a, %pageoff : i64
    %aligned = arith.cmpi eq, %off, %c0 : i64
    %large = arith.andi %islarge, %aligned : i1
    cf.cond_br %large, ^owned, ^bad
  ^owned:
    %omask = arith.constant 31 : i64
    %o = arith.andi %d, %omask : i64
    %single = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %single, ^page, ^block
  ^page:
    llvm.call @page_free(%p) : (!llvm.ptr) -> ()
    return
  ^block:
    llvm.call @phys_free_order(%p, %o) : (!llvm.ptr, i64) -> ()
    return
  ^tlsf:
    llvm.call @tlsf_free(%p) : (!llvm.ptr) -> ()
    return
  ^mesh:
    llvm.call @mesh_free(%p) : (!llvm.ptr) -> ()
    return
  ^bad:
    %m = llvm.mlir.addressof @msg_badfree : !llvm.ptr
    llvm.call @r0_panic(%m, %a) : (!llvm.ptr, i64) -> ()
    return
  ^done:
    return
  }

  func.func private @drain_slot(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @drain_req : !llvm.ptr
    %sz = layout.size @drain_req
    %o = arith.muli %cpu, %sz : i64
    %b = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p = layout.addr %b, @drain_req::@pending : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Timer-tick hook: serve a pending drain request for `cpu` (interrupts
  // off).  Retired objects first (they free into this CPU's magazines),
  // then the cached stacks; this CPU's TLB flush then covers every stack
  // freed before the request was posted (kstack_tick); last the magazines
  // and the page cache.
  func.func @heap_drain_tick(%cpu: i64) {
    %p = func.call @drain_slot(%cpu) : (i64) -> !llvm.ptr
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %req = arith.cmpi ne, %v, %c0 : i64
    scf.if %req {
      %f = llvm.call @hp_reclaim() : () -> i64
      llvm.call @sched_stack_drain(%cpu) : (i64) -> ()
      llvm.call @kstack_tick(%cpu) : (i64) -> ()
      llvm.call @kstack_slots_drain() : () -> ()
      llvm.call @mesh_detach_cpu() : () -> ()
      llvm.call @slab_reclaim() : () -> ()
      llvm.call @page_cache_drain() : () -> ()
      llvm.store %c0, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  // One drain request to every CPU; returns once all have served it.
  func.func private @drain_round() {
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = func.call @drain_slot(%i) : (i64) -> !llvm.ptr
      llvm.store %c1, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    // CPUs whose tick is stopped serve it on this interrupt.
    llvm.call @sched_poke_all() : () -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = func.call @drain_slot(%i) : (i64) -> !llvm.ptr
      scf.while : () -> () {
        %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %pending = arith.cmpi ne, %v, %c0 : i64
        scf.if %pending {
          %ms = arith.constant 1000000 : i64
          %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
        }
        scf.condition(%pending)
      } do {
        scf.yield
      }
    }
    return
  }

  // Drains every CPU's caches and deferred frees (header); returns once
  // all are back.  Must be called from a task.
  func.func @heap_drain_all() {
    // Blocks other nodes freed into the per-node variable-size pools.
    llvm.call @var_drain_all() : () -> ()
    func.call @drain_round() : () -> ()
    // Stacks freed in that round wait for every CPU's TLB flush: a second
    // round, posted after the first completed, has each CPU flush.
    %left = llvm.call @kstack_reap() : () -> i1
    scf.if %left {
      func.call @drain_round() : () -> ()
      %more = llvm.call @kstack_reap() : () -> i1
    }
    return
  }
}
