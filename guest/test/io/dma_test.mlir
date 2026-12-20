// DMA API (io/dma.mlir) and IOVA arenas (mm/iova.mlir).
//
// Unit level (every configuration): arena allocation, alignment and phase,
// reservation, coalescing and fragmentation; a randomized stress against a
// shadow bitmap; the per-CPU caches; the direct (no IOMMU) path.
//
// Device level, when the virtio-rng and a second device are translated
// (verify.sh iommu, iommu-fs: VT-d; viommu: virtio-iommu): isolation (the
// rng cannot DMA into a buffer mapped for the other device: the request
// faults, the buffer is untouched, the fault names the rng and the
// address), the mapping cache (a heap block stays mapped at its physical
// address across unmaps, later maps hit without IOMMU work, freeing the
// block revokes it: the next DMA faults), the bounce pool (slab buffers and
// buffers inside larger allocations are copied in for the device and back
// out; DMA pools map in place), scatter lists, deferred frees
// under lazy invalidation (a freed block stays allocated until the IOTLB
// flush; frees batched into few flushes), dma_detach of the last device
// (page tables and IOVA arena released), and map/unmap and r0test block
// throughput numbers ("dma perf:").  Every deliberate DMA to an unmapped
// address prints "dma: expected device fault" first (tools/verify.sh
// accounts the device model's complaint about it).  Failures print "dma:
// BAD step N got X".
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global external @rng_dev() : !llvm.ptr
  llvm.mlir.global external @rng_vq() : !llvm.ptr
  llvm.mlir.global external @vtd_last_fault() : !llvm.array<4 x i64>
  llvm.mlir.global external @viommu_last_fault() : !llvm.array<4 x i64>
  llvm.func @iova_create(i64, i64) -> !llvm.ptr
  llvm.func @iova_destroy(!llvm.ptr)
  llvm.func @iova_alloc(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @iova_free(!llvm.ptr, i64, i64) -> i64
  llvm.func @iova_reserve(!llvm.ptr, i64, i64) -> i64
  llvm.func @iova_alloc_fast(!llvm.ptr, i64) -> i64
  llvm.func @iova_free_fast(!llvm.ptr, i64, i64) -> i64
  llvm.func @iova_drain(!llvm.ptr) -> i64
  llvm.func @iova_find(!llvm.ptr, i64) -> i64
  llvm.func @iova_free_units(!llvm.ptr) -> i64
  llvm.func @dma_attach(!llvm.ptr) -> i64
  llvm.func @dma_detach(!llvm.ptr) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @dma_pool_mark(!llvm.ptr) -> i64
  llvm.func @dma_map(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @dma_unmap(!llvm.ptr, i64, i64) -> i64
  llvm.func @dma_map_sg(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @dma_unmap_sg(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @dma_alloc_coherent(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @dma_free_coherent(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @dma_translated(!llvm.ptr) -> i1
  llvm.func @dma_set_strict(!llvm.ptr, i1) -> i64
  llvm.func @dma_sync(!llvm.ptr) -> i64
  llvm.func @dma_iova_used(!llvm.ptr, i64) -> i1
  llvm.func @dma_stat(!llvm.ptr, i64) -> i64
  llvm.func @vtd_units() -> i64
  llvm.func @vtd_faults() -> i64
  llvm.func @vtd_translate(i64, i64) -> i64
  llvm.func @vtd_domain_tables() -> i64
  llvm.func @phys_desc_get(i64) -> i64
  llvm.func @viommu_faults() -> i64
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @vq_call_dma(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @pci_bdf(i64, i64, i64) -> i64
  llvm.func @pci_read32(i64, i64) -> i32
  llvm.func @vtd_owner(i64) -> i64
  llvm.func @blk_find(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_yield()
  llvm.func @sort_u64(!llvm.ptr, i64)
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_got(" got \00")
  llvm.mlir.global internal constant @m_fault("dma: expected device fault\0A\00")
  llvm.mlir.global internal constant @m_none("dma: no two translated devices\0A\00")
  llvm.mlir.global internal constant @m_sg1("dma: 64 x 4 KiB transient: dma_map_sg+dma_unmap_sg \00")
  llvm.mlir.global internal constant @m_sg2(" ns, one dma_map+dma_unmap each \00")
  llvm.mlir.global internal constant @m_sg3(" ns\0A\00")
  llvm.mlir.global internal @g_sgbuf(dense<0> : tensor<262144xi8>) {alignment = 4096 : i64} : !llvm.array<262144 x i8>
  llvm.mlir.global internal constant @m_perf("dma perf: translated \00")
  llvm.mlir.global internal constant @m_cached(" map+unmap ns: cached 4KiB \00")
  llvm.mlir.global internal constant @m_bounce(" bounce 64B \00")
  llvm.mlir.global internal constant @m_trans(" transient 4KiB \00")
  llvm.mlir.global internal constant @m_blk("dma perf: blk translated \00")
  llvm.mlir.global internal constant @m_seq(" 64KiB read MiB/s \00")
  llvm.mlir.global internal constant @m_iops(" 4KiB read IOPS \00")
  llvm.mlir.global internal constant @m_riops(" 4KiB random read IOPS \00")
  llvm.mlir.global internal constant @m_hits(" cache hits \00")
  llvm.mlir.global internal constant @m_miss(" misses \00")
  // Memory outside every heap block (the kernel image): transient mappings.
  llvm.mlir.global internal @g_buf(dense<0> : tensor<8192xi8>) {alignment = 4096 : i64} : !llvm.array<8192 x i8>
  llvm.mlir.global internal constant @m_r0test("r0test\00")
  llvm.mlir.global internal constant @m_att1("dma: attach+detach of \00")
  llvm.mlir.global internal constant @m_att2(" groups, median of 5 rounds: serial \00")
  llvm.mlir.global internal constant @m_att3("), concurrent \00")
  llvm.mlir.global internal constant @m_att4(")\0A\00")
  llvm.mlir.global internal constant @m_att5(" ns (attach \00")
  llvm.mlir.global internal constant @m_att6(", detach \00")
  llvm.mlir.global internal constant @m_cp1("dma: cache hit map+unmap ns: 1 task \00")
  llvm.mlir.global internal constant @m_cp2(", \00")
  llvm.mlir.global internal constant @m_cp3(" tasks \00")
  llvm.mlir.global internal constant @m_cp4(" (aggregate); bounce 64B: 1 task \00")
  llvm.mlir.global internal constant @m_cp5(", tasks \00")
  llvm.mlir.global internal constant @m_cp6(" (aggregate)\0A\00")

  func.func private @expect_true(%acc: i64, %step: i64, %ok: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = arith.extui %ok : i1 to i64
    %r = func.call @t_expect_eq(%acc, %v, %c1, %step) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func private @nl() {
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  //===-- IOVA arenas -------------------------------------------------------===//

  // Fixed scenarios: alignment and phase, wrong frees, reservation,
  // coalescing back to one segment, fragmentation.
  func.func @test_iova_arena() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %c150 = arith.constant 150 : i64
    %c1025 = arith.constant 1025 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %a = llvm.call @iova_create(%c1, %c1025) : (i64, i64) -> !llvm.ptr
    %x = llvm.call @iova_alloc(%a, %c4, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %s1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%c0, %x, %c1, %s1) : (i64, i64, i64, i64) -> i64
    // 8 units with start = 3 (mod 8).
    %y = llvm.call @iova_alloc(%a, %c8, %c8, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
    %ym = arith.andi %y, %c7 : i64
    %s2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %ym, %c3, %s2) : (i64, i64, i64, i64) -> i64
    %bada = llvm.call @iova_alloc(%a, %c4, %c3, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %s3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %bada, %einval, %s3) : (i64, i64, i64, i64) -> i64
    %wf = llvm.call @iova_free(%a, %x, %c3) : (!llvm.ptr, i64, i64) -> i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %wf, %einval, %s4) : (i64, i64, i64, i64) -> i64
    %f1 = llvm.call @iova_free(%a, %x, %c4) : (!llvm.ptr, i64, i64) -> i64
    %df = llvm.call @iova_free(%a, %x, %c4) : (!llvm.ptr, i64, i64) -> i64
    %s5 = arith.constant 5 : i64
    %a5a = func.call @t_expect_eq(%a4, %f1, %c0, %s5) : (i64, i64, i64, i64) -> i64
    %s6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a5a, %df, %einval, %s6) : (i64, i64, i64, i64) -> i64
    // Reserve [100, 200): reported reserved; never handed out.
    %rs = llvm.call @iova_reserve(%a, %c100, %c100) : (!llvm.ptr, i64, i64) -> i64
    %k = llvm.call @iova_find(%a, %c150) : (!llvm.ptr, i64) -> i64
    %s7 = arith.constant 7 : i64
    %a6a = func.call @t_expect_eq(%a5, %rs, %c0, %s7) : (i64, i64, i64, i64) -> i64
    %s8 = arith.constant 8 : i64
    %a6 = func.call @t_expect_eq(%a6a, %k, %c2, %s8) : (i64, i64, i64, i64) -> i64
    // Take everything left in 1-unit pieces; none lands in the reservation.
    %left = llvm.call @iova_free_units(%a) : (!llvm.ptr) -> i64
    %bad:2 = scf.for %i = %c0 to %left step %c1 iter_args(%b = %c0, %fails = %c0) -> (i64, i64) : i64 {
      %u = llvm.call @iova_alloc(%a, %c1, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %lo = arith.cmpi uge, %u, %c100 : i64
      %hi = arith.cmpi ult, %u, %c150 : i64
      %c200 = arith.constant 200 : i64
      %hi2 = arith.cmpi ult, %u, %c200 : i64
      %inres = arith.andi %lo, %hi2 : i1
      %neg = arith.cmpi slt, %u, %c0 : i64
      %e = arith.ori %inres, %neg : i1
      %ei = arith.extui %e : i1 to i64
      %b1 = arith.ori %b, %ei : i64
      scf.yield %b1, %fails : i64, i64
    }
    %s9 = arith.constant 9 : i64
    %a7 = func.call @t_expect_eq(%a6, %bad#0, %c0, %s9) : (i64, i64, i64, i64) -> i64
    %full = llvm.call @iova_alloc(%a, %c1, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %s10 = arith.constant 10 : i64
    %a8 = func.call @t_expect_eq(%a7, %full, %enospc, %s10) : (i64, i64, i64, i64) -> i64
    llvm.call @iova_destroy(%a) : (!llvm.ptr) -> ()
    // Fragmentation: 64 single units, every other one freed: 32 free
    // units and no room for 2 (so 32 one-unit segments); the rest freed:
    // they coalesce into one segment that holds all 64 again.
    %b = llvm.call @iova_create(%c0, %c64) : (i64, i64) -> !llvm.ptr
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %u = llvm.call @iova_alloc(%b, %c1, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    }
    scf.for %i = %c0 to %c64 step %c2 : i64 {
      %e = llvm.call @iova_free(%b, %i, %c1) : (!llvm.ptr, i64, i64) -> i64
    }
    %fu = llvm.call @iova_free_units(%b) : (!llvm.ptr) -> i64
    %c32 = arith.constant 32 : i64
    %s11 = arith.constant 11 : i64
    %a10 = func.call @t_expect_eq(%a8, %fu, %c32, %s11) : (i64, i64, i64, i64) -> i64
    %two = llvm.call @iova_alloc(%b, %c2, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %s13 = arith.constant 13 : i64
    %a11 = func.call @t_expect_eq(%a10, %two, %enospc, %s13) : (i64, i64, i64, i64) -> i64
    scf.for %i = %c1 to %c64 step %c2 : i64 {
      %e = llvm.call @iova_free(%b, %i, %c1) : (!llvm.ptr, i64, i64) -> i64
    }
    %all = llvm.call @iova_alloc(%b, %c64, %c64, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %s15 = arith.constant 15 : i64
    %a13 = func.call @t_expect_eq(%a11, %all, %c0, %s15) : (i64, i64, i64, i64) -> i64
    llvm.call @iova_destroy(%b) : (!llvm.ptr) -> ()
    return %a13 : i64
  }

  // xorshift64 step.
  func.func private @rnd(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // Bits [s, s + n) of the bitmap set (on) or cleared; returns how many
  // were already in the target state (must be 0).
  func.func private @mark(%bm: !llvm.ptr, %s: i64, %n: i64, %on: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %e = arith.addi %s, %n : i64
    %r = scf.for %u = %s to %e step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %byte = arith.shrui %u, %c3 : i64
      %bit = arith.andi %u, %c7 : i64
      %p = llvm.getelementptr %bm[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v8 = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %v8 : i8 to i64
      %m = arith.shli %c1, %bit : i64
      %has0 = arith.andi %v, %m : i64
      %has = arith.cmpi ne, %has0, %c0 : i64
      %clash = arith.cmpi eq, %has, %on : i1
      %set = arith.ori %v, %m : i64
      %m1 = arith.constant -1 : i64
      %nm = arith.xori %m, %m1 : i64
      %clr = arith.andi %v, %nm : i64
      %nv = arith.select %on, %set, %clr : i64
      %n8 = arith.trunci %nv : i64 to i8
      llvm.store %n8, %p : i8, !llvm.ptr
      %ci = arith.extui %clash : i1 to i64
      %acc1 = arith.addi %acc, %ci : i64
      scf.yield %acc1 : i64
    }
    return %r : i64
  }

  // 20000 random operations on [1, 65536): allocations of 1..300 units
  // (at most 200 live)
  // with alignments up to 64 and random phases, frees of random live
  // ranges; a shadow bitmap catches overlap, every start honours its
  // alignment and phase, and after freeing everything the arena is one
  // free segment again.  Then the per-CPU caches: a freed small range comes
  // back first (LIFO magazine) and iova_drain returns cached ranges.
  func.func @test_iova_stress() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %c8192 = arith.constant 8192 : i64
    %end = arith.constant 65536 : i64
    %ops = arith.constant 20000 : i64
    %true = arith.constant true
    %false = arith.constant false
    %a = llvm.call @iova_create(%c1, %end) : (i64, i64) -> !llvm.ptr
    %bm = llvm.call @alloc_zeroed(%c8192) : (i64) -> !llvm.ptr
    // Live ranges {start, n} x 200 (at most ~60% of the space in use).
    %lbytes = arith.constant 8192 : i64
    %live = llvm.call @alloc_zeroed(%lbytes) : (i64) -> !llvm.ptr
    %seed = arith.constant 88172645463325252 : i64
    %res:4 = scf.for %i = %c0 to %ops step %c1 iter_args(%x = %seed, %nl = %c0, %bad = %c0, %fails = %c0) -> (i64, i64, i64, i64) : i64 {
      %x1 = func.call @rnd(%x) : (i64) -> i64
      %pick = arith.andi %x1, %c3 : i64
      %grow = arith.cmpi ne, %pick, %c0 : i64
      %roomy = arith.cmpi ult, %nl, %c200 : i64
      %none = arith.cmpi eq, %nl, %c0 : i64
      %g0 = arith.andi %grow, %roomy : i1
      %doalloc = arith.ori %g0, %none : i1
      %o:3 = scf.if %doalloc -> (i64, i64, i64) {
        %x2 = arith.shrui %x1, %c8 : i64
        %n0 = arith.remui %x2, %c300 : i64
        %n = arith.addi %n0, %c1 : i64
        %x3 = arith.shrui %x1, %c24 : i64
        %ak = arith.remui %x3, %c7 : i64
        %align = arith.shli %c1, %ak : i64
        %am = arith.subi %align, %c1 : i64
        %c40 = arith.constant 40 : i64
        %x4 = arith.shrui %x1, %c40 : i64
        %phase = arith.andi %x4, %am : i64
        %s = llvm.call @iova_alloc(%a, %n, %align, %phase) : (!llvm.ptr, i64, i64, i64) -> i64
        %ok = arith.cmpi sge, %s, %c0 : i64
        %rr:3 = scf.if %ok -> (i64, i64, i64) {
          %sp = arith.andi %s, %am : i64
          %phok = arith.cmpi eq, %sp, %phase : i64
          %clash = func.call @mark(%bm, %s, %n, %true) : (!llvm.ptr, i64, i64, i1) -> i64
          %nz = arith.cmpi ne, %clash, %c0 : i64
          %nph = arith.xori %phok, %true : i1
          %b0 = arith.ori %nz, %nph : i1
          %bi = arith.extui %b0 : i1 to i64
          %bad1 = arith.ori %bad, %bi : i64
          %lo = arith.muli %nl, %c16 : i64
          %lp = llvm.getelementptr %live[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %s, %lp : i64, !llvm.ptr
          %lpn = llvm.getelementptr %lp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %n, %lpn : i64, !llvm.ptr
          %nl1 = arith.addi %nl, %c1 : i64
          scf.yield %nl1, %bad1, %fails : i64, i64, i64
        } else {
          %f1 = arith.addi %fails, %c1 : i64
          scf.yield %nl, %bad, %f1 : i64, i64, i64
        }
        scf.yield %rr#0, %rr#1, %rr#2 : i64, i64, i64
      } else {
        %x2 = arith.shrui %x1, %c8 : i64
        %j = arith.remui %x2, %nl : i64
        %jo = arith.muli %j, %c16 : i64
        %jp = llvm.getelementptr %live[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s = llvm.load %jp : !llvm.ptr -> i64
        %jpn = llvm.getelementptr %jp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %n = llvm.load %jpn : !llvm.ptr -> i64
        %fr = llvm.call @iova_free(%a, %s, %n) : (!llvm.ptr, i64, i64) -> i64
        %clash = func.call @mark(%bm, %s, %n, %false) : (!llvm.ptr, i64, i64, i1) -> i64
        %e0 = arith.cmpi ne, %fr, %c0 : i64
        %e1 = arith.cmpi ne, %clash, %c0 : i64
        %b0 = arith.ori %e0, %e1 : i1
        %bi = arith.extui %b0 : i1 to i64
        %bad1 = arith.ori %bad, %bi : i64
        // The last entry moves into the hole.
        %nl1 = arith.subi %nl, %c1 : i64
        %lo = arith.muli %nl1, %c16 : i64
        %lp = llvm.getelementptr %live[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ls = llvm.load %lp : !llvm.ptr -> i64
        %lpn = llvm.getelementptr %lp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ln = llvm.load %lpn : !llvm.ptr -> i64
        llvm.store %ls, %jp : i64, !llvm.ptr
        llvm.store %ln, %jpn : i64, !llvm.ptr
        scf.yield %nl1, %bad1, %fails : i64, i64, i64
      }
      scf.yield %x1, %o#0, %o#1, %o#2 : i64, i64, i64, i64
    }
    %s1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%c0, %res#2, %c0, %s1) : (i64, i64, i64, i64) -> i64
    %s2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %res#3, %c0, %s2) : (i64, i64, i64, i64) -> i64
    scf.for %j = %c0 to %res#1 step %c1 : i64 {
      %jo = arith.muli %j, %c16 : i64
      %jp = llvm.getelementptr %live[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %s = llvm.load %jp : !llvm.ptr -> i64
      %jpn = llvm.getelementptr %jp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = llvm.load %jpn : !llvm.ptr -> i64
      %fr = llvm.call @iova_free(%a, %s, %n) : (!llvm.ptr, i64, i64) -> i64
    }
    %fu = llvm.call @iova_free_units(%a) : (!llvm.ptr) -> i64
    %total = arith.subi %end, %c1 : i64
    %s3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %fu, %total, %s3) : (i64, i64, i64, i64) -> i64
    // Everything coalesced: the whole span is one free run.
    %whole = llvm.call @iova_alloc(%a, %total, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %whole, %c1, %s4) : (i64, i64, i64, i64) -> i64
    %wf = llvm.call @iova_free(%a, %c1, %total) : (!llvm.ptr, i64, i64) -> i64
    // Caches: 3 units round up to a size-aligned 4; the range freed last
    // is handed out first; draining returns the two cached ranges.  The
    // task stays on its CPU meanwhile (its magazines).
    llvm.call @preempt_disable() : () -> ()
    %u1 = llvm.call @iova_alloc_fast(%a, %c3) : (!llvm.ptr, i64) -> i64
    %u2 = llvm.call @iova_alloc_fast(%a, %c3) : (!llvm.ptr, i64) -> i64
    %m1 = arith.andi %u1, %c3 : i64
    %m2 = arith.andi %u2, %c3 : i64
    %mm = arith.ori %m1, %m2 : i64
    %s5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %mm, %c0, %s5) : (i64, i64, i64, i64) -> i64
    %ff1 = llvm.call @iova_free_fast(%a, %u1, %c3) : (!llvm.ptr, i64, i64) -> i64
    %ff2 = llvm.call @iova_free_fast(%a, %u2, %c3) : (!llvm.ptr, i64, i64) -> i64
    %u3 = llvm.call @iova_alloc_fast(%a, %c3) : (!llvm.ptr, i64) -> i64
    %s6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %u3, %u2, %s6) : (i64, i64, i64, i64) -> i64
    %ff3 = llvm.call @iova_free_fast(%a, %u3, %c3) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    %dr = llvm.call @iova_drain(%a) : (!llvm.ptr) -> i64
    %c2 = arith.constant 2 : i64
    %s7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %dr, %c2, %s7) : (i64, i64, i64, i64) -> i64
    %fu2 = llvm.call @iova_free_units(%a) : (!llvm.ptr) -> i64
    %s8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %fu2, %total, %s8) : (i64, i64, i64, i64) -> i64
    llvm.call @iova_destroy(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%bm) : (!llvm.ptr) -> ()
    llvm.call @free(%live) : (!llvm.ptr) -> ()
    return %a8 : i64
  }

  // Without an IOMMU (null device) addresses are physical and nothing is
  // allocated; coherent memory is whole zeroed pages.
  func.func @test_dma_direct() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %c4095 = arith.constant 4095 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = llvm.call @alloc(%c100) : (i64) -> !llvm.ptr
    %bi = llvm.ptrtoint %b : !llvm.ptr to i64
    %d = llvm.call @dma_map(%null, %b, %c100, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %s1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%c0, %d, %bi, %s1) : (i64, i64, i64, i64) -> i64
    %u = llvm.call @dma_unmap(%null, %d, %c100) : (!llvm.ptr, i64, i64) -> i64
    %s2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %u, %c0, %s2) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %p = llvm.call @dma_alloc_coherent(%null, %c100, %out) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %addr = llvm.load %out : !llvm.ptr -> i64
    %s3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %addr, %pi, %s3) : (i64, i64, i64, i64) -> i64
    %mis = arith.andi %pi, %c4095 : i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %mis, %c0, %s4) : (i64, i64, i64, i64) -> i64
    %fc = llvm.call @dma_free_coherent(%null, %p, %c100, %addr) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %s5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %fc, %c0, %s5) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %a5 : i64
  }

  //===-- devices -----------------------------------------------------------===//

  // The rng's PCI record when its DMA is translated, else null.
  func.func private @rng_pci() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
    %d = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %dn -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %p = llvm.call @virtio_pci(%d) : (!llvm.ptr) -> !llvm.ptr
      %t = llvm.call @dma_translated(%p) : (!llvm.ptr) -> i1
      %x = llvm.select %t, %p, %null : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // A translated PCI function other than `a` (null without one).
  func.func private @other(%a: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @pci_dev_count() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %t = llvm.call @dma_translated(%d) : (!llvm.ptr) -> i1
      %ne = llvm.icmp "ne" %d, %a : !llvm.ptr
      %free = llvm.icmp "eq" %acc, %null : !llvm.ptr
      %k0 = arith.andi %t, %ne : i1
      %k = arith.andi %k0, %free : i1
      %x = llvm.select %k, %d, %acc : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @rid_of(%pci: !llvm.ptr) -> i64 {
    %c8 = arith.constant 8 : i64
    %b = layout.load %pci, @pci::@bdf : !llvm.ptr -> i32
    %bdf = arith.extui %b : i32 to i64
    %r = arith.shrui %bdf, %c8 : i64
    return %r : i64
  }

  func.func private @vtd() -> i1 {
    %c0 = arith.constant 0 : i64
    %n = llvm.call @vtd_units() : () -> i64
    %r = arith.cmpi ne, %n, %c0 : i64
    return %r : i1
  }

  // Faults recorded by the IOMMU in use.
  func.func private @faults() -> i64 {
    %v = func.call @vtd() : () -> i1
    %r = scf.if %v -> (i64) {
      %x = llvm.call @vtd_faults() : () -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @viommu_faults() : () -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // The latest fault's requester id and page address.
  func.func private @last_fault() -> (i64, i64) {
    %m = arith.constant -4096 : i64
    %v = func.call @vtd() : () -> i1
    %s, %a = scf.if %v -> (i64, i64) {
      %lf = llvm.mlir.addressof @vtd_last_fault : !llvm.ptr
      %p1 = llvm.getelementptr %lf[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %lf[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %x = llvm.load %p1 : !llvm.ptr -> i64
      %y = llvm.load %p2 : !llvm.ptr -> i64
      scf.yield %x, %y : i64, i64
    } else {
      %lf = llvm.mlir.addressof @viommu_last_fault : !llvm.ptr
      %x = layout.load %lf, @viommu_fault_rec::@endpoint : !llvm.ptr -> i64
      %y = layout.load %lf, @viommu_fault_rec::@address : !llvm.ptr -> i64
      scf.yield %x, %y : i64, i64
    }
    %ap = arith.andi %a, %m : i64
    return %s, %ap : i64, i64
  }

  // The rng writes 16 bytes at device address `addr` (premapped request
  // on its queue): the used length or the transport's errno.  A write the
  // IOMMU blocks never reaches memory, whatever the device model then
  // reports (QEMU completes the request as if it had written).
  func.func private @rng_dma(%addr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %tmo = arith.constant 300000000 : i64
    %dsgb = layout.size @sg
    %dsg = llvm.alloca %dsgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %addr, %dsg, @sg::@addr : i64, !llvm.ptr
    layout.store %c16, %dsg, @sg::@len : i64, !llvm.ptr
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %vcd_null = llvm.mlir.zero : !llvm.ptr
    %r = llvm.call @vq_call_dma(%q, %dsg, %c0, %c1, %tmo, %vcd_null, %vcd_null) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // Bytes of [p, p + n) different from 0x5A.
  func.func private @dirty(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pat = arith.constant 90 : i8
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %d = arith.cmpi ne, %v, %pat : i8
      %di = arith.extui %d : i1 to i64
      %a1 = arith.addi %acc, %di : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  func.func private @expect_fault() {
    %m = llvm.mlir.addressof @m_fault : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return
  }

  // The rng (device A) aims at a page mapped for device B (a 64 KiB heap
  // block, cached in B's domain at its physical address): A's domain has
  // nothing there, so the write faults (fault record naming A and the page)
  // and B's buffer stays untouched; the same request after mapping the
  // buffer for A succeeds.
  func.func @test_dma_isolation() -> i64 attributes {test.cases = "iommu,iommu-fs,unplug,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %c64k = arith.constant 65536 : i64
    %pat = arith.constant 90 : i8
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @rng_pci() : () -> !llvm.ptr
    %ha = llvm.icmp "ne" %a, %null : !llvm.ptr
    %b = scf.if %ha -> (!llvm.ptr) {
      %x = func.call @other(%a) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %hb = llvm.icmp "ne" %b, %null : !llvm.ptr
    %r = scf.if %hb -> (i64) {
      %sa = llvm.call @dma_set_strict(%a, %true) : (!llvm.ptr, i1) -> i64
      %sb = llvm.call @dma_set_strict(%b, %true) : (!llvm.ptr, i1) -> i64
      %x = llvm.call @alloc_zeroed(%c64k) : (i64) -> !llvm.ptr
      %m0 = llvm.call @memset(%x, %pat, %c64k) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %ib = llvm.call @dma_map(%b, %x, %c64k, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %okb = arith.cmpi sge, %ib, %c0 : i64
      %s1 = arith.constant 1 : i64
      %a1x = func.call @expect_true(%c0, %s1, %okb) : (i64, i64, i1) -> i64
      // A heap block: cached at its physical address.
      %xi = llvm.ptrtoint %x : !llvm.ptr to i64
      %s13 = arith.constant 13 : i64
      %a1 = func.call @t_expect_eq(%a1x, %ib, %xi, %s13) : (i64, i64, i64, i64) -> i64
      // A page of B's range that A's IOVA space does not use at all.
      %m1 = arith.constant -1 : i64
      %k = scf.for %i = %c0 to %c16 step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
        %o = arith.muli %i, %c4096 : i64
        %t = arith.addi %ib, %o : i64
        %used = llvm.call @dma_iova_used(%a, %t) : (!llvm.ptr, i64) -> i1
        %free = arith.cmpi slt, %acc, %c0 : i64
        %nu = arith.xori %used, %true : i1
        %take = arith.andi %free, %nu : i1
        %n = arith.select %take, %t, %acc : i64
        scf.yield %n : i64
      }
      %found = arith.cmpi sge, %k, %c0 : i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @expect_true(%a1, %s2, %found) : (i64, i64, i1) -> i64
      %ok2 = arith.andi %found, %okb : i1
      %res = scf.if %ok2 -> (i64) {
        %rida = func.call @rid_of(%a) : (!llvm.ptr) -> i64
        %v = func.call @vtd() : () -> i1
        %a3 = scf.if %v -> (i64) {
          %tr = llvm.call @vtd_translate(%rida, %k) : (i64, i64) -> i64
          %neg = arith.cmpi slt, %tr, %c0 : i64
          %s3 = arith.constant 3 : i64
          %y = func.call @expect_true(%a2, %s3, %neg) : (i64, i64, i1) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %a2 : i64
        }
        func.call @expect_fault() : () -> ()
        %f0 = func.call @faults() : () -> i64
        %got = func.call @rng_dma(%k) : (i64) -> i64
        %dz = func.call @dirty(%x, %c64k) : (!llvm.ptr, i64) -> i64
        %s5 = arith.constant 5 : i64
        %a5 = func.call @t_expect_eq(%a3, %dz, %c0, %s5) : (i64, i64, i64, i64) -> i64
        %f1 = func.call @faults() : () -> i64
        %more = arith.cmpi ugt, %f1, %f0 : i64
        %s6 = arith.constant 6 : i64
        %a6 = func.call @expect_true(%a5, %s6, %more) : (i64, i64, i1) -> i64
        %src, %page = func.call @last_fault() : () -> (i64, i64)
        %s7 = arith.constant 7 : i64
        %a7 = func.call @t_expect_eq(%a6, %src, %rida, %s7) : (i64, i64, i64, i64) -> i64
        %km = arith.constant -4096 : i64
        %kp = arith.andi %k, %km : i64
        %s8 = arith.constant 8 : i64
        %a8 = func.call @t_expect_eq(%a7, %page, %kp, %s8) : (i64, i64, i64, i64) -> i64
        // Control: the same buffer mapped for A.
        %ia = llvm.call @dma_map(%a, %x, %c4096, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %got2 = func.call @rng_dma(%ia) : (i64) -> i64
        %s9 = arith.constant 9 : i64
        %a9 = func.call @t_expect_eq(%a8, %got2, %c16, %s9) : (i64, i64, i64, i64) -> i64
        %dz2 = func.call @dirty(%x, %c16) : (!llvm.ptr, i64) -> i64
        %wrote = arith.cmpi ne, %dz2, %c0 : i64
        %s10 = arith.constant 10 : i64
        %a10 = func.call @expect_true(%a9, %s10, %wrote) : (i64, i64, i1) -> i64
        %u1 = llvm.call @dma_unmap(%a, %ia, %c4096) : (!llvm.ptr, i64, i64) -> i64
        %s11 = arith.constant 11 : i64
        %a11 = func.call @t_expect_eq(%a10, %u1, %c0, %s11) : (i64, i64, i64, i64) -> i64
        scf.yield %a11 : i64
      } else {
        scf.yield %a2 : i64
      }
      %u2 = scf.if %okb -> (i64) {
        %y = llvm.call @dma_unmap(%b, %ib, %c64k) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %s12 = arith.constant 12 : i64
      %a12 = func.call @t_expect_eq(%res, %u2, %c0, %s12) : (i64, i64, i64, i64) -> i64
      %sa2 = llvm.call @dma_set_strict(%a, %false) : (!llvm.ptr, i1) -> i64
      %sb2 = llvm.call @dma_set_strict(%b, %false) : (!llvm.ptr, i1) -> i64
      llvm.call @free(%x) : (!llvm.ptr) -> ()
      scf.yield %a12 : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // The mapping cache on the rng (strict invalidation): a heap page maps at
  // its physical address; after dma_unmap it stays mapped (mapping it again
  // is a cache hit, the device can still write it);
  // freeing the page revokes the mapping: the next write faults.
  func.func @test_dma_cache_revoke() -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %pat = arith.constant 90 : i8
    %efault = arith.constant -14 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @rng_pci() : () -> !llvm.ptr
    %ha = llvm.icmp "ne" %a, %null : !llvm.ptr
    %r = scf.if %ha -> (i64) {
      %sa = llvm.call @dma_set_strict(%a, %true) : (!llvm.ptr, i1) -> i64
      %rid = func.call @rid_of(%a) : (!llvm.ptr) -> i64
      %v = func.call @vtd() : () -> i1
      %x = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %xi = llvm.ptrtoint %x : !llvm.ptr to i64
      %ia = llvm.call @dma_map(%a, %x, %c4096, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %s1 = arith.constant 1 : i64
      %a1 = func.call @t_expect_eq(%c0, %ia, %xi, %s1) : (i64, i64, i64, i64) -> i64
      %got = func.call @rng_dma(%ia) : (i64) -> i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @t_expect_eq(%a1, %got, %c16, %s2) : (i64, i64, i64, i64) -> i64
      %u = llvm.call @dma_unmap(%a, %ia, %c4096) : (!llvm.ptr, i64, i64) -> i64
      %s3 = arith.constant 3 : i64
      %a3 = func.call @t_expect_eq(%a2, %u, %c0, %s3) : (i64, i64, i64, i64) -> i64
      // Mapping the page again: a hit at the same address.
      %h0 = llvm.call @dma_stat(%a, %c8) : (!llvm.ptr, i64) -> i64
      %i8 = llvm.call @dma_map(%a, %x, %c4096, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %h1 = llvm.call @dma_stat(%a, %c8) : (!llvm.ptr, i64) -> i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @t_expect_eq(%a3, %i8, %xi, %s4) : (i64, i64, i64, i64) -> i64
      %hd = arith.subi %h1, %h0 : i64
      %c1 = arith.constant 1 : i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @t_expect_eq(%a4, %hd, %c1, %s5) : (i64, i64, i64, i64) -> i64
      %u8 = llvm.call @dma_unmap(%a, %i8, %c4096) : (!llvm.ptr, i64, i64) -> i64
      // Unmapped but cached: the device still reaches the page.
      %m0 = llvm.call @memset(%x, %pat, %c4096) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %got2 = func.call @rng_dma(%ia) : (i64) -> i64
      %s6 = arith.constant 6 : i64
      %a6 = func.call @t_expect_eq(%a5, %got2, %c16, %s6) : (i64, i64, i64, i64) -> i64
      %dz = func.call @dirty(%x, %c16) : (!llvm.ptr, i64) -> i64
      %wrote = arith.cmpi ne, %dz, %c0 : i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @expect_true(%a6, %s7, %wrote) : (i64, i64, i1) -> i64
      // Freeing the page revokes it (strict: before free returns).
      llvm.call @free(%x) : (!llvm.ptr) -> ()
      %a8 = scf.if %v -> (i64) {
        %t = llvm.call @vtd_translate(%rid, %ia) : (i64, i64) -> i64
        %s8 = arith.constant 8 : i64
        %y = func.call @t_expect_eq(%a7, %t, %efault, %s8) : (i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        %used = llvm.call @dma_iova_used(%a, %ia) : (!llvm.ptr, i64) -> i1
        %gone = arith.xori %used, %true : i1
        %s8 = arith.constant 8 : i64
        %y = func.call @expect_true(%a7, %s8, %gone) : (i64, i64, i1) -> i64
        scf.yield %y : i64
      }
      func.call @expect_fault() : () -> ()
      %f0 = func.call @faults() : () -> i64
      %got3 = func.call @rng_dma(%ia) : (i64) -> i64
      %f1 = func.call @faults() : () -> i64
      %more = arith.cmpi ugt, %f1, %f0 : i64
      %s9 = arith.constant 9 : i64
      %a9 = func.call @expect_true(%a8, %s9, %more) : (i64, i64, i1) -> i64
      %src, %page = func.call @last_fault() : () -> (i64, i64)
      %km = arith.constant -4096 : i64
      %kp = arith.andi %ia, %km : i64
      %s10 = arith.constant 10 : i64
      %a10 = func.call @t_expect_eq(%a9, %page, %kp, %s10) : (i64, i64, i64, i64) -> i64
      %sa2 = llvm.call @dma_set_strict(%a, %false) : (!llvm.ptr, i1) -> i64
      scf.yield %a10 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Count of non-zero bytes of [p, p + n).
  func.func private @nonzero(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i8
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %d = arith.cmpi ne, %v, %z : i8
      %di = arith.extui %d : i1 to i64
      %a1 = arith.addi %acc, %di : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  // The bounce pool: a slab buffer gets a slot in the identity window (not
  // its own address) holding a copy of it (DMA_TO_DEVICE); a device write
  // into a slab buffer lands in the slot and reaches the buffer only at
  // dma_unmap (DMA_FROM_DEVICE).  A buffer inside a larger allocation is
  // bounced too, unless its block was designated a DMA pool.
  func.func @test_dma_bounce() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %pat = arith.constant 90 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @rng_pci() : () -> !llvm.ptr
    %ha = llvm.icmp "ne" %a, %null : !llvm.ptr
    %r = scf.if %ha -> (i64) {
      %s = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
      %si = llvm.ptrtoint %s : !llvm.ptr to i64
      %m0 = llvm.call @memset(%s, %pat, %c64) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %in0 = llvm.call @dma_stat(%a, %c15) : (!llvm.ptr, i64) -> i64
      %ident = llvm.call @dma_stat(%a, %c14) : (!llvm.ptr, i64) -> i64
      %d = llvm.call @dma_map(%a, %s, %c64, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi sge, %d, %c0 : i64
      %other = arith.cmpi ne, %d, %si : i64
      %inw = arith.cmpi ult, %d, %ident : i64
      %b0 = arith.andi %ok, %other : i1
      %b1 = arith.andi %b0, %inw : i1
      %s1 = arith.constant 1 : i64
      %a1 = func.call @expect_true(%c0, %s1, %b1) : (i64, i64, i1) -> i64
      %in1 = llvm.call @dma_stat(%a, %c15) : (!llvm.ptr, i64) -> i64
      %ind = arith.subi %in1, %in0 : i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @t_expect_eq(%a1, %ind, %c1, %s2) : (i64, i64, i64, i64) -> i64
      // The slot (identity window: device address = physical = kernel
      // address) holds the copy.
      %a3 = scf.if %b1 -> (i64) {
        %slot = llvm.inttoptr %d : i64 to !llvm.ptr
        %dz = func.call @dirty(%slot, %c64) : (!llvm.ptr, i64) -> i64
        %s3 = arith.constant 3 : i64
        %y = func.call @t_expect_eq(%a2, %dz, %c0, %s3) : (i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %a2 : i64
      }
      %u = llvm.call @dma_unmap(%a, %d, %c64) : (!llvm.ptr, i64, i64) -> i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @t_expect_eq(%a3, %u, %c0, %s4) : (i64, i64, i64, i64) -> i64
      %in2 = llvm.call @dma_stat(%a, %c15) : (!llvm.ptr, i64) -> i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @t_expect_eq(%a4, %in2, %in0, %s5) : (i64, i64, i64, i64) -> i64
      // The rng writes 16 random bytes through a slot.
      %w = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %dw = llvm.call @dma_map(%a, %w, %c16, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %got = func.call @rng_dma(%dw) : (i64) -> i64
      %s6 = arith.constant 6 : i64
      %a6 = func.call @t_expect_eq(%a5, %got, %c16, %s6) : (i64, i64, i64, i64) -> i64
      %nz0 = func.call @nonzero(%w, %c16) : (!llvm.ptr, i64) -> i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @t_expect_eq(%a6, %nz0, %c0, %s7) : (i64, i64, i64, i64) -> i64
      %uw = llvm.call @dma_unmap(%a, %dw, %c16) : (!llvm.ptr, i64, i64) -> i64
      %nz1 = func.call @nonzero(%w, %c16) : (!llvm.ptr, i64) -> i64
      %arrived = arith.cmpi ne, %nz1, %c0 : i64
      %s8 = arith.constant 8 : i64
      %a8 = func.call @expect_true(%a7, %s8, %arrived) : (i64, i64, i1) -> i64
      // A buffer in the middle of a 64 KiB allocation (a stack frame, a
      // field) is bounced, never cached: the rest of the block stays out
      // of the device's reach.
      %c64k = arith.constant 65536 : i64
      %blk = llvm.call @alloc(%c64k) : (i64) -> !llvm.ptr
      %bki = llvm.ptrtoint %blk : !llvm.ptr to i64
      %off = arith.constant 2292 : i64
      %mid = llvm.getelementptr %blk[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %midi = arith.addi %bki, %off : i64
      %dm = llvm.call @dma_map(%a, %mid, %c16, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %bounced = arith.cmpi ne, %dm, %midi : i64
      %s9 = arith.constant 9 : i64
      %a9 = func.call @expect_true(%a8, %s9, %bounced) : (i64, i64, i1) -> i64
      %um = llvm.call @dma_unmap(%a, %dm, %c16) : (!llvm.ptr, i64, i64) -> i64
      // Designated a DMA pool, the same buffer maps in place.
      %mk = llvm.call @dma_pool_mark(%blk) : (!llvm.ptr) -> i64
      %s10 = arith.constant 10 : i64
      %a10 = func.call @t_expect_eq(%a9, %mk, %c0, %s10) : (i64, i64, i64, i64) -> i64
      %dm2 = llvm.call @dma_map(%a, %mid, %c16, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %s11 = arith.constant 11 : i64
      %a11 = func.call @t_expect_eq(%a10, %dm2, %midi, %s11) : (i64, i64, i64, i64) -> i64
      %um2 = llvm.call @dma_unmap(%a, %dm2, %c16) : (!llvm.ptr, i64, i64) -> i64
      %einval = arith.constant -22 : i64
      %mk2 = llvm.call @dma_pool_mark(%mid) : (!llvm.ptr) -> i64
      %s12 = arith.constant 12 : i64
      %a12 = func.call @t_expect_eq(%a11, %mk2, %einval, %s12) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%blk) : (!llvm.ptr) -> ()
      llvm.call @free(%s) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      scf.yield %a12 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // A DMA_FROM_DEVICE bounce the device does not write leaves the buffer as
  // it was: 32 rounds of a 64-byte slab buffer A (0x5A) mapped and unmapped
  // device-readable, then a slab buffer B (0x33) mapped and unmapped
  // device-writable, so B gets the slot A just gave back (the CPU's
  // magazine is LIFO).  Copying B's slot back whole without filling it at
  // map wrote A's bytes into B (Linux CVE-2022-0854).  Direct devices map
  // in place and pass trivially.
  func.func @test_dma_bounce_keep() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %pa = arith.constant 90 : i8
    %pb = arith.constant 51 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @rng_pci() : () -> !llvm.ptr
    %ha = llvm.icmp "ne" %a, %null : !llvm.ptr
    %r = scf.if %ha -> (i64) {
      %ba = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
      %bb = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
      %ma = llvm.call @memset(%ba, %pa, %c64) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %bad:2 = scf.for %i = %c0 to %c32 step %c1 iter_args(%errs = %c0, %changed = %c0) -> (i64, i64) : i64 {
        %mb = llvm.call @memset(%bb, %pb, %c64) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %da = llvm.call @dma_map(%a, %ba, %c64, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %ua = llvm.call @dma_unmap(%a, %da, %c64) : (!llvm.ptr, i64, i64) -> i64
        %db = llvm.call @dma_map(%a, %bb, %c64, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %ub = llvm.call @dma_unmap(%a, %db, %c64) : (!llvm.ptr, i64, i64) -> i64
        %f0 = arith.cmpi slt, %da, %c0 : i64
        %f1 = arith.cmpi slt, %db, %c0 : i64
        %f2 = arith.cmpi ne, %ua, %c0 : i64
        %f3 = arith.cmpi ne, %ub, %c0 : i64
        %f01 = arith.ori %f0, %f1 : i1
        %f23 = arith.ori %f2, %f3 : i1
        %f = arith.ori %f01, %f23 : i1
        %fi = arith.extui %f : i1 to i64
        %e1 = arith.addi %errs, %fi : i64
        %n = scf.for %j = %c0 to %c64 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %q = llvm.getelementptr %bb[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %q : !llvm.ptr -> i8
          %d = arith.cmpi ne, %v, %pb : i8
          %di = arith.extui %d : i1 to i64
          %a1 = arith.addi %acc, %di : i64
          scf.yield %a1 : i64
        }
        %c1n = arith.addi %changed, %n : i64
        scf.yield %e1, %c1n : i64, i64
      }
      %s1 = arith.constant 1 : i64
      %a1 = func.call @t_expect_eq(%c0, %bad#0, %c0, %s1) : (i64, i64, i64, i64) -> i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @t_expect_eq(%a1, %bad#1, %c0, %s2) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%ba) : (!llvm.ptr) -> ()
      llvm.call @free(%bb) : (!llvm.ptr) -> ()
      scf.yield %a2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // A scatter list of a device-readable slab buffer (bounced), 5000 bytes
  // (two pages) of an 8 KiB heap allocation (cached: its own address) and
  // a device-writable slab buffer (bounced); the cached block stays mapped
  // after dma_unmap_sg until it is freed.
  func.func @test_dma_sg() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c100 = arith.constant 100 : i64
    %c8192 = arith.constant 8192 : i64
    %c5000 = arith.constant 5000 : i64
    %efault = arith.constant -14 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @rng_pci() : () -> !llvm.ptr
    %ha = llvm.icmp "ne" %a, %null : !llvm.ptr
    %r = scf.if %ha -> (i64) {
      %sa = llvm.call @dma_set_strict(%a, %true) : (!llvm.ptr, i1) -> i64
      %ident = llvm.call @dma_stat(%a, %c14) : (!llvm.ptr, i64) -> i64
      %b0 = llvm.call @alloc(%c100) : (i64) -> !llvm.ptr
      %page = llvm.call @alloc_zeroed(%c8192) : (i64) -> !llvm.ptr
      %b1 = llvm.getelementptr %page[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b2 = llvm.call @alloc(%c10) : (i64) -> !llvm.ptr
      %sgb = layout.size @sg
      %sgn = arith.muli %sgb, %c3 : i64
      %sg = llvm.alloca %sgn x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %out = llvm.alloca %sgn x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %c1v = arith.constant 1 : i64
      %c2v = arith.constant 2 : i64
      func.call @sg_set(%sg, %c0, %b0, %c100) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sg_set(%sg, %c1v, %b1, %c5000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sg_set(%sg, %c2v, %b2, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %m = llvm.call @dma_map_sg(%a, %sg, %c3, %c1, %out) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %s1 = arith.constant 1 : i64
      %a1 = func.call @t_expect_eq(%c0, %m, %c0, %s1) : (i64, i64, i64, i64) -> i64
      %o1 = llvm.getelementptr %out[%sgb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %two = arith.muli %sgb, %c2v : i64
      %o2 = llvm.getelementptr %out[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d0 = layout.load %out, @sg::@addr : !llvm.ptr -> i64
      %d1 = layout.load %o1, @sg::@addr : !llvm.ptr -> i64
      %d2 = layout.load %o2, @sg::@addr : !llvm.ptr -> i64
      %dl1 = layout.load %o1, @sg::@len : !llvm.ptr -> i64
      %bi0 = llvm.ptrtoint %b0 : !llvm.ptr to i64
      %bi1 = llvm.ptrtoint %b1 : !llvm.ptr to i64
      %bi2 = llvm.ptrtoint %b2 : !llvm.ptr to i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @t_expect_eq(%a1, %d1, %bi1, %s2) : (i64, i64, i64, i64) -> i64
      %s3 = arith.constant 3 : i64
      %a3 = func.call @t_expect_eq(%a2, %dl1, %c5000, %s3) : (i64, i64, i64, i64) -> i64
      // Bounced: slots of the identity window, not the buffers.
      %n0 = arith.cmpi ne, %d0, %bi0 : i64
      %w0 = arith.cmpi ult, %d0, %ident : i64
      %n2 = arith.cmpi ne, %d2, %bi2 : i64
      %w2 = arith.cmpi ult, %d2, %ident : i64
      %k0 = arith.andi %n0, %w0 : i1
      %k1 = arith.andi %n2, %w2 : i1
      %k = arith.andi %k0, %k1 : i1
      %s4 = arith.constant 4 : i64
      %a4 = func.call @expect_true(%a3, %s4, %k) : (i64, i64, i1) -> i64
      %v = func.call @vtd() : () -> i1
      %rid = func.call @rid_of(%a) : (!llvm.ptr) -> i64
      %a5 = scf.if %v -> (i64) {
        %c4999 = arith.constant 4999 : i64
        %d1e = arith.addi %d1, %c4999 : i64
        %t1 = llvm.call @vtd_translate(%rid, %d1e) : (i64, i64) -> i64
        %b1e = arith.addi %bi1, %c4999 : i64
        %s5 = arith.constant 5 : i64
        %y1 = func.call @t_expect_eq(%a4, %t1, %b1e, %s5) : (i64, i64, i64, i64) -> i64
        %t0 = llvm.call @vtd_translate(%rid, %d0) : (i64, i64) -> i64
        %s6 = arith.constant 6 : i64
        %y2 = func.call @t_expect_eq(%y1, %t0, %d0, %s6) : (i64, i64, i64, i64) -> i64
        scf.yield %y2 : i64
      } else {
        scf.yield %a4 : i64
      }
      %u = llvm.call @dma_unmap_sg(%a, %out, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @t_expect_eq(%a5, %u, %c0, %s7) : (i64, i64, i64, i64) -> i64
      %used = llvm.call @dma_iova_used(%a, %d1) : (!llvm.ptr, i64) -> i1
      %s8 = arith.constant 8 : i64
      %a8 = func.call @expect_true(%a7, %s8, %used) : (i64, i64, i1) -> i64
      llvm.call @free(%page) : (!llvm.ptr) -> ()
      %a9 = scf.if %v -> (i64) {
        %t = llvm.call @vtd_translate(%rid, %d1) : (i64, i64) -> i64
        %s9 = arith.constant 9 : i64
        %y = func.call @t_expect_eq(%a8, %t, %efault, %s9) : (i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        %used2 = llvm.call @dma_iova_used(%a, %d1) : (!llvm.ptr, i64) -> i1
        %gone = arith.xori %used2, %true : i1
        %s9 = arith.constant 9 : i64
        %y = func.call @expect_true(%a8, %s9, %gone) : (i64, i64, i1) -> i64
        scf.yield %y : i64
      }
      %sa2 = llvm.call @dma_set_strict(%a, %false) : (!llvm.ptr, i1) -> i64
      llvm.call @free(%b0) : (!llvm.ptr) -> ()
      llvm.call @free(%b2) : (!llvm.ptr) -> ()
      scf.yield %a9 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // n rounds of: allocate a page, map, unmap, free, on device d.
  func.func private @cycle(%d: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4096 = arith.constant 4096 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %b = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %ia = llvm.call @dma_map(%d, %b, %c4096, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %u = llvm.call @dma_unmap(%d, %ia, %c4096) : (!llvm.ptr, i64, i64) -> i64
      llvm.call @free(%b) : (!llvm.ptr) -> ()
    }
    return
  }

  // VT-d lazy invalidation: a freed cached block is unmapped at once but
  // stays allocated (owned by the flush queue) until the IOTLB flush that
  // follows; dma_sync completes it.  300 such frees cost a few
  // domain-wide flushes (one per full 128-entry queue, plus the timer);
  // strict mode flushes on every free.
  func.func @test_dma_lazy_free() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c50 = arith.constant 50 : i64
    %c64 = arith.constant 64 : i64
    %c300 = arith.constant 300 : i64
    %c64k = arith.constant 65536 : i64
    %efault = arith.constant -14 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @rng_pci() : () -> !llvm.ptr
    %ha = llvm.icmp "ne" %a, %null : !llvm.ptr
    %kind = scf.if %ha -> (i64) {
      %k = llvm.call @dma_stat(%a, %c3) : (!llvm.ptr, i64) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %c0 : i64
    }
    %isvtd = arith.cmpi eq, %kind, %c1 : i64
    %r = scf.if %isvtd -> (i64) {
      %rid = func.call @rid_of(%a) : (!llvm.ptr) -> i64
      %sl = llvm.call @dma_set_strict(%a, %false) : (!llvm.ptr, i1) -> i64
      %sy = llvm.call @dma_sync(%a) : (!llvm.ptr) -> i64
      %x = llvm.call @alloc(%c64k) : (i64) -> !llvm.ptr
      %xi = llvm.ptrtoint %x : !llvm.ptr to i64
      %pfn = arith.shrui %xi, %c12 : i64
      %ia = llvm.call @dma_map(%a, %x, %c64k, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %u = llvm.call @dma_unmap(%a, %ia, %c64k) : (!llvm.ptr, i64, i64) -> i64
      %def0 = llvm.call @dma_stat(%a, %c13) : (!llvm.ptr, i64) -> i64
      llvm.call @free(%x) : (!llvm.ptr) -> ()
      // Unmapped, but still an allocated (LARGE) block.
      %t = llvm.call @vtd_translate(%rid, %ia) : (i64, i64) -> i64
      %s1 = arith.constant 1 : i64
      %a1 = func.call @t_expect_eq(%c0, %t, %efault, %s1) : (i64, i64, i64, i64) -> i64
      %desc = llvm.call @phys_desc_get(%pfn) : (i64) -> i64
      %lg = arith.andi %desc, %c64 : i64
      %held = arith.cmpi ne, %lg, %c0 : i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @expect_true(%a1, %s2, %held) : (i64, i64, i1) -> i64
      %sy1 = llvm.call @dma_sync(%a) : (!llvm.ptr) -> i64
      %s3 = arith.constant 3 : i64
      %a3 = func.call @t_expect_eq(%a2, %sy1, %c0, %s3) : (i64, i64, i64, i64) -> i64
      %def1 = llvm.call @dma_stat(%a, %c13) : (!llvm.ptr, i64) -> i64
      %freed = arith.cmpi ugt, %def1, %def0 : i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @expect_true(%a3, %s4, %freed) : (i64, i64, i1) -> i64
      // Batching.
      %fl0 = llvm.call @dma_stat(%a, %c2) : (!llvm.ptr, i64) -> i64
      func.call @cycle(%a, %c300) : (!llvm.ptr, i64) -> ()
      %fl1 = llvm.call @dma_stat(%a, %c2) : (!llvm.ptr, i64) -> i64
      %d1 = arith.subi %fl1, %fl0 : i64
      %lo = arith.cmpi uge, %d1, %c1 : i64
      %hi = arith.cmpi ule, %d1, %c4 : i64
      %ok1 = arith.andi %lo, %hi : i1
      %s5 = arith.constant 5 : i64
      %a5 = func.call @expect_true(%a4, %s5, %ok1) : (i64, i64, i1) -> i64
      %sy2 = llvm.call @dma_sync(%a) : (!llvm.ptr) -> i64
      %s6 = arith.constant 6 : i64
      %a6 = func.call @t_expect_eq(%a5, %sy2, %c0, %s6) : (i64, i64, i64, i64) -> i64
      %ss = llvm.call @dma_set_strict(%a, %true) : (!llvm.ptr, i1) -> i64
      %fl2 = llvm.call @dma_stat(%a, %c2) : (!llvm.ptr, i64) -> i64
      func.call @cycle(%a, %c50) : (!llvm.ptr, i64) -> ()
      %fl3 = llvm.call @dma_stat(%a, %c2) : (!llvm.ptr, i64) -> i64
      %d2 = arith.subi %fl3, %fl2 : i64
      %each = arith.cmpi uge, %d2, %c50 : i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @expect_true(%a6, %s7, %each) : (i64, i64, i1) -> i64
      %sl2 = llvm.call @dma_set_strict(%a, %false) : (!llvm.ptr, i1) -> i64
      scf.yield %a7 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // dma_detach of a domain's only device: a domain built for the AHCI
  // function (a PCI record of our own; no driver binds the function) with
  // a cached block, a bounce slot and a transient mapping; detaching
  // releases the IOMMU page tables (VT-d) and the IOVA arena, and the
  // function translates nothing any more.
  func.func @test_dma_detach() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c14 = arith.constant 14 : i64
    %c32 = arith.constant 32 : i64
    %c4096 = arith.constant 4096 : i64
    %c64k = arith.constant 65536 : i64
    %bdf = arith.constant 64000 : i64
    %enodev = arith.constant -19 : i64
    %rid = arith.constant 250 : i64
    %pci = func.call @fake_pci(%bdf) : (i64) -> !llvm.ptr
    %v = func.call @vtd() : () -> i1
    %tab0 = scf.if %v -> (i64) {
      %x = llvm.call @vtd_domain_tables() : () -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %c18 = arith.constant 18 : i64
    %ar0 = llvm.call @dma_stat(%pci, %c18) : (!llvm.ptr, i64) -> i64
    %at = llvm.call @dma_attach(%pci) : (!llvm.ptr) -> i64
    %tr = arith.cmpi eq, %at, %c1 : i64
    %r = scf.if %tr -> (i64) {
      %ar1 = llvm.call @dma_stat(%pci, %c18) : (!llvm.ptr, i64) -> i64
      %ar0p = arith.addi %ar0, %c1 : i64
      %s1 = arith.constant 1 : i64
      %a1 = func.call @t_expect_eq(%c0, %ar1, %ar0p, %s1) : (i64, i64, i64, i64) -> i64
      %x = llvm.call @alloc(%c64k) : (i64) -> !llvm.ptr
      %xi = llvm.ptrtoint %x : !llvm.ptr to i64
      %ix = llvm.call @dma_map(%pci, %x, %c64k, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @t_expect_eq(%a1, %ix, %xi, %s2) : (i64, i64, i64, i64) -> i64
      %sm = llvm.call @alloc(%c32) : (i64) -> !llvm.ptr
      %is = llvm.call @dma_map(%pci, %sm, %c32, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ident = llvm.call @dma_stat(%pci, %c14) : (!llvm.ptr, i64) -> i64
      %sok = arith.cmpi ult, %is, %ident : i64
      %s3 = arith.constant 3 : i64
      %a3 = func.call @expect_true(%a2, %s3, %sok) : (i64, i64, i1) -> i64
      %g = llvm.mlir.addressof @g_buf : !llvm.ptr
      %it = llvm.call @dma_map(%pci, %g, %c4096, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %tok = arith.cmpi uge, %it, %ident : i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @expect_true(%a3, %s4, %tok) : (i64, i64, i1) -> i64
      %a5 = scf.if %v -> (i64) {
        %tab1 = llvm.call @vtd_domain_tables() : () -> i64
        %grew = arith.cmpi ugt, %tab1, %tab0 : i64
        %s5 = arith.constant 5 : i64
        %y0 = func.call @expect_true(%a4, %s5, %grew) : (i64, i64, i1) -> i64
        %t = llvm.call @vtd_translate(%rid, %ix) : (i64, i64) -> i64
        %s6 = arith.constant 6 : i64
        %y1 = func.call @t_expect_eq(%y0, %t, %xi, %s6) : (i64, i64, i64, i64) -> i64
        scf.yield %y1 : i64
      } else {
        scf.yield %a4 : i64
      }
      %u1 = llvm.call @dma_unmap(%pci, %ix, %c64k) : (!llvm.ptr, i64, i64) -> i64
      %u2 = llvm.call @dma_unmap(%pci, %is, %c32) : (!llvm.ptr, i64, i64) -> i64
      %u3 = llvm.call @dma_unmap(%pci, %it, %c4096) : (!llvm.ptr, i64, i64) -> i64
      %u12 = arith.ori %u1, %u2 : i64
      %uu = arith.ori %u12, %u3 : i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @t_expect_eq(%a5, %uu, %c0, %s7) : (i64, i64, i64, i64) -> i64
      %de = llvm.call @dma_detach(%pci) : (!llvm.ptr) -> i64
      %s8 = arith.constant 8 : i64
      %a8 = func.call @t_expect_eq(%a7, %de, %c0, %s8) : (i64, i64, i64, i64) -> i64
      %k = llvm.call @dma_stat(%pci, %c3) : (!llvm.ptr, i64) -> i64
      %s9 = arith.constant 9 : i64
      %a9 = func.call @t_expect_eq(%a8, %k, %enodev, %s9) : (i64, i64, i64, i64) -> i64
      %ar2 = llvm.call @dma_stat(%pci, %c18) : (!llvm.ptr, i64) -> i64
      %s10 = arith.constant 10 : i64
      %a10 = func.call @t_expect_eq(%a9, %ar2, %ar0, %s10) : (i64, i64, i64, i64) -> i64
      %a12 = scf.if %v -> (i64) {
        %tab2 = llvm.call @vtd_domain_tables() : () -> i64
        %s11 = arith.constant 11 : i64
        %y0 = func.call @t_expect_eq(%a10, %tab2, %tab0, %s11) : (i64, i64, i64, i64) -> i64
        %t = llvm.call @vtd_translate(%rid, %ix) : (i64, i64) -> i64
        %neg = arith.cmpi slt, %t, %c0 : i64
        %s12 = arith.constant 12 : i64
        %y1 = func.call @expect_true(%y0, %s12, %neg) : (i64, i64, i1) -> i64
        scf.yield %y1 : i64
      } else {
        scf.yield %a10 : i64
      }
      %de2 = llvm.call @dma_detach(%pci) : (!llvm.ptr) -> i64
      %s13 = arith.constant 13 : i64
      %a13 = func.call @t_expect_eq(%a12, %de2, %enodev, %s13) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%x) : (!llvm.ptr) -> ()
      llvm.call @free(%sm) : (!llvm.ptr) -> ()
      scf.yield %a13 : i64
    } else {
      // No IOMMU manages the function (direct): nothing to detach.
      %s20 = arith.constant 20 : i64
      %y = func.call @t_expect_eq(%c0, %at, %c0, %s20) : (i64, i64, i64, i64) -> i64
      scf.yield %y : i64
    }
    llvm.call @free(%pci) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // n map/unmap rounds of len bytes at buf on device d; elapsed ns.
  func.func private @churn(%d: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %ia = llvm.call @dma_map(%d, %buf, %len, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %u = llvm.call @dma_unmap(%d, %ia, %len) : (!llvm.ptr, i64, i64) -> i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %e = arith.subi %t1, %t0 : i64
    return %e : i64
  }

  // Sequential 64 KiB reads of the whole r0test disk, 8 times; MiB/s.
  func.func private @blk_seq(%bd: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %c64k = arith.constant 65536 : i64
    %c512 = arith.constant 512 : i64
    %c255 = arith.constant 255 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    // 2 passes over the 16 MiB disk.
    scf.for %j = %c0 to %c512 step %c1 : i64 {
      %i = arith.andi %j, %c255 : i64
      %lba = arith.muli %i, %c128 : i64
      %r = llvm.call @blk_dev_rw(%bd, %c0, %lba, %buf, %c64k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %ns = arith.subi %t1, %t0 : i64
    %ns1 = arith.maxui %ns, %c1 : i64
    // 32 MiB / seconds = 32e9 / ns.
    %k = arith.constant 32000000000 : i64
    %mibs = arith.divui %k, %ns1 : i64
    return %mibs : i64
  }

  // Map+unmap cost on the rng (a cached heap page, a bounced 64-byte slab
  // buffer, a transient mapping of non-heap memory) and r0test throughput
  // (64 KiB sequential reads, sequential and scattered 4 KiB reads) with
  // the r0test domain's cache
  // hit/miss counts, printed for comparison between configurations;
  // untranslated devices measure the direct path.
  func.func @test_dma_perf() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c64 = arith.constant 64 : i64
    %c4096 = arith.constant 4096 : i64
    %c64k = arith.constant 65536 : i64
    %n = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
    %rd = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %hasrng = llvm.icmp "ne" %rd, %null : !llvm.ptr
    scf.if %hasrng {
      %a = llvm.call @virtio_pci(%rd) : (!llvm.ptr) -> !llvm.ptr
      %tr = llvm.call @dma_translated(%a) : (!llvm.ptr) -> i1
      %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %ec = func.call @churn(%a, %buf, %c4096, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %small = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
      %eb = func.call @churn(%a, %small, %c64, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %g = llvm.mlir.addressof @g_buf : !llvm.ptr
      %et = func.call @churn(%a, %g, %c4096, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%small) : (!llvm.ptr) -> ()
      %m = llvm.mlir.addressof @m_perf : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %tri = arith.extui %tr : i1 to i64
      llvm.call @putu64(%tri) : (i64) -> ()
      %mc = llvm.mlir.addressof @m_cached : !llvm.ptr
      llvm.call @puts(%mc) : (!llvm.ptr) -> ()
      %nc = arith.divui %ec, %n : i64
      llvm.call @putu64(%nc) : (i64) -> ()
      %mb = llvm.mlir.addressof @m_bounce : !llvm.ptr
      llvm.call @puts(%mb) : (!llvm.ptr) -> ()
      %nb = arith.divui %eb, %n : i64
      llvm.call @putu64(%nb) : (i64) -> ()
      %mt = llvm.mlir.addressof @m_trans : !llvm.ptr
      llvm.call @puts(%mt) : (!llvm.ptr) -> ()
      %nt = arith.divui %et, %n : i64
      llvm.call @putu64(%nt) : (i64) -> ()
      func.call @nl() : () -> ()
    }
    %tag = llvm.mlir.addressof @m_r0test : !llvm.ptr
    %bd = llvm.call @blk_find(%tag) : (!llvm.ptr) -> !llvm.ptr
    %hasb = llvm.icmp "ne" %bd, %null : !llvm.ptr
    scf.if %hasb {
      %vd = llvm.load %bd : !llvm.ptr -> !llvm.ptr
      %bp = llvm.call @virtio_pci(%vd) : (!llvm.ptr) -> !llvm.ptr
      %tr = llvm.call @dma_translated(%bp) : (!llvm.ptr) -> i1
      %buf = llvm.call @alloc_zeroed(%c64k) : (i64) -> !llvm.ptr
      %warm = func.call @blk_seq(%bd, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
      %seq = func.call @blk_seq(%bd, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
      // 4096 reads of 4 KiB (8 sectors each: one pass over the disk).
      %nr = arith.constant 4096 : i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %mask = arith.constant 32767 : i64
      scf.for %i = %c0 to %nr step %c1 : i64 {
        %l0 = arith.muli %i, %c8 : i64
        %lba = arith.andi %l0, %mask : i64
        %r = llvm.call @blk_dev_rw(%bd, %c0, %lba, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %e = arith.subi %t1, %t0 : i64
      %e1 = arith.maxui %e, %c1 : i64
      %gi = arith.constant 4096000000000 : i64
      %iops = arith.divui %gi, %e1 : i64
      // 4096 reads of 4 KiB at scattered 4 KiB-aligned sectors (a
      // multiplicative hash of i), so readahead cannot serve them.
      %r0 = llvm.call @monotonic_ns() : () -> i64
      %gold = arith.constant 2654435761 : i64
      %c3r = arith.constant 3 : i64
      %m4k = arith.constant 4095 : i64
      scf.for %i = %c0 to %nr step %c1 : i64 {
        %h = arith.muli %i, %gold : i64
        %h2 = arith.shrui %h, %c8 : i64
        %blk = arith.andi %h2, %m4k : i64
        %lba = arith.shli %blk, %c3r : i64
        %r = llvm.call @blk_dev_rw(%bd, %c0, %lba, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      }
      %r1 = llvm.call @monotonic_ns() : () -> i64
      %re = arith.subi %r1, %r0 : i64
      %re1 = arith.maxui %re, %c1 : i64
      %riops = arith.divui %gi, %re1 : i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %m = llvm.mlir.addressof @m_blk : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %tri = arith.extui %tr : i1 to i64
      llvm.call @putu64(%tri) : (i64) -> ()
      %mq = llvm.mlir.addressof @m_seq : !llvm.ptr
      llvm.call @puts(%mq) : (!llvm.ptr) -> ()
      llvm.call @putu64(%seq) : (i64) -> ()
      %mi = llvm.mlir.addressof @m_iops : !llvm.ptr
      llvm.call @puts(%mi) : (!llvm.ptr) -> ()
      llvm.call @putu64(%iops) : (i64) -> ()
      %mr = llvm.mlir.addressof @m_riops : !llvm.ptr
      llvm.call @puts(%mr) : (!llvm.ptr) -> ()
      llvm.call @putu64(%riops) : (i64) -> ()
      scf.if %tr {
        %h = llvm.call @dma_stat(%bp, %c8) : (!llvm.ptr, i64) -> i64
        %ms = llvm.call @dma_stat(%bp, %c9) : (!llvm.ptr, i64) -> i64
        %mh = llvm.mlir.addressof @m_hits : !llvm.ptr
        llvm.call @puts(%mh) : (!llvm.ptr) -> ()
        llvm.call @putu64(%h) : (i64) -> ()
        %mm = llvm.mlir.addressof @m_miss : !llvm.ptr
        llvm.call @puts(%mm) : (!llvm.ptr) -> ()
        llvm.call @putu64(%ms) : (i64) -> ()
      }
      func.call @nl() : () -> ()
    }
    return %c0 : i64
  }

  //===-- concurrent attach / detach (group table) --------------------------===//

  // A PCI record for bdf (heap; no driver binds it).
  func.func private @fake_pci(%bdf: i64) -> !llvm.ptr {
    %sz = layout.size @pci
    %p = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %b32 = arith.trunci %bdf : i64 to i32
    layout.store %b32, %p, @pci::@bdf : i32, !llvm.ptr
    return %p : !llvm.ptr
  }

  // Counts this caller at c, then waits (yielding) until n have arrived.
  func.func private @arrive_wait(%c: !llvm.ptr, %n: i64) {
    %c1 = arith.constant 1 : i64
    %o = llvm.atomicrmw add %c, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
    scf.while : () -> () {
      %v = llvm.load %c atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %less = arith.cmpi ult, %v, %n : i64
      scf.condition(%less)
    } do {
      llvm.call @sched_yield() : () -> ()
      scf.yield
    }
    return
  }

  // One device of a race: a = {pci, parties, &arrived, &checked, attach
  // result, IOMMU domain id, group key, detach result, map+unmap ok,
  // &started, attach start ns, attach end ns, detach start ns, detach end
  // ns}.  Meet the others, attach (timed), map and unmap a page, meet,
  // read the domain, meet again, detach (timed): the meetings line the
  // parties' attaches up and their detaches up, and are not timed.
  func.func private @att_worker(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c4096 = arith.constant 4096 : i64
    %pi = llvm.load %a : !llvm.ptr -> i64
    %pci = llvm.inttoptr %pi : i64 to !llvm.ptr
    %np = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %arp = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ar = llvm.load %arp : !llvm.ptr -> i64
    %arr = llvm.inttoptr %ar : i64 to !llvm.ptr
    %chp = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %ch = llvm.load %chp : !llvm.ptr -> i64
    %chk = llvm.inttoptr %ch : i64 to !llvm.ptr
    %atp = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %idp = llvm.getelementptr %a[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %kp = llvm.getelementptr %a[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %dp = llvm.getelementptr %a[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %mp = llvm.getelementptr %a[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %gop = llvm.getelementptr %a[9] : (!llvm.ptr) -> !llvm.ptr, i64
    %goi = llvm.load %gop : !llvm.ptr -> i64
    %gptr = llvm.inttoptr %goi : i64 to !llvm.ptr
    %tap0 = llvm.getelementptr %a[10] : (!llvm.ptr) -> !llvm.ptr, i64
    %tap1 = llvm.getelementptr %a[11] : (!llvm.ptr) -> !llvm.ptr, i64
    %tdp0 = llvm.getelementptr %a[12] : (!llvm.ptr) -> !llvm.ptr, i64
    %tdp1 = llvm.getelementptr %a[13] : (!llvm.ptr) -> !llvm.ptr, i64
    func.call @arrive_wait(%gptr, %n) : (!llvm.ptr, i64) -> ()
    %ta0 = llvm.call @monotonic_ns() : () -> i64
    %at = llvm.call @dma_attach(%pci) : (!llvm.ptr) -> i64
    %ta1 = llvm.call @monotonic_ns() : () -> i64
    llvm.store %ta0, %tap0 : i64, !llvm.ptr
    llvm.store %ta1, %tap1 : i64, !llvm.ptr
    llvm.store %at, %atp : i64, !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %iova = llvm.call @dma_map(%pci, %buf, %c4096, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %u = llvm.call @dma_unmap(%pci, %iova, %c4096) : (!llvm.ptr, i64, i64) -> i64
    %mok = arith.cmpi sge, %iova, %c0 : i64
    %uok = arith.cmpi eq, %u, %c0 : i64
    %ok = arith.andi %mok, %uok : i1
    %oki = arith.extui %ok : i1 to i64
    llvm.store %oki, %mp : i64, !llvm.ptr
    func.call @arrive_wait(%arr, %n) : (!llvm.ptr, i64) -> ()
    %id = llvm.call @dma_stat(%pci, %c4) : (!llvm.ptr, i64) -> i64
    %key = llvm.call @dma_stat(%pci, %c6) : (!llvm.ptr, i64) -> i64
    llvm.store %id, %idp : i64, !llvm.ptr
    llvm.store %key, %kp : i64, !llvm.ptr
    func.call @arrive_wait(%chk, %n) : (!llvm.ptr, i64) -> ()
    %td0 = llvm.call @monotonic_ns() : () -> i64
    %de = llvm.call @dma_detach(%pci) : (!llvm.ptr) -> i64
    %td1 = llvm.call @monotonic_ns() : () -> i64
    llvm.store %td0, %tdp0 : i64, !llvm.ptr
    llvm.store %td1, %tdp1 : i64, !llvm.ptr
    llvm.store %de, %dp : i64, !llvm.ptr
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // n (<= 8) workers on the records pcis[0..n) at once, worker i a task on
  // CPU i mod CPUs; their 14-word records at a.  Each worker meets
  // `parties` workers (itself included) three times: n to line the
  // workers up, 1 for no meeting.
  func.func private @att_round(%pcis: !llvm.ptr, %n: i64, %parties: i64, %a: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c24 = arith.constant 24 : i64
    // The three meeting counters, a line apart.
    %cnt = llvm.alloca %c24 x i64 : (i64) -> !llvm.ptr
    %chk = llvm.getelementptr %cnt[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %go = llvm.getelementptr %cnt[16] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %cnt atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %c0, %chk atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %c0, %go atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %cnti = llvm.ptrtoint %cnt : !llvm.ptr to i64
    %chki = llvm.ptrtoint %chk : !llvm.ptr to i64
    %goi = llvm.ptrtoint %go : !llvm.ptr to i64
    %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %gc : !llvm.ptr -> i64
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %b = arith.muli %i, %c14 : i64
      %w = llvm.getelementptr %a[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pp = llvm.getelementptr %pcis[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %pi = llvm.ptrtoint %p : !llvm.ptr to i64
      llvm.store %pi, %w : i64, !llvm.ptr
      %w1 = llvm.getelementptr %w[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %w2 = llvm.getelementptr %w[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %w3 = llvm.getelementptr %w[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %w9 = llvm.getelementptr %w[9] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %parties, %w1 : i64, !llvm.ptr
      llvm.store %cnti, %w2 : i64, !llvm.ptr
      llvm.store %chki, %w3 : i64, !llvm.ptr
      llvm.store %goi, %w9 : i64, !llvm.ptr
      %cpu = arith.remui %i, %ncpu : i64
      %t = work.spawn @att_worker(%w) io on %cpu
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    return
  }

  // Word k of worker i's record.
  func.func private @att_get(%a: !llvm.ptr, %i: i64, %k: i64) -> i64 {
    %c14 = arith.constant 14 : i64
    %b = arith.muli %i, %c14 : i64
    %o = arith.addi %b, %k : i64
    %p = llvm.getelementptr %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // The span of a phase of workers 0..n: the latest end (word ke) less
  // the earliest start (word ks).
  func.func private @att_span(%a: !llvm.ptr, %n: i64, %ks: i64, %ke: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant -1 : i64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%lo = %max, %hi = %c0) -> (i64, i64) : i64 {
      %s = func.call @att_get(%a, %i, %ks) : (!llvm.ptr, i64, i64) -> i64
      %e = func.call @att_get(%a, %i, %ke) : (!llvm.ptr, i64, i64) -> i64
      %lo1 = arith.minui %lo, %s : i64
      %hi1 = arith.maxui %hi, %e : i64
      scf.yield %lo1, %hi1 : i64, i64
    }
    %d = arith.subi %r#1, %r#0 : i64
    return %d : i64
  }

  // The median of the n values at p (sorted in place).
  func.func private @att_median(%p: !llvm.ptr, %n: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    llvm.call @sort_u64(%p, %n) : (!llvm.ptr, i64) -> ()
    %h = arith.divui %n, %c2 : i64
    %q = llvm.getelementptr %p[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // Function 0 of 8 bus-0 devices VT-d translates and no driver binds, as
  // fresh PCI records at pcis[0..8): devices that answer config reads,
  // are in a unit's scope (QEMU's DMAR lists each function it translates)
  // and have no PCI record (the guest records only virtio functions), not
  // 00:1f (one group, used above); the iommu case adds 8 pci-testdev
  // functions for this.  Returns how many were found; with fewer than 8
  // the records are freed again.
  func.func private @free_groups(%pcis: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c31 = arith.constant 31 : i64
    %ffff = arith.constant 65535 : i64
    %nrec = llvm.call @pci_dev_count() : () -> i64
    %n = scf.for %dev = %c0 to %c31 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %room = arith.cmpi ult, %k, %c8 : i64
      %k1 = scf.if %room -> (i64) {
        %bdf = llvm.call @pci_bdf(%c0, %dev, %c0) : (i64, i64, i64) -> i64
        %id32 = llvm.call @pci_read32(%bdf, %c0) : (i64, i64) -> i32
        %id = arith.extui %id32 : i32 to i64
        %vid = arith.andi %id, %ffff : i64
        %present = arith.cmpi ne, %vid, %ffff : i64
        %c8s = arith.constant 8 : i64
        %rid = arith.shrui %bdf, %c8s : i64
        %own = llvm.call @vtd_owner(%rid) : (i64) -> i64
        %scoped = arith.cmpi sge, %own, %c0 : i64
        %rec = scf.for %i = %c0 to %nrec step %c1 iter_args(%h = %c0) -> (i64) : i64 {
          %r = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
          %b32 = layout.load %r, @pci::@bdf : !llvm.ptr -> i32
          %b = arith.extui %b32 : i32 to i64
          %same = arith.cmpi eq, %b, %bdf : i64
          %one = arith.extui %same : i1 to i64
          %h1 = arith.ori %h, %one : i64
          scf.yield %h1 : i64
        }
        %free = arith.cmpi eq, %rec, %c0 : i64
        %c1f = arith.constant 31 : i64
        %notlpc = arith.cmpi ne, %dev, %c1f : i64
        %t0 = arith.andi %present, %scoped : i1
        %t1 = arith.andi %free, %notlpc : i1
        %take = arith.andi %t0, %t1 : i1
        %kk = scf.if %take -> (i64) {
          %p = func.call @fake_pci(%bdf) : (i64) -> !llvm.ptr
          %pp = llvm.getelementptr %pcis[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %p, %pp : !llvm.ptr, !llvm.ptr
          %x = arith.addi %k, %c1 : i64
          scf.yield %x : i64
        } else {
          scf.yield %k : i64
        }
        scf.yield %kk : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %k1 : i64
    }
    %short = arith.cmpi ult, %n, %c8 : i64
    scf.if %short {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %pp = llvm.getelementptr %pcis[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%p) : (!llvm.ptr) -> ()
      }
    }
    return %n : i64
  }

  // Concurrent dma_attach / dma_detach: the group table under dma_lock,
  // the IOMMU work outside it, a group's later devices waiting on its
  // creator's state word.  8 rounds of the three functions of the Q35
  // device 00:1f (one IOMMU group: multi-function without ACS) attaching
  // at once: all get the same result; translated, they share one domain
  // (IOMMU domain id and group key), map and unmap a page and detach;
  // afterwards no IOVA arena is left.  Then (VT-d) 8 distinct groups
  // (free_groups: translated bus-0 functions no driver binds) are
  // attached, used and detached one after another and all at once, 5
  // rounds of each; the attach and detach phases alone are timed (the
  // serial sum of the calls against the concurrent span from the first
  // call's start to the last one's end) and the medians are printed.
  func.func @test_dma_attach_parallel() -> i64 attributes {test.cases = "iommu,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c18 = arith.constant 18 : i64
    %c112 = arith.constant 112 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pcis = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    %a = llvm.alloca %c112 x i64 : (i64) -> !llvm.ptr
    // 00:1f.0, 00:1f.2, 00:1f.3 (bdf << 8, as @pci::@bdf holds it).
    %f0 = arith.constant 63488 : i64
    %f2 = arith.constant 64000 : i64
    %f3 = arith.constant 64256 : i64
    %p0 = func.call @fake_pci(%f0) : (i64) -> !llvm.ptr
    %p2 = func.call @fake_pci(%f2) : (i64) -> !llvm.ptr
    %p3 = func.call @fake_pci(%f3) : (i64) -> !llvm.ptr
    %pp1 = llvm.getelementptr %pcis[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %pp2 = llvm.getelementptr %pcis[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %p0, %pcis : !llvm.ptr, !llvm.ptr
    llvm.store %p2, %pp1 : !llvm.ptr, !llvm.ptr
    llvm.store %p3, %pp2 : !llvm.ptr, !llvm.ptr
    %ar0 = llvm.call @dma_stat(%null, %c18) : (!llvm.ptr, i64) -> i64
    %acc = scf.for %round = %c0 to %c8 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      func.call @att_round(%pcis, %c3, %c3, %a) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      %at0 = func.call @att_get(%a, %c0, %c4) : (!llvm.ptr, i64, i64) -> i64
      %id0 = func.call @att_get(%a, %c0, %c5) : (!llvm.ptr, i64, i64) -> i64
      %k0 = func.call @att_get(%a, %c0, %c6) : (!llvm.ptr, i64, i64) -> i64
      %tr = arith.cmpi eq, %at0, %c1 : i64
      %e1 = scf.for %i = %c0 to %c3 step %c1 iter_args(%x = %e) -> (i64) : i64 {
        %at = func.call @att_get(%a, %i, %c4) : (!llvm.ptr, i64, i64) -> i64
        %x1 = func.call @t_expect_eq(%x, %at, %at0, %c1) : (i64, i64, i64, i64) -> i64
        %x5 = scf.if %tr -> (i64) {
          %id = func.call @att_get(%a, %i, %c5) : (!llvm.ptr, i64, i64) -> i64
          %k = func.call @att_get(%a, %i, %c6) : (!llvm.ptr, i64, i64) -> i64
          %de = func.call @att_get(%a, %i, %c7) : (!llvm.ptr, i64, i64) -> i64
          %mo = func.call @att_get(%a, %i, %c8) : (!llvm.ptr, i64, i64) -> i64
          %c2 = arith.constant 2 : i64
          %x2 = func.call @t_expect_eq(%x1, %id, %id0, %c2) : (i64, i64, i64, i64) -> i64
          %x3 = func.call @t_expect_eq(%x2, %k, %k0, %c3) : (i64, i64, i64, i64) -> i64
          %x4 = func.call @t_expect_eq(%x3, %de, %c0, %c4) : (i64, i64, i64, i64) -> i64
          %y = func.call @t_expect_eq(%x4, %mo, %c1, %c5) : (i64, i64, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %x1 : i64
        }
        scf.yield %x5 : i64
      }
      scf.yield %e1 : i64
    }
    %ar1 = llvm.call @dma_stat(%null, %c18) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%acc, %ar1, %ar0, %c6) : (i64, i64, i64, i64) -> i64
    %v = func.call @vtd() : () -> i1
    %nf = scf.if %v -> (i64) {
      %x = func.call @free_groups(%pcis) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %c9 = arith.constant 9 : i64
    %a1v = func.call @t_expect_eq(%a1, %nf, %c8, %c9) : (i64, i64, i64, i64) -> i64
    %a1x = arith.select %v, %a1v, %a1 : i64
    %eight = arith.cmpi eq, %nf, %c8 : i64
    %go = arith.andi %v, %eight : i1
    %a2 = scf.if %go -> (i64) {
      %c10 = arith.constant 10 : i64
      %c11 = arith.constant 11 : i64
      %c12 = arith.constant 12 : i64
      %c13 = arith.constant 13 : i64
      %c14 = arith.constant 14 : i64
      // Per round: serial attach, detach, total; concurrent likewise.
      %sa = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
      %sd = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
      %st = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
      %ca = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
      %cd = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
      %ct = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
      %ec = scf.for %r = %c0 to %c5 step %c1 iter_args(%x0 = %a1) -> (i64) : i64 {
        %ser:3 = scf.for %i = %c0 to %c8 step %c1 iter_args(%x = %x0, %ta = %c0, %td = %c0) -> (i64, i64, i64) : i64 {
          %pp = llvm.getelementptr %pcis[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          func.call @att_round(%pp, %c1, %c1, %a) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
          %at = func.call @att_get(%a, %c0, %c4) : (!llvm.ptr, i64, i64) -> i64
          %de = func.call @att_get(%a, %c0, %c7) : (!llvm.ptr, i64, i64) -> i64
          %x1 = func.call @t_expect_eq(%x, %at, %c1, %c10) : (i64, i64, i64, i64) -> i64
          %x2 = func.call @t_expect_eq(%x1, %de, %c0, %c11) : (i64, i64, i64, i64) -> i64
          %da = func.call @att_span(%a, %c1, %c10, %c11) : (!llvm.ptr, i64, i64, i64) -> i64
          %dd = func.call @att_span(%a, %c1, %c12, %c13) : (!llvm.ptr, i64, i64, i64) -> i64
          %ta1 = arith.addi %ta, %da : i64
          %td1 = arith.addi %td, %dd : i64
          scf.yield %x2, %ta1, %td1 : i64, i64, i64
        }
        func.call @att_round(%pcis, %c8, %c8, %a) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
        %e = scf.for %i = %c0 to %c8 step %c1 iter_args(%x = %ser#0) -> (i64) : i64 {
          %at = func.call @att_get(%a, %i, %c4) : (!llvm.ptr, i64, i64) -> i64
          %de = func.call @att_get(%a, %i, %c7) : (!llvm.ptr, i64, i64) -> i64
          %mo = func.call @att_get(%a, %i, %c8) : (!llvm.ptr, i64, i64) -> i64
          %x1 = func.call @t_expect_eq(%x, %at, %c1, %c12) : (i64, i64, i64, i64) -> i64
          %x2 = func.call @t_expect_eq(%x1, %de, %c0, %c13) : (i64, i64, i64, i64) -> i64
          %x3 = func.call @t_expect_eq(%x2, %mo, %c1, %c14) : (i64, i64, i64, i64) -> i64
          scf.yield %x3 : i64
        }
        %ka = func.call @att_span(%a, %c8, %c10, %c11) : (!llvm.ptr, i64, i64, i64) -> i64
        %kd = func.call @att_span(%a, %c8, %c12, %c13) : (!llvm.ptr, i64, i64, i64) -> i64
        %sat = arith.addi %ser#1, %ser#2 : i64
        %kat = arith.addi %ka, %kd : i64
        %psa = llvm.getelementptr %sa[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %psd = llvm.getelementptr %sd[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pst = llvm.getelementptr %st[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pca = llvm.getelementptr %ca[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pcd = llvm.getelementptr %cd[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pct = llvm.getelementptr %ct[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %ser#1, %psa : i64, !llvm.ptr
        llvm.store %ser#2, %psd : i64, !llvm.ptr
        llvm.store %sat, %pst : i64, !llvm.ptr
        llvm.store %ka, %pca : i64, !llvm.ptr
        llvm.store %kd, %pcd : i64, !llvm.ptr
        llvm.store %kat, %pct : i64, !llvm.ptr
        scf.yield %e : i64
      }
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %pp = llvm.getelementptr %pcis[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%p) : (!llvm.ptr) -> ()
      }
      %ar2 = llvm.call @dma_stat(%null, %c18) : (!llvm.ptr, i64) -> i64
      %c15 = arith.constant 15 : i64
      %ef = func.call @t_expect_eq(%ec, %ar2, %ar0, %c15) : (i64, i64, i64, i64) -> i64
      %msa = func.call @att_median(%sa, %c5) : (!llvm.ptr, i64) -> i64
      %msd = func.call @att_median(%sd, %c5) : (!llvm.ptr, i64) -> i64
      %mst = func.call @att_median(%st, %c5) : (!llvm.ptr, i64) -> i64
      %mca = func.call @att_median(%ca, %c5) : (!llvm.ptr, i64) -> i64
      %mcd = func.call @att_median(%cd, %c5) : (!llvm.ptr, i64) -> i64
      %mct = func.call @att_median(%ct, %c5) : (!llvm.ptr, i64) -> i64
      %m1 = llvm.mlir.addressof @m_att1 : !llvm.ptr
      %m2 = llvm.mlir.addressof @m_att2 : !llvm.ptr
      %m3 = llvm.mlir.addressof @m_att3 : !llvm.ptr
      %m4 = llvm.mlir.addressof @m_att4 : !llvm.ptr
      %m5 = llvm.mlir.addressof @m_att5 : !llvm.ptr
      %m6 = llvm.mlir.addressof @m_att6 : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%c8) : (i64) -> ()
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%mst) : (i64) -> ()
      llvm.call @puts(%m5) : (!llvm.ptr) -> ()
      llvm.call @putu64(%msa) : (i64) -> ()
      llvm.call @puts(%m6) : (!llvm.ptr) -> ()
      llvm.call @putu64(%msd) : (i64) -> ()
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      llvm.call @putu64(%mct) : (i64) -> ()
      llvm.call @puts(%m5) : (!llvm.ptr) -> ()
      llvm.call @putu64(%mca) : (i64) -> ()
      llvm.call @puts(%m6) : (!llvm.ptr) -> ()
      llvm.call @putu64(%mcd) : (i64) -> ()
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
      scf.yield %ef : i64
    } else {
      scf.yield %a1x : i64
    }
    llvm.call @free(%p0) : (!llvm.ptr) -> ()
    llvm.call @free(%p2) : (!llvm.ptr) -> ()
    llvm.call @free(%p3) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  //===-- concurrent mapping cache and bounce pool --------------------------===//

  // One mapping worker: a = {pci, shared block, rounds, failures, mode}.
  // Mode 0: map and unmap the shared page (a cache hit at its physical
  // address each time); 1: a page of its own, mapped and unmapped, then
  // freed (dma_page_release); 2: a 64-byte slab buffer bounced
  // bidirectionally: the slot holds the buffer's bytes, a byte the
  // "device" writes into the slot reaches the buffer at the unmap.
  func.func private @cache_worker(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %c4096 = arith.constant 4096 : i64
    %pi = llvm.load %a : !llvm.ptr -> i64
    %pci = llvm.inttoptr %pi : i64 to !llvm.ptr
    %sp = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %si = llvm.load %sp : !llvm.ptr -> i64
    %sptr = llvm.inttoptr %si : i64 to !llvm.ptr
    %rp = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %rounds = llvm.load %rp : !llvm.ptr -> i64
    %fp = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %mp = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %mode = llvm.load %mp : !llvm.ptr -> i64
    %m0 = arith.cmpi eq, %mode, %c0 : i64
    %m1 = arith.cmpi eq, %mode, %c1 : i64
    %own = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %small = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
    %oi = llvm.ptrtoint %own : !llvm.ptr to i64
    %smi = llvm.ptrtoint %small : !llvm.ptr to i64
    %bad = scf.for %i = %c0 to %rounds step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %f = scf.if %m0 -> (i64) {
        %iv = llvm.call @dma_map(%pci, %sptr, %c4096, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %u = llvm.call @dma_unmap(%pci, %iv, %c4096) : (!llvm.ptr, i64, i64) -> i64
        %e1 = arith.cmpi ne, %iv, %si : i64
        %e2 = arith.cmpi ne, %u, %c0 : i64
        %e = arith.ori %e1, %e2 : i1
        %x = arith.extui %e : i1 to i64
        scf.yield %x : i64
      } else {
        %g = scf.if %m1 -> (i64) {
          %iv = llvm.call @dma_map(%pci, %own, %c4096, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %u = llvm.call @dma_unmap(%pci, %iv, %c4096) : (!llvm.ptr, i64, i64) -> i64
          %e1 = arith.cmpi ne, %iv, %oi : i64
          %e2 = arith.cmpi ne, %u, %c0 : i64
          %e = arith.ori %e1, %e2 : i1
          %x = arith.extui %e : i1 to i64
          scf.yield %x : i64
        } else {
          // The buffer's first byte varies per round; the slot must hold
          // it; the "device" writes byte 1.
          %v = arith.andi %i, %c255 : i64
          %v8 = arith.trunci %v : i64 to i8
          llvm.store %v8, %small : i8, !llvm.ptr
          %iv = llvm.call @dma_map(%pci, %small, %c64, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %okm = arith.cmpi sge, %iv, %c0 : i64
          %y = scf.if %okm -> (i64) {
            %slot = llvm.inttoptr %iv : i64 to !llvm.ptr
            %got = llvm.load %slot : !llvm.ptr -> i8
            %w = arith.xori %v8, %got : i8
            %z8 = arith.constant 0 : i8
            %diff = arith.cmpi ne, %w, %z8 : i8
            %inv = arith.constant -1 : i8
            %dv = arith.xori %v8, %inv : i8
            %s1 = llvm.getelementptr %slot[1] : (!llvm.ptr) -> !llvm.ptr, i8
            llvm.store %dv, %s1 : i8, !llvm.ptr
            %u = llvm.call @dma_unmap(%pci, %iv, %c64) : (!llvm.ptr, i64, i64) -> i64
            %b1 = llvm.getelementptr %small[1] : (!llvm.ptr) -> !llvm.ptr, i8
            %back = llvm.load %b1 : !llvm.ptr -> i8
            %nb = arith.cmpi ne, %back, %dv : i8
            %same = arith.cmpi eq, %iv, %smi : i64
            %e2 = arith.cmpi ne, %u, %c0 : i64
            %e01 = arith.ori %diff, %nb : i1
            %e012 = arith.ori %e01, %same : i1
            %e = arith.ori %e012, %e2 : i1
            %x = arith.extui %e : i1 to i64
            scf.yield %x : i64
          } else {
            scf.yield %c1 : i64
          }
          scf.yield %y : i64
        }
        scf.yield %g : i64
      }
      %n1 = arith.addi %n, %f : i64
      scf.yield %n1 : i64
    }
    llvm.store %bad, %fp : i64, !llvm.ptr
    llvm.call @free(%own) : (!llvm.ptr) -> ()
    llvm.call @free(%small) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // p (<= 8) workers of `mode`, `rounds` each, task i on CPU i mod CPUs;
  // failures, and the elapsed ns in *ns.
  func.func private @cache_run(%pci: !llvm.ptr, %blk: i64, %p: i64, %rounds: i64, %mode: i64, %ns: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %args = llvm.alloca %c40 x i64 : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    %pi = llvm.ptrtoint %pci : !llvm.ptr to i64
    %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %gc : !llvm.ptr -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %p step %c1 : i64 {
      %b = arith.muli %i, %c5 : i64
      %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %a3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %a4 = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %pi, %a : i64, !llvm.ptr
      llvm.store %blk, %a1 : i64, !llvm.ptr
      llvm.store %rounds, %a2 : i64, !llvm.ptr
      llvm.store %c0, %a3 : i64, !llvm.ptr
      llvm.store %mode, %a4 : i64, !llvm.ptr
      %cpu = arith.remui %i, %ncpu : i64
      %t = work.spawn @cache_worker(%a) io on %cpu
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %f = scf.for %i = %c0 to %p step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
      %b = arith.muli %i, %c5 : i64
      %b3 = arith.addi %b, %c3 : i64
      %a3 = llvm.getelementptr %args[%b3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %a3 : !llvm.ptr -> i64
      %acc1 = arith.addi %acc, %x : i64
      scf.yield %acc1 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    llvm.store %dt, %ns : i64, !llvm.ptr
    return %f : i64
  }

  // The mapping cache and the bounce pool under concurrency (lock-free
  // cache, per-CPU idle lists and bounce magazines) on the rng's domain:
  // P = min(CPUs, 8) tasks map and unmap one shared page (cache hits on
  // one entry: every address is the page's own and every unmap succeeds),
  // pages of their own (misses, idle lists, frees releasing the mappings)
  // and bounced slab buffers (slot contents copied in and back per
  // buffer); no failure, the bounce slots in use return to their count
  // before, the shared page stays cached until its free revokes it.  The
  // cost per map+unmap of one task against P tasks at once is printed for
  // hits and bounces.
  func.func @test_dma_cache_parallel() -> i64 attributes {test.cases = "iommu,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c4096 = arith.constant 4096 : i64
    %k = arith.constant 2000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @rng_pci() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %pci, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %ncpu = llvm.load %gc : !llvm.ptr -> i64
      %p = arith.minui %ncpu, %c8 : i64
      %pk = arith.muli %p, %k : i64
      %ns = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %shared = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %si = llvm.ptrtoint %shared : !llvm.ptr to i64
      %bu0 = llvm.call @dma_stat(%pci, %c15) : (!llvm.ptr, i64) -> i64
      %f1 = func.call @cache_run(%pci, %si, %c1, %pk, %c0, %ns) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      %h1 = llvm.load %ns : !llvm.ptr -> i64
      %fp = func.call @cache_run(%pci, %si, %p, %k, %c0, %ns) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      %hp = llvm.load %ns : !llvm.ptr -> i64
      %fo = func.call @cache_run(%pci, %si, %p, %k, %c1, %ns) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      %b1f = func.call @cache_run(%pci, %si, %c1, %pk, %c2, %ns) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      %b1 = llvm.load %ns : !llvm.ptr -> i64
      %bpf = func.call @cache_run(%pci, %si, %p, %k, %c2, %ns) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      %bp = llvm.load %ns : !llvm.ptr -> i64
      %a1 = func.call @t_expect_eq(%c0, %f1, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %a2 = func.call @t_expect_eq(%a1, %fp, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %c3 = arith.constant 3 : i64
      %a3 = func.call @t_expect_eq(%a2, %fo, %c0, %c3) : (i64, i64, i64, i64) -> i64
      %c4 = arith.constant 4 : i64
      %a4 = func.call @t_expect_eq(%a3, %b1f, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %c5 = arith.constant 5 : i64
      %a5 = func.call @t_expect_eq(%a4, %bpf, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %bu1 = llvm.call @dma_stat(%pci, %c15) : (!llvm.ptr, i64) -> i64
      %c6 = arith.constant 6 : i64
      %a6 = func.call @t_expect_eq(%a5, %bu1, %bu0, %c6) : (i64, i64, i64, i64) -> i64
      %used = llvm.call @dma_iova_used(%pci, %si) : (!llvm.ptr, i64) -> i1
      %c7 = arith.constant 7 : i64
      %a7 = func.call @expect_true(%a6, %c7, %used) : (i64, i64, i1) -> i64
      llvm.call @free(%shared) : (!llvm.ptr) -> ()
      %used2 = llvm.call @dma_iova_used(%pci, %si) : (!llvm.ptr, i64) -> i1
      %t = arith.constant true
      %gone = arith.xori %used2, %t : i1
      %a8 = func.call @expect_true(%a7, %c8, %gone) : (i64, i64, i1) -> i64
      %ph1 = arith.divui %h1, %pk : i64
      %php = arith.divui %hp, %pk : i64
      %pb1 = arith.divui %b1, %pk : i64
      %pbp = arith.divui %bp, %pk : i64
      %m1 = llvm.mlir.addressof @m_cp1 : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ph1) : (i64) -> ()
      %m2 = llvm.mlir.addressof @m_cp2 : !llvm.ptr
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%p) : (i64) -> ()
      %m3 = llvm.mlir.addressof @m_cp3 : !llvm.ptr
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      llvm.call @putu64(%php) : (i64) -> ()
      %m4 = llvm.mlir.addressof @m_cp4 : !llvm.ptr
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
      llvm.call @putu64(%pb1) : (i64) -> ()
      %m5 = llvm.mlir.addressof @m_cp5 : !llvm.ptr
      llvm.call @puts(%m5) : (!llvm.ptr) -> ()
      llvm.call @putu64(%pbp) : (i64) -> ()
      %m6 = llvm.mlir.addressof @m_cp6 : !llvm.ptr
      llvm.call @puts(%m6) : (!llvm.ptr) -> ()
      scf.yield %a8 : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  //===-- scatter lists through one transient range (batched MAP) -----------===//

  // 64 elements of 4 KiB of non-heap memory (transient: no window path),
  // the first 32 device-readable, the rest device-writable, mapped with
  // dma_map_sg: every element gets its own transient range above the
  // identity window, the device's write through the last element's
  // address lands in its buffer, dma_unmap_sg unmaps all 64 (dma_stat
  // unmap count).  Timed against mapping and unmapping the
  // same 64 buffers one dma_map / dma_unmap at a time (virtio-iommu: 64
  // MAP + 64 UNMAP round trips against one batch of 64 MAPs and one batch
  // of merged UNMAPs, one kick and one wait each).
  func.func @test_dma_sg_batch() -> i64 attributes {test.cases = "iommu,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c4096 = arith.constant 4096 : i64
    %c90 = arith.constant 90 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @rng_pci() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %a, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %big = llvm.mlir.addressof @g_sgbuf : !llvm.ptr
      %total = arith.muli %c64, %c4096 : i64
      %m = llvm.call @memset(%big, %c90, %total) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %esz = layout.size @sg
      %sgb = arith.muli %esz, %c64 : i64
      %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %out = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c64 step %c1 : i64 {
        %o = arith.muli %i, %c4096 : i64
        %b = llvm.getelementptr %big[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @sg_set(%sg, %i, %b, %c4096) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %mr = llvm.call @dma_map_sg(%a, %sg, %c64, %c32, %out) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %a1 = func.call @t_expect_eq(%c0, %mr, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %mr, %c0 : i64
      %res = scf.if %ok -> (i64) {
        %ident = llvm.call @dma_stat(%a, %c14) : (!llvm.ptr, i64) -> i64
        %first = layout.load %out, @sg::@addr : !llvm.ptr -> i64
        %above = arith.cmpi uge, %first, %ident : i64
        %a2 = func.call @expect_true(%a1, %c2, %above) : (i64, i64, i1) -> i64
        %packed = scf.for %i = %c1 to %c64 step %c1 iter_args(%okp = %above) -> (i1) : i64 {
          %eo = arith.muli %i, %esz : i64
          %oe = llvm.getelementptr %out[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ad = layout.load %oe, @sg::@addr : !llvm.ptr -> i64
          %up = arith.cmpi uge, %ad, %ident : i64
          %k = arith.andi %okp, %up : i1
          scf.yield %k : i1
        }
        %a3 = func.call @expect_true(%a2, %c3, %packed) : (i64, i64, i1) -> i64
        %lo = arith.muli %c63, %c4096 : i64
        %leo = arith.muli %c63, %esz : i64
        %le = llvm.getelementptr %out[%leo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %last = layout.load %le, @sg::@addr : !llvm.ptr -> i64
        %wr = func.call @rng_dma(%last) : (i64) -> i64
        %lb = llvm.getelementptr %big[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %dirt = func.call @dirty(%lb, %c16) : (!llvm.ptr, i64) -> i64
        %wrote = arith.cmpi ugt, %dirt, %c0 : i64
        %c4 = arith.constant 4 : i64
        %a4 = func.call @expect_true(%a3, %c4, %wrote) : (i64, i64, i1) -> i64
        %un0 = llvm.call @dma_stat(%a, %c1) : (!llvm.ptr, i64) -> i64
        %t2 = llvm.call @monotonic_ns() : () -> i64
        %u = llvm.call @dma_unmap_sg(%a, %out, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %t3 = llvm.call @monotonic_ns() : () -> i64
        %c5 = arith.constant 5 : i64
        %a5 = func.call @t_expect_eq(%a4, %u, %c0, %c5) : (i64, i64, i64, i64) -> i64
        // Every element's range was unmapped (freed ranges of 4 KiB go to
        // the per-CPU IOVA caches, so the arena still lists them: the
        // unmap count is the observable).
        %un1 = llvm.call @dma_stat(%a, %c1) : (!llvm.ptr, i64) -> i64
        %und = arith.subi %un1, %un0 : i64
        %free = arith.cmpi eq, %und, %c64 : i64
        %c6 = arith.constant 6 : i64
        %a6 = func.call @expect_true(%a5, %c6, %free) : (i64, i64, i1) -> i64
        // The same buffers one at a time.
        %t4 = llvm.call @monotonic_ns() : () -> i64
        %bad = scf.for %i = %c0 to %c64 step %c1 iter_args(%nb = %c0) -> (i64) : i64 {
          %o = arith.muli %i, %c4096 : i64
          %b = llvm.getelementptr %big[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %rd = arith.cmpi ult, %i, %c32 : i64
          %dir = arith.select %rd, %c1, %c2 : i64
          %iv = llvm.call @dma_map(%a, %b, %c4096, %dir) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %uu = llvm.call @dma_unmap(%a, %iv, %c4096) : (!llvm.ptr, i64, i64) -> i64
          %f1 = arith.cmpi slt, %iv, %c0 : i64
          %f2 = arith.cmpi ne, %uu, %c0 : i64
          %f = arith.ori %f1, %f2 : i1
          %fi = arith.extui %f : i1 to i64
          %nb1 = arith.addi %nb, %fi : i64
          scf.yield %nb1 : i64
        }
        %t5 = llvm.call @monotonic_ns() : () -> i64
        %c7 = arith.constant 7 : i64
        %a7 = func.call @t_expect_eq(%a6, %bad, %c0, %c7) : (i64, i64, i64, i64) -> i64
        %ms = arith.subi %t1, %t0 : i64
        %us = arith.subi %t3, %t2 : i64
        %batch = arith.addi %ms, %us : i64
        %single = arith.subi %t5, %t4 : i64
        %m1 = llvm.mlir.addressof @m_sg1 : !llvm.ptr
        llvm.call @puts(%m1) : (!llvm.ptr) -> ()
        llvm.call @putu64(%batch) : (i64) -> ()
        %m2 = llvm.mlir.addressof @m_sg2 : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        llvm.call @putu64(%single) : (i64) -> ()
        %m3 = llvm.mlir.addressof @m_sg3 : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        scf.yield %a7 : i64
      } else {
        scf.yield %a1 : i64
      }
      scf.yield %res : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }
}
