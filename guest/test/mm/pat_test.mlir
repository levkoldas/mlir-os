// Memory-type tests (mm/paging.mlir paging_map, core/cpu.mlir PAT).
//
// test_pat_memtype: IA32_PAT reads back PAT_LINUX on every CPU (one task
// pinned to each); paging_map of a 4 KiB page at 512 GiB + 4 KiB as WC
// gives a leaf with PWT set and PCD and PAT clear, a remap as UC sets PCD
// too, as WT sets PAT (bit 7) on a 4 KiB leaf, as WB clears all three; a
// whole 2 MiB frame mapped WC is a 2 MiB leaf with PWT and without PCD or
// PAT (bit 12); an unknown memtype is -EINVAL.
// Codes: 1 MSR on some CPU, 2 WC, 3 UC remap, 4 WT remap, 5 WB remap, 6
// 2 MiB WC, 7 bad memtype accepted, 8 translation wrong.
// test_gpu_hostmem_wc (gpu-hostmem): virtio-gpu's host-visible shared
// memory region (shmid 1) is recorded and its first page is mapped WC.
// Codes: 1 no virtio-gpu, 2 no region 1, 3 not mapped WC.
module {
  llvm.func @paging_map(i64, i64, i64) -> i64
  llvm.func @paging_translate(i64) -> i64
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.mlir.global external @cpu_count() : i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @page_alloc() -> !llvm.ptr
  llvm.func @page_free(!llvm.ptr)
  llvm.mlir.global internal @rf_phase(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal constant @rf_skip("pat remote flush: one cpu\00")

  // Entry i of the table whose entry e points at.
  func.func private @next(%e: i64, %i: i64) -> i64 {
    %mask = arith.constant 4503599627366400 : i64
    %t = arith.andi %e, %mask : i64
    %tp = llvm.inttoptr %t : i64 to !llvm.ptr
    %p = llvm.getelementptr %tp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @idx(%va: i64, %shift: i64) -> i64 {
    %m = arith.constant 511 : i64
    %s = arith.shrui %va, %shift : i64
    %i = arith.andi %s, %m : i64
    return %i : i64
  }

  // Leaf entry mapping va (4 KiB or 2 MiB; the walk below 4 GiB-sized
  // leaves is not needed here), 0 when absent.
  func.func private @leaf(%va: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c21 = arith.constant 21 : i64
    %c30 = arith.constant 30 : i64
    %c39 = arith.constant 39 : i64
    %ps = arith.constant 128 : i64
    %cr3 = native.cr_read 3
    %i4 = func.call @idx(%va, %c39) : (i64, i64) -> i64
    %i3 = func.call @idx(%va, %c30) : (i64, i64) -> i64
    %i2 = func.call @idx(%va, %c21) : (i64, i64) -> i64
    %i1 = func.call @idx(%va, %c12) : (i64, i64) -> i64
    %e4 = func.call @next(%cr3, %i4) : (i64, i64) -> i64
    %e3 = func.call @next(%e4, %i3) : (i64, i64) -> i64
    %e2 = func.call @next(%e3, %i2) : (i64, i64) -> i64
    %p4 = arith.andi %e4, %c1 : i64
    %p3 = arith.andi %e3, %c1 : i64
    %p2 = arith.andi %e2, %c1 : i64
    %a43 = arith.andi %p4, %p3 : i64
    %a = arith.andi %a43, %p2 : i64
    %present = arith.cmpi ne, %a, %c0 : i64
    %r = scf.if %present -> (i64) {
      %big = arith.andi %e2, %ps : i64
      %isbig = arith.cmpi ne, %big, %c0 : i64
      %x = scf.if %isbig -> (i64) {
        scf.yield %e2 : i64
      } else {
        %e1 = func.call @next(%e2, %i1) : (i64, i64) -> i64
        scf.yield %e1 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Memory-type bits of a leaf: PWT 8, PCD 16, bit 7 (PAT on a 4 KiB
  // leaf, PS on a 2 MiB one).
  func.func private @type_bits(%e: i64) -> i64 {
    %m = arith.constant 152 : i64
    %r = arith.andi %e, %m : i64
    return %r : i64
  }

  // IA32_PAT of the CPU this task is pinned to equals PAT_LINUX: 0, else 1.
  func.func private @pat_on_cpu(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %msr64 = layout.constant @MSR_PAT
    %msr = arith.trunci %msr64 : i64 to i32
    %v = native.rdmsr %msr
    %want = layout.constant @PAT_LINUX
    %ok = arith.cmpi eq, %v, %want : i64
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }

  func.func @test_pat_memtype() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %page = arith.constant 4096 : i64
    %two_m = arith.constant 2097152 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %z = llvm.mlir.zero : !llvm.ptr
    %bad = scf.for %cpu = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %t = work.spawn @pat_on_cpu(%z) batch on %cpu
      %none = llvm.icmp "eq" %t, %z : !llvm.ptr
      %r = scf.if %none -> (i64) {
        scf.yield %c1 : i64
      } else {
        %v = work.join %t
        scf.yield %v : i64
      }
      %b1 = arith.addi %b, %r : i64
      scf.yield %b1 : i64
    }
    %a0 = func.call @t_expect_eq(%c0, %bad, %c0, %c1) : (i64, i64, i64, i64) -> i64

    // 512 GiB + 4 KiB: far above RAM and devices, so no access goes there.
    %base = arith.constant 549755813888 : i64
    %va = arith.addi %base, %page : i64
    %wc = layout.constant @MEMTYPE_WC
    %uc = layout.constant @MEMTYPE_UC
    %wt = layout.constant @MEMTYPE_WT
    %wb = layout.constant @MEMTYPE_WB
    %pwt = arith.constant 8 : i64
    %pcdpwt = arith.constant 24 : i64
    %wtbits = arith.constant 152 : i64
    %m1 = llvm.call @paging_map(%va, %page, %wc) : (i64, i64, i64) -> i64
    %l1 = func.call @leaf(%va) : (i64) -> i64
    %t1 = func.call @type_bits(%l1) : (i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %t1, %pwt, %c2) : (i64, i64, i64, i64) -> i64
    %a1m = func.call @t_expect_eq(%a1, %m1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %m2 = llvm.call @paging_map(%va, %page, %uc) : (i64, i64, i64) -> i64
    %l2 = func.call @leaf(%va) : (i64) -> i64
    %t2 = func.call @type_bits(%l2) : (i64) -> i64
    %a2 = func.call @t_expect_eq(%a1m, %t2, %pcdpwt, %c3) : (i64, i64, i64, i64) -> i64
    %m3 = llvm.call @paging_map(%va, %page, %wt) : (i64, i64, i64) -> i64
    %l3 = func.call @leaf(%va) : (i64) -> i64
    %t3 = func.call @type_bits(%l3) : (i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %t3, %wtbits, %c4) : (i64, i64, i64, i64) -> i64
    %m4 = llvm.call @paging_map(%va, %page, %wb) : (i64, i64, i64) -> i64
    %l4 = func.call @leaf(%va) : (i64) -> i64
    %t4 = func.call @type_bits(%l4) : (i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %t4, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %ms = arith.ori %m2, %m3 : i64
    %ms1 = arith.ori %ms, %m4 : i64
    %a4m = func.call @t_expect_eq(%a4, %ms1, %c0, %c5) : (i64, i64, i64, i64) -> i64

    // A whole 2 MiB frame (512 GiB + 2 MiB) as WC: one PS leaf.
    %va2 = arith.addi %base, %two_m : i64
    %m5 = llvm.call @paging_map(%va2, %two_m, %wc) : (i64, i64, i64) -> i64
    %l5 = func.call @leaf(%va2) : (i64) -> i64
    %t5 = func.call @type_bits(%l5) : (i64) -> i64
    %pwtps = arith.constant 136 : i64
    %a5 = func.call @t_expect_eq(%a4m, %t5, %pwtps, %c6) : (i64, i64, i64, i64) -> i64
    %a5m0 = func.call @t_expect_eq(%a5, %m5, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %pat2m = arith.constant 4096 : i64
    %p5 = arith.andi %l5, %pat2m : i64
    %a5m = func.call @t_expect_eq(%a5m0, %p5, %c0, %c6) : (i64, i64, i64, i64) -> i64

    %m6 = llvm.call @paging_map(%va, %page, %c2) : (i64, i64, i64) -> i64
    %einval = arith.constant -22 : i64
    %a6 = func.call @t_expect_eq(%a5m, %m6, %einval, %c7) : (i64, i64, i64, i64) -> i64
    %pa = llvm.call @paging_translate(%va2) : (i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %pa, %va2, %c8) : (i64, i64, i64, i64) -> i64
    return %a7 : i64
  }

  // test_pat_remote_flush: paging_map changing the memory type of a page
  // another CPU has in its TLB flushes that CPU's TLB too.  A task pinned
  // to another CPU reads the page (caching its translation); the page is
  // remapped UC, whose new leaf has the Accessed bit clear; the task reads
  // it again, which walks the tables, and so sets the bit, only when its
  // TLB lost the old entry.  paging_map used to invalidate only its own
  // CPU's TLB: the other CPU went on with the old WB translation.  The
  // page goes back to WB.  Codes: 1 the Accessed bit stayed clear (stale
  // translation used), 2 a paging_map failed.  Skipped with one CPU.
  func.func private @reader(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %pg = llvm.mlir.addressof @rf_phase : !llvm.ptr
    // Phase 1: read (cache the translation), then 2; phase 3: read again,
    // then 4.
    func.call @rf_await(%c1) : (i64) -> ()
    %v1 = llvm.load volatile %arg : !llvm.ptr -> i64
    llvm.store %c2, %pg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @rf_await(%c3) : (i64) -> ()
    %v2 = llvm.load volatile %arg : !llvm.ptr -> i64
    llvm.store %c4, %pg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func private @rf_await(%want: i64) {
    %pg = llvm.mlir.addressof @rf_phase : !llvm.ptr
    scf.while : () -> () {
      %v = llvm.load %pg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %wait = arith.cmpi ne, %v, %want : i64
      scf.if %wait {
        native.pause
      }
      scf.condition(%wait)
    } do {
      scf.yield
    }
    return
  }

  func.func @test_pat_remote_flush() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %page = arith.constant 4096 : i64
    %abit = arith.constant 32 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %one = arith.cmpi ult, %n, %c2 : i64
    %r = scf.if %one -> (i64) {
      %m = llvm.mlir.addressof @rf_skip : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %wb = layout.constant @MEMTYPE_WB
      %uc = layout.constant @MEMTYPE_UC
      %p = llvm.call @page_alloc() : () -> !llvm.ptr
      %pa = llvm.ptrtoint %p : !llvm.ptr to i64
      %pg = llvm.mlir.addressof @rf_phase : !llvm.ptr
      llvm.store %c0, %pg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      // Its own 4 KiB leaf first (the 2 MiB frame split).
      %m0 = llvm.call @paging_map(%pa, %page, %wb) : (i64, i64, i64) -> i64
      %me = llvm.call @cpu_id() : () -> i64
      %w1 = arith.addi %me, %c1 : i64
      %wcpu = arith.remui %w1, %n : i64
      %t = work.spawn @reader(%p) batch on %wcpu
      llvm.store %c1, %pg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      func.call @rf_await(%c2) : (i64) -> ()
      %m1 = llvm.call @paging_map(%pa, %page, %uc) : (i64, i64, i64) -> i64
      llvm.store %c3, %pg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      func.call @rf_await(%c4) : (i64) -> ()
      %l = func.call @leaf(%pa) : (i64) -> i64
      %ab = arith.andi %l, %abit : i64
      %wv = work.join %t
      %m2 = llvm.call @paging_map(%pa, %page, %wb) : (i64, i64, i64) -> i64
      llvm.call @page_free(%p) : (!llvm.ptr) -> ()
      %a1 = func.call @t_expect_eq(%c0, %ab, %abit, %c1) : (i64, i64, i64, i64) -> i64
      %mm = arith.ori %m0, %m1 : i64
      %mall = arith.ori %mm, %m2 : i64
      %a2 = func.call @t_expect_eq(%a1, %mall, %c0, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  func.func @test_gpu_hostmem_wc() -> i64 attributes {test.cases = "gpu-hostmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %neg = arith.constant -1 : i64
    %gpu = arith.constant 16 : i64
    %hv = layout.constant @VIRTIO_GPU_SHM_ID_HOST_VISIBLE
    %n = llvm.call @pci_dev_count() : () -> i64
    // Address of region 1 of the first virtio-gpu: -1 no gpu, -2 no region.
    %none = arith.constant -2 : i64
    %addr = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %t32 = layout.load %d, @pci::@virtio_type : !llvm.ptr -> i32
      %t = arith.extui %t32 : i32 to i64
      %isg = arith.cmpi eq, %t, %gpu : i64
      %first = arith.cmpi eq, %acc, %neg : i64
      %take = arith.andi %isg, %first : i1
      %r = scf.if %take -> (i64) {
        %ns = layout.load %d, @pci::@nshm : !llvm.ptr -> i64
        %a = scf.for %j = %c0 to %ns step %c1 iter_args(%x = %none) -> (i64) : i64 {
          %e = layout.addr %d, @pci::@shm[%j] : !llvm.ptr
          %id = layout.load %e, @pci_shm::@id : !llvm.ptr -> i64
          %ad = layout.load %e, @pci_shm::@addr : !llvm.ptr -> i64
          %hit = arith.cmpi eq, %id, %hv : i64
          %y = arith.select %hit, %ad, %x : i64
          scf.yield %y : i64
        }
        scf.yield %a : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %r : i64
    }
    %nogpu = arith.cmpi eq, %addr, %neg : i64
    %noreg = arith.cmpi eq, %addr, %none : i64
    %r = scf.if %nogpu -> (i64) {
      scf.yield %c1 : i64
    } else {
      %r2 = scf.if %noreg -> (i64) {
        scf.yield %c2 : i64
      } else {
        %l = func.call @leaf(%addr) : (i64) -> i64
        // PWT set, PCD clear (the region is BAR-aligned, never WT).
        %m = arith.constant 24 : i64
        %b = arith.andi %l, %m : i64
        %pwt = arith.constant 8 : i64
        %ok = arith.cmpi eq, %b, %pwt : i64
        %pr = arith.andi %l, %c1 : i64
        %present = arith.cmpi ne, %pr, %c0 : i64
        %good = arith.andi %ok, %present : i1
        %v = arith.select %good, %c0, %c3 : i64
        scf.yield %v : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
