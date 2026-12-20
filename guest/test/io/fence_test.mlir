// Removal of devices other devices or the page allocator depend on
// (io/device.mlir device_remove).  hp_remove is pciehp's slot-off path for
// one function (io/pciehp.mlir teardown): the virtio device opened on it
// is closed, then its driver releases it, which can no longer refuse.
// Each test skips when its device is absent and leaves the device bound
// and idle for the tests after it.  Failures print "fence: BAD step N got
// X" and return the first failing step.
//
// test_viommu_fence (viommu-rm: a virtio-iommu translating one
//   virtio-rng): the IOMMU closed under its driver with the rng's endpoint
//   attached is removed (0): its API answers -ENODEV (features 0, domain
//   allocation and MAP -ENODEV), the rng is failed (FAILED, no DMA domain,
//   no entropy); the IOMMU binds again, the rng is unbound and bound again
//   behind it, translated, and gives entropy.
// test_vmem_readd (memio): seven unbind / bind cycles of the virtio-mem
//   device; while it is unbound its region is unmapped and its slot free:
//   four other regions fill every hot-add slot (a fifth gets -ENOSPC) and
//   are unregistered again; bound, a block plugs, a page allocated in it
//   holds data, and it unplugs.
// test_vmem_fence (memio): the device closed under its driver with a block
//   plugged.  Movable data (meshing-pool objects) in the block moves out:
//   the removal completes (0), the driver answers -ENODEV, the objects keep
//   contents and addresses outside the block, the region is unmapped and
//   no hot block is online; the device binds again with nothing plugged.
//   A pinned page (movable without a relocator) in a plugged block keeps
//   it reserved: the removal completes, the page stays mapped with its
//   data, a probe is refused (-EBUSY) until the page is freed, then the
//   device binds, the region is unmapped and nothing plugged, and a block
//   plugs and unplugs.
module {
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @pci_virtio_type(!llvm.ptr) -> i64
  llvm.func @device_remove(!llvm.ptr) -> i64
  llvm.func @device_probe(!llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @virtio_failed(!llvm.ptr) -> i1
  llvm.func @viommu_features() -> i64
  llvm.func @viommu_domain_alloc() -> i64
  llvm.func @viommu_map(i64, i64, i64, i64, i64) -> i64
  llvm.func @dma_translated(!llvm.ptr) -> i1
  llvm.func @rng_dev_read(!llvm.ptr, i64) -> i64
  llvm.func @vmem_present() -> i1
  llvm.func @vmem_config(i64) -> i64
  llvm.func @vmem_plug(i64, i64) -> i64
  llvm.func @vmem_unplug(i64, i64) -> i64
  llvm.func @phys_hot_add(i64, i64, i64, i64) -> i64
  llvm.func @phys_hot_remove(i64) -> i64
  llvm.func @phys_stat(i64) -> i64
  llvm.func @phys_alloc_movable(i64, i64, i64) -> !llvm.ptr
  llvm.func @phys_free(!llvm.ptr)
  llvm.func @mesh_alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @paging_translate(i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @m_step("fence: BAD step \00")
  llvm.mlir.global internal constant @m_got(" got \00")
  llvm.mlir.global internal constant @m_novi("fence: no virtio-iommu with a virtio-rng\00")
  llvm.mlir.global internal constant @m_novm("fence: no virtio-mem\00")

  // The first live function of virtio type t (null: none).
  func.func private @find(%t: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @pci_dev_count() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %ty = llvm.call @pci_virtio_type(%d) : (!llvm.ptr) -> i64
      %g = layout.load %d, @pci::@gone atomic acquire : !llvm.ptr -> i64
      %same = arith.cmpi eq, %ty, %t : i64
      %live = arith.cmpi eq, %g, %c0 : i64
      %none = llvm.icmp "eq" %acc, %null : !llvm.ptr
      %a = arith.andi %same, %live : i1
      %take = arith.andi %a, %none : i1
      %x = llvm.select %take, %d, %acc : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // First failing step wins (t_expect_eq); a new failure is printed.
  func.func private @eq(%acc: i64, %step: i64, %got: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %nl = arith.constant 10 : i8
    %r = func.call @t_expect_eq(%acc, %got, %want, %step) : (i64, i64, i64, i64) -> i64
    %clean = arith.cmpi eq, %acc, %c0 : i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    %fresh = arith.andi %clean, %bad : i1
    scf.if %fresh {
      %m = llvm.mlir.addressof @m_step : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%step) : (i64) -> ()
      %g = llvm.mlir.addressof @m_got : !llvm.ptr
      llvm.call @puts(%g) : (!llvm.ptr) -> ()
      llvm.call @puthex(%got) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %r : i64
  }

  func.func private @yes(%acc: i64, %step: i64, %ok: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = arith.extui %ok : i1 to i64
    %r = func.call @eq(%acc, %step, %v, %c1) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // pciehp's slot-off path for one function, without the slot.
  func.func private @hp_remove(%pci: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %v = layout.load %pci, @pci::@vdev atomic acquire : !llvm.ptr -> !llvm.ptr
    %open = llvm.icmp "ne" %v, %null : !llvm.ptr
    scf.if %open {
      llvm.call @virtio_close(%v) : (!llvm.ptr) -> ()
    }
    %rm = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
    return %rm : i64
  }

  // rng_dev_read of 32 bytes gave entropy.
  func.func private @entropy() -> i1 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @rng_dev_read(%buf, %c32) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %n, %c0 : i64
    return %ok : i1
  }

  // Whether the physical address of p (through the page tables) lies in
  // [lo, lo + len).
  func.func private @backed_in(%p: !llvm.ptr, %lo: i64, %len: i64) -> i1 {
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %pa = llvm.call @paging_translate(%a) : (i64) -> i64
    %ge = arith.cmpi uge, %pa, %lo : i64
    %off = arith.subi %pa, %lo : i64
    %lt = arith.cmpi ult, %off, %len : i64
    %in = arith.andi %ge, %lt : i1
    return %in : i1
  }

  func.func @test_viommu_fence() -> i64 attributes {test.cases = "viommu-rm"} {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c23 = arith.constant 23 : i64
    %c4096 = arith.constant 4096 : i64
    %enodev = arith.constant -19 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %vi = func.call @find(%c23) : (i64) -> !llvm.ptr
    %rng = func.call @find(%c4) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %vi, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %rng, %null : !llvm.ptr
    %none = arith.ori %n1, %n2 : i1
    %r = scf.if %none -> (i64) {
      %m = llvm.mlir.addressof @m_novi : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      // The rng is translated behind the IOMMU (its endpoint attached).
      %t0 = llvm.call @dma_translated(%rng) : (!llvm.ptr) -> i1
      %s1 = arith.constant 1 : i64
      %a1 = func.call @yes(%c0, %s1, %t0) : (i64, i64, i1) -> i64
      %rm = func.call @hp_remove(%vi) : (!llvm.ptr) -> i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @eq(%a1, %s2, %rm, %c0) : (i64, i64, i64, i64) -> i64
      %f = llvm.call @viommu_features() : () -> i64
      %s3 = arith.constant 3 : i64
      %a3 = func.call @eq(%a2, %s3, %f, %c0) : (i64, i64, i64, i64) -> i64
      %da = llvm.call @viommu_domain_alloc() : () -> i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @eq(%a3, %s4, %da, %enodev) : (i64, i64, i64, i64) -> i64
      %one = arith.constant 1 : i64
      %mp = llvm.call @viommu_map(%one, %c0, %c0, %c4096, %c3) : (i64, i64, i64, i64, i64) -> i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @eq(%a4, %s5, %mp, %enodev) : (i64, i64, i64, i64) -> i64
      // The rng lost its IOMMU: failed, out of its domain, no entropy.
      %rv = layout.load %rng, @pci::@vdev atomic acquire : !llvm.ptr -> !llvm.ptr
      %fl = llvm.call @virtio_failed(%rv) : (!llvm.ptr) -> i1
      %s6 = arith.constant 6 : i64
      %a6 = func.call @yes(%a5, %s6, %fl) : (i64, i64, i1) -> i64
      %t1 = llvm.call @dma_translated(%rng) : (!llvm.ptr) -> i1
      %out = arith.xori %t1, %true : i1
      %s7 = arith.constant 7 : i64
      %a7 = func.call @yes(%a6, %s7, %out) : (i64, i64, i1) -> i64
      %e1 = func.call @entropy() : () -> i1
      %dry = arith.xori %e1, %true : i1
      %s8 = arith.constant 8 : i64
      %a8 = func.call @yes(%a7, %s8, %dry) : (i64, i64, i1) -> i64
      // Back: the IOMMU, then the rng behind it.
      %pv = llvm.call @device_probe(%vi) : (!llvm.ptr) -> i64
      %s9 = arith.constant 9 : i64
      %a9 = func.call @eq(%a8, %s9, %pv, %c0) : (i64, i64, i64, i64) -> i64
      %rr = llvm.call @device_remove(%rng) : (!llvm.ptr) -> i64
      %s10 = arith.constant 10 : i64
      %a10 = func.call @eq(%a9, %s10, %rr, %c0) : (i64, i64, i64, i64) -> i64
      %pr = llvm.call @device_probe(%rng) : (!llvm.ptr) -> i64
      %s11 = arith.constant 11 : i64
      %a11 = func.call @eq(%a10, %s11, %pr, %c0) : (i64, i64, i64, i64) -> i64
      %e2 = func.call @entropy() : () -> i1
      %s12 = arith.constant 12 : i64
      %a12 = func.call @yes(%a11, %s12, %e2) : (i64, i64, i1) -> i64
      %t2 = llvm.call @dma_translated(%rng) : (!llvm.ptr) -> i1
      %s13 = arith.constant 13 : i64
      %a13 = func.call @yes(%a12, %s13, %t2) : (i64, i64, i1) -> i64
      scf.yield %a13 : i64
    }
    return %r : i64
  }

  func.func @test_vmem_readd() -> i64 attributes {test.cases = "memio"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %m1 = arith.constant -1 : i64
    %enospc = arith.constant -28 : i64
    %two_m = arith.constant 2097152 : i64
    %sixteen_m = arith.constant 16777216 : i64
    // Other regions start at 8 GiB, beyond the device's.
    %far = arith.constant 8589934592 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%c24) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %m = llvm.mlir.addressof @m_novm : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %addr = llvm.call @vmem_config(%c2) : (i64) -> i64
      // Step 10 * cycle + k.
      %res = scf.for %k = %c0 to %c7 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %sb = arith.muli %k, %c10 : i64
        %rm = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
        %s1 = arith.addi %sb, %c1 : i64
        %a1 = func.call @eq(%acc, %s1, %rm, %c0) : (i64, i64, i64, i64) -> i64
        %tr = llvm.call @paging_translate(%addr) : (i64) -> i64
        %s2 = arith.addi %sb, %c2 : i64
        %a2 = func.call @eq(%a1, %s2, %tr, %m1) : (i64, i64, i64, i64) -> i64
        // Four regions of this cycle in every slot.
        %k4 = arith.muli %k, %c4 : i64
        %a3 = scf.for %j = %c0 to %c4 step %c1 iter_args(%aj = %a2) -> (i64) : i64 {
          %idx = arith.addi %k4, %j : i64
          %off = arith.muli %idx, %sixteen_m : i64
          %base = arith.addi %far, %off : i64
          %h = llvm.call @phys_hot_add(%base, %two_m, %two_m, %c0) : (i64, i64, i64, i64) -> i64
          %s3 = arith.constant 3 : i64
          %st = arith.addi %sb, %s3 : i64
          %x = func.call @eq(%aj, %st, %h, %c0) : (i64, i64, i64, i64) -> i64
          scf.yield %x : i64
        }
        %extra0 = arith.constant 100 : i64
        %eidx = arith.addi %extra0, %k : i64
        %eoff = arith.muli %eidx, %sixteen_m : i64
        %ebase = arith.addi %far, %eoff : i64
        %hx = llvm.call @phys_hot_add(%ebase, %two_m, %two_m, %c0) : (i64, i64, i64, i64) -> i64
        %s4 = arith.addi %sb, %c4 : i64
        %a4 = func.call @eq(%a3, %s4, %hx, %enospc) : (i64, i64, i64, i64) -> i64
        %a5 = scf.for %j = %c0 to %c4 step %c1 iter_args(%aj = %a4) -> (i64) : i64 {
          %idx = arith.addi %k4, %j : i64
          %off = arith.muli %idx, %sixteen_m : i64
          %base = arith.addi %far, %off : i64
          %h = llvm.call @phys_hot_remove(%base) : (i64) -> i64
          %s5 = arith.constant 5 : i64
          %st = arith.addi %sb, %s5 : i64
          %x = func.call @eq(%aj, %st, %h, %c0) : (i64, i64, i64, i64) -> i64
          scf.yield %x : i64
        }
        %pr = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
        %s6 = arith.constant 6 : i64
        %st6 = arith.addi %sb, %s6 : i64
        %a6 = func.call @eq(%a5, %st6, %pr, %c0) : (i64, i64, i64, i64) -> i64
        %pl = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
        %s7 = arith.constant 7 : i64
        %st7 = arith.addi %sb, %s7 : i64
        %a7 = func.call @eq(%a6, %st7, %pl, %c0) : (i64, i64, i64, i64) -> i64
        // The block serves the allocator: a movable page lands in it and
        // holds data.
        %pg = llvm.call @phys_alloc_movable(%c0, %c0, %c0) : (i64, i64, i64) -> !llvm.ptr
        %inb = func.call @backed_in(%pg, %addr, %two_m) : (!llvm.ptr, i64, i64) -> i1
        %w = scf.if %inb -> (i64) {
          %tag = arith.addi %far, %k : i64
          llvm.store volatile %tag, %pg : i64, !llvm.ptr
          %v = llvm.load volatile %pg : !llvm.ptr -> i64
          scf.yield %v : i64
        } else {
          scf.yield %far : i64
        }
        %nopg = llvm.icmp "eq" %pg, %null : !llvm.ptr
        scf.if %nopg {
        } else {
          llvm.call @phys_free(%pg) : (!llvm.ptr) -> ()
        }
        %want = arith.addi %far, %k : i64
        %s8 = arith.constant 8 : i64
        %st8 = arith.addi %sb, %s8 : i64
        %a8 = func.call @eq(%a7, %st8, %w, %want) : (i64, i64, i64, i64) -> i64
        %ul = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
        %s9 = arith.constant 9 : i64
        %st9 = arith.addi %sb, %s9 : i64
        %a9 = func.call @eq(%a8, %st9, %ul, %c0) : (i64, i64, i64, i64) -> i64
        scf.yield %a9 : i64
      }
      scf.yield %res : i64
    }
    return %r : i64
  }

  func.func @test_vmem_fence() -> i64 attributes {test.cases = "memio"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %m1 = arith.constant -1 : i64
    %ebusy = arith.constant -16 : i64
    %enodev = arith.constant -19 : i64
    %two_m = arith.constant 2097152 : i64
    // "R0FENCE!"
    %magic = arith.constant 2397396380093395026 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%c24) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %m = llvm.mlir.addressof @m_novm : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %addr = llvm.call @vmem_config(%c2) : (i64) -> i64
      %p1 = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
      %s1 = arith.constant 1 : i64
      %a1 = func.call @eq(%c0, %s1, %p1, %c0) : (i64, i64, i64, i64) -> i64
      // Meshing-pool objects (tagged with their index) until one is backed
      // by the block (movable allocations prefer hot-added memory).
      %n = arith.constant 512 : i64
      %objs = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
      %got:2 = scf.while (%i = %c0, %hit = %false) : (i64, i1) -> (i64, i1) {
        %more = arith.cmpi ult, %i, %n : i64
        %nohit = arith.xori %hit, %true : i1
        %go = arith.andi %more, %nohit : i1
        scf.condition(%go) %i, %hit : i64, i1
      } do {
      ^bb0(%i: i64, %hit: i1):
        %o = llvm.call @mesh_alloc(%c48) : (i64) -> !llvm.ptr
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %o, %sp : !llvm.ptr, !llvm.ptr
        %tag = arith.addi %i, %magic : i64
        llvm.store %tag, %o : i64, !llvm.ptr
        %in = func.call @backed_in(%o, %addr, %two_m) : (!llvm.ptr, i64, i64) -> i1
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %in : i64, i1
      }
      %s2 = arith.constant 2 : i64
      %a2 = func.call @yes(%a1, %s2, %got#1) : (i64, i64, i1) -> i64
      // Closed under the driver with the block plugged: fenced, not kept.
      %rm = func.call @hp_remove(%pci) : (!llvm.ptr) -> i64
      %s3 = arith.constant 3 : i64
      %a3 = func.call @eq(%a2, %s3, %rm, %c0) : (i64, i64, i64, i64) -> i64
      %pres = llvm.call @vmem_present() : () -> i1
      %gone = arith.xori %pres, %true : i1
      %s4 = arith.constant 4 : i64
      %a4 = func.call @yes(%a3, %s4, %gone) : (i64, i64, i1) -> i64
      %cf = llvm.call @vmem_config(%c0) : (i64) -> i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @eq(%a4, %s5, %cf, %enodev) : (i64, i64, i64, i64) -> i64
      %intact = scf.for %i = %c0 to %got#0 step %c1 iter_args(%acc = %true) -> (i1) : i64 {
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %o = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        %v = llvm.load %o : !llvm.ptr -> i64
        %tag = arith.addi %i, %magic : i64
        %same = arith.cmpi eq, %v, %tag : i64
        %in = func.call @backed_in(%o, %addr, %two_m) : (!llvm.ptr, i64, i64) -> i1
        %outb = arith.xori %in, %true : i1
        %good = arith.andi %same, %outb : i1
        %a = arith.andi %acc, %good : i1
        llvm.call @free(%o) : (!llvm.ptr) -> ()
        scf.yield %a : i1
      }
      %s6 = arith.constant 6 : i64
      %a6 = func.call @yes(%a5, %s6, %intact) : (i64, i64, i1) -> i64
      %tr = llvm.call @paging_translate(%addr) : (i64) -> i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @eq(%a6, %s7, %tr, %m1) : (i64, i64, i64, i64) -> i64
      %on = llvm.call @phys_stat(%c4) : (i64) -> i64
      %s8 = arith.constant 8 : i64
      %a8 = func.call @eq(%a7, %s8, %on, %c0) : (i64, i64, i64, i64) -> i64
      %pr = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
      %s9 = arith.constant 9 : i64
      %a9 = func.call @eq(%a8, %s9, %pr, %c0) : (i64, i64, i64, i64) -> i64
      // plugged_size: what the old binding left plugged is gone.
      %pl = llvm.call @vmem_config(%c5) : (i64) -> i64
      %s10 = arith.constant 10 : i64
      %a10 = func.call @eq(%a9, %s10, %pl, %c0) : (i64, i64, i64, i64) -> i64
      // A pinned page keeps its block reserved.
      %p2 = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
      %s11 = arith.constant 11 : i64
      %a11 = func.call @eq(%a10, %s11, %p2, %c0) : (i64, i64, i64, i64) -> i64
      %pin = llvm.call @phys_alloc_movable(%c0, %c0, %c0) : (i64, i64, i64) -> !llvm.ptr
      %pinned = func.call @backed_in(%pin, %addr, %two_m) : (!llvm.ptr, i64, i64) -> i1
      %s12 = arith.constant 12 : i64
      %a12 = func.call @yes(%a11, %s12, %pinned) : (i64, i64, i1) -> i64
      %a20 = scf.if %pinned -> (i64) {
        llvm.store %magic, %pin : i64, !llvm.ptr
        %rm2 = func.call @hp_remove(%pci) : (!llvm.ptr) -> i64
        %s13 = arith.constant 13 : i64
        %a13 = func.call @eq(%a12, %s13, %rm2, %c0) : (i64, i64, i64, i64) -> i64
        %pres2 = llvm.call @vmem_present() : () -> i1
        %gone2 = arith.xori %pres2, %true : i1
        %s14 = arith.constant 14 : i64
        %a14 = func.call @yes(%a13, %s14, %gone2) : (i64, i64, i1) -> i64
        %v = llvm.load %pin : !llvm.ptr -> i64
        %s15 = arith.constant 15 : i64
        %a15 = func.call @eq(%a14, %s15, %v, %magic) : (i64, i64, i64, i64) -> i64
        %pr2 = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
        %s16 = arith.constant 16 : i64
        %a16 = func.call @eq(%a15, %s16, %pr2, %ebusy) : (i64, i64, i64, i64) -> i64
        llvm.call @phys_free(%pin) : (!llvm.ptr) -> ()
        %pr3 = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
        %s17 = arith.constant 17 : i64
        %a17 = func.call @eq(%a16, %s17, %pr3, %c0) : (i64, i64, i64, i64) -> i64
        %tr2 = llvm.call @paging_translate(%addr) : (i64) -> i64
        %s18 = arith.constant 18 : i64
        %a18 = func.call @eq(%a17, %s18, %tr2, %m1) : (i64, i64, i64, i64) -> i64
        %pl2 = llvm.call @vmem_config(%c5) : (i64) -> i64
        %s19 = arith.constant 19 : i64
        %a19 = func.call @eq(%a18, %s19, %pl2, %c0) : (i64, i64, i64, i64) -> i64
        scf.yield %a19 : i64
      } else {
        llvm.call @phys_free(%pin) : (!llvm.ptr) -> ()
        %u = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
        scf.yield %a12 : i64
      }
      %p3 = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
      %s20 = arith.constant 20 : i64
      %a21 = func.call @eq(%a20, %s20, %p3, %c0) : (i64, i64, i64, i64) -> i64
      %u3 = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
      %s21 = arith.constant 21 : i64
      %a22 = func.call @eq(%a21, %s21, %u3, %c0) : (i64, i64, i64, i64) -> i64
      scf.yield %a22 : i64
    }
    return %r : i64
  }
}
