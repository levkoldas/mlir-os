// virtio-iommu through the probe-bound device (absent: "viommu: none"):
// requests, the per-device DMA domains io/dma.mlir builds on them, faults.
module {
  llvm.func @viommu_features() -> i64
  llvm.func @viommu_page_mask() -> i64
  llvm.func @viommu_endpoint(!llvm.ptr) -> i64
  llvm.func @viommu_domain_alloc() -> i64
  llvm.func @viommu_attach(i64, i64, i64) -> i64
  llvm.func @viommu_detach(i64, i64) -> i64
  llvm.func @viommu_map(i64, i64, i64, i64, i64) -> i64
  llvm.func @viommu_unmap(i64, i64, i64) -> i64
  llvm.func @viommu_probe_ep(i64, !llvm.ptr, i64) -> i64
  llvm.func @dma_stat(!llvm.ptr, i64) -> i64
  llvm.func @dma_translated(!llvm.ptr) -> i1
  llvm.func @dma_iova_used(!llvm.ptr, i64) -> i1
  llvm.func @vq_call_dma(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @viommu_faults() -> i64
  llvm.func @rng_dev_read(!llvm.ptr, i64) -> i64
  llvm.mlir.global external @rng_vq() : !llvm.ptr
  llvm.mlir.global external @rng_dev() : !llvm.ptr
  llvm.mlir.global external @viommu_last_fault() : !llvm.array<4 x i64>
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_none("viommu: none\0A\00")
  llvm.mlir.global internal constant @skip_norng("viommu: no rng device\00")
  llvm.mlir.global internal constant @m_ok("viommu: ok\0A\00")
  llvm.mlir.global internal constant @m_fault("dma: expected device fault\0A\00")

  func.func private @present() -> i1 {
    %f = llvm.call @viommu_features() : () -> i64
    %c0 = arith.constant 0 : i64
    %p = arith.cmpi ne, %f, %c0 : i64
    return %p : i1
  }

  // Endpoint used for request tests: the Q35 AHCI controller (00:1f.2),
  // which no driver binds.  Moving a bound device's endpoint would take it
  // out of its domain (ATTACH elsewhere detaches it, and the device destroys
  // a domain with its mappings when its last endpoint leaves,
  // §5.13.6.3/§5.13.6.4) or out of the bypass domain its MSI writes need.
  func.func private @ahci_ep() -> i64 {
    %ahci = arith.constant 250 : i64
    return %ahci : i64
  }

  // Translated functions sit in virtio-iommu DMA domains (each its own; a
  // virtio-rng with ACCESS_PLATFORM among them), and device DMA works
  // without faults (virtio-rng read when one is bound).
  func.func @test_viommu_dma() -> i64 attributes {test.cases = "devices,viommu,viommu-rm"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c4096 = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %f = llvm.call @viommu_features() : () -> i64
      // MAP_UNMAP negotiated.
      %c4 = arith.constant 4 : i64
      %mu = arith.andi %f, %c4 : i64
      %a0 = func.call @t_expect_eq(%c0, %mu, %c4, %c1) : (i64, i64, i64, i64) -> i64
      %psm = llvm.call @viommu_page_mask() : () -> i64
      %neg = arith.subi %c0, %psm : i64
      %gran = arith.andi %psm, %neg : i64
      %small = arith.cmpi ule, %gran, %c4096 : i64
      %nz = arith.cmpi ne, %gran, %c0 : i64
      %gok = arith.andi %small, %nz : i1
      %gv = arith.extui %gok : i1 to i64
      %c2 = arith.constant 2 : i64
      %a1 = func.call @t_expect_eq(%a0, %gv, %c1, %c2) : (i64, i64, i64, i64) -> i64
      // Domains of the translated functions: virtio-iommu kind (2), each
      // with an id of its own (ids grow in PCI order).
      %n = llvm.call @pci_dev_count() : () -> i64
      %c3 = arith.constant 3 : i64
      %none = arith.constant -1 : i64
      %cnt:3 = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0, %bad = %c0, %prev = %none) -> (i64, i64, i64) : i64 {
        %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
        %kind = llvm.call @dma_stat(%d, %c3) : (!llvm.ptr, i64) -> i64
        %tr = arith.cmpi sge, %kind, %c0 : i64
        %c2k = arith.constant 2 : i64
        %isv = arith.cmpi eq, %kind, %c2k : i64
        %notv = arith.cmpi ne, %kind, %c2k : i64
        %wrong = arith.andi %tr, %notv : i1
        %id = llvm.call @dma_stat(%d, %c4) : (!llvm.ptr, i64) -> i64
        %same = arith.cmpi eq, %id, %prev : i64
        %dup = arith.andi %isv, %same : i1
        %b0 = arith.ori %wrong, %dup : i1
        %bi = arith.extui %b0 : i1 to i64
        %bad1 = arith.ori %bad, %bi : i64
        %k1 = arith.addi %k, %c1 : i64
        %k2 = arith.select %isv, %k1, %k : i64
        %p2 = arith.select %isv, %id, %prev : i64
        scf.yield %k2, %bad1, %p2 : i64, i64, i64
      }
      %a2 = func.call @t_expect_eq(%a1, %cnt#1, %c0, %c3) : (i64, i64, i64, i64) -> i64
      // A virtio-rng that negotiated ACCESS_PLATFORM is one of them.
      %gdv = llvm.mlir.addressof @rng_dev : !llvm.ptr
      %rdv = llvm.load %gdv atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %hrd = llvm.icmp "ne" %rdv, %null : !llvm.ptr
      %rngap = scf.if %hrd -> (i1) {
        %rf = llvm.call @virtio_features(%rdv) : (!llvm.ptr) -> i64
        %apb = arith.constant 8589934592 : i64
        %ra = arith.andi %rf, %apb : i64
        %x = arith.cmpi ne, %ra, %c0 : i64
        scf.yield %x : i1
      } else {
        %nf = arith.constant false
        scf.yield %nf : i1
      }
      %some = arith.cmpi sge, %cnt#0, %c1 : i64
      %t = arith.constant true
      %nap = arith.xori %rngap, %t : i1
      %okc = arith.ori %some, %nap : i1
      %ev = arith.extui %okc : i1 to i64
      %a3 = func.call @t_expect_eq(%a2, %ev, %c1, %c4) : (i64, i64, i64, i64) -> i64
      %nf0 = llvm.call @viommu_faults() : () -> i64
      %grq = llvm.mlir.addressof @rng_vq : !llvm.ptr
      %rq = llvm.load %grq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %hasrng = llvm.icmp "ne" %rq, %null : !llvm.ptr
      %a4 = scf.if %hasrng -> (i64) {
        %got = llvm.call @rng_dev_read(%buf, %c32) : (!llvm.ptr, i64) -> i64
        %pos = arith.cmpi sgt, %got, %c0 : i64
        %pv = arith.extui %pos : i1 to i64
        %c5 = arith.constant 5 : i64
        %x = func.call @t_expect_eq(%a3, %pv, %c1, %c5) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %a3 : i64
      }
      %nf = llvm.call @viommu_faults() : () -> i64
      %c6 = arith.constant 6 : i64
      %a5 = func.call @t_expect_eq(%a4, %nf, %nf0, %c6) : (i64, i64, i64, i64) -> i64
      scf.yield %a5 : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // ATTACH/MAP/UNMAP/DETACH/PROBE on a scratch domain, checked against the
  // device's status codes (§5.13.6).
  func.func @test_viommu_requests() -> i64 attributes {test.cases = "devices,viommu,viommu-rm"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %page = arith.constant 4096 : i64
    %two = arith.constant 8192 : i64
    %iova = arith.constant 1073741824 : i64
    %iova2 = arith.constant 1073745920 : i64
    %pa = arith.constant 2097152 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %erange = arith.constant -34 : i64
    %rsz = layout.size @viommu_resv
    %rbytes = arith.muli %rsz, %c8 : i64
    %regs = llvm.alloca %rbytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %ep = func.call @ahci_ep() : () -> i64
      %hasep = arith.cmpi sge, %ep, %c0 : i64
      %rr = scf.if %hasep -> (i64) {
        %d = llvm.call @viommu_domain_alloc() : () -> i64
        %dv = arith.cmpi sge, %d, %c0 : i64
        %dvi = arith.extui %dv : i1 to i64
        %s10 = arith.constant 10 : i64
        %a0 = func.call @t_expect_eq(%c0, %dvi, %c1, %s10) : (i64, i64, i64, i64) -> i64
        // No endpoint attached yet: the domain does not exist.
        %m0 = llvm.call @viommu_map(%d, %iova, %pa, %page, %c3) : (i64, i64, i64, i64, i64) -> i64
        %s11 = arith.constant 11 : i64
        %a1 = func.call @t_expect_eq(%a0, %m0, %enoent, %s11) : (i64, i64, i64, i64) -> i64
        %at = llvm.call @viommu_attach(%d, %ep, %c0) : (i64, i64, i64) -> i64
        %s12 = arith.constant 12 : i64
        %a2 = func.call @t_expect_eq(%a1, %at, %c0, %s12) : (i64, i64, i64, i64) -> i64
        %m1 = llvm.call @viommu_map(%d, %iova, %pa, %two, %c3) : (i64, i64, i64, i64, i64) -> i64
        %s13 = arith.constant 13 : i64
        %a3 = func.call @t_expect_eq(%a2, %m1, %c0, %s13) : (i64, i64, i64, i64) -> i64
        // Overlapping an existing mapping.
        %m2 = llvm.call @viommu_map(%d, %iova2, %pa, %page, %c3) : (i64, i64, i64, i64, i64) -> i64
        %s14 = arith.constant 14 : i64
        %a4 = func.call @t_expect_eq(%a3, %m2, %einval, %s14) : (i64, i64, i64, i64) -> i64
        // Unmapping half of a mapping would split it.
        %u0 = llvm.call @viommu_unmap(%d, %iova, %page) : (i64, i64, i64) -> i64
        %s15 = arith.constant 15 : i64
        %a5 = func.call @t_expect_eq(%a4, %u0, %erange, %s15) : (i64, i64, i64, i64) -> i64
        %u1 = llvm.call @viommu_unmap(%d, %iova, %two) : (i64, i64, i64) -> i64
        %s16 = arith.constant 16 : i64
        %a6 = func.call @t_expect_eq(%a5, %u1, %c0, %s16) : (i64, i64, i64, i64) -> i64
        // An MMIO mapping (READ | WRITE | MMIO): QEMU offers
        // VIRTIO_IOMMU_F_MMIO, which the driver negotiates (it used to
        // leave it out, so the flag was always -EOPNOTSUPP).
        %c7 = arith.constant 7 : i64
        %c32 = arith.constant 32 : i64
        %feat = llvm.call @viommu_features() : () -> i64
        %fm = arith.andi %feat, %c32 : i64
        %s24 = arith.constant 24 : i64
        %a6a = func.call @t_expect_eq(%a6, %fm, %c32, %s24) : (i64, i64, i64, i64) -> i64
        %mm = llvm.call @viommu_map(%d, %iova, %pa, %page, %c7) : (i64, i64, i64, i64, i64) -> i64
        %s25 = arith.constant 25 : i64
        %a6b = func.call @t_expect_eq(%a6a, %mm, %c0, %s25) : (i64, i64, i64, i64) -> i64
        %um = llvm.call @viommu_unmap(%d, %iova, %page) : (i64, i64, i64) -> i64
        %s26 = arith.constant 26 : i64
        %a6c = func.call @t_expect_eq(%a6b, %um, %c0, %s26) : (i64, i64, i64, i64) -> i64
        // Driver-side checks: misaligned and empty ranges never reach the
        // device.
        %odd = arith.constant 1073741825 : i64
        %m3 = llvm.call @viommu_map(%d, %odd, %pa, %page, %c3) : (i64, i64, i64, i64, i64) -> i64
        %s17 = arith.constant 17 : i64
        %a7 = func.call @t_expect_eq(%a6c, %m3, %einval, %s17) : (i64, i64, i64, i64) -> i64
        %m4 = llvm.call @viommu_map(%d, %iova, %pa, %c0, %c3) : (i64, i64, i64, i64, i64) -> i64
        %s18 = arith.constant 18 : i64
        %a8 = func.call @t_expect_eq(%a7, %m4, %einval, %s18) : (i64, i64, i64, i64) -> i64
        %de = llvm.call @viommu_detach(%d, %ep) : (i64, i64) -> i64
        %s20 = arith.constant 20 : i64
        %a10 = func.call @t_expect_eq(%a8, %de, %c0, %s20) : (i64, i64, i64, i64) -> i64
        // Unknown endpoint (bus 0xff, device 31, function 7).
        %bogus = arith.constant 65535 : i64
        %ab = llvm.call @viommu_attach(%d, %bogus, %c0) : (i64, i64, i64) -> i64
        %s21 = arith.constant 21 : i64
        %a11 = func.call @t_expect_eq(%a10, %ab, %enoent, %s21) : (i64, i64, i64, i64) -> i64
        // PROBE: an x86 MSI doorbell region (subtype MSI = 1) is reported.
        %n = llvm.call @viommu_probe_ep(%ep, %regs, %c8) : (i64, !llvm.ptr, i64) -> i64
        %pos = arith.cmpi sgt, %n, %c0 : i64
        %cnt = arith.minsi %n, %c8 : i64
        %ub = arith.select %pos, %cnt, %c0 : i64
        %f = arith.constant false
        %msi = scf.for %i = %c0 to %ub step %c1 iter_args(%acc = %f) -> (i1) : i64 {
          %io = arith.muli %i, %rsz : i64
          %rp = llvm.getelementptr %regs[%io] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %sub = layout.load %rp, @viommu_resv::@subtype : !llvm.ptr -> i64
          %st = layout.load %rp, @viommu_resv::@start : !llvm.ptr -> i64
          %ismsi = arith.cmpi eq, %sub, %c1 : i64
          %doorbell = arith.constant 4276092928 : i64
          %at0 = arith.cmpi eq, %st, %doorbell : i64
          %hit = arith.andi %ismsi, %at0 : i1
          %acc1 = arith.ori %acc, %hit : i1
          scf.yield %acc1 : i1
        }
        %mv = arith.extui %msi : i1 to i64
        %s23 = arith.constant 23 : i64
        %a13 = func.call @t_expect_eq(%a11, %mv, %c1, %s23) : (i64, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %a13, %c0 : i64
        scf.if %ok {
          %m = llvm.mlir.addressof @m_ok : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %a13 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // The translated virtio-rng writes to an IOVA its domain does not map:
  // the device reports VIRTIO_IOMMU_FAULT_R_MAPPING (2) for the rng's
  // endpoint and that address on the event queue, the buffer behind no
  // mapping is untouched, and the rng keeps working.
  func.func @test_viommu_fault() -> i64 attributes {test.cases = "devices,viommu,viommu-rm"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %p = func.call @present() : () -> i1
    %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
    %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %hasdev = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %both = arith.andi %p, %hasdev : i1
    %r = scf.if %both -> (i64) {
      %pci = llvm.call @virtio_pci(%dev) : (!llvm.ptr) -> !llvm.ptr
      %translated = llvm.call @dma_translated(%pci) : (!llvm.ptr) -> i1
      %rr = scf.if %translated -> (i64) {
        %ep = llvm.call @viommu_endpoint(%pci) : (!llvm.ptr) -> i64
        // The first page-aligned IOVA from 64 KiB up that is unused.
        %start = arith.constant 65536 : i64
        %lim = arith.constant 1048576 : i64
        %m1 = arith.constant -1 : i64
        %iova = scf.for %a = %start to %lim step %c4096 iter_args(%acc = %m1) -> (i64) : i64 {
          %used = llvm.call @dma_iova_used(%pci, %a) : (!llvm.ptr, i64) -> i1
          %free = arith.cmpi slt, %acc, %c0 : i64
          %t = arith.constant true
          %nu = arith.xori %used, %t : i1
          %take = arith.andi %free, %nu : i1
          %x = arith.select %take, %a, %acc : i64
          scf.yield %x : i64
        }
        %found = arith.cmpi sge, %iova, %c0 : i64
        %s30 = arith.constant 30 : i64
        %fv = arith.extui %found : i1 to i64
        %a0 = func.call @t_expect_eq(%c0, %fv, %c1, %s30) : (i64, i64, i64, i64) -> i64
        %f0 = llvm.call @viommu_faults() : () -> i64
        %m = llvm.mlir.addressof @m_fault : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %dsgb = layout.size @sg
        %dsg = llvm.alloca %dsgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        layout.store %iova, %dsg, @sg::@addr : i64, !llvm.ptr
        layout.store %c16, %dsg, @sg::@len : i64, !llvm.ptr
        %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
        %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %tmo = arith.constant 300000000 : i64
        %vcd_null = llvm.mlir.zero : !llvm.ptr
        %got = llvm.call @vq_call_dma(%q, %dsg, %c0, %c1, %tmo, %vcd_null, %vcd_null) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %f1 = llvm.call @viommu_faults() : () -> i64
        %more = arith.cmpi ugt, %f1, %f0 : i64
        %mv = arith.extui %more : i1 to i64
        %s31 = arith.constant 31 : i64
        %a1 = func.call @t_expect_eq(%a0, %mv, %c1, %s31) : (i64, i64, i64, i64) -> i64
        %lf = llvm.mlir.addressof @viommu_last_fault : !llvm.ptr
        %reason = layout.load %lf, @viommu_fault_rec::@reason : !llvm.ptr -> i64
        %s32 = arith.constant 32 : i64
        %a2 = func.call @t_expect_eq(%a1, %reason, %c2, %s32) : (i64, i64, i64, i64) -> i64
        %fep = layout.load %lf, @viommu_fault_rec::@endpoint : !llvm.ptr -> i64
        %s33 = arith.constant 33 : i64
        %a3 = func.call @t_expect_eq(%a2, %fep, %ep, %s33) : (i64, i64, i64, i64) -> i64
        %fa = layout.load %lf, @viommu_fault_rec::@address : !llvm.ptr -> i64
        %pm = arith.constant -4096 : i64
        %fpage = arith.andi %fa, %pm : i64
        %s34 = arith.constant 34 : i64
        %a4 = func.call @t_expect_eq(%a3, %fpage, %iova, %s34) : (i64, i64, i64, i64) -> i64
        %got2 = llvm.call @rng_dev_read(%buf, %c16) : (!llvm.ptr, i64) -> i64
        %pos = arith.cmpi sgt, %got2, %c0 : i64
        %pv = arith.extui %pos : i1 to i64
        %s35 = arith.constant 35 : i64
        %a5 = func.call @t_expect_eq(%a4, %pv, %c1, %s35) : (i64, i64, i64, i64) -> i64
        scf.yield %a5 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      %wnone = llvm.mlir.addressof @m_none : !llvm.ptr
      %wrng = llvm.mlir.addressof @skip_norng : !llvm.ptr
      %why = llvm.select %p, %wrng, %wnone : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
