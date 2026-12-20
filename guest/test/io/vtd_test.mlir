// VT-d driver (io/vtd_*.mlir) against QEMU's intel-iommu (verify.sh iommu,
// iommu-fs: intremap=on, split irqchip, every virtio device with
// iommu_platform=on).  Per-device domains, superpage mappings, interrupt
// remapping, a device moved into an empty domain.  Without a DMAR table
// every device test skips with "vtd: none".  Failures print "vtd: BAD step
// N got X".
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global external @rng_dev() : !llvm.ptr
  llvm.mlir.global external @rng_vq() : !llvm.ptr
  llvm.mlir.global external @vtd_last_fault() : !llvm.array<4 x i64>
  llvm.func @vtd_units() -> i64
  llvm.func @vtd_unit_info(i64, i64) -> i64
  llvm.func @vtd_owner(i64) -> i64
  llvm.func @pci_bdf(i64, i64, i64) -> i64
  llvm.func @pci_read32(i64, i64) -> i32
  llvm.func @vtd_rid_domain(i64) -> !llvm.ptr
  llvm.func @vtd_domain_new(i64, !llvm.ptr) -> i64
  llvm.func @vtd_map(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @vtd_unmap(!llvm.ptr, i64, i64) -> i64
  llvm.func @vtd_flush(!llvm.ptr, i64, i64) -> i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @vtd_domain_free(!llvm.ptr) -> i64
  llvm.func @vtd_domain_attach(!llvm.ptr, i64) -> i64
  llvm.func @vtd_domain_detach(!llvm.ptr, i64) -> i64
  llvm.func @vtd_domain_id(!llvm.ptr) -> i64
  llvm.func @vtd_domain_superpages(!llvm.ptr) -> i64
  llvm.func @vtd_translate(i64, i64) -> i64
  llvm.func @vtd_page_size(i64, i64) -> i64
  llvm.func @dma_map(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @dma_unmap(!llvm.ptr, i64, i64) -> i64
  llvm.func @dma_set_strict(!llvm.ptr, i1) -> i64
  llvm.func @vtd_ir_enabled() -> i1
  llvm.func @vtd_irte_alloc(i64) -> i64
  llvm.func @vtd_irte_free(i64, i64) -> i64
  llvm.func @vtd_irte_set(i64, i64, i64, i64, i64) -> i64
  llvm.func @vtd_irte_get(i64, !llvm.ptr) -> i64
  llvm.func @vtd_msi_address(i64) -> i64
  llvm.func @vtd_faults() -> i64
  llvm.func @rng_dev_read(!llvm.ptr, i64) -> i64
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  llvm.func @blk_find(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_vq(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @blk_queue_count(!llvm.ptr) -> i64
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_none("vtd: none\0A\00")
  llvm.mlir.global internal constant @skip_norng("vtd: no rng device\00")
  llvm.mlir.global internal constant @m_got(" got \00")
  llvm.mlir.global internal constant @m_r0test("r0test\00")
  llvm.mlir.global internal constant @m_walks("vtd: 64 KiB map walks \00")
  llvm.mlir.global internal constant @m_lines(" leaf lines \00")
  llvm.mlir.global internal constant @m_unwalks(" unmap walks \00")
  llvm.mlir.global internal constant @m_pair(" ns per 64 KiB map+unmap \00")
  llvm.mlir.global internal @g_probe(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_qi1("vtd: qi 1 task \00")
  llvm.mlir.global internal constant @m_qip(" ns per invalidation, \00")
  llvm.mlir.global internal constant @m_qip2(" tasks \00")
  llvm.mlir.global internal constant @m_qip3(" ns per invalidation (aggregate); \00")
  llvm.mlir.global internal constant @m_qid(" domain flushes requested, \00")
  llvm.mlir.global internal constant @m_qid2(" issued\0A\00")
  llvm.mlir.global internal constant @m_up1("vtd: unit \00")
  llvm.mlir.global internal constant @m_up2(" up in \00")
  llvm.mlir.global internal constant @m_up3(" us; vtd_init brought up \00")
  llvm.mlir.global internal constant @m_up4(" units in \00")
  llvm.mlir.global internal constant @m_up5(" us\0A\00")
  llvm.mlir.global internal constant @m_att1("bench: vtd attach+detach, \00")
  llvm.mlir.global internal constant @m_att2(" domains: 1 task \00")
  llvm.mlir.global internal constant @m_att3(" ns per pair, one task per CPU \00")
  llvm.mlir.global internal constant @m_att4(" ns per pair (aggregate), one rid contended \00")
  llvm.mlir.global internal constant @m_att5(" ns per attempt\0A\00")

  func.func private @expect_true(%acc: i64, %step: i64, %ok: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = arith.extui %ok : i1 to i64
    %r = func.call @t_expect_eq(%acc, %v, %c1, %step) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func private @present() -> i1 {
    %c0 = arith.constant 0 : i64
    %n = llvm.call @vtd_units() : () -> i64
    %p = arith.cmpi ne, %n, %c0 : i64
    return %p : i1
  }

  // Requester id of a PCI record (bdf >> 8).
  func.func private @rid_of(%pci: !llvm.ptr) -> i64 {
    %c8 = arith.constant 8 : i64
    %b = layout.load %pci, @pci::@bdf : !llvm.ptr -> i32
    %bdf = arith.extui %b : i32 to i64
    %r = arith.shrui %bdf, %c8 : i64
    return %r : i64
  }

  // The bound virtio-rng device (null without one).
  func.func private @rng() -> !llvm.ptr {
    %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
    %d = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %d : !llvm.ptr
  }

  // Every unit translates (GSTS.TES, RTPS) in mode 1 or 2 with 3..5 levels
  // and attached functions; QIES when ECAP.QI; with ECAP.IR interrupt
  // remapping is on (GSTS.IRES, IRTPS).
  func.func @test_vtd_enabled() -> i64 attributes {test.cases = "hotplug,iommu,iommu-fs,iommu-tcp,unplug"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %n = llvm.call @vtd_units() : () -> i64
      %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %gsts = llvm.call @vtd_unit_info(%i, %c0) : (i64, i64) -> i64
        %ecap = llvm.call @vtd_unit_info(%i, %c2) : (i64, i64) -> i64
        %mode = llvm.call @vtd_unit_info(%i, %c3) : (i64, i64) -> i64
        %lv = llvm.call @vtd_unit_info(%i, %c4) : (i64, i64) -> i64
        %nf = llvm.call @vtd_unit_info(%i, %c5) : (i64, i64) -> i64
        // TES 31 | RTPS 30
        %te = arith.constant 3221225472 : i64
        %tes = arith.andi %gsts, %te : i64
        %s1 = arith.constant 1 : i64
        %a1 = func.call @t_expect_eq(%acc, %tes, %te, %s1) : (i64, i64, i64, i64) -> i64
        %m1 = arith.cmpi uge, %mode, %c1 : i64
        %m2 = arith.cmpi ule, %mode, %c2 : i64
        %mok = arith.andi %m1, %m2 : i1
        %a2 = func.call @expect_true(%a1, %c2, %mok) : (i64, i64, i1) -> i64
        %l1 = arith.cmpi uge, %lv, %c3 : i64
        %l2 = arith.cmpi ule, %lv, %c5 : i64
        %lok = arith.andi %l1, %l2 : i1
        %a3 = func.call @expect_true(%a2, %c3, %lok) : (i64, i64, i1) -> i64
        %fok = arith.cmpi uge, %nf, %c1 : i64
        %a4 = func.call @expect_true(%a3, %c4, %fok) : (i64, i64, i1) -> i64
        // ECAP.QI -> GSTS.QIES (26)
        %qi = arith.andi %ecap, %c2 : i64
        %hasqi = arith.cmpi ne, %qi, %c0 : i64
        %qies0 = arith.constant 67108864 : i64
        %qies = arith.andi %gsts, %qies0 : i64
        %qon = arith.cmpi ne, %qies, %c0 : i64
        %qmatch = arith.cmpi eq, %hasqi, %qon : i1
        %a5 = func.call @expect_true(%a4, %c5, %qmatch) : (i64, i64, i1) -> i64
        // ECAP.IR -> IRES 25 | IRTPS 24
        %ir = arith.andi %ecap, %c8 : i64
        %hasir = arith.cmpi ne, %ir, %c0 : i64
        %irb = arith.constant 50331648 : i64
        %ires = arith.andi %gsts, %irb : i64
        %want = arith.select %hasir, %irb, %c0 : i64
        %s6 = arith.constant 6 : i64
        %a6 = func.call @t_expect_eq(%a5, %ires, %want, %s6) : (i64, i64, i64, i64) -> i64
        %ire = llvm.call @vtd_ir_enabled() : () -> i1
        %irmatch = arith.cmpi eq, %ire, %hasir : i1
        %s7 = arith.constant 7 : i64
        %a7 = func.call @expect_true(%a6, %s7, %irmatch) : (i64, i64, i1) -> i64
        scf.yield %a7 : i64
      }
      // Out of range unit / counter.
      %bad = llvm.call @vtd_unit_info(%n, %c0) : (i64, i64) -> i64
      %enodev = arith.constant -19 : i64
      %s8 = arith.constant 8 : i64
      %a8 = func.call @t_expect_eq(%res, %bad, %enodev, %s8) : (i64, i64, i64, i64) -> i64
      scf.yield %a8 : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // The rng's ring and r0test disk live in different domains with their
  // own domain ids; a buffer mapped for the rng translates for the rng only
  // and stops translating once unmapped (strict mode); nothing is mapped
  // far above the used IOVAs.
  func.func @test_vtd_domains() -> i64 attributes {test.cases = "hotplug,iommu,iommu-fs,unplug"} {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c13 = arith.constant 13 : i64
    %c40 = arith.constant 40 : i64
    %c4096 = arith.constant 4096 : i64
    %efault = arith.constant -14 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @present() : () -> i1
    %d = func.call @rng() : () -> !llvm.ptr
    %hasd = llvm.icmp "ne" %d, %null : !llvm.ptr
    %both = arith.andi %p, %hasd : i1
    %r = scf.if %both -> (i64) {
      %pci = llvm.call @virtio_pci(%d) : (!llvm.ptr) -> !llvm.ptr
      %rid = func.call @rid_of(%pci) : (!llvm.ptr) -> i64
      %dom = llvm.call @vtd_rid_domain(%rid) : (i64) -> !llvm.ptr
      %hasdom = llvm.icmp "ne" %dom, %null : !llvm.ptr
      %s10 = arith.constant 10 : i64
      %a0 = func.call @expect_true(%c0, %s10, %hasdom) : (i64, i64, i1) -> i64
      // The ring's device address translates to the ring.
      %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
      %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %ring = llvm.call @vq_stat(%q, %c13) : (!llvm.ptr, i64) -> i64
      %dp = llvm.getelementptr %q[%c40] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %desc = llvm.load %dp : !llvm.ptr -> i64
      %tr = llvm.call @vtd_translate(%rid, %ring) : (i64, i64) -> i64
      %s11 = arith.constant 11 : i64
      %a1 = func.call @t_expect_eq(%a0, %tr, %desc, %s11) : (i64, i64, i64, i64) -> i64
      // A buffer mapped for the rng.
      %st = llvm.call @dma_set_strict(%pci, %true) : (!llvm.ptr, i1) -> i64
      %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %ba = llvm.ptrtoint %buf : !llvm.ptr to i64
      %iova = llvm.call @dma_map(%pci, %buf, %c4096, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %mok = arith.cmpi sge, %iova, %c0 : i64
      %s12 = arith.constant 12 : i64
      %a2 = func.call @expect_true(%a1, %s12, %mok) : (i64, i64, i1) -> i64
      %t1 = llvm.call @vtd_translate(%rid, %iova) : (i64, i64) -> i64
      %s13 = arith.constant 13 : i64
      %a3 = func.call @t_expect_eq(%a2, %t1, %ba, %s13) : (i64, i64, i64, i64) -> i64
      // The r0test disk: another domain, another id; the rng's IOVA does
      // not reach the buffer there.
      %tag = llvm.mlir.addressof @m_r0test : !llvm.ptr
      %bd = llvm.call @blk_find(%tag) : (!llvm.ptr) -> !llvm.ptr
      %hasb = llvm.icmp "ne" %bd, %null : !llvm.ptr
      %a4 = scf.if %hasb -> (i64) {
        %vd = llvm.load %bd : !llvm.ptr -> !llvm.ptr
        %bpci = llvm.call @virtio_pci(%vd) : (!llvm.ptr) -> !llvm.ptr
        %brid = func.call @rid_of(%bpci) : (!llvm.ptr) -> i64
        %bdom = llvm.call @vtd_rid_domain(%brid) : (i64) -> !llvm.ptr
        %diff = llvm.icmp "ne" %bdom, %dom : !llvm.ptr
        %bnn = llvm.icmp "ne" %bdom, %null : !llvm.ptr
        %ok0 = arith.andi %diff, %bnn : i1
        %s14 = arith.constant 14 : i64
        %x0 = func.call @expect_true(%a3, %s14, %ok0) : (i64, i64, i1) -> i64
        %ida = llvm.call @vtd_domain_id(%dom) : (!llvm.ptr) -> i64
        %idb = scf.if %bnn -> (i64) {
          %v = llvm.call @vtd_domain_id(%bdom) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %ida : i64
        }
        %idd = arith.cmpi ne, %ida, %idb : i64
        %s15 = arith.constant 15 : i64
        %x1 = func.call @expect_true(%x0, %s15, %idd) : (i64, i64, i1) -> i64
        %tb = llvm.call @vtd_translate(%brid, %iova) : (i64, i64) -> i64
        %other = arith.cmpi ne, %tb, %ba : i64
        %s16 = arith.constant 16 : i64
        %x2 = func.call @expect_true(%x1, %s16, %other) : (i64, i64, i1) -> i64
        scf.yield %x2 : i64
      } else {
        scf.yield %a3 : i64
      }
      %u = llvm.call @dma_unmap(%pci, %iova, %c4096) : (!llvm.ptr, i64, i64) -> i64
      %s17 = arith.constant 17 : i64
      %a5 = func.call @t_expect_eq(%a4, %u, %c0, %s17) : (i64, i64, i64, i64) -> i64
      // The page stays cached after the unmap and goes with its free.
      %t2 = llvm.call @vtd_translate(%rid, %iova) : (i64, i64) -> i64
      %s18 = arith.constant 18 : i64
      %a6 = func.call @t_expect_eq(%a5, %t2, %ba, %s18) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %t2f = llvm.call @vtd_translate(%rid, %iova) : (i64, i64) -> i64
      %s20 = arith.constant 20 : i64
      %a6f = func.call @t_expect_eq(%a6, %t2f, %efault, %s20) : (i64, i64, i64, i64) -> i64
      %far = arith.constant 274877906944 : i64
      %t3 = llvm.call @vtd_translate(%rid, %far) : (i64, i64) -> i64
      %s19 = arith.constant 19 : i64
      %a7 = func.call @t_expect_eq(%a6f, %t3, %efault, %s19) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.call @dma_set_strict(%pci, %false) : (!llvm.ptr, i1) -> i64
      scf.yield %a7 : i64
    } else {
      %wnone = llvm.mlir.addressof @m_none : !llvm.ptr
      %wrng = llvm.mlir.addressof @skip_norng : !llvm.ptr
      %why = llvm.select %p, %wrng, %wnone : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // A naturally aligned 4 MiB heap block is cached at its physical address
  // with 2 MiB leaves when the unit supports them, and the mapping outlives
  // its unmap until the free; a buffer starting 4 KiB into the block (not
  // an allocation start) gets a transient IOVA with the same phase in
  // 2 MiB, so its middle is a 2 MiB leaf too, revoked at its unmap.
  func.func @test_vtd_superpage() -> i64 attributes {test.cases = "hotplug,iommu,iommu-fs,unplug"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %m2 = arith.constant 2097152 : i64
    %m4 = arith.constant 4194304 : i64
    %m3 = arith.constant 4190208 : i64
    %efault = arith.constant -14 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @present() : () -> i1
    %d = func.call @rng() : () -> !llvm.ptr
    %hasd = llvm.icmp "ne" %d, %null : !llvm.ptr
    %both = arith.andi %p, %hasd : i1
    %r = scf.if %both -> (i64) {
      %pci = llvm.call @virtio_pci(%d) : (!llvm.ptr) -> !llvm.ptr
      %rid = func.call @rid_of(%pci) : (!llvm.ptr) -> i64
      %dom = llvm.call @vtd_rid_domain(%rid) : (i64) -> !llvm.ptr
      %sp = llvm.call @vtd_domain_superpages(%dom) : (!llvm.ptr) -> i64
      %s2 = arith.andi %sp, %c1 : i64
      %has2m = arith.cmpi ne, %s2, %c0 : i64
      %want = arith.select %has2m, %m2, %c4096 : i64
      %st = llvm.call @dma_set_strict(%pci, %true) : (!llvm.ptr, i1) -> i64
      %big = llvm.call @alloc_zeroed(%m4) : (i64) -> !llvm.ptr
      %bi = llvm.ptrtoint %big : !llvm.ptr to i64
      %c1x = arith.constant 1 : i64
      %iova = llvm.call @dma_map(%pci, %big, %m4, %c1x) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %s60 = arith.constant 60 : i64
      %a0 = func.call @t_expect_eq(%c0, %iova, %bi, %s60) : (i64, i64, i64, i64) -> i64
      %ps = llvm.call @vtd_page_size(%rid, %iova) : (i64, i64) -> i64
      %s61 = arith.constant 61 : i64
      %a1 = func.call @t_expect_eq(%a0, %ps, %want, %s61) : (i64, i64, i64, i64) -> i64
      %off = arith.constant 3145733 : i64
      %ia = arith.addi %iova, %off : i64
      %pa = arith.addi %bi, %off : i64
      %t = llvm.call @vtd_translate(%rid, %ia) : (i64, i64) -> i64
      %s62 = arith.constant 62 : i64
      %a2 = func.call @t_expect_eq(%a1, %t, %pa, %s62) : (i64, i64, i64, i64) -> i64
      %u = llvm.call @dma_unmap(%pci, %iova, %m4) : (!llvm.ptr, i64, i64) -> i64
      // The block from 4 KiB on (not an allocation start): a transient
      // mapping whose IOVA keeps the phase 4 KiB in 2 MiB, so its middle is
      // one 2 MiB leaf and its first page a 4 KiB one.
      %inner = llvm.getelementptr %big[%c4096] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %iova2 = llvm.call @dma_map(%pci, %inner, %m3, %c1x) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %m2m = arith.constant 2097151 : i64
      %ph2 = arith.andi %iova2, %m2m : i64
      %s64 = arith.constant 64 : i64
      %a4 = func.call @t_expect_eq(%a2, %ph2, %c4096, %s64) : (i64, i64, i64, i64) -> i64
      %mid0 = arith.subi %m2, %c4096 : i64
      %mid = arith.addi %iova2, %mid0 : i64
      %ps2 = llvm.call @vtd_page_size(%rid, %mid) : (i64, i64) -> i64
      %s68 = arith.constant 68 : i64
      %a5 = func.call @t_expect_eq(%a4, %ps2, %want, %s68) : (i64, i64, i64, i64) -> i64
      %ps3 = llvm.call @vtd_page_size(%rid, %iova2) : (i64, i64) -> i64
      %s66 = arith.constant 66 : i64
      %a6 = func.call @t_expect_eq(%a5, %ps3, %c4096, %s66) : (i64, i64, i64, i64) -> i64
      %u2 = llvm.call @dma_unmap(%pci, %iova2, %m3) : (!llvm.ptr, i64, i64) -> i64
      %uu = arith.ori %u, %u2 : i64
      %s67 = arith.constant 67 : i64
      %a7 = func.call @t_expect_eq(%a6, %uu, %c0, %s67) : (i64, i64, i64, i64) -> i64
      %tm = llvm.call @vtd_translate(%rid, %mid) : (i64, i64) -> i64
      %s69 = arith.constant 69 : i64
      %a7b = func.call @t_expect_eq(%a7, %tm, %efault, %s69) : (i64, i64, i64, i64) -> i64
      %t2 = llvm.call @vtd_translate(%rid, %ia) : (i64, i64) -> i64
      %s65 = arith.constant 65 : i64
      %a8 = func.call @t_expect_eq(%a7b, %t2, %pa, %s65) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%big) : (!llvm.ptr) -> ()
      %t3 = llvm.call @vtd_translate(%rid, %ia) : (i64, i64) -> i64
      %s63 = arith.constant 63 : i64
      %a9 = func.call @t_expect_eq(%a8, %t3, %efault, %s63) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.call @dma_set_strict(%pci, %false) : (!llvm.ptr, i1) -> i64
      scf.yield %a9 : i64
    } else {
      %wnone = llvm.mlir.addressof @m_none : !llvm.ptr
      %wrng = llvm.mlir.addressof @skip_norng : !llvm.ptr
      %why = llvm.select %p, %wrng, %wnone : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // Batched leaves (E1): in a fresh domain on the rng's unit a 64 KiB
  // map at a 64 KiB-aligned IOVA walks the tables once and writes its 16
  // leaves back as 2 lines (128 bytes); its unmap walks once too.  Prints
  // the counts and the mean cost of a 64 KiB map + unmap over 256 rounds.
  func.func @test_vtd_map_walks() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c256 = arith.constant 256 : i64
    %k64 = arith.constant 65536 : i64
    %iova = arith.constant 268435456 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @present() : () -> i1
    %d = func.call @rng() : () -> !llvm.ptr
    %hasd = llvm.icmp "ne" %d, %null : !llvm.ptr
    %both = arith.andi %p, %hasd : i1
    %r = scf.if %both -> (i64) {
      %pci = llvm.call @virtio_pci(%d) : (!llvm.ptr) -> !llvm.ptr
      %rid = func.call @rid_of(%pci) : (!llvm.ptr) -> i64
      %unit = llvm.call @vtd_owner(%rid) : (i64) -> i64
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %nd = llvm.call @vtd_domain_new(%rid, %out) : (i64, !llvm.ptr) -> i64
      %s80 = arith.constant 80 : i64
      %a0 = func.call @t_expect_eq(%c0, %nd, %c0, %s80) : (i64, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %nd, %c0 : i64
      %res = scf.if %ok -> (i64) {
        %dom = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %buf = llvm.call @alloc_zeroed(%k64) : (i64) -> !llvm.ptr
        %pa = llvm.ptrtoint %buf : !llvm.ptr to i64
        // Build the tables once, so the measured map writes leaves only.
        %w0m = llvm.call @vtd_map(%dom, %iova, %pa, %k64, %c3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %w0u = llvm.call @vtd_unmap(%dom, %iova, %k64) : (!llvm.ptr, i64, i64) -> i64
        %walk0 = llvm.call @vtd_unit_info(%unit, %c8) : (i64, i64) -> i64
        %line0 = llvm.call @vtd_unit_info(%unit, %c9) : (i64, i64) -> i64
        %m = llvm.call @vtd_map(%dom, %iova, %pa, %k64, %c3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %walk1 = llvm.call @vtd_unit_info(%unit, %c8) : (i64, i64) -> i64
        %line1 = llvm.call @vtd_unit_info(%unit, %c9) : (i64, i64) -> i64
        %u = llvm.call @vtd_unmap(%dom, %iova, %k64) : (!llvm.ptr, i64, i64) -> i64
        %walk2 = llvm.call @vtd_unit_info(%unit, %c8) : (i64, i64) -> i64
        %walks = arith.subi %walk1, %walk0 : i64
        %lines = arith.subi %line1, %line0 : i64
        %uwalks = arith.subi %walk2, %walk1 : i64
        %t0 = llvm.call @monotonic_ns() : () -> i64
        scf.for %i = %c0 to %c256 step %c1 : i64 {
          %mm = llvm.call @vtd_map(%dom, %iova, %pa, %k64, %c3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %uu = llvm.call @vtd_unmap(%dom, %iova, %k64) : (!llvm.ptr, i64, i64) -> i64
        }
        %t1 = llvm.call @monotonic_ns() : () -> i64
        %dt = arith.subi %t1, %t0 : i64
        %per = arith.divui %dt, %c256 : i64
        %mw = llvm.mlir.addressof @m_walks : !llvm.ptr
        llvm.call @puts(%mw) : (!llvm.ptr) -> ()
        llvm.call @putu64(%walks) : (i64) -> ()
        %ml = llvm.mlir.addressof @m_lines : !llvm.ptr
        llvm.call @puts(%ml) : (!llvm.ptr) -> ()
        llvm.call @putu64(%lines) : (i64) -> ()
        %mu = llvm.mlir.addressof @m_unwalks : !llvm.ptr
        llvm.call @puts(%mu) : (!llvm.ptr) -> ()
        llvm.call @putu64(%uwalks) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
        %mp = llvm.mlir.addressof @m_pair : !llvm.ptr
        llvm.call @putu64(%per) : (i64) -> ()
        llvm.call @puts(%mp) : (!llvm.ptr) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
        %s81 = arith.constant 81 : i64
        %b0 = func.call @t_expect_eq(%c0, %w0m, %c0, %s81) : (i64, i64, i64, i64) -> i64
        %s82 = arith.constant 82 : i64
        %b1 = func.call @t_expect_eq(%b0, %m, %c0, %s82) : (i64, i64, i64, i64) -> i64
        %s83 = arith.constant 83 : i64
        %b2 = func.call @t_expect_eq(%b1, %u, %c0, %s83) : (i64, i64, i64, i64) -> i64
        %s84 = arith.constant 84 : i64
        %b3 = func.call @t_expect_eq(%b2, %walks, %c1, %s84) : (i64, i64, i64, i64) -> i64
        %s85 = arith.constant 85 : i64
        %few = arith.cmpi ule, %lines, %c2 : i64
        %b4 = func.call @expect_true(%b3, %s85, %few) : (i64, i64, i1) -> i64
        %s86 = arith.constant 86 : i64
        %b5 = func.call @t_expect_eq(%b4, %uwalks, %c1, %s86) : (i64, i64, i64, i64) -> i64
        %s87 = arith.constant 87 : i64
        %b6 = func.call @t_expect_eq(%b5, %w0u, %c0, %s87) : (i64, i64, i64, i64) -> i64
        %fr = llvm.call @vtd_domain_free(%dom) : (!llvm.ptr) -> i64
        %s88 = arith.constant 88 : i64
        %b7 = func.call @t_expect_eq(%b6, %fr, %c0, %s88) : (i64, i64, i64, i64) -> i64
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %b7 : i64
      } else {
        scf.yield %a0 : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // IRTE layout (§9.10), allocation, remappable MSI address (§5.1.2.2).
  func.func @test_vtd_irte() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %buf = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %b1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    // handle 0x8001: index bits 14..0 at 5, bit 15 at 2, format bit 4
    %h = arith.constant 32769 : i64
    %ma = llvm.call @vtd_msi_address(%h) : (i64) -> i64
    %wantma = arith.constant 4276092980 : i64
    %s20 = arith.constant 20 : i64
    %a0 = func.call @t_expect_eq(%c0, %ma, %wantma, %s20) : (i64, i64, i64, i64) -> i64
    %on = llvm.call @vtd_ir_enabled() : () -> i1
    %r = scf.if %on -> (i64) {
      %i = llvm.call @vtd_irte_alloc(%c2) : (i64) -> i64
      %got = arith.cmpi sge, %i, %c0 : i64
      %s21 = arith.constant 21 : i64
      %a1 = func.call @expect_true(%a0, %s21, %got) : (i64, i64, i1) -> i64
      %rr = scf.if %got -> (i64) {
        // sid 0x1234, APIC 3, vector 0x45, level
        %sid = arith.constant 4660 : i64
        %c3 = arith.constant 3 : i64
        %v45 = arith.constant 69 : i64
        %set = llvm.call @vtd_irte_set(%i, %sid, %c3, %v45, %c2) : (i64, i64, i64, i64, i64) -> i64
        %s22 = arith.constant 22 : i64
        %a2 = func.call @t_expect_eq(%a1, %set, %c0, %s22) : (i64, i64, i64, i64) -> i64
        %g = llvm.call @vtd_irte_get(%i, %buf) : (i64, !llvm.ptr) -> i64
        %lo = llvm.load %buf : !llvm.ptr -> i64
        %hi = llvm.load %b1 : !llvm.ptr -> i64
        // P | TM << 4 | 0x45 << 16 | 3 << 40
        %wlo = arith.constant 3298539405329 : i64
        %s23 = arith.constant 23 : i64
        %a3 = func.call @t_expect_eq(%a2, %lo, %wlo, %s23) : (i64, i64, i64, i64) -> i64
        // SID | SVT 01 << 18
        %whi = arith.constant 266804 : i64
        %s24 = arith.constant 24 : i64
        %a4 = func.call @t_expect_eq(%a3, %hi, %whi, %s24) : (i64, i64, i64, i64) -> i64
        // No source validation, edge, vector 0x50 to APIC 0.
        %i1 = arith.addi %i, %c1 : i64
        %m1 = arith.constant -1 : i64
        %v50 = arith.constant 80 : i64
        %set2 = llvm.call @vtd_irte_set(%i1, %m1, %c0, %v50, %c0) : (i64, i64, i64, i64, i64) -> i64
        %g2 = llvm.call @vtd_irte_get(%i1, %buf) : (i64, !llvm.ptr) -> i64
        %lo2 = llvm.load %buf : !llvm.ptr -> i64
        %hi2 = llvm.load %b1 : !llvm.ptr -> i64
        %wlo2 = arith.constant 5242881 : i64
        %s25 = arith.constant 25 : i64
        %a5 = func.call @t_expect_eq(%a4, %lo2, %wlo2, %s25) : (i64, i64, i64, i64) -> i64
        %s26 = arith.constant 26 : i64
        %a6 = func.call @t_expect_eq(%a5, %hi2, %c0, %s26) : (i64, i64, i64, i64) -> i64
        // Bad vector.
        %c5 = arith.constant 5 : i64
        %bad = llvm.call @vtd_irte_set(%i, %sid, %c3, %c5, %c0) : (i64, i64, i64, i64, i64) -> i64
        %einval = arith.constant -22 : i64
        %s27 = arith.constant 27 : i64
        %a7 = func.call @t_expect_eq(%a6, %bad, %einval, %s27) : (i64, i64, i64, i64) -> i64
        %fr = llvm.call @vtd_irte_free(%i, %c2) : (i64, i64) -> i64
        %s28 = arith.constant 28 : i64
        %a8 = func.call @t_expect_eq(%a7, %fr, %c0, %s28) : (i64, i64, i64, i64) -> i64
        %gone = llvm.call @vtd_irte_get(%i, %buf) : (i64, !llvm.ptr) -> i64
        %s29 = arith.constant 29 : i64
        %a9 = func.call @t_expect_eq(%a8, %gone, %einval, %s29) : (i64, i64, i64, i64) -> i64
        %zero = llvm.call @vtd_irte_alloc(%c0) : (i64) -> i64
        %s30 = arith.constant 30 : i64
        %a10 = func.call @t_expect_eq(%a9, %zero, %einval, %s30) : (i64, i64, i64, i64) -> i64
        %ga = arith.cmpi eq, %g, %c0 : i64
        %gb = arith.cmpi eq, %g2, %c0 : i64
        %gs = arith.cmpi eq, %set2, %c0 : i64
        %g0 = arith.andi %ga, %gb : i1
        %gall = arith.andi %g0, %gs : i1
        %s31 = arith.constant 31 : i64
        %a11 = func.call @expect_true(%a10, %s31, %gall) : (i64, i64, i1) -> i64
        scf.yield %a11 : i64
      } else {
        scf.yield %a1 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %a0 : i64
    }
    return %r : i64
  }

  // Interrupts of queue q arrive through its remapped MSI-X entry: the
  // function's IRTE for the queue's table entry is present with the
  // queue's vector and the function's source id, and the table entry
  // holds the remappable address of that IRTE.
  func.func private @check_msix(%acc: i64, %step: i64, %pci: !llvm.ptr, %q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %c65535 = arith.constant 65535 : i64
    %on = llvm.call @vtd_ir_enabled() : () -> i1
    %r = scf.if %on -> (i64) {
      %c11 = arith.constant 11 : i64
      %entry = llvm.call @vq_stat(%q, %c11) : (!llvm.ptr, i64) -> i64
      %b1 = layout.load %pci, @pci::@irte_base : !llvm.ptr -> i64
      %base = arith.subi %b1, %c1 : i64
      %idx = arith.addi %base, %entry : i64
      %buf = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      %g = llvm.call @vtd_irte_get(%idx, %buf) : (i64, !llvm.ptr) -> i64
      %lo = llvm.load %buf : !llvm.ptr -> i64
      %b8 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %hi = llvm.load %b8 : !llvm.ptr -> i64
      %vec = llvm.call @vq_stat(%q, %c10) : (!llvm.ptr, i64) -> i64
      %v0 = arith.shrui %lo, %c16 : i64
      %v = arith.andi %v0, %c255 : i64
      %p = arith.andi %lo, %c1 : i64
      %sid = arith.andi %hi, %c65535 : i64
      %rid = func.call @rid_of(%pci) : (!llvm.ptr) -> i64
      %tab = layout.load %pci, @pci::@msix_table : !llvm.ptr -> i64
      %esz = layout.size @msix_entry
      %eo = arith.muli %entry, %esz : i64
      %ea = arith.addi %tab, %eo : i64
      %eptr = llvm.inttoptr %ea : i64 to !llvm.ptr
      %alo = layout.addr %eptr, @msix_entry::@addr_lo : !llvm.ptr
      %addr32 = native.mmio_load %alo : i32
      %addr = arith.extui %addr32 : i32 to i64
      %want = llvm.call @vtd_msi_address(%idx) : (i64) -> i64
      %k0 = arith.cmpi eq, %g, %c0 : i64
      %k1 = arith.cmpi ne, %p, %c0 : i64
      %k2 = arith.cmpi eq, %v, %vec : i64
      %k3 = arith.cmpi eq, %sid, %rid : i64
      %k4 = arith.cmpi eq, %addr, %want : i64
      %k5 = arith.cmpi sge, %entry, %c0 : i64
      %j0 = arith.andi %k0, %k1 : i1
      %j1 = arith.andi %k2, %k3 : i1
      %j2 = arith.andi %k4, %k5 : i1
      %j3 = arith.andi %j0, %j1 : i1
      %all = arith.andi %j3, %j2 : i1
      %x = func.call @expect_true(%acc, %step, %all) : (i64, i64, i1) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %acc : i64
    }
    return %r : i64
  }

  // virtio-rng and virtio-blk (r0test) with VIRTIO_F_ACCESS_PLATFORM
  // complete DMA through the identity domain and their completions arrive
  // as remapped MSI-X interrupts.
  func.func @test_vtd_dma_irq() -> i64 attributes {test.cases = "hotplug,iommu,iommu-fs,iommu-tcp,unplug"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c4096 = arith.constant 4096 : i64
    %ap = arith.constant 8589934592 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %nf0 = llvm.call @vtd_faults() : () -> i64
      %d = func.call @rng() : () -> !llvm.ptr
      %hasd = llvm.icmp "ne" %d, %null : !llvm.ptr
      %a5 = scf.if %hasd -> (i64) {
        %f = llvm.call @virtio_features(%d) : (!llvm.ptr) -> i64
        %fa = arith.andi %f, %ap : i64
        %s40 = arith.constant 40 : i64
        %a0 = func.call @t_expect_eq(%c0, %fa, %ap, %s40) : (i64, i64, i64, i64) -> i64
        %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
        %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %i0 = llvm.call @vq_stat(%q, %c1) : (!llvm.ptr, i64) -> i64
        %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
        %got = llvm.call @rng_dev_read(%buf, %c32) : (!llvm.ptr, i64) -> i64
        %pos = arith.cmpi sgt, %got, %c0 : i64
        %s41 = arith.constant 41 : i64
        %a1 = func.call @expect_true(%a0, %s41, %pos) : (i64, i64, i1) -> i64
        %i1 = llvm.call @vq_stat(%q, %c1) : (!llvm.ptr, i64) -> i64
        %more = arith.cmpi ugt, %i1, %i0 : i64
        %s42 = arith.constant 42 : i64
        %a2 = func.call @expect_true(%a1, %s42, %more) : (i64, i64, i1) -> i64
        %pci = llvm.call @virtio_pci(%d) : (!llvm.ptr) -> !llvm.ptr
        %s43 = arith.constant 43 : i64
        %a3 = func.call @check_msix(%a2, %s43, %pci, %q) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %a3 : i64
      } else {
        scf.yield %c0 : i64
      }
      %tag = llvm.mlir.addressof @m_r0test : !llvm.ptr
      %bd = llvm.call @blk_find(%tag) : (!llvm.ptr) -> !llvm.ptr
      %hasb = llvm.icmp "ne" %bd, %null : !llvm.ptr
      %a9 = scf.if %hasb -> (i64) {
        %vd = llvm.load %bd : !llvm.ptr -> !llvm.ptr
        %f = llvm.call @virtio_features(%vd) : (!llvm.ptr) -> i64
        %fa = arith.andi %f, %ap : i64
        %s44 = arith.constant 44 : i64
        %a6 = func.call @t_expect_eq(%a5, %fa, %ap, %s44) : (i64, i64, i64, i64) -> i64
        %nq = llvm.call @blk_queue_count(%bd) : (!llvm.ptr) -> i64
        %irq0 = scf.for %k = %c0 to %nq step %c1 iter_args(%s = %c0) -> (i64) : i64 {
          %q = llvm.call @blk_vq(%bd, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %n = llvm.call @vq_stat(%q, %c1) : (!llvm.ptr, i64) -> i64
          %s2 = arith.addi %s, %n : i64
          scf.yield %s2 : i64
        }
        %page = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
        %rd = llvm.call @blk_dev_rw(%bd, %c0, %c0, %page, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        llvm.call @free(%page) : (!llvm.ptr) -> ()
        %s45 = arith.constant 45 : i64
        %a7 = func.call @t_expect_eq(%a6, %rd, %c4096, %s45) : (i64, i64, i64, i64) -> i64
        %irq1 = scf.for %k = %c0 to %nq step %c1 iter_args(%s = %c0) -> (i64) : i64 {
          %q = llvm.call @blk_vq(%bd, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          %n = llvm.call @vq_stat(%q, %c1) : (!llvm.ptr, i64) -> i64
          %s2 = arith.addi %s, %n : i64
          scf.yield %s2 : i64
        }
        %moreb = arith.cmpi ugt, %irq1, %irq0 : i64
        %s46 = arith.constant 46 : i64
        %a8 = func.call @expect_true(%a7, %s46, %moreb) : (i64, i64, i1) -> i64
        %q0 = llvm.call @blk_vq(%bd, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
        %bpci = llvm.call @virtio_pci(%vd) : (!llvm.ptr) -> !llvm.ptr
        %s47 = arith.constant 47 : i64
        %a8b = func.call @check_msix(%a8, %s47, %bpci, %q0) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %a8b : i64
      } else {
        scf.yield %a5 : i64
      }
      %nf = llvm.call @vtd_faults() : () -> i64
      %s48 = arith.constant 48 : i64
      %a10 = func.call @t_expect_eq(%a9, %nf, %nf0, %s48) : (i64, i64, i64, i64) -> i64
      scf.yield %a10 : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // The rng is moved into a fresh, empty domain: its DMA (even the ring)
  // faults with a primary fault record naming its requester id, the
  // request times out and the transport resets the device; back in its own
  // domain the device works again, no further fault appears, and the empty
  // domain is freed.
  func.func @test_vtd_fault() -> i64 attributes {test.cases = "hotplug,iommu,iommu-fs,unplug"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %ap = arith.constant 8589934592 : i64
    %efault = arith.constant -14 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @present() : () -> i1
    %d = func.call @rng() : () -> !llvm.ptr
    %hasd = llvm.icmp "ne" %d, %null : !llvm.ptr
    %both = arith.andi %p, %hasd : i1
    %r = scf.if %both -> (i64) {
      %f = llvm.call @virtio_features(%d) : (!llvm.ptr) -> i64
      %fa = arith.andi %f, %ap : i64
      %translated = arith.cmpi ne, %fa, %c0 : i64
      %rr = scf.if %translated -> (i64) {
        %pci = llvm.call @virtio_pci(%d) : (!llvm.ptr) -> !llvm.ptr
        %rid = func.call @rid_of(%pci) : (!llvm.ptr) -> i64
        %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
        %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
        %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %ring = llvm.call @vq_stat(%q, %c13) : (!llvm.ptr, i64) -> i64
        %dp = llvm.getelementptr %q[%c40] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %desc = llvm.load %dp : !llvm.ptr -> i64
        %dom = llvm.call @vtd_rid_domain(%rid) : (i64) -> !llvm.ptr
        %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        %nd = llvm.call @vtd_domain_new(%rid, %out) : (i64, !llvm.ptr) -> i64
        %s50 = arith.constant 50 : i64
        %a0 = func.call @t_expect_eq(%c0, %nd, %c0, %s50) : (i64, i64, i64, i64) -> i64
        %empty = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %f0 = llvm.call @vtd_faults() : () -> i64
        %de = llvm.call @vtd_domain_detach(%dom, %rid) : (!llvm.ptr, i64) -> i64
        %at = llvm.call @vtd_domain_attach(%empty, %rid) : (!llvm.ptr, i64) -> i64
        %mv = arith.ori %de, %at : i64
        %s51 = arith.constant 51 : i64
        %a1 = func.call @t_expect_eq(%a0, %mv, %c0, %s51) : (i64, i64, i64, i64) -> i64
        %t0 = llvm.call @vtd_translate(%rid, %ring) : (i64, i64) -> i64
        %s52 = arith.constant 52 : i64
        %a2 = func.call @t_expect_eq(%a1, %t0, %efault, %s52) : (i64, i64, i64, i64) -> i64
        %got = llvm.call @rng_dev_read(%buf, %c16) : (!llvm.ptr, i64) -> i64
        %neg = arith.cmpi slt, %got, %c0 : i64
        %s53 = arith.constant 53 : i64
        %a3 = func.call @expect_true(%a2, %s53, %neg) : (i64, i64, i1) -> i64
        %f1 = llvm.call @vtd_faults() : () -> i64
        %more = arith.cmpi ugt, %f1, %f0 : i64
        %s54 = arith.constant 54 : i64
        %a4 = func.call @expect_true(%a3, %s54, %more) : (i64, i64, i1) -> i64
        %lf = llvm.mlir.addressof @vtd_last_fault : !llvm.ptr
        %reason = llvm.load %lf : !llvm.ptr -> i64
        %rsn = arith.cmpi ne, %reason, %c0 : i64
        %s55 = arith.constant 55 : i64
        %a5 = func.call @expect_true(%a4, %s55, %rsn) : (i64, i64, i1) -> i64
        %lsp = llvm.getelementptr %lf[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %sid = llvm.load %lsp : !llvm.ptr -> i64
        %s56 = arith.constant 56 : i64
        %a6 = func.call @t_expect_eq(%a5, %sid, %rid, %s56) : (i64, i64, i64, i64) -> i64
        %de2 = llvm.call @vtd_domain_detach(%empty, %rid) : (!llvm.ptr, i64) -> i64
        %at2 = llvm.call @vtd_domain_attach(%dom, %rid) : (!llvm.ptr, i64) -> i64
        %mv2 = arith.ori %de2, %at2 : i64
        %s57 = arith.constant 57 : i64
        %a7 = func.call @t_expect_eq(%a6, %mv2, %c0, %s57) : (i64, i64, i64, i64) -> i64
        %fr = llvm.call @vtd_domain_free(%empty) : (!llvm.ptr) -> i64
        %s58 = arith.constant 58 : i64
        %a8 = func.call @t_expect_eq(%a7, %fr, %c0, %s58) : (i64, i64, i64, i64) -> i64
        // Faults the device raised while moved (its reset included) are
        // in; none may follow.
        %f1b = llvm.call @vtd_faults() : () -> i64
        %t1 = llvm.call @vtd_translate(%rid, %ring) : (i64, i64) -> i64
        %s59 = arith.constant 59 : i64
        %a9 = func.call @t_expect_eq(%a8, %t1, %desc, %s59) : (i64, i64, i64, i64) -> i64
        %got2 = llvm.call @rng_dev_read(%buf, %c16) : (!llvm.ptr, i64) -> i64
        %pos = arith.cmpi sgt, %got2, %c0 : i64
        %s69 = arith.constant 69 : i64
        %a10 = func.call @expect_true(%a9, %s69, %pos) : (i64, i64, i1) -> i64
        %f2 = llvm.call @vtd_faults() : () -> i64
        %s70 = arith.constant 70 : i64
        %a11 = func.call @t_expect_eq(%a10, %f2, %f1b, %s70) : (i64, i64, i64, i64) -> i64
        scf.yield %a11 : i64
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

  // One invalidation worker: arg = {domain, rounds, mode (0 page-selective
  // of its own page, 1 domain-wide), failures (atomic), index}.
  func.func private @qi_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %base = arith.constant 268435456 : i64
    %dp = llvm.getelementptr %arg[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %kp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %mp = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %fp = llvm.getelementptr %arg[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %ip = llvm.getelementptr %arg[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %di = llvm.load %dp : !llvm.ptr -> i64
    %dom = llvm.inttoptr %di : i64 to !llvm.ptr
    %k = llvm.load %kp : !llvm.ptr -> i64
    %mode = llvm.load %mp : !llvm.ptr -> i64
    %ix = llvm.load %ip : !llvm.ptr -> i64
    %off = arith.shli %ix, %c12 : i64
    %page = arith.addi %base, %off : i64
    %whole = arith.cmpi ne, %mode, %c0 : i64
    %len = arith.select %whole, %c0, %c4096 : i64
    %bad = scf.for %i = %c0 to %k step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %r = llvm.call @vtd_flush(%dom, %page, %len) : (!llvm.ptr, i64, i64) -> i64
      %f = arith.cmpi ne, %r, %c0 : i64
      %inc = arith.extui %f : i1 to i64
      %n1 = arith.addi %n, %inc : i64
      scf.yield %n1 : i64
    }
    %o = llvm.atomicrmw add %fp, %bad seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
    return %c0 : i64
  }

  // P workers (one per CPU, P = min(CPUs, 8)) running mode `mode` for k
  // rounds each; failures, and the elapsed ns in *ns.
  func.func private @qi_run(%dom: !llvm.ptr, %p: i64, %k: i64, %mode: i64, %ns: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %args = llvm.alloca %c40 x i64 : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    %di = llvm.ptrtoint %dom : !llvm.ptr to i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %p step %c1 : i64 {
      %b = arith.muli %i, %c5 : i64
      %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %a3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %a4 = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %di, %a : i64, !llvm.ptr
      llvm.store %k, %a1 : i64, !llvm.ptr
      llvm.store %mode, %a2 : i64, !llvm.ptr
      llvm.store %c0, %a3 : i64, !llvm.ptr
      llvm.store %i, %a4 : i64, !llvm.ptr
      %t = work.spawn @qi_worker(%a) io on %i
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %f = scf.for %i = %c0 to %p step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
      %b = arith.muli %i, %c5 : i64
      %c3 = arith.constant 3 : i64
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

  // Concurrent queued invalidation (io/vtd_inv.mlir) on a fresh domain of
  // the rng's unit: one task, then P = min(CPUs, 8) tasks on their own
  // CPUs issuing page-selective invalidations (the queue lock is not held
  // while a submitter waits), then P tasks issuing domain-wide flushes
  // (coalesced by flush generation).  Every invalidation succeeds, the
  // domain flushes issued never exceed those requested and issued plus
  // joined cover them; the times per invalidation are printed.
  func.func @test_vtd_qi_parallel() -> i64 attributes {test.cases = "iommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %k = arith.constant 1000 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %p0 = func.call @present() : () -> i1
    %d = func.call @rng() : () -> !llvm.ptr
    %hasd = llvm.icmp "ne" %d, %null : !llvm.ptr
    %both = arith.andi %p0, %hasd : i1
    %r = scf.if %both -> (i64) {
      %pci = llvm.call @virtio_pci(%d) : (!llvm.ptr) -> !llvm.ptr
      %rid = func.call @rid_of(%pci) : (!llvm.ptr) -> i64
      %unit = llvm.call @vtd_owner(%rid) : (i64) -> i64
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %nd = llvm.call @vtd_domain_new(%rid, %out) : (i64, !llvm.ptr) -> i64
      %a0 = func.call @t_expect_eq(%c0, %nd, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %nd, %c0 : i64
      %res = scf.if %ok -> (i64) {
        %dom = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
        %ncpu = llvm.load %gc : !llvm.ptr -> i64
        %p = arith.minui %ncpu, %c8 : i64
        %ns = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %pk = arith.muli %p, %k : i64
        // Serial reference: one task, P x k page-selective invalidations.
        %f1 = func.call @qi_run(%dom, %c1, %pk, %c0, %ns) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %ns1 = llvm.load %ns : !llvm.ptr -> i64
        %a1 = func.call @t_expect_eq(%a0, %f1, %c0, %c2) : (i64, i64, i64, i64) -> i64
        %fp = func.call @qi_run(%dom, %p, %k, %c0, %ns) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %nsp = llvm.load %ns : !llvm.ptr -> i64
        %c3 = arith.constant 3 : i64
        %a2 = func.call @t_expect_eq(%a1, %fp, %c0, %c3) : (i64, i64, i64, i64) -> i64
        %per1 = arith.divui %ns1, %pk : i64
        %perp = arith.divui %nsp, %pk : i64
        // Domain-wide flushes from P tasks at once.
        %is0 = llvm.call @vtd_unit_info(%unit, %c10) : (i64, i64) -> i64
        %jn0 = llvm.call @vtd_unit_info(%unit, %c11) : (i64, i64) -> i64
        %fd = func.call @qi_run(%dom, %p, %k, %c1, %ns) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %is1 = llvm.call @vtd_unit_info(%unit, %c10) : (i64, i64) -> i64
        %jn1 = llvm.call @vtd_unit_info(%unit, %c11) : (i64, i64) -> i64
        %c4 = arith.constant 4 : i64
        %a3 = func.call @t_expect_eq(%a2, %fd, %c0, %c4) : (i64, i64, i64, i64) -> i64
        %issued = arith.subi %is1, %is0 : i64
        %joined = arith.subi %jn1, %jn0 : i64
        %cover = arith.addi %issued, %joined : i64
        %c5 = arith.constant 5 : i64
        %covers = arith.cmpi uge, %cover, %pk : i64
        %a4 = func.call @expect_true(%a3, %c5, %covers) : (i64, i64, i1) -> i64
        %fr = llvm.call @vtd_domain_free(%dom) : (!llvm.ptr) -> i64
        %c6 = arith.constant 6 : i64
        %a5 = func.call @t_expect_eq(%a4, %fr, %c0, %c6) : (i64, i64, i64, i64) -> i64
        %m1 = llvm.mlir.addressof @m_qi1 : !llvm.ptr
        llvm.call @puts(%m1) : (!llvm.ptr) -> ()
        llvm.call @putu64(%per1) : (i64) -> ()
        %m2 = llvm.mlir.addressof @m_qip : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        llvm.call @putu64(%p) : (i64) -> ()
        %m3 = llvm.mlir.addressof @m_qip2 : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        llvm.call @putu64(%perp) : (i64) -> ()
        %m4 = llvm.mlir.addressof @m_qip3 : !llvm.ptr
        llvm.call @puts(%m4) : (!llvm.ptr) -> ()
        llvm.call @putu64(%pk) : (i64) -> ()
        %m5 = llvm.mlir.addressof @m_qid : !llvm.ptr
        llvm.call @puts(%m5) : (!llvm.ptr) -> ()
        llvm.call @putu64(%issued) : (i64) -> ()
        %m6 = llvm.mlir.addressof @m_qid2 : !llvm.ptr
        llvm.call @puts(%m6) : (!llvm.ptr) -> ()
        scf.yield %a5 : i64
      } else {
        scf.yield %a0 : i64
      }
      scf.yield %res : i64
    } else {
      %wnone = llvm.mlir.addressof @m_none : !llvm.ptr
      %wrng = llvm.mlir.addressof @skip_norng : !llvm.ptr
      %why = llvm.select %p0, %wrng, %wnone : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // vtd_init brings the units up concurrently (one work.group child per
  // unit): each unit records its bring-up time, no longer than vtd_init's
  // wall time for all of them; the times are printed (the parallel gain
  // is the sum of the units' times over the wall time).
  func.func @test_vtd_init_parallel() -> i64 attributes {test.cases = "iommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %k1000 = arith.constant 1000 : i64
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %n = llvm.call @vtd_units() : () -> i64
      %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0, %sum = %c0) -> (i64, i64) : i64 {
        %up = llvm.call @vtd_unit_info(%i, %c12) : (i64, i64) -> i64
        %all = llvm.call @vtd_unit_info(%i, %c13) : (i64, i64) -> i64
        %pos = arith.cmpi ugt, %up, %c0 : i64
        %le = arith.cmpi ule, %up, %all : i64
        %ok = arith.andi %pos, %le : i1
        %s = arith.addi %i, %c1 : i64
        %a = func.call @expect_true(%acc, %s, %ok) : (i64, i64, i1) -> i64
        %m1 = llvm.mlir.addressof @m_up1 : !llvm.ptr
        llvm.call @puts(%m1) : (!llvm.ptr) -> ()
        llvm.call @putu64(%i) : (i64) -> ()
        %m2 = llvm.mlir.addressof @m_up2 : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        %us = arith.divui %up, %k1000 : i64
        llvm.call @putu64(%us) : (i64) -> ()
        %m3 = llvm.mlir.addressof @m_up3 : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        llvm.call @putu64(%n) : (i64) -> ()
        %m4 = llvm.mlir.addressof @m_up4 : !llvm.ptr
        llvm.call @puts(%m4) : (!llvm.ptr) -> ()
        %aus = arith.divui %all, %k1000 : i64
        llvm.call @putu64(%aus) : (i64) -> ()
        %m5 = llvm.mlir.addressof @m_up5 : !llvm.ptr
        llvm.call @puts(%m5) : (!llvm.ptr) -> ()
        %sum1 = arith.addi %sum, %up : i64
        scf.yield %a, %sum1 : i64, i64
      }
      scf.yield %res#0 : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // Requester ids of function 0 of up to 8 bus-0 devices (not the LPC at
  // 00:1f) that answer config reads, are in a VT-d unit's scope and have
  // no domain attached, into out[]; how many.
  func.func private @idle_rids(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c31 = arith.constant 31 : i64
    %ffff = arith.constant 65535 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = scf.for %dev = %c0 to %c31 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %room = arith.cmpi ult, %k, %c8 : i64
      %k1 = scf.if %room -> (i64) {
        %bdf = llvm.call @pci_bdf(%c0, %dev, %c0) : (i64, i64, i64) -> i64
        %id32 = llvm.call @pci_read32(%bdf, %c0) : (i64, i64) -> i32
        %id = arith.extui %id32 : i32 to i64
        %vid = arith.andi %id, %ffff : i64
        %present = arith.cmpi ne, %vid, %ffff : i64
        %rid = arith.shrui %bdf, %c8 : i64
        %own = llvm.call @vtd_owner(%rid) : (i64) -> i64
        %scoped = arith.cmpi sge, %own, %c0 : i64
        %d = llvm.call @vtd_rid_domain(%rid) : (i64) -> !llvm.ptr
        %idle = llvm.icmp "eq" %d, %null : !llvm.ptr
        %t0 = arith.andi %present, %scoped : i1
        %t1 = arith.andi %t0, %idle : i1
        %take = scf.if %t1 -> (i64) {
          %p = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %rid, %p : i64, !llvm.ptr
          scf.yield %c1 : i64
        } else {
          scf.yield %c0 : i64
        }
        %kk = arith.addi %k, %take : i64
        scf.yield %kk : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %k1 : i64
    }
    return %n : i64
  }

  // Attach worker: arg {domain, rid, rounds, failures}: `rounds` times
  // attach the domain to rid, check vtd_rid_domain answers it, detach;
  // with arg[4] = 1 (contended) an -EBUSY attach is a lost race, not a
  // failure.  Failures are added to arg[3].
  func.func private @att_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %dp = llvm.getelementptr %arg[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %rp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %kp = llvm.getelementptr %arg[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %fp = llvm.getelementptr %arg[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %cp = llvm.getelementptr %arg[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %di = llvm.load %dp : !llvm.ptr -> i64
    %dom = llvm.inttoptr %di : i64 to !llvm.ptr
    %rid = llvm.load %rp : !llvm.ptr -> i64
    %k = llvm.load %kp : !llvm.ptr -> i64
    %cv = llvm.load %cp : !llvm.ptr -> i64
    %contended = arith.cmpi ne, %cv, %c0 : i64
    %bad = scf.for %i = %c0 to %k step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %a = llvm.call @vtd_domain_attach(%dom, %rid) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %a, %c0 : i64
      %f = scf.if %ok -> (i64) {
        %seen = llvm.call @vtd_rid_domain(%rid) : (i64) -> !llvm.ptr
        %same = llvm.icmp "eq" %seen, %dom : !llvm.ptr
        %d = llvm.call @vtd_domain_detach(%dom, %rid) : (!llvm.ptr, i64) -> i64
        %dok = arith.cmpi eq, %d, %c0 : i64
        %good = arith.andi %same, %dok : i1
        %x = arith.select %good, %c0, %c1 : i64
        scf.yield %x : i64
      } else {
        %busy = arith.cmpi eq, %a, %ebusy : i64
        %lost = arith.andi %busy, %contended : i1
        %x = arith.select %lost, %c0, %c1 : i64
        scf.yield %x : i64
      }
      %n1 = arith.addi %n, %f : i64
      scf.yield %n1 : i64
    }
    %o = llvm.atomicrmw add %fp, %bad seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
    return %c0 : i64
  }

  // P attach workers over args[5 i ..] (one task per CPU when spread,
  // else one after another in this task); elapsed ns.
  func.func private @att_run(%args: !llvm.ptr, %p: i64, %spread: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.if %spread {
      scf.for %i = %c0 to %p step %c1 : i64 {
        %b = arith.muli %i, %c5 : i64
        %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %t = work.spawn @att_worker(%a) io on %i
        %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
      }
      scf.for %i = %c0 to %p step %c1 : i64 {
        %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %r = work.join %t
      }
    } else {
      scf.for %i = %c0 to %p step %c1 : i64 {
        %b = arith.muli %i, %c5 : i64
        %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r = func.call @att_worker(%a) : (!llvm.ptr) -> i64
      }
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    return %dt : i64
  }

  // vtd_domain_attach / detach (io/vtd_pt.mlir) without a global lock: P
  // = min(CPUs, 8, idle) domains on idle requester ids (bus-0 functions in
  // a unit's scope with nothing attached), each attached, looked up and detached 64
  // times, first by one task (the serial reference), then by P tasks on
  // their own CPUs; every operation succeeds and the times are printed
  // ("bench: vtd attach+detach").  Then the P domains race for one rid:
  // every attach either wins (the lookup answers the winner and its
  // detach succeeds) or loses with -EBUSY.  Afterwards no rid is attached
  // and the unit's attached count is back where it started.
  func.func @test_vtd_attach_parallel() -> i64 attributes {test.cases = "iommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %k = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %false = arith.constant false
    %pr = func.call @present() : () -> i1
    // Function 0 of bus-0 devices VT-d translates and nothing is attached
    // to (the iommu case's pci-testdev functions: no driver binds them).
    %rids = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %nfree = func.call @idle_rids(%rids) : (!llvm.ptr) -> i64
    %rbase = llvm.load %rids : !llvm.ptr -> i64
    %two = arith.cmpi uge, %nfree, %c2 : i64
    %go = arith.andi %pr, %two : i1
    %r = scf.if %go -> (i64) {
      %unit = llvm.call @vtd_owner(%rbase) : (i64) -> i64
      %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %ncpu = llvm.load %gc : !llvm.ptr -> i64
      %p0 = arith.minui %ncpu, %c8 : i64
      %p = arith.minui %p0, %nfree : i64
      %c40 = arith.constant 40 : i64
      %args = llvm.alloca %c40 x i64 : (i64) -> !llvm.ptr
      %rids0 = llvm.call @vtd_unit_info(%unit, %c5) : (i64, i64) -> i64
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %made = scf.for %i = %c0 to %p step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
        %rp1 = llvm.getelementptr %rids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %rid = llvm.load %rp1 : !llvm.ptr -> i64
        %nd = llvm.call @vtd_domain_new(%rid, %out) : (i64, !llvm.ptr) -> i64
        %dom = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %ok = arith.cmpi eq, %nd, %c0 : i64
        %dv = llvm.ptrtoint %dom : !llvm.ptr to i64
        %dv1 = arith.select %ok, %dv, %c0 : i64
        %b = arith.muli %i, %c5 : i64
        %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %a3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
        %a4 = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %dv1, %a : i64, !llvm.ptr
        llvm.store %rid, %a1 : i64, !llvm.ptr
        llvm.store %k, %a2 : i64, !llvm.ptr
        llvm.store %c0, %a3 : i64, !llvm.ptr
        llvm.store %c0, %a4 : i64, !llvm.ptr
        %x = arith.select %ok, %c0, %c1 : i64
        %bad1 = arith.addi %bad, %x : i64
        scf.yield %bad1 : i64
      }
      %acc0 = func.call @t_expect_eq(%c0, %made, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %allmade = arith.cmpi eq, %made, %c0 : i64
      %res = scf.if %allmade -> (i64) {
        // Serial reference, then P tasks.
        %ns1 = func.call @att_run(%args, %p, %false) : (!llvm.ptr, i64, i1) -> i64
        %nsp = func.call @att_run(%args, %p, %true) : (!llvm.ptr, i64, i1) -> i64
        %f = scf.for %i = %c0 to %p step %c1 iter_args(%s = %c0) -> (i64) : i64 {
          %b = arith.muli %i, %c5 : i64
          %b3 = arith.addi %b, %c3 : i64
          %fp = llvm.getelementptr %args[%b3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %x = llvm.load %fp : !llvm.ptr -> i64
          llvm.store %c0, %fp : i64, !llvm.ptr
          // Contended round: every worker on the first rid.
          %b1 = arith.addi %b, %c1 : i64
          %rp = llvm.getelementptr %args[%b1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %rbase, %rp : i64, !llvm.ptr
          %b4 = arith.addi %b, %c4 : i64
          %cp = llvm.getelementptr %args[%b4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %c1, %cp : i64, !llvm.ptr
          %s1 = arith.addi %s, %x : i64
          scf.yield %s1 : i64
        }
        %a1 = func.call @t_expect_eq(%acc0, %f, %c0, %c2) : (i64, i64, i64, i64) -> i64
        %nsr = func.call @att_run(%args, %p, %true) : (!llvm.ptr, i64, i1) -> i64
        %fr = scf.for %i = %c0 to %p step %c1 iter_args(%s = %c0) -> (i64) : i64 {
          %b = arith.muli %i, %c5 : i64
          %b3 = arith.addi %b, %c3 : i64
          %fp = llvm.getelementptr %args[%b3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %x = llvm.load %fp : !llvm.ptr -> i64
          %s1 = arith.addi %s, %x : i64
          scf.yield %s1 : i64
        }
        %a2 = func.call @t_expect_eq(%a1, %fr, %c0, %c3) : (i64, i64, i64, i64) -> i64
        %left = scf.for %i = %c0 to %p step %c1 iter_args(%s = %c0) -> (i64) : i64 {
          %rp2 = llvm.getelementptr %rids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %rid = llvm.load %rp2 : !llvm.ptr -> i64
          %d = llvm.call @vtd_rid_domain(%rid) : (i64) -> !llvm.ptr
          %some = llvm.icmp "ne" %d, %null : !llvm.ptr
          %x = arith.extui %some : i1 to i64
          %s1 = arith.addi %s, %x : i64
          scf.yield %s1 : i64
        }
        %a3 = func.call @t_expect_eq(%a2, %left, %c0, %c4) : (i64, i64, i64, i64) -> i64
        %rids1 = llvm.call @vtd_unit_info(%unit, %c5) : (i64, i64) -> i64
        %c6 = arith.constant 6 : i64
        %a4 = func.call @t_expect_eq(%a3, %rids1, %rids0, %c6) : (i64, i64, i64, i64) -> i64
        %mb = llvm.mlir.addressof @m_att1 : !llvm.ptr
        llvm.call @puts(%mb) : (!llvm.ptr) -> ()
        llvm.call @putu64(%p) : (i64) -> ()
        %m2 = llvm.mlir.addressof @m_att2 : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        %pk = arith.muli %p, %k : i64
        %us1 = arith.divui %ns1, %pk : i64
        llvm.call @putu64(%us1) : (i64) -> ()
        %m3 = llvm.mlir.addressof @m_att3 : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        %usp = arith.divui %nsp, %pk : i64
        llvm.call @putu64(%usp) : (i64) -> ()
        %m4 = llvm.mlir.addressof @m_att4 : !llvm.ptr
        llvm.call @puts(%m4) : (!llvm.ptr) -> ()
        %usr = arith.divui %nsr, %pk : i64
        llvm.call @putu64(%usr) : (i64) -> ()
        %m5 = llvm.mlir.addressof @m_att5 : !llvm.ptr
        llvm.call @puts(%m5) : (!llvm.ptr) -> ()
        scf.yield %a4 : i64
      } else {
        scf.yield %acc0 : i64
      }
      // Free the domains that were made.
      scf.for %i = %c0 to %p step %c1 : i64 {
        %b = arith.muli %i, %c5 : i64
        %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %dv = llvm.load %a : !llvm.ptr -> i64
        %has = arith.cmpi ne, %dv, %c0 : i64
        scf.if %has {
          %d = llvm.inttoptr %dv : i64 to !llvm.ptr
          %x = llvm.call @vtd_domain_free(%d) : (!llvm.ptr) -> i64
        }
      }
      scf.yield %res : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
