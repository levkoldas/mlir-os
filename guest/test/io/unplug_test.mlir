// Surprise removal of a translated virtio-blk disk (verify.sh unplug: the
// disk with serial "r0unplug" sits in a hot-plug slot of a pcie-root-port,
// with iommu_platform=on behind VT-d).  The test prints "unplug: ready";
// tools/hotplug_ctl.py then issues QMP device_del, QEMU presses the slot's
// attention button, and the test answers like an operating system does
// (PCIe 6.0 §6.7.3.4): the shell's `pci` lists the pressed button and
// `pci eject <index>` powers the slot off; the port drops the function.  The driver still holds the device, so its next reset
// (virtio_reset) cannot complete: the status read-back never shows the
// reset (the BAR is gone), and the device is torn down: marked failed, bus
// mastering off, its queue's vector released and ring freed, its
// interrupt-remapping entries freed, and detached from its DMA domain,
// all before the read the test left in flight completes with -EIO; the
// domain, its only device gone, is freed: VT-d page tables, IOVA arena,
// and its translations.  Without the disk the test passes at once.
// Failures print "unplug: BAD step N got X".
module {
  llvm.func @blk_find(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_vq(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @blk_req_init(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr)
  llvm.func @blk_submit(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @virtio_reset(!llvm.ptr) -> i64
  llvm.func @virtio_failed(!llvm.ptr) -> i1
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  llvm.func @dma_translated(!llvm.ptr) -> i1
  llvm.func @dma_stat(!llvm.ptr, i64) -> i64
  llvm.func @vtd_units() -> i64
  llvm.func @vtd_domain_tables() -> i64
  llvm.func @vtd_translate(i64, i64) -> i64
  llvm.func @vtd_ir_enabled() -> i1
  llvm.func @vtd_irte_get(i64, !llvm.ptr) -> i64
  llvm.func @pci_msix_count(!llvm.ptr) -> i64
  llvm.func @pci_slot_status(!llvm.ptr) -> i64
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  llvm.func @pci_present(!llvm.ptr) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_serial("r0unplug\00")
  llvm.mlir.global internal constant @m_ready("unplug: ready\0A\00")
  llvm.mlir.global internal constant @m_done("unplug: done\0A\00")
  llvm.mlir.global internal constant @m_step("unplug: BAD step \00")
  llvm.mlir.global internal constant @m_got(" got \00")
  llvm.mlir.global internal constant @l_list("pci | grep 'slot button'\00")
  llvm.mlir.global internal constant @o_list(" present slot button occupied\0A")
  // "X" is replaced by the record's index (a single digit here).
  llvm.mlir.global internal constant @l_eject("pci eject X\00")
  llvm.mlir.global internal constant @o_eject(": slot powered off\0A")

  func.func private @report(%step: i64, %got: i64) -> i64 {
    %m = llvm.mlir.addressof @m_step : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%step) : (i64) -> ()
    %g = llvm.mlir.addressof @m_got : !llvm.ptr
    llvm.call @puts(%g) : (!llvm.ptr) -> ()
    llvm.call @puthex(%got) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return %step : i64
  }

  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // First failing step wins (t_expect_eq); a new failure is reported.
  func.func private @step_eq(%acc: i64, %step: i64, %got: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @t_expect_eq(%acc, %got, %want, %step) : (i64, i64, i64, i64) -> i64
    %clean = arith.cmpi eq, %acc, %c0 : i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    %fresh = arith.andi %clean, %bad : i1
    scf.if %fresh {
      %x = func.call @report(%step, %got) : (i64, i64) -> i64
    }
    return %r : i64
  }

  func.func private @step_true(%acc: i64, %step: i64, %ok: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = arith.extui %ok : i1 to i64
    %r = func.call @step_eq(%acc, %step, %v, %c1) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // Polls the slot for the attention button for up to 30 s (10 ms steps);
  // the last Slot Status read.
  func.func private @await_button(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %first = llvm.call @pci_slot_status(%pci) : (!llvm.ptr) -> i64
    %r = scf.while (%st = %first) : (i64) -> i64 {
      %abp = arith.andi %st, %c1 : i64
      %none = arith.cmpi eq, %abp, %c0 : i64
      %ok = arith.cmpi sge, %st, %c0 : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %g0 = arith.andi %none, %ok : i1
      %go = arith.andi %g0, %left : i1
      scf.condition(%go) %st : i64
    } do {
    ^bb0(%s2: i64):
      %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      %s3 = llvm.call @pci_slot_status(%pci) : (!llvm.ptr) -> i64
      scf.yield %s3 : i64
    }
    return %r : i64
  }

  // Completion of the read left in flight across the failing reset
  // (blk request callback; @blk_req::@ctx is a `layout.struct @unplug_rec`,
  // guest/layout/unplug_test.mlir).
  func.func private @inflight_done(%req: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rec = layout.load %req, @blk_req::@ctx : !llvm.ptr -> !llvm.ptr
    %vd = layout.load %rec, @unplug_rec::@vdev : !llvm.ptr -> !llvm.ptr
    %pci = layout.load %rec, @unplug_rec::@pci : !llvm.ptr -> !llvm.ptr
    %f = llvm.call @virtio_failed(%vd) : (!llvm.ptr) -> i1
    %t = llvm.call @dma_translated(%pci) : (!llvm.ptr) -> i1
    %f64 = arith.extui %f : i1 to i64
    %t64 = arith.extui %t : i1 to i64
    %t2 = arith.shli %t64, %c1 : i64
    %seen = arith.ori %f64, %t2 : i64
    layout.store %seen, %rec, @unplug_rec::@seen : i64, !llvm.ptr
    %n = layout.load %rec, @unplug_rec::@calls : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %rec, @unplug_rec::@calls : i64, !llvm.ptr
    return
  }

  // True when out[0, n) ends with tail[0, k).
  func.func private @ends_with(%out: !llvm.ptr, %n: i64, %tail: !llvm.ptr, %k: i64) -> i1 {
    %z32 = arith.constant 0 : i32
    %fits = arith.cmpi uge, %n, %k : i64
    %r = scf.if %fits -> (i1) {
      %at = arith.subi %n, %k : i64
      %p = llvm.getelementptr %out[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.call @memcmp(%p, %tail, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %d, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Step 6: `pci | grep 'slot button'` shows the function present with
  // the button pressed and the slot occupied, and `pci eject <index>`
  // powers the slot off.
  func.func private @shell_eject(%acc: i64, %pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c19 = arith.constant 19 : i64
    %c30 = arith.constant 30 : i64
    %c48 = arith.constant 48 : i64
    %cap = arith.constant 1024 : i64
    %m1 = arith.constant -1 : i64
    %s6 = arith.constant 6 : i64
    %n = llvm.call @pci_dev_count() : () -> i64
    %idx = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %same = llvm.icmp "eq" %d, %pci : !llvm.ptr
      %x = arith.select %same, %i, %f : i64
      scf.yield %x : i64
    }
    %out = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %ll = llvm.mlir.addressof @l_list : !llvm.ptr
    %st1, %n1 = func.call @t_sh_capture(%ll, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %ol = llvm.mlir.addressof @o_list : !llvm.ptr
    %k1 = func.call @ends_with(%out, %n1, %ol, %c30) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    // "pci eject X" with X the index digit.
    %line = llvm.alloca %c19 x i8 : (i64) -> !llvm.ptr
    %le = llvm.mlir.addressof @l_eject : !llvm.ptr
    %c12 = arith.constant 12 : i64
    "llvm.intr.memcpy"(%line, %le, %c12) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %dg = arith.addi %idx, %c48 : i64
    %d8 = arith.trunci %dg : i64 to i8
    %xp = llvm.getelementptr %line[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %d8, %xp : i8, !llvm.ptr
    %st2, %n2 = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %oe = llvm.mlir.addressof @o_eject : !llvm.ptr
    %k2 = func.call @ends_with(%out, %n2, %oe, %c19) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %found = arith.cmpi sge, %idx, %c0 : i64
    %ok1 = arith.cmpi eq, %st1, %c0 : i64
    %ok2 = arith.cmpi eq, %st2, %c0 : i64
    %a = arith.andi %found, %k1 : i1
    %b = arith.andi %ok1, %ok2 : i1
    %c = arith.andi %a, %b : i1
    %all = arith.andi %c, %k2 : i1
    %r = func.call @step_true(%acc, %s6, %all) : (i64, i64, i1) -> i64
    return %r : i64
  }

  func.func @test_unplug_reset_detach() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,unplug,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %c4096 = arith.constant 4096 : i64
    %eio = arith.constant -5 : i64
    %enodev = arith.constant -19 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %tag = llvm.mlir.addressof @m_serial : !llvm.ptr
    %bd = llvm.call @blk_find(%tag) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %bd, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %vd = layout.load %bd, @blk_dev::@vdev : !llvm.ptr -> !llvm.ptr
      %pci = llvm.call @virtio_pci(%vd) : (!llvm.ptr) -> !llvm.ptr
      %b = layout.load %pci, @pci::@bdf : !llvm.ptr -> i32
      %bdf = arith.extui %b : i32 to i64
      %rid = arith.shrui %bdf, %c8 : i64
      // Translated, in a domain of its own (its group), and working.
      %tr = llvm.call @dma_translated(%pci) : (!llvm.ptr) -> i1
      %s1 = arith.constant 1 : i64
      %a1 = func.call @step_true(%c0, %s1, %tr) : (i64, i64, i1) -> i64
      %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %rd = llvm.call @blk_dev_rw(%bd, %c0, %c0, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @step_eq(%a1, %s2, %rd, %c4096) : (i64, i64, i64, i64) -> i64
      %q = llvm.call @blk_vq(%bd, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %ring = llvm.call @vq_stat(%q, %c13) : (!llvm.ptr, i64) -> i64
      %vtd = llvm.call @vtd_units() : () -> i64
      %isvtd = arith.cmpi ne, %vtd, %c0 : i64
      %a3 = scf.if %isvtd -> (i64) {
        %t = llvm.call @vtd_translate(%rid, %ring) : (i64, i64) -> i64
        %ok = arith.cmpi sge, %t, %c0 : i64
        %s3 = arith.constant 3 : i64
        %y = func.call @step_true(%a2, %s3, %ok) : (i64, i64, i1) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %a2 : i64
      }
      %tab0 = llvm.call @vtd_domain_tables() : () -> i64
      %c18 = arith.constant 18 : i64
      %ar0 = llvm.call @dma_stat(%pci, %c18) : (!llvm.ptr, i64) -> i64
      // Its interrupt-remapping block (VT-d IR: first entry + 1 in the PCI
      // record's @irte_base, one entry per MSI-X table entry).
      %ir = llvm.call @vtd_ir_enabled() : () -> i1
      %irb = layout.load %pci, @pci::@irte_base : !llvm.ptr -> i64
      %nmx = llvm.call @pci_msix_count(%pci) : (!llvm.ptr) -> i64
      // The slot is hot-plug capable and occupied (Presence Detect State).
      %st0 = llvm.call @pci_slot_status(%pci) : (!llvm.ptr) -> i64
      %c64 = arith.constant 64 : i64
      %pds = arith.andi %st0, %c64 : i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @step_eq(%a3, %s4, %pds, %c64) : (i64, i64, i64, i64) -> i64
      // The host's device_del presses the attention button.
      %mr = llvm.mlir.addressof @m_ready : !llvm.ptr
      llvm.call @puts(%mr) : (!llvm.ptr) -> ()
      %st1 = func.call @await_button(%pci) : (!llvm.ptr) -> i64
      %abp = arith.andi %st1, %c1 : i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @step_eq(%a4, %s5, %abp, %c1) : (i64, i64, i64, i64) -> i64
      // The shell lists the pressed button and powers the slot off
      // (`pci eject <index>`).
      %a6 = func.call @shell_eject(%a5, %pci) : (i64, !llvm.ptr) -> i64
      %pres = llvm.call @pci_present(%pci) : (!llvm.ptr) -> i1
      %gone = arith.xori %pres, %true : i1
      %s7 = arith.constant 7 : i64
      %a7 = func.call @step_true(%a6, %s7, %gone) : (i64, i64, i1) -> i64
      // A read left in flight (its doorbell reaches no device): the failing
      // reset must complete it with -EIO only once the device is FAILED and
      // out of its DMA domain.
      %rsz = layout.size @unplug_rec
      %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %vd, %rec, @unplug_rec::@vdev : !llvm.ptr, !llvm.ptr
      layout.store %pci, %rec, @unplug_rec::@pci : !llvm.ptr, !llvm.ptr
      %m1 = arith.constant -1 : i64
      layout.store %m1, %rec, @unplug_rec::@seen : i64, !llvm.ptr
      layout.store %c0, %rec, @unplug_rec::@calls : i64, !llvm.ptr
      %spsz = layout.size @sg
      %span = llvm.alloca %spsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @sg_set(%span, %c0, %buf, %c4096) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %reqsz = layout.size @blk_req
      %req = llvm.alloca %reqsz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %done = work.fn_addr @inflight_done
      llvm.call @blk_req_init(%req, %c0, %c0, %span, %c1, %c8, %done, %rec) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      %sub = llvm.call @blk_submit(%bd, %req) : (!llvm.ptr, !llvm.ptr) -> i64
      %s16 = arith.constant 16 : i64
      %a16 = func.call @step_eq(%a7, %s16, %sub, %c0) : (i64, i64, i64, i64) -> i64
      // The driver's reset fails: device failed, out of its DMA domain.
      %rs = llvm.call @virtio_reset(%vd) : (!llvm.ptr) -> i64
      %s8 = arith.constant 8 : i64
      %a8x = func.call @step_eq(%a16, %s8, %rs, %eio) : (i64, i64, i64, i64) -> i64
      %ncb = layout.load %rec, @unplug_rec::@calls : !llvm.ptr -> i64
      %s17 = arith.constant 17 : i64
      %a17 = func.call @step_eq(%a8x, %s17, %ncb, %c1) : (i64, i64, i64, i64) -> i64
      // Seen at completion: FAILED (bit 0), no longer translated (bit 1).
      %seen = layout.load %rec, @unplug_rec::@seen : !llvm.ptr -> i64
      %s18 = arith.constant 18 : i64
      %a18 = func.call @step_eq(%a17, %s18, %seen, %c1) : (i64, i64, i64, i64) -> i64
      %st = layout.load %req, @blk_req::@status : !llvm.ptr -> i64
      %s19 = arith.constant 19 : i64
      %a8 = func.call @step_eq(%a18, %s19, %st, %eio) : (i64, i64, i64, i64) -> i64
      // Torn down: the queue's vector released and its ring freed, and
      // (VT-d IR) the function's IRTEs freed: none reads back any more.
      %c10 = arith.constant 10 : i64
      %vec1 = llvm.call @vq_stat(%q, %c10) : (!llvm.ptr, i64) -> i64
      %s20 = arith.constant 20 : i64
      %a20 = func.call @step_eq(%a8, %s20, %vec1, %c0) : (i64, i64, i64, i64) -> i64
      %ring1 = llvm.call @vq_stat(%q, %c13) : (!llvm.ptr, i64) -> i64
      %s21 = arith.constant 21 : i64
      %a21 = func.call @step_eq(%a20, %s21, %ring1, %c0) : (i64, i64, i64, i64) -> i64
      %a24 = scf.if %ir -> (i64) {
        %had = arith.cmpi ne, %irb, %c0 : i64
        %s22 = arith.constant 22 : i64
        %y0 = func.call @step_true(%a21, %s22, %had) : (i64, i64, i1) -> i64
        %irb1 = layout.load %pci, @pci::@irte_base : !llvm.ptr -> i64
        %s23 = arith.constant 23 : i64
        %y1 = func.call @step_eq(%y0, %s23, %irb1, %c0) : (i64, i64, i64, i64) -> i64
        %first = arith.subi %irb, %c1 : i64
        %ent = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
        %live = scf.for %i = %c0 to %nmx step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %idx = arith.addi %first, %i : i64
          %g = llvm.call @vtd_irte_get(%idx, %ent) : (i64, !llvm.ptr) -> i64
          %there = arith.cmpi eq, %g, %c0 : i64
          %inc = arith.extui %there : i1 to i64
          %a = arith.addi %acc, %inc : i64
          scf.yield %a : i64
        }
        %s24 = arith.constant 24 : i64
        %y2 = func.call @step_eq(%y1, %s24, %live, %c0) : (i64, i64, i64, i64) -> i64
        scf.yield %y2 : i64
      } else {
        scf.yield %a21 : i64
      }
      %failed = llvm.call @virtio_failed(%vd) : (!llvm.ptr) -> i1
      %s9 = arith.constant 9 : i64
      %a9 = func.call @step_true(%a24, %s9, %failed) : (i64, i64, i1) -> i64
      %tr2 = llvm.call @dma_translated(%pci) : (!llvm.ptr) -> i1
      %untr = arith.xori %tr2, %true : i1
      %s10 = arith.constant 10 : i64
      %a10 = func.call @step_true(%a9, %s10, %untr) : (i64, i64, i1) -> i64
      %k = llvm.call @dma_stat(%pci, %c3) : (!llvm.ptr, i64) -> i64
      %s11 = arith.constant 11 : i64
      %a11 = func.call @step_eq(%a10, %s11, %k, %enodev) : (i64, i64, i64, i64) -> i64
      // The domain is gone: its arena and (VT-d) its page tables.
      %ar1 = llvm.call @dma_stat(%pci, %c18) : (!llvm.ptr, i64) -> i64
      %ar0m = arith.subi %ar0, %c1 : i64
      %s12 = arith.constant 12 : i64
      %a12 = func.call @step_eq(%a11, %s12, %ar1, %ar0m) : (i64, i64, i64, i64) -> i64
      %a14 = scf.if %isvtd -> (i64) {
        %tab1 = llvm.call @vtd_domain_tables() : () -> i64
        %fewer = arith.cmpi ult, %tab1, %tab0 : i64
        %s13 = arith.constant 13 : i64
        %y0 = func.call @step_true(%a12, %s13, %fewer) : (i64, i64, i1) -> i64
        %t = llvm.call @vtd_translate(%rid, %ring) : (i64, i64) -> i64
        %neg = arith.cmpi slt, %t, %c0 : i64
        %s14 = arith.constant 14 : i64
        %y1 = func.call @step_true(%y0, %s14, %neg) : (i64, i64, i1) -> i64
        scf.yield %y1 : i64
      } else {
        scf.yield %a12 : i64
      }
      // Later requests fail at once.
      %rd2 = llvm.call @blk_dev_rw(%bd, %c0, %c0, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %rd2, %c0 : i64
      %s15 = arith.constant 15 : i64
      %a15 = func.call @step_true(%a14, %s15, %bad) : (i64, i64, i1) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %md = llvm.mlir.addressof @m_done : !llvm.ptr
      llvm.call @puts(%md) : (!llvm.ptr) -> ()
      scf.yield %a15 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
