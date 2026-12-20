// VT-d units (io/vtd_unit.mlir): DMAR discovery, register access, unit
// bring-up and enabling, fault reporting and the unit-level API.  Page
// tables and domains are io/vtd_pt.mlir, invalidation io/vtd_inv.mlir and
// interrupt remapping io/vtd_ir.mlir.
//
// Intel VT-d remapping hardware driver (Intel Virtualization Technology for
// Directed I/O Architecture Specification, rev 4.1): DMA remapping and
// interrupt remapping for every DRHD unit of the ACPI DMAR table.
//
// Discovery (Ch. 8): DMAR remapping structures from offset 48.  Each DRHD
// (type 0: flags @4, register set size @5, segment @6, register base @8,
// device scopes from 16) becomes a unit; device scopes (§8.3.1: type @0,
// length @1, enumeration id @4, start bus @5, {device, function} path from
// @6, walked through the secondary bus numbers of the bridges on the path)
// assign PCI endpoints (type 1) and bridge sub-hierarchies (type 2) to their
// unit, the INCLUDE_PCI_ALL unit (flags bit 0) owns every other function of
// its segment, and I/O APIC scopes (type 3) give the source id of each I/O
// APIC by its APIC id.  RMRRs (type 1: base @8, limit @16, device scopes
// from 24, §8.4) are recorded with their scopes.  Only segment 0 (the MCFG
// ECAM window) is reachable; a unit on another segment is reported and
// left alone.
//
// Enabling (Ch. 10 registers, §10.4.4/§10.4.5 GCMD/GSTS): every command
// changes one GCMD bit (the persistent bits TE, QIE, IRE, CFI are kept in a
// shadow) and waits up to 1 s for GSTS to follow.  Order per unit: turn off
// anything left enabled, disable the protected memory regions (PMEN), clear
// the fault log and program the fault event interrupt, enable QI, an empty
// root table, SRTP, global context-cache (+PASID cache) and IOTLB
// invalidation, TE.  A unit whose bring-up fails is left with translation
// off and reported.
//
// Faults (Ch. 7): primary fault recording registers (CAP.FRO, CAP.NFR) are
// read from FSTS.FRI while F is set; each record (§9.9: SID, fault reason,
// request type, faulting page) is printed, counted and kept in
// vtd_last_fault {reason, source id, address, type (1 read, 0 write)}, then
// F is cleared; FSTS.PFO is cleared and reported.  The fault event interrupt
// (FEDATA/FEADDR: compatibility-format MSI to CPU 0, never remapped) reaps
// the records; vtd_faults() reaps them too.
//
// API (errors are negative errno values; requester ids are
// bus << 8 | device << 3 | function):
//   vtd_init() -> units with translation enabled   (device_init, before
//                                     any driver probes; 0 without DMAR;
//                                     task context: the units are brought
//                                     up concurrently, one work.group
//                                     child each, their GCMD/GSTS and
//                                     invalidation waits overlapping;
//                                     measured (test_vtd_init_parallel):
//                                     QEMU q35 exposes one DRHD unit, so
//                                     its 10.48 s bring-up under host
//                                     load equals vtd_init's wall time)
//   vtd_units() -> DRHD units found
//   vtd_unit_info(unit, k) -> value | -ENODEV   k: 0 GSTS (read now),
//       1 CAP, 2 ECAP, 3 mode (0 off, 1 legacy second-stage, 2 scalable
//       first-stage), 4 page-table levels, 5 requester ids attached,
//       6 register base, 7 VER, 8 page-table walks of vtd_map/vtd_unmap
//       (one per run of leaves sharing a table), 9 64-byte lines of leaf
//       entries those runs wrote back (counted even when ECAP.C makes the
//       write-back unnecessary), 10 domain-wide IOTLB flushes issued,
//       11 domain-wide flushes served by a concurrent caller's
//       (io/vtd_inv.mlir: flush generations), 12 ns the unit's bring-up
//       took, 13 ns vtd_init's bring-up of all units took
//   vtd_owner(rid) -> unit | -ENODEV   unit translating rid
//
//   vtd_msi_address(index) -> remappable-format message address
//
// Records (layout/vtd.mlir): @vtd_unit per DRHD unit, @vtd_domain per
// domain.
module {
  llvm.mlir.global external @acpi_dmar_ptr() : i64
  llvm.mlir.global external @acpi_ecam() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @irq_vector_alloc(i64) -> i64
  llvm.func @irq_register(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pci_read32(i64, i64) -> i32
  llvm.func @paging_map(i64, i64, i64) -> i64
  func.func private @vtd_has_qi(!llvm.ptr) -> i1
  func.func private @vtd_scalable(!llvm.ptr) -> i1
  func.func private @vtd_inv_ctx(!llvm.ptr, i64, i64) -> i64
  func.func private @vtd_inv_tlb(!llvm.ptr, i1, i64) -> i64
  func.func private @vtd_rmrr_top() -> i64
  func.func private @vtd_ir_enable() -> i64

  llvm.mlir.global internal @units(dense<0> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @nunits(0 : i64) {alignment = 8 : i64} : i64
  // Device scopes: {unit (RMRR k: -1 - k), type, requester id, secondary
  // bus, subordinate bus or enumeration id} x 64.
  llvm.mlir.global external @vtd_scopes(dense<0> : tensor<320xi64>) {alignment = 8 : i64} : !llvm.array<320 x i64>
  llvm.mlir.global external @vtd_nscopes(0 : i64) {alignment = 8 : i64} : i64
  // RMRR ranges {base, end} x 16.
  llvm.mlir.global external @vtd_rmrr(dense<0> : tensor<32xi64>) {alignment = 8 : i64} : !llvm.array<32 x i64>
  llvm.mlir.global external @vtd_nrmrr(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @vtd_dom_tables(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @fault_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @nfaults(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @vtd_last_fault(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>

  llvm.mlir.global internal constant @m_unit("vtd: unit \00")
  llvm.mlir.global internal constant @m_at(" at \00")
  llvm.mlir.global internal constant @m_ver(" ver \00")
  llvm.mlir.global internal constant @m_cap(" cap \00")
  llvm.mlir.global internal constant @m_ecap(" ecap \00")
  llvm.mlir.global internal constant @m_sl(": second-stage, \00")
  llvm.mlir.global internal constant @m_fl(": scalable first-stage, \00")
  llvm.mlir.global internal constant @m_levels(" levels, per-device domains\00")
  llvm.mlir.global internal constant @m_qi(", queued invalidation\00")
  llvm.mlir.global internal constant @m_regq(", register invalidation\00")
  llvm.mlir.global internal constant @m_failed(" failed, error \00")
  llvm.mlir.global internal constant @m_seg(" on segment \00")
  llvm.mlir.global internal constant @m_noecam(" without ECAM: left disabled\0A\00")
  llvm.mlir.global internal constant @m_fault("vtd: DMA fault unit \00")
  llvm.mlir.global internal constant @m_src(" source \00")
  llvm.mlir.global internal constant @m_reason(" reason \00")
  llvm.mlir.global internal constant @m_addr(" addr \00")
  llvm.mlir.global internal constant @m_read(" read\0A\00")
  llvm.mlir.global internal constant @m_write(" write\0A\00")
  llvm.mlir.global internal constant @m_ovf("vtd: fault log overflow, unit \00")

  //===-- memory, globals, registers ------------------------------------===//

  func.func @vtd_mget(%a: i64) -> i64 {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @vtd_mset(%a: i64, %v: i64) {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
  func.func private @m8(%a: i64) -> i64 {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @m16(%a: i64) -> i64 {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @m64u(%a: i64) -> i64 {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @vtd_gget(%g: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @vtd_gset(%g: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
  // Bit i of the i64 bitmap g.
  func.func @vtd_bit_get(%g: !llvm.ptr, %i: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %w = arith.shrui %i, %c6 : i64
    %b = arith.andi %i, %c63 : i64
    %v = func.call @vtd_gget(%g, %w) : (!llvm.ptr, i64) -> i64
    %s = arith.shrui %v, %b : i64
    %x = arith.andi %s, %c1 : i64
    %r = arith.cmpi ne, %x, %c0 : i64
    return %r : i1
  }
  func.func @vtd_bit_put(%g: !llvm.ptr, %i: i64, %on: i1) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %m1 = arith.constant -1 : i64
    %w = arith.shrui %i, %c6 : i64
    %b = arith.andi %i, %c63 : i64
    %v = func.call @vtd_gget(%g, %w) : (!llvm.ptr, i64) -> i64
    %m = arith.shli %c1, %b : i64
    %set = arith.ori %v, %m : i64
    %nm = arith.xori %m, %m1 : i64
    %clr = arith.andi %v, %nm : i64
    %n = arith.select %on, %set, %clr : i64
    func.call @vtd_gset(%g, %w, %n) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func @vtd_unit_at(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @units : !llvm.ptr
    %v = func.call @vtd_gget(%g, %i) : (!llvm.ptr, i64) -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func @vtd_count() -> i64 {
    %g = llvm.mlir.addressof @nunits : !llvm.ptr
    %n = llvm.load %g : !llvm.ptr -> i64
    return %n : i64
  }

  func.func private @reg(%u: !llvm.ptr, %off: i64) -> !llvm.ptr {
    %b = layout.load %u, @vtd_unit::@base : !llvm.ptr -> i64
    %a = arith.addi %b, %off : i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func @vtd_r32(%u: !llvm.ptr, %off: i64) -> i64 {
    %p = func.call @reg(%u, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = native.mmio_load %p : i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func @vtd_w32(%u: !llvm.ptr, %off: i64, %v: i64) {
    %p = func.call @reg(%u, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = arith.trunci %v : i64 to i32
    native.mmio_store %p, %t : i32
    return
  }
  func.func @vtd_r64(%u: !llvm.ptr, %off: i64) -> i64 {
    %p = func.call @reg(%u, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = native.mmio_load %p : i64
    return %v : i64
  }
  func.func @vtd_w64(%u: !llvm.ptr, %off: i64, %v: i64) {
    %p = func.call @reg(%u, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    native.mmio_store %p, %v : i64
    return
  }

  func.func private @say(%m: !llvm.ptr) {
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return
  }
  func.func @vtd_nl() {
    %c = arith.constant 10 : i8
    llvm.call @putc(%c) : (i8) -> ()
    return
  }
  // "vtd: unit N" prefix.
  func.func private @say_unit(%u: !llvm.ptr) {
    %m = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %i = layout.load %u, @vtd_unit::@index : !llvm.ptr -> i64
    llvm.call @putu64(%i) : (i64) -> ()
    return
  }

  // A zeroed 4 KiB table (its address), 0 when memory runs out.
  func.func @vtd_pt_new() -> i64 {
    %c4096 = arith.constant 4096 : i64
    %p = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    return %a : i64
  }

  // Domain page-table pages (root, PASID directory and table, every level
  // below the root) are counted in @vtd_dom_tables (vtd_domain_tables).
  func.func @vtd_dom_pt_new() -> i64 {
    %a = func.call @vtd_pt_new() : () -> i64
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi ne, %a, %c0 : i64
    scf.if %ok {
      %g = llvm.mlir.addressof @vtd_dom_tables : !llvm.ptr
      %c1 = arith.constant 1 : i64
      %o = llvm.atomicrmw add %g, %c1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    }
    return %a : i64
  }
  func.func @vtd_dom_pt_free(%a: i64) {
    %c0 = arith.constant 0 : i64
    %some = arith.cmpi ne, %a, %c0 : i64
    scf.if %some {
      %g = llvm.mlir.addressof @vtd_dom_tables : !llvm.ptr
      %m1 = arith.constant -1 : i64
      %o = llvm.atomicrmw add %g, %m1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %p = llvm.inttoptr %a : i64 to !llvm.ptr
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  // Writes back [a, a + len) when the unit does not snoop (ECAP.C = 0).
  func.func @vtd_cache_flush(%u: !llvm.ptr, %a: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %ecap = layout.load %u, @vtd_unit::@ecap : !llvm.ptr -> i64
    %coh = arith.andi %ecap, %c1 : i64
    %nc = arith.cmpi eq, %coh, %c0 : i64
    scf.if %nc {
      %lm = arith.constant -64 : i64
      %s = arith.andi %a, %lm : i64
      %e = arith.addi %a, %len : i64
      scf.for %x = %s to %e step %c64 : i64 {
        %p = llvm.inttoptr %x : i64 to !llvm.ptr
        native.clflush %p
      }
      native.fence full
    }
    return
  }

  // Polls register `off` (64-bit when wide) until (value & mask) == want;
  // false after 1 s.
  func.func @vtd_poll(%u: !llvm.ptr, %off: i64, %wide: i1, %mask: i64, %want: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %sec = arith.constant 1000000000 : i64
    %true = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %sec : i64
    %hit = scf.while (%k = %c0) : (i64) -> i1 {
      %v = scf.if %wide -> (i64) {
        %x = func.call @vtd_r64(%u, %off) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %y = func.call @vtd_r32(%u, %off) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      %m = arith.andi %v, %mask : i64
      %h = arith.cmpi eq, %m, %want : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi ugt, %now, %dl : i64
      %stop = arith.ori %h, %late : i1
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %h : i1
    } do {
    ^bb0(%h2: i1):
      native.pause
      scf.yield %c0 : i64
    }
    return %hit : i1
  }

  //===-- GCMD / GSTS (§10.4.4, §10.4.5) --------------------------------===//

  // Persistent command bit `bit` (TE, QIE, IRE, CFI) on or off; the status
  // bit at the same position must follow.  0 | -ETIMEDOUT.
  func.func @vtd_gcmd_set(%u: !llvm.ptr, %bit: i64, %on: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %m1 = arith.constant -1 : i64
    %etime = arith.constant -110 : i64
    %false = arith.constant false
    %sh = layout.load %u, @vtd_unit::@gcmd : !llvm.ptr -> i64
    %set = arith.ori %sh, %bit : i64
    %nb = arith.xori %bit, %m1 : i64
    %clr = arith.andi %sh, %nb : i64
    %n = arith.select %on, %set, %clr : i64
    layout.store %n, %u, @vtd_unit::@gcmd : i64, !llvm.ptr
    func.call @vtd_w32(%u, %c24, %n) : (!llvm.ptr, i64, i64) -> ()
    %want = arith.select %on, %bit, %c0 : i64
    %ok = func.call @vtd_poll(%u, %c28, %false, %bit, %want) : (!llvm.ptr, i64, i1, i64, i64) -> i1
    %r = arith.select %ok, %c0, %etime : i64
    return %r : i64
  }

  // One-shot command bit (SRTP, WBF, SIRTP) written with the persistent
  // bits; done when its status bit reads set (`want_set`) or clear.
  func.func @vtd_gcmd_once(%u: !llvm.ptr, %bit: i64, %want_set: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %etime = arith.constant -110 : i64
    %false = arith.constant false
    %sh = layout.load %u, @vtd_unit::@gcmd : !llvm.ptr -> i64
    %v = arith.ori %sh, %bit : i64
    func.call @vtd_w32(%u, %c24, %v) : (!llvm.ptr, i64, i64) -> ()
    %want = arith.select %want_set, %bit, %c0 : i64
    %ok = func.call @vtd_poll(%u, %c28, %false, %bit, %want) : (!llvm.ptr, i64, i1, i64, i64) -> i1
    %r = arith.select %ok, %c0, %etime : i64
    return %r : i64
  }

  //===-- DMAR parsing (Ch. 8) ------------------------------------------===//

  // Secondary (sub = false) or subordinate bus of bridge `rid`.
  func.func private @bridge_bus(%rid: i64, %sub: i1) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %bdf = arith.shli %rid, %c8 : i64
    %v32 = llvm.call @pci_read32(%bdf, %c24) : (i64, i64) -> i32
    %v = arith.extui %v32 : i32 to i64
    %sh = arith.select %sub, %c16, %c8 : i64
    %s = arith.shrui %v, %sh : i64
    %b = arith.andi %s, %c255 : i64
    return %b : i64
  }

  // Records the device scopes in [p, end) of unit `ui`.
  func.func private @parse_scopes(%ui: i64, %p0: i64, %end: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %false = arith.constant false
    %last = scf.while (%p = %p0) : (i64) -> i64 {
      %h = arith.addi %p, %c6 : i64
      %more = arith.cmpi ule, %h, %end : i64
      scf.condition(%more) %p : i64
    } do {
    ^bb0(%s: i64):
      %type = func.call @m8(%s) : (i64) -> i64
      %lp = arith.addi %s, %c1 : i64
      %len = func.call @m8(%lp) : (i64) -> i64
      %ep = arith.addi %s, %c4 : i64
      %enum = func.call @m8(%ep) : (i64) -> i64
      %bp = arith.addi %s, %c5 : i64
      %start = func.call @m8(%bp) : (i64) -> i64
      %pl = arith.subi %len, %c6 : i64
      %np = arith.divui %pl, %c2 : i64
      %ok0 = arith.cmpi uge, %len, %c8 : i64
      %gn = llvm.mlir.addressof @vtd_nscopes : !llvm.ptr
      %n = llvm.load %gn : !llvm.ptr -> i64
      %room = arith.cmpi ult, %n, %c64 : i64
      %ok = arith.andi %ok0, %room : i1
      scf.if %ok {
        // Walk the path: every element but the last is a bridge whose
        // secondary bus holds the next one.
        %r:2 = scf.for %i = %c0 to %np step %c1 iter_args(%bus = %start, %rid = %c0) -> (i64, i64) : i64 {
          %i2 = arith.muli %i, %c2 : i64
          %pe0 = arith.addi %s, %c6 : i64
          %pe = arith.addi %pe0, %i2 : i64
          %dev = func.call @m8(%pe) : (i64) -> i64
          %pf = arith.addi %pe, %c1 : i64
          %fn = func.call @m8(%pf) : (i64) -> i64
          %b8 = arith.shli %bus, %c8 : i64
          %d3 = arith.shli %dev, %c3 : i64
          %r0 = arith.ori %b8, %d3 : i64
          %here = arith.ori %r0, %fn : i64
          %i1 = arith.addi %i, %c1 : i64
          %inner = arith.cmpi ult, %i1, %np : i64
          %next = scf.if %inner -> (i64) {
            %sb = func.call @bridge_bus(%here, %false) : (i64, i1) -> i64
            scf.yield %sb : i64
          } else {
            scf.yield %bus : i64
          }
          scf.yield %next, %here : i64, i64
        }
        %isbr = arith.cmpi eq, %type, %c2 : i64
        %sec, %subb = scf.if %isbr -> (i64, i64) {
          %x = func.call @bridge_bus(%r#1, %false) : (i64, i1) -> i64
          %y = func.call @bridge_bus(%r#1, %true) : (i64, i1) -> i64
          scf.yield %x, %y : i64, i64
        } else {
          scf.yield %c0, %enum : i64, i64
        }
        %g = llvm.mlir.addressof @vtd_scopes : !llvm.ptr
        %b0 = arith.muli %n, %c5 : i64
        func.call @vtd_gset(%g, %b0, %ui) : (!llvm.ptr, i64, i64) -> ()
        %b1 = arith.addi %b0, %c1 : i64
        func.call @vtd_gset(%g, %b1, %type) : (!llvm.ptr, i64, i64) -> ()
        %b2 = arith.addi %b0, %c2 : i64
        func.call @vtd_gset(%g, %b2, %r#1) : (!llvm.ptr, i64, i64) -> ()
        %b3 = arith.addi %b0, %c3 : i64
        func.call @vtd_gset(%g, %b3, %sec) : (!llvm.ptr, i64, i64) -> ()
        %b4 = arith.addi %b0, %c4 : i64
        func.call @vtd_gset(%g, %b4, %subb) : (!llvm.ptr, i64, i64) -> ()
        %n1 = arith.addi %n, %c1 : i64
        llvm.store %n1, %gn : i64, !llvm.ptr
      }
      %bad = arith.cmpi ult, %len, %c6 : i64
      %step = arith.select %bad, %end, %len : i64
      %nx = arith.addi %s, %step : i64
      scf.yield %nx : i64
    }
    return
  }

  // DRHD at p (length len): a new unit.
  func.func private @add_unit(%p: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c384 = layout.size @vtd_unit
    %c4096 = arith.constant 4096 : i64
    %n = func.call @vtd_count() : () -> i64
    %room = arith.cmpi ult, %n, %c8 : i64
    scf.if %room {
      %u = llvm.call @alloc_zeroed(%c384) : (i64) -> !llvm.ptr
      %ui = llvm.ptrtoint %u : !llvm.ptr to i64
      %got = arith.cmpi ne, %ui, %c0 : i64
      scf.if %got {
        %fp = arith.addi %p, %c4 : i64
        %flags = func.call @m8(%fp) : (i64) -> i64
        %zp = arith.addi %p, %c5 : i64
        %size = func.call @m8(%zp) : (i64) -> i64
        %sp = arith.addi %p, %c6 : i64
        %seg = func.call @m16(%sp) : (i64) -> i64
        %bp = arith.addi %p, %c8 : i64
        %base = func.call @m64u(%bp) : (i64) -> i64
        // Size field bits 3:0: the register set spans 2^n pages.
        %c15 = arith.constant 15 : i64
        %sz = arith.andi %size, %c15 : i64
        %span = arith.shli %c4096, %sz : i64
        layout.store %base, %u, @vtd_unit::@base : i64, !llvm.ptr
        layout.store %seg, %u, @vtd_unit::@segment : i64, !llvm.ptr
        layout.store %flags, %u, @vtd_unit::@flags : i64, !llvm.ptr
        layout.store %n, %u, @vtd_unit::@index : i64, !llvm.ptr
        layout.store %span, %u, @vtd_unit::@span : i64, !llvm.ptr
        %g = llvm.mlir.addressof @units : !llvm.ptr
        func.call @vtd_gset(%g, %n, %ui) : (!llvm.ptr, i64, i64) -> ()
        %n1 = arith.addi %n, %c1 : i64
        %gn = llvm.mlir.addressof @nunits : !llvm.ptr
        llvm.store %n1, %gn : i64, !llvm.ptr
        %ecam = llvm.mlir.addressof @acpi_ecam : !llvm.ptr
        %e = llvm.load %ecam : !llvm.ptr -> i64
        %has = arith.cmpi ne, %e, %c0 : i64
        %s0 = arith.cmpi eq, %seg, %c0 : i64
        %walk = arith.andi %has, %s0 : i1
        scf.if %walk {
          %sc = arith.addi %p, %c16 : i64
          %end = arith.addi %p, %len : i64
          func.call @parse_scopes(%n, %sc, %end) : (i64, i64, i64) -> ()
        }
      }
    }
    return
  }

  // RMRR at p (length len): {base @8, limit @16}, device scopes from 24
  // recorded with unit -1 - k (segment 0 only).
  func.func private @add_rmrr(%p: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %m1 = arith.constant -1 : i64
    %sp = arith.addi %p, %c6 : i64
    %seg = func.call @m16(%sp) : (i64) -> i64
    %gn = llvm.mlir.addressof @vtd_nrmrr : !llvm.ptr
    %n = llvm.load %gn : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %c16 : i64
    %s0 = arith.cmpi eq, %seg, %c0 : i64
    %ok = arith.andi %room, %s0 : i1
    scf.if %ok {
      %bp = arith.addi %p, %c8 : i64
      %base = func.call @m64u(%bp) : (i64) -> i64
      %lp = arith.addi %p, %c16 : i64
      %lim = func.call @m64u(%lp) : (i64) -> i64
      %end = arith.addi %lim, %c1 : i64
      %g = llvm.mlir.addressof @vtd_rmrr : !llvm.ptr
      %i = arith.muli %n, %c2 : i64
      func.call @vtd_gset(%g, %i, %base) : (!llvm.ptr, i64, i64) -> ()
      %i1 = arith.addi %i, %c1 : i64
      func.call @vtd_gset(%g, %i1, %end) : (!llvm.ptr, i64, i64) -> ()
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %gn : i64, !llvm.ptr
      %ecam = llvm.mlir.addressof @acpi_ecam : !llvm.ptr
      %e = llvm.load %ecam : !llvm.ptr -> i64
      %has = arith.cmpi ne, %e, %c0 : i64
      scf.if %has {
        %tag = arith.subi %m1, %n : i64
        %sc = arith.addi %p, %c24 : i64
        %stop = arith.addi %p, %len : i64
        func.call @parse_scopes(%tag, %sc, %stop) : (i64, i64, i64) -> ()
      }
    }
    return
  }

  func.func private @parse_dmar(%t: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %lp = arith.addi %t, %c4 : i64
    %l0 = func.call @vtd_mget(%lp) : (i64) -> i64
    %m32 = arith.constant 4294967295 : i64
    %len = arith.andi %l0, %m32 : i64
    %start = arith.addi %t, %c48 : i64
    %end = arith.addi %t, %len : i64
    %last = scf.while (%p = %start) : (i64) -> i64 {
      %h = arith.addi %p, %c4 : i64
      %more = arith.cmpi ule, %h, %end : i64
      scf.condition(%more) %p : i64
    } do {
    ^bb0(%s: i64):
      %type = func.call @m16(%s) : (i64) -> i64
      %slp = arith.addi %s, %c2 : i64
      %slen = func.call @m16(%slp) : (i64) -> i64
      %isd = arith.cmpi eq, %type, %c0 : i64
      %bigd = arith.cmpi uge, %slen, %c16 : i64
      %drhd = arith.andi %isd, %bigd : i1
      scf.if %drhd {
        func.call @add_unit(%s, %slen) : (i64, i64) -> ()
      }
      %isr = arith.cmpi eq, %type, %c1 : i64
      %bigr = arith.cmpi uge, %slen, %c24 : i64
      %rm = arith.andi %isr, %bigr : i1
      scf.if %rm {
        func.call @add_rmrr(%s, %slen) : (i64, i64) -> ()
      }
      %bad = arith.cmpi ult, %slen, %c4 : i64
      %step = arith.select %bad, %len, %slen : i64
      %nx = arith.addi %s, %step : i64
      scf.yield %nx : i64
    }
    return
  }

  // Unit index translating requester id rid (segment 0), or -1: an endpoint
  // or bridge scope naming it, else the INCLUDE_PCI_ALL unit.
  func.func private @owner(%rid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %bus = arith.shrui %rid, %c8 : i64
    %g = llvm.mlir.addressof @vtd_scopes : !llvm.ptr
    %gn = llvm.mlir.addressof @vtd_nscopes : !llvm.ptr
    %ns = llvm.load %gn : !llvm.ptr -> i64
    %found = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %b0 = arith.muli %i, %c5 : i64
      %ui = func.call @vtd_gget(%g, %b0) : (!llvm.ptr, i64) -> i64
      %b1 = arith.addi %b0, %c1 : i64
      %ty = func.call @vtd_gget(%g, %b1) : (!llvm.ptr, i64) -> i64
      %b2 = arith.addi %b0, %c2 : i64
      %sr = func.call @vtd_gget(%g, %b2) : (!llvm.ptr, i64) -> i64
      %b3 = arith.addi %b0, %c3 : i64
      %sec = func.call @vtd_gget(%g, %b3) : (!llvm.ptr, i64) -> i64
      %b4 = arith.addi %b0, %c4 : i64
      %sub = func.call @vtd_gget(%g, %b4) : (!llvm.ptr, i64) -> i64
      %same = arith.cmpi eq, %sr, %rid : i64
      %isep = arith.cmpi eq, %ty, %c1 : i64
      %isbr = arith.cmpi eq, %ty, %c2 : i64
      %ep = arith.andi %isep, %same : i1
      %ge = arith.cmpi uge, %bus, %sec : i64
      %le = arith.cmpi ule, %bus, %sub : i64
      %nz = arith.cmpi ne, %sec, %c0 : i64
      %in0 = arith.andi %ge, %le : i1
      %in = arith.andi %in0, %nz : i1
      %brh = arith.ori %same, %in : i1
      %br = arith.andi %isbr, %brh : i1
      %hit0 = arith.ori %ep, %br : i1
      %free = arith.cmpi slt, %acc, %c0 : i64
      %h1 = arith.andi %hit0, %free : i1
      %tagged = arith.cmpi sge, %ui, %c0 : i64
      %hit = arith.andi %h1, %tagged : i1
      %nacc = arith.select %hit, %ui, %acc : i64
      scf.yield %nacc : i64
    }
    %none = arith.cmpi slt, %found, %c0 : i64
    %r = scf.if %none -> (i64) {
      %n = func.call @vtd_count() : () -> i64
      %all = scf.for %j = %c0 to %n step %c1 iter_args(%acc2 = %m1) -> (i64) : i64 {
        %u = func.call @vtd_unit_at(%j) : (i64) -> !llvm.ptr
        %fl = layout.load %u, @vtd_unit::@flags : !llvm.ptr -> i64
        %seg = layout.load %u, @vtd_unit::@segment : !llvm.ptr -> i64
        %pa = arith.andi %fl, %c1 : i64
        %isall = arith.cmpi ne, %pa, %c0 : i64
        %s0 = arith.cmpi eq, %seg, %c0 : i64
        %free2 = arith.cmpi slt, %acc2, %c0 : i64
        %t0 = arith.andi %isall, %s0 : i1
        %take = arith.andi %t0, %free2 : i1
        %na = arith.select %take, %j, %acc2 : i64
        scf.yield %na : i64
      }
      scf.yield %all : i64
    } else {
      scf.yield %found : i64
    }
    return %r : i64
  }

  //===-- unit bring-up --------------------------------------------------===//

  // Page-table depth of unit u for RAM up to `top`, 0 when unsupported;
  // sets the mode (1 legacy second-stage, 2 scalable first-stage).
  func.func private @pick_mode(%u: !llvm.ptr, %top: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c31 = arith.constant 31 : i64
    %c43 = arith.constant 43 : i64
    %c46 = arith.constant 46 : i64
    %c47 = arith.constant 47 : i64
    %c60 = arith.constant 60 : i64
    %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
    %ecap = layout.load %u, @vtd_unit::@ecap : !llvm.ptr -> i64
    %w39 = arith.constant 549755813888 : i64
    %w48 = arith.constant 281474976710656 : i64
    %w57 = arith.constant 144115188075855872 : i64
    %in39 = arith.cmpi ule, %top, %w39 : i64
    %in48 = arith.cmpi ule, %top, %w48 : i64
    %in57 = arith.cmpi ule, %top, %w57 : i64
    %e43 = arith.shrui %ecap, %c43 : i64
    %smts0 = arith.andi %e43, %c1 : i64
    %smts = arith.cmpi ne, %smts0, %c0 : i64
    %e46 = arith.shrui %ecap, %c46 : i64
    %ssts0 = arith.andi %e46, %c1 : i64
    %ssts = arith.cmpi ne, %ssts0, %c0 : i64
    %e47 = arith.shrui %ecap, %c47 : i64
    %fsts0 = arith.andi %e47, %c1 : i64
    %fsts = arith.cmpi ne, %fsts0, %c0 : i64
    %qi0 = arith.andi %ecap, %c2 : i64
    %qi = arith.cmpi ne, %qi0, %c0 : i64
    %true = arith.constant true
    %nssts = arith.xori %ssts, %true : i1
    %f0 = arith.andi %smts, %nssts : i1
    %f1 = arith.andi %f0, %fsts : i1
    %usefl = arith.andi %f1, %qi : i1
    // first-stage: 4 levels, 5 with CAP.FS5LP
    %c60s = arith.shrui %cap, %c60 : i64
    %fs5 = arith.andi %c60s, %c1 : i64
    %has5 = arith.cmpi ne, %fs5, %c0 : i64
    %ok5 = arith.andi %has5, %in57 : i1
    %fl5 = arith.select %ok5, %c5, %c0 : i64
    %fll = arith.select %in48, %c4, %fl5 : i64
    // second-stage: smallest CAP.SAGAW depth covering top
    %sg0 = arith.shrui %cap, %c8 : i64
    %sagaw = arith.andi %sg0, %c31 : i64
    %a3 = arith.andi %sagaw, %c2 : i64
    %a4 = arith.andi %sagaw, %c4 : i64
    %a5 = arith.andi %sagaw, %c8 : i64
    %h3 = arith.cmpi ne, %a3, %c0 : i64
    %h4 = arith.cmpi ne, %a4, %c0 : i64
    %h5 = arith.cmpi ne, %a5, %c0 : i64
    %k3 = arith.andi %h3, %in39 : i1
    %k4 = arith.andi %h4, %in48 : i1
    %k5 = arith.andi %h5, %in57 : i1
    %l5 = arith.select %k5, %c5, %c0 : i64
    %l4 = arith.select %k4, %c4, %l5 : i64
    %sll = arith.select %k3, %c3, %l4 : i64
    %levels = arith.select %usefl, %fll, %sll : i64
    %mode = arith.select %usefl, %c2, %c1 : i64
    %ok = arith.cmpi ne, %levels, %c0 : i64
    %m = arith.select %ok, %mode, %c0 : i64
    layout.store %m, %u, @vtd_unit::@mode : i64, !llvm.ptr
    return %levels : i64
  }

  // Reaps unit u's primary fault records (fault lock held).
  func.func private @reap(%u: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c52 = arith.constant 52 : i64
    %c62 = arith.constant 62 : i64
    %c63 = arith.constant 63 : i64
    %c255 = arith.constant 255 : i64
    %c65535 = arith.constant 65535 : i64
    %fbit = arith.constant 2147483648 : i64
    %pmask = arith.constant -4096 : i64
    %fro = layout.load %u, @vtd_unit::@fro : !llvm.ptr -> i64
    %nfr = layout.load %u, @vtd_unit::@nfr : !llvm.ptr -> i64
    %fs = func.call @vtd_r32(%u, %c52) : (!llvm.ptr, i64) -> i64
    %ppf0 = arith.andi %fs, %c2 : i64
    %ppf = arith.cmpi ne, %ppf0, %c0 : i64
    scf.if %ppf {
      %fri0 = arith.shrui %fs, %c8 : i64
      %fri = arith.andi %fri0, %c255 : i64
      %fin = scf.while (%k = %c0) : (i64) -> i64 {
        %inr = arith.cmpi ult, %k, %nfr : i64
        %go = scf.if %inr -> (i1) {
          %i0 = arith.addi %fri, %k : i64
          %i = arith.remui %i0, %nfr : i64
          %ro0 = arith.muli %i, %c16 : i64
          %ro = arith.addi %fro, %ro0 : i64
          %rh = arith.addi %ro, %c8 : i64
          %hi = func.call @vtd_r64(%u, %rh) : (!llvm.ptr, i64) -> i64
          %f = arith.shrui %hi, %c63 : i64
          %set = arith.cmpi ne, %f, %c0 : i64
          scf.if %set {
            %lo = func.call @vtd_r64(%u, %ro) : (!llvm.ptr, i64) -> i64
            %sid = arith.andi %hi, %c65535 : i64
            %fr0 = arith.shrui %hi, %c32 : i64
            %fr = arith.andi %fr0, %c255 : i64
            %t0 = arith.shrui %hi, %c62 : i64
            %ty = arith.andi %t0, %c1 : i64
            %addr = arith.andi %lo, %pmask : i64
            %rc = arith.addi %ro, %c12 : i64
            func.call @vtd_w32(%u, %rc, %fbit) : (!llvm.ptr, i64, i64) -> ()
            %lf = llvm.mlir.addressof @vtd_last_fault : !llvm.ptr
            func.call @vtd_gset(%lf, %c0, %fr) : (!llvm.ptr, i64, i64) -> ()
            func.call @vtd_gset(%lf, %c1, %sid) : (!llvm.ptr, i64, i64) -> ()
            func.call @vtd_gset(%lf, %c2, %addr) : (!llvm.ptr, i64, i64) -> ()
            func.call @vtd_gset(%lf, %c3, %ty) : (!llvm.ptr, i64, i64) -> ()
            %gn = llvm.mlir.addressof @nfaults : !llvm.ptr
            %o = llvm.atomicrmw add %gn, %c1 monotonic : !llvm.ptr, i64
            %m = llvm.mlir.addressof @m_fault : !llvm.ptr
            llvm.call @puts(%m) : (!llvm.ptr) -> ()
            %c168 = arith.constant 168 : i64
            %ix = layout.load %u, @vtd_unit::@index : !llvm.ptr -> i64
            llvm.call @putu64(%ix) : (i64) -> ()
            %ms = llvm.mlir.addressof @m_src : !llvm.ptr
            llvm.call @puts(%ms) : (!llvm.ptr) -> ()
            llvm.call @puthex(%sid) : (i64) -> ()
            %mr = llvm.mlir.addressof @m_reason : !llvm.ptr
            llvm.call @puts(%mr) : (!llvm.ptr) -> ()
            llvm.call @puthex(%fr) : (i64) -> ()
            %ma = llvm.mlir.addressof @m_addr : !llvm.ptr
            llvm.call @puts(%ma) : (!llvm.ptr) -> ()
            llvm.call @puthex(%addr) : (i64) -> ()
            %isr = arith.cmpi ne, %ty, %c0 : i64
            %mrd = llvm.mlir.addressof @m_read : !llvm.ptr
            %mwr = llvm.mlir.addressof @m_write : !llvm.ptr
            %mm = llvm.select %isr, %mrd, %mwr : i1, !llvm.ptr
            llvm.call @puts(%mm) : (!llvm.ptr) -> ()
          }
          scf.yield %set : i1
        } else {
          %stopk = arith.constant false
          scf.yield %stopk : i1
        }
        scf.condition(%go) %k : i64
      } do {
      ^bb0(%k2: i64):
        %k3 = arith.addi %k2, %c1 : i64
        scf.yield %k3 : i64
      }
    }
    %fs2 = func.call @vtd_r32(%u, %c52) : (!llvm.ptr, i64) -> i64
    %pfo0 = arith.andi %fs2, %c1 : i64
    %pfo = arith.cmpi ne, %pfo0, %c0 : i64
    scf.if %pfo {
      func.call @vtd_w32(%u, %c52, %c1) : (!llvm.ptr, i64, i64) -> ()
      %m = llvm.mlir.addressof @m_ovf : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %c168 = arith.constant 168 : i64
      %ix = layout.load %u, @vtd_unit::@index : !llvm.ptr -> i64
      llvm.call @putu64(%ix) : (i64) -> ()
      func.call @vtd_nl() : () -> ()
    }
    return
  }

  // Reaps every unit's fault log.
  func.func private @reap_all() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %l = llvm.mlir.addressof @fault_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    %n = func.call @vtd_count() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
      %nfr = layout.load %u, @vtd_unit::@nfr : !llvm.ptr -> i64
      %ready = arith.cmpi ne, %nfr, %c0 : i64
      scf.if %ready {
        func.call @reap(%u) : (!llvm.ptr) -> ()
      }
    }
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Fault event interrupt (CPU 0).
  func.func private @fault_irq(%ctx: !llvm.ptr) {
    func.call @reap_all() : () -> ()
    return
  }

  // Reads VER, CAP and ECAP, turns off whatever a previous owner left on
  // (TE, QIE, IRE, CFI) and the protected memory regions (PMEN.EPM when
  // CAP.PLMR or CAP.PHMR), records the fault-record and IOTLB register
  // offsets.  0 | -ETIMEDOUT.
  func.func private @unit_quiesce(%u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c96 = arith.constant 96 : i64
    %c100 = arith.constant 100 : i64
    %c1023 = arith.constant 1023 : i64
    %true = arith.constant true
    %false = arith.constant false
    %etime = arith.constant -110 : i64
    %ver = func.call @vtd_r32(%u, %c0) : (!llvm.ptr, i64) -> i64
    %cap = func.call @vtd_r64(%u, %c8) : (!llvm.ptr, i64) -> i64
    %ecap = func.call @vtd_r64(%u, %c16) : (!llvm.ptr, i64) -> i64
    layout.store %ver, %u, @vtd_unit::@ver : i64, !llvm.ptr
    layout.store %cap, %u, @vtd_unit::@cap : i64, !llvm.ptr
    layout.store %ecap, %u, @vtd_unit::@ecap : i64, !llvm.ptr
    %fo0 = arith.shrui %cap, %c24 : i64
    %fo1 = arith.andi %fo0, %c1023 : i64
    %fro = arith.muli %fo1, %c16 : i64
    layout.store %fro, %u, @vtd_unit::@fro : i64, !llvm.ptr
    %io0 = arith.shrui %ecap, %c8 : i64
    %io1 = arith.andi %io0, %c1023 : i64
    %iro = arith.muli %io1, %c16 : i64
    layout.store %iro, %u, @vtd_unit::@iotlb_off : i64, !llvm.ptr
    // TE 31 | QIE 26 | IRE 25 | CFI 23
    %on = arith.constant 2273312768 : i64
    %gs = func.call @vtd_r32(%u, %c28) : (!llvm.ptr, i64) -> i64
    %act0 = arith.andi %gs, %on : i64
    %act = arith.cmpi ne, %act0, %c0 : i64
    layout.store %c0, %u, @vtd_unit::@gcmd : i64, !llvm.ptr
    %q = scf.if %act -> (i1) {
      func.call @vtd_w32(%u, %c24, %c0) : (!llvm.ptr, i64, i64) -> ()
      %ok = func.call @vtd_poll(%u, %c28, %false, %on, %c0) : (!llvm.ptr, i64, i1, i64, i64) -> i1
      scf.yield %ok : i1
    } else {
      scf.yield %true : i1
    }
    %plm = arith.andi %cap, %c96 : i64
    %hasp = arith.cmpi ne, %plm, %c0 : i64
    %q2 = scf.if %hasp -> (i1) {
      %epm = arith.constant 2147483648 : i64
      %pv = func.call @vtd_r32(%u, %c100) : (!llvm.ptr, i64) -> i64
      %en0 = arith.andi %pv, %epm : i64
      %en = arith.cmpi ne, %en0, %c0 : i64
      %ok2 = scf.if %en -> (i1) {
        func.call @vtd_w32(%u, %c100, %c0) : (!llvm.ptr, i64, i64) -> ()
        %x = func.call @vtd_poll(%u, %c100, %false, %c1, %c0) : (!llvm.ptr, i64, i1, i64, i64) -> i1
        scf.yield %x : i1
      } else {
        scf.yield %true : i1
      }
      scf.yield %ok2 : i1
    } else {
      scf.yield %true : i1
    }
    %quiet = arith.andi %q, %q2 : i1
    %r = arith.select %quiet, %c0, %etime : i64
    return %r : i64
  }

  // Clears stale fault records and points the fault event interrupt at
  // vector `vec` of CPU 0 (FEDATA, FEADDR, FEUADDR, FECTL.IM = 0); with no
  // vector (vec < 0) the event stays masked and faults are only reaped by
  // vtd_faults.
  func.func private @unit_faults(%u: !llvm.ptr, %vec: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %c68 = arith.constant 68 : i64
    %c255 = arith.constant 255 : i64
    %im = arith.constant 2147483648 : i64
    %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
    %nf0 = arith.shrui %cap, %c40 : i64
    %nf1 = arith.andi %nf0, %c255 : i64
    %nfr = arith.addi %nf1, %c1 : i64
    func.call @vtd_w32(%u, %c56, %im) : (!llvm.ptr, i64, i64) -> ()
    %l = llvm.mlir.addressof @fault_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    layout.store %nfr, %u, @vtd_unit::@nfr : i64, !llvm.ptr
    func.call @reap(%u) : (!llvm.ptr) -> ()
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    %hasv = arith.cmpi sge, %vec, %c0 : i64
    scf.if %hasv {
      %apic = llvm.call @cpu_apic_id(%c0) : (i64) -> i64
      %as = arith.shli %apic, %c12 : i64
      %msi = arith.constant 4276092928 : i64
      %fea = arith.ori %msi, %as : i64
      func.call @vtd_w32(%u, %c60, %vec) : (!llvm.ptr, i64, i64) -> ()
      func.call @vtd_w32(%u, %c64, %fea) : (!llvm.ptr, i64, i64) -> ()
      func.call @vtd_w32(%u, %c68, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @vtd_w32(%u, %c56, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Queued invalidation when ECAP.QI: IQT 0, IQA = queue | DW (256-bit
  // descriptors in scalable mode) | QS 0 (one page), then QIE.
  // 0 | -ENOMEM | -ETIMEDOUT.
  func.func private @unit_qi(%u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c136 = arith.constant 136 : i64
    %c144 = arith.constant 144 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %ecap = layout.load %u, @vtd_unit::@ecap : !llvm.ptr -> i64
    %qi0 = arith.andi %ecap, %c2 : i64
    %hasqi = arith.cmpi ne, %qi0, %c0 : i64
    %r = scf.if %hasqi -> (i64) {
      %iq = func.call @vtd_pt_new() : () -> i64
      // Slot status words (io/vtd_inv.mlir), all FREE.
      %dsz = layout.load %u, @vtd_unit::@dsz : !llvm.ptr -> i64
      %c4096 = arith.constant 4096 : i64
      %nslots = arith.divui %c4096, %dsz : i64
      %c4 = arith.constant 4 : i64
      %stb = arith.muli %nslots, %c4 : i64
      %stp = llvm.call @alloc_zeroed(%stb) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %gotq = arith.cmpi ne, %iq, %c0 : i64
      %gots = llvm.icmp "ne" %stp, %null : !llvm.ptr
      %got = arith.andi %gotq, %gots : i1
      %x = scf.if %got -> (i64) {
        layout.store %iq, %u, @vtd_unit::@iq : i64, !llvm.ptr
        layout.store %c0, %u, @vtd_unit::@iq_tail : i64, !llvm.ptr
        // One slot stays unused so IQT never reaches IQH.
        layout.store %stp, %u, @vtd_unit::@iq_status : !llvm.ptr, !llvm.ptr
        %nfree = arith.subi %nslots, %c1 : i64
        layout.store %nfree, %u, @vtd_unit::@iq_free : i64, !llvm.ptr
        layout.store %c0, %u, @vtd_unit::@iq_fhead : i64, !llvm.ptr
        func.call @vtd_w64(%u, %c136, %c0) : (!llvm.ptr, i64, i64) -> ()
        %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
        %dw = arith.constant 2048 : i64
        %dwb = arith.select %sm, %dw, %c0 : i64
        %av = arith.ori %iq, %dwb : i64
        func.call @vtd_w64(%u, %c144, %av) : (!llvm.ptr, i64, i64) -> ()
        %qie = arith.constant 67108864 : i64
        %e = func.call @vtd_gcmd_set(%u, %qie, %true) : (!llvm.ptr, i64, i1) -> i64
        %okq = arith.cmpi eq, %e, %c0 : i64
        scf.if %okq {
          layout.store %c1, %u, @vtd_unit::@qi_on : i64, !llvm.ptr
        }
        scf.yield %e : i64
      } else {
        %pq = llvm.inttoptr %iq : i64 to !llvm.ptr
        llvm.call @free(%pq) : (!llvm.ptr) -> ()
        llvm.call @free(%stp) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Empty root table (every requester blocked until a domain is attached),
  // the number of domain ids (CAP.ND) and the IOVA width of the unit's
  // domains.  0 | -ENOMEM.
  func.func private @unit_root(%u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c63 = arith.constant 63 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %root = func.call @vtd_pt_new() : () -> i64
    %noroot = arith.cmpi eq, %root, %c0 : i64
    %r = scf.if %noroot -> (i64) {
      scf.yield %enomem : i64
    } else {
      func.call @vtd_cache_flush(%u, %root, %c4096) : (!llvm.ptr, i64, i64) -> ()
      layout.store %root, %u, @vtd_unit::@root : i64, !llvm.ptr
      %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
      %nd0 = arith.andi %cap, %c7 : i64
      %nd1 = arith.muli %nd0, %c2 : i64
      %nd2 = arith.addi %nd1, %c4 : i64
      %nd = arith.shli %c1, %nd2 : i64
      layout.store %nd, %u, @vtd_unit::@ndid : i64, !llvm.ptr
      %levels = layout.load %u, @vtd_unit::@levels : !llvm.ptr -> i64
      %lw = arith.muli %levels, %c9 : i64
      %w0 = arith.addi %lw, %c12 : i64
      // Second-stage input addresses are limited to CAP.MGAW + 1 bits.
      %c16 = arith.constant 16 : i64
      %mg0 = arith.shrui %cap, %c16 : i64
      %mg1 = arith.andi %mg0, %c63 : i64
      %mgaw = arith.addi %mg1, %c1 : i64
      %wsl = arith.minui %w0, %mgaw : i64
      %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
      %w = arith.select %sm, %w0, %wsl : i64
      layout.store %w, %u, @vtd_unit::@width : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // RTADDR (TTM 01 in scalable mode) and SRTP, global context-cache
  // (+ PASID-cache) and IOTLB invalidation, write-buffer flush when
  // CAP.RWBF, then TE.
  func.func private @unit_enable(%u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
    %root = layout.load %u, @vtd_unit::@root : !llvm.ptr -> i64
    %ttm = arith.constant 1024 : i64
    %t = arith.select %sm, %ttm, %c0 : i64
    %ra = arith.ori %root, %t : i64
    func.call @vtd_w64(%u, %c32, %ra) : (!llvm.ptr, i64, i64) -> ()
    %srtp = arith.constant 1073741824 : i64
    %e1 = func.call @vtd_gcmd_once(%u, %srtp, %true) : (!llvm.ptr, i64, i1) -> i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    %e2 = scf.if %ok1 -> (i64) {
      %x = func.call @vtd_inv_ctx(%u, %m1, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e1 : i64
    }
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    %e3 = scf.if %ok2 -> (i64) {
      %x = func.call @vtd_inv_tlb(%u, %true, %c0) : (!llvm.ptr, i1, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e2 : i64
    }
    %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
    %c16b = arith.constant 16 : i64
    %rw = arith.andi %cap, %c16b : i64
    %rwbf = arith.cmpi ne, %rw, %c0 : i64
    %ok3 = arith.cmpi eq, %e3, %c0 : i64
    %dowb = arith.andi %ok3, %rwbf : i1
    %e4 = scf.if %dowb -> (i64) {
      %wbf = arith.constant 134217728 : i64
      %x = func.call @vtd_gcmd_once(%u, %wbf, %false) : (!llvm.ptr, i64, i1) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e3 : i64
    }
    %ok4 = arith.cmpi eq, %e4, %c0 : i64
    %e5 = scf.if %ok4 -> (i64) {
      %te = arith.constant 2147483648 : i64
      %x = func.call @vtd_gcmd_set(%u, %te, %true) : (!llvm.ptr, i64, i1) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e4 : i64
    }
    return %e5 : i64
  }

  // Brings up unit u (`top`: highest address the domains must reach, `vec`:
  // fault event vector).
  // 0, or an errno after which the unit is off (mode 0).
  func.func private @unit_init(%u: !llvm.ptr, %top: i64, %vec: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %enotsup = arith.constant -95 : i64
    %e0 = func.call @unit_quiesce(%u) : (!llvm.ptr) -> i64
    %ok0 = arith.cmpi eq, %e0, %c0 : i64
    %e1 = scf.if %ok0 -> (i64) {
      func.call @unit_faults(%u, %vec) : (!llvm.ptr, i64) -> ()
      %levels = func.call @pick_mode(%u, %top) : (!llvm.ptr, i64) -> i64
      layout.store %levels, %u, @vtd_unit::@levels : i64, !llvm.ptr
      %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
      %c16 = arith.constant 16 : i64
      %c32 = arith.constant 32 : i64
      %dsz = arith.select %sm, %c32, %c16 : i64
      layout.store %dsz, %u, @vtd_unit::@dsz : i64, !llvm.ptr
      %none = arith.cmpi eq, %levels, %c0 : i64
      %x = arith.select %none, %enotsup, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %e0 : i64
    }
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    %e2 = scf.if %ok1 -> (i64) {
      %x = func.call @unit_qi(%u) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e1 : i64
    }
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    %e4 = scf.if %ok2 -> (i64) {
      %x = func.call @unit_root(%u) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e2 : i64
    }
    %ok4 = arith.cmpi eq, %e4, %c0 : i64
    %e5 = scf.if %ok4 -> (i64) {
      %x = func.call @unit_enable(%u) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e4 : i64
    }
    %bad5 = arith.cmpi ne, %e5, %c0 : i64
    scf.if %bad5 {
      // Off again: GCMD 0 (TE and QIE clear), mode 0.
      layout.store %c0, %u, @vtd_unit::@gcmd : i64, !llvm.ptr
      func.call @vtd_w32(%u, %c24, %c0) : (!llvm.ptr, i64, i64) -> ()
      layout.store %c0, %u, @vtd_unit::@mode : i64, !llvm.ptr
      layout.store %c0, %u, @vtd_unit::@qi_on : i64, !llvm.ptr
    }
    return %e5 : i64
  }

  // "vtd: unit N at B ver V cap C ecap E: <mode>, L levels, per-device
  // domains, <invalidation>" or "... failed, error E".
  func.func private @report(%u: !llvm.ptr, %err: i64) {
    %c0 = arith.constant 0 : i64
    func.call @say_unit(%u) : (!llvm.ptr) -> ()
    %mat = llvm.mlir.addressof @m_at : !llvm.ptr
    llvm.call @puts(%mat) : (!llvm.ptr) -> ()
    %base = layout.load %u, @vtd_unit::@base : !llvm.ptr -> i64
    llvm.call @puthex(%base) : (i64) -> ()
    %mv = llvm.mlir.addressof @m_ver : !llvm.ptr
    llvm.call @puts(%mv) : (!llvm.ptr) -> ()
    %ver = layout.load %u, @vtd_unit::@ver : !llvm.ptr -> i64
    llvm.call @puthex(%ver) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_cap : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
    llvm.call @puthex(%cap) : (i64) -> ()
    %me = llvm.mlir.addressof @m_ecap : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    %ecap = layout.load %u, @vtd_unit::@ecap : !llvm.ptr -> i64
    llvm.call @puthex(%ecap) : (i64) -> ()
    %ok = arith.cmpi eq, %err, %c0 : i64
    scf.if %ok {
      %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
      %mfl = llvm.mlir.addressof @m_fl : !llvm.ptr
      %msl = llvm.mlir.addressof @m_sl : !llvm.ptr
      %mm = llvm.select %sm, %mfl, %msl : i1, !llvm.ptr
      llvm.call @puts(%mm) : (!llvm.ptr) -> ()
      %lv = layout.load %u, @vtd_unit::@levels : !llvm.ptr -> i64
      llvm.call @putu64(%lv) : (i64) -> ()
      %ml = llvm.mlir.addressof @m_levels : !llvm.ptr
      llvm.call @puts(%ml) : (!llvm.ptr) -> ()
      %qi = func.call @vtd_has_qi(%u) : (!llvm.ptr) -> i1
      %mq = llvm.mlir.addressof @m_qi : !llvm.ptr
      %mr = llvm.mlir.addressof @m_regq : !llvm.ptr
      %mi = llvm.select %qi, %mq, %mr : i1, !llvm.ptr
      llvm.call @puts(%mi) : (!llvm.ptr) -> ()
      func.call @vtd_nl() : () -> ()
    } else {
      %mf = llvm.mlir.addressof @m_failed : !llvm.ptr
      llvm.call @puts(%mf) : (!llvm.ptr) -> ()
      %pos = arith.subi %c0, %err : i64
      llvm.call @putu64(%pos) : (i64) -> ()
      func.call @vtd_nl() : () -> ()
    }
    return
  }

  // Brings up one unit (a child of vtd_init's work.group): a = {unit, top,
  // fault vector, result}; the register window above 4 GiB is mapped
  // first; result 1 when the unit translates.
  func.func private @unit_task(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4g = arith.constant 4294967296 : i64
    %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %a3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %ui = llvm.load %a : !llvm.ptr -> i64
    %u = llvm.inttoptr %ui : i64 to !llvm.ptr
    %top = llvm.load %a1 : !llvm.ptr -> i64
    %vec = llvm.load %a2 : !llvm.ptr -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %base = layout.load %u, @vtd_unit::@base : !llvm.ptr -> i64
    %span = layout.load %u, @vtd_unit::@span : !llvm.ptr -> i64
    %high = arith.cmpi uge, %base, %c4g : i64
    %mapped = scf.if %high -> (i64) {
      %uc = layout.constant @MEMTYPE_UC
      %pm = llvm.call @paging_map(%base, %span, %uc) : (i64, i64, i64) -> i64
      %enomem = arith.constant -12 : i64
      %bad = arith.cmpi ne, %pm, %c0 : i64
      %pe = arith.select %bad, %enomem, %c0 : i64
      scf.yield %pe : i64
    } else {
      scf.yield %c0 : i64
    }
    %okm = arith.cmpi eq, %mapped, %c0 : i64
    %e = scf.if %okm -> (i64) {
      %x = func.call @unit_init(%u, %top, %vec) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %mapped : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    layout.store %dt, %u, @vtd_unit::@up_ns : i64, !llvm.ptr
    func.call @report(%u, %e) : (!llvm.ptr, i64) -> ()
    %good = arith.cmpi eq, %e, %c0 : i64
    %one = arith.select %good, %c1, %c0 : i64
    llvm.store %one, %a3 : i64, !llvm.ptr
    return %c0 : i64
  }

  //===-- API -------------------------------------------------------------===//

  func.func @vtd_init() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4g = arith.constant 4294967296 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %gd = llvm.mlir.addressof @acpi_dmar_ptr : !llvm.ptr
    %dmar = llvm.load %gd : !llvm.ptr -> i64
    %has = arith.cmpi ne, %dmar, %c0 : i64
    %r = scf.if %has -> (i64) {
      func.call @parse_dmar(%dmar) : (i64) -> ()
      %ge = llvm.mlir.addressof @acpi_ecam : !llvm.ptr
      %ecam = llvm.load %ge : !llvm.ptr -> i64
      %hasecam = arith.cmpi ne, %ecam, %c0 : i64
      // Tables reach 39 bits at least (the IOVA space) and every RMRR.
      %rt = func.call @vtd_rmrr_top() : () -> i64
      %top = arith.maxui %rt, %c4g : i64
      %v = llvm.call @irq_vector_alloc(%c0) : (i64) -> i64
      %hv = arith.cmpi sge, %v, %c0 : i64
      %vec = scf.if %hv -> (i64) {
        %hp = work.fn_addr @fault_irq
        %rg = llvm.call @irq_register(%c0, %v, %hp, %null) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %rok = arith.cmpi eq, %rg, %c0 : i64
        %m1 = arith.constant -1 : i64
        %vv = arith.select %rok, %v, %m1 : i64
        scf.yield %vv : i64
      } else {
        scf.yield %v : i64
      }
      // Units are independent: one work.group child per reachable unit
      // brings it up ({unit, top, vector, result} per unit), the
      // unreachable ones are reported here.
      %n = func.call @vtd_count() : () -> i64
      %ti0 = llvm.call @monotonic_ns() : () -> i64
      %c4 = arith.constant 4 : i64
      %c32 = arith.constant 32 : i64
      %args = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
      %g = work.group_new
      scf.for %i = %c0 to %n step %c1 : i64 {
        %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
        %b = arith.muli %i, %c4 : i64
        %a = llvm.getelementptr %args[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %a3 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
        %ui = llvm.ptrtoint %u : !llvm.ptr to i64
        llvm.store %ui, %a : i64, !llvm.ptr
        llvm.store %top, %a1 : i64, !llvm.ptr
        llvm.store %vec, %a2 : i64, !llvm.ptr
        llvm.store %c0, %a3 : i64, !llvm.ptr
        %seg = layout.load %u, @vtd_unit::@segment : !llvm.ptr -> i64
        %s0 = arith.cmpi eq, %seg, %c0 : i64
        %reach = arith.andi %s0, %hasecam : i1
        scf.if %reach {
          work.group_spawn %g, @unit_task(%a) io
        } else {
          func.call @say_unit(%u) : (!llvm.ptr) -> ()
          %ms = llvm.mlir.addressof @m_seg : !llvm.ptr
          llvm.call @puts(%ms) : (!llvm.ptr) -> ()
          llvm.call @putu64(%seg) : (i64) -> ()
          %mn = llvm.mlir.addressof @m_noecam : !llvm.ptr
          llvm.call @puts(%mn) : (!llvm.ptr) -> ()
        }
      }
      work.group_wait %g
      %ti1 = llvm.call @monotonic_ns() : () -> i64
      %tid = arith.subi %ti1, %ti0 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
        layout.store %tid, %u, @vtd_unit::@init_ns : i64, !llvm.ptr
      }
      %en = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %b = arith.muli %i, %c4 : i64
        %c3 = arith.constant 3 : i64
        %b3 = arith.addi %b, %c3 : i64
        %rp = llvm.getelementptr %args[%b3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %one = llvm.load %rp : !llvm.ptr -> i64
        %acc1 = arith.addi %acc, %one : i64
        scf.yield %acc1 : i64
      }
      %ir = func.call @vtd_ir_enable() : () -> i64
      scf.yield %en : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @vtd_units() -> i64 {
    %n = func.call @vtd_count() : () -> i64
    return %n : i64
  }

  func.func @vtd_unit_info(%i: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %c28 = arith.constant 28 : i64
    %enodev = arith.constant -19 : i64
    %n = func.call @vtd_count() : () -> i64
    %in = arith.cmpi ult, %i, %n : i64
    %c13 = arith.constant 13 : i64
    %kin = arith.cmpi ule, %k, %c13 : i64
    %ok = arith.andi %in, %kin : i1
    %r = scf.if %ok -> (i64) {
      %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
      %live = arith.cmpi eq, %k, %c0 : i64
      %x = scf.if %live -> (i64) {
        %g = func.call @vtd_r32(%u, %c28) : (!llvm.ptr, i64) -> i64
        scf.yield %g : i64
      } else {
        // Field of each k (0 is read live above).
        %o1 = layout.offset @vtd_unit::@cap
        %o2 = layout.offset @vtd_unit::@ecap
        %o3 = layout.offset @vtd_unit::@mode
        %o4 = layout.offset @vtd_unit::@levels
        %o5 = layout.offset @vtd_unit::@rids
        %o6 = layout.offset @vtd_unit::@base
        %o7 = layout.offset @vtd_unit::@ver
        %o8 = layout.offset @vtd_unit::@walks
        %o9 = layout.offset @vtd_unit::@leaf_lines
        %o10 = layout.offset @vtd_unit::@dflush
        %o11 = layout.offset @vtd_unit::@dflush_joined
        %o12 = layout.offset @vtd_unit::@up_ns
        %o13 = layout.offset @vtd_unit::@init_ns
        %offs = vector.from_elements %o1, %o1, %o2, %o3, %o4, %o5, %o6, %o7, %o8, %o9, %o10, %o11, %o12, %o13 : vector<14xi64>
        %ki = arith.index_cast %k : i64 to index
        %off = vector.extract %offs[%ki] : i64 from vector<14xi64>
        %fp = llvm.getelementptr %u[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %fp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %v : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  func.func @vtd_owner(%rid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %idx = func.call @owner(%rid) : (i64) -> i64
    %has = arith.cmpi sge, %idx, %c0 : i64
    %r = scf.if %has -> (i64) {
      %u = func.call @vtd_unit_at(%idx) : (i64) -> !llvm.ptr
      %mode = layout.load %u, @vtd_unit::@mode : !llvm.ptr -> i64
      %on = arith.cmpi ne, %mode, %c0 : i64
      %x = arith.select %on, %idx, %enodev : i64
      scf.yield %x : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  func.func @vtd_faults() -> i64 {
    func.call @reap_all() : () -> ()
    %g = llvm.mlir.addressof @nfaults : !llvm.ptr
    %n = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }
}
