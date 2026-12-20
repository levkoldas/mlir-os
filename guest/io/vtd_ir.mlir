// VT-d interrupt remapping (io/vtd_ir.mlir): the remapping table and its
// entries.
//
// Interrupt remapping (Ch. 5): when DMAR flags bit 0 (INTR_REMAP) is set
// and every enabled unit has ECAP.IR and QI, one interrupt remapping table
// of 4096 entries (IRTA.S = 11, xAPIC destinations: EIME = 0) is shared by
// all units.  After SIRTP and a global interrupt entry cache invalidation
// the routed I/O APIC pins are masked (ioapic_quiesce), IRE is set on each
// unit (compatibility-format interrupts stay blocked: CFI = 0) and the pins
// are re-programmed in remappable format (ioapic_reroute).  IRTEs (§9.10):
// present, physical destination, fixed delivery, trigger mode from the
// route, vector, DST = APIC id << 8; source validation (SVT = 01, SQ = 00)
// against the requester id when known.  Remappable MSI/MSI-X messages
// (§5.1.2.2): address 0xFEE00000 | handle[14:0] << 5 | 1 << 4 (remappable)
// | handle[15] << 2, SHV = 0, data 0 (io/pci.mlir).  Remappable I/O APIC
// RTEs (§5.1.5.1): handle[14:0] in bits 63:49, format bit 48, handle[15] in
// bit 11, vector, polarity and trigger as in the IRTE (io/ioapic.mlir).
//
// API (errors are negative errno values; requester ids are
// bus << 8 | device << 3 | function):
//
//   vtd_page_size(rid, iova) -> bytes of the leaf mapping iova | errno
//   vtd_ir_enabled() -> i1
//   vtd_irte_alloc(n) -> first of n consecutive entries | -ENODEV | -EINVAL
//       | -ENOSPC
//   vtd_irte_free(first, n) -> 0|err   entries cleared and invalidated
//   vtd_irte_set(index, sid, apic, vector, mode) -> 0|err   sid < 0: no
//       source validation; mode bit 1 level-triggered, bit 2 NMI delivery
//       (the vector is then ignored)
//   vtd_irte_get(index, out) -> 0|-EINVAL   out[0..1] = the IRTE
module {
  llvm.mlir.global external @acpi_dmar_flags() : i64
  llvm.mlir.global external @vtd_scopes() : !llvm.array<320 x i64>
  llvm.mlir.global external @vtd_nscopes() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @ioapic_quiesce()
  llvm.func @ioapic_reroute() -> i64
  func.func private @vtd_mget(i64) -> i64
  func.func private @vtd_mset(i64, i64)
  func.func private @vtd_gget(!llvm.ptr, i64) -> i64
  func.func private @vtd_bit_get(!llvm.ptr, i64) -> i1
  func.func private @vtd_bit_put(!llvm.ptr, i64, i1)
  func.func private @vtd_unit_at(i64) -> !llvm.ptr
  func.func private @vtd_count() -> i64
  func.func private @vtd_w64(!llvm.ptr, i64, i64)
  func.func private @vtd_nl()
  func.func private @vtd_cache_flush(!llvm.ptr, i64, i64)
  func.func private @vtd_gcmd_set(!llvm.ptr, i64, i1) -> i64
  func.func private @vtd_gcmd_once(!llvm.ptr, i64, i1) -> i64
  func.func private @vtd_has_qi(!llvm.ptr) -> i1
  func.func private @vtd_inv_iec(!llvm.ptr, i64) -> i64

  llvm.mlir.global internal @ir_on(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @irt(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @irt_map(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @irt_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_ir("vtd: interrupt remapping on, \00")
  llvm.mlir.global internal constant @m_irents(" entries\0A\00")
  llvm.mlir.global internal constant @m_irfail("vtd: interrupt remapping failed, error \00")

  // Interrupt remapping on every enabled unit (see the header).  0 when it
  // is on or not available, else the errno (remapping then stays off).
  func.func @vtd_ir_enable() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c184 = arith.constant 184 : i64
    %m1 = arith.constant -1 : i64
    %bytes = arith.constant 65536 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %false = arith.constant false
    %n = func.call @vtd_count() : () -> i64
    %gfl = llvm.mlir.addressof @acpi_dmar_flags : !llvm.ptr
    %dflags = llvm.load %gfl : !llvm.ptr -> i64
    %irflag0 = arith.andi %dflags, %c1 : i64
    %irflag = arith.cmpi ne, %irflag0, %c0 : i64
    // Every enabled unit needs ECAP.IR and queued invalidation.
    %elig:2 = scf.for %i = %c0 to %n step %c1 iter_args(%all = %true, %any = %false) -> (i1, i1) : i64 {
      %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
      %mode = layout.load %u, @vtd_unit::@mode : !llvm.ptr -> i64
      %on = arith.cmpi ne, %mode, %c0 : i64
      %ecap = layout.load %u, @vtd_unit::@ecap : !llvm.ptr -> i64
      %ir0 = arith.andi %ecap, %c8 : i64
      %ir = arith.cmpi ne, %ir0, %c0 : i64
      %qi = func.call @vtd_has_qi(%u) : (!llvm.ptr) -> i1
      %cap = arith.andi %ir, %qi : i1
      %ok = arith.select %on, %cap, %true : i1
      %all1 = arith.andi %all, %ok : i1
      %any1 = arith.ori %any, %on : i1
      scf.yield %all1, %any1 : i1, i1
    }
    %e0 = arith.andi %elig#0, %elig#1 : i1
    %eligible = arith.andi %e0, %irflag : i1
    %r = scf.if %eligible -> (i64) {
      %tp = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %tbl = llvm.ptrtoint %tp : !llvm.ptr to i64
      %got = arith.cmpi ne, %tbl, %c0 : i64
      %x = scf.if %got -> (i64) {
        %gi = llvm.mlir.addressof @irt : !llvm.ptr
        llvm.store %tbl, %gi : i64, !llvm.ptr
        // IRTA = table | S (2^(S+1) entries); SIRTP; global IEC.
        %irta = arith.ori %tbl, %c11 : i64
        %e1 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
          %mode = layout.load %u, @vtd_unit::@mode : !llvm.ptr -> i64
          %on = arith.cmpi ne, %mode, %c0 : i64
          %clean = arith.cmpi eq, %err, %c0 : i64
          %doit = arith.andi %on, %clean : i1
          %y = scf.if %doit -> (i64) {
            func.call @vtd_cache_flush(%u, %tbl, %bytes) : (!llvm.ptr, i64, i64) -> ()
            func.call @vtd_w64(%u, %c184, %irta) : (!llvm.ptr, i64, i64) -> ()
            %sirtp = arith.constant 16777216 : i64
            %a = func.call @vtd_gcmd_once(%u, %sirtp, %true) : (!llvm.ptr, i64, i1) -> i64
            %aok = arith.cmpi eq, %a, %c0 : i64
            %b = scf.if %aok -> (i64) {
              %z = func.call @vtd_inv_iec(%u, %m1) : (!llvm.ptr, i64) -> i64
              scf.yield %z : i64
            } else {
              scf.yield %a : i64
            }
            scf.yield %b : i64
          } else {
            scf.yield %err : i64
          }
          scf.yield %y : i64
        }
        %ok1 = arith.cmpi eq, %e1, %c0 : i64
        %e2 = scf.if %ok1 -> (i64) {
          llvm.call @ioapic_quiesce() : () -> ()
          %ire = arith.constant 33554432 : i64
          %e3 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
            %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
            %mode = layout.load %u, @vtd_unit::@mode : !llvm.ptr -> i64
            %on = arith.cmpi ne, %mode, %c0 : i64
            %clean = arith.cmpi eq, %err, %c0 : i64
            %doit = arith.andi %on, %clean : i1
            %y = scf.if %doit -> (i64) {
              %a = func.call @vtd_gcmd_set(%u, %ire, %true) : (!llvm.ptr, i64, i1) -> i64
              %aok = arith.cmpi eq, %a, %c0 : i64
              scf.if %aok {
                layout.store %c1, %u, @vtd_unit::@ir_on : i64, !llvm.ptr
              }
              scf.yield %a : i64
            } else {
              scf.yield %err : i64
            }
            scf.yield %y : i64
          }
          %ok3 = arith.cmpi eq, %e3, %c0 : i64
          scf.if %ok3 {
            %go = llvm.mlir.addressof @ir_on : !llvm.ptr
            llvm.store %c1, %go atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          } else {
            scf.for %i = %c0 to %n step %c1 : i64 {
              %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
              %irs = layout.load %u, @vtd_unit::@ir_on : !llvm.ptr -> i64
              %was = arith.cmpi ne, %irs, %c0 : i64
              scf.if %was {
                %off = func.call @vtd_gcmd_set(%u, %ire, %false) : (!llvm.ptr, i64, i1) -> i64
                layout.store %c0, %u, @vtd_unit::@ir_on : i64, !llvm.ptr
              }
            }
          }
          %rr = llvm.call @ioapic_reroute() : () -> i64
          %e4 = arith.select %ok3, %rr, %e3 : i64
          scf.yield %e4 : i64
        } else {
          scf.yield %e1 : i64
        }
        scf.yield %e2 : i64
      } else {
        scf.yield %enomem : i64
      }
      %ok = arith.cmpi eq, %x, %c0 : i64
      scf.if %ok {
        %m = llvm.mlir.addressof @m_ir : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %ents = arith.constant 4096 : i64
        llvm.call @putu64(%ents) : (i64) -> ()
        %me = llvm.mlir.addressof @m_irents : !llvm.ptr
        llvm.call @puts(%me) : (!llvm.ptr) -> ()
      } else {
        %m = llvm.mlir.addressof @m_irfail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %x : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        func.call @vtd_nl() : () -> ()
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @vtd_ir_enabled() -> i1 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @ir_on : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = arith.cmpi ne, %v, %c0 : i64
    return %r : i1
  }

  func.func @vtd_irte_alloc(%n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %m1 = arith.constant -1 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %true = arith.constant true
    %on = func.call @vtd_ir_enabled() : () -> i1
    %pos = arith.cmpi ugt, %n, %c0 : i64
    %fits = arith.cmpi ule, %n, %c4096 : i64
    %valid = arith.andi %pos, %fits : i1
    %r = scf.if %on -> (i64) {
      %x = scf.if %valid -> (i64) {
        %gm = llvm.mlir.addressof @irt_map : !llvm.ptr
        %l = llvm.mlir.addressof @irt_lock : !llvm.ptr
        %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
        %w:3 = scf.while (%i = %c0, %run = %c0, %found = %m1) : (i64, i64, i64) -> (i64, i64, i64) {
          %more = arith.cmpi ult, %i, %c4096 : i64
          %none = arith.cmpi slt, %found, %c0 : i64
          %go = arith.andi %more, %none : i1
          scf.condition(%go) %i, %run, %found : i64, i64, i64
        } do {
        ^bb0(%j: i64, %rn: i64, %fd: i64):
          %used = func.call @vtd_bit_get(%gm, %j) : (!llvm.ptr, i64) -> i1
          %r1 = arith.addi %rn, %c1 : i64
          %run2 = arith.select %used, %c0, %r1 : i64
          %hit = arith.cmpi eq, %run2, %n : i64
          %j1 = arith.addi %j, %c1 : i64
          %st = arith.subi %j1, %n : i64
          %f = arith.select %hit, %st, %m1 : i64
          scf.yield %j1, %run2, %f : i64, i64, i64
        }
        %got = arith.cmpi sge, %w#2, %c0 : i64
        scf.if %got {
          %end = arith.addi %w#2, %n : i64
          scf.for %k = %w#2 to %end step %c1 : i64 {
            func.call @vtd_bit_put(%gm, %k, %true) : (!llvm.ptr, i64, i1) -> ()
          }
        }
        func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
        %res = arith.select %got, %w#2, %enospc : i64
        scf.yield %res : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }

  // Invalidates IRTE `index` (every entry when index < 0) on every unit
  // with interrupt remapping.
  func.func private @iec_all(%index: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = func.call @vtd_count() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
      %ir = layout.load %u, @vtd_unit::@ir_on : !llvm.ptr -> i64
      %on = arith.cmpi ne, %ir, %c0 : i64
      %x = scf.if %on -> (i64) {
        %e = func.call @vtd_inv_iec(%u, %index) : (!llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %err, %c0 : i64
        %k = arith.select %ok, %e, %err : i64
        scf.yield %k : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Writes back IRT bytes [a, a + len) for every non-snooping unit.
  func.func private @irt_flush(%a: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = func.call @vtd_count() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %u = func.call @vtd_unit_at(%i) : (i64) -> !llvm.ptr
      %ir = layout.load %u, @vtd_unit::@ir_on : !llvm.ptr -> i64
      %on = arith.cmpi ne, %ir, %c0 : i64
      scf.if %on {
        func.call @vtd_cache_flush(%u, %a, %len) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // Address of IRTE i when interrupt remapping is on and i is allocated;
  // 0 otherwise.
  func.func private @irte_addr(%i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %on = func.call @vtd_ir_enabled() : () -> i1
    %in0 = arith.cmpi sge, %i, %c0 : i64
    %in1 = arith.cmpi ult, %i, %c4096 : i64
    %in = arith.andi %in0, %in1 : i1
    %ok = arith.andi %on, %in : i1
    %r = scf.if %ok -> (i64) {
      %gm = llvm.mlir.addressof @irt_map : !llvm.ptr
      %used = func.call @vtd_bit_get(%gm, %i) : (!llvm.ptr, i64) -> i1
      %gt = llvm.mlir.addressof @irt : !llvm.ptr
      %t = llvm.load %gt : !llvm.ptr -> i64
      %o = arith.muli %i, %c16 : i64
      %a = arith.addi %t, %o : i64
      %x = arith.select %used, %a, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @vtd_irte_free(%first: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %false = arith.constant false
    %end = arith.addi %first, %n : i64
    %gm = llvm.mlir.addressof @irt_map : !llvm.ptr
    %freed = scf.for %i = %first to %end step %c1 iter_args(%cnt = %c0) -> (i64) : i64 {
      %e = func.call @irte_addr(%i) : (i64) -> i64
      %live = arith.cmpi ne, %e, %c0 : i64
      %x = scf.if %live -> (i64) {
        func.call @vtd_mset(%e, %c0) : (i64, i64) -> ()
        %e8 = arith.addi %e, %c8 : i64
        func.call @vtd_mset(%e8, %c0) : (i64, i64) -> ()
        func.call @irt_flush(%e, %c16) : (i64, i64) -> ()
        %l = llvm.mlir.addressof @irt_lock : !llvm.ptr
        %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
        func.call @vtd_bit_put(%gm, %i, %false) : (!llvm.ptr, i64, i1) -> ()
        func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
        %c2 = arith.addi %cnt, %c1 : i64
        scf.yield %c2 : i64
      } else {
        scf.yield %cnt : i64
      }
      scf.yield %x : i64
    }
    %any = arith.cmpi ne, %freed, %c0 : i64
    %r = scf.if %any -> (i64) {
      %e = func.call @iec_all(%m1) : (i64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // IRTE: P | TM << 4 | DLM << 5 | vector << 16 | APIC id << 40 (xAPIC
  // DST[15:8]); mode bit 1 level (TM), bit 2 NMI (DLM 100, no vector);
  // high: SID | SVT 01 << 18 when sid >= 0.  A present entry whose source
  // changes is made not-present (and invalidated) before the new high half
  // is written; the low half is one 64-bit store.
  func.func @vtd_irte_set(%i: i64, %sid: i64, %apic: i64, %vec: i64, %mode: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %c255 = arith.constant 255 : i64
    %c65535 = arith.constant 65535 : i64
    %svt = arith.constant 262144 : i64
    %einval = arith.constant -22 : i64
    %e = func.call @irte_addr(%i) : (i64) -> i64
    %have = arith.cmpi ne, %e, %c0 : i64
    %c4m = arith.constant 4 : i64
    %nmib = arith.andi %mode, %c4m : i64
    %nmi = arith.cmpi ne, %nmib, %c0 : i64
    %vlo = arith.cmpi uge, %vec, %c16 : i64
    %vhi = arith.cmpi ule, %vec, %c255 : i64
    %aok = arith.cmpi ule, %apic, %c255 : i64
    %vin = arith.andi %vlo, %vhi : i1
    %v0 = arith.ori %vin, %nmi : i1
    %v1 = arith.andi %v0, %aok : i1
    %ok = arith.andi %have, %v1 : i1
    %r = scf.if %ok -> (i64) {
      %lvl0 = arith.shrui %mode, %c1 : i64
      %lvl = arith.andi %lvl0, %c1 : i64
      %c4 = arith.constant 4 : i64
      %tm4 = arith.shli %lvl, %c4 : i64
      %vs = arith.shli %vec, %c16 : i64
      %ds = arith.shli %apic, %c40 : i64
      %c5 = arith.constant 5 : i64
      %dlm = arith.shli %nmib, %c5 : i64
      %l00 = arith.ori %c1, %tm4 : i64
      %l0 = arith.ori %l00, %dlm : i64
      %l1 = arith.ori %l0, %vs : i64
      %lo = arith.ori %l1, %ds : i64
      %hasid = arith.cmpi sge, %sid, %c0 : i64
      %sm = arith.andi %sid, %c65535 : i64
      %hs = arith.ori %sm, %svt : i64
      %hi = arith.select %hasid, %hs, %c0 : i64
      %e8 = arith.addi %e, %c8 : i64
      %oldlo = func.call @vtd_mget(%e) : (i64) -> i64
      %oldhi = func.call @vtd_mget(%e8) : (i64) -> i64
      %op = arith.andi %oldlo, %c1 : i64
      %wasp = arith.cmpi ne, %op, %c0 : i64
      %diff = arith.cmpi ne, %oldhi, %hi : i64
      %clear = arith.andi %wasp, %diff : i1
      %e1 = scf.if %clear -> (i64) {
        func.call @vtd_mset(%e, %c0) : (i64, i64) -> ()
        func.call @irt_flush(%e, %c16) : (i64, i64) -> ()
        %x = func.call @iec_all(%i) : (i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      func.call @vtd_mset(%e8, %hi) : (i64, i64) -> ()
      func.call @vtd_mset(%e, %lo) : (i64, i64) -> ()
      func.call @irt_flush(%e, %c16) : (i64, i64) -> ()
      %e2 = func.call @iec_all(%i) : (i64) -> i64
      %ok1 = arith.cmpi eq, %e1, %c0 : i64
      %res = arith.select %ok1, %e2, %e1 : i64
      scf.yield %res : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @vtd_irte_get(%i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %e = func.call @irte_addr(%i) : (i64) -> i64
    %have = arith.cmpi ne, %e, %c0 : i64
    %r = scf.if %have -> (i64) {
      %lo = func.call @vtd_mget(%e) : (i64) -> i64
      %e8 = arith.addi %e, %c8 : i64
      %hi = func.call @vtd_mget(%e8) : (i64) -> i64
      llvm.store %lo, %out : i64, !llvm.ptr
      %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %hi, %o1 : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @vtd_msi_address(%i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %m15 = arith.constant 32767 : i64
    %base = arith.constant 4276092928 : i64
    %lo0 = arith.andi %i, %m15 : i64
    %lo = arith.shli %lo0, %c5 : i64
    %h0 = arith.shrui %i, %c15 : i64
    %h1 = arith.andi %h0, %c1 : i64
    %h = arith.shli %h1, %c2 : i64
    %a0 = arith.ori %base, %lo : i64
    %a1 = arith.ori %a0, %c16 : i64
    %a = arith.ori %a1, %h : i64
    return %a : i64
  }

  func.func @vtd_ioapic_sid(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %enoent = arith.constant -2 : i64
    %g = llvm.mlir.addressof @vtd_scopes : !llvm.ptr
    %gn = llvm.mlir.addressof @vtd_nscopes : !llvm.ptr
    %ns = llvm.load %gn : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %enoent) -> (i64) : i64 {
      %b0 = arith.muli %i, %c5 : i64
      %b1 = arith.addi %b0, %c1 : i64
      %ty = func.call @vtd_gget(%g, %b1) : (!llvm.ptr, i64) -> i64
      %b2 = arith.addi %b0, %c2 : i64
      %rid = func.call @vtd_gget(%g, %b2) : (!llvm.ptr, i64) -> i64
      %b4 = arith.addi %b0, %c4 : i64
      %en = func.call @vtd_gget(%g, %b4) : (!llvm.ptr, i64) -> i64
      %isio = arith.cmpi eq, %ty, %c3 : i64
      %same = arith.cmpi eq, %en, %id : i64
      %free = arith.cmpi slt, %acc, %c0 : i64
      %h0 = arith.andi %isio, %same : i1
      %hit = arith.andi %h0, %free : i1
      %x = arith.select %hit, %rid, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
}
