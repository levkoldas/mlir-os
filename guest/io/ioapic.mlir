// I/O APIC (Intel 82093AA I/O Advanced Programmable Interrupt Controller
// datasheet, 1996; ACPI 6.5 §5.2.12.3/§5.2.12.5 for discovery).  The MADT
// lists every I/O APIC with its MMIO base and first global system interrupt
// (GSI) and the ISA interrupt source overrides (acpi/acpi.mlir).  The
// 8259 PICs stay masked (core/idt.mlir); legacy ISA devices (the 16550
// UART, io/serial.mlir) interrupt through here.
//
// Registers: IOREGSEL at base + 0x00 selects a 32-bit register read and
// written through IOWIN at base + 0x10 (both accesses under the lock of
// that I/O APIC with interrupts off; chips do not serialise each other).  Register 0x01 (IOAPICVER) bits 16..23 hold the highest
// redirection entry; entry n is registers 0x10 + 2n (low) and 0x11 + 2n
// (high): vector 0..7, delivery mode 8..10 (000 fixed), destination mode
// 11 (0 physical), polarity 13 (1 active low), trigger 15 (1 level), mask
// 16; destination APIC id in bits 56..63.
//
// Interrupt remapping (Intel VT-d rev 4.1 §5.1.5.1, io/vtd_ir.mlir): while
// vtd_ir_enabled() every routed pin gets its own IRTE (allocated on first
// use, source id of this I/O APIC from the DMAR scope matching its
// IOAPICID, register 0x00 bits 24..27) and a remappable-format entry:
// vector, polarity and trigger as above, format bit 48, IRTE handle bits
// 14..0 in 49..63 and bit 15 in bit 11.  Every route is recorded per pin
// {cpu, vector, mode, IRTE}, so when the VT-d driver turns
// remapping on it masks the routed pins (ioapic_quiesce), sets IRE and
// re-programs them in the new format (ioapic_reroute).
//
// API (errors are negative errno values):
//   ioapic_init() -> number of I/O APICs   masks every pin of every I/O APIC
//   ioapic_count() -> n
//   ioapic_route_gsi(gsi, cpu, vector, mode) -> 0|-ENODEV|-EINVAL
//       programs and unmasks the pin of `gsi`: fixed delivery of `vector`
//       to the APIC id of logical `cpu`; mode bit 0 active low, bit 1
//       level-triggered, bit 2 NMI delivery (delivery mode 100, vector
//       ignored: core/nmiwd.mlir)
//   ioapic_route_isa(irq, cpu, vector) -> gsi|err   ISA IRQ 0..15 through
//       its interrupt source override (bus-conforming ISA polarity and
//       trigger: active high, edge)
//   ioapic_entry(gsi, out) -> 0|-ENODEV  *out = the 64-bit redirection entry
//       (the shell's `irq` command lists the programmed ones)
//   ioapic_quiesce()                     masks every routed pin
//   ioapic_reroute() -> 0|err            re-programs every routed pin in the
//       current format, unmasked
// Every operation is O(number of I/O APICs).
module {
  llvm.mlir.global external @acpi_ioapic_count() : i64
  llvm.mlir.global external @acpi_ioapic_addr() : !llvm.array<8 x i64>
  llvm.mlir.global external @acpi_ioapic_gsi() : !llvm.array<8 x i64>
  llvm.mlir.global external @acpi_isa_gsi() : !llvm.array<16 x i64>
  llvm.mlir.global external @acpi_isa_flags() : !llvm.array<16 x i64>
  // Pins (redirection entries) per I/O APIC, set by ioapic_init.
  llvm.mlir.global internal @pins(dense<0> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  // One lock per I/O APIC, each on its own cache line (8 words apart): an
  // IOREGSEL/IOWIN pair needs atomicity only on its own chip.
  llvm.mlir.global internal @ioapic_locks(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  // Route of pin p of I/O APIC i at [i * 256 + p]: bit 63 routed, cpu
  // 0..15, vector 16..23, mode 24..26, IRTE + 1 32..48.
  llvm.mlir.global internal @routes(dense<0> : tensor<2048xi64>) {alignment = 64 : i64} : !llvm.array<2048 x i64>
  llvm.mlir.global internal constant @msg_io("ioapic: \00")
  llvm.mlir.global internal constant @msg_pins(" pins at \00")
  llvm.mlir.global internal constant @msg_gsi(" gsi \00")
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.func @vtd_ir_enabled() -> i1
  llvm.func @vtd_irte_alloc(i64) -> i64
  llvm.func @vtd_irte_set(i64, i64, i64, i64, i64) -> i64
  llvm.func @vtd_ioapic_sid(i64) -> i64

  func.func private @tab(%g: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Reads register `reg` of the I/O APIC at `base` (lock held).
  func.func private @reg_read(%base: i64, %reg: i64) -> i64 {
    %sel = llvm.inttoptr %base : i64 to !llvm.ptr
    %win = layout.addr %sel, @ioapic_mmio::@iowin : !llvm.ptr
    %r32 = arith.trunci %reg : i64 to i32
    native.mmio_store %sel, %r32 : i32
    %v = native.mmio_load %win : i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  func.func private @reg_write(%base: i64, %reg: i64, %v: i64) {
    %sel = llvm.inttoptr %base : i64 to !llvm.ptr
    %win = layout.addr %sel, @ioapic_mmio::@iowin : !llvm.ptr
    %r32 = arith.trunci %reg : i64 to i32
    %v32 = arith.trunci %v : i64 to i32
    native.mmio_store %sel, %r32 : i32
    native.mmio_store %win, %v32 : i32
    return
  }



  // The lock of the I/O APIC at `base` (O(number of I/O APICs)).
  func.func private @chip_lock(%base: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %n = func.call @ioapic_count() : () -> i64
    %ag = llvm.mlir.addressof @acpi_ioapic_addr : !llvm.ptr
    %idx = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = func.call @tab(%ag, %i) : (!llvm.ptr, i64) -> i64
      %me = arith.cmpi eq, %b, %base : i64
      %x = arith.select %me, %i, %acc : i64
      scf.yield %x : i64
    }
    %w = arith.muli %idx, %c8 : i64
    %g = llvm.mlir.addressof @ioapic_locks : !llvm.ptr
    %p = llvm.getelementptr %g[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func @ioapic_count() -> i64 {
    %g = llvm.mlir.addressof @acpi_ioapic_count : !llvm.ptr
    %n = llvm.load %g : !llvm.ptr -> i64
    return %n : i64
  }

  // Index of the I/O APIC whose pins cover `gsi`, or -1.
  func.func private @owner(%gsi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %n = func.call @ioapic_count() : () -> i64
    %gg = llvm.mlir.addressof @acpi_ioapic_gsi : !llvm.ptr
    %pg = llvm.mlir.addressof @pins : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %first = func.call @tab(%gg, %i) : (!llvm.ptr, i64) -> i64
      %cnt = func.call @tab(%pg, %i) : (!llvm.ptr, i64) -> i64
      %end = arith.addi %first, %cnt : i64
      %ge = arith.cmpi uge, %gsi, %first : i64
      %lt = arith.cmpi ult, %gsi, %end : i64
      %in = arith.andi %ge, %lt : i1
      %x = arith.select %in, %i, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @ioapic_init() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %masked = arith.constant 65536 : i64
    %n = func.call @ioapic_count() : () -> i64
    %ag = llvm.mlir.addressof @acpi_ioapic_addr : !llvm.ptr
    %gg = llvm.mlir.addressof @acpi_ioapic_gsi : !llvm.ptr
    %pg = llvm.mlir.addressof @pins : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %base = func.call @tab(%ag, %i) : (!llvm.ptr, i64) -> i64
      %irqlk1 = func.call @chip_lock(%base) : (i64) -> !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%irqlk1) : (!llvm.ptr) -> i64
      %ver = func.call @reg_read(%base, %c1) : (i64, i64) -> i64
      %mx0 = arith.shrui %ver, %c16 : i64
      %mx = arith.andi %mx0, %c255 : i64
      %cnt = arith.addi %mx, %c1 : i64
      scf.for %pin = %c0 to %cnt step %c1 : i64 {
        %two = arith.muli %pin, %c2 : i64
        %lo = arith.addi %two, %c16 : i64
        %hi = arith.addi %lo, %c1 : i64
        func.call @reg_write(%base, %lo, %masked) : (i64, i64, i64) -> ()
        func.call @reg_write(%base, %hi, %c0) : (i64, i64, i64) -> ()
      }
      func.call @spin_unlock_irqrestore(%irqlk1, %fl) : (!llvm.ptr, i64) -> ()
      %pp = llvm.getelementptr %pg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cnt, %pp : i64, !llvm.ptr
      %first = func.call @tab(%gg, %i) : (!llvm.ptr, i64) -> i64
      %m = llvm.mlir.addressof @msg_io : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%cnt) : (i64) -> ()
      %mp = llvm.mlir.addressof @msg_pins : !llvm.ptr
      llvm.call @puts(%mp) : (!llvm.ptr) -> ()
      llvm.call @puthex(%base) : (i64) -> ()
      %mg = llvm.mlir.addressof @msg_gsi : !llvm.ptr
      llvm.call @puts(%mg) : (!llvm.ptr) -> ()
      llvm.call @putu64(%first) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %n : i64
  }

  // Redirection-table register pair of `gsi` and its route slot: {base,
  // low register, slot}, or base 0 when no I/O APIC owns it.
  func.func private @locate(%gsi: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    %i = func.call @owner(%gsi) : (i64) -> i64
    %none = arith.cmpi slt, %i, %c0 : i64
    %b, %r, %sl = scf.if %none -> (i64, i64, i64) {
      scf.yield %c0, %c0, %c0 : i64, i64, i64
    } else {
      %ag = llvm.mlir.addressof @acpi_ioapic_addr : !llvm.ptr
      %gg = llvm.mlir.addressof @acpi_ioapic_gsi : !llvm.ptr
      %base = func.call @tab(%ag, %i) : (!llvm.ptr, i64) -> i64
      %first = func.call @tab(%gg, %i) : (!llvm.ptr, i64) -> i64
      %pin = arith.subi %gsi, %first : i64
      %two = arith.muli %pin, %c2 : i64
      %lo = arith.addi %two, %c16 : i64
      %row = arith.muli %i, %c256 : i64
      %slot = arith.addi %row, %pin : i64
      scf.yield %base, %lo, %slot : i64, i64, i64
    }
    return %b, %r, %sl : i64, i64, i64
  }

  // Remappable-format entry for IRTE `irte` of the I/O APIC at base, or an
  // errno: the IRTE is (re)written for (apic, vector, mode).
  func.func private @remap_entry(%base: i64, %irte: i64, %apic: i64, %vector: i64, %mode: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %c49 = arith.constant 49 : i64
    %m15 = arith.constant 32767 : i64
    %irqlk2 = func.call @chip_lock(%base) : (i64) -> !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%irqlk2) : (!llvm.ptr) -> i64
    %idr = func.call @reg_read(%base, %c0) : (i64, i64) -> i64
    func.call @spin_unlock_irqrestore(%irqlk2, %fl) : (!llvm.ptr, i64) -> ()
    %id0 = arith.shrui %idr, %c24 : i64
    %id = arith.andi %id0, %c15 : i64
    %sid = llvm.call @vtd_ioapic_sid(%id) : (i64) -> i64
    %e = llvm.call @vtd_irte_set(%irte, %sid, %apic, %vector, %mode) : (i64, i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %fmt = arith.shli %c1, %c48 : i64
      %h0 = arith.andi %irte, %m15 : i64
      %h = arith.shli %h0, %c49 : i64
      %t0 = arith.shrui %irte, %c15 : i64
      %t1 = arith.andi %t0, %c1 : i64
      %t = arith.shli %t1, %c11 : i64
      %a = arith.ori %fmt, %h : i64
      %b = arith.ori %a, %t : i64
      scf.yield %b : i64
    } else {
      scf.yield %e : i64
    }
    return %r : i64
  }

  // Programs and unmasks the pin of gsi and records the route.
  func.func private @program(%gsi: i64, %cpu: i64, %vector: i64, %mode: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c255 = arith.constant 255 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %nmib = arith.andi %mode, %c4 : i64
    %nmi = arith.cmpi ne, %nmib, %c0 : i64
    %vlo = arith.cmpi ult, %vector, %c32 : i64
    %vhi = arith.cmpi ugt, %vector, %c255 : i64
    %badvec0 = arith.ori %vlo, %vhi : i1
    %fixed = arith.xori %nmi, %true : i1
    %badvec = arith.andi %badvec0, %fixed : i1
    // An NMI carries no vector.
    %vec = arith.select %nmi, %c0, %vector : i64
    %base, %lo, %slot = func.call @locate(%gsi) : (i64) -> (i64, i64, i64)
    %nodev = arith.cmpi eq, %base, %c0 : i64
    %r = scf.if %badvec -> (i64) {
      scf.yield %einval : i64
    } else {
      %r2 = scf.if %nodev -> (i64) {
        scf.yield %enodev : i64
      } else {
        %rg = llvm.mlir.addressof @routes : !llvm.ptr
        %rec = func.call @tab(%rg, %slot) : (!llvm.ptr, i64) -> i64
        %ir0 = arith.shrui %rec, %c32 : i64
        %irm = arith.constant 131071 : i64
        %irp1 = arith.andi %ir0, %irm : i64
        %apic = llvm.call @cpu_apic_id(%cpu) : (i64) -> i64
        %lowp = arith.andi %mode, %c1 : i64
        %level = arith.andi %mode, %c2 : i64
        %c13 = arith.constant 13 : i64
        %c14 = arith.constant 14 : i64
        %pol = arith.shli %lowp, %c13 : i64
        %trig = arith.shli %level, %c14 : i64
        %e0 = arith.ori %vec, %pol : i64
        %e1 = arith.ori %e0, %trig : i64
        %dm = arith.shli %nmib, %c8 : i64
        %fields = arith.ori %e1, %dm : i64
        %remap = llvm.call @vtd_ir_enabled() : () -> i1
        // {entry or errno, IRTE + 1}
        %ent, %irte1 = scf.if %remap -> (i64, i64) {
          %fresh = arith.cmpi eq, %irp1, %c0 : i64
          %idx = scf.if %fresh -> (i64) {
            %a = llvm.call @vtd_irte_alloc(%c1) : (i64) -> i64
            scf.yield %a : i64
          } else {
            %old = arith.subi %irp1, %c1 : i64
            scf.yield %old : i64
          }
          %got = arith.cmpi sge, %idx, %c0 : i64
          %x:2 = scf.if %got -> (i64, i64) {
            %re = func.call @remap_entry(%base, %idx, %apic, %vec, %mode) : (i64, i64, i64, i64, i64) -> i64
            %bad = arith.cmpi slt, %re, %c0 : i64
            // Remappable format: bits 10:8 are reserved (0); the delivery
            // mode (NMI) is the IRTE's.
            %full = arith.ori %re, %e1 : i64
            %y = arith.select %bad, %re, %full : i64
            %i1 = arith.addi %idx, %c1 : i64
            scf.yield %y, %i1 : i64, i64
          } else {
            scf.yield %idx, %irp1 : i64, i64
          }
          scf.yield %x#0, %x#1 : i64, i64
        } else {
          %c56 = arith.constant 56 : i64
          %d = arith.shli %apic, %c56 : i64
          %y = arith.ori %fields, %d : i64
          scf.yield %y, %irp1 : i64, i64
        }
        %failed = arith.cmpi slt, %ent, %c0 : i64
        %r3 = scf.if %failed -> (i64) {
          scf.yield %ent : i64
        } else {
          %maskb = arith.constant 65536 : i64
          %hi = arith.addi %lo, %c1 : i64
          %low32m = arith.constant 4294967295 : i64
          %el = arith.andi %ent, %low32m : i64
          %eh = arith.shrui %ent, %c32 : i64
          %elm = arith.ori %el, %maskb : i64
          %irqlk3 = func.call @chip_lock(%base) : (i64) -> !llvm.ptr
          %fl = func.call @spin_lock_irqsave(%irqlk3) : (!llvm.ptr) -> i64
          // Masked while the halves change, then the final low half.
          func.call @reg_write(%base, %lo, %elm) : (i64, i64, i64) -> ()
          func.call @reg_write(%base, %hi, %eh) : (i64, i64, i64) -> ()
          func.call @reg_write(%base, %lo, %el) : (i64, i64, i64) -> ()
          func.call @spin_unlock_irqrestore(%irqlk3, %fl) : (!llvm.ptr, i64) -> ()
          %valid = arith.constant -9223372036854775808 : i64
          %c65535 = arith.constant 65535 : i64
          %cpuf = arith.andi %cpu, %c65535 : i64
          %vf = arith.shli %vec, %c16 : i64
          %c7 = arith.constant 7 : i64
          %m2 = arith.andi %mode, %c7 : i64
          %mf = arith.shli %m2, %c24 : i64
          %irf = arith.shli %irte1, %c32 : i64
          %q0 = arith.ori %valid, %cpuf : i64
          %q1 = arith.ori %q0, %vf : i64
          %q2 = arith.ori %q1, %mf : i64
          %q3 = arith.ori %q2, %irf : i64
          %rp = llvm.getelementptr %rg[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %q3, %rp : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @ioapic_route_gsi(%gsi: i64, %cpu: i64, %vector: i64, %mode: i64) -> i64 {
    %r = func.call @program(%gsi, %cpu, %vector, %mode) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @ioapic_route_isa(%irq: i64, %cpu: i64, %vector: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ult, %irq, %c16 : i64
    %r = scf.if %ok -> (i64) {
      %ig = llvm.mlir.addressof @acpi_isa_gsi : !llvm.ptr
      %fg = llvm.mlir.addressof @acpi_isa_flags : !llvm.ptr
      %gsi = func.call @tab(%ig, %irq) : (!llvm.ptr, i64) -> i64
      %flags = func.call @tab(%fg, %irq) : (!llvm.ptr, i64) -> i64
      // MPS INTI flags: polarity 3 = active low, trigger 3 = level; 0
      // (conforming) and 1 keep the ISA defaults.
      %pol = arith.andi %flags, %c3 : i64
      %t0 = arith.shrui %flags, %c2 : i64
      %trig = arith.andi %t0, %c3 : i64
      %islow = arith.cmpi eq, %pol, %c3 : i64
      %islevel = arith.cmpi eq, %trig, %c3 : i64
      %ml = arith.select %islow, %c1, %c0 : i64
      %mt = arith.select %islevel, %c2, %c0 : i64
      %mode = arith.ori %ml, %mt : i64
      %e = func.call @ioapic_route_gsi(%gsi, %cpu, %vector, %mode) : (i64, i64, i64, i64) -> i64
      %fail = arith.cmpi slt, %e, %c0 : i64
      %res = arith.select %fail, %e, %gsi : i64
      scf.yield %res : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @ioapic_entry(%gsi: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %enodev = arith.constant -19 : i64
    %base, %lo, %slot = func.call @locate(%gsi) : (i64) -> (i64, i64, i64)
    %nodev = arith.cmpi eq, %base, %c0 : i64
    %r = scf.if %nodev -> (i64) {
      scf.yield %enodev : i64
    } else {
      %hi = arith.addi %lo, %c1 : i64
      %irqlk5 = func.call @chip_lock(%base) : (i64) -> !llvm.ptr
      %fl = func.call @spin_lock_irqsave(%irqlk5) : (!llvm.ptr) -> i64
      %l = func.call @reg_read(%base, %lo) : (i64, i64) -> i64
      %h = func.call @reg_read(%base, %hi) : (i64, i64) -> i64
      func.call @spin_unlock_irqrestore(%irqlk5, %fl) : (!llvm.ptr, i64) -> ()
      %hs = arith.shli %h, %c32 : i64
      %e = arith.ori %hs, %l : i64
      llvm.store %e, %out : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Calls fn(gsi, record) for every routed pin; returns the first nonzero
  // result.
  func.func private @each_route(%fn: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %n = func.call @ioapic_count() : () -> i64
    %pg = llvm.mlir.addressof @pins : !llvm.ptr
    %gg = llvm.mlir.addressof @acpi_ioapic_gsi : !llvm.ptr
    %rg = llvm.mlir.addressof @routes : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %cnt = func.call @tab(%pg, %i) : (!llvm.ptr, i64) -> i64
      %first = func.call @tab(%gg, %i) : (!llvm.ptr, i64) -> i64
      %row = arith.muli %i, %c256 : i64
      %e = scf.for %p = %c0 to %cnt step %c1 iter_args(%e0 = %err) -> (i64) : i64 {
        %slot = arith.addi %row, %p : i64
        %rec = func.call @tab(%rg, %slot) : (!llvm.ptr, i64) -> i64
        %routed = arith.cmpi slt, %rec, %c0 : i64
        %x = scf.if %routed -> (i64) {
          %gsi = arith.addi %first, %p : i64
          %y = llvm.call %fn(%gsi, %rec) : !llvm.ptr, (i64, i64) -> i64
          %clean = arith.cmpi eq, %e0, %c0 : i64
          %z = arith.select %clean, %y, %e0 : i64
          scf.yield %z : i64
        } else {
          scf.yield %e0 : i64
        }
        scf.yield %x : i64
      }
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func private @quiesce_one(%gsi: i64, %rec: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %base, %lo, %slot = func.call @locate(%gsi) : (i64) -> (i64, i64, i64)
    %bit = arith.constant 65536 : i64
    %irqlk6 = func.call @chip_lock(%base) : (i64) -> !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%irqlk6) : (!llvm.ptr) -> i64
    %v = func.call @reg_read(%base, %lo) : (i64, i64) -> i64
    %nv = arith.ori %v, %bit : i64
    func.call @reg_write(%base, %lo, %nv) : (i64, i64, i64) -> ()
    func.call @spin_unlock_irqrestore(%irqlk6, %fl) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  func.func private @reroute_one(%gsi: i64, %rec: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c3 = arith.constant 3 : i64
    %c255 = arith.constant 255 : i64
    %c65535 = arith.constant 65535 : i64
    %cpu = arith.andi %rec, %c65535 : i64
    %v0 = arith.shrui %rec, %c16 : i64
    %vec = arith.andi %v0, %c255 : i64
    %m0 = arith.shrui %rec, %c24 : i64
    %c7 = arith.constant 7 : i64
    %mode = arith.andi %m0, %c7 : i64
    %r = func.call @program(%gsi, %cpu, %vec, %mode) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @ioapic_quiesce() {
    %fp = work.fn_addr @quiesce_one
    %r = func.call @each_route(%fp) : (!llvm.ptr) -> i64
    return
  }

  func.func @ioapic_reroute() -> i64 {
    %fp = work.fn_addr @reroute_one
    %r = func.call @each_route(%fp) : (!llvm.ptr) -> i64
    return %r : i64
  }
}
