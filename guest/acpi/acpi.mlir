// ACPI static tables (spec 3.2): RSDP -> XSDT/RSDT -> MADT, MCFG, FADT,
// SRAT, SLIT, DMAR, HPET.  No AML interpreter: the only DSDT-derived value used is
// the S5 sleep type, which is 0 on QEMU Q35.
//
// MADT: processor-local APIC (type 0) and x2APIC (type 9) entries are listed
// only when enabled (flags bit 0); online-capable but disabled CPUs are not
// started.  The LAPIC address comes from the MADT header or a type-5
// override.  I/O APICs (type 1: {u8 id @2, u32 address @4, u32 GSI base
// @8}, at most 8) and ISA interrupt source overrides (type 2: {u8 bus @2,
// u8 source IRQ @3, u32 GSI @4, u16 MPS INTI flags @8}, ACPI 6.5 §5.2.12.5)
// are recorded for io/ioapic.mlir: acpi_isa_gsi[irq] starts as the identity
// map and acpi_isa_flags[irq] as 0 (bus-conforming: ISA is edge-triggered,
// active high).
//
// HPET (IA-PC HPET specification 1.0a §3.2.4): the event timer block's
// base address is the Generic Address Structure at offset 40 {u8 space id
// @40, ..., u64 address @44}; acpi_hpet_base keeps it when the space is
// system memory (0) and stays 0 without a usable table.  core/clock.mlir
// calibrates the TSC against it.
//
// NUMA: SRAT affinity entries are collected into a @numa_info record
// (guest/layout/acpi.mlir) independently of table order: each enabled
// processor entry gives {APIC id, domain}, each memory entry {base, length,
// domain}.  Proximity domains (32-bit; the processor entry splits them over
// bytes 2 and 9-11) are renumbered to dense node ids 0..MAX_NODES-1 in
// first-seen order by a linear search of the ids assigned so far, O(MAX_NODES)
// per entry; a domain beyond MAX_NODES panics.  Once every table is parsed
// numa_resolve gives each MADT CPU the node of its SRAT entry (O(cpus x SRAT
// entries); 0 without one) and numa_publish writes the node count and the
// SLIT distances re-indexed by dense id.  acpi_mem_node maps an address to
// its node by a scan of the (at most 16) memory ranges.
//
// VM generation ID (Microsoft "Virtual Machine Generation ID" 2012; QEMU
// docs/specs/vmgenid.rst): QEMU's vmgenid device puts its SSDT (OEM table
// id "VMGENID") with the named DWORD VGIA, which the firmware's linker
// patches with the address of a page whose bytes 40..56 hold the 128-bit
// generation GUID, and QEMU rewrites the GUID whenever the VM is restored
// from a snapshot or cloned.  Without an AML interpreter the SSDT bytes are
// scanned for that one declaration, NameOp 'VGIA' DWordPrefix (08 56 47 49
// 41 0C, ACPI 6.5 §20.2.5.1/§20.2.3), O(table length);
// acpi_vmgenid_guid is VGIA + 40, or 0 without the device (the
// notification through \_GPE._E05 is not used: crypto/rng.mlir compares
// the GUID before it serves random bytes).
//
// Power: q35_shutdown writes S5 to the PM1a control port.  q35_reboot resets
// the machine: the FADT RESET_REG (a Generic Address Structure, ACPI 6.5
// §5.2.3.2; QEMU Q35 reports system I/O port 0xCF9 with value 0x0F), then
// the ICH9 reset control register 0xCF9, the 8042 pulse-reset command and
// a triple fault, as Linux's arch/x86/kernel/reboot.c orders them; a method
// argument forces one of them.  The callers quiesce first (apps/cmd_sys.mlir
// `poweroff`, `reboot`).
module {
  llvm.mlir.global external @rsdp_paddr() : i64
  llvm.mlir.global external @lapic_base() : i64

  llvm.mlir.global external @acpi_cpu_count(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @acpi_apic_ids(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global external @acpi_cpu_node(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global external @acpi_numa_nodes(1 : i64) {alignment = 8 : i64} : i64
  // The firmware's SRAT affinity: a @numa_info record (4584 bytes).
  llvm.mlir.global internal @srat(dense<0> : tensor<573xi64>) {alignment = 8 : i64} : !llvm.array<573 x i64>
  llvm.mlir.global external @acpi_ecam(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @acpi_ecam_end_bus(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @acpi_pm1a(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @acpi_slit_count(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @acpi_slit_dist(dense<0> : tensor<64xi64>) {alignment = 64 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global external @acpi_dmar_ptr(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @acpi_dmar_flags(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @acpi_hpet_base(0 : i64) {alignment = 8 : i64} : i64
  // Physical address of the 16-byte VM generation GUID; 0 without vmgenid.
  llvm.mlir.global external @acpi_vmgenid_guid(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @acpi_ioapic_count(0 : i64) {alignment = 8 : i64} : i64
  // Per I/O APIC: MMIO address, first GSI.
  llvm.mlir.global external @acpi_ioapic_addr(dense<0> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global external @acpi_ioapic_gsi(dense<0> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  // ISA IRQ -> GSI and MPS INTI flags (polarity bits 0-1, trigger bits 2-3).
  llvm.mlir.global external @acpi_isa_gsi(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : tensor<16xi64>) {alignment = 64 : i64} : !llvm.array<16 x i64>
  llvm.mlir.global external @acpi_isa_flags(dense<0> : tensor<16xi64>) {alignment = 64 : i64} : !llvm.array<16 x i64>
  // FADT reset register: {valid, GAS space id, address, RESET_VALUE}.
  llvm.mlir.global internal @reset_reg(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>

  llvm.mlir.global internal constant @msg_acpi("acpi: cpus=\00") : !llvm.array<12 x i8>
  llvm.mlir.global internal constant @msg_nodes(" numa=\00") : !llvm.array<7 x i8>
  llvm.mlir.global internal constant @msg_ecam(" ecam=\00") : !llvm.array<7 x i8>
  llvm.mlir.global internal constant @msg_none("acpi: no RSDP\0A\00") : !llvm.array<15 x i8>
  llvm.mlir.global internal constant @msg_via("reboot: via \00")
  llvm.mlir.global internal constant @msg_acpi_reset("acpi\00")
  llvm.mlir.global internal constant @msg_cf9("cf9\00")
  llvm.mlir.global internal constant @msg_kbd("kbd\00")
  llvm.mlir.global internal constant @msg_triple("triple\00")
  llvm.mlir.global internal constant @msg_domains("acpi: more than MAX_NODES proximity domains\00") : !llvm.array<44 x i8>

  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @paging_map(i64, i64, i64) -> i64

  func.func private @ld8(%a: i64) -> i64 {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @ld16(%a: i64) -> i64 {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @ld32(%a: i64) -> i64 {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @ld64(%a: i64) -> i64 {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @put(%g: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  // Table signature as a little-endian u32 ("APIC" = 0x43495041).
  func.func private @sig(%t: i64) -> i64 {
    %s = func.call @ld32(%t) : (i64) -> i64
    return %s : i64
  }

  // Byte sum of [a, a + n) modulo 256 is zero.
  func.func private @checksum_ok(%a: i64, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = arith.addi %a, %i : i64
      %b = func.call @ld8(%x) : (i64) -> i64
      %s = arith.addi %acc, %b : i64
      scf.yield %s : i64
    }
    %m = arith.constant 255 : i64
    %low = arith.andi %sum, %m : i64
    %ok = arith.cmpi eq, %low, %c0 : i64
    return %ok : i1
  }

  // Searches [base, base + len) on 16-byte boundaries for a valid RSDP.
  func.func private @scan_rsdp(%base: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %lo = arith.constant 2329016660419433298 : i64
    %c20 = arith.constant 20 : i64
    %found = scf.for %off = %c0 to %len step %c16 iter_args(%acc = %c0) -> (i64) : i64 {
      %have = arith.cmpi ne, %acc, %c0 : i64
      %r = scf.if %have -> (i64) {
        scf.yield %acc : i64
      } else {
        %a = arith.addi %base, %off : i64
        %s = func.call @ld64(%a) : (i64) -> i64
        %match = arith.cmpi eq, %s, %lo : i64
        %r2 = scf.if %match -> (i64) {
          %ok = func.call @checksum_ok(%a, %c20) : (i64, i64) -> i1
          %v = arith.select %ok, %a, %c0 : i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r : i64
    }
    return %found : i64
  }

  // Legacy RSDP search: first KiB of the EBDA (segment at 0x40E), then the
  // BIOS area 0xE0000-0xFFFFF.
  func.func private @find_rsdp() -> i64 {
    %segp = arith.constant 1038 : i64
    %seg = func.call @ld16(%segp) : (i64) -> i64
    %c4 = arith.constant 4 : i64
    %ebda = arith.shli %seg, %c4 : i64
    %c1k = arith.constant 1024 : i64
    %c0 = arith.constant 0 : i64
    %hasebda = arith.cmpi ne, %ebda, %c0 : i64
    %a = scf.if %hasebda -> (i64) {
      %r = func.call @scan_rsdp(%ebda, %c1k) : (i64, i64) -> i64
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    %founda = arith.cmpi ne, %a, %c0 : i64
    %r = scf.if %founda -> (i64) {
      scf.yield %a : i64
    } else {
      %bios = arith.constant 917504 : i64
      %len = arith.constant 131072 : i64
      %b = func.call @scan_rsdp(%bios, %len) : (i64, i64) -> i64
      scf.yield %b : i64
    }
    return %r : i64
  }

  // Enabled processor-local APIC (type 0: u8 id @3, flags @4) and x2APIC
  // (type 9: u32 id @4, flags @8) MADT entries: stores up to `max` APIC ids
  // to ids[] in table order and returns how many.
  func.func private @madt_cpus(%t: i64, %ids: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c44 = arith.constant 44 : i64
    %lenp = arith.addi %t, %c4 : i64
    %len = func.call @ld32(%lenp) : (i64) -> i64
    %start = arith.addi %t, %c44 : i64
    %end = arith.addi %t, %len : i64
    %r:2 = scf.while (%p = %start, %n = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %p, %end : i64
      scf.condition(%more) %p, %n : i64, i64
    } do {
    ^bb0(%p: i64, %n: i64):
      %type = func.call @ld8(%p) : (i64) -> i64
      %lp = arith.addi %p, %c1 : i64
      %elen = func.call @ld8(%lp) : (i64) -> i64
      %islapic = arith.cmpi eq, %type, %c0 : i64
      %isx2 = arith.cmpi eq, %type, %c9 : i64
      %iscpu = arith.ori %islapic, %isx2 : i1
      %e:2 = scf.if %iscpu -> (i64, i64) {
        %id = scf.if %islapic -> (i64) {
          %idp = arith.addi %p, %c3 : i64
          %v = func.call @ld8(%idp) : (i64) -> i64
          scf.yield %v : i64
        } else {
          %idp = arith.addi %p, %c4 : i64
          %v = func.call @ld32(%idp) : (i64) -> i64
          scf.yield %v : i64
        }
        %fo = arith.select %islapic, %c4, %c8 : i64
        %fp = arith.addi %p, %fo : i64
        %flags = func.call @ld32(%fp) : (i64) -> i64
        %en = arith.andi %flags, %c1 : i64
        scf.yield %id, %en : i64, i64
      } else {
        scf.yield %c0, %c0 : i64, i64
      }
      %enabled = arith.cmpi ne, %e#1, %c0 : i64
      %room = arith.cmpi ult, %n, %max : i64
      %add = arith.andi %enabled, %room : i1
      scf.if %add {
        func.call @put(%ids, %n, %e#0) : (!llvm.ptr, i64, i64) -> ()
      }
      %inc = arith.select %add, %c1, %c0 : i64
      %n2 = arith.addi %n, %inc : i64
      // A zero-length entry is malformed: stop rather than loop forever.
      %bad = arith.cmpi ult, %elen, %c2 : i64
      %step = arith.select %bad, %len, %elen : i64
      %next = arith.addi %p, %step : i64
      scf.yield %next, %n2 : i64, i64
    }
    return %r#1 : i64
  }

  // MADT LAPIC address, I/O APICs, ISA overrides and the LAPIC address
  // override; the CPUs are listed by madt_cpus.
  func.func private @parse_madt(%t: i64) {
    %c4 = arith.constant 4 : i64
    %c36 = arith.constant 36 : i64
    %c44 = arith.constant 44 : i64
    %lenp = arith.addi %t, %c4 : i64
    %len = func.call @ld32(%lenp) : (i64) -> i64
    %lap = arith.addi %t, %c36 : i64
    %la = func.call @ld32(%lap) : (i64) -> i64
    %lb = llvm.mlir.addressof @lapic_base : !llvm.ptr
    llvm.store %la, %lb : i64, !llvm.ptr
    %start = arith.addi %t, %c44 : i64
    %end = arith.addi %t, %len : i64
    %one = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %r = scf.while (%p = %start) : (i64) -> i64 {
      %more = arith.cmpi ult, %p, %end : i64
      scf.condition(%more) %p : i64
    } do {
    ^bb0(%p: i64):
      %type = func.call @ld8(%p) : (i64) -> i64
      %lp = arith.addi %p, %c1 : i64
      %elen = func.call @ld8(%lp) : (i64) -> i64
      %t1 = arith.constant 1 : i64
      %isio = arith.cmpi eq, %type, %t1 : i64
      scf.if %isio {
        %cg = llvm.mlir.addressof @acpi_ioapic_count : !llvm.ptr
        %n = llvm.load %cg : !llvm.ptr -> i64
        %max = arith.constant 8 : i64
        %room = arith.cmpi ult, %n, %max : i64
        scf.if %room {
          %ap = arith.addi %p, %c4 : i64
          %addr = func.call @ld32(%ap) : (i64) -> i64
          %gp = arith.addi %p, %c8 : i64
          %gsi = func.call @ld32(%gp) : (i64) -> i64
          %ag = llvm.mlir.addressof @acpi_ioapic_addr : !llvm.ptr
          func.call @put(%ag, %n, %addr) : (!llvm.ptr, i64, i64) -> ()
          %gg = llvm.mlir.addressof @acpi_ioapic_gsi : !llvm.ptr
          func.call @put(%gg, %n, %gsi) : (!llvm.ptr, i64, i64) -> ()
          %nn = arith.addi %n, %one : i64
          llvm.store %nn, %cg : i64, !llvm.ptr
        }
      }
      %isiso = arith.cmpi eq, %type, %c2 : i64
      scf.if %isiso {
        %bp = arith.addi %p, %c2 : i64
        %bus = func.call @ld8(%bp) : (i64) -> i64
        %sp = arith.addi %p, %c3 : i64
        %src = func.call @ld8(%sp) : (i64) -> i64
        %gp = arith.addi %p, %c4 : i64
        %gsi = func.call @ld32(%gp) : (i64) -> i64
        %fp = arith.addi %p, %c8 : i64
        %flags = func.call @ld16(%fp) : (i64) -> i64
        %c16 = arith.constant 16 : i64
        %isa = arith.cmpi eq, %bus, %c0 : i64
        %inrange = arith.cmpi ult, %src, %c16 : i64
        %ok = arith.andi %isa, %inrange : i1
        scf.if %ok {
          %ig = llvm.mlir.addressof @acpi_isa_gsi : !llvm.ptr
          func.call @put(%ig, %src, %gsi) : (!llvm.ptr, i64, i64) -> ()
          %fg = llvm.mlir.addressof @acpi_isa_flags : !llvm.ptr
          func.call @put(%fg, %src, %flags) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      %t5 = arith.constant 5 : i64
      %isov = arith.cmpi eq, %type, %t5 : i64
      scf.if %isov {
        %ap = arith.addi %p, %c4 : i64
        %addr = func.call @ld64(%ap) : (i64) -> i64
        llvm.store %addr, %lb : i64, !llvm.ptr
      }
      // A zero-length entry is malformed: stop rather than loop forever.
      %bad = arith.cmpi ult, %elen, %c2 : i64
      %step = arith.select %bad, %len, %elen : i64
      %next = arith.addi %p, %step : i64
      scf.yield %next : i64
    }
    return
  }

  // MCFG: first allocation entry {base u64, segment u16, start bus, end bus}.
  func.func private @parse_mcfg(%t: i64) {
    %c44 = arith.constant 44 : i64
    %c55 = arith.constant 55 : i64
    %bp = arith.addi %t, %c44 : i64
    %base = func.call @ld64(%bp) : (i64) -> i64
    %ebp = arith.addi %t, %c55 : i64
    %eb = func.call @ld8(%ebp) : (i64) -> i64
    %g = llvm.mlir.addressof @acpi_ecam : !llvm.ptr
    llvm.store %base, %g : i64, !llvm.ptr
    %ge = llvm.mlir.addressof @acpi_ecam_end_bus : !llvm.ptr
    llvm.store %eb, %ge : i64, !llvm.ptr
    return
  }

  // FADT: PM1a control block (offset 64, or X_PM1a_CNT_BLK address at 176
  // for revision >= 3 when non-zero) and the reset register.
  func.func private @parse_fadt(%t: i64) {
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c176 = arith.constant 176 : i64
    %c4 = arith.constant 4 : i64
    %lenp = arith.addi %t, %c4 : i64
    %len = func.call @ld32(%lenp) : (i64) -> i64
    %rp = arith.addi %t, %c8 : i64
    %rev = func.call @ld8(%rp) : (i64) -> i64
    %pp = arith.addi %t, %c64 : i64
    %pm1 = func.call @ld32(%pp) : (i64) -> i64
    %c3 = arith.constant 3 : i64
    %c184 = arith.constant 184 : i64
    %newrev = arith.cmpi uge, %rev, %c3 : i64
    %long = arith.cmpi uge, %len, %c184 : i64
    %hasx = arith.andi %newrev, %long : i1
    %xp = arith.addi %t, %c176 : i64
    %x = scf.if %hasx -> (i64) {
      %v = func.call @ld64(%xp) : (i64) -> i64
      scf.yield %v : i64
    } else {
      %z = arith.constant 0 : i64
      scf.yield %z : i64
    }
    %zero = arith.constant 0 : i64
    %xok = arith.cmpi ne, %x, %zero : i64
    %port = arith.select %xok, %x, %pm1 : i64
    %g = llvm.mlir.addressof @acpi_pm1a : !llvm.ptr
    llvm.store %port, %g : i64, !llvm.ptr
    // RESET_REG (ACPI 6.5 §5.2.9, Table 5.9): valid for revision >= 2 with
    // flags (u32 @112) bit 10 RESET_REG_SUP; Generic Address Structure at
    // 116 {u8 space id @116, ..., u64 address @120}, RESET_VALUE u8 @128.
    %c2 = arith.constant 2 : i64
    %c112 = arith.constant 112 : i64
    %c116 = arith.constant 116 : i64
    %c120 = arith.constant 120 : i64
    %c128 = arith.constant 128 : i64
    %c129 = arith.constant 129 : i64
    %rev2 = arith.cmpi uge, %rev, %c2 : i64
    %has129 = arith.cmpi uge, %len, %c129 : i64
    %hasreset = arith.andi %rev2, %has129 : i1
    scf.if %hasreset {
      %fp = arith.addi %t, %c112 : i64
      %flags = func.call @ld32(%fp) : (i64) -> i64
      %sup = arith.constant 1024 : i64
      %bit = arith.andi %flags, %sup : i64
      %on = arith.cmpi ne, %bit, %zero : i64
      scf.if %on {
        %sp = arith.addi %t, %c116 : i64
        %space = func.call @ld8(%sp) : (i64) -> i64
        %ap = arith.addi %t, %c120 : i64
        %addr = func.call @ld64(%ap) : (i64) -> i64
        %vp = arith.addi %t, %c128 : i64
        %val = func.call @ld8(%vp) : (i64) -> i64
        %rg = llvm.mlir.addressof @reset_reg : !llvm.ptr
        %c1 = arith.constant 1 : i64
        func.call @put(%rg, %zero, %c1) : (!llvm.ptr, i64, i64) -> ()
        func.call @put(%rg, %c1, %space) : (!llvm.ptr, i64, i64) -> ()
        func.call @put(%rg, %c2, %addr) : (!llvm.ptr, i64, i64) -> ()
        func.call @put(%rg, %c3, %val) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // Dense node id of proximity domain `dom`, assigning the next id on first
  // sight.  Past MAX_NODES ids it returns -1 and records the first such
  // domain in @overflow, which numa_resolve turns into a panic.
  func.func private @dense_node(%info: !llvm.ptr, %dom: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %nd = layout.load %info, @numa_info::@ndom : !llvm.ptr -> i64
    %found = scf.for %i = %c0 to %nd step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %d = layout.load %info, @numa_info::@dom[%i] : !llvm.ptr -> i64
      %same = arith.cmpi eq, %d, %dom : i64
      %v = arith.select %same, %i, %acc : i64
      scf.yield %v : i64
    }
    %new = arith.cmpi eq, %found, %neg : i64
    %r = scf.if %new -> (i64) {
      %max = layout.constant @MAX_NODES
      %room = arith.cmpi ult, %nd, %max : i64
      %id = scf.if %room -> (i64) {
        layout.store %dom, %info, @numa_info::@dom[%nd] : i64, !llvm.ptr
        %nd1 = arith.addi %nd, %c1 : i64
        layout.store %nd1, %info, @numa_info::@ndom : i64, !llvm.ptr
        scf.yield %nd : i64
      } else {
        %ov = layout.load %info, @numa_info::@overflow : !llvm.ptr -> i64
        %first = arith.cmpi eq, %ov, %c0 : i64
        scf.if %first {
          %v = arith.addi %dom, %c1 : i64
          layout.store %v, %info, @numa_info::@overflow : i64, !llvm.ptr
        }
        scf.yield %neg : i64
      }
      scf.yield %id : i64
    } else {
      scf.yield %found : i64
    }
    return %r : i64
  }

  func.func private @srat_cpu(%info: !llvm.ptr, %apic: i64, %dom: i64) {
    %node = func.call @dense_node(%info, %dom) : (!llvm.ptr, i64) -> i64
    %n = layout.load %info, @numa_info::@ncpu : !llvm.ptr -> i64
    %max = layout.constant @SRAT_MAX_CPUS
    %room = arith.cmpi ult, %n, %max : i64
    scf.if %room {
      layout.store %apic, %info, @numa_info::@cpu_apic[%n] : i64, !llvm.ptr
      layout.store %node, %info, @numa_info::@cpu_node[%n] : i64, !llvm.ptr
      %c1 = arith.constant 1 : i64
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %info, @numa_info::@ncpu : i64, !llvm.ptr
    }
    return
  }

  func.func private @srat_mem(%info: !llvm.ptr, %base: i64, %size: i64, %dom: i64) {
    %node = func.call @dense_node(%info, %dom) : (!llvm.ptr, i64) -> i64
    %n = layout.load %info, @numa_info::@nmem : !llvm.ptr -> i64
    %max = layout.constant @SRAT_MAX_MEM
    %room = arith.cmpi ult, %n, %max : i64
    scf.if %room {
      %e = layout.addr %info, @numa_info::@mem[%n] : !llvm.ptr
      layout.store %base, %e, @numa_mem::@base : i64, !llvm.ptr
      layout.store %size, %e, @numa_mem::@len : i64, !llvm.ptr
      layout.store %node, %e, @numa_mem::@node : i64, !llvm.ptr
      %c1 = arith.constant 1 : i64
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %info, @numa_info::@nmem : i64, !llvm.ptr
    }
    return
  }

  // SRAT: type 0 processor affinity {domain bits 0-7 @2, apic id @3,
  // flags @4, domain bits 8-31 @9..11}; type 1 memory affinity {domain u32
  // @2, base @8, length @16, flags @28}; type 2 x2APIC affinity {domain @4,
  // x2apic id @8, flags @12}.  Only enabled entries count.
  func.func private @srat_collect(%t: i64, %info: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %c48 = arith.constant 48 : i64
    %lenp = arith.addi %t, %c4 : i64
    %len = func.call @ld32(%lenp) : (i64) -> i64
    %start = arith.addi %t, %c48 : i64
    %end = arith.addi %t, %len : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %r = scf.while (%p = %start) : (i64) -> i64 {
      %more = arith.cmpi ult, %p, %end : i64
      scf.condition(%more) %p : i64
    } do {
    ^bb0(%p: i64):
      %type = func.call @ld8(%p) : (i64) -> i64
      %lp = arith.addi %p, %c1 : i64
      %elen = func.call @ld8(%lp) : (i64) -> i64
      %iscpu = arith.cmpi eq, %type, %c0 : i64
      scf.if %iscpu {
        %fp = arith.addi %p, %c4 : i64
        %flags = func.call @ld32(%fp) : (i64) -> i64
        %en = arith.andi %flags, %c1 : i64
        %enabled = arith.cmpi ne, %en, %c0 : i64
        scf.if %enabled {
          %dp = arith.addi %p, %c2 : i64
          %lo = func.call @ld8(%dp) : (i64) -> i64
          // Bytes 8..11 as one word; byte 8 (SAPIC EID) masked off.
          %wp = arith.addi %p, %c8 : i64
          %w = func.call @ld32(%wp) : (i64) -> i64
          %himask = arith.constant 4294967040 : i64
          %hi = arith.andi %w, %himask : i64
          %dom = arith.ori %hi, %lo : i64
          %c3 = arith.constant 3 : i64
          %ap = arith.addi %p, %c3 : i64
          %apic = func.call @ld8(%ap) : (i64) -> i64
          func.call @srat_cpu(%info, %apic, %dom) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      %ismem = arith.cmpi eq, %type, %c1 : i64
      scf.if %ismem {
        %c28 = arith.constant 28 : i64
        %fp = arith.addi %p, %c28 : i64
        %flags = func.call @ld32(%fp) : (i64) -> i64
        %en = arith.andi %flags, %c1 : i64
        %enabled = arith.cmpi ne, %en, %c0 : i64
        scf.if %enabled {
          %dp = arith.addi %p, %c2 : i64
          %dom = func.call @ld32(%dp) : (i64) -> i64
          %bp = arith.addi %p, %c8 : i64
          %base = func.call @ld64(%bp) : (i64) -> i64
          %c16 = arith.constant 16 : i64
          %sp = arith.addi %p, %c16 : i64
          %size = func.call @ld64(%sp) : (i64) -> i64
          func.call @srat_mem(%info, %base, %size, %dom) : (!llvm.ptr, i64, i64, i64) -> ()
        }
      }
      %isx2 = arith.cmpi eq, %type, %c2 : i64
      scf.if %isx2 {
        %c12 = arith.constant 12 : i64
        %fp = arith.addi %p, %c12 : i64
        %flags = func.call @ld32(%fp) : (i64) -> i64
        %en = arith.andi %flags, %c1 : i64
        %enabled = arith.cmpi ne, %en, %c0 : i64
        scf.if %enabled {
          %dp = arith.addi %p, %c4 : i64
          %dom = func.call @ld32(%dp) : (i64) -> i64
          %ap = arith.addi %p, %c8 : i64
          %apic = func.call @ld32(%ap) : (i64) -> i64
          func.call @srat_cpu(%info, %apic, %dom) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      %bad = arith.cmpi ult, %elen, %c2 : i64
      %step = arith.select %bad, %len, %elen : i64
      %next = arith.addi %p, %step : i64
      scf.yield %next : i64
    }
    return
  }

  // The NUMA-relevant part of one table: MADT CPUs (APIC ids to ids[],
  // their number to *count), SRAT affinity, the SLIT's address.
  func.func private @numa_table(%t: i64, %info: !llvm.ptr, %ids: !llvm.ptr, %count: !llvm.ptr) {
    %s = func.call @sig(%t) : (i64) -> i64
    %apic = arith.constant 1128878145 : i64
    %srat = arith.constant 1413567059 : i64
    %slit = arith.constant 1414089811 : i64
    %is_apic = arith.cmpi eq, %s, %apic : i64
    scf.if %is_apic {
      %max = layout.constant @MAX_CPUS
      %n = func.call @madt_cpus(%t, %ids, %max) : (i64, !llvm.ptr, i64) -> i64
      llvm.store %n, %count : i64, !llvm.ptr
    }
    %is_srat = arith.cmpi eq, %s, %srat : i64
    scf.if %is_srat {
      func.call @srat_collect(%t, %info) : (i64, !llvm.ptr) -> ()
    }
    %is_slit = arith.cmpi eq, %s, %slit : i64
    scf.if %is_slit {
      layout.store %t, %info, @numa_info::@slit : i64, !llvm.ptr
    }
    return
  }

  // After every table: panics on a domain past MAX_NODES, then stores to
  // nodes[i] the dense node of the CPU with APIC id ids[i] (0 when the
  // SRAT does not list it).
  func.func private @numa_resolve(%info: !llvm.ptr, %ids: !llvm.ptr, %ncpu: i64, %nodes: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ov = layout.load %info, @numa_info::@overflow : !llvm.ptr -> i64
    %over = arith.cmpi ne, %ov, %c0 : i64
    scf.if %over {
      %m = llvm.mlir.addressof @msg_domains : !llvm.ptr
      %dom = arith.subi %ov, %c1 : i64
      llvm.call @r0_panic(%m, %dom) : (!llvm.ptr, i64) -> ()
    }
    %ns = layout.load %info, @numa_info::@ncpu : !llvm.ptr -> i64
    scf.for %i = %c0 to %ncpu step %c1 : i64 {
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %apic = llvm.load %ip : !llvm.ptr -> i64
      %node = scf.for %j = %c0 to %ns step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %a = layout.load %info, @numa_info::@cpu_apic[%j] : !llvm.ptr -> i64
        %same = arith.cmpi eq, %a, %apic : i64
        %nd = layout.load %info, @numa_info::@cpu_node[%j] : !llvm.ptr -> i64
        %v = arith.select %same, %nd, %acc : i64
        scf.yield %v : i64
      }
      func.call @put(%nodes, %i, %node) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Node count (at least 1) and the SLIT (N localities, then an N x N
  // byte matrix @44 indexed by proximity domain) re-indexed by dense id;
  // no distances when a domain is not a SLIT locality.
  func.func private @numa_publish(%info: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nd = layout.load %info, @numa_info::@ndom : !llvm.ptr -> i64
    %cnt = arith.maxui %nd, %c1 : i64
    %ng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    llvm.store %cnt, %ng : i64, !llvm.ptr
    %t = layout.load %info, @numa_info::@slit : !llvm.ptr -> i64
    %hast = arith.cmpi ne, %t, %c0 : i64
    %hasn = arith.cmpi ne, %nd, %c0 : i64
    %has = arith.andi %hast, %hasn : i1
    scf.if %has {
      %c4 = arith.constant 4 : i64
      %c36 = arith.constant 36 : i64
      %c44 = arith.constant 44 : i64
      %lenp = arith.addi %t, %c4 : i64
      %len = func.call @ld32(%lenp) : (i64) -> i64
      %np = arith.addi %t, %c36 : i64
      %n = func.call @ld64(%np) : (i64) -> i64
      // n <= len keeps n * n from overflowing.
      %sane = arith.cmpi ule, %n, %len : i64
      %nn = arith.muli %n, %n : i64
      %need = arith.addi %nn, %c44 : i64
      %fits0 = arith.cmpi ule, %need, %len : i64
      %fits = arith.andi %sane, %fits0 : i1
      %ok = scf.for %a = %c0 to %nd step %c1 iter_args(%acc = %fits) -> (i1) : i64 {
        %d = layout.load %info, @numa_info::@dom[%a] : !llvm.ptr -> i64
        %in = arith.cmpi ult, %d, %n : i64
        %v = arith.andi %acc, %in : i1
        scf.yield %v : i1
      }
      scf.if %ok {
        %dist = llvm.mlir.addressof @acpi_slit_dist : !llvm.ptr
        %m = arith.addi %t, %c44 : i64
        scf.for %a = %c0 to %nd step %c1 : i64 {
          %da = layout.load %info, @numa_info::@dom[%a] : !llvm.ptr -> i64
          %row = arith.muli %da, %n : i64
          %rp = arith.addi %m, %row : i64
          %ra = arith.muli %a, %nd : i64
          scf.for %b = %c0 to %nd step %c1 : i64 {
            %db = layout.load %info, @numa_info::@dom[%b] : !llvm.ptr -> i64
            %cp = arith.addi %rp, %db : i64
            %v = func.call @ld8(%cp) : (i64) -> i64
            %i = arith.addi %ra, %b : i64
            func.call @put(%dist, %i, %v) : (!llvm.ptr, i64, i64) -> ()
          }
        }
        %sg = llvm.mlir.addressof @acpi_slit_count : !llvm.ptr
        llvm.store %nd, %sg : i64, !llvm.ptr
      }
    }
    return
  }

  // Dense node of the SRAT memory range holding `pa`; 0 outside them.
  func.func private @mem_node(%info: !llvm.ptr, %pa: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %info, @numa_info::@nmem : !llvm.ptr -> i64
    %node = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e = layout.addr %info, @numa_info::@mem[%i] : !llvm.ptr
      %base = layout.load %e, @numa_mem::@base : !llvm.ptr -> i64
      %len = layout.load %e, @numa_mem::@len : !llvm.ptr -> i64
      %nd = layout.load %e, @numa_mem::@node : !llvm.ptr -> i64
      %end = arith.addi %base, %len : i64
      %ge = arith.cmpi uge, %pa, %base : i64
      %lt = arith.cmpi ult, %pa, %end : i64
      %in = arith.andi %ge, %lt : i1
      %v = arith.select %in, %nd, %acc : i64
      scf.yield %v : i64
    }
    return %node : i64
  }

  // NUMA node of a physical address (boot SRAT).
  func.func @acpi_mem_node(%pa: i64) -> i64 {
    %info = llvm.mlir.addressof @srat : !llvm.ptr
    %n = func.call @mem_node(%info, %pa) : (!llvm.ptr, i64) -> i64
    return %n : i64
  }

  // End of the run of addresses from `pa` on that all share one node: the
  // smallest SRAT memory-range boundary (base or end) above pa, or -1 when
  // none lies above it.  No range starts or ends inside [pa, end), so
  // acpi_mem_node is constant there: mm/phys.mlir tags page descriptors
  // run by run, O(ranges) per run instead of per page.
  func.func @acpi_mem_run_end(%pa: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %none = arith.constant -1 : i64
    %info = llvm.mlir.addressof @srat : !llvm.ptr
    %n = layout.load %info, @numa_info::@nmem : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %none) -> (i64) : i64 {
      %e = layout.addr %info, @numa_info::@mem[%i] : !llvm.ptr
      %base = layout.load %e, @numa_mem::@base : !llvm.ptr -> i64
      %len = layout.load %e, @numa_mem::@len : !llvm.ptr -> i64
      %end = arith.addi %base, %len : i64
      %ba = arith.cmpi ugt, %base, %pa : i64
      %b1 = arith.minui %acc, %base : i64
      %a1 = arith.select %ba, %b1, %acc : i64
      %ea = arith.cmpi ugt, %end, %pa : i64
      %e1 = arith.minui %a1, %end : i64
      %a2 = arith.select %ea, %e1, %a1 : i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  // NUMA parse of the `n` tables whose addresses are in tables[], in that
  // order, into a zeroed @numa_info `info`: MADT APIC ids to ids[] (up to
  // MAX_CPUS), the dense node of each to nodes[].  Returns the MADT CPU
  // count.  acpi_init calls it over the firmware's table list.
  func.func @acpi_numa_parse(%tables: !llvm.ptr, %n: i64, %info: !llvm.ptr, %ids: !llvm.ptr, %nodes: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %count = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %count : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %tp = llvm.getelementptr %tables[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t = llvm.load %tp : !llvm.ptr -> i64
      func.call @numa_table(%t, %info, %ids, %count) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %ncpu = llvm.load %count : !llvm.ptr -> i64
    func.call @numa_resolve(%info, %ids, %ncpu, %nodes) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    return %ncpu : i64
  }

  // DMAR: the table (its remapping structures are parsed by io/vtd_*.mlir)
  // and its flags @37 (bit 0 INTR_REMAP).
  func.func private @parse_dmar(%t: i64) {
    %c4 = arith.constant 4 : i64
    %c37 = arith.constant 37 : i64
    %c48 = arith.constant 48 : i64
    %lenp = arith.addi %t, %c4 : i64
    %len = func.call @ld32(%lenp) : (i64) -> i64
    %enough = arith.cmpi uge, %len, %c48 : i64
    scf.if %enough {
      %pg = llvm.mlir.addressof @acpi_dmar_ptr : !llvm.ptr
      llvm.store %t, %pg : i64, !llvm.ptr
      %fp = arith.addi %t, %c37 : i64
      %fl = func.call @ld8(%fp) : (i64) -> i64
      %fg = llvm.mlir.addressof @acpi_dmar_flags : !llvm.ptr
      llvm.store %fl, %fg : i64, !llvm.ptr
    }
    return
  }

  // HPET: the first event timer block in system memory.
  func.func private @parse_hpet(%t: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c40 = arith.constant 40 : i64
    %c44 = arith.constant 44 : i64
    %c56 = arith.constant 56 : i64
    %lenp = arith.addi %t, %c4 : i64
    %len = func.call @ld32(%lenp) : (i64) -> i64
    %enough = arith.cmpi uge, %len, %c56 : i64
    scf.if %enough {
      %sp = arith.addi %t, %c40 : i64
      %space = func.call @ld8(%sp) : (i64) -> i64
      %ap = arith.addi %t, %c44 : i64
      %base = func.call @ld64(%ap) : (i64) -> i64
      %g = llvm.mlir.addressof @acpi_hpet_base : !llvm.ptr
      %prev = llvm.load %g : !llvm.ptr -> i64
      %mem = arith.cmpi eq, %space, %c0 : i64
      %first = arith.cmpi eq, %prev, %c0 : i64
      %ok = arith.andi %mem, %first : i1
      scf.if %ok {
        llvm.store %base, %g : i64, !llvm.ptr
      }
    }
    return
  }

  // SSDT: the VGIA name of the vmgenid device (see the header).
  func.func private @parse_ssdt(%t: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c36 = arith.constant 36 : i64
    %c40 = arith.constant 40 : i64
    %vgia = arith.constant 1095321430 : i64
    %name = arith.constant 8 : i64
    %dword = arith.constant 12 : i64
    %lenp = arith.addi %t, %c4 : i64
    %len = func.call @ld32(%lenp) : (i64) -> i64
    %body = arith.addi %t, %c36 : i64
    %end0 = arith.addi %t, %len : i64
    // The declaration needs 10 bytes.
    %c10 = arith.constant 10 : i64
    %end = arith.subi %end0, %c10 : i64
    %found = scf.for %a = %body to %end step %c1 iter_args(%f = %c0) -> (i64) : i64 {
      %op = func.call @ld8(%a) : (i64) -> i64
      %isname = arith.cmpi eq, %op, %name : i64
      %r = scf.if %isname -> (i64) {
        %np = arith.addi %a, %c1 : i64
        %n = func.call @ld32(%np) : (i64) -> i64
        %pp = arith.addi %a, %c5 : i64
        %pre = func.call @ld8(%pp) : (i64) -> i64
        %isv = arith.cmpi eq, %n, %vgia : i64
        %isd = arith.cmpi eq, %pre, %dword : i64
        %hit = arith.andi %isv, %isd : i1
        %vp = arith.addi %a, %c6 : i64
        %v = scf.if %hit -> (i64) {
          %x = func.call @ld32(%vp) : (i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %f : i64
        }
        scf.yield %v : i64
      } else {
        scf.yield %f : i64
      }
      scf.yield %r : i64
    }
    %some = arith.cmpi ne, %found, %c0 : i64
    scf.if %some {
      %g = llvm.mlir.addressof @acpi_vmgenid_guid : !llvm.ptr
      %guid = arith.addi %found, %c40 : i64
      llvm.store %guid, %g : i64, !llvm.ptr
    }
    return
  }

  // The non-NUMA tables; acpi_numa_parse handles the NUMA part.
  func.func private @dispatch(%t: i64) {
    %s = func.call @sig(%t) : (i64) -> i64
    %apic = arith.constant 1128878145 : i64
    %mcfg = arith.constant 1195787085 : i64
    %facp = arith.constant 1346584902 : i64
    %dmar = arith.constant 1380011332 : i64
    %is_apic = arith.cmpi eq, %s, %apic : i64
    scf.if %is_apic {
      func.call @parse_madt(%t) : (i64) -> ()
    }
    %is_mcfg = arith.cmpi eq, %s, %mcfg : i64
    scf.if %is_mcfg {
      func.call @parse_mcfg(%t) : (i64) -> ()
    }
    %is_facp = arith.cmpi eq, %s, %facp : i64
    scf.if %is_facp {
      func.call @parse_fadt(%t) : (i64) -> ()
    }
    %is_dmar = arith.cmpi eq, %s, %dmar : i64
    scf.if %is_dmar {
      func.call @parse_dmar(%t) : (i64) -> ()
    }
    %hpet = arith.constant 1413828680 : i64
    %is_hpet = arith.cmpi eq, %s, %hpet : i64
    scf.if %is_hpet {
      func.call @parse_hpet(%t) : (i64) -> ()
    }
    %ssdt = arith.constant 1413763923 : i64
    %is_ssdt = arith.cmpi eq, %s, %ssdt : i64
    scf.if %is_ssdt {
      func.call @parse_ssdt(%t) : (i64) -> ()
    }
    return
  }

  // Returns the number of enabled CPUs in the MADT (0 without ACPI).
  func.func @acpi_init() -> i64 {
    %rg = llvm.mlir.addressof @rsdp_paddr : !llvm.ptr
    %given = llvm.load %rg : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %has = arith.cmpi ne, %given, %c0 : i64
    %rsdp = scf.if %has -> (i64) {
      scf.yield %given : i64
    } else {
      %f = func.call @find_rsdp() : () -> i64
      llvm.store %f, %rg : i64, !llvm.ptr
      scf.yield %f : i64
    }
    %valid = arith.cmpi ne, %rsdp, %c0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // The firmware's table addresses, in RSDT/XSDT order.
    %list:2 = scf.if %valid -> (!llvm.ptr, i64) {
      %c15 = arith.constant 15 : i64
      %c16 = arith.constant 16 : i64
      %c24 = arith.constant 24 : i64
      %c2 = arith.constant 2 : i64
      %revp = arith.addi %rsdp, %c15 : i64
      %rev = func.call @ld8(%revp) : (i64) -> i64
      %is2 = arith.cmpi uge, %rev, %c2 : i64
      %xp = arith.addi %rsdp, %c24 : i64
      %rp = arith.addi %rsdp, %c16 : i64
      %xsdt = func.call @ld64(%xp) : (i64) -> i64
      %rsdt = func.call @ld32(%rp) : (i64) -> i64
      %usex0 = arith.cmpi ne, %xsdt, %c0 : i64
      %usex = arith.andi %is2, %usex0 : i1
      %root = arith.select %usex, %xsdt, %rsdt : i64
      %c1 = arith.constant 1 : i64
      %c4 = arith.constant 4 : i64
      %c8 = arith.constant 8 : i64
      %c36 = arith.constant 36 : i64
      %step = arith.select %usex, %c8, %c4 : i64
      %lp = arith.addi %root, %c4 : i64
      %len = func.call @ld32(%lp) : (i64) -> i64
      %first = arith.addi %root, %c36 : i64
      %end = arith.addi %root, %len : i64
      %body = arith.subi %len, %c36 : i64
      %cap0 = arith.divui %body, %step : i64
      %cap = arith.addi %cap0, %c1 : i64
      %tables = llvm.alloca %cap x i64 : (i64) -> !llvm.ptr
      %k = scf.for %e = %first to %end step %step iter_args(%k0 = %c0) -> (i64) : i64 {
        %t = scf.if %usex -> (i64) {
          %v = func.call @ld64(%e) : (i64) -> i64
          scf.yield %v : i64
        } else {
          %v = func.call @ld32(%e) : (i64) -> i64
          scf.yield %v : i64
        }
        %nz = arith.cmpi ne, %t, %c0 : i64
        %k1 = scf.if %nz -> (i64) {
          func.call @dispatch(%t) : (i64) -> ()
          %slot = llvm.getelementptr %tables[%k0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %t, %slot : i64, !llvm.ptr
          %kn = arith.addi %k0, %c1 : i64
          scf.yield %kn : i64
        } else {
          scf.yield %k0 : i64
        }
        scf.yield %k1 : i64
      }
      scf.yield %tables, %k : !llvm.ptr, i64
    } else {
      %m = llvm.mlir.addressof @msg_none : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %null, %c0 : !llvm.ptr, i64
    }
    %info = llvm.mlir.addressof @srat : !llvm.ptr
    %ids = llvm.mlir.addressof @acpi_apic_ids : !llvm.ptr
    %cpunode = llvm.mlir.addressof @acpi_cpu_node : !llvm.ptr
    %n = func.call @acpi_numa_parse(%list#0, %list#1, %info, %ids, %cpunode) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %cg = llvm.mlir.addressof @acpi_cpu_count : !llvm.ptr
    llvm.store %n, %cg : i64, !llvm.ptr
    func.call @numa_publish(%info) : (!llvm.ptr) -> ()
    %m1 = llvm.mlir.addressof @msg_acpi : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %m2 = llvm.mlir.addressof @msg_nodes : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %ng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %nodes = llvm.load %ng : !llvm.ptr -> i64
    llvm.call @putu64(%nodes) : (i64) -> ()
    %m3 = llvm.mlir.addressof @msg_ecam : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    %eg = llvm.mlir.addressof @acpi_ecam : !llvm.ptr
    %ecam = llvm.load %eg : !llvm.ptr -> i64
    llvm.call @puthex(%ecam) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return %n : i64
  }

  llvm.func @serial_flush()

  func.func @acpi_apic_id(%i: i64) -> i64 {
    %ids = llvm.mlir.addressof @acpi_apic_ids : !llvm.ptr
    %p = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // S5 soft-off: SLP_TYPa = 0 (QEMU Q35 \_S5), SLP_EN, after the console
  // output still queued for the UART is written.  Returns -1 when the FADT
  // gave no PM1a control port.
  func.func @q35_shutdown() -> i64 {
    llvm.call @serial_flush() : () -> ()
    %g = llvm.mlir.addressof @acpi_pm1a : !llvm.ptr
    %port = llvm.load %g : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %max = arith.constant 65535 : i64
    %nz = arith.cmpi ne, %port, %c0 : i64
    %io = arith.cmpi ule, %port, %max : i64
    %ok = arith.andi %nz, %io : i1
    scf.if %ok {
      %p16 = arith.trunci %port : i64 to i16
      %slp = arith.constant 8192 : i16
      native.outw %p16, %slp
    }
    %neg = arith.constant -1 : i64
    return %neg : i64
  }

  // The FADT reset register: writes {space id, address, value} to out[0..2]
  // and returns true, or false when the FADT gave none.
  func.func @acpi_reset_reg(%out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %rg = llvm.mlir.addressof @reset_reg : !llvm.ptr
    %vp = llvm.getelementptr %rg[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %valid = llvm.load %vp : !llvm.ptr -> i64
    %has = arith.cmpi ne, %valid, %c0 : i64
    scf.if %has {
      scf.for %i = %c0 to %c3 step %c1 : i64 {
        %k = arith.addi %i, %c1 : i64
        %sp = llvm.getelementptr %rg[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %sp : !llvm.ptr -> i64
        func.call @put(%out, %i, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return %has : i1
  }

  // Busy-waits us microseconds on the monotonic clock (interrupts may be
  // off).
  func.func private @spin_us(%us: i64) {
    %k = arith.constant 1000 : i64
    %ns = arith.muli %us, %k : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.while : () -> () {
      %t = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t, %t0 : i64
      %wait = arith.cmpi ult, %d, %ns : i64
      scf.condition(%wait)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  // "reboot: via <name>" on the console, written out before the attempt.
  func.func private @reboot_say(%name: !llvm.ptr) {
    %m = llvm.mlir.addressof @msg_via : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @serial_flush() : () -> ()
    return
  }

  // One byte to the FADT reset register by its address space (ACPI 6.5
  // §5.2.3.2): 0 system memory (mapped uncached first), 1 system I/O, 2 PCI
  // configuration space of bus 0 {device @32..47, function @16..31,
  // offset @0..15}, written through the MCFG ECAM window.  False when there
  // is no register or its space is none of these.
  func.func private @reset_acpi() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = arith.constant 3 : i64
    %r = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    %has = func.call @acpi_reset_reg(%r) : (!llvm.ptr) -> i1
    %done = scf.if %has -> (i1) {
      %space = llvm.load %r : !llvm.ptr -> i64
      %ap = llvm.getelementptr %r[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %addr = llvm.load %ap : !llvm.ptr -> i64
      %vp = llvm.getelementptr %r[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %val = llvm.load %vp : !llvm.ptr -> i64
      %v8 = arith.trunci %val : i64 to i8
      %eg = llvm.mlir.addressof @acpi_ecam : !llvm.ptr
      %ecam = llvm.load %eg : !llvm.ptr -> i64
      %max = arith.constant 65535 : i64
      %isio0 = arith.cmpi eq, %space, %c1 : i64
      %inio = arith.cmpi ule, %addr, %max : i64
      %isio = arith.andi %isio0, %inio : i1
      %ismem = arith.cmpi eq, %space, %c0 : i64
      %ispci0 = arith.cmpi eq, %space, %c2 : i64
      %hasecam = arith.cmpi ne, %ecam, %c0 : i64
      %ispci = arith.andi %ispci0, %hasecam : i1
      %m0 = arith.ori %isio, %ismem : i1
      %ok = arith.ori %m0, %ispci : i1
      scf.if %ok {
        %name = llvm.mlir.addressof @msg_acpi_reset : !llvm.ptr
        func.call @reboot_say(%name) : (!llvm.ptr) -> ()
      }
      scf.if %isio {
        %p16 = arith.trunci %addr : i64 to i16
        native.outb %p16, %v8
      }
      scf.if %ismem {
        %f = layout.constant @MEMTYPE_UC
        %m = llvm.call @paging_map(%addr, %c1, %f) : (i64, i64, i64) -> i64
        %p = llvm.inttoptr %addr : i64 to !llvm.ptr
        native.mmio_store %p, %v8 : i8
      }
      scf.if %ispci {
        %c12 = arith.constant 12 : i64
        %c15 = arith.constant 15 : i64
        %c16 = arith.constant 16 : i64
        %c32 = arith.constant 32 : i64
        %dev0 = arith.shrui %addr, %c32 : i64
        %dev = arith.andi %dev0, %max : i64
        %fn0 = arith.shrui %addr, %c16 : i64
        %fn = arith.andi %fn0, %max : i64
        %off = arith.andi %addr, %max : i64
        %d = arith.shli %dev, %c15 : i64
        %fs = arith.shli %fn, %c12 : i64
        %a0 = arith.addi %ecam, %d : i64
        %a1 = arith.addi %a0, %fs : i64
        %a = arith.addi %a1, %off : i64
        %p = llvm.inttoptr %a : i64 to !llvm.ptr
        native.mmio_store %p, %v8 : i8
      }
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %done : i1
  }

  // ICH9 reset control register (Linux arch/x86/kernel/reboot.c, BOOT_CF9
  // cold): clear SYS_RST and RST_CPU, set SYS_RST, then 50 us later
  // SYS_RST | RST_CPU | FULL_RST.
  func.func private @reset_cf9() {
    %name = llvm.mlir.addressof @msg_cf9 : !llvm.ptr
    func.call @reboot_say(%name) : (!llvm.ptr) -> ()
    %port = arith.constant 3321 : i16
    %keep = arith.constant -7 : i8
    %c2 = arith.constant 2 : i8
    %c14 = arith.constant 14 : i8
    %c50 = arith.constant 50 : i64
    %old = native.inb %port
    %cf9 = arith.andi %old, %keep : i8
    %a = arith.ori %cf9, %c2 : i8
    native.outb %port, %a
    func.call @spin_us(%c50) : (i64) -> ()
    %b = arith.ori %cf9, %c14 : i8
    native.outb %port, %b
    func.call @spin_us(%c50) : (i64) -> ()
    return
  }

  // 8042 keyboard controller CPU reset (Linux BOOT_KBD): ten times, wait
  // for an empty input buffer (status bit 1, at most 0x10000 polls), then
  // the pulse-output command 0xFE to port 0x64, 50 us apart.
  func.func private @reset_kbd() {
    %name = llvm.mlir.addressof @msg_kbd : !llvm.ptr
    func.call @reboot_say(%name) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c50 = arith.constant 50 : i64
    %polls = arith.constant 65536 : i64
    %port = arith.constant 100 : i16
    %ibf = arith.constant 2 : i8
    %z8 = arith.constant 0 : i8
    %pulse = arith.constant -2 : i8
    scf.for %i = %c0 to %c10 step %c1 : i64 {
      %w = scf.while (%k = %c0) : (i64) -> i64 {
        %s = native.inb %port
        %b = arith.andi %s, %ibf : i8
        %full = arith.cmpi ne, %b, %z8 : i8
        %more = arith.cmpi ult, %k, %polls : i64
        %go = arith.andi %full, %more : i1
        scf.condition(%go) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      func.call @spin_us(%c50) : (i64) -> ()
      native.outb %port, %pulse
      func.call @spin_us(%c50) : (i64) -> ()
    }
    return
  }

  // Triple fault: an IDT of limit 0, then an invalid opcode; the #UD, the
  // #GP its delivery raises and the resulting #DF all miss the IDT, which
  // resets the CPU (and on QEMU/KVM the machine).
  func.func private @reset_triple() {
    %name = llvm.mlir.addressof @msg_triple : !llvm.ptr
    func.call @reboot_say(%name) : (!llvm.ptr) -> ()
    %n = arith.constant 1 : i64
    %d = llvm.alloca %n x !llvm.array<2 x i64> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %z16 = arith.constant 0 : i16
    %z = arith.constant 0 : i64
    layout.store %z16, %d, @desc_ptr::@limit : i16, !llvm.ptr
    %bp = layout.addr %d, @desc_ptr::@base : !llvm.ptr
    llvm.store %z, %bp {alignment = 1 : i64} : i64, !llvm.ptr
    native.lidt %d
    llvm.intr.trap
    return
  }

  // Machine reset after the console output still queued is written.
  // method 0 tries, in Linux's native_machine_emergency_restart order, the
  // FADT reset register (skipped without one), the CF9 reset control
  // register, the 8042 pulse and a triple fault, waiting 50 ms after each
  // attempt that did not take effect; 1 acpi, 2 cf9, 3 kbd, 4 triple force
  // that one alone.  Interrupts are off on this CPU while it tries.
  // Returns -22 (EINVAL) for another method, -19 (ENODEV) for a forced acpi
  // without a usable reset register and -5 (EIO) when a forced method did
  // not reset; methods 0 and 4 do not return.  O(1).
  func.func @q35_reboot(%method: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %settle = arith.constant 50000 : i64
    %enodev = arith.constant -19 : i64
    %eio = arith.constant -5 : i64
    %einval = arith.constant -22 : i64
    %valid = arith.cmpi ule, %method, %c4 : i64
    %auto = arith.cmpi eq, %method, %c0 : i64
    %first = arith.select %auto, %c1, %method : i64
    %next = arith.addi %method, %c1 : i64
    %last0 = arith.select %auto, %c5, %next : i64
    // An invalid method runs no attempt.
    %last = arith.select %valid, %last0, %first : i64
    %init = arith.select %valid, %eio, %einval : i64
    %fl = native.irq_save
    llvm.call @serial_flush() : () -> ()
    %r = scf.for %k = %first to %last step %c1 iter_args(%st = %init) -> (i64) : i64 {
      %isacpi = arith.cmpi eq, %k, %c1 : i64
      %tried = scf.if %isacpi -> (i1) {
        %t = func.call @reset_acpi() : () -> i1
        scf.yield %t : i1
      } else {
        %iscf9 = arith.cmpi eq, %k, %c2 : i64
        %iskbd = arith.cmpi eq, %k, %c3 : i64
        scf.if %iscf9 {
          func.call @reset_cf9() : () -> ()
        } else {
          scf.if %iskbd {
            func.call @reset_kbd() : () -> ()
          } else {
            func.call @reset_triple() : () -> ()
          }
        }
        %t = arith.constant true
        scf.yield %t : i1
      }
      scf.if %tried {
        func.call @spin_us(%settle) : (i64) -> ()
      }
      %s = arith.select %tried, %eio, %enodev : i64
      scf.yield %s : i64
    }
    native.irq_restore %fl
    return %r : i64
  }
}
