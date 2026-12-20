// I/O APIC routing (io/ioapic.mlir), the interrupt-driven 16550 receive
// path (io/serial.mlir) and the unified input queue (io/input.mlir).  With
// VT-d interrupt remapping on (verify.sh iommu) the routes are remappable
// entries whose IRTE carries the vector and destination.
//
// test_input_merge needs the `uart-input` verify case: a keyboard with
// serial RING0MERGE and tools/input_feed.py, which
// waits for "INPUT READY", then writes "ring0" into COM1, types k, e, y on
// the keyboard through QMP and writes "!" into COM1, each step 300 ms
// apart.  The test expects exactly that sequence with those sources.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global external @acpi_isa_gsi() : !llvm.array<16 x i64>
  llvm.mlir.global external @acpi_isa_flags() : !llvm.array<16 x i64>
  llvm.mlir.global internal constant @merge_tag("RING0MERGE")
  llvm.mlir.global internal constant @merge_want("ring0key!")
  // Source of each expected character: 0 serial, 1 keyboard.
  llvm.mlir.global internal constant @merge_src(dense<[0, 0, 0, 0, 0, 1, 1, 1, 0]> : tensor<9xi8>) : !llvm.array<9 x i8>
  llvm.mlir.global internal constant @l_irq("irq\00")
  llvm.mlir.global internal constant @l_irqbad("irq x\00")
  llvm.mlir.global internal constant @o_irqbad("usage: irq\0A")
  llvm.mlir.global internal constant @p_gsi("gsi ")
  llvm.mlir.global internal constant @p_vector(" vector ")
  llvm.mlir.global internal constant @p_edge(" edge high\0A")
  llvm.mlir.global internal constant @p_unhandled("unhandled interrupts ")
  llvm.mlir.global internal constant @p_uart("uart rx: vector ")
  llvm.mlir.global internal constant @msg_ready("INPUT READY\0A\00")
  llvm.mlir.global internal constant @msg_nomerge("input: no RING0MERGE keyboard, merge test idle\0A\00")
  llvm.mlir.global internal constant @msg_merged("input: merged serial and keyboard characters in order\0A\00")
  llvm.func @ioapic_count() -> i64
  llvm.func @ioapic_route_gsi(i64, i64, i64, i64) -> i64
  llvm.func @ioapic_route_isa(i64, i64, i64) -> i64
  llvm.func @ioapic_entry(i64, !llvm.ptr) -> i64
  llvm.func @serial_rx_stat(i64) -> i64
  llvm.func @input_push(i64, i64)
  llvm.func @input_read_event(i64) -> i64
  llvm.func @input_read_char(i64) -> i64
  llvm.func @input_devices() -> i64
  llvm.func @input_dev_serial(i64, !llvm.ptr, i64) -> i64
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @vtd_irte_get(i64, !llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)

  func.func private @tab(%g: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Destination APIC id of redirection entry e: bits 56..63, or for a
  // remappable entry (bit 48) the xAPIC DST of its present IRTE (handle
  // bits 49..63 and 11), -1 when that IRTE is missing, not present or
  // names another vector.
  func.func private @rte_dest(%e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c49 = arith.constant 49 : i64
    %c56 = arith.constant 56 : i64
    %c255 = arith.constant 255 : i64
    %m1 = arith.constant -1 : i64
    %f0 = arith.shrui %e, %c48 : i64
    %f = arith.andi %f0, %c1 : i64
    %remap = arith.cmpi ne, %f, %c0 : i64
    %r = scf.if %remap -> (i64) {
      %h0 = arith.shrui %e, %c49 : i64
      %t0 = arith.shrui %e, %c11 : i64
      %t1 = arith.andi %t0, %c1 : i64
      %t = arith.shli %t1, %c15 : i64
      %h = arith.ori %h0, %t : i64
      %buf = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      %g = llvm.call @vtd_irte_get(%h, %buf) : (i64, !llvm.ptr) -> i64
      %lo = llvm.load %buf : !llvm.ptr -> i64
      %p = arith.andi %lo, %c1 : i64
      %v0 = arith.shrui %lo, %c16 : i64
      %v = arith.andi %v0, %c255 : i64
      %ev = arith.andi %e, %c255 : i64
      %d0 = arith.shrui %lo, %c40 : i64
      %d = arith.andi %d0, %c255 : i64
      %gok = arith.cmpi eq, %g, %c0 : i64
      %pok = arith.cmpi ne, %p, %c0 : i64
      %vok = arith.cmpi eq, %v, %ev : i64
      %k0 = arith.andi %gok, %pok : i1
      %k = arith.andi %k0, %vok : i1
      %x = arith.select %k, %d, %m1 : i64
      scf.yield %x : i64
    } else {
      %x = arith.shrui %e, %c56 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // QEMU's Q35 MADT overrides ISA IRQ 0 -> GSI 2 and IRQ 9 (SCI, level,
  // active high).  The serial line (IRQ 4) is routed to its vector on
  // CPU 0, edge-triggered and active high; a spare pin round-trips the
  // mode bits; bad requests fail.
  func.func @test_ioapic_routes() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %n = llvm.call @ioapic_count() : () -> i64
    %has = arith.cmpi uge, %n, %c1 : i64
    %e1 = func.call @t_expect(%c0, %has, %c1) : (i64, i1, i64) -> i64
    %gg = llvm.mlir.addressof @acpi_isa_gsi : !llvm.ptr
    %fg = llvm.mlir.addressof @acpi_isa_flags : !llvm.ptr
    %g0 = func.call @tab(%gg, %c0) : (!llvm.ptr, i64) -> i64
    %ov0 = arith.cmpi eq, %g0, %c2 : i64
    %e2 = func.call @t_expect(%e1, %ov0, %c2) : (i64, i1, i64) -> i64
    %f9 = func.call @tab(%fg, %c9) : (!llvm.ptr, i64) -> i64
    %c12 = arith.constant 12 : i64
    %trig = arith.andi %f9, %c12 : i64
    %lvl = arith.cmpi eq, %trig, %c12 : i64
    %e3 = func.call @t_expect(%e2, %lvl, %c3) : (i64, i1, i64) -> i64
    // IRQ 4 entry.
    %ent = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %g4 = func.call @tab(%gg, %c4) : (!llvm.ptr, i64) -> i64
    %rd = llvm.call @ioapic_entry(%g4, %ent) : (i64, !llvm.ptr) -> i64
    %e = llvm.load %ent : !llvm.ptr -> i64
    %vec = llvm.call @serial_rx_stat(%c3) : (i64) -> i64
    %m255 = arith.constant 255 : i64
    %ev = arith.andi %e, %m255 : i64
    %dest = func.call @rte_dest(%e) : (i64) -> i64
    %apic = llvm.call @cpu_apic_id(%c0) : (i64) -> i64
    // Fixed, physical, active high, edge, unmasked: bits 8..16 clear.
    %modebits = arith.constant 130816 : i64
    %mb = arith.andi %e, %modebits : i64
    %k0 = arith.cmpi eq, %rd, %c0 : i64
    %k1 = arith.cmpi eq, %ev, %vec : i64
    %k2 = arith.cmpi eq, %dest, %apic : i64
    %k3 = arith.cmpi eq, %mb, %c0 : i64
    %k4 = arith.cmpi ne, %vec, %c0 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %k23 = arith.andi %k2, %k3 : i1
    %k0123 = arith.andi %k01, %k23 : i1
    %kall = arith.andi %k0123, %k4 : i1
    %e4 = func.call @t_expect(%e3, %kall, %c4) : (i64, i1, i64) -> i64
    // Spare pin 7: active low + level.
    %spare = arith.constant 238 : i64
    %r7 = llvm.call @ioapic_route_gsi(%c7, %c0, %spare, %c3) : (i64, i64, i64, i64) -> i64
    %rd7 = llvm.call @ioapic_entry(%c7, %ent) : (i64, !llvm.ptr) -> i64
    %e7 = llvm.load %ent : !llvm.ptr -> i64
    %lowbits = arith.constant 131071 : i64
    %l7 = arith.andi %e7, %lowbits : i64
    // 0xEE | active low (1 << 13) | level (1 << 15)
    %want7 = arith.constant 41198 : i64
    %j0 = arith.cmpi eq, %r7, %c0 : i64
    %j1 = arith.cmpi eq, %l7, %want7 : i64
    %j2 = arith.cmpi eq, %rd7, %c0 : i64
    %j01 = arith.andi %j0, %j1 : i1
    %jall = arith.andi %j01, %j2 : i1
    %c5 = arith.constant 5 : i64
    %e5 = func.call @t_expect(%e4, %jall, %c5) : (i64, i1, i64) -> i64
    %far = arith.constant 100000 : i64
    %bv = arith.constant 5 : i64
    %b1 = llvm.call @ioapic_route_gsi(%far, %c0, %spare, %c0) : (i64, i64, i64, i64) -> i64
    %b2 = llvm.call @ioapic_route_gsi(%c7, %c0, %bv, %c0) : (i64, i64, i64, i64) -> i64
    %c16 = arith.constant 16 : i64
    %b3 = llvm.call @ioapic_route_isa(%c16, %c0, %spare) : (i64, i64, i64) -> i64
    %i1 = arith.cmpi eq, %b1, %enodev : i64
    %i2 = arith.cmpi eq, %b2, %einval : i64
    %i3 = arith.cmpi eq, %b3, %einval : i64
    %i12 = arith.andi %i1, %i2 : i1
    %iall = arith.andi %i12, %i3 : i1
    %c6 = arith.constant 6 : i64
    %e6 = func.call @t_expect(%e5, %iall, %c6) : (i64, i1, i64) -> i64
    return %e6 : i64
  }

  // `irq` lists the UART's pin as "gsi G vector V <destination> edge
  // high" (G its ISA IRQ 4 override, V its RX vector), then the
  // unhandled-interrupt and UART receive lines; arguments are refused
  // with the usage line.
  func.func @test_irq_shell() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c21 = arith.constant 21 : i64
    %c24 = arith.constant 24 : i64
    %cap = arith.constant 4096 : i64
    %z32 = arith.constant 0 : i32
    %nl = arith.constant 10 : i8
    %out = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %li = llvm.mlir.addressof @l_irq : !llvm.ptr
    %st, %n = func.call @t_sh_capture(%li, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %k0 = arith.cmpi eq, %st, %c0 : i64
    %e1 = func.call @t_expect(%c0, %k0, %c1) : (i64, i1, i64) -> i64
    // The expected start of the UART's line: "gsi G vector V ".
    %want = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %gg = llvm.mlir.addressof @acpi_isa_gsi : !llvm.ptr
    %gsi = func.call @tab(%gg, %c4) : (!llvm.ptr, i64) -> i64
    %vec = llvm.call @serial_rx_stat(%c3) : (i64) -> i64
    %pg = llvm.mlir.addressof @p_gsi : !llvm.ptr
    "llvm.intr.memcpy"(%want, %pg, %c4) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %w1 = llvm.getelementptr %want[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ng = llvm.call @fmt_u64(%w1, %c24, %gsi, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %at1 = arith.addi %c4, %ng : i64
    %w2 = llvm.getelementptr %want[%at1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pv = llvm.mlir.addressof @p_vector : !llvm.ptr
    "llvm.intr.memcpy"(%w2, %pv, %c8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %at2 = arith.addi %at1, %c8 : i64
    %w3 = llvm.getelementptr %want[%at2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nv = llvm.call @fmt_u64(%w3, %c24, %vec, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %at3 = arith.addi %at2, %nv : i64
    %w4 = llvm.getelementptr %want[%at3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sp = arith.constant 32 : i8
    llvm.store %sp, %w4 : i8, !llvm.ptr
    %plen = arith.addi %at3, %c1 : i64
    // Scan the lines: the UART's (prefix, then " edge high" at its end),
    // the unhandled line and the UART counters line.
    %pe = llvm.mlir.addressof @p_edge : !llvm.ptr
    %pu = llvm.mlir.addressof @p_unhandled : !llvm.ptr
    %pr = llvm.mlir.addressof @p_uart : !llvm.ptr
    %found:4 = scf.for %i = %c0 to %n step %c1 iter_args(%start = %c0, %fg = %c0, %fu = %c0, %fr = %c0) -> (i64, i64, i64, i64) : i64 {
      %bp = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %bp : !llvm.ptr -> i8
      %eol = arith.cmpi eq, %b, %nl : i8
      %res:4 = scf.if %eol -> (i64, i64, i64, i64) {
        %line = llvm.getelementptr %out[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ll0 = arith.subi %i, %start : i64
        %ll = arith.addi %ll0, %c1 : i64
        %lg = arith.cmpi uge, %ll, %plen : i64
        %g = scf.if %lg -> (i64) {
          %d = llvm.call @memcmp(%line, %want, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %pm = arith.cmpi eq, %d, %z32 : i32
          %tail0 = arith.subi %i, %c10 : i64
          %tp = llvm.getelementptr %out[%tail0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %d2 = llvm.call @memcmp(%tp, %pe, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %tm = arith.cmpi eq, %d2, %z32 : i32
          %both = arith.andi %pm, %tm : i1
          %v = arith.extui %both : i1 to i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        %ul = arith.cmpi uge, %ll, %c21 : i64
        %u = scf.if %ul -> (i64) {
          %d = llvm.call @memcmp(%line, %pu, %c21) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %m = arith.cmpi eq, %d, %z32 : i32
          %v = arith.extui %m : i1 to i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        %rl = arith.cmpi uge, %ll, %c16 : i64
        %rr = scf.if %rl -> (i64) {
          %d = llvm.call @memcmp(%line, %pr, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %m = arith.cmpi eq, %d, %z32 : i32
          %v = arith.extui %m : i1 to i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        %next = arith.addi %i, %c1 : i64
        %fg2 = arith.ori %fg, %g : i64
        %fu2 = arith.ori %fu, %u : i64
        %fr2 = arith.ori %fr, %rr : i64
        scf.yield %next, %fg2, %fu2, %fr2 : i64, i64, i64, i64
      } else {
        scf.yield %start, %fg, %fu, %fr : i64, i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2, %res#3 : i64, i64, i64, i64
    }
    %kg = arith.cmpi ne, %found#1, %c0 : i64
    %e2 = func.call @t_expect(%e1, %kg, %c2) : (i64, i1, i64) -> i64
    %ku = arith.cmpi ne, %found#2, %c0 : i64
    %kr = arith.cmpi ne, %found#3, %c0 : i64
    %kur = arith.andi %ku, %kr : i1
    %e3 = func.call @t_expect(%e2, %kur, %c3) : (i64, i1, i64) -> i64
    %lb = llvm.mlir.addressof @l_irqbad : !llvm.ptr
    %sb, %nb = func.call @t_sh_capture(%lb, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    // The usage line is the session's text.
    %kb0 = arith.cmpi eq, %sb, %c2 : i64
    %kb1 = arith.cmpi eq, %nb, %c11 : i64
    %ou = llvm.mlir.addressof @o_irqbad : !llvm.ptr
    %kb2 = scf.if %kb1 -> (i1) {
      %m = llvm.call @memcmp(%out, %ou, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %m, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %kb = arith.andi %kb0, %kb2 : i1
    %e4 = func.call @t_expect(%e3, %kb, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %e4 : i64
  }

  // Next serial-sourced character within `ns`, skipping keyboard input;
  // an error when none arrives.
  func.func private @next_serial(%ns: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %m255 = arith.constant 255 : i64
    %etimedout = arith.constant -110 : i64
    %pending = arith.constant -9223372036854775808 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %ns : i64
    %r = scf.while (%st = %pending) : (i64) -> i64 {
      %go = arith.cmpi eq, %st, %pending : i64
      scf.condition(%go) %st : i64
    } do {
    ^bb0(%st2: i64):
      %now = llvm.call @monotonic_ns() : () -> i64
      %left = arith.subi %dl, %now : i64
      %over = arith.cmpi sle, %left, %c0 : i64
      %v = scf.if %over -> (i64) {
        scf.yield %etimedout : i64
      } else {
        %ev = llvm.call @input_read_event(%left) : (i64) -> i64
        %bad = arith.cmpi slt, %ev, %c0 : i64
        %src = arith.shrui %ev, %c8 : i64
        %uart = arith.cmpi eq, %src, %c0 : i64
        %ch = arith.andi %ev, %m255 : i64
        %keep = arith.select %uart, %ch, %pending : i64
        %x = arith.select %bad, %ev, %keep : i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @wake_reader(%unused: !llvm.ptr) -> i64 {
    %second = arith.constant 2000000000 : i64
    %ch = func.call @next_serial(%second) : (i64) -> i64
    return %ch : i64
  }

  // A blocked reader excludes a second one (-EBUSY) and is woken by a
  // serial-sourced character pushed into the queue (what the UART's RX
  // interrupt does); a reader with nothing to read times out on time.
  func.func @test_input_wake() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ebusy = arith.constant -16 : i64
    %etimedout = arith.constant -110 : i64
    %fp = work.fn_addr @wake_reader
    %z = llvm.mlir.zero : !llvm.ptr
    %io = arith.constant 1 : i32
    %t = work.spawn @wake_reader(%z) io
    %ms50 = arith.constant 50000000 : i64
    %s1 = llvm.call @sleep_ns(%ms50) : (i64) -> i1
    // Keyboard input (vinput case) can briefly release the reader between
    // two reads: one -EBUSY in three tries shows the exclusion.
    %busy = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %r = llvm.call @input_read_event(%c0) : (i64) -> i64
      %b = arith.cmpi eq, %r, %ebusy : i64
      %inc = arith.select %b, %c1, %c0 : i64
      %a = arith.addi %acc, %inc : i64
      scf.yield %a : i64
    }
    %wasbusy = arith.cmpi ne, %busy, %c0 : i64
    %e1 = func.call @t_expect(%c0, %wasbusy, %c1) : (i64, i1, i64) -> i64
    %w = arith.constant 87 : i64
    llvm.call @input_push(%w, %c0) : (i64, i64) -> ()
    %got = work.join %t
    %woke = arith.cmpi eq, %got, %w : i64
    %e2 = func.call @t_expect(%e1, %woke, %c2) : (i64, i1, i64) -> i64
    // 30 ms timeout: -ETIMEDOUT after at least 30 ms (keyboard characters
    // restart the wait).
    %ms30 = arith.constant 30000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %to = scf.while (%st = %c0) : (i64) -> i64 {
      %r = llvm.call @input_read_char(%ms30) : (i64) -> i64
      %done = arith.cmpi slt, %r, %c0 : i64
      %true = arith.constant true
      %more = arith.xori %done, %true : i1
      scf.condition(%more) %r : i64
    } do {
    ^bb0(%x: i64):
      scf.yield %x : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %istmo = arith.cmpi eq, %to, %etimedout : i64
    %long = arith.cmpi uge, %dt, %ms30 : i64
    %k = arith.andi %istmo, %long : i1
    %e3 = func.call @t_expect(%e2, %k, %c3) : (i64, i1, i64) -> i64
    return %e3 : i64
  }

  func.func private @find_merge_kbd() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %false = arith.constant false
    %n = llvm.call @input_devices() : () -> i64
    %sb = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
    %tag = llvm.mlir.addressof @merge_tag : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %false) -> (i1) : i64 {
      %len = llvm.call @input_dev_serial(%i, %sb, %c64) : (i64, !llvm.ptr, i64) -> i64
      %l10 = arith.cmpi eq, %len, %c10 : i64
      %hit = scf.if %l10 -> (i1) {
        %d = llvm.call @memcmp(%sb, %tag, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z = arith.constant 0 : i32
        %e = arith.cmpi eq, %d, %z : i32
        scf.yield %e : i1
      } else {
        scf.yield %false : i1
      }
      %x = arith.ori %acc, %hit : i1
      scf.yield %x : i1
    }
    return %r : i1
  }

  // Host serial input and keyboard keys arrive through the one queue in
  // the order they were produced, each tagged with its source.
  func.func @test_input_merge() -> i64 attributes {test.cases = "uart-input"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %m255 = arith.constant 255 : i64
    %present = func.call @find_merge_kbd() : () -> i1
    %r = scf.if %present -> (i64) {
      %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %want = llvm.mlir.addressof @merge_want : !llvm.ptr
      %srcs = llvm.mlir.addressof @merge_src : !llvm.ptr
      %span = arith.constant 30000000000 : i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %dl = arith.addi %t0, %span : i64
      %bad = scf.for %i = %c0 to %c9 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %now = llvm.call @monotonic_ns() : () -> i64
        %left = arith.subi %dl, %now : i64
        %one = arith.constant 1 : i64
        %l1 = arith.maxsi %left, %one : i64
        %ev = llvm.call @input_read_event(%l1) : (i64) -> i64
        %wp = llvm.getelementptr %want[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %w8 = llvm.load %wp : !llvm.ptr -> i8
        %w = arith.extui %w8 : i8 to i64
        %sp = llvm.getelementptr %srcs[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<9 x i8>
        %s8 = llvm.load %sp : !llvm.ptr -> i8
        %s = arith.extui %s8 : i8 to i64
        %ws = arith.shli %s, %c8 : i64
        %we = arith.ori %ws, %w : i64
        %ok = arith.cmpi eq, %ev, %we : i64
        // First mismatch: position + 1.
        %clean = arith.cmpi eq, %acc, %c0 : i64
        %pos = arith.addi %i, %c1 : i64
        %nb = arith.select %ok, %c0, %pos : i64
        %x = arith.select %clean, %nb, %acc : i64
        scf.yield %x : i64
      }
      %good = arith.cmpi eq, %bad, %c0 : i64
      scf.if %good {
        %mm = llvm.mlir.addressof @msg_merged : !llvm.ptr
        llvm.call @puts(%mm) : (!llvm.ptr) -> ()
      }
      scf.yield %bad : i64
    } else {
      %why = llvm.mlir.addressof @msg_nomerge : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
