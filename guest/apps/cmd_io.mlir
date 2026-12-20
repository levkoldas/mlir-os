// Device shell commands (guest/apps/commands.txt): pci, irq, cons, vsock
// (blk: apps/cmd_blk.mlir).  Each is `fn(stage context) -> status` over
// the shell's output API (apps/shell.mlir); a command whose device is
// absent fails with ENODEV.  The usage lines @sh_usage_<name> come from
// commands.txt (`r0-gen mph`).
//
//   pci                          every recorded function: index, b:d.f,
//                                vendor:device read live from configuration
//                                space, virtio type, MSI-X table size,
//                                present or gone, and the native hot-plug
//                                slot above it (button, presence)
//   pci eject <index>            powers the function's hot-plug slot off
//                                (PCIe 6.0 §6.7.1.5, the answer to its
//                                attention button)
//   irq                          programmed I/O APIC redirection entries
//                                (vector, destination APIC or IRTE handle,
//                                trigger, polarity, mask), interrupts no
//                                handler took, UART receive counters
//   cons                         virtio-console ports: id, name, console,
//                                host/guest open, size
//   cons write <port> <text>     opens the port's guest side if needed and
//                                sends the text and a newline
//   cons read <port> [ms]        received bytes up to a newline (4 KiB at
//                                most; the first wait up to ms, default
//                                5000); <port> is `console`, an id or a name
//   vsock                        local CID, SEQPACKET, control counters and
//                                every connection (state, ports, bytes,
//                                credit), like `ss`
//   vsock connect [-s] <cid> <port> [text]
//   vsock listen [-s] <port> [text]
//                                one stream (-s: SEQPACKET) connection,
//                                like `nc --vsock`: sends the text (stream:
//                                plus a newline; SEQPACKET: one message
//                                with EOR), shuts its sending side down and
//                                prints what arrives until the peer's end
//                                (SEQPACKET: one line per message,
//                                " [truncated]" past 4 KiB)
// Every listing is O(devices x their queues / ports / connections).
module {
  llvm.mlir.global external constant @sh_usage_pci() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_irq() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_cons() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_vsock() : !llvm.array<0 x i8>
  llvm.mlir.global external @acpi_ioapic_gsi() : !llvm.array<8 x i64>

  llvm.mlir.global internal constant @s_pci("pci\00")
  llvm.mlir.global internal constant @s_cons("cons\00")
  llvm.mlir.global internal constant @s_vsock("vsock\00")
  llvm.mlir.global internal constant @s_read("read\00")
  llvm.mlir.global internal constant @s_write("write\00")
  llvm.mlir.global internal constant @s_eject("eject\00")
  llvm.mlir.global internal constant @s_console("console\00")
  llvm.mlir.global internal constant @s_connect("connect\00")
  llvm.mlir.global internal constant @s_listen("listen\00")
  llvm.mlir.global internal constant @s_seqflag("-s\00")
  llvm.mlir.global internal constant @s_dash("-\00")

  // pci
  llvm.mlir.global internal constant @p_msix(" msix \00")
  llvm.mlir.global internal constant @p_present(" present\00")
  llvm.mlir.global internal constant @p_gone(" gone\00")
  llvm.mlir.global internal constant @p_slot(" slot\00")
  llvm.mlir.global internal constant @p_button(" button\00")
  llvm.mlir.global internal constant @p_occupied(" occupied\00")
  llvm.mlir.global internal constant @p_empty(" empty\00")
  llvm.mlir.global internal constant @p_changed(" changed\00")
  llvm.mlir.global internal constant @p_ejected(": slot powered off\0A\00")
  llvm.mlir.global internal constant @p_ejectfail("pci eject\00")
  llvm.mlir.global internal constant @p_virtio("virtio-\00")
  // Virtio device ids with a driver here (io/device.mlir) and their names
  // in 8-byte slots.

  // irq
  llvm.mlir.global internal constant @i_gsi("gsi \00")
  llvm.mlir.global internal constant @i_vector(" vector \00")
  llvm.mlir.global internal constant @i_apic(" apic \00")
  llvm.mlir.global internal constant @i_irte(" irte \00")
  llvm.mlir.global internal constant @i_edge(" edge\00")
  llvm.mlir.global internal constant @i_level(" level\00")
  llvm.mlir.global internal constant @i_high(" high\00")
  llvm.mlir.global internal constant @i_low(" low\00")
  llvm.mlir.global internal constant @i_masked(" masked\00")
  llvm.mlir.global internal constant @i_unhandled("unhandled interrupts \00")
  llvm.mlir.global internal constant @i_uart("uart rx: vector \00")
  llvm.mlir.global internal constant @i_interrupts(" interrupts \00")
  llvm.mlir.global internal constant @i_bytes(" bytes \00")
  llvm.mlir.global internal constant @i_overruns(" overruns \00")

  // cons
  llvm.mlir.global internal constant @c_console(" console\00")
  llvm.mlir.global internal constant @c_hostopen(" host-open\00")
  llvm.mlir.global internal constant @c_guestopen(" guest-open\00")
  llvm.mlir.global internal constant @c_port("port \00")
  llvm.mlir.global internal constant @c_wrote(": wrote \00")
  llvm.mlir.global internal constant @c_bytes(" bytes\0A\00")
  llvm.mlir.global internal constant @c_writefail("cons write\00")
  llvm.mlir.global internal constant @c_readfail("cons read\00")

  // vsock
  llvm.mlir.global internal constant @v_cid("cid \00")
  llvm.mlir.global internal constant @v_seq(" seqpacket \00")
  llvm.mlir.global internal constant @v_yes("yes\0A\00")
  llvm.mlir.global internal constant @v_no("no\0A\00")
  llvm.mlir.global internal constant @v_sent("sent: rst \00")
  llvm.mlir.global internal constant @v_cu(" credit-update \00")
  llvm.mlir.global internal constant @v_cr(" credit-request \00")
  llvm.mlir.global internal constant @v_viol("; credit violations \00")
  llvm.mlir.global internal constant @v_stream(" stream \00")
  llvm.mlir.global internal constant @v_seqpacket(" seqpacket \00")
  llvm.mlir.global internal constant @v_arrow(" -> \00")
  llvm.mlir.global internal constant @v_tx(" tx \00")
  llvm.mlir.global internal constant @v_buffered(" buffered \00")
  llvm.mlir.global internal constant @v_credit(" credit \00")
  llvm.mlir.global internal constant @v_truncated(" [truncated]\00")
  llvm.mlir.global internal constant @v_connfail("vsock connect\00")
  llvm.mlir.global internal constant @v_listenfail("vsock listen\00")
  llvm.mlir.global internal constant @v_sendfail("vsock send\00")
  llvm.mlir.global internal constant @v_recvfail("vsock recv\00")
  // Connection states (io/vsock.mlir) in 12-byte slots.
  llvm.mlir.global internal constant @v_states("free\00\00\00\00\00\00\00\00listen\00\00\00\00\00\00connecting\00\00established\00closing\00\00\00\00\00closed\00\00\00\00\00\00")

  llvm.func @free(!llvm.ptr)
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @pci_virtio_type(!llvm.ptr) -> i64
  llvm.func @virtio_type_name(i64) -> !llvm.ptr
  llvm.func @pci_msix_count(!llvm.ptr) -> i64
  llvm.func @pci_read16(i64, i64) -> i16
  llvm.func @pci_present(!llvm.ptr) -> i1
  llvm.func @pci_slot_status(!llvm.ptr) -> i64
  llvm.func @pci_slot_power_off(!llvm.ptr) -> i64
  llvm.func @ioapic_count() -> i64
  llvm.func @ioapic_entry(i64, !llvm.ptr) -> i64
  llvm.func @irq_unhandled() -> i64
  llvm.func @serial_rx_stat(i64) -> i64
  llvm.func @cons_ports() -> i64
  llvm.func @cons_port_flags(i64) -> i64
  llvm.func @cons_port_name(i64, !llvm.ptr, i64) -> i64
  llvm.func @cons_port_size(i64) -> i64
  llvm.func @cons_port_wait(!llvm.ptr, i64, i64) -> i64
  llvm.func @cons_port_open(i64) -> i64
  llvm.func @cons_port_write(i64, !llvm.ptr, i64) -> i64
  llvm.func @cons_port_read(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @cons_console() -> i64
  llvm.func @vsock_local_cid() -> i64
  llvm.func @vsock_seqpacket() -> i1
  llvm.func @vsock_counter(i64) -> i64
  llvm.func @vsock_conn_info(i64, !llvm.ptr) -> i64
  llvm.func @vsock_connect(i64, i64, i64, i64) -> i64
  llvm.func @vsock_listen(i64, i64) -> i64
  llvm.func @vsock_accept(i64, i64) -> i64
  llvm.func @vsock_send(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @vsock_recv(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @vsock_sendmsg(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vsock_recvmsg(i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vsock_shutdown(i64, i64) -> i64
  llvm.func @vsock_close(i64) -> i64

  //===-- output helpers ----------------------------------------------------===//

  llvm.func @sh_puthexpad(!llvm.ptr, i64, i64) -> i64
  func.func private @sh_arg_join(!llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  func.func private @chr(%ctx: !llvm.ptr, %c: i8) {
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @num(%ctx: !llvm.ptr, %v: i64) {
    %r = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  // label then value
  func.func private @field(%ctx: !llvm.ptr, %label: !llvm.ptr, %v: i64) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @num(%ctx, %v) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @is(%ctx: !llvm.ptr, %i: i64, %g: !llvm.ptr) -> i1 {
    %r = llvm.call @sh_arg_is(%ctx, %i, %g) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    return %r : i1
  }

  //===-- pci ---------------------------------------------------------------===//

  // bb:dd.f of a record.
  func.func private @pci_bdf_text(%ctx: !llvm.ptr, %d: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %c255 = arith.constant 255 : i64
    %colon = arith.constant 58 : i8
    %dot = arith.constant 46 : i8
    %b32 = layout.load %d, @pci::@bdf : !llvm.ptr -> i32
    %bdf = arith.extui %b32 : i32 to i64
    %bus0 = arith.shrui %bdf, %c16 : i64
    %bus = arith.andi %bus0, %c255 : i64
    %dv0 = arith.shrui %bdf, %c11 : i64
    %dv = arith.andi %dv0, %c31 : i64
    %fn0 = arith.shrui %bdf, %c8 : i64
    %fn = arith.andi %fn0, %c7 : i64
    %hexpad1 = llvm.call @sh_puthexpad(%ctx, %bus, %c2) : (!llvm.ptr, i64, i64) -> i64
    func.call @chr(%ctx, %colon) : (!llvm.ptr, i8) -> ()
    %hexpad2 = llvm.call @sh_puthexpad(%ctx, %dv, %c2) : (!llvm.ptr, i64, i64) -> i64
    func.call @chr(%ctx, %dot) : (!llvm.ptr, i8) -> ()
    func.call @num(%ctx, %fn) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @pci_show(%ctx: !llvm.ptr, %i: i64, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %sp = arith.constant 32 : i8
    %colon = arith.constant 58 : i8
    func.call @num(%ctx, %i) : (!llvm.ptr, i64) -> ()
    func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
    func.call @pci_bdf_text(%ctx, %d) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
    // Vendor and device id as configuration space shows them now.
    %b32 = layout.load %d, @pci::@bdf : !llvm.ptr -> i32
    %bdf = arith.extui %b32 : i32 to i64
    %v16 = llvm.call @pci_read16(%bdf, %c0) : (i64, i64) -> i16
    %d16 = llvm.call @pci_read16(%bdf, %c2) : (i64, i64) -> i16
    %ven = arith.extui %v16 : i16 to i64
    %dev = arith.extui %d16 : i16 to i64
    %hexpad3 = llvm.call @sh_puthexpad(%ctx, %ven, %c4) : (!llvm.ptr, i64, i64) -> i64
    func.call @chr(%ctx, %colon) : (!llvm.ptr, i8) -> ()
    %hexpad4 = llvm.call @sh_puthexpad(%ctx, %dev, %c4) : (!llvm.ptr, i64, i64) -> i64
    func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
    %t = llvm.call @pci_virtio_type(%d) : (!llvm.ptr) -> i64
    %np = llvm.call @virtio_type_name(%t) : (i64) -> !llvm.ptr
    %nonm = llvm.mlir.zero : !llvm.ptr
    %known = llvm.icmp "ne" %np, %nonm : !llvm.ptr
    scf.if %known {
      func.call @str(%ctx, %np) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %vp = llvm.mlir.addressof @p_virtio : !llvm.ptr
      func.call @field(%ctx, %vp, %t) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %mx = llvm.call @pci_msix_count(%d) : (!llvm.ptr) -> i64
    %lm = llvm.mlir.addressof @p_msix : !llvm.ptr
    func.call @field(%ctx, %lm, %mx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %here = llvm.call @pci_present(%d) : (!llvm.ptr) -> i1
    %lp = llvm.mlir.addressof @p_present : !llvm.ptr
    %lg = llvm.mlir.addressof @p_gone : !llvm.ptr
    %ls = arith.select %here, %lp, %lg : !llvm.ptr
    func.call @str(%ctx, %ls) : (!llvm.ptr, !llvm.ptr) -> ()
    // Slot Status: 0 Attention Button Pressed, 3 Presence Detect Changed,
    // 6 Presence Detect State.
    %st = llvm.call @pci_slot_status(%d) : (!llvm.ptr) -> i64
    %slot = arith.cmpi sge, %st, %c0 : i64
    scf.if %slot {
      %l0 = llvm.mlir.addressof @p_slot : !llvm.ptr
      func.call @str(%ctx, %l0) : (!llvm.ptr, !llvm.ptr) -> ()
      %btn = arith.andi %st, %c1 : i64
      %pressed = arith.cmpi ne, %btn, %c0 : i64
      scf.if %pressed {
        %l1 = llvm.mlir.addressof @p_button : !llvm.ptr
        func.call @str(%ctx, %l1) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %pds = arith.andi %st, %c64 : i64
      %occ = arith.cmpi ne, %pds, %c0 : i64
      %lo = llvm.mlir.addressof @p_occupied : !llvm.ptr
      %le = llvm.mlir.addressof @p_empty : !llvm.ptr
      %lx = arith.select %occ, %lo, %le : !llvm.ptr
      func.call @str(%ctx, %lx) : (!llvm.ptr, !llvm.ptr) -> ()
      %pdc = arith.andi %st, %c8 : i64
      %chg = arith.cmpi ne, %pdc, %c0 : i64
      scf.if %chg {
        %l3 = llvm.mlir.addressof @p_changed : !llvm.ptr
        func.call @str(%ctx, %l3) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  func.func @sh_cmd_pci(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @s_pci : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %n = llvm.call @pci_dev_count() : () -> i64
    %se = llvm.mlir.addressof @s_eject : !llvm.ptr
    %ise = func.call @is(%ctx, %c1, %se) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %three = arith.cmpi eq, %argc, %c3 : i64
    %eject = arith.andi %ise, %three : i1
    %list = arith.cmpi eq, %argc, %c1 : i64
    %none = arith.cmpi eq, %n, %c0 : i64
    %r = scf.if %list -> (i64) {
      %rl = scf.if %none -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %name, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
          func.call @pci_show(%ctx, %i, %d) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        }
        scf.yield %c0 : i64
      }
      scf.yield %rl : i64
    } else {
      %re = scf.if %eject -> (i64) {
        %ix, %e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
        %d = llvm.call @pci_dev_at(%ix) : (i64) -> !llvm.ptr
        %pe = arith.cmpi ne, %e, %c0 : i64
        %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
        %err = scf.if %pe -> (i64) {
          scf.yield %einval : i64
        } else {
          %x = scf.if %nod -> (i64) {
            scf.yield %enodev : i64
          } else {
            %y = llvm.call @pci_slot_power_off(%d) : (!llvm.ptr) -> i64
            scf.yield %y : i64
          }
          scf.yield %x : i64
        }
        %failed = arith.cmpi ne, %err, %c0 : i64
        %rr = scf.if %failed -> (i64) {
          %fn = llvm.mlir.addressof @p_ejectfail : !llvm.ptr
          %f = llvm.call @sh_fail(%ctx, %fn, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %sp = arith.constant 32 : i8
          func.call @str(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
          func.call @pci_bdf_text(%ctx, %d) : (!llvm.ptr, !llvm.ptr) -> ()
          %l = llvm.mlir.addressof @p_ejected : !llvm.ptr
          func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %rr : i64
      } else {
        %u = llvm.mlir.addressof @sh_usage_pci : !llvm.ptr
        %x = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %re : i64
    }
    return %r : i64
  }

  //===-- irq ---------------------------------------------------------------===//

  // One redirection entry (82093AA layout; remappable format bit 48 with
  // the IRTE handle in bits 49..63 and bit 11, VT-d §5.1.5.1).
  func.func private @rte_show(%ctx: !llvm.ptr, %gsi: i64, %e: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c49 = arith.constant 49 : i64
    %c56 = arith.constant 56 : i64
    %c255 = arith.constant 255 : i64
    %l0 = llvm.mlir.addressof @i_gsi : !llvm.ptr
    func.call @field(%ctx, %l0, %gsi) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %vec = arith.andi %e, %c255 : i64
    %l1 = llvm.mlir.addressof @i_vector : !llvm.ptr
    func.call @field(%ctx, %l1, %vec) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %f0 = arith.shrui %e, %c48 : i64
    %f = arith.andi %f0, %c1 : i64
    %remap = arith.cmpi ne, %f, %c0 : i64
    scf.if %remap {
      %h0 = arith.shrui %e, %c49 : i64
      %t0 = arith.shrui %e, %c11 : i64
      %t1 = arith.andi %t0, %c1 : i64
      %t = arith.shli %t1, %c15 : i64
      %h = arith.ori %h0, %t : i64
      %li = llvm.mlir.addressof @i_irte : !llvm.ptr
      func.call @field(%ctx, %li, %h) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      %apic = arith.shrui %e, %c56 : i64
      %la = llvm.mlir.addressof @i_apic : !llvm.ptr
      func.call @field(%ctx, %la, %apic) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %tr0 = arith.shrui %e, %c15 : i64
    %tr = arith.andi %tr0, %c1 : i64
    %level = arith.cmpi ne, %tr, %c0 : i64
    %le = llvm.mlir.addressof @i_edge : !llvm.ptr
    %ll = llvm.mlir.addressof @i_level : !llvm.ptr
    %lt = arith.select %level, %ll, %le : !llvm.ptr
    func.call @str(%ctx, %lt) : (!llvm.ptr, !llvm.ptr) -> ()
    %po0 = arith.shrui %e, %c13 : i64
    %po = arith.andi %po0, %c1 : i64
    %low = arith.cmpi ne, %po, %c0 : i64
    %lh = llvm.mlir.addressof @i_high : !llvm.ptr
    %lw = llvm.mlir.addressof @i_low : !llvm.ptr
    %lpol = arith.select %low, %lw, %lh : !llvm.ptr
    func.call @str(%ctx, %lpol) : (!llvm.ptr, !llvm.ptr) -> ()
    %m0 = arith.shrui %e, %c16 : i64
    %m = arith.andi %m0, %c1 : i64
    %masked = arith.cmpi ne, %m, %c0 : i64
    scf.if %masked {
      %lm = llvm.mlir.addressof @i_masked : !llvm.ptr
      func.call @str(%ctx, %lm) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  func.func @sh_cmd_irq(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %bare = arith.cmpi eq, %argc, %c1 : i64
    %r = scf.if %bare -> (i64) {
      // Every I/O APIC's pins from its first GSI up to the first one it
      // does not own (ioapic_entry -ENODEV); only programmed entries
      // (vector set) are shown.
      %n = llvm.call @ioapic_count() : () -> i64
      %gg = llvm.mlir.addressof @acpi_ioapic_gsi : !llvm.ptr
      %ent = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      scf.for %a = %c0 to %n step %c1 : i64 {
        %gp = llvm.getelementptr %gg[0, %a] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
        %first = llvm.load %gp : !llvm.ptr -> i64
        %end = scf.while (%p = %c0) : (i64) -> i64 {
          %in = arith.cmpi ult, %p, %c256 : i64
          %gsi = arith.addi %first, %p : i64
          %rc = scf.if %in -> (i64) {
            %x = llvm.call @ioapic_entry(%gsi, %ent) : (i64, !llvm.ptr) -> i64
            scf.yield %x : i64
          } else {
            %enodev = arith.constant -19 : i64
            scf.yield %enodev : i64
          }
          %ok = arith.cmpi eq, %rc, %c0 : i64
          scf.if %ok {
            %e = llvm.load %ent : !llvm.ptr -> i64
            %v = arith.andi %e, %c255 : i64
            %prog = arith.cmpi ne, %v, %c0 : i64
            scf.if %prog {
              func.call @rte_show(%ctx, %gsi, %e) : (!llvm.ptr, i64, i64) -> ()
            }
          }
          scf.condition(%ok) %p : i64
        } do {
        ^bb0(%p2: i64):
          %p3 = arith.addi %p2, %c1 : i64
          scf.yield %p3 : i64
        }
      }
      %un = llvm.call @irq_unhandled() : () -> i64
      %lu = llvm.mlir.addressof @i_unhandled : !llvm.ptr
      func.call @field(%ctx, %lu, %un) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      %rv = llvm.call @serial_rx_stat(%c3) : (i64) -> i64
      %ri = llvm.call @serial_rx_stat(%c0) : (i64) -> i64
      %rb = llvm.call @serial_rx_stat(%c1) : (i64) -> i64
      %ro = llvm.call @serial_rx_stat(%c2) : (i64) -> i64
      %l1 = llvm.mlir.addressof @i_uart : !llvm.ptr
      func.call @field(%ctx, %l1, %rv) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l2 = llvm.mlir.addressof @i_interrupts : !llvm.ptr
      func.call @field(%ctx, %l2, %ri) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l3 = llvm.mlir.addressof @i_bytes : !llvm.ptr
      func.call @field(%ctx, %l3, %rb) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l4 = llvm.mlir.addressof @i_overruns : !llvm.ptr
      func.call @field(%ctx, %l4, %ro) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_irq : !llvm.ptr
      %x = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- cons --------------------------------------------------------------===//

  // Port named by argument i: `console`, an id, or a name announced and
  // open on the host side within 1 s; id or errno.
  func.func private @cons_arg(%ctx: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %second = arith.constant 1000 : i64
    %sc = llvm.mlir.addressof @s_console : !llvm.ptr
    %isc = func.call @is(%ctx, %i, %sc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r = scf.if %isc -> (i64) {
      %x = llvm.call @cons_console() : () -> i64
      scf.yield %x : i64
    } else {
      %v, %e = func.call @sh_arg_u64(%ctx, %i) : (!llvm.ptr, i64) -> (i64, i64)
      %isnum = arith.cmpi eq, %e, %c0 : i64
      %x = scf.if %isnum -> (i64) {
        // The port's flags validate the id (-EINVAL past the ports).
        %f = llvm.call @cons_port_flags(%v) : (i64) -> i64
        %bad = arith.cmpi slt, %f, %c0 : i64
        %y = arith.select %bad, %f, %v : i64
        scf.yield %y : i64
      } else {
        %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %al = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
        %y = llvm.call @cons_port_wait(%a, %al, %second) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Opens the guest side unless it is open (GUEST_OPEN 8); 0 or errno.
  func.func private @cons_ensure_open(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %f = llvm.call @cons_port_flags(%id) : (i64) -> i64
    %g = arith.andi %f, %c8 : i64
    %open = arith.cmpi ne, %g, %c0 : i64
    %r = scf.if %open -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = llvm.call @cons_port_open(%id) : (i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @cons_list(%ctx: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c65535 = arith.constant 65535 : i64
    %sp = arith.constant 32 : i8
    %x = arith.constant 120 : i8
    %name = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    scf.for %id = %c0 to %n step %c1 : i64 {
      %f = llvm.call @cons_port_flags(%id) : (i64) -> i64
      // ADDED and not REMOVED.
      %added0 = arith.andi %f, %c1 : i64
      %rem0 = arith.andi %f, %c16 : i64
      %added = arith.cmpi ne, %added0, %c0 : i64
      %kept = arith.cmpi eq, %rem0, %c0 : i64
      %ok0 = arith.cmpi sge, %f, %c0 : i64
      %live0 = arith.andi %added, %kept : i1
      %live = arith.andi %live0, %ok0 : i1
      scf.if %live {
        func.call @num(%ctx, %id) : (!llvm.ptr, i64) -> ()
        func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        %nl0 = llvm.call @cons_port_name(%id, %name, %c64) : (i64, !llvm.ptr, i64) -> i64
        %named = arith.cmpi sgt, %nl0, %c0 : i64
        scf.if %named {
          %k = arith.minui %nl0, %c64 : i64
          %w = llvm.call @sh_write(%ctx, %name, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        } else {
          %d = llvm.mlir.addressof @s_dash : !llvm.ptr
          func.call @str(%ctx, %d) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %cb = arith.andi %f, %c2 : i64
        %con = arith.cmpi ne, %cb, %c0 : i64
        scf.if %con {
          %l = llvm.mlir.addressof @c_console : !llvm.ptr
          func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %hb = arith.andi %f, %c4 : i64
        %host = arith.cmpi ne, %hb, %c0 : i64
        scf.if %host {
          %l = llvm.mlir.addressof @c_hostopen : !llvm.ptr
          func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %gb = arith.andi %f, %c8 : i64
        %guest = arith.cmpi ne, %gb, %c0 : i64
        scf.if %guest {
          %l = llvm.mlir.addressof @c_guestopen : !llvm.ptr
          func.call @str(%ctx, %l) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        // rows << 16 | cols, 0 when the device sent no size.
        %size = llvm.call @cons_port_size(%id) : (i64) -> i64
        %known = arith.cmpi sgt, %size, %c0 : i64
        scf.if %known {
          %cols = arith.andi %size, %c65535 : i64
          %rows = arith.shrui %size, %c16 : i64
          func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
          func.call @num(%ctx, %cols) : (!llvm.ptr, i64) -> ()
          func.call @chr(%ctx, %x) : (!llvm.ptr, i8) -> ()
          func.call @num(%ctx, %rows) : (!llvm.ptr, i64) -> ()
        }
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // cons write <port> <text...>
  func.func private @cons_write_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %true = arith.constant true
    %fail = llvm.mlir.addressof @c_writefail : !llvm.ptr
    %id = func.call @cons_arg(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %id, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %fail, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %o = func.call @cons_ensure_open(%id) : (i64) -> i64
      %ob = arith.cmpi slt, %o, %c0 : i64
      %r2 = scf.if %ob -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %fail, %o) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %buf, %len = func.call @sh_arg_join(%ctx, %c3, %true) : (!llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
        %jbad = arith.cmpi slt, %len, %c0 : i64
        %w = scf.if %jbad -> (i64) {
          scf.yield %len : i64
        } else {
          %x = llvm.call @cons_port_write(%id, %buf, %len) : (i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %wb = arith.cmpi slt, %w, %c0 : i64
        %r3 = scf.if %wb -> (i64) {
          %f = llvm.call @sh_fail(%ctx, %fail, %w) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %lp = llvm.mlir.addressof @c_port : !llvm.ptr
          func.call @field(%ctx, %lp, %id) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %lw = llvm.mlir.addressof @c_wrote : !llvm.ptr
          func.call @field(%ctx, %lw, %w) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %lb = llvm.mlir.addressof @c_bytes : !llvm.ptr
          func.call @str(%ctx, %lb) : (!llvm.ptr, !llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // cons read <port> [ms]
  func.func private @cons_read_cmd(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cap = arith.constant 4096 : i64
    %dflt = arith.constant 5000 : i64
    %einval = arith.constant -22 : i64
    %lf = arith.constant 10 : i8
    %fail = llvm.mlir.addressof @c_readfail : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %given = arith.cmpi eq, %argc, %c4 : i64
    %ms, %me = scf.if %given -> (i64, i64) {
      %v, %e = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %v, %e : i64, i64
    } else {
      scf.yield %dflt, %c0 : i64, i64
    }
    %id0 = func.call @cons_arg(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %pe = arith.cmpi ne, %me, %c0 : i64
    %id = arith.select %pe, %einval, %id0 : i64
    %bad = arith.cmpi slt, %id, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %fail, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %o = func.call @cons_ensure_open(%id) : (i64) -> i64
      %ob = arith.cmpi slt, %o, %c0 : i64
      %r2 = scf.if %ob -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %fail, %o) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
        // Reads until a newline arrived, the buffer is full or a read
        // fails (-ETIMEDOUT: nothing within ms).  (bytes, last result)
        %res:2 = scf.while (%got = %c0, %last = %c1) : (i64, i64) -> (i64, i64) {
          %more = arith.cmpi ult, %got, %cap : i64
          %okl = arith.cmpi sgt, %last, %c0 : i64
          %prev = arith.subi %got, %c1 : i64
          %some = arith.cmpi ugt, %got, %c0 : i64
          %pi = arith.select %some, %prev, %c0 : i64
          %pp = llvm.getelementptr %buf[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pb = llvm.load %pp : !llvm.ptr -> i8
          %isnl0 = arith.cmpi eq, %pb, %lf : i8
          %isnl = arith.andi %some, %isnl0 : i1
          %true = arith.constant true
          %notnl = arith.xori %isnl, %true : i1
          %g0 = arith.andi %more, %okl : i1
          %go = arith.andi %g0, %notnl : i1
          scf.condition(%go) %got, %last : i64, i64
        } do {
        ^bb0(%g: i64, %l: i64):
          %dst = llvm.getelementptr %buf[%g] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %room = arith.subi %cap, %g : i64
          %k = llvm.call @cons_port_read(%id, %dst, %room, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
          %pos = arith.cmpi sgt, %k, %c0 : i64
          %g2 = arith.addi %g, %k : i64
          %gn = arith.select %pos, %g2, %g : i64
          scf.yield %gn, %k : i64, i64
        }
        %nothing = arith.cmpi eq, %res#0, %c0 : i64
        %err = arith.cmpi slt, %res#1, %c0 : i64
        %failed = arith.andi %nothing, %err : i1
        %r3 = scf.if %failed -> (i64) {
          %f = llvm.call @sh_fail(%ctx, %fail, %res#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %w = llvm.call @sh_write(%ctx, %buf, %res#0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %lastp = arith.subi %res#0, %c1 : i64
          %li = arith.maxsi %lastp, %c0 : i64
          %lp = llvm.getelementptr %buf[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %lb = llvm.load %lp : !llvm.ptr -> i8
          %ends = arith.cmpi eq, %lb, %lf : i8
          scf.if %ends {
          } else {
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          scf.yield %c0 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_cons(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %name = llvm.mlir.addressof @s_cons : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %n = llvm.call @cons_ports() : () -> i64
    %nodev = arith.cmpi slt, %n, %c0 : i64
    %sw = llvm.mlir.addressof @s_write : !llvm.ptr
    %sr = llvm.mlir.addressof @s_read : !llvm.ptr
    %isw = func.call @is(%ctx, %c1, %sw) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isr = func.call @is(%ctx, %c1, %sr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %wok = arith.cmpi uge, %argc, %c3 : i64
    %rok0 = arith.cmpi eq, %argc, %c3 : i64
    %rok1 = arith.cmpi eq, %argc, %c4 : i64
    %rok = arith.ori %rok0, %rok1 : i1
    %dow = arith.andi %isw, %wok : i1
    %dor = arith.andi %isr, %rok : i1
    %list = arith.cmpi eq, %argc, %c1 : i64
    %r = scf.if %nodev -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %r1 = scf.if %list -> (i64) {
        func.call @cons_list(%ctx, %n) : (!llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        %r2 = scf.if %dow -> (i64) {
          %x = func.call @cons_write_cmd(%ctx) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          %r3 = scf.if %dor -> (i64) {
            %x = func.call @cons_read_cmd(%ctx) : (!llvm.ptr) -> i64
            scf.yield %x : i64
          } else {
            %u = llvm.mlir.addressof @sh_usage_cons : !llvm.ptr
            %x = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
            scf.yield %x : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  //===-- vsock -------------------------------------------------------------===//

  func.func private @vsock_info(%ctx: !llvm.ptr, %cid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %sp = arith.constant 32 : i8
    %colon = arith.constant 58 : i8
    %l0 = llvm.mlir.addressof @v_cid : !llvm.ptr
    func.call @field(%ctx, %l0, %cid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ls = llvm.mlir.addressof @v_seq : !llvm.ptr
    func.call @str(%ctx, %ls) : (!llvm.ptr, !llvm.ptr) -> ()
    %seq = llvm.call @vsock_seqpacket() : () -> i1
    %ly = llvm.mlir.addressof @v_yes : !llvm.ptr
    %ln = llvm.mlir.addressof @v_no : !llvm.ptr
    %lyn = arith.select %seq, %ly, %ln : !llvm.ptr
    func.call @str(%ctx, %lyn) : (!llvm.ptr, !llvm.ptr) -> ()
    %k0 = llvm.call @vsock_counter(%c0) : (i64) -> i64
    %k1 = llvm.call @vsock_counter(%c1) : (i64) -> i64
    %k2 = llvm.call @vsock_counter(%c2) : (i64) -> i64
    %k3 = llvm.call @vsock_counter(%c3) : (i64) -> i64
    %la = llvm.mlir.addressof @v_sent : !llvm.ptr
    func.call @field(%ctx, %la, %k0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lb = llvm.mlir.addressof @v_cu : !llvm.ptr
    func.call @field(%ctx, %lb, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lc = llvm.mlir.addressof @v_cr : !llvm.ptr
    func.call @field(%ctx, %lc, %k2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ld = llvm.mlir.addressof @v_viol : !llvm.ptr
    func.call @field(%ctx, %ld, %k3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // Connections: vsock_conn_info {peer buf_alloc, peer fwd_cnt, tx_cnt,
    // buf_alloc, fwd_cnt, buffered, state, type, local port, peer cid,
    // peer port}.
    %info = llvm.alloca %c11 x i64 : (i64) -> !llvm.ptr
    %states = llvm.mlir.addressof @v_states : !llvm.ptr
    scf.for %h = %c0 to %c32 step %c1 : i64 {
      %rc = llvm.call @vsock_conn_info(%h, %info) : (i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %rc, %c0 : i64
      %stp = llvm.getelementptr %info[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %st0 = llvm.load %stp : !llvm.ptr -> i64
      %st = arith.select %ok, %st0, %c0 : i64
      %used = arith.cmpi ne, %st, %c0 : i64
      scf.if %used {
        func.call @num(%ctx, %h) : (!llvm.ptr, i64) -> ()
        func.call @chr(%ctx, %sp) : (!llvm.ptr, i8) -> ()
        %so = arith.muli %st, %c12 : i64
        %sname = llvm.getelementptr %states[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @str(%ctx, %sname) : (!llvm.ptr, !llvm.ptr) -> ()
        %tp = llvm.getelementptr %info[7] : (!llvm.ptr) -> !llvm.ptr, i64
        %ty = llvm.load %tp : !llvm.ptr -> i64
        %isseq = arith.cmpi eq, %ty, %c2 : i64
        %lst = llvm.mlir.addressof @v_stream : !llvm.ptr
        %lsq = llvm.mlir.addressof @v_seqpacket : !llvm.ptr
        %lty = arith.select %isseq, %lsq, %lst : !llvm.ptr
        func.call @str(%ctx, %lty) : (!llvm.ptr, !llvm.ptr) -> ()
        %pp = llvm.getelementptr %info[8] : (!llvm.ptr) -> !llvm.ptr, i64
        %lport = llvm.load %pp : !llvm.ptr -> i64
        func.call @num(%ctx, %lport) : (!llvm.ptr, i64) -> ()
        %listen = arith.cmpi eq, %st, %c1 : i64
        scf.if %listen {
        } else {
          %cp = llvm.getelementptr %info[9] : (!llvm.ptr) -> !llvm.ptr, i64
          %pcid = llvm.load %cp : !llvm.ptr -> i64
          %qp = llvm.getelementptr %info[10] : (!llvm.ptr) -> !llvm.ptr, i64
          %pport = llvm.load %qp : !llvm.ptr -> i64
          %la2 = llvm.mlir.addressof @v_arrow : !llvm.ptr
          func.call @field(%ctx, %la2, %pcid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          func.call @chr(%ctx, %colon) : (!llvm.ptr, i8) -> ()
          func.call @num(%ctx, %pport) : (!llvm.ptr, i64) -> ()
          %bap = llvm.getelementptr %info[0] : (!llvm.ptr) -> !llvm.ptr, i64
          %pba = llvm.load %bap : !llvm.ptr -> i64
          %pfp = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %pfw = llvm.load %pfp : !llvm.ptr -> i64
          %txp = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %tx = llvm.load %txp : !llvm.ptr -> i64
          %bup = llvm.getelementptr %info[5] : (!llvm.ptr) -> !llvm.ptr, i64
          %buf = llvm.load %bup : !llvm.ptr -> i64
          %ltx = llvm.mlir.addressof @v_tx : !llvm.ptr
          func.call @field(%ctx, %ltx, %tx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %lbu = llvm.mlir.addressof @v_buffered : !llvm.ptr
          func.call @field(%ctx, %lbu, %buf) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          // Credit the peer grants now (§5.10.6.3), 32-bit counters.
          %m32 = arith.constant 4294967295 : i64
          %fl0 = arith.subi %tx, %pfw : i64
          %flight = arith.andi %fl0, %m32 : i64
          %cr0 = arith.subi %pba, %flight : i64
          %crok = arith.cmpi sgt, %cr0, %c0 : i64
          %cr = arith.select %crok, %cr0, %c0 : i64
          %lcr = llvm.mlir.addressof @v_credit : !llvm.ptr
          func.call @field(%ctx, %lcr, %cr) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // After the connection is up: sends the text from argument `from` (if
  // any), shuts the sending side down and prints what arrives until the
  // peer's end.  0 or the failing errno (printed).
  func.func private @vsock_session(%ctx: !llvm.ptr, %h: i64, %seq: i1, %from: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cap = arith.constant 4096 : i64
    %ms = arith.constant 10000 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %text = arith.cmpi slt, %from, %argc : i64
    %true = arith.constant true
    %stream = arith.xori %seq, %true : i1
    %se = scf.if %text -> (i64) {
      %buf, %len = func.call @sh_arg_join(%ctx, %from, %stream) : (!llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
      %jbad = arith.cmpi slt, %len, %c0 : i64
      %sq = arith.constant false
      %how = arith.select %jbad, %sq, %seq : i1
      %s = scf.if %jbad -> (i64) {
        scf.yield %len : i64
      } else {
        %s1 = scf.if %how -> (i64) {
          %x = llvm.call @vsock_sendmsg(%h, %buf, %len, %c1, %ms) : (i64, !llvm.ptr, i64, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = llvm.call @vsock_send(%h, %buf, %len, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %s1 : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %short = arith.cmpi ne, %s, %len : i64
      %neg = arith.cmpi slt, %s, %c0 : i64
      %etimedout = arith.constant -110 : i64
      %e0 = arith.select %short, %etimedout, %c0 : i64
      %e = arith.select %neg, %s, %e0 : i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %sendbad = arith.cmpi ne, %se, %c0 : i64
    %r = scf.if %sendbad -> (i64) {
      %fn = llvm.mlir.addressof @v_sendfail : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %fn, %se) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %sh = llvm.call @vsock_shutdown(%h, %c2) : (i64, i64) -> i64
      %rb = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
      %flags = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      // Receive until the end (0, no message) or an error.
      %end = scf.while (%st = %c1) : (i64) -> i64 {
        %go = arith.cmpi sgt, %st, %c0 : i64
        scf.condition(%go) %st : i64
      } do {
      ^bb0(%st2: i64):
        %nx = scf.if %seq -> (i64) {
          llvm.store %c0, %flags : i64, !llvm.ptr
          %n = llvm.call @vsock_recvmsg(%h, %rb, %cap, %ms, %flags) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
          %fv = llvm.load %flags : !llvm.ptr -> i64
          %isend0 = arith.cmpi eq, %n, %c0 : i64
          %isend1 = arith.cmpi eq, %fv, %c0 : i64
          %isend = arith.andi %isend0, %isend1 : i1
          %neg = arith.cmpi slt, %n, %c0 : i64
          %stop = arith.ori %isend, %neg : i1
          scf.if %stop {
          } else {
            %k = arith.minui %n, %cap : i64
            %w = llvm.call @sh_write(%ctx, %rb, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %trunc = arith.cmpi ugt, %n, %cap : i64
            scf.if %trunc {
              %lt = llvm.mlir.addressof @v_truncated : !llvm.ptr
              func.call @str(%ctx, %lt) : (!llvm.ptr, !llvm.ptr) -> ()
            }
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          // Messages continue with 1, the end with 0, errors stay.
          %more = arith.select %isend, %c0, %c1 : i64
          %y = arith.select %neg, %n, %more : i64
          scf.yield %y : i64
        } else {
          %n = llvm.call @vsock_recv(%h, %rb, %cap, %ms) : (i64, !llvm.ptr, i64, i64) -> i64
          %pos = arith.cmpi sgt, %n, %c0 : i64
          scf.if %pos {
            %w = llvm.call @sh_write(%ctx, %rb, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          }
          scf.yield %n : i64
        }
        scf.yield %nx : i64
      }
      %rbad = arith.cmpi slt, %end, %c0 : i64
      %rr = scf.if %rbad -> (i64) {
        %fn = llvm.mlir.addressof @v_recvfail : !llvm.ptr
        %f = llvm.call @sh_fail(%ctx, %fn, %end) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    }
    %cl = llvm.call @vsock_close(%h) : (i64) -> i64
    return %r : i64
  }

  // vsock connect [-s] <cid> <port> [text] | listen [-s] <port> [text]
  func.func private @vsock_conn_cmd(%ctx: !llvm.ptr, %listen: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %connms = arith.constant 5000 : i64
    %acceptms = arith.constant 30000 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sf = llvm.mlir.addressof @s_seqflag : !llvm.ptr
    %seq = func.call @is(%ctx, %c2, %sf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %first = arith.select %seq, %c3, %c2 : i64
    %type = arith.select %seq, %c2, %c1 : i64
    // listen: <port>; connect: <cid> <port>.
    %nargs = arith.select %listen, %c1, %c2 : i64
    %from = arith.addi %first, %nargs : i64
    %enough = arith.cmpi ule, %from, %argc : i64
    %r = scf.if %enough -> (i64) {
      %a0, %e0 = func.call @sh_arg_u64(%ctx, %first) : (!llvm.ptr, i64) -> (i64, i64)
      %r1 = scf.if %listen -> (i64) {
        %fn = llvm.mlir.addressof @v_listenfail : !llvm.ptr
        %pe = arith.cmpi ne, %e0, %c0 : i64
        %l = scf.if %pe -> (i64) {
          scf.yield %einval : i64
        } else {
          %x = llvm.call @vsock_listen(%a0, %type) : (i64, i64) -> i64
          scf.yield %x : i64
        }
        %lbad = arith.cmpi slt, %l, %c0 : i64
        %r2 = scf.if %lbad -> (i64) {
          %f = llvm.call @sh_fail(%ctx, %fn, %l) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %h = llvm.call @vsock_accept(%l, %acceptms) : (i64, i64) -> i64
          %cl = llvm.call @vsock_close(%l) : (i64) -> i64
          %hbad = arith.cmpi slt, %h, %c0 : i64
          %r3 = scf.if %hbad -> (i64) {
            %f = llvm.call @sh_fail(%ctx, %fn, %h) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            scf.yield %f : i64
          } else {
            %x = func.call @vsock_session(%ctx, %h, %seq, %from) : (!llvm.ptr, i64, i1, i64) -> i64
            scf.yield %x : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      } else {
        %fn = llvm.mlir.addressof @v_connfail : !llvm.ptr
        %pi = arith.addi %first, %c1 : i64
        %a1, %e1 = func.call @sh_arg_u64(%ctx, %pi) : (!llvm.ptr, i64) -> (i64, i64)
        %pe0 = arith.cmpi ne, %e0, %c0 : i64
        %pe1 = arith.cmpi ne, %e1, %c0 : i64
        %pe = arith.ori %pe0, %pe1 : i1
        %h = scf.if %pe -> (i64) {
          scf.yield %einval : i64
        } else {
          %x = llvm.call @vsock_connect(%a0, %a1, %type, %connms) : (i64, i64, i64, i64) -> i64
          scf.yield %x : i64
        }
        %hbad = arith.cmpi slt, %h, %c0 : i64
        %r2 = scf.if %hbad -> (i64) {
          %f = llvm.call @sh_fail(%ctx, %fn, %h) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %x = func.call @vsock_session(%ctx, %h, %seq, %from) : (!llvm.ptr, i64, i1, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_vsock : !llvm.ptr
      %x = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_vsock(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %name = llvm.mlir.addressof @s_vsock : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %cid = llvm.call @vsock_local_cid() : () -> i64
    %nodev = arith.cmpi slt, %cid, %c0 : i64
    %sc = llvm.mlir.addressof @s_connect : !llvm.ptr
    %sl = llvm.mlir.addressof @s_listen : !llvm.ptr
    %isc = func.call @is(%ctx, %c1, %sc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isl = func.call @is(%ctx, %c1, %sl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %info = arith.cmpi eq, %argc, %c1 : i64
    %r = scf.if %nodev -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %name, %cid) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %r1 = scf.if %info -> (i64) {
        func.call @vsock_info(%ctx, %cid) : (!llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        %conn = arith.ori %isc, %isl : i1
        %r2 = scf.if %conn -> (i64) {
          %x = func.call @vsock_conn_cmd(%ctx, %isl) : (!llvm.ptr, i1) -> i64
          scf.yield %x : i64
        } else {
          %u = llvm.mlir.addressof @sh_usage_vsock : !llvm.ptr
          %x = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %x : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }
}
