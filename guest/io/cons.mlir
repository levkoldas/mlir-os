// virtio-console driver (virtio 1.2 §5.3) with VIRTIO_CONSOLE_F_MULTIPORT
// (§5.3.6.2), VIRTIO_CONSOLE_F_SIZE (§5.3.4) and
// VIRTIO_CONSOLE_F_EMERG_WRITE (bit 2, §5.3.4/§5.3.6: the le32 emerg_wr
// configuration field at offset 8 takes one character per write, which
// the device sends to its console port).
//
// Queues (§5.3.2): port 0 receiveq 0 / transmitq 1, control receiveq 2 /
// transmitq 3, port n >= 1 receiveq 2n+2 / transmitq 2n+3.  Without
// MULTIPORT only port 0 exists and is open.  At most MAXP = 8 ports are
// driven (max_nr_ports from the configuration is capped); their queues are
// created at probe, before DRIVER_OK.
//
// Control protocol (§5.3.6.2): messages {le32 id, le16 event, le16 value}
// plus payload.  After DRIVER_OK the driver posts control receive buffers
// and sends DEVICE_READY(1), then consumes the resulting announcements
// until the control receiveq is quiet (probe runs with interrupts off;
// later messages arrive through the queue's interrupt or a waiter's poll).
// The device announces each port with
// DEVICE_ADD; the driver posts the port's receive buffers and answers
// PORT_READY(1) (PORT_READY(0) for ids beyond MAXP).  CONSOLE_PORT marks a
// console port, which the driver opens at once (PORT_OPEN(1)); PORT_NAME
// carries the port name; PORT_OPEN carries the host side's state; RESIZE
// carries {le16 cols, le16 rows}; DEVICE_REMOVE closes a port.  Control
// messages are handled in the control receive callback (interrupt or
// poller context); replies are sent asynchronously and freed on completion.
//
// Receive: RX_N = 4 buffers of RX_BUF = 512 bytes per port stay posted
// (token = buffer).  The port's receive callback records {buffer, len} in
// the port's completion record queue; a buffer returned with a negative
// errno (device reset) is reposted.  The single reader per port consumes
// records in order, keeps a partly read buffer for the next read and
// reposts a buffer once it is drained.
//
// Port flags: ADDED 1, CONSOLE 2, HOST_OPEN 4, GUEST_OPEN 8, REMOVED 16,
// NAMED 32.  Port object and control messages: guest/layout/cons.mlir.
//
//   cons_probe(pci) -> 0|err        bind the first console (device_init);
//                                   -EBUSY for a second one
//   cons_remove(pci) -> 0|-ENODEV   unbind the bound console pci
//       (device_remove): the device is closed (posted receive and control
//       buffers come back with -EIO and are freed, writes in flight fail),
//       the port table, control queues and emergency output unpublished
//       (later calls get -ENODEV; a reader or waiter inside notices and
//       returns -ENODEV), the API callers inside waited for (io/drvusers.mlir:
//       a user count taken before the table is loaded), then every port's unread
//       buffers, record queue and the table freed
//   cons_ports() -> n|-ENODEV       ports driven
//   cons_port_flags(id) -> flags|-ENODEV|-EINVAL
//   cons_port_name(id, dst, max) -> name length|err   copies the name
//   cons_port_size(id) -> rows << 16 | cols (0 when unknown)|err
//   cons_port_wait(name, len, ms) -> id|-ENODEV|-ETIMEDOUT   waits until a
//       port with that name is announced and open on the host side
//   cons_port_open(id) -> 0|err     guest side open (PORT_OPEN(1))
//   cons_port_write(id, buf, len) -> len|err   synchronous send (vq_call,
//       1 s); -ENOTCONN while the host side is closed
//   cons_port_read(id, dst, max, ms) -> n|err  next received bytes (at most
//       max); -ETIMEDOUT after ms, -EINVAL for max < 0
//   cons_console() -> id|-ENODEV|-ENOTCONN     the console port
//   cons_emerg_write(buf, n) -> n|-ENODEV|-EOPNOTSUPP   buf[0, n) through
//       emerg_wr, one 32-bit configuration write per byte (NUL bytes are
//       skipped: the device ignores a zero write).  Takes no lock,
//       allocates nothing and needs no queue, so the panic path
//       (io/serial.mlir serial_panic_write) uses it from any context.
//       -EOPNOTSUPP when the device did not offer EMERG_WRITE.  O(n).
// The shell's `cons` command (apps/cmd_io.mlir) lists the ports and writes
// to and reads from one (by id, name or `console`).
module {
  llvm.mlir.global internal @cons_dev() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @cons_ports_tab() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @cons_ctrl_rx() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @cons_ctrl_tx() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // The bound device once EMERG_WRITE is negotiated (null otherwise).
  llvm.mlir.global internal @cons_emerg_dev() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @cons_nports(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal @cons_mp(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  // Port API callers inside (io/drvusers.mlir: counted before the port
  // table is loaded; cons_remove drains them before it frees the table).
  llvm.mlir.global internal @cons_users(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @cons_gone("virtio-console: removed\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cons_fail("virtio-console: setup failed \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cons_rxfail("virtio-console: rx buffer post failed\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cons_msg("virtio-console: ports \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cons_msg_feat(" features \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cons_msg_mp(" multiport \00") {addr_space = 0 : i32}
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read16(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_write32(!llvm.ptr, i64, i64)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vq_post_in(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @vq_post_out(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @vq_reap(!llvm.ptr) -> i64
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @compq_new(i64) -> !llvm.ptr
  llvm.func @compq_push(!llvm.ptr, i64, i64, i64)
  llvm.func @compq_pop(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64

  //===-- helpers -------------------------------------------------------===//

  func.func private @flags_or(%port: !llvm.ptr, %bits: i64) -> i64 {
    %p = layout.addr %port, @cons_port::@flags : !llvm.ptr
    %old = llvm.atomicrmw _or %p, %bits acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return %old : i64
  }
  func.func private @flags_clear(%port: !llvm.ptr, %bits: i64) {
    %m1 = arith.constant -1 : i64
    %p = layout.addr %port, @cons_port::@flags : !llvm.ptr
    %keep = arith.xori %bits, %m1 : i64
    %old = llvm.atomicrmw _and %p, %keep acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // Port object of id (null when there is no device or id is out of range).
  func.func private @port(%id: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %psz = layout.size @cons_port
    %null = llvm.mlir.zero : !llvm.ptr
    %gt = llvm.mlir.addressof @cons_ports_tab : !llvm.ptr
    %tab = llvm.load %gt atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %gn = llvm.mlir.addressof @cons_nports : !llvm.ptr
    %n = llvm.load %gn {alignment = 8 : i64} : !llvm.ptr -> i64
    %notab = llvm.icmp "eq" %tab, %null : !llvm.ptr
    %neg = arith.cmpi slt, %id, %c0 : i64
    %big = arith.cmpi sge, %id, %n : i64
    %b1 = arith.ori %notab, %neg : i1
    %bad = arith.ori %b1, %big : i1
    %r = scf.if %bad -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %o = arith.muli %id, %psz : i64
      %p = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %p : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // -ENODEV without a device, -EINVAL for a bad id, else 0.
  func.func private @port_err(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gt = llvm.mlir.addressof @cons_ports_tab : !llvm.ptr
    %tab = llvm.load %gt atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %notab = llvm.icmp "eq" %tab, %null : !llvm.ptr
    %p = func.call @port(%id) : (i64) -> !llvm.ptr
    %nop = llvm.icmp "eq" %p, %null : !llvm.ptr
    %e = arith.select %nop, %einval, %c0 : i64
    %r = arith.select %notab, %enodev, %e : i64
    return %r : i64
  }

  // Posts buf (device-writable, size bytes) on q with token buf and kicks
  // (vq_post_in); a buffer that cannot be posted is freed.
  func.func private @post_in(%q: !llvm.ptr, %buf: !llvm.ptr, %size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @vq_post_in(%q, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi ne, %r, %c0 : i64
    scf.if %failed {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %m = llvm.mlir.addressof @cons_rxfail : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Allocates and posts `n` buffers of `size` bytes on q; first error.
  func.func private @post_n(%q: !llvm.ptr, %n: i64, %size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %buf = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
      %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %e = scf.if %nobuf -> (i64) {
        scf.yield %enomem : i64
      } else {
        %s = func.call @post_in(%q, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %s : i64
      }
      %first = arith.cmpi eq, %acc, %c0 : i64
      %x = arith.select %first, %e, %acc : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- control queue -------------------------------------------------===//

  // Sends {id, event, value} on the control transmitq (asynchronous; the
  // completion frees the message).
  func.func private @ctrl_send(%id: i64, %event: i64, %value: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %msz = layout.size @cons_ctrl
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @cons_ctrl_tx : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %m = llvm.call @alloc(%msz) : (i64) -> !llvm.ptr
      %nom = llvm.icmp "eq" %m, %null : !llvm.ptr
      %rr = scf.if %nom -> (i64) {
        scf.yield %enomem : i64
      } else {
        %id32 = arith.trunci %id : i64 to i32
        layout.store %id32, %m, @cons_ctrl::@id : i32, !llvm.ptr
        %e16 = arith.trunci %event : i64 to i16
        layout.store %e16, %m, @cons_ctrl::@event : i16, !llvm.ptr
        %v16 = arith.trunci %value : i64 to i16
        layout.store %v16, %m, @cons_ctrl::@value : i16, !llvm.ptr
        %s = func.call @vq_post_out(%q, %m, %msz) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %failed = arith.cmpi ne, %s, %c0 : i64
        scf.if %failed {
          llvm.call @free(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %s : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func private @ctrl_tx_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %m = llvm.inttoptr %tok : i64 to !llvm.ptr
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return
  }

  // Handles one control message of len bytes at msg.
  func.func private @ctrl_handle(%msg: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %id32 = layout.load %msg, @cons_ctrl::@id : !llvm.ptr -> i32
    %id = arith.extui %id32 : i32 to i64
    %e16 = layout.load %msg, @cons_ctrl::@event : !llvm.ptr -> i16
    %ev = arith.extui %e16 : i16 to i64
    %v16 = layout.load %msg, @cons_ctrl::@value : !llvm.ptr -> i16
    %val = arith.extui %v16 : i16 to i64
    %port = func.call @port(%id) : (i64) -> !llvm.ptr
    %known = llvm.icmp "ne" %port, %null : !llvm.ptr
    %evi = arith.index_cast %ev : i64 to index
    scf.index_switch %evi
    case 1 {
      // DEVICE_ADD -> PORT_READY(1), or PORT_READY(0) for a port beyond MAXP.
      %ready = arith.constant 3 : i64
      scf.if %known {
        %old = func.call @flags_or(%port, %c1) : (!llvm.ptr, i64) -> i64
        %was = arith.andi %old, %c1 : i64
        %fresh = arith.cmpi eq, %was, %c0 : i64
        scf.if %fresh {
          %q = layout.load %port, @cons_port::@rxq atomic acquire : !llvm.ptr -> !llvm.ptr
          %n4 = arith.constant 4 : i64
          %size = arith.constant 512 : i64
          %p = func.call @post_n(%q, %n4, %size) : (!llvm.ptr, i64, i64) -> i64
        }
        %s = func.call @ctrl_send(%id, %ready, %c1) : (i64, i64, i64) -> i64
      } else {
        %s = func.call @ctrl_send(%id, %ready, %c0) : (i64, i64, i64) -> i64
      }
      scf.yield
    }
    case 2 {
      // DEVICE_REMOVE
      scf.if %known {
        %open = arith.constant 12 : i64
        func.call @flags_clear(%port, %open) : (!llvm.ptr, i64) -> ()
        %rm = arith.constant 16 : i64
        %old = func.call @flags_or(%port, %rm) : (!llvm.ptr, i64) -> i64
      }
      scf.yield
    }
    case 4 {
      // CONSOLE_PORT: open it from the guest side.
      scf.if %known {
        %bits = arith.constant 10 : i64
        %old = func.call @flags_or(%port, %bits) : (!llvm.ptr, i64) -> i64
        %open = arith.constant 6 : i64
        %s = func.call @ctrl_send(%id, %open, %c1) : (i64, i64, i64) -> i64
      }
      scf.yield
    }
    case 5 {
      // RESIZE {le16 cols, le16 rows} (§5.3.6.2.1)
      %rsz = layout.size @cons_ctrl_resize
      %whole = arith.cmpi uge, %len, %rsz : i64
      %go = arith.andi %known, %whole : i1
      scf.if %go {
        %c16v = layout.load %msg, @cons_ctrl_resize::@cols : !llvm.ptr -> i16
        %r16 = layout.load %msg, @cons_ctrl_resize::@rows : !llvm.ptr -> i16
        %cols = arith.extui %c16v : i16 to i64
        %rows = arith.extui %r16 : i16 to i64
        layout.store %rows, %port, @cons_port::@rows atomic release : i64, !llvm.ptr
        layout.store %cols, %port, @cons_port::@cols atomic release : i64, !llvm.ptr
      }
      scf.yield
    }
    case 6 {
      // PORT_OPEN: host side state.
      scf.if %known {
        %hopen = arith.constant 4 : i64
        %on = arith.cmpi ne, %val, %c0 : i64
        scf.if %on {
          %old = func.call @flags_or(%port, %hopen) : (!llvm.ptr, i64) -> i64
        } else {
          func.call @flags_clear(%port, %hopen) : (!llvm.ptr, i64) -> ()
        }
      }
      scf.yield
    }
    case 7 {
      // PORT_NAME: the name follows the header.
      %hdr = layout.size @cons_ctrl
      %some = arith.cmpi ugt, %len, %hdr : i64
      %go = arith.andi %known, %some : i1
      scf.if %go {
        %n0 = arith.subi %len, %hdr : i64
        %n1 = arith.minui %n0, %c63 : i64
        %src = llvm.getelementptr %msg[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        // Up to the first NUL (QEMU sends the terminator).
        %n = scf.for %k = %c0 to %n1 step %c1 iter_args(%acc = %n1) -> (i64) : i64 {
          %bp = llvm.getelementptr %src[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %bp : !llvm.ptr -> i8
          %z8 = arith.constant 0 : i8
          %nul = arith.cmpi eq, %b, %z8 : i8
          %first = arith.cmpi ugt, %acc, %k : i64
          %hit = arith.andi %nul, %first : i1
          %x = arith.select %hit, %k, %acc : i64
          scf.yield %x : i64
        }
        %dst = layout.addr %port, @cons_port::@name : !llvm.ptr
        "llvm.intr.memcpy"(%dst, %src, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %end = llvm.getelementptr %dst[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %z = arith.constant 0 : i8
        llvm.store %z, %end : i8, !llvm.ptr
        layout.store %n, %port, @cons_port::@name_len atomic release : i64, !llvm.ptr
        %named = arith.constant 32 : i64
        %old = func.call @flags_or(%port, %named) : (!llvm.ptr, i64) -> i64
      }
      scf.yield
    }
    default {
      scf.yield
    }
    return
  }

  // Control receiveq callback (interrupt or poller context).
  // A buffer the closed device returned (-EIO) is freed, not reposted.
  func.func private @ctrl_rx_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %c8 = arith.constant 8 : i64
    %eio = arith.constant -5 : i64
    %size = arith.constant 128 : i64
    %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
    %whole = arith.cmpi sge, %len, %c8 : i64
    scf.if %whole {
      %n = arith.minui %len, %size : i64
      func.call @ctrl_handle(%buf, %n) : (!llvm.ptr, i64) -> ()
    }
    %dead = arith.cmpi eq, %len, %eio : i64
    scf.if %dead {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    } else {
      %gq = llvm.mlir.addressof @cons_ctrl_rx : !llvm.ptr
      %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %s = func.call @post_in(%q, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    return
  }

  // Port receiveq callback; ctx is the port.  A buffer returned by a reset
  // is reposted, one the closed device returned (-EIO) freed.
  func.func private @port_rx_done(%port: !llvm.ptr, %tok: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %dead = arith.cmpi eq, %len, %eio : i64
    %failed = arith.cmpi slt, %len, %c0 : i64
    scf.if %dead {
      %b = llvm.inttoptr %tok : i64 to !llvm.ptr
      llvm.call @free(%b) : (!llvm.ptr) -> ()
    } else {
    scf.if %failed {
      %q = layout.load %port, @cons_port::@rxq atomic acquire : !llvm.ptr -> !llvm.ptr
      %buf = llvm.inttoptr %tok : i64 to !llvm.ptr
      %size = arith.constant 512 : i64
      %s = func.call @post_in(%q, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    } else {
      %cq = layout.load %port, @cons_port::@recq atomic acquire : !llvm.ptr -> !llvm.ptr
      llvm.call @compq_push(%cq, %tok, %len, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    }
    return
  }

  //===-- probe ---------------------------------------------------------===//

  // Creates port id's queues and record queue; false when out of memory.
  func.func private @port_setup(%dev: !llvm.ptr, %port: !llvm.ptr, %id: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %first = arith.cmpi eq, %id, %c0 : i64
    %i2 = arith.muli %id, %c2 : i64
    %ihi = arith.addi %i2, %c2 : i64
    %rxi = arith.select %first, %c0, %ihi : i64
    %txi = arith.addi %rxi, %c1 : i64
    %cq = llvm.call @compq_new(%c8) : (i64) -> !llvm.ptr
    layout.store %cq, %port, @cons_port::@recq atomic release : !llvm.ptr, !llvm.ptr
    %cb = work.fn_addr @port_rx_done
    %rxq = llvm.call @vq_create(%dev, %rxi, %c0, %cb, %port) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %txq = llvm.call @vq_create(%dev, %txi, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    layout.store %rxq, %port, @cons_port::@rxq atomic release : !llvm.ptr, !llvm.ptr
    layout.store %txq, %port, @cons_port::@txq atomic release : !llvm.ptr, !llvm.ptr
    %a = llvm.icmp "ne" %rxq, %null : !llvm.ptr
    %b = llvm.icmp "ne" %txq, %null : !llvm.ptr
    %c = llvm.icmp "ne" %cq, %null : !llvm.ptr
    %ab = arith.andi %a, %b : i1
    %ok = arith.andi %ab, %c : i1
    return %ok : i1
  }

  func.func private @setup(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %maxp = arith.constant 8 : i64
    %psz = layout.size @cons_port
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
    %mpb = arith.andi %feat, %c2 : i64
    %mp = arith.cmpi ne, %mpb, %c0 : i64
    %szb = arith.andi %feat, %c1 : i64
    %hassize = arith.cmpi ne, %szb, %c0 : i64
    %n = scf.if %mp -> (i64) {
      %m = llvm.call @virtio_cfg_read32(%dev, %c4) : (!llvm.ptr, i64) -> i64
      %m1 = arith.maxui %m, %c1 : i64
      %mm = arith.minui %m1, %maxp : i64
      scf.yield %mm : i64
    } else {
      scf.yield %c1 : i64
    }
    %bytes = arith.muli %n, %psz : i64
    %tab = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %notab = llvm.icmp "eq" %tab, %null : !llvm.ptr
    %r = scf.if %notab -> (i64) {
      scf.yield %enomem : i64
    } else {
      %allok = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
        %o = arith.muli %i, %psz : i64
        %p = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ok = func.call @port_setup(%dev, %p, %i) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %a = arith.andi %acc, %ok : i1
        scf.yield %a : i1
      }
      %ctrlok = scf.if %mp -> (i1) {
        %cb = work.fn_addr @ctrl_rx_done
        %tb = work.fn_addr @ctrl_tx_done
        %rq = llvm.call @vq_create(%dev, %c2, %c0, %cb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %tq = llvm.call @vq_create(%dev, %c3, %c0, %tb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %grq = llvm.mlir.addressof @cons_ctrl_rx : !llvm.ptr
        %gtq = llvm.mlir.addressof @cons_ctrl_tx : !llvm.ptr
        llvm.store %rq, %grq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        llvm.store %tq, %gtq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %a = llvm.icmp "ne" %rq, %null : !llvm.ptr
        %b = llvm.icmp "ne" %tq, %null : !llvm.ptr
        %ab = arith.andi %a, %b : i1
        scf.yield %ab : i1
      } else {
        scf.yield %true : i1
      }
      %qok = arith.andi %allok, %ctrlok : i1
      %rr = scf.if %qok -> (i64) {
        // Port 0's size from the configuration (F_SIZE: cols at 0, rows at 2).
        scf.if %hassize {
          %cols = llvm.call @virtio_cfg_read16(%dev, %c0) : (!llvm.ptr, i64) -> i64
          %rows = llvm.call @virtio_cfg_read16(%dev, %c2) : (!llvm.ptr, i64) -> i64
          layout.store %rows, %tab, @cons_port::@rows atomic release : i64, !llvm.ptr
          layout.store %cols, %tab, @cons_port::@cols atomic release : i64, !llvm.ptr
        }
        %gn = llvm.mlir.addressof @cons_nports : !llvm.ptr
        llvm.store %n, %gn {alignment = 8 : i64} : i64, !llvm.ptr
        %gm = llvm.mlir.addressof @cons_mp : !llvm.ptr
        %mpv = arith.extui %mp : i1 to i64
        llvm.store %mpv, %gm {alignment = 8 : i64} : i64, !llvm.ptr
        %gt = llvm.mlir.addressof @cons_ports_tab : !llvm.ptr
        llvm.store %tab, %gt atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
        %dok = arith.cmpi eq, %d, %c0 : i64
        %r3 = scf.if %dok -> (i64) {
          %r4 = scf.if %mp -> (i64) {
            %grq = llvm.mlir.addressof @cons_ctrl_rx : !llvm.ptr
            %rq = llvm.load %grq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
            %c8 = arith.constant 8 : i64
            %size = arith.constant 128 : i64
            %p = func.call @post_n(%rq, %c8, %size) : (!llvm.ptr, i64, i64) -> i64
            %pok = arith.cmpi eq, %p, %c0 : i64
            %r5 = scf.if %pok -> (i64) {
              // DEVICE_READY(1)
              %s = func.call @ctrl_send(%c0, %c0, %c1) : (i64, i64, i64) -> i64
              func.call @ctrl_settle() : () -> ()
              scf.yield %s : i64
            } else {
              scf.yield %p : i64
            }
            scf.yield %r5 : i64
          } else {
            // Single port 0: present, console and open on both sides.
            %rq = layout.load %tab, @cons_port::@rxq atomic acquire : !llvm.ptr -> !llvm.ptr
            %size = arith.constant 512 : i64
            %p = func.call @post_n(%rq, %c4, %size) : (!llvm.ptr, i64, i64) -> i64
            %bits = arith.constant 15 : i64
            %old = func.call @flags_or(%tab, %bits) : (!llvm.ptr, i64) -> i64
            scf.yield %p : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %d : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @cons_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    // VIRTIO_CONSOLE_F_SIZE (0) | VIRTIO_CONSOLE_F_MULTIPORT (1) |
    // VIRTIO_CONSOLE_F_EMERG_WRITE (2)
    %wanted = arith.constant 7 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @cons_dev : !llvm.ptr
    %old = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %o = llvm.call @virtio_open(%pci, %wanted, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %s = func.call @setup(%dev) : (!llvm.ptr) -> i64
        %vfail = arith.cmpi ne, %s, %c0 : i64
        scf.if %vfail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %s : i64
      } else {
        scf.yield %o : i64
      }
      %ok = arith.cmpi eq, %rr, %c0 : i64
      scf.if %ok {
        %edev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %efeat = llvm.call @virtio_features(%edev) : (!llvm.ptr) -> i64
        %c4 = arith.constant 4 : i64
        %eb = arith.andi %efeat, %c4 : i64
        %emerg = arith.cmpi ne, %eb, %c0 : i64
        scf.if %emerg {
          %ge = llvm.mlir.addressof @cons_emerg_dev : !llvm.ptr
          llvm.store %edev, %ge atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        }
        %m = llvm.mlir.addressof @cons_msg : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %gn = llvm.mlir.addressof @cons_nports : !llvm.ptr
        %n = llvm.load %gn {alignment = 8 : i64} : !llvm.ptr -> i64
        llvm.call @putu64(%n) : (i64) -> ()
        %m2 = llvm.mlir.addressof @cons_msg_mp : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        %gm = llvm.mlir.addressof @cons_mp : !llvm.ptr
        %mp = llvm.load %gm {alignment = 8 : i64} : !llvm.ptr -> i64
        llvm.call @putu64(%mp) : (i64) -> ()
        %mf = llvm.mlir.addressof @cons_msg_feat : !llvm.ptr
        llvm.call @puts(%mf) : (!llvm.ptr) -> ()
        %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
        llvm.call @puthex(%feat) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      } else {
        %m = llvm.mlir.addressof @cons_fail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- emergency output ----------------------------------------------===//

  func.func @cons_emerg_write(%buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    // emerg_wr: le16 cols, le16 rows, le32 max_nr_ports, le32 emerg_wr.
    %off = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %enodev = arith.constant -19 : i64
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ge = llvm.mlir.addressof @cons_emerg_dev : !llvm.ptr
    %dev = llvm.load %ge atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %gd = llvm.mlir.addressof @cons_dev : !llvm.ptr
      %d = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %nodev = llvm.icmp "eq" %d, %null : !llvm.ptr
      %e = arith.select %nodev, %enodev, %eopnotsupp : i64
      scf.yield %e : i64
    } else {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %nz = arith.cmpi ne, %b, %z8 : i8
        scf.if %nz {
          %v = arith.extui %b : i8 to i64
          llvm.call @virtio_cfg_write32(%dev, %off, %v) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      scf.yield %n : i64
    }
    return %r : i64
  }

  //===-- port API ------------------------------------------------------===//

  func.func @cons_ports() -> i64 {
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gt = llvm.mlir.addressof @cons_ports_tab : !llvm.ptr
    %tab = llvm.load %gt atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %notab = llvm.icmp "eq" %tab, %null : !llvm.ptr
    %gn = llvm.mlir.addressof @cons_nports : !llvm.ptr
    %n = llvm.load %gn {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = arith.select %notab, %enodev, %n : i64
    return %r : i64
  }

  func.func @cons_port_flags(%id: i64) -> i64 {
    %drvu1 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_enter(%drvu1) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %e = func.call @port_err(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %p = func.call @port(%id) : (i64) -> !llvm.ptr
      %f = layout.load %p, @cons_port::@flags atomic acquire : !llvm.ptr -> i64
      scf.yield %f : i64
    }
    %drvu2 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_exit(%drvu2) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @cons_port_name(%id: i64, %dst: !llvm.ptr, %max: i64) -> i64 {
    %drvu3 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_enter(%drvu3) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %e = func.call @port_err(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %p = func.call @port(%id) : (i64) -> !llvm.ptr
      %n = layout.load %p, @cons_port::@name_len atomic acquire : !llvm.ptr -> i64
      %m0 = arith.maxsi %max, %c0 : i64
      %k = arith.minui %n, %m0 : i64
      %src = layout.addr %p, @cons_port::@name : !llvm.ptr
      "llvm.intr.memcpy"(%dst, %src, %k) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %n : i64
    }
    %drvu4 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_exit(%drvu4) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @cons_port_size(%id: i64) -> i64 {
    %drvu5 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_enter(%drvu5) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %e = func.call @port_err(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %p = func.call @port(%id) : (i64) -> !llvm.ptr
      %rows = layout.load %p, @cons_port::@rows atomic acquire : !llvm.ptr -> i64
      %cols = layout.load %p, @cons_port::@cols atomic acquire : !llvm.ptr -> i64
      %rs = arith.shli %rows, %c16 : i64
      %v = arith.ori %rs, %cols : i64
      scf.yield %v : i64
    }
    %drvu6 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_exit(%drvu6) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Drains the control receiveq (needed when it has no interrupt vector).
  func.func private @ctrl_poll() {
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @cons_ctrl_rx : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %q, %null : !llvm.ptr
    scf.if %have {
      %n = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    }
    return
  }

  // Probe runs with interrupts off: consume the port announcements (and
  // the messages our replies trigger) until the control receiveq has been
  // quiet for 5 ms, at most 100 ms.
  func.func private @ctrl_settle() {
    %c0 = arith.constant 0 : i64
    %quiet = arith.constant 5000000 : i64
    %limit = arith.constant 100000000 : i64
    %gq = llvm.mlir.addressof @cons_ctrl_rx : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %limit : i64
    %last = scf.while (%seen = %t0) : (i64) -> i64 {
      %n = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %got = arith.cmpi ne, %n, %c0 : i64
      %s2 = arith.select %got, %now, %seen : i64
      %idle = arith.subi %now, %s2 : i64
      %calm = arith.cmpi sge, %idle, %quiet : i64
      %late = arith.cmpi sge, %now, %end : i64
      %stop = arith.ori %calm, %late : i1
      %true = arith.constant true
      %cont = arith.xori %stop, %true : i1
      scf.condition(%cont) %s2 : i64
    } do {
    ^bb0(%x: i64):
      native.pause
      scf.yield %x : i64
    }
    return
  }

  // Port id whose name equals name[0, len), announced, host-open and not
  // removed; -1 when none.
  func.func private @find(%name: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %need = arith.constant 37 : i64
    %mask = arith.constant 53 : i64
    %n = func.call @cons_ports() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %found = arith.cmpi sge, %acc, %c0 : i64
      %x = scf.if %found -> (i64) {
        scf.yield %acc : i64
      } else {
        %p = func.call @port(%i) : (i64) -> !llvm.ptr
        %f = layout.load %p, @cons_port::@flags atomic acquire : !llvm.ptr -> i64
        %fm = arith.andi %f, %mask : i64
        %live = arith.cmpi eq, %fm, %need : i64
        %nl = layout.load %p, @cons_port::@name_len atomic acquire : !llvm.ptr -> i64
        %same = arith.cmpi eq, %nl, %len : i64
        %cand = arith.andi %live, %same : i1
        %y = scf.if %cand -> (i64) {
          %pn = layout.addr %p, @cons_port::@name : !llvm.ptr
          %d = llvm.call @memcmp(%pn, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %z = arith.constant 0 : i32
          %eq = arith.cmpi eq, %d, %z : i32
          %v = arith.select %eq, %i, %neg : i64
          scf.yield %v : i64
        } else {
          scf.yield %neg : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @cons_port_wait(%name: !llvm.ptr, %len: i64, %ms: i64) -> i64 {
    %drvu7 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_enter(%drvu7) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %million = arith.constant 1000000 : i64
    %etimedout = arith.constant -110 : i64
    %true = arith.constant true
    %n = func.call @cons_ports() : () -> i64
    %nodev = arith.cmpi slt, %n, %c0 : i64
    %r = scf.if %nodev -> (i64) {
      scf.yield %n : i64
    } else {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %span = arith.muli %ms, %million : i64
      %deadline = arith.addi %t0, %span : i64
      %v = scf.while (%u = %c0) : (i64) -> i64 {
        func.call @ctrl_poll() : () -> ()
        %id = func.call @find(%name, %len) : (!llvm.ptr, i64) -> i64
        %got = arith.cmpi sge, %id, %c0 : i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %late0 = arith.cmpi sgt, %now, %deadline : i64
        %np = func.call @cons_ports() : () -> i64
        %gone = arith.cmpi slt, %np, %c0 : i64
        %late = arith.ori %late0, %gone : i1
        %stop = arith.ori %got, %late : i1
        %miss = arith.select %gone, %np, %etimedout : i64
        %res = arith.select %got, %id, %miss : i64
        %cont = arith.xori %stop, %true : i1
        scf.if %cont {
          native.pause
        }
        scf.condition(%cont) %res : i64
      } do {
      ^bb0(%x: i64):
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    }
    %drvu8 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_exit(%drvu8) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @cons_port_open(%id: i64) -> i64 {
    %drvu9 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_enter(%drvu9) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %e = func.call @port_err(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %gm = llvm.mlir.addressof @cons_mp : !llvm.ptr
      %mp = llvm.load %gm {alignment = 8 : i64} : !llvm.ptr -> i64
      %multi = arith.cmpi ne, %mp, %c0 : i64
      %s = scf.if %multi -> (i64) {
        %x = func.call @ctrl_send(%id, %c6, %c1) : (i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %ok = arith.cmpi eq, %s, %c0 : i64
      scf.if %ok {
        %p = func.call @port(%id) : (i64) -> !llvm.ptr
        %old = func.call @flags_or(%p, %c8) : (!llvm.ptr, i64) -> i64
      }
      scf.yield %s : i64
    }
    %drvu10 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_exit(%drvu10) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @cons_port_write(%id: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %drvu11 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_enter(%drvu11) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %enotconn = arith.constant -107 : i64
    %einval = arith.constant -22 : i64
    %second = arith.constant 1000000000 : i64
    %e = func.call @port_err(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %neg = arith.cmpi slt, %len, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %r1 = scf.if %neg -> (i64) {
        scf.yield %einval : i64
      } else {
        %p = func.call @port(%id) : (i64) -> !llvm.ptr
        %f = layout.load %p, @cons_port::@flags atomic acquire : !llvm.ptr -> i64
        // ADDED and HOST_OPEN
        %fm = arith.andi %f, %c5 : i64
        %open = arith.cmpi eq, %fm, %c5 : i64
        %r2 = scf.if %open -> (i64) {
          %q = layout.load %p, @cons_port::@txq atomic acquire : !llvm.ptr -> !llvm.ptr
          %esz = layout.size @sg
          %sg = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          func.call @sg_set(%sg, %c0, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
          %got = llvm.call @vq_call(%q, %sg, %c1, %c0, %second) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
          %ok = arith.cmpi sge, %got, %c0 : i64
          scf.if %ok {
            %cp = layout.addr %p, @cons_port::@tx_bytes : !llvm.ptr
            %old = llvm.atomicrmw add %cp, %len acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
          }
          %res = arith.select %ok, %len, %got : i64
          scf.yield %res : i64
        } else {
          scf.yield %enotconn : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    %drvu12 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_exit(%drvu12) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Copies up to max bytes of the partly read buffer; 0 when there is none.
  // A drained buffer is reposted.
  func.func private @take_pending(%p: !llvm.ptr, %dst: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = layout.load %p, @cons_port::@part_buf atomic acquire : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %off = layout.load %p, @cons_port::@part_off atomic acquire : !llvm.ptr -> i64
      %len = layout.load %p, @cons_port::@part_len atomic acquire : !llvm.ptr -> i64
      %left = arith.subi %len, %off : i64
      %n = arith.minui %left, %max : i64
      %src = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%dst, %src, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %off1 = arith.addi %off, %n : i64
      layout.store %off1, %p, @cons_port::@part_off atomic release : i64, !llvm.ptr
      %cp = layout.addr %p, @cons_port::@rx_bytes : !llvm.ptr
      %old = llvm.atomicrmw add %cp, %n acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %done = arith.cmpi uge, %off1, %len : i64
      scf.if %done {
        layout.store %null, %p, @cons_port::@part_buf atomic release : !llvm.ptr, !llvm.ptr
        %q = layout.load %p, @cons_port::@rxq atomic acquire : !llvm.ptr -> !llvm.ptr
        %size = arith.constant 512 : i64
        %s = func.call @post_in(%q, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func @cons_port_read(%id: i64, %dst: !llvm.ptr, %max: i64, %ms: i64) -> i64 {
    %drvu13 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_enter(%drvu13) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %size = arith.constant 512 : i64
    %million = arith.constant 1000000 : i64
    %einval = arith.constant -22 : i64
    %etimedout = arith.constant -110 : i64
    %pending = arith.constant -1 : i64
    %e = func.call @port_err(%id) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %neg = arith.cmpi slt, %max, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %rr = scf.if %neg -> (i64) {
        scf.yield %einval : i64
      } else {
        %p = func.call @port(%id) : (i64) -> !llvm.ptr
        %q = layout.load %p, @cons_port::@rxq atomic acquire : !llvm.ptr -> !llvm.ptr
        %cq = layout.load %p, @cons_port::@recq atomic acquire : !llvm.ptr -> !llvm.ptr
        %rec = llvm.alloca %c1 x !llvm.struct<(ptr, i64, i64)> : (i64) -> !llvm.ptr
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %wait = arith.muli %ms, %million : i64
        %deadline = arith.addi %t0, %wait : i64
        // -1 while waiting, then the byte count or -ETIMEDOUT.
        %res = scf.while (%st = %pending) : (i64) -> i64 {
          %waiting = arith.cmpi eq, %st, %pending : i64
          scf.condition(%waiting) %st : i64
        } do {
        ^bb0(%st2: i64):
          %got0 = func.call @take_pending(%p, %dst, %max) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %some = arith.cmpi sgt, %got0, %c0 : i64
          %next = scf.if %some -> (i64) {
            scf.yield %got0 : i64
          } else {
            %n = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
            %got = llvm.call @compq_pop(%cq, %rec) : (!llvm.ptr, !llvm.ptr) -> i1
            %v = scf.if %got -> (i64) {
              %buf = llvm.load %rec : !llvm.ptr -> !llvm.ptr
              %lp = llvm.getelementptr %rec[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i64)>
              %len = llvm.load %lp : !llvm.ptr -> i64
              %l1 = arith.minui %len, %size : i64
              layout.store %c0, %p, @cons_port::@part_off atomic release : i64, !llvm.ptr
              layout.store %l1, %p, @cons_port::@part_len atomic release : i64, !llvm.ptr
              layout.store %buf, %p, @cons_port::@part_buf atomic release : !llvm.ptr, !llvm.ptr
              %k = func.call @take_pending(%p, %dst, %max) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              // An empty chunk (or max 0) keeps waiting unless max is 0.
              %zero = arith.cmpi eq, %max, %c0 : i64
              %have = arith.cmpi sgt, %k, %c0 : i64
              %fin = arith.ori %zero, %have : i1
              %w = arith.select %fin, %k, %pending : i64
              scf.yield %w : i64
            } else {
              %now = llvm.call @monotonic_ns() : () -> i64
              %over = arith.cmpi ugt, %now, %deadline : i64
              %early = arith.cmpi ule, %now, %deadline : i64
              scf.if %early {
                native.pause
              }
              %w0 = arith.select %over, %etimedout, %pending : i64
              // The device was removed meanwhile.
              %gt = llvm.mlir.addressof @cons_ports_tab : !llvm.ptr
              %tab = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
              %z = llvm.mlir.zero : !llvm.ptr
              %gone = llvm.icmp "eq" %tab, %z : !llvm.ptr
              %enodev = arith.constant -19 : i64
              %w = arith.select %gone, %enodev, %w0 : i64
              scf.yield %w : i64
            }
            scf.yield %v : i64
          }
          scf.yield %next : i64
        }
        scf.yield %res : i64
      }
      scf.yield %rr : i64
    }
    %drvu14 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_exit(%drvu14) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @cons_console() -> i64 {
    %drvu15 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_enter(%drvu15) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %neg = arith.constant -1 : i64
    %enotconn = arith.constant -107 : i64
    %n = func.call @cons_ports() : () -> i64
    %nodev = arith.cmpi slt, %n, %c0 : i64
    %r = scf.if %nodev -> (i64) {
      scf.yield %n : i64
    } else {
      %id = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
        %found = arith.cmpi sge, %acc, %c0 : i64
        %p = func.call @port(%i) : (i64) -> !llvm.ptr
        %f = layout.load %p, @cons_port::@flags atomic acquire : !llvm.ptr -> i64
        %cb = arith.andi %f, %c2 : i64
        %con = arith.cmpi ne, %cb, %c0 : i64
        %true = arith.constant true
        %nf = arith.xori %found, %true : i1
        %take = arith.andi %con, %nf : i1
        %y = arith.select %take, %i, %acc : i64
        scf.yield %y : i64
      }
      %none = arith.cmpi slt, %id, %c0 : i64
      %v = arith.select %none, %enotconn, %id : i64
      scf.yield %v : i64
    }
    %drvu16 = llvm.mlir.addressof @cons_users : !llvm.ptr
    llvm.call @drv_exit(%drvu16) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @cons_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %psz = layout.size @cons_port
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @cons_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      %ge = llvm.mlir.addressof @cons_emerg_dev : !llvm.ptr
      llvm.store %null, %ge atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gt = llvm.mlir.addressof @cons_ports_tab : !llvm.ptr
      %tab = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      llvm.store %null, %gt atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %grq = llvm.mlir.addressof @cons_ctrl_rx : !llvm.ptr
      %gtq = llvm.mlir.addressof @cons_ctrl_tx : !llvm.ptr
      llvm.store %null, %grq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %null, %gtq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @cons_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      %gn = llvm.mlir.addressof @cons_nports : !llvm.ptr
      %np = llvm.load %gn {alignment = 8 : i64} : !llvm.ptr -> i64
      %rec = llvm.alloca %c1 x !llvm.struct<(ptr, i64, i64)> : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %np step %c1 : i64 {
        %o = arith.muli %i, %psz : i64
        %port = llvm.getelementptr %tab[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cq = layout.load %port, @cons_port::@recq atomic acquire : !llvm.ptr -> !llvm.ptr
        %hasq = llvm.icmp "ne" %cq, %null : !llvm.ptr
        scf.if %hasq {
          // Received buffers nobody read.
          scf.while : () -> () {
            %got = llvm.call @compq_pop(%cq, %rec) : (!llvm.ptr, !llvm.ptr) -> i1
            scf.if %got {
              %b = llvm.load %rec : !llvm.ptr -> !llvm.ptr
              llvm.call @free(%b) : (!llvm.ptr) -> ()
            }
            scf.condition(%got)
          } do {
            scf.yield
          }
          llvm.call @free(%cq) : (!llvm.ptr) -> ()
        }
        %pb = layout.load %port, @cons_port::@part_buf atomic acquire : !llvm.ptr -> !llvm.ptr
        %haspb = llvm.icmp "ne" %pb, %null : !llvm.ptr
        scf.if %haspb {
          llvm.call @free(%pb) : (!llvm.ptr) -> ()
        }
      }
      llvm.call @free(%tab) : (!llvm.ptr) -> ()
      llvm.store %c0, %gn {alignment = 8 : i64} : i64, !llvm.ptr
      %gm = llvm.mlir.addressof @cons_mp : !llvm.ptr
      llvm.store %c0, %gm {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %m = llvm.mlir.addressof @cons_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
