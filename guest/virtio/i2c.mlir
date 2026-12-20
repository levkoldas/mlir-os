// virtio-i2c adapter driver (virtio 1.2 §5.16).  One request queue (0).
// VIRTIO_I2C_F_ZERO_LENGTH_REQUEST (0) is required (§5.16.3.1: the driver
// MUST accept it), so a zero-length message is a request without a data
// buffer.  Each message is one request (§5.16.6):
//   struct virtio_i2c_out_hdr {le16 addr; le16 padding; le32 flags}
//       (device-readable; addr = 7-bit target address << 1, flags
//       FAIL_NEXT bit 0, M_RD bit 1)
//   buf[len]       device-readable (write) or device-writable (read)
//   struct virtio_i2c_in_hdr {u8 status}  device-writable, OK 0 / ERR 1
// A transfer of n messages is one group: every message but the last
// carries FAIL_NEXT.  Messages are sent in order, one request at a time
// (a data message takes 3 descriptors, QEMU's vhost-user-i2c-pci ring has
// 4); after a message the device failed the rest of the group is still
// sent, and the device fails it without executing it (§5.16.6).
// Transfers are serialised by a bus mutex (sync/mutex.mlir: a waiter
// spins briefly, then parks), so groups of concurrent callers never
// interleave on the ring.
//
// Message descriptor: layout/i2c.mlir @i2c_msg (addr 7-bit, flags
// I2C_MSG_READ 1, len, buf); request header @i2c_out_hdr.
//
//   i2c_probe(pci) -> 0|err              bind the first adapter (device_init);
//                                        -EBUSY for a second one
//   i2c_remove(pci) -> 0|-ENODEV         release the bound adapter pci
//       (device_remove, io/device.mlir): closed, unpublished (later
//       transfers answer -ENODEV), the transfers inside drained (they end
//       with -EIO on the closed device), unbound so a later adapter binds;
//       -ENODEV when pci is not the bound adapter
//   i2c_present() -> i1                 an adapter is bound
//   i2c_msg(msg, addr, flags, len, buf) -> 16 (bytes of the descriptor)
//   i2c_out_hdr(hdr, addr, flags) -> 8  encodes the request header
//   i2c_status(in) -> 0 | -EIO           decodes the in header
//   i2c_transfer(msgs, n) -> messages completed | err
//       -EINVAL (n 0, address above 0x7f, unknown flags or a null buffer
//       with len > 0; checked first), -ENODEV without an adapter, -EIO
//       when the device fails a message (the group failed; the device
//       failed the later messages without executing them), -ETIMEDOUT /
//       -EIO from the transport (later messages are not sent)
// Operator interface: the shell's `i2c` command (apps/cmd_dev.mlir).
module {
  llvm.mlir.global internal @i2c_claimed(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @i2c_bus(dense<0> : tensor<7xi64>) {alignment = 16 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal @i2c_q() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // The bound device and the transfers inside i2c_transfer (io/drvusers.mlir).
  llvm.mlir.global internal @i2c_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @i2c_users(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_gone("i2c: adapter removed\0A\00")
  llvm.mlir.global internal constant @msg_ready("i2c: adapter ready\0A\00")
  llvm.mlir.global internal constant @msg_bad("i2c: setup failed \00")
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  func.func @i2c_present() -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @i2c_q : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %r = llvm.icmp "ne" %q, %null : !llvm.ptr
    return %r : i1
  }

  func.func @i2c_msg(%msg: !llvm.ptr, %addr: i64, %flags: i64, %len: i64, %buf: !llvm.ptr) -> i64 {
    %a = arith.trunci %addr : i64 to i16
    %f = arith.trunci %flags : i64 to i16
    %l = arith.trunci %len : i64 to i32
    layout.store %a, %msg, @i2c_msg::@addr : i16, !llvm.ptr
    layout.store %f, %msg, @i2c_msg::@flags : i16, !llvm.ptr
    layout.store %l, %msg, @i2c_msg::@len : i32, !llvm.ptr
    layout.store %buf, %msg, @i2c_msg::@buf : !llvm.ptr, !llvm.ptr
    %sz = layout.size @i2c_msg
    return %sz : i64
  }

  // flags: bit 0 FAIL_NEXT, bit 1 M_RD (virtio_i2c_out_hdr encoding).
  func.func @i2c_out_hdr(%hdr: !llvm.ptr, %addr: i64, %flags: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %z16 = arith.constant 0 : i16
    %a = arith.shli %addr, %c1 : i64
    %a16 = arith.trunci %a : i64 to i16
    %f32 = arith.trunci %flags : i64 to i32
    layout.store %a16, %hdr, @i2c_out_hdr::@addr : i16, !llvm.ptr
    layout.store %z16, %hdr, @i2c_out_hdr::@padding : i16, !llvm.ptr
    layout.store %f32, %hdr, @i2c_out_hdr::@flags : i32, !llvm.ptr
    %sz = layout.size @i2c_out_hdr
    return %sz : i64
  }

  func.func @i2c_status(%in: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %s8 = llvm.load %in : !llvm.ptr -> i8
    %z = arith.constant 0 : i8
    %ok = arith.cmpi eq, %s8, %z : i8
    %r = arith.select %ok, %c0, %eio : i64
    return %r : i64
  }

  // 1 when every descriptor is well formed.
  func.func private @msgs_ok(%msgs: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = layout.size @i2c_msg
    %c127 = arith.constant 127 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    %nz = arith.cmpi ne, %n, %c0 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %nz) -> (i1) : i64 {
      %o = arith.muli %i, %c16 : i64
      %m = llvm.getelementptr %msgs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a16 = layout.load %m, @i2c_msg::@addr : !llvm.ptr -> i16
      %f16 = layout.load %m, @i2c_msg::@flags : !llvm.ptr -> i16
      %l32 = layout.load %m, @i2c_msg::@len : !llvm.ptr -> i32
      %addr = arith.extui %a16 : i16 to i64
      %fl = arith.extui %f16 : i16 to i64
      %len = arith.extui %l32 : i32 to i64
      %buf = layout.load %m, @i2c_msg::@buf : !llvm.ptr -> !llvm.ptr
      %aok = arith.cmpi ule, %addr, %c127 : i64
      %fok = arith.cmpi ule, %fl, %c1 : i64
      %bnull = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %lnz = arith.cmpi ne, %len, %c0 : i64
      %bad = arith.andi %bnull, %lnz : i1
      %bok = arith.xori %bad, %t : i1
      %x = arith.andi %aok, %fok : i1
      %y = arith.andi %x, %bok : i1
      %acc1 = arith.andi %acc, %y : i1
      scf.yield %acc1 : i1
    }
    return %r : i1
  }

  func.func @i2c_transfer(%msgs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = layout.size @i2c_msg
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sgsz = layout.size @sg
    %sgb = arith.muli %c3, %sgsz : i64
    %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hsz = layout.size @i2c_out_hdr
    %hdr = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %gu = llvm.mlir.addressof @i2c_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @i2c_q : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %valid = func.call @msgs_ok(%msgs, %n) : (!llvm.ptr, i64) -> i1
    %t0 = arith.constant true
    %invalid = arith.xori %valid, %t0 : i1
    %r = scf.if %invalid -> (i64) {
      scf.yield %einval : i64
    } else {
      %rr = scf.if %noq -> (i64) {
        scf.yield %enodev : i64
      } else {
        %bus = llvm.mlir.addressof @i2c_bus : !llvm.ptr
        llvm.call @mutex_lock(%bus) : (!llvm.ptr) -> ()
        %last = arith.subi %n, %c1 : i64
        // Every message of the group is sent, also after the device failed
        // one: the device fails the rest of the FAIL_NEXT group itself
        // (§5.16.6), and an unfinished group would swallow the first
        // message of the next transfer.  A transport error (timeout and
        // device reset, failed device) ends the transfer at once: the
        // device holds no group any more.
        %res:3 = scf.for %i = %c0 to %n step %c1 iter_args(%done = %c0, %err = %c0, %live = %t0) -> (i64, i64, i1) : i64 {
          %o:3 = scf.if %live -> (i64, i64, i1) {
            %off = arith.muli %i, %c16 : i64
            %m = llvm.getelementptr %msgs[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %a16 = layout.load %m, @i2c_msg::@addr : !llvm.ptr -> i16
            %f16 = layout.load %m, @i2c_msg::@flags : !llvm.ptr -> i16
            %l32 = layout.load %m, @i2c_msg::@len : !llvm.ptr -> i32
            %addr = arith.extui %a16 : i16 to i64
            %fl = arith.extui %f16 : i16 to i64
            %len = arith.extui %l32 : i32 to i64
            %buf = layout.load %m, @i2c_msg::@buf : !llvm.ptr -> !llvm.ptr
            %isread = arith.cmpi ne, %fl, %c0 : i64
            %notlast = arith.cmpi ult, %i, %last : i64
            %fn = arith.extui %notlast : i1 to i64
            %rd = arith.select %isread, %c2, %c0 : i64
            %hflags = arith.ori %fn, %rd : i64
            %hl = func.call @i2c_out_hdr(%hdr, %addr, %hflags) : (!llvm.ptr, i64, i64) -> i64
            %unset = arith.constant -1 : i8
            llvm.store %unset, %st : i8, !llvm.ptr
            func.call @sg_set(%sg, %c0, %hdr, %hl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
            %hasdata = arith.cmpi ne, %len, %c0 : i64
            // Data buffer, then the status byte.
            %nsg = scf.if %hasdata -> (i64) {
              func.call @sg_set(%sg, %c1, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
              scf.yield %c2 : i64
            } else {
              scf.yield %c1 : i64
            }
            func.call @sg_set(%sg, %nsg, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
            // Readable: header (+ data for writes); writable: (data for
            // reads +) status.
            %wdata = arith.andi %hasdata, %isread : i1
            %t = arith.constant true
            %notread = arith.xori %isread, %t : i1
            %rdata = arith.andi %hasdata, %notread : i1
            %nout = arith.select %rdata, %c2, %c1 : i64
            %nin = arith.select %wdata, %c2, %c1 : i64
            %want = scf.if %wdata -> (i64) {
              %w = arith.addi %len, %c1 : i64
              scf.yield %w : i64
            } else {
              scf.yield %c1 : i64
            }
            %tmo = arith.constant 1000000000 : i64
            %got = llvm.call @vq_call(%q, %sg, %nout, %nin, %tmo) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
            %failed = arith.cmpi slt, %got, %c0 : i64
            %e = scf.if %failed -> (i64) {
              scf.yield %got : i64
            } else {
              %exact = arith.cmpi eq, %got, %want : i64
              %s = func.call @i2c_status(%st) : (!llvm.ptr) -> i64
              %v = arith.select %exact, %s, %eio : i64
              scf.yield %v : i64
            }
            %clean = arith.cmpi eq, %err, %c0 : i64
            %ok = arith.cmpi eq, %e, %c0 : i64
            %both = arith.andi %clean, %ok : i1
            %d1 = arith.addi %done, %c1 : i64
            %dn = arith.select %both, %d1, %done : i64
            %en = arith.select %clean, %e, %err : i64
            %answered = arith.xori %failed, %t : i1
            scf.yield %dn, %en, %answered : i64, i64, i1
          } else {
            scf.yield %done, %err, %live : i64, i64, i1
          }
          scf.yield %o#0, %o#1, %o#2 : i64, i64, i1
        }
        llvm.call @mutex_unlock(%bus) : (!llvm.ptr) -> ()
        %anyerr = arith.cmpi ne, %res#1, %c0 : i64
        %v = arith.select %anyerr, %res#1, %res#0 : i64
        scf.yield %v : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @i2c_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %gc = llvm.mlir.addressof @i2c_claimed : !llvm.ptr
    %prev = llvm.atomicrmw xchg %gc, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %bound = arith.cmpi ne, %prev, %c0 : i64
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      // VIRTIO_I2C_F_ZERO_LENGTH_REQUEST
      %o = llvm.call @virtio_open(%pci, %c1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %f = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
        %zl = arith.andi %f, %c1 : i64
        %haszl = arith.cmpi ne, %zl, %c0 : i64
        %r2 = scf.if %haszl -> (i64) {
          %q = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
          %r3 = scf.if %qok -> (i64) {
            %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
            %dok = arith.cmpi eq, %d, %c0 : i64
            scf.if %dok {
              %gd = llvm.mlir.addressof @i2c_dev : !llvm.ptr
              llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %gq = llvm.mlir.addressof @i2c_q : !llvm.ptr
              llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
              llvm.call @puts(%m) : (!llvm.ptr) -> ()
            }
            scf.yield %d : i64
          } else {
            scf.yield %enomem : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %enodev : i64
        }
        %fail = arith.cmpi ne, %r2, %c0 : i64
        scf.if %fail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        // Unclaimed again: a later adapter may bind.
        llvm.store %c0, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %m = llvm.mlir.addressof @msg_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @i2c_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @i2c_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gq = llvm.mlir.addressof @i2c_q : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @i2c_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gc = llvm.mlir.addressof @i2c_claimed : !llvm.ptr
      llvm.store %c0, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %m = llvm.mlir.addressof @msg_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
