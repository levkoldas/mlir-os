// virtio-i2c: request encoding, argument checks, and with an adapter (verify
// case i2c: QEMU vhost-user-i2c-pci served by tools/vhost/i2c_backend.py)
// real transfers to the AT24C02 EEPROM at 0x50: acknowledge probes,
// page writes with acknowledge polling, page roll-over, random,
// sequential and current-address reads, NACKed addresses and FAIL_NEXT
// group failure.  The host checks the EEPROM image this test leaves:
// (7 i + 3) & 0xff with bytes 0x38..0x3f = a4 a5 a6 a7 a0 a1 a2 a3.
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.mlir.global internal constant @m_none("i2c: none\0A\00")
  llvm.mlir.global internal constant @m_ok("i2c: at24 ok\0A\00")
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @i2c_present() -> i1
  llvm.func @i2c_msg(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @i2c_out_hdr(!llvm.ptr, i64, i64) -> i64
  llvm.func @i2c_status(!llvm.ptr) -> i64
  llvm.func @i2c_transfer(!llvm.ptr, i64) -> i64

  // virtio_i2c_out_hdr: addr << 1, padding 0, flags FAIL_NEXT | M_RD.
  func.func @test_i2c_out_hdr() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %hsz = layout.size @i2c_out_hdr
    %hdr = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %addr = arith.constant 80 : i64
    %n = llvm.call @i2c_out_hdr(%hdr, %addr, %c3) : (!llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %n, %c8, %c1) : (i64, i64, i64, i64) -> i64
    %w = llvm.load %hdr : !llvm.ptr -> i64
    // a0 00 00 00 03 00 00 00
    %want = arith.constant 12884902048 : i64
    %a1 = func.call @t_expect_eq(%a0, %w, %want, %c2) : (i64, i64, i64, i64) -> i64
    %n2 = llvm.call @i2c_out_hdr(%hdr, %addr, %c0) : (!llvm.ptr, i64, i64) -> i64
    %w2 = llvm.load %hdr : !llvm.ptr -> i64
    %want2 = arith.constant 160 : i64
    %a2 = func.call @t_expect_eq(%a1, %w2, %want2, %c3) : (i64, i64, i64, i64) -> i64
    return %a2 : i64
  }

  // Message descriptors and the in-header status.
  func.func @test_i2c_msg_status() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = layout.size @i2c_msg
    %eio = arith.constant -5 : i64
    %msg = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %addr = arith.constant 41 : i64
    %n = llvm.call @i2c_msg(%msg, %addr, %c1, %c4, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %n, %c16, %c1) : (i64, i64, i64, i64) -> i64
    %w = llvm.load %msg : !llvm.ptr -> i64
    // addr 41, flags 1, len 4
    %want = arith.constant 17179934761 : i64
    %a1 = func.call @t_expect_eq(%a0, %w, %want, %c2) : (i64, i64, i64, i64) -> i64
    %b = layout.load %msg, @i2c_msg::@buf : !llvm.ptr -> !llvm.ptr
    %bi = llvm.ptrtoint %b : !llvm.ptr to i64
    %bw = llvm.ptrtoint %buf : !llvm.ptr to i64
    %a2 = func.call @t_expect_eq(%a1, %bi, %bw, %c3) : (i64, i64, i64, i64) -> i64
    %st = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    llvm.store %z, %st : i8, !llvm.ptr
    %s0 = llvm.call @i2c_status(%st) : (!llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %s0, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %one = arith.constant 1 : i8
    llvm.store %one, %st : i8, !llvm.ptr
    %s1 = llvm.call @i2c_status(%st) : (!llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %a4 = func.call @t_expect_eq(%a3, %s1, %eio, %c5) : (i64, i64, i64, i64) -> i64
    return %a4 : i64
  }

  // Malformed transfers are refused before any device access; without an
  // adapter a valid one fails with -ENODEV.
  func.func @test_i2c_transfer_args() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %msz = layout.size @i2c_msg
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mbytes = arith.muli %msz, %c2 : i64
    %msgs = llvm.alloca %mbytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %m1 = llvm.getelementptr %msgs[%msz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %addr = arith.constant 80 : i64
    %x0 = llvm.call @i2c_msg(%msgs, %addr, %c0, %c1, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r0 = llvm.call @i2c_transfer(%msgs, %c0) : (!llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    // 8-bit address
    %big = arith.constant 128 : i64
    %x2 = llvm.call @i2c_msg(%m1, %big, %c1, %c4, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r2 = llvm.call @i2c_transfer(%msgs, %c2) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a0, %r2, %einval, %c2) : (i64, i64, i64, i64) -> i64
    // unknown flag
    %x3 = llvm.call @i2c_msg(%m1, %addr, %c2, %c4, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r3 = llvm.call @i2c_transfer(%msgs, %c2) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %einval, %c3) : (i64, i64, i64, i64) -> i64
    // data length without a buffer
    %x4 = llvm.call @i2c_msg(%m1, %addr, %c1, %c4, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r4 = llvm.call @i2c_transfer(%msgs, %c2) : (!llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %einval, %c4) : (i64, i64, i64, i64) -> i64
    // Well-formed (a zero-length message needs no buffer): no adapter.
    %p = llvm.call @i2c_present() : () -> i1
    %a5 = scf.if %p -> (i64) {
      scf.yield %a4 : i64
    } else {
      %x5 = llvm.call @i2c_msg(%m1, %addr, %c0, %c0, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %r5 = llvm.call @i2c_transfer(%msgs, %c2) : (!llvm.ptr, i64) -> i64
      %x = func.call @t_expect_eq(%a4, %r5, %enodev, %c5) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %a5 : i64
  }

  //===-- AT24C02 at 0x50 -----------------------------------------------===//

  // One message to `addr` (write, or read when `rd`) of n bytes at buf;
  // n 0 is an acknowledge probe.  Returns i2c_transfer's result.
  func.func private @xfer1(%addr: i64, %rd: i64, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = layout.size @i2c_msg
    %m = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %x = llvm.call @i2c_msg(%m, %addr, %rd, %n, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r = llvm.call @i2c_transfer(%m, %c1) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Acknowledge polling (AT24C02 datasheet): probes 0x50 until it answers,
  // 100 us apart, at most 1000 times.  0 or -ETIMEDOUT.
  func.func private @ready() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c80 = arith.constant 80 : i64
    %c1000 = arith.constant 1000 : i64
    %pause = arith.constant 100000 : i64
    %etimedout = arith.constant -110 : i64
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %res:2 = scf.while (%i = %c0, %r = %c0) : (i64, i64) -> (i64, i64) {
      %acked = arith.cmpi eq, %r, %c1 : i64
      %more = arith.cmpi ult, %i, %c1000 : i64
      %nack = arith.xori %acked, %t : i1
      %go = arith.andi %nack, %more : i1
      scf.condition(%go) %i, %r : i64, i64
    } do {
    ^bb0(%i2: i64, %r2: i64):
      %p = func.call @xfer1(%c80, %c0, %null, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %p, %c1 : i64
      %wait = arith.xori %ok, %t : i1
      scf.if %wait {
        %s = llvm.call @sleep_ns(%pause) : (i64) -> i1
      }
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3, %p : i64, i64
    }
    %done = arith.cmpi eq, %res#1, %c1 : i64
    %r = arith.select %done, %c0, %etimedout : i64
    return %r : i64
  }

  // Write of word address `wa` and n (<= 15) bytes, then polling for the
  // end of the write cycle.  0 or an error.
  func.func private @ee_write(%wa: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c80 = arith.constant 80 : i64
    %b = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %w8 = arith.trunci %wa : i64 to i8
    llvm.store %w8, %b : i8, !llvm.ptr
    %d = llvm.getelementptr %b[1] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%d, %data, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %len = arith.addi %n, %c1 : i64
    %r = func.call @xfer1(%c80, %c0, %b, %len) : (i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c1 : i64
    %res = scf.if %ok -> (i64) {
      %w = func.call @ready() : () -> i64
      scf.yield %w : i64
    } else {
      scf.yield %r : i64
    }
    return %res : i64
  }

  // Random read (datasheet): write of the word address, repeated START,
  // read of n bytes, as one group.  Returns i2c_transfer's result (2).
  func.func private @ee_read(%wa: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %msz = layout.size @i2c_msg
    %c80 = arith.constant 80 : i64
    %mbytes = arith.muli %msz, %c2 : i64
    %m = llvm.alloca %mbytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %w8 = arith.trunci %wa : i64 to i8
    llvm.store %w8, %b : i8, !llvm.ptr
    %m1 = llvm.getelementptr %m[%msz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x0 = llvm.call @i2c_msg(%m, %c80, %c0, %c1, %b) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %x1 = llvm.call @i2c_msg(%m1, %c80, %c1, %n, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r = llvm.call @i2c_transfer(%m, %c2) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }

  // (7 a + 3) & 0xff
  func.func private @pat(%a: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c255 = arith.constant 255 : i64
    %x = arith.muli %a, %c7 : i64
    %y = arith.addi %x, %c3 : i64
    %r = arith.andi %y, %c255 : i64
    return %r : i64
  }

  // Index + 1 of the first byte of buf[0..n) differing from
  // pat((start + i) & 0xff), or 0.
  func.func private @mismatch(%buf: !llvm.ptr, %start: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v8 = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %v8 : i8 to i64
      %a0 = arith.addi %start, %i : i64
      %a = arith.andi %a0, %c255 : i64
      %w = func.call @pat(%a) : (i64) -> i64
      %diff = arith.cmpi ne, %v, %w : i64
      %first = arith.cmpi eq, %bad, %c0 : i64
      %hit = arith.andi %diff, %first : i1
      %i1 = arith.addi %i, %c1 : i64
      %nb = arith.select %hit, %i1, %bad : i64
      scf.yield %nb : i64
    }
    return %r : i64
  }

  func.func private @at24(%acc0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c80 = arith.constant 80 : i64
    %c81 = arith.constant 81 : i64
    %c256 = arith.constant 256 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %page = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    // Probes: 0x50 acknowledges, 0x51 has no target.
    %p0 = func.call @xfer1(%c80, %c0, %null, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
    %k1 = arith.constant 101 : i64
    %a1 = func.call @t_expect_eq(%acc0, %p0, %c1, %k1) : (i64, i64, i64, i64) -> i64
    %p1 = func.call @xfer1(%c81, %c0, %null, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
    %k2 = arith.constant 102 : i64
    %a2 = func.call @t_expect_eq(%a1, %p1, %eio, %k2) : (i64, i64, i64, i64) -> i64
    // 32 page writes of the pattern.
    %wr = scf.for %pg = %c0 to %c32 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %base = arith.muli %pg, %c8 : i64
      scf.for %j = %c0 to %c8 step %c1 : i64 {
        %a = arith.addi %base, %j : i64
        %v = func.call @pat(%a) : (i64) -> i64
        %v8 = arith.trunci %v : i64 to i8
        %q = llvm.getelementptr %page[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v8, %q : i8, !llvm.ptr
      }
      %r = func.call @ee_write(%base, %page, %c8) : (i64, !llvm.ptr, i64) -> i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %ne = arith.select %clean, %r, %e : i64
      scf.yield %ne : i64
    }
    %k3 = arith.constant 103 : i64
    %a3 = func.call @t_expect_eq(%a2, %wr, %c0, %k3) : (i64, i64, i64, i64) -> i64
    // Random read of the whole array.
    %r4 = func.call @ee_read(%c0, %buf, %c256) : (i64, !llvm.ptr, i64) -> i64
    %k4 = arith.constant 104 : i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %c2, %k4) : (i64, i64, i64, i64) -> i64
    %m5 = func.call @mismatch(%buf, %c0, %c256) : (!llvm.ptr, i64, i64) -> i64
    %k5 = arith.constant 105 : i64
    %a5 = func.call @t_expect_eq(%a4, %m5, %c0, %k5) : (i64, i64, i64, i64) -> i64
    // Sequential read across the end of the array, then a current-address
    // read continuing at 0x02.
    %cfe = arith.constant 254 : i64
    %r6 = func.call @ee_read(%cfe, %buf, %c4) : (i64, !llvm.ptr, i64) -> i64
    %k6 = arith.constant 106 : i64
    %a6 = func.call @t_expect_eq(%a5, %r6, %c2, %k6) : (i64, i64, i64, i64) -> i64
    %m7 = func.call @mismatch(%buf, %cfe, %c4) : (!llvm.ptr, i64, i64) -> i64
    %k7 = arith.constant 107 : i64
    %a7 = func.call @t_expect_eq(%a6, %m7, %c0, %k7) : (i64, i64, i64, i64) -> i64
    %r8 = func.call @xfer1(%c80, %c1, %buf, %c2) : (i64, i64, !llvm.ptr, i64) -> i64
    %k8 = arith.constant 108 : i64
    %a8 = func.call @t_expect_eq(%a7, %r8, %c1, %k8) : (i64, i64, i64, i64) -> i64
    %m9 = func.call @mismatch(%buf, %c2, %c2) : (!llvm.ptr, i64, i64) -> i64
    %k9 = arith.constant 109 : i64
    %a9 = func.call @t_expect_eq(%a8, %m9, %c0, %k9) : (i64, i64, i64, i64) -> i64
    // Page roll-over: 8 bytes a0..a7 written at 0x3c land at 0x3c..0x3f
    // and 0x38..0x3b.
    scf.for %j = %c0 to %c8 step %c1 : i64 {
      %base = arith.constant 160 : i64
      %v = arith.addi %base, %j : i64
      %v8 = arith.trunci %v : i64 to i8
      %q = llvm.getelementptr %page[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v8, %q : i8, !llvm.ptr
    }
    %c3c = arith.constant 60 : i64
    %r10 = func.call @ee_write(%c3c, %page, %c8) : (i64, !llvm.ptr, i64) -> i64
    %k10 = arith.constant 110 : i64
    %a10 = func.call @t_expect_eq(%a9, %r10, %c0, %k10) : (i64, i64, i64, i64) -> i64
    %c38 = arith.constant 56 : i64
    %r11 = func.call @ee_read(%c38, %buf, %c8) : (i64, !llvm.ptr, i64) -> i64
    %k11 = arith.constant 111 : i64
    %a11 = func.call @t_expect_eq(%a10, %r11, %c2, %k11) : (i64, i64, i64, i64) -> i64
    %got = llvm.load %buf {alignment = 1 : i64} : !llvm.ptr -> i64
    // a4 a5 a6 a7 a0 a1 a2 a3
    %want = arith.constant -6655579587920616028 : i64
    %k12 = arith.constant 112 : i64
    %a12 = func.call @t_expect_eq(%a11, %got, %want, %k12) : (i64, i64, i64, i64) -> i64
    // FAIL_NEXT: a NACKed probe of 0x51 fails the group, so its write of
    // 0x55 to 0x40 is not executed.
    %msz = layout.size @i2c_msg
    %mbytes = arith.muli %msz, %c2 : i64
    %ms = llvm.alloca %mbytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ms1 = llvm.getelementptr %ms[%msz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %wb = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %v5540 = arith.constant 21824 : i16
    llvm.store %v5540, %wb {alignment = 1 : i64} : i16, !llvm.ptr
    %x13 = llvm.call @i2c_msg(%ms, %c81, %c0, %c0, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %x14 = llvm.call @i2c_msg(%ms1, %c80, %c0, %c2, %wb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r13 = llvm.call @i2c_transfer(%ms, %c2) : (!llvm.ptr, i64) -> i64
    %k13 = arith.constant 113 : i64
    %a13 = func.call @t_expect_eq(%a12, %r13, %eio, %k13) : (i64, i64, i64, i64) -> i64
    %w14 = func.call @ready() : () -> i64
    %k14 = arith.constant 114 : i64
    %a14 = func.call @t_expect_eq(%a13, %w14, %c0, %k14) : (i64, i64, i64, i64) -> i64
    %c40 = arith.constant 64 : i64
    %r15 = func.call @ee_read(%c40, %buf, %c1) : (i64, !llvm.ptr, i64) -> i64
    %k15 = arith.constant 115 : i64
    %a15 = func.call @t_expect_eq(%a14, %r15, %c2, %k15) : (i64, i64, i64, i64) -> i64
    %m16 = func.call @mismatch(%buf, %c40, %c1) : (!llvm.ptr, i64, i64) -> i64
    %k16 = arith.constant 116 : i64
    %a16 = func.call @t_expect_eq(%a15, %m16, %c0, %k16) : (i64, i64, i64, i64) -> i64
    // Write data to 0x48 followed by a repeated START to the absent 0x51:
    // the write is aborted (no STOP after it), the group fails.
    %v2211 = arith.constant 2232648 : i32
    llvm.store %v2211, %wb {alignment = 1 : i64} : i32, !llvm.ptr
    %x17 = llvm.call @i2c_msg(%ms, %c80, %c0, %c3, %wb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %x18 = llvm.call @i2c_msg(%ms1, %c81, %c1, %c1, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r17 = llvm.call @i2c_transfer(%ms, %c2) : (!llvm.ptr, i64) -> i64
    %k17 = arith.constant 117 : i64
    %a17 = func.call @t_expect_eq(%a16, %r17, %eio, %k17) : (i64, i64, i64, i64) -> i64
    %w18 = func.call @ready() : () -> i64
    %k18 = arith.constant 118 : i64
    %a18 = func.call @t_expect_eq(%a17, %w18, %c0, %k18) : (i64, i64, i64, i64) -> i64
    %c48 = arith.constant 72 : i64
    %r19 = func.call @ee_read(%c48, %buf, %c2) : (i64, !llvm.ptr, i64) -> i64
    %k19 = arith.constant 119 : i64
    %a19 = func.call @t_expect_eq(%a18, %r19, %c2, %k19) : (i64, i64, i64, i64) -> i64
    %m20 = func.call @mismatch(%buf, %c48, %c2) : (!llvm.ptr, i64, i64) -> i64
    %k20 = arith.constant 120 : i64
    %a20 = func.call @t_expect_eq(%a19, %m20, %c0, %k20) : (i64, i64, i64, i64) -> i64
    return %a20 : i64
  }

  // With an adapter: the AT24C02 round trips above; otherwise "i2c: none".
  func.func @test_i2c_at24() -> i64 attributes {test.cases = "i2c"} {
    %c0 = arith.constant 0 : i64
    %p = llvm.call @i2c_present() : () -> i1
    %r = scf.if %p -> (i64) {
      %x = func.call @at24(%c0) : (i64) -> i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      scf.if %ok {
        %m = llvm.mlir.addressof @m_ok : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %x : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
