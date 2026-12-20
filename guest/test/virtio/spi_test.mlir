// virtio-spi: transfer encoding, configuration checks, argument checks, and
// with a controller (verify case spi: QEMU vhost-user-spi-pci served by
// tools/vhost/spi_backend.py) real transfers: the device configuration,
// full-duplex MOSI->MISO loopback on chip select 0 (8- and 16-bit words,
// LSB first, half-duplex read), controller LOOP mode, and the W25Q80DV
// flash on chip select 1 (JEDEC ID in three word formats, status and write
// enable, sector erase, page program with page roll-over and AND
// semantics, reads in one transfer and across two transfers held together
// by cs_change, instructions ignored while busy), and heads the device
// refuses with PARAM_ERR -> -EINVAL.  The host checks the flash image:
// 0x1000..0x1007 = 38..3f, 0x10f8..0x10ff = 30..37, 0x1200 = 00, the rest
// erased.
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @spi_head(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @spi_head_check(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @spi_result(!llvm.ptr) -> i64
  llvm.func @spi_transfer(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @spi_config() -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @sleep_ns(i64) -> i1
  llvm.mlir.global internal constant @m_none("spi: none\0A\00")
  llvm.mlir.global internal constant @m_ok("spi: loopback and w25q80 ok\0A\00")
  llvm.mlir.global internal constant @cfg_dev("\02\01\00\00\80\80\00\00\6F\00\00\00\80\F0\FA\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @cfg_two_cs("\02\00\01\00\80\80\00\00\15\00\00\00\80\F0\FA\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @head_want("\01\08\00\01\01\00\00\00\03\00\00\00\40\42\0F\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")

  // spi_transfer_head: chip select 1, 8 bits, single-wire tx/rx,
  // CPHA|CPOL, 1 MHz, no delays.
  func.func @test_spi_head() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %hsz = layout.size @spi_transfer_head
    %mhz = arith.constant 1000000 : i64
    %head = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @spi_head(%head, %c1, %c8, %c3, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %n, %hsz, %c1) : (i64, i64, i64, i64) -> i64
    %w = llvm.mlir.addressof @head_want : !llvm.ptr
    %d = llvm.call @memcmp(%head, %w, %hsz) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %dx = arith.extsi %d : i32 to i64
    %a1 = func.call @t_expect_eq(%a0, %dx, %c0, %c2) : (i64, i64, i64, i64) -> i64
    return %a1 : i64
  }

  // Heads against a configuration with 2 chip selects, no cs_change, DUAL
  // tx only, 8/16-bit words, CPHA_0|CPOL_0|CS_HIGH, 50 MHz and no delay
  // support (maxima 0: a word delay of 5 ns is refused).
  func.func @test_spi_head_check() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %hsz = layout.size @spi_transfer_head
    %mhz = arith.constant 1000000 : i64
    %head = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cfg = llvm.mlir.addressof @cfg_two_cs : !llvm.ptr
    %h1 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r1 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %k1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %c0, %k1) : (i64, i64, i64, i64) -> i64
    %h2 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v2 = arith.constant 2 : i8
    layout.store %v2, %head, @spi_transfer_head::@chip_select_id : i8, !llvm.ptr
    %r2 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w2 = arith.constant -22 : i64
    %k2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %w2, %k2) : (i64, i64, i64, i64) -> i64
    %h3 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v3 = arith.constant 12 : i8
    layout.store %v3, %head, @spi_transfer_head::@bits_per_word : i8, !llvm.ptr
    %r3 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w3 = arith.constant -22 : i64
    %k3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %w3, %k3) : (i64, i64, i64, i64) -> i64
    %h4 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v4 = arith.constant 16 : i8
    layout.store %v4, %head, @spi_transfer_head::@bits_per_word : i8, !llvm.ptr
    %r4 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w4 = arith.constant 0 : i64
    %k4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %w4, %k4) : (i64, i64, i64, i64) -> i64
    %h5 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v5 = arith.constant 1 : i32
    layout.store %v5, %head, @spi_transfer_head::@mode : i32, !llvm.ptr
    %r5 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w5 = arith.constant -22 : i64
    %k5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %r5, %w5, %k5) : (i64, i64, i64, i64) -> i64
    %h6 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v6 = arith.constant 4 : i32
    layout.store %v6, %head, @spi_transfer_head::@mode : i32, !llvm.ptr
    %r6 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w6 = arith.constant 0 : i64
    %k6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %r6, %w6, %k6) : (i64, i64, i64, i64) -> i64
    %h7 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v7 = arith.constant 60000000 : i32
    layout.store %v7, %head, @spi_transfer_head::@freq : i32, !llvm.ptr
    %r7 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w7 = arith.constant -22 : i64
    %k7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %r7, %w7, %k7) : (i64, i64, i64, i64) -> i64
    %h8 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v8 = arith.constant 2 : i8
    layout.store %v8, %head, @spi_transfer_head::@tx_nbits : i8, !llvm.ptr
    %r8 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w8 = arith.constant 0 : i64
    %k8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %r8, %w8, %k8) : (i64, i64, i64, i64) -> i64
    %h9 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v9 = arith.constant 2 : i8
    layout.store %v9, %head, @spi_transfer_head::@rx_nbits : i8, !llvm.ptr
    %r9 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w9 = arith.constant -22 : i64
    %k9 = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %r9, %w9, %k9) : (i64, i64, i64, i64) -> i64
    %h10 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v10 = arith.constant 1 : i8
    layout.store %v10, %head, @spi_transfer_head::@cs_change : i8, !llvm.ptr
    %r10 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w10 = arith.constant -22 : i64
    %k10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %r10, %w10, %k10) : (i64, i64, i64, i64) -> i64
    %h11 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v11 = arith.constant 32 : i32
    layout.store %v11, %head, @spi_transfer_head::@mode : i32, !llvm.ptr
    %r11 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w11 = arith.constant -22 : i64
    %k11 = arith.constant 11 : i64
    %a11 = func.call @t_expect_eq(%a10, %r11, %w11, %k11) : (i64, i64, i64, i64) -> i64
    %h12 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v12 = arith.constant 0 : i8
    layout.store %v12, %head, @spi_transfer_head::@bits_per_word : i8, !llvm.ptr
    %r12 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w12 = arith.constant -22 : i64
    %k12 = arith.constant 12 : i64
    %a12 = func.call @t_expect_eq(%a11, %r12, %w12, %k12) : (i64, i64, i64, i64) -> i64
    %h13 = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v13 = arith.constant 5 : i32
    layout.store %v13, %head, @spi_transfer_head::@word_delay_ns : i32, !llvm.ptr
    %r13 = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %w13 = arith.constant -22 : i64
    %k13 = arith.constant 13 : i64
    %a13 = func.call @t_expect_eq(%a12, %r13, %w13, %k13) : (i64, i64, i64, i64) -> i64
    return %a13 : i64
  }

  func.func @test_spi_result() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %eio = arith.constant -5 : i64
    %res = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %v0 = arith.constant 0 : i8
    llvm.store %v0, %res : i8, !llvm.ptr
    %r0 = llvm.call @spi_result(%res) : (!llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %v1 = arith.constant 1 : i8
    llvm.store %v1, %res : i8, !llvm.ptr
    %r1 = llvm.call @spi_result(%res) : (!llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %v2 = arith.constant 2 : i8
    llvm.store %v2, %res : i8, !llvm.ptr
    %r2 = llvm.call @spi_result(%res) : (!llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %eio, %c3) : (i64, i64, i64, i64) -> i64
    return %a2 : i64
  }

  // A transfer moves at least one buffer; without a controller it fails
  // with -ENODEV.
  func.func @test_spi_transfer_args() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %hsz = layout.size @spi_transfer_head
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mhz = arith.constant 1000000 : i64
    %head = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %h = llvm.call @spi_head(%head, %c0, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r0 = llvm.call @spi_transfer(%head, %null, %null, %c4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %r1 = llvm.call @spi_transfer(%head, %buf, %buf, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %cfg = llvm.call @spi_config() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %cfg, %null : !llvm.ptr
    %a2 = scf.if %none -> (i64) {
      %r2 = llvm.call @spi_transfer(%head, %buf, %buf, %c4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c3 = arith.constant 3 : i64
      %x = func.call @t_expect_eq(%a1, %r2, %enodev, %c3) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %a1 : i64
    }
    return %a2 : i64
  }

  //===-- with a controller ---------------------------------------------===//

  // One transfer: chip select, word size, mode, cs_change, 1 MHz.
  func.func private @xfer(%cs: i64, %bpw: i64, %mode: i64, %csch: i64, %tx: !llvm.ptr, %rx: !llvm.ptr, %len: i64) -> i64 {
    %hsz = layout.size @spi_transfer_head
    %mhz = arith.constant 1000000 : i64
    %head = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %h = llvm.call @spi_head(%head, %cs, %bpw, %mode, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v = arith.trunci %csch : i64 to i8
    layout.store %v, %head, @spi_transfer_head::@cs_change : i8, !llvm.ptr
    %r = llvm.call @spi_transfer(%head, %tx, %rx, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Single-byte flash instruction (chip select 1, mode 0).
  func.func private @fl_op(%op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %v = arith.trunci %op : i64 to i8
    llvm.store %v, %b : i8, !llvm.ptr
    %r = func.call @xfer(%c1, %c8, %c0, %c0, %b, %null, %c1) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Read Status Register-1: the status byte or an error.
  func.func private @fl_rdsr() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %tx = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %rx = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %op = arith.constant 5 : i16
    llvm.store %op, %tx {alignment = 1 : i64} : i16, !llvm.ptr
    %r = func.call @xfer(%c1, %c8, %c0, %c0, %tx, %rx, %c2) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %p = llvm.getelementptr %rx[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %s8 = llvm.load %p : !llvm.ptr -> i8
    %s = arith.extui %s8 : i8 to i64
    %v = arith.select %ok, %s, %r : i64
    return %v : i64
  }

  // Polls the status until BUSY clears (100 us apart, at most 5000 times):
  // 0, -ETIMEDOUT or a transfer error.
  func.func private @fl_wait() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5000 = arith.constant 5000 : i64
    %pause = arith.constant 100000 : i64
    %etimedout = arith.constant -110 : i64
    %res:2 = scf.while (%i = %c0, %s = %c1) : (i64, i64) -> (i64, i64) {
      %ok = arith.cmpi sge, %s, %c0 : i64
      %b = arith.andi %s, %c1 : i64
      %busy = arith.cmpi ne, %b, %c0 : i64
      %more = arith.cmpi ult, %i, %c5000 : i64
      %x = arith.andi %ok, %busy : i1
      %go = arith.andi %x, %more : i1
      scf.condition(%go) %i, %s : i64, i64
    } do {
    ^bb0(%i2: i64, %s2: i64):
      %ns = func.call @fl_rdsr() : () -> i64
      %b = arith.andi %ns, %c1 : i64
      %busy = arith.cmpi ne, %b, %c0 : i64
      scf.if %busy {
        %z = llvm.call @sleep_ns(%pause) : (i64) -> i1
      }
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3, %ns : i64, i64
    }
    %err = arith.cmpi slt, %res#1, %c0 : i64
    %b = arith.andi %res#1, %c1 : i64
    %busy = arith.cmpi ne, %b, %c0 : i64
    %t = arith.select %busy, %etimedout, %c0 : i64
    %r = arith.select %err, %res#1, %t : i64
    return %r : i64
  }

  // buf[0..4) = op, 24-bit address (MSB first).
  func.func private @fl_addr(%buf: !llvm.ptr, %op: i64, %addr: i64) {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %o = arith.trunci %op : i64 to i8
    llvm.store %o, %buf : i8, !llvm.ptr
    %a2 = arith.shrui %addr, %c16 : i64
    %a1 = arith.shrui %addr, %c8 : i64
    %b2 = arith.trunci %a2 : i64 to i8
    %b1 = arith.trunci %a1 : i64 to i8
    %b0 = arith.trunci %addr : i64 to i8
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %p3 = llvm.getelementptr %buf[3] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %b2, %p1 : i8, !llvm.ptr
    llvm.store %b1, %p2 : i8, !llvm.ptr
    llvm.store %b0, %p3 : i8, !llvm.ptr
    return
  }

  // Read Data (0x03) of n <= 256 bytes as one full-duplex transfer.
  func.func private @fl_read(%addr: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c260 = arith.constant 260 : i64
    %tx = llvm.alloca %c260 x i8 : (i64) -> !llvm.ptr
    %rx = llvm.alloca %c260 x i8 : (i64) -> !llvm.ptr
    %len = arith.addi %n, %c4 : i64
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%tx, %z, %len) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    func.call @fl_addr(%tx, %c3, %addr) : (!llvm.ptr, i64, i64) -> ()
    %r = func.call @xfer(%c1, %c8, %c0, %c0, %tx, %rx, %len) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %d = llvm.getelementptr %rx[4] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%out, %d, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %r : i64
  }

  // First non-zero of a and b.
  func.func private @first(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = arith.cmpi eq, %a, %c0 : i64
    %r = arith.select %z, %b, %a : i64
    return %r : i64
  }

  // Write Enable, Page Program of n <= 256 bytes, wait.
  func.func private @fl_pp(%addr: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c260 = arith.constant 260 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tx = llvm.alloca %c260 x i8 : (i64) -> !llvm.ptr
    %w = func.call @fl_op(%c6) : (i64) -> i64
    func.call @fl_addr(%tx, %c2, %addr) : (!llvm.ptr, i64, i64) -> ()
    %d = llvm.getelementptr %tx[4] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%d, %data, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %len = arith.addi %n, %c4 : i64
    %r = func.call @xfer(%c1, %c8, %c0, %c0, %tx, %null, %len) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %b = func.call @fl_wait() : () -> i64
    %e0 = func.call @first(%w, %r) : (i64, i64) -> i64
    %e = func.call @first(%e0, %b) : (i64, i64) -> i64
    return %e : i64
  }

  // Write Enable, Sector Erase, wait.
  func.func private @fl_se(%addr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tx = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %w = func.call @fl_op(%c6) : (i64) -> i64
    func.call @fl_addr(%tx, %c32, %addr) : (!llvm.ptr, i64, i64) -> ()
    %r = func.call @xfer(%c1, %c8, %c0, %c0, %tx, %null, %c4) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %b = func.call @fl_wait() : () -> i64
    %e0 = func.call @first(%w, %r) : (i64, i64) -> i64
    %e = func.call @first(%e0, %b) : (i64, i64) -> i64
    return %e : i64
  }

  // A head the device refuses: chip select, word size, mode, then the
  // 8-bit (off before @mode) or 32-bit @spi_transfer_head field at byte
  // offset `off` set to v (off 0: none).
  // spi_head_check must give `local`; the transfer -EINVAL (PARAM_ERR).
  func.func private @param_err(%acc: i64, %step: i64, %cs: i64, %bpw: i64, %mode: i64, %off: i64, %v: i64, %len: i64, %local: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %hsz = layout.size @spi_transfer_head
    %c1000 = arith.constant 1000 : i64
    %einval = arith.constant -22 : i64
    %mhz = arith.constant 1000000 : i64
    %head = llvm.alloca %hsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tx = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    %rx = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    %h = llvm.call @spi_head(%head, %cs, %bpw, %mode, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %p = llvm.getelementptr %head[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %some = arith.cmpi ne, %off, %c0 : i64
    %omode = layout.offset @spi_transfer_head::@mode
    %narrow = arith.cmpi ult, %off, %omode : i64
    scf.if %some {
      scf.if %narrow {
        %b = arith.trunci %v : i64 to i8
        llvm.store %b, %p : i8, !llvm.ptr
      } else {
        %w = arith.trunci %v : i64 to i32
        llvm.store %w, %p {alignment = 1 : i64} : i32, !llvm.ptr
      }
    }
    %cfg = llvm.call @spi_config() : () -> !llvm.ptr
    %l = llvm.call @spi_head_check(%cfg, %head) : (!llvm.ptr, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%acc, %l, %local, %step) : (i64, i64, i64, i64) -> i64
    %r = llvm.call @spi_transfer(%head, %tx, %rx, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %s2 = arith.addi %step, %c1000 : i64
    %a1 = func.call @t_expect_eq(%a0, %r, %einval, %s2) : (i64, i64, i64, i64) -> i64
    return %a1 : i64
  }

  func.func private @spi_dev(%acc0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tx = llvm.alloca %c64 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %rx = llvm.alloca %c64 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // The device configuration.
    %cfg = llvm.call @spi_config() : () -> !llvm.ptr
    %want = llvm.mlir.addressof @cfg_dev : !llvm.ptr
    %cfgsz = layout.size @virtio_spi_config
    %d1 = llvm.call @memcmp(%cfg, %want, %cfgsz) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d1x = arith.extsi %d1 : i32 to i64
    %k1 = arith.constant 201 : i64
    %a1 = func.call @t_expect_eq(%acc0, %d1x, %c0, %k1) : (i64, i64, i64, i64) -> i64
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %m = arith.constant 13 : i64
      %v0 = arith.muli %i, %m : i64
      %v1 = arith.addi %v0, %c3 : i64
      %v = arith.trunci %v1 : i64 to i8
      %p = llvm.getelementptr %tx[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v, %p : i8, !llvm.ptr
    }
    // Chip select 0: full duplex, rx = tx.
    %r2 = func.call @xfer(%c0, %c8, %c0, %c0, %tx, %rx, %c64) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %k2 = arith.constant 202 : i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %c0, %k2) : (i64, i64, i64, i64) -> i64
    %d3 = llvm.call @memcmp(%tx, %rx, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d3x = arith.extsi %d3 : i32 to i64
    %k3 = arith.constant 203 : i64
    %a3 = func.call @t_expect_eq(%a2, %d3x, %c0, %k3) : (i64, i64, i64, i64) -> i64
    // 16-bit words, LSB first, mode 3.
    %m11 = arith.constant 11 : i64
    %r4 = func.call @xfer(%c0, %c16, %m11, %c0, %tx, %rx, %c32) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %k4 = arith.constant 204 : i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %c0, %k4) : (i64, i64, i64, i64) -> i64
    %d5 = llvm.call @memcmp(%tx, %rx, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d5x = arith.extsi %d5 : i32 to i64
    %k5 = arith.constant 205 : i64
    %a5 = func.call @t_expect_eq(%a4, %d5x, %c0, %k5) : (i64, i64, i64, i64) -> i64
    // Half-duplex read: the controller shifts out zeros.
    %aa = arith.constant -6148914691236517206 : i64
    llvm.store %aa, %buf : i64, !llvm.ptr
    %r6 = func.call @xfer(%c0, %c8, %c0, %c0, %null, %buf, %c8) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %k6 = arith.constant 206 : i64
    %a6 = func.call @t_expect_eq(%a5, %r6, %c0, %k6) : (i64, i64, i64, i64) -> i64
    %z7 = llvm.load %buf : !llvm.ptr -> i64
    %k7 = arith.constant 207 : i64
    %a7 = func.call @t_expect_eq(%a6, %z7, %c0, %k7) : (i64, i64, i64, i64) -> i64
    // LOOP mode on chip select 1 (first byte 0x10: no flash instruction).
    %tx1 = llvm.getelementptr %tx[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %loop = arith.constant 16 : i64
    %r8 = func.call @xfer(%c1, %c8, %loop, %c0, %tx1, %rx, %c16) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %k8 = arith.constant 208 : i64
    %a8 = func.call @t_expect_eq(%a7, %r8, %c0, %k8) : (i64, i64, i64, i64) -> i64
    %d9 = llvm.call @memcmp(%tx1, %rx, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d9x = arith.extsi %d9 : i32 to i64
    %k9 = arith.constant 209 : i64
    %a9 = func.call @t_expect_eq(%a8, %d9x, %c0, %k9) : (i64, i64, i64, i64) -> i64
    // JEDEC ID: 8-bit words, 16-bit words, LSB first.
    %rdid = arith.constant 159 : i32
    llvm.store %rdid, %buf {alignment = 1 : i64} : i32, !llvm.ptr
    %r10 = func.call @xfer(%c1, %c8, %c0, %c0, %buf, %rx, %c4) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %k10 = arith.constant 210 : i64
    %a10 = func.call @t_expect_eq(%a9, %r10, %c0, %k10) : (i64, i64, i64, i64) -> i64
    %id = llvm.load %rx {alignment = 1 : i64} : !llvm.ptr -> i32
    %idx = arith.extui %id : i32 to i64
    %wid = arith.constant 339800063 : i64
    %k11 = arith.constant 211 : i64
    %a11 = func.call @t_expect_eq(%a10, %idx, %wid, %k11) : (i64, i64, i64, i64) -> i64
    %rdid16 = arith.constant 40704 : i32
    llvm.store %rdid16, %buf {alignment = 1 : i64} : i32, !llvm.ptr
    %r12 = func.call @xfer(%c1, %c16, %c0, %c0, %buf, %rx, %c4) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %id16 = llvm.load %rx {alignment = 1 : i64} : !llvm.ptr -> i32
    %id16x = arith.extui %id16 : i32 to i64
    %e12 = func.call @first(%r12, %id16x) : (i64, i64) -> i64
    %wid16 = arith.constant 1075118063 : i64
    %k12 = arith.constant 212 : i64
    %a12 = func.call @t_expect_eq(%a11, %e12, %wid16, %k12) : (i64, i64, i64, i64) -> i64
    %rdidl = arith.constant 249 : i32
    llvm.store %rdidl, %buf {alignment = 1 : i64} : i32, !llvm.ptr
    %lsb = arith.constant 8 : i64
    %r14 = func.call @xfer(%c1, %c8, %lsb, %c0, %buf, %rx, %c4) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %idl = llvm.load %rx {alignment = 1 : i64} : !llvm.ptr -> i32
    %idlx = arith.extui %idl : i32 to i64
    %e14 = func.call @first(%r14, %idlx) : (i64, i64) -> i64
    %widl = arith.constant 671283199 : i64
    %k14 = arith.constant 214 : i64
    %a14 = func.call @t_expect_eq(%a12, %e14, %widl, %k14) : (i64, i64, i64, i64) -> i64
    // Status: WEL follows Write Enable / Write Disable.
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %s16 = func.call @fl_rdsr() : () -> i64
    %k16 = arith.constant 216 : i64
    %a16 = func.call @t_expect_eq(%a14, %s16, %c0, %k16) : (i64, i64, i64, i64) -> i64
    %w17 = func.call @fl_op(%c6) : (i64) -> i64
    %s17 = func.call @fl_rdsr() : () -> i64
    %k17 = arith.constant 217 : i64
    %a17 = func.call @t_expect_eq(%a16, %s17, %c2, %k17) : (i64, i64, i64, i64) -> i64
    %w18 = func.call @fl_op(%c4) : (i64) -> i64
    %s18 = func.call @fl_rdsr() : () -> i64
    %k18 = arith.constant 218 : i64
    %a18 = func.call @t_expect_eq(%a17, %s18, %c0, %k18) : (i64, i64, i64, i64) -> i64
    // Program 8 bytes at 0x1000, read back, erase the sector.
    %s1000 = arith.constant 4096 : i64
    %r19 = func.call @fl_pp(%s1000, %tx, %c8) : (i64, !llvm.ptr, i64) -> i64
    %k19 = arith.constant 219 : i64
    %a19 = func.call @t_expect_eq(%a18, %r19, %c0, %k19) : (i64, i64, i64, i64) -> i64
    %r20 = func.call @fl_read(%s1000, %buf, %c8) : (i64, !llvm.ptr, i64) -> i64
    %d20 = llvm.call @memcmp(%tx, %buf, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d20x = arith.extsi %d20 : i32 to i64
    %e20 = func.call @first(%r20, %d20x) : (i64, i64) -> i64
    %k20 = arith.constant 220 : i64
    %a20 = func.call @t_expect_eq(%a19, %e20, %c0, %k20) : (i64, i64, i64, i64) -> i64
    %r21 = func.call @fl_se(%s1000) : (i64) -> i64
    %k21 = arith.constant 221 : i64
    %a21 = func.call @t_expect_eq(%a20, %r21, %c0, %k21) : (i64, i64, i64, i64) -> i64
    %s22 = func.call @fl_rdsr() : () -> i64
    %k22 = arith.constant 222 : i64
    %a22 = func.call @t_expect_eq(%a21, %s22, %c0, %k22) : (i64, i64, i64, i64) -> i64
    %r23 = func.call @fl_read(%s1000, %buf, %c8) : (i64, !llvm.ptr, i64) -> i64
    %v23 = llvm.load %buf : !llvm.ptr -> i64
    %e23 = func.call @first(%r23, %v23) : (i64, i64) -> i64
    %ones = arith.constant -1 : i64
    %k23 = arith.constant 223 : i64
    %a23 = func.call @t_expect_eq(%a22, %e23, %ones, %k23) : (i64, i64, i64, i64) -> i64
    // 16 bytes 30..3f at 0x10f8: the last 8 roll over to 0x1000.
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %b0 = arith.constant 48 : i64
      %v = arith.addi %b0, %i : i64
      %v8 = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v8, %p : i8, !llvm.ptr
    }
    %s10f8 = arith.constant 4344 : i64
    %r24 = func.call @fl_pp(%s10f8, %buf, %c16) : (i64, !llvm.ptr, i64) -> i64
    %k24 = arith.constant 224 : i64
    %a24 = func.call @t_expect_eq(%a23, %r24, %c0, %k24) : (i64, i64, i64, i64) -> i64
    %lo = arith.constant 3978425819141910832 : i64
    %hi = arith.constant 4557147201846524216 : i64
    %r25 = func.call @fl_read(%s10f8, %rx, %c8) : (i64, !llvm.ptr, i64) -> i64
    %v25 = llvm.load %rx : !llvm.ptr -> i64
    %e25 = func.call @first(%r25, %v25) : (i64, i64) -> i64
    %k25 = arith.constant 225 : i64
    %a25 = func.call @t_expect_eq(%a24, %e25, %lo, %k25) : (i64, i64, i64, i64) -> i64
    %r26 = func.call @fl_read(%s1000, %rx, %c8) : (i64, !llvm.ptr, i64) -> i64
    %v26 = llvm.load %rx : !llvm.ptr -> i64
    %e26 = func.call @first(%r26, %v26) : (i64, i64) -> i64
    %k26 = arith.constant 226 : i64
    %a26 = func.call @t_expect_eq(%a25, %e26, %hi, %k26) : (i64, i64, i64, i64) -> i64
    // The same read as two transfers: the instruction with cs_change 1
    // keeps chip select asserted for the rx-only transfer.
    %rd1000 = arith.constant 1048579 : i32
    llvm.store %rd1000, %buf {alignment = 1 : i64} : i32, !llvm.ptr
    %r27 = func.call @xfer(%c1, %c8, %c0, %c1, %buf, %null, %c4) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %k27 = arith.constant 227 : i64
    %a27 = func.call @t_expect_eq(%a26, %r27, %c0, %k27) : (i64, i64, i64, i64) -> i64
    %r28 = func.call @xfer(%c1, %c8, %c0, %c0, %null, %rx, %c8) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %v28 = llvm.load %rx : !llvm.ptr -> i64
    %e28 = func.call @first(%r28, %v28) : (i64, i64) -> i64
    %k28 = arith.constant 228 : i64
    %a28 = func.call @t_expect_eq(%a27, %e28, %hi, %k28) : (i64, i64, i64, i64) -> i64
    // Page Program without Write Enable is not executed.
    %ppnw = arith.constant 1114114 : i64
    llvm.store %ppnw, %buf : i64, !llvm.ptr
    %r30 = func.call @xfer(%c1, %c8, %c0, %c0, %buf, %null, %c5) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %k30 = arith.constant 230 : i64
    %a30 = func.call @t_expect_eq(%a28, %r30, %c0, %k30) : (i64, i64, i64, i64) -> i64
    %s31 = func.call @fl_rdsr() : () -> i64
    %k31 = arith.constant 231 : i64
    %a31 = func.call @t_expect_eq(%a30, %s31, %c0, %k31) : (i64, i64, i64, i64) -> i64
    %s1100 = arith.constant 4352 : i64
    %r32 = func.call @fl_read(%s1100, %rx, %c1) : (i64, !llvm.ptr, i64) -> i64
    %v32b = llvm.load %rx : !llvm.ptr -> i8
    %v32 = arith.extui %v32b : i8 to i64
    %e32 = func.call @first(%r32, %v32) : (i64, i64) -> i64
    %ff = arith.constant 255 : i64
    %k32 = arith.constant 232 : i64
    %a32 = func.call @t_expect_eq(%a31, %e32, %ff, %k32) : (i64, i64, i64, i64) -> i64
    // Programming only clears bits: f0 then 0f leaves 00.
    %s1200 = arith.constant 4608 : i64
    %f0 = arith.constant -16 : i8
    llvm.store %f0, %buf : i8, !llvm.ptr
    %r33 = func.call @fl_pp(%s1200, %buf, %c1) : (i64, !llvm.ptr, i64) -> i64
    %k33 = arith.constant 233 : i64
    %a33 = func.call @t_expect_eq(%a32, %r33, %c0, %k33) : (i64, i64, i64, i64) -> i64
    %x0f = arith.constant 15 : i8
    llvm.store %x0f, %buf : i8, !llvm.ptr
    %r34 = func.call @fl_pp(%s1200, %buf, %c1) : (i64, !llvm.ptr, i64) -> i64
    %k34 = arith.constant 234 : i64
    %a34 = func.call @t_expect_eq(%a33, %r34, %c0, %k34) : (i64, i64, i64, i64) -> i64
    llvm.store %f0, %rx : i8, !llvm.ptr
    %r35 = func.call @fl_read(%s1200, %rx, %c1) : (i64, !llvm.ptr, i64) -> i64
    %v35b = llvm.load %rx : !llvm.ptr -> i8
    %v35 = arith.extui %v35b : i8 to i64
    %e35 = func.call @first(%r35, %v35) : (i64, i64) -> i64
    %k35 = arith.constant 235 : i64
    %a35 = func.call @t_expect_eq(%a34, %e35, %c0, %k35) : (i64, i64, i64, i64) -> i64
    // While a sector erase runs, Read JEDEC ID is ignored (MISO high).
    %w36 = func.call @fl_op(%c6) : (i64) -> i64
    %se2000 = arith.constant 2097184 : i32
    llvm.store %se2000, %buf {alignment = 1 : i64} : i32, !llvm.ptr
    %r36 = func.call @xfer(%c1, %c8, %c0, %c0, %buf, %null, %c4) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %e36 = func.call @first(%w36, %r36) : (i64, i64) -> i64
    %k36 = arith.constant 236 : i64
    %a36 = func.call @t_expect_eq(%a35, %e36, %c0, %k36) : (i64, i64, i64, i64) -> i64
    llvm.store %rdid, %buf {alignment = 1 : i64} : i32, !llvm.ptr
    %r37 = func.call @xfer(%c1, %c8, %c0, %c0, %buf, %rx, %c4) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %id37 = llvm.load %rx {alignment = 1 : i64} : !llvm.ptr -> i32
    %id37x = arith.extsi %id37 : i32 to i64
    %e37 = func.call @first(%r37, %id37x) : (i64, i64) -> i64
    %k37 = arith.constant 237 : i64
    %a37 = func.call @t_expect_eq(%a36, %e37, %ones, %k37) : (i64, i64, i64, i64) -> i64
    %r38 = func.call @fl_wait() : () -> i64
    %k38 = arith.constant 238 : i64
    %a38 = func.call @t_expect_eq(%a37, %r38, %c0, %k38) : (i64, i64, i64, i64) -> i64
    // PARAM_ERR: CS_HIGH (not in mode_func_supported), chip select 2,
    // DUAL tx, a length of 3 bytes in 16-bit words (head valid), 60 MHz,
    // a chip-select setup delay.
    %einval = arith.constant -22 : i64
    %k40 = arith.constant 240 : i64
    %a40 = func.call @param_err(%a38, %k40, %c0, %c8, %c4, %c0, %c0, %c4, %einval) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %k41 = arith.constant 241 : i64
    %a41 = func.call @param_err(%a40, %k41, %c2, %c8, %c0, %c0, %c0, %c4, %einval) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %k42 = arith.constant 242 : i64
    %otx = layout.offset @spi_transfer_head::@tx_nbits
    %a42 = func.call @param_err(%a41, %k42, %c0, %c8, %c0, %otx, %c2, %c4, %einval) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %k43 = arith.constant 243 : i64
    %a43 = func.call @param_err(%a42, %k43, %c0, %c16, %c0, %c0, %c0, %c3, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %ofreq = layout.offset @spi_transfer_head::@freq
    %f60 = arith.constant 60000000 : i64
    %k44 = arith.constant 244 : i64
    %a44 = func.call @param_err(%a43, %k44, %c0, %c8, %c0, %ofreq, %f60, %c4, %einval) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %osetup = layout.offset @spi_transfer_head::@cs_setup_ns
    %c10 = arith.constant 10 : i64
    %k45 = arith.constant 245 : i64
    %a45 = func.call @param_err(%a44, %k45, %c0, %c8, %c0, %osetup, %c10, %c4, %einval) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %a45 : i64
  }

  // With a controller: the round trips above; otherwise "spi: none".
  func.func @test_spi_device() -> i64 attributes {test.cases = "spi"} {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cfg = llvm.call @spi_config() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %cfg, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %x = func.call @spi_dev(%c0) : (i64) -> i64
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
