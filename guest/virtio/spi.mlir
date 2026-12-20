// virtio-spi controller driver (device id 45; SPI controller device of the
// virtio specification after 1.2, layouts as in Linux
// include/uapi/linux/virtio_spi.h).  One request queue (0); no feature
// bits.  A transfer is one request:
//   struct spi_transfer_head (layout/spi.mlir @spi_transfer_head,
//     device-readable; mode CPHA 1, CPOL 2, CS_HIGH 4, LSB_FIRST 8,
//     LOOP 16)
//   tx_buf[len] device-readable, rx_buf[len] device-writable (either may
//   be absent), struct spi_transfer_result {u8 result} device-writable:
//   TRANS_OK 0, PARAM_ERR 1 -> -EINVAL, TRANS_ERR 2 -> -EIO.
// The configuration (struct virtio_spi_config, layout/spi.mlir
// @virtio_spi_config) is copied at probe, each field at its width;
// spi_head_check validates a head against such a copy (mode bits against
// mode_func_supported, bits_per_word against bits_per_word_mask where bit
// n-1 means n bits and 0 means any, the frequency against max_freq_hz
// unless that is 0 (no limit), each delay against its maximum where 0
// means the delay is not supported, tx/rx_nbits 0, 1, or 2/4/8 when the
// DUAL/QUAD/OCTAL bit is set).  spi_transfer leaves the head to the
// device, which must verify it (PARAM_ERR -> -EINVAL); callers check heads
// they build from untrusted settings with spi_head_check first.
// cs_change follows the device's message semantics: 1 on the
// last transfer of a message keeps the chip select asserted into the next
// one, as for Linux spi_transfer.cs_change.
//
//   spi_probe(pci) -> 0|err              bind the first controller
//                                        (device_init); -EBUSY for a second
//   spi_remove(pci) -> 0|-ENODEV         release the bound controller pci
//       (device_remove, io/device.mlir): closed, unpublished (later
//       transfers and spi_config answer -ENODEV / null), the transfers
//       inside drained (-EIO on the closed device), unbound so a later
//       controller binds; -ENODEV when pci is not the bound controller
//   spi_config() -> pointer to the configuration copy, null
//                   without a controller
//   spi_head(head, cs, bpw, mode, freq) -> head size   no delays,
//                   cs_change 0, single-wire tx/rx
//   spi_head_check(cfg, head) -> 0 | -EINVAL
//   spi_result(res) -> 0 | -EINVAL | -EIO
//   spi_transfer(head, tx, rx, len) -> 0|err   one request, waited for:
//                   -EINVAL for len 0, no buffers or len above 2^32 - 1
//                   (checked first) or when the device answers PARAM_ERR,
//                   -EIO for TRANS_ERR, -ENODEV without a controller
// Operator interface: the shell's `spi` command (apps/cmd_dev.mlir).
module {
  llvm.mlir.global internal @spi_claimed(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @spi_q() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // The bound device and the transfers inside spi_transfer
  // (io/drvusers.mlir).
  llvm.mlir.global internal @spi_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @spi_users(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_gone("spi: controller removed\0A\00")
  // @virtio_spi_config copy (32 bytes).
  llvm.mlir.global internal @spi_cfg(dense<0> : tensor<32xi8>) {alignment = 8 : i64} : !llvm.array<32 x i8>
  llvm.mlir.global internal constant @msg_ready("spi: controller ready, chip selects \00")
  llvm.mlir.global internal constant @msg_bad("spi: setup failed \00")
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read8(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  // v <= max, or max is 0 (no limit).
  func.func private @within(%v: i64, %max: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %nolimit = arith.cmpi eq, %max, %c0 : i64
    %le = arith.cmpi ule, %v, %max : i64
    %r = arith.ori %nolimit, %le : i1
    return %r : i1
  }
  // A lane count n is 0/1 or advertised in `sup` (DUAL 1, QUAD 2, OCTAL 4).
  func.func private @nbits_ok(%n: i64, %sup: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %single = arith.cmpi ule, %n, %c1 : i64
    %is2 = arith.cmpi eq, %n, %c2 : i64
    %is4 = arith.cmpi eq, %n, %c4 : i64
    %is8 = arith.cmpi eq, %n, %c8 : i64
    %s1 = arith.andi %sup, %c1 : i64
    %s2 = arith.andi %sup, %c2 : i64
    %s4 = arith.andi %sup, %c4 : i64
    %h1 = arith.cmpi ne, %s1, %c0 : i64
    %h2 = arith.cmpi ne, %s2, %c0 : i64
    %h4 = arith.cmpi ne, %s4, %c0 : i64
    %d = arith.andi %is2, %h1 : i1
    %q = arith.andi %is4, %h2 : i1
    %o = arith.andi %is8, %h4 : i1
    %a = arith.ori %single, %d : i1
    %b = arith.ori %a, %q : i1
    %r = arith.ori %b, %o : i1
    return %r : i1
  }

  func.func @spi_config() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @spi_q : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %q, %null : !llvm.ptr
    %g = llvm.mlir.addressof @spi_cfg : !llvm.ptr
    %r = llvm.select %has, %g, %null : i1, !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @spi_head(%head: !llvm.ptr, %cs: i64, %bpw: i64, %mode: i64, %freq: i64) -> i64 {
    %c32 = layout.size @spi_transfer_head
    %z = arith.constant 0 : i8
    %one = arith.constant 1 : i8
    "llvm.intr.memset"(%head, %z, %c32) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %cs8 = arith.trunci %cs : i64 to i8
    %bpw8 = arith.trunci %bpw : i64 to i8
    %mode32 = arith.trunci %mode : i64 to i32
    %freq32 = arith.trunci %freq : i64 to i32
    layout.store %cs8, %head, @spi_transfer_head::@chip_select_id : i8, !llvm.ptr
    layout.store %bpw8, %head, @spi_transfer_head::@bits_per_word : i8, !llvm.ptr
    layout.store %one, %head, @spi_transfer_head::@tx_nbits : i8, !llvm.ptr
    layout.store %one, %head, @spi_transfer_head::@rx_nbits : i8, !llvm.ptr
    layout.store %mode32, %head, @spi_transfer_head::@mode : i32, !llvm.ptr
    layout.store %freq32, %head, @spi_transfer_head::@freq : i32, !llvm.ptr
    return %c32 : i64
  }

  func.func @spi_head_check(%cfg: !llvm.ptr, %head: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %einval = arith.constant -22 : i64
    %t = arith.constant true
    %cs_8 = layout.load %head, @spi_transfer_head::@chip_select_id : !llvm.ptr -> i8
    %cs = arith.extui %cs_8 : i8 to i64
    %bpw_8 = layout.load %head, @spi_transfer_head::@bits_per_word : !llvm.ptr -> i8
    %bpw = arith.extui %bpw_8 : i8 to i64
    %csch_8 = layout.load %head, @spi_transfer_head::@cs_change : !llvm.ptr -> i8
    %csch = arith.extui %csch_8 : i8 to i64
    %txn_8 = layout.load %head, @spi_transfer_head::@tx_nbits : !llvm.ptr -> i8
    %txn = arith.extui %txn_8 : i8 to i64
    %rxn_8 = layout.load %head, @spi_transfer_head::@rx_nbits : !llvm.ptr -> i8
    %rxn = arith.extui %rxn_8 : i8 to i64
    %mode_32 = layout.load %head, @spi_transfer_head::@mode : !llvm.ptr -> i32
    %mode = arith.extui %mode_32 : i32 to i64
    %freq_32 = layout.load %head, @spi_transfer_head::@freq : !llvm.ptr -> i32
    %freq = arith.extui %freq_32 : i32 to i64
    %wd_32 = layout.load %head, @spi_transfer_head::@word_delay_ns : !llvm.ptr -> i32
    %wd = arith.extui %wd_32 : i32 to i64
    %su_32 = layout.load %head, @spi_transfer_head::@cs_setup_ns : !llvm.ptr -> i32
    %su = arith.extui %su_32 : i32 to i64
    %ho_32 = layout.load %head, @spi_transfer_head::@cs_delay_hold_ns : !llvm.ptr -> i32
    %ho = arith.extui %ho_32 : i32 to i64
    %in_32 = layout.load %head, @spi_transfer_head::@cs_change_delay_inactive_ns : !llvm.ptr -> i32
    %in = arith.extui %in_32 : i32 to i64
    %csmax_8 = layout.load %cfg, @virtio_spi_config::@cs_max_number : !llvm.ptr -> i8
    %csmax = arith.extui %csmax_8 : i8 to i64
    %chsup_8 = layout.load %cfg, @virtio_spi_config::@cs_change_supported : !llvm.ptr -> i8
    %chsup = arith.extui %chsup_8 : i8 to i64
    %txsup_8 = layout.load %cfg, @virtio_spi_config::@tx_nbits_supported : !llvm.ptr -> i8
    %txsup = arith.extui %txsup_8 : i8 to i64
    %rxsup_8 = layout.load %cfg, @virtio_spi_config::@rx_nbits_supported : !llvm.ptr -> i8
    %rxsup = arith.extui %rxsup_8 : i8 to i64
    %bpwm_32 = layout.load %cfg, @virtio_spi_config::@bits_per_word_mask : !llvm.ptr -> i32
    %bpwm = arith.extui %bpwm_32 : i32 to i64
    %mf_32 = layout.load %cfg, @virtio_spi_config::@mode_func_supported : !llvm.ptr -> i32
    %mf = arith.extui %mf_32 : i32 to i64
    %mfreq_32 = layout.load %cfg, @virtio_spi_config::@max_freq_hz : !llvm.ptr -> i32
    %mfreq = arith.extui %mfreq_32 : i32 to i64
    %mwd_32 = layout.load %cfg, @virtio_spi_config::@max_word_delay_ns : !llvm.ptr -> i32
    %mwd = arith.extui %mwd_32 : i32 to i64
    %msu_32 = layout.load %cfg, @virtio_spi_config::@max_cs_setup_ns : !llvm.ptr -> i32
    %msu = arith.extui %msu_32 : i32 to i64
    %mho_32 = layout.load %cfg, @virtio_spi_config::@max_cs_hold_ns : !llvm.ptr -> i32
    %mho = arith.extui %mho_32 : i32 to i64
    %min_32 = layout.load %cfg, @virtio_spi_config::@max_cs_inactive_ns : !llvm.ptr -> i32
    %min = arith.extui %min_32 : i32 to i64
    %ok_cs = arith.cmpi ult, %cs, %csmax : i64
    // bits_per_word: 1..32, bit (n-1) of the mask unless the mask is 0
    %bnz = arith.cmpi ne, %bpw, %c0 : i64
    %ble = arith.cmpi ule, %bpw, %c32 : i64
    %bm1 = arith.subi %bpw, %c1 : i64
    %bsel = arith.select %bnz, %bm1, %c0 : i64
    %bbit = arith.shli %c1, %bsel : i64
    %bhit = arith.andi %bpwm, %bbit : i64
    %binm = arith.cmpi ne, %bhit, %c0 : i64
    %bany = arith.cmpi eq, %bpwm, %c0 : i64
    %bm = arith.ori %binm, %bany : i1
    %b0 = arith.andi %bnz, %ble : i1
    %ok_bpw = arith.andi %b0, %bm : i1
    // cs_change needs cs_change_supported
    %chz = arith.cmpi eq, %csch, %c0 : i64
    %chs = arith.cmpi ne, %chsup, %c0 : i64
    %ok_ch = arith.ori %chz, %chs : i1
    %ok_tx = func.call @nbits_ok(%txn, %txsup) : (i64, i64) -> i1
    %ok_rx = func.call @nbits_ok(%rxn, %rxsup) : (i64, i64) -> i1
    // mode bits -> mode_func_supported: CPHA 1 needs CPHA_1 (bit 1), CPHA
    // 0 needs CPHA_0 (bit 0), CPOL 1/0 bits 3/2, CS_HIGH bit 4,
    // LSB_FIRST bit 5, LOOP bit 6.
    %m31 = arith.constant 31 : i64
    %mext = arith.andi %mode, %m31 : i64
    %mknown = arith.cmpi eq, %mext, %mode : i64
    %cpha = arith.andi %mode, %c1 : i64
    %cpol0 = arith.andi %mode, %c2 : i64
    %cpol = arith.shrui %cpol0, %c1 : i64
    %need_cpha = arith.shli %c1, %cpha : i64
    %cpolbit = arith.addi %cpol, %c2 : i64
    %need_cpol = arith.shli %c1, %cpolbit : i64
    %hi0 = arith.shrui %mode, %c2 : i64
    %hi = arith.shli %hi0, %c4 : i64
    %n0 = arith.ori %need_cpha, %need_cpol : i64
    %need = arith.ori %n0, %hi : i64
    %have = arith.andi %mf, %need : i64
    %mall = arith.cmpi eq, %have, %need : i64
    %ok_mode = arith.andi %mknown, %mall : i1
    %ok_f = func.call @within(%freq, %mfreq) : (i64, i64) -> i1
    // Delay maxima of 0 mean the delay is not supported: only 0 passes.
    %ok_wd = arith.cmpi ule, %wd, %mwd : i64
    %ok_su = arith.cmpi ule, %su, %msu : i64
    %ok_ho = arith.cmpi ule, %ho, %mho : i64
    %ok_in = arith.cmpi ule, %in, %min : i64
    %x0 = arith.andi %ok_cs, %ok_bpw : i1
    %x1 = arith.andi %x0, %ok_ch : i1
    %x2 = arith.andi %x1, %ok_tx : i1
    %x3 = arith.andi %x2, %ok_rx : i1
    %x4 = arith.andi %x3, %ok_mode : i1
    %x5 = arith.andi %x4, %ok_f : i1
    %x6 = arith.andi %x5, %ok_wd : i1
    %x7 = arith.andi %x6, %ok_su : i1
    %x8 = arith.andi %x7, %ok_ho : i1
    %x9 = arith.andi %x8, %ok_in : i1
    %r = arith.select %x9, %c0, %einval : i64
    return %r : i64
  }

  func.func @spi_result(%res: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %v8 = llvm.load %res : !llvm.ptr -> i8
    %v = arith.extui %v8 : i8 to i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %eio = arith.constant -5 : i64
    %ok = arith.cmpi eq, %v, %c0 : i64
    %param = arith.cmpi eq, %v, %c1 : i64
    %e = arith.select %param, %einval, %eio : i64
    %r = arith.select %ok, %c0, %e : i64
    return %r : i64
  }

  func.func @spi_transfer(%head: !llvm.ptr, %tx: !llvm.ptr, %rx: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c32 = layout.size @spi_transfer_head
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sgsz = layout.size @sg
    %sgb = arith.muli %c4, %sgsz : i64
    %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %res = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %hastx0 = llvm.icmp "ne" %tx, %null : !llvm.ptr
    %hasrx0 = llvm.icmp "ne" %rx, %null : !llvm.ptr
    %lnz = arith.cmpi ne, %len, %c0 : i64
    %hastx = arith.andi %hastx0, %lnz : i1
    %hasrx = arith.andi %hasrx0, %lnz : i1
    %anybuf = arith.ori %hastx, %hasrx : i1
    %u32 = arith.constant 4294967295 : i64
    %fits = arith.cmpi ule, %len, %u32 : i64
    %shape = arith.andi %anybuf, %fits : i1
    %gu = llvm.mlir.addressof @spi_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @spi_q : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %nocfg = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %shape -> (i64) {
      %rr = scf.if %nocfg -> (i64) {
        scf.yield %enodev : i64
      } else {
        func.call @sg_set(%sg, %c0, %head, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %ntx = arith.extui %hastx : i1 to i64
        scf.if %hastx {
          func.call @sg_set(%sg, %c1, %tx, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        }
        %nout = arith.addi %ntx, %c1 : i64
        %nrx = arith.extui %hasrx : i1 to i64
        scf.if %hasrx {
          func.call @sg_set(%sg, %nout, %rx, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        }
        %ri = arith.addi %nout, %nrx : i64
        func.call @sg_set(%sg, %ri, %res, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %nin = arith.addi %nrx, %c1 : i64
        %rxlen = arith.select %hasrx, %len, %c0 : i64
        %want = arith.addi %rxlen, %c1 : i64
        %unset = arith.constant -1 : i8
        llvm.store %unset, %res : i8, !llvm.ptr
        %tmo = arith.constant 1000000000 : i64
        %got = llvm.call @vq_call(%q, %sg, %nout, %nin, %tmo) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        %failed = arith.cmpi slt, %got, %c0 : i64
        %v = scf.if %failed -> (i64) {
          scf.yield %got : i64
        } else {
          // A failed transfer's rx data is not used (any used length); a
          // successful one must have filled rx and the result byte.
          %exact = arith.cmpi eq, %got, %want : i64
          %s = func.call @spi_result(%res) : (!llvm.ptr) -> i64
          %okres = arith.cmpi eq, %s, %c0 : i64
          %t = arith.constant true
          %short = arith.xori %exact, %t : i1
          %bad = arith.andi %okres, %short : i1
          %x = arith.select %bad, %eio, %s : i64
          scf.yield %x : i64
        }
        scf.yield %v : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @spi_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = layout.size @virtio_spi_config
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %gc = llvm.mlir.addressof @spi_claimed : !llvm.ptr
    %prev = llvm.atomicrmw xchg %gc, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %bound = arith.cmpi ne, %prev, %c0 : i64
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %o = llvm.call @virtio_open(%pci, %c0, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        // Each field read at its own width (virtio 1.2 §4.1.3.1: 8-bit
        // accesses for the four u8 fields, aligned 32-bit ones for the
        // le32 fields from bits_per_word_mask on).
        %g = llvm.mlir.addressof @spi_cfg : !llvm.ptr
        %w0 = layout.offset @virtio_spi_config::@bits_per_word_mask
        %c4 = arith.constant 4 : i64
        scf.for %i = %c0 to %w0 step %c1 : i64 {
          %b = llvm.call @virtio_cfg_read8(%dev, %i) : (!llvm.ptr, i64) -> i64
          %b8 = arith.trunci %b : i64 to i8
          %gi = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %b8, %gi : i8, !llvm.ptr
        }
        scf.for %i = %w0 to %c32 step %c4 : i64 {
          %w = llvm.call @virtio_cfg_read32(%dev, %i) : (!llvm.ptr, i64) -> i64
          %w32 = arith.trunci %w : i64 to i32
          %gi = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %w32, %gi {alignment = 4 : i64} : i32, !llvm.ptr
        }
        %q = llvm.call @vq_create(%dev, %c0, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
        %r3 = scf.if %qok -> (i64) {
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          scf.if %dok {
            %gd = llvm.mlir.addressof @spi_dev : !llvm.ptr
            llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %gq = llvm.mlir.addressof @spi_q : !llvm.ptr
            llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
            llvm.call @puts(%m) : (!llvm.ptr) -> ()
            %ncs8 = layout.load %g, @virtio_spi_config::@cs_max_number : !llvm.ptr -> i8
            %ncs = arith.extui %ncs8 : i8 to i64
            llvm.call @putu64(%ncs) : (i64) -> ()
            %nl = arith.constant 10 : i8
            llvm.call @putc(%nl) : (i8) -> ()
          }
          scf.yield %d : i64
        } else {
          scf.yield %enomem : i64
        }
        %closefail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %closefail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        // Unclaimed again: a later controller may bind.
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

  func.func @spi_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @spi_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gq = llvm.mlir.addressof @spi_q : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @spi_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gc = llvm.mlir.addressof @spi_claimed : !llvm.ptr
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
