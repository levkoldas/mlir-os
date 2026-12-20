// Driver remove hooks on boot-attached devices (io/device.mlir
// device_remove; the devices QEMU cannot hot-plug cheaply: vhost-user
// backends, virtio-pmem, virtio-gpu; virtio-nsm, whose hot-unplug aborts
// QEMU).  Each test finds the case's device
// by its virtio id and:
//   uses it (one real request),
//   device_remove -> 0, the API answers -ENODEV, a second device_remove
//     -> -ENODEV (no longer bound),
//   device_probe -> 0 (the single-instance driver binds the same function
//     again: virtio_open resets and re-initialises it), a second
//     device_probe -> -EBUSY,
//   uses it again.
// The tests run before the cases' own device tests where the names sort
// so (test_reprobe_* < test_rtc_*, test_scmi_*, test_spi_*), which then
// run on the re-bound device; the backends' request counters the cases
// check are untouched (an i2c read of the AT24, an SPI flash status read
// on chip select 1, a GPIO direction read, an SCMI base version, a pmem
// FLUSH, an RTC clock read, an NSM DescribeNSM in the devices case).
// Extra steps:
//   fs (fs, fs-dax): data.bin is read through fs_read (with DAX through a
//     window mapping) before and after, compared with the host's pattern
//     (13 i + 7); with DAX the removal sent REMOVEMAPPING for the mapping
//     and after the re-probe DAX is up again and the read maps afresh.
//   rtc: an alarm an hour ahead is pending at the removal; its callback
//     never runs, rtc_set_alarm answers -ENODEV without a device, and the
//     re-bound device reports the alarm disabled (the probe's reset).
//   gpu (gpu-resize, after test_render_resize started the compositor):
//     the compositor survives the removal (its presents fail, it keeps
//     answering) and after the re-probe rebuilds its surfaces on the new
//     device: a later frame presents without error.
// Failures print "reprobe: BAD <device> step N got X".
module {
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @pci_virtio_type(!llvm.ptr) -> i64
  llvm.func @device_remove(!llvm.ptr) -> i64
  llvm.func @device_probe(!llvm.ptr) -> i64
  llvm.func @i2c_msg(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @i2c_transfer(!llvm.ptr, i64) -> i64
  llvm.func @gpio_get_direction(i64) -> i64
  llvm.func @gpio_lines() -> i64
  llvm.func @spi_head(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @spi_transfer(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @scmi_protocol_version(i64) -> i64
  llvm.func @pmem_size() -> i64
  llvm.func @pmem_flush() -> i64
  llvm.func @rtc_clocks() -> i64
  llvm.func @rtc_wall_clock() -> i64
  llvm.func @rtc_read(i64) -> i64
  llvm.func @rtc_wall_ns() -> i64
  llvm.func @rtc_set_alarm(i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @rtc_alarm_read(!llvm.ptr) -> i64
  llvm.func @fs_present() -> i1
  llvm.func @fs_lookup(i64, !llvm.ptr) -> i64
  llvm.func @fs_open(i64, i64) -> i64
  llvm.func @fs_read(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @fs_release(i64, i64) -> i64
  llvm.func @fs_forget(i64, i64)
  llvm.func @fs_dax_slots() -> i64
  llvm.func @fs_stat(i64) -> i64
  llvm.func @gpu_available() -> i1
  llvm.func @vnsm_describe_nsm(!llvm.ptr, i64) -> i64
  llvm.func @vnsm_call(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_display(i64, !llvm.ptr) -> i64
  llvm.func @compositor_stats(!llvm.ptr) -> i64
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_hide(!llvm.ptr) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.func @t_skip(!llvm.ptr) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @m_bad("reprobe: BAD \00")
  llvm.mlir.global internal constant @m_step(" step \00")
  llvm.mlir.global internal constant @m_got(" got \00")
  llvm.mlir.global internal constant @m_ok("reprobe: \00")
  llvm.mlir.global internal constant @m_okend(" removed and bound again\0A\00")
  llvm.mlir.global internal constant @m_none("no such device in this case\00")
  llvm.mlir.global internal constant @m_nocomp("compositor not running\00")
  llvm.mlir.global internal constant @n_i2c("i2c\00")
  llvm.mlir.global internal constant @n_gpio("gpio\00")
  llvm.mlir.global internal constant @n_spi("spi\00")
  llvm.mlir.global internal constant @n_scmi("scmi\00")
  llvm.mlir.global internal constant @n_pmem("pmem\00")
  llvm.mlir.global internal constant @n_rtc("rtc\00")
  llvm.mlir.global internal constant @n_fs("fs\00")
  llvm.mlir.global internal constant @n_gpu("gpu\00")
  llvm.mlir.global internal constant @n_nsm("nsm\00")
  llvm.mlir.global internal constant @n_data("data.bin\00")
  // Set by the rtc alarm callback (must stay 0).
  llvm.mlir.global internal @alarm_ran(0 : i64) {alignment = 8 : i64} : i64

  func.func private @report(%name: !llvm.ptr, %step: i64, %got: i64) {
    %nl = arith.constant 10 : i8
    %m = llvm.mlir.addressof @m_bad : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %s = llvm.mlir.addressof @m_step : !llvm.ptr
    llvm.call @puts(%s) : (!llvm.ptr) -> ()
    llvm.call @putu64(%step) : (i64) -> ()
    %g = llvm.mlir.addressof @m_got : !llvm.ptr
    llvm.call @puts(%g) : (!llvm.ptr) -> ()
    llvm.call @puthex(%got) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // First failing step wins (t_expect_eq); a new failure is reported.
  func.func private @eq(%acc: i64, %name: !llvm.ptr, %step: i64, %got: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @t_expect_eq(%acc, %got, %want, %step) : (i64, i64, i64, i64) -> i64
    %clean = arith.cmpi eq, %acc, %c0 : i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    %fresh = arith.andi %clean, %bad : i1
    scf.if %fresh {
      func.call @report(%name, %step, %got) : (!llvm.ptr, i64, i64) -> ()
    }
    return %r : i64
  }

  func.func private @truth(%acc: i64, %name: !llvm.ptr, %step: i64, %ok: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = arith.extui %ok : i1 to i64
    %r = func.call @eq(%acc, %name, %step, %v, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }

  // The first PCI function of virtio type t, null when there is none.
  func.func private @find(%t: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @pci_dev_count() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %ty = llvm.call @pci_virtio_type(%d) : (!llvm.ptr) -> i64
      %hit = arith.cmpi eq, %ty, %t : i64
      %none = llvm.icmp "eq" %acc, %null : !llvm.ptr
      %take = arith.andi %hit, %none : i1
      %x = llvm.select %take, %d, %acc : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Steps step, step + 1: device_remove -> 0, again -> -ENODEV.
  func.func private @remove(%acc: i64, %name: !llvm.ptr, %step: i64, %pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %r0 = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
    %a0 = func.call @eq(%acc, %name, %step, %r0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %r1 = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
    %s1 = arith.addi %step, %c1 : i64
    %a1 = func.call @eq(%a0, %name, %s1, %r1, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    return %a1 : i64
  }

  // Steps step, step + 1: device_probe -> 0, again -> -EBUSY.
  func.func private @probe(%acc: i64, %name: !llvm.ptr, %step: i64, %pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %r0 = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
    %a0 = func.call @eq(%acc, %name, %step, %r0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %r1 = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
    %s1 = arith.addi %step, %c1 : i64
    %a1 = func.call @eq(%a0, %name, %s1, %r1, %ebusy) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    return %a1 : i64
  }

  // "reprobe: <name> removed and bound again" when acc is 0; acc.
  func.func private @done(%acc: i64, %name: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi eq, %acc, %c0 : i64
    scf.if %ok {
      %m = llvm.mlir.addressof @m_ok : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @puts(%name) : (!llvm.ptr) -> ()
      %e = llvm.mlir.addressof @m_okend : !llvm.ptr
      llvm.call @puts(%e) : (!llvm.ptr) -> ()
    }
    return %acc : i64
  }

  func.func private @skip() -> i64 {
    %m = llvm.mlir.addressof @m_none : !llvm.ptr
    %r = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    return %r : i64
  }

  //===-- i2c ------------------------------------------------------------===//

  // One 1-byte read from the AT24 at 0x50: messages completed.
  func.func private @i2c_use() -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %addr = arith.constant 80 : i64
    %msg = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %l = llvm.call @i2c_msg(%msg, %addr, %c1, %c1, %buf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %r = llvm.call @i2c_transfer(%msg, %c1) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_reprobe_i2c() -> i64 attributes {test.cases = "i2c"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %t = arith.constant 34 : i64
    %name = llvm.mlir.addressof @n_i2c : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%t) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^go
  ^skip:
    %s = func.call @skip() : () -> i64
    return %s : i64
  ^go:
    %u0 = func.call @i2c_use() : () -> i64
    %a1 = func.call @eq(%c0, %name, %c1, %u0, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s2 = arith.constant 2 : i64
    %a3 = func.call @remove(%a1, %name, %s2, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %u1 = func.call @i2c_use() : () -> i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @eq(%a3, %name, %s4, %u1, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s5 = arith.constant 5 : i64
    %a6 = func.call @probe(%a4, %name, %s5, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %u2 = func.call @i2c_use() : () -> i64
    %s7 = arith.constant 7 : i64
    %a7 = func.call @eq(%a6, %name, %s7, %u2, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %r = func.call @done(%a7, %name) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- gpio -----------------------------------------------------------===//

  func.func @test_reprobe_gpio() -> i64 attributes {test.cases = "gpio"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %t = arith.constant 41 : i64
    %name = llvm.mlir.addressof @n_gpio : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%t) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^go
  ^skip:
    %s = func.call @skip() : () -> i64
    return %s : i64
  ^go:
    %n0 = llvm.call @gpio_lines() : () -> i64
    %d0 = llvm.call @gpio_get_direction(%c0) : (i64) -> i64
    %ok0 = arith.cmpi sge, %d0, %c0 : i64
    %a1 = func.call @truth(%c0, %name, %c1, %ok0) : (i64, !llvm.ptr, i64, i1) -> i64
    %s2 = arith.constant 2 : i64
    %a3 = func.call @remove(%a1, %name, %s2, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %d1 = llvm.call @gpio_get_direction(%c0) : (i64) -> i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @eq(%a3, %name, %s4, %d1, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s5 = arith.constant 5 : i64
    %a6 = func.call @probe(%a4, %name, %s5, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %n1 = llvm.call @gpio_lines() : () -> i64
    %s7 = arith.constant 7 : i64
    %a7 = func.call @eq(%a6, %name, %s7, %n1, %n0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %d2 = llvm.call @gpio_get_direction(%c0) : (i64) -> i64
    %s8 = arith.constant 8 : i64
    %a8 = func.call @eq(%a7, %name, %s8, %d2, %d0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %r = func.call @done(%a8, %name) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- spi ------------------------------------------------------------===//

  // Read Status Register-1 of the flash on chip select 1: 0 or the error.
  func.func private @spi_use() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %mhz = arith.constant 1000000 : i64
    %head = llvm.alloca %c64 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tx = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %rx = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %rdsr = arith.constant 5 : i8
    %z = arith.constant 0 : i8
    llvm.store %rdsr, %tx : i8, !llvm.ptr
    %t1 = llvm.getelementptr %tx[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %z, %t1 : i8, !llvm.ptr
    %h = llvm.call @spi_head(%head, %c1, %c8, %c0, %mhz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r = llvm.call @spi_transfer(%head, %tx, %rx, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_reprobe_spi() -> i64 attributes {test.cases = "spi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %t = arith.constant 45 : i64
    %name = llvm.mlir.addressof @n_spi : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%t) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^go
  ^skip:
    %s = func.call @skip() : () -> i64
    return %s : i64
  ^go:
    %u0 = func.call @spi_use() : () -> i64
    %a1 = func.call @eq(%c0, %name, %c1, %u0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s2 = arith.constant 2 : i64
    %a3 = func.call @remove(%a1, %name, %s2, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %u1 = func.call @spi_use() : () -> i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @eq(%a3, %name, %s4, %u1, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s5 = arith.constant 5 : i64
    %a6 = func.call @probe(%a4, %name, %s5, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %u2 = func.call @spi_use() : () -> i64
    %s7 = arith.constant 7 : i64
    %a7 = func.call @eq(%a6, %name, %s7, %u2, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %r = func.call @done(%a7, %name) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- scmi -----------------------------------------------------------===//

  func.func @test_reprobe_scmi() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %base = arith.constant 16 : i64
    %enodev = arith.constant -19 : i64
    %t = arith.constant 32 : i64
    %name = llvm.mlir.addressof @n_scmi : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%t) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^go
  ^skip:
    %s = func.call @skip() : () -> i64
    return %s : i64
  ^go:
    %v0 = llvm.call @scmi_protocol_version(%base) : (i64) -> i64
    %ok0 = arith.cmpi sgt, %v0, %c0 : i64
    %a1 = func.call @truth(%c0, %name, %c1, %ok0) : (i64, !llvm.ptr, i64, i1) -> i64
    %s2 = arith.constant 2 : i64
    %a3 = func.call @remove(%a1, %name, %s2, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v1 = llvm.call @scmi_protocol_version(%base) : (i64) -> i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @eq(%a3, %name, %s4, %v1, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s5 = arith.constant 5 : i64
    %a6 = func.call @probe(%a4, %name, %s5, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v2 = llvm.call @scmi_protocol_version(%base) : (i64) -> i64
    %s7 = arith.constant 7 : i64
    %a7 = func.call @eq(%a6, %name, %s7, %v2, %v0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %r = func.call @done(%a7, %name) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- pmem -----------------------------------------------------------===//

  func.func @test_reprobe_pmem() -> i64 attributes {test.cases = "pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %t = arith.constant 27 : i64
    %name = llvm.mlir.addressof @n_pmem : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%t) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^go
  ^skip:
    %s = func.call @skip() : () -> i64
    return %s : i64
  ^go:
    %z0 = llvm.call @pmem_size() : () -> i64
    %f0 = llvm.call @pmem_flush() : () -> i64
    %a1 = func.call @eq(%c0, %name, %c1, %f0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s2 = arith.constant 2 : i64
    %a3 = func.call @remove(%a1, %name, %s2, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %f1 = llvm.call @pmem_flush() : () -> i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @eq(%a3, %name, %s4, %f1, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %z1 = llvm.call @pmem_size() : () -> i64
    %s5 = arith.constant 5 : i64
    %a5 = func.call @eq(%a4, %name, %s5, %z1, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s6 = arith.constant 6 : i64
    %a7 = func.call @probe(%a5, %name, %s6, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %z2 = llvm.call @pmem_size() : () -> i64
    %s8 = arith.constant 8 : i64
    %a8 = func.call @eq(%a7, %name, %s8, %z2, %z0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %f2 = llvm.call @pmem_flush() : () -> i64
    %s9 = arith.constant 9 : i64
    %a9 = func.call @eq(%a8, %name, %s9, %f2, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %r = func.call @done(%a9, %name) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- rtc ------------------------------------------------------------===//

  func.func private @alarm_cb(%ctx: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @alarm_ran : !llvm.ptr
    llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // A read of the wall clock's device clock: ns, or the error.
  func.func private @rtc_use() -> i64 {
    %c0 = arith.constant 0 : i64
    %id = llvm.call @rtc_wall_clock() : () -> i64
    %r = llvm.call @rtc_read(%id) : (i64) -> i64
    return %r : i64
  }

  func.func @test_reprobe_rtc() -> i64 attributes {test.cases = "rtc"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %hour = arith.constant 3600000000000 : i64
    %t = arith.constant 17 : i64
    %name = llvm.mlir.addressof @n_rtc : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%t) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^go
  ^skip:
    %s = func.call @skip() : () -> i64
    return %s : i64
  ^go:
    %u0 = func.call @rtc_use() : () -> i64
    %ok0 = arith.cmpi sgt, %u0, %c0 : i64
    %a1 = func.call @truth(%c0, %name, %c1, %ok0) : (i64, !llvm.ptr, i64, i1) -> i64
    // An alarm pending at the removal.
    %w0 = llvm.call @rtc_wall_ns() : () -> i64
    %when = arith.addi %w0, %hour : i64
    %cb = work.fn_addr @alarm_cb
    %al = llvm.call @rtc_set_alarm(%when, %cb, %null) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %s2 = arith.constant 2 : i64
    %a2 = func.call @eq(%a1, %name, %s2, %al, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s3 = arith.constant 3 : i64
    %a4 = func.call @remove(%a2, %name, %s3, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %u1 = func.call @rtc_use() : () -> i64
    %s5 = arith.constant 5 : i64
    %a5 = func.call @eq(%a4, %name, %s5, %u1, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %nc = llvm.call @rtc_clocks() : () -> i64
    %s6 = arith.constant 6 : i64
    %a6 = func.call @eq(%a5, %name, %s6, %nc, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %al2 = llvm.call @rtc_set_alarm(%when, %cb, %null) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %s7 = arith.constant 7 : i64
    %a7 = func.call @eq(%a6, %name, %s7, %al2, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    // The wall clock keeps running on the monotonic clock.
    %w1 = llvm.call @rtc_wall_ns() : () -> i64
    %runs = arith.cmpi sge, %w1, %w0 : i64
    %s8 = arith.constant 8 : i64
    %a8 = func.call @truth(%a7, %name, %s8, %runs) : (i64, !llvm.ptr, i64, i1) -> i64
    %s9 = arith.constant 9 : i64
    %a10 = func.call @probe(%a8, %name, %s9, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %u2 = func.call @rtc_use() : () -> i64
    %ok2 = arith.cmpi sgt, %u2, %c0 : i64
    %s11 = arith.constant 11 : i64
    %a11 = func.call @truth(%a10, %name, %s11, %ok2) : (i64, !llvm.ptr, i64, i1) -> i64
    // The probe disabled the device's alarm; the dropped callback never ran.
    %c2 = arith.constant 2 : i64
    %out = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ar = llvm.call @rtc_alarm_read(%out) : (!llvm.ptr) -> i64
    %s12 = arith.constant 12 : i64
    %a12 = func.call @eq(%a11, %name, %s12, %ar, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %en = llvm.load %o1 : !llvm.ptr -> i64
    %s13 = arith.constant 13 : i64
    %a13 = func.call @eq(%a12, %name, %s13, %en, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %g = llvm.mlir.addressof @alarm_ran : !llvm.ptr
    %ran = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %s14 = arith.constant 14 : i64
    %a14 = func.call @eq(%a13, %name, %s14, %ran, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %r = func.call @done(%a14, %name) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- fs -------------------------------------------------------------===//

  // Reads 4 KiB of data.bin at 0 and compares them with the host's
  // pattern (13 i + 7): 1 when they match, 0 when not, or the error.
  func.func private @fs_use() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c4096 = arith.constant 4096 : i64
    %root = arith.constant 1 : i64
    %n = llvm.mlir.addressof @n_data : !llvm.ptr
    %node = llvm.call @fs_lookup(%root, %n) : (i64, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %node, %c0 : i64
    cf.cond_br %bad, ^out(%node : i64), ^open
  ^open:
    %fh = llvm.call @fs_open(%node, %c0) : (i64, i64) -> i64
    %fbad = arith.cmpi slt, %fh, %c0 : i64
    cf.cond_br %fbad, ^forget(%fh : i64), ^read
  ^read:
    %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %got = llvm.call @fs_read(%node, %fh, %c0, %buf, %c4096) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    %same = scf.for %i = %c0 to %c4096 step %c1 iter_args(%ok = %c1) -> (i64) : i64 {
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %m = arith.muli %i, %c13 : i64
      %v = arith.addi %m, %c7 : i64
      %v8 = arith.trunci %v : i64 to i8
      %eq = arith.cmpi eq, %b, %v8 : i8
      %e = arith.extui %eq : i1 to i64
      %ok1 = arith.andi %ok, %e : i64
      scf.yield %ok1 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %rl = llvm.call @fs_release(%node, %fh) : (i64, i64) -> i64
    %full = arith.cmpi eq, %got, %c4096 : i64
    %rerr = arith.cmpi slt, %got, %c0 : i64
    %v0 = arith.select %full, %same, %c0 : i64
    %v1 = arith.select %rerr, %got, %v0 : i64
    cf.br ^forget(%v1 : i64)
  ^forget(%res: i64):
    llvm.call @fs_forget(%node, %c1) : (i64, i64) -> ()
    cf.br ^out(%res : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @test_reprobe_fs() -> i64 attributes {test.cases = "fs,fs-dax"} {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %t = arith.constant 26 : i64
    %name = llvm.mlir.addressof @n_fs : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%t) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^go
  ^skip:
    %s = func.call @skip() : () -> i64
    return %s : i64
  ^go:
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %slots0 = llvm.call @fs_dax_slots() : () -> i64
    %dax = arith.cmpi ne, %slots0, %c0 : i64
    %u0 = func.call @fs_use() : () -> i64
    %a1 = func.call @eq(%c0, %name, %c1, %u0, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %rm0 = llvm.call @fs_stat(%c4) : (i64) -> i64
    %s2 = arith.constant 2 : i64
    %a3a = func.call @remove(%a1, %name, %s2, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    // With DAX the removal dropped the read's window mapping
    // (REMOVEMAPPING before the close).
    %rm1 = llvm.call @fs_stat(%c4) : (i64) -> i64
    %dropped = arith.cmpi ugt, %rm1, %rm0 : i64
    %nodax = arith.xori %dax, %true : i1
    %okrm = arith.ori %nodax, %dropped : i1
    %s11 = arith.constant 11 : i64
    %a3 = func.call @truth(%a3a, %name, %s11, %okrm) : (i64, !llvm.ptr, i64, i1) -> i64
    %pres = llvm.call @fs_present() : () -> i1
    %v = arith.extui %pres : i1 to i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @eq(%a3, %name, %s4, %v, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %u1 = func.call @fs_use() : () -> i64
    %s5 = arith.constant 5 : i64
    %a5 = func.call @eq(%a4, %name, %s5, %u1, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %ds = llvm.call @fs_dax_slots() : () -> i64
    %s6 = arith.constant 6 : i64
    %a6 = func.call @eq(%a5, %name, %s6, %ds, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s7 = arith.constant 7 : i64
    %a8 = func.call @probe(%a6, %name, %s7, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %slots1 = llvm.call @fs_dax_slots() : () -> i64
    %s9 = arith.constant 9 : i64
    %a9 = func.call @eq(%a8, %name, %s9, %slots1, %slots0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %su0 = llvm.call @fs_stat(%c3) : (i64) -> i64
    %u2 = func.call @fs_use() : () -> i64
    %s10 = arith.constant 10 : i64
    %a10 = func.call @eq(%a9, %name, %s10, %u2, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    // With DAX the read after the re-probe went through a new mapping.
    %su1 = llvm.call @fs_stat(%c3) : (i64) -> i64
    %mapped = arith.cmpi ugt, %su1, %su0 : i64
    %okmap = arith.ori %nodax, %mapped : i1
    %s12 = arith.constant 12 : i64
    %a12 = func.call @truth(%a10, %name, %s12, %okmap) : (i64, !llvm.ptr, i64, i1) -> i64
    %r = func.call @done(%a12, %name) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- nsm ------------------------------------------------------------===//

  // DescribeNSM: the response length or the error.
  func.func private @nsm_use() -> i64 {
    %c64 = arith.constant 64 : i64
    %cap = arith.constant 12288 : i64
    %req = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %resp = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %n = llvm.call @vnsm_describe_nsm(%req, %c64) : (!llvm.ptr, i64) -> i64
    %r = llvm.call @vnsm_call(%req, %n, %resp, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_reprobe_nsm() -> i64 attributes {test.cases = "devices"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %t = arith.constant 33 : i64
    %name = llvm.mlir.addressof @n_nsm : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%t) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^go
  ^skip:
    %s = func.call @skip() : () -> i64
    return %s : i64
  ^go:
    %u0 = func.call @nsm_use() : () -> i64
    %ok0 = arith.cmpi sgt, %u0, %c0 : i64
    %a1 = func.call @truth(%c0, %name, %c1, %ok0) : (i64, !llvm.ptr, i64, i1) -> i64
    %s2 = arith.constant 2 : i64
    %a3 = func.call @remove(%a1, %name, %s2, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %u1 = func.call @nsm_use() : () -> i64
    %s4 = arith.constant 4 : i64
    %a4 = func.call @eq(%a3, %name, %s4, %u1, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %s5 = arith.constant 5 : i64
    %a6 = func.call @probe(%a4, %name, %s5, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %u2 = func.call @nsm_use() : () -> i64
    %ok2 = arith.cmpi sgt, %u2, %c0 : i64
    %s7 = arith.constant 7 : i64
    %a7 = func.call @truth(%a6, %name, %s7, %ok2) : (i64, !llvm.ptr, i64, i1) -> i64
    %r = func.call @done(%a7, %name) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- gpu ------------------------------------------------------------===//

  // Statistic k of the compositor (compositor_stats).
  func.func private @stat(%k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %st = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %r = llvm.call @compositor_stats(%st) : (!llvm.ptr) -> i64
    %p = llvm.getelementptr %st[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<6 x i64>
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // A 16 x 16 producer surface over scene sc (16 x 16, filled with its
  // background colour), committed and shown at (8, 8); null when it
  // cannot be made or shown.
  func.func private @rect_surface(%sc: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %full = arith.constant 255 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nosc = llvm.icmp "eq" %sc, %z : !llvm.ptr
    cf.cond_br %nosc, ^out(%z : !llvm.ptr), ^make
  ^make:
    %s = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %s, %z : !llvm.ptr
    cf.cond_br %ok, ^draw, ^out(%z : !llvm.ptr)
  ^draw:
    %m = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
    %nostyle1 = llvm.mlir.zero : !llvm.ptr
    %r = llvm.call @compositor_layer_show(%s, %c8, %c8, %c16, %c16, %c0, %full, %nostyle1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %shown = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %shown, ^out(%s : !llvm.ptr), ^drop
  ^drop:
    llvm.call @surf_release(%s) : (!llvm.ptr) -> ()
    cf.br ^out(%z : !llvm.ptr)
  ^out(%res: !llvm.ptr):
    return %res : !llvm.ptr
  }

  // Moves surface sf back and forth every 20 ms until a present after
  // `from` presents succeeded with status 0 (true), or 10 s passed.
  func.func private @await_present(%sf: !llvm.ptr, %from: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %false = arith.constant false
    %step = arith.constant 20000000 : i64
    %limit = arith.constant 10000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r:2 = scf.while (%k = %c0, %done = %false) : (i64, i1) -> (i64, i1) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %nd = arith.xori %done, %true : i1
      %go = arith.andi %left, %nd : i1
      scf.condition(%go) %k, %done : i64, i1
    } do {
    ^bb0(%k2: i64, %d2: i1):
      %x = arith.muli %k2, %c4 : i64
      %full = arith.constant 255 : i64
      %nostyle2 = llvm.mlir.zero : !llvm.ptr
      %e = llvm.call @compositor_layer_show(%sf, %x, %c8, %c16, %c16, %c0, %full, %nostyle2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      %c3 = arith.constant 3 : i64
      %c1 = arith.constant 1 : i64
      %n = func.call @stat(%c0) : (i64) -> i64
      %last = func.call @stat(%c4) : (i64) -> i64
      %more = arith.cmpi ugt, %n, %from : i64
      %clean = arith.cmpi eq, %last, %c0 : i64
      %ok = arith.andi %more, %clean : i1
      %k3 = arith.addi %k2, %c1 : i64
      %k4 = arith.andi %k3, %c3 : i64
      scf.yield %k4, %ok : i64, i1
    }
    return %r#1 : i1
  }

  func.func @test_reprobe_gpu() -> i64 attributes {test.cases = "gpu-resize", test.timeout_ms = 90000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %enodev = arith.constant -19 : i64
    %t = arith.constant 16 : i64
    %name = llvm.mlir.addressof @n_gpu : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%t) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^comp
  ^skip:
    %s = func.call @skip() : () -> i64
    return %s : i64
  ^comp:
    // test_render_resize started the compositor.
    %c6 = arith.constant 6 : i64
    %st = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %running = llvm.call @compositor_stats(%st) : (!llvm.ptr) -> i64
    %up = arith.cmpi eq, %running, %c0 : i64
    cf.cond_br %up, ^go, ^nocomp
  ^nocomp:
    %m = llvm.mlir.addressof @m_nocomp : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %color = arith.constant 4294901760 : i64
    %psc = llvm.call @scene_new(%c16, %c16, %c1, %color) : (i64, i64, i64, i64) -> !llvm.ptr
    %sf = func.call @rect_surface(%psc) : (!llvm.ptr) -> !llvm.ptr
    %idok = llvm.icmp "ne" %sf, %null : !llvm.ptr
    %a1 = func.call @truth(%c0, %name, %c1, %idok) : (i64, !llvm.ptr, i64, i1) -> i64
    %p0 = func.call @stat(%c0) : (i64) -> i64
    %f0 = func.call @await_present(%sf, %p0) : (!llvm.ptr, i64) -> i1
    %s2 = arith.constant 2 : i64
    %a2 = func.call @truth(%a1, %name, %s2, %f0) : (i64, !llvm.ptr, i64, i1) -> i64
    %s3 = arith.constant 3 : i64
    %a4 = func.call @remove(%a2, %name, %s3, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %av = llvm.call @gpu_available() : () -> i1
    %avv = arith.extui %av : i1 to i64
    %s5 = arith.constant 5 : i64
    %a5 = func.call @eq(%a4, %name, %s5, %avv, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %rect = llvm.alloca %c1 x !llvm.array<4 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %dd = llvm.call @gpu_display(%c0, %rect) : (i64, !llvm.ptr) -> i64
    %s6 = arith.constant 6 : i64
    %a6 = func.call @eq(%a5, %name, %s6, %dd, %enodev) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    // Without a GPU the compositor keeps running: edits are taken, frames
    // fail.
    %fails0 = func.call @stat(%c3) : (i64) -> i64
    %full = arith.constant 255 : i64
    %nostyle3 = llvm.mlir.zero : !llvm.ptr
    %e1 = llvm.call @compositor_layer_show(%sf, %c16, %c16, %c16, %c16, %c0, %full, %nostyle3) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %half = arith.constant 300000000 : i64
    %sl = llvm.call @sleep_ns(%half) : (i64) -> i1
    %alive = llvm.call @compositor_stats(%st) : (!llvm.ptr) -> i64
    %s7 = arith.constant 7 : i64
    %a7 = func.call @eq(%a6, %name, %s7, %alive, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %fails1 = func.call @stat(%c3) : (i64) -> i64
    %failed = arith.cmpi ugt, %fails1, %fails0 : i64
    %s8 = arith.constant 8 : i64
    %a8 = func.call @truth(%a7, %name, %s8, %failed) : (i64, !llvm.ptr, i64, i1) -> i64
    %s9 = arith.constant 9 : i64
    %a10 = func.call @probe(%a8, %name, %s9, %pci) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    // The compositor rebuilds on the re-bound GPU and presents again.
    %p1 = func.call @stat(%c0) : (i64) -> i64
    %f1 = func.call @await_present(%sf, %p1) : (!llvm.ptr, i64) -> i1
    %s11 = arith.constant 11 : i64
    %a11 = func.call @truth(%a10, %name, %s11, %f1) : (i64, !llvm.ptr, i64, i1) -> i64
    scf.if %idok {
      %hd = llvm.call @compositor_layer_hide(%sf) : (!llvm.ptr) -> i64
      llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    }
    %hassc = llvm.icmp "ne" %psc, %null : !llvm.ptr
    scf.if %hassc {
      llvm.call @scene_free(%psc) : (!llvm.ptr) -> ()
    }
    %r = func.call @done(%a11, %name) : (i64, !llvm.ptr) -> i64
    return %r : i64
  }
}
