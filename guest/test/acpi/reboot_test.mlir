// Machine reset (acpi/acpi.mlir q35_reboot, the shell's `reboot`).
//
// test_acpi_reset_reg: QEMU Q35's FADT names system I/O port 0xCF9 as
// RESET_REG with a nonzero RESET_VALUE (0x0F).
// test_cmd_reboot_usage: an unknown method prints the usage (status 2)
// and does not reset.
// test_reboot_cycle (tools/cases/reboot.sh): a boot counter in CMOS NVRAM
// byte 0x48 (ports 0x70/0x71; QEMU's pc_cmos_init and SeaBIOS leave
// 0x40..0x5a unused, and the RTC's reset handler keeps the NVRAM) survives
// two resets: boot 1 (counter 0) runs `reboot` (the FADT register first),
// boot 2 `reboot cf9`, boot 3 finds 2, clears it and passes.  A `reboot`
// that returns fails the test.
module {
  llvm.func @acpi_reset_reg(!llvm.ptr) -> i1
  func.func private @t_sh_run(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @l_reboot("reboot\00")
  llvm.mlir.global internal constant @l_cf9("reboot cf9\00")
  llvm.mlir.global internal constant @l_bad("reboot nope\00")

  func.func @test_acpi_reset_reg() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cf9 = arith.constant 3321 : i64
    %r = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %has = llvm.call @acpi_reset_reg(%r) : (!llvm.ptr) -> i1
    %e1 = func.call @t_expect(%c0, %has, %c1) : (i64, i1, i64) -> i64
    %space = llvm.load %r : !llvm.ptr -> i64
    %ap = llvm.getelementptr %r[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %addr = llvm.load %ap : !llvm.ptr -> i64
    %vp = llvm.getelementptr %r[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %val = llvm.load %vp : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %space, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %addr, %cf9, %c3) : (i64, i64, i64, i64) -> i64
    %nz = arith.cmpi ne, %val, %c0 : i64
    %e4 = func.call @t_expect(%e3, %nz, %c4) : (i64, i1, i64) -> i64
    return %e4 : i64
  }

  func.func @test_cmd_reboot_usage() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %l = llvm.mlir.addressof @l_bad : !llvm.ptr
    %st = func.call @t_sh_run(%l) : (!llvm.ptr) -> i64
    %e = func.call @t_expect_eq(%c0, %st, %c2, %c1) : (i64, i64, i64, i64) -> i64
    return %e : i64
  }

  func.func private @cmos_read(%i: i8) -> i64 {
    %idx = arith.constant 112 : i16
    %data = arith.constant 113 : i16
    native.outb %idx, %i
    %v = native.inb %data
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @cmos_write(%i: i8, %v: i8) {
    %idx = arith.constant 112 : i16
    %data = arith.constant 113 : i16
    native.outb %idx, %i
    native.outb %data, %v
    return
  }

  func.func @test_reboot_cycle() -> i64 attributes {test.cases = "reboot"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %slot = arith.constant 72 : i8
    %boot = func.call @cmos_read(%slot) : (i8) -> i64
    %first = arith.cmpi eq, %boot, %c0 : i64
    %second = arith.cmpi eq, %boot, %c1 : i64
    %third = arith.cmpi eq, %boot, %c2 : i64
    %r = scf.if %first -> (i64) {
      %one = arith.constant 1 : i8
      func.call @cmos_write(%slot, %one) : (i8, i8) -> ()
      %l = llvm.mlir.addressof @l_reboot : !llvm.ptr
      %st = func.call @t_sh_run(%l) : (!llvm.ptr) -> i64
      scf.yield %c1 : i64
    } else {
      %r2 = scf.if %second -> (i64) {
        %two = arith.constant 2 : i8
        func.call @cmos_write(%slot, %two) : (i8, i8) -> ()
        %l = llvm.mlir.addressof @l_cf9 : !llvm.ptr
        %st = func.call @t_sh_run(%l) : (!llvm.ptr) -> i64
        scf.yield %c2 : i64
      } else {
        // Boot 3 passes; any other value is stale and fails.
        %z = arith.constant 0 : i8
        func.call @cmos_write(%slot, %z) : (i8, i8) -> ()
        %v = arith.select %third, %c0, %c3 : i64
        scf.yield %v : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
