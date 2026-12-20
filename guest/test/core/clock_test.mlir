// Clock tests (core/clock.mlir).
//
// test_clock_hpet (case hpet-clock: no kvmclock, no CPUID leaf 0x16, so the
// TSC frequency comes from the HPET calibration): over 200 ms of HPET time
// monotonic_ns (TSC * the calibrated scale) must advance by the HPET's
// elapsed nanoseconds within 500 ppm.  Each end reads monotonic_ns right
// after the HPET counter; the gap between them (one emulated MMIO exit, a
// few us) bounds the measurement error to well under 100 ppm.  Prints
// "clock: hpet check <|error| ppm>".
module {
  llvm.mlir.global external @acpi_hpet_base() : i64
  llvm.mlir.global internal constant @m_ppm("clock: hpet check \00") : !llvm.array<19 x i8>
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @t_expect(i64, i1, i64) -> i64

  func.func @test_clock_hpet() -> i64 attributes {test.cases = "hpet-clock"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %bg = llvm.mlir.addressof @acpi_hpet_base : !llvm.ptr
    %ba = llvm.load %bg : !llvm.ptr -> i64
    %has = arith.cmpi ne, %ba, %c0 : i64
    %acc0 = func.call @t_expect(%c0, %has, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %has -> (i64) {
      %base = llvm.inttoptr %ba : i64 to !llvm.ptr
      %cap = native.mmio_load %base : i64
      %c32 = arith.constant 32 : i64
      %period = arith.shrui %cap, %c32 : i64
      %cfgp = llvm.getelementptr %base[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %ctr = llvm.getelementptr %base[240] : (!llvm.ptr) -> !llvm.ptr, i8
      %cfg = native.mmio_load %cfgp : i64
      %on = arith.ori %cfg, %c1 : i64
      native.mmio_store %cfgp, %on : i64
      // 200 ms in counter ticks (QEMU's HPET is 64-bit capable; a 32-bit
      // one is masked).
      %b13 = arith.constant 8192 : i64
      %wbit = arith.andi %cap, %b13 : i64
      %wide = arith.cmpi ne, %wbit, %c0 : i64
      %all = arith.constant -1 : i64
      %low = arith.constant 4294967295 : i64
      %mask = arith.select %wide, %all, %low : i64
      %window = arith.constant 200000000000000 : i64
      %ticks = arith.divui %window, %period : i64
      %h0 = native.mmio_load %ctr : i64
      %m0 = llvm.call @monotonic_ns() : () -> i64
      %dh = scf.while : () -> i64 {
        %h = native.mmio_load %ctr : i64
        %d = arith.subi %h, %h0 : i64
        %dm = arith.andi %d, %mask : i64
        %short = arith.cmpi ult, %dm, %ticks : i64
        scf.condition(%short) %dm : i64
      } do {
      ^bb0(%unused: i64):
        native.pause
        scf.yield
      }
      %m1 = llvm.call @monotonic_ns() : () -> i64
      native.mmio_store %cfgp, %cfg : i64
      %mega = arith.constant 1000000 : i64
      %fs = arith.muli %dh, %period : i64
      %hns = arith.divui %fs, %mega : i64
      %dmono = arith.subi %m1, %m0 : i64
      %diff = arith.subi %dmono, %hns : i64
      %neg = arith.subi %c0, %diff : i64
      %adiff = arith.maxsi %diff, %neg : i64
      %scaled = arith.muli %adiff, %mega : i64
      %ppm = arith.divui %scaled, %hns : i64
      %m = llvm.mlir.addressof @m_ppm : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ppm) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      %c500 = arith.constant 500 : i64
      %ok = arith.cmpi ule, %ppm, %c500 : i64
      %a = func.call @t_expect(%acc0, %ok, %c2) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    } else {
      scf.yield %acc0 : i64
    }
    return %r : i64
  }
}
