// Extended processor state (spec 24.2).  Every interrupt stub saves the
// interrupted state with XSAVE into an area of r0_xsave_size bytes, so XSAVE
// must be enabled on each CPU before it takes interrupts.  XCR0 enables x87,
// SSE and AVX, plus the AVX-512 components when the CPU reports them; the
// enabled mask is @xstate_xcr0 (read by core/cpufeat.mlir).  For the
// stubs' choice of save instruction, @r0_xsave_kind is 0 (XSAVE only), 1
// (XSAVEOPT: standard format, untouched components skipped) or 2 (XSAVEC:
// compacted format of @r0_xsavec_size bytes, init components skipped;
// XRSTOR reads either format), from CPUID.(0DH,1).
module {
  llvm.mlir.global external @r0_xsave_size(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @r0_xsave_kind(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @r0_xsavec_size(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @xstate_xcr0(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_noxsave("xstate: CPU lacks XSAVE, cpuid.1:ecx\00")
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.mlir.global internal constant @msg_xsave("xstate: xcr0=\00") : !llvm.array<14 x i8>
  llvm.mlir.global internal constant @msg_size(" size=\00") : !llvm.array<7 x i8>
  llvm.func @puts(!llvm.ptr)
  llvm.func @puthex(i64)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  // Per-CPU enable: CR4.OSFXSR | OSXMMEXCPT | OSXSAVE, then XCR0.
  func.func @xstate_cpu_init() {
    %cr4 = native.cr_read 4
    %bits = arith.constant 263680 : i64
    %new = arith.ori %cr4, %bits : i64
    native.cr_write 4, %new
    %g = llvm.mlir.addressof @xstate_xcr0 : !llvm.ptr
    %x = llvm.load %g : !llvm.ptr -> i64
    %zero = arith.constant 0 : i32
    native.xsetbv %zero, %x
    return
  }

  func.func @xstate_init() {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c7 = arith.constant 7 : i32
    %cd = arith.constant 13 : i32
    %a1, %b1, %ecx1, %d1 = native.cpuid %c1, %c0
    %xsavebit = arith.constant 67108864 : i32
    %hx = arith.andi %ecx1, %xsavebit : i32
    %has = arith.cmpi ne, %hx, %c0 : i32
    scf.if %has {
    } else {
      %m = llvm.mlir.addressof @msg_noxsave : !llvm.ptr
      %code = arith.extui %ecx1 : i32 to i64
      llvm.call @r0_panic(%m, %code) : (!llvm.ptr, i64) -> ()
    }
    // Supported user components from CPUID.(0DH,0):EAX.
    %sup, %sz0, %max, %suphi = native.cpuid %cd, %c0
    %avxbit = arith.constant 268435456 : i32
    %hav = arith.andi %ecx1, %avxbit : i32
    %hasavx = arith.cmpi ne, %hav, %c0 : i32
    %a7, %b7, %c7r, %d7 = native.cpuid %c7, %c0
    %avx512f = arith.constant 65536 : i32
    %h512 = arith.andi %b7, %avx512f : i32
    %has512 = arith.cmpi ne, %h512, %c0 : i32
    %base = arith.constant 3 : i32
    %avx = arith.constant 4 : i32
    %k512 = arith.constant 224 : i32
    %zero = arith.constant 0 : i32
    %addavx = arith.select %hasavx, %avx, %zero : i32
    %both = arith.andi %hasavx, %has512 : i1
    %add512 = arith.select %both, %k512, %zero : i32
    %w0 = arith.ori %base, %addavx : i32
    %want = arith.ori %w0, %add512 : i32
    %mask = arith.andi %want, %sup : i32
    %mask64 = arith.extui %mask : i32 to i64
    %g = llvm.mlir.addressof @xstate_xcr0 : !llvm.ptr
    llvm.store %mask64, %g : i64, !llvm.ptr
    func.call @xstate_cpu_init() : () -> ()
    // EBX of leaf 0DH now reports the area size for the enabled XCR0.
    %ea, %size, %ec, %ed = native.cpuid %cd, %c0
    %size64 = arith.extui %size : i32 to i64
    %sg = llvm.mlir.addressof @r0_xsave_size : !llvm.ptr
    llvm.store %size64, %sg : i64, !llvm.ptr
    // CPUID.(0DH,1): EAX bit 0 XSAVEOPT, bit 1 XSAVEC; EBX the compacted
    // size for XCR0 | IA32_XSS (IA32_XSS is 0: supervisor state unused).
    %e1, %csize, %c1c, %d1c = native.cpuid %cd, %c1
    %bopt = arith.andi %e1, %c1 : i32
    %c2i = arith.constant 2 : i32
    %bc = arith.andi %e1, %c2i : i32
    %hasopt = arith.cmpi ne, %bopt, %c0 : i32
    %hasc = arith.cmpi ne, %bc, %c0 : i32
    %k0 = arith.constant 0 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %kopt = arith.select %hasopt, %k1, %k0 : i64
    %kind = arith.select %hasc, %k2, %kopt : i64
    %kg = llvm.mlir.addressof @r0_xsave_kind : !llvm.ptr
    llvm.store %kind, %kg : i64, !llvm.ptr
    %cs64 = arith.extui %csize : i32 to i64
    %csz = arith.select %hasc, %cs64, %size64 : i64
    %cg = llvm.mlir.addressof @r0_xsavec_size : !llvm.ptr
    llvm.store %csz, %cg : i64, !llvm.ptr
    %m = llvm.mlir.addressof @msg_xsave : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puthex(%mask64) : (i64) -> ()
    %ms = llvm.mlir.addressof @msg_size : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%size64) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }
}
