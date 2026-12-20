// CPU instruction-set features for implementation selection (spec §19.2,
// §21.2, §42.7).  The boot CPU probes CPUID once in cpufeat_init (after
// core/xstate.mlir has programmed XCR0) and publishes one mask; every CPU of
// the VM reports the same CPUID, so the mask holds for all of them.  Callers
// test the bits of guest/layout/cpufeat.mlir (CPUF_*) and branch to the
// implementation for the instructions present, so a CPU without, e.g.,
// AES-NI runs the portable code instead of panicking.
//
// A VEX-encoded set (AVX, AVX2, VAES, VPCLMULQDQ) counts only when XCR0
// enables both the SSE and the YMM state components (Intel SDM vol. 1
// §14.3, "Detection of Intel AVX Instructions"); otherwise its instructions
// raise #UD even though CPUID lists them.
//
//   cpufeat_init()           probe and publish; prints "cpufeat: 0x<mask>
//                            llc <bytes>"
//   cpu_features() -> i64    the published mask (0 before cpufeat_init:
//                            every caller then takes its baseline path)
//
// It also sizes the last-level cache from the deterministic cache
// parameters (CPUID leaf 4 on Intel, 0x8000001D on AMD: ways x partitions
// x line size x sets of the highest level, Intel SDM vol. 2A CPUID) and
// sets core/lib.mlir's streaming threshold @mem_nt_threshold to 3/4 of it
// (glibc's default non_temporal_threshold, sysdeps/x86/dl-cacheinfo.h):
// copies that large would evict most of the cache their destination is
// not going to be read from soon.
//
// Cost: cpufeat_init issues a few dozen CPUID instructions; cpu_features
// is one load.
module {
  llvm.mlir.global internal @features(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @xstate_xcr0() {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_feat("cpufeat: 0x\00")
  llvm.mlir.global internal constant @msg_llc(" llc \00")
  llvm.mlir.global external @mem_nt_threshold() {alignment = 8 : i64} : i64
  llvm.func @putu64(i64)
  llvm.func @puts(!llvm.ptr)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)

  // (reg >> bit) & 1 ? flag : 0
  func.func private @pick(%reg: i32, %bit: i32, %flag: i64) -> i64 {
    %one = arith.constant 1 : i32
    %z = arith.constant 0 : i32
    %c0 = arith.constant 0 : i64
    %s = arith.shrui %reg, %bit : i32
    %b = arith.andi %s, %one : i32
    %set = arith.cmpi ne, %b, %z : i32
    %r = arith.select %set, %flag, %c0 : i64
    return %r : i64
  }

  func.func @cpufeat_init() {
    %z = arith.constant 0 : i32
    %l1 = arith.constant 1 : i32
    %l7 = arith.constant 7 : i32
    %c0 = arith.constant 0 : i64
    %maxl, %b0, %c0r, %d0 = native.cpuid %z, %z
    %a1, %b1, %ecx1, %d1 = native.cpuid %l1, %z
    %has7 = arith.cmpi uge, %maxl, %l7 : i32
    %ebx7, %ecx7, %edx7 = scf.if %has7 -> (i32, i32, i32) {
      %a7, %b7, %c7, %d7 = native.cpuid %l7, %z
      scf.yield %b7, %c7, %d7 : i32, i32, i32
    } else {
      scf.yield %z, %z, %z : i32, i32, i32
    }
    %i1 = arith.constant 1 : i32
    %i4 = arith.constant 4 : i32
    %i5 = arith.constant 5 : i32
    %i8 = arith.constant 8 : i32
    %i9 = arith.constant 9 : i32
    %i10 = arith.constant 10 : i32
    %i18 = arith.constant 18 : i32
    %i19 = arith.constant 19 : i32
    %i20 = arith.constant 20 : i32
    %i25 = arith.constant 25 : i32
    %i27 = arith.constant 27 : i32
    %i28 = arith.constant 28 : i32
    %i29 = arith.constant 29 : i32
    %fsse42 = layout.constant @CPUF_SSE42
    %fpcl = layout.constant @CPUF_PCLMUL
    %faes = layout.constant @CPUF_AESNI
    %favx = layout.constant @CPUF_AVX
    %favx2 = layout.constant @CPUF_AVX2
    %fbmi2 = layout.constant @CPUF_BMI2
    %fadx = layout.constant @CPUF_ADX
    %fsha = layout.constant @CPUF_SHA
    %ferms = layout.constant @CPUF_ERMS
    %ffsrm = layout.constant @CPUF_FSRM
    %fvaes = layout.constant @CPUF_VAES
    %fvpcl = layout.constant @CPUF_VPCLMUL
    %frds = layout.constant @CPUF_RDSEED
    %fsse41 = layout.constant @CPUF_SSE41
    %v0 = func.call @pick(%ecx1, %i20, %fsse42) : (i32, i32, i64) -> i64
    %v1 = func.call @pick(%ecx1, %i1, %fpcl) : (i32, i32, i64) -> i64
    %v2 = func.call @pick(%ecx1, %i25, %faes) : (i32, i32, i64) -> i64
    %v3 = func.call @pick(%ecx1, %i19, %fsse41) : (i32, i32, i64) -> i64
    %v4 = func.call @pick(%ebx7, %i8, %fbmi2) : (i32, i32, i64) -> i64
    %v5 = func.call @pick(%ebx7, %i19, %fadx) : (i32, i32, i64) -> i64
    %v6 = func.call @pick(%ebx7, %i29, %fsha) : (i32, i32, i64) -> i64
    %v7 = func.call @pick(%ebx7, %i9, %ferms) : (i32, i32, i64) -> i64
    %v8 = func.call @pick(%edx7, %i4, %ffsrm) : (i32, i32, i64) -> i64
    %v9 = func.call @pick(%ebx7, %i18, %frds) : (i32, i32, i64) -> i64
    // VEX sets: CPUID AVX and OSXSAVE, and XCR0 enables SSE (bit 1) and
    // YMM (bit 2).
    %osx = func.call @pick(%ecx1, %i27, %favx) : (i32, i32, i64) -> i64
    %cavx = func.call @pick(%ecx1, %i28, %favx) : (i32, i32, i64) -> i64
    %xg = llvm.mlir.addressof @xstate_xcr0 : !llvm.ptr
    %xcr0 = llvm.load %xg {alignment = 8 : i64} : !llvm.ptr -> i64
    %c6 = arith.constant 6 : i64
    %ymm = arith.andi %xcr0, %c6 : i64
    %ymmon = arith.cmpi eq, %ymm, %c6 : i64
    %cpuavx = arith.andi %osx, %cavx : i64
    %hasavx = arith.cmpi ne, %cpuavx, %c0 : i64
    %avx = arith.andi %hasavx, %ymmon : i1
    %a2 = func.call @pick(%ebx7, %i5, %favx2) : (i32, i32, i64) -> i64
    %va = func.call @pick(%ecx7, %i9, %fvaes) : (i32, i32, i64) -> i64
    %vp = func.call @pick(%ecx7, %i10, %fvpcl) : (i32, i32, i64) -> i64
    %vex0 = arith.ori %favx, %a2 : i64
    %vex1 = arith.ori %vex0, %va : i64
    %vex2 = arith.ori %vex1, %vp : i64
    %vex = arith.select %avx, %vex2, %c0 : i64
    %m0 = arith.ori %v0, %v1 : i64
    %m1 = arith.ori %m0, %v2 : i64
    %m2 = arith.ori %m1, %v3 : i64
    %m3 = arith.ori %m2, %v4 : i64
    %m4 = arith.ori %m3, %v5 : i64
    %m5 = arith.ori %m4, %v6 : i64
    %m6 = arith.ori %m5, %v7 : i64
    %m7 = arith.ori %m6, %v8 : i64
    %m8 = arith.ori %m7, %v9 : i64
    %mask = arith.ori %m8, %vex : i64
    %g = llvm.mlir.addressof @features : !llvm.ptr
    llvm.store %mask, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %m = llvm.mlir.addressof @msg_feat : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puthex(%mask) : (i64) -> ()
    %llc = func.call @llc_bytes() : () -> i64
    %ml = llvm.mlir.addressof @msg_llc : !llvm.ptr
    llvm.call @puts(%ml) : (!llvm.ptr) -> ()
    llvm.call @putu64(%llc) : (i64) -> ()
    %has_llc = arith.cmpi ne, %llc, %c0 : i64
    scf.if %has_llc {
      %c3 = arith.constant 3 : i64
      %c2 = arith.constant 2 : i64
      %q = arith.shrui %llc, %c2 : i64
      %t = arith.muli %q, %c3 : i64
      %ntp = llvm.mlir.addressof @mem_nt_threshold : !llvm.ptr
      llvm.store %t, %ntp {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // Size in bytes of the largest cache level the deterministic cache
  // parameter leaf (%leaf: 4 or 0x8000001D) describes; 0 when it lists none.
  func.func private @cache_leaf_max(%leaf: i32) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %m31 = arith.constant 31 : i32
    %m4095 = arith.constant 4095 : i32
    %m1023 = arith.constant 1023 : i32
    %s12 = arith.constant 12 : i32
    %s22 = arith.constant 22 : i32
    %limit = arith.constant 16 : i32
    %r:2 = scf.while (%i = %z, %best = %c0) : (i32, i64) -> (i32, i64) {
      %a, %b, %c, %d = native.cpuid %leaf, %i
      %type = arith.andi %a, %m31 : i32
      %more = arith.cmpi ne, %type, %z : i32
      %below = arith.cmpi ult, %i, %limit : i32
      %go = arith.andi %more, %below : i1
      %line0 = arith.andi %b, %m4095 : i32
      %pb = arith.shrui %b, %s12 : i32
      %part0 = arith.andi %pb, %m1023 : i32
      %ways0 = arith.shrui %b, %s22 : i32
      %line = arith.addi %line0, %one : i32
      %part = arith.addi %part0, %one : i32
      %ways = arith.addi %ways0, %one : i32
      %sets = arith.addi %c, %one : i32
      %l64 = arith.extui %line : i32 to i64
      %p64 = arith.extui %part : i32 to i64
      %w64 = arith.extui %ways : i32 to i64
      %s64 = arith.extui %sets : i32 to i64
      %x1 = arith.muli %l64, %p64 : i64
      %x2 = arith.muli %x1, %w64 : i64
      %size = arith.muli %x2, %s64 : i64
      %sz = arith.select %go, %size, %c0 : i64
      %nb = arith.maxui %best, %sz : i64
      %ni = arith.addi %i, %one : i32
      scf.condition(%go) %ni, %nb : i32, i64
    } do {
    ^bb0(%i2: i32, %b2: i64):
      scf.yield %i2, %b2 : i32, i64
    }
    return %r#1 : i64
  }

  // The last-level cache size (leaf 4, else AMD's 0x8000001D), 0 unknown.
  func.func private @llc_bytes() -> i64 {
    %c0 = arith.constant 0 : i64
    %z = arith.constant 0 : i32
    %l4 = arith.constant 4 : i32
    %lx = arith.constant -2147483648 : i32
    %lamd = arith.constant -2147483619 : i32
    %maxl, %b0, %c0r, %d0 = native.cpuid %z, %z
    %has4 = arith.cmpi uge, %maxl, %l4 : i32
    %intel = scf.if %has4 -> (i64) {
      %v = func.call @cache_leaf_max(%l4) : (i32) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %none = arith.cmpi eq, %intel, %c0 : i64
    %r = scf.if %none -> (i64) {
      %maxx, %bx, %cx, %dx = native.cpuid %lx, %z
      %hasx = arith.cmpi uge, %maxx, %lamd : i32
      %v = scf.if %hasx -> (i64) {
        %w = func.call @cache_leaf_max(%lamd) : (i32) -> i64
        scf.yield %w : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %intel : i64
    }
    return %r : i64
  }

  func.func @cpu_features() -> i64 {
    %g = llvm.mlir.addressof @features : !llvm.ptr
    %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
}
