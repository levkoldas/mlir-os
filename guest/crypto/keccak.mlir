// Keccak-f[1600] and the FIPS 202 sponge functions SHA3-256, SHA3-512,
// SHAKE128 and SHAKE256 over a caller-owned state (no global sponge), plus
// a 4-way interleaved permutation for four independent sponges at once.
//
// State object (KECCAK_STATE_SIZE = 224 bytes, 8-byte aligned):
//   +0    25 x u64 lanes A[x + 5y]; on little-endian x86 the byte view of the
//         lanes is the Keccak byte string, so bytes are absorbed and squeezed
//         at byte offsets directly
//   +200  pos    next byte offset inside the rate
//   +208  rate   bytes (SHA3-256 136, SHA3-512 72, SHAKE128 168, SHAKE256 136)
//   +216  mode   domain-separation byte (0x06 SHA-3, 0x1F SHAKE) in bits 0-7,
//                bit 8 set once the sponge has been padded (squeezing phase)
//
// One-shot: sha3_256(out32, in, len), sha3_512(out64, in, len),
// shake256(out, outlen, in, len).  Streaming: keccak_init(st, rate, ds) or
// shake128_init / shake256_init, any number of keccak_absorb calls, then any number of
// keccak_squeeze calls (the first squeeze pads).  Absorbing after the first
// squeeze is a caller error that the sponge does not detect.  Whole rate
// blocks are absorbed and squeezed a 64-bit lane at a time; only a partial
// block at either end goes byte by byte.
//
// Permutation: FIPS 202 §3.3 (theta, rho, pi, chi, iota; 24 rounds), one
// round per loop iteration with the 25 lanes held in SSA values (registers)
// and theta/rho/pi/chi fully unrolled, the plain lane-oriented form of the
// Keccak team's "Keccak implementation overview" (v3.2, §2.3) without lane
// complementing.
//
// 4-way (KECCAK_X4_STATE_SIZE = 800 bytes, 32-byte aligned): lane i of
// instance j at byte 32 i + 8 j, so one 256-bit vector holds lane i of all
// four states and every step of the round is one vector operation, as in
// XKCP's KeccakP-1600-times4-SIMD256 and the pq-crystals fips202x4 used by
// the Kyber/Dilithium AVX2 implementations.  On a CPU with AVX2 (CPUF_AVX2 of
// core/cpufeat.mlir: CPUID AVX2 with the YMM state enabled) the round runs on
// ymm registers; otherwise the same vector code is compiled for baseline
// x86-64 and runs as two SSE2 halves.
//   keccak_x4_absorb_once(st, in0, in1, in2, in3, len, rate, ds)
//       resets the four sponges, absorbs in_j[0..len) into sponge j and pads
//       with ds (0x1F for SHAKE) and the final 0x80
//   keccak_x4_squeezeblocks(st, out0, out1, out2, out3, nblocks, rate)
//       permutes and copies `rate` bytes per block to each out_j
//   crypto_avx2() -> i1   AVX2 usable (also used by the ML-KEM
//       and ML-DSA polynomial layers to pick their AVX2 variants)
//
// Cost: one permutation per `rate` bytes absorbed or squeezed, O(n) overall;
// the 4-way form costs about one scalar permutation per four sponges on
// AVX2.  O(1) working space beyond the state.
module {
  func.func private @cpu_features() -> i64
  // Round constants RC[ir] (FIPS 202 §3.2.5).
  llvm.mlir.global internal constant @kc_rc(dense<[1, 32898, -9223372036854742902, -9223372034707259392, 32907, 2147483649, -9223372034707259263, -9223372036854743031, 138, 136, 2147516425, 2147483658, 2147516555, -9223372036854775669, -9223372036854742903, -9223372036854743037, -9223372036854743038, -9223372036854775680, 32778, -9223372034707292150, -9223372034707259263, -9223372036854742912, 2147483649, -9223372034707259384]> : tensor<24xi64>) : !llvm.array<24 x i64>

  func.func @crypto_avx2() -> i1 {
    %c0 = arith.constant 0 : i64
    %bit = layout.constant @CPUF_AVX2
    %f = func.call @cpu_features() : () -> i64
    %m = arith.andi %f, %bit : i64
    %hw = arith.cmpi ne, %m, %c0 : i64
    return %hw : i1
  }

  func.func @keccak_f1600(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %km1 = arith.constant -1 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k6 = arith.constant 6 : i64
    %k8 = arith.constant 8 : i64
    %k10 = arith.constant 10 : i64
    %k14 = arith.constant 14 : i64
    %k15 = arith.constant 15 : i64
    %k18 = arith.constant 18 : i64
    %k20 = arith.constant 20 : i64
    %k21 = arith.constant 21 : i64
    %k25 = arith.constant 25 : i64
    %k27 = arith.constant 27 : i64
    %k28 = arith.constant 28 : i64
    %k36 = arith.constant 36 : i64
    %k39 = arith.constant 39 : i64
    %k41 = arith.constant 41 : i64
    %k43 = arith.constant 43 : i64
    %k44 = arith.constant 44 : i64
    %k45 = arith.constant 45 : i64
    %k55 = arith.constant 55 : i64
    %k56 = arith.constant 56 : i64
    %k61 = arith.constant 61 : i64
    %k62 = arith.constant 62 : i64
    %rc = llvm.mlir.addressof @kc_rc : !llvm.ptr
    %p0 = llvm.getelementptr %st[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %i0 = llvm.load %p0 : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %i1 = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %st[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %i2 = llvm.load %p2 : !llvm.ptr -> i64
    %p3 = llvm.getelementptr %st[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %i3 = llvm.load %p3 : !llvm.ptr -> i64
    %p4 = llvm.getelementptr %st[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %i4 = llvm.load %p4 : !llvm.ptr -> i64
    %p5 = llvm.getelementptr %st[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %i5 = llvm.load %p5 : !llvm.ptr -> i64
    %p6 = llvm.getelementptr %st[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %i6 = llvm.load %p6 : !llvm.ptr -> i64
    %p7 = llvm.getelementptr %st[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %i7 = llvm.load %p7 : !llvm.ptr -> i64
    %p8 = llvm.getelementptr %st[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %i8 = llvm.load %p8 : !llvm.ptr -> i64
    %p9 = llvm.getelementptr %st[9] : (!llvm.ptr) -> !llvm.ptr, i64
    %i9 = llvm.load %p9 : !llvm.ptr -> i64
    %p10 = llvm.getelementptr %st[10] : (!llvm.ptr) -> !llvm.ptr, i64
    %i10 = llvm.load %p10 : !llvm.ptr -> i64
    %p11 = llvm.getelementptr %st[11] : (!llvm.ptr) -> !llvm.ptr, i64
    %i11 = llvm.load %p11 : !llvm.ptr -> i64
    %p12 = llvm.getelementptr %st[12] : (!llvm.ptr) -> !llvm.ptr, i64
    %i12 = llvm.load %p12 : !llvm.ptr -> i64
    %p13 = llvm.getelementptr %st[13] : (!llvm.ptr) -> !llvm.ptr, i64
    %i13 = llvm.load %p13 : !llvm.ptr -> i64
    %p14 = llvm.getelementptr %st[14] : (!llvm.ptr) -> !llvm.ptr, i64
    %i14 = llvm.load %p14 : !llvm.ptr -> i64
    %p15 = llvm.getelementptr %st[15] : (!llvm.ptr) -> !llvm.ptr, i64
    %i15 = llvm.load %p15 : !llvm.ptr -> i64
    %p16 = llvm.getelementptr %st[16] : (!llvm.ptr) -> !llvm.ptr, i64
    %i16 = llvm.load %p16 : !llvm.ptr -> i64
    %p17 = llvm.getelementptr %st[17] : (!llvm.ptr) -> !llvm.ptr, i64
    %i17 = llvm.load %p17 : !llvm.ptr -> i64
    %p18 = llvm.getelementptr %st[18] : (!llvm.ptr) -> !llvm.ptr, i64
    %i18 = llvm.load %p18 : !llvm.ptr -> i64
    %p19 = llvm.getelementptr %st[19] : (!llvm.ptr) -> !llvm.ptr, i64
    %i19 = llvm.load %p19 : !llvm.ptr -> i64
    %p20 = llvm.getelementptr %st[20] : (!llvm.ptr) -> !llvm.ptr, i64
    %i20 = llvm.load %p20 : !llvm.ptr -> i64
    %p21 = llvm.getelementptr %st[21] : (!llvm.ptr) -> !llvm.ptr, i64
    %i21 = llvm.load %p21 : !llvm.ptr -> i64
    %p22 = llvm.getelementptr %st[22] : (!llvm.ptr) -> !llvm.ptr, i64
    %i22 = llvm.load %p22 : !llvm.ptr -> i64
    %p23 = llvm.getelementptr %st[23] : (!llvm.ptr) -> !llvm.ptr, i64
    %i23 = llvm.load %p23 : !llvm.ptr -> i64
    %p24 = llvm.getelementptr %st[24] : (!llvm.ptr) -> !llvm.ptr, i64
    %i24 = llvm.load %p24 : !llvm.ptr -> i64
    %f:25 = scf.for %r = %c0 to %c24 step %c1 iter_args(%a0 = %i0, %a1 = %i1, %a2 = %i2, %a3 = %i3, %a4 = %i4, %a5 = %i5, %a6 = %i6, %a7 = %i7, %a8 = %i8, %a9 = %i9, %a10 = %i10, %a11 = %i11, %a12 = %i12, %a13 = %i13, %a14 = %i14, %a15 = %i15, %a16 = %i16, %a17 = %i17, %a18 = %i18, %a19 = %i19, %a20 = %i20, %a21 = %i21, %a22 = %i22, %a23 = %i23, %a24 = %i24) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
      %s0a = arith.xori %a0, %a5 : i64
      %s0b = arith.xori %a10, %a15 : i64
      %s0c = arith.xori %s0a, %s0b : i64
      %s0 = arith.xori %s0c, %a20 : i64
      %s1a = arith.xori %a1, %a6 : i64
      %s1b = arith.xori %a11, %a16 : i64
      %s1c = arith.xori %s1a, %s1b : i64
      %s1 = arith.xori %s1c, %a21 : i64
      %s2a = arith.xori %a2, %a7 : i64
      %s2b = arith.xori %a12, %a17 : i64
      %s2c = arith.xori %s2a, %s2b : i64
      %s2 = arith.xori %s2c, %a22 : i64
      %s3a = arith.xori %a3, %a8 : i64
      %s3b = arith.xori %a13, %a18 : i64
      %s3c = arith.xori %s3a, %s3b : i64
      %s3 = arith.xori %s3c, %a23 : i64
      %s4a = arith.xori %a4, %a9 : i64
      %s4b = arith.xori %a14, %a19 : i64
      %s4c = arith.xori %s4a, %s4b : i64
      %s4 = arith.xori %s4c, %a24 : i64
      %r0 = llvm.intr.fshl(%s1, %s1, %k1) : (i64, i64, i64) -> i64
      %d0 = arith.xori %s4, %r0 : i64
      %r1 = llvm.intr.fshl(%s2, %s2, %k1) : (i64, i64, i64) -> i64
      %d1 = arith.xori %s0, %r1 : i64
      %r2 = llvm.intr.fshl(%s3, %s3, %k1) : (i64, i64, i64) -> i64
      %d2 = arith.xori %s1, %r2 : i64
      %r3 = llvm.intr.fshl(%s4, %s4, %k1) : (i64, i64, i64) -> i64
      %d3 = arith.xori %s2, %r3 : i64
      %r4 = llvm.intr.fshl(%s0, %s0, %k1) : (i64, i64, i64) -> i64
      %d4 = arith.xori %s3, %r4 : i64
      %e0 = arith.xori %a0, %d0 : i64
      %e1 = arith.xori %a1, %d1 : i64
      %b10 = llvm.intr.fshl(%e1, %e1, %k1) : (i64, i64, i64) -> i64
      %e2 = arith.xori %a2, %d2 : i64
      %b20 = llvm.intr.fshl(%e2, %e2, %k62) : (i64, i64, i64) -> i64
      %e3 = arith.xori %a3, %d3 : i64
      %b5 = llvm.intr.fshl(%e3, %e3, %k28) : (i64, i64, i64) -> i64
      %e4 = arith.xori %a4, %d4 : i64
      %b15 = llvm.intr.fshl(%e4, %e4, %k27) : (i64, i64, i64) -> i64
      %e5 = arith.xori %a5, %d0 : i64
      %b16 = llvm.intr.fshl(%e5, %e5, %k36) : (i64, i64, i64) -> i64
      %e6 = arith.xori %a6, %d1 : i64
      %b1 = llvm.intr.fshl(%e6, %e6, %k44) : (i64, i64, i64) -> i64
      %e7 = arith.xori %a7, %d2 : i64
      %b11 = llvm.intr.fshl(%e7, %e7, %k6) : (i64, i64, i64) -> i64
      %e8 = arith.xori %a8, %d3 : i64
      %b21 = llvm.intr.fshl(%e8, %e8, %k55) : (i64, i64, i64) -> i64
      %e9 = arith.xori %a9, %d4 : i64
      %b6 = llvm.intr.fshl(%e9, %e9, %k20) : (i64, i64, i64) -> i64
      %e10 = arith.xori %a10, %d0 : i64
      %b7 = llvm.intr.fshl(%e10, %e10, %k3) : (i64, i64, i64) -> i64
      %e11 = arith.xori %a11, %d1 : i64
      %b17 = llvm.intr.fshl(%e11, %e11, %k10) : (i64, i64, i64) -> i64
      %e12 = arith.xori %a12, %d2 : i64
      %b2 = llvm.intr.fshl(%e12, %e12, %k43) : (i64, i64, i64) -> i64
      %e13 = arith.xori %a13, %d3 : i64
      %b12 = llvm.intr.fshl(%e13, %e13, %k25) : (i64, i64, i64) -> i64
      %e14 = arith.xori %a14, %d4 : i64
      %b22 = llvm.intr.fshl(%e14, %e14, %k39) : (i64, i64, i64) -> i64
      %e15 = arith.xori %a15, %d0 : i64
      %b23 = llvm.intr.fshl(%e15, %e15, %k41) : (i64, i64, i64) -> i64
      %e16 = arith.xori %a16, %d1 : i64
      %b8 = llvm.intr.fshl(%e16, %e16, %k45) : (i64, i64, i64) -> i64
      %e17 = arith.xori %a17, %d2 : i64
      %b18 = llvm.intr.fshl(%e17, %e17, %k15) : (i64, i64, i64) -> i64
      %e18 = arith.xori %a18, %d3 : i64
      %b3 = llvm.intr.fshl(%e18, %e18, %k21) : (i64, i64, i64) -> i64
      %e19 = arith.xori %a19, %d4 : i64
      %b13 = llvm.intr.fshl(%e19, %e19, %k8) : (i64, i64, i64) -> i64
      %e20 = arith.xori %a20, %d0 : i64
      %b14 = llvm.intr.fshl(%e20, %e20, %k18) : (i64, i64, i64) -> i64
      %e21 = arith.xori %a21, %d1 : i64
      %b24 = llvm.intr.fshl(%e21, %e21, %k2) : (i64, i64, i64) -> i64
      %e22 = arith.xori %a22, %d2 : i64
      %b9 = llvm.intr.fshl(%e22, %e22, %k61) : (i64, i64, i64) -> i64
      %e23 = arith.xori %a23, %d3 : i64
      %b19 = llvm.intr.fshl(%e23, %e23, %k56) : (i64, i64, i64) -> i64
      %e24 = arith.xori %a24, %d4 : i64
      %b4 = llvm.intr.fshl(%e24, %e24, %k14) : (i64, i64, i64) -> i64
      %n0 = arith.xori %b1, %km1 : i64
      %t0 = arith.andi %n0, %b2 : i64
      %x0 = arith.xori %e0, %t0 : i64
      %n1 = arith.xori %b2, %km1 : i64
      %t1 = arith.andi %n1, %b3 : i64
      %x1 = arith.xori %b1, %t1 : i64
      %n2 = arith.xori %b3, %km1 : i64
      %t2 = arith.andi %n2, %b4 : i64
      %x2 = arith.xori %b2, %t2 : i64
      %n3 = arith.xori %b4, %km1 : i64
      %t3 = arith.andi %n3, %e0 : i64
      %x3 = arith.xori %b3, %t3 : i64
      %n4 = arith.xori %e0, %km1 : i64
      %t4 = arith.andi %n4, %b1 : i64
      %x4 = arith.xori %b4, %t4 : i64
      %n5 = arith.xori %b6, %km1 : i64
      %t5 = arith.andi %n5, %b7 : i64
      %x5 = arith.xori %b5, %t5 : i64
      %n6 = arith.xori %b7, %km1 : i64
      %t6 = arith.andi %n6, %b8 : i64
      %x6 = arith.xori %b6, %t6 : i64
      %n7 = arith.xori %b8, %km1 : i64
      %t7 = arith.andi %n7, %b9 : i64
      %x7 = arith.xori %b7, %t7 : i64
      %n8 = arith.xori %b9, %km1 : i64
      %t8 = arith.andi %n8, %b5 : i64
      %x8 = arith.xori %b8, %t8 : i64
      %n9 = arith.xori %b5, %km1 : i64
      %t9 = arith.andi %n9, %b6 : i64
      %x9 = arith.xori %b9, %t9 : i64
      %n10 = arith.xori %b11, %km1 : i64
      %t10 = arith.andi %n10, %b12 : i64
      %x10 = arith.xori %b10, %t10 : i64
      %n11 = arith.xori %b12, %km1 : i64
      %t11 = arith.andi %n11, %b13 : i64
      %x11 = arith.xori %b11, %t11 : i64
      %n12 = arith.xori %b13, %km1 : i64
      %t12 = arith.andi %n12, %b14 : i64
      %x12 = arith.xori %b12, %t12 : i64
      %n13 = arith.xori %b14, %km1 : i64
      %t13 = arith.andi %n13, %b10 : i64
      %x13 = arith.xori %b13, %t13 : i64
      %n14 = arith.xori %b10, %km1 : i64
      %t14 = arith.andi %n14, %b11 : i64
      %x14 = arith.xori %b14, %t14 : i64
      %n15 = arith.xori %b16, %km1 : i64
      %t15 = arith.andi %n15, %b17 : i64
      %x15 = arith.xori %b15, %t15 : i64
      %n16 = arith.xori %b17, %km1 : i64
      %t16 = arith.andi %n16, %b18 : i64
      %x16 = arith.xori %b16, %t16 : i64
      %n17 = arith.xori %b18, %km1 : i64
      %t17 = arith.andi %n17, %b19 : i64
      %x17 = arith.xori %b17, %t17 : i64
      %n18 = arith.xori %b19, %km1 : i64
      %t18 = arith.andi %n18, %b15 : i64
      %x18 = arith.xori %b18, %t18 : i64
      %n19 = arith.xori %b15, %km1 : i64
      %t19 = arith.andi %n19, %b16 : i64
      %x19 = arith.xori %b19, %t19 : i64
      %n20 = arith.xori %b21, %km1 : i64
      %t20 = arith.andi %n20, %b22 : i64
      %x20 = arith.xori %b20, %t20 : i64
      %n21 = arith.xori %b22, %km1 : i64
      %t21 = arith.andi %n21, %b23 : i64
      %x21 = arith.xori %b21, %t21 : i64
      %n22 = arith.xori %b23, %km1 : i64
      %t22 = arith.andi %n22, %b24 : i64
      %x22 = arith.xori %b22, %t22 : i64
      %n23 = arith.xori %b24, %km1 : i64
      %t23 = arith.andi %n23, %b20 : i64
      %x23 = arith.xori %b23, %t23 : i64
      %n24 = arith.xori %b20, %km1 : i64
      %t24 = arith.andi %n24, %b21 : i64
      %x24 = arith.xori %b24, %t24 : i64
      %rcp = llvm.getelementptr %rc[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rcv = llvm.load %rcp : !llvm.ptr -> i64
      %y0 = arith.xori %x0, %rcv : i64
      scf.yield %y0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %x8, %x9, %x10, %x11, %x12, %x13, %x14, %x15, %x16, %x17, %x18, %x19, %x20, %x21, %x22, %x23, %x24 : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
    }
    llvm.store %f#0, %p0 : i64, !llvm.ptr
    llvm.store %f#1, %p1 : i64, !llvm.ptr
    llvm.store %f#2, %p2 : i64, !llvm.ptr
    llvm.store %f#3, %p3 : i64, !llvm.ptr
    llvm.store %f#4, %p4 : i64, !llvm.ptr
    llvm.store %f#5, %p5 : i64, !llvm.ptr
    llvm.store %f#6, %p6 : i64, !llvm.ptr
    llvm.store %f#7, %p7 : i64, !llvm.ptr
    llvm.store %f#8, %p8 : i64, !llvm.ptr
    llvm.store %f#9, %p9 : i64, !llvm.ptr
    llvm.store %f#10, %p10 : i64, !llvm.ptr
    llvm.store %f#11, %p11 : i64, !llvm.ptr
    llvm.store %f#12, %p12 : i64, !llvm.ptr
    llvm.store %f#13, %p13 : i64, !llvm.ptr
    llvm.store %f#14, %p14 : i64, !llvm.ptr
    llvm.store %f#15, %p15 : i64, !llvm.ptr
    llvm.store %f#16, %p16 : i64, !llvm.ptr
    llvm.store %f#17, %p17 : i64, !llvm.ptr
    llvm.store %f#18, %p18 : i64, !llvm.ptr
    llvm.store %f#19, %p19 : i64, !llvm.ptr
    llvm.store %f#20, %p20 : i64, !llvm.ptr
    llvm.store %f#21, %p21 : i64, !llvm.ptr
    llvm.store %f#22, %p22 : i64, !llvm.ptr
    llvm.store %f#23, %p23 : i64, !llvm.ptr
    llvm.store %f#24, %p24 : i64, !llvm.ptr
    return
  }

  func.func private @kx4_perm(%st: !llvm.ptr) attributes {llvm.passthrough = ["alwaysinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %km1 = arith.constant dense<-1> : vector<4xi64>
    %k1 = arith.constant dense<1> : vector<4xi64>
    %k2 = arith.constant dense<2> : vector<4xi64>
    %k3 = arith.constant dense<3> : vector<4xi64>
    %k6 = arith.constant dense<6> : vector<4xi64>
    %k8 = arith.constant dense<8> : vector<4xi64>
    %k10 = arith.constant dense<10> : vector<4xi64>
    %k14 = arith.constant dense<14> : vector<4xi64>
    %k15 = arith.constant dense<15> : vector<4xi64>
    %k18 = arith.constant dense<18> : vector<4xi64>
    %k20 = arith.constant dense<20> : vector<4xi64>
    %k21 = arith.constant dense<21> : vector<4xi64>
    %k25 = arith.constant dense<25> : vector<4xi64>
    %k27 = arith.constant dense<27> : vector<4xi64>
    %k28 = arith.constant dense<28> : vector<4xi64>
    %k36 = arith.constant dense<36> : vector<4xi64>
    %k39 = arith.constant dense<39> : vector<4xi64>
    %k41 = arith.constant dense<41> : vector<4xi64>
    %k43 = arith.constant dense<43> : vector<4xi64>
    %k44 = arith.constant dense<44> : vector<4xi64>
    %k45 = arith.constant dense<45> : vector<4xi64>
    %k55 = arith.constant dense<55> : vector<4xi64>
    %k56 = arith.constant dense<56> : vector<4xi64>
    %k61 = arith.constant dense<61> : vector<4xi64>
    %k62 = arith.constant dense<62> : vector<4xi64>
    %rc = llvm.mlir.addressof @kc_rc : !llvm.ptr
    %p0 = llvm.getelementptr %st[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %i0 = llvm.load %p0 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p1 = llvm.getelementptr %st[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %i1 = llvm.load %p1 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p2 = llvm.getelementptr %st[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %i2 = llvm.load %p2 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p3 = llvm.getelementptr %st[12] : (!llvm.ptr) -> !llvm.ptr, i64
    %i3 = llvm.load %p3 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p4 = llvm.getelementptr %st[16] : (!llvm.ptr) -> !llvm.ptr, i64
    %i4 = llvm.load %p4 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p5 = llvm.getelementptr %st[20] : (!llvm.ptr) -> !llvm.ptr, i64
    %i5 = llvm.load %p5 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p6 = llvm.getelementptr %st[24] : (!llvm.ptr) -> !llvm.ptr, i64
    %i6 = llvm.load %p6 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p7 = llvm.getelementptr %st[28] : (!llvm.ptr) -> !llvm.ptr, i64
    %i7 = llvm.load %p7 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p8 = llvm.getelementptr %st[32] : (!llvm.ptr) -> !llvm.ptr, i64
    %i8 = llvm.load %p8 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p9 = llvm.getelementptr %st[36] : (!llvm.ptr) -> !llvm.ptr, i64
    %i9 = llvm.load %p9 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p10 = llvm.getelementptr %st[40] : (!llvm.ptr) -> !llvm.ptr, i64
    %i10 = llvm.load %p10 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p11 = llvm.getelementptr %st[44] : (!llvm.ptr) -> !llvm.ptr, i64
    %i11 = llvm.load %p11 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p12 = llvm.getelementptr %st[48] : (!llvm.ptr) -> !llvm.ptr, i64
    %i12 = llvm.load %p12 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p13 = llvm.getelementptr %st[52] : (!llvm.ptr) -> !llvm.ptr, i64
    %i13 = llvm.load %p13 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p14 = llvm.getelementptr %st[56] : (!llvm.ptr) -> !llvm.ptr, i64
    %i14 = llvm.load %p14 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p15 = llvm.getelementptr %st[60] : (!llvm.ptr) -> !llvm.ptr, i64
    %i15 = llvm.load %p15 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p16 = llvm.getelementptr %st[64] : (!llvm.ptr) -> !llvm.ptr, i64
    %i16 = llvm.load %p16 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p17 = llvm.getelementptr %st[68] : (!llvm.ptr) -> !llvm.ptr, i64
    %i17 = llvm.load %p17 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p18 = llvm.getelementptr %st[72] : (!llvm.ptr) -> !llvm.ptr, i64
    %i18 = llvm.load %p18 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p19 = llvm.getelementptr %st[76] : (!llvm.ptr) -> !llvm.ptr, i64
    %i19 = llvm.load %p19 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p20 = llvm.getelementptr %st[80] : (!llvm.ptr) -> !llvm.ptr, i64
    %i20 = llvm.load %p20 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p21 = llvm.getelementptr %st[84] : (!llvm.ptr) -> !llvm.ptr, i64
    %i21 = llvm.load %p21 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p22 = llvm.getelementptr %st[88] : (!llvm.ptr) -> !llvm.ptr, i64
    %i22 = llvm.load %p22 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p23 = llvm.getelementptr %st[92] : (!llvm.ptr) -> !llvm.ptr, i64
    %i23 = llvm.load %p23 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %p24 = llvm.getelementptr %st[96] : (!llvm.ptr) -> !llvm.ptr, i64
    %i24 = llvm.load %p24 {alignment = 32 : i64} : !llvm.ptr -> vector<4xi64>
    %f:25 = scf.for %r = %c0 to %c24 step %c1 iter_args(%a0 = %i0, %a1 = %i1, %a2 = %i2, %a3 = %i3, %a4 = %i4, %a5 = %i5, %a6 = %i6, %a7 = %i7, %a8 = %i8, %a9 = %i9, %a10 = %i10, %a11 = %i11, %a12 = %i12, %a13 = %i13, %a14 = %i14, %a15 = %i15, %a16 = %i16, %a17 = %i17, %a18 = %i18, %a19 = %i19, %a20 = %i20, %a21 = %i21, %a22 = %i22, %a23 = %i23, %a24 = %i24) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>) : i64 {
      %s0a = arith.xori %a0, %a5 : vector<4xi64>
      %s0b = arith.xori %a10, %a15 : vector<4xi64>
      %s0c = arith.xori %s0a, %s0b : vector<4xi64>
      %s0 = arith.xori %s0c, %a20 : vector<4xi64>
      %s1a = arith.xori %a1, %a6 : vector<4xi64>
      %s1b = arith.xori %a11, %a16 : vector<4xi64>
      %s1c = arith.xori %s1a, %s1b : vector<4xi64>
      %s1 = arith.xori %s1c, %a21 : vector<4xi64>
      %s2a = arith.xori %a2, %a7 : vector<4xi64>
      %s2b = arith.xori %a12, %a17 : vector<4xi64>
      %s2c = arith.xori %s2a, %s2b : vector<4xi64>
      %s2 = arith.xori %s2c, %a22 : vector<4xi64>
      %s3a = arith.xori %a3, %a8 : vector<4xi64>
      %s3b = arith.xori %a13, %a18 : vector<4xi64>
      %s3c = arith.xori %s3a, %s3b : vector<4xi64>
      %s3 = arith.xori %s3c, %a23 : vector<4xi64>
      %s4a = arith.xori %a4, %a9 : vector<4xi64>
      %s4b = arith.xori %a14, %a19 : vector<4xi64>
      %s4c = arith.xori %s4a, %s4b : vector<4xi64>
      %s4 = arith.xori %s4c, %a24 : vector<4xi64>
      %r0 = llvm.intr.fshl(%s1, %s1, %k1) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %d0 = arith.xori %s4, %r0 : vector<4xi64>
      %r1 = llvm.intr.fshl(%s2, %s2, %k1) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %d1 = arith.xori %s0, %r1 : vector<4xi64>
      %r2 = llvm.intr.fshl(%s3, %s3, %k1) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %d2 = arith.xori %s1, %r2 : vector<4xi64>
      %r3 = llvm.intr.fshl(%s4, %s4, %k1) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %d3 = arith.xori %s2, %r3 : vector<4xi64>
      %r4 = llvm.intr.fshl(%s0, %s0, %k1) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %d4 = arith.xori %s3, %r4 : vector<4xi64>
      %e0 = arith.xori %a0, %d0 : vector<4xi64>
      %e1 = arith.xori %a1, %d1 : vector<4xi64>
      %b10 = llvm.intr.fshl(%e1, %e1, %k1) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e2 = arith.xori %a2, %d2 : vector<4xi64>
      %b20 = llvm.intr.fshl(%e2, %e2, %k62) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e3 = arith.xori %a3, %d3 : vector<4xi64>
      %b5 = llvm.intr.fshl(%e3, %e3, %k28) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e4 = arith.xori %a4, %d4 : vector<4xi64>
      %b15 = llvm.intr.fshl(%e4, %e4, %k27) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e5 = arith.xori %a5, %d0 : vector<4xi64>
      %b16 = llvm.intr.fshl(%e5, %e5, %k36) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e6 = arith.xori %a6, %d1 : vector<4xi64>
      %b1 = llvm.intr.fshl(%e6, %e6, %k44) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e7 = arith.xori %a7, %d2 : vector<4xi64>
      %b11 = llvm.intr.fshl(%e7, %e7, %k6) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e8 = arith.xori %a8, %d3 : vector<4xi64>
      %b21 = llvm.intr.fshl(%e8, %e8, %k55) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e9 = arith.xori %a9, %d4 : vector<4xi64>
      %b6 = llvm.intr.fshl(%e9, %e9, %k20) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e10 = arith.xori %a10, %d0 : vector<4xi64>
      %b7 = llvm.intr.fshl(%e10, %e10, %k3) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e11 = arith.xori %a11, %d1 : vector<4xi64>
      %b17 = llvm.intr.fshl(%e11, %e11, %k10) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e12 = arith.xori %a12, %d2 : vector<4xi64>
      %b2 = llvm.intr.fshl(%e12, %e12, %k43) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e13 = arith.xori %a13, %d3 : vector<4xi64>
      %b12 = llvm.intr.fshl(%e13, %e13, %k25) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e14 = arith.xori %a14, %d4 : vector<4xi64>
      %b22 = llvm.intr.fshl(%e14, %e14, %k39) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e15 = arith.xori %a15, %d0 : vector<4xi64>
      %b23 = llvm.intr.fshl(%e15, %e15, %k41) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e16 = arith.xori %a16, %d1 : vector<4xi64>
      %b8 = llvm.intr.fshl(%e16, %e16, %k45) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e17 = arith.xori %a17, %d2 : vector<4xi64>
      %b18 = llvm.intr.fshl(%e17, %e17, %k15) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e18 = arith.xori %a18, %d3 : vector<4xi64>
      %b3 = llvm.intr.fshl(%e18, %e18, %k21) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e19 = arith.xori %a19, %d4 : vector<4xi64>
      %b13 = llvm.intr.fshl(%e19, %e19, %k8) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e20 = arith.xori %a20, %d0 : vector<4xi64>
      %b14 = llvm.intr.fshl(%e20, %e20, %k18) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e21 = arith.xori %a21, %d1 : vector<4xi64>
      %b24 = llvm.intr.fshl(%e21, %e21, %k2) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e22 = arith.xori %a22, %d2 : vector<4xi64>
      %b9 = llvm.intr.fshl(%e22, %e22, %k61) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e23 = arith.xori %a23, %d3 : vector<4xi64>
      %b19 = llvm.intr.fshl(%e23, %e23, %k56) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %e24 = arith.xori %a24, %d4 : vector<4xi64>
      %b4 = llvm.intr.fshl(%e24, %e24, %k14) : (vector<4xi64>, vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %n0 = arith.xori %b1, %km1 : vector<4xi64>
      %t0 = arith.andi %n0, %b2 : vector<4xi64>
      %x0 = arith.xori %e0, %t0 : vector<4xi64>
      %n1 = arith.xori %b2, %km1 : vector<4xi64>
      %t1 = arith.andi %n1, %b3 : vector<4xi64>
      %x1 = arith.xori %b1, %t1 : vector<4xi64>
      %n2 = arith.xori %b3, %km1 : vector<4xi64>
      %t2 = arith.andi %n2, %b4 : vector<4xi64>
      %x2 = arith.xori %b2, %t2 : vector<4xi64>
      %n3 = arith.xori %b4, %km1 : vector<4xi64>
      %t3 = arith.andi %n3, %e0 : vector<4xi64>
      %x3 = arith.xori %b3, %t3 : vector<4xi64>
      %n4 = arith.xori %e0, %km1 : vector<4xi64>
      %t4 = arith.andi %n4, %b1 : vector<4xi64>
      %x4 = arith.xori %b4, %t4 : vector<4xi64>
      %n5 = arith.xori %b6, %km1 : vector<4xi64>
      %t5 = arith.andi %n5, %b7 : vector<4xi64>
      %x5 = arith.xori %b5, %t5 : vector<4xi64>
      %n6 = arith.xori %b7, %km1 : vector<4xi64>
      %t6 = arith.andi %n6, %b8 : vector<4xi64>
      %x6 = arith.xori %b6, %t6 : vector<4xi64>
      %n7 = arith.xori %b8, %km1 : vector<4xi64>
      %t7 = arith.andi %n7, %b9 : vector<4xi64>
      %x7 = arith.xori %b7, %t7 : vector<4xi64>
      %n8 = arith.xori %b9, %km1 : vector<4xi64>
      %t8 = arith.andi %n8, %b5 : vector<4xi64>
      %x8 = arith.xori %b8, %t8 : vector<4xi64>
      %n9 = arith.xori %b5, %km1 : vector<4xi64>
      %t9 = arith.andi %n9, %b6 : vector<4xi64>
      %x9 = arith.xori %b9, %t9 : vector<4xi64>
      %n10 = arith.xori %b11, %km1 : vector<4xi64>
      %t10 = arith.andi %n10, %b12 : vector<4xi64>
      %x10 = arith.xori %b10, %t10 : vector<4xi64>
      %n11 = arith.xori %b12, %km1 : vector<4xi64>
      %t11 = arith.andi %n11, %b13 : vector<4xi64>
      %x11 = arith.xori %b11, %t11 : vector<4xi64>
      %n12 = arith.xori %b13, %km1 : vector<4xi64>
      %t12 = arith.andi %n12, %b14 : vector<4xi64>
      %x12 = arith.xori %b12, %t12 : vector<4xi64>
      %n13 = arith.xori %b14, %km1 : vector<4xi64>
      %t13 = arith.andi %n13, %b10 : vector<4xi64>
      %x13 = arith.xori %b13, %t13 : vector<4xi64>
      %n14 = arith.xori %b10, %km1 : vector<4xi64>
      %t14 = arith.andi %n14, %b11 : vector<4xi64>
      %x14 = arith.xori %b14, %t14 : vector<4xi64>
      %n15 = arith.xori %b16, %km1 : vector<4xi64>
      %t15 = arith.andi %n15, %b17 : vector<4xi64>
      %x15 = arith.xori %b15, %t15 : vector<4xi64>
      %n16 = arith.xori %b17, %km1 : vector<4xi64>
      %t16 = arith.andi %n16, %b18 : vector<4xi64>
      %x16 = arith.xori %b16, %t16 : vector<4xi64>
      %n17 = arith.xori %b18, %km1 : vector<4xi64>
      %t17 = arith.andi %n17, %b19 : vector<4xi64>
      %x17 = arith.xori %b17, %t17 : vector<4xi64>
      %n18 = arith.xori %b19, %km1 : vector<4xi64>
      %t18 = arith.andi %n18, %b15 : vector<4xi64>
      %x18 = arith.xori %b18, %t18 : vector<4xi64>
      %n19 = arith.xori %b15, %km1 : vector<4xi64>
      %t19 = arith.andi %n19, %b16 : vector<4xi64>
      %x19 = arith.xori %b19, %t19 : vector<4xi64>
      %n20 = arith.xori %b21, %km1 : vector<4xi64>
      %t20 = arith.andi %n20, %b22 : vector<4xi64>
      %x20 = arith.xori %b20, %t20 : vector<4xi64>
      %n21 = arith.xori %b22, %km1 : vector<4xi64>
      %t21 = arith.andi %n21, %b23 : vector<4xi64>
      %x21 = arith.xori %b21, %t21 : vector<4xi64>
      %n22 = arith.xori %b23, %km1 : vector<4xi64>
      %t22 = arith.andi %n22, %b24 : vector<4xi64>
      %x22 = arith.xori %b22, %t22 : vector<4xi64>
      %n23 = arith.xori %b24, %km1 : vector<4xi64>
      %t23 = arith.andi %n23, %b20 : vector<4xi64>
      %x23 = arith.xori %b23, %t23 : vector<4xi64>
      %n24 = arith.xori %b20, %km1 : vector<4xi64>
      %t24 = arith.andi %n24, %b21 : vector<4xi64>
      %x24 = arith.xori %b24, %t24 : vector<4xi64>
      %rcp = llvm.getelementptr %rc[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rcv = llvm.load %rcp : !llvm.ptr -> i64
      %rcb = vector.broadcast %rcv : i64 to vector<4xi64>
      %y0 = arith.xori %x0, %rcb : vector<4xi64>
      scf.yield %y0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %x8, %x9, %x10, %x11, %x12, %x13, %x14, %x15, %x16, %x17, %x18, %x19, %x20, %x21, %x22, %x23, %x24 : vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>
    }
    llvm.store %f#0, %p0 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#1, %p1 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#2, %p2 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#3, %p3 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#4, %p4 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#5, %p5 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#6, %p6 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#7, %p7 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#8, %p8 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#9, %p9 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#10, %p10 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#11, %p11 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#12, %p12 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#13, %p13 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#14, %p14 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#15, %p15 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#16, %p16 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#17, %p17 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#18, %p18 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#19, %p19 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#20, %p20 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#21, %p21 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#22, %p22 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#23, %p23 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %f#24, %p24 {alignment = 32 : i64} : vector<4xi64>, !llvm.ptr
    return
  }

  func.func private @kx4_perm_avx2(%st: !llvm.ptr) attributes {llvm.target_features = #llvm.target_features<["+avx", "+avx2"]>} {
    func.call @kx4_perm(%st) : (!llvm.ptr) -> ()
    return
  }

  // Keccak-f[1600] on the four interleaved states at st.
  func.func private @kx4_permute(%st: !llvm.ptr) {
    %hw = func.call @crypto_avx2() : () -> i1
    scf.if %hw {
      func.call @kx4_perm_avx2(%st) : (!llvm.ptr) -> ()
    } else {
      func.call @kx4_perm(%st) : (!llvm.ptr) -> ()
    }
    return
  }

  // Resets the sponge: zero lanes, rate in bytes, domain byte `ds`.
  func.func @keccak_init(%st: !llvm.ptr, %rate: i64, %ds: i64) {
    %c0 = arith.constant 0 : i64
    %z = arith.constant 0 : i8
    %n = arith.constant 208 : i64
    "llvm.intr.memset"(%st, %z, %n) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %rp = llvm.getelementptr %st[26] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %rate, %rp : i64, !llvm.ptr
    %mp = llvm.getelementptr %st[27] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ds, %mp : i64, !llvm.ptr
    return
  }

  func.func @shake128_init(%st: !llvm.ptr) {
    %r = arith.constant 168 : i64
    %d = arith.constant 31 : i64
    func.call @keccak_init(%st, %r, %d) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @shake256_init(%st: !llvm.ptr) {
    %r = arith.constant 136 : i64
    %d = arith.constant 31 : i64
    func.call @keccak_init(%st, %r, %d) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // XORs `len` bytes into the rate, permuting whenever the rate fills; a
  // whole block at a block boundary is XORed lane by lane.
  func.func @keccak_absorb(%st: !llvm.ptr, %in: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %pp = llvm.getelementptr %st[25] : (!llvm.ptr) -> !llvm.ptr, i64
    %rp = llvm.getelementptr %st[26] : (!llvm.ptr) -> !llvm.ptr, i64
    %rate = llvm.load %rp : !llvm.ptr -> i64
    %words = arith.shrui %rate, %c3 : i64
    %pos0 = llvm.load %pp : !llvm.ptr -> i64
    %r:2 = scf.while (%i = %c0, %p = %pos0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %len : i64
      scf.condition(%more) %i, %p : i64, i64
    } do {
    ^bb0(%i: i64, %p: i64):
      %left = arith.subi %len, %i : i64
      %at0 = arith.cmpi eq, %p, %c0 : i64
      %big = arith.cmpi uge, %left, %rate : i64
      %blk = arith.andi %at0, %big : i1
      %n:2 = scf.if %blk -> (i64, i64) {
        %src = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.for %k = %c0 to %words step %c1 : i64 {
          %sp = llvm.getelementptr %src[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> i64
          %dp = llvm.getelementptr %st[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o = llvm.load %dp : !llvm.ptr -> i64
          %x = arith.xori %o, %v : i64
          llvm.store %x, %dp : i64, !llvm.ptr
        }
        func.call @keccak_f1600(%st) : (!llvm.ptr) -> ()
        %i2 = arith.addi %i, %rate : i64
        scf.yield %i2, %c0 : i64, i64
      } else {
        %sp = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %sp : !llvm.ptr -> i8
        %dp = llvm.getelementptr %st[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %o = llvm.load %dp : !llvm.ptr -> i8
        %x = arith.xori %o, %v : i8
        llvm.store %x, %dp : i8, !llvm.ptr
        %p1 = arith.addi %p, %c1 : i64
        %full = arith.cmpi eq, %p1, %rate : i64
        scf.if %full {
          func.call @keccak_f1600(%st) : (!llvm.ptr) -> ()
        }
        %pn = arith.select %full, %c0, %p1 : i64
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %pn : i64, i64
      }
      scf.yield %n#0, %n#1 : i64, i64
    }
    llvm.store %r#1, %pp : i64, !llvm.ptr
    return
  }

  // Produces `len` output bytes; the first call pads (ds byte, final 0x80).
  // A whole block at a block boundary is copied at once.
  func.func @keccak_squeeze(%st: !llvm.ptr, %out: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %h80 = arith.constant -128 : i8
    %pp = llvm.getelementptr %st[25] : (!llvm.ptr) -> !llvm.ptr, i64
    %rp = llvm.getelementptr %st[26] : (!llvm.ptr) -> !llvm.ptr, i64
    %mp = llvm.getelementptr %st[27] : (!llvm.ptr) -> !llvm.ptr, i64
    %rate = llvm.load %rp : !llvm.ptr -> i64
    %mode = llvm.load %mp : !llvm.ptr -> i64
    %sq = arith.andi %mode, %c256 : i64
    %absorbing = arith.cmpi eq, %sq, %c0 : i64
    scf.if %absorbing {
      %pos = llvm.load %pp : !llvm.ptr -> i64
      %ds = arith.trunci %mode : i64 to i8
      %dp = llvm.getelementptr %st[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %o = llvm.load %dp : !llvm.ptr -> i8
      %x = arith.xori %o, %ds : i8
      llvm.store %x, %dp : i8, !llvm.ptr
      %last = arith.subi %rate, %c1 : i64
      %lp = llvm.getelementptr %st[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lo = llvm.load %lp : !llvm.ptr -> i8
      %lx = arith.xori %lo, %h80 : i8
      llvm.store %lx, %lp : i8, !llvm.ptr
      func.call @keccak_f1600(%st) : (!llvm.ptr) -> ()
      llvm.store %c0, %pp : i64, !llvm.ptr
      %m1 = arith.ori %mode, %c256 : i64
      llvm.store %m1, %mp : i64, !llvm.ptr
    }
    %pos0 = llvm.load %pp : !llvm.ptr -> i64
    %r:2 = scf.while (%i = %c0, %p = %pos0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %len : i64
      scf.condition(%more) %i, %p : i64, i64
    } do {
    ^bb0(%i: i64, %p: i64):
      %left = arith.subi %len, %i : i64
      %empty = arith.cmpi eq, %p, %rate : i64
      %big = arith.cmpi uge, %left, %rate : i64
      %blk = arith.andi %empty, %big : i1
      %n:2 = scf.if %blk -> (i64, i64) {
        func.call @keccak_f1600(%st) : (!llvm.ptr) -> ()
        %dst = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        "llvm.intr.memcpy"(%dst, %st, %rate) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %i2 = arith.addi %i, %rate : i64
        scf.yield %i2, %rate : i64, i64
      } else {
        scf.if %empty {
          func.call @keccak_f1600(%st) : (!llvm.ptr) -> ()
        }
        %q = arith.select %empty, %c0, %p : i64
        %sp = llvm.getelementptr %st[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %sp : !llvm.ptr -> i8
        %dp = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v, %dp : i8, !llvm.ptr
        %q1 = arith.addi %q, %c1 : i64
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %q1 : i64, i64
      }
      scf.yield %n#0, %n#1 : i64, i64
    }
    llvm.store %r#1, %pp : i64, !llvm.ptr
    return
  }

  func.func private @oneshot(%rate: i64, %ds: i64, %out: !llvm.ptr, %outlen: i64, %in: !llvm.ptr, %inlen: i64) {
    %n1 = arith.constant 1 : i32
    %st = llvm.alloca %n1 x !llvm.array<28 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    func.call @keccak_init(%st, %rate, %ds) : (!llvm.ptr, i64, i64) -> ()
    func.call @keccak_absorb(%st, %in, %inlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @keccak_squeeze(%st, %out, %outlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // sha3_256(out[32], in, len)
  func.func @sha3_256(%out: !llvm.ptr, %in: !llvm.ptr, %len: i64) {
    %r = arith.constant 136 : i64
    %d = arith.constant 6 : i64
    %n = arith.constant 32 : i64
    func.call @oneshot(%r, %d, %out, %n, %in, %len) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // sha3_512(out[64], in, len)
  func.func @sha3_512(%out: !llvm.ptr, %in: !llvm.ptr, %len: i64) {
    %r = arith.constant 72 : i64
    %d = arith.constant 6 : i64
    %n = arith.constant 64 : i64
    func.call @oneshot(%r, %d, %out, %n, %in, %len) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // shake256(out, outlen, in, inlen)
  func.func @shake256(%out: !llvm.ptr, %outlen: i64, %in: !llvm.ptr, %len: i64) {
    %r = arith.constant 136 : i64
    %d = arith.constant 31 : i64
    func.call @oneshot(%r, %d, %out, %outlen, %in, %len) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  //===-- 4-way sponges -------------------------------------------------===//

  // Byte b of instance j in the interleaved state.
  func.func private @kx4_byte(%st: !llvm.ptr, %j: i64, %b: i64) -> !llvm.ptr {
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %lane = arith.shrui %b, %c3 : i64
    %lo = arith.andi %b, %c7 : i64
    %j8 = arith.shli %j, %c3 : i64
    %l32 = arith.shli %lane, %c5 : i64
    %o0 = arith.addi %l32, %j8 : i64
    %o = arith.addi %o0, %lo : i64
    %p = llvm.getelementptr %st[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @keccak_x4_absorb_once(%st: !llvm.ptr, %in0: !llvm.ptr, %in1: !llvm.ptr, %in2: !llvm.ptr, %in3: !llvm.ptr, %len: i64, %rate: i64, %ds: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %n800 = arith.constant 800 : i64
    %z8 = arith.constant 0 : i8
    %h80 = arith.constant -128 : i8
    "llvm.intr.memset"(%st, %z8, %n800) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %ins = llvm.alloca %c4 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %in0, %ins : !llvm.ptr, !llvm.ptr
    %ip1 = llvm.getelementptr %ins[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %in1, %ip1 : !llvm.ptr, !llvm.ptr
    %ip2 = llvm.getelementptr %ins[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %in2, %ip2 : !llvm.ptr, !llvm.ptr
    %ip3 = llvm.getelementptr %ins[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %in3, %ip3 : !llvm.ptr, !llvm.ptr
    %words = arith.shrui %rate, %c3 : i64
    %nfull = arith.divui %len, %rate : i64
    scf.for %b = %c0 to %nfull step %c1 : i64 {
      %boff = arith.muli %b, %rate : i64
      scf.for %j = %c0 to %c4 step %c1 : i64 {
        %pj = llvm.getelementptr %ins[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %src0 = llvm.load %pj : !llvm.ptr -> !llvm.ptr
        %src = llvm.getelementptr %src0[%boff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.for %k = %c0 to %words step %c1 : i64 {
          %sp = llvm.getelementptr %src[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> i64
          %k4 = arith.muli %k, %c4 : i64
          %li = arith.addi %k4, %j : i64
          %dp = llvm.getelementptr %st[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o = llvm.load %dp : !llvm.ptr -> i64
          %x = arith.xori %o, %v : i64
          llvm.store %x, %dp : i64, !llvm.ptr
        }
      }
      func.call @kx4_permute(%st) : (!llvm.ptr) -> ()
    }
    %done = arith.muli %nfull, %rate : i64
    %rem = arith.subi %len, %done : i64
    %ds8 = arith.trunci %ds : i64 to i8
    %last = arith.subi %rate, %c1 : i64
    scf.for %j = %c0 to %c4 step %c1 : i64 {
      %pj = llvm.getelementptr %ins[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %src0 = llvm.load %pj : !llvm.ptr -> !llvm.ptr
      %src = llvm.getelementptr %src0[%done] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %t = %c0 to %rem step %c1 : i64 {
        %sp = llvm.getelementptr %src[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %sp : !llvm.ptr -> i8
        %dp = func.call @kx4_byte(%st, %j, %t) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %o = llvm.load %dp : !llvm.ptr -> i8
        %x = arith.xori %o, %v : i8
        llvm.store %x, %dp : i8, !llvm.ptr
      }
      %pd = func.call @kx4_byte(%st, %j, %rem) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %od = llvm.load %pd : !llvm.ptr -> i8
      %xd = arith.xori %od, %ds8 : i8
      llvm.store %xd, %pd : i8, !llvm.ptr
      %pl = func.call @kx4_byte(%st, %j, %last) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %ol = llvm.load %pl : !llvm.ptr -> i8
      %xl = arith.xori %ol, %h80 : i8
      llvm.store %xl, %pl : i8, !llvm.ptr
    }
    return
  }

  func.func @keccak_x4_squeezeblocks(%st: !llvm.ptr, %out0: !llvm.ptr, %out1: !llvm.ptr, %out2: !llvm.ptr, %out3: !llvm.ptr, %nblocks: i64, %rate: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %outs = llvm.alloca %c4 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %out0, %outs : !llvm.ptr, !llvm.ptr
    %op1 = llvm.getelementptr %outs[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %out1, %op1 : !llvm.ptr, !llvm.ptr
    %op2 = llvm.getelementptr %outs[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %out2, %op2 : !llvm.ptr, !llvm.ptr
    %op3 = llvm.getelementptr %outs[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %out3, %op3 : !llvm.ptr, !llvm.ptr
    %words = arith.shrui %rate, %c3 : i64
    scf.for %b = %c0 to %nblocks step %c1 : i64 {
      func.call @kx4_permute(%st) : (!llvm.ptr) -> ()
      %boff = arith.muli %b, %rate : i64
      scf.for %j = %c0 to %c4 step %c1 : i64 {
        %pj = llvm.getelementptr %outs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %dst0 = llvm.load %pj : !llvm.ptr -> !llvm.ptr
        %dst = llvm.getelementptr %dst0[%boff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.for %k = %c0 to %words step %c1 : i64 {
          %k4 = arith.muli %k, %c4 : i64
          %li = arith.addi %k4, %j : i64
          %sp = llvm.getelementptr %st[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %sp : !llvm.ptr -> i64
          %dp = llvm.getelementptr %dst[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %v, %dp {alignment = 1 : i64} : i64, !llvm.ptr
        }
      }
    }
    return
  }
}
