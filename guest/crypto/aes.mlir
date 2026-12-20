// AES block cipher (FIPS-197) and its counter mode, with the implementation
// chosen by the CPU (core/cpufeat.mlir, spec §19.2, §42.7):
//   VAES       VAESENC on 256-bit registers (two blocks per instruction),
//              eight independent counter blocks in flight, when the CPU
//              has VAES and AVX2 and the OS enabled the YMM state;
//   AES-NI     AESENC on eight independent 128-bit blocks;
//   bitsliced  constant-time software AES without AES-NI: the 64-bit
//              bitsliced representation of Käsper & Schwabe ("Faster and
//              Timing-Attack Resistant AES-GCM", CHES 2009) as laid out by
//              T. Pornin's BearSSL aes_ct64 (four blocks per 8 x 64-bit
//              state), with the 113-gate S-box circuit of Boyar & Peralta
//              ("A new combinational logic minimization technique with
//              applications to cryptology", SEA 2010, eprint 2009/191).
//              Only AND/XOR/shift operations: no secret-indexed table and
//              no secret-dependent branch.
// AES rounds on independent blocks pipeline (AESENC latency 3-4 cycles,
// throughput 1-2 per cycle), so counter mode runs eight blocks at a time
// instead of one dependent chain.
//
// A key object holds the schedule expanded once per key, the same for
// every implementation:
//     0  encryption round keys rk[0..Nr] as FIPS-197 words  (15 x 16 B max)
//   240  Nr (i64): 10, 12 or 14 for 128-, 192- and 256-bit keys
// AES_KEY_BYTES = 248.  Keys, inputs and outputs may be unaligned.  Only
// the forward cipher exists: every mode in the OS (GCM, GCM-SIV, QUIC
// header protection) encrypts the counter or sample, so no inverse
// schedule is kept.  The bitsliced path derives its bitsliced round keys
// (8 x 64-bit words per round) from rk on the stack per call and wipes
// them.
//
//   aes_key_init(ks, key, key_len) -> i64   0, or -1 for a bad key length
//   aes_encrypt_block(ks, out, in)          one 16-byte block
//   aes_encrypt8(ks, in, out)               eight independent blocks
//                                           (128 bytes; in may equal out)
//   aes_ctr32_xor(ks, iv, ctr, in, out, len)
//       out = in XOR AES-CTR keystream of the counter blocks
//       iv[0..12) || BE32(ctr), BE32(ctr + 1), ... (SP 800-38D inc32: the
//       counter wraps modulo 2^32); in may equal out
//
// Key expansion follows FIPS-197 §5.2 word by word; SubWord is AESENCLAST
// on a register whose four columns hold the word (ShiftRows is then the
// identity) or the bitsliced S-box.  Costs: O(1) per block on every path;
// counter mode O(len) with one 128-byte (bitsliced: 64-byte) stack buffer
// for the final partial group; the bitsliced path O(Nr) extra per call to
// slice the round keys (960 bytes of stack).
module {
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @cpu_features() -> i64

  func.func private @has(%bit: i64) -> i1 {
    %f = func.call @cpu_features() : () -> i64
    %a = arith.andi %f, %bit : i64
    %c0 = arith.constant 0 : i64
    %r = arith.cmpi ne, %a, %c0 : i64
    return %r : i1
  }

  // VAES and AVX2 both present (the VEX-encoded 256-bit path).
  func.func private @use_vaes() -> i1 {
    %v = layout.constant @CPUF_VAES
    %a = layout.constant @CPUF_AVX2
    %b = arith.ori %v, %a : i64
    %f = func.call @cpu_features() : () -> i64
    %m = arith.andi %f, %b : i64
    %r = arith.cmpi eq, %m, %b : i64
    return %r : i1
  }

  func.func private @use_aesni() -> i1 {
    %b = layout.constant @CPUF_AESNI
    %r = func.call @has(%b) : (i64) -> i1
    return %r : i1
  }

  //===-- AES-NI --------------------------------------------------------===//

  // SubWord(w): S-box applied to each byte of w.
  llvm.func internal @sub_word_ni(%w: i32) -> i32 attributes {target_features = #llvm.target_features<["+aes"]>} {
    %v = vector.broadcast %w : i32 to vector<4xi32>
    %b = llvm.bitcast %v : vector<4xi32> to vector<2xi64>
    %z = arith.constant dense<0> : vector<2xi64>
    %r = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%b, %z) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %r4 = llvm.bitcast %r : vector<2xi64> to vector<4xi32>
    %c0 = arith.constant 0 : i32
    %e = llvm.extractelement %r4[%c0 : i32] : vector<4xi32>
    llvm.return %e : i32
  }

  llvm.func internal @block_ni(%ks: !llvm.ptr, %out: !llvm.ptr, %in: !llvm.ptr) attributes {target_features = #llvm.target_features<["+aes"]>} {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %np = llvm.getelementptr %ks[30] : (!llvm.ptr) -> !llvm.ptr, i64
    %nr = llvm.load %np {alignment = 8 : i64} : !llvm.ptr -> i64
    %x = llvm.load %in {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %k0 = llvm.load %ks {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %s0 = llvm.xor %x, %k0 : vector<2xi64>
    %s = scf.for %r = %c1 to %nr step %c1 iter_args(%st = %s0) -> (vector<2xi64>) : i64 {
      %o = arith.muli %r, %c16 : i64
      %kp = llvm.getelementptr %ks[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k = llvm.load %kp {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %n = llvm.call_intrinsic "llvm.x86.aesni.aesenc"(%st, %k) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      scf.yield %n : vector<2xi64>
    }
    %lo = arith.muli %nr, %c16 : i64
    %lp = llvm.getelementptr %ks[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %kl = llvm.load %lp {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %y = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%s, %kl) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    llvm.store %y, %out {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.return
  }

  // Encrypts the eight blocks b0..b7 (independent AESENC chains).
  llvm.func internal @enc8_ni(%ks: !llvm.ptr, %b0: vector<2xi64>, %b1: vector<2xi64>, %b2: vector<2xi64>, %b3: vector<2xi64>, %b4: vector<2xi64>, %b5: vector<2xi64>, %b6: vector<2xi64>, %b7: vector<2xi64>, %out: !llvm.ptr) attributes {target_features = #llvm.target_features<["+aes"]>} {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %np = llvm.getelementptr %ks[30] : (!llvm.ptr) -> !llvm.ptr, i64
    %nr = llvm.load %np {alignment = 8 : i64} : !llvm.ptr -> i64
    %k0 = llvm.load %ks {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %s0 = llvm.xor %b0, %k0 : vector<2xi64>
    %s1 = llvm.xor %b1, %k0 : vector<2xi64>
    %s2 = llvm.xor %b2, %k0 : vector<2xi64>
    %s3 = llvm.xor %b3, %k0 : vector<2xi64>
    %s4 = llvm.xor %b4, %k0 : vector<2xi64>
    %s5 = llvm.xor %b5, %k0 : vector<2xi64>
    %s6 = llvm.xor %b6, %k0 : vector<2xi64>
    %s7 = llvm.xor %b7, %k0 : vector<2xi64>
    %r:8 = scf.for %r = %c1 to %nr step %c1 iter_args(%t0 = %s0, %t1 = %s1, %t2 = %s2, %t3 = %s3, %t4 = %s4, %t5 = %s5, %t6 = %s6, %t7 = %s7) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) : i64 {
      %o = arith.muli %r, %c16 : i64
      %kp = llvm.getelementptr %ks[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k = llvm.load %kp {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %n0 = llvm.call_intrinsic "llvm.x86.aesni.aesenc"(%t0, %k) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %n1 = llvm.call_intrinsic "llvm.x86.aesni.aesenc"(%t1, %k) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %n2 = llvm.call_intrinsic "llvm.x86.aesni.aesenc"(%t2, %k) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %n3 = llvm.call_intrinsic "llvm.x86.aesni.aesenc"(%t3, %k) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %n4 = llvm.call_intrinsic "llvm.x86.aesni.aesenc"(%t4, %k) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %n5 = llvm.call_intrinsic "llvm.x86.aesni.aesenc"(%t5, %k) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %n6 = llvm.call_intrinsic "llvm.x86.aesni.aesenc"(%t6, %k) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %n7 = llvm.call_intrinsic "llvm.x86.aesni.aesenc"(%t7, %k) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      scf.yield %n0, %n1, %n2, %n3, %n4, %n5, %n6, %n7 : vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>
    }
    %lo = arith.muli %nr, %c16 : i64
    %lp = llvm.getelementptr %ks[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %kl = llvm.load %lp {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %y0 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%r#0, %kl) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %y1 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%r#1, %kl) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %y2 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%r#2, %kl) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %y3 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%r#3, %kl) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %y4 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%r#4, %kl) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %y5 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%r#5, %kl) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %y6 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%r#6, %kl) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %y7 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast"(%r#7, %kl) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %o4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %o5 = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %o6 = llvm.getelementptr %out[6] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %o7 = llvm.getelementptr %out[7] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    llvm.store %y0, %out {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %y1, %o1 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %y2, %o2 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %y3, %o3 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %y4, %o4 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %y5, %o5 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %y6, %o6 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %y7, %o7 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.return
  }

  // 128 bytes at %src XOR the keystream of counters ctr..ctr+7 (counter
  // block cb = iv || 0 with the counter word in host order added) to %dst.
  llvm.func internal @ctr8_ni(%ks: !llvm.ptr, %cb: vector<4xi32>, %ctr: i32, %src: !llvm.ptr, %dst: !llvm.ptr) attributes {target_features = #llvm.target_features<["+aes"]>} {
    %one = llvm.mlir.constant(1 : i32) : i32
    %buf = llvm.alloca %one x !llvm.array<128 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %z = arith.constant dense<0> : vector<4xi32>
    %i3 = arith.constant 3 : i32
    %c0v = llvm.insertelement %ctr, %z[%i3 : i32] : vector<4xi32>
    %inc = arith.constant dense<[0, 0, 0, 1]> : vector<4xi32>
    %c1v = arith.addi %c0v, %inc : vector<4xi32>
    %c2v = arith.addi %c1v, %inc : vector<4xi32>
    %c3v = arith.addi %c2v, %inc : vector<4xi32>
    %c4v = arith.addi %c3v, %inc : vector<4xi32>
    %c5v = arith.addi %c4v, %inc : vector<4xi32>
    %c6v = arith.addi %c5v, %inc : vector<4xi32>
    %c7v = arith.addi %c6v, %inc : vector<4xi32>
    %e0 = llvm.intr.bswap(%c0v) : (vector<4xi32>) -> vector<4xi32>
    %e1 = llvm.intr.bswap(%c1v) : (vector<4xi32>) -> vector<4xi32>
    %e2 = llvm.intr.bswap(%c2v) : (vector<4xi32>) -> vector<4xi32>
    %e3 = llvm.intr.bswap(%c3v) : (vector<4xi32>) -> vector<4xi32>
    %e4 = llvm.intr.bswap(%c4v) : (vector<4xi32>) -> vector<4xi32>
    %e5 = llvm.intr.bswap(%c5v) : (vector<4xi32>) -> vector<4xi32>
    %e6 = llvm.intr.bswap(%c6v) : (vector<4xi32>) -> vector<4xi32>
    %e7 = llvm.intr.bswap(%c7v) : (vector<4xi32>) -> vector<4xi32>
    %f0 = arith.ori %cb, %e0 : vector<4xi32>
    %f1 = arith.ori %cb, %e1 : vector<4xi32>
    %f2 = arith.ori %cb, %e2 : vector<4xi32>
    %f3 = arith.ori %cb, %e3 : vector<4xi32>
    %f4 = arith.ori %cb, %e4 : vector<4xi32>
    %f5 = arith.ori %cb, %e5 : vector<4xi32>
    %f6 = arith.ori %cb, %e6 : vector<4xi32>
    %f7 = arith.ori %cb, %e7 : vector<4xi32>
    %b0 = llvm.bitcast %f0 : vector<4xi32> to vector<2xi64>
    %b1 = llvm.bitcast %f1 : vector<4xi32> to vector<2xi64>
    %b2 = llvm.bitcast %f2 : vector<4xi32> to vector<2xi64>
    %b3 = llvm.bitcast %f3 : vector<4xi32> to vector<2xi64>
    %b4 = llvm.bitcast %f4 : vector<4xi32> to vector<2xi64>
    %b5 = llvm.bitcast %f5 : vector<4xi32> to vector<2xi64>
    %b6 = llvm.bitcast %f6 : vector<4xi32> to vector<2xi64>
    %b7 = llvm.bitcast %f7 : vector<4xi32> to vector<2xi64>
    llvm.call @enc8_ni(%ks, %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7, %buf) : (!llvm.ptr, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, !llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, vector<2xi64>
      %kp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, vector<2xi64>
      %dp = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, vector<2xi64>
      %x = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %k = llvm.load %kp {alignment = 16 : i64} : !llvm.ptr -> vector<2xi64>
      %y = llvm.xor %x, %k : vector<2xi64>
      llvm.store %y, %dp {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    }
    %c128 = arith.constant 128 : i64
    llvm.call @ct_wipe(%buf, %c128) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  // Counter mode over n128 full 128-byte groups, then the tail; returns
  // nothing (the counter is not needed afterwards).
  llvm.func internal @ctr_ni(%ks: !llvm.ptr, %iv: !llvm.ptr, %ctr: i32, %in: !llvm.ptr, %out: !llvm.ptr, %len: i64) attributes {target_features = #llvm.target_features<["+aes"]>} {
    %z = arith.constant dense<0> : vector<4xi32>
    %cb = func.call @iv_vec4(%iv) : (!llvm.ptr) -> vector<4xi32>
    %c0 = arith.constant 0 : i64
    %c128 = arith.constant 128 : i64
    %c8i = arith.constant 8 : i32
    %m = arith.constant -128 : i64
    %full = arith.andi %len, %m : i64
    %next = scf.for %off = %c0 to %full step %c128 iter_args(%c = %ctr) -> (i32) : i64 {
      %sp = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dp = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @ctr8_ni(%ks, %cb, %c, %sp, %dp) : (!llvm.ptr, vector<4xi32>, i32, !llvm.ptr, !llvm.ptr) -> ()
      %n = arith.addi %c, %c8i : i32
      scf.yield %n : i32
    }
    %rest = arith.subi %len, %full : i64
    %has = arith.cmpi ne, %rest, %c0 : i64
    scf.if %has {
      %one = llvm.mlir.constant(1 : i32) : i32
      %t = llvm.alloca %one x !llvm.array<128 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %sp = llvm.getelementptr %in[%full] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dp = llvm.getelementptr %out[%full] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%t, %sp, %rest) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @ctr8_ni(%ks, %cb, %next, %t, %t) : (!llvm.ptr, vector<4xi32>, i32, !llvm.ptr, !llvm.ptr) -> ()
      "llvm.intr.memcpy"(%dp, %t, %rest) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%t, %c128) : (!llvm.ptr, i64) -> ()
    }
    llvm.return
  }

  // iv[0..12) || 0 as four 32-bit lanes.
  func.func private @iv_vec4(%iv: !llvm.ptr) -> vector<4xi32> {
    %z = arith.constant dense<0> : vector<4xi32>
    %w0 = llvm.load %iv {alignment = 1 : i64} : !llvm.ptr -> i32
    %p1 = llvm.getelementptr %iv[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %iv[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %w1 = llvm.load %p1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %w2 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %i0 = arith.constant 0 : i32
    %i1 = arith.constant 1 : i32
    %i2 = arith.constant 2 : i32
    %v0 = llvm.insertelement %w0, %z[%i0 : i32] : vector<4xi32>
    %v1 = llvm.insertelement %w1, %v0[%i1 : i32] : vector<4xi32>
    %v2 = llvm.insertelement %w2, %v1[%i2 : i32] : vector<4xi32>
    return %v2 : vector<4xi32>
  }

  //===-- VAES (256-bit) ------------------------------------------------===//

  // 128 bytes at %src XOR the keystream of counters ctr..ctr+7, two
  // counter blocks per 256-bit register.
  llvm.func internal @ctr8_vaes(%ks: !llvm.ptr, %cb: vector<4xi32>, %ctr: i32, %src: !llvm.ptr, %dst: !llvm.ptr) attributes {target_features = #llvm.target_features<["+aes", "+vaes", "+avx2"]>} {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %np = llvm.getelementptr %ks[30] : (!llvm.ptr) -> !llvm.ptr, i64
    %nr = llvm.load %np {alignment = 8 : i64} : !llvm.ptr -> i64
    %cb8 = llvm.shufflevector %cb, %cb [0, 1, 2, 3, 0, 1, 2, 3] : vector<4xi32>
    %z = arith.constant dense<0> : vector<8xi32>
    %i3 = arith.constant 3 : i32
    %i7 = arith.constant 7 : i32
    %one = arith.constant 1 : i32
    %ctr1 = arith.addi %ctr, %one : i32
    %c0a = llvm.insertelement %ctr, %z[%i3 : i32] : vector<8xi32>
    %c0v = llvm.insertelement %ctr1, %c0a[%i7 : i32] : vector<8xi32>
    %inc = arith.constant dense<[0, 0, 0, 2, 0, 0, 0, 2]> : vector<8xi32>
    %c1v = arith.addi %c0v, %inc : vector<8xi32>
    %c2v = arith.addi %c1v, %inc : vector<8xi32>
    %c3v = arith.addi %c2v, %inc : vector<8xi32>
    %e0 = llvm.intr.bswap(%c0v) : (vector<8xi32>) -> vector<8xi32>
    %e1 = llvm.intr.bswap(%c1v) : (vector<8xi32>) -> vector<8xi32>
    %e2 = llvm.intr.bswap(%c2v) : (vector<8xi32>) -> vector<8xi32>
    %e3 = llvm.intr.bswap(%c3v) : (vector<8xi32>) -> vector<8xi32>
    %f0 = arith.ori %cb8, %e0 : vector<8xi32>
    %f1 = arith.ori %cb8, %e1 : vector<8xi32>
    %f2 = arith.ori %cb8, %e2 : vector<8xi32>
    %f3 = arith.ori %cb8, %e3 : vector<8xi32>
    %b0 = llvm.bitcast %f0 : vector<8xi32> to vector<4xi64>
    %b1 = llvm.bitcast %f1 : vector<8xi32> to vector<4xi64>
    %b2 = llvm.bitcast %f2 : vector<8xi32> to vector<4xi64>
    %b3 = llvm.bitcast %f3 : vector<8xi32> to vector<4xi64>
    %k0h = llvm.load %ks {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %k0 = llvm.shufflevector %k0h, %k0h [0, 1, 0, 1] : vector<2xi64>
    %s0 = llvm.xor %b0, %k0 : vector<4xi64>
    %s1 = llvm.xor %b1, %k0 : vector<4xi64>
    %s2 = llvm.xor %b2, %k0 : vector<4xi64>
    %s3 = llvm.xor %b3, %k0 : vector<4xi64>
    %r:4 = scf.for %r = %c1 to %nr step %c1 iter_args(%t0 = %s0, %t1 = %s1, %t2 = %s2, %t3 = %s3) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>) : i64 {
      %o = arith.muli %r, %c16 : i64
      %kp = llvm.getelementptr %ks[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kh = llvm.load %kp {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %k = llvm.shufflevector %kh, %kh [0, 1, 0, 1] : vector<2xi64>
      %n0 = llvm.call_intrinsic "llvm.x86.aesni.aesenc.256"(%t0, %k) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %n1 = llvm.call_intrinsic "llvm.x86.aesni.aesenc.256"(%t1, %k) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %n2 = llvm.call_intrinsic "llvm.x86.aesni.aesenc.256"(%t2, %k) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %n3 = llvm.call_intrinsic "llvm.x86.aesni.aesenc.256"(%t3, %k) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      scf.yield %n0, %n1, %n2, %n3 : vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>
    }
    %lo = arith.muli %nr, %c16 : i64
    %lp = llvm.getelementptr %ks[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %klh = llvm.load %lp {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %kl = llvm.shufflevector %klh, %klh [0, 1, 0, 1] : vector<2xi64>
    %y0 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast.256"(%r#0, %kl) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
    %y1 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast.256"(%r#1, %kl) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
    %y2 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast.256"(%r#2, %kl) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
    %y3 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast.256"(%r#3, %kl) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
    %p1 = llvm.getelementptr %src[1] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %p2 = llvm.getelementptr %src[2] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %p3 = llvm.getelementptr %src[3] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %x0 = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %x1 = llvm.load %p1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %x2 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %x3 = llvm.load %p3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %o0 = llvm.xor %x0, %y0 : vector<4xi64>
    %o1 = llvm.xor %x1, %y1 : vector<4xi64>
    %o2 = llvm.xor %x2, %y2 : vector<4xi64>
    %o3 = llvm.xor %x3, %y3 : vector<4xi64>
    %d1 = llvm.getelementptr %dst[1] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %d2 = llvm.getelementptr %dst[2] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %d3 = llvm.getelementptr %dst[3] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    llvm.store %o0, %dst {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %o1, %d1 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %o2, %d2 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %o3, %d3 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.return
  }

  llvm.func internal @ctr_vaes(%ks: !llvm.ptr, %iv: !llvm.ptr, %ctr: i32, %in: !llvm.ptr, %out: !llvm.ptr, %len: i64) attributes {target_features = #llvm.target_features<["+aes", "+vaes", "+avx2"]>} {
    %cb = func.call @iv_vec4(%iv) : (!llvm.ptr) -> vector<4xi32>
    %c0 = arith.constant 0 : i64
    %c128 = arith.constant 128 : i64
    %c8i = arith.constant 8 : i32
    %m = arith.constant -128 : i64
    %full = arith.andi %len, %m : i64
    %next = scf.for %off = %c0 to %full step %c128 iter_args(%c = %ctr) -> (i32) : i64 {
      %sp = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dp = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @ctr8_vaes(%ks, %cb, %c, %sp, %dp) : (!llvm.ptr, vector<4xi32>, i32, !llvm.ptr, !llvm.ptr) -> ()
      %n = arith.addi %c, %c8i : i32
      scf.yield %n : i32
    }
    %rest = arith.subi %len, %full : i64
    %has = arith.cmpi ne, %rest, %c0 : i64
    scf.if %has {
      %one = llvm.mlir.constant(1 : i32) : i32
      %t = llvm.alloca %one x !llvm.array<128 x i8> {alignment = 32 : i64} : (i32) -> !llvm.ptr
      %sp = llvm.getelementptr %in[%full] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dp = llvm.getelementptr %out[%full] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%t, %sp, %rest) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @ctr8_vaes(%ks, %cb, %next, %t, %t) : (!llvm.ptr, vector<4xi32>, i32, !llvm.ptr, !llvm.ptr) -> ()
      "llvm.intr.memcpy"(%dp, %t, %rest) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%t, %c128) : (!llvm.ptr, i64) -> ()
    }
    llvm.return
  }

  // Eight independent blocks with four 256-bit VAES chains.
  llvm.func internal @enc8_vaes(%ks: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) attributes {target_features = #llvm.target_features<["+aes", "+vaes", "+avx2"]>} {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %np = llvm.getelementptr %ks[30] : (!llvm.ptr) -> !llvm.ptr, i64
    %nr = llvm.load %np {alignment = 8 : i64} : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %in[1] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %p2 = llvm.getelementptr %in[2] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %p3 = llvm.getelementptr %in[3] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %b0 = llvm.load %in {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %b1 = llvm.load %p1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %b2 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %b3 = llvm.load %p3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %k0h = llvm.load %ks {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %k0 = llvm.shufflevector %k0h, %k0h [0, 1, 0, 1] : vector<2xi64>
    %s0 = llvm.xor %b0, %k0 : vector<4xi64>
    %s1 = llvm.xor %b1, %k0 : vector<4xi64>
    %s2 = llvm.xor %b2, %k0 : vector<4xi64>
    %s3 = llvm.xor %b3, %k0 : vector<4xi64>
    %r:4 = scf.for %r = %c1 to %nr step %c1 iter_args(%t0 = %s0, %t1 = %s1, %t2 = %s2, %t3 = %s3) -> (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>) : i64 {
      %o = arith.muli %r, %c16 : i64
      %kp = llvm.getelementptr %ks[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kh = llvm.load %kp {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %k = llvm.shufflevector %kh, %kh [0, 1, 0, 1] : vector<2xi64>
      %n0 = llvm.call_intrinsic "llvm.x86.aesni.aesenc.256"(%t0, %k) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %n1 = llvm.call_intrinsic "llvm.x86.aesni.aesenc.256"(%t1, %k) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %n2 = llvm.call_intrinsic "llvm.x86.aesni.aesenc.256"(%t2, %k) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      %n3 = llvm.call_intrinsic "llvm.x86.aesni.aesenc.256"(%t3, %k) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
      scf.yield %n0, %n1, %n2, %n3 : vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>
    }
    %lo = arith.muli %nr, %c16 : i64
    %lp = llvm.getelementptr %ks[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %klh = llvm.load %lp {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %kl = llvm.shufflevector %klh, %klh [0, 1, 0, 1] : vector<2xi64>
    %y0 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast.256"(%r#0, %kl) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
    %y1 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast.256"(%r#1, %kl) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
    %y2 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast.256"(%r#2, %kl) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
    %y3 = llvm.call_intrinsic "llvm.x86.aesni.aesenclast.256"(%r#3, %kl) : (vector<4xi64>, vector<4xi64>) -> vector<4xi64>
    %d1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %d2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    %d3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, vector<4xi64>
    llvm.store %y0, %out {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %y1, %d1 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %y2, %d2 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %y3, %d3 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.return
  }

  // Eight independent blocks with eight AES-NI chains.
  llvm.func internal @enc8_ni_mem(%ks: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) attributes {target_features = #llvm.target_features<["+aes"]>} {
    %p1 = llvm.getelementptr %in[1] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %p2 = llvm.getelementptr %in[2] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %p3 = llvm.getelementptr %in[3] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %p4 = llvm.getelementptr %in[4] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %p5 = llvm.getelementptr %in[5] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %p6 = llvm.getelementptr %in[6] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %p7 = llvm.getelementptr %in[7] : (!llvm.ptr) -> !llvm.ptr, vector<2xi64>
    %b0 = llvm.load %in {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %b1 = llvm.load %p1 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %b2 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %b3 = llvm.load %p3 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %b4 = llvm.load %p4 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %b5 = llvm.load %p5 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %b6 = llvm.load %p6 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %b7 = llvm.load %p7 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    llvm.call @enc8_ni(%ks, %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7, %out) : (!llvm.ptr, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, !llvm.ptr) -> ()
    llvm.return
  }

  //===-- bitsliced constant-time software AES --------------------------===//
  // Representation (Käsper & Schwabe; BearSSL aes_ct64): four blocks are
  // decoded as sixteen little-endian 32-bit words, interleaved into eight
  // 64-bit words q0..q7 and transposed (ct_ortho) so that q_i holds bit i
  // of all 64 state bytes.  The S-box is the Boyar-Peralta circuit on the
  // eight slices; ShiftRows and MixColumns are fixed shifts and rotations.
  func.func private @ct_sbox(%q0: i64, %q1: i64, %q2: i64, %q3: i64, %q4: i64, %q5: i64, %q6: i64, %q7: i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
    %ones = arith.constant -1 : i64
    %y14 = arith.xori %q4, %q2 : i64
    %y13 = arith.xori %q7, %q1 : i64
    %y9 = arith.xori %q7, %q4 : i64
    %y8 = arith.xori %q7, %q2 : i64
    %t0 = arith.xori %q6, %q5 : i64
    %y1 = arith.xori %t0, %q0 : i64
    %y4 = arith.xori %y1, %q4 : i64
    %y12 = arith.xori %y13, %y14 : i64
    %y2 = arith.xori %y1, %q7 : i64
    %y5 = arith.xori %y1, %q1 : i64
    %y3 = arith.xori %y5, %y8 : i64
    %t1 = arith.xori %q3, %y12 : i64
    %y15 = arith.xori %t1, %q2 : i64
    %y20 = arith.xori %t1, %q6 : i64
    %y6 = arith.xori %y15, %q0 : i64
    %y10 = arith.xori %y15, %t0 : i64
    %y11 = arith.xori %y20, %y9 : i64
    %y7 = arith.xori %q0, %y11 : i64
    %y17 = arith.xori %y10, %y11 : i64
    %y19 = arith.xori %y10, %y8 : i64
    %y16 = arith.xori %t0, %y11 : i64
    %y21 = arith.xori %y13, %y16 : i64
    %y18 = arith.xori %q7, %y16 : i64
    %t2 = arith.andi %y12, %y15 : i64
    %t3 = arith.andi %y3, %y6 : i64
    %t4 = arith.xori %t3, %t2 : i64
    %t5 = arith.andi %y4, %q0 : i64
    %t6 = arith.xori %t5, %t2 : i64
    %t7 = arith.andi %y13, %y16 : i64
    %t8 = arith.andi %y5, %y1 : i64
    %t9 = arith.xori %t8, %t7 : i64
    %t10 = arith.andi %y2, %y7 : i64
    %t11 = arith.xori %t10, %t7 : i64
    %t12 = arith.andi %y9, %y11 : i64
    %t13 = arith.andi %y14, %y17 : i64
    %t14 = arith.xori %t13, %t12 : i64
    %t15 = arith.andi %y8, %y10 : i64
    %t16 = arith.xori %t15, %t12 : i64
    %t17 = arith.xori %t4, %t14 : i64
    %t18 = arith.xori %t6, %t16 : i64
    %t19 = arith.xori %t9, %t14 : i64
    %t20 = arith.xori %t11, %t16 : i64
    %t21 = arith.xori %t17, %y20 : i64
    %t22 = arith.xori %t18, %y19 : i64
    %t23 = arith.xori %t19, %y21 : i64
    %t24 = arith.xori %t20, %y18 : i64
    %t25 = arith.xori %t21, %t22 : i64
    %t26 = arith.andi %t21, %t23 : i64
    %t27 = arith.xori %t24, %t26 : i64
    %t28 = arith.andi %t25, %t27 : i64
    %t29 = arith.xori %t28, %t22 : i64
    %t30 = arith.xori %t23, %t24 : i64
    %t31 = arith.xori %t22, %t26 : i64
    %t32 = arith.andi %t31, %t30 : i64
    %t33 = arith.xori %t32, %t24 : i64
    %t34 = arith.xori %t23, %t33 : i64
    %t35 = arith.xori %t27, %t33 : i64
    %t36 = arith.andi %t24, %t35 : i64
    %t37 = arith.xori %t36, %t34 : i64
    %t38 = arith.xori %t27, %t36 : i64
    %t39 = arith.andi %t29, %t38 : i64
    %t40 = arith.xori %t25, %t39 : i64
    %t41 = arith.xori %t40, %t37 : i64
    %t42 = arith.xori %t29, %t33 : i64
    %t43 = arith.xori %t29, %t40 : i64
    %t44 = arith.xori %t33, %t37 : i64
    %t45 = arith.xori %t42, %t41 : i64
    %z0 = arith.andi %t44, %y15 : i64
    %z1 = arith.andi %t37, %y6 : i64
    %z2 = arith.andi %t33, %q0 : i64
    %z3 = arith.andi %t43, %y16 : i64
    %z4 = arith.andi %t40, %y1 : i64
    %z5 = arith.andi %t29, %y7 : i64
    %z6 = arith.andi %t42, %y11 : i64
    %z7 = arith.andi %t45, %y17 : i64
    %z8 = arith.andi %t41, %y10 : i64
    %z9 = arith.andi %t44, %y12 : i64
    %z10 = arith.andi %t37, %y3 : i64
    %z11 = arith.andi %t33, %y4 : i64
    %z12 = arith.andi %t43, %y13 : i64
    %z13 = arith.andi %t40, %y5 : i64
    %z14 = arith.andi %t29, %y2 : i64
    %z15 = arith.andi %t42, %y9 : i64
    %z16 = arith.andi %t45, %y14 : i64
    %z17 = arith.andi %t41, %y8 : i64
    %t46 = arith.xori %z15, %z16 : i64
    %t47 = arith.xori %z10, %z11 : i64
    %t48 = arith.xori %z5, %z13 : i64
    %t49 = arith.xori %z9, %z10 : i64
    %t50 = arith.xori %z2, %z12 : i64
    %t51 = arith.xori %z2, %z5 : i64
    %t52 = arith.xori %z7, %z8 : i64
    %t53 = arith.xori %z0, %z3 : i64
    %t54 = arith.xori %z6, %z7 : i64
    %t55 = arith.xori %z16, %z17 : i64
    %t56 = arith.xori %z12, %t48 : i64
    %t57 = arith.xori %t50, %t53 : i64
    %t58 = arith.xori %z4, %t46 : i64
    %t59 = arith.xori %z3, %t54 : i64
    %t60 = arith.xori %t46, %t57 : i64
    %t61 = arith.xori %z14, %t57 : i64
    %t62 = arith.xori %t52, %t58 : i64
    %t63 = arith.xori %t49, %t58 : i64
    %t64 = arith.xori %z4, %t59 : i64
    %t65 = arith.xori %t61, %t62 : i64
    %t66 = arith.xori %z1, %t63 : i64
    %s0 = arith.xori %t59, %t63 : i64
    %n_t62 = arith.xori %t62, %ones : i64
    %s6 = arith.xori %t56, %n_t62 : i64
    %n_t60 = arith.xori %t60, %ones : i64
    %s7 = arith.xori %t48, %n_t60 : i64
    %t67 = arith.xori %t64, %t65 : i64
    %s3 = arith.xori %t53, %t66 : i64
    %s4 = arith.xori %t51, %t66 : i64
    %s5 = arith.xori %t47, %t65 : i64
    %n_s3 = arith.xori %s3, %ones : i64
    %s1 = arith.xori %t64, %n_s3 : i64
    %n_t67 = arith.xori %t67, %ones : i64
    %s2 = arith.xori %t55, %n_t67 : i64
    return %s7, %s6, %s5, %s4, %s3, %s2, %s1, %s0 : i64, i64, i64, i64, i64, i64, i64, i64
  }

  func.func private @ct_ortho(%q0: i64, %q1: i64, %q2: i64, %q3: i64, %q4: i64, %q5: i64, %q6: i64, %q7: i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
    %k0 = arith.constant 6148914691236517205 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant -6148914691236517206 : i64
    %k3 = arith.constant 3689348814741910323 : i64
    %k4 = arith.constant 2 : i64
    %k5 = arith.constant -3689348814741910324 : i64
    %k6 = arith.constant 1085102592571150095 : i64
    %k7 = arith.constant 4 : i64
    %k8 = arith.constant -1085102592571150096 : i64
    %v1 = arith.andi %q0, %k0 : i64
    %v2 = arith.andi %q1, %k0 : i64
    %v3 = arith.shli %v2, %k1 : i64
    %v4 = arith.ori %v1, %v3 : i64
    %v5 = arith.andi %q0, %k2 : i64
    %v6 = arith.shrui %v5, %k1 : i64
    %v7 = arith.andi %q1, %k2 : i64
    %v8 = arith.ori %v6, %v7 : i64
    %v9 = arith.andi %q2, %k0 : i64
    %v10 = arith.andi %q3, %k0 : i64
    %v11 = arith.shli %v10, %k1 : i64
    %v12 = arith.ori %v9, %v11 : i64
    %v13 = arith.andi %q2, %k2 : i64
    %v14 = arith.shrui %v13, %k1 : i64
    %v15 = arith.andi %q3, %k2 : i64
    %v16 = arith.ori %v14, %v15 : i64
    %v17 = arith.andi %q4, %k0 : i64
    %v18 = arith.andi %q5, %k0 : i64
    %v19 = arith.shli %v18, %k1 : i64
    %v20 = arith.ori %v17, %v19 : i64
    %v21 = arith.andi %q4, %k2 : i64
    %v22 = arith.shrui %v21, %k1 : i64
    %v23 = arith.andi %q5, %k2 : i64
    %v24 = arith.ori %v22, %v23 : i64
    %v25 = arith.andi %q6, %k0 : i64
    %v26 = arith.andi %q7, %k0 : i64
    %v27 = arith.shli %v26, %k1 : i64
    %v28 = arith.ori %v25, %v27 : i64
    %v29 = arith.andi %q6, %k2 : i64
    %v30 = arith.shrui %v29, %k1 : i64
    %v31 = arith.andi %q7, %k2 : i64
    %v32 = arith.ori %v30, %v31 : i64
    %v33 = arith.andi %v4, %k3 : i64
    %v34 = arith.andi %v12, %k3 : i64
    %v35 = arith.shli %v34, %k4 : i64
    %v36 = arith.ori %v33, %v35 : i64
    %v37 = arith.andi %v4, %k5 : i64
    %v38 = arith.shrui %v37, %k4 : i64
    %v39 = arith.andi %v12, %k5 : i64
    %v40 = arith.ori %v38, %v39 : i64
    %v41 = arith.andi %v8, %k3 : i64
    %v42 = arith.andi %v16, %k3 : i64
    %v43 = arith.shli %v42, %k4 : i64
    %v44 = arith.ori %v41, %v43 : i64
    %v45 = arith.andi %v8, %k5 : i64
    %v46 = arith.shrui %v45, %k4 : i64
    %v47 = arith.andi %v16, %k5 : i64
    %v48 = arith.ori %v46, %v47 : i64
    %v49 = arith.andi %v20, %k3 : i64
    %v50 = arith.andi %v28, %k3 : i64
    %v51 = arith.shli %v50, %k4 : i64
    %v52 = arith.ori %v49, %v51 : i64
    %v53 = arith.andi %v20, %k5 : i64
    %v54 = arith.shrui %v53, %k4 : i64
    %v55 = arith.andi %v28, %k5 : i64
    %v56 = arith.ori %v54, %v55 : i64
    %v57 = arith.andi %v24, %k3 : i64
    %v58 = arith.andi %v32, %k3 : i64
    %v59 = arith.shli %v58, %k4 : i64
    %v60 = arith.ori %v57, %v59 : i64
    %v61 = arith.andi %v24, %k5 : i64
    %v62 = arith.shrui %v61, %k4 : i64
    %v63 = arith.andi %v32, %k5 : i64
    %v64 = arith.ori %v62, %v63 : i64
    %v65 = arith.andi %v36, %k6 : i64
    %v66 = arith.andi %v52, %k6 : i64
    %v67 = arith.shli %v66, %k7 : i64
    %v68 = arith.ori %v65, %v67 : i64
    %v69 = arith.andi %v36, %k8 : i64
    %v70 = arith.shrui %v69, %k7 : i64
    %v71 = arith.andi %v52, %k8 : i64
    %v72 = arith.ori %v70, %v71 : i64
    %v73 = arith.andi %v44, %k6 : i64
    %v74 = arith.andi %v60, %k6 : i64
    %v75 = arith.shli %v74, %k7 : i64
    %v76 = arith.ori %v73, %v75 : i64
    %v77 = arith.andi %v44, %k8 : i64
    %v78 = arith.shrui %v77, %k7 : i64
    %v79 = arith.andi %v60, %k8 : i64
    %v80 = arith.ori %v78, %v79 : i64
    %v81 = arith.andi %v40, %k6 : i64
    %v82 = arith.andi %v56, %k6 : i64
    %v83 = arith.shli %v82, %k7 : i64
    %v84 = arith.ori %v81, %v83 : i64
    %v85 = arith.andi %v40, %k8 : i64
    %v86 = arith.shrui %v85, %k7 : i64
    %v87 = arith.andi %v56, %k8 : i64
    %v88 = arith.ori %v86, %v87 : i64
    %v89 = arith.andi %v48, %k6 : i64
    %v90 = arith.andi %v64, %k6 : i64
    %v91 = arith.shli %v90, %k7 : i64
    %v92 = arith.ori %v89, %v91 : i64
    %v93 = arith.andi %v48, %k8 : i64
    %v94 = arith.shrui %v93, %k7 : i64
    %v95 = arith.andi %v64, %k8 : i64
    %v96 = arith.ori %v94, %v95 : i64
    return %v68, %v76, %v84, %v92, %v72, %v80, %v88, %v96 : i64, i64, i64, i64, i64, i64, i64, i64
  }

  func.func private @ct_shift_rows(%q0: i64, %q1: i64, %q2: i64, %q3: i64, %q4: i64, %q5: i64, %q6: i64, %q7: i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
    %k0 = arith.constant 65535 : i64
    %k1 = arith.constant 4293918720 : i64
    %k2 = arith.constant 4 : i64
    %k3 = arith.constant 983040 : i64
    %k4 = arith.constant 12 : i64
    %k5 = arith.constant 280375465082880 : i64
    %k6 = arith.constant 8 : i64
    %k7 = arith.constant 1095216660480 : i64
    %k8 = arith.constant -1152921504606846976 : i64
    %k9 = arith.constant 1152640029630136320 : i64
    %v1 = arith.andi %q0, %k0 : i64
    %v2 = arith.andi %q0, %k1 : i64
    %v3 = arith.shrui %v2, %k2 : i64
    %v4 = arith.ori %v1, %v3 : i64
    %v5 = arith.andi %q0, %k3 : i64
    %v6 = arith.shli %v5, %k4 : i64
    %v7 = arith.ori %v4, %v6 : i64
    %v8 = arith.andi %q0, %k5 : i64
    %v9 = arith.shrui %v8, %k6 : i64
    %v10 = arith.ori %v7, %v9 : i64
    %v11 = arith.andi %q0, %k7 : i64
    %v12 = arith.shli %v11, %k6 : i64
    %v13 = arith.ori %v10, %v12 : i64
    %v14 = arith.andi %q0, %k8 : i64
    %v15 = arith.shrui %v14, %k4 : i64
    %v16 = arith.ori %v13, %v15 : i64
    %v17 = arith.andi %q0, %k9 : i64
    %v18 = arith.shli %v17, %k2 : i64
    %v19 = arith.ori %v16, %v18 : i64
    %v20 = arith.andi %q1, %k0 : i64
    %v21 = arith.andi %q1, %k1 : i64
    %v22 = arith.shrui %v21, %k2 : i64
    %v23 = arith.ori %v20, %v22 : i64
    %v24 = arith.andi %q1, %k3 : i64
    %v25 = arith.shli %v24, %k4 : i64
    %v26 = arith.ori %v23, %v25 : i64
    %v27 = arith.andi %q1, %k5 : i64
    %v28 = arith.shrui %v27, %k6 : i64
    %v29 = arith.ori %v26, %v28 : i64
    %v30 = arith.andi %q1, %k7 : i64
    %v31 = arith.shli %v30, %k6 : i64
    %v32 = arith.ori %v29, %v31 : i64
    %v33 = arith.andi %q1, %k8 : i64
    %v34 = arith.shrui %v33, %k4 : i64
    %v35 = arith.ori %v32, %v34 : i64
    %v36 = arith.andi %q1, %k9 : i64
    %v37 = arith.shli %v36, %k2 : i64
    %v38 = arith.ori %v35, %v37 : i64
    %v39 = arith.andi %q2, %k0 : i64
    %v40 = arith.andi %q2, %k1 : i64
    %v41 = arith.shrui %v40, %k2 : i64
    %v42 = arith.ori %v39, %v41 : i64
    %v43 = arith.andi %q2, %k3 : i64
    %v44 = arith.shli %v43, %k4 : i64
    %v45 = arith.ori %v42, %v44 : i64
    %v46 = arith.andi %q2, %k5 : i64
    %v47 = arith.shrui %v46, %k6 : i64
    %v48 = arith.ori %v45, %v47 : i64
    %v49 = arith.andi %q2, %k7 : i64
    %v50 = arith.shli %v49, %k6 : i64
    %v51 = arith.ori %v48, %v50 : i64
    %v52 = arith.andi %q2, %k8 : i64
    %v53 = arith.shrui %v52, %k4 : i64
    %v54 = arith.ori %v51, %v53 : i64
    %v55 = arith.andi %q2, %k9 : i64
    %v56 = arith.shli %v55, %k2 : i64
    %v57 = arith.ori %v54, %v56 : i64
    %v58 = arith.andi %q3, %k0 : i64
    %v59 = arith.andi %q3, %k1 : i64
    %v60 = arith.shrui %v59, %k2 : i64
    %v61 = arith.ori %v58, %v60 : i64
    %v62 = arith.andi %q3, %k3 : i64
    %v63 = arith.shli %v62, %k4 : i64
    %v64 = arith.ori %v61, %v63 : i64
    %v65 = arith.andi %q3, %k5 : i64
    %v66 = arith.shrui %v65, %k6 : i64
    %v67 = arith.ori %v64, %v66 : i64
    %v68 = arith.andi %q3, %k7 : i64
    %v69 = arith.shli %v68, %k6 : i64
    %v70 = arith.ori %v67, %v69 : i64
    %v71 = arith.andi %q3, %k8 : i64
    %v72 = arith.shrui %v71, %k4 : i64
    %v73 = arith.ori %v70, %v72 : i64
    %v74 = arith.andi %q3, %k9 : i64
    %v75 = arith.shli %v74, %k2 : i64
    %v76 = arith.ori %v73, %v75 : i64
    %v77 = arith.andi %q4, %k0 : i64
    %v78 = arith.andi %q4, %k1 : i64
    %v79 = arith.shrui %v78, %k2 : i64
    %v80 = arith.ori %v77, %v79 : i64
    %v81 = arith.andi %q4, %k3 : i64
    %v82 = arith.shli %v81, %k4 : i64
    %v83 = arith.ori %v80, %v82 : i64
    %v84 = arith.andi %q4, %k5 : i64
    %v85 = arith.shrui %v84, %k6 : i64
    %v86 = arith.ori %v83, %v85 : i64
    %v87 = arith.andi %q4, %k7 : i64
    %v88 = arith.shli %v87, %k6 : i64
    %v89 = arith.ori %v86, %v88 : i64
    %v90 = arith.andi %q4, %k8 : i64
    %v91 = arith.shrui %v90, %k4 : i64
    %v92 = arith.ori %v89, %v91 : i64
    %v93 = arith.andi %q4, %k9 : i64
    %v94 = arith.shli %v93, %k2 : i64
    %v95 = arith.ori %v92, %v94 : i64
    %v96 = arith.andi %q5, %k0 : i64
    %v97 = arith.andi %q5, %k1 : i64
    %v98 = arith.shrui %v97, %k2 : i64
    %v99 = arith.ori %v96, %v98 : i64
    %v100 = arith.andi %q5, %k3 : i64
    %v101 = arith.shli %v100, %k4 : i64
    %v102 = arith.ori %v99, %v101 : i64
    %v103 = arith.andi %q5, %k5 : i64
    %v104 = arith.shrui %v103, %k6 : i64
    %v105 = arith.ori %v102, %v104 : i64
    %v106 = arith.andi %q5, %k7 : i64
    %v107 = arith.shli %v106, %k6 : i64
    %v108 = arith.ori %v105, %v107 : i64
    %v109 = arith.andi %q5, %k8 : i64
    %v110 = arith.shrui %v109, %k4 : i64
    %v111 = arith.ori %v108, %v110 : i64
    %v112 = arith.andi %q5, %k9 : i64
    %v113 = arith.shli %v112, %k2 : i64
    %v114 = arith.ori %v111, %v113 : i64
    %v115 = arith.andi %q6, %k0 : i64
    %v116 = arith.andi %q6, %k1 : i64
    %v117 = arith.shrui %v116, %k2 : i64
    %v118 = arith.ori %v115, %v117 : i64
    %v119 = arith.andi %q6, %k3 : i64
    %v120 = arith.shli %v119, %k4 : i64
    %v121 = arith.ori %v118, %v120 : i64
    %v122 = arith.andi %q6, %k5 : i64
    %v123 = arith.shrui %v122, %k6 : i64
    %v124 = arith.ori %v121, %v123 : i64
    %v125 = arith.andi %q6, %k7 : i64
    %v126 = arith.shli %v125, %k6 : i64
    %v127 = arith.ori %v124, %v126 : i64
    %v128 = arith.andi %q6, %k8 : i64
    %v129 = arith.shrui %v128, %k4 : i64
    %v130 = arith.ori %v127, %v129 : i64
    %v131 = arith.andi %q6, %k9 : i64
    %v132 = arith.shli %v131, %k2 : i64
    %v133 = arith.ori %v130, %v132 : i64
    %v134 = arith.andi %q7, %k0 : i64
    %v135 = arith.andi %q7, %k1 : i64
    %v136 = arith.shrui %v135, %k2 : i64
    %v137 = arith.ori %v134, %v136 : i64
    %v138 = arith.andi %q7, %k3 : i64
    %v139 = arith.shli %v138, %k4 : i64
    %v140 = arith.ori %v137, %v139 : i64
    %v141 = arith.andi %q7, %k5 : i64
    %v142 = arith.shrui %v141, %k6 : i64
    %v143 = arith.ori %v140, %v142 : i64
    %v144 = arith.andi %q7, %k7 : i64
    %v145 = arith.shli %v144, %k6 : i64
    %v146 = arith.ori %v143, %v145 : i64
    %v147 = arith.andi %q7, %k8 : i64
    %v148 = arith.shrui %v147, %k4 : i64
    %v149 = arith.ori %v146, %v148 : i64
    %v150 = arith.andi %q7, %k9 : i64
    %v151 = arith.shli %v150, %k2 : i64
    %v152 = arith.ori %v149, %v151 : i64
    return %v19, %v38, %v57, %v76, %v95, %v114, %v133, %v152 : i64, i64, i64, i64, i64, i64, i64, i64
  }

  func.func private @ct_mix_columns(%q0: i64, %q1: i64, %q2: i64, %q3: i64, %q4: i64, %q5: i64, %q6: i64, %q7: i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
    %k0 = arith.constant 16 : i64
    %k1 = arith.constant 48 : i64
    %k2 = arith.constant 32 : i64
    %v1 = arith.shrui %q0, %k0 : i64
    %v2 = arith.shli %q0, %k1 : i64
    %v3 = arith.ori %v1, %v2 : i64
    %v4 = arith.shrui %q1, %k0 : i64
    %v5 = arith.shli %q1, %k1 : i64
    %v6 = arith.ori %v4, %v5 : i64
    %v7 = arith.shrui %q2, %k0 : i64
    %v8 = arith.shli %q2, %k1 : i64
    %v9 = arith.ori %v7, %v8 : i64
    %v10 = arith.shrui %q3, %k0 : i64
    %v11 = arith.shli %q3, %k1 : i64
    %v12 = arith.ori %v10, %v11 : i64
    %v13 = arith.shrui %q4, %k0 : i64
    %v14 = arith.shli %q4, %k1 : i64
    %v15 = arith.ori %v13, %v14 : i64
    %v16 = arith.shrui %q5, %k0 : i64
    %v17 = arith.shli %q5, %k1 : i64
    %v18 = arith.ori %v16, %v17 : i64
    %v19 = arith.shrui %q6, %k0 : i64
    %v20 = arith.shli %q6, %k1 : i64
    %v21 = arith.ori %v19, %v20 : i64
    %v22 = arith.shrui %q7, %k0 : i64
    %v23 = arith.shli %q7, %k1 : i64
    %v24 = arith.ori %v22, %v23 : i64
    %v25 = arith.xori %q0, %v3 : i64
    %v26 = arith.shli %v25, %k2 : i64
    %v27 = arith.shrui %v25, %k2 : i64
    %v28 = arith.ori %v26, %v27 : i64
    %v29 = arith.xori %q7, %v24 : i64
    %v30 = arith.xori %v29, %v3 : i64
    %v31 = arith.xori %v30, %v28 : i64
    %v32 = arith.xori %q1, %v6 : i64
    %v33 = arith.shli %v32, %k2 : i64
    %v34 = arith.shrui %v32, %k2 : i64
    %v35 = arith.ori %v33, %v34 : i64
    %v36 = arith.xori %q0, %v3 : i64
    %v37 = arith.xori %v36, %q7 : i64
    %v38 = arith.xori %v37, %v24 : i64
    %v39 = arith.xori %v38, %v6 : i64
    %v40 = arith.xori %v39, %v35 : i64
    %v41 = arith.xori %q2, %v9 : i64
    %v42 = arith.shli %v41, %k2 : i64
    %v43 = arith.shrui %v41, %k2 : i64
    %v44 = arith.ori %v42, %v43 : i64
    %v45 = arith.xori %q1, %v6 : i64
    %v46 = arith.xori %v45, %v9 : i64
    %v47 = arith.xori %v46, %v44 : i64
    %v48 = arith.xori %q3, %v12 : i64
    %v49 = arith.shli %v48, %k2 : i64
    %v50 = arith.shrui %v48, %k2 : i64
    %v51 = arith.ori %v49, %v50 : i64
    %v52 = arith.xori %q2, %v9 : i64
    %v53 = arith.xori %v52, %q7 : i64
    %v54 = arith.xori %v53, %v24 : i64
    %v55 = arith.xori %v54, %v12 : i64
    %v56 = arith.xori %v55, %v51 : i64
    %v57 = arith.xori %q4, %v15 : i64
    %v58 = arith.shli %v57, %k2 : i64
    %v59 = arith.shrui %v57, %k2 : i64
    %v60 = arith.ori %v58, %v59 : i64
    %v61 = arith.xori %q3, %v12 : i64
    %v62 = arith.xori %v61, %q7 : i64
    %v63 = arith.xori %v62, %v24 : i64
    %v64 = arith.xori %v63, %v15 : i64
    %v65 = arith.xori %v64, %v60 : i64
    %v66 = arith.xori %q5, %v18 : i64
    %v67 = arith.shli %v66, %k2 : i64
    %v68 = arith.shrui %v66, %k2 : i64
    %v69 = arith.ori %v67, %v68 : i64
    %v70 = arith.xori %q4, %v15 : i64
    %v71 = arith.xori %v70, %v18 : i64
    %v72 = arith.xori %v71, %v69 : i64
    %v73 = arith.xori %q6, %v21 : i64
    %v74 = arith.shli %v73, %k2 : i64
    %v75 = arith.shrui %v73, %k2 : i64
    %v76 = arith.ori %v74, %v75 : i64
    %v77 = arith.xori %q5, %v18 : i64
    %v78 = arith.xori %v77, %v21 : i64
    %v79 = arith.xori %v78, %v76 : i64
    %v80 = arith.xori %q7, %v24 : i64
    %v81 = arith.shli %v80, %k2 : i64
    %v82 = arith.shrui %v80, %k2 : i64
    %v83 = arith.ori %v81, %v82 : i64
    %v84 = arith.xori %q6, %v21 : i64
    %v85 = arith.xori %v84, %v24 : i64
    %v86 = arith.xori %v85, %v83 : i64
    return %v31, %v40, %v47, %v56, %v65, %v72, %v79, %v86 : i64, i64, i64, i64, i64, i64, i64, i64
  }

  func.func private @ct_interleave_in(%w0: i64, %w1: i64, %w2: i64, %w3: i64) -> (i64, i64) {
    %k0 = arith.constant 16 : i64
    %k1 = arith.constant 281470681808895 : i64
    %k2 = arith.constant 8 : i64
    %k3 = arith.constant 71777214294589695 : i64
    %v1 = arith.shli %w0, %k0 : i64
    %v2 = arith.ori %w0, %v1 : i64
    %v3 = arith.andi %v2, %k1 : i64
    %v4 = arith.shli %v3, %k2 : i64
    %v5 = arith.ori %v3, %v4 : i64
    %v6 = arith.andi %v5, %k3 : i64
    %v7 = arith.shli %w1, %k0 : i64
    %v8 = arith.ori %w1, %v7 : i64
    %v9 = arith.andi %v8, %k1 : i64
    %v10 = arith.shli %v9, %k2 : i64
    %v11 = arith.ori %v9, %v10 : i64
    %v12 = arith.andi %v11, %k3 : i64
    %v13 = arith.shli %w2, %k0 : i64
    %v14 = arith.ori %w2, %v13 : i64
    %v15 = arith.andi %v14, %k1 : i64
    %v16 = arith.shli %v15, %k2 : i64
    %v17 = arith.ori %v15, %v16 : i64
    %v18 = arith.andi %v17, %k3 : i64
    %v19 = arith.shli %w3, %k0 : i64
    %v20 = arith.ori %w3, %v19 : i64
    %v21 = arith.andi %v20, %k1 : i64
    %v22 = arith.shli %v21, %k2 : i64
    %v23 = arith.ori %v21, %v22 : i64
    %v24 = arith.andi %v23, %k3 : i64
    %v25 = arith.shli %v18, %k2 : i64
    %v26 = arith.ori %v6, %v25 : i64
    %v27 = arith.shli %v24, %k2 : i64
    %v28 = arith.ori %v12, %v27 : i64
    return %v26, %v28 : i64, i64
  }

  func.func private @ct_interleave_out(%q0: i64, %q1: i64) -> (i64, i64, i64, i64) {
    %k0 = arith.constant 71777214294589695 : i64
    %k1 = arith.constant 8 : i64
    %k2 = arith.constant 281470681808895 : i64
    %k3 = arith.constant 16 : i64
    %k4 = arith.constant 4294967295 : i64
    %v1 = arith.andi %q0, %k0 : i64
    %v2 = arith.andi %q1, %k0 : i64
    %v3 = arith.shrui %q0, %k1 : i64
    %v4 = arith.andi %v3, %k0 : i64
    %v5 = arith.shrui %q1, %k1 : i64
    %v6 = arith.andi %v5, %k0 : i64
    %v7 = arith.shrui %v1, %k1 : i64
    %v8 = arith.ori %v1, %v7 : i64
    %v9 = arith.andi %v8, %k2 : i64
    %v10 = arith.shrui %v9, %k3 : i64
    %v11 = arith.ori %v9, %v10 : i64
    %v12 = arith.andi %v11, %k4 : i64
    %v13 = arith.shrui %v2, %k1 : i64
    %v14 = arith.ori %v2, %v13 : i64
    %v15 = arith.andi %v14, %k2 : i64
    %v16 = arith.shrui %v15, %k3 : i64
    %v17 = arith.ori %v15, %v16 : i64
    %v18 = arith.andi %v17, %k4 : i64
    %v19 = arith.shrui %v4, %k1 : i64
    %v20 = arith.ori %v4, %v19 : i64
    %v21 = arith.andi %v20, %k2 : i64
    %v22 = arith.shrui %v21, %k3 : i64
    %v23 = arith.ori %v21, %v22 : i64
    %v24 = arith.andi %v23, %k4 : i64
    %v25 = arith.shrui %v6, %k1 : i64
    %v26 = arith.ori %v6, %v25 : i64
    %v27 = arith.andi %v26, %k2 : i64
    %v28 = arith.shrui %v27, %k3 : i64
    %v29 = arith.ori %v27, %v28 : i64
    %v30 = arith.andi %v29, %k4 : i64
    return %v12, %v18, %v24, %v30 : i64, i64, i64, i64
  }

  // SubWord(w) on the bitsliced S-box (one word in slice q0).
  func.func private @sub_word_ct(%w: i32) -> i32 {
    %z = arith.constant 0 : i64
    %x = arith.extui %w : i32 to i64
    %o:8 = func.call @ct_ortho(%x, %z, %z, %z, %z, %z, %z, %z) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %s:8 = func.call @ct_sbox(%o#0, %o#1, %o#2, %o#3, %o#4, %o#5, %o#6, %o#7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %b:8 = func.call @ct_ortho(%s#0, %s#1, %s#2, %s#3, %s#4, %s#5, %s#6, %s#7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %r = arith.trunci %b#0 : i64 to i32
    return %r : i32
  }

  // The bitsliced round keys sk[8 * (Nr + 1)] of the key object ks; returns Nr.
  func.func private @ct_keys(%ks: !llvm.ptr, %sk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant 1229782938247303441 : i64
    %m2 = arith.constant 2459565876494606882 : i64
    %m4 = arith.constant 4919131752989213764 : i64
    %m8 = arith.constant -8608480567731124088 : i64
    %np = llvm.getelementptr %ks[30] : (!llvm.ptr) -> !llvm.ptr, i64
    %nr = llvm.load %np {alignment = 8 : i64} : !llvm.ptr -> i64
    %n = arith.addi %nr, %c1 : i64
    scf.for %r = %c0 to %n step %c1 : i64 {
      %b = arith.muli %r, %c4 : i64
      %p0 = llvm.getelementptr %ks[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i32
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i32
      %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, i32
      %w0 = llvm.load %p0 {alignment = 1 : i64} : !llvm.ptr -> i32
      %w1 = llvm.load %p1 {alignment = 1 : i64} : !llvm.ptr -> i32
      %w2 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> i32
      %w3 = llvm.load %p3 {alignment = 1 : i64} : !llvm.ptr -> i32
      %x0 = arith.extui %w0 : i32 to i64
      %x1 = arith.extui %w1 : i32 to i64
      %x2 = arith.extui %w2 : i32 to i64
      %x3 = arith.extui %w3 : i32 to i64
      %a:2 = func.call @ct_interleave_in(%x0, %x1, %x2, %x3) : (i64, i64, i64, i64) -> (i64, i64)
      %q:8 = func.call @ct_ortho(%a#0, %a#0, %a#0, %a#0, %a#1, %a#1, %a#1, %a#1) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
      %l0 = arith.andi %q#0, %m1 : i64
      %l1 = arith.andi %q#1, %m2 : i64
      %l2 = arith.andi %q#2, %m4 : i64
      %l3 = arith.andi %q#3, %m8 : i64
      %h0 = arith.andi %q#4, %m1 : i64
      %h1 = arith.andi %q#5, %m2 : i64
      %h2 = arith.andi %q#6, %m4 : i64
      %h3 = arith.andi %q#7, %m8 : i64
      %la = arith.ori %l0, %l1 : i64
      %lb = arith.ori %l2, %l3 : i64
      %comp0 = arith.ori %la, %lb : i64
      %ha = arith.ori %h0, %h1 : i64
      %hb = arith.ori %h2, %h3 : i64
      %comp1 = arith.ori %ha, %hb : i64
      %base = arith.muli %r, %c8 : i64
      func.call @ct_key_expand(%comp0, %sk, %base) : (i64, !llvm.ptr, i64) -> ()
      %base4 = arith.addi %base, %c4 : i64
      func.call @ct_key_expand(%comp1, %sk, %base4) : (i64, !llvm.ptr, i64) -> ()
    }
    return %nr : i64
  }

  // Expands one compressed round-key word into sk[at .. at + 4): bit
  // class i of comp (bits 4k + i) spread over the four bits 4k .. 4k + 3.
  func.func private @ct_key_expand(%comp: i64, %sk: !llvm.ptr, %at: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant 1229782938247303441 : i64
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %sh = arith.shrui %comp, %i : i64
      %x = arith.andi %sh, %m1 : i64
      %x4 = arith.shli %x, %c4 : i64
      %v = arith.subi %x4, %x : i64
      %j = arith.addi %at, %i : i64
      %p = llvm.getelementptr %sk[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  // q ^= sk[8u .. 8u + 8)
  func.func private @ct_ark(%sk: !llvm.ptr, %u: i64, %q0: i64, %q1: i64, %q2: i64, %q3: i64, %q4: i64, %q5: i64, %q6: i64, %q7: i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
    %c8 = arith.constant 8 : i64
    %b = arith.muli %u, %c8 : i64
    %p0 = llvm.getelementptr %sk[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %p0[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %p5 = llvm.getelementptr %p0[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %p6 = llvm.getelementptr %p0[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %p7 = llvm.getelementptr %p0[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %k0 = llvm.load %p0 {alignment = 8 : i64} : !llvm.ptr -> i64
    %k1 = llvm.load %p1 {alignment = 8 : i64} : !llvm.ptr -> i64
    %k2 = llvm.load %p2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %k3 = llvm.load %p3 {alignment = 8 : i64} : !llvm.ptr -> i64
    %k4 = llvm.load %p4 {alignment = 8 : i64} : !llvm.ptr -> i64
    %k5 = llvm.load %p5 {alignment = 8 : i64} : !llvm.ptr -> i64
    %k6 = llvm.load %p6 {alignment = 8 : i64} : !llvm.ptr -> i64
    %k7 = llvm.load %p7 {alignment = 8 : i64} : !llvm.ptr -> i64
    %r0 = arith.xori %q0, %k0 : i64
    %r1 = arith.xori %q1, %k1 : i64
    %r2 = arith.xori %q2, %k2 : i64
    %r3 = arith.xori %q3, %k3 : i64
    %r4 = arith.xori %q4, %k4 : i64
    %r5 = arith.xori %q5, %k5 : i64
    %r6 = arith.xori %q6, %k6 : i64
    %r7 = arith.xori %q7, %k7 : i64
    return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7 : i64, i64, i64, i64, i64, i64, i64, i64
  }

  // Encrypts four blocks held as sixteen little-endian words w[0..16), in
  // place, under the bitsliced round keys sk (FIPS-197 §5.1 Cipher).
  func.func private @ct_enc4(%sk: !llvm.ptr, %nr: i64, %w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %ld:16 = func.call @ct_load16(%w) : (!llvm.ptr) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
    %a:2 = func.call @ct_interleave_in(%ld#0, %ld#1, %ld#2, %ld#3) : (i64, i64, i64, i64) -> (i64, i64)
    %b:2 = func.call @ct_interleave_in(%ld#4, %ld#5, %ld#6, %ld#7) : (i64, i64, i64, i64) -> (i64, i64)
    %c:2 = func.call @ct_interleave_in(%ld#8, %ld#9, %ld#10, %ld#11) : (i64, i64, i64, i64) -> (i64, i64)
    %d:2 = func.call @ct_interleave_in(%ld#12, %ld#13, %ld#14, %ld#15) : (i64, i64, i64, i64) -> (i64, i64)
    %q:8 = func.call @ct_ortho(%a#0, %b#0, %c#0, %d#0, %a#1, %b#1, %c#1, %d#1) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %s:8 = func.call @ct_ark(%sk, %c0, %q#0, %q#1, %q#2, %q#3, %q#4, %q#5, %q#6, %q#7) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %r:8 = scf.for %u = %c1 to %nr step %c1 iter_args(%t0 = %s#0, %t1 = %s#1, %t2 = %s#2, %t3 = %s#3, %t4 = %s#4, %t5 = %s#5, %t6 = %s#6, %t7 = %s#7) -> (i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
      %x:8 = func.call @ct_sbox(%t0, %t1, %t2, %t3, %t4, %t5, %t6, %t7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
      %y:8 = func.call @ct_shift_rows(%x#0, %x#1, %x#2, %x#3, %x#4, %x#5, %x#6, %x#7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
      %m:8 = func.call @ct_mix_columns(%y#0, %y#1, %y#2, %y#3, %y#4, %y#5, %y#6, %y#7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
      %k:8 = func.call @ct_ark(%sk, %u, %m#0, %m#1, %m#2, %m#3, %m#4, %m#5, %m#6, %m#7) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
      scf.yield %k#0, %k#1, %k#2, %k#3, %k#4, %k#5, %k#6, %k#7 : i64, i64, i64, i64, i64, i64, i64, i64
    }
    %fx:8 = func.call @ct_sbox(%r#0, %r#1, %r#2, %r#3, %r#4, %r#5, %r#6, %r#7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %fy:8 = func.call @ct_shift_rows(%fx#0, %fx#1, %fx#2, %fx#3, %fx#4, %fx#5, %fx#6, %fx#7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %fk:8 = func.call @ct_ark(%sk, %nr, %fy#0, %fy#1, %fy#2, %fy#3, %fy#4, %fy#5, %fy#6, %fy#7) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %o:8 = func.call @ct_ortho(%fk#0, %fk#1, %fk#2, %fk#3, %fk#4, %fk#5, %fk#6, %fk#7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %w0:4 = func.call @ct_interleave_out(%o#0, %o#4) : (i64, i64) -> (i64, i64, i64, i64)
    %w1:4 = func.call @ct_interleave_out(%o#1, %o#5) : (i64, i64) -> (i64, i64, i64, i64)
    %w2:4 = func.call @ct_interleave_out(%o#2, %o#6) : (i64, i64) -> (i64, i64, i64, i64)
    %w3:4 = func.call @ct_interleave_out(%o#3, %o#7) : (i64, i64) -> (i64, i64, i64, i64)
    func.call @ct_store4(%w, %c0, %w0#0, %w0#1, %w0#2, %w0#3) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %c4b = arith.constant 4 : i64
    %c8b = arith.constant 8 : i64
    %c12b = arith.constant 12 : i64
    func.call @ct_store4(%w, %c4b, %w1#0, %w1#1, %w1#2, %w1#3) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @ct_store4(%w, %c8b, %w2#0, %w2#1, %w2#2, %w2#3) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @ct_store4(%w, %c12b, %w3#0, %w3#1, %w3#2, %w3#3) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  // The sixteen 32-bit words at w, zero-extended.
  func.func private @ct_load16(%w: !llvm.ptr) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) {
    %p1 = llvm.getelementptr %w[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %p2 = llvm.getelementptr %w[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %p3 = llvm.getelementptr %w[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %p4 = llvm.getelementptr %w[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %p5 = llvm.getelementptr %w[5] : (!llvm.ptr) -> !llvm.ptr, i32
    %p6 = llvm.getelementptr %w[6] : (!llvm.ptr) -> !llvm.ptr, i32
    %p7 = llvm.getelementptr %w[7] : (!llvm.ptr) -> !llvm.ptr, i32
    %p8 = llvm.getelementptr %w[8] : (!llvm.ptr) -> !llvm.ptr, i32
    %p9 = llvm.getelementptr %w[9] : (!llvm.ptr) -> !llvm.ptr, i32
    %p10 = llvm.getelementptr %w[10] : (!llvm.ptr) -> !llvm.ptr, i32
    %p11 = llvm.getelementptr %w[11] : (!llvm.ptr) -> !llvm.ptr, i32
    %p12 = llvm.getelementptr %w[12] : (!llvm.ptr) -> !llvm.ptr, i32
    %p13 = llvm.getelementptr %w[13] : (!llvm.ptr) -> !llvm.ptr, i32
    %p14 = llvm.getelementptr %w[14] : (!llvm.ptr) -> !llvm.ptr, i32
    %p15 = llvm.getelementptr %w[15] : (!llvm.ptr) -> !llvm.ptr, i32
    %v0 = llvm.load %w {alignment = 4 : i64} : !llvm.ptr -> i32
    %v1 = llvm.load %p1 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v2 = llvm.load %p2 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v3 = llvm.load %p3 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v4 = llvm.load %p4 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v5 = llvm.load %p5 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v6 = llvm.load %p6 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v7 = llvm.load %p7 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v8 = llvm.load %p8 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v9 = llvm.load %p9 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v10 = llvm.load %p10 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v11 = llvm.load %p11 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v12 = llvm.load %p12 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v13 = llvm.load %p13 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v14 = llvm.load %p14 {alignment = 4 : i64} : !llvm.ptr -> i32
    %v15 = llvm.load %p15 {alignment = 4 : i64} : !llvm.ptr -> i32
    %x0 = arith.extui %v0 : i32 to i64
    %x1 = arith.extui %v1 : i32 to i64
    %x2 = arith.extui %v2 : i32 to i64
    %x3 = arith.extui %v3 : i32 to i64
    %x4 = arith.extui %v4 : i32 to i64
    %x5 = arith.extui %v5 : i32 to i64
    %x6 = arith.extui %v6 : i32 to i64
    %x7 = arith.extui %v7 : i32 to i64
    %x8 = arith.extui %v8 : i32 to i64
    %x9 = arith.extui %v9 : i32 to i64
    %x10 = arith.extui %v10 : i32 to i64
    %x11 = arith.extui %v11 : i32 to i64
    %x12 = arith.extui %v12 : i32 to i64
    %x13 = arith.extui %v13 : i32 to i64
    %x14 = arith.extui %v14 : i32 to i64
    %x15 = arith.extui %v15 : i32 to i64
    return %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %x8, %x9, %x10, %x11, %x12, %x13, %x14, %x15 : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
  }

  // w[at .. at + 4) = the low 32 bits of a, b, c, d.
  func.func private @ct_store4(%w: !llvm.ptr, %at: i64, %a: i64, %b: i64, %c: i64, %d: i64) {
    %p0 = llvm.getelementptr %w[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %a32 = arith.trunci %a : i64 to i32
    %b32 = arith.trunci %b : i64 to i32
    %c32 = arith.trunci %c : i64 to i32
    %d32 = arith.trunci %d : i64 to i32
    llvm.store %a32, %p0 {alignment = 4 : i64} : i32, !llvm.ptr
    llvm.store %b32, %p1 {alignment = 4 : i64} : i32, !llvm.ptr
    llvm.store %c32, %p2 {alignment = 4 : i64} : i32, !llvm.ptr
    llvm.store %d32, %p3 {alignment = 4 : i64} : i32, !llvm.ptr
    return
  }

  // Counter mode on the bitsliced cipher, four counter blocks per call of
  // ct_enc4; the final partial group goes through the same 64-byte buffer.
  func.func private @ctr_ct(%ks: !llvm.ptr, %iv: !llvm.ptr, %ctr: i32, %in: !llvm.ptr, %out: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c960 = arith.constant 960 : i64
    %one = arith.constant 1 : i32
    %four = arith.constant 4 : i32
    %sk = llvm.alloca %c960 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %w = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %nr = func.call @ct_keys(%ks, %sk) : (!llvm.ptr, !llvm.ptr) -> i64
    %p1 = llvm.getelementptr %iv[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %iv[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %n0 = llvm.load %iv {alignment = 1 : i64} : !llvm.ptr -> i32
    %n1 = llvm.load %p1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %n2 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %e = scf.for %off = %c0 to %len step %c64 iter_args(%c = %ctr) -> (i32) : i64 {
      %cn = scf.for %b = %c0 to %c4 step %c1 iter_args(%cc = %c) -> (i32) : i64 {
        %bw = arith.muli %b, %c4 : i64
        %q0 = llvm.getelementptr %w[%bw] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, i32
        %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, i32
        %q3 = llvm.getelementptr %q0[3] : (!llvm.ptr) -> !llvm.ptr, i32
        llvm.store %n0, %q0 {alignment = 4 : i64} : i32, !llvm.ptr
        llvm.store %n1, %q1 {alignment = 4 : i64} : i32, !llvm.ptr
        llvm.store %n2, %q2 {alignment = 4 : i64} : i32, !llvm.ptr
        %be = llvm.intr.bswap(%cc) : (i32) -> i32
        llvm.store %be, %q3 {alignment = 4 : i64} : i32, !llvm.ptr
        %nx = arith.addi %cc, %one : i32
        scf.yield %nx : i32
      }
      func.call @ct_enc4(%sk, %nr, %w) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      %left = arith.subi %len, %off : i64
      %take = arith.minui %left, %c64 : i64
      %full = arith.cmpi eq, %take, %c64 : i64
      %sp = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dp = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %full {
        scf.for %i = %c0 to %c8 step %c1 : i64 {
          %s = llvm.getelementptr %sp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %k = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %d = llvm.getelementptr %dp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %x = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> i64
          %y = llvm.load %k {alignment = 8 : i64} : !llvm.ptr -> i64
          %z = arith.xori %x, %y : i64
          llvm.store %z, %d {alignment = 1 : i64} : i64, !llvm.ptr
        }
      } else {
        scf.for %i = %c0 to %take step %c1 : i64 {
          %s = llvm.getelementptr %sp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %k = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %d = llvm.getelementptr %dp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %x = llvm.load %s : !llvm.ptr -> i8
          %y = llvm.load %k : !llvm.ptr -> i8
          %z = arith.xori %x, %y : i8
          llvm.store %z, %d : i8, !llvm.ptr
        }
      }
      scf.yield %cn : i32
    }
    llvm.call @ct_wipe(%w, %c64) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%sk, %c960) : (!llvm.ptr, i64) -> ()
    return
  }

  // Encrypts n <= 4 blocks from in to out on the bitsliced cipher.
  func.func private @blocks_ct(%ks: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %nbytes: i64) {
    %c0 = arith.constant 0 : i8
    %c64 = arith.constant 64 : i64
    %c960 = arith.constant 960 : i64
    %sk = llvm.alloca %c960 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %w = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%w, %c0, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memcpy"(%w, %in, %nbytes) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %nr = func.call @ct_keys(%ks, %sk) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @ct_enc4(%sk, %nr, %w) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    "llvm.intr.memcpy"(%out, %w, %nbytes) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%w, %c64) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%sk, %c960) : (!llvm.ptr, i64) -> ()
    return
  }

  //===-- interface -----------------------------------------------------===//

  func.func private @aes_sub_word(%w: i32) -> i32 {
    %ni = func.call @use_aesni() : () -> i1
    %r = scf.if %ni -> (i32) {
      %s = llvm.call @sub_word_ni(%w) : (i32) -> i32
      scf.yield %s : i32
    } else {
      %s = func.call @sub_word_ct(%w) : (i32) -> i32
      scf.yield %s : i32
    }
    return %r : i32
  }

  func.func @aes_key_init(%ks: !llvm.ptr, %key: !llvm.ptr, %klen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %m1 = arith.constant -1 : i64
    %is16 = arith.cmpi eq, %klen, %c16 : i64
    %is24 = arith.cmpi eq, %klen, %c24 : i64
    %is32 = arith.cmpi eq, %klen, %c32 : i64
    %o1 = arith.ori %is16, %is24 : i1
    %valid = arith.ori %o1, %is32 : i1
    %res = scf.if %valid -> (i64) {
      // Nk = key words, Nr = Nk + 6, total words 4 * (Nr + 1).
      %nk = arith.divui %klen, %c4 : i64
      %nr = arith.addi %nk, %c6 : i64
      %nr1 = arith.addi %nr, %c1 : i64
      %total = arith.muli %nr1, %c4 : i64
      scf.for %i = %c0 to %nk step %c1 : i64 {
        %src = llvm.getelementptr %key[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %w = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i32
        %dst = llvm.getelementptr %ks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %w, %dst {alignment = 4 : i64} : i32, !llvm.ptr
      }
      %rcon0 = arith.constant 1 : i32
      %c8i = arith.constant 8 : i32
      %c128i = arith.constant 128 : i32
      %c1i = arith.constant 1 : i32
      %poly = arith.constant 283 : i32
      %z32 = arith.constant 0 : i32
      %last = scf.for %i = %nk to %total step %c1 iter_args(%rcon = %rcon0) -> (i32) : i64 {
        %im1 = arith.subi %i, %c1 : i64
        %pp = llvm.getelementptr %ks[%im1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %prev = llvm.load %pp {alignment = 4 : i64} : !llvm.ptr -> i32
        %mod = arith.remui %i, %nk : i64
        %first = arith.cmpi eq, %mod, %c0 : i64
        %is8 = arith.cmpi eq, %nk, %c8 : i64
        %mid4 = arith.cmpi eq, %mod, %c4 : i64
        %second = arith.andi %is8, %mid4 : i1
        %t, %nrcon = scf.if %first -> (i32, i32) {
          // RotWord on a little-endian word is a rotate right by 8 bits.
          %rot = llvm.intr.fshr(%prev, %prev, %c8i) : (i32, i32, i32) -> i32
          %s = func.call @aes_sub_word(%rot) : (i32) -> i32
          %x = arith.xori %s, %rcon : i32
          %sh = arith.shli %rcon, %c1i : i32
          %hb = arith.andi %rcon, %c128i : i32
          %wrap = arith.cmpi ne, %hb, %z32 : i32
          %red = arith.xori %sh, %poly : i32
          %next = arith.select %wrap, %red, %sh : i32
          scf.yield %x, %next : i32, i32
        } else {
          %t2 = scf.if %second -> (i32) {
            %s = func.call @aes_sub_word(%prev) : (i32) -> i32
            scf.yield %s : i32
          } else {
            scf.yield %prev : i32
          }
          scf.yield %t2, %rcon : i32, i32
        }
        %ink = arith.subi %i, %nk : i64
        %bp = llvm.getelementptr %ks[%ink] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %back = llvm.load %bp {alignment = 4 : i64} : !llvm.ptr -> i32
        %w = arith.xori %back, %t : i32
        %dst = llvm.getelementptr %ks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %w, %dst {alignment = 4 : i64} : i32, !llvm.ptr
        scf.yield %nrcon : i32
      }
      %np = llvm.getelementptr %ks[30] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %nr, %np {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %m1 : i64
    }
    return %res : i64
  }

  func.func @aes_encrypt_block(%ks: !llvm.ptr, %out: !llvm.ptr, %in: !llvm.ptr) {
    %ni = func.call @use_aesni() : () -> i1
    scf.if %ni {
      llvm.call @block_ni(%ks, %out, %in) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    } else {
      %c16 = arith.constant 16 : i64
      func.call @blocks_ct(%ks, %in, %out, %c16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @aes_encrypt8(%ks: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) {
    %v = func.call @use_vaes() : () -> i1
    %ni = func.call @use_aesni() : () -> i1
    scf.if %v {
      llvm.call @enc8_vaes(%ks, %in, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    } else {
      scf.if %ni {
        llvm.call @enc8_ni_mem(%ks, %in, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      } else {
        %c64 = arith.constant 64 : i64
        func.call @blocks_ct(%ks, %in, %out, %c64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        %i2 = llvm.getelementptr %in[64] : (!llvm.ptr) -> !llvm.ptr, i8
        %o2 = llvm.getelementptr %out[64] : (!llvm.ptr) -> !llvm.ptr, i8
        func.call @blocks_ct(%ks, %i2, %o2, %c64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func @aes_ctr32_xor(%ks: !llvm.ptr, %iv: !llvm.ptr, %ctr: i32, %in: !llvm.ptr, %out: !llvm.ptr, %len: i64) {
    %v = func.call @use_vaes() : () -> i1
    %ni = func.call @use_aesni() : () -> i1
    scf.if %v {
      llvm.call @ctr_vaes(%ks, %iv, %ctr, %in, %out, %len) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      scf.if %ni {
        llvm.call @ctr_ni(%ks, %iv, %ctr, %in, %out, %len) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        func.call @ctr_ct(%ks, %iv, %ctr, %in, %out, %len) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    return
  }
}
