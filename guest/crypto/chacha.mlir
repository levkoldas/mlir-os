// ChaCha20 stream cipher (RFC 8439 §2.1-2.4): 256-bit key, 32-bit block
// counter, 96-bit nonce.
//
//   chacha20_block(out, key, counter, nonce)   one 64-byte keystream block
//   chacha20_xor(out, in, len, key, counter, nonce)
//       out = in XOR keystream starting at block `counter`; out may equal
//       in.  Keystream buffers are wiped before returning.
//
// chacha20_block keeps the 16-word state in SSA values across the 10
// double rounds (column then diagonal quarter rounds), so it lives in
// registers.  chacha20_xor computes independent blocks in vector lanes
// (D. J. Bernstein, "ChaCha, a variant of Salsa20", 2008, §4; the
// "vertical" layout of Goll & Gueron, "Vectorization on ChaCha Stream
// Cipher", ITNG 2014): word w of the state of blocks counter + i is lane i
// of vector w, so a quarter round is the same twelve vector operations for
// every lane and the block counter is the only lane-varying input.  Eight
// blocks (512 bytes) per step in 256-bit registers when the CPU has AVX2
// (core/cpufeat.mlir), otherwise four blocks (256 bytes) in the baseline
// 128-bit SSE2 registers; the lanes are transposed back to block order with
// 32- and 64-bit interleaves before the XOR.  The final partial group runs
// through a stack buffer with the four-block kernel, so short records cost
// one four-block step.  No secret-dependent branches or memory indices.
// O(n) time, O(1) space.
module {
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @cpu_features() -> i64

  func.func private @qr(%a: i32, %b: i32, %c: i32, %d: i32) -> (i32, i32, i32, i32) {
    %r16 = arith.constant 16 : i32
    %r12 = arith.constant 12 : i32
    %r8 = arith.constant 8 : i32
    %r7 = arith.constant 7 : i32
    %a1 = arith.addi %a, %b : i32
    %d1x = arith.xori %d, %a1 : i32
    %d1 = llvm.intr.fshl(%d1x, %d1x, %r16) : (i32, i32, i32) -> i32
    %c1 = arith.addi %c, %d1 : i32
    %b1x = arith.xori %b, %c1 : i32
    %b1 = llvm.intr.fshl(%b1x, %b1x, %r12) : (i32, i32, i32) -> i32
    %a2 = arith.addi %a1, %b1 : i32
    %d2x = arith.xori %d1, %a2 : i32
    %d2 = llvm.intr.fshl(%d2x, %d2x, %r8) : (i32, i32, i32) -> i32
    %c2 = arith.addi %c1, %d2 : i32
    %b2x = arith.xori %b1, %c2 : i32
    %b2 = llvm.intr.fshl(%b2x, %b2x, %r7) : (i32, i32, i32) -> i32
    return %a2, %b2, %c2, %d2 : i32, i32, i32, i32
  }

  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i32 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i32
    return %v : i32
  }

  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i32, %s: i32) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %w = arith.addi %v, %s : i32
    llvm.store %w, %q {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }

  func.func @chacha20_block(%out: !llvm.ptr, %key: !llvm.ptr, %counter: i32, %nonce: !llvm.ptr) {
    %i0 = arith.constant 0 : i64
    %i1 = arith.constant 1 : i64
    %i2 = arith.constant 2 : i64
    %i3 = arith.constant 3 : i64
    %i4 = arith.constant 4 : i64
    %i5 = arith.constant 5 : i64
    %i6 = arith.constant 6 : i64
    %i7 = arith.constant 7 : i64
    %i8 = arith.constant 8 : i64
    %i9 = arith.constant 9 : i64
    %i10 = arith.constant 10 : i64
    %i11 = arith.constant 11 : i64
    %i12 = arith.constant 12 : i64
    %i13 = arith.constant 13 : i64
    %i14 = arith.constant 14 : i64
    %i15 = arith.constant 15 : i64
    // "expand 32-byte k"
    %s0 = arith.constant 1634760805 : i32
    %s1 = arith.constant 857760878 : i32
    %s2 = arith.constant 2036477234 : i32
    %s3 = arith.constant 1797285236 : i32
    %s4 = func.call @ld32(%key, %i0) : (!llvm.ptr, i64) -> i32
    %s5 = func.call @ld32(%key, %i1) : (!llvm.ptr, i64) -> i32
    %s6 = func.call @ld32(%key, %i2) : (!llvm.ptr, i64) -> i32
    %s7 = func.call @ld32(%key, %i3) : (!llvm.ptr, i64) -> i32
    %s8 = func.call @ld32(%key, %i4) : (!llvm.ptr, i64) -> i32
    %s9 = func.call @ld32(%key, %i5) : (!llvm.ptr, i64) -> i32
    %s10 = func.call @ld32(%key, %i6) : (!llvm.ptr, i64) -> i32
    %s11 = func.call @ld32(%key, %i7) : (!llvm.ptr, i64) -> i32
    %s13 = func.call @ld32(%nonce, %i0) : (!llvm.ptr, i64) -> i32
    %s14 = func.call @ld32(%nonce, %i1) : (!llvm.ptr, i64) -> i32
    %s15 = func.call @ld32(%nonce, %i2) : (!llvm.ptr, i64) -> i32
    %x:16 = scf.for %r = %i0 to %i10 step %i1
        iter_args(%x0 = %s0, %x1 = %s1, %x2 = %s2, %x3 = %s3, %x4 = %s4, %x5 = %s5, %x6 = %s6, %x7 = %s7,
                  %x8 = %s8, %x9 = %s9, %x10 = %s10, %x11 = %s11, %x12 = %counter, %x13 = %s13, %x14 = %s14, %x15 = %s15)
        -> (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32) : i64 {
      %a0, %a4, %a8, %a12 = func.call @qr(%x0, %x4, %x8, %x12) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
      %a1, %a5, %a9, %a13 = func.call @qr(%x1, %x5, %x9, %x13) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
      %a2, %a6, %a10, %a14 = func.call @qr(%x2, %x6, %x10, %x14) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
      %a3, %a7, %a11, %a15 = func.call @qr(%x3, %x7, %x11, %x15) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
      %b0, %b5, %b10, %b15 = func.call @qr(%a0, %a5, %a10, %a15) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
      %b1, %b6, %b11, %b12 = func.call @qr(%a1, %a6, %a11, %a12) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
      %b2, %b7, %b8, %b13 = func.call @qr(%a2, %a7, %a8, %a13) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
      %b3, %b4, %b9, %b14 = func.call @qr(%a3, %a4, %a9, %a14) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
      scf.yield %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8, %b9, %b10, %b11, %b12, %b13, %b14, %b15
          : i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32
    }
    func.call @st32(%out, %i0, %x#0, %s0) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i1, %x#1, %s1) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i2, %x#2, %s2) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i3, %x#3, %s3) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i4, %x#4, %s4) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i5, %x#5, %s5) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i6, %x#6, %s6) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i7, %x#7, %s7) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i8, %x#8, %s8) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i9, %x#9, %s9) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i10, %x#10, %s10) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i11, %x#11, %s11) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i12, %x#12, %counter) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i13, %x#13, %s13) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i14, %x#14, %s14) : (!llvm.ptr, i64, i32, i32) -> ()
    func.call @st32(%out, %i15, %x#15, %s15) : (!llvm.ptr, i64, i32, i32) -> ()
    return
  }

  func.func private @qr4(%a: vector<4xi32>, %b: vector<4xi32>, %c: vector<4xi32>, %d: vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) {
    %r16 = arith.constant dense<16> : vector<4xi32>
    %r12 = arith.constant dense<12> : vector<4xi32>
    %r8 = arith.constant dense<8> : vector<4xi32>
    %r7 = arith.constant dense<7> : vector<4xi32>
    %a1 = arith.addi %a, %b : vector<4xi32>
    %d1x = arith.xori %d, %a1 : vector<4xi32>
    %d1 = llvm.intr.fshl(%d1x, %d1x, %r16) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
    %c1 = arith.addi %c, %d1 : vector<4xi32>
    %b1x = arith.xori %b, %c1 : vector<4xi32>
    %b1 = llvm.intr.fshl(%b1x, %b1x, %r12) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
    %a2 = arith.addi %a1, %b1 : vector<4xi32>
    %d2x = arith.xori %d1, %a2 : vector<4xi32>
    %d2 = llvm.intr.fshl(%d2x, %d2x, %r8) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
    %c2 = arith.addi %c1, %d2 : vector<4xi32>
    %b2x = arith.xori %b1, %c2 : vector<4xi32>
    %b2 = llvm.intr.fshl(%b2x, %b2x, %r7) : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
    return %a2, %b2, %c2, %d2 : vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>
  }

  // Keystream blocks counter .. counter + 3 in 4 lanes (lane i = block
  // counter + i), XORed into 256 bytes from %in to %out.
  func.func private @blocks4(%key: !llvm.ptr, %counter: i32, %nonce: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) {
    %i0 = arith.constant 0 : i64
    %i1 = arith.constant 1 : i64
    %i10 = arith.constant 10 : i64
    %w0s = arith.constant 1634760805 : i32
    %s0 = vector.broadcast %w0s : i32 to vector<4xi32>
    %w1s = arith.constant 857760878 : i32
    %s1 = vector.broadcast %w1s : i32 to vector<4xi32>
    %w2s = arith.constant 2036477234 : i32
    %s2 = vector.broadcast %w2s : i32 to vector<4xi32>
    %w3s = arith.constant 1797285236 : i32
    %s3 = vector.broadcast %w3s : i32 to vector<4xi32>
    %kp0 = llvm.getelementptr %key[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw0 = llvm.load %kp0 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s4 = vector.broadcast %kw0 : i32 to vector<4xi32>
    %kp1 = llvm.getelementptr %key[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw1 = llvm.load %kp1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s5 = vector.broadcast %kw1 : i32 to vector<4xi32>
    %kp2 = llvm.getelementptr %key[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw2 = llvm.load %kp2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s6 = vector.broadcast %kw2 : i32 to vector<4xi32>
    %kp3 = llvm.getelementptr %key[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw3 = llvm.load %kp3 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s7 = vector.broadcast %kw3 : i32 to vector<4xi32>
    %kp4 = llvm.getelementptr %key[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw4 = llvm.load %kp4 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s8 = vector.broadcast %kw4 : i32 to vector<4xi32>
    %kp5 = llvm.getelementptr %key[5] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw5 = llvm.load %kp5 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s9 = vector.broadcast %kw5 : i32 to vector<4xi32>
    %kp6 = llvm.getelementptr %key[6] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw6 = llvm.load %kp6 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s10 = vector.broadcast %kw6 : i32 to vector<4xi32>
    %kp7 = llvm.getelementptr %key[7] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw7 = llvm.load %kp7 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s11 = vector.broadcast %kw7 : i32 to vector<4xi32>
    %cb = vector.broadcast %counter : i32 to vector<4xi32>
    %lane = arith.constant dense<[0, 1, 2, 3]> : vector<4xi32>
    %s12 = arith.addi %cb, %lane : vector<4xi32>
    %np0 = llvm.getelementptr %nonce[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %nw0 = llvm.load %np0 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s13 = vector.broadcast %nw0 : i32 to vector<4xi32>
    %np1 = llvm.getelementptr %nonce[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %nw1 = llvm.load %np1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s14 = vector.broadcast %nw1 : i32 to vector<4xi32>
    %np2 = llvm.getelementptr %nonce[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %nw2 = llvm.load %np2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s15 = vector.broadcast %nw2 : i32 to vector<4xi32>
    %x:16 = scf.for %r = %i0 to %i10 step %i1 iter_args(%x0 = %s0, %x1 = %s1, %x2 = %s2, %x3 = %s3, %x4 = %s4, %x5 = %s5, %x6 = %s6, %x7 = %s7, %x8 = %s8, %x9 = %s9, %x10 = %s10, %x11 = %s11, %x12 = %s12, %x13 = %s13, %x14 = %s14, %x15 = %s15) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) : i64 {
      %a0, %a4, %a8, %a12 = func.call @qr4(%x0, %x4, %x8, %x12) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
      %a1, %a5, %a9, %a13 = func.call @qr4(%x1, %x5, %x9, %x13) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
      %a2, %a6, %a10, %a14 = func.call @qr4(%x2, %x6, %x10, %x14) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
      %a3, %a7, %a11, %a15 = func.call @qr4(%x3, %x7, %x11, %x15) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
      %b0, %b5, %b10, %b15 = func.call @qr4(%a0, %a5, %a10, %a15) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
      %b1, %b6, %b11, %b12 = func.call @qr4(%a1, %a6, %a11, %a12) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
      %b2, %b7, %b8, %b13 = func.call @qr4(%a2, %a7, %a8, %a13) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
      %b3, %b4, %b9, %b14 = func.call @qr4(%a3, %a4, %a9, %a14) : (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>) -> (vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>)
      scf.yield %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8, %b9, %b10, %b11, %b12, %b13, %b14, %b15 : vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>, vector<4xi32>
    }
    %y0 = arith.addi %x#0, %s0 : vector<4xi32>
    %y1 = arith.addi %x#1, %s1 : vector<4xi32>
    %y2 = arith.addi %x#2, %s2 : vector<4xi32>
    %y3 = arith.addi %x#3, %s3 : vector<4xi32>
    %y4 = arith.addi %x#4, %s4 : vector<4xi32>
    %y5 = arith.addi %x#5, %s5 : vector<4xi32>
    %y6 = arith.addi %x#6, %s6 : vector<4xi32>
    %y7 = arith.addi %x#7, %s7 : vector<4xi32>
    %y8 = arith.addi %x#8, %s8 : vector<4xi32>
    %y9 = arith.addi %x#9, %s9 : vector<4xi32>
    %y10 = arith.addi %x#10, %s10 : vector<4xi32>
    %y11 = arith.addi %x#11, %s11 : vector<4xi32>
    %y12 = arith.addi %x#12, %s12 : vector<4xi32>
    %y13 = arith.addi %x#13, %s13 : vector<4xi32>
    %y14 = arith.addi %x#14, %s14 : vector<4xi32>
    %y15 = arith.addi %x#15, %s15 : vector<4xi32>
    %t00 = llvm.shufflevector %y0, %y1 [0, 4, 1, 5] : vector<4xi32>
    %t01 = llvm.shufflevector %y0, %y1 [2, 6, 3, 7] : vector<4xi32>
    %t02 = llvm.shufflevector %y2, %y3 [0, 4, 1, 5] : vector<4xi32>
    %t03 = llvm.shufflevector %y2, %y3 [2, 6, 3, 7] : vector<4xi32>
    %q00 = llvm.bitcast %t00 : vector<4xi32> to vector<2xi64>
    %q01 = llvm.bitcast %t01 : vector<4xi32> to vector<2xi64>
    %q02 = llvm.bitcast %t02 : vector<4xi32> to vector<2xi64>
    %q03 = llvm.bitcast %t03 : vector<4xi32> to vector<2xi64>
    %u00 = llvm.shufflevector %q00, %q02 [0, 2] : vector<2xi64>
    %u01 = llvm.shufflevector %q00, %q02 [1, 3] : vector<2xi64>
    %u02 = llvm.shufflevector %q01, %q03 [0, 2] : vector<2xi64>
    %u03 = llvm.shufflevector %q01, %q03 [1, 3] : vector<2xi64>
    %lo00 = llvm.bitcast %u00 : vector<2xi64> to vector<4xi32>
    %ip0_0 = llvm.getelementptr %in[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_0 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_0 = llvm.load %ip0_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_0 = arith.xori %iv0_0, %lo00 : vector<4xi32>
    llvm.store %ov0_0, %op0_0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo01 = llvm.bitcast %u01 : vector<2xi64> to vector<4xi32>
    %ip0_1 = llvm.getelementptr %in[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_1 = llvm.getelementptr %out[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_1 = llvm.load %ip0_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_1 = arith.xori %iv0_1, %lo01 : vector<4xi32>
    llvm.store %ov0_1, %op0_1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo02 = llvm.bitcast %u02 : vector<2xi64> to vector<4xi32>
    %ip0_2 = llvm.getelementptr %in[128] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_2 = llvm.getelementptr %out[128] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_2 = llvm.load %ip0_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_2 = arith.xori %iv0_2, %lo02 : vector<4xi32>
    llvm.store %ov0_2, %op0_2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo03 = llvm.bitcast %u03 : vector<2xi64> to vector<4xi32>
    %ip0_3 = llvm.getelementptr %in[192] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_3 = llvm.getelementptr %out[192] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_3 = llvm.load %ip0_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_3 = arith.xori %iv0_3, %lo03 : vector<4xi32>
    llvm.store %ov0_3, %op0_3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %t10 = llvm.shufflevector %y4, %y5 [0, 4, 1, 5] : vector<4xi32>
    %t11 = llvm.shufflevector %y4, %y5 [2, 6, 3, 7] : vector<4xi32>
    %t12 = llvm.shufflevector %y6, %y7 [0, 4, 1, 5] : vector<4xi32>
    %t13 = llvm.shufflevector %y6, %y7 [2, 6, 3, 7] : vector<4xi32>
    %q10 = llvm.bitcast %t10 : vector<4xi32> to vector<2xi64>
    %q11 = llvm.bitcast %t11 : vector<4xi32> to vector<2xi64>
    %q12 = llvm.bitcast %t12 : vector<4xi32> to vector<2xi64>
    %q13 = llvm.bitcast %t13 : vector<4xi32> to vector<2xi64>
    %u10 = llvm.shufflevector %q10, %q12 [0, 2] : vector<2xi64>
    %u11 = llvm.shufflevector %q10, %q12 [1, 3] : vector<2xi64>
    %u12 = llvm.shufflevector %q11, %q13 [0, 2] : vector<2xi64>
    %u13 = llvm.shufflevector %q11, %q13 [1, 3] : vector<2xi64>
    %lo10 = llvm.bitcast %u10 : vector<2xi64> to vector<4xi32>
    %ip1_0 = llvm.getelementptr %in[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_0 = llvm.getelementptr %out[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_0 = llvm.load %ip1_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_0 = arith.xori %iv1_0, %lo10 : vector<4xi32>
    llvm.store %ov1_0, %op1_0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo11 = llvm.bitcast %u11 : vector<2xi64> to vector<4xi32>
    %ip1_1 = llvm.getelementptr %in[80] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_1 = llvm.getelementptr %out[80] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_1 = llvm.load %ip1_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_1 = arith.xori %iv1_1, %lo11 : vector<4xi32>
    llvm.store %ov1_1, %op1_1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo12 = llvm.bitcast %u12 : vector<2xi64> to vector<4xi32>
    %ip1_2 = llvm.getelementptr %in[144] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_2 = llvm.getelementptr %out[144] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_2 = llvm.load %ip1_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_2 = arith.xori %iv1_2, %lo12 : vector<4xi32>
    llvm.store %ov1_2, %op1_2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo13 = llvm.bitcast %u13 : vector<2xi64> to vector<4xi32>
    %ip1_3 = llvm.getelementptr %in[208] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_3 = llvm.getelementptr %out[208] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_3 = llvm.load %ip1_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_3 = arith.xori %iv1_3, %lo13 : vector<4xi32>
    llvm.store %ov1_3, %op1_3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %t20 = llvm.shufflevector %y8, %y9 [0, 4, 1, 5] : vector<4xi32>
    %t21 = llvm.shufflevector %y8, %y9 [2, 6, 3, 7] : vector<4xi32>
    %t22 = llvm.shufflevector %y10, %y11 [0, 4, 1, 5] : vector<4xi32>
    %t23 = llvm.shufflevector %y10, %y11 [2, 6, 3, 7] : vector<4xi32>
    %q20 = llvm.bitcast %t20 : vector<4xi32> to vector<2xi64>
    %q21 = llvm.bitcast %t21 : vector<4xi32> to vector<2xi64>
    %q22 = llvm.bitcast %t22 : vector<4xi32> to vector<2xi64>
    %q23 = llvm.bitcast %t23 : vector<4xi32> to vector<2xi64>
    %u20 = llvm.shufflevector %q20, %q22 [0, 2] : vector<2xi64>
    %u21 = llvm.shufflevector %q20, %q22 [1, 3] : vector<2xi64>
    %u22 = llvm.shufflevector %q21, %q23 [0, 2] : vector<2xi64>
    %u23 = llvm.shufflevector %q21, %q23 [1, 3] : vector<2xi64>
    %lo20 = llvm.bitcast %u20 : vector<2xi64> to vector<4xi32>
    %ip2_0 = llvm.getelementptr %in[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_0 = llvm.getelementptr %out[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_0 = llvm.load %ip2_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_0 = arith.xori %iv2_0, %lo20 : vector<4xi32>
    llvm.store %ov2_0, %op2_0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo21 = llvm.bitcast %u21 : vector<2xi64> to vector<4xi32>
    %ip2_1 = llvm.getelementptr %in[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_1 = llvm.getelementptr %out[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_1 = llvm.load %ip2_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_1 = arith.xori %iv2_1, %lo21 : vector<4xi32>
    llvm.store %ov2_1, %op2_1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo22 = llvm.bitcast %u22 : vector<2xi64> to vector<4xi32>
    %ip2_2 = llvm.getelementptr %in[160] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_2 = llvm.getelementptr %out[160] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_2 = llvm.load %ip2_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_2 = arith.xori %iv2_2, %lo22 : vector<4xi32>
    llvm.store %ov2_2, %op2_2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo23 = llvm.bitcast %u23 : vector<2xi64> to vector<4xi32>
    %ip2_3 = llvm.getelementptr %in[224] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_3 = llvm.getelementptr %out[224] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_3 = llvm.load %ip2_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_3 = arith.xori %iv2_3, %lo23 : vector<4xi32>
    llvm.store %ov2_3, %op2_3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %t30 = llvm.shufflevector %y12, %y13 [0, 4, 1, 5] : vector<4xi32>
    %t31 = llvm.shufflevector %y12, %y13 [2, 6, 3, 7] : vector<4xi32>
    %t32 = llvm.shufflevector %y14, %y15 [0, 4, 1, 5] : vector<4xi32>
    %t33 = llvm.shufflevector %y14, %y15 [2, 6, 3, 7] : vector<4xi32>
    %q30 = llvm.bitcast %t30 : vector<4xi32> to vector<2xi64>
    %q31 = llvm.bitcast %t31 : vector<4xi32> to vector<2xi64>
    %q32 = llvm.bitcast %t32 : vector<4xi32> to vector<2xi64>
    %q33 = llvm.bitcast %t33 : vector<4xi32> to vector<2xi64>
    %u30 = llvm.shufflevector %q30, %q32 [0, 2] : vector<2xi64>
    %u31 = llvm.shufflevector %q30, %q32 [1, 3] : vector<2xi64>
    %u32 = llvm.shufflevector %q31, %q33 [0, 2] : vector<2xi64>
    %u33 = llvm.shufflevector %q31, %q33 [1, 3] : vector<2xi64>
    %lo30 = llvm.bitcast %u30 : vector<2xi64> to vector<4xi32>
    %ip3_0 = llvm.getelementptr %in[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_0 = llvm.getelementptr %out[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_0 = llvm.load %ip3_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_0 = arith.xori %iv3_0, %lo30 : vector<4xi32>
    llvm.store %ov3_0, %op3_0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo31 = llvm.bitcast %u31 : vector<2xi64> to vector<4xi32>
    %ip3_1 = llvm.getelementptr %in[112] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_1 = llvm.getelementptr %out[112] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_1 = llvm.load %ip3_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_1 = arith.xori %iv3_1, %lo31 : vector<4xi32>
    llvm.store %ov3_1, %op3_1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo32 = llvm.bitcast %u32 : vector<2xi64> to vector<4xi32>
    %ip3_2 = llvm.getelementptr %in[176] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_2 = llvm.getelementptr %out[176] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_2 = llvm.load %ip3_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_2 = arith.xori %iv3_2, %lo32 : vector<4xi32>
    llvm.store %ov3_2, %op3_2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %lo33 = llvm.bitcast %u33 : vector<2xi64> to vector<4xi32>
    %ip3_3 = llvm.getelementptr %in[240] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_3 = llvm.getelementptr %out[240] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_3 = llvm.load %ip3_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_3 = arith.xori %iv3_3, %lo33 : vector<4xi32>
    llvm.store %ov3_3, %op3_3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    return
  }

  func.func private @qr8(%a: vector<8xi32>, %b: vector<8xi32>, %c: vector<8xi32>, %d: vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %r16 = arith.constant dense<16> : vector<8xi32>
    %r12 = arith.constant dense<12> : vector<8xi32>
    %r8 = arith.constant dense<8> : vector<8xi32>
    %r7 = arith.constant dense<7> : vector<8xi32>
    %a1 = arith.addi %a, %b : vector<8xi32>
    %d1x = arith.xori %d, %a1 : vector<8xi32>
    %d1 = llvm.intr.fshl(%d1x, %d1x, %r16) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %c1 = arith.addi %c, %d1 : vector<8xi32>
    %b1x = arith.xori %b, %c1 : vector<8xi32>
    %b1 = llvm.intr.fshl(%b1x, %b1x, %r12) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %a2 = arith.addi %a1, %b1 : vector<8xi32>
    %d2x = arith.xori %d1, %a2 : vector<8xi32>
    %d2 = llvm.intr.fshl(%d2x, %d2x, %r8) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    %c2 = arith.addi %c1, %d2 : vector<8xi32>
    %b2x = arith.xori %b1, %c2 : vector<8xi32>
    %b2 = llvm.intr.fshl(%b2x, %b2x, %r7) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
    return %a2, %b2, %c2, %d2 : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // Keystream blocks counter .. counter + 7 in 8 lanes (lane i = block
  // counter + i), XORed into 512 bytes from %in to %out.
  func.func private @blocks8(%key: !llvm.ptr, %counter: i32, %nonce: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) attributes {llvm.target_features = #llvm.target_features<["+avx2"]>} {
    %i0 = arith.constant 0 : i64
    %i1 = arith.constant 1 : i64
    %i10 = arith.constant 10 : i64
    %w0s = arith.constant 1634760805 : i32
    %s0 = vector.broadcast %w0s : i32 to vector<8xi32>
    %w1s = arith.constant 857760878 : i32
    %s1 = vector.broadcast %w1s : i32 to vector<8xi32>
    %w2s = arith.constant 2036477234 : i32
    %s2 = vector.broadcast %w2s : i32 to vector<8xi32>
    %w3s = arith.constant 1797285236 : i32
    %s3 = vector.broadcast %w3s : i32 to vector<8xi32>
    %kp0 = llvm.getelementptr %key[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw0 = llvm.load %kp0 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s4 = vector.broadcast %kw0 : i32 to vector<8xi32>
    %kp1 = llvm.getelementptr %key[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw1 = llvm.load %kp1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s5 = vector.broadcast %kw1 : i32 to vector<8xi32>
    %kp2 = llvm.getelementptr %key[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw2 = llvm.load %kp2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s6 = vector.broadcast %kw2 : i32 to vector<8xi32>
    %kp3 = llvm.getelementptr %key[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw3 = llvm.load %kp3 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s7 = vector.broadcast %kw3 : i32 to vector<8xi32>
    %kp4 = llvm.getelementptr %key[4] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw4 = llvm.load %kp4 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s8 = vector.broadcast %kw4 : i32 to vector<8xi32>
    %kp5 = llvm.getelementptr %key[5] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw5 = llvm.load %kp5 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s9 = vector.broadcast %kw5 : i32 to vector<8xi32>
    %kp6 = llvm.getelementptr %key[6] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw6 = llvm.load %kp6 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s10 = vector.broadcast %kw6 : i32 to vector<8xi32>
    %kp7 = llvm.getelementptr %key[7] : (!llvm.ptr) -> !llvm.ptr, i32
    %kw7 = llvm.load %kp7 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s11 = vector.broadcast %kw7 : i32 to vector<8xi32>
    %cb = vector.broadcast %counter : i32 to vector<8xi32>
    %lane = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xi32>
    %s12 = arith.addi %cb, %lane : vector<8xi32>
    %np0 = llvm.getelementptr %nonce[0] : (!llvm.ptr) -> !llvm.ptr, i32
    %nw0 = llvm.load %np0 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s13 = vector.broadcast %nw0 : i32 to vector<8xi32>
    %np1 = llvm.getelementptr %nonce[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %nw1 = llvm.load %np1 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s14 = vector.broadcast %nw1 : i32 to vector<8xi32>
    %np2 = llvm.getelementptr %nonce[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %nw2 = llvm.load %np2 {alignment = 1 : i64} : !llvm.ptr -> i32
    %s15 = vector.broadcast %nw2 : i32 to vector<8xi32>
    %x:16 = scf.for %r = %i0 to %i10 step %i1 iter_args(%x0 = %s0, %x1 = %s1, %x2 = %s2, %x3 = %s3, %x4 = %s4, %x5 = %s5, %x6 = %s6, %x7 = %s7, %x8 = %s8, %x9 = %s9, %x10 = %s10, %x11 = %s11, %x12 = %s12, %x13 = %s13, %x14 = %s14, %x15 = %s15) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) : i64 {
      %a0, %a4, %a8, %a12 = func.call @qr8(%x0, %x4, %x8, %x12) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
      %a1, %a5, %a9, %a13 = func.call @qr8(%x1, %x5, %x9, %x13) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
      %a2, %a6, %a10, %a14 = func.call @qr8(%x2, %x6, %x10, %x14) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
      %a3, %a7, %a11, %a15 = func.call @qr8(%x3, %x7, %x11, %x15) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
      %b0, %b5, %b10, %b15 = func.call @qr8(%a0, %a5, %a10, %a15) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
      %b1, %b6, %b11, %b12 = func.call @qr8(%a1, %a6, %a11, %a12) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
      %b2, %b7, %b8, %b13 = func.call @qr8(%a2, %a7, %a8, %a13) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
      %b3, %b4, %b9, %b14 = func.call @qr8(%a3, %a4, %a9, %a14) : (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>)
      scf.yield %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8, %b9, %b10, %b11, %b12, %b13, %b14, %b15 : vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>, vector<8xi32>
    }
    %y0 = arith.addi %x#0, %s0 : vector<8xi32>
    %y1 = arith.addi %x#1, %s1 : vector<8xi32>
    %y2 = arith.addi %x#2, %s2 : vector<8xi32>
    %y3 = arith.addi %x#3, %s3 : vector<8xi32>
    %y4 = arith.addi %x#4, %s4 : vector<8xi32>
    %y5 = arith.addi %x#5, %s5 : vector<8xi32>
    %y6 = arith.addi %x#6, %s6 : vector<8xi32>
    %y7 = arith.addi %x#7, %s7 : vector<8xi32>
    %y8 = arith.addi %x#8, %s8 : vector<8xi32>
    %y9 = arith.addi %x#9, %s9 : vector<8xi32>
    %y10 = arith.addi %x#10, %s10 : vector<8xi32>
    %y11 = arith.addi %x#11, %s11 : vector<8xi32>
    %y12 = arith.addi %x#12, %s12 : vector<8xi32>
    %y13 = arith.addi %x#13, %s13 : vector<8xi32>
    %y14 = arith.addi %x#14, %s14 : vector<8xi32>
    %y15 = arith.addi %x#15, %s15 : vector<8xi32>
    %t00 = llvm.shufflevector %y0, %y1 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %t01 = llvm.shufflevector %y0, %y1 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %t02 = llvm.shufflevector %y2, %y3 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %t03 = llvm.shufflevector %y2, %y3 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %q00 = llvm.bitcast %t00 : vector<8xi32> to vector<4xi64>
    %q01 = llvm.bitcast %t01 : vector<8xi32> to vector<4xi64>
    %q02 = llvm.bitcast %t02 : vector<8xi32> to vector<4xi64>
    %q03 = llvm.bitcast %t03 : vector<8xi32> to vector<4xi64>
    %u00 = llvm.shufflevector %q00, %q02 [0, 4, 2, 6] : vector<4xi64>
    %u01 = llvm.shufflevector %q00, %q02 [1, 5, 3, 7] : vector<4xi64>
    %u02 = llvm.shufflevector %q01, %q03 [0, 4, 2, 6] : vector<4xi64>
    %u03 = llvm.shufflevector %q01, %q03 [1, 5, 3, 7] : vector<4xi64>
    %v00 = llvm.bitcast %u00 : vector<4xi64> to vector<8xi32>
    %lo00 = llvm.shufflevector %v00, %v00 [0, 1, 2, 3] : vector<8xi32>
    %hi00 = llvm.shufflevector %v00, %v00 [4, 5, 6, 7] : vector<8xi32>
    %ip0_0 = llvm.getelementptr %in[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_0 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_0 = llvm.load %ip0_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_0 = arith.xori %iv0_0, %lo00 : vector<4xi32>
    llvm.store %ov0_0, %op0_0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip0_4 = llvm.getelementptr %in[256] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_4 = llvm.getelementptr %out[256] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_4 = llvm.load %ip0_4 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_4 = arith.xori %iv0_4, %hi00 : vector<4xi32>
    llvm.store %ov0_4, %op0_4 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v01 = llvm.bitcast %u01 : vector<4xi64> to vector<8xi32>
    %lo01 = llvm.shufflevector %v01, %v01 [0, 1, 2, 3] : vector<8xi32>
    %hi01 = llvm.shufflevector %v01, %v01 [4, 5, 6, 7] : vector<8xi32>
    %ip0_1 = llvm.getelementptr %in[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_1 = llvm.getelementptr %out[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_1 = llvm.load %ip0_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_1 = arith.xori %iv0_1, %lo01 : vector<4xi32>
    llvm.store %ov0_1, %op0_1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip0_5 = llvm.getelementptr %in[320] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_5 = llvm.getelementptr %out[320] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_5 = llvm.load %ip0_5 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_5 = arith.xori %iv0_5, %hi01 : vector<4xi32>
    llvm.store %ov0_5, %op0_5 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v02 = llvm.bitcast %u02 : vector<4xi64> to vector<8xi32>
    %lo02 = llvm.shufflevector %v02, %v02 [0, 1, 2, 3] : vector<8xi32>
    %hi02 = llvm.shufflevector %v02, %v02 [4, 5, 6, 7] : vector<8xi32>
    %ip0_2 = llvm.getelementptr %in[128] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_2 = llvm.getelementptr %out[128] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_2 = llvm.load %ip0_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_2 = arith.xori %iv0_2, %lo02 : vector<4xi32>
    llvm.store %ov0_2, %op0_2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip0_6 = llvm.getelementptr %in[384] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_6 = llvm.getelementptr %out[384] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_6 = llvm.load %ip0_6 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_6 = arith.xori %iv0_6, %hi02 : vector<4xi32>
    llvm.store %ov0_6, %op0_6 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v03 = llvm.bitcast %u03 : vector<4xi64> to vector<8xi32>
    %lo03 = llvm.shufflevector %v03, %v03 [0, 1, 2, 3] : vector<8xi32>
    %hi03 = llvm.shufflevector %v03, %v03 [4, 5, 6, 7] : vector<8xi32>
    %ip0_3 = llvm.getelementptr %in[192] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_3 = llvm.getelementptr %out[192] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_3 = llvm.load %ip0_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_3 = arith.xori %iv0_3, %lo03 : vector<4xi32>
    llvm.store %ov0_3, %op0_3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip0_7 = llvm.getelementptr %in[448] : (!llvm.ptr) -> !llvm.ptr, i8
    %op0_7 = llvm.getelementptr %out[448] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv0_7 = llvm.load %ip0_7 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov0_7 = arith.xori %iv0_7, %hi03 : vector<4xi32>
    llvm.store %ov0_7, %op0_7 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %t10 = llvm.shufflevector %y4, %y5 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %t11 = llvm.shufflevector %y4, %y5 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %t12 = llvm.shufflevector %y6, %y7 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %t13 = llvm.shufflevector %y6, %y7 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %q10 = llvm.bitcast %t10 : vector<8xi32> to vector<4xi64>
    %q11 = llvm.bitcast %t11 : vector<8xi32> to vector<4xi64>
    %q12 = llvm.bitcast %t12 : vector<8xi32> to vector<4xi64>
    %q13 = llvm.bitcast %t13 : vector<8xi32> to vector<4xi64>
    %u10 = llvm.shufflevector %q10, %q12 [0, 4, 2, 6] : vector<4xi64>
    %u11 = llvm.shufflevector %q10, %q12 [1, 5, 3, 7] : vector<4xi64>
    %u12 = llvm.shufflevector %q11, %q13 [0, 4, 2, 6] : vector<4xi64>
    %u13 = llvm.shufflevector %q11, %q13 [1, 5, 3, 7] : vector<4xi64>
    %v10 = llvm.bitcast %u10 : vector<4xi64> to vector<8xi32>
    %lo10 = llvm.shufflevector %v10, %v10 [0, 1, 2, 3] : vector<8xi32>
    %hi10 = llvm.shufflevector %v10, %v10 [4, 5, 6, 7] : vector<8xi32>
    %ip1_0 = llvm.getelementptr %in[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_0 = llvm.getelementptr %out[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_0 = llvm.load %ip1_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_0 = arith.xori %iv1_0, %lo10 : vector<4xi32>
    llvm.store %ov1_0, %op1_0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip1_4 = llvm.getelementptr %in[272] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_4 = llvm.getelementptr %out[272] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_4 = llvm.load %ip1_4 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_4 = arith.xori %iv1_4, %hi10 : vector<4xi32>
    llvm.store %ov1_4, %op1_4 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v11 = llvm.bitcast %u11 : vector<4xi64> to vector<8xi32>
    %lo11 = llvm.shufflevector %v11, %v11 [0, 1, 2, 3] : vector<8xi32>
    %hi11 = llvm.shufflevector %v11, %v11 [4, 5, 6, 7] : vector<8xi32>
    %ip1_1 = llvm.getelementptr %in[80] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_1 = llvm.getelementptr %out[80] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_1 = llvm.load %ip1_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_1 = arith.xori %iv1_1, %lo11 : vector<4xi32>
    llvm.store %ov1_1, %op1_1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip1_5 = llvm.getelementptr %in[336] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_5 = llvm.getelementptr %out[336] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_5 = llvm.load %ip1_5 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_5 = arith.xori %iv1_5, %hi11 : vector<4xi32>
    llvm.store %ov1_5, %op1_5 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v12 = llvm.bitcast %u12 : vector<4xi64> to vector<8xi32>
    %lo12 = llvm.shufflevector %v12, %v12 [0, 1, 2, 3] : vector<8xi32>
    %hi12 = llvm.shufflevector %v12, %v12 [4, 5, 6, 7] : vector<8xi32>
    %ip1_2 = llvm.getelementptr %in[144] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_2 = llvm.getelementptr %out[144] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_2 = llvm.load %ip1_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_2 = arith.xori %iv1_2, %lo12 : vector<4xi32>
    llvm.store %ov1_2, %op1_2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip1_6 = llvm.getelementptr %in[400] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_6 = llvm.getelementptr %out[400] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_6 = llvm.load %ip1_6 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_6 = arith.xori %iv1_6, %hi12 : vector<4xi32>
    llvm.store %ov1_6, %op1_6 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v13 = llvm.bitcast %u13 : vector<4xi64> to vector<8xi32>
    %lo13 = llvm.shufflevector %v13, %v13 [0, 1, 2, 3] : vector<8xi32>
    %hi13 = llvm.shufflevector %v13, %v13 [4, 5, 6, 7] : vector<8xi32>
    %ip1_3 = llvm.getelementptr %in[208] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_3 = llvm.getelementptr %out[208] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_3 = llvm.load %ip1_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_3 = arith.xori %iv1_3, %lo13 : vector<4xi32>
    llvm.store %ov1_3, %op1_3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip1_7 = llvm.getelementptr %in[464] : (!llvm.ptr) -> !llvm.ptr, i8
    %op1_7 = llvm.getelementptr %out[464] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv1_7 = llvm.load %ip1_7 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov1_7 = arith.xori %iv1_7, %hi13 : vector<4xi32>
    llvm.store %ov1_7, %op1_7 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %t20 = llvm.shufflevector %y8, %y9 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %t21 = llvm.shufflevector %y8, %y9 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %t22 = llvm.shufflevector %y10, %y11 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %t23 = llvm.shufflevector %y10, %y11 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %q20 = llvm.bitcast %t20 : vector<8xi32> to vector<4xi64>
    %q21 = llvm.bitcast %t21 : vector<8xi32> to vector<4xi64>
    %q22 = llvm.bitcast %t22 : vector<8xi32> to vector<4xi64>
    %q23 = llvm.bitcast %t23 : vector<8xi32> to vector<4xi64>
    %u20 = llvm.shufflevector %q20, %q22 [0, 4, 2, 6] : vector<4xi64>
    %u21 = llvm.shufflevector %q20, %q22 [1, 5, 3, 7] : vector<4xi64>
    %u22 = llvm.shufflevector %q21, %q23 [0, 4, 2, 6] : vector<4xi64>
    %u23 = llvm.shufflevector %q21, %q23 [1, 5, 3, 7] : vector<4xi64>
    %v20 = llvm.bitcast %u20 : vector<4xi64> to vector<8xi32>
    %lo20 = llvm.shufflevector %v20, %v20 [0, 1, 2, 3] : vector<8xi32>
    %hi20 = llvm.shufflevector %v20, %v20 [4, 5, 6, 7] : vector<8xi32>
    %ip2_0 = llvm.getelementptr %in[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_0 = llvm.getelementptr %out[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_0 = llvm.load %ip2_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_0 = arith.xori %iv2_0, %lo20 : vector<4xi32>
    llvm.store %ov2_0, %op2_0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip2_4 = llvm.getelementptr %in[288] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_4 = llvm.getelementptr %out[288] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_4 = llvm.load %ip2_4 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_4 = arith.xori %iv2_4, %hi20 : vector<4xi32>
    llvm.store %ov2_4, %op2_4 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v21 = llvm.bitcast %u21 : vector<4xi64> to vector<8xi32>
    %lo21 = llvm.shufflevector %v21, %v21 [0, 1, 2, 3] : vector<8xi32>
    %hi21 = llvm.shufflevector %v21, %v21 [4, 5, 6, 7] : vector<8xi32>
    %ip2_1 = llvm.getelementptr %in[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_1 = llvm.getelementptr %out[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_1 = llvm.load %ip2_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_1 = arith.xori %iv2_1, %lo21 : vector<4xi32>
    llvm.store %ov2_1, %op2_1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip2_5 = llvm.getelementptr %in[352] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_5 = llvm.getelementptr %out[352] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_5 = llvm.load %ip2_5 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_5 = arith.xori %iv2_5, %hi21 : vector<4xi32>
    llvm.store %ov2_5, %op2_5 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v22 = llvm.bitcast %u22 : vector<4xi64> to vector<8xi32>
    %lo22 = llvm.shufflevector %v22, %v22 [0, 1, 2, 3] : vector<8xi32>
    %hi22 = llvm.shufflevector %v22, %v22 [4, 5, 6, 7] : vector<8xi32>
    %ip2_2 = llvm.getelementptr %in[160] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_2 = llvm.getelementptr %out[160] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_2 = llvm.load %ip2_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_2 = arith.xori %iv2_2, %lo22 : vector<4xi32>
    llvm.store %ov2_2, %op2_2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip2_6 = llvm.getelementptr %in[416] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_6 = llvm.getelementptr %out[416] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_6 = llvm.load %ip2_6 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_6 = arith.xori %iv2_6, %hi22 : vector<4xi32>
    llvm.store %ov2_6, %op2_6 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v23 = llvm.bitcast %u23 : vector<4xi64> to vector<8xi32>
    %lo23 = llvm.shufflevector %v23, %v23 [0, 1, 2, 3] : vector<8xi32>
    %hi23 = llvm.shufflevector %v23, %v23 [4, 5, 6, 7] : vector<8xi32>
    %ip2_3 = llvm.getelementptr %in[224] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_3 = llvm.getelementptr %out[224] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_3 = llvm.load %ip2_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_3 = arith.xori %iv2_3, %lo23 : vector<4xi32>
    llvm.store %ov2_3, %op2_3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip2_7 = llvm.getelementptr %in[480] : (!llvm.ptr) -> !llvm.ptr, i8
    %op2_7 = llvm.getelementptr %out[480] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv2_7 = llvm.load %ip2_7 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov2_7 = arith.xori %iv2_7, %hi23 : vector<4xi32>
    llvm.store %ov2_7, %op2_7 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %t30 = llvm.shufflevector %y12, %y13 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %t31 = llvm.shufflevector %y12, %y13 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %t32 = llvm.shufflevector %y14, %y15 [0, 8, 1, 9, 4, 12, 5, 13] : vector<8xi32>
    %t33 = llvm.shufflevector %y14, %y15 [2, 10, 3, 11, 6, 14, 7, 15] : vector<8xi32>
    %q30 = llvm.bitcast %t30 : vector<8xi32> to vector<4xi64>
    %q31 = llvm.bitcast %t31 : vector<8xi32> to vector<4xi64>
    %q32 = llvm.bitcast %t32 : vector<8xi32> to vector<4xi64>
    %q33 = llvm.bitcast %t33 : vector<8xi32> to vector<4xi64>
    %u30 = llvm.shufflevector %q30, %q32 [0, 4, 2, 6] : vector<4xi64>
    %u31 = llvm.shufflevector %q30, %q32 [1, 5, 3, 7] : vector<4xi64>
    %u32 = llvm.shufflevector %q31, %q33 [0, 4, 2, 6] : vector<4xi64>
    %u33 = llvm.shufflevector %q31, %q33 [1, 5, 3, 7] : vector<4xi64>
    %v30 = llvm.bitcast %u30 : vector<4xi64> to vector<8xi32>
    %lo30 = llvm.shufflevector %v30, %v30 [0, 1, 2, 3] : vector<8xi32>
    %hi30 = llvm.shufflevector %v30, %v30 [4, 5, 6, 7] : vector<8xi32>
    %ip3_0 = llvm.getelementptr %in[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_0 = llvm.getelementptr %out[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_0 = llvm.load %ip3_0 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_0 = arith.xori %iv3_0, %lo30 : vector<4xi32>
    llvm.store %ov3_0, %op3_0 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip3_4 = llvm.getelementptr %in[304] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_4 = llvm.getelementptr %out[304] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_4 = llvm.load %ip3_4 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_4 = arith.xori %iv3_4, %hi30 : vector<4xi32>
    llvm.store %ov3_4, %op3_4 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v31 = llvm.bitcast %u31 : vector<4xi64> to vector<8xi32>
    %lo31 = llvm.shufflevector %v31, %v31 [0, 1, 2, 3] : vector<8xi32>
    %hi31 = llvm.shufflevector %v31, %v31 [4, 5, 6, 7] : vector<8xi32>
    %ip3_1 = llvm.getelementptr %in[112] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_1 = llvm.getelementptr %out[112] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_1 = llvm.load %ip3_1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_1 = arith.xori %iv3_1, %lo31 : vector<4xi32>
    llvm.store %ov3_1, %op3_1 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip3_5 = llvm.getelementptr %in[368] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_5 = llvm.getelementptr %out[368] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_5 = llvm.load %ip3_5 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_5 = arith.xori %iv3_5, %hi31 : vector<4xi32>
    llvm.store %ov3_5, %op3_5 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v32 = llvm.bitcast %u32 : vector<4xi64> to vector<8xi32>
    %lo32 = llvm.shufflevector %v32, %v32 [0, 1, 2, 3] : vector<8xi32>
    %hi32 = llvm.shufflevector %v32, %v32 [4, 5, 6, 7] : vector<8xi32>
    %ip3_2 = llvm.getelementptr %in[176] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_2 = llvm.getelementptr %out[176] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_2 = llvm.load %ip3_2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_2 = arith.xori %iv3_2, %lo32 : vector<4xi32>
    llvm.store %ov3_2, %op3_2 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip3_6 = llvm.getelementptr %in[432] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_6 = llvm.getelementptr %out[432] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_6 = llvm.load %ip3_6 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_6 = arith.xori %iv3_6, %hi32 : vector<4xi32>
    llvm.store %ov3_6, %op3_6 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %v33 = llvm.bitcast %u33 : vector<4xi64> to vector<8xi32>
    %lo33 = llvm.shufflevector %v33, %v33 [0, 1, 2, 3] : vector<8xi32>
    %hi33 = llvm.shufflevector %v33, %v33 [4, 5, 6, 7] : vector<8xi32>
    %ip3_3 = llvm.getelementptr %in[240] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_3 = llvm.getelementptr %out[240] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_3 = llvm.load %ip3_3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_3 = arith.xori %iv3_3, %lo33 : vector<4xi32>
    llvm.store %ov3_3, %op3_3 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    %ip3_7 = llvm.getelementptr %in[496] : (!llvm.ptr) -> !llvm.ptr, i8
    %op3_7 = llvm.getelementptr %out[496] : (!llvm.ptr) -> !llvm.ptr, i8
    %iv3_7 = llvm.load %ip3_7 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi32>
    %ov3_7 = arith.xori %iv3_7, %hi33 : vector<4xi32>
    llvm.store %ov3_7, %op3_7 {alignment = 1 : i64} : vector<4xi32>, !llvm.ptr
    return
  }

  func.func @chacha20_xor(%out: !llvm.ptr, %in: !llvm.ptr, %len: i64, %key: !llvm.ptr, %counter: i32, %nonce: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %c512 = arith.constant 512 : i64
    %four = arith.constant 4 : i32
    %eight = arith.constant 8 : i32
    %avx2b = layout.constant @CPUF_AVX2
    %f = func.call @cpu_features() : () -> i64
    %fa = arith.andi %f, %avx2b : i64
    %avx2 = arith.cmpi ne, %fa, %c0 : i64
    // Eight-block steps while 512 bytes remain (AVX2).
    %m512 = arith.constant -512 : i64
    %n8 = arith.andi %len, %m512 : i64
    %end8 = arith.select %avx2, %n8, %c0 : i64
    %ctr8 = scf.for %off = %c0 to %end8 step %c512 iter_args(%ctr = %counter) -> (i32) : i64 {
      %ip = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @blocks8(%key, %ctr, %nonce, %ip, %op) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %n = arith.addi %ctr, %eight : i32
      scf.yield %n : i32
    }
    // Four-block steps for the rest of the full 256-byte groups.
    %rest = arith.subi %len, %end8 : i64
    %m256 = arith.constant -256 : i64
    %n4 = arith.andi %rest, %m256 : i64
    %end4 = arith.addi %end8, %n4 : i64
    %ctr4 = scf.for %off = %end8 to %end4 step %c256 iter_args(%ctr = %ctr8) -> (i32) : i64 {
      %ip = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @blocks4(%key, %ctr, %nonce, %ip, %op) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %n = arith.addi %ctr, %four : i32
      scf.yield %n : i32
    }
    %tail = arith.subi %len, %end4 : i64
    %has = arith.cmpi ne, %tail, %c0 : i64
    scf.if %has {
      %one = arith.constant 1 : i32
      %buf = llvm.alloca %one x !llvm.array<256 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %ip = llvm.getelementptr %in[%end4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%end4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%buf, %ip, %tail) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @blocks4(%key, %ctr4, %nonce, %buf, %buf) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      "llvm.intr.memcpy"(%op, %buf, %tail) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%buf, %c256) : (!llvm.ptr, i64) -> ()
    }
    return
  }
}
