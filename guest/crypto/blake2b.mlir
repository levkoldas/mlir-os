// BLAKE2b (RFC 7693; Aumasson, Neves, Wilcox-O'Hearn, Winnerlein, "BLAKE2:
// simpler, smaller, fast as MD5", ACNS 2013): unkeyed, digests of 1..64
// bytes.  The hash inside Argon2 (crypto/argon2.mlir, RFC 9106 §3.2: H0
// and the variable-length H').
//
//   blake2b_init(ctx, outlen)      outlen in 1..64; parameter block of
//       RFC 7693 §2.5 with key length 0, fanout 1, depth 1
//   blake2b_update(ctx, p, n)
//   blake2b_final(ctx, out)        writes outlen bytes, wipes ctx
//   blake2b(out, outlen, p, n)     the three in one call (out may alias p)
//
// ctx is a @blake2b_ctx (guest/layout/blake2b.mlir).  The final block is
// compressed with the last-block flag (RFC 7693 §3.2), so update holds the
// newest block back in the buffer until it knows more input follows.  The
// byte counter is the low word of the RFC's 128-bit t (inputs stay below
// 2^64 bytes, so the high word is 0).  Time O(n): one compression (12
// rounds of 8 G mixings, RFC 7693 §3.1-3.2) per 128 bytes; O(1) space.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  // SIGMA (RFC 7693 §2.7), rows 0-9 then rows 0-1 again for rounds 10-11.
  llvm.mlir.global internal constant @b2_sigma(dense<[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3,11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4,7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8,9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13,2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9,12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11,13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10,6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5,10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3]> : tensor<192xi8>) : !llvm.array<192 x i8>
  // IV (RFC 7693 §2.6, the SHA-512 initial hash value).
  llvm.mlir.global internal constant @b2_iv(dense<[7640891576956012808, -4942790177534073029, 4354685564936845355, -6534734903238641935, 5840696475078001361, -7276294671716946913, 2270897969802886507, 6620516959819538809]> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>

  // Mixing function G (RFC 7693 §3.1).
  func.func private @b2_g(%a: i64, %b: i64, %c: i64, %d: i64, %x: i64, %y: i64) -> (i64, i64, i64, i64) {
    %r32 = arith.constant 32 : i64
    %r24 = arith.constant 24 : i64
    %r16 = arith.constant 16 : i64
    %r63 = arith.constant 63 : i64
    %a0 = arith.addi %a, %b : i64
    %a1 = arith.addi %a0, %x : i64
    %d0 = arith.xori %d, %a1 : i64
    %d1 = llvm.intr.fshr(%d0, %d0, %r32) : (i64, i64, i64) -> i64
    %c1 = arith.addi %c, %d1 : i64
    %b0 = arith.xori %b, %c1 : i64
    %b1 = llvm.intr.fshr(%b0, %b0, %r24) : (i64, i64, i64) -> i64
    %a2 = arith.addi %a1, %b1 : i64
    %a3 = arith.addi %a2, %y : i64
    %d2 = arith.xori %d1, %a3 : i64
    %d3 = llvm.intr.fshr(%d2, %d2, %r16) : (i64, i64, i64) -> i64
    %c2 = arith.addi %c1, %d3 : i64
    %b2 = arith.xori %b1, %c2 : i64
    %b3 = llvm.intr.fshr(%b2, %b2, %r63) : (i64, i64, i64) -> i64
    return %a3, %b3, %c2, %d3 : i64, i64, i64, i64
  }

  // Message word m[SIGMA[round][k]]; rb = 16 * round.
  func.func private @b2_m(%mw: !llvm.ptr, %sg: !llvm.ptr, %rb: i64, %k: i64) -> i64 {
    %i = arith.addi %rb, %k : i64
    %sp = llvm.getelementptr %sg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s8 = llvm.load %sp : !llvm.ptr -> i8
    %s = arith.extui %s8 : i8 to i64
    %wp = llvm.getelementptr %mw[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %w = llvm.load %wp : !llvm.ptr -> i64
    return %w : i64
  }

  // Compression F (RFC 7693 §3.2) of the 128-byte block blk into the
  // chaining value at h; t = bytes so far including this block, last =
  // all ones for the final block, else 0.
  func.func private @b2_compress(%h: !llvm.ptr, %blk: !llvm.ptr, %t: i64, %last: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %k0 = arith.constant 0 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %k10 = arith.constant 10 : i64
    %k11 = arith.constant 11 : i64
    %k12 = arith.constant 12 : i64
    %k13 = arith.constant 13 : i64
    %k14 = arith.constant 14 : i64
    %k15 = arith.constant 15 : i64
    %mw = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cp = llvm.call @memcpy(%mw, %blk, %c128) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %sg = llvm.mlir.addressof @b2_sigma : !llvm.ptr
    %hp0 = llvm.getelementptr %h[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %h0 = llvm.load %hp0 : !llvm.ptr -> i64
    %hp1 = llvm.getelementptr %h[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %h1 = llvm.load %hp1 : !llvm.ptr -> i64
    %hp2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %h2 = llvm.load %hp2 : !llvm.ptr -> i64
    %hp3 = llvm.getelementptr %h[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %h3 = llvm.load %hp3 : !llvm.ptr -> i64
    %hp4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %h4 = llvm.load %hp4 : !llvm.ptr -> i64
    %hp5 = llvm.getelementptr %h[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %h5 = llvm.load %hp5 : !llvm.ptr -> i64
    %hp6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %h6 = llvm.load %hp6 : !llvm.ptr -> i64
    %hp7 = llvm.getelementptr %h[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %h7 = llvm.load %hp7 : !llvm.ptr -> i64
    %iv0 = arith.constant 7640891576956012808 : i64
    %iv1 = arith.constant -4942790177534073029 : i64
    %iv2 = arith.constant 4354685564936845355 : i64
    %iv3 = arith.constant -6534734903238641935 : i64
    %iv4 = arith.constant 5840696475078001361 : i64
    %iv5 = arith.constant -7276294671716946913 : i64
    %iv6 = arith.constant 2270897969802886507 : i64
    %iv7 = arith.constant 6620516959819538809 : i64
    %i12 = arith.xori %iv4, %t : i64
    %i14 = arith.xori %iv6, %last : i64
    %v:16 = scf.for %r = %c0 to %c12 step %c1 iter_args(%v0 = %h0, %v1 = %h1, %v2 = %h2, %v3 = %h3, %v4 = %h4, %v5 = %h5, %v6 = %h6, %v7 = %h7, %v8 = %iv0, %v9 = %iv1, %v10 = %iv2, %v11 = %iv3, %v12 = %i12, %v13 = %iv5, %v14 = %i14, %v15 = %iv7) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
      %rb = arith.muli %r, %c16 : i64
      %x0 = func.call @b2_m(%mw, %sg, %rb, %k0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x1 = func.call @b2_m(%mw, %sg, %rb, %k1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x2 = func.call @b2_m(%mw, %sg, %rb, %k2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x3 = func.call @b2_m(%mw, %sg, %rb, %k3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x4 = func.call @b2_m(%mw, %sg, %rb, %k4) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x5 = func.call @b2_m(%mw, %sg, %rb, %k5) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x6 = func.call @b2_m(%mw, %sg, %rb, %k6) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x7 = func.call @b2_m(%mw, %sg, %rb, %k7) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x8 = func.call @b2_m(%mw, %sg, %rb, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x9 = func.call @b2_m(%mw, %sg, %rb, %k9) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x10 = func.call @b2_m(%mw, %sg, %rb, %k10) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x11 = func.call @b2_m(%mw, %sg, %rb, %k11) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x12 = func.call @b2_m(%mw, %sg, %rb, %k12) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x13 = func.call @b2_m(%mw, %sg, %rb, %k13) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x14 = func.call @b2_m(%mw, %sg, %rb, %k14) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x15 = func.call @b2_m(%mw, %sg, %rb, %k15) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %g1:4 = func.call @b2_g(%v0, %v4, %v8, %v12, %x0, %x1) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %g2:4 = func.call @b2_g(%v1, %v5, %v9, %v13, %x2, %x3) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %g3:4 = func.call @b2_g(%v2, %v6, %v10, %v14, %x4, %x5) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %g4:4 = func.call @b2_g(%v3, %v7, %v11, %v15, %x6, %x7) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %g5:4 = func.call @b2_g(%g1#0, %g2#1, %g3#2, %g4#3, %x8, %x9) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %g6:4 = func.call @b2_g(%g2#0, %g3#1, %g4#2, %g1#3, %x10, %x11) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %g7:4 = func.call @b2_g(%g3#0, %g4#1, %g1#2, %g2#3, %x12, %x13) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %g8:4 = func.call @b2_g(%g4#0, %g1#1, %g2#2, %g3#3, %x14, %x15) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      scf.yield %g5#0, %g6#0, %g7#0, %g8#0, %g8#1, %g5#1, %g6#1, %g7#1, %g7#2, %g8#2, %g5#2, %g6#2, %g6#3, %g7#3, %g8#3, %g5#3 : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
    }
    %o0a = arith.xori %h0, %v#0 : i64
    %o0 = arith.xori %o0a, %v#8 : i64
    llvm.store %o0, %hp0 : i64, !llvm.ptr
    %o1a = arith.xori %h1, %v#1 : i64
    %o1 = arith.xori %o1a, %v#9 : i64
    llvm.store %o1, %hp1 : i64, !llvm.ptr
    %o2a = arith.xori %h2, %v#2 : i64
    %o2 = arith.xori %o2a, %v#10 : i64
    llvm.store %o2, %hp2 : i64, !llvm.ptr
    %o3a = arith.xori %h3, %v#3 : i64
    %o3 = arith.xori %o3a, %v#11 : i64
    llvm.store %o3, %hp3 : i64, !llvm.ptr
    %o4a = arith.xori %h4, %v#4 : i64
    %o4 = arith.xori %o4a, %v#12 : i64
    llvm.store %o4, %hp4 : i64, !llvm.ptr
    %o5a = arith.xori %h5, %v#5 : i64
    %o5 = arith.xori %o5a, %v#13 : i64
    llvm.store %o5, %hp5 : i64, !llvm.ptr
    %o6a = arith.xori %h6, %v#6 : i64
    %o6 = arith.xori %o6a, %v#14 : i64
    llvm.store %o6, %hp6 : i64, !llvm.ptr
    %o7a = arith.xori %h7, %v#7 : i64
    %o7 = arith.xori %o7a, %v#15 : i64
    llvm.store %o7, %hp7 : i64, !llvm.ptr
    llvm.call @ct_wipe(%mw, %c128) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @blake2b_init(%ctx: !llvm.ptr, %outlen: i64) {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %pb = arith.constant 16842752 : i64
    %iv = llvm.mlir.addressof @b2_iv : !llvm.ptr
    %h = layout.addr %ctx, @blake2b_ctx::@h : !llvm.ptr
    %m = llvm.call @memcpy(%h, %iv, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // h[0] ^= 0x01010000 ^ (key length 0 << 8) ^ outlen.
    %h0 = llvm.load %h : !llvm.ptr -> i64
    %p = arith.xori %pb, %outlen : i64
    %h0x = arith.xori %h0, %p : i64
    llvm.store %h0x, %h : i64, !llvm.ptr
    layout.store %c0, %ctx, @blake2b_ctx::@t : i64, !llvm.ptr
    layout.store %c0, %ctx, @blake2b_ctx::@n : i64, !llvm.ptr
    layout.store %outlen, %ctx, @blake2b_ctx::@outlen : i64, !llvm.ptr
    return
  }

  func.func @blake2b_update(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c128 = arith.constant 128 : i64
    %h = layout.addr %ctx, @blake2b_ctx::@h : !llvm.ptr
    %buf = layout.addr %ctx, @blake2b_ctx::@buf : !llvm.ptr
    %have = layout.load %ctx, @blake2b_ctx::@n : !llvm.ptr -> i64
    %all = arith.addi %have, %n : i64
    %fits = arith.cmpi ule, %all, %c128 : i64
    scf.if %fits {
      %dst = llvm.getelementptr %buf[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%dst, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %all, %ctx, @blake2b_ctx::@n : i64, !llvm.ptr
    } else {
      // More than a block in total: complete and compress the buffer, then
      // every whole block but the newest straight from p; the 1..128 bytes
      // left stay buffered.
      %fill = arith.subi %c128, %have : i64
      %dst = llvm.getelementptr %buf[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%dst, %p, %fill) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t0 = layout.load %ctx, @blake2b_ctx::@t : !llvm.ptr -> i64
      %t1 = arith.addi %t0, %c128 : i64
      func.call @b2_compress(%h, %buf, %t1, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %rest = arith.subi %n, %fill : i64
      %src = llvm.getelementptr %p[%fill] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rm1 = arith.subi %rest, %c1 : i64
      %nb = arith.shrui %rm1, %c7 : i64
      %tn = scf.for %i = %c0 to %nb step %c1 iter_args(%t = %t1) -> (i64) : i64 {
        %o = arith.shli %i, %c7 : i64
        %b = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %t2 = arith.addi %t, %c128 : i64
        func.call @b2_compress(%h, %b, %t2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        scf.yield %t2 : i64
      }
      layout.store %tn, %ctx, @blake2b_ctx::@t : i64, !llvm.ptr
      %done = arith.shli %nb, %c7 : i64
      %tail = arith.subi %rest, %done : i64
      %ts = llvm.getelementptr %src[%done] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m2 = llvm.call @memcpy(%buf, %ts, %tail) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %tail, %ctx, @blake2b_ctx::@n : i64, !llvm.ptr
    }
    return
  }

  func.func @blake2b_final(%ctx: !llvm.ptr, %out: !llvm.ptr) {
    %c128 = arith.constant 128 : i64
    %ones = arith.constant -1 : i64
    %z = arith.constant 0 : i8
    %h = layout.addr %ctx, @blake2b_ctx::@h : !llvm.ptr
    %buf = layout.addr %ctx, @blake2b_ctx::@buf : !llvm.ptr
    %have = layout.load %ctx, @blake2b_ctx::@n : !llvm.ptr -> i64
    %pad = llvm.getelementptr %buf[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %gap = arith.subi %c128, %have : i64
    %m = llvm.call @memset(%pad, %z, %gap) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t0 = layout.load %ctx, @blake2b_ctx::@t : !llvm.ptr -> i64
    %t1 = arith.addi %t0, %have : i64
    func.call @b2_compress(%h, %buf, %t1, %ones) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %ol = layout.load %ctx, @blake2b_ctx::@outlen : !llvm.ptr -> i64
    %m2 = llvm.call @memcpy(%out, %h, %ol) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %sz = layout.size @blake2b_ctx
    llvm.call @ct_wipe(%ctx, %sz) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @blake2b(%out: !llvm.ptr, %outlen: i64, %p: !llvm.ptr, %n: i64) {
    %sz = layout.size @blake2b_ctx
    %ctx = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @blake2b_init(%ctx, %outlen) : (!llvm.ptr, i64) -> ()
    func.call @blake2b_update(%ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake2b_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
}
