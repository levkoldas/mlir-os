// ML-DSA-65 (FIPS 204, August 2024): ML-DSA.KeyGen_internal (Algorithm
// 6), ML-DSA.Sign (Algorithm 2 over Sign_internal, Algorithm 7) and
// ML-DSA.Verify (Algorithm 3 over Verify_internal, Algorithm 8), the pure
// variants with a context string.  Parameters (Table 1): q = 8380417,
// d = 13, tau = 49, lambda = 192 (c~ of 48 bytes), gamma1 = 2^19,
// gamma2 = (q - 1) / 32, (k, l) = (6, 5), eta = 4, beta = 196, omega = 55.
//
//   mldsa65_keypair_derand(pk[1952], sk[4032], xi[32])
//   mldsa65_sign(sig[3309], sk[4032], msg, mlen, ctx, ctxlen, rnd[32])
//       -> 0 | -EINVAL (ctxlen > 255); rnd = 32 fresh random bytes for the
//       hedged variant or 32 zero bytes for the deterministic one
//   mldsa65_sign_ways(sig, sk, msg, mlen, ctx, ctxlen, rnd, ways) -> the
//       same with `ways` >= 1 speculative attempts per round (below)
//   mldsa65_verify(pk[1952], msg, mlen, ctx, ctxlen, sig, siglen) -> 1 | 0
//       1 only for a well-formed 3309-byte signature that verifies
//
// The caller supplies xi and rnd (system DRBG).  M' = 0 || |ctx| || ctx ||
// M (Algorithms 2-3) is never built: mu = H(tr || M', 64) absorbs its parts
// in turn.
//
// Structure follows the pq-crystals Dilithium reference (sign.c): Decompose
// and the hint use its closed forms for gamma2 = (q - 1) / 32
// (a1 = ((ceil(a / 128) 1025 + 2^21) >> 22) mod 16; MakeHint from the low
// part of w - cs2 + ct0 and w1, equivalent to FIPS 204 Algorithm 39 as
// shown in §6.2), the rejection checks run on reduce32 representatives
// (exact for |x| < q / 8), and ||.||_inf is computed branch-free (only
// which check rejected an attempt is revealed, as FIPS 204 §3.4 allows).
// Polynomial arithmetic is crypto/mldsa_poly.mlir (vector NTT, fused
// pointwise accumulation); SHAKE128/256 streams of ExpandA, ExpandS and
// ExpandMask run four at a time on the 4-way Keccak (keccak_x4_*), with
// a spare polynomial absorbing the unused lanes.
//
// Working memory: one heap block per call: keygen 59 polynomials,
// signing 80 shared (A, the NTT forms of s1, s2, t0, mu, rho'') plus 36
// KiB per speculative attempt (32 private polynomials and a signature),
// verification 61 (1 KiB each), plus 1-2 KiB of byte scratch; keygen and
// signing wipe theirs (ct_wipe, every attempt's private part included)
// before freeing it, verification only holds public data.
// Cost: ExpandA is k l = 30 rejection-sampled polynomials; signing runs
// O(k l n log n) per attempt with 5.1 expected attempts for ML-DSA-65
// (FIPS 204 Table 1); verification one attempt's worth without rejection.
//
// Speculative parallel signing (parallel audit A5; the shared fork rule of
// docs/SPEC.md §19.6): attempt i depends only on kappa = l i, mu, rho''
// and the precomputed NTT forms, so mldsa65_sign runs rounds of
// P = min(online CPUs, 4) attempts i = rP .. rP + P - 1 as one
// work.parallel_for with grain 1, each in its own private polynomials,
// and keeps the smallest successful i of the first round that has one:
// the serial loop's first success, so the signature (deterministic or
// hedged) is the serial one byte for byte.  An attempt above an index that
// already succeeded is skipped, so lazy splitting on a crowded deque or
// one CPU (the attempts then run in index order) does no extra work
// beyond the serial loop's.  mldsa65_sign_ways(..., ways) is the same with
// an explicit P; ways = 1 is the serial rejection loop, which
// test_mldsa_sign_ways compares byte for byte with the default for 24
// messages and times: on a host loaded to a load average of 84-130,
// 24 signatures 107.8 / 33.5 / 270.9 ms serial against 66.5 / 56.8 /
// 224.7 ms speculative (docs/SPEC.md §19.6).  Expected rounds: 5.1 / P
// rounded up per signature (two rounds at P = 4 instead of 5.1 attempts),
// at the cost of up to P - 1 discarded attempts per round.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @shake256(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @shake256_init(!llvm.ptr)
  llvm.func @keccak_absorb(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @keccak_squeeze(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @keccak_x4_absorb_once(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @keccak_x4_squeezeblocks(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @mldsa_ntt(!llvm.ptr)
  llvm.func @mldsa_invntt(!llvm.ptr)
  llvm.func @mldsa_pointwise_acc(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @mldsa_poly_mulsub(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @sched_online_count() -> i64

  //===-- workspace -------------------------------------------------------===//

  func.func private @poly(%ws: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c1024 = arith.constant 1024 : i64
    %o = arith.muli %k, %c1024 : i64
    %p = llvm.getelementptr %ws[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @bytes(%p: !llvm.ptr, %off: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %q : !llvm.ptr
  }

  func.func private @copy(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    "llvm.intr.memcpy"(%d, %s, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func private @ws_free(%ws: !llvm.ptr, %n: i64) {
    llvm.call @ct_wipe(%ws, %n) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%ws) : (!llvm.ptr) -> ()
    return
  }

  //===-- coefficient-wise helpers (256 x i32) ----------------------------===//

  func.func private @co(%f: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %f[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    return %p : !llvm.ptr
  }

  // r = a + b, r = a - b (no reduction).
  func.func private @add(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    scf.for %i = %c0 to %c256 step %c1 : i64 {
      %pa = func.call @co(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %pb = func.call @co(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.load %pa : !llvm.ptr -> i32
      %y = llvm.load %pb : !llvm.ptr -> i32
      %s = arith.addi %x, %y : i32
      %pr = func.call @co(%r, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %s, %pr : i32, !llvm.ptr
    }
    return
  }

  func.func private @sub(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    scf.for %i = %c0 to %c256 step %c1 : i64 {
      %pa = func.call @co(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %pb = func.call @co(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.load %pa : !llvm.ptr -> i32
      %y = llvm.load %pb : !llvm.ptr -> i32
      %s = arith.subi %x, %y : i32
      %pr = func.call @co(%r, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %s, %pr : i32, !llvm.ptr
    }
    return
  }

  // reduce32: a - q round(a / 2^23), |result| <= 6283009; equal to the
  // centred representative whenever that is below q / 8 in magnitude.
  func.func private @reduce(%f: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %h = arith.constant 4194304 : i32
    %s23 = arith.constant 23 : i32
    %q = arith.constant 8380417 : i32
    scf.for %i = %c0 to %c256 step %c1 : i64 {
      %p = func.call @co(%f, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = llvm.load %p : !llvm.ptr -> i32
      %t0 = arith.addi %a, %h : i32
      %t = arith.shrsi %t0, %s23 : i32
      %tq = arith.muli %t, %q : i32
      %r = arith.subi %a, %tq : i32
      llvm.store %r, %p : i32, !llvm.ptr
    }
    return
  }

  // + q to negative coefficients: (-q, q) -> [0, q).
  func.func private @caddq(%f: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %s31 = arith.constant 31 : i32
    %q = arith.constant 8380417 : i32
    scf.for %i = %c0 to %c256 step %c1 : i64 {
      %p = func.call @co(%f, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = llvm.load %p : !llvm.ptr -> i32
      %m = arith.shrsi %a, %s31 : i32
      %add = arith.andi %m, %q : i32
      %r = arith.addi %a, %add : i32
      llvm.store %r, %p : i32, !llvm.ptr
    }
    return
  }

  // 1 when some |f_i| >= bound (bound <= (q - 1) / 8, inputs reduce32
  // representatives), branch-free over the coefficients.
  func.func private @chknorm(%f: !llvm.ptr, %bound: i32) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %s31 = arith.constant 31 : i32
    %acc = scf.for %i = %c0 to %c256 step %c1 iter_args(%o = %z) -> (i32) : i64 {
      %p = func.call @co(%f, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = llvm.load %p : !llvm.ptr -> i32
      %m = arith.shrsi %a, %s31 : i32
      %x = arith.xori %a, %m : i32
      %abs = arith.subi %x, %m : i32
      %d = arith.subi %bound, %abs : i32
      %d1 = arith.subi %d, %one : i32
      %bit = arith.shrui %d1, %s31 : i32
      %o2 = arith.ori %o, %bit : i32
      scf.yield %o2 : i32
    }
    %r = arith.cmpi ne, %acc, %z : i32
    return %r : i1
  }

  // t (in t0, [0, q)) -> (t1, t0) = Power2Round(t) (Algorithm 35):
  // t1 = (t + 2^12 - 1) >> 13, t0 = t - t1 2^13.
  func.func private @power2round(%t1: !llvm.ptr, %t0: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %h = arith.constant 4095 : i32
    %s13 = arith.constant 13 : i32
    scf.for %i = %c0 to %c256 step %c1 : i64 {
      %p = func.call @co(%t0, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = llvm.load %p : !llvm.ptr -> i32
      %b = arith.addi %a, %h : i32
      %a1 = arith.shrsi %b, %s13 : i32
      %a1s = arith.shli %a1, %s13 : i32
      %a0 = arith.subi %a, %a1s : i32
      llvm.store %a0, %p : i32, !llvm.ptr
      %p1 = func.call @co(%t1, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %a1, %p1 : i32, !llvm.ptr
    }
    return
  }

  // Decompose (Algorithm 36) of a in [0, q) for gamma2 = (q - 1) / 32:
  // (a1 in [0, 15], a0 centred mod 2 gamma2, a0 -= q for the wrap at
  // a1 = 16).
  func.func private @decomp(%a: i32) -> (i32, i32) {
    %c127 = arith.constant 127 : i32
    %c7 = arith.constant 7 : i32
    %c1025 = arith.constant 1025 : i32
    %r21 = arith.constant 2097152 : i32
    %c22 = arith.constant 22 : i32
    %c15 = arith.constant 15 : i32
    %g2x2 = arith.constant 523776 : i32
    %hq = arith.constant 4190208 : i32
    %s31 = arith.constant 31 : i32
    %q = arith.constant 8380417 : i32
    %t0 = arith.addi %a, %c127 : i32
    %t1 = arith.shrsi %t0, %c7 : i32
    %t2 = arith.muli %t1, %c1025 : i32
    %t3 = arith.addi %t2, %r21 : i32
    %t4 = arith.shrsi %t3, %c22 : i32
    %a1 = arith.andi %t4, %c15 : i32
    %m = arith.muli %a1, %g2x2 : i32
    %b0 = arith.subi %a, %m : i32
    %d = arith.subi %hq, %b0 : i32
    %sg = arith.shrsi %d, %s31 : i32
    %fix = arith.andi %sg, %q : i32
    %a0 = arith.subi %b0, %fix : i32
    return %a1, %a0 : i32, i32
  }

  // w0 (in place, from [0, q)) and w1 = Decompose(w).
  func.func private @decompose(%w1: !llvm.ptr, %w0: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    scf.for %i = %c0 to %c256 step %c1 : i64 {
      %p = func.call @co(%w0, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = llvm.load %p : !llvm.ptr -> i32
      %r:2 = func.call @decomp(%a) : (i32) -> (i32, i32)
      llvm.store %r#1, %p : i32, !llvm.ptr
      %p1 = func.call @co(%w1, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %r#0, %p1 : i32, !llvm.ptr
    }
    return
  }

  // h_i = 1 iff a0_i > gamma2, a0_i < -gamma2, or a0_i = -gamma2 with
  // a1_i != 0 (MakeHint on the low part, Dilithium reference rounding.c);
  // returns the number of ones.
  func.func private @make_hint(%h: !llvm.ptr, %a0: !llvm.ptr, %a1: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %g2 = arith.constant 261888 : i32
    %ng2 = arith.constant -261888 : i32
    %z = arith.constant 0 : i32
    %n = scf.for %i = %c0 to %c256 step %c1 iter_args(%cnt = %c0) -> (i64) : i64 {
      %p0 = func.call @co(%a0, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %p1 = func.call @co(%a1, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.load %p0 : !llvm.ptr -> i32
      %y = llvm.load %p1 : !llvm.ptr -> i32
      %hi = arith.cmpi sgt, %x, %g2 : i32
      %lo = arith.cmpi slt, %x, %ng2 : i32
      %eq = arith.cmpi eq, %x, %ng2 : i32
      %nz = arith.cmpi ne, %y, %z : i32
      %e2 = arith.andi %eq, %nz : i1
      %o0 = arith.ori %hi, %lo : i1
      %v = arith.ori %o0, %e2 : i1
      %v32 = arith.extui %v : i1 to i32
      %ph = func.call @co(%h, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v32, %ph : i32, !llvm.ptr
      %v64 = arith.extui %v : i1 to i64
      %c = arith.addi %cnt, %v64 : i64
      scf.yield %c : i64
    }
    return %n : i64
  }

  // UseHint (Algorithm 40) of a in [0, q) with hint h into w1.
  func.func private @use_hint(%w1: !llvm.ptr, %a: !llvm.ptr, %h: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %c15 = arith.constant 15 : i32
    scf.for %i = %c0 to %c256 step %c1 : i64 {
      %pa = func.call @co(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ph = func.call @co(%h, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.load %pa : !llvm.ptr -> i32
      %hv = llvm.load %ph : !llvm.ptr -> i32
      %r:2 = func.call @decomp(%x) : (i32) -> (i32, i32)
      %up = arith.addi %r#0, %one : i32
      %dn = arith.subi %r#0, %one : i32
      %pos = arith.cmpi sgt, %r#1, %z : i32
      %m0 = arith.select %pos, %up, %dn : i32
      %m = arith.andi %m0, %c15 : i32
      %hz = arith.cmpi eq, %hv, %z : i32
      %v = arith.select %hz, %r#0, %m : i32
      %pw = func.call @co(%w1, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %v, %pw : i32, !llvm.ptr
    }
    return
  }

  //===-- bit packing (§7.1) ----------------------------------------------===//

  // Packs off + m f_i (m = 1: SimpleBitPack, m = -1: BitPack with b = off)
  // in `bits` bits each, little-endian, 32 bits bytes.
  func.func private @pack(%out: !llvm.ptr, %f: !llvm.ptr, %bits: i64, %off: i64, %m: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %one = arith.shli %c1, %bits : i64
    %mask = arith.subi %one, %c1 : i64
    %r:3 = scf.for %i = %c0 to %c256 step %c1 iter_args(%acc = %c0, %nb = %c0, %o = %c0) -> (i64, i64, i64) : i64 {
      %p = func.call @co(%f, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x32 = llvm.load %p : !llvm.ptr -> i32
      %x = arith.extsi %x32 : i32 to i64
      %mx = arith.muli %x, %m : i64
      %v0 = arith.addi %off, %mx : i64
      %v = arith.andi %v0, %mask : i64
      %vs = arith.shli %v, %nb : i64
      %acc1 = arith.ori %acc, %vs : i64
      %nb1 = arith.addi %nb, %bits : i64
      %w:3 = scf.while (%a = %acc1, %n = %nb1, %oo = %o) : (i64, i64, i64) -> (i64, i64, i64) {
        %full = arith.cmpi uge, %n, %c8 : i64
        scf.condition(%full) %a, %n, %oo : i64, i64, i64
      } do {
      ^bb0(%a: i64, %n: i64, %oo: i64):
        %byte = arith.trunci %a : i64 to i8
        %q = llvm.getelementptr %out[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %byte, %q : i8, !llvm.ptr
        %a2 = arith.shrui %a, %c8 : i64
        %n2 = arith.subi %n, %c8 : i64
        %o2 = arith.addi %oo, %c1 : i64
        scf.yield %a2, %n2, %o2 : i64, i64, i64
      }
      scf.yield %w#0, %w#1, %w#2 : i64, i64, i64
    }
    return
  }

  // Inverse of @pack: f_i = off + m v_i.
  func.func private @unpack(%f: !llvm.ptr, %in: !llvm.ptr, %bits: i64, %off: i64, %m: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %one = arith.shli %c1, %bits : i64
    %mask = arith.subi %one, %c1 : i64
    %r:3 = scf.for %i = %c0 to %c256 step %c1 iter_args(%acc = %c0, %nb = %c0, %o = %c0) -> (i64, i64, i64) : i64 {
      %w:3 = scf.while (%a = %acc, %n = %nb, %oo = %o) : (i64, i64, i64) -> (i64, i64, i64) {
        %short = arith.cmpi ult, %n, %bits : i64
        scf.condition(%short) %a, %n, %oo : i64, i64, i64
      } do {
      ^bb0(%a: i64, %n: i64, %oo: i64):
        %q = llvm.getelementptr %in[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %byte = llvm.load %q : !llvm.ptr -> i8
        %b64 = arith.extui %byte : i8 to i64
        %bs = arith.shli %b64, %n : i64
        %a2 = arith.ori %a, %bs : i64
        %n2 = arith.addi %n, %c8 : i64
        %o2 = arith.addi %oo, %c1 : i64
        scf.yield %a2, %n2, %o2 : i64, i64, i64
      }
      %v = arith.andi %w#0, %mask : i64
      %mv = arith.muli %v, %m : i64
      %x = arith.addi %off, %mv : i64
      %x32 = arith.trunci %x : i64 to i32
      %p = func.call @co(%f, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %x32, %p : i32, !llvm.ptr
      %a3 = arith.shrui %w#0, %bits : i64
      %n3 = arith.subi %w#1, %bits : i64
      scf.yield %a3, %n3, %w#2 : i64, i64, i64
    }
    return
  }

  // HintBitPack (Algorithm 20) of the six 0/1 polynomials from hp into
  // omega + k = 61 bytes; the caller has checked that at most omega are 1.
  func.func private @hint_pack(%out: !llvm.ptr, %ws: !llvm.ptr, %hp: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c55 = arith.constant 55 : i64
    %c61 = arith.constant 61 : i64
    %c256 = arith.constant 256 : i64
    %z8 = arith.constant 0 : i8
    %z = arith.constant 0 : i32
    "llvm.intr.memset"(%out, %z8, %c61) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %n = scf.for %i = %c0 to %c6 step %c1 iter_args(%idx = %c0) -> (i64) : i64 {
      %k = arith.addi %hp, %i : i64
      %h = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = scf.for %j = %c0 to %c256 step %c1 iter_args(%x = %idx) -> (i64) : i64 {
        %p = func.call @co(%h, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %p : !llvm.ptr -> i32
        %set = arith.cmpi ne, %v, %z : i32
        %x1 = scf.if %set -> (i64) {
          %q = llvm.getelementptr %out[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %jb = arith.trunci %j : i64 to i8
          llvm.store %jb, %q : i8, !llvm.ptr
          %xn = arith.addi %x, %c1 : i64
          scf.yield %xn : i64
        } else {
          scf.yield %x : i64
        }
        scf.yield %x1 : i64
      }
      %o = arith.addi %c55, %i : i64
      %q = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eb = arith.trunci %e : i64 to i8
      llvm.store %eb, %q : i8, !llvm.ptr
      scf.yield %e : i64
    }
    return
  }

  // HintBitUnpack (Algorithm 21) into six polynomials from hp; false for a
  // malformed encoding (counts decreasing or above omega, indices not
  // strictly increasing within a polynomial, nonzero padding).
  func.func private @hint_unpack(%ws: !llvm.ptr, %hp: i64, %in: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c55 = arith.constant 55 : i64
    %c1024 = arith.constant 1024 : i64
    %c6144 = arith.constant 6144 : i64
    %true = arith.constant true
    %false = arith.constant false
    %z8 = arith.constant 0 : i8
    %one = arith.constant 1 : i32
    %h0 = func.call @poly(%ws, %hp) : (!llvm.ptr, i64) -> !llvm.ptr
    "llvm.intr.memset"(%h0, %z8, %c6144) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %r:2 = scf.for %i = %c0 to %c6 step %c1 iter_args(%idx = %c0, %ok = %true) -> (i64, i1) : i64 {
      %o = arith.addi %c55, %i : i64
      %lp = llvm.getelementptr %in[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lb = llvm.load %lp : !llvm.ptr -> i8
      %lim = arith.extui %lb : i8 to i64
      %under = arith.cmpi ult, %lim, %idx : i64
      %over = arith.cmpi ugt, %lim, %c55 : i64
      %badl = arith.ori %under, %over : i1
      %okl = arith.xori %badl, %true : i1
      %ok1 = arith.andi %ok, %okl : i1
      %k = arith.addi %hp, %i : i64
      %h = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %first = arith.addi %idx, %c0 : i64
      %e:2 = scf.while (%x = %idx, %good = %ok1) : (i64, i1) -> (i64, i1) {
        %more = arith.cmpi ult, %x, %lim : i64
        %go = arith.andi %more, %good : i1
        scf.condition(%go) %x, %good : i64, i1
      } do {
      ^bb0(%x: i64, %good: i1):
        %q = llvm.getelementptr %in[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %vb = llvm.load %q : !llvm.ptr -> i8
        %v = arith.extui %vb : i8 to i64
        %later = arith.cmpi ugt, %x, %first : i64
        %ord = scf.if %later -> (i1) {
          %pq = llvm.getelementptr %q[-1] : (!llvm.ptr) -> !llvm.ptr, i8
          %pb = llvm.load %pq : !llvm.ptr -> i8
          %pv = arith.extui %pb : i8 to i64
          %inc = arith.cmpi ult, %pv, %v : i64
          scf.yield %inc : i1
        } else {
          scf.yield %true : i1
        }
        scf.if %ord {
          %hc = func.call @co(%h, %v) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %one, %hc : i32, !llvm.ptr
        }
        %xn = arith.addi %x, %c1 : i64
        scf.yield %xn, %ord : i64, i1
      }
      scf.yield %e#0, %e#1 : i64, i1
    }
    // Unused index bytes must be zero.
    %pad = scf.for %t = %r#0 to %c55 step %c1 iter_args(%ok = %r#1) -> (i1) : i64 {
      %q = llvm.getelementptr %in[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %vb = llvm.load %q : !llvm.ptr -> i8
      %zero = arith.cmpi eq, %vb, %z8 : i8
      %ok2 = arith.andi %ok, %zero : i1
      scf.yield %ok2 : i1
    }
    return %pad : i1
  }

  //===-- sampling (§7.3) -------------------------------------------------===//

  // RejNTTPoly inner loop (Algorithm 14 with CoeffFromThreeBytes,
  // Algorithm 30): 23-bit candidates below q from buf[0..len).
  func.func private @rej_uniform(%f: !llvm.ptr, %ctr0: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c256 = arith.constant 256 : i64
    %q = arith.constant 8380417 : i32
    %s8 = arith.constant 8 : i32
    %s16 = arith.constant 16 : i32
    %m7f = arith.constant 127 : i32
    %r:2 = scf.while (%pos = %c0, %ctr = %ctr0) : (i64, i64) -> (i64, i64) {
      %p3 = arith.addi %pos, %c3 : i64
      %fits = arith.cmpi ule, %p3, %len : i64
      %room = arith.cmpi ult, %ctr, %c256 : i64
      %go = arith.andi %fits, %room : i1
      scf.condition(%go) %pos, %ctr : i64, i64
    } do {
    ^bb0(%pos: i64, %ctr: i64):
      %q0 = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x0 = llvm.load %q0 : !llvm.ptr -> i8
      %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %x1 = llvm.load %q1 : !llvm.ptr -> i8
      %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %x2 = llvm.load %q2 : !llvm.ptr -> i8
      %y0 = arith.extui %x0 : i8 to i32
      %y1 = arith.extui %x1 : i8 to i32
      %y2 = arith.extui %x2 : i8 to i32
      %y2m = arith.andi %y2, %m7f : i32
      %y1s = arith.shli %y1, %s8 : i32
      %y2s = arith.shli %y2m, %s16 : i32
      %z0 = arith.ori %y0, %y1s : i32
      %z = arith.ori %z0, %y2s : i32
      %ok = arith.cmpi ult, %z, %q : i32
      scf.if %ok {
        %sp = func.call @co(%f, %ctr) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %z, %sp : i32, !llvm.ptr
      }
      %inc = arith.extui %ok : i1 to i64
      %ctr1 = arith.addi %ctr, %inc : i64
      %pn = arith.addi %pos, %c3 : i64
      scf.yield %pn, %ctr1 : i64, i64
    }
    return %r#1 : i64
  }

  // RejBoundedPoly inner loop (Algorithm 15 with CoeffFromHalfByte,
  // Algorithm 31, eta = 4): half-bytes below 9 give 4 - b.
  func.func private @rej_eta(%f: !llvm.ptr, %ctr0: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %c4 = arith.constant 4 : i32
    %c9 = arith.constant 9 : i32
    %c15 = arith.constant 15 : i32
    %r:2 = scf.while (%pos = %c0, %ctr = %ctr0) : (i64, i64) -> (i64, i64) {
      %fits = arith.cmpi ult, %pos, %len : i64
      %room = arith.cmpi ult, %ctr, %c256 : i64
      %go = arith.andi %fits, %room : i1
      scf.condition(%go) %pos, %ctr : i64, i64
    } do {
    ^bb0(%pos: i64, %ctr: i64):
      %q0 = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.load %q0 : !llvm.ptr -> i8
      %y = arith.extui %x : i8 to i32
      %t0 = arith.andi %y, %c15 : i32
      %t1 = arith.shrui %y, %c4 : i32
      %ok0 = arith.cmpi ult, %t0, %c9 : i32
      scf.if %ok0 {
        %v = arith.subi %c4, %t0 : i32
        %sp = func.call @co(%f, %ctr) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %v, %sp : i32, !llvm.ptr
      }
      %i0 = arith.extui %ok0 : i1 to i64
      %ctr1 = arith.addi %ctr, %i0 : i64
      %ok1a = arith.cmpi ult, %t1, %c9 : i32
      %room = arith.cmpi ult, %ctr1, %c256 : i64
      %ok1 = arith.andi %ok1a, %room : i1
      scf.if %ok1 {
        %v = arith.subi %c4, %t1 : i32
        %sp = func.call @co(%f, %ctr1) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %v, %sp : i32, !llvm.ptr
      }
      %i1 = arith.extui %ok1 : i1 to i64
      %ctr2 = arith.addi %ctr1, %i1 : i64
      %pn = arith.addi %pos, %c1 : i64
      scf.yield %pn, %ctr2 : i64, i64
    }
    return %r#1 : i64
  }

  // Four inputs seed[slen] || n_j (2 bytes, little-endian) at in + j (slen + 2).
  func.func private @x4_in(%in: !llvm.ptr, %seed: !llvm.ptr, %slen: i64, %n0: i64, %n1: i64, %n2: i64, %n3: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %len = arith.addi %slen, %c2 : i64
    %ns = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %n0, %ns : i64, !llvm.ptr
    %p1 = llvm.getelementptr %ns[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n1, %p1 : i64, !llvm.ptr
    %p2 = llvm.getelementptr %ns[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n2, %p2 : i64, !llvm.ptr
    %p3 = llvm.getelementptr %ns[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n3, %p3 : i64, !llvm.ptr
    scf.for %k = %c0 to %c4 step %c1 : i64 {
      %o = arith.muli %k, %len : i64
      %d = llvm.getelementptr %in[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @copy(%d, %seed, %slen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %np = llvm.getelementptr %ns[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %np : !llvm.ptr -> i64
      %e = llvm.getelementptr %d[%slen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lo = arith.trunci %n : i64 to i8
      llvm.store %lo, %e : i8, !llvm.ptr
      %h = arith.shrui %n, %c8 : i64
      %hi = arith.trunci %h : i64 to i8
      %e1 = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %hi, %e1 : i8, !llvm.ptr
    }
    return
  }

  // RejNTTPoly(rho || n_j) for four polynomials (SHAKE128, 5 blocks first,
  // then one at a time).
  func.func private @uniform_x4(%f0: !llvm.ptr, %f1: !llvm.ptr, %f2: !llvm.ptr, %f3: !llvm.ptr, %rho: !llvm.ptr, %n0: i64, %n1: i64, %n2: i64, %n3: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c68 = arith.constant 68 : i64
    %c102 = arith.constant 102 : i64
    %c168 = arith.constant 168 : i64
    %c256 = arith.constant 256 : i64
    %c840 = arith.constant 840 : i64
    %ds = arith.constant 31 : i64
    %in = llvm.alloca %c1 x !llvm.array<136 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x !llvm.array<100 x i64> {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<3360 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @x4_in(%in, %rho, %c32, %n0, %n1, %n2, %n3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %in1 = llvm.getelementptr %in[%c34] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in2 = llvm.getelementptr %in[%c68] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in3 = llvm.getelementptr %in[%c102] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b1 = llvm.getelementptr %buf[840] : (!llvm.ptr) -> !llvm.ptr, i8
    %b2 = llvm.getelementptr %buf[1680] : (!llvm.ptr) -> !llvm.ptr, i8
    %b3 = llvm.getelementptr %buf[2520] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @keccak_x4_absorb_once(%st, %in, %in1, %in2, %in3, %c34, %c168, %ds) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @keccak_x4_squeezeblocks(%st, %buf, %b1, %b2, %b3, %c5, %c168) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %k0 = func.call @rej_uniform(%f0, %c0, %buf, %c840) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k1 = func.call @rej_uniform(%f1, %c0, %b1, %c840) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k2 = func.call @rej_uniform(%f2, %c0, %b2, %c840) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k3 = func.call @rej_uniform(%f3, %c0, %b3, %c840) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r:4 = scf.while (%a0 = %k0, %a1 = %k1, %a2 = %k2, %a3 = %k3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %m01 = arith.minui %a0, %a1 : i64
      %m23 = arith.minui %a2, %a3 : i64
      %m = arith.minui %m01, %m23 : i64
      %more = arith.cmpi ult, %m, %c256 : i64
      scf.condition(%more) %a0, %a1, %a2, %a3 : i64, i64, i64, i64
    } do {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64):
      llvm.call @keccak_x4_squeezeblocks(%st, %buf, %b1, %b2, %b3, %c1, %c168) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %e0 = func.call @rej_uniform(%f0, %a0, %buf, %c168) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e1 = func.call @rej_uniform(%f1, %a1, %b1, %c168) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e2 = func.call @rej_uniform(%f2, %a2, %b2, %c168) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e3 = func.call @rej_uniform(%f3, %a3, %b3, %c168) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %e0, %e1, %e2, %e3 : i64, i64, i64, i64
    }
    return
  }

  // RejBoundedPoly(rho' || n_j) for four polynomials (SHAKE256, 2 blocks
  // first, then one at a time); the secret buffers are wiped.
  func.func private @eta_x4(%f0: !llvm.ptr, %f1: !llvm.ptr, %f2: !llvm.ptr, %f3: !llvm.ptr, %rho: !llvm.ptr, %n0: i64, %n1: i64, %n2: i64, %n3: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %c66 = arith.constant 66 : i64
    %c132 = arith.constant 132 : i64
    %c198 = arith.constant 198 : i64
    %c136 = arith.constant 136 : i64
    %c256 = arith.constant 256 : i64
    %c264 = arith.constant 264 : i64
    %c272 = arith.constant 272 : i64
    %c800 = arith.constant 800 : i64
    %c1088 = arith.constant 1088 : i64
    %ds = arith.constant 31 : i64
    %in = llvm.alloca %c1 x !llvm.array<264 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x !llvm.array<100 x i64> {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<1088 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @x4_in(%in, %rho, %c64, %n0, %n1, %n2, %n3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %in1 = llvm.getelementptr %in[%c66] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in2 = llvm.getelementptr %in[%c132] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in3 = llvm.getelementptr %in[%c198] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b1 = llvm.getelementptr %buf[272] : (!llvm.ptr) -> !llvm.ptr, i8
    %b2 = llvm.getelementptr %buf[544] : (!llvm.ptr) -> !llvm.ptr, i8
    %b3 = llvm.getelementptr %buf[816] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @keccak_x4_absorb_once(%st, %in, %in1, %in2, %in3, %c66, %c136, %ds) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @keccak_x4_squeezeblocks(%st, %buf, %b1, %b2, %b3, %c2, %c136) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %k0 = func.call @rej_eta(%f0, %c0, %buf, %c272) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k1 = func.call @rej_eta(%f1, %c0, %b1, %c272) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k2 = func.call @rej_eta(%f2, %c0, %b2, %c272) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k3 = func.call @rej_eta(%f3, %c0, %b3, %c272) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r:4 = scf.while (%a0 = %k0, %a1 = %k1, %a2 = %k2, %a3 = %k3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %m01 = arith.minui %a0, %a1 : i64
      %m23 = arith.minui %a2, %a3 : i64
      %m = arith.minui %m01, %m23 : i64
      %more = arith.cmpi ult, %m, %c256 : i64
      scf.condition(%more) %a0, %a1, %a2, %a3 : i64, i64, i64, i64
    } do {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64):
      llvm.call @keccak_x4_squeezeblocks(%st, %buf, %b1, %b2, %b3, %c1, %c136) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %e0 = func.call @rej_eta(%f0, %a0, %buf, %c136) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e1 = func.call @rej_eta(%f1, %a1, %b1, %c136) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e2 = func.call @rej_eta(%f2, %a2, %b2, %c136) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e3 = func.call @rej_eta(%f3, %a3, %b3, %c136) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %e0, %e1, %e2, %e3 : i64, i64, i64, i64
    }
    llvm.call @ct_wipe(%in, %c264) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%st, %c800) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%buf, %c1088) : (!llvm.ptr, i64) -> ()
    return
  }

  // ExpandMask rows (Algorithm 34): y_j = BitUnpack(H(rho'' || n_j, 640),
  // gamma1 - 1, gamma1) for four polynomials (SHAKE256, 5 blocks each).
  func.func private @mask_x4(%f0: !llvm.ptr, %f1: !llvm.ptr, %f2: !llvm.ptr, %f3: !llvm.ptr, %rho: !llvm.ptr, %n0: i64, %n1: i64, %n2: i64, %n3: i64) {
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %c66 = arith.constant 66 : i64
    %c132 = arith.constant 132 : i64
    %c198 = arith.constant 198 : i64
    %c136 = arith.constant 136 : i64
    %c264 = arith.constant 264 : i64
    %c800 = arith.constant 800 : i64
    %c2720 = arith.constant 2720 : i64
    %g1 = arith.constant 524288 : i64
    %m1 = arith.constant -1 : i64
    %ds = arith.constant 31 : i64
    %in = llvm.alloca %c1 x !llvm.array<264 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x !llvm.array<100 x i64> {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<2720 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @x4_in(%in, %rho, %c64, %n0, %n1, %n2, %n3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %in1 = llvm.getelementptr %in[%c66] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in2 = llvm.getelementptr %in[%c132] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in3 = llvm.getelementptr %in[%c198] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b1 = llvm.getelementptr %buf[680] : (!llvm.ptr) -> !llvm.ptr, i8
    %b2 = llvm.getelementptr %buf[1360] : (!llvm.ptr) -> !llvm.ptr, i8
    %b3 = llvm.getelementptr %buf[2040] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @keccak_x4_absorb_once(%st, %in, %in1, %in2, %in3, %c66, %c136, %ds) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @keccak_x4_squeezeblocks(%st, %buf, %b1, %b2, %b3, %c5, %c136) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    func.call @unpack(%f0, %buf, %c20, %g1, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    func.call @unpack(%f1, %b1, %c20, %g1, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    func.call @unpack(%f2, %b2, %c20, %g1, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    func.call @unpack(%f3, %b3, %c20, %g1, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @ct_wipe(%in, %c264) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%st, %c800) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%buf, %c2720) : (!llvm.ptr, i64) -> ()
    return
  }

  // One ExpandMask row on the scalar sponge.
  func.func private @mask1(%f: !llvm.ptr, %rho: !llvm.ptr, %n: i64) {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %c66 = arith.constant 66 : i64
    %c640 = arith.constant 640 : i64
    %g1 = arith.constant 524288 : i64
    %m1 = arith.constant -1 : i64
    %in = llvm.alloca %c1 x !llvm.array<66 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<640 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @copy(%in, %rho, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %e = llvm.getelementptr %in[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %lo = arith.trunci %n : i64 to i8
    llvm.store %lo, %e : i8, !llvm.ptr
    %h = arith.shrui %n, %c8 : i64
    %hi = arith.trunci %h : i64 to i8
    %e1 = llvm.getelementptr %in[65] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %hi, %e1 : i8, !llvm.ptr
    llvm.call @shake256(%buf, %c640, %in, %c66) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @unpack(%f, %buf, %c20, %g1, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @ct_wipe(%in, %c66) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%buf, %c640) : (!llvm.ptr, i64) -> ()
    return
  }

  // ExpandA (Algorithm 32): A[r][s] = RejNTTPoly(rho || s || r) into
  // polynomials first + 5r + s, eight batches of four (the last two lanes
  // into `spare`).
  func.func private @expand_a(%ws: !llvm.ptr, %rho: !llvm.ptr, %first: i64, %spare: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c30 = arith.constant 30 : i64
    %c256 = arith.constant 256 : i64
    %ps = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    %ns = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    scf.for %b = %c0 to %c8 step %c1 : i64 {
      scf.for %t = %c0 to %c4 step %c1 : i64 {
        %b4 = arith.muli %b, %c4 : i64
        %e = arith.addi %b4, %t : i64
        %real = arith.cmpi ult, %e, %c30 : i64
        %pe = arith.addi %first, %e : i64
        %pk = arith.select %real, %pe, %spare : i64
        %p = func.call @poly(%ws, %pk) : (!llvm.ptr, i64) -> !llvm.ptr
        %r = arith.divui %e, %c5 : i64
        %s = arith.remui %e, %c5 : i64
        %r8 = arith.muli %r, %c256 : i64
        %n = arith.addi %s, %r8 : i64
        %pp = llvm.getelementptr %ps[%t] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %p, %pp : !llvm.ptr, !llvm.ptr
        %np = llvm.getelementptr %ns[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %n, %np : i64, !llvm.ptr
      }
      %f0 = llvm.load %ps : !llvm.ptr -> !llvm.ptr
      %q1 = llvm.getelementptr %ps[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      %f1 = llvm.load %q1 : !llvm.ptr -> !llvm.ptr
      %q2 = llvm.getelementptr %ps[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      %f2 = llvm.load %q2 : !llvm.ptr -> !llvm.ptr
      %q3 = llvm.getelementptr %ps[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      %f3 = llvm.load %q3 : !llvm.ptr -> !llvm.ptr
      %n0 = llvm.load %ns : !llvm.ptr -> i64
      %m1 = llvm.getelementptr %ns[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %n1 = llvm.load %m1 : !llvm.ptr -> i64
      %m2 = llvm.getelementptr %ns[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %n2 = llvm.load %m2 : !llvm.ptr -> i64
      %m3 = llvm.getelementptr %ns[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %n3 = llvm.load %m3 : !llvm.ptr -> i64
      func.call @uniform_x4(%f0, %f1, %f2, %f3, %rho, %n0, %n1, %n2, %n3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  }

  // SampleInBall (Algorithm 29) of c~[48]: tau = 49 coefficients +-1.
  func.func private @sample_in_ball(%c: !llvm.ptr, %ct: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c48 = arith.constant 48 : i64
    %c136 = arith.constant 136 : i64
    %c207 = arith.constant 207 : i64
    %c256 = arith.constant 256 : i64
    %c1024 = arith.constant 1024 : i64
    %z8 = arith.constant 0 : i8
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %st = llvm.alloca %c1 x !llvm.array<28 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<136 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @shake256_init(%st) : (!llvm.ptr) -> ()
    llvm.call @keccak_absorb(%st, %ct, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_squeeze(%st, %buf, %c136) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %signs0 = llvm.load %buf {alignment = 1 : i64} : !llvm.ptr -> i64
    "llvm.intr.memset"(%c, %z8, %c1024) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %r:2 = scf.for %i = %c207 to %c256 step %c1 iter_args(%pos = %c8, %signs = %signs0) -> (i64, i64) : i64 {
      %w:2 = scf.while (%p = %pos, %j = %c256) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ugt, %j, %i : i64
        scf.condition(%more) %p, %j : i64, i64
      } do {
      ^bb0(%p: i64, %j: i64):
        %empty = arith.cmpi eq, %p, %c136 : i64
        scf.if %empty {
          llvm.call @keccak_squeeze(%st, %buf, %c136) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        %p0 = arith.select %empty, %c0, %p : i64
        %q = llvm.getelementptr %buf[%p0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %jb = llvm.load %q : !llvm.ptr -> i8
        %jn = arith.extui %jb : i8 to i64
        %p1 = arith.addi %p0, %c1 : i64
        scf.yield %p1, %jn : i64, i64
      }
      %pj = func.call @co(%c, %w#1) : (!llvm.ptr, i64) -> !llvm.ptr
      %cj = llvm.load %pj : !llvm.ptr -> i32
      %pi = func.call @co(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %cj, %pi : i32, !llvm.ptr
      %bit = arith.andi %signs, %c1 : i64
      %b32 = arith.trunci %bit : i64 to i32
      %tb = arith.muli %b32, %two : i32
      %v = arith.subi %one, %tb : i32
      llvm.store %v, %pj : i32, !llvm.ptr
      %s1 = arith.shrui %signs, %c1 : i64
      scf.yield %w#0, %s1 : i64, i64
    }
    return
  }

  // mu = H(tr[64] || 0 || ctxlen || ctx || msg, 64) into out.
  func.func private @mu(%out: !llvm.ptr, %tr: !llvm.ptr, %msg: !llvm.ptr, %mlen: i64, %ctx: !llvm.ptr, %ctxlen: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %z8 = arith.constant 0 : i8
    %st = llvm.alloca %c1 x !llvm.array<28 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pre = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    llvm.store %z8, %pre : i8, !llvm.ptr
    %p1 = llvm.getelementptr %pre[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %cl = arith.trunci %ctxlen : i64 to i8
    llvm.store %cl, %p1 : i8, !llvm.ptr
    llvm.call @shake256_init(%st) : (!llvm.ptr) -> ()
    llvm.call @keccak_absorb(%st, %tr, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_absorb(%st, %pre, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_absorb(%st, %ctx, %ctxlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_absorb(%st, %msg, %mlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_squeeze(%st, %out, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // c~ = H(mu[64] || w1Encode(w1), 48) with w1 the six polynomials from
  // w1p, packed into pk[768] first.
  func.func private @challenge(%out: !llvm.ptr, %mu: !llvm.ptr, %ws: !llvm.ptr, %w1p: i64, %pk: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c768 = arith.constant 768 : i64
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %k = arith.addi %w1p, %i : i64
      %w = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = arith.muli %i, %c128 : i64
      %d = func.call @bytes(%pk, %o) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @pack(%d, %w, %c4, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    }
    %st = llvm.alloca %c1 x !llvm.array<28 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @shake256_init(%st) : (!llvm.ptr) -> ()
    llvm.call @keccak_absorb(%st, %mu, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_absorb(%st, %pk, %c768) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_squeeze(%st, %out, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  //===-- key generation ---------------------------------------------------===//

  // Workspace: A 0-29, s1 30-34, NTT(s1) 35-39, s2 40-45, t / t0 46-51,
  // t1 52-57, spare 58; scratch from 60416.
  func.func @mldsa65_keypair_derand(%pk: !llvm.ptr, %sk: !llvm.ptr, %xi: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %c34 = arith.constant 34 : i64
    %c35 = arith.constant 35 : i64
    %c40 = arith.constant 40 : i64
    %c41 = arith.constant 41 : i64
    %c42 = arith.constant 42 : i64
    %c43 = arith.constant 43 : i64
    %c44 = arith.constant 44 : i64
    %c45 = arith.constant 45 : i64
    %c46 = arith.constant 46 : i64
    %c52 = arith.constant 52 : i64
    %c58 = arith.constant 58 : i64
    %c64 = arith.constant 64 : i64
    %c96 = arith.constant 96 : i64
    %c128 = arith.constant 128 : i64
    %c320 = arith.constant 320 : i64
    %c416 = arith.constant 416 : i64
    %c768 = arith.constant 768 : i64
    %c1024 = arith.constant 1024 : i64
    %c1536 = arith.constant 1536 : i64
    %c1952 = arith.constant 1952 : i64
    %c4096 = arith.constant 4096 : i64
    %c5120 = arith.constant 5120 : i64
    %wsz = arith.constant 61440 : i64
    %m1 = arith.constant -1 : i64
    %k6 = arith.constant 6 : i8
    %l5 = arith.constant 5 : i8
    %ws = llvm.call @alloc(%wsz) : (i64) -> !llvm.ptr
    %scr = func.call @poly(%ws, %c58) : (!llvm.ptr, i64) -> !llvm.ptr
    %hb = func.call @bytes(%scr, %c1024) : (!llvm.ptr, i64) -> !llvm.ptr
    // (rho, rho', K) = H(xi || k || l, 128)
    %hin = func.call @bytes(%hb, %c128) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%hin, %xi, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %kp = func.call @bytes(%hin, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %k6, %kp : i8, !llvm.ptr
    %lp = func.call @bytes(%hin, %c33) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %l5, %lp : i8, !llvm.ptr
    llvm.call @shake256(%hb, %c128, %hin, %c34) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %rho2 = func.call @bytes(%hb, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    %key = func.call @bytes(%hb, %c96) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @expand_a(%ws, %hb, %c0, %c58) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    // ExpandS (Algorithm 33): s1 nonces 0-4 into 30-34, s2 nonces 5-10
    // into 40-45.
    %s10 = func.call @poly(%ws, %c30) : (!llvm.ptr, i64) -> !llvm.ptr
    %s11 = func.call @poly(%ws, %c31) : (!llvm.ptr, i64) -> !llvm.ptr
    %s12 = func.call @poly(%ws, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    %s13 = func.call @poly(%ws, %c33) : (!llvm.ptr, i64) -> !llvm.ptr
    %s14 = func.call @poly(%ws, %c34) : (!llvm.ptr, i64) -> !llvm.ptr
    %s20 = func.call @poly(%ws, %c40) : (!llvm.ptr, i64) -> !llvm.ptr
    %s21 = func.call @poly(%ws, %c41) : (!llvm.ptr, i64) -> !llvm.ptr
    %s22 = func.call @poly(%ws, %c42) : (!llvm.ptr, i64) -> !llvm.ptr
    %s23 = func.call @poly(%ws, %c43) : (!llvm.ptr, i64) -> !llvm.ptr
    %s24 = func.call @poly(%ws, %c44) : (!llvm.ptr, i64) -> !llvm.ptr
    %s25 = func.call @poly(%ws, %c45) : (!llvm.ptr, i64) -> !llvm.ptr
    %spare = func.call @poly(%ws, %c58) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @eta_x4(%s10, %s11, %s12, %s13, %rho2, %c0, %c1, %c2, %c3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @eta_x4(%s14, %s20, %s21, %s22, %rho2, %c4, %c5, %c6, %c7) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @eta_x4(%s23, %s24, %s25, %spare, %rho2, %c8, %c9, %c10, %c11) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    %s1h = func.call @poly(%ws, %c35) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%s1h, %s10, %c5120) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %j = %c0 to %c5 step %c1 : i64 {
      %k = arith.addi %c35, %j : i64
      %p = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_ntt(%p) : (!llvm.ptr) -> ()
    }
    // t = NTT^-1(A o NTT(s1)) + s2 in [0, q), then (t1, t0) = Power2Round(t).
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %ti = arith.addi %c46, %i : i64
      %t = func.call @poly(%ws, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
      %row = arith.muli %i, %c5 : i64
      %a = func.call @poly(%ws, %row) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_pointwise_acc(%t, %a, %c1024, %s1h, %c5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      llvm.call @mldsa_invntt(%t) : (!llvm.ptr) -> ()
      %si = arith.addi %c40, %i : i64
      %s2 = func.call @poly(%ws, %si) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @add(%t, %t, %s2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @reduce(%t) : (!llvm.ptr) -> ()
      func.call @caddq(%t) : (!llvm.ptr) -> ()
      %t1i = arith.addi %c52, %i : i64
      %t1 = func.call @poly(%ws, %t1i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @power2round(%t1, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      %po = arith.muli %i, %c320 : i64
      %po2 = arith.addi %po, %c32 : i64
      %pkp = func.call @bytes(%pk, %po2) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @pack(%pkp, %t1, %c10, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      %so = arith.muli %i, %c416 : i64
      %so2 = arith.addi %so, %c1536 : i64
      %skp = func.call @bytes(%sk, %so2) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @pack(%skp, %t, %c13, %c4096, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    }
    // pk = rho || t1; sk = rho || K || tr || s1 || s2 || t0, tr = H(pk, 64).
    func.call @copy(%pk, %hb, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @copy(%sk, %hb, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %skk = func.call @bytes(%sk, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%skk, %key, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tr = func.call @bytes(%sk, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @shake256(%tr, %c64, %pk, %c1952) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    scf.for %j = %c0 to %c5 step %c1 : i64 {
      %k = arith.addi %c30, %j : i64
      %s = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = arith.muli %j, %c128 : i64
      %o2 = arith.addi %o, %c128 : i64
      %d = func.call @bytes(%sk, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @pack(%d, %s, %c4, %c4, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    }
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %k = arith.addi %c40, %i : i64
      %s = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = arith.muli %i, %c128 : i64
      %o2 = arith.addi %o, %c768 : i64
      %d = func.call @bytes(%sk, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @pack(%d, %s, %c4, %c4, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    }
    func.call @ws_free(%ws, %wsz) : (!llvm.ptr, i64) -> ()
    return
  }

  //===-- signing ----------------------------------------------------------===//

  // Workspace: A 0-29, NTT(s1) 30-34, NTT(s2) 35-40, NTT(t0) 41-46, y
  // 47-51, NTT(y) then z 52-56, w then w0 57-62, w1 63-68, NTT(c) 69,
  // temporary 70, hints 71-76, spare 77; scratch (poly 78 on): mu [0, 64),
  // rho'' [64, 128), K || rnd || mu [128, 256), c~ [256, 304), w1Encode
  // [320, 1088).
  func.func private @attempt(%ws: !llvm.ptr, %pv: !llvm.ptr, %sig: !llvm.ptr, %kappa: i64) -> i1 {
    %py = arith.constant 0 : i64
    %pz = arith.constant 5 : i64
    %pw = arith.constant 10 : i64
    %pw1 = arith.constant 16 : i64
    %pc = arith.constant 22 : i64
    %pt = arith.constant 23 : i64
    %ph = arith.constant 24 : i64
    %psi = arith.constant 30 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c35 = arith.constant 35 : i64
    %c41 = arith.constant 41 : i64
    %c48 = arith.constant 48 : i64
    %c55 = arith.constant 55 : i64
    %c64 = arith.constant 64 : i64
    %c78 = arith.constant 78 : i64
    %c256 = arith.constant 256 : i64
    %c320 = arith.constant 320 : i64
    %c640 = arith.constant 640 : i64
    %c1024 = arith.constant 1024 : i64
    %c3248 = arith.constant 3248 : i64
    %g1 = arith.constant 524288 : i64
    %m1 = arith.constant -1 : i64
    %bz = arith.constant 524092 : i32
    %br = arith.constant 261692 : i32
    %bt = arith.constant 261888 : i32
    %false = arith.constant false
    %sc = func.call @poly(%ws, %c78) : (!llvm.ptr, i64) -> !llvm.ptr
    %psc = func.call @poly(%pv, %psi) : (!llvm.ptr, i64) -> !llvm.ptr
    %mu = func.call @bytes(%sc, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %rho = func.call @bytes(%sc, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
    %ct = func.call @bytes(%psc, %c256) : (!llvm.ptr, i64) -> !llvm.ptr
    %w1e = func.call @bytes(%psc, %c320) : (!llvm.ptr, i64) -> !llvm.ptr
    // y = ExpandMask(rho'', kappa); NTT(y) in the z slots.
    %y0 = func.call @poly(%pv, %py) : (!llvm.ptr, i64) -> !llvm.ptr
    %y1p = arith.addi %py, %c1 : i64
    %y1 = func.call @poly(%pv, %y1p) : (!llvm.ptr, i64) -> !llvm.ptr
    %y2p = arith.addi %py, %c2 : i64
    %y2 = func.call @poly(%pv, %y2p) : (!llvm.ptr, i64) -> !llvm.ptr
    %y3p = arith.addi %py, %c3 : i64
    %y3 = func.call @poly(%pv, %y3p) : (!llvm.ptr, i64) -> !llvm.ptr
    %y4 = func.call @poly(%pv, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %k1 = arith.addi %kappa, %c1 : i64
    %k2 = arith.addi %kappa, %c2 : i64
    %k3 = arith.addi %kappa, %c3 : i64
    %k4 = arith.addi %kappa, %c4 : i64
    func.call @mask_x4(%y0, %y1, %y2, %y3, %rho, %kappa, %k1, %k2, %k3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @mask1(%y4, %rho, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %z0 = func.call @poly(%pv, %pz) : (!llvm.ptr, i64) -> !llvm.ptr
    %c5120 = arith.constant 5120 : i64
    func.call @copy(%z0, %y0, %c5120) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %j = %c0 to %c5 step %c1 : i64 {
      %k = arith.addi %pz, %j : i64
      %p = func.call @poly(%pv, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_ntt(%p) : (!llvm.ptr) -> ()
    }
    // w = NTT^-1(A o NTT(y)) in [0, q); (w1, w0) = Decompose(w).
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %wi = arith.addi %pw, %i : i64
      %w = func.call @poly(%pv, %wi) : (!llvm.ptr, i64) -> !llvm.ptr
      %row = arith.muli %i, %c5 : i64
      %a = func.call @poly(%ws, %row) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_pointwise_acc(%w, %a, %c1024, %z0, %c5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      llvm.call @mldsa_invntt(%w) : (!llvm.ptr) -> ()
      func.call @caddq(%w) : (!llvm.ptr) -> ()
      %w1i = arith.addi %pw1, %i : i64
      %w1 = func.call @poly(%pv, %w1i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @decompose(%w1, %w) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @challenge(%ct, %mu, %pv, %pw1, %w1e) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %ch = func.call @poly(%pv, %pc) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @sample_in_ball(%ch, %ct) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @mldsa_ntt(%ch) : (!llvm.ptr) -> ()
    // z = y + NTT^-1(c o s1); ||z|| < gamma1 - beta.
    %zbad = scf.for %j = %c0 to %c5 step %c1 iter_args(%bad = %false) -> (i1) : i64 {
      %zi = arith.addi %pz, %j : i64
      %z = func.call @poly(%pv, %zi) : (!llvm.ptr, i64) -> !llvm.ptr
      %si = arith.addi %c30, %j : i64
      %s = func.call @poly(%ws, %si) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_pointwise_acc(%z, %ch, %c0, %s, %c1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      llvm.call @mldsa_invntt(%z) : (!llvm.ptr) -> ()
      %yi = arith.addi %py, %j : i64
      %y = func.call @poly(%pv, %yi) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @add(%z, %z, %y) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @reduce(%z) : (!llvm.ptr) -> ()
      %b = func.call @chknorm(%z, %bz) : (!llvm.ptr, i32) -> i1
      %nb = arith.ori %bad, %b : i1
      scf.yield %nb : i1
    }
    cf.cond_br %zbad, ^reject, ^r0
  ^r0:
    // r0 = w0 - NTT^-1(c o s2); ||r0|| < gamma2 - beta.
    %tmp = func.call @poly(%pv, %pt) : (!llvm.ptr, i64) -> !llvm.ptr
    %rbad = scf.for %i = %c0 to %c6 step %c1 iter_args(%bad = %false) -> (i1) : i64 {
      %si = arith.addi %c35, %i : i64
      %s = func.call @poly(%ws, %si) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_pointwise_acc(%tmp, %ch, %c0, %s, %c1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      llvm.call @mldsa_invntt(%tmp) : (!llvm.ptr) -> ()
      %wi = arith.addi %pw, %i : i64
      %w = func.call @poly(%pv, %wi) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @sub(%w, %w, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @reduce(%w) : (!llvm.ptr) -> ()
      %b = func.call @chknorm(%w, %br) : (!llvm.ptr, i32) -> i1
      %nb = arith.ori %bad, %b : i1
      scf.yield %nb : i1
    }
    cf.cond_br %rbad, ^reject, ^hints
  ^hints:
    // ct0 = NTT^-1(c o t0), ||ct0|| < gamma2; h = MakeHint(w0 - cs2 + ct0, w1).
    %hr:2 = scf.for %i = %c0 to %c6 step %c1 iter_args(%bad = %false, %cnt = %c0) -> (i1, i64) : i64 {
      %ti = arith.addi %c41, %i : i64
      %t = func.call @poly(%ws, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_pointwise_acc(%tmp, %ch, %c0, %t, %c1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      llvm.call @mldsa_invntt(%tmp) : (!llvm.ptr) -> ()
      func.call @reduce(%tmp) : (!llvm.ptr) -> ()
      %b = func.call @chknorm(%tmp, %bt) : (!llvm.ptr, i32) -> i1
      %wi = arith.addi %pw, %i : i64
      %w = func.call @poly(%pv, %wi) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @add(%w, %w, %tmp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %hi = arith.addi %ph, %i : i64
      %h = func.call @poly(%pv, %hi) : (!llvm.ptr, i64) -> !llvm.ptr
      %w1i = arith.addi %pw1, %i : i64
      %w1 = func.call @poly(%pv, %w1i) : (!llvm.ptr, i64) -> !llvm.ptr
      %n = func.call @make_hint(%h, %w, %w1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %nb = arith.ori %bad, %b : i1
      %nc = arith.addi %cnt, %n : i64
      scf.yield %nb, %nc : i1, i64
    }
    %many = arith.cmpi ugt, %hr#1, %c55 : i64
    %hbad = arith.ori %hr#0, %many : i1
    cf.cond_br %hbad, ^reject, ^encode
  ^encode:
    // sigEncode (Algorithm 26): c~ || BitPack(z, gamma1 - 1, gamma1) || h.
    func.call @copy(%sig, %ct, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %j = %c0 to %c5 step %c1 : i64 {
      %zi = arith.addi %pz, %j : i64
      %z = func.call @poly(%pv, %zi) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = arith.muli %j, %c640 : i64
      %o2 = arith.addi %o, %c48 : i64
      %d = func.call @bytes(%sig, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @pack(%d, %z, %c20, %g1, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    }
    %hp = func.call @bytes(%sig, %c3248) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @hint_pack(%hp, %pv, %ph) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %true = arith.constant true
    return %true : i1
  ^reject:
    return %false : i1
  }

  func.func @mldsa65_sign(%sig: !llvm.ptr, %sk: !llvm.ptr, %msg: !llvm.ptr, %mlen: i64, %ctx: !llvm.ptr, %ctxlen: i64, %rnd: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %p = llvm.call @sched_online_count() : () -> i64
    %p4 = arith.minsi %p, %c4 : i64
    %ways = arith.maxsi %p4, %c1 : i64
    %r = func.call @mldsa65_sign_ways(%sig, %sk, %msg, %mlen, %ctx, %ctxlen, %rnd, %ways) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Sign_internal with `ways` speculative attempts per round (header).
  func.func @mldsa65_sign_ways(%sig: !llvm.ptr, %sk: !llvm.ptr, %msg: !llvm.ptr, %mlen: i64, %ctx: !llvm.ptr, %ctxlen: i64, %rnd: !llvm.ptr, %ways: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c13 = arith.constant 13 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c35 = arith.constant 35 : i64
    %c41 = arith.constant 41 : i64
    %c64 = arith.constant 64 : i64
    %c77 = arith.constant 77 : i64
    %c78 = arith.constant 78 : i64
    %c96 = arith.constant 96 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c416 = arith.constant 416 : i64
    %c768 = arith.constant 768 : i64
    %c1536 = arith.constant 1536 : i64
    %c4096 = arith.constant 4096 : i64
    %shared = arith.constant 81920 : i64
    %priv = arith.constant 36864 : i64
    %privs = arith.muli %ways, %priv : i64
    %wsz = arith.addi %shared, %privs : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %long = arith.cmpi ugt, %ctxlen, %c255 : i64
    cf.cond_br %long, ^bad, ^go
  ^go:
    %ws = llvm.call @alloc(%wsz) : (i64) -> !llvm.ptr
    // skDecode (Algorithm 25), NTT of s1, s2, t0.
    scf.for %j = %c0 to %c5 step %c1 : i64 {
      %k = arith.addi %c30, %j : i64
      %p = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = arith.muli %j, %c128 : i64
      %o2 = arith.addi %o, %c128 : i64
      %s = func.call @bytes(%sk, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @unpack(%p, %s, %c4, %c4, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      llvm.call @mldsa_ntt(%p) : (!llvm.ptr) -> ()
    }
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %k = arith.addi %c35, %i : i64
      %p = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = arith.muli %i, %c128 : i64
      %o2 = arith.addi %o, %c768 : i64
      %s = func.call @bytes(%sk, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @unpack(%p, %s, %c4, %c4, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      llvm.call @mldsa_ntt(%p) : (!llvm.ptr) -> ()
      %k2 = arith.addi %c41, %i : i64
      %p2 = func.call @poly(%ws, %k2) : (!llvm.ptr, i64) -> !llvm.ptr
      %o3 = arith.muli %i, %c416 : i64
      %o4 = arith.addi %o3, %c1536 : i64
      %s2 = func.call @bytes(%sk, %o4) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @unpack(%p2, %s2, %c13, %c4096, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      llvm.call @mldsa_ntt(%p2) : (!llvm.ptr) -> ()
    }
    func.call @expand_a(%ws, %sk, %c0, %c77) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    // mu = H(tr || M', 64); rho'' = H(K || rnd || mu, 64).
    %sc = func.call @poly(%ws, %c78) : (!llvm.ptr, i64) -> !llvm.ptr
    %tr = func.call @bytes(%sk, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @mu(%sc, %tr, %msg, %mlen, %ctx, %ctxlen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %kin = func.call @bytes(%sc, %c128) : (!llvm.ptr, i64) -> !llvm.ptr
    %key = func.call @bytes(%sk, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%kin, %key, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %kr = func.call @bytes(%kin, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%kr, %rnd, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %km = func.call @bytes(%kin, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%km, %sc, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %rho = func.call @bytes(%sc, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @shake256(%rho, %c64, %kin, %c128) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    // Rejection loop: round r runs attempts r ways .. r ways + ways - 1
    // (kappa = l per attempt) as one work.parallel_for with grain 1, each
    // in its private polynomials and signature buffer (worker j at
    // shared + j priv); @found keeps the smallest successful attempt of
    // the round (atomic min), and an attempt whose index is above an
    // already successful one is skipped.  The smallest success is the
    // serial loop's first success, so the signature is the serial one.
    %none = arith.constant 9223372036854775807 : i64
    %found = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %win:2 = scf.while (%a0 = %c0) : (i64) -> (i64, i64) {
      llvm.store %none, %found atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      work.parallel_for %c0 to %ways grain %c1 {
      ^bb0(%j: i64):
        %f0 = llvm.load %found atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %run = arith.cmpi sgt, %f0, %j : i64
        scf.if %run {
          %po = arith.muli %j, %priv : i64
          %po2 = arith.addi %po, %shared : i64
          %pv = func.call @bytes(%ws, %po2) : (!llvm.ptr, i64) -> !llvm.ptr
          %c32768 = arith.constant 32768 : i64
          %psig = func.call @bytes(%pv, %c32768) : (!llvm.ptr, i64) -> !llvm.ptr
          %idx = arith.addi %a0, %j : i64
          %kappa = arith.muli %idx, %c5 : i64
          %ok = func.call @attempt(%ws, %pv, %psig, %kappa) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
          scf.if %ok {
            %o = llvm.atomicrmw min %found, %j monotonic : !llvm.ptr, i64
          }
        }
        work.parallel_yield
      }
      %f = llvm.load %found atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %miss = arith.cmpi eq, %f, %none : i64
      %next = arith.addi %a0, %ways : i64
      scf.condition(%miss) %next, %f : i64, i64
    } do {
    ^bb0(%an: i64, %fn: i64):
      scf.yield %an : i64
    }
    %wo = arith.muli %win#1, %priv : i64
    %wo2 = arith.addi %wo, %shared : i64
    %wpv = func.call @bytes(%ws, %wo2) : (!llvm.ptr, i64) -> !llvm.ptr
    %c32768b = arith.constant 32768 : i64
    %wsig = func.call @bytes(%wpv, %c32768b) : (!llvm.ptr, i64) -> !llvm.ptr
    %c3309 = arith.constant 3309 : i64
    func.call @copy(%sig, %wsig, %c3309) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @ws_free(%ws, %wsz) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  //===-- verification -----------------------------------------------------===//

  // Workspace: A 0-29, z 30-34, t1 2^d 35-40, NTT(c) 41, w'_Approx
  // 42-47, hints 48-53, w1' 54-59, spare 60; scratch (poly 61 on): mu
  // [0, 64), tr [64, 128), c~' [128, 176), w1Encode [192, 960).
  func.func @mldsa65_verify(%pk: !llvm.ptr, %msg: !llvm.ptr, %mlen: i64, %ctx: !llvm.ptr, %ctxlen: i64, %sig: !llvm.ptr, %slen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c35 = arith.constant 35 : i64
    %c41 = arith.constant 41 : i64
    %c42 = arith.constant 42 : i64
    %c48 = arith.constant 48 : i64
    %c54 = arith.constant 54 : i64
    %c60 = arith.constant 60 : i64
    %c61 = arith.constant 61 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c320 = arith.constant 320 : i64
    %c640 = arith.constant 640 : i64
    %c1024 = arith.constant 1024 : i64
    %c1952 = arith.constant 1952 : i64
    %c3248 = arith.constant 3248 : i64
    %c3309 = arith.constant 3309 : i64
    %wsz = arith.constant 63488 : i64
    %g1 = arith.constant 524288 : i64
    %m1 = arith.constant -1 : i64
    %bz = arith.constant 524092 : i32
    %s13 = arith.constant 13 : i32
    %z32 = arith.constant 0 : i32
    %false0 = arith.constant false
    %long = arith.cmpi ugt, %ctxlen, %c255 : i64
    %size = arith.cmpi ne, %slen, %c3309 : i64
    %shape = arith.ori %long, %size : i1
    cf.cond_br %shape, ^ret(%c0 : i64), ^go
  ^go:
    %ws = llvm.call @alloc(%wsz) : (i64) -> !llvm.ptr
    %hp = func.call @bytes(%sig, %c3248) : (!llvm.ptr, i64) -> !llvm.ptr
    %hok = func.call @hint_unpack(%ws, %c48, %hp) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    // z = BitUnpack(.., gamma1 - 1, gamma1); ||z|| < gamma1 - beta.
    %zbad = scf.for %j = %c0 to %c5 step %c1 iter_args(%bad = %false0) -> (i1) : i64 {
      %k = arith.addi %c30, %j : i64
      %z = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = arith.muli %j, %c640 : i64
      %o2 = arith.addi %o, %c48 : i64
      %s = func.call @bytes(%sig, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @unpack(%z, %s, %c20, %g1, %m1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      %b = func.call @chknorm(%z, %bz) : (!llvm.ptr, i32) -> i1
      %nb = arith.ori %bad, %b : i1
      scf.yield %nb : i1
    }
    %true = arith.constant true
    %zok = arith.xori %zbad, %true : i1
    %ok = arith.andi %hok, %zok : i1
    cf.cond_br %ok, ^check, ^done(%c0 : i64)
  ^check:
    // NTT(t1 2^d) from pkDecode (Algorithm 23).
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %k = arith.addi %c35, %i : i64
      %t = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = arith.muli %i, %c320 : i64
      %o2 = arith.addi %o, %c32 : i64
      %s = func.call @bytes(%pk, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @unpack(%t, %s, %c10, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      scf.for %n = %c0 to %c256 step %c1 : i64 {
        %pc = func.call @co(%t, %n) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %pc : !llvm.ptr -> i32
        %vs = arith.shli %v, %s13 : i32
        llvm.store %vs, %pc : i32, !llvm.ptr
      }
      llvm.call @mldsa_ntt(%t) : (!llvm.ptr) -> ()
    }
    func.call @expand_a(%ws, %pk, %c0, %c60) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %sc = func.call @poly(%ws, %c61) : (!llvm.ptr, i64) -> !llvm.ptr
    %tr = func.call @bytes(%sc, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @shake256(%tr, %c64, %pk, %c1952) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @mu(%sc, %tr, %msg, %mlen, %ctx, %ctxlen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %ch = func.call @poly(%ws, %c41) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @sample_in_ball(%ch, %sig) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @mldsa_ntt(%ch) : (!llvm.ptr) -> ()
    scf.for %j = %c0 to %c5 step %c1 : i64 {
      %k = arith.addi %c30, %j : i64
      %z = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_ntt(%z) : (!llvm.ptr) -> ()
    }
    // w'_Approx = NTT^-1(A o NTT(z) - NTT(c) o NTT(t1 2^d)), w1' =
    // UseHint(h, w'_Approx).
    %z0 = func.call @poly(%ws, %c30) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %wi = arith.addi %c42, %i : i64
      %w = func.call @poly(%ws, %wi) : (!llvm.ptr, i64) -> !llvm.ptr
      %row = arith.muli %i, %c5 : i64
      %a = func.call @poly(%ws, %row) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_pointwise_acc(%w, %a, %c1024, %z0, %c5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %ti = arith.addi %c35, %i : i64
      %t = func.call @poly(%ws, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mldsa_poly_mulsub(%w, %ch, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @mldsa_invntt(%w) : (!llvm.ptr) -> ()
      func.call @caddq(%w) : (!llvm.ptr) -> ()
      %hi = arith.addi %c48, %i : i64
      %h = func.call @poly(%ws, %hi) : (!llvm.ptr, i64) -> !llvm.ptr
      %w1i = arith.addi %c54, %i : i64
      %w1 = func.call @poly(%ws, %w1i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @use_hint(%w1, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %ct2 = func.call @bytes(%sc, %c128) : (!llvm.ptr, i64) -> !llvm.ptr
    %w1e = func.call @bytes(%sc, %c192) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @challenge(%ct2, %sc, %ws, %c54, %w1e) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %d = llvm.call @memcmp(%ct2, %sig, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %d, %z32 : i32
    %v = arith.extui %same : i1 to i64
    cf.br ^done(%v : i64)
  ^done(%res: i64):
    llvm.call @free(%ws) : (!llvm.ptr) -> ()
    cf.br ^ret(%res : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
