// AES-GCM (NIST SP 800-38D) with implementation selection by CPU feature
// (core/cpufeat.mlir) and multi-buffer sealing of queued records.
//
// GHASH representation (Gueron & Kounavis, "Intel Carry-Less
// Multiplication Instruction and its Usage for Computing the GCM Mode",
// rev. 2.02, algorithms 1/5): a block is loaded big-endian into an i128,
// so bit 127 is the coefficient of x^0.  The carry-less product of two
// such values is their product times x^-1 (the bit-reversed 255-bit
// product); the key table holds H^k·x^-1 instead of H^k (BoringSSL's and
// Linux's "H << 1"), so a block times a table entry needs no shift and is
// reduced modulo x^128 + x^7 + x^2 + x + 1 by two folds with
// g' = x^127 + x^6 + x + 1 = x^-1 (two PCLMULQDQ, or shifts by 57, 62
// and 63 in general-purpose registers), in vector registers on the
// VPCLMULQDQ path.  The 64 x 64-bit partial products come from
//   VPCLMULQDQ  two blocks per 256-bit instruction (CPUF_VPCLMUL + AVX2),
//   PCLMULQDQ   one partial product per instruction,
//   clmul64_ct  constant-time integer multiplication (crypto/clmul.mlir)
//               when the CPU has no PCLMULQDQ.
//
// Aggregated reduction: eight blocks are folded per reduction,
//   Y' = (Y + X1)·H^8 + X2·H^7 + ... + X8·H,
// with the unreduced 256-bit products XOR-accumulated, using the
// precomputed powers H^1..H^8; the final k < 8 blocks (the last one zero
// padded) fold the same way with H^k..H^1, so a message costs
// ceil(blocks / 8) reductions.  Cost: 4 partial products per block plus
// one reduction per 8 blocks; O(n) time, O(1) space; no secret-dependent
// branches or table lookups.
//
// Counter mode is crypto/aes.mlir aes_ctr32_xor: eight independent counter
// blocks per step (VAES: four 256-bit registers).  gcm_seal of 128 bytes
// or more with VAES and VPCLMULQDQ (AES-128 or AES-256) is stitched
// instead (seal_groups): one loop body encrypts 128-byte group g and folds
// the ciphertext of group g - 1, so the carry-less multiplies fill the
// latency of the AES round chains rather than running as a second pass.
// gcm_open keeps the two passes: the tag is checked before any plaintext
// is written.
//
// Multi-buffer sealing (gcm_seal_batch; Gopal et al., "Processing Multiple
// Buffers in Parallel to Increase Performance on Intel Architecture
// Processors", Intel 2010): the counter-mode work of a batch of records
// already queued under one key is interleaved across four lanes, two
// counter blocks of each lane's record per eight-block AES step
// (aes_encrypt8), a lane taking the next record as soon as its record is
// done; each record's stream starts with J0, whose encryption is kept in
// the record's tag slot until GHASH has been computed.  Short records,
// whose own blocks cannot fill eight AES pipelines (a 64-byte record has
// five: J0 and four data blocks), then share the AES latency.  Nothing
// waits to form a batch: only records the caller already holds go in
// (crypto/offload.mlir aead_seal_batch / aead_open_batch), so a single
// record takes gcm_seal / gcm_open directly.  Records of GCM_MB_MAX (512)
// bytes or more fill the eight-block pipeline on their own (32 blocks:
// four full aes_encrypt8 steps), so they skip the lanes, whose per-block
// bookkeeping would cost more than the interleaving gains, and run
// aes_ctr32_xor directly.
//
// Multi-buffer opening (gcm_open_batch, the mirror image; the receive
// side of Linux kTLS / WireGuard batching): authentication precedes
// decryption as in gcm_open.  Pass 1 encrypts the J0 blocks of eight jobs
// per aes_encrypt8 and checks each job's GHASH tag in constant time
// (ct_memeq); pass 2 runs the four-lane counter-mode machine from the
// first data block of the authentic jobs only.  Cost: the same O(S) AES
// and GHASH work as n gcm_open calls, with the per-record J0 encryption
// and short-record tails sharing AES pipelines; O(1) space.
//
// Single-record GHASH (audit N4, re-checked): one record is at most 16 KiB
// + 256 B in TLS (RFC 8446 §5.2) and 1500 B in QUIC, about 2-4 us of
// GHASH at PCLMULQDQ speed; splitting it over tasks (GHASH is
// associative across H-power-weighted segments) would cost more than the
// ~20 us measured task handoff (crypto/offload.mlir spawn_ns), so the
// parallelism is across records (the batch paths), never inside one.
//
// GHASH key table (128 B): T[j] = H^(8 - j)·x^-1 for j = 0..7, internal
// representation, so the eight blocks of a group meet T[0..8) in order and
// a 256-bit load of T[2m..2m+2) pairs with blocks 2m, 2m + 1.
//
// GCM context (GCM_CTX_BYTES = 376): AES key object (aes.mlir, 248 B) at 0,
// GHASH key table at 248.  Nonces are 96 bits; J0 = nonce || 0^31 || 1.
//   gcm_init(ctx, key, key_len) -> i64     0, or -1 for a bad key length
//   gcm_seal(ctx, nonce, aad, aad_len, in, len, out) -> i32
//       out = ciphertext (len bytes) || tag (16 bytes); -1 if len exceeds
//       the 2^32 - 2 block counter space
//   gcm_open(ctx, nonce, aad, aad_len, in, len, out) -> i32
//       in = ciphertext || tag, len includes the tag; the tag is checked in
//       constant time before anything is decrypted; 0 = authentic (out
//       holds len - 16 bytes), -1 = rejected (out untouched)
//   gcm_seal_batch(ctx, jobs, lo, hi) -> i64
//       seals the @aead_job records jobs[lo, hi) (guest/layout/aead.mlir)
//       as gcm_seal would; 0, or -1 when a record exceeded the counter
//       space (that record's output is not written, the others are)
//   gcm_open_batch(ctx, jobs, lo, hi) -> i64
//       opens jobs[lo, hi) as gcm_open would, each job's verdict in its
//       @status (0 authentic, -1 rejected: output never written); 0, or
//       -1 when any job was rejected (the others are still opened)
// Keyed contexts for algo.aead_* are crypto/aead.mlir.
module {
  llvm.func @aes_key_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @aes_encrypt_block(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @aes_encrypt8(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @aes_ctr32_xor(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64)
  func.func private @clmul64_ct(i64, i64) -> i128
  func.func private @cpu_features() -> i64

  func.func private @use_pclmul() -> i1 {
    %b = layout.constant @CPUF_PCLMUL
    %f = func.call @cpu_features() : () -> i64
    %a = arith.andi %f, %b : i64
    %c0 = arith.constant 0 : i64
    %r = arith.cmpi ne, %a, %c0 : i64
    return %r : i1
  }

  func.func private @use_vpclmul() -> i1 {
    %v = layout.constant @CPUF_VPCLMUL
    %a = layout.constant @CPUF_AVX2
    %p = layout.constant @CPUF_PCLMUL
    %b0 = arith.ori %v, %a : i64
    %b = arith.ori %b0, %p : i64
    %f = func.call @cpu_features() : () -> i64
    %m = arith.andi %f, %b : i64
    %r = arith.cmpi eq, %m, %b : i64
    return %r : i1
  }

  // w·(x^63 + x^62 + x^57) as a carry-less 64 x 64 product: the low word
  // of a fold times the high word of g' = 0xc2000000000000000000000000000001.
  func.func private @gh_fold_word(%x: i128) -> i128 {
    %s57 = arith.constant 57 : i128
    %s62 = arith.constant 62 : i128
    %s63 = arith.constant 63 : i128
    %w = arith.trunci %x : i128 to i64
    %ww = arith.extui %w : i64 to i128
    %a = arith.shli %ww, %s63 : i128
    %b = arith.shli %ww, %s62 : i128
    %c = arith.shli %ww, %s57 : i128
    %ab = arith.xori %a, %b : i128
    %r = arith.xori %ab, %c : i128
    return %r : i128
  }

  // Reduces the unreduced product lo + mid·2^64 + hi·2^128 of a block and
  // a key-table entry (which carries the factor x^-1, so no 1-bit shift is
  // needed) in two folds: mid ^= swap(lo) ^ lo.low·g'.high, then
  // hi ^= swap(mid) ^ mid.low·g'.high (the reduction of BoringSSL's and
  // Linux's CLMUL GHASH; swap exchanges the 64-bit halves).
  func.func private @gh_reduce(%lo: i128, %mid: i128, %hi: i128) -> i128 {
    %s64 = arith.constant 64 : i128
    %t0 = func.call @gh_fold_word(%lo) : (i128) -> i128
    %la = arith.shrui %lo, %s64 : i128
    %lb = arith.shli %lo, %s64 : i128
    %ls = arith.ori %la, %lb : i128
    %m0 = arith.xori %mid, %ls : i128
    %m1 = arith.xori %m0, %t0 : i128
    %t1 = func.call @gh_fold_word(%m1) : (i128) -> i128
    %ma = arith.shrui %m1, %s64 : i128
    %mb = arith.shli %m1, %s64 : i128
    %ms = arith.ori %ma, %mb : i128
    %h0 = arith.xori %hi, %ms : i128
    %r = arith.xori %h0, %t1 : i128
    return %r : i128
  }

  // The same reduction in vector registers (the VPCLMULQDQ path): the two
  // folds are PCLMULQDQ by g'.high.
  llvm.func internal @gh_reduce_v(%lo: vector<2xi64>, %mid: vector<2xi64>, %hi: vector<2xi64>) -> vector<2xi64> attributes {target_features = #llvm.target_features<["+pclmul", "+avx2"]>} {
    %g = llvm.mlir.constant(dense<[1, -4467570830351532032]> : vector<2xi64>) : vector<2xi64>
    %i01 = llvm.mlir.constant(1 : i8) : i8
    %t0 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%g, %lo, %i01) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %ls = llvm.shufflevector %lo, %lo [1, 0] : vector<2xi64>
    %m0 = llvm.xor %mid, %ls : vector<2xi64>
    %m1 = llvm.xor %m0, %t0 : vector<2xi64>
    %t1 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%g, %m1, %i01) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %ms = llvm.shufflevector %m1, %m1 [1, 0] : vector<2xi64>
    %h0 = llvm.xor %hi, %ms : vector<2xi64>
    %r = llvm.xor %h0, %t1 : vector<2xi64>
    llvm.return %r : vector<2xi64>
  }

  // Unreduced partial products of a·b with PCLMULQDQ: lo = a0·b0,
  // mid = a0·b1 + a1·b0, hi = a1·b1.
  llvm.func internal @mul_pclmul(%a: i128, %b: i128) -> !llvm.struct<(i128, i128, i128)> attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %va = llvm.bitcast %a : i128 to vector<2xi64>
    %vb = llvm.bitcast %b : i128 to vector<2xi64>
    %i00 = llvm.mlir.constant(0 : i8) : i8
    %i01 = llvm.mlir.constant(1 : i8) : i8
    %i10 = llvm.mlir.constant(16 : i8) : i8
    %i11 = llvm.mlir.constant(17 : i8) : i8
    %p00 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%va, %vb, %i00) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %p01 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%va, %vb, %i01) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %p10 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%va, %vb, %i10) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %p11 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%va, %vb, %i11) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %pm = llvm.xor %p01, %p10 : vector<2xi64>
    %lo = llvm.bitcast %p00 : vector<2xi64> to i128
    %mid = llvm.bitcast %pm : vector<2xi64> to i128
    %hi = llvm.bitcast %p11 : vector<2xi64> to i128
    %u = llvm.mlir.undef : !llvm.struct<(i128, i128, i128)>
    %s0 = llvm.insertvalue %lo, %u[0] : !llvm.struct<(i128, i128, i128)>
    %s1 = llvm.insertvalue %mid, %s0[1] : !llvm.struct<(i128, i128, i128)>
    %s2 = llvm.insertvalue %hi, %s1[2] : !llvm.struct<(i128, i128, i128)>
    llvm.return %s2 : !llvm.struct<(i128, i128, i128)>
  }

  // The same partial products in constant-time software (Karatsuba: three
  // 64 x 64 products).
  func.func private @mul_ct(%a: i128, %b: i128) -> (i128, i128, i128) {
    %s64 = arith.constant 64 : i128
    %a0 = arith.trunci %a : i128 to i64
    %ah = arith.shrui %a, %s64 : i128
    %a1 = arith.trunci %ah : i128 to i64
    %b0 = arith.trunci %b : i128 to i64
    %bh = arith.shrui %b, %s64 : i128
    %b1 = arith.trunci %bh : i128 to i64
    %lo = func.call @clmul64_ct(%a0, %b0) : (i64, i64) -> i128
    %hi = func.call @clmul64_ct(%a1, %b1) : (i64, i64) -> i128
    %as = arith.xori %a0, %a1 : i64
    %bs = arith.xori %b0, %b1 : i64
    %m = func.call @clmul64_ct(%as, %bs) : (i64, i64) -> i128
    %m1 = arith.xori %m, %lo : i128
    %mid = arith.xori %m1, %hi : i128
    return %lo, %mid, %hi : i128, i128, i128
  }

  func.func private @mul_parts(%hw: i1, %a: i128, %b: i128) -> (i128, i128, i128) attributes {llvm.target_features = #llvm.target_features<["+pclmul"]>} {
    %lo, %mid, %hi = scf.if %hw -> (i128, i128, i128) {
      %s = llvm.call @mul_pclmul(%a, %b) : (i128, i128) -> !llvm.struct<(i128, i128, i128)>
      %l = llvm.extractvalue %s[0] : !llvm.struct<(i128, i128, i128)>
      %m = llvm.extractvalue %s[1] : !llvm.struct<(i128, i128, i128)>
      %h = llvm.extractvalue %s[2] : !llvm.struct<(i128, i128, i128)>
      scf.yield %l, %m, %h : i128, i128, i128
    } else {
      %l, %m, %h = func.call @mul_ct(%a, %b) : (i128, i128) -> (i128, i128, i128)
      scf.yield %l, %m, %h : i128, i128, i128
    }
    return %lo, %mid, %hi : i128, i128, i128
  }

  // a·b·x in GF(2^128), internal representation: a·H for b = H·x^-1, a key
  // table entry.
  func.func private @gh_mul(%hw: i1, %a: i128, %b: i128) -> i128 attributes {llvm.target_features = #llvm.target_features<["+pclmul"]>} {
    %lo, %mid, %hi = func.call @mul_parts(%hw, %a, %b) : (i1, i128, i128) -> (i128, i128, i128)
    %r = func.call @gh_reduce(%lo, %mid, %hi) : (i128, i128, i128) -> i128
    return %r : i128
  }

  // Loads a 16-byte block in GHASH (big-endian) order.
  func.func private @gh_load(%p: !llvm.ptr) -> i128 {
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i128
    %b = llvm.intr.bswap(%v) : (i128) -> i128
    return %b : i128
  }

  // T[j] = H^(8 - j)·x^-1 from the 16-byte hash key h.  H·x^-1 is H shifted
  // left one bit (towards x^-1 in this bit order) with x^0 · x^-1 = g' =
  // x^127 + x^6 + x + 1 folded in by mask; gh_mul(T[k], H·x^-1) =
  // T[k]·H·x^-1·x is the next power.
  func.func private @gh_key(%ht: !llvm.ptr, %h: !llvm.ptr) attributes {llvm.target_features = #llvm.target_features<["+pclmul"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %s1 = arith.constant 1 : i128
    %s127 = arith.constant 127 : i128
    %gp = arith.constant -82412135738664784120036037737381363711 : i128
    %hw = func.call @use_pclmul() : () -> i1
    %hv = func.call @gh_load(%h) : (!llvm.ptr) -> i128
    %top = arith.shrui %hv, %s127 : i128
    %topw = arith.trunci %top : i128 to i64
    %topb = native.value_barrier %topw : i64
    %mw = arith.subi %c0, %topb : i64
    %m = arith.extsi %mw : i64 to i128
    %hs = arith.shli %hv, %s1 : i128
    %fold = arith.andi %m, %gp : i128
    %v = arith.xori %hs, %fold : i128
    %t7 = llvm.getelementptr %ht[7] : (!llvm.ptr) -> !llvm.ptr, i128
    llvm.store %v, %t7 {alignment = 1 : i64} : i128, !llvm.ptr
    %last = scf.for %k = %c1 to %c8 step %c1 iter_args(%p = %v) -> (i128) : i64 {
      %n = func.call @gh_mul(%hw, %p, %v) : (i1, i128, i128) -> i128
      %j = arith.subi %c7, %k : i64
      %dst = llvm.getelementptr %ht[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i128
      llvm.store %n, %dst {alignment = 1 : i64} : i128, !llvm.ptr
      scf.yield %n : i128
    }
    return
  }

  // Folds the k <= 8 consecutive blocks at %p into y with one reduction:
  // block i is multiplied by H^(k - i) = T[8 - k + i].
  func.func private @gh_fold(%hw: i1, %ht: !llvm.ptr, %y: i128, %p: !llvm.ptr, %k: i64) -> i128 attributes {llvm.target_features = #llvm.target_features<["+pclmul"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %z = arith.constant 0 : i128
    %base = arith.subi %c8, %k : i64
    %lo, %mid, %hi = scf.for %i = %c0 to %k step %c1 iter_args(%alo = %z, %amid = %z, %ahi = %z) -> (i128, i128, i128) : i64 {
      %o = arith.muli %i, %c16 : i64
      %bp = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = func.call @gh_load(%bp) : (!llvm.ptr) -> i128
      %first = arith.cmpi eq, %i, %c0 : i64
      %xy = arith.xori %x, %y : i128
      %xin = arith.select %first, %xy, %x : i128
      %j = arith.addi %base, %i : i64
      %hp = llvm.getelementptr %ht[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i128
      %hv = llvm.load %hp {alignment = 1 : i64} : !llvm.ptr -> i128
      %l, %m, %h = func.call @mul_parts(%hw, %xin, %hv) : (i1, i128, i128) -> (i128, i128, i128)
      %nl = arith.xori %alo, %l : i128
      %nm = arith.xori %amid, %m : i128
      %nh = arith.xori %ahi, %h : i128
      scf.yield %nl, %nm, %nh : i128, i128, i128
    }
    %r = func.call @gh_reduce(%lo, %mid, %hi) : (i128, i128, i128) -> i128
    return %r : i128
  }

  // Two 16-byte blocks at %p as one 256-bit value, each block byte-reversed
  // (the internal representation of both lanes).
  llvm.func internal @load2(%p: !llvm.ptr) -> vector<4xi64> attributes {target_features = #llvm.target_features<["+avx2"]>} {
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> vector<32xi8>
    %r = llvm.shufflevector %v, %v [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16] : vector<32xi8>
    %q = llvm.bitcast %r : vector<32xi8> to vector<4xi64>
    llvm.return %q : vector<4xi64>
  }

  // The four 256-bit pairs of T (T[0..2), T[2..4), T[4..6), T[6..8)).
  llvm.func internal @gh_pairs(%ht: !llvm.ptr) -> !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)> attributes {target_features = #llvm.target_features<["+avx2"]>} {
    %t1p = llvm.getelementptr %ht[2] : (!llvm.ptr) -> !llvm.ptr, i128
    %t2p = llvm.getelementptr %ht[4] : (!llvm.ptr) -> !llvm.ptr, i128
    %t3p = llvm.getelementptr %ht[6] : (!llvm.ptr) -> !llvm.ptr, i128
    %h0 = llvm.load %ht {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %h1 = llvm.load %t1p {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %h2 = llvm.load %t2p {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %h3 = llvm.load %t3p {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %u = llvm.mlir.undef : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %s0 = llvm.insertvalue %h0, %u[0] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %s1 = llvm.insertvalue %h1, %s0[1] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %s2 = llvm.insertvalue %h2, %s1[2] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %s3 = llvm.insertvalue %h3, %s2[3] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    llvm.return %s3 : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
  }

  // y folded with the eight blocks at %g (VPCLMULQDQ): four 256-bit block
  // pairs times the matching pairs of T, the lanes of the three
  // accumulators summed, then one reduction.
  llvm.func internal @gh_group8(%h0: vector<4xi64>, %h1: vector<4xi64>, %h2: vector<4xi64>, %h3: vector<4xi64>, %y: vector<2xi64>, %g: !llvm.ptr) -> vector<2xi64> attributes {passthrough = ["alwaysinline"], target_features = #llvm.target_features<["+pclmul", "+vpclmulqdq", "+avx2"]>} {
    %i00 = llvm.mlir.constant(0 : i8) : i8
    %i01 = llvm.mlir.constant(1 : i8) : i8
    %i10 = llvm.mlir.constant(16 : i8) : i8
    %i11 = llvm.mlir.constant(17 : i8) : i8
    %zv = arith.constant dense<0> : vector<2xi64>
    %g1 = llvm.getelementptr %g[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %g2 = llvm.getelementptr %g[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %g3 = llvm.getelementptr %g[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %x0r = llvm.call @load2(%g) : (!llvm.ptr) -> vector<4xi64>
    %x1 = llvm.call @load2(%g1) : (!llvm.ptr) -> vector<4xi64>
    %x2 = llvm.call @load2(%g2) : (!llvm.ptr) -> vector<4xi64>
    %x3 = llvm.call @load2(%g3) : (!llvm.ptr) -> vector<4xi64>
    %y4 = llvm.shufflevector %y, %zv [0, 1, 2, 3] : vector<2xi64>
    %x0 = llvm.xor %x0r, %y4 : vector<4xi64>
    %l0 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x0, %h0, %i00) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %l1 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x1, %h1, %i00) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %l2 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x2, %h2, %i00) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %l3 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x3, %h3, %i00) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %u0 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x0, %h0, %i11) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %u1 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x1, %h1, %i11) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %u2 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x2, %h2, %i11) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %u3 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x3, %h3, %i11) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %a0 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x0, %h0, %i01) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %a1 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x1, %h1, %i01) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %a2 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x2, %h2, %i01) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %a3 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x3, %h3, %i01) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %b0 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x0, %h0, %i10) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %b1 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x1, %h1, %i10) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %b2 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x2, %h2, %i10) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %b3 = llvm.call_intrinsic "llvm.x86.pclmulqdq.256"(%x3, %h3, %i10) : (vector<4xi64>, vector<4xi64>, i8) -> vector<4xi64>
    %lA = llvm.xor %l0, %l1 : vector<4xi64>
    %lB = llvm.xor %l2, %l3 : vector<4xi64>
    %lv = llvm.xor %lA, %lB : vector<4xi64>
    %uA = llvm.xor %u0, %u1 : vector<4xi64>
    %uB = llvm.xor %u2, %u3 : vector<4xi64>
    %uv = llvm.xor %uA, %uB : vector<4xi64>
    %mA = llvm.xor %a0, %a1 : vector<4xi64>
    %mB = llvm.xor %a2, %a3 : vector<4xi64>
    %mC = llvm.xor %b0, %b1 : vector<4xi64>
    %mD = llvm.xor %b2, %b3 : vector<4xi64>
    %mE = llvm.xor %mA, %mB : vector<4xi64>
    %mF = llvm.xor %mC, %mD : vector<4xi64>
    %mv = llvm.xor %mE, %mF : vector<4xi64>
    %lo = llvm.call @lanes(%lv) : (vector<4xi64>) -> vector<2xi64>
    %hi = llvm.call @lanes(%uv) : (vector<4xi64>) -> vector<2xi64>
    %mid = llvm.call @lanes(%mv) : (vector<4xi64>) -> vector<2xi64>
    %ny = llvm.call @gh_reduce_v(%lo, %mid, %hi) : (vector<2xi64>, vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    llvm.return %ny : vector<2xi64>
  }

  // Absorbs n8 groups of eight blocks at %p into y with VPCLMULQDQ.
  llvm.func internal @gh_groups_v(%ht: !llvm.ptr, %y0: i128, %p: !llvm.ptr, %n8: i64) -> i128 attributes {target_features = #llvm.target_features<["+pclmul", "+vpclmulqdq", "+avx2"]>} {
    %c0 = arith.constant 0 : i64
    %c128 = arith.constant 128 : i64
    %hs = llvm.call @gh_pairs(%ht) : (!llvm.ptr) -> !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %h0 = llvm.extractvalue %hs[0] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %h1 = llvm.extractvalue %hs[1] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %h2 = llvm.extractvalue %hs[2] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %h3 = llvm.extractvalue %hs[3] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %end = arith.muli %n8, %c128 : i64
    %y0v = llvm.bitcast %y0 : i128 to vector<2xi64>
    %yr = scf.for %off = %c0 to %end step %c128 iter_args(%y = %y0v) -> (vector<2xi64>) : i64 {
      %g = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ny = llvm.call @gh_group8(%h0, %h1, %h2, %h3, %y, %g) : (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<2xi64>, !llvm.ptr) -> vector<2xi64>
      scf.yield %ny : vector<2xi64>
    }
    %yi = llvm.bitcast %yr : vector<2xi64> to i128
    llvm.return %yi : i128
  }

  // Counter-mode keystream of counters ctr .. ctr + 7 (two blocks per
  // 256-bit register; %cb8 the nonce words in lanes 0-2 of both halves)
  // XORed into the 128 bytes at %src, stored at %dst.  Always inlined into
  // seal_groups, where nr is a constant and the round loop unrolls.
  llvm.func internal @ctr_group(%ks: !llvm.ptr, %cb8: vector<8xi32>, %ctr: i32, %src: !llvm.ptr, %dst: !llvm.ptr, %nr: i64) attributes {passthrough = ["alwaysinline"], target_features = #llvm.target_features<["+aes", "+vaes", "+avx2"]>} {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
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

  // Stitched sealing of n8 >= 1 groups of 128 bytes (VAES and VPCLMULQDQ):
  // one loop body encrypts group g (counters 2 + 8 g ..) and folds the
  // ciphertext of group g - 1 into y, so the carry-less multiplies and the
  // reduction fill the latency of the eight AES round chains instead of
  // running as a second pass (Gueron, "AES-GCM software performance on the
  // current high end CPUs as a performance baseline for CAESAR", 2013;
  // Linux arch/x86/crypto/aes-gcm-avx10-x86_64.S).  nr is static (10, 14)
  // so the rounds unroll into the same block as the GHASH work.
  func.func private @seal_groups(%ks: !llvm.ptr, %ht: !llvm.ptr, %nonce: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %n8: i64, %y0: i128, %nr: i64 {ring0.static}) -> i128 attributes {llvm.target_features = #llvm.target_features<["+aes", "+vaes", "+avx2", "+pclmul", "+vpclmulqdq"]>} {
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %two = arith.constant 2 : i32
    %eight = arith.constant 8 : i32
    %z = arith.constant dense<0> : vector<8xi32>
    %w0 = llvm.load %nonce {alignment = 1 : i64} : !llvm.ptr -> i32
    %n4 = llvm.getelementptr %nonce[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %n8p = llvm.getelementptr %nonce[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %w1 = llvm.load %n4 {alignment = 1 : i64} : !llvm.ptr -> i32
    %w2 = llvm.load %n8p {alignment = 1 : i64} : !llvm.ptr -> i32
    %i0 = arith.constant 0 : i32
    %i1 = arith.constant 1 : i32
    %i2 = arith.constant 2 : i32
    %i4 = arith.constant 4 : i32
    %i5 = arith.constant 5 : i32
    %i6 = arith.constant 6 : i32
    %v0 = llvm.insertelement %w0, %z[%i0 : i32] : vector<8xi32>
    %v1 = llvm.insertelement %w1, %v0[%i1 : i32] : vector<8xi32>
    %v2 = llvm.insertelement %w2, %v1[%i2 : i32] : vector<8xi32>
    %v4 = llvm.insertelement %w0, %v2[%i4 : i32] : vector<8xi32>
    %v5 = llvm.insertelement %w1, %v4[%i5 : i32] : vector<8xi32>
    %cb8 = llvm.insertelement %w2, %v5[%i6 : i32] : vector<8xi32>
    %hs = llvm.call @gh_pairs(%ht) : (!llvm.ptr) -> !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %h0 = llvm.extractvalue %hs[0] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %h1 = llvm.extractvalue %hs[1] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %h2 = llvm.extractvalue %hs[2] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    %h3 = llvm.extractvalue %hs[3] : !llvm.struct<(vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>)>
    llvm.call @ctr_group(%ks, %cb8, %two, %in, %out, %nr) : (!llvm.ptr, vector<8xi32>, i32, !llvm.ptr, !llvm.ptr, i64) -> ()
    %y0v = llvm.bitcast %y0 : i128 to vector<2xi64>
    %ctr1 = arith.addi %two, %eight : i32
    %end = arith.muli %n8, %c128 : i64
    %yl, %cl = scf.for %off = %c128 to %end step %c128 iter_args(%y = %y0v, %ctr = %ctr1) -> (vector<2xi64>, i32) : i64 {
      %src = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dst = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %prev = llvm.getelementptr %dst[-128] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @ctr_group(%ks, %cb8, %ctr, %src, %dst, %nr) : (!llvm.ptr, vector<8xi32>, i32, !llvm.ptr, !llvm.ptr, i64) -> ()
      %ny = llvm.call @gh_group8(%h0, %h1, %h2, %h3, %y, %prev) : (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<2xi64>, !llvm.ptr) -> vector<2xi64>
      %nc = arith.addi %ctr, %eight : i32
      scf.yield %ny, %nc : vector<2xi64>, i32
    }
    %lastp = arith.subi %end, %c128 : i64
    %lp = llvm.getelementptr %out[%lastp] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %yf = llvm.call @gh_group8(%h0, %h1, %h2, %h3, %yl, %lp) : (vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<4xi64>, vector<2xi64>, !llvm.ptr) -> vector<2xi64>
    %yi = llvm.bitcast %yf : vector<2xi64> to i128
    return %yi : i128
  }

  // Lane 0 XOR lane 1 of a 256-bit value.
  llvm.func internal @lanes(%v: vector<4xi64>) -> vector<2xi64> attributes {target_features = #llvm.target_features<["+avx2"]>} {
    %lo = llvm.shufflevector %v, %v [0, 1] : vector<4xi64>
    %hi = llvm.shufflevector %v, %v [2, 3] : vector<4xi64>
    %x = llvm.xor %lo, %hi : vector<2xi64>
    llvm.return %x : vector<2xi64>
  }

  // Absorbs data into the running value y, zero-padding the final partial
  // block.
  func.func private @gh_update(%ht: !llvm.ptr, %y0: i128, %data: !llvm.ptr, %len: i64) -> i128 attributes {llvm.target_features = #llvm.target_features<["+pclmul"]>} {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %hw = func.call @use_pclmul() : () -> i1
    %vec = func.call @use_vpclmul() : () -> i1
    %n8 = arith.shrui %len, %c7 : i64
    %y1 = scf.if %vec -> (i128) {
      %r = llvm.call @gh_groups_v(%ht, %y0, %data, %n8) : (!llvm.ptr, i128, !llvm.ptr, i64) -> i128
      scf.yield %r : i128
    } else {
      %end = arith.muli %n8, %c128 : i64
      %r = scf.for %off = %c0 to %end step %c128 iter_args(%y = %y0) -> (i128) : i64 {
        %g = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ny = func.call @gh_fold(%hw, %ht, %y, %g, %c8) : (i1, !llvm.ptr, i128, !llvm.ptr, i64) -> i128
        scf.yield %ny : i128
      }
      scf.yield %r : i128
    }
    // The remaining < 128 bytes: k full blocks plus a zero-padded partial
    // one, folded with one reduction.
    %done = arith.muli %n8, %c128 : i64
    %rest = arith.subi %len, %done : i64
    %some = arith.cmpi ne, %rest, %c0 : i64
    %y2 = scf.if %some -> (i128) {
      %one = arith.constant 1 : i32
      %tail = llvm.alloca %one x !llvm.array<128 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %src = llvm.getelementptr %data[%done] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %part = arith.andi %rest, %c15 : i64
      %haspart = arith.cmpi ne, %part, %c0 : i64
      %r = scf.if %haspart -> (i128) {
        %zb = arith.constant 0 : i8
        "llvm.intr.memset"(%tail, %zb, %c128) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
        "llvm.intr.memcpy"(%tail, %src, %rest) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %rp = arith.addi %rest, %c15 : i64
        %k = arith.shrui %rp, %c4 : i64
        %v = func.call @gh_fold(%hw, %ht, %y1, %tail, %k) : (i1, !llvm.ptr, i128, !llvm.ptr, i64) -> i128
        llvm.call @ct_wipe(%tail, %c128) : (!llvm.ptr, i64) -> ()
        scf.yield %v : i128
      } else {
        %k = arith.shrui %rest, %c4 : i64
        %v = func.call @gh_fold(%hw, %ht, %y1, %src, %k) : (i1, !llvm.ptr, i128, !llvm.ptr, i64) -> i128
        scf.yield %v : i128
      }
      scf.yield %r : i128
    } else {
      scf.yield %y1 : i128
    }
    return %y2 : i128
  }

  func.func @gcm_init(%ctx: !llvm.ptr, %key: !llvm.ptr, %klen: i64) -> i64 {
    %r = llvm.call @aes_key_init(%ctx, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %one = arith.constant 1 : i32
      %h = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %z = arith.constant 0 : i128
      llvm.store %z, %h {alignment = 16 : i64} : i128, !llvm.ptr
      llvm.call @aes_encrypt_block(%ctx, %h, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %ht = llvm.getelementptr %ctx[248] : (!llvm.ptr) -> !llvm.ptr, i8
      func.call @gh_key(%ht, %h) : (!llvm.ptr, !llvm.ptr) -> ()
      %c16 = arith.constant 16 : i64
      llvm.call @ct_wipe(%h, %c16) : (!llvm.ptr, i64) -> ()
    }
    return %r : i64
  }

  // GHASH(aad, ct, lengths) XOR the 16 bytes at %mask, stored to %tag
  // (%mask may equal %tag).
  func.func private @gcm_tag_with(%ctx: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %ct: !llvm.ptr, %clen: i64, %mask: !llvm.ptr, %tag: !llvm.ptr) {
    %z = arith.constant 0 : i128
    %ht = llvm.getelementptr %ctx[248] : (!llvm.ptr) -> !llvm.ptr, i8
    %y1 = func.call @gh_update(%ht, %z, %aad, %alen) : (!llvm.ptr, i128, !llvm.ptr, i64) -> i128
    %y2 = func.call @gh_update(%ht, %y1, %ct, %clen) : (!llvm.ptr, i128, !llvm.ptr, i64) -> i128
    func.call @gh_finish(%ctx, %y2, %alen, %clen, %mask, %tag) : (!llvm.ptr, i128, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // tag = (y2 + lengths)·H XOR the 16 bytes at %mask, y2 the GHASH state
  // after the AAD and the ciphertext.
  func.func private @gh_finish(%ctx: !llvm.ptr, %y2: i128, %alen: i64, %clen: i64, %mask: !llvm.ptr, %tag: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %s64 = arith.constant 64 : i128
    %ht = llvm.getelementptr %ctx[248] : (!llvm.ptr) -> !llvm.ptr, i8
    %hw = func.call @use_pclmul() : () -> i1
    %abits = arith.shli %alen, %c3 : i64
    %cbits = arith.shli %clen, %c3 : i64
    %aw = arith.extui %abits : i64 to i128
    %as = arith.shli %aw, %s64 : i128
    %cw = arith.extui %cbits : i64 to i128
    %lens = arith.ori %as, %cw : i128
    %y3 = arith.xori %y2, %lens : i128
    %h1p = llvm.getelementptr %ht[7] : (!llvm.ptr) -> !llvm.ptr, i128
    %h1 = llvm.load %h1p {alignment = 1 : i64} : !llvm.ptr -> i128
    %s = func.call @gh_mul(%hw, %y3, %h1) : (i1, i128, i128) -> i128
    %sb = llvm.intr.bswap(%s) : (i128) -> i128
    %m = llvm.load %mask {alignment = 1 : i64} : !llvm.ptr -> i128
    %t = arith.xori %sb, %m : i128
    llvm.store %t, %tag {alignment = 1 : i64} : i128, !llvm.ptr
    return
  }

  // tag = GHASH(aad, ct, lengths) XOR E(J0).
  func.func private @gcm_tag(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %ct: !llvm.ptr, %clen: i64, %tag: !llvm.ptr) {
    %one = arith.constant 1 : i32
    %j0 = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    "llvm.intr.memcpy"(%j0, %nonce, %c12) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ctrp = llvm.getelementptr %j0[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %be1 = arith.constant 16777216 : i32
    llvm.store %be1, %ctrp {alignment = 4 : i64} : i32, !llvm.ptr
    llvm.call @aes_encrypt_block(%ctx, %j0, %j0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @gcm_tag_with(%ctx, %aad, %alen, %ct, %clen, %j0, %tag) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%j0, %c16) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @gcm_seal(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i32 {
    // At most 2^32 - 2 counter blocks per nonce.
    %max = arith.constant 68719476704 : i64
    %ok = arith.cmpi ule, %len, %max : i64
    %r = scf.if %ok -> (i32) {
      %tag = llvm.getelementptr %out[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %st = func.call @use_stitched(%ctx, %len) : (!llvm.ptr, i64) -> i1
      scf.if %st {
        func.call @seal_stitched(%ctx, %nonce, %aad, %alen, %in, %len, %out, %tag) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
      } else {
        %two = arith.constant 2 : i32
        func.call @aes_ctr32_xor(%ctx, %nonce, %two, %in, %out, %len) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @gcm_tag(%ctx, %nonce, %aad, %alen, %out, %len, %tag) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
      }
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    } else {
      %m1 = arith.constant -1 : i32
      scf.yield %m1 : i32
    }
    return %r : i32
  }

  // The stitched path: VAES, VPCLMULQDQ and AVX2, at least one 128-byte
  // group, and AES-128 or AES-256 (nr 10 or 14).
  func.func private @use_stitched(%ctx: !llvm.ptr, %len: i64) -> i1 {
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c128 = arith.constant 128 : i64
    %va = layout.constant @CPUF_VAES
    %vec = func.call @use_vpclmul() : () -> i1
    %f = func.call @cpu_features() : () -> i64
    %fv = arith.andi %f, %va : i64
    %c0 = arith.constant 0 : i64
    %vaes = arith.cmpi ne, %fv, %c0 : i64
    %big = arith.cmpi uge, %len, %c128 : i64
    %np = llvm.getelementptr %ctx[30] : (!llvm.ptr) -> !llvm.ptr, i64
    %nr = llvm.load %np {alignment = 8 : i64} : !llvm.ptr -> i64
    %n10 = arith.cmpi eq, %nr, %c10 : i64
    %n14 = arith.cmpi eq, %nr, %c14 : i64
    %nok = arith.ori %n10, %n14 : i1
    %a = arith.andi %vec, %vaes : i1
    %b = arith.andi %big, %nok : i1
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // gcm_seal of len >= 128 bytes on the stitched path: GHASH of the AAD,
  // the 128-byte groups through seal_groups, the tail through
  // aes_ctr32_xor and gh_update, then the tag.
  func.func private @seal_stitched(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr, %tag: !llvm.ptr) {
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %z = arith.constant 0 : i128
    %ht = llvm.getelementptr %ctx[248] : (!llvm.ptr) -> !llvm.ptr, i8
    %y1 = func.call @gh_update(%ht, %z, %aad, %alen) : (!llvm.ptr, i128, !llvm.ptr, i64) -> i128
    %n8 = arith.shrui %len, %c7 : i64
    %np = llvm.getelementptr %ctx[30] : (!llvm.ptr) -> !llvm.ptr, i64
    %nr = llvm.load %np {alignment = 8 : i64} : !llvm.ptr -> i64
    %is10 = arith.cmpi eq, %nr, %c10 : i64
    %y2 = scf.if %is10 -> (i128) {
      %v = func.call @seal_groups(%ctx, %ht, %nonce, %in, %out, %n8, %y1, %c10) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i128, i64) -> i128
      scf.yield %v : i128
    } else {
      %v = func.call @seal_groups(%ctx, %ht, %nonce, %in, %out, %n8, %y1, %c14) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i128, i64) -> i128
      scf.yield %v : i128
    }
    %full = arith.shli %n8, %c7 : i64
    %rest = arith.subi %len, %full : i64
    %n8w = arith.trunci %n8 : i64 to i32
    %c3i = arith.constant 3 : i32
    %blocks = arith.shli %n8w, %c3i : i32
    %two = arith.constant 2 : i32
    %ctr = arith.addi %blocks, %two : i32
    %src = llvm.getelementptr %in[%full] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dst = llvm.getelementptr %out[%full] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @aes_ctr32_xor(%ctx, %nonce, %ctr, %src, %dst, %rest) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64) -> ()
    %y3 = func.call @gh_update(%ht, %y2, %dst, %rest) : (!llvm.ptr, i128, !llvm.ptr, i64) -> i128
    %one = arith.constant 1 : i32
    %j0 = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    "llvm.intr.memcpy"(%j0, %nonce, %c12) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ctrp = llvm.getelementptr %j0[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %be1 = arith.constant 16777216 : i32
    llvm.store %be1, %ctrp {alignment = 4 : i64} : i32, !llvm.ptr
    llvm.call @aes_encrypt_block(%ctx, %j0, %j0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @gh_finish(%ctx, %y3, %alen, %len, %j0, %tag) : (!llvm.ptr, i128, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%j0, %c16) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @gcm_open(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i32 {
    %c16 = arith.constant 16 : i64
    %max = arith.constant 68719476720 : i64
    %m1 = arith.constant -1 : i32
    %big = arith.cmpi uge, %len, %c16 : i64
    %small = arith.cmpi ule, %len, %max : i64
    %valid = arith.andi %big, %small : i1
    %r = scf.if %valid -> (i32) {
      %one = arith.constant 1 : i32
      %t = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %clen = arith.subi %len, %c16 : i64
      func.call @gcm_tag(%ctx, %nonce, %aad, %alen, %in, %clen, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
      %rt = llvm.getelementptr %in[%clen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eq = llvm.call @ct_memeq(%t, %rt, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @ct_wipe(%t, %c16) : (!llvm.ptr, i64) -> ()
      %c1 = arith.constant 1 : i64
      %auth = arith.cmpi eq, %eq, %c1 : i64
      %rr = scf.if %auth -> (i32) {
        %two = arith.constant 2 : i32
        func.call @aes_ctr32_xor(%ctx, %nonce, %two, %in, %out, %clen) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64) -> ()
        %z = arith.constant 0 : i32
        scf.yield %z : i32
      } else {
        scf.yield %m1 : i32
      }
      scf.yield %rr : i32
    } else {
      scf.yield %m1 : i32
    }
    return %r : i32
  }

  //===-- multi-buffer sealing and opening ------------------------------===//

  // Bytes of job j's data: len (seal) or len - 16 (open: in holds the tag).
  func.func private @mb_dlen(%jp: !llvm.ptr, %open: i1) -> i64 {
    %c16 = arith.constant 16 : i64
    %len = layout.load %jp, @aead_job::@len : !llvm.ptr -> i64
    %dl = arith.subi %len, %c16 : i64
    %r = arith.select %open, %dl, %len : i64
    return %r : i64
  }

  // Lane state (four lanes, i64 arrays of 4): job index (-1 idle) and
  // stream block s: s = 0 is J0 (counter 1), s >= 1 data block s - 1
  // (counter s + 1).  Returns the next job index after claiming one for a
  // lane.  Sealing skips records too long for the counter space (result
  // -1) and starts at J0; opening skips jobs whose tag was rejected
  // (@status != 0) and starts at the first data block (E(J0) was used by
  // the tag check).
  func.func private @mb_claim(%jobs: !llvm.ptr, %next: i64, %hi: i64, %lj: !llvm.ptr, %ls: !llvm.ptr, %lane: i64, %res: !llvm.ptr, %open: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %max = arith.constant 68719476704 : i64
    %jsz = layout.size @aead_job
    %r:2 = scf.while (%n = %next) : (i64) -> (i64, i64) {
      %more = arith.cmpi ult, %n, %hi : i64
      %pick = scf.if %more -> (i1) {
        %o = arith.muli %n, %jsz : i64
        %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %len = layout.load %j, @aead_job::@len : !llvm.ptr -> i64
        %st = layout.load %j, @aead_job::@status : !llvm.ptr -> i64
        %fits = arith.cmpi ule, %len, %max : i64
        %auth = arith.cmpi eq, %st, %c0 : i64
        %ok0 = arith.select %open, %auth, %fits : i1
        %dl = func.call @mb_dlen(%j, %open) : (!llvm.ptr, i1) -> i64
        %lim = layout.constant @GCM_MB_MAX
        %short = arith.cmpi ult, %dl, %lim : i64
        %ok = arith.andi %ok0, %short : i1
        %t = arith.constant true
        %bad0 = arith.xori %ok0, %t : i1
        %sealbad = arith.xori %open, %t : i1
        %mark = arith.andi %bad0, %sealbad : i1
        scf.if %mark {
          llvm.store %m1, %res {alignment = 8 : i64} : i64, !llvm.ptr
        }
        // Continue past a skipped job (or a long one, done on its own);
        // stop at a good one.
        %bad = arith.xori %ok, %t : i1
        scf.yield %bad : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %n1 = arith.addi %n, %c1 : i64
      %nn = arith.select %pick, %n1, %n : i64
      %got = arith.select %more, %n, %m1 : i64
      scf.condition(%pick) %nn, %got : i64, i64
    } do {
    ^bb0(%a: i64, %b: i64):
      scf.yield %a : i64
    }
    %lp = llvm.getelementptr %lj[%lane] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %sp = llvm.getelementptr %ls[%lane] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %s0 = arith.extui %open : i1 to i64
    llvm.store %r#1, %lp {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %s0, %sp {alignment = 8 : i64} : i64, !llvm.ptr
    %has = arith.cmpi sge, %r#1, %c0 : i64
    %after = arith.addi %r#1, %c1 : i64
    %nx = arith.select %has, %after, %r#0 : i64
    return %nx : i64
  }

  // Writes the counter block for stream block s of job j (J0 for s = 0)
  // to %cb; zero when the lane is idle.
  func.func private @mb_counter(%jobs: !llvm.ptr, %j: i64, %s: i64, %cb: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %z = arith.constant 0 : i128
    %jsz = layout.size @aead_job
    %idle = arith.cmpi slt, %j, %c0 : i64
    scf.if %idle {
      llvm.store %z, %cb {alignment = 1 : i64} : i128, !llvm.ptr
    } else {
      %o = arith.muli %j, %jsz : i64
      %jp = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %nonce = layout.addr %jp, @aead_job::@nonce : !llvm.ptr
      "llvm.intr.memcpy"(%cb, %nonce, %c12) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %one = arith.constant 1 : i64
      %ctr = arith.addi %s, %one : i64
      %c32 = arith.trunci %ctr : i64 to i32
      %be = llvm.intr.bswap(%c32) : (i32) -> i32
      %cp = llvm.getelementptr %cb[12] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %be, %cp {alignment = 1 : i64} : i32, !llvm.ptr
    }
    return
  }

  // Applies the keystream block %ks to stream block s of job j: J0's goes
  // to the tag slot out[len, len + 16) (sealing only), block s >= 1 XORs
  // data bytes [16 (s - 1), min(dlen, 16 s)) from in to out.  Returns
  // true when the job's stream is complete after this block.
  func.func private @mb_apply(%jobs: !llvm.ptr, %j: i64, %s: i64, %ks: !llvm.ptr, %open: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %jsz = layout.size @aead_job
    %o = arith.muli %j, %jsz : i64
    %jp = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %len = func.call @mb_dlen(%jp, %open) : (!llvm.ptr, i1) -> i64
    %in = layout.load %jp, @aead_job::@in : !llvm.ptr -> !llvm.ptr
    %out = layout.load %jp, @aead_job::@out : !llvm.ptr -> !llvm.ptr
    %isj0 = arith.cmpi eq, %s, %c0 : i64
    %start = arith.muli %s, %c16 : i64
    %dstart = arith.subi %start, %c16 : i64
    scf.if %isj0 {
      %tp = llvm.getelementptr %out[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%tp, %ks, %c16) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      %left = arith.subi %len, %dstart : i64
      %n = arith.minui %left, %c16 : i64
      %full = arith.cmpi eq, %n, %c16 : i64
      %sp = llvm.getelementptr %in[%dstart] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dp = llvm.getelementptr %out[%dstart] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %full {
        %x = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> i128
        %k = llvm.load %ks {alignment = 1 : i64} : !llvm.ptr -> i128
        %y = arith.xori %x, %k : i128
        llvm.store %y, %dp {alignment = 1 : i64} : i128, !llvm.ptr
      } else {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %bi = llvm.getelementptr %sp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bk = llvm.getelementptr %ks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bo = llvm.getelementptr %dp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %vi = llvm.load %bi : !llvm.ptr -> i8
          %vk = llvm.load %bk : !llvm.ptr -> i8
          %vo = arith.xori %vi, %vk : i8
          llvm.store %vo, %bo : i8, !llvm.ptr
        }
      }
    }
    // Complete when the next data block would start at or past len.
    %nextstart = arith.addi %dstart, %c16 : i64
    %end0 = arith.cmpi sge, %nextstart, %len : i64
    %endj0 = arith.cmpi eq, %len, %c0 : i64
    %done = arith.select %isj0, %endj0, %end0 : i1
    return %done : i1
  }

  // Counter mode over jobs [lo, hi), four lanes interleaved per
  // eight-block AES step (sealing from J0, opening from the first data
  // block of the authentic jobs).  *res = -1 when sealing skipped a
  // record too long for the counter space.
  func.func private @mb_ctr(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %lo: i64, %hi: i64, %res: !llvm.ptr, %open: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %false = arith.constant false
    %lj = llvm.alloca %c4 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ls = llvm.alloca %c4 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb = llvm.alloca %c128 x i8 {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %kb = llvm.alloca %c128 x i8 {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %next = scf.for %l = %c0 to %c4 step %c1 iter_args(%n = %lo) -> (i64) : i64 {
      %nn = func.call @mb_claim(%jobs, %n, %hi, %lj, %ls, %l, %res, %open) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i1) -> i64
      scf.yield %nn : i64
    }
    // While a lane is busy, one eight-block AES step.
    %fin = scf.while (%n = %next) : (i64) -> i64 {
      %busy = scf.for %l = %c0 to %c4 step %c1 iter_args(%b = %false) -> (i1) : i64 {
        %lp = llvm.getelementptr %lj[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %j = llvm.load %lp {alignment = 8 : i64} : !llvm.ptr -> i64
        %act = arith.cmpi sge, %j, %c0 : i64
        %bb = arith.ori %b, %act : i1
        scf.yield %bb : i1
      }
      scf.condition(%busy) %n : i64
    } do {
    ^bb0(%n: i64):
      scf.for %l = %c0 to %c4 step %c1 : i64 {
        %lp = llvm.getelementptr %lj[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %sp = llvm.getelementptr %ls[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %j = llvm.load %lp {alignment = 8 : i64} : !llvm.ptr -> i64
        %s = llvm.load %sp {alignment = 8 : i64} : !llvm.ptr -> i64
        %o = arith.muli %l, %c32 : i64
        %b0 = llvm.getelementptr %cb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b1 = llvm.getelementptr %b0[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %s1 = arith.addi %s, %c1 : i64
        func.call @mb_counter(%jobs, %j, %s, %b0) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
        func.call @mb_counter(%jobs, %j, %s1, %b1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      }
      func.call @aes_encrypt8(%ctx, %cb, %kb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %nn = scf.for %l = %c0 to %c4 step %c1 iter_args(%nx = %n) -> (i64) : i64 {
        %lp = llvm.getelementptr %lj[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %sp = llvm.getelementptr %ls[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %j = llvm.load %lp {alignment = 8 : i64} : !llvm.ptr -> i64
        %s = llvm.load %sp {alignment = 8 : i64} : !llvm.ptr -> i64
        %act = arith.cmpi sge, %j, %c0 : i64
        %r = scf.if %act -> (i64) {
          %o = arith.muli %l, %c32 : i64
          %k0 = llvm.getelementptr %kb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %k1 = llvm.getelementptr %k0[16] : (!llvm.ptr) -> !llvm.ptr, i8
          %d0 = func.call @mb_apply(%jobs, %j, %s, %k0, %open) : (!llvm.ptr, i64, i64, !llvm.ptr, i1) -> i1
          %d1 = scf.if %d0 -> (i1) {
            %t = arith.constant true
            scf.yield %t : i1
          } else {
            %s1 = arith.addi %s, %c1 : i64
            %d = func.call @mb_apply(%jobs, %j, %s1, %k1, %open) : (!llvm.ptr, i64, i64, !llvm.ptr, i1) -> i1
            scf.yield %d : i1
          }
          %nx2 = scf.if %d1 -> (i64) {
            %c = func.call @mb_claim(%jobs, %nx, %hi, %lj, %ls, %l, %res, %open) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i1) -> i64
            scf.yield %c : i64
          } else {
            %s2 = arith.addi %s, %c2 : i64
            llvm.store %s2, %sp {alignment = 8 : i64} : i64, !llvm.ptr
            scf.yield %nx : i64
          }
          scf.yield %nx2 : i64
        } else {
          scf.yield %nx : i64
        }
        scf.yield %r : i64
      }
      scf.yield %nn : i64
    }
    llvm.call @ct_wipe(%kb, %c128) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @gcm_seal_batch(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %jsz = layout.size @aead_job
    %res = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %c0, %res {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @mb_ctr(%ctx, %jobs, %lo, %hi, %res, %false) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> ()
    // GHASH per record; E(J0) waits in the tag slot.
    %max = arith.constant 68719476704 : i64
    scf.for %i = %lo to %hi step %c1 : i64 {
      %o = arith.muli %i, %jsz : i64
      %jp = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %len = layout.load %jp, @aead_job::@len : !llvm.ptr -> i64
      %ok = arith.cmpi ule, %len, %max : i64
      %lim = layout.constant @GCM_MB_MAX
      %long = arith.cmpi uge, %len, %lim : i64
      %aad = layout.load %jp, @aead_job::@aad : !llvm.ptr -> !llvm.ptr
      %al = layout.load %jp, @aead_job::@aad_len : !llvm.ptr -> i64
      %out = layout.load %jp, @aead_job::@out : !llvm.ptr -> !llvm.ptr
      scf.if %ok {
        scf.if %long {
          // A long record fills the AES pipeline on its own.
          %in = layout.load %jp, @aead_job::@in : !llvm.ptr -> !llvm.ptr
          %nonce = layout.addr %jp, @aead_job::@nonce : !llvm.ptr
          %x = func.call @gcm_seal(%ctx, %nonce, %aad, %al, %in, %len, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
        } else {
          %tag = llvm.getelementptr %out[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @gcm_tag_with(%ctx, %aad, %al, %out, %len, %tag, %tag) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }
    %r = llvm.load %res {alignment = 8 : i64} : !llvm.ptr -> i64
    return %r : i64
  }

  // Opening: the tags of the batch are checked first, E(J0) of up to
  // eight jobs per eight-block AES step, each GHASH compared in constant
  // time with the received tag (@status 0 or -1); then counter mode runs
  // multi-buffer over the authentic jobs only, so a rejected job's output
  // is never written.
  func.func @gcm_open_batch(%ctx: !llvm.ptr, %jobs: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %min = arith.constant 16 : i64
    %max = arith.constant 68719476720 : i64
    %jsz = layout.size @aead_job
    %res = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cb = llvm.alloca %c128 x i8 {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %kb = llvm.alloca %c128 x i8 {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %t = llvm.alloca %c16 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    scf.for %g = %lo to %hi step %c8 : i64 {
      %ge0 = arith.addi %g, %c8 : i64
      %ge = arith.minui %ge0, %hi : i64
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        %i = arith.addi %g, %k : i64
        %in = arith.cmpi ult, %i, %ge : i64
        %jx = arith.select %in, %i, %m1 : i64
        %o = arith.muli %k, %c16 : i64
        %b = llvm.getelementptr %cb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @mb_counter(%jobs, %jx, %c0, %b) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      }
      func.call @aes_encrypt8(%ctx, %cb, %kb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      scf.for %i = %g to %ge step %c1 : i64 {
        %o = arith.muli %i, %jsz : i64
        %jp = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %len = layout.load %jp, @aead_job::@len : !llvm.ptr -> i64
        %big = arith.cmpi uge, %len, %min : i64
        %small = arith.cmpi ule, %len, %max : i64
        %valid = arith.andi %big, %small : i1
        %st = scf.if %valid -> (i64) {
          %k = arith.subi %i, %g : i64
          %ko = arith.muli %k, %c16 : i64
          %mask = llvm.getelementptr %kb[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %aad = layout.load %jp, @aead_job::@aad : !llvm.ptr -> !llvm.ptr
          %al = layout.load %jp, @aead_job::@aad_len : !llvm.ptr -> i64
          %src = layout.load %jp, @aead_job::@in : !llvm.ptr -> !llvm.ptr
          %clen = arith.subi %len, %c16 : i64
          func.call @gcm_tag_with(%ctx, %aad, %al, %src, %clen, %mask, %t) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
          %rt = llvm.getelementptr %src[%clen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %eq = llvm.call @ct_memeq(%t, %rt, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %auth = arith.cmpi eq, %eq, %c1 : i64
          %v = arith.select %auth, %c0, %m1 : i64
          scf.yield %v : i64
        } else {
          scf.yield %m1 : i64
        }
        layout.store %st, %jp, @aead_job::@status : i64, !llvm.ptr
      }
    }
    llvm.call @ct_wipe(%kb, %c128) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%t, %c16) : (!llvm.ptr, i64) -> ()
    func.call @mb_ctr(%ctx, %jobs, %lo, %hi, %res, %true) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i1) -> ()
    // Long authentic records: counter mode on their own.
    %lim = layout.constant @GCM_MB_MAX
    scf.for %i = %lo to %hi step %c1 : i64 {
      %o = arith.muli %i, %jsz : i64
      %jp = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %st = layout.load %jp, @aead_job::@status : !llvm.ptr -> i64
      %auth = arith.cmpi eq, %st, %c0 : i64
      %dl = func.call @mb_dlen(%jp, %true) : (!llvm.ptr, i1) -> i64
      %long = arith.cmpi uge, %dl, %lim : i64
      %go = arith.andi %auth, %long : i1
      scf.if %go {
        %two = arith.constant 2 : i32
        %nonce = layout.addr %jp, @aead_job::@nonce : !llvm.ptr
        %in = layout.load %jp, @aead_job::@in : !llvm.ptr -> !llvm.ptr
        %out = layout.load %jp, @aead_job::@out : !llvm.ptr -> !llvm.ptr
        func.call @aes_ctr32_xor(%ctx, %nonce, %two, %in, %out, %dl) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    %r = scf.for %i = %lo to %hi step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %jsz : i64
      %jp = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %st = layout.load %jp, @aead_job::@status : !llvm.ptr -> i64
      %bad = arith.cmpi ne, %st, %c0 : i64
      %a2 = arith.select %bad, %m1, %acc : i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }
}
