// AES-GCM-SIV nonce-misuse-resistant AEAD (RFC 8452) with a PCLMULQDQ
// POLYVAL core (on a CPU without PCLMULQDQ the 64 x 64 products come from
// the constant-time clmul64_ct of crypto/clmul.mlir).
//
// POLYVAL (RFC 8452 §3) works in GF(2^128) modulo
// P(x) = x^128 + x^127 + x^126 + x^121 + 1 with the product
// dot(a, b) = a·b·x^-128.  Blocks are kept in POLYVAL's own little-endian
// convention: a 16-byte block loaded little-endian into an i128 has bit i
// = coefficient of x^i, so no byte or bit reflection is needed (contrast
// crypto/gcm.mlir's GHASH).  Four PCLMULQDQ give the 256-bit product
// hi·x^128 + lo; the Montgomery reduction of Gueron & Lindell ("GCM-SIV:
// Full Nonce Misuse-Resistant Authenticated Encryption at Under One Cycle
// per Byte", CCS 2015, §4; RFC 8452 Appendix A) multiplies by x^-128 in
// two 64-bit folds: since P ≡ 1 (mod x^64), adding lo[63:0]·P clears the
// low word, and dividing by x^64 turns that into
//     L' = swap64(L) XOR clmul(L[63:0], 0xC200000000000000),
// where 0xC2.. is (x^121 + x^126 + x^127) / x^64.  Two folds then
// dot = hi XOR L''.
//
// Aggregated reduction: since the reduction is linear, eight blocks are
// folded per reduction,
//     S' = (S + X1)·H_8 + X2·H_7 + ... + X8·H_1,  H_k = dot-power H^k·x^-128(k-1),
// with the unreduced products XOR-accumulated.  Cost: 4 PCLMULQDQ per
// block plus one reduction (2 PCLMULQDQ) per 8 blocks; O(n) time, O(1)
// space; no secret-dependent branches or table lookups.
//
// AEAD (RFC 8452 §4-5): per call, the per-nonce message-authentication key
// (16 B) and message-encryption key (16 or 32 B) are the first halves of
// AES_K(LE32(i) || nonce), i = 0..3 (AES-128) or 0..5 (AES-256).  The tag
// is AES_Ke((POLYVAL(Ka, pad(aad) || pad(pt) || LE64(8·alen) || LE64(8·len))
// XOR nonce) with bit 127 cleared); the plaintext is encrypted in counter
// mode from the tag with bit 127 set, the low 32 bits a little-endian
// counter wrapping at 2^32.  Derived keys and the H power table live on
// the stack and are wiped before return.
//
// Parallel sealing and opening (parallel audit A10): inputs longer than
// GCMSIV_CHUNK = 128 KiB (the audit's threshold for a unit worth a task:
// at about 1-2 GB/s per core a chunk is 60-130 us of POLYVAL or CTR,
// against a few us of spawn and steal; inputs past 64 chunks use 1/64 of
// the length) are cut into chunks run as work.parallel_for with grain 1;
// lazy splitting runs them inline on one CPU or a crowded deque, and an
// input of one chunk is exactly the serial computation.  POLYVAL is
// linear: chunk c is absorbed from state 0 (chunk 0 from the AAD's state)
// into y_c and advanced past the n_c blocks after it with one product by
// the dot-power D_(n_c) = H^n_c x^(-128(n_c - 1)) (binary exponentiation,
// O(log n_c)), and the XOR of the contributions in chunk order is the
// serial state, bit for bit (the aggregated reduction above is the same
// identity per 8 blocks).  CTR: chunk c starts at counter + 16 c / chunk
// blocks (mod 2^32).  Open decrypts in parallel first, then authenticates
// in parallel.  gcmsiv_seal_chunked(..., chunk) takes the chunk size
// explicitly; test_gcmsiv_parallel compares the default with a single
// chunk (the serial computation) on random inputs up to 4 MiB and the RFC
// 8452 vectors, and times both: on a host loaded to a load average of
// 84-130 (4 vCPUs often descheduled), 4 MiB in 60.9 / 31.2 / 11.6 ms as
// one chunk against 79.4 / 64.1 / 10.5 ms chunked (docs/SPEC.md §19.6).
//
// Context (GCMSIV_CTX_BYTES = 248, guest/layout/gcmsiv.mlir): the expanded
// key-generating key (aes.mlir key object; its Nr field selects AES-128 or
// AES-256 for the derived encryption key).
//   gcmsiv_init(ctx, key, klen) -> i64
//       0, or -1 when klen is not 16 or 32
//   gcmsiv_seal(ctx, nonce12, aad, alen, in, len, out) -> i64
//       out = ciphertext (len bytes) || tag (16 bytes); 0, or -1 when len
//       or alen exceeds 2^36 bytes.  in and out may alias (in == out).
//   gcmsiv_seal_chunked(ctx, nonce12, aad, alen, in, len, out, chunk)
//       the same with a parallel chunk of `chunk` bytes (a multiple of 16)
//   gcmsiv_open(ctx, nonce12, aad, alen, in, len, out) -> i64
//       in = ciphertext || tag, len includes the tag; 0 = authentic (out
//       holds len - 16 bytes), -1 = rejected (len < 16, length limits, or
//       tag mismatch).  GCM-SIV authenticates the plaintext, so it is
//       decrypted into out first; on a tag mismatch out[0, len - 16) is
//       zeroised with ct_wipe before returning, so no unauthenticated
//       plaintext is released (with in == out the ciphertext is lost).  The
//       tag compare is constant time.  in and out may alias (in == out).
module {
  llvm.func @aes_key_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @aes_encrypt_block(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @clmul64_ct(i64, i64) -> i128
  func.func private @cpu_features() -> i64

  // Carry-less partial products of a·b (64-bit halves a1:a0, b1:b0): one
  // 64 x 64 product a_i·b_j with PCLMULQDQ (imm selects the halves), or
  // with clmul64_ct (crypto/clmul.mlir) on a CPU without it.
  llvm.func internal @pv_clmul(%a: i128, %b: i128, %ia: i64, %ib: i64) -> i128 attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %f = func.call @cpu_features() : () -> i64
    %bit = layout.constant @CPUF_PCLMUL
    %m = arith.andi %f, %bit : i64
    %c0 = arith.constant 0 : i64
    %hw = arith.cmpi ne, %m, %c0 : i64
    %r = scf.if %hw -> (i128) {
      %va = llvm.bitcast %a : i128 to vector<2xi64>
      %vb = llvm.bitcast %b : i128 to vector<2xi64>
      %c4 = arith.constant 4 : i64
      %ibs = arith.shli %ib, %c4 : i64
      %imm = arith.ori %ia, %ibs : i64
      // The immediate must be a constant: one call per combination.
      %i00 = llvm.mlir.constant(0 : i8) : i8
      %i01 = llvm.mlir.constant(1 : i8) : i8
      %i10 = llvm.mlir.constant(16 : i8) : i8
      %i11 = llvm.mlir.constant(17 : i8) : i8
      %p00 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%va, %vb, %i00) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
      %p01 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%va, %vb, %i01) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
      %p10 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%va, %vb, %i10) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
      %p11 = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%va, %vb, %i11) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
      %c1 = arith.constant 1 : i64
      %c16 = arith.constant 16 : i64
      %c17 = arith.constant 17 : i64
      %is01 = arith.cmpi eq, %imm, %c1 : i64
      %is10 = arith.cmpi eq, %imm, %c16 : i64
      %is11 = arith.cmpi eq, %imm, %c17 : i64
      %s1 = llvm.select %is01, %p01, %p00 : i1, vector<2xi64>
      %s2 = llvm.select %is10, %p10, %s1 : i1, vector<2xi64>
      %s3 = llvm.select %is11, %p11, %s2 : i1, vector<2xi64>
      %w = llvm.bitcast %s3 : vector<2xi64> to i128
      scf.yield %w : i128
    } else {
      %s64 = arith.constant 64 : i128
      %c64 = arith.constant 64 : i64
      %sa = arith.muli %ia, %c64 : i64
      %sb = arith.muli %ib, %c64 : i64
      %saw = arith.extui %sa : i64 to i128
      %sbw = arith.extui %sb : i64 to i128
      %ah = arith.shrui %a, %saw : i128
      %bh = arith.shrui %b, %sbw : i128
      %x = arith.trunci %ah : i128 to i64
      %y = arith.trunci %bh : i128 to i64
      %w = func.call @clmul64_ct(%x, %y) : (i64, i64) -> i128
      scf.yield %w : i128
    }
    llvm.return %r : i128
  }
  llvm.func internal @pv_clmul_lo(%a: i128, %b: i128) -> i128 attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %c0 = arith.constant 0 : i64
    %r = llvm.call @pv_clmul(%a, %b, %c0, %c0) : (i128, i128, i64, i64) -> i128
    llvm.return %r : i128
  }
  llvm.func internal @pv_clmul_mid(%a: i128, %b: i128) -> i128 attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p01 = llvm.call @pv_clmul(%a, %b, %c1, %c0) : (i128, i128, i64, i64) -> i128
    %p10 = llvm.call @pv_clmul(%a, %b, %c0, %c1) : (i128, i128, i64, i64) -> i128
    %r = arith.xori %p01, %p10 : i128
    llvm.return %r : i128
  }
  llvm.func internal @pv_clmul_hi(%a: i128, %b: i128) -> i128 attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %c1 = arith.constant 1 : i64
    %r = llvm.call @pv_clmul(%a, %b, %c1, %c1) : (i128, i128, i64, i64) -> i128
    llvm.return %r : i128
  }

  // One Montgomery fold: L·x^-64 mod P on the low 128 bits,
  // swap64(L) XOR clmul(L[63:0], 0xC200000000000000).
  llvm.func internal @pv_fold(%l: i128) -> i128 attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %poly = arith.constant 0xC200000000000000 : i128
    %c0 = arith.constant 0 : i64
    %pw = llvm.call @pv_clmul(%l, %poly, %c0, %c0) : (i128, i128, i64, i64) -> i128
    %s64 = arith.constant 64 : i128
    %sw = llvm.intr.fshl(%l, %l, %s64) : (i128, i128, i128) -> i128
    %r = arith.xori %sw, %pw : i128
    llvm.return %r : i128
  }

  // (hi·x^128 + mid·x^64 + lo)·x^-128 mod P.
  llvm.func internal @pv_reduce(%lo: i128, %mid: i128, %hi: i128) -> i128 attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %s64 = arith.constant 64 : i128
    %ml = arith.shli %mid, %s64 : i128
    %mh = arith.shrui %mid, %s64 : i128
    %l = arith.xori %lo, %ml : i128
    %h = arith.xori %hi, %mh : i128
    %l1 = llvm.call @pv_fold(%l) : (i128) -> i128
    %l2 = llvm.call @pv_fold(%l1) : (i128) -> i128
    %r = arith.xori %h, %l2 : i128
    llvm.return %r : i128
  }

  // dot(a, b) = a·b·x^-128.
  llvm.func internal @pv_mul(%a: i128, %b: i128) -> i128 attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %lo = llvm.call @pv_clmul_lo(%a, %b) : (i128, i128) -> i128
    %mid = llvm.call @pv_clmul_mid(%a, %b) : (i128, i128) -> i128
    %hi = llvm.call @pv_clmul_hi(%a, %b) : (i128, i128) -> i128
    %r = llvm.call @pv_reduce(%lo, %mid, %hi) : (i128, i128, i128) -> i128
    llvm.return %r : i128
  }

  // ht[k-1] = H_k, the k-th dot-power of h, for k = 1..8 (128 B).
  llvm.func internal @pv_key(%ht: !llvm.ptr, %h: i128) attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    llvm.store %h, %ht {alignment = 16 : i64} : i128, !llvm.ptr
    %last = scf.for %k = %c1 to %c8 step %c1 iter_args(%p = %h) -> (i128) : i64 {
      %n = llvm.call @pv_mul(%p, %h) : (i128, i128) -> i128
      %dst = llvm.getelementptr %ht[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i128
      llvm.store %n, %dst {alignment = 16 : i64} : i128, !llvm.ptr
      scf.yield %n : i128
    }
    llvm.return
  }

  // D_k, the k-th dot-power of h (k >= 1): D_(a+b) = dot(D_a, D_b), by
  // binary exponentiation in O(log k) products.  dot(y, D_k) is y after
  // absorbing k zero blocks.
  llvm.func internal @pv_pow(%h: i128, %k: i64) -> i128 attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %r:4 = scf.while (%e = %k, %b = %h, %acc = %h, %have = %false) : (i64, i128, i128, i1) -> (i64, i128, i128, i1) {
      %more = arith.cmpi ne, %e, %c0 : i64
      scf.condition(%more) %e, %b, %acc, %have : i64, i128, i128, i1
    } do {
    ^bb0(%e: i64, %b: i128, %acc: i128, %have: i1):
      %bit = arith.andi %e, %c1 : i64
      %set = arith.cmpi ne, %bit, %c0 : i64
      %na:2 = scf.if %set -> (i128, i1) {
        %m = scf.if %have -> (i128) {
          %x = llvm.call @pv_mul(%acc, %b) : (i128, i128) -> i128
          scf.yield %x : i128
        } else {
          scf.yield %b : i128
        }
        scf.yield %m, %true : i128, i1
      } else {
        scf.yield %acc, %have : i128, i1
      }
      %e2 = arith.shrui %e, %c1 : i64
      %b2 = llvm.call @pv_mul(%b, %b) : (i128, i128) -> i128
      scf.yield %e2, %b2, %na#0, %na#1 : i64, i128, i128, i1
    }
    llvm.return %r#2 : i128
  }

  // POLYVAL state y after absorbing data, zero-padding the final partial
  // block.
  llvm.func internal @pv_update(%ht: !llvm.ptr, %y0: i128, %data: !llvm.ptr, %len: i64) -> i128 attributes {target_features = #llvm.target_features<["+pclmul"]>} {
    %one = llvm.mlir.constant(1 : i32) : i32
    %tail = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %z = arith.constant 0 : i128
    %h1 = llvm.load %ht {alignment = 16 : i64} : !llvm.ptr -> i128
    %m128 = arith.constant -128 : i64
    %n8 = arith.andi %len, %m128 : i64
    %y1 = scf.for %off = %c0 to %n8 step %c128 iter_args(%y = %y0) -> (i128) : i64 {
      %lo, %mid, %hi = scf.for %j = %c0 to %c8 step %c1 iter_args(%alo = %z, %amid = %z, %ahi = %z) -> (i128, i128, i128) : i64 {
        %jo = arith.muli %j, %c16 : i64
        %bo = arith.addi %off, %jo : i64
        %bp = llvm.getelementptr %data[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.load %bp {alignment = 1 : i64} : !llvm.ptr -> i128
        %first = arith.cmpi eq, %j, %c0 : i64
        %xy = arith.xori %x, %y : i128
        %xin = arith.select %first, %xy, %x : i128
        // Block j of 8 is multiplied by H_(8 - j), stored at index 7 - j.
        %hk = arith.subi %c7, %j : i64
        %hp = llvm.getelementptr %ht[%hk] : (!llvm.ptr, i64) -> !llvm.ptr, i128
        %hv = llvm.load %hp {alignment = 16 : i64} : !llvm.ptr -> i128
        %plo = llvm.call @pv_clmul_lo(%xin, %hv) : (i128, i128) -> i128
        %pmid = llvm.call @pv_clmul_mid(%xin, %hv) : (i128, i128) -> i128
        %phi = llvm.call @pv_clmul_hi(%xin, %hv) : (i128, i128) -> i128
        %nlo = arith.xori %alo, %plo : i128
        %nmid = arith.xori %amid, %pmid : i128
        %nhi = arith.xori %ahi, %phi : i128
        scf.yield %nlo, %nmid, %nhi : i128, i128, i128
      }
      %ny = llvm.call @pv_reduce(%lo, %mid, %hi) : (i128, i128, i128) -> i128
      scf.yield %ny : i128
    }
    %m16 = arith.constant -16 : i64
    %nfull = arith.andi %len, %m16 : i64
    %y2 = scf.for %off = %n8 to %nfull step %c16 iter_args(%y = %y1) -> (i128) : i64 {
      %bp = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.load %bp {alignment = 1 : i64} : !llvm.ptr -> i128
      %xy = arith.xori %x, %y : i128
      %ny = llvm.call @pv_mul(%xy, %h1) : (i128, i128) -> i128
      scf.yield %ny : i128
    }
    %rem = arith.subi %len, %nfull : i64
    %has = arith.cmpi ne, %rem, %c0 : i64
    %y3 = scf.if %has -> (i128) {
      llvm.store %z, %tail {alignment = 16 : i64} : i128, !llvm.ptr
      %src = llvm.getelementptr %data[%nfull] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%tail, %src, %rem) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %x = llvm.load %tail {alignment = 16 : i64} : !llvm.ptr -> i128
      %xy = arith.xori %x, %y2 : i128
      %ny = llvm.call @pv_mul(%xy, %h1) : (i128, i128) -> i128
      llvm.call @ct_wipe(%tail, %c16) : (!llvm.ptr, i64) -> ()
      scf.yield %ny : i128
    } else {
      scf.yield %y2 : i128
    }
    llvm.return %y3 : i128
  }

  // Per-nonce key derivation (RFC 8452 §4): km[0, 16) = authentication
  // key, km[16, 16 + klen) = encryption key, from the first 8 bytes of
  // AES_K(LE32(i) || nonce).  Returns klen (16 or 32, from the Nr of the
  // key-generating key).
  func.func private @sv_derive(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %km: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i32
    %blk = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %ks = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %np = llvm.getelementptr %ctx[30] : (!llvm.ptr) -> !llvm.ptr, i64
    %nr = llvm.load %np {alignment = 8 : i64} : !llvm.ptr -> i64
    %is256 = arith.cmpi eq, %nr, %c14 : i64
    %klen = arith.select %is256, %c32, %c16 : i64
    %kw = arith.divui %klen, %c8 : i64
    %nblk = arith.addi %kw, %c2 : i64
    %bn = llvm.getelementptr %blk[4] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%bn, %nonce, %c12) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %i = %c0 to %nblk step %c1 : i64 {
      %ctr = arith.trunci %i : i64 to i32
      llvm.store %ctr, %blk {alignment = 16 : i64} : i32, !llvm.ptr
      llvm.call @aes_encrypt_block(%ctx, %ks, %blk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %half = llvm.load %ks {alignment = 16 : i64} : !llvm.ptr -> i64
      %dst = llvm.getelementptr %km[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %half, %dst {alignment = 1 : i64} : i64, !llvm.ptr
    }
    llvm.call @ct_wipe(%ks, %c16) : (!llvm.ptr, i64) -> ()
    return %klen : i64
  }

  // tag = AES_Ke((POLYVAL(Ka, aad, pt, lengths) XOR nonce) & ~bit127).
  // The plaintext is absorbed in chunks of `chunk` bytes (a multiple of
  // 16) as one work.parallel_for with grain 1 (header: parallel POLYVAL):
  // chunk c from state 0 (chunk 0 from the AAD's state), its result
  // advanced past the n_c blocks after it by dot(y_c, D_(n_c)), the
  // contributions XORed in chunk order.
  func.func private @sv_tag(%eks: !llvm.ptr, %ht: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %pt: !llvm.ptr, %plen: i64, %tag: !llvm.ptr, %chunk: i64) {
    %c3 = arith.constant 3 : i64
    %z = arith.constant 0 : i128
    %s1 = arith.constant 1 : i128
    %s64 = arith.constant 64 : i128
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %y1 = llvm.call @pv_update(%ht, %z, %aad, %alen) : (!llvm.ptr, i128, !llvm.ptr, i64) -> i128
    %hb = llvm.load %ht {alignment = 16 : i64} : !llvm.ptr -> i128
    // nch = max(1, ceil(plen / chunk)); total blocks ceil(plen / 16).
    %pc0 = arith.addi %plen, %chunk : i64
    %pc1 = arith.subi %pc0, %c1 : i64
    %nch0 = arith.divui %pc1, %chunk : i64
    %nch = arith.maxui %nch0, %c1 : i64
    %pb0 = arith.addi %plen, %c15 : i64
    %nblk = arith.shrui %pb0, %c4 : i64
    %part = llvm.alloca %nch x i128 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    work.parallel_for %c0 to %nch grain %c1 {
    ^bb0(%ci: i64):
      %off = arith.muli %ci, %chunk : i64
      %end0 = arith.addi %off, %chunk : i64
      %end = arith.minui %end0, %plen : i64
      %clen = arith.subi %end, %off : i64
      %first = arith.cmpi eq, %ci, %c0 : i64
      %ys = arith.select %first, %y1, %z : i128
      %src = llvm.getelementptr %pt[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %yc = llvm.call @pv_update(%ht, %ys, %src, %clen) : (!llvm.ptr, i128, !llvm.ptr, i64) -> i128
      // Blocks after this chunk.
      %eb0 = arith.addi %end, %c15 : i64
      %eb = arith.shrui %eb0, %c4 : i64
      %after = arith.subi %nblk, %eb : i64
      %some = arith.cmpi ne, %after, %c0 : i64
      %contrib = scf.if %some -> (i128) {
        %d = llvm.call @pv_pow(%hb, %after) : (i128, i64) -> i128
        %m = llvm.call @pv_mul(%yc, %d) : (i128, i128) -> i128
        scf.yield %m : i128
      } else {
        scf.yield %yc : i128
      }
      %pp = llvm.getelementptr %part[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i128
      llvm.store %contrib, %pp {alignment = 16 : i64} : i128, !llvm.ptr
      work.parallel_yield
    }
    %y2 = scf.for %ci = %c0 to %nch step %c1 iter_args(%acc = %z) -> (i128) : i64 {
      %pp = llvm.getelementptr %part[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i128
      %v = llvm.load %pp {alignment = 16 : i64} : !llvm.ptr -> i128
      %x = arith.xori %acc, %v : i128
      scf.yield %x : i128
    }
    %abits = arith.shli %alen, %c3 : i64
    %pbits = arith.shli %plen, %c3 : i64
    %aw = arith.extui %abits : i64 to i128
    %pw = arith.extui %pbits : i64 to i128
    %ph = arith.shli %pw, %s64 : i128
    %lblk = arith.ori %ph, %aw : i128
    %h1 = llvm.load %ht {alignment = 16 : i64} : !llvm.ptr -> i128
    %yl = arith.xori %y2, %lblk : i128
    %s = llvm.call @pv_mul(%yl, %h1) : (i128, i128) -> i128
    %n0 = llvm.load %nonce {alignment = 1 : i64} : !llvm.ptr -> i64
    %n1p = llvm.getelementptr %nonce[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %n1 = llvm.load %n1p {alignment = 1 : i64} : !llvm.ptr -> i32
    %n0w = arith.extui %n0 : i64 to i128
    %n1w = arith.extui %n1 : i32 to i128
    %n1s = arith.shli %n1w, %s64 : i128
    %nv = arith.ori %n1s, %n0w : i128
    %sn = arith.xori %s, %nv : i128
    %all = arith.constant -1 : i128
    %mask = arith.shrui %all, %s1 : i128
    %sm = arith.andi %sn, %mask : i128
    llvm.store %sm, %tag {alignment = 1 : i64} : i128, !llvm.ptr
    llvm.call @aes_encrypt_block(%eks, %tag, %tag) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // out = in XOR AES_Ke-CTR keystream from counter block tag | bit127,
  // low 32 bits incremented little-endian modulo 2^32 per block, starting
  // blk0 blocks into the stream.
  func.func private @sv_ctr_at(%eks: !llvm.ptr, %tag: !llvm.ptr, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr, %blk0: i64) {
    %one = arith.constant 1 : i32
    %cb = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %ks = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %t = llvm.load %tag {alignment = 1 : i64} : !llvm.ptr -> i128
    %s1 = arith.constant 1 : i128
    %s127 = arith.constant 127 : i128
    %top = arith.shli %s1, %s127 : i128
    %cb0 = arith.ori %t, %top : i128
    llvm.store %cb0, %cb {alignment = 16 : i64} : i128, !llvm.ptr
    %ctrb = arith.trunci %cb0 : i128 to i32
    %b32 = arith.trunci %blk0 : i64 to i32
    %ctr0 = arith.addi %ctrb, %b32 : i32
    %endctr = scf.for %off = %c0 to %len step %c16 iter_args(%ctr = %ctr0) -> (i32) : i64 {
      llvm.store %ctr, %cb {alignment = 16 : i64} : i32, !llvm.ptr
      llvm.call @aes_encrypt_block(%eks, %ks, %cb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %left = arith.subi %len, %off : i64
      %full = arith.cmpi uge, %left, %c16 : i64
      %ip = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %full {
        %x = llvm.load %ip {alignment = 1 : i64} : !llvm.ptr -> i128
        %k = llvm.load %ks {alignment = 16 : i64} : !llvm.ptr -> i128
        %y = arith.xori %x, %k : i128
        llvm.store %y, %op {alignment = 1 : i64} : i128, !llvm.ptr
      } else {
        scf.for %i = %c0 to %left step %c1 : i64 {
          %bi = llvm.getelementptr %ip[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bk = llvm.getelementptr %ks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bo = llvm.getelementptr %op[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %vi = llvm.load %bi : !llvm.ptr -> i8
          %vk = llvm.load %bk : !llvm.ptr -> i8
          %vo = arith.xori %vi, %vk : i8
          llvm.store %vo, %bo : i8, !llvm.ptr
        }
      }
      %nctr = arith.addi %ctr, %one : i32
      scf.yield %nctr : i32
    }
    llvm.call @ct_wipe(%ks, %c16) : (!llvm.ptr, i64) -> ()
    return
  }

  // The keystream of len bytes in chunks of `chunk` bytes (a multiple of
  // 16), each at its own counter offset, as one work.parallel_for with
  // grain 1.
  func.func private @sv_ctr(%eks: !llvm.ptr, %tag: !llvm.ptr, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr, %chunk: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %l0 = arith.addi %len, %chunk : i64
    %l1 = arith.subi %l0, %c1 : i64
    %nch = arith.divui %l1, %chunk : i64
    work.parallel_for %c0 to %nch grain %c1 {
    ^bb0(%ci: i64):
      %off = arith.muli %ci, %chunk : i64
      %end0 = arith.addi %off, %chunk : i64
      %end = arith.minui %end0, %len : i64
      %clen = arith.subi %end, %off : i64
      %ip = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %blk = arith.shrui %off, %c4 : i64
      func.call @sv_ctr_at(%eks, %tag, %ip, %clen, %op, %blk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      work.parallel_yield
    }
    return
  }

  // Derives the per-nonce keys: the encryption key object into eks
  // (248 B) and the POLYVAL dot-power table into ht (128 B).
  func.func private @sv_keys(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %eks: !llvm.ptr, %ht: !llvm.ptr) {
    %one = arith.constant 1 : i32
    %km = llvm.alloca %one x !llvm.array<48 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c48 = arith.constant 48 : i64
    %klen = func.call @sv_derive(%ctx, %nonce, %km) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ek = llvm.getelementptr %km[16] : (!llvm.ptr) -> !llvm.ptr, i8
    // klen is 16 or 32 by construction, so aes_key_init returns 0.
    %r = llvm.call @aes_key_init(%eks, %ek, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %h = llvm.load %km {alignment = 16 : i64} : !llvm.ptr -> i128
    llvm.call @pv_key(%ht, %h) : (!llvm.ptr, i128) -> ()
    llvm.call @ct_wipe(%km, %c48) : (!llvm.ptr, i64) -> ()
    return
  }

  // The chunk actually used for len bytes: `chunk`, grown (rounded up to
  // whole blocks) so that no input has more than 64 chunks, which bounds
  // the partial-result array on the stack.
  func.func private @sv_chunk(%chunk: i64, %len: i64) -> i64 {
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c15 = arith.constant 15 : i64
    %m16 = arith.constant -16 : i64
    %a = arith.addi %len, %c63 : i64
    %per = arith.divui %a, %c64 : i64
    %p15 = arith.addi %per, %c15 : i64
    %per16 = arith.andi %p15, %m16 : i64
    %e = arith.maxui %chunk, %per16 : i64
    return %e : i64
  }

  func.func @gcmsiv_init(%ctx: !llvm.ptr, %key: !llvm.ptr, %klen: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m1 = arith.constant -1 : i64
    %is16 = arith.cmpi eq, %klen, %c16 : i64
    %is32 = arith.cmpi eq, %klen, %c32 : i64
    %ok = arith.ori %is16, %is32 : i1
    %r = scf.if %ok -> (i64) {
      %k = llvm.call @aes_key_init(%ctx, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  func.func @gcmsiv_seal(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %chunk = layout.constant @GCMSIV_CHUNK
    %r = func.call @gcmsiv_seal_chunked(%ctx, %nonce, %aad, %alen, %in, %len, %out, %chunk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @gcmsiv_seal_chunked(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr, %chunk0: i64) -> i64 {
    %chunk = func.call @sv_chunk(%chunk0, %len) : (i64, i64) -> i64
    // RFC 8452 §6: plaintext and AAD are at most 2^36 bytes.
    %max = arith.constant 68719476736 : i64
    %pok = arith.cmpi ule, %len, %max : i64
    %aok = arith.cmpi ule, %alen, %max : i64
    %ok = arith.andi %pok, %aok : i1
    %r = scf.if %ok -> (i64) {
      %one = arith.constant 1 : i32
      %eks = llvm.alloca %one x !llvm.array<248 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %ht = llvm.alloca %one x !llvm.array<8 x i128> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %tag = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %c16 = arith.constant 16 : i64
      %c128 = arith.constant 128 : i64
      %c248 = arith.constant 248 : i64
      func.call @sv_keys(%ctx, %nonce, %eks, %ht) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      // The tag covers the plaintext, so it is computed before an in-place
      // encryption overwrites it.
      func.call @sv_tag(%eks, %ht, %nonce, %aad, %alen, %in, %len, %tag, %chunk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sv_ctr(%eks, %tag, %in, %len, %out, %chunk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %to = llvm.getelementptr %out[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%to, %tag, %c16) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%eks, %c248) : (!llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%ht, %c128) : (!llvm.ptr, i64) -> ()
      %z = arith.constant 0 : i64
      scf.yield %z : i64
    } else {
      %m1 = arith.constant -1 : i64
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  func.func @gcmsiv_open(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %chunk0 = layout.constant @GCMSIV_CHUNK
    %chunk = func.call @sv_chunk(%chunk0, %len) : (i64, i64) -> i64
    %c16 = arith.constant 16 : i64
    %max = arith.constant 68719476752 : i64
    %amax = arith.constant 68719476736 : i64
    %m1 = arith.constant -1 : i64
    %big = arith.cmpi uge, %len, %c16 : i64
    %small = arith.cmpi ule, %len, %max : i64
    %aok = arith.cmpi ule, %alen, %amax : i64
    %v1 = arith.andi %big, %small : i1
    %valid = arith.andi %v1, %aok : i1
    %r = scf.if %valid -> (i64) {
      %one = arith.constant 1 : i32
      %eks = llvm.alloca %one x !llvm.array<248 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %ht = llvm.alloca %one x !llvm.array<8 x i128> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %rt = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %t = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %c1 = arith.constant 1 : i64
      %c128 = arith.constant 128 : i64
      %c248 = arith.constant 248 : i64
      %clen = arith.subi %len, %c16 : i64
      // Copy the received tag out first: an in-place decryption may not
      // reach it, but the copy keeps that independent of the aliasing.
      %tp = llvm.getelementptr %in[%clen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%rt, %tp, %c16) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @sv_keys(%ctx, %nonce, %eks, %ht) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @sv_ctr(%eks, %rt, %in, %clen, %out, %chunk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sv_tag(%eks, %ht, %nonce, %aad, %alen, %out, %clen, %t, %chunk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %eq = llvm.call @ct_memeq(%t, %rt, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @ct_wipe(%eks, %c248) : (!llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%ht, %c128) : (!llvm.ptr, i64) -> ()
      %auth = arith.cmpi eq, %eq, %c1 : i64
      %rr = scf.if %auth -> (i64) {
        %z = arith.constant 0 : i64
        scf.yield %z : i64
      } else {
        llvm.call @ct_wipe(%out, %clen) : (!llvm.ptr, i64) -> ()
        scf.yield %m1 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }
}
