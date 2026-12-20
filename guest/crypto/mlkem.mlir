// ML-KEM-768 (FIPS 203): K-PKE (Algorithms 13-15) and the ML-KEM internal
// algorithms (16-18) with the §7 input checks.  Parameters k = 3,
// eta1 = eta2 = 2, du = 10, dv = 4.
//
//   mlkem768_keypair_derand(ek[1184], dk[2400], d[32], z[32])
//   mlkem768_encaps_derand(ct[1088], ss[32], ek[1184], m[32]) -> 0 | 1
//       1: ek fails the modulus check (§7.2), nothing written
//   mlkem768_decaps(ss[32], ct[1088], dk[2400]) -> 0 | 1
//       1: dk fails the hash check (§7.3), nothing written
//
// Randomness (d, z, m) is supplied by the caller from the system DRBG.
// Decapsulation re-encrypts and selects K' or the implicit-rejection key
// J(z || c) with ct_memeq/ct_select, so the choice is constant-time.
//
// Working memory: one heap block of 23 polynomials (512 B each; the
// last two hold the three mulcache vectors) plus 2 KiB of byte scratch,
// wiped with ct_wipe before it is freed.  Each operation is O(k^2 n log n)
// field operations (k^2 SampleNTT, k NTTs and inverse NTTs) on the
// lazily reduced vector polynomial layer (crypto/mlkem_poly.mlir).
//
// Keccak batching: the matrix entries are sampled four at a time
// (mlkem_sample_ntt_x4: eight of the nine on the 4-way Keccak, the ninth
// on the scalar sponge) and the CBD noise polynomials four PRF streams at
// a time (keygen s0 s1 s2 e0 | e1 e2; encryption y0 y1 y2 e1_0 | e1_1 e1_2
// e2; the unused lanes of the second batch sample into a spare
// polynomial).  This parallelism lies inside one operation: every TLS
// connection runs its handshake in its own continuation (net/httpd.mlir,
// net/tls/conn.mlir; QUIC per connection on its shard) and performs one
// KEM operation per side and flight (server: encapsulation; client: key
// generation, later decapsulation; net/tls/hs_common.mlir), so there is no
// queue of independent operations to batch across connections, and a
// rendezvous to build one would delay a lone handshake.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ct_select(i64, i64, i64) -> i64
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @sha3_512(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @shake256_init(!llvm.ptr)
  llvm.func @keccak_absorb(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @keccak_squeeze(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @mlkem_ntt(!llvm.ptr)
  llvm.func @mlkem_invntt(!llvm.ptr)
  llvm.func @mlkem_mulcache(!llvm.ptr, !llvm.ptr)
  llvm.func @mlkem_basemul_acc(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @mlkem_poly_tomont_add(!llvm.ptr, !llvm.ptr)
  llvm.func @mlkem_poly_add(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @mlkem_poly_sub(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @mlkem_sample_ntt(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @mlkem_sample_ntt_x4(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @mlkem_sample_cbd2_x4(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @mlkem_encode12(!llvm.ptr, !llvm.ptr)
  llvm.func @mlkem_decode12(!llvm.ptr, !llvm.ptr)
  llvm.func @mlkem_compress_encode(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @mlkem_decode_decompress(!llvm.ptr, !llvm.ptr, i64)

  // Workspace: polynomials 0-8 matrix A (A[i][j] at 3i + j), 9-11 P, 12-14
  // Y, 15-17 U, 18 V, 19 W, 20 spare (unused PRF lanes), 21-22 the three
  // mulcache vectors (256 B each); byte scratch from offset 11776.
  func.func private @ws_alloc() -> !llvm.ptr {
    %n = arith.constant 13824 : i64
    %p = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @ws_free(%ws: !llvm.ptr) {
    %n = arith.constant 13824 : i64
    llvm.call @ct_wipe(%ws, %n) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%ws) : (!llvm.ptr) -> ()
    return
  }

  func.func private @poly(%ws: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c512 = arith.constant 512 : i64
    %o = arith.muli %k, %c512 : i64
    %p = llvm.getelementptr %ws[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @cache(%ws: !llvm.ptr) -> !llvm.ptr {
    %c21 = arith.constant 21 : i64
    %p = func.call @poly(%ws, %c21) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @scratch(%ws: !llvm.ptr, %off: i64) -> !llvm.ptr {
    %base = arith.constant 11776 : i64
    %o = arith.addi %base, %off : i64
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

  // A[i][j] = SampleNTT(rho || j || i) into polynomials 0-8: entries 0-3
  // and 4-7 on the 4-way sponge, entry 8 on the scalar one.
  func.func private @gen_matrix(%ws: !llvm.ptr, %rho: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %ns = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    scf.for %b = %c0 to %c2 step %c1 : i64 {
      %k0 = arith.muli %b, %c4 : i64
      scf.for %t = %c0 to %c4 step %c1 : i64 {
        %k = arith.addi %k0, %t : i64
        %i = arith.divui %k, %c3 : i64
        %j = arith.remui %k, %c3 : i64
        %i8 = arith.muli %i, %c256 : i64
        %n = arith.addi %j, %i8 : i64
        %np = llvm.getelementptr %ns[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %n, %np : i64, !llvm.ptr
      }
      %k1 = arith.addi %k0, %c1 : i64
      %k2 = arith.addi %k0, %c2 : i64
      %k3 = arith.addi %k0, %c3 : i64
      %f0 = func.call @poly(%ws, %k0) : (!llvm.ptr, i64) -> !llvm.ptr
      %f1 = func.call @poly(%ws, %k1) : (!llvm.ptr, i64) -> !llvm.ptr
      %f2 = func.call @poly(%ws, %k2) : (!llvm.ptr, i64) -> !llvm.ptr
      %f3 = func.call @poly(%ws, %k3) : (!llvm.ptr, i64) -> !llvm.ptr
      %n0 = llvm.load %ns : !llvm.ptr -> i64
      %p1 = llvm.getelementptr %ns[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %n1 = llvm.load %p1 : !llvm.ptr -> i64
      %p2 = llvm.getelementptr %ns[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %n2 = llvm.load %p2 : !llvm.ptr -> i64
      %p3 = llvm.getelementptr %ns[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %n3 = llvm.load %p3 : !llvm.ptr -> i64
      llvm.call @mlkem_sample_ntt_x4(%f0, %f1, %f2, %f3, %rho, %n0, %n1, %n2, %n3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    }
    %a8 = func.call @poly(%ws, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @mlkem_sample_ntt(%a8, %rho, %c2, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }

  // Polynomials p0..p3 = CBD2(PRF(seed, nonce0 + t)), t = 0..3.
  func.func private @noise4(%ws: !llvm.ptr, %p0: i64, %p1: i64, %p2: i64, %p3: i64, %seed: !llvm.ptr, %nonce0: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %f0 = func.call @poly(%ws, %p0) : (!llvm.ptr, i64) -> !llvm.ptr
    %f1 = func.call @poly(%ws, %p1) : (!llvm.ptr, i64) -> !llvm.ptr
    %f2 = func.call @poly(%ws, %p2) : (!llvm.ptr, i64) -> !llvm.ptr
    %f3 = func.call @poly(%ws, %p3) : (!llvm.ptr, i64) -> !llvm.ptr
    %n1 = arith.addi %nonce0, %c1 : i64
    %n2 = arith.addi %nonce0, %c2 : i64
    %n3 = arith.addi %nonce0, %c3 : i64
    llvm.call @mlkem_sample_cbd2_x4(%f0, %f1, %f2, %f3, %seed, %nonce0, %n1, %n2, %n3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  func.func private @ntt_vec(%ws: !llvm.ptr, %first: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %k = arith.addi %first, %i : i64
      %p = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mlkem_ntt(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  // The mulcache of the three polynomials starting at `first`.
  func.func private @cache_vec(%ws: !llvm.ptr, %first: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c256 = arith.constant 256 : i64
    %cb = func.call @cache(%ws) : (!llvm.ptr) -> !llvm.ptr
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %k = arith.addi %first, %i : i64
      %p = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %o = arith.muli %i, %c256 : i64
      %c = llvm.getelementptr %cb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @mlkem_mulcache(%c, %p) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // out = 2^-16 sum_j a_j o vec_j with a_j = polynomial a0 + j * astep
  // (astep 1: a row of A or a vector, 3: a column of A = a row of A^T) and
  // vec / its mulcache from cache_vec.
  func.func private @dot(%ws: !llvm.ptr, %out: i64, %a0: i64, %astep: i64, %vec: i64) {
    %c3 = arith.constant 3 : i64
    %c512 = arith.constant 512 : i64
    %o = func.call @poly(%ws, %out) : (!llvm.ptr, i64) -> !llvm.ptr
    %a = func.call @poly(%ws, %a0) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = func.call @poly(%ws, %vec) : (!llvm.ptr, i64) -> !llvm.ptr
    %cb = func.call @cache(%ws) : (!llvm.ptr) -> !llvm.ptr
    %stride = arith.muli %astep, %c512 : i64
    llvm.call @mlkem_basemul_acc(%o, %a, %stride, %v, %cb, %c3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // Three polynomials starting at `first` <-> 3 * 384 bytes (ByteEncode_12).
  func.func private @encode_vec(%out: !llvm.ptr, %ws: !llvm.ptr, %first: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c384 = arith.constant 384 : i64
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %k = arith.addi %first, %i : i64
      %p = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %off = arith.muli %i, %c384 : i64
      %o = func.call @bytes(%out, %off) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mlkem_encode12(%o, %p) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func private @decode_vec(%ws: !llvm.ptr, %first: i64, %in: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c384 = arith.constant 384 : i64
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %k = arith.addi %first, %i : i64
      %p = func.call @poly(%ws, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %off = arith.muli %i, %c384 : i64
      %s = func.call @bytes(%in, %off) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mlkem_decode12(%p, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // K-PKE.Encrypt(ek, m, r) -> c (Algorithm 14).
  func.func private @kpke_encrypt(%ws: !llvm.ptr, %c: !llvm.ptr, %ek: !llvm.ptr, %m: !llvm.ptr, %r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c320 = arith.constant 320 : i64
    %c960 = arith.constant 960 : i64
    %c1152 = arith.constant 1152 : i64
    func.call @decode_vec(%ws, %c9, %ek) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %rho = func.call @bytes(%ek, %c1152) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @gen_matrix(%ws, %rho) : (!llvm.ptr, !llvm.ptr) -> ()
    // y (PRF nonces 0-2) into Y, e1 (3-5) into U, e2 (6) into W.
    func.call @noise4(%ws, %c12, %c13, %c14, %c15, %r, %c0) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    func.call @noise4(%ws, %c16, %c17, %c19, %c20, %r, %c4) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    func.call @ntt_vec(%ws, %c12) : (!llvm.ptr, i64) -> ()
    func.call @cache_vec(%ws, %c12) : (!llvm.ptr, i64) -> ()
    // v = NTT^-1(t o y) into V (|v| < q), then t is free: u_i =
    // NTT^-1(sum_j A[j][i] o y_j) + e1_i into P (|u| < q + 2).
    func.call @dot(%ws, %c18, %c9, %c1, %c12) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v = func.call @poly(%ws, %c18) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @mlkem_invntt(%v) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %pi = arith.addi %c9, %i : i64
      %ei = arith.addi %c15, %i : i64
      func.call @dot(%ws, %pi, %i, %c3, %c12) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %u = func.call @poly(%ws, %pi) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = func.call @poly(%ws, %ei) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mlkem_invntt(%u) : (!llvm.ptr) -> ()
      llvm.call @mlkem_poly_add(%u, %u, %e) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %off = arith.muli %i, %c320 : i64
      %ci = func.call @bytes(%c, %off) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mlkem_compress_encode(%ci, %u, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    // v + e2 + Decompress_1(ByteDecode_1(m)): |v| < 2q + 2.
    %w = func.call @poly(%ws, %c19) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @mlkem_poly_add(%v, %v, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @mlkem_decode_decompress(%w, %m, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @mlkem_poly_add(%v, %v, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %c2p = func.call @bytes(%c, %c960) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @mlkem_compress_encode(%c2p, %v, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // K-PKE.Decrypt(dk_pke, c) -> m (Algorithm 15).
  func.func private @kpke_decrypt(%ws: !llvm.ptr, %m: !llvm.ptr, %dk: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c15 = arith.constant 15 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c320 = arith.constant 320 : i64
    %c960 = arith.constant 960 : i64
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %ui = arith.addi %c15, %i : i64
      %u = func.call @poly(%ws, %ui) : (!llvm.ptr, i64) -> !llvm.ptr
      %off = arith.muli %i, %c320 : i64
      %ci = func.call @bytes(%c, %off) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mlkem_decode_decompress(%u, %ci, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @mlkem_ntt(%u) : (!llvm.ptr) -> ()
    }
    %v = func.call @poly(%ws, %c18) : (!llvm.ptr, i64) -> !llvm.ptr
    %c2p = func.call @bytes(%c, %c960) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @mlkem_decode_decompress(%v, %c2p, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @decode_vec(%ws, %c9, %dk) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @cache_vec(%ws, %c15) : (!llvm.ptr, i64) -> ()
    func.call @dot(%ws, %c19, %c9, %c1, %c15) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %w = func.call @poly(%ws, %c19) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @mlkem_invntt(%w) : (!llvm.ptr) -> ()
    // v - s^T u: |w| < 2q.
    llvm.call @mlkem_poly_sub(%w, %v, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @mlkem_compress_encode(%m, %w, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // ML-KEM.KeyGen_internal(d, z) (Algorithm 16 with K-PKE.KeyGen, 13).
  // dk = dk_pke || ek || H(ek) || z.
  func.func @mlkem768_keypair_derand(%ek: !llvm.ptr, %dk: !llvm.ptr, %d: !llvm.ptr, %z: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %c64 = arith.constant 64 : i64
    %c1152 = arith.constant 1152 : i64
    %c1184 = arith.constant 1184 : i64
    %c2336 = arith.constant 2336 : i64
    %c2368 = arith.constant 2368 : i64
    %k3 = arith.constant 3 : i8
    %ws = func.call @ws_alloc() : () -> !llvm.ptr
    // (rho, sigma) = G(d || k)
    %gin = func.call @scratch(%ws, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%gin, %d, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %kp = func.call @bytes(%gin, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %k3, %kp : i8, !llvm.ptr
    %g = func.call @scratch(%ws, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @sha3_512(%g, %gin, %c33) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %sigma = func.call @bytes(%g, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @gen_matrix(%ws, %g) : (!llvm.ptr, !llvm.ptr) -> ()
    // s (nonces 0-2) into Y, e (3-5) into U.
    func.call @noise4(%ws, %c12, %c13, %c14, %c15, %sigma, %c0) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    func.call @noise4(%ws, %c16, %c17, %c20, %c20, %sigma, %c4) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    func.call @ntt_vec(%ws, %c12) : (!llvm.ptr, i64) -> ()
    func.call @ntt_vec(%ws, %c15) : (!llvm.ptr, i64) -> ()
    func.call @cache_vec(%ws, %c12) : (!llvm.ptr, i64) -> ()
    // t = A o s + e into P (2^-16 from the base multiplication undone by
    // tomont, |t| < 3q / 2; encode12 reduces).
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %ti = arith.addi %c9, %i : i64
      %ei = arith.addi %c15, %i : i64
      %row = arith.muli %i, %c3 : i64
      func.call @dot(%ws, %ti, %row, %c1, %c12) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %t = func.call @poly(%ws, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = func.call @poly(%ws, %ei) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mlkem_poly_tomont_add(%t, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @encode_vec(%ek, %ws, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ekrho = func.call @bytes(%ek, %c1152) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%ekrho, %g, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @encode_vec(%dk, %ws, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %dkek = func.call @bytes(%dk, %c1152) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%dkek, %ek, %c1184) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %dkh = func.call @bytes(%dk, %c2336) : (!llvm.ptr, i64) -> !llvm.ptr
    algo.hash sha3_256 %dkh, %ek, %c1184
    %dkz = func.call @bytes(%dk, %c2368) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @copy(%dkz, %z, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @ws_free(%ws) : (!llvm.ptr) -> ()
    return
  }

  // Modulus check (§7.2): ByteEncode_12(ByteDecode_12(ek_pke)) == ek_pke.
  // Uses polynomials 9-11 and scratch [0, 1152).
  func.func private @ek_valid(%ws: !llvm.ptr, %ek: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %c1152 = arith.constant 1152 : i64
    func.call @decode_vec(%ws, %c9, %ek) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %re = func.call @scratch(%ws, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @encode_vec(%re, %ws, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %eq = llvm.call @ct_memeq(%re, %ek, %c1152) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %eq : i64
  }

  // ML-KEM.Encaps_internal(ek, m) (Algorithm 17): (K, r) = G(m || H(ek)).
  func.func @mlkem768_encaps_derand(%ct: !llvm.ptr, %ss: !llvm.ptr, %ek: !llvm.ptr, %m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c1184 = arith.constant 1184 : i64
    %c1280 = arith.constant 1280 : i64
    %c1344 = arith.constant 1344 : i64
    %ws = func.call @ws_alloc() : () -> !llvm.ptr
    %ok = func.call @ek_valid(%ws, %ek) : (!llvm.ptr, !llvm.ptr) -> i64
    %valid = arith.cmpi eq, %ok, %c1 : i64
    %rc = scf.if %valid -> (i64) {
      %gin = func.call @scratch(%ws, %c1280) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @copy(%gin, %m, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %hp = func.call @bytes(%gin, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
      algo.hash sha3_256 %hp, %ek, %c1184
      %g = func.call @scratch(%ws, %c1344) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @sha3_512(%g, %gin, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %r = func.call @bytes(%g, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @kpke_encrypt(%ws, %ct, %ek, %m, %r) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @copy(%ss, %g, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %c1 : i64
    }
    func.call @ws_free(%ws) : (!llvm.ptr) -> ()
    return %rc : i64
  }

  // ML-KEM.Decaps_internal(dk, c) (Algorithm 18) after the hash check
  // H(dk[384k : 768k + 32]) == dk[768k + 32 : 768k + 64] (§7.3).
  func.func @mlkem768_decaps(%ss: !llvm.ptr, %ct: !llvm.ptr, %dk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %c256 = arith.constant 256 : i64
    %c1088 = arith.constant 1088 : i64
    %c1152 = arith.constant 1152 : i64
    %c1184 = arith.constant 1184 : i64
    %c2336 = arith.constant 2336 : i64
    %c2368 = arith.constant 2368 : i64
    %n1 = arith.constant 1 : i32
    %ws = func.call @ws_alloc() : () -> !llvm.ptr
    %ek = func.call @bytes(%dk, %c1152) : (!llvm.ptr, i64) -> !llvm.ptr
    %h = func.call @bytes(%dk, %c2336) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = func.call @bytes(%dk, %c2368) : (!llvm.ptr, i64) -> !llvm.ptr
    // scratch: [0,32) H(ek), [64,128) m'||h, [128,192) K'||r', [192,224)
    // Kbar, [256, 1344) c'
    %hk = func.call @scratch(%ws, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    algo.hash sha3_256 %hk, %ek, %c1184
    %hok = llvm.call @ct_memeq(%hk, %h, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %valid = arith.cmpi eq, %hok, %c1 : i64
    %rc = scf.if %valid -> (i64) {
      %gin = func.call @scratch(%ws, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @kpke_decrypt(%ws, %gin, %dk, %ct) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %gh = func.call @bytes(%gin, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @copy(%gh, %h, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %g = func.call @scratch(%ws, %c128) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @sha3_512(%g, %gin, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      // Kbar = J(z || c) = SHAKE256(z || c, 32)
      %kbar = func.call @scratch(%ws, %c192) : (!llvm.ptr, i64) -> !llvm.ptr
      %st = llvm.alloca %n1 x !llvm.array<28 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
      llvm.call @shake256_init(%st) : (!llvm.ptr) -> ()
      llvm.call @keccak_absorb(%st, %z, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @keccak_absorb(%st, %ct, %c1088) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @keccak_squeeze(%st, %kbar, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %stn = arith.constant 224 : i64
      llvm.call @ct_wipe(%st, %stn) : (!llvm.ptr, i64) -> ()
      %r = func.call @bytes(%g, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
      %c2 = func.call @scratch(%ws, %c256) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @kpke_encrypt(%ws, %c2, %ek, %gin, %r) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %same = llvm.call @ct_memeq(%ct, %c2, %c1088) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.for %i = %c0 to %c4 step %c1 : i64 {
        %kp = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %bp = llvm.getelementptr %kbar[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %op = llvm.getelementptr %ss[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %kv = llvm.load %kp {alignment = 1 : i64} : !llvm.ptr -> i64
        %bv = llvm.load %bp {alignment = 1 : i64} : !llvm.ptr -> i64
        %sel = llvm.call @ct_select(%same, %kv, %bv) : (i64, i64, i64) -> i64
        llvm.store %sel, %op {alignment = 1 : i64} : i64, !llvm.ptr
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %c1 : i64
    }
    func.call @ws_free(%ws) : (!llvm.ptr) -> ()
    return %rc : i64
  }
}
