// QUIC address-validation tokens (RFC 9000 §8.1.2 Retry, §8.1.3
// NEW_TOKEN) and stateless resets (RFC 9000 §10.3).
//
// Endpoint secret object @quic_secret (guest/layout/quic_packet.mlir): the
// ChaCha20-Poly1305 context of the token key (algo.aead_init, keyed once)
// sealing every token and the HMAC-SHA256 reset key deriving stateless
// reset tokens.
//   quic_secret_new() -> sec | null   both keys from rng_bytes
//   quic_secret_init(sec, token_key32, reset_key32) -> 0 | -12   fixed keys
//       into a fresh object (used by quic_secret_new; known-answer tests)
//   quic_secret_free(sec)   free the token context, wipe and free (null is
//       ignored)
//
// Token = nonce[12] (random) || ChaCha20-Poly1305(token key, nonce,
// AAD = "ring0 quic token v1", plaintext) || tag[16], plaintext:
//    0 kind u8 (0 Retry, 1 NEW_TOKEN)   1 issued_ns u64 (big-endian)
//    9 port u16 (big-endian; 0 for NEW_TOKEN)   11 client address[16]
//   27 odl u8   28 odcid[odl]   28+odl rl u8   29+odl rscid[rl]
// so a token is 57 + odl + rl <= 97 bytes (QUIC_TOKEN_MAX = 128).  The
// AEAD makes tokens opaque and unforgeable to clients (§8.1.1); a random
// nonce per token keeps them unlinkable (§8.1.3).
//   quic_token_seal(sec, kind, addr16, port, odcid, odl, rscid, rl, now_ns,
//       out, cap) -> token length | -22
//       kind 0 (Retry token, §8.1.2): binds client address and port, the
//       original Destination Connection ID and the Retry Source Connection
//       ID (odl, rl <= 20).  kind 1 (NEW_TOKEN, §8.1.3): binds the client
//       address only (port not stored), odl = rl = 0.  -22: other kind,
//       bad lengths, port > 65535, or cap too small
//   quic_token_open(sec, tok, tl, addr16, port, now_ns, retry_life_ns,
//       new_life_ns, info) -> kind (0 | 1)
//       | -1 undecryptable or malformed (also tl outside [57, 128])
//       | -2 expired: issued in the future, or now - issued exceeds the
//            lifetime of its kind
//       | -3 address mismatch, or port mismatch for a Retry token
//       info (@quic_token_info): odl, odcid, rl, rscid, issued (written
//         only on success) and kind (i64): the decrypted token's kind whenever it decrypted
//           and is well-formed (also on -2 / -3), -1 when returning -1, so
//           a server can tell an invalid Retry token (INVALID_TOKEN
//           close) from an invalid NEW_TOKEN token (ignored), §8.1.3
//       The decrypted plaintext is wiped from the stack on every path.
//
// Stateless reset (§10.3):
//   quic_reset_token(sec, cid, cl, out16)   §10.3.2: first 16 bytes of
//       HMAC-SHA256(reset key, cid); deterministic per connection ID
//   quic_stateless_reset(sec, cid, cl, trig_len, out, cap) -> length | 0
//       hi = min(trig_len - 1, cap); 0 (do not send) when hi < 21 (5
//       unpredictable bytes + 16-byte token, §10.3); length = hi when
//       hi <= 42, else uniformly random in [43, hi] (§10.3: indistinguishable
//       from a short-header packet).  Always shorter than the triggering
//       datagram, so resets cannot loop (§10.3.3).  out[0] = 0x40 | 6
//       random bits (short header, fixed bit set), random bytes, the last
//       16 bytes = quic_reset_token(sec, cid, cl)
//   quic_reset_match(dgram, len, token16) -> i1   len >= 21 and the last
//       16 bytes equal token16 (constant-time compare, §10.3.1)
//
// Costs: seal/open O(token) (one ChaCha20-Poly1305 pass over <= 69
// plaintext bytes); reset token O(cid) (one HMAC-SHA256); stateless reset
// O(length) random bytes; match O(1) (16-byte compare).  Keys and
// plaintexts on the stack are wiped.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  func.func private @hmac_sha256(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)

  llvm.mlir.global internal constant @tok_aad("ring0 quic token v1") {addr_space = 0 : i32}

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i8
    %x = arith.extui %b : i8 to i64
    return %x : i64
  }

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %a {alignment = 1 : i64} : i8, !llvm.ptr
    return
  }


  // out[off..off+n) = low n bytes of v, big-endian.
  func.func private @put_be(%out: !llvm.ptr, %off: i64, %v: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %nm1 = arith.subi %n, %c1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %k = arith.subi %nm1, %i : i64
      %sh = arith.muli %k, %c8 : i64
      %w = arith.shrui %v, %sh : i64
      %at = arith.addi %off, %i : i64
      func.call @st8(%out, %at, %w) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Big-endian n-byte value at p[off].
  func.func private @get_be(%p: !llvm.ptr, %off: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %v = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %at = arith.addi %off, %i : i64
      %b = func.call @ld8(%p, %at) : (!llvm.ptr, i64) -> i64
      %s = arith.shli %acc, %c8 : i64
      %nv = arith.ori %s, %b : i64
      scf.yield %nv : i64
    }
    return %v : i64
  }

  // ---- Endpoint secret ----

  func.func @quic_secret_init(%sec: !llvm.ptr, %tk: !llvm.ptr, %rk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ctx = algo.aead_init chacha20poly1305 %tk
    layout.store %ctx, %sec, @quic_secret::@token_aead : !llvm.ptr, !llvm.ptr
    %rs = layout.addr %sec, @quic_secret::@reset_key : !llvm.ptr
    %m2 = llvm.call @memcpy(%rs, %rk, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %ctx, %null : !llvm.ptr
    %r = arith.select %none, %enomem, %c0 : i64
    return %r : i64
  }

  func.func @quic_secret_new() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %ssz = layout.size @quic_secret
    %sec = llvm.call @alloc(%ssz) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sec, %null : !llvm.ptr
    cf.cond_br %none, ^fail, ^fill
  ^fill:
    // Token key (32 bytes) then reset key (32 bytes).
    %keys = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%keys, %c64) : (!llvm.ptr, i64) -> ()
    %rk = llvm.getelementptr %keys[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %r = func.call @quic_secret_init(%sec, %keys, %rk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @ct_wipe(%keys, %c64) : (!llvm.ptr, i64) -> ()
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^done, ^oom
  ^done:
    return %sec : !llvm.ptr
  ^oom:
    func.call @quic_secret_free(%sec) : (!llvm.ptr) -> ()
    return %null : !llvm.ptr
  ^fail:
    return %null : !llvm.ptr
  }

  func.func @quic_secret_free(%sec: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sec, %null : !llvm.ptr
    cf.cond_br %none, ^done, ^wipe
  ^wipe:
    %ctx = layout.load %sec, @quic_secret::@token_aead : !llvm.ptr -> !llvm.ptr
    algo.aead_free %ctx
    %ssz = layout.size @quic_secret
    llvm.call @ct_wipe(%sec, %ssz) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%sec) : (!llvm.ptr) -> ()
    cf.br ^done
  ^done:
    return
  }

  // ---- Tokens (RFC 9000 §8.1) ----

  func.func @quic_token_seal(%sec: !llvm.ptr, %kind: i64, %addr: !llvm.ptr, %port: i64, %odcid: !llvm.ptr, %odl: i64, %rscid: !llvm.ptr, %rl: i64, %now: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c27 = arith.constant 27 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %c72 = arith.constant 72 : i64
    %c65535 = arith.constant 65535 : i64
    %m22 = arith.constant -22 : i64
    %k0 = arith.cmpi eq, %kind, %c0 : i64
    %k1 = arith.cmpi eq, %kind, %c1 : i64
    %kok = arith.ori %k0, %k1 : i1
    %ook = arith.cmpi ule, %odl, %c20 : i64
    %rok = arith.cmpi ule, %rl, %c20 : i64
    %pok = arith.cmpi ule, %port, %c65535 : i64
    %ids = arith.ori %odl, %rl : i64
    %noids = arith.cmpi eq, %ids, %c0 : i64
    %idsok = arith.ori %k0, %noids : i1
    %pt0 = arith.addi %odl, %rl : i64
    %ptlen = arith.addi %pt0, %c29 : i64
    %n0 = arith.addi %ptlen, %c12 : i64
    %need = arith.addi %n0, %c16 : i64
    %fits = arith.cmpi sle, %need, %cap : i64
    %v0 = arith.andi %kok, %ook : i1
    %v1 = arith.andi %v0, %rok : i1
    %v2 = arith.andi %v1, %pok : i1
    %v3 = arith.andi %v2, %idsok : i1
    %valid = arith.andi %v3, %fits : i1
    cf.cond_br %valid, ^seal, ^bad
  ^seal:
    %one = arith.constant 1 : i32
    %pt = llvm.alloca %one x !llvm.array<72 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    func.call @st8(%pt, %c0, %kind) : (!llvm.ptr, i64, i64) -> ()
    func.call @put_be(%pt, %c1, %now, %c8) : (!llvm.ptr, i64, i64, i64) -> ()
    %sport = arith.select %k0, %port, %c0 : i64
    func.call @put_be(%pt, %c9, %sport, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    %pa = llvm.getelementptr %pt[11] : (!llvm.ptr) -> !llvm.ptr, i8
    %m1 = llvm.call @memcpy(%pa, %addr, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @st8(%pt, %c27, %odl) : (!llvm.ptr, i64, i64) -> ()
    %po = llvm.getelementptr %pt[28] : (!llvm.ptr) -> !llvm.ptr, i8
    %m2 = llvm.call @memcpy(%po, %odcid, %odl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %rlo = arith.addi %odl, %c28 : i64
    func.call @st8(%pt, %rlo, %rl) : (!llvm.ptr, i64, i64) -> ()
    %ro = arith.addi %odl, %c29 : i64
    %pr = llvm.getelementptr %pt[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m3 = llvm.call @memcpy(%pr, %rscid, %rl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @rng_bytes(%out, %c12) : (!llvm.ptr, i64) -> ()
    %ct = llvm.getelementptr %out[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %aad = llvm.mlir.addressof @tok_aad : !llvm.ptr
    %alen = arith.constant 19 : i64
    %tctx = layout.load %sec, @quic_secret::@token_aead : !llvm.ptr -> !llvm.ptr
    %sok = algo.aead_seal %tctx, %out, %aad, %alen, %pt, %ptlen, %ct
    llvm.call @ct_wipe(%pt, %c72) : (!llvm.ptr, i64) -> ()
    %r = arith.select %sok, %need, %m22 : i64
    return %r : i64
  ^bad:
    return %m22 : i64
  }

  func.func @quic_token_open(%sec: !llvm.ptr, %tok: !llvm.ptr, %tl: i64, %addr: !llvm.ptr, %port: i64, %now: i64, %rlife: i64, %nlife: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c27 = arith.constant 27 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %c40 = arith.constant 40 : i64
    %c57 = arith.constant 57 : i64
    %c72 = arith.constant 72 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %m3 = arith.constant -3 : i64
    %one = arith.constant 1 : i32
    %pt = llvm.alloca %one x !llvm.array<128 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %lo = arith.cmpi sge, %tl, %c57 : i64
    %hi = arith.cmpi sle, %tl, %c128 : i64
    %lok = arith.andi %lo, %hi : i1
    cf.cond_br %lok, ^open, ^exit(%m1, %m1 : i64, i64)
  ^open:
    %ct = llvm.getelementptr %tok[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %ctlen = arith.subi %tl, %c12 : i64
    %aad = llvm.mlir.addressof @tok_aad : !llvm.ptr
    %alen = arith.constant 19 : i64
    %tctx = layout.load %sec, @quic_secret::@token_aead : !llvm.ptr -> !llvm.ptr
    %ook = algo.aead_open %tctx, %tok, %aad, %alen, %ct, %ctlen, %pt
    cf.cond_br %ook, ^parse, ^exit(%m1, %m1 : i64, i64)
  ^parse:
    // ptlen >= 29 and <= 100, odl <= 20 keeps every read inside pt.
    %ptlen = arith.subi %ctlen, %c16 : i64
    %kind = func.call @ld8(%pt, %c0) : (!llvm.ptr, i64) -> i64
    %odl = func.call @ld8(%pt, %c27) : (!llvm.ptr, i64) -> i64
    %odl_ok = arith.cmpi ule, %odl, %c20 : i64
    cf.cond_br %odl_ok, ^parse_rl, ^exit(%m1, %m1 : i64, i64)
  ^parse_rl:
    %rlo = arith.addi %odl, %c28 : i64
    %rl = func.call @ld8(%pt, %rlo) : (!llvm.ptr, i64) -> i64
    %issued = func.call @get_be(%pt, %c1, %c8) : (!llvm.ptr, i64, i64) -> i64
    %sport = func.call @get_be(%pt, %c9, %c2) : (!llvm.ptr, i64, i64) -> i64
    %k0 = arith.cmpi eq, %kind, %c0 : i64
    %k1 = arith.cmpi eq, %kind, %c1 : i64
    %kok = arith.ori %k0, %k1 : i1
    %rl_ok = arith.cmpi ule, %rl, %c20 : i64
    %e0 = arith.addi %odl, %rl : i64
    %expect = arith.addi %e0, %c29 : i64
    %exact = arith.cmpi eq, %expect, %ptlen : i64
    %ids = arith.ori %e0, %sport : i64
    %bare = arith.cmpi eq, %ids, %c0 : i64
    %shape = arith.ori %k0, %bare : i1
    %w0 = arith.andi %kok, %rl_ok : i1
    %w1 = arith.andi %w0, %exact : i1
    %wf = arith.andi %w1, %shape : i1
    cf.cond_br %wf, ^age, ^exit(%m1, %m1 : i64, i64)
  ^age:
    %life = arith.select %k0, %rlife, %nlife : i64
    %future = arith.cmpi ugt, %issued, %now : i64
    %age = arith.subi %now, %issued : i64
    %old = arith.cmpi ugt, %age, %life : i64
    %expired = arith.ori %future, %old : i1
    cf.cond_br %expired, ^exit(%m2, %kind : i64, i64), ^addr
  ^addr:
    %pa = llvm.getelementptr %pt[11] : (!llvm.ptr) -> !llvm.ptr, i8
    %aeq = llvm.call @ct_memeq(%pa, %addr, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %aok = arith.cmpi eq, %aeq, %c1 : i64
    %peq = arith.cmpi eq, %sport, %port : i64
    %pok = arith.ori %k1, %peq : i1
    %match = arith.andi %aok, %pok : i1
    cf.cond_br %match, ^info, ^exit(%m3, %kind : i64, i64)
  ^info:
    %z8 = arith.constant 0 : i8
    %ikind = layout.offset @quic_token_info::@kind
    %mz = llvm.call @memset(%info, %z8, %ikind) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %odl, %info, @quic_token_info::@odl : i64, !llvm.ptr
    %io = layout.addr %info, @quic_token_info::@odcid : !llvm.ptr
    %po = llvm.getelementptr %pt[28] : (!llvm.ptr) -> !llvm.ptr, i8
    %mo = llvm.call @memcpy(%io, %po, %odl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %rl, %info, @quic_token_info::@rl : i64, !llvm.ptr
    %ir = layout.addr %info, @quic_token_info::@rscid : !llvm.ptr
    %ro = arith.addi %odl, %c29 : i64
    %pr = llvm.getelementptr %pt[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mr = llvm.call @memcpy(%ir, %pr, %rl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %issued, %info, @quic_token_info::@issued : i64, !llvm.ptr
    cf.br ^exit(%kind, %kind : i64, i64)
  ^exit(%r: i64, %rk: i64):
    layout.store %rk, %info, @quic_token_info::@kind : i64, !llvm.ptr
    llvm.call @ct_wipe(%pt, %c128) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // ---- Stateless reset (RFC 9000 §10.3) ----

  func.func @quic_reset_token(%sec: !llvm.ptr, %cid: !llvm.ptr, %cl: i64, %out: !llvm.ptr) {
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %one = arith.constant 1 : i32
    %mac = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %rk = layout.addr %sec, @quic_secret::@reset_key : !llvm.ptr
    func.call @hmac_sha256(%mac, %rk, %c32, %cid, %cl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %m = llvm.call @memcpy(%out, %mac, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ct_wipe(%mac, %c32) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @quic_stateless_reset(%sec: !llvm.ptr, %cid: !llvm.ptr, %cl: i64, %trig: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c21 = arith.constant 21 : i64
    %c42 = arith.constant 42 : i64
    %c43 = arith.constant 43 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %t1 = arith.subi %trig, %c1 : i64
    %hi = arith.minsi %t1, %cap : i64
    %tiny = arith.cmpi slt, %hi, %c21 : i64
    cf.cond_br %tiny, ^none, ^build
  ^build:
    %small = arith.cmpi sle, %hi, %c42 : i64
    %len = scf.if %small -> (i64) {
      scf.yield %hi : i64
    } else {
      %one = arith.constant 1 : i32
      %rp = llvm.alloca %one x i64 {alignment = 8 : i64} : (i32) -> !llvm.ptr
      llvm.call @rng_bytes(%rp, %c8) : (!llvm.ptr, i64) -> ()
      %rv = llvm.load %rp {alignment = 8 : i64} : !llvm.ptr -> i64
      %span = arith.subi %hi, %c42 : i64
      %off = arith.remui %rv, %span : i64
      %l = arith.addi %c43, %off : i64
      scf.yield %l : i64
    }
    %rnd = arith.subi %len, %c16 : i64
    llvm.call @rng_bytes(%out, %rnd) : (!llvm.ptr, i64) -> ()
    %b = func.call @ld8(%out, %c0) : (!llvm.ptr, i64) -> i64
    %low = arith.andi %b, %c63 : i64
    %b0 = arith.ori %low, %c64 : i64
    func.call @st8(%out, %c0, %b0) : (!llvm.ptr, i64, i64) -> ()
    %tp = llvm.getelementptr %out[%rnd] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @quic_reset_token(%sec, %cid, %cl, %tp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    return %len : i64
  ^none:
    return %c0 : i64
  }

  func.func @quic_reset_match(%d: !llvm.ptr, %len: i64, %tok: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c21 = arith.constant 21 : i64
    %false = arith.constant false
    %ok = arith.cmpi sge, %len, %c21 : i64
    cf.cond_br %ok, ^cmp, ^no
  ^cmp:
    %at = arith.subi %len, %c16 : i64
    %tp = llvm.getelementptr %d[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %eq = llvm.call @ct_memeq(%tp, %tok, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r = arith.cmpi eq, %eq, %c1 : i64
    return %r : i1
  ^no:
    return %false : i1
  }
}
