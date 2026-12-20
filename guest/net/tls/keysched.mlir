// TLS 1.3 key schedule primitives (RFC 8446 §7.1, §7.3, §4.4.1) over
// HKDF-SHA256 / HKDF-SHA384 (crypto/hmac.mlir).  The hash is named by its
// output length hl (32 or 48), which the cipher suite fixes:
//   0x1301 TLS_AES_128_GCM_SHA256        key 16, hl 32
//   0x1302 TLS_AES_256_GCM_SHA384        key 32, hl 48
//   0x1303 TLS_CHACHA20_POLY1305_SHA256  key 32, hl 32
//
//   tls_suite_hl(suite) -> 32 | 48 | 0 (unknown suite)
//   tls_suite_keylen(suite) -> 16 | 32 | 0
//   tls13_extract(hl, out[hl], salt, slen, ikm, ilen)
//       HKDF-Extract; ikm == null means hl zero bytes (the "0" of §7.1)
//   tls13_expand_label(hl, out, outlen, secret[hl], label, llen, ctx, clen)
//       -> 0 | -EINVAL (-22)
//       HKDF-Expand-Label: info = u16 outlen || u8 (6 + llen) || "tls13 " ||
//       label || u8 clen || ctx.  Rejected (nothing written) when the full
//       label exceeds 255 bytes, the context exceeds 255 bytes (the opaque
//       vectors' u8 length prefixes, §7.1), or outlen > 255 * hl.
//   tls13_derive_secret(hl, out[hl], secret[hl], label, llen, thash[hl]) -> 0 | -22
//   tls13_traffic_keys(suite, secret, key, iv[12]) -> 0 | -22
//       [sender]_write_key / _iv of §7.3
//   tls13_finished(hl, out[hl], base_secret, thash)
//       HMAC(HKDF-Expand-Label(base, "finished", "", hl), thash) (§4.4.4)
//   tls13_update_secret(hl, secret)        in place: "traffic upd" (§7.2)
//
// Transcript hash (§4.4.1), TLS_TH_BYTES = 416: a SHA-256 context at 0 and
// a SHA-384 context at 208, both fed every handshake message until the
// hash is fixed, so it can be read before the cipher suite is known
// (ClientHello, PSK binders); the word at 200 (past the 112-byte SHA-256
// context) is the fixed hash length, 0 while both run.
//   tls_th_init(th); tls_th_update(th, p, n)
//   tls_th_fix(th, hl)                     from now on only the hl hash is
//       fed (the handshake key schedule calls it once the suite and every
//       PSK binder are settled): the other one was serial waste over the
//       rest of the handshake, certificates included (parallel audit N2;
//       test_tls_th_fixed: 16 KiB in 116.5 us with both, 19.9 us fixed)
//   tls_th_hash(th, hl, out)               current hash; th unchanged
//   tls_th_hrr(th, hl)                     replace ClientHello1 by
//       message_hash = 0xFE 00 00 hl || Hash(ClientHello1) (§4.4.1)
//
// Every function is O(input) hashing; secrets on the stack are wiped.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @hkdf_extract(i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @hkdf_expand(i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @hmac_sha256(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @hmac_sha384(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @sha256_init(!llvm.ptr)
  func.func private @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha256_final(!llvm.ptr, !llvm.ptr)
  func.func private @sha384_init(!llvm.ptr)
  func.func private @sha512_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha384_final(!llvm.ptr, !llvm.ptr)

  llvm.mlir.global internal constant @prefix("tls13 ") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_key("key") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_iv("iv") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_finished("finished") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_upd("traffic upd") {addr_space = 0 : i32}

  func.func @tls_suite_hl(%suite: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %s1 = arith.constant 4865 : i64
    %s2 = arith.constant 4866 : i64
    %s3 = arith.constant 4867 : i64
    %a = arith.cmpi eq, %suite, %s1 : i64
    %b = arith.cmpi eq, %suite, %s2 : i64
    %c = arith.cmpi eq, %suite, %s3 : i64
    %ac = arith.ori %a, %c : i1
    %r0 = arith.select %b, %c48, %c0 : i64
    %r = arith.select %ac, %c32, %r0 : i64
    return %r : i64
  }

  func.func @tls_suite_keylen(%suite: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %s1 = arith.constant 4865 : i64
    %s2 = arith.constant 4866 : i64
    %s3 = arith.constant 4867 : i64
    %a = arith.cmpi eq, %suite, %s1 : i64
    %b = arith.cmpi eq, %suite, %s2 : i64
    %c = arith.cmpi eq, %suite, %s3 : i64
    %bc = arith.ori %b, %c : i1
    %r0 = arith.select %bc, %c32, %c0 : i64
    %r = arith.select %a, %c16, %r0 : i64
    return %r : i64
  }

  func.func @tls13_extract(%hl: i64, %out: !llvm.ptr, %salt: !llvm.ptr, %slen: i64, %ikm: !llvm.ptr, %ilen: i64) {
    %c48 = arith.constant 48 : i64
    %z8 = arith.constant 0 : i8
    %zeros = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %r0 = llvm.call @memset(%zeros, %z8, %c48) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %ii = llvm.ptrtoint %ikm : !llvm.ptr to i64
    %c0 = arith.constant 0 : i64
    %null = arith.cmpi eq, %ii, %c0 : i64
    %src = llvm.select %null, %zeros, %ikm : i1, !llvm.ptr
    %n = arith.select %null, %hl, %ilen : i64
    func.call @hkdf_extract(%hl, %out, %salt, %slen, %src, %n) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  func.func @tls13_expand_label(%hl: i64, %out: !llvm.ptr, %outlen: i64, %secret: !llvm.ptr, %label: !llvm.ptr, %llen: i64, %ctx: !llvm.ptr, %clen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c249 = arith.constant 249 : i64
    %c255 = arith.constant 255 : i64
    %c520 = arith.constant 520 : i64
    %einval = arith.constant -22 : i64
    %maxout = arith.muli %hl, %c255 : i64
    %b1 = arith.cmpi ugt, %llen, %c249 : i64
    %b2 = arith.cmpi ugt, %clen, %c255 : i64
    %b3 = arith.cmpi ugt, %outlen, %maxout : i64
    %b12 = arith.ori %b1, %b2 : i1
    %bad = arith.ori %b12, %b3 : i1
    cf.cond_br %bad, ^reject, ^build
  ^reject:
    return %einval : i64
  ^build:
    %info = llvm.alloca %c520 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %hi = arith.shrui %outlen, %c8 : i64
    %hi8 = arith.trunci %hi : i64 to i8
    %lo8 = arith.trunci %outlen : i64 to i8
    llvm.store %hi8, %info : i8, !llvm.ptr
    %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %lo8, %p1 : i8, !llvm.ptr
    %fl = arith.addi %llen, %c6 : i64
    %fl8 = arith.trunci %fl : i64 to i8
    %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %fl8, %p2 : i8, !llvm.ptr
    %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i8
    %pre = llvm.mlir.addressof @prefix : !llvm.ptr
    %r0 = llvm.call @memcpy(%p3, %pre, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p9 = llvm.getelementptr %info[9] : (!llvm.ptr) -> !llvm.ptr, i8
    %r1 = llvm.call @memcpy(%p9, %label, %llen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %coff = arith.addi %fl, %c3 : i64
    %pc = llvm.getelementptr %info[%coff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cl8 = arith.trunci %clen : i64 to i8
    llvm.store %cl8, %pc : i8, !llvm.ptr
    %doff = arith.addi %coff, %c1 : i64
    %pd = llvm.getelementptr %info[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r2 = llvm.call @memcpy(%pd, %ctx, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ilen = arith.addi %doff, %clen : i64
    %r = func.call @hkdf_expand(%hl, %out, %outlen, %secret, %info, %ilen) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %outlen : i64
    %res = arith.select %ok, %c0, %einval : i64
    return %res : i64
  }

  func.func @tls13_derive_secret(%hl: i64, %out: !llvm.ptr, %secret: !llvm.ptr, %label: !llvm.ptr, %llen: i64, %thash: !llvm.ptr) -> i64 {
    %r = func.call @tls13_expand_label(%hl, %out, %hl, %secret, %label, %llen, %thash, %hl) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @tls13_traffic_keys(%suite: i64, %secret: !llvm.ptr, %key: !llvm.ptr, %iv: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %hl = func.call @tls_suite_hl(%suite) : (i64) -> i64
    %kl = func.call @tls_suite_keylen(%suite) : (i64) -> i64
    %unk = arith.cmpi eq, %hl, %c0 : i64
    cf.cond_br %unk, ^bad, ^go
  ^bad:
    return %einval : i64
  ^go:
    %lk = llvm.mlir.addressof @l_key : !llvm.ptr
    %li = llvm.mlir.addressof @l_iv : !llvm.ptr
    %r1 = func.call @tls13_expand_label(%hl, %key, %kl, %secret, %lk, %c3, %lk, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r2 = func.call @tls13_expand_label(%hl, %iv, %c12, %secret, %li, %c2, %li, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r = arith.ori %r1, %r2 : i64
    return %r : i64
  }

  func.func @tls13_finished(%hl: i64, %out: !llvm.ptr, %base: !llvm.ptr, %thash: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %fk = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %lf = llvm.mlir.addressof @l_finished : !llvm.ptr
    %r = func.call @tls13_expand_label(%hl, %fk, %hl, %base, %lf, %c8, %lf, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %is256 = arith.cmpi eq, %hl, %c32 : i64
    scf.if %is256 {
      func.call @hmac_sha256(%out, %fk, %hl, %thash, %hl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    } else {
      func.call @hmac_sha384(%out, %fk, %hl, %thash, %hl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    llvm.call @ct_wipe(%fk, %c48) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @tls13_update_secret(%hl: i64, %secret: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c11 = arith.constant 11 : i64
    %c48 = arith.constant 48 : i64
    %nx = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %lu = llvm.mlir.addressof @l_upd : !llvm.ptr
    %r = func.call @tls13_expand_label(%hl, %nx, %hl, %secret, %lu, %c11, %lu, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %m = llvm.call @memcpy(%secret, %nx, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ct_wipe(%nx, %c48) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  func.func @tls_th_init(%th: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c208 = arith.constant 208 : i64
    %t2 = llvm.getelementptr %th[%c208] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @sha256_init(%th) : (!llvm.ptr) -> ()
    func.call @sha384_init(%t2) : (!llvm.ptr) -> ()
    %fp = llvm.getelementptr %th[200] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %c0, %fp : i64, !llvm.ptr
    return
  }

  func.func @tls_th_fix(%th: !llvm.ptr, %hl: i64) {
    %fp = llvm.getelementptr %th[200] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %hl, %fp : i64, !llvm.ptr
    return
  }

  func.func @tls_th_update(%th: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c208 = arith.constant 208 : i64
    %t2 = llvm.getelementptr %th[%c208] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fp = llvm.getelementptr %th[200] : (!llvm.ptr) -> !llvm.ptr, i8
    %fixed = llvm.load %fp : !llvm.ptr -> i64
    %no256 = arith.cmpi eq, %fixed, %c48 : i64
    %no384 = arith.cmpi eq, %fixed, %c32 : i64
    scf.if %no256 {
    } else {
      func.call @sha256_update(%th, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    scf.if %no384 {
    } else {
      func.call @sha512_update(%t2, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @tls_th_hash(%th: !llvm.ptr, %hl: i64, %out: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %c208 = arith.constant 208 : i64
    %ctx = llvm.alloca %c208 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %is256 = arith.cmpi eq, %hl, %c32 : i64
    scf.if %is256 {
      %r = llvm.call @memcpy(%ctx, %th, %c208) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @sha256_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %t2 = llvm.getelementptr %th[%c208] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @memcpy(%ctx, %t2, %c208) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @sha384_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func @tls_th_hrr(%th: !llvm.ptr, %hl: i64) {
    %c4 = arith.constant 4 : i64
    %c52 = arith.constant 52 : i64
    %buf = llvm.alloca %c52 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %h = llvm.getelementptr %buf[4] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @tls_th_hash(%th, %hl, %h) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %fe = arith.constant -2 : i8
    %z = arith.constant 0 : i8
    llvm.store %fe, %buf : i8, !llvm.ptr
    %b1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %z, %b1 : i8, !llvm.ptr
    %b2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %z, %b2 : i8, !llvm.ptr
    %b3 = llvm.getelementptr %buf[3] : (!llvm.ptr) -> !llvm.ptr, i8
    %hl8 = arith.trunci %hl : i64 to i8
    llvm.store %hl8, %b3 : i8, !llvm.ptr
    func.call @tls_th_init(%th) : (!llvm.ptr) -> ()
    %n = arith.addi %hl, %c4 : i64
    func.call @tls_th_update(%th, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
}
