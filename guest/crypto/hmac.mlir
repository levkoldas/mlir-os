// HMAC (RFC 2104 / FIPS 198-1) and HKDF (RFC 5869) over SHA-256 and
// SHA-384, the hashes of the TLS 1.3 cipher suites.  All streaming: no
// input length limits and no buffers sized by input.  The hash is named by
// its digest length hl: 32 = SHA-256, 48 = SHA-384.
//
//   hmac_sha256(out32, key, klen, msg, mlen)
//   hmac_sha384(out48, key, klen, msg, mlen)
//   hkdf_extract(hl, prk[hl], salt, slen, ikm, ilen)
//   hkdf_expand(hl, okm, L, prk[hl], info, infolen) -> L, or -1 if L > 255*hl
//   hkdf_sha256(okm, L, salt, slen, ikm, ilen, info, infolen) -> as expand
//
// The key is absorbed once into an inner and an outer hash context (each
// 208 bytes, large enough for either digest); every MAC then copies those
// contexts, so HKDF costs two compressions per HMAC block.  Time O(n) in
// the message, O(L) for HKDF.  Key material on the stack is wiped before
// return.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @sha256_init(!llvm.ptr)
  func.func private @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha256_final(!llvm.ptr, !llvm.ptr)
  func.func private @sha512_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha384_init(!llvm.ptr)
  func.func private @sha384_final(!llvm.ptr, !llvm.ptr)

  // Hash selection by digest length %hl (32 or 48).  SHA-384 shares the
  // SHA-512 compression and update.
  func.func private @h_init(%hl: i64, %ctx: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %is256 = arith.cmpi eq, %hl, %c32 : i64
    scf.if %is256 {
      func.call @sha256_init(%ctx) : (!llvm.ptr) -> ()
    } else {
      func.call @sha384_init(%ctx) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func private @h_update(%hl: i64, %ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c32 = arith.constant 32 : i64
    %is256 = arith.cmpi eq, %hl, %c32 : i64
    scf.if %is256 {
      func.call @sha256_update(%ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      func.call @sha512_update(%ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }
  func.func private @h_final(%hl: i64, %ctx: !llvm.ptr, %out: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %is256 = arith.cmpi eq, %hl, %c32 : i64
    scf.if %is256 {
      func.call @sha256_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @sha384_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }
  func.func private @h_block(%hl: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %is256 = arith.cmpi eq, %hl, %c32 : i64
    %b = arith.select %is256, %c64, %c128 : i64
    return %b : i64
  }

  // Absorbs (K' xor ipad) into %ictx and (K' xor opad) into %octx.
  func.func private @hmac_key(%hl: i64, %ictx: !llvm.ptr, %octx: !llvm.ptr, %key: !llvm.ptr, %klen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %z = arith.constant 0 : i8
    %ipad = arith.constant 54 : i8
    %opad = arith.constant 92 : i8
    %kb = llvm.alloca %c128 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %pad = llvm.alloca %c128 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %r0 = llvm.call @memset(%kb, %z, %c128) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %bsz = func.call @h_block(%hl) : (i64) -> i64
    %long = arith.cmpi ugt, %klen, %bsz : i64
    scf.if %long {
      func.call @h_init(%hl, %ictx) : (i64, !llvm.ptr) -> ()
      func.call @h_update(%hl, %ictx, %key, %klen) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @h_final(%hl, %ictx, %kb) : (i64, !llvm.ptr, !llvm.ptr) -> ()
    } else {
      %r = llvm.call @memcpy(%kb, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    scf.for %i = %c0 to %bsz step %c1 : i64 {
      %kp = llvm.getelementptr %kb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pp = llvm.getelementptr %pad[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kv = llvm.load %kp : !llvm.ptr -> i8
      %x = arith.xori %kv, %ipad : i8
      llvm.store %x, %pp : i8, !llvm.ptr
    }
    func.call @h_init(%hl, %ictx) : (i64, !llvm.ptr) -> ()
    func.call @h_update(%hl, %ictx, %pad, %bsz) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %i = %c0 to %bsz step %c1 : i64 {
      %kp = llvm.getelementptr %kb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pp = llvm.getelementptr %pad[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kv = llvm.load %kp : !llvm.ptr -> i8
      %x = arith.xori %kv, %opad : i8
      llvm.store %x, %pp : i8, !llvm.ptr
    }
    func.call @h_init(%hl, %octx) : (i64, !llvm.ptr) -> ()
    func.call @h_update(%hl, %octx, %pad, %bsz) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%kb, %c128) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%pad, %c128) : (!llvm.ptr, i64) -> ()
    return
  }

  // %out = HMAC over the concatenation m1 || m2 || m3 with the keyed
  // contexts (left untouched for reuse).
  func.func private @hmac_with(%hl: i64, %ictx: !llvm.ptr, %octx: !llvm.ptr, %m1: !llvm.ptr, %n1: i64, %m2: !llvm.ptr, %n2: i64, %m3: !llvm.ptr, %n3: i64, %out: !llvm.ptr) {
    %c64 = arith.constant 64 : i64
    %c208 = arith.constant 208 : i64
    %z = arith.constant 0 : i8
    %ctx = llvm.alloca %c208 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ih = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %r0 = llvm.call @memcpy(%ctx, %ictx, %c208) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @h_update(%hl, %ctx, %m1, %n1) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @h_update(%hl, %ctx, %m2, %n2) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @h_update(%hl, %ctx, %m3, %n3) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @h_final(%hl, %ctx, %ih) : (i64, !llvm.ptr, !llvm.ptr) -> ()
    %r1 = llvm.call @memcpy(%ctx, %octx, %c208) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @h_update(%hl, %ctx, %ih, %hl) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @h_final(%hl, %ctx, %out) : (i64, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%ih, %c64) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @hmac(%hl: i64, %out: !llvm.ptr, %key: !llvm.ptr, %klen: i64, %msg: !llvm.ptr, %mlen: i64) {
    %c0 = arith.constant 0 : i64
    %c208 = arith.constant 208 : i64
    %z = arith.constant 0 : i8
    %ictx = llvm.alloca %c208 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %octx = llvm.alloca %c208 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @hmac_key(%hl, %ictx, %octx, %key, %klen) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @hmac_with(%hl, %ictx, %octx, %msg, %mlen, %msg, %c0, %msg, %c0, %out) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%ictx, %c208) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%octx, %c208) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @hmac_sha256(%out: !llvm.ptr, %key: !llvm.ptr, %klen: i64, %msg: !llvm.ptr, %mlen: i64) {
    %f = arith.constant 32 : i64
    func.call @hmac(%f, %out, %key, %klen, %msg, %mlen) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  func.func @hmac_sha384(%out: !llvm.ptr, %key: !llvm.ptr, %klen: i64, %msg: !llvm.ptr, %mlen: i64) {
    %t = arith.constant 48 : i64
    func.call @hmac(%t, %out, %key, %klen, %msg, %mlen) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // PRK = HMAC-Hash(salt, IKM).  An empty salt is HashLen zero bytes,
  // which HMAC's zero padding of the key already provides.
  func.func @hkdf_extract(%hl: i64, %prk: !llvm.ptr, %salt: !llvm.ptr, %slen: i64, %ikm: !llvm.ptr, %ilen: i64) {
    func.call @hmac(%hl, %prk, %salt, %slen, %ikm, %ilen) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // OKM = first L bytes of T(1) || T(2) || ..., T(i) = HMAC(PRK, T(i-1) ||
  // info || i).  Returns L, or -1 (nothing written) when L > 255 * hl.
  func.func @hkdf_expand(%hl: i64, %okm: !llvm.ptr, %len: i64, %prk: !llvm.ptr, %info: !llvm.ptr, %ilen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %c208 = arith.constant 208 : i64
    %neg = arith.constant -1 : i64
    %z = arith.constant 0 : i8
    %max = arith.muli %hl, %c255 : i64
    %toolong = arith.cmpi ugt, %len, %max : i64
    %res = scf.if %toolong -> (i64) {
      scf.yield %neg : i64
    } else {
      %ictx = llvm.alloca %c208 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %octx = llvm.alloca %c208 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %t = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %ctr = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
      func.call @hmac_key(%hl, %ictx, %octx, %prk, %hl) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %lr = arith.addi %len, %hl : i64
      %lr1 = arith.subi %lr, %c1 : i64
      %nblk = arith.divui %lr1, %hl : i64
      scf.for %i = %c0 to %nblk step %c1 : i64 {
        %i1 = arith.addi %i, %c1 : i64
        %b = arith.trunci %i1 : i64 to i8
        llvm.store %b, %ctr : i8, !llvm.ptr
        %first = arith.cmpi eq, %i, %c0 : i64
        %plen = arith.select %first, %c0, %hl : i64
        func.call @hmac_with(%hl, %ictx, %octx, %t, %plen, %info, %ilen, %ctr, %c1, %t) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
        %off = arith.muli %i, %hl : i64
        %left = arith.subi %len, %off : i64
        %n = arith.minui %left, %hl : i64
        %dst = llvm.getelementptr %okm[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %r = llvm.call @memcpy(%dst, %t, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      llvm.call @ct_wipe(%ictx, %c208) : (!llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%octx, %c208) : (!llvm.ptr, i64) -> ()
      llvm.call @ct_wipe(%t, %c64) : (!llvm.ptr, i64) -> ()
      scf.yield %len : i64
    }
    return %res : i64
  }

  func.func @hkdf_sha256(%okm: !llvm.ptr, %len: i64, %salt: !llvm.ptr, %slen: i64, %ikm: !llvm.ptr, %ilen: i64, %info: !llvm.ptr, %infolen: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %z = arith.constant 0 : i8
    %prk = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @hkdf_extract(%c32, %prk, %salt, %slen, %ikm, %ilen) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %r = func.call @hkdf_expand(%c32, %okm, %len, %prk, %info, %infolen) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @ct_wipe(%prk, %c32) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }
}
