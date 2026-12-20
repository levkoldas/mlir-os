// Keyed AEAD contexts: the guest side of algo.aead_init / aead_seal /
// aead_open / aead_free (compiler/lib/Conversion/LowerLibrary.cpp).
//
// A context (@aead_ctx, guest/layout/aead.mlir) records its kind and the
// key-derived state, computed once in aead_new: for AES-GCM (NIST SP
// 800-38D, crypto/gcm.mlir) the AES round keys and the GHASH powers
// H^1..H^8, which a one-shot interface would recompute per message (11-15
// AES rounds of key expansion plus seven 128-bit carry-less
// multiplications); for ChaCha20-Poly1305 (RFC 8439, crypto/chacha_poly.mlir)
// the 256-bit key, since every message derives its own Poly1305 key.  The
// context also keeps the raw key and the virtio-crypto encrypt and decrypt
// sessions that crypto/offload.mlir creates for it when a seal or open
// batch goes to the device (aead_free destroys them).  The allocation is sized to the kind (440 or
// 96 bytes) and wiped when freed.
//
//   aead_new(kind, key) -> ctx | null (out of memory or unknown kind)
//       kind 0 aes128gcm (16-byte key), 1 aes256gcm (32), 2
//       chacha20poly1305 (32)
//   aead_seal(ctx, nonce, aad, aad_len, in, len, out) -> i32
//       out = ciphertext (len bytes) || tag (16 bytes); -1 when len
//       exceeds the cipher's counter space
//   aead_open(ctx, nonce, aad, aad_len, in, len, out) -> i32
//       in = ciphertext || tag (len includes the tag); the tag is checked
//       in constant time first; 0 = authentic (out holds len - 16 bytes),
//       -1 = rejected (out untouched)
//   aead_free(ctx)              wipe and free (destroying a device session
//                               first); null is ignored
//
// Cost: aead_new O(1) (one key expansion and table); seal/open O(len) plus
// one branch on the kind.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @gcm_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @gcm_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @gcm_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @chacha20poly1305_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @chacha20poly1305_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @aead_offload_release(!llvm.ptr)

  // Bytes of a context of this kind.
  func.func private @ctx_bytes(%kind: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %head = layout.offset @aead_ctx::@state
    %gcm = layout.constant @GCM_CTX_BYTES
    %cha = layout.constant @CHACHA_KEY_BYTES
    %ischa = arith.cmpi eq, %kind, %c2 : i64
    %st = arith.select %ischa, %cha, %gcm : i64
    %n = arith.addi %head, %st : i64
    return %n : i64
  }

  func.func @aead_new(%kind: i64, %key: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %known = arith.cmpi ule, %kind, %c2 : i64
    cf.cond_br %known, ^alloc, ^ret(%null : !llvm.ptr)
  ^alloc:
    %n = func.call @ctx_bytes(%kind) : (i64) -> i64
    %ctx = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %ctx, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%null : !llvm.ptr), ^key
  ^key:
    layout.store %kind, %ctx, @aead_ctx::@kind : i64, !llvm.ptr
    %is128 = arith.cmpi eq, %kind, %c0 : i64
    %klen = arith.select %is128, %c16, %c32 : i64
    layout.store %klen, %ctx, @aead_ctx::@key_len : i64, !llvm.ptr
    %raw = layout.addr %ctx, @aead_ctx::@key : !llvm.ptr
    %mk = llvm.call @memcpy(%raw, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %m1 = arith.constant -1 : i64
    %c1 = arith.constant 1 : i64
    layout.store %m1, %ctx, @aead_ctx::@dev_sess[%c0] : i64, !llvm.ptr
    layout.store %m1, %ctx, @aead_ctx::@dev_sess[%c1] : i64, !llvm.ptr
    %st = layout.addr %ctx, @aead_ctx::@state : !llvm.ptr
    %ischa = arith.cmpi eq, %kind, %c2 : i64
    cf.cond_br %ischa, ^chacha, ^gcm
  ^chacha:
    %m = llvm.call @memcpy(%st, %key, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^ret(%ctx : !llvm.ptr)
  ^gcm:
    %g = func.call @gcm_init(%st, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %g, %c0 : i64
    cf.cond_br %ok, ^ret(%ctx : !llvm.ptr), ^bad
  ^bad:
    func.call @aead_free(%ctx) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @aead_seal(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i32 {
    %c2 = arith.constant 2 : i64
    %kind = layout.load %ctx, @aead_ctx::@kind : !llvm.ptr -> i64
    %st = layout.addr %ctx, @aead_ctx::@state : !llvm.ptr
    %ischa = arith.cmpi eq, %kind, %c2 : i64
    %r = scf.if %ischa -> (i32) {
      %x = func.call @chacha20poly1305_seal(%st, %nonce, %aad, %alen, %in, %len, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      scf.yield %x : i32
    } else {
      %x = func.call @gcm_seal(%st, %nonce, %aad, %alen, %in, %len, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      scf.yield %x : i32
    }
    return %r : i32
  }

  func.func @aead_open(%ctx: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i32 {
    %c2 = arith.constant 2 : i64
    %kind = layout.load %ctx, @aead_ctx::@kind : !llvm.ptr -> i64
    %st = layout.addr %ctx, @aead_ctx::@state : !llvm.ptr
    %ischa = arith.cmpi eq, %kind, %c2 : i64
    %r = scf.if %ischa -> (i32) {
      %x = func.call @chacha20poly1305_open(%st, %nonce, %aad, %alen, %in, %len, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      scf.yield %x : i32
    } else {
      %x = func.call @gcm_open(%st, %nonce, %aad, %alen, %in, %len, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      scf.yield %x : i32
    }
    return %r : i32
  }

  func.func @aead_free(%ctx: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %ctx, %null : !llvm.ptr
    scf.if %some {
      func.call @aead_offload_release(%ctx) : (!llvm.ptr) -> ()
      %kind = layout.load %ctx, @aead_ctx::@kind : !llvm.ptr -> i64
      %n = func.call @ctx_bytes(%kind) : (i64) -> i64
      llvm.call @ct_wipe(%ctx, %n) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%ctx) : (!llvm.ptr) -> ()
    }
    return
  }
}
