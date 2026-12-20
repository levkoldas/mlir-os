// ChaCha20-Poly1305 AEAD (RFC 8439 §2.8), the cipher of crypto/aead.mlir
// contexts of kind chacha20poly1305 (key = the context state).
//
//   chacha20poly1305_seal(key, nonce, aad, aad_len, in, len, out) -> i32
//       out = ciphertext (len bytes) || tag (16 bytes); -1 when len exceeds
//       the 32-bit block counter ((2^32 - 1) * 64 bytes)
//   chacha20poly1305_open(key, nonce, aad, aad_len, in, len, out) -> i32
//       in = ciphertext || tag, len includes the tag; the tag is recomputed
//       and compared in constant time (ct_memeq) before decrypting;
//       0 = authentic (out holds len - 16 bytes), -1 = rejected (out
//       untouched)
//
// The one-time Poly1305 key is block 0 of ChaCha20(key, nonce); the
// payload uses blocks 1...  MAC input: aad || pad16 || ct || pad16 ||
// le64(aad_len) || le64(ct_len).  The one-time key and Poly1305 state are
// stack-resident and wiped before returning.  O(n) time, O(1) space.
module {
  llvm.func @chacha20_block(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr)
  llvm.func @chacha20_xor(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr)
  llvm.func @poly1305_init(!llvm.ptr, !llvm.ptr)
  llvm.func @poly1305_update(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @poly1305_pad16(!llvm.ptr)
  llvm.func @poly1305_final(!llvm.ptr, !llvm.ptr)
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ct_wipe(!llvm.ptr, i64)

  // Tag over aad and ciphertext.
  func.func private @cp_tag(%key: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %ct: !llvm.ptr, %clen: i64, %tag: !llvm.ptr) {
    %one = arith.constant 1 : i32
    %blk = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %stsz = layout.size @poly1305_state
    %st = llvm.alloca %stsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lens = llvm.alloca %one x !llvm.array<2 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %z32 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    llvm.call @chacha20_block(%blk, %key, %z32, %nonce) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> ()
    llvm.call @poly1305_init(%st, %blk) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%blk, %c64) : (!llvm.ptr, i64) -> ()
    llvm.call @poly1305_update(%st, %aad, %alen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_pad16(%st) : (!llvm.ptr) -> ()
    llvm.call @poly1305_update(%st, %ct, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_pad16(%st) : (!llvm.ptr) -> ()
    %l1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %alen, %lens {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %clen, %l1 {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @poly1305_update(%st, %lens, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_final(%st, %tag) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @chacha20poly1305_seal(%key: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i32 {
    %max = arith.constant 274877906880 : i64
    %ok = arith.cmpi ule, %len, %max : i64
    %r = scf.if %ok -> (i32) {
      %c1 = arith.constant 1 : i32
      llvm.call @chacha20_xor(%out, %in, %len, %key, %c1, %nonce) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr) -> ()
      %tag = llvm.getelementptr %out[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @cp_tag(%key, %nonce, %aad, %alen, %out, %len, %tag) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    } else {
      %m1 = arith.constant -1 : i32
      scf.yield %m1 : i32
    }
    return %r : i32
  }

  func.func @chacha20poly1305_open(%key: !llvm.ptr, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %max = arith.constant 274877906896 : i64
    %m1 = arith.constant -1 : i32
    %big = arith.cmpi uge, %len, %c16 : i64
    %small = arith.cmpi ule, %len, %max : i64
    %valid = arith.andi %big, %small : i1
    %r = scf.if %valid -> (i32) {
      %one = arith.constant 1 : i32
      %t = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
      %clen = arith.subi %len, %c16 : i64
      func.call @cp_tag(%key, %nonce, %aad, %alen, %in, %clen, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
      %rt = llvm.getelementptr %in[%clen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eq = llvm.call @ct_memeq(%t, %rt, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @ct_wipe(%t, %c16) : (!llvm.ptr, i64) -> ()
      %auth = arith.cmpi eq, %eq, %c1 : i64
      %rr = scf.if %auth -> (i32) {
        llvm.call @chacha20_xor(%out, %in, %clen, %key, %one, %nonce) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr) -> ()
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
}
