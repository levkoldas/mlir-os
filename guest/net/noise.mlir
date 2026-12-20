// The Noise Protocol Framework (revision 34, T. Perrin 2018) for
// Noise_IK_25519_ChaChaPoly_SHA256: DH = X25519 (RFC 7748, §12.1), cipher
// = ChaCha20-Poly1305 (RFC 8439, §12.3) with the 96-bit nonce 0^32 ||
// LE64(n), hash = SHA-256 (§12.5), HKDF from HMAC-SHA256 (§4.3).
//
// CipherState (§5.1), @noise_cs in guest/layout/noise.mlir: k, n, has_key
// and the AEAD context of k (algo.aead_init), built on first use and
// released when k changes.  A CipherState starts zeroed (or from
// noise_ik_init / noise_split) and is released with noise_cs_clear.
//   noise_aead_seal(ctx, n, ad, adlen, pt, len, out) -> len + 16 | -12
//   noise_aead_open(ctx, n, ad, adlen, ct, len, out) -> len - 16 | -EBADMSG
//       ENCRYPT/DECRYPT(k, n, ad, ...) of §4.2 with an explicit nonce, the
//       transport form of §11.4 (out may equal the input); ctx is a
//       chacha20poly1305 algo.aead_init context of k (noise_cs_take_aead)
//   noise_cs_init(cs, k32)            InitializeKey: n = 0
//   noise_cs_clear(cs)                release the context, wipe
//   noise_cs_take_aead(cs) -> ctx | null   the context of k, now owned by
//       the caller (cs keeps k and builds a new context if used again)
//   noise_cs_encrypt(cs, ad, adlen, pt, len, out) -> len + 16 | -EOVERFLOW
//   noise_cs_decrypt(cs, ad, adlen, ct, len, out) -> len - 16 | -EBADMSG |
//       -EOVERFLOW | -ENOMEM   EncryptWithAd/DecryptWithAd: without a key
//       the data is copied; n = 2^64 - 1 is reserved and refused; a failed
//       decryption leaves n unchanged
//
// HandshakeState (§5.2-§5.3) for pattern IK (§7.5):
//     <- s
//     ...
//     -> e, es, s, ss
//     <- e, ee, se
// @noise_hs (guest/layout/noise.mlir): CipherState, ck, h, s (private,
// public), e (private, public), rs, re, initiator, ephemeral provided.
// noise_ik_init overwrites hs: release a used one with noise_hs_wipe first.
//   noise_ik_init(hs, initiator, prologue, plen, s_priv32, rs32|null,
//       e_priv32|null) -> 0 | -EINVAL   Initialize: h = protocol name (it is
//       exactly HASHLEN bytes, so not hashed), ck = h, MixHash(prologue),
//       then the pre-message: MixHash(rs) (initiator; rs required) or
//       MixHash(s.public) (responder).  A null e draws the ephemeral key
//       from rng_bytes when its token is written (fixed keys for test
//       vectors only).
//   noise_ik_write1(hs, payload, plen, out) -> 96 + plen | err   initiator
//   noise_ik_read1(hs, msg, len, payload_out) -> len - 96 | err  responder;
//       afterwards noise_hs_remote_static(hs) is the initiator's key
//   noise_ik_write2(hs, payload, plen, out) -> 48 + plen | err   responder
//   noise_ik_read2(hs, msg, len, payload_out) -> len - 48 | err  initiator
//   noise_split(hs, send_cs, recv_cs)   Split(): c1 carries initiator ->
//       responder, c2 the reverse; assigned by role
//   noise_hs_remote_static(hs) -> rs (32 B)
//   noise_hs_copy(dst, src)           dst = src without sharing src's AEAD
//       context
//   noise_hs_wipe(hs)                 release the context, wipe
// Message 1: e (32) || ENC(s) (48) || ENC(payload) (plen + 16).
// Message 2: e (32) || ENC(payload) (plen + 16).
// Errors: -EINVAL short message or an all-zero DH output (small-order
// public key, RFC 7748 §6.1; §12.1 permits aborting), -EBADMSG
// authentication failure.  A failed read leaves the state unusable; callers
// discard it.  MixKey runs HKDF(ck, dh, 2) as HKDF-SHA256 with salt ck,
// IKM dh, empty info and L = 64, which is the same construction.  Key
// material on the stack is wiped.  Each message costs 2 X25519 operations
// (3 when an ephemeral key is generated; the initiator's message 1 also
// computes s.pub) plus O(len) AEAD/hash work.
//
// Forks (parallel audit A11; the shared fork rule of docs/SPEC.md §19.6):
// the independent X25519 operations of a message (about 40 us each) run as
// one work.parallel_for over the operation index with grain 1, which lazy
// splitting runs inline on one CPU or a crowded deque.  write1: e.pub,
// es = DH(e, rs), s.pub, ss = DH(s, rs); write2: e.pub, ee, se; read2: ee,
// se.  read1 stays ordered: ss needs rs, which is decrypted under the key
// es yields.  The transcript absorbs the results in the pattern's order,
// so every message is the serial one byte for byte (the cacophony vector
// test and test_noise_ik_fork).
// Static-static cache (WireGuard precomputes the static-static DH per peer:
// Donenfeld, NDSS 2017): ss = DH(s, rs) and s.pub are constant per (local key,
// peer), so they are kept in a 64-entry direct-mapped table (8 KiB; the
// transport's peer limit is 64) keyed by rs and fp = SHA-256(protocol
// name || s_priv)[0, 16) (the private key itself is not stored).  Entries
// are seqlocks (Lameter, "Effective synchronization on Linux/NUMA
// systems", 2005): a reader copies the words with atomic loads between two
// loads of an even version, a writer claims the entry by CAS of the
// version to odd and publishes at the next even value; readers never wait
// and a busy entry is simply not written.  A repeated handshake with a
// known peer thus saves one X25519 on each side (and s.pub on the
// initiator); a peer's chosen rs can only evict entries, never change the
// ss of another (rs, fp), which is compared in full.  Measured (4 vCPUs
// pinned under SCHED_RR, 3 boots): message 1 serial 660 / 691 / 612 us,
// forked with a cold cache 515 / 402 / 468 us, with the cache 213 / 215 /
// 303 us; message 2 (medians of 6 boots) written in 141 us against 321 us
// for its three X25519 operations one after another, read in 126 us
// against 214 us (docs/SPEC.md §19.6).
// The entries are their own seqlocks rather than a net/seqtab.mlir table
// on purpose: a seqtab key is one 64-bit word and its writers serialise
// on the table lock so that no update is lost (ARP's merge rule), while
// here the key is 48 bytes (rs || fp) compared in full and an update may
// be dropped (the cache only saves work), so a writer that finds the
// entry busy skips it instead of waiting: no lock on the handshake path.
module {
  llvm.mlir.global internal constant @protocol_name("Noise_IK_25519_ChaChaPoly_SHA256")
  llvm.mlir.global internal constant @zeros32(dense<0> : tensor<32xi8>) {alignment = 16 : i64} : !llvm.array<32 x i8>
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @sha256_init(!llvm.ptr)
  llvm.func @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @sha256_final(!llvm.ptr, !llvm.ptr)
  llvm.func @hkdf_sha256(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @x25519(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @x25519_base(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  // Static-static cache (header): 64 entries of 16 words {version, rs[32],
  // fp[16], s_pub[32], ss[32], pad}.
  llvm.mlir.global internal @ss_cache(dense<0> : tensor<1024xi64>) {alignment = 64 : i64} : !llvm.array<1024 x i64>

  // 0^32 || LE64(n) (§12.3).
  func.func private @nonce12(%buf: !llvm.ptr, %n: i64) {
    %z = arith.constant 0 : i32
    llvm.store %z, %buf {alignment = 1 : i64} : i32, !llvm.ptr
    %p = llvm.getelementptr %buf[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %n, %p {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  //===-- CipherState ---------------------------------------------------===//

  func.func @noise_aead_seal(%ctx: !llvm.ptr, %n: i64, %ad: !llvm.ptr, %adlen: i64, %pt: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %nb = llvm.alloca %c1 x !llvm.array<12 x i8> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @nonce12(%nb, %n) : (!llvm.ptr, i64) -> ()
    %ok = algo.aead_seal %ctx, %nb, %ad, %adlen, %pt, %len, %out
    %n16 = arith.addi %len, %c16 : i64
    // Only a length beyond ChaCha20's 2^38-byte limit fails; Noise messages
    // are at most 65535 bytes (§3).
    %ebig = arith.constant -90 : i64
    %r = arith.select %ok, %n16, %ebig : i64
    return %r : i64
  }

  func.func @noise_aead_open(%ctx: !llvm.ptr, %n: i64, %ad: !llvm.ptr, %adlen: i64, %ct: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %ebadmsg = arith.constant -74 : i64
    %nb = llvm.alloca %c1 x !llvm.array<12 x i8> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    func.call @nonce12(%nb, %n) : (!llvm.ptr, i64) -> ()
    %ok = algo.aead_open %ctx, %nb, %ad, %adlen, %ct, %len, %out
    %pl = arith.subi %len, %c16 : i64
    %v = arith.select %ok, %pl, %ebadmsg : i64
    return %v : i64
  }

  // The AEAD context of cs's key, built on first use; null when out of
  // memory.
  func.func private @cs_aead(%cs: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %have = layout.load %cs, @noise_cs::@aead : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %have, %null : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      %kp = layout.addr %cs, @noise_cs::@k : !llvm.ptr
      %ctx = algo.aead_init chacha20poly1305 %kp
      layout.store %ctx, %cs, @noise_cs::@aead : !llvm.ptr, !llvm.ptr
      scf.yield %ctx : !llvm.ptr
    } else {
      scf.yield %have : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Releases the context of the old key (k is about to change).
  func.func private @cs_drop_aead(%cs: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %ctx = layout.load %cs, @noise_cs::@aead : !llvm.ptr -> !llvm.ptr
    algo.aead_free %ctx
    layout.store %null, %cs, @noise_cs::@aead : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @noise_cs_init(%cs: !llvm.ptr, %k: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    func.call @cs_drop_aead(%cs) : (!llvm.ptr) -> ()
    %kp = layout.addr %cs, @noise_cs::@k : !llvm.ptr
    %u = llvm.call @memcpy(%kp, %k, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %c0, %cs, @noise_cs::@n : i64, !llvm.ptr
    layout.store %c1, %cs, @noise_cs::@has_key : i64, !llvm.ptr
    return
  }

  func.func @noise_cs_clear(%cs: !llvm.ptr) {
    func.call @cs_drop_aead(%cs) : (!llvm.ptr) -> ()
    %n = layout.size @noise_cs
    llvm.call @ct_wipe(%cs, %n) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @noise_cs_take_aead(%cs: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %ctx = func.call @cs_aead(%cs) : (!llvm.ptr) -> !llvm.ptr
    layout.store %null, %cs, @noise_cs::@aead : !llvm.ptr, !llvm.ptr
    return %ctx : !llvm.ptr
  }

  func.func @noise_cs_encrypt(%cs: !llvm.ptr, %ad: !llvm.ptr, %adlen: i64, %pt: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant -1 : i64
    %eoverflow = arith.constant -75 : i64
    %has = layout.load %cs, @noise_cs::@has_key : !llvm.ptr -> i64
    %keyed = arith.cmpi ne, %has, %c0 : i64
    %r = scf.if %keyed -> (i64) {
      %n = layout.load %cs, @noise_cs::@n : !llvm.ptr -> i64
      %spent = arith.cmpi eq, %n, %max : i64
      %v = scf.if %spent -> (i64) {
        scf.yield %eoverflow : i64
      } else {
        %ctx = func.call @cs_aead(%cs) : (!llvm.ptr) -> !llvm.ptr
        %null = llvm.mlir.zero : !llvm.ptr
        %oom = llvm.icmp "eq" %ctx, %null : !llvm.ptr
        %enomem = arith.constant -12 : i64
        %w = scf.if %oom -> (i64) {
          scf.yield %enomem : i64
        } else {
          %x = func.call @noise_aead_seal(%ctx, %n, %ad, %adlen, %pt, %len, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %n1 = arith.addi %n, %c1 : i64
          layout.store %n1, %cs, @noise_cs::@n : i64, !llvm.ptr
          scf.yield %x : i64
        }
        scf.yield %w : i64
      }
      scf.yield %v : i64
    } else {
      %u = llvm.call @memcpy(%out, %pt, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %len : i64
    }
    return %r : i64
  }

  func.func @noise_cs_decrypt(%cs: !llvm.ptr, %ad: !llvm.ptr, %adlen: i64, %ct: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant -1 : i64
    %eoverflow = arith.constant -75 : i64
    %has = layout.load %cs, @noise_cs::@has_key : !llvm.ptr -> i64
    %keyed = arith.cmpi ne, %has, %c0 : i64
    %r = scf.if %keyed -> (i64) {
      %n = layout.load %cs, @noise_cs::@n : !llvm.ptr -> i64
      %spent = arith.cmpi eq, %n, %max : i64
      %v = scf.if %spent -> (i64) {
        scf.yield %eoverflow : i64
      } else {
        %ctx = func.call @cs_aead(%cs) : (!llvm.ptr) -> !llvm.ptr
        %null = llvm.mlir.zero : !llvm.ptr
        %oom = llvm.icmp "eq" %ctx, %null : !llvm.ptr
        %enomem = arith.constant -12 : i64
        %w = scf.if %oom -> (i64) {
          scf.yield %enomem : i64
        } else {
          %x = func.call @noise_aead_open(%ctx, %n, %ad, %adlen, %ct, %len, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %ok = arith.cmpi sge, %x, %c0 : i64
          scf.if %ok {
            %n1 = arith.addi %n, %c1 : i64
            layout.store %n1, %cs, @noise_cs::@n : i64, !llvm.ptr
          }
          scf.yield %x : i64
        }
        scf.yield %w : i64
      }
      scf.yield %v : i64
    } else {
      %u = llvm.call @memcpy(%out, %ct, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %len : i64
    }
    return %r : i64
  }

  //===-- SymmetricState ------------------------------------------------===//

  // out = HASH(h || data); out may equal h.
  func.func private @hash2(%out: !llvm.ptr, %h: !llvm.ptr, %d: !llvm.ptr, %n: i64) {
    %c32 = arith.constant 32 : i64
    %c112 = arith.constant 112 : i64
    %ctx = llvm.alloca %c112 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    llvm.call @sha256_init(%ctx) : (!llvm.ptr) -> ()
    llvm.call @sha256_update(%ctx, %h, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @sha256_update(%ctx, %d, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @sha256_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func private @mix_hash(%hs: !llvm.ptr, %d: !llvm.ptr, %n: i64) {
    %h = layout.addr %hs, @noise_hs::@h : !llvm.ptr
    func.call @hash2(%h, %h, %d, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // ck, temp_k = HKDF(ck, ikm, 2); InitializeKey(temp_k).
  func.func private @mix_key(%hs: !llvm.ptr, %ikm: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c0 = arith.constant 0 : i64
    %okm = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ck = layout.addr %hs, @noise_hs::@ck : !llvm.ptr
    %l = llvm.call @hkdf_sha256(%okm, %c64, %ck, %c32, %ikm, %c32, %ck, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %u = llvm.call @memcpy(%ck, %okm, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %k = llvm.getelementptr %okm[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hcs = layout.addr %hs, @noise_hs::@cs : !llvm.ptr
    func.call @noise_cs_init(%hcs, %k) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%okm, %c64) : (!llvm.ptr, i64) -> ()
    return
  }

  // MixKey(DH(sk, pk)), both keys inside hs -> 0 | -EINVAL (all-zero output).
  func.func private @mix_dh(%hs: !llvm.ptr, %sk: !llvm.ptr, %pk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %einval = arith.constant -22 : i64
    %d = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ok = llvm.call @x25519(%d, %sk, %pk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %good = arith.cmpi eq, %ok, %c1 : i64
    %r = scf.if %good -> (i64) {
      func.call @mix_key(%hs, %d) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    llvm.call @ct_wipe(%d, %c32) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // EncryptAndHash: out = EncryptWithAd(h, pt); MixHash(out).
  func.func private @enc_hash(%hs: !llvm.ptr, %pt: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %h = layout.addr %hs, @noise_hs::@h : !llvm.ptr
    %hcs = layout.addr %hs, @noise_hs::@cs : !llvm.ptr
    %x = func.call @noise_cs_encrypt(%hcs, %h, %c32, %pt, %n, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %x, %c0 : i64
    scf.if %ok {
      func.call @mix_hash(%hs, %out, %x) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return %x : i64
  }

  // DecryptAndHash: out = DecryptWithAd(h, ct); MixHash(ct).  The new h is
  // computed first, so out may equal ct.
  func.func private @dec_hash(%hs: !llvm.ptr, %ct: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %nh = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %h = layout.addr %hs, @noise_hs::@h : !llvm.ptr
    func.call @hash2(%nh, %h, %ct, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %hcs = layout.addr %hs, @noise_hs::@cs : !llvm.ptr
    %x = func.call @noise_cs_decrypt(%hcs, %h, %c32, %ct, %n, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %x, %c0 : i64
    scf.if %ok {
      %u = llvm.call @memcpy(%h, %nh, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %x : i64
  }

  //===-- static-static cache ------------------------------------------===//

  // fp[16] = SHA-256(protocol name || s_priv)[0, 16): identifies the local
  // static key in the cache without storing it.
  func.func private @ss_fp(%fp: !llvm.ptr, %sp: !llvm.ptr) {
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %d = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %pn = llvm.mlir.addressof @protocol_name : !llvm.ptr
    func.call @hash2(%d, %pn, %sp, %c32) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %u = llvm.call @memcpy(%fp, %d, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ct_wipe(%d, %c32) : (!llvm.ptr, i64) -> ()
    return
  }

  // The cache entry (16 words) for (rs, fp): direct-mapped on their first
  // words.
  func.func private @ss_entry(%rs: !llvm.ptr, %fp: !llvm.ptr) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %mask = arith.constant 63 : i64
    %a = llvm.load %rs {alignment = 1 : i64} : !llvm.ptr -> i64
    %b = llvm.load %fp {alignment = 1 : i64} : !llvm.ptr -> i64
    %x = arith.xori %a, %b : i64
    %i = arith.andi %x, %mask : i64
    %w = arith.shli %i, %c4 : i64
    %t = llvm.mlir.addressof @ss_cache : !llvm.ptr
    %e = llvm.getelementptr %t[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %e : !llvm.ptr
  }

  // Cached s_pub and ss for (rs, fp) into spub and ss: true on a hit.
  // Seqlock read: the version (even, nonzero) before and after the copy
  // of the entry's words must be equal.
  func.func private @ss_get(%rs: !llvm.ptr, %fp: !llvm.ptr, %spub: !llvm.ptr, %ss: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c112 = arith.constant 112 : i64
    %false = arith.constant false
    %e = func.call @ss_entry(%rs, %fp) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %loc = llvm.alloca %c14 x i64 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %v1 = llvm.load %e atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.for %k = %c0 to %c14 step %c1 : i64 {
      %k1 = arith.addi %k, %c1 : i64
      %src = llvm.getelementptr %e[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %src atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %dst = llvm.getelementptr %loc[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %x, %dst : i64, !llvm.ptr
    }
    %v2 = llvm.load %e atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %stable = arith.cmpi eq, %v1, %v2 : i64
    %odd = arith.andi %v1, %c1 : i64
    %even = arith.cmpi eq, %odd, %c0 : i64
    %set = arith.cmpi ne, %v1, %c0 : i64
    %v0 = arith.andi %stable, %even : i1
    %valid = arith.andi %v0, %set : i1
    %krs = llvm.call @memcmp(%loc, %rs, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %lfp = llvm.getelementptr %loc[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %kfp = llvm.call @memcmp(%lfp, %fp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %mrs = arith.cmpi eq, %krs, %z : i32
    %mfp = arith.cmpi eq, %kfp, %z : i32
    %m = arith.andi %mrs, %mfp : i1
    %hit = arith.andi %valid, %m : i1
    scf.if %hit {
      %lsp = llvm.getelementptr %loc[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %lss = llvm.getelementptr %loc[10] : (!llvm.ptr) -> !llvm.ptr, i64
      %u1 = llvm.call @memcpy(%spub, %lsp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %u2 = llvm.call @memcpy(%ss, %lss, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    llvm.call @ct_wipe(%loc, %c112) : (!llvm.ptr, i64) -> ()
    return %hit : i1
  }

  // Records (rs, fp) -> (s_pub, ss).  A writer claims the entry by moving
  // its version from even to odd (CAS) and releases it at the next even
  // value; when another writer holds it the value is not cached.
  func.func private @ss_put(%rs: !llvm.ptr, %fp: !llvm.ptr, %spub: !llvm.ptr, %ss: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c112 = arith.constant 112 : i64
    %e = func.call @ss_entry(%rs, %fp) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %v = llvm.load %e atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %odd = arith.andi %v, %c1 : i64
    %free = arith.cmpi eq, %odd, %c0 : i64
    scf.if %free {
      %v1 = arith.addi %v, %c1 : i64
      %pair = llvm.cmpxchg %e, %v, %v1 acquire monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
      scf.if %won {
        %loc = llvm.alloca %c14 x i64 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        %lfp = llvm.getelementptr %loc[4] : (!llvm.ptr) -> !llvm.ptr, i64
        %lsp = llvm.getelementptr %loc[6] : (!llvm.ptr) -> !llvm.ptr, i64
        %lss = llvm.getelementptr %loc[10] : (!llvm.ptr) -> !llvm.ptr, i64
        %u1 = llvm.call @memcpy(%loc, %rs, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %u2 = llvm.call @memcpy(%lfp, %fp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %u3 = llvm.call @memcpy(%lsp, %spub, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %u4 = llvm.call @memcpy(%lss, %ss, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.for %k = %c0 to %c14 step %c1 : i64 {
          %src = llvm.getelementptr %loc[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %x = llvm.load %src : !llvm.ptr -> i64
          %k1 = arith.addi %k, %c1 : i64
          %dst = llvm.getelementptr %e[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %x, %dst atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
        }
        %v2 = arith.addi %v, %c2 : i64
        llvm.store %v2, %e atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        llvm.call @ct_wipe(%loc, %c112) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // ss = DH(s, rs) for the static key s_priv at sp: from the cache, else
  // computed and cached.  1 valid | 0 all-zero output (not cached).
  func.func private @ss_dh(%ss: !llvm.ptr, %sp: !llvm.ptr, %spub: !llvm.ptr, %rs: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %fp = llvm.alloca %c16 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %tpub = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @ss_fp(%fp, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    %hit = func.call @ss_get(%rs, %fp, %tpub, %ss) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %r = scf.if %hit -> (i64) {
      scf.yield %c1 : i64
    } else {
      %ok = llvm.call @x25519(%ss, %sp, %rs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %good = arith.cmpi eq, %ok, %c1 : i64
      scf.if %good {
        func.call @ss_put(%rs, %fp, %spub, %ss) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield %ok : i64
    }
    return %r : i64
  }

  // MixKey(dh) when ok (1), wiping dh: 0, else -EINVAL.
  func.func private @mix_ok(%hs: !llvm.ptr, %ok: i64, %dh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %einval = arith.constant -22 : i64
    %good = arith.cmpi eq, %ok, %c1 : i64
    %r = scf.if %good -> (i64) {
      func.call @mix_key(%hs, %dh) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    llvm.call @ct_wipe(%dh, %c32) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  //===-- HandshakeState ------------------------------------------------===//

  // Token "e" (write), split around the fork: draw_e draws e.priv unless
  // provided; put_e (after e.pub was computed) writes out = e.pub and
  // MixHash(e.pub).
  func.func private @draw_e(%hs: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %ep = layout.addr %hs, @noise_hs::@e_priv : !llvm.ptr
    %given = layout.load %hs, @noise_hs::@e_given : !llvm.ptr -> i64
    %gen = arith.cmpi eq, %given, %c0 : i64
    scf.if %gen {
      llvm.call @rng_bytes(%ep, %c32) : (!llvm.ptr, i64) -> ()
    }
    return
  }
  func.func private @put_e(%hs: !llvm.ptr, %out: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %epub = layout.addr %hs, @noise_hs::@e_pub : !llvm.ptr
    %u = llvm.call @memcpy(%out, %epub, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @mix_hash(%hs, %epub, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // Token "e" (read): re = in[0, 32); MixHash(re).
  func.func private @read_e(%hs: !llvm.ptr, %in: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %re = layout.addr %hs, @noise_hs::@re : !llvm.ptr
    %u = llvm.call @memcpy(%re, %in, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @mix_hash(%hs, %re, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @noise_ik_init(%hs: !llvm.ptr, %initiator: i64, %pro: !llvm.ptr, %plen: i64, %s: !llvm.ptr, %rs: !llvm.ptr, %e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %hssz = layout.size @noise_hs
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %isi = arith.cmpi ne, %initiator, %c0 : i64
    %nors = llvm.icmp "eq" %rs, %null : !llvm.ptr
    %bad = arith.andi %isi, %nors : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %z = arith.constant 0 : i8
      %w = llvm.call @memset(%hs, %z, %hssz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %pn = llvm.mlir.addressof @protocol_name : !llvm.ptr
      %h = layout.addr %hs, @noise_hs::@h : !llvm.ptr
      %ck = layout.addr %hs, @noise_hs::@ck : !llvm.ptr
      %u1 = llvm.call @memcpy(%h, %pn, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %u2 = llvm.call @memcpy(%ck, %pn, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %sp = layout.addr %hs, @noise_hs::@s_priv : !llvm.ptr
      %spub = layout.addr %hs, @noise_hs::@s_pub : !llvm.ptr
      %u3 = llvm.call @memcpy(%sp, %s, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      // The responder hashes s.pub now; the initiator's comes from
      // write1 (cached or forked with the other DH operations).
      scf.if %isi {
      } else {
        %ok = llvm.call @x25519_base(%spub, %sp) : (!llvm.ptr, !llvm.ptr) -> i64
      }
      %hase = llvm.icmp "ne" %e, %null : !llvm.ptr
      scf.if %hase {
        %ep = layout.addr %hs, @noise_hs::@e_priv : !llvm.ptr
        %u4 = llvm.call @memcpy(%ep, %e, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %c1, %hs, @noise_hs::@e_given : i64, !llvm.ptr
      }
      %ib = arith.extui %isi : i1 to i64
      layout.store %ib, %hs, @noise_hs::@initiator : i64, !llvm.ptr
      func.call @mix_hash(%hs, %pro, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      // Pre-message "<- s".
      %rsp = layout.addr %hs, @noise_hs::@rs : !llvm.ptr
      scf.if %isi {
        %u5 = llvm.call @memcpy(%rsp, %rs, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        func.call @mix_hash(%hs, %rsp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        func.call @mix_hash(%hs, %spub, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // -> e, es, s, ss.  e.pub = DH base(e), es = DH(e, rs), s.pub and
  // ss = DH(s, rs) are independent: s.pub and ss come from the cache, and
  // the rest run as one work.parallel_for over the operation index with
  // grain 1 (header: forks).  The transcript then absorbs them in the
  // pattern's order, so the message is the serial one's byte for byte.
  func.func @noise_ik_write1(%hs: !llvm.ptr, %pl: !llvm.ptr, %plen: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %true = arith.constant true
    %ep = layout.addr %hs, @noise_hs::@e_priv : !llvm.ptr
    %epub = layout.addr %hs, @noise_hs::@e_pub : !llvm.ptr
    %sp = layout.addr %hs, @noise_hs::@s_priv : !llvm.ptr
    %spub = layout.addr %hs, @noise_hs::@s_pub : !llvm.ptr
    %rs = layout.addr %hs, @noise_hs::@rs : !llvm.ptr
    func.call @draw_e(%hs) : (!llvm.ptr) -> ()
    // dh: es || ss; ok: the X25519 results of es and ss.
    %dh = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ss = llvm.getelementptr %dh[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %ok = llvm.alloca %c4 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ok3 = llvm.getelementptr %ok[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c1, %ok3 : i64, !llvm.ptr
    %fp = llvm.alloca %c16 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @ss_fp(%fp, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    %hit = func.call @ss_get(%rs, %fp, %spub, %ss) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %nops = arith.select %hit, %c2, %c4 : i64
    work.parallel_for %c0 to %nops grain %c1 {
    ^bb0(%j: i64):
      %ji = arith.index_cast %j : i64 to index
      scf.index_switch %ji
      case 0 {
        %b = llvm.call @x25519_base(%epub, %ep) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield
      }
      case 1 {
        %r = llvm.call @x25519(%dh, %ep, %rs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %op = llvm.getelementptr %ok[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %r, %op : i64, !llvm.ptr
        scf.yield
      }
      case 2 {
        %b2 = llvm.call @x25519_base(%spub, %sp) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield
      }
      default {
        %r2 = llvm.call @x25519(%ss, %sp, %rs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        llvm.store %r2, %ok3 : i64, !llvm.ptr
        scf.yield
      }
      work.parallel_yield
    }
    %okss = llvm.load %ok3 : !llvm.ptr -> i64
    %miss = arith.xori %hit, %true : i1
    %good = arith.cmpi eq, %okss, %c1 : i64
    %put = arith.andi %miss, %good : i1
    scf.if %put {
      func.call @ss_put(%rs, %fp, %spub, %ss) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @put_e(%hs, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    %ok1p = llvm.getelementptr %ok[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %okes = llvm.load %ok1p : !llvm.ptr -> i64
    %e1 = func.call @mix_ok(%hs, %okes, %dh) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    %r = scf.if %ok1 -> (i64) {
      %o32 = llvm.getelementptr %out[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = func.call @enc_hash(%hs, %spub, %c32, %o32) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %e2 = func.call @mix_ok(%hs, %okss, %ss) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok2 = arith.cmpi eq, %e2, %c0 : i64
      %r2 = scf.if %ok2 -> (i64) {
        %o80 = llvm.getelementptr %out[%c80] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %y = func.call @enc_hash(%hs, %pl, %plen, %o80) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %t = arith.addi %y, %c80 : i64
        scf.yield %t : i64
      } else {
        scf.yield %e2 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %e1 : i64
    }
    llvm.call @ct_wipe(%dh, %c64) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // Responder side of message 1: es needs only re, but ss needs rs, which
  // is decrypted under the key es produced, so the two stay in order; ss
  // comes from the cache when this peer was seen before.
  func.func @noise_ik_read1(%hs: !llvm.ptr, %msg: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c80 = arith.constant 80 : i64
    %c96 = arith.constant 96 : i64
    %einval = arith.constant -22 : i64
    %short = arith.cmpi ult, %len, %c96 : i64
    %r = scf.if %short -> (i64) {
      scf.yield %einval : i64
    } else {
      func.call @read_e(%hs, %msg) : (!llvm.ptr, !llvm.ptr) -> ()
      %e1_sk = layout.addr %hs, @noise_hs::@s_priv : !llvm.ptr
      %e1_pk = layout.addr %hs, @noise_hs::@re : !llvm.ptr
      %e1 = func.call @mix_dh(%hs, %e1_sk, %e1_pk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %ok1 = arith.cmpi eq, %e1, %c0 : i64
      %r1 = scf.if %ok1 -> (i64) {
        %m32 = llvm.getelementptr %msg[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rs = layout.addr %hs, @noise_hs::@rs : !llvm.ptr
        %x = func.call @dec_hash(%hs, %m32, %c48, %rs) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %okx = arith.cmpi sge, %x, %c0 : i64
        %r2 = scf.if %okx -> (i64) {
          %sp = layout.addr %hs, @noise_hs::@s_priv : !llvm.ptr
          %spub = layout.addr %hs, @noise_hs::@s_pub : !llvm.ptr
          %ss = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
          %okss = func.call @ss_dh(%ss, %sp, %spub, %rs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %e2 = func.call @mix_ok(%hs, %okss, %ss) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %ok2 = arith.cmpi eq, %e2, %c0 : i64
          %r3 = scf.if %ok2 -> (i64) {
            %m80 = llvm.getelementptr %msg[%c80] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %rest = arith.subi %len, %c80 : i64
            %y = func.call @dec_hash(%hs, %m80, %rest, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
            scf.yield %y : i64
          } else {
            scf.yield %e2 : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %x : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %e1 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // <- e, ee, se.  e.pub, ee = DH(e, re) and se = DH(e, rs) are
  // independent: one work.parallel_for over the three with grain 1.
  func.func @noise_ik_write2(%hs: !llvm.ptr, %pl: !llvm.ptr, %plen: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %ep = layout.addr %hs, @noise_hs::@e_priv : !llvm.ptr
    %epub = layout.addr %hs, @noise_hs::@e_pub : !llvm.ptr
    %re = layout.addr %hs, @noise_hs::@re : !llvm.ptr
    %rs = layout.addr %hs, @noise_hs::@rs : !llvm.ptr
    func.call @draw_e(%hs) : (!llvm.ptr) -> ()
    %dh = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %se = llvm.getelementptr %dh[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %ok = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    work.parallel_for %c0 to %c3 grain %c1 {
    ^bb0(%j: i64):
      %ji = arith.index_cast %j : i64 to index
      %op = llvm.getelementptr %ok[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = scf.index_switch %ji -> i64
      case 0 {
        %b = llvm.call @x25519_base(%epub, %ep) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %b : i64
      }
      case 1 {
        %r1 = llvm.call @x25519(%dh, %ep, %re) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %r1 : i64
      }
      default {
        %r2 = llvm.call @x25519(%se, %ep, %rs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %r2 : i64
      }
      llvm.store %v, %op : i64, !llvm.ptr
      work.parallel_yield
    }
    func.call @put_e(%hs, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    %p1 = llvm.getelementptr %ok[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %ok[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %okee = llvm.load %p1 : !llvm.ptr -> i64
    %okse = llvm.load %p2 : !llvm.ptr -> i64
    %e1 = func.call @mix_ok(%hs, %okee, %dh) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e2 = func.call @mix_ok(%hs, %okse, %se) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e12 = arith.ori %e1, %e2 : i64
    %good = arith.cmpi eq, %e12, %c0 : i64
    %einval = arith.constant -22 : i64
    %r = scf.if %good -> (i64) {
      %o32 = llvm.getelementptr %out[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %y = func.call @enc_hash(%hs, %pl, %plen, %o32) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t = arith.addi %y, %c32 : i64
      scf.yield %t : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Initiator side of message 2: ee = DH(e, re) and se = DH(s, re) are
  // independent once re is read: one two-way fork.
  func.func @noise_ik_read2(%hs: !llvm.ptr, %msg: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %short = arith.cmpi ult, %len, %c48 : i64
    %r = scf.if %short -> (i64) {
      scf.yield %einval : i64
    } else {
      func.call @read_e(%hs, %msg) : (!llvm.ptr, !llvm.ptr) -> ()
      %ep = layout.addr %hs, @noise_hs::@e_priv : !llvm.ptr
      %sp = layout.addr %hs, @noise_hs::@s_priv : !llvm.ptr
      %re = layout.addr %hs, @noise_hs::@re : !llvm.ptr
      %dh = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %se = llvm.getelementptr %dh[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %ok = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      work.parallel_for %c0 to %c2 grain %c1 {
      ^bb0(%j: i64):
        %op = llvm.getelementptr %ok[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %isee = arith.cmpi eq, %j, %c0 : i64
        %d = arith.select %isee, %dh, %se : !llvm.ptr
        %k = arith.select %isee, %ep, %sp : !llvm.ptr
        %v = llvm.call @x25519(%d, %k, %re) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        llvm.store %v, %op : i64, !llvm.ptr
        work.parallel_yield
      }
      %p1 = llvm.getelementptr %ok[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %okee = llvm.load %ok : !llvm.ptr -> i64
      %okse = llvm.load %p1 : !llvm.ptr -> i64
      %e1 = func.call @mix_ok(%hs, %okee, %dh) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %e2 = func.call @mix_ok(%hs, %okse, %se) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %e12 = arith.ori %e1, %e2 : i64
      %good = arith.cmpi eq, %e12, %c0 : i64
      %r1 = scf.if %good -> (i64) {
        %m32 = llvm.getelementptr %msg[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rest = arith.subi %len, %c32 : i64
        %y = func.call @dec_hash(%hs, %m32, %rest, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Split(): temp_k1, temp_k2 = HKDF(ck, zerolen, 2).
  func.func @noise_split(%hs: !llvm.ptr, %send: !llvm.ptr, %recv: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %okm = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ck = layout.addr %hs, @noise_hs::@ck : !llvm.ptr
    %l = llvm.call @hkdf_sha256(%okm, %c64, %ck, %c32, %ck, %c0, %ck, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k2 = llvm.getelementptr %okm[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ini = layout.load %hs, @noise_hs::@initiator : !llvm.ptr -> i64
    %isi = arith.cmpi ne, %ini, %c0 : i64
    %sk = arith.select %isi, %okm, %k2 : !llvm.ptr
    %rk = arith.select %isi, %k2, %okm : !llvm.ptr
    func.call @noise_cs_init(%send, %sk) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @noise_cs_init(%recv, %rk) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%okm, %c64) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @noise_hs_remote_static(%hs: !llvm.ptr) -> !llvm.ptr {
    %rs = layout.addr %hs, @noise_hs::@rs : !llvm.ptr
    return %rs : !llvm.ptr
  }

  func.func @noise_hs_copy(%dst: !llvm.ptr, %src: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %hssz = layout.size @noise_hs
    %u = llvm.call @memcpy(%dst, %src, %hssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %dcs = layout.addr %dst, @noise_hs::@cs : !llvm.ptr
    layout.store %null, %dcs, @noise_cs::@aead : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @noise_hs_wipe(%hs: !llvm.ptr) {
    %hcs = layout.addr %hs, @noise_hs::@cs : !llvm.ptr
    func.call @cs_drop_aead(%hcs) : (!llvm.ptr) -> ()
    %hssz = layout.size @noise_hs
    llvm.call @ct_wipe(%hs, %hssz) : (!llvm.ptr, i64) -> ()
    return
  }
}
