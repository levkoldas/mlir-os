// Encryption at rest for the object store (spec §14.1, §19.1, §19.5):
// extents sealed with AES-256-GCM-SIV (RFC 8452, crypto/gcmsiv.mlir) under
// one random volume key, the key wrapped by a key-encryption key derived
// from a passphrase.
//
// Volume key.  store_crypt_enable draws a 256-bit data key and a 128-bit
// salt from the CPU RNG (crypto/rng.mlir), derives the key-encryption key
// KEK = Argon2id(passphrase, salt, m = @KDF_M_KIB, t = @KDF_PASSES, p =
// @KDF_LANES, 32 bytes) (RFC 9106, crypto/argon2.mlir; the second
// recommended option of RFC 9106 §4: 64 MiB, 3 passes, 4 lanes, which the
// guest's memory affords per derivation and which takes well under a
// second with the lanes filled in parallel) and stores the wrapped key
// nonce || GCM-SIV(KEK, nonce, aad = "R0VOLKEY" || volume uuid, data key)
// (60 bytes) with the salt and the Argon2 parameters (m, t, p, version
// 0x13) in the superblock (flags @SB_CRYPT), written by a checkpoint.  The
// parameters are the volume's, not the machine's: p lanes are computed by
// up to p CPUs, but the derived key does not depend on how many there are.
// The data key itself never reaches the disk.  A mount starts locked;
// store_crypt_unlock re-derives the KEK with the volume's parameters and
// opens the wrap (a wrong passphrase fails the tag: -EACCES).  Key
// wrapping with a nonce-misuse-resistant AEAD is the deterministic-AE
// construction of Rogaway and Shrimpton ("Deterministic
// authenticated-encryption", 2006) that RFC 8452 instantiates.
//
// Extents.  While the volume is encrypted every new extent's stored bytes
// (after compression: compression precedes encryption, spec §37) are
// sealed: nonce (12 random bytes) || ciphertext || tag (16), aad = the
// volume uuid, and the descriptor's codec word carries @EXT_SEALED.  The
// CRC32C of the descriptor covers the sealed bytes, so torn writes are
// still found without the key.  GCM-SIV keeps confidentiality and
// integrity even if two extents drew the same nonce (RFC 8452 §9: random
// nonces are safe for up to 2^32 messages per key with a 2^-32 bound and
// beyond with the derived-key bound), which is why it, not GCM, protects
// data at rest where nonce uniqueness cannot be enforced across crashes.
// The aad names the volume, not the extent id: relocation keeps the bytes
// and the id, but foreign descriptors and clones name the same bytes
// under other ids.  Extents written before encryption was enabled stay
// readable; the cleaner seals them when it relocates them while the key is
// unlocked (store/cleaner.mlir).  Inline extents (@EXT_INLINE, bytes in
// the plaintext metadata) are converted when encryption is enabled: each
// is sealed, appended to its shard's cold stream and its descriptor
// rewritten to name the sealed device copy; then every shard commits and
// the enabling checkpoint follows (data.durable), so the flag never
// reaches the disk ahead of the sealed descriptors.  While encrypted, no
// new inline extent is made.  While locked, reading a sealed extent and
// writing anything fails with -EACCES.
//
// Fingerprints.  Deduplication names chunks by a 128-bit fingerprint kept
// in the plaintext descriptors and the fingerprint index; a plain hash of
// the content would let anyone holding the disk confirm that a known file
// is stored (the confirmation-of-file attack on convergent and
// deduplicated encrypted storage: Douceur et al., "Reclaiming space from
// duplicate files in a serverless distributed file system", ICDCS 2002;
// Bellare, Keelveedhi and Ristenpart, "Message-locked encryption and
// secure deduplication", EUROCRYPT 2013, whose server-aided answer is a
// keyed hash).  While the volume is encrypted the fingerprint is BLAKE3
// keyed_hash(FPK, chunk)[0:16] (crypto/blake3.mlir), FPK = BLAKE3
// derive_key("ring0 store 2025-01 extent fingerprint key", data key), held
// after the GCM-SIV context in the key block (st_fp): deduplication
// still finds equal chunks of the volume, the fingerprints reveal nothing
// without the key, and chunks written before encryption keep their plain
// fingerprints (they simply no longer match new ones).
//
// The key context is read inside the store's reader epoch; store_crypt_lock
// unpublishes it, waits for the epoch (st_rd_sync), wipes it and drops the
// mount's decoded chunks from the chunk cache.
//
// API (st = mounted store):
//   store_crypt_enable(st, pass, plen) -> 0 | -EEXIST | -EINVAL | -ENOMEM
//       | err
//   store_crypt_unlock(st, pass, plen) -> 0 | -EACCES | -EINVAL (volume
//       not encrypted, or KDF parameters this build does not derive) |
//       -ENOMEM
//   store_crypt_lock(st)
//   store_crypt_state(st) -> 0 plaintext volume | 1 locked | 2 unlocked
// Store-internal:
//   st_crypt_on(st) -> i1                  new extents must be sealed
//   st_fp(st, src, len, out16) -> 0 | -EACCES   the chunk's fingerprint:
//       keyed while encrypted (-EACCES locked), else extent_fp
//   st_crypt_drop(st)                      wipes and frees the key block
//       (volume teardown, no readers left)
//   st_seal(st, in, len, out) -> len + @SEAL_OVERHEAD | -EACCES
//       out holds len + @SEAL_OVERHEAD bytes
//   st_unseal(st, in, len, out) -> len - @SEAL_OVERHEAD | -EACCES |
//       -EBADMSG (forged or damaged)
// Complexity: enable/unlock O(m t) Argon2 compressions over m KiB (span
// O(m t / p)); seal/open O(n) (AES-CTR and POLYVAL over n bytes).
module {
  llvm.mlir.global internal constant @aad_tag("R0VOLKEY")
  llvm.mlir.global internal constant @fp_context("ring0 store 2025-01 extent fingerprint key")
  func.func private @blake3_derive_key(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @blake3_keyed_hash(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @extent_fp(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @gcmsiv_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @gcmsiv_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @gcmsiv_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @argon2id(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @st_rd_sync(!llvm.ptr)
  llvm.func @cache_drop_prefix(i64, i64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_ext_put(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_sum_extent(!llvm.ptr, i64, i64) -> i64
  llvm.func @ext_inline(!llvm.ptr) -> i1
  llvm.func @ext_inline_get(!llvm.ptr, !llvm.ptr)

  // Extent-table scan callback: appends {eid, descriptor} of each inline
  // extent to cx {vec, n, cap} (72-byte records, doubling); -ENOMEM stops.
  func.func private @cb_inline(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c72 = arith.constant 72 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %inl = llvm.call @ext_inline(%v) : (!llvm.ptr) -> i1
    %r = scf.if %inl -> (i64) {
      %np = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %cp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %vec = llvm.load %cx : !llvm.ptr -> !llvm.ptr
      %n = llvm.load %np : !llvm.ptr -> i64
      %cap = llvm.load %cp : !llvm.ptr -> i64
      %full = arith.cmpi eq, %n, %cap : i64
      %v2 = scf.if %full -> (!llvm.ptr) {
        %d = arith.muli %cap, %c2 : i64
        %nc = arith.maxui %d, %c16 : i64
        %b = arith.muli %nc, %c72 : i64
        %nv = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
        %ok = llvm.icmp "ne" %nv, %null : !llvm.ptr
        scf.if %ok {
          %had = llvm.icmp "ne" %vec, %null : !llvm.ptr
          scf.if %had {
            %ob = arith.muli %n, %c72 : i64
            %m = llvm.call @memcpy(%nv, %vec, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            llvm.call @free(%vec) : (!llvm.ptr) -> ()
          }
          llvm.store %nv, %cx : !llvm.ptr, !llvm.ptr
          llvm.store %nc, %cp : i64, !llvm.ptr
        }
        %res = arith.select %ok, %nv, %null : !llvm.ptr
        scf.yield %res : !llvm.ptr
      } else {
        scf.yield %vec : !llvm.ptr
      }
      %bad = llvm.icmp "eq" %v2, %null : !llvm.ptr
      %x = scf.if %bad -> (i64) {
        scf.yield %enomem : i64
      } else {
        %o = arith.muli %n, %c72 : i64
        %e = llvm.getelementptr %v2[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %eid = llvm.load %k : !llvm.ptr -> i64
        llvm.store %eid, %e : i64, !llvm.ptr
        %ed = llvm.getelementptr %e[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%ed, %v, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        llvm.store %n1, %np : i64, !llvm.ptr
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Seals every inline extent of every shard into a device extent (see
  // the header).  0 | err.  O(inline extents) seals plus one table scan.
  func.func private @seal_inline(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c72 = arith.constant 72 : i64
    %cmax = arith.constant -1 : i64
    %m32 = arith.constant 4294967295 : i64
    %enomem = arith.constant -12 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ov = layout.constant @SEAL_OVERHEAD
    %imax = layout.constant @INLINE_MAX
    %pb = llvm.alloca %imax x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ob = llvm.alloca %c1 x !llvm.array<64 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cx = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fp = work.fn_addr @cb_inline
    %r = scf.for %i = %c0 to %ns step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      llvm.store %null, %cx : !llvm.ptr, !llvm.ptr
      %np = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %cp = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c0, %np : i64, !llvm.ptr
      llvm.store %c0, %cp : i64, !llvm.ptr
      %ke = layout.constant @TREE_EXT
      %t = layout.addr %sh, @shard::@trees[%ke] : !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %sc = llvm.call @bpt_scan(%t, %c0, %c0, %c0, %cmax, %cmax, %cmax, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %vec = llvm.load %cx : !llvm.ptr -> !llvm.ptr
      %n = llvm.load %np : !llvm.ptr -> i64
      %e = scf.for %j = %c0 to %n step %c1 iter_args(%e0 = %sc) -> (i64) : i64 {
        %go = arith.cmpi eq, %e0, %c0 : i64
        %e1 = scf.if %go -> (i64) {
          %o = arith.muli %j, %c72 : i64
          %rec = llvm.getelementptr %vec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %eid = llvm.load %rec : !llvm.ptr -> i64
          %d = llvm.getelementptr %rec[8] : (!llvm.ptr) -> !llvm.ptr, i8
          llvm.call @ext_inline_get(%d, %pb) : (!llvm.ptr, !llvm.ptr) -> ()
          %sz = layout.load %d, @extent::@sizes : !llvm.ptr -> i64
          %sl = arith.andi %sz, %m32 : i64
          %ll = arith.shrui %sz, %c32 : i64
          %n2 = func.call @st_seal(%s, %pb, %sl, %ob) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          %sbad = arith.cmpi slt, %n2, %c0 : i64
          %x = scf.if %sbad -> (i64) {
            scf.yield %n2 : i64
          } else {
            %kc = layout.constant @PLACE_COLD
            %a = llvm.call @st_append(%sh, %kc, %ob, %n2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %aok = arith.cmpi sgt, %a, %c0 : i64
            %y = scf.if %aok -> (i64) {
              %crc = algo.crc crc32c %z32, %ob, %n2
              %crc64 = arith.extui %crc : i32 to i64
              %ch = arith.shli %crc64, %c32 : i64
              %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
              %kin = layout.constant @EXT_INLINE
              %ksl = layout.constant @EXT_SEALED
              %all = arith.constant -1 : i64
              %nin = arith.xori %kin, %all : i64
              %cl0 = arith.andi %cc, %m32 : i64
              %cl1 = arith.andi %cl0, %nin : i64
              %cl2 = arith.ori %cl1, %ksl : i64
              %cnew = arith.ori %cl2, %ch : i64
              %lh = arith.shli %ll, %c32 : i64
              %snew = arith.ori %n2, %lh : i64
              layout.store %a, %d, @extent::@lba : i64, !llvm.ptr
              layout.store %snew, %d, @extent::@sizes : i64, !llvm.ptr
              layout.store %cnew, %d, @extent::@codec : i64, !llvm.ptr
              layout.store %c0, %d, @extent::@fp[%c0] : i64, !llvm.ptr
              layout.store %c0, %d, @extent::@fp[%c1] : i64, !llvm.ptr
              layout.store %c0, %d, @extent::@mirror : i64, !llvm.ptr
              %p = llvm.call @st_ext_put(%sh, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
              %q = llvm.call @st_sum_extent(%sh, %eid, %a) : (!llvm.ptr, i64, i64) -> i64
              %pq = arith.minsi %p, %q : i64
              %pbad = arith.cmpi slt, %pq, %c0 : i64
              %pe = arith.select %pbad, %pq, %c0 : i64
              scf.yield %pe : i64
            } else {
              scf.yield %a : i64
            }
            scf.yield %y : i64
          }
          scf.yield %x : i64
        } else {
          scf.yield %e0 : i64
        }
        scf.yield %e1 : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %hv = llvm.icmp "ne" %vec, %null : !llvm.ptr
      scf.if %hv {
        llvm.call @free(%vec) : (!llvm.ptr) -> ()
      }
      %first = arith.cmpi eq, %err, %c0 : i64
      %err2 = arith.select %first, %e, %err : i64
      scf.yield %err2 : i64
    }
    return %r : i64
  }

  func.func @st_crypt_on(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %k = layout.constant @SB_CRYPT
    %f = layout.load %s, @store::@flags : !llvm.ptr -> i64
    %b = arith.andi %f, %k : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }
  func.func @store_crypt_state(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %on = func.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
    %ctx = layout.load %s, @store::@crypt atomic acquire : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %open = llvm.icmp "ne" %ctx, %null : !llvm.ptr
    %st = arith.select %open, %c2, %c1 : i64
    %r = arith.select %on, %st, %c0 : i64
    return %r : i64
  }
  // KEK = Argon2id(pass, volume salt, volume parameters) into kek (32 B).
  // 0 | -EINVAL (a version other than 0x13, or parameters Argon2 rejects)
  // | -ENOMEM.
  func.func private @derive(%s: !llvm.ptr, %pass: !llvm.ptr, %plen: i64, %kek: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %salt = layout.addr %s, @store::@kdf_salt : !llvm.ptr
    %m32 = layout.load %s, @store::@kdf_m : !llvm.ptr -> i32
    %t32 = layout.load %s, @store::@kdf_t : !llvm.ptr -> i32
    %p32 = layout.load %s, @store::@kdf_p : !llvm.ptr -> i32
    %v32 = layout.load %s, @store::@kdf_v : !llvm.ptr -> i32
    %m = arith.extui %m32 : i32 to i64
    %t = arith.extui %t32 : i32 to i64
    %p = arith.extui %p32 : i32 to i64
    %v = arith.extui %v32 : i32 to i64
    %want = layout.constant @ARGON2_VERSION
    %known = arith.cmpi eq, %v, %want : i64
    %r = scf.if %known -> (i64) {
      %pm = layout.constant @ARGON2_PAR_MIN
      %a = llvm.call @argon2id(%kek, %c32, %pass, %plen, %salt, %c16, %null, %c0, %null, %c0, %m, %t, %p, %pm) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %a : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  // aad of the key wrap: "R0VOLKEY" || uuid (16 B) into a.
  func.func private @wrap_aad(%s: !llvm.ptr, %a: !llvm.ptr) {
    %c8 = arith.constant 8 : i64
    %t = llvm.mlir.addressof @aad_tag : !llvm.ptr
    %m = llvm.call @memcpy(%a, %t, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %uuid = layout.load %s, @store::@uuid : !llvm.ptr -> i64
    %p = llvm.getelementptr %a[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %uuid, %p {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }
  // Bytes of the key block @store::@crypt points to: the GCM-SIV context
  // keyed with the data key, then the 32-byte fingerprint key.
  func.func private @keys_bytes() -> i64 {
    %c32 = arith.constant 32 : i64
    %sz = layout.constant @GCMSIV_CTX_BYTES
    %n = arith.addi %sz, %c32 : i64
    return %n : i64
  }
  // Publishes the key block of data key dek (32 B).  0 | -ENOMEM.
  func.func private @install_key(%s: !llvm.ptr, %dek: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.constant @GCMSIV_CTX_BYTES
    %kb = func.call @keys_bytes() : () -> i64
    %ctx = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %ctx, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %i = llvm.call @gcmsiv_init(%ctx, %dek, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %fpk = llvm.getelementptr %ctx[%sz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %fc = llvm.mlir.addressof @fp_context : !llvm.ptr
      %fcl = arith.constant 42 : i64
      func.call @blake3_derive_key(%fc, %fcl, %dek, %c32, %fpk, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      layout.store %ctx, %s, @store::@crypt atomic release : !llvm.ptr, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // The 16-byte fingerprint of a chunk's logical bytes (see the header).
  func.func @st_fp(%s: !llvm.ptr, %src: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %eacces = arith.constant -13 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %on = func.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
    %r = scf.if %on -> (i64) {
      %d = llvm.alloca %c1 x !llvm.array<32 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %e = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
      %ctx = layout.load %s, @store::@crypt atomic acquire : !llvm.ptr -> !llvm.ptr
      %locked = llvm.icmp "eq" %ctx, %null : !llvm.ptr
      %x = scf.if %locked -> (i64) {
        scf.yield %eacces : i64
      } else {
        %sz = layout.constant @GCMSIV_CTX_BYTES
        %fpk = llvm.getelementptr %ctx[%sz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @blake3_keyed_hash(%d, %fpk, %src, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        %m = llvm.call @memcpy(%out, %d, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %c0 : i64
      }
      llvm.call @st_rd_exit(%s, %e) : (!llvm.ptr, i64) -> ()
      scf.yield %x : i64
    } else {
      llvm.call @extent_fp(%src, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Wipes and frees the key block (volume teardown: no readers left).
  func.func @st_crypt_drop(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %kx = layout.load %s, @store::@crypt : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %kx, %null : !llvm.ptr
    scf.if %has {
      %kb = func.call @keys_bytes() : () -> i64
      llvm.call @ct_wipe(%kx, %kb) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%kx) : (!llvm.ptr) -> ()
      layout.store %null, %s, @store::@crypt : !llvm.ptr, !llvm.ptr
    }
    return
  }
  func.func @store_crypt_enable(%s: !llvm.ptr, %pass: !llvm.ptr, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %eexist = arith.constant -17 : i64
    %einval = arith.constant -22 : i64
    %on = func.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
    %empty = arith.cmpi eq, %plen, %c0 : i64
    %r = scf.if %on -> (i64) {
      scf.yield %eexist : i64
    } else {
      %x = scf.if %empty -> (i64) {
        scf.yield %einval : i64
      } else {
        %dek = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        %kek = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        %ksz = layout.constant @GCMSIV_CTX_BYTES
        %kctx = llvm.alloca %ksz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        %aad = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
        llvm.call @rng_bytes(%dek, %c32) : (!llvm.ptr, i64) -> ()
        %salt = layout.addr %s, @store::@kdf_salt : !llvm.ptr
        llvm.call @rng_bytes(%salt, %c16) : (!llvm.ptr, i64) -> ()
        %km = layout.constant @KDF_M_KIB
        %kt = layout.constant @KDF_PASSES
        %kp = layout.constant @KDF_LANES
        %kv = layout.constant @ARGON2_VERSION
        %km32 = arith.trunci %km : i64 to i32
        %kt32 = arith.trunci %kt : i64 to i32
        %kp32 = arith.trunci %kp : i64 to i32
        %kv32 = arith.trunci %kv : i64 to i32
        layout.store %km32, %s, @store::@kdf_m : i32, !llvm.ptr
        layout.store %kt32, %s, @store::@kdf_t : i32, !llvm.ptr
        layout.store %kp32, %s, @store::@kdf_p : i32, !llvm.ptr
        layout.store %kv32, %s, @store::@kdf_v : i32, !llvm.ptr
        %d = func.call @derive(%s, %pass, %plen, %kek) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %dok = arith.cmpi eq, %d, %c0 : i64
        %y = scf.if %dok -> (i64) {
          %ki = llvm.call @gcmsiv_init(%kctx, %kek, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          func.call @wrap_aad(%s, %aad) : (!llvm.ptr, !llvm.ptr) -> ()
          %wrap = layout.addr %s, @store::@key_wrap : !llvm.ptr
          llvm.call @rng_bytes(%wrap, %c12) : (!llvm.ptr, i64) -> ()
          %wct = llvm.getelementptr %wrap[12] : (!llvm.ptr) -> !llvm.ptr, i8
          %w = llvm.call @gcmsiv_seal(%kctx, %wrap, %aad, %c16, %dek, %c32, %wct) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %wok = arith.cmpi eq, %w, %c0 : i64
          %z = scf.if %wok -> (i64) {
            %ik = func.call @install_key(%s, %dek) : (!llvm.ptr, !llvm.ptr) -> i64
            %ikok = arith.cmpi eq, %ik, %c0 : i64
            %u = scf.if %ikok -> (i64) {
              %kc = layout.constant @SB_CRYPT
              %f = layout.load %s, @store::@flags : !llvm.ptr -> i64
              %nf = arith.ori %f, %kc : i64
              layout.store %nf, %s, @store::@flags : i64, !llvm.ptr
              // The sealed descriptors and the flag reach the disk together
              // (every shard committed, then the checkpoint with the
              // superblock): a checkpoint alone (data.publish) holds the
              // durable states, which still name the plaintext inline
              // extents, and a crash would leave them so on a volume that
              // never seals them again.
              %si = func.call @seal_inline(%s) : (!llvm.ptr) -> i64
              %k = data.durable %s
              %sk = arith.minsi %si, %k : i64
              scf.yield %sk : i64
            } else {
              scf.yield %ik : i64
            }
            scf.yield %u : i64
          } else {
            scf.yield %einval : i64
          }
          scf.yield %z : i64
        } else {
          scf.yield %d : i64
        }
        llvm.call @ct_wipe(%dek, %c32) : (!llvm.ptr, i64) -> ()
        llvm.call @ct_wipe(%kek, %c32) : (!llvm.ptr, i64) -> ()
        llvm.call @ct_wipe(%kctx, %ksz) : (!llvm.ptr, i64) -> ()
        // A failed enable leaves no key record behind (@kdf_m 0: no key).
        %on2 = func.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
        %tru = arith.constant true
        %off = arith.xori %on2, %tru : i1
        scf.if %off {
          %z32 = arith.constant 0 : i32
          layout.store %z32, %s, @store::@kdf_m : i32, !llvm.ptr
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @store_crypt_unlock(%s: !llvm.ptr, %pass: !llvm.ptr, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %eacces = arith.constant -13 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %on = func.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
    %cur = layout.load %s, @store::@crypt atomic acquire : !llvm.ptr -> !llvm.ptr
    %open = llvm.icmp "ne" %cur, %null : !llvm.ptr
    %r = scf.if %on -> (i64) {
      %x = scf.if %open -> (i64) {
        scf.yield %c0 : i64
      } else {
        %dek = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        %kek = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        %ksz = layout.constant @GCMSIV_CTX_BYTES
        %kctx = llvm.alloca %ksz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
        %aad = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
        %d = func.call @derive(%s, %pass, %plen, %kek) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %dok = arith.cmpi eq, %d, %c0 : i64
        %y = scf.if %dok -> (i64) {
          %ki = llvm.call @gcmsiv_init(%kctx, %kek, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          func.call @wrap_aad(%s, %aad) : (!llvm.ptr, !llvm.ptr) -> ()
          %wrap = layout.addr %s, @store::@key_wrap : !llvm.ptr
          %wct = llvm.getelementptr %wrap[12] : (!llvm.ptr) -> !llvm.ptr, i8
          %o = llvm.call @gcmsiv_open(%kctx, %wrap, %aad, %c16, %wct, %c48, %dek) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
          %good = arith.cmpi eq, %o, %c0 : i64
          %z = scf.if %good -> (i64) {
            %ik = func.call @install_key(%s, %dek) : (!llvm.ptr, !llvm.ptr) -> i64
            scf.yield %ik : i64
          } else {
            scf.yield %eacces : i64
          }
          scf.yield %z : i64
        } else {
          scf.yield %d : i64
        }
        llvm.call @ct_wipe(%dek, %c32) : (!llvm.ptr, i64) -> ()
        llvm.call @ct_wipe(%kek, %c32) : (!llvm.ptr, i64) -> ()
        llvm.call @ct_wipe(%kctx, %ksz) : (!llvm.ptr, i64) -> ()
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  func.func @store_crypt_lock(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = layout.addr %s, @store::@crypt : !llvm.ptr
    %old = llvm.atomicrmw xchg %slot, %null seq_cst : !llvm.ptr, !llvm.ptr
    %had = llvm.icmp "ne" %old, %null : !llvm.ptr
    scf.if %had {
      llvm.call @st_rd_sync(%s) : (!llvm.ptr) -> ()
      %kb = func.call @keys_bytes() : () -> i64
      llvm.call @ct_wipe(%old, %kb) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%old) : (!llvm.ptr) -> ()
      // Decoded plaintext of this mount leaves the chunk cache too.
      %c52 = arith.constant 52 : i64
      %mid = layout.load %s, @store::@mount_id : !llvm.ptr -> i64
      %prefix = arith.shli %mid, %c52 : i64
      %mask = arith.constant -4503599627370496 : i64
      %d = llvm.call @cache_drop_prefix(%mask, %prefix) : (i64, i64) -> i64
    }
    return
  }
  func.func @st_seal(%s: !llvm.ptr, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %eacces = arith.constant -13 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ov = layout.constant @SEAL_OVERHEAD
    %aad = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %uuid = layout.load %s, @store::@uuid : !llvm.ptr -> i64
    llvm.store %uuid, %aad : i64, !llvm.ptr
    %e = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    %ctx = layout.load %s, @store::@crypt atomic acquire : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %ctx, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %eacces : i64
    } else {
      llvm.call @rng_bytes(%out, %c12) : (!llvm.ptr, i64) -> ()
      %ct = llvm.getelementptr %out[12] : (!llvm.ptr) -> !llvm.ptr, i8
      %x = llvm.call @gcmsiv_seal(%ctx, %out, %aad, %c8, %in, %len, %ct) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      %n = arith.addi %len, %ov : i64
      %y = arith.select %ok, %n, %einval : i64
      scf.yield %y : i64
    }
    llvm.call @st_rd_exit(%s, %e) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }
  func.func @st_unseal(%s: !llvm.ptr, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %eacces = arith.constant -13 : i64
    %ebad = arith.constant -74 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ov = layout.constant @SEAL_OVERHEAD
    %short = arith.cmpi ult, %len, %ov : i64
    %r = scf.if %short -> (i64) {
      scf.yield %ebad : i64
    } else {
      %aad = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %uuid = layout.load %s, @store::@uuid : !llvm.ptr -> i64
      llvm.store %uuid, %aad : i64, !llvm.ptr
      %e = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
      %ctx = layout.load %s, @store::@crypt atomic acquire : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %ctx, %null : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %eacces : i64
      } else {
        %ct = llvm.getelementptr %in[12] : (!llvm.ptr) -> !llvm.ptr, i8
        %cl = arith.subi %len, %c12 : i64
        %o = llvm.call @gcmsiv_open(%ctx, %in, %aad, %c8, %ct, %cl, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %ok = arith.cmpi eq, %o, %c0 : i64
        %n = arith.subi %len, %ov : i64
        %y = arith.select %ok, %n, %ebad : i64
        scf.yield %y : i64
      }
      llvm.call @st_rd_exit(%s, %e) : (!llvm.ptr, i64) -> ()
      scf.yield %x : i64
    }
    return %r : i64
  }
}
