// QUIC v1 packet headers (RFC 9000 §17) and packet protection (RFC 9001 §5).
//
// Keys object @quic_keys (guest/layout/quic_packet.mlir): TLS 1.3 suite (0
// none), hash length, IV, the keyed AEAD context (algo.aead_init via
// tls_suite_aead: AES round keys and GHASH table, or the ChaCha20 key,
// derived once per key), header-protection key (AES key object or ChaCha20
// key) and the traffic secret kept for key update.
//   quic_keys_init(k, suite, secret) -> 0 | -22 (unknown suite)
//       key/iv/hp = HKDF-Expand-Label(secret, "quic key"/"quic iv"/"quic hp",
//       "", key length / 12 / key length) (RFC 9001 §5.1)
//   quic_keys_next(dst, src) -> 0 | -22 (src has no keys)   RFC 9001 §6.1:
//       secret' = HKDF-Expand-Label(secret, "quic ku", "", hl); key/iv from
//       secret', header-protection key copied unchanged (§6, §5.4); dst may
//       equal src
//   quic_keys_clear(k)       free the AEAD context and wipe the whole object
//                            (suite 0; a zeroed object is valid)
//   quic_initial_keys(dcid, dcid_len, client_keys, server_keys) -> 0
//       RFC 9001 §5.2: initial_secret = HKDF-Extract(v1 salt
//       0x38762cf7f55934b34d179ae6a4c80cadccbb7f0a, dcid); client/server
//       secret = HKDF-Expand-Label(initial_secret, "client in"/"server in",
//       "", 32); suite 0x1301
//   quic_hp_mask(k, sample16, mask_out5)   RFC 9001 §5.4.3 AES-ECB(hp,
//       sample)[0..5]; §5.4.4 ChaCha20(hp, counter = LE32(sample[0..4]),
//       nonce = sample[4..16]) keystream bytes 0..5
//   quic_pn_len(pn, largest_acked) -> 1..4   RFC 9000 §17.1 / A.2: enough
//       bytes to represent twice the unacknowledged range
//       (largest_acked = -1: nothing acknowledged yet)
//   quic_pn_decode(largest_pn, truncated, nbits) -> full packet number
//       RFC 9000 A.3 (largest_pn = -1: nothing received yet)
//   quic_seal_packet(k, pkt, hdrlen, pnlen, pn, plen) -> hdrlen + plen + 16
//       | -1 (AEAD length limit).  pkt[0..hdrlen) is the header ending with
//       the pnlen-byte packet number, pkt[hdrlen..+plen) the plaintext.
//       AEAD in place with nonce = iv XOR pn (62-bit, big-endian, left-padded
//       to 12 bytes, §5.3) and AAD = header, tag appended; then header
//       protection (§5.4.1): sample at pkt[hdrlen - pnlen + 4] (§5.4.2),
//       first byte masked with 0x0f (long header) or 0x1f (short), packet
//       number bytes with mask[1..].  Requires pnlen + plen >= 4.  The
//       n = 1 case of the seal queue below.
//   Seal queue @quic_sealq (guest/layout/quic_packet.mlir): packets built
//   first, sealed together, then header-protected (header protection
//   samples the ciphertext):
//   quic_sealq_add(q, k, pkt, hdrlen, pnlen, pn, plen) -> hdrlen + plen +
//       16   queue a packet laid out as for quic_seal_packet (keys k must
//       stay alive until the flush)
//   quic_sealq_flush(q) -> 0 | -1 (AEAD length limit)   every run of
//       consecutive packets under the same keys is one aead_seal_batch
//       (crypto/offload.mlir: inline multi-buffer, parallel tasks or the
//       device by its cost model), then header protection per packet in
//       queue order; the queue is empty afterwards
//   quic_open_job(k, pkt, hdrlen, len, pn, job) -> 0 | -1 (shorter than a
//       tag)   the @aead_job opening pkt[hdrlen..len) in place (AAD =
//       header, nonce from pn) for crypto/offload.mlir aead_open_batch;
//       the tag is checked before decryption, so a rejected packet stays
//       unchanged
//   quic_hp_remove(k, pkt, len, pn_off, largest_pn, pn_out) -> header length
//       (pn_off + pnlen) | -1 (len < pn_off + 4 + 16, no room for a
//       sample).  Unmasks the first byte and the packet number in place and
//       stores the decoded full packet number in *pn_out (i64).
//
// Parsed header @quic_hdr (guest/layout/quic_packet.mlir; pointers into the
// datagram).
//   quic_parse_header(p, len, short_dcid_len, hdr) -> 0 | -1 malformed |
//       -2 long header of a version other than 1 (version, dcid, scid
//       filled; version 0 = Version Negotiation, §17.2.1; connection IDs of
//       other versions may be up to 255 bytes, RFC 8999 §5.1)
//       Long (§17.2): fixed bit set, dcid/scid <= 20 bytes, Initial token
//       (varint length, §17.2.2), Length varint must fit in the datagram;
//       packet length = pn offset + Length (coalesced packets, §12.2).
//       Short (§17.3): fixed bit set, dcid = next short_dcid_len bytes,
//       packet length = len.  Retry (§17.2.5): token ptr/len = the Retry
//       Token (bytes after the SCID up to the 16-byte integrity tag), pn
//       offset = end of the SCID, packet length = len; -1 when fewer than
//       16 tag bytes follow the SCID.
//   quic_write_long(out, type, dcid, dl, scid, sl, token, tl, pnlen, pn,
//       payload_len) -> header length | -1 (Length >= 16384)
//       first byte 0xC0 | type << 4 | (pnlen - 1), version 1, Initial token
//       length varint + token, Length = pnlen + payload_len + 16 as a 2-byte
//       varint, truncated packet number
//   quic_write_short(out, dcid, dl, key_phase, pnlen, pn) -> header length
//       first byte 0x40 | key_phase << 2 | (pnlen - 1)
//   quic_write_vn(out, dcid, dl, scid, sl) -> length   Version Negotiation
//       (§17.2.1): first byte 0xC0, version 0, the connection IDs as given
//       (the caller swaps them), supported versions: 1
//
//
// Retry (RFC 9000 §17.2.5, RFC 9001 §5.8):
//   quic_retry_tag(odcid, odl, pkt, len, tag_out16) -> 0 | -22 (odl > 20,
//       len < 0 or len > 2048, the endpoint receive buffer)
//       AEAD_AES_128_GCM, key 0xbe0c690b9f66575a1d766b54e368c84e, nonce
//       0x461599d35d632bf2239825bb, empty plaintext, AAD = Retry
//       Pseudo-Packet: ODCID length (u8) || ODCID || pkt[0..len) where pkt
//       is the Retry packet without its tag
//   quic_write_retry(out, cap, dcid, dl, scid, sl, token, tl, odcid, odl)
//       -> length | -22 (does not fit in cap, tl = 0, a connection ID
//       longer than 20 bytes, or the tag cannot be computed)
//       first byte 0xF0 | 4 random unused bits, version 1, DCID (the
//       client's SCID), SCID (the server's new ID), token, integrity tag
//   quic_retry_verify(pkt, len, odcid, odl) -> i1   tag over pkt[0..len-16)
//       equals pkt[len-16..len) (constant-time compare); false when len is
//       shorter than a minimal long header plus tag (23) or too long
//
// Costs: header parse/write O(header); seal/open O(payload) AEAD plus one
// AES block or ChaCha20 block for header protection; Retry tag/write/verify
// O(packet) (one AES key schedule plus GHASH over the pseudo-packet, built
// in a 2072-byte stack buffer).  Secrets on the stack are wiped.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @aes_key_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @aes_encrypt_block(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @chacha20_block(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr)
  func.func private @tls_suite_aead(i64, !llvm.ptr) -> !llvm.ptr
  func.func private @aead_seal_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @aead_open_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_suite_hl(i64) -> i64
  func.func private @tls_suite_keylen(i64) -> i64
  func.func private @tls13_extract(i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @tls13_expand_label(i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_varint_put(!llvm.ptr, i64) -> i64
  func.func private @quic_varint_put_n(!llvm.ptr, i64, i64) -> i64
  func.func private @quic_varint_get(!llvm.ptr, i64, !llvm.ptr) -> i64

  llvm.mlir.global internal constant @l_key("quic key") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_iv("quic iv") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_hp("quic hp") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_ku("quic ku") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_cin("client in") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_sin("server in") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @retry_key("\BE\0C\69\0B\9F\66\57\5A\1D\76\6B\54\E3\68\C8\4E") {addr_space = 0 : i32}
  // The Retry integrity AEAD context (RFC 9001 §5.8), keyed once.
  llvm.mlir.global internal @retry_ctx(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @retry_nonce("\46\15\99\D3\5D\63\2B\F2\23\98\25\BB") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v1_salt("\38\76\2C\F7\F5\59\34\B3\4D\17\9A\E6\A4\C8\0C\AD\CC\BB\7F\0A") {addr_space = 0 : i32}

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

  // ---- Keys (RFC 9001 §5.1, §5.2, §6.1) ----

  // Packet key, IV and the stored secret from a traffic secret.
  func.func private @qk_set(%k: !llvm.ptr, %suite: i64, %hl: i64, %kl: i64, %secret: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %one = arith.constant 1 : i32
    %key = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %lk = llvm.mlir.addressof @l_key : !llvm.ptr
    %li = llvm.mlir.addressof @l_iv : !llvm.ptr
    %iv = layout.addr %k, @quic_keys::@iv : !llvm.ptr
    %r1 = func.call @tls13_expand_label(%hl, %key, %kl, %secret, %lk, %c8, %lk, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r2 = func.call @tls13_expand_label(%hl, %iv, %c12, %secret, %li, %c7, %li, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r12 = arith.ori %r1, %r2 : i64
    %ok = arith.cmpi eq, %r12, %c0 : i64
    %r = scf.if %ok -> (i64) {
      layout.store %suite, %k, @quic_keys::@suite : i64, !llvm.ptr
      layout.store %hl, %k, @quic_keys::@hl : i64, !llvm.ptr
      %old = layout.load %k, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
      algo.aead_free %old
      %ctx = func.call @tls_suite_aead(%suite, %key) : (i64, !llvm.ptr) -> !llvm.ptr
      layout.store %ctx, %k, @quic_keys::@aead : !llvm.ptr, !llvm.ptr
      %nullc = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %ctx, %nullc : !llvm.ptr
      %enomem = arith.constant -12 : i64
      %ri = arith.select %none, %enomem, %c0 : i64
      %sec = layout.addr %k, @quic_keys::@secret : !llvm.ptr
      %m2 = llvm.call @memcpy(%sec, %secret, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %ri : i64
    } else {
      scf.yield %r12 : i64
    }
    llvm.call @ct_wipe(%key, %c32) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  func.func @quic_keys_init(%k: !llvm.ptr, %suite: i64, %secret: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %einval = arith.constant -22 : i64
    %hl = func.call @tls_suite_hl(%suite) : (i64) -> i64
    %kl = func.call @tls_suite_keylen(%suite) : (i64) -> i64
    %unknown = arith.cmpi eq, %hl, %c0 : i64
    cf.cond_br %unknown, ^bad, ^set
  ^set:
    %r = func.call @qk_set(%k, %suite, %hl, %kl, %secret) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^hp, ^fail(%r : i64)
  ^hp:
    %one = arith.constant 1 : i32
    %hp = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %lh = llvm.mlir.addressof @l_hp : !llvm.ptr
    %rh = func.call @tls13_expand_label(%hl, %hp, %kl, %secret, %lh, %c7, %lh, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %hk = layout.addr %k, @quic_keys::@hp : !llvm.ptr
    %chacha = arith.constant 4867 : i64
    %isc = arith.cmpi eq, %suite, %chacha : i64
    %ra = scf.if %isc -> (i64) {
      %m = llvm.call @memcpy(%hk, %hp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c0 : i64
    } else {
      %a = llvm.call @aes_key_init(%hk, %hp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %a : i64
    }
    llvm.call @ct_wipe(%hp, %c32) : (!llvm.ptr, i64) -> ()
    %rr = arith.ori %rh, %ra : i64
    return %rr : i64
  ^fail(%e: i64):
    return %e : i64
  ^bad:
    return %einval : i64
  }

  func.func @quic_keys_next(%dst: !llvm.ptr, %src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c48 = arith.constant 48 : i64
    %einval = arith.constant -22 : i64
    %suite = layout.load %src, @quic_keys::@suite : !llvm.ptr -> i64
    %hl = func.call @tls_suite_hl(%suite) : (i64) -> i64
    %kl = func.call @tls_suite_keylen(%suite) : (i64) -> i64
    %unknown = arith.cmpi eq, %hl, %c0 : i64
    cf.cond_br %unknown, ^bad, ^derive
  ^derive:
    %one = arith.constant 1 : i32
    %ns = llvm.alloca %one x !llvm.array<48 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %lu = llvm.mlir.addressof @l_ku : !llvm.ptr
    %old = layout.addr %src, @quic_keys::@secret : !llvm.ptr
    %r1 = func.call @tls13_expand_label(%hl, %ns, %hl, %old, %lu, %c7, %lu, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r1, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %same = llvm.icmp "eq" %dst, %src : !llvm.ptr
      scf.if %same {
      } else {
        %dh = layout.addr %dst, @quic_keys::@hp : !llvm.ptr
        %sh = layout.addr %src, @quic_keys::@hp : !llvm.ptr
        // The header-protection key is not updated (RFC 9001 §6): copy
        // the whole @quic_keys::@hp field.
        %hpo = layout.offset @quic_keys::@hp
        %seco = layout.offset @quic_keys::@secret
        %hpn = arith.subi %seco, %hpo : i64
        %m = llvm.call @memcpy(%dh, %sh, %hpn) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %r2 = func.call @qk_set(%dst, %suite, %hl, %kl, %ns) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %r2 : i64
    } else {
      scf.yield %r1 : i64
    }
    llvm.call @ct_wipe(%ns, %c48) : (!llvm.ptr, i64) -> ()
    return %r : i64
  ^bad:
    return %einval : i64
  }

  func.func @quic_keys_clear(%k: !llvm.ptr) {
    %ctx = layout.load %k, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
    algo.aead_free %ctx
    %n = layout.size @quic_keys
    llvm.call @ct_wipe(%k, %n) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @quic_initial_keys(%dcid: !llvm.ptr, %dl: i64, %ck: !llvm.ptr, %sk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %suite = arith.constant 4865 : i64
    %one = arith.constant 1 : i32
    %init = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %sec = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %salt = llvm.mlir.addressof @v1_salt : !llvm.ptr
    func.call @tls13_extract(%c32, %init, %salt, %c20, %dcid, %dl) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %lc = llvm.mlir.addressof @l_cin : !llvm.ptr
    %ls = llvm.mlir.addressof @l_sin : !llvm.ptr
    %e1 = func.call @tls13_expand_label(%c32, %sec, %c32, %init, %lc, %c9, %lc, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k1 = func.call @quic_keys_init(%ck, %suite, %sec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e2 = func.call @tls13_expand_label(%c32, %sec, %c32, %init, %ls, %c9, %ls, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k2 = func.call @quic_keys_init(%sk, %suite, %sec) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @ct_wipe(%init, %c32) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%sec, %c32) : (!llvm.ptr, i64) -> ()
    %a = arith.ori %e1, %k1 : i64
    %b = arith.ori %e2, %k2 : i64
    %r = arith.ori %a, %b : i64
    return %r : i64
  }

  // ---- Header protection (RFC 9001 §5.4) ----

  func.func @quic_hp_mask(%k: !llvm.ptr, %sample: !llvm.ptr, %mask: !llvm.ptr) {
    %c5 = arith.constant 5 : i64
    %c64 = arith.constant 64 : i64
    %one = arith.constant 1 : i32
    %blk = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %hk = layout.addr %k, @quic_keys::@hp : !llvm.ptr
    %suite = layout.load %k, @quic_keys::@suite : !llvm.ptr -> i64
    %chacha = arith.constant 4867 : i64
    %isc = arith.cmpi eq, %suite, %chacha : i64
    scf.if %isc {
      // Little-endian load (x86-64).
      %ctr = llvm.load %sample {alignment = 1 : i64} : !llvm.ptr -> i32
      %nonce = llvm.getelementptr %sample[4] : (!llvm.ptr) -> !llvm.ptr, i8
      func.call @chacha20_block(%blk, %hk, %ctr, %nonce) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> ()
    } else {
      llvm.call @aes_encrypt_block(%hk, %blk, %sample) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %m = llvm.call @memcpy(%mask, %blk, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ct_wipe(%blk, %c64) : (!llvm.ptr, i64) -> ()
    return
  }

  // Applies header protection to a packet whose pnlen-byte packet number
  // starts at pn_off (the mask is an XOR, but removal must read pnlen from
  // the unmasked first byte, so it has its own routine below).
  func.func private @qp_protect(%k: !llvm.ptr, %pkt: !llvm.ptr, %pnoff: i64, %pnlen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c31 = arith.constant 31 : i64
    %c128 = arith.constant 128 : i64
    %one = arith.constant 1 : i32
    %mask = llvm.alloca %one x !llvm.array<8 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %so = arith.addi %pnoff, %c4 : i64
    %sample = llvm.getelementptr %pkt[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @quic_hp_mask(%k, %sample, %mask) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %b0 = func.call @ld8(%pkt, %c0) : (!llvm.ptr, i64) -> i64
    %lb = arith.andi %b0, %c128 : i64
    %long = arith.cmpi ne, %lb, %c0 : i64
    %fm = arith.select %long, %c15, %c31 : i64
    %m0 = func.call @ld8(%mask, %c0) : (!llvm.ptr, i64) -> i64
    %mm = arith.andi %m0, %fm : i64
    %nb0 = arith.xori %b0, %mm : i64
    func.call @st8(%pkt, %c0, %nb0) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %pnlen step %c1 : i64 {
      %at = arith.addi %pnoff, %i : i64
      %mi = arith.addi %i, %c1 : i64
      %x = func.call @ld8(%pkt, %at) : (!llvm.ptr, i64) -> i64
      %y = func.call @ld8(%mask, %mi) : (!llvm.ptr, i64) -> i64
      %z = arith.xori %x, %y : i64
      func.call @st8(%pkt, %at, %z) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func @quic_hp_remove(%k: !llvm.ptr, %pkt: !llvm.ptr, %len: i64, %pnoff: i64, %largest: i64, %pnout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c20 = arith.constant 20 : i64
    %c31 = arith.constant 31 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %need = arith.addi %pnoff, %c20 : i64
    %short = arith.cmpi ult, %len, %need : i64
    cf.cond_br %short, ^bad, ^go
  ^go:
    %one = arith.constant 1 : i32
    %mask = llvm.alloca %one x !llvm.array<8 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %so = arith.addi %pnoff, %c4 : i64
    %sample = llvm.getelementptr %pkt[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @quic_hp_mask(%k, %sample, %mask) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %b0 = func.call @ld8(%pkt, %c0) : (!llvm.ptr, i64) -> i64
    %lb = arith.andi %b0, %c128 : i64
    %long = arith.cmpi ne, %lb, %c0 : i64
    %fm = arith.select %long, %c15, %c31 : i64
    %m0 = func.call @ld8(%mask, %c0) : (!llvm.ptr, i64) -> i64
    %mm = arith.andi %m0, %fm : i64
    %nb0 = arith.xori %b0, %mm : i64
    func.call @st8(%pkt, %c0, %nb0) : (!llvm.ptr, i64, i64) -> ()
    %pl = arith.andi %nb0, %c3 : i64
    %pnlen = arith.addi %pl, %c1 : i64
    %trunc = scf.for %i = %c0 to %pnlen step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %at = arith.addi %pnoff, %i : i64
      %mi = arith.addi %i, %c1 : i64
      %x = func.call @ld8(%pkt, %at) : (!llvm.ptr, i64) -> i64
      %y = func.call @ld8(%mask, %mi) : (!llvm.ptr, i64) -> i64
      %z = arith.xori %x, %y : i64
      func.call @st8(%pkt, %at, %z) : (!llvm.ptr, i64, i64) -> ()
      %s = arith.shli %acc, %c8 : i64
      %a = arith.ori %s, %z : i64
      scf.yield %a : i64
    }
    %nbits = arith.muli %pnlen, %c8 : i64
    %pn = func.call @quic_pn_decode(%largest, %trunc, %nbits) : (i64, i64, i64) -> i64
    llvm.store %pn, %pnout {alignment = 1 : i64} : i64, !llvm.ptr
    %hl = arith.addi %pnoff, %pnlen : i64
    return %hl : i64
  ^bad:
    return %m1 : i64
  }

  // ---- Packet numbers (RFC 9000 §17.1, Appendix A.2 / A.3) ----

  func.func @quic_pn_len(%pn: i64, %largest_acked: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %l1 = arith.constant 128 : i64
    %l2 = arith.constant 32768 : i64
    %l3 = arith.constant 8388608 : i64
    // largest_acked = -1 makes this pn + 1, the A.2 "no ACK yet" case.
    %unacked = arith.subi %pn, %largest_acked : i64
    %a = arith.cmpi ult, %unacked, %l1 : i64
    %b = arith.cmpi ult, %unacked, %l2 : i64
    %c = arith.cmpi ult, %unacked, %l3 : i64
    %r3 = arith.select %c, %c3, %c4 : i64
    %r2 = arith.select %b, %c2, %r3 : i64
    %r = arith.select %a, %c1, %r2 : i64
    return %r : i64
  }

  func.func @quic_pn_decode(%largest: i64, %truncated: i64, %nbits: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c62 = arith.constant 4611686018427387904 : i64
    %expected = arith.addi %largest, %c1 : i64
    %win = arith.shli %c1, %nbits : i64
    %hwin = arith.shrui %win, %c1 : i64
    %mask = arith.subi %win, %c1 : i64
    %all = arith.constant -1 : i64
    %nmask = arith.xori %mask, %all : i64
    %hi = arith.andi %expected, %nmask : i64
    %cand = arith.ori %hi, %truncated : i64
    %lo_edge = arith.subi %expected, %hwin : i64
    %hi_edge = arith.addi %expected, %hwin : i64
    %top = arith.subi %c62, %win : i64
    %u1 = arith.cmpi sle, %cand, %lo_edge : i64
    %u2 = arith.cmpi slt, %cand, %top : i64
    %up = arith.andi %u1, %u2 : i1
    %d1 = arith.cmpi sgt, %cand, %hi_edge : i64
    %d2 = arith.cmpi sge, %cand, %win : i64
    %down = arith.andi %d1, %d2 : i1
    %plus = arith.addi %cand, %win : i64
    %minus = arith.subi %cand, %win : i64
    %r0 = arith.select %down, %minus, %cand : i64
    %r = arith.select %up, %plus, %r0 : i64
    return %r : i64
  }

  // ---- Payload protection (RFC 9001 §5.3) ----

  // nonce = iv XOR (pn as 64-bit big-endian in bytes 4..12).
  func.func private @qp_nonce(%k: !llvm.ptr, %pn: i64, %nonce: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %iv = layout.addr %k, @quic_keys::@iv : !llvm.ptr
    %m = llvm.call @memcpy(%nonce, %iv, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %at = arith.addi %i, %c4 : i64
      %k7 = arith.subi %c7, %i : i64
      %sh = arith.muli %k7, %c8 : i64
      %w = arith.shrui %pn, %sh : i64
      %x = func.call @ld8(%nonce, %at) : (!llvm.ptr, i64) -> i64
      %y = arith.xori %x, %w : i64
      func.call @st8(%nonce, %at, %y) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // The AEAD job of a packet: nonce from pn, AAD = pkt[0, hdrlen), the
  // plen payload bytes sealed or opened in place.
  func.func private @qp_job(%k: !llvm.ptr, %pkt: !llvm.ptr, %hdrlen: i64, %pn: i64, %plen: i64, %job: !llvm.ptr) {
    %nonce = layout.addr %job, @aead_job::@nonce : !llvm.ptr
    func.call @qp_nonce(%k, %pn, %nonce) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %body = llvm.getelementptr %pkt[%hdrlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %pkt, %job, @aead_job::@aad : !llvm.ptr, !llvm.ptr
    layout.store %hdrlen, %job, @aead_job::@aad_len : i64, !llvm.ptr
    layout.store %body, %job, @aead_job::@in : !llvm.ptr, !llvm.ptr
    layout.store %plen, %job, @aead_job::@len : i64, !llvm.ptr
    layout.store %body, %job, @aead_job::@out : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @quic_sealq_add(%q: !llvm.ptr, %k: !llvm.ptr, %pkt: !llvm.ptr, %hdrlen: i64, %pnlen: i64, %pn: i64, %plen: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %i = layout.load %q, @quic_sealq::@n : !llvm.ptr -> i64
    layout.store %k, %q, @quic_sealq::@keys[%i] : !llvm.ptr, !llvm.ptr
    layout.store %pkt, %q, @quic_sealq::@pkt[%i] : !llvm.ptr, !llvm.ptr
    layout.store %hdrlen, %q, @quic_sealq::@hl[%i] : i64, !llvm.ptr
    layout.store %pnlen, %q, @quic_sealq::@pnlen[%i] : i64, !llvm.ptr
    %job = layout.addr %q, @quic_sealq::@jobs[%i] : !llvm.ptr
    func.call @qp_job(%k, %pkt, %hdrlen, %pn, %plen, %job) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    %i1 = arith.addi %i, %c1 : i64
    layout.store %i1, %q, @quic_sealq::@n : i64, !llvm.ptr
    %t = arith.addi %hdrlen, %plen : i64
    %total = arith.addi %t, %c16 : i64
    return %total : i64
  }

  func.func @quic_sealq_flush(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %jsz = layout.size @aead_job
    %n = layout.load %q, @quic_sealq::@n : !llvm.ptr -> i64
    %jobs = layout.addr %q, @quic_sealq::@jobs : !llvm.ptr
    // Runs of consecutive packets under one key: one batch each.
    %res:2 = scf.while (%lo = %c0, %acc = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %lo, %n : i64
      scf.condition(%more) %lo, %acc : i64, i64
    } do {
    ^bb0(%lo: i64, %acc: i64):
      %k = layout.load %q, @quic_sealq::@keys[%lo] : !llvm.ptr -> !llvm.ptr
      %hi = scf.while (%j = %lo) : (i64) -> i64 {
        %j1 = arith.addi %j, %c1 : i64
        %in = arith.cmpi slt, %j1, %n : i64
        %same = scf.if %in -> (i1) {
          %kj = layout.load %q, @quic_sealq::@keys[%j1] : !llvm.ptr -> !llvm.ptr
          %e = llvm.icmp "eq" %kj, %k : !llvm.ptr
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%same) %j1 : i64
      } do {
      ^bb0(%j: i64):
        scf.yield %j : i64
      }
      // hi: the first index past the run.
      %end0 = arith.addi %lo, %c1 : i64
      %end = arith.maxsi %hi, %end0 : i64
      %cnt = arith.subi %end, %lo : i64
      %jo = arith.muli %lo, %jsz : i64
      %jp = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ctx = layout.load %k, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
      %b = func.call @aead_seal_batch(%ctx, %jp, %cnt, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %bad = arith.cmpi slt, %b, %c0 : i64
      %m1 = arith.constant -1 : i64
      %acc2 = arith.select %bad, %m1, %acc : i64
      scf.yield %end, %acc2 : i64, i64
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %k = layout.load %q, @quic_sealq::@keys[%i] : !llvm.ptr -> !llvm.ptr
      %pkt = layout.load %q, @quic_sealq::@pkt[%i] : !llvm.ptr -> !llvm.ptr
      %hl = layout.load %q, @quic_sealq::@hl[%i] : !llvm.ptr -> i64
      %pnlen = layout.load %q, @quic_sealq::@pnlen[%i] : !llvm.ptr -> i64
      %pnoff = arith.subi %hl, %pnlen : i64
      func.call @qp_protect(%k, %pkt, %pnoff, %pnlen) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    layout.store %c0, %q, @quic_sealq::@n : i64, !llvm.ptr
    return %res#1 : i64
  }

  // One packet: the n = 1 batch.
  func.func @quic_seal_packet(%k: !llvm.ptr, %pkt: !llvm.ptr, %hdrlen: i64, %pnlen: i64, %pn: i64, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %jsz = layout.size @aead_job
    %job = llvm.alloca %jsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @qp_job(%k, %pkt, %hdrlen, %pn, %plen, %job) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    %ctx = layout.load %k, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
    %b = func.call @aead_seal_batch(%ctx, %job, %c1, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %b, %c0 : i64
    cf.cond_br %ok, ^protect, ^bad
  ^protect:
    %pnoff = arith.subi %hdrlen, %pnlen : i64
    func.call @qp_protect(%k, %pkt, %pnoff, %pnlen) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %t = arith.addi %hdrlen, %plen : i64
    %total = arith.addi %t, %c16 : i64
    return %total : i64
  ^bad:
    return %m1 : i64
  }

  func.func @quic_open_job(%k: !llvm.ptr, %pkt: !llvm.ptr, %hdrlen: i64, %len: i64, %pn: i64, %job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %clen = arith.subi %len, %hdrlen : i64
    %short = arith.cmpi slt, %clen, %c16 : i64
    %r = arith.select %short, %m1, %c0 : i64
    scf.if %short {
    } else {
      func.call @qp_job(%k, %pkt, %hdrlen, %pn, %clen, %job) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    }
    return %r : i64
  }

  // ---- Headers (RFC 9000 §17) ----

  func.func @quic_parse_header(%p: !llvm.ptr, %len: i64, %sdl: i64, %h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %hsz = layout.size @quic_hdr
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %z8 = arith.constant 0 : i8
    %zh = llvm.call @memset(%h, %z8, %hsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %empty = arith.cmpi eq, %len, %c0 : i64
    cf.cond_br %empty, ^bad, ^first
  ^first:
    %b0 = func.call @ld8(%p, %c0) : (!llvm.ptr, i64) -> i64
    %lb = arith.andi %b0, %c128 : i64
    %fb = arith.andi %b0, %c64 : i64
    %fixed = arith.cmpi ne, %fb, %c0 : i64
    %long = arith.cmpi ne, %lb, %c0 : i64
    cf.cond_br %long, ^long, ^short
  ^short:
    %sneed = arith.addi %sdl, %c1 : i64
    %sfits = arith.cmpi ule, %sneed, %len : i64
    %sok = arith.andi %fixed, %sfits : i1
    cf.cond_br %sok, ^short_ok, ^bad
  ^short_ok:
    %sd = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %t4 = arith.constant 4 : i64
    layout.store %t4, %h, @quic_hdr::@type : i64, !llvm.ptr
    layout.store %c1, %h, @quic_hdr::@version : i64, !llvm.ptr
    layout.store %sd, %h, @quic_hdr::@dcid : !llvm.ptr, !llvm.ptr
    layout.store %sdl, %h, @quic_hdr::@dcid_len : i64, !llvm.ptr
    layout.store %sneed, %h, @quic_hdr::@pn_off : i64, !llvm.ptr
    layout.store %len, %h, @quic_hdr::@pkt_len : i64, !llvm.ptr
    return %c0 : i64
  ^long:
    // First byte, version, DCID length and SCID length at minimum.
    %lfits = arith.cmpi uge, %len, %c7 : i64
    cf.cond_br %lfits, ^ver, ^bad
  ^ver:
    %vp = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %vraw = llvm.load %vp {alignment = 1 : i64} : !llvm.ptr -> i32
    %vbe = llvm.intr.bswap(%vraw) : (i32) -> i32
    %ver = arith.extui %vbe : i32 to i64
    %dl = func.call @ld8(%p, %c5) : (!llvm.ptr, i64) -> i64
    %slo = arith.addi %dl, %c6 : i64
    %dfits = arith.cmpi ult, %slo, %len : i64
    cf.cond_br %dfits, ^scid, ^bad
  ^scid:
    %sl = func.call @ld8(%p, %slo) : (!llvm.ptr, i64) -> i64
    %so = arith.addi %slo, %c1 : i64
    %pos = arith.addi %so, %sl : i64
    %cfits = arith.cmpi ule, %pos, %len : i64
    cf.cond_br %cfits, ^cids, ^bad
  ^cids:
    %dp = llvm.getelementptr %p[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %sp = llvm.getelementptr %p[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %c1, %h, @quic_hdr::@long : i64, !llvm.ptr
    layout.store %ver, %h, @quic_hdr::@version : i64, !llvm.ptr
    layout.store %dp, %h, @quic_hdr::@dcid : !llvm.ptr, !llvm.ptr
    layout.store %dl, %h, @quic_hdr::@dcid_len : i64, !llvm.ptr
    layout.store %sp, %h, @quic_hdr::@scid : !llvm.ptr, !llvm.ptr
    layout.store %sl, %h, @quic_hdr::@scid_len : i64, !llvm.ptr
    %v1 = arith.cmpi eq, %ver, %c1 : i64
    cf.cond_br %v1, ^v1, ^other
  ^other:
    return %m2 : i64
  ^v1:
    %dbig = arith.cmpi ugt, %dl, %c20 : i64
    %sbig = arith.cmpi ugt, %sl, %c20 : i64
    %big = arith.ori %dbig, %sbig : i1
    %nofix = arith.cmpi eq, %fb, %c0 : i64
    %reject = arith.ori %big, %nofix : i1
    cf.cond_br %reject, ^bad, ^type
  ^type:
    %t0 = arith.shrui %b0, %c4 : i64
    %type = arith.andi %t0, %c3 : i64
    layout.store %type, %h, @quic_hdr::@type : i64, !llvm.ptr
    %retry = arith.cmpi eq, %type, %c3 : i64
    cf.cond_br %retry, ^retry, ^notretry
  ^retry:
    %rrest = arith.subi %len, %pos : i64
    %rtag = arith.cmpi sge, %rrest, %c16 : i64
    cf.cond_br %rtag, ^retry_ok, ^bad
  ^retry_ok:
    %rtp = llvm.getelementptr %p[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rtl = arith.subi %rrest, %c16 : i64
    layout.store %rtp, %h, @quic_hdr::@token : !llvm.ptr, !llvm.ptr
    layout.store %rtl, %h, @quic_hdr::@token_len : i64, !llvm.ptr
    layout.store %pos, %h, @quic_hdr::@pn_off : i64, !llvm.ptr
    layout.store %len, %h, @quic_hdr::@pkt_len : i64, !llvm.ptr
    return %c0 : i64
  ^notretry:
    %one = arith.constant 1 : i32
    %tmp = llvm.alloca %one x i64 {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %initial = arith.cmpi eq, %type, %c0 : i64
    cf.cond_br %initial, ^token, ^length(%pos : i64)
  ^token:
    %tp = llvm.getelementptr %p[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tav = arith.subi %len, %pos : i64
    %tn = func.call @quic_varint_get(%tp, %tav, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %tbad = arith.cmpi slt, %tn, %c0 : i64
    cf.cond_br %tbad, ^bad, ^tokbody
  ^tokbody:
    %tl = llvm.load %tmp {alignment = 8 : i64} : !llvm.ptr -> i64
    %tok = arith.addi %pos, %tn : i64
    %trest = arith.subi %len, %tok : i64
    %tfits = arith.cmpi ule, %tl, %trest : i64
    cf.cond_br %tfits, ^tokok, ^bad
  ^tokok:
    %tkp = llvm.getelementptr %p[%tok] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %tkp, %h, @quic_hdr::@token : !llvm.ptr, !llvm.ptr
    layout.store %tl, %h, @quic_hdr::@token_len : i64, !llvm.ptr
    %after = arith.addi %tok, %tl : i64
    cf.br ^length(%after : i64)
  ^length(%q: i64):
    %lp = llvm.getelementptr %p[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lav = arith.subi %len, %q : i64
    %ln = func.call @quic_varint_get(%lp, %lav, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %lbad = arith.cmpi slt, %ln, %c0 : i64
    cf.cond_br %lbad, ^bad, ^lenbody
  ^lenbody:
    %plen = llvm.load %tmp {alignment = 8 : i64} : !llvm.ptr -> i64
    %pnoff = arith.addi %q, %ln : i64
    %lrest = arith.subi %len, %pnoff : i64
    %lfit = arith.cmpi ule, %plen, %lrest : i64
    cf.cond_br %lfit, ^lenok, ^bad
  ^lenok:
    %pktlen = arith.addi %pnoff, %plen : i64
    layout.store %pnoff, %h, @quic_hdr::@pn_off : i64, !llvm.ptr
    layout.store %pktlen, %h, @quic_hdr::@pkt_len : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %m1 : i64
  }

  // Bytes 1..5 = version (big-endian), then the two length-prefixed
  // connection IDs; returns the offset after the SCID.
  func.func private @put_ver_cids(%out: !llvm.ptr, %ver: i64, %dcid: !llvm.ptr, %dl: i64, %scid: !llvm.ptr, %sl: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    func.call @put_be(%out, %c1, %ver, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @st8(%out, %c5, %dl) : (!llvm.ptr, i64, i64) -> ()
    %dp = llvm.getelementptr %out[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %m1 = llvm.call @memcpy(%dp, %dcid, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %slo = arith.addi %dl, %c6 : i64
    func.call @st8(%out, %slo, %sl) : (!llvm.ptr, i64, i64) -> ()
    %so = arith.addi %slo, %c1 : i64
    %sp = llvm.getelementptr %out[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m2 = llvm.call @memcpy(%sp, %scid, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %end = arith.addi %so, %sl : i64
    return %end : i64
  }

  func.func @quic_write_long(%out: !llvm.ptr, %type: i64, %dcid: !llvm.ptr, %dl: i64, %scid: !llvm.ptr, %sl: i64, %tok: !llvm.ptr, %tl: i64, %pnlen: i64, %pn: i64, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c192 = arith.constant 192 : i64
    %m1 = arith.constant -1 : i64
    %ts = arith.shli %type, %c4 : i64
    %pl = arith.subi %pnlen, %c1 : i64
    %b0a = arith.ori %c192, %ts : i64
    %b0 = arith.ori %b0a, %pl : i64
    func.call @st8(%out, %c0, %b0) : (!llvm.ptr, i64, i64) -> ()
    %pos = func.call @put_ver_cids(%out, %c1, %dcid, %dl, %scid, %sl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %initial = arith.cmpi eq, %type, %c0 : i64
    %q = scf.if %initial -> (i64) {
      %tp = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = func.call @quic_varint_put(%tp, %tl) : (!llvm.ptr, i64) -> i64
      %tb = arith.addi %pos, %n : i64
      %tbp = llvm.getelementptr %out[%tb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%tbp, %tok, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %e = arith.addi %tb, %tl : i64
      scf.yield %e : i64
    } else {
      scf.yield %pos : i64
    }
    %l0 = arith.addi %pnlen, %plen : i64
    %length = arith.addi %l0, %c16 : i64
    %lp = llvm.getelementptr %out[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ln = func.call @quic_varint_put_n(%lp, %length, %c2) : (!llvm.ptr, i64, i64) -> i64
    %lok = arith.cmpi eq, %ln, %c2 : i64
    cf.cond_br %lok, ^pn, ^bad
  ^pn:
    %pno = arith.addi %q, %c2 : i64
    func.call @put_be(%out, %pno, %pn, %pnlen) : (!llvm.ptr, i64, i64, i64) -> ()
    %end = arith.addi %pno, %pnlen : i64
    return %end : i64
  ^bad:
    return %m1 : i64
  }

  func.func @quic_write_short(%out: !llvm.ptr, %dcid: !llvm.ptr, %dl: i64, %kp: i64, %pnlen: i64, %pn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %ks = arith.shli %kp, %c2 : i64
    %pl = arith.subi %pnlen, %c1 : i64
    %b0a = arith.ori %c64, %ks : i64
    %b0 = arith.ori %b0a, %pl : i64
    func.call @st8(%out, %c0, %b0) : (!llvm.ptr, i64, i64) -> ()
    %dp = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%dp, %dcid, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %pno = arith.addi %dl, %c1 : i64
    func.call @put_be(%out, %pno, %pn, %pnlen) : (!llvm.ptr, i64, i64, i64) -> ()
    %end = arith.addi %pno, %pnlen : i64
    return %end : i64
  }

  func.func @quic_write_vn(%out: !llvm.ptr, %dcid: !llvm.ptr, %dl: i64, %scid: !llvm.ptr, %sl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c192 = arith.constant 192 : i64
    func.call @st8(%out, %c0, %c192) : (!llvm.ptr, i64, i64) -> ()
    %pos = func.call @put_ver_cids(%out, %c0, %dcid, %dl, %scid, %sl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @put_be(%out, %pos, %c1, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %end = arith.addi %pos, %c4 : i64
    return %end : i64
  }

  // ---- Retry integrity (RFC 9001 §5.8) ----

  // The AES-128-GCM context of the fixed Retry key, built on first use and
  // published with a compare-exchange (a racing loser frees its copy);
  // null when out of memory.
  func.func private @retry_aead() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @retry_ctx : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %have = arith.cmpi ne, %v, %c0 : i64
    %r = scf.if %have -> (!llvm.ptr) {
      %p = llvm.inttoptr %v : i64 to !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      %key = llvm.mlir.addressof @retry_key : !llvm.ptr
      %ctx = algo.aead_init aes128gcm %key
      %ci = llvm.ptrtoint %ctx : !llvm.ptr to i64
      %pair = llvm.cmpxchg %g, %c0, %ci acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
      %prev = llvm.extractvalue %pair[0] : !llvm.struct<(i64, i1)>
      %w = scf.if %won -> (!llvm.ptr) {
        scf.yield %ctx : !llvm.ptr
      } else {
        algo.aead_free %ctx
        %p = llvm.inttoptr %prev : i64 to !llvm.ptr
        scf.yield %p : !llvm.ptr
      }
      scf.yield %w : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @quic_retry_tag(%odcid: !llvm.ptr, %odl: i64, %pkt: !llvm.ptr, %len: i64, %tag: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %cmax = arith.constant 2048 : i64
    %m22 = arith.constant -22 : i64
    %obig = arith.cmpi ugt, %odl, %c20 : i64
    %lneg = arith.cmpi slt, %len, %c0 : i64
    %lbig = arith.cmpi sgt, %len, %cmax : i64
    %b0 = arith.ori %obig, %lneg : i1
    %bad = arith.ori %b0, %lbig : i1
    cf.cond_br %bad, ^bad, ^go
  ^go:
    %one = arith.constant 1 : i32
    // Pseudo-packet: 1 + 20 + 2048 bytes at most.
    %pp = llvm.alloca %one x !llvm.array<2072 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    func.call @st8(%pp, %c0, %odl) : (!llvm.ptr, i64, i64) -> ()
    %po = llvm.getelementptr %pp[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %m1 = llvm.call @memcpy(%po, %odcid, %odl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %pk = arith.addi %odl, %c1 : i64
    %pq = llvm.getelementptr %pp[%pk] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m2 = llvm.call @memcpy(%pq, %pkt, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %alen = arith.addi %pk, %len : i64
    %nonce = llvm.mlir.addressof @retry_nonce : !llvm.ptr
    %ctx = func.call @retry_aead() : () -> !llvm.ptr
    %nullc = llvm.mlir.zero : !llvm.ptr
    %noctx = llvm.icmp "eq" %ctx, %nullc : !llvm.ptr
    cf.cond_br %noctx, ^bad, ^seal
  ^seal:
    %sok = algo.aead_seal %ctx, %nonce, %pp, %alen, %tag, %c0, %tag
    cf.cond_br %sok, ^done, ^bad
  ^done:
    return %c0 : i64
  ^bad:
    return %m22 : i64
  }

  func.func @quic_write_retry(%out: !llvm.ptr, %cap: i64, %dcid: !llvm.ptr, %dl: i64, %scid: !llvm.ptr, %sl: i64, %tok: !llvm.ptr, %tl: i64, %odcid: !llvm.ptr, %odl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c240 = arith.constant 240 : i64
    %m22 = arith.constant -22 : i64
    %need0 = arith.addi %dl, %sl : i64
    %need1 = arith.addi %need0, %tl : i64
    %need2 = arith.addi %need1, %c7 : i64
    %need = arith.addi %need2, %c16 : i64
    %dbig = arith.cmpi ugt, %dl, %c20 : i64
    %sbig = arith.cmpi ugt, %sl, %c20 : i64
    %notok = arith.cmpi sle, %tl, %c0 : i64
    %nofit = arith.cmpi sgt, %need, %cap : i64
    %b0 = arith.ori %dbig, %sbig : i1
    %b1 = arith.ori %b0, %notok : i1
    %bad = arith.ori %b1, %nofit : i1
    cf.cond_br %bad, ^bad, ^build
  ^build:
    llvm.call @rng_bytes(%out, %c1) : (!llvm.ptr, i64) -> ()
    %r = func.call @ld8(%out, %c0) : (!llvm.ptr, i64) -> i64
    %lo = arith.andi %r, %c15 : i64
    %b = arith.ori %c240, %lo : i64
    func.call @st8(%out, %c0, %b) : (!llvm.ptr, i64, i64) -> ()
    %pos = func.call @put_ver_cids(%out, %c1, %dcid, %dl, %scid, %sl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %tp = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%tp, %tok, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %body = arith.addi %pos, %tl : i64
    %tagp = llvm.getelementptr %out[%body] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = func.call @quic_retry_tag(%odcid, %odl, %out, %body, %tagp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %tok_ok = arith.cmpi eq, %t, %c0 : i64
    cf.cond_br %tok_ok, ^done, ^bad
  ^done:
    return %need : i64
  ^bad:
    return %m22 : i64
  }

  func.func @quic_retry_verify(%pkt: !llvm.ptr, %len: i64, %odcid: !llvm.ptr, %odl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c23 = arith.constant 23 : i64
    %false = arith.constant false
    %short = arith.cmpi slt, %len, %c23 : i64
    cf.cond_br %short, ^no, ^tag
  ^tag:
    %one = arith.constant 1 : i32
    %t = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %body = arith.subi %len, %c16 : i64
    %r = func.call @quic_retry_tag(%odcid, %odl, %pkt, %body, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %rok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %rok, ^cmp, ^no
  ^cmp:
    %rt = llvm.getelementptr %pkt[%body] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %eq = llvm.call @ct_memeq(%t, %rt, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %eq, %c1 : i64
    return %ok : i1
  ^no:
    return %false : i1
  }
}
