// TLS 1.3 endpoint configuration shared by any number of connections.
//
//   tls_config_new(is_server) -> cfg | null (out of memory)
//     defaults: cipher suites TLS_AES_128_GCM_SHA256, TLS_CHACHA20_POLY1305_
//     SHA256, TLS_AES_256_GCM_SHA384 (preference order); groups
//     X25519MLKEM768 (0x11EC, draft-ietf-tls-ecdhe-mlkem), X25519 and
//     secp256r1 (0x0017, RFC 8446 §4.2.8.2), with a client key share for
//     the first two; peer verification on for clients against
//     the compiled-in trust store (@x509_trust_store from r0-gen certs) and
//     the clock civil_ns (SNTP, else the RTC); servers get a random session-ticket key and
//     send one NewSessionTicket per connection.
//   tls_config_free(cfg)                        drops a reference (the
//       creator's or one from tls_config_ref); the last one wipes the key
//       material and frees the configuration
//   tls_config_ref(cfg) -> cfg                  one more reference (atomic):
//       one configuration read by concurrent handshakes, e.g. the QUIC
//       endpoint's snapshot that each of its connections holds
//   tls_config_gen(cfg) -> u64                  changes with every setter
//       call, so the holder of a snapshot (tls_config_dup) can tell when
//       it is stale
//   tls_config_dup(cfg) -> copy | null          a snapshot with one
//       reference: its own copy of the key material and of the early-data
//       ctx (freed with it); the chain, trust anchors, session and strike
//       register are still referenced, not copied, and the copy owns
//       neither the register nor the ticket key
//   tls_config_set_suites(cfg, u16 *suites, n) -> 0 | -22
//   tls_config_set_groups(cfg, u16 *groups, n, nshares) -> 0 | -22
//       groups from 0x11EC, 0x001D, 0x0017 (n 1..4); a client sends key
//       shares for the first nshares groups (>= 1)
//   tls_config_set_trust(cfg, anchors, n)       x509 trust anchor table
//   tls_config_set_verify(cfg, on)              0 = accept any peer chain
//                                               (its leaf key still signs)
//   tls_config_set_time(cfg, unix_seconds)      0 = civil_ns
//   tls_config_set_server_name(cfg, name, len) -> 0 | -22   reference
//       identity the server certificate must match (RFC 9525: a DNS name,
//       or an IPv4 / IPv6 literal matched against iPAddress entries) and,
//       for a DNS name, the SNI sent (RFC 6066 §3: never an IP literal)
//   tls_config_set_alpn(cfg, list, len) -> 0 | -22
//       ProtocolNameList contents (u8 length || name)..., at most 255 bytes,
//       in preference order
//   tls_config_set_cert(cfg, chain, n, key_type, key) -> 0 | -22
//       chain = n (1..4) entries {ptr der, i64 len}, leaf first; key
//       (copied): key_type 1 = Ed25519 with the 32-byte RFC 8032 seed
//       (CertificateVerify ed25519, 0x0807; the public key derived for the
//       check below is kept, so a signature does not derive it again),
//       2 = ECDSA P-256 with the
//       32-byte big-endian private scalar in [1, n-1]
//       (ecdsa_secp256r1_sha256, 0x0403), 3 = ML-DSA-65 with the 4032-byte
//       FIPS 204 private key (mldsa65, 0x0905, draft-ietf-tls-mldsa).
//       Types 1 and 2 share one slot; type 3 has its own, so a
//       configuration can hold a classical and an ML-DSA credential at
//       once, and the handshake signs with the one whose scheme comes first
//       in the peer's signature_algorithms (tls_hs_pick_scheme).  -22
//       unless the key belongs to the leaf's subjectPublicKey (x509_spki;
//       one leaf parse per call): types 1-2 derive the public key and
//       compare it, type 3 compares the key's tr with SHAKE256(public key,
//       64) (FIPS 204 Algorithm 6 line 9).  A server presents it; a client
//       answers a CertificateRequest with it (RFC 8446 §4.4.2)
//   tls_config_set_client_auth(cfg, mode) -> 0 | -22
//       server: 0 no CertificateRequest (default), 1 request a client
//       certificate, 2 require one (certificate_required otherwise); the
//       client chain is checked against the trust anchors for clientAuth
//       when verification is on (tls_config_set_verify)
//   tls_config_set_session(cfg, session)        client: offer this session
//                                               (@tls_session) for PSK
//                                               resumption; null = none
//   tls_config_set_early_data(cfg, enable, ctx, ctxlen) -> 0 | -22 | -12
//       0-RTT (RFC 8446 §2.3, §4.2.10; RFC 9001 §4.6).  enable is 0 or 1
//       and ctx may be null only with ctxlen 0 (-22 otherwise).  Early
//       data is only offered or accepted by a handshake in QUIC mode
//       (tls_hs_set_quic); it never runs over a byte stream.
//       Client: enable = 1 offers early data whenever the configured
//       session allows it; ctx is ignored.  Server: tickets carry
//       early_data with max_early_data_size 0xffffffff (RFC 9001 §4.6.1)
//       and bind SHA-256(ctx[0..ctxlen)), the remembered application/
//       transport context, which must be unchanged to accept early data
//       (ctx pointer kept, not copied).  The first enabling call on a
//       server configuration without a strike register allocates one (-12
//       without memory) and marks the configuration its owner; copies
//       from tls_config_dup share the register but do not own it, so only
//       the owner (the template) frees it.
//
// A copy from tls_config_dup must not outlive its template (chain,
// anchors, session and strike register are the template's).
//
// Layout: @tls_config (guest/layout/tls_config.mlir), read by
// net/tls/hs_*.mlir.  A server configuration from tls_config_new
// holds a random ticket key as a ChaCha20-Poly1305 context (algo.aead_init,
// keyed once) and owns it; tls_config_dup copies share it.
//
// Strike register (single-use tickets, RFC 8446 §8.1), TLS_STRIKE_BYTES =
// 98304: slots[4096] {k0, k1 (the 16-byte ticket id), state}, every field
// accessed atomically; no lock.  state is 0 for a never-used slot, a busy
// tag 2^63 | k0 >> 1 while its claimer writes the id, else the entry's
// expiry in ns (in [2, 2^63)).  Ticket ids are random and chosen by the
// server (sealed inside the ticket, not attacker-controlled), so an id's
// home is its first 8 bytes modulo the slot count and it lives in the
// window of 32 slots from there (linear probing).
//   Insert (Purcell and Harris, "Non-blocking hashtables with open
//   addressing", DISC 2005, specialised to insert-if-absent with lazy
//   expiry): scan the window up to its first never-used slot; the id
//   published there, or a slot busy with its tag, is a replay.  The first
//   never-used slot or the first expired slot met (expiry <= now: lazy
//   expiry, no sweeper) is claimed by one CAS of its state to the busy
//   tag; the id and then the expiry are stored (release).  A failed CAS
//   rescans (another insert made progress: lock-free).  Then the window is
//   scanned again: when the same id is busy or published in another slot
//   (two inserts that chose different slots), the inserter that sees the
//   other gives up.  Both claims and both rescans are sequentially
//   consistent, so of two such inserters at least one sees the other
//   (Dekker): never two accepts for one id.  Two different slots are only
//   chosen when an earlier slot expired between the two scans, and then
//   both may give up, failing closed (the early data is refused, the
//   handshake goes on in 1-RTT).  Slots never return to never-used, so an
//   id never lies beyond the first never-used slot of its window: scans
//   stop there.  Busy and key words: a 2^-63 tag or 2^-128 id coincidence
//   is reported as a replay (fails closed).
//   tls_strike_use(reg, id[16], expiry_ns, now_ns) -> 0 recorded (fresh) |
//       1 already present (replay) | 2 every slot of the id's window holds
//       a live id (the caller fails closed)
// Cost: O(window) = 32 slot reads worst case, O(1) expected at the load
// factors 0-RTT bursts reach; no shared lock, so 0-RTT accepts on
// different QUIC shards and TLS connections run in parallel (parallel
// audit B13).  The previous design was one spinlock over all slots.
// Tested by test_tls_strike_concurrent (tasks on every CPU insert each id
// of a set several times: exactly one accept per id; expired slots are
// reused) and the 0-RTT handshake tests; measured there (ns per insert,
// one task against all CPUs): on a host loaded to a load average of
// 84-130 (20 cores, 4 vCPUs) 42 / 66 / 15732 ns per insert from one task
// against 65 / 56 / 55 ns with tasks on all CPUs (docs/SPEC.md §19.6).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @tls_suite_hl(i64) -> i64
  func.func private @ecdsa_p256_pubkey(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ed25519_public_key(!llvm.ptr, !llvm.ptr)
  llvm.func @x509_spki(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @shake256(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.mlir.global external constant @x509_trust_count() : i64
  llvm.mlir.global external constant @x509_trust_store() : !llvm.array<0 x struct<(ptr, i64, i64, i64, i64, i64, i64)>>

  func.func @tls_config_new(%is_server: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %size = layout.size @tls_config
    %s1 = arith.constant 4865 : i64
    %s2 = arith.constant 4866 : i64
    %s3 = arith.constant 4867 : i64
    %ghyb = arith.constant 4588 : i64
    %gx = arith.constant 29 : i64
    %gp = arith.constant 23 : i64
    %cfg = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %ci = llvm.ptrtoint %cfg : !llvm.ptr to i64
    %ok = arith.cmpi ne, %ci, %c0 : i64
    scf.if %ok {
      layout.store %c1, %cfg, @tls_config::@refs : i64, !llvm.ptr
      layout.store %is_server, %cfg, @tls_config::@is_server : i64, !llvm.ptr
      layout.store %c3, %cfg, @tls_config::@nsuites : i64, !llvm.ptr
      layout.store %s1, %cfg, @tls_config::@suites[%c0] : i64, !llvm.ptr
      layout.store %s3, %cfg, @tls_config::@suites[%c1] : i64, !llvm.ptr
      layout.store %s2, %cfg, @tls_config::@suites[%c2] : i64, !llvm.ptr
      layout.store %c3, %cfg, @tls_config::@ngroups : i64, !llvm.ptr
      layout.store %ghyb, %cfg, @tls_config::@groups[%c0] : i64, !llvm.ptr
      layout.store %gx, %cfg, @tls_config::@groups[%c1] : i64, !llvm.ptr
      layout.store %gp, %cfg, @tls_config::@groups[%c2] : i64, !llvm.ptr
      layout.store %c2, %cfg, @tls_config::@nshares : i64, !llvm.ptr
      %client = arith.cmpi eq, %is_server, %c0 : i64
      %verify = arith.extui %client : i1 to i64
      layout.store %verify, %cfg, @tls_config::@verify : i64, !llvm.ptr
      %anch = llvm.mlir.addressof @x509_trust_store : !llvm.ptr
      %np = llvm.mlir.addressof @x509_trust_count : !llvm.ptr
      %n = llvm.load %np : !llvm.ptr -> i64
      layout.store %anch, %cfg, @tls_config::@anchors : !llvm.ptr, !llvm.ptr
      layout.store %n, %cfg, @tls_config::@nanchors : i64, !llvm.ptr
    }
    %srv = arith.cmpi ne, %is_server, %c0 : i64
    %keyed = arith.andi %ok, %srv : i1
    %r = scf.if %keyed -> (!llvm.ptr) {
      %tk = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      llvm.call @rng_bytes(%tk, %c32) : (!llvm.ptr, i64) -> ()
      %ctx = algo.aead_init chacha20poly1305 %tk
      llvm.call @ct_wipe(%tk, %c32) : (!llvm.ptr, i64) -> ()
      layout.store %ctx, %cfg, @tls_config::@ticket_aead : !llvm.ptr, !llvm.ptr
      layout.store %c1, %cfg, @tls_config::@ticket_owned : i64, !llvm.ptr
      layout.store %c1, %cfg, @tls_config::@tickets : i64, !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %ctx, %null : !llvm.ptr
      %rr = scf.if %none -> (!llvm.ptr) {
        func.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      } else {
        scf.yield %cfg : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    } else {
      scf.yield %cfg : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @tls_config_ref(%cfg: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %cfg, @tls_config::@refs : !llvm.ptr
    %old = llvm.atomicrmw add %rp, %c1 monotonic : !llvm.ptr, i64
    return %cfg : !llvm.ptr
  }

  func.func @tls_config_gen(%cfg: !llvm.ptr) -> i64 {
    %g = layout.load %cfg, @tls_config::@gen : !llvm.ptr -> i64
    return %g : i64
  }
  // Every setter: the configuration changed.
  func.func private @touch(%cfg: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %g = layout.load %cfg, @tls_config::@gen : !llvm.ptr -> i64
    %g1 = arith.addi %g, %c1 : i64
    layout.store %g1, %cfg, @tls_config::@gen : i64, !llvm.ptr
    return
  }

  func.func @tls_config_free(%cfg: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %size = layout.size @tls_config
    %rp = layout.addr %cfg, @tls_config::@refs : !llvm.ptr
    %old = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      %own = layout.load %cfg, @tls_config::@strike_owned : !llvm.ptr -> i64
      %owns = arith.cmpi ne, %own, %c0 : i64
      scf.if %owns {
        %reg = layout.load %cfg, @tls_config::@strike : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%reg) : (!llvm.ptr) -> ()
      }
      %town = layout.load %cfg, @tls_config::@ticket_owned : !llvm.ptr -> i64
      %townb = arith.cmpi ne, %town, %c0 : i64
      scf.if %townb {
        %tctx = layout.load %cfg, @tls_config::@ticket_aead : !llvm.ptr -> !llvm.ptr
        algo.aead_free %tctx
      }
      %eown = layout.load %cfg, @tls_config::@early_owned : !llvm.ptr -> i64
      %eownb = arith.cmpi ne, %eown, %c0 : i64
      scf.if %eownb {
        %ectx = layout.load %cfg, @tls_config::@early_ctx : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%ectx) : (!llvm.ptr) -> ()
      }
      llvm.call @ct_wipe(%cfg, %size) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%cfg) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @tls_config_dup(%cfg: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.size @tls_config
    %d = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %d, %null : !llvm.ptr
    cf.cond_br %ok, ^copy, ^ret(%null : !llvm.ptr)
  ^copy:
    %m = llvm.call @memcpy(%d, %cfg, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %c1, %d, @tls_config::@refs : i64, !llvm.ptr
    layout.store %c0, %d, @tls_config::@strike_owned : i64, !llvm.ptr
    layout.store %c0, %d, @tls_config::@ticket_owned : i64, !llvm.ptr
    layout.store %c0, %d, @tls_config::@early_owned : i64, !llvm.ptr
    // The early-data ctx is the caller's and may be replaced (and freed)
    // while the snapshot lives: the snapshot keeps its own copy.
    %ectx = layout.load %cfg, @tls_config::@early_ctx : !llvm.ptr -> !llvm.ptr
    %hase = llvm.icmp "ne" %ectx, %null : !llvm.ptr
    cf.cond_br %hase, ^ctx, ^ret(%d : !llvm.ptr)
  ^ctx:
    %elen = layout.load %cfg, @tls_config::@early_ctx_len : !llvm.ptr -> i64
    %esz = arith.maxsi %elen, %c1 : i64
    %own = llvm.call @alloc(%esz) : (i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %own, %null : !llvm.ptr
    cf.cond_br %got, ^keep, ^oom
  ^keep:
    %mc = llvm.call @memcpy(%own, %ectx, %elen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %own, %d, @tls_config::@early_ctx : !llvm.ptr, !llvm.ptr
    layout.store %c1, %d, @tls_config::@early_owned : i64, !llvm.ptr
    cf.br ^ret(%d : !llvm.ptr)
  ^oom:
    func.call @tls_config_free(%d) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @tls_config_set_suites(%cfg: !llvm.ptr, %list: !llvm.ptr, %n: i64) -> i64 {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %lo = arith.cmpi ult, %n, %c1 : i64
    %hi = arith.cmpi ugt, %n, %c4 : i64
    %badn = arith.ori %lo, %hi : i1
    cf.cond_br %badn, ^bad, ^scan
  ^scan:
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %list[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s16 = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i16
      %s = arith.extui %s16 : i16 to i64
      %hl = func.call @tls_suite_hl(%s) : (i64) -> i64
      %unk = arith.cmpi eq, %hl, %c0 : i64
      %u = arith.extui %unk : i1 to i64
      %o = arith.ori %acc, %u : i64
      scf.yield %o : i64
    }
    %anybad = arith.cmpi ne, %bad, %c0 : i64
    cf.cond_br %anybad, ^bad, ^store
  ^store:
    layout.store %n, %cfg, @tls_config::@nsuites : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %list[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s16 = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i16
      %s = arith.extui %s16 : i16 to i64
      layout.store %s, %cfg, @tls_config::@suites[%i] : i64, !llvm.ptr
    }
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @tls_config_set_groups(%cfg: !llvm.ptr, %list: !llvm.ptr, %n: i64, %nshares: i64) -> i64 {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %gx = arith.constant 29 : i64
    %gp = arith.constant 23 : i64
    %ghyb = arith.constant 4588 : i64
    %einval = arith.constant -22 : i64
    %lo = arith.cmpi ult, %n, %c1 : i64
    %hi = arith.cmpi ugt, %n, %c4 : i64
    %slo = arith.cmpi ult, %nshares, %c1 : i64
    %shi = arith.cmpi ugt, %nshares, %n : i64
    %b0 = arith.ori %lo, %hi : i1
    %b1 = arith.ori %slo, %shi : i1
    %badn = arith.ori %b0, %b1 : i1
    cf.cond_br %badn, ^bad, ^scan
  ^scan:
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %list[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %g16 = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i16
      %g = arith.extui %g16 : i16 to i64
      %ix = arith.cmpi eq, %g, %gx : i64
      %ih = arith.cmpi eq, %g, %ghyb : i64
      %ip = arith.cmpi eq, %g, %gp : i64
      %k0 = arith.ori %ix, %ih : i1
      %known = arith.ori %k0, %ip : i1
      %u = arith.extui %known : i1 to i64
      %nu = arith.xori %u, %c1 : i64
      %o = arith.ori %acc, %nu : i64
      scf.yield %o : i64
    }
    %anybad = arith.cmpi ne, %bad, %c0 : i64
    cf.cond_br %anybad, ^bad, ^store
  ^store:
    layout.store %n, %cfg, @tls_config::@ngroups : i64, !llvm.ptr
    layout.store %nshares, %cfg, @tls_config::@nshares : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %list[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %g16 = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i16
      %g = arith.extui %g16 : i16 to i64
      layout.store %g, %cfg, @tls_config::@groups[%i] : i64, !llvm.ptr
    }
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @tls_config_set_trust(%cfg: !llvm.ptr, %anchors: !llvm.ptr, %n: i64) {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    layout.store %anchors, %cfg, @tls_config::@anchors : !llvm.ptr, !llvm.ptr
    layout.store %n, %cfg, @tls_config::@nanchors : i64, !llvm.ptr
    return
  }

  func.func @tls_config_set_verify(%cfg: !llvm.ptr, %on: i64) {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    layout.store %on, %cfg, @tls_config::@verify : i64, !llvm.ptr
    return
  }

  func.func @tls_config_set_time(%cfg: !llvm.ptr, %now: i64) {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    layout.store %now, %cfg, @tls_config::@now_s : i64, !llvm.ptr
    return
  }

  // Copies len (<= 255) bytes to dst and the length to the i64 at lenp.
  func.func private @set_blob(%lenp: !llvm.ptr, %dst: !llvm.ptr, %p: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %big = arith.cmpi ugt, %len, %c255 : i64
    cf.cond_br %big, ^bad, ^copy
  ^copy:
    %r = llvm.call @memcpy(%dst, %p, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %len, %lenp : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @tls_config_set_server_name(%cfg: !llvm.ptr, %name: !llvm.ptr, %len: i64) -> i64 {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    %lp = layout.addr %cfg, @tls_config::@sni_len : !llvm.ptr
    %dst = layout.addr %cfg, @tls_config::@sni : !llvm.ptr
    %r = func.call @set_blob(%lp, %dst, %name, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // The list must be a sequence of non-empty u8-length-prefixed names that
  // exactly fills len bytes (RFC 7301 §3.1).
  func.func @tls_config_set_alpn(%cfg: !llvm.ptr, %list: !llvm.ptr, %len: i64) -> i64 {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    cf.br ^walk(%c0 : i64)
  ^walk(%pos: i64):
    %done = arith.cmpi eq, %pos, %len : i64
    cf.cond_br %done, ^store, ^entry
  ^entry:
    %over = arith.cmpi ugt, %pos, %len : i64
    cf.cond_br %over, ^bad, ^len
  ^len:
    %q = llvm.getelementptr %list[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %n = arith.extui %b : i8 to i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %p1 = arith.addi %pos, %c1 : i64
    %next = arith.addi %p1, %n : i64
    cf.cond_br %empty, ^bad, ^walk(%next : i64)
  ^store:
    %lp = layout.addr %cfg, @tls_config::@alpn_len : !llvm.ptr
    %dst = layout.addr %cfg, @tls_config::@alpn : !llvm.ptr
    %r = func.call @set_blob(%lp, %dst, %list, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  ^bad:
    return %einval : i64
  }

  func.func @tls_config_set_cert(%cfg: !llvm.ptr, %chain: !llvm.ptr, %n: i64, %ktype: i64, %key: !llvm.ptr) -> i64 {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c1952 = arith.constant 1952 : i64
    %c4032 = arith.constant 4032 : i64
    %einval = arith.constant -22 : i64
    %lo = arith.cmpi ult, %n, %c1 : i64
    %hi = arith.cmpi ugt, %n, %c4 : i64
    %ked = arith.cmpi eq, %ktype, %c1 : i64
    %kec = arith.cmpi eq, %ktype, %c2 : i64
    %kml = arith.cmpi eq, %ktype, %c3 : i64
    %k0 = arith.ori %ked, %kec : i1
    %kok = arith.ori %k0, %kml : i1
    %kt = arith.xori %kok, %true : i1
    %b0 = arith.ori %lo, %hi : i1
    %bad = arith.ori %b0, %kt : i1
    cf.cond_br %bad, ^bad, ^keycheck
  ^keycheck:
    // The key must be the leaf certificate's: Ed25519 / P-256 public key
    // (Q = d G; ecdsa_p256_pubkey refuses d outside [1, n-1]) equal to
    // the leaf's subjectPublicKey, or for ML-DSA-65 tr = H(pk, 64).
    %der = layout.load %chain, @tls_cert::@der : !llvm.ptr -> !llvm.ptr
    %dlen = layout.load %chain, @tls_cert::@len : !llvm.ptr -> i64
    %spki = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %sr = llvm.call @x509_spki(%der, %dlen, %spki) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %sbad = arith.cmpi ne, %sr, %c0 : i64
    cf.cond_br %sbad, ^bad, ^derive
  ^derive:
    %alg = llvm.load %spki : !llvm.ptr -> i64
    %kpp = llvm.getelementptr %spki[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %kp = llvm.load %kpp : !llvm.ptr -> !llvm.ptr
    %klp = llvm.getelementptr %spki[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %kl = llvm.load %klp : !llvm.ptr -> i64
    // Leaf key algorithm 1 Ed25519 (32 bytes), 2 P-256 (65-byte point),
    // 8 ML-DSA-65 (1952 bytes).
    %w0 = arith.select %kec, %c2, %c8 : i64
    %want = arith.select %ked, %c1, %w0 : i64
    %l0 = arith.select %kec, %c65, %c1952 : i64
    %wlen = arith.select %ked, %c32, %l0 : i64
    %aok = arith.cmpi eq, %alg, %want : i64
    %lok = arith.cmpi eq, %kl, %wlen : i64
    %shape = arith.andi %aok, %lok : i1
    cf.cond_br %shape, ^which, ^bad
  ^which:
    cf.cond_br %kml, ^pq, ^pub
  ^pq:
    %tr = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    llvm.call @shake256(%tr, %c64, %kp, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %ktr = llvm.getelementptr %key[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %z32a = arith.constant 0 : i32
    %tc = llvm.call @memcmp(%tr, %ktr, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %tsame = arith.cmpi eq, %tc, %z32a : i32
    cf.cond_br %tsame, ^pqstore, ^bad
  ^pqstore:
    %esz2 = layout.size @tls_cert
    %bytes2 = arith.muli %n, %esz2 : i64
    %dst2 = layout.addr %cfg, @tls_config::@mldsa_chain : !llvm.ptr
    %r2 = llvm.call @memcpy(%dst2, %chain, %bytes2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %n, %cfg, @tls_config::@mldsa_ncerts : i64, !llvm.ptr
    %kd2 = layout.addr %cfg, @tls_config::@mldsa_key : !llvm.ptr
    %r3 = llvm.call @memcpy(%kd2, %key, %c4032) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %c0 : i64
  ^pub:
    %pub = llvm.alloca %c65 x i8 : (i64) -> !llvm.ptr
    %pk = scf.if %ked -> (i64) {
      llvm.call @ed25519_public_key(%pub, %key) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %e = func.call @ecdsa_p256_pubkey(%key, %pub) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %e : i64
    }
    %pkbad = arith.cmpi ne, %pk, %c0 : i64
    cf.cond_br %pkbad, ^bad, ^match
  ^match:
    %z32 = arith.constant 0 : i32
    %cmp = llvm.call @memcmp(%pub, %kp, %wlen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %cmp, %z32 : i32
    cf.cond_br %same, ^store, ^bad
  ^store:
    %esz = layout.size @tls_cert
    %bytes = arith.muli %n, %esz : i64
    %dst = layout.addr %cfg, @tls_config::@chain : !llvm.ptr
    %r0 = llvm.call @memcpy(%dst, %chain, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %n, %cfg, @tls_config::@ncerts : i64, !llvm.ptr
    layout.store %ktype, %cfg, @tls_config::@key_type : i64, !llvm.ptr
    %kd = layout.addr %cfg, @tls_config::@key : !llvm.ptr
    %r1 = llvm.call @memcpy(%kd, %key, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Ed25519 signing takes the public key too (crypto/ed25519.mlir): the
    // one derived above is kept rather than derived per signature.
    scf.if %ked {
      %kpub = layout.addr %cfg, @tls_config::@key_pub : !llvm.ptr
      %rpub = llvm.call @memcpy(%kpub, %pub, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %c0 : i64
  ^bad:
    return %einval : i64
  }


  func.func @tls_config_set_client_auth(%cfg: !llvm.ptr, %mode: i64) -> i64 {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %bad = arith.cmpi ugt, %mode, %c2 : i64
    cf.cond_br %bad, ^ret(%einval : i64), ^store
  ^store:
    layout.store %mode, %cfg, @tls_config::@client_auth : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_config_set_session(%cfg: !llvm.ptr, %session: !llvm.ptr) {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    layout.store %session, %cfg, @tls_config::@session : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @tls_config_set_early_data(%cfg: !llvm.ptr, %enable: i64, %ctx: !llvm.ptr, %ctxlen: i64) -> i64 {
    func.call @touch(%cfg) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %size = layout.size @tls_strike
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %badflag = arith.cmpi ugt, %enable, %c1 : i64
    %ci = llvm.ptrtoint %ctx : !llvm.ptr to i64
    %noctx = arith.cmpi eq, %ci, %c0 : i64
    %haslen = arith.cmpi ne, %ctxlen, %c0 : i64
    %badctx = arith.andi %noctx, %haslen : i1
    %bad = arith.ori %badflag, %badctx : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^register
  ^register:
    %srv = layout.load %cfg, @tls_config::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %on = arith.cmpi ne, %enable, %c0 : i64
    %old = layout.load %cfg, @tls_config::@strike : !llvm.ptr -> !llvm.ptr
    %oi = llvm.ptrtoint %old : !llvm.ptr to i64
    %none = arith.cmpi eq, %oi, %c0 : i64
    %n0 = arith.andi %issrv, %on : i1
    %need = arith.andi %n0, %none : i1
    cf.cond_br %need, ^alloc, ^store
  ^alloc:
    %reg = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %ri = llvm.ptrtoint %reg : !llvm.ptr to i64
    %nomem = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %nomem, ^ret(%enomem : i64), ^keep
  ^keep:
    layout.store %reg, %cfg, @tls_config::@strike : !llvm.ptr, !llvm.ptr
    layout.store %c1, %cfg, @tls_config::@strike_owned : i64, !llvm.ptr
    cf.br ^store
  ^store:
    %flag = arith.extui %on : i1 to i64
    layout.store %flag, %cfg, @tls_config::@early_on : i64, !llvm.ptr
    layout.store %ctx, %cfg, @tls_config::@early_ctx : !llvm.ptr, !llvm.ptr
    layout.store %ctxlen, %cfg, @tls_config::@early_ctx_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  //===-- strike register ----------------------------------------------===//

  // Slot i of the register and its fields.
  func.func private @strike_slot(%reg: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %e = layout.addr %reg, @tls_strike::@slots[%i] : !llvm.ptr
    return %e : !llvm.ptr
  }
  func.func private @strike_state(%e: !llvm.ptr) -> i64 {
    %sp = layout.addr %e, @tls_strike_slot::@state : !llvm.ptr
    %st = llvm.load %sp atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    return %st : i64
  }

  // True when the slot, last seen published with state st, holds the id
  // (k0, k1): its keys are read between two loads of the state, so a slot
  // reclaimed meanwhile (busy tag stored before the new keys) never
  // matches with a torn key.
  func.func private @strike_holds(%e: !llvm.ptr, %st: i64, %k0: i64, %k1: i64) -> i1 {
    %p0 = layout.addr %e, @tls_strike_slot::@k0 : !llvm.ptr
    %p1 = layout.addr %e, @tls_strike_slot::@k1 : !llvm.ptr
    %a = llvm.load %p0 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %b = llvm.load %p1 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %st2 = func.call @strike_state(%e) : (!llvm.ptr) -> i64
    %same = arith.cmpi eq, %st2, %st : i64
    %ea = arith.cmpi eq, %a, %k0 : i64
    %eb = arith.cmpi eq, %b, %k1 : i64
    %m0 = arith.andi %same, %ea : i1
    %m = arith.andi %m0, %eb : i1
    return %m : i1
  }

  // True when the id is in its window: a published slot holding it or a
  // slot busy with its tag, other than slot offset `skip` (-1: none).
  // Stops at the first never-used slot (header: nothing of the id lies
  // beyond it).
  func.func private @strike_seen(%reg: !llvm.ptr, %home: i64, %skip: i64, %tag: i64, %k0: i64, %k1: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %w = arith.constant 32 : i64
    %mask = arith.constant 4095 : i64
    %false = arith.constant false
    %true = arith.constant true
    cf.br ^at(%c0 : i64)
  ^at(%j: i64):
    %end = arith.cmpi eq, %j, %w : i64
    cf.cond_br %end, ^out(%false : i1), ^look
  ^look:
    %me = arith.cmpi eq, %j, %skip : i64
    %jn = arith.addi %j, %c1 : i64
    cf.cond_br %me, ^at(%jn : i64), ^read
  ^read:
    %ij = arith.addi %home, %j : i64
    %i = arith.andi %ij, %mask : i64
    %e = func.call @strike_slot(%reg, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %st = func.call @strike_state(%e) : (!llvm.ptr) -> i64
    %empty = arith.cmpi eq, %st, %c0 : i64
    cf.cond_br %empty, ^out(%false : i1), ^busy
  ^busy:
    %twin = arith.cmpi eq, %st, %tag : i64
    cf.cond_br %twin, ^out(%true : i1), ^pub
  ^pub:
    %isbusy = arith.cmpi slt, %st, %c0 : i64
    cf.cond_br %isbusy, ^at(%jn : i64), ^cmp
  ^cmp:
    %h = func.call @strike_holds(%e, %st, %k0, %k1) : (!llvm.ptr, i64, i64, i64) -> i1
    cf.cond_br %h, ^out(%true : i1), ^at(%jn : i64)
  ^out(%r: i1):
    return %r : i1
  }

  func.func @tls_strike_use(%reg: !llvm.ptr, %id: !llvm.ptr, %expiry: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %w = arith.constant 32 : i64
    %mask = arith.constant 4095 : i64
    %msb = arith.constant -9223372036854775808 : i64
    %emax = arith.constant 9223372036854775807 : i64
    %id8 = llvm.getelementptr %id[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %k0 = llvm.load %id {alignment = 1 : i64} : !llvm.ptr -> i64
    %k1 = llvm.load %id8 {alignment = 1 : i64} : !llvm.ptr -> i64
    %k0h = arith.shrui %k0, %c1 : i64
    %tag = arith.ori %k0h, %msb : i64
    %home = arith.andi %k0, %mask : i64
    // Published states are expiries in [2, 2^63).
    %e0 = arith.maxui %expiry, %c2 : i64
    %e = arith.minui %e0, %emax : i64
    cf.br ^scan(%c0, %cm1, %c0 : i64, i64, i64)
  ^scan(%j: i64, %cand: i64, %cst: i64):
    %end = arith.cmpi eq, %j, %w : i64
    cf.cond_br %end, ^decide(%cand, %cst : i64, i64), ^look
  ^look:
    %ij = arith.addi %home, %j : i64
    %i = arith.andi %ij, %mask : i64
    %s = func.call @strike_slot(%reg, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %st = func.call @strike_state(%s) : (!llvm.ptr) -> i64
    %none = arith.cmpi eq, %cand, %cm1 : i64
    %jn = arith.addi %j, %c1 : i64
    %empty = arith.cmpi eq, %st, %c0 : i64
    cf.cond_br %empty, ^stop, ^used
  ^stop:
    // The first never-used slot ends the id's run; claim it unless an
    // expired slot came first.
    %fc = arith.select %none, %j, %cand : i64
    %fs = arith.select %none, %c0, %cst : i64
    cf.br ^decide(%fc, %fs : i64, i64)
  ^used:
    %twin = arith.cmpi eq, %st, %tag : i64
    cf.cond_br %twin, ^out(%c1 : i64), ^kind
  ^kind:
    %isbusy = arith.cmpi slt, %st, %c0 : i64
    cf.cond_br %isbusy, ^scan(%jn, %cand, %cst : i64, i64, i64), ^pub
  ^pub:
    %h = func.call @strike_holds(%s, %st, %k0, %k1) : (!llvm.ptr, i64, i64, i64) -> i1
    cf.cond_br %h, ^out(%c1 : i64), ^age
  ^age:
    %dead = arith.cmpi ule, %st, %now : i64
    %take = arith.andi %dead, %none : i1
    %nc = arith.select %take, %j, %cand : i64
    %ns = arith.select %take, %st, %cst : i64
    cf.br ^scan(%jn, %nc, %ns : i64, i64, i64)
  ^decide(%dc: i64, %ds: i64):
    %full = arith.cmpi eq, %dc, %cm1 : i64
    cf.cond_br %full, ^out(%c2 : i64), ^claim
  ^claim:
    %ci0 = arith.addi %home, %dc : i64
    %ci = arith.andi %ci0, %mask : i64
    %cs = func.call @strike_slot(%reg, %ci) : (!llvm.ptr, i64) -> !llvm.ptr
    %csp = layout.addr %cs, @tls_strike_slot::@state : !llvm.ptr
    %pair = llvm.cmpxchg %csp, %ds, %tag seq_cst seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
    // Lost the slot to another inserter: scan again (it made progress).
    cf.cond_br %won, ^publish, ^scan(%c0, %cm1, %c0 : i64, i64, i64)
  ^publish:
    %p0 = layout.addr %cs, @tls_strike_slot::@k0 : !llvm.ptr
    %p1 = layout.addr %cs, @tls_strike_slot::@k1 : !llvm.ptr
    llvm.store %k0, %p0 atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %k1, %p1 atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %e, %csp atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    // A concurrent insert of the same id in another slot of the window:
    // whoever sees the other's tag or entry gives up (header).
    %dup = func.call @strike_seen(%reg, %home, %dc, %tag, %k0, %k1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i1
    %v = arith.select %dup, %c1, %c0 : i64
    cf.br ^out(%v : i64)
  ^out(%r: i64):
    return %r : i64
  }
}
