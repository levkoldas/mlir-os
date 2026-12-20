// TLS endpoint configuration of guest/net/tls/config.mlir
// (@tls_config), read by net/tls/hs_common.mlir, and its strike
// register (TLS_STRIKE_BYTES = 98304).
module {
  // Certificate chain entry {der, len}; also the certs[] argument of
  // x509_verify_chain (crypto/x509.mlir).
  layout.struct @tls_cert expect_size 16 {
    layout.field @der : !llvm.ptr
    layout.field @len : i64
  }

  layout.struct @tls_config expect_size 5008 {
    layout.field @is_server : i64
    layout.field @nsuites : i64
    layout.field @suites : i64 count 4
    layout.field @ngroups : i64
    layout.field @groups : i64 count 4
    layout.field @nshares : i64
    layout.field @verify : i64
    layout.field @anchors : !llvm.ptr
    layout.field @nanchors : i64
    layout.field @now_s : i64
    layout.field @sni_len : i64
    layout.field @sni : i8 count 256
    layout.field @alpn_len : i64
    layout.field @alpn : i8 count 256
    layout.field @ncerts : i64
    layout.field @chain : @tls_cert count 4
    layout.field @key_type : i64        // 1 Ed25519 seed, 2 P-256 scalar
    layout.field @key : i8 count 32
    layout.field @key_pub : i8 count 32 // key type 1: the Ed25519 public key of @key (signing needs it)
    // Second credential, ML-DSA-65 (tls_config_set_cert key type 3).
    layout.field @mldsa_ncerts : i64
    layout.field @mldsa_chain : @tls_cert count 4
    layout.field @mldsa_key : i8 count 4032   // FIPS 204 private key
    layout.field @ticket_aead : !llvm.ptr  // server: ChaCha20-Poly1305 context of the ticket key
    layout.field @ticket_owned : i64    // 1: this configuration frees ticket_aead
    layout.field @tickets : i64
    layout.field @session : !llvm.ptr
    layout.field @refs : i64            // references (tls_config_ref / tls_config_free)
    layout.field @gen : i64             // bumped by every setter (tls_config_gen)
    layout.field @early_on : i64
    layout.field @early_ctx : !llvm.ptr
    layout.field @early_ctx_len : i64
    layout.field @early_owned : i64     // 1: a tls_config_dup snapshot's own copy of early_ctx
    layout.field @strike : !llvm.ptr
    layout.field @strike_owned : i64    // 1: this configuration frees it
    layout.field @client_auth : i64     // server: 0 off, 1 request, 2 require
  }

  // One strike-register slot; every field is accessed atomically
  // (net/tls/config.mlir: lock-free insertion).
  layout.struct @tls_strike_slot expect_size 24 {
    layout.field @k0 : i64              // ticket id bytes 0..7
    layout.field @k1 : i64              // ticket id bytes 8..15
    layout.field @state : i64           // 0 empty, busy tag, else expiry ns
  }

  layout.struct @tls_strike expect_size 98304 {
    layout.field @slots : @tls_strike_slot count 4096
  }
}
