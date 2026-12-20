// TLS 1.3 handshake records of guest/net/tls/hs_{common,client,server}.mlir: the handshake
// object @tls_hs, the session record @tls_session handed to
// tls_config_set_session, and the handshake's heap and
// stack scratch records.
module {
  // Session record: a NewSessionTicket kept by the client.
  layout.struct @tls_session expect_size 1400 {
    layout.field @valid : i64
    layout.field @suite : i64
    layout.field @psk : i8 count 48
    layout.field @age_add : i64
    layout.field @lifetime_s : i64
    layout.field @received_ns : i64
    layout.field @ticket_len : i64
    layout.field @ticket : i8 count 512
    layout.field @max_early : i64
    layout.field @alpn_len : i64
    layout.field @alpn : i8 count 256
    layout.field @tp_len : i64          // server transport parameters
    layout.field @tp : i8 count 512
  }

  layout.struct @tls_hs expect_size 4080 {
    layout.field @cfg : !llvm.ptr
    layout.field @is_server : i64
    layout.field @state : i64
    layout.field @suite : i64
    layout.field @hl : i64              // hash length of the suite
    layout.field @group : i64
    layout.field @ctx : !llvm.ptr       // callback context
    layout.field @secret_fn : !llvm.ptr
    layout.field @emit_fn : !llvm.ptr
    layout.field @hrr_done : i64
    layout.field @psk_mode : i64        // 0 none, 1 offered, 2 accepted
    layout.field @cert_requested : i64  // client: received; server: sent
    layout.field @peer_key_alg : i64    // x509 key codes
    layout.field @peer_key : !llvm.ptr  // heap copy
    layout.field @peer_key_len : i64
    layout.field @peer_cert : !llvm.ptr // heap copy of the peer's leaf DER
    layout.field @peer_cert_len : i64
    layout.field @cv_scheme : i64       // own CertificateVerify scheme:
                                        // server: chosen from the
                                        // ClientHello; client: answering a
                                        // CertificateRequest (0: empty
                                        // Certificate)
    layout.field @cv_pre : i64          // peer CertificateVerify checked
                                        // with the chain (tls_hs_peer_chain):
                                        // 0 not yet, 1 verified, else its
                                        // error
    layout.field @quic : i64            // QUIC mode (tls_hs_set_quic)
    layout.field @quic_tp : !llvm.ptr   // our transport parameters (not copied)
    layout.field @quic_tp_len : i64
    layout.field @alpn_len : i64
    layout.field @alpn : i8 count 256
    layout.field @sni_len : i64
    layout.field @sni : i8 count 256
    layout.field @sid_len : i64
    layout.field @sid : i8 count 32
    layout.field @client_random : i8 count 32
    layout.field @kex : !llvm.ptr       // @tls_hs_kex (heap)
    layout.field @shares_sent : i64     // bit 0 X25519, bit 1 hybrid,
                                        // bit 2 secp256r1
    layout.field @cookie : !llvm.ptr
    layout.field @cookie_len : i64
    layout.field @peer_tp : !llvm.ptr
    layout.field @peer_tp_len : i64
    layout.field @inbuf : !llvm.ptr
    layout.field @in_len : i64
    layout.field @in_cap : i64
    layout.field @in_level : i64
    layout.field @transcript : i8 count 416
    layout.field @early_secret : i8 count 48
    layout.field @hs_secret : i8 count 48
    layout.field @master : i8 count 48
    layout.field @c_hs : i8 count 48
    layout.field @s_hs : i8 count 48
    layout.field @c_ap : i8 count 48
    layout.field @s_ap : i8 count 48
    layout.field @exporter : i8 count 48
    layout.field @res_master : i8 count 48
    layout.field @psk : i8 count 48
    layout.field @hrr_group : i64
    layout.field @tickets_sent : i64
    layout.field @client_fin : i8 count 48   // expected client Finished
    layout.field @error : i64
    layout.field @psk_hl : i64          // hash length of the offered PSK
    layout.field @early_state : i64     // tls_hs_early
    layout.field @early_suite : i64     // offered session's suite
    layout.field @early_alpn_len : i64
    layout.field @early_alpn : i8 count 256
    layout.field @c_early : i8 count 48 // client early traffic secret
    layout.field @session : @tls_session
    layout.field @early_tp_len : i64    // offered session's transport
    layout.field @early_tp : i8 count 512    // parameters
  }

  // Key exchange buffer (heap, @tls_hs::@kex).
  layout.struct @tls_hs_kex expect_size 2464 {
    layout.field @x25519 : i8 count 32
    layout.field @mlkem_dk : i8 count 2400
    layout.field @p256 : i8 count 32    // secp256r1 private scalar
  }

  // client_sh scratch (ServerHello / HelloRetryRequest).
  layout.struct @tls_hs_sh expect_size 64 {
    layout.field @seen : i64            // 1 supported_versions, 2 key_share,
                                        // 4 pre_shared_key, 8 cookie
    layout.field @version : i64
    layout.field @group : i64
    layout.field @share : !llvm.ptr
    layout.field @share_len : i64
    layout.field @identity : i64        // selected PSK identity
    layout.field @cookie : !llvm.ptr
    layout.field @cookie_len : i64
  }

  // server_ch scratch (ClientHello).
  layout.struct @tls_hs_ch expect_size 192 {
    layout.field @seen : i64            // extension bits (512: early_data)
    layout.field @tls13 : i64           // TLS 1.3 offered
    layout.field @groups : !llvm.ptr
    layout.field @groups_len : i64
    layout.field @shares : !llvm.ptr
    layout.field @shares_len : i64
    layout.field @sigalgs : !llvm.ptr
    layout.field @sigalgs_len : i64
    layout.field @alpn : !llvm.ptr
    layout.field @alpn_len : i64
    layout.field @dhe : i64             // psk_dhe_ke offered
    layout.field @psk : !llvm.ptr       // pre_shared_key
    layout.field @psk_len : i64
    layout.field @binders_off : i64     // binders list offset in the message
    layout.field @tp : !llvm.ptr        // quic_transport_parameters
    layout.field @tp_len : i64
    layout.field @pad0 : i8 count 64
  }

  // server_group selection {group, share, share_len}.
  layout.struct @tls_hs_sel expect_size 32 {
    layout.field @group : i64
    layout.field @share : !llvm.ptr
    layout.field @share_len : i64
    layout.field @pad0 : i64
  }

  // Peer certificates passed to x509_verify_chain (at most 8).
  layout.struct @tls_hs_certs expect_size 128 {
    layout.field @certs : @tls_cert count 8
  }

  // Leaf key out-parameter of x509_verify_chain / x509_spki
  // (crypto/x509.mlir): {key_alg, key ptr, key_len}.
  layout.struct @tls_leaf_key expect_size 24 {
    layout.field @alg : i64
    layout.field @key : !llvm.ptr
    layout.field @len : i64
  }
}
