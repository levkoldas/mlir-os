// virtio-crypto records (virtio/crypto.mlir), virtio 1.2 §5.9, fixed-size
// (non-MUX) requests; little-endian fields.  Each 72-byte control or data
// request variant is its own struct (the spec's unions), header first.
module {
  // Device configuration (§5.9.5).
  layout.struct @virtio_crypto_config expect_size 56 {
    layout.field @status : i32          // VIRTIO_CRYPTO_S_HW_READY 1
    layout.field @max_dataqueues : i32
    layout.field @crypto_services : i32
    layout.field @cipher_algo_l : i32
    layout.field @cipher_algo_h : i32
    layout.field @hash_algo : i32
    layout.field @mac_algo_l : i32
    layout.field @mac_algo_h : i32
    layout.field @aead_algo : i32
    layout.field @max_cipher_key_len : i32
    layout.field @max_auth_key_len : i32
    layout.field @akcipher_algo : i32
    layout.field @max_size : i64
  }

  // struct virtio_crypto_ctrl_header.
  layout.struct @vcrypto_ctrl_hdr expect_size 16 {
    layout.field @opcode : i32          // service << 8 | op
    layout.field @algo : i32
    layout.field @flag : i32
    layout.field @queue_id : i32
  }

  // CIPHER_CREATE_SESSION: struct virtio_crypto_sym_create_session_req
  // with cipher_session_para (op_type SYM_OP_CIPHER 1).
  layout.struct @vcrypto_cipher_create expect_size 72 {
    layout.field @hdr : @vcrypto_ctrl_hdr
    layout.field @algo : i32
    layout.field @keylen : i32
    layout.field @op : i32              // ENCRYPT 1, DECRYPT 2
    layout.field @para_pad : i32
    layout.field @pad : i8 count 32
    layout.field @op_type : i32
    layout.field @padding : i32
  }

  // AEAD_CREATE_SESSION: struct virtio_crypto_aead_create_session_req.
  layout.struct @vcrypto_aead_create expect_size 72 {
    layout.field @hdr : @vcrypto_ctrl_hdr
    layout.field @algo : i32
    layout.field @key_len : i32
    layout.field @hash_result_len : i32 // tag length
    layout.field @aad_len : i32
    layout.field @op : i32
    layout.field @para_pad : i32
    layout.field @pad : i8 count 32
  }

  // HASH_CREATE_SESSION: struct virtio_crypto_hash_create_session_req.
  layout.struct @vcrypto_hash_create expect_size 72 {
    layout.field @hdr : @vcrypto_ctrl_hdr
    layout.field @algo : i32            // VIRTIO_CRYPTO_HASH_*
    layout.field @hash_result_len : i32
    layout.field @pad : i8 count 48
  }

  // MAC_CREATE_SESSION: struct virtio_crypto_mac_create_session_req; the
  // authentication key follows as its own readable buffer.
  layout.struct @vcrypto_mac_create expect_size 72 {
    layout.field @hdr : @vcrypto_ctrl_hdr
    layout.field @algo : i32            // VIRTIO_CRYPTO_MAC_*
    layout.field @hash_result_len : i32
    layout.field @auth_key_len : i32
    layout.field @para_pad : i32
    layout.field @pad : i8 count 40
  }

  // AKCIPHER_CREATE_SESSION: struct virtio_crypto_akcipher_create_session_req
  // (akcipher_session_para {algo, keytype, keylen, u}); u is
  // virtio_crypto_rsa_session_para {padding_algo, hash_algo} or
  // virtio_crypto_ecdsa_session_para {curve_id}.  The key follows.
  layout.struct @vcrypto_akcipher_create expect_size 72 {
    layout.field @hdr : @vcrypto_ctrl_hdr
    layout.field @algo : i32            // RSA 1, ECDSA 2
    layout.field @keytype : i32         // PUBLIC 1, PRIVATE 2
    layout.field @keylen : i32
    layout.field @para0 : i32           // RSA padding_algo / ECDSA curve_id
    layout.field @para1 : i32           // RSA hash_algo
    layout.field @pad : i8 count 36
  }

  // *_DESTROY_SESSION: struct virtio_crypto_destroy_session_req.
  layout.struct @vcrypto_destroy expect_size 72 {
    layout.field @hdr : @vcrypto_ctrl_hdr
    layout.field @session_id : i64
    layout.field @pad : i8 count 48
  }

  // Device answer to a session create.
  layout.struct @vcrypto_session_input expect_size 16 {
    layout.field @session_id : i64
    layout.field @status : i32
    layout.field @padding : i32
  }

  // struct virtio_crypto_op_header.
  layout.struct @vcrypto_op_hdr expect_size 24 {
    layout.field @opcode : i32
    layout.field @algo : i32
    layout.field @session_id : i64
    layout.field @flag : i32
    layout.field @padding : i32
  }

  // CIPHER_ENCRYPT / DECRYPT: struct virtio_crypto_op_data_req with
  // virtio_crypto_sym_data_req (cipher_data_req, op_type SYM_OP_CIPHER).
  layout.struct @vcrypto_cipher_data expect_size 72 {
    layout.field @hdr : @vcrypto_op_hdr
    layout.field @iv_len : i32
    layout.field @src_data_len : i32
    layout.field @dst_data_len : i32
    layout.field @para_pad : i32
    layout.field @pad : i8 count 24
    layout.field @op_type : i32
    layout.field @padding : i32
  }

  // AEAD_ENCRYPT / DECRYPT: struct virtio_crypto_op_data_req with
  // virtio_crypto_aead_data_req (§5.9.7.7).
  layout.struct @vcrypto_aead_data expect_size 72 {
    layout.field @hdr : @vcrypto_op_hdr
    layout.field @iv_len : i32
    layout.field @aad_len : i32
    layout.field @src_data_len : i32
    layout.field @dst_data_len : i32
    layout.field @tag_len : i32
    layout.field @reserved : i32
    layout.field @pad : i8 count 24
  }

  // HASH / MAC: struct virtio_crypto_op_data_req with
  // virtio_crypto_hash_data_req / virtio_crypto_mac_data_req (the same
  // layout: hash_para {src_data_len, hash_result_len}).
  layout.struct @vcrypto_digest_data expect_size 72 {
    layout.field @hdr : @vcrypto_op_hdr
    layout.field @src_data_len : i32
    layout.field @hash_result_len : i32
    layout.field @pad : i8 count 40
  }

  // AKCIPHER_ENCRYPT / DECRYPT / SIGN / VERIFY: struct
  // virtio_crypto_op_data_req with virtio_crypto_akcipher_data_req.
  layout.struct @vcrypto_akcipher_data expect_size 72 {
    layout.field @hdr : @vcrypto_op_hdr
    layout.field @src_data_len : i32
    layout.field @dst_data_len : i32
    layout.field @pad : i8 count 40
  }

  // One request of vcrypto_aead_batch (virtio/crypto.mlir): its waiter,
  // the 72-byte data request, up to six sg elements, the status byte, the
  // queue it was posted to (null: not posted) and the bytes the device
  // must write.
  layout.struct @vcrypto_batch_req expect_size 288 {
    layout.field @w : @vq_waiter
    layout.field @req : i8 count 72
    layout.field @sg : i8 count 96
    layout.field @st : i64
    layout.field @vq : !llvm.ptr
    layout.field @want : i64
  }
}
