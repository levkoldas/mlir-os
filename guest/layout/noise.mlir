// Noise_IK_25519_ChaChaPoly_SHA256 records owned by net/noise.mlir: the
// CipherState (§5.1) and the IK HandshakeState (§5.2-§5.3).  net/msg.mlir
// allocates and embeds them.
module {
  layout.struct @noise_cs expect_size 56 {
    layout.field @k : i8 count 32
    layout.field @n : i64
    layout.field @has_key : i64
    layout.field @aead : !llvm.ptr      // algo.aead_init context of k, built on first use
  }

  layout.struct @noise_hs expect_size 328 {
    layout.field @cs : @noise_cs
    layout.field @ck : i8 count 32
    layout.field @h : i8 count 32
    layout.field @s_priv : i8 count 32
    layout.field @s_pub : i8 count 32
    layout.field @e_priv : i8 count 32
    layout.field @e_pub : i8 count 32
    layout.field @rs : i8 count 32
    layout.field @re : i8 count 32
    layout.field @initiator : i64
    layout.field @e_given : i64       // ephemeral key provided
  }
}
