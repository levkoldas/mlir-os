// Poly1305 streaming state, owned by guest/crypto/poly1305.mlir
// (poly1305_init/update/pad16/final).  Caller-allocated, 8-byte aligned;
// limbs are 44/44/42 bits.
module {
  layout.struct @poly1305_state expect_size 192 {
    layout.field @r0 : i64
    layout.field @r1 : i64
    layout.field @r2 : i64
    layout.field @s1 : i64              // 20 * r1
    layout.field @s2 : i64              // 20 * r2
    layout.field @h0 : i64
    layout.field @h1 : i64
    layout.field @h2 : i64
    layout.field @pad0 : i64            // s, low 64 bits
    layout.field @pad1 : i64            // s, high 64 bits
    layout.field @pending : i64         // bytes buffered in @block
    layout.field @block : i8 count 16   // pending partial block
    // The AVX2 path's powers of r in 26-bit limbs, limb-major:
    // rpow[4 i + j] = limb i of r^(4 - j); valid once @rpow_ok is 1
    // (computed on the first update long enough to use them).
    layout.field @rpow_ok : i64
    layout.field @rpow : i32 count 20
  }
}
