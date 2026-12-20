// ECDSA curve tables, owned by guest/crypto/ecdsa.mlir: the constant
// globals @ec_p256/@ec_p384/@ec_p521 (70 i64 each) are @ecdsa_curve records,
// each holding two modulus descriptors.  Limb arrays are 9-limb slots,
// little-endian; limbs beyond nl are zero.
module {
  // Modulus descriptor for Montgomery arithmetic mod m.
  layout.struct @ecdsa_mod expect_size 168 {
    layout.field @nl : i64              // limb count (4 / 6 / 9)
    layout.field @minv : i64            // -m^-1 mod 2^64
    layout.field @bits : i64            // bitlen(m)
    layout.field @m : i64 count 9
    layout.field @rr : i64 count 9      // R^2 mod m, R = 2^(64 nl)
  }

  layout.struct @ecdsa_curve expect_size 560 {
    layout.field @p : @ecdsa_mod        // field prime
    layout.field @n : @ecdsa_mod        // group order
    layout.field @b : i64 count 9       // plain limbs
    layout.field @gx : i64 count 9
    layout.field @gy : i64 count 9
    layout.field @len : i64             // L, scalar/coordinate bytes
  }
}
