// RSA verification workspace, owned by guest/crypto/rsa.mlir: the parsed
// public key and the Montgomery limb arrays, one per verification on the
// stack.  Limb arrays are little-endian 64-bit limbs.
module {
  layout.struct @rsa_ws expect_size 3152 {
    layout.field @k : i64               // modulus bytes
    layout.field @nl : i64              // modulus limbs
    layout.field @exp_off : i64         // exponent offset in the key
    layout.field @exp_len : i64         // exponent bytes
    layout.field @bits : i64            // modulus bits
    layout.field @ninv : i64            // -n^-1 mod 2^64
    layout.field @pad0 : i64 count 2
    layout.field @n : i64 count 64
    layout.field @x : i64 count 64
    layout.field @b : i64 count 64
    layout.field @a : i64 count 64
    layout.field @t : i64 count 130     // montmul (nl + 2) and montsqr (2 nl + 1) accumulator
  }
}
