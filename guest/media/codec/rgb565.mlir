// 16-bit RGB pixel expansion to RGBA8888 (the 16-bit BMP and TGA formats
// media/codec/bmp.mlir and tga.mlir decode).
//
// rgb565_to_rgba(p) -> 0xRRGGBBAA
//   p packs red in bits 15..11, green in 10..5, blue in 4..0.
// rgb555_to_rgba(p) -> 0xRRGGBBAA
//   p packs red in bits 14..10, green in 9..5, blue in 4..0; bit 15 (the
//   BMP X bit or TGA attribute bit) is ignored.
// Each channel is widened to 8 bits by bit replication (c5 << 3 | c5 >> 2,
// c6 << 2 | c6 >> 4), so 0 maps to 0x00 and full scale to 0xFF.  Alpha is
// 0xFF.  O(1).
module {
  func.func @rgb565_to_rgba(%p: i16) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c31 = arith.constant 31 : i64
    %c63 = arith.constant 63 : i64
    %c255 = arith.constant 255 : i64
    %v = arith.extui %p : i16 to i64
    %r5s = arith.shrui %v, %c11 : i64
    %r5 = arith.andi %r5s, %c31 : i64
    %g6s = arith.shrui %v, %c5 : i64
    %g6 = arith.andi %g6s, %c63 : i64
    %b5 = arith.andi %v, %c31 : i64
    %rh = arith.shli %r5, %c3 : i64
    %rl = arith.shrui %r5, %c2 : i64
    %r = arith.ori %rh, %rl : i64
    %gh = arith.shli %g6, %c2 : i64
    %gl = arith.shrui %g6, %c4 : i64
    %g = arith.ori %gh, %gl : i64
    %bh = arith.shli %b5, %c3 : i64
    %bl = arith.shrui %b5, %c2 : i64
    %b = arith.ori %bh, %bl : i64
    %rs = arith.shli %r, %c24 : i64
    %gs = arith.shli %g, %c16 : i64
    %bs = arith.shli %b, %c8 : i64
    %rg = arith.ori %rs, %gs : i64
    %rgb = arith.ori %rg, %bs : i64
    %rgba = arith.ori %rgb, %c255 : i64
    return %rgba : i64
  }

  func.func @rgb555_to_rgba(%p: i16) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c31 = arith.constant 31 : i64
    %c255 = arith.constant 255 : i64
    %v = arith.extui %p : i16 to i64
    %r5s = arith.shrui %v, %c10 : i64
    %r5 = arith.andi %r5s, %c31 : i64
    %g5s = arith.shrui %v, %c5 : i64
    %g5 = arith.andi %g5s, %c31 : i64
    %b5 = arith.andi %v, %c31 : i64
    %rh = arith.shli %r5, %c3 : i64
    %rl = arith.shrui %r5, %c2 : i64
    %r = arith.ori %rh, %rl : i64
    %gh = arith.shli %g5, %c3 : i64
    %gl = arith.shrui %g5, %c2 : i64
    %g = arith.ori %gh, %gl : i64
    %bh = arith.shli %b5, %c3 : i64
    %bl = arith.shrui %b5, %c2 : i64
    %b = arith.ori %bh, %bl : i64
    %rs = arith.shli %r, %c24 : i64
    %gs = arith.shli %g, %c16 : i64
    %bs = arith.shli %b, %c8 : i64
    %rg = arith.ori %rs, %gs : i64
    %rgb = arith.ori %rg, %bs : i64
    %rgba = arith.ori %rgb, %c255 : i64
    return %rgba : i64
  }
}
