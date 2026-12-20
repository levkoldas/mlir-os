// Texture sampling over premultiplied 32-bit texels (four 8-bit
// channels), row-major w x h, texel (x, y) at index y * w + x.
//
//   tex_bilinear(tex, w, h, u, v) -> filtered texel, or -1 when w or h is
//       0: bilinear filtering at the 24.8 fixed-point texel coordinate
//       (u, v), texel (i, j) centred at (256 i, 256 j); u and v are clamped
//       to [0, 256 (w - 1)] x [0, 256 (h - 1)] (clamp to edge), the four
//       samples are texels (u >> 8, v >> 8) and their right / lower
//       neighbours (clamped to the last column / row), weighted by the low
//       8 bits.  canvas_draw_image's scaled path samples through it.
//   tex_mipmap(src, dst, w, h) -> (w / 2) (h / 2) texels written, or -1
//       when w or h is 0 or odd: the next mip level as the rounded 2x2 box
//       average (two lerps at weight 1/2, then one between them); dst is
//       (w / 2) x (h / 2) texels, row-major without padding.  The
//       compositor's drop shadow downsamples through it.
//
// Interpolation is (a (256 - t) + b t + 128) >> 8 per channel, two channels
// per 64-bit multiply (in 16-bit lanes: 255 * 256 + 128 < 2^16, so lanes
// never carry).  Sampling is O(1); mipmap generation O(w h) work, O(1)
// extra space, its destination rows a work.parallel_for loop (each row
// reads two source rows and writes only itself; span O(w) plus the
// loop's O(log h) splitting).
module {
  // Per-channel interpolation of texels a and b at weight t / 256.
  func.func private @tex_lerp(%a: i64, %b: i64, %t: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %mask = arith.constant 16711935 : i64
    %half = arith.constant 8388736 : i64
    %himask = arith.constant 4278255360 : i64
    %s = arith.subi %c256, %t : i64
    %al = arith.andi %a, %mask : i64
    %bl = arith.andi %b, %mask : i64
    %as = arith.shrui %a, %c8 : i64
    %bs = arith.shrui %b, %c8 : i64
    %ah = arith.andi %as, %mask : i64
    %bh = arith.andi %bs, %mask : i64
    %wal = arith.muli %al, %s : i64
    %wbl = arith.muli %bl, %t : i64
    %wah = arith.muli %ah, %s : i64
    %wbh = arith.muli %bh, %t : i64
    %suml = arith.addi %wal, %wbl : i64
    %sumh = arith.addi %wah, %wbh : i64
    %rl = arith.addi %suml, %half : i64
    %rh = arith.addi %sumh, %half : i64
    %lo8 = arith.shrui %rl, %c8 : i64
    %lo = arith.andi %lo8, %mask : i64
    %hs = arith.andi %rh, %himask : i64
    %r = arith.ori %lo, %hs : i64
    return %r : i64
  }

  // Zero-extended texel at index i.
  func.func private @tex_at(%tex: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %tex[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extui %t : i32 to i64
    return %r : i64
  }

  func.func @tex_bilinear(%tex: !llvm.ptr, %w: i64, %h: i64, %u: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %valid = arith.andi %wp, %hp : i1
    %r = scf.if %valid -> (i64) {
      %xmax = arith.subi %w, %c1 : i64
      %ymax = arith.subi %h, %c1 : i64
      %umax = arith.shli %xmax, %c8 : i64
      %vmax = arith.shli %ymax, %c8 : i64
      %u0 = arith.maxsi %u, %c0 : i64
      %uc = arith.minsi %u0, %umax : i64
      %v0 = arith.maxsi %v, %c0 : i64
      %vc = arith.minsi %v0, %vmax : i64
      %x0 = arith.shrui %uc, %c8 : i64
      %y0 = arith.shrui %vc, %c8 : i64
      %tx = arith.andi %uc, %c255 : i64
      %ty = arith.andi %vc, %c255 : i64
      %x0n = arith.addi %x0, %c1 : i64
      %x1 = arith.minui %x0n, %xmax : i64
      %y0n = arith.addi %y0, %c1 : i64
      %y1 = arith.minui %y0n, %ymax : i64
      %row0 = arith.muli %y0, %w : i64
      %row1 = arith.muli %y1, %w : i64
      %i00 = arith.addi %row0, %x0 : i64
      %i01 = arith.addi %row0, %x1 : i64
      %i10 = arith.addi %row1, %x0 : i64
      %i11 = arith.addi %row1, %x1 : i64
      %t00 = func.call @tex_at(%tex, %i00) : (!llvm.ptr, i64) -> i64
      %t01 = func.call @tex_at(%tex, %i01) : (!llvm.ptr, i64) -> i64
      %t10 = func.call @tex_at(%tex, %i10) : (!llvm.ptr, i64) -> i64
      %t11 = func.call @tex_at(%tex, %i11) : (!llvm.ptr, i64) -> i64
      %top = func.call @tex_lerp(%t00, %t01, %tx) : (i64, i64, i64) -> i64
      %bot = func.call @tex_lerp(%t10, %t11, %tx) : (i64, i64, i64) -> i64
      %f = func.call @tex_lerp(%top, %bot, %ty) : (i64, i64, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @tex_mipmap(%src: !llvm.ptr, %dst: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %w0 = arith.cmpi eq, %w, %c0 : i64
    %h0 = arith.cmpi eq, %h, %c0 : i64
    %empty = arith.ori %w0, %h0 : i1
    %wo = arith.andi %w, %c1 : i64
    %ho = arith.andi %h, %c1 : i64
    %odd = arith.ori %wo, %ho : i64
    %isodd = arith.cmpi ne, %odd, %c0 : i64
    %bad = arith.ori %empty, %isodd : i1
    %hw = arith.shrui %w, %c1 : i64
    %hh = arith.shrui %h, %c1 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %cm1 : i64
    } else {
      // Destination rows are independent: one per iteration.
      work.parallel_for %c0 to %hh {
      ^bb0(%dyi: i64):
        %y = arith.muli %dyi, %c2 : i64
        scf.for unsigned %x = %c0 to %w step %c2 : i64 {
          %row0 = arith.muli %y, %w : i64
          %y1 = arith.addi %y, %c1 : i64
          %row1 = arith.muli %y1, %w : i64
          %x1 = arith.addi %x, %c1 : i64
          %i00 = arith.addi %row0, %x : i64
          %i01 = arith.addi %row0, %x1 : i64
          %i10 = arith.addi %row1, %x : i64
          %i11 = arith.addi %row1, %x1 : i64
          %t00 = func.call @tex_at(%src, %i00) : (!llvm.ptr, i64) -> i64
          %t01 = func.call @tex_at(%src, %i01) : (!llvm.ptr, i64) -> i64
          %t10 = func.call @tex_at(%src, %i10) : (!llvm.ptr, i64) -> i64
          %t11 = func.call @tex_at(%src, %i11) : (!llvm.ptr, i64) -> i64
          %top = func.call @tex_lerp(%t00, %t01, %c128) : (i64, i64, i64) -> i64
          %bot = func.call @tex_lerp(%t10, %t11, %c128) : (i64, i64, i64) -> i64
          %avg = func.call @tex_lerp(%top, %bot, %c128) : (i64, i64, i64) -> i64
          %px = arith.trunci %avg : i64 to i32
          %dy = arith.shrui %y, %c1 : i64
          %dx = arith.shrui %x, %c1 : i64
          %drow = arith.muli %dy, %hw : i64
          %di = arith.addi %drow, %dx : i64
          %dp = llvm.getelementptr %dst[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %px, %dp : i32, !llvm.ptr
        }
        work.parallel_yield
      }
      %n = arith.muli %hw, %hh : i64
      scf.yield %n : i64
    }
    return %r : i64
  }
}
