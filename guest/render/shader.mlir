// Affine texture-coordinate stage of canvas_draw_image's scaled path
// (render/canvas.mlir): destination pixel -> source texel coordinate.
//
// A mapping (@sh_affine in guest/layout/raster.mlir) is the 2x3 affine
// transform u = a x + b y + c, v = d x + e y + f in 32.32 fixed point,
// where texel (i, j) has its centre at (i, j) (the coordinate system of
// render/texsample tex_bilinear).  sh_affine_rect sets it up so that the
// centre of destination pixel (x, y) of a dw x dh rectangle at (rx, ry)
// samples the w x h source at its corresponding point, centres aligned:
//   u = (x - rx + 1/2) w / dw - 1/2,   v = (y - ry + 1/2) h / dh - 1/2
// (b = d = 0; a = round(w 2^32 / dw), c = a / 2 - 2^31 - rx a, and so for
// v).  The step's rounding error is below 2^-33 texel, so over the
// +-16384-pixel coordinate range a coordinate is off by less than 2^-18
// texel; every term stays below 2^62 for w, h, dw, dh <= 16384.
//
//   sh_affine_rect(m, rx, ry, dw, dh, w, h)   requires dw, dh, w, h > 0
//   sh_affine_map(m, x, y) -> (u, v): 24.8 fixed-point texel coordinates
//       (round to nearest of the 32.32 values), clamped to [0, 256 (w - 1)]
//       x [0, 256 (h - 1)] (clamp to edge)
// Both O(1); no allocation.
module {
  // Scale a = round(n 2^32 / dd) and offset c = a / 2 - 2^31 - r a of one
  // axis.
  func.func private @axis(%r: i64, %dd: i64, %n: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %half = arith.constant 2147483648 : i64
    %ns = arith.shli %n, %c32 : i64
    %hd = arith.shrui %dd, %c1 : i64
    %nr = arith.addi %ns, %hd : i64
    %a = arith.divui %nr, %dd : i64
    %ah = arith.shrui %a, %c1 : i64
    %ra = arith.muli %r, %a : i64
    %c0 = arith.subi %ah, %half : i64
    %c = arith.subi %c0, %ra : i64
    return %a, %c : i64, i64
  }

  func.func @sh_affine_rect(%m: !llvm.ptr, %rx: i64, %ry: i64, %dw: i64, %dh: i64, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %ux:2 = func.call @axis(%rx, %dw, %w) : (i64, i64, i64) -> (i64, i64)
    %vy:2 = func.call @axis(%ry, %dh, %h) : (i64, i64, i64) -> (i64, i64)
    %wm = arith.subi %w, %c1 : i64
    %hm = arith.subi %h, %c1 : i64
    %umax = arith.shli %wm, %c8 : i64
    %vmax = arith.shli %hm, %c8 : i64
    layout.store %ux#0, %m, @sh_affine::@a : i64, !llvm.ptr
    layout.store %c0, %m, @sh_affine::@b : i64, !llvm.ptr
    layout.store %ux#1, %m, @sh_affine::@c : i64, !llvm.ptr
    layout.store %c0, %m, @sh_affine::@d : i64, !llvm.ptr
    layout.store %vy#0, %m, @sh_affine::@e : i64, !llvm.ptr
    layout.store %vy#1, %m, @sh_affine::@f : i64, !llvm.ptr
    layout.store %umax, %m, @sh_affine::@umax : i64, !llvm.ptr
    layout.store %vmax, %m, @sh_affine::@vmax : i64, !llvm.ptr
    return
  }

  // p x + q y + t (32.32) rounded to 24.8 and clamped to [0, hi].
  func.func private @coord(%x: i64, %y: i64, %p: i64, %q: i64, %t: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %rnd = arith.constant 8388608 : i64
    %px = arith.muli %p, %x : i64
    %qy = arith.muli %q, %y : i64
    %s = arith.addi %px, %qy : i64
    %st = arith.addi %s, %t : i64
    %sr = arith.addi %st, %rnd : i64
    %u = arith.shrsi %sr, %c24 : i64
    %lo = arith.maxsi %u, %c0 : i64
    %r = arith.minsi %lo, %hi : i64
    return %r : i64
  }

  func.func @sh_affine_map(%m: !llvm.ptr, %x: i64, %y: i64) -> (i64, i64) {
    %a = layout.load %m, @sh_affine::@a : !llvm.ptr -> i64
    %b = layout.load %m, @sh_affine::@b : !llvm.ptr -> i64
    %c = layout.load %m, @sh_affine::@c : !llvm.ptr -> i64
    %d = layout.load %m, @sh_affine::@d : !llvm.ptr -> i64
    %e = layout.load %m, @sh_affine::@e : !llvm.ptr -> i64
    %f = layout.load %m, @sh_affine::@f : !llvm.ptr -> i64
    %umax = layout.load %m, @sh_affine::@umax : !llvm.ptr -> i64
    %vmax = layout.load %m, @sh_affine::@vmax : !llvm.ptr -> i64
    %u = func.call @coord(%x, %y, %a, %b, %c, %umax) : (i64, i64, i64, i64, i64, i64) -> i64
    %v = func.call @coord(%x, %y, %d, %e, %f, %vmax) : (i64, i64, i64, i64, i64, i64) -> i64
    return %u, %v : i64, i64
  }
}
