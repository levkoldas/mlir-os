// The showcase scene of the render tests: every capability the display's
// pixel checks pin (what the boot splash held), built into any scene and
// laid out around its centre by
//   showcase_scene(s) -> 0 | -ENOSPC | -ENOMEM
// a drop shadow under a rounded panel, the title, a rule and a subtitle,
// a wrapped multilingual UTF-8 paragraph (Latin-1, Greek, Cyrillic,
// joined right-to-left Arabic, Hebrew with points, digits, Han, kana and
// Hangul from the CJK fallback font, combining marks, the "ffi" ligature
// and kerned capitals) with a selection across its right-to-left words,
// rects, a disc, a triangle and a translucent rounded rect, a footer and
// a "display WxH" line (command 13: the scene's size), a glow clipped to
// the panel's rounded corner by a complex clip, and a corner badge (two
// vector paths in a drop-shadow effect group inside a transform turned by
// 15 degrees, commands 17 .. 22) 40 pixels in from the bottom-right
// corner: 23 commands, ids 0 .. 22.  The boot argument
// display.subpixel=rgb|bgr draws its text with subpixel masks.
// Users: the compositor's scene test (a display-size layer, reported for
// the screendump checks of cases splash, text, gpu-gl, gpu-venus and
// gpu-wayland), frame_test, gpurender_test, layoutcost_test.  Every text
// command goes through showcase_text, the one call of render/scene.mlir
// scene_add_text here.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_circle(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_triangle(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_set_selection(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_shadow(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_push_clip(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_pop_clip(!llvm.ptr) -> i64
  llvm.func @scene_push_transform(!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
  llvm.func @scene_pop_transform(!llvm.ptr) -> i64
  llvm.func @scene_push_effect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_pop_effect(!llvm.ptr) -> i64
  llvm.func @scene_add_path(!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
  llvm.func @path_new() -> !llvm.ptr
  llvm.func @path_release(!llvm.ptr)
  llvm.func @path_move_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_quad_to(!llvm.ptr, f32, f32, f32, f32) -> i64
  llvm.func @path_cubic_to(!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
  llvm.func @path_close(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @s_title("ring0")
  llvm.mlir.global internal constant @s_sub("MLIR-authored ring-0 kernel")
  llvm.mlir.global internal constant @s_foot("tile-parallel CPU renderer")
  // UTF-8: Latin-1, Greek, Cyrillic, Arabic (joined, right to left),
  // Hebrew with points, digits, Han, kana and Hangul (Noto Sans CJK
  // fallback), combining marks (GPOS and fallback positioned), the "ffi"
  // ligature and kerned capitals; bytes 62..82 ("عليكم · שָׁ") are
  // selected across the two right-to-left words.
  llvm.mlir.global internal constant @s_multi("Gr\C3\BC\C3\9Fe \C2\B7 \CE\95\CE\BB\CE\BB\CE\B7\CE\BD\CE\B9\CE\BA\CE\AC \C2\B7 \D0\9A\D0\B8\D1\80\D0\B8\D0\BB\D0\BB\D0\B8\D1\86\D0\B0 \C2\B7 \D8\B3\D9\84\D8\A7\D9\85 \D8\B9\D9\84\D9\8A\D9\83\D9\85 \C2\B7 \D7\A9\D6\B8\D7\81\D7\9C\D7\95\D6\B9\D7\9D 123 \C2\B7 \E6\BC\A2\E5\AD\97\E3\81\8B\E3\81\AA\ED\95\9C\EA\B8\80 \C2\B7 e\CC\8Aq\CC\81 \E6\BC\A2\CC\81 \C2\B7 office, AVATAR")
  llvm.mlir.global internal constant @s_display("display ")

  // A text command (render/scene.mlir scene_add_text): len bytes of str
  // at (x, y) in the interface face (FACE_SANS) at px pixels per em and
  // its natural line height, wrapped into width (0: none), colour.
  func.func private @showcase_text(%s: !llvm.ptr, %x: i64, %y: i64, %str: !llvm.ptr, %len: i64, %px: i64, %width: i64, %color: i64) -> i64 {
    %face = layout.constant @FACE_SANS
    %natural = arith.constant 0 : i64
    %r = llvm.call @scene_add_text(%s, %x, %y, %str, %len, %face, %px, %natural, %width, %color) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // The showcase's display line (command 13): "display WxH".
  func.func private @showcase_display(%s: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %id = arith.constant 13 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %pre = llvm.mlir.addressof @s_display : !llvm.ptr
    %cp = llvm.call @memcpy(%buf, %pre, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n1 = llvm.call @fmt_u64(%p1, %c20, %w, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %o1 = arith.addi %c8, %n1 : i64
    %px = llvm.getelementptr %buf[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %xc = arith.constant 120 : i8
    llvm.store %xc, %px : i8, !llvm.ptr
    %o2 = arith.addi %o1, %c1 : i64
    %p2 = llvm.getelementptr %buf[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n2 = llvm.call @fmt_u64(%p2, %c20, %h, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %len = arith.addi %o2, %n2 : i64
    %r = llvm.call @scene_set_text(%s, %id, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // The showcase's corner badge (commands 17 .. 22): a transform (command
  // 17) placing it at the display's bottom-right corner, turned by 15
  // degrees, holding a drop-shadow group of a stroked ring (four cubic
  // arcs) and a four-pointed spark (quadratic arcs, even-odd with an
  // inner diamond hole).  0 or the first error.
  func.func private @showcase_badge(%s: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %enomem = arith.constant -12 : i64
    %ca, %cb, %cc, %cd, %ce, %cf = func.call @showcase_matrix(%w, %h) : (i64, i64) -> (f64, f64, f64, f64, f64, f64)
    %x = llvm.call @scene_push_transform(%s, %ca, %cb, %cc, %cd, %ce, %cf) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
    %shadowk = layout.constant @SCENE_FX_SHADOW
    %shade = arith.constant 0x90000000 : i64
    %g = llvm.call @scene_push_effect(%s, %shadowk, %c3, %c4, %c2, %shade) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ring = llvm.call @path_new() : () -> !llvm.ptr
    %spark = llvm.call @path_new() : () -> !llvm.ptr
    %nr = llvm.icmp "eq" %ring, %z : !llvm.ptr
    %ns = llvm.icmp "eq" %spark, %z : !llvm.ptr
    %none = arith.ori %nr, %ns : i1
    %rp = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      // Ring of radius 18: control distance 0.5523 r.
      %r = arith.constant 18.0 : f32
      %k = arith.constant 9.941125 : f32
      %zr = arith.constant 0.0 : f32
      %nr18 = arith.constant -18.0 : f32
      %nk = arith.constant -9.941125 : f32
      %a0 = llvm.call @path_move_to(%ring, %r, %zr) : (!llvm.ptr, f32, f32) -> i64
      %a1 = llvm.call @path_cubic_to(%ring, %r, %k, %k, %r, %zr, %r) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
      %a2 = llvm.call @path_cubic_to(%ring, %nk, %r, %nr18, %k, %nr18, %zr) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
      %a3 = llvm.call @path_cubic_to(%ring, %nr18, %nk, %nk, %nr18, %zr, %nr18) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
      %a4 = llvm.call @path_cubic_to(%ring, %k, %nr18, %r, %nk, %r, %zr) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
      %a5 = llvm.call @path_close(%ring) : (!llvm.ptr) -> i64
      // Spark: four points at radius 12, quadratic sides pulled to the
      // centre; an inner diamond of radius 4 is its even-odd hole.
      %p12 = arith.constant 12.0 : f32
      %n12 = arith.constant -12.0 : f32
      %p2 = arith.constant 2.0 : f32
      %n2 = arith.constant -2.0 : f32
      %p4 = arith.constant 4.0 : f32
      %n4 = arith.constant -4.0 : f32
      %b0 = llvm.call @path_move_to(%spark, %zr, %n12) : (!llvm.ptr, f32, f32) -> i64
      %b1 = llvm.call @path_quad_to(%spark, %p2, %n2, %p12, %zr) : (!llvm.ptr, f32, f32, f32, f32) -> i64
      %b2 = llvm.call @path_quad_to(%spark, %p2, %p2, %zr, %p12) : (!llvm.ptr, f32, f32, f32, f32) -> i64
      %b3 = llvm.call @path_quad_to(%spark, %n2, %p2, %n12, %zr) : (!llvm.ptr, f32, f32, f32, f32) -> i64
      %b4 = llvm.call @path_quad_to(%spark, %n2, %n2, %zr, %n12) : (!llvm.ptr, f32, f32, f32, f32) -> i64
      %b5 = llvm.call @path_close(%spark) : (!llvm.ptr) -> i64
      %d0 = llvm.call @path_move_to(%spark, %zr, %n4) : (!llvm.ptr, f32, f32) -> i64
      %d1 = llvm.call @path_quad_to(%spark, %zr, %zr, %p4, %zr) : (!llvm.ptr, f32, f32, f32, f32) -> i64
      %d2 = llvm.call @path_quad_to(%spark, %zr, %zr, %zr, %p4) : (!llvm.ptr, f32, f32, f32, f32) -> i64
      %d3 = llvm.call @path_quad_to(%spark, %zr, %zr, %n4, %zr) : (!llvm.ptr, f32, f32, f32, f32) -> i64
      %d4 = llvm.call @path_quad_to(%spark, %zr, %zr, %zr, %n4) : (!llvm.ptr, f32, f32, f32, f32) -> i64
      %d5 = llvm.call @path_close(%spark) : (!llvm.ptr) -> i64
      %e0 = arith.minsi %a0, %a1 : i64
      %e1 = arith.minsi %e0, %a2 : i64
      %e2 = arith.minsi %e1, %a3 : i64
      %e3 = arith.minsi %e2, %a4 : i64
      %e4 = arith.minsi %e3, %a5 : i64
      %e5 = arith.minsi %e4, %b5 : i64
      %e6 = arith.minsi %e5, %d5 : i64
      %e7 = arith.minsi %e6, %d4 : i64
      scf.yield %e7 : i64
    }
    %stroke = layout.constant @PATH_STROKE
    %even = layout.constant @PATH_FILL_EVENODD
    %w5 = arith.constant 5.0 : f64
    %zw = arith.constant 0.0 : f64
    %teal = arith.constant 0xFF2EC4B6 : i64
    %amber = arith.constant 0xFFFFB020 : i64
    %p0 = llvm.call @scene_add_path(%s, %ring, %stroke, %w5, %teal) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    %p1 = llvm.call @scene_add_path(%s, %spark, %even, %zw, %amber) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    llvm.call @path_release(%ring) : (!llvm.ptr) -> ()
    llvm.call @path_release(%spark) : (!llvm.ptr) -> ()
    %q = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
    %qx = llvm.call @scene_pop_transform(%s) : (!llvm.ptr) -> i64
    %m0 = arith.minsi %x, %g : i64
    %m1 = arith.minsi %m0, %rp : i64
    %m2 = arith.minsi %m1, %p0 : i64
    %m3 = arith.minsi %m2, %p1 : i64
    %m4 = arith.minsi %m3, %q : i64
    %m5 = arith.minsi %m4, %qx : i64
    %r0 = arith.minsi %m5, %c0 : i64
    return %r0 : i64
  }

  // The badge's matrix on a w x h display: a turn of 15 degrees about its
  // centre, placed 40 pixels in from the bottom-right corner.
  func.func private @showcase_matrix(%w: i64, %h: i64) -> (f64, f64, f64, f64, f64, f64) {
    %c40 = arith.constant 40 : i64
    %cs = arith.constant 0.9659258262890683 : f64
    %sn = arith.constant 0.25881904510252074 : f64
    %nsn = arith.constant -0.25881904510252074 : f64
    %x = arith.subi %w, %c40 : i64
    %y = arith.subi %h, %c40 : i64
    %fx = arith.sitofp %x : i64 to f64
    %fy = arith.sitofp %y : i64 to f64
    return %cs, %sn, %nsn, %cs, %fx, %fy : f64, f64, f64, f64, f64, f64
  }

  func.func @showcase_scene(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c18 = arith.constant 18 : i64
    %c24 = arith.constant 24 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c48 = arith.constant 48 : i64
    %c62 = arith.constant 62 : i64
    %c64 = arith.constant 64 : i64
    %c82 = arith.constant 82 : i64
    %c120 = arith.constant 120 : i64
    %c150 = arith.constant 150 : i64
    %c300 = arith.constant 300 : i64
    %c400 = arith.constant 400 : i64
    %c440 = arith.constant 440 : i64
    %c480 = arith.constant 480 : i64
    %panel = arith.constant 0xFF1C2541 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %grey = arith.constant 0xFFB0BEC5 : i64
    %teal = arith.constant 0xFF5BC0BE : i64
    %red = arith.constant 0xFFE63946 : i64
    %green = arith.constant 0xFF2A9D8F : i64
    %blue = arith.constant 0xFF457B9D : i64
    %orange = arith.constant 0xFFF4A261 : i64
    %lime = arith.constant 0xFF8AC926 : i64
    %veil = arith.constant 0x80204080 : i64
    %foot = arith.constant 0xFF8D99AE : i64
    %selc = arith.constant 0xFF3A506B : i64
    %w = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %h = layout.load %s, @scene::@height : !llvm.ptr -> i64
    %cx = arith.divsi %w, %c2 : i64
    %cy = arith.divsi %h, %c2 : i64
    %c240 = arith.constant 240 : i64
    %l240 = arith.subi %cx, %c240 : i64
    %t150 = arith.subi %cy, %c150 : i64
    // The panel's drop shadow, 6 px right and 10 px down: blur box radius
    // 3 at quarter resolution (three passes: sigma = 6 quarter pixels, 24
    // full ones; render/frame.mlir), 0x80 black.
    %shade = arith.constant 0x80000000 : i64
    %sx = arith.addi %l240, %c6 : i64
    %sy = arith.addi %t150, %c10 : i64
    %r0 = llvm.call @scene_add_shadow(%s, %sx, %sy, %c480, %c300, %c18, %c3, %shade) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %r1 = llvm.call @scene_add_round_rect(%s, %l240, %t150, %c480, %c300, %c18, %panel) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    // Title, rule and subtitle.
    %title = llvm.mlir.addressof @s_title : !llvm.ptr
    %c5 = arith.constant 5 : i64
    %c210 = arith.constant 210 : i64
    %c146 = arith.constant 146 : i64
    %l210 = arith.subi %cx, %c210 : i64
    %t146 = arith.subi %cy, %c146 : i64
    %r2 = func.call @showcase_text(%s, %l210, %t146, %title, %c5, %c48, %c0, %white) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %c200 = arith.constant 200 : i64
    %c90 = arith.constant 90 : i64
    %l200 = arith.subi %cx, %c200 : i64
    %t90 = arith.subi %cy, %c90 : i64
    %r3 = llvm.call @scene_add_rect(%s, %l200, %t90, %c400, %c4, %teal) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %sub = llvm.mlir.addressof @s_sub : !llvm.ptr
    %c84 = arith.constant 84 : i64
    %t84 = arith.subi %cy, %c84 : i64
    %r4 = func.call @showcase_text(%s, %l210, %t84, %sub, %c27, %c14, %c0, %grey) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    // The multilingual paragraph, wrapped into 440 pixels, with a
    // selection across its right-to-left words.
    %multi = llvm.mlir.addressof @s_multi : !llvm.ptr
    %c220 = arith.constant 220 : i64
    %c60 = arith.constant 60 : i64
    %c150b = arith.constant 150 : i64
    %l220 = arith.subi %cx, %c220 : i64
    %t60 = arith.subi %cy, %c60 : i64
    %r5 = func.call @showcase_text(%s, %l220, %t60, %multi, %c150b, %c15, %c440, %white) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %rsel = llvm.call @scene_set_selection(%s, %r5, %c62, %c82, %selc) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    // Shapes below the text.
    %c16 = arith.constant 16 : i64
    %b16 = arith.addi %cy, %c16 : i64
    %r6 = llvm.call @scene_add_rect(%s, %l200, %b16, %c120, %c24, %red) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %l60 = arith.subi %cx, %c60 : i64
    %r7 = llvm.call @scene_add_rect(%s, %l60, %b16, %c120, %c24, %green) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %c80 = arith.constant 80 : i64
    %p80 = arith.addi %cx, %c80 : i64
    %r8 = llvm.call @scene_add_rect(%s, %p80, %b16, %c120, %c24, %blue) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %c110 = arith.constant 110 : i64
    %c86 = arith.constant 86 : i64
    %c40 = arith.constant 40 : i64
    %l110 = arith.subi %cx, %c110 : i64
    %b86 = arith.addi %cy, %c86 : i64
    %r9 = llvm.call @scene_add_circle(%s, %l110, %b86, %c40, %orange) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %p40 = arith.addi %cx, %c40 : i64
    %p200 = arith.addi %cx, %c200 : i64
    %p120 = arith.addi %cx, %c120 : i64
    %c122 = arith.constant 122 : i64
    %c46 = arith.constant 46 : i64
    %b122 = arith.addi %cy, %c122 : i64
    %b46 = arith.addi %cy, %c46 : i64
    %r10 = llvm.call @scene_add_triangle(%s, %p40, %b122, %p200, %b122, %p120, %b46, %lime) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %l150 = arith.subi %cx, %c150 : i64
    %c66 = arith.constant 66 : i64
    %c56 = arith.constant 56 : i64
    %b66 = arith.addi %cy, %c66 : i64
    %r11 = llvm.call @scene_add_round_rect(%s, %l150, %b66, %c300, %c56, %c12, %veil) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    // Footer and the display line (command 13, @showcase_display).
    %ft = llvm.mlir.addressof @s_foot : !llvm.ptr
    %c126 = arith.constant 126 : i64
    %b126 = arith.addi %cy, %c126 : i64
    %r12 = func.call @showcase_text(%s, %l210, %b126, %ft, %c26, %c13, %c0, %foot) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %dsp = llvm.mlir.addressof @s_display : !llvm.ptr
    %c7b = arith.constant 7 : i64
    %c100 = arith.constant 100 : i64
    %p100 = arith.addi %cx, %c100 : i64
    %r13 = func.call @showcase_text(%s, %p100, %b126, %dsp, %c7b, %c13, %c0, %foot) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %rd = func.call @showcase_display(%s, %w, %h) : (!llvm.ptr, i64, i64) -> i64
    // A teal glow at the panel's top-right corner, clipped to the panel's
    // rounded rect (scene clips: the round-rect mask path).
    %glow = arith.constant 0x40173030 : i64
    %p240 = arith.addi %cx, %c240 : i64
    %rc0 = llvm.call @scene_push_clip(%s, %c2, %l240, %t150, %c480, %c300, %c18, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %rc1 = llvm.call @scene_add_circle(%s, %p240, %t150, %c110, %glow) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %rc2 = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    // Ids are 0..16 when every add succeeded; the smallest result is the
    // first error.
    %m0 = arith.minsi %r0, %r1 : i64
    %m1 = arith.minsi %m0, %r2 : i64
    %m2 = arith.minsi %m1, %r3 : i64
    %m3 = arith.minsi %m2, %r4 : i64
    %m4 = arith.minsi %m3, %r5 : i64
    %m5 = arith.minsi %m4, %r6 : i64
    %m6 = arith.minsi %m5, %r7 : i64
    %m7 = arith.minsi %m6, %r8 : i64
    %m8 = arith.minsi %m7, %r9 : i64
    %m9 = arith.minsi %m8, %r10 : i64
    %m10 = arith.minsi %m9, %r11 : i64
    %m11 = arith.minsi %m10, %r12 : i64
    %m12 = arith.minsi %m11, %r13 : i64
    %m13 = arith.minsi %m12, %rsel : i64
    %m14 = arith.minsi %m13, %rd : i64
    %m15 = arith.minsi %m14, %rc0 : i64
    %m16 = arith.minsi %m15, %rc1 : i64
    %m17 = arith.minsi %m16, %rc2 : i64
    %rb = func.call @showcase_badge(%s, %w, %h) : (!llvm.ptr, i64, i64) -> i64
    %m18 = arith.minsi %m17, %rb : i64
    %r = arith.minsi %m18, %c0 : i64
    return %r : i64
  }
}
