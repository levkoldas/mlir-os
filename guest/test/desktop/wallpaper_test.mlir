// Wallpaper (desktop/wallpaper.mlir).  test_wallpaper_digest renders the
// default "Still Water" image at 640 x 480 and 1920 x 1080 in both schemes
// and compares the SHA-256 of its pixels (w h words, little-endian) with
// the pinned digests (a change to the composition, the arithmetic of the
// elementary functions or the theme tokens changes them), and renders 640 x 480
// dark twice: the same bytes.  test_wallpaper_tone checks the tokens in
// both schemes: the top-left corner, far from the horizon and the light,
// is within 3 levels of TH_GROUND, the horizon under the light is lighter
// than it, and every pixel stays within two gain-scaled steps of it.
// test_wallpaper_object (store case) stores an 8 x 4 PPM (left half red,
// right half blue) and renders it covering 4 x 4: its centre four
// columns, two red and two blue, exactly; a missing object is -ENOENT, an
// object that is no image -EINVAL, id 0 -EINVAL.  test_wallpaper_bench
// renders 1920 x 1080 three times and prints the fastest, next to the
// fastest of three compositor frosts of it (render/frost.mlir frost_make:
// a reference for the host's speed when it is loaded):
//   wallpaper: 1920x1080 default <us> us, frost <us> us
// Failure codes name the step.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @theme_color_of(i64, i64) -> i64
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @wallpaper_render_default(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @wallpaper_render_object(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @frost_make(!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr

  llvm.mlir.global internal constant @hexdig("0123456789abcdef") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_dig("wallpaper: digest \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_bench("wallpaper: 1920x1080 default \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_us(" us\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_frost(" us, frost \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @ppm_head("P6\0A8 4\0A255\0A") {alignment = 1 : i64}
  llvm.mlir.global internal constant @not_image("hello, wallpaper") {alignment = 1 : i64}
  // {w, h, scheme} per case, and the expected digests in the same order.
  llvm.mlir.global internal constant @cases(dense<[640, 480, 1, 640, 480, 0, 1920, 1080, 1, 1920, 1080, 0]> : tensor<12xi64>) {alignment = 8 : i64} : !llvm.array<12 x i64>
  llvm.mlir.global internal constant @want("\CE\89\D8\6F\32\3D\97\82\7B\9A\A8\A5\B9\F8\CB\D6\82\02\AD\7D\46\10\B2\0B\06\6B\F5\66\93\A4\AA\99\FF\FD\A5\15\EE\FA\0B\ED\D6\0C\BC\81\75\30\7A\78\F8\1E\F8\C6\E1\36\07\AC\3D\C0\F2\76\A9\DB\F8\3F\FF\D5\6E\A5\61\F8\18\0F\0C\66\13\65\1F\49\C9\53\EE\97\00\5D\41\34\31\09\1F\37\B3\A0\B0\23\E3\05\0F\68\83\B2\10\1B\6A\47\40\4A\30\4C\DB\A8\E8\E8\7C\F0\EF\0A\BD\81\91\87\F2\60\E1\B3\63\40\3C\A4") {alignment = 1 : i64}

  // The default at w x h in scheme: the image, or null (render failed).
  func.func private @render(%w: i64, %h: i64, %scheme: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %p = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %e = llvm.call @wallpaper_render_default(%w, %h, %scheme, %p) : (i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %img = llvm.load %p : !llvm.ptr -> !llvm.ptr
      scf.yield %img : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // The digest of image img's w x h words into out, printed.
  func.func private @digest(%img: !llvm.ptr, %w: i64, %h: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    %n = arith.muli %w, %h : i64
    %b = arith.muli %n, %c4 : i64
    llvm.call @sha256_digest(%out, %px, %b) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %m = llvm.mlir.addressof @m_dig : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %hex = llvm.mlir.addressof @hexdig : !llvm.ptr
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v8 = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %v8 : i8 to i64
      %hi = arith.shrui %v, %c4 : i64
      %lo = arith.andi %v, %c15 : i64
      %hp = llvm.getelementptr %hex[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = llvm.getelementptr %hex[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hc = llvm.load %hp : !llvm.ptr -> i8
      %lc = llvm.load %lp : !llvm.ptr -> i8
      llvm.call @putc(%hc) : (i8) -> ()
      llvm.call @putc(%lc) : (i8) -> ()
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  func.func @test_wallpaper_digest() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %false = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %cases = llvm.mlir.addressof @cases : !llvm.ptr
    %want = llvm.mlir.addressof @want : !llvm.ptr
    %d = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %e = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %c3 : i64
      %pw = llvm.getelementptr %cases[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ph = llvm.getelementptr %pw[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %ps = llvm.getelementptr %pw[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %w = llvm.load %pw : !llvm.ptr -> i64
      %h = llvm.load %ph : !llvm.ptr -> i64
      %s = llvm.load %ps : !llvm.ptr -> i64
      %img = func.call @render(%w, %h, %s) : (i64, i64, i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %img, %z : !llvm.ptr
      %code = arith.addi %i, %c1 : i64
      %r = scf.if %none -> (i64) {
        %a = func.call @t_expect(%acc, %false, %code) : (i64, i1, i64) -> i64
        scf.yield %a : i64
      } else {
        func.call @digest(%img, %w, %h, %d) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
        llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
        %wo = arith.muli %i, %c32 : i64
        %wp = llvm.getelementptr %want[%wo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %same = func.call @t_memeq(%d, %wp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %c10 = arith.constant 10 : i64
        %cd = arith.addi %code, %c10 : i64
        %a = func.call @t_expect(%acc, %same, %cd) : (i64, i1, i64) -> i64
        scf.yield %a : i64
      }
      scf.yield %r : i64
    }
    // Twice the same bytes.
    %w = arith.constant 640 : i64
    %h = arith.constant 480 : i64
    %dark = layout.constant @SCHEME_DARK
    %i1 = func.call @render(%w, %h, %dark) : (i64, i64, i64) -> !llvm.ptr
    %i2 = func.call @render(%w, %h, %dark) : (i64, i64, i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %i1, %z : !llvm.ptr
    %n2 = llvm.icmp "eq" %i2, %z : !llvm.ptr
    %nn = arith.ori %n1, %n2 : i1
    %r = scf.if %nn -> (i64) {
      %c20 = arith.constant 20 : i64
      %a = func.call @t_expect(%e, %false, %c20) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    } else {
      %p1 = llvm.call @scene_image_pixels(%i1) : (!llvm.ptr) -> !llvm.ptr
      %p2 = llvm.call @scene_image_pixels(%i2) : (!llvm.ptr) -> !llvm.ptr
      %n = arith.muli %w, %h : i64
      %b = arith.muli %n, %c4 : i64
      %same = func.call @t_memeq(%p1, %p2, %b) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %c21 = arith.constant 21 : i64
      %a = func.call @t_expect(%e, %same, %c21) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    }
    llvm.call @scene_image_release(%i1) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%i2) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func private @word(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v32 = llvm.load %q : !llvm.ptr -> i32
    %v = arith.extui %v32 : i32 to i64
    return %v : i64
  }

  // Red channel of word v.
  func.func private @red(%v: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %s = arith.shrui %v, %c16 : i64
    %r = arith.andi %s, %c255 : i64
    return %r : i64
  }

  // Tone checks of one scheme at 1920 x 1080: the top-left corner, far
  // from the horizon and the light, is within 3 levels of TH_GROUND; the
  // horizon under the light (60 %, 30 %) is lighter than TH_GROUND; and
  // the whole image keeps within two gain-scaled steps (TH_GROUND to
  // TH_RAISED, doubled in the light scheme) of TH_GROUND (red channel):
  // low contrast for the chrome over it.
  func.func private @tone_case(%acc: i64, %scheme: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %w = arith.constant 1920 : i64
    %h = arith.constant 1080 : i64
    %img = func.call @render(%w, %h, %scheme) : (i64, i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %img, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %f = arith.constant false
      %a = func.call @t_expect(%acc, %f, %code) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    } else {
      %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
      %groundr = layout.constant @TH_GROUND
      %raisedr = layout.constant @TH_RAISED
      %ground = llvm.call @theme_color_of(%scheme, %groundr) : (i64, i64) -> i64
      %raised = llvm.call @theme_color_of(%scheme, %raisedr) : (i64, i64) -> i64
      %gr = func.call @red(%ground) : (i64) -> i64
      %rr = func.call @red(%raised) : (i64) -> i64
      %corner0 = func.call @word(%px, %c0) : (!llvm.ptr, i64) -> i64
      %corner = func.call @red(%corner0) : (i64) -> i64
      %dc0 = arith.subi %corner, %gr : i64
      %dcn = arith.subi %c0, %dc0 : i64
      %dc = arith.maxsi %dc0, %dcn : i64
      %near = arith.cmpi sle, %dc, %c3 : i64
      %a0 = func.call @t_expect(%acc, %near, %code) : (i64, i1, i64) -> i64
      %py = arith.constant 324 : i64
      %pxx = arith.constant 1152 : i64
      %row = arith.muli %py, %w : i64
      %i = arith.addi %row, %pxx : i64
      %glow0 = func.call @word(%px, %i) : (!llvm.ptr, i64) -> i64
      %glow = func.call @red(%glow0) : (i64) -> i64
      %lighter = arith.cmpi sgt, %glow, %gr : i64
      %code2 = arith.addi %code, %c1 : i64
      %a1 = func.call @t_expect(%a0, %lighter, %code2) : (i64, i1, i64) -> i64
      %lightsc = layout.constant @SCHEME_LIGHT
      %islight = arith.cmpi eq, %scheme, %lightsc : i64
      %gain = arith.select %islight, %c4, %c2 : i64
      %st0 = arith.subi %rr, %gr : i64
      %stn = arith.subi %c0, %st0 : i64
      %st = arith.maxsi %st0, %stn : i64
      %span = arith.muli %st, %gain : i64
      %lo = arith.subi %gr, %span : i64
      %hi = arith.addi %gr, %span : i64
      %n = arith.muli %w, %h : i64
      %t = arith.constant true
      %inside = scf.for %k = %c0 to %n step %c1 iter_args(%ok = %t) -> (i1) : i64 {
        %v0 = func.call @word(%px, %k) : (!llvm.ptr, i64) -> i64
        %v = func.call @red(%v0) : (i64) -> i64
        %b0 = arith.cmpi sge, %v, %lo : i64
        %b1 = arith.cmpi sle, %v, %hi : i64
        %b = arith.andi %b0, %b1 : i1
        %ok1 = arith.andi %ok, %b : i1
        scf.yield %ok1 : i1
      }
      %code3 = arith.addi %code, %c2 : i64
      %a2 = func.call @t_expect(%a1, %inside, %code3) : (i64, i1, i64) -> i64
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  func.func @test_wallpaper_tone() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %dark = layout.constant @SCHEME_DARK
    %light = layout.constant @SCHEME_LIGHT
    %a0 = func.call @tone_case(%c0, %dark, %c1) : (i64, i64, i64) -> i64
    %c4 = arith.constant 4 : i64
    %a1 = func.call @tone_case(%a0, %light, %c4) : (i64, i64, i64) -> i64
    return %a1 : i64
  }

  func.func @test_wallpaper_object() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c107 = arith.constant 107 : i64
    %c255 = arith.constant 255 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    // "P6\n8 4\n255\n" and 8 x 4 RGB pixels.
    %buf = llvm.alloca %c107 x i8 : (i64) -> !llvm.ptr
    %head = llvm.mlir.addressof @ppm_head : !llvm.ptr
    scf.for %i = %c0 to %c11 step %c1 : i64 {
      %s = llvm.getelementptr %head[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %s : !llvm.ptr -> i8
      llvm.store %v, %d : i8, !llvm.ptr
    }
    %n32 = arith.constant 32 : i64
    %ff = arith.constant -1 : i8
    %zero8 = arith.constant 0 : i8
    scf.for %p = %c0 to %n32 step %c1 : i64 {
      %x = arith.remui %p, %c8 : i64
      %left = arith.cmpi ult, %x, %c4 : i64
      %r = arith.select %left, %ff, %zero8 : i8
      %b = arith.select %left, %zero8, %ff : i8
      %o0 = arith.muli %p, %c3 : i64
      %o = arith.addi %o0, %c11 : i64
      %q0 = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %r, %q0 : i8, !llvm.ptr
      llvm.store %zero8, %q1 : i8, !llvm.ptr
      llvm.store %b, %q2 : i8, !llvm.ptr
    }
    %id = llvm.call @obj_create(%st, %c0, %buf, %c107) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %idok = arith.cmpi sgt, %id, %c0 : i64
    %a0 = func.call @t_expect(%c0, %idok, %c1) : (i64, i1, i64) -> i64
    %ip = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %e = llvm.call @wallpaper_render_object(%id, %c4, %c4, %ip) : (i64, i64, i64, !llvm.ptr) -> i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %e, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %eok = arith.cmpi eq, %e, %c0 : i64
    %a2 = scf.if %eok -> (i64) {
      %img = llvm.load %ip : !llvm.ptr -> !llvm.ptr
      %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
      %red = arith.constant 4294901760 : i64
      %blue = arith.constant 4278190335 : i64
      %t = arith.constant true
      %ok = scf.for %i = %c0 to %c16 step %c1 iter_args(%k = %t) -> (i1) : i64 {
        %x = arith.remui %i, %c4 : i64
        %l = arith.cmpi ult, %x, %c2 : i64
        %want = arith.select %l, %red, %blue : i64
        %v = func.call @word(%px, %i) : (!llvm.ptr, i64) -> i64
        %eq = arith.cmpi eq, %v, %want : i64
        %k1 = arith.andi %k, %eq : i1
        scf.yield %k1 : i1
      }
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
      %a = func.call @t_expect(%a1, %ok, %c3) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    } else {
      scf.yield %a1 : i64
    }
    // Errors.
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %missing = arith.constant 2147483647 : i64
    %e1 = llvm.call @wallpaper_render_object(%missing, %c4, %c4, %ip) : (i64, i64, i64, !llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %e1, %enoent, %c4) : (i64, i64, i64, i64) -> i64
    %txt = llvm.mlir.addressof @not_image : !llvm.ptr
    %tid = llvm.call @obj_create(%st, %c0, %txt, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e2 = llvm.call @wallpaper_render_object(%tid, %c4, %c4, %ip) : (i64, i64, i64, !llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %a4 = func.call @t_expect_eq(%a3, %e2, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %e3 = llvm.call @wallpaper_render_object(%c0, %c4, %c4, %ip) : (i64, i64, i64, !llvm.ptr) -> i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %e3, %einval, %c6) : (i64, i64, i64, i64) -> i64
    return %a5 : i64
  }

  func.func @test_wallpaper_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c1000 = arith.constant 1000 : i64
    %w = arith.constant 1920 : i64
    %h = arith.constant 1080 : i64
    %big = arith.constant 9223372036854775807 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %dark = layout.constant @SCHEME_DARK
    %groundr = layout.constant @TH_GROUND
    %tintr = layout.constant @TH_VIBRANCY
    %ground = llvm.call @theme_color_of(%dark, %groundr) : (i64, i64) -> i64
    %tint = llvm.call @theme_color_of(%dark, %tintr) : (i64, i64) -> i64
    %r:3 = scf.for %i = %c0 to %c3 step %c1 iter_args(%best = %big, %bf = %big, %e = %c0) -> (i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %img = func.call @render(%w, %h, %dark) : (i64, i64, i64) -> !llvm.ptr
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %ok = llvm.icmp "ne" %img, %z : !llvm.ptr
      %fr = scf.if %ok -> (i64) {
        %f = llvm.call @frost_make(%img, %w, %h, %ground, %tint) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
        %t2 = llvm.call @monotonic_ns() : () -> i64
        llvm.call @scene_image_release(%f) : (!llvm.ptr) -> ()
        %df = arith.subi %t2, %t1 : i64
        scf.yield %df : i64
      } else {
        scf.yield %big : i64
      }
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %best, %dt : i64
      %bf1 = arith.minsi %bf, %fr : i64
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
      %e1 = func.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %b1, %bf1, %e1 : i64, i64, i64
    }
    %m = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %us = arith.divui %r#0, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %mf = llvm.mlir.addressof @m_frost : !llvm.ptr
    llvm.call @puts(%mf) : (!llvm.ptr) -> ()
    %fus = arith.divui %r#1, %c1000 : i64
    llvm.call @putu64(%fus) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    return %r#2 : i64
  }
}
