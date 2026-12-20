// Wallpaper: the desktop's background image, given to the compositor
// (render/compositor.mlir compositor_wallpaper, which also blurs it once
// into the frost of frosted chrome).
//
// Default: "Still Water" (docs/DESIGN.md North Star), a procedural image made
// once per display size and colour scheme: water at rest seen at a low
// angle under a light low over the horizon.  A faint glow lies along the
// horizon (30 % down), the sky above it fades upward, the water below
// reflects it, brightest where the view grazes the surface and fading
// toward the viewer (the way Fresnel reflectance rises at grazing
// angles), with the light's soft path on it; a few large rings spread
// from one drop, drawn as the slopes of a circular wave packet on the
// water plane projected through a pinhole camera, so they flatten into
// ellipses and crowd toward the horizon as real ripples do, lit on the
// faces turned to the light and fading with distance.  Everything is a
// smooth analytic function (@field_row), low in contrast (at most two tone
// steps from TH_GROUND) so frosted chrome and text stay legible.
// Layered soft shapes under a blur (the previous composition) read as
// smudges at this contrast, and domain-warped noise (I. Quílez, "Domain
// warping", iquilezles.org/articles/warp) reads as smoke or marble and
// needs several noise octaves per pixel; shading a height function with
// perspective, as procedural water renderers do (A. Alekseev's
// "Seascape", Shadertoy Ms2SD1, 2014: analytic waves, Fresnel, distance
// fade), gives water from a
// handful of transcendental evaluations per sample.  Two steps keep it
// at about 1/16 of the work per display pixel:
//   1 height field   ceil(w / 4) x ceil(h / 4) samples at pixel centres
//                    of @field_row (f64, the math dialect's libm-free
//                    elementary functions: the same bits on every CPU),
//                    stored as signed heights with 8 fractional bits, one
//                    work.parallel_for iteration per field row
//   2 tone           every display pixel samples the field bilinearly
//                    (pixel centres, clamped at the edges; separable: per
//                    row the two field rows are blended once into a row
//                    buffer, then each pixel blends two of its entries)
//                    to a height with 16 fractional bits, mapped linearly
//                    from the scheme's TH_GROUND (height 0) by the step to
//                    TH_RAISED (WALL_GAIN_SHIFT / WALL_GAIN_SHIFT_LIGHT:
//                    two steps at height 128, extrapolated below 0), so
//                    both schemes follow the tokens; the 8 fractional bits left are
//                    quantised with an R2 ordered dither (M. Roberts, "The
//                    Unreasonable Effectiveness of Quasirandom
//                    Sequences", 2018: threshold frac(x a1 + y a2), a1 =
//                    1/g, a2 = 1/g^2, g the plastic number: a
//                    low-discrepancy pattern like blue noise without a
//                    noise texture), the same threshold for the three
//                    channels so the grain is achromatic
// Low-contrast ramps at 8 bits per channel band visibly on a dark ground
// (a 10-level step spread over hundreds of pixels); quantising the
// sub-level height with a dither turns the bands into invisible grain,
// as Skia dithers gradients before their 8-bit store.  The image is a
// pure function of (w, h, scheme): each field sample is one fixed
// sequence of IEEE operations whatever row worker computes it, and the
// tone pass is integer arithmetic, each band of WALL_BAND rows one
// work.parallel_for iteration with its own row buffer, so frames with
// the wallpaper stay hashable (test_wallpaper_digest).
//
// User wallpaper: any image object of the default store (media/view.mlir
// image_decode: PNG, GIF, JPEG, BMP, QOI, WebP, PPM, TGA; alpha over
// black) scaled to cover the display with Lanczos-3 (media/lanczos.mlir)
// once; the object is read and decoded again only when the display size
// changes (nothing but its id is kept).  A scheme change leaves it as it
// is (the compositor re-tints the frost itself).
//
// API:
//   wallpaper_start() -> 0 | -ENODEV (no display) | -EBUSY (started) |
//       -ENOMEM (no task) | -ENOSPC (display or theme listeners full;
//       the start stays claimed: a listener cannot be taken back).  One
//       start wins (compare-and-swap); -ENODEV and -ENOMEM change
//       nothing.  Installs the chosen
//       wallpaper (settings SET_WALLPAPER; an object that cannot be shown
//       prints "wallpaper: object <id> failed, error N; default shown"
//       and the default is shown) and starts the wallpaper task (batch class,
//       like the compositor's frost builds, so frames and audio keep
//       their latency while it builds), which makes
//       the image again after a display change (compositor_display_listen)
//       and, while the default is shown (chosen, or in place of an object
//       that failed), a scheme change (theme_listen); kmain, after
//       compositor_boot.  A failed install prints
//       "wallpaper: failed, error N".
//   wallpaper_set_object(id) -> 0 | -EINVAL (id <= 0, or not a decodable
//       image) | -ENOENT | -ENOMEM | -ENODEV | -EAGAIN (no store) |
//       settings or store error: shows object id and stores the choice;
//       on an error nothing changed
//   wallpaper_reset() -> 0 | -ENODEV | settings errors | build errors:
//       the default again, stored
//   wallpaper_render_default(w, h, scheme, out) -> 0 | -EINVAL (w or h
//       not 1..LZ_MAX_SIDE) | -ENOMEM | render error: *out = the
//       default's opaque w x h image (one reference)
//   wallpaper_render_object(id, w, h, out) -> 0 | the errors of
//       wallpaper_set_object: *out = object id covering w x h (one
//       reference)
// Concurrency: building and installing hold the module's mutex (the
// display size is read under it too), so the task and the commands
// install in a consistent order at the current size and the last choice
// wins; the listeners only set a pending bit and wake the task.
// Idle costs nothing: the task sleeps until a listener wakes it.
// Costs: default O(w h) (w h / 16 field samples plus one pass over the
// display, both parallel; test_wallpaper_bench), user O(decode +
// Lanczos-3).
// State: @wall_state (guest/layout/wallpaper.mlir), one static instance.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_wallpaper(!llvm.ptr) -> i64
  llvm.func @compositor_display_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @theme_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @theme_scheme() -> i64
  llvm.func @theme_color_of(i64, i64) -> i64
  llvm.func @settings_get(i64) -> i64
  llvm.func @settings_set(i64, i64) -> i64
  llvm.func @scene_image_blank(i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @image_decode(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @lanczos_cover(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64

  llvm.mlir.global internal @wall_state_g(dense<0> : tensor<128xi8>) {alignment = 64 : i64} : !llvm.array<128 x i8>
  llvm.mlir.global internal constant @m_fail("wallpaper: failed, error \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_obj("wallpaper: object \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_objfail(" failed, error \00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_dflt("; default shown\0A\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @m_nl("\0A\00") {alignment = 1 : i64}

  // The composition, in field units (the field's height is 1; x runs to
  // its aspect ratio a), heights in WALL_GAIN units (128: two tone steps):
  //    0 vh     horizon row                                        0.30
  //    1 su     the light's column, of the width                   0.60
  //    2 gu     its horizontal falloff (Gaussian width), of the width  0.55
  //    3 sky    sky height at the horizon                           40
  //    4 skys   its exponential falloff upward                     0.18
  //    5 glow   horizon glow height                                 32
  //    6 glows  its Gaussian half-thickness                        0.05
  //    7 wat    water's sky reflection at the horizon               34
  //    8 wats   its exponential falloff toward the viewer          0.22
  //    9 path   the light's path on the water (relative gain)       0.5
  //   10 paths  its Gaussian width at the horizon, of the width    0.10
  //   11 ripu   the drop's column, of the width                    0.62
  //   12 ripz   the drop's depth on the water plane                 2.4
  //   13 k      ripple wavenumber, 2 pi / wavelength (0.42)        14.96
  //   14 rp     the wave packet's radius on the plane               1.1
  //   15 rs     its Gaussian half-width                            0.75
  //   16 ramp   ripple shading gain                                 46
  //   17 shd    gain of the slopes facing away from the light       0.6
  //   18 depth  water darkening toward the viewer                  -10
  //   19 pathd  the light path's falloff toward the viewer         0.35
  //   20 depthd the darkening's scale                               0.5
  //   21 fade   ripple shading ends fading beyond this depth        1.6
  //   22 pathw  the light path's widening toward the viewer         2.5
  llvm.mlir.global internal constant @wall_water(dense<[
      0.30, 0.60, 0.55, 40.0, 0.18, 32.0, 0.05, 34.0, 0.22, 0.5, 0.10, 0.62,
      2.4, 14.959965017094254, 1.1, 0.75, 46.0, 0.6, -10.0, 0.35, 0.5, 1.6,
      2.5]> : tensor<23xf64>) {alignment = 8 : i64} : !llvm.array<23 x f64>

  func.func private @state() -> !llvm.ptr {
    %s = llvm.mlir.addressof @wall_state_g : !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func private @print_err(%m: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %e : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    return
  }

  //===-- the default: height field -----------------------------------------===//

  // Parameter i of @wall_water.
  func.func private @wp(%i: i64) -> f64 {
    %t = llvm.mlir.addressof @wall_water : !llvm.ptr
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v = llvm.load %p : !llvm.ptr -> f64
    return %v : f64
  }

  // exp(-(d / s)^2) and exp(-d / s).
  func.func private @gauss(%d: f64, %s: f64) -> f64 {
    %q = arith.divf %d, %s : f64
    %q2 = arith.mulf %q, %q : f64
    %n = arith.negf %q2 : f64
    %r = math.exp %n : f64
    return %r : f64
  }
  func.func private @decay(%d: f64, %s: f64) -> f64 {
    %q = arith.divf %d, %s : f64
    %n = arith.negf %q : f64
    %r = math.exp %n : f64
    return %r : f64
  }

  // Field row j of a qw x qh field into row (qw signed words: heights
  // with 8 fractional bits, truncated toward zero), the samples at pixel
  // centres (u, v) in field units (the field's height is 1, its width the
  // aspect ratio a), heights in WALL_GAIN units: the sky's light fading up
  // from the horizon, the horizon glow, and below it the water: the sky
  // reflected (bright at the horizon, where the view grazes the surface:
  // Fresnel), the light's path on it, a slight darkening toward the
  // viewer, and one drop's rings.  The rings live on the water plane: a
  // pixel at depth dv below the horizon sees the plane at Z = 1 / dv,
  // X = (u - ripu a) Z (a pinhole camera one unit above it), so concentric
  // circles there project to ellipses that flatten and crowd toward the
  // horizon.  The surface is a wave packet h(r) = env(r) cos(k r) around
  // the drop at depth ripz; what the eye sees of it is its slope toward
  // the light (dh/dZ ~ env sin(k r) dZ / r: the faces turned to the bright
  // horizon reflect it), softened on the faces turned away (shd) and
  // fading with distance as the view flattens.
  // Every term that depends on v alone (the glow's and sky's falloff, the
  // reflection's, the path's and the darkening's decay, the plane depth Z
  // and the fade) is computed once per row, the same IEEE operations on
  // the same operands as per sample, so the field is bit-identical: per
  // sample there remain the column's Gaussian, and below the horizon the
  // path's Gaussian, the ring envelope's Gaussian, one sine and one square
  // root (from seven exponentials per water sample).
  func.func private @field_row(%qw: i64, %qh: i64, %j: i64, %row: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %half = arith.constant 0.5 : f64
    %k256 = arith.constant 256.0 : f64
    %f0 = arith.constant 0.0 : f64
    %f1 = arith.constant 1.0 : f64
    %eps = arith.constant 1.0e-3 : f64
    %tiny = arith.constant 1.0e-6 : f64
    %k055 = arith.constant 0.55 : f64
    %k045 = arith.constant 0.45 : f64
    %k05 = arith.constant 0.5 : f64
    %k04 = arith.constant 0.4 : f64
    %k06 = arith.constant 0.6 : f64
    %i1 = arith.constant 1 : i64
    %i2 = arith.constant 2 : i64
    %i3 = arith.constant 3 : i64
    %i4 = arith.constant 4 : i64
    %i5 = arith.constant 5 : i64
    %i6 = arith.constant 6 : i64
    %i7 = arith.constant 7 : i64
    %i8 = arith.constant 8 : i64
    %i9 = arith.constant 9 : i64
    %i10 = arith.constant 10 : i64
    %i11 = arith.constant 11 : i64
    %i12 = arith.constant 12 : i64
    %i13 = arith.constant 13 : i64
    %i14 = arith.constant 14 : i64
    %i15 = arith.constant 15 : i64
    %i16 = arith.constant 16 : i64
    %i17 = arith.constant 17 : i64
    %i18 = arith.constant 18 : i64
    %i19 = arith.constant 19 : i64
    %i20 = arith.constant 20 : i64
    %i21 = arith.constant 21 : i64
    %i22 = arith.constant 22 : i64
    %qwf = arith.sitofp %qw : i64 to f64
    %qhf = arith.sitofp %qh : i64 to f64
    %a = arith.divf %qwf, %qhf : f64
    %jf = arith.sitofp %j : i64 to f64
    %jc = arith.addf %jf, %half : f64
    %v = arith.divf %jc, %qhf : f64
    // Row terms.
    %vh = func.call @wp(%c0) : (i64) -> f64
    %su0 = func.call @wp(%i1) : (i64) -> f64
    %gu0 = func.call @wp(%i2) : (i64) -> f64
    %su = arith.mulf %su0, %a : f64
    %gu = arith.mulf %gu0, %a : f64
    %glow = func.call @wp(%i5) : (i64) -> f64
    %glows = func.call @wp(%i6) : (i64) -> f64
    %dh = arith.subf %v, %vh : f64
    %gb = func.call @gauss(%dh, %glows) : (f64, f64) -> f64
    %g0 = arith.mulf %glow, %gb : f64
    %above = arith.cmpf olt, %v, %vh : f64
    scf.if %above {
      // Sky: brightest at the horizon, fading upward.
      %sky = func.call @wp(%i3) : (i64) -> f64
      %skys = func.call @wp(%i4) : (i64) -> f64
      %d = arith.subf %vh, %v : f64
      %e = func.call @decay(%d, %skys) : (f64, f64) -> f64
      %s0 = arith.mulf %sky, %e : f64
      scf.for %i = %c0 to %qw step %c1 : i64 {
        %if = arith.sitofp %i : i64 to f64
        %ic = arith.addf %if, %half : f64
        %u = arith.divf %ic, %qhf : f64
        %du = arith.subf %u, %su : f64
        %lx = func.call @gauss(%du, %gu) : (f64, f64) -> f64
        %g = arith.mulf %g0, %lx : f64
        %l0 = arith.mulf %k045, %lx : f64
        %l = arith.addf %k055, %l0 : f64
        %sv = arith.mulf %s0, %l : f64
        %h = arith.addf %g, %sv : f64
        %hq = arith.mulf %h, %k256 : f64
        %hi = arith.fptosi %hq : f64 to i32
        %p = llvm.getelementptr %row[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %hi, %p : i32, !llvm.ptr
      }
    } else {
      %dv = arith.maximumf %dh, %eps : f64
      // The sky reflected, the light's path, the darkening.
      %wat = func.call @wp(%i7) : (i64) -> f64
      %wats = func.call @wp(%i8) : (i64) -> f64
      %path = func.call @wp(%i9) : (i64) -> f64
      %paths = func.call @wp(%i10) : (i64) -> f64
      %pathd = func.call @wp(%i19) : (i64) -> f64
      %pathw = func.call @wp(%i22) : (i64) -> f64
      %depth = func.call @wp(%i18) : (i64) -> f64
      %depthd = func.call @wp(%i20) : (i64) -> f64
      %we = func.call @decay(%dv, %wats) : (f64, f64) -> f64
      %r0 = arith.mulf %wat, %we : f64
      %pw0 = arith.mulf %pathw, %dv : f64
      %pw1 = arith.addf %f1, %pw0 : f64
      %pw2 = arith.mulf %paths, %a : f64
      %pw = arith.mulf %pw2, %pw1 : f64
      %pc1 = func.call @decay(%dv, %pathd) : (f64, f64) -> f64
      %dd = func.call @decay(%dv, %depthd) : (f64, f64) -> f64
      %dk = arith.subf %f1, %dd : f64
      %dark = arith.mulf %depth, %dk : f64
      // The drop's rings on the plane.
      %ripu = func.call @wp(%i11) : (i64) -> f64
      %ripz = func.call @wp(%i12) : (i64) -> f64
      %k = func.call @wp(%i13) : (i64) -> f64
      %rp = func.call @wp(%i14) : (i64) -> f64
      %rs = func.call @wp(%i15) : (i64) -> f64
      %ramp = func.call @wp(%i16) : (i64) -> f64
      %shd = func.call @wp(%i17) : (i64) -> f64
      %fd = func.call @wp(%i21) : (i64) -> f64
      %z = arith.divf %f1, %dv : f64
      %cu = arith.mulf %ripu, %a : f64
      %dz = arith.subf %z, %ripz : f64
      %z2 = arith.mulf %dz, %dz : f64
      %fz = arith.divf %fd, %z : f64
      %fade = arith.minimumf %fz, %f1 : f64
      scf.for %i = %c0 to %qw step %c1 : i64 {
        %if = arith.sitofp %i : i64 to f64
        %ic = arith.addf %if, %half : f64
        %u = arith.divf %ic, %qhf : f64
        %du = arith.subf %u, %su : f64
        %lx = func.call @gauss(%du, %gu) : (f64, f64) -> f64
        %g = arith.mulf %g0, %lx : f64
        %wl0 = arith.mulf %k05, %lx : f64
        %wl = arith.addf %k05, %wl0 : f64
        %refl0 = arith.mulf %r0, %wl : f64
        %pc0 = func.call @gauss(%du, %pw) : (f64, f64) -> f64
        %pc = arith.mulf %pc0, %pc1 : f64
        %pg0 = arith.mulf %path, %pc : f64
        %pg = arith.addf %f1, %pg0 : f64
        %refl = arith.mulf %refl0, %pg : f64
        %xu = arith.subf %u, %cu : f64
        %x = arith.mulf %xu, %z : f64
        %x2 = arith.mulf %x, %x : f64
        %r2 = arith.addf %x2, %z2 : f64
        %r = math.sqrt %r2 : f64
        %rr = arith.subf %r, %rp : f64
        %env = func.call @gauss(%rr, %rs) : (f64, f64) -> f64
        %kr = arith.mulf %k, %r : f64
        %sn = math.sin %kr : f64
        %rm = arith.maximumf %r, %tiny : f64
        %dir = arith.divf %dz, %rm : f64
        %sa = arith.mulf %env, %sn : f64
        %sb = arith.mulf %sa, %dir : f64
        %lit = arith.cmpf ogt, %sb, %f0 : f64
        %sc = arith.mulf %sb, %shd : f64
        %sr = arith.select %lit, %sb, %sc : f64
        %rl0 = arith.mulf %k06, %lx : f64
        %rl = arith.addf %k04, %rl0 : f64
        %rip0 = arith.mulf %ramp, %sr : f64
        %rip1 = arith.mulf %rip0, %fade : f64
        %rip = arith.mulf %rip1, %rl : f64
        %w0 = arith.addf %refl, %rip : f64
        %w = arith.addf %w0, %dark : f64
        %h = arith.addf %g, %w : f64
        %hq = arith.mulf %h, %k256 : f64
        %hi = arith.fptosi %hq : f64 to i32
        %p = llvm.getelementptr %row[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %hi, %p : i32, !llvm.ptr
      }
    }
    return
  }

  // The height field of a qw x qh field: words at *out (caller frees),
  // one work.parallel_for iteration per row.  0 | -ENOMEM.
  func.func private @height_field(%qw: i64, %qh: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = arith.muli %qw, %qh : i64
    %bytes = arith.muli %n, %c4 : i64
    %fld = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %fld, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      work.parallel_for %c0 to %qh {
      ^bb0(%j: i64):
        %o = arith.muli %j, %qw : i64
        %row = llvm.getelementptr %fld[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        func.call @field_row(%qw, %qh, %j, %row) : (i64, i64, i64, !llvm.ptr) -> ()
        work.parallel_yield
      }
      llvm.store %fld, %out : !llvm.ptr, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  //===-- the default: tone -------------------------------------------------===//

  // Bilinear sample position of destination index i of n over a source of
  // m samples (pixel centres, 8 fractional bits, clamped): i0 | i1 << 24 |
  // weight of i1 << 48.
  func.func private @sample_at(%i: i64, %n: i64, %m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    // f = ((2 i + 1) m / (2 n) - 1/2) * 256, shifted by one sample so it
    // is never negative.
    %i2 = arith.muli %i, %c2 : i64
    %i21 = arith.addi %i2, %c1 : i64
    %a = arith.muli %i21, %m : i64
    %a1 = arith.muli %a, %c128 : i64
    %q = arith.divsi %a1, %n : i64
    %f = arith.addi %q, %c128 : i64
    %ip = arith.shrsi %f, %c8 : i64
    %i0r = arith.subi %ip, %c1 : i64
    %w = arith.andi %f, %c255 : i64
    %last = arith.subi %m, %c1 : i64
    %i0a = arith.maxsi %i0r, %c0 : i64
    %i0 = arith.minsi %i0a, %last : i64
    %i1r = arith.addi %i0r, %c1 : i64
    %i1a = arith.maxsi %i1r, %c0 : i64
    %i1 = arith.minsi %i1a, %last : i64
    %s1 = arith.shli %i1, %c24 : i64
    %s2 = arith.shli %w, %c48 : i64
    %v0 = arith.ori %i0, %s1 : i64
    %v = arith.ori %v0, %s2 : i64
    return %v : i64
  }

  // Signed height (8 fractional bits) of field word p[i].
  func.func private @hgt(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v32 = llvm.load %q : !llvm.ptr -> i32
    %h = arith.extsi %v32 : i32 to i64
    return %h : i64
  }

  // One channel: base g (8 bits) plus the signed height t (16 fractional
  // bits) times the step d, scaled down by shift, plus the dither
  // threshold th (0..255), quantised to 8 bits.
  func.func private @chan_at(%g8: i64, %d: i64, %shift: i64, %t: i64, %th: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %m = arith.muli %t, %d : i64
    %ms = arith.shrsi %m, %shift : i64
    %v0 = arith.addi %g8, %ms : i64
    %v1 = arith.addi %v0, %th : i64
    %v2 = arith.shrsi %v1, %c8 : i64
    %v3 = arith.maxsi %v2, %c0 : i64
    %v = arith.minsi %v3, %c255 : i64
    return %v : i64
  }

  // Display rows [y0, y1) (w pixels each from out) from the qw x qh
  // field: per row the two field rows blended vertically into vrow (qw
  // signed words, height with 16 fractional bits), then each pixel
  // blended horizontally (cols), toned and dithered.  tn: @wall_tone.
  func.func private @tone_band(%fld: !llvm.ptr, %qw: i64, %qh: i64, %h: i64, %y0: i64, %y1: i64, %cols: !llvm.ptr, %w: i64, %out: !llvm.ptr, %vrow: !llvm.ptr, %tn: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %c256 = arith.constant 256 : i64
    %m24 = arith.constant 16777215 : i64
    %m16 = arith.constant 65535 : i64
    %opaque = arith.constant 4278190080 : i64
    %shift = layout.load %tn, @wall_tone::@shift : !llvm.ptr -> i64
    %ax = layout.constant @WALL_R2_X
    %ay = layout.constant @WALL_R2_Y
    %g0 = layout.load %tn, @wall_tone::@g[%c0] : !llvm.ptr -> i64
    %g1 = layout.load %tn, @wall_tone::@g[%c1] : !llvm.ptr -> i64
    %g2 = layout.load %tn, @wall_tone::@g[%c2] : !llvm.ptr -> i64
    %d0 = layout.load %tn, @wall_tone::@d[%c0] : !llvm.ptr -> i64
    %d1 = layout.load %tn, @wall_tone::@d[%c1] : !llvm.ptr -> i64
    %d2 = layout.load %tn, @wall_tone::@d[%c2] : !llvm.ptr -> i64
    %g08 = arith.shli %g0, %c8 : i64
    %g18 = arith.shli %g1, %c8 : i64
    %g28 = arith.shli %g2, %c8 : i64
    scf.for %y = %y0 to %y1 step %c1 : i64 {
      %sy = func.call @sample_at(%y, %h, %qh) : (i64, i64, i64) -> i64
      %ya = arith.andi %sy, %m24 : i64
      %yb0 = arith.shrui %sy, %c24 : i64
      %yb = arith.andi %yb0, %m24 : i64
      %wy = arith.shrui %sy, %c48 : i64
      %wy0 = arith.subi %c256, %wy : i64
      %ra = arith.muli %ya, %qw : i64
      %rb = arith.muli %yb, %qw : i64
      scf.for %i = %c0 to %qw step %c1 : i64 {
        %ia = arith.addi %ra, %i : i64
        %ib = arith.addi %rb, %i : i64
        %ha = func.call @hgt(%fld, %ia) : (!llvm.ptr, i64) -> i64
        %hb = func.call @hgt(%fld, %ib) : (!llvm.ptr, i64) -> i64
        %pa = arith.muli %ha, %wy0 : i64
        %pb = arith.muli %hb, %wy : i64
        %v = arith.addi %pa, %pb : i64
        %v32 = arith.trunci %v : i64 to i32
        %vp = llvm.getelementptr %vrow[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v32, %vp : i32, !llvm.ptr
      }
      %dy = arith.muli %y, %ay : i64
      %ro = arith.muli %y, %w : i64
      scf.for %x = %c0 to %w step %c1 : i64 {
        %cp = llvm.getelementptr %cols[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %sx = llvm.load %cp : !llvm.ptr -> i64
        %xa = arith.andi %sx, %m24 : i64
        %xb0 = arith.shrui %sx, %c24 : i64
        %xb = arith.andi %xb0, %m24 : i64
        %wx = arith.shrui %sx, %c48 : i64
        %wx0 = arith.subi %c256, %wx : i64
        %pa = llvm.getelementptr %vrow[%xa] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %pb = llvm.getelementptr %vrow[%xb] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %va32 = llvm.load %pa : !llvm.ptr -> i32
        %vb32 = llvm.load %pb : !llvm.ptr -> i32
        %va = arith.extsi %va32 : i32 to i64
        %vb = arith.extsi %vb32 : i32 to i64
        %ma = arith.muli %va, %wx0 : i64
        %mb = arith.muli %vb, %wx : i64
        %hq = arith.addi %ma, %mb : i64
        %t = arith.shrsi %hq, %c8 : i64
        %dx = arith.muli %x, %ax : i64
        %dxy = arith.addi %dx, %dy : i64
        %dm = arith.andi %dxy, %m16 : i64
        %th = arith.shrui %dm, %c8 : i64
        %r = func.call @chan_at(%g08, %d0, %shift, %t, %th) : (i64, i64, i64, i64, i64) -> i64
        %g = func.call @chan_at(%g18, %d1, %shift, %t, %th) : (i64, i64, i64, i64, i64) -> i64
        %b = func.call @chan_at(%g28, %d2, %shift, %t, %th) : (i64, i64, i64, i64, i64) -> i64
        %rs = arith.shli %r, %c16 : i64
        %gs = arith.shli %g, %c8 : i64
        %p0 = arith.ori %opaque, %rs : i64
        %p1 = arith.ori %p0, %gs : i64
        %p2 = arith.ori %p1, %b : i64
        %pw = arith.trunci %p2 : i64 to i32
        %oi = arith.addi %ro, %x : i64
        %op = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %pw, %op : i32, !llvm.ptr
      }
    }
    return
  }

  // Channel k (0 r, 1 g, 2 b) of opaque colour c.
  func.func private @chan(%c: i64, %k: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %sh0 = arith.subi %c2, %k : i64
    %sh = arith.muli %sh0, %c8 : i64
    %v = arith.shrui %c, %sh : i64
    %r = arith.andi %v, %c255 : i64
    return %r : i64
  }

  func.func private @side_ok(%v: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %max = layout.constant @LZ_MAX_SIDE
    %a = arith.cmpi sge, %v, %c1 : i64
    %b = arith.cmpi sle, %v, %max : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  func.func @wallpaper_render_default(%w: i64, %h: i64, %scheme: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %wok = func.call @side_ok(%w) : (i64) -> i1
    %hok = func.call @side_ok(%h) : (i64) -> i1
    %ok = arith.andi %wok, %hok : i1
    cf.cond_br %ok, ^field, ^out(%einval : i64)
  ^field:
    %q = layout.constant @WALL_FIELD_DIV
    %qm = arith.subi %q, %c1 : i64
    %w3 = arith.addi %w, %qm : i64
    %h3 = arith.addi %h, %qm : i64
    %qw = arith.divsi %w3, %q : i64
    %qh = arith.divsi %h3, %q : i64
    %fp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %fe = func.call @height_field(%qw, %qh, %fp) : (i64, i64, !llvm.ptr) -> i64
    %fok = arith.cmpi eq, %fe, %c0 : i64
    cf.cond_br %fok, ^image, ^out(%fe : i64)
  ^image:
    %fld = llvm.load %fp : !llvm.ptr -> !llvm.ptr
    %img = llvm.call @scene_image_blank(%w, %h, %c1) : (i64, i64, i64) -> !llvm.ptr
    %cb = arith.muli %w, %c8 : i64
    %cols = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    // One row buffer of qw words per band of WALL_BAND rows.
    %band = layout.constant @WALL_BAND
    %bm = arith.subi %band, %c1 : i64
    %hb = arith.addi %h, %bm : i64
    %nbands = arith.divsi %hb, %band : i64
    %c4 = arith.constant 4 : i64
    %vq = arith.muli %qw, %c4 : i64
    %vb = arith.muli %nbands, %vq : i64
    %vrows = llvm.call @alloc(%vb) : (i64) -> !llvm.ptr
    %ni = llvm.icmp "eq" %img, %z : !llvm.ptr
    %nc = llvm.icmp "eq" %cols, %z : !llvm.ptr
    %nv = llvm.icmp "eq" %vrows, %z : !llvm.ptr
    %nb0 = arith.ori %ni, %nc : i1
    %nb = arith.ori %nb0, %nv : i1
    cf.cond_br %nb, ^nomem(%img : !llvm.ptr), ^tone
  ^nomem(%fimg: !llvm.ptr):
    llvm.call @scene_image_release(%fimg) : (!llvm.ptr) -> ()
    llvm.call @free(%vrows) : (!llvm.ptr) -> ()
    llvm.call @free(%cols) : (!llvm.ptr) -> ()
    llvm.call @free(%fld) : (!llvm.ptr) -> ()
    cf.br ^out(%enomem : i64)
  ^tone:
    %tsz = layout.size @wall_tone
    %tn = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %groundr = layout.constant @TH_GROUND
    %raisedr = layout.constant @TH_RAISED
    %ground = llvm.call @theme_color_of(%scheme, %groundr) : (i64, i64) -> i64
    %raised = llvm.call @theme_color_of(%scheme, %raisedr) : (i64, i64) -> i64
    scf.for %k = %c0 to %c3 step %c1 : i64 {
      %gk = func.call @chan(%ground, %k) : (i64, i64) -> i64
      %rk = func.call @chan(%raised, %k) : (i64, i64) -> i64
      %dk = arith.subi %rk, %gk : i64
      layout.store %gk, %tn, @wall_tone::@g[%k] : i64, !llvm.ptr
      layout.store %dk, %tn, @wall_tone::@d[%k] : i64, !llvm.ptr
    }
    %lightsc = layout.constant @SCHEME_LIGHT
    %islight = arith.cmpi eq, %scheme, %lightsc : i64
    %shd = layout.constant @WALL_GAIN_SHIFT
    %shl = layout.constant @WALL_GAIN_SHIFT_LIGHT
    %shift = arith.select %islight, %shl, %shd : i64
    layout.store %shift, %tn, @wall_tone::@shift : i64, !llvm.ptr
    scf.for %x = %c0 to %w step %c1 : i64 {
      %s = func.call @sample_at(%x, %w, %qw) : (i64, i64, i64) -> i64
      %cp = llvm.getelementptr %cols[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %s, %cp : i64, !llvm.ptr
    }
    %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    work.parallel_for %c0 to %nbands {
    ^bb0(%k: i64):
      %y0 = arith.muli %k, %band : i64
      %ye = arith.addi %y0, %band : i64
      %y1 = arith.minsi %ye, %h : i64
      %vo = arith.muli %k, %qw : i64
      %vr = llvm.getelementptr %vrows[%vo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      func.call @tone_band(%fld, %qw, %qh, %h, %y0, %y1, %cols, %w, %px, %vr, %tn) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      work.parallel_yield
    }
    llvm.call @free(%vrows) : (!llvm.ptr) -> ()
    llvm.call @free(%cols) : (!llvm.ptr) -> ()
    llvm.call @free(%fld) : (!llvm.ptr) -> ()
    llvm.store %img, %out : !llvm.ptr, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  //===-- user wallpaper ----------------------------------------------------===//

  func.func @wallpaper_render_object(%id: i64, %w: i64, %h: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %eio = arith.constant -5 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %wok = func.call @side_ok(%w) : (i64) -> i1
    %hok = func.call @side_ok(%h) : (i64) -> i1
    %pos = arith.cmpi sgt, %id, %c0 : i64
    %ok0 = arith.andi %wok, %hok : i1
    %ok = arith.andi %ok0, %pos : i1
    cf.cond_br %ok, ^store, ^out(%einval : i64)
  ^store:
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %nost, ^out(%eagain : i64), ^size
  ^size:
    %n = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
    %neg = arith.cmpi slt, %n, %c0 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %e0 = arith.select %empty, %einval, %n : i64
    %stop = arith.ori %neg, %empty : i1
    cf.cond_br %stop, ^out(%e0 : i64), ^read
  ^read:
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %z : !llvm.ptr
    cf.cond_br %nobuf, ^out(%enomem : i64), ^got
  ^got:
    %rd = llvm.call @obj_read(%st, %id, %c0, %buf, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %short = arith.cmpi ne, %rd, %n : i64
    %rneg = arith.cmpi slt, %rd, %c0 : i64
    %re = arith.select %rneg, %rd, %eio : i64
    cf.cond_br %short, ^freebuf(%re : i64), ^decode
  ^decode:
    %info = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %de = llvm.call @image_decode(%buf, %n, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %dok = arith.cmpi eq, %de, %c0 : i64
    cf.cond_br %dok, ^scale, ^out(%de : i64)
  ^scale:
    %src = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
    %swp = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %shp = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %sw = llvm.load %swp : !llvm.ptr -> i64
    %sh = llvm.load %shp : !llvm.ptr -> i64
    %img = llvm.call @scene_image_blank(%w, %h, %c1) : (i64, i64, i64) -> !llvm.ptr
    %noimg = llvm.icmp "eq" %img, %z : !llvm.ptr
    cf.cond_br %noimg, ^freesrc(%enomem : i64), ^cover
  ^cover:
    %dst = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    %le = llvm.call @lanczos_cover(%src, %sw, %sh, %dst, %w, %h) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %lok = arith.cmpi eq, %le, %c0 : i64
    scf.if %lok {
      llvm.store %img, %out : !llvm.ptr, !llvm.ptr
    } else {
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    }
    cf.br ^freesrc(%le : i64)
  ^freesrc(%se: i64):
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    cf.br ^out(%se : i64)
  ^freebuf(%be: i64):
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^out(%be : i64)
  ^out(%e: i64):
    return %e : i64
  }

  //===-- installing --------------------------------------------------------===//

  // Under the mutex: builds the chosen wallpaper for the display and gives
  // it to the compositor.  An object that fails falls back to the default
  // (printed).  0 | error.
  func.func private @install() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %se = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %se, %c0 : i64
    cf.cond_br %sok, ^build, ^out(%se : i64)
  ^build:
    %w = llvm.load %wp : !llvm.ptr -> i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %kw = layout.constant @SET_WALLPAPER
    %id = llvm.call @settings_get(%kw) : (i64) -> i64
    %imgp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %user = arith.cmpi sgt, %id, %c0 : i64
    %ue = scf.if %user -> (i64) {
      %e = func.call @wallpaper_render_object(%id, %w, %h, %imgp) : (i64, i64, i64, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @m_obj : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @putu64(%id) : (i64) -> ()
        %mf = llvm.mlir.addressof @m_objfail : !llvm.ptr
        func.call @print_err(%mf, %e) : (!llvm.ptr, i64) -> ()
        %md = llvm.mlir.addressof @m_dflt : !llvm.ptr
        llvm.call @puts(%md) : (!llvm.ptr) -> ()
      }
      scf.yield %e : i64
    } else {
      %one = arith.constant 1 : i64
      scf.yield %one : i64
    }
    %need = arith.cmpi ne, %ue, %c0 : i64
    // The default stands in for a user object that failed too: a scheme
    // change must rebuild it (wall_main reads @dflt).
    %st = func.call @state() : () -> !llvm.ptr
    %nd = arith.extui %need : i1 to i64
    layout.store %nd, %st, @wall_state::@dflt atomic release : i64, !llvm.ptr
    %e2 = scf.if %need -> (i64) {
      %scheme = llvm.call @theme_scheme() : () -> i64
      %e = func.call @wallpaper_render_default(%w, %h, %scheme, %imgp) : (i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %ok = arith.cmpi eq, %e2, %c0 : i64
    cf.cond_br %ok, ^give, ^out(%e2 : i64)
  ^give:
    %img = llvm.load %imgp : !llvm.ptr -> !llvm.ptr
    %ce = llvm.call @compositor_wallpaper(%img) : (!llvm.ptr) -> i64
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    cf.br ^out(%ce : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func private @install_locked(%st: !llvm.ptr) -> i64 {
    %mu = layout.addr %st, @wall_state::@mu : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    %e = func.call @install() : () -> i64
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    return %e : i64
  }

  func.func private @report_fail(%e: i64) {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_fail : !llvm.ptr
      func.call @print_err(%m, %e) : (!llvm.ptr, i64) -> ()
      %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
      llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    }
    return
  }

  // Listeners (other tasks): mark the work and wake the task.
  func.func private @poke(%bit: i64) {
    %st = func.call @state() : () -> !llvm.ptr
    %pp = layout.addr %st, @wall_state::@pending : !llvm.ptr
    %old = llvm.atomicrmw _or %pp, %bit acq_rel : !llvm.ptr, i64
    %wk = layout.addr %st, @wall_state::@wake : !llvm.ptr
    %c0 = arith.constant 0 : i64
    work.wake %wk, %c0
    return
  }

  func.func private @on_display(%ctx: !llvm.ptr, %w: i64, %h: i64, %scale: i64) {
    %b = layout.constant @WALL_PEND_DISPLAY
    func.call @poke(%b) : (i64) -> ()
    return
  }

  func.func private @on_scheme(%ctx: !llvm.ptr, %scheme: i64) {
    %b = layout.constant @WALL_PEND_SCHEME
    func.call @poke(%b) : (i64) -> ()
    return
  }

  // The wallpaper task: sleeps until a listener pokes it, then makes the
  // image again when the display changed, or the scheme changed and the
  // default is shown.  The wake object is re-armed before the pending
  // bits are taken, so a poke after the take ends the next wait.
  func.func private @wall_main(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %wk = layout.addr %st, @wall_state::@wake : !llvm.ptr
    %pp = layout.addr %st, @wall_state::@pending : !llvm.ptr
    %bd = layout.constant @WALL_PEND_DISPLAY
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      llvm.call @wait_reset(%wk) : (!llvm.ptr) -> ()
      %p = llvm.atomicrmw xchg %pp, %c0 acq_rel : !llvm.ptr, i64
      %none = arith.cmpi eq, %p, %c0 : i64
      scf.if %none {
        %v = work.wait %wk
      } else {
        %d0 = arith.andi %p, %bd : i64
        %disp = arith.cmpi ne, %d0, %c0 : i64
        // A scheme change matters only for the default (shown as the
        // choice, or in place of an object that failed).
        %df = layout.load %st, @wall_state::@dflt atomic acquire : !llvm.ptr -> i64
        %dflt = arith.cmpi ne, %df, %c0 : i64
        %redo = arith.ori %disp, %dflt : i1
        scf.if %redo {
          %e = func.call @install_locked(%st) : (!llvm.ptr) -> i64
          func.call @report_fail(%e) : (i64) -> ()
        }
      }
      scf.yield
    }
    return %c0 : i64
  }

  func.func @wallpaper_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    // One start wins; a start that fails before anything is registered
    // gives the claim back.
    %sp = layout.addr %st, @wall_state::@started : !llvm.ptr
    %x = llvm.cmpxchg %sp, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %won, ^size, ^out(%ebusy : i64)
  ^size:
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %se = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %se, %c0 : i64
    cf.cond_br %sok, ^spawn, ^release(%se : i64)
  ^spawn:
    %t = work.spawn @wall_main(%st) batch
    %not = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %not, ^release(%enomem : i64), ^listen
  ^release(%e0: i64):
    layout.store %c0, %st, @wall_state::@started atomic release : i64, !llvm.ptr
    cf.br ^out(%e0 : i64)
  ^listen:
    layout.store %t, %st, @wall_state::@task : !llvm.ptr, !llvm.ptr
    %fd = work.fn_addr @on_display
    %ld = llvm.call @compositor_display_listen(%fd, %z) : (!llvm.ptr, !llvm.ptr) -> i64
    %ldok = arith.cmpi eq, %ld, %c0 : i64
    cf.cond_br %ldok, ^theme, ^out(%ld : i64)
  ^theme:
    %fs = work.fn_addr @on_scheme
    %lt = llvm.call @theme_listen(%fs, %z) : (!llvm.ptr, !llvm.ptr) -> i64
    %ltok = arith.cmpi eq, %lt, %c0 : i64
    cf.cond_br %ltok, ^first, ^out(%lt : i64)
  ^first:
    %e = func.call @install_locked(%st) : (!llvm.ptr) -> i64
    func.call @report_fail(%e) : (i64) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @wallpaper_set_object(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %pos = arith.cmpi sgt, %id, %c0 : i64
    cf.cond_br %pos, ^lock, ^out(%einval : i64)
  ^lock:
    // The size is read under the mutex: a display change the task
    // installs before this one is not undone by an image of the old size.
    %st = func.call @state() : () -> !llvm.ptr
    %mu = layout.addr %st, @wall_state::@mu : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %se = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %se, %c0 : i64
    cf.cond_br %sok, ^render, ^unlock(%se : i64)
  ^unlock(%ue: i64):
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    cf.br ^out(%ue : i64)
  ^render:
    %w = llvm.load %wp : !llvm.ptr -> i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %imgp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %re = func.call @wallpaper_render_object(%id, %w, %h, %imgp) : (i64, i64, i64, !llvm.ptr) -> i64
    %rok = arith.cmpi eq, %re, %c0 : i64
    %r = scf.if %rok -> (i64) {
      %img = llvm.load %imgp : !llvm.ptr -> !llvm.ptr
      %kw = layout.constant @SET_WALLPAPER
      %pe = llvm.call @settings_set(%kw, %id) : (i64, i64) -> i64
      %pok = arith.cmpi eq, %pe, %c0 : i64
      %ce = scf.if %pok -> (i64) {
        %x = llvm.call @compositor_wallpaper(%img) : (!llvm.ptr) -> i64
        layout.store %c0, %st, @wall_state::@dflt atomic release : i64, !llvm.ptr
        scf.yield %x : i64
      } else {
        scf.yield %pe : i64
      }
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
      scf.yield %ce : i64
    } else {
      scf.yield %re : i64
    }
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @wallpaper_reset() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %se = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %se, %c0 : i64
    cf.cond_br %sok, ^lock, ^out(%se : i64)
  ^lock:
    %st = func.call @state() : () -> !llvm.ptr
    %mu = layout.addr %st, @wall_state::@mu : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    %kw = layout.constant @SET_WALLPAPER
    %pe = llvm.call @settings_set(%kw, %c0) : (i64, i64) -> i64
    %pok = arith.cmpi eq, %pe, %c0 : i64
    %r = scf.if %pok -> (i64) {
      %e = func.call @install() : () -> i64
      scf.yield %e : i64
    } else {
      scf.yield %pe : i64
    }
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }
}
