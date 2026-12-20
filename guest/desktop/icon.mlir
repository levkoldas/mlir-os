// Desktop icons: an SVG 2 path data engine and the desktop's icon set.
//
// Path data (SVG 2, section 9.3 "Path data", the grammar of 9.3.9): the
// commands M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a and Z/z, absolute
// (upper case) and relative to the current point (lower case), with
// implicit repetition (further argument sets after a command repeat it; a
// moveto's further pairs are line-tos, relative after m), numbers in the
// SVG grammar (sign, digits, fraction, exponent: "M.5.5" is two numbers,
// "1-2" too), arc flags as single 0 / 1 characters needing no separator,
// whitespace and an optional comma between arguments.  Each number is
// converted by lib/parse/decbin.mlir f64_parse (Eisel-Lemire, correctly
// rounded).  S and T reflect the previous segment's last control point
// about the current point when that segment was a C/S (resp. Q/T), else
// use the current point (9.3.6, 9.3.7).  After Z the current point is the
// subpath's start, and a drawing command that follows without a moveto
// starts a new subpath there (9.3.4).
//
// Elliptical arcs (9.3.8 and the implementation notes, SVG 2 appendix
// "Implementation Notes", B.2.4-B.2.5, the conversion from endpoint to
// centre parameterization): identical endpoints omit the arc; a zero
// radius makes it a line-to; negative radii are taken absolute; radii too
// small for the endpoints are scaled up by sqrt(Lambda), Lambda = x1'^2 /
// rx^2 + y1'^2 / ry^2.  The centre follows from the large-arc and sweep
// flags (the + sign when they differ); the arc then runs on the unit
// circle from u to v in the sweep direction (positive angles, clockwise on
// a y-down screen, for sweep = 1) and is mapped back by the ellipse's
// affine map (centre, radii, x-axis rotation phi: cos / sin of phi, the
// only trigonometry).  It is cut into pieces of at most 90 degrees without
// computing an angle (the guest has no atan2): an arc beyond a half turn
// first takes the half turn u -> -u as two quarter pieces (the quarter
// point is u turned by 90 degrees), and an arc below a half turn is one
// piece when u . v >= 0, else two at the bisector (u + v) / |u + v|.  Each
// piece from a to b (angle theta, cos theta = a . b) is the cubic
// a, a + k t(a), b - k t(b), b with t the unit tangent in the sweep
// direction and k = 4/3 tan(theta / 4) (radial error below 2.7e-4 of the
// radius for a quarter: G. Maisonobe, "Drawing an elliptical arc using
// polylines, quadratic or cubic Bezier curves", 2003; the same
// construction as kurbo's Arc::append_iter and Skia's SkPath::arcTo
// conic-to-cubic path), tan(theta / 4) = sin(theta / 2) / (1 + cos(theta
// / 2)) from the half-angle formulas, so only square roots are taken.
//
// Icons: the desktop's set is Lucide 1.94.0 (https://lucide.dev, ISC;
// the icons derived from Feather MIT: guest/desktop/LICENSE-Lucide), 24 x
// 24 unit stroke icons with stroke width 2 and round caps and joins, the
// style docs/DESIGN.md asks for and the pen render/path.mlir strokes with.
// tools/icons.py regenerates the table below from the release: each icon
// is one path data string (basic shapes as their SVG 2 equivalent paths).
// icon_path parses an icon at a device pixel size (scale px / 24) into a
// render/path.mlir path and caches it per (icon, px, stroke hint): the
// hint offsets the geometry by half a pixel when the stroke width rounds
// to an odd number of device pixels, so the grid's integer coordinates
// (where Lucide puts its straight strokes) land on pixel centres and an
// odd-width stroke covers whole pixels (the half-pixel rule of the Cairo
// FAQ, "How do I draw a sharp, single-pixel-wide line?"; Skia and Chromium
// leave the snapping to the caller the same way).  The display scale is
// part of px (logical size times compositor_scale()).
//
// Cache: ICON_CACHE (64) entries, least recently used replaced, looked up
// by a linear scan of 64 keys (1.5 KiB: one scan costs less than a hash
// probe sequence would save at this size; LRU as in Skia's
// SkResourceCache and Chromium's cc::ImageDecodeCache, bounded by count
// since an icon path is a few hundred bytes).  Entries hold one path
// reference; a caller gets its own, so a replaced path lives on in the
// scenes that use it.  A miss parses outside the lock and inserts after;
// a racing builder of the same key finds the other's entry and drops its
// copy.
//
//   svg_path_parse(path, d, len, scale, ox, oy) -> 0 | -EINVAL | -ENOMEM
//       appends the path data d[0, len) to path (render/path.mlir) mapped
//       by x' = scale x + ox, y' = scale y + oy.  -EINVAL: path null, len
//       < 0, d null with len > 0, or a syntax error (data not starting
//       with a moveto, a bad command letter, number or flag, a comma not
//       followed by an argument); the segments before the error are in
//       the path, as SVG 2 renders the path up to the error (9.5.4).
//       Empty data (whitespace only) appends nothing.  O(len).
//   icon_path(name, len, px, stroke_w, out) -> 0 | -ENOENT (no icon of
//       that name) | -EINVAL (out or name null, len < 0, px outside 1..ICON_PX_MAX,
//       stroke_w not in (0, px]) | -ENOMEM
//       *out = the icon in the box [0, px) x [0, px) of device pixels for
//       a stroke of stroke_w device pixels: a path reference the caller
//       releases (path_release) and must not modify.  O(64) on a hit,
//       O(icon data) on a miss.  Any task context (allocates; not from an
//       interrupt handler).
//   icon_add(scene, name, len, x, y, px, stroke_w, color) -> id |
//       -ENOENT | -EINVAL | -ENOMEM | -ENOSPC (fewer than 3 free commands)
//       adds the icon stroked with stroke_w device pixels in color
//       (premultiplied ARGB, e.g. theme_color(TH_INK1)) with its box's
//       top-left corner at device pixel (x, y): a transform push
//       translating by (x, y) (the returned id: scene_set_transform moves
//       the icon), the path command (id + 1: scene_set_color recolours
//       it) and the pop (id + 2).  On -ENOMEM the scene keeps an empty
//       transform group.  O(icon_path + path flattening).
//   icon_add_svg(scene, d, len, x, y, px, stroke_w, color) -> id | -EINVAL
//       (as icon_path's arguments, or d not path data) | -ENOMEM | -ENOSPC
//       icon_add for SVG path data on the 24-unit grid (an app's own icon,
//       desk_app_register), parsed each time (not cached)
//
// Icon names (tools/icons.py): activity, alert, arrow-down, arrow-up,
// bell, bell-off, check, chevron-down, chevron-left, chevron-right,
// chevron-up, clock, close, cpu, image, info, lock, memory, monitor, moon,
// network, network-off, plug, power, prompt, search, settings, store, sun,
// unlock, volume, volume-1, volume-2, volume-mute, workspaces.
//
// State: the cache (@icon_cache, guest/layout/icon.mlir), one static
// instance behind a spinlock; the icon table is read-only.
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @f64_parse(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @path_new() -> !llvm.ptr
  llvm.func @path_retain(!llvm.ptr)
  llvm.func @path_release(!llvm.ptr)
  llvm.func @path_move_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_line_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_quad_to(!llvm.ptr, f32, f32, f32, f32) -> i64
  llvm.func @path_cubic_to(!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
  llvm.func @path_close(!llvm.ptr) -> i64
  llvm.func @scene_push_transform(!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
  llvm.func @scene_pop_transform(!llvm.ptr) -> i64
  llvm.func @scene_add_path(!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)

  // @icon_cache
  llvm.mlir.global internal @cache(dense<0> : tensor<194xi64>) {alignment = 64 : i64} : !llvm.array<194 x i64>

  // BEGIN tools/icons.py (Lucide 1.94.0; ring0 name <- Lucide name:
  // activity <- activity, alert <- triangle-alert, arrow-down <- arrow-down,
  // arrow-up <- arrow-up, bell <- bell, bell-off <- bell-off, check <- check,
  // chevron-down <- chevron-down, chevron-left <- chevron-left,
  // chevron-right <- chevron-right, chevron-up <- chevron-up, clock <- clock,
  // close <- x, cpu <- cpu, image <- image, info <- info, lock <- lock,
  // memory <- memory-stick, monitor <- monitor, moon <- moon,
  // network <- network, network-off <- unplug, plug <- plug, power <- power,
  // prompt <- terminal, search <- search, settings <- settings,
  // store <- database, sun <- sun, unlock <- lock-open, volume <- volume,
  // volume-1 <- volume-1, volume-2 <- volume-2, volume-mute <- volume-x,
  // workspaces <- layout-grid)
  llvm.mlir.global internal constant @icon_count(35 : i64) : i64
  llvm.mlir.global internal constant @icon_names("activityalertarrow-downarrow-upbellbell-offcheckchevron-downchevron-leftchevron-rightchevron-upclockclosecpuimageinfolockmemorymonitormoonnetworknetwork-offplugpowerpromptsearchsettingsstoresununlockvolumevolume-1volume-2volume-muteworkspaces")
  llvm.mlir.global internal constant @icon_data("M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2M21.73 18l-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3M12 9v4M12 17h.01M12 5v14M19 12l-7 7-7-7M5 12l7-7 7 7M12 19V5M10.268 21a2 2 0 0 0 3.464 0M3.262 15.326A1 1 0 0 0 4 17h16a1 1 0 0 0 .74-1.673C19.41 13.956 18 12.499 18 8A6 6 0 0 0 6 8c0 4.499-1.411 5.956-2.738 7.326M10.268 21a2 2 0 0 0 3.464 0M17 17H4a1 1 0 0 1-.74-1.673C4.59 13.956 6 12.499 6 8a6 6 0 0 1 .258-1.742M2 2l20 20M8.668 3.01A6 6 0 0 1 18 8c0 2.687.77 4.653 1.707 6.05M20 6 9 17l-5-5M6 9l6 6 6-6M15 18l-6-6 6-6M9 18l6-6-6-6M18 15l-6-6-6 6M22 12A10 10 0 0 1 12 22A10 10 0 0 1 2 12A10 10 0 0 1 12 2A10 10 0 0 1 22 12ZM12 6v6l4 2M18 6 6 18M6 6l12 12M12 20v2M12 2v2M17 20v2M17 2v2M2 12h2M2 17h2M2 7h2M20 12h2M20 17h2M20 7h2M7 20v2M7 2v2M6 4H18A2 2 0 0 1 20 6V18A2 2 0 0 1 18 20H6A2 2 0 0 1 4 18V6A2 2 0 0 1 6 4ZM9 8H15A1 1 0 0 1 16 9V15A1 1 0 0 1 15 16H9A1 1 0 0 1 8 15V9A1 1 0 0 1 9 8ZM5 3H19A2 2 0 0 1 21 5V19A2 2 0 0 1 19 21H5A2 2 0 0 1 3 19V5A2 2 0 0 1 5 3ZM11 9A2 2 0 0 1 9 11A2 2 0 0 1 7 9A2 2 0 0 1 9 7A2 2 0 0 1 11 9ZM21 15l-3.086-3.086a2 2 0 0 0-2.828 0L6 21M22 12A10 10 0 0 1 12 22A10 10 0 0 1 2 12A10 10 0 0 1 12 2A10 10 0 0 1 22 12ZM12 16v-4M12 8h.01M5 11H19A2 2 0 0 1 21 13V20A2 2 0 0 1 19 22H5A2 2 0 0 1 3 20V13A2 2 0 0 1 5 11ZM7 11V7a5 5 0 0 1 10 0v4M12 12v-2M12 18v-2M16 12v-2M16 18v-2M2 11h1.5M20 18v-2M20.5 11H22M4 18v-2M8 12v-2M8 18v-2M4 6H20A2 2 0 0 1 22 8V14A2 2 0 0 1 20 16H4A2 2 0 0 1 2 14V8A2 2 0 0 1 4 6ZM4 3H20A2 2 0 0 1 22 5V15A2 2 0 0 1 20 17H4A2 2 0 0 1 2 15V5A2 2 0 0 1 4 3ZM8 21L16 21M12 17L12 21M20.985 12.486a9 9 0 1 1-9.473-9.472c.405-.022.617.46.402.803a6 6 0 0 0 8.268 8.268c.344-.215.825-.004.803.401M17 16H21A1 1 0 0 1 22 17V21A1 1 0 0 1 21 22H17A1 1 0 0 1 16 21V17A1 1 0 0 1 17 16ZM3 16H7A1 1 0 0 1 8 17V21A1 1 0 0 1 7 22H3A1 1 0 0 1 2 21V17A1 1 0 0 1 3 16ZM10 2H14A1 1 0 0 1 15 3V7A1 1 0 0 1 14 8H10A1 1 0 0 1 9 7V3A1 1 0 0 1 10 2ZM5 16v-3a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v3M12 12V8M19 5l3-3M2 22l3-3M6.3 20.3a2.4 2.4 0 0 0 3.4 0L12 18l-6-6-2.3 2.3a2.4 2.4 0 0 0 0 3.4ZM7.5 13.5 10 11M10.5 16.5 13 14M12 6l6 6 2.3-2.3a2.4 2.4 0 0 0 0-3.4l-2.6-2.6a2.4 2.4 0 0 0-3.4 0ZM12 22v-5M15 8V2M17 8a1 1 0 0 1 1 1v4a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V9a1 1 0 0 1 1-1zM9 8V2M12 2v10M18.4 6.6a9 9 0 1 1-12.77.04M12 19h8M4 17l6-6-6-6M21 21l-4.34-4.34M19 11A8 8 0 0 1 11 19A8 8 0 0 1 3 11A8 8 0 0 1 11 3A8 8 0 0 1 19 11ZM9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 2.33 4.033 2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 2.34 2.34 0 0 1-4.659 0 2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 0 0 0-3.831A2.34 2.34 0 0 1 6.35 6.051a2.34 2.34 0 0 0 3.319-1.915M15 12A3 3 0 0 1 12 15A3 3 0 0 1 9 12A3 3 0 0 1 12 9A3 3 0 0 1 15 12ZM21 5A9 3 0 0 1 12 8A9 3 0 0 1 3 5A9 3 0 0 1 12 2A9 3 0 0 1 21 5ZM3 5v14a9 3 0 0 0 18 0V5M3 12a9 3 0 0 0 18 0M16 12A4 4 0 0 1 12 16A4 4 0 0 1 8 12A4 4 0 0 1 12 8A4 4 0 0 1 16 12ZM12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41M5 11H19A2 2 0 0 1 21 13V20A2 2 0 0 1 19 22H5A2 2 0 0 1 3 20V13A2 2 0 0 1 5 11ZM7 11V7a5 5 0 0 1 9.9-1M11 4.702a.705.705 0 0 0-1.203-.498L6.413 7.587A1.4 1.4 0 0 1 5.416 8H3a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2.416a1.4 1.4 0 0 1 .997.413l3.383 3.384A.705.705 0 0 0 11 19.298zM11 4.702a.705.705 0 0 0-1.203-.498L6.413 7.587A1.4 1.4 0 0 1 5.416 8H3a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2.416a1.4 1.4 0 0 1 .997.413l3.383 3.384A.705.705 0 0 0 11 19.298zM16 9a5 5 0 0 1 0 6M11 4.702a.705.705 0 0 0-1.203-.498L6.413 7.587A1.4 1.4 0 0 1 5.416 8H3a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2.416a1.4 1.4 0 0 1 .997.413l3.383 3.384A.705.705 0 0 0 11 19.298zM16 9a5 5 0 0 1 0 6M19.364 18.364a9 9 0 0 0 0-12.728M11 4.702a.7.7 0 0 0-1.203-.498L6.413 7.587A1.4 1.4 0 0 1 5.416 8H3a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2.416a1.4 1.4 0 0 1 .997.413l3.383 3.384A.7.7 0 0 0 11 19.298zM16.5 14.5l5-5M16.5 9.5l5 5M4 3H9A1 1 0 0 1 10 4V9A1 1 0 0 1 9 10H4A1 1 0 0 1 3 9V4A1 1 0 0 1 4 3ZM15 3H20A1 1 0 0 1 21 4V9A1 1 0 0 1 20 10H15A1 1 0 0 1 14 9V4A1 1 0 0 1 15 3ZM15 14H20A1 1 0 0 1 21 15V20A1 1 0 0 1 20 21H15A1 1 0 0 1 14 20V15A1 1 0 0 1 15 14ZM4 14H9A1 1 0 0 1 10 15V20A1 1 0 0 1 9 21H4A1 1 0 0 1 3 20V15A1 1 0 0 1 4 14Z")
  llvm.mlir.global internal constant @icon_tab(dense<[0, 8, 0, 122, 8, 5, 122, 90, 13, 10, 212, 23, 23, 8, 235, 21, 31, 4, 256, 153, 35, 8, 409, 166, 43, 5, 575, 15, 48, 12, 590, 12, 60, 12, 602, 15, 72, 13, 617, 13, 85, 10, 630, 15, 95, 5, 645, 88, 100, 5, 733, 20, 105, 3, 753, 236, 108, 5, 989, 181, 113, 4, 1170, 95, 117, 4, 1265, 103, 121, 6, 1368, 164, 127, 7, 1532, 98, 134, 4, 1630, 110, 138, 7, 1740, 283, 145, 11, 2023, 185, 156, 4, 2208, 91, 160, 5, 2299, 36, 165, 6, 2335, 21, 171, 6, 2356, 86, 177, 8, 2442, 396, 185, 5, 2838, 109, 190, 3, 2947, 185, 193, 6, 3132, 102, 199, 6, 3234, 168, 205, 8, 3402, 187, 213, 8, 3589, 220, 221, 11, 3809, 187, 232, 10, 3996, 308]> : tensor<140xi64>) : !llvm.array<140 x i64>
  // END tools/icons.py

  //===-- lexing ------------------------------------------------------------===//

  // Byte i of the data, or -1 past its end.
  func.func private @ch(%st: !llvm.ptr, %i: i64) -> i64 {
    %m1 = arith.constant -1 : i64
    %len = layout.load %st, @svg_parse::@len : !llvm.ptr -> i64
    %in = arith.cmpi slt, %i, %len : i64
    %r = scf.if %in -> (i64) {
      %d = layout.load %st, @svg_parse::@d : !llvm.ptr -> !llvm.ptr
      %q = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      scf.yield %v : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  // SVG whitespace: space, tab, line feed, form feed, carriage return.
  func.func private @is_wsp(%c: i64) -> i1 {
    %sp = arith.constant 32 : i64
    %tab = arith.constant 9 : i64
    %lf = arith.constant 10 : i64
    %ff = arith.constant 12 : i64
    %cr = arith.constant 13 : i64
    %a = arith.cmpi eq, %c, %sp : i64
    %b = arith.cmpi eq, %c, %tab : i64
    %d = arith.cmpi eq, %c, %lf : i64
    %e = arith.cmpi eq, %c, %ff : i64
    %f = arith.cmpi eq, %c, %cr : i64
    %ab = arith.ori %a, %b : i1
    %de = arith.ori %d, %e : i1
    %abde = arith.ori %ab, %de : i1
    %r = arith.ori %abde, %f : i1
    return %r : i1
  }

  func.func private @is_digit(%c: i64) -> i1 {
    %c48 = arith.constant 48 : i64
    %c57 = arith.constant 57 : i64
    %lo = arith.cmpi sge, %c, %c48 : i64
    %hi = arith.cmpi sle, %c, %c57 : i64
    %r = arith.andi %lo, %hi : i1
    return %r : i1
  }

  func.func private @is_sign(%c: i64) -> i1 {
    %plus = arith.constant 43 : i64
    %minus = arith.constant 45 : i64
    %a = arith.cmpi eq, %c, %plus : i64
    %b = arith.cmpi eq, %c, %minus : i64
    %r = arith.ori %a, %b : i1
    return %r : i1
  }

  // A number can start with c: digit, sign or point.
  func.func private @is_num_start(%c: i64) -> i1 {
    %dot = arith.constant 46 : i64
    %d = func.call @is_digit(%c) : (i64) -> i1
    %s = func.call @is_sign(%c) : (i64) -> i1
    %p = arith.cmpi eq, %c, %dot : i64
    %ds = arith.ori %d, %s : i1
    %r = arith.ori %ds, %p : i1
    return %r : i1
  }

  func.func private @skip_wsp(%st: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %p0 = layout.load %st, @svg_parse::@pos : !llvm.ptr -> i64
    %p = scf.while (%i = %p0) : (i64) -> i64 {
      %c = func.call @ch(%st, %i) : (!llvm.ptr, i64) -> i64
      %w = func.call @is_wsp(%c) : (i64) -> i1
      scf.condition(%w) %i : i64
    } do {
    ^bb0(%i: i64):
      %n = arith.addi %i, %c1 : i64
      scf.yield %n : i64
    }
    layout.store %p, %st, @svg_parse::@pos : i64, !llvm.ptr
    return
  }

  // The position after the run of digits starting at p.
  func.func private @digits(%st: !llvm.ptr, %p0: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = scf.while (%i = %p0) : (i64) -> i64 {
      %c = func.call @ch(%st, %i) : (!llvm.ptr, i64) -> i64
      %d = func.call @is_digit(%c) : (i64) -> i1
      scf.condition(%d) %i : i64
    } do {
    ^bb0(%i: i64):
      %n = arith.addi %i, %c1 : i64
      scf.yield %n : i64
    }
    return %p : i64
  }

  // Reads the number at the position into *out: sign? (digits ("."
  // digits?)? | "." digits) (("e" | "E") sign? digits)?, the exponent
  // only when digits follow its letter.  False (position unchanged) when
  // no number starts there.
  func.func private @number(%st: !llvm.ptr, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %dot = arith.constant 46 : i64
    %le = arith.constant 101 : i64
    %ue = arith.constant 69 : i64
    %false = arith.constant false
    %p0 = layout.load %st, @svg_parse::@pos : !llvm.ptr -> i64
    %c = func.call @ch(%st, %p0) : (!llvm.ptr, i64) -> i64
    %sg = func.call @is_sign(%c) : (i64) -> i1
    %sgn = arith.extui %sg : i1 to i64
    %p1 = arith.addi %p0, %sgn : i64
    %p2 = func.call @digits(%st, %p1) : (!llvm.ptr, i64) -> i64
    %nd = arith.subi %p2, %p1 : i64
    %c2 = func.call @ch(%st, %p2) : (!llvm.ptr, i64) -> i64
    %isdot = arith.cmpi eq, %c2, %dot : i64
    %pf = arith.addi %p2, %c1 : i64
    %p3d = func.call @digits(%st, %pf) : (!llvm.ptr, i64) -> i64
    %p3 = arith.select %isdot, %p3d, %p2 : i64
    %nfd = arith.subi %p3d, %pf : i64
    %nf = arith.select %isdot, %nfd, %c0 : i64
    %nall = arith.addi %nd, %nf : i64
    %some = arith.cmpi sgt, %nall, %c0 : i64
    %c3 = func.call @ch(%st, %p3) : (!llvm.ptr, i64) -> i64
    %e1 = arith.cmpi eq, %c3, %le : i64
    %e2 = arith.cmpi eq, %c3, %ue : i64
    %ise = arith.ori %e1, %e2 : i1
    %q = arith.addi %p3, %c1 : i64
    %c4 = func.call @ch(%st, %q) : (!llvm.ptr, i64) -> i64
    %es = func.call @is_sign(%c4) : (i64) -> i1
    %esn = arith.extui %es : i1 to i64
    %q2 = arith.addi %q, %esn : i64
    %c5 = func.call @ch(%st, %q2) : (!llvm.ptr, i64) -> i64
    %ed = func.call @is_digit(%c5) : (i64) -> i1
    %hasexp = arith.andi %ise, %ed : i1
    %p4e = func.call @digits(%st, %q2) : (!llvm.ptr, i64) -> i64
    %p4 = arith.select %hasexp, %p4e, %p3 : i64
    %r = scf.if %some -> (i1) {
      %d = layout.load %st, @svg_parse::@d : !llvm.ptr -> !llvm.ptr
      %s = llvm.getelementptr %d[%p0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = arith.subi %p4, %p0 : i64
      %e = llvm.call @f64_parse(%s, %n, %c0, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      scf.if %ok {
        layout.store %p4, %st, @svg_parse::@pos : i64, !llvm.ptr
      }
      scf.yield %ok : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Reads an arc flag ("0" or "1") into *out as 0.0 / 1.0.
  func.func private @flag(%st: !llvm.ptr, %out: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %c48 = arith.constant 48 : i64
    %c49 = arith.constant 49 : i64
    %f0 = arith.constant 0.0 : f64
    %f1 = arith.constant 1.0 : f64
    %p = layout.load %st, @svg_parse::@pos : !llvm.ptr -> i64
    %c = func.call @ch(%st, %p) : (!llvm.ptr, i64) -> i64
    %is0 = arith.cmpi eq, %c, %c48 : i64
    %is1 = arith.cmpi eq, %c, %c49 : i64
    %ok = arith.ori %is0, %is1 : i1
    scf.if %ok {
      %v = arith.select %is1, %f1, %f0 : f64
      llvm.store %v, %out : f64, !llvm.ptr
      %p1 = arith.addi %p, %c1 : i64
      layout.store %p1, %st, @svg_parse::@pos : i64, !llvm.ptr
    }
    return %ok : i1
  }

  // Whitespace, then an optional comma and whitespace: 1 when a comma was
  // read.
  func.func private @skip_comma_wsp(%st: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %comma = arith.constant 44 : i64
    func.call @skip_wsp(%st) : (!llvm.ptr) -> ()
    %p = layout.load %st, @svg_parse::@pos : !llvm.ptr -> i64
    %c = func.call @ch(%st, %p) : (!llvm.ptr, i64) -> i64
    %is = arith.cmpi eq, %c, %comma : i64
    scf.if %is {
      %p1 = arith.addi %p, %c1 : i64
      layout.store %p1, %st, @svg_parse::@pos : i64, !llvm.ptr
      func.call @skip_wsp(%st) : (!llvm.ptr) -> ()
    }
    return %is : i1
  }

  // Reads n arguments into @a (arguments 3 and 4 of an arc are flags).
  func.func private @args(%st: !llvm.ptr, %n: i64, %arc: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %true = arith.constant true
    %r:2 = scf.while (%i = %c0, %ok = %true) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %i, %n : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %ok : i64, i1
    } do {
    ^bb0(%i: i64, %ok: i1):
      %later = arith.cmpi sgt, %i, %c0 : i64
      scf.if %later {
        %cm = func.call @skip_comma_wsp(%st) : (!llvm.ptr) -> i1
      }
      %out = layout.addr %st, @svg_parse::@a[%i] : !llvm.ptr
      %i3 = arith.cmpi eq, %i, %c3 : i64
      %i4 = arith.cmpi eq, %i, %c4 : i64
      %fl = arith.ori %i3, %i4 : i1
      %isflag = arith.andi %arc, %fl : i1
      %got = scf.if %isflag -> (i1) {
        %g = func.call @flag(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i1
        scf.yield %g : i1
      } else {
        %g = func.call @number(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i1
        scf.yield %g : i1
      }
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %got : i64, i1
    }
    return %r#1 : i1
  }

  // Arguments per command (upper case ASCII); 0 for a letter that is no
  // command.
  func.func private @nargs(%cmd: i64) -> i64 {
    %ci = arith.index_cast %cmd : i64 to index
    %r = scf.index_switch %ci -> i64
    case 65 { %v = arith.constant 7 : i64
      scf.yield %v : i64 }
    case 67 { %v = arith.constant 6 : i64
      scf.yield %v : i64 }
    case 72 { %v = arith.constant 1 : i64
      scf.yield %v : i64 }
    case 76 { %v = arith.constant 2 : i64
      scf.yield %v : i64 }
    case 77 { %v = arith.constant 2 : i64
      scf.yield %v : i64 }
    case 81 { %v = arith.constant 4 : i64
      scf.yield %v : i64 }
    case 83 { %v = arith.constant 4 : i64
      scf.yield %v : i64 }
    case 84 { %v = arith.constant 2 : i64
      scf.yield %v : i64 }
    case 86 { %v = arith.constant 1 : i64
      scf.yield %v : i64 }
    default { %v = arith.constant 0 : i64
      scf.yield %v : i64 }
    return %r : i64
  }

  //===-- output ------------------------------------------------------------===//

  func.func private @mx(%st: !llvm.ptr, %x: f64) -> f32 {
    %s = layout.load %st, @svg_parse::@scale : !llvm.ptr -> f64
    %o = layout.load %st, @svg_parse::@ox : !llvm.ptr -> f64
    %v = arith.mulf %s, %x : f64
    %w = arith.addf %v, %o : f64
    %f = arith.truncf %w : f64 to f32
    return %f : f32
  }

  func.func private @my(%st: !llvm.ptr, %y: f64) -> f32 {
    %s = layout.load %st, @svg_parse::@scale : !llvm.ptr -> f64
    %o = layout.load %st, @svg_parse::@oy : !llvm.ptr -> f64
    %v = arith.mulf %s, %y : f64
    %w = arith.addf %v, %o : f64
    %f = arith.truncf %w : f64 to f32
    return %f : f32
  }

  func.func private @move(%st: !llvm.ptr, %x: f64, %y: f64) -> i64 {
    %p = layout.load %st, @svg_parse::@path : !llvm.ptr -> !llvm.ptr
    %fx = func.call @mx(%st, %x) : (!llvm.ptr, f64) -> f32
    %fy = func.call @my(%st, %y) : (!llvm.ptr, f64) -> f32
    %r = llvm.call @path_move_to(%p, %fx, %fy) : (!llvm.ptr, f32, f32) -> i64
    return %r : i64
  }

  func.func private @line(%st: !llvm.ptr, %x: f64, %y: f64) -> i64 {
    %p = layout.load %st, @svg_parse::@path : !llvm.ptr -> !llvm.ptr
    %fx = func.call @mx(%st, %x) : (!llvm.ptr, f64) -> f32
    %fy = func.call @my(%st, %y) : (!llvm.ptr, f64) -> f32
    %r = llvm.call @path_line_to(%p, %fx, %fy) : (!llvm.ptr, f32, f32) -> i64
    return %r : i64
  }

  func.func private @quad(%st: !llvm.ptr, %qx: f64, %qy: f64, %x: f64, %y: f64) -> i64 {
    %p = layout.load %st, @svg_parse::@path : !llvm.ptr -> !llvm.ptr
    %a = func.call @mx(%st, %qx) : (!llvm.ptr, f64) -> f32
    %b = func.call @my(%st, %qy) : (!llvm.ptr, f64) -> f32
    %c = func.call @mx(%st, %x) : (!llvm.ptr, f64) -> f32
    %d = func.call @my(%st, %y) : (!llvm.ptr, f64) -> f32
    %r = llvm.call @path_quad_to(%p, %a, %b, %c, %d) : (!llvm.ptr, f32, f32, f32, f32) -> i64
    return %r : i64
  }

  func.func private @cubic(%st: !llvm.ptr, %x1: f64, %y1: f64, %x2: f64, %y2: f64, %x: f64, %y: f64) -> i64 {
    %p = layout.load %st, @svg_parse::@path : !llvm.ptr -> !llvm.ptr
    %a = func.call @mx(%st, %x1) : (!llvm.ptr, f64) -> f32
    %b = func.call @my(%st, %y1) : (!llvm.ptr, f64) -> f32
    %c = func.call @mx(%st, %x2) : (!llvm.ptr, f64) -> f32
    %d = func.call @my(%st, %y2) : (!llvm.ptr, f64) -> f32
    %e = func.call @mx(%st, %x) : (!llvm.ptr, f64) -> f32
    %f = func.call @my(%st, %y) : (!llvm.ptr, f64) -> f32
    %r = llvm.call @path_cubic_to(%p, %a, %b, %c, %d, %e, %f) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    return %r : i64
  }

  //===-- arcs --------------------------------------------------------------===//

  // The ellipse point of unit-circle point (qx, qy): centre (ex, ey),
  // radii (rx, ry), rotation (cos, sin) = (cp, sp).
  func.func private @emap(%ex: f64, %ey: f64, %rx: f64, %ry: f64, %cp: f64, %sp: f64, %qx: f64, %qy: f64) -> (f64, f64) {
    %ux = arith.mulf %rx, %qx : f64
    %uy = arith.mulf %ry, %qy : f64
    %a = arith.mulf %cp, %ux : f64
    %b = arith.mulf %sp, %uy : f64
    %c = arith.subf %a, %b : f64
    %x = arith.addf %ex, %c : f64
    %d = arith.mulf %sp, %ux : f64
    %e = arith.mulf %cp, %uy : f64
    %f = arith.addf %d, %e : f64
    %y = arith.addf %ey, %f : f64
    return %x, %y : f64, f64
  }

  // One arc piece of at most 90 degrees from unit vector a to b in
  // direction s (+1 / -1), ending at (tx, ty) (b's ellipse point).
  func.func private @piece(%st: !llvm.ptr, %ex: f64, %ey: f64, %rx: f64, %ry: f64, %cp: f64, %sp: f64, %s: f64, %ax: f64, %ay: f64, %bx: f64, %by: f64, %tx: f64, %ty: f64) -> i64 {
    %one = arith.constant 1.0 : f64
    %m1 = arith.constant -1.0 : f64
    %half = arith.constant 0.5 : f64
    %four3 = arith.constant 1.3333333333333333 : f64
    %d0 = arith.mulf %ax, %bx : f64
    %d1 = arith.mulf %ay, %by : f64
    %dd = arith.addf %d0, %d1 : f64
    %dlo = arith.maximumf %dd, %m1 : f64
    %ct = arith.minimumf %dlo, %one : f64
    %pc = arith.addf %one, %ct : f64
    %mc = arith.subf %one, %ct : f64
    %pch = arith.mulf %pc, %half : f64
    %mch = arith.mulf %mc, %half : f64
    %chf = math.sqrt %pch : f64
    %shf = math.sqrt %mch : f64
    %den = arith.addf %one, %chf : f64
    %tq = arith.divf %shf, %den : f64
    %k0 = arith.mulf %four3, %tq : f64
    %k = arith.mulf %k0, %s : f64
    // a + k (-ay, ax), b - k (-by, bx)
    %kay = arith.mulf %k, %ay : f64
    %kax = arith.mulf %k, %ax : f64
    %p1x = arith.subf %ax, %kay : f64
    %p1y = arith.addf %ay, %kax : f64
    %kby = arith.mulf %k, %by : f64
    %kbx = arith.mulf %k, %bx : f64
    %p2x = arith.addf %bx, %kby : f64
    %p2y = arith.subf %by, %kbx : f64
    %c1:2 = func.call @emap(%ex, %ey, %rx, %ry, %cp, %sp, %p1x, %p1y) : (f64, f64, f64, f64, f64, f64, f64, f64) -> (f64, f64)
    %c2:2 = func.call @emap(%ex, %ey, %rx, %ry, %cp, %sp, %p2x, %p2y) : (f64, f64, f64, f64, f64, f64, f64, f64) -> (f64, f64)
    %r = func.call @cubic(%st, %c1#0, %c1#1, %c2#0, %c2#1, %tx, %ty) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
    return %r : i64
  }

  // The arc from a to b (angle below a half turn) in direction s, ending
  // at (tx, ty): one piece, or two at the bisector beyond 90 degrees.
  func.func private @arc_lt(%st: !llvm.ptr, %ex: f64, %ey: f64, %rx: f64, %ry: f64, %cp: f64, %sp: f64, %s: f64, %ax: f64, %ay: f64, %bx: f64, %by: f64, %tx: f64, %ty: f64) -> i64 {
    %z = arith.constant 0.0 : f64
    %d0 = arith.mulf %ax, %bx : f64
    %d1 = arith.mulf %ay, %by : f64
    %dd = arith.addf %d0, %d1 : f64
    %small = arith.cmpf oge, %dd, %z : f64
    %r = scf.if %small -> (i64) {
      %e = func.call @piece(%st, %ex, %ey, %rx, %ry, %cp, %sp, %s, %ax, %ay, %bx, %by, %tx, %ty) : (!llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> i64
      scf.yield %e : i64
    } else {
      %sx = arith.addf %ax, %bx : f64
      %sy = arith.addf %ay, %by : f64
      %mx, %my = func.call @unit(%sx, %sy) : (f64, f64) -> (f64, f64)
      %q:2 = func.call @emap(%ex, %ey, %rx, %ry, %cp, %sp, %mx, %my) : (f64, f64, f64, f64, f64, f64, f64, f64) -> (f64, f64)
      %e1 = func.call @piece(%st, %ex, %ey, %rx, %ry, %cp, %sp, %s, %ax, %ay, %mx, %my, %q#0, %q#1) : (!llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> i64
      %e2 = func.call @piece(%st, %ex, %ey, %rx, %ry, %cp, %sp, %s, %mx, %my, %bx, %by, %tx, %ty) : (!llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> i64
      %e = arith.minsi %e1, %e2 : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func private @unit(%x: f64, %y: f64) -> (f64, f64) {
    %xx = arith.mulf %x, %x : f64
    %yy = arith.mulf %y, %y : f64
    %q = arith.addf %xx, %yy : f64
    %n = math.sqrt %q : f64
    %ux = arith.divf %x, %n : f64
    %uy = arith.divf %y, %n : f64
    return %ux, %uy : f64, f64
  }

  // The arc from (x1, y1) to (x2, y2) (SVG 2 B.2.4-B.2.5).
  func.func private @arc(%st: !llvm.ptr, %x1: f64, %y1: f64, %rx0: f64, %ry0: f64, %phi: f64, %fa: f64, %fs: f64, %x2: f64, %y2: f64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %m1 = arith.constant -1.0 : f64
    %half = arith.constant 0.5 : f64
    %deg = arith.constant 0.017453292519943295 : f64
    %sx = arith.cmpf oeq, %x1, %x2 : f64
    %sy = arith.cmpf oeq, %y1, %y2 : f64
    %same = arith.andi %sx, %sy : i1
    cf.cond_br %same, ^ret(%c0 : i64), ^radii
  ^radii:
    %rxa = math.absf %rx0 : f64
    %rya = math.absf %ry0 : f64
    %zx = arith.cmpf oeq, %rxa, %z : f64
    %zy = arith.cmpf oeq, %rya, %z : f64
    %flat = arith.ori %zx, %zy : i1
    cf.cond_br %flat, ^line, ^ellipse
  ^line:
    %l = func.call @line(%st, %x2, %y2) : (!llvm.ptr, f64, f64) -> i64
    cf.br ^ret(%l : i64)
  ^ellipse:
    %rad = arith.mulf %phi, %deg : f64
    %cp = math.cos %rad : f64
    %sp = math.sin %rad : f64
    %dx0 = arith.subf %x1, %x2 : f64
    %dy0 = arith.subf %y1, %y2 : f64
    %dx = arith.mulf %dx0, %half : f64
    %dy = arith.mulf %dy0, %half : f64
    %a0 = arith.mulf %cp, %dx : f64
    %a1 = arith.mulf %sp, %dy : f64
    %x1p = arith.addf %a0, %a1 : f64
    %b0 = arith.mulf %sp, %dx : f64
    %b1 = arith.mulf %cp, %dy : f64
    %y1p = arith.subf %b1, %b0 : f64
    %xx = arith.mulf %x1p, %x1p : f64
    %yy = arith.mulf %y1p, %y1p : f64
    %rx2a = arith.mulf %rxa, %rxa : f64
    %ry2a = arith.mulf %rya, %rya : f64
    %l0 = arith.divf %xx, %rx2a : f64
    %l1 = arith.divf %yy, %ry2a : f64
    %lam = arith.addf %l0, %l1 : f64
    %big = arith.cmpf ogt, %lam, %one : f64
    %sl = math.sqrt %lam : f64
    %rxb = arith.mulf %rxa, %sl : f64
    %ryb = arith.mulf %rya, %sl : f64
    %rx = arith.select %big, %rxb, %rxa : f64
    %ry = arith.select %big, %ryb, %rya : f64
    %rx2 = arith.mulf %rx, %rx : f64
    %ry2 = arith.mulf %ry, %ry : f64
    %t0 = arith.mulf %rx2, %ry2 : f64
    %t1 = arith.mulf %rx2, %yy : f64
    %t2 = arith.mulf %ry2, %xx : f64
    %n0 = arith.subf %t0, %t1 : f64
    %num = arith.subf %n0, %t2 : f64
    %den = arith.addf %t1, %t2 : f64
    %q0 = arith.divf %num, %den : f64
    %q = arith.maximumf %q0, %z : f64
    %co0 = math.sqrt %q : f64
    %neg = arith.cmpf oeq, %fa, %fs : f64
    %con = arith.negf %co0 : f64
    %co = arith.select %neg, %con, %co0 : f64
    %e0 = arith.mulf %co, %rx : f64
    %e1 = arith.mulf %e0, %y1p : f64
    %cxp = arith.divf %e1, %ry : f64
    %f0 = arith.mulf %co, %ry : f64
    %f1 = arith.mulf %f0, %x1p : f64
    %f2 = arith.divf %f1, %rx : f64
    %cyp = arith.negf %f2 : f64
    %mxs = arith.addf %x1, %x2 : f64
    %mys = arith.addf %y1, %y2 : f64
    %mxh = arith.mulf %mxs, %half : f64
    %myh = arith.mulf %mys, %half : f64
    %g0 = arith.mulf %cp, %cxp : f64
    %g1 = arith.mulf %sp, %cyp : f64
    %g2 = arith.subf %g0, %g1 : f64
    %ecx = arith.addf %g2, %mxh : f64
    %h0 = arith.mulf %sp, %cxp : f64
    %h1 = arith.mulf %cp, %cyp : f64
    %h2 = arith.addf %h0, %h1 : f64
    %ecy = arith.addf %h2, %myh : f64
    %u0 = arith.subf %x1p, %cxp : f64
    %u1 = arith.subf %y1p, %cyp : f64
    %u0r = arith.divf %u0, %rx : f64
    %u1r = arith.divf %u1, %ry : f64
    %nx1p = arith.negf %x1p : f64
    %ny1p = arith.negf %y1p : f64
    %v0 = arith.subf %nx1p, %cxp : f64
    %v1 = arith.subf %ny1p, %cyp : f64
    %v0r = arith.divf %v0, %rx : f64
    %v1r = arith.divf %v1, %ry : f64
    %ux, %uy = func.call @unit(%u0r, %u1r) : (f64, f64) -> (f64, f64)
    %vx, %vy = func.call @unit(%v0r, %v1r) : (f64, f64) -> (f64, f64)
    %pos = arith.cmpf one, %fs, %z : f64
    %s = arith.select %pos, %one, %m1 : f64
    %k0 = arith.mulf %ux, %vy : f64
    %k1 = arith.mulf %uy, %vx : f64
    %k2 = arith.subf %k0, %k1 : f64
    %cr = arith.mulf %s, %k2 : f64
    %j0 = arith.mulf %ux, %vx : f64
    %j1 = arith.mulf %uy, %vy : f64
    %dt = arith.addf %j0, %j1 : f64
    %crneg = arith.cmpf olt, %cr, %z : f64
    %crz = arith.cmpf oeq, %cr, %z : f64
    %dtneg = arith.cmpf olt, %dt, %z : f64
    %exact = arith.andi %crz, %dtneg : i1
    %turn = arith.ori %crneg, %exact : i1
    cf.cond_br %turn, ^half, ^less
  ^half:
    // The half turn u -> -u as two quarters through m = s (-uy, ux).
    %suy = arith.mulf %s, %uy : f64
    %mqx = arith.negf %suy : f64
    %mqy = arith.mulf %s, %ux : f64
    %wx = arith.negf %ux : f64
    %wy = arith.negf %uy : f64
    %qm:2 = func.call @emap(%ecx, %ecy, %rx, %ry, %cp, %sp, %mqx, %mqy) : (f64, f64, f64, f64, f64, f64, f64, f64) -> (f64, f64)
    %qw:2 = func.call @emap(%ecx, %ecy, %rx, %ry, %cp, %sp, %wx, %wy) : (f64, f64, f64, f64, f64, f64, f64, f64) -> (f64, f64)
    %wtx = arith.select %exact, %x2, %qw#0 : f64
    %wty = arith.select %exact, %y2, %qw#1 : f64
    %r1 = func.call @piece(%st, %ecx, %ecy, %rx, %ry, %cp, %sp, %s, %ux, %uy, %mqx, %mqy, %qm#0, %qm#1) : (!llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> i64
    %r2 = func.call @piece(%st, %ecx, %ecy, %rx, %ry, %cp, %sp, %s, %mqx, %mqy, %wx, %wy, %wtx, %wty) : (!llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> i64
    %r12 = arith.minsi %r1, %r2 : i64
    cf.cond_br %exact, ^ret(%r12 : i64), ^rest(%r12 : i64)
  ^rest(%rh: i64):
    %r3 = func.call @arc_lt(%st, %ecx, %ecy, %rx, %ry, %cp, %sp, %s, %wx, %wy, %vx, %vy, %x2, %y2) : (!llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> i64
    %r4 = arith.minsi %rh, %r3 : i64
    cf.br ^ret(%r4 : i64)
  ^less:
    %r5 = func.call @arc_lt(%st, %ecx, %ecy, %rx, %ry, %cp, %sp, %s, %ux, %uy, %vx, %vy, %x2, %y2) : (!llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> i64
    cf.br ^ret(%r5 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- segments ----------------------------------------------------------===//

  // After Z a drawing command starts a new subpath at the closed one's
  // start.
  func.func private @begin(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cl = layout.load %st, @svg_parse::@closed : !llvm.ptr -> i64
    %was = arith.cmpi ne, %cl, %c0 : i64
    %r = scf.if %was -> (i64) {
      layout.store %c0, %st, @svg_parse::@closed : i64, !llvm.ptr
      %sx = layout.load %st, @svg_parse::@sx : !llvm.ptr -> f64
      %sy = layout.load %st, @svg_parse::@sy : !llvm.ptr -> f64
      %e = func.call @move(%st, %sx, %sy) : (!llvm.ptr, f64, f64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // The reflection of the last control point about the current point when
  // the previous segment's command was p1 or p2, else the current point.
  func.func private @reflect(%st: !llvm.ptr, %p1: i64, %p2: i64) -> (f64, f64) {
    %two = arith.constant 2.0 : f64
    %cx = layout.load %st, @svg_parse::@cx : !llvm.ptr -> f64
    %cy = layout.load %st, @svg_parse::@cy : !llvm.ptr -> f64
    %kx = layout.load %st, @svg_parse::@kx : !llvm.ptr -> f64
    %ky = layout.load %st, @svg_parse::@ky : !llvm.ptr -> f64
    %pv = layout.load %st, @svg_parse::@prev : !llvm.ptr -> i64
    %a = arith.cmpi eq, %pv, %p1 : i64
    %b = arith.cmpi eq, %pv, %p2 : i64
    %ab = arith.ori %a, %b : i1
    %tx = arith.mulf %two, %cx : f64
    %ty = arith.mulf %two, %cy : f64
    %rx = arith.subf %tx, %kx : f64
    %ry = arith.subf %ty, %ky : f64
    %x = arith.select %ab, %rx, %cx : f64
    %y = arith.select %ab, %ry, %cy : f64
    return %x, %y : f64, f64
  }

  // Executes one argument set of command cmd (upper case) from @a.
  func.func private @segment(%st: !llvm.ptr, %cmd: i64, %rel: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %kC = arith.constant 67 : i64
    %kS = arith.constant 83 : i64
    %kQ = arith.constant 81 : i64
    %kT = arith.constant 84 : i64
    %kM = arith.constant 77 : i64
    %z = arith.constant 0.0 : f64
    %cx = layout.load %st, @svg_parse::@cx : !llvm.ptr -> f64
    %cy = layout.load %st, @svg_parse::@cy : !llvm.ptr -> f64
    %bx = arith.select %rel, %cx, %z : f64
    %by = arith.select %rel, %cy, %z : f64
    %a0r = layout.load %st, @svg_parse::@a[%c0] : !llvm.ptr -> f64
    %a1r = layout.load %st, @svg_parse::@a[%c1] : !llvm.ptr -> f64
    %a2r = layout.load %st, @svg_parse::@a[%c2] : !llvm.ptr -> f64
    %a3r = layout.load %st, @svg_parse::@a[%c3] : !llvm.ptr -> f64
    %a4r = layout.load %st, @svg_parse::@a[%c4] : !llvm.ptr -> f64
    %a5r = layout.load %st, @svg_parse::@a[%c5] : !llvm.ptr -> f64
    %a6r = layout.load %st, @svg_parse::@a[%c6] : !llvm.ptr -> f64
    // Coordinate pairs at argument 0, 2 and 4 (5 for the arc's end).
    %x0 = arith.addf %a0r, %bx : f64
    %y0 = arith.addf %a1r, %by : f64
    %x1 = arith.addf %a2r, %bx : f64
    %y1 = arith.addf %a3r, %by : f64
    %x2 = arith.addf %a4r, %bx : f64
    %y2 = arith.addf %a5r, %by : f64
    %isM = arith.cmpi eq, %cmd, %kM : i64
    %eb = scf.if %isM -> (i64) {
      scf.yield %c0 : i64
    } else {
      %e = func.call @begin(%st) : (!llvm.ptr) -> i64
      scf.yield %e : i64
    }
    %ci = arith.index_cast %cmd : i64 to index
    // Each case: error, new current point, last control point.
    %r:5 = scf.index_switch %ci -> i64, f64, f64, f64, f64
    case 77 {
      layout.store %x0, %st, @svg_parse::@sx : f64, !llvm.ptr
      layout.store %y0, %st, @svg_parse::@sy : f64, !llvm.ptr
      layout.store %c0, %st, @svg_parse::@closed : i64, !llvm.ptr
      %e = func.call @move(%st, %x0, %y0) : (!llvm.ptr, f64, f64) -> i64
      scf.yield %e, %x0, %y0, %x0, %y0 : i64, f64, f64, f64, f64
    }
    case 76 {
      %e = func.call @line(%st, %x0, %y0) : (!llvm.ptr, f64, f64) -> i64
      scf.yield %e, %x0, %y0, %x0, %y0 : i64, f64, f64, f64, f64
    }
    case 72 {
      %e = func.call @line(%st, %x0, %cy) : (!llvm.ptr, f64, f64) -> i64
      scf.yield %e, %x0, %cy, %x0, %cy : i64, f64, f64, f64, f64
    }
    case 86 {
      %ny = arith.addf %a0r, %by : f64
      %e = func.call @line(%st, %cx, %ny) : (!llvm.ptr, f64, f64) -> i64
      scf.yield %e, %cx, %ny, %cx, %ny : i64, f64, f64, f64, f64
    }
    case 67 {
      %e = func.call @cubic(%st, %x0, %y0, %x1, %y1, %x2, %y2) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
      scf.yield %e, %x2, %y2, %x1, %y1 : i64, f64, f64, f64, f64
    }
    case 83 {
      %k:2 = func.call @reflect(%st, %kC, %kS) : (!llvm.ptr, i64, i64) -> (f64, f64)
      %e = func.call @cubic(%st, %k#0, %k#1, %x0, %y0, %x1, %y1) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
      scf.yield %e, %x1, %y1, %x0, %y0 : i64, f64, f64, f64, f64
    }
    case 81 {
      %e = func.call @quad(%st, %x0, %y0, %x1, %y1) : (!llvm.ptr, f64, f64, f64, f64) -> i64
      scf.yield %e, %x1, %y1, %x0, %y0 : i64, f64, f64, f64, f64
    }
    case 84 {
      %k:2 = func.call @reflect(%st, %kQ, %kT) : (!llvm.ptr, i64, i64) -> (f64, f64)
      %e = func.call @quad(%st, %k#0, %k#1, %x0, %y0) : (!llvm.ptr, f64, f64, f64, f64) -> i64
      scf.yield %e, %x0, %y0, %k#0, %k#1 : i64, f64, f64, f64, f64
    }
    default {
      // A: rx, ry, rotation, large-arc, sweep, x, y.
      %ex = arith.addf %a5r, %bx : f64
      %ey = arith.addf %a6r, %by : f64
      %e = func.call @arc(%st, %cx, %cy, %a0r, %a1r, %a2r, %a3r, %a4r, %ex, %ey) : (!llvm.ptr, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> i64
      scf.yield %e, %ex, %ey, %ex, %ey : i64, f64, f64, f64, f64
    }
    layout.store %r#1, %st, @svg_parse::@cx : f64, !llvm.ptr
    layout.store %r#2, %st, @svg_parse::@cy : f64, !llvm.ptr
    layout.store %r#3, %st, @svg_parse::@kx : f64, !llvm.ptr
    layout.store %r#4, %st, @svg_parse::@ky : f64, !llvm.ptr
    layout.store %cmd, %st, @svg_parse::@prev : i64, !llvm.ptr
    %err = arith.minsi %eb, %r#0 : i64
    return %err : i64
  }

  func.func @svg_path_parse(%p: !llvm.ptr, %d: !llvm.ptr, %len: i64, %scale: f64, %ox: f64, %oy: f64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %k32 = arith.constant 32 : i64
    %ka = arith.constant 97 : i64
    %kA = arith.constant 65 : i64
    %kZ = arith.constant 90 : i64
    %kM = arith.constant 77 : i64
    %low = arith.constant -33 : i64
    %z = arith.constant 0.0 : f64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %nop = llvm.icmp "eq" %p, %null : !llvm.ptr
    %neg = arith.cmpi slt, %len, %c0 : i64
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %some = arith.cmpi sgt, %len, %c0 : i64
    %nodata = arith.andi %nod, %some : i1
    %b0 = arith.ori %nop, %neg : i1
    %bad = arith.ori %b0, %nodata : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^init
  ^init:
    %sz = layout.size @svg_parse
    %st = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %d, %st, @svg_parse::@d : !llvm.ptr, !llvm.ptr
    layout.store %len, %st, @svg_parse::@len : i64, !llvm.ptr
    layout.store %c0, %st, @svg_parse::@pos : i64, !llvm.ptr
    layout.store %p, %st, @svg_parse::@path : !llvm.ptr, !llvm.ptr
    layout.store %scale, %st, @svg_parse::@scale : f64, !llvm.ptr
    layout.store %ox, %st, @svg_parse::@ox : f64, !llvm.ptr
    layout.store %oy, %st, @svg_parse::@oy : f64, !llvm.ptr
    layout.store %z, %st, @svg_parse::@cx : f64, !llvm.ptr
    layout.store %z, %st, @svg_parse::@cy : f64, !llvm.ptr
    layout.store %z, %st, @svg_parse::@sx : f64, !llvm.ptr
    layout.store %z, %st, @svg_parse::@sy : f64, !llvm.ptr
    layout.store %z, %st, @svg_parse::@kx : f64, !llvm.ptr
    layout.store %z, %st, @svg_parse::@ky : f64, !llvm.ptr
    layout.store %c0, %st, @svg_parse::@prev : i64, !llvm.ptr
    layout.store %c0, %st, @svg_parse::@closed : i64, !llvm.ptr
    func.call @skip_wsp(%st) : (!llvm.ptr) -> ()
    cf.br ^cmd(%true : i1)
  ^cmd(%first: i1):
    %pos = layout.load %st, @svg_parse::@pos : !llvm.ptr -> i64
    %c = func.call @ch(%st, %pos) : (!llvm.ptr, i64) -> i64
    %end = arith.cmpi slt, %c, %c0 : i64
    cf.cond_br %end, ^ret(%c0 : i64), ^letter
  ^letter:
    %pos1 = arith.addi %pos, %c1 : i64
    layout.store %pos1, %st, @svg_parse::@pos : i64, !llvm.ptr
    %rel = arith.cmpi sge, %c, %ka : i64
    %up = arith.andi %c, %low : i64
    // The data starts with a moveto.
    %notm = arith.cmpi ne, %up, %kM : i64
    %badfirst = arith.andi %first, %notm : i1
    cf.cond_br %badfirst, ^ret(%einval : i64), ^kind
  ^kind:
    %isz = arith.cmpi eq, %up, %kZ : i64
    %letter = arith.cmpi sge, %c, %kA : i64
    %zok = arith.andi %isz, %letter : i1
    cf.cond_br %zok, ^close, ^command
  ^close:
    %cl = layout.load %st, @svg_parse::@closed : !llvm.ptr -> i64
    %open = arith.cmpi eq, %cl, %c0 : i64
    %ec = scf.if %open -> (i64) {
      %pp = layout.load %st, @svg_parse::@path : !llvm.ptr -> !llvm.ptr
      %e = llvm.call @path_close(%pp) : (!llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %sx = layout.load %st, @svg_parse::@sx : !llvm.ptr -> f64
    %sy = layout.load %st, @svg_parse::@sy : !llvm.ptr -> f64
    layout.store %sx, %st, @svg_parse::@cx : f64, !llvm.ptr
    layout.store %sy, %st, @svg_parse::@cy : f64, !llvm.ptr
    layout.store %c1, %st, @svg_parse::@closed : i64, !llvm.ptr
    layout.store %kZ, %st, @svg_parse::@prev : i64, !llvm.ptr
    func.call @skip_wsp(%st) : (!llvm.ptr) -> ()
    %cfail = arith.cmpi slt, %ec, %c0 : i64
    cf.cond_br %cfail, ^ret(%ec : i64), ^cmd(%false : i1)
  ^command:
    %n0 = func.call @nargs(%up) : (i64) -> i64
    %isletter = arith.cmpi sge, %c, %kA : i64
    %n = arith.select %isletter, %n0, %c0 : i64
    %known = arith.cmpi sgt, %n, %c0 : i64
    func.call @skip_wsp(%st) : (!llvm.ptr) -> ()
    cf.cond_br %known, ^set(%up : i64), ^ret(%einval : i64)
  ^set(%cmd: i64):
    %kAr = arith.constant 65 : i64
    %isarc = arith.cmpi eq, %cmd, %kAr : i64
    %na = func.call @nargs(%cmd) : (i64) -> i64
    %ok = func.call @args(%st, %na, %isarc) : (!llvm.ptr, i64, i1) -> i1
    cf.cond_br %ok, ^exec(%cmd : i64), ^ret(%einval : i64)
  ^exec(%cmd2: i64):
    %e = func.call @segment(%st, %cmd2, %rel) : (!llvm.ptr, i64, i1) -> i64
    %efail = arith.cmpi slt, %e, %c0 : i64
    cf.cond_br %efail, ^ret(%e : i64), ^repeat(%cmd2 : i64)
  ^repeat(%cmd3: i64):
    %comma = func.call @skip_comma_wsp(%st) : (!llvm.ptr) -> i1
    %pn = layout.load %st, @svg_parse::@pos : !llvm.ptr -> i64
    %cn = func.call @ch(%st, %pn) : (!llvm.ptr, i64) -> i64
    %more = func.call @is_num_start(%cn) : (i64) -> i1
    %kL = arith.constant 76 : i64
    %wasm = arith.cmpi eq, %cmd3, %kM : i64
    %next = arith.select %wasm, %kL, %cmd3 : i64
    %nomore = arith.xori %more, %true : i1
    %dangling = arith.andi %comma, %nomore : i1
    cf.cond_br %dangling, ^ret(%einval : i64), ^again
  ^again:
    cf.cond_br %more, ^set(%next : i64), ^cmd(%false : i1)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- icons -------------------------------------------------------------===//

  // memcmp order of a[0, al) and b[0, bl), shorter first on a tie.
  func.func private @cmp(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i64 {
    %z = arith.constant 0 : i32
    %n = arith.minsi %al, %bl : i64
    %c = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %eq = arith.cmpi eq, %c, %z : i32
    %c64 = arith.extsi %c : i32 to i64
    %dl = arith.subi %al, %bl : i64
    %r = arith.select %eq, %dl, %c64 : i64
    return %r : i64
  }

  func.func private @tab(%i: i64, %f: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %t = llvm.mlir.addressof @icon_tab : !llvm.ptr
    %o0 = arith.muli %i, %c4 : i64
    %o = arith.addi %o0, %f : i64
    %q = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // The icon's index (binary search over the names in byte order), or
  // -ENOENT.
  func.func private @find(%name: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %cg = llvm.mlir.addressof @icon_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %names = llvm.mlir.addressof @icon_names : !llvm.ptr
    %r:3 = scf.while (%lo = %c0, %hi = %n, %f = %m1) : (i64, i64, i64) -> (i64, i64, i64) {
      %open = arith.cmpi slt, %lo, %hi : i64
      %nf = arith.cmpi slt, %f, %c0 : i64
      %go = arith.andi %open, %nf : i1
      scf.condition(%go) %lo, %hi, %f : i64, i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64, %f: i64):
      %s = arith.addi %lo, %hi : i64
      %mid = arith.shrui %s, %c1 : i64
      %no = func.call @tab(%mid, %c0) : (i64, i64) -> i64
      %nl = func.call @tab(%mid, %c1) : (i64, i64) -> i64
      %np = llvm.getelementptr %names[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c = func.call @cmp(%name, %len, %np, %nl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %eq = arith.cmpi eq, %c, %c0 : i64
      %lt = arith.cmpi slt, %c, %c0 : i64
      %m1x = arith.addi %mid, %c1 : i64
      %nlo = arith.select %lt, %lo, %m1x : i64
      %nhi = arith.select %lt, %mid, %hi : i64
      %nf = arith.select %eq, %mid, %f : i64
      scf.yield %nlo, %nhi, %nf : i64, i64, i64
    }
    %found = arith.cmpi sge, %r#2, %c0 : i64
    %res = arith.select %found, %r#2, %enoent : i64
    return %res : i64
  }

  func.func private @slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @cache : !llvm.ptr
    %s = layout.addr %g, @icon_cache::@slots[%i] : !llvm.ptr
    return %s : !llvm.ptr
  }

  // The cached path of key (a new reference), or null.
  func.func private @lookup(%key: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @ICON_CACHE
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @cache : !llvm.ptr
    %lk = layout.addr %g, @icon_cache::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %t0 = layout.load %g, @icon_cache::@tick : !llvm.ptr -> i64
    %t = arith.addi %t0, %c1 : i64
    layout.store %t, %g, @icon_cache::@tick : i64, !llvm.ptr
    %p = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %s = func.call @slot(%i) : (i64) -> !llvm.ptr
      %k = layout.load %s, @icon_slot::@key : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %k, %key : i64
      %v = scf.if %hit -> (!llvm.ptr) {
        %q = layout.load %s, @icon_slot::@path : !llvm.ptr -> !llvm.ptr
        layout.store %t, %s, @icon_slot::@used : i64, !llvm.ptr
        llvm.call @path_retain(%q) : (!llvm.ptr) -> ()
        scf.yield %q : !llvm.ptr
      } else {
        scf.yield %acc : !llvm.ptr
      }
      scf.yield %v : !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %p : !llvm.ptr
  }

  // Inserts p (the caller's reference) under key, replacing the least
  // recently used entry; returns the path for the caller: p, or the entry
  // another task inserted meanwhile (p released).
  func.func private @insert(%key: i64, %p: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %max = arith.constant 9223372036854775807 : i64
    %n = layout.constant @ICON_CACHE
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @cache : !llvm.ptr
    %lk = layout.addr %g, @icon_cache::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %t0 = layout.load %g, @icon_cache::@tick : !llvm.ptr -> i64
    %t = arith.addi %t0, %c1 : i64
    layout.store %t, %g, @icon_cache::@tick : i64, !llvm.ptr
    // (hit slot, victim slot, victim's use tick)
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%h = %m1, %v = %c0, %vu = %max) -> (i64, i64, i64) : i64 {
      %s = func.call @slot(%i) : (i64) -> !llvm.ptr
      %k = layout.load %s, @icon_slot::@key : !llvm.ptr -> i64
      %u = layout.load %s, @icon_slot::@used : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %k, %key : i64
      %nh = arith.select %hit, %i, %h : i64
      %older = arith.cmpi ult, %u, %vu : i64
      %nv = arith.select %older, %i, %v : i64
      %nvu = arith.select %older, %u, %vu : i64
      scf.yield %nh, %nv, %nvu : i64, i64, i64
    }
    %found = arith.cmpi sge, %r#0, %c0 : i64
    %res:2 = scf.if %found -> (!llvm.ptr, !llvm.ptr) {
      %s = func.call @slot(%r#0) : (i64) -> !llvm.ptr
      %q = layout.load %s, @icon_slot::@path : !llvm.ptr -> !llvm.ptr
      layout.store %t, %s, @icon_slot::@used : i64, !llvm.ptr
      llvm.call @path_retain(%q) : (!llvm.ptr) -> ()
      scf.yield %q, %p : !llvm.ptr, !llvm.ptr
    } else {
      %s = func.call @slot(%r#1) : (i64) -> !llvm.ptr
      %old = layout.load %s, @icon_slot::@path : !llvm.ptr -> !llvm.ptr
      llvm.call @path_retain(%p) : (!llvm.ptr) -> ()
      layout.store %key, %s, @icon_slot::@key : i64, !llvm.ptr
      layout.store %p, %s, @icon_slot::@path : !llvm.ptr, !llvm.ptr
      layout.store %t, %s, @icon_slot::@used : i64, !llvm.ptr
      scf.yield %p, %old : !llvm.ptr, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    // The dropped reference: our copy, or the replaced entry's (null when
    // the slot was empty).
    llvm.call @path_release(%res#1) : (!llvm.ptr) -> ()
    return %res#0 : !llvm.ptr
  }

  func.func @icon_path(%name: !llvm.ptr, %len: i64, %px: i64, %sw: f64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = arith.constant 0.0 : f64
    %half = arith.constant 0.5 : f64
    %pxmax = layout.constant @ICON_PX_MAX
    %grid = layout.constant @ICON_GRID
    %null = llvm.mlir.zero : !llvm.ptr
    %noout = llvm.icmp "eq" %out, %null : !llvm.ptr
    %noname0 = llvm.icmp "eq" %name, %null : !llvm.ptr
    %lneg = arith.cmpi slt, %len, %c0 : i64
    %noname = arith.ori %noname0, %lneg : i1
    %pxlo = arith.cmpi slt, %px, %c1 : i64
    %pxhi = arith.cmpi sgt, %px, %pxmax : i64
    %pxf = arith.sitofp %px : i64 to f64
    %swpos = arith.cmpf ogt, %sw, %z : f64
    %swfit = arith.cmpf ole, %sw, %pxf : f64
    %swok = arith.andi %swpos, %swfit : i1
    %true = arith.constant true
    %b2 = arith.xori %swok, %true : i1
    %b0 = arith.ori %noout, %noname : i1
    %b1 = arith.ori %pxlo, %pxhi : i1
    %b01 = arith.ori %b0, %b1 : i1
    %bad = arith.ori %b01, %b2 : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^find
  ^find:
    %idx = func.call @find(%name, %len) : (!llvm.ptr, i64) -> i64
    %missing = arith.cmpi slt, %idx, %c0 : i64
    cf.cond_br %missing, ^ret(%idx : i64), ^key
  ^key:
    %swh = arith.addf %sw, %half : f64
    %swi = arith.fptosi %swh : f64 to i64
    %hint = arith.andi %swi, %c1 : i64
    %id1 = arith.addi %idx, %c1 : i64
    %khi = arith.shli %id1, %c32 : i64
    %kpx = arith.shli %px, %c1 : i64
    %k0 = arith.ori %khi, %kpx : i64
    %key = arith.ori %k0, %hint : i64
    %hit = func.call @lookup(%key) : (i64) -> !llvm.ptr
    %have = llvm.icmp "ne" %hit, %null : !llvm.ptr
    cf.cond_br %have, ^give(%hit : !llvm.ptr), ^build
  ^build:
    %p = llvm.call @path_new() : () -> !llvm.ptr
    %oom = llvm.icmp "eq" %p, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^parse
  ^parse:
    %data = llvm.mlir.addressof @icon_data : !llvm.ptr
    %doff = func.call @tab(%idx, %c2) : (i64, i64) -> i64
    %dlen = func.call @tab(%idx, %c3) : (i64, i64) -> i64
    %dp = llvm.getelementptr %data[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %gf = arith.sitofp %grid : i64 to f64
    %scale = arith.divf %pxf, %gf : f64
    %hf = arith.sitofp %hint : i64 to f64
    %off = arith.mulf %hf, %half : f64
    %e = func.call @svg_path_parse(%p, %dp, %dlen, %scale, %off, %off) : (!llvm.ptr, !llvm.ptr, i64, f64, f64, f64) -> i64
    %failed = arith.cmpi slt, %e, %c0 : i64
    cf.cond_br %failed, ^drop(%e : i64), ^insert
  ^drop(%err: i64):
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    cf.br ^ret(%err : i64)
  ^insert:
    %q = func.call @insert(%key, %p) : (i64, !llvm.ptr) -> !llvm.ptr
    cf.br ^give(%q : !llvm.ptr)
  ^give(%g: !llvm.ptr):
    llvm.store %g, %out : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Room for an icon's three commands in scene s: 0, -EINVAL (s null) or
  // -ENOSPC.
  func.func private @room(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nos = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %nos -> (i64) {
      scf.yield %einval : i64
    } else {
      %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
      %cap = layout.load %s, @scene::@capacity : !llvm.ptr -> i64
      %free = arith.subi %cap, %n : i64
      %full = arith.cmpi slt, %free, %c3 : i64
      %v = arith.select %full, %enospc, %c0 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Adds path p stroked in a translation group at (x, y) (room checked):
  // the push's id or an error.
  func.func private @place(%s: !llvm.ptr, %p: !llvm.ptr, %x: i64, %y: i64, %sw: f64, %color: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %f0 = arith.constant 0.0 : f64
    %f1 = arith.constant 1.0 : f64
    %stroke = layout.constant @PATH_STROKE
    %xf = arith.sitofp %x : i64 to f64
    %yf = arith.sitofp %y : i64 to f64
    %t = llvm.call @scene_push_transform(%s, %f1, %f0, %f0, %f1, %xf, %yf) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
    %tbad = arith.cmpi slt, %t, %c0 : i64
    %r = scf.if %tbad -> (i64) {
      scf.yield %t : i64
    } else {
      %id = llvm.call @scene_add_path(%s, %p, %stroke, %sw, %color) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
      %pop = llvm.call @scene_pop_transform(%s) : (!llvm.ptr) -> i64
      %idbad = arith.cmpi slt, %id, %c0 : i64
      %popbad = arith.cmpi slt, %pop, %c0 : i64
      %r0 = arith.select %popbad, %pop, %t : i64
      %v = arith.select %idbad, %id, %r0 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @icon_add(%s: !llvm.ptr, %name: !llvm.ptr, %len: i64, %x: i64, %y: i64, %px: i64, %sw: f64, %color: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rm = func.call @room(%s) : (!llvm.ptr) -> i64
    %nroom = arith.cmpi slt, %rm, %c0 : i64
    cf.cond_br %nroom, ^ret(%rm : i64), ^get
  ^get:
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %e = func.call @icon_path(%name, %len, %px, %sw, %slot) : (!llvm.ptr, i64, i64, f64, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    cf.cond_br %bad, ^ret(%e : i64), ^draw
  ^draw:
    %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
    %r = func.call @place(%s, %p, %x, %y, %sw, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, f64, i64) -> i64
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @icon_add_svg(%s: !llvm.ptr, %d: !llvm.ptr, %len: i64, %x: i64, %y: i64, %px: i64, %sw: f64, %color: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = arith.constant 0.0 : f64
    %half = arith.constant 0.5 : f64
    %pxmax = layout.constant @ICON_PX_MAX
    %grid = layout.constant @ICON_GRID
    %null = llvm.mlir.zero : !llvm.ptr
    %pxlo = arith.cmpi slt, %px, %c1 : i64
    %pxhi = arith.cmpi sgt, %px, %pxmax : i64
    %pxf = arith.sitofp %px : i64 to f64
    %swpos = arith.cmpf ogt, %sw, %z : f64
    %swfit = arith.cmpf ole, %sw, %pxf : f64
    %swok = arith.andi %swpos, %swfit : i1
    %true = arith.constant true
    %swbad = arith.xori %swok, %true : i1
    %b0 = arith.ori %pxlo, %pxhi : i1
    %bad = arith.ori %b0, %swbad : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^room
  ^room:
    %rm = func.call @room(%s) : (!llvm.ptr) -> i64
    %nroom = arith.cmpi slt, %rm, %c0 : i64
    cf.cond_br %nroom, ^ret(%rm : i64), ^new
  ^new:
    %p = llvm.call @path_new() : () -> !llvm.ptr
    %oom = llvm.icmp "eq" %p, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^parse
  ^parse:
    %swh = arith.addf %sw, %half : f64
    %swi = arith.fptosi %swh : f64 to i64
    %hint = arith.andi %swi, %c1 : i64
    %hf = arith.sitofp %hint : i64 to f64
    %off = arith.mulf %hf, %half : f64
    %gf = arith.sitofp %grid : i64 to f64
    %scale = arith.divf %pxf, %gf : f64
    %e = func.call @svg_path_parse(%p, %d, %len, %scale, %off, %off) : (!llvm.ptr, !llvm.ptr, i64, f64, f64, f64) -> i64
    %perr = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %perr -> (i64) {
      scf.yield %e : i64
    } else {
      %v = func.call @place(%s, %p, %x, %y, %sw, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, f64, i64) -> i64
      scf.yield %v : i64
    }
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }
}
