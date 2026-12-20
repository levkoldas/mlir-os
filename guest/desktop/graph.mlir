// Time-series graph (docs/DESIGN.md Components, System monitor): up to
// GRAPH_SERIES_MAX series of non-negative samples scrolling right to left
// across a rectangle of a retained scene (render/scene.mlir), newest at
// the right edge, with a value axis from zero.
//
// Look (every value a theme token times the style's scale): the primary
// series in its role (System Blue, TH_ACCENT), comparisons in theirs
// (TH_INK2 / TH_INK3), each a stroked path TH_SP_XXS wide drawn primary
// last; under the primary a translucent area (its colour at
// GRAPH_AREA_ALPHA, the selection token's alpha) down to the baseline (a
// 1-device-pixel TH_CONTROL rule along the bottom); grid lines (1 device
// pixel, TH_HAIRLINE) at the axis labels above zero, each label in
// FACE_MONO (TH_PX_MONO / TH_LH_MONO, TH_INK3) just below its line at the
// left; the threshold as a 1-pixel TH_INK3 rule; the newest primary value
// in FACE_MONO, TH_INK1, right-aligned TH_SP_SM from the right edge.  The
// State Is Rare Rule: while the newest primary sample is past the
// threshold, the primary line, its area and the value take the style's
// state role (TH_WARNING / TH_CRITICAL), and an onset marker (a 1-pixel
// vertical rule and a TH_SP_SM dot on the threshold, in the state role)
// sits where the series crossed it, until the series drops back or the
// crossing scrolls out.  Everything sits inside a rectangular clip of the
// graph's box, so every edit's damage stays within the box.
//
// Incremental updates (Still Water: a push edits what changed, nothing is
// rebuilt): the graph owns GRAPH_CMDS commands added once by graph_new;
// a push replaces the two or more path commands (scene_set_path: the
// series and the area; every point moves when the series scrolls, so a
// path is a fresh polyline of at most ~width / (2 px) points, which the
// scene flattens in O(points)), rewrites the value text only when its
// string changes (scene_set_text: Geist Mono's fixed advance keeps the
// glyph cells, so the layout edit and the damage cover the changed
// digits), and moves the onset marker; grid lines and axis labels change
// only when the window maximum moves the axis to another labeling.
// Samples live in a ring (absolute index i at i mod cap); the window
// maximum is a monotonic deque of (index, row maximum) pairs (the
// ascending-minima / sliding-window-maximum algorithm, D. Lemire,
// "Streaming Maximum-Minimum Filter Using No More than Three Comparisons
// per Element", Nordic J. of Computing 13(4), 2006): O(1) amortised per
// push.
//
// Downsampling: when the window holds more samples than the width has
// points (TH_SP_XXS logical px per point), each series is reduced by
// Largest-Triangle-Three-Buckets (lib/plot/lttb.mlir, Steinarsson 2013)
// with buckets of B samples aligned to the absolute sample index: bucket
// b >= 1 holds [(b - 1) B + 1, b B + 1), bucket 0 the first sample.
// Bucket b's pick is fixed (frozen) once bucket b + 1 is complete, from
// the pick of b - 1 and the mean of b + 1 -- exactly batch LTTB's choice
// for those buckets -- so a push costs O(B) amortised picks and the drawn
// line never re-picks history: no shimmer as the window scrolls (batch
// LTTB over a sliding window moves every bucket edge each sample).  The
// newest complete bucket gets a provisional pick against the mean of the
// incomplete one, and the newest sample is always drawn.  The line enters
// from the last pick left of the window (clipped), so it scrolls
// continuously.  With n = (m - 2) B + 2 samples the points are batch
// lttb(n, m)'s.  B = 1 (no downsampling) when the window fits.
//
// Value axis (lib/plot/ticks.mlir, Talbot, Lin and Hanrahan's extended
// Wilkinson labeling from zero): the data maximum is the window maximum of
// all series (at least the style's floor) or the style's fixed ymax, in
// display units (COUNT 1; PERMILLE percent; BYTES and BYTES_S the largest
// power of 1024 / 1000 not above it, so labels read "1.5 MB/s"); target
// label count m = 1 + plot height / ((TH_SP_XL + TH_SP_MD) scale),
// 2..GRAPH_TICKS_MAX; labels with the fewest decimals that show the step.
// The axis top is the last label.
//
// API (g a graph; style a @graph_style, guest/layout/graph.mlir, copied):
//   graph_new(scene, x, y, w, h, style) -> g | null: a graph in the box
//       (x, y, w, h) (device px, w, h >= 2) appending GRAPH_CMDS commands
//       to scene; null for an invalid style or box, a scene without room
//       for GRAPH_CMDS more commands, or out of memory (commands already
//       added then stay in the scene, empty or inside their closed clip:
//       they draw nothing).  Colours are read from the current scheme.
//       O(window) memory: samples 2 window + 4 per series, picks
//       window + 3 per series, deque window + 1, points window + 8.
//   graph_push(g, v) -> 0 | -EINVAL (v < 0 or more than one series) |
//       -ENOMEM: appends one sample to a one-series graph
//   graph_push_row(g, vals) -> 0 | -EINVAL | -ENOMEM: one sample per
//       series (vals: nseries i64 >= 0).  On -ENOMEM the sample is kept and
//       the drawing catches up with the next push.  O(points + B)
//       amortised, plus O(labels) when the axis changes.
//   graph_push_rows(g, rows, n) -> 0 | -EINVAL (n < 0 or a value < 0:
//       nothing appended) | -ENOMEM: n rows (row-major, nseries each)
//       appended and drawn once (filling a graph with history)
//   graph_clear(g) -> 0 | -ENOMEM: no samples (the series empty, the axis
//       at its floor or fixed top)
//   graph_resize(g, x, y, w, h) -> 0 | -EINVAL | -ENOMEM: a new box (the
//       clip, the bucket size and every command placed again; picks are
//       made again from the kept samples when B changes: O(window))
//   graph_restyle(g, style) -> 0 | -EINVAL | -ENOMEM: a new style (units,
//       roles, threshold, axis, flags; scale, window and nseries must stay)
//       and the current scheme's colours (the theme listener's job)
//   graph_free(g)            clips the graph's commands away (they stay
//       in the scene, drawing nothing) and frees the graph
//   graph_points(g, s, out, max) -> n | -EINVAL: the absolute sample
//       indices series s is drawn through, ascending (n <= window + 8)
//   graph_label(g, which, buf, cap) -> bytes | -EINVAL | -ENOSPC: label
//       text: which 0 the current value, 1..k-1 the axis label of i steps
//   graph_axis(g, out) -> k: out[0] = k labels, out[1] = top (value units,
//       rounded), out[2] = decimals of the labels
//   graph_format(unit, v, buf, cap) -> bytes | -EINVAL | -ENOSPC: v
//       (>= 0) as the current-value label shows it (not NUL-terminated):
//       COUNT "1234"; PERMILLE "42.5%"; BYTES "512 B", "1.50 KiB", "12.3
//       MiB", "1023 GiB" (three significant digits, IEC powers of 1024);
//       BYTES_S the same with SI powers of 1000 ("12.3 MB/s")
// Concurrency: a graph belongs to the task that edits its scene.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @theme_color(i64) -> i64
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_path(!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
  llvm.func @scene_push_clip(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_pop_clip(!llvm.ptr) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_text(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_set_origin(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_set_path(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_set_clip(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @path_new() -> !llvm.ptr
  llvm.func @path_release(!llvm.ptr)
  llvm.func @path_move_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_line_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_close(!llvm.ptr) -> i64
  llvm.func @text_measure(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ticks_extended(f64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @lttb_mean(!llvm.ptr, i64, i64, i64) -> f64
  llvm.func @lttb_pick(!llvm.ptr, i64, i64, i64, f64, f64, f64, f64) -> i64

  // Unit suffixes, 4-byte slots: IEC bytes and SI bytes per second.
  llvm.mlir.global internal constant @graph_iec("B\00\00\00KiB\00MiB\00GiB\00TiB\00PiB\00") : !llvm.array<24 x i8>
  llvm.mlir.global internal constant @graph_si("B/s\00kB/sMB/sGB/sTB/sPB/s") : !llvm.array<24 x i8>

  //===-- small helpers ------------------------------------------------------===//

  func.func private @sty(%g: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %g, @graph::@style : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @scale(%g: !llvm.ptr) -> i64 {
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %v = layout.load %st, @graph_style::@scale : !llvm.ptr -> i64
    return %v : i64
  }
  // Token v (logical px) in device px.
  func.func private @dev(%g: !llvm.ptr, %v: i64) -> i64 {
    %s = func.call @scale(%g) : (!llvm.ptr) -> i64
    %r = arith.muli %v, %s : i64
    return %r : i64
  }
  // Address of sample i of series s.
  func.func private @slot(%g: !llvm.ptr, %s: i64, %i: i64) -> !llvm.ptr {
    %vals = layout.load %g, @graph::@vals : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %g, @graph::@cap : !llvm.ptr -> i64
    %r = arith.remui %i, %cap : i64
    %b = arith.muli %s, %cap : i64
    %o = arith.addi %b, %r : i64
    %p = llvm.getelementptr %vals[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @sample(%g: !llvm.ptr, %s: i64, %i: i64) -> i64 {
    %p = func.call @slot(%g, %s, %i) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  // Series s's ring (for lib/plot/lttb.mlir: sample i at ring[i mod cap]).
  func.func private @ring(%g: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %vals = layout.load %g, @graph::@vals : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %g, @graph::@cap : !llvm.ptr -> i64
    %o = arith.muli %s, %cap : i64
    %p = llvm.getelementptr %vals[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @selp(%g: !llvm.ptr, %s: i64, %b: i64) -> !llvm.ptr {
    %sel = layout.load %g, @graph::@sel : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %g, @graph::@selcap : !llvm.ptr -> i64
    %r = arith.remui %b, %cap : i64
    %bb = arith.muli %s, %cap : i64
    %o = arith.addi %bb, %r : i64
    %p = llvm.getelementptr %sel[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @pow10(%d: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %r = scf.for %i = %c0 to %d step %c1 iter_args(%p = %c1) -> (i64) : i64 {
      %p1 = arith.muli %p, %c10 : i64
      scf.yield %p1 : i64
    }
    return %r : i64
  }

  //===-- formatting ---------------------------------------------------------===//

  // Decimal digits of v >= 0 at buf + at; returns the new end.
  func.func private @put_digits(%buf: !llvm.ptr, %at: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %r:2 = scf.while (%t = %v, %k = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi uge, %t, %c10 : i64
      scf.condition(%more) %t, %k : i64, i64
    } do {
    ^bb0(%t2: i64, %k2: i64):
      %t3 = arith.divui %t2, %c10 : i64
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %t3, %k3 : i64, i64
    }
    %end = arith.addi %at, %r#1 : i64
    %x = scf.for %i = %c0 to %r#1 step %c1 iter_args(%x = %v) -> (i64) : i64 {
      %e1 = arith.subi %end, %c1 : i64
      %pos = arith.subi %e1, %i : i64
      %d = arith.remui %x, %c10 : i64
      %ch = arith.addi %d, %c48 : i64
      %c8 = arith.trunci %ch : i64 to i8
      %p = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %c8, %p : i8, !llvm.ptr
      %x1 = arith.divui %x, %c10 : i64
      scf.yield %x1 : i64
    }
    return %end : i64
  }

  func.func private @put_byte(%buf: !llvm.ptr, %at: i64, %ch: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %ch, %p : i8, !llvm.ptr
    %r = arith.addi %at, %c1 : i64
    return %r : i64
  }

  // scaled / 10^dec with dec decimals ("12.30").
  func.func private @put_fixed(%buf: !llvm.ptr, %at: i64, %scaled: i64, %dec: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %dot = arith.constant 46 : i8
    %p10 = func.call @pow10(%dec) : (i64) -> i64
    %ip = arith.divui %scaled, %p10 : i64
    %fr = arith.remui %scaled, %p10 : i64
    %a1 = func.call @put_digits(%buf, %at, %ip) : (!llvm.ptr, i64, i64) -> i64
    %has = arith.cmpi sgt, %dec, %c0 : i64
    %r = scf.if %has -> (i64) {
      %a2 = func.call @put_byte(%buf, %a1, %dot) : (!llvm.ptr, i64, i8) -> i64
      %end = arith.addi %a2, %dec : i64
      %x = scf.for %i = %c0 to %dec step %c1 iter_args(%x = %fr) -> (i64) : i64 {
        %e1 = arith.subi %end, %c1 : i64
        %pos = arith.subi %e1, %i : i64
        %d = arith.remui %x, %c10 : i64
        %ch = arith.addi %d, %c48 : i64
        %c8 = arith.trunci %ch : i64 to i8
        %p = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %c8, %p : i8, !llvm.ptr
        %x1 = arith.divui %x, %c10 : i64
        scf.yield %x1 : i64
      }
      scf.yield %end : i64
    } else {
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  // The unit suffix of power e: "%" (PERMILLE), " " and the IEC / SI
  // symbol (BYTES / BYTES_S), nothing (COUNT).
  func.func private @put_suffix(%buf: !llvm.ptr, %at: i64, %unit: i64, %e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %pct = arith.constant 37 : i8
    %sp = arith.constant 32 : i8
    %upm = layout.constant @GRAPH_UNIT_PERMILLE
    %ub = layout.constant @GRAPH_UNIT_BYTES
    %ubs = layout.constant @GRAPH_UNIT_BYTES_S
    %ispm = arith.cmpi eq, %unit, %upm : i64
    %isb = arith.cmpi eq, %unit, %ub : i64
    %isbs = arith.cmpi eq, %unit, %ubs : i64
    %anyb = arith.ori %isb, %isbs : i1
    %r = scf.if %ispm -> (i64) {
      %a = func.call @put_byte(%buf, %at, %pct) : (!llvm.ptr, i64, i8) -> i64
      scf.yield %a : i64
    } else {
      %r2 = scf.if %anyb -> (i64) {
        %a = func.call @put_byte(%buf, %at, %sp) : (!llvm.ptr, i64, i8) -> i64
        %iec = llvm.mlir.addressof @graph_iec : !llvm.ptr
        %si = llvm.mlir.addressof @graph_si : !llvm.ptr
        %tab = arith.select %isb, %iec, %si : !llvm.ptr
        %e0 = arith.cmpi eq, %e, %c0 : i64
        // IEC: "B" then 3 bytes; SI: "B/s" then 4.
        %l0 = arith.select %isb, %c1, %c3 : i64
        %l1 = arith.select %isb, %c3, %c4 : i64
        %len = arith.select %e0, %l0, %l1 : i64
        %off = arith.muli %e, %c4 : i64
        %src = llvm.getelementptr %tab[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %dst = llvm.getelementptr %buf[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.call @memcpy(%dst, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %end = arith.addi %a, %len : i64
        scf.yield %end : i64
      } else {
        scf.yield %at : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // round(v 10^d / D) for v >= 0 (binary64: exact while v 10^d < 2^53).
  func.func private @scaled(%v: i64, %d: i64, %div: i64) -> i64 {
    %half = arith.constant 0.5 : f64
    %p = func.call @pow10(%d) : (i64) -> i64
    %vf = arith.sitofp %v : i64 to f64
    %pf = arith.sitofp %p : i64 to f64
    %df = arith.sitofp %div : i64 to f64
    %n = arith.mulf %vf, %pf : f64
    %q = arith.divf %n, %df : f64
    %r = arith.addf %q, %half : f64
    %f = math.floor %r : f64
    %i = arith.fptosi %f : f64 to i64
    return %i : i64
  }

  // The current-value text of v >= 0 into buf (at least 40 bytes).
  func.func private @fmt_value(%unit: i64, %v: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c1000 = arith.constant 1000 : i64
    %c1024 = arith.constant 1024 : i64
    %uc = layout.constant @GRAPH_UNIT_COUNT
    %upm = layout.constant @GRAPH_UNIT_PERMILLE
    %ub = layout.constant @GRAPH_UNIT_BYTES
    %iscount = arith.cmpi eq, %unit, %uc : i64
    %ispm = arith.cmpi eq, %unit, %upm : i64
    %r = scf.if %iscount -> (i64) {
      %a = func.call @put_digits(%buf, %c0, %v) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %a : i64
    } else {
      %r2 = scf.if %ispm -> (i64) {
        %a = func.call @put_fixed(%buf, %c0, %v, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
        %b = func.call @put_suffix(%buf, %a, %unit, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %b : i64
      } else {
        %isb = arith.cmpi eq, %unit, %ub : i64
        %base = arith.select %isb, %c1024, %c1000 : i64
        // e: the largest power with base^e <= v (at most 5).
        %pe:2 = scf.while (%e = %c0, %d = %c1) : (i64, i64) -> (i64, i64) {
          %lt = arith.cmpi ult, %e, %c5 : i64
          %nd = arith.muli %d, %base : i64
          %ge = arith.cmpi uge, %v, %nd : i64
          %go = arith.andi %lt, %ge : i1
          scf.condition(%go) %e, %d : i64, i64
        } do {
        ^bb0(%e2: i64, %d2: i64):
          %e3 = arith.addi %e2, %c1 : i64
          %d3 = arith.muli %d2, %base : i64
          scf.yield %e3, %d3 : i64, i64
        }
        %plain = arith.cmpi eq, %pe#0, %c0 : i64
        %r3 = scf.if %plain -> (i64) {
          %a = func.call @put_digits(%buf, %c0, %v) : (!llvm.ptr, i64, i64) -> i64
          %b = func.call @put_suffix(%buf, %a, %unit, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %b : i64
        } else {
          // Three significant digits: 2 decimals below 10, 1 below 100,
          // none below the base; past that the next power.
          %s2 = func.call @scaled(%v, %c2, %pe#1) : (i64, i64, i64) -> i64
          %s1 = func.call @scaled(%v, %c1, %pe#1) : (i64, i64, i64) -> i64
          %s0 = func.call @scaled(%v, %c0, %pe#1) : (i64, i64, i64) -> i64
          %ok2 = arith.cmpi ult, %s2, %c1000 : i64
          %ok1 = arith.cmpi ult, %s1, %c1000 : i64
          %ok0a = arith.cmpi ult, %s0, %base : i64
          %top = arith.cmpi eq, %pe#0, %c5 : i64
          %ok0 = arith.ori %ok0a, %top : i1
          %nd = arith.muli %pe#1, %base : i64
          %ne = arith.addi %pe#0, %c1 : i64
          %sn = func.call @scaled(%v, %c2, %nd) : (i64, i64, i64) -> i64
          %d01 = arith.select %ok0, %c0, %c2 : i64
          %v01 = arith.select %ok0, %s0, %sn : i64
          %e01 = arith.select %ok0, %pe#0, %ne : i64
          %d1 = arith.select %ok1, %c1, %d01 : i64
          %v1 = arith.select %ok1, %s1, %v01 : i64
          %e1 = arith.select %ok1, %pe#0, %e01 : i64
          %dd = arith.select %ok2, %c2, %d1 : i64
          %vv = arith.select %ok2, %s2, %v1 : i64
          %ee = arith.select %ok2, %pe#0, %e1 : i64
          %a = func.call @put_fixed(%buf, %c0, %vv, %dd) : (!llvm.ptr, i64, i64, i64) -> i64
          %b = func.call @put_suffix(%buf, %a, %unit, %ee) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %b : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @graph_format(%unit: i64, %v: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %ubs = layout.constant @GRAPH_UNIT_BYTES_S
    %u0 = arith.cmpi sge, %unit, %c0 : i64
    %u1 = arith.cmpi sle, %unit, %ubs : i64
    %vp = arith.cmpi sge, %v, %c0 : i64
    %u = arith.andi %u0, %u1 : i1
    %ok = arith.andi %u, %vp : i1
    cf.cond_br %ok, ^fmt, ^bad
  ^bad:
    return %einval : i64
  ^fmt:
    %c40 = arith.constant 40 : i64
    %tmp = llvm.alloca %c40 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = func.call @fmt_value(%unit, %v, %tmp) : (i64, i64, !llvm.ptr) -> i64
    %fits = arith.cmpi sle, %n, %cap : i64
    cf.cond_br %fits, ^copy, ^full
  ^full:
    return %enospc : i64
  ^copy:
    %x = llvm.call @memcpy(%buf, %tmp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %n : i64
  }

  // Power of the display divisor (div = base^e).
  func.func private @div_power(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1000 = arith.constant 1000 : i64
    %c1024 = arith.constant 1024 : i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %unit = layout.load %st, @graph_style::@unit : !llvm.ptr -> i64
    %ub = layout.constant @GRAPH_UNIT_BYTES
    %ubs = layout.constant @GRAPH_UNIT_BYTES_S
    %isb = arith.cmpi eq, %unit, %ub : i64
    %isbs = arith.cmpi eq, %unit, %ubs : i64
    %anyb = arith.ori %isb, %isbs : i1
    %base = arith.select %isb, %c1024, %c1000 : i64
    %div = layout.load %g, @graph::@div : !llvm.ptr -> i64
    %r = scf.if %anyb -> (i64) {
      %e:2 = scf.while (%t = %div, %k = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ugt, %t, %c1 : i64
        scf.condition(%more) %t, %k : i64, i64
      } do {
      ^bb0(%t2: i64, %k2: i64):
        %t3 = arith.divui %t2, %base : i64
        %k3 = arith.addi %k2, %c1 : i64
        scf.yield %t3, %k3 : i64, i64
      }
      scf.yield %e#1 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Axis label i (i steps) into buf (at least 40 bytes); its length.
  func.func private @fmt_tick(%g: !llvm.ptr, %i: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %half = arith.constant 0.5 : f64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %unit = layout.load %st, @graph_style::@unit : !llvm.ptr -> i64
    %step = layout.load %g, @graph::@step : !llvm.ptr -> f64
    %dec = layout.load %g, @graph::@dec : !llvm.ptr -> i64
    %if = arith.sitofp %i : i64 to f64
    %v = arith.mulf %if, %step : f64
    %p = func.call @pow10(%dec) : (i64) -> i64
    %pf = arith.sitofp %p : i64 to f64
    %vs = arith.mulf %v, %pf : f64
    %vr = arith.addf %vs, %half : f64
    %fl = math.floor %vr : f64
    %sc = arith.fptosi %fl : f64 to i64
    %a = func.call @put_fixed(%buf, %c0, %sc, %dec) : (!llvm.ptr, i64, i64, i64) -> i64
    %e = func.call @div_power(%g) : (!llvm.ptr) -> i64
    %b = func.call @put_suffix(%buf, %a, %unit, %e) : (!llvm.ptr, i64, i64, i64) -> i64
    return %b : i64
  }

  //===-- style and geometry -------------------------------------------------===//

  func.func private @role_ok(%r: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %n = layout.constant @TH_ROLES
    %a = arith.cmpi sge, %r, %c0 : i64
    %b = arith.cmpi slt, %r, %n : i64
    %ok = arith.andi %a, %b : i1
    return %ok : i1
  }

  func.func private @style_ok(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %true = arith.constant true
    %scale = layout.load %st, @graph_style::@scale : !llvm.ptr -> i64
    %unit = layout.load %st, @graph_style::@unit : !llvm.ptr -> i64
    %win = layout.load %st, @graph_style::@window : !llvm.ptr -> i64
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %sr = layout.load %st, @graph_style::@state_role : !llvm.ptr -> i64
    %thr = layout.load %st, @graph_style::@threshold : !llvm.ptr -> i64
    %ymax = layout.load %st, @graph_style::@ymax : !llvm.ptr -> i64
    %flo = layout.load %st, @graph_style::@floor : !llvm.ptr -> i64
    %fl = layout.load %st, @graph_style::@flags : !llvm.ptr -> i64
    %ubs = layout.constant @GRAPH_UNIT_BYTES_S
    %wmax = layout.constant @GRAPH_WINDOW_MAX
    %smax = layout.constant @GRAPH_SERIES_MAX
    %none = layout.constant @GRAPH_NO_THRESHOLD
    %k0 = arith.cmpi sge, %scale, %c1 : i64
    %k1 = arith.cmpi sge, %unit, %c0 : i64
    %k2 = arith.cmpi sle, %unit, %ubs : i64
    %k3 = arith.cmpi sge, %win, %c2 : i64
    %k4 = arith.cmpi sle, %win, %wmax : i64
    %k5 = arith.cmpi sge, %ns, %c1 : i64
    %k6 = arith.cmpi sle, %ns, %smax : i64
    %k7 = func.call @role_ok(%sr) : (i64) -> i1
    %k8 = arith.cmpi sge, %thr, %none : i64
    %k9 = arith.cmpi sge, %ymax, %c0 : i64
    %k10 = arith.cmpi sgt, %flo, %c0 : i64
    %k11 = arith.cmpi sge, %fl, %c0 : i64
    %k12 = arith.cmpi sle, %fl, %c7 : i64
    %a0 = arith.andi %k0, %k1 : i1
    %a1 = arith.andi %k2, %k3 : i1
    %a2 = arith.andi %k4, %k5 : i1
    %a3 = arith.andi %k6, %k7 : i1
    %a4 = arith.andi %k8, %k9 : i1
    %a5 = arith.andi %k10, %k11 : i1
    %b0 = arith.andi %a0, %a1 : i1
    %b1 = arith.andi %a2, %a3 : i1
    %b2 = arith.andi %a4, %a5 : i1
    %b3 = arith.andi %b0, %b1 : i1
    %b4 = arith.andi %b2, %k12 : i1
    %base = arith.andi %b3, %b4 : i1
    // Every series role (only when nseries is in range).
    %roles = scf.if %b1 -> (i1) {
      %r = scf.for %s = %c0 to %ns step %c1 iter_args(%ok = %true) -> (i1) : i64 {
        %role = layout.load %st, @graph_style::@role[%s] : !llvm.ptr -> i64
        %rk = func.call @role_ok(%role) : (i64) -> i1
        %ok1 = arith.andi %ok, %rk : i1
        scf.yield %ok1 : i1
      }
      scf.yield %r : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %all = arith.andi %base, %roles : i1
    return %all : i1
  }

  // Plot rows, point and label targets and the bucket size of the box.
  func.func private @geom(%g: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %y = layout.load %g, @graph::@y : !llvm.ptr -> i64
    %w = layout.load %g, @graph::@w : !llvm.ptr -> i64
    %h = layout.load %g, @graph::@h : !llvm.ptr -> i64
    %xs = layout.constant @TH_SP_XS
    %xxs = layout.constant @TH_SP_XXS
    %xl = layout.constant @TH_SP_XL
    %md = layout.constant @TH_SP_MD
    %tmax = layout.constant @GRAPH_TICKS_MAX
    %ins = func.call @dev(%g, %xs) : (!llvm.ptr, i64) -> i64
    %yb0 = arith.addi %y, %h : i64
    %py1 = arith.subi %yb0, %c1 : i64
    %t0 = arith.addi %y, %ins : i64
    %t1 = arith.subi %py1, %c1 : i64
    %py0a = arith.minsi %t0, %t1 : i64
    %py0 = arith.maxsi %py0a, %y : i64
    layout.store %py0, %g, @graph::@py0 : i64, !llvm.ptr
    layout.store %py1, %g, @graph::@py1 : i64, !llvm.ptr
    %ptw = func.call @dev(%g, %xxs) : (!llvm.ptr, i64) -> i64
    %pts0 = arith.divsi %w, %ptw : i64
    %pts = arith.maxsi %pts0, %c2 : i64
    layout.store %pts, %g, @graph::@pts : i64, !llvm.ptr
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %win = layout.load %st, @graph_style::@window : !llvm.ptr -> i64
    %fits = arith.cmpi sle, %win, %pts : i64
    %wp = arith.addi %win, %pts : i64
    %wp1 = arith.subi %wp, %c1 : i64
    %bk = arith.divsi %wp1, %pts : i64
    %b = arith.select %fits, %c1, %bk : i64
    layout.store %b, %g, @graph::@bucket : i64, !llvm.ptr
    %gap0 = arith.addi %xl, %md : i64
    %gap = func.call @dev(%g, %gap0) : (!llvm.ptr, i64) -> i64
    %ph = arith.subi %py1, %py0 : i64
    %q = arith.divsi %ph, %gap : i64
    %m0 = arith.addi %q, %c1 : i64
    %m1 = arith.maxsi %m0, %c2 : i64
    %m = arith.minsi %m1, %tmax : i64
    layout.store %m, %g, @graph::@m : i64, !llvm.ptr
    return
  }

  //===-- samples, picks, window maximum ------------------------------------===//

  // Fixes bucket b's pick for every series (bucket b + 1 is complete).
  func.func private @freeze(%g: !llvm.ptr, %b: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %half = arith.constant 0.5 : f64
    %bk = layout.load %g, @graph::@bucket : !llvm.ptr -> i64
    %cap = layout.load %g, @graph::@cap : !llvm.ptr -> i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %bm1 = arith.subi %b, %c1 : i64
    %lo0 = arith.muli %bm1, %bk : i64
    %lo = arith.addi %lo0, %c1 : i64
    %hi = arith.addi %lo, %bk : i64
    %nhi = arith.addi %hi, %bk : i64
    %xs = arith.addi %hi, %nhi : i64
    %xs1 = arith.subi %xs, %c1 : i64
    %xsf = arith.sitofp %xs1 : i64 to f64
    %cx = arith.mulf %xsf, %half : f64
    scf.for %s = %c0 to %ns step %c1 : i64 {
      %ring = func.call @ring(%g, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %ap = func.call @selp(%g, %s, %bm1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %a = llvm.load %ap : !llvm.ptr -> i64
      %av = func.call @sample(%g, %s, %a) : (!llvm.ptr, i64, i64) -> i64
      %ax = arith.sitofp %a : i64 to f64
      %ay = arith.sitofp %av : i64 to f64
      %cy = llvm.call @lttb_mean(%ring, %cap, %hi, %nhi) : (!llvm.ptr, i64, i64, i64) -> f64
      %j = llvm.call @lttb_pick(%ring, %cap, %lo, %hi, %ax, %ay, %cx, %cy) : (!llvm.ptr, i64, i64, i64, f64, f64, f64, f64) -> i64
      %sp = func.call @selp(%g, %s, %b) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      llvm.store %j, %sp : i64, !llvm.ptr
    }
    return
  }

  // Freezes every bucket whose successor is complete: bucket b once
  // total >= (b + 1) B + 1.
  func.func private @freeze_ready(%g: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %bk = layout.load %g, @graph::@bucket : !llvm.ptr -> i64
    %n = layout.load %g, @graph::@total : !llvm.ptr -> i64
    %f0 = layout.load %g, @graph::@frozen : !llvm.ptr -> i64
    %f = scf.while (%f = %f0) : (i64) -> i64 {
      %b2 = arith.addi %f, %c2 : i64
      %need0 = arith.muli %b2, %bk : i64
      %need = arith.addi %need0, %c1 : i64
      %ready = arith.cmpi sge, %n, %need : i64
      scf.condition(%ready) %f : i64
    } do {
    ^bb0(%f2: i64):
      %b = arith.addi %f2, %c1 : i64
      func.call @freeze(%g, %b) : (!llvm.ptr, i64) -> ()
      scf.yield %b : i64
    }
    layout.store %f, %g, @graph::@frozen : i64, !llvm.ptr
    return
  }

  // Picks made again from the kept samples (a new bucket size): buckets
  // whose range is kept get their batch picks, anchored at the last sample
  // of the bucket before the first of them.
  func.func private @refreeze(%g: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %bk = layout.load %g, @graph::@bucket : !llvm.ptr -> i64
    %n = layout.load %g, @graph::@total : !llvm.ptr -> i64
    %cap = layout.load %g, @graph::@cap : !llvm.ptr -> i64
    %selcap = layout.load %g, @graph::@selcap : !llvm.ptr -> i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %nm1 = arith.subi %n, %c1 : i64
    %q = arith.divsi %nm1, %bk : i64
    %fq = arith.subi %q, %c1 : i64
    %some = arith.cmpi sge, %n, %c1 : i64
    %fz = arith.maxsi %fq, %c0 : i64
    %fnew = arith.select %some, %fz, %c0 : i64
    %old0 = arith.subi %n, %cap : i64
    %oldest = arith.maxsi %old0, %c0 : i64
    %ob = arith.addi %oldest, %bk : i64
    %ob1 = arith.subi %ob, %c1 : i64
    %oc = arith.divsi %ob1, %bk : i64
    %b0a = arith.addi %oc, %c1 : i64
    %b0b = arith.subi %fnew, %selcap : i64
    %b0c = arith.addi %b0b, %c2 : i64
    %b0d = arith.maxsi %b0a, %b0c : i64
    %b0e = arith.maxsi %b0d, %c1 : i64
    %f1 = arith.addi %fnew, %c1 : i64
    %b0 = arith.minsi %b0e, %f1 : i64
    %ab = arith.subi %b0, %c1 : i64
    %anchor = arith.muli %ab, %bk : i64
    scf.for %s = %c0 to %ns step %c1 : i64 {
      %p = func.call @selp(%g, %s, %ab) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      llvm.store %anchor, %p : i64, !llvm.ptr
    }
    layout.store %ab, %g, @graph::@sel_lo : i64, !llvm.ptr
    %end = arith.addi %fnew, %c1 : i64
    scf.for %b = %b0 to %end step %c1 : i64 {
      func.call @freeze(%g, %b) : (!llvm.ptr, i64) -> ()
    }
    layout.store %fnew, %g, @graph::@frozen : i64, !llvm.ptr
    return
  }

  func.func private @dq_at(%g: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %dq = layout.load %g, @graph::@dq : !llvm.ptr -> !llvm.ptr
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %win = layout.load %st, @graph_style::@window : !llvm.ptr -> i64
    %n = arith.addi %win, %c1 : i64
    %head = layout.load %g, @graph::@dq_head : !llvm.ptr -> i64
    %i0 = arith.addi %head, %k : i64
    %i = arith.remui %i0, %n : i64
    %o = arith.muli %i, %c2 : i64
    %p = llvm.getelementptr %dq[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Appends (idx, v) to the window-maximum deque and drops what left the
  // window [idx + 1 - window, idx].
  func.func private @dq_push(%g: !llvm.ptr, %idx: i64, %v: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %win = layout.load %st, @graph_style::@window : !llvm.ptr -> i64
    %len0 = layout.load %g, @graph::@dq_len : !llvm.ptr -> i64
    // Back: drop pairs no larger than v (never the maximum again).
    %len1 = scf.while (%l = %len0) : (i64) -> i64 {
      %has = arith.cmpi sgt, %l, %c0 : i64
      %drop = scf.if %has -> (i1) {
        %lm1 = arith.subi %l, %c1 : i64
        %p = func.call @dq_at(%g, %lm1) : (!llvm.ptr, i64) -> !llvm.ptr
        %pv = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %bv = llvm.load %pv : !llvm.ptr -> i64
        %le = arith.cmpi sle, %bv, %v : i64
        scf.yield %le : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%drop) %l : i64
    } do {
    ^bb0(%l2: i64):
      %l3 = arith.subi %l2, %c1 : i64
      scf.yield %l3 : i64
    }
    %p = func.call @dq_at(%g, %len1) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %idx, %p : i64, !llvm.ptr
    %pv = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v, %pv : i64, !llvm.ptr
    %len2 = arith.addi %len1, %c1 : i64
    layout.store %len2, %g, @graph::@dq_len : i64, !llvm.ptr
    // Front: drop indices before the window.
    %s0 = arith.addi %idx, %c1 : i64
    %start = arith.subi %s0, %win : i64
    %n1 = arith.addi %win, %c1 : i64
    scf.while : () -> () {
      %l = layout.load %g, @graph::@dq_len : !llvm.ptr -> i64
      %f = func.call @dq_at(%g, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %fi = llvm.load %f : !llvm.ptr -> i64
      %old = arith.cmpi slt, %fi, %start : i64
      %has = arith.cmpi sgt, %l, %c0 : i64
      %go = arith.andi %has, %old : i1
      scf.condition(%go)
    } do {
      %h = layout.load %g, @graph::@dq_head : !llvm.ptr -> i64
      %h1 = arith.addi %h, %c1 : i64
      %h2 = arith.remui %h1, %n1 : i64
      layout.store %h2, %g, @graph::@dq_head : i64, !llvm.ptr
      %l = layout.load %g, @graph::@dq_len : !llvm.ptr -> i64
      %l1 = arith.subi %l, %c1 : i64
      layout.store %l1, %g, @graph::@dq_len : i64, !llvm.ptr
      scf.yield
    }
    return
  }

  func.func private @window_max(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %l = layout.load %g, @graph::@dq_len : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %l, %c0 : i64
    %r = scf.if %has -> (i64) {
      %f = func.call @dq_at(%g, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %pv = llvm.getelementptr %f[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %v = llvm.load %pv : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // The point indices of series s into out (window + 8 entries).
  func.func private @points(%g: !llvm.ptr, %s: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %half = arith.constant 0.5 : f64
    %n = layout.load %g, @graph::@total : !llvm.ptr -> i64
    %none = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %none, ^empty, ^some
  ^empty:
    return %c0 : i64
  ^some:
    %bk = layout.load %g, @graph::@bucket : !llvm.ptr -> i64
    %f = layout.load %g, @graph::@frozen : !llvm.ptr -> i64
    %selcap = layout.load %g, @graph::@selcap : !llvm.ptr -> i64
    %cap = layout.load %g, @graph::@cap : !llvm.ptr -> i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %win = layout.load %st, @graph_style::@window : !llvm.ptr -> i64
    %start = arith.subi %n, %win : i64
    %blo0 = arith.subi %f, %selcap : i64
    %blo1 = arith.addi %blo0, %c1 : i64
    %slo = layout.load %g, @graph::@sel_lo : !llvm.ptr -> i64
    %blo = arith.maxsi %blo1, %slo : i64
    %f1 = arith.addi %f, %c1 : i64
    // The last pick left of the window enters the plot from outside.
    %first = scf.for %b = %blo to %f1 step %c1 iter_args(%fb = %blo) -> (i64) : i64 {
      %p = func.call @selp(%g, %s, %b) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %i = llvm.load %p : !llvm.ptr -> i64
      %left = arith.cmpi slt, %i, %start : i64
      %nb = arith.select %left, %b, %fb : i64
      scf.yield %nb : i64
    }
    %k1 = scf.for %b = %first to %f1 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %p = func.call @selp(%g, %s, %b) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %i = llvm.load %p : !llvm.ptr -> i64
      %o = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %i, %o : i64, !llvm.ptr
      %kk = arith.addi %k, %c1 : i64
      scf.yield %kk : i64
    }
    // Tail: samples after the last frozen bucket.
    %r00 = arith.muli %f, %bk : i64
    %r0 = arith.addi %r00, %c1 : i64
    %rem = arith.subi %n, %r0 : i64
    %last = arith.subi %n, %c1 : i64
    %ap = func.call @selp(%g, %s, %f) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %a = llvm.load %ap : !llvm.ptr -> i64
    %av = func.call @sample(%g, %s, %a) : (!llvm.ptr, i64, i64) -> i64
    %ax = arith.sitofp %a : i64 to f64
    %ay = arith.sitofp %av : i64 to f64
    %ring = func.call @ring(%g, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %bk1 = arith.addi %bk, %c1 : i64
    %full = arith.cmpi sge, %rem, %bk1 : i64
    %two = arith.cmpi sge, %rem, %c2 : i64
    %k2 = scf.if %two -> (i64) {
      // A provisional pick: the complete bucket against the mean of the
      // incomplete one, or the rest against the newest sample.
      %hi = arith.addi %r0, %bk : i64
      %plo = arith.select %full, %hi, %last : i64
      %phi = arith.select %full, %hi, %last : i64
      %cy = scf.if %full -> (f64) {
        %m = llvm.call @lttb_mean(%ring, %cap, %hi, %n) : (!llvm.ptr, i64, i64, i64) -> f64
        scf.yield %m : f64
      } else {
        %lv = func.call @sample(%g, %s, %last) : (!llvm.ptr, i64, i64) -> i64
        %lf = arith.sitofp %lv : i64 to f64
        scf.yield %lf : f64
      }
      %xs = arith.addi %plo, %last : i64
      %xsf = arith.sitofp %xs : i64 to f64
      %cx = arith.mulf %xsf, %half : f64
      %j = llvm.call @lttb_pick(%ring, %cap, %r0, %phi, %ax, %ay, %cx, %cy) : (!llvm.ptr, i64, i64, i64, f64, f64, f64, f64) -> i64
      %o = llvm.getelementptr %out[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %j, %o : i64, !llvm.ptr
      %kk = arith.addi %k1, %c1 : i64
      scf.yield %kk : i64
    } else {
      scf.yield %k1 : i64
    }
    %one = arith.cmpi sge, %rem, %c1 : i64
    %k3 = scf.if %one -> (i64) {
      %o = llvm.getelementptr %out[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %last, %o : i64, !llvm.ptr
      %kk = arith.addi %k2, %c1 : i64
      scf.yield %kk : i64
    } else {
      scf.yield %k2 : i64
    }
    return %k3 : i64
  }

  //===-- drawing ------------------------------------------------------------===//

  // Device x of sample i (binary64).
  func.func private @xof(%g: !llvm.ptr, %i: i64) -> f64 {
    %c1 = arith.constant 1 : i64
    %x = layout.load %g, @graph::@x : !llvm.ptr -> i64
    %w = layout.load %g, @graph::@w : !llvm.ptr -> i64
    %n = layout.load %g, @graph::@total : !llvm.ptr -> i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %win = layout.load %st, @graph_style::@window : !llvm.ptr -> i64
    %right = arith.addi %x, %w : i64
    %rf = arith.sitofp %right : i64 to f64
    %wf = arith.sitofp %w : i64 to f64
    %wm1 = arith.subi %win, %c1 : i64
    %wmf = arith.sitofp %wm1 : i64 to f64
    %dx = arith.divf %wf, %wmf : f64
    %n1 = arith.subi %n, %c1 : i64
    %back = arith.subi %n1, %i : i64
    %bf = arith.sitofp %back : i64 to f64
    %off = arith.mulf %bf, %dx : f64
    %r = arith.subf %rf, %off : f64
    return %r : f64
  }

  // Device y of value v (binary64).
  func.func private @yof(%g: !llvm.ptr, %v: f64) -> f64 {
    %py0 = layout.load %g, @graph::@py0 : !llvm.ptr -> i64
    %py1 = layout.load %g, @graph::@py1 : !llvm.ptr -> i64
    %top = layout.load %g, @graph::@top : !llvm.ptr -> f64
    %h = arith.subi %py1, %py0 : i64
    %hf = arith.sitofp %h : i64 to f64
    %b = arith.sitofp %py1 : i64 to f64
    %r0 = arith.divf %v, %top : f64
    %r1 = arith.mulf %r0, %hf : f64
    %r = arith.subf %b, %r1 : f64
    return %r : f64
  }

  // A fresh path through series s's points (area: closed down to the
  // baseline); null when memory runs out.
  func.func private @series_path(%g: !llvm.ptr, %s: i64, %npts: i64, %area: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %buf = layout.load %g, @graph::@pbuf : !llvm.ptr -> !llvm.ptr
    %py1 = layout.load %g, @graph::@py1 : !llvm.ptr -> i64
    %base = arith.sitofp %py1 : i64 to f32
    %p = llvm.call @path_new() : () -> !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    cf.cond_br %ok, ^fill, ^out
  ^fill:
    %err = scf.for %k = %c0 to %npts step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %ip = llvm.getelementptr %buf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %i = llvm.load %ip : !llvm.ptr -> i64
      %v = func.call @sample(%g, %s, %i) : (!llvm.ptr, i64, i64) -> i64
      %vf = arith.sitofp %v : i64 to f64
      %x64 = func.call @xof(%g, %i) : (!llvm.ptr, i64) -> f64
      %y64 = func.call @yof(%g, %vf) : (!llvm.ptr, f64) -> f64
      %x = arith.truncf %x64 : f64 to f32
      %y = arith.truncf %y64 : f64 to f32
      %first = arith.cmpi eq, %k, %c0 : i64
      %r = scf.if %first -> (i64) {
        %r1 = scf.if %area -> (i64) {
          %a = llvm.call @path_move_to(%p, %x, %base) : (!llvm.ptr, f32, f32) -> i64
          %b = llvm.call @path_line_to(%p, %x, %y) : (!llvm.ptr, f32, f32) -> i64
          %ab = arith.minsi %a, %b : i64
          scf.yield %ab : i64
        } else {
          %a = llvm.call @path_move_to(%p, %x, %y) : (!llvm.ptr, f32, f32) -> i64
          // A lone sample: a zero-length segment (a dot, round caps).
          %lone = arith.cmpi eq, %npts, %c1 : i64
          %b = scf.if %lone -> (i64) {
            %l = llvm.call @path_line_to(%p, %x, %y) : (!llvm.ptr, f32, f32) -> i64
            scf.yield %l : i64
          } else {
            scf.yield %c0 : i64
          }
          %ab = arith.minsi %a, %b : i64
          scf.yield %ab : i64
        }
        scf.yield %r1 : i64
      } else {
        %a = llvm.call @path_line_to(%p, %x, %y) : (!llvm.ptr, f32, f32) -> i64
        scf.yield %a : i64
      }
      %e1 = arith.minsi %e, %r : i64
      scf.yield %e1 : i64
    }
    %has = arith.cmpi sgt, %npts, %c0 : i64
    %doclose = arith.andi %area, %has : i1
    %err2 = scf.if %doclose -> (i64) {
      %lk = arith.subi %npts, %c1 : i64
      %ip = llvm.getelementptr %buf[%lk] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %i = llvm.load %ip : !llvm.ptr -> i64
      %x64 = func.call @xof(%g, %i) : (!llvm.ptr, i64) -> f64
      %x = arith.truncf %x64 : f64 to f32
      %a = llvm.call @path_line_to(%p, %x, %base) : (!llvm.ptr, f32, f32) -> i64
      %b = llvm.call @path_close(%p) : (!llvm.ptr) -> i64
      %ab = arith.minsi %a, %b : i64
      %e1 = arith.minsi %err, %ab : i64
      scf.yield %e1 : i64
    } else {
      scf.yield %err : i64
    }
    %bad = arith.cmpi slt, %err2, %c0 : i64
    cf.cond_br %bad, ^drop, ^out
  ^drop:
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    return %z : !llvm.ptr
  ^out:
    %r = arith.select %ok, %p, %z : !llvm.ptr
    return %r : !llvm.ptr
  }

  // Sets command id's path to p (null: -ENOMEM) and drops p.
  func.func private @set_path(%sc: !llvm.ptr, %id: i64, %p: !llvm.ptr) -> i64 {
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %p, %z : !llvm.ptr
    cf.cond_br %none, ^nomem, ^set
  ^nomem:
    return %enomem : i64
  ^set:
    %r = llvm.call @scene_set_path(%sc, %id, %p) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Every series line and the area.
  func.func private @draw_series(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %sc = layout.load %g, @graph::@scene : !llvm.ptr -> !llvm.ptr
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %fl = layout.load %st, @graph_style::@flags : !llvm.ptr -> i64
    %fa = layout.constant @GRAPH_F_AREA
    %ab = arith.andi %fl, %fa : i64
    %areaon = arith.cmpi ne, %ab, %c0 : i64
    %buf = layout.load %g, @graph::@pbuf : !llvm.ptr -> !llvm.ptr
    %err = scf.for %s = %c0 to %ns step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %np = func.call @points(%g, %s, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %lp = func.call @series_path(%g, %s, %np, %false) : (!llvm.ptr, i64, i64, i1) -> !llvm.ptr
      %id = layout.load %g, @graph::@id_line[%s] : !llvm.ptr -> i64
      %r = func.call @set_path(%sc, %id, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %prim = arith.cmpi eq, %s, %c0 : i64
      %ra = scf.if %prim -> (i64) {
        // The area: through the points, or empty without GRAPH_F_AREA.
        %n = arith.select %areaon, %np, %c0 : i64
        %ap = func.call @series_path(%g, %s, %n, %true) : (!llvm.ptr, i64, i64, i1) -> !llvm.ptr
        %aid = layout.load %g, @graph::@id_area : !llvm.ptr -> i64
        %r2 = func.call @set_path(%sc, %aid, %ap) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %r2 : i64
      } else {
        scf.yield %c0 : i64
      }
      %e1 = arith.minsi %e, %r : i64
      %e2 = arith.minsi %e1, %ra : i64
      scf.yield %e2 : i64
    }
    return %err : i64
  }

  // Premultiplied colour c at alpha a / 255.
  func.func private @fade(%c: i64, %a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c127 = arith.constant 127 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %sh = arith.muli %i, %c8 : i64
      %ch0 = arith.shrui %c, %sh : i64
      %ch = arith.andi %ch0, %c255 : i64
      %m = arith.muli %ch, %a : i64
      %m1 = arith.addi %m, %c127 : i64
      %q = arith.divui %m1, %c255 : i64
      %q1 = arith.shli %q, %sh : i64
      %acc1 = arith.ori %acc, %q1 : i64
      scf.yield %acc1 : i64
    }
    return %r : i64
  }

  // Colours of every command from the current scheme and state.
  func.func private @colors(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sc = layout.load %g, @graph::@scene : !llvm.ptr -> !llvm.ptr
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %srole = layout.load %st, @graph_style::@state_role : !llvm.ptr -> i64
    %over0 = layout.load %g, @graph::@over : !llvm.ptr -> i64
    %over = arith.cmpi ne, %over0, %c0 : i64
    %state = func.call @theme_color(%srole) : (i64) -> i64
    %r0 = scf.for %s = %c0 to %ns step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %role = layout.load %st, @graph_style::@role[%s] : !llvm.ptr -> i64
      %col0 = func.call @theme_color(%role) : (i64) -> i64
      %prim = arith.cmpi eq, %s, %c0 : i64
      %pov = arith.andi %prim, %over : i1
      %col = arith.select %pov, %state, %col0 : i64
      layout.store %col, %g, @graph::@line_color[%s] : i64, !llvm.ptr
      %id = layout.load %g, @graph::@id_line[%s] : !llvm.ptr -> i64
      %r = llvm.call @scene_set_color(%sc, %id, %col) : (!llvm.ptr, i64, i64) -> i64
      %e1 = arith.minsi %e, %r : i64
      scf.yield %e1 : i64
    }
    %l0 = layout.load %g, @graph::@line_color[%c0] : !llvm.ptr -> i64
    %aa = layout.constant @GRAPH_AREA_ALPHA
    %area = func.call @fade(%l0, %aa) : (i64, i64) -> i64
    layout.store %area, %g, @graph::@area_color : i64, !llvm.ptr
    %ida = layout.load %g, @graph::@id_area : !llvm.ptr -> i64
    %r1 = llvm.call @scene_set_color(%sc, %ida, %area) : (!llvm.ptr, i64, i64) -> i64
    %tctl = layout.constant @TH_CONTROL
    %thl = layout.constant @TH_HAIRLINE
    %ti3 = layout.constant @TH_INK3
    %ti1 = layout.constant @TH_INK1
    %ctl = func.call @theme_color(%tctl) : (i64) -> i64
    %hl = func.call @theme_color(%thl) : (i64) -> i64
    %ink3 = func.call @theme_color(%ti3) : (i64) -> i64
    %ink1 = func.call @theme_color(%ti1) : (i64) -> i64
    %idb = layout.load %g, @graph::@id_base : !llvm.ptr -> i64
    %r2 = llvm.call @scene_set_color(%sc, %idb, %ctl) : (!llvm.ptr, i64, i64) -> i64
    %idt = layout.load %g, @graph::@id_thr : !llvm.ptr -> i64
    %r3 = llvm.call @scene_set_color(%sc, %idt, %ink3) : (!llvm.ptr, i64, i64) -> i64
    %ngrid = layout.constant @GRAPH_GRID
    %r4 = scf.for %i = %c0 to %ngrid step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %gid = layout.load %g, @graph::@id_grid[%i] : !llvm.ptr -> i64
      %tid = layout.load %g, @graph::@id_tick[%i] : !llvm.ptr -> i64
      %a = llvm.call @scene_set_color(%sc, %gid, %hl) : (!llvm.ptr, i64, i64) -> i64
      %b = llvm.call @scene_set_color(%sc, %tid, %ink3) : (!llvm.ptr, i64, i64) -> i64
      %ab = arith.minsi %a, %b : i64
      %e1 = arith.minsi %e, %ab : i64
      scf.yield %e1 : i64
    }
    %idml = layout.load %g, @graph::@id_mline : !llvm.ptr -> i64
    %idmd = layout.load %g, @graph::@id_mdot : !llvm.ptr -> i64
    %r5 = llvm.call @scene_set_color(%sc, %idml, %state) : (!llvm.ptr, i64, i64) -> i64
    %r6 = llvm.call @scene_set_color(%sc, %idmd, %state) : (!llvm.ptr, i64, i64) -> i64
    %vcol = arith.select %over, %state, %ink1 : i64
    %idv = layout.load %g, @graph::@id_value : !llvm.ptr -> i64
    %r7 = llvm.call @scene_set_color(%sc, %idv, %vcol) : (!llvm.ptr, i64, i64) -> i64
    %m01 = arith.minsi %r0, %r1 : i64
    %m23 = arith.minsi %r2, %r3 : i64
    %m45 = arith.minsi %r4, %r5 : i64
    %m67 = arith.minsi %r6, %r7 : i64
    %ma = arith.minsi %m01, %m23 : i64
    %mb = arith.minsi %m45, %m67 : i64
    %m = arith.minsi %ma, %mb : i64
    return %m : i64
  }

  // Chooses the axis for the current window maximum: 1 changed, 0 the
  // same, -EINVAL (no labeling: cannot happen for a valid style).
  func.func private @axis(%g: !llvm.ptr, %force: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c1000 = arith.constant 1000 : i64
    %c1024 = arith.constant 1024 : i64
    %c10 = arith.constant 10 : i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %unit = layout.load %st, @graph_style::@unit : !llvm.ptr -> i64
    %ymax = layout.load %st, @graph_style::@ymax : !llvm.ptr -> i64
    %flo = layout.load %st, @graph_style::@floor : !llvm.ptr -> i64
    %wmax = func.call @window_max(%g) : (!llvm.ptr) -> i64
    %fixed = arith.cmpi sgt, %ymax, %c0 : i64
    %auto = arith.maxsi %wmax, %flo : i64
    %d = arith.select %fixed, %ymax, %auto : i64
    %was = layout.load %g, @graph::@dmax : !llvm.ptr -> i64
    %same = arith.cmpi eq, %was, %d : i64
    %true = arith.constant true
    %nf = arith.xori %force, %true : i1
    %skip = arith.andi %same, %nf : i1
    cf.cond_br %skip, ^keep, ^choose
  ^keep:
    return %c0 : i64
  ^choose:
    layout.store %d, %g, @graph::@dmax : i64, !llvm.ptr
    %uc = layout.constant @GRAPH_UNIT_COUNT
    %upm = layout.constant @GRAPH_UNIT_PERMILLE
    %ub = layout.constant @GRAPH_UNIT_BYTES
    %iscount = arith.cmpi eq, %unit, %uc : i64
    %ispm = arith.cmpi eq, %unit, %upm : i64
    %isb = arith.cmpi eq, %unit, %ub : i64
    %base = arith.select %isb, %c1024, %c1000 : i64
    %pe:2 = scf.while (%e = %c0, %dv = %c1) : (i64, i64) -> (i64, i64) {
      %lt = arith.cmpi ult, %e, %c5 : i64
      %nd = arith.muli %dv, %base : i64
      %ge = arith.cmpi sge, %d, %nd : i64
      %go = arith.andi %lt, %ge : i1
      scf.condition(%go) %e, %dv : i64, i64
    } do {
    ^bb0(%e2: i64, %d2: i64):
      %e3 = arith.addi %e2, %c1 : i64
      %d3 = arith.muli %d2, %base : i64
      scf.yield %e3, %d3 : i64, i64
    }
    %bdiv = scf.if %iscount -> (i64) {
      scf.yield %c1 : i64
    } else {
      %x = arith.select %ispm, %c10, %pe#1 : i64
      scf.yield %x : i64
    }
    %plainb = arith.cmpi eq, %pe#0, %c0 : i64
    %ispm_f = arith.xori %ispm, %true : i1
    %wholeb = arith.andi %plainb, %ispm_f : i1
    %integral = arith.ori %iscount, %wholeb : i1
    %int64 = arith.extui %integral : i1 to i64
    %df = arith.sitofp %d : i64 to f64
    %divf = arith.sitofp %bdiv : i64 to f64
    %dd = arith.divf %df, %divf : f64
    %m = layout.load %g, @graph::@m : !llvm.ptr -> i64
    %kmax = layout.constant @GRAPH_TICKS_MAX
    %stepp = llvm.alloca %c1 x f64 : (i64) -> !llvm.ptr
    %k = llvm.call @ticks_extended(%dd, %m, %kmax, %int64, %stepp) : (f64, i64, i64, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %k, %c0 : i64
    cf.cond_br %bad, ^fail, ^set
  ^fail:
    return %k : i64
  ^set:
    %step = llvm.load %stepp : !llvm.ptr -> f64
    %km1 = arith.subi %k, %c1 : i64
    %kf = arith.sitofp %km1 : i64 to f64
    %t0 = arith.mulf %kf, %step : f64
    %top = arith.mulf %t0, %divf : f64
    // Decimals: the fewest (up to 3) that write the step exactly.
    %tiny = arith.constant 1.0e-6 : f64
    %half = arith.constant 0.5 : f64
    %tenf = arith.constant 10.0 : f64
    %dec:2 = scf.while (%dc = %c0, %sv = %step) : (i64, f64) -> (i64, f64) {
      %r0 = arith.addf %sv, %half : f64
      %rf = math.floor %r0 : f64
      %df0 = arith.subf %sv, %rf : f64
      %ad = math.absf %df0 : f64
      %frac = arith.cmpf ogt, %ad, %tiny : f64
      %lt3 = arith.cmpi slt, %dc, %c3 : i64
      %go = arith.andi %frac, %lt3 : i1
      scf.condition(%go) %dc, %sv : i64, f64
    } do {
    ^bb0(%dc2: i64, %sv2: f64):
      %dc3 = arith.addi %dc2, %c1 : i64
      %sv3 = arith.mulf %sv2, %tenf : f64
      scf.yield %dc3, %sv3 : i64, f64
    }
    %ok0 = layout.load %g, @graph::@k : !llvm.ptr -> i64
    %os0 = layout.load %g, @graph::@step : !llvm.ptr -> f64
    %od0 = layout.load %g, @graph::@div : !llvm.ptr -> i64
    %ck = arith.cmpi ne, %ok0, %k : i64
    %cs = arith.cmpf one, %os0, %step : f64
    %cd = arith.cmpi ne, %od0, %bdiv : i64
    %c01 = arith.ori %ck, %cs : i1
    %chg = arith.ori %c01, %cd : i1
    %anyc = arith.ori %chg, %force : i1
    layout.store %k, %g, @graph::@k : i64, !llvm.ptr
    layout.store %step, %g, @graph::@step : f64, !llvm.ptr
    layout.store %bdiv, %g, @graph::@div : i64, !llvm.ptr
    layout.store %dec#0, %g, @graph::@dec : i64, !llvm.ptr
    layout.store %top, %g, @graph::@top : f64, !llvm.ptr
    %r = arith.extui %anyc : i1 to i64
    return %r : i64
  }

  // Sets text command id to buf[0..n) when it differs from the cached
  // copy (cache, *len), then moves it to (x, y).
  func.func private @set_label(%sc: !llvm.ptr, %id: i64, %buf: !llvm.ptr, %n: i64, %cache: !llvm.ptr, %lenp: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %ol = llvm.load %lenp : !llvm.ptr -> i64
    %samel = arith.cmpi eq, %ol, %n : i64
    %same = scf.if %samel -> (i1) {
      %d = llvm.call @memcmp(%cache, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %d, %z32 : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r1 = scf.if %same -> (i64) {
      scf.yield %c0 : i64
    } else {
      %r = llvm.call @scene_set_text(%sc, %id, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %r, %c0 : i64
      scf.if %ok {
        %x2 = llvm.call @memcpy(%cache, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        llvm.store %n, %lenp : i64, !llvm.ptr
      }
      scf.yield %r : i64
    }
    %r2 = llvm.call @scene_set_origin(%sc, %id, %x, %y) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = arith.minsi %r1, %r2 : i64
    return %r : i64
  }

  // Grid lines and axis labels for the current axis and box.
  func.func private @draw_axis(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c40 = arith.constant 40 : i64
    %sc = layout.load %g, @graph::@scene : !llvm.ptr -> !llvm.ptr
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %fl = layout.load %st, @graph_style::@flags : !llvm.ptr -> i64
    %ft = layout.constant @GRAPH_F_TICKS
    %fb = arith.andi %fl, %ft : i64
    %ticks = arith.cmpi ne, %fb, %c0 : i64
    %x = layout.load %g, @graph::@x : !llvm.ptr -> i64
    %w = layout.load %g, @graph::@w : !llvm.ptr -> i64
    %py0 = layout.load %g, @graph::@py0 : !llvm.ptr -> i64
    %py1 = layout.load %g, @graph::@py1 : !llvm.ptr -> i64
    %k = layout.load %g, @graph::@k : !llvm.ptr -> i64
    %ph = arith.subi %py1, %py0 : i64
    %km1 = arith.subi %k, %c1 : i64
    %hk = arith.divsi %km1, %c2 : i64
    %xs = layout.constant @TH_SP_XS
    %xxs = layout.constant @TH_SP_XXS
    %lx0 = func.call @dev(%g, %xs) : (!llvm.ptr, i64) -> i64
    %ly0 = func.call @dev(%g, %xxs) : (!llvm.ptr, i64) -> i64
    %lx = arith.addi %x, %lx0 : i64
    %tmp = llvm.alloca %c40 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ngrid = layout.constant @GRAPH_GRID
    %lcap = layout.constant @GRAPH_LABEL_CAP
    %err = scf.for %i = %c0 to %ngrid step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %j = arith.addi %i, %c1 : i64
      %in = arith.cmpi slt, %j, %k : i64
      %on = arith.andi %in, %ticks : i1
      // Row of label j: py1 - round(j ph / (k - 1)).
      %jp = arith.muli %j, %ph : i64
      %jp2 = arith.addi %jp, %hk : i64
      %km = arith.maxsi %km1, %c1 : i64
      %off = arith.divsi %jp2, %km : i64
      %yj = arith.subi %py1, %off : i64
      %gid = layout.load %g, @graph::@id_grid[%i] : !llvm.ptr -> i64
      %tid = layout.load %g, @graph::@id_tick[%i] : !llvm.ptr -> i64
      %gw = arith.select %on, %w, %c0 : i64
      %gh = arith.select %on, %c1, %c0 : i64
      %gx = arith.select %on, %x, %c0 : i64
      %gy = arith.select %on, %yj, %c0 : i64
      %r1 = llvm.call @scene_set_rect(%sc, %gid, %gx, %gy, %gw, %gh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %n = scf.if %on -> (i64) {
        %l = func.call @fmt_tick(%g, %j, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %l : i64
      } else {
        scf.yield %c0 : i64
      }
      %bo = arith.muli %i, %lcap : i64
      %cache = layout.addr %g, @graph::@tick_buf[%bo] : !llvm.ptr
      %lenp = layout.addr %g, @graph::@tick_len[%i] : !llvm.ptr
      %ty = arith.addi %yj, %ly0 : i64
      %r2 = func.call @set_label(%sc, %tid, %tmp, %n, %cache, %lenp, %lx, %ty) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r = arith.minsi %r1, %r2 : i64
      %e1 = arith.minsi %e, %r : i64
      scf.yield %e1 : i64
    }
    return %err : i64
  }

  // The threshold rule (hidden without a threshold, or above the top).
  func.func private @draw_threshold(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %half = arith.constant 0.5 : f64
    %sc = layout.load %g, @graph::@scene : !llvm.ptr -> !llvm.ptr
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %thr = layout.load %st, @graph_style::@threshold : !llvm.ptr -> i64
    %top = layout.load %g, @graph::@top : !llvm.ptr -> f64
    %x = layout.load %g, @graph::@x : !llvm.ptr -> i64
    %w = layout.load %g, @graph::@w : !llvm.ptr -> i64
    %tf = arith.sitofp %thr : i64 to f64
    %has = arith.cmpi sge, %thr, %c0 : i64
    %below = arith.cmpf ole, %tf, %top : f64
    %on = arith.andi %has, %below : i1
    %yf = func.call @yof(%g, %tf) : (!llvm.ptr, f64) -> f64
    %yr = arith.addf %yf, %half : f64
    %yfl = math.floor %yr : f64
    %y = arith.fptosi %yfl : f64 to i64
    %rx = arith.select %on, %x, %c0 : i64
    %ry = arith.select %on, %y, %c0 : i64
    %rw = arith.select %on, %w, %c0 : i64
    %rh = arith.select %on, %c1, %c0 : i64
    %id = layout.load %g, @graph::@id_thr : !llvm.ptr -> i64
    %r = llvm.call @scene_set_rect(%sc, %id, %rx, %ry, %rw, %rh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // The onset marker at the current crossing, hidden when there is none
  // or it left the window.
  func.func private @draw_marker(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %half = arith.constant 0.5 : f64
    %sc = layout.load %g, @graph::@scene : !llvm.ptr -> !llvm.ptr
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %thr = layout.load %st, @graph_style::@threshold : !llvm.ptr -> i64
    %win = layout.load %st, @graph_style::@window : !llvm.ptr -> i64
    %n = layout.load %g, @graph::@total : !llvm.ptr -> i64
    %o = layout.load %g, @graph::@onset : !llvm.ptr -> i64
    %over0 = layout.load %g, @graph::@over : !llvm.ptr -> i64
    %over = arith.cmpi ne, %over0, %c0 : i64
    %start = arith.subi %n, %win : i64
    %vis = arith.cmpi sge, %o, %start : i64
    %has = arith.cmpi sge, %o, %c0 : i64
    %a = arith.andi %over, %vis : i1
    %on = arith.andi %a, %has : i1
    %py0 = layout.load %g, @graph::@py0 : !llvm.ptr -> i64
    %py1 = layout.load %g, @graph::@py1 : !llvm.ptr -> i64
    %idl = layout.load %g, @graph::@id_mline : !llvm.ptr -> i64
    %idd = layout.load %g, @graph::@id_mdot : !llvm.ptr -> i64
    cf.cond_br %on, ^show, ^hide
  ^hide:
    %h1 = llvm.call @scene_set_rect(%sc, %idl, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %h2 = llvm.call @scene_set_rect(%sc, %idd, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %h = arith.minsi %h1, %h2 : i64
    return %h : i64
  ^show:
    // Crossing between samples o - 1 and o, interpolated linearly (at
    // sample o itself when it is the first).
    %vo = func.call @sample(%g, %c0, %o) : (!llvm.ptr, i64, i64) -> i64
    %xo = func.call @xof(%g, %o) : (!llvm.ptr, i64) -> f64
    %first = arith.cmpi eq, %o, %c0 : i64
    %om1 = arith.subi %o, %c1 : i64
    %pi = arith.select %first, %o, %om1 : i64
    %vp = func.call @sample(%g, %c0, %pi) : (!llvm.ptr, i64, i64) -> i64
    %xp = func.call @xof(%g, %pi) : (!llvm.ptr, i64) -> f64
    %dv = arith.subi %vo, %vp : i64
    %dvz = arith.cmpi sle, %dv, %c0 : i64
    %tv = arith.subi %thr, %vp : i64
    %tvf = arith.sitofp %tv : i64 to f64
    %dvf = arith.sitofp %dv : i64 to f64
    %one = arith.constant 1.0 : f64
    %dvs = arith.select %dvz, %one, %dvf : f64
    %fr0 = arith.divf %tvf, %dvs : f64
    %fr = arith.select %dvz, %one, %fr0 : f64
    %dx = arith.subf %xo, %xp : f64
    %xd = arith.mulf %fr, %dx : f64
    %xc = arith.addf %xp, %xd : f64
    %xr = arith.addf %xc, %half : f64
    %xfl = math.floor %xr : f64
    %xi = arith.fptosi %xfl : f64 to i64
    %tf = arith.sitofp %thr : i64 to f64
    %yf = func.call @yof(%g, %tf) : (!llvm.ptr, f64) -> f64
    %yr = arith.addf %yf, %half : f64
    %yfl = math.floor %yr : f64
    %yi = arith.fptosi %yfl : f64 to i64
    %ph = arith.subi %py1, %py0 : i64
    %s1 = llvm.call @scene_set_rect(%sc, %idl, %xi, %py0, %c1, %ph) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %sm = layout.constant @TH_SP_SM
    %dsz = func.call @dev(%g, %sm) : (!llvm.ptr, i64) -> i64
    %rad = arith.divsi %dsz, %c2 : i64
    %dx0 = arith.subi %xi, %rad : i64
    %dy0 = arith.subi %yi, %rad : i64
    %s2 = llvm.call @scene_set_rect(%sc, %idd, %dx0, %dy0, %dsz, %dsz) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %s = arith.minsi %s1, %s2 : i64
    return %s : i64
  }

  // The current-value label.
  func.func private @draw_value(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c40 = arith.constant 40 : i64
    %sc = layout.load %g, @graph::@scene : !llvm.ptr -> !llvm.ptr
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %fl = layout.load %st, @graph_style::@flags : !llvm.ptr -> i64
    %unit = layout.load %st, @graph_style::@unit : !llvm.ptr -> i64
    %fv = layout.constant @GRAPH_F_VALUE
    %fb = arith.andi %fl, %fv : i64
    %flag = arith.cmpi ne, %fb, %c0 : i64
    %n = layout.load %g, @graph::@total : !llvm.ptr -> i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %on = arith.andi %flag, %some : i1
    %tmp = llvm.alloca %c40 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %len = scf.if %on -> (i64) {
      %last = arith.subi %n, %c1 : i64
      %v = func.call @sample(%g, %c0, %last) : (!llvm.ptr, i64, i64) -> i64
      %l = func.call @fmt_value(%unit, %v, %tmp) : (i64, i64, !llvm.ptr) -> i64
      scf.yield %l : i64
    } else {
      scf.yield %c0 : i64
    }
    %has = arith.cmpi sgt, %len, %c0 : i64
    %mono = layout.constant @FACE_MONO
    %pxt = layout.constant @TH_PX_MONO
    %px = func.call @dev(%g, %pxt) : (!llvm.ptr, i64) -> i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %wr = scf.if %has -> (i64) {
      %r = llvm.call @text_measure(%mono, %px, %tmp, %len, %out) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi sge, %r, %c0 : i64
      %w0 = llvm.load %out : !llvm.ptr -> i64
      %w = arith.select %ok, %w0, %r : i64
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    %bad = arith.cmpi slt, %wr, %c0 : i64
    cf.cond_br %bad, ^fail, ^place
  ^fail:
    return %wr : i64
  ^place:
    %x = layout.load %g, @graph::@x : !llvm.ptr -> i64
    %y = layout.load %g, @graph::@y : !llvm.ptr -> i64
    %w = layout.load %g, @graph::@w : !llvm.ptr -> i64
    %smt = layout.constant @TH_SP_SM
    %xst = layout.constant @TH_SP_XS
    %pad = func.call @dev(%g, %smt) : (!llvm.ptr, i64) -> i64
    %top = func.call @dev(%g, %xst) : (!llvm.ptr, i64) -> i64
    %r0 = arith.addi %x, %w : i64
    %r1 = arith.subi %r0, %pad : i64
    %lx = arith.subi %r1, %wr : i64
    %ly = arith.addi %y, %top : i64
    layout.store %lx, %g, @graph::@value_x : i64, !llvm.ptr
    %id = layout.load %g, @graph::@id_value : !llvm.ptr -> i64
    %cache = layout.addr %g, @graph::@value_buf : !llvm.ptr
    %lenp = layout.addr %g, @graph::@value_len : !llvm.ptr
    %r = func.call @set_label(%sc, %id, %tmp, %len, %cache, %lenp, %lx, %ly) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // The baseline and the clip for the current box.
  func.func private @draw_frame(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sc = layout.load %g, @graph::@scene : !llvm.ptr -> !llvm.ptr
    %x = layout.load %g, @graph::@x : !llvm.ptr -> i64
    %y = layout.load %g, @graph::@y : !llvm.ptr -> i64
    %w = layout.load %g, @graph::@w : !llvm.ptr -> i64
    %h = layout.load %g, @graph::@h : !llvm.ptr -> i64
    %py1 = layout.load %g, @graph::@py1 : !llvm.ptr -> i64
    %idc = layout.load %g, @graph::@id_clip : !llvm.ptr -> i64
    %r1 = llvm.call @scene_set_clip(%sc, %idc, %c1, %x, %y, %w, %h, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %idb = layout.load %g, @graph::@id_base : !llvm.ptr -> i64
    %r2 = llvm.call @scene_set_rect(%sc, %idb, %x, %py1, %w, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %r = arith.minsi %r1, %r2 : i64
    return %r : i64
  }

  // Onset and state from the kept samples (a new threshold).
  func.func private @onset_scan(%g: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %thr = layout.load %st, @graph_style::@threshold : !llvm.ptr -> i64
    %n = layout.load %g, @graph::@total : !llvm.ptr -> i64
    %cap = layout.load %g, @graph::@cap : !llvm.ptr -> i64
    %has = arith.cmpi sge, %thr, %c0 : i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %go = arith.andi %has, %some : i1
    %res:2 = scf.if %go -> (i64, i64) {
      %last = arith.subi %n, %c1 : i64
      %v = func.call @sample(%g, %c0, %last) : (!llvm.ptr, i64, i64) -> i64
      %ov = arith.cmpi sgt, %v, %thr : i64
      %r:2 = scf.if %ov -> (i64, i64) {
        %old0 = arith.subi %n, %cap : i64
        %oldest = arith.maxsi %old0, %c0 : i64
        %o = scf.while (%i = %last) : (i64) -> i64 {
          %more = arith.cmpi sgt, %i, %oldest : i64
          %up = scf.if %more -> (i1) {
            %im1 = arith.subi %i, %c1 : i64
            %pv = func.call @sample(%g, %c0, %im1) : (!llvm.ptr, i64, i64) -> i64
            %a = arith.cmpi sgt, %pv, %thr : i64
            scf.yield %a : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%up) %i : i64
        } do {
        ^bb0(%i2: i64):
          %i3 = arith.subi %i2, %c1 : i64
          scf.yield %i3 : i64
        }
        scf.yield %o, %c1 : i64, i64
      } else {
        scf.yield %m1, %c0 : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    } else {
      scf.yield %m1, %c0 : i64, i64
    }
    layout.store %res#0, %g, @graph::@onset : i64, !llvm.ptr
    layout.store %res#1, %g, @graph::@over : i64, !llvm.ptr
    return
  }

  // Everything placed and drawn again (new graph, box or style).
  func.func private @redraw(%g: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %a = func.call @axis(%g, %true) : (!llvm.ptr, i1) -> i64
    %b = func.call @draw_frame(%g) : (!llvm.ptr) -> i64
    %c = func.call @draw_axis(%g) : (!llvm.ptr) -> i64
    %d = func.call @draw_threshold(%g) : (!llvm.ptr) -> i64
    %e = func.call @colors(%g) : (!llvm.ptr) -> i64
    %f = func.call @draw_series(%g) : (!llvm.ptr) -> i64
    %h = func.call @draw_marker(%g) : (!llvm.ptr) -> i64
    %i = func.call @draw_value(%g) : (!llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    %a0 = arith.minsi %a, %c0 : i64
    %r1 = arith.minsi %a0, %b : i64
    %r2 = arith.minsi %c, %d : i64
    %r3 = arith.minsi %e, %f : i64
    %r4 = arith.minsi %h, %i : i64
    %r12 = arith.minsi %r1, %r2 : i64
    %r34 = arith.minsi %r3, %r4 : i64
    %r = arith.minsi %r12, %r34 : i64
    return %r : i64
  }

  //===-- API ----------------------------------------------------------------===//

  func.func @graph_new(%sc: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %style: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sok = func.call @style_ok(%style) : (!llvm.ptr) -> i1
    %w2 = arith.cmpi sge, %w, %c2 : i64
    %h2 = arith.cmpi sge, %h, %c2 : i64
    %box = arith.andi %w2, %h2 : i1
    %ok0 = arith.andi %sok, %box : i1
    cf.cond_br %ok0, ^room, ^fail0
  ^fail0:
    return %z : !llvm.ptr
  ^room:
    %n = layout.load %sc, @scene::@count : !llvm.ptr -> i64
    %capc = layout.load %sc, @scene::@capacity : !llvm.ptr -> i64
    %need = layout.constant @GRAPH_CMDS
    %after = arith.addi %n, %need : i64
    %fits = arith.cmpi sle, %after, %capc : i64
    cf.cond_br %fits, ^alloc, ^fail0
  ^alloc:
    %win = layout.load %style, @graph_style::@window : !llvm.ptr -> i64
    %ns = layout.load %style, @graph_style::@nseries : !llvm.ptr -> i64
    %gsz = layout.size @graph
    %g = llvm.call @alloc_zeroed(%gsz) : (i64) -> !llvm.ptr
    %w2x = arith.muli %win, %c2 : i64
    %cap = arith.addi %w2x, %c4 : i64
    %selcap = arith.addi %win, %c3 : i64
    %vb0 = arith.muli %cap, %ns : i64
    %vb = arith.muli %vb0, %c8 : i64
    %sb0 = arith.muli %selcap, %ns : i64
    %sb = arith.muli %sb0, %c8 : i64
    %w1 = arith.addi %win, %c1 : i64
    %db = arith.muli %w1, %c16 : i64
    %w8 = arith.addi %win, %c8 : i64
    %pb = arith.muli %w8, %c8 : i64
    %vals = llvm.call @alloc_zeroed(%vb) : (i64) -> !llvm.ptr
    %sel = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
    %dq = llvm.call @alloc_zeroed(%db) : (i64) -> !llvm.ptr
    %pbuf = llvm.call @alloc_zeroed(%pb) : (i64) -> !llvm.ptr
    %path = llvm.call @path_new() : () -> !llvm.ptr
    %n0 = llvm.icmp "eq" %g, %z : !llvm.ptr
    %n1 = llvm.icmp "eq" %vals, %z : !llvm.ptr
    %n2 = llvm.icmp "eq" %sel, %z : !llvm.ptr
    %n3 = llvm.icmp "eq" %dq, %z : !llvm.ptr
    %n4 = llvm.icmp "eq" %pbuf, %z : !llvm.ptr
    %n5 = llvm.icmp "eq" %path, %z : !llvm.ptr
    %o01 = arith.ori %n0, %n1 : i1
    %o23 = arith.ori %n2, %n3 : i1
    %o45 = arith.ori %n4, %n5 : i1
    %o03 = arith.ori %o01, %o23 : i1
    %oom = arith.ori %o03, %o45 : i1
    cf.cond_br %oom, ^undo, ^init
  ^undo:
    llvm.call @free(%vals) : (!llvm.ptr) -> ()
    llvm.call @free(%sel) : (!llvm.ptr) -> ()
    llvm.call @free(%dq) : (!llvm.ptr) -> ()
    llvm.call @free(%pbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    llvm.call @path_release(%path) : (!llvm.ptr) -> ()
    return %z : !llvm.ptr
  ^init:
    layout.store %sc, %g, @graph::@scene : !llvm.ptr, !llvm.ptr
    layout.store %x, %g, @graph::@x : i64, !llvm.ptr
    layout.store %y, %g, @graph::@y : i64, !llvm.ptr
    layout.store %w, %g, @graph::@w : i64, !llvm.ptr
    layout.store %h, %g, @graph::@h : i64, !llvm.ptr
    %stp = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ssz = layout.size @graph_style
    %cp = llvm.call @memcpy(%stp, %style, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %vals, %g, @graph::@vals : !llvm.ptr, !llvm.ptr
    layout.store %cap, %g, @graph::@cap : i64, !llvm.ptr
    layout.store %sel, %g, @graph::@sel : !llvm.ptr, !llvm.ptr
    layout.store %selcap, %g, @graph::@selcap : i64, !llvm.ptr
    layout.store %dq, %g, @graph::@dq : !llvm.ptr, !llvm.ptr
    layout.store %pbuf, %g, @graph::@pbuf : !llvm.ptr, !llvm.ptr
    %m1 = arith.constant -1 : i64
    layout.store %m1, %g, @graph::@onset : i64, !llvm.ptr
    layout.store %m1, %g, @graph::@dmax : i64, !llvm.ptr
    func.call @geom(%g) : (!llvm.ptr) -> ()
    func.call @refreeze(%g) : (!llvm.ptr) -> ()
    // Commands in draw order, all empty until the first draw; ids are
    // consecutive from the clip push.
    %clip = llvm.call @scene_push_clip(%sc, %c1, %x, %y, %w, %h, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %clip, %g, @graph::@id_clip : i64, !llvm.ptr
    %pushed = arith.cmpi sge, %clip, %c0 : i64
    %ngrid = layout.constant @GRAPH_GRID
    %e1 = scf.for %i = %c0 to %ngrid step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %id = llvm.call @scene_add_rect(%sc, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      layout.store %id, %g, @graph::@id_grid[%i] : i64, !llvm.ptr
      %e2 = arith.minsi %e, %id : i64
      scf.yield %e2 : i64
    }
    %idb = llvm.call @scene_add_rect(%sc, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    layout.store %idb, %g, @graph::@id_base : i64, !llvm.ptr
    %mono = layout.constant @FACE_MONO
    %pxt = layout.constant @TH_PX_MONO
    %lht = layout.constant @TH_LH_MONO
    %px = func.call @dev(%g, %pxt) : (!llvm.ptr, i64) -> i64
    %lh = func.call @dev(%g, %lht) : (!llvm.ptr, i64) -> i64
    %empty = layout.addr %g, @graph::@value_buf : !llvm.ptr
    %e3 = scf.for %i = %c0 to %ngrid step %c1 iter_args(%e = %e1) -> (i64) : i64 {
      %id = llvm.call @scene_add_text(%sc, %x, %y, %empty, %c0, %mono, %px, %lh, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      layout.store %id, %g, @graph::@id_tick[%i] : i64, !llvm.ptr
      %e2 = arith.minsi %e, %id : i64
      scf.yield %e2 : i64
    }
    %idt = llvm.call @scene_add_rect(%sc, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    layout.store %idt, %g, @graph::@id_thr : i64, !llvm.ptr
    %fill = layout.constant @PATH_FILL_NONZERO
    %stroke = layout.constant @PATH_STROKE
    %zf = arith.constant 0.0 : f64
    %ida = llvm.call @scene_add_path(%sc, %path, %fill, %zf, %c0) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    layout.store %ida, %g, @graph::@id_area : i64, !llvm.ptr
    %xxs = layout.constant @TH_SP_XXS
    %lwi = func.call @dev(%g, %xxs) : (!llvm.ptr, i64) -> i64
    %lw = arith.sitofp %lwi : i64 to f64
    // Comparisons first, the primary on top.
    %e4 = scf.for %k = %c0 to %ns step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %ns1 = arith.subi %ns, %c1 : i64
      %s = arith.subi %ns1, %k : i64
      %id = llvm.call @scene_add_path(%sc, %path, %stroke, %lw, %c0) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
      layout.store %id, %g, @graph::@id_line[%s] : i64, !llvm.ptr
      %e2 = arith.minsi %e, %id : i64
      scf.yield %e2 : i64
    }
    %idml = llvm.call @scene_add_rect(%sc, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    layout.store %idml, %g, @graph::@id_mline : i64, !llvm.ptr
    %sm = layout.constant @TH_SP_SM
    %dsz = func.call @dev(%g, %sm) : (!llvm.ptr, i64) -> i64
    %rad = arith.divsi %dsz, %c2 : i64
    %idmd = llvm.call @scene_add_round_rect(%sc, %c0, %c0, %c0, %c0, %rad, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %idmd, %g, @graph::@id_mdot : i64, !llvm.ptr
    %idv = llvm.call @scene_add_text(%sc, %x, %y, %empty, %c0, %mono, %px, %lh, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %idv, %g, @graph::@id_value : i64, !llvm.ptr
    %pop = scf.if %pushed -> (i64) {
      %p = llvm.call @scene_pop_clip(%sc) : (!llvm.ptr) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %clip : i64
    }
    layout.store %pop, %g, @graph::@id_pop : i64, !llvm.ptr
    llvm.call @path_release(%path) : (!llvm.ptr) -> ()
    %f0 = arith.minsi %e3, %e4 : i64
    %f1 = arith.minsi %idb, %idt : i64
    %f2 = arith.minsi %ida, %idml : i64
    %f3 = arith.minsi %idmd, %idv : i64
    %f4 = arith.minsi %clip, %pop : i64
    %f01 = arith.minsi %f0, %f1 : i64
    %f23 = arith.minsi %f2, %f3 : i64
    %f03 = arith.minsi %f01, %f23 : i64
    %added = arith.minsi %f03, %f4 : i64
    %good = arith.cmpi sge, %added, %c0 : i64
    cf.cond_br %good, ^draw, ^drop
  ^draw:
    %r = func.call @redraw(%g) : (!llvm.ptr) -> i64
    %drawn = arith.cmpi sge, %r, %c0 : i64
    cf.cond_br %drawn, ^done, ^drop
  ^done:
    return %g : !llvm.ptr
  ^drop:
    // The clip pushed is closed: hide whatever was added.
    scf.if %pushed {
      %h0 = llvm.call @scene_set_clip(%sc, %clip, %c1, %c0, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    }
    llvm.call @free(%vals) : (!llvm.ptr) -> ()
    llvm.call @free(%sel) : (!llvm.ptr) -> ()
    llvm.call @free(%dq) : (!llvm.ptr) -> ()
    llvm.call @free(%pbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    return %z : !llvm.ptr
  }

  func.func @graph_free(%g: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sc = layout.load %g, @graph::@scene : !llvm.ptr -> !llvm.ptr
    %idc = layout.load %g, @graph::@id_clip : !llvm.ptr -> i64
    %h = llvm.call @scene_set_clip(%sc, %idc, %c1, %c0, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %vals = layout.load %g, @graph::@vals : !llvm.ptr -> !llvm.ptr
    %sel = layout.load %g, @graph::@sel : !llvm.ptr -> !llvm.ptr
    %dq = layout.load %g, @graph::@dq : !llvm.ptr -> !llvm.ptr
    %pbuf = layout.load %g, @graph::@pbuf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%vals) : (!llvm.ptr) -> ()
    llvm.call @free(%sel) : (!llvm.ptr) -> ()
    llvm.call @free(%dq) : (!llvm.ptr) -> ()
    llvm.call @free(%pbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    return
  }

  // Row of nseries values all >= 0.
  func.func private @row_ok(%g: !llvm.ptr, %row: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %ok = scf.for %s = %c0 to %ns step %c1 iter_args(%a = %true) -> (i1) : i64 {
      %p = llvm.getelementptr %row[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %nn = arith.cmpi sge, %v, %c0 : i64
      %a1 = arith.andi %a, %nn : i1
      scf.yield %a1 : i1
    }
    return %ok : i1
  }

  // Appends one valid row (samples, window maximum, threshold state,
  // frozen picks); true when the threshold state flipped.
  func.func private @append(%g: !llvm.ptr, %row: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %n = layout.load %g, @graph::@total : !llvm.ptr -> i64
    %rmax = scf.for %s = %c0 to %ns step %c1 iter_args(%mx = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %row[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %q = func.call @slot(%g, %s, %n) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      llvm.store %v, %q : i64, !llvm.ptr
      %mx1 = arith.maxsi %mx, %v : i64
      scf.yield %mx1 : i64
    }
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %g, @graph::@total : i64, !llvm.ptr
    func.call @dq_push(%g, %n, %rmax) : (!llvm.ptr, i64, i64) -> ()
    // Threshold state of the primary series.
    %thr = layout.load %st, @graph_style::@threshold : !llvm.ptr -> i64
    %hasthr = arith.cmpi sge, %thr, %c0 : i64
    %v0 = llvm.load %row : !llvm.ptr -> i64
    %ov = arith.cmpi sgt, %v0, %thr : i64
    %now = arith.andi %hasthr, %ov : i1
    %was0 = layout.load %g, @graph::@over : !llvm.ptr -> i64
    %was = arith.cmpi ne, %was0, %c0 : i64
    %t = arith.xori %was, %true : i1
    %rise = arith.andi %now, %t : i1
    %o0 = layout.load %g, @graph::@onset : !llvm.ptr -> i64
    %m1 = arith.constant -1 : i64
    %o1 = arith.select %rise, %n, %o0 : i64
    %o2 = arith.select %now, %o1, %m1 : i64
    layout.store %o2, %g, @graph::@onset : i64, !llvm.ptr
    %now64 = arith.extui %now : i1 to i64
    layout.store %now64, %g, @graph::@over : i64, !llvm.ptr
    %flip = arith.cmpi ne, %was, %now : i1
    func.call @freeze_ready(%g) : (!llvm.ptr) -> ()
    return %flip : i1
  }

  // After appending: the axis (labels only when the labeling changed),
  // colours on a state change, then the series, the marker and the value.
  func.func private @draw_pushed(%g: !llvm.ptr, %flip: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %ax = func.call @axis(%g, %false) : (!llvm.ptr, i1) -> i64
    %axc = arith.cmpi sgt, %ax, %c0 : i64
    %ra = scf.if %axc -> (i64) {
      %a = func.call @draw_axis(%g) : (!llvm.ptr) -> i64
      %b = func.call @draw_threshold(%g) : (!llvm.ptr) -> i64
      %ab = arith.minsi %a, %b : i64
      scf.yield %ab : i64
    } else {
      scf.yield %ax : i64
    }
    %rc = scf.if %flip -> (i64) {
      %c = func.call @colors(%g) : (!llvm.ptr) -> i64
      scf.yield %c : i64
    } else {
      scf.yield %c0 : i64
    }
    %rs = func.call @draw_series(%g) : (!llvm.ptr) -> i64
    %rm = func.call @draw_marker(%g) : (!llvm.ptr) -> i64
    %rv = func.call @draw_value(%g) : (!llvm.ptr) -> i64
    %r1 = arith.minsi %ra, %rc : i64
    %r2 = arith.minsi %rs, %rm : i64
    %r3 = arith.minsi %r1, %r2 : i64
    %r4 = arith.minsi %r3, %rv : i64
    %r = arith.minsi %r4, %c0 : i64
    return %r : i64
  }

  func.func @graph_push_row(%g: !llvm.ptr, %row: !llvm.ptr) -> i64 {
    %einval = arith.constant -22 : i64
    %ok = func.call @row_ok(%g, %row) : (!llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %ok, ^push, ^bad
  ^bad:
    return %einval : i64
  ^push:
    %flip = func.call @append(%g, %row) : (!llvm.ptr, !llvm.ptr) -> i1
    %r = func.call @draw_pushed(%g, %flip) : (!llvm.ptr, i1) -> i64
    return %r : i64
  }

  func.func @graph_push_rows(%g: !llvm.ptr, %rows: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %einval = arith.constant -22 : i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %nneg = arith.cmpi sge, %n, %c0 : i64
    %ok = scf.for %i = %c0 to %n step %c1 iter_args(%a = %nneg) -> (i1) : i64 {
      %o = arith.muli %i, %ns : i64
      %row = llvm.getelementptr %rows[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %r = func.call @row_ok(%g, %row) : (!llvm.ptr, !llvm.ptr) -> i1
      %a1 = arith.andi %a, %r : i1
      scf.yield %a1 : i1
    }
    cf.cond_br %ok, ^push, ^bad
  ^bad:
    return %einval : i64
  ^push:
    %flip = scf.for %i = %c0 to %n step %c1 iter_args(%f = %false) -> (i1) : i64 {
      %o = arith.muli %i, %ns : i64
      %row = llvm.getelementptr %rows[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %fl = func.call @append(%g, %row) : (!llvm.ptr, !llvm.ptr) -> i1
      %f1 = arith.xori %f, %fl : i1
      scf.yield %f1 : i1
    }
    %some = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %some -> (i64) {
      %d = func.call @draw_pushed(%g, %flip) : (!llvm.ptr, i1) -> i64
      scf.yield %d : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @graph_clear(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    layout.store %c0, %g, @graph::@total : i64, !llvm.ptr
    layout.store %c0, %g, @graph::@dq_head : i64, !llvm.ptr
    layout.store %c0, %g, @graph::@dq_len : i64, !llvm.ptr
    layout.store %m1, %g, @graph::@onset : i64, !llvm.ptr
    layout.store %c0, %g, @graph::@over : i64, !llvm.ptr
    func.call @refreeze(%g) : (!llvm.ptr) -> ()
    %r = func.call @redraw(%g) : (!llvm.ptr) -> i64
    return %r : i64
  }

  func.func @graph_push(%g: !llvm.ptr, %v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %one = arith.cmpi eq, %ns, %c1 : i64
    cf.cond_br %one, ^push, ^bad
  ^bad:
    return %einval : i64
  ^push:
    %row = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %v, %row : i64, !llvm.ptr
    %r = func.call @graph_push_row(%g, %row) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @graph_resize(%g: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %w2 = arith.cmpi sge, %w, %c2 : i64
    %h2 = arith.cmpi sge, %h, %c2 : i64
    %ok = arith.andi %w2, %h2 : i1
    cf.cond_br %ok, ^set, ^bad
  ^bad:
    return %einval : i64
  ^set:
    layout.store %x, %g, @graph::@x : i64, !llvm.ptr
    layout.store %y, %g, @graph::@y : i64, !llvm.ptr
    layout.store %w, %g, @graph::@w : i64, !llvm.ptr
    layout.store %h, %g, @graph::@h : i64, !llvm.ptr
    %ob = layout.load %g, @graph::@bucket : !llvm.ptr -> i64
    func.call @geom(%g) : (!llvm.ptr) -> ()
    %nb = layout.load %g, @graph::@bucket : !llvm.ptr -> i64
    %chg = arith.cmpi ne, %ob, %nb : i64
    scf.if %chg {
      func.call @refreeze(%g) : (!llvm.ptr) -> ()
    }
    %r = func.call @redraw(%g) : (!llvm.ptr) -> i64
    return %r : i64
  }

  func.func @graph_restyle(%g: !llvm.ptr, %style: !llvm.ptr) -> i64 {
    %einval = arith.constant -22 : i64
    %sok = func.call @style_ok(%style) : (!llvm.ptr) -> i1
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %s0 = layout.load %st, @graph_style::@scale : !llvm.ptr -> i64
    %s1 = layout.load %style, @graph_style::@scale : !llvm.ptr -> i64
    %w0 = layout.load %st, @graph_style::@window : !llvm.ptr -> i64
    %w1 = layout.load %style, @graph_style::@window : !llvm.ptr -> i64
    %n0 = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %n1 = layout.load %style, @graph_style::@nseries : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %s0, %s1 : i64
    %e1 = arith.cmpi eq, %w0, %w1 : i64
    %e2 = arith.cmpi eq, %n0, %n1 : i64
    %e01 = arith.andi %e0, %e1 : i1
    %e = arith.andi %e01, %e2 : i1
    %ok = arith.andi %sok, %e : i1
    cf.cond_br %ok, ^set, ^bad
  ^bad:
    return %einval : i64
  ^set:
    %ssz = layout.size @graph_style
    %cp = llvm.call @memcpy(%st, %style, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @onset_scan(%g) : (!llvm.ptr) -> ()
    %r = func.call @redraw(%g) : (!llvm.ptr) -> i64
    return %r : i64
  }

  func.func @graph_points(%g: !llvm.ptr, %s: i64, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %st = func.call @sty(%g) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %st, @graph_style::@nseries : !llvm.ptr -> i64
    %a = arith.cmpi sge, %s, %c0 : i64
    %b = arith.cmpi slt, %s, %ns : i64
    %ok = arith.andi %a, %b : i1
    cf.cond_br %ok, ^get, ^bad
  ^bad:
    return %einval : i64
  ^get:
    %buf = layout.load %g, @graph::@pbuf : !llvm.ptr -> !llvm.ptr
    %n = func.call @points(%g, %s, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %fits = arith.cmpi sle, %n, %max : i64
    cf.cond_br %fits, ^copy, ^full
  ^full:
    return %enospc : i64
  ^copy:
    %c8 = arith.constant 8 : i64
    %bytes = arith.muli %n, %c8 : i64
    %x = llvm.call @memcpy(%out, %buf, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %n : i64
  }

  func.func @graph_label(%g: !llvm.ptr, %which: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %k = layout.load %g, @graph::@k : !llvm.ptr -> i64
    %a = arith.cmpi sge, %which, %c0 : i64
    %b = arith.cmpi slt, %which, %k : i64
    %ok = arith.andi %a, %b : i1
    cf.cond_br %ok, ^get, ^bad
  ^bad:
    return %einval : i64
  ^get:
    %isv = arith.cmpi eq, %which, %c0 : i64
    %vlen = layout.load %g, @graph::@value_len : !llvm.ptr -> i64
    %vbuf = layout.addr %g, @graph::@value_buf : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %i = arith.subi %which, %c1 : i64
    %lcap = layout.constant @GRAPH_LABEL_CAP
    %ti = arith.maxsi %i, %c0 : i64
    %bo = arith.muli %ti, %lcap : i64
    %tbuf = layout.addr %g, @graph::@tick_buf[%bo] : !llvm.ptr
    %tlen = layout.load %g, @graph::@tick_len[%ti] : !llvm.ptr -> i64
    %src = arith.select %isv, %vbuf, %tbuf : !llvm.ptr
    %len = arith.select %isv, %vlen, %tlen : i64
    %fits = arith.cmpi sle, %len, %cap : i64
    cf.cond_br %fits, ^copy, ^full
  ^full:
    return %enospc : i64
  ^copy:
    %x = llvm.call @memcpy(%buf, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %len : i64
  }

  func.func @graph_axis(%g: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %half = arith.constant 0.5 : f64
    %k = layout.load %g, @graph::@k : !llvm.ptr -> i64
    %top = layout.load %g, @graph::@top : !llvm.ptr -> f64
    %dec = layout.load %g, @graph::@dec : !llvm.ptr -> i64
    %tr = arith.addf %top, %half : f64
    %tf = math.floor %tr : f64
    %ti = arith.fptosi %tf : f64 to i64
    llvm.store %k, %out : i64, !llvm.ptr
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ti, %p1 : i64, !llvm.ptr
    %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dec, %p2 : i64, !llvm.ptr
    return %k : i64
  }
}
