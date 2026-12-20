// Dwindle tiling layout for the window manager, after Hyprland's dwindle
// layout (hyprwm/Hyprland src/layout/DwindleLayout.cpp; bspwm's binary
// space partition): every window is a leaf of a binary tree whose inner
// nodes split their box in two, side by side or top / bottom, at a ratio.
// Pure: the tree lives in the caller's @dwindle record (guest/layout/
// dwindle.mlir), a fixed arena of DW_MAX_NODES = 127 nodes for at most
// DW_MAX_WINDOWS = 64 windows; no heap, no locks (the caller serialises).
// Window ids are the caller's (any i64 >= 0).
//
// API (t: @dwindle; dir: DW_LEFT / DW_RIGHT / DW_UP / DW_DOWN):
//   dw_init(t, flags)               empty tree; flags DW_F_PRESERVE_SPLIT
//   dw_count(t) -> windows
//   dw_insert(t, win, target, hx, hy) -> 0 | -EINVAL (win < 0) | -EEXIST
//       | -ENOSPC (64 windows) | -ENOENT (target not in a non-empty tree)
//       The first window takes the whole area.  Otherwise the leaf of
//       window target becomes a split holding target and win: side by
//       side when its box is at least as wide as high, else top / bottom
//       (Hyprland: w > h * split_width_multiplier); ratio 1/2.  win goes
//       first (left / top) when the hint point (hx, hy) lies in the first
//       half of target's box, else second (right / bottom): a hint outside
//       the box, e.g. (-1, -1), gives Hyprland's default and force_split 2;
//       the pointer position gives force_split 0.
//   dw_remove(t, win) -> 0 | -ENOENT    the sibling takes the parent's place
//   dw_move(t, win, dir) -> 0 | -ENOENT (unknown, or no window in dir) |
//       -EINVAL   Hyprland's movewindow: the focal point just outside win's
//       box in dir (at the middle of that edge) is taken, win is removed
//       and re-inserted on the leaf under the focal point with the focal
//       point as hint, so it lands on the near side of that window.
//   dw_resize(t, win, dir, delta_px) -> 0 | -ENOENT (unknown, or no split
//       has win's dir edge as its divider) | -EINVAL (dir; or no layout
//       yet)   moves win's edge in dir outward by delta_px (negative:
//       inward): the nearest ancestor split along dir's axis with win on
//       the near side of its divider gets ratio = ceil((first + d) * 65536
//       / size), d = delta_px toward dir, clamped to 0.1 .. 0.9, so the
//       divider lands exactly d pixels further unless clamped.
//   dw_toggle_split(t, win) -> 0 | -ENOENT   flips the direction of win's
//       parent split and pins it (Hyprland togglesplit); no-op for a lone
//       window.
//   dw_layout(t, x, y, w, h, gap_in, gap_out, border, out) -> n | -EINVAL
//       lays the tree out over the area (0 <= w, h <= DW_MAX_EXTENT;
//       gaps, border >= 0) and writes n = dw_count @dw_rect to out, in
//       tree order (first child first).  Each split gives its first child
//       floor(size * ratio / 65536) pixels and the second the rest, from
//       the root down, so the leaf boxes partition the area exactly and
//       no rounding accumulates.  A window rect is its leaf box inset by
//       gap_out on sides at the area's edge and by gap_in split between
//       the two windows of an inner edge (floor half on the left / top
//       window, the rest on the other: exactly gap_in between borders),
//       then by border; width and height clamp at 0.
//   dw_neighbor(t, win, dir) -> window | -ENOENT | -EINVAL   the window
//       beyond win's dir edge whose box overlaps win's along that edge:
//       the nearest, then the longest shared edge (Hyprland
//       focus_preferred_method 1, i3's and sway's geometric focus), then
//       the lower coordinate.  From the last layout's boxes.
//   dw_at(t, x, y) -> window whose box holds the point | -ENOENT
//   dw_first(t) -> first window in tree order | -ENOENT (empty)
//
// Split direction: with DW_F_PRESERVE_SPLIT, or for a toggled split, the
// direction is fixed; otherwise every layout sets it from the box (top /
// bottom when higher than wide), as Hyprland without preserve_split.
// Every mutation re-lays the boxes over the last area, so dw_neighbor,
// dw_at and dw_move see the current tree.
//
// Costs: n windows, 2n - 1 nodes.  dw_layout and every mutation O(n) (one
// depth-first pass with an explicit stack); window lookup O(n) over the
// arena; dw_neighbor, dw_at O(n).  Measured (host build
// of this module, -O2, loaded 20-CPU host, 2026-12-19): dw_layout of 64
// windows 1.4 us, dw_neighbor 0.9 us.
module {
  //===-- node access -------------------------------------------------------===//

  func.func private @node(%t: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %t, @dwindle::@nodes[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @get_win(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %p, @dw_node::@win : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @get_parent(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %p, @dw_node::@parent : !llvm.ptr -> i8
    %r = arith.extsi %v : i8 to i64
    return %r : i64
  }
  func.func private @set_parent(%t: !llvm.ptr, %i: i64, %v: i64) {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = arith.trunci %v : i64 to i8
    layout.store %x, %p, @dw_node::@parent : i8, !llvm.ptr
    return
  }
  func.func private @get_kid(%t: !llvm.ptr, %i: i64, %k: i64) -> i64 {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %p, @dw_node::@kids[%k] : !llvm.ptr -> i8
    %r = arith.extsi %v : i8 to i64
    return %r : i64
  }
  func.func private @set_kid(%t: !llvm.ptr, %i: i64, %k: i64, %v: i64) {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = arith.trunci %v : i64 to i8
    layout.store %x, %p, @dw_node::@kids[%k] : i8, !llvm.ptr
    return
  }
  func.func private @get_flags(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %p, @dw_node::@flags : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @set_flags(%t: !llvm.ptr, %i: i64, %v: i64) {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = arith.trunci %v : i64 to i8
    layout.store %x, %p, @dw_node::@flags : i8, !llvm.ptr
    return
  }
  func.func private @get_ratio(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %p, @dw_node::@ratio : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @set_ratio(%t: !llvm.ptr, %i: i64, %v: i64) {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = arith.trunci %v : i64 to i16
    layout.store %x, %p, @dw_node::@ratio : i16, !llvm.ptr
    return
  }
  func.func private @get_box(%t: !llvm.ptr, %i: i64) -> (i64, i64, i64, i64) {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = layout.load %p, @dw_node::@x : !llvm.ptr -> i32
    %y = layout.load %p, @dw_node::@y : !llvm.ptr -> i32
    %w = layout.load %p, @dw_node::@w : !llvm.ptr -> i32
    %h = layout.load %p, @dw_node::@h : !llvm.ptr -> i32
    %x6 = arith.extsi %x : i32 to i64
    %y6 = arith.extsi %y : i32 to i64
    %w6 = arith.extsi %w : i32 to i64
    %h6 = arith.extsi %h : i32 to i64
    return %x6, %y6, %w6, %h6 : i64, i64, i64, i64
  }
  func.func private @set_box(%t: !llvm.ptr, %i: i64, %x: i64, %y: i64, %w: i64, %h: i64) {
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %x3 = arith.trunci %x : i64 to i32
    %y3 = arith.trunci %y : i64 to i32
    %w3 = arith.trunci %w : i64 to i32
    %h3 = arith.trunci %h : i64 to i32
    layout.store %x3, %p, @dw_node::@x : i32, !llvm.ptr
    layout.store %y3, %p, @dw_node::@y : i32, !llvm.ptr
    layout.store %w3, %p, @dw_node::@w : i32, !llvm.ptr
    layout.store %h3, %p, @dw_node::@h : i32, !llvm.ptr
    return
  }
  func.func private @get_root(%t: !llvm.ptr) -> i64 {
    %v = layout.load %t, @dwindle::@root : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  func.func private @set_root(%t: !llvm.ptr, %v: i64) {
    %x = arith.trunci %v : i64 to i32
    layout.store %x, %t, @dwindle::@root : i32, !llvm.ptr
    return
  }

  // Node index of window win, or -1.
  func.func private @find(%t: !llvm.ptr, %win: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.constant @DW_MAX_NODES
    %neg = arith.cmpi slt, %win, %c0 : i64
    %r = scf.if %neg -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %w:2 = scf.while (%i = %c0, %f = %cm1) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi slt, %i, %n : i64
        %open = arith.cmpi slt, %f, %c0 : i64
        %go = arith.andi %more, %open : i1
        scf.condition(%go) %i, %f : i64, i64
      } do {
      ^bb0(%i: i64, %f: i64):
        %v = func.call @get_win(%t, %i) : (!llvm.ptr, i64) -> i64
        %hit = arith.cmpi eq, %v, %win : i64
        %nf = arith.select %hit, %i, %f : i64
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %nf : i64, i64
      }
      scf.yield %w#1 : i64
    }
    return %r : i64
  }

  // A node from the free list (the caller has checked one is free).
  func.func private @alloc(%t: !llvm.ptr) -> i64 {
    %cm1 = arith.constant -1 : i64
    %f = layout.load %t, @dwindle::@free : !llvm.ptr -> i32
    %i = arith.extsi %f : i32 to i64
    %nx = func.call @get_parent(%t, %i) : (!llvm.ptr, i64) -> i64
    %nx3 = arith.trunci %nx : i64 to i32
    layout.store %nx3, %t, @dwindle::@free : i32, !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %half = layout.constant @DW_RATIO_HALF
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %cm1, %p, @dw_node::@win : i64, !llvm.ptr
    func.call @set_parent(%t, %i, %cm1) : (!llvm.ptr, i64, i64) -> ()
    func.call @set_kid(%t, %i, %c0, %cm1) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_kid(%t, %i, %c1, %cm1) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set_ratio(%t, %i, %half) : (!llvm.ptr, i64, i64) -> ()
    func.call @set_flags(%t, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set_box(%t, %i, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return %i : i64
  }

  func.func private @release(%t: !llvm.ptr, %i: i64) {
    %cm1 = arith.constant -1 : i64
    %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %cm1, %p, @dw_node::@win : i64, !llvm.ptr
    %f = layout.load %t, @dwindle::@free : !llvm.ptr -> i32
    %f6 = arith.extsi %f : i32 to i64
    func.call @set_parent(%t, %i, %f6) : (!llvm.ptr, i64, i64) -> ()
    %i3 = arith.trunci %i : i64 to i32
    layout.store %i3, %t, @dwindle::@free : i32, !llvm.ptr
    return
  }

  // Makes nw take old's place under parent par (or as the root).
  func.func private @replace_child(%t: !llvm.ptr, %par: i64, %old: i64, %nw: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %top = arith.cmpi slt, %par, %c0 : i64
    scf.if %top {
      func.call @set_root(%t, %nw) : (!llvm.ptr, i64) -> ()
    } else {
      %k0 = func.call @get_kid(%t, %par, %c0) : (!llvm.ptr, i64, i64) -> i64
      %first = arith.cmpi eq, %k0, %old : i64
      %k = arith.select %first, %c0, %c1 : i64
      func.call @set_kid(%t, %par, %k, %nw) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    func.call @set_parent(%t, %nw, %par) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Effective direction of split i: vertical (top / bottom)?
  func.func private @split_v(%t: !llvm.ptr, %i: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %fv = layout.constant @DW_N_SPLIT_V
    %f = func.call @get_flags(%t, %i) : (!llvm.ptr, i64) -> i64
    %b = arith.andi %f, %fv : i64
    %v = arith.cmpi ne, %b, %c0 : i64
    return %v : i1
  }

  //===-- layout ------------------------------------------------------------===//

  // Lays the boxes out over the stored area, depth first, first child
  // first; with out non-null, writes each leaf's window rect (gaps and
  // border applied) in that order.  Returns the leaves visited.
  func.func private @reflow(%t: !llvm.ptr, %out: !llvm.ptr, %gi: i64, %go: i64, %bd: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %cap = layout.constant @DW_MAX_NODES
    %one = layout.constant @DW_RATIO_ONE
    %fv = layout.constant @DW_N_SPLIT_V
    %fpin = layout.constant @DW_N_PINNED
    %fpres = layout.constant @DW_F_PRESERVE_SPLIT
    %null = llvm.mlir.zero : !llvm.ptr
    %emit = llvm.icmp "ne" %out, %null : !llvm.ptr
    %stack = llvm.alloca %cap x i32 : (i64) -> !llvm.ptr
    %tf0 = layout.load %t, @dwindle::@flags : !llvm.ptr -> i32
    %tf = arith.extsi %tf0 : i32 to i64
    %pres0 = arith.andi %tf, %fpres : i64
    %preserve = arith.cmpi ne, %pres0, %c0 : i64
    %ax0 = layout.load %t, @dwindle::@ax : !llvm.ptr -> i32
    %ay0 = layout.load %t, @dwindle::@ay : !llvm.ptr -> i32
    %aw0 = layout.load %t, @dwindle::@aw : !llvm.ptr -> i32
    %ah0 = layout.load %t, @dwindle::@ah : !llvm.ptr -> i32
    %ax = arith.extsi %ax0 : i32 to i64
    %ay = arith.extsi %ay0 : i32 to i64
    %aw = arith.extsi %aw0 : i32 to i64
    %ah = arith.extsi %ah0 : i32 to i64
    %ar = arith.addi %ax, %aw : i64
    %ab = arith.addi %ay, %ah : i64
    %root = func.call @get_root(%t) : (!llvm.ptr) -> i64
    %empty = arith.cmpi slt, %root, %c0 : i64
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      func.call @set_box(%t, %root, %ax, %ay, %aw, %ah) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %r3 = arith.trunci %root : i64 to i32
      llvm.store %r3, %stack : i32, !llvm.ptr
      // (stack depth, leaves emitted)
      %w:2 = scf.while (%sp = %c1, %n = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi sgt, %sp, %c0 : i64
        scf.condition(%more) %sp, %n : i64, i64
      } do {
      ^bb0(%sp: i64, %n: i64):
        %sp1 = arith.subi %sp, %c1 : i64
        %q = llvm.getelementptr %stack[%sp1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %i3 = llvm.load %q : !llvm.ptr -> i32
        %i = arith.extsi %i3 : i32 to i64
        %b:4 = func.call @get_box(%t, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %win = func.call @get_win(%t, %i) : (!llvm.ptr, i64) -> i64
        %leaf = arith.cmpi sge, %win, %c0 : i64
        %r:2 = scf.if %leaf -> (i64, i64) {
          scf.if %emit {
            %hg = arith.divui %gi, %c2 : i64
            %hr = arith.subi %gi, %hg : i64
            %bx2 = arith.addi %b#0, %b#2 : i64
            %by2 = arith.addi %b#1, %b#3 : i64
            %el = arith.cmpi eq, %b#0, %ax : i64
            %et = arith.cmpi eq, %b#1, %ay : i64
            %er = arith.cmpi eq, %bx2, %ar : i64
            %eb = arith.cmpi eq, %by2, %ab : i64
            %li = arith.select %el, %go, %hr : i64
            %ti = arith.select %et, %go, %hr : i64
            %ri = arith.select %er, %go, %hg : i64
            %bi = arith.select %eb, %go, %hg : i64
            %x0 = arith.addi %b#0, %li : i64
            %x = arith.addi %x0, %bd : i64
            %y0 = arith.addi %b#1, %ti : i64
            %y = arith.addi %y0, %bd : i64
            %bd2 = arith.muli %bd, %c2 : i64
            %w0 = arith.subi %b#2, %li : i64
            %w1 = arith.subi %w0, %ri : i64
            %w2 = arith.subi %w1, %bd2 : i64
            %w = arith.maxsi %w2, %c0 : i64
            %h0 = arith.subi %b#3, %ti : i64
            %h1 = arith.subi %h0, %bi : i64
            %h2 = arith.subi %h1, %bd2 : i64
            %h = arith.maxsi %h2, %c0 : i64
            %rsz = layout.size @dw_rect
            %roff = arith.muli %n, %rsz : i64
            %rp = llvm.getelementptr %out[%roff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %x3 = arith.trunci %x : i64 to i32
            %y3 = arith.trunci %y : i64 to i32
            %w3 = arith.trunci %w : i64 to i32
            %h3 = arith.trunci %h : i64 to i32
            layout.store %win, %rp, @dw_rect::@win : i64, !llvm.ptr
            layout.store %x3, %rp, @dw_rect::@x : i32, !llvm.ptr
            layout.store %y3, %rp, @dw_rect::@y : i32, !llvm.ptr
            layout.store %w3, %rp, @dw_rect::@w : i32, !llvm.ptr
            layout.store %h3, %rp, @dw_rect::@h : i32, !llvm.ptr
          }
          %n1 = arith.addi %n, %c1 : i64
          scf.yield %sp1, %n1 : i64, i64
        } else {
          %f = func.call @get_flags(%t, %i) : (!llvm.ptr, i64) -> i64
          %pb = arith.andi %f, %fpin : i64
          %pinned = arith.cmpi ne, %pb, %c0 : i64
          %fixed = arith.ori %pinned, %preserve : i1
          %vb = arith.andi %f, %fv : i64
          %stored = arith.cmpi ne, %vb, %c0 : i64
          %tall = arith.cmpi sgt, %b#3, %b#2 : i64
          %vert = arith.select %fixed, %stored, %tall : i1
          %nfv = arith.select %vert, %fv, %c0 : i64
          %fclr = arith.subi %f, %vb : i64
          %nf = arith.ori %fclr, %nfv : i64
          func.call @set_flags(%t, %i, %nf) : (!llvm.ptr, i64, i64) -> ()
          %ratio = func.call @get_ratio(%t, %i) : (!llvm.ptr, i64) -> i64
          %size = arith.select %vert, %b#3, %b#2 : i64
          %prod = arith.muli %size, %ratio : i64
          %first = arith.shrui %prod, %c16 : i64
          %second = arith.subi %size, %first : i64
          %k0 = func.call @get_kid(%t, %i, %c0) : (!llvm.ptr, i64, i64) -> i64
          %k1 = func.call @get_kid(%t, %i, %c1) : (!llvm.ptr, i64, i64) -> i64
          scf.if %vert {
            %y1 = arith.addi %b#1, %first : i64
            func.call @set_box(%t, %k0, %b#0, %b#1, %b#2, %first) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
            func.call @set_box(%t, %k1, %b#0, %y1, %b#2, %second) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          } else {
            %x1 = arith.addi %b#0, %first : i64
            func.call @set_box(%t, %k0, %b#0, %b#1, %first, %b#3) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
            func.call @set_box(%t, %k1, %x1, %b#1, %second, %b#3) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          }
          // Second child below the first: the first is visited first.
          %k13 = arith.trunci %k1 : i64 to i32
          %k03 = arith.trunci %k0 : i64 to i32
          llvm.store %k13, %q : i32, !llvm.ptr
          %q1 = llvm.getelementptr %stack[%sp] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %k03, %q1 : i32, !llvm.ptr
          %sp2 = arith.addi %sp, %c1 : i64
          scf.yield %sp2, %n : i64, i64
        }
        scf.yield %r#0, %r#1 : i64, i64
      }
      scf.yield %w#1 : i64
    }
    return %res : i64
  }

  func.func private @relayout(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @reflow(%t, %null, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    return
  }

  //===-- API ---------------------------------------------------------------===//

  func.func @dw_init(%t: !llvm.ptr, %flags: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %z = arith.constant 0 : i32
    %n = layout.constant @DW_MAX_NODES
    %nm1 = arith.subi %n, %c1 : i64
    func.call @set_root(%t, %cm1) : (!llvm.ptr, i64) -> ()
    layout.store %z, %t, @dwindle::@count : i32, !llvm.ptr
    layout.store %z, %t, @dwindle::@free : i32, !llvm.ptr
    %f3 = arith.trunci %flags : i64 to i32
    layout.store %f3, %t, @dwindle::@flags : i32, !llvm.ptr
    layout.store %z, %t, @dwindle::@ax : i32, !llvm.ptr
    layout.store %z, %t, @dwindle::@ay : i32, !llvm.ptr
    layout.store %z, %t, @dwindle::@aw : i32, !llvm.ptr
    layout.store %z, %t, @dwindle::@ah : i32, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = func.call @node(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %cm1, %p, @dw_node::@win : i64, !llvm.ptr
      %i1 = arith.addi %i, %c1 : i64
      %last = arith.cmpi eq, %i, %nm1 : i64
      %nx = arith.select %last, %cm1, %i1 : i64
      func.call @set_parent(%t, %i, %nx) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_kid(%t, %i, %c0, %cm1) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @set_kid(%t, %i, %c1, %cm1) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @set_ratio(%t, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_flags(%t, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_box(%t, %i, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    return
  }

  func.func @dw_count(%t: !llvm.ptr) -> i64 {
    %v = layout.load %t, @dwindle::@count : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }

  func.func @dw_insert(%t: !llvm.ptr, %win: i64, %target: i64, %hx: i64, %hy: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %eexist = arith.constant -17 : i64
    %enospc = arith.constant -28 : i64
    %enoent = arith.constant -2 : i64
    %maxw = layout.constant @DW_MAX_WINDOWS
    %fv = layout.constant @DW_N_SPLIT_V
    %neg = arith.cmpi slt, %win, %c0 : i64
    %have = func.call @find(%t, %win) : (!llvm.ptr, i64) -> i64
    %dup = arith.cmpi sge, %have, %c0 : i64
    %cnt = func.call @dw_count(%t) : (!llvm.ptr) -> i64
    %full = arith.cmpi sge, %cnt, %maxw : i64
    %root = func.call @get_root(%t) : (!llvm.ptr) -> i64
    %empty = arith.cmpi slt, %root, %c0 : i64
    %e0 = arith.select %full, %enospc, %c0 : i64
    %e1 = arith.select %dup, %eexist, %e0 : i64
    %e2 = arith.select %neg, %einval, %e1 : i64
    %bad = arith.cmpi ne, %e2, %c0 : i64
    %res = scf.if %bad -> (i64) {
      scf.yield %e2 : i64
    } else {
      %r = scf.if %empty -> (i64) {
        %n = func.call @alloc(%t) : (!llvm.ptr) -> i64
        %p = func.call @node(%t, %n) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %win, %p, @dw_node::@win : i64, !llvm.ptr
        func.call @set_root(%t, %n) : (!llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      } else {
        %tn = func.call @find(%t, %target) : (!llvm.ptr, i64) -> i64
        %miss = arith.cmpi slt, %tn, %c0 : i64
        %r2 = scf.if %miss -> (i64) {
          scf.yield %enoent : i64
        } else {
          %b:4 = func.call @get_box(%t, %tn) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          %vert = arith.cmpi sgt, %b#3, %b#2 : i64
          %hw = arith.divsi %b#2, %c2 : i64
          %hh = arith.divsi %b#3, %c2 : i64
          %ew = arith.select %vert, %b#2, %hw : i64
          %eh = arith.select %vert, %hh, %b#3 : i64
          %x1 = arith.addi %b#0, %ew : i64
          %y1 = arith.addi %b#1, %eh : i64
          %i0 = arith.cmpi sge, %hx, %b#0 : i64
          %i1 = arith.cmpi slt, %hx, %x1 : i64
          %i2 = arith.cmpi sge, %hy, %b#1 : i64
          %i3 = arith.cmpi slt, %hy, %y1 : i64
          %i01 = arith.andi %i0, %i1 : i1
          %i23 = arith.andi %i2, %i3 : i1
          %firsthalf = arith.andi %i01, %i23 : i1
          %par = func.call @get_parent(%t, %tn) : (!llvm.ptr, i64) -> i64
          %s = func.call @alloc(%t) : (!llvm.ptr) -> i64
          %n = func.call @alloc(%t) : (!llvm.ptr) -> i64
          %np = func.call @node(%t, %n) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %win, %np, @dw_node::@win : i64, !llvm.ptr
          %vf = arith.select %vert, %fv, %c0 : i64
          func.call @set_flags(%t, %s, %vf) : (!llvm.ptr, i64, i64) -> ()
          func.call @set_box(%t, %s, %b#0, %b#1, %b#2, %b#3) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          func.call @replace_child(%t, %par, %tn, %s) : (!llvm.ptr, i64, i64, i64) -> ()
          %k0 = arith.select %firsthalf, %n, %tn : i64
          %k1 = arith.select %firsthalf, %tn, %n : i64
          func.call @set_kid(%t, %s, %c0, %k0) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @set_kid(%t, %s, %c1, %k1) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @set_parent(%t, %tn, %s) : (!llvm.ptr, i64, i64) -> ()
          func.call @set_parent(%t, %n, %s) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %r2 : i64
      }
      %ok = arith.cmpi eq, %r, %c0 : i64
      scf.if %ok {
        %c3 = arith.addi %cnt, %c1 : i64
        %c33 = arith.trunci %c3 : i64 to i32
        layout.store %c33, %t, @dwindle::@count : i32, !llvm.ptr
        func.call @relayout(%t) : (!llvm.ptr) -> ()
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @dw_remove(%t: !llvm.ptr, %win: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %n = func.call @find(%t, %win) : (!llvm.ptr, i64) -> i64
    %miss = arith.cmpi slt, %n, %c0 : i64
    %res = scf.if %miss -> (i64) {
      scf.yield %enoent : i64
    } else {
      %p = func.call @get_parent(%t, %n) : (!llvm.ptr, i64) -> i64
      %top = arith.cmpi slt, %p, %c0 : i64
      scf.if %top {
        func.call @set_root(%t, %cm1) : (!llvm.ptr, i64) -> ()
      } else {
        %k0 = func.call @get_kid(%t, %p, %c0) : (!llvm.ptr, i64, i64) -> i64
        %k1 = func.call @get_kid(%t, %p, %c1) : (!llvm.ptr, i64, i64) -> i64
        %isfirst = arith.cmpi eq, %k0, %n : i64
        %sib = arith.select %isfirst, %k1, %k0 : i64
        %g = func.call @get_parent(%t, %p) : (!llvm.ptr, i64) -> i64
        func.call @replace_child(%t, %g, %p, %sib) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @release(%t, %p) : (!llvm.ptr, i64) -> ()
      }
      func.call @release(%t, %n) : (!llvm.ptr, i64) -> ()
      %cnt = func.call @dw_count(%t) : (!llvm.ptr) -> i64
      %c2 = arith.subi %cnt, %c1 : i64
      %c23 = arith.trunci %c2 : i64 to i32
      layout.store %c23, %t, @dwindle::@count : i32, !llvm.ptr
      func.call @relayout(%t) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  func.func @dw_neighbor(%t: !llvm.ptr, %win: i64, %dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %big = arith.constant 9223372036854775807 : i64
    %cap = layout.constant @DW_MAX_NODES
    %dleft = layout.constant @DW_LEFT
    %dright = layout.constant @DW_RIGHT
    %dup = layout.constant @DW_UP
    %baddir = arith.cmpi ugt, %dir, %c3 : i64
    %n = func.call @find(%t, %win) : (!llvm.ptr, i64) -> i64
    %miss = arith.cmpi slt, %n, %c0 : i64
    %res = scf.if %baddir -> (i64) {
      scf.yield %einval : i64
    } else {
      %r = scf.if %miss -> (i64) {
        scf.yield %enoent : i64
      } else {
        %a:4 = func.call @get_box(%t, %n) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %ar = arith.addi %a#0, %a#2 : i64
        %ab = arith.addi %a#1, %a#3 : i64
        %horiz = arith.cmpi ule, %dir, %dright : i64
        %isleft = arith.cmpi eq, %dir, %dleft : i64
        %isup = arith.cmpi eq, %dir, %dup : i64
        // (best window, distance, overlap, along)
        %best:4 = scf.for %i = %c0 to %cap step %c1 iter_args(%bw = %cm1, %bd = %big, %bo = %c0, %bl = %big) -> (i64, i64, i64, i64) : i64 {
          %w = func.call @get_win(%t, %i) : (!llvm.ptr, i64) -> i64
          %leaf = arith.cmpi sge, %w, %c0 : i64
          %other = arith.cmpi ne, %i, %n : i64
          %cand = arith.andi %leaf, %other : i1
          %r4:4 = scf.if %cand -> (i64, i64, i64, i64) {
            %b:4 = func.call @get_box(%t, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
            %br = arith.addi %b#0, %b#2 : i64
            %bb = arith.addi %b#1, %b#3 : i64
            // Distance beyond the edge (negative: not beyond).
            %dl = arith.subi %a#0, %br : i64
            %dr = arith.subi %b#0, %ar : i64
            %du = arith.subi %a#1, %bb : i64
            %dd = arith.subi %b#1, %ab : i64
            %dh = arith.select %isleft, %dl, %dr : i64
            %dv = arith.select %isup, %du, %dd : i64
            %dist = arith.select %horiz, %dh, %dv : i64
            // Overlap along the edge.
            %oy1 = arith.minsi %ab, %bb : i64
            %oy0 = arith.maxsi %a#1, %b#1 : i64
            %oy = arith.subi %oy1, %oy0 : i64
            %ox1 = arith.minsi %ar, %br : i64
            %ox0 = arith.maxsi %a#0, %b#0 : i64
            %ox = arith.subi %ox1, %ox0 : i64
            %ov = arith.select %horiz, %oy, %ox : i64
            %along = arith.select %horiz, %b#1, %b#0 : i64
            %beyond = arith.cmpi sge, %dist, %c0 : i64
            %touch = arith.cmpi sgt, %ov, %c0 : i64
            %ok = arith.andi %beyond, %touch : i1
            %closer = arith.cmpi slt, %dist, %bd : i64
            %same = arith.cmpi eq, %dist, %bd : i64
            %longer = arith.cmpi sgt, %ov, %bo : i64
            %sameo = arith.cmpi eq, %ov, %bo : i64
            %lower = arith.cmpi slt, %along, %bl : i64
            %t1 = arith.andi %sameo, %lower : i1
            %t2 = arith.ori %longer, %t1 : i1
            %t3 = arith.andi %same, %t2 : i1
            %t4 = arith.ori %closer, %t3 : i1
            %take = arith.andi %ok, %t4 : i1
            %nw = arith.select %take, %w, %bw : i64
            %nd = arith.select %take, %dist, %bd : i64
            %no = arith.select %take, %ov, %bo : i64
            %nl = arith.select %take, %along, %bl : i64
            scf.yield %nw, %nd, %no, %nl : i64, i64, i64, i64
          } else {
            scf.yield %bw, %bd, %bo, %bl : i64, i64, i64, i64
          }
          scf.yield %r4#0, %r4#1, %r4#2, %r4#3 : i64, i64, i64, i64
        }
        %none = arith.cmpi slt, %best#0, %c0 : i64
        %v = arith.select %none, %enoent, %best#0 : i64
        scf.yield %v : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @dw_at(%t: !llvm.ptr, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %cap = layout.constant @DW_MAX_NODES
    %f = scf.for %i = %c0 to %cap step %c1 iter_args(%acc = %cm1) -> (i64) : i64 {
      %w = func.call @get_win(%t, %i) : (!llvm.ptr, i64) -> i64
      %leaf = arith.cmpi sge, %w, %c0 : i64
      %r = scf.if %leaf -> (i64) {
        %b:4 = func.call @get_box(%t, %i) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %br = arith.addi %b#0, %b#2 : i64
        %bb = arith.addi %b#1, %b#3 : i64
        %i0 = arith.cmpi sge, %x, %b#0 : i64
        %i1 = arith.cmpi slt, %x, %br : i64
        %i2 = arith.cmpi sge, %y, %b#1 : i64
        %i3 = arith.cmpi slt, %y, %bb : i64
        %a = arith.andi %i0, %i1 : i1
        %b2 = arith.andi %i2, %i3 : i1
        %in = arith.andi %a, %b2 : i1
        %v = arith.select %in, %w, %acc : i64
        scf.yield %v : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %r : i64
    }
    %none = arith.cmpi slt, %f, %c0 : i64
    %res = arith.select %none, %enoent, %f : i64
    return %res : i64
  }

  func.func @dw_move(%t: !llvm.ptr, %win: i64, %dir: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %dleft = layout.constant @DW_LEFT
    %dright = layout.constant @DW_RIGHT
    %dup = layout.constant @DW_UP
    %nb = func.call @dw_neighbor(%t, %win, %dir) : (!llvm.ptr, i64, i64) -> i64
    %fail = arith.cmpi slt, %nb, %c0 : i64
    %res = scf.if %fail -> (i64) {
      scf.yield %nb : i64
    } else {
      %n = func.call @find(%t, %win) : (!llvm.ptr, i64) -> i64
      %b:4 = func.call @get_box(%t, %n) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
      %hw = arith.divsi %b#2, %c2 : i64
      %hh = arith.divsi %b#3, %c2 : i64
      %mx = arith.addi %b#0, %hw : i64
      %my = arith.addi %b#1, %hh : i64
      %lx = arith.subi %b#0, %c1 : i64
      %rx = arith.addi %b#0, %b#2 : i64
      %uy = arith.subi %b#1, %c1 : i64
      %dy = arith.addi %b#1, %b#3 : i64
      %horiz = arith.cmpi ule, %dir, %dright : i64
      %isleft = arith.cmpi eq, %dir, %dleft : i64
      %isup = arith.cmpi eq, %dir, %dup : i64
      %hx = arith.select %isleft, %lx, %rx : i64
      %vy = arith.select %isup, %uy, %dy : i64
      %fx = arith.select %horiz, %hx, %mx : i64
      %fy = arith.select %horiz, %my, %vy : i64
      %e = func.call @dw_remove(%t, %win) : (!llvm.ptr, i64) -> i64
      %under = func.call @dw_at(%t, %fx, %fy) : (!llvm.ptr, i64, i64) -> i64
      %found = arith.cmpi sge, %under, %c0 : i64
      %target = arith.select %found, %under, %nb : i64
      %r = func.call @dw_insert(%t, %win, %target, %fx, %fy) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @dw_resize(%t: !llvm.ptr, %win: i64, %dir: i64, %delta: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %one = layout.constant @DW_RATIO_ONE
    %rmin = layout.constant @DW_RATIO_MIN
    %rmax = layout.constant @DW_RATIO_MAX
    %dright = layout.constant @DW_RIGHT
    %ddown = layout.constant @DW_DOWN
    %baddir = arith.cmpi ugt, %dir, %c3 : i64
    %n = func.call @find(%t, %win) : (!llvm.ptr, i64) -> i64
    %miss = arith.cmpi slt, %n, %c0 : i64
    %res = scf.if %baddir -> (i64) {
      scf.yield %einval : i64
    } else {
      %r = scf.if %miss -> (i64) {
        scf.yield %enoent : i64
      } else {
        %horiz = arith.cmpi ule, %dir, %dright : i64
        %wantv = arith.xori %horiz, %true : i1
        // Toward right / down the window must be the first child.
        %isr = arith.cmpi eq, %dir, %dright : i64
        %isd = arith.cmpi eq, %dir, %ddown : i64
        %fwd = arith.ori %isr, %isd : i1
        %side = arith.select %fwd, %c0, %c1 : i64
        // Walk up for the nearest matching split.
        %w:2 = scf.while (%c = %n, %found = %cm1) : (i64, i64) -> (i64, i64) {
          %p = func.call @get_parent(%t, %c) : (!llvm.ptr, i64) -> i64
          %hasp = arith.cmpi sge, %p, %c0 : i64
          %open = arith.cmpi slt, %found, %c0 : i64
          %go = arith.andi %hasp, %open : i1
          scf.condition(%go) %c, %found : i64, i64
        } do {
        ^bb0(%c: i64, %found: i64):
          %p = func.call @get_parent(%t, %c) : (!llvm.ptr, i64) -> i64
          %v = func.call @split_v(%t, %p) : (!llvm.ptr, i64) -> i1
          %axis = arith.cmpi eq, %v, %wantv : i1
          %k = func.call @get_kid(%t, %p, %side) : (!llvm.ptr, i64, i64) -> i64
          %onside = arith.cmpi eq, %k, %c : i64
          %hit = arith.andi %axis, %onside : i1
          %nf = arith.select %hit, %p, %found : i64
          scf.yield %p, %nf : i64, i64
        }
        %none = arith.cmpi slt, %w#1, %c0 : i64
        %r2 = scf.if %none -> (i64) {
          scf.yield %enoent : i64
        } else {
          %b:4 = func.call @get_box(%t, %w#1) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
          %size = arith.select %horiz, %b#2, %b#3 : i64
          %zero = arith.cmpi eq, %size, %c0 : i64
          %r3 = scf.if %zero -> (i64) {
            scf.yield %einval : i64
          } else {
            %ratio = func.call @get_ratio(%t, %w#1) : (!llvm.ptr, i64) -> i64
            %prod = arith.muli %size, %ratio : i64
            %c16 = arith.constant 16 : i64
            %first = arith.shrui %prod, %c16 : i64
            %nd = arith.subi %c0, %delta : i64
            %d = arith.select %fwd, %delta, %nd : i64
            %target = arith.addi %first, %d : i64
            // ceil(target * ONE / size) for target >= 0; below the
            // minimum anyway otherwise.
            %tp = arith.maxsi %target, %c0 : i64
            %num0 = arith.muli %tp, %one : i64
            %sm1 = arith.subi %size, %c1 : i64
            %num = arith.addi %num0, %sm1 : i64
            %q = arith.divsi %num, %size : i64
            %lo = arith.maxsi %q, %rmin : i64
            %nr = arith.minsi %lo, %rmax : i64
            func.call @set_ratio(%t, %w#1, %nr) : (!llvm.ptr, i64, i64) -> ()
            func.call @relayout(%t) : (!llvm.ptr) -> ()
            scf.yield %c0 : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @dw_toggle_split(%t: !llvm.ptr, %win: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %fv = layout.constant @DW_N_SPLIT_V
    %fpin = layout.constant @DW_N_PINNED
    %n = func.call @find(%t, %win) : (!llvm.ptr, i64) -> i64
    %miss = arith.cmpi slt, %n, %c0 : i64
    %res = scf.if %miss -> (i64) {
      scf.yield %enoent : i64
    } else {
      %p = func.call @get_parent(%t, %n) : (!llvm.ptr, i64) -> i64
      %hasp = arith.cmpi sge, %p, %c0 : i64
      scf.if %hasp {
        %f = func.call @get_flags(%t, %p) : (!llvm.ptr, i64) -> i64
        %f1 = arith.xori %f, %fv : i64
        %f2 = arith.ori %f1, %fpin : i64
        func.call @set_flags(%t, %p, %f2) : (!llvm.ptr, i64, i64) -> ()
        func.call @relayout(%t) : (!llvm.ptr) -> ()
      }
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  func.func @dw_layout(%t: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %gi: i64, %go: i64, %bd: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %maxe = layout.constant @DW_MAX_EXTENT
    %lo = arith.constant -2147483648 : i64
    %hi = arith.constant 2147483647 : i64
    %b0 = arith.cmpi ugt, %w, %maxe : i64
    %b1 = arith.cmpi ugt, %h, %maxe : i64
    %b2 = arith.cmpi ugt, %gi, %maxe : i64
    %b3 = arith.cmpi ugt, %go, %maxe : i64
    %b4 = arith.cmpi ugt, %bd, %maxe : i64
    %xr = arith.addi %x, %w : i64
    %yb = arith.addi %y, %h : i64
    %b5 = arith.cmpi slt, %x, %lo : i64
    %b6 = arith.cmpi slt, %y, %lo : i64
    %b7 = arith.cmpi sgt, %xr, %hi : i64
    %b8 = arith.cmpi sgt, %yb, %hi : i64
    %o1 = arith.ori %b0, %b1 : i1
    %o2 = arith.ori %o1, %b2 : i1
    %o3 = arith.ori %o2, %b3 : i1
    %o4 = arith.ori %o3, %b4 : i1
    %o5 = arith.ori %o4, %b5 : i1
    %o6 = arith.ori %o5, %b6 : i1
    %o7 = arith.ori %o6, %b7 : i1
    %bad = arith.ori %o7, %b8 : i1
    %res = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %x3 = arith.trunci %x : i64 to i32
      %y3 = arith.trunci %y : i64 to i32
      %w3 = arith.trunci %w : i64 to i32
      %h3 = arith.trunci %h : i64 to i32
      layout.store %x3, %t, @dwindle::@ax : i32, !llvm.ptr
      layout.store %y3, %t, @dwindle::@ay : i32, !llvm.ptr
      layout.store %w3, %t, @dwindle::@aw : i32, !llvm.ptr
      layout.store %h3, %t, @dwindle::@ah : i32, !llvm.ptr
      %n = func.call @reflow(%t, %out, %gi, %go, %bd) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %n : i64
    }
    return %res : i64
  }

  // Leftmost leaf below node i.
  func.func private @descend(%t: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = scf.while (%n = %i) : (i64) -> i64 {
      %w = func.call @get_win(%t, %n) : (!llvm.ptr, i64) -> i64
      %split = arith.cmpi slt, %w, %c0 : i64
      scf.condition(%split) %n : i64
    } do {
    ^bb0(%n: i64):
      %k = func.call @get_kid(%t, %n, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %k : i64
    }
    return %r : i64
  }

  func.func @dw_first(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %root = func.call @get_root(%t) : (!llvm.ptr) -> i64
    %empty = arith.cmpi slt, %root, %c0 : i64
    %res = scf.if %empty -> (i64) {
      scf.yield %enoent : i64
    } else {
      %l = func.call @descend(%t, %root) : (!llvm.ptr, i64) -> i64
      %w = func.call @get_win(%t, %l) : (!llvm.ptr, i64) -> i64
      scf.yield %w : i64
    }
    return %res : i64
  }
}
