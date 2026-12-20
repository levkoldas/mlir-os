// Layer command block tests (guest/render/layer.mlir) on scenes of their
// own (no compositor).
//
// test_layer_border_damage (pure): a 512 x 512 scene with a layer block
// drawing a 300 x 200 layer at (100, 100) (12-pixel corners, a 2-pixel
// border of TH_CONTROL, the floating shadow); after its damage is taken,
// the border's colour role becomes TH_ACCENT: the damage marks the
// 64-pixel tiles of the border's strips and corners only (rows 1 and 4,
// columns 1 and 6, which the edges cross), none of the interior tiles
// (columns 2..5 of rows 2..3) nor any tile outside the layer's rect
// (the shadow, the image and the clip are untouched); setting the same
// look again damages nothing; layer_shadow_blur scales the blur radius
// (3 at scale 1, 6 at 2, 10 at 3 and 4; radius 1 gives 2 at scale 2).
// test_layer_determinism renders, with the CPU renderer, a 256 x 192
// scene (TH_GROUND background) whose layer block shows a 64 x 48 image,
// frosted (a uniform frost image, render/frost.mlir), with 8-pixel
// corners, the floating shadow and a TH_ACCENT border, while an
// animation (render/anim.mlir: ease-out-quint, 180 ms, placement and
// opacity) runs from tick 0 to its landing at tick 11, one whole frame
// per tick; doing it again in a fresh scene gives every frame bit for bit
// (SHA-256 of the pixels), and the landed frame equals a fresh scene's
// frame of the block set straight at the target.  It prints the cost of
// an animating layer's tick, the fastest of the 24 animated ticks:
//   layer: tick edit <ns> ns, frame 256x192 <us> us
// (layer_block_set of the tick's values; render_frame of the whole
// scene on the CPU).  Failure codes name the step.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @theme_color(i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_image_blank(i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_tiles(!llvm.ptr) -> i64
  llvm.func @layer_block_add(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @layer_block_set(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @layer_shadow_blur(i64, i64) -> i64
  llvm.func @anim_start(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @anim_at(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @frost_make(!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @render_pool_new() -> !llvm.ptr
  llvm.func @render_pool_free(!llvm.ptr)
  llvm.func @render_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @sha256_init(!llvm.ptr)
  llvm.func @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @sha256_final(!llvm.ptr, !llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_edit("layer: tick edit \00")
  llvm.mlir.global internal constant @m_frame(" ns, frame 256x192 \00")
  llvm.mlir.global internal constant @m_us(" us\0A\00")
  // Fastest {edit, frame} ns seen by @frames.
  llvm.mlir.global internal @best(dense<9223372036854775807> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>

  // A look into lk: image img, frost fr, placement, opacity, style.
  func.func private @look(%lk: !llvm.ptr, %img: !llvm.ptr, %fr: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %op: i64, %rad: i64, %mat: i64, %sh: i64, %bw: i64, %role: i64, %dw: i64, %dh: i64) {
    %c1 = arith.constant 1 : i64
    layout.store %img, %lk, @layer_look::@img : !llvm.ptr, !llvm.ptr
    layout.store %fr, %lk, @layer_look::@frost : !llvm.ptr, !llvm.ptr
    layout.store %x, %lk, @layer_look::@x : i64, !llvm.ptr
    layout.store %y, %lk, @layer_look::@y : i64, !llvm.ptr
    layout.store %w, %lk, @layer_look::@w : i64, !llvm.ptr
    layout.store %h, %lk, @layer_look::@h : i64, !llvm.ptr
    layout.store %op, %lk, @layer_look::@opacity : i64, !llvm.ptr
    %st = layout.addr %lk, @layer_look::@style : !llvm.ptr
    layout.store %rad, %st, @comp_style::@radius : i64, !llvm.ptr
    layout.store %mat, %st, @comp_style::@material : i64, !llvm.ptr
    layout.store %sh, %st, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %bw, %st, @comp_style::@border_w : i64, !llvm.ptr
    layout.store %role, %st, @comp_style::@border_color : i64, !llvm.ptr
    %sflags1 = arith.constant 0 : i64
    layout.store %sflags1, %st, @comp_style::@flags : i64, !llvm.ptr
    layout.store %dw, %lk, @layer_look::@dw : i64, !llvm.ptr
    layout.store %dh, %lk, @layer_look::@dh : i64, !llvm.ptr
    layout.store %c1, %lk, @layer_look::@scale : i64, !llvm.ptr
    return
  }

  // Whether tile (c, r) of tracker d is damaged.
  func.func private @tile(%d: !llvm.ptr, %c: i64, %r: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %row = layout.load %d, @dirty::@bits[%r] : !llvm.ptr -> i64
    %b = arith.shrui %row, %c : i64
    %bit = arith.andi %b, %c1 : i64
    %on = arith.cmpi ne, %bit, %c0 : i64
    return %on : i1
  }

  func.func @test_layer_border_damage() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c255 = arith.constant 255 : i64
    %c300 = arith.constant 300 : i64
    %c512 = arith.constant 512 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %bg = arith.constant 0xFF141416 : i64
    %sc = llvm.call @scene_new(%c512, %c512, %c64, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %bsz = layout.size @layer_block
    %blk = llvm.alloca %bsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lsz = layout.size @layer_look
    %lk = llvm.alloca %lsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ra = llvm.call @layer_block_add(%sc, %blk) : (!llvm.ptr, !llvm.ptr) -> i64
    %img = llvm.call @scene_image_blank(%c300, %c200, %c1) : (i64, i64, i64) -> !llvm.ptr
    %none = layout.constant @MATERIAL_NONE
    %float = layout.constant @SHADOW_FLOATING
    %control = layout.constant @TH_CONTROL
    %accent = layout.constant @TH_ACCENT
    func.call @look(%lk, %img, %z, %c100, %c100, %c300, %c200, %c255, %c12, %none, %float, %c2, %control, %c512, %c512) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %rs = llvm.call @layer_block_set(%sc, %blk, %lk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %q1a = arith.cmpi eq, %ra, %c0 : i64
    %q1b = arith.cmpi eq, %rs, %c0 : i64
    %q1 = arith.andi %q1a, %q1b : i1
    %e1 = func.call @t_expect(%c0, %q1, %c1) : (i64, i1, i64) -> i64
    %dsz = layout.size @dirty
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @dirty_init(%d, %c512, %c512) : (!llvm.ptr, i64, i64) -> ()
    %t0 = llvm.call @scene_take_damage(%sc, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    // The same look again: nothing.
    llvm.call @dirty_init(%d, %c512, %c512) : (!llvm.ptr, i64, i64) -> ()
    %rs1 = llvm.call @layer_block_set(%sc, %blk, %lk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %t1 = llvm.call @scene_take_damage(%sc, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %q2 = arith.cmpi eq, %t1, %c0 : i64
    %e2 = func.call @t_expect(%e1, %q2, %c2) : (i64, i1, i64) -> i64
    // The border's colour: strips and corners only.
    %st = layout.addr %lk, @layer_look::@style : !llvm.ptr
    layout.store %accent, %st, @comp_style::@border_color : i64, !llvm.ptr
    %sflags2 = arith.constant 0 : i64
    layout.store %sflags2, %st, @comp_style::@flags : i64, !llvm.ptr
    llvm.call @dirty_init(%d, %c512, %c512) : (!llvm.ptr, i64, i64) -> ()
    %rs2 = llvm.call @layer_block_set(%sc, %blk, %lk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %t2 = llvm.call @scene_take_damage(%sc, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %top = func.call @tile(%d, %c3, %c1) : (!llvm.ptr, i64, i64) -> i1
    %bot = func.call @tile(%d, %c3, %c4) : (!llvm.ptr, i64, i64) -> i1
    %lft = func.call @tile(%d, %c1, %c2) : (!llvm.ptr, i64, i64) -> i1
    %rgt = func.call @tile(%d, %c6, %c3) : (!llvm.ptr, i64, i64) -> i1
    %s0 = arith.andi %top, %bot : i1
    %s1 = arith.andi %lft, %rgt : i1
    %sides = arith.andi %s0, %s1 : i1
    %e3 = func.call @t_expect(%e2, %sides, %c3) : (i64, i1, i64) -> i64
    // Interior tiles (columns 2..5, rows 2..3) and everything outside the
    // layer's tiles (rows 0, 5..7; columns 0, 7) are clean.
    %clean = scf.for %r = %c0 to %c8 step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %rowok = scf.for %c = %c0 to %c8 step %c1 iter_args(%ok2 = %ok) -> (i1) : i64 {
        %on = func.call @tile(%d, %c, %r) : (!llvm.ptr, i64, i64) -> i1
        %ci = arith.cmpi sge, %c, %c2 : i64
        %ci2 = arith.cmpi sle, %c, %c5 : i64
        %ri = arith.cmpi sge, %r, %c2 : i64
        %ri2 = arith.cmpi sle, %r, %c3 : i64
        %inc = arith.andi %ci, %ci2 : i1
        %inr = arith.andi %ri, %ri2 : i1
        %interior = arith.andi %inc, %inr : i1
        %co = arith.cmpi slt, %c, %c1 : i64
        %co2 = arith.cmpi sgt, %c, %c6 : i64
        %ro = arith.cmpi slt, %r, %c1 : i64
        %ro2 = arith.cmpi sgt, %r, %c4 : i64
        %oc = arith.ori %co, %co2 : i1
        %orr = arith.ori %ro, %ro2 : i1
        %outside = arith.ori %oc, %orr : i1
        %forbidden = arith.ori %interior, %outside : i1
        %bad = arith.andi %forbidden, %on : i1
        %good = arith.xori %bad, %true : i1
        %ok3 = arith.andi %ok2, %good : i1
        scf.yield %ok3 : i1
      }
      scf.yield %rowok : i1
    }
    %e4 = func.call @t_expect(%e3, %clean, %c4) : (i64, i1, i64) -> i64
    // Blur radii for the scale.
    %b31 = llvm.call @layer_shadow_blur(%c3, %c1) : (i64, i64) -> i64
    %b32 = llvm.call @layer_shadow_blur(%c3, %c2) : (i64, i64) -> i64
    %b33 = llvm.call @layer_shadow_blur(%c3, %c3) : (i64, i64) -> i64
    %b34 = llvm.call @layer_shadow_blur(%c3, %c4) : (i64, i64) -> i64
    %b12 = llvm.call @layer_shadow_blur(%c1, %c2) : (i64, i64) -> i64
    %v0 = arith.cmpi eq, %b31, %c3 : i64
    %v1 = arith.cmpi eq, %b32, %c6 : i64
    %v2 = arith.cmpi eq, %b33, %c10 : i64
    %v3 = arith.cmpi eq, %b34, %c10 : i64
    %v4 = arith.cmpi eq, %b12, %c2 : i64
    %v01 = arith.andi %v0, %v1 : i1
    %v23 = arith.andi %v2, %v3 : i1
    %v03 = arith.andi %v01, %v23 : i1
    %vok = arith.andi %v03, %v4 : i1
    %e5 = func.call @t_expect(%e4, %vok, %c5) : (i64, i1, i64) -> i64
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    return %e5 : i64
  }

  // A 256 x 192 scene with one layer block, rendered whole for each tick
  // 0 .. n - 1 of animation a (its values into the block's look); the
  // SHA-256 of every frame's pixels into digests (32 bytes per tick).
  // With a null, one frame of look lk as it is.  0 or the first error.
  func.func private @frames(%img: !llvm.ptr, %fr: !llvm.ptr, %a: !llvm.ptr, %n: i64, %lk: !llvm.ptr, %digests: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %w = arith.constant 256 : i64
    %h = arith.constant 192 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %groundr = layout.constant @TH_GROUND
    %bg = func.call @theme_color(%groundr) : (i64) -> i64
    %sc = llvm.call @scene_new(%w, %h, %c64, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %bsz = layout.size @layer_block
    %blk = llvm.alloca %bsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ra = llvm.call @layer_block_add(%sc, %blk) : (!llvm.ptr, !llvm.ptr) -> i64
    %stride = arith.muli %w, %c4 : i64
    %bytes = arith.muli %stride, %h : i64
    %px = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %csz = layout.size @canvas
    %cv = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %px, %w, %h, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %rect = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %r1 = llvm.getelementptr %rect[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %r2 = llvm.getelementptr %rect[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %r3 = llvm.getelementptr %rect[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %rect : i64, !llvm.ptr
    llvm.store %c0, %r1 : i64, !llvm.ptr
    llvm.store %w, %r2 : i64, !llvm.ptr
    llvm.store %h, %r3 : i64, !llvm.ptr
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %vals = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %sha = llvm.alloca %c1 x !llvm.array<112 x i8> : (i64) -> !llvm.ptr
    %noa = llvm.icmp "eq" %a, %z : !llvm.ptr
    %err = scf.for %k = %c0 to %n step %c1 iter_args(%e = %ra) -> (i64) : i64 {
      scf.if %noa {
      } else {
        %l = llvm.call @anim_at(%a, %k, %vals) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %v1 = llvm.getelementptr %vals[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %v2 = llvm.getelementptr %vals[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %v3 = llvm.getelementptr %vals[3] : (!llvm.ptr) -> !llvm.ptr, i64
        %v4 = llvm.getelementptr %vals[4] : (!llvm.ptr) -> !llvm.ptr, i64
        %x = llvm.load %vals : !llvm.ptr -> i64
        %y = llvm.load %v1 : !llvm.ptr -> i64
        %ww = llvm.load %v2 : !llvm.ptr -> i64
        %hh = llvm.load %v3 : !llvm.ptr -> i64
        %op = llvm.load %v4 : !llvm.ptr -> i64
        layout.store %x, %lk, @layer_look::@x : i64, !llvm.ptr
        layout.store %y, %lk, @layer_look::@y : i64, !llvm.ptr
        layout.store %ww, %lk, @layer_look::@w : i64, !llvm.ptr
        layout.store %hh, %lk, @layer_look::@h : i64, !llvm.ptr
        layout.store %op, %lk, @layer_look::@opacity : i64, !llvm.ptr
      }
      %ta = llvm.call @monotonic_ns() : () -> i64
      %rs = llvm.call @layer_block_set(%sc, %blk, %lk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %tb = llvm.call @monotonic_ns() : () -> i64
      %rf = llvm.call @render_frame(%pool, %sc, %cv, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %tc = llvm.call @monotonic_ns() : () -> i64
      scf.if %noa {
      } else {
        %bg0 = llvm.mlir.addressof @best : !llvm.ptr
        %bg1 = llvm.getelementptr %bg0[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %de = arith.subi %tb, %ta : i64
        %df = arith.subi %tc, %tb : i64
        %oe = llvm.load %bg0 : !llvm.ptr -> i64
        %of = llvm.load %bg1 : !llvm.ptr -> i64
        %ne = arith.minsi %oe, %de : i64
        %nf = arith.minsi %of, %df : i64
        llvm.store %ne, %bg0 : i64, !llvm.ptr
        llvm.store %nf, %bg1 : i64, !llvm.ptr
      }
      llvm.call @sha256_init(%sha) : (!llvm.ptr) -> ()
      llvm.call @sha256_update(%sha, %px, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %o = arith.muli %k, %c32 : i64
      %dp = llvm.getelementptr %digests[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @sha256_final(%sha, %dp) : (!llvm.ptr, !llvm.ptr) -> ()
      %rf0 = arith.minsi %rf, %c0 : i64
      %e1 = arith.minsi %e, %rs : i64
      %e2 = arith.minsi %e1, %rf0 : i64
      scf.yield %e2 : i64
    }
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    return %err : i64
  }

  func.func @test_layer_determinism() -> i64 attributes {test.cases = "base,stack"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %w = arith.constant 256 : i64
    %h = arith.constant 192 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    // A 64 x 48 opaque image: a diagonal gradient.
    %img = llvm.call @scene_image_blank(%c64, %c48, %c1) : (i64, i64, i64) -> !llvm.ptr
    %ip = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    %opq = arith.constant 0xFF000040 : i64
    %c16 = arith.constant 16 : i64
    scf.for %y = %c0 to %c48 step %c1 : i64 {
      scf.for %x = %c0 to %c64 step %c1 : i64 {
        %r0 = arith.muli %x, %c4 : i64
        %g0 = arith.muli %y, %c4 : i64
        %rs = arith.shli %r0, %c16 : i64
        %gs = arith.shli %g0, %c8 : i64
        %v0 = arith.ori %opq, %rs : i64
        %v1 = arith.ori %v0, %gs : i64
        %v = arith.trunci %v1 : i64 to i32
        %row = arith.muli %y, %c64 : i64
        %i = arith.addi %row, %x : i64
        %pp = llvm.getelementptr %ip[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %pp : i32, !llvm.ptr
      }
    }
    %groundr = layout.constant @TH_GROUND
    %tintr = layout.constant @TH_VIBRANCY
    %ground = func.call @theme_color(%groundr) : (i64) -> i64
    %tint = func.call @theme_color(%tintr) : (i64) -> i64
    %fr = llvm.call @frost_make(%z, %w, %h, %ground, %tint) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
    %nofr = llvm.icmp "eq" %fr, %z : !llvm.ptr
    cf.cond_br %nofr, ^out(%c1 : i64), ^run
  ^run:
    %frost = layout.constant @MATERIAL_FROST
    %float = layout.constant @SHADOW_FLOATING
    %accent = layout.constant @TH_ACCENT
    %lsz = layout.size @layer_look
    %lk = llvm.alloca %lsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c90 = arith.constant 90 : i64
    %c60 = arith.constant 60 : i64
    %c96 = arith.constant 96 : i64
    %c72 = arith.constant 72 : i64
    func.call @look(%lk, %img, %fr, %c90, %c60, %c96, %c72, %c255, %c8, %frost, %float, %c2, %accent, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    // From {20, 20, 64, 48, 0} to {90, 60, 96, 72, 255} over 180 ms
    // (landing at tick 11: 11 * 50 / 3 >= 180).
    %asz = layout.size @comp_anim
    %a = llvm.alloca %asz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %from = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %to = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %c20 = arith.constant 20 : i64
    %f1 = llvm.getelementptr %from[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %f2 = llvm.getelementptr %from[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %f3 = llvm.getelementptr %from[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %f4 = llvm.getelementptr %from[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c20, %from : i64, !llvm.ptr
    llvm.store %c20, %f1 : i64, !llvm.ptr
    llvm.store %c64, %f2 : i64, !llvm.ptr
    llvm.store %c48, %f3 : i64, !llvm.ptr
    llvm.store %c0, %f4 : i64, !llvm.ptr
    %t1 = llvm.getelementptr %to[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t2 = llvm.getelementptr %to[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %t3 = llvm.getelementptr %to[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %t4 = llvm.getelementptr %to[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c90, %to : i64, !llvm.ptr
    llvm.store %c60, %t1 : i64, !llvm.ptr
    llvm.store %c96, %t2 : i64, !llvm.ptr
    llvm.store %c72, %t3 : i64, !llvm.ptr
    llvm.store %c255, %t4 : i64, !llvm.ptr
    %ms = layout.constant @TH_MS_WINDOW_OPEN
    %quint = layout.constant @CURVE_EASE_OUT_QUINT
    llvm.call @anim_start(%a, %from, %to, %c0, %ms, %quint, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    %n = arith.constant 12 : i64
    %db = arith.muli %n, %c32 : i64
    %da = llvm.alloca %db x i8 : (i64) -> !llvm.ptr
    %dbb = llvm.alloca %db x i8 : (i64) -> !llvm.ptr
    %dc = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %ea = func.call @frames(%img, %fr, %a, %n, %lk, %da) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %eb = func.call @frames(%img, %fr, %a, %n, %lk, %dbb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %q2a = arith.cmpi eq, %ea, %c0 : i64
    %q2b = arith.cmpi eq, %eb, %c0 : i64
    %q2 = arith.andi %q2a, %q2b : i1
    %e2 = func.call @t_expect(%c0, %q2, %c2) : (i64, i1, i64) -> i64
    %cm = llvm.call @memcmp(%da, %dbb, %db) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %q3 = arith.cmpi eq, %cm, %z32 : i32
    %e3 = func.call @t_expect(%e2, %q3, %c3) : (i64, i1, i64) -> i64
    // The landed frame (tick 11) equals the target drawn directly; the
    // first (tick 0, opacity 0) differs from it.
    func.call @look(%lk, %img, %fr, %c90, %c60, %c96, %c72, %c255, %c8, %frost, %float, %c2, %accent, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %ec = func.call @frames(%img, %fr, %z, %c1, %lk, %dc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %c11 = arith.constant 11 : i64
    %lo = arith.muli %c11, %c32 : i64
    %dl = llvm.getelementptr %da[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cl = llvm.call @memcmp(%dl, %dc, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %cf = llvm.call @memcmp(%da, %dc, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %q4a = arith.cmpi eq, %ec, %c0 : i64
    %q4b = arith.cmpi eq, %cl, %z32 : i32
    %q4c = arith.cmpi ne, %cf, %z32 : i32
    %q4ab = arith.andi %q4a, %q4b : i1
    %q4 = arith.andi %q4ab, %q4c : i1
    %e4 = func.call @t_expect(%e3, %q4, %c4) : (i64, i1, i64) -> i64
    %bg0 = llvm.mlir.addressof @best : !llvm.ptr
    %bg1 = llvm.getelementptr %bg0[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %be = llvm.load %bg0 : !llvm.ptr -> i64
    %bf = llvm.load %bg1 : !llvm.ptr -> i64
    %c1000 = arith.constant 1000 : i64
    %bfu = arith.divui %bf, %c1000 : i64
    %me = llvm.mlir.addressof @m_edit : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    llvm.call @putu64(%be) : (i64) -> ()
    %mf = llvm.mlir.addressof @m_frame : !llvm.ptr
    llvm.call @puts(%mf) : (!llvm.ptr) -> ()
    llvm.call @putu64(%bfu) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%fr) : (!llvm.ptr) -> ()
    cf.br ^out(%e4 : i64)
  ^out(%e: i64):
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    return %e : i64
  }
}
