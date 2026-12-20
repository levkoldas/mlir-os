// Parallel frame rendering (spec §16.2: independent tiles run in
// parallel; §16.7: uniform tile grid).  A frame redraws only the tiles of
// its damage rectangles (render/dirty.mlir dirty_rects), not their
// bounding box.  Its work is a render graph (render/rendergraph.mlir,
// scheduled in levels by level-synchronous Kahn's algorithm): one tile
// pass, preceded by three passes per drop shadow (scene command kind 8)
// whose bounds meet a damage rectangle:
//   mask        the shadow's rounded rect drawn at full resolution into a
//               transparent W0 x H0 target (W0, H0: the shadow's bounds)
//   downsample  two mip levels (tex_mipmap, render/texsample.mlir: 2 x 2
//               box averages) to W0/4 x H0/4
//   blur        three box passes of the shadow's radius r over the quarter
//               image (boxblur_argb, lib/math/boxblur.mlir: an almost-
//               Gaussian blur, sigma = 4 sqrt(3 r (r + 1)) full pixels,
//               at 1/16 of the full-resolution cost)
// The blurred image becomes the command's aux image for this frame; the
// tile pass draws it over the shadow's bounds with canvas_draw_image's
// bilinear upsampling.  Each shadow's passes depend on one another and the
// tile pass on every blur.  An effect group (render/scene.mlir kinds 14,
// 15) adds two passes:
//   layer       its content rendered into a transparent image over the
//               layer box (render_group through a canvas whose pixel
//               origin is moved to the box)
//   effect      opacity: the layer as is; blur: boxblur_argb (three
//               passes of radius r) in place; drop shadow: the layer's
//               alpha blurred (a copy), tinted with the shadow colour at
//               the offset in the output image, the layer drawn over it
// whose result becomes the pop's aux image, drawn by the pop in draw
// order (canvas_draw_image at the group's opacity).  A chain (a shadow's
// three passes, a group's two) feeds its consumer: the tile pass, or the
// layer pass of the enclosing group, so nested groups render inside out.
// A top-level shadow or group is drawn when its bounds meet the damage;
// everything inside a drawn group is drawn (its layer is rendered whole).
//
// Pass parallelism (FrameGraph's parallel pass execution, O'Donnell, GDC
// 2017, over the levels of the graph's wavefront schedule): the passes of
// one level have no path between them, so each level is a work.parallel_for
// loop of one pass per iteration (different shadows' masks, sibling
// groups' layers, ...), level after level; the frame's span is the
// graph's critical path (at most 3 levels per nesting depth, plus the
// tile pass) instead of the sum of every pass.  Inside a pass the pixel
// work is data-parallel too: the mask as 64-row bands through canvases
// clipped to them, tex_mipmap by destination row, boxblur_argb by row and
// column strips (lib/math/boxblur.mlir), a layer as render_group's blocks
// of the 64-pixel grid (render/scene.mlir), an effect's alpha extraction
// in 64 Ki-pixel chunks and its composite as 64-row bands, clears and
// copies of full-size targets in 256 KiB chunks.  Every pixel is written by
// one iteration with the serial arithmetic, so the result is byte-identical
// to the serial passes (test_render_parallel, test_scene_effects,
// test_render_shadow_par).  The targets per shadow (mask, half, quarter
// result, blur scratch) and per group live in the pool's scratch arena
// (render/scratchalloc.mlir) for the levels between their first writer and
// last reader: targets of passes that may run at once never share memory,
// those of later levels reuse the space.
//
// The segment pass (spec §16.7): every path command meeting the active
// tiles' bounding box or inside an effect group has its edge segments
// binned into the scene's tile bins (render/tilebin.mlir
// tilebin_seg_paths, shared with the GPU renderer), one command per
// iteration of a work.parallel_for loop, each binning path appending into a
// local buffer it holds alone and publishing the path's tiles with one
// atomic reservation; tiles then draw their paths from their own
// segments.  Local buffers are cached one per CPU (one atomic exchange to
// take, one compare-and-swap to return, no shared lock on the steady
// path), so a steady frame allocates nothing to bin.
//
// The tile pass: the scene is binned into the tiles of the rectangles
// (render/tilebin.mlir: the active tiles, each with its clip box; the
// binning itself is chunk-parallel), then the active tiles are a
// work.parallel_for loop (sched/pfor.mlir): the caller
// runs ranges of tiles and lazily splits off the upper half as an I/O-class
// child task whenever its CPU's deque is empty, so any idle CPU can steal
// a range (spec 28.1: render tiles are stealable work, not a pinned role),
// and the grain is sized from the measured time per tile (about 100 us per
// stealable unit).  Each tile is rasterised with `render.tile`
// (render_tile in render/scene.mlir) within its clip box, through a private
// copy of the frame's canvas.  Tiles are disjoint and every tile writes only
// its own pixels inside its clip box, so the result is byte-identical to a
// serial render whatever CPUs run which ranges.  A busy CPU therefore never
// holds up a frame: earlier pinned per-CPU workers (one woken per CPU per
// frame) made every frame wait for the slowest woken worker, so a CPU
// held by a deadline task or a pinned spinner delayed every frame by up to
// its slice; stolen ranges go only to CPUs that are actually free
// (test_render_tiles_stealable).  A frame allocates no task when its CPU's
// deque already holds work (nested or crowded: sequential fast form).
//
//   render_pool_new() -> pool | null   null when the pool record, its
//       render graph, its scratch arena or its segment buffer pool cannot
//       be allocated
//   render_pool_free(pool)      no frame may be running
//   render_frame(pool, scene, canvas, rects, n) -> tiles rendered, or
//       -ENOMEM when binning, the graph or the arena cannot grow.  rects
//       holds n disjoint {x, y, w, h} rectangles, clipped to the canvas
//       clip; every 64-pixel tile they meet is rendered over the bounding
//       box of their parts in it (exactly the rectangles when they are
//       unions of whole tiles, as damage rectangles are), and nothing
//       else is written.  One frame at a time per pool.
//   render_shadow_image(cmd) -> image | null   the blurred image of shadow
//       command cmd (the mask, downsample and blur passes run in a row
//       into heap buffers, each data-parallel inside): what the GPU
//       renderer (render/gpurender.mlir) uploads as the shadow's texture;
//       one reference
// Work is O(binning + path segments + pixels of the damaged tiles +
// shadow and layer pixels); span O(graph levels x (largest band, block or
// strip) + one tile range); a frame allocates only when the bins,
// segments, local buffers, graph or arena must grow, plus one 56-byte range
// record per split.
// Pool: @render_pool, segment buffers @seg_pool (guest/layout/render.mlir).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sched_membw_note(i64)
  llvm.func @scene_bin(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_bins(!llvm.ptr) -> !llvm.ptr
  llvm.func @tilebin_active(!llvm.ptr) -> i64
  llvm.func @tilebin_active_tile(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_cols(!llvm.ptr) -> i64
  llvm.func @tilebin_clip(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @canvas_fill_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @tex_mipmap(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @boxblur_argb(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @rg_new() -> !llvm.ptr
  llvm.func @rg_free(!llvm.ptr)
  llvm.func @rg_reset(!llvm.ptr)
  llvm.func @rg_add(!llvm.ptr, i64, i64) -> i64
  llvm.func @rg_dep(!llvm.ptr, i64, i64) -> i64
  llvm.func @rg_schedule(!llvm.ptr) -> i64
  llvm.func @rg_levels(!llvm.ptr) -> i64
  llvm.func @rg_level_start(!llvm.ptr, i64) -> i64
  llvm.func @rg_at(!llvm.ptr, i64) -> i64
  llvm.func @rg_pos(!llvm.ptr, i64) -> i64
  llvm.func @rg_kind(!llvm.ptr, i64) -> i64
  llvm.func @rg_arg(!llvm.ptr, i64) -> i64
  llvm.func @sa_new() -> !llvm.ptr
  llvm.func @sa_free(!llvm.ptr)
  llvm.func @sa_reset(!llvm.ptr)
  llvm.func @sa_request(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sa_commit(!llvm.ptr) -> i64
  llvm.func @sa_ptr(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @tilebin_seg_pool_new() -> !llvm.ptr
  llvm.func @tilebin_seg_pool_free(!llvm.ptr)
  llvm.func @tilebin_seg_paths(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_layer_box(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_effect_box(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr)
  llvm.func @scene_effect(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @render_group(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_mask(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_draw_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64)

  // Renders active tile i of bins through a private copy of the template
  // canvas whose clip is the tile's clip box.
  func.func private @tile_one(%s: !llvm.ptr, %tmpl: !llvm.ptr, %bins: !llvm.ptr, %cols: i64, %i: i64) {
    %cvsz = layout.size @canvas
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cp = llvm.call @memcpy(%cv, %tmpl, %cvsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %t = llvm.call @tilebin_active_tile(%bins, %i) : (!llvm.ptr, i64) -> i64
    %clip = layout.addr %cv, @canvas::@clip_x0 : !llvm.ptr
    llvm.call @tilebin_clip(%bins, %t, %clip) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %tx = arith.remsi %t, %cols : i64
    %ty = arith.divsi %t, %cols : i64
    render.tile %s, %cv, %tx, %ty size 64
    // The clip box's pixels of 4 bytes (sched/membw.mlir): a damage part
    // or a tile at the surface's edge is less than 64 x 64.
    %x0 = layout.load %cv, @canvas::@clip_x0 : !llvm.ptr -> i64
    %y0 = layout.load %cv, @canvas::@clip_y0 : !llvm.ptr -> i64
    %x1 = layout.load %cv, @canvas::@clip_x1 : !llvm.ptr -> i64
    %y1 = layout.load %cv, @canvas::@clip_y1 : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    %a = arith.muli %w, %h : i64
    %c4 = arith.constant 4 : i64
    %bytes = arith.muli %a, %c4 : i64
    llvm.call @sched_membw_note(%bytes) : (i64) -> ()
    return
  }

  func.func @render_pool_new() -> !llvm.ptr {
    %size = layout.size @render_pool
    %z = llvm.mlir.zero : !llvm.ptr
    %p = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %g = llvm.call @rg_new() : () -> !llvm.ptr
    %a = llvm.call @sa_new() : () -> !llvm.ptr
    %sg = llvm.call @tilebin_seg_pool_new() : () -> !llvm.ptr
    %np = llvm.icmp "eq" %p, %z : !llvm.ptr
    %ng = llvm.icmp "eq" %g, %z : !llvm.ptr
    %na = llvm.icmp "eq" %a, %z : !llvm.ptr
    %ns = llvm.icmp "eq" %sg, %z : !llvm.ptr
    %n0 = arith.ori %np, %ng : i1
    %n1 = arith.ori %na, %ns : i1
    %none = arith.ori %n0, %n1 : i1
    cf.cond_br %none, ^nomem, ^ok
  ^nomem:
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    %hg = llvm.icmp "ne" %g, %z : !llvm.ptr
    scf.if %hg {
      llvm.call @rg_free(%g) : (!llvm.ptr) -> ()
    }
    %ha = llvm.icmp "ne" %a, %z : !llvm.ptr
    scf.if %ha {
      llvm.call @sa_free(%a) : (!llvm.ptr) -> ()
    }
    %hs = llvm.icmp "ne" %sg, %z : !llvm.ptr
    scf.if %hs {
      llvm.call @tilebin_seg_pool_free(%sg) : (!llvm.ptr) -> ()
    }
    return %z : !llvm.ptr
  ^ok:
    layout.store %g, %p, @render_pool::@graph : !llvm.ptr, !llvm.ptr
    layout.store %a, %p, @render_pool::@arena : !llvm.ptr, !llvm.ptr
    layout.store %sg, %p, @render_pool::@segs : !llvm.ptr, !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @render_pool_free(%p: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %ptb = layout.load %p, @render_pool::@pass_tab : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%ptb) : (!llvm.ptr) -> ()
    %g = layout.load %p, @render_pool::@graph : !llvm.ptr -> !llvm.ptr
    %a = layout.load %p, @render_pool::@arena : !llvm.ptr -> !llvm.ptr
    %sg = layout.load %p, @render_pool::@segs : !llvm.ptr -> !llvm.ptr
    llvm.call @rg_free(%g) : (!llvm.ptr) -> ()
    llvm.call @sa_free(%a) : (!llvm.ptr) -> ()
    llvm.call @tilebin_seg_pool_free(%sg) : (!llvm.ptr) -> ()
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    return
  }

  //===-- passes ----------------------------------------------------------===//

  // Command id of scene s.
  func.func private @cmd(%s: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %cmdsz = layout.size @scene_cmd
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %id, %cmdsz : i64
    %p = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // A shadow command's bounds size (W0, H0, multiples of 4).
  func.func private @extent(%c: !llvm.ptr) -> (i64, i64) {
    %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    return %w, %h : i64, i64
  }

  // Whether the box [bx0, bx1) x [by0, by1) meets one of the n {x, y, w,
  // h} rectangles at rects clipped to the @box clip.
  func.func private @meets_any(%rects: !llvm.ptr, %n: i64, %clip: !llvm.ptr, %bx0: i64, %by0: i64, %bx1: i64, %by1: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %false = arith.constant false
    %cx0 = layout.load %clip, @box::@x0 : !llvm.ptr -> i64
    %cy0 = layout.load %clip, @box::@y0 : !llvm.ptr -> i64
    %cx1 = layout.load %clip, @box::@x1 : !llvm.ptr -> i64
    %cy1 = layout.load %clip, @box::@y1 : !llvm.ptr -> i64
    %ix0 = arith.maxsi %bx0, %cx0 : i64
    %iy0 = arith.maxsi %by0, %cy0 : i64
    %ix1 = arith.minsi %bx1, %cx1 : i64
    %iy1 = arith.minsi %by1, %cy1 : i64
    %r = scf.for %k = %c0 to %n step %c1 iter_args(%hit = %false) -> (i1) : i64 {
      %o = arith.muli %k, %c4 : i64
      %p0 = llvm.getelementptr %rects[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %p3 = llvm.getelementptr %p0[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %x = llvm.load %p0 : !llvm.ptr -> i64
      %y = llvm.load %p1 : !llvm.ptr -> i64
      %w = llvm.load %p2 : !llvm.ptr -> i64
      %h = llvm.load %p3 : !llvm.ptr -> i64
      %xe = arith.addi %x, %w : i64
      %ye = arith.addi %y, %h : i64
      %a0 = arith.cmpi slt, %x, %ix1 : i64
      %a1 = arith.cmpi slt, %y, %iy1 : i64
      %a2 = arith.cmpi sgt, %xe, %ix0 : i64
      %a3 = arith.cmpi sgt, %ye, %iy0 : i64
      %a4 = arith.cmpi slt, %ix0, %ix1 : i64
      %a5 = arith.cmpi slt, %iy0, %iy1 : i64
      %a01 = arith.andi %a0, %a1 : i1
      %a23 = arith.andi %a2, %a3 : i1
      %a45 = arith.andi %a4, %a5 : i1
      %a03 = arith.andi %a01, %a23 : i1
      %m = arith.andi %a03, %a45 : i1
      %h2 = arith.ori %hit, %m : i1
      scf.yield %h2 : i1
    }
    return %r : i1
  }

  // A pass argument: command id and consumer pass (the pass reading the
  // pass chain's result: the tile pass or an effect group's layer pass).
  func.func private @arg(%id: i64, %cons: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %h = arith.shli %cons, %c32 : i64
    %r = arith.ori %h, %id : i64
    return %r : i64
  }
  func.func private @arg_id(%a: i64) -> i64 {
    %m = arith.constant 4294967295 : i64
    %r = arith.andi %a, %m : i64
    return %r : i64
  }
  func.func private @arg_cons(%a: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %r = arith.shrui %a, %c32 : i64
    return %r : i64
  }

  // Declares the passes of the shadows and effect groups the frame needs
  // and the tile pass (id 0) after them.  A top-level (ungrouped) shadow
  // or effect group is needed when its bounds meet the n rectangles at
  // rects (clipped to the @box clip); everything inside a needed group is
  // needed (its layer is rendered whole).  Shadow k: mask, downsample,
  // blur (kinds 1, 2, 3, consecutive ids); effect group: layer and effect
  // (kinds 5, 6, consecutive ids, argument: the pop); each chain feeds its
  // consumer: the tile pass, or the layer pass of the enclosing group.
  // Shadows and effect pops not needed lose their image.  0 or -ENOMEM.
  func.func private @declare(%g: !llvm.ptr, %s: !llvm.ptr, %rects: !llvm.ptr, %nr: i64, %clip: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %neg = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.call @rg_reset(%g) : (!llvm.ptr) -> ()
    %tiles = llvm.call @rg_add(%g, %c4, %c0) : (!llvm.ptr, i64, i64) -> i64
    // The open groups: their layer pass, or -1 when not needed.
    %stack = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %r:2 = scf.for %id = %c0 to %n step %c1 iter_args(%e = %tiles, %depth = %c0) -> (i64, i64) : i64 {
      %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
      %grp = layout.load %c, @scene_cmd::@group : !llvm.ptr -> i64
      %ingrp = arith.cmpi sge, %grp, %c0 : i64
      %hasd = arith.cmpi sgt, %depth, %c0 : i64
      %dm1 = arith.subi %depth, %c1 : i64
      %topi = arith.select %hasd, %dm1, %c0 : i64
      %tp = llvm.getelementptr %stack[%topi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %tl0 = llvm.load %tp : !llvm.ptr -> i64
      %toplayer = arith.select %hasd, %tl0, %neg : i64
      // The consumer of this command's chain and whether it is needed.
      %cons = arith.select %ingrp, %toplayer, %tiles : i64
      %bx0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
      %by0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
      %bx1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
      %by1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
      %isshadow = arith.cmpi eq, %kind, %c8 : i64
      %ispush = arith.cmpi eq, %kind, %c14 : i64
      %ispop = arith.cmpi eq, %kind, %c15 : i64
      %r1:2 = scf.if %isshadow -> (i64, i64) {
        layout.store %z, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
        %hit0 = func.call @meets_any(%rects, %nr, %clip, %bx0, %by0, %bx1, %by1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i1
        %consok = arith.cmpi sge, %cons, %c0 : i64
        %want = arith.select %ingrp, %consok, %hit0 : i1
        %ok = arith.cmpi sge, %e, %c0 : i64
        %hit = arith.andi %want, %ok : i1
        %rr = scf.if %hit -> (i64) {
          %ag = func.call @arg(%id, %cons) : (i64, i64) -> i64
          %m = llvm.call @rg_add(%g, %c1, %ag) : (!llvm.ptr, i64, i64) -> i64
          %d = llvm.call @rg_add(%g, %c2, %ag) : (!llvm.ptr, i64, i64) -> i64
          %b = llvm.call @rg_add(%g, %c3, %ag) : (!llvm.ptr, i64, i64) -> i64
          %md = arith.minsi %m, %d : i64
          %mdb = arith.minsi %md, %b : i64
          %added = arith.cmpi sge, %mdb, %c0 : i64
          %r2 = scf.if %added -> (i64) {
            // The passes' resource uses; ring0-lower-library derives the
            // edges (mask -> downsample -> blur -> consumer: the tiles or
            // the enclosing group).  The shadow's three targets are named
            // by distinct addresses derived from its command.
            %rmask = llvm.getelementptr %c[1] : (!llvm.ptr) -> !llvm.ptr, i8
            %rdown = llvm.getelementptr %c[2] : (!llvm.ptr) -> !llvm.ptr, i8
            %rimg = llvm.getelementptr %c[3] : (!llvm.ptr) -> !llvm.ptr, i8
            %u1 = render.use %g, %m writes %rmask : !llvm.ptr
            %u2 = render.use %g, %d reads %rmask : !llvm.ptr
            %u3 = render.use %g, %d writes %rdown : !llvm.ptr
            %u4 = render.use %g, %b reads %rdown : !llvm.ptr
            %u5 = render.use %g, %b writes %rimg : !llvm.ptr
            %u6 = render.use %g, %cons reads %rimg : !llvm.ptr
            %x12 = arith.minsi %u2, %u4 : i64
            %x234 = arith.minsi %x12, %u6 : i64
            scf.yield %x234 : i64
          } else {
            scf.yield %mdb : i64
          }
          scf.yield %r2 : i64
        } else {
          scf.yield %e : i64
        }
        %ne = arith.minsi %e, %rr : i64
        scf.yield %ne, %depth : i64, i64
      } else {
        %r3:2 = scf.if %ispush -> (i64, i64) {
          // Needed when closed and (inside a needed group, or at the top
          // level with its output meeting the damage).
          %q = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
          %closed = arith.cmpi sge, %q, %c0 : i64
          %qq = arith.select %closed, %q, %id : i64
          %pc = func.call @cmd(%s, %qq) : (!llvm.ptr, i64) -> !llvm.ptr
          %qx0 = layout.load %pc, @scene_cmd::@x0 : !llvm.ptr -> i64
          %qy0 = layout.load %pc, @scene_cmd::@y0 : !llvm.ptr -> i64
          %qx1 = layout.load %pc, @scene_cmd::@x1 : !llvm.ptr -> i64
          %qy1 = layout.load %pc, @scene_cmd::@y1 : !llvm.ptr -> i64
          %hit0 = func.call @meets_any(%rects, %nr, %clip, %qx0, %qy0, %qx1, %qy1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i1
          %consok = arith.cmpi sge, %cons, %c0 : i64
          %want0 = arith.select %ingrp, %consok, %hit0 : i1
          %want1 = arith.andi %want0, %closed : i1
          %ok = arith.cmpi sge, %e, %c0 : i64
          %want = arith.andi %want1, %ok : i1
          %lay:2 = scf.if %want -> (i64, i64) {
            %ag = func.call @arg(%q, %cons) : (i64, i64) -> i64
            %l = llvm.call @rg_add(%g, %c5, %ag) : (!llvm.ptr, i64, i64) -> i64
            %f = llvm.call @rg_add(%g, %c6, %ag) : (!llvm.ptr, i64, i64) -> i64
            %lf = arith.minsi %l, %f : i64
            %added = arith.cmpi sge, %lf, %c0 : i64
            %r4 = scf.if %added -> (i64) {
              %e2 = llvm.call @rg_dep(%g, %l, %f) : (!llvm.ptr, i64, i64) -> i64
              %e3 = llvm.call @rg_dep(%g, %f, %cons) : (!llvm.ptr, i64, i64) -> i64
              %x = arith.minsi %e2, %e3 : i64
              scf.yield %x : i64
            } else {
              scf.yield %lf : i64
            }
            %lid = arith.select %added, %l, %neg : i64
            scf.yield %r4, %lid : i64, i64
          } else {
            scf.yield %e, %neg : i64, i64
          }
          %ne = arith.minsi %e, %lay#0 : i64
          // Push the group (8 levels at most: the scene's nesting).
          %room = arith.cmpi slt, %depth, %c8 : i64
          %d1 = arith.addi %depth, %c1 : i64
          scf.if %room {
            %sp = llvm.getelementptr %stack[%depth] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %lay#1, %sp : i64, !llvm.ptr
          }
          %nd = arith.select %room, %d1, %depth : i64
          scf.yield %ne, %nd : i64, i64
        } else {
          scf.if %ispop {
            layout.store %z, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
          }
          %nd = arith.select %ispop, %dm1, %depth : i64
          %nd2 = arith.maxsi %nd, %c0 : i64
          scf.yield %e, %nd2 : i64, i64
        }
        scf.yield %r3#0, %r3#1 : i64, i64
      }
      scf.yield %r1#0, %r1#1 : i64, i64
    }
    %bad = arith.cmpi slt, %r#0, %c0 : i64
    %ret = arith.select %bad, %r#0, %c0 : i64
    return %ret : i64
  }

  // Scratch request of size bytes (at least 64) live from schedule
  // position a to b: its handle, or < 0.
  func.func private @req(%a: !llvm.ptr, %size: i64, %first: i64, %last: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %sz = arith.maxsi %size, %c64 : i64
    %h = llvm.call @sa_request(%a, %sz, %first, %last) : (!llvm.ptr, i64, i64, i64) -> i64
    return %h : i64
  }

  // Requests the targets of every declared pass chain in the arena by
  // the scheduled positions, recording each chain's first handle in the
  // pool's pass table (at its first pass).  A shadow's 4 handles are its
  // mask (mask to downsample), half level (downsample), result
  // (downsample to its consumer; a @scene_image header before the pixels)
  // and blur scratch (blur).  An effect group's 5 are its layer (an
  // image: layer to effect, or to the consumer when the layer is the
  // result), blur scratch, the shadow's blurred copy and alpha mask
  // (effect) and the shadow's output image (effect to consumer).  Returns
  // 0 or -ENOMEM.
  func.func private @targets(%pool: !llvm.ptr, %g: !llvm.ptr, %a: !llvm.ptr, %s: !llvm.ptr, %npass: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hdr = layout.size @scene_image
    llvm.call @sa_reset(%a) : (!llvm.ptr) -> ()
    %cap = layout.load %pool, @render_pool::@pass_cap : !llvm.ptr -> i64
    %small = arith.cmpi slt, %cap, %npass : i64
    %tabok = scf.if %small -> (i1) {
      %old = layout.load %pool, @render_pool::@pass_tab : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%old) : (!llvm.ptr) -> ()
      %dbl = arith.muli %npass, %c2 : i64
      %bytes = arith.muli %dbl, %c8 : i64
      %t = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
      %nc = arith.select %nt, %c0, %dbl : i64
      layout.store %t, %pool, @render_pool::@pass_tab : !llvm.ptr, !llvm.ptr
      layout.store %nc, %pool, @render_pool::@pass_cap : i64, !llvm.ptr
      %ok = arith.xori %nt, %small : i1
      scf.yield %ok : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    cf.cond_br %tabok, ^req, ^nomem
  ^nomem:
    return %enomem : i64
  ^req:
    %tab = layout.load %pool, @render_pool::@pass_tab : !llvm.ptr -> !llvm.ptr
    %bx = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ob = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %err = scf.for %p = %c1 to %npass step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %kind = llvm.call @rg_kind(%g, %p) : (!llvm.ptr, i64) -> i64
      %ag = llvm.call @rg_arg(%g, %p) : (!llvm.ptr, i64) -> i64
      %id = func.call @arg_id(%ag) : (i64) -> i64
      %cons = func.call @arg_cons(%ag) : (i64) -> i64
      %pc = llvm.call @rg_pos(%g, %cons) : (!llvm.ptr, i64) -> i64
      %isshadow = arith.cmpi eq, %kind, %c1 : i64
      %isgroup = arith.cmpi eq, %kind, %c5 : i64
      %e1 = scf.if %isshadow -> (i64) {
        %p1 = arith.addi %p, %c1 : i64
        %p2 = arith.addi %p, %c2 : i64
        %pm = llvm.call @rg_pos(%g, %p) : (!llvm.ptr, i64) -> i64
        %pd = llvm.call @rg_pos(%g, %p1) : (!llvm.ptr, i64) -> i64
        %pb = llvm.call @rg_pos(%g, %p2) : (!llvm.ptr, i64) -> i64
        %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
        %w, %h = func.call @extent(%c) : (!llvm.ptr) -> (i64, i64)
        %full0 = arith.muli %w, %h : i64
        %full = arith.muli %full0, %c4 : i64
        %half = arith.divui %full, %c4 : i64
        %quarter = arith.divui %full, %c16 : i64
        %res = arith.addi %quarter, %hdr : i64
        %h0 = func.call @req(%a, %full, %pm, %pd) : (!llvm.ptr, i64, i64, i64) -> i64
        %h1 = func.call @req(%a, %half, %pd, %pd) : (!llvm.ptr, i64, i64, i64) -> i64
        %h2 = func.call @req(%a, %res, %pd, %pc) : (!llvm.ptr, i64, i64, i64) -> i64
        %h3 = func.call @req(%a, %quarter, %pb, %pb) : (!llvm.ptr, i64, i64, i64) -> i64
        %tp = llvm.getelementptr %tab[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %h0, %tp : i64, !llvm.ptr
        %m0 = arith.minsi %h0, %h1 : i64
        %m1 = arith.minsi %h2, %h3 : i64
        %m = arith.minsi %m0, %m1 : i64
        %bad = arith.cmpi slt, %m, %c0 : i64
        %eo = arith.select %bad, %m, %e : i64
        scf.yield %eo : i64
      } else {
        %e2 = scf.if %isgroup -> (i64) {
          %p1 = arith.addi %p, %c1 : i64
          %pl = llvm.call @rg_pos(%g, %p) : (!llvm.ptr, i64) -> i64
          %pf = llvm.call @rg_pos(%g, %p1) : (!llvm.ptr, i64) -> i64
          llvm.call @scene_effect_box(%s, %id, %bx, %ob) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
          %fk = llvm.call @scene_layer_box(%s, %id, %bx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %w, %h = func.call @box_size(%bx) : (!llvm.ptr) -> (i64, i64)
          %ow, %oh = func.call @box_size(%ob) : (!llvm.ptr) -> (i64, i64)
          %px = arith.muli %w, %h : i64
          %bytes = arith.muli %px, %c4 : i64
          %limg = arith.addi %bytes, %hdr : i64
          %opx = arith.muli %ow, %oh : i64
          %obytes0 = arith.muli %opx, %c4 : i64
          %oimg = arith.addi %obytes0, %hdr : i64
          %shadowk = layout.constant @SCENE_FX_SHADOW
          %blurk = layout.constant @SCENE_FX_BLUR
          %issh = arith.cmpi eq, %fk, %shadowk : i64
          %isbl = arith.cmpi eq, %fk, %blurk : i64
          // The layer is the result unless it casts a shadow.
          %lend = arith.select %issh, %pf, %pc : i64
          %c64 = arith.constant 64 : i64
          %blurs = arith.ori %issh, %isbl : i1
          %tmpb = arith.select %blurs, %bytes, %c64 : i64
          %cpb = arith.select %issh, %bytes, %c64 : i64
          %mkb = arith.select %issh, %px, %c64 : i64
          %outb = arith.select %issh, %oimg, %c64 : i64
          %h0 = func.call @req(%a, %limg, %pl, %lend) : (!llvm.ptr, i64, i64, i64) -> i64
          %h1 = func.call @req(%a, %tmpb, %pf, %pf) : (!llvm.ptr, i64, i64, i64) -> i64
          %h2 = func.call @req(%a, %cpb, %pf, %pf) : (!llvm.ptr, i64, i64, i64) -> i64
          %h3 = func.call @req(%a, %mkb, %pf, %pf) : (!llvm.ptr, i64, i64, i64) -> i64
          %h4 = func.call @req(%a, %outb, %pf, %pc) : (!llvm.ptr, i64, i64, i64) -> i64
          %tp = llvm.getelementptr %tab[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %h0, %tp : i64, !llvm.ptr
          %m0 = arith.minsi %h0, %h1 : i64
          %m1 = arith.minsi %h2, %h3 : i64
          %m2 = arith.minsi %m0, %m1 : i64
          %m = arith.minsi %m2, %h4 : i64
          %bad = arith.cmpi slt, %m, %c0 : i64
          %eo = arith.select %bad, %m, %e : i64
          scf.yield %eo : i64
        } else {
          scf.yield %e : i64
        }
        scf.yield %e2 : i64
      }
      scf.yield %e1 : i64
    }
    %ok = arith.cmpi eq, %err, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %t = llvm.call @sa_commit(%a) : (!llvm.ptr) -> i64
      %tb = arith.cmpi slt, %t, %c0 : i64
      %tr = arith.select %tb, %t, %c0 : i64
      scf.yield %tr : i64
    } else {
      scf.yield %err : i64
    }
    return %r : i64
  }

  func.func private @box_size(%b: !llvm.ptr) -> (i64, i64) {
    %x0 = layout.load %b, @box::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %b, @box::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %b, @box::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %b, @box::@y1 : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    return %w, %h : i64, i64
  }

  // Clears / copies n bytes as 256 KiB chunks in parallel (memory-bound
  // passes over full-size targets: the chunks spread over the CPUs'
  // load and store bandwidth).
  func.func private @par_clear(%d: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %z8 = arith.constant 0 : i8
    %ck = arith.constant 262144 : i64
    %ckm = arith.constant 262143 : i64
    %n1 = arith.addi %n, %ckm : i64
    %nc = arith.divui %n1, %ck : i64
    work.parallel_for %c0 to %nc {
    ^bb0(%k: i64):
      %o = arith.muli %k, %ck : i64
      %e0 = arith.addi %o, %ck : i64
      %e = arith.minsi %e0, %n : i64
      %len = arith.subi %e, %o : i64
      %p = llvm.getelementptr %d[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @memset(%p, %z8, %len) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      work.parallel_yield
    }
    return
  }
  func.func private @par_copy(%d: !llvm.ptr, %src: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %ck = arith.constant 262144 : i64
    %ckm = arith.constant 262143 : i64
    %n1 = arith.addi %n, %ckm : i64
    %nc = arith.divui %n1, %ck : i64
    work.parallel_for %c0 to %nc {
    ^bb0(%k: i64):
      %o = arith.muli %k, %ck : i64
      %e0 = arith.addi %o, %ck : i64
      %e = arith.minsi %e0, %n : i64
      %len = arith.subi %e, %o : i64
      %p = llvm.getelementptr %d[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @memcpy(%p, %q, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      work.parallel_yield
    }
    return
  }

  // An image header (refs 0) for w x h ARGB pixels following it.
  func.func private @image_hdr(%img: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    layout.store %c0, %img, @scene_image::@refs : i64, !llvm.ptr
    layout.store %w, %img, @scene_image::@width : i64, !llvm.ptr
    layout.store %h, %img, @scene_image::@height : i64, !llvm.ptr
    layout.store %c0, %img, @scene_image::@opaque : i64, !llvm.ptr
    %fmt = layout.constant @SCENE_IMAGE_ARGB
    layout.store %fmt, %img, @scene_image::@format : i64, !llvm.ptr
    layout.store %z, %img, @scene_image::@argb : !llvm.ptr, !llvm.ptr
    return
  }

  // Layer pass of effect pop q: its content rendered over the transparent
  // layer box into the image at img (render/scene.mlir render_group): a
  // canvas whose pixel origin is moved so that scene coordinates address
  // the layer.
  func.func private @render_layer(%s: !llvm.ptr, %q: i64, %img: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %hdr = layout.size @scene_image
    %bx = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %k = llvm.call @scene_layer_box(%s, %q, %bx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %x0 = layout.load %bx, @box::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %bx, @box::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %bx, @box::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %bx, @box::@y1 : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    func.call @image_hdr(%img, %w, %h) : (!llvm.ptr, i64, i64) -> ()
    %px = llvm.getelementptr %img[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %stride = arith.muli %w, %c4 : i64
    %bytes = arith.muli %stride, %h : i64
    func.call @par_clear(%px, %bytes) : (!llvm.ptr, i64) -> ()
    %some = arith.cmpi sgt, %bytes, %c4 : i64
    scf.if %some {
      %cvsz = layout.size @canvas
      %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      // Pixel (x, y) of the scene is at px + (y - y0) stride + (x - x0) 4.
      %oy = arith.muli %y0, %stride : i64
      %ox = arith.muli %x0, %c4 : i64
      %o = arith.addi %oy, %ox : i64
      %c0 = arith.constant 0 : i64
      %no = arith.subi %c0, %o : i64
      %origin = llvm.getelementptr %px[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @canvas_init(%cv, %origin, %x1, %y1, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      layout.store %x0, %cv, @canvas::@clip_x0 : i64, !llvm.ptr
      layout.store %y0, %cv, @canvas::@clip_y0 : i64, !llvm.ptr
      llvm.call @render_group(%s, %cv, %q, %x0, %y0, %x1, %y1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    return
  }

  // Rows [y0, y1) of a drop shadow's output (ow x oh at opx): the mask
  // tinted with color at (sx, sy), then the w x h layer at (lxo, lyo).
  func.func private @effect_band(%opx: !llvm.ptr, %ow: i64, %oh: i64, %ostride: i64, %y0: i64, %y1: i64, %mask: !llvm.ptr, %lpx: !llvm.ptr, %w: i64, %h: i64, %sx: i64, %sy: i64, %lxo: i64, %lyo: i64, %color: i64) {
    %c255 = arith.constant 255 : i64
    %cvsz = layout.size @canvas
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %opx, %ow, %oh, %ostride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    layout.store %y0, %cv, @canvas::@clip_y0 : i64, !llvm.ptr
    layout.store %y1, %cv, @canvas::@clip_y1 : i64, !llvm.ptr
    llvm.call @canvas_fill_mask(%cv, %mask, %w, %w, %h, %sx, %sy, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    llvm.call @canvas_draw_image(%cv, %lpx, %w, %h, %lxo, %lyo, %w, %h, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  // Effect pass of effect pop q over its layer image limg: opacity keeps
  // the layer (the pop draws it at its opacity), blur blurs it in place
  // (three box passes of radius r: the shadows' almost-Gaussian), a drop
  // shadow blurs a copy, tints its alpha with the shadow colour at the
  // offset in the output image and draws the layer over it.  The result
  // becomes the pop's aux image for this frame.
  func.func private @render_effect(%s: !llvm.ptr, %q: i64, %limg: !llvm.ptr, %tmp: !llvm.ptr, %cp: !llvm.ptr, %mask: !llvm.ptr, %oimg: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %z8 = arith.constant 0 : i8
    %hdr = layout.size @scene_image
    %fx = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    llvm.call @scene_effect(%s, %q, %fx) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %kind = llvm.load %fx : !llvm.ptr -> i64
    %f1 = llvm.getelementptr %fx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %f4 = llvm.getelementptr %fx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %r = llvm.load %f1 : !llvm.ptr -> i64
    %color = llvm.load %f4 : !llvm.ptr -> i64
    %w = layout.load %limg, @scene_image::@width : !llvm.ptr -> i64
    %h = layout.load %limg, @scene_image::@height : !llvm.ptr -> i64
    %lpx = llvm.getelementptr %limg[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = arith.muli %w, %h : i64
    %bytes = arith.muli %n, %c4 : i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %c = func.call @cmd(%s, %q) : (!llvm.ptr, i64) -> !llvm.ptr
    %blurk = layout.constant @SCENE_FX_BLUR
    %shadowk = layout.constant @SCENE_FX_SHADOW
    %isbl = arith.cmpi eq, %kind, %blurk : i64
    %issh = arith.cmpi eq, %kind, %shadowk : i64
    %bl = arith.andi %isbl, %some : i1
    scf.if %bl {
      %rb = llvm.call @boxblur_argb(%lpx, %tmp, %w, %h, %r, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    }
    scf.if %issh {
      %bx = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      %ob = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      llvm.call @scene_effect_box(%s, %q, %bx, %ob) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
      %ow, %oh = func.call @box_size(%ob) : (!llvm.ptr) -> (i64, i64)
      func.call @image_hdr(%oimg, %ow, %oh) : (!llvm.ptr, i64, i64) -> ()
      %opx = llvm.getelementptr %oimg[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ostride = arith.muli %ow, %c4 : i64
      %obytes = arith.muli %ostride, %oh : i64
      func.call @par_clear(%opx, %obytes) : (!llvm.ptr, i64) -> ()
      scf.if %some {
        func.call @par_copy(%cp, %lpx, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %rb = llvm.call @boxblur_argb(%cp, %tmp, %w, %h, %r, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
        // The blurred alpha as an 8-bit mask, 64 Ki pixels per iteration.
        %ck = arith.constant 65536 : i64
        %ckm = arith.constant 65535 : i64
        %nck0 = arith.addi %n, %ckm : i64
        %nck = arith.divui %nck0, %ck : i64
        work.parallel_for %c0 to %nck {
        ^bb0(%k: i64):
          %i0 = arith.muli %k, %ck : i64
          %ie = arith.addi %i0, %ck : i64
          %i1 = arith.minsi %ie, %n : i64
          scf.for %i = %i0 to %i1 step %c1 : i64 {
            %pp = llvm.getelementptr %cp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %v = llvm.load %pp : !llvm.ptr -> i32
            %v64 = arith.extui %v : i32 to i64
            %a = arith.shrui %v64, %c24 : i64
            %a8 = arith.trunci %a : i64 to i8
            %mp = llvm.getelementptr %mask[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            llvm.store %a8, %mp : i8, !llvm.ptr
          }
          work.parallel_yield
        }
        %lx = layout.load %bx, @box::@x0 : !llvm.ptr -> i64
        %ly = layout.load %bx, @box::@y0 : !llvm.ptr -> i64
        %ox = layout.load %ob, @box::@x0 : !llvm.ptr -> i64
        %oy = layout.load %ob, @box::@y0 : !llvm.ptr -> i64
        %f2 = llvm.getelementptr %fx[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %f3 = llvm.getelementptr %fx[3] : (!llvm.ptr) -> !llvm.ptr, i64
        %dx = llvm.load %f2 : !llvm.ptr -> i64
        %dy = llvm.load %f3 : !llvm.ptr -> i64
        %lxo = arith.subi %lx, %ox : i64
        %lyo = arith.subi %ly, %oy : i64
        %sx = arith.addi %lxo, %dx : i64
        %sy = arith.addi %lyo, %dy : i64
        // The tinted shadow, then the layer over it, as 64-row bands of
        // the output in parallel (each through a canvas clipped to it).
        %c63 = arith.constant 63 : i64
        %c64 = arith.constant 64 : i64
        %oh63 = arith.addi %oh, %c63 : i64
        %nb = arith.divui %oh63, %c64 : i64
        work.parallel_for %c0 to %nb {
        ^bb0(%k: i64):
          %y0 = arith.muli %k, %c64 : i64
          %ye = arith.addi %y0, %c64 : i64
          %y1 = arith.minsi %ye, %oh : i64
          func.call @effect_band(%opx, %ow, %oh, %ostride, %y0, %y1, %mask, %lpx, %w, %h, %sx, %sy, %lxo, %lyo, %color) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
          work.parallel_yield
        }
      }
    }
    %res = arith.select %issh, %oimg, %limg : !llvm.ptr
    layout.store %res, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
    return
  }

  // Runs effect pass p (kind 5 layer, 6 effect) of the group chain whose
  // first pass is p0 = p (layer) or p - 1 (effect).
  func.func private @group_pass(%pool: !llvm.ptr, %g: !llvm.ptr, %a: !llvm.ptr, %s: !llvm.ptr, %p: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %kind = llvm.call @rg_kind(%g, %p) : (!llvm.ptr, i64) -> i64
    %ag = llvm.call @rg_arg(%g, %p) : (!llvm.ptr, i64) -> i64
    %q = func.call @arg_id(%ag) : (i64) -> i64
    %islayer = arith.cmpi eq, %kind, %c5 : i64
    %pm = arith.subi %p, %c1 : i64
    %p0 = arith.select %islayer, %p, %pm : i64
    %tab = layout.load %pool, @render_pool::@pass_tab : !llvm.ptr -> !llvm.ptr
    %tp = llvm.getelementptr %tab[%p0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %h0 = llvm.load %tp : !llvm.ptr -> i64
    %h1 = arith.addi %h0, %c1 : i64
    %h2 = arith.addi %h0, %c2 : i64
    %h3 = arith.addi %h0, %c3 : i64
    %h4 = arith.addi %h0, %c4 : i64
    %limg = llvm.call @sa_ptr(%a, %h0) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.if %islayer {
      func.call @render_layer(%s, %q, %limg) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    } else {
      %tmp = llvm.call @sa_ptr(%a, %h1) : (!llvm.ptr, i64) -> !llvm.ptr
      %cp = llvm.call @sa_ptr(%a, %h2) : (!llvm.ptr, i64) -> !llvm.ptr
      %mk = llvm.call @sa_ptr(%a, %h3) : (!llvm.ptr, i64) -> !llvm.ptr
      %out = llvm.call @sa_ptr(%a, %h4) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @render_effect(%s, %q, %limg, %tmp, %cp, %mk, %out) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // The three steps of a shadow (header): w x h is its bounds' size.
  // mask: the rounded rect at its place in the transparent full-size
  // target, as 64-row bands in parallel (each band cleared and filled
  // through a canvas clipped to it: every pixel's coverage is its own, so
  // the bands together equal one fill).
  func.func private @shadow_mask(%c: !llvm.ptr, %mask: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %h63 = arith.addi %h, %c63 : i64
    %nb = arith.divui %h63, %c64 : i64
    work.parallel_for %c0 to %nb {
    ^bb0(%k: i64):
      %y0 = arith.muli %k, %c64 : i64
      %ye = arith.addi %y0, %c64 : i64
      %y1 = arith.minsi %ye, %h : i64
      func.call @shadow_mask_band(%c, %mask, %w, %h, %y0, %y1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
      work.parallel_yield
    }
    return
  }
  func.func private @shadow_mask_band(%c: !llvm.ptr, %mask: !llvm.ptr, %w: i64, %h: i64, %by0: i64, %by1: i64) {
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %stride = arith.muli %w, %c4 : i64
    %rows = arith.subi %by1, %by0 : i64
    %bytes = arith.muli %stride, %rows : i64
    %off = arith.muli %by0, %stride : i64
    %bp = llvm.getelementptr %mask[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %zs = llvm.call @memset(%bp, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %cv_sz = layout.size @canvas
    %cv = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %mask, %w, %h, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    layout.store %by0, %cv, @canvas::@clip_y0 : i64, !llvm.ptr
    layout.store %by1, %cv, @canvas::@clip_y1 : i64, !llvm.ptr
    %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
    %sx = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %sy = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %sw = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %sh = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    %rad = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %color = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %lx = arith.subi %sx, %x0 : i64
    %ly = arith.subi %sy, %y0 : i64
    llvm.call @canvas_fill_round_rect(%cv, %lx, %ly, %sw, %sh, %rad, %color) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    return
  }
  // downsample: two 2 x 2 box levels into the quarter image img (a
  // @scene_image header, refs 0, then the pixels).
  func.func private @shadow_down(%mask: !llvm.ptr, %half: !llvm.ptr, %img: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %hdr = layout.size @scene_image
    %px = llvm.getelementptr %img[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w2 = arith.divui %w, %c2 : i64
    %h2 = arith.divui %h, %c2 : i64
    %w4 = arith.divui %w, %c4 : i64
    %h4 = arith.divui %h, %c4 : i64
    %r1 = llvm.call @tex_mipmap(%mask, %half, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r2 = llvm.call @tex_mipmap(%half, %px, %w2, %h2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    layout.store %c0, %img, @scene_image::@refs : i64, !llvm.ptr
    layout.store %w4, %img, @scene_image::@width : i64, !llvm.ptr
    layout.store %h4, %img, @scene_image::@height : i64, !llvm.ptr
    layout.store %c0, %img, @scene_image::@opaque : i64, !llvm.ptr
    %fmt = layout.constant @SCENE_IMAGE_ARGB
    layout.store %fmt, %img, @scene_image::@format : i64, !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    layout.store %z, %img, @scene_image::@argb : !llvm.ptr, !llvm.ptr
    return
  }
  // blur: three box passes of the command's radius over img's pixels
  // (tmp: quarter-size scratch).
  func.func private @shadow_blur(%c: !llvm.ptr, %img: !llvm.ptr, %tmp: !llvm.ptr, %w: i64, %h: i64) {
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %hdr = layout.size @scene_image
    %px = llvm.getelementptr %img[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w4 = arith.divui %w, %c4 : i64
    %h4 = arith.divui %h, %c4 : i64
    %r = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
    %rb = llvm.call @boxblur_argb(%px, %tmp, %w4, %h4, %r, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    return
  }

  // Runs shadow pass p (kind 1 mask, 2 downsample, 3 blur).
  func.func private @shadow_pass(%pool: !llvm.ptr, %g: !llvm.ptr, %a: !llvm.ptr, %s: !llvm.ptr, %p: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %kind = llvm.call @rg_kind(%g, %p) : (!llvm.ptr, i64) -> i64
    %ag = llvm.call @rg_arg(%g, %p) : (!llvm.ptr, i64) -> i64
    %id = func.call @arg_id(%ag) : (i64) -> i64
    %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %w, %h = func.call @extent(%c) : (!llvm.ptr) -> (i64, i64)
    // The chain's first pass (the mask) holds its first handle.
    %km1 = arith.subi %kind, %c1 : i64
    %pfirst = arith.subi %p, %km1 : i64
    %tab = layout.load %pool, @render_pool::@pass_tab : !llvm.ptr -> !llvm.ptr
    %tp = llvm.getelementptr %tab[%pfirst] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %hb = llvm.load %tp : !llvm.ptr -> i64
    %hb1 = arith.addi %hb, %c1 : i64
    %hb2 = arith.addi %hb, %c2 : i64
    %hb3 = arith.addi %hb, %c3 : i64
    %mask = llvm.call @sa_ptr(%a, %hb) : (!llvm.ptr, i64) -> !llvm.ptr
    %half = llvm.call @sa_ptr(%a, %hb1) : (!llvm.ptr, i64) -> !llvm.ptr
    %img = llvm.call @sa_ptr(%a, %hb2) : (!llvm.ptr, i64) -> !llvm.ptr
    %tmp = llvm.call @sa_ptr(%a, %hb3) : (!llvm.ptr, i64) -> !llvm.ptr
    cf.switch %kind : i64, [
      default: ^done,
      1: ^mask,
      2: ^down,
      3: ^blur
    ]
  ^mask:
    func.call @shadow_mask(%c, %mask, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    cf.br ^done
  ^down:
    func.call @shadow_down(%mask, %half, %img, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    cf.br ^done
  ^blur:
    func.call @shadow_blur(%c, %img, %tmp, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    layout.store %img, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
    cf.br ^done
  ^done:
    return
  }

  // The blurred quarter-resolution image of shadow command c, built by the
  // same three steps into heap buffers: a @scene_image with one reference
  // (scene_image_release frees it), or null when out of memory.
  func.func @render_shadow_image(%c: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hdr = layout.size @scene_image
    %w, %h = func.call @extent(%c) : (!llvm.ptr) -> (i64, i64)
    %full0 = arith.muli %w, %h : i64
    %full = arith.muli %full0, %c4 : i64
    %half = arith.divui %full, %c4 : i64
    %quarter = arith.divui %full, %c16 : i64
    %res = arith.addi %quarter, %hdr : i64
    %m = llvm.call @alloc(%full) : (i64) -> !llvm.ptr
    %hb = llvm.call @alloc(%half) : (i64) -> !llvm.ptr
    %img = llvm.call @alloc(%res) : (i64) -> !llvm.ptr
    %tmp = llvm.call @alloc(%quarter) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %m, %z : !llvm.ptr
    %n1 = llvm.icmp "eq" %hb, %z : !llvm.ptr
    %n2 = llvm.icmp "eq" %img, %z : !llvm.ptr
    %n3 = llvm.icmp "eq" %tmp, %z : !llvm.ptr
    %a = arith.ori %n0, %n1 : i1
    %b = arith.ori %n2, %n3 : i1
    %bad = arith.ori %a, %b : i1
    %r = scf.if %bad -> (!llvm.ptr) {
      llvm.call @free(%img) : (!llvm.ptr) -> ()
      scf.yield %z : !llvm.ptr
    } else {
      func.call @shadow_mask(%c, %m, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      func.call @shadow_down(%m, %hb, %img, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      func.call @shadow_blur(%c, %img, %tmp, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      layout.store %c1, %img, @scene_image::@refs : i64, !llvm.ptr
      scf.yield %img : !llvm.ptr
    }
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%hb) : (!llvm.ptr) -> ()
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    return %r : !llvm.ptr
  }

  // The tile pass over the active tiles (template canvas tmpl):
  // stealable tile ranges.
  func.func private @tile_pass(%s: !llvm.ptr, %tmpl: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %bins = llvm.call @scene_bins(%s) : (!llvm.ptr) -> !llvm.ptr
    %active = llvm.call @tilebin_active(%bins) : (!llvm.ptr) -> i64
    %cols = llvm.call @tilebin_cols(%bins) : (!llvm.ptr) -> i64
    work.parallel_for %c0 to %active {
    ^bb0(%i: i64):
      func.call @tile_one(%s, %tmpl, %bins, %cols, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      work.parallel_yield
    }
    return %active : i64
  }

  // The segment pass: every path command whose bounds meet the active
  // tiles' bounding box, or that lies in an effect group, binned into
  // the scene's tile bins (render/tilebin.mlir tilebin_seg_paths: one
  // path per stealable iteration).  A path that does not fit the shared
  // arrays this frame stays unbinned (drawn from all its segments); 0 or
  // -ENOMEM.
  func.func private @seg_pass(%pool: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enospc = arith.constant -28 : i64
    %bins = llvm.call @scene_bins(%s) : (!llvm.ptr) -> !llvm.ptr
    %sg = layout.load %pool, @render_pool::@segs : !llvm.ptr -> !llvm.ptr
    %ax0 = layout.load %bins, @tilebin::@ax0 : !llvm.ptr -> i64
    %ay0 = layout.load %bins, @tilebin::@ay0 : !llvm.ptr -> i64
    %ax1 = layout.load %bins, @tilebin::@ax1 : !llvm.ptr -> i64
    %ay1 = layout.load %bins, @tilebin::@ay1 : !llvm.ptr -> i64
    %r = llvm.call @tilebin_seg_paths(%bins, %sg, %s, %ax0, %ay0, %ax1, %ay1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %full = arith.cmpi eq, %r, %enospc : i64
    %e = arith.select %full, %c0, %r : i64
    return %e : i64
  }

  // Runs the pass at position i of the schedule.
  func.func private @run_pass(%pool: !llvm.ptr, %g: !llvm.ptr, %a: !llvm.ptr, %s: !llvm.ptr, %tmpl: !llvm.ptr, %i: i64) {
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %p = llvm.call @rg_at(%g, %i) : (!llvm.ptr, i64) -> i64
    %kind = llvm.call @rg_kind(%g, %p) : (!llvm.ptr, i64) -> i64
    %istile = arith.cmpi eq, %kind, %c4 : i64
    %isgroup = arith.cmpi sge, %kind, %c5 : i64
    scf.if %istile {
      %n = func.call @tile_pass(%s, %tmpl) : (!llvm.ptr, !llvm.ptr) -> i64
    } else {
      scf.if %isgroup {
        func.call @group_pass(%pool, %g, %a, %s, %p) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        func.call @shadow_pass(%pool, %g, %a, %s, %p) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func @render_frame(%pool: !llvm.ptr, %s: !llvm.ptr, %c: !llvm.ptr, %rects: !llvm.ptr, %nr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cvsz = layout.size @canvas
    %tmpl_sz = layout.size @canvas
    %tmpl = llvm.alloca %tmpl_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cp = llvm.call @memcpy(%tmpl, %c, %cvsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // The canvas clip's four words are a @box.
    %clip = layout.addr %c, @canvas::@clip_x0 : !llvm.ptr
    %rb = llvm.call @scene_bin(%s, %rects, %nr, %clip) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %bok = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %bok, ^active, ^fail(%rb : i64)
  ^active:
    %bins = llvm.call @scene_bins(%s) : (!llvm.ptr) -> !llvm.ptr
    %na = llvm.call @tilebin_active(%bins) : (!llvm.ptr) -> i64
    %some = arith.cmpi sgt, %na, %c0 : i64
    cf.cond_br %some, ^segs, ^empty
  ^segs:
    %rs = func.call @seg_pass(%pool, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %sgok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sgok, ^graph, ^fail(%rs : i64)
  ^graph:
    %g = layout.load %pool, @render_pool::@graph : !llvm.ptr -> !llvm.ptr
    %a = layout.load %pool, @render_pool::@arena : !llvm.ptr -> !llvm.ptr
    %rd = func.call @declare(%g, %s, %rects, %nr, %clip) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %dok = arith.cmpi eq, %rd, %c0 : i64
    cf.cond_br %dok, ^schedule, ^fail(%rd : i64)
  ^schedule:
    %np = llvm.call @rg_schedule(%g) : (!llvm.ptr) -> i64
    %sok = arith.cmpi sge, %np, %c0 : i64
    cf.cond_br %sok, ^targets, ^fail(%np : i64)
  ^targets:
    %rt = func.call @targets(%pool, %g, %a, %s, %np) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %tok = arith.cmpi eq, %rt, %c0 : i64
    cf.cond_br %tok, ^run, ^fail(%rt : i64)
  ^run:
    // Level by level; a level's passes are independent (one shadow or
    // group chain step each, or the tile pass) and run concurrently.
    %nl = llvm.call @rg_levels(%g) : (!llvm.ptr) -> i64
    scf.for %l = %c0 to %nl step %c1 : i64 {
      %first = llvm.call @rg_level_start(%g, %l) : (!llvm.ptr, i64) -> i64
      %l1 = arith.addi %l, %c1 : i64
      %end = llvm.call @rg_level_start(%g, %l1) : (!llvm.ptr, i64) -> i64
      work.parallel_for %first to %end grain %c1 {
      ^bb0(%i: i64):
        func.call @run_pass(%pool, %g, %a, %s, %tmpl, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        work.parallel_yield
      }
    }
    %tiles = llvm.call @tilebin_active(%bins) : (!llvm.ptr) -> i64
    return %tiles : i64
  ^fail(%e: i64):
    return %e : i64
  ^empty:
    return %c0 : i64
  }
}
