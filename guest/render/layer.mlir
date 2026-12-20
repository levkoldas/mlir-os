// Layer command blocks: how the compositor (render/compositor.mlir) draws
// one layer, a producer surface with its decoration, as LAYER_BLOCK
// consecutive commands of the display scene (render/scene.mlir), made
// once and then only edited, so restacking or reassigning a block edits
// its commands in place.  In draw order (LAYER_B_*):
//   0 shadow     the style's SHADOW_* kind (docs/DESIGN.md Shadow Vocabulary):
//                the layer's rounded rect offset by TH_SHADOW_<kind>_DY
//                logical pixels down, blurred by the token's box radius
//                (scaled: below), TH_SHADOW_<kind> colour; empty for
//                SHADOW_NONE
//   1 clip push  the layer's rect (kind 1) or rounded rect of the style's
//                radius (kind 2), clamped to half the shorter side as the
//                fill clamps it
//   2 frost      MATERIAL_FROST: the frost image (display size, an exact
//                copy: render/frost.mlir) over the whole display, cut to
//                the clip; nothing otherwise
//   3 highlight  MATERIAL_FROST: a 1-pixel TH_HAIRLINE rect along the
//                layer's top edge (inside the clip: the corners cut it)
//   4 image      the surface's image at the placement (bilinear when the
//                placement is not the buffer's size: render/scene.mlir
//                image commands), its alpha the layer's opacity
//   5 clip pop
//   6..9  border strips top, bottom, left, right: border_w wide inside
//                the edge, between the corner pieces
//   10..13 corner pieces top-left, top-right, bottom-left, bottom-right:
//                path commands of the quarter ring between the outer
//                radius R and the inner radius max(R - border_w, 0)
//                (CSS Backgrounds 3 §5.2: the padding edge's radius is
//                the border edge's minus the border width), quarter
//                circles as one cubic each (control distance 0.5522847 r)
// The border is straight strips plus corner pieces, never one shape over
// the whole layer (docs/DESIGN.md Constant Border Rule): a colour change
// damages only the strips' and corners' own bounds, i.e. two border-wide
// bands and four c x c corner boxes (c = max(R, border_w)) per side pair.
// Every colour is premultiplied and scaled by the layer's opacity (each
// channel round(c a / 255)), so a fading layer fades its decoration with
// it without an offscreen group: no extra pass per frame.  The shadow's
// offset is the token times the display scale; its blur radius is the
// box radius r in 1..10 whose variance 3 r (r + 1) is nearest scale^2
// times the token's (render/frame.mlir: sigma = 4 sqrt(3 r (r + 1))).
//
//   layer_block_add(s, blk) -> 0 | -ENOSPC | -ENOMEM | -EINVAL: appends a
//       block of empty commands to scene s (no group may be open) and
//       sets up blk (@layer_block)
//   layer_block_set(s, blk, look) -> 0 | -ENOMEM: edits the block to draw
//       look (@layer_look; null: nothing).  Unchanged commands are left
//       alone (render/scene.mlir edits to the same values damage
//       nothing); the corner paths are made again only when the
//       geometry changed.  The caller keeps blk->img in step when it
//       swaps the image command's image itself (surface latches)
//   layer_shadow_blur(r, scale) -> the scaled blur radius (above)
// O(LAYER_BLOCK) scene edits per call, plus four 9-element paths
// flattened when the geometry changes; no state besides blk.
module {
  llvm.func @scene_add_shadow(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_path(!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
  llvm.func @scene_push_clip(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_pop_clip(!llvm.ptr) -> i64
  llvm.func @scene_set_shadow(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_clip(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_image(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_set_path(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @path_new() -> !llvm.ptr
  llvm.func @path_release(!llvm.ptr)
  llvm.func @path_move_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_line_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_cubic_to(!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
  llvm.func @path_close(!llvm.ptr) -> i64
  func.func private @theme_color(i64) -> i64

  // The premultiplied colour scaled by opacity / 255 (each channel
  // rounded as mul255).
  func.func private @layer_color(%color: i64, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %sh = arith.muli %i, %c8 : i64
      %v0 = arith.shrui %color, %sh : i64
      %v = arith.andi %v0, %c255 : i64
      %t0 = arith.muli %v, %op : i64
      %t = arith.addi %t0, %c128 : i64
      %t8 = arith.shrui %t, %c8 : i64
      %u = arith.addi %t, %t8 : i64
      %m = arith.shrui %u, %c8 : i64
      %ms = arith.shli %m, %sh : i64
      %a1 = arith.ori %acc, %ms : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  func.func @layer_shadow_blur(%r1: i64, %scale: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %r1p = arith.addi %r1, %c1 : i64
    %v1 = arith.muli %r1, %r1p : i64
    %s2 = arith.muli %scale, %scale : i64
    %want = arith.muli %v1, %s2 : i64
    %big = arith.constant 9223372036854775807 : i64
    %best:2 = scf.for %r = %c1 to %c11 step %c1 iter_args(%br = %c1, %be = %big) -> (i64, i64) : i64 {
      %rp = arith.addi %r, %c1 : i64
      %v = arith.muli %r, %rp : i64
      %d0 = arith.subi %v, %want : i64
      %nd = arith.subi %want, %v : i64
      %d = arith.maxsi %d0, %nd : i64
      %better = arith.cmpi slt, %d, %be : i64
      %nr = arith.select %better, %r, %br : i64
      %ne = arith.select %better, %d, %be : i64
      scf.yield %nr, %ne : i64, i64
    }
    return %best#0 : i64
  }

  func.func @layer_block_add(%s: !llvm.ptr, %blk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %zf = arith.constant 0.0 : f64
    %rectk = arith.constant 1 : i64
    %fill = layout.constant @PATH_FILL_NONZERO
    %empty = llvm.call @path_new() : () -> !llvm.ptr
    %noe = llvm.icmp "eq" %empty, %z : !llvm.ptr
    cf.cond_br %noe, ^nomem, ^add
  ^nomem:
    return %enomem : i64
  ^add:
    %b = llvm.call @scene_add_shadow(%s, %c0, %c0, %c0, %c0, %c0, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %e1 = llvm.call @scene_push_clip(%s, %rectk, %c0, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %e2 = llvm.call @scene_add_image(%s, %z, %c0, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e3 = llvm.call @scene_add_rect(%s, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %e4 = llvm.call @scene_add_image(%s, %z, %c0, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %e5 = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    %m0 = arith.minsi %b, %e1 : i64
    %m1a = arith.minsi %m0, %e2 : i64
    %m2 = arith.minsi %m1a, %e3 : i64
    %m3 = arith.minsi %m2, %e4 : i64
    %m4 = arith.minsi %m3, %e5 : i64
    %strips = scf.for %i = %c0 to %c4 step %c1 iter_args(%e = %m4) -> (i64) : i64 {
      %r = llvm.call @scene_add_rect(%s, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %e6 = arith.minsi %e, %r : i64
      scf.yield %e6 : i64
    }
    %corners = scf.for %i = %c0 to %c4 step %c1 iter_args(%e = %strips) -> (i64) : i64 {
      %r = llvm.call @scene_add_path(%s, %empty, %fill, %zf, %c0) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
      %e7 = arith.minsi %e, %r : i64
      scf.yield %e7 : i64
    }
    llvm.call @path_release(%empty) : (!llvm.ptr) -> ()
    %ok = arith.cmpi sge, %corners, %c0 : i64
    scf.if %ok {
      layout.store %b, %blk, @layer_block::@base : i64, !llvm.ptr
      layout.store %c0, %blk, @layer_block::@used : i64, !llvm.ptr
      layout.store %z, %blk, @layer_block::@img : !llvm.ptr, !llvm.ptr
      layout.store %z, %blk, @layer_block::@frost : !llvm.ptr, !llvm.ptr
      %c6 = arith.constant 6 : i64
      scf.for %i = %c0 to %c6 step %c1 : i64 {
        layout.store %c0, %blk, @layer_block::@key[%i] : i64, !llvm.ptr
      }
    }
    %r = arith.minsi %corners, %c0 : i64
    return %r : i64
  }

  // One corner piece (header) into path p: the outer corner at (ox, oy),
  // the layer's interior towards (sx, sy) (+-1 each), outer radius r,
  // border width bw, piece size c = max(r, bw).
  func.func private @corner(%p: !llvm.ptr, %ox: i64, %oy: i64, %sx: i64, %sy: i64, %r: i64, %bw: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %k = arith.constant 0.5522847498307936 : f32
    %zr = arith.constant 0.0 : f32
    %c = arith.maxsi %r, %bw : i64
    %ri0 = arith.subi %r, %bw : i64
    %ri = arith.maxsi %ri0, %c0 : i64
    %fox = arith.sitofp %ox : i64 to f32
    %foy = arith.sitofp %oy : i64 to f32
    %fsx = arith.sitofp %sx : i64 to f32
    %fsy = arith.sitofp %sy : i64 to f32
    %fr = arith.sitofp %r : i64 to f32
    %fb = arith.sitofp %bw : i64 to f32
    %fc = arith.sitofp %c : i64 to f32
    %fri = arith.sitofp %ri : i64 to f32
    %kr = arith.mulf %k, %fr : f32
    %kri = arith.mulf %k, %fri : f32
    %rk = arith.subf %fr, %kr : f32
    %bri = arith.addf %fb, %fri : f32
    %brik = arith.subf %bri, %kri : f32
    // P(u, v) = (ox + sx u, oy + sy v).
    %x0 = func.call @px(%fox, %fsx, %zr) : (f32, f32, f32) -> f32
    %xr = func.call @px(%fox, %fsx, %fr) : (f32, f32, f32) -> f32
    %xrk = func.call @px(%fox, %fsx, %rk) : (f32, f32, f32) -> f32
    %xc = func.call @px(%fox, %fsx, %fc) : (f32, f32, f32) -> f32
    %xb = func.call @px(%fox, %fsx, %fb) : (f32, f32, f32) -> f32
    %xbri = func.call @px(%fox, %fsx, %bri) : (f32, f32, f32) -> f32
    %xbrik = func.call @px(%fox, %fsx, %brik) : (f32, f32, f32) -> f32
    %y0 = func.call @px(%foy, %fsy, %zr) : (f32, f32, f32) -> f32
    %yr = func.call @px(%foy, %fsy, %fr) : (f32, f32, f32) -> f32
    %yrk = func.call @px(%foy, %fsy, %rk) : (f32, f32, f32) -> f32
    %yc = func.call @px(%foy, %fsy, %fc) : (f32, f32, f32) -> f32
    %yb = func.call @px(%foy, %fsy, %fb) : (f32, f32, f32) -> f32
    %ybri = func.call @px(%foy, %fsy, %bri) : (f32, f32, f32) -> f32
    %ybrik = func.call @px(%foy, %fsy, %brik) : (f32, f32, f32) -> f32
    %a0 = llvm.call @path_move_to(%p, %x0, %yr) : (!llvm.ptr, f32, f32) -> i64
    %a1 = llvm.call @path_cubic_to(%p, %x0, %yrk, %xrk, %y0, %xr, %y0) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %a2 = llvm.call @path_line_to(%p, %xc, %y0) : (!llvm.ptr, f32, f32) -> i64
    %a3 = llvm.call @path_line_to(%p, %xc, %yb) : (!llvm.ptr, f32, f32) -> i64
    %a4 = llvm.call @path_line_to(%p, %xbri, %yb) : (!llvm.ptr, f32, f32) -> i64
    %a5 = llvm.call @path_cubic_to(%p, %xbrik, %yb, %xb, %ybrik, %xb, %ybri) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %a6 = llvm.call @path_line_to(%p, %xb, %yc) : (!llvm.ptr, f32, f32) -> i64
    %a7 = llvm.call @path_line_to(%p, %x0, %yc) : (!llvm.ptr, f32, f32) -> i64
    %a8 = llvm.call @path_close(%p) : (!llvm.ptr) -> i64
    %m0 = arith.minsi %a0, %a1 : i64
    %m1 = arith.minsi %m0, %a2 : i64
    %m2 = arith.minsi %m1, %a3 : i64
    %m3 = arith.minsi %m2, %a4 : i64
    %m4 = arith.minsi %m3, %a5 : i64
    %m5 = arith.minsi %m4, %a6 : i64
    %m6 = arith.minsi %m5, %a7 : i64
    %m7 = arith.minsi %m6, %a8 : i64
    %r0 = arith.minsi %m7, %c0 : i64
    return %r0 : i64
  }
  func.func private @px(%o: f32, %s: f32, %u: f32) -> f32 {
    %m = arith.mulf %s, %u : f32
    %r = arith.addf %o, %m : f32
    return %r : f32
  }

  // The corner paths for geometry (x, y, w, h, r, bw), empty when bw = 0;
  // only when it differs from the block's key.  0 or the first error.
  func.func private @corners(%s: !llvm.ptr, %blk: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %r: i64, %bw: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k0 = layout.load %blk, @layer_block::@key[%c0] : !llvm.ptr -> i64
    %k1 = layout.load %blk, @layer_block::@key[%c1] : !llvm.ptr -> i64
    %k2 = layout.load %blk, @layer_block::@key[%c2] : !llvm.ptr -> i64
    %k3 = layout.load %blk, @layer_block::@key[%c3] : !llvm.ptr -> i64
    %k4 = layout.load %blk, @layer_block::@key[%c4] : !llvm.ptr -> i64
    %k5 = layout.load %blk, @layer_block::@key[%c5] : !llvm.ptr -> i64
    // Without a border the geometry does not matter.
    %none = arith.cmpi eq, %bw, %c0 : i64
    %gx = arith.select %none, %c0, %x : i64
    %gy = arith.select %none, %c0, %y : i64
    %gw = arith.select %none, %c0, %w : i64
    %gh = arith.select %none, %c0, %h : i64
    %gr = arith.select %none, %c0, %r : i64
    %q0 = arith.cmpi eq, %k0, %gx : i64
    %q1 = arith.cmpi eq, %k1, %gy : i64
    %q2 = arith.cmpi eq, %k2, %gw : i64
    %q3 = arith.cmpi eq, %k3, %gh : i64
    %q4 = arith.cmpi eq, %k4, %gr : i64
    %q5 = arith.cmpi eq, %k5, %bw : i64
    %a0 = arith.andi %q0, %q1 : i1
    %a1 = arith.andi %q2, %q3 : i1
    %a2 = arith.andi %q4, %q5 : i1
    %a3 = arith.andi %a0, %a1 : i1
    %same = arith.andi %a3, %a2 : i1
    cf.cond_br %same, ^keep, ^build
  ^keep:
    return %c0 : i64
  ^build:
    %base = layout.load %blk, @layer_block::@base : !llvm.ptr -> i64
    %first = layout.constant @LAYER_B_CORNER
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %err = scf.for %i = %c0 to %c4 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %p = llvm.call @path_new() : () -> !llvm.ptr
      %nop = llvm.icmp "eq" %p, %z : !llvm.ptr
      %e2 = scf.if %nop -> (i64) {
        scf.yield %enomem : i64
      } else {
        // i: bit 0 right, bit 1 bottom.
        %right0 = arith.andi %i, %c1 : i64
        %bottom0 = arith.shrui %i, %c1 : i64
        %right = arith.cmpi ne, %right0, %c0 : i64
        %bottom = arith.cmpi ne, %bottom0, %c0 : i64
        %ox = arith.select %right, %xe, %x : i64
        %oy = arith.select %bottom, %ye, %y : i64
        %sx = arith.select %right, %m1, %c1 : i64
        %sy = arith.select %bottom, %m1, %c1 : i64
        %rb = scf.if %none -> (i64) {
          scf.yield %c0 : i64
        } else {
          %rc = func.call @corner(%p, %ox, %oy, %sx, %sy, %r, %bw) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
          scf.yield %rc : i64
        }
        %id0 = arith.addi %base, %first : i64
        %id = arith.addi %id0, %i : i64
        %rs = llvm.call @scene_set_path(%s, %id, %p) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        llvm.call @path_release(%p) : (!llvm.ptr) -> ()
        %e3 = arith.minsi %rb, %rs : i64
        scf.yield %e3 : i64
      }
      %e4 = arith.minsi %e, %e2 : i64
      scf.yield %e4 : i64
    }
    %ok = arith.cmpi eq, %err, %c0 : i64
    scf.if %ok {
      layout.store %gx, %blk, @layer_block::@key[%c0] : i64, !llvm.ptr
      layout.store %gy, %blk, @layer_block::@key[%c1] : i64, !llvm.ptr
      layout.store %gw, %blk, @layer_block::@key[%c2] : i64, !llvm.ptr
      layout.store %gh, %blk, @layer_block::@key[%c3] : i64, !llvm.ptr
      layout.store %gr, %blk, @layer_block::@key[%c4] : i64, !llvm.ptr
      layout.store %bw, %blk, @layer_block::@key[%c5] : i64, !llvm.ptr
    } else {
      // Built again next time.
      layout.store %m1, %blk, @layer_block::@key[%c0] : i64, !llvm.ptr
    }
    return %err : i64
  }

  // The image of command id becomes img when it is not already (*cache).
  func.func private @set_img(%s: !llvm.ptr, %id: i64, %cache: !llvm.ptr, %img: !llvm.ptr) {
    %old = llvm.load %cache : !llvm.ptr -> !llvm.ptr
    %same = llvm.icmp "eq" %old, %img : !llvm.ptr
    scf.if %same {
    } else {
      %r = llvm.call @scene_set_image(%s, %id, %img) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      llvm.store %img, %cache : !llvm.ptr, !llvm.ptr
    }
    return
  }

  func.func @layer_block_set(%s: !llvm.ptr, %blk: !llvm.ptr, %look: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c24 = arith.constant 24 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %base = layout.load %blk, @layer_block::@base : !llvm.ptr -> i64
    %ishadow = layout.constant @LAYER_B_SHADOW
    %iclip = layout.constant @LAYER_B_CLIP
    %ifrost = layout.constant @LAYER_B_FROST
    %ihilite = layout.constant @LAYER_B_HILITE
    %iimage = layout.constant @LAYER_B_IMAGE
    %istrip = layout.constant @LAYER_B_STRIP
    %id_shadow = arith.addi %base, %ishadow : i64
    %id_clip = arith.addi %base, %iclip : i64
    %id_frost = arith.addi %base, %ifrost : i64
    %id_hilite = arith.addi %base, %ihilite : i64
    %id_image = arith.addi %base, %iimage : i64
    %id_strip = arith.addi %base, %istrip : i64
    %imgc = layout.addr %blk, @layer_block::@img : !llvm.ptr
    %frostc = layout.addr %blk, @layer_block::@frost : !llvm.ptr
    %nolook = llvm.icmp "eq" %look, %z : !llvm.ptr
    cf.cond_br %nolook, ^clear, ^draw
  ^clear:
    %used = layout.load %blk, @layer_block::@used : !llvm.ptr -> i64
    %was = arith.cmpi ne, %used, %c0 : i64
    cf.cond_br %was, ^empty, ^idle
  ^idle:
    return %c0 : i64
  ^empty:
    %rectk = arith.constant 1 : i64
    %r0 = llvm.call @scene_set_shadow(%s, %id_shadow, %c0, %c0, %c0, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %r1 = llvm.call @scene_set_clip(%s, %id_clip, %rectk, %c0, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %r2 = llvm.call @scene_set_rect(%s, %id_frost, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %r3 = llvm.call @scene_set_rect(%s, %id_hilite, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %r4 = llvm.call @scene_set_rect(%s, %id_image, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    func.call @set_img(%s, %id_frost, %frostc, %z) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    func.call @set_img(%s, %id_image, %imgc, %z) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %c4 = arith.constant 4 : i64
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %id = arith.addi %id_strip, %i : i64
      %r = llvm.call @scene_set_rect(%s, %id, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    }
    %rc = func.call @corners(%s, %blk, %c0, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    layout.store %c0, %blk, @layer_block::@used : i64, !llvm.ptr
    return %rc : i64
  ^draw:
    %img = layout.load %look, @layer_look::@img : !llvm.ptr -> !llvm.ptr
    %frost = layout.load %look, @layer_look::@frost : !llvm.ptr -> !llvm.ptr
    %x = layout.load %look, @layer_look::@x : !llvm.ptr -> i64
    %y = layout.load %look, @layer_look::@y : !llvm.ptr -> i64
    %w = layout.load %look, @layer_look::@w : !llvm.ptr -> i64
    %h = layout.load %look, @layer_look::@h : !llvm.ptr -> i64
    %op = layout.load %look, @layer_look::@opacity : !llvm.ptr -> i64
    %st = layout.addr %look, @layer_look::@style : !llvm.ptr
    %rad0 = layout.load %st, @comp_style::@radius : !llvm.ptr -> i64
    %mat = layout.load %st, @comp_style::@material : !llvm.ptr -> i64
    %shk = layout.load %st, @comp_style::@shadow : !llvm.ptr -> i64
    %bw0 = layout.load %st, @comp_style::@border_w : !llvm.ptr -> i64
    %role = layout.load %st, @comp_style::@border_color : !llvm.ptr -> i64
    %dw = layout.load %look, @layer_look::@dw : !llvm.ptr -> i64
    %dh = layout.load %look, @layer_look::@dh : !llvm.ptr -> i64
    %scale = layout.load %look, @layer_look::@scale : !llvm.ptr -> i64
    // Radius and border clamped to half the shorter side.
    %mn = arith.minsi %w, %h : i64
    %half = arith.divsi %mn, %c2 : i64
    %rad1 = arith.maxsi %rad0, %c0 : i64
    %rad = arith.minsi %rad1, %half : i64
    %bw1 = arith.maxsi %bw0, %c0 : i64
    %bw = arith.minsi %bw1, %half : i64
    // Shadow.
    %snone = layout.constant @SHADOW_NONE
    %sfl = layout.constant @SHADOW_FLOATING
    %sov = layout.constant @SHADOW_OVERLAY
    %isfl = arith.cmpi eq, %shk, %sfl : i64
    %isov = arith.cmpi eq, %shk, %sov : i64
    %dyf = layout.constant @TH_SHADOW_FLOATING_DY
    %dyo = layout.constant @TH_SHADOW_OVERLAY_DY
    %dyp = layout.constant @TH_SHADOW_POPOVER_DY
    %rf = layout.constant @TH_SHADOW_FLOATING_R
    %ro = layout.constant @TH_SHADOW_OVERLAY_R
    %rp = layout.constant @TH_SHADOW_POPOVER_R
    %kf = layout.constant @TH_SHADOW_FLOATING
    %ko = layout.constant @TH_SHADOW_OVERLAY
    %kp = layout.constant @TH_SHADOW_POPOVER
    %dy0 = arith.select %isov, %dyo, %dyp : i64
    %dy1 = arith.select %isfl, %dyf, %dy0 : i64
    %br0 = arith.select %isov, %ro, %rp : i64
    %br1 = arith.select %isfl, %rf, %br0 : i64
    %sr0 = arith.select %isov, %ko, %kp : i64
    %srole = arith.select %isfl, %kf, %sr0 : i64
    %hass = arith.cmpi ne, %shk, %snone : i64
    %dy = arith.muli %dy1, %scale : i64
    %blur = func.call @layer_shadow_blur(%br1, %scale) : (i64, i64) -> i64
    %sy = arith.addi %y, %dy : i64
    %shw = arith.select %hass, %w, %c0 : i64
    %shh = arith.select %hass, %h, %c0 : i64
    %r0d = llvm.call @scene_set_shadow(%s, %id_shadow, %x, %sy, %shw, %shh, %rad, %blur) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %scol0 = func.call @theme_color(%srole) : (i64) -> i64
    %scol = func.call @layer_color(%scol0, %op) : (i64, i64) -> i64
    %r0c = llvm.call @scene_set_color(%s, %id_shadow, %scol) : (!llvm.ptr, i64, i64) -> i64
    // Clip: a rect clip without a radius (the canvas's fast path).
    %round = arith.cmpi sgt, %rad, %c0 : i64
    %ck = arith.select %round, %c2, %c1 : i64
    %r1d = llvm.call @scene_set_clip(%s, %id_clip, %ck, %x, %y, %w, %h, %rad, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    // Frost and its highlight.
    %frostm = layout.constant @MATERIAL_FROST
    %isfrost = arith.cmpi eq, %mat, %frostm : i64
    %fw = arith.select %isfrost, %dw, %c0 : i64
    %fh = arith.select %isfrost, %dh, %c0 : i64
    %fimg = arith.select %isfrost, %frost, %z : !llvm.ptr
    %r2d = llvm.call @scene_set_rect(%s, %id_frost, %c0, %c0, %fw, %fh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    func.call @set_img(%s, %id_frost, %frostc, %fimg) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %opa = arith.shli %op, %c24 : i64
    %r2c = llvm.call @scene_set_color(%s, %id_frost, %opa) : (!llvm.ptr, i64, i64) -> i64
    %hw = arith.select %isfrost, %w, %c0 : i64
    %hh = arith.select %isfrost, %c1, %c0 : i64
    %r3d = llvm.call @scene_set_rect(%s, %id_hilite, %x, %y, %hw, %hh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %hairr = layout.constant @TH_HAIRLINE
    %hcol0 = func.call @theme_color(%hairr) : (i64) -> i64
    %hcol = func.call @layer_color(%hcol0, %op) : (i64, i64) -> i64
    %r3c = llvm.call @scene_set_color(%s, %id_hilite, %hcol) : (!llvm.ptr, i64, i64) -> i64
    // The surface.
    %r4d = llvm.call @scene_set_rect(%s, %id_image, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    func.call @set_img(%s, %id_image, %imgc, %img) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %r4c = llvm.call @scene_set_color(%s, %id_image, %opa) : (!llvm.ptr, i64, i64) -> i64
    // Border: strips between the corner pieces of size c.
    %hasb = arith.cmpi sgt, %bw, %c0 : i64
    %cc0 = arith.maxsi %rad, %bw : i64
    %cc = arith.minsi %cc0, %half : i64
    %c2c = arith.muli %cc, %c2 : i64
    %sw0 = arith.subi %w, %c2c : i64
    %sh0 = arith.subi %h, %c2c : i64
    %sw1 = arith.maxsi %sw0, %c0 : i64
    %sh1 = arith.maxsi %sh0, %c0 : i64
    %sw = arith.select %hasb, %sw1, %c0 : i64
    %sh = arith.select %hasb, %sh1, %c0 : i64
    %sb = arith.select %hasb, %bw, %c0 : i64
    %xc = arith.addi %x, %cc : i64
    %yc = arith.addi %y, %cc : i64
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %xb = arith.subi %xe, %bw : i64
    %yb = arith.subi %ye, %bw : i64
    %bcol0 = func.call @theme_color(%role) : (i64) -> i64
    %bcol = func.call @layer_color(%bcol0, %op) : (i64, i64) -> i64
    %id_s1 = arith.addi %id_strip, %c1 : i64
    %id_s2 = arith.addi %id_strip, %c2 : i64
    %c3 = arith.constant 3 : i64
    %id_s3 = arith.addi %id_strip, %c3 : i64
    %t0 = llvm.call @scene_set_rect(%s, %id_strip, %xc, %y, %sw, %sb) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %t1 = llvm.call @scene_set_rect(%s, %id_s1, %xc, %yb, %sw, %sb) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %t2 = llvm.call @scene_set_rect(%s, %id_s2, %x, %yc, %sb, %sh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %t3 = llvm.call @scene_set_rect(%s, %id_s3, %xb, %yc, %sb, %sh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %rcn = func.call @corners(%s, %blk, %x, %y, %w, %h, %rad, %sb) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %id = arith.addi %id_strip, %i : i64
      %r = llvm.call @scene_set_color(%s, %id, %bcol) : (!llvm.ptr, i64, i64) -> i64
    }
    layout.store %c1, %blk, @layer_block::@used : i64, !llvm.ptr
    return %rcn : i64
  }
}
