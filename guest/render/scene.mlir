// Retained scene (spec §16.1, §16.7): a flat draw-command array in draw
// order.  A command's id is its index, stable for the scene's lifetime, so
// edits address it directly; every command keeps its device-space bounding
// box for binning, damage and clipping.  Edits record damage (old bounds
// and new bounds) in the scene's tile-bitmap tracker (render/dirty.mlir).
//
// Scene (@scene in guest/layout/render.mlir): commands, count, capacity,
// width, height, background colour (opaque for a display; translucent or
// transparent for a producer surface composed over what is below it,
// render/surface.mlir: a tile then starts cleared), tile bins
// (render/tilebin.mlir, made on first use), the damage tracker, the open
// groups.  Command (@scene_cmd): kind, color, bounds x0, y0, x1, y1
// (x1/y1 exclusive), opaque box ox0, oy0, ox1, oy1, parameters p0..p5,
// aux, and the innermost clip, transform and effect group open when it
// was added:
//   1 rect        x, y, w, h
//   2 round rect  x, y, w, h, radius
//   3 circle      cx, cy, r
//   4 triangle    x0, y0, x1, y1, x2, y2
//   5 text        x, y, selection start, end (bytes), selection color;
//                 aux = the text's layout (render/textlayout.mlir: UTF-8
//                 paragraphs laid out in a face at a pixel size and line
//                 height into a wrap width),
//                 reference counted like images; its bounds are the
//                 layout's extent at (x, y) grown by one em (px) on every
//                 side for ink outside the line boxes.  The selection (start < end)
//                 is filled behind the glyphs.
//   6 line        x0, y0, x1, y1: a 1-pixel line (canvas_draw_line)
//   7 image       x, y, w, h; aux = a @scene_image (or null: nothing is
//                 drawn) shown over the rect (canvas_draw_image: exact
//                 when w x h is the image's size, else bilinear) at the
//                 opacity in the color word's alpha byte (255 when added;
//                 scene_set_color sets it: a producer surface's opacity,
//                 render/surface.mlir), which multiplies every pixel's
//                 coverage as a clip mask does
//   9 clip push   shape kind (in the color word: 1 rect, 2 round rect,
//                 3 circle, 4 triangle) and its parameters as for the
//                 drawing kinds: later commands draw only inside the shape
//                 (and every enclosing clip) until the matching pop
//   10 clip pop   x, y, w, h of its push's bounds, push id
//   8 shadow      x, y, w, h, radius, r: the soft shadow of a rounded rect
//                 (color = premultiplied shadow color), blurred by three
//                 box passes of radius r at quarter resolution
//                 (render/frame.mlir), so it spreads P = 12 r pixels each
//                 way; its bounds are the rect grown by P, rounded up to
//                 whole quarter pixels (empty for an empty rect).  aux = the frame's blurred quarter-
//                 resolution image, drawn bilinearly over the bounds; null
//                 (render_tile outside render_frame): nothing is drawn.
//   11 path       aux = a @scene_path (render/path.mlir): the source path
//                 flattened under the current transform into device
//                 segments, filled non-zero or even-odd or stroked, painted
//                 with the color or an image; bounds = the segments' box
//   12 transform push   p0..p5 the matrix (a, b, c, d, e, f as binary64
//                 bits: x' = a x + c y + e, y' = b x + d y + f), applied
//                 after every enclosing one; empty bounds
//   13 transform pop    p0 = its push
//   14 effect push      color = SCENE_FX_OPACITY (p0 alpha), _BLUR (p0
//                 radius r) or _SHADOW (p0, p1 offset, p2 radius r, p3
//                 colour); p5 = its pop (-1 while open); empty bounds
//   15 effect pop       p0..p3 the layer box {x, y, w, h}: the union of the
//                 group's direct children's bounds grown by the blur's
//                 reach 3 r; p4 = its push, p5 = the opacity (255 but for
//                 opacity groups); bounds = the output (the layer box,
//                 with its offset copy for a shadow); aux = the frame's
//                 composited group image (render/frame.mlir; null outside
//                 render_frame: nothing is drawn)
// Colors are premultiplied 0xAARRGGBB (render/canvas.mlir).
//
// Transforms (spec §16.1: affine transforms as scene objects): commands
// added inside a transform group are placed through the composed matrix
// of every open transform.  Rects, rounded rects, circles, triangles,
// lines and images become path commands of their geometry (corners and
// circles as cubic Béziers, a line as a 1-pixel stroke between its end
// pixels' centres, an image as its rectangle painted with the image
// through the inverse map); paths flatten under the matrix.  Text and
// drop shadows (kinds 5, 8) are pixel-grid objects and are refused inside
// a transform (-EINVAL).  Clips are device-space shapes whatever the
// transform.  scene_set_transform changes a group's matrix: every path
// up to its pop is flattened again from its source (damaging old and new
// bounds), so transforms stay retained and editable.
//
// Effect groups (spec §16.1: blur, drop shadow, opacity groups): the
// commands between an effect push and its pop are the group's content,
// rendered into a transparent layer over the layer box instead of the
// surface (render_group, drawing only commands whose group is the
// effect: nested groups composite as their pops), then filtered:
// opacity composites the layer at its alpha; blur replaces it by three
// box passes of radius r (an almost-Gaussian, as drop shadows); a shadow
// composites the blurred layer's alpha tinted with its colour at its
// offset, then the layer over it (CSS drop-shadow()).  The pop draws the
// result in its parent's place in draw order.  Groups, clips and
// transforms nest LIFO, SCENE_NEST_MAX deep in all.  Content never
// occludes (empty opaque box); any edit inside a group damages the
// group's whole output and recomputes its boxes (regroup).
//
// Clips (spec §16.2, §16.7: clip processing, a separate path for complex
// clips) nest up to 8 deep.  A command's scope is the innermost clip open
// when it was added (fixed: commands are only appended); its bounds are
// cut to the scope push's bounds (which are cut to the enclosing scope's),
// so binning lists a command only in tiles where its push and pop are
// listed too, and damage stays inside the clip.  Rendering keeps the open
// clips of the tile in a stack: a rect clip narrows the canvas clip (the
// fast path: spans, opaque stores and 8-wide blends unchanged); a round
// rect, circle or triangle clip goes through render/canvas.mlir
// canvas_clip_shape: an 8-bit coverage mask of the shape over the tile
// block (64 x 64 bytes on the stack), multiplied into every later pixel's
// coverage, nested clips multiplying in.  A pop restores the block's clip
// and re-applies the clips still open, so no mask is saved.  Inside a mask
// 255 the pixels equal the unclipped ones exactly; the edge is the
// shape's own anti-aliased coverage.  Commands inside clips are never
// occluders.
//
// Occlusion: the opaque box is the rectangle a command covers with opaque
// pixels, for render/tilebin.mlir's culling: an opaque-colored (alpha
// 255) rect is its rect; an opaque round rect the larger of its two
// straight bands, [x, x + w) x [y + r, y + h - r) or [x + r, x + w - r) x
// [y, y + h) (r the radius as clamped by the fill; every pixel there gets
// full coverage); an image command its rect when its image is opaque,
// which scene_image_new decides once by scanning the pixels (bilinear
// scaling of opaque texels stays opaque: render/texsample.mlir weights
// sum to 256).  Every other command has an empty box.  It is recomputed
// with the bounds on every edit.  An image command below opacity 255 has
// an empty box.
//
// Images are reference counted (@scene_image: refs, width, height, format,
// then the samples): every image command holds one reference, so a frame
// snapshot (scene_copy) and the live scene share pixels, and the last
// release frees them.  Counts change atomically.  An image is premultiplied
// ARGB words or, for decoded video and JPEG pictures, opaque Y'CbCr
// planes (layout/ycbcr.mlir) that the GPU renderer samples, converts and
// scales in a shader (render/gpurender.mlir, spec §41.4): a decoder writes
// its planes straight into the image (no RGB pass on the CPU).  A CPU
// renderer drawing a planar image converts it once (media/yuv.mlir
// ycbcr_to_argb, the decoders' own bit-exact arithmetic) into a cached
// ARGB copy, published with a compare-and-swap so tiles drawn in parallel
// share one copy.
//
//   scene_new(width, height, capacity, background) -> scene | null; the
//       whole surface starts damaged
//   scene_free(s)                      releases its images
//   scene_add_rect(s, x, y, w, h, color) -> id | -ENOSPC
//   scene_add_round_rect(s, x, y, w, h, r, color) -> id | -ENOSPC
//   scene_add_circle(s, cx, cy, r, color) -> id | -ENOSPC
//   scene_add_triangle(s, x0, y0, x1, y1, x2, y2, color) -> id | -ENOSPC
//   scene_add_text(s, x, y, str, len, face, px, lh, width, color) -> id |
//       -ENOSPC | -ENOMEM | -EINVAL (face not a @FACE_*, px <= 0, or len,
//       lh or width < 0): len bytes of UTF-8 in face (guest/layout/
//       text.mlir) at px pixels per em, lines lh pixels apart (0: the
//       face's natural line height), wrapped into width pixels (0: no
//       wrapping), laid out once (the string is copied); (x, y) is the
//       top left corner of the first line box
//   scene_set_text(s, id, str, len) -> 0 | -EINVAL (not text) | -ENOMEM:
//       new text; only the paragraphs between the first and last bytes
//       that differ from the old text are laid out again
//   scene_set_selection(s, id, start, end, color) -> 0 | -EINVAL
//   scene_text_layout(s, id) -> the text command's layout (render/
//       textlayout.mlir: its size, carets and hit tests) | null (id not a
//       text command); borrowed, no reference taken: valid until the next
//       scene_set_text of id or scene_free.  O(1)
//   scene_set_origin(s, id, x, y) -> 0 | -EINVAL (not text): moves a text
//       command's first line box to top left corner (x, y) (the layout is
//       kept; the old and new bounds damaged)
//   scene_add_line(s, x0, y0, x1, y1, color) -> id | -ENOSPC
//   scene_add_shadow(s, x, y, w, h, radius, r, color) -> id | -ENOSPC |
//       -EINVAL (r outside 1..10)
//   scene_add_image(s, img, x, y, w, h) -> id | -ENOSPC (takes a
//       reference to img, which may be null)
//   scene_set_rect(s, id, x, y, w, h) -> 0 | -EINVAL (rect, round rect or
//       image)
//   scene_set_line(s, id, x0, y0, x1, y1) -> 0 | -EINVAL (line)
//   scene_set_shadow(s, id, x, y, w, h, radius, r) -> 0 | -EINVAL (not a
//       shadow, r outside 1..10): the shadow's geometry
//   scene_set_clip(s, id, kind, p0, .., p5) -> 0 | -EINVAL (not a clip
//       push, kind not 1..4): the clip's shape; every command up to its
//       pop is placed again (cut to the new bounds), the old and new push
//       bounds damaged.  O(commands in the clip)
//   scene_set_path(s, id, path) -> 0 | -EINVAL (not a path command, or
//       path null) | -ENOMEM: a new source path, flattened with the
//       command's style, width and paint under its composed matrix
//   scene_set_background(s, color)     a new background colour (the whole
//       surface damaged when it differs)
//   scene_set_image(s, id, img) -> 0 | -EINVAL (image command): takes a
//       reference to img (or null), releases the old image
//   scene_swap_image(s, id, img) -> 0 | -EINVAL: scene_set_image without
//       damage; the caller records what changed (a surface commit's
//       damage, render/surface.mlir surf_latch)
//   scene_set_color(s, id, color) -> 0 | -EINVAL
//   An edit to the values a command has already (rect, line, shadow, clip,
//   origin, colour, transform) changes nothing and damages nothing.
//   scene_image_new(px, w, h) -> image | null: a copy of w x h pixels
//       (stride w * 4) with one reference; marked opaque when every alpha
//       is 255 (O(w h))
//   scene_image_blank(w, h, opaque) -> image | null: w x h ARGB words,
//       zeroed, with one reference, marked opaque when opaque != 0 (the
//       writer promises alpha 255 everywhere); null for w or h <= 0 or
//       out of memory.  O(w h) to clear
//   scene_ycbcr_new(w, h, sx, sy, range, frame) -> image | null: a planar
//       Y'CbCr image with one reference: w x h luma and ceil(w / sx) x
//       ceil(h / sy) chroma planes (sx, sy 1 or 2; range YCBCR_FULL, or
//       YCBCR_STUDIO with 4:2:0), uninitialised, rows padded to 16 luma /
//       8 chroma samples; frame (an @ycbcr) receives the planes for the
//       decoder to fill.  Null on bad arguments or out of memory.  O(1)
//   scene_image_pixels(img) -> the image's premultiplied ARGB words (a
//       planar image's cached conversion, made on first use: O(w h)), or
//       null when that conversion cannot be allocated
//   scene_image_retain(img)            adds a reference (img not null)
//   scene_image_release(img)           drops a reference (null: nothing)
//   scene_push_clip(s, kind, p0, p1, p2, p3, p4, p5) -> id | -EINVAL
//       (kind not 1..4, or 8 clips open) | -ENOSPC
//   scene_pop_clip(s) -> id | -EINVAL (no clip open) | -ENOSPC
//   scene_add_path(s, path, style, width, color) -> id | -EINVAL |
//       -ENOMEM | -ENOSPC   a path (render/path.mlir) under the current
//       transform: style PATH_FILL_NONZERO, PATH_FILL_EVENODD or
//       PATH_STROKE (width in user units)
//   scene_push_transform(s, a, b, c, d, e, f) -> id | -EINVAL (nested too
//       deep) | -ENOSPC     scene_pop_transform(s) -> id | -EINVAL
//   scene_set_transform(s, id, a, b, c, d, e, f) -> 0 | -EINVAL | -ENOMEM
//       (the scene unchanged)
//   scene_push_effect(s, kind, p0, p1, p2, color) -> id | -EINVAL (bad
//       parameters: opacity 0..255, blur radius 1..10, shadow radius
//       1..10 and offsets within +-4096; nested too deep) | -ENOSPC
//   scene_pop_effect(s) -> id | -EINVAL (no effect group innermost) |
//       -ENOSPC
//   scene_layer_box(s, pop, box) -> effect kind: the layer box of effect
//       pop `pop`, cut to the surface grown by the blur's reach and offset
//       (content farther out cannot reach the surface)
//   scene_effect_box(s, pop, layer, out)  that box and the box its result
//       covers
//   scene_effect(s, pop, out[6])  {kind, blur radius, dx, dy, shadow colour,
//       opacity} of effect pop `pop`
//   render_group(s, canvas, pop, x0, y0, x1, y1)  the content of the
//       group closed by `pop` within [x0, x1) x [y0, y1) of the canvas
//       (scene coordinates), in 64-pixel blocks of the surface grid,
//       one block per iteration of a work.parallel_for loop (each through
//       its own copy of the canvas, clip mask and clip stack; blocks are
//       disjoint, so the result does not depend on which CPU draws which)
//   scene_damage(s, x, y, w, h)        extra damage, clamped to the surface
//   scene_take_damage(s, d) -> damaged tiles: moves the damage into the
//       tracker d (marked in it, cleared in the scene)
//   scene_copy(dst, src) -> 0 | -ENOSPC  commands and background (a frame
//       snapshot; same surface size): dst's images are released, src's
//       gain a reference
//   scene_bin(s, rects, n, clip) -> 0 | -ENOMEM  bins the commands into
//       the 64-pixel tiles of the n {x, y, w, h} rectangles at rects
//       clipped to the @box clip (render/tilebin.mlir)
//   scene_bins(s) -> the tile bins of the last scene_bin (null before)
//   render_tile(s, canvas, tx, ty, size)  the CPU kernel of `render.tile`:
//       background, then every command intersecting tile (tx, ty) of
//       size x size pixels, within the canvas clip, in draw order (with
//       bins: from the tile's last occluder on, without the background
//       when it has one; identical pixels), in blocks of at most 64 x 64
//       pixels (the clip mask's size).  The
//       tile bins are used when they were built with this tile size and
//       their active tiles' clip boxes contain the clipped tile
//       (tilebin_covers); otherwise all commands are tested against the
//       tile, with identical output.
// Edits are O(1) (scene_copy O(commands)); render_tile is O(commands
// listed in the tile + pixels).  The caller serialises edits against
// rendering (render/compositor.mlir renders from a snapshot).
module {
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_add(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @dirty_merge(!llvm.ptr, !llvm.ptr)
  llvm.func @dirty_clear(!llvm.ptr)
  llvm.func @dirty_tiles(!llvm.ptr) -> i64
  llvm.func @tilebin_new(i64, i64, i64) -> !llvm.ptr
  llvm.func @tilebin_free(!llvm.ptr)
  llvm.func @tilebin_build(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @tilebin_tile_size(!llvm.ptr) -> i64
  llvm.func @tilebin_cols(!llvm.ptr) -> i64
  llvm.func @tilebin_covers(!llvm.ptr, i64, i64, i64, i64) -> i1
  llvm.func @tilebin_first(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_count(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_ref(!llvm.ptr, i64) -> i64
  llvm.func @tilebin_occluded(!llvm.ptr, i64) -> i1
  llvm.func @canvas_fill_rect(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_fill_circle(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @canvas_fill_triangle(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @text_layout_new(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @text_layout_edit(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @text_layout_retain(!llvm.ptr)
  llvm.func @text_layout_release(!llvm.ptr)
  llvm.func @text_layout_size(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @text_layout_draw(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @text_layout_select(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @canvas_draw_line(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @canvas_draw_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @canvas_clip(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @canvas_clip_shape(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @ycbcr_to_argb(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @path_new() -> !llvm.ptr
  llvm.func @path_release(!llvm.ptr)
  llvm.func @path_move_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_line_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_cubic_to(!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
  llvm.func @path_close(!llvm.ptr) -> i64
  llvm.func @scene_path_new(!llvm.ptr, i64, f64, !llvm.ptr, f64, f64, f64, f64, !llvm.ptr) -> !llvm.ptr
  llvm.func @scene_path_rebuild(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @scene_path_retain(!llvm.ptr)
  llvm.func @scene_path_release(!llvm.ptr)
  llvm.func @path_draw(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)

  func.func private @tracker(%s: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %s, @scene::@damage : !llvm.ptr
    return %p : !llvm.ptr
  }
  // Command id's record.
  func.func private @cmd(%s: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %cmdsz = layout.size @scene_cmd
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %id, %cmdsz : i64
    %p = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @valid(%s: !llvm.ptr, %id: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %a = arith.cmpi sge, %id, %c0 : i64
    %b = arith.cmpi slt, %id, %n : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  func.func @scene_new(%w: i64, %h: i64, %cap: i64, %bg: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %cmdsz = layout.size @scene_cmd
    %ssz = layout.size @scene
    %null = llvm.mlir.zero : !llvm.ptr
    %s = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %bytes = arith.muli %cap, %cmdsz : i64
    %cmds = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %ns_z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %ns_z : !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmds, %nc_z : !llvm.ptr
    %bad = arith.ori %ns, %nc : i1
    cf.cond_br %bad, ^nomem, ^init
  ^init:
    layout.store %cmds, %s, @scene::@cmds : !llvm.ptr, !llvm.ptr
    layout.store %cap, %s, @scene::@capacity : i64, !llvm.ptr
    layout.store %w, %s, @scene::@width : i64, !llvm.ptr
    layout.store %h, %s, @scene::@height : i64, !llvm.ptr
    layout.store %bg, %s, @scene::@background : i64, !llvm.ptr
    %none = arith.constant -1 : i64
    layout.store %none, %s, @scene::@clip_top : i64, !llvm.ptr
    layout.store %none, %s, @scene::@open_top : i64, !llvm.ptr
    layout.store %none, %s, @scene::@xform_top : i64, !llvm.ptr
    layout.store %none, %s, @scene::@group_top : i64, !llvm.ptr
    %t = func.call @tracker(%s) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @dirty_init(%t, %w, %h) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @dirty_add(%t, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return %s : !llvm.ptr
  ^nomem:
    %fs = arith.xori %ns, %bad : i1
    scf.if %fs {
      llvm.call @free(%s) : (!llvm.ptr) -> ()
    }
    %fc = arith.xori %nc, %bad : i1
    scf.if %fc {
      llvm.call @free(%cmds) : (!llvm.ptr) -> ()
    }
    return %null : !llvm.ptr
  }

  func.func @scene_free(%s: !llvm.ptr) {
    %bins = layout.load %s, @scene::@bins : !llvm.ptr -> !llvm.ptr
    %nb_z = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.icmp "eq" %bins, %nb_z : !llvm.ptr
    scf.if %nb {
    } else {
      llvm.call @tilebin_free(%bins) : (!llvm.ptr) -> ()
    }
    func.call @release_images(%s) : (!llvm.ptr) -> ()
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%cmds) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return
  }

  //===-- images --------------------------------------------------------===//

  func.func @scene_image_new(%px: !llvm.ptr, %w: i64, %h: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hdr = layout.size @scene_image
    %n = arith.muli %w, %h : i64
    %bytes = arith.muli %n, %c4 : i64
    %sz = arith.addi %hdr, %bytes : i64
    %img = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %img, %z : !llvm.ptr
    scf.if %none {
    } else {
      layout.store %c1, %img, @scene_image::@refs : i64, !llvm.ptr
      layout.store %w, %img, @scene_image::@width : i64, !llvm.ptr
      layout.store %h, %img, @scene_image::@height : i64, !llvm.ptr
      %argbf = layout.constant @SCENE_IMAGE_ARGB
      layout.store %argbf, %img, @scene_image::@format : i64, !llvm.ptr
      layout.store %z, %img, @scene_image::@argb : !llvm.ptr, !llvm.ptr
      %dst = llvm.getelementptr %img[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      // Copy and opacity scan fused per 256 Ki-pixel chunk, the chunks a
      // parallel AND reduction (opaque: every alpha byte 255).
      %c0 = arith.constant 0 : i64
      %top = arith.constant -16777216 : i32
      %ck = arith.constant 262144 : i64
      %ckm = arith.constant 262143 : i64
      %nc0 = arith.addi %n, %ckm : i64
      %nc = arith.divui %nc0, %ck : i64
      %all1 = work.parallel_reduce andi %c0 to %nc {
      ^bb0(%k: i64):
        %i0 = arith.muli %k, %ck : i64
        %ie = arith.addi %i0, %ck : i64
        %i1 = arith.minsi %ie, %n : i64
        %cnt = arith.subi %i1, %i0 : i64
        %cb = arith.muli %cnt, %c4 : i64
        %d = llvm.getelementptr %dst[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %q0 = llvm.getelementptr %px[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %cp = llvm.call @memcpy(%d, %q0, %cb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %ones = arith.constant -1 : i32
        %acc = scf.for %i = %i0 to %i1 step %c1 iter_args(%a = %ones) -> (i32) : i64 {
          %q = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %v = llvm.load %q : !llvm.ptr -> i32
          %a2 = arith.andi %a, %v : i32
          scf.yield %a2 : i32
        }
        %am = arith.andi %acc, %top : i32
        %full = arith.cmpi eq, %am, %top : i32
        %f64 = arith.extui %full : i1 to i64
        work.reduce_yield %f64
      }
      %all = arith.cmpi ne, %all1, %c0 : i64
      %op = arith.extui %all : i1 to i64
      layout.store %op, %img, @scene_image::@opaque : i64, !llvm.ptr
    }
    return %img : !llvm.ptr
  }

  func.func @scene_image_blank(%w: i64, %h: i64, %opaque: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %ok = arith.andi %wp, %hp : i1
    cf.cond_br %ok, ^alloc, ^none
  ^alloc:
    %hdr = layout.size @scene_image
    %n = arith.muli %w, %h : i64
    %bytes = arith.muli %n, %c4 : i64
    %sz = arith.addi %hdr, %bytes : i64
    %img = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %img, %z : !llvm.ptr
    cf.cond_br %oom, ^none, ^init
  ^init:
    layout.store %c1, %img, @scene_image::@refs : i64, !llvm.ptr
    layout.store %w, %img, @scene_image::@width : i64, !llvm.ptr
    layout.store %h, %img, @scene_image::@height : i64, !llvm.ptr
    %argbf = layout.constant @SCENE_IMAGE_ARGB
    layout.store %argbf, %img, @scene_image::@format : i64, !llvm.ptr
    %op = arith.cmpi ne, %opaque, %c0 : i64
    %opw = arith.extui %op : i1 to i64
    layout.store %opw, %img, @scene_image::@opaque : i64, !llvm.ptr
    return %img : !llvm.ptr
  ^none:
    return %z : !llvm.ptr
  }

  func.func @scene_ycbcr_new(%w: i64, %h: i64, %sx: i64, %sy: i64, %range: i64, %frame: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %sx1 = arith.cmpi uge, %sx, %c1 : i64
    %sx2 = arith.cmpi ule, %sx, %c2 : i64
    %sy1 = arith.cmpi uge, %sy, %c1 : i64
    %sy2 = arith.cmpi ule, %sy, %c2 : i64
    %full = layout.constant @YCBCR_FULL
    %studio = layout.constant @YCBCR_STUDIO
    // Studio range is MPEG-1's: 4:2:0 only (media/yuv.mlir).
    %rf = arith.cmpi eq, %range, %full : i64
    %rs = arith.cmpi eq, %range, %studio : i64
    %x2 = arith.cmpi eq, %sx, %c2 : i64
    %y2 = arith.cmpi eq, %sy, %c2 : i64
    %s420 = arith.andi %x2, %y2 : i1
    %rs420 = arith.andi %rs, %s420 : i1
    %v0 = arith.andi %wp, %hp : i1
    %v1 = arith.andi %sx1, %sx2 : i1
    %v2 = arith.andi %sy1, %sy2 : i1
    %v3 = arith.ori %rf, %rs420 : i1
    %v01 = arith.andi %v0, %v1 : i1
    %v23 = arith.andi %v2, %v3 : i1
    %valid = arith.andi %v01, %v23 : i1
    cf.cond_br %valid, ^alloc, ^none
  ^alloc:
    %sxm = arith.subi %sx, %c1 : i64
    %sym = arith.subi %sy, %c1 : i64
    %wr = arith.addi %w, %sxm : i64
    %hr = arith.addi %h, %sym : i64
    %cw = arith.divui %wr, %sx : i64
    %ch = arith.divui %hr, %sy : i64
    // Strides: luma rows rounded up to 16 samples, chroma rows to 8 (the
    // MPEG-1 converter's vector reads; 2 cs = ys for 4:2:0).
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %m8 = arith.constant -8 : i64
    %m16 = arith.constant -16 : i64
    %w15 = arith.addi %w, %c15 : i64
    %ys = arith.andi %w15, %m16 : i64
    %cw7 = arith.addi %cw, %c7 : i64
    %cs = arith.andi %cw7, %m8 : i64
    %hdr = layout.size @scene_image
    %ny = arith.muli %ys, %h : i64
    %nc = arith.muli %cs, %ch : i64
    %nc2 = arith.muli %nc, %c2 : i64
    %ns = arith.addi %ny, %nc2 : i64
    %sz = arith.addi %hdr, %ns : i64
    %img = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %img, %z : !llvm.ptr
    cf.cond_br %oom, ^none, ^init
  ^init:
    layout.store %c1, %img, @scene_image::@refs : i64, !llvm.ptr
    layout.store %w, %img, @scene_image::@width : i64, !llvm.ptr
    layout.store %h, %img, @scene_image::@height : i64, !llvm.ptr
    layout.store %c1, %img, @scene_image::@opaque : i64, !llvm.ptr
    %fmt = layout.constant @SCENE_IMAGE_YCBCR
    layout.store %fmt, %img, @scene_image::@format : i64, !llvm.ptr
    layout.store %z, %img, @scene_image::@argb : !llvm.ptr, !llvm.ptr
    %empty = layout.constant @SCENE_CONV_EMPTY
    layout.store %empty, %img, @scene_image::@conv : i64, !llvm.ptr
    %cw0 = layout.addr %img, @scene_image::@conv_wait : !llvm.ptr
    llvm.call @wait_init(%cw0) : (!llvm.ptr) -> ()
    %yp = llvm.getelementptr %img[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cbp = llvm.getelementptr %yp[%ny] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %crp = llvm.getelementptr %cbp[%nc] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pl = layout.addr %img, @scene_image::@planes : !llvm.ptr
    layout.store %yp, %pl, @ycbcr::@y : !llvm.ptr, !llvm.ptr
    layout.store %cbp, %pl, @ycbcr::@cb : !llvm.ptr, !llvm.ptr
    layout.store %crp, %pl, @ycbcr::@cr : !llvm.ptr, !llvm.ptr
    layout.store %ys, %pl, @ycbcr::@ys : i64, !llvm.ptr
    layout.store %cs, %pl, @ycbcr::@cs : i64, !llvm.ptr
    layout.store %w, %pl, @ycbcr::@w : i64, !llvm.ptr
    layout.store %h, %pl, @ycbcr::@h : i64, !llvm.ptr
    layout.store %cw, %pl, @ycbcr::@cw : i64, !llvm.ptr
    layout.store %ch, %pl, @ycbcr::@ch : i64, !llvm.ptr
    layout.store %sx, %pl, @ycbcr::@sx : i64, !llvm.ptr
    layout.store %sy, %pl, @ycbcr::@sy : i64, !llvm.ptr
    layout.store %range, %pl, @ycbcr::@range : i64, !llvm.ptr
    %dsz = layout.size @ycbcr
    %cp = llvm.call @memcpy(%frame, %pl, %dsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %img : !llvm.ptr
  ^none:
    return %z : !llvm.ptr
  }

  func.func @scene_image_pixels(%img: !llvm.ptr) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fmt = layout.load %img, @scene_image::@format : !llvm.ptr -> i64
    %argbf = layout.constant @SCENE_IMAGE_ARGB
    %isargb = arith.cmpi eq, %fmt, %argbf : i64
    cf.cond_br %isargb, ^own, ^cached
  ^own:
    %hdr = layout.size @scene_image
    %px = llvm.getelementptr %img[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %px : !llvm.ptr
  ^cached:
    // The convert-once cell (layout: @scene_image::@conv): the first
    // caller converts (ycbcr_to_argb, itself a parallel loop over row
    // bands), concurrent callers (other tiles of the frame) block on the
    // cell's wait object instead of converting the picture again.
    %cp = layout.addr %img, @scene_image::@argb : !llvm.ptr
    %sp = layout.addr %img, @scene_image::@conv : !llvm.ptr
    %wo = layout.addr %img, @scene_image::@conv_wait : !llvm.ptr
    %emptyk = layout.constant @SCENE_CONV_EMPTY
    %busyk = layout.constant @SCENE_CONV_BUSY
    %readyk = layout.constant @SCENE_CONV_READY
    %failk = layout.constant @SCENE_CONV_FAILED
    %st = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %isready = arith.cmpi eq, %st, %readyk : i64
    cf.cond_br %isready, ^ready, ^notready
  ^notready:
    %isempty = arith.cmpi eq, %st, %emptyk : i64
    cf.cond_br %isempty, ^claim, ^settled
  ^claim:
    %res = llvm.cmpxchg %sp, %emptyk, %busyk acq_rel acquire : !llvm.ptr, i64
    %won = llvm.extractvalue %res[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %won, ^convert, ^settled
  ^settled:
    // Busy (another caller converts) or failed: wait for the outcome.
    %v = work.wait %wo
    %c0w = arith.constant 0 : i64
    %ok = arith.cmpi ne, %v, %c0w : i64
    cf.cond_br %ok, ^ready, ^done(%z : !llvm.ptr)
  ^ready:
    %have = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    cf.br ^done(%have : !llvm.ptr)
  ^convert:
    %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
    %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
    %n = arith.muli %w, %h : i64
    %bytes = arith.muli %n, %c4 : i64
    %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %z : !llvm.ptr
    cf.cond_br %oom, ^failed, ^fill
  ^fill:
    %pl = layout.addr %img, @scene_image::@planes : !llvm.ptr
    %rc = llvm.call @ycbcr_to_argb(%pl, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    %conv = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %conv, ^publish, ^freebuf
  ^freebuf:
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^failed
  ^failed:
    // Out of memory or an unconvertible picture: drawn as nothing, by
    // every renderer of this image.
    llvm.store %failk, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %c0f = arith.constant 0 : i64
    work.wake %wo, %c0f
    cf.br ^done(%z : !llvm.ptr)
  ^publish:
    llvm.store %buf, %cp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %readyk, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %c1w = arith.constant 1 : i64
    work.wake %wo, %c1w
    cf.br ^done(%buf : !llvm.ptr)
  ^done(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func private @image_retain(%img: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %img, %z : !llvm.ptr
    scf.if %some {
      %rp = layout.addr %img, @scene_image::@refs : !llvm.ptr
      %old = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    }
    return
  }

  func.func @scene_image_retain(%img: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %img, @scene_image::@refs : !llvm.ptr
    %old = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  func.func @scene_image_release(%img: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %img, %z : !llvm.ptr
    scf.if %some {
      %rp = layout.addr %img, @scene_image::@refs : !llvm.ptr
      %old = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
      %last = arith.cmpi eq, %old, %c1 : i64
      scf.if %last {
        %argb = layout.load %img, @scene_image::@argb : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%argb) : (!llvm.ptr) -> ()
        llvm.call @free(%img) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Drops the references held by the scene's image commands.
  func.func private @release_images(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %c = func.call @cmd(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
      %isimg = arith.cmpi eq, %kind, %c7 : i64
      scf.if %isimg {
        %img = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
        func.call @scene_image_release(%img) : (!llvm.ptr) -> ()
      }
      %c5 = arith.constant 5 : i64
      %istext = arith.cmpi eq, %kind, %c5 : i64
      scf.if %istext {
        %tl = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
        llvm.call @text_layout_release(%tl) : (!llvm.ptr) -> ()
      }
      %c11 = arith.constant 11 : i64
      %ispath = arith.cmpi eq, %kind, %c11 : i64
      scf.if %ispath {
        %sp = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
        llvm.call @scene_path_release(%sp) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- damage --------------------------------------------------------===//

  func.func @scene_damage(%s: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %x0 = arith.maxsi %x, %c0 : i64
    %y0 = arith.maxsi %y, %c0 : i64
    %x1 = arith.minsi %xe, %sw : i64
    %y1 = arith.minsi %ye, %sh : i64
    %hx = arith.cmpi slt, %x0, %x1 : i64
    %hy = arith.cmpi slt, %y0, %y1 : i64
    %some = arith.andi %hx, %hy : i1
    scf.if %some {
      %t = func.call @tracker(%s) : (!llvm.ptr) -> !llvm.ptr
      %dw = arith.subi %x1, %x0 : i64
      %dh = arith.subi %y1, %y0 : i64
      llvm.call @dirty_add(%t, %x0, %y0, %dw, %dh) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  }

  func.func @scene_take_damage(%s: !llvm.ptr, %d: !llvm.ptr) -> i64 {
    %t = func.call @tracker(%s) : (!llvm.ptr) -> !llvm.ptr
    %n = llvm.call @dirty_tiles(%t) : (!llvm.ptr) -> i64
    llvm.call @dirty_merge(%d, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @dirty_clear(%t) : (!llvm.ptr) -> ()
    return %n : i64
  }

  // Damage of command c's bounds, and of the output of every closed
  // effect group around it (a change inside a group changes its whole
  // composited result: blurred, shadowed, faded).
  func.func private @damage_bounds(%s: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    func.call @damage_plain(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    %g0 = layout.load %c, @scene_cmd::@group : !llvm.ptr -> i64
    %e = scf.while (%g = %g0) : (i64) -> i64 {
      %in = arith.cmpi sge, %g, %c0 : i64
      scf.condition(%in) %g : i64
    } do {
    ^bb0(%g: i64):
      %pc = func.call @cmd(%s, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %q = layout.load %pc, @scene_cmd::@p5 : !llvm.ptr -> i64
      %closed = arith.cmpi sge, %q, %c0 : i64
      scf.if %closed {
        %qc = func.call @cmd(%s, %q) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @damage_plain(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %up = layout.load %pc, @scene_cmd::@group : !llvm.ptr -> i64
      scf.yield %up : i64
    }
    return
  }

  // The effect groups around command c after its bounds changed: each
  // closed group's layer and output boxes are recomputed (damaging the
  // old and new output).
  func.func private @regroup(%s: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %g0 = layout.load %c, @scene_cmd::@group : !llvm.ptr -> i64
    %e = scf.while (%g = %g0) : (i64) -> i64 {
      %in = arith.cmpi sge, %g, %c0 : i64
      scf.condition(%in) %g : i64
    } do {
    ^bb0(%g: i64):
      %pc = func.call @cmd(%s, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %q = layout.load %pc, @scene_cmd::@p5 : !llvm.ptr -> i64
      %closed = arith.cmpi sge, %q, %c0 : i64
      scf.if %closed {
        %qc = func.call @cmd(%s, %q) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @damage_plain(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @place(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @damage_plain(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %up = layout.load %pc, @scene_cmd::@group : !llvm.ptr -> i64
      scf.yield %up : i64
    }
    return
  }

  func.func private @damage_plain(%s: !llvm.ptr, %c: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    func.call @scene_damage(%s, %x0, %y0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  //===-- commands ------------------------------------------------------===//

  // Bounds of command c from its kind and parameters (anti-aliased edges
  // reach half a pixel beyond the geometry: one pixel of margin).
  func.func private @set_bounds(%c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %m4 = arith.constant -4 : i64
    %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
    %p0 = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %p1 = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %p2 = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %p3 = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    %p4 = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %p5 = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
    %xe = arith.addi %p0, %p2 : i64
    %ye = arith.addi %p1, %p3 : i64
    cf.switch %kind : i64, [
      default: ^out(%p0, %p1, %xe, %ye : i64, i64, i64, i64),
      3: ^circle,
      4: ^tri,
      5: ^text,
      6: ^line,
      8: ^shadow,
      9: ^clip,
      11: ^path,
      12: ^empty,
      13: ^empty,
      14: ^empty
    ]
  ^empty:
    // Transform and effect pushes and transform pops draw nothing.
    %e0 = arith.constant 0 : i64
    cf.br ^out(%e0, %e0, %e0, %e0 : i64, i64, i64, i64)
  ^path:
    %sp = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %pb0 = layout.load %sp, @scene_path::@bx0 : !llvm.ptr -> i64
    %pb1 = layout.load %sp, @scene_path::@by0 : !llvm.ptr -> i64
    %pb2 = layout.load %sp, @scene_path::@bx1 : !llvm.ptr -> i64
    %pb3 = layout.load %sp, @scene_path::@by1 : !llvm.ptr -> i64
    cf.br ^out(%pb0, %pb1, %pb2, %pb3 : i64, i64, i64, i64)
  ^clip:
    // The shape's kind is in the color word.
    %shape = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    cf.switch %shape : i64, [
      default: ^out(%p0, %p1, %xe, %ye : i64, i64, i64, i64),
      3: ^circle,
      4: ^tri
    ]
  ^circle:
    %r1 = arith.addi %p2, %c1 : i64
    %cx0 = arith.subi %p0, %r1 : i64
    %cy0 = arith.subi %p1, %r1 : i64
    %cx1 = arith.addi %p0, %r1 : i64
    %cy1 = arith.addi %p1, %r1 : i64
    cf.br ^out(%cx0, %cy0, %cx1, %cy1 : i64, i64, i64, i64)
  ^tri:
    %mnx0 = arith.minsi %p0, %p2 : i64
    %mnx = arith.minsi %mnx0, %p4 : i64
    %mny0 = arith.minsi %p1, %p3 : i64
    %mny = arith.minsi %mny0, %p5 : i64
    %mxx0 = arith.maxsi %p0, %p2 : i64
    %mxx = arith.maxsi %mxx0, %p4 : i64
    %mxy0 = arith.maxsi %p1, %p3 : i64
    %mxy = arith.maxsi %mxy0, %p5 : i64
    %tx0 = arith.subi %mnx, %c1 : i64
    %ty0 = arith.subi %mny, %c1 : i64
    %tx1 = arith.addi %mxx, %c1 : i64
    %ty1 = arith.addi %mxy, %c1 : i64
    cf.br ^out(%tx0, %ty0, %tx1, %ty1 : i64, i64, i64, i64)
  ^text:
    // The layout's extent.
    %tl = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %one = arith.constant 1 : i64
    %wh = llvm.alloca %one x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %hp = llvm.getelementptr %wh[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.call @text_layout_size(%tl, %wh, %hp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %tw = llvm.load %wh : !llvm.ptr -> i64
    %th = llvm.load %hp : !llvm.ptr -> i64
    // Ink may leave the line boxes (accents, marks, negative bearings):
    // one em of margin on every side.
    %em = layout.load %tl, @text_layout::@px : !llvm.ptr -> i64
    %ix0 = arith.subi %p0, %em : i64
    %iy0 = arith.subi %p1, %em : i64
    %ex0 = arith.addi %p0, %tw : i64
    %ey0 = arith.addi %p1, %th : i64
    %ex = arith.addi %ex0, %em : i64
    %ey = arith.addi %ey0, %em : i64
    cf.br ^out(%ix0, %iy0, %ex, %ey : i64, i64, i64, i64)
  ^line:
    // The end pixels [min, max] and one pixel of anti-aliasing around.
    %lx0 = arith.minsi %p0, %p2 : i64
    %ly0 = arith.minsi %p1, %p3 : i64
    %lx1 = arith.maxsi %p0, %p2 : i64
    %ly1 = arith.maxsi %p1, %p3 : i64
    %bx0 = arith.subi %lx0, %c1 : i64
    %by0 = arith.subi %ly0, %c1 : i64
    %bx1 = arith.addi %lx1, %c2 : i64
    %by1 = arith.addi %ly1, %c2 : i64
    cf.br ^out(%bx0, %by0, %bx1, %by1 : i64, i64, i64, i64)
  ^shadow:
    // An empty rect casts nothing: empty bounds.
    %e00 = arith.constant 0 : i64
    %swp = arith.cmpi sgt, %p2, %e00 : i64
    %shp = arith.cmpi sgt, %p3, %e00 : i64
    %sne = arith.andi %swp, %shp : i1
    cf.cond_br %sne, ^shadow2, ^out(%e00, %e00, %e00, %e00 : i64, i64, i64, i64)
  ^shadow2:
    // P = 12 r each way; the extent rounded up to a multiple of 4 (two
    // mip levels).
    %pad = arith.muli %p5, %c12 : i64
    %sx0 = arith.subi %p0, %pad : i64
    %sy0 = arith.subi %p1, %pad : i64
    %pad2 = arith.addi %pad, %pad : i64
    %sw0 = arith.addi %p2, %pad2 : i64
    %sh0 = arith.addi %p3, %pad2 : i64
    %sw3 = arith.addi %sw0, %c3 : i64
    %sh3 = arith.addi %sh0, %c3 : i64
    %sw = arith.andi %sw3, %m4 : i64
    %sh = arith.andi %sh3, %m4 : i64
    %sx1 = arith.addi %sx0, %sw : i64
    %sy1 = arith.addi %sy0, %sh : i64
    cf.br ^out(%sx0, %sy0, %sx1, %sy1 : i64, i64, i64, i64)
  ^out(%bx: i64, %by: i64, %bxe: i64, %bye: i64):
    layout.store %bx, %c, @scene_cmd::@x0 : i64, !llvm.ptr
    layout.store %by, %c, @scene_cmd::@y0 : i64, !llvm.ptr
    layout.store %bxe, %c, @scene_cmd::@x1 : i64, !llvm.ptr
    layout.store %bye, %c, @scene_cmd::@y1 : i64, !llvm.ptr
    func.call @set_opaque(%c) : (!llvm.ptr) -> ()
    return
  }

  // The opaque box of command c (header); empty is {0, 0, 0, 0}.
  func.func private @set_opaque(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
    %color = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %x = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %y = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %w = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %h = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    %rad = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %img = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %scope = layout.load %c, @scene_cmd::@scope : !llvm.ptr -> i64
    %grp = layout.load %c, @scene_cmd::@group : !llvm.ptr -> i64
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %alpha = arith.shrui %color, %c24 : i64
    %opq = arith.cmpi eq, %alpha, %c255 : i64
    %unclipped = arith.cmpi slt, %scope, %c0 : i64
    %ungrouped = arith.cmpi slt, %grp, %c0 : i64
    %free = arith.andi %unclipped, %ungrouped : i1
    %solid = arith.andi %opq, %free : i1
    cf.switch %kind : i64, [
      default: ^none,
      1: ^rect,
      2: ^rrect,
      7: ^image
    ]
  ^rect:
    cf.cond_br %solid, ^box(%x, %y, %xe, %ye : i64, i64, i64, i64), ^none
  ^rrect:
    %m = arith.minsi %w, %h : i64
    %mh = arith.divsi %m, %c2 : i64
    %r0 = arith.maxsi %rad, %c0 : i64
    %r = arith.minsi %r0, %mh : i64
    %r2 = arith.muli %r, %c2 : i64
    %hb = arith.subi %h, %r2 : i64
    %wb = arith.subi %w, %r2 : i64
    %areah = arith.muli %w, %hb : i64
    %areav = arith.muli %wb, %h : i64
    %wide = arith.cmpi sge, %areah, %areav : i64
    %yr = arith.addi %y, %r : i64
    %yer = arith.subi %ye, %r : i64
    %xr = arith.addi %x, %r : i64
    %xer = arith.subi %xe, %r : i64
    %ax0 = arith.select %wide, %x, %xr : i64
    %ay0 = arith.select %wide, %yr, %y : i64
    %ax1 = arith.select %wide, %xe, %xer : i64
    %ay1 = arith.select %wide, %yer, %ye : i64
    cf.cond_br %solid, ^box(%ax0, %ay0, %ax1, %ay1 : i64, i64, i64, i64), ^none
  ^image:
    %z = llvm.mlir.zero : !llvm.ptr
    %have0 = llvm.icmp "ne" %img, %z : !llvm.ptr
    %have = arith.andi %have0, %solid : i1
    cf.cond_br %have, ^image2, ^none
  ^image2:
    %op = layout.load %img, @scene_image::@opaque : !llvm.ptr -> i64
    %isop = arith.cmpi eq, %op, %c1 : i64
    cf.cond_br %isop, ^box(%x, %y, %xe, %ye : i64, i64, i64, i64), ^none
  ^none:
    cf.br ^box(%c0, %c0, %c0, %c0 : i64, i64, i64, i64)
  ^box(%o0: i64, %o1: i64, %o2: i64, %o3: i64):
    // An empty box is stored as {0, 0, 0, 0}.
    %e0 = arith.cmpi sge, %o0, %o2 : i64
    %e1 = arith.cmpi sge, %o1, %o3 : i64
    %empty = arith.ori %e0, %e1 : i1
    %q0 = arith.select %empty, %c0, %o0 : i64
    %q1 = arith.select %empty, %c0, %o1 : i64
    %q2 = arith.select %empty, %c0, %o2 : i64
    %q3 = arith.select %empty, %c0, %o3 : i64
    layout.store %q0, %c, @scene_cmd::@ox0 : i64, !llvm.ptr
    layout.store %q1, %c, @scene_cmd::@oy0 : i64, !llvm.ptr
    layout.store %q2, %c, @scene_cmd::@ox1 : i64, !llvm.ptr
    layout.store %q3, %c, @scene_cmd::@oy1 : i64, !llvm.ptr
    return
  }

  // Bounds (and opaque box) of command c, cut to its scope's bounds.
  func.func private @place(%s: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c15 = arith.constant 15 : i64
    %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
    %ispop = arith.cmpi eq, %kind, %c15 : i64
    scf.if %ispop {
      func.call @fx_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @set_bounds(%c) : (!llvm.ptr) -> ()
    }
    %scope = layout.load %c, @scene_cmd::@scope : !llvm.ptr -> i64
    %inside = arith.cmpi sge, %scope, %c0 : i64
    scf.if %inside {
      %p = func.call @cmd(%s, %scope) : (!llvm.ptr, i64) -> !llvm.ptr
      %px0 = layout.load %p, @scene_cmd::@x0 : !llvm.ptr -> i64
      %py0 = layout.load %p, @scene_cmd::@y0 : !llvm.ptr -> i64
      %px1 = layout.load %p, @scene_cmd::@x1 : !llvm.ptr -> i64
      %py1 = layout.load %p, @scene_cmd::@y1 : !llvm.ptr -> i64
      %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
      %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
      %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
      %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
      %a0 = arith.maxsi %x0, %px0 : i64
      %b0 = arith.maxsi %y0, %py0 : i64
      %a1a = arith.minsi %x1, %px1 : i64
      %b1a = arith.minsi %y1, %py1 : i64
      %a1 = arith.maxsi %a1a, %a0 : i64
      %b1 = arith.maxsi %b1a, %b0 : i64
      layout.store %a0, %c, @scene_cmd::@x0 : i64, !llvm.ptr
      layout.store %b0, %c, @scene_cmd::@y0 : i64, !llvm.ptr
      layout.store %a1, %c, @scene_cmd::@x1 : i64, !llvm.ptr
      layout.store %b1, %c, @scene_cmd::@y1 : i64, !llvm.ptr
    }
    return
  }

  func.func private @add(%s: !llvm.ptr, %kind: i64, %color: i64, %p0: i64, %p1: i64, %p2: i64, %p3: i64, %p4: i64, %p5: i64, %aux: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %enospc = arith.constant -28 : i64
    %einval = arith.constant -22 : i64
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %cap = layout.load %s, @scene::@capacity : !llvm.ptr -> i64
    %room = arith.cmpi slt, %n, %cap : i64
    cf.cond_br %room, ^xf, ^full
  ^xf:
    // Inside a transform, shapes, lines and images become paths of the
    // transformed geometry; text and drop shadows are not transformable.
    %xt = layout.load %s, @scene::@xform_top : !llvm.ptr -> i64
    %inx = arith.cmpi sge, %xt, %c0 : i64
    %k1 = arith.cmpi sge, %kind, %c1 : i64
    %k7 = arith.cmpi sle, %kind, %c7 : i64
    %k17 = arith.andi %k1, %k7 : i1
    %istext = arith.cmpi eq, %kind, %c5 : i64
    %notext = arith.xori %istext, %k17 : i1
    %shape = arith.andi %inx, %notext : i1
    %isshadow = arith.cmpi eq, %kind, %c8 : i64
    %nt = arith.ori %istext, %isshadow : i1
    %refuse = arith.andi %inx, %nt : i1
    cf.cond_br %refuse, ^bad, ^conv
  ^conv:
    cf.cond_br %shape, ^topath, ^add
  ^topath:
    %rp = func.call @shape_add(%s, %kind, %color, %p0, %p1, %p2, %p3, %p4, %p5, %aux) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %rp : i64
  ^bad:
    return %einval : i64
  ^add:
    %c = func.call @cmd(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %kind, %c, @scene_cmd::@kind : i64, !llvm.ptr
    layout.store %color, %c, @scene_cmd::@color : i64, !llvm.ptr
    layout.store %p0, %c, @scene_cmd::@p0 : i64, !llvm.ptr
    layout.store %p1, %c, @scene_cmd::@p1 : i64, !llvm.ptr
    layout.store %p2, %c, @scene_cmd::@p2 : i64, !llvm.ptr
    layout.store %p3, %c, @scene_cmd::@p3 : i64, !llvm.ptr
    layout.store %p4, %c, @scene_cmd::@p4 : i64, !llvm.ptr
    layout.store %p5, %c, @scene_cmd::@p5 : i64, !llvm.ptr
    layout.store %aux, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
    %top = layout.load %s, @scene::@clip_top : !llvm.ptr -> i64
    layout.store %top, %c, @scene_cmd::@scope : i64, !llvm.ptr
    %gtop = layout.load %s, @scene::@group_top : !llvm.ptr -> i64
    layout.store %xt, %c, @scene_cmd::@xform : i64, !llvm.ptr
    layout.store %gtop, %c, @scene_cmd::@group : i64, !llvm.ptr
    %none = arith.constant -1 : i64
    layout.store %none, %c, @scene_cmd::@outer : i64, !llvm.ptr
    func.call @place(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %s, @scene::@count : i64, !llvm.ptr
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return %n : i64
  ^full:
    return %enospc : i64
  }

  func.func @scene_add_rect(%s: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %color: i64) -> i64 {
    %k = arith.constant 1 : i64
    %z = arith.constant 0 : i64
    %np = llvm.mlir.zero : !llvm.ptr
    %r = func.call @add(%s, %k, %color, %x, %y, %w, %h, %z, %z, %np) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @scene_add_round_rect(%s: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %rad: i64, %color: i64) -> i64 {
    %k = arith.constant 2 : i64
    %z = arith.constant 0 : i64
    %np = llvm.mlir.zero : !llvm.ptr
    %r = func.call @add(%s, %k, %color, %x, %y, %w, %h, %rad, %z, %np) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @scene_add_circle(%s: !llvm.ptr, %cx: i64, %cy: i64, %rad: i64, %color: i64) -> i64 {
    %k = arith.constant 3 : i64
    %z = arith.constant 0 : i64
    %np = llvm.mlir.zero : !llvm.ptr
    %r = func.call @add(%s, %k, %color, %cx, %cy, %rad, %z, %z, %z, %np) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @scene_add_triangle(%s: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %x2: i64, %y2: i64, %color: i64) -> i64 {
    %k = arith.constant 4 : i64
    %np = llvm.mlir.zero : !llvm.ptr
    %r = func.call @add(%s, %k, %color, %x0, %y0, %x1, %y1, %x2, %y2, %np) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @scene_add_text(%s: !llvm.ptr, %x: i64, %y: i64, %str: !llvm.ptr, %len: i64, %face: i64, %px: i64, %lh: i64, %width: i64, %color: i64) -> i64 {
    %k = arith.constant 5 : i64
    %z = arith.constant 0 : i64
    %auto = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %nface = layout.constant @FACE_COUNT
    %np = llvm.mlir.zero : !llvm.ptr
    %a0 = arith.cmpi sge, %face, %z : i64
    %a1 = arith.cmpi slt, %face, %nface : i64
    %a2 = arith.cmpi sgt, %px, %z : i64
    %a3 = arith.cmpi sge, %lh, %z : i64
    %a4 = arith.cmpi sge, %width, %z : i64
    %a5 = arith.cmpi sge, %len, %z : i64
    %a01 = arith.andi %a0, %a1 : i1
    %a23 = arith.andi %a2, %a3 : i1
    %a45 = arith.andi %a4, %a5 : i1
    %a03 = arith.andi %a01, %a23 : i1
    %valid = arith.andi %a03, %a45 : i1
    cf.cond_br %valid, ^layout, ^bad
  ^bad:
    return %einval : i64
  ^layout:
    %tl = llvm.call @text_layout_new(%str, %len, %face, %px, %lh, %width, %auto, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %tl, %np : !llvm.ptr
    cf.cond_br %ok, ^add, ^nomem
  ^add:
    %r = func.call @add(%s, %k, %color, %x, %y, %z, %z, %z, %z, %tl) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %added = arith.cmpi sge, %r, %z : i64
    scf.if %added {
    } else {
      llvm.call @text_layout_release(%tl) : (!llvm.ptr) -> ()
    }
    return %r : i64
  ^nomem:
    return %enomem : i64
  }

  func.func @scene_set_text(%s: !llvm.ptr, %id: i64, %str: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c5, %c5) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %z : !llvm.ptr
    cf.cond_br %ok, ^diff, ^bad
  ^diff:
    // The edit: the bytes between the common prefix and suffix.
    %old = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %ot = layout.load %old, @text_layout::@text : !llvm.ptr -> !llvm.ptr
    %on = layout.load %old, @text_layout::@len : !llvm.ptr -> i64
    %mn = arith.minsi %on, %len : i64
    %pre = scf.while (%i = %c0) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %mn : i64
      %same = scf.if %in -> (i1) {
        %pa = llvm.getelementptr %ot[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pb = llvm.getelementptr %str[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a = llvm.load %pa : !llvm.ptr -> i8
        %b = llvm.load %pb : !llvm.ptr -> i8
        %e = arith.cmpi eq, %a, %b : i8
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%same) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %room = arith.subi %mn, %pre : i64
    %suf = scf.while (%k = %c0) : (i64) -> i64 {
      %in = arith.cmpi slt, %k, %room : i64
      %same = scf.if %in -> (i1) {
        %ia0 = arith.subi %on, %k : i64
        %ia = arith.subi %ia0, %c1 : i64
        %ib0 = arith.subi %len, %k : i64
        %ib = arith.subi %ib0, %c1 : i64
        %pa = llvm.getelementptr %ot[%ia] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pb = llvm.getelementptr %str[%ib] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a = llvm.load %pa : !llvm.ptr -> i8
        %b = llvm.load %pb : !llvm.ptr -> i8
        %e = arith.cmpi eq, %a, %b : i8
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%same) %k : i64
    } do {
    ^bb0(%k: i64):
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1 : i64
    }
    %d0 = arith.subi %on, %pre : i64
    %del = arith.subi %d0, %suf : i64
    %i0 = arith.subi %len, %pre : i64
    %ilen = arith.subi %i0, %suf : i64
    %ins = llvm.getelementptr %str[%pre] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nl = llvm.call @text_layout_edit(%old, %pre, %del, %ins, %ilen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
    %nok = llvm.icmp "ne" %nl, %z : !llvm.ptr
    cf.cond_br %nok, ^set, ^nomem
  ^set:
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %nl, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
    llvm.call @text_layout_release(%old) : (!llvm.ptr) -> ()
    func.call @place(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @regroup(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^nomem:
    return %enomem : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_set_selection(%s: !llvm.ptr, %id: i64, %start: i64, %end: i64, %color: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c5, %c5) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %z : !llvm.ptr
    cf.cond_br %ok, ^set, ^bad
  ^set:
    layout.store %start, %c, @scene_cmd::@p2 : i64, !llvm.ptr
    layout.store %end, %c, @scene_cmd::@p3 : i64, !llvm.ptr
    layout.store %color, %c, @scene_cmd::@p4 : i64, !llvm.ptr
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_text_layout(%s: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %c5 = arith.constant 5 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c5, %c5) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %z : !llvm.ptr
    %l = scf.if %ok -> (!llvm.ptr) {
      %a = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
      scf.yield %a : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %l : !llvm.ptr
  }

  func.func @scene_set_origin(%s: !llvm.ptr, %id: i64, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c5, %c5) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %z : !llvm.ptr
    cf.cond_br %ok, ^set, ^bad
  ^set:
    // p2, p3 (the selection) stay.
    %p2 = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %p3 = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    func.call @set_p4(%s, %c, %x, %y, %p2, %p3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_add_line(%s: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %color: i64) -> i64 {
    %k = arith.constant 6 : i64
    %z = arith.constant 0 : i64
    %np = llvm.mlir.zero : !llvm.ptr
    %r = func.call @add(%s, %k, %color, %x0, %y0, %x1, %y1, %z, %z, %np) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @scene_add_image(%s: !llvm.ptr, %img: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %k = arith.constant 7 : i64
    %z = arith.constant 0 : i64
    %full = arith.constant 0xFF000000 : i64
    %r = func.call @add(%s, %k, %full, %x, %y, %w, %h, %z, %z, %img) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %r, %z : i64
    scf.if %ok {
      // Under a transform the command is a path holding its own
      // reference.
      %c = func.call @cmd(%s, %r) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
      %isimg = arith.cmpi eq, %kind, %k : i64
      scf.if %isimg {
        func.call @image_retain(%img) : (!llvm.ptr) -> ()
      }
    }
    return %r : i64
  }
  func.func @scene_add_shadow(%s: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %rad: i64, %blur: i64, %color: i64) -> i64 {
    %k = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %np = llvm.mlir.zero : !llvm.ptr
    %lo = arith.cmpi sge, %blur, %c1 : i64
    %hi = arith.cmpi sle, %blur, %c10 : i64
    %ok = arith.andi %lo, %hi : i1
    cf.cond_br %ok, ^add, ^bad
  ^add:
    %r = func.call @add(%s, %k, %color, %x, %y, %w, %h, %rad, %blur, %np) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_push_clip(%s: !llvm.ptr, %kind: i64, %p0: i64, %p1: i64, %p2: i64, %p3: i64, %p4: i64, %p5: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %einval = arith.constant -22 : i64
    %np = llvm.mlir.zero : !llvm.ptr
    %depth = layout.load %s, @scene::@clip_depth : !llvm.ptr -> i64
    %k0 = arith.cmpi sge, %kind, %c1 : i64
    %k1 = arith.cmpi sle, %kind, %c4 : i64
    %room0 = arith.cmpi slt, %depth, %c8 : i64
    %nroom = func.call @nest_room(%s) : (!llvm.ptr) -> i1
    %room = arith.andi %room0, %nroom : i1
    %k01 = arith.andi %k0, %k1 : i1
    %ok = arith.andi %k01, %room : i1
    cf.cond_br %ok, ^add, ^bad
  ^add:
    %id = func.call @add(%s, %c9, %kind, %p0, %p1, %p2, %p3, %p4, %p5, %np) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    %added = arith.cmpi sge, %id, %c0 : i64
    scf.if %added {
      %d1 = arith.addi %depth, %c1 : i64
      layout.store %d1, %s, @scene::@clip_depth : i64, !llvm.ptr
      layout.store %id, %s, @scene::@clip_top : i64, !llvm.ptr
      func.call @open(%s, %id) : (!llvm.ptr, i64) -> ()
    }
    return %id : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_pop_clip(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %np = llvm.mlir.zero : !llvm.ptr
    %depth = layout.load %s, @scene::@clip_depth : !llvm.ptr -> i64
    %c9 = arith.constant 9 : i64
    %innermost = func.call @open_is(%s, %c9) : (!llvm.ptr, i64) -> i1
    cf.cond_br %innermost, ^add, ^bad
  ^add:
    %top = layout.load %s, @scene::@clip_top : !llvm.ptr -> i64
    %p = func.call @cmd(%s, %top) : (!llvm.ptr, i64) -> !llvm.ptr
    %x0 = layout.load %p, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %p, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %p, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %p, @scene_cmd::@y1 : !llvm.ptr -> i64
    %up = layout.load %p, @scene_cmd::@scope : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    %id = func.call @add(%s, %c10, %c0, %x0, %y0, %w, %h, %top, %c0, %np) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %added = arith.cmpi sge, %id, %c0 : i64
    scf.if %added {
      %d1 = arith.subi %depth, %c1 : i64
      layout.store %d1, %s, @scene::@clip_depth : i64, !llvm.ptr
      layout.store %up, %s, @scene::@clip_top : i64, !llvm.ptr
      func.call @close(%s, %top) : (!llvm.ptr, i64) -> ()
    }
    return %id : i64
  ^bad:
    return %einval : i64
  }


  //===-- groups: nesting ---------------------------------------------------===//

  // Whether another group may open (SCENE_NEST_MAX in all).
  func.func private @nest_room(%s: !llvm.ptr) -> i1 {
    %n = layout.load %s, @scene::@nest : !llvm.ptr -> i64
    %mx = layout.constant @SCENE_NEST_MAX
    %r = arith.cmpi slt, %n, %mx : i64
    return %r : i1
  }
  // Push id is now the innermost open group.
  func.func private @open(%s: !llvm.ptr, %id: i64) {
    %c1 = arith.constant 1 : i64
    %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %top = layout.load %s, @scene::@open_top : !llvm.ptr -> i64
    layout.store %top, %c, @scene_cmd::@outer : i64, !llvm.ptr
    layout.store %id, %s, @scene::@open_top : i64, !llvm.ptr
    %n = layout.load %s, @scene::@nest : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %s, @scene::@nest : i64, !llvm.ptr
    return
  }
  // Push id (the innermost open group) closes.
  func.func private @close(%s: !llvm.ptr, %id: i64) {
    %c1 = arith.constant 1 : i64
    %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %up = layout.load %c, @scene_cmd::@outer : !llvm.ptr -> i64
    layout.store %up, %s, @scene::@open_top : i64, !llvm.ptr
    %n = layout.load %s, @scene::@nest : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %s, @scene::@nest : i64, !llvm.ptr
    return
  }
  // Whether the innermost open group is a push of kind k.
  func.func private @open_is(%s: !llvm.ptr, %k: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %top = layout.load %s, @scene::@open_top : !llvm.ptr -> i64
    %some = arith.cmpi sge, %top, %c0 : i64
    %r = scf.if %some -> (i1) {
      %c = func.call @cmd(%s, %top) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
      %e = arith.cmpi eq, %kind, %k : i64
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  //===-- transforms and paths ----------------------------------------------===//

  func.func private @f64of(%v: i64) -> f64 {
    %f = arith.bitcast %v : i64 to f64
    return %f : f64
  }
  func.func private @bitsof(%v: f64) -> i64 {
    %i = arith.bitcast %v : f64 to i64
    return %i : i64
  }

  // The matrix of transform push x composed with every enclosing one
  // (device = outermost o ... o x), into m[6] (identity when x < 0).
  func.func private @matrix_of(%s: !llvm.ptr, %x: i64, %m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1.0 : f64
    %zf = arith.constant 0.0 : f64
    %r:7 = scf.while (%id = %x, %a = %one, %b = %zf, %c = %zf, %d = %one, %e = %zf, %f = %zf) : (i64, f64, f64, f64, f64, f64, f64) -> (i64, f64, f64, f64, f64, f64, f64) {
      %in = arith.cmpi sge, %id, %c0 : i64
      scf.condition(%in) %id, %a, %b, %c, %d, %e, %f : i64, f64, f64, f64, f64, f64, f64
    } do {
    ^bb0(%id: i64, %a: f64, %b: f64, %c: f64, %d: f64, %e: f64, %f: f64):
      %pc = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %w0 = layout.load %pc, @scene_cmd::@p0 : !llvm.ptr -> i64
      %w1 = layout.load %pc, @scene_cmd::@p1 : !llvm.ptr -> i64
      %w2 = layout.load %pc, @scene_cmd::@p2 : !llvm.ptr -> i64
      %w3 = layout.load %pc, @scene_cmd::@p3 : !llvm.ptr -> i64
      %w4 = layout.load %pc, @scene_cmd::@p4 : !llvm.ptr -> i64
      %w5 = layout.load %pc, @scene_cmd::@p5 : !llvm.ptr -> i64
      %la = func.call @f64of(%w0) : (i64) -> f64
      %lb = func.call @f64of(%w1) : (i64) -> f64
      %lc = func.call @f64of(%w2) : (i64) -> f64
      %ld = func.call @f64of(%w3) : (i64) -> f64
      %le = func.call @f64of(%w4) : (i64) -> f64
      %lf = func.call @f64of(%w5) : (i64) -> f64
      // L o M.
      %a0 = arith.mulf %la, %a : f64
      %a1 = arith.mulf %lc, %b : f64
      %na = arith.addf %a0, %a1 : f64
      %b0 = arith.mulf %lb, %a : f64
      %b1 = arith.mulf %ld, %b : f64
      %nb = arith.addf %b0, %b1 : f64
      %c0f = arith.mulf %la, %c : f64
      %c1f = arith.mulf %lc, %d : f64
      %nc = arith.addf %c0f, %c1f : f64
      %d0 = arith.mulf %lb, %c : f64
      %d1 = arith.mulf %ld, %d : f64
      %nd = arith.addf %d0, %d1 : f64
      %e0 = arith.mulf %la, %e : f64
      %e1 = arith.mulf %lc, %f : f64
      %e2 = arith.addf %e0, %e1 : f64
      %ne = arith.addf %e2, %le : f64
      %f0 = arith.mulf %lb, %e : f64
      %f1 = arith.mulf %ld, %f : f64
      %f2 = arith.addf %f0, %f1 : f64
      %nf = arith.addf %f2, %lf : f64
      %up = layout.load %pc, @scene_cmd::@xform : !llvm.ptr -> i64
      scf.yield %up, %na, %nb, %nc, %nd, %ne, %nf : i64, f64, f64, f64, f64, f64, f64
    }
    llvm.store %r#1, %m : f64, !llvm.ptr
    %m1 = llvm.getelementptr %m[1] : (!llvm.ptr) -> !llvm.ptr, f64
    %m2 = llvm.getelementptr %m[2] : (!llvm.ptr) -> !llvm.ptr, f64
    %m3 = llvm.getelementptr %m[3] : (!llvm.ptr) -> !llvm.ptr, f64
    %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, f64
    %m5 = llvm.getelementptr %m[5] : (!llvm.ptr) -> !llvm.ptr, f64
    llvm.store %r#2, %m1 : f64, !llvm.ptr
    llvm.store %r#3, %m2 : f64, !llvm.ptr
    llvm.store %r#4, %m3 : f64, !llvm.ptr
    llvm.store %r#5, %m4 : f64, !llvm.ptr
    llvm.store %r#6, %m5 : f64, !llvm.ptr
    return
  }

  // A path command of source src under the current transform.
  func.func private @add_path_cmd(%s: !llvm.ptr, %src: !llvm.ptr, %style: i64, %width: f64, %img: !llvm.ptr, %ix: f64, %iy: f64, %iw: f64, %ih: f64, %color: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %enospc = arith.constant -28 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %cap = layout.load %s, @scene::@capacity : !llvm.ptr -> i64
    %room = arith.cmpi slt, %n, %cap : i64
    cf.cond_br %room, ^build, ^full
  ^build:
    %m = llvm.alloca %c1 x !llvm.array<6 x f64> : (i64) -> !llvm.ptr
    %xt = layout.load %s, @scene::@xform_top : !llvm.ptr -> i64
    func.call @matrix_of(%s, %xt, %m) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %sp = llvm.call @scene_path_new(%src, %style, %width, %img, %ix, %iy, %iw, %ih, %m) : (!llvm.ptr, i64, f64, !llvm.ptr, f64, f64, f64, f64, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %sp, %z : !llvm.ptr
    cf.cond_br %none, ^fail, ^add
  ^fail:
    // Bad arguments, or no memory for the segments.
    %hsrc = llvm.icmp "ne" %src, %z : !llvm.ptr
    %r0 = arith.select %hsrc, %enomem, %einval : i64
    return %r0 : i64
  ^add:
    %np = arith.constant 0 : i64
    %id = func.call @add_raw(%s, %c11, %color, %sp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %id : i64
  ^full:
    return %enospc : i64
  }

  // Appends a command of kind k with aux and no parameters (no
  // transform conversion: k is a path, transform or effect command).
  func.func private @add_raw(%s: !llvm.ptr, %k: i64, %color: i64, %aux: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %cap = layout.load %s, @scene::@capacity : !llvm.ptr -> i64
    %room = arith.cmpi slt, %n, %cap : i64
    cf.cond_br %room, ^add, ^full
  ^add:
    %c = func.call @cmd(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %csz = layout.size @scene_cmd
    %zb = arith.constant 0 : i8
    %zz = llvm.call @memset(%c, %zb, %csz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %k, %c, @scene_cmd::@kind : i64, !llvm.ptr
    layout.store %color, %c, @scene_cmd::@color : i64, !llvm.ptr
    layout.store %aux, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
    %top = layout.load %s, @scene::@clip_top : !llvm.ptr -> i64
    %xt = layout.load %s, @scene::@xform_top : !llvm.ptr -> i64
    %gt = layout.load %s, @scene::@group_top : !llvm.ptr -> i64
    %none = arith.constant -1 : i64
    layout.store %top, %c, @scene_cmd::@scope : i64, !llvm.ptr
    layout.store %xt, %c, @scene_cmd::@xform : i64, !llvm.ptr
    layout.store %gt, %c, @scene_cmd::@group : i64, !llvm.ptr
    layout.store %none, %c, @scene_cmd::@outer : i64, !llvm.ptr
    func.call @place(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %s, @scene::@count : i64, !llvm.ptr
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return %n : i64
  ^full:
    return %enospc : i64
  }

  func.func private @f32of(%v: i64) -> f32 {
    %f = arith.sitofp %v : i64 to f32
    return %f : f32
  }

  // The rectangle path (x, y, w, h) into p.
  func.func private @rect_path(%p: !llvm.ptr, %x: f32, %y: f32, %w: f32, %h: f32) {
    %xe = arith.addf %x, %w : f32
    %ye = arith.addf %y, %h : f32
    %a = llvm.call @path_move_to(%p, %x, %y) : (!llvm.ptr, f32, f32) -> i64
    %b = llvm.call @path_line_to(%p, %xe, %y) : (!llvm.ptr, f32, f32) -> i64
    %c = llvm.call @path_line_to(%p, %xe, %ye) : (!llvm.ptr, f32, f32) -> i64
    %d = llvm.call @path_line_to(%p, %x, %ye) : (!llvm.ptr, f32, f32) -> i64
    %e = llvm.call @path_close(%p) : (!llvm.ptr) -> i64
    return
  }

  // Shape command kind (1 rect, 2 round rect, 3 circle, 4 triangle, 6
  // line, 7 image) with its parameters, added as a path under the current
  // transform: rounded corners and circles as cubic Béziers with the
  // control distance 0.5522847 r (the standard four-arc circle), a line
  // as a 1-pixel stroke between its end pixels' centres, an image as its
  // rectangle painted with the image.
  func.func private @shape_add(%s: !llvm.ptr, %kind: i64, %color: i64, %p0: i64, %p1: i64, %p2: i64, %p3: i64, %p4: i64, %p5: i64, %aux: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %zf = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %k = arith.constant 0.5522847498307936 : f32
    %hf = arith.constant 0.5 : f32
    %p = llvm.call @path_new() : () -> !llvm.ptr
    %nop = llvm.icmp "eq" %p, %z : !llvm.ptr
    cf.cond_br %nop, ^oom, ^build
  ^oom:
    return %enomem : i64
  ^build:
    %x = func.call @f32of(%p0) : (i64) -> f32
    %y = func.call @f32of(%p1) : (i64) -> f32
    %w = func.call @f32of(%p2) : (i64) -> f32
    %h = func.call @f32of(%p3) : (i64) -> f32
    %q4 = func.call @f32of(%p4) : (i64) -> f32
    %q5 = func.call @f32of(%p5) : (i64) -> f32
    %fill = layout.constant @PATH_FILL_NONZERO
    %stroke = layout.constant @PATH_STROKE
    cf.switch %kind : i64, [
      default: ^rect,
      2: ^rrect,
      3: ^circle,
      4: ^tri,
      6: ^line
    ]
  ^rect:
    func.call @rect_path(%p, %x, %y, %w, %h) : (!llvm.ptr, f32, f32, f32, f32) -> ()
    cf.br ^add(%fill, %zf : i64, f64)
  ^rrect:
    %mn = arith.minimumf %w, %h : f32
    %mh = arith.mulf %mn, %hf : f32
    %zr = arith.constant 0.0 : f32
    %r0 = arith.maximumf %q4, %zr : f32
    %rr = arith.minimumf %r0, %mh : f32
    %kr = arith.mulf %rr, %k : f32
    %xe = arith.addf %x, %w : f32
    %ye = arith.addf %y, %h : f32
    %xr = arith.addf %x, %rr : f32
    %yr = arith.addf %y, %rr : f32
    %xer = arith.subf %xe, %rr : f32
    %yer = arith.subf %ye, %rr : f32
    %xrk = arith.subf %xr, %kr : f32
    %yrk = arith.subf %yr, %kr : f32
    %xerk = arith.addf %xer, %kr : f32
    %yerk = arith.addf %yer, %kr : f32
    %a0 = llvm.call @path_move_to(%p, %xr, %y) : (!llvm.ptr, f32, f32) -> i64
    %a1 = llvm.call @path_line_to(%p, %xer, %y) : (!llvm.ptr, f32, f32) -> i64
    %a2 = llvm.call @path_cubic_to(%p, %xerk, %y, %xe, %yrk, %xe, %yr) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %a3 = llvm.call @path_line_to(%p, %xe, %yer) : (!llvm.ptr, f32, f32) -> i64
    %a4 = llvm.call @path_cubic_to(%p, %xe, %yerk, %xerk, %ye, %xer, %ye) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %a5 = llvm.call @path_line_to(%p, %xr, %ye) : (!llvm.ptr, f32, f32) -> i64
    %a6 = llvm.call @path_cubic_to(%p, %xrk, %ye, %x, %yerk, %x, %yer) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %a7 = llvm.call @path_line_to(%p, %x, %yr) : (!llvm.ptr, f32, f32) -> i64
    %a8 = llvm.call @path_cubic_to(%p, %x, %yrk, %xrk, %y, %xr, %y) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %a9 = llvm.call @path_close(%p) : (!llvm.ptr) -> i64
    cf.br ^add(%fill, %zf : i64, f64)
  ^circle:
    // (x, y) centre, w radius.
    %kc = arith.mulf %w, %k : f32
    %cxr = arith.addf %x, %w : f32
    %cxl = arith.subf %x, %w : f32
    %cyb = arith.addf %y, %w : f32
    %cyt = arith.subf %y, %w : f32
    %cxk = arith.addf %x, %kc : f32
    %cxmk = arith.subf %x, %kc : f32
    %cyk = arith.addf %y, %kc : f32
    %cymk = arith.subf %y, %kc : f32
    %b0 = llvm.call @path_move_to(%p, %cxr, %y) : (!llvm.ptr, f32, f32) -> i64
    %b1 = llvm.call @path_cubic_to(%p, %cxr, %cyk, %cxk, %cyb, %x, %cyb) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %b2 = llvm.call @path_cubic_to(%p, %cxmk, %cyb, %cxl, %cyk, %cxl, %y) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %b3 = llvm.call @path_cubic_to(%p, %cxl, %cymk, %cxmk, %cyt, %x, %cyt) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %b4 = llvm.call @path_cubic_to(%p, %cxk, %cyt, %cxr, %cymk, %cxr, %y) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
    %b5 = llvm.call @path_close(%p) : (!llvm.ptr) -> i64
    cf.br ^add(%fill, %zf : i64, f64)
  ^tri:
    %t0 = llvm.call @path_move_to(%p, %x, %y) : (!llvm.ptr, f32, f32) -> i64
    %t1 = llvm.call @path_line_to(%p, %w, %h) : (!llvm.ptr, f32, f32) -> i64
    %t2 = llvm.call @path_line_to(%p, %q4, %q5) : (!llvm.ptr, f32, f32) -> i64
    %t3 = llvm.call @path_close(%p) : (!llvm.ptr) -> i64
    cf.br ^add(%fill, %zf : i64, f64)
  ^line:
    %lx0 = arith.addf %x, %hf : f32
    %ly0 = arith.addf %y, %hf : f32
    %lx1 = arith.addf %w, %hf : f32
    %ly1 = arith.addf %h, %hf : f32
    %l0 = llvm.call @path_move_to(%p, %lx0, %ly0) : (!llvm.ptr, f32, f32) -> i64
    %l1 = llvm.call @path_line_to(%p, %lx1, %ly1) : (!llvm.ptr, f32, f32) -> i64
    cf.br ^add(%stroke, %one : i64, f64)
  ^add(%style: i64, %width: f64):
    %c7 = arith.constant 7 : i64
    %isimg = arith.cmpi eq, %kind, %c7 : i64
    %img = arith.select %isimg, %aux, %z : !llvm.ptr
    %ix = arith.sitofp %p0 : i64 to f64
    %iy = arith.sitofp %p1 : i64 to f64
    %iw = arith.sitofp %p2 : i64 to f64
    %ih = arith.sitofp %p3 : i64 to f64
    // An image command without an image draws nothing.
    %noimg = llvm.icmp "eq" %aux, %z : !llvm.ptr
    %empty = arith.andi %isimg, %noimg : i1
    %ffff = arith.constant 4278190080 : i64
    %col = arith.select %isimg, %ffff, %color : i64
    %r = scf.if %empty -> (i64) {
      // The empty path: a command with no segments.
      %e = llvm.call @path_new() : () -> !llvm.ptr
      %ne = llvm.icmp "eq" %e, %z : !llvm.ptr
      %x2 = scf.if %ne -> (i64) {
        scf.yield %enomem : i64
      } else {
        %y2 = func.call @add_path_cmd(%s, %e, %style, %width, %z, %zf, %zf, %zf, %zf, %col) : (!llvm.ptr, !llvm.ptr, i64, f64, !llvm.ptr, f64, f64, f64, f64, i64) -> i64
        llvm.call @path_release(%e) : (!llvm.ptr) -> ()
        scf.yield %y2 : i64
      }
      scf.yield %x2 : i64
    } else {
      %y3 = func.call @add_path_cmd(%s, %p, %style, %width, %img, %ix, %iy, %iw, %ih, %col) : (!llvm.ptr, !llvm.ptr, i64, f64, !llvm.ptr, f64, f64, f64, f64, i64) -> i64
      scf.yield %y3 : i64
    }
    llvm.call @path_release(%p) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @scene_add_path(%s: !llvm.ptr, %p: !llvm.ptr, %style: i64, %width: f64, %color: i64) -> i64 {
    %z = llvm.mlir.zero : !llvm.ptr
    %zf = arith.constant 0.0 : f64
    %r = func.call @add_path_cmd(%s, %p, %style, %width, %z, %zf, %zf, %zf, %zf, %color) : (!llvm.ptr, !llvm.ptr, i64, f64, !llvm.ptr, f64, f64, f64, f64, i64) -> i64
    return %r : i64
  }

  func.func @scene_push_transform(%s: !llvm.ptr, %a: f64, %b: f64, %c: f64, %d: f64, %e: f64, %f: f64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %room = func.call @nest_room(%s) : (!llvm.ptr) -> i1
    cf.cond_br %room, ^add, ^bad
  ^add:
    %id = func.call @add_raw(%s, %c12, %c0, %z) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %id, %c0 : i64
    scf.if %ok {
      %pc = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %wa = func.call @bitsof(%a) : (f64) -> i64
      %wb = func.call @bitsof(%b) : (f64) -> i64
      %wc = func.call @bitsof(%c) : (f64) -> i64
      %wd = func.call @bitsof(%d) : (f64) -> i64
      %we = func.call @bitsof(%e) : (f64) -> i64
      %wf = func.call @bitsof(%f) : (f64) -> i64
      layout.store %wa, %pc, @scene_cmd::@p0 : i64, !llvm.ptr
      layout.store %wb, %pc, @scene_cmd::@p1 : i64, !llvm.ptr
      layout.store %wc, %pc, @scene_cmd::@p2 : i64, !llvm.ptr
      layout.store %wd, %pc, @scene_cmd::@p3 : i64, !llvm.ptr
      layout.store %we, %pc, @scene_cmd::@p4 : i64, !llvm.ptr
      layout.store %wf, %pc, @scene_cmd::@p5 : i64, !llvm.ptr
      layout.store %id, %s, @scene::@xform_top : i64, !llvm.ptr
      func.call @open(%s, %id) : (!llvm.ptr, i64) -> ()
    }
    return %id : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_pop_transform(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = func.call @open_is(%s, %c12) : (!llvm.ptr, i64) -> i1
    cf.cond_br %ok, ^add, ^bad
  ^add:
    %top = layout.load %s, @scene::@xform_top : !llvm.ptr -> i64
    %pc = func.call @cmd(%s, %top) : (!llvm.ptr, i64) -> !llvm.ptr
    %up = layout.load %pc, @scene_cmd::@xform : !llvm.ptr -> i64
    // The pop sits outside its transform.
    layout.store %up, %s, @scene::@xform_top : i64, !llvm.ptr
    %id = func.call @add_raw(%s, %c13, %c0, %z) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %added = arith.cmpi sge, %id, %c0 : i64
    scf.if %added {
      %qc = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %top, %qc, @scene_cmd::@p0 : i64, !llvm.ptr
      func.call @close(%s, %top) : (!llvm.ptr, i64) -> ()
    } else {
      layout.store %top, %s, @scene::@xform_top : i64, !llvm.ptr
    }
    return %id : i64
  ^bad:
    return %einval : i64
  }

  // Path command j flattened again from its source under its composed
  // matrix (scene_path_rebuild: a new path), or null when j is not a
  // path or out of memory.  Reads the scene only.
  func.func private @reflatten(%s: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %qc = func.call @cmd(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %kind = layout.load %qc, @scene_cmd::@kind : !llvm.ptr -> i64
    %ispath = arith.cmpi eq, %kind, %c11 : i64
    cf.cond_br %ispath, ^path, ^none
  ^path:
    %m = llvm.alloca %c1 x !llvm.array<6 x f64> : (i64) -> !llvm.ptr
    %x = layout.load %qc, @scene_cmd::@xform : !llvm.ptr -> i64
    func.call @matrix_of(%s, %x, %m) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %old = layout.load %qc, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %sp = llvm.call @scene_path_rebuild(%old, %m) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    return %sp : !llvm.ptr
  ^none:
    return %z : !llvm.ptr
  }

  func.func @scene_set_transform(%s: !llvm.ptr, %id: i64, %a: f64, %b: f64, %c: f64, %d: f64, %e: f64, %f: f64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pc = func.call @cmd_of(%s, %id, %c12, %c12) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %pc, %z : !llvm.ptr
    cf.cond_br %ok, ^diff, ^bad
  ^diff:
    %wa = func.call @bitsof(%a) : (f64) -> i64
    %wb = func.call @bitsof(%b) : (f64) -> i64
    %wc = func.call @bitsof(%c) : (f64) -> i64
    %wd = func.call @bitsof(%d) : (f64) -> i64
    %we = func.call @bitsof(%e) : (f64) -> i64
    %wf = func.call @bitsof(%f) : (f64) -> i64
    %o0 = layout.load %pc, @scene_cmd::@p0 : !llvm.ptr -> i64
    %o1 = layout.load %pc, @scene_cmd::@p1 : !llvm.ptr -> i64
    %o2 = layout.load %pc, @scene_cmd::@p2 : !llvm.ptr -> i64
    %o3 = layout.load %pc, @scene_cmd::@p3 : !llvm.ptr -> i64
    %o4 = layout.load %pc, @scene_cmd::@p4 : !llvm.ptr -> i64
    %o5 = layout.load %pc, @scene_cmd::@p5 : !llvm.ptr -> i64
    %q0 = arith.cmpi eq, %o0, %wa : i64
    %q1 = arith.cmpi eq, %o1, %wb : i64
    %q2 = arith.cmpi eq, %o2, %wc : i64
    %q3 = arith.cmpi eq, %o3, %wd : i64
    %q4 = arith.cmpi eq, %o4, %we : i64
    %q5 = arith.cmpi eq, %o5, %wf : i64
    %q01 = arith.andi %q0, %q1 : i1
    %q23 = arith.andi %q2, %q3 : i1
    %q45 = arith.andi %q4, %q5 : i1
    %q03 = arith.andi %q01, %q23 : i1
    %same = arith.andi %q03, %q45 : i1
    cf.cond_br %same, ^unchanged, ^extent
  ^unchanged:
    return %c0 : i64
  ^extent:
    // Every path up to the matching pop is flattened again under its
    // (new) composed matrix: the group's extent (up to the pop) found
    // first and the side array for the new paths allocated, both before
    // anything changes; then the matrix is stored and the paths are
    // re-flattened concurrently into the side array (each rebuild reads
    // only its source path and the matrices, and makes a new immutable
    // path).  Only when every rebuild succeeded are they installed in
    // command order (damage, placement and group boxes update the
    // scene's shared state); otherwise the new paths are dropped and the
    // old matrix stored again, so -ENOMEM leaves the scene as it was.
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %start = arith.addi %id, %c1 : i64
    %stop = scf.while (%j = %start) : (i64) -> i64 {
      %in = arith.cmpi slt, %j, %n : i64
      %go = scf.if %in -> (i1) {
        %qc = func.call @cmd(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %kind = layout.load %qc, @scene_cmd::@kind : !llvm.ptr -> i64
        %ispop = arith.cmpi eq, %kind, %c13 : i64
        %pid = layout.load %qc, @scene_cmd::@p0 : !llvm.ptr -> i64
        %mine = arith.cmpi eq, %pid, %id : i64
        %end = arith.andi %ispop, %mine : i1
        %t = arith.constant true
        %g = arith.xori %end, %t : i1
        scf.yield %g : i1
      } else {
        %f0 = arith.constant false
        scf.yield %f0 : i1
      }
      scf.condition(%go) %j : i64
    } do {
    ^bb0(%j: i64):
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    %k = arith.subi %stop, %start : i64
    %c8 = arith.constant 8 : i64
    %kb = arith.muli %k, %c8 : i64
    %kb1 = arith.maxsi %kb, %c8 : i64
    %side = llvm.call @alloc(%kb1) : (i64) -> !llvm.ptr
    %noside = llvm.icmp "eq" %side, %z : !llvm.ptr
    cf.cond_br %noside, ^nomem, ^rebuild
  ^nomem:
    return %enomem : i64
  ^rebuild:
    %stn = func.call @store_p6(%pc, %wa, %wb, %wc, %wd, %we, %wf) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    work.parallel_for %c0 to %k {
    ^bb0(%i: i64):
      %j = arith.addi %start, %i : i64
      %np = func.call @reflatten(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %slot = llvm.getelementptr %side[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %np, %slot : !llvm.ptr, !llvm.ptr
      work.parallel_yield
    }
    // A path command whose rebuild found no memory.
    %false = arith.constant false
    %short = scf.for %i = %c0 to %k step %c1 iter_args(%miss = %false) -> (i1) : i64 {
      %j = arith.addi %start, %i : i64
      %qc = func.call @cmd(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %qc, @scene_cmd::@kind : !llvm.ptr -> i64
      %ispath = arith.cmpi eq, %kind, %c11 : i64
      %slot = llvm.getelementptr %side[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %sp = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %sp, %z : !llvm.ptr
      %lost = arith.andi %ispath, %none : i1
      %m = arith.ori %miss, %lost : i1
      scf.yield %m : i1
    }
    cf.cond_br %short, ^undo, ^install
  ^undo:
    scf.for %i = %c0 to %k step %c1 : i64 {
      %slot = llvm.getelementptr %side[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %sp = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %sp, %z : !llvm.ptr
      scf.if %has {
        llvm.call @scene_path_release(%sp) : (!llvm.ptr) -> ()
      }
    }
    %sto = func.call @store_p6(%pc, %o0, %o1, %o2, %o3, %o4, %o5) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    llvm.call @free(%side) : (!llvm.ptr) -> ()
    return %enomem : i64
  ^install:
    scf.for %i = %c0 to %k step %c1 : i64 {
      %j = arith.addi %start, %i : i64
      %qc = func.call @cmd(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %qc, @scene_cmd::@kind : !llvm.ptr -> i64
      %ispath = arith.cmpi eq, %kind, %c11 : i64
      scf.if %ispath {
        %slot = llvm.getelementptr %side[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %sp = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %old = layout.load %qc, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
        func.call @damage_bounds(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %sp, %qc, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
        llvm.call @scene_path_release(%old) : (!llvm.ptr) -> ()
        func.call @place(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @damage_bounds(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @regroup(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    llvm.call @free(%side) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  //===-- effect groups -------------------------------------------------------===//

  func.func @scene_push_effect(%s: !llvm.ptr, %kind: i64, %p0: i64, %p1: i64, %p2: i64, %color: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c255 = arith.constant 255 : i64
    %c4096 = arith.constant 4096 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %opacity = layout.constant @SCENE_FX_OPACITY
    %blur = layout.constant @SCENE_FX_BLUR
    %shadow = layout.constant @SCENE_FX_SHADOW
    %isop = arith.cmpi eq, %kind, %opacity : i64
    %isbl = arith.cmpi eq, %kind, %blur : i64
    %issh = arith.cmpi eq, %kind, %shadow : i64
    %a0 = arith.cmpi sge, %p0, %c0 : i64
    %a1 = arith.cmpi sle, %p0, %c255 : i64
    %okop0 = arith.andi %a0, %a1 : i1
    %okop = arith.andi %isop, %okop0 : i1
    %b0 = arith.cmpi sge, %p0, %c1 : i64
    %b1 = arith.cmpi sle, %p0, %c10 : i64
    %okbl0 = arith.andi %b0, %b1 : i1
    %okbl = arith.andi %isbl, %okbl0 : i1
    %r0 = arith.cmpi sge, %p2, %c1 : i64
    %r1 = arith.cmpi sle, %p2, %c10 : i64
    %ax = math.absi %p0 : i64
    %ay = math.absi %p1 : i64
    %d0 = arith.cmpi sle, %ax, %c4096 : i64
    %d1 = arith.cmpi sle, %ay, %c4096 : i64
    %r01 = arith.andi %r0, %r1 : i1
    %d01 = arith.andi %d0, %d1 : i1
    %oksh0 = arith.andi %r01, %d01 : i1
    %oksh = arith.andi %issh, %oksh0 : i1
    %k0 = arith.ori %okop, %okbl : i1
    %k = arith.ori %k0, %oksh : i1
    %room = func.call @nest_room(%s) : (!llvm.ptr) -> i1
    %ok = arith.andi %k, %room : i1
    cf.cond_br %ok, ^add, ^bad
  ^add:
    %id = func.call @add_raw(%s, %c14, %kind, %z) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %added = arith.cmpi sge, %id, %c0 : i64
    scf.if %added {
      %pc = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %none = arith.constant -1 : i64
      layout.store %p0, %pc, @scene_cmd::@p0 : i64, !llvm.ptr
      layout.store %p1, %pc, @scene_cmd::@p1 : i64, !llvm.ptr
      layout.store %p2, %pc, @scene_cmd::@p2 : i64, !llvm.ptr
      layout.store %color, %pc, @scene_cmd::@p3 : i64, !llvm.ptr
      layout.store %none, %pc, @scene_cmd::@p5 : i64, !llvm.ptr
      layout.store %id, %s, @scene::@group_top : i64, !llvm.ptr
      func.call @open(%s, %id) : (!llvm.ptr, i64) -> ()
    }
    return %id : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_pop_effect(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = func.call @open_is(%s, %c14) : (!llvm.ptr, i64) -> i1
    cf.cond_br %ok, ^add, ^bad
  ^add:
    %top = layout.load %s, @scene::@group_top : !llvm.ptr -> i64
    %pc = func.call @cmd(%s, %top) : (!llvm.ptr, i64) -> !llvm.ptr
    %up = layout.load %pc, @scene_cmd::@group : !llvm.ptr -> i64
    %fx = layout.load %pc, @scene_cmd::@color : !llvm.ptr -> i64
    // The pop composites the group into its parent: it belongs to the
    // enclosing group.  Its bounds come from the push (p4).
    layout.store %up, %s, @scene::@group_top : i64, !llvm.ptr
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %cap = layout.load %s, @scene::@capacity : !llvm.ptr -> i64
    %room = arith.cmpi slt, %n, %cap : i64
    cf.cond_br %room, ^put, ^full
  ^put:
    %qc = func.call @cmd(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %csz = layout.size @scene_cmd
    %zb = arith.constant 0 : i8
    %zz = llvm.call @memset(%qc, %zb, %csz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %c15, %qc, @scene_cmd::@kind : i64, !llvm.ptr
    layout.store %fx, %qc, @scene_cmd::@color : i64, !llvm.ptr
    layout.store %top, %qc, @scene_cmd::@p4 : i64, !llvm.ptr
    layout.store %n, %pc, @scene_cmd::@p5 : i64, !llvm.ptr
    %ctop = layout.load %s, @scene::@clip_top : !llvm.ptr -> i64
    %xt = layout.load %s, @scene::@xform_top : !llvm.ptr -> i64
    %none = arith.constant -1 : i64
    layout.store %ctop, %qc, @scene_cmd::@scope : i64, !llvm.ptr
    layout.store %xt, %qc, @scene_cmd::@xform : i64, !llvm.ptr
    layout.store %up, %qc, @scene_cmd::@group : i64, !llvm.ptr
    layout.store %none, %qc, @scene_cmd::@outer : i64, !llvm.ptr
    %c1 = arith.constant 1 : i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %s, @scene::@count : i64, !llvm.ptr
    func.call @place(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @damage_bounds(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @close(%s, %top) : (!llvm.ptr, i64) -> ()
    return %n : i64
  ^full:
    layout.store %top, %s, @scene::@group_top : i64, !llvm.ptr
    %enospc = arith.constant -28 : i64
    return %enospc : i64
  ^bad:
    return %einval : i64
  }

  // Blur radius r of effect push pc (0: none) and the shadow offset.
  func.func private @fx_params(%pc: !llvm.ptr) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %kind = layout.load %pc, @scene_cmd::@color : !llvm.ptr -> i64
    %p0 = layout.load %pc, @scene_cmd::@p0 : !llvm.ptr -> i64
    %p1 = layout.load %pc, @scene_cmd::@p1 : !llvm.ptr -> i64
    %p2 = layout.load %pc, @scene_cmd::@p2 : !llvm.ptr -> i64
    %blur = layout.constant @SCENE_FX_BLUR
    %shadow = layout.constant @SCENE_FX_SHADOW
    %isbl = arith.cmpi eq, %kind, %blur : i64
    %issh = arith.cmpi eq, %kind, %shadow : i64
    %rb = arith.select %isbl, %p0, %c0 : i64
    %r = arith.select %issh, %p2, %rb : i64
    %dx = arith.select %issh, %p0, %c0 : i64
    %dy = arith.select %issh, %p1, %c0 : i64
    return %kind, %r, %dx, %dy : i64, i64, i64, i64
  }

  // Effect pop c: the layer box (the union of the group's direct
  // children's bounds, grown by the blur's reach 3 r) in p0..p3 as {x, y,
  // w, h}, the opacity in p5, and the output box (the layer, and for a
  // shadow also the layer moved by its offset) as bounds.
  func.func private @fx_bounds(%s: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c255 = arith.constant 255 : i64
    %big = arith.constant 1073741824 : i64
    %nbig = arith.constant -1073741824 : i64
    %push = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %pc = func.call @cmd(%s, %push) : (!llvm.ptr, i64) -> !llvm.ptr
    %fx:4 = func.call @fx_params(%pc) : (!llvm.ptr) -> (i64, i64, i64, i64)
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %start = arith.addi %push, %c1 : i64
    %u:5 = scf.while (%j = %start, %a0 = %big, %a1 = %big, %a2 = %nbig, %a3 = %nbig) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %in = arith.cmpi slt, %j, %n : i64
      %go = scf.if %in -> (i1) {
        %qc = func.call @cmd(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %self = llvm.icmp "eq" %qc, %c : !llvm.ptr
        %t = arith.constant true
        %g = arith.xori %self, %t : i1
        scf.yield %g : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %j, %a0, %a1, %a2, %a3 : i64, i64, i64, i64, i64
    } do {
    ^bb0(%j: i64, %a0: i64, %a1: i64, %a2: i64, %a3: i64):
      %qc = func.call @cmd(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %g = layout.load %qc, @scene_cmd::@group : !llvm.ptr -> i64
      %kind = layout.load %qc, @scene_cmd::@kind : !llvm.ptr -> i64
      %child = arith.cmpi eq, %g, %push : i64
      // Clip pushes and pops draw nothing themselves.
      %k9 = arith.cmpi eq, %kind, %c9 : i64
      %c10 = arith.constant 10 : i64
      %k10 = arith.cmpi eq, %kind, %c10 : i64
      %clipk = arith.ori %k9, %k10 : i1
      %t = arith.constant true
      %draws = arith.xori %clipk, %t : i1
      %x0 = layout.load %qc, @scene_cmd::@x0 : !llvm.ptr -> i64
      %y0 = layout.load %qc, @scene_cmd::@y0 : !llvm.ptr -> i64
      %x1 = layout.load %qc, @scene_cmd::@x1 : !llvm.ptr -> i64
      %y1 = layout.load %qc, @scene_cmd::@y1 : !llvm.ptr -> i64
      %w = arith.cmpi slt, %x0, %x1 : i64
      %h = arith.cmpi slt, %y0, %y1 : i64
      %ne = arith.andi %w, %h : i1
      %u0 = arith.andi %child, %draws : i1
      %use = arith.andi %u0, %ne : i1
      %b0 = arith.minsi %a0, %x0 : i64
      %b1 = arith.minsi %a1, %y0 : i64
      %b2 = arith.maxsi %a2, %x1 : i64
      %b3 = arith.maxsi %a3, %y1 : i64
      %n0 = arith.select %use, %b0, %a0 : i64
      %n1 = arith.select %use, %b1, %a1 : i64
      %n2 = arith.select %use, %b2, %a2 : i64
      %n3 = arith.select %use, %b3, %a3 : i64
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1, %n0, %n1, %n2, %n3 : i64, i64, i64, i64, i64
    }
    %some = arith.cmpi slt, %u#1, %u#3 : i64
    %pad = arith.muli %fx#1, %c3 : i64
    %lx0a = arith.subi %u#1, %pad : i64
    %ly0a = arith.subi %u#2, %pad : i64
    %lx1a = arith.addi %u#3, %pad : i64
    %ly1a = arith.addi %u#4, %pad : i64
    %lx0 = arith.select %some, %lx0a, %c0 : i64
    %ly0 = arith.select %some, %ly0a, %c0 : i64
    %lx1 = arith.select %some, %lx1a, %c0 : i64
    %ly1 = arith.select %some, %ly1a, %c0 : i64
    %lw = arith.subi %lx1, %lx0 : i64
    %lh = arith.subi %ly1, %ly0 : i64
    layout.store %lx0, %c, @scene_cmd::@p0 : i64, !llvm.ptr
    layout.store %ly0, %c, @scene_cmd::@p1 : i64, !llvm.ptr
    layout.store %lw, %c, @scene_cmd::@p2 : i64, !llvm.ptr
    layout.store %lh, %c, @scene_cmd::@p3 : i64, !llvm.ptr
    %opacity = layout.constant @SCENE_FX_OPACITY
    %isop = arith.cmpi eq, %fx#0, %opacity : i64
    %pa = layout.load %pc, @scene_cmd::@p0 : !llvm.ptr -> i64
    %alpha = arith.select %isop, %pa, %c255 : i64
    layout.store %alpha, %c, @scene_cmd::@p5 : i64, !llvm.ptr
    %sx0 = arith.addi %lx0, %fx#2 : i64
    %sy0 = arith.addi %ly0, %fx#3 : i64
    %sx1 = arith.addi %lx1, %fx#2 : i64
    %sy1 = arith.addi %ly1, %fx#3 : i64
    %ox0 = arith.minsi %lx0, %sx0 : i64
    %oy0 = arith.minsi %ly0, %sy0 : i64
    %ox1 = arith.maxsi %lx1, %sx1 : i64
    %oy1 = arith.maxsi %ly1, %sy1 : i64
    %b0 = arith.select %some, %ox0, %c0 : i64
    %b1 = arith.select %some, %oy0, %c0 : i64
    %b2 = arith.select %some, %ox1, %c0 : i64
    %b3 = arith.select %some, %oy1, %c0 : i64
    layout.store %b0, %c, @scene_cmd::@x0 : i64, !llvm.ptr
    layout.store %b1, %c, @scene_cmd::@y0 : i64, !llvm.ptr
    layout.store %b2, %c, @scene_cmd::@x1 : i64, !llvm.ptr
    layout.store %b3, %c, @scene_cmd::@y1 : i64, !llvm.ptr
    layout.store %c0, %c, @scene_cmd::@ox0 : i64, !llvm.ptr
    layout.store %c0, %c, @scene_cmd::@oy0 : i64, !llvm.ptr
    layout.store %c0, %c, @scene_cmd::@ox1 : i64, !llvm.ptr
    layout.store %c0, %c, @scene_cmd::@oy1 : i64, !llvm.ptr
    return
  }

  func.func @scene_layer_box(%s: !llvm.ptr, %q: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c = func.call @cmd(%s, %q) : (!llvm.ptr, i64) -> !llvm.ptr
    %push = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %pc = func.call @cmd(%s, %push) : (!llvm.ptr, i64) -> !llvm.ptr
    %fx:4 = func.call @fx_params(%pc) : (!llvm.ptr) -> (i64, i64, i64, i64)
    %x = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %y = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %w = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %h = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    // Only content within the blur's reach (and the shadow's offset) of
    // the surface can reach it.
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    %pad = arith.muli %fx#1, %c3 : i64
    %adx = math.absi %fx#2 : i64
    %ady = math.absi %fx#3 : i64
    %px = arith.addi %pad, %adx : i64
    %py = arith.addi %pad, %ady : i64
    %lo_x = arith.subi %c0, %px : i64
    %lo_y = arith.subi %c0, %py : i64
    %hi_x = arith.addi %sw, %px : i64
    %hi_y = arith.addi %sh, %py : i64
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %x0 = arith.maxsi %x, %lo_x : i64
    %y0 = arith.maxsi %y, %lo_y : i64
    %x1a = arith.minsi %xe, %hi_x : i64
    %y1a = arith.minsi %ye, %hi_y : i64
    %x1 = arith.maxsi %x1a, %x0 : i64
    %y1 = arith.maxsi %y1a, %y0 : i64
    layout.store %x0, %out, @box::@x0 : i64, !llvm.ptr
    layout.store %y0, %out, @box::@y0 : i64, !llvm.ptr
    layout.store %x1, %out, @box::@x1 : i64, !llvm.ptr
    layout.store %y1, %out, @box::@y1 : i64, !llvm.ptr
    return %fx#0 : i64
  }

  func.func @scene_effect(%s: !llvm.ptr, %q: i64, %out: !llvm.ptr) {
    %c = func.call @cmd(%s, %q) : (!llvm.ptr, i64) -> !llvm.ptr
    %push = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %pc = func.call @cmd(%s, %push) : (!llvm.ptr, i64) -> !llvm.ptr
    %fx:4 = func.call @fx_params(%pc) : (!llvm.ptr) -> (i64, i64, i64, i64)
    %col = layout.load %pc, @scene_cmd::@p3 : !llvm.ptr -> i64
    %alpha = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
    llvm.store %fx#0, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %o4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %o5 = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fx#1, %o1 : i64, !llvm.ptr
    llvm.store %fx#2, %o2 : i64, !llvm.ptr
    llvm.store %fx#3, %o3 : i64, !llvm.ptr
    llvm.store %col, %o4 : i64, !llvm.ptr
    llvm.store %alpha, %o5 : i64, !llvm.ptr
    return
  }

  // Command id when it is valid and of kind k1 .. k2, else null.
  func.func private @cmd_of(%s: !llvm.ptr, %id: i64, %k1: i64, %k2: i64) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = func.call @valid(%s, %id) : (!llvm.ptr, i64) -> i1
    cf.cond_br %ok, ^kind, ^bad
  ^kind:
    %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
    %a = arith.cmpi sge, %kind, %k1 : i64
    %b = arith.cmpi sle, %kind, %k2 : i64
    %in = arith.andi %a, %b : i1
    %r = arith.select %in, %c, %z : !llvm.ptr
    return %r : !llvm.ptr
  ^bad:
    return %z : !llvm.ptr
  }

  // Replaces p0..p3 of command c (damaging the old and new bounds); an
  // edit to the same values changes nothing.
  func.func private @set_p4(%s: !llvm.ptr, %c: !llvm.ptr, %a: i64, %b: i64, %d: i64, %e: i64) {
    %o0 = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %o1 = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %o2 = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %o3 = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    %q0 = arith.cmpi eq, %o0, %a : i64
    %q1 = arith.cmpi eq, %o1, %b : i64
    %q2 = arith.cmpi eq, %o2, %d : i64
    %q3 = arith.cmpi eq, %o3, %e : i64
    %q01 = arith.andi %q0, %q1 : i1
    %q23 = arith.andi %q2, %q3 : i1
    %same = arith.andi %q01, %q23 : i1
    cf.cond_br %same, ^keep, ^edit
  ^keep:
    return
  ^edit:
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %a, %c, @scene_cmd::@p0 : i64, !llvm.ptr
    layout.store %b, %c, @scene_cmd::@p1 : i64, !llvm.ptr
    layout.store %d, %c, @scene_cmd::@p2 : i64, !llvm.ptr
    layout.store %e, %c, @scene_cmd::@p3 : i64, !llvm.ptr
    func.call @place(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @regroup(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @scene_set_rect(%s: !llvm.ptr, %id: i64, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r = func.call @cmd_of(%s, %id, %c1, %c2) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %i = func.call @cmd_of(%s, %id, %c7, %c7) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %isr = llvm.icmp "ne" %r, %z : !llvm.ptr
    %c = arith.select %isr, %r, %i : !llvm.ptr
    %ok = llvm.icmp "ne" %c, %z : !llvm.ptr
    cf.cond_br %ok, ^set, ^bad
  ^set:
    func.call @set_p4(%s, %c, %x, %y, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_set_line(%s: !llvm.ptr, %id: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c6, %c6) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %z : !llvm.ptr
    cf.cond_br %ok, ^set, ^bad
  ^set:
    func.call @set_p4(%s, %c, %x0, %y0, %x1, %y1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_set_image(%s: !llvm.ptr, %id: i64, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c7, %c7) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %z : !llvm.ptr
    cf.cond_br %ok, ^set, ^bad
  ^set:
    func.call @image_retain(%img) : (!llvm.ptr) -> ()
    %old = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    layout.store %img, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
    func.call @scene_image_release(%old) : (!llvm.ptr) -> ()
    func.call @set_opaque(%c) : (!llvm.ptr) -> ()
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_swap_image(%s: !llvm.ptr, %id: i64, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c7, %c7) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %z : !llvm.ptr
    cf.cond_br %ok, ^set, ^bad
  ^set:
    func.call @image_retain(%img) : (!llvm.ptr) -> ()
    %old = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    layout.store %img, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
    func.call @scene_image_release(%old) : (!llvm.ptr) -> ()
    func.call @set_opaque(%c) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_set_color(%s: !llvm.ptr, %id: i64, %color: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %ok = func.call @valid(%s, %id) : (!llvm.ptr, i64) -> i1
    cf.cond_br %ok, ^set, ^bad
  ^set:
    %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %was = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %same = arith.cmpi eq, %was, %color : i64
    scf.if %same {
    } else {
      layout.store %color, %c, @scene_cmd::@color : i64, !llvm.ptr
      func.call @set_opaque(%c) : (!llvm.ptr) -> ()
      func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  // Stores p0..p5 of command c; whether any changed.
  func.func private @store_p6(%c: !llvm.ptr, %a: i64, %b: i64, %d: i64, %e: i64, %f: i64, %g: i64) -> i1 {
    %o0 = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %o1 = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %o2 = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %o3 = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    %o4 = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %o5 = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
    %q0 = arith.cmpi ne, %o0, %a : i64
    %q1 = arith.cmpi ne, %o1, %b : i64
    %q2 = arith.cmpi ne, %o2, %d : i64
    %q3 = arith.cmpi ne, %o3, %e : i64
    %q4 = arith.cmpi ne, %o4, %f : i64
    %q5 = arith.cmpi ne, %o5, %g : i64
    %q01 = arith.ori %q0, %q1 : i1
    %q23 = arith.ori %q2, %q3 : i1
    %q45 = arith.ori %q4, %q5 : i1
    %q03 = arith.ori %q01, %q23 : i1
    %diff = arith.ori %q03, %q45 : i1
    layout.store %a, %c, @scene_cmd::@p0 : i64, !llvm.ptr
    layout.store %b, %c, @scene_cmd::@p1 : i64, !llvm.ptr
    layout.store %d, %c, @scene_cmd::@p2 : i64, !llvm.ptr
    layout.store %e, %c, @scene_cmd::@p3 : i64, !llvm.ptr
    layout.store %f, %c, @scene_cmd::@p4 : i64, !llvm.ptr
    layout.store %g, %c, @scene_cmd::@p5 : i64, !llvm.ptr
    return %diff : i1
  }

  func.func @scene_set_shadow(%s: !llvm.ptr, %id: i64, %x: i64, %y: i64, %w: i64, %h: i64, %rad: i64, %blur: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c8, %c8) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %is = llvm.icmp "ne" %c, %z : !llvm.ptr
    %lo = arith.cmpi sge, %blur, %c1 : i64
    %hi = arith.cmpi sle, %blur, %c10 : i64
    %rok = arith.andi %lo, %hi : i1
    %ok = arith.andi %is, %rok : i1
    cf.cond_br %ok, ^set, ^bad
  ^set:
    // The old bounds are damaged only when something changes.
    %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
    %diff = func.call @store_p6(%c, %x, %y, %w, %h, %rad, %blur) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    scf.if %diff {
      %ow = arith.subi %x1, %x0 : i64
      %oh = arith.subi %y1, %y0 : i64
      func.call @scene_damage(%s, %x0, %y0, %ow, %oh) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @place(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @regroup(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_set_clip(%s: !llvm.ptr, %id: i64, %kind: i64, %p0: i64, %p1: i64, %p2: i64, %p3: i64, %p4: i64, %p5: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c9, %c9) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %isc = llvm.icmp "ne" %c, %z : !llvm.ptr
    %k0 = arith.cmpi sge, %kind, %c1 : i64
    %k1 = arith.cmpi sle, %kind, %c4 : i64
    %kok = arith.andi %k0, %k1 : i1
    %ok = arith.andi %isc, %kok : i1
    cf.cond_br %ok, ^set, ^bad
  ^set:
    %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
    %okind = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %kdiff = arith.cmpi ne, %okind, %kind : i64
    layout.store %kind, %c, @scene_cmd::@color : i64, !llvm.ptr
    %pdiff = func.call @store_p6(%c, %p0, %p1, %p2, %p3, %p4, %p5) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    %diff = arith.ori %kdiff, %pdiff : i1
    cf.cond_br %diff, ^moved, ^same
  ^same:
    return %c0 : i64
  ^moved:
    // Everything inside lies in the push's bounds, old and new: those two
    // rectangles are the damage.  The commands up to the matching pop are
    // placed again in order (a nested push before its content), each pop
    // taking its push's new bounds.
    %ow = arith.subi %x1, %x0 : i64
    %oh = arith.subi %y1, %y0 : i64
    func.call @scene_damage(%s, %x0, %y0, %ow, %oh) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @place(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %start = arith.addi %id, %c1 : i64
    %true = arith.constant true
    %last = scf.while (%j = %start, %go = %true) : (i64, i1) -> i64 {
      %in = arith.cmpi slt, %j, %n : i64
      %more = arith.andi %in, %go : i1
      scf.condition(%more) %j : i64
    } do {
    ^bb0(%j: i64):
      %qc = func.call @cmd(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %qkind = layout.load %qc, @scene_cmd::@kind : !llvm.ptr -> i64
      %ispop = arith.cmpi eq, %qkind, %c10 : i64
      %push = layout.load %qc, @scene_cmd::@p4 : !llvm.ptr -> i64
      scf.if %ispop {
        %pc = func.call @cmd(%s, %push) : (!llvm.ptr, i64) -> !llvm.ptr
        %bx0 = layout.load %pc, @scene_cmd::@x0 : !llvm.ptr -> i64
        %by0 = layout.load %pc, @scene_cmd::@y0 : !llvm.ptr -> i64
        %bx1 = layout.load %pc, @scene_cmd::@x1 : !llvm.ptr -> i64
        %by1 = layout.load %pc, @scene_cmd::@y1 : !llvm.ptr -> i64
        %bw = arith.subi %bx1, %bx0 : i64
        %bh = arith.subi %by1, %by0 : i64
        layout.store %bx0, %qc, @scene_cmd::@p0 : i64, !llvm.ptr
        layout.store %by0, %qc, @scene_cmd::@p1 : i64, !llvm.ptr
        layout.store %bw, %qc, @scene_cmd::@p2 : i64, !llvm.ptr
        layout.store %bh, %qc, @scene_cmd::@p3 : i64, !llvm.ptr
      }
      func.call @place(%s, %qc) : (!llvm.ptr, !llvm.ptr) -> ()
      %mine = arith.cmpi eq, %push, %id : i64
      %end = arith.andi %ispop, %mine : i1
      %go = arith.xori %end, %true : i1
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1, %go : i64, i1
    }
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @regroup(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_set_path(%s: !llvm.ptr, %id: i64, %p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %c = func.call @cmd_of(%s, %id, %c11, %c11) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %isp = llvm.icmp "ne" %c, %z : !llvm.ptr
    %hasp = llvm.icmp "ne" %p, %z : !llvm.ptr
    %ok = arith.andi %isp, %hasp : i1
    cf.cond_br %ok, ^build, ^bad
  ^build:
    // The new source flattened like the old one: its style, width and
    // paint, under the command's composed matrix.
    %old = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %style = layout.load %old, @scene_path::@style : !llvm.ptr -> i64
    %width = layout.load %old, @scene_path::@width : !llvm.ptr -> f64
    %img = layout.load %old, @scene_path::@img : !llvm.ptr -> !llvm.ptr
    %ix = layout.load %old, @scene_path::@ix : !llvm.ptr -> f64
    %iy = layout.load %old, @scene_path::@iy : !llvm.ptr -> f64
    %iw = layout.load %old, @scene_path::@iw : !llvm.ptr -> f64
    %ih = layout.load %old, @scene_path::@ih : !llvm.ptr -> f64
    %m = llvm.alloca %c1 x !llvm.array<6 x f64> : (i64) -> !llvm.ptr
    %x = layout.load %c, @scene_cmd::@xform : !llvm.ptr -> i64
    func.call @matrix_of(%s, %x, %m) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %sp = llvm.call @scene_path_new(%p, %style, %width, %img, %ix, %iy, %iw, %ih, %m) : (!llvm.ptr, i64, f64, !llvm.ptr, f64, f64, f64, f64, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %sp, %z : !llvm.ptr
    cf.cond_br %none, ^nomem, ^set
  ^set:
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %sp, %c, @scene_cmd::@aux : !llvm.ptr, !llvm.ptr
    llvm.call @scene_path_release(%old) : (!llvm.ptr) -> ()
    func.call @place(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @damage_bounds(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @regroup(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^nomem:
    return %enomem : i64
  ^bad:
    return %einval : i64
  }

  func.func @scene_set_background(%s: !llvm.ptr, %color: i64) {
    %c0 = arith.constant 0 : i64
    %was = layout.load %s, @scene::@background : !llvm.ptr -> i64
    %same = arith.cmpi eq, %was, %color : i64
    scf.if %same {
    } else {
      layout.store %color, %s, @scene::@background : i64, !llvm.ptr
      %w = layout.load %s, @scene::@width : !llvm.ptr -> i64
      %h = layout.load %s, @scene::@height : !llvm.ptr -> i64
      func.call @scene_damage(%s, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  }

  func.func @scene_copy(%dst: !llvm.ptr, %src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %cmdsz = layout.size @scene_cmd
    %enospc = arith.constant -28 : i64
    %n = layout.load %src, @scene::@count : !llvm.ptr -> i64
    %cap = layout.load %dst, @scene::@capacity : !llvm.ptr -> i64
    %fits = arith.cmpi sle, %n, %cap : i64
    cf.cond_br %fits, ^copy, ^full
  ^copy:
    // src's images gain their references before dst's are dropped, so an
    // image both scenes hold never reaches zero.
    scf.for %i = %c0 to %n step %c1 : i64 {
      %c = func.call @cmd(%src, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
      %isimg = arith.cmpi eq, %kind, %c7 : i64
      scf.if %isimg {
        %img = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
        func.call @image_retain(%img) : (!llvm.ptr) -> ()
      }
      %c5 = arith.constant 5 : i64
      %istext = arith.cmpi eq, %kind, %c5 : i64
      scf.if %istext {
        %tl = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
        llvm.call @text_layout_retain(%tl) : (!llvm.ptr) -> ()
      }
      %c11 = arith.constant 11 : i64
      %ispath = arith.cmpi eq, %kind, %c11 : i64
      scf.if %ispath {
        %sp = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
        llvm.call @scene_path_retain(%sp) : (!llvm.ptr) -> ()
      }
    }
    func.call @release_images(%dst) : (!llvm.ptr) -> ()
    %dc = layout.load %dst, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %sc = layout.load %src, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %bytes = arith.muli %n, %cmdsz : i64
    %r = llvm.call @memcpy(%dc, %sc, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %n, %dst, @scene::@count : i64, !llvm.ptr
    %bg = layout.load %src, @scene::@background : !llvm.ptr -> i64
    layout.store %bg, %dst, @scene::@background : i64, !llvm.ptr
    %cd = layout.load %src, @scene::@clip_depth : !llvm.ptr -> i64
    %ct = layout.load %src, @scene::@clip_top : !llvm.ptr -> i64
    layout.store %cd, %dst, @scene::@clip_depth : i64, !llvm.ptr
    layout.store %ct, %dst, @scene::@clip_top : i64, !llvm.ptr
    %ot = layout.load %src, @scene::@open_top : !llvm.ptr -> i64
    %xt = layout.load %src, @scene::@xform_top : !llvm.ptr -> i64
    %gt = layout.load %src, @scene::@group_top : !llvm.ptr -> i64
    %ns = layout.load %src, @scene::@nest : !llvm.ptr -> i64
    layout.store %ot, %dst, @scene::@open_top : i64, !llvm.ptr
    layout.store %xt, %dst, @scene::@xform_top : i64, !llvm.ptr
    layout.store %gt, %dst, @scene::@group_top : i64, !llvm.ptr
    layout.store %ns, %dst, @scene::@nest : i64, !llvm.ptr
    return %c0 : i64
  ^full:
    return %enospc : i64
  }

  func.func @scene_bin(%s: !llvm.ptr, %rects: !llvm.ptr, %nr: i64, %clip: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %cmdsz = layout.size @scene_cmd
    %enomem = arith.constant -12 : i64
    %old = layout.load %s, @scene::@bins : !llvm.ptr -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %old, %none_z : !llvm.ptr
    %bins = scf.if %none -> (!llvm.ptr) {
      %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
      %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
      %nb = llvm.call @tilebin_new(%sw, %sh, %c64) : (i64, i64, i64) -> !llvm.ptr
      layout.store %nb, %s, @scene::@bins : !llvm.ptr, !llvm.ptr
      scf.yield %nb : !llvm.ptr
    } else {
      scf.yield %old : !llvm.ptr
    }
    %fail_z = llvm.mlir.zero : !llvm.ptr
    %fail = llvm.icmp "eq" %bins, %fail_z : !llvm.ptr
    cf.cond_br %fail, ^nomem, ^build
  ^build:
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %bounds = layout.addr %cmds, @scene_cmd::@x0 : !llvm.ptr
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %r = llvm.call @tilebin_build(%bins, %bounds, %cmdsz, %n, %rects, %nr, %clip) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  ^nomem:
    return %enomem : i64
  }

  func.func @scene_bins(%s: !llvm.ptr) -> !llvm.ptr {
    %c6 = arith.constant 6 : i64
    %b = layout.load %s, @scene::@bins : !llvm.ptr -> !llvm.ptr
    return %b : !llvm.ptr
  }

  //===-- drawing -------------------------------------------------------===//

  // One command (id) within the canvas clip.
  func.func private @scene_draw(%s: !llvm.ptr, %cv: !llvm.ptr, %id: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
    %color = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %p0 = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %p1 = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %p2 = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %p3 = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    %p4 = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %p5 = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
    %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
    %bw = arith.subi %x1, %x0 : i64
    %bh = arith.subi %y1, %y0 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %opacity = arith.shrui %color, %c24 : i64
    cf.switch %kind : i64, [
      default: ^done,
      1: ^rect,
      2: ^rrect,
      3: ^circle,
      4: ^tri,
      5: ^text,
      6: ^line,
      7: ^image(%p0, %p1, %p2, %p3, %opacity : i64, i64, i64, i64, i64),
      8: ^image(%x0, %y0, %bw, %bh, %c255 : i64, i64, i64, i64, i64),
      11: ^path,
      15: ^effect
    ]
  ^path:
    %sp = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %bins = layout.load %s, @scene::@bins : !llvm.ptr -> !llvm.ptr
    llvm.call @path_draw(%sp, %cv, %color, %bins, %id) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    cf.br ^done
  ^effect:
    // The frame's composited group (render/frame.mlir) over its box: the
    // clamped layer box, with the shadow's moved copy for a shadow.
    %fimg = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %fz = llvm.mlir.zero : !llvm.ptr
    %fhave = llvm.icmp "ne" %fimg, %fz : !llvm.ptr
    scf.if %fhave {
      %c1e = arith.constant 1 : i64
      %fb = llvm.alloca %c1e x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      %ob = llvm.alloca %c1e x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      func.call @scene_effect_box(%s, %id, %fb, %ob) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
      %ex = layout.load %ob, @box::@x0 : !llvm.ptr -> i64
      %ey = layout.load %ob, @box::@y0 : !llvm.ptr -> i64
      %iw = layout.load %fimg, @scene_image::@width : !llvm.ptr -> i64
      %ih = layout.load %fimg, @scene_image::@height : !llvm.ptr -> i64
      %alpha = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
      %fpx = func.call @scene_image_pixels(%fimg) : (!llvm.ptr) -> !llvm.ptr
      llvm.call @canvas_draw_image(%cv, %fpx, %iw, %ih, %ex, %ey, %iw, %ih, %alpha) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    }
    cf.br ^done
  ^rect:
    llvm.call @canvas_fill_rect(%cv, %p0, %p1, %p2, %p3, %color) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    cf.br ^done
  ^rrect:
    llvm.call @canvas_fill_round_rect(%cv, %p0, %p1, %p2, %p3, %p4, %color) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    cf.br ^done
  ^circle:
    llvm.call @canvas_fill_circle(%cv, %p0, %p1, %p2, %color) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    cf.br ^done
  ^tri:
    llvm.call @canvas_fill_triangle(%cv, %p0, %p1, %p2, %p3, %p4, %p5, %color) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    cf.br ^done
  ^text:
    %tl = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %sel = arith.cmpi slt, %p2, %p3 : i64
    scf.if %sel {
      llvm.call @text_layout_select(%tl, %cv, %p0, %p1, %p2, %p3, %p4) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    llvm.call @text_layout_draw(%tl, %cv, %p0, %p1, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    cf.br ^done
  ^line:
    llvm.call @canvas_draw_line(%cv, %p0, %p1, %p2, %p3, %color) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    cf.br ^done
  ^image(%dx: i64, %dy: i64, %dw: i64, %dh: i64, %alpha: i64):
    // An image command's own image at its opacity, or a shadow's blurred
    // one over its bounds.
    %img = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %nz = llvm.mlir.zero : !llvm.ptr
    %have = llvm.icmp "ne" %img, %nz : !llvm.ptr
    scf.if %have {
      %iw = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
      %ih = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
      // A planar image whose conversion cannot be allocated is not drawn;
      // the next damage of the region draws it again.
      %px = func.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
      %ok = llvm.icmp "ne" %px, %nz : !llvm.ptr
      scf.if %ok {
        llvm.call @canvas_draw_image(%cv, %px, %iw, %ih, %dx, %dy, %dw, %dh, %alpha) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
    }
    cf.br ^done
  ^done:
    return
  }

  // Applies clip command id (a push) to the canvas: canvas_clip_shape with
  // the 64 x 64 mask buffer.
  func.func private @apply_clip(%s: !llvm.ptr, %cv: !llvm.ptr, %id: i64, %mask: !llvm.ptr) {
    %c64 = arith.constant 64 : i64
    %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %shape = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %p0 = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %p1 = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %p2 = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %p3 = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    %p4 = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %p5 = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
    llvm.call @canvas_clip_shape(%cv, %mask, %c64, %shape, %p0, %p1, %p2, %p3, %p4, %p5) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  // The block's clip [x0, x1) x [y0, y1) without a mask.
  func.func private @block_clip(%cv: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %x0, %cv, @canvas::@clip_x0 : i64, !llvm.ptr
    layout.store %y0, %cv, @canvas::@clip_y0 : i64, !llvm.ptr
    layout.store %x1, %cv, @canvas::@clip_x1 : i64, !llvm.ptr
    layout.store %y1, %cv, @canvas::@clip_y1 : i64, !llvm.ptr
    layout.store %null, %cv, @canvas::@mask : !llvm.ptr, !llvm.ptr
    return
  }

  // One command of a block: a clip push goes on the stack (depth entries
  // at stack) and applies, a pop restores the block's clip and re-applies
  // the clips still open, anything else draws.  Returns the new depth.
  func.func private @step(%s: !llvm.ptr, %cv: !llvm.ptr, %id: i64, %depth: i64, %mask: !llvm.ptr, %stack: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c = func.call @cmd(%s, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
    // Only the level's own commands: an effect group's content is drawn
    // into its layer (render_group), the pop composites it.
    %grp = layout.load %c, @scene_cmd::@group : !llvm.ptr -> i64
    %mine = arith.cmpi eq, %grp, %level : i64
    cf.cond_br %mine, ^kind, ^out(%depth : i64)
  ^kind:
    cf.switch %kind : i64, [
      default: ^draw,
      9: ^push,
      10: ^pop
    ]
  ^push:
    %room = arith.cmpi slt, %depth, %c8 : i64
    cf.cond_br %room, ^pushed, ^out(%depth : i64)
  ^pushed:
    %sp = llvm.getelementptr %stack[%depth] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %id, %sp : i64, !llvm.ptr
    func.call @apply_clip(%s, %cv, %id, %mask) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %d1 = arith.addi %depth, %c1 : i64
    cf.br ^out(%d1 : i64)
  ^pop:
    %open = arith.cmpi sgt, %depth, %c0 : i64
    cf.cond_br %open, ^popped, ^out(%depth : i64)
  ^popped:
    %dm = arith.subi %depth, %c1 : i64
    func.call @block_clip(%cv, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    scf.for %k = %c0 to %dm step %c1 : i64 {
      %kp = llvm.getelementptr %stack[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kid = llvm.load %kp : !llvm.ptr -> i64
      func.call @apply_clip(%s, %cv, %kid, %mask) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    cf.br ^out(%dm : i64)
  ^draw:
    func.call @scene_draw(%s, %cv, %id) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^out(%depth : i64)
  ^out(%d: i64):
    return %d : i64
  }

  // The canvas clip's pixels set to 0 (transparent).
  func.func private @clear_clip(%cv: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %px = layout.load %cv, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
    %stride = layout.load %cv, @canvas::@stride : !llvm.ptr -> i64
    %x0 = layout.load %cv, @canvas::@clip_x0 : !llvm.ptr -> i64
    %y0 = layout.load %cv, @canvas::@clip_y0 : !llvm.ptr -> i64
    %x1 = layout.load %cv, @canvas::@clip_x1 : !llvm.ptr -> i64
    %y1 = layout.load %cv, @canvas::@clip_y1 : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %bytes = arith.muli %w, %c4 : i64
    %xo = arith.muli %x0, %c4 : i64
    %any = arith.cmpi sge, %w, %c1 : i64
    scf.if %any {
      scf.for %y = %y0 to %y1 step %c1 : i64 {
        %ro = arith.muli %y, %stride : i64
        %o = arith.addi %ro, %xo : i64
        %p = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %r = llvm.call @memset(%p, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      }
    }
    return
  }

  // Block [x0, x1) x [y0, y1) (at most 64 x 64) of tile (tx, ty).
  func.func private @render_block(%s: !llvm.ptr, %cv: !llvm.ptr, %tx: i64, %ty: i64, %size: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %mask: !llvm.ptr, %stack: !llvm.ptr) {
    %top = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @block_clip(%cv, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %bg = layout.load %s, @scene::@background : !llvm.ptr -> i64
    // A translucent background (a producer surface composed over what is
    // below it) replaces the block's pixels: cleared first.
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %bga = arith.shrui %bg, %c24 : i64
    %clear = arith.cmpi ne, %bga, %c255 : i64
    scf.if %clear {
      func.call @clear_clip(%cv) : (!llvm.ptr) -> ()
    }
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    %bins = layout.load %s, @scene::@bins : !llvm.ptr -> !llvm.ptr
    %nob_z = llvm.mlir.zero : !llvm.ptr
    %nob = llvm.icmp "eq" %bins, %nob_z : !llvm.ptr
    %usable = scf.if %nob -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %ts = llvm.call @tilebin_tile_size(%bins) : (!llvm.ptr) -> i64
      %same = arith.cmpi eq, %ts, %size : i64
      %cov = llvm.call @tilebin_covers(%bins, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %u = arith.andi %same, %cov : i1
      scf.yield %u : i1
    }
    scf.if %usable {
      %cols = llvm.call @tilebin_cols(%bins) : (!llvm.ptr) -> i64
      %row = arith.muli %ty, %cols : i64
      %t = arith.addi %row, %tx : i64
      // An occluded tile's first command repaints it all.
      %hid = llvm.call @tilebin_occluded(%bins, %t) : (!llvm.ptr, i64) -> i1
      scf.if %hid {
      } else {
        llvm.call @canvas_fill_rect(%cv, %x0, %y0, %w, %h, %bg) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      }
      %first = llvm.call @tilebin_first(%bins, %t) : (!llvm.ptr, i64) -> i64
      %n = llvm.call @tilebin_count(%bins, %t) : (!llvm.ptr, i64) -> i64
      %end = arith.addi %first, %n : i64
      %d = scf.for %i = %first to %end step %c1 iter_args(%dep = %c0) -> (i64) : i64 {
        %id = llvm.call @tilebin_ref(%bins, %i) : (!llvm.ptr, i64) -> i64
        %nd = func.call @step(%s, %cv, %id, %dep, %mask, %stack, %x0, %y0, %x1, %y1, %top) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        scf.yield %nd : i64
      }
    } else {
      llvm.call @canvas_fill_rect(%cv, %x0, %y0, %w, %h, %bg) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %cnt = layout.load %s, @scene::@count : !llvm.ptr -> i64
      %d = scf.for %j = %c0 to %cnt step %c1 iter_args(%dep = %c0) -> (i64) : i64 {
        %c = func.call @cmd(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %bx0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
        %by0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
        %bx1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
        %by1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
        %a0 = arith.cmpi slt, %bx0, %x1 : i64
        %a1 = arith.cmpi slt, %by0, %y1 : i64
        %a2 = arith.cmpi sgt, %bx1, %x0 : i64
        %a3 = arith.cmpi sgt, %by1, %y0 : i64
        %a01 = arith.andi %a0, %a1 : i1
        %a23 = arith.andi %a2, %a3 : i1
        %hit = arith.andi %a01, %a23 : i1
        %nd = scf.if %hit -> (i64) {
          %r = func.call @step(%s, %cv, %j, %dep, %mask, %stack, %x0, %y0, %x1, %y1, %top) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
          scf.yield %r : i64
        } else {
          scf.yield %dep : i64
        }
        scf.yield %nd : i64
      }
    }
    return
  }

  func.func @render_tile(%s: !llvm.ptr, %cv: !llvm.ptr, %tx: i64, %ty: i64, %size: i64) {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %cvsz = layout.size @canvas
    %ox0 = layout.load %cv, @canvas::@clip_x0 : !llvm.ptr -> i64
    %oy0 = layout.load %cv, @canvas::@clip_y0 : !llvm.ptr -> i64
    %ox1 = layout.load %cv, @canvas::@clip_x1 : !llvm.ptr -> i64
    %oy1 = layout.load %cv, @canvas::@clip_y1 : !llvm.ptr -> i64
    %tx0 = arith.muli %tx, %size : i64
    %ty0 = arith.muli %ty, %size : i64
    %tx1 = arith.addi %tx0, %size : i64
    %ty1 = arith.addi %ty0, %size : i64
    %x0 = arith.maxsi %tx0, %ox0 : i64
    %y0 = arith.maxsi %ty0, %oy0 : i64
    %x1 = arith.minsi %tx1, %ox1 : i64
    %y1 = arith.minsi %ty1, %oy1 : i64
    %hx = arith.cmpi slt, %x0, %x1 : i64
    %hy = arith.cmpi slt, %y0, %y1 : i64
    %some = arith.andi %hx, %hy : i1
    scf.if %some {
      %saved = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %mask = llvm.alloca %c1 x !llvm.array<4096 x i8> {alignment = 64 : i64} : (i64) -> !llvm.ptr
      %stack = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
      %k = llvm.call @memcpy(%saved, %cv, %cvsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.for %by = %y0 to %y1 step %c64 : i64 {
        %bye = arith.addi %by, %c64 : i64
        %by1 = arith.minsi %bye, %y1 : i64
        scf.for %bx = %x0 to %x1 step %c64 : i64 {
          %bxe = arith.addi %bx, %c64 : i64
          %bx1 = arith.minsi %bxe, %x1 : i64
          func.call @render_block(%s, %cv, %tx, %ty, %size, %bx, %by, %bx1, %by1, %mask, %stack) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        }
      }
      %r = llvm.call @memcpy(%cv, %saved, %cvsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // The boxes of effect pop q: its clamped layer box (scene_layer_box) and
  // the box its composited image covers (the layer box, united with the
  // layer box moved by the offset for a shadow).
  func.func @scene_effect_box(%s: !llvm.ptr, %q: i64, %lb: !llvm.ptr, %ob: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %fx = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %k = func.call @scene_layer_box(%s, %q, %lb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @scene_effect(%s, %q, %fx) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %f2 = llvm.getelementptr %fx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %f3 = llvm.getelementptr %fx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %dx = llvm.load %f2 : !llvm.ptr -> i64
    %dy = llvm.load %f3 : !llvm.ptr -> i64
    %x0 = layout.load %lb, @box::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %lb, @box::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %lb, @box::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %lb, @box::@y1 : !llvm.ptr -> i64
    %sx0 = arith.addi %x0, %dx : i64
    %sy0 = arith.addi %y0, %dy : i64
    %sx1 = arith.addi %x1, %dx : i64
    %sy1 = arith.addi %y1, %dy : i64
    %a0 = arith.minsi %x0, %sx0 : i64
    %a1 = arith.minsi %y0, %sy0 : i64
    %a2 = arith.maxsi %x1, %sx1 : i64
    %a3 = arith.maxsi %y1, %sy1 : i64
    layout.store %a0, %ob, @box::@x0 : i64, !llvm.ptr
    layout.store %a1, %ob, @box::@y0 : i64, !llvm.ptr
    layout.store %a2, %ob, @box::@x1 : i64, !llvm.ptr
    layout.store %a3, %ob, @box::@y1 : i64, !llvm.ptr
    return
  }

  // floor(a / 64).
  func.func private @tile_of(%a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %q = arith.divsi %a, %c64 : i64
    %r = arith.remsi %a, %c64 : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %q1 = arith.subi %q, %c1 : i64
    %f = arith.select %neg, %q1, %q : i64
    return %f : i64
  }

  // Block (tx, ty) of the 64-pixel grid inside [x0, x1) x [y0, y1) of
  // effect group q's content (commands first .. q - 1, group push p),
  // drawn through a private copy of canvas cv.
  func.func private @group_block(%s: !llvm.ptr, %cv0: !llvm.ptr, %q: i64, %push: i64, %first: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %tx: i64, %ty: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %cvsz = layout.size @canvas
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %mask = llvm.alloca %c1 x !llvm.array<4096 x i8> {alignment = 64 : i64} : (i64) -> !llvm.ptr
    %stack = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %k = llvm.call @memcpy(%cv, %cv0, %cvsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ox = arith.muli %tx, %c64 : i64
    %oy = arith.muli %ty, %c64 : i64
    %ox1 = arith.addi %ox, %c64 : i64
    %oy1 = arith.addi %oy, %c64 : i64
    %bx0 = arith.maxsi %ox, %x0 : i64
    %by0 = arith.maxsi %oy, %y0 : i64
    %bx1 = arith.minsi %ox1, %x1 : i64
    %by1 = arith.minsi %oy1, %y1 : i64
    func.call @block_clip(%cv, %bx0, %by0, %bx1, %by1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %d = scf.for %j = %first to %q step %c1 iter_args(%dep = %c0) -> (i64) : i64 {
      %cj = func.call @cmd(%s, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %ax0 = layout.load %cj, @scene_cmd::@x0 : !llvm.ptr -> i64
      %ay0 = layout.load %cj, @scene_cmd::@y0 : !llvm.ptr -> i64
      %ax1 = layout.load %cj, @scene_cmd::@x1 : !llvm.ptr -> i64
      %ay1 = layout.load %cj, @scene_cmd::@y1 : !llvm.ptr -> i64
      %kind = layout.load %cj, @scene_cmd::@kind : !llvm.ptr -> i64
      %a0 = arith.cmpi slt, %ax0, %bx1 : i64
      %a1 = arith.cmpi slt, %ay0, %by1 : i64
      %a2 = arith.cmpi sgt, %ax1, %bx0 : i64
      %a3 = arith.cmpi sgt, %ay1, %by0 : i64
      %a01 = arith.andi %a0, %a1 : i1
      %a23 = arith.andi %a2, %a3 : i1
      %hit0 = arith.andi %a01, %a23 : i1
      // Clip pushes and pops keep the stack whatever their bounds.
      %c9 = arith.constant 9 : i64
      %c10 = arith.constant 10 : i64
      %k9 = arith.cmpi eq, %kind, %c9 : i64
      %k10 = arith.cmpi eq, %kind, %c10 : i64
      %kc = arith.ori %k9, %k10 : i1
      %hit = arith.ori %hit0, %kc : i1
      %nd = scf.if %hit -> (i64) {
        %r = func.call @step(%s, %cv, %j, %dep, %mask, %stack, %bx0, %by0, %bx1, %by1, %push) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        scf.yield %r : i64
      } else {
        scf.yield %dep : i64
      }
      scf.yield %nd : i64
    }
    return
  }

  func.func @render_group(%s: !llvm.ptr, %cv: !llvm.ptr, %q: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c = func.call @cmd(%s, %q) : (!llvm.ptr, i64) -> !llvm.ptr
    %push = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %first = arith.addi %push, %c1 : i64
    %ty0 = func.call @tile_of(%y0) : (i64) -> i64
    %tx0 = func.call @tile_of(%x0) : (i64) -> i64
    %ylast = arith.subi %y1, %c1 : i64
    %xlast = arith.subi %x1, %c1 : i64
    %ty1a = func.call @tile_of(%ylast) : (i64) -> i64
    %tx1a = func.call @tile_of(%xlast) : (i64) -> i64
    %ty1 = arith.addi %ty1a, %c1 : i64
    %tx1 = arith.addi %tx1a, %c1 : i64
    // Blocks of the surface's 64-pixel grid (so paths find their binned
    // tiles), each drawing the content in draw order: disjoint pixels,
    // one block per iteration of a parallel loop.
    %bw = arith.subi %tx1, %tx0 : i64
    %bh = arith.subi %ty1, %ty0 : i64
    %nb0 = arith.muli %bw, %bh : i64
    %pw = arith.cmpi sgt, %bw, %c0 : i64
    %ph = arith.cmpi sgt, %bh, %c0 : i64
    %pp = arith.andi %pw, %ph : i1
    %nb = arith.select %pp, %nb0, %c0 : i64
    work.parallel_for %c0 to %nb {
    ^bb0(%i: i64):
      %ry = arith.divsi %i, %bw : i64
      %rx = arith.remsi %i, %bw : i64
      %ty = arith.addi %ty0, %ry : i64
      %tx = arith.addi %tx0, %rx : i64
      func.call @group_block(%s, %cv, %q, %push, %first, %x0, %y0, %x1, %y1, %tx, %ty) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      work.parallel_yield
    }
    return
  }
}
