// Records of the 2D renderer (guest/render): canvas descriptors, damage
// trackers, retained scenes and their commands, tile bins, the compositor's
// state, the frame renderer's job, its render graph and scratch arena.  Field meanings are documented in the
// owning modules' headers.
module {
  // render/canvas.mlir; the leading {pixels, width, height, stride} words are
  // the `render` dialect's surface layout.  Clip x1/y1 are exclusive.
  // @mask: the complex clip's 8-bit coverage (null: none), origin
  // (mask_x, mask_y), stride bytes per row.
  layout.struct @canvas expect_size 96 {
    layout.field @pixels : !llvm.ptr
    layout.field @width : i64
    layout.field @height : i64
    layout.field @stride : i64
    layout.field @clip_x0 : i64
    layout.field @clip_y0 : i64
    layout.field @clip_x1 : i64
    layout.field @clip_y1 : i64
    layout.field @mask : !llvm.ptr
    layout.field @mask_x : i64
    layout.field @mask_y : i64
    layout.field @mask_stride : i64
  }

  // render/dirty.mlir: a damage tile bitmap; row r's word has bit c set
  // when tile (c, r) is damaged.
  // render/dirty.mlir: the compositor's rectangle-list capacity per
  // damage region (dirty_rects max; 4 words per rectangle), and the most
  // regions dirty_rects ever keeps (one bit each in its merge closure).
  layout.const @DIRTY_RECTS = 16
  layout.const @DIRTY_REGIONS_MAX = 64

  layout.struct @dirty expect_size 560 {
    layout.field @tile : i64
    layout.field @cols : i64
    layout.field @rows : i64
    layout.field @width : i64
    layout.field @height : i64
    layout.field @count : i64
    layout.field @bits : i64 count 64
  }

  // render/scene.mlir: a retained scene.
  // @open_top is the innermost open group of any kind (clip, transform,
  // effect), @xform_top / @group_top the innermost open transform and
  // effect group (-1: none); @nest counts every open group.
  layout.struct @scene expect_size 664 {
    layout.field @cmds : !llvm.ptr
    layout.field @count : i64
    layout.field @capacity : i64
    layout.field @width : i64
    layout.field @height : i64
    layout.field @background : i64
    layout.field @bins : !llvm.ptr
    layout.field @clip_depth : i64
    layout.field @clip_top : i64
    layout.field @damage : @dirty
    layout.field @open_top : i64
    layout.field @xform_top : i64
    layout.field @group_top : i64
    layout.field @nest : i64
  }
  // Groups (clip, transform and effect pushes) nest at most this deep in
  // all.
  layout.const @SCENE_NEST_MAX = 8
  // render/scene.mlir effect groups: opacity (p0 alpha 0..255), blur (p0
  // radius 1..10), drop shadow (p0, p1 offset, p2 radius, colour).
  layout.const @SCENE_FX_OPACITY = 1
  layout.const @SCENE_FX_BLUR = 2
  layout.const @SCENE_FX_SHADOW = 3

  // render/scene.mlir: one draw command; the parameters' meaning depends on
  // the kind.  @aux is an image command's @scene_image, a path command's
  // @scene_path, or a shadow command's or effect pop's image for the
  // current frame (render/frame.mlir).  @scope, @xform and @group are the
  // innermost clip push, transform push and effect push open when the
  // command was added (-1: none), @outer the innermost open group of any
  // kind before a push.  Bounds x0..y1 and the opaque box ox0..oy1 form a
  // @bin_rec.
  layout.struct @scene_cmd expect_size 168 {
    layout.field @kind : i64
    layout.field @color : i64
    layout.field @x0 : i64
    layout.field @y0 : i64
    layout.field @x1 : i64
    layout.field @y1 : i64
    layout.field @ox0 : i64
    layout.field @oy0 : i64
    layout.field @ox1 : i64
    layout.field @oy1 : i64
    layout.field @p0 : i64
    layout.field @p1 : i64
    layout.field @p2 : i64
    layout.field @p3 : i64
    layout.field @p4 : i64
    layout.field @p5 : i64
    layout.field @aux : !llvm.ptr
    layout.field @scope : i64
    layout.field @xform : i64
    layout.field @group : i64
    layout.field @outer : i64
  }

  // render/path.mlir: a path in user space, a growable array of binary32
  // words: per element its verb (PATH_MOVE, PATH_LINE, PATH_QUAD,
  // PATH_CUBIC, PATH_CLOSE) followed by its 2, 2, 4, 6 or 0 coordinates.
  layout.const @PATH_MOVE = 0
  layout.const @PATH_LINE = 1
  layout.const @PATH_QUAD = 2
  layout.const @PATH_CUBIC = 3
  layout.const @PATH_CLOSE = 4
  layout.struct @path expect_size 32 {
    layout.field @refs : i64
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @words : !llvm.ptr
  }

  // render/path.mlir: a path flattened into device space (a path
  // command's aux), reference counted like images: its fill rule, the
  // segments' integer bounding box, the source (path, style, stroke width,
  // paint image and its user-space rectangle) and the matrix it was
  // flattened with, the device-to-texel map of the paint, then @nseg
  // segments {x0, y0, x1, y1} (binary32, device pixels) at @segs.
  layout.const @PATH_FILL_NONZERO = 0
  layout.const @PATH_FILL_EVENODD = 1
  layout.const @PATH_STROKE = 2
  layout.struct @scene_path expect_size 224 {
    layout.field @refs : i64
    layout.field @rule : i64
    layout.field @nseg : i64
    layout.field @bx0 : i64
    layout.field @by0 : i64
    layout.field @bx1 : i64
    layout.field @by1 : i64
    layout.field @src : !llvm.ptr
    layout.field @style : i64
    layout.field @width : f64
    layout.field @img : !llvm.ptr
    layout.field @ix : f64
    layout.field @iy : f64
    layout.field @iw : f64
    layout.field @ih : f64
    layout.field @m : f64 count 6
    layout.field @inv : f64 count 6
    layout.field @segs : !llvm.ptr
  }

  // render/path.mlir: the state of one flattening (scene_path_new): the
  // device-space segments so far (binary32 {x0, y0, x1, y1}) and their
  // bounding box, the matrix, the user-space flattening tolerance, the
  // current subpath's polyline (binary64 {x, y}) and the first error.
  layout.struct @path_build expect_size 144 {
    layout.field @segs : !llvm.ptr
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @err : i64
    layout.field @minx : f64
    layout.field @miny : f64
    layout.field @maxx : f64
    layout.field @maxy : f64
    layout.field @m : f64 count 6
    layout.field @tol : f64
    layout.field @pts : !llvm.ptr
    layout.field @npts : i64
    layout.field @ptcap : i64
  }

  // render/tilebin.mlir: stored edge segments of one path command: its
  // entries (@path_tile, one per tile of its tile box tx0 .. tx0 + tcols
  // x ty0 .. ty0 + trows, row-major) start at entry @ent (-1: the path was
  // not binned this build).
  layout.struct @path_tab expect_size 40 {
    layout.field @ent : i64
    layout.field @tx0 : i64
    layout.field @ty0 : i64
    layout.field @tcols : i64
    layout.field @trows : i64
  }
  // One tile of a path: its tile-local segments [first, first + count)
  // of the segment array and the winding number at the tile's top-left
  // corner.
  layout.struct @path_tile expect_size 24 {
    layout.field @first : i64
    layout.field @count : i64
    layout.field @backdrop : i64
  }
  // A binning worker's local append buffer: tile-local segment records
  // (@seg_rec) and per-tile counters, reused across builds.
  layout.struct @seg_local expect_size 40 {
    layout.field @recs : !llvm.ptr
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @counts : !llvm.ptr
    layout.field @ccap : i64
  }
  // One record of a local buffer: the path-local tile index and the
  // tile-local segment (binary32).
  layout.struct @seg_rec expect_size 24 {
    layout.field @tile : i64
    layout.field @x0 : f32
    layout.field @y0 : f32
    layout.field @x1 : f32
    layout.field @y1 : f32
  }

  // render/scene.mlir: a reference-counted image whose samples follow
  // the header: @format SCENE_IMAGE_ARGB, premultiplied 0xAARRGGBB words
  // (stride width * 4), or SCENE_IMAGE_YCBCR, opaque 8-bit Y'CbCr planes
  // (Y', then Cb, then Cr, each row-contiguous) that @planes describes and
  // that the GPU renderer converts; @argb is the image's lazily made CPU
  // conversion (null until a CPU renderer draws it).  @opaque is 1 when
  // every pixel's alpha is 255.
  layout.const @SCENE_IMAGE_ARGB = 0
  layout.const @SCENE_IMAGE_YCBCR = 1
  // @conv and @conv_wait (planar images only): the convert-once cell of
  // @argb, SCENE_CONV_EMPTY until a CPU renderer first needs the pixels,
  // _BUSY while one converts them, then _READY or _FAILED; the wait
  // object is signalled (1 ready, 0 failed) when the conversion ends.
  layout.const @SCENE_CONV_EMPTY = 0
  layout.const @SCENE_CONV_BUSY = 1
  layout.const @SCENE_CONV_READY = 2
  layout.const @SCENE_CONV_FAILED = 3
  layout.struct @scene_image expect_size 192 {
    layout.field @refs : i64
    layout.field @width : i64
    layout.field @height : i64
    layout.field @opaque : i64
    layout.field @format : i64
    layout.field @argb : !llvm.ptr
    layout.field @planes : @ycbcr
    layout.field @conv : i64
    layout.field @conv_wait : @wait
    layout.field @pad : i64             // pixels stay 64-byte aligned
  }

  // render/tilebin.mlir: a tile-bin set's header.
  layout.const @TILEBIN_PAIR_GRAIN = 16384
  layout.struct @tilebin expect_size 216 {
    layout.field @width : i64
    layout.field @height : i64
    layout.field @tile : i64
    layout.field @cols : i64
    layout.field @rows : i64
    layout.field @tiles : i64
    layout.field @kc : !llvm.ptr        // chunk counts / cursors, then occluders
    layout.field @kc_cap : i64          // words
    layout.field @offsets : !llvm.ptr
    layout.field @refs : !llvm.ptr
    layout.field @refs_cap : i64
    layout.field @clips : !llvm.ptr
    layout.field @items : !llvm.ptr
    layout.field @nitems : i64
    layout.field @ax0 : i64
    layout.field @ay0 : i64
    layout.field @ax1 : i64
    layout.field @ay1 : i64
    layout.field @occ : !llvm.ptr
    layout.field @segs : !llvm.ptr      // binary32 {x0, y0, x1, y1} per segment
    layout.field @nsegs : i64           // reserved (atomic; may pass the capacity)
    layout.field @segs_cap : i64
    layout.field @ents : !llvm.ptr      // @path_tile entries
    layout.field @nents : i64           // reserved (atomic)
    layout.field @ents_cap : i64
    layout.field @ptab : !llvm.ptr      // @path_tab per command id
    layout.field @ptab_cap : i64
  }

  // render/tilebin.mlir: a bounds record {x0, y0, x1, y1}, x1/y1 exclusive.
  layout.struct @box expect_size 32 {
    layout.field @x0 : i64
    layout.field @y0 : i64
    layout.field @x1 : i64
    layout.field @y1 : i64
  }

  // render/tilebin.mlir: a binned record: its bounds and its opaque box
  // (empty when it covers nothing opaquely).
  layout.struct @bin_rec expect_size 64 {
    layout.field @bounds : @box
    layout.field @opaque : @box
  }

  // render/compositor.mlir: the single compositor instance.  The wait
  // objects (sched/wait.mlir, 32 B) and the timer (sched/timer.mlir, 48 B)
  // are opaque storage here.  Index i of @surfaces, @canvases and @stale is
  // one of the two flipped buffers; @front is the one on scanout 0.  The
  // view: letterbox and image command ids and the shown image's size (0:
  // none).  @transient counts the transient overlays shown
  // (compositor_transient).  Layers (compositor_layer_*): @layers is the
  // table of layers given to the compositor, @blocks the command blocks
  // (render/layer.mlir) of which the first @nblocks exist in the live
  // scene, block k showing the k-th shown layer in z order (@bentry[k]
  // its entry, -1: none); @seq numbers
  // the table's entries in arrival order; @anims counts the animating
  // layers.  @dq holds
  // the completions of superseded animations (@dq_n of them) until the
  // present loop calls them; @dl (@dl_n of them) and @gone are the
  // loop's own lists of a frame: completions to call and surfaces to
  // give back.  @reports holds
  // the @nreports pending compositor_report tags.  @scale is the display
  // scale (compositor_scale).  Background: @wall_src the wallpaper image
  // given (null: none), @wall its display-size copy (null: none), @frost
  // the frost image (null: not made); @bg_gen counts the changes that
  // call for both again (wallpaper, display size, scheme), @bg_built the
  // generation last made, @bg_busy 1 while a build task runs.  @spools: per-block render pools
  // (cpu_surfaces), null until used.
  // Fullscreen (compositor_fullscreen): @fs held, @fs_busy a producer
  // holds the back buffer (fullscreen_begin .. _commit), @fs_pending the
  // frame waiting for the next tick (COMP_FS_*), @fs_img / @fs_w / @fs_h
  // an image frame and its size, @fs_rect the pixels frame's rectangle,
  // @fs_whole its letterbox was painted (the whole surface goes to the
  // host), @fs_report print its digest, @fs_exit fullscreen ended (the
  // loop marks both buffers stale), @fs_clear[i] buffer i is black on
  // the guest and the host outside that {x, y, w, h} (w = 0: unknown),
  // @fs_wait signalled when a frame was flipped, @fs_canvas the
  // producer's canvas, @bypassed frames presented without composition.
  layout.const @COMP_FS_NONE = 0
  layout.const @COMP_FS_PIXELS = 1
  layout.const @COMP_FS_IMAGE = 2
  // Layers: at most COMP_LAYERS entries; a table entry's state
  // (COMP_LAYER_FREE, _SHOWN, _HIDING: hidden, its surface given back
  // after the next frame, _IDLE: an image layer not shown) and content
  // kind (COMP_KIND_SURFACE: a producer surface, COMP_KIND_IMAGE: a scene
  // image, compositor_image_layer_new).  Values of a placement:
  // COMP_V_X, _Y, _W, _H, _OPACITY (COMP_VALUES words).
  layout.const @COMP_LAYERS = 64
  layout.const @COMP_LAYER_FREE = 0
  layout.const @COMP_LAYER_SHOWN = 1
  layout.const @COMP_LAYER_HIDING = 2
  layout.const @COMP_LAYER_IDLE = 3
  layout.const @COMP_KIND_SURFACE = 0
  layout.const @COMP_KIND_IMAGE = 1
  layout.const @COMP_VALUES = 5
  layout.const @COMP_V_X = 0
  layout.const @COMP_V_Y = 1
  layout.const @COMP_V_W = 2
  layout.const @COMP_V_H = 3
  layout.const @COMP_V_OPACITY = 4
  // compositor_layer_animate flags: hide the layer when it lands.
  layout.const @COMP_ANIM_HIDE = 1
  // Queued completions of superseded animations; the loop's per-frame
  // completion list (the queue, landed and hidden animations) and the
  // surfaces it gives back after a frame (hidden and swapped out).
  layout.const @COMP_DONE = 128
  layout.const @COMP_DONE_FRAME = 256
  layout.const @COMP_GONE = 128
  // Pending compositor_report tags; display listeners.
  layout.const @COMP_REPORTS = 8
  layout.const @COMP_LISTENERS = 8
  // Live scene: the wallpaper image (command 0), then the layer blocks
  // from COMP_CMD_BLOCKS on: COMP_CAPACITY = 1 + COMP_LAYERS *
  // LAYER_BLOCK commands.
  layout.const @COMP_CMD_WALL = 0
  layout.const @COMP_CMD_BLOCKS = 1
  layout.const @COMP_CAPACITY = 897
  // The screen presenter (render/screen.mlir): its layers' z (below
  // every other layer) and the letterbox colour (opaque black, the
  // convention of picture and video presenters around a picture of
  // another aspect; also the video window's, media/videowin.mlir).
  layout.const @COMP_Z_SCREEN = -1
  layout.const @COMP_LETTERBOX = 4278190080
  // Display scale (compositor_scale): integer 1 .. COMP_SCALE_MAX.
  layout.const @COMP_SCALE_MAX = 4
  layout.struct @compositor {
    layout.field @surfaces : !llvm.ptr count 2
    layout.field @front : i64
    layout.field @pool : !llvm.ptr
    layout.field @live : !llvm.ptr
    layout.field @render : !llvm.ptr
    layout.field @lock : i64
    layout.field @frame_req : i64
    layout.field @display_req : i64    // display change to apply (listener)
    layout.field @width : i64
    layout.field @height : i64
    layout.field @presents : i64
    layout.field @last_ns : i64
    layout.field @min_gap : i64
    layout.field @max_gap : i64
    layout.field @failures : i64
    layout.field @last_status : i64
    layout.field @t0 : i64
    layout.field @tick : i64
    layout.field @transient : i64
    layout.field @wake : i64 count 4
    layout.field @tick_wait : i64 count 4
    layout.field @timer : i64 count 6
    layout.field @canvases : @canvas count 2
    layout.field @stale : @dirty count 2
    layout.field @gpur : !llvm.ptr      // GPU renderer (null: CPU only)
    layout.field @gpu_last : i64        // the last frame ran on the GPU
    layout.field @gpu_fallbacks : i64   // GPU frames the CPU rendered instead
    layout.field @layers : @comp_layer count @COMP_LAYERS
    layout.field @blocks : @layer_block count @COMP_LAYERS
    layout.field @nblocks : i64
    layout.field @bentry : i64 count @COMP_LAYERS
    layout.field @seq : i64
    layout.field @anims : i64
    layout.field @dq : @comp_done count @COMP_DONE
    layout.field @dq_n : i64
    layout.field @dl : @comp_done count @COMP_DONE_FRAME
    layout.field @dl_n : i64
    layout.field @gone : !llvm.ptr count @COMP_GONE
    layout.field @reports : !llvm.ptr count @COMP_REPORTS
    layout.field @nreports : i64
    layout.field @scale : i64
    layout.field @wall_src : !llvm.ptr
    layout.field @wall : !llvm.ptr
    layout.field @frost : !llvm.ptr
    layout.field @bg_gen : i64
    layout.field @bg_built : i64
    layout.field @bg_busy : i64
    layout.field @fs : i64
    layout.field @fs_busy : i64
    layout.field @fs_pending : i64
    layout.field @fs_img : !llvm.ptr
    layout.field @fs_w : i64
    layout.field @fs_h : i64
    layout.field @fs_rect : i64 count 4
    layout.field @fs_whole : i64
    layout.field @fs_report : i64
    layout.field @fs_exit : i64
    layout.field @fs_clear : i64 count 8
    layout.field @fs_wait : i64 count 4
    layout.field @fs_canvas : @canvas
    layout.field @bypassed : i64
    layout.field @wlo : !llvm.ptr       // Wayland output (null: scanout 0)
    layout.field @spools : !llvm.ptr count @COMP_LAYERS
  }

  // render/compositor.mlir: a layer's decoration (compositor_layer_show's
  // style, copied): corner radius (device pixels), material (MATERIAL_*),
  // shadow (SHADOW_*), border width (device pixels, inside the edge) and
  // border colour role (TH_*).
  layout.struct @comp_style expect_size 48 {
    layout.field @radius : i64
    layout.field @material : i64
    layout.field @shadow : i64
    layout.field @border_w : i64
    layout.field @border_color : i64
    layout.field @flags : i64           // COMP_STYLE_* bits
  }
  // @comp_style::@flags: the compositor itself keeps the layer at
  // (0, 0, display w, display h), from the show on and at every display
  // rebuild before the first frame at the new size.
  layout.const @COMP_STYLE_FILL = 1
  // render/anim.mlir: an animation of COMP_VALUES values from @from to
  // @to over @ms milliseconds of the 60 Hz grid from tick @k0 with timing
  // curve @curve (CURVE_*); @flags (COMP_ANIM_*) and the completion
  // @done(@ctx, surf, completed) are the compositor's.
  layout.struct @comp_anim expect_size 128 {
    layout.field @k0 : i64
    layout.field @ms : i64
    layout.field @curve : i64
    layout.field @flags : i64
    layout.field @from : i64 count 5
    layout.field @to : i64 count 5
    layout.field @done : !llvm.ptr
    layout.field @ctx : !llvm.ptr
  }
  // render/compositor.mlir: a table entry: the surface (holding a
  // reference; an image layer: the entry's own address, its handle),
  // state (COMP_LAYER_*), arrival number, z (larger is nearer), the shown
  // values @cur (COMP_V_*: the placement and opacity drawn now; the
  // resting ones when not animating), the style, whether it animates and
  // its animation, the surface a swap replaced (given back after the
  // next frame; null: none), the content kind (COMP_KIND_*), an image
  // layer's image (holding a reference), whether its handle was freed
  // (the entry goes when the layer is hidden), and the surface commits a
  // pending report waits to see latched (@req: compositor_report).
  layout.struct @comp_layer expect_size 296 {
    layout.field @surf : !llvm.ptr
    layout.field @state : i64
    layout.field @seq : i64
    layout.field @z : i64
    layout.field @cur : i64 count 5
    layout.field @style : @comp_style
    layout.field @animating : i64
    layout.field @anim : @comp_anim
    layout.field @old : !llvm.ptr
    layout.field @kind : i64
    layout.field @img : !llvm.ptr
    layout.field @freed : i64
    layout.field @req : i64
  }
  // render/compositor.mlir: one build of the wallpaper's display image
  // and the frost (bg_main, a batch task): generation @gen of @st's
  // background from wallpaper @src (a reference; null: none) at @w x @h.
  layout.struct @comp_bg_job expect_size 40 {
    layout.field @st : !llvm.ptr
    layout.field @gen : i64
    layout.field @src : !llvm.ptr
    layout.field @w : i64
    layout.field @h : i64
  }
  // render/compositor.mlir: a completion to call, done(ctx, surf,
  // completed).
  layout.struct @comp_done expect_size 32 {
    layout.field @fn : !llvm.ptr
    layout.field @ctx : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @completed : i64
  }

  // render/layer.mlir: a layer's command block (LAYER_BLOCK commands from
  // id @base: LAYER_B_*), whether it draws anything (@used), the images
  // its image and frost commands hold, and the geometry {x, y, w, h,
  // radius, border width} its corner paths were built for (@key[0] = -1:
  // none yet).
  layout.const @LAYER_BLOCK = 14
  layout.const @LAYER_B_SHADOW = 0
  layout.const @LAYER_B_CLIP = 1
  layout.const @LAYER_B_FROST = 2
  layout.const @LAYER_B_HILITE = 3
  layout.const @LAYER_B_IMAGE = 4
  layout.const @LAYER_B_UNCLIP = 5
  layout.const @LAYER_B_STRIP = 6
  layout.const @LAYER_B_CORNER = 10
  layout.struct @layer_block expect_size 80 {
    layout.field @base : i64
    layout.field @used : i64
    layout.field @img : !llvm.ptr
    layout.field @frost : !llvm.ptr
    layout.field @key : i64 count 6
  }
  // render/layer.mlir: what a block draws: the surface image (null:
  // none), the frost image (display size; null: none), the placement and
  // opacity (0..255), the style, the display size and scale.
  layout.struct @layer_look expect_size 128 {
    layout.field @img : !llvm.ptr
    layout.field @frost : !llvm.ptr
    layout.field @x : i64
    layout.field @y : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @opacity : i64
    layout.field @style : @comp_style
    layout.field @dw : i64
    layout.field @dh : i64
    layout.field @scale : i64
  }

  // render/frame.mlir: a frame's render graph and scratch arena, the
  // local segment buffers of its segment pass (@seg_pool) and the first
  // scratch handle of each render-graph pass (@pass_tab, @pass_cap words).
  layout.struct @render_pool expect_size 40 {
    layout.field @graph : !llvm.ptr
    layout.field @arena : !llvm.ptr
    layout.field @segs : !llvm.ptr
    layout.field @pass_tab : !llvm.ptr
    layout.field @pass_cap : i64
  }

  // render/tilebin.mlir tilebin_seg_paths: the local segment buffers of
  // one renderer's segment passes.  Each CPU caches one buffer in its own
  // 64-byte slot (taken and returned with one atomic exchange on a line
  // no other CPU writes); an iteration that finds its slot empty (another
  // iteration on that CPU holds it, or it migrated mid-path) takes one
  // from the overflow list under @lock, or makes one.
  layout.struct @seg_slot expect_size 64 {
    layout.field @buf : !llvm.ptr
    layout.field @pad : i64 count 7
  }
  layout.struct @seg_pool expect_size 4120 {
    layout.field @slots : @seg_slot count @MAX_CPUS
    layout.field @lock : i64
    layout.field @lfree : !llvm.ptr
    layout.field @nbuf : i64             // buffers made (cached or listed)
  }
  // One local segment buffer of a @seg_pool.
  layout.struct @seg_buf expect_size 48 {
    layout.field @next : !llvm.ptr
    layout.field @local : @seg_local
  }

  // render/rendergraph.mlir: a render graph; growable arrays of passes,
  // edges, the schedule order (one word per pass) and the level starts.
  layout.struct @rendergraph expect_size 72 {
    layout.field @passes : !llvm.ptr
    layout.field @edges : !llvm.ptr
    layout.field @order : !llvm.ptr
    layout.field @stack : !llvm.ptr     // level starts (cap_pass + 1 words)
    layout.field @npass : i64
    layout.field @cap_pass : i64
    layout.field @nedge : i64
    layout.field @cap_edge : i64
    layout.field @nlevels : i64
  }

  // render/rendergraph.mlir: one pass (caller's kind and argument,
  // remaining in-degree, first out-edge or -1, scheduled position or -1).
  layout.struct @rg_pass expect_size 40 {
    layout.field @kind : i64
    layout.field @arg : i64
    layout.field @indeg : i64
    layout.field @head : i64
    layout.field @pos : i64
  }

  // render/rendergraph.mlir: one edge in its source's out-list.
  layout.struct @rg_edge expect_size 16 {
    layout.field @to : i64
    layout.field @next : i64
  }

  // render/scratchalloc.mlir: a transient-target arena; requests, their
  // indices sorted by offset, the backing block.
  layout.struct @scratch_arena expect_size 48 {
    layout.field @reqs : !llvm.ptr
    layout.field @sorted : !llvm.ptr
    layout.field @count : i64
    layout.field @cap : i64
    layout.field @base : !llvm.ptr
    layout.field @base_size : i64
  }

  // render/scratchalloc.mlir: one target (bytes rounded to 64, pass
  // positions first..last, offset in the block).
  layout.struct @scratch_req expect_size 32 {
    layout.field @size : i64
    layout.field @first : i64
    layout.field @last : i64
    layout.field @offset : i64
  }
}
