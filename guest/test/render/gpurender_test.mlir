// GPU renderer tests (guest/render/gpurender.mlir) against a 3D-capable
// virtio-gpu (verify case `gpu-gl`: virtio-gpu-gl-pci with virglrenderer)
// and the CPU fallback on a 2D-only one (case `gpu`).
//
// test_gpu3d_matches_cpu renders one 640 x 480 scene twice: on the CPU
// (render/frame.mlir render_frame, the reference renderer) and on the
// host GPU (gpur_render into a 3D surface, read back with
// TRANSFER_FROM_HOST_3D), first with vertices in mapped host blobs, then
// with a second renderer writing them inline.  The scene is the boot
// showcase (drop shadow, rounded rects, text, rects, disc, triangle) plus
// lines, an image drawn at its size and scaled, a rect clip and
// translucent overlapping discs.  Both renders must agree within the
// tolerance of different rounding and of the CPU renderer's per-tile
// line clipping (render/canvas.mlir: a line clipped at a tile edge may
// move by under a pixel): no 16 x 16 block's mean absolute channel
// difference exceeds 16 (no misplaced or missing shape: a missing 16 x 16
// patch of a mid-grey shape alone gives about 128), at most 0.5% of the
// pixels differ by more than 16 in a channel (anti-aliased edges,
// filtering and 1-pixel line shifts only), and the mean absolute channel
// difference is at most 1.0.  It prints
//   GPU3D DIFF <path> max M over16 N mean1000 K block16mean1000 B worst
//       block at X,Y
// Then a partial frame: one rect changes colour, only its damage is
// rendered into a second surface after copying the rest from the first
// (copy-forward on the GPU), and the result must again match the CPU
// render of the changed scene.  The renderer's statistics must show the
// frames submitted and batched draws.
// test_gpu3d_nested_clips renders a scene of nested shape clips (round
// rect, disc and triangle clips inside each other, one chain eight deep,
// rect clips between them) holding rects, text, discs and lines on both
// renderers and compares them with the same tolerance: the GPU's clip
// stack (fragment-shader constants, one slot per open shape clip) must
// multiply the clips' coverages as the CPU renderer's nested clip masks
// do.
// test_gpu3d_lcd_text renders the showcase scene and the nested-clip scene
// with subpixel glyph masks, RGB and then BGR stripes
// (glyph_subpixel_set; the previous order is restored), on both
// renderers and compares them with the same tolerance: the GPU's
// subpixel pipeline (RGB atlas, per-channel coverage, dual-source blend)
// must composite each channel as canvas_fill_mask_lcd does.
// test_gpu3d_ycbcr checks the GPU's Y'CbCr conversion and scaling
// (pipeline 7) against the CPU path it replaces: planar scene images
// (scene_ycbcr_new) of tools/fixtures/test.jpg (jpeg_decode_ycbcr, 4:2:0
// full range) at 1:1 and enlarged 4x, and of synthetic triangle-wave
// pictures (full range 4:2:0 halved, studio range 4:2:0 at 2/3, full
// range 4:4:4 and 4:2:2 at 1:1) are drawn by the GPU renderer; the CPU
// reference scene shows, at the same places, the CPU conversion
// (ycbcr_to_argb, bit-exact with the decoders) scaled by scale_area, as
// `view` and the video player show pictures without a 3D GPU.  Same
// tolerance as above.
// test_gpu3d_vector renders vector paths, transforms and effect groups
// on both renderers with the same tolerance: a translucent five-point star
// (even-odd: its pentagon a hole) and the same star non-zero, a stroked
// cubic wave and a quadratic loop, a rotated and scaled transform holding
// a rect, a circle and an image (an image paint through the inverse
// affine map), an opacity group of overlapping translucent discs, a blur
// group of text and a rect with a nested opacity group, and a drop-shadow
// group of a round rect and a path.  The GPU draws paths from the frame's
// stored tile segments (pipelines 8, 9) and renders each effect group
// into its own layer texture with blur passes (pipelines 10 to 12), as
// the CPU renders layers and blurs them in the frame's render graph.
// test_gpu3d_surfaces composes two producer surfaces (render/surface.mlir,
// each committing a retained scene) over the showcase scene on both
// renderers: an opaque 200 x 150 surface at its size and a 160 x 120 one
// not promised opaque (a translucent veil and a disc over its background)
// scaled to 240 x 180 at opacity 160 / 255, overlapping the first and
// above it (image commands in z order).  The GPU draws each latched
// buffer's snapshot into its render-target texture (surf_upload) and
// samples it at the command's opacity; the CPU draws each buffer's
// pixels from its snapshot (surf_render_cpu) and the buffers with
// canvas_draw_image at the same opacity.  Then two more commits to the
// second surface go through its other buffer (a new texture drawn whole)
// and back to the first (only the region it lacks drawn into its
// texture), each followed by a GPU frame of only the scene's damage into
// the same target; each result is compared with the CPU render of the
// whole scene, same tolerance.
// test_gpu3d_scene_surface composes a scene surface (render/surface.mlir
// surf_new_scene: the producer commits a retained scene, the GPU draws
// it) over the showcase on both renderers: a 240 x 160 producer scene with
// a rect, a disc, a non-zero star path and an opacity group of two discs
// is committed and latched, and so is a 120 x 64 translucent one (clear
// background) holding the top bar's current workspace pip, a TH_SELECTION
// mark under a TH_ACCENT number, and an empty pip's TH_INK3 number over
// nothing (translucent texels, which the GPU's sRGB attachment stores
// linear premultiplied: drawn as encoded premultiplied image texels they
// came out cyan); surf_upload draws each snapshot into the
// buffer's render-target texture on the GPU (gpur_render_image: a pass
// of the frame build), surf_render_cpu draws the same snapshot into the
// buffer's pixels for the CPU reference, and the GPU frame sampling the
// texture is compared with the CPU frame drawing the pixels.  The pips'
// buffer is also drawn under a translation (an image-painted path,
// pipeline 9, sampling the same texture).  Then the
// rect moves (the commit goes to the other buffer: a new texture drawn
// whole) and the disc changes colour (back to the first buffer: only the
// region it lacks drawn into its texture), each followed by a frame of
// the scene's damage; same tolerance.
// test_venus_matches_cpu, test_venus_nested_clips, test_venus_lcd_text,
// test_venus_ycbcr, test_venus_vector, test_venus_surfaces and
// test_venus_scene_surface (case
// gpu-venus, boot argument render=venus) run the same scenes on the
// Venus backend (gpur_new flags 2: SPIR-V pipelines, Vulkan command
// buffers), the vector scenes with the paths' segment texture staged per
// frame and the effect groups' layer and blur passes as Vulkan render
// passes; same tolerance.
// test_gpu3d_build_parallel (gpu-gl) and test_venus_build_parallel
// (gpu-venus) check the parallel frame build (render/gpurender.mlir:
// count pass, scan, fill ranges): a dense 640 x 480 scene of 2400
// commands (text runs, rects, discs, star paths, images, rect clips, an
// opacity group) is rendered whole and read back with every frame
// build's fill in one range (gpur_fill_ranges, the shell's `gpu fill`),
// then in 2, 3, 4 and 7 ranges and in the adaptive split: the pixels
// must be identical to the single range's.  Then
//   bench: gpur_render <virgl|venus> single_us A parallel_us B
//       ranges4_us C width W count_us D fill1_us E fill4_us F
// the fastest of five frames (gpur_render: build, encoding, submission;
// Venus waits for the frame) in one range, the adaptive split and four
// ranges, interleaved (sched_parallel_width() W at the end); then the
// build's count pass D and its fill pass in one range E and four F
// (gpur_stats), the fastest of five frames each.
// test_gpu3d_fallback (case `gpu`): without VIRTIO_GPU_F_VIRGL there is no
// GPU renderer (gpur_new returns null), so the compositor uses its CPU
// renderer.  Failure codes name the step.
module {
  llvm.mlir.global internal constant @msg_diff("GPU3D DIFF \00")
  llvm.mlir.global internal constant @msg_blob("blob\00")
  llvm.mlir.global internal constant @msg_inline("inline\00")
  llvm.mlir.global internal constant @msg_readback("GPU3D READBACK \00")
  llvm.mlir.global internal constant @msg_rb_err(" error -\00")
  llvm.mlir.global internal constant @msg_rb_nl("\0A\00")
  llvm.mlir.global internal constant @msg_partial("partial\00")
  llvm.mlir.global internal constant @msg_max(" max \00")
  llvm.mlir.global internal constant @msg_over(" over16 \00")
  llvm.mlir.global internal constant @msg_mean(" mean1000 \00")
  llvm.mlir.global internal constant @msg_nl("\0A\00")
  llvm.mlir.global internal constant @msg_block(" block16mean1000 \00")
  llvm.mlir.global internal constant @msg_at(" worst block at \00")
  llvm.mlir.global internal constant @msg_comma(",\00")
  llvm.mlir.global internal constant @msg_px(" centre \00")
  llvm.mlir.global internal constant @msg_vs(" cpu \00")
  llvm.mlir.global internal constant @msg_no3d("gpu3d: no 3D-capable GPU\0A\00")
  llvm.mlir.global internal constant @msg_clips("clips\00")
  // Names of the vector test's parts, 8 bytes each.
  llvm.mlir.global internal constant @msg_vparts("vec-all\00vec-fil\00vec-str\00vec-xfm\00vec-opa\00vec-blr\00vec-shd\00vec-sqr\00")
  llvm.mlir.global internal constant @msg_fxtext("Blur, shadow & opacity")
  llvm.mlir.global internal constant @msg_lcd_splash("lcd-splash\00")
  llvm.mlir.global internal constant @msg_lcd_clips("lcd-clips\00")
  llvm.mlir.global internal constant @msg_ycbcr("ycbcr\00")
  llvm.mlir.global internal constant @msg_surfaces("surfaces\00")
  llvm.mlir.global internal constant @msg_surf_b("surfaces-b\00")
  llvm.mlir.global internal constant @msg_surf_a("surfaces-a\00")
  llvm.mlir.global internal constant @msg_ssurf("scene-surface\00")
  llvm.mlir.global internal constant @msg_ssurf_b("scene-surface-b\00")
  llvm.mlir.global internal constant @msg_ssurf_a("scene-surface-a\00")
  llvm.mlir.global internal constant @pip_digits("12")
  llvm.mlir.global internal constant @msg_novenus("gpu3d: no Venus context (VENUS capset, blob resources, host-visible memory)\0A\00")
  llvm.mlir.global internal constant @msg_venus("venus\00")
  llvm.mlir.global internal constant @msg_venus_partial("venus-partial\00")
  llvm.mlir.global internal constant @msg_venus_clips("venus-clips\00")
  llvm.mlir.global internal constant @msg_venus_lcd_splash("venus-lcd-splash\00")
  llvm.mlir.global internal constant @msg_venus_lcd_clips("venus-lcd-clips\00")
  llvm.mlir.global internal constant @msg_venus_ycbcr("venus-ycbcr\00")
  llvm.mlir.global external constant @jpeg_fixture_test() : !llvm.array<1449 x i8>
  llvm.mlir.global internal constant @s_nested("Nested clips 0123")
  llvm.mlir.global internal constant @s_dense("Quads, glyphs & paths 0")
  llvm.mlir.global internal constant @m_bb_virgl("bench: gpur_render virgl\00")
  llvm.mlir.global internal constant @m_bb_venus("bench: gpur_render venus\00")
  llvm.mlir.global internal constant @m_bb_single(" single_us \00")
  llvm.mlir.global internal constant @m_bb_par(" parallel_us \00")
  llvm.mlir.global internal constant @m_bb_four(" ranges4_us \00")
  llvm.mlir.global internal constant @m_bb_width(" width \00")
  llvm.mlir.global internal constant @m_bb_count(" count_us \00")
  llvm.mlir.global internal constant @m_bb_fill1(" fill1_us \00")
  llvm.mlir.global internal constant @m_bb_fill4(" fill4_us \00")
  llvm.mlir.global internal constant @msg_build_err("GPU3D BUILD ranges \00")
  llvm.mlir.global internal constant @msg_build_errno(" error \00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @gpu_available() -> i1
  llvm.func @gpu_has_3d() -> i1
  llvm.func @gpu_has_venus() -> i1
  llvm.func @gpu_surface_destroy(!llvm.ptr) -> i64
  llvm.func @gpu_surface_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_circle(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_line(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_text(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_image_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_retain(!llvm.ptr)
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @scene_set_color(!llvm.ptr, i64, i64) -> i64
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_push_clip(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_pop_clip(!llvm.ptr) -> i64
  llvm.func @scene_add_path(!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
  llvm.func @scene_push_transform(!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
  llvm.func @scene_pop_transform(!llvm.ptr) -> i64
  llvm.func @surf_image(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_push_effect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_pop_effect(!llvm.ptr) -> i64
  llvm.func @path_new() -> !llvm.ptr
  llvm.func @path_release(!llvm.ptr)
  llvm.func @path_move_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_line_to(!llvm.ptr, f32, f32) -> i64
  llvm.func @path_quad_to(!llvm.ptr, f32, f32, f32, f32) -> i64
  llvm.func @path_cubic_to(!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
  llvm.func @path_close(!llvm.ptr) -> i64
  llvm.func @showcase_scene(!llvm.ptr) -> i64
  llvm.func @render_pool_new() -> !llvm.ptr
  llvm.func @render_pool_free(!llvm.ptr)
  llvm.func @render_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @gpur_new(i64) -> !llvm.ptr
  llvm.func @gpur_free(!llvm.ptr)
  llvm.func @gpur_surface_new(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @gpur_render(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpur_readback(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @gpur_forget(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_ycbcr_new(i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @ycbcr_to_argb(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scale_area(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @jpeg_ycbcr_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @jpeg_decode_ycbcr(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @glyph_subpixel() -> i64
  llvm.func @glyph_subpixel_set(i64)
  llvm.func @gpur_stats(!llvm.ptr, !llvm.ptr)
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @surf_latch(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @surf_upload(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_render_cpu(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_rects(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @gpur_fill_ranges(i64) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @sched_parallel_width() -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @theme_color(i64) -> i64


  // The test scene (header); *changing gets the id of the rect the
  // partial frame recolours.
  func.func private @scene_mk(%img: !llvm.ptr, %changing: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %c90 = arith.constant 90 : i64
    %c100 = arith.constant 100 : i64
    %c128 = arith.constant 128 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %c400 = arith.constant 400 : i64
    %c430 = arith.constant 430 : i64
    %c460 = arith.constant 460 : i64
    %c470 = arith.constant 470 : i64
    %c560 = arith.constant 560 : i64
    %c600 = arith.constant 600 : i64
    %c630 = arith.constant 630 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %bg = arith.constant 0xFF0B132B : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %yellow = arith.constant 0xFFFFD000 : i64
    %pink = arith.constant 0x80602040 : i64
    %cyan = arith.constant 0x60006060 : i64
    %red = arith.constant 0xFFC02020 : i64
    %s = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %sp = llvm.call @showcase_scene(%s) : (!llvm.ptr) -> i64
    %l0 = llvm.call @scene_add_line(%s, %c10, %c10, %c630, %c470, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %l1 = llvm.call @scene_add_line(%s, %c600, %c20, %c560, %c460, %yellow) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %l2 = llvm.call @scene_add_line(%s, %c20, %c400, %c300, %c400, %white) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %i0 = llvm.call @scene_add_image(%s, %img, %c20, %c20, %c32, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %i1 = llvm.call @scene_add_image(%s, %img, %c20, %c64, %c80, %c48) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %k = llvm.call @scene_push_clip(%s, %c1, %c400, %c300, %c100, %c40, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %d0 = llvm.call @scene_add_circle(%s, %c430, %c300, %c40, %pink) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %kp = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    %d1 = llvm.call @scene_add_circle(%s, %c200, %c430, %c30, %pink) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %d2 = llvm.call @scene_add_circle(%s, %c200, %c400, %c40, %cyan) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ch = llvm.call @scene_add_rect(%s, %c460, %c90, %c64, %c24, %red) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    llvm.store %ch, %changing : i64, !llvm.ptr
    return %s : !llvm.ptr
  }

  // A 32 x 32 opaque test image: R 8x, G 8y, B (x xor y) * 8.
  func.func private @image_mk() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c4096 = arith.constant 4096 : i64
    %opaque = arith.constant 0xFF000000 : i64
    %px = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    scf.for %y = %c0 to %c32 step %c1 : i64 {
      scf.for %x = %c0 to %c32 step %c1 : i64 {
        %r = arith.shli %x, %c3 : i64
        %g = arith.shli %y, %c3 : i64
        %xx = arith.xori %x, %y : i64
        %b = arith.shli %xx, %c3 : i64
        %rs = arith.shli %r, %c16 : i64
        %gs = arith.shli %g, %c8 : i64
        %v0 = arith.ori %opaque, %rs : i64
        %v1 = arith.ori %v0, %gs : i64
        %v = arith.ori %v1, %b : i64
        %v32 = arith.trunci %v : i64 to i32
        %row = arith.muli %y, %c32 : i64
        %i = arith.addi %row, %x : i64
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v32, %p : i32, !llvm.ptr
      }
    }
    %img = llvm.call @scene_image_new(%px, %c32, %c32) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %img : !llvm.ptr
  }

  // The CPU reference: scene s rendered over the whole 640 x 480 surface
  // into px.
  func.func private @cpu_render(%s: !llvm.ptr, %px: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %c2560 = arith.constant 2560 : i64
    %cvsz = layout.size @canvas
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %px, %c640, %c480, %c2560) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %rect = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    func.call @fill_rect(%rect, %c0, %c0, %c640, %c480) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    %n = llvm.call @render_frame(%pool, %s, %cv, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    return %n : i64
  }

  func.func private @fill_rect(%p: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) {
    llvm.store %x, %p : i64, !llvm.ptr
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %p[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %y, %p1 : i64, !llvm.ptr
    llvm.store %w, %p2 : i64, !llvm.ptr
    llvm.store %h, %p3 : i64, !llvm.ptr
    return
  }

  // Compares n pixels (B, G, R; X ignored), prints the metrics under
  // name and returns 0 within the tolerance (header), else 1.
  func.func private @compare(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64, %name: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c200 = arith.constant 200 : i64
    %c1000 = arith.constant 1000 : i64
    // Per 16 x 16 block sums of the channel differences (40 x 30 blocks
    // of the 640-pixel-wide frame).
    %nblk = arith.constant 1200 : i64
    %c8n = arith.constant 8 : i64
    %blkb = arith.muli %nblk, %c8n : i64
    %blk = llvm.call @alloc_zeroed(%blkb) : (i64) -> !llvm.ptr
    %c640 = arith.constant 640 : i64
    %c40 = arith.constant 40 : i64
    %res:3 = scf.for %i = %c0 to %n step %c1 iter_args(%mx = %c0, %over = %c0, %sum = %c0) -> (i64, i64, i64) : i64 {
      %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %va32 = llvm.load %pa : !llvm.ptr -> i32
      %vb32 = llvm.load %pb : !llvm.ptr -> i32
      %va = arith.extui %va32 : i32 to i64
      %vb = arith.extui %vb32 : i32 to i64
      %r:2 = scf.for %k = %c0 to %c3 step %c1 iter_args(%m = %c0, %s = %c0) -> (i64, i64) : i64 {
        %c8b = arith.constant 8 : i64
        %sh = arith.muli %k, %c8b : i64
        %ca0 = arith.shrui %va, %sh : i64
        %cb0 = arith.shrui %vb, %sh : i64
        %m255 = arith.constant 255 : i64
        %ca = arith.andi %ca0, %m255 : i64
        %cb = arith.andi %cb0, %m255 : i64
        %d0 = arith.subi %ca, %cb : i64
        %d = math.absi %d0 : i64
        %m2 = arith.maxsi %m, %d : i64
        %s2 = arith.addi %s, %d : i64
        scf.yield %m2, %s2 : i64, i64
      }
      %mx2 = arith.maxsi %mx, %r#0 : i64
      %big = arith.cmpi sgt, %r#0, %c16 : i64
      %inc = arith.select %big, %c1, %c0 : i64
      %over2 = arith.addi %over, %inc : i64
      %sum2 = arith.addi %sum, %r#1 : i64
      %px = arith.remui %i, %c640 : i64
      %py = arith.divui %i, %c640 : i64
      %bx = arith.divui %px, %c16 : i64
      %by = arith.divui %py, %c16 : i64
      %brow = arith.muli %by, %c40 : i64
      %bi = arith.addi %brow, %bx : i64
      %bp = llvm.getelementptr %blk[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bv = llvm.load %bp : !llvm.ptr -> i64
      %bv2 = arith.addi %bv, %r#1 : i64
      llvm.store %bv2, %bp : i64, !llvm.ptr
      scf.yield %mx2, %over2, %sum2 : i64, i64, i64
    }
    %bm:2 = scf.for %k = %c0 to %nblk step %c1 iter_args(%m0 = %c0, %k0 = %c0) -> (i64, i64) : i64 {
      %bp = llvm.getelementptr %blk[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bv = llvm.load %bp : !llvm.ptr -> i64
      %gt = arith.cmpi sgt, %bv, %m0 : i64
      %m1 = arith.select %gt, %bv, %m0 : i64
      %k1 = arith.select %gt, %k, %k0 : i64
      scf.yield %m1, %k1 : i64, i64
    }
    %bmax = arith.addi %bm#0, %c0 : i64
    // Mean channel difference of the worst block, times 1000 (768
    // channel values per block).
    llvm.call @free(%blk) : (!llvm.ptr) -> ()
    %c768 = arith.constant 768 : i64
    %b1000 = arith.muli %bmax, %c1000 : i64
    %bmean = arith.divui %b1000, %c768 : i64
    %n3 = arith.muli %n, %c3 : i64
    %s1000 = arith.muli %res#2, %c1000 : i64
    %mean = arith.divui %s1000, %n3 : i64
    %m = llvm.mlir.addressof @msg_diff : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %mm = llvm.mlir.addressof @msg_max : !llvm.ptr
    llvm.call @puts(%mm) : (!llvm.ptr) -> ()
    llvm.call @putu64(%res#0) : (i64) -> ()
    %mo = llvm.mlir.addressof @msg_over : !llvm.ptr
    llvm.call @puts(%mo) : (!llvm.ptr) -> ()
    llvm.call @putu64(%res#1) : (i64) -> ()
    %me = llvm.mlir.addressof @msg_mean : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mean) : (i64) -> ()
    %mb = llvm.mlir.addressof @msg_block : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%bmean) : (i64) -> ()
    // The worst block's top-left pixel.
    %ma = llvm.mlir.addressof @msg_at : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    %wbx = arith.remui %bm#1, %c40 : i64
    %wby = arith.divui %bm#1, %c40 : i64
    %wx = arith.muli %wbx, %c16 : i64
    %wy = arith.muli %wby, %c16 : i64
    llvm.call @putu64(%wx) : (i64) -> ()
    %mcm = llvm.mlir.addressof @msg_comma : !llvm.ptr
    llvm.call @puts(%mcm) : (!llvm.ptr) -> ()
    llvm.call @putu64(%wy) : (i64) -> ()
    // Its centre pixel in both renders (hexadecimal B, G, R, X words).
    %c8c = arith.constant 8 : i64
    %cx = arith.addi %wx, %c8c : i64
    %cy = arith.addi %wy, %c8c : i64
    %crow = arith.muli %cy, %c640 : i64
    %ci = arith.addi %crow, %cx : i64
    %cpa = llvm.getelementptr %a[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %cpb = llvm.getelementptr %b[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %cva = llvm.load %cpa : !llvm.ptr -> i32
    %cvb = llvm.load %cpb : !llvm.ptr -> i32
    %cva64 = arith.extui %cva : i32 to i64
    %cvb64 = arith.extui %cvb : i32 to i64
    %mpx = llvm.mlir.addressof @msg_px : !llvm.ptr
    llvm.call @puts(%mpx) : (!llvm.ptr) -> ()
    llvm.call @puthex(%cva64) : (i64) -> ()
    %mvs = llvm.mlir.addressof @msg_vs : !llvm.ptr
    llvm.call @puts(%mvs) : (!llvm.ptr) -> ()
    llvm.call @puthex(%cvb64) : (i64) -> ()
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    // 0.5%: over16 * 200 <= n.
    %o200 = arith.muli %res#1, %c200 : i64
    %c16000 = arith.constant 16000 : i64
    %ok0 = arith.cmpi sle, %bmean, %c16000 : i64
    %ok1 = arith.cmpi sle, %o200, %n : i64
    %ok2 = arith.cmpi sle, %mean, %c1000 : i64
    %ok01 = arith.andi %ok0, %ok1 : i1
    %ok = arith.andi %ok01, %ok2 : i1
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }

  // Renders scene s on the GPU renderer r (whole surface) into a fresh
  // surface of the renderer (*out: a virgl render target or a Venus blob
  // surface), reads it back and compares with ref; base + 0..3 name
  // failing steps.
  func.func private @gpu_pass(%r: !llvm.ptr, %s: !llvm.ptr, %ref: !llvm.ptr, %name: !llvm.ptr, %base: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %npx = arith.constant 307200 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cr = llvm.call @gpur_surface_new(%r, %c640, %c480, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %e0 = func.call @t_expect_eq(%c0, %cr, %c0, %base) : (i64, i64, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %e0, %c0 : i64
    cf.cond_br %ok0, ^draw, ^out(%e0 : i64)
  ^draw:
    %t = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %rect = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    func.call @fill_rect(%rect, %c0, %c0, %c640, %c480) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %rr = llvm.call @gpur_render(%r, %s, %t, %z, %z, %c0, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %b1 = arith.addi %base, %c1 : i64
    %e1 = func.call @t_expect_eq(%c0, %rr, %c0, %b1) : (i64, i64, i64, i64) -> i64
    %rb = llvm.call @gpur_readback(%r, %t) : (!llvm.ptr, !llvm.ptr) -> i64
    %rbbad = arith.cmpi ne, %rb, %c0 : i64
    scf.if %rbbad {
      // "GPU3D READBACK <name> error <errno>"
      %mrb = llvm.mlir.addressof @msg_readback : !llvm.ptr
      %merr = llvm.mlir.addressof @msg_rb_err : !llvm.ptr
      %nl = llvm.mlir.addressof @msg_rb_nl : !llvm.ptr
      %neg = arith.subi %c0, %rb : i64
      llvm.call @puts(%mrb) : (!llvm.ptr) -> ()
      llvm.call @puts(%name) : (!llvm.ptr) -> ()
      llvm.call @puts(%merr) : (!llvm.ptr) -> ()
      llvm.call @putu64(%neg) : (i64) -> ()
      llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    }
    %b2 = arith.addi %base, %c2 : i64
    %e2 = func.call @t_expect_eq(%e1, %rb, %c0, %b2) : (i64, i64, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    cf.cond_br %ok2, ^cmp, ^out(%e2 : i64)
  ^cmp:
    %px = llvm.call @gpu_surface_pixels(%t) : (!llvm.ptr) -> !llvm.ptr
    %d = func.call @compare(%px, %ref, %npx, %name) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %b3 = arith.addi %base, %c3 : i64
    %e3 = func.call @t_expect_eq(%c0, %d, %c0, %b3) : (i64, i64, i64, i64) -> i64
    cf.br ^out(%e3 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  func.func private @drop_surface(%r: !llvm.ptr, %s: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %s, %z : !llvm.ptr
    scf.if %some {
      %f = llvm.call @gpur_forget(%r, %s) : (!llvm.ptr, !llvm.ptr) -> i64
      %d = llvm.call @gpu_surface_destroy(%s) : (!llvm.ptr) -> i64
    }
    return
  }

  func.func @test_gpu3d_matches_cpu() -> i64 attributes {test.cases = "gpu-gl"} {
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_no3d : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c0 = arith.constant 0 : i64
    %nb = llvm.mlir.addressof @msg_blob : !llvm.ptr
    %np = llvm.mlir.addressof @msg_partial : !llvm.ptr
    %true = arith.constant true
    %e = func.call @matches_cpu(%c0, %nb, %np, %true) : (i64, !llvm.ptr, !llvm.ptr, i1) -> i64
    return %e : i64
  }

  // The same scene and partial frame on the Venus backend (SPIR-V
  // pipelines, Vulkan through virtio-gpu's Venus protocol).
  func.func @test_venus_matches_cpu() -> i64 attributes {test.cases = "gpu-venus"} {
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c2 = arith.constant 2 : i64
    %nv = llvm.mlir.addressof @msg_venus : !llvm.ptr
    %np = llvm.mlir.addressof @msg_venus_partial : !llvm.ptr
    %false = arith.constant false
    %e = func.call @matches_cpu(%c2, %nv, %np, %false) : (i64, !llvm.ptr, !llvm.ptr, i1) -> i64
    return %e : i64
  }

  // The test scene on a GPU renderer made with flags (header of
  // test_gpu3d_matches_cpu): the whole frame (name), then the partial
  // frame with copy-forward (pname); with inline, once more on a
  // renderer writing its vertices inline.
  func.func private @matches_cpu(%flags: i64, %name: !llvm.ptr, %pname: !llvm.ptr, %inline: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %npx = arith.constant 307200 : i64
    %bytes = arith.constant 1228800 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %img = func.call @image_mk() : () -> !llvm.ptr
    %chp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %s = func.call @scene_mk(%img, %chp) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %ref = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %cn = func.call @cpu_render(%s, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
    %cok = arith.cmpi sge, %cn, %c0 : i64
    %e1 = func.call @t_expect(%c0, %cok, %c1) : (i64, i1, i64) -> i64
    // Renderer 1: blob vertices when the device offers them.
    %r1 = llvm.call @gpur_new(%flags) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "ne" %r1, %z : !llvm.ptr
    %c2 = arith.constant 2 : i64
    %e2 = func.call @t_expect(%e1, %n1, %c2) : (i64, i1, i64) -> i64
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    cf.cond_br %ok2, ^r1, ^done0(%e2 : i64)
  ^r1:
    %t1p = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %z, %t1p : !llvm.ptr, !llvm.ptr
    %c10 = arith.constant 10 : i64
    %e4 = func.call @gpu_pass(%r1, %s, %ref, %name, %c10, %t1p) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e5 = arith.addi %e4, %c0 : i64
    // Partial frame: the recoloured rect's damage into a second surface,
    // the rest copied from the first.
    %t1 = llvm.load %t1p : !llvm.ptr -> !llvm.ptr
    %ok5 = arith.cmpi eq, %e5, %c0 : i64
    %e9 = scf.if %ok5 -> (i64) {
      %ch = llvm.load %chp : !llvm.ptr -> i64
      %green = arith.constant 0xFF20C040 : i64
      %sc = llvm.call @scene_set_color(%s, %ch, %green) : (!llvm.ptr, i64, i64) -> i64
      %cn2 = func.call @cpu_render(%s, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2p = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %c640 = arith.constant 640 : i64
      %c480 = arith.constant 480 : i64
      %cr = llvm.call @gpur_surface_new(%r1, %c640, %c480, %t2p) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %c20 = arith.constant 20 : i64
      %e20 = func.call @t_expect_eq(%c0, %cr, %c0, %c20) : (i64, i64, i64, i64) -> i64
      %ok20 = arith.cmpi eq, %e20, %c0 : i64
      %er = scf.if %ok20 -> (i64) {
        %t2 = llvm.load %t2p : !llvm.ptr -> !llvm.ptr
        // Stale: everything but the damage (rows above, below and the
        // columns beside the rect at (460, 90, 64, 24)).
        %srects = llvm.alloca %c4 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
        %c90 = arith.constant 90 : i64
        %c114 = arith.constant 114 : i64
        %c366 = arith.constant 366 : i64
        %c24 = arith.constant 24 : i64
        %c460 = arith.constant 460 : i64
        %c524 = arith.constant 524 : i64
        %c116 = arith.constant 116 : i64
        %c64 = arith.constant 64 : i64
        %s1 = llvm.getelementptr %srects[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<4 x i64>
        %s2 = llvm.getelementptr %srects[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<4 x i64>
        %s3 = llvm.getelementptr %srects[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<4 x i64>
        func.call @fill_rect(%srects, %c0, %c0, %c640, %c90) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        func.call @fill_rect(%s1, %c0, %c114, %c640, %c366) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        func.call @fill_rect(%s2, %c0, %c90, %c460, %c24) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        func.call @fill_rect(%s3, %c524, %c90, %c116, %c24) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %dmg = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
        func.call @fill_rect(%dmg, %c460, %c90, %c64, %c24) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %rr = llvm.call @gpur_render(%r1, %s, %t2, %t1, %srects, %c4, %dmg, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %c21 = arith.constant 21 : i64
        %e21 = func.call @t_expect_eq(%c0, %rr, %c0, %c21) : (i64, i64, i64, i64) -> i64
        %rb = llvm.call @gpur_readback(%r1, %t2) : (!llvm.ptr, !llvm.ptr) -> i64
        %c22 = arith.constant 22 : i64
        %e22 = func.call @t_expect_eq(%e21, %rb, %c0, %c22) : (i64, i64, i64, i64) -> i64
        %ok22 = arith.cmpi eq, %e22, %c0 : i64
        %e23 = scf.if %ok22 -> (i64) {
          %px = llvm.call @gpu_surface_pixels(%t2) : (!llvm.ptr) -> !llvm.ptr
          %d = func.call @compare(%px, %ref, %npx, %pname) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          %c23 = arith.constant 23 : i64
          %x = func.call @t_expect_eq(%c0, %d, %c0, %c23) : (i64, i64, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %e22 : i64
        }
        func.call @drop_surface(%r1, %t2) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %e23 : i64
      } else {
        scf.yield %e20 : i64
      }
      // Two frames submitted; batching made fewer draw calls than the
      // scene's commands times rectangles would.
      %st = llvm.alloca %c1 x !llvm.array<7 x i64> : (i64) -> !llvm.ptr
      llvm.call @gpur_stats(%r1, %st) : (!llvm.ptr, !llvm.ptr) -> ()
      %frames = llvm.load %st : !llvm.ptr -> i64
      %c30 = arith.constant 30 : i64
      %e30 = func.call @t_expect_eq(%er, %frames, %c2, %c30) : (i64, i64, i64, i64) -> i64
      scf.yield %e30 : i64
    } else {
      scf.yield %e5 : i64
    }
    func.call @drop_surface(%r1, %t1) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @gpur_free(%r1) : (!llvm.ptr) -> ()
    // Renderer 2: vertices inline; back to the unchanged colour first.
    %ok9 = arith.cmpi eq, %e9, %c0 : i64
    %go2 = arith.andi %ok9, %inline : i1
    cf.cond_br %go2, ^r2, ^done(%e9 : i64)
  ^r2:
    %r2 = llvm.call @gpur_new(%c1) : (i64) -> !llvm.ptr
    %n2 = llvm.icmp "ne" %r2, %z : !llvm.ptr
    %c40 = arith.constant 40 : i64
    %e40 = func.call @t_expect(%c0, %n2, %c40) : (i64, i1, i64) -> i64
    %ok40 = arith.cmpi eq, %e40, %c0 : i64
    cf.cond_br %ok40, ^r2pass, ^done(%e40 : i64)
  ^r2pass:
    %t3p = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %z, %t3p : !llvm.ptr, !llvm.ptr
    %ni = llvm.mlir.addressof @msg_inline : !llvm.ptr
    %c50 = arith.constant 50 : i64
    %e50 = func.call @gpu_pass(%r2, %s, %ref, %ni, %c50, %t3p) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %st2 = llvm.alloca %c1 x !llvm.array<7 x i64> : (i64) -> !llvm.ptr
    llvm.call @gpur_stats(%r2, %st2) : (!llvm.ptr, !llvm.ptr) -> ()
    %bp = llvm.getelementptr %st2[0, 3] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<7 x i64>
    %blob2 = llvm.load %bp : !llvm.ptr -> i64
    %c60 = arith.constant 60 : i64
    %e60 = func.call @t_expect_eq(%e50, %blob2, %c0, %c60) : (i64, i64, i64, i64) -> i64
    %t3 = llvm.load %t3p : !llvm.ptr -> !llvm.ptr
    func.call @drop_surface(%r2, %t3) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @gpur_free(%r2) : (!llvm.ptr) -> ()
    cf.br ^done(%e60 : i64)
  ^done0(%x0: i64):
    cf.br ^done(%x0 : i64)
  ^done(%e: i64):
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    return %e : i64
  }

  // Nested shape clips (header): a round rect clip holding a disc clip
  // holding a triangle clip (text, a disc and a line inside), a rect clip
  // and a disc clip beside it, then a chain of eight shape clips
  // alternating disc, round rect and triangle with a rect inside each.
  func.func private @scene_clips() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c28 = arith.constant 28 : i64
    %c40 = arith.constant 40 : i64
    %c60 = arith.constant 60 : i64
    %c80 = arith.constant 80 : i64
    %c100 = arith.constant 100 : i64
    %c120 = arith.constant 120 : i64
    %c128 = arith.constant 128 : i64
    %c140 = arith.constant 140 : i64
    %c150 = arith.constant 150 : i64
    %c160 = arith.constant 160 : i64
    %c190 = arith.constant 190 : i64
    %c200 = arith.constant 200 : i64
    %c240 = arith.constant 240 : i64
    %c300 = arith.constant 300 : i64
    %c330 = arith.constant 330 : i64
    %c380 = arith.constant 380 : i64
    %c400 = arith.constant 400 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %bg = arith.constant 0xFF0B132B : i64
    %teal = arith.constant 0xFF5BC0BE : i64
    %red = arith.constant 0xFFC02020 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %pink = arith.constant 0x80602040 : i64
    %green = arith.constant 0x9020A040 : i64
    %yellow = arith.constant 0xFFFFD000 : i64
    %s = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    // Round rect > disc > triangle.
    %k0 = llvm.call @scene_push_clip(%s, %c2, %c40, %c40, %c400, %c300, %c60, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a0 = llvm.call @scene_add_rect(%s, %c0, %c0, %c640, %c480, %teal) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %k1 = llvm.call @scene_push_clip(%s, %c3, %c240, %c190, %c160, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a1 = llvm.call @scene_add_rect(%s, %c80, %c0, %c300, %c480, %red) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %c330b = arith.constant 330 : i64
    %k2 = llvm.call @scene_push_clip(%s, %c4, %c120, %c80, %c380, %c120, %c200, %c330b) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %str = llvm.mlir.addressof @s_nested : !llvm.ptr
    %face1 = layout.constant @FACE_SANS
    %a2 = llvm.call @scene_add_text(%s, %c100, %c150, %str, %c17, %face1, %c28, %c0, %c0, %white) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %a3 = llvm.call @scene_add_circle(%s, %c200, %c240, %c60, %pink) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a4 = llvm.call @scene_add_line(%s, %c100, %c300, %c400, %c100, %yellow) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %p2 = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    // A rect clip inside the disc and a disc clip inside that.
    %k3 = llvm.call @scene_push_clip(%s, %c1, %c200, %c150, %c200, %c100, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a5 = llvm.call @scene_add_rect(%s, %c0, %c0, %c640, %c480, %green) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %k4 = llvm.call @scene_push_clip(%s, %c3, %c300, %c200, %c60, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a6 = llvm.call @scene_add_rect(%s, %c0, %c0, %c640, %c480, %yellow) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %p4 = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    %p3 = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    %p1 = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    %p0 = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    // Eight nested shape clips around (540, 240), each shifted and
    // shrunk, a rect of its own colour inside each.
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %m3 = arith.remui %i, %c3 : i64
      %step = arith.constant 6 : i64
      %off = arith.muli %i, %step : i64
      %cx = arith.constant 540 : i64
      %cy = arith.constant 240 : i64
      %x = arith.addi %cx, %off : i64
      %y = arith.subi %cy, %off : i64
      %r0 = arith.constant 96 : i64
      %shr = arith.constant 9 : i64
      %dr = arith.muli %i, %shr : i64
      %rad = arith.subi %r0, %dr : i64
      %isd = arith.cmpi eq, %m3, %c0 : i64
      %isr = arith.cmpi eq, %m3, %c1 : i64
      scf.if %isd {
        %k = llvm.call @scene_push_clip(%s, %c3, %x, %y, %rad, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
      } else {
        scf.if %isr {
          %x0 = arith.subi %x, %rad : i64
          %y0 = arith.subi %y, %rad : i64
          %d = arith.addi %rad, %rad : i64
          %rr = arith.divsi %rad, %c2 : i64
          %k = llvm.call @scene_push_clip(%s, %c2, %x0, %y0, %d, %d, %rr, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
        } else {
          %ax = arith.subi %x, %rad : i64
          %ay = arith.subi %y, %rad : i64
          %bx = arith.addi %x, %rad : i64
          %by = arith.subi %y, %rad : i64
          %qy = arith.addi %y, %rad : i64
          %k = llvm.call @scene_push_clip(%s, %c4, %ax, %ay, %bx, %by, %x, %qy) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
        }
      }
      %k32 = arith.constant 32 : i64
      %ki = arith.muli %i, %k32 : i64
      %base = arith.constant 0xFF203060 : i64
      %ks = arith.constant 0x00180C00 : i64
      %kc = arith.muli %i, %ks : i64
      %col = arith.addi %base, %kc : i64
      %ry = arith.constant 0 : i64
      %rx = arith.constant 400 : i64
      %rw = arith.constant 240 : i64
      %rect = llvm.call @scene_add_rect(%s, %rx, %ry, %rw, %c480, %col) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    }
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %p = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
    }
    return %s : !llvm.ptr
  }

  // Scene s on the CPU and on a fresh GPU renderer made with flags (blob
  // vertices when offered), compared under name; base + 0..9 name
  // failing steps.
  func.func private @gpu_vs_cpu(%s: !llvm.ptr, %name: !llvm.ptr, %base: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bytes = arith.constant 1228800 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ref = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %cn = func.call @cpu_render(%s, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
    %cok = arith.cmpi sge, %cn, %c0 : i64
    %e1 = func.call @t_expect(%c0, %cok, %base) : (i64, i1, i64) -> i64
    %r = llvm.call @gpur_new(%flags) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "ne" %r, %z : !llvm.ptr
    %b1 = arith.addi %base, %c1 : i64
    %e2 = func.call @t_expect(%e1, %nr, %b1) : (i64, i1, i64) -> i64
    %ok = arith.cmpi eq, %e2, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      llvm.store %z, %tp : !llvm.ptr, !llvm.ptr
      %c2 = arith.constant 2 : i64
      %b2 = arith.addi %base, %c2 : i64
      %e = func.call @gpu_pass(%r, %s, %ref, %name, %b2, %tp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      func.call @drop_surface(%r, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @gpur_free(%r) : (!llvm.ptr) -> ()
      scf.yield %e : i64
    } else {
      scf.yield %e2 : i64
    }
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    return %res : i64
  }

  func.func @test_gpu3d_nested_clips() -> i64 attributes {test.cases = "gpu-gl"} {
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_no3d : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = func.call @scene_clips() : () -> !llvm.ptr
    %name = llvm.mlir.addressof @msg_clips : !llvm.ptr
    %e = func.call @gpu_vs_cpu(%s, %name, %c1, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e : i64
  }

  func.func @test_venus_nested_clips() -> i64 attributes {test.cases = "gpu-venus"} {
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %s = func.call @scene_clips() : () -> !llvm.ptr
    %name = llvm.mlir.addressof @msg_venus_clips : !llvm.ptr
    %e = func.call @gpu_vs_cpu(%s, %name, %c1, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    return %e : i64
  }


  // A five-point star of outer radius ro at (cx, cy) (its pentagon
  // crossed twice: even-odd leaves it empty).
  func.func private @star(%p: !llvm.ptr, %cx: f32, %cy: f32, %ro: f32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %step = arith.constant 2.5132741 : f64
    %start = arith.constant -1.5707963 : f64
    %rd = arith.extf %ro : f32 to f64
    scf.for %k = %c0 to %c5 step %c1 : i64 {
      %kf = arith.sitofp %k : i64 to f64
      %a0 = arith.mulf %kf, %step : f64
      %a = arith.addf %a0, %start : f64
      %cs = math.cos %a : f64
      %sn = math.sin %a : f64
      %dx = arith.mulf %cs, %rd : f64
      %dy = arith.mulf %sn, %rd : f64
      %fx = arith.truncf %dx : f64 to f32
      %fy = arith.truncf %dy : f64 to f32
      %x = arith.addf %cx, %fx : f32
      %y = arith.addf %cy, %fy : f32
      %first = arith.cmpi eq, %k, %c0 : i64
      scf.if %first {
        %m = llvm.call @path_move_to(%p, %x, %y) : (!llvm.ptr, f32, f32) -> i64
      } else {
        %l = llvm.call @path_line_to(%p, %x, %y) : (!llvm.ptr, f32, f32) -> i64
      }
    }
    %cl = llvm.call @path_close(%p) : (!llvm.ptr) -> i64
    return
  }

  // The vector scene (header).
  func.func private @scene_vector(%img: !llvm.ptr, %part: i64) -> !llvm.ptr {
    %f80 = arith.constant 80.0 : f32
    %f90 = arith.constant 90.0 : f32
    %f70 = arith.constant 70.0 : f32
    %gold = arith.constant 0xC0C09A30 : i64
    %f230 = arith.constant 230.0 : f32
    %teal = arith.constant 0xFF20B0A0 : i64
    %x0 = arith.constant 20.0 : f32
    %y0 = arith.constant 220.0 : f32
    %x1 = arith.constant 120.0 : f32
    %y1 = arith.constant 160.0 : f32
    %x2 = arith.constant 200.0 : f32
    %y2 = arith.constant 280.0 : f32
    %x3 = arith.constant 300.0 : f32
    %y3 = arith.constant 210.0 : f32
    %qx = arith.constant 360.0 : f32
    %qy = arith.constant 130.0 : f32
    %qe = arith.constant 330.0 : f32
    %wd = arith.constant 6.5 : f64
    %orange = arith.constant 0xE0E07020 : i64
    %ra = arith.constant 1.2990381 : f64
    %rb = arith.constant 0.75 : f64
    %rc = arith.constant -0.75 : f64
    %rd = arith.constant 1.2990381 : f64
    %re = arith.constant 460.0 : f64
    %rf = arith.constant 40.0 : f64
    %pink = arith.constant 0xFFD04080 : i64
    %blue = arith.constant 0xA02040E0 : i64
    %c153 = arith.constant 153 : i64
    %c420 = arith.constant 420 : i64
    %c300 = arith.constant 300 : i64
    %c450 = arith.constant 450 : i64
    %c50 = arith.constant 50 : i64
    %red = arith.constant 0xFFE03030 : i64
    %green = arith.constant 0xC030C030 : i64
    %c3r = arith.constant 3 : i64
    %c30 = arith.constant 30 : i64
    %c330 = arith.constant 330 : i64
    %c24 = arith.constant 24 : i64
    %c22b = arith.constant 22 : i64
    %c380 = arith.constant 380 : i64
    %c100 = arith.constant 100 : i64
    %yel = arith.constant 0xFFF0D040 : i64
    %c128o = arith.constant 128 : i64
    %c150 = arith.constant 150 : i64
    %c400 = arith.constant 400 : i64
    %cyan = arith.constant 0xFF30C0F0 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c4 = arith.constant 4 : i64
    %shc = arith.constant 0xA0000000 : i64
    %c520 = arith.constant 520 : i64
    %c90 = arith.constant 90 : i64
    %c14 = arith.constant 14 : i64
    %panel = arith.constant 0xFF3A5A8A : i64
    %f565 = arith.constant 565.0 : f32
    %f350 = arith.constant 350.0 : f32
    %f35 = arith.constant 35.0 : f32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c18 = arith.constant 18 : i64
    %c22 = arith.constant 22 : i64
    %c40 = arith.constant 40 : i64
    %c60 = arith.constant 60 : i64
    %c128 = arith.constant 128 : i64
    %c160 = arith.constant 160 : i64
    %c200 = arith.constant 200 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %bg = arith.constant 0xFF1A2238 : i64
    %s = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %nz = arith.constant 0 : i64
    %eo = arith.constant 1 : i64
    %st = arith.constant 2 : i64
    %zw = arith.constant 0.0 : f64
    %op = arith.constant 1 : i64
    %bl = arith.constant 2 : i64
    %sh = arith.constant 3 : i64
    %white = arith.constant 0xFFFFFFFF : i64
    %pk1 = arith.constant 1 : i64
    %is1 = arith.cmpi eq, %part, %pk1 : i64
    %all1 = arith.cmpi eq, %part, %c0 : i64
    %on1 = arith.ori %is1, %all1 : i1
    scf.if %on1 {
      // Stars: even-odd and non-zero, translucent.
      %a = llvm.call @path_new() : () -> !llvm.ptr
      func.call @star(%a, %f80, %f90, %f70) : (!llvm.ptr, f32, f32, f32) -> ()
      %i0 = llvm.call @scene_add_path(%s, %a, %eo, %zw, %gold) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
      %b = llvm.call @path_new() : () -> !llvm.ptr
      func.call @star(%b, %f230, %f90, %f70) : (!llvm.ptr, f32, f32, f32) -> ()
      %i1 = llvm.call @scene_add_path(%s, %b, %nz, %zw, %teal) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
      llvm.call @path_release(%a) : (!llvm.ptr) -> ()
      llvm.call @path_release(%b) : (!llvm.ptr) -> ()
    }
    %pk2 = arith.constant 2 : i64
    %is2 = arith.cmpi eq, %part, %pk2 : i64
    %all2 = arith.cmpi eq, %part, %c0 : i64
    %on2 = arith.ori %is2, %all2 : i1
    scf.if %on2 {
      // A stroked cubic wave and a quadratic loop.
      %w = llvm.call @path_new() : () -> !llvm.ptr
      %m0 = llvm.call @path_move_to(%w, %x0, %y0) : (!llvm.ptr, f32, f32) -> i64
      %m1 = llvm.call @path_cubic_to(%w, %x1, %y1, %x2, %y2, %x3, %y3) : (!llvm.ptr, f32, f32, f32, f32, f32, f32) -> i64
      %m2 = llvm.call @path_quad_to(%w, %qx, %qy, %qe, %y0) : (!llvm.ptr, f32, f32, f32, f32) -> i64
      %i2 = llvm.call @scene_add_path(%s, %w, %st, %wd, %orange) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
      llvm.call @path_release(%w) : (!llvm.ptr) -> ()
    }
    %pk3 = arith.constant 3 : i64
    %is3 = arith.cmpi eq, %part, %pk3 : i64
    %all3 = arith.cmpi eq, %part, %c0 : i64
    %on3 = arith.ori %is3, %all3 : i1
    scf.if %on3 {
      // A rotated (30 degrees) and scaled (1.5) transform: rect, circle,
      // image.
      %x = llvm.call @scene_push_transform(%s, %ra, %rb, %rc, %rd, %re, %rf) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
      %r0 = llvm.call @scene_add_rect(%s, %c0, %c0, %c60, %c40, %pink) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %r1 = llvm.call @scene_add_circle(%s, %c60, %c60, %c22, %blue) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %r2 = llvm.call @scene_add_image(%s, %img, %c0, %c60, %c40, %c40) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %px = llvm.call @scene_pop_transform(%s) : (!llvm.ptr) -> i64
    }
    %pk4 = arith.constant 4 : i64
    %is4 = arith.cmpi eq, %part, %pk4 : i64
    %all4 = arith.cmpi eq, %part, %c0 : i64
    %on4 = arith.ori %is4, %all4 : i1
    scf.if %on4 {
      // Opacity group: overlapping translucent discs at 60 %.
      %g1 = llvm.call @scene_push_effect(%s, %op, %c153, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %d0 = llvm.call @scene_add_circle(%s, %c420, %c300, %c50, %red) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %d1 = llvm.call @scene_add_circle(%s, %c450, %c300, %c50, %green) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %q1 = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
    }
    %pk5 = arith.constant 5 : i64
    %is5 = arith.cmpi eq, %part, %pk5 : i64
    %all5 = arith.cmpi eq, %part, %c0 : i64
    %on5 = arith.ori %is5, %all5 : i1
    scf.if %on5 {
      // Blur group (r 3): text, a rect and a nested opacity group.
      %g2 = llvm.call @scene_push_effect(%s, %bl, %c3r, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %txt = llvm.mlir.addressof @msg_fxtext : !llvm.ptr
      %face2 = layout.constant @FACE_SANS
      %t0 = llvm.call @scene_add_text(%s, %c30, %c330, %txt, %c22b, %face2, %c24, %c0, %c0, %white) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %t1 = llvm.call @scene_add_rect(%s, %c30, %c380, %c100, %c40, %yel) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %g3 = llvm.call @scene_push_effect(%s, %op, %c128o, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %t2 = llvm.call @scene_add_circle(%s, %c150, %c400, %c40, %cyan) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %q3 = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
      %q2 = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
    }
    %pk6 = arith.constant 6 : i64
    %is6 = arith.cmpi eq, %part, %pk6 : i64
    %all6 = arith.cmpi eq, %part, %c0 : i64
    %on6 = arith.ori %is6, %all6 : i1
    scf.if %on6 {
      // Drop shadow (offset (8, 10), r 4, translucent black): a round rect
      // and a star.
      %g4 = llvm.call @scene_push_effect(%s, %sh, %c8, %c10, %c4, %shc) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %u0 = llvm.call @scene_add_round_rect(%s, %c520, %c300, %c90, %c100, %c14, %panel) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %sp = llvm.call @path_new() : () -> !llvm.ptr
      func.call @star(%sp, %f565, %f350, %f35) : (!llvm.ptr, f32, f32, f32) -> ()
      %u1 = llvm.call @scene_add_path(%s, %sp, %nz, %zw, %white) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
      %q4 = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
      llvm.call @path_release(%sp) : (!llvm.ptr) -> ()
    }
    %pk7 = arith.constant 7 : i64
    %is7 = arith.cmpi eq, %part, %pk7 : i64
    scf.if %is7 {
      %q = llvm.call @path_new() : () -> !llvm.ptr
      %sx0 = arith.constant 100.0 : f32
      %sy0 = arith.constant 100.0 : f32
      %sx1 = arith.constant 200.0 : f32
      %sy1 = arith.constant 180.0 : f32
      %q0 = llvm.call @path_move_to(%q, %sx0, %sy0) : (!llvm.ptr, f32, f32) -> i64
      %q1 = llvm.call @path_line_to(%q, %sx1, %sy0) : (!llvm.ptr, f32, f32) -> i64
      %q2 = llvm.call @path_line_to(%q, %sx1, %sy1) : (!llvm.ptr, f32, f32) -> i64
      %q3 = llvm.call @path_line_to(%q, %sx0, %sy1) : (!llvm.ptr, f32, f32) -> i64
      %q4 = llvm.call @path_close(%q) : (!llvm.ptr) -> i64
      %q5 = llvm.call @scene_add_path(%s, %q, %nz, %zw, %white) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
      llvm.call @path_release(%q) : (!llvm.ptr) -> ()
    }
    return %s : !llvm.ptr
  }

  func.func @test_gpu3d_vector() -> i64 attributes {test.cases = "gpu-gl"} {
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_no3d : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %flags0 = arith.constant 0 : i64
    %e = func.call @vector_parts(%flags0) : (i64) -> i64
    return %e : i64
  }

  func.func @test_venus_vector() -> i64 attributes {test.cases = "gpu-venus"} {
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %flags2 = arith.constant 2 : i64
    %e = func.call @vector_parts(%flags2) : (i64) -> i64
    return %e : i64
  }

  // The vector scenes (header of test_gpu3d_vector) on renderers made
  // with flags.
  func.func private @vector_parts(%flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %img = func.call @image_mk() : () -> !llvm.ptr
    // Parts 1 .. 7 alone (fills, stroke, transform, opacity, blur,
    // shadow, an axis-aligned square: failure codes 10 k + step), then
    // everything (part 0).
    %c8p = arith.constant 8 : i64
    %e = scf.for %k = %c0 to %c8p step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = func.call @scene_vector(%img, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %names = llvm.mlir.addressof @msg_vparts : !llvm.ptr
      %c8 = arith.constant 8 : i64
      %no = arith.muli %k, %c8 : i64
      %name = llvm.getelementptr %names[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k10 = arith.muli %k, %c10 : i64
      %base = arith.addi %k10, %c1 : i64
      %r = func.call @gpu_vs_cpu(%s, %name, %base, %flags) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
      %first = arith.cmpi eq, %acc, %c0 : i64
      %nacc = arith.select %first, %r, %acc : i64
      scf.yield %nacc : i64
    }
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    return %e : i64
  }


  func.func @test_gpu3d_lcd_text() -> i64 attributes {test.cases = "gpu-gl"} {
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_no3d : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c0 = arith.constant 0 : i64
    %ns = llvm.mlir.addressof @msg_lcd_splash : !llvm.ptr
    %nc = llvm.mlir.addressof @msg_lcd_clips : !llvm.ptr
    %e = func.call @lcd_text(%c0, %ns, %nc) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    return %e : i64
  }

  func.func @test_venus_lcd_text() -> i64 attributes {test.cases = "gpu-venus"} {
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c2 = arith.constant 2 : i64
    %ns = llvm.mlir.addressof @msg_venus_lcd_splash : !llvm.ptr
    %nc = llvm.mlir.addressof @msg_venus_lcd_clips : !llvm.ptr
    %e = func.call @lcd_text(%c2, %ns, %nc) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    return %e : i64
  }

  // The showcase and nested-clip scenes with subpixel text, RGB then BGR
  // stripes (header of test_gpu3d_lcd_text), on renderers made with
  // flags, compared under ns and nc.
  func.func private @lcd_text(%flags: i64, %ns: !llvm.ptr, %nc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c128 = arith.constant 128 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %bg = arith.constant 0xFF0B132B : i64
    %old = llvm.call @glyph_subpixel() : () -> i64
    %splash = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %sp = llvm.call @showcase_scene(%splash) : (!llvm.ptr) -> i64
    %clips = func.call @scene_clips() : () -> !llvm.ptr
    // Orders 1 (RGB) and 2 (BGR); failure codes 10 + k * 20 (showcase) and
    // 20 + k * 20 (clips) for order k + 1.
    %e = scf.for %k = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ord = arith.addi %k, %c1 : i64
      llvm.call @glyph_subpixel_set(%ord) : (i64) -> ()
      %k20 = arith.muli %k, %c20 : i64
      %b0 = arith.addi %k20, %c10 : i64
      %b1 = arith.addi %k20, %c20 : i64
      %e0 = func.call @gpu_vs_cpu(%splash, %ns, %b0, %flags) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %e1 = func.call @gpu_vs_cpu(%clips, %nc, %b1, %flags) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %a0 = arith.cmpi eq, %acc, %c0 : i64
      %a1 = arith.cmpi eq, %e0, %c0 : i64
      %f0 = arith.select %a1, %e1, %e0 : i64
      %f = arith.select %a0, %f0, %acc : i64
      scf.yield %f : i64
    }
    llvm.call @glyph_subpixel_set(%old) : (i64) -> ()
    llvm.call @scene_free(%splash) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%clips) : (!llvm.ptr) -> ()
    return %e : i64
  }

  // 0..255..0 triangle wave of t (period 512).
  func.func private @tri(%t: i64) -> i64 {
    %c255 = arith.constant 255 : i64
    %c511 = arith.constant 511 : i64
    %m = arith.andi %t, %c511 : i64
    %up = arith.cmpi ule, %m, %c255 : i64
    %dn = arith.subi %c511, %m : i64
    %v = arith.select %up, %m, %dn : i64
    return %v : i64
  }

  // A w x h planar picture (subsampling sx, sy; range) of triangle waves:
  // Y' along x + y, Cb along x, Cr along y.  Null when out of memory.
  func.func private @ycbcr_mk(%w: i64, %h: i64, %sx: i64, %sy: i64, %range: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fsz = layout.size @ycbcr
    %f = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %img = llvm.call @scene_ycbcr_new(%w, %h, %sx, %sy, %range, %f) : (i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %ok = llvm.icmp "ne" %img, %z : !llvm.ptr
    scf.if %ok {
      %y = layout.load %f, @ycbcr::@y : !llvm.ptr -> !llvm.ptr
      %cb = layout.load %f, @ycbcr::@cb : !llvm.ptr -> !llvm.ptr
      %cr = layout.load %f, @ycbcr::@cr : !llvm.ptr -> !llvm.ptr
      %ys = layout.load %f, @ycbcr::@ys : !llvm.ptr -> i64
      %cs = layout.load %f, @ycbcr::@cs : !llvm.ptr -> i64
      %cw = layout.load %f, @ycbcr::@cw : !llvm.ptr -> i64
      %ch = layout.load %f, @ycbcr::@ch : !llvm.ptr -> i64
      scf.for %j = %c0 to %h step %c1 : i64 {
        scf.for %i = %c0 to %w step %c1 : i64 {
          %a = arith.muli %i, %c3 : i64
          %b = arith.muli %j, %c5 : i64
          %t = arith.addi %a, %b : i64
          %v = func.call @tri(%t) : (i64) -> i64
          %v8 = arith.trunci %v : i64 to i8
          %ro = arith.muli %j, %ys : i64
          %o = arith.addi %ro, %i : i64
          %p = llvm.getelementptr %y[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %v8, %p : i8, !llvm.ptr
        }
      }
      scf.for %j = %c0 to %ch step %c1 : i64 {
        scf.for %i = %c0 to %cw step %c1 : i64 {
          %ti = arith.muli %i, %c7 : i64
          %tj = arith.muli %j, %c5 : i64
          %u = func.call @tri(%ti) : (i64) -> i64
          %v = func.call @tri(%tj) : (i64) -> i64
          %u8 = arith.trunci %u : i64 to i8
          %v8 = arith.trunci %v : i64 to i8
          %ro = arith.muli %j, %cs : i64
          %o = arith.addi %ro, %i : i64
          %pb = llvm.getelementptr %cb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pr = llvm.getelementptr %cr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %u8, %pb : i8, !llvm.ptr
          llvm.store %v8, %pr : i8, !llvm.ptr
        }
      }
    }
    return %img : !llvm.ptr
  }

  // The CPU path's picture of planar image img shown at dw x dh: its
  // conversion scaled by scale_area, as an ARGB scene image (null when
  // out of memory or the conversion fails).
  func.func private @ycbcr_cpu(%img: !llvm.ptr, %dw: i64, %dh: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
    %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %dn = arith.muli %dw, %dh : i64
    %db = arith.muli %dn, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
    %pl = layout.addr %img, @scene_image::@planes : !llvm.ptr
    %rc = llvm.call @ycbcr_to_argb(%pl, %px) : (!llvm.ptr, !llvm.ptr) -> i64
    %c4_row = arith.constant 4 : i64
    %row_bytes = arith.muli %dw, %c4_row : i64
    %sc = llvm.call @scale_area(%px, %w, %h, %dst, %row_bytes, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %rc, %c0 : i64
    %ok1 = arith.cmpi eq, %sc, %dn : i64
    %ok = arith.andi %ok0, %ok1 : i1
    %res = scf.if %ok -> (!llvm.ptr) {
      %i = llvm.call @scene_image_new(%dst, %dw, %dh) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      scf.yield %i : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %res : !llvm.ptr
  }

  // Adds planar image img at (x, y, dw, dh) to the GPU scene g and its CPU
  // path picture there to the reference scene c; acc or code on failure.
  func.func private @ycbcr_pair(%acc: i64, %g: !llvm.ptr, %c: !llvm.ptr, %img: !llvm.ptr, %x: i64, %y: i64, %dw: i64, %dh: i64, %code: i64) -> i64 {
    %z = llvm.mlir.zero : !llvm.ptr
    %have = llvm.icmp "ne" %img, %z : !llvm.ptr
    %e0 = func.call @t_expect(%acc, %have, %code) : (i64, i1, i64) -> i64
    scf.if %have {
      %ig = llvm.call @scene_add_image(%g, %img, %x, %y, %dw, %dh) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %ref = func.call @ycbcr_cpu(%img, %dw, %dh) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %ic = llvm.call @scene_add_image(%c, %ref, %x, %y, %dw, %dh) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      llvm.call @scene_image_release(%ref) : (!llvm.ptr) -> ()
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    }
    return %e0 : i64
  }

  func.func @test_gpu3d_ycbcr() -> i64 attributes {test.cases = "gpu-gl"} {
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_no3d : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c0 = arith.constant 0 : i64
    %nm = llvm.mlir.addressof @msg_ycbcr : !llvm.ptr
    %e = func.call @ycbcr_vs_cpu(%c0, %nm) : (i64, !llvm.ptr) -> i64
    return %e : i64
  }

  func.func @test_venus_ycbcr() -> i64 attributes {test.cases = "gpu-venus"} {
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c2 = arith.constant 2 : i64
    %nm = llvm.mlir.addressof @msg_venus_ycbcr : !llvm.ptr
    %e = func.call @ycbcr_vs_cpu(%c2, %nm) : (i64, !llvm.ptr) -> i64
    return %e : i64
  }

  // The planar pictures (header of test_gpu3d_ycbcr) on a renderer made
  // with flags, compared under nm.
  func.func private @ycbcr_vs_cpu(%flags: i64, %nm: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %bytes = arith.constant 1228800 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %bg = arith.constant 0xFF000000 : i64
    %full = layout.constant @YCBCR_FULL
    %studio = layout.constant @YCBCR_STUDIO
    %g = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %c = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    // The JPEG fixture as planes.
    %jpg = llvm.mlir.addressof @jpeg_fixture_test : !llvm.ptr
    %jl = arith.constant 1449 : i64
    %info = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %ri = llvm.call @jpeg_ycbcr_info(%jpg, %jl, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%c0, %ri, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %jw = llvm.load %info : !llvm.ptr -> i64
    %ip1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ip2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ip3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %jh = llvm.load %ip1 : !llvm.ptr -> i64
    %jsx = llvm.load %ip2 : !llvm.ptr -> i64
    %jsy = llvm.load %ip3 : !llvm.ptr -> i64
    %fsz = layout.size @ycbcr
    %f = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ji = llvm.call @scene_ycbcr_new(%jw, %jh, %jsx, %jsy, %full, %f) : (i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %rd = llvm.call @jpeg_decode_ycbcr(%jpg, %jl, %f, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c3 = arith.constant 3 : i64
    %e2 = func.call @t_expect_eq(%e1, %rd, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // Shown twice: 1:1 and 4x (each pair takes one reference).
    llvm.call @scene_image_retain(%ji) : (!llvm.ptr) -> ()
    %c16 = arith.constant 16 : i64
    %c10 = arith.constant 10 : i64
    %e3 = func.call @ycbcr_pair(%e2, %g, %c, %ji, %c8, %c8, %jw, %jh, %c10) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %jw4 = arith.muli %jw, %c4 : i64
    %jh4 = arith.muli %jh, %c4 : i64
    %x80 = arith.constant 80 : i64
    %c11 = arith.constant 11 : i64
    %e4 = func.call @ycbcr_pair(%e3, %g, %c, %ji, %x80, %c8, %jw4, %jh4, %c11) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // Synthetic pictures: full 4:2:0 300 x 200 halved, studio 4:2:0 at
    // 2/3, full 4:4:4 and 4:2:2 at 1:1.
    %c300 = arith.constant 300 : i64
    %c200 = arith.constant 200 : i64
    %c150 = arith.constant 150 : i64
    %c100 = arith.constant 100 : i64
    %c133 = arith.constant 133 : i64
    %x350 = arith.constant 350 : i64
    %y120 = arith.constant 120 : i64
    %y220 = arith.constant 220 : i64
    %y260 = arith.constant 260 : i64
    %y340 = arith.constant 340 : i64
    %c99 = arith.constant 99 : i64
    %c77 = arith.constant 77 : i64
    %c61 = arith.constant 61 : i64
    %a = func.call @ycbcr_mk(%c300, %c200, %c2, %c2, %full) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %c12 = arith.constant 12 : i64
    %e5 = func.call @ycbcr_pair(%e4, %g, %c, %a, %x350, %c8, %c150, %c100, %c12) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %b = func.call @ycbcr_mk(%c300, %c200, %c2, %c2, %studio) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %c13 = arith.constant 13 : i64
    %e6 = func.call @ycbcr_pair(%e5, %g, %c, %b, %x350, %y120, %c200, %c133, %c13) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %d = func.call @ycbcr_mk(%c99, %c77, %c1, %c1, %full) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %c14 = arith.constant 14 : i64
    %e7 = func.call @ycbcr_pair(%e6, %g, %c, %d, %c8, %y260, %c99, %c77, %c14) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %k = func.call @ycbcr_mk(%c99, %c61, %c2, %c1, %full) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %c15 = arith.constant 15 : i64
    %e8 = func.call @ycbcr_pair(%e7, %g, %c, %k, %c8, %y340, %c99, %c61, %c15) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ok8 = arith.cmpi eq, %e8, %c0 : i64
    %res = scf.if %ok8 -> (i64) {
      %ref = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %cn = func.call @cpu_render(%c, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
      %cok = arith.cmpi sge, %cn, %c0 : i64
      %c20 = arith.constant 20 : i64
      %e9 = func.call @t_expect(%c0, %cok, %c20) : (i64, i1, i64) -> i64
      %r = llvm.call @gpur_new(%flags) : (i64) -> !llvm.ptr
      %nr = llvm.icmp "ne" %r, %z : !llvm.ptr
      %c21 = arith.constant 21 : i64
      %e10 = func.call @t_expect(%e9, %nr, %c21) : (i64, i1, i64) -> i64
      %ok10 = arith.cmpi eq, %e10, %c0 : i64
      %e11 = scf.if %ok10 -> (i64) {
        %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        llvm.store %z, %tp : !llvm.ptr, !llvm.ptr
        %c30 = arith.constant 30 : i64
        %e = func.call @gpu_pass(%r, %g, %ref, %nm, %c30, %tp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        func.call @drop_surface(%r, %t) : (!llvm.ptr, !llvm.ptr) -> ()
        llvm.call @gpur_free(%r) : (!llvm.ptr) -> ()
        scf.yield %e : i64
      } else {
        scf.yield %e10 : i64
      }
      llvm.call @free(%ref) : (!llvm.ptr) -> ()
      scf.yield %e11 : i64
    } else {
      scf.yield %e8 : i64
    }
    llvm.call @scene_free(%g) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%c) : (!llvm.ptr) -> ()
    return %res : i64
  }


  // Latches sf into command id at (x, y, w, h), draws its changes into
  // the buffer's texture on the GPU, renders the scene's damage into
  // target t and compares it with the CPU render of the whole scene (the
  // surface's buffer first drawn on the CPU with pool); base + 0..3 name
  // failing steps.
  func.func private @surf_step(%r: !llvm.ptr, %s: !llvm.ptr, %t: !llvm.ptr, %sf: !llvm.ptr, %id: i64, %x: i64, %y: i64, %w: i64, %h: i64, %ref: !llvm.ptr, %name: !llvm.ptr, %base: i64, %pool: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %npx = arith.constant 307200 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %l = llvm.call @surf_latch(%sf, %s, %id, %x, %y, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %e0 = func.call @t_expect_eq(%c0, %l, %c1, %base) : (i64, i64, i64, i64) -> i64
    %u = llvm.call @surf_upload(%sf, %r) : (!llvm.ptr, !llvm.ptr) -> i64
    %b1 = arith.addi %base, %c1 : i64
    %e1 = func.call @t_expect_eq(%e0, %u, %c0, %b1) : (i64, i64, i64, i64) -> i64
    %dsz = layout.size @dirty
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @dirty_init(%d, %c640, %c480) : (!llvm.ptr, i64, i64) -> ()
    %nt = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %maxr = layout.constant @DIRTY_RECTS
    %rb = arith.muli %maxr, %c32 : i64
    %rects = llvm.alloca %rb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @dirty_rects(%d, %rects, %maxr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rc = llvm.call @surf_render_cpu(%sf, %pool) : (!llvm.ptr, !llvm.ptr) -> i64
    %cn = func.call @cpu_render(%s, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
    %rr = llvm.call @gpur_render(%r, %s, %t, %z, %z, %c0, %rects, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %b2 = arith.addi %base, %c2 : i64
    %e2 = func.call @t_expect_eq(%e1, %rr, %c0, %b2) : (i64, i64, i64, i64) -> i64
    %rbk = llvm.call @gpur_readback(%r, %t) : (!llvm.ptr, !llvm.ptr) -> i64
    %e3 = func.call @t_expect_eq(%e2, %rbk, %c0, %b2) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %e3, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %px = llvm.call @gpu_surface_pixels(%t) : (!llvm.ptr) -> !llvm.ptr
      %dd = func.call @compare(%px, %ref, %npx, %name) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %b3 = arith.addi %base, %c3 : i64
      %x3 = func.call @t_expect_eq(%c0, %dd, %c0, %b3) : (i64, i64, i64, i64) -> i64
      scf.yield %x3 : i64
    } else {
      scf.yield %e3 : i64
    }
    return %res : i64
  }

  func.func @test_gpu3d_surfaces() -> i64 attributes {test.cases = "gpu-gl"} {
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_no3d : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %flags0 = arith.constant 0 : i64
    %e = func.call @surfaces(%flags0) : (i64) -> i64
    return %e : i64
  }

  func.func @test_venus_surfaces() -> i64 attributes {test.cases = "gpu-venus"} {
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %flags2 = arith.constant 2 : i64
    %e = func.call @surfaces(%flags2) : (i64) -> i64
    return %e : i64
  }

  // Two producer surfaces over the showcase (header of test_gpu3d_surfaces)
  // on a renderer made with flags.
  func.func private @surfaces(%flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %c75 = arith.constant 75 : i64
    %c80 = arith.constant 80 : i64
    %c100 = arith.constant 100 : i64
    %c120 = arith.constant 120 : i64
    %c128 = arith.constant 128 : i64
    %c150 = arith.constant 150 : i64
    %c160 = arith.constant 160 : i64
    %c180 = arith.constant 180 : i64
    %c200 = arith.constant 200 : i64
    %c240 = arith.constant 240 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %bytes = arith.constant 1228800 : i64
    %bg = arith.constant 0xFF0B132B : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    // Surface 1: opaque, a panel with a disc and a rounded rect.
    %panel = arith.constant 0xFF3A506B : i64
    %amber = arith.constant 0xFFE0A030 : i64
    %teal = arith.constant 0xFF2A9D8F : i64
    %p1 = llvm.call @scene_new(%c200, %c150, %c8, %panel) : (i64, i64, i64, i64) -> !llvm.ptr
    %a1 = llvm.call @scene_add_circle(%p1, %c100, %c75, %c60, %amber) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %a2 = llvm.call @scene_add_round_rect(%p1, %c20, %c100, %c160, %c40, %c20, %teal) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %s1 = llvm.call @surf_new_scene(%p1, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %k1 = llvm.call @surf_commit_scene(%s1) : (!llvm.ptr) -> i64
    // Surface 2, not promised opaque: a translucent veil and a disc over
    // its background.
    %ground = arith.constant 0xFF603020 : i64
    %veil = arith.constant 0x80206080 : i64
    %cyan = arith.constant 0xFF30C0C0 : i64
    %p2 = llvm.call @scene_new(%c160, %c120, %c8, %ground) : (i64, i64, i64, i64) -> !llvm.ptr
    %b1 = llvm.call @scene_add_rect(%p2, %c20, %c0, %c120, %c120, %veil) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %b2 = llvm.call @scene_add_circle(%p2, %c80, %c60, %c40, %cyan) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %s2 = llvm.call @surf_new_scene(%p2, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %k2 = llvm.call @surf_commit_scene(%s2) : (!llvm.ptr) -> i64
    // The scene: showcase, then the surfaces' image commands in z order.
    %s = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %sp = llvm.call @showcase_scene(%s) : (!llvm.ptr) -> i64
    %id1 = llvm.call @scene_add_image(%s, %z, %c120, %c100, %c200, %c150) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %id2 = llvm.call @scene_add_image(%s, %z, %c240, %c180, %c240, %c180) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %op = arith.constant 0xA0000000 : i64
    %so = llvm.call @scene_set_color(%s, %id2, %op) : (!llvm.ptr, i64, i64) -> i64
    %l1 = llvm.call @surf_latch(%s1, %s, %id1, %c120, %c100, %c200, %c150) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %l2 = llvm.call @surf_latch(%s2, %s, %id2, %c240, %c180, %c240, %c180) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // The CPU reference: the buffers drawn from their snapshots, then the
    // display.
    %rc1 = llvm.call @surf_render_cpu(%s1, %pool) : (!llvm.ptr, !llvm.ptr) -> i64
    %rc2 = llvm.call @surf_render_cpu(%s2, %pool) : (!llvm.ptr, !llvm.ptr) -> i64
    %ref = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %cn = func.call @cpu_render(%s, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
    %lsum = arith.addi %l1, %l2 : i64
    %kk = arith.ori %k1, %k2 : i64
    %rr = arith.ori %rc1, %rc2 : i64
    %kr = arith.ori %kk, %rr : i64
    %e0 = func.call @t_expect_eq(%c0, %kr, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @t_expect_eq(%e0, %lsum, %c2, %c1) : (i64, i64, i64, i64) -> i64
    %r = llvm.call @gpur_new(%flags) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "ne" %r, %z : !llvm.ptr
    %e2 = func.call @t_expect(%e1, %nr, %c2) : (i64, i1, i64) -> i64
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    %res = scf.if %ok2 -> (i64) {
      // The GPU draws each snapshot into its buffer's texture.
      %u1 = llvm.call @surf_upload(%s1, %r) : (!llvm.ptr, !llvm.ptr) -> i64
      %u2 = llvm.call @surf_upload(%s2, %r) : (!llvm.ptr, !llvm.ptr) -> i64
      %uu = arith.ori %u1, %u2 : i64
      %c3 = arith.constant 3 : i64
      %e3 = func.call @t_expect_eq(%c0, %uu, %c0, %c3) : (i64, i64, i64, i64) -> i64
      %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      llvm.store %z, %tp : !llvm.ptr, !llvm.ptr
      %name = llvm.mlir.addressof @msg_surfaces : !llvm.ptr
      %c10 = arith.constant 10 : i64
      %e10 = func.call @gpu_pass(%r, %s, %ref, %name, %c10, %tp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %e10b = arith.ori %e3, %e10 : i64
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %ok10 = arith.cmpi eq, %e10b, %c0 : i64
      %e30 = scf.if %ok10 -> (i64) {
        // Drain the first frame's damage, then commit the translucent
        // surface through its other buffer (a new texture drawn whole) and
        // back (only the region it lacks drawn).
        %dsz = layout.size @dirty
        %dd = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        llvm.call @dirty_init(%dd, %c640, %c480) : (!llvm.ptr, i64, i64) -> ()
        %nt = llvm.call @scene_take_damage(%s, %dd) : (!llvm.ptr, !llvm.ptr) -> i64
        %mag = arith.constant 0xFFC040C0 : i64
        %m1 = llvm.call @scene_add_rect(%p2, %c20, %c20, %c40, %c30, %mag) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        %k3 = llvm.call @surf_commit_scene(%s2) : (!llvm.ptr) -> i64
        %nb = llvm.mlir.addressof @msg_surf_b : !llvm.ptr
        %c20b = arith.constant 20 : i64
        %e20 = func.call @surf_step(%r, %s, %t, %s2, %id2, %c240, %c180, %c240, %c180, %ref, %nb, %c20b, %pool) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %lime = arith.constant 0xFF8AC926 : i64
        %m2 = llvm.call @scene_add_rect(%p2, %c100, %c64, %c24, %c50, %lime) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        %k4 = llvm.call @surf_commit_scene(%s2) : (!llvm.ptr) -> i64
        %na = llvm.mlir.addressof @msg_surf_a : !llvm.ptr
        %c30b = arith.constant 30 : i64
        %e30a = func.call @surf_step(%r, %s, %t, %s2, %id2, %c240, %c180, %c240, %c180, %ref, %na, %c30b, %pool) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %k34 = arith.ori %k3, %k4 : i64
        %c40e = arith.constant 40 : i64
        %e40 = func.call @t_expect_eq(%c0, %k34, %c0, %c40e) : (i64, i64, i64, i64) -> i64
        %p20 = arith.cmpi ne, %e20, %c0 : i64
        %v0 = arith.select %p20, %e20, %e30a : i64
        %p30 = arith.cmpi ne, %v0, %c0 : i64
        %v1 = arith.select %p30, %v0, %e40 : i64
        scf.yield %v1 : i64
      } else {
        scf.yield %e10b : i64
      }
      func.call @drop_surface(%r, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @gpur_free(%r) : (!llvm.ptr) -> ()
      scf.yield %e30 : i64
    } else {
      scf.yield %e2 : i64
    }
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%s1) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%s2) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%p1) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%p2) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    return %res : i64
  }

  func.func @test_gpu3d_scene_surface() -> i64 attributes {test.cases = "gpu-gl"} {
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_no3d : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %flags0 = arith.constant 0 : i64
    %e = func.call @scene_surface(%flags0) : (i64) -> i64
    return %e : i64
  }

  func.func @test_venus_scene_surface() -> i64 attributes {test.cases = "gpu-venus"} {
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %flags2 = arith.constant 2 : i64
    %e = func.call @scene_surface(%flags2) : (i64) -> i64
    return %e : i64
  }

  // A scene surface over the showcase (header of test_gpu3d_scene_surface)
  // on a renderer made with flags.
  func.func private @scene_surface(%flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %c80 = arith.constant 80 : i64
    %c90 = arith.constant 90 : i64
    %c120 = arith.constant 120 : i64
    %c128 = arith.constant 128 : i64
    %c153 = arith.constant 153 : i64
    %c160 = arith.constant 160 : i64
    %c170 = arith.constant 170 : i64
    %c240 = arith.constant 240 : i64
    %c300 = arith.constant 300 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %bytes = arith.constant 1228800 : i64
    %bg = arith.constant 0xFF0B132B : i64
    %panel = arith.constant 0xFF1A2B3C : i64
    %pink = arith.constant 0xFFE07090 : i64
    %blue = arith.constant 0xFF3060D0 : i64
    %gold = arith.constant 0xFFE0B040 : i64
    %red = arith.constant 0xFFD03030 : i64
    %green = arith.constant 0xFF30B050 : i64
    %lime = arith.constant 0xFF8AC926 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    // The producer's scene and its surface.
    %sc = llvm.call @scene_new(%c240, %c160, %c16, %panel) : (i64, i64, i64, i64) -> !llvm.ptr
    %r0 = llvm.call @scene_add_rect(%sc, %c10, %c10, %c80, %c50, %pink) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %d0 = llvm.call @scene_add_circle(%sc, %c170, %c60, %c40, %blue) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %pa = llvm.call @path_new() : () -> !llvm.ptr
    %fx = arith.constant 120.0 : f32
    %fy = arith.constant 105.0 : f32
    %fr = arith.constant 45.0 : f32
    func.call @star(%pa, %fx, %fy, %fr) : (!llvm.ptr, f32, f32, f32) -> ()
    %nz = arith.constant 0 : i64
    %zw = arith.constant 0.0 : f64
    %p0 = llvm.call @scene_add_path(%sc, %pa, %nz, %zw, %gold) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
    llvm.call @path_release(%pa) : (!llvm.ptr) -> ()
    %op = arith.constant 1 : i64
    %g1 = llvm.call @scene_push_effect(%sc, %op, %c153, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %q0 = llvm.call @scene_add_circle(%sc, %c50, %c120, %c30, %red) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %q1 = llvm.call @scene_add_circle(%sc, %c80, %c120, %c30, %green) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %g2 = llvm.call @scene_pop_effect(%sc) : (!llvm.ptr) -> i64
    %sf = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %k = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%c0, %k, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // The top bar's workspace pips as a translucent scene surface (its
    // background clear, composed over what is below it): the TH_SELECTION
    // mark under the current number in TH_ACCENT, then an empty one's
    // number in TH_INK3 over nothing.  The GPU stores these translucent
    // texels as linear premultiplied values, not as the CPU's encoded
    // premultiplied ones.
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c22 = arith.constant 22 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c72 = arith.constant 72 : i64
    %c400 = arith.constant 400 : i64
    %selr = layout.constant @TH_SELECTION
    %accr = layout.constant @TH_ACCENT
    %ink3r = layout.constant @TH_INK3
    %sel = func.call @theme_color(%selr) : (i64) -> i64
    %acc = func.call @theme_color(%accr) : (i64) -> i64
    %ink3 = func.call @theme_color(%ink3r) : (i64) -> i64
    %semi = layout.constant @FACE_SANS_SEMIBOLD
    %pd = llvm.mlir.addressof @pip_digits : !llvm.ptr
    %pd2 = llvm.getelementptr %pd[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %pc = llvm.call @scene_new(%c120, %c64, %c8, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %rxs = layout.constant @TH_R_XS
    %pm = llvm.call @scene_add_round_rect(%pc, %c8, %c8, %c48, %c48, %rxs, %sel) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %pt1 = llvm.call @scene_add_text(%pc, %c22, %c12, %pd, %c1, %semi, %c32, %c40, %c0, %acc) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %pt2 = llvm.call @scene_add_text(%pc, %c72, %c12, %pd2, %c1, %semi, %c32, %c40, %c0, %ink3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %psf = llvm.call @surf_new_scene(%pc, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %pk = llvm.call @surf_commit_scene(%psf) : (!llvm.ptr) -> i64
    %e1p = func.call @t_expect_eq(%e1, %pk, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // The display: showcase, then the surfaces' image commands.
    %s = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %sp = llvm.call @showcase_scene(%s) : (!llvm.ptr) -> i64
    %id = llvm.call @scene_add_image(%s, %z, %c300, %c240, %c240, %c160) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %pid = llvm.call @scene_add_image(%s, %z, %c16, %c400, %c120, %c64) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %l = llvm.call @surf_latch(%sf, %s, %id, %c300, %c240, %c240, %c160) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %pl = llvm.call @surf_latch(%psf, %s, %pid, %c16, %c400, %c120, %c64) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    // The pips' buffer once more under a transform: a path painted with
    // the texture the GPU drew (pipeline 9 must decode its texels as they
    // are, as pipeline 4 does; unpremultiplied they came out cyan).
    %pimg = llvm.call @surf_image(%psf) : (!llvm.ptr) -> !llvm.ptr
    %one64 = arith.constant 1.0 : f64
    %zero64 = arith.constant 0.0 : f64
    %tx64 = arith.constant 144.0 : f64
    %xt = llvm.call @scene_push_transform(%s, %one64, %zero64, %zero64, %one64, %tx64, %zero64) : (!llvm.ptr, f64, f64, f64, f64, f64, f64) -> i64
    %xi = llvm.call @scene_add_image(%s, %pimg, %c16, %c400, %c120, %c64) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %xq = llvm.call @scene_pop_transform(%s) : (!llvm.ptr) -> i64
    %e2a = func.call @t_expect_eq(%e1p, %l, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e2a, %pl, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %ref = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %rc0 = llvm.call @surf_render_cpu(%sf, %pool) : (!llvm.ptr, !llvm.ptr) -> i64
    %prc = llvm.call @surf_render_cpu(%psf, %pool) : (!llvm.ptr, !llvm.ptr) -> i64
    %rc = arith.ori %rc0, %prc : i64
    %e3 = func.call @t_expect_eq(%e2, %rc, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %cn = func.call @cpu_render(%s, %ref) : (!llvm.ptr, !llvm.ptr) -> i64
    %r = llvm.call @gpur_new(%flags) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "ne" %r, %z : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %e4 = func.call @t_expect(%e3, %nr, %c4) : (i64, i1, i64) -> i64
    %ok4 = arith.cmpi eq, %e4, %c0 : i64
    %res = scf.if %ok4 -> (i64) {
      // The GPU draws the snapshots into the buffers' textures.
      %u0 = llvm.call @surf_upload(%sf, %r) : (!llvm.ptr, !llvm.ptr) -> i64
      %pu = llvm.call @surf_upload(%psf, %r) : (!llvm.ptr, !llvm.ptr) -> i64
      %u = arith.ori %u0, %pu : i64
      %c5 = arith.constant 5 : i64
      %e5 = func.call @t_expect_eq(%c0, %u, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      llvm.store %z, %tp : !llvm.ptr, !llvm.ptr
      %name = llvm.mlir.addressof @msg_ssurf : !llvm.ptr
      %e10 = func.call @gpu_pass(%r, %s, %ref, %name, %c10, %tp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %e10b = arith.ori %e5, %e10 : i64
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %ok10 = arith.cmpi eq, %e10b, %c0 : i64
      %e30 = scf.if %ok10 -> (i64) {
        %dsz = layout.size @dirty
        %dd = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        llvm.call @dirty_init(%dd, %c640, %c480) : (!llvm.ptr, i64, i64) -> ()
        %nt = llvm.call @scene_take_damage(%s, %dd) : (!llvm.ptr, !llvm.ptr) -> i64
        // The rect moves: the other buffer, a new texture drawn whole.
        %m1 = llvm.call @scene_set_rect(%sc, %r0, %c90, %c60, %c60, %c40) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        %k2 = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
        %nb = llvm.mlir.addressof @msg_ssurf_b : !llvm.ptr
        %c20 = arith.constant 20 : i64
        %e20 = func.call @surf_step(%r, %s, %t, %sf, %id, %c300, %c240, %c240, %c160, %ref, %nb, %c20, %pool) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        // The disc turns lime: back to the first buffer, only the region
        // it lacks drawn into its texture.
        %m2 = llvm.call @scene_set_color(%sc, %d0, %lime) : (!llvm.ptr, i64, i64) -> i64
        %k3 = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
        %na = llvm.mlir.addressof @msg_ssurf_a : !llvm.ptr
        %c30b = arith.constant 30 : i64
        %e30a = func.call @surf_step(%r, %s, %t, %sf, %id, %c300, %c240, %c240, %c160, %ref, %na, %c30b, %pool) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %kk = arith.ori %k2, %k3 : i64
        %c40e = arith.constant 40 : i64
        %e40 = func.call @t_expect_eq(%c0, %kk, %c0, %c40e) : (i64, i64, i64, i64) -> i64
        %p20 = arith.cmpi ne, %e20, %c0 : i64
        %v0 = arith.select %p20, %e20, %e30a : i64
        %p30 = arith.cmpi ne, %v0, %c0 : i64
        %v1 = arith.select %p30, %v0, %e40 : i64
        scf.yield %v1 : i64
      } else {
        scf.yield %e10b : i64
      }
      func.call @drop_surface(%r, %t) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @gpur_free(%r) : (!llvm.ptr) -> ()
      scf.yield %e30 : i64
    } else {
      scf.yield %e4 : i64
    }
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%psf) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%pc) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // The dense scene of test_gpu3d_build_parallel (header): 2400 commands
  // cycling three text runs (4 to 8 glyph slots at 12 px), a rect, a disc
  // and a star path, a 32 x 32 image every 100 commands, a rect clip
  // around ten commands every 300, then an opacity group of two discs:
  // about 50000 vertices, within the 65536 of the renderer's vertex
  // buffer (gpur_render fails a larger frame with -E2BIG).
  func.func private @scene_dense(%img: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c37 = arith.constant 37 : i64
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %c153 = arith.constant 153 : i64
    %c300 = arith.constant 300 : i64
    %c400 = arith.constant 400 : i64
    %c420 = arith.constant 420 : i64
    %c440 = arith.constant 440 : i64
    %c450 = arith.constant 450 : i64
    %c480 = arith.constant 480 : i64
    %c560 = arith.constant 560 : i64
    %c640 = arith.constant 640 : i64
    %c2400 = arith.constant 2400 : i64
    %c4096 = arith.constant 4096 : i64
    %mix = arith.constant 0x00A3C5E7 : i64
    %rgb = arith.constant 0x00FFFFFF : i64
    %opaque = arith.constant 0xFF000000 : i64
    %half = arith.constant 0x80000000 : i64
    %bg = arith.constant 0xFF101820 : i64
    %red = arith.constant 0xFFE03030 : i64
    %green = arith.constant 0xC030C030 : i64
    %nz = arith.constant 0 : i64
    %zw = arith.constant 0.0 : f64
    %f20 = arith.constant 20.0 : f32
    %f14 = arith.constant 14.0 : f32
    %s = llvm.call @scene_new(%c640, %c480, %c4096, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %txt = llvm.mlir.addressof @s_dense : !llvm.ptr
    scf.for %i = %c0 to %c2400 step %c1 : i64 {
      %xa = arith.muli %i, %c37 : i64
      %x = arith.remui %xa, %c560 : i64
      %ya = arith.muli %i, %c13 : i64
      %yb = arith.remui %ya, %c440 : i64
      %y = arith.addi %yb, %c10 : i64
      %ca = arith.muli %i, %mix : i64
      %cb = arith.andi %ca, %rgb : i64
      %col = arith.ori %cb, %opaque : i64
      %tcol = arith.ori %cb, %half : i64
      %ci = arith.remui %i, %c300 : i64
      %open = arith.cmpi eq, %ci, %c0 : i64
      scf.if %open {
        %cx = arith.addi %c20, %ci : i64
        %k = llvm.call @scene_push_clip(%s, %c1, %cx, %c20, %c560, %c400, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
      }
      %m = arith.remui %i, %c6 : i64
      %istext = arith.cmpi ult, %m, %c3 : i64
      scf.if %istext {
        %lr = arith.remui %i, %c5 : i64
        %len = arith.addi %lr, %c4 : i64
        %face3 = layout.constant @FACE_SANS
        %t = llvm.call @scene_add_text(%s, %x, %y, %txt, %len, %face3, %c12, %c0, %c0, %col) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      } else {
        %isrect = arith.cmpi eq, %m, %c3 : i64
        %isdisc = arith.cmpi eq, %m, %c4 : i64
        scf.if %isrect {
          %q = llvm.call @scene_add_rect(%s, %x, %y, %c24, %c14, %col) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
          %ii = arith.remui %i, %c100 : i64
          %isimg = arith.cmpi eq, %ii, %c3 : i64
          scf.if %isimg {
            %g = llvm.call @scene_add_image(%s, %img, %x, %y, %c32, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
          }
        } else {
          scf.if %isdisc {
            %rr = arith.remui %i, %c5 : i64
            %rad = arith.addi %rr, %c4 : i64
            %d = llvm.call @scene_add_circle(%s, %x, %y, %rad, %tcol) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          } else {
            %p = llvm.call @path_new() : () -> !llvm.ptr
            %fx0 = arith.uitofp %x : i64 to f32
            %fy0 = arith.uitofp %y : i64 to f32
            %fx = arith.addf %fx0, %f20 : f32
            %fy = arith.addf %fy0, %f20 : f32
            func.call @star(%p, %fx, %fy, %f14) : (!llvm.ptr, f32, f32, f32) -> ()
            %pa = llvm.call @scene_add_path(%s, %p, %nz, %zw, %tcol) : (!llvm.ptr, !llvm.ptr, i64, f64, i64) -> i64
            llvm.call @path_release(%p) : (!llvm.ptr) -> ()
          }
        }
      }
      %close = arith.cmpi eq, %ci, %c10 : i64
      scf.if %close {
        %kp = llvm.call @scene_pop_clip(%s) : (!llvm.ptr) -> i64
      }
    }
    %op = arith.constant 1 : i64
    %g1 = llvm.call @scene_push_effect(%s, %op, %c153, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %d0 = llvm.call @scene_add_circle(%s, %c420, %c300, %c50, %red) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %d1 = llvm.call @scene_add_circle(%s, %c450, %c300, %c50, %green) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %q1 = llvm.call @scene_pop_effect(%s) : (!llvm.ptr) -> i64
    return %s : !llvm.ptr
  }

  // Renders scene s whole into surface t with every frame build's fill
  // in k ranges (gpur_fill_ranges, the shell's `gpu fill`; restored after)
  // and reads it back: (ns of gpur_render, 0 | the first error).
  func.func private @render_k(%r: !llvm.ptr, %s: !llvm.ptr, %t: !llvm.ptr, %rect: !llvm.ptr, %k: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %old = llvm.call @gpur_fill_ranges(%k) : (i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %e = llvm.call @gpur_render(%r, %s, %t, %z, %z, %c0, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %rb = llvm.call @gpur_readback(%r, %t) : (!llvm.ptr, !llvm.ptr) -> i64
    %prev = llvm.call @gpur_fill_ranges(%old) : (i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %err = arith.select %bad, %e, %rb : i64
    %dt = arith.subi %t1, %t0 : i64
    %failed = arith.cmpi ne, %err, %c0 : i64
    scf.if %failed {
      %mb = llvm.mlir.addressof @msg_build_err : !llvm.ptr
      llvm.call @puts(%mb) : (!llvm.ptr) -> ()
      llvm.call @putu64(%k) : (i64) -> ()
      %me = llvm.mlir.addressof @msg_build_errno : !llvm.ptr
      llvm.call @puts(%me) : (!llvm.ptr) -> ()
      llvm.call @puthex(%err) : (i64) -> ()
      %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
      llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    }
    return %dt, %err : i64, i64
  }

  // Renders with the fill in k ranges and compares the pixels with ref
  // (the single range's): codes base (render or readback), base + 1
  // (pixels).
  func.func private @render_same(%acc: i64, %r: !llvm.ptr, %s: !llvm.ptr, %t: !llvm.ptr, %rect: !llvm.ptr, %k: i64, %ref: !llvm.ptr, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bytes = arith.constant 1228800 : i64
    %q:2 = func.call @render_k(%r, %s, %t, %rect, %k) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a0 = func.call @t_expect_eq(%acc, %q#1, %c0, %base) : (i64, i64, i64, i64) -> i64
    %px = llvm.call @gpu_surface_pixels(%t) : (!llvm.ptr) -> !llvm.ptr
    %eq = func.call @t_memeq(%px, %ref, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %b1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect(%a0, %eq, %b1) : (i64, i1, i64) -> i64
    return %a1 : i64
  }

  // The smaller time and the first error of (t, e) and (t2, e2).
  func.func private @best(%t: i64, %e: i64, %t2: i64, %e2: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %m = arith.minsi %t, %t2 : i64
    %had = arith.cmpi ne, %e, %c0 : i64
    %r = arith.select %had, %e, %e2 : i64
    return %m, %r : i64, i64
  }

  // Prints label, then ns as microseconds.
  func.func private @put_us(%label: !llvm.ptr, %ns: i64) {
    %c1000 = arith.constant 1000 : i64
    %us = arith.divui %ns, %c1000 : i64
    llvm.call @puts(%label) : (!llvm.ptr) -> ()
    llvm.call @putu64(%us) : (i64) -> ()
    return
  }

  // The fastest count pass and fill pass (ns, gpur_stats [5] and [6]) of
  // five frames of scene s with the fill in k ranges.
  func.func private @build_split(%r: !llvm.ptr, %s: !llvm.ptr, %t: !llvm.ptr, %rect: !llvm.ptr, %k: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %big = arith.constant 9223372036854775807 : i64
    %st = llvm.alloca %c1 x !llvm.array<7 x i64> : (i64) -> !llvm.ptr
    %m:2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%mc = %big, %mf = %big) -> (i64, i64) : i64 {
      %q:2 = func.call @render_k(%r, %s, %t, %rect, %k) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      llvm.call @gpur_stats(%r, %st) : (!llvm.ptr, !llvm.ptr) -> ()
      %pc = llvm.getelementptr %st[0, 5] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<7 x i64>
      %pf = llvm.getelementptr %st[0, 6] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<7 x i64>
      %cn = llvm.load %pc : !llvm.ptr -> i64
      %fn = llvm.load %pf : !llvm.ptr -> i64
      %nc = arith.minsi %mc, %cn : i64
      %nf = arith.minsi %mf, %fn : i64
      scf.yield %nc, %nf : i64, i64
    }
    return %m#0, %m#1 : i64, i64
  }

  // test_gpu3d_build_parallel / test_venus_build_parallel on a renderer
  // made with flags (header); bench names the bench line.
  func.func private @build_parallel(%flags: i64, %bench: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c640 = arith.constant 640 : i64
    %c480 = arith.constant 480 : i64
    %bytes = arith.constant 1228800 : i64
    %big = arith.constant 9223372036854775807 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %img = func.call @image_mk() : () -> !llvm.ptr
    %s = func.call @scene_dense(%img) : (!llvm.ptr) -> !llvm.ptr
    %r = llvm.call @gpur_new(%flags) : (i64) -> !llvm.ptr
    %hr = llvm.icmp "ne" %r, %z : !llvm.ptr
    %e1 = func.call @t_expect(%c0, %hr, %c1) : (i64, i1, i64) -> i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    cf.cond_br %ok1, ^surface, ^done(%e1 : i64)
  ^surface:
    %tout = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %z, %tout : !llvm.ptr, !llvm.ptr
    %cr = llvm.call @gpur_surface_new(%r, %c640, %c480, %tout) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %e2 = func.call @t_expect_eq(%e1, %cr, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %t = llvm.load %tout : !llvm.ptr -> !llvm.ptr
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    cf.cond_br %ok2, ^single, ^free(%e2 : i64)
  ^single:
    %rect = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    func.call @fill_rect(%rect, %c0, %c0, %c640, %c480) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %q1:2 = func.call @render_k(%r, %s, %t, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %e3 = func.call @t_expect_eq(%e2, %q1#1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %e3, %c0 : i64
    cf.cond_br %ok3, ^compare, ^free(%e3 : i64)
  ^compare:
    %ref = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %px = llvm.call @gpu_surface_pixels(%t) : (!llvm.ptr) -> !llvm.ptr
    %cp = llvm.call @memcpy(%ref, %px, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // 2, 3, 4 and 7 ranges, then the adaptive split: the same pixels.
    %b10 = arith.constant 10 : i64
    %b20 = arith.constant 20 : i64
    %b30 = arith.constant 30 : i64
    %b40 = arith.constant 40 : i64
    %b50 = arith.constant 50 : i64
    %a1 = func.call @render_same(%e3, %r, %s, %t, %rect, %c2, %ref, %b10) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @render_same(%a1, %r, %s, %t, %rect, %c3, %ref, %b20) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a3 = func.call @render_same(%a2, %r, %s, %t, %rect, %c4, %ref, %b30) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @render_same(%a3, %r, %s, %t, %rect, %c7, %ref, %b40) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a5 = func.call @render_same(%a4, %r, %s, %t, %rect, %c0, %ref, %b50) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    // bench: frames in one range, the adaptive split and four ranges,
    // interleaved over five rounds; the fastest of each.
    %fb:6 = scf.for %i = %c0 to %c5 step %c1 iter_args(%m1 = %big, %x1 = %c0, %mk = %big, %xk = %c0, %m4 = %big, %x4 = %c0) -> (i64, i64, i64, i64, i64, i64) : i64 {
      %r1:2 = func.call @render_k(%r, %s, %t, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %rk:2 = func.call @render_k(%r, %s, %t, %rect, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %r4:2 = func.call @render_k(%r, %s, %t, %rect, %c4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %n1:2 = func.call @best(%m1, %x1, %r1#0, %r1#1) : (i64, i64, i64, i64) -> (i64, i64)
      %nk:2 = func.call @best(%mk, %xk, %rk#0, %rk#1) : (i64, i64, i64, i64) -> (i64, i64)
      %n4:2 = func.call @best(%m4, %x4, %r4#0, %r4#1) : (i64, i64, i64, i64) -> (i64, i64)
      scf.yield %n1#0, %n1#1, %nk#0, %nk#1, %n4#0, %n4#1 : i64, i64, i64, i64, i64, i64
    }
    %b60 = arith.constant 60 : i64
    %b61 = arith.constant 61 : i64
    %b62 = arith.constant 62 : i64
    %a6 = func.call @t_expect_eq(%a5, %fb#1, %c0, %b60) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %fb#3, %c0, %b61) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %fb#5, %c0, %b62) : (i64, i64, i64, i64) -> i64
    %w = func.call @sched_parallel_width() : () -> i64
    llvm.call @puts(%bench) : (!llvm.ptr) -> ()
    %mfs = llvm.mlir.addressof @m_bb_single : !llvm.ptr
    %mfp = llvm.mlir.addressof @m_bb_par : !llvm.ptr
    %mf4 = llvm.mlir.addressof @m_bb_four : !llvm.ptr
    func.call @put_us(%mfs, %fb#0) : (!llvm.ptr, i64) -> ()
    func.call @put_us(%mfp, %fb#2) : (!llvm.ptr, i64) -> ()
    func.call @put_us(%mf4, %fb#4) : (!llvm.ptr, i64) -> ()
    %mw = llvm.mlir.addressof @m_bb_width : !llvm.ptr
    llvm.call @puts(%mw) : (!llvm.ptr) -> ()
    llvm.call @putu64(%w) : (i64) -> ()
    // The build's split (gpur_stats [5], [6]): the count pass and the
    // fill in one range and in four, the fastest of five frames each.
    %s1:2 = func.call @build_split(%r, %s, %t, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %s4:2 = func.call @build_split(%r, %s, %t, %rect, %c4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %mcn = llvm.mlir.addressof @m_bb_count : !llvm.ptr
    %mf1 = llvm.mlir.addressof @m_bb_fill1 : !llvm.ptr
    %mf4b = llvm.mlir.addressof @m_bb_fill4 : !llvm.ptr
    func.call @put_us(%mcn, %s1#0) : (!llvm.ptr, i64) -> ()
    func.call @put_us(%mf1, %s1#1) : (!llvm.ptr, i64) -> ()
    func.call @put_us(%mf4b, %s4#1) : (!llvm.ptr, i64) -> ()
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    cf.br ^free(%a8 : i64)
  ^free(%ef: i64):
    func.call @drop_surface(%r, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @gpur_free(%r) : (!llvm.ptr) -> ()
    cf.br ^done(%ef : i64)
  ^done(%res: i64):
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    return %res : i64
  }

  func.func @test_gpu3d_build_parallel() -> i64 attributes {test.cases = "gpu-gl"} {
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_no3d : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c0 = arith.constant 0 : i64
    %b = llvm.mlir.addressof @m_bb_virgl : !llvm.ptr
    %e = func.call @build_parallel(%c0, %b) : (i64, !llvm.ptr) -> i64
    return %e : i64
  }

  func.func @test_venus_build_parallel() -> i64 attributes {test.cases = "gpu-venus"} {
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %c2 = arith.constant 2 : i64
    %b = llvm.mlir.addressof @m_bb_venus : !llvm.ptr
    %e = func.call @build_parallel(%c2, %b) : (i64, !llvm.ptr) -> i64
    return %e : i64
  }

  // test_gpu3d_texture_retry (gpu-gl) and test_venus_texture_retry
  // (gpu-venus): a texture that cannot be made (a 65536 x 1 image, wider
  // than the host's 2D texture limit, virgl caps max_texture_2d_size or
  // Vulkan maxImageDimension2D) fails the frame with -E2BIG, so the
  // compositor draws it on the CPU, and so does the next frame of the
  // same scene: no record is left behind without its texture.  (virgl
  // used to ask for the texture: virglrenderer refused it with a context
  // error the submission does not report, and the frame went out
  // without the image; a record left without its texture made later
  // frames draw nothing for the image and report success.)  The renderer
  // then tracks only its target.
  func.func @test_gpu3d_texture_retry() -> i64 attributes {test.cases = "gpu-gl"} {
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_no3d : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %flags0 = arith.constant 0 : i64
    %e = func.call @texture_retry(%flags0) : (i64) -> i64
    return %e : i64
  }

  func.func @test_venus_texture_retry() -> i64 attributes {test.cases = "gpu-venus"} {
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^go, ^skip
  ^skip:
    %why = llvm.mlir.addressof @msg_novenus : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %flags2 = arith.constant 2 : i64
    %e = func.call @texture_retry(%flags2) : (i64) -> i64
    return %e : i64
  }

  // test_gpu3d_texture_retry on a renderer made with flags.
  func.func private @texture_retry(%flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c128 = arith.constant 128 : i64
    %c320 = arith.constant 320 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %wide = arith.constant 65536 : i64
    %bytes = arith.constant 262144 : i64
    %bg = arith.constant 0xFF0B132B : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %px = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %img = llvm.call @scene_image_new(%px, %wide, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    %s = llvm.call @scene_new(%c640, %c480, %c128, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %id = llvm.call @scene_add_image(%s, %img, %c10, %c10, %c320, %c8) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %r = llvm.call @gpur_new(%flags) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "ne" %r, %z : !llvm.ptr
    %e0 = func.call @t_expect(%c0, %nr, %c1) : (i64, i1, i64) -> i64
    %ok0 = arith.cmpi eq, %e0, %c0 : i64
    %res = scf.if %ok0 -> (i64) {
      %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %cr = llvm.call @gpur_surface_new(%r, %c640, %c480, %tp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %e1 = func.call @t_expect_eq(%c0, %cr, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %ok1 = arith.cmpi eq, %e1, %c0 : i64
      %v = scf.if %ok1 -> (i64) {
        %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %rect = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
        func.call @fill_rect(%rect, %c0, %c0, %c640, %c480) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %f1 = llvm.call @gpur_render(%r, %s, %t, %z, %z, %c0, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %e2big = arith.constant -7 : i64
        %e3 = func.call @t_expect_eq(%c0, %f1, %e2big, %c3) : (i64, i64, i64, i64) -> i64
        %f2 = llvm.call @gpur_render(%r, %s, %t, %z, %z, %c0, %rect, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %e4 = func.call @t_expect_eq(%e3, %f2, %e2big, %c4) : (i64, i64, i64, i64) -> i64
        %st = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
        llvm.call @gpur_stats(%r, %st) : (!llvm.ptr, !llvm.ptr) -> ()
        %st2 = llvm.getelementptr %st[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %nres = llvm.load %st2 : !llvm.ptr -> i64
        %e5 = func.call @t_expect_eq(%e4, %nres, %c1, %c5) : (i64, i64, i64, i64) -> i64
        func.call @drop_surface(%r, %t) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %e5 : i64
      } else {
        scf.yield %e1 : i64
      }
      llvm.call @gpur_free(%r) : (!llvm.ptr) -> ()
      scf.yield %v : i64
    } else {
      scf.yield %e0 : i64
    }
    llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    return %res : i64
  }

  func.func @test_gpu3d_fallback() -> i64 attributes {test.cases = "gpu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %avail = llvm.call @gpu_available() : () -> i1
    %e1 = func.call @t_expect(%c0, %avail, %c1) : (i64, i1, i64) -> i64
    %has = llvm.call @gpu_has_3d() : () -> i1
    %true = arith.constant true
    %no3d = arith.xori %has, %true : i1
    %e2 = func.call @t_expect(%e1, %no3d, %c2) : (i64, i1, i64) -> i64
    %r = llvm.call @gpur_new(%c0) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %r, %z : !llvm.ptr
    %c3 = arith.constant 3 : i64
    %e3 = func.call @t_expect(%e2, %none, %c3) : (i64, i1, i64) -> i64
    return %e3 : i64
  }
}
