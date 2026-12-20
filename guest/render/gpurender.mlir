// GPU renderer: the retained scene (render/scene.mlir) drawn by the host
// GPU through virgl (spec §16.2-16.5, §37.2-37.3).  A virgl context
// (CTX_CREATE with the VIRGL2 capset) receives Gallium command streams
// (render/virgl.mlir) in SUBMIT_3D; shaders are TGSI text, virgl's wire
// format, compiled by virglrenderer to the host's GLSL, so the image
// carries no binary shader.
//
// Pipelines (§16.4: prebuilt and cached): one vertex shader mapping pixel
// coordinates to clip space (CONST[0] = (2/W, 2/H, -1, -1)) and passing
// the pixel position, texture coordinate, premultiplied colour and two
// parameter vectors through; thirteen fragment shaders, each the GPU form
// of the CPU renderer's coverage rule (render/canvas.mlir, render/path.mlir)
// or effect step (render/frame.mlir) evaluated at the pixel centre:
//   0 solid   rects, the background
//   1 sdf     rounded rects and discs: clamp(r + 1/2 - |p - clamp(p, lo,
//             hi)|), the box-filter ramp of the Euclidean distance
//   2 tri     the minimum of the three edges' clamp(d + 1/2) ramps
//   3 line    Wu's split, 1 - |minor-axis distance| from the line through
//             the endpoint pixels' centres
//   4 image   a premultiplied B8G8R8A8 texture, bilinear (texel centres on
//             pixel centres at equal size: exact), its coverage times the
//             image command's opacity (the vertex colour's alpha, as
//             canvas_draw_image takes it); a.x = 1 for a texture the GPU
//             drew (a scene surface's buffer: encoded linear
//             premultiplied texels, decoded as they are)
//   5 mask    the colour times an 8-bit glyph-atlas texel (nearest)
//   6 lcd     subpixel text (canvas_fill_mask_lcd): the colour times the
//             per-channel coverage of an RGB glyph-atlas texel, with that
//             coverage times alpha as the second colour output of a
//             dual-source blend (ONE, INV_SRC1_COLOR): each channel
//             composites source-over with its own alpha
//   7 ycbcr   a planar Y'CbCr image (render/scene.mlir scene_ycbcr_new:
//             decoded JPEG and video pictures, spec §41.4) converted and
//             scaled on the GPU: three R8 textures; a 4 x 4 grid of taps
//             over each destination pixel's footprint in the source
//             (from the screen-space derivatives) averages each tap's
//             nearest luma sample with the chroma interpolated
//             bilinearly at that sample's centre (the centred
//             triangle-filter upsampling of media/yuv.mlir): the area
//             average media/scale.mlir's scale_area takes of the picture
//             converted at its own size (exact at 1:1 and 1:2), then the
//             BT.601 matrix of the image's
//             range (full: JFIF / T.871; studio: Y' 16..235, C 16..240)
//             gives R'G'B', clamped and sRGB-decoded like image texels,
//             at the command's opacity like pipeline 4
//   8 path    a path's coverage in one 64-pixel tile: the backdrop plus,
//             for each of the tile's stored edge segments
//             (render/tilebin.mlir, fetched from the R32G32B32A32_FLOAT
//             segment texture, view 18), the exact area it covers to its
//             right within the pixel times its height across the pixel's
//             row (Vello's fine rasteriser: the CPU's font-rs sums; a
//             segment with no height in the row is skipped, as font-rs
//             skips binary32-flat segments, and one under 1e-4 pixel wide
//             in the row counts as vertical);
//             non-zero or even-odd, times the colour
//   9 pathimg the same coverage times an image paint sampled through the
//             path's inverse affine map (per-vertex texture coordinates),
//             its texels decoded as pipeline 4 decodes them (a texture
//             the GPU drew: a.w = rule + 2, decoded as they are)
//   10 layer  an effect group's layer read through its sRGB view (linear
//             premultiplied) at the group's opacity
//   11 blur   one 1-D box pass of radius r (the mean of 2 r + 1 taps); the
//             first pass converts the linear layer to the CPU renderer's
//             encoded premultiplied texels, so the blur filters what
//             boxblur_argb filters; blending off (blend object 17)
//   12 alpha  a drop shadow: the colour at a blurred layer's alpha
// Colour (render/canvas.mlir's policy): pixels are sRGB-encoded and
// blending happens in linear light.  The target is drawn through an sRGB
// view (VIRGL_FORMAT_B8G8R8X8_SRGB), so the GPU decodes the destination,
// blends and re-encodes; vertex colours are the CPU renderer's source
// values, the unpremultiplied code decoded through @SRGB_DEC_T times
// alpha; the image shader filters the encoded premultiplied texels, then
// unpremultiplies and decodes them (the sRGB curve of IEC 61966-2-1 5.2).
// A texture the GPU drew (an effect layer, a scene surface's buffer)
// holds another representation: an sRGB attachment stores the blended
// linear premultiplied value encoded per channel, enc(c a) where the CPU
// stores enc(c) a (ARB_framebuffer_sRGB, Vulkan's _SRGB formats); both
// agree only at alpha 1, and unpremultiplying enc(c a) would brighten
// every translucent texel (a 25 % System Blue selection came out cyan).
// A scene surface's buffer therefore goes through the image shader with
// a.x = 1: its encoded texels filtered as the CPU filters an image's
// (exactly so where opaque), then decoded as they are.
// Coverage stays linear.  All blend premultiplied source-over (ONE,
// INV_SRC_ALPHA: Porter-Duff over in linear light, the CPU renderer's
// formula with the GPU's rounding; per channel for subpixel text).
// Every fragment shader multiplies in
// the coverage of the open shape clips (round rect, disc and triangle
// clip pushes, nested up to the scene's 8 levels): a clip entry is a
// stack of up to GPUR_CLIP_SLOTS shape slots in the fragment-shader
// constants (layout/virgl.mlir), set per draw; the shader evaluates each
// active slot's anti-aliased coverage (a uniform branch skips the rest)
// and multiplies them, as the CPU renderer multiplies nested clip masks
// (render/canvas.mlir canvas_clip_shape); rect clips and the clips'
// bounds are the scissor.  Text
// selections are filled from text_layout_select_rects before the glyphs.  They are
// created and linked (VIRGL_CCMD_LINK_SHADER) once by gpur_new together
// with the blend, rasterizer (scissor on), depth/stencil and vertex
// layout objects and two samplers; a frame only binds them.
//
// Paths (render/path.mlir): the frame bins the path commands it draws
// into the scene's tile bins (stored edge segments, with the renderer's
// local append buffer; a second build when the first ran out of room)
// and writes the segments into the segment texture (one inline write per
// 4096-segment row); each path draws one quad per tile holding segments
// or a non-zero backdrop.
//
// Effect groups (render/scene.mlir kinds 14, 15): a group the frame draws
// gets a slot of three textures kept across frames (layer L as
// B8G8R8A8_SRGB surface and view, blur targets B1, B2 as B8G8R8A8_UNORM),
// grown in 64-texel steps.  Its content's draws go to a render pass into
// L (cleared, scene coordinates offset to the layer box by the vertex
// constants, unclipped by enclosing clips); a blur or shadow adds six
// 1-D blur passes L -> B1 -> B2 -> B1 -> B2 -> B1 -> B2; the pop
// composites into its parent pass: opacity L at its alpha (pipeline 10),
// blur B2 as an image (pipeline 4), shadow B2's alpha tinted at its offset
// (pipeline 12) then L.  Render passes run in the order their groups
// close (inner first), the target's draws last.
//
// Frames (gpur_render): the commands meeting the damage are turned into
// vertex quads (two triangles each); consecutive commands sharing a
// pipeline, texture and clip become one draw (batching).  Images and drop
// shadows are textured quads: an image's texture is created with the
// image's own pixels as its backing (no copy; the texture holds a
// reference to the image; a planar image's three planes back three R8
// textures, so no frame converts Y'CbCr on the CPU) and a shadow's
// texture is the blurred image of
// render/frame.mlir render_shadow_image (the CPU pre-processes, the GPU
// rasterises, §16.3), cached by its parameters.  Text is glyph-atlas
// quads: render/textlayout.mlir text_layout_glyphs hands every positioned
// glyph mask, in the frame's mask format (glyphrun.mlir glyph_subpixel:
// grayscale A8 or subpixel RGB), to a callback that uploads masks missing
// from the renderer's 1024 x 1024 atlas texture of that format (shelf
// packing, RESOURCE_INLINE_WRITE in the frame's stream) and emits the
// glyph's quad.  The stream then copies the stale region from the front surface
// (RESOURCE_COPY_REGION: copy-forward on the GPU), sets the framebuffer,
// viewport and constants, uploads the vertices and replays the draws once
// per damage rectangle, each scissored to the rectangle and its clip
// (dirty-region-aware: pixels outside the damage are never shaded).
//
// Frame build in parallel (@build; count, scan, fill: Blelloch, "Prefix
// Sums and Their Applications", 1990).  Count pass (serial, the walk
// above): clip pushes and pops, effect groups, texture creation and the
// glyph-atlas placements and uploads (whose order fixes the atlas
// coordinates, hence the vertices) run as before, but a quad only
// counts its six vertices, and each glyph of a text run is recorded
// {atlas place, mask size, position}.  Every drawing command whose quads
// were counted becomes a job {command, first vertex, vertex count, clip
// box, shape clip entry, render pass, texture view, glyph records}; a
// quad drawn outside a
// command (the background, an effect group's composite and blur quads,
// gpur_draw_image's quads) is a job holding the quad itself.  The first
// vertex of each job is the running total of the counts (the exclusive
// scan), so the jobs are in vertex order.  Fill pass: the vertex array
// is sized to the total once and the jobs are split into k ranges of
// about equal vertex counts (binary search over the jobs' first
// vertices); each range runs, in parallel (work.parallel_for), on a
// private copy of the renderer record in fill mode: per job it restores
// the job's state and draws the command again through the same code
// (@emit, @emit_path; a text run's glyph quads from its records, without
// walking the layout or the glyph caches again, whose locks the ranges
// would contend for; a fill range only reads the records, texture
// records and scene) or the job's quad, writing the
// vertices at the job's offset and batching draws into a draw list of
// its own.  The lists are then appended in range order through the same
// batching rule (@draw_put), which joins a range's first draw to the
// previous range's last exactly when the serial build would have
// extended it (the segmented scan of the state keys: a break wherever
// pipeline, texture, sampler, clip box, clip entry or pass changes), so
// the vertices and draws are byte-identical to one range's.  k = 1 below
// 2 x 512 jobs or when sched_parallel_width() is 1 (the single range runs
// the same code), else min(width, jobs / 512).  Cost: the count pass
// O(commands + glyphs) serial, the fill O(vertices) / k, the append
// O(draws).  Measured (test_gpu3d_build_parallel: 2400 commands, about
// 50000 vertices, 640 x 480; KVM, 4 vCPUs pinned under SCHED_RR, one
// boot, fastest of five frames): count pass 2.76 ms, fill 0.74 ms in one
// range and 0.36 ms in four (2.0x), gpur_render 4.8 ms and 4.4 ms.
// The count pass is the serial bulk of a frame: it places glyph masks in
// the atlas and uploads them, creates textures and bins paths in draw
// order, each a sequential allocation the fill must find done.  A
// parallel glyph pre-pass was built and measured (work.parallel_for over
// the text commands: each command's layout walk, glyph-atlas page lookups
// and rasterisation of misses, and an upload-ready copy of masks new to
// the frame's atlas, into per-command lists the serial walk then placed
// in draw order): the same benchmark, one pinned 4-vCPU boot each, gave
// count pass 10.4 ms against 3.57 ms serial and gpur_render 12.6 ms
// against 5.7 ms.  On a frame whose masks are cached the walk's glyph
// work is a page lookup per glyph; concurrent lookups contend on the
// shared glyph atlas pages and the per-command lists add an allocation
// and a second pass per text command, so the walk keeps the lookups
// inline (rasterisation of a miss happens there once, and later frames
// hit).
//
// Vertices travel either through two host-visible blob buffers
// (VIRTIO_GPU_F_RESOURCE_BLOB with a host-visible region: a HOST3D blob
// made by VIRGL_CCMD_PIPE_RESOURCE_CREATE + RESOURCE_CREATE_BLOB, placed
// by RESOURCE_MAP_BLOB in granules of the region the driver mapped
// write-combining, gpu_hostmem_alloc) that the CPU fills directly,
// alternating per frame, or, without blob support or room in the region,
// inline in the stream (RESOURCE_INLINE_WRITE into a buffer resource).
//
// Venus backend (gpur_new flags bit 1; render/vkrender.mlir): the same
// frame build (vertices, draws, clip entries, textures, glyph atlases,
// batching: @build) drives a Vulkan device behind virtio-gpu's Venus
// protocol instead of virgl.  The thirteen pipelines are SPIR-V entry
// points compiled at build time from guest/render/shaders/compositor.mlir
// (the fragment shaders' coverage rules and colour policy are the TGSI
// ones above; the ycbcr shader reads the pixel's footprint from the
// vertex colour's red and green, which the quad otherwise does not use,
// since the SPIR-V dialect has no derivatives).  Textures are images
// uploaded at once (vkr_texture), glyph masks and the frame's path segments
// are staged in the backend's arena for the frame's command buffer
// (vkr_atlas_write into the atlases and segment texture 18; a dropped
// frame resets the atlases as with virgl), an effect group's layer and
// blur targets are colour-attachment textures (vkr_texture_blank: L in
// B8G8R8A8_SRGB, B1 and B2 in B8G8R8A8_UNORM, one view handle each that
// is both the pass's attachment and the sampled view), targets are blob
// surfaces with an image each (gpur_surface_new -> vkr_surface_new), and
// a frame (vkr_frame) is one command buffer holding the effect groups'
// render passes in the order @order lists them, then the target's, submitted
// on the Venus queue's ring and waited for: the scanout reads its
// dma-buf outside the queue's synchronisation, so the frame must be
// complete before the compositor flips to it.
//
// Dependency tracking (§16.5): every resource the renderer uses (render
// targets, vertex buffers, textures, the atlas) records the fence of the
// last frame that used it; a virgl frame is queued with a fence
// (gpu_submit_3d_async) and not waited for (a Venus frame completes
// before gpur_render returns, its fence retired).  Before the CPU writes a
// mapped vertex buffer it waits for that buffer's fence; gpur_readback
// waits for a target's fence before copying its pixels back; a texture
// is released (view destroyed, resource unref'd, image reference
// dropped) once the scene no longer shows it and its fence has retired
// (gpu_fence_retired: a frame never blocks on a texture still in flight;
// it goes with a later frame).
//
// CPU or GPU (§2.3, §37.2): every scene is drawn alike on the GPU; the
// compositor renders a frame gpur_render fails on the CPU into the same
// surfaces' backing.
//
//   gpur_new(flags) -> renderer | null   null without a 3D-capable GPU
//       (gpu_has_3d; with bit 1, without Venus: gpu_has_venus) or when the
//       context or its objects cannot be made; flags bit 0: vertices
//       inline even when blobs are available (virgl); bit 1: the Venus
//       backend.  Prints "render: gpu renderer virgl, pipelines 13
//       prebuilt, ..." or "render: gpu renderer venus, SPIR-V pipelines
//       prebuilt, vertices in a mapped host blob"
//   gpur_free(r)
//   gpur_surface_new(r, w, h, out) -> 0 | -errno   a surface the renderer
//       draws into: a virgl render target of its context
//       (gpu_surface_create_3d) or a Venus blob surface with its image
//   gpur_upload(r, surface, x, y, w, h) -> 0 | -errno   a CPU frame's
//       rectangle from the surface's backing to the host
//       (TRANSFER_TO_HOST_3D, or into the Venus surface's mapped buffer)
//   gpur_render(r, scene, target, front|null, srects, ns, rects, n) -> 0 |
//       -errno: damage rects into target (a surface of gpur_surface_new),
//       with the stale rects copied from front first; -E2BIG for a frame
//       of more than 65536 vertices (the 4 MiB vertex buffer, virgl
//       vb_cap and Venus VKR_VERT_CAP) or showing an image larger than
//       the host's 2D texture limit (virgl caps max_texture_2d_size,
//       Vulkan maxImageDimension2D), which the compositor then draws on
//       the CPU
//   gpur_draw_image(r, target, img, x, y, w, h) -> 0 | -errno: img
//       (ARGB or planar) scaled to (x, y, w, h) over black, straight into
//       target: a fullscreen frame without scene composition
//   gpur_readback(r, surface) -> 0 | -errno   host pixels into the
//       surface's backing, after its last frame
//   gpur_forget(r, surface) -> 0 | -errno     before a surface is destroyed
//   gpur_render_image(r, scene, img, rects, n) -> 0 | -errno: the n
//       rectangles of scene into the render-target texture of ARGB image
//       img (a scene surface's buffer, render/surface.mlir; the whole
//       texture when new), drawn by the GPU as one pass of the frame build
//       and submitted before the display frame that samples it
//   gpur_image_keep(r, img)   the next frame keeps img's texture (when
//       there is one) though no command draws it: the other buffer of a
//       surface, so alternating buffers keep their textures
//   gpur_stats(r, out[7])   {frames, draw calls, tracked resources, blob
//       vertices 1 / inline 0, context id, the last frame build's count
//       pass ns, its fill pass ns}
//   gpur_fill_ranges(k) -> previous   every frame build's fill in k
//       ranges (0: adaptive, the default); the shell's `gpu fill`
// A frame costs O(commands meeting the damage + glyphs + vertices +
// passes + target draws x damage rectangles) CPU time (the vertices and
// glyph quads split over the fill ranges; the draws sorted by pass, so
// each pass replays only its own) plus one submission; textures and glyph masks are uploaded once while
// shown.  One task uses a renderer at a time.
module {
  // TGSI texts (NUL-terminated; virgl_shader copies the pieces of one
  // shader back to back, @shader_text names them): the vertex shader
  // whole; a fragment shader is @tgsi_fs_in, its extra outputs (the
  // dual-source colour of lcd, else @tgsi_none), @tgsi_fs_consts, its own
  // declarations (@tgsi_<name>_decl: samplers and immediates), the clip
  // prologue @tgsi_clip shared by all thirteen (instructions 0 .. 146:
  // the coverage of the active clip slots into TEMP[7].x) and its body
  // @tgsi_<name> (instructions from 147 on).
  llvm.mlir.global internal constant @tgsi_vs("VERT\0ADCL IN[0]\0ADCL IN[1]\0ADCL IN[2]\0ADCL IN[3]\0ADCL OUT[0], POSITION\0ADCL OUT[1], GENERIC[0]\0ADCL OUT[2], GENERIC[1]\0ADCL OUT[3], GENERIC[2]\0ADCL OUT[4], GENERIC[3]\0ADCL CONST[0]\0ADCL TEMP[0]\0AIMM[0] FLT32 {    0.0000,     1.0000,     0.0000,     0.0000}\0A  0: MAD TEMP[0].xy, IN[0].xyyy, CONST[0].xyyy, CONST[0].zwww\0A  1: MOV TEMP[0].zw, IMM[0].xxxy\0A  2: MOV OUT[0], TEMP[0]\0A  3: MOV OUT[1], IN[0]\0A  4: MOV OUT[2], IN[1]\0A  5: MOV OUT[3], IN[2]\0A  6: MOV OUT[4], IN[3]\0A  7: END\0A\00")
  llvm.mlir.global internal constant @tgsi_fs_in("FRAG\0ADCL IN[0], GENERIC[0], PERSPECTIVE\0ADCL IN[1], GENERIC[1], PERSPECTIVE\0ADCL IN[2], GENERIC[2], PERSPECTIVE\0ADCL IN[3], GENERIC[3], PERSPECTIVE\0ADCL OUT[0], COLOR\0A\00")
  llvm.mlir.global internal constant @tgsi_fs_consts("DCL CONST[0..39]\0ADCL TEMP[0..11]\0AIMM[0] FLT32 {    0.5000,     1.0000,     0.0000,     0.0000}\0AIMM[1] FLT32 {    0.000001,   0.9478673,  0.0521327,  2.4000}\0AIMM[2] FLT32 {    0.0773994,  0.04045,    0.0000,     0.0000}\0A\00")
  llvm.mlir.global internal constant @tgsi_clip("  0: MOV TEMP[7].x, IMM[0].yyyy\0A  1: MOV TEMP[5].xy, IN[0].xyyy\0A  2: MOV TEMP[5].z, IMM[0].yyyy\0A  3: IF CONST[1].wwww :20\0A  4: MAX TEMP[6].xy, IN[0].xyyy, CONST[0].xyyy\0A  5: MIN TEMP[6].xy, TEMP[6].xyyy, CONST[0].zwww\0A  6: ADD TEMP[6].xy, IN[0].xyyy, -TEMP[6].xyyy\0A  7: DP2 TEMP[6].x, TEMP[6].xyyy, TEMP[6].xyyy\0A  8: SQRT TEMP[6].x, TEMP[6].xxxx\0A  9: ADD_SAT TEMP[6].x, CONST[1].xxxx, -TEMP[6].xxxx\0A 10: LRP TEMP[6].x, CONST[1].yyyy, TEMP[6].xxxx, IMM[0].yyyy\0A 11: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 12: DP3 TEMP[6].x, TEMP[5].xyzz, CONST[2].xyzz\0A 13: DP3 TEMP[6].y, TEMP[5].xyzz, CONST[3].xyzz\0A 14: DP3 TEMP[6].z, TEMP[5].xyzz, CONST[4].xyzz\0A 15: ADD_SAT TEMP[6].xyz, TEMP[6].xyzz, IMM[0].xxxx\0A 16: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].yyyy\0A 17: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].zzzz\0A 18: LRP TEMP[6].x, CONST[1].zzzz, TEMP[6].xxxx, IMM[0].yyyy\0A 19: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 20: ENDIF\0A 21: IF CONST[6].wwww :38\0A 22: MAX TEMP[6].xy, IN[0].xyyy, CONST[5].xyyy\0A 23: MIN TEMP[6].xy, TEMP[6].xyyy, CONST[5].zwww\0A 24: ADD TEMP[6].xy, IN[0].xyyy, -TEMP[6].xyyy\0A 25: DP2 TEMP[6].x, TEMP[6].xyyy, TEMP[6].xyyy\0A 26: SQRT TEMP[6].x, TEMP[6].xxxx\0A 27: ADD_SAT TEMP[6].x, CONST[6].xxxx, -TEMP[6].xxxx\0A 28: LRP TEMP[6].x, CONST[6].yyyy, TEMP[6].xxxx, IMM[0].yyyy\0A 29: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 30: DP3 TEMP[6].x, TEMP[5].xyzz, CONST[7].xyzz\0A 31: DP3 TEMP[6].y, TEMP[5].xyzz, CONST[8].xyzz\0A 32: DP3 TEMP[6].z, TEMP[5].xyzz, CONST[9].xyzz\0A 33: ADD_SAT TEMP[6].xyz, TEMP[6].xyzz, IMM[0].xxxx\0A 34: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].yyyy\0A 35: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].zzzz\0A 36: LRP TEMP[6].x, CONST[6].zzzz, TEMP[6].xxxx, IMM[0].yyyy\0A 37: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 38: ENDIF\0A 39: IF CONST[11].wwww :56\0A 40: MAX TEMP[6].xy, IN[0].xyyy, CONST[10].xyyy\0A 41: MIN TEMP[6].xy, TEMP[6].xyyy, CONST[10].zwww\0A 42: ADD TEMP[6].xy, IN[0].xyyy, -TEMP[6].xyyy\0A 43: DP2 TEMP[6].x, TEMP[6].xyyy, TEMP[6].xyyy\0A 44: SQRT TEMP[6].x, TEMP[6].xxxx\0A 45: ADD_SAT TEMP[6].x, CONST[11].xxxx, -TEMP[6].xxxx\0A 46: LRP TEMP[6].x, CONST[11].yyyy, TEMP[6].xxxx, IMM[0].yyyy\0A 47: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 48: DP3 TEMP[6].x, TEMP[5].xyzz, CONST[12].xyzz\0A 49: DP3 TEMP[6].y, TEMP[5].xyzz, CONST[13].xyzz\0A 50: DP3 TEMP[6].z, TEMP[5].xyzz, CONST[14].xyzz\0A 51: ADD_SAT TEMP[6].xyz, TEMP[6].xyzz, IMM[0].xxxx\0A 52: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].yyyy\0A 53: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].zzzz\0A 54: LRP TEMP[6].x, CONST[11].zzzz, TEMP[6].xxxx, IMM[0].yyyy\0A 55: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 56: ENDIF\0A 57: IF CONST[16].wwww :74\0A 58: MAX TEMP[6].xy, IN[0].xyyy, CONST[15].xyyy\0A 59: MIN TEMP[6].xy, TEMP[6].xyyy, CONST[15].zwww\0A 60: ADD TEMP[6].xy, IN[0].xyyy, -TEMP[6].xyyy\0A 61: DP2 TEMP[6].x, TEMP[6].xyyy, TEMP[6].xyyy\0A 62: SQRT TEMP[6].x, TEMP[6].xxxx\0A 63: ADD_SAT TEMP[6].x, CONST[16].xxxx, -TEMP[6].xxxx\0A 64: LRP TEMP[6].x, CONST[16].yyyy, TEMP[6].xxxx, IMM[0].yyyy\0A 65: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 66: DP3 TEMP[6].x, TEMP[5].xyzz, CONST[17].xyzz\0A 67: DP3 TEMP[6].y, TEMP[5].xyzz, CONST[18].xyzz\0A 68: DP3 TEMP[6].z, TEMP[5].xyzz, CONST[19].xyzz\0A 69: ADD_SAT TEMP[6].xyz, TEMP[6].xyzz, IMM[0].xxxx\0A 70: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].yyyy\0A 71: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].zzzz\0A 72: LRP TEMP[6].x, CONST[16].zzzz, TEMP[6].xxxx, IMM[0].yyyy\0A 73: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 74: ENDIF\0A 75: IF CONST[21].wwww :92\0A 76: MAX TEMP[6].xy, IN[0].xyyy, CONST[20].xyyy\0A 77: MIN TEMP[6].xy, TEMP[6].xyyy, CONST[20].zwww\0A 78: ADD TEMP[6].xy, IN[0].xyyy, -TEMP[6].xyyy\0A 79: DP2 TEMP[6].x, TEMP[6].xyyy, TEMP[6].xyyy\0A 80: SQRT TEMP[6].x, TEMP[6].xxxx\0A 81: ADD_SAT TEMP[6].x, CONST[21].xxxx, -TEMP[6].xxxx\0A 82: LRP TEMP[6].x, CONST[21].yyyy, TEMP[6].xxxx, IMM[0].yyyy\0A 83: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 84: DP3 TEMP[6].x, TEMP[5].xyzz, CONST[22].xyzz\0A 85: DP3 TEMP[6].y, TEMP[5].xyzz, CONST[23].xyzz\0A 86: DP3 TEMP[6].z, TEMP[5].xyzz, CONST[24].xyzz\0A 87: ADD_SAT TEMP[6].xyz, TEMP[6].xyzz, IMM[0].xxxx\0A 88: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].yyyy\0A 89: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].zzzz\0A 90: LRP TEMP[6].x, CONST[21].zzzz, TEMP[6].xxxx, IMM[0].yyyy\0A 91: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A 92: ENDIF\0A 93: IF CONST[26].wwww :110\0A 94: MAX TEMP[6].xy, IN[0].xyyy, CONST[25].xyyy\0A 95: MIN TEMP[6].xy, TEMP[6].xyyy, CONST[25].zwww\0A 96: ADD TEMP[6].xy, IN[0].xyyy, -TEMP[6].xyyy\0A 97: DP2 TEMP[6].x, TEMP[6].xyyy, TEMP[6].xyyy\0A 98: SQRT TEMP[6].x, TEMP[6].xxxx\0A 99: ADD_SAT TEMP[6].x, CONST[26].xxxx, -TEMP[6].xxxx\0A100: LRP TEMP[6].x, CONST[26].yyyy, TEMP[6].xxxx, IMM[0].yyyy\0A101: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A102: DP3 TEMP[6].x, TEMP[5].xyzz, CONST[27].xyzz\0A103: DP3 TEMP[6].y, TEMP[5].xyzz, CONST[28].xyzz\0A104: DP3 TEMP[6].z, TEMP[5].xyzz, CONST[29].xyzz\0A105: ADD_SAT TEMP[6].xyz, TEMP[6].xyzz, IMM[0].xxxx\0A106: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].yyyy\0A107: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].zzzz\0A108: LRP TEMP[6].x, CONST[26].zzzz, TEMP[6].xxxx, IMM[0].yyyy\0A109: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A110: ENDIF\0A111: IF CONST[31].wwww :128\0A112: MAX TEMP[6].xy, IN[0].xyyy, CONST[30].xyyy\0A113: MIN TEMP[6].xy, TEMP[6].xyyy, CONST[30].zwww\0A114: ADD TEMP[6].xy, IN[0].xyyy, -TEMP[6].xyyy\0A115: DP2 TEMP[6].x, TEMP[6].xyyy, TEMP[6].xyyy\0A116: SQRT TEMP[6].x, TEMP[6].xxxx\0A117: ADD_SAT TEMP[6].x, CONST[31].xxxx, -TEMP[6].xxxx\0A118: LRP TEMP[6].x, CONST[31].yyyy, TEMP[6].xxxx, IMM[0].yyyy\0A119: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A120: DP3 TEMP[6].x, TEMP[5].xyzz, CONST[32].xyzz\0A121: DP3 TEMP[6].y, TEMP[5].xyzz, CONST[33].xyzz\0A122: DP3 TEMP[6].z, TEMP[5].xyzz, CONST[34].xyzz\0A123: ADD_SAT TEMP[6].xyz, TEMP[6].xyzz, IMM[0].xxxx\0A124: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].yyyy\0A125: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].zzzz\0A126: LRP TEMP[6].x, CONST[31].zzzz, TEMP[6].xxxx, IMM[0].yyyy\0A127: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A128: ENDIF\0A129: IF CONST[36].wwww :146\0A130: MAX TEMP[6].xy, IN[0].xyyy, CONST[35].xyyy\0A131: MIN TEMP[6].xy, TEMP[6].xyyy, CONST[35].zwww\0A132: ADD TEMP[6].xy, IN[0].xyyy, -TEMP[6].xyyy\0A133: DP2 TEMP[6].x, TEMP[6].xyyy, TEMP[6].xyyy\0A134: SQRT TEMP[6].x, TEMP[6].xxxx\0A135: ADD_SAT TEMP[6].x, CONST[36].xxxx, -TEMP[6].xxxx\0A136: LRP TEMP[6].x, CONST[36].yyyy, TEMP[6].xxxx, IMM[0].yyyy\0A137: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A138: DP3 TEMP[6].x, TEMP[5].xyzz, CONST[37].xyzz\0A139: DP3 TEMP[6].y, TEMP[5].xyzz, CONST[38].xyzz\0A140: DP3 TEMP[6].z, TEMP[5].xyzz, CONST[39].xyzz\0A141: ADD_SAT TEMP[6].xyz, TEMP[6].xyzz, IMM[0].xxxx\0A142: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].yyyy\0A143: MIN TEMP[6].x, TEMP[6].xxxx, TEMP[6].zzzz\0A144: LRP TEMP[6].x, CONST[36].zzzz, TEMP[6].xxxx, IMM[0].yyyy\0A145: MUL TEMP[7].x, TEMP[7].xxxx, TEMP[6].xxxx\0A146: ENDIF\0A\00")
  llvm.mlir.global internal constant @tgsi_none("\00")
  llvm.mlir.global internal constant @tgsi_lcd_out("DCL OUT[1], COLOR[1]\0A\00")
  llvm.mlir.global internal constant @tgsi_solid("147: MUL OUT[0], IN[1], TEMP[7].xxxx\0A148: END\0A\00")
  llvm.mlir.global internal constant @tgsi_sdf("147: MAX TEMP[0].xy, IN[0].xyyy, IN[2].xyyy\0A148: MIN TEMP[0].xy, TEMP[0].xyyy, IN[2].zwww\0A149: ADD TEMP[0].xy, IN[0].xyyy, -TEMP[0].xyyy\0A150: DP2 TEMP[0].x, TEMP[0].xyyy, TEMP[0].xyyy\0A151: SQRT TEMP[0].x, TEMP[0].xxxx\0A152: ADD_SAT TEMP[0].x, IN[3].xxxx, -TEMP[0].xxxx\0A153: MUL TEMP[0].x, TEMP[0].xxxx, TEMP[7].xxxx\0A154: MUL OUT[0], IN[1], TEMP[0].xxxx\0A155: END\0A\00")
  llvm.mlir.global internal constant @tgsi_tri("147: MAD TEMP[0].x, IN[0].xxxx, IN[2].xxxx, IN[2].zzzz\0A148: MAD TEMP[0].x, IN[0].yyyy, IN[2].yyyy, TEMP[0].xxxx\0A149: MAD TEMP[0].y, IN[0].xxxx, IN[2].wwww, IN[3].yyyy\0A150: MAD TEMP[0].y, IN[0].yyyy, IN[3].xxxx, TEMP[0].yyyy\0A151: MAD TEMP[0].z, IN[0].xxxx, IN[3].zzzz, IN[0].zzzz\0A152: MAD TEMP[0].z, IN[0].yyyy, IN[3].wwww, TEMP[0].zzzz\0A153: ADD_SAT TEMP[0].xyz, TEMP[0].xyzz, IMM[0].xxxx\0A154: MIN TEMP[0].x, TEMP[0].xxxx, TEMP[0].yyyy\0A155: MIN TEMP[0].x, TEMP[0].xxxx, TEMP[0].zzzz\0A156: MUL TEMP[0].x, TEMP[0].xxxx, TEMP[7].xxxx\0A157: MUL OUT[0], IN[1], TEMP[0].xxxx\0A158: END\0A\00")
  llvm.mlir.global internal constant @tgsi_line("147: ADD TEMP[0].xy, IN[0].xyyy, -IN[2].xyyy\0A148: DP2 TEMP[0].x, TEMP[0].xyyy, IN[2].zwww\0A149: ADD_SAT TEMP[0].x, IMM[0].yyyy, -|TEMP[0].xxxx|\0A150: MUL TEMP[0].x, TEMP[0].xxxx, TEMP[7].xxxx\0A151: MUL OUT[0], IN[1], TEMP[0].xxxx\0A152: END\0A\00")
  llvm.mlir.global internal constant @tgsi_image_decl("DCL SAMP[0]\0ADCL SVIEW[0], 2D, FLOAT\0A\00")
  llvm.mlir.global internal constant @tgsi_image("147: TEX TEMP[0], IN[0].zwww, SAMP[0], 2D\0A148: MAX TEMP[1].x, TEMP[0].wwww, IMM[1].xxxx\0A149: LRP TEMP[1].x, IN[2].xxxx, IMM[0].yyyy, TEMP[1].xxxx\0A150: RCP TEMP[1].x, TEMP[1].xxxx\0A151: MUL TEMP[1].xyz, TEMP[0].xyzz, TEMP[1].xxxx\0A152: MIN TEMP[1].xyz, TEMP[1].xyzz, IMM[0].yyyy\0A153: MAD TEMP[2].xyz, TEMP[1].xyzz, IMM[1].yyyy, IMM[1].zzzz\0A154: POW TEMP[3].x, TEMP[2].xxxx, IMM[1].wwww\0A155: POW TEMP[3].y, TEMP[2].yyyy, IMM[1].wwww\0A156: POW TEMP[3].z, TEMP[2].zzzz, IMM[1].wwww\0A157: MUL TEMP[2].xyz, TEMP[1].xyzz, IMM[2].xxxx\0A158: SLT TEMP[4].xyz, IMM[2].yyyy, TEMP[1].xyzz\0A159: LRP TEMP[3].xyz, TEMP[4].xyzz, TEMP[3].xyzz, TEMP[2].xyzz\0A160: MUL TEMP[6].x, TEMP[7].xxxx, IN[1].wwww\0A161: MUL TEMP[3].w, TEMP[0].wwww, TEMP[6].xxxx\0A162: LRP TEMP[6].y, IN[2].xxxx, TEMP[6].xxxx, TEMP[3].wwww\0A163: MUL OUT[0].xyz, TEMP[3].xyzz, TEMP[6].yyyy\0A164: MOV OUT[0].w, TEMP[3].wwww\0A165: END\0A\00")
  llvm.mlir.global internal constant @tgsi_mask_decl("DCL SAMP[0]\0ADCL SVIEW[0], 2D, FLOAT\0A\00")
  llvm.mlir.global internal constant @tgsi_mask("147: TEX TEMP[0], IN[0].zwww, SAMP[0], 2D\0A148: MUL TEMP[0].x, TEMP[0].xxxx, TEMP[7].xxxx\0A149: MUL OUT[0], IN[1], TEMP[0].xxxx\0A150: END\0A\00")
  llvm.mlir.global internal constant @tgsi_lcd_decl("DCL SAMP[0]\0ADCL SVIEW[0], 2D, FLOAT\0A\00")
  llvm.mlir.global internal constant @tgsi_lcd("147: TEX TEMP[0], IN[0].zwww, SAMP[0], 2D\0A148: MUL TEMP[0].xyz, TEMP[0].xyzz, TEMP[7].xxxx\0A149: MUL OUT[0].xyz, IN[1].xyzz, TEMP[0].xyzz\0A150: MOV OUT[0].w, IN[1].wwww\0A151: MUL OUT[1].xyz, IN[1].wwww, TEMP[0].xyzz\0A152: MOV OUT[1].w, IN[1].wwww\0A153: END\0A\00")
  llvm.mlir.global internal constant @tgsi_ycbcr_decl("DCL SAMP[0]\0ADCL SVIEW[0], 2D, FLOAT\0ADCL SAMP[1]\0ADCL SVIEW[1], 2D, FLOAT\0ADCL SAMP[2]\0ADCL SVIEW[2], 2D, FLOAT\0AIMM[3] FLT32 {   -0.3750,    -0.1250,     0.1250,     0.3750}\0AIMM[4] FLT32 {    1.4020,    -0.344136,  -0.714136,   1.7720}\0AIMM[5] FLT32 {    0.0625,     0.5019608,  0.0000,     0.0000}\0A\00")
  llvm.mlir.global internal constant @tgsi_ycbcr("147: MUL TEMP[7].x, TEMP[7].xxxx, IN[1].wwww\0A148: MOV TEMP[0].xyz, IMM[0].zzzz\0A149: DDX TEMP[3].x, IN[0].zzzz\0A150: DDY TEMP[3].y, IN[0].wwww\0A151: MOV TEMP[3].xy, |TEMP[3].xyyy|\0A152: MAD TEMP[1].xy, IMM[3].xxxx, TEMP[3].xyyy, IN[0].zwww\0A153: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A154: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A155: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A156: FLR TEMP[1].xy, TEMP[1].xyyy\0A157: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A158: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A159: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A160: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A161: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A162: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A163: MAD TEMP[1].xy, IMM[3].xyyy, TEMP[3].xyyy, IN[0].zwww\0A164: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A165: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A166: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A167: FLR TEMP[1].xy, TEMP[1].xyyy\0A168: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A169: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A170: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A171: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A172: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A173: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A174: MAD TEMP[1].xy, IMM[3].xzzz, TEMP[3].xyyy, IN[0].zwww\0A175: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A176: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A177: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A178: FLR TEMP[1].xy, TEMP[1].xyyy\0A179: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A180: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A181: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A182: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A183: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A184: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A185: MAD TEMP[1].xy, IMM[3].xwww, TEMP[3].xyyy, IN[0].zwww\0A186: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A187: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A188: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A189: FLR TEMP[1].xy, TEMP[1].xyyy\0A190: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A191: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A192: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A193: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A194: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A195: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A196: MAD TEMP[1].xy, IMM[3].yxxx, TEMP[3].xyyy, IN[0].zwww\0A197: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A198: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A199: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A200: FLR TEMP[1].xy, TEMP[1].xyyy\0A201: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A202: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A203: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A204: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A205: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A206: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A207: MAD TEMP[1].xy, IMM[3].yyyy, TEMP[3].xyyy, IN[0].zwww\0A208: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A209: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A210: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A211: FLR TEMP[1].xy, TEMP[1].xyyy\0A212: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A213: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A214: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A215: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A216: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A217: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A218: MAD TEMP[1].xy, IMM[3].yzzz, TEMP[3].xyyy, IN[0].zwww\0A219: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A220: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A221: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A222: FLR TEMP[1].xy, TEMP[1].xyyy\0A223: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A224: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A225: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A226: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A227: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A228: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A229: MAD TEMP[1].xy, IMM[3].ywww, TEMP[3].xyyy, IN[0].zwww\0A230: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A231: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A232: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A233: FLR TEMP[1].xy, TEMP[1].xyyy\0A234: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A235: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A236: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A237: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A238: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A239: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A240: MAD TEMP[1].xy, IMM[3].zxxx, TEMP[3].xyyy, IN[0].zwww\0A241: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A242: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A243: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A244: FLR TEMP[1].xy, TEMP[1].xyyy\0A245: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A246: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A247: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A248: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A249: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A250: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A251: MAD TEMP[1].xy, IMM[3].zyyy, TEMP[3].xyyy, IN[0].zwww\0A252: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A253: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A254: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A255: FLR TEMP[1].xy, TEMP[1].xyyy\0A256: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A257: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A258: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A259: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A260: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A261: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A262: MAD TEMP[1].xy, IMM[3].zzzz, TEMP[3].xyyy, IN[0].zwww\0A263: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A264: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A265: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A266: FLR TEMP[1].xy, TEMP[1].xyyy\0A267: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A268: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A269: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A270: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A271: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A272: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A273: MAD TEMP[1].xy, IMM[3].zwww, TEMP[3].xyyy, IN[0].zwww\0A274: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A275: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A276: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A277: FLR TEMP[1].xy, TEMP[1].xyyy\0A278: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A279: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A280: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A281: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A282: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A283: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A284: MAD TEMP[1].xy, IMM[3].wxxx, TEMP[3].xyyy, IN[0].zwww\0A285: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A286: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A287: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A288: FLR TEMP[1].xy, TEMP[1].xyyy\0A289: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A290: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A291: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A292: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A293: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A294: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A295: MAD TEMP[1].xy, IMM[3].wyyy, TEMP[3].xyyy, IN[0].zwww\0A296: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A297: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A298: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A299: FLR TEMP[1].xy, TEMP[1].xyyy\0A300: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A301: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A302: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A303: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A304: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A305: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A306: MAD TEMP[1].xy, IMM[3].wzzz, TEMP[3].xyyy, IN[0].zwww\0A307: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A308: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A309: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A310: FLR TEMP[1].xy, TEMP[1].xyyy\0A311: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A312: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A313: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A314: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A315: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A316: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A317: MAD TEMP[1].xy, IMM[3].wwww, TEMP[3].xyyy, IN[0].zwww\0A318: TEX TEMP[2], TEMP[1].xyyy, SAMP[0], 2D\0A319: ADD TEMP[0].x, TEMP[0].xxxx, TEMP[2].xxxx\0A320: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].xyyy\0A321: FLR TEMP[1].xy, TEMP[1].xyyy\0A322: ADD TEMP[1].xy, TEMP[1].xyyy, IMM[0].xxxx\0A323: MUL TEMP[1].xy, TEMP[1].xyyy, IN[2].zwww\0A324: TEX TEMP[2], TEMP[1].xyyy, SAMP[1], 2D\0A325: ADD TEMP[0].y, TEMP[0].yyyy, TEMP[2].xxxx\0A326: TEX TEMP[2], TEMP[1].xyyy, SAMP[2], 2D\0A327: ADD TEMP[0].z, TEMP[0].zzzz, TEMP[2].xxxx\0A328: MUL TEMP[0].xyz, TEMP[0].xyzz, IMM[5].xxxx\0A329: ADD TEMP[0].x, TEMP[0].xxxx, -IN[3].xxxx\0A330: MUL TEMP[0].x, TEMP[0].xxxx, IN[3].yyyy\0A331: ADD TEMP[0].yz, TEMP[0].yyzz, -IMM[5].yyyy\0A332: MUL TEMP[0].yz, TEMP[0].yyzz, IN[3].zzzz\0A333: MAD TEMP[1].x, TEMP[0].zzzz, IMM[4].xxxx, TEMP[0].xxxx\0A334: MAD TEMP[2].x, TEMP[0].yyyy, IMM[4].yyyy, TEMP[0].xxxx\0A335: MAD TEMP[1].y, TEMP[0].zzzz, IMM[4].zzzz, TEMP[2].xxxx\0A336: MAD TEMP[1].z, TEMP[0].yyyy, IMM[4].wwww, TEMP[0].xxxx\0A337: MOV_SAT TEMP[1].xyz, TEMP[1].xyzz\0A338: MAD TEMP[2].xyz, TEMP[1].xyzz, IMM[1].yyyy, IMM[1].zzzz\0A339: POW TEMP[3].x, TEMP[2].xxxx, IMM[1].wwww\0A340: POW TEMP[3].y, TEMP[2].yyyy, IMM[1].wwww\0A341: POW TEMP[3].z, TEMP[2].zzzz, IMM[1].wwww\0A342: MUL TEMP[2].xyz, TEMP[1].xyzz, IMM[2].xxxx\0A343: SLT TEMP[4].xyz, IMM[2].yyyy, TEMP[1].xyzz\0A344: LRP TEMP[3].xyz, TEMP[4].xyzz, TEMP[3].xyzz, TEMP[2].xyzz\0A345: MUL OUT[0].xyz, TEMP[3].xyzz, TEMP[7].xxxx\0A346: MOV OUT[0].w, TEMP[7].xxxx\0A347: END\0A\00")
  llvm.mlir.global internal constant @tgsi_path_decl("DCL SAMP[0]\0ADCL SVIEW[0], 2D, FLOAT\0ADCL SAMP[1]\0ADCL SVIEW[1], 2D, FLOAT\0AIMM[3] FLT32 {  4096.0000,     0.000244140625,  0.000001,   2.0000}\0AIMM[4] FLT32 {    0.0001,     0.0000,     0.0000,     0.0000}\0A\00")
  llvm.mlir.global internal constant @tgsi_path("147: ADD TEMP[8].xy, IN[0].xyyy, -IMM[0].xxxx\0A148: ADD TEMP[8].xy, TEMP[8].xyyy, -IN[3].xyyy\0A149: ADD TEMP[9].xyz, IN[2].zxyy, IMM[0].xxxx\0A150: FLR TEMP[9].xyz, TEMP[9].xyzz\0A151: ADD TEMP[9].z, TEMP[9].yyyy, TEMP[9].zzzz\0A152: BGNLOOP :197\0A153: SGE TEMP[10].x, TEMP[9].yyyy, TEMP[9].zzzz\0A154: IF TEMP[10].xxxx :156\0A155: BRK\0A156: ENDIF\0A157: MUL TEMP[10].y, TEMP[9].yyyy, IMM[3].yyyy\0A158: FLR TEMP[10].y, TEMP[10].yyyy\0A159: MAD TEMP[10].x, -TEMP[10].yyyy, IMM[3].xxxx, TEMP[9].yyyy\0A160: ADD TEMP[10].xy, TEMP[10].xyyy, IMM[0].xxxx\0A161: MUL TEMP[10].x, TEMP[10].xxxx, IN[3].zzzz\0A162: MUL TEMP[10].y, TEMP[10].yyyy, IN[3].wwww\0A163: TEX TEMP[11], TEMP[10].xyyy, SAMP[1], 2D\0A164: ADD TEMP[0].xy, TEMP[11].zwww, -TEMP[11].xyyy\0A165: ADD TEMP[0].zw, TEMP[11].xxxy, -TEMP[8].xxxy\0A166: MOV_SAT TEMP[1].x, TEMP[0].wwww\0A167: ADD_SAT TEMP[1].y, TEMP[0].wwww, TEMP[0].yyyy\0A168: ADD TEMP[1].z, TEMP[1].yyyy, -TEMP[1].xxxx\0A169: IF TEMP[1].zzzz :194\0A170: RCP TEMP[1].w, TEMP[0].yyyy\0A171: ADD TEMP[2].xy, TEMP[1].xyyy, -TEMP[0].wwww\0A172: MUL TEMP[2].xy, TEMP[2].xyyy, TEMP[1].wwww\0A173: MAD TEMP[2].xy, TEMP[2].xyyy, TEMP[0].xxxx, TEMP[0].zzzz\0A174: MIN TEMP[3].x, TEMP[2].xxxx, TEMP[2].yyyy\0A175: MAX TEMP[3].y, TEMP[2].xxxx, TEMP[2].yyyy\0A176: MIN TEMP[3].x, TEMP[3].xxxx, IMM[0].yyyy\0A177: ADD TEMP[3].x, TEMP[3].xxxx, -IMM[3].zzzz\0A178: MIN TEMP[4].x, TEMP[3].yyyy, IMM[0].yyyy\0A179: MAX TEMP[4].y, TEMP[4].xxxx, IMM[0].zzzz\0A180: MAX TEMP[4].z, TEMP[3].xxxx, IMM[0].zzzz\0A181: MUL TEMP[5].x, TEMP[4].zzzz, TEMP[4].zzzz\0A182: MAD TEMP[5].x, -TEMP[4].yyyy, TEMP[4].yyyy, TEMP[5].xxxx\0A183: MAD TEMP[5].x, TEMP[5].xxxx, IMM[0].xxxx, TEMP[4].xxxx\0A184: ADD TEMP[5].x, TEMP[5].xxxx, -TEMP[3].xxxx\0A185: ADD TEMP[5].y, TEMP[3].yyyy, -TEMP[3].xxxx\0A186: MAX TEMP[5].z, TEMP[5].yyyy, IMM[3].zzzz\0A187: RCP TEMP[5].z, TEMP[5].zzzz\0A188: MUL TEMP[5].x, TEMP[5].xxxx, TEMP[5].zzzz\0A189: ADD TEMP[4].w, TEMP[2].xxxx, TEMP[2].yyyy\0A190: MAD_SAT TEMP[4].w, TEMP[4].wwww, -IMM[0].xxxx, IMM[0].yyyy\0A191: SLT TEMP[5].w, TEMP[5].yyyy, IMM[4].xxxx\0A192: LRP TEMP[5].x, TEMP[5].wwww, TEMP[4].wwww, TEMP[5].xxxx\0A193: MAD TEMP[9].x, TEMP[5].xxxx, TEMP[1].zzzz, TEMP[9].xxxx\0A194: ENDIF\0A195: ADD TEMP[9].y, TEMP[9].yyyy, IMM[0].yyyy\0A196: ENDLOOP :153\0A197: MOV TEMP[0].x, |TEMP[9].xxxx|\0A198: MIN TEMP[0].y, TEMP[0].xxxx, IMM[0].yyyy\0A199: MAD TEMP[0].z, TEMP[0].xxxx, IMM[0].xxxx, IMM[0].xxxx\0A200: FLR TEMP[0].z, TEMP[0].zzzz\0A201: MAD TEMP[0].z, -TEMP[0].zzzz, IMM[3].wwww, TEMP[0].xxxx\0A202: MOV TEMP[0].z, |TEMP[0].zzzz|\0A203: MIN TEMP[0].z, TEMP[0].zzzz, IMM[0].yyyy\0A204: LRP TEMP[0].x, IN[2].wwww, TEMP[0].zzzz, TEMP[0].yyyy\0A205: MUL TEMP[7].x, TEMP[0].xxxx, TEMP[7].xxxx\0A206: MUL OUT[0], IN[1], TEMP[7].xxxx\0A207: END\0A\00")
  llvm.mlir.global internal constant @tgsi_pathimg_decl("DCL SAMP[0]\0ADCL SVIEW[0], 2D, FLOAT\0ADCL SAMP[1]\0ADCL SVIEW[1], 2D, FLOAT\0AIMM[3] FLT32 {  4096.0000,     0.000244140625,  0.000001,   2.0000}\0AIMM[4] FLT32 {    0.0001,     0.0000,     0.0000,     0.0000}\0A\00")
  llvm.mlir.global internal constant @tgsi_pathimg("147: ADD TEMP[8].xy, IN[0].xyyy, -IMM[0].xxxx\0A148: ADD TEMP[8].xy, TEMP[8].xyyy, -IN[3].xyyy\0A149: ADD TEMP[9].xyz, IN[2].zxyy, IMM[0].xxxx\0A150: FLR TEMP[9].xyz, TEMP[9].xyzz\0A151: ADD TEMP[9].z, TEMP[9].yyyy, TEMP[9].zzzz\0A152: BGNLOOP :197\0A153: SGE TEMP[10].x, TEMP[9].yyyy, TEMP[9].zzzz\0A154: IF TEMP[10].xxxx :156\0A155: BRK\0A156: ENDIF\0A157: MUL TEMP[10].y, TEMP[9].yyyy, IMM[3].yyyy\0A158: FLR TEMP[10].y, TEMP[10].yyyy\0A159: MAD TEMP[10].x, -TEMP[10].yyyy, IMM[3].xxxx, TEMP[9].yyyy\0A160: ADD TEMP[10].xy, TEMP[10].xyyy, IMM[0].xxxx\0A161: MUL TEMP[10].x, TEMP[10].xxxx, IN[3].zzzz\0A162: MUL TEMP[10].y, TEMP[10].yyyy, IN[3].wwww\0A163: TEX TEMP[11], TEMP[10].xyyy, SAMP[1], 2D\0A164: ADD TEMP[0].xy, TEMP[11].zwww, -TEMP[11].xyyy\0A165: ADD TEMP[0].zw, TEMP[11].xxxy, -TEMP[8].xxxy\0A166: MOV_SAT TEMP[1].x, TEMP[0].wwww\0A167: ADD_SAT TEMP[1].y, TEMP[0].wwww, TEMP[0].yyyy\0A168: ADD TEMP[1].z, TEMP[1].yyyy, -TEMP[1].xxxx\0A169: IF TEMP[1].zzzz :194\0A170: RCP TEMP[1].w, TEMP[0].yyyy\0A171: ADD TEMP[2].xy, TEMP[1].xyyy, -TEMP[0].wwww\0A172: MUL TEMP[2].xy, TEMP[2].xyyy, TEMP[1].wwww\0A173: MAD TEMP[2].xy, TEMP[2].xyyy, TEMP[0].xxxx, TEMP[0].zzzz\0A174: MIN TEMP[3].x, TEMP[2].xxxx, TEMP[2].yyyy\0A175: MAX TEMP[3].y, TEMP[2].xxxx, TEMP[2].yyyy\0A176: MIN TEMP[3].x, TEMP[3].xxxx, IMM[0].yyyy\0A177: ADD TEMP[3].x, TEMP[3].xxxx, -IMM[3].zzzz\0A178: MIN TEMP[4].x, TEMP[3].yyyy, IMM[0].yyyy\0A179: MAX TEMP[4].y, TEMP[4].xxxx, IMM[0].zzzz\0A180: MAX TEMP[4].z, TEMP[3].xxxx, IMM[0].zzzz\0A181: MUL TEMP[5].x, TEMP[4].zzzz, TEMP[4].zzzz\0A182: MAD TEMP[5].x, -TEMP[4].yyyy, TEMP[4].yyyy, TEMP[5].xxxx\0A183: MAD TEMP[5].x, TEMP[5].xxxx, IMM[0].xxxx, TEMP[4].xxxx\0A184: ADD TEMP[5].x, TEMP[5].xxxx, -TEMP[3].xxxx\0A185: ADD TEMP[5].y, TEMP[3].yyyy, -TEMP[3].xxxx\0A186: MAX TEMP[5].z, TEMP[5].yyyy, IMM[3].zzzz\0A187: RCP TEMP[5].z, TEMP[5].zzzz\0A188: MUL TEMP[5].x, TEMP[5].xxxx, TEMP[5].zzzz\0A189: ADD TEMP[4].w, TEMP[2].xxxx, TEMP[2].yyyy\0A190: MAD_SAT TEMP[4].w, TEMP[4].wwww, -IMM[0].xxxx, IMM[0].yyyy\0A191: SLT TEMP[5].w, TEMP[5].yyyy, IMM[4].xxxx\0A192: LRP TEMP[5].x, TEMP[5].wwww, TEMP[4].wwww, TEMP[5].xxxx\0A193: MAD TEMP[9].x, TEMP[5].xxxx, TEMP[1].zzzz, TEMP[9].xxxx\0A194: ENDIF\0A195: ADD TEMP[9].y, TEMP[9].yyyy, IMM[0].yyyy\0A196: ENDLOOP :153\0A197: MOV TEMP[0].x, |TEMP[9].xxxx|\0A198: MIN TEMP[0].y, TEMP[0].xxxx, IMM[0].yyyy\0A199: MAD TEMP[0].z, TEMP[0].xxxx, IMM[0].xxxx, IMM[0].xxxx\0A200: FLR TEMP[0].z, TEMP[0].zzzz\0A201: MAD TEMP[0].z, -TEMP[0].zzzz, IMM[3].wwww, TEMP[0].xxxx\0A202: MOV TEMP[0].z, |TEMP[0].zzzz|\0A203: MIN TEMP[0].z, TEMP[0].zzzz, IMM[0].yyyy\0A204: SGE TEMP[6].x, IN[2].wwww, IMM[3].wwww\0A205: MAD TEMP[6].y, -TEMP[6].xxxx, IMM[3].wwww, IN[2].wwww\0A206: LRP TEMP[0].x, TEMP[6].yyyy, TEMP[0].zzzz, TEMP[0].yyyy\0A207: MUL TEMP[7].x, TEMP[0].xxxx, TEMP[7].xxxx\0A208: TEX TEMP[0], IN[0].zwww, SAMP[0], 2D\0A209: MAX TEMP[1].x, TEMP[0].wwww, IMM[1].xxxx\0A210: LRP TEMP[1].x, TEMP[6].xxxx, IMM[0].yyyy, TEMP[1].xxxx\0A211: RCP TEMP[1].x, TEMP[1].xxxx\0A212: MUL TEMP[1].xyz, TEMP[0].xyzz, TEMP[1].xxxx\0A213: MIN TEMP[1].xyz, TEMP[1].xyzz, IMM[0].yyyy\0A214: MAD TEMP[2].xyz, TEMP[1].xyzz, IMM[1].yyyy, IMM[1].zzzz\0A215: POW TEMP[3].x, TEMP[2].xxxx, IMM[1].wwww\0A216: POW TEMP[3].y, TEMP[2].yyyy, IMM[1].wwww\0A217: POW TEMP[3].z, TEMP[2].zzzz, IMM[1].wwww\0A218: MUL TEMP[2].xyz, TEMP[1].xyzz, IMM[2].xxxx\0A219: SLT TEMP[4].xyz, IMM[2].yyyy, TEMP[1].xyzz\0A220: LRP TEMP[3].xyz, TEMP[4].xyzz, TEMP[3].xyzz, TEMP[2].xyzz\0A221: MUL TEMP[3].w, TEMP[0].wwww, TEMP[7].xxxx\0A222: LRP TEMP[2].w, TEMP[6].xxxx, TEMP[7].xxxx, TEMP[3].wwww\0A223: MUL OUT[0].xyz, TEMP[3].xyzz, TEMP[2].wwww\0A224: MOV OUT[0].w, TEMP[3].wwww\0A225: END\0A\00")
  llvm.mlir.global internal constant @tgsi_layer_decl("DCL SAMP[0]\0ADCL SVIEW[0], 2D, FLOAT\0A\00")
  llvm.mlir.global internal constant @tgsi_layer("147: TEX TEMP[0], IN[0].zwww, SAMP[0], 2D\0A148: MUL TEMP[0], TEMP[0], IN[1].wwww\0A149: MUL OUT[0], TEMP[0], TEMP[7].xxxx\0A150: END\0A\00")
  llvm.mlir.global internal constant @tgsi_blur_decl("DCL SAMP[0]\0ADCL SVIEW[0], 2D, FLOAT\0AIMM[3] FLT32 {    0.4166667,  1.0550000,  0.0550000,  12.9200}\0AIMM[4] FLT32 {    0.0031308,  2.0000,     0.0000,     0.0000}\0A\00")
  llvm.mlir.global internal constant @tgsi_blur("147: MOV TEMP[9], IMM[0].zzzz\0A148: MOV TEMP[8].x, -IN[2].zzzz\0A149: BGNLOOP :173\0A150: SLT TEMP[10].x, IN[2].zzzz, TEMP[8].xxxx\0A151: IF TEMP[10].xxxx :153\0A152: BRK\0A153: ENDIF\0A154: MAD TEMP[10].xy, IN[2].xyyy, TEMP[8].xxxx, IN[0].zwww\0A155: TEX TEMP[0], TEMP[10].xyyy, SAMP[0], 2D\0A156: IF IN[2].wwww :169\0A157: MAX TEMP[1].w, TEMP[0].wwww, IMM[1].xxxx\0A158: RCP TEMP[1].w, TEMP[1].wwww\0A159: MUL TEMP[1].xyz, TEMP[0].xyzz, TEMP[1].wwww\0A160: MIN TEMP[1].xyz, TEMP[1].xyzz, IMM[0].yyyy\0A161: POW TEMP[2].x, TEMP[1].xxxx, IMM[3].xxxx\0A162: POW TEMP[2].y, TEMP[1].yyyy, IMM[3].xxxx\0A163: POW TEMP[2].z, TEMP[1].zzzz, IMM[3].xxxx\0A164: MAD TEMP[2].xyz, TEMP[2].xyzz, IMM[3].yyyy, -IMM[3].zzzz\0A165: MUL TEMP[3].xyz, TEMP[1].xyzz, IMM[3].wwww\0A166: SLT TEMP[4].xyz, IMM[4].xxxx, TEMP[1].xyzz\0A167: LRP TEMP[3].xyz, TEMP[4].xyzz, TEMP[2].xyzz, TEMP[3].xyzz\0A168: MUL TEMP[0].xyz, TEMP[3].xyzz, TEMP[0].wwww\0A169: ENDIF\0A170: ADD TEMP[9], TEMP[9], TEMP[0]\0A171: ADD TEMP[8].x, TEMP[8].xxxx, IMM[0].yyyy\0A172: ENDLOOP :150\0A173: MAD TEMP[8].y, IN[2].zzzz, IMM[4].yyyy, IMM[0].yyyy\0A174: RCP TEMP[8].y, TEMP[8].yyyy\0A175: MUL OUT[0], TEMP[9], TEMP[8].yyyy\0A176: END\0A\00")
  llvm.mlir.global internal constant @tgsi_alpha_decl("DCL SAMP[0]\0ADCL SVIEW[0], 2D, FLOAT\0A\00")
  llvm.mlir.global internal constant @tgsi_alpha("147: TEX TEMP[0], IN[0].zwww, SAMP[0], 2D\0A148: MUL TEMP[0].x, TEMP[0].wwww, TEMP[7].xxxx\0A149: MUL OUT[0], IN[1], TEMP[0].xxxx\0A150: END\0A\00")

  llvm.mlir.global internal constant @msg_ready("render: gpu renderer virgl, pipelines \00")
  llvm.mlir.global internal constant @msg_blob(" prebuilt, vertices in a mapped host blob\0A\00")
  llvm.mlir.global internal constant @msg_inline(" prebuilt, vertices by inline write\0A\00")
  llvm.mlir.global internal constant @msg_venus("render: gpu renderer venus, SPIR-V pipelines prebuilt, vertices in a mapped host blob\0A\00")
  llvm.mlir.global internal constant @ctx_name("ring0-compositor")
  // Fill ranges forced by gpur_fill_ranges (0: adaptive).
  llvm.mlir.global internal @fill_force(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_formats("render: gpu renderer unavailable: the host cannot render B8G8R8X8_SRGB / B8G8R8A8 (UNORM, SRGB), sample B8G8R8A8 (UNORM, SRGB) / R8 / R32G32B32A32_FLOAT or blend dual-source\0A\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  func.func private @mix64(i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @sched_parallel_width() -> i64
  llvm.func @gpu_has_3d() -> i1
  llvm.func @gpu_capset_find(i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @gpu_get_capset(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_ctx_detach_resource(i64, i64) -> i64
  llvm.func @gpu_resource_unmap_blob(i64, i64) -> i64
  llvm.func @gpu_resource_live(i64) -> i1
  llvm.func @gpu_features() -> i64
  llvm.func @gpu_status(i64, i64) -> i64
  llvm.func @gpu_resource_id() -> i64
  llvm.func @gpu_fence_next() -> i64
  llvm.func @gpu_ctx_create(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_ctx_destroy(i64) -> i64
  llvm.func @gpu_ctx_attach_resource(i64, i64) -> i64
  llvm.func @gpu_resource_create_3d(i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @gpu_resource_attach_backing(i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_resource_detach_backing(i64) -> i64
  llvm.func @gpu_resource_unref(i64) -> i64
  llvm.func @gpu_transfer_to_host_3d(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @gpu_transfer_from_host_3d(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @gpu_submit_3d(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @gpu_ctx_id() -> i64
  llvm.func @gpu_has_venus() -> i1
  llvm.func @gpu_hostmem_alloc(i64) -> i64
  llvm.func @gpu_hostmem_free(i64, i64)
  llvm.func @gpu_surface_create_3d(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @vkr_new() -> !llvm.ptr
  llvm.func @vkr_free(!llvm.ptr)
  llvm.func @vkr_ctx(!llvm.ptr) -> i64
  llvm.func @vkr_max_image(!llvm.ptr) -> i64
  llvm.func @vkr_texture(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @vkr_texture_free(!llvm.ptr, i64)
  llvm.func @vkr_texture_blank(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @vkr_atlas_write(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @vkr_stage_reset(!llvm.ptr)
  llvm.func @vkr_surface_new(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vkr_surface_forget(!llvm.ptr, !llvm.ptr)
  llvm.func @vkr_upload(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @vkr_readback(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @vkr_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @gpu_submit_3d_async(i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @gpu_fence_wait(i64) -> i64
  llvm.func @gpu_fence_retired() -> i64
  llvm.func @gpu_async_error() -> i64
  llvm.func @gpu_resource_create_blob(i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_resource_map_blob(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @gpu_hostmem(!llvm.ptr) -> !llvm.ptr
  llvm.func @gpu_surface_id(!llvm.ptr) -> i64
  llvm.func @gpu_surface_width(!llvm.ptr) -> i64
  llvm.func @gpu_surface_height(!llvm.ptr) -> i64
  llvm.func @gpu_surface_stride(!llvm.ptr) -> i64
  llvm.func @virgl_new(i64) -> !llvm.ptr
  llvm.func @virgl_free(!llvm.ptr)
  llvm.func @virgl_reset(!llvm.ptr)
  llvm.func @virgl_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @virgl_bytes(!llvm.ptr) -> i64
  llvm.func @virgl_error(!llvm.ptr) -> i64
  llvm.func @virgl_blend(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @virgl_rasterizer(!llvm.ptr, i64, i64)
  llvm.func @virgl_dsa(!llvm.ptr, i64)
  llvm.func @virgl_shader(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64)
  llvm.func @virgl_vertex_elements(!llvm.ptr, i64, i64, !llvm.ptr)
  llvm.func @virgl_sampler_view(!llvm.ptr, i64, i64, i64)
  llvm.func @virgl_sampler_state(!llvm.ptr, i64, i64)
  llvm.func @virgl_surface(!llvm.ptr, i64, i64, i64)
  llvm.func @virgl_bind(!llvm.ptr, i64, i64)
  llvm.func @virgl_bind_shader(!llvm.ptr, i64, i64)
  llvm.func @virgl_destroy(!llvm.ptr, i64, i64)
  llvm.func @virgl_link_shader(!llvm.ptr, i64, i64)
  llvm.func @virgl_framebuffer(!llvm.ptr, i64)
  llvm.func @virgl_viewport(!llvm.ptr, i64, i64)
  llvm.func @virgl_vertex_buffer(!llvm.ptr, i64, i64, i64)
  llvm.func @virgl_constants(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @virgl_sampler_views(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @virgl_sampler_states(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @virgl_scissor(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @virgl_draw(!llvm.ptr, i64, i64, i64)
  llvm.func @virgl_inline_write(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64)
  llvm.func @virgl_copy_region(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @virgl_pipe_resource_create(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @scene_image_retain(!llvm.ptr)
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @render_shadow_image(!llvm.ptr) -> !llvm.ptr
  llvm.func @text_layout_glyphs(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @glyph_subpixel() -> i64
  llvm.mlir.global external constant @SRGB_DEC_T() : !llvm.array<256 x i32>
  llvm.func @text_layout_select_rects(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_bin(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_bins(!llvm.ptr) -> !llvm.ptr
  llvm.func @tilebin_seg_pool_new() -> !llvm.ptr
  llvm.func @tilebin_seg_pool_free(!llvm.ptr)
  llvm.func @tilebin_seg_paths(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @tilebin_seg_find(!llvm.ptr, i64, i64, !llvm.ptr) -> i1
  llvm.func @tilebin_seg_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @tilebin_cols(!llvm.ptr) -> i64
  llvm.func @scene_layer_box(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_effect(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @virgl_clear(!llvm.ptr)

  //===-- fixed object handles and constants ------------------------------===//
  // Handles of the context's prebuilt objects: 1 source-over blend, 2
  // rasterizer, 3 depth/stencil/alpha, 4 vertex shader, 11 vertex
  // elements, 12 linear sampler, 13 nearest sampler, 14 grayscale atlas
  // view, 15 dual-source blend (subpixel text), 16 subpixel atlas view,
  // 32 + i fragment shader i.  Per-frame and per-resource objects take
  // handles from 64 up.
  func.func private @h_fs(%i: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %h = arith.addi %i, %c32 : i64
    return %h : i64
  }

  // The blend object fragment pipeline pipe draws with: the dual-source
  // blend for subpixel masks (pipeline 6), source-over otherwise.
  func.func private @h_blend(%pipe: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c17 = arith.constant 17 : i64
    %lcd = arith.cmpi eq, %pipe, %c6 : i64
    %blur = arith.cmpi eq, %pipe, %c11 : i64
    %h0 = arith.select %lcd, %c15, %c1 : i64
    %h = arith.select %blur, %c17, %h0 : i64
    return %h : i64
  }

  // The TGSI pieces of shader i (0 vertex, 1 + k fragment shader k) into
  // parts[0 .. n): n, at most 6 (header).
  func.func private @shader_text(%i: i64, %parts: !llvm.ptr) -> i64 {
    cf.switch %i : i64, [
      default: ^vs,
      1: ^solid,
      2: ^sdf,
      3: ^tri,
      4: ^line,
      5: ^image,
      6: ^mask,
      7: ^lcd,
      8: ^ycbcr,
      9: ^path,
      10: ^pathimg,
      11: ^layer,
      12: ^blur,
      13: ^alpha
    ]
  ^vs:
    %vs = llvm.mlir.addressof @tgsi_vs : !llvm.ptr
    llvm.store %vs, %parts : !llvm.ptr, !llvm.ptr
    %one = arith.constant 1 : i64
    return %one : i64
  ^solid:
    %o0 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d0 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %b0 = llvm.mlir.addressof @tgsi_solid : !llvm.ptr
    cf.br ^frag(%o0, %d0, %b0 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^sdf:
    %o1 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d1 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %b1 = llvm.mlir.addressof @tgsi_sdf : !llvm.ptr
    cf.br ^frag(%o1, %d1, %b1 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^tri:
    %o2 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d2 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %b2 = llvm.mlir.addressof @tgsi_tri : !llvm.ptr
    cf.br ^frag(%o2, %d2, %b2 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^line:
    %o3 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d3 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %b3 = llvm.mlir.addressof @tgsi_line : !llvm.ptr
    cf.br ^frag(%o3, %d3, %b3 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^image:
    %o4 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d4 = llvm.mlir.addressof @tgsi_image_decl : !llvm.ptr
    %b4 = llvm.mlir.addressof @tgsi_image : !llvm.ptr
    cf.br ^frag(%o4, %d4, %b4 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^mask:
    %o5 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d5 = llvm.mlir.addressof @tgsi_mask_decl : !llvm.ptr
    %b5 = llvm.mlir.addressof @tgsi_mask : !llvm.ptr
    cf.br ^frag(%o5, %d5, %b5 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^lcd:
    %o6 = llvm.mlir.addressof @tgsi_lcd_out : !llvm.ptr
    %d6 = llvm.mlir.addressof @tgsi_lcd_decl : !llvm.ptr
    %b6 = llvm.mlir.addressof @tgsi_lcd : !llvm.ptr
    cf.br ^frag(%o6, %d6, %b6 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^ycbcr:
    %o7 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d7 = llvm.mlir.addressof @tgsi_ycbcr_decl : !llvm.ptr
    %b7 = llvm.mlir.addressof @tgsi_ycbcr : !llvm.ptr
    cf.br ^frag(%o7, %d7, %b7 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^path:
    %o8 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d8 = llvm.mlir.addressof @tgsi_path_decl : !llvm.ptr
    %b8 = llvm.mlir.addressof @tgsi_path : !llvm.ptr
    cf.br ^frag(%o8, %d8, %b8 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^pathimg:
    %o9 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d9 = llvm.mlir.addressof @tgsi_pathimg_decl : !llvm.ptr
    %b9 = llvm.mlir.addressof @tgsi_pathimg : !llvm.ptr
    cf.br ^frag(%o9, %d9, %b9 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^layer:
    %o10 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d10 = llvm.mlir.addressof @tgsi_layer_decl : !llvm.ptr
    %b10 = llvm.mlir.addressof @tgsi_layer : !llvm.ptr
    cf.br ^frag(%o10, %d10, %b10 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^blur:
    %o11 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d11 = llvm.mlir.addressof @tgsi_blur_decl : !llvm.ptr
    %b11 = llvm.mlir.addressof @tgsi_blur : !llvm.ptr
    cf.br ^frag(%o11, %d11, %b11 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^alpha:
    %o12 = llvm.mlir.addressof @tgsi_none : !llvm.ptr
    %d12 = llvm.mlir.addressof @tgsi_alpha_decl : !llvm.ptr
    %b12 = llvm.mlir.addressof @tgsi_alpha : !llvm.ptr
    cf.br ^frag(%o12, %d12, %b12 : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^frag(%out: !llvm.ptr, %decl: !llvm.ptr, %body: !llvm.ptr):
    %fin = llvm.mlir.addressof @tgsi_fs_in : !llvm.ptr
    %fc = llvm.mlir.addressof @tgsi_fs_consts : !llvm.ptr
    %clip = llvm.mlir.addressof @tgsi_clip : !llvm.ptr
    %p1 = llvm.getelementptr %parts[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %p2 = llvm.getelementptr %parts[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %p3 = llvm.getelementptr %parts[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %p4 = llvm.getelementptr %parts[4] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %p5 = llvm.getelementptr %parts[5] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %fin, %parts : !llvm.ptr, !llvm.ptr
    llvm.store %out, %p1 : !llvm.ptr, !llvm.ptr
    llvm.store %fc, %p2 : !llvm.ptr, !llvm.ptr
    llvm.store %decl, %p3 : !llvm.ptr, !llvm.ptr
    llvm.store %clip, %p4 : !llvm.ptr, !llvm.ptr
    llvm.store %body, %p5 : !llvm.ptr, !llvm.ptr
    %six = arith.constant 6 : i64
    return %six : i64
  }

  func.func private @f(%v: i64) -> f32 {
    %r = arith.sitofp %v : i64 to f32
    return %r : f32
  }

  // Alpha of a 0xAARRGGBB colour, as a / 255.
  func.func private @alpha(%color: i64) -> f32 {
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %s = arith.shrui %color, %c24 : i64
    %a = arith.andi %s, %c255 : i64
    %f = arith.uitofp %a : i64 to f32
    %d = arith.constant 255.0 : f32
    %q = arith.divf %f, %d : f32
    return %q : f32
  }

  // Channel at shift of a premultiplied sRGB-encoded colour as the
  // premultiplied linear-light value the CPU renderer blends
  // (render/canvas.mlir colour policy): the unpremultiplied code
  // round(255 c / a), decoded by @SRGB_DEC_T (linear * 16383), times a.
  func.func private @chan(%color: i64, %shift: i64) -> f32 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %s = arith.shrui %color, %shift : i64
    %c = arith.andi %s, %c255 : i64
    %sa = arith.shrui %color, %c24 : i64
    %a = arith.andi %sa, %c255 : i64
    %none = arith.cmpi eq, %a, %c0 : i64
    %as = arith.select %none, %c255, %a : i64
    %t0 = arith.muli %c, %c255 : i64
    %h = arith.divui %as, %c2 : i64
    %t1 = arith.addi %t0, %h : i64
    %u0 = arith.divui %t1, %as : i64
    %u = arith.minui %u0, %c255 : i64
    %tab = llvm.mlir.addressof @SRGB_DEC_T : !llvm.ptr
    %tp = llvm.getelementptr %tab[%u] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %l32 = llvm.load %tp : !llvm.ptr -> i32
    %l = arith.uitofp %l32 : i32 to f32
    %scale = arith.constant 16383.0 : f32
    %lin = arith.divf %l, %scale : f32
    %af = func.call @alpha(%color) : (i64) -> f32
    %q = arith.mulf %lin, %af : f32
    return %q : f32
  }

  func.func private @handle(%r: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = layout.addr %r, @gpur::@next_handle : !llvm.ptr
    %h = llvm.load %p : !llvm.ptr -> i64
    %h1 = arith.addi %h, %c1 : i64
    llvm.store %h1, %p : i64, !llvm.ptr
    return %h : i64
  }

  // a if it is an error, else b (the first of two results).
  func.func private @first(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %a, %c0 : i64
    %r = arith.select %bad, %a, %b : i64
    return %r : i64
  }

  // Latches the frame's first error e (< 0).
  func.func private @fail(%r: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %old = layout.load %r, @gpur::@fail : !llvm.ptr -> i64
    %none = arith.cmpi eq, %old, %c0 : i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    %set = arith.andi %none, %bad : i1
    scf.if %set {
      layout.store %e, %r, @gpur::@fail : i64, !llvm.ptr
    }
    return
  }

  // A control command's response type to 0 | -errno (OK_NODATA expected),
  // latched as the frame's error when it failed.
  func.func private @check(%r: !llvm.ptr, %t: i64) -> i64 {
    %ok = arith.constant 4352 : i64
    %e = llvm.call @gpu_status(%t, %ok) : (i64, i64) -> i64
    func.call @fail(%r, %e) : (!llvm.ptr, i64) -> ()
    return %e : i64
  }

  //===-- vertices and draws ----------------------------------------------===//

  // The frame's vertex array grown to hold n vertices (its contents are
  // not kept: the fill pass writes every vertex).  0 or -ENOMEM
  // (latched).
  func.func private @verts_reserve(%r: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %vsz = layout.size @gpur_vertex
    %z = llvm.mlir.zero : !llvm.ptr
    %cap = layout.load %r, @gpur::@verts_cap : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %n, %cap : i64
    cf.cond_br %fits, ^ok, ^grow
  ^grow:
    %dbl = arith.muli %cap, %c2 : i64
    %ncap = arith.maxui %dbl, %n : i64
    %nb = arith.muli %ncap, %vsz : i64
    %nv = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nv, %z : !llvm.ptr
    cf.cond_br %none, ^oom, ^swap
  ^swap:
    %old = layout.load %r, @gpur::@verts : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    layout.store %nv, %r, @gpur::@verts : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %r, @gpur::@verts_cap : i64, !llvm.ptr
    cf.br ^ok
  ^ok:
    return %c0 : i64
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    return %enomem : i64
  }

  // The next n vertices of a fill range, in the array verts_reserve
  // sized to the count pass's total: the first one's address.  A range
  // drawing past the array (more quads than the count pass counted) gets
  // null and fails the frame with -EOVERFLOW rather than writing past it.
  func.func private @vtx(%r: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %eover = arith.constant -75 : i64
    %vsz = layout.size @gpur_vertex
    %z = llvm.mlir.zero : !llvm.ptr
    %nv = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %cap = layout.load %r, @gpur::@verts_cap : !llvm.ptr -> i64
    %need = arith.addi %nv, %n : i64
    %fits = arith.cmpi ule, %need, %cap : i64
    cf.cond_br %fits, ^at, ^over
  ^at:
    %v = layout.load %r, @gpur::@verts : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %nv, %vsz : i64
    %p = llvm.getelementptr %v[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %need, %r, @gpur::@nverts : i64, !llvm.ptr
    return %p : !llvm.ptr
  ^over:
    func.call @fail(%r, %eover) : (!llvm.ptr, i64) -> ()
    return %z : !llvm.ptr
  }

  // Vertex k of a block: position, texture coordinate, colour, a and b.
  func.func private @put_vertex(%blk: !llvm.ptr, %k: i64, %x: f32, %y: f32, %u: f32, %v: f32, %col: !llvm.ptr, %par: !llvm.ptr) {
    %vsz = layout.size @gpur_vertex
    %o = arith.muli %k, %vsz : i64
    %p = llvm.getelementptr %blk[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %x, %p, @gpur_vertex::@x : f32, !llvm.ptr
    layout.store %y, %p, @gpur_vertex::@y : f32, !llvm.ptr
    layout.store %u, %p, @gpur_vertex::@u : f32, !llvm.ptr
    layout.store %v, %p, @gpur_vertex::@v : f32, !llvm.ptr
    %cp = layout.addr %p, @gpur_vertex::@r : !llvm.ptr
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %d0 = llvm.call @memcpy(%cp, %col, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %pp = layout.addr %p, @gpur_vertex::@p[%c0] : !llvm.ptr
    %d1 = llvm.call @memcpy(%pp, %par, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // Appends draw d (a @gpur_draw) to the frame's draw list, or extends
  // the last draw by d's vertices when the two batch: the same pipeline,
  // texture view, sampler, clip box, shape clip entry and render pass,
  // and d's vertices following the last draw's.  Consecutive quads
  // sharing a pipeline, texture and clip are thus one draw call.
  func.func private @draw_put(%r: !llvm.ptr, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %dsz = layout.size @gpur_draw
    %pipe = layout.load %d, @gpur_draw::@pipe : !llvm.ptr -> i64
    %view = layout.load %d, @gpur_draw::@view : !llvm.ptr -> i64
    %samp = layout.load %d, @gpur_draw::@sampler : !llvm.ptr -> i64
    %first = layout.load %d, @gpur_draw::@first : !llvm.ptr -> i64
    %n = layout.load %d, @gpur_draw::@count : !llvm.ptr -> i64
    %cx0 = layout.load %d, @gpur_draw::@cx0 : !llvm.ptr -> i64
    %cy0 = layout.load %d, @gpur_draw::@cy0 : !llvm.ptr -> i64
    %cx1 = layout.load %d, @gpur_draw::@cx1 : !llvm.ptr -> i64
    %cy1 = layout.load %d, @gpur_draw::@cy1 : !llvm.ptr -> i64
    %clip = layout.load %d, @gpur_draw::@clip : !llvm.ptr -> i64
    %cop = layout.load %d, @gpur_draw::@op : !llvm.ptr -> i64
    %nd = layout.load %r, @gpur::@ndraws : !llvm.ptr -> i64
    %ds = layout.load %r, @gpur::@draws : !llvm.ptr -> !llvm.ptr
    %has = arith.cmpi ne, %nd, %c0 : i64
    %same = scf.if %has -> (i1) {
      %li = arith.subi %nd, %c1 : i64
      %lo = arith.muli %li, %dsz : i64
      %l = llvm.getelementptr %ds[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = layout.load %l, @gpur_draw::@pipe : !llvm.ptr -> i64
      %lv = layout.load %l, @gpur_draw::@view : !llvm.ptr -> i64
      %ls = layout.load %l, @gpur_draw::@sampler : !llvm.ptr -> i64
      %lf = layout.load %l, @gpur_draw::@first : !llvm.ptr -> i64
      %lc = layout.load %l, @gpur_draw::@count : !llvm.ptr -> i64
      %a0 = layout.load %l, @gpur_draw::@cx0 : !llvm.ptr -> i64
      %a1 = layout.load %l, @gpur_draw::@cy0 : !llvm.ptr -> i64
      %a2 = layout.load %l, @gpur_draw::@cx1 : !llvm.ptr -> i64
      %a3 = layout.load %l, @gpur_draw::@cy1 : !llvm.ptr -> i64
      %ak = layout.load %l, @gpur_draw::@clip : !llvm.ptr -> i64
      %end = arith.addi %lf, %lc : i64
      %e0 = arith.cmpi eq, %lp, %pipe : i64
      %e1 = arith.cmpi eq, %lv, %view : i64
      %e2 = arith.cmpi eq, %ls, %samp : i64
      %e3 = arith.cmpi eq, %end, %first : i64
      %e4 = arith.cmpi eq, %a0, %cx0 : i64
      %e5 = arith.cmpi eq, %a1, %cy0 : i64
      %e6 = arith.cmpi eq, %a2, %cx1 : i64
      %e7 = arith.cmpi eq, %a3, %cy1 : i64
      %b0 = arith.andi %e0, %e1 : i1
      %b1 = arith.andi %e2, %e3 : i1
      %b2 = arith.andi %e4, %e5 : i1
      %b3 = arith.andi %e6, %e7 : i1
      %b4 = arith.andi %b0, %b1 : i1
      %b5 = arith.andi %b2, %b3 : i1
      %b45 = arith.andi %b4, %b5 : i1
      %e8 = arith.cmpi eq, %ak, %clip : i64
      %lop = layout.load %l, @gpur_draw::@op : !llvm.ptr -> i64
      %e9 = arith.cmpi eq, %lop, %cop : i64
      %e89 = arith.andi %e8, %e9 : i1
      %m = arith.andi %b45, %e89 : i1
      scf.if %m {
        %nc = arith.addi %lc, %n : i64
        layout.store %nc, %l, @gpur_draw::@count : i64, !llvm.ptr
      }
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    cf.cond_br %same, ^done, ^add
  ^add:
    %cap = layout.load %r, @gpur::@draws_cap : !llvm.ptr -> i64
    %full = arith.cmpi uge, %nd, %cap : i64
    cf.cond_br %full, ^grow, ^put
  ^grow:
    %dbl = arith.muli %cap, %c2 : i64
    %ncap = arith.maxui %dbl, %c8 : i64
    %nb = arith.muli %ncap, %dsz : i64
    %n2 = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %n2, %z : !llvm.ptr
    cf.cond_br %none, ^oom, ^copy
  ^copy:
    %ob = arith.muli %nd, %dsz : i64
    %cp = llvm.call @memcpy(%n2, %ds, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%ds) : (!llvm.ptr) -> ()
    layout.store %n2, %r, @gpur::@draws : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %r, @gpur::@draws_cap : i64, !llvm.ptr
    cf.br ^put
  ^put:
    %ds2 = layout.load %r, @gpur::@draws : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %nd, %dsz : i64
    %e = llvm.getelementptr %ds2[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cpd = llvm.call @memcpy(%e, %d, %dsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %nd1 = arith.addi %nd, %c1 : i64
    layout.store %nd1, %r, @gpur::@ndraws : i64, !llvm.ptr
    cf.br ^done
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    cf.br ^done
  ^done:
    return
  }

  // The draw of n vertices from first with pipeline pipe, texture view
  // and sampler in the current clip box, shape clip entry and render
  // pass (@draw_put).
  func.func private @draw(%r: !llvm.ptr, %pipe: i64, %view: i64, %samp: i64, %first: i64, %n: i64) {
    %dsz = layout.size @gpur_draw
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cx0 = layout.load %r, @gpur::@cx0 : !llvm.ptr -> i64
    %cy0 = layout.load %r, @gpur::@cy0 : !llvm.ptr -> i64
    %cx1 = layout.load %r, @gpur::@cx1 : !llvm.ptr -> i64
    %cy1 = layout.load %r, @gpur::@cy1 : !llvm.ptr -> i64
    %clip = layout.load %r, @gpur::@cur_clip : !llvm.ptr -> i64
    %op = layout.load %r, @gpur::@cur_op : !llvm.ptr -> i64
    layout.store %pipe, %d, @gpur_draw::@pipe : i64, !llvm.ptr
    layout.store %view, %d, @gpur_draw::@view : i64, !llvm.ptr
    layout.store %samp, %d, @gpur_draw::@sampler : i64, !llvm.ptr
    layout.store %first, %d, @gpur_draw::@first : i64, !llvm.ptr
    layout.store %n, %d, @gpur_draw::@count : i64, !llvm.ptr
    layout.store %cx0, %d, @gpur_draw::@cx0 : i64, !llvm.ptr
    layout.store %cy0, %d, @gpur_draw::@cy0 : i64, !llvm.ptr
    layout.store %cx1, %d, @gpur_draw::@cx1 : i64, !llvm.ptr
    layout.store %cy1, %d, @gpur_draw::@cy1 : i64, !llvm.ptr
    layout.store %clip, %d, @gpur_draw::@clip : i64, !llvm.ptr
    layout.store %op, %d, @gpur_draw::@op : i64, !llvm.ptr
    func.call @draw_put(%r, %d) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // The vertex colour of 0xAARRGGBB colour color into col[4]: the
  // channels as @chan gives them, then the alpha.
  func.func private @colour(%col: !llvm.ptr, %color: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %rr = func.call @chan(%color, %c16) : (i64, i64) -> f32
    %gg = func.call @chan(%color, %c8) : (i64, i64) -> f32
    %bb = func.call @chan(%color, %c0) : (i64, i64) -> f32
    %aa = func.call @alpha(%color) : (i64) -> f32
    llvm.store %rr, %col : f32, !llvm.ptr
    %cg = llvm.getelementptr %col[1] : (!llvm.ptr) -> !llvm.ptr, f32
    %cb = llvm.getelementptr %col[2] : (!llvm.ptr) -> !llvm.ptr, f32
    %ca = llvm.getelementptr %col[3] : (!llvm.ptr) -> !llvm.ptr, f32
    llvm.store %gg, %cg : f32, !llvm.ptr
    llvm.store %bb, %cb : f32, !llvm.ptr
    llvm.store %aa, %ca : f32, !llvm.ptr
    return
  }

  // One quad (two triangles) over [x0, x1) x [y0, y1) with texture
  // coordinates [u0, u1) x [v0, v1), vertex colour col[4] and parameters
  // par[8], drawn with pipeline pipe and texture view (0: none) /
  // sampler.  The count pass counts its six vertices (a quad drawn
  // outside a scene command becomes a job of its own, @job_quad); a fill
  // range writes them and batches the draw.
  func.func private @quad_rgba(%r: !llvm.ptr, %pipe: i64, %view: i64, %samp: i64, %x0: f32, %y0: f32, %x1: f32, %y1: f32, %u0: f32, %v0: f32, %u1: f32, %v1: f32, %col: !llvm.ptr, %par: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %fill = layout.load %r, @gpur::@fill : !llvm.ptr -> i64
    %isfill = arith.cmpi ne, %fill, %c0 : i64
    cf.cond_br %isfill, ^put, ^count
  ^count:
    %inc = layout.load %r, @gpur::@incmd : !llvm.ptr -> i64
    %outside = arith.cmpi eq, %inc, %c0 : i64
    scf.if %outside {
      func.call @job_quad(%r, %pipe, %view, %samp, %x0, %y0, %x1, %y1, %u0, %v0, %u1, %v1, %col, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
    }
    %nv = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %nv6 = arith.addi %nv, %c6 : i64
    layout.store %nv6, %r, @gpur::@nverts : i64, !llvm.ptr
    return
  ^put:
    %first = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %blk = func.call @vtx(%r, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %blk, %z : !llvm.ptr
    scf.if %ok {
      func.call @put_vertex(%blk, %c0, %x0, %y0, %u0, %v0, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c1, %x1, %y0, %u1, %v0, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c2, %x0, %y1, %u0, %v1, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c3, %x1, %y0, %u1, %v0, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c4, %x1, %y1, %u1, %v1, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c5, %x0, %y1, %u0, %v1, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @draw(%r, %pipe, %view, %samp, %first, %c6) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    return
  }

  // @quad_rgba in colour color (0xAARRGGBB, @colour), which the count
  // pass converts only for a quad outside a scene command.
  func.func private @quad(%r: !llvm.ptr, %pipe: i64, %view: i64, %samp: i64, %x0: f32, %y0: f32, %x1: f32, %y1: f32, %u0: f32, %v0: f32, %u1: f32, %v1: f32, %color: i64, %par: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %col = llvm.alloca %c4 x f32 : (i64) -> !llvm.ptr
    %fill = layout.load %r, @gpur::@fill : !llvm.ptr -> i64
    %inc = layout.load %r, @gpur::@incmd : !llvm.ptr -> i64
    %isfill = arith.cmpi ne, %fill, %c0 : i64
    %outside = arith.cmpi eq, %inc, %c0 : i64
    %need = arith.ori %isfill, %outside : i1
    scf.if %need {
      func.call @colour(%col, %color) : (!llvm.ptr, i64) -> ()
    }
    func.call @quad_rgba(%r, %pipe, %view, %samp, %x0, %y0, %x1, %y1, %u0, %v0, %u1, %v1, %col, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // An untextured quad over the integer box [x0, x1) x [y0, y1).
  func.func private @box(%r: !llvm.ptr, %pipe: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %color: i64, %par: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %zf = arith.constant 0.0 : f32
    %fx0 = func.call @f(%x0) : (i64) -> f32
    %fy0 = func.call @f(%y0) : (i64) -> f32
    %fx1 = func.call @f(%x1) : (i64) -> f32
    %fy1 = func.call @f(%y1) : (i64) -> f32
    func.call @quad(%r, %pipe, %c0, %c0, %fx0, %fy0, %fx1, %fy1, %zf, %zf, %zf, %zf, %color, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, f32, f32, f32, f32, i64, !llvm.ptr) -> ()
    return
  }

  // A new job for vertices [first, first + count) in the current state
  // (clip box, shape clip entry, render pass), command and texture
  // unset; null when out of memory (latched).
  func.func private @job_new(%r: !llvm.ptr, %first: i64, %count: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %jsz = layout.size @gpur_job
    %nj = layout.load %r, @gpur::@njobs : !llvm.ptr -> i64
    %cap = layout.load %r, @gpur::@jobs_cap : !llvm.ptr -> i64
    %full = arith.cmpi uge, %nj, %cap : i64
    cf.cond_br %full, ^grow, ^put
  ^grow:
    %dbl = arith.muli %cap, %c2 : i64
    %ncap = arith.maxui %dbl, %c64 : i64
    %nb = arith.muli %ncap, %jsz : i64
    %nl = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nl, %z : !llvm.ptr
    cf.cond_br %none, ^oom, ^copy
  ^copy:
    %ol = layout.load %r, @gpur::@jobs : !llvm.ptr -> !llvm.ptr
    %ob = arith.muli %nj, %jsz : i64
    %d = llvm.call @memcpy(%nl, %ol, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%ol) : (!llvm.ptr) -> ()
    layout.store %nl, %r, @gpur::@jobs : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %r, @gpur::@jobs_cap : i64, !llvm.ptr
    cf.br ^put
  ^put:
    %js = layout.load %r, @gpur::@jobs : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %nj, %jsz : i64
    %j = llvm.getelementptr %js[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nj1 = arith.addi %nj, %c1 : i64
    layout.store %nj1, %r, @gpur::@njobs : i64, !llvm.ptr
    layout.store %z, %j, @gpur_job::@cmd : !llvm.ptr, !llvm.ptr
    %c0 = arith.constant 0 : i64
    layout.store %c0, %j, @gpur_job::@g0 : i64, !llvm.ptr
    layout.store %c0, %j, @gpur_job::@gn : i64, !llvm.ptr
    layout.store %first, %j, @gpur_job::@first : i64, !llvm.ptr
    layout.store %count, %j, @gpur_job::@count : i64, !llvm.ptr
    %cx0 = layout.load %r, @gpur::@cx0 : !llvm.ptr -> i64
    %cy0 = layout.load %r, @gpur::@cy0 : !llvm.ptr -> i64
    %cx1 = layout.load %r, @gpur::@cx1 : !llvm.ptr -> i64
    %cy1 = layout.load %r, @gpur::@cy1 : !llvm.ptr -> i64
    %clip = layout.load %r, @gpur::@cur_clip : !llvm.ptr -> i64
    %op = layout.load %r, @gpur::@cur_op : !llvm.ptr -> i64
    layout.store %cx0, %j, @gpur_job::@cx0 : i64, !llvm.ptr
    layout.store %cy0, %j, @gpur_job::@cy0 : i64, !llvm.ptr
    layout.store %cx1, %j, @gpur_job::@cx1 : i64, !llvm.ptr
    layout.store %cy1, %j, @gpur_job::@cy1 : i64, !llvm.ptr
    layout.store %clip, %j, @gpur_job::@clip : i64, !llvm.ptr
    layout.store %op, %j, @gpur_job::@op : i64, !llvm.ptr
    return %j : !llvm.ptr
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    return %z : !llvm.ptr
  }

  // The job of a quad drawn outside a scene command (@quad_rgba's
  // arguments), at the count pass's next vertex.
  func.func private @job_quad(%r: !llvm.ptr, %pipe: i64, %view: i64, %samp: i64, %x0: f32, %y0: f32, %x1: f32, %y1: f32, %u0: f32, %v0: f32, %u1: f32, %v1: f32, %col: !llvm.ptr, %par: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nv = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %j = func.call @job_new(%r, %nv, %c6) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %j, %z : !llvm.ptr
    scf.if %ok {
      layout.store %view, %j, @gpur_job::@view : i64, !llvm.ptr
      layout.store %pipe, %j, @gpur_job::@pipe : i64, !llvm.ptr
      layout.store %samp, %j, @gpur_job::@samp : i64, !llvm.ptr
      layout.store %x0, %j, @gpur_job::@q[%c0] : f32, !llvm.ptr
      layout.store %y0, %j, @gpur_job::@q[%c1] : f32, !llvm.ptr
      layout.store %x1, %j, @gpur_job::@q[%c2] : f32, !llvm.ptr
      layout.store %y1, %j, @gpur_job::@q[%c3] : f32, !llvm.ptr
      layout.store %u0, %j, @gpur_job::@q[%c4] : f32, !llvm.ptr
      layout.store %v0, %j, @gpur_job::@q[%c5] : f32, !llvm.ptr
      layout.store %u1, %j, @gpur_job::@q[%c6] : f32, !llvm.ptr
      layout.store %v1, %j, @gpur_job::@q[%c7] : f32, !llvm.ptr
      %cp = layout.addr %j, @gpur_job::@col[%c0] : !llvm.ptr
      %pp = layout.addr %j, @gpur_job::@par[%c0] : !llvm.ptr
      %d0 = llvm.call @memcpy(%cp, %col, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %d1 = llvm.call @memcpy(%pp, %par, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  //===-- tracked resources -----------------------------------------------===//
  //
  // Every texture and render target the renderer uses is a @gpur_res in
  // res_map (key -> record) and res_list.  Dependency tracking: a record's
  // fence is the last submission that used the resource; gpur_readback
  // waits for a target's fence before reading its pixels, the vertex
  // buffers' fences gate their reuse (two buffers alternate), and a
  // texture is released only after its fence retired (evict).

  func.func private @res_find(%r: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %m = layout.load %r, @gpur::@res_map : !llvm.ptr -> !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %got = llvm.call @hm_get(%m, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi eq, %got, %c1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %res = scf.if %hit -> (!llvm.ptr) {
      %v = llvm.load %out : !llvm.ptr -> i64
      %p = llvm.inttoptr %v : i64 to !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  // A new record for key (in the map and the list), or null.
  func.func private @res_add(%r: !llvm.ptr, %key: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @gpur_res
    %n = layout.load %r, @gpur::@nres : !llvm.ptr -> i64
    %cap = layout.load %r, @gpur::@res_cap : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %cap : i64
    %room = scf.if %full -> (i1) {
      %dbl = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %dbl, %c8 : i64
      %nb = arith.muli %ncap, %c8 : i64
      %nl = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %nl, %z : !llvm.ptr
      %t = arith.constant true
      %f = arith.constant false
      %ok = scf.if %none -> (i1) {
        scf.yield %f : i1
      } else {
        %ol = layout.load %r, @gpur::@res_list : !llvm.ptr -> !llvm.ptr
        %ob = arith.muli %n, %c8 : i64
        %d = llvm.call @memcpy(%nl, %ol, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        llvm.call @free(%ol) : (!llvm.ptr) -> ()
        layout.store %nl, %r, @gpur::@res_list : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %r, @gpur::@res_cap : i64, !llvm.ptr
        scf.yield %t : i1
      }
      scf.yield %ok : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    cf.cond_br %room, ^rec, ^none
  ^rec:
    %e = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %ne = llvm.icmp "eq" %e, %z : !llvm.ptr
    cf.cond_br %ne, ^none, ^put
  ^put:
    %m = layout.load %r, @gpur::@res_map : !llvm.ptr -> !llvm.ptr
    %ev = llvm.ptrtoint %e : !llvm.ptr to i64
    %pr = llvm.call @hm_put(%m, %key, %ev) : (!llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi slt, %pr, %c0 : i64
    cf.cond_br %bad, ^undo(%e : !llvm.ptr), ^list
  ^undo(%u: !llvm.ptr):
    llvm.call @free(%u) : (!llvm.ptr) -> ()
    cf.br ^none
  ^list:
    layout.store %key, %e, @gpur_res::@key : i64, !llvm.ptr
    %l = layout.load %r, @gpur::@res_list : !llvm.ptr -> !llvm.ptr
    %slot = llvm.getelementptr %l[%n] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    llvm.store %e, %slot : !llvm.ptr, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %r, @gpur::@nres : i64, !llvm.ptr
    return %e : !llvm.ptr
  ^none:
    return %z : !llvm.ptr
  }


  // Takes back record e, the last res_add made (its build failed): out of
  // the map and the list, its image reference dropped.  What its build
  // made is released by the caller first (@planes_free).
  func.func private @res_unadd(%r: !llvm.ptr, %e: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %m = layout.load %r, @gpur::@res_map : !llvm.ptr -> !llvm.ptr
    %key = layout.load %e, @gpur_res::@key : !llvm.ptr -> i64
    %d = llvm.call @hm_del(%m, %key) : (!llvm.ptr, i64) -> i64
    %n = layout.load %r, @gpur::@nres : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %r, @gpur::@nres : i64, !llvm.ptr
    %img = layout.load %e, @gpur_res::@img : !llvm.ptr -> !llvm.ptr
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    return
  }

  // Releases at once the @planes textures a failed build of record e made
  // (no frame used them): Venus textures freed; virgl views destroyed in
  // a stream of their own, resources detached and unref'd.
  func.func private @planes_free(%r: !llvm.ptr, %e: !llvm.ptr) {
    %gfence = arith.constant -1 : i64   // device-global fence (no ring)
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %np = layout.load %e, @gpur_res::@planes : !llvm.ptr -> i64
    %h = layout.load %e, @gpur_res::@handle : !llvm.ptr -> i64
    %some = arith.cmpi sgt, %np, %c0 : i64
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    %vks = arith.andi %some, %isvk : i1
    %true = arith.constant true
    %novk = arith.xori %isvk, %true : i1
    %vgs = arith.andi %some, %novk : i1
    scf.if %vks {
      scf.for %k = %c0 to %np step %c1 : i64 {
        %hk = arith.addi %h, %k : i64
        llvm.call @vkr_texture_free(%vk, %hk) : (!llvm.ptr, i64) -> ()
      }
    }
    scf.if %vgs {
      %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
      %ve = llvm.call @virgl_new(%c64) : (i64) -> !llvm.ptr
      %hasve = llvm.icmp "ne" %ve, %z : !llvm.ptr
      scf.if %hasve {
        %ty = layout.constant @VIRGL_OBJECT_SAMPLER_VIEW
        scf.for %k = %c0 to %np step %c1 : i64 {
          %hk = arith.addi %h, %k : i64
          llvm.call @virgl_destroy(%ve, %ty, %hk) : (!llvm.ptr, i64, i64) -> ()
        }
        %vd = llvm.call @virgl_data(%ve) : (!llvm.ptr) -> !llvm.ptr
        %vn = llvm.call @virgl_bytes(%ve) : (!llvm.ptr) -> i64
        %t = llvm.call @gpu_submit_3d(%ctx, %vd, %vn, %c0, %gfence) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        llvm.call @virgl_free(%ve) : (!llvm.ptr) -> ()
      }
      scf.for %k = %c0 to %np step %c1 : i64 {
        %isy = arith.cmpi eq, %k, %c0 : i64
        %km = arith.subi %k, %c1 : i64
        %kc = arith.maxsi %km, %c0 : i64
        %rp = layout.load %e, @gpur_res::@pres[%kc] : !llvm.ptr -> i64
        %ry = layout.load %e, @gpur_res::@res : !llvm.ptr -> i64
        %id = arith.select %isy, %ry, %rp : i64
        %td = llvm.call @gpu_resource_detach_backing(%id) : (i64) -> i64
        %tu = llvm.call @gpu_resource_unref(%id) : (i64) -> i64
      }
    }
    return
  }

  // Marks e used by this frame.
  func.func private @touch(%r: !llvm.ptr, %e: !llvm.ptr) {
    %fr = layout.load %r, @gpur::@frame : !llvm.ptr -> i64
    layout.store %fr, %e, @gpur_res::@frame : i64, !llvm.ptr
    return
  }

  // Releases texture record e (its fence retired): the view goes in the
  // next stream (encoded into enc), the resource is detached and unref'd,
  // a retained image released.  Render targets are not released here.
  func.func private @tex_release(%r: !llvm.ptr, %e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok_nodata = arith.constant 4352 : i64
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %fence = layout.load %e, @gpur_res::@fence : !llvm.ptr -> i64
    %w = llvm.call @gpu_fence_wait(%fence) : (i64) -> i64
    %h = layout.load %e, @gpur_res::@handle : !llvm.ptr -> i64
    %ty = layout.constant @VIRGL_OBJECT_SAMPLER_VIEW
    %np = layout.load %e, @gpur_res::@planes : !llvm.ptr -> i64
    %c1 = arith.constant 1 : i64
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %zv = llvm.mlir.zero : !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %zv : !llvm.ptr
    cf.cond_br %isvk, ^venus, ^virgl
  ^venus:
    // The Venus textures of views h .. h + planes - 1.
    scf.for %k = %c0 to %np step %c1 : i64 {
      %hk = arith.addi %h, %k : i64
      llvm.call @vkr_texture_free(%vk, %hk) : (!llvm.ptr, i64) -> ()
    }
    %vimg = layout.load %e, @gpur_res::@img : !llvm.ptr -> !llvm.ptr
    llvm.call @scene_image_release(%vimg) : (!llvm.ptr) -> ()
    return %w : i64
  ^virgl:
    // A planar image's chroma textures (views h + 1, h + 2) go first.
    scf.for %k = %c1 to %np step %c1 : i64 {
      %hk = arith.addi %h, %k : i64
      llvm.call @virgl_destroy(%enc, %ty, %hk) : (!llvm.ptr, i64, i64) -> ()
      %ki = arith.subi %k, %c1 : i64
      %ck = layout.load %e, @gpur_res::@pres[%ki] : !llvm.ptr -> i64
      %tdk = llvm.call @gpu_resource_detach_backing(%ck) : (i64) -> i64
      %tuk = llvm.call @gpu_resource_unref(%ck) : (i64) -> i64
    }
    %id = layout.load %e, @gpur_res::@res : !llvm.ptr -> i64
    llvm.call @virgl_destroy(%enc, %ty, %h) : (!llvm.ptr, i64, i64) -> ()
    // A scene surface buffer's texture: its sRGB surface object, and no
    // backing.
    %rt = layout.load %e, @gpur_res::@rt : !llvm.ptr -> i64
    %isrt = arith.cmpi ne, %rt, %c0 : i64
    scf.if %isrt {
      %tys = layout.constant @VIRGL_OBJECT_SURFACE
      llvm.call @virgl_destroy(%enc, %tys, %rt) : (!llvm.ptr, i64, i64) -> ()
    } else {
      %td = llvm.call @gpu_resource_detach_backing(%id) : (i64) -> i64
    }
    %tu = llvm.call @gpu_resource_unref(%id) : (i64) -> i64
    %img = layout.load %e, @gpur_res::@img : !llvm.ptr -> !llvm.ptr
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    %ru = llvm.call @gpu_status(%tu, %ok_nodata) : (i64, i64) -> i64
    %ok = arith.cmpi eq, %w, %c0 : i64
    %r1 = arith.select %ok, %ru, %w : i64
    return %r1 : i64
  }

  // Drops the texture records not used by frame `keep` whose last fence
  // has retired, compacting the list: a frame never waits for the GPU to
  // release a texture (one still in flight goes with a later frame, and
  // stays a cache hit until then).  keep < 0: all of them, each after
  // its fence.  Render targets stay.
  func.func private @evict(%r: !llvm.ptr, %keep: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %r, @gpur::@nres : !llvm.ptr -> i64
    %l = layout.load %r, @gpur::@res_list : !llvm.ptr -> !llvm.ptr
    %m = layout.load %r, @gpur::@res_map : !llvm.ptr -> !llvm.ptr
    %retired = llvm.call @gpu_fence_retired() : () -> i64
    %frame = arith.cmpi sge, %keep, %c0 : i64
    %kept = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %slot = llvm.getelementptr %l[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %e = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %fr = layout.load %e, @gpur_res::@frame : !llvm.ptr -> i64
      %bk = layout.load %e, @gpur_res::@backing : !llvm.ptr -> !llvm.ptr
      %fe = layout.load %e, @gpur_res::@fence : !llvm.ptr -> i64
      %z = llvm.mlir.zero : !llvm.ptr
      %target = llvm.icmp "ne" %bk, %z : !llvm.ptr
      %used = arith.cmpi eq, %fr, %keep : i64
      %inflight = arith.cmpi ugt, %fe, %retired : i64
      %busy = arith.andi %frame, %inflight : i1
      %held = arith.ori %used, %busy : i1
      %stay = arith.ori %target, %held : i1
      %k1 = scf.if %stay -> (i64) {
        %dst = llvm.getelementptr %l[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %e, %dst : !llvm.ptr, !llvm.ptr
        %kk = arith.addi %k, %c1 : i64
        scf.yield %kk : i64
      } else {
        %key = layout.load %e, @gpur_res::@key : !llvm.ptr -> i64
        %d = llvm.call @hm_del(%m, %key) : (!llvm.ptr, i64) -> i64
        %rr = func.call @tex_release(%r, %e) : (!llvm.ptr, !llvm.ptr) -> i64
        llvm.call @free(%e) : (!llvm.ptr) -> ()
        scf.yield %k : i64
      }
      scf.yield %k1 : i64
    }
    layout.store %kept, %r, @gpur::@nres : i64, !llvm.ptr
    return
  }

  // 0 when a w x h texture fits the host's 2D limit (@gpur::@tex_max),
  // else -E2BIG (latched): such an image is the CPU renderer's.
  func.func private @tex_fits(%r: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %e2big = arith.constant -7 : i64
    %max = layout.load %r, @gpur::@tex_max : !llvm.ptr -> i64
    %side = arith.maxui %w, %h : i64
    %big = arith.cmpi ugt, %side, %max : i64
    scf.if %big {
      func.call @fail(%r, %e2big) : (!llvm.ptr, i64) -> ()
    }
    %res = arith.select %big, %e2big, %c0 : i64
    return %res : i64
  }

  // A sampled 2D texture of w x h texels of format fmt at px (rows stride
  // bytes apart): created, given px as its backing (no copy: the samples
  // are the image's, kept alive by the record), copied to the host and
  // viewed as sampler view h0 (made at once in its own stream: the frame
  // being encoded may be dropped and encoded again).  The resource id, or
  // -errno (latched; nothing stays made).
  func.func private @tex_plane(%r: !llvm.ptr, %px: !llvm.ptr, %w: i64, %h: i64, %stride: i64, %fmt: i64, %h0: i64) -> i64 {
    %gfence = arith.constant -1 : i64   // device-global fence (no ring)
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %zv = llvm.mlir.zero : !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %zv : !llvm.ptr
    %fit = func.call @tex_fits(%r, %w, %h) : (!llvm.ptr, i64, i64) -> i64
    %fits = arith.cmpi eq, %fit, %c0 : i64
    cf.cond_br %fits, ^which, ^out(%fit : i64)
  ^which:
    cf.cond_br %isvk, ^venus, ^virgl
  ^venus:
    // A Venus texture keyed by its view handle (uploaded and complete
    // before this returns); the handle stands for the resource id.
    %vr = llvm.call @vkr_texture(%vk, %h0, %px, %w, %h, %stride, %fmt) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %vok = arith.cmpi eq, %vr, %c0 : i64
    scf.if %vok {
    } else {
      func.call @fail(%r, %vr) : (!llvm.ptr, i64) -> ()
    }
    %vres = arith.select %vok, %h0, %vr : i64
    cf.br ^out(%vres : i64)
  ^virgl:
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    %tgt = layout.constant @PIPE_TEXTURE_2D
    %bind = layout.constant @VIRGL_BIND_SAMPLER_VIEW
    %id = llvm.call @gpu_resource_id() : () -> i64
    %t0 = llvm.call @gpu_resource_create_3d(%id, %tgt, %fmt, %bind, %w, %h) : (i64, i64, i64, i64, i64, i64) -> i64
    %e0 = func.call @check(%r, %t0) : (!llvm.ptr, i64) -> i64
    %ok0 = arith.cmpi eq, %e0, %c0 : i64
    cf.cond_br %ok0, ^attach, ^out(%e0 : i64)
  ^attach:
    %size = arith.muli %stride, %h : i64
    %esz = layout.size @sg
    %ent = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%ent, %c0, %px, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t1 = llvm.call @gpu_resource_attach_backing(%id, %ent, %c1) : (i64, !llvm.ptr, i64) -> i64
    %e1 = func.call @check(%r, %t1) : (!llvm.ptr, i64) -> i64
    %t2 = llvm.call @gpu_ctx_attach_resource(%ctx, %id) : (i64, i64) -> i64
    %e2 = func.call @check(%r, %t2) : (!llvm.ptr, i64) -> i64
    %t3 = llvm.call @gpu_transfer_to_host_3d(%ctx, %id, %c0, %c0, %w, %h, %c0, %stride, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %e3 = func.call @check(%r, %t3) : (!llvm.ptr, i64) -> i64
    %a = func.call @first(%e1, %e2) : (i64, i64) -> i64
    %b = func.call @first(%a, %e3) : (i64, i64) -> i64
    %ok = arith.cmpi eq, %b, %c0 : i64
    cf.cond_br %ok, ^view, ^undo(%b : i64)
  ^view:
    %ve = llvm.call @virgl_new(%c64) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nve = llvm.icmp "eq" %ve, %z : !llvm.ptr
    cf.cond_br %nve, ^oom, ^mkview
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    cf.br ^undo(%enomem : i64)
  ^mkview:
    llvm.call @virgl_sampler_view(%ve, %h0, %id, %fmt) : (!llvm.ptr, i64, i64, i64) -> ()
    %vd = llvm.call @virgl_data(%ve) : (!llvm.ptr) -> !llvm.ptr
    %vn = llvm.call @virgl_bytes(%ve) : (!llvm.ptr) -> i64
    %t4 = llvm.call @gpu_submit_3d(%ctx, %vd, %vn, %c0, %gfence) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @virgl_free(%ve) : (!llvm.ptr) -> ()
    %e4 = func.call @check(%r, %t4) : (!llvm.ptr, i64) -> i64
    %ok4 = arith.cmpi eq, %e4, %c0 : i64
    cf.cond_br %ok4, ^out(%id : i64), ^undo(%e4 : i64)
  ^undo(%ue: i64):
    // The resource made above goes again (with its backing, if any): a
    // failed texture holds nothing on the host.
    %ud = llvm.call @gpu_resource_detach_backing(%id) : (i64) -> i64
    %uu = llvm.call @gpu_resource_unref(%id) : (i64) -> i64
    cf.br ^out(%ue : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // A texture of w x h premultiplied B8G8R8A8 pixels px (stride w * 4)
  // for record e.  0 or -errno.
  func.func private @tex_make(%r: !llvm.ptr, %e: !llvm.ptr, %px: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %fmt = layout.constant @VIRGL_FORMAT_B8G8R8A8_UNORM
    %stride = arith.muli %w, %c4 : i64
    %h0 = func.call @handle(%r) : (!llvm.ptr) -> i64
    %id = func.call @tex_plane(%r, %px, %w, %h, %stride, %fmt, %h0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ok = arith.cmpi sgt, %id, %c0 : i64
    scf.if %ok {
      layout.store %id, %e, @gpur_res::@res : i64, !llvm.ptr
      layout.store %h0, %e, @gpur_res::@handle : i64, !llvm.ptr
      layout.store %c1, %e, @gpur_res::@planes : i64, !llvm.ptr
      layout.store %w, %e, @gpur_res::@w : i64, !llvm.ptr
      layout.store %h, %e, @gpur_res::@h : i64, !llvm.ptr
    }
    %r0 = arith.select %ok, %c0, %id : i64
    return %r0 : i64
  }

  // The three R8 textures of planar Y'CbCr image img (layout/ycbcr.mlir
  // planes) for record e, viewed as handles h, h + 1, h + 2 (Y', Cb, Cr:
  // the ycbcr pipeline's sampler slots 0 .. 2).  0 or -errno.
  func.func private @tex_ycbcr(%r: !llvm.ptr, %e: !llvm.ptr, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r8 = layout.constant @VIRGL_FORMAT_R8_UNORM
    %pl = layout.addr %img, @scene_image::@planes : !llvm.ptr
    %y = layout.load %pl, @ycbcr::@y : !llvm.ptr -> !llvm.ptr
    %cb = layout.load %pl, @ycbcr::@cb : !llvm.ptr -> !llvm.ptr
    %cr = layout.load %pl, @ycbcr::@cr : !llvm.ptr -> !llvm.ptr
    %ys = layout.load %pl, @ycbcr::@ys : !llvm.ptr -> i64
    %cs = layout.load %pl, @ycbcr::@cs : !llvm.ptr -> i64
    %w = layout.load %pl, @ycbcr::@w : !llvm.ptr -> i64
    %h = layout.load %pl, @ycbcr::@h : !llvm.ptr -> i64
    %cw = layout.load %pl, @ycbcr::@cw : !llvm.ptr -> i64
    %ch = layout.load %pl, @ycbcr::@ch : !llvm.ptr -> i64
    %hy = func.call @handle(%r) : (!llvm.ptr) -> i64
    %hb = func.call @handle(%r) : (!llvm.ptr) -> i64
    %hr = func.call @handle(%r) : (!llvm.ptr) -> i64
    %iy = func.call @tex_plane(%r, %y, %w, %h, %ys, %r8, %hy) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %okY = arith.cmpi sgt, %iy, %c0 : i64
    cf.cond_br %okY, ^cb, ^out(%iy : i64)
  ^cb:
    layout.store %iy, %e, @gpur_res::@res : i64, !llvm.ptr
    layout.store %hy, %e, @gpur_res::@handle : i64, !llvm.ptr
    layout.store %c1, %e, @gpur_res::@planes : i64, !llvm.ptr
    layout.store %w, %e, @gpur_res::@w : i64, !llvm.ptr
    layout.store %h, %e, @gpur_res::@h : i64, !llvm.ptr
    %ib = func.call @tex_plane(%r, %cb, %cw, %ch, %cs, %r8, %hb) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %okB = arith.cmpi sgt, %ib, %c0 : i64
    cf.cond_br %okB, ^cr, ^out(%ib : i64)
  ^cr:
    %c2 = arith.constant 2 : i64
    layout.store %ib, %e, @gpur_res::@pres[%c0] : i64, !llvm.ptr
    layout.store %c2, %e, @gpur_res::@planes : i64, !llvm.ptr
    %ir = func.call @tex_plane(%r, %cr, %cw, %ch, %cs, %r8, %hr) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %okR = arith.cmpi sgt, %ir, %c0 : i64
    cf.cond_br %okR, ^done, ^out(%ir : i64)
  ^done:
    %c3 = arith.constant 3 : i64
    layout.store %ir, %e, @gpur_res::@pres[%c1] : i64, !llvm.ptr
    layout.store %c3, %e, @gpur_res::@planes : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // The texture record of scene image img, made when missing: its
  // textures created with img's samples as their backing and copied
  // to the host.  The record holds a reference to img, so the samples
  // backing the textures outlive every scene using them.  Null when out
  // of memory or the textures could not be made (latched: the frame
  // fails, and the next one tries again; no record is left without its
  // textures).
  func.func private @image_rec(%r: !llvm.ptr, %img: !llvm.ptr) -> !llvm.ptr {
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %key = llvm.ptrtoint %img : !llvm.ptr to i64
    %e0 = func.call @res_find(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %hit = llvm.icmp "ne" %e0, %z : !llvm.ptr
    cf.cond_br %hit, ^have(%e0 : !llvm.ptr), ^make
  ^make:
    %e = func.call @res_add(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %ne = llvm.icmp "eq" %e, %z : !llvm.ptr
    cf.cond_br %ne, ^oom, ^build
  ^build:
    llvm.call @scene_image_retain(%img) : (!llvm.ptr) -> ()
    layout.store %img, %e, @gpur_res::@img : !llvm.ptr, !llvm.ptr
    %fmt = layout.load %img, @scene_image::@format : !llvm.ptr -> i64
    %planar = layout.constant @SCENE_IMAGE_YCBCR
    %isp = arith.cmpi eq, %fmt, %planar : i64
    %rc = scf.if %isp -> (i64) {
      %x = func.call @tex_ycbcr(%r, %e, %img) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
      %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
      %hdr = layout.size @scene_image
      %px = llvm.getelementptr %img[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = func.call @tex_make(%r, %e, %px, %w, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    %c0 = arith.constant 0 : i64
    %built = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %built, ^have(%e : !llvm.ptr), ^undo
  ^undo:
    func.call @planes_free(%r, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @res_unadd(%r, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    return %z : !llvm.ptr
  ^have(%rec: !llvm.ptr):
    return %rec : !llvm.ptr
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    return %z : !llvm.ptr
  }

  // The texture of scene image img (cached while frames use it): its view
  // handle (a planar image's luma view, its chroma views following), or 0
  // (error latched), and 1 when its texels are encoded linear
  // premultiplied values (a render-target texture, @rt_rec), else 0
  // (encoded premultiplied texels): the image shader's a.x (@tex_quad).
  func.func private @image_tex(%r: !llvm.ptr, %img: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rec = func.call @image_rec(%r, %img) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %rec, %z : !llvm.ptr
    cf.cond_br %none, ^out(%c0, %c0 : i64, i64), ^have
  ^have:
    func.call @touch(%r, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    %hd = layout.load %rec, @gpur_res::@handle : !llvm.ptr -> i64
    %rt = layout.load %rec, @gpur_res::@rt : !llvm.ptr -> i64
    %isrt = arith.cmpi ne, %rt, %c0 : i64
    %lin = arith.select %isrt, %c1, %c0 : i64
    cf.br ^out(%hd, %lin : i64, i64)
  ^out(%v: i64, %l: i64):
    return %v, %l : i64, i64
  }

  // Marks record e used by the next frame (gpur_render numbers it
  // @frame + 1), so that frame's eviction keeps it.
  func.func private @touch_next(%r: !llvm.ptr, %e: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %fr = layout.load %r, @gpur::@frame : !llvm.ptr -> i64
    %fr1 = arith.addi %fr, %c1 : i64
    layout.store %fr1, %e, @gpur_res::@frame : i64, !llvm.ptr
    return
  }

  func.func @gpur_image_keep(%r: !llvm.ptr, %img: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %key = llvm.ptrtoint %img : !llvm.ptr to i64
    %e = func.call @res_find(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %hit = llvm.icmp "ne" %e, %z : !llvm.ptr
    scf.if %hit {
      func.call @touch_next(%r, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // The texture of shadow command c: the blurred image render/frame.mlir
  // computes for the CPU renderer (render_shadow_image: CPU
  // preprocessing, GPU rasterisation), cached by the shadow's parameters
  // (bounds, rect, radius, blur radius, colour) for as long as frames
  // draw it.  View handle, or 0 (error latched; a texture that could not
  // be made leaves no record).
  func.func private @shadow_tex(%r: !llvm.ptr, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %color = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %key, %geo, %radb = func.call @shadow_key(%c) : (!llvm.ptr) -> (i64, i64, i64)
    %e0 = func.call @res_find(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %hit0 = llvm.icmp "ne" %e0, %z : !llvm.ptr
    %hit = scf.if %hit0 -> (i1) {
      %p0 = layout.load %e0, @gpur_res::@params[%c0] : !llvm.ptr -> i64
      %p1 = layout.load %e0, @gpur_res::@params[%c1] : !llvm.ptr -> i64
      %p2 = layout.load %e0, @gpur_res::@params[%c2] : !llvm.ptr -> i64
      %a0 = arith.cmpi eq, %p0, %geo : i64
      %a1 = arith.cmpi eq, %p1, %radb : i64
      %a2 = arith.cmpi eq, %p2, %color : i64
      %a01 = arith.andi %a0, %a1 : i1
      %a = arith.andi %a01, %a2 : i1
      scf.yield %a : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    cf.cond_br %hit, ^have(%e0 : !llvm.ptr), ^collide
  ^collide:
    // A different shadow with this key (hash collision): no texture this
    // frame; the CPU renderer draws it (gpur_render fails with -EEXIST).
    cf.cond_br %hit0, ^exists, ^make
  ^make:
    %img = llvm.call @render_shadow_image(%c) : (!llvm.ptr) -> !llvm.ptr
    %ni = llvm.icmp "eq" %img, %z : !llvm.ptr
    cf.cond_br %ni, ^oom, ^add
  ^add:
    %e = func.call @res_add(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %ne = llvm.icmp "eq" %e, %z : !llvm.ptr
    cf.cond_br %ne, ^oom_img(%img : !llvm.ptr), ^build
  ^build:
    layout.store %img, %e, @gpur_res::@img : !llvm.ptr, !llvm.ptr
    layout.store %geo, %e, @gpur_res::@params[%c0] : i64, !llvm.ptr
    layout.store %radb, %e, @gpur_res::@params[%c1] : i64, !llvm.ptr
    layout.store %color, %e, @gpur_res::@params[%c2] : i64, !llvm.ptr
    %iw = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
    %ih = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
    %hdr = layout.size @scene_image
    %px = llvm.getelementptr %img[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rc = func.call @tex_make(%r, %e, %px, %iw, %ih) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %built = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %built, ^have(%e : !llvm.ptr), ^undo(%e : !llvm.ptr)
  ^undo(%eu: !llvm.ptr):
    // No texture (latched): the record goes, the next frame tries again.
    func.call @res_unadd(%r, %eu) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^have(%rec: !llvm.ptr):
    func.call @touch(%r, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    %hd = layout.load %rec, @gpur_res::@handle : !llvm.ptr -> i64
    return %hd : i64
  ^exists:
    %eexist = arith.constant -17 : i64
    func.call @fail(%r, %eexist) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  ^oom_img(%i2: !llvm.ptr):
    llvm.call @scene_image_release(%i2) : (!llvm.ptr) -> ()
    cf.br ^oom
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  // The texture view of scene image img for the command being drawn and
  // its linear flag (@image_tex): the count pass resolves them into
  // @jview and @jlin, which its job keeps; a fill range takes the job's.
  func.func private @image_view(%r: !llvm.ptr, %img: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %fill = layout.load %r, @gpur::@fill : !llvm.ptr -> i64
    %isfill = arith.cmpi ne, %fill, %c0 : i64
    %v, %l = scf.if %isfill -> (i64, i64) {
      %j = layout.load %r, @gpur::@jview : !llvm.ptr -> i64
      %jl = layout.load %r, @gpur::@jlin : !llvm.ptr -> i64
      scf.yield %j, %jl : i64, i64
    } else {
      %t, %tl = func.call @image_tex(%r, %img) : (!llvm.ptr, !llvm.ptr) -> (i64, i64)
      layout.store %t, %r, @gpur::@jview : i64, !llvm.ptr
      layout.store %tl, %r, @gpur::@jlin : i64, !llvm.ptr
      scf.yield %t, %tl : i64, i64
    }
    return %v, %l : i64, i64
  }

  // The texture view of shadow command c, as @image_view (@shadow_tex).
  func.func private @shadow_view(%r: !llvm.ptr, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %fill = layout.load %r, @gpur::@fill : !llvm.ptr -> i64
    %isfill = arith.cmpi ne, %fill, %c0 : i64
    %v = scf.if %isfill -> (i64) {
      %j = layout.load %r, @gpur::@jview : !llvm.ptr -> i64
      scf.yield %j : i64
    } else {
      %t = func.call @shadow_tex(%r, %c) : (!llvm.ptr, !llvm.ptr) -> i64
      layout.store %t, %r, @gpur::@jview : i64, !llvm.ptr
      scf.yield %t : i64
    }
    return %v : i64
  }

  //===-- glyph atlas -----------------------------------------------------===//
  //
  // Two GPUR_ATLAS x GPUR_ATLAS textures hold the glyph masks frames draw:
  // R8 grayscale coverage, and subpixel (LCD) coverage with one channel
  // per stripe in B8G8R8A8 texels (an RGB page with an unused fourth byte:
  // the sampled format the renderer already requires, and 4-byte texel
  // rows keep the host's unpack alignment; render/glyphoutline.mlir's
  // masks are R, G, B bytes in both stripe orders).  Masks are packed in
  // shelves (left to right, a new shelf below the tallest mask of the
  // current one when a mask does not fit), keyed by the glyph atlas key
  // of render/glyphrun.mlir (glyph, size, font).  A mask is uploaded once
  // (RESOURCE_INLINE_WRITE in the frame's stream, before the draws using
  // it).  When a texture is full the frame fails with -ENOSPC after
  // resetting the atlases, and gpur_render encodes it once more into the
  // empty atlases.

  func.func private @atlas_reset(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %zv = llvm.mlir.zero : !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %zv : !llvm.ptr
    scf.if %isvk {
      llvm.call @vkr_stage_reset(%vk) : (!llvm.ptr) -> ()
    }
    scf.for %i = %c0 to %c2 step %c1 : i64 {
      %a = layout.addr %r, @gpur::@atlas[%i] : !llvm.ptr
      %m = layout.load %a, @gpur_atlas::@map : !llvm.ptr -> !llvm.ptr
      llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
      %n = llvm.call @hm_create(%c64) : (i64) -> !llvm.ptr
      layout.store %n, %a, @gpur_atlas::@map : !llvm.ptr, !llvm.ptr
      layout.store %c0, %a, @gpur_atlas::@x : i64, !llvm.ptr
      layout.store %c0, %a, @gpur_atlas::@y : i64, !llvm.ptr
      layout.store %c0, %a, @gpur_atlas::@row : i64, !llvm.ptr
    }
    return
  }

  // Place of a w x h mask in atlas a: x | y << 16, or -ENOSPC.
  func.func private @atlas_place(%a: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %enospc = arith.constant -28 : i64
    %side = layout.constant @GPUR_ATLAS
    %x = layout.load %a, @gpur_atlas::@x : !llvm.ptr -> i64
    %y = layout.load %a, @gpur_atlas::@y : !llvm.ptr -> i64
    %row = layout.load %a, @gpur_atlas::@row : !llvm.ptr -> i64
    // Nearest sampling at texel centres reads no neighbour: masks are
    // placed edge to edge.
    %xe = arith.addi %x, %w : i64
    %fits = arith.cmpi ule, %xe, %side : i64
    %nx = arith.select %fits, %x, %c0 : i64
    %ny0 = arith.addi %y, %row : i64
    %ny = arith.select %fits, %y, %ny0 : i64
    %nrow = arith.select %fits, %row, %c0 : i64
    %ye = arith.addi %ny, %h : i64
    %wide = arith.cmpi ule, %w, %side : i64
    %tall = arith.cmpi ule, %ye, %side : i64
    %ok = arith.andi %wide, %tall : i1
    cf.cond_br %ok, ^take, ^full
  ^take:
    %x2 = arith.addi %nx, %w : i64
    %row2 = arith.maxsi %nrow, %h : i64
    layout.store %x2, %a, @gpur_atlas::@x : i64, !llvm.ptr
    layout.store %ny, %a, @gpur_atlas::@y : i64, !llvm.ptr
    layout.store %row2, %a, @gpur_atlas::@row : i64, !llvm.ptr
    %ys = arith.shli %ny, %c16 : i64
    %p = arith.ori %nx, %ys : i64
    return %p : i64
  ^full:
    return %enospc : i64
  }

  // Uploads mask m (w x h) at (ax, ay) of atlas a in the frame's stream:
  // an R8 mask as it is, a subpixel mask (R, G, B bytes per pixel)
  // repacked into B8G8R8A8 texels.  -ENOMEM is latched when the scratch
  // buffer for the repacked copy cannot grow.
  func.func private @atlas_upload(%r: !llvm.ptr, %a: !llvm.ptr, %lcd: i1, %m: !llvm.ptr, %ax: i64, %ay: i64, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %px = layout.load %m, @glyph_mask::@px : !llvm.ptr -> !llvm.ptr
    %stride = layout.load %m, @glyph_mask::@stride : !llvm.ptr -> i64
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %ares = layout.load %a, @gpur_atlas::@res : !llvm.ptr -> i64
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %zv = llvm.mlir.zero : !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %zv : !llvm.ptr
    cf.cond_br %lcd, ^lcd, ^gray
  ^gray:
    %hm1 = arith.subi %h, %c1 : i64
    %rows = arith.muli %hm1, %stride : i64
    %bytes = arith.addi %rows, %w : i64
    scf.if %isvk {
      // Staged in the Venus frame arena (view 14: the grayscale atlas).
      %hg = arith.constant 14 : i64
      %x = llvm.call @vkr_atlas_write(%vk, %hg, %ax, %ay, %w, %h, %stride, %px, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %xok = arith.cmpi eq, %x, %c0 : i64
      scf.if %xok {
      } else {
        func.call @fail(%r, %x) : (!llvm.ptr, i64) -> ()
      }
    } else {
      llvm.call @virgl_inline_write(%enc, %ares, %ax, %ay, %w, %h, %stride, %px, %bytes) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    }
    return
  ^lcd:
    // Repacked in the renderer's scratch buffer (@lcd_buf, grown to the
    // largest mask so far: no allocation per glyph).
    %row4 = arith.muli %w, %c4 : i64
    %n4 = arith.muli %row4, %h : i64
    %cap = layout.load %r, @gpur::@lcd_cap : !llvm.ptr -> i64
    %small = arith.cmpi ugt, %n4, %cap : i64
    %z = llvm.mlir.zero : !llvm.ptr
    cf.cond_br %small, ^grow, ^have
  ^grow:
    %old = layout.load %r, @gpur::@lcd_buf : !llvm.ptr -> !llvm.ptr
    %hold = llvm.icmp "ne" %old, %z : !llvm.ptr
    scf.if %hold {
      llvm.call @free(%old) : (!llvm.ptr) -> ()
    }
    %dbl = arith.muli %cap, %c2 : i64
    %ncap = arith.maxui %dbl, %n4 : i64
    %nb = llvm.call @alloc(%ncap) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nb, %z : !llvm.ptr
    %kcap = arith.select %none, %c0, %ncap : i64
    layout.store %nb, %r, @gpur::@lcd_buf : !llvm.ptr, !llvm.ptr
    layout.store %kcap, %r, @gpur::@lcd_cap : i64, !llvm.ptr
    cf.cond_br %none, ^oom, ^have
  ^have:
    %buf = layout.load %r, @gpur::@lcd_buf : !llvm.ptr -> !llvm.ptr
    cf.br ^pack
  ^pack:
    %opaque = arith.constant -16777216 : i32
    %c8 = arith.constant 8 : i32
    %c16 = arith.constant 16 : i32
    scf.for %y = %c0 to %h step %c1 : i64 {
      %so = arith.muli %y, %stride : i64
      %src = llvm.getelementptr %px[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %do = arith.muli %y, %w : i64
      scf.for %x = %c0 to %w step %c1 : i64 {
        %i = arith.muli %x, %c3 : i64
        %i1 = arith.addi %i, %c1 : i64
        %i2 = arith.addi %i, %c2 : i64
        %pr = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pg = llvm.getelementptr %src[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pb = llvm.getelementptr %src[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %vr8 = llvm.load %pr : !llvm.ptr -> i8
        %vg8 = llvm.load %pg : !llvm.ptr -> i8
        %vb8 = llvm.load %pb : !llvm.ptr -> i8
        %vr = arith.extui %vr8 : i8 to i32
        %vg = arith.extui %vg8 : i8 to i32
        %vb = arith.extui %vb8 : i8 to i32
        %rs = arith.shli %vr, %c16 : i32
        %gs = arith.shli %vg, %c8 : i32
        %t0 = arith.ori %opaque, %rs : i32
        %t1 = arith.ori %t0, %gs : i32
        %t = arith.ori %t1, %vb : i32
        %di = arith.addi %do, %x : i64
        %dp = llvm.getelementptr %buf[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %t, %dp : i32, !llvm.ptr
      }
    }
    scf.if %isvk {
      // Staged in the Venus frame arena (view 16: the subpixel atlas).
      %hl = arith.constant 16 : i64
      %x = llvm.call @vkr_atlas_write(%vk, %hl, %ax, %ay, %w, %h, %row4, %buf, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %xok = arith.cmpi eq, %x, %c0 : i64
      scf.if %xok {
      } else {
        func.call @fail(%r, %x) : (!llvm.ptr, i64) -> ()
      }
    } else {
      llvm.call @virgl_inline_write(%enc, %ares, %ax, %ay, %w, %h, %row4, %buf, %n4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    }
    return
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    return
  }

  // The quad of a w x h glyph mask placed at `place` (x | y << 16) of the
  // atlas of the frame's mask format, at (dx, dy) in the current text
  // colour: the mask pipeline for grayscale masks, the subpixel pipeline
  // (per-channel coverage, dual-source blend) for LCD masks.
  func.func private @glyph_quad(%r: !llvm.ptr, %place: i64, %w: i64, %h: i64, %dx: i64, %dy: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %m16 = arith.constant 65535 : i64
    %fmt = layout.load %r, @gpur::@lcd : !llvm.ptr -> i64
    %lcd = arith.cmpi ne, %fmt, %c0 : i64
    %ax = arith.andi %place, %m16 : i64
    %ay = arith.shrui %place, %c16 : i64
    %side = layout.constant @GPUR_ATLAS
    %sf = func.call @f(%side) : (i64) -> f32
    %axe = arith.addi %ax, %w : i64
    %aye = arith.addi %ay, %h : i64
    %fax = func.call @f(%ax) : (i64) -> f32
    %fay = func.call @f(%ay) : (i64) -> f32
    %faxe = func.call @f(%axe) : (i64) -> f32
    %faye = func.call @f(%aye) : (i64) -> f32
    %u0 = arith.divf %fax, %sf : f32
    %v0 = arith.divf %fay, %sf : f32
    %u1 = arith.divf %faxe, %sf : f32
    %v1 = arith.divf %faye, %sf : f32
    %xe = arith.addi %dx, %w : i64
    %ye = arith.addi %dy, %h : i64
    %fx0 = func.call @f(%dx) : (i64) -> f32
    %fy0 = func.call @f(%dy) : (i64) -> f32
    %fx1 = func.call @f(%xe) : (i64) -> f32
    %fy1 = func.call @f(%ye) : (i64) -> f32
    %color = layout.load %r, @gpur::@color : !llvm.ptr -> i64
    // The mask pipelines take no parameters: zeros, so the vertex bytes
    // are a function of the glyph alone.
    %par = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
    %zp = arith.constant 0.0 : f32
    func.call @par8(%par, %zp, %zp, %zp, %zp, %zp, %zp, %zp, %zp) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
    %pmask = arith.constant 5 : i64
    %plcd = arith.constant 6 : i64
    %pipe = arith.select %lcd, %plcd, %pmask : i64
    %vgray = arith.constant 14 : i64
    %vlcd = arith.constant 16 : i64
    %view = arith.select %lcd, %vlcd, %vgray : i64
    %samp = arith.constant 13 : i64
    func.call @quad(%r, %pipe, %view, %samp, %fx0, %fy0, %fx1, %fy1, %u0, %v0, %u1, %v1, %color, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, f32, f32, f32, f32, i64, !llvm.ptr) -> ()
    return
  }

  // Records a glyph of the text command being counted (@gpur_glyph) for
  // its fill; -ENOMEM is latched when the records cannot grow.
  func.func private @glyph_record(%r: !llvm.ptr, %place: i64, %w: i64, %h: i64, %dx: i64, %dy: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c256 = arith.constant 256 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %gsz = layout.size @gpur_glyph
    %n = layout.load %r, @gpur::@nglyphs : !llvm.ptr -> i64
    %cap = layout.load %r, @gpur::@glyphs_cap : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %cap : i64
    cf.cond_br %full, ^grow, ^put
  ^grow:
    %dbl = arith.muli %cap, %c2 : i64
    %ncap = arith.maxui %dbl, %c256 : i64
    %nb = arith.muli %ncap, %gsz : i64
    %nl = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nl, %z : !llvm.ptr
    cf.cond_br %none, ^oom, ^copy
  ^copy:
    %ol = layout.load %r, @gpur::@glyphs : !llvm.ptr -> !llvm.ptr
    %ob = arith.muli %n, %gsz : i64
    %d = llvm.call @memcpy(%nl, %ol, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%ol) : (!llvm.ptr) -> ()
    layout.store %nl, %r, @gpur::@glyphs : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %r, @gpur::@glyphs_cap : i64, !llvm.ptr
    cf.br ^put
  ^put:
    %gs = layout.load %r, @gpur::@glyphs : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %n, %gsz : i64
    %g = llvm.getelementptr %gs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %place, %g, @gpur_glyph::@place : i64, !llvm.ptr
    layout.store %w, %g, @gpur_glyph::@w : i64, !llvm.ptr
    layout.store %h, %g, @gpur_glyph::@h : i64, !llvm.ptr
    layout.store %dx, %g, @gpur_glyph::@dx : i64, !llvm.ptr
    layout.store %dy, %g, @gpur_glyph::@dy : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %r, @gpur::@nglyphs : i64, !llvm.ptr
    return
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    return
  }

  // text_layout_glyphs callback of the count pass: the glyph's mask
  // (uploaded on first use into the atlas of the frame's mask format),
  // recorded for the fill (@glyph_record) and counted as its quad
  // (@glyph_quad).
  func.func private @glyph_cb(%r: !llvm.ptr, %key: i64, %m: !llvm.ptr, %dx: i64, %dy: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m16 = arith.constant 65535 : i64
    %w = layout.load %m, @glyph_mask::@w : !llvm.ptr -> i64
    %h = layout.load %m, @glyph_mask::@h : !llvm.ptr -> i64
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %some = arith.andi %wp, %hp : i1
    scf.if %some {
      %fmt = layout.load %r, @gpur::@lcd : !llvm.ptr -> i64
      %lcd = arith.cmpi ne, %fmt, %c0 : i64
      %gi = layout.constant @GPUR_ATLAS_GRAY
      %li = layout.constant @GPUR_ATLAS_LCD
      %ai = arith.select %lcd, %li, %gi : i64
      %a = layout.addr %r, @gpur::@atlas[%ai] : !llvm.ptr
      %am = layout.load %a, @gpur_atlas::@map : !llvm.ptr -> !llvm.ptr
      %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %got = llvm.call @hm_get(%am, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %hit = arith.cmpi eq, %got, %c1 : i64
      %place = scf.if %hit -> (i64) {
        %v = llvm.load %out : !llvm.ptr -> i64
        scf.yield %v : i64
      } else {
        %p = func.call @atlas_place(%a, %w, %h) : (!llvm.ptr, i64, i64) -> i64
        %placed = arith.cmpi sge, %p, %c0 : i64
        %pk = scf.if %placed -> (i64) {
          // A mask the map cannot hold would be placed again by every
          // frame until the atlas fills: the frame fails instead.
          %pr = llvm.call @hm_put(%am, %key, %p) : (!llvm.ptr, i64, i64) -> i64
          %kept = arith.cmpi sge, %pr, %c0 : i64
          %enomem = arith.constant -12 : i64
          scf.if %kept {
            %ax = arith.andi %p, %m16 : i64
            %ay = arith.shrui %p, %c16 : i64
            func.call @atlas_upload(%r, %a, %lcd, %m, %ax, %ay, %w, %h) : (!llvm.ptr, !llvm.ptr, i1, !llvm.ptr, i64, i64, i64, i64) -> ()
          } else {
            func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
          }
          %pv = arith.select %kept, %p, %enomem : i64
          scf.yield %pv : i64
        } else {
          func.call @fail(%r, %p) : (!llvm.ptr, i64) -> ()
          scf.yield %p : i64
        }
        scf.yield %pk : i64
      }
      %ok = arith.cmpi sge, %place, %c0 : i64
      scf.if %ok {
        func.call @glyph_record(%r, %place, %w, %h, %dx, %dy) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
        func.call @glyph_quad(%r, %place, %w, %h, %dx, %dy) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      }
    }
    return
  }

  // text_layout_select_rects callback: a selection rectangle in the
  // current colour.
  func.func private @sel_cb(%r: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %zf = arith.constant 0.0 : f32
    %par = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
    func.call @par8(%par, %zf, %zf, %zf, %zf, %zf, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
    %color = layout.load %r, @gpur::@color : !llvm.ptr -> i64
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    func.call @box(%r, %c0, %x, %y, %xe, %ye, %color, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
    return
  }

  //===-- scene commands --------------------------------------------------===//

  // Stores f32 values into par[0..8).
  func.func private @par8(%par: !llvm.ptr, %a0: f32, %a1: f32, %a2: f32, %a3: f32, %b0: f32, %b1: f32, %b2: f32, %b3: f32) {
    llvm.store %a0, %par : f32, !llvm.ptr
    %p1 = llvm.getelementptr %par[1] : (!llvm.ptr) -> !llvm.ptr, f32
    %p2 = llvm.getelementptr %par[2] : (!llvm.ptr) -> !llvm.ptr, f32
    %p3 = llvm.getelementptr %par[3] : (!llvm.ptr) -> !llvm.ptr, f32
    %p4 = llvm.getelementptr %par[4] : (!llvm.ptr) -> !llvm.ptr, f32
    %p5 = llvm.getelementptr %par[5] : (!llvm.ptr) -> !llvm.ptr, f32
    %p6 = llvm.getelementptr %par[6] : (!llvm.ptr) -> !llvm.ptr, f32
    %p7 = llvm.getelementptr %par[7] : (!llvm.ptr) -> !llvm.ptr, f32
    llvm.store %a1, %p1 : f32, !llvm.ptr
    llvm.store %a2, %p2 : f32, !llvm.ptr
    llvm.store %a3, %p3 : f32, !llvm.ptr
    llvm.store %b0, %p4 : f32, !llvm.ptr
    llvm.store %b1, %p5 : f32, !llvm.ptr
    llvm.store %b2, %p6 : f32, !llvm.ptr
    llvm.store %b3, %p7 : f32, !llvm.ptr
    return
  }

  // Edge from (xa, ya) to (xb, yb) of a triangle with orientation sign s
  // (+1 / -1): (n.x, n.y, c) of the signed distance n . p + c, positive
  // inside, in pixels.
  func.func private @edge(%xa: i64, %ya: i64, %xb: i64, %yb: i64, %s: f64) -> (f32, f32, f32) {
    %fxa = arith.sitofp %xa : i64 to f64
    %fya = arith.sitofp %ya : i64 to f64
    %fxb = arith.sitofp %xb : i64 to f64
    %fyb = arith.sitofp %yb : i64 to f64
    %a = arith.subf %fya, %fyb : f64
    %b = arith.subf %fxb, %fxa : f64
    %t0 = arith.mulf %fxa, %fyb : f64
    %t1 = arith.mulf %fxb, %fya : f64
    %c = arith.subf %t0, %t1 : f64
    %aa = arith.mulf %a, %a : f64
    %bb = arith.mulf %b, %b : f64
    %l2 = arith.addf %aa, %bb : f64
    %l = math.sqrt %l2 : f64
    %sl = arith.divf %s, %l : f64
    %na = arith.mulf %a, %sl : f64
    %nb = arith.mulf %b, %sl : f64
    %nc = arith.mulf %c, %sl : f64
    %ra = arith.truncf %na : f64 to f32
    %rb = arith.truncf %nb : f64 to f32
    %rc = arith.truncf %nc : f64 to f32
    return %ra, %rb, %rc : f32, f32, f32
  }

  // The clip entry of clip push c (kind 9; shape 2 round rect, 3 disc, 4
  // triangle in its colour word) inside the current entry: the current
  // entry's slots plus one for c, with the coverage rule of the CPU
  // renderer's clip masks (render/canvas.mlir canvas_clip_shape: the
  // shape's own anti-aliased coverage, nested clips multiplied).  The
  // scene nests clips at most GPUR_CLIP_SLOTS deep, so a slot is free.
  // Its index, or 0 (no clip; error latched) when out of memory.
  func.func private @clip_add(%r: !llvm.ptr, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %entry = layout.constant @GPUR_CLIP_ENTRY
    %words = layout.constant @GPUR_CLIP_WORDS
    %slots = layout.constant @GPUR_CLIP_SLOTS
    %esz = arith.muli %entry, %c8 : i64
    %n = layout.load %r, @gpur::@nclips : !llvm.ptr -> i64
    %cap = layout.load %r, @gpur::@clips_cap : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %cap : i64
    cf.cond_br %full, ^grow, ^put
  ^grow:
    %dbl = arith.muli %cap, %c2 : i64
    %ncap = arith.maxui %dbl, %c4 : i64
    %nb = arith.muli %ncap, %esz : i64
    %nl = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nl, %z : !llvm.ptr
    cf.cond_br %none, ^oom, ^copy
  ^copy:
    %ol = layout.load %r, @gpur::@clips : !llvm.ptr -> !llvm.ptr
    %ob = arith.muli %n, %esz : i64
    %d = llvm.call @memcpy(%nl, %ol, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%ol) : (!llvm.ptr) -> ()
    layout.store %nl, %r, @gpur::@clips : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %r, @gpur::@clips_cap : i64, !llvm.ptr
    cf.br ^put
  ^put:
    %l = layout.load %r, @gpur::@clips : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %n, %esz : i64
    %e = llvm.getelementptr %l[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cur = layout.load %r, @gpur::@cur_clip : !llvm.ptr -> i64
    %co = arith.muli %cur, %esz : i64
    %ce = llvm.getelementptr %l[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%e, %ce, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // The first inactive slot (slots fill in nesting order).
    %c7 = arith.constant 7 : i64
    %used = scf.for %k = %c0 to %slots step %c1 iter_args(%u = %c0) -> (i64) : i64 {
      %ko = arith.muli %k, %words : i64
      %ki = arith.addi %ko, %c7 : i64
      %kp = llvm.getelementptr %e[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kw = llvm.load %kp : !llvm.ptr -> i64
      %on = arith.cmpi ne, %kw, %c0 : i64
      %u1 = arith.addi %u, %c1 : i64
      %un = arith.select %on, %u1, %u : i64
      scf.yield %un : i64
    }
    %so = arith.muli %used, %words : i64
    %slot = llvm.getelementptr %e[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %f = llvm.alloca %words x f32 : (i64) -> !llvm.ptr
    %zf = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %half = arith.constant 0.5 : f32
    scf.for %i = %c0 to %words step %c1 : i64 {
      %fp = llvm.getelementptr %f[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %zf, %fp : f32, !llvm.ptr
    }
    %shape = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %p0 = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %p1 = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %p2 = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %p3 = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    %p4 = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %p5 = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
    %f1 = llvm.getelementptr %f[1] : (!llvm.ptr) -> !llvm.ptr, f32
    %f2 = llvm.getelementptr %f[2] : (!llvm.ptr) -> !llvm.ptr, f32
    %f3 = llvm.getelementptr %f[3] : (!llvm.ptr) -> !llvm.ptr, f32
    %f4 = llvm.getelementptr %f[4] : (!llvm.ptr) -> !llvm.ptr, f32
    %f5 = llvm.getelementptr %f[5] : (!llvm.ptr) -> !llvm.ptr, f32
    %f6 = llvm.getelementptr %f[6] : (!llvm.ptr) -> !llvm.ptr, f32
    %istri = arith.cmpi eq, %shape, %c4 : i64
    scf.if %istri {
      %ax = arith.subi %p2, %p0 : i64
      %ay = arith.subi %p3, %p1 : i64
      %bx = arith.subi %p4, %p0 : i64
      %by = arith.subi %p5, %p1 : i64
      %d0 = arith.muli %ax, %by : i64
      %d1 = arith.muli %ay, %bx : i64
      %det = arith.subi %d0, %d1 : i64
      %neg = arith.cmpi slt, %det, %c0 : i64
      %pone = arith.constant 1.0 : f64
      %mone = arith.constant -1.0 : f64
      %sg = arith.select %neg, %mone, %pone : f64
      %e0:3 = func.call @edge(%p0, %p1, %p2, %p3, %sg) : (i64, i64, i64, i64, f64) -> (f32, f32, f32)
      %e1:3 = func.call @edge(%p2, %p3, %p4, %p5, %sg) : (i64, i64, i64, i64, f64) -> (f32, f32, f32)
      %e2:3 = func.call @edge(%p4, %p5, %p0, %p1, %sg) : (i64, i64, i64, i64, f64) -> (f32, f32, f32)
      llvm.store %one, %f6 : f32, !llvm.ptr
      %g8 = llvm.getelementptr %f[8] : (!llvm.ptr) -> !llvm.ptr, f32
      %g9 = llvm.getelementptr %f[9] : (!llvm.ptr) -> !llvm.ptr, f32
      %g10 = llvm.getelementptr %f[10] : (!llvm.ptr) -> !llvm.ptr, f32
      %g12 = llvm.getelementptr %f[12] : (!llvm.ptr) -> !llvm.ptr, f32
      %g13 = llvm.getelementptr %f[13] : (!llvm.ptr) -> !llvm.ptr, f32
      %g14 = llvm.getelementptr %f[14] : (!llvm.ptr) -> !llvm.ptr, f32
      %g16 = llvm.getelementptr %f[16] : (!llvm.ptr) -> !llvm.ptr, f32
      %g17 = llvm.getelementptr %f[17] : (!llvm.ptr) -> !llvm.ptr, f32
      %g18 = llvm.getelementptr %f[18] : (!llvm.ptr) -> !llvm.ptr, f32
      llvm.store %e0#0, %g8 : f32, !llvm.ptr
      llvm.store %e0#1, %g9 : f32, !llvm.ptr
      llvm.store %e0#2, %g10 : f32, !llvm.ptr
      llvm.store %e1#0, %g12 : f32, !llvm.ptr
      llvm.store %e1#1, %g13 : f32, !llvm.ptr
      llvm.store %e1#2, %g14 : f32, !llvm.ptr
      llvm.store %e2#0, %g16 : f32, !llvm.ptr
      llvm.store %e2#1, %g17 : f32, !llvm.ptr
      llvm.store %e2#2, %g18 : f32, !llvm.ptr
    } else {
      // Rounded box: a disc is the box of its centre; a round rect's
      // radius is clamped as canvas_fill_round_rect clamps it.
      %isdisc = arith.cmpi eq, %shape, %c3 : i64
      %mn = arith.minsi %p2, %p3 : i64
      %mh = arith.divsi %mn, %c2 : i64
      %r0 = arith.maxsi %p4, %c0 : i64
      %rrad = arith.minsi %r0, %mh : i64
      %rad = arith.select %isdisc, %p2, %rrad : i64
      %xe = arith.addi %p0, %p2 : i64
      %ye = arith.addi %p1, %p3 : i64
      %lx0 = arith.addi %p0, %rad : i64
      %ly0 = arith.addi %p1, %rad : i64
      %hx0 = arith.subi %xe, %rad : i64
      %hy0 = arith.subi %ye, %rad : i64
      %lx = arith.select %isdisc, %p0, %lx0 : i64
      %ly = arith.select %isdisc, %p1, %ly0 : i64
      %hx = arith.select %isdisc, %p0, %hx0 : i64
      %hy = arith.select %isdisc, %p1, %hy0 : i64
      %flx = func.call @f(%lx) : (i64) -> f32
      %fly = func.call @f(%ly) : (i64) -> f32
      %fhx = func.call @f(%hx) : (i64) -> f32
      %fhy = func.call @f(%hy) : (i64) -> f32
      %fr = func.call @f(%rad) : (i64) -> f32
      %frh = arith.addf %fr, %half : f32
      // A sharp round rect (radius 0) covers its whole box.
      %big = arith.constant 1.0e9 : f32
      %sharp = arith.cmpi eq, %rad, %c0 : i64
      %rr = arith.select %sharp, %big, %frh : f32
      llvm.store %flx, %f : f32, !llvm.ptr
      llvm.store %fly, %f1 : f32, !llvm.ptr
      llvm.store %fhx, %f2 : f32, !llvm.ptr
      llvm.store %fhy, %f3 : f32, !llvm.ptr
      llvm.store %rr, %f4 : f32, !llvm.ptr
      llvm.store %one, %f5 : f32, !llvm.ptr
    }
    %f7 = llvm.getelementptr %f[7] : (!llvm.ptr) -> !llvm.ptr, f32
    llvm.store %one, %f7 : f32, !llvm.ptr
    scf.for %i = %c0 to %words step %c1 : i64 {
      %fp = llvm.getelementptr %f[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %v = llvm.load %fp : !llvm.ptr -> f32
      %b = arith.bitcast %v : f32 to i32
      %w = arith.extui %b : i32 to i64
      %wp = llvm.getelementptr %slot[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %w, %wp : i64, !llvm.ptr
    }
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %r, @gpur::@nclips : i64, !llvm.ptr
    return %n : i64
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  // The draws of scene command c (header of render/scene.mlir for the
  // kinds).  The clip stack holds each open clip's box and the clip entry
  // it replaced.
  func.func private @emit(%r: !llvm.ptr, %c: !llvm.ptr, %stack: !llvm.ptr, %depth: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %zf = arith.constant 0.0 : f32
    %half = arith.constant 0.5 : f32
    %par = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
    func.call @par8(%par, %zf, %zf, %zf, %zf, %zf, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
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
    cf.switch %kind : i64, [
      default: ^done(%depth : i64),
      1: ^rect,
      2: ^rrect,
      3: ^circle,
      4: ^tri,
      5: ^text,
      6: ^line,
      7: ^image,
      8: ^shadow,
      9: ^push,
      10: ^pop
    ]
  ^rect:
    %wp = arith.cmpi sgt, %p2, %c0 : i64
    %hp = arith.cmpi sgt, %p3, %c0 : i64
    %some = arith.andi %wp, %hp : i1
    scf.if %some {
      %xe = arith.addi %p0, %p2 : i64
      %ye = arith.addi %p1, %p3 : i64
      func.call @box(%r, %c0, %p0, %p1, %xe, %ye, %color, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
    }
    cf.br ^done(%depth : i64)
  ^rrect:
    // canvas_fill_round_rect: radius clamped to [0, min(w, h) / 2];
    // coverage clamp(r + 1/2 - |p - clamp(p, lo, hi)|) at pixel centres
    // p, lo/hi the inner rectangle's corners.
    %wp2 = arith.cmpi sgt, %p2, %c0 : i64
    %hp2 = arith.cmpi sgt, %p3, %c0 : i64
    %some2 = arith.andi %wp2, %hp2 : i1
    scf.if %some2 {
      %mn = arith.minsi %p2, %p3 : i64
      %mh = arith.divsi %mn, %c2 : i64
      %r0 = arith.maxsi %p4, %c0 : i64
      %rad = arith.minsi %r0, %mh : i64
      %xe = arith.addi %p0, %p2 : i64
      %ye = arith.addi %p1, %p3 : i64
      %sharp = arith.cmpi eq, %rad, %c0 : i64
      scf.if %sharp {
        func.call @box(%r, %c0, %p0, %p1, %xe, %ye, %color, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
      } else {
        %lx = arith.addi %p0, %rad : i64
        %ly = arith.addi %p1, %rad : i64
        %hx = arith.subi %xe, %rad : i64
        %hy = arith.subi %ye, %rad : i64
        %flx = func.call @f(%lx) : (i64) -> f32
        %fly = func.call @f(%ly) : (i64) -> f32
        %fhx = func.call @f(%hx) : (i64) -> f32
        %fhy = func.call @f(%hy) : (i64) -> f32
        %fr = func.call @f(%rad) : (i64) -> f32
        %frh = arith.addf %fr, %half : f32
        func.call @par8(%par, %flx, %fly, %fhx, %fhy, %frh, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
        func.call @box(%r, %c1, %p0, %p1, %xe, %ye, %color, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
      }
    }
    cf.br ^done(%depth : i64)
  ^circle:
    // canvas_fill_circle: coverage clamp(r + 1/2 - |p - c|) over the
    // centre's box grown by r + 1.
    %pos = arith.cmpi sgt, %p2, %c0 : i64
    scf.if %pos {
      %r1 = arith.addi %p2, %c1 : i64
      %bx0 = arith.subi %p0, %r1 : i64
      %by0 = arith.subi %p1, %r1 : i64
      %bx1 = arith.addi %p0, %r1 : i64
      %by1 = arith.addi %p1, %r1 : i64
      %fcx = func.call @f(%p0) : (i64) -> f32
      %fcy = func.call @f(%p1) : (i64) -> f32
      %fr = func.call @f(%p2) : (i64) -> f32
      %frh = arith.addf %fr, %half : f32
      func.call @par8(%par, %fcx, %fcy, %fcx, %fcy, %frh, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
      func.call @box(%r, %c1, %bx0, %by0, %bx1, %by1, %color, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
    }
    cf.br ^done(%depth : i64)
  ^tri:
    // canvas_fill_triangle: minimum of the three edges' one-pixel ramps,
    // over the vertices' box grown by 1; degenerate triangles draw
    // nothing.
    %ax = arith.subi %p2, %p0 : i64
    %ay = arith.subi %p3, %p1 : i64
    %bx = arith.subi %p4, %p0 : i64
    %by = arith.subi %p5, %p1 : i64
    %d0 = arith.muli %ax, %by : i64
    %d1 = arith.muli %ay, %bx : i64
    %det = arith.subi %d0, %d1 : i64
    %flat = arith.cmpi eq, %det, %c0 : i64
    scf.if %flat {
    } else {
      %neg = arith.cmpi slt, %det, %c0 : i64
      %one = arith.constant 1.0 : f64
      %mone = arith.constant -1.0 : f64
      %s = arith.select %neg, %mone, %one : f64
      %e0:3 = func.call @edge(%p0, %p1, %p2, %p3, %s) : (i64, i64, i64, i64, f64) -> (f32, f32, f32)
      %e1:3 = func.call @edge(%p2, %p3, %p4, %p5, %s) : (i64, i64, i64, i64, f64) -> (f32, f32, f32)
      %e2:3 = func.call @edge(%p4, %p5, %p0, %p1, %s) : (i64, i64, i64, i64, f64) -> (f32, f32, f32)
      func.call @par8(%par, %e0#0, %e0#1, %e0#2, %e1#0, %e1#1, %e1#2, %e2#0, %e2#1) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
      %mnx0 = arith.minsi %p0, %p2 : i64
      %mnx = arith.minsi %mnx0, %p4 : i64
      %mny0 = arith.minsi %p1, %p3 : i64
      %mny = arith.minsi %mny0, %p5 : i64
      %mxx0 = arith.maxsi %p0, %p2 : i64
      %mxx = arith.maxsi %mxx0, %p4 : i64
      %mxy0 = arith.maxsi %p1, %p3 : i64
      %mxy = arith.maxsi %mxy0, %p5 : i64
      %bx0 = arith.subi %mnx, %c1 : i64
      %by0 = arith.subi %mny, %c1 : i64
      %bx1 = arith.addi %mxx, %c1 : i64
      %by1 = arith.addi %mxy, %c1 : i64
      %fx0 = func.call @f(%bx0) : (i64) -> f32
      %fy0 = func.call @f(%by0) : (i64) -> f32
      %fx1 = func.call @f(%bx1) : (i64) -> f32
      %fy1 = func.call @f(%by1) : (i64) -> f32
      // e2.z rides in u (every vertex of the quad carries it).
      %c2p = arith.constant 2 : i64
      func.call @quad(%r, %c2p, %c0, %c0, %fx0, %fy0, %fx1, %fy1, %e2#2, %zf, %e2#2, %zf, %color, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, f32, f32, f32, f32, i64, !llvm.ptr) -> ()
    }
    cf.br ^done(%depth : i64)
  ^text:
    %tl = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    // The selection (bytes [p2, p3), colour p4) behind the glyphs.
    %sel = arith.cmpi slt, %p2, %p3 : i64
    scf.if %sel {
      layout.store %p4, %r, @gpur::@color : i64, !llvm.ptr
      %sfn = work.fn_addr @sel_cb
      %ns = llvm.call @text_layout_select_rects(%tl, %p0, %p1, %p2, %p3, %sfn, %r) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    }
    layout.store %color, %r, @gpur::@color : i64, !llvm.ptr
    // The glyphs: the count pass lays them out (@glyph_cb: masks placed
    // and uploaded, each recorded); a fill range draws the command's
    // records, no layout walk or glyph cache lookup again.
    %fillm = layout.load %r, @gpur::@fill : !llvm.ptr -> i64
    %isfill = arith.cmpi ne, %fillm, %c0 : i64
    scf.if %isfill {
      %gs = layout.load %r, @gpur::@glyphs : !llvm.ptr -> !llvm.ptr
      %g0 = layout.load %r, @gpur::@jg0 : !llvm.ptr -> i64
      %gn = layout.load %r, @gpur::@jgn : !llvm.ptr -> i64
      %ge = arith.addi %g0, %gn : i64
      %gsz = layout.size @gpur_glyph
      scf.for %gi = %g0 to %ge step %c1 : i64 {
        %go = arith.muli %gi, %gsz : i64
        %g = llvm.getelementptr %gs[%go] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %gpl = layout.load %g, @gpur_glyph::@place : !llvm.ptr -> i64
        %gw = layout.load %g, @gpur_glyph::@w : !llvm.ptr -> i64
        %gh = layout.load %g, @gpur_glyph::@h : !llvm.ptr -> i64
        %gdx = layout.load %g, @gpur_glyph::@dx : !llvm.ptr -> i64
        %gdy = layout.load %g, @gpur_glyph::@dy : !llvm.ptr -> i64
        func.call @glyph_quad(%r, %gpl, %gw, %gh, %gdx, %gdy) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      }
    } else {
      %fn = work.fn_addr @glyph_cb
      %z = llvm.mlir.zero : !llvm.ptr
      %fmt = layout.load %r, @gpur::@lcd : !llvm.ptr -> i64
      %rc = llvm.call @text_layout_glyphs(%tl, %p0, %p1, %z, %fmt, %fn, %r) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      func.call @fail(%r, %rc) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^done(%depth : i64)
  ^line:
    // canvas_draw_line (Wu): coverage 1 - |minor-axis distance| from the
    // line through the endpoint pixels' centres, over the endpoints' box
    // grown by one pixel across the major axis.
    %dx = arith.subi %p2, %p0 : i64
    %dy = arith.subi %p3, %p1 : i64
    %adx = math.absi %dx : i64
    %ady = math.absi %dy : i64
    %major = arith.maxsi %adx, %ady : i64
    %ymaj = arith.cmpi sgt, %ady, %adx : i64
    %mz = arith.cmpi eq, %major, %c0 : i64
    %ms = arith.select %mz, %c1, %major : i64
    %fm = func.call @f(%ms) : (i64) -> f32
    %fdx = func.call @f(%dx) : (i64) -> f32
    %fdy = func.call @f(%dy) : (i64) -> f32
    %nfdy = arith.negf %fdy : f32
    %nx = arith.divf %nfdy, %fm : f32
    %ny = arith.divf %fdx, %fm : f32
    %fx = func.call @f(%p0) : (i64) -> f32
    %fy = func.call @f(%p1) : (i64) -> f32
    %cx = arith.addf %fx, %half : f32
    %cy = arith.addf %fy, %half : f32
    func.call @par8(%par, %cx, %cy, %nx, %ny, %zf, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
    %lx0 = arith.minsi %p0, %p2 : i64
    %ly0 = arith.minsi %p1, %p3 : i64
    %lx1a = arith.maxsi %p0, %p2 : i64
    %ly1a = arith.maxsi %p1, %p3 : i64
    %lx1 = arith.addi %lx1a, %c1 : i64
    %ly1 = arith.addi %ly1a, %c1 : i64
    %gx = arith.select %ymaj, %c1, %c0 : i64
    %gy = arith.select %ymaj, %c0, %c1 : i64
    %qx0 = arith.subi %lx0, %gx : i64
    %qy0 = arith.subi %ly0, %gy : i64
    %qx1 = arith.addi %lx1, %gx : i64
    %qy1 = arith.addi %ly1, %gy : i64
    %c3p = arith.constant 3 : i64
    func.call @box(%r, %c3p, %qx0, %qy0, %qx1, %qy1, %color, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
    cf.br ^done(%depth : i64)
  ^image:
    %img = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %z2 = llvm.mlir.zero : !llvm.ptr
    %hasimg = llvm.icmp "ne" %img, %z2 : !llvm.ptr
    %wp3 = arith.cmpi sgt, %p2, %c0 : i64
    %hp3 = arith.cmpi sgt, %p3, %c0 : i64
    %s3 = arith.andi %wp3, %hp3 : i1
    %go = arith.andi %hasimg, %s3 : i1
    scf.if %go {
      %v, %ilin = func.call @image_view(%r, %img) : (!llvm.ptr, !llvm.ptr) -> (i64, i64)
      %xe = arith.addi %p0, %p2 : i64
      %ye = arith.addi %p1, %p3 : i64
      %ifmt = layout.load %img, @scene_image::@format : !llvm.ptr -> i64
      %planar = layout.constant @SCENE_IMAGE_YCBCR
      %isp = arith.cmpi eq, %ifmt, %planar : i64
      scf.if %isp {
        func.call @ycbcr_quad(%r, %img, %v, %p0, %p1, %xe, %ye, %color) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      } else {
        func.call @tex_quad(%r, %ilin, %v, %p0, %p1, %xe, %ye, %color) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
    }
    cf.br ^done(%depth : i64)
  ^shadow:
    %v2 = func.call @shadow_view(%r, %c) : (!llvm.ptr, !llvm.ptr) -> i64
    %opaque = arith.constant 4294967295 : i64
    %enc = arith.constant 0 : i64
    func.call @tex_quad(%r, %enc, %v2, %x0, %y0, %x1, %y1, %opaque) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    cf.br ^done(%depth : i64)
  ^push:
    // The clip box narrows to the push's bounds (the previous box and
    // clip entry saved); a round rect, disc or triangle clip (shape in
    // the colour word) also adds its slot to a new current clip entry,
    // whose coverage the fragment shaders multiply in.
    %c5s = arith.constant 5 : i64
    %so = arith.muli %depth, %c5s : i64
    %sp = llvm.getelementptr %stack[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %q0 = layout.load %r, @gpur::@cx0 : !llvm.ptr -> i64
    %q1 = layout.load %r, @gpur::@cy0 : !llvm.ptr -> i64
    %q2 = layout.load %r, @gpur::@cx1 : !llvm.ptr -> i64
    %q3 = layout.load %r, @gpur::@cy1 : !llvm.ptr -> i64
    llvm.store %q0, %sp : i64, !llvm.ptr
    %sp1 = llvm.getelementptr %sp[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sp2 = llvm.getelementptr %sp[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %sp3 = llvm.getelementptr %sp[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %q1, %sp1 : i64, !llvm.ptr
    llvm.store %q2, %sp2 : i64, !llvm.ptr
    llvm.store %q3, %sp3 : i64, !llvm.ptr
    %sp4 = llvm.getelementptr %sp[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %qk = layout.load %r, @gpur::@cur_clip : !llvm.ptr -> i64
    llvm.store %qk, %sp4 : i64, !llvm.ptr
    %isshape = arith.cmpi ne, %color, %c1 : i64
    scf.if %isshape {
      %k = func.call @clip_add(%r, %c) : (!llvm.ptr, !llvm.ptr) -> i64
      layout.store %k, %r, @gpur::@cur_clip : i64, !llvm.ptr
    }
    %n0 = arith.maxsi %q0, %x0 : i64
    %n1 = arith.maxsi %q1, %y0 : i64
    %n2 = arith.minsi %q2, %x1 : i64
    %n3 = arith.minsi %q3, %y1 : i64
    layout.store %n0, %r, @gpur::@cx0 : i64, !llvm.ptr
    layout.store %n1, %r, @gpur::@cy0 : i64, !llvm.ptr
    layout.store %n2, %r, @gpur::@cx1 : i64, !llvm.ptr
    layout.store %n3, %r, @gpur::@cy1 : i64, !llvm.ptr
    %dpush = arith.addi %depth, %c1 : i64
    cf.br ^done(%dpush : i64)
  ^pop:
    %open = arith.cmpi sgt, %depth, %c0 : i64
    %dd = arith.subi %depth, %c1 : i64
    %d2 = arith.select %open, %dd, %c0 : i64
    scf.if %open {
      %c5p = arith.constant 5 : i64
      %so2 = arith.muli %d2, %c5p : i64
      %tp = llvm.getelementptr %stack[%so2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %tp1 = llvm.getelementptr %tp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %tp2 = llvm.getelementptr %tp[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %tp3 = llvm.getelementptr %tp[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %t0 = llvm.load %tp : !llvm.ptr -> i64
      %t1 = llvm.load %tp1 : !llvm.ptr -> i64
      %t2 = llvm.load %tp2 : !llvm.ptr -> i64
      %t3 = llvm.load %tp3 : !llvm.ptr -> i64
      layout.store %t0, %r, @gpur::@cx0 : i64, !llvm.ptr
      layout.store %t1, %r, @gpur::@cy0 : i64, !llvm.ptr
      layout.store %t2, %r, @gpur::@cx1 : i64, !llvm.ptr
      layout.store %t3, %r, @gpur::@cy1 : i64, !llvm.ptr
      %tp4 = llvm.getelementptr %tp[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %t4 = llvm.load %tp4 : !llvm.ptr -> i64
      layout.store %t4, %r, @gpur::@cur_clip : i64, !llvm.ptr
    }
    cf.br ^done(%d2 : i64)
  ^done(%nd: i64):
    return %nd : i64
  }

  // A texture (view v; 0 draws nothing) over [x0, x1) x [y0, y1) by the
  // image pipeline, sampled bilinearly (texel centres at pixel centres
  // when the sizes match: canvas_draw_image's mapping), at the opacity
  // of color's alpha (the vertex colour's alpha, which the shader
  // multiplies into the coverage); lin (a.x): 1 when the texels are
  // encoded linear premultiplied values (@image_tex), 0 when encoded
  // premultiplied.
  func.func private @tex_quad(%r: !llvm.ptr, %lin: i64, %v: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %color: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %zf = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %some = arith.cmpi ne, %v, %c0 : i64
    scf.if %some {
      %par = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
      %islin = arith.cmpi ne, %lin, %c0 : i64
      %fl = arith.select %islin, %one, %zf : f32
      func.call @par8(%par, %fl, %zf, %zf, %zf, %zf, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
      %fx0 = func.call @f(%x0) : (i64) -> f32
      %fy0 = func.call @f(%y0) : (i64) -> f32
      %fx1 = func.call @f(%x1) : (i64) -> f32
      %fy1 = func.call @f(%y1) : (i64) -> f32
      %pipe = arith.constant 4 : i64
      %samp = arith.constant 12 : i64
      func.call @quad(%r, %pipe, %v, %samp, %fx0, %fy0, %fx1, %fy1, %zf, %zf, %one, %one, %color, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, f32, f32, f32, f32, i64, !llvm.ptr) -> ()
    }
    return
  }

  // Planar image img (luma view v; 0 draws nothing) converted and scaled
  // over [x0, x1) x [y0, y1) by the ycbcr pipeline at color's alpha: texture coordinates
  // span the luma texture, a = (w, h, 1 / (sx cw), 1 / (sy ch)): luma
  // texel centres to chroma coordinates, b = (Y' offset, Y' scale, chroma
  // scale) of the range: 0, 1, 1 for YCBCR_FULL, 16 / 255, 255 / 219,
  // 255 / 224 for YCBCR_STUDIO.
  func.func private @ycbcr_quad(%r: !llvm.ptr, %img: !llvm.ptr, %v: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %color: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %zf = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %some = arith.cmpi ne, %v, %c0 : i64
    scf.if %some {
      %pl = layout.addr %img, @scene_image::@planes : !llvm.ptr
      %w = layout.load %pl, @ycbcr::@w : !llvm.ptr -> i64
      %h = layout.load %pl, @ycbcr::@h : !llvm.ptr -> i64
      %cw = layout.load %pl, @ycbcr::@cw : !llvm.ptr -> i64
      %ch = layout.load %pl, @ycbcr::@ch : !llvm.ptr -> i64
      %sx = layout.load %pl, @ycbcr::@sx : !llvm.ptr -> i64
      %sy = layout.load %pl, @ycbcr::@sy : !llvm.ptr -> i64
      %range = layout.load %pl, @ycbcr::@range : !llvm.ptr -> i64
      %scw = arith.muli %sx, %cw : i64
      %sch = arith.muli %sy, %ch : i64
      %fw = func.call @f(%w) : (i64) -> f32
      %fh = func.call @f(%h) : (i64) -> f32
      %fscw = func.call @f(%scw) : (i64) -> f32
      %fsch = func.call @f(%sch) : (i64) -> f32
      %icw = arith.divf %one, %fscw : f32
      %ich = arith.divf %one, %fsch : f32
      %studio = layout.constant @YCBCR_STUDIO
      %iss = arith.cmpi eq, %range, %studio : i64
      %soff = arith.constant 0.0627451 : f32
      %sy_ = arith.constant 1.1643836 : f32
      %sc = arith.constant 1.1383929 : f32
      %yoff = arith.select %iss, %soff, %zf : f32
      %ysc = arith.select %iss, %sy_, %one : f32
      %csc = arith.select %iss, %sc, %one : f32
      %par = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
      func.call @par8(%par, %fw, %fh, %icw, %ich, %yoff, %ysc, %csc, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
      %fx0 = func.call @f(%x0) : (i64) -> f32
      %fy0 = func.call @f(%y0) : (i64) -> f32
      %fx1 = func.call @f(%x1) : (i64) -> f32
      %fy1 = func.call @f(%y1) : (i64) -> f32
      %pipe = arith.constant 7 : i64
      %samp = arith.constant 13 : i64
      // The quad's colour channels (unused by the conversion, which takes
      // only the alpha: the opacity) carry the pixel's footprint in luma
      // texture coordinates, (1 / (x1 - x0), 1 / (y1 - y0)): the SPIR-V
      // shader's derivatives (TGSI takes DDX / DDY).
      %c4 = arith.constant 4 : i64
      %col = llvm.alloca %c4 x f32 : (i64) -> !llvm.ptr
      func.call @colour(%col, %color) : (!llvm.ptr, i64) -> ()
      %dxw = arith.subf %fx1, %fx0 : f32
      %dyh = arith.subf %fy1, %fy0 : f32
      %fpx = arith.divf %one, %dxw : f32
      %fpy = arith.divf %one, %dyh : f32
      llvm.store %fpx, %col : f32, !llvm.ptr
      %cg = llvm.getelementptr %col[1] : (!llvm.ptr) -> !llvm.ptr, f32
      llvm.store %fpy, %cg : f32, !llvm.ptr
      func.call @quad_rgba(%r, %pipe, %v, %samp, %fx0, %fy0, %fx1, %fy1, %zf, %zf, %one, %one, %col, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // Key and parameters of shadow command c's texture.
  func.func private @shadow_key(%c: !llvm.ptr) -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %m16 = arith.constant 65535 : i64
    %x = layout.load %c, @scene_cmd::@p0 : !llvm.ptr -> i64
    %y = layout.load %c, @scene_cmd::@p1 : !llvm.ptr -> i64
    %w = layout.load %c, @scene_cmd::@p2 : !llvm.ptr -> i64
    %h = layout.load %c, @scene_cmd::@p3 : !llvm.ptr -> i64
    %rad = layout.load %c, @scene_cmd::@p4 : !llvm.ptr -> i64
    %blur = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
    %color = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %xm = arith.andi %x, %m16 : i64
    %ym = arith.andi %y, %m16 : i64
    %wm = arith.andi %w, %m16 : i64
    %hm = arith.andi %h, %m16 : i64
    %ys = arith.shli %ym, %c16 : i64
    %ws = arith.shli %wm, %c32 : i64
    %hs = arith.shli %hm, %c48 : i64
    %q0 = arith.ori %xm, %ys : i64
    %q1 = arith.ori %q0, %ws : i64
    %geo = arith.ori %q1, %hs : i64
    %rs = arith.shli %blur, %c32 : i64
    %radb = arith.ori %rad, %rs : i64
    %h0 = func.call @mix64(%geo) : (i64) -> i64
    %h1 = arith.xori %h0, %radb : i64
    %h2 = func.call @mix64(%h1) : (i64) -> i64
    %h3 = arith.xori %h2, %color : i64
    %h4 = func.call @mix64(%h3) : (i64) -> i64
    %key = arith.ori %h4, %c1 : i64
    return %key, %geo, %radb : i64, i64, i64
  }

  // Marks the textures of every image and shadow command of scene s used
  // by this frame (also those outside the damage), so eviction keeps
  // exactly what the scene still shows.
  func.func private @touch_scene(%r: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %csz = layout.size @scene_cmd
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %csz : i64
      %c = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
      %isimg = arith.cmpi eq, %kind, %c7 : i64
      %isshadow = arith.cmpi eq, %kind, %c8 : i64
      %img = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
      %ik = llvm.ptrtoint %img : !llvm.ptr to i64
      %sk = scf.if %isshadow -> (i64) {
        %k, %g, %b = func.call @shadow_key(%c) : (!llvm.ptr) -> (i64, i64, i64)
        scf.yield %k : i64
      } else {
        scf.yield %ik : i64
      }
      %any = arith.ori %isimg, %isshadow : i1
      scf.if %any {
        %e = func.call @res_find(%r, %sk) : (!llvm.ptr, i64) -> !llvm.ptr
        %hit = llvm.icmp "ne" %e, %z : !llvm.ptr
        scf.if %hit {
          func.call @touch(%r, %e) : (!llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }
    return
  }

  // Submits the encoded stream synchronously (fenced: returns once the
  // host GPU ran it) and resets the encoder.  0 or -errno.
  func.func private @flush_sync(%r: !llvm.ptr) -> i64 {
    %gfence = arith.constant -1 : i64   // device-global fence (no ring)
    %c0 = arith.constant 0 : i64
    %ok_nodata = arith.constant 4352 : i64
    // The Venus backend submits its own streams.
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %zv = llvm.mlir.zero : !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %zv : !llvm.ptr
    cf.cond_br %isvk, ^none, ^virgl
  ^none:
    return %c0 : i64
  ^virgl:
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    %e = llvm.call @virgl_error(%enc) : (!llvm.ptr) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %res = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %n = llvm.call @virgl_bytes(%enc) : (!llvm.ptr) -> i64
      %empty = arith.cmpi eq, %n, %c0 : i64
      %rr = scf.if %empty -> (i64) {
        scf.yield %c0 : i64
      } else {
        %d = llvm.call @virgl_data(%enc) : (!llvm.ptr) -> !llvm.ptr
        %fence = llvm.call @gpu_fence_next() : () -> i64
        %t = llvm.call @gpu_submit_3d(%ctx, %d, %n, %fence, %gfence) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        %st = llvm.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
        scf.yield %st : i64
      }
      scf.yield %rr : i64
    }
    llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
    return %res : i64
  }

  // Bit f of a struct virgl_supported_format_mask (u32 bitmask[16]) at m.
  func.func private @format_bit(%m: !llvm.ptr, %f: i64) -> i1 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c5 = arith.constant 5 : i64
    %c31 = arith.constant 31 : i64
    %w = arith.shrui %f, %c5 : i64
    %b = arith.andi %f, %c31 : i64
    %p = llvm.getelementptr %m[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    %b32 = arith.trunci %b : i64 to i32
    %bit = arith.shli %c1, %b32 : i32
    %x = arith.andi %v, %bit : i32
    %r = arith.cmpi ne, %x, %c0 : i32
    return %r : i1
  }

  // The host's largest 2D texture side when it renders the target
  // format, samples the texture formats the renderer uses and blends
  // dual-source (subpixel text), else 0: the VIRGL2 capability set (else
  // VIRGL), whose struct virgl_caps_v1 starts {u32 max_version, sampler
  // mask, render mask, ...} and holds max_dual_source_render_targets at
  // byte 276, and whose struct virgl_caps_v2 holds max_texture_2d_size at
  // byte 484 (virgl_hw.h; a v1 set: 2048, the GL 3.x minimum).
  // virglrenderer refuses a larger texture after the fact (a context
  // error the submission does not report), so the renderer never asks
  // for one (@tex_plane, @rt_rec: -E2BIG, the CPU draws the image).
  func.func private @caps() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c68 = arith.constant 68 : i64
    %ok_capset = arith.constant 4355 : i64
    %f = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %ver = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %size = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r2 = llvm.call @gpu_capset_find(%c2, %ver, %size) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %has2 = arith.cmpi eq, %r2, %c0 : i64
    %id = scf.if %has2 -> (i64) {
      scf.yield %c2 : i64
    } else {
      %r1 = llvm.call @gpu_capset_find(%c1, %ver, %size) : (i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %c1 : i64
    }
    %v = llvm.load %ver : !llvm.ptr -> i64
    %n = llvm.load %size : !llvm.ptr -> i64
    // Through max_dual_source_render_targets (offset 276).
    %c280 = arith.constant 280 : i64
    %big = arith.cmpi uge, %n, %c280 : i64
    cf.cond_br %big, ^get, ^no
  ^get:
    %buf = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    %nb = llvm.icmp "eq" %buf, %z : !llvm.ptr
    cf.cond_br %nb, ^no, ^query
  ^query:
    %t = llvm.call @gpu_get_capset(%id, %v, %buf, %n) : (i64, i64, !llvm.ptr, i64) -> i64
    %st = llvm.call @gpu_status(%t, %ok_capset) : (i64, i64) -> i64
    %got = arith.cmpi eq, %st, %c0 : i64
    %sampler = llvm.getelementptr %buf[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %render = llvm.getelementptr %buf[%c68] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %srgb = layout.constant @VIRGL_FORMAT_B8G8R8X8_SRGB
    %bgra = layout.constant @VIRGL_FORMAT_B8G8R8A8_UNORM
    %r8 = layout.constant @VIRGL_FORMAT_R8_UNORM
    %a0 = func.call @format_bit(%render, %srgb) : (!llvm.ptr, i64) -> i1
    // Effect layers (B8G8R8A8 rendered as sRGB and UNORM) and the path
    // segment texture (R32G32B32A32_FLOAT, sampled nearest).
    %asrgb = layout.constant @VIRGL_FORMAT_B8G8R8A8_SRGB
    %f32x4 = layout.constant @VIRGL_FORMAT_R32G32B32A32_FLOAT
    %bgra_r = layout.constant @VIRGL_FORMAT_B8G8R8A8_UNORM
    %e1 = func.call @format_bit(%render, %asrgb) : (!llvm.ptr, i64) -> i1
    %e2 = func.call @format_bit(%sampler, %asrgb) : (!llvm.ptr, i64) -> i1
    %e3 = func.call @format_bit(%render, %bgra_r) : (!llvm.ptr, i64) -> i1
    %e4 = func.call @format_bit(%sampler, %f32x4) : (!llvm.ptr, i64) -> i1
    %e12 = arith.andi %e1, %e2 : i1
    %e34 = arith.andi %e3, %e4 : i1
    %e1234 = arith.andi %e12, %e34 : i1
    %a = arith.andi %a0, %e1234 : i1
    %b = func.call @format_bit(%sampler, %bgra) : (!llvm.ptr, i64) -> i1
    %c = func.call @format_bit(%sampler, %r8) : (!llvm.ptr, i64) -> i1
    %c276 = arith.constant 276 : i64
    %dualp = llvm.getelementptr %buf[%c276] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dual = llvm.load %dualp : !llvm.ptr -> i32
    %d0 = arith.constant 0 : i32
    %hasdual = arith.cmpi ugt, %dual, %d0 : i32
    %ab = arith.andi %a, %b : i1
    %abc = arith.andi %ab, %c : i1
    %abcd = arith.andi %abc, %hasdual : i1
    %ok = arith.andi %abcd, %got : i1
    %c488 = arith.constant 488 : i64
    %c484 = arith.constant 484 : i64
    %v2 = arith.cmpi uge, %n, %c488 : i64
    %mp = llvm.getelementptr %buf[%c484] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m32 = llvm.load %mp : !llvm.ptr -> i32
    %m64 = arith.extui %m32 : i32 to i64
    %gl3 = arith.constant 2048 : i64
    %max0 = arith.select %v2, %m64, %gl3 : i64
    %max = arith.select %ok, %max0, %c0 : i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %max : i64
  ^no:
    return %c0 : i64
  }

  // The vertex buffers: two host blobs (HOST3D, mappable) mapped in the
  // host-visible region at offsets 0 and vb_cap, or two buffer resources
  // written inline.  0 or -errno.
  func.func private @vertex_buffers(%r: !llvm.ptr, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %ok_nodata = arith.constant 4352 : i64
    %ok_map = arith.constant 4358 : i64
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %r, @gpur::@vb_cap : !llvm.ptr -> i64
    %buf = layout.constant @PIPE_BUFFER
    %fmt = layout.constant @VIRGL_FORMAT_R8_UNORM
    %bind = layout.constant @VIRGL_BIND_VERTEX_BUFFER
    %feat = llvm.call @gpu_features() : () -> i64
    %fb = arith.andi %feat, %c8 : i64
    %hasblob = arith.cmpi ne, %fb, %c0 : i64
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hm = llvm.call @gpu_hostmem(%lenp) : (!llvm.ptr) -> !llvm.ptr
    %hl = llvm.load %lenp : !llvm.ptr -> i64
    %need = arith.muli %cap, %c2 : i64
    %room = arith.cmpi uge, %hl, %need : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hasmem = llvm.icmp "ne" %hm, %z : !llvm.ptr
    %noforce = arith.andi %flags, %c1 : i64
    %allowed = arith.cmpi eq, %noforce, %c0 : i64
    %b0 = arith.andi %hasblob, %room : i1
    %b1 = arith.andi %b0, %hasmem : i1
    %useblob = arith.andi %b1, %allowed : i1
    cf.cond_br %useblob, ^blob, ^plain
  ^blob:
    // Granules of the host-visible window of their own for both buffers
    // (gpu_hostmem_alloc: other renderers map their blobs elsewhere);
    // inline vertices when the window is full.
    %hoff = llvm.call @gpu_hostmem_alloc(%need) : (i64) -> i64
    %placed = arith.cmpi sge, %hoff, %c0 : i64
    cf.cond_br %placed, ^create, ^plain
  ^create:
    layout.store %hoff, %r, @gpur::@vb_hoff : i64, !llvm.ptr
    // VIRGL_CCMD_PIPE_RESOURCE_CREATE names each host buffer by blob id
    // (the resource id), then RESOURCE_CREATE_BLOB wraps it and
    // RESOURCE_MAP_BLOB places it in the host-visible window.
    %ids = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c2 step %c1 : i64 {
      %id = llvm.call @gpu_resource_id() : () -> i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
      // Persistent, coherent: the host keeps the buffer mapped while the
      // GPU reads it (VIRGL_RESOURCE_FLAG_MAP_PERSISTENT | _COHERENT).
      %mapfl = arith.constant 6 : i64
      llvm.call @virgl_pipe_resource_create(%enc, %buf, %fmt, %bind, %cap, %c1, %mapfl, %id) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    }
    %s0 = func.call @flush_sync(%r) : (!llvm.ptr) -> i64
    %e0 = arith.cmpi ne, %s0, %c0 : i64
    cf.cond_br %e0, ^out(%s0 : i64), ^wrap
  ^wrap:
    %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %okp = arith.cmpi eq, %acc, %c0 : i64
      %ri = scf.if %okp -> (i64) {
        %host3d = arith.constant 2 : i64
        %mappable = arith.constant 1 : i64
        %t = llvm.call @gpu_resource_create_blob(%id, %ctx, %host3d, %mappable, %id, %cap, %z, %c0) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        %st0 = llvm.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
        %ok0 = arith.cmpi eq, %st0, %c0 : i64
        // The context names the blob in its commands once attached.
        %st = scf.if %ok0 -> (i64) {
          %ta = llvm.call @gpu_ctx_attach_resource(%ctx, %id) : (i64, i64) -> i64
          %sa = llvm.call @gpu_status(%ta, %ok_nodata) : (i64, i64) -> i64
          scf.yield %sa : i64
        } else {
          scf.yield %st0 : i64
        }
        %ok = arith.cmpi eq, %st, %c0 : i64
        %rm = scf.if %ok -> (i64) {
          %ioff = arith.muli %i, %cap : i64
          %off = arith.addi %hoff, %ioff : i64
          %info = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          %tm = llvm.call @gpu_resource_map_blob(%id, %ctx, %off, %info) : (i64, i64, i64, !llvm.ptr) -> i64
          %sm = llvm.call @gpu_status(%tm, %ok_map) : (i64, i64) -> i64
          %mok = arith.cmpi eq, %sm, %c0 : i64
          scf.if %mok {
            %va = llvm.getelementptr %hm[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            layout.store %va, %r, @gpur::@vb_map[%i] : !llvm.ptr, !llvm.ptr
            layout.store %id, %r, @gpur::@vb_res[%i] : i64, !llvm.ptr
          }
          scf.yield %sm : i64
        } else {
          scf.yield %st : i64
        }
        scf.yield %rm : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %ri : i64
    }
    %ok2 = arith.cmpi eq, %res, %c0 : i64
    scf.if %ok2 {
      layout.store %c1, %r, @gpur::@blob : i64, !llvm.ptr
    }
    cf.br ^out(%res : i64)
  ^plain:
    %res2 = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %okp = arith.cmpi eq, %acc, %c0 : i64
      %ri = scf.if %okp -> (i64) {
        %id = llvm.call @gpu_resource_id() : () -> i64
        %t = llvm.call @gpu_resource_create_3d(%id, %buf, %fmt, %bind, %cap, %c1) : (i64, i64, i64, i64, i64, i64) -> i64
        %st = llvm.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
        %ok = arith.cmpi eq, %st, %c0 : i64
        %ra = scf.if %ok -> (i64) {
          layout.store %id, %r, @gpur::@vb_res[%i] : i64, !llvm.ptr
          %ta = llvm.call @gpu_ctx_attach_resource(%ctx, %id) : (i64, i64) -> i64
          %sa = llvm.call @gpu_status(%ta, %ok_nodata) : (i64, i64) -> i64
          scf.yield %sa : i64
        } else {
          scf.yield %st : i64
        }
        scf.yield %ra : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %ri : i64
    }
    cf.br ^out(%res2 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // The context's pipeline state, built once (pipeline prebuild): blend
  // (premultiplied source-over: ONE, INV_SRC_ALPHA), rasterizer with
  // scissor, no depth, the vertex shader and the GPUR_PIPELINES fragment
  // shaders as TGSI text, each program linked ahead of the first draw
  // (VIRGL_CCMD_LINK_SHADER), the vertex layout, the two samplers and the
  // glyph atlas texture.  Every later frame only binds them.
  func.func private @prebuild(%r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    // Translation budget (tgsi_token) per shader: the fragment shaders'
    // clip stack runs to about 150 instructions.
    %tokens = arith.constant 8192 : i64
    %ok_nodata = arith.constant 4352 : i64
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %one = layout.constant @PIPE_BLENDFACTOR_ONE
    %isa = layout.constant @PIPE_BLENDFACTOR_INV_SRC_ALPHA
    %h_blend = arith.constant 1 : i64
    %h_rast = arith.constant 2 : i64
    %h_dsa = arith.constant 3 : i64
    %h_vs = arith.constant 4 : i64
    %h_ve = arith.constant 11 : i64
    %h_lin = arith.constant 12 : i64
    %h_near = arith.constant 13 : i64
    %h_dual = arith.constant 15 : i64
    llvm.call @virgl_blend(%enc, %h_blend, %c1, %one, %isa) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    // Subpixel text: per-channel source-over, the destination weighted by
    // one minus the second colour output (the channel's alpha times its
    // coverage).
    %is1c = layout.constant @PIPE_BLENDFACTOR_INV_SRC1_COLOR
    llvm.call @virgl_blend(%enc, %h_dual, %c1, %one, %is1c) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    // Blur passes replace their target's texels (blending off).
    %h_copy = arith.constant 17 : i64
    llvm.call @virgl_blend(%enc, %h_copy, %c0, %one, %one) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @virgl_rasterizer(%enc, %h_rast, %c1) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @virgl_dsa(%enc, %h_dsa) : (!llvm.ptr, i64) -> ()
    %c6 = arith.constant 6 : i64
    %parts = llvm.alloca %c6 x !llvm.ptr : (i64) -> !llvm.ptr
    %vsn = func.call @shader_text(%c0, %parts) : (i64, !llvm.ptr) -> i64
    %vsty = layout.constant @PIPE_SHADER_VERTEX
    %fsty = layout.constant @PIPE_SHADER_FRAGMENT
    llvm.call @virgl_shader(%enc, %h_vs, %vsty, %parts, %vsn, %tokens) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> ()
    %np = layout.constant @GPUR_PIPELINES
    scf.for %i = %c0 to %np step %c1 : i64 {
      %i1 = arith.addi %i, %c1 : i64
      %fn = func.call @shader_text(%i1, %parts) : (i64, !llvm.ptr) -> i64
      %h = func.call @h_fs(%i) : (i64) -> i64
      llvm.call @virgl_shader(%enc, %h, %fsty, %parts, %fn, %tokens) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> ()
    }
    %f4 = layout.constant @VIRGL_FORMAT_R32G32B32A32_FLOAT
    %ve = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %ve1 = llvm.getelementptr %ve[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ve2 = llvm.getelementptr %ve[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ve3 = llvm.getelementptr %ve[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %ve4 = llvm.getelementptr %ve[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %ve5 = llvm.getelementptr %ve[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %ve6 = llvm.getelementptr %ve[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %ve7 = llvm.getelementptr %ve[7] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %ve : i64, !llvm.ptr
    llvm.store %f4, %ve1 : i64, !llvm.ptr
    llvm.store %c16, %ve2 : i64, !llvm.ptr
    llvm.store %f4, %ve3 : i64, !llvm.ptr
    llvm.store %c32, %ve4 : i64, !llvm.ptr
    llvm.store %f4, %ve5 : i64, !llvm.ptr
    llvm.store %c48, %ve6 : i64, !llvm.ptr
    llvm.store %f4, %ve7 : i64, !llvm.ptr
    llvm.call @virgl_vertex_elements(%enc, %h_ve, %c4, %ve) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %lin = layout.constant @PIPE_TEX_FILTER_LINEAR
    %near = layout.constant @PIPE_TEX_FILTER_NEAREST
    llvm.call @virgl_sampler_state(%enc, %h_lin, %lin) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @virgl_sampler_state(%enc, %h_near, %near) : (!llvm.ptr, i64, i64) -> ()
    %tyb = layout.constant @VIRGL_OBJECT_BLEND
    %tyr = layout.constant @VIRGL_OBJECT_RASTERIZER
    %tyd = layout.constant @VIRGL_OBJECT_DSA
    %tyv = layout.constant @VIRGL_OBJECT_VERTEX_ELEMENTS
    llvm.call @virgl_bind(%enc, %tyb, %h_blend) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @virgl_bind(%enc, %tyr, %h_rast) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @virgl_bind(%enc, %tyd, %h_dsa) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @virgl_bind(%enc, %tyv, %h_ve) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @virgl_bind_shader(%enc, %h_vs, %vsty) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %np step %c1 : i64 {
      %h = func.call @h_fs(%i) : (i64) -> i64
      llvm.call @virgl_link_shader(%enc, %h_vs, %h) : (!llvm.ptr, i64, i64) -> ()
    }
    // The glyph atlas textures and their views (14 grayscale R8, 16
    // subpixel B8G8R8A8).
    %side = layout.constant @GPUR_ATLAS
    %tgt = layout.constant @PIPE_TEXTURE_2D
    %r8 = layout.constant @VIRGL_FORMAT_R8_UNORM
    %bgra = layout.constant @VIRGL_FORMAT_B8G8R8A8_UNORM
    %sv = layout.constant @VIRGL_BIND_SAMPLER_VIEW
    %c2 = arith.constant 2 : i64
    %h_gray = arith.constant 14 : i64
    %h_lcd = arith.constant 16 : i64
    %s01 = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %islcd = arith.cmpi eq, %i, %c1 : i64
      %fmt = arith.select %islcd, %bgra, %r8 : i64
      %hv = arith.select %islcd, %h_lcd, %h_gray : i64
      %aid = llvm.call @gpu_resource_id() : () -> i64
      %t0 = llvm.call @gpu_resource_create_3d(%aid, %tgt, %fmt, %sv, %side, %side) : (i64, i64, i64, i64, i64, i64) -> i64
      %s0 = llvm.call @gpu_status(%t0, %ok_nodata) : (i64, i64) -> i64
      %t1 = llvm.call @gpu_ctx_attach_resource(%ctx, %aid) : (i64, i64) -> i64
      %s1 = llvm.call @gpu_status(%t1, %ok_nodata) : (i64, i64) -> i64
      %a = layout.addr %r, @gpur::@atlas[%i] : !llvm.ptr
      layout.store %aid, %a, @gpur_atlas::@res : i64, !llvm.ptr
      llvm.call @virgl_sampler_view(%enc, %hv, %aid, %fmt) : (!llvm.ptr, i64, i64, i64) -> ()
      %s0ok = arith.cmpi eq, %s0, %c0 : i64
      %si = arith.select %s0ok, %s1, %s0 : i64
      %accok = arith.cmpi eq, %acc, %c0 : i64
      %nacc = arith.select %accok, %si, %acc : i64
      scf.yield %nacc : i64
    }
    %ok = arith.cmpi eq, %s01, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %f = func.call @flush_sync(%r) : (!llvm.ptr) -> i64
      scf.yield %f : i64
    } else {
      llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
      scf.yield %s01 : i64
    }
    return %res : i64
  }

  // Destroys the atlases' glyph maps (those made).
  func.func private @atlas_maps_free(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %c2 step %c1 : i64 {
      %a = layout.addr %r, @gpur::@atlas[%i] : !llvm.ptr
      %m = layout.load %a, @gpur_atlas::@map : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %m, %z : !llvm.ptr
      scf.if %some {
        llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Frees what gpur_new allocated (host objects go with the context).
  func.func private @teardown(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    // Mapped vertex blobs leave the host-visible region before they go;
    // the region's granules are given back once both are unmapped, or
    // when a device reset dropped them on the host (as vnlink's blobs).
    %ok_nodata = arith.constant 4352 : i64
    %true = arith.constant true
    %unmapped = scf.for %i = %c0 to %c2 step %c1 iter_args(%all = %true) -> (i1) : i64 {
      %id = layout.load %r, @gpur::@vb_res[%i] : !llvm.ptr -> i64
      %has = arith.cmpi ne, %id, %c0 : i64
      %map = layout.load %r, @gpur::@vb_map[%i] : !llvm.ptr -> !llvm.ptr
      %mapped = llvm.icmp "ne" %map, %z : !llvm.ptr
      %um = arith.andi %has, %mapped : i1
      %off = scf.if %um -> (i1) {
        %live = llvm.call @gpu_resource_live(%id) : (i64) -> i1
        %t0 = llvm.call @gpu_resource_unmap_blob(%id, %ctx) : (i64, i64) -> i64
        %s0 = llvm.call @gpu_status(%t0, %ok_nodata) : (i64, i64) -> i64
        %done = arith.cmpi eq, %s0, %c0 : i64
        %dead = arith.xori %live, %true : i1
        %gone = arith.ori %done, %dead : i1
        scf.yield %gone : i1
      } else {
        scf.yield %true : i1
      }
      scf.if %has {
        %u = llvm.call @gpu_resource_unref(%id) : (i64) -> i64
      }
      %all1 = arith.andi %all, %off : i1
      scf.yield %all1 : i1
    }
    %hoff = layout.load %r, @gpur::@vb_hoff : !llvm.ptr -> i64
    %placed0 = arith.cmpi sge, %hoff, %c0 : i64
    %placed = arith.andi %placed0, %unmapped : i1
    scf.if %placed {
      %cap = layout.load %r, @gpur::@vb_cap : !llvm.ptr -> i64
      %both = arith.muli %cap, %c2 : i64
      llvm.call @gpu_hostmem_free(%hoff, %both) : (i64, i64) -> ()
    }
    %hasctx = arith.cmpi ne, %ctx, %c0 : i64
    scf.if %hasctx {
      %t = llvm.call @gpu_ctx_destroy(%ctx) : (i64) -> i64
    }
    // The Venus backend: its glyph atlases (views 14, 16), the path
    // segment texture (view 18) and the effect layers' textures (their
    // handles in @res), then the context with everything in it.
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    %c3v = arith.constant 3 : i64
    scf.if %isvk {
      %hg = arith.constant 14 : i64
      %hl = arith.constant 16 : i64
      llvm.call @vkr_texture_free(%vk, %hg) : (!llvm.ptr, i64) -> ()
      llvm.call @vkr_texture_free(%vk, %hl) : (!llvm.ptr, i64) -> ()
      %vs = layout.load %r, @gpur::@segs_res : !llvm.ptr -> i64
      %vhs = arith.cmpi ne, %vs, %c0 : i64
      scf.if %vhs {
        llvm.call @vkr_texture_free(%vk, %vs) : (!llvm.ptr, i64) -> ()
      }
      %vnl = layout.load %r, @gpur::@lay_cap : !llvm.ptr -> i64
      %vlays = layout.load %r, @gpur::@lays : !llvm.ptr -> !llvm.ptr
      %vlsz = layout.size @gpur_layer
      scf.for %i = %c0 to %vnl step %c1 : i64 {
        %o = arith.muli %i, %vlsz : i64
        %l0 = llvm.getelementptr %vlays[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.for %j = %c0 to %c3v step %c1 : i64 {
          %hv = layout.load %l0, @gpur_layer::@res[%j] : !llvm.ptr -> i64
          %hhv = arith.cmpi ne, %hv, %c0 : i64
          scf.if %hhv {
            llvm.call @vkr_texture_free(%vk, %hv) : (!llvm.ptr, i64) -> ()
          }
        }
      }
      llvm.call @vkr_free(%vk) : (!llvm.ptr) -> ()
    }
    scf.for %i = %c0 to %c2 step %c1 : i64 {
      %a = layout.addr %r, @gpur::@atlas[%i] : !llvm.ptr
      %aid = layout.load %a, @gpur_atlas::@res : !llvm.ptr -> i64
      %hasa = arith.cmpi ne, %aid, %c0 : i64
      scf.if %hasa {
        %u = llvm.call @gpu_resource_unref(%aid) : (i64) -> i64
      }
    }
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %ne = llvm.icmp "ne" %enc, %z : !llvm.ptr
    scf.if %ne {
      llvm.call @virgl_free(%enc) : (!llvm.ptr) -> ()
    }
    %lb = layout.load %r, @gpur::@lcd_buf : !llvm.ptr -> !llvm.ptr
    %hlb = llvm.icmp "ne" %lb, %z : !llvm.ptr
    scf.if %hlb {
      llvm.call @free(%lb) : (!llvm.ptr) -> ()
    }
    // The second encoder's buffer goes once the device is done with its
    // last stream (kept should it never be).
    %enc2 = layout.load %r, @gpur::@enc2 : !llvm.ptr -> !llvm.ptr
    %ne2 = llvm.icmp "ne" %enc2, %z : !llvm.ptr
    scf.if %ne2 {
      %f2 = layout.load %r, @gpur::@enc2_fence : !llvm.ptr -> i64
      %w2 = llvm.call @gpu_fence_wait(%f2) : (i64) -> i64
      %done2 = arith.cmpi eq, %w2, %c0 : i64
      scf.if %done2 {
        llvm.call @virgl_free(%enc2) : (!llvm.ptr) -> ()
      }
    }
    %m1 = layout.load %r, @gpur::@res_map : !llvm.ptr -> !llvm.ptr
    %n1 = llvm.icmp "ne" %m1, %z : !llvm.ptr
    scf.if %n1 {
      llvm.call @hm_destroy(%m1) : (!llvm.ptr) -> ()
    }
    func.call @atlas_maps_free(%r) : (!llvm.ptr) -> ()
    // Path segments and effect layers: textures and arrays.
    %sres = layout.load %r, @gpur::@segs_res : !llvm.ptr -> i64
    %hs0 = arith.cmpi ne, %sres, %c0 : i64
    %isvirgl = arith.xori %isvk, %true : i1
    %hs = arith.andi %hs0, %isvirgl : i1
    scf.if %hs {
      %u = llvm.call @gpu_resource_unref(%sres) : (i64) -> i64
    }
    %segpool = layout.load %r, @gpur::@segpool : !llvm.ptr -> !llvm.ptr
    %zsp = llvm.mlir.zero : !llvm.ptr
    %hsp = llvm.icmp "ne" %segpool, %zsp : !llvm.ptr
    scf.if %hsp {
      llvm.call @tilebin_seg_pool_free(%segpool) : (!llvm.ptr) -> ()
    }
    %nl = layout.load %r, @gpur::@lay_cap : !llvm.ptr -> i64
    %lays = layout.load %r, @gpur::@lays : !llvm.ptr -> !llvm.ptr
    %lsz = layout.size @gpur_layer
    %c3 = arith.constant 3 : i64
    scf.for %i = %c0 to %nl step %c1 : i64 {
      %o = arith.muli %i, %lsz : i64
      %l0 = llvm.getelementptr %lays[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %j = %c0 to %c3 step %c1 : i64 {
        %id = layout.load %l0, @gpur_layer::@res[%j] : !llvm.ptr -> i64
        %hid0 = arith.cmpi ne, %id, %c0 : i64
        %hid = arith.andi %hid0, %isvirgl : i1
        scf.if %hid {
          %u = llvm.call @gpu_resource_unref(%id) : (i64) -> i64
        }
      }
    }
    %ops = layout.load %r, @gpur::@ops : !llvm.ptr -> !llvm.ptr
    %ord = layout.load %r, @gpur::@order : !llvm.ptr -> !llvm.ptr
    %h1 = llvm.icmp "ne" %lays, %z : !llvm.ptr
    scf.if %h1 {
      llvm.call @free(%lays) : (!llvm.ptr) -> ()
    }
    %h2 = llvm.icmp "ne" %ops, %z : !llvm.ptr
    scf.if %h2 {
      llvm.call @free(%ops) : (!llvm.ptr) -> ()
    }
    %h3 = llvm.icmp "ne" %ord, %z : !llvm.ptr
    scf.if %h3 {
      llvm.call @free(%ord) : (!llvm.ptr) -> ()
    }
    %v = layout.load %r, @gpur::@verts : !llvm.ptr -> !llvm.ptr
    %d = layout.load %r, @gpur::@draws : !llvm.ptr -> !llvm.ptr
    %l = layout.load %r, @gpur::@res_list : !llvm.ptr -> !llvm.ptr
    %k = layout.load %r, @gpur::@clips : !llvm.ptr -> !llvm.ptr
    %js = layout.load %r, @gpur::@jobs : !llvm.ptr -> !llvm.ptr
    %gs = layout.load %r, @gpur::@glyphs : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%v) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    %td_ds2 = layout.load %r, @gpur::@draws2 : !llvm.ptr -> !llvm.ptr
    %td_sp = layout.load %r, @gpur::@spans : !llvm.ptr -> !llvm.ptr
    %td_z2 = llvm.mlir.zero : !llvm.ptr
    %td_hd2 = llvm.icmp "ne" %td_ds2, %td_z2 : !llvm.ptr
    scf.if %td_hd2 {
      llvm.call @free(%td_ds2) : (!llvm.ptr) -> ()
    }
    %td_hsp = llvm.icmp "ne" %td_sp, %td_z2 : !llvm.ptr
    scf.if %td_hsp {
      llvm.call @free(%td_sp) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%l) : (!llvm.ptr) -> ()
    llvm.call @free(%k) : (!llvm.ptr) -> ()
    llvm.call @free(%js) : (!llvm.ptr) -> ()
    llvm.call @free(%gs) : (!llvm.ptr) -> ()
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    return
  }

  func.func @gpur_new(%flags: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %c4096 = arith.constant 4096 : i64
    %vbcap = arith.constant 4194304 : i64
    %ok_nodata = arith.constant 4352 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    // flags bit 1: the Venus backend (it needs no virgl capabilities).
    %vbit = arith.andi %flags, %c2 : i64
    %wantvk = arith.cmpi ne, %vbit, %c0 : i64
    cf.cond_br %wantvk, ^venus_dev, ^virgl_dev
  ^venus_dev:
    %hasvk = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %hasvk, ^alloc(%c0 : i64), ^none
  ^virgl_dev:
    %has = llvm.call @gpu_has_3d() : () -> i1
    cf.cond_br %has, ^caps, ^none
  ^caps:
    %tmax = func.call @caps() : () -> i64
    %fmts = arith.cmpi ne, %tmax, %c0 : i64
    cf.cond_br %fmts, ^alloc(%tmax : i64), ^noformats
  ^noformats:
    %mf = llvm.mlir.addressof @msg_formats : !llvm.ptr
    llvm.call @puts(%mf) : (!llvm.ptr) -> ()
    cf.br ^none
  ^alloc(%texmax: i64):
    %rsz = layout.size @gpur
    %r = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "eq" %r, %z : !llvm.ptr
    cf.cond_br %nr, ^none, ^parts
  ^parts:
    layout.store %texmax, %r, @gpur::@tex_max : i64, !llvm.ptr
    %m1h = arith.constant -1 : i64
    layout.store %m1h, %r, @gpur::@vb_hoff : i64, !llvm.ptr
    // The virgl stream encoder (the Venus backend has its own).
    %enc = scf.if %wantvk -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %x = llvm.call @virgl_new(%c4096) : (i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    %m1 = llvm.call @hm_create(%c64) : (i64) -> !llvm.ptr
    %ag = layout.addr %r, @gpur::@atlas[%c0] : !llvm.ptr
    %al = layout.addr %r, @gpur::@atlas[%c1] : !llvm.ptr
    %m2 = llvm.call @hm_create(%c256) : (i64) -> !llvm.ptr
    %m3 = llvm.call @hm_create(%c256) : (i64) -> !llvm.ptr
    %vsz = layout.size @gpur_vertex
    %vb = arith.muli %vsz, %c256 : i64
    %verts = llvm.call @alloc(%vb) : (i64) -> !llvm.ptr
    %dsz = layout.size @gpur_draw
    %db = arith.muli %dsz, %c16 : i64
    %draws = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
    layout.store %enc, %r, @gpur::@enc : !llvm.ptr, !llvm.ptr
    layout.store %m1, %r, @gpur::@res_map : !llvm.ptr, !llvm.ptr
    layout.store %m2, %ag, @gpur_atlas::@map : !llvm.ptr, !llvm.ptr
    layout.store %m3, %al, @gpur_atlas::@map : !llvm.ptr, !llvm.ptr
    layout.store %verts, %r, @gpur::@verts : !llvm.ptr, !llvm.ptr
    layout.store %c256, %r, @gpur::@verts_cap : i64, !llvm.ptr
    layout.store %draws, %r, @gpur::@draws : !llvm.ptr, !llvm.ptr
    layout.store %c16, %r, @gpur::@draws_cap : i64, !llvm.ptr
    layout.store %vbcap, %r, @gpur::@vb_cap : i64, !llvm.ptr
    layout.store %c64, %r, @gpur::@next_handle : i64, !llvm.ptr
    %words = layout.constant @GPUR_CLIP_ENTRY
    %c8 = arith.constant 8 : i64
    %ce = arith.muli %words, %c8 : i64
    %cb = arith.muli %ce, %c16 : i64
    %clips = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
    layout.store %clips, %r, @gpur::@clips : !llvm.ptr, !llvm.ptr
    layout.store %c16, %r, @gpur::@clips_cap : i64, !llvm.ptr
    %segpool = llvm.call @tilebin_seg_pool_new() : () -> !llvm.ptr
    layout.store %segpool, %r, @gpur::@segpool : !llvm.ptr, !llvm.ptr
    %b5c = llvm.icmp "eq" %clips, %z : !llvm.ptr
    %b5p = llvm.icmp "eq" %segpool, %z : !llvm.ptr
    %b5 = arith.ori %b5c, %b5p : i1
    %b0e = llvm.icmp "eq" %enc, %z : !llvm.ptr
    %true0 = arith.constant true
    %notvk = arith.xori %wantvk, %true0 : i1
    %b0 = arith.andi %b0e, %notvk : i1
    %b1 = llvm.icmp "eq" %m1, %z : !llvm.ptr
    %b2a = llvm.icmp "eq" %m2, %z : !llvm.ptr
    %b2b = llvm.icmp "eq" %m3, %z : !llvm.ptr
    %b2 = arith.ori %b2a, %b2b : i1
    %b3 = llvm.icmp "eq" %verts, %z : !llvm.ptr
    %b4 = llvm.icmp "eq" %draws, %z : !llvm.ptr
    %o0 = arith.ori %b0, %b1 : i1
    %o1 = arith.ori %b2, %b3 : i1
    %o2 = arith.ori %o0, %o1 : i1
    %o3 = arith.ori %o2, %b5 : i1
    %oom = arith.ori %o3, %b4 : i1
    cf.cond_br %oom, ^free_only(%r : !llvm.ptr), ^backend
  ^backend:
    cf.cond_br %wantvk, ^venus, ^ctx
  ^venus:
    // The Venus backend (render/vkrender.mlir: context, device, SPIR-V
    // pipelines, mapped arena) and its glyph atlases as views 14 and 16.
    %vk = llvm.call @vkr_new() : () -> !llvm.ptr
    %novk = llvm.icmp "eq" %vk, %z : !llvm.ptr
    cf.cond_br %novk, ^free_only(%r : !llvm.ptr), ^vkatlas
  ^vkatlas:
    layout.store %vk, %r, @gpur::@vk : !llvm.ptr, !llvm.ptr
    %vmax = llvm.call @vkr_max_image(%vk) : (!llvm.ptr) -> i64
    layout.store %vmax, %r, @gpur::@tex_max : i64, !llvm.ptr
    layout.store %c1, %r, @gpur::@blob : i64, !llvm.ptr
    %hg = arith.constant 14 : i64
    %hl = arith.constant 16 : i64
    %r8 = layout.constant @VIRGL_FORMAT_R8_UNORM
    %bgra = layout.constant @VIRGL_FORMAT_B8G8R8A8_UNORM
    %side = layout.constant @GPUR_ATLAS
    %ag0 = llvm.call @vkr_texture_blank(%vk, %hg, %r8, %side, %side, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %al0 = llvm.call @vkr_texture_blank(%vk, %hl, %bgra, %side, %side, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %aok0 = arith.ori %ag0, %al0 : i64
    %aok = arith.cmpi eq, %aok0, %c0 : i64
    cf.cond_br %aok, ^vkready, ^fail(%r : !llvm.ptr)
  ^vkready:
    %mv = llvm.mlir.addressof @msg_venus : !llvm.ptr
    llvm.call @puts(%mv) : (!llvm.ptr) -> ()
    return %r : !llvm.ptr
  ^ctx:
    // A virgl context: context_init names the VIRGL2 capset (the
    // device's default without VIRTIO_GPU_F_CONTEXT_INIT).
    %ctx = llvm.call @gpu_ctx_id() : () -> i64
    layout.store %ctx, %r, @gpur::@ctx : i64, !llvm.ptr
    %name = llvm.mlir.addressof @ctx_name : !llvm.ptr
    %tc = llvm.call @gpu_ctx_create(%ctx, %c2, %name, %c16) : (i64, i64, !llvm.ptr, i64) -> i64
    %sc = llvm.call @gpu_status(%tc, %ok_nodata) : (i64, i64) -> i64
    %cok = arith.cmpi eq, %sc, %c0 : i64
    cf.cond_br %cok, ^build, ^free_only(%r : !llvm.ptr)
  ^build:
    %pb = func.call @prebuild(%r) : (!llvm.ptr) -> i64
    %vbr = func.call @vertex_buffers(%r, %flags) : (!llvm.ptr, i64) -> i64
    %e = arith.ori %pb, %vbr : i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^ready, ^fail(%r : !llvm.ptr)
  ^ready:
    %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %np = layout.constant @GPUR_PIPELINES
    llvm.call @putu64(%np) : (i64) -> ()
    %blob = layout.load %r, @gpur::@blob : !llvm.ptr -> i64
    %isb = arith.cmpi ne, %blob, %c0 : i64
    %mb = llvm.mlir.addressof @msg_blob : !llvm.ptr
    %mi = llvm.mlir.addressof @msg_inline : !llvm.ptr
    %mt = arith.select %isb, %mb, %mi : !llvm.ptr
    llvm.call @puts(%mt) : (!llvm.ptr) -> ()
    return %r : !llvm.ptr
  ^fail(%rf: !llvm.ptr):
    func.call @teardown(%rf) : (!llvm.ptr) -> ()
    cf.br ^none
  ^free_only(%ro: !llvm.ptr):
    %encz = layout.load %ro, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %ne = llvm.icmp "ne" %encz, %z : !llvm.ptr
    scf.if %ne {
      llvm.call @virgl_free(%encz) : (!llvm.ptr) -> ()
    }
    %ma = layout.load %ro, @gpur::@res_map : !llvm.ptr -> !llvm.ptr
    %na = llvm.icmp "ne" %ma, %z : !llvm.ptr
    scf.if %na {
      llvm.call @hm_destroy(%ma) : (!llvm.ptr) -> ()
    }
    func.call @atlas_maps_free(%ro) : (!llvm.ptr) -> ()
    %v2 = layout.load %ro, @gpur::@verts : !llvm.ptr -> !llvm.ptr
    %d2 = layout.load %ro, @gpur::@draws : !llvm.ptr -> !llvm.ptr
    %k2 = layout.load %ro, @gpur::@clips : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%d2) : (!llvm.ptr) -> ()
    %nf_ds2 = layout.load %ro, @gpur::@draws2 : !llvm.ptr -> !llvm.ptr
    %nf_sp = layout.load %ro, @gpur::@spans : !llvm.ptr -> !llvm.ptr
    %nf_z2 = llvm.mlir.zero : !llvm.ptr
    %nf_hd2 = llvm.icmp "ne" %nf_ds2, %nf_z2 : !llvm.ptr
    scf.if %nf_hd2 {
      llvm.call @free(%nf_ds2) : (!llvm.ptr) -> ()
    }
    %nf_hsp = llvm.icmp "ne" %nf_sp, %nf_z2 : !llvm.ptr
    scf.if %nf_hsp {
      llvm.call @free(%nf_sp) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%k2) : (!llvm.ptr) -> ()
    %sp2 = layout.load %ro, @gpur::@segpool : !llvm.ptr -> !llvm.ptr
    %hsp2 = llvm.icmp "ne" %sp2, %z : !llvm.ptr
    scf.if %hsp2 {
      llvm.call @tilebin_seg_pool_free(%sp2) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%ro) : (!llvm.ptr) -> ()
    cf.br ^none
  ^none:
    return %z : !llvm.ptr
  }

  // Waits for the renderer's last submission, releases every texture and
  // the context.  Targets must have been forgotten (gpur_forget) or
  // destroyed already.
  func.func @gpur_free(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %f0 = layout.load %r, @gpur::@vb_fence[%c0] : !llvm.ptr -> i64
    %f1 = layout.load %r, @gpur::@vb_fence[%c1] : !llvm.ptr -> i64
    %f = arith.maxui %f0, %f1 : i64
    %w = llvm.call @gpu_fence_wait(%f) : (i64) -> i64
    %neg = arith.constant -1 : i64
    func.call @evict(%r, %neg) : (!llvm.ptr, i64) -> ()
    // Target records (left by a caller that destroyed its surfaces).
    %n = layout.load %r, @gpur::@nres : !llvm.ptr -> i64
    %l = layout.load %r, @gpur::@res_list : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %slot = llvm.getelementptr %l[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %e = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%e) : (!llvm.ptr) -> ()
    }
    %s = func.call @flush_sync(%r) : (!llvm.ptr) -> i64
    func.call @teardown(%r) : (!llvm.ptr) -> ()
    return
  }

  // The target record of surface s (a 3D surface, gpu_surface_create_3d
  // in this renderer's context), made on first use: its virgl surface
  // object.  Null when out of memory.
  func.func private @target(%r: !llvm.ptr, %s: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %top = arith.constant -9223372036854775808 : i64
    %id = llvm.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    %key = arith.ori %id, %top : i64
    %e0 = func.call @res_find(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %hit = llvm.icmp "ne" %e0, %z : !llvm.ptr
    cf.cond_br %hit, ^have(%e0 : !llvm.ptr), ^make
  ^make:
    %e = func.call @res_add(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %ne = llvm.icmp "eq" %e, %z : !llvm.ptr
    cf.cond_br %ne, ^have(%z : !llvm.ptr), ^init
  ^init:
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %h = func.call @handle(%r) : (!llvm.ptr) -> i64
    // An sRGB view of the target: blending happens in linear light and
    // the stored pixels stay sRGB-encoded (render/canvas.mlir's policy).
    // A Venus target's image and view were made with its surface
    // (gpur_surface_new).
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %novk = llvm.icmp "eq" %vk, %z : !llvm.ptr
    scf.if %novk {
      %fmt = layout.constant @VIRGL_FORMAT_B8G8R8X8_SRGB
      llvm.call @virgl_surface(%enc, %h, %id, %fmt) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %w = llvm.call @gpu_surface_width(%s) : (!llvm.ptr) -> i64
    %hh = llvm.call @gpu_surface_height(%s) : (!llvm.ptr) -> i64
    layout.store %id, %e, @gpur_res::@res : i64, !llvm.ptr
    layout.store %h, %e, @gpur_res::@handle : i64, !llvm.ptr
    layout.store %w, %e, @gpur_res::@w : i64, !llvm.ptr
    layout.store %hh, %e, @gpur_res::@h : i64, !llvm.ptr
    layout.store %s, %e, @gpur_res::@backing : !llvm.ptr, !llvm.ptr
    cf.br ^have(%e : !llvm.ptr)
  ^have(%rec: !llvm.ptr):
    return %rec : !llvm.ptr
  }

  // Forgets surface s before it is destroyed: waits for its last use and
  // destroys its surface object.  0 or -errno.
  func.func @gpur_forget(%r: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %top = arith.constant -9223372036854775808 : i64
    %id = llvm.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    %key = arith.ori %id, %top : i64
    %e = func.call @res_find(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %e, %z : !llvm.ptr
    cf.cond_br %none, ^out(%c0 : i64), ^drop
  ^drop:
    %fence = layout.load %e, @gpur_res::@fence : !llvm.ptr -> i64
    %w = llvm.call @gpu_fence_wait(%fence) : (i64) -> i64
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    %fs = scf.if %isvk -> (i64) {
      llvm.call @vkr_surface_forget(%vk, %s) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
      %h = layout.load %e, @gpur_res::@handle : !llvm.ptr -> i64
      %ty = layout.constant @VIRGL_OBJECT_SURFACE
      llvm.call @virgl_destroy(%enc, %ty, %h) : (!llvm.ptr, i64, i64) -> ()
      %fs0 = func.call @flush_sync(%r) : (!llvm.ptr) -> i64
      // The context lets go of the surface's resource.
      %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
      %td = llvm.call @gpu_ctx_detach_resource(%ctx, %id) : (i64, i64) -> i64
      %okn = arith.constant 4352 : i64
      %sd = llvm.call @gpu_status(%td, %okn) : (i64, i64) -> i64
      %fsok = arith.cmpi eq, %fs0, %c0 : i64
      %fsv = arith.select %fsok, %sd, %fs0 : i64
      scf.yield %fsv : i64
    }
    %m = layout.load %r, @gpur::@res_map : !llvm.ptr -> !llvm.ptr
    %d = llvm.call @hm_del(%m, %key) : (!llvm.ptr, i64) -> i64
    %n = layout.load %r, @gpur::@nres : !llvm.ptr -> i64
    %l = layout.load %r, @gpur::@res_list : !llvm.ptr -> !llvm.ptr
    %kept = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %slot = llvm.getelementptr %l[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %x = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %same = llvm.icmp "eq" %x, %e : !llvm.ptr
      %k1 = scf.if %same -> (i64) {
        scf.yield %k : i64
      } else {
        %dst = llvm.getelementptr %l[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %x, %dst : !llvm.ptr, !llvm.ptr
        %kk = arith.addi %k, %c1 : i64
        scf.yield %kk : i64
      }
      scf.yield %k1 : i64
    }
    layout.store %kept, %r, @gpur::@nres : i64, !llvm.ptr
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %w, %c0 : i64
    %r1 = arith.select %ok, %fs, %w : i64
    cf.br ^out(%r1 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- paths -------------------------------------------------------------===//

  // Writes the frame's binned path segments (tilebin_seg_data, n of them)
  // into the segment texture, growing it to at least the rows needed
  // (virgl: a new texture and view 18 made in their own stream, the rows
  // written inline in the frame's stream; Venus: texture 18 remade by the
  // backend, the rows staged in its frame arena).  0 or -errno.
  func.func private @segs_upload(%r: !llvm.ptr, %bins: !llvm.ptr, %n: i64) -> i64 {
    %gfence = arith.constant -1 : i64   // device-global fence (no ring)
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %W = layout.constant @GPUR_SEG_W
    %Wm = arith.subi %W, %c1 : i64
    %nw = arith.addi %n, %Wm : i64
    %rows0 = arith.divui %nw, %W : i64
    %rows = arith.maxui %rows0, %c1 : i64
    %have = layout.load %r, @gpur::@segs_rows : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %rows, %have : i64
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %zv = llvm.mlir.zero : !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %zv : !llvm.ptr
    %dbl = arith.muli %have, %c2 : i64
    %nr0 = arith.maxui %dbl, %rows : i64
    %nr = arith.maxui %nr0, %c16 : i64
    %f128 = layout.constant @VIRGL_FORMAT_R32G32B32A32_FLOAT
    cf.cond_br %isvk, ^venus, ^virgl
  ^venus:
    // Venus: the texture (view 18) is remade when too small, the rows are
    // staged in the backend's frame arena (copied before the draws).
    cf.cond_br %fits, ^vwrite, ^vgrow
  ^vgrow:
    %vold = layout.load %r, @gpur::@segs_res : !llvm.ptr -> i64
    %vhad = arith.cmpi ne, %vold, %c0 : i64
    scf.if %vhad {
      llvm.call @vkr_texture_free(%vk, %c18) : (!llvm.ptr, i64) -> ()
    }
    layout.store %c0, %r, @gpur::@segs_res : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@segs_rows : i64, !llvm.ptr
    %vb = llvm.call @vkr_texture_blank(%vk, %c18, %f128, %W, %nr, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %vbok = arith.cmpi eq, %vb, %c0 : i64
    cf.cond_br %vbok, ^vmade, ^out(%vb : i64)
  ^vmade:
    layout.store %c18, %r, @gpur::@segs_res : i64, !llvm.ptr
    layout.store %nr, %r, @gpur::@segs_rows : i64, !llvm.ptr
    cf.br ^vwrite
  ^vwrite:
    %vdata = llvm.call @tilebin_seg_data(%bins) : (!llvm.ptr) -> !llvm.ptr
    %vres = scf.for %row = %c0 to %rows step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %base = arith.muli %row, %W : i64
      %left = arith.subi %n, %base : i64
      %cnt = arith.minsi %left, %W : i64
      %some = arith.cmpi sgt, %cnt, %c0 : i64
      %fine = arith.cmpi eq, %acc, %c0 : i64
      %go = arith.andi %some, %fine : i1
      %x = scf.if %go -> (i64) {
        %bytes = arith.muli %cnt, %c16 : i64
        %off = arith.muli %base, %c16 : i64
        %src = llvm.getelementptr %vdata[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %w = llvm.call @vkr_atlas_write(%vk, %c18, %c0, %row, %cnt, %c1, %bytes, %src, %c16) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %w : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %x : i64
    }
    cf.br ^out(%vres : i64)
  ^virgl:
    cf.cond_br %fits, ^write, ^grow
  ^grow:
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    %tgt = layout.constant @PIPE_TEXTURE_2D
    %fmt = layout.constant @VIRGL_FORMAT_R32G32B32A32_FLOAT
    %bind = layout.constant @VIRGL_BIND_SAMPLER_VIEW
    %id = llvm.call @gpu_resource_id() : () -> i64
    %t0 = llvm.call @gpu_resource_create_3d(%id, %tgt, %fmt, %bind, %W, %nr) : (i64, i64, i64, i64, i64, i64) -> i64
    %e0 = func.call @check(%r, %t0) : (!llvm.ptr, i64) -> i64
    %t1 = llvm.call @gpu_ctx_attach_resource(%ctx, %id) : (i64, i64) -> i64
    %e1 = func.call @check(%r, %t1) : (!llvm.ptr, i64) -> i64
    %e01 = func.call @first(%e0, %e1) : (i64, i64) -> i64
    %ok = arith.cmpi eq, %e01, %c0 : i64
    cf.cond_br %ok, ^view, ^unmake(%e01 : i64)
  ^view:
    %ve = llvm.call @virgl_new(%c64) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nve = llvm.icmp "eq" %ve, %z : !llvm.ptr
    cf.cond_br %nve, ^unmake(%enomem : i64), ^mk
  ^unmake(%ue: i64):
    // The new texture goes again; the old one stays in use.
    %uu = llvm.call @gpu_resource_unref(%id) : (i64) -> i64
    cf.br ^out(%ue : i64)
  ^mk:
    %old = layout.load %r, @gpur::@segs_res : !llvm.ptr -> i64
    %hadold = arith.cmpi ne, %old, %c0 : i64
    %tyv = layout.constant @VIRGL_OBJECT_SAMPLER_VIEW
    scf.if %hadold {
      llvm.call @virgl_destroy(%ve, %tyv, %c18) : (!llvm.ptr, i64, i64) -> ()
    }
    llvm.call @virgl_sampler_view(%ve, %c18, %id, %fmt) : (!llvm.ptr, i64, i64, i64) -> ()
    %vd = llvm.call @virgl_data(%ve) : (!llvm.ptr) -> !llvm.ptr
    %vn = llvm.call @virgl_bytes(%ve) : (!llvm.ptr) -> i64
    %t2 = llvm.call @gpu_submit_3d(%ctx, %vd, %vn, %c0, %gfence) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @virgl_free(%ve) : (!llvm.ptr) -> ()
    %e2 = func.call @check(%r, %t2) : (!llvm.ptr, i64) -> i64
    scf.if %hadold {
      %u = llvm.call @gpu_resource_unref(%old) : (i64) -> i64
    }
    // Without its view (the stream failed) the texture has no rows: the
    // next frame makes it again (destroying view 18 and this resource).
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    %nr2 = arith.select %ok2, %nr, %c0 : i64
    layout.store %id, %r, @gpur::@segs_res : i64, !llvm.ptr
    layout.store %nr2, %r, @gpur::@segs_rows : i64, !llvm.ptr
    cf.cond_br %ok2, ^write, ^out(%e2 : i64)
  ^write:
    // One inline write per texel row, in the frame's stream (before the
    // draws reading them).
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %res = layout.load %r, @gpur::@segs_res : !llvm.ptr -> i64
    %data = llvm.call @tilebin_seg_data(%bins) : (!llvm.ptr) -> !llvm.ptr
    scf.for %row = %c0 to %rows step %c1 : i64 {
      %base = arith.muli %row, %W : i64
      %left = arith.subi %n, %base : i64
      %cnt = arith.minsi %left, %W : i64
      %some = arith.cmpi sgt, %cnt, %c0 : i64
      scf.if %some {
        %bytes = arith.muli %cnt, %c16 : i64
        %off = arith.muli %base, %c16 : i64
        %src = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @virgl_inline_write(%enc, %res, %c0, %row, %cnt, %c1, %bytes, %src, %bytes) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      }
    }
    cf.br ^out(%c0 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // One path quad over [x0, x1) x [y0, y1) whose four corners carry their
  // own texture coordinates (an image paint's affine map).  Path quads
  // are drawn only within their command (@emit_path): the count pass
  // counts the six vertices, a fill range writes them.
  func.func private @quad4(%r: !llvm.ptr, %pipe: i64, %view: i64, %samp: i64, %x0: f32, %y0: f32, %x1: f32, %y1: f32, %uv: !llvm.ptr, %color: i64, %par: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %fill = layout.load %r, @gpur::@fill : !llvm.ptr -> i64
    %isfill = arith.cmpi ne, %fill, %c0 : i64
    cf.cond_br %isfill, ^put, ^count
  ^count:
    %nv = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %nv6 = arith.addi %nv, %c6 : i64
    layout.store %nv6, %r, @gpur::@nverts : i64, !llvm.ptr
    return
  ^put:
    %col = llvm.alloca %c4 x f32 : (i64) -> !llvm.ptr
    func.call @colour(%col, %color) : (!llvm.ptr, i64) -> ()
    // uv: (u, v) at (x0, y0), (x1, y0), (x0, y1), (x1, y1).
    %u00 = llvm.load %uv : !llvm.ptr -> f32
    %q1 = llvm.getelementptr %uv[1] : (!llvm.ptr) -> !llvm.ptr, f32
    %q2 = llvm.getelementptr %uv[2] : (!llvm.ptr) -> !llvm.ptr, f32
    %q3 = llvm.getelementptr %uv[3] : (!llvm.ptr) -> !llvm.ptr, f32
    %q4 = llvm.getelementptr %uv[4] : (!llvm.ptr) -> !llvm.ptr, f32
    %q5 = llvm.getelementptr %uv[5] : (!llvm.ptr) -> !llvm.ptr, f32
    %q6 = llvm.getelementptr %uv[6] : (!llvm.ptr) -> !llvm.ptr, f32
    %q7 = llvm.getelementptr %uv[7] : (!llvm.ptr) -> !llvm.ptr, f32
    %v00 = llvm.load %q1 : !llvm.ptr -> f32
    %u10 = llvm.load %q2 : !llvm.ptr -> f32
    %v10 = llvm.load %q3 : !llvm.ptr -> f32
    %u01 = llvm.load %q4 : !llvm.ptr -> f32
    %v01 = llvm.load %q5 : !llvm.ptr -> f32
    %u11 = llvm.load %q6 : !llvm.ptr -> f32
    %v11 = llvm.load %q7 : !llvm.ptr -> f32
    %first = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %blk = func.call @vtx(%r, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %blk, %z : !llvm.ptr
    scf.if %ok {
      func.call @put_vertex(%blk, %c0, %x0, %y0, %u00, %v00, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c1, %x1, %y0, %u10, %v10, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c2, %x0, %y1, %u01, %v01, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c3, %x1, %y0, %u10, %v10, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c4, %x1, %y1, %u11, %v11, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @put_vertex(%blk, %c5, %x0, %y1, %u01, %v01, %col, %par) : (!llvm.ptr, i64, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
      func.call @draw(%r, %pipe, %view, %samp, %first, %c6) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    return
  }

  // The image paint's normalized texture coordinate at device point (x,
  // y): ((i0 x + i1 y + i2 + 1/2) / W, (i3 x + i4 y + i5 + 1/2) / H).
  func.func private @paint_uv(%sp: !llvm.ptr, %fw: f64, %fh: f64, %x: f32, %y: f32) -> (f32, f32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %half = arith.constant 0.5 : f64
    %xd = arith.extf %x : f32 to f64
    %yd = arith.extf %y : f32 to f64
    %i0 = layout.load %sp, @scene_path::@inv[%c0] : !llvm.ptr -> f64
    %i1 = layout.load %sp, @scene_path::@inv[%c1] : !llvm.ptr -> f64
    %i2 = layout.load %sp, @scene_path::@inv[%c2] : !llvm.ptr -> f64
    %i3 = layout.load %sp, @scene_path::@inv[%c3] : !llvm.ptr -> f64
    %i4 = layout.load %sp, @scene_path::@inv[%c4] : !llvm.ptr -> f64
    %i5 = layout.load %sp, @scene_path::@inv[%c5] : !llvm.ptr -> f64
    %a0 = arith.mulf %i0, %xd : f64
    %a1 = arith.mulf %i1, %yd : f64
    %a2 = arith.addf %a0, %a1 : f64
    %a3 = arith.addf %a2, %i2 : f64
    %a4 = arith.addf %a3, %half : f64
    %u = arith.divf %a4, %fw : f64
    %b0 = arith.mulf %i3, %xd : f64
    %b1 = arith.mulf %i4, %yd : f64
    %b2 = arith.addf %b0, %b1 : f64
    %b3 = arith.addf %b2, %i5 : f64
    %b4 = arith.addf %b3, %half : f64
    %v = arith.divf %b4, %fh : f64
    %uf = arith.truncf %u : f64 to f32
    %vf = arith.truncf %v : f64 to f32
    return %uf, %vf : f32, f32
  }

  // Path command id (c) of scene s: one quad per 64-pixel tile of its
  // box holding segments or a non-zero backdrop, pipeline 8 (colour) or
  // 9 (image paint), parameters a = (first segment, count, backdrop,
  // even-odd + 2 lin: 1 when the paint is a texture the GPU drew, whose
  // texels pipeline 9 decodes without unpremultiplying, as pipeline 4
  // does with a.x), b = (tile origin, 1 / GPUR_SEG_W, 1 / segment rows).  A
  // path the frame could not bin fails the frame (-ENOSPC: the CPU draws
  // it).
  func.func private @emit_path(%r: !llvm.ptr, %s: !llvm.ptr, %bins: !llvm.ptr, %id: i64, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c18 = arith.constant 18 : i64
    %c64 = arith.constant 64 : i64
    %enospc = arith.constant -28 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sp = layout.load %c, @scene_cmd::@aux : !llvm.ptr -> !llvm.ptr
    %nseg = layout.load %sp, @scene_path::@nseg : !llvm.ptr -> i64
    %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    %bx0 = arith.maxsi %x0, %c0 : i64
    %by0 = arith.maxsi %y0, %c0 : i64
    %bx1 = arith.minsi %x1, %sw : i64
    %by1 = arith.minsi %y1, %sh : i64
    %hx = arith.cmpi slt, %bx0, %bx1 : i64
    %hy = arith.cmpi slt, %by0, %by1 : i64
    %hs = arith.cmpi sgt, %nseg, %c0 : i64
    %h0 = arith.andi %hx, %hy : i1
    %some = arith.andi %h0, %hs : i1
    cf.cond_br %some, ^go, ^done
  ^go:
    %color = layout.load %c, @scene_cmd::@color : !llvm.ptr -> i64
    %rule = layout.load %sp, @scene_path::@rule : !llvm.ptr -> i64
    %img = layout.load %sp, @scene_path::@img : !llvm.ptr -> !llvm.ptr
    %hasimg = llvm.icmp "ne" %img, %z : !llvm.ptr
    // An image paint's view and linear flag (@image_view: 1 for a texture
    // the GPU drew), which rides in a.w as rule + 2 lin.
    %iv, %ilin = scf.if %hasimg -> (i64, i64) {
      %v, %vp = func.call @image_view(%r, %img) : (!llvm.ptr, !llvm.ptr) -> (i64, i64)
      scf.yield %v, %vp : i64, i64
    } else {
      scf.yield %c18, %c0 : i64, i64
    }
    %pipe = arith.select %hasimg, %c9, %c8 : i64
    %samp = arith.select %hasimg, %c12, %c13 : i64
    %iw = scf.if %hasimg -> (i64) {
      %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
      scf.yield %w : i64
    } else {
      scf.yield %c1 : i64
    }
    %ih = scf.if %hasimg -> (i64) {
      %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
      scf.yield %h : i64
    } else {
      scf.yield %c1 : i64
    }
    %fw = arith.sitofp %iw : i64 to f64
    %fh = arith.sitofp %ih : i64 to f64
    %rows = layout.load %r, @gpur::@segs_rows : !llvm.ptr -> i64
    %W = layout.constant @GPUR_SEG_W
    %one = arith.constant 1.0 : f32
    %zf = arith.constant 0.0 : f32
    %fW = func.call @f(%W) : (i64) -> f32
    %fR = func.call @f(%rows) : (i64) -> f32
    %iW = arith.divf %one, %fW : f32
    %iR = arith.divf %one, %fR : f32
    %lin2 = arith.muli %ilin, %c2 : i64
    %rlin = arith.addi %rule, %lin2 : i64
    %frule = func.call @f(%rlin) : (i64) -> f32
    %cols = llvm.call @tilebin_cols(%bins) : (!llvm.ptr) -> i64
    %ent = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %par = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
    %uv = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
    %tx0 = arith.divsi %bx0, %c64 : i64
    %ty0 = arith.divsi %by0, %c64 : i64
    %bx1m = arith.subi %bx1, %c1 : i64
    %by1m = arith.subi %by1, %c1 : i64
    %tx1a = arith.divsi %bx1m, %c64 : i64
    %ty1a = arith.divsi %by1m, %c64 : i64
    %tx1 = arith.addi %tx1a, %c1 : i64
    %ty1 = arith.addi %ty1a, %c1 : i64
    scf.for %ty = %ty0 to %ty1 step %c1 : i64 {
      scf.for %tx = %tx0 to %tx1 step %c1 : i64 {
        %t0 = arith.muli %ty, %cols : i64
        %t = arith.addi %t0, %tx : i64
        %found = llvm.call @tilebin_seg_find(%bins, %id, %t, %ent) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
        scf.if %found {
          %first = llvm.load %ent : !llvm.ptr -> i64
          %e1 = llvm.getelementptr %ent[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %e2 = llvm.getelementptr %ent[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %cnt = llvm.load %e1 : !llvm.ptr -> i64
          %bd = llvm.load %e2 : !llvm.ptr -> i64
          %hc = arith.cmpi sgt, %cnt, %c0 : i64
          %hb = arith.cmpi ne, %bd, %c0 : i64
          %draw = arith.ori %hc, %hb : i1
          scf.if %draw {
            %ox = arith.muli %tx, %c64 : i64
            %oy = arith.muli %ty, %c64 : i64
            %ox1 = arith.addi %ox, %c64 : i64
            %oy1 = arith.addi %oy, %c64 : i64
            %qx0 = arith.maxsi %ox, %bx0 : i64
            %qy0 = arith.maxsi %oy, %by0 : i64
            %qx1 = arith.minsi %ox1, %bx1 : i64
            %qy1 = arith.minsi %oy1, %by1 : i64
            %ff = func.call @f(%first) : (i64) -> f32
            %fc = func.call @f(%cnt) : (i64) -> f32
            %fb = func.call @f(%bd) : (i64) -> f32
            %fox = func.call @f(%ox) : (i64) -> f32
            %foy = func.call @f(%oy) : (i64) -> f32
            func.call @par8(%par, %ff, %fc, %fb, %frule, %fox, %foy, %iW, %iR) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
            %fx0 = func.call @f(%qx0) : (i64) -> f32
            %fy0 = func.call @f(%qy0) : (i64) -> f32
            %fx1 = func.call @f(%qx1) : (i64) -> f32
            %fy1 = func.call @f(%qy1) : (i64) -> f32
            %ua, %va = func.call @paint_uv(%sp, %fw, %fh, %fx0, %fy0) : (!llvm.ptr, f64, f64, f32, f32) -> (f32, f32)
            %ub, %vb = func.call @paint_uv(%sp, %fw, %fh, %fx1, %fy0) : (!llvm.ptr, f64, f64, f32, f32) -> (f32, f32)
            %uc, %vc = func.call @paint_uv(%sp, %fw, %fh, %fx0, %fy1) : (!llvm.ptr, f64, f64, f32, f32) -> (f32, f32)
            %ud, %vd = func.call @paint_uv(%sp, %fw, %fh, %fx1, %fy1) : (!llvm.ptr, f64, f64, f32, f32) -> (f32, f32)
            func.call @par8(%uv, %ua, %va, %ub, %vb, %uc, %vc, %ud, %vd) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
            func.call @quad4(%r, %pipe, %iv, %samp, %fx0, %fy0, %fx1, %fy1, %uv, %color, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, !llvm.ptr, i64, !llvm.ptr) -> ()
          }
        } else {
          func.call @fail(%r, %enospc) : (!llvm.ptr, i64) -> ()
        }
      }
    }
    cf.br ^done
  ^done:
    return
  }

  //===-- effect groups -----------------------------------------------------===//
  //
  // An effect group the frame draws gets a slot: three textures (layer L,
  // blur targets B1, B2) kept across frames and grown by 64-texel steps.
  // Its content is drawn into L (a render pass, @gpur_op, cleared first)
  // in scene coordinates offset to the layer box; a blur runs as six
  // 1-D passes L -> B1 -> B2 -> B1 -> B2 -> B1 -> B2 (blur shader, three
  // horizontal and three vertical box passes of radius r, the first one
  // converting the linear layer to the CPU's encoded representation);
  // the pop then composites in its parent (target or enclosing layer):
  // opacity L at its alpha, blur B2 as an image, shadow B2's alpha tinted
  // at the offset and L over it.  Render passes run in the order their
  // groups close (inner first), the target's draws last.

  // A render pass: its index.
  func.func private @op_new(%r: !llvm.ptr, %surf: i64, %tw: i64, %th: i64, %x0: i64, %y0: i64, %clear: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %osz = layout.size @gpur_op
    %n = layout.load %r, @gpur::@nops : !llvm.ptr -> i64
    %cap = layout.load %r, @gpur::@ops_cap : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %cap : i64
    scf.if %full {
      %dbl = arith.muli %cap, %c2 : i64
      %nc = arith.maxui %dbl, %c16 : i64
      %b = arith.muli %nc, %osz : i64
      %np = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %np, %z : !llvm.ptr
      scf.if %none {
        func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
      } else {
        %old = layout.load %r, @gpur::@ops : !llvm.ptr -> !llvm.ptr
        %ob = arith.muli %n, %osz : i64
        %hold = llvm.icmp "ne" %old, %z : !llvm.ptr
        scf.if %hold {
          %d = llvm.call @memcpy(%np, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%old) : (!llvm.ptr) -> ()
        }
        layout.store %np, %r, @gpur::@ops : !llvm.ptr, !llvm.ptr
        layout.store %nc, %r, @gpur::@ops_cap : i64, !llvm.ptr
        // The execution order list has the same capacity.
        %oo = layout.load %r, @gpur::@order : !llvm.ptr -> !llvm.ptr
        %c8 = arith.constant 8 : i64
        %ob2 = arith.muli %nc, %c8 : i64
        %no = llvm.call @alloc(%ob2) : (i64) -> !llvm.ptr
        %nn = llvm.icmp "eq" %no, %z : !llvm.ptr
        scf.if %nn {
          func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
        } else {
          %ho = llvm.icmp "ne" %oo, %z : !llvm.ptr
          scf.if %ho {
            %k = layout.load %r, @gpur::@norder : !llvm.ptr -> i64
            %kb = arith.muli %k, %c8 : i64
            %d2 = llvm.call @memcpy(%no, %oo, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            llvm.call @free(%oo) : (!llvm.ptr) -> ()
          }
          layout.store %no, %r, @gpur::@order : !llvm.ptr, !llvm.ptr
        }
      }
    }
    %cap2 = layout.load %r, @gpur::@ops_cap : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %cap2 : i64
    %ops = layout.load %r, @gpur::@ops : !llvm.ptr -> !llvm.ptr
    %ord = layout.load %r, @gpur::@order : !llvm.ptr -> !llvm.ptr
    %hasord = llvm.icmp "ne" %ord, %z : !llvm.ptr
    %ok = arith.andi %room, %hasord : i1
    scf.if %ok {
      %o = arith.muli %n, %osz : i64
      %e = llvm.getelementptr %ops[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %surf, %e, @gpur_op::@surf : i64, !llvm.ptr
      layout.store %tw, %e, @gpur_op::@tw : i64, !llvm.ptr
      layout.store %th, %e, @gpur_op::@th : i64, !llvm.ptr
      layout.store %x0, %e, @gpur_op::@x0 : i64, !llvm.ptr
      layout.store %y0, %e, @gpur_op::@y0 : i64, !llvm.ptr
      layout.store %clear, %e, @gpur_op::@clear : i64, !llvm.ptr
      %ex = arith.addi %x0, %tw : i64
      %ey = arith.addi %y0, %th : i64
      layout.store %x0, %e, @gpur_op::@sx0 : i64, !llvm.ptr
      layout.store %y0, %e, @gpur_op::@sy0 : i64, !llvm.ptr
      layout.store %ex, %e, @gpur_op::@sx1 : i64, !llvm.ptr
      layout.store %ey, %e, @gpur_op::@sy1 : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %r, @gpur::@nops : i64, !llvm.ptr
    }
    %c0 = arith.constant 0 : i64
    %res = arith.select %ok, %n, %c0 : i64
    return %res : i64
  }

  // Render pass k runs next (in execution order).
  func.func private @order_add(%r: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ord = layout.load %r, @gpur::@order : !llvm.ptr -> !llvm.ptr
    %n = layout.load %r, @gpur::@norder : !llvm.ptr -> i64
    %has = llvm.icmp "ne" %ord, %z : !llvm.ptr
    scf.if %has {
      %p = llvm.getelementptr %ord[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k, %p : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %r, @gpur::@norder : i64, !llvm.ptr
    }
    return
  }

  // Slot k's textures, at least w x h texels: (re)made in their own stream
  // when missing or too small.  Null on failure (latched).
  func.func private @slot_get(%r: !llvm.ptr, %k: i64, %w: i64, %h: i64) -> !llvm.ptr {
    %gfence = arith.constant -1 : i64   // device-global fence (no ring)
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    %m64 = arith.constant -64 : i64
    %c256 = arith.constant 256 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lsz = layout.size @gpur_layer
    %cap = layout.load %r, @gpur::@lay_cap : !llvm.ptr -> i64
    %small = arith.cmpi uge, %k, %cap : i64
    %grown = scf.if %small -> (i1) {
      %dbl = arith.muli %cap, %c2 : i64
      %k1 = arith.addi %k, %c1 : i64
      %nc0 = arith.maxui %dbl, %k1 : i64
      %nc = arith.maxui %nc0, %c8 : i64
      %b = arith.muli %nc, %lsz : i64
      %np = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %np, %z : !llvm.ptr
      %ok = scf.if %none -> (i1) {
        %f = arith.constant false
        scf.yield %f : i1
      } else {
        %old = layout.load %r, @gpur::@lays : !llvm.ptr -> !llvm.ptr
        %hold = llvm.icmp "ne" %old, %z : !llvm.ptr
        scf.if %hold {
          %ob = arith.muli %cap, %lsz : i64
          %d = llvm.call @memcpy(%np, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%old) : (!llvm.ptr) -> ()
        }
        layout.store %np, %r, @gpur::@lays : !llvm.ptr, !llvm.ptr
        layout.store %nc, %r, @gpur::@lay_cap : i64, !llvm.ptr
        %t = arith.constant true
        scf.yield %t : i1
      }
      scf.yield %ok : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    cf.cond_br %grown, ^have, ^oom
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    return %z : !llvm.ptr
  ^have:
    %lays = layout.load %r, @gpur::@lays : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %k, %lsz : i64
    %l = llvm.getelementptr %lays[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tw = layout.load %l, @gpur_layer::@tw : !llvm.ptr -> i64
    %th = layout.load %l, @gpur_layer::@th : !llvm.ptr -> i64
    %fw = arith.cmpi sge, %tw, %w : i64
    %fh = arith.cmpi sge, %th, %h : i64
    %fits = arith.andi %fw, %fh : i1
    cf.cond_br %fits, ^ok, ^make
  ^ok:
    return %l : !llvm.ptr
  ^make:
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    %w63 = arith.addi %w, %c63 : i64
    %h63 = arith.addi %h, %c63 : i64
    %nw0 = arith.andi %w63, %m64 : i64
    %nh0 = arith.andi %h63, %m64 : i64
    %nw = arith.maxsi %nw0, %tw : i64
    %nh = arith.maxsi %nh0, %th : i64
    %unorm0 = layout.constant @VIRGL_FORMAT_B8G8R8A8_UNORM
    %srgb0 = layout.constant @VIRGL_FORMAT_B8G8R8A8_SRGB
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    cf.cond_br %isvk, ^venus, ^virgl
  ^venus:
    // Venus: three colour-attachment textures (L in B8G8R8A8_SRGB, B1 and
    // B2 in B8G8R8A8_UNORM), each one view handle that is both the pass's
    // attachment (@surf) and the sampled view; @res holds the handle too
    // (non-zero: made).
    %verr = scf.for %i = %c0 to %c3 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %old = layout.load %l, @gpur_layer::@res[%i] : !llvm.ptr -> i64
      %hadold = arith.cmpi ne, %old, %c0 : i64
      scf.if %hadold {
        llvm.call @vkr_texture_free(%vk, %old) : (!llvm.ptr, i64) -> ()
      }
      layout.store %c0, %l, @gpur_layer::@res[%i] : i64, !llvm.ptr
      %isl = arith.cmpi eq, %i, %c0 : i64
      %fmt = arith.select %isl, %srgb0, %unorm0 : i64
      %hv = func.call @handle(%r) : (!llvm.ptr) -> i64
      %t = llvm.call @vkr_texture_blank(%vk, %hv, %fmt, %nw, %nh, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %made = arith.cmpi eq, %t, %c0 : i64
      scf.if %made {
        layout.store %hv, %l, @gpur_layer::@res[%i] : i64, !llvm.ptr
        layout.store %hv, %l, @gpur_layer::@surf[%i] : i64, !llvm.ptr
        layout.store %hv, %l, @gpur_layer::@view[%i] : i64, !llvm.ptr
      }
      %ef = arith.cmpi eq, %e, %c0 : i64
      %en = arith.select %ef, %t, %e : i64
      scf.yield %en : i64
    }
    %vgood = arith.cmpi eq, %verr, %c0 : i64
    %vtw = arith.select %vgood, %nw, %c0 : i64
    %vth = arith.select %vgood, %nh, %c0 : i64
    layout.store %vtw, %l, @gpur_layer::@tw : i64, !llvm.ptr
    layout.store %vth, %l, @gpur_layer::@th : i64, !llvm.ptr
    func.call @fail(%r, %verr) : (!llvm.ptr, i64) -> ()
    %vres = arith.select %vgood, %l, %z : !llvm.ptr
    return %vres : !llvm.ptr
  ^virgl:
    %ve = llvm.call @virgl_new(%c256) : (i64) -> !llvm.ptr
    %nve = llvm.icmp "eq" %ve, %z : !llvm.ptr
    cf.cond_br %nve, ^oom, ^objs
  ^objs:
    %tgt = layout.constant @PIPE_TEXTURE_2D
    %unorm = layout.constant @VIRGL_FORMAT_B8G8R8A8_UNORM
    %srgb = layout.constant @VIRGL_FORMAT_B8G8R8A8_SRGB
    %rt = layout.constant @VIRGL_BIND_RENDER_TARGET
    %sv = layout.constant @VIRGL_BIND_SAMPLER_VIEW
    %bind = arith.ori %rt, %sv : i64
    %tys = layout.constant @VIRGL_OBJECT_SURFACE
    %tyv = layout.constant @VIRGL_OBJECT_SAMPLER_VIEW
    %err = scf.for %i = %c0 to %c3 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %old = layout.load %l, @gpur_layer::@res[%i] : !llvm.ptr -> i64
      %hadold = arith.cmpi ne, %old, %c0 : i64
      scf.if %hadold {
        %hs = layout.load %l, @gpur_layer::@surf[%i] : !llvm.ptr -> i64
        %hv = layout.load %l, @gpur_layer::@view[%i] : !llvm.ptr -> i64
        llvm.call @virgl_destroy(%ve, %tys, %hs) : (!llvm.ptr, i64, i64) -> ()
        llvm.call @virgl_destroy(%ve, %tyv, %hv) : (!llvm.ptr, i64, i64) -> ()
      }
      %id = llvm.call @gpu_resource_id() : () -> i64
      %t0 = llvm.call @gpu_resource_create_3d(%id, %tgt, %unorm, %bind, %nw, %nh) : (i64, i64, i64, i64, i64, i64) -> i64
      %e0 = func.call @check(%r, %t0) : (!llvm.ptr, i64) -> i64
      %t1 = llvm.call @gpu_ctx_attach_resource(%ctx, %id) : (i64, i64) -> i64
      %e1 = func.call @check(%r, %t1) : (!llvm.ptr, i64) -> i64
      // L is drawn and read in linear light (sRGB views); B1, B2 hold the
      // encoded values the blur filters.
      %isl = arith.cmpi eq, %i, %c0 : i64
      %fmt = arith.select %isl, %srgb, %unorm : i64
      %hs2 = func.call @handle(%r) : (!llvm.ptr) -> i64
      %hv2 = func.call @handle(%r) : (!llvm.ptr) -> i64
      llvm.call @virgl_surface(%ve, %hs2, %id, %fmt) : (!llvm.ptr, i64, i64, i64) -> ()
      llvm.call @virgl_sampler_view(%ve, %hv2, %id, %fmt) : (!llvm.ptr, i64, i64, i64) -> ()
      layout.store %id, %l, @gpur_layer::@res[%i] : i64, !llvm.ptr
      layout.store %hs2, %l, @gpur_layer::@surf[%i] : i64, !llvm.ptr
      layout.store %hv2, %l, @gpur_layer::@view[%i] : i64, !llvm.ptr
      scf.if %hadold {
        %u = llvm.call @gpu_resource_unref(%old) : (i64) -> i64
      }
      %ei = func.call @first(%e0, %e1) : (i64, i64) -> i64
      %en = func.call @first(%e, %ei) : (i64, i64) -> i64
      scf.yield %en : i64
    }
    %vd = llvm.call @virgl_data(%ve) : (!llvm.ptr) -> !llvm.ptr
    %vn = llvm.call @virgl_bytes(%ve) : (!llvm.ptr) -> i64
    %t2 = llvm.call @gpu_submit_3d(%ctx, %vd, %vn, %c0, %gfence) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @virgl_free(%ve) : (!llvm.ptr) -> ()
    %e2 = func.call @check(%r, %t2) : (!llvm.ptr, i64) -> i64
    %eall = func.call @first(%err, %e2) : (i64, i64) -> i64
    %good = arith.cmpi eq, %eall, %c0 : i64
    // A slot whose textures failed is remade by its next use (size 0),
    // as with Venus: no later frame draws into broken targets.
    %gtw = arith.select %good, %nw, %c0 : i64
    %gth = arith.select %good, %nh, %c0 : i64
    layout.store %gtw, %l, @gpur_layer::@tw : i64, !llvm.ptr
    layout.store %gth, %l, @gpur_layer::@th : i64, !llvm.ptr
    %res = arith.select %good, %l, %z : !llvm.ptr
    return %res : !llvm.ptr
  }

  // Sets the current clip box.
  func.func private @set_box(%r: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64) {
    layout.store %x0, %r, @gpur::@cx0 : i64, !llvm.ptr
    layout.store %y0, %r, @gpur::@cy0 : i64, !llvm.ptr
    layout.store %x1, %r, @gpur::@cx1 : i64, !llvm.ptr
    layout.store %y1, %r, @gpur::@cy1 : i64, !llvm.ptr
    return
  }

  // A textured quad over [x0, x1) x [y0, y1) showing texels [0, u1) x
  // [0, v1) of view v.
  func.func private @layer_quad(%r: !llvm.ptr, %pipe: i64, %v: i64, %x0: i64, %y0: i64, %x1: i64, %y1: i64, %u1: f32, %v1: f32, %color: i64, %par: !llvm.ptr) {
    %c13 = arith.constant 13 : i64
    %zf = arith.constant 0.0 : f32
    %fx0 = func.call @f(%x0) : (i64) -> f32
    %fy0 = func.call @f(%y0) : (i64) -> f32
    %fx1 = func.call @f(%x1) : (i64) -> f32
    %fy1 = func.call @f(%y1) : (i64) -> f32
    func.call @quad(%r, %pipe, %v, %c13, %fx0, %fy0, %fx1, %fy1, %zf, %zf, %u1, %v1, %color, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, f32, f32, f32, f32, i64, !llvm.ptr) -> ()
    return
  }

  // Effect push of pop q: its slot and layer pass (the draws that follow
  // go there, unclipped within the layer box).  The previous state goes
  // to save[6] {cx0, cy0, cx1, cy1, clip, op}.  Returns the slot, or -1
  // when the group draws nothing (empty layer) or failed (latched).
  func.func private @group_push(%r: !llvm.ptr, %s: !llvm.ptr, %q: i64, %save: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %neg = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %bx = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %k = llvm.call @scene_layer_box(%s, %q, %bx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %x0 = layout.load %bx, @box::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %bx, @box::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %bx, @box::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %bx, @box::@y1 : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    %hw = arith.cmpi sgt, %w, %c0 : i64
    %hh = arith.cmpi sgt, %h, %c0 : i64
    %some = arith.andi %hw, %hh : i1
    cf.cond_br %some, ^slot, ^none
  ^none:
    return %neg : i64
  ^slot:
    %slot = layout.load %r, @gpur::@lay_used : !llvm.ptr -> i64
    %l = func.call @slot_get(%r, %slot, %w, %h) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %nl = llvm.icmp "eq" %l, %z : !llvm.ptr
    cf.cond_br %nl, ^none, ^op
  ^op:
    %s1 = arith.addi %slot, %c1 : i64
    layout.store %s1, %r, @gpur::@lay_used : i64, !llvm.ptr
    %tw = layout.load %l, @gpur_layer::@tw : !llvm.ptr -> i64
    %th = layout.load %l, @gpur_layer::@th : !llvm.ptr -> i64
    %surf = layout.load %l, @gpur_layer::@surf[%c0] : !llvm.ptr -> i64
    %op = func.call @op_new(%r, %surf, %tw, %th, %x0, %y0, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %q0 = layout.load %r, @gpur::@cx0 : !llvm.ptr -> i64
    %q1 = layout.load %r, @gpur::@cy0 : !llvm.ptr -> i64
    %q2 = layout.load %r, @gpur::@cx1 : !llvm.ptr -> i64
    %q3 = layout.load %r, @gpur::@cy1 : !llvm.ptr -> i64
    %qk = layout.load %r, @gpur::@cur_clip : !llvm.ptr -> i64
    %qo = layout.load %r, @gpur::@cur_op : !llvm.ptr -> i64
    llvm.store %q0, %save : i64, !llvm.ptr
    %s1p = llvm.getelementptr %save[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %s2p = llvm.getelementptr %save[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %s3p = llvm.getelementptr %save[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %s4p = llvm.getelementptr %save[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %s5p = llvm.getelementptr %save[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %q1, %s1p : i64, !llvm.ptr
    llvm.store %q2, %s2p : i64, !llvm.ptr
    llvm.store %q3, %s3p : i64, !llvm.ptr
    llvm.store %qk, %s4p : i64, !llvm.ptr
    llvm.store %qo, %s5p : i64, !llvm.ptr
    func.call @set_box(%r, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    layout.store %c0, %r, @gpur::@cur_clip : i64, !llvm.ptr
    layout.store %op, %r, @gpur::@cur_op : i64, !llvm.ptr
    return %slot : i64
  }

  // Effect pop q of the group in slot (pushed with save): its layer pass
  // completes, the blur passes follow, and the composite goes to the
  // parent with the parent's clip state restored.
  func.func private @group_pop(%r: !llvm.ptr, %s: !llvm.ptr, %q: i64, %slot: i64, %save: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %zf = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %white = arith.constant 4294967295 : i64
    %lop = layout.load %r, @gpur::@cur_op : !llvm.ptr -> i64
    func.call @order_add(%r, %lop) : (!llvm.ptr, i64) -> ()
    %lsz = layout.size @gpur_layer
    %lays = layout.load %r, @gpur::@lays : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %slot, %lsz : i64
    %l = llvm.getelementptr %lays[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tw = layout.load %l, @gpur_layer::@tw : !llvm.ptr -> i64
    %th = layout.load %l, @gpur_layer::@th : !llvm.ptr -> i64
    %bx = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %kind = llvm.call @scene_layer_box(%s, %q, %bx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %x0 = layout.load %bx, @box::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %bx, @box::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %bx, @box::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %bx, @box::@y1 : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    %fw = func.call @f(%w) : (i64) -> f32
    %fh = func.call @f(%h) : (i64) -> f32
    %ftw = func.call @f(%tw) : (i64) -> f32
    %fth = func.call @f(%th) : (i64) -> f32
    %u1 = arith.divf %fw, %ftw : f32
    %v1 = arith.divf %fh, %fth : f32
    %itw = arith.divf %one, %ftw : f32
    %ith = arith.divf %one, %fth : f32
    %fx = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    llvm.call @scene_effect(%s, %q, %fx) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %f1 = llvm.getelementptr %fx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %f2 = llvm.getelementptr %fx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %f3 = llvm.getelementptr %fx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %f4 = llvm.getelementptr %fx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %f5 = llvm.getelementptr %fx[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %rad = llvm.load %f1 : !llvm.ptr -> i64
    %dx = llvm.load %f2 : !llvm.ptr -> i64
    %dy = llvm.load %f3 : !llvm.ptr -> i64
    %scol = llvm.load %f4 : !llvm.ptr -> i64
    %alpha = llvm.load %f5 : !llvm.ptr -> i64
    %vl = layout.load %l, @gpur_layer::@view[%c0] : !llvm.ptr -> i64
    %v1h = layout.load %l, @gpur_layer::@view[%c1] : !llvm.ptr -> i64
    %v2h = layout.load %l, @gpur_layer::@view[%c2] : !llvm.ptr -> i64
    %sb1 = layout.load %l, @gpur_layer::@surf[%c1] : !llvm.ptr -> i64
    %sb2 = layout.load %l, @gpur_layer::@surf[%c2] : !llvm.ptr -> i64
    %par = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
    %blurk = layout.constant @SCENE_FX_BLUR
    %shadowk = layout.constant @SCENE_FX_SHADOW
    %isbl = arith.cmpi eq, %kind, %blurk : i64
    %issh = arith.cmpi eq, %kind, %shadowk : i64
    %blurs = arith.ori %isbl, %issh : i1
    scf.if %blurs {
      // Three box passes, each horizontal (into B1) then vertical (into
      // B2); the first reads L converting it.
      func.call @set_box(%r, %x0, %y0, %x1, %y1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      layout.store %c0, %r, @gpur::@cur_clip : i64, !llvm.ptr
      %fr = func.call @f(%rad) : (i64) -> f32
      scf.for %pass = %c0 to %c3 step %c1 : i64 {
        %firstp = arith.cmpi eq, %pass, %c0 : i64
        %clr = arith.extui %firstp : i1 to i64
        %conv = arith.select %firstp, %one, %zf : f32
        %src = arith.select %firstp, %vl, %v2h : i64
        %oph = func.call @op_new(%r, %sb1, %tw, %th, %x0, %y0, %clr) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        layout.store %oph, %r, @gpur::@cur_op : i64, !llvm.ptr
        func.call @par8(%par, %itw, %zf, %fr, %conv, %zf, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
        func.call @layer_quad(%r, %c11, %src, %x0, %y0, %x1, %y1, %u1, %v1, %white, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, f32, f32, i64, !llvm.ptr) -> ()
        func.call @order_add(%r, %oph) : (!llvm.ptr, i64) -> ()
        %opv = func.call @op_new(%r, %sb2, %tw, %th, %x0, %y0, %clr) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        layout.store %opv, %r, @gpur::@cur_op : i64, !llvm.ptr
        func.call @par8(%par, %zf, %ith, %fr, %zf, %zf, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
        func.call @layer_quad(%r, %c11, %v1h, %x0, %y0, %x1, %y1, %u1, %v1, %white, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, f32, f32, i64, !llvm.ptr) -> ()
        func.call @order_add(%r, %opv) : (!llvm.ptr, i64) -> ()
      }
    }
    // The parent's state.
    %q0 = llvm.load %save : !llvm.ptr -> i64
    %s1p = llvm.getelementptr %save[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %s2p = llvm.getelementptr %save[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %s3p = llvm.getelementptr %save[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %s4p = llvm.getelementptr %save[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %s5p = llvm.getelementptr %save[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %q1 = llvm.load %s1p : !llvm.ptr -> i64
    %q2 = llvm.load %s2p : !llvm.ptr -> i64
    %q3 = llvm.load %s3p : !llvm.ptr -> i64
    %qk = llvm.load %s4p : !llvm.ptr -> i64
    %qo = llvm.load %s5p : !llvm.ptr -> i64
    func.call @set_box(%r, %q0, %q1, %q2, %q3) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    layout.store %qk, %r, @gpur::@cur_clip : i64, !llvm.ptr
    layout.store %qo, %r, @gpur::@cur_op : i64, !llvm.ptr
    func.call @par8(%par, %zf, %zf, %zf, %zf, %zf, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
    scf.if %isbl {
      func.call @layer_quad(%r, %c4, %v2h, %x0, %y0, %x1, %y1, %u1, %v1, %white, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, f32, f32, i64, !llvm.ptr) -> ()
    } else {
      scf.if %issh {
        %sx0 = arith.addi %x0, %dx : i64
        %sy0 = arith.addi %y0, %dy : i64
        %sx1 = arith.addi %x1, %dx : i64
        %sy1 = arith.addi %y1, %dy : i64
        func.call @layer_quad(%r, %c12, %v2h, %sx0, %sy0, %sx1, %sy1, %u1, %v1, %scol, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, f32, f32, i64, !llvm.ptr) -> ()
      }
      // The layer itself at the group's opacity (255 but for opacity
      // groups): a grey premultiplied colour whose alpha is the opacity.
      %a8 = arith.shli %alpha, %c24 : i64
      %g16 = arith.constant 16 : i64
      %g8 = arith.constant 8 : i64
      %ar = arith.shli %alpha, %g16 : i64
      %ag = arith.shli %alpha, %g8 : i64
      %c0a = arith.ori %a8, %ar : i64
      %c0b = arith.ori %c0a, %ag : i64
      %gray = arith.ori %c0b, %alpha : i64
      func.call @layer_quad(%r, %c10, %vl, %x0, %y0, %x1, %y1, %u1, %v1, %gray, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, f32, f32, i64, !llvm.ptr) -> ()
    }
    return
  }

  //===-- frames ------------------------------------------------------------===//

  // {x, y, w, h} at rects[k].
  func.func private @rect_at(%rects: !llvm.ptr, %k: i64) -> (i64, i64, i64, i64) {
    %c4 = arith.constant 4 : i64
    %o = arith.muli %k, %c4 : i64
    %p = llvm.getelementptr %rects[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %p[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %x = llvm.load %p : !llvm.ptr -> i64
    %y = llvm.load %p1 : !llvm.ptr -> i64
    %w = llvm.load %p2 : !llvm.ptr -> i64
    %h = llvm.load %p3 : !llvm.ptr -> i64
    return %x, %y, %w, %h : i64, i64, i64, i64
  }

  // CONST[0] of the vertex shader for a pass whose texel (0, 0) is scene
  // point (x0, y0) and whose viewport is w x h: (2 / w, 2 / h, -1 - 2 x0
  // / w, -1 - 2 y0 / h).
  func.func private @vs_consts(%enc: !llvm.ptr, %x0: i64, %y0: i64, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %two = arith.constant 2.0 : f32
    %mone = arith.constant -1.0 : f32
    %fw = func.call @f(%w) : (i64) -> f32
    %fh = func.call @f(%h) : (i64) -> f32
    %fx = func.call @f(%x0) : (i64) -> f32
    %fy = func.call @f(%y0) : (i64) -> f32
    %sx = arith.divf %two, %fw : f32
    %sy = arith.divf %two, %fh : f32
    %ox0 = arith.mulf %fx, %sx : f32
    %oy0 = arith.mulf %fy, %sy : f32
    %ox = arith.subf %mone, %ox0 : f32
    %oy = arith.subf %mone, %oy0 : f32
    %k4 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %bx = arith.bitcast %sx : f32 to i32
    %by = arith.bitcast %sy : f32 to i32
    %bz = arith.bitcast %ox : f32 to i32
    %bw = arith.bitcast %oy : f32 to i32
    %wx = arith.extui %bx : i32 to i64
    %wy = arith.extui %by : i32 to i64
    %wz = arith.extui %bz : i32 to i64
    %ww = arith.extui %bw : i32 to i64
    llvm.store %wx, %k4 : i64, !llvm.ptr
    %k41 = llvm.getelementptr %k4[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %k42 = llvm.getelementptr %k4[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %k43 = llvm.getelementptr %k4[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %wy, %k41 : i64, !llvm.ptr
    llvm.store %wz, %k42 : i64, !llvm.ptr
    llvm.store %ww, %k43 : i64, !llvm.ptr
    %vsty = layout.constant @PIPE_SHADER_VERTEX
    llvm.call @virgl_constants(%enc, %vsty, %k4, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // Sorts the frame's draws by render pass (a stable counting sort into
  // @draws2, then the two arrays swap), so each pass plays its own span
  // instead of scanning every draw (passes x draws, the target's once
  // per damage rectangle): @spans[2 k], [2 k + 1] = first draw and draw
  // count of pass k.  A frame of the target alone stays in place.  0 or
  // -ENOMEM (latched).
  func.func private @pass_spans(%r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nd = layout.load %r, @gpur::@ndraws : !llvm.ptr -> i64
    %no = layout.load %r, @gpur::@nops : !llvm.ptr -> i64
    %scap = layout.load %r, @gpur::@spans_cap : !llvm.ptr -> i64
    %sgrow = arith.cmpi ugt, %no, %scap : i64
    cf.cond_br %sgrow, ^sgrow, ^count
  ^sgrow:
    %sc2 = arith.muli %no, %c2 : i64
    %snc = arith.maxui %sc2, %c16 : i64
    %sb = arith.muli %snc, %c16 : i64
    %ns = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %nsn = llvm.icmp "eq" %ns, %z : !llvm.ptr
    cf.cond_br %nsn, ^oom, ^sput
  ^sput:
    %os = layout.load %r, @gpur::@spans : !llvm.ptr -> !llvm.ptr
    %hos = llvm.icmp "ne" %os, %z : !llvm.ptr
    scf.if %hos {
      llvm.call @free(%os) : (!llvm.ptr) -> ()
    }
    layout.store %ns, %r, @gpur::@spans : !llvm.ptr, !llvm.ptr
    layout.store %snc, %r, @gpur::@spans_cap : i64, !llvm.ptr
    cf.br ^count
  ^count:
    %sp = layout.load %r, @gpur::@spans : !llvm.ptr -> !llvm.ptr
    %ds = layout.load %r, @gpur::@draws : !llvm.ptr -> !llvm.ptr
    %dsz = layout.size @gpur_draw
    %one = arith.cmpi eq, %no, %c1 : i64
    cf.cond_br %one, ^single, ^counts
  ^single:
    llvm.store %c0, %sp : i64, !llvm.ptr
    %sp1 = llvm.getelementptr %sp[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %nd, %sp1 : i64, !llvm.ptr
    return %c0 : i64
  ^counts:
    scf.for %k = %c0 to %no step %c1 : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %kp = llvm.getelementptr %sp[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kn = llvm.getelementptr %kp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c0, %kn : i64, !llvm.ptr
    }
    scf.for %j = %c0 to %nd step %c1 : i64 {
      %o = arith.muli %j, %dsz : i64
      %d = llvm.getelementptr %ds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = layout.load %d, @gpur_draw::@op : !llvm.ptr -> i64
      %o2 = arith.muli %op, %c2 : i64
      %kp = llvm.getelementptr %sp[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kn = llvm.getelementptr %kp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %v = llvm.load %kn : !llvm.ptr -> i64
      %v1 = arith.addi %v, %c1 : i64
      llvm.store %v1, %kn : i64, !llvm.ptr
    }
    // Each pass's first draw; [2 k] then serves as its cursor.
    %tot = scf.for %k = %c0 to %no step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %kp = llvm.getelementptr %sp[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kn = llvm.getelementptr %kp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %acc, %kp : i64, !llvm.ptr
      %v = llvm.load %kn : !llvm.ptr -> i64
      %acc1 = arith.addi %acc, %v : i64
      scf.yield %acc1 : i64
    }
    %dcap = layout.load %r, @gpur::@draws_cap : !llvm.ptr -> i64
    %d2cap = layout.load %r, @gpur::@draws2_cap : !llvm.ptr -> i64
    %dgrow = arith.cmpi ult, %d2cap, %dcap : i64
    cf.cond_br %dgrow, ^dgrow, ^place
  ^dgrow:
    %db = arith.muli %dcap, %dsz : i64
    %nb = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
    %nbn = llvm.icmp "eq" %nb, %z : !llvm.ptr
    cf.cond_br %nbn, ^oom, ^dput
  ^dput:
    %ob = layout.load %r, @gpur::@draws2 : !llvm.ptr -> !llvm.ptr
    %hob = llvm.icmp "ne" %ob, %z : !llvm.ptr
    scf.if %hob {
      llvm.call @free(%ob) : (!llvm.ptr) -> ()
    }
    layout.store %nb, %r, @gpur::@draws2 : !llvm.ptr, !llvm.ptr
    layout.store %dcap, %r, @gpur::@draws2_cap : i64, !llvm.ptr
    cf.br ^place
  ^place:
    %dst = layout.load %r, @gpur::@draws2 : !llvm.ptr -> !llvm.ptr
    scf.for %j = %c0 to %nd step %c1 : i64 {
      %o = arith.muli %j, %dsz : i64
      %d = llvm.getelementptr %ds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = layout.load %d, @gpur_draw::@op : !llvm.ptr -> i64
      %o2 = arith.muli %op, %c2 : i64
      %kp = llvm.getelementptr %sp[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %at = llvm.load %kp : !llvm.ptr -> i64
      %ao = arith.muli %at, %dsz : i64
      %q = llvm.getelementptr %dst[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp = llvm.call @memcpy(%q, %d, %dsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %at1 = arith.addi %at, %c1 : i64
      llvm.store %at1, %kp : i64, !llvm.ptr
    }
    // The cursors ended one span on: back to each span's first draw.
    scf.for %k = %c0 to %no step %c1 : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %kp = llvm.getelementptr %sp[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kn = llvm.getelementptr %kp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %e = llvm.load %kp : !llvm.ptr -> i64
      %v = llvm.load %kn : !llvm.ptr -> i64
      %f = arith.subi %e, %v : i64
      llvm.store %f, %kp : i64, !llvm.ptr
    }
    %d2c = layout.load %r, @gpur::@draws2_cap : !llvm.ptr -> i64
    layout.store %dst, %r, @gpur::@draws : !llvm.ptr, !llvm.ptr
    layout.store %ds, %r, @gpur::@draws2 : !llvm.ptr, !llvm.ptr
    layout.store %d2c, %r, @gpur::@draws_cap : i64, !llvm.ptr
    layout.store %dcap, %r, @gpur::@draws2_cap : i64, !llvm.ptr
    return %c0 : i64
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    return %enomem : i64
  }

  // The draws of render pass op (its span of the sorted draws,
  // @pass_spans), each scissored to its clip box within [bx0, bx1) x
  // [by0, by1) (scene coordinates; the pass's texel (0, 0) is (ox, oy)),
  // the scissor set only when it changes; st = {last pipeline, view, clip
  // entry}, -1 forcing a bind.  Returns the draw calls made.
  func.func private @play(%r: !llvm.ptr, %enc: !llvm.ptr, %op: i64, %ox: i64, %oy: i64, %bx0: i64, %by0: i64, %bx1: i64, %by1: i64, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c18 = arith.constant 18 : i64
    %fsty = layout.constant @PIPE_SHADER_FRAGMENT
    %tri = layout.constant @PIPE_PRIM_TRIANGLES
    %sp = layout.load %r, @gpur::@spans : !llvm.ptr -> !llvm.ptr
    %o2 = arith.muli %op, %c2 : i64
    %spf = llvm.getelementptr %sp[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %spn = llvm.getelementptr %spf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %d0 = llvm.load %spf : !llvm.ptr -> i64
    %dn = llvm.load %spn : !llvm.ptr -> i64
    %d1 = arith.addi %d0, %dn : i64
    %ds = layout.load %r, @gpur::@draws : !llvm.ptr -> !llvm.ptr
    %dsz = layout.size @gpur_draw
    %stv = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %stk = llvm.getelementptr %st[2] : (!llvm.ptr) -> !llvm.ptr, i64
    // The last scissor set (x0 = min: none yet).
    %c4 = arith.constant 4 : i64
    %nos = arith.constant -9223372036854775808 : i64
    %sc = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %nos, %sc : i64, !llvm.ptr
    %sc1 = llvm.getelementptr %sc[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sc2 = llvm.getelementptr %sc[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %sc3 = llvm.getelementptr %sc[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %calls = scf.for %j = %d0 to %d1 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %o = arith.muli %j, %dsz : i64
      %d = llvm.getelementptr %ds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q0 = layout.load %d, @gpur_draw::@cx0 : !llvm.ptr -> i64
      %q1 = layout.load %d, @gpur_draw::@cy0 : !llvm.ptr -> i64
      %q2 = layout.load %d, @gpur_draw::@cx1 : !llvm.ptr -> i64
      %q3 = layout.load %d, @gpur_draw::@cy1 : !llvm.ptr -> i64
      %s0 = arith.maxsi %bx0, %q0 : i64
      %s1 = arith.maxsi %by0, %q1 : i64
      %s2 = arith.minsi %bx1, %q2 : i64
      %s3 = arith.minsi %by1, %q3 : i64
      %wide = arith.cmpi slt, %s0, %s2 : i64
      %tall = arith.cmpi slt, %s1, %s3 : i64
      %vis = arith.andi %wide, %tall : i1
      %na = scf.if %vis -> (i64) {
        %t0 = arith.subi %s0, %ox : i64
        %t1 = arith.subi %s1, %oy : i64
        %t2 = arith.subi %s2, %ox : i64
        %t3 = arith.subi %s3, %oy : i64
        %l0 = llvm.load %sc : !llvm.ptr -> i64
        %l1 = llvm.load %sc1 : !llvm.ptr -> i64
        %l2 = llvm.load %sc2 : !llvm.ptr -> i64
        %l3 = llvm.load %sc3 : !llvm.ptr -> i64
        %sn0 = arith.cmpi ne, %t0, %l0 : i64
        %sn1 = arith.cmpi ne, %t1, %l1 : i64
        %sn2 = arith.cmpi ne, %t2, %l2 : i64
        %sn3 = arith.cmpi ne, %t3, %l3 : i64
        %n01 = arith.ori %sn0, %sn1 : i1
        %n23 = arith.ori %sn2, %sn3 : i1
        %newsc = arith.ori %n01, %n23 : i1
        scf.if %newsc {
          llvm.call @virgl_scissor(%enc, %t0, %t1, %t2, %t3) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          llvm.store %t0, %sc : i64, !llvm.ptr
          llvm.store %t1, %sc1 : i64, !llvm.ptr
          llvm.store %t2, %sc2 : i64, !llvm.ptr
          llvm.store %t3, %sc3 : i64, !llvm.ptr
        }
        %kc = layout.load %d, @gpur_draw::@clip : !llvm.ptr -> i64
        %lk = llvm.load %stk : !llvm.ptr -> i64
        %newk = arith.cmpi ne, %kc, %lk : i64
        scf.if %newk {
          %words = layout.constant @GPUR_CLIP_ENTRY
          %cl = layout.load %r, @gpur::@clips : !llvm.ptr -> !llvm.ptr
          %ko = arith.muli %kc, %words : i64
          %kp = llvm.getelementptr %cl[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.call @virgl_constants(%enc, %fsty, %kp, %words) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
          llvm.store %kc, %stk : i64, !llvm.ptr
        }
        %pipe = layout.load %d, @gpur_draw::@pipe : !llvm.ptr -> i64
        %view = layout.load %d, @gpur_draw::@view : !llvm.ptr -> i64
        %samp = layout.load %d, @gpur_draw::@sampler : !llvm.ptr -> i64
        %lp = llvm.load %st : !llvm.ptr -> i64
        %lv = llvm.load %stv : !llvm.ptr -> i64
        %newp = arith.cmpi ne, %pipe, %lp : i64
        scf.if %newp {
          %hf = func.call @h_fs(%pipe) : (i64) -> i64
          llvm.call @virgl_bind_shader(%enc, %hf, %fsty) : (!llvm.ptr, i64, i64) -> ()
          %hb = func.call @h_blend(%pipe) : (i64) -> i64
          %tyb = layout.constant @VIRGL_OBJECT_BLEND
          llvm.call @virgl_bind(%enc, %tyb, %hb) : (!llvm.ptr, i64, i64) -> ()
          llvm.store %pipe, %st : i64, !llvm.ptr
        }
        %hasv = arith.cmpi ne, %view, %c0 : i64
        %newv = arith.cmpi ne, %view, %lv : i64
        %chg = arith.ori %newv, %newp : i1
        %setv = arith.andi %hasv, %chg : i1
        scf.if %setv {
          // ycbcr: three views (luma nearest, chroma bilinear); paths:
          // the paint (or the segments again) and the segments (nearest);
          // the others one.
          %isyc = arith.cmpi eq, %pipe, %c7 : i64
          %isp8 = arith.cmpi eq, %pipe, %c8 : i64
          %isp9 = arith.cmpi eq, %pipe, %c9 : i64
          %isp = arith.ori %isp8, %isp9 : i1
          %n2 = arith.select %isp, %c2, %c1 : i64
          %nviews = arith.select %isyc, %c3, %n2 : i64
          %vs = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
          %ss = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
          llvm.store %view, %vs : i64, !llvm.ptr
          llvm.store %samp, %ss : i64, !llvm.ptr
          %v1 = arith.addi %view, %c1 : i64
          %v2 = arith.addi %v1, %c1 : i64
          %vp1 = llvm.getelementptr %vs[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %vp2 = llvm.getelementptr %vs[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %sp1 = llvm.getelementptr %ss[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %sp2 = llvm.getelementptr %ss[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %w1 = arith.select %isp, %c18, %v1 : i64
          %x1 = arith.select %isp, %c13, %c12 : i64
          llvm.store %w1, %vp1 : i64, !llvm.ptr
          llvm.store %v2, %vp2 : i64, !llvm.ptr
          llvm.store %x1, %sp1 : i64, !llvm.ptr
          llvm.store %c12, %sp2 : i64, !llvm.ptr
          llvm.call @virgl_sampler_views(%enc, %fsty, %vs, %nviews) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
          llvm.call @virgl_sampler_states(%enc, %fsty, %ss, %nviews) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
          llvm.store %view, %stv : i64, !llvm.ptr
        }
        %first = layout.load %d, @gpur_draw::@first : !llvm.ptr -> i64
        %count = layout.load %d, @gpur_draw::@count : !llvm.ptr -> i64
        llvm.call @virgl_draw(%enc, %tri, %first, %count) : (!llvm.ptr, i64, i64, i64) -> ()
        %a1 = arith.addi %a, %c1 : i64
        scf.yield %a1 : i64
      } else {
        scf.yield %a : i64
      }
      scf.yield %na : i64
    }
    return %calls : i64
  }

  // Bins the path commands the frame draws (those meeting the damage's
  // bounding box, or inside an effect group) in parallel
  // (render/tilebin.mlir tilebin_seg_paths, the CPU renderer's segment
  // pass), twice at most (a second build sized by the first's
  // reservations), and uploads their segments.  0 or -errno.
  func.func private @paths(%r: !llvm.ptr, %s: !llvm.ptr, %bins: !llvm.ptr, %bx0: i64, %by0: i64, %bx1: i64, %by1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enospc = arith.constant -28 : i64
    %pool = layout.load %r, @gpur::@segpool : !llvm.ptr -> !llvm.ptr
    %res:2 = scf.while (%try = %c0, %err = %enospc) : (i64, i64) -> (i64, i64) {
      %again = arith.cmpi eq, %err, %enospc : i64
      %left = arith.cmpi slt, %try, %c2 : i64
      %go = arith.andi %again, %left : i1
      scf.condition(%go) %try, %err : i64, i64
    } do {
    ^bb0(%try: i64, %err: i64):
      %e = llvm.call @tilebin_seg_paths(%bins, %pool, %s, %bx0, %by0, %bx1, %by1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %t1 = arith.addi %try, %c1 : i64
      scf.yield %t1, %e : i64, i64
    }
    %ok = arith.cmpi eq, %res#1, %c0 : i64
    cf.cond_br %ok, ^up, ^out(%res#1 : i64)
  ^up:
    %ns = layout.load %bins, @tilebin::@nsegs : !llvm.ptr -> i64
    %some = arith.cmpi sgt, %ns, %c0 : i64
    %u = scf.if %some -> (i64) {
      %x = func.call @segs_upload(%r, %bins, %ns) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    cf.br ^out(%u : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // Scene command id (c) of scene s in the count pass: a path's tile
  // quads (@emit_path) or @emit (clip stack at stack, depth open clips:
  // the new depth), counted; the quads it draws become its job (its
  // texture view resolved on the way, @image_view, @shadow_view).
  func.func private @command(%r: !llvm.ptr, %s: !llvm.ptr, %bins: !llvm.ptr, %id: i64, %c: !llvm.ptr, %stack: !llvm.ptr, %depth: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nv0 = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %g0 = layout.load %r, @gpur::@nglyphs : !llvm.ptr -> i64
    layout.store %c1, %r, @gpur::@incmd : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@jview : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@jlin : i64, !llvm.ptr
    %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
    %ispath = arith.cmpi eq, %kind, %c11 : i64
    %d = scf.if %ispath -> (i64) {
      func.call @emit_path(%r, %s, %bins, %id, %c) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      scf.yield %depth : i64
    } else {
      %d2 = func.call @emit(%r, %c, %stack, %depth) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %d2 : i64
    }
    layout.store %c0, %r, @gpur::@incmd : i64, !llvm.ptr
    %nv1 = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %drew = arith.cmpi sgt, %nv1, %nv0 : i64
    scf.if %drew {
      %cnt = arith.subi %nv1, %nv0 : i64
      %j = func.call @job_new(%r, %nv0, %cnt) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %j, %z : !llvm.ptr
      scf.if %ok {
        %v = layout.load %r, @gpur::@jview : !llvm.ptr -> i64
        layout.store %c, %j, @gpur_job::@cmd : !llvm.ptr, !llvm.ptr
        layout.store %id, %j, @gpur_job::@id : i64, !llvm.ptr
        %g1 = layout.load %r, @gpur::@nglyphs : !llvm.ptr -> i64
        %gn = arith.subi %g1, %g0 : i64
        layout.store %v, %j, @gpur_job::@view : i64, !llvm.ptr
        %jl = layout.load %r, @gpur::@jlin : !llvm.ptr -> i64
        layout.store %jl, %j, @gpur_job::@lin : i64, !llvm.ptr
        layout.store %g0, %j, @gpur_job::@g0 : i64, !llvm.ptr
        layout.store %gn, %j, @gpur_job::@gn : i64, !llvm.ptr
      }
    }
    return %d : i64
  }

  // The fill ranges for nj jobs: @fill_force when gpur_fill_ranges
  // forces them, else one per GRAIN (512) jobs up to sched_parallel_width() (not
  // asked below two grains), at least one.
  func.func private @fill_ranges(%r: !llvm.ptr, %nj: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %grain = arith.constant 512 : i64
    %fg = llvm.mlir.addressof @fill_force : !llvm.ptr
    %forced = llvm.load %fg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %isf = arith.cmpi sgt, %forced, %c0 : i64
    %q = arith.divui %nj, %grain : i64
    %split = arith.cmpi sgt, %q, %c1 : i64
    %k = scf.if %isf -> (i64) {
      scf.yield %forced : i64
    } else {
      %k1 = scf.if %split -> (i64) {
        %w = func.call @sched_parallel_width() : () -> i64
        %m = arith.minsi %w, %q : i64
        %k2 = arith.maxsi %m, %c1 : i64
        scf.yield %k2 : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %k1 : i64
    }
    return %k : i64
  }

  // The first of the nj jobs at jobs whose first vertex is at least v
  // (jobs are in vertex order): binary search, O(log nj).
  func.func private @job_at(%jobs: !llvm.ptr, %nj: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %jsz = layout.size @gpur_job
    %res:2 = scf.while (%lo = %c0, %hi = %nj) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %lo, %hi : i64
      scf.condition(%more) %lo, %hi : i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64):
      %sum = arith.addi %lo, %hi : i64
      %mid = arith.shrui %sum, %c1 : i64
      %o = arith.muli %mid, %jsz : i64
      %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %f = layout.load %j, @gpur_job::@first : !llvm.ptr -> i64
      %below = arith.cmpi slt, %f, %v : i64
      %m1 = arith.addi %mid, %c1 : i64
      %nlo = arith.select %below, %m1, %lo : i64
      %nhi = arith.select %below, %hi, %mid : i64
      scf.yield %nlo, %nhi : i64, i64
    }
    return %res#0 : i64
  }

  // Job j drawn by fill range f: its state (clip box, shape clip entry,
  // render pass, texture view) and first vertex restored, then its quad
  // (@quad_rgba) or its command as the count pass ran it (@emit_path,
  // @emit: drawing commands never touch the clip stack).
  func.func private @run_job(%f: !llvm.ptr, %s: !llvm.ptr, %bins: !llvm.ptr, %j: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c11 = arith.constant 11 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cx0 = layout.load %j, @gpur_job::@cx0 : !llvm.ptr -> i64
    %cy0 = layout.load %j, @gpur_job::@cy0 : !llvm.ptr -> i64
    %cx1 = layout.load %j, @gpur_job::@cx1 : !llvm.ptr -> i64
    %cy1 = layout.load %j, @gpur_job::@cy1 : !llvm.ptr -> i64
    %clip = layout.load %j, @gpur_job::@clip : !llvm.ptr -> i64
    %op = layout.load %j, @gpur_job::@op : !llvm.ptr -> i64
    %view = layout.load %j, @gpur_job::@view : !llvm.ptr -> i64
    %jlin = layout.load %j, @gpur_job::@lin : !llvm.ptr -> i64
    %first = layout.load %j, @gpur_job::@first : !llvm.ptr -> i64
    func.call @set_box(%f, %cx0, %cy0, %cx1, %cy1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    layout.store %clip, %f, @gpur::@cur_clip : i64, !llvm.ptr
    layout.store %op, %f, @gpur::@cur_op : i64, !llvm.ptr
    layout.store %view, %f, @gpur::@jview : i64, !llvm.ptr
    layout.store %jlin, %f, @gpur::@jlin : i64, !llvm.ptr
    layout.store %first, %f, @gpur::@nverts : i64, !llvm.ptr
    %g0 = layout.load %j, @gpur_job::@g0 : !llvm.ptr -> i64
    %gn = layout.load %j, @gpur_job::@gn : !llvm.ptr -> i64
    layout.store %g0, %f, @gpur::@jg0 : i64, !llvm.ptr
    layout.store %gn, %f, @gpur::@jgn : i64, !llvm.ptr
    %cmd = layout.load %j, @gpur_job::@cmd : !llvm.ptr -> !llvm.ptr
    %isq = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    scf.if %isq {
      %pipe = layout.load %j, @gpur_job::@pipe : !llvm.ptr -> i64
      %samp = layout.load %j, @gpur_job::@samp : !llvm.ptr -> i64
      %x0 = layout.load %j, @gpur_job::@q[%c0] : !llvm.ptr -> f32
      %y0 = layout.load %j, @gpur_job::@q[%c1] : !llvm.ptr -> f32
      %x1 = layout.load %j, @gpur_job::@q[%c2] : !llvm.ptr -> f32
      %y1 = layout.load %j, @gpur_job::@q[%c3] : !llvm.ptr -> f32
      %u0 = layout.load %j, @gpur_job::@q[%c4] : !llvm.ptr -> f32
      %v0 = layout.load %j, @gpur_job::@q[%c5] : !llvm.ptr -> f32
      %u1 = layout.load %j, @gpur_job::@q[%c6] : !llvm.ptr -> f32
      %v1 = layout.load %j, @gpur_job::@q[%c7] : !llvm.ptr -> f32
      %col = layout.addr %j, @gpur_job::@col[%c0] : !llvm.ptr
      %par = layout.addr %j, @gpur_job::@par[%c0] : !llvm.ptr
      func.call @quad_rgba(%f, %pipe, %view, %samp, %x0, %y0, %x1, %y1, %u0, %v0, %u1, %v1, %col, %par) : (!llvm.ptr, i64, i64, i64, f32, f32, f32, f32, f32, f32, f32, f32, !llvm.ptr, !llvm.ptr) -> ()
    } else {
      %kind = layout.load %cmd, @scene_cmd::@kind : !llvm.ptr -> i64
      %ispath = arith.cmpi eq, %kind, %c11 : i64
      scf.if %ispath {
        %id = layout.load %j, @gpur_job::@id : !llvm.ptr -> i64
        func.call @emit_path(%f, %s, %bins, %id, %cmd) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      } else {
        %d = func.call @emit(%f, %cmd, %z, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      }
    }
    return
  }

  // Fill range k of nk: the record at copies + k sizeof(gpur), a copy of
  // renderer r in fill mode (its own draw list and error latch; the
  // vertex array, total vertices, shared), draws the jobs whose first
  // vertex lies in [k total / nk, (k + 1) total / nk).
  func.func private @fill_range(%r: !llvm.ptr, %s: !llvm.ptr, %bins: !llvm.ptr, %copies: !llvm.ptr, %nk: i64, %k: i64, %total: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %gsz = layout.size @gpur
    %jsz = layout.size @gpur_job
    %fo = arith.muli %k, %gsz : i64
    %f = llvm.getelementptr %copies[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%f, %r, %gsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %c1, %f, @gpur::@fill : i64, !llvm.ptr
    layout.store %z, %f, @gpur::@draws : !llvm.ptr, !llvm.ptr
    layout.store %c0, %f, @gpur::@ndraws : i64, !llvm.ptr
    layout.store %c0, %f, @gpur::@draws_cap : i64, !llvm.ptr
    layout.store %c0, %f, @gpur::@fail : i64, !llvm.ptr
    layout.store %total, %f, @gpur::@verts_cap : i64, !llvm.ptr
    %jobs = layout.load %r, @gpur::@jobs : !llvm.ptr -> !llvm.ptr
    %nj = layout.load %r, @gpur::@njobs : !llvm.ptr -> i64
    %t0 = arith.muli %k, %total : i64
    %v0 = arith.divui %t0, %nk : i64
    %k1 = arith.addi %k, %c1 : i64
    %t1 = arith.muli %k1, %total : i64
    %v1 = arith.divui %t1, %nk : i64
    %lo = func.call @job_at(%jobs, %nj, %v0) : (!llvm.ptr, i64, i64) -> i64
    %hi = func.call @job_at(%jobs, %nj, %v1) : (!llvm.ptr, i64, i64) -> i64
    scf.for %i = %lo to %hi step %c1 : i64 {
      %o = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @run_job(%f, %s, %bins, %j) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // The fill pass (header): the vertex array sized to the count pass's
  // total, the jobs drawn by fill ranges in parallel, then each range's
  // draws appended in range order (@draw_put joins a range's first draw
  // to the previous range's last when they batch) and the first error in
  // range order latched.  Scene s and its tile bins serve the command
  // jobs (null when there are none).
  func.func private @fill(%r: !llvm.ptr, %s: !llvm.ptr, %bins: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %total = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %rv = func.call @verts_reserve(%r, %total) : (!llvm.ptr, i64) -> i64
    %rok = arith.cmpi eq, %rv, %c0 : i64
    cf.cond_br %rok, ^ranges, ^out
  ^ranges:
    %nj = layout.load %r, @gpur::@njobs : !llvm.ptr -> i64
    %nk = func.call @fill_ranges(%r, %nj) : (!llvm.ptr, i64) -> i64
    %gsz = layout.size @gpur
    %cb = arith.muli %nk, %gsz : i64
    %copies = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %copies, %z : !llvm.ptr
    cf.cond_br %none, ^oom, ^run
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    cf.br ^out
  ^run:
    work.parallel_for %c0 to %nk grain %c1 {
    ^bb0(%k: i64):
      func.call @fill_range(%r, %s, %bins, %copies, %nk, %k, %total) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      work.parallel_yield
    }
    %dsz = layout.size @gpur_draw
    scf.for %k = %c0 to %nk step %c1 : i64 {
      %fo = arith.muli %k, %gsz : i64
      %f = llvm.getelementptr %copies[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %fd = layout.load %f, @gpur::@draws : !llvm.ptr -> !llvm.ptr
      %fn = layout.load %f, @gpur::@ndraws : !llvm.ptr -> i64
      scf.for %i = %c0 to %fn step %c1 : i64 {
        %o = arith.muli %i, %dsz : i64
        %d = llvm.getelementptr %fd[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @draw_put(%r, %d) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      llvm.call @free(%fd) : (!llvm.ptr) -> ()
      %fe = layout.load %f, @gpur::@fail : !llvm.ptr -> i64
      func.call @fail(%r, %fe) : (!llvm.ptr, i64) -> ()
    }
    llvm.call @free(%copies) : (!llvm.ptr) -> ()
    cf.br ^out
  ^out:
    return
  }

  // Resets the frame's build state for a W x H target: vertices, draws,
  // jobs, render passes (pass 0 is the target; effect groups add theirs), clip
  // entries (entry 0 is "no shape clip": coverage 1), the glyph mask
  // format of the frame (grayscale or subpixel) and the clip box, the
  // whole target.
  func.func private @frame_reset(%r: !llvm.ptr, %W: i64, %H: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %c0, %r, @gpur::@nverts : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@ndraws : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@njobs : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@nglyphs : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@fail : i64, !llvm.ptr
    layout.store %c1, %r, @gpur::@nops : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@norder : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@cur_op : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@lay_used : i64, !llvm.ptr
    %sub = llvm.call @glyph_subpixel() : () -> i64
    layout.store %sub, %r, @gpur::@lcd : i64, !llvm.ptr
    layout.store %c1, %r, @gpur::@nclips : i64, !llvm.ptr
    layout.store %c0, %r, @gpur::@cur_clip : i64, !llvm.ptr
    func.call @set_box(%r, %c0, %c0, %W, %H) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  // Builds the frame's vertices, draws, render passes and clip entries
  // (both backends) for a W x H target (rt != 0: the scene surface buffer
  // texture whose attachment is rt, drawn as a pass of its own): the
  // paths meeting the damage
  // binned and their segments uploaded (render/tilebin.mlir), the
  // background, then the commands of scene s in draw order: at the top
  // level those meeting the bounding box of the n damage rectangles at
  // rects (clip pushes and pops always, to keep the stack), inside a
  // drawn effect group all of them.  This walk is the count pass
  // (header): textures are made and glyph masks uploaded (virgl: into
  // the frame's stream; Venus: staged) on the way, and every drawing
  // command's quads become a job; the fill pass then writes the
  // vertices and draws.  0 or the frame's first error.
  func.func private @build(%r: !llvm.ptr, %s: !llvm.ptr, %W: i64, %H: i64, %rects: !llvm.ptr, %n: i64, %rt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %tc0 = llvm.call @monotonic_ns() : () -> i64
    func.call @frame_reset(%r, %W, %H) : (!llvm.ptr, i64, i64) -> ()
    %big = arith.constant 1073741824 : i64
    %nbig = arith.constant -1073741824 : i64
    %bb:4 = scf.for %k = %c0 to %n step %c1 iter_args(%a0 = %big, %a1 = %big, %a2 = %nbig, %a3 = %nbig) -> (i64, i64, i64, i64) : i64 {
      %x, %y, %w, %h = func.call @rect_at(%rects, %k) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
      %xe = arith.addi %x, %w : i64
      %ye = arith.addi %y, %h : i64
      %b0 = arith.minsi %a0, %x : i64
      %b1 = arith.minsi %a1, %y : i64
      %b2 = arith.maxsi %a2, %xe : i64
      %b3 = arith.maxsi %a3, %ye : i64
      scf.yield %b0, %b1, %b2, %b3 : i64, i64, i64, i64
    }
    // Into a scene surface's buffer (rt: its attachment): one pass over the
    // whole texture whose draws keep to the damage's bounding box, the
    // rest of the texture kept; cleared first when the scene's background
    // is translucent (gpur_render_image then draws it whole).
    %intex = arith.cmpi ne, %rt, %c0 : i64
    %top = scf.if %intex -> (i64) {
      %sbg = layout.load %s, @scene::@background : !llvm.ptr -> i64
      %c24t = arith.constant 24 : i64
      %c255t = arith.constant 255 : i64
      %sba = arith.shrui %sbg, %c24t : i64
      %tclr = arith.cmpi ne, %sba, %c255t : i64
      %clr = arith.extui %tclr : i1 to i64
      %op = func.call @op_new(%r, %rt, %W, %H, %c0, %c0, %clr) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %ops = layout.load %r, @gpur::@ops : !llvm.ptr -> !llvm.ptr
      %osz = layout.size @gpur_op
      %oo = arith.muli %op, %osz : i64
      %oe = llvm.getelementptr %ops[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q0 = arith.maxsi %bb#0, %c0 : i64
      %q1 = arith.maxsi %bb#1, %c0 : i64
      %q2 = arith.minsi %bb#2, %W : i64
      %q3 = arith.minsi %bb#3, %H : i64
      layout.store %q0, %oe, @gpur_op::@sx0 : i64, !llvm.ptr
      layout.store %q1, %oe, @gpur_op::@sy0 : i64, !llvm.ptr
      layout.store %q2, %oe, @gpur_op::@sx1 : i64, !llvm.ptr
      layout.store %q3, %oe, @gpur_op::@sy1 : i64, !llvm.ptr
      layout.store %op, %r, @gpur::@cur_op : i64, !llvm.ptr
      scf.yield %op : i64
    } else {
      scf.yield %c0 : i64
    }
    // Paths: the scene's tile bins hold their stored edge segments
    // (render/tilebin.mlir), uploaded for the path pipelines.
    %clipb = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    layout.store %c0, %clipb, @box::@x0 : i64, !llvm.ptr
    layout.store %c0, %clipb, @box::@y0 : i64, !llvm.ptr
    layout.store %W, %clipb, @box::@x1 : i64, !llvm.ptr
    layout.store %H, %clipb, @box::@y1 : i64, !llvm.ptr
    %rb = llvm.call @scene_bin(%s, %rects, %n, %clipb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %bins = llvm.call @scene_bins(%s) : (!llvm.ptr) -> !llvm.ptr
    %rbok = arith.cmpi eq, %rb, %c0 : i64
    %rp = scf.if %rbok -> (i64) {
      %x = func.call @paths(%r, %s, %bins, %bb#0, %bb#1, %bb#2, %bb#3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %rb : i64
    }
    func.call @fail(%r, %rp) : (!llvm.ptr, i64) -> ()
    // Background, then the commands in draw order: at the top level those
    // meeting the damage's bounding box (clip pushes and pops always, to
    // keep the stack), inside a drawn effect group all of them.
    %bg = layout.load %s, @scene::@background : !llvm.ptr -> i64
    %par = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
    %zf = arith.constant 0.0 : f32
    func.call @par8(%par, %zf, %zf, %zf, %zf, %zf, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
    func.call @box(%r, %c0, %c0, %c0, %W, %H, %bg, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
    // Eight levels of {x0, y0, x1, y1, shape clip} (scene clips nest up
    // to 8 deep), and eight open effect groups {slot, saved state[6]}.
    %c40s = arith.constant 40 : i64
    %sb = arith.muli %c40s, %c8 : i64
    %stack = llvm.alloca %sb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %gstack = llvm.alloca %c1 x !llvm.array<56 x i64> : (i64) -> !llvm.ptr
    %cnt = layout.load %s, @scene::@count : !llvm.ptr -> i64
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %csz = layout.size @scene_cmd
    // Loop state: clip depth, open groups, groups being skipped (an
    // undrawn group and everything inside it).
    %fin:3 = scf.for %i = %c0 to %cnt step %c1 iter_args(%depth = %c0, %gd = %c0, %skip = %c0) -> (i64, i64, i64) : i64 {
      %o = arith.muli %i, %csz : i64
      %c = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %kind = layout.load %c, @scene_cmd::@kind : !llvm.ptr -> i64
      %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
      %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
      %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
      %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
      %m0 = arith.cmpi slt, %x0, %bb#2 : i64
      %m1 = arith.cmpi slt, %y0, %bb#3 : i64
      %m2 = arith.cmpi sgt, %x1, %bb#0 : i64
      %m3 = arith.cmpi sgt, %y1, %bb#1 : i64
      %m01 = arith.andi %m0, %m1 : i1
      %m23 = arith.andi %m2, %m3 : i1
      %meets = arith.andi %m01, %m23 : i1
      %ispush = arith.cmpi eq, %kind, %c9 : i64
      %ispop = arith.cmpi eq, %kind, %c10 : i64
      %clipop = arith.ori %ispush, %ispop : i1
      %ingroup = arith.cmpi sgt, %gd, %c0 : i64
      %skipping = arith.cmpi sgt, %skip, %c0 : i64
      %isfxp = arith.cmpi eq, %kind, %c14 : i64
      %isfxq = arith.cmpi eq, %kind, %c15 : i64
      %r3:3 = scf.if %skipping -> (i64, i64, i64) {
        %sp1 = arith.addi %skip, %c1 : i64
        %sm1 = arith.subi %skip, %c1 : i64
        %s2 = arith.select %isfxp, %sp1, %skip : i64
        %s3 = arith.select %isfxq, %sm1, %s2 : i64
        scf.yield %depth, %gd, %s3 : i64, i64, i64
      } else {
        %r4:3 = scf.if %isfxp -> (i64, i64, i64) {
          // Drawn when inside a drawn group, or its output meets the
          // damage; a group not drawn skips to its pop.
          %q = layout.load %c, @scene_cmd::@p5 : !llvm.ptr -> i64
          %closed = arith.cmpi sge, %q, %c0 : i64
          %qq = arith.select %closed, %q, %i : i64
          %qo = arith.muli %qq, %csz : i64
          %qc = llvm.getelementptr %cmds[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %qx0 = layout.load %qc, @scene_cmd::@x0 : !llvm.ptr -> i64
          %qy0 = layout.load %qc, @scene_cmd::@y0 : !llvm.ptr -> i64
          %qx1 = layout.load %qc, @scene_cmd::@x1 : !llvm.ptr -> i64
          %qy1 = layout.load %qc, @scene_cmd::@y1 : !llvm.ptr -> i64
          %n0 = arith.cmpi slt, %qx0, %bb#2 : i64
          %n1 = arith.cmpi slt, %qy0, %bb#3 : i64
          %n2 = arith.cmpi sgt, %qx1, %bb#0 : i64
          %n3 = arith.cmpi sgt, %qy1, %bb#1 : i64
          %n01 = arith.andi %n0, %n1 : i1
          %n23 = arith.andi %n2, %n3 : i1
          %qmeets = arith.andi %n01, %n23 : i1
          %want0 = arith.ori %ingroup, %qmeets : i1
          %room = arith.cmpi slt, %gd, %c8 : i64
          %want1 = arith.andi %want0, %closed : i1
          %want = arith.andi %want1, %room : i1
          %res5:3 = scf.if %want -> (i64, i64, i64) {
            %go7 = arith.constant 7 : i64
            %go = arith.muli %gd, %go7 : i64
            %ge = llvm.getelementptr %gstack[%go] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %save = llvm.getelementptr %ge[1] : (!llvm.ptr) -> !llvm.ptr, i64
            %slot = func.call @group_push(%r, %s, %q, %save) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
            llvm.store %slot, %ge : i64, !llvm.ptr
            %drawn = arith.cmpi sge, %slot, %c0 : i64
            %gd1 = arith.addi %gd, %c1 : i64
            %ngd = arith.select %drawn, %gd1, %gd : i64
            %nsk = arith.select %drawn, %c0, %c1 : i64
            scf.yield %depth, %ngd, %nsk : i64, i64, i64
          } else {
            scf.yield %depth, %gd, %c1 : i64, i64, i64
          }
          scf.yield %res5#0, %res5#1, %res5#2 : i64, i64, i64
        } else {
          %r6:3 = scf.if %isfxq -> (i64, i64, i64) {
            %gdm = arith.subi %gd, %c1 : i64
            %go7 = arith.constant 7 : i64
            %go = arith.muli %gdm, %go7 : i64
            %ge = llvm.getelementptr %gstack[%go] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %save = llvm.getelementptr %ge[1] : (!llvm.ptr) -> !llvm.ptr, i64
            %slot = llvm.load %ge : !llvm.ptr -> i64
            scf.if %ingroup {
              func.call @group_pop(%r, %s, %i, %slot, %save) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
            }
            %ngd = arith.select %ingroup, %gdm, %gd : i64
            scf.yield %depth, %ngd, %c0 : i64, i64, i64
          } else {
            %go0 = arith.ori %meets, %clipop : i1
            %go = arith.ori %go0, %ingroup : i1
            %nd = scf.if %go -> (i64) {
              %d = func.call @command(%r, %s, %bins, %i, %c, %stack, %depth) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
              scf.yield %d : i64
            } else {
              scf.yield %depth : i64
            }
            scf.yield %nd, %gd, %c0 : i64, i64, i64
          }
          scf.yield %r6#0, %r6#1, %r6#2 : i64, i64, i64
        }
        scf.yield %r4#0, %r4#1, %r4#2 : i64, i64, i64
      }
      scf.yield %r3#0, %r3#1, %r3#2 : i64, i64, i64
    }
    scf.if %intex {
      func.call @order_add(%r, %top) : (!llvm.ptr, i64) -> ()
    }
    // The count pass is done: unless it failed, the fill.
    %tc1 = llvm.call @monotonic_ns() : () -> i64
    %fail0 = layout.load %r, @gpur::@fail : !llvm.ptr -> i64
    %counted = arith.cmpi eq, %fail0, %c0 : i64
    scf.if %counted {
      func.call @fill(%r, %s, %bins) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %tc2 = llvm.call @monotonic_ns() : () -> i64
    %dcount = arith.subi %tc1, %tc0 : i64
    %dfill = arith.subi %tc2, %tc1 : i64
    layout.store %dcount, %r, @gpur::@count_ns : i64, !llvm.ptr
    layout.store %dfill, %r, @gpur::@fill_ns : i64, !llvm.ptr
    %fail1 = layout.load %r, @gpur::@fail : !llvm.ptr -> i64
    return %fail1 : i64
  }

  // Uploads the frame's vertices (into the mapped blob once the GPU is
  // done with that buffer's previous frame, or inline in the stream) and
  // plays the render passes: the effect groups' layers innermost first
  // (each scissored to its box), then the target whose surface object is
  // th (W x H; 0: none), every draw once per damage rectangle, scissored
  // to the rectangle and the draw's clip.  0 or the first error.
  func.func private @stream_draws(%r: !llvm.ptr, %th: i64, %rects: !llvm.ptr, %n: i64, %W: i64, %H: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %e2big = arith.constant -7 : i64
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %sorted = func.call @pass_spans(%r) : (!llvm.ptr) -> i64
    %sok = arith.cmpi eq, %sorted, %c0 : i64
    cf.cond_br %sok, ^verts, ^out(%sorted : i64)
  ^verts:
    // The vertices: written into the mapped blob (once the GPU is done
    // with that buffer's previous frame) or inline in the stream.
    %nv = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %vsz = layout.size @gpur_vertex
    %bytes = arith.muli %nv, %vsz : i64
    %cap = layout.load %r, @gpur::@vb_cap : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %bytes, %cap : i64
    cf.cond_br %over, ^out(%e2big : i64), ^fits
  ^fits:
    %cur = layout.load %r, @gpur::@vb_cur : !llvm.ptr -> i64
    %vres = layout.load %r, @gpur::@vb_res[%cur] : !llvm.ptr -> i64
    %verts = layout.load %r, @gpur::@verts : !llvm.ptr -> !llvm.ptr
    %blob = layout.load %r, @gpur::@blob : !llvm.ptr -> i64
    %isb = arith.cmpi ne, %blob, %c0 : i64
    %up = scf.if %isb -> (i64) {
      %vf = layout.load %r, @gpur::@vb_fence[%cur] : !llvm.ptr -> i64
      %wr = llvm.call @gpu_fence_wait(%vf) : (i64) -> i64
      %wok = arith.cmpi eq, %wr, %c0 : i64
      scf.if %wok {
        %map = layout.load %r, @gpur::@vb_map[%cur] : !llvm.ptr -> !llvm.ptr
        %d = llvm.call @memcpy(%map, %verts, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        // The blob is mapped write-combining: drain the WC buffers before
        // the command that makes the host read it is published.
        io.device_fence store_store write_combining
      }
      scf.yield %wr : i64
    } else {
      %chunk = arith.constant 65536 : i64
      scf.for %off = %c0 to %bytes step %chunk : i64 {
        %rest = arith.subi %bytes, %off : i64
        %len = arith.minui %rest, %chunk : i64
        %src = llvm.getelementptr %verts[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @virgl_inline_write(%enc, %vres, %off, %c0, %len, %c1, %c0, %src, %len) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      }
      scf.yield %c0 : i64
    }
    %upok = arith.cmpi eq, %up, %c0 : i64
    cf.cond_br %upok, ^draws, ^out(%up : i64)
  ^draws:
    llvm.call @virgl_vertex_buffer(%enc, %vsz, %c0, %vres) : (!llvm.ptr, i64, i64, i64) -> ()
    %st = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %stv = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %stk = llvm.getelementptr %st[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %neg, %st : i64, !llvm.ptr
    llvm.store %neg, %stv : i64, !llvm.ptr
    llvm.store %neg, %stk : i64, !llvm.ptr
    // Effect groups' render passes, innermost first.
    %no = layout.load %r, @gpur::@norder : !llvm.ptr -> i64
    %ord = layout.load %r, @gpur::@order : !llvm.ptr -> !llvm.ptr
    %ops = layout.load %r, @gpur::@ops : !llvm.ptr -> !llvm.ptr
    %osz = layout.size @gpur_op
    %lcalls = scf.for %k = %c0 to %no step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %kp = llvm.getelementptr %ord[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %opi = llvm.load %kp : !llvm.ptr -> i64
      %oo = arith.muli %opi, %osz : i64
      %op = llvm.getelementptr %ops[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %surf = layout.load %op, @gpur_op::@surf : !llvm.ptr -> i64
      %tw = layout.load %op, @gpur_op::@tw : !llvm.ptr -> i64
      %tht = layout.load %op, @gpur_op::@th : !llvm.ptr -> i64
      %ox = layout.load %op, @gpur_op::@x0 : !llvm.ptr -> i64
      %oy = layout.load %op, @gpur_op::@y0 : !llvm.ptr -> i64
      %clr = layout.load %op, @gpur_op::@clear : !llvm.ptr -> i64
      llvm.call @virgl_framebuffer(%enc, %surf) : (!llvm.ptr, i64) -> ()
      llvm.call @virgl_viewport(%enc, %tw, %tht) : (!llvm.ptr, i64, i64) -> ()
      func.call @vs_consts(%enc, %ox, %oy, %tw, %tht) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %doclr = arith.cmpi ne, %clr, %c0 : i64
      scf.if %doclr {
        llvm.call @virgl_clear(%enc) : (!llvm.ptr) -> ()
      }
      %sx0 = layout.load %op, @gpur_op::@sx0 : !llvm.ptr -> i64
      %sy0 = layout.load %op, @gpur_op::@sy0 : !llvm.ptr -> i64
      %sx1 = layout.load %op, @gpur_op::@sx1 : !llvm.ptr -> i64
      %sy1 = layout.load %op, @gpur_op::@sy1 : !llvm.ptr -> i64
      %nc = func.call @play(%r, %enc, %opi, %ox, %oy, %sx0, %sy0, %sx1, %sy1, %st) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      %acc1 = arith.addi %acc, %nc : i64
      scf.yield %acc1 : i64
    }
    // The target (none for th 0: a scene surface's buffer, the passes
    // alone): every draw once per damage rectangle, scissored to the
    // rectangle and the draw's clip.
    %hast = arith.cmpi ne, %th, %c0 : i64
    scf.if %hast {
      llvm.call @virgl_framebuffer(%enc, %th) : (!llvm.ptr, i64) -> ()
      llvm.call @virgl_viewport(%enc, %W, %H) : (!llvm.ptr, i64, i64) -> ()
      func.call @vs_consts(%enc, %c0, %c0, %W, %H) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    %nt = arith.select %hast, %n, %c0 : i64
    %calls = scf.for %k = %c0 to %nt step %c1 iter_args(%acc = %lcalls) -> (i64) : i64 {
      %x, %y, %w, %h = func.call @rect_at(%rects, %k) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
      %xe0 = arith.addi %x, %w : i64
      %ye0 = arith.addi %y, %h : i64
      %xe = arith.minsi %xe0, %W : i64
      %ye = arith.minsi %ye0, %H : i64
      %xs = arith.maxsi %x, %c0 : i64
      %ys = arith.maxsi %y, %c0 : i64
      %nc = func.call @play(%r, %enc, %c0, %c0, %c0, %xs, %ys, %xe, %ye, %st) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      %acc1 = arith.addi %acc, %nc : i64
      scf.yield %acc1 : i64
    }
    %dc = layout.load %r, @gpur::@draw_calls : !llvm.ptr -> i64
    %dc1 = arith.addi %dc, %calls : i64
    layout.store %dc1, %r, @gpur::@draw_calls : i64, !llvm.ptr
    %ee = llvm.call @virgl_error(%enc) : (!llvm.ptr) -> i64
    cf.br ^out(%ee : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Encodes one frame (header of gpur_render) into the encoder: 0 or the
  // first error.
  // Encodes one virgl frame (header of gpur_render) into the encoder: 0
  // or the first error.
  func.func private @encode(%r: !llvm.ptr, %s: !llvm.ptr, %t: !llvm.ptr, %f: !llvm.ptr, %srects: !llvm.ptr, %ns: i64, %rects: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
    %W = layout.load %t, @gpur_res::@w : !llvm.ptr -> i64
    %H = layout.load %t, @gpur_res::@h : !llvm.ptr -> i64
    %tres = layout.load %t, @gpur_res::@res : !llvm.ptr -> i64
    // Copy-forward of the stale region from the front target (GPU-side
    // RESOURCE_COPY_REGION, ordered before the draws).
    %hasf = llvm.icmp "ne" %f, %z : !llvm.ptr
    scf.if %hasf {
      %fres = layout.load %f, @gpur_res::@res : !llvm.ptr -> i64
      scf.for %k = %c0 to %ns step %c1 : i64 {
        %x, %y, %w, %h = func.call @rect_at(%srects, %k) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        llvm.call @virgl_copy_region(%enc, %tres, %x, %y, %fres, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
    }
    %fail0 = func.call @build(%r, %s, %W, %H, %rects, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %bad0 = arith.cmpi ne, %fail0, %c0 : i64
    cf.cond_br %bad0, ^out(%fail0 : i64), ^draws
  ^draws:
    %th = layout.load %t, @gpur_res::@handle : !llvm.ptr -> i64
    %ee = func.call @stream_draws(%r, %th, %rects, %n, %W, %H) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    cf.br ^out(%ee : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // A frame (scene s, or null for a frame without one, into target record
  // t, front record f or null) was queued with fence: every resource it
  // used records that fence and the renderer's own stream is flushed; a
  // display frame (display) is counted, and textures it did not use go
  // (after their last fence).  0 or -errno.
  func.func private @record(%r: !llvm.ptr, %s: !llvm.ptr, %t: !llvm.ptr, %f: !llvm.ptr, %fence: i64, %display: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fr1 = layout.load %r, @gpur::@frame : !llvm.ptr -> i64
    %hasf = llvm.icmp "ne" %f, %z : !llvm.ptr
    // Dependency tracking: the frame's fence on everything it used.
    layout.store %fence, %t, @gpur_res::@fence : i64, !llvm.ptr
    scf.if %hasf {
      layout.store %fence, %f, @gpur_res::@fence : i64, !llvm.ptr
    }
    %cur = layout.load %r, @gpur::@vb_cur : !llvm.ptr -> i64
    layout.store %fence, %r, @gpur::@vb_fence[%cur] : i64, !llvm.ptr
    %nxt = arith.xori %cur, %c1 : i64
    layout.store %nxt, %r, @gpur::@vb_cur : i64, !llvm.ptr
    %hass = llvm.icmp "ne" %s, %z : !llvm.ptr
    scf.if %hass {
      func.call @touch_scene(%r, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %nres = layout.load %r, @gpur::@nres : !llvm.ptr -> i64
    %l = layout.load %r, @gpur::@res_list : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %nres step %c1 : i64 {
      %slot = llvm.getelementptr %l[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %e = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %ef = layout.load %e, @gpur_res::@frame : !llvm.ptr -> i64
      %used = arith.cmpi eq, %ef, %fr1 : i64
      scf.if %used {
        layout.store %fence, %e, @gpur_res::@fence : i64, !llvm.ptr
      }
    }
    // Textures the scene no longer shows go (after their last fence).
    scf.if %display {
      func.call @evict(%r, %fr1) : (!llvm.ptr, i64) -> ()
      %frames = layout.load %r, @gpur::@frames : !llvm.ptr -> i64
      %frames1 = arith.addi %frames, %c1 : i64
      layout.store %frames1, %r, @gpur::@frames : i64, !llvm.ptr
    }
    %fl = func.call @flush_sync(%r) : (!llvm.ptr) -> i64
    %ae = llvm.call @gpu_async_error() : () -> i64
    %aok = arith.cmpi eq, %ae, %c0 : i64
    %rr = arith.select %aok, %fl, %ae : i64
    return %rr : i64
  }

  // Queues SUBMIT_3D of the bytes at buf with fence (owned: freed by the
  // device's completion, else left to the caller until the fence
  // retires).  A full control ring waits for this renderer's last
  // submission (not the target's: a new target has none, and the retry
  // would fail again at once), then tries once more.  0 or -errno.
  func.func private @send(%r: !llvm.ptr, %buf: !llvm.ptr, %bytes: i64, %fence: i64, %owned: i64) -> i64 {
    %gfence = arith.constant -1 : i64   // device-global fence (no ring)
    %enospc = arith.constant -28 : i64
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    %q = llvm.call @gpu_submit_3d_async(%ctx, %buf, %bytes, %fence, %gfence, %owned) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ringfull = arith.cmpi eq, %q, %enospc : i64
    %q2 = scf.if %ringfull -> (i64) {
      %pf = layout.load %r, @gpur::@last_fence : !llvm.ptr -> i64
      %w = llvm.call @gpu_fence_wait(%pf) : (i64) -> i64
      %c0 = arith.constant 0 : i64
      %ready = arith.cmpi eq, %w, %c0 : i64
      %res = scf.if %ready -> (i64) {
        %x = llvm.call @gpu_submit_3d_async(%ctx, %buf, %bytes, %fence, %gfence, %owned) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %w : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %q : i64
    }
    return %q2 : i64
  }

  // Submits the encoded virgl frame (scene s or null, target record t,
  // front record f or null): one SUBMIT_3D queued with a fence and not
  // waited for, then recorded.  The encoder's own buffer goes to the
  // device and the renderer encodes on into its second one (@enc2, made
  // on first use), when that one's last stream has retired (a poll,
  // never a wait); otherwise the stream is copied into a buffer the
  // device frees (as when the second encoder cannot be made).  0 or
  // -errno.
  func.func private @stream_submit(%r: !llvm.ptr, %s: !llvm.ptr, %t: !llvm.ptr, %f: !llvm.ptr, %display: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    %bytes = llvm.call @virgl_bytes(%enc) : (!llvm.ptr) -> i64
    %data = llvm.call @virgl_data(%enc) : (!llvm.ptr) -> !llvm.ptr
    %fence = llvm.call @gpu_fence_next() : () -> i64
    %sp0 = layout.load %r, @gpur::@enc2 : !llvm.ptr -> !llvm.ptr
    %nosp = llvm.icmp "eq" %sp0, %z : !llvm.ptr
    %sp = scf.if %nosp -> (!llvm.ptr) {
      %x = llvm.call @virgl_new(%c4096) : (i64) -> !llvm.ptr
      layout.store %x, %r, @gpur::@enc2 : !llvm.ptr, !llvm.ptr
      layout.store %c0, %r, @gpur::@enc2_fence : i64, !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %sp0 : !llvm.ptr
    }
    %hassp = llvm.icmp "ne" %sp, %z : !llvm.ptr
    %sf = layout.load %r, @gpur::@enc2_fence : !llvm.ptr -> i64
    %ret = llvm.call @gpu_fence_retired() : () -> i64
    %idle = arith.cmpi ule, %sf, %ret : i64
    %swap = arith.andi %hassp, %idle : i1
    cf.cond_br %swap, ^direct, ^copy
  ^direct:
    %qd = func.call @send(%r, %data, %bytes, %fence, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %dok = arith.cmpi eq, %qd, %c0 : i64
    cf.cond_br %dok, ^swapped, ^dropped(%qd : i64)
  ^swapped:
    // The device reads this buffer until fence retires: the next frames
    // go into the other one.
    llvm.call @virgl_reset(%sp) : (!llvm.ptr) -> ()
    layout.store %sp, %r, @gpur::@enc : !llvm.ptr, !llvm.ptr
    layout.store %enc, %r, @gpur::@enc2 : !llvm.ptr, !llvm.ptr
    layout.store %fence, %r, @gpur::@enc2_fence : i64, !llvm.ptr
    cf.br ^record
  ^copy:
    %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %nb = llvm.icmp "eq" %buf, %z : !llvm.ptr
    cf.cond_br %nb, ^dropped(%enomem : i64), ^send
  ^send:
    %d = llvm.call @memcpy(%buf, %data, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
    %qc = func.call @send(%r, %buf, %bytes, %fence, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %cok = arith.cmpi eq, %qc, %c0 : i64
    cf.cond_br %cok, ^record, ^unsent(%qc : i64)
  ^unsent(%eq: i64):
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
    cf.br ^out(%eq : i64)
  ^dropped(%ed: i64):
    // The dropped stream held this frame's glyph uploads: the atlas
    // forgets them.
    llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
    func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
    cf.br ^out(%ed : i64)
  ^record:
    layout.store %fence, %r, @gpur::@last_fence : i64, !llvm.ptr
    %rr = func.call @record(%r, %s, %t, %f, %fence, %display) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> i64
    cf.br ^out(%rr : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Draws the built frame with the Venus backend: one command buffer
  // (vkr_frame) into surface ts (record t), with the ns stale rectangles
  // at srects first copied from front fs (record f; null: none), the
  // effect groups' render passes, and the target's draws replayed per
  // damage rectangle at rects, submitted and waited
  // for, then recorded.  A failed frame forgets its staged masks and
  // empties the atlases.  0 or -errno.
  func.func private @vk_submit(%r: !llvm.ptr, %s: !llvm.ptr, %ts: !llvm.ptr, %fs: !llvm.ptr, %t: !llvm.ptr, %f: !llvm.ptr, %srects: !llvm.ptr, %ns: i64, %rects: !llvm.ptr, %n: i64, %display: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %fence = llvm.call @gpu_fence_next() : () -> i64
    %calls = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sorted = func.call @pass_spans(%r) : (!llvm.ptr) -> i64
    %sok = arith.cmpi eq, %sorted, %c0 : i64
    cf.cond_br %sok, ^frame, ^drop(%sorted : i64)
  ^frame:
    %verts = layout.load %r, @gpur::@verts : !llvm.ptr -> !llvm.ptr
    %nv = layout.load %r, @gpur::@nverts : !llvm.ptr -> i64
    %draws = layout.load %r, @gpur::@draws : !llvm.ptr -> !llvm.ptr
    %nd = layout.load %r, @gpur::@ndraws : !llvm.ptr -> i64
    %spans = layout.load %r, @gpur::@spans : !llvm.ptr -> !llvm.ptr
    %clips = layout.load %r, @gpur::@clips : !llvm.ptr -> !llvm.ptr
    %nc = layout.load %r, @gpur::@nclips : !llvm.ptr -> i64
    %ops = layout.load %r, @gpur::@ops : !llvm.ptr -> !llvm.ptr
    %ord = layout.load %r, @gpur::@order : !llvm.ptr -> !llvm.ptr
    %no = layout.load %r, @gpur::@norder : !llvm.ptr -> i64
    %q = llvm.call @vkr_frame(%vk, %ts, %fs, %srects, %ns, %rects, %n, %verts, %nv, %draws, %nd, %spans, %clips, %nc, %ops, %ord, %no, %fence, %calls) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %qok = arith.cmpi eq, %q, %c0 : i64
    cf.cond_br %qok, ^count, ^drop(%q : i64)
  ^drop(%qe: i64):
    func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
    return %qe : i64
  ^count:
    %vc = llvm.load %calls : !llvm.ptr -> i64
    %dc = layout.load %r, @gpur::@draw_calls : !llvm.ptr -> i64
    %dc1 = arith.addi %dc, %vc : i64
    layout.store %dc1, %r, @gpur::@draw_calls : i64, !llvm.ptr
    %rr = func.call @record(%r, %s, %t, %f, %fence, %display) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> i64
    return %rr : i64
  }

  // Renders the damage of scene s (n {x, y, w, h} rectangles) into
  // surface ts (gpur_surface_new); with front fs (non-null) the ns stale
  // rectangles at srects are first copied from fs.  virgl: one
  // SUBMIT_3D, queued with a fence and not waited for; Venus: one command
  // buffer, waited for.  Every resource the frame uses records its fence.
  // A full glyph atlas is emptied and the frame built once more.  0 or
  // -errno (the compositor then renders the frame on the CPU).
  func.func @gpur_render(%r: !llvm.ptr, %s: !llvm.ptr, %ts: !llvm.ptr, %fs: !llvm.ptr, %srects: !llvm.ptr, %ns: i64, %rects: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fr = layout.load %r, @gpur::@frame : !llvm.ptr -> i64
    %fr1 = arith.addi %fr, %c1 : i64
    layout.store %fr1, %r, @gpur::@frame : i64, !llvm.ptr
    %t = func.call @target(%r, %ts) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %hasf = llvm.icmp "ne" %fs, %z : !llvm.ptr
    %f = scf.if %hasf -> (!llvm.ptr) {
      %x = func.call @target(%r, %fs) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    %nf = llvm.icmp "eq" %f, %z : !llvm.ptr
    %fmiss = arith.andi %hasf, %nf : i1
    %miss = arith.ori %nt, %fmiss : i1
    cf.cond_br %miss, ^out(%enomem : i64), ^which
  ^which:
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    cf.cond_br %isvk, ^venus, ^objects
  ^venus:
    // Venus: the same build (glyph masks and path segments staged in the
    // backend's arena), then one command buffer (vk_submit).
    llvm.call @vkr_stage_reset(%vk) : (!llvm.ptr) -> ()
    %vW = layout.load %t, @gpur_res::@w : !llvm.ptr -> i64
    %vH = layout.load %t, @gpur_res::@h : !llvm.ptr -> i64
    %v1 = func.call @build(%r, %s, %vW, %vH, %rects, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %vfull = arith.cmpi eq, %v1, %enospc : i64
    %v2 = scf.if %vfull -> (i64) {
      func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
      %x = func.call @build(%r, %s, %vW, %vH, %rects, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %v1 : i64
    }
    %vok = arith.cmpi eq, %v2, %c0 : i64
    cf.cond_br %vok, ^vsubmit, ^vdrop(%v2 : i64)
  ^vdrop(%vd: i64):
    func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
    cf.br ^out(%vd : i64)
  ^vsubmit:
    %true = arith.constant true
    %vr = func.call @vk_submit(%r, %s, %ts, %fs, %t, %f, %srects, %ns, %rects, %n, %true) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
    cf.br ^out(%vr : i64)
  ^objects:
    // The surface objects made above go first.
    %so = func.call @flush_sync(%r) : (!llvm.ptr) -> i64
    %sok = arith.cmpi eq, %so, %c0 : i64
    cf.cond_br %sok, ^enc, ^out(%so : i64)
  ^enc:
    %e1 = func.call @encode(%r, %s, %t, %f, %srects, %ns, %rects, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %e1, %enospc : i64
    %e2 = scf.if %full -> (i64) {
      func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
      %x = func.call @encode(%r, %s, %t, %f, %srects, %ns, %rects, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e1 : i64
    }
    %eok = arith.cmpi eq, %e2, %c0 : i64
    cf.cond_br %eok, ^submit, ^drop(%e2 : i64)
  ^drop(%ed: i64):
    // The dropped stream held this frame's glyph uploads: the atlas
    // forgets them.
    %enc0 = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    llvm.call @virgl_reset(%enc0) : (!llvm.ptr) -> ()
    func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
    cf.br ^out(%ed : i64)
  ^submit:
    %tr = arith.constant true
    %sr = func.call @stream_submit(%r, %s, %t, %f, %tr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> i64
    cf.br ^out(%sr : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Draws scene image img (ARGB or planar Y'CbCr) scaled to (x, y, w, h)
  // over black straight into surface ts (gpur_surface_new): one clear
  // quad and one image quad (pipeline 4, or 7 converting and scaling the
  // planes) in one submission (virgl: a SUBMIT_3D queued with a fence;
  // Venus: a command buffer, waited for).  No scene, no copy-forward: a
  // fullscreen producer's frame drawn into the presentation surface
  // (render/compositor.mlir).  0 or -errno.
  func.func @gpur_draw_image(%r: !llvm.ptr, %ts: !llvm.ptr, %img: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %black = arith.constant 0xFF000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fr = layout.load %r, @gpur::@frame : !llvm.ptr -> i64
    %fr1 = arith.addi %fr, %c1 : i64
    layout.store %fr1, %r, @gpur::@frame : i64, !llvm.ptr
    %t = func.call @target(%r, %ts) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %nt, ^out(%enomem : i64), ^objects
  ^objects:
    // The surface objects made above go first (virgl; a no-op for Venus).
    %so = func.call @flush_sync(%r) : (!llvm.ptr) -> i64
    %sok = arith.cmpi eq, %so, %c0 : i64
    cf.cond_br %sok, ^enc, ^out(%so : i64)
  ^enc:
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    scf.if %isvk {
      llvm.call @vkr_stage_reset(%vk) : (!llvm.ptr) -> ()
    } else {
      llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
    }
    %W = layout.load %t, @gpur_res::@w : !llvm.ptr -> i64
    %H = layout.load %t, @gpur_res::@h : !llvm.ptr -> i64
    func.call @frame_reset(%r, %W, %H) : (!llvm.ptr, i64, i64) -> ()
    %zf = arith.constant 0.0 : f32
    %par = llvm.alloca %c8 x f32 : (i64) -> !llvm.ptr
    func.call @par8(%par, %zf, %zf, %zf, %zf, %zf, %zf, %zf, %zf) : (!llvm.ptr, f32, f32, f32, f32, f32, f32, f32, f32) -> ()
    func.call @box(%r, %c0, %c0, %c0, %W, %H, %black, %par) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> ()
    %v, %ilin = func.call @image_tex(%r, %img) : (!llvm.ptr, !llvm.ptr) -> (i64, i64)
    %xe = arith.addi %x, %w : i64
    %ye = arith.addi %y, %h : i64
    %fmt = layout.load %img, @scene_image::@format : !llvm.ptr -> i64
    %planar = layout.constant @SCENE_IMAGE_YCBCR
    %isp = arith.cmpi eq, %fmt, %planar : i64
    scf.if %isp {
      func.call @ycbcr_quad(%r, %img, %v, %x, %y, %xe, %ye, %black) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    } else {
      func.call @tex_quad(%r, %ilin, %v, %x, %y, %xe, %ye, %black) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    }
    // The two quads were counted (each a job of its own); the fill.
    %f0 = layout.load %r, @gpur::@fail : !llvm.ptr -> i64
    %counted = arith.cmpi eq, %f0, %c0 : i64
    scf.if %counted {
      func.call @fill(%r, %z, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %fail = layout.load %r, @gpur::@fail : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %fail, %c0 : i64
    cf.cond_br %bad, ^drop(%fail : i64), ^draws
  ^draws:
    %rect = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %rect : i64, !llvm.ptr
    %p1 = llvm.getelementptr %rect[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %rect[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %rect[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %p1 : i64, !llvm.ptr
    llvm.store %W, %p2 : i64, !llvm.ptr
    llvm.store %H, %p3 : i64, !llvm.ptr
    cf.cond_br %isvk, ^venus, ^virgl
  ^venus:
    %true = arith.constant true
    %vr = func.call @vk_submit(%r, %z, %ts, %z, %t, %z, %z, %c0, %rect, %c1, %true) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
    cf.br ^out(%vr : i64)
  ^virgl:
    %th = layout.load %t, @gpur_res::@handle : !llvm.ptr -> i64
    %ed = func.call @stream_draws(%r, %th, %rect, %c1, %W, %H) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %dok = arith.cmpi eq, %ed, %c0 : i64
    cf.cond_br %dok, ^submit, ^drop(%ed : i64)
  ^drop(%e: i64):
    scf.if %isvk {
      llvm.call @vkr_stage_reset(%vk) : (!llvm.ptr) -> ()
    } else {
      llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%e : i64)
  ^submit:
    %tr = arith.constant true
    %sr = func.call @stream_submit(%r, %z, %t, %z, %tr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> i64
    cf.br ^out(%sr : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // The render-target texture record of scene image img (a scene
  // surface's buffer, render/surface.mlir), made when missing (*made = 1,
  // else 0): virgl: a B8G8R8A8_UNORM resource bound as render target and
  // sampler view, drawn through an sRGB surface object (@rt: blending in
  // linear light, so the texels hold the blended linear premultiplied
  // values, encoded per channel) and sampled through a UNORM view
  // (@handle), the image shader filtering those encoded texels and
  // decoding them without unpremultiplying (@image_tex's flag: a.x = 1);
  // Venus: vkr_texture_blank target 2 (the same two views of a
  // mutable-format image).  The record holds a reference to img.  Null
  // (latched) when out of memory, when img already has a texture that is
  // not a render target (-EINVAL), or when the texture could not be made
  // (what was made released, no record left: the next pass tries again).
  func.func private @rt_rec(%r: !llvm.ptr, %img: !llvm.ptr, %made: !llvm.ptr) -> !llvm.ptr {
    %gfence = arith.constant -1 : i64   // device-global fence (no ring)
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c256 = arith.constant 256 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.store %c0, %made : i64, !llvm.ptr
    %key = llvm.ptrtoint %img : !llvm.ptr to i64
    %e0 = func.call @res_find(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %hit = llvm.icmp "ne" %e0, %z : !llvm.ptr
    cf.cond_br %hit, ^have, ^make
  ^have:
    %rt0 = layout.load %e0, @gpur_res::@rt : !llvm.ptr -> i64
    %isrt = arith.cmpi ne, %rt0, %c0 : i64
    cf.cond_br %isrt, ^out(%e0 : !llvm.ptr), ^wrong
  ^wrong:
    func.call @fail(%r, %einval) : (!llvm.ptr, i64) -> ()
    cf.br ^out(%z : !llvm.ptr)
  ^make:
    %e = func.call @res_add(%r, %key) : (!llvm.ptr, i64) -> !llvm.ptr
    %ne = llvm.icmp "eq" %e, %z : !llvm.ptr
    cf.cond_br %ne, ^oom, ^build
  ^oom:
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    cf.br ^out(%z : !llvm.ptr)
  ^build:
    llvm.call @scene_image_retain(%img) : (!llvm.ptr) -> ()
    layout.store %img, %e, @gpur_res::@img : !llvm.ptr, !llvm.ptr
    %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
    %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
    layout.store %w, %e, @gpur_res::@w : i64, !llvm.ptr
    layout.store %h, %e, @gpur_res::@h : i64, !llvm.ptr
    %unorm = layout.constant @VIRGL_FORMAT_B8G8R8A8_UNORM
    %srgb = layout.constant @VIRGL_FORMAT_B8G8R8A8_SRGB
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    %fit = func.call @tex_fits(%r, %w, %h) : (!llvm.ptr, i64, i64) -> i64
    %fits = arith.cmpi eq, %fit, %c0 : i64
    cf.cond_br %fits, ^which, ^undo(%e : !llvm.ptr)
  ^which:
    cf.cond_br %isvk, ^venus, ^virgl
  ^venus:
    %hv = func.call @handle(%r) : (!llvm.ptr) -> i64
    %vt = llvm.call @vkr_texture_blank(%vk, %hv, %unorm, %w, %h, %c2) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %vok = arith.cmpi eq, %vt, %c0 : i64
    cf.cond_br %vok, ^vmade, ^vfail
  ^vmade:
    layout.store %hv, %e, @gpur_res::@res : i64, !llvm.ptr
    layout.store %hv, %e, @gpur_res::@handle : i64, !llvm.ptr
    layout.store %hv, %e, @gpur_res::@rt : i64, !llvm.ptr
    layout.store %c1, %e, @gpur_res::@planes : i64, !llvm.ptr
    cf.br ^fresh(%e : !llvm.ptr)
  ^vfail:
    func.call @fail(%r, %vt) : (!llvm.ptr, i64) -> ()
    cf.br ^undo(%e : !llvm.ptr)
  ^virgl:
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    %ve = llvm.call @virgl_new(%c256) : (i64) -> !llvm.ptr
    %nve = llvm.icmp "eq" %ve, %z : !llvm.ptr
    cf.cond_br %nve, ^oom_e(%e : !llvm.ptr), ^objs
  ^oom_e(%eo: !llvm.ptr):
    func.call @fail(%r, %enomem) : (!llvm.ptr, i64) -> ()
    cf.br ^undo(%eo : !llvm.ptr)
  ^objs:
    %tgt = layout.constant @PIPE_TEXTURE_2D
    %rtb = layout.constant @VIRGL_BIND_RENDER_TARGET
    %sv = layout.constant @VIRGL_BIND_SAMPLER_VIEW
    %bind = arith.ori %rtb, %sv : i64
    %id = llvm.call @gpu_resource_id() : () -> i64
    %t0 = llvm.call @gpu_resource_create_3d(%id, %tgt, %unorm, %bind, %w, %h) : (i64, i64, i64, i64, i64, i64) -> i64
    %k0 = func.call @check(%r, %t0) : (!llvm.ptr, i64) -> i64
    %t1 = llvm.call @gpu_ctx_attach_resource(%ctx, %id) : (i64, i64) -> i64
    %k1 = func.call @check(%r, %t1) : (!llvm.ptr, i64) -> i64
    %hs = func.call @handle(%r) : (!llvm.ptr) -> i64
    %hv2 = func.call @handle(%r) : (!llvm.ptr) -> i64
    llvm.call @virgl_surface(%ve, %hs, %id, %srgb) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @virgl_sampler_view(%ve, %hv2, %id, %unorm) : (!llvm.ptr, i64, i64, i64) -> ()
    %vd = llvm.call @virgl_data(%ve) : (!llvm.ptr) -> !llvm.ptr
    %vn = llvm.call @virgl_bytes(%ve) : (!llvm.ptr) -> i64
    %t2 = llvm.call @gpu_submit_3d(%ctx, %vd, %vn, %c0, %gfence) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %k2 = func.call @check(%r, %t2) : (!llvm.ptr, i64) -> i64
    %k01 = func.call @first(%k0, %k1) : (i64, i64) -> i64
    %kall = func.call @first(%k01, %k2) : (i64, i64) -> i64
    %good = arith.cmpi eq, %kall, %c0 : i64
    cf.cond_br %good, ^gmade(%ve : !llvm.ptr), ^gfail(%ve : !llvm.ptr)
  ^gmade(%vg: !llvm.ptr):
    llvm.call @virgl_free(%vg) : (!llvm.ptr) -> ()
    layout.store %id, %e, @gpur_res::@res : i64, !llvm.ptr
    layout.store %hv2, %e, @gpur_res::@handle : i64, !llvm.ptr
    layout.store %hs, %e, @gpur_res::@rt : i64, !llvm.ptr
    layout.store %c1, %e, @gpur_res::@planes : i64, !llvm.ptr
    cf.br ^fresh(%e : !llvm.ptr)
  ^gfail(%vf: !llvm.ptr):
    // What was made goes again: the objects (when their stream ran) and
    // the resource (when it was created).
    %ran = arith.cmpi eq, %k2, %c0 : i64
    scf.if %ran {
      llvm.call @virgl_reset(%vf) : (!llvm.ptr) -> ()
      %tys = layout.constant @VIRGL_OBJECT_SURFACE
      %tyv = layout.constant @VIRGL_OBJECT_SAMPLER_VIEW
      llvm.call @virgl_destroy(%vf, %tys, %hs) : (!llvm.ptr, i64, i64) -> ()
      llvm.call @virgl_destroy(%vf, %tyv, %hv2) : (!llvm.ptr, i64, i64) -> ()
      %fd = llvm.call @virgl_data(%vf) : (!llvm.ptr) -> !llvm.ptr
      %fn = llvm.call @virgl_bytes(%vf) : (!llvm.ptr) -> i64
      %t3 = llvm.call @gpu_submit_3d(%ctx, %fd, %fn, %c0, %gfence) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    }
    llvm.call @virgl_free(%vf) : (!llvm.ptr) -> ()
    %created = arith.cmpi eq, %k0, %c0 : i64
    scf.if %created {
      %tu = llvm.call @gpu_resource_unref(%id) : (i64) -> i64
    }
    cf.br ^undo(%e : !llvm.ptr)
  ^undo(%eu: !llvm.ptr):
    func.call @res_unadd(%r, %eu) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^out(%z : !llvm.ptr)
  ^fresh(%ef: !llvm.ptr):
    llvm.store %c1, %made : i64, !llvm.ptr
    cf.br ^out(%ef : !llvm.ptr)
  ^out(%res: !llvm.ptr):
    return %res : !llvm.ptr
  }

  // Draws the n {x, y, w, h} rectangles at rects of scene s (a scene
  // surface's snapshot, render/surface.mlir) into the render-target
  // texture of scene image img (its buffer, of s's size; the whole of it
  // when the texture is new): one pass of the frame build (paths, effect
  // groups, text: everything a scene holds) whose draws keep to the
  // rectangles' bounding box, the rest of the texture kept; one
  // submission (virgl: a SUBMIT_3D queued with a fence, ordered before
  // the display frame that samples the texture; Venus: a command buffer
  // without a target, waited for).  A full glyph atlas is emptied and the
  // pass built once more.  0, -EINVAL (img not ARGB or not a render
  // target) or -errno.
  func.func @gpur_render_image(%r: !llvm.ptr, %s: !llvm.ptr, %img: !llvm.ptr, %rects: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %false = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %fmt = layout.load %img, @scene_image::@format : !llvm.ptr -> i64
    %argbf = layout.constant @SCENE_IMAGE_ARGB
    %isargb = arith.cmpi eq, %fmt, %argbf : i64
    cf.cond_br %isargb, ^rec, ^out(%einval : i64)
  ^rec:
    layout.store %c0, %r, @gpur::@fail : i64, !llvm.ptr
    %made = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %e = func.call @rt_rec(%r, %img, %made) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %ne = llvm.icmp "eq" %e, %z : !llvm.ptr
    %ferr = layout.load %r, @gpur::@fail : !llvm.ptr -> i64
    cf.cond_br %ne, ^out(%ferr : i64), ^go
  ^go:
    func.call @touch(%r, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    %W = layout.load %e, @gpur_res::@w : !llvm.ptr -> i64
    %H = layout.load %e, @gpur_res::@h : !llvm.ptr -> i64
    %rt = layout.load %e, @gpur_res::@rt : !llvm.ptr -> i64
    // A new texture is drawn whole.
    %whole = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %whole : i64, !llvm.ptr
    %wp1 = llvm.getelementptr %whole[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %wp2 = llvm.getelementptr %whole[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %wp3 = llvm.getelementptr %whole[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %wp1 : i64, !llvm.ptr
    llvm.store %W, %wp2 : i64, !llvm.ptr
    llvm.store %H, %wp3 : i64, !llvm.ptr
    %m = llvm.load %made : !llvm.ptr -> i64
    %fresh0 = arith.cmpi ne, %m, %c0 : i64
    // A translucent background (a surface composed over what is below
    // it) clears the texture first (@build), so it is drawn whole.
    %bgv = layout.load %s, @scene::@background : !llvm.ptr -> i64
    %c24b = arith.constant 24 : i64
    %c255b = arith.constant 255 : i64
    %bga = arith.shrui %bgv, %c24b : i64
    %transl = arith.cmpi ne, %bga, %c255b : i64
    %fresh = arith.ori %fresh0, %transl : i1
    %rr = arith.select %fresh, %whole, %rects : !llvm.ptr
    %rn = arith.select %fresh, %c1, %n : i64
    %none = arith.cmpi sle, %rn, %c0 : i64
    cf.cond_br %none, ^out(%c0 : i64), ^which
  ^which:
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    cf.cond_br %isvk, ^venus, ^objects
  ^venus:
    llvm.call @vkr_stage_reset(%vk) : (!llvm.ptr) -> ()
    %v1 = func.call @build(%r, %s, %W, %H, %rr, %rn, %rt) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %vfull = arith.cmpi eq, %v1, %enospc : i64
    %v2 = scf.if %vfull -> (i64) {
      func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
      %x = func.call @build(%r, %s, %W, %H, %rr, %rn, %rt) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %v1 : i64
    }
    %vok = arith.cmpi eq, %v2, %c0 : i64
    cf.cond_br %vok, ^vsubmit, ^vdrop(%v2 : i64)
  ^vdrop(%vd: i64):
    func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
    cf.br ^out(%vd : i64)
  ^vsubmit:
    %vr = func.call @vk_submit(%r, %s, %z, %z, %e, %z, %z, %c0, %z, %c0, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
    cf.br ^out(%vr : i64)
  ^objects:
    %so = func.call @flush_sync(%r) : (!llvm.ptr) -> i64
    %sok = arith.cmpi eq, %so, %c0 : i64
    cf.cond_br %sok, ^enc, ^out(%so : i64)
  ^enc:
    %enc = layout.load %r, @gpur::@enc : !llvm.ptr -> !llvm.ptr
    llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
    %b1 = func.call @build(%r, %s, %W, %H, %rr, %rn, %rt) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %full = arith.cmpi eq, %b1, %enospc : i64
    %b2 = scf.if %full -> (i64) {
      func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
      llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
      %x = func.call @build(%r, %s, %W, %H, %rr, %rn, %rt) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %b1 : i64
    }
    %bok = arith.cmpi eq, %b2, %c0 : i64
    cf.cond_br %bok, ^draws, ^drop(%b2 : i64)
  ^draws:
    %ed = func.call @stream_draws(%r, %c0, %z, %c0, %W, %H) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %dok = arith.cmpi eq, %ed, %c0 : i64
    cf.cond_br %dok, ^submit, ^drop(%ed : i64)
  ^drop(%ee: i64):
    // The dropped stream held the pass's glyph uploads.
    llvm.call @virgl_reset(%enc) : (!llvm.ptr) -> ()
    func.call @atlas_reset(%r) : (!llvm.ptr) -> ()
    cf.br ^out(%ee : i64)
  ^submit:
    %sr = func.call @stream_submit(%r, %s, %e, %z, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> i64
    cf.br ^out(%sr : i64)
  ^out(%ret: i64):
    return %ret : i64
  }

  // Copies surface s's pixels from the host into its backing (after the
  // last frame that drew it): what a digest or a CPU frame reads.  0 or
  // -errno.
  func.func @gpur_readback(%r: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok_nodata = arith.constant 4352 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @target(%r, %s) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %nt, ^out(%enomem : i64), ^wait
  ^wait:
    %fence = layout.load %t, @gpur_res::@fence : !llvm.ptr -> i64
    %w = llvm.call @gpu_fence_wait(%fence) : (i64) -> i64
    %wok = arith.cmpi eq, %w, %c0 : i64
    cf.cond_br %wok, ^which, ^out(%w : i64)
  ^which:
    // A Venus target's pixels are in its mapped scanout buffer.
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    cf.cond_br %isvk, ^venus, ^read
  ^venus:
    %vr = llvm.call @vkr_readback(%vk, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^out(%vr : i64)
  ^read:
    %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
    %id = layout.load %t, @gpur_res::@res : !llvm.ptr -> i64
    %wd = layout.load %t, @gpur_res::@w : !llvm.ptr -> i64
    %ht = layout.load %t, @gpur_res::@h : !llvm.ptr -> i64
    %stride = llvm.call @gpu_surface_stride(%s) : (!llvm.ptr) -> i64
    %fn = llvm.call @gpu_fence_next() : () -> i64
    %tr = llvm.call @gpu_transfer_from_host_3d(%ctx, %id, %c0, %c0, %wd, %ht, %c0, %stride, %fn) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    %st = llvm.call @gpu_status(%tr, %ok_nodata) : (i64, i64) -> i64
    cf.br ^out(%st : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // {frames submitted, draw calls, textures cached, blob vertices (1) or
  // inline (0), context id} into out[5].
  func.func @gpur_stats(%r: !llvm.ptr, %out: !llvm.ptr) {
    %a = layout.load %r, @gpur::@frames : !llvm.ptr -> i64
    %b = layout.load %r, @gpur::@draw_calls : !llvm.ptr -> i64
    %c = layout.load %r, @gpur::@nres : !llvm.ptr -> i64
    %d = layout.load %r, @gpur::@blob : !llvm.ptr -> i64
    %e = func.call @context(%r) : (!llvm.ptr) -> i64
    %f = layout.load %r, @gpur::@count_ns : !llvm.ptr -> i64
    %g = layout.load %r, @gpur::@fill_ns : !llvm.ptr -> i64
    llvm.store %a, %out : i64, !llvm.ptr
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %p5 = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %p6 = llvm.getelementptr %out[6] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %b, %p1 : i64, !llvm.ptr
    llvm.store %c, %p2 : i64, !llvm.ptr
    llvm.store %d, %p3 : i64, !llvm.ptr
    llvm.store %e, %p4 : i64, !llvm.ptr
    llvm.store %f, %p5 : i64, !llvm.ptr
    llvm.store %g, %p6 : i64, !llvm.ptr
    return
  }

  // Forces the fill ranges of every frame build to k (0: adaptive,
  // @fill_ranges); the previous setting.  The shell's `gpu fill`.
  func.func @gpur_fill_ranges(%k: i64) -> i64 {
    %g = llvm.mlir.addressof @fill_force : !llvm.ptr
    %old = llvm.atomicrmw xchg %g, %k acq_rel : !llvm.ptr, i64
    return %old : i64
  }

  // The renderer's context id (virgl or Venus).
  func.func private @context(%r: !llvm.ptr) -> i64 {
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    %c = scf.if %isvk -> (i64) {
      %x = llvm.call @vkr_ctx(%vk) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    return %c : i64
  }

  // A w x h surface the renderer draws into (*out): a 3D render target of
  // the virgl context (gpu_surface_create_3d), or a Venus blob surface
  // with its image (vkr_surface_new).  0 or -errno.
  func.func @gpur_surface_new(%r: !llvm.ptr, %w: i64, %h: i64, %out: !llvm.ptr) -> i64 {
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    %res = scf.if %isvk -> (i64) {
      %x = llvm.call @vkr_surface_new(%vk, %w, %h, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
      %x = llvm.call @gpu_surface_create_3d(%w, %h, %ctx, %out) : (i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %res : i64
  }

  // A CPU frame's w x h rectangle at (x, y) of surface s's backing to the
  // host: TRANSFER_TO_HOST_3D into the virgl render target, or into a
  // Venus surface's mapped buffer (its image refreshed before the next
  // GPU frame).  0 or -errno.
  func.func @gpur_upload(%r: !llvm.ptr, %s: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %ok_nodata = arith.constant 4352 : i64
    %vk = layout.load %r, @gpur::@vk : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %isvk = llvm.icmp "ne" %vk, %z : !llvm.ptr
    %res = scf.if %isvk -> (i64) {
      %v = llvm.call @vkr_upload(%vk, %s, %x, %y, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %v : i64
    } else {
      %ctx = layout.load %r, @gpur::@ctx : !llvm.ptr -> i64
      %id = llvm.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
      %stride = llvm.call @gpu_surface_stride(%s) : (!llvm.ptr) -> i64
      %ro = arith.muli %y, %stride : i64
      %co = arith.muli %x, %c4 : i64
      %off = arith.addi %ro, %co : i64
      %t = llvm.call @gpu_transfer_to_host_3d(%ctx, %id, %x, %y, %w, %h, %off, %stride, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
      %st = llvm.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
      scf.yield %st : i64
    }
    return %res : i64
  }
}
