// Venus renderer: the GPU renderer's backend for a Vulkan host GPU behind
// virtio-gpu's Venus protocol (spec §16.2, §16.4, §37.3).  The scene is
// turned into vertices and draws by render/gpurender.mlir exactly as for
// virgl (same vertex layout, pipelines, clip entries, textures, glyph
// atlases and batching); this module replaces virgl's Gallium stream with
// Vulkan commands (render/venus.mlir) and virgl's TGSI with SPIR-V
// compiled at build time from guest/render/shaders/compositor.mlir by the
// toolchain's own MLIR (`r0-gen spirv`: @spv_compositor).
//
// Context (vkr_new): a Venus context (CTX_CREATE with the VENUS capset 4,
// virtio/gpu.mlir gpu_has_venus) and a shared-memory reply blob (HOST3D,
// blob id 0, mapped in the host-visible region; vkSetReplyCommandStreamMESA).
// Commands whose results the renderer needs (object creation, memory
// requirements, the physical device's properties) carry the reply bit;
// such an exchange is one SUBMIT_3D fenced on ring 0, the context's CPU
// timeline, which the host signals once it has processed the stream, and
// every reply's command type and VkResult are checked (the area is filled
// with 0xff first, so a reply the host never wrote is detected).  Object
// ids are the guest's (a counter per context).  This exchange, the
// context and reply stream and the mapped host-visible buffers are
// render/vnlink.mlir's (@vkr::@link), shared with the column-decode
// compute context (render/vkcompute.mlir).  Setup: VkInstance (API
// 1.3), the first physical device (Vulkan 1.3 required: dynamic
// rendering; its name and version printed), the first graphics queue
// family, VkDevice with VkPhysicalDeviceDynamicRenderingFeatures and
// dualSrcBlend when offered (subpixel text: without it the lcd pipeline
// is not made and frames with subpixel text fail over to the CPU),
// vkGetDeviceQueue2 binding the queue to virtio-gpu ring 1
// (VkDeviceQueueTimelineInfoMESA), one VkShaderModule of the SPIR-V
// words, two samplers (linear and nearest, clamp to edge), descriptor set
// layouts (set 0: the clip entry, a dynamic uniform buffer; sets 1 and 2:
// three combined image samplers, set 2 the path segment texture), the
// pipeline layout (16 bytes of vertex push constants: pixel to clip
// space), the GPU renderer's thirteen graphics pipelines for dynamic
// rendering (VK_KHR_dynamic_rendering, core 1.3: no render pass or
// framebuffer objects) into B8G8R8A8_SRGB, premultiplied source-over
// (ONE, ONE_MINUS_SRC_ALPHA; ONE_MINUS_SRC1_COLOR for subpixel text),
// except the blur passes' (pipeline 11) into B8G8R8A8_UNORM, unblended, a
// descriptor pool, a command pool with a frame and an upload command
// buffer, the frame arena and the upload staging buffer (below) and the
// two glyph atlas textures (R8 and B8G8R8A8, 1024 x 1024).
//
// Memory: buffers the CPU writes or reads are host-visible VkDeviceMemory
// exported as dma-bufs (virglrenderer exports every host-visible
// allocation) and wrapped by RESOURCE_CREATE_BLOB (HOST3D, blob id = the
// memory's object id), each placed by RESOURCE_MAP_BLOB in host-visible
// granules of its own (gpu_hostmem_alloc).  Images live in device-local
// memory.  Every image stays in VK_IMAGE_LAYOUT_GENERAL after its first
// transition, so the only synchronisation is execution and memory
// dependencies: a full barrier between a frame's transfer, draw and
// copy-out phases and one making the copies visible to the host.
//
// Render targets and scanout (vkr_surface_new): a surface is a host-visible
// buffer of B8G8R8X8 rows (stride 4 W) exported as a dma-buf blob, shown
// with SET_SCANOUT_BLOB (virtio/gpu.mlir gpu_surface_create_blob: QEMU
// imports the dma-buf as the scanout texture, the display reads it
// directly) and mapped for the CPU, plus an optimal-tiling B8G8R8A8_SRGB
// image the frames draw into (sRGB: the blend unit decodes, blends in
// linear light and re-encodes, render/canvas.mlir's policy).  The image
// is the colour attachment (an optimal-tiling image is the one target
// every Vulkan driver renders and blends into; a linear image would make
// that depend on the format's linearTilingFeatures); each frame ends by
// copying the frame's region (stale + damage rectangles) from the image
// into the buffer.  The image is refreshed from the buffer (VKR_STALE)
// after a CPU frame wrote the buffer (vkr_upload) and initialised
// (VKR_FRESH: layout transition, then the buffer's pixels) before its
// first use.  The renderer finds a surface's record by its virtio-gpu
// resource id in an XArray (@vkr::@surfs, lib/container/xarray.mlir: the
// ids come from one increasing counter; test_xarray_bench).
//
// Frames (vkr_frame): the vertices go into the arena (VKR_VERTS), the
// clip entries as binary32 words into the arena's uniform region
// (VKR_CLIPS, one VKR_CLIP_STRIDE slot each: the draw's dynamic offset),
// glyph masks staged by vkr_atlas_write while the GPU renderer built the
// frame are already at the arena's start, and so are the frame's path
// segments (the R32G32B32A32_SFLOAT segment texture's rows, view 18).
// Textures a draw samples get their descriptor set when first drawn (set
// 1; the ycbcr pipeline's set holds the three planes: luma nearest,
// chroma bilinear; the path pipelines also bind the segment texture's
// set as set 2).  The frame's command buffer: a barrier, target and
// front images initialised or refreshed, copy-forward of the stale
// rectangles from the front image (vkCmdCopyImage), the staged masks and
// segments into their textures (vkCmdCopyBufferToImage), a barrier, the
// vertex buffer; then the effect groups' render passes in the order the
// GPU renderer recorded them (innermost group first; layer passes
// cleared, blur passes into the UNORM targets), each a
// vkCmdBeginRendering over its texture with its own push constants (its
// texel (0, 0) at the layer box's corner) followed by a barrier, so a
// later pass and the target sample what it rendered; then
// vkCmdBeginRendering (load, store) over the target and every draw of
// the target pass once per damage rectangle, scissored to the rectangle
// and its clip box (pipeline, clip entry and textures bound only when
// they change), a barrier, the region copied into the target's buffer, a
// barrier to the host; vkQueueSubmit; the stream is one SUBMIT_3D fenced on ring 1, the
// queue's timeline, and returns once the GPU finished: the scanout reads
// the dma-buf outside the Vulkan queue's synchronisation, so a frame is
// complete before the compositor flips to it (and the arena and command
// buffer are free for the next one).
//
// Textures (vkr_texture): image, device-local memory and view are made
// (two exchanges), the texels go through the upload buffer in row bands,
// each band one command buffer (the layout transition first) submitted on
// ring 1 and waited for, so a texture is complete before any frame draws
// it; vkr_texture_free destroys it (the GPU renderer calls it after the
// texture's last fence).  Glyph masks are instead staged per frame
// (vkr_atlas_write; vkr_stage_reset forgets them when the GPU renderer
// drops the frame and resets its atlases).
//
// Errors: a failed exchange, an exhausted arena region or descriptor pool
// return -errno and the GPU renderer reports the frame failed, so the
// compositor renders that frame on the CPU (render/compositor.mlir).
//
//   vkr_new() -> vk | null      null without Venus, when the host has no
//       Vulkan 1.3 device or an object cannot be made (the reason printed:
//       "render: venus unavailable: <step>").  Prints
//       "render: venus device <name>, Vulkan <major>.<minor>.<patch>"
//   vkr_free(vk)                the context and everything in it
//   vkr_ctx(vk) -> context id
//   vkr_max_image(vk) -> the device's largest 2D image side
//       (VkPhysicalDeviceLimits.maxImageDimension2D): the GPU renderer
//       asks for no larger texture
//   vkr_texture(vk, h, px, w, h, stride, fmt) -> 0 | -errno   texture of
//       view handle h: w x h texels (rows stride bytes apart) of
//       VIRGL_FORMAT_B8G8R8A8_UNORM or _R8_UNORM
//   vkr_texture_free(vk, h)
//   vkr_texture_blank(vk, h, fmt, w, h, target) -> 0 | -errno   an empty
//       texture h of VIRGL format fmt (B8G8R8A8 UNORM or SRGB, R8,
//       R32G32B32A32_FLOAT): the glyph atlases and the path segment
//       texture, or with target != 0 a colour attachment (effect layers
//       and blur targets)
//   vkr_atlas_write(vk, h, x, y, w, h, stride, px, bpp) -> 0 | -ENOSPC
//       stage a w x h mask (bpp bytes per texel) for (x, y) of texture h
//   vkr_stage_reset(vk)         forget the staged masks
//   vkr_surface_new(vk, w, h, out) -> 0 | -errno   *out = a blob surface
//       with its image
//   vkr_surface_forget(vk, s)   its Vulkan objects (before
//       gpu_surface_destroy)
//   vkr_upload(vk, s, x, y, w, h) -> 0   a CPU frame's rectangle from
//       s's pixels into its buffer (the image refreshed before its next use)
//   vkr_readback(vk, s) -> 0    s's buffer into its pixels
//   vkr_frame(vk, ts, fs, srects, ns, rects, n, verts, nv, draws, nd,
//       spans, clips, nc, ops, order, norder, fence, calls) -> 0 | -errno
//       one frame (above) with its render passes (the draws sorted by
//       pass, spans = each pass's first draw and count); *calls gets the
//       draw calls
// Costs: O(vertices + passes + draws + target draws x rectangles +
// staged bytes) per frame plus one submission; an image one exchange
// (two for a shape not seen before: its memory requirements first), a
// texture's upload one submission per band (the first also setting its
// layout).  One task uses a renderer at a time.
module {
  llvm.func @vnl_ask(!llvm.ptr, i64)
  llvm.func @vnl_enc(!llvm.ptr) -> !llvm.ptr
  llvm.func @vnl_first(i64, i64) -> i64
  llvm.func @vnl_flush(!llvm.ptr, i64) -> i64
  llvm.func @vnl_flush_fenced(!llvm.ptr, i64, i64) -> i64
  llvm.func @vnl_spill(!llvm.ptr)
  llvm.func @vnl_host_buffer(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vnl_is(!llvm.ptr, i64, i64) -> i64
  llvm.func @vnl_mapped(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vnl_memtype(!llvm.ptr, i64, i64) -> i64
  llvm.func @vnl_oid(!llvm.ptr) -> i64
  llvm.func @vnl_ok(!llvm.ptr, i64, i64, i1) -> i64
  llvm.func @vnl_open(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vnl_discover(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @vnl_rd32(!llvm.ptr, i64) -> i64
  llvm.func @vnl_rd64(!llvm.ptr, i64) -> i64
  llvm.func @vnl_close(!llvm.ptr, i64)
  llvm.func @vnl_unmap(!llvm.ptr, !llvm.ptr)
  llvm.mlir.global internal constant @ctx_name("ring0-venus")
  llvm.mlir.global internal constant @e_vs("vs\00")
  llvm.mlir.global internal constant @e_solid("fs_solid\00")
  llvm.mlir.global internal constant @e_sdf("fs_sdf\00")
  llvm.mlir.global internal constant @e_tri("fs_tri\00")
  llvm.mlir.global internal constant @e_line("fs_line\00")
  llvm.mlir.global internal constant @e_image("fs_image\00")
  llvm.mlir.global internal constant @e_mask("fs_mask\00")
  llvm.mlir.global internal constant @e_lcd("fs_lcd\00")
  llvm.mlir.global internal constant @e_ycbcr("fs_ycbcr\00")
  llvm.mlir.global internal constant @e_path("fs_path\00")
  llvm.mlir.global internal constant @e_pathimg("fs_pathimg\00")
  llvm.mlir.global internal constant @e_layer("fs_layer\00")
  llvm.mlir.global internal constant @e_blur("fs_blur\00")
  llvm.mlir.global internal constant @e_alpha("fs_alpha\00")
  llvm.mlir.global internal constant @msg_device("render: venus device \00")
  llvm.mlir.global internal constant @msg_vulkan(", Vulkan \00")
  llvm.mlir.global internal constant @msg_dot(".\00")
  llvm.mlir.global internal constant @msg_nl("\0A\00")
  llvm.mlir.global internal constant @msg_fail("render: venus unavailable: \00")
  llvm.mlir.global internal constant @why_ctx("context\0A\00")
  llvm.mlir.global internal constant @why_reply("reply stream\0A\00")
  llvm.mlir.global internal constant @why_instance("instance or physical device\0A\00")
  llvm.mlir.global internal constant @why_version("no Vulkan 1.3 device\0A\00")
  llvm.mlir.global internal constant @why_queue("no graphics queue\0A\00")
  llvm.mlir.global internal constant @why_device("device, shaders or pipelines\0A\00")
  llvm.mlir.global internal constant @why_buffers("mapped buffers\0A\00")
  llvm.mlir.global internal constant @why_atlas("atlas textures\0A\00")
  llvm.mlir.global external constant @spv_compositor() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @spv_compositor_words() : i64

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  llvm.func @xa_load(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @xa_store(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @xa_erase(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @xa_destroy(!llvm.ptr)
  llvm.func @virgl_new(i64) -> !llvm.ptr
  llvm.func @gpu_has_venus() -> i1
  llvm.func @gpu_surface_create_blob(i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @gpu_surface_id(!llvm.ptr) -> i64
  llvm.func @gpu_surface_destroy(!llvm.ptr) -> i64
  llvm.func @gpu_surface_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @gpu_surface_map(!llvm.ptr) -> !llvm.ptr
  llvm.func @gpu_surface_stride(!llvm.ptr) -> i64
  llvm.func @gpu_surface_height(!llvm.ptr) -> i64
  llvm.func @vn_create_device(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_get_device_queue(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_allocate_memory(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_free_memory(!llvm.ptr, i64, i64)
  llvm.func @vn_destroy_buffer(!llvm.ptr, i64, i64)
  llvm.func @vn_create_image(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @vn_destroy_image(!llvm.ptr, i64, i64)
  llvm.func @vn_image_requirements(!llvm.ptr, i64, i64)
  llvm.func @vn_bind_image(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_create_image_view(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_destroy_image_view(!llvm.ptr, i64, i64)
  llvm.func @vn_create_sampler(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_create_shader_module(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64)
  llvm.func @vn_create_set_layout_ubo(!llvm.ptr, i64, i64)
  llvm.func @vn_create_set_layout_tex(!llvm.ptr, i64, i64)
  llvm.func @vn_create_pipeline_layout(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @vn_create_descriptor_pool(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @vn_allocate_set(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_free_set(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_write_image(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @vn_write_ubo(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @vn_create_pipeline(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_create_command_pool(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_allocate_command_buffer(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_begin_commands(!llvm.ptr, i64)
  llvm.func @vn_end_commands(!llvm.ptr, i64)
  llvm.func @vn_cmd_barrier(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @vn_cmd_layout(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @vn_cmd_copy_image(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @vn_cmd_buffer_to_image(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @vn_cmd_image_to_buffer(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @vn_cmd_begin_rendering(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @vn_cmd_end_rendering(!llvm.ptr, i64)
  llvm.func @vn_cmd_bind_pipeline(!llvm.ptr, i64, i64)
  llvm.func @vn_cmd_viewport(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_cmd_scissor(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @vn_cmd_bind_ubo(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_cmd_bind_tex(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_cmd_bind_vertices(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_cmd_draw(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_cmd_push(!llvm.ptr, i64, i64, !llvm.ptr, i64)
  llvm.func @vn_queue_submit(!llvm.ptr, i64, i64)

  //===-- exchanges with the host ------------------------------------------===//

  func.func private @dev(%vk: !llvm.ptr) -> i64 {
    %lnk1 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %d = layout.load %lnk1, @vn_link::@device : !llvm.ptr -> i64
    return %d : i64
  }

  //===-- buffers and images ----------------------------------------------===//

  // A 2D image of format fmt (w x h, usage flags, create flags) in
  // device-local memory (any allowed memory when none is device-local)
  // with a view of the same format: out[0..2] = image, memory, view.  0
  // or -errno; what was made is destroyed again.  The memory size and
  // type are a function of the create info (Vulkan 1.3, maintenance4:
  // vkGetDeviceImageMemoryRequirements), kept in @vkr::@reqs: a repeated
  // shape is made in one exchange, a new one in two (its requirements
  // first).
  func.func private @image(%vk: !llvm.ptr, %flags: i64, %fmt: i64, %w: i64, %h: i64, %usage: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c36 = arith.constant 36 : i64
    %c48 = arith.constant 48 : i64
    %c52 = arith.constant 52 : i64
    %c56 = arith.constant 56 : i64
    %c63 = arith.constant 63 : i64
    %c80 = arith.constant 80 : i64
    %c256 = arith.constant 256 : i64
    %c65536 = arith.constant 65536 : i64
    %t21 = arith.constant 21 : i64
    %t29 = arith.constant 29 : i64
    %t31 = arith.constant 31 : i64
    %t54 = arith.constant 54 : i64
    %t57 = arith.constant 57 : i64
    %enodev = arith.constant -19 : i64
    %false = arith.constant false
    %l = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%l) : (!llvm.ptr) -> !llvm.ptr
    %dev = func.call @dev(%vk) : (!llvm.ptr) -> i64
    %img = llvm.call @vnl_oid(%l) : (!llvm.ptr) -> i64
    %mem = llvm.call @vnl_oid(%l) : (!llvm.ptr) -> i64
    %view = llvm.call @vnl_oid(%l) : (!llvm.ptr) -> i64
    // The cache key packs the create info: fmt | w << 16 | h << 32 |
    // usage << 48 | flags << 56 (a wider field is never cached).
    %f1 = arith.cmpi ult, %fmt, %c65536 : i64
    %f2 = arith.cmpi ult, %w, %c65536 : i64
    %f3 = arith.cmpi ult, %h, %c65536 : i64
    %f4 = arith.cmpi ult, %usage, %c256 : i64
    %f5 = arith.cmpi ult, %flags, %c256 : i64
    %g1 = arith.andi %f1, %f2 : i1
    %g2 = arith.andi %g1, %f3 : i1
    %g3 = arith.andi %g2, %f4 : i1
    %packs = arith.andi %g3, %f5 : i1
    %kw = arith.shli %w, %c16 : i64
    %kh = arith.shli %h, %c32 : i64
    %ku = arith.shli %usage, %c48 : i64
    %kf = arith.shli %flags, %c56 : i64
    %k01 = arith.ori %fmt, %kw : i64
    %k02 = arith.ori %k01, %kh : i64
    %k03 = arith.ori %k02, %ku : i64
    %key = arith.ori %k03, %kf : i64
    %reqs = layout.load %vk, @vkr::@reqs : !llvm.ptr -> !llvm.ptr
    %rz = llvm.mlir.zero : !llvm.ptr
    %hasmap = llvm.icmp "ne" %reqs, %rz : !llvm.ptr
    %cache = arith.andi %packs, %hasmap : i1
    %rp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %got = scf.if %cache -> (i64) {
      %g = llvm.call @hm_get(%reqs, %key, %rp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %g : i64
    } else {
      scf.yield %c0 : i64
    }
    %hit = arith.cmpi eq, %got, %c1 : i64
    cf.cond_br %hit, ^fused, ^query
  ^fused:
    // Image, memory, binding and view in one exchange: replies at 0 (24
    // bytes), 24 (24), 48 (8) and 56 (24).
    %rv = llvm.load %rp : !llvm.ptr -> i64
    %fsize = arith.shrui %rv, %c6 : i64
    %ftype = arith.andi %rv, %c63 : i64
    llvm.call @vnl_ask(%l, %c80) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_create_image(%e, %dev, %flags, %fmt, %w, %h, %usage, %img) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    llvm.call @vn_allocate_memory(%e, %dev, %fsize, %ftype, %mem) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @vn_bind_image(%e, %dev, %img, %mem) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @vn_create_image_view(%e, %dev, %img, %fmt, %view) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %ff = llvm.call @vnl_flush(%l, %c0) : (!llvm.ptr, i64) -> i64
    %fi = llvm.call @vnl_ok(%l, %c0, %t54, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %fm = llvm.call @vnl_ok(%l, %c24, %t21, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %fb = llvm.call @vnl_ok(%l, %c48, %t29, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %fv = llvm.call @vnl_ok(%l, %c56, %t57, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %fe0 = llvm.call @vnl_first(%ff, %fi) : (i64, i64) -> i64
    %fe1 = llvm.call @vnl_first(%fe0, %fm) : (i64, i64) -> i64
    %fe2 = llvm.call @vnl_first(%fe1, %fb) : (i64, i64) -> i64
    %fe3 = llvm.call @vnl_first(%fe2, %fv) : (i64, i64) -> i64
    %fok = arith.cmpi eq, %fe3, %c0 : i64
    %fsent = arith.cmpi eq, %ff, %c0 : i64
    %fiok = arith.cmpi eq, %fi, %c0 : i64
    %fmok = arith.cmpi eq, %fm, %c0 : i64
    %fvok = arith.cmpi eq, %fv, %c0 : i64
    %figo = arith.andi %fsent, %fiok : i1
    %fmgo = arith.andi %fsent, %fmok : i1
    %fvgo = arith.andi %fsent, %fvok : i1
    cf.cond_br %fok, ^done, ^unmake(%figo, %fmgo, %fvgo, %fe3 : i1, i1, i1, i64)
  ^query:
    // Replies: the image at 0 (24 bytes), its requirements at 24.
    llvm.call @vnl_ask(%l, %c56) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_create_image(%e, %dev, %flags, %fmt, %w, %h, %usage, %img) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    llvm.call @vn_image_requirements(%e, %dev, %img) : (!llvm.ptr, i64, i64) -> ()
    %f0 = llvm.call @vnl_flush(%l, %c0) : (!llvm.ptr, i64) -> i64
    %k0 = llvm.call @vnl_ok(%l, %c0, %t54, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %k1 = llvm.call @vnl_is(%l, %c24, %t31) : (!llvm.ptr, i64, i64) -> i64
    %e0 = llvm.call @vnl_first(%f0, %k0) : (i64, i64) -> i64
    %made = arith.cmpi eq, %e0, %c0 : i64
    cf.cond_br %made, ^reqs, ^out(%e0 : i64)
  ^reqs:
    %okr = arith.cmpi eq, %k1, %c0 : i64
    cf.cond_br %okr, ^type, ^no_img(%k1 : i64)
  ^type:
    %rsize = llvm.call @vnl_rd64(%l, %c36) : (!llvm.ptr, i64) -> i64
    %bits = llvm.call @vnl_rd32(%l, %c52) : (!llvm.ptr, i64) -> i64
    %mt0 = llvm.call @vnl_memtype(%l, %bits, %c1) : (!llvm.ptr, i64, i64) -> i64
    %mt1 = llvm.call @vnl_memtype(%l, %bits, %c0) : (!llvm.ptr, i64, i64) -> i64
    %local = arith.cmpi sge, %mt0, %c0 : i64
    %mt = arith.select %local, %mt0, %mt1 : i64
    %hasmt = arith.cmpi sge, %mt, %c0 : i64
    cf.cond_br %hasmt, ^alloc, ^no_img(%enodev : i64)
  ^alloc:
    // Remembered for the next image of this shape (memory types number
    // at most 32).
    scf.if %cache {
      %sz6 = arith.shli %rsize, %c6 : i64
      %val = arith.ori %sz6, %mt : i64
      func.call @remember(%vk, %key, %val) : (!llvm.ptr, i64, i64) -> ()
    }
    // Replies: memory at 0 (24 bytes), binding at 24 (8), view at 32.
    llvm.call @vnl_ask(%l, %c56) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_allocate_memory(%e, %dev, %rsize, %mt, %mem) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @vn_bind_image(%e, %dev, %img, %mem) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @vn_create_image_view(%e, %dev, %img, %fmt, %view) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %f1r = llvm.call @vnl_flush(%l, %c0) : (!llvm.ptr, i64) -> i64
    %k2 = llvm.call @vnl_ok(%l, %c0, %t21, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %k3 = llvm.call @vnl_ok(%l, %c24, %t29, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %k4 = llvm.call @vnl_ok(%l, %c32, %t57, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %e1 = llvm.call @vnl_first(%f1r, %k2) : (i64, i64) -> i64
    %e2 = llvm.call @vnl_first(%e1, %k3) : (i64, i64) -> i64
    %e3 = llvm.call @vnl_first(%e2, %k4) : (i64, i64) -> i64
    %okv = arith.cmpi eq, %e3, %c0 : i64
    %true = arith.constant true
    %sent = arith.cmpi eq, %f1r, %c0 : i64
    %mok = arith.cmpi eq, %k2, %c0 : i64
    %vok = arith.cmpi eq, %k4, %c0 : i64
    %qmgo = arith.andi %sent, %mok : i1
    %qvgo = arith.andi %sent, %vok : i1
    cf.cond_br %okv, ^done, ^unmake(%true, %qmgo, %qvgo, %e3 : i1, i1, i1, i64)
  ^done:
    llvm.store %img, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %mem, %o1 : i64, !llvm.ptr
    llvm.store %view, %o2 : i64, !llvm.ptr
    return %c0 : i64
  ^unmake(%igo: i1, %mgo: i1, %vgo: i1, %em: i64):
    // The objects whose replies said they were made (none of an exchange
    // that failed).
    scf.if %vgo {
      llvm.call @vn_destroy_image_view(%e, %dev, %view) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.if %igo {
      llvm.call @vn_destroy_image(%e, %dev, %img) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.if %mgo {
      llvm.call @vn_free_memory(%e, %dev, %mem) : (!llvm.ptr, i64, i64) -> ()
    }
    cf.br ^out(%em : i64)
  ^no_img(%ei: i64):
    llvm.call @vn_destroy_image(%e, %dev, %img) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^out(%ei : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Adds key -> val to @vkr::@reqs.  The map is made with room for
  // VKR_REQS shapes and starts again empty when they are taken (shapes
  // come and go with window sizes), so no put ever allocates; a map that
  // cannot be made again leaves later images unremembered (two
  // exchanges each, as without it).
  func.func private @remember(%vk: !llvm.ptr, %key: i64, %val: i64) {
    %c1 = arith.constant 1 : i64
    %cap = layout.constant @VKR_REQS
    %n = layout.load %vk, @vkr::@nreqs : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %cap : i64
    %m0 = layout.load %vk, @vkr::@reqs : !llvm.ptr -> !llvm.ptr
    %m = scf.if %full -> (!llvm.ptr) {
      llvm.call @hm_destroy(%m0) : (!llvm.ptr) -> ()
      %mn = llvm.call @hm_create(%cap) : (i64) -> !llvm.ptr
      layout.store %mn, %vk, @vkr::@reqs : !llvm.ptr, !llvm.ptr
      %c0 = arith.constant 0 : i64
      layout.store %c0, %vk, @vkr::@nreqs : i64, !llvm.ptr
      scf.yield %mn : !llvm.ptr
    } else {
      scf.yield %m0 : !llvm.ptr
    }
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %m, %z : !llvm.ptr
    scf.if %has {
      %r = llvm.call @hm_put(%m, %key, %val) : (!llvm.ptr, i64, i64) -> i64
      %n1 = layout.load %vk, @vkr::@nreqs : !llvm.ptr -> i64
      %n2 = arith.addi %n1, %c1 : i64
      layout.store %n2, %vk, @vkr::@nreqs : i64, !llvm.ptr
    }
    return
  }

  // Destroys image, view and memory (queued with the next submission).
  func.func private @drop_image(%vk: !llvm.ptr, %img: i64, %mem: i64, %view: i64) {
    %lnk19 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk19) : (!llvm.ptr) -> !llvm.ptr
    %dev = func.call @dev(%vk) : (!llvm.ptr) -> i64
    llvm.call @vn_destroy_image_view(%e, %dev, %view) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_destroy_image(%e, %dev, %img) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_free_memory(%e, %dev, %mem) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // A full execution and memory dependency between everything recorded
  // before and after it (the frame's phases).
  func.func private @full_barrier(%vk: !llvm.ptr, %cmd: i64) {
    %all = arith.constant 65536 : i64
    %wr = arith.constant 65536 : i64
    %rw = arith.constant 98304 : i64
    %lnk20 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk20) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @vn_cmd_barrier(%e, %cmd, %all, %all, %wr, %rw) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  // The image's first layout transition, UNDEFINED -> GENERAL (contents
  // discarded), ordered before all later commands.
  func.func private @init_layout(%vk: !llvm.ptr, %cmd: i64, %img: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %all = arith.constant 65536 : i64
    %rw = arith.constant 98304 : i64
    %lnk21 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk21) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @vn_cmd_layout(%e, %cmd, %c1, %all, %c0, %rw, %c0, %c1, %img) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  //===-- textures --------------------------------------------------------===//

  // The texture record of view handle h, or null.
  func.func private @tex(%vk: !llvm.ptr, %h: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = layout.load %vk, @vkr::@tex_map : !llvm.ptr -> !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %got = llvm.call @hm_get(%m, %h, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = arith.cmpi eq, %got, %c1 : i64
    %r = scf.if %hit -> (!llvm.ptr) {
      %v = llvm.load %out : !llvm.ptr -> i64
      %p = llvm.inttoptr %v : i64 to !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // A second view of image img as Vulkan format fmt (one exchange): its
  // id, or -errno.
  func.func private @view_of(%vk: !llvm.ptr, %img: i64, %fmt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %t57 = arith.constant 57 : i64
    %false = arith.constant false
    %lnk22 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk22) : (!llvm.ptr) -> !llvm.ptr
    %dev = func.call @dev(%vk) : (!llvm.ptr) -> i64
    %lnk23 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %view = llvm.call @vnl_oid(%lnk23) : (!llvm.ptr) -> i64
    %lnk24 = layout.addr %vk, @vkr::@link : !llvm.ptr
    llvm.call @vnl_ask(%lnk24, %c24) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_create_image_view(%e, %dev, %img, %fmt, %view) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %lnk25 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %f = llvm.call @vnl_flush(%lnk25, %c0) : (!llvm.ptr, i64) -> i64
    %lnk26 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %k = llvm.call @vnl_ok(%lnk26, %c0, %t57, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %r = llvm.call @vnl_first(%f, %k) : (i64, i64) -> i64
    %good = arith.cmpi eq, %r, %c0 : i64
    %res = arith.select %good, %view, %r : i64
    return %res : i64
  }

  // A texture record for view handle h: a sampled w x h image of Vulkan
  // format fmt (also a transfer destination), its layout not yet set;
  // target 1: also a colour attachment through that view; target 2: a
  // mutable-format image (fmt B8G8R8A8_UNORM) with a second view, its
  // B8G8R8A8_SRGB colour attachment (@aview).  The record, or null (*err
  // = -errno).
  func.func private @tex_new(%vk: !llvm.ptr, %h: i64, %fmt: i64, %w: i64, %hh: i64, %target: i64, %err: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    // SAMPLED | TRANSFER_DST, with COLOR_ATTACHMENT for a target.
    %sampled = arith.constant 6 : i64
    %attach = arith.constant 22 : i64
    %ist = arith.cmpi ne, %target, %c0 : i64
    %usage = arith.select %ist, %attach, %sampled : i64
    %mut = arith.cmpi eq, %target, %c2 : i64
    %mflag = arith.constant 8 : i64
    %flags = arith.select %mut, %mflag, %c0 : i64
    %o = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = func.call @image(%vk, %flags, %fmt, %w, %hh, %usage, %o) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^views, ^fail(%r : i64)
  ^views:
    %img = llvm.load %o : !llvm.ptr -> i64
    %o1 = llvm.getelementptr %o[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %o[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %mem = llvm.load %o1 : !llvm.ptr -> i64
    %view = llvm.load %o2 : !llvm.ptr -> i64
    %srgb = arith.constant 50 : i64
    %av = scf.if %mut -> (i64) {
      %x = func.call @view_of(%vk, %img, %srgb) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %avbad = arith.cmpi slt, %av, %c0 : i64
    cf.cond_br %avbad, ^no_aview(%img, %mem, %view, %av : i64, i64, i64, i64), ^rec
  ^no_aview(%ai: i64, %am: i64, %avw: i64, %ae: i64):
    func.call @drop_image(%vk, %ai, %am, %avw) : (!llvm.ptr, i64, i64, i64) -> ()
    cf.br ^fail(%ae : i64)
  ^rec:
    %tsz = layout.size @vkr_tex
    %t = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %nt, ^oom(%img, %mem, %view : i64, i64, i64), ^put
  ^put:
    layout.store %img, %t, @vkr_tex::@image : i64, !llvm.ptr
    layout.store %mem, %t, @vkr_tex::@mem : i64, !llvm.ptr
    layout.store %view, %t, @vkr_tex::@view : i64, !llvm.ptr
    layout.store %av, %t, @vkr_tex::@aview : i64, !llvm.ptr
    layout.store %w, %t, @vkr_tex::@w : i64, !llvm.ptr
    layout.store %hh, %t, @vkr_tex::@h : i64, !llvm.ptr
    %m = layout.load %vk, @vkr::@tex_map : !llvm.ptr -> !llvm.ptr
    %ti = llvm.ptrtoint %t : !llvm.ptr to i64
    %pr = llvm.call @hm_put(%m, %h, %ti) : (!llvm.ptr, i64, i64) -> i64
    %pok = arith.cmpi sge, %pr, %c0 : i64
    cf.cond_br %pok, ^done(%t : !llvm.ptr), ^oom_rec(%t, %img, %mem, %view : !llvm.ptr, i64, i64, i64)
  ^done(%res: !llvm.ptr):
    return %res : !llvm.ptr
  ^oom_rec(%tf: !llvm.ptr, %i2: i64, %m2: i64, %v2: i64):
    llvm.call @free(%tf) : (!llvm.ptr) -> ()
    cf.br ^oom(%i2, %m2, %v2 : i64, i64, i64)
  ^oom(%i1: i64, %m1: i64, %v1: i64):
    %hasav = arith.cmpi sgt, %av, %c0 : i64
    scf.if %hasav {
      %lnk27 = layout.addr %vk, @vkr::@link : !llvm.ptr
      %ea = llvm.call @vnl_enc(%lnk27) : (!llvm.ptr) -> !llvm.ptr
      %da = func.call @dev(%vk) : (!llvm.ptr) -> i64
      llvm.call @vn_destroy_image_view(%ea, %da, %av) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @drop_image(%vk, %i1, %m1, %v1) : (!llvm.ptr, i64, i64, i64) -> ()
    cf.br ^fail(%enomem : i64)
  ^fail(%e: i64):
    llvm.store %e, %err : i64, !llvm.ptr
    return %z : !llvm.ptr
  }

  // Vulkan format and bytes per texel of a VIRGL_FORMAT_* the GPU
  // renderer uses: B8G8R8A8_UNORM (1) -> 44, B8G8R8A8_SRGB (100) -> 50,
  // R8_UNORM (64) -> 9, R32G32B32A32_FLOAT (31) -> 109.
  func.func private @vk_format(%vf: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c44 = arith.constant 44 : i64
    %c50 = arith.constant 50 : i64
    %c109 = arith.constant 109 : i64
    %r8 = layout.constant @VIRGL_FORMAT_R8_UNORM
    %srgb = layout.constant @VIRGL_FORMAT_B8G8R8A8_SRGB
    %f128 = layout.constant @VIRGL_FORMAT_R32G32B32A32_FLOAT
    %isr8 = arith.cmpi eq, %vf, %r8 : i64
    %iss = arith.cmpi eq, %vf, %srgb : i64
    %isf = arith.cmpi eq, %vf, %f128 : i64
    %f0 = arith.select %iss, %c50, %c44 : i64
    %f1 = arith.select %isr8, %c9, %f0 : i64
    %f = arith.select %isf, %c109, %f1 : i64
    %b0 = arith.select %isr8, %c1, %c4 : i64
    %b = arith.select %isf, %c16, %b0 : i64
    return %f, %b : i64, i64
  }

  // Texture h: w x h texels of VIRGL format vf at px (rows stride bytes
  // apart), its layout set and its texels uploaded by the same
  // submissions (@texture_write).  0 or -errno (the texture is gone
  // again).
  func.func @vkr_texture(%vk: !llvm.ptr, %h: i64, %px: !llvm.ptr, %w: i64, %hh: i64, %stride: i64, %vf: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @texture_make(%vk, %h, %vf, %w, %hh, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^fill, ^out(%r : i64)
  ^fill:
    %u = func.call @texture_write(%vk, %h, %px, %stride, %w, %hh) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %uok = arith.cmpi eq, %u, %c0 : i64
    scf.if %uok {
    } else {
      func.call @vkr_texture_free(%vk, %h) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^out(%u : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // The w x h texels at px (rows stride bytes apart) into the new
  // texture h (w x h, layout still UNDEFINED), through the staging buffer
  // in bands of whole rows, each band one submission on the queue's
  // ring, waited for, the first one setting the layout before its copy
  // (no submission of its own): the texture is up to date before any
  // later frame samples it.  0, -EINVAL (no such texture), -E2BIG (a row
  // larger than the staging buffer) or -errno.
  func.func private @texture_write(%vk: !llvm.ptr, %h: i64, %px: !llvm.ptr, %stride: i64, %w: i64, %hh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e2big = arith.constant -7 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @tex(%vk, %h) : (!llvm.ptr, i64) -> !llvm.ptr
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %nt, ^out(%einval : i64), ^bands
  ^bands:
    %img = layout.load %t, @vkr_tex::@image : !llvm.ptr -> i64
    %bpp = layout.load %t, @vkr_tex::@bpp : !llvm.ptr -> i64
    %row = arith.muli %w, %bpp : i64
    %cap = layout.constant @VKR_UPLOAD
    %band = arith.divui %cap, %row : i64
    %fits = arith.cmpi ne, %band, %c0 : i64
    cf.cond_br %fits, ^go, ^out(%e2big : i64)
  ^go:
    %up = layout.addr %vk, @vkr::@up : !llvm.ptr
    %ubuf = layout.load %up, @vkr_buf::@buf : !llvm.ptr -> i64
    %umap = layout.load %up, @vkr_buf::@map : !llvm.ptr -> !llvm.ptr
    %cmd = layout.load %vk, @vkr::@cmd_up : !llvm.ptr -> i64
    %queue = layout.load %vk, @vkr::@queue : !llvm.ptr -> i64
    %lnk28 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk28) : (!llvm.ptr) -> !llvm.ptr
    %res:2 = scf.while (%y = %c0, %acc = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %y, %hh : i64
      %fine = arith.cmpi eq, %acc, %c0 : i64
      %go = arith.andi %more, %fine : i1
      scf.condition(%go) %y, %acc : i64, i64
    } do {
    ^bb0(%y: i64, %acc: i64):
      %left = arith.subi %hh, %y : i64
      %n = arith.minui %band, %left : i64
      scf.for %k = %c0 to %n step %c1 : i64 {
        %yy = arith.addi %y, %k : i64
        %so = arith.muli %yy, %stride : i64
        %src = llvm.getelementptr %px[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %doff = arith.muli %k, %row : i64
        %dst = llvm.getelementptr %umap[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.call @memcpy(%dst, %src, %row) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      llvm.call @vn_begin_commands(%e, %cmd) : (!llvm.ptr, i64) -> ()
      %first = arith.cmpi eq, %y, %c0 : i64
      scf.if %first {
        func.call @init_layout(%vk, %cmd, %img) : (!llvm.ptr, i64, i64) -> ()
      }
      llvm.call @vn_cmd_buffer_to_image(%e, %cmd, %ubuf, %img, %c0, %w, %c0, %y, %w, %n) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      func.call @full_barrier(%vk, %cmd) : (!llvm.ptr, i64) -> ()
      llvm.call @vn_end_commands(%e, %cmd) : (!llvm.ptr, i64) -> ()
      llvm.call @vn_queue_submit(%e, %queue, %cmd) : (!llvm.ptr, i64, i64) -> ()
      %lnk29 = layout.addr %vk, @vkr::@link : !llvm.ptr
      %f = llvm.call @vnl_flush(%lnk29, %c1) : (!llvm.ptr, i64) -> i64
      %y1 = arith.addi %y, %n : i64
      scf.yield %y1, %f : i64, i64
    }
    cf.br ^out(%res#1 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Destroys texture h (after the last frame that used it) and its
  // descriptor set; the commands go with the next submission.
  func.func @vkr_texture_free(%vk: !llvm.ptr, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @tex(%vk, %h) : (!llvm.ptr, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %z : !llvm.ptr
    scf.if %has {
      %lnk30 = layout.addr %vk, @vkr::@link : !llvm.ptr
      %e = llvm.call @vnl_enc(%lnk30) : (!llvm.ptr) -> !llvm.ptr
      %dev = func.call @dev(%vk) : (!llvm.ptr) -> i64
      %set = layout.load %t, @vkr_tex::@set : !llvm.ptr -> i64
      %hasset = arith.cmpi ne, %set, %c0 : i64
      scf.if %hasset {
        %pool = layout.load %vk, @vkr::@pool : !llvm.ptr -> i64
        llvm.call @vn_free_set(%e, %dev, %pool, %set) : (!llvm.ptr, i64, i64, i64) -> ()
        %n = layout.load %vk, @vkr::@sets : !llvm.ptr -> i64
        %n1 = arith.subi %n, %c1 : i64
        layout.store %n1, %vk, @vkr::@sets : i64, !llvm.ptr
      }
      %img = layout.load %t, @vkr_tex::@image : !llvm.ptr -> i64
      %mem = layout.load %t, @vkr_tex::@mem : !llvm.ptr -> i64
      %view = layout.load %t, @vkr_tex::@view : !llvm.ptr -> i64
      %av = layout.load %t, @vkr_tex::@aview : !llvm.ptr -> i64
      %hasav = arith.cmpi ne, %av, %c0 : i64
      scf.if %hasav {
        llvm.call @vn_destroy_image_view(%e, %dev, %av) : (!llvm.ptr, i64, i64) -> ()
      }
      func.call @drop_image(%vk, %img, %mem, %view) : (!llvm.ptr, i64, i64, i64) -> ()
      %m = layout.load %vk, @vkr::@tex_map : !llvm.ptr -> !llvm.ptr
      %d = llvm.call @hm_del(%m, %h) : (!llvm.ptr, i64) -> i64
      llvm.call @free(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  // An empty w x h texture h of VIRGL format vf, its layout set: a glyph
  // atlas or the path segment texture (texels reach them through
  // vkr_atlas_write); target 1: also a colour attachment (an effect
  // group's layer or blur target: frames render into it through view h
  // and sample it); target 2 (vf B8G8R8A8_UNORM): a colour attachment
  // through an sRGB view of it (a scene surface's buffer: drawn in linear
  // light, sampled through view h as encoded linear premultiplied texels,
  // which the image shader decodes without unpremultiplying).  0 or
  // -errno.
  func.func @vkr_texture_blank(%vk: !llvm.ptr, %h: i64, %vf: i64, %w: i64, %hh: i64, %target: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = func.call @texture_make(%vk, %h, %vf, %w, %hh, %target) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %made = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %made, ^init, ^fail
  ^fail:
    return %r : i64
  ^init:
    %t = func.call @tex(%vk, %h) : (!llvm.ptr, i64) -> !llvm.ptr
    %img = layout.load %t, @vkr_tex::@image : !llvm.ptr -> i64
    %cmd = layout.load %vk, @vkr::@cmd_up : !llvm.ptr -> i64
    %queue = layout.load %vk, @vkr::@queue : !llvm.ptr -> i64
    %lnk31 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk31) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @vn_begin_commands(%e, %cmd) : (!llvm.ptr, i64) -> ()
    func.call @init_layout(%vk, %cmd, %img) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_end_commands(%e, %cmd) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_queue_submit(%e, %queue, %cmd) : (!llvm.ptr, i64, i64) -> ()
    %lnk32 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %f = llvm.call @vnl_flush(%lnk32, %c1) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %f, %c0 : i64
    scf.if %ok {
    } else {
      func.call @vkr_texture_free(%vk, %h) : (!llvm.ptr, i64) -> ()
    }
    return %f : i64
  }

  // Texture h of VIRGL format vf (tex_new), its layout still UNDEFINED.
  // 0 or -errno.
  func.func private @texture_make(%vk: !llvm.ptr, %h: i64, %vf: i64, %w: i64, %hh: i64, %target: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fmt, %bpp = func.call @vk_format(%vf) : (i64) -> (i64, i64)
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %t = func.call @tex_new(%vk, %h, %fmt, %w, %hh, %target, %errp) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %nt, ^fail, ^made
  ^fail:
    %err = llvm.load %errp : !llvm.ptr -> i64
    return %err : i64
  ^made:
    layout.store %bpp, %t, @vkr_tex::@bpp : i64, !llvm.ptr
    return %c0 : i64
  }

  // Stages a w x h mask (bpp bytes per texel, rows stride bytes apart at
  // px) for (x, y) of texture h in the frame arena; the frame copies it
  // before its draws.  0, -ENOSPC (the staging region is full: the GPU
  // renderer resets its atlases and builds the frame again), -EINVAL (no
  // such texture) or -ENOMEM.
  func.func @vkr_atlas_write(%vk: !llvm.ptr, %h: i64, %x: i64, %y: i64, %w: i64, %hh: i64, %stride: i64, %px: !llvm.ptr, %bpp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c15 = arith.constant 15 : i64
    %n16 = arith.constant -16 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @tex(%vk, %h) : (!llvm.ptr, i64) -> !llvm.ptr
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %nt, ^out(%einval : i64), ^room
  ^room:
    %row = arith.muli %w, %bpp : i64
    %bytes = arith.muli %row, %hh : i64
    %st = layout.load %vk, @vkr::@stage : !llvm.ptr -> i64
    %st15 = arith.addi %st, %c15 : i64
    %off = arith.andi %st15, %n16 : i64
    %end = arith.addi %off, %bytes : i64
    %lim = layout.constant @VKR_STAGE
    %full = arith.cmpi ugt, %end, %lim : i64
    cf.cond_br %full, ^out(%enospc : i64), ^slot
  ^slot:
    %n = layout.load %vk, @vkr::@ncopies : !llvm.ptr -> i64
    %cap = layout.load %vk, @vkr::@copies_cap : !llvm.ptr -> i64
    %csz = layout.size @vkr_copy
    %grow = arith.cmpi uge, %n, %cap : i64
    cf.cond_br %grow, ^grow, ^put
  ^grow:
    %dbl = arith.muli %cap, %c2 : i64
    %ncap = arith.maxui %dbl, %c16 : i64
    %nb = arith.muli %ncap, %csz : i64
    %nl = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nl, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enomem : i64), ^move
  ^move:
    %ol = layout.load %vk, @vkr::@copies : !llvm.ptr -> !llvm.ptr
    %ob = arith.muli %n, %csz : i64
    %d = llvm.call @memcpy(%nl, %ol, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%ol) : (!llvm.ptr) -> ()
    layout.store %nl, %vk, @vkr::@copies : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %vk, @vkr::@copies_cap : i64, !llvm.ptr
    cf.br ^put
  ^put:
    %a = layout.addr %vk, @vkr::@arena : !llvm.ptr
    %map = layout.load %a, @vkr_buf::@map : !llvm.ptr -> !llvm.ptr
    scf.for %k = %c0 to %hh step %c1 : i64 {
      %so = arith.muli %k, %stride : i64
      %src = llvm.getelementptr %px[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ko = arith.muli %k, %row : i64
      %doff = arith.addi %off, %ko : i64
      %dst = llvm.getelementptr %map[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dd = llvm.call @memcpy(%dst, %src, %row) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %cl = layout.load %vk, @vkr::@copies : !llvm.ptr -> !llvm.ptr
    %co = arith.muli %n, %csz : i64
    %c = llvm.getelementptr %cl[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %img = layout.load %t, @vkr_tex::@image : !llvm.ptr -> i64
    layout.store %img, %c, @vkr_copy::@img : i64, !llvm.ptr
    layout.store %off, %c, @vkr_copy::@off : i64, !llvm.ptr
    layout.store %w, %c, @vkr_copy::@row : i64, !llvm.ptr
    layout.store %x, %c, @vkr_copy::@x : i64, !llvm.ptr
    layout.store %y, %c, @vkr_copy::@y : i64, !llvm.ptr
    layout.store %w, %c, @vkr_copy::@w : i64, !llvm.ptr
    layout.store %hh, %c, @vkr_copy::@h : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %vk, @vkr::@ncopies : i64, !llvm.ptr
    layout.store %end, %vk, @vkr::@stage : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Forgets the staged masks (a dropped frame).
  func.func @vkr_stage_reset(%vk: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %vk, @vkr::@ncopies : i64, !llvm.ptr
    layout.store %c0, %vk, @vkr::@stage : i64, !llvm.ptr
    return
  }

  //===-- render targets ----------------------------------------------------===//

  // The target record of surface s, or null.
  func.func private @surf(%vk: !llvm.ptr, %s: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %id = llvm.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    %m = layout.addr %vk, @vkr::@surfs : !llvm.ptr
    %r = llvm.call @xa_load(%m, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    return %r : !llvm.ptr
  }

  // A w x h surface for this renderer (header): its scanout buffer in
  // exported host-visible memory (a blob surface) and its image.  0 or
  // -errno.
  func.func @vkr_surface_new(%vk: !llvm.ptr, %w: i64, %h: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %stride = arith.muli %w, %c4 : i64
    %size = arith.muli %stride, %h : i64
    // TRANSFER_SRC | TRANSFER_DST.
    %bo = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %lnk33 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %rb = llvm.call @vnl_host_buffer(%lnk33, %size, %c3, %bo) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %okb = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %okb, ^img, ^out(%rb : i64)
  ^img:
    %buf = llvm.load %bo : !llvm.ptr -> i64
    %bo1 = llvm.getelementptr %bo[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %bo2 = llvm.getelementptr %bo[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %bmem = llvm.load %bo1 : !llvm.ptr -> i64
    %asz = llvm.load %bo2 : !llvm.ptr -> i64
    // B8G8R8A8_SRGB; COLOR_ATTACHMENT | TRANSFER_SRC | TRANSFER_DST.
    %srgb = arith.constant 50 : i64
    %usage = arith.constant 19 : i64
    %io = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %ri = func.call @image(%vk, %c0, %srgb, %w, %h, %usage, %io) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %oki = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %oki, ^blob, ^no_buf(%ri : i64)
  ^blob:
    %img = llvm.load %io : !llvm.ptr -> i64
    %io1 = llvm.getelementptr %io[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %io2 = llvm.getelementptr %io[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %imem = llvm.load %io1 : !llvm.ptr -> i64
    %view = llvm.load %io2 : !llvm.ptr -> i64
    %lnk34 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %ctx = layout.load %lnk34, @vn_link::@ctx : !llvm.ptr -> i64
    %rs = llvm.call @gpu_surface_create_blob(%w, %h, %stride, %asz, %ctx, %bmem, %out) : (i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %oks = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %oks, ^rec, ^no_img(%rs : i64)
  ^rec:
    %ssz = layout.size @vkr_surf
    %t = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %nt, ^no_img(%enomem : i64), ^put
  ^put:
    %fresh = layout.constant @VKR_FRESH
    layout.store %buf, %t, @vkr_surf::@buf : i64, !llvm.ptr
    layout.store %bmem, %t, @vkr_surf::@bmem : i64, !llvm.ptr
    layout.store %img, %t, @vkr_surf::@image : i64, !llvm.ptr
    layout.store %imem, %t, @vkr_surf::@imem : i64, !llvm.ptr
    layout.store %view, %t, @vkr_surf::@view : i64, !llvm.ptr
    layout.store %w, %t, @vkr_surf::@w : i64, !llvm.ptr
    layout.store %h, %t, @vkr_surf::@h : i64, !llvm.ptr
    layout.store %fresh, %t, @vkr_surf::@state : i64, !llvm.ptr
    %s = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %id = llvm.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    %m = layout.addr %vk, @vkr::@surfs : !llvm.ptr
    %pr = llvm.call @xa_store(%m, %id, %t) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %pr, %c0 : i64
    cf.cond_br %pok, ^out(%c0 : i64), ^no_rec(%t : !llvm.ptr)
  ^no_rec(%tf: !llvm.ptr):
    // The blob surface stays the caller's to destroy only on success.
    llvm.call @free(%tf) : (!llvm.ptr) -> ()
    %sx = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %dx = llvm.call @gpu_surface_destroy(%sx) : (!llvm.ptr) -> i64
    cf.br ^no_img(%enomem : i64)
  ^no_img(%ei: i64):
    func.call @drop_image(%vk, %img, %imem, %view) : (!llvm.ptr, i64, i64, i64) -> ()
    cf.br ^no_buf(%ei : i64)
  ^no_buf(%eb: i64):
    %lnk35 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk35) : (!llvm.ptr) -> !llvm.ptr
    %dev = func.call @dev(%vk) : (!llvm.ptr) -> i64
    llvm.call @vn_destroy_buffer(%e, %dev, %buf) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_free_memory(%e, %dev, %bmem) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^out(%eb : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Destroys surface s's image, buffer and memory (the surface's last
  // frame retired; the blob itself goes with gpu_surface_destroy).
  func.func @vkr_surface_forget(%vk: !llvm.ptr, %s: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @surf(%vk, %s) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %z : !llvm.ptr
    scf.if %has {
      %img = layout.load %t, @vkr_surf::@image : !llvm.ptr -> i64
      %imem = layout.load %t, @vkr_surf::@imem : !llvm.ptr -> i64
      %view = layout.load %t, @vkr_surf::@view : !llvm.ptr -> i64
      func.call @drop_image(%vk, %img, %imem, %view) : (!llvm.ptr, i64, i64, i64) -> ()
      %lnk36 = layout.addr %vk, @vkr::@link : !llvm.ptr
      %e = llvm.call @vnl_enc(%lnk36) : (!llvm.ptr) -> !llvm.ptr
      %dev = func.call @dev(%vk) : (!llvm.ptr) -> i64
      %buf = layout.load %t, @vkr_surf::@buf : !llvm.ptr -> i64
      %bmem = layout.load %t, @vkr_surf::@bmem : !llvm.ptr -> i64
      llvm.call @vn_destroy_buffer(%e, %dev, %buf) : (!llvm.ptr, i64, i64) -> ()
      llvm.call @vn_free_memory(%e, %dev, %bmem) : (!llvm.ptr, i64, i64) -> ()
      %id = llvm.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
      %m = layout.addr %vk, @vkr::@surfs : !llvm.ptr
      %d = llvm.call @xa_erase(%m, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @free(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  // A CPU frame's w x h rectangle at (x, y): from s's pixels into its
  // mapped buffer (what the scanout shows); the image is refreshed from
  // the buffer before its next use.
  func.func @vkr_upload(%vk: !llvm.ptr, %s: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %px = llvm.call @gpu_surface_pixels(%s) : (!llvm.ptr) -> !llvm.ptr
    %map = llvm.call @gpu_surface_map(%s) : (!llvm.ptr) -> !llvm.ptr
    %stride = llvm.call @gpu_surface_stride(%s) : (!llvm.ptr) -> i64
    %x4 = arith.muli %x, %c4 : i64
    %row = arith.muli %w, %c4 : i64
    %ye = arith.addi %y, %h : i64
    scf.for %r = %y to %ye step %c1 : i64 {
      %ro = arith.muli %r, %stride : i64
      %o = arith.addi %ro, %x4 : i64
      %src = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dst = llvm.getelementptr %map[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.call @memcpy(%dst, %src, %row) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    // The buffer is mapped write-combining: drained before the caller's
    // flush lets the host (and the scanout) read it.
    io.device_fence store_store write_combining
    %t = func.call @surf(%vk, %s) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %z : !llvm.ptr
    scf.if %has {
      %st = layout.load %t, @vkr_surf::@state : !llvm.ptr -> i64
      %ready = layout.constant @VKR_READY
      %stale = layout.constant @VKR_STALE
      %isr = arith.cmpi eq, %st, %ready : i64
      %ns = arith.select %isr, %stale, %st : i64
      layout.store %ns, %t, @vkr_surf::@state : i64, !llvm.ptr
    }
    return %c0 : i64
  }

  // Surface s's buffer (complete: frames are waited for) into its pixels.
  func.func @vkr_readback(%vk: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %px = llvm.call @gpu_surface_pixels(%s) : (!llvm.ptr) -> !llvm.ptr
    %map = llvm.call @gpu_surface_map(%s) : (!llvm.ptr) -> !llvm.ptr
    %stride = llvm.call @gpu_surface_stride(%s) : (!llvm.ptr) -> i64
    %h = llvm.call @gpu_surface_height(%s) : (!llvm.ptr) -> i64
    %n = arith.muli %stride, %h : i64
    %d = llvm.call @memcpy(%px, %map, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %c0 : i64
  }

  //===-- frames ----------------------------------------------------------===//

  // The descriptor set texture view (a draw of pipeline pipe with
  // sampler, the GPU renderer's handles 12 linear / 13 nearest) samples:
  // made on first use; the ycbcr pipeline's set holds the planes view,
  // view + 1, view + 2 (luma nearest, chroma bilinear), the others'
  // bindings all hold the one texture.  0 or -errno.
  func.func private @tex_set(%vk: !llvm.ptr, %view: i64, %pipe: i64, %sampler: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @tex(%vk, %view) : (!llvm.ptr, i64) -> !llvm.ptr
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %nt, ^out(%einval : i64), ^has
  ^has:
    %set0 = layout.load %t, @vkr_tex::@set : !llvm.ptr -> i64
    %made = arith.cmpi ne, %set0, %c0 : i64
    cf.cond_br %made, ^out(%c0 : i64), ^room
  ^room:
    %n = layout.load %vk, @vkr::@sets : !llvm.ptr -> i64
    %cap = layout.constant @VKR_SETS
    %full = arith.cmpi uge, %n, %cap : i64
    cf.cond_br %full, ^out(%enospc : i64), ^planes
  ^planes:
    %isyc = arith.cmpi eq, %pipe, %c7 : i64
    %v1 = arith.addi %view, %c1 : i64
    %v2 = arith.addi %view, %c2 : i64
    %k1 = arith.select %isyc, %v1, %view : i64
    %k2 = arith.select %isyc, %v2, %view : i64
    %t1 = func.call @tex(%vk, %k1) : (!llvm.ptr, i64) -> !llvm.ptr
    %t2 = func.call @tex(%vk, %k2) : (!llvm.ptr, i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %t1, %z : !llvm.ptr
    %n2 = llvm.icmp "eq" %t2, %z : !llvm.ptr
    %miss = arith.ori %n1, %n2 : i1
    cf.cond_br %miss, ^out(%einval : i64), ^make
  ^make:
    %lnk37 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk37) : (!llvm.ptr) -> !llvm.ptr
    %dev = func.call @dev(%vk) : (!llvm.ptr) -> i64
    %pool = layout.load %vk, @vkr::@pool : !llvm.ptr -> i64
    %dsl = layout.load %vk, @vkr::@dsl_tex : !llvm.ptr -> i64
    %lin = layout.load %vk, @vkr::@samp_lin : !llvm.ptr -> i64
    %near = layout.load %vk, @vkr::@samp_near : !llvm.ptr -> i64
    %lnk38 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %set = llvm.call @vnl_oid(%lnk38) : (!llvm.ptr) -> i64
    llvm.call @vn_allocate_set(%e, %dev, %pool, %dsl, %set) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %isnear = arith.cmpi eq, %sampler, %c13 : i64
    %s0 = arith.select %isnear, %near, %lin : i64
    %s0y = arith.select %isyc, %near, %s0 : i64
    %s12 = arith.select %isyc, %lin, %s0 : i64
    %w0 = layout.load %t, @vkr_tex::@view : !llvm.ptr -> i64
    %w1 = layout.load %t1, @vkr_tex::@view : !llvm.ptr -> i64
    %w2 = layout.load %t2, @vkr_tex::@view : !llvm.ptr -> i64
    llvm.call @vn_write_image(%e, %dev, %set, %c0, %s0y, %w0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    llvm.call @vn_write_image(%e, %dev, %set, %c1, %s12, %w1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    llvm.call @vn_write_image(%e, %dev, %set, %c2, %s12, %w2) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    layout.store %set, %t, @vkr_tex::@set : i64, !llvm.ptr
    %n1s = arith.addi %n, %c1 : i64
    layout.store %n1s, %vk, @vkr::@sets : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Before a frame uses target t's image: its first layout transition
  // (VKR_FRESH) and a refresh from its buffer (VKR_FRESH, VKR_STALE).
  func.func private @prep(%vk: !llvm.ptr, %cmd: i64, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %st = layout.load %t, @vkr_surf::@state : !llvm.ptr -> i64
    %fresh = layout.constant @VKR_FRESH
    %ready = layout.constant @VKR_READY
    %img = layout.load %t, @vkr_surf::@image : !llvm.ptr -> i64
    %isf = arith.cmpi eq, %st, %fresh : i64
    scf.if %isf {
      func.call @init_layout(%vk, %cmd, %img) : (!llvm.ptr, i64, i64) -> ()
    }
    %old = arith.cmpi ne, %st, %ready : i64
    scf.if %old {
      %lnk39 = layout.addr %vk, @vkr::@link : !llvm.ptr
      %e = llvm.call @vnl_enc(%lnk39) : (!llvm.ptr) -> !llvm.ptr
      %buf = layout.load %t, @vkr_surf::@buf : !llvm.ptr -> i64
      %w = layout.load %t, @vkr_surf::@w : !llvm.ptr -> i64
      %h = layout.load %t, @vkr_surf::@h : !llvm.ptr -> i64
      llvm.call @vn_cmd_buffer_to_image(%e, %cmd, %buf, %img, %c0, %w, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    }
    return
  }

  // Copies the n {x, y, w, h} rectangles at rects from t's image into its
  // buffer.
  func.func private @copy_out(%vk: !llvm.ptr, %cmd: i64, %t: !llvm.ptr, %rects: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %lnk40 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk40) : (!llvm.ptr) -> !llvm.ptr
    %img = layout.load %t, @vkr_surf::@image : !llvm.ptr -> i64
    %buf = layout.load %t, @vkr_surf::@buf : !llvm.ptr -> i64
    %W = layout.load %t, @vkr_surf::@w : !llvm.ptr -> i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %x, %y, %w, %h = func.call @rect_at(%rects, %k) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
      %ry = arith.muli %y, %W : i64
      %t0 = arith.addi %ry, %x : i64
      %off = arith.muli %t0, %c4 : i64
      llvm.call @vn_cmd_image_to_buffer(%e, %cmd, %img, %buf, %off, %W, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    }
    return
  }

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

  // Push constants of a pass whose texel (0, 0) is scene point (x0, y0)
  // and whose viewport is w x h: (2 / w, 2 / h, -1 - 2 x0 / w, -1 - 2 y0 /
  // h), pixel to clip space.
  func.func private @push_xf(%vk: !llvm.ptr, %cmd: i64, %x0: i64, %y0: i64, %w: i64, %h: i64) {
    %c4 = arith.constant 4 : i64
    %two = arith.constant 2.0 : f32
    %mone = arith.constant -1.0 : f32
    %lnk41 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk41) : (!llvm.ptr) -> !llvm.ptr
    %lay = layout.load %vk, @vkr::@layout : !llvm.ptr -> i64
    %fw = arith.sitofp %w : i64 to f32
    %fh = arith.sitofp %h : i64 to f32
    %fx = arith.sitofp %x0 : i64 to f32
    %fy = arith.sitofp %y0 : i64 to f32
    %sx = arith.divf %two, %fw : f32
    %sy = arith.divf %two, %fh : f32
    %ox0 = arith.mulf %fx, %sx : f32
    %oy0 = arith.mulf %fy, %sy : f32
    %ox = arith.subf %mone, %ox0 : f32
    %oy = arith.subf %mone, %oy0 : f32
    %pc = llvm.alloca %c4 x i32 : (i64) -> !llvm.ptr
    %pc1 = llvm.getelementptr %pc[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %pc2 = llvm.getelementptr %pc[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %pc3 = llvm.getelementptr %pc[3] : (!llvm.ptr) -> !llvm.ptr, i32
    llvm.store %sx, %pc : f32, !llvm.ptr
    llvm.store %sy, %pc1 : f32, !llvm.ptr
    llvm.store %ox, %pc2 : f32, !llvm.ptr
    llvm.store %oy, %pc3 : f32, !llvm.ptr
    llvm.call @vn_cmd_push(%e, %cmd, %lay, %pc, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
    %fbw = arith.bitcast %fw : f32 to i32
    %fbh = arith.bitcast %fh : f32 to i32
    %bw = arith.extui %fbw : i32 to i64
    %bh = arith.extui %fbh : i32 to i64
    llvm.call @vn_cmd_viewport(%e, %cmd, %bw, %bh) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  // Records the draws of render pass op (its span of the sorted draws at
  // draws: spans[2 op] on, spans[2 op + 1] of them), each scissored to its
  // clip box within [bx0, bx1) x [by0, by1) (scene coordinates; the
  // pass's texel (0, 0) is (ox, oy)), the scissor set only when it
  // changes; st = {last
  // pipeline, texture view, clip entry, segment set bound} (-1: none yet)
  // carries the bindings from draw to draw: pipeline, clip entry and
  // texture set are bound only when they change, and the path pipelines
  // (8, 9) find the segment texture's set (view 18) as set 2.  Returns the
  // draw calls.
  func.func private @play(%vk: !llvm.ptr, %cmd: i64, %draws: !llvm.ptr, %spans: !llvm.ptr, %op: i64, %ox: i64, %oy: i64, %bx0: i64, %by0: i64, %bx1: i64, %by1: i64, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c18 = arith.constant 18 : i64
    %lnk42 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk42) : (!llvm.ptr) -> !llvm.ptr
    %lay = layout.load %vk, @vkr::@layout : !llvm.ptr -> i64
    %uset = layout.load %vk, @vkr::@ubo_set : !llvm.ptr -> i64
    %cstr = layout.constant @VKR_CLIP_STRIDE
    %dsz = layout.size @gpur_draw
    %stv = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %stk = llvm.getelementptr %st[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %sts = llvm.getelementptr %st[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = arith.muli %op, %c2 : i64
    %spf = llvm.getelementptr %spans[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %spn = llvm.getelementptr %spf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %d0 = llvm.load %spf : !llvm.ptr -> i64
    %dn = llvm.load %spn : !llvm.ptr -> i64
    %d1 = arith.addi %d0, %dn : i64
    // The last scissor set (x = min: none yet).
    %c4 = arith.constant 4 : i64
    %nos = arith.constant -9223372036854775808 : i64
    %sc = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %nos, %sc : i64, !llvm.ptr
    %sc1 = llvm.getelementptr %sc[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sc2 = llvm.getelementptr %sc[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %sc3 = llvm.getelementptr %sc[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %calls = scf.for %j = %d0 to %d1 step %c1 iter_args(%a0 = %c0) -> (i64) : i64 {
      %o = arith.muli %j, %dsz : i64
      %d = llvm.getelementptr %draws[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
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
      %a = scf.if %vis -> (i64) {
        %pipe = layout.load %d, @gpur_draw::@pipe : !llvm.ptr -> i64
        %view = layout.load %d, @gpur_draw::@view : !llvm.ptr -> i64
        %kc = layout.load %d, @gpur_draw::@clip : !llvm.ptr -> i64
        %lp = llvm.load %st : !llvm.ptr -> i64
        %lv = llvm.load %stv : !llvm.ptr -> i64
        %lk = llvm.load %stk : !llvm.ptr -> i64
        %newp = arith.cmpi ne, %pipe, %lp : i64
        scf.if %newp {
          %ph = layout.load %vk, @vkr::@pipe[%pipe] : !llvm.ptr -> i64
          llvm.call @vn_cmd_bind_pipeline(%e, %cmd, %ph) : (!llvm.ptr, i64, i64) -> ()
          llvm.store %pipe, %st : i64, !llvm.ptr
        }
        %newk = arith.cmpi ne, %kc, %lk : i64
        scf.if %newk {
          %doff = arith.muli %kc, %cstr : i64
          llvm.call @vn_cmd_bind_ubo(%e, %cmd, %lay, %uset, %doff) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          llvm.store %kc, %stk : i64, !llvm.ptr
        }
        %hasv = arith.cmpi ne, %view, %c0 : i64
        %newv = arith.cmpi ne, %view, %lv : i64
        %setv = arith.andi %hasv, %newv : i1
        scf.if %setv {
          %tx = func.call @tex(%vk, %view) : (!llvm.ptr, i64) -> !llvm.ptr
          %set = layout.load %tx, @vkr_tex::@set : !llvm.ptr -> i64
          llvm.call @vn_cmd_bind_tex(%e, %cmd, %lay, %c1, %set) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          llvm.store %view, %stv : i64, !llvm.ptr
        }
        %isp8 = arith.cmpi eq, %pipe, %c8 : i64
        %isp9 = arith.cmpi eq, %pipe, %c9 : i64
        %isp = arith.ori %isp8, %isp9 : i1
        %sb = llvm.load %sts : !llvm.ptr -> i64
        %nosegs = arith.cmpi slt, %sb, %c0 : i64
        %bindsegs = arith.andi %isp, %nosegs : i1
        scf.if %bindsegs {
          %tsg = func.call @tex(%vk, %c18) : (!llvm.ptr, i64) -> !llvm.ptr
          %sset = layout.load %tsg, @vkr_tex::@set : !llvm.ptr -> i64
          llvm.call @vn_cmd_bind_tex(%e, %cmd, %lay, %c2, %sset) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          llvm.store %c1, %sts : i64, !llvm.ptr
        }
        %t0 = arith.subi %s0, %ox : i64
        %t1 = arith.subi %s1, %oy : i64
        %sw = arith.subi %s2, %s0 : i64
        %sh = arith.subi %s3, %s1 : i64
        %l0 = llvm.load %sc : !llvm.ptr -> i64
        %l1 = llvm.load %sc1 : !llvm.ptr -> i64
        %l2 = llvm.load %sc2 : !llvm.ptr -> i64
        %l3 = llvm.load %sc3 : !llvm.ptr -> i64
        %sn0 = arith.cmpi ne, %t0, %l0 : i64
        %sn1 = arith.cmpi ne, %t1, %l1 : i64
        %sn2 = arith.cmpi ne, %sw, %l2 : i64
        %sn3 = arith.cmpi ne, %sh, %l3 : i64
        %n01 = arith.ori %sn0, %sn1 : i1
        %n23 = arith.ori %sn2, %sn3 : i1
        %newsc = arith.ori %n01, %n23 : i1
        scf.if %newsc {
          llvm.call @vn_cmd_scissor(%e, %cmd, %t0, %t1, %sw, %sh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          llvm.store %t0, %sc : i64, !llvm.ptr
          llvm.store %t1, %sc1 : i64, !llvm.ptr
          llvm.store %sw, %sc2 : i64, !llvm.ptr
          llvm.store %sh, %sc3 : i64, !llvm.ptr
        }
        %first = layout.load %d, @gpur_draw::@first : !llvm.ptr -> i64
        %count = layout.load %d, @gpur_draw::@count : !llvm.ptr -> i64
        llvm.call @vn_cmd_draw(%e, %cmd, %count, %first) : (!llvm.ptr, i64, i64, i64) -> ()
        llvm.call @vnl_spill(%lnk42) : (!llvm.ptr) -> ()
        %a1 = arith.addi %a0, %c1 : i64
        scf.yield %a1 : i64
      } else {
        scf.yield %a0 : i64
      }
      scf.yield %a : i64
    }
    return %calls : i64
  }

  // One frame (header): the GPU renderer's nv vertices, nd draws
  // (@gpur_draw, sorted by pass: pass k's are spans[2 k] on, spans[2 k +
  // 1] of them), nc clip entries (GPUR_CLIP_ENTRY words each, one
  // binary32 per i64) and render passes (@gpur_op at ops; pass 0 is the
  // target, the norder at order are the effect groups' layer and blur
  // passes in execution order, each rendering into the texture whose
  // view handle is its @surf, each scissored to its box @sx0 .. @sy1)
  // into surface ts, with the ns stale rectangles at srects first copied
  // from front fs (null: none); the passes in order, then the target's
  // draws replayed per damage rectangle at rects (ts null: no target, the
  // passes alone: a scene surface's buffer); submitted with fence on the
  // queue's ring and waited for.  *calls = draw calls.  0 or -errno.
  func.func @vkr_frame(%vk: !llvm.ptr, %ts: !llvm.ptr, %fs: !llvm.ptr, %srects: !llvm.ptr, %ns: i64, %rects: !llvm.ptr, %n: i64, %verts: !llvm.ptr, %nv: i64, %draws: !llvm.ptr, %nd: i64, %spans: !llvm.ptr, %clips: !llvm.ptr, %nc: i64, %ops: !llvm.ptr, %order: !llvm.ptr, %norder: i64, %fence: i64, %calls: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c18 = arith.constant 18 : i64
    %m1 = arith.constant -1 : i64
    %e2big = arith.constant -7 : i64
    %einval = arith.constant -22 : i64
    %enotsup = arith.constant -95 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hasts = llvm.icmp "ne" %ts, %z : !llvm.ptr
    %t = scf.if %hasts -> (!llvm.ptr) {
      %x = func.call @surf(%vk, %ts) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %nt0 = llvm.icmp "eq" %t, %z : !llvm.ptr
    %nt = arith.andi %hasts, %nt0 : i1
    %hasfs = llvm.icmp "ne" %fs, %z : !llvm.ptr
    %f = scf.if %hasfs -> (!llvm.ptr) {
      %x = func.call @surf(%vk, %fs) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %nf = llvm.icmp "eq" %f, %z : !llvm.ptr
    %fmiss = arith.andi %hasfs, %nf : i1
    %miss = arith.ori %nt, %fmiss : i1
    cf.cond_br %miss, ^out(%einval : i64), ^size
  ^size:
    %vsz = layout.size @gpur_vertex
    %vbytes = arith.muli %nv, %vsz : i64
    %vcap = layout.constant @VKR_VERT_CAP
    %kmax = layout.constant @VKR_CLIP_MAX
    %vbig = arith.cmpi ugt, %vbytes, %vcap : i64
    %kbig = arith.cmpi ugt, %nc, %kmax : i64
    %big = arith.ori %vbig, %kbig : i1
    cf.cond_br %big, ^out(%e2big : i64), ^sets
  ^sets:
    // Every pipeline and texture the draws need exists (the subpixel
    // pipeline needs dualSrcBlend), every texture has its set, and the
    // path pipelines' segment texture its own.
    %dsz = layout.size @gpur_draw
    %se = scf.for %j = %c0 to %nd step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %fine = arith.cmpi eq, %acc, %c0 : i64
      %r = scf.if %fine -> (i64) {
        %o = arith.muli %j, %dsz : i64
        %d = llvm.getelementptr %draws[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pipe = layout.load %d, @gpur_draw::@pipe : !llvm.ptr -> i64
        %ph = layout.load %vk, @vkr::@pipe[%pipe] : !llvm.ptr -> i64
        %nop = arith.cmpi eq, %ph, %c0 : i64
        %view = layout.load %d, @gpur_draw::@view : !llvm.ptr -> i64
        %samp = layout.load %d, @gpur_draw::@sampler : !llvm.ptr -> i64
        %hasv = arith.cmpi ne, %view, %c0 : i64
        %rs = scf.if %hasv -> (i64) {
          %x = func.call @tex_set(%vk, %view, %pipe, %samp) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %isp8 = arith.cmpi eq, %pipe, %c8 : i64
        %isp9 = arith.cmpi eq, %pipe, %c9 : i64
        %isp = arith.ori %isp8, %isp9 : i1
        %rsg = scf.if %isp -> (i64) {
          %x = func.call @tex_set(%vk, %c18, %c0, %c13) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %rs2 = llvm.call @vnl_first(%rs, %rsg) : (i64, i64) -> i64
        %rr = arith.select %nop, %enotsup, %rs2 : i64
        scf.yield %rr : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %r : i64
    }
    // Every pass's attachment exists.
    %osz = layout.size @gpur_op
    %pe = scf.for %k = %c0 to %norder step %c1 iter_args(%acc = %se) -> (i64) : i64 {
      %kp = llvm.getelementptr %order[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %opi = llvm.load %kp : !llvm.ptr -> i64
      %oo = arith.muli %opi, %osz : i64
      %op = llvm.getelementptr %ops[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sv = layout.load %op, @gpur_op::@surf : !llvm.ptr -> i64
      %tx = func.call @tex(%vk, %sv) : (!llvm.ptr, i64) -> !llvm.ptr
      %nx = llvm.icmp "eq" %tx, %z : !llvm.ptr
      %ex = arith.select %nx, %einval, %c0 : i64
      %r = llvm.call @vnl_first(%acc, %ex) : (i64, i64) -> i64
      scf.yield %r : i64
    }
    %seok = arith.cmpi eq, %pe, %c0 : i64
    cf.cond_br %seok, ^arena, ^out(%pe : i64)
  ^arena:
    %a = layout.addr %vk, @vkr::@arena : !llvm.ptr
    %abuf = layout.load %a, @vkr_buf::@buf : !llvm.ptr -> i64
    %map = layout.load %a, @vkr_buf::@map : !llvm.ptr -> !llvm.ptr
    %voff = layout.constant @VKR_VERTS
    %vdst = llvm.getelementptr %map[%voff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dv = llvm.call @memcpy(%vdst, %verts, %vbytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Clip entries as binary32 words, one uniform slot each.
    %coff = layout.constant @VKR_CLIPS
    %cstr = layout.constant @VKR_CLIP_STRIDE
    %words = layout.constant @GPUR_CLIP_ENTRY
    scf.for %k = %c0 to %nc step %c1 : i64 {
      %ko = arith.muli %k, %cstr : i64
      %kb = arith.addi %coff, %ko : i64
      %slot = llvm.getelementptr %map[%kb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %src0 = arith.muli %k, %words : i64
      scf.for %i = %c0 to %words step %c1 : i64 {
        %si = arith.addi %src0, %i : i64
        %sp = llvm.getelementptr %clips[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %sp : !llvm.ptr -> i64
        %v32 = arith.trunci %v : i64 to i32
        %dp = llvm.getelementptr %slot[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v32, %dp : i32, !llvm.ptr
      }
    }
    %lnk43 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk43) : (!llvm.ptr) -> !llvm.ptr
    %cmd = layout.load %vk, @vkr::@cmd : !llvm.ptr -> i64
    llvm.call @vn_begin_commands(%e, %cmd) : (!llvm.ptr, i64) -> ()
    func.call @full_barrier(%vk, %cmd) : (!llvm.ptr, i64) -> ()
    // Transfers: images brought up to date, copy-forward, staged masks
    // and path segments.
    scf.if %hasts {
      func.call @prep(%vk, %cmd, %t) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    }
    scf.if %hasfs {
      func.call @prep(%vk, %cmd, %f) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    }
    func.call @full_barrier(%vk, %cmd) : (!llvm.ptr, i64) -> ()
    scf.if %hasfs {
      %timg = layout.load %t, @vkr_surf::@image : !llvm.ptr -> i64
      %fimg = layout.load %f, @vkr_surf::@image : !llvm.ptr -> i64
      scf.for %k = %c0 to %ns step %c1 : i64 {
        %x, %y, %w, %h = func.call @rect_at(%srects, %k) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        llvm.call @vn_cmd_copy_image(%e, %cmd, %fimg, %timg, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
    }
    %ncp = layout.load %vk, @vkr::@ncopies : !llvm.ptr -> i64
    %cl = layout.load %vk, @vkr::@copies : !llvm.ptr -> !llvm.ptr
    %csz = layout.size @vkr_copy
    scf.for %k = %c0 to %ncp step %c1 : i64 {
      %co = arith.muli %k, %csz : i64
      %c = llvm.getelementptr %cl[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %img = layout.load %c, @vkr_copy::@img : !llvm.ptr -> i64
      %off = layout.load %c, @vkr_copy::@off : !llvm.ptr -> i64
      %row = layout.load %c, @vkr_copy::@row : !llvm.ptr -> i64
      %x = layout.load %c, @vkr_copy::@x : !llvm.ptr -> i64
      %y = layout.load %c, @vkr_copy::@y : !llvm.ptr -> i64
      %w = layout.load %c, @vkr_copy::@w : !llvm.ptr -> i64
      %h = layout.load %c, @vkr_copy::@h : !llvm.ptr -> i64
      llvm.call @vn_cmd_buffer_to_image(%e, %cmd, %abuf, %img, %off, %row, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    }
    func.call @full_barrier(%vk, %cmd) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_cmd_bind_vertices(%e, %cmd, %abuf, %voff) : (!llvm.ptr, i64, i64, i64) -> ()
    %st = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %stv = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %stk = llvm.getelementptr %st[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %sts = llvm.getelementptr %st[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %m1, %st : i64, !llvm.ptr
    llvm.store %m1, %stv : i64, !llvm.ptr
    llvm.store %m1, %stk : i64, !llvm.ptr
    llvm.store %m1, %sts : i64, !llvm.ptr
    // Effect groups' render passes, innermost first: each into its
    // texture (cleared first when the pass says so), then a barrier, so
    // a later pass samples what an earlier one rendered.
    %lcalls = scf.for %k = %c0 to %norder step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %kp = llvm.getelementptr %order[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %opi = llvm.load %kp : !llvm.ptr -> i64
      %oo = arith.muli %opi, %osz : i64
      %op = llvm.getelementptr %ops[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sv = layout.load %op, @gpur_op::@surf : !llvm.ptr -> i64
      %tw = layout.load %op, @gpur_op::@tw : !llvm.ptr -> i64
      %th = layout.load %op, @gpur_op::@th : !llvm.ptr -> i64
      %ox = layout.load %op, @gpur_op::@x0 : !llvm.ptr -> i64
      %oy = layout.load %op, @gpur_op::@y0 : !llvm.ptr -> i64
      %clr = layout.load %op, @gpur_op::@clear : !llvm.ptr -> i64
      %tx = func.call @tex(%vk, %sv) : (!llvm.ptr, i64) -> !llvm.ptr
      %sview = layout.load %tx, @vkr_tex::@view : !llvm.ptr -> i64
      %aview = layout.load %tx, @vkr_tex::@aview : !llvm.ptr -> i64
      %hasav = arith.cmpi ne, %aview, %c0 : i64
      %lview = arith.select %hasav, %aview, %sview : i64
      %isclr = arith.cmpi ne, %clr, %c0 : i64
      %load = arith.select %isclr, %c1, %c0 : i64
      llvm.call @vn_cmd_begin_rendering(%e, %cmd, %tw, %th, %lview, %load) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      func.call @push_xf(%vk, %cmd, %ox, %oy, %tw, %th) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %sx0 = layout.load %op, @gpur_op::@sx0 : !llvm.ptr -> i64
      %sy0 = layout.load %op, @gpur_op::@sy0 : !llvm.ptr -> i64
      %sx1 = layout.load %op, @gpur_op::@sx1 : !llvm.ptr -> i64
      %sy1 = layout.load %op, @gpur_op::@sy1 : !llvm.ptr -> i64
      %nc2 = func.call @play(%vk, %cmd, %draws, %spans, %opi, %ox, %oy, %sx0, %sy0, %sx1, %sy1, %st) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      llvm.call @vn_cmd_end_rendering(%e, %cmd) : (!llvm.ptr, i64) -> ()
      func.call @full_barrier(%vk, %cmd) : (!llvm.ptr, i64) -> ()
      %acc1 = arith.addi %acc, %nc2 : i64
      scf.yield %acc1 : i64
    }
    // The target: every draw of pass 0 once per damage rectangle,
    // scissored to the rectangle and its clip box; then the frame's region
    // into the scanout buffer.  A frame without a target (ts null) ends
    // with its passes.
    %ncalls = scf.if %hasts -> (i64) {
      %W = layout.load %t, @vkr_surf::@w : !llvm.ptr -> i64
      %H = layout.load %t, @vkr_surf::@h : !llvm.ptr -> i64
      %tview = layout.load %t, @vkr_surf::@view : !llvm.ptr -> i64
      llvm.call @vn_cmd_begin_rendering(%e, %cmd, %W, %H, %tview, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      func.call @push_xf(%vk, %cmd, %c0, %c0, %W, %H) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %nc3 = scf.for %k = %c0 to %n step %c1 iter_args(%cnt = %lcalls) -> (i64) : i64 {
        %x, %y, %w, %h = func.call @rect_at(%rects, %k) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %xe0 = arith.addi %x, %w : i64
        %ye0 = arith.addi %y, %h : i64
        %xe = arith.minsi %xe0, %W : i64
        %ye = arith.minsi %ye0, %H : i64
        %xs = arith.maxsi %x, %c0 : i64
        %ys = arith.maxsi %y, %c0 : i64
        %tc = func.call @play(%vk, %cmd, %draws, %spans, %c0, %c0, %c0, %xs, %ys, %xe, %ye, %st) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
        %cnt1 = arith.addi %cnt, %tc : i64
        scf.yield %cnt1 : i64
      }
      llvm.call @vn_cmd_end_rendering(%e, %cmd) : (!llvm.ptr, i64) -> ()
      func.call @full_barrier(%vk, %cmd) : (!llvm.ptr, i64) -> ()
      func.call @copy_out(%vk, %cmd, %t, %srects, %ns) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @copy_out(%vk, %cmd, %t, %rects, %n) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %nc3 : i64
    } else {
      scf.yield %lcalls : i64
    }
    %all = arith.constant 65536 : i64
    %host = arith.constant 16384 : i64
    %wr = arith.constant 65536 : i64
    %hread = arith.constant 8192 : i64
    llvm.call @vn_cmd_barrier(%e, %cmd, %all, %host, %wr, %hread) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    llvm.call @vn_end_commands(%e, %cmd) : (!llvm.ptr, i64) -> ()
    %queue = layout.load %vk, @vkr::@queue : !llvm.ptr -> i64
    llvm.call @vn_queue_submit(%e, %queue, %cmd) : (!llvm.ptr, i64, i64) -> ()
    %lnk44 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %r = llvm.call @vnl_flush_fenced(%lnk44, %c1, %fence) : (!llvm.ptr, i64, i64) -> i64
    llvm.store %ncalls, %calls : i64, !llvm.ptr
    %ok = arith.cmpi eq, %r, %c0 : i64
    %okt = arith.andi %ok, %hasts : i1
    scf.if %okt {
      %ready = layout.constant @VKR_READY
      layout.store %ready, %t, @vkr_surf::@state : i64, !llvm.ptr
      scf.if %hasfs {
        layout.store %ready, %f, @vkr_surf::@state : i64, !llvm.ptr
      }
    }
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- setup -------------------------------------------------------------===//

  func.func private @why(%m: !llvm.ptr) {
    %f = llvm.mlir.addressof @msg_fail : !llvm.ptr
    llvm.call @puts(%f) : (!llvm.ptr) -> ()
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return
  }

  // The context and its reply stream.  0 or -errno.
  func.func private @open(%vk: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %l = layout.addr %vk, @vkr::@link : !llvm.ptr
    %name = llvm.mlir.addressof @ctx_name : !llvm.ptr
    %size = layout.constant @VKR_REPLY
    %stepp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @vnl_open(%l, %name, %c11, %size, %stepp) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      %step = llvm.load %stepp : !llvm.ptr -> i64
      %isctx = arith.cmpi eq, %step, %c1 : i64
      %mc = llvm.mlir.addressof @why_ctx : !llvm.ptr
      %mr = llvm.mlir.addressof @why_reply : !llvm.ptr
      %m = llvm.select %isctx, %mc, %mr : i1, !llvm.ptr
      func.call @why(%m) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // Instance, physical device and what the renderer needs to know of it
  // (vnlink vnl_discover): Vulkan 1.3, its memory types, the first
  // graphics queue family, dualSrcBlend and maxImageDimension2D (the
  // device printed with its name).  0 or -errno.
  func.func private @discover(%vk: !llvm.ptr, %dual: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c22 = arith.constant 22 : i64
    %c40 = arith.constant 40 : i64
    %c100 = arith.constant 100 : i64
    %c324 = arith.constant 324 : i64
    %api13 = arith.constant 4206592 : i64
    %l = layout.addr %vk, @vkr::@link : !llvm.ptr
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %stepp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @vnl_discover(%l, %api13, %c1, %out, %stepp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^report, ^why
  ^why:
    %step = llvm.load %stepp : !llvm.ptr -> i64
    %isv = arith.cmpi eq, %step, %c2 : i64
    %isq = arith.cmpi eq, %step, %c3 : i64
    %mi = llvm.mlir.addressof @why_instance : !llvm.ptr
    %mo = llvm.mlir.addressof @why_version : !llvm.ptr
    %mq = llvm.mlir.addressof @why_queue : !llvm.ptr
    %m0 = llvm.select %isv, %mo, %mi : i1, !llvm.ptr
    %m = llvm.select %isq, %mq, %m0 : i1, !llvm.ptr
    func.call @why(%m) : (!llvm.ptr) -> ()
    return %r : i64
  ^report:
    %inst = llvm.load %out : !llvm.ptr -> i64
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %pd = llvm.load %o1 : !llvm.ptr -> i64
    %qf = llvm.load %o2 : !llvm.ptr -> i64
    %poff = llvm.load %o3 : !llvm.ptr -> i64
    layout.store %inst, %vk, @vkr::@instance : i64, !llvm.ptr
    layout.store %pd, %vk, @vkr::@pd : i64, !llvm.ptr
    layout.store %qf, %vk, @vkr::@qf : i64, !llvm.ptr
    // "render: venus device <name>, Vulkan <major>.<minor>.<patch>"
    %pa = arith.addi %poff, %c12 : i64
    %api = llvm.call @vnl_rd32(%l, %pa) : (!llvm.ptr, i64) -> i64
    %pn = arith.addi %poff, %c40 : i64
    %rm = layout.load %l, @vn_link::@reply : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %rm[%pn] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %md = llvm.mlir.addressof @msg_device : !llvm.ptr
    llvm.call @puts(%md) : (!llvm.ptr) -> ()
    llvm.call @puts(%np) : (!llvm.ptr) -> ()
    %mv = llvm.mlir.addressof @msg_vulkan : !llvm.ptr
    %dot = llvm.mlir.addressof @msg_dot : !llvm.ptr
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    %c127 = arith.constant 127 : i64
    %c1023 = arith.constant 1023 : i64
    %c4095 = arith.constant 4095 : i64
    %maj0 = arith.shrui %api, %c22 : i64
    %maj = arith.andi %maj0, %c127 : i64
    %min0 = arith.shrui %api, %c12 : i64
    %min = arith.andi %min0, %c1023 : i64
    %pat = arith.andi %api, %c4095 : i64
    llvm.call @puts(%mv) : (!llvm.ptr) -> ()
    llvm.call @putu64(%maj) : (i64) -> ()
    llvm.call @puts(%dot) : (!llvm.ptr) -> ()
    llvm.call @putu64(%min) : (i64) -> ()
    llvm.call @puts(%dot) : (!llvm.ptr) -> ()
    llvm.call @putu64(%pat) : (i64) -> ()
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    // dualSrcBlend: VkPhysicalDeviceFeatures member 7 (at 60 + 12 + 28).
    %ds = llvm.call @vnl_rd32(%l, %c100) : (!llvm.ptr, i64) -> i64
    %dsb = arith.cmpi ne, %ds, %c0 : i64
    %dsv = arith.select %dsb, %c1, %c0 : i64
    llvm.store %dsv, %dual : i64, !llvm.ptr
    // VkPhysicalDeviceLimits.maxImageDimension2D (the limits' second
    // member).
    %pm = arith.addi %poff, %c324 : i64
    %max2d = llvm.call @vnl_rd32(%l, %pm) : (!llvm.ptr, i64) -> i64
    layout.store %max2d, %vk, @vkr::@max2d : i64, !llvm.ptr
    return %c0 : i64
  }

  // The fragment entry point of GPU renderer pipeline k
  // (render/gpurender.mlir, pipelines 0 .. 12).
  func.func private @entry(%k: i64) -> !llvm.ptr {
    cf.switch %k : i64, [
      default: ^solid,
      1: ^sdf,
      2: ^tri,
      3: ^line,
      4: ^image,
      5: ^mask,
      6: ^lcd,
      7: ^ycbcr,
      8: ^path,
      9: ^pathimg,
      10: ^layer,
      11: ^blur,
      12: ^alpha
    ]
  ^solid:
    %e0 = llvm.mlir.addressof @e_solid : !llvm.ptr
    return %e0 : !llvm.ptr
  ^sdf:
    %e1 = llvm.mlir.addressof @e_sdf : !llvm.ptr
    return %e1 : !llvm.ptr
  ^tri:
    %e2 = llvm.mlir.addressof @e_tri : !llvm.ptr
    return %e2 : !llvm.ptr
  ^line:
    %e3 = llvm.mlir.addressof @e_line : !llvm.ptr
    return %e3 : !llvm.ptr
  ^image:
    %e4 = llvm.mlir.addressof @e_image : !llvm.ptr
    return %e4 : !llvm.ptr
  ^mask:
    %e5 = llvm.mlir.addressof @e_mask : !llvm.ptr
    return %e5 : !llvm.ptr
  ^lcd:
    %e6 = llvm.mlir.addressof @e_lcd : !llvm.ptr
    return %e6 : !llvm.ptr
  ^ycbcr:
    %e7 = llvm.mlir.addressof @e_ycbcr : !llvm.ptr
    return %e7 : !llvm.ptr
  ^path:
    %e8 = llvm.mlir.addressof @e_path : !llvm.ptr
    return %e8 : !llvm.ptr
  ^pathimg:
    %e9 = llvm.mlir.addressof @e_pathimg : !llvm.ptr
    return %e9 : !llvm.ptr
  ^layer:
    %e10 = llvm.mlir.addressof @e_layer : !llvm.ptr
    return %e10 : !llvm.ptr
  ^blur:
    %e11 = llvm.mlir.addressof @e_blur : !llvm.ptr
    return %e11 : !llvm.ptr
  ^alpha:
    %e12 = llvm.mlir.addressof @e_alpha : !llvm.ptr
    return %e12 : !llvm.ptr
  }

  // Device, queue (ring 1), shader module, samplers, layouts, descriptor
  // pool, command pool and buffers (one exchange of 24-byte replies),
  // then the pipelines (the subpixel one only with dualSrcBlend), one
  // exchange each.  0 or -errno.
  func.func private @build(%vk: !llvm.ptr, %dual: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c1024 = arith.constant 1024 : i64
    %false = arith.constant false
    %true = arith.constant true
    %lnk66 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk66) : (!llvm.ptr) -> !llvm.ptr
    %pd = layout.load %vk, @vkr::@pd : !llvm.ptr -> i64
    %qf = layout.load %vk, @vkr::@qf : !llvm.ptr -> i64
    %lnk67 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %dev = llvm.call @vnl_oid(%lnk67) : (!llvm.ptr) -> i64
    %lnk68 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %queue = llvm.call @vnl_oid(%lnk68) : (!llvm.ptr) -> i64
    %lnk69 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %shader = llvm.call @vnl_oid(%lnk69) : (!llvm.ptr) -> i64
    %lnk70 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %lin = llvm.call @vnl_oid(%lnk70) : (!llvm.ptr) -> i64
    %lnk71 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %near = llvm.call @vnl_oid(%lnk71) : (!llvm.ptr) -> i64
    %lnk72 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %dslu = llvm.call @vnl_oid(%lnk72) : (!llvm.ptr) -> i64
    %lnk73 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %dslt = llvm.call @vnl_oid(%lnk73) : (!llvm.ptr) -> i64
    %lnk74 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %lay = llvm.call @vnl_oid(%lnk74) : (!llvm.ptr) -> i64
    %lnk75 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %pool = llvm.call @vnl_oid(%lnk75) : (!llvm.ptr) -> i64
    %lnk76 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %cpool = llvm.call @vnl_oid(%lnk76) : (!llvm.ptr) -> i64
    %lnk77 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %cmd = llvm.call @vnl_oid(%lnk77) : (!llvm.ptr) -> i64
    %lnk78 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %cmdup = llvm.call @vnl_oid(%lnk78) : (!llvm.ptr) -> i64
    %lnk79 = layout.addr %vk, @vkr::@link : !llvm.ptr
    layout.store %dev, %lnk79, @vn_link::@device : i64, !llvm.ptr
    layout.store %queue, %vk, @vkr::@queue : i64, !llvm.ptr
    layout.store %shader, %vk, @vkr::@shader : i64, !llvm.ptr
    layout.store %lin, %vk, @vkr::@samp_lin : i64, !llvm.ptr
    layout.store %near, %vk, @vkr::@samp_near : i64, !llvm.ptr
    layout.store %dslu, %vk, @vkr::@dsl_ubo : i64, !llvm.ptr
    layout.store %dslt, %vk, @vkr::@dsl_tex : i64, !llvm.ptr
    layout.store %lay, %vk, @vkr::@layout : i64, !llvm.ptr
    layout.store %pool, %vk, @vkr::@pool : i64, !llvm.ptr
    layout.store %cpool, %vk, @vkr::@cpool : i64, !llvm.ptr
    layout.store %cmd, %vk, @vkr::@cmd : i64, !llvm.ptr
    layout.store %cmdup, %vk, @vkr::@cmd_up : i64, !llvm.ptr
    %c2048 = arith.constant 2048 : i64
    %lnk80 = layout.addr %vk, @vkr::@link : !llvm.ptr
    llvm.call @vnl_ask(%lnk80, %c2048) : (!llvm.ptr, i64) -> ()
    // Replies 0 .. 10 (24 bytes each, at 24 k): device, shader module,
    // samplers, set layouts, pipeline layout, descriptor pool, command
    // pool and buffers.
    llvm.call @vn_create_device(%e, %pd, %qf, %dual, %dev) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @vn_get_device_queue(%e, %dev, %c1, %qf, %queue) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %code = llvm.mlir.addressof @spv_compositor : !llvm.ptr
    %wg = llvm.mlir.addressof @spv_compositor_words : !llvm.ptr
    %words = llvm.load %wg : !llvm.ptr -> i64
    %bytes = arith.muli %words, %c4 : i64
    llvm.call @vn_create_shader_module(%e, %dev, %bytes, %words, %code, %shader) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
    llvm.call @vn_create_sampler(%e, %dev, %c1, %lin) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @vn_create_sampler(%e, %dev, %c0, %near) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @vn_create_set_layout_ubo(%e, %dev, %dslu) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_create_set_layout_tex(%e, %dev, %dslt) : (!llvm.ptr, i64, i64) -> ()
    // Sets: 0 the clip entry, 1 the draw's textures, 2 the path segment
    // texture (same texture layout).
    llvm.call @vn_create_pipeline_layout(%e, %dev, %dslu, %dslt, %dslt, %lay) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %sets = layout.constant @VKR_SETS
    %c3 = arith.constant 3 : i64
    %images = arith.muli %sets, %c3 : i64
    llvm.call @vn_create_descriptor_pool(%e, %dev, %sets, %c4, %images, %pool) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    llvm.call @vn_create_command_pool(%e, %dev, %qf, %cpool) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @vn_allocate_command_buffer(%e, %dev, %cpool, %cmd) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @vn_allocate_command_buffer(%e, %dev, %cpool, %cmdup) : (!llvm.ptr, i64, i64, i64) -> ()
    %lnk81 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %f = llvm.call @vnl_flush(%lnk81, %c0) : (!llvm.ptr, i64) -> i64
    // Expected reply types in order.
    %c11r = arith.constant 11 : i64
    %bad0 = scf.for %i = %c0 to %c11r step %c1 iter_args(%acc = %f) -> (i64) : i64 {
      %t = func.call @build_type(%i) : (i64) -> i64
      %off = arith.muli %i, %c24 : i64
      %lnk82 = layout.addr %vk, @vkr::@link : !llvm.ptr
      %k = llvm.call @vnl_ok(%lnk82, %off, %t, %false) : (!llvm.ptr, i64, i64, i1) -> i64
      %r = llvm.call @vnl_first(%acc, %k) : (i64, i64) -> i64
      scf.yield %r : i64
    }
    // The pipelines, one exchange each: the host compiles a pipeline's
    // shaders while creating it, so each exchange stays well inside the
    // control queue's request timeout however loaded the host is.
    %vs = llvm.mlir.addressof @e_vs : !llvm.ptr
    %one_msa = arith.constant 7 : i64
    %src1 = arith.constant 16 : i64
    %t65 = arith.constant 65 : i64
    %nodual = arith.cmpi eq, %dual, %c0 : i64
    // Every pipeline renders into a B8G8R8A8_SRGB attachment (targets and
    // effect layers) blending premultiplied source-over, but the blur
    // passes (11), which write B8G8R8A8_UNORM targets unblended.
    %npipes = layout.constant @GPUR_PIPELINES
    %srgbf = arith.constant 50 : i64
    %unormf = arith.constant 44 : i64
    %c11 = arith.constant 11 : i64
    %bad = scf.for %k = %c0 to %npipes step %c1 iter_args(%acc = %bad0) -> (i64) : i64 {
      %lcd = arith.cmpi eq, %k, %c6 : i64
      %skip = arith.andi %lcd, %nodual : i1
      %fine = arith.cmpi eq, %acc, %c0 : i64
      %nskip = arith.xori %skip, %true : i1
      %make = arith.andi %fine, %nskip : i1
      layout.store %c0, %vk, @vkr::@pipe[%k] : i64, !llvm.ptr
      %r = scf.if %make -> (i64) {
        %lnk83 = layout.addr %vk, @vkr::@link : !llvm.ptr
        %p = llvm.call @vnl_oid(%lnk83) : (!llvm.ptr) -> i64
        %fs = func.call @entry(%k) : (i64) -> !llvm.ptr
        %dst = arith.select %lcd, %src1, %one_msa : i64
        %isblur = arith.cmpi eq, %k, %c11 : i64
        %fmt = arith.select %isblur, %unormf, %srgbf : i64
        %blend = arith.select %isblur, %c0, %c1 : i64
        %lnk84 = layout.addr %vk, @vkr::@link : !llvm.ptr
        llvm.call @vnl_ask(%lnk84, %c24) : (!llvm.ptr, i64) -> ()
        llvm.call @vn_create_pipeline(%e, %dev, %fmt, %shader, %vs, %fs, %blend, %dst, %lay, %p) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
        %lnk85 = layout.addr %vk, @vkr::@link : !llvm.ptr
        %fp = llvm.call @vnl_flush(%lnk85, %c0) : (!llvm.ptr, i64) -> i64
        %lnk86 = layout.addr %vk, @vkr::@link : !llvm.ptr
        %kp = llvm.call @vnl_ok(%lnk86, %c0, %t65, %false) : (!llvm.ptr, i64, i64, i1) -> i64
        %rp = llvm.call @vnl_first(%fp, %kp) : (i64, i64) -> i64
        %made = arith.cmpi eq, %rp, %c0 : i64
        scf.if %made {
          layout.store %p, %vk, @vkr::@pipe[%k] : i64, !llvm.ptr
        }
        scf.yield %rp : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %r : i64
    }
    return %bad : i64
  }

  // Command type of @build's first exchange's reply i: CreateDevice (11),
  // CreateShaderModule (59), CreateSampler (70) x 2,
  // CreateDescriptorSetLayout (72) x 2, CreatePipelineLayout (68),
  // CreateDescriptorPool (74), CreateCommandPool (85),
  // AllocateCommandBuffers (88) x 2.
  func.func private @build_type(%i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %t11 = arith.constant 11 : i64
    %t59 = arith.constant 59 : i64
    %t70 = arith.constant 70 : i64
    %t72 = arith.constant 72 : i64
    %t68 = arith.constant 68 : i64
    %t74 = arith.constant 74 : i64
    %t85 = arith.constant 85 : i64
    %t88 = arith.constant 88 : i64
    %is0 = arith.cmpi eq, %i, %c1 : i64
    %r0 = arith.select %is0, %t59, %t11 : i64
    %s1 = arith.cmpi uge, %i, %c2 : i64
    %r1 = arith.select %s1, %t70, %r0 : i64
    %s2 = arith.cmpi uge, %i, %c4 : i64
    %r2 = arith.select %s2, %t72, %r1 : i64
    %s3 = arith.cmpi uge, %i, %c6 : i64
    %r3 = arith.select %s3, %t68, %r2 : i64
    %s4 = arith.cmpi uge, %i, %c7 : i64
    %r4 = arith.select %s4, %t74, %r3 : i64
    %s5 = arith.cmpi uge, %i, %c8 : i64
    %r5 = arith.select %s5, %t85, %r4 : i64
    %s6 = arith.cmpi uge, %i, %c9 : i64
    %r6 = arith.select %s6, %t88, %r5 : i64
    return %r6 : i64
  }

  // The Venus renderer (header), or null.
  func.func @vkr_new() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c4096 = arith.constant 4096 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.call @gpu_has_venus() : () -> i1
    cf.cond_br %has, ^alloc, ^none
  ^alloc:
    %vsz = layout.size @vkr
    %vk = llvm.call @alloc_zeroed(%vsz) : (i64) -> !llvm.ptr
    %nvk = llvm.icmp "eq" %vk, %z : !llvm.ptr
    cf.cond_br %nvk, ^none, ^parts
  ^parts:
    %enc = llvm.call @virgl_new(%c4096) : (i64) -> !llvm.ptr
    %tm = llvm.call @hm_create(%c64) : (i64) -> !llvm.ptr
    %rcap = layout.constant @VKR_REQS
    %rq = llvm.call @hm_create(%rcap) : (i64) -> !llvm.ptr
    layout.store %rq, %vk, @vkr::@reqs : !llvm.ptr, !llvm.ptr
    %csz = layout.size @vkr_copy
    %cb = arith.muli %csz, %c16 : i64
    %cl = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %lnk87 = layout.addr %vk, @vkr::@link : !llvm.ptr
    layout.store %enc, %lnk87, @vn_link::@enc : !llvm.ptr, !llvm.ptr
    layout.store %tm, %vk, @vkr::@tex_map : !llvm.ptr, !llvm.ptr
    layout.store %cl, %vk, @vkr::@copies : !llvm.ptr, !llvm.ptr
    layout.store %c16, %vk, @vkr::@copies_cap : i64, !llvm.ptr
    %lnk88 = layout.addr %vk, @vkr::@link : !llvm.ptr
    layout.store %c1, %lnk88, @vn_link::@next_id : i64, !llvm.ptr
    %b0 = llvm.icmp "eq" %enc, %z : !llvm.ptr
    %b1 = llvm.icmp "eq" %tm, %z : !llvm.ptr
    %b3 = llvm.icmp "eq" %cl, %z : !llvm.ptr
    %b4 = llvm.icmp "eq" %rq, %z : !llvm.ptr
    %o0 = arith.ori %b0, %b1 : i1
    %o2 = arith.ori %o0, %b4 : i1
    %o1 = arith.ori %o2, %b3 : i1
    cf.cond_br %o1, ^fail, ^open
  ^open:
    %ro = func.call @open(%vk) : (!llvm.ptr) -> i64
    %oko = arith.cmpi eq, %ro, %c0 : i64
    cf.cond_br %oko, ^discover, ^fail
  ^discover:
    %dual = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rd = func.call @discover(%vk, %dual) : (!llvm.ptr, !llvm.ptr) -> i64
    %okd = arith.cmpi eq, %rd, %c0 : i64
    cf.cond_br %okd, ^build, ^fail
  ^build:
    %dv = llvm.load %dual : !llvm.ptr -> i64
    %rb = func.call @build(%vk, %dv) : (!llvm.ptr, i64) -> i64
    %okb = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %okb, ^buffers, ^nobuild
  ^nobuild:
    %mb = llvm.mlir.addressof @why_device : !llvm.ptr
    func.call @why(%mb) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^buffers:
    // The frame arena: VERTEX_BUFFER | UNIFORM_BUFFER | TRANSFER_SRC;
    // the upload buffer: TRANSFER_SRC.
    %asz = layout.constant @VKR_ARENA
    %usz = layout.constant @VKR_UPLOAD
    %ause = arith.constant 145 : i64
    %a = layout.addr %vk, @vkr::@arena : !llvm.ptr
    %u = layout.addr %vk, @vkr::@up : !llvm.ptr
    %lnk89 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %ra = llvm.call @vnl_mapped(%lnk89, %asz, %ause, %a) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %lnk90 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %ru = llvm.call @vnl_mapped(%lnk90, %usz, %c1, %u) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %rm = arith.ori %ra, %ru : i64
    %okm = arith.cmpi eq, %rm, %c0 : i64
    cf.cond_br %okm, ^ubo, ^nobuffers
  ^nobuffers:
    %mm = llvm.mlir.addressof @why_buffers : !llvm.ptr
    func.call @why(%mm) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^ubo:
    // Set 0: the arena's clip slot, offset per draw.
    %lnk91 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk91) : (!llvm.ptr) -> !llvm.ptr
    %dev = func.call @dev(%vk) : (!llvm.ptr) -> i64
    %pool = layout.load %vk, @vkr::@pool : !llvm.ptr -> i64
    %dslu = layout.load %vk, @vkr::@dsl_ubo : !llvm.ptr -> i64
    %lnk92 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %set = llvm.call @vnl_oid(%lnk92) : (!llvm.ptr) -> i64
    layout.store %set, %vk, @vkr::@ubo_set : i64, !llvm.ptr
    %abuf = layout.load %a, @vkr_buf::@buf : !llvm.ptr -> i64
    %coff = layout.constant @VKR_CLIPS
    %crange = layout.constant @VKR_CLIP_BYTES
    llvm.call @vn_allocate_set(%e, %dev, %pool, %dslu, %set) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @vn_write_ubo(%e, %dev, %set, %abuf, %coff, %crange) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return %vk : !llvm.ptr
  ^fail:
    func.call @vkr_free(%vk) : (!llvm.ptr) -> ()
    cf.br ^none
  ^none:
    return %z : !llvm.ptr
  }

  // Releases the renderer: its mapped blobs, then the context (the host
  // destroys every Vulkan object with it).  Textures and surfaces must
  // have been freed and forgotten.
  func.func @vkr_free(%vk: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ok_nodata = arith.constant 4352 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %a = layout.addr %vk, @vkr::@arena : !llvm.ptr
    %u = layout.addr %vk, @vkr::@up : !llvm.ptr
    %lnk93 = layout.addr %vk, @vkr::@link : !llvm.ptr
    llvm.call @vnl_unmap(%lnk93, %a) : (!llvm.ptr, !llvm.ptr) -> ()
    %lnk94 = layout.addr %vk, @vkr::@link : !llvm.ptr
    llvm.call @vnl_unmap(%lnk94, %u) : (!llvm.ptr, !llvm.ptr) -> ()
    %lnk95 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %rsize = layout.constant @VKR_REPLY
    llvm.call @vnl_close(%lnk95, %rsize) : (!llvm.ptr, i64) -> ()
    %tm = layout.load %vk, @vkr::@tex_map : !llvm.ptr -> !llvm.ptr
    %nt = llvm.icmp "ne" %tm, %z : !llvm.ptr
    scf.if %nt {
      llvm.call @hm_destroy(%tm) : (!llvm.ptr) -> ()
    }
    %rq = layout.load %vk, @vkr::@reqs : !llvm.ptr -> !llvm.ptr
    %nrq = llvm.icmp "ne" %rq, %z : !llvm.ptr
    scf.if %nrq {
      llvm.call @hm_destroy(%rq) : (!llvm.ptr) -> ()
    }
    %sm = layout.addr %vk, @vkr::@surfs : !llvm.ptr
    llvm.call @xa_destroy(%sm) : (!llvm.ptr) -> ()
    %cl = layout.load %vk, @vkr::@copies : !llvm.ptr -> !llvm.ptr
    %nc = llvm.icmp "ne" %cl, %z : !llvm.ptr
    scf.if %nc {
      llvm.call @free(%cl) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%vk) : (!llvm.ptr) -> ()
    return
  }

  func.func @vkr_max_image(%vk: !llvm.ptr) -> i64 {
    %v = layout.load %vk, @vkr::@max2d : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @vkr_ctx(%vk: !llvm.ptr) -> i64 {
    %lnk99 = layout.addr %vk, @vkr::@link : !llvm.ptr
    %v = layout.load %lnk99, @vn_link::@ctx : !llvm.ptr -> i64
    return %v : i64
  }
}
