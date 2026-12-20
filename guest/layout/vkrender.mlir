// Venus renderer state (render/vkrender.mlir).
module {
  // The reply stream: a shared-memory blob of the context.
  layout.const @VKR_REPLY = 65536
  // The frame arena, one mapped host-visible buffer: staged glyph masks
  // in [0, VKR_STAGE), the frame's vertices from VKR_VERTS (VKR_VERT_CAP
  // bytes: the GPU renderer's vertex budget), its clip entries from
  // VKR_CLIPS, one per VKR_CLIP_STRIDE bytes (640 used, padded to 256 B:
  // the largest minUniformBufferOffsetAlignment Vulkan allows), at most
  // VKR_CLIP_MAX.
  layout.const @VKR_ARENA = 16777216
  layout.const @VKR_STAGE = 8388608
  layout.const @VKR_VERTS = 8388608
  layout.const @VKR_VERT_CAP = 4194304
  layout.const @VKR_CLIPS = 12582912
  layout.const @VKR_CLIP_STRIDE = 768
  layout.const @VKR_CLIP_BYTES = 640
  layout.const @VKR_CLIP_MAX = 5461
  // Texture uploads go through this staging buffer in row bands.
  layout.const @VKR_UPLOAD = 8388608
  // Descriptor sets of textures (the pool's capacity).
  layout.const @VKR_SETS = 1024
  // Image shapes whose memory requirements are remembered (@vkr::@reqs).
  layout.const @VKR_REQS = 256
  // Memory types reported (VK_MAX_MEMORY_TYPES).
  layout.const @VKR_MEMTYPES = 32

  // A buffer in host-visible memory mapped into the guest: the memory is
  // exported as a HOST3D blob (blob id = the VkDeviceMemory id) placed by
  // RESOURCE_MAP_BLOB at host-visible offset @hoff.
  layout.struct @vkr_buf expect_size 48 {
    layout.field @buf : i64
    layout.field @mem : i64
    layout.field @res : i64
    layout.field @map : !llvm.ptr
    layout.field @hoff : i64
    layout.field @size : i64
  }

  // A texture (key: the GPU renderer's view handle): image, memory, view
  // and its descriptor set (0 until a draw binds it); an effect layer or
  // blur target is also a colour attachment the frames render into
  // through @view, a scene surface's buffer through @aview, an sRGB view
  // of its UNORM image (blending in linear light, sampled encoded).
  layout.struct @vkr_tex expect_size 64 {
    layout.field @image : i64
    layout.field @mem : i64
    layout.field @view : i64
    layout.field @set : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @bpp : i64              // bytes per texel
    layout.field @aview : i64            // attachment view (0: @view)
  }

  // A render target (key: the surface's resource id): the surface's
  // scanout buffer (exported memory @bmem shown as a blob), the
  // B8G8R8A8_SRGB image drawn into and its view, and whether the image
  // must first be initialized (VKR_FRESH: no layout yet) or refreshed
  // from the buffer (VKR_STALE: a CPU frame went into the buffer).
  layout.const @VKR_READY = 0
  layout.const @VKR_STALE = 1
  layout.const @VKR_FRESH = 2
  layout.struct @vkr_surf expect_size 64 {
    layout.field @buf : i64
    layout.field @bmem : i64
    layout.field @image : i64
    layout.field @imem : i64
    layout.field @view : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @state : i64
  }

  // A glyph mask staged in the arena for this frame: copied into texture
  // @img at (@x, @y) from arena offset @off (rows of @row texels).
  layout.struct @vkr_copy expect_size 56 {
    layout.field @img : i64
    layout.field @off : i64
    layout.field @row : i64
    layout.field @x : i64
    layout.field @y : i64
    layout.field @w : i64
    layout.field @h : i64
  }

  layout.struct @vkr {
    layout.field @link : @vn_link        // context, streams, device, memory types (render/vnlink.mlir)
    layout.field @instance : i64
    layout.field @pd : i64
    layout.field @queue : i64
    layout.field @qf : i64
    layout.field @max2d : i64            // VkPhysicalDeviceLimits.maxImageDimension2D
    layout.field @shader : i64
    layout.field @dsl_ubo : i64
    layout.field @dsl_tex : i64
    layout.field @layout : i64
    layout.field @pipe : i64 count 13      // GPUR_PIPELINES
    layout.field @samp_lin : i64
    layout.field @samp_near : i64
    layout.field @pool : i64
    layout.field @cpool : i64
    layout.field @cmd : i64              // the frame's command buffer
    layout.field @cmd_up : i64           // texture uploads
    layout.field @arena : @vkr_buf
    layout.field @up : @vkr_buf
    layout.field @ubo_set : i64
    layout.field @tex_map : !llvm.ptr    // view handle -> @vkr_tex
    layout.field @reqs : !llvm.ptr       // image create info -> size << 6 | memory type
    layout.field @nreqs : i64            // its entries
    layout.field @surfs : @xarray        // surface resource id -> @vkr_surf
    layout.field @sets : i64             // texture descriptor sets in use
    layout.field @copies : !llvm.ptr     // the frame's staged glyph masks
    layout.field @ncopies : i64
    layout.field @copies_cap : i64
    layout.field @stage : i64            // next free staging byte
  }
}
