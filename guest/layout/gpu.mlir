// virtio-gpu wire records (§5.7.6, little endian) and driver objects
// (virtio/gpu.mlir).
module {
  layout.const @GPU_MAX_SCANOUTS = 16
  layout.const @GPU_EDID_MAX = 1024
  layout.const @VIRTIO_GPU_SHM_ID_HOST_VISIBLE = 1   // virtio 1.2 §5.7.5

  // struct virtio_gpu_ctrl_hdr; every request and response starts with it.
  layout.struct @gpu_hdr expect_size 24 {
    layout.field @type : i32
    layout.field @flags : i32
    layout.field @fence_id : i64
    layout.field @ctx_id : i32
    layout.field @ring_idx : i8
    layout.field @pad : i8 count 3
  }

  layout.struct @gpu_rect expect_size 16 {
    layout.field @x : i32
    layout.field @y : i32
    layout.field @width : i32
    layout.field @height : i32
  }

  layout.struct @gpu_display_one expect_size 24 {
    layout.field @r : @gpu_rect
    layout.field @enabled : i32
    layout.field @flags : i32
  }

  // The cached display layout (pmodes of RESP_OK_DISPLAY_INFO).
  layout.struct @gpu_pmodes expect_size 384 {
    layout.field @mode : @gpu_display_one count @GPU_MAX_SCANOUTS
  }

  layout.struct @gpu_resp_display_info expect_size 408 {
    layout.field @hdr : @gpu_hdr
    layout.field @pmodes : @gpu_pmodes
  }

  layout.struct @gpu_get_edid expect_size 32 {
    layout.field @hdr : @gpu_hdr
    layout.field @scanout : i32
    layout.field @pad : i32
  }

  layout.struct @gpu_resp_edid expect_size 1056 {
    layout.field @hdr : @gpu_hdr
    layout.field @size : i32
    layout.field @pad : i32
    layout.field @edid : i8 count @GPU_EDID_MAX
  }

  layout.struct @gpu_get_capset_info expect_size 32 {
    layout.field @hdr : @gpu_hdr
    layout.field @capset_index : i32
    layout.field @pad : i32
  }

  layout.struct @gpu_resp_capset_info expect_size 40 {
    layout.field @hdr : @gpu_hdr
    layout.field @capset_id : i32
    layout.field @capset_max_version : i32
    layout.field @capset_max_size : i32
    layout.field @pad : i32
  }

  layout.struct @gpu_resource_create_2d expect_size 40 {
    layout.field @hdr : @gpu_hdr
    layout.field @resource_id : i32
    layout.field @format : i32
    layout.field @width : i32
    layout.field @height : i32
  }

  // RESOURCE_UNREF and RESOURCE_DETACH_BACKING.
  layout.struct @gpu_resource_cmd expect_size 32 {
    layout.field @hdr : @gpu_hdr
    layout.field @resource_id : i32
    layout.field @pad : i32
  }

  layout.struct @gpu_attach_backing expect_size 32 {
    layout.field @hdr : @gpu_hdr
    layout.field @resource_id : i32
    layout.field @nr_entries : i32
  }

  layout.struct @gpu_mem_entry expect_size 16 {
    layout.field @addr : i64
    layout.field @length : i32
    layout.field @pad : i32
  }

  layout.struct @gpu_set_scanout expect_size 48 {
    layout.field @hdr : @gpu_hdr
    layout.field @r : @gpu_rect
    layout.field @scanout_id : i32
    layout.field @resource_id : i32
  }

  layout.struct @gpu_resource_flush expect_size 48 {
    layout.field @hdr : @gpu_hdr
    layout.field @r : @gpu_rect
    layout.field @resource_id : i32
    layout.field @pad : i32
  }

  layout.struct @gpu_transfer_to_host_2d expect_size 56 {
    layout.field @hdr : @gpu_hdr
    layout.field @r : @gpu_rect
    layout.field @offset : i64
    layout.field @resource_id : i32
    layout.field @pad : i32
  }

  // Device configuration space (§5.7.4).
  layout.struct @gpu_cfg expect_size 16 {
    layout.field @events_read : i32
    layout.field @events_clear : i32
    layout.field @num_scanouts : i32
    layout.field @num_capsets : i32
  }

  // Backing mapping of an attached resource (in @gpu_backings under
  // gpu_backing_lock).
  layout.struct @gpu_backing expect_size 24 {
    layout.field @id : i64
    layout.field @n : i64               // mapped entries
    layout.field @dsg : !llvm.ptr       // DMA scatter list (dma_map_sg)
  }

  // Surface object (the renderer's handle).  A blob surface
  // (gpu_surface_create_blob) is a host blob shown with
  // SET_SCANOUT_BLOB and mapped at @map in the host-visible region
  // (granules @hoff .. @hoff + @hsize of gpu_hostmem_alloc); @pixels is
  // still a guest buffer of its own (the CPU renderer's target).
  layout.struct @gpu_surface expect_size 72 {
    layout.field @pixels : !llvm.ptr
    layout.field @stride : i64          // bytes per row
    layout.field @id : i64              // host resource id
    layout.field @width : i64
    layout.field @height : i64
    layout.field @scanout : i64         // scanout it is shown on, -1 none
    layout.field @map : !llvm.ptr       // blob surfaces: mapped pixels, else null
    layout.field @hoff : i64            // blob surfaces: host-visible offset
    layout.field @hsize : i64           // blob surfaces: mapped bytes
  }

  // SET_SCANOUT_BLOB (0x010d): a blob resource as scanout with its
  // format, row pitches and plane offsets.
  layout.struct @gpu_set_scanout_blob expect_size 96 {
    layout.field @hdr : @gpu_hdr
    layout.field @r : @gpu_rect
    layout.field @scanout_id : i32
    layout.field @resource_id : i32
    layout.field @width : i32
    layout.field @height : i32
    layout.field @format : i32
    layout.field @pad : i32
    layout.field @strides : i32 count 4
    layout.field @offsets : i32 count 4
  }

  // 3D, blob and cursor commands (virtio 1.2 §5.7.6.8-10).
  layout.const @GPU_MAX_CAPSETS = 8

  layout.struct @gpu_box expect_size 24 {
    layout.field @x : i32
    layout.field @y : i32
    layout.field @z : i32
    layout.field @w : i32
    layout.field @h : i32
    layout.field @d : i32
  }

  layout.struct @gpu_get_capset expect_size 32 {
    layout.field @hdr : @gpu_hdr
    layout.field @capset_id : i32
    layout.field @capset_version : i32
  }

  // CTX_CREATE: context_init carries the capset id (VIRTIO_GPU_F_CONTEXT_INIT).
  layout.struct @gpu_ctx_create expect_size 96 {
    layout.field @hdr : @gpu_hdr
    layout.field @nlen : i32
    layout.field @context_init : i32
    layout.field @debug_name : i8 count 64
  }

  // CTX_DESTROY is the bare header; CTX_ATTACH/DETACH_RESOURCE.
  layout.struct @gpu_ctx_resource expect_size 32 {
    layout.field @hdr : @gpu_hdr
    layout.field @resource_id : i32
    layout.field @pad : i32
  }

  layout.struct @gpu_resource_create_3d expect_size 72 {
    layout.field @hdr : @gpu_hdr
    layout.field @resource_id : i32
    layout.field @target : i32
    layout.field @format : i32
    layout.field @bind : i32
    layout.field @width : i32
    layout.field @height : i32
    layout.field @depth : i32
    layout.field @array_size : i32
    layout.field @last_level : i32
    layout.field @nr_samples : i32
    layout.field @flags : i32
    layout.field @pad : i32
  }

  // TRANSFER_TO_HOST_3D and TRANSFER_FROM_HOST_3D.
  layout.struct @gpu_transfer_host_3d expect_size 72 {
    layout.field @hdr : @gpu_hdr
    layout.field @box : @gpu_box
    layout.field @offset : i64
    layout.field @resource_id : i32
    layout.field @level : i32
    layout.field @stride : i32
    layout.field @layer_stride : i32
  }

  // SUBMIT_3D; the command stream follows in its own buffer.
  layout.struct @gpu_cmd_submit expect_size 32 {
    layout.field @hdr : @gpu_hdr
    layout.field @size : i32
    layout.field @pad : i32
  }

  // RESOURCE_CREATE_BLOB; nr_entries @gpu_mem_entry follow.
  layout.struct @gpu_resource_create_blob expect_size 56 {
    layout.field @hdr : @gpu_hdr
    layout.field @resource_id : i32
    layout.field @blob_mem : i32
    layout.field @blob_flags : i32
    layout.field @nr_entries : i32
    layout.field @blob_id : i64
    layout.field @size : i64
  }

  layout.struct @gpu_resource_map_blob expect_size 40 {
    layout.field @hdr : @gpu_hdr
    layout.field @resource_id : i32
    layout.field @pad : i32
    layout.field @offset : i64
  }

  layout.struct @gpu_resp_map_info expect_size 32 {
    layout.field @hdr : @gpu_hdr
    layout.field @map_info : i32
    layout.field @pad : i32
  }

  // UPDATE_CURSOR / MOVE_CURSOR (cursor queue).
  layout.struct @gpu_update_cursor expect_size 56 {
    layout.field @hdr : @gpu_hdr
    layout.field @scanout_id : i32
    layout.field @x : i32
    layout.field @y : i32
    layout.field @pos_pad : i32
    layout.field @resource_id : i32
    layout.field @hot_x : i32
    layout.field @hot_y : i32
    layout.field @pad : i32
  }

  // Capability set found at probe (GET_CAPSET_INFO).
  layout.struct @gpu_capset expect_size 24 {
    layout.field @id : i64
    layout.field @max_version : i64
    layout.field @max_size : i64
  }

  // An asynchronous control request in flight (gpu_submit_3d_async,
  // gpu_submit_3d_timeline, gpu_submit_3d_notify), one allocation: the
  // SUBMIT_3D command and its response (both DMA'd in place), the stream
  // buffer, its fence, the @gpu_inflight slot that holds the fence until
  // completion (-1: none), the context timeline it completes (@gpu_tline
  // key, 0: none), or the completion function notify(arg, err) of a
  // notifying request (null: a fenced request).
  layout.struct @gpu_async expect_size 112 {
    layout.field @cmd : @gpu_cmd_submit
    layout.field @resp : @gpu_hdr
    layout.field @stream : !llvm.ptr
    layout.field @fence : i64
    layout.field @owned : i64          // 1: stream freed on completion
    layout.field @slot : i64
    layout.field @key : i64
    layout.field @notify : !llvm.ptr
    layout.field @arg : !llvm.ptr
  }

  // Context timelines (a context and a ring: VIRTIO_GPU_FLAG_INFO_RING_IDX)
  // whose fences gpu_fence_wait_ctx waits for.  A timeline signals its
  // fences in order (virtio-gpu §5.7.6.7), so its state is the largest
  // fence completed.  key = ctx << 16 | ring + 1 (0: free slot).
  layout.const @GPU_TIMELINES = 16
  layout.struct @gpu_tline expect_size 16 {
    layout.field @key : i64
    layout.field @done : i64
  }
  // Fence waiters: a task waiting for the retired fence (key 0,
  // gpu_fence_wait) or for a fence of one timeline (gpu_fence_wait_ctx)
  // holds one slot.  The armed target is owned by whoever swaps it back to
  // 0 (the waiter at its deadline, or a completion), so a waiter is
  // completed at most once and no wake-up is lost.
  layout.const @GPU_WAITERS = 8
  layout.struct @gpu_fwait expect_size 128 {
    layout.field @busy : i64           // claimed by a waiting task
    layout.field @target : i64         // fence awaited (0: not armed)
    layout.field @key : i64            // timeline, 0: the retired fence
    layout.field @err : i64            // the completing request's -errno
    layout.field @w : @vq_waiter
  }

  // Fences of asynchronous requests in flight (0: free slot).  Requests
  // on different context timelines complete out of fence order, so the
  // retired fence is the low-water mark below the oldest one in flight.
  layout.const @GPU_INFLIGHT = 64

  // The host-visible region is handed out in 64 KiB granules (a bitmap
  // of GPU_HM_WORDS words: up to 256 MiB).
  layout.const @GPU_HM_GRANULE = 65536
  layout.const @GPU_HM_WORDS = 64
}
