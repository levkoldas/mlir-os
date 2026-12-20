// Venus compute context for typed-column decode (render/vkcompute.mlir).
module {
  // The reply stream: a shared-memory blob of the context.
  layout.const @VKC_REPLY = 65536
  // Run slots: runs of different tasks proceed concurrently, one per slot.
  layout.const @VKC_SLOTS = 4
  // One mapped host-visible storage buffer per context, VKC_BUF bytes per
  // slot (slot k's region from k VKC_BUF, a multiple of 256: the largest
  // minStorageBufferOffsetAlignment Vulkan allows): VKC_BLOCKS block
  // descriptors of VKC_DESC_SIZE bytes from 0, the blocks' packed words
  // from VKC_DESC (at most VKC_DATA bytes, 128 w per block: 4 MiB holds
  // VKC_BLOCKS blocks of width 64), the results from VKC_OUT_OFF (256-aligned).
  layout.const @VKC_BLOCKS = 512
  layout.const @VKC_DESC_SIZE = 32
  layout.const @VKC_DESC = 16384
  layout.const @VKC_DATA = 4194304
  layout.const @VKC_OUT_OFF = 4210688
  layout.const @VKC_OUT = 71680
  layout.const @VKC_BUF = 4282368
  // Blocks of the per-block calibration run at setup.
  layout.const @VKC_CAL = 64
  // Default bound of a run's wait (vkc_set_wait; shell `obj col dev wait`):
  // a run whose fence has not signalled by then is abandoned to the CPU.
  layout.const @VKC_WAIT = 2000000000

  // A run slot: its region of the mapped buffer (from @base), descriptor
  // pool and set over it, command buffer and command stream (submitted
  // streams stay unchanged until their fence), and the run using it.
  // @users and @pending change only under @vkc::@mu; the rest belongs to
  // the holder of @mu (the run from vkc_begin to vkc_end).
  layout.struct @vkc_slot {
    layout.field @mu : @mutex            // held by the slot's run (vkc_begin .. vkc_end)
    layout.field @users : i64            // tasks holding or waiting for @mu
    layout.field @pending : i64          // fence of an abandoned run (0: none): stream and region still the GPU's
    layout.field @base : i64             // byte offset of the slot's region
    layout.field @pool : i64
    layout.field @set : i64
    layout.field @cmd : i64
    layout.field @enc : !llvm.ptr        // the slot's command stream
    layout.field @out : !llvm.ptr        // the last run's results (cacheable copy)
    layout.field @nblk : i64             // blocks staged
    layout.field @data : i64             // packed bytes staged
  }

  layout.struct @vkc {
    layout.field @mu : @mutex            // slot choice, a run's encoding and submission, @dead
    layout.field @link : @vn_link        // context, streams, device, memory types (render/vnlink.mlir)
    layout.field @instance : i64
    layout.field @pd : i64
    layout.field @queue : i64
    layout.field @qf : i64
    layout.field @int64 : i64            // VkPhysicalDeviceFeatures.shaderInt64
    layout.field @shader : i64
    layout.field @dsl : i64
    layout.field @layout : i64
    layout.field @pipe : i64
    layout.field @cpool : i64
    layout.field @buf : @vkr_buf         // VKC_SLOTS regions: descriptors, packed words, results
    layout.field @slot : @vkc_slot count 4  // VKC_SLOTS
    layout.field @rr : i64               // next slot a blocked vkc_begin waits on
    layout.field @submit_ns : i64        // calibrated: an empty run
    layout.field @block_ns : i64         // calibrated: per block of width 64
    layout.field @gen : i64              // gpu_generation() the context was built in
    layout.field @dead : i64             // 1: replaced after a device reset (vkc_begin refuses it)
    layout.field @refs : i64             // vkc_get holders (vkc_put); a dead record is freed at 0
  }
}
