// Venus compute context: FastLanes frame-of-reference blocks decoded on
// the host GPU by the fused decode kernel of
// guest/render/shaders/tcol.mlir (@spv_tcol: unpack, range predicate as a
// match bitmap, wrapping code sum; spec §41.4, §14.1), for the typed
// column scans of store/tcol.mlir.
//
// Why a context of its own (not the compositor's render/vkrender.mlir):
// the renderer is driven by the compositor task alone and its device
// needs Vulkan 1.3, a graphics queue and thirteen graphics pipelines;
// column scans run on any task.  A separate Venus context (CTX_CREATE
// with the VENUS capset, virtio/gpu.mlir) has its own VkDevice and its
// own fence timelines, so a scan never waits behind a frame and needs
// only Vulkan 1.1 (SPIR-V 1.3) and a compute queue.  The exchange with
// the host (streams, replies, fences, object ids, mapped buffers) is the
// renderer's, shared through render/vnlink.mlir (@vkc::@link).
//
// Setup (vkc_get, once; the first caller makes it under a mutex, a
// failure is printed as "store: gpu decode unavailable: <step>" and
// remembered): the context and its reply blob; VkInstance, the first
// physical device (Vulkan 1.1 or newer), its features (shaderInt64 is
// recorded and printed: the kernel uses 32-bit arithmetic only, so it
// runs whether or not the device offers it), memory types and the first
// queue family with VK_QUEUE_COMPUTE_BIT; then in one exchange the
// device (no features or extensions), its queue bound to virtio-gpu ring
// 1 (VkDeviceQueueTimelineInfoMESA: a fence on that ring signals after
// the queue's work), the shader module, a descriptor set layout of two
// storage buffers, the pipeline layout, a command pool and, per run slot,
// a descriptor pool and a command buffer; the compute pipeline (entry
// ffor_block) in a second; the storage buffer (VKC_SLOTS regions of
// VKC_BUF bytes, host-visible coherent memory exported as a HOST3D blob
// and mapped write-combining into the guest, layout in
// guest/layout/vkcompute.mlir) and in a third exchange one descriptor
// set per slot over its region (binding 0 the descriptors and packed
// words, binding 1 the results).  Calibration (slot 0): after three
// warm-up runs, the median of five empty runs (a dispatch of no
// workgroups: command recording, SUBMIT_3D, the host's vkQueueSubmit,
// the ring-1 fence) is @submit_ns; the median of five runs of VKC_CAL
// blocks of width 64 (staging included) gives @block_ns = (run - submit)
// / VKC_CAL.  Prints
// "store: gpu decode on <device>, Vulkan <a.b.c>, shaderInt64 <0|1>,
// submit <ns> ns, <ns> ns/block".
//
// Concurrent runs.  VKC_SLOTS run slots, each with its own region of the
// buffer, descriptor set, command buffer, command stream (a submitted
// stream stays unchanged until its fence) and fence, let the runs of
// different tasks overlap: their staging (vkc_stage writes the slot's
// region) and their waits for the GPU proceed in parallel.  The
// context's mutex @mu is held only to choose or give back a slot
// (vkc_begin, vkc_end) and around a run's encoding and submission, so the
// fences a timeline is given rise in submission order; it is not held
// across the wait.  A slot's own mutex is its run's from vkc_begin to
// vkc_end; when every slot is in use, vkc_begin queues on one of them
// (round robin) and looks again once that run has ended.
//
// Bounded runs.  A run is queued on the queue's timeline without
// blocking the control queue (gpu_submit_3d_timeline, ring 1) and waited
// for at most the run's bound (vkc_set_wait, VKC_WAIT by default;
// gpu_fence_wait_ctx).  A run whose fence has not signalled by then is
// abandoned, not cancelled: vkc_run returns -ETIMEDOUT, its fence stays
// in its slot's @pending (the slot's command stream and region remain
// the GPU's) and the caller decodes the window on the CPU; vkc_begin
// passes the slot over until the fence has signalled, and refuses the
// context (-EBUSY) while abandoned runs hold every slot no run uses.  A
// slow or stalled host thus never resets the device (a synchronous
// control request would, at its 10 s timeout) and never holds back the
// renderer, whose fences do not wait behind this timeline.  Setup runs
// wait the default bound.
//
// Device resets.  The host drops every context and resource when the
// device is reset or probed again (gpu_generation changes).  vkc_get
// compares the generation: a record of an older one is retired (marked
// dead under its mutex, so no run starts; its guest memory and
// host-memory ranges freed without commands to the host by its last
// holder, vkc_put, runs in progress holding theirs) and a new context is
// built.
//
// A run (vkc_begin -> slot k, vkc_stage per block, vkc_run, vkc_result,
// vkc_end): vkc_stage writes the block's descriptor and copies its packed
// words into the slot's region (write-combining stores); vkc_run records
// bind pipeline, bind the slot's set, vkCmdDispatch(blocks, 1, 1), a
// buffer memory barrier over the slot's results (COMPUTE_SHADER/
// SHADER_WRITE -> HOST/HOST_READ: the shader's writes made available and
// visible to host reads; the host's writes before vkQueueSubmit need
// none), submits on ring 1 and waits for the fence, then copies the
// results into the slot's cacheable memory (@out: the mapping is
// write-combining, uncached for reads).  Errors are -errno from the
// exchange (-EIO for a failed VkResult).
//
//   vkc_get() -> c | null              the context, held until vkc_put
//       (null: no Venus, or its setup failed in this device generation)
//   vkc_put(c)                          drop the hold (c may be null)
//   vkc_begin(c) -> k | -ENODEV (retired) | -EBUSY (abandoned runs hold
//       every free slot)                 run slot k, nothing staged
//   vkc_set_wait(ns) -> previous        a run's wait bound (0: VKC_WAIT)
//   vkc_stage(c, k, packed, w, n, clo, chi) -> block | -ENOSPC   one
//       block: 16 w packed lane words, n values, unsigned code bounds
//       [clo, chi]
//   vkc_end(c, k)
//   vkc_stat(c, k) -> 0 submit ns, 1 ns per block, 2 shaderInt64 | -EINVAL
// Costs: setup six exchanges and thirteen runs; vkc_begin and vkc_end
// O(VKC_SLOTS); a run O(staged bytes) of copies plus one submission and
// wait, O(blocks) result bytes copied.
module {
  llvm.func @vnl_ask(!llvm.ptr, i64)
  llvm.func @vnl_enc(!llvm.ptr) -> !llvm.ptr
  llvm.func @vnl_first(i64, i64) -> i64
  llvm.func @vnl_flush(!llvm.ptr, i64) -> i64
  llvm.func @vnl_is(!llvm.ptr, i64, i64) -> i64
  llvm.func @vnl_mapped(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vnl_close(!llvm.ptr, i64)
  llvm.func @vnl_unmap(!llvm.ptr, !llvm.ptr)
  llvm.func @vnl_oid(!llvm.ptr) -> i64
  llvm.func @vnl_ok(!llvm.ptr, i64, i64, i1) -> i64
  llvm.func @vnl_open(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vnl_discover(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @vnl_rd32(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @ctx_name("ring0-tcol")
  llvm.mlir.global internal constant @e_block("ffor_block\00")
  llvm.mlir.global internal constant @msg_on("store: gpu decode on \00")
  llvm.mlir.global internal constant @msg_vulkan(", Vulkan \00")
  llvm.mlir.global internal constant @msg_dot(".\00")
  llvm.mlir.global internal constant @msg_int64(", shaderInt64 \00")
  llvm.mlir.global internal constant @msg_submit(", submit \00")
  llvm.mlir.global internal constant @msg_ns(" ns, \00")
  llvm.mlir.global internal constant @msg_block(" ns/block\0A\00")
  llvm.mlir.global internal constant @msg_fail("store: gpu decode unavailable: \00")
  llvm.mlir.global internal constant @why_ctx("context\0A\00")
  llvm.mlir.global internal constant @why_reply("reply stream\0A\00")
  llvm.mlir.global internal constant @why_instance("instance or physical device\0A\00")
  llvm.mlir.global internal constant @why_version("no Vulkan 1.1 device\0A\00")
  llvm.mlir.global internal constant @why_queue("no compute queue\0A\00")
  llvm.mlir.global internal constant @why_device("device, shader or pipeline\0A\00")
  llvm.mlir.global internal constant @why_buffer("mapped buffer\0A\00")
  llvm.mlir.global internal constant @why_sets("descriptor sets\0A\00")
  llvm.mlir.global internal constant @why_cal("calibration run\0A\00")
  llvm.mlir.global external constant @spv_tcol() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @spv_tcol_words() : i64
  // The context (null until made), its state (0 not tried, 1 made, 2
  // failed) and the mutex serialising its setup.
  llvm.mlir.global internal @the_vkc() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal @vkc_state(0 : i64) {alignment = 8 : i64} : i64
  // gpu_generation() of the last setup attempt; the bound of a run's wait.
  llvm.mlir.global internal @vkc_tried(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vkc_wait(0 : i64) {alignment = 8 : i64} : i64
  // A record whose setup abandoned a run (freed at the next generation).
  llvm.mlir.global internal @vkc_parked() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal @vkc_setup(dense<0> : tensor<7xi64>) {alignment = 16 : i64} : !llvm.array<7 x i64>
  // Command types of @build's first exchange's first replies, in order:
  // CreateDevice, CreateShaderModule, CreateDescriptorSetLayout,
  // CreatePipelineLayout, CreateCommandPool (then per slot
  // CreateDescriptorPool 74 and AllocateCommandBuffers 88).
  llvm.mlir.global internal constant @build_types(dense<[11, 59, 72, 68, 85]> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @virgl_new(i64) -> !llvm.ptr
  llvm.func @gpu_has_venus() -> i1
  llvm.func @gpu_fence_next() -> i64
  llvm.func @gpu_submit_3d_timeline(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @gpu_fence_wait_ctx(i64, i64, i64, i64) -> i64
  llvm.func @gpu_generation() -> i64
  llvm.func @virgl_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @virgl_bytes(!llvm.ptr) -> i64
  llvm.func @virgl_error(!llvm.ptr) -> i64
  llvm.func @virgl_reset(!llvm.ptr)
  llvm.func @virgl_free(!llvm.ptr)
  llvm.func @vn_create_device_compute(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_get_device_queue(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_create_shader_module(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64)
  llvm.func @vn_create_set_layout_ssbo(!llvm.ptr, i64, i64)
  llvm.func @vn_create_pipeline_layout_compute(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_create_descriptor_pool_ssbo(!llvm.ptr, i64, i64)
  llvm.func @vn_allocate_set(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_write_ssbo(!llvm.ptr, i64, i64, i64, i64, i64, i64)
  llvm.func @vn_create_compute_pipeline(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64)
  llvm.func @vn_create_command_pool(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_allocate_command_buffer(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_begin_commands(!llvm.ptr, i64)
  llvm.func @vn_end_commands(!llvm.ptr, i64)
  llvm.func @vn_cmd_bind_compute(!llvm.ptr, i64, i64)
  llvm.func @vn_cmd_bind_set_compute(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_cmd_dispatch(!llvm.ptr, i64, i64)
  llvm.func @vn_cmd_buffer_barrier(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @vn_queue_submit(!llvm.ptr, i64, i64)

  //===-- exchanges with the host ------------------------------------------===//

  //===-- setup -----------------------------------------------------------===//

  func.func private @why(%m: !llvm.ptr) {
    %f = llvm.mlir.addressof @msg_fail : !llvm.ptr
    llvm.call @puts(%f) : (!llvm.ptr) -> ()
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return
  }

  // The context and its reply stream.  0 or -errno.
  func.func private @open(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %l = layout.addr %c, @vkc::@link : !llvm.ptr
    %name = llvm.mlir.addressof @ctx_name : !llvm.ptr
    %size = layout.constant @VKC_REPLY
    %stepp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @vnl_open(%l, %name, %c10, %size, %stepp) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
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

  // The storage buffer: VKC_SLOTS regions of VKC_BUF bytes of
  // host-visible memory mapped into the guest (@vkc::@buf).  0 or -errno.
  func.func private @mapped(%c: !llvm.ptr) -> i64 {
    %usage = arith.constant 32 : i64
    %l = layout.addr %c, @vkc::@link : !llvm.ptr
    %b = layout.addr %c, @vkc::@buf : !llvm.ptr
    %per = layout.constant @VKC_BUF
    %ns = layout.constant @VKC_SLOTS
    %size = arith.muli %per, %ns : i64
    %r = llvm.call @vnl_mapped(%l, %size, %usage, %b) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Instance, physical device, its features, memory types and the first
  // compute queue family (vnlink vnl_discover); Vulkan 1.1 required.  0
  // or -errno; *props = the properties' reply offset.
  func.func private @discover(%c: !llvm.ptr, %props: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c232 = arith.constant 232 : i64
    %api11 = arith.constant 4198400 : i64
    %l = layout.addr %c, @vkc::@link : !llvm.ptr
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %stepp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @vnl_discover(%l, %api11, %c2, %out, %stepp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^found, ^why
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
  ^found:
    %inst = llvm.load %out : !llvm.ptr -> i64
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %pd = llvm.load %o1 : !llvm.ptr -> i64
    %qf = llvm.load %o2 : !llvm.ptr -> i64
    %poff = llvm.load %o3 : !llvm.ptr -> i64
    layout.store %inst, %c, @vkc::@instance : i64, !llvm.ptr
    layout.store %pd, %c, @vkc::@pd : i64, !llvm.ptr
    layout.store %qf, %c, @vkc::@qf : i64, !llvm.ptr
    llvm.store %poff, %props : i64, !llvm.ptr
    // shaderInt64: VkPhysicalDeviceFeatures member 40 (at 60 + 12 + 160).
    %i64f = llvm.call @vnl_rd32(%l, %c232) : (!llvm.ptr, i64) -> i64
    %hasi = arith.cmpi ne, %i64f, %c0 : i64
    %i64v = arith.extui %hasi : i1 to i64
    layout.store %i64v, %c, @vkc::@int64 : i64, !llvm.ptr
    return %c0 : i64
  }

  // Device, queue (ring 1), shader module, set layout, pipeline layout,
  // command pool and per slot a descriptor pool and a command buffer in
  // one exchange of 24-byte replies, then the compute pipeline in a
  // second.  0 or -errno.
  func.func private @build(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c24 = arith.constant 24 : i64
    %t66 = arith.constant 66 : i64
    %t74 = arith.constant 74 : i64
    %t88 = arith.constant 88 : i64
    %false = arith.constant false
    %ns = layout.constant @VKC_SLOTS
    %lnk = layout.addr %c, @vkc::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk) : (!llvm.ptr) -> !llvm.ptr
    %pd = layout.load %c, @vkc::@pd : !llvm.ptr -> i64
    %qf = layout.load %c, @vkc::@qf : !llvm.ptr -> i64
    %dev = llvm.call @vnl_oid(%lnk) : (!llvm.ptr) -> i64
    %queue = llvm.call @vnl_oid(%lnk) : (!llvm.ptr) -> i64
    %shader = llvm.call @vnl_oid(%lnk) : (!llvm.ptr) -> i64
    %dsl = llvm.call @vnl_oid(%lnk) : (!llvm.ptr) -> i64
    %lay = llvm.call @vnl_oid(%lnk) : (!llvm.ptr) -> i64
    %cpool = llvm.call @vnl_oid(%lnk) : (!llvm.ptr) -> i64
    layout.store %dev, %lnk, @vn_link::@device : i64, !llvm.ptr
    layout.store %queue, %c, @vkc::@queue : i64, !llvm.ptr
    layout.store %shader, %c, @vkc::@shader : i64, !llvm.ptr
    layout.store %dsl, %c, @vkc::@dsl : i64, !llvm.ptr
    layout.store %lay, %c, @vkc::@layout : i64, !llvm.ptr
    layout.store %cpool, %c, @vkc::@cpool : i64, !llvm.ptr
    // Replies: the five of @build_types, then {pool, command buffer} per
    // slot.
    %ns2 = arith.muli %ns, %c2 : i64
    %nrep = arith.addi %ns2, %c5 : i64
    %ask = arith.muli %nrep, %c24 : i64
    llvm.call @vnl_ask(%lnk, %ask) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_create_device_compute(%e, %pd, %qf, %dev) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @vn_get_device_queue(%e, %dev, %c1, %qf, %queue) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %code = llvm.mlir.addressof @spv_tcol : !llvm.ptr
    %wg = llvm.mlir.addressof @spv_tcol_words : !llvm.ptr
    %words = llvm.load %wg : !llvm.ptr -> i64
    %bytes = arith.muli %words, %c4 : i64
    llvm.call @vn_create_shader_module(%e, %dev, %bytes, %words, %code, %shader) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
    llvm.call @vn_create_set_layout_ssbo(%e, %dev, %dsl) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_create_pipeline_layout_compute(%e, %dev, %dsl, %lay) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @vn_create_command_pool(%e, %dev, %qf, %cpool) : (!llvm.ptr, i64, i64, i64) -> ()
    scf.for %k = %c0 to %ns step %c1 : i64 {
      %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
      %pool = llvm.call @vnl_oid(%lnk) : (!llvm.ptr) -> i64
      %cmd = llvm.call @vnl_oid(%lnk) : (!llvm.ptr) -> i64
      layout.store %pool, %sl, @vkc_slot::@pool : i64, !llvm.ptr
      layout.store %cmd, %sl, @vkc_slot::@cmd : i64, !llvm.ptr
      llvm.call @vn_create_descriptor_pool_ssbo(%e, %dev, %pool) : (!llvm.ptr, i64, i64) -> ()
      llvm.call @vn_allocate_command_buffer(%e, %dev, %cpool, %cmd) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %f = llvm.call @vnl_flush(%lnk, %c0) : (!llvm.ptr, i64) -> i64
    %types = llvm.mlir.addressof @build_types : !llvm.ptr
    %bad0 = scf.for %i = %c0 to %c5 step %c1 iter_args(%acc = %f) -> (i64) : i64 {
      %tp = llvm.getelementptr %types[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t = llvm.load %tp : !llvm.ptr -> i64
      %off = arith.muli %i, %c24 : i64
      %k = llvm.call @vnl_ok(%lnk, %off, %t, %false) : (!llvm.ptr, i64, i64, i1) -> i64
      %r = llvm.call @vnl_first(%acc, %k) : (i64, i64) -> i64
      scf.yield %r : i64
    }
    %bad1 = scf.for %k = %c0 to %ns step %c1 iter_args(%acc = %bad0) -> (i64) : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %ip = arith.addi %k2, %c5 : i64
      %ic = arith.addi %ip, %c1 : i64
      %op = arith.muli %ip, %c24 : i64
      %oc = arith.muli %ic, %c24 : i64
      %kp = llvm.call @vnl_ok(%lnk, %op, %t74, %false) : (!llvm.ptr, i64, i64, i1) -> i64
      %kc = llvm.call @vnl_ok(%lnk, %oc, %t88, %false) : (!llvm.ptr, i64, i64, i1) -> i64
      %r0 = llvm.call @vnl_first(%acc, %kp) : (i64, i64) -> i64
      %r = llvm.call @vnl_first(%r0, %kc) : (i64, i64) -> i64
      scf.yield %r : i64
    }
    %made = arith.cmpi eq, %bad1, %c0 : i64
    cf.cond_br %made, ^pipeline, ^out(%bad1 : i64)
  ^pipeline:
    // One exchange of its own: the host compiles the kernel here.
    %pipe = llvm.call @vnl_oid(%lnk) : (!llvm.ptr) -> i64
    %entry = llvm.mlir.addressof @e_block : !llvm.ptr
    llvm.call @vnl_ask(%lnk, %c24) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_create_compute_pipeline(%e, %dev, %shader, %entry, %lay, %pipe) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> ()
    %fp = llvm.call @vnl_flush(%lnk, %c0) : (!llvm.ptr, i64) -> i64
    %kp = llvm.call @vnl_ok(%lnk, %c0, %t66, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %rp = llvm.call @vnl_first(%fp, %kp) : (i64, i64) -> i64
    layout.store %pipe, %c, @vkc::@pipe : i64, !llvm.ptr
    cf.br ^out(%rp : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Releases a context record: its storage buffer, link and slots'
  // streams and result copies (the buffer and link given back on the
  // guest side only when a device reset dropped them on the host).
  func.func private @teardown(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lnk = layout.addr %c, @vkc::@link : !llvm.ptr
    %b = layout.addr %c, @vkc::@buf : !llvm.ptr
    llvm.call @vnl_unmap(%lnk, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    %rsize = layout.constant @VKC_REPLY
    llvm.call @vnl_close(%lnk, %rsize) : (!llvm.ptr, i64) -> ()
    %ns = layout.constant @VKC_SLOTS
    scf.for %k = %c0 to %ns step %c1 : i64 {
      %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
      %out = layout.load %sl, @vkc_slot::@out : !llvm.ptr -> !llvm.ptr
      %no = llvm.icmp "ne" %out, %z : !llvm.ptr
      scf.if %no {
        llvm.call @free(%out) : (!llvm.ptr) -> ()
      }
      %e = layout.load %sl, @vkc_slot::@enc : !llvm.ptr -> !llvm.ptr
      %ne = llvm.icmp "ne" %e, %z : !llvm.ptr
      scf.if %ne {
        llvm.call @virgl_free(%e) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return
  }



  //===-- runs ------------------------------------------------------------===//

  // Records into slot k's stream and submits a dispatch of nwg
  // workgroups (0: an empty run) and the barrier of the slot's results
  // to the host, then waits for the queue's fence at most budget ns.
  // The context's mutex is held for the encoding and the submission only
  // (fences are taken in submission order), not for the wait.  0 or
  // -errno.
  func.func private @dispatch(%c: !llvm.ptr, %k: i64, %nwg: i64, %budget: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %compute = arith.constant 2048 : i64
    %host = arith.constant 16384 : i64
    %swrite = arith.constant 64 : i64
    %hread = arith.constant 8192 : i64
    %etime = arith.constant -110 : i64
    %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
    %e = layout.load %sl, @vkc_slot::@enc : !llvm.ptr -> !llvm.ptr
    %cmd = layout.load %sl, @vkc_slot::@cmd : !llvm.ptr -> i64
    %set = layout.load %sl, @vkc_slot::@set : !llvm.ptr -> i64
    %base = layout.load %sl, @vkc_slot::@base : !llvm.ptr -> i64
    %pipe = layout.load %c, @vkc::@pipe : !llvm.ptr -> i64
    %lay = layout.load %c, @vkc::@layout : !llvm.ptr -> i64
    %queue = layout.load %c, @vkc::@queue : !llvm.ptr -> i64
    %b = layout.addr %c, @vkc::@buf : !llvm.ptr
    %buf = layout.load %b, @vkr_buf::@buf : !llvm.ptr -> i64
    %lnk = layout.addr %c, @vkc::@link : !llvm.ptr
    %ctx = layout.load %lnk, @vn_link::@ctx : !llvm.ptr -> i64
    %ooff0 = layout.constant @VKC_OUT_OFF
    %ooff = arith.addi %base, %ooff0 : i64
    %osz = layout.constant @VKC_OUT
    %mu = layout.addr %c, @vkc::@mu : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    llvm.call @vn_begin_commands(%e, %cmd) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_cmd_bind_compute(%e, %cmd, %pipe) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_cmd_bind_set_compute(%e, %cmd, %lay, %set) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @vn_cmd_dispatch(%e, %cmd, %nwg) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_cmd_buffer_barrier(%e, %cmd, %compute, %host, %swrite, %hread, %buf, %ooff, %osz) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    llvm.call @vn_end_commands(%e, %cmd) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_queue_submit(%e, %queue, %cmd) : (!llvm.ptr, i64, i64) -> ()
    %err = llvm.call @virgl_error(%e) : (!llvm.ptr) -> i64
    %bad = arith.cmpi ne, %err, %c0 : i64
    cf.cond_br %bad, ^unsent(%err : i64), ^send
  ^send:
    // Queued on the queue's timeline (ring 1) without blocking the
    // control queue, then a bounded wait: a run the host has not
    // finished by the budget is abandoned (its fence kept in the slot's
    // @pending; the slot's stream and region stay the GPU's until the
    // fence signals) and the caller decodes on the CPU.  No device reset.
    %fence = llvm.call @gpu_fence_next() : () -> i64
    %n = llvm.call @virgl_bytes(%e) : (!llvm.ptr) -> i64
    %d = llvm.call @virgl_data(%e) : (!llvm.ptr) -> !llvm.ptr
    // The staged blocks and cleared completion words are write-combining
    // stores: drained before the host can see the submission.
    io.device_fence store_store write_combining
    %q = llvm.call @gpu_submit_3d_timeline(%ctx, %d, %n, %fence, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %queued = arith.cmpi eq, %q, %c0 : i64
    cf.cond_br %queued, ^wait(%fence : i64), ^unsent(%q : i64)
  ^unsent(%ue: i64):
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    cf.br ^out(%ue : i64)
  ^wait(%f: i64):
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    %w = llvm.call @gpu_fence_wait_ctx(%ctx, %c1, %f, %budget) : (i64, i64, i64, i64) -> i64
    %late = arith.cmpi eq, %w, %etime : i64
    cf.cond_br %late, ^abandon, ^out(%w : i64)
  ^abandon:
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    layout.store %f, %sl, @vkc_slot::@pending : i64, !llvm.ptr
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    return %etime : i64
  ^out(%r: i64):
    llvm.call @virgl_reset(%e) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // The bound of a run's wait (vkc_set_wait, else VKC_WAIT).
  func.func private @wait_budget() -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @vkc_wait : !llvm.ptr
    %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %d = layout.constant @VKC_WAIT
    %none = arith.cmpi eq, %v, %c0 : i64
    %r = arith.select %none, %d, %v : i64
    return %r : i64
  }

  // The median of the n (odd, <= 5) values at v (sorted in place).
  func.func private @median(%v: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c1 to %n step %c1 : i64 {
      scf.for %j = %c0 to %i step %c1 : i64 {
        %pj = llvm.getelementptr %v[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pi = llvm.getelementptr %v[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a = llvm.load %pj : !llvm.ptr -> i64
        %b = llvm.load %pi : !llvm.ptr -> i64
        %lo = arith.minsi %a, %b : i64
        %hi = arith.maxsi %a, %b : i64
        llvm.store %lo, %pj : i64, !llvm.ptr
        llvm.store %hi, %pi : i64, !llvm.ptr
      }
    }
    %m = arith.shrui %n, %c1 : i64
    %pm = llvm.getelementptr %v[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r = llvm.load %pm : !llvm.ptr -> i64
    return %r : i64
  }

  // One calibration run in slot 0 of k staged blocks of width 64 (the
  // widest: 8 KiB of packed words each) from src: (nanoseconds, 0 | err).
  func.func private @cal_run(%c: !llvm.ptr, %k: i64, %src: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c1024 = arith.constant 1024 : i64
    %m1 = arith.constant -1 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %sl = layout.addr %c, @vkc::@slot[%c0] : !llvm.ptr
    layout.store %c0, %sl, @vkc_slot::@nblk : i64, !llvm.ptr
    layout.store %c0, %sl, @vkc_slot::@data : i64, !llvm.ptr
    scf.for %j = %c0 to %k step %c1 : i64 {
      %s = func.call @vkc_stage(%c, %c0, %src, %c64, %c1024, %c0, %m1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    }
    // Setup runs wait the default bound, whatever vkc_set_wait says.
    %setupw = layout.constant @VKC_WAIT
    %some = arith.cmpi ne, %k, %c0 : i64
    %r = scf.if %some -> (i64) {
      %x = func.call @run(%c, %c0, %c0, %setupw) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @dispatch(%c, %c0, %c0, %setupw) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    return %dt, %r : i64, i64
  }

  // @submit_ns and @block_ns (header): after two empty runs and one of
  // VKC_CAL blocks to warm the host path up (the first runs pay for
  // first-use work on the host and GPU clock ramp-up), the median of five
  // empty runs and the median of five VKC_CAL-block runs.  0 or -errno.
  func.func private @calibrate(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8192 = arith.constant 8192 : i64
    %enomem = arith.constant -12 : i64
    %pat = arith.constant 90 : i8
    %z = llvm.mlir.zero : !llvm.ptr
    %ncal = layout.constant @VKC_CAL
    %src = llvm.call @alloc(%c8192) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %src, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enomem : i64), ^fill
  ^fill:
    %f = llvm.call @memset(%src, %pat, %c8192) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %w0:2 = func.call @cal_run(%c, %c0, %src) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %w1:2 = func.call @cal_run(%c, %c0, %src) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %w2:2 = func.call @cal_run(%c, %ncal, %src) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
    %e0 = llvm.call @vnl_first(%w0#1, %w1#1) : (i64, i64) -> i64
    %e1 = llvm.call @vnl_first(%e0, %w2#1) : (i64, i64) -> i64
    %ts = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %e2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%err = %e1) -> (i64) : i64 {
      %m:2 = func.call @cal_run(%c, %c0, %src) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %m#0, %p : i64, !llvm.ptr
      %e = llvm.call @vnl_first(%err, %m#1) : (i64, i64) -> i64
      scf.yield %e : i64
    }
    %sub = func.call @median(%ts, %c5) : (!llvm.ptr, i64) -> i64
    %e3 = scf.for %i = %c0 to %c5 step %c1 iter_args(%err = %e2) -> (i64) : i64 {
      %m:2 = func.call @cal_run(%c, %ncal, %src) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64)
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %m#0, %p : i64, !llvm.ptr
      %e = llvm.call @vnl_first(%err, %m#1) : (i64, i64) -> i64
      scf.yield %e : i64
    }
    %run = func.call @median(%ts, %c5) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    %net0 = arith.subi %run, %sub : i64
    %net = arith.maxsi %net0, %c0 : i64
    %blk = arith.divui %net, %ncal : i64
    layout.store %sub, %c, @vkc::@submit_ns : i64, !llvm.ptr
    layout.store %blk, %c, @vkc::@block_ns : i64, !llvm.ptr
    cf.br ^out(%e3 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Makes the context (header), or null.
  func.func private @make() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c22 = arith.constant 22 : i64
    %c12 = arith.constant 12 : i64
    %c40 = arith.constant 40 : i64
    %c127 = arith.constant 127 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c1023 = arith.constant 1023 : i64
    %c4095 = arith.constant 4095 : i64
    %c4096 = arith.constant 4096 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %z8 = arith.constant 0 : i8
    %sz = layout.size @vkc
    %c = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nc = llvm.icmp "eq" %c, %z : !llvm.ptr
    cf.cond_br %nc, ^none, ^parts
  ^parts:
    %gen = llvm.call @gpu_generation() : () -> i64
    layout.store %gen, %c, @vkc::@gen : i64, !llvm.ptr
    %enc = llvm.call @virgl_new(%c4096) : (i64) -> !llvm.ptr
    %lnk44 = layout.addr %c, @vkc::@link : !llvm.ptr
    layout.store %enc, %lnk44, @vn_link::@enc : !llvm.ptr, !llvm.ptr
    layout.store %c1, %lnk44, @vn_link::@next_id : i64, !llvm.ptr
    // Each slot: its command stream, its results' cacheable copy and its
    // region of the buffer.
    %ns = layout.constant @VKC_SLOTS
    %per = layout.constant @VKC_BUF
    %osz = layout.constant @VKC_OUT
    %false = arith.constant false
    %miss = scf.for %k = %c0 to %ns step %c1 iter_args(%m = %false) -> (i1) : i64 {
      %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
      %se = llvm.call @virgl_new(%c4096) : (i64) -> !llvm.ptr
      %so = llvm.call @alloc(%osz) : (i64) -> !llvm.ptr
      %base = arith.muli %k, %per : i64
      layout.store %se, %sl, @vkc_slot::@enc : !llvm.ptr, !llvm.ptr
      layout.store %so, %sl, @vkc_slot::@out : !llvm.ptr, !llvm.ptr
      layout.store %base, %sl, @vkc_slot::@base : i64, !llvm.ptr
      %n1 = llvm.icmp "eq" %se, %z : !llvm.ptr
      %n2 = llvm.icmp "eq" %so, %z : !llvm.ptr
      %n12 = arith.ori %n1, %n2 : i1
      %m1 = arith.ori %m, %n12 : i1
      scf.yield %m1 : i1
    }
    %b0 = llvm.icmp "eq" %enc, %z : !llvm.ptr
    %nomem = arith.ori %b0, %miss : i1
    cf.cond_br %nomem, ^fail, ^open
  ^open:
    %ro = func.call @open(%c) : (!llvm.ptr) -> i64
    %oko = arith.cmpi eq, %ro, %c0 : i64
    cf.cond_br %oko, ^discover, ^fail
  ^discover:
    %pp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rd = func.call @discover(%c, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %okd = arith.cmpi eq, %rd, %c0 : i64
    cf.cond_br %okd, ^name, ^fail
  ^name:
    // The device's name and API version, before later replies reuse the
    // stream.
    %poff = llvm.load %pp : !llvm.ptr -> i64
    %pa = arith.addi %poff, %c12 : i64
    %lnk46 = layout.addr %c, @vkc::@link : !llvm.ptr
    %api = llvm.call @vnl_rd32(%lnk46, %pa) : (!llvm.ptr, i64) -> i64
    %name = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %lnk47 = layout.addr %c, @vkc::@link : !llvm.ptr
    %rm = layout.load %lnk47, @vn_link::@reply : !llvm.ptr -> !llvm.ptr
    %pn = arith.addi %poff, %c40 : i64
    %np = llvm.getelementptr %rm[%pn] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%name, %np, %c255) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %last = llvm.getelementptr %name[255] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %z8, %last : i8, !llvm.ptr
    %rb = func.call @build(%c) : (!llvm.ptr) -> i64
    %okb = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %okb, ^buffer, ^nobuild
  ^nobuild:
    %mb = llvm.mlir.addressof @why_device : !llvm.ptr
    func.call @why(%mb) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^buffer:
    %rm2 = func.call @mapped(%c) : (!llvm.ptr) -> i64
    %okm = arith.cmpi eq, %rm2, %c0 : i64
    cf.cond_br %okm, ^set, ^nobuffer
  ^nobuffer:
    %mm = llvm.mlir.addressof @why_buffer : !llvm.ptr
    func.call @why(%mm) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^set:
    // One descriptor set per slot over its region (binding 0 the
    // descriptors and packed words, binding 1 the results), sent at once.
    %lnk48 = layout.addr %c, @vkc::@link : !llvm.ptr
    %e = llvm.call @vnl_enc(%lnk48) : (!llvm.ptr) -> !llvm.ptr
    %dev = layout.load %lnk48, @vn_link::@device : !llvm.ptr -> i64
    %dsl = layout.load %c, @vkc::@dsl : !llvm.ptr -> i64
    %b = layout.addr %c, @vkc::@buf : !llvm.ptr
    %buf = layout.load %b, @vkr_buf::@buf : !llvm.ptr -> i64
    %insz = layout.constant @VKC_OUT_OFF
    %osz2 = layout.constant @VKC_OUT
    scf.for %k = %c0 to %ns step %c1 : i64 {
      %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
      %set = llvm.call @vnl_oid(%lnk48) : (!llvm.ptr) -> i64
      layout.store %set, %sl, @vkc_slot::@set : i64, !llvm.ptr
      %pool = layout.load %sl, @vkc_slot::@pool : !llvm.ptr -> i64
      %base = layout.load %sl, @vkc_slot::@base : !llvm.ptr -> i64
      %ooff = arith.addi %base, %insz : i64
      llvm.call @vn_allocate_set(%e, %dev, %pool, %dsl, %set) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      llvm.call @vn_write_ssbo(%e, %dev, %set, %c0, %buf, %base, %insz) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      llvm.call @vn_write_ssbo(%e, %dev, %set, %c1, %buf, %ooff, %osz2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    }
    %fs = llvm.call @vnl_flush(%lnk48, %c0) : (!llvm.ptr, i64) -> i64
    %oks = arith.cmpi eq, %fs, %c0 : i64
    cf.cond_br %oks, ^cal, ^nosets
  ^nosets:
    %mst = llvm.mlir.addressof @why_sets : !llvm.ptr
    func.call @why(%mst) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^cal:
    %rc = func.call @calibrate(%c) : (!llvm.ptr) -> i64
    %okc = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %okc, ^report, ^nocal
  ^nocal:
    %mc = llvm.mlir.addressof @why_cal : !llvm.ptr
    func.call @why(%mc) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^report:
    // "store: gpu decode on <name>, Vulkan <a.b.c>, shaderInt64 <0|1>,
    // submit <ns> ns, <ns> ns/block"
    %m0 = llvm.mlir.addressof @msg_on : !llvm.ptr
    %mv = llvm.mlir.addressof @msg_vulkan : !llvm.ptr
    %dot = llvm.mlir.addressof @msg_dot : !llvm.ptr
    %mi = llvm.mlir.addressof @msg_int64 : !llvm.ptr
    %ms = llvm.mlir.addressof @msg_submit : !llvm.ptr
    %mn = llvm.mlir.addressof @msg_ns : !llvm.ptr
    %mk = llvm.mlir.addressof @msg_block : !llvm.ptr
    %maj0 = arith.shrui %api, %c22 : i64
    %maj = arith.andi %maj0, %c127 : i64
    %min0 = arith.shrui %api, %c12 : i64
    %min = arith.andi %min0, %c1023 : i64
    %pat = arith.andi %api, %c4095 : i64
    %i64f = layout.load %c, @vkc::@int64 : !llvm.ptr -> i64
    %sub = layout.load %c, @vkc::@submit_ns : !llvm.ptr -> i64
    %blk = layout.load %c, @vkc::@block_ns : !llvm.ptr -> i64
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    llvm.call @puts(%mv) : (!llvm.ptr) -> ()
    llvm.call @putu64(%maj) : (i64) -> ()
    llvm.call @puts(%dot) : (!llvm.ptr) -> ()
    llvm.call @putu64(%min) : (i64) -> ()
    llvm.call @puts(%dot) : (!llvm.ptr) -> ()
    llvm.call @putu64(%pat) : (i64) -> ()
    llvm.call @puts(%mi) : (!llvm.ptr) -> ()
    llvm.call @putu64(%i64f) : (i64) -> ()
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%sub) : (i64) -> ()
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    llvm.call @putu64(%blk) : (i64) -> ()
    llvm.call @puts(%mk) : (!llvm.ptr) -> ()
    return %c : !llvm.ptr
  ^fail:
    // A run abandoned during setup still owns its slot's stream and
    // region: the record waits in @vkc_parked for the device's next
    // generation.
    %f0 = arith.constant false
    %held = scf.for %k = %c0 to %ns step %c1 iter_args(%h = %f0) -> (i1) : i64 {
      %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
      %pend = layout.load %sl, @vkc_slot::@pending : !llvm.ptr -> i64
      %p = arith.cmpi ne, %pend, %c0 : i64
      %h1 = arith.ori %h, %p : i1
      scf.yield %h1 : i1
    }
    scf.if %held {
      %pk = llvm.mlir.addressof @vkc_parked : !llvm.ptr
      llvm.store %c, %pk {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    } else {
      func.call @teardown(%c) : (!llvm.ptr) -> ()
    }
    cf.br ^none
  ^none:
    return %z : !llvm.ptr
  }

  //===-- API -------------------------------------------------------------===//

  // Retires the current record after a device reset (setup mutex held):
  // it is marked dead under its mutex, so no run starts (vkc_begin
  // refuses it; runs in progress end on their holds), and the record goes
  // with its last holder (vkc_put), here when there is none.
  func.func private @retire(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mu = layout.addr %c, @vkc::@mu : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    layout.store %c1, %c, @vkc::@dead : i64, !llvm.ptr
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    %refs = layout.load %c, @vkc::@refs : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %refs, %c0 : i64
    scf.if %idle {
      func.call @teardown(%c) : (!llvm.ptr) -> ()
    }
    return
  }

  // The context, held until vkc_put: built on first use and again after
  // the device was reset or probed again (gpu_generation changed); null
  // when there is no Venus or its setup failed in this generation.
  func.func @vkc_get() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sp = llvm.mlir.addressof @vkc_state : !llvm.ptr
    %cp = llvm.mlir.addressof @the_vkc : !llvm.ptr
    %tp = llvm.mlir.addressof @vkc_tried : !llvm.ptr
    %pk = llvm.mlir.addressof @vkc_parked : !llvm.ptr
    %mu = llvm.mlir.addressof @vkc_setup : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    %gen = llvm.call @gpu_generation() : () -> i64
    %st = llvm.load %sp {alignment = 8 : i64} : !llvm.ptr -> i64
    %tried = llvm.load %tp {alignment = 8 : i64} : !llvm.ptr -> i64
    %cur = arith.cmpi eq, %tried, %gen : i64
    %untried = arith.cmpi eq, %st, %c0 : i64
    %t1 = arith.constant true
    %stale0 = arith.xori %cur, %t1 : i1
    %again = arith.ori %untried, %stale0 : i1
    scf.if %again {
      // Records of the previous generation: the live one and a parked one.
      %ready = arith.cmpi eq, %st, %c1 : i64
      scf.if %ready {
        %old = llvm.load %cp {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        func.call @retire(%old) : (!llvm.ptr) -> ()
      }
      %pr = llvm.load %pk {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %hp = llvm.icmp "ne" %pr, %z : !llvm.ptr
      %t2 = arith.constant true
      scf.if %hp {
        func.call @teardown(%pr) : (!llvm.ptr) -> ()
        llvm.store %z, %pk {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      }
      %has = llvm.call @gpu_has_venus() : () -> i1
      %c = scf.if %has -> (!llvm.ptr) {
        %m = func.call @make() : () -> !llvm.ptr
        scf.yield %m : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      %made = llvm.icmp "ne" %c, %z : !llvm.ptr
      %ns = arith.select %made, %c1, %c2 : i64
      llvm.store %c, %cp {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      llvm.store %ns, %sp {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %gen, %tp {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %st2 = llvm.load %sp {alignment = 8 : i64} : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %st2, %c1 : i64
    %v = llvm.load %cp {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %r = llvm.select %ok, %v, %z : i1, !llvm.ptr
    scf.if %ok {
      %rf = layout.load %r, @vkc::@refs : !llvm.ptr -> i64
      %rf1 = arith.addi %rf, %c1 : i64
      layout.store %rf1, %r, @vkc::@refs : i64, !llvm.ptr
    }
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    return %r : !llvm.ptr
  }
  // Drops a vkc_get hold (c may be null); the last holder of a retired
  // record frees it.
  func.func @vkc_put(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %c, %z : !llvm.ptr
    scf.if %has {
      %mu = llvm.mlir.addressof @vkc_setup : !llvm.ptr
      llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
      %rf = layout.load %c, @vkc::@refs : !llvm.ptr -> i64
      %rf1 = arith.subi %rf, %c1 : i64
      layout.store %rf1, %c, @vkc::@refs : i64, !llvm.ptr
      %d = layout.load %c, @vkc::@dead : !llvm.ptr -> i64
      %dead = arith.cmpi ne, %d, %c0 : i64
      %last = arith.cmpi eq, %rf1, %c0 : i64
      %free = arith.andi %dead, %last : i1
      scf.if %free {
        %t = arith.constant true
        func.call @teardown(%c) : (!llvm.ptr) -> ()
      }
      llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    }
    return
  }
  // Slots no run uses whose abandoned run's fence has signalled (or
  // failed) are free again: their streams reset (context mutex held).
  func.func private @reap(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %etime = arith.constant -110 : i64
    %lnk = layout.addr %c, @vkc::@link : !llvm.ptr
    %ctx = layout.load %lnk, @vn_link::@ctx : !llvm.ptr -> i64
    %ns = layout.constant @VKC_SLOTS
    scf.for %k = %c0 to %ns step %c1 : i64 {
      %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
      %u = layout.load %sl, @vkc_slot::@users : !llvm.ptr -> i64
      %pend = layout.load %sl, @vkc_slot::@pending : !llvm.ptr -> i64
      %unused = arith.cmpi eq, %u, %c0 : i64
      %held = arith.cmpi ne, %pend, %c0 : i64
      %look = arith.andi %unused, %held : i1
      scf.if %look {
        %w = llvm.call @gpu_fence_wait_ctx(%ctx, %c1, %pend, %c0) : (i64, i64, i64, i64) -> i64
        %done = arith.cmpi ne, %w, %etime : i64
        scf.if %done {
          %e = layout.load %sl, @vkc_slot::@enc : !llvm.ptr -> !llvm.ptr
          llvm.call @virgl_reset(%e) : (!llvm.ptr) -> ()
          layout.store %c0, %sl, @vkc_slot::@pending : i64, !llvm.ptr
        }
      }
    }
    return
  }

  // The first slot no run uses and no abandoned run holds, or -1; with
  // none, a slot a run uses (round robin from @rr), or -1 (context mutex
  // held).  Returns (free, busy).
  func.func private @pick(%c: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %ns = layout.constant @VKC_SLOTS
    %rr = layout.load %c, @vkc::@rr : !llvm.ptr -> i64
    %res:2 = scf.for %i = %c0 to %ns step %c1 iter_args(%f = %m1, %b = %m1) -> (i64, i64) : i64 {
      %j = arith.addi %rr, %i : i64
      %k = arith.remui %j, %ns : i64
      %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
      %u = layout.load %sl, @vkc_slot::@users : !llvm.ptr -> i64
      %pend = layout.load %sl, @vkc_slot::@pending : !llvm.ptr -> i64
      %unused = arith.cmpi eq, %u, %c0 : i64
      %clear = arith.cmpi eq, %pend, %c0 : i64
      %free = arith.andi %unused, %clear : i1
      %nof = arith.cmpi slt, %f, %c0 : i64
      %takef = arith.andi %free, %nof : i1
      %f1 = arith.select %takef, %k, %f : i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %nob = arith.cmpi slt, %b, %c0 : i64
      %takeb = arith.andi %used, %nob : i1
      %b1 = arith.select %takeb, %k, %b : i64
      scf.yield %f1, %b1 : i64, i64
    }
    %rr1 = arith.addi %rr, %c1 : i64
    layout.store %rr1, %c, @vkc::@rr : i64, !llvm.ptr
    return %res#0, %res#1 : i64, i64
  }

  // A run slot of c, nothing staged: its index k, -ENODEV (c was retired
  // after a device reset) or -EBUSY (abandoned runs whose fences have not
  // signalled hold every slot no run uses: decode on the CPU).  With every
  // slot in use by runs, waits for one of them to end.
  func.func @vkc_begin(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %ebusy = arith.constant -16 : i64
    %mu = layout.addr %c, @vkc::@mu : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    cf.br ^look
  ^look:
    %d = layout.load %c, @vkc::@dead : !llvm.ptr -> i64
    %dead = arith.cmpi ne, %d, %c0 : i64
    cf.cond_br %dead, ^out(%enodev : i64), ^reap
  ^reap:
    func.call @reap(%c) : (!llvm.ptr) -> ()
    %p:2 = func.call @pick(%c) : (!llvm.ptr) -> (i64, i64)
    %hasf = arith.cmpi sge, %p#0, %c0 : i64
    cf.cond_br %hasf, ^take(%p#0 : i64), ^busy(%p#1 : i64)
  ^busy(%w: i64):
    %hasb = arith.cmpi sge, %w, %c0 : i64
    cf.cond_br %hasb, ^wait(%w : i64), ^out(%ebusy : i64)
  ^wait(%k: i64):
    // Queue behind the run in slot k, then look again.
    %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
    %smu = layout.addr %sl, @vkc_slot::@mu : !llvm.ptr
    %u = layout.load %sl, @vkc_slot::@users : !llvm.ptr -> i64
    %u1 = arith.addi %u, %c1 : i64
    layout.store %u1, %sl, @vkc_slot::@users : i64, !llvm.ptr
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    llvm.call @mutex_lock(%smu) : (!llvm.ptr) -> ()
    llvm.call @mutex_unlock(%smu) : (!llvm.ptr) -> ()
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    %v = layout.load %sl, @vkc_slot::@users : !llvm.ptr -> i64
    %v1 = arith.subi %v, %c1 : i64
    layout.store %v1, %sl, @vkc_slot::@users : i64, !llvm.ptr
    cf.br ^look
  ^take(%t: i64):
    // No run holds or waits for the slot's mutex: it is free.
    %ts = layout.addr %c, @vkc::@slot[%t] : !llvm.ptr
    %tmu = layout.addr %ts, @vkc_slot::@mu : !llvm.ptr
    layout.store %c1, %ts, @vkc_slot::@users : i64, !llvm.ptr
    llvm.call @mutex_lock(%tmu) : (!llvm.ptr) -> ()
    layout.store %c0, %ts, @vkc_slot::@nblk : i64, !llvm.ptr
    layout.store %c0, %ts, @vkc_slot::@data : i64, !llvm.ptr
    cf.br ^out(%t : i64)
  ^out(%r: i64):
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // Ends the run in slot k (vkc_begin's).
  func.func @vkc_end(%c: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %mu = layout.addr %c, @vkc::@mu : !llvm.ptr
    %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
    %smu = layout.addr %sl, @vkc_slot::@mu : !llvm.ptr
    llvm.call @mutex_lock(%mu) : (!llvm.ptr) -> ()
    %u = layout.load %sl, @vkc_slot::@users : !llvm.ptr -> i64
    %u1 = arith.subi %u, %c1 : i64
    layout.store %u1, %sl, @vkc_slot::@users : i64, !llvm.ptr
    llvm.call @mutex_unlock(%smu) : (!llvm.ptr) -> ()
    llvm.call @mutex_unlock(%mu) : (!llvm.ptr) -> ()
    return
  }
  // The bound of a run's wait in ns (0: VKC_WAIT); the previous bound.
  func.func @vkc_set_wait(%ns: i64) -> i64 {
    %g = llvm.mlir.addressof @vkc_wait : !llvm.ptr
    %old = llvm.atomicrmw xchg %g, %ns acq_rel : !llvm.ptr, i64
    return %old : i64
  }
  // Stages one block in slot k's region (its descriptor and packed
  // words, write-combining stores); no lock: the slot is the caller's.
  func.func @vkc_stage(%c: !llvm.ptr, %slot: i64, %packed: !llvm.ptr, %w: i64, %n: i64, %clo: i64, %chi: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %sl = layout.addr %c, @vkc::@slot[%slot] : !llvm.ptr
    %k = layout.load %sl, @vkc_slot::@nblk : !llvm.ptr -> i64
    %d = layout.load %sl, @vkc_slot::@data : !llvm.ptr -> i64
    %bytes = arith.muli %w, %c128 : i64
    %end = arith.addi %d, %bytes : i64
    %kmax = layout.constant @VKC_BLOCKS
    %dmax = layout.constant @VKC_DATA
    %rk = arith.cmpi ult, %k, %kmax : i64
    %rd = arith.cmpi ule, %end, %dmax : i64
    %room = arith.andi %rk, %rd : i1
    %r = scf.if %room -> (i64) {
      %b = layout.addr %c, @vkc::@buf : !llvm.ptr
      %map0 = layout.load %b, @vkr_buf::@map : !llvm.ptr -> !llvm.ptr
      %base = layout.load %sl, @vkc_slot::@base : !llvm.ptr -> i64
      %map = llvm.getelementptr %map0[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dbase = layout.constant @VKC_DESC
      %dsz = layout.constant @VKC_DESC_SIZE
      %doff = arith.addi %dbase, %d : i64
      %dst = llvm.getelementptr %map[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp = llvm.call @memcpy(%dst, %packed, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ko = arith.muli %k, %dsz : i64
      %dp = llvm.getelementptr %map[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %widx = arith.shrui %doff, %c3 : i64
      %w32 = arith.trunci %widx : i64 to i32
      %ww = arith.trunci %w : i64 to i32
      %nn = arith.trunci %n : i64 to i32
      %z32 = arith.constant 0 : i32
      %q0 = llvm.getelementptr %dp[0] : (!llvm.ptr) -> !llvm.ptr, i32
      %q1 = llvm.getelementptr %dp[1] : (!llvm.ptr) -> !llvm.ptr, i32
      %q2 = llvm.getelementptr %dp[2] : (!llvm.ptr) -> !llvm.ptr, i32
      %q3 = llvm.getelementptr %dp[3] : (!llvm.ptr) -> !llvm.ptr, i32
      %q4 = llvm.getelementptr %dp[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %q6 = llvm.getelementptr %dp[3] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %w32, %q0 : i32, !llvm.ptr
      llvm.store %ww, %q1 : i32, !llvm.ptr
      llvm.store %nn, %q2 : i32, !llvm.ptr
      llvm.store %z32, %q3 : i32, !llvm.ptr
      llvm.store %clo, %q4 : i64, !llvm.ptr
      llvm.store %chi, %q6 : i64, !llvm.ptr
      %k1 = arith.addi %k, %c1 : i64
      layout.store %k1, %sl, @vkc_slot::@nblk : i64, !llvm.ptr
      layout.store %end, %sl, @vkc_slot::@data : i64, !llvm.ptr
      scf.yield %k : i64
    } else {
      scf.yield %enospc : i64
    }
    return %r : i64
  }

  func.func @vkc_run(%c: !llvm.ptr, %k: i64, %op: i64) -> i64 {
    %b = func.call @wait_budget() : () -> i64
    %r = func.call @run(%c, %k, %op, %b) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }
  func.func private @run(%c: !llvm.ptr, %slot: i64, %op: i64, %budget: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %eio = arith.constant -5 : i64
    %z8 = arith.constant 0 : i8
    %sl = layout.addr %c, @vkc::@slot[%slot] : !llvm.ptr
    %k = layout.load %sl, @vkc_slot::@nblk : !llvm.ptr -> i64
    %some = arith.cmpi ne, %k, %c0 : i64
    %r = scf.if %some -> (i64) {
      %b = layout.addr %c, @vkc::@buf : !llvm.ptr
      %map = layout.load %b, @vkr_buf::@map : !llvm.ptr -> !llvm.ptr
      %base = layout.load %sl, @vkc_slot::@base : !llvm.ptr -> i64
      %region = llvm.getelementptr %map[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mode = llvm.getelementptr %region[3] : (!llvm.ptr) -> !llvm.ptr, i32
      %op32 = arith.trunci %op : i64 to i32
      llvm.store %op32, %mode : i32, !llvm.ptr
      %ooff = layout.constant @VKC_OUT_OFF
      %res = llvm.getelementptr %region[%ooff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %scan = arith.cmpi ne, %op, %c1 : i64
      %sum = arith.cmpi ne, %op, %c0 : i64
      %bitmap = arith.select %scan, %c128, %c0 : i64
      %total = arith.select %sum, %c8, %c0 : i64
      %stride = arith.addi %bitmap, %total : i64
      %payload = arith.muli %k, %stride : i64
      %stamps = llvm.getelementptr %res[%payload] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bytes = arith.muli %k, %c4 : i64
      %clear = llvm.call @memset(%stamps, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %d = func.call @dispatch(%c, %slot, %k, %budget) : (!llvm.ptr, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %d, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %out = layout.load %sl, @vkc_slot::@out : !llvm.ptr -> !llvm.ptr
        %n = arith.addi %payload, %bytes : i64
        %cp = llvm.call @memcpy(%out, %res, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %done = llvm.getelementptr %out[%payload] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bad = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %p = llvm.getelementptr %done[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %v32 = llvm.load %p : !llvm.ptr -> i32
          %v = arith.extui %v32 : i32 to i64
          %want = arith.addi %i, %c1 : i64
          %miss = arith.cmpi ne, %v, %want : i64
          %e = arith.select %miss, %eio, %acc : i64
          scf.yield %e : i64
        }
        scf.yield %bad : i64
      } else {
        scf.yield %d : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @vkc_result(%c: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %sl = layout.addr %c, @vkc::@slot[%k] : !llvm.ptr
    %out = layout.load %sl, @vkc_slot::@out : !llvm.ptr -> !llvm.ptr
    return %out : !llvm.ptr
  }

  func.func @vkc_stat(%c: !llvm.ptr, %k: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = layout.load %c, @vkc::@submit_ns : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 1 {
      %v = layout.load %c, @vkc::@block_ns : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = layout.load %c, @vkc::@int64 : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    default {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
