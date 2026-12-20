// virtio-gpu driver (virtio 1.2 §5.7): the 2D command set, the 3D (virgl)
// commands, blob resources and the cursor queue.  One owner for the
// device: gpu_probe binds the first GPU, creates the control queue (0) and
// the cursor queue (1), maps the host-visible shared-memory region,
// reads the display layout, the EDID and (with 3D) the capability sets,
// and reports scanout 0's mode.  The driver does not
// draw: what scanout 0 shows belongs to the renderer (render/compositor.mlir
// owns the display surface).
//
// Wire format (§5.7.6.7): every field is little-endian; every request
// starts with the 24-byte struct virtio_gpu_ctrl_hdr {le32 type, le32
// flags, le64 fence_id, le32 ctx_id, u8 ring_idx, u8 padding[3]}.  Every
// control request carries a device-writable response whose header type is
// checked: RESP_OK_NODATA 0x1100, OK_DISPLAY_INFO 0x1101, OK_CAPSET_INFO
// 0x1102, OK_EDID 0x1104; errors 0x1200 (UNSPEC), 0x1201 (OUT_OF_MEMORY),
// 0x1202 (INVALID_SCANOUT_ID), 0x1203 (INVALID_RESOURCE_ID), 0x1204
// (INVALID_CONTEXT_ID), 0x1205 (INVALID_PARAMETER).  A request with
// VIRTIO_GPU_FLAG_FENCE (bit 0) is answered only after the device finished
// it, and the response must echo the flag and the fence id (§5.7.6.7);
// a response that does not is reported as -EIO.
//
// Features: VIRTIO_GPU_F_VIRGL (0), _EDID (1), _RESOURCE_BLOB (3) and
// _CONTEXT_INIT (4) are accepted when offered.  With EDID the probe
// fetches scanout 0's EDID (GET_EDID); with VIRGL the capability sets
// named by num_capsets are queried, printed and kept (GET_CAPSET_INFO).
// The 3D commands serve render/gpurender.mlir, which encodes virgl
// streams (render/virgl.mlir).
//
// Display changes (§5.7.4): the probe installs a configuration-change
// callback before DRIVER_OK.  It runs in interrupt context (MSI-X entry
// 0), reads events_read and, when VIRTIO_GPU_EVENT_DISPLAY (bit 0) is set,
// writes that bit to events_clear, marks a display change pending and
// wakes the display task (io class, spawned by a successful probe, stopped
// and joined by gpu_remove).  The task re-runs GET_DISPLAY_INFO (the cached
// layout), bumps the display generation, prints
//   virtio-gpu: display 0 WxH        (or "virtio-gpu: display 0 disabled")
// and calls the display listener fn(ctx, generation) with the listener
// lock held (fn must not block; registration waits for a running call).
// Before the listener it posts scanout 0's change on the event bus
// (core/evbus.mlir): EV_DISPLAY_CONNECTED (a = 0, b = 1 enabled, 0
// disabled) when it was enabled or disabled, EV_DISPLAY_RESIZED (a =
// width, b = height) when it is enabled at another size than last seen
// (the probe records the first layout without posting).
// Changes arriving while the task works merge into one more refresh.  A
// failed GET_DISPLAY_INFO is reported and leaves the generation as it was.
// The cached layout is copied under a lock, so gpu_display never returns
// a half-updated mode.
//
// Raw commands (response type, or a negative errno from the transport;
// -ENODEV without a device, -ENOMEM when a request buffer cannot be
// allocated):
//   gpu_get_display_info()                      fills the cached layout
//   gpu_get_edid(scanout, resp)                 resp: 1056-byte resp_edid
//   gpu_get_capset_info(index, resp)            resp: 40-byte capset info
//   gpu_resource_create_2d(id, format, w, h)
//   gpu_resource_unref(id)
//   gpu_resource_attach_backing(id, entries, n) entries: n x {ptr, i64 len}
//   gpu_resource_detach_backing(id)
//   gpu_set_scanout(scanout, id, x, y, w, h)    id 0 disables the scanout
//   gpu_transfer_to_host_2d(id, x, y, w, h, offset, fence)  fence 0: none
//   gpu_resource_flush(id, x, y, w, h, fence)
//   gpu_status(type, expected) -> 0 | -errno    response type to errno:
//       expected -> 0, negative passes through, 0x1201 -ENOMEM,
//       0x1202..0x1205 -EINVAL, anything else -EIO
//   gpu_resource_id() -> fresh resource id      gpu_fence_next() -> fence id
//   gpu_ctx_id() -> fresh 3D context id (one id space for every renderer)
//
// 3D, blob and cursor commands (VIRTIO_GPU_F_VIRGL, _RESOURCE_BLOB,
// _CONTEXT_INIT; spec §7.4, §9.1, §16.2-16.5):
//   gpu_has_3d() -> i1                VIRGL negotiated with a VIRGL/VIRGL2
//       capset;  gpu_capset_find(id, &ver, &size) -> 0|-ENOENT
//   gpu_has_venus() -> i1             a Venus (Vulkan) context can be made:
//       VIRGL, RESOURCE_BLOB and CONTEXT_INIT negotiated, the VENUS capset
//       (4) offered, a host-visible region mapped
//   gpu_2d_display() -> i1            the 2D commands reach a display
//       (false for virtio-gpu-rutabaga with only the cross-domain context,
//       whose display is a Wayland window: render/wayland.mlir)
//   gpu_has_cross_domain() -> i1      a cross-domain context can be made:
//       RESOURCE_BLOB and CONTEXT_INIT negotiated, the CROSS_DOMAIN capset
//       (5) offered, a host-visible region mapped
//   gpu_get_capset(id, version, out, len)        GET_CAPSET (0x0109)
//   gpu_ctx_create(ctx, capset, name, nlen)      CTX_CREATE: context_init
//       = capset with CONTEXT_INIT;  gpu_ctx_destroy(ctx)
//   gpu_ctx_attach_resource(ctx, id) / gpu_ctx_detach_resource(ctx, id)
//   gpu_resource_create_3d(id, target, format, bind, w, h)
//   gpu_transfer_to_host_3d / gpu_transfer_from_host_3d(ctx, id, x, y, w,
//       h, offset, stride, fence)               2D box at level 0
//   gpu_submit_3d(ctx, stream, len, fence, ring)  SUBMIT_3D, waited for
//       (with a fence: until the host signalled it; the fence then counts
//       as retired)
//   gpu_submit_3d_async(ctx, stream, len, fence, ring, owned) -> 0|err
//       queued with fence (> 0) and not waited for; the control queue's
//       completion callback retires it.  ring >= 0: a context fence of
//       that timeline (VIRTIO_GPU_FLAG_INFO_RING_IDX; Venus: ring 0 is
//       the context's CPU timeline, a queue bound to ring n signals after
//       its work), ring < 0: the device-global fence (virgl)
//   gpu_fence_retired() -> the retired fence: every asynchronous request
//       with a fence up to it completed.  Context timelines complete out
//       of fence order, so this is the low-water mark below the oldest
//       fence in flight (GPU_INFLIGHT slots: -ENOSPC from
//       gpu_submit_3d_async when all are busy), capped by the largest
//       completed fence;
//   gpu_fence_wait(fence) -> 0|-ETIMEDOUT|-EBUSY (all
//       GPU_WAITERS waiter slots taken)
//   gpu_submit_3d_timeline(ctx, stream, len, fence, ring) -> 0|err
//       queued with a context fence (> 0) of timeline (ctx, ring >= 0),
//       holding no in-flight slot (it never holds back gpu_fence_retired);
//       the timeline's largest completed fence is tracked per context and
//       ring (@gpu_tline: a timeline signals in fence order, §5.7.6.7;
//       gpu_ctx_destroy drops its timelines)
//   gpu_fence_wait_ctx(ctx, ring, fence, timeout_ns) -> 0 | the
//       request's -errno | -ETIMEDOUT (timeout 0: a poll) | -EBUSY.
//       Waiting is bounded and abandons nothing: no device reset, the
//       request stays queued.  Up to GPU_WAITERS tasks wait at once, each
//       for the retired fence or for its own timeline
//   gpu_generation() -> changes whenever the device was reset or probed
//       again (the host may have dropped every context and resource)
//   gpu_reset() -> 0|-ENODEV|-EIO   reset the device (shell `gpu reset`).
//       After any reset (this one, or the recovery of a timed-out
//       request) the resources made before are dead (gpu_resource_live
//       false, gpu_surface_live false: their owners free their memory
//       without requests), the context timelines are dropped and a
//       display change is reported to the display listener
//   gpu_resource_live(id) -> i1    id was made on the device as it is now
//   gpu_submit_3d_notify(ctx, stream, len, fence, ring, fn, arg) -> 0|err
//       queued with a context fence (> 0) of timeline ring (>= 0); when
//       the device answers, fn(arg, err) runs in interrupt context.  It
//       holds no in-flight slot and leaves gpu_fence_retired alone (a
//       cross-domain channel poll stays unsignalled until the host has
//       something to say)
//   gpu_async_error() -> the first asynchronous failure (cleared)
//   gpu_resource_create_blob(id, ctx, blob_mem, flags, blob_id, size,
//       entries, n)                              RESOURCE_CREATE_BLOB
//   gpu_resource_map_blob(id, ctx, offset, &map_info) / _unmap_blob(id,
//       ctx)                                     place a HOST3D blob in the
//       host-visible region (mapped write-combining at probe: gpu_hostmem)
//   gpu_hostmem(&len) -> va|null
//   gpu_hostmem_alloc(size) -> offset | -ENOSPC | -ENODEV   first fit of
//       whole GPU_HM_GRANULE (64 KiB) granules of the region (a bitmap
//       under a lock, O(granules)): every MAP_BLOB offset comes from here,
//       so the blobs of different renderers never overlap;
//       gpu_hostmem_free(offset, size)
//   gpu_surface_create_3d(w, h, ctx, out) -> 0|err   a render-target
//       surface of ctx (below)
//   gpu_surface_create_blob(w, h, stride, size, ctx, blob_id, out) ->
//       0|err   a blob surface (below)
// The cursor queue (1) carries UPDATE_CURSOR / MOVE_CURSOR (no response;
// the used buffer is the completion):
//   gpu_cursor_image(px) -> resource id|err      64 x 64 B8G8R8A8 image
//       backed by px (kept allocated while the resource exists)
//   gpu_cursor_update(scanout, id, x, y, hot_x, hot_y) -> 0|err  (id 0
//       hides the cursor);  gpu_cursor_move(scanout, x, y) -> 0|err
// Removal (gpu_remove, io/device.mlir device_remove): the device is
// closed, the control queue unpublished (requests answer -ENODEV,
// gpu_available false, gpu_display -ENODEV), the display task stopped
// (stop flag, its wait object signalled) and joined, the requests inside
// drained (counted, io/drvusers.mlir), every backing mapping unmapped and
// freed, scanout tracking and the cached layout cleared; then the loss is
// reported to the display listener as a display change (next generation)
// and "virtio-gpu: removed" is printed.  Surfaces of the removed device
// stay their owners': gpu_surface_live is false for them and
// gpu_surface_destroy only frees their memory.  The listener stays
// registered: the next probe has its display task report the new
// device's layout as a display change first, so the renderer finds the
// re-added GPU and rebuilds its surfaces on it.
//
// Device state:
//   gpu_probe(pci) -> 0|err     -EBUSY for a second GPU
//   gpu_remove(pci) -> 0|-ENODEV   release the bound GPU pci (above);
//       -ENODEV when pci is not the bound GPU
//   gpu_available() -> i1       gpu_features() -> negotiated feature bits
//   gpu_num_scanouts() -> n     gpu_num_capsets() -> n
//   gpu_display(scanout, out) -> 1 enabled | 0 disabled | -EINVAL|-ENODEV;
//       out: {u32 x, y, width, height} from the last GET_DISPLAY_INFO
//   gpu_display_gen() -> display changes processed (0 until the first)
//   gpu_display_listen(fn, ctx) -> 0 | -EBUSY   the one display listener
//       fn(ctx, generation) (above); fn null removes it, and once that
//       returns no call is running.  -EBUSY while another one is set
//   gpu_edid() -> ptr, gpu_edid_size() -> bytes (0 without VIRTIO_GPU_F_EDID)
//
// Surfaces (the renderer's API).  A surface is a B8G8R8X8_UNORM (format 2)
// host resource backed by one contiguous guest buffer (one backing entry,
// one DMA mapping); the renderer presents it with the raw commands
// (TRANSFER_TO_HOST_2D, SET_SCANOUT, fenced RESOURCE_FLUSH).  Object:
// @gpu_surface (guest/layout/gpu.mlir; also the wire records).
//   gpu_surface_create(w, h, out) -> 0|err      *out = surface
//   gpu_surface_scanout(s, scanout) -> 0|err    SET_SCANOUT (blob surfaces:
//       SET_SCANOUT_BLOB) of the whole surface; the surface it replaces
//       there is no longer on a scanout (a surface is tracked on the
//       scanout it was last shown on)
//   gpu_surface_destroy(s) -> 0|err              scanout off (when still
//       shown), DETACH_BACKING (blob surfaces: UNMAP_BLOB, granules
//       returned), UNREF, memory freed; when the device
//       refuses the detach the pixels stay allocated (the host may still
//       read them) and the error returns; a surface that is not live
//       (gpu_remove) has its memory freed without a request
//   gpu_surface_create_blob(w, h, stride, size, ctx, blob_id, out) -> 0|err
//       a scanout surface whose host resource is the HOST3D blob blob_id
//       of context ctx (a Venus VkDeviceMemory exported as a dma-buf),
//       RESOURCE_CREATE_BLOB (MAPPABLE | SHAREABLE) of size bytes, mapped
//       into granules of its own (gpu_hostmem_alloc) and shown with
//       SET_SCANOUT_BLOB (B8G8R8X8, rows of stride bytes); its pixels are
//       a guest buffer of the same rows, the map the host's
//   gpu_surface_pixels/stride/id/width/height/map(s)   (map: null but for
//       blob surfaces)
//   gpu_surface_live(s) -> i1   s was created on the bound GPU (false after
//       gpu_remove, also once another GPU is bound)
// The caller serialises operations on one surface; scanout tracking and
// the cached display layout have their own locks.
module {
  llvm.mlir.global internal constant @msg_scanout("gpu: scanout \00")
  llvm.mlir.global internal constant @msg_x("x\00")
  llvm.mlir.global internal constant @msg_noscan("gpu: scanout 0 disabled\0A\00")
  llvm.mlir.global internal constant @msg_fail("gpu: setup failed, error \00")
  llvm.mlir.global internal constant @msg_display("virtio-gpu: display 0 \00")
  llvm.mlir.global internal constant @msg_display_off("virtio-gpu: display 0 disabled\0A\00")
  llvm.mlir.global internal constant @msg_display_err("virtio-gpu: display info failed, error \00")
  llvm.mlir.global internal constant @msg_edid("gpu: edid bytes \00")
  llvm.mlir.global internal constant @msg_capset("gpu: capset id \00")
  llvm.mlir.global internal constant @msg_ver(" version \00")
  llvm.mlir.global internal constant @msg_size(" size \00")
  llvm.mlir.global internal constant @msg_hostmem("gpu: host-visible window \00")
  llvm.mlir.global internal constant @msg_wc(" WC\0A\00")
  llvm.mlir.global internal constant @msg_cleanup("gpu: cleanup failed, error \00")
  llvm.mlir.global internal @gpu_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @gpu_ctrlq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @gpu_cursorq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @gpu_hostmem_va() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @gpu_hostmem_len(0 : i64) {alignment = 8 : i64} : i64
  // Capability sets found at probe (@gpu_capset each).
  llvm.mlir.global internal @gpu_capsets(dense<0> : tensor<192xi8>) {alignment = 8 : i64} : !llvm.array<192 x i8>
  // Fences: largest completed asynchronous fence, the fences in flight
  // (@GPU_INFLIGHT slots, 0 free), the first async failure, the context
  // timelines (@GPU_TIMELINES @gpu_tline) and the waiters (@GPU_WAITERS
  // @gpu_fwait).  Probes of a device so far (gpu_generation).
  llvm.mlir.global internal @gpu_fence_done(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_inflight(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @gpu_async_err(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_tlines(dense<0> : tensor<32xi64>) {alignment = 8 : i64} : !llvm.array<32 x i64>
  llvm.mlir.global internal @gpu_waiters(dense<0> : tensor<128xi64>) {alignment = 8 : i64} : !llvm.array<128 x i64>
  llvm.mlir.global internal @gpu_probes(0 : i64) {alignment = 8 : i64} : i64
  // Device resets the driver has already accounted for (after_reset).
  llvm.mlir.global internal @gpu_resets_seen(0 : i64) {alignment = 8 : i64} : i64
  // Backing records of attached resources by resource id (@xarray,
  // gpu_backing_lock).
  llvm.mlir.global internal @gpu_backings(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal @gpu_backing_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_feat(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_nscan(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_ncapsets(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_next_res(1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_next_fence(1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_next_ctx(1 : i64) {alignment = 8 : i64} : i64
  // Host-visible granules in use (bit k: granule k, GPU_HM_GRANULE bytes)
  // under @gpu_hm_lock.
  llvm.mlir.global internal @gpu_hm_map(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @gpu_hm_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_edid_len(0 : i64) {alignment = 8 : i64} : i64
  // @gpu_pmodes: 16 x virtio_gpu_display_one {rect r; le32 enabled; le32
  // flags}, copied in and out under @gpu_pmodes_lock.
  llvm.mlir.global internal @gpu_pmodes(dense<0> : tensor<384xi8>) {alignment = 8 : i64} : !llvm.array<384 x i8>
  llvm.mlir.global internal @gpu_pmodes_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_edid_buf(dense<0> : tensor<1024xi8>) {alignment = 8 : i64} : !llvm.array<1024 x i8>
  // Surface shown on each scanout (null: none of ours), under
  // @gpu_scan_lock; @gpu_surface::@scanout of a surface s is n exactly
  // when slot n holds s.
  llvm.mlir.global internal @gpu_shown(dense<0> : tensor<16xi64>) {alignment = 8 : i64} : !llvm.array<16 x i64>
  llvm.mlir.global internal @gpu_scan_lock(0 : i64) {alignment = 8 : i64} : i64
  // Display changes: pending flag (set by the configuration callback), the
  // display task's wait object, the task, the generation and the listener
  // {fn, ctx} under @gpu_listen_lock.
  llvm.mlir.global internal @gpu_disp_pending(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_disp_wait(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @gpu_disp_task() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @gpu_disp_gen(0 : i64) {alignment = 8 : i64} : i64
  // Scanout 0 as last reported on the event bus: enabled, width, height
  // (written by the probe's setup and then only by the display task).
  llvm.mlir.global internal @gpu_seen(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  // The display task's stop flag (gpu_remove); a device was removed since
  // the last probe (the next one reports a display change); the first
  // resource id of the bound device (older surfaces are dead); the callers
  // inside the request paths (io/drvusers.mlir).
  llvm.mlir.global internal @gpu_disp_stop(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_lost(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_first_res(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_users(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_removed("virtio-gpu: removed\0A\00")
  llvm.mlir.global internal @gpu_listen_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @gpu_listen_fn() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @gpu_listen_ctx() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_shm_map(!llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_write32(!llvm.ptr, i64, i64)
  llvm.func @virtio_set_config_cb(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @virtio_reset(!llvm.ptr) -> i64
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_kick(!llvm.ptr)
  llvm.func @vq_wait(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @vq_wait_unstolen(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @vq_waiter_init(!llvm.ptr)
  llvm.func @vq_waiter_complete(!llvm.ptr, i64)
  llvm.func @vq_waiter_result(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @grp_alloc_zeroed(i64, i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @xa_store(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @xa_erase(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @xa_find(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @xa_destroy(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @dma_unmap_sg(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  //===-- helpers -------------------------------------------------------===//

  func.func private @free_nn(%p: !llvm.ptr) {
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %p, %n_z : !llvm.ptr
    scf.if %n {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func private @load_q(%g: !llvm.ptr) -> !llvm.ptr {
    %q = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %q : !llvm.ptr
  }

  //===-- requests ------------------------------------------------------===//

  // One chain on q: cmd (device-readable), an optional second readable
  // buffer, an optional device-writable response.  Used length or err.
  func.func private @request(%q: !llvm.ptr, %cmd: !llvm.ptr, %cmdlen: i64, %extra: !llvm.ptr, %extralen: i64, %resp: !llvm.ptr, %resplen: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %second = arith.constant 1000000000 : i64
    %c3 = arith.constant 3 : i64
    %esz = layout.size @sg
    %sgb = arith.muli %c3, %esz : i64
    %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%sg, %c0, %cmd, %cmdlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %nox_z = llvm.mlir.zero : !llvm.ptr
    %nox = llvm.icmp "eq" %extra, %nox_z : !llvm.ptr
    %nout = arith.select %nox, %c1, %c2 : i64
    scf.if %nox {
    } else {
      func.call @sg_set(%sg, %c1, %extra, %extralen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %hasr = arith.cmpi ne, %resplen, %c0 : i64
    %nin = arith.select %hasr, %c1, %c0 : i64
    scf.if %hasr {
      func.call @sg_set(%sg, %nout, %resp, %resplen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %got = llvm.call @vq_call(%q, %sg, %nout, %nin, %timeout) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    return %got : i64
  }

  // Control request: response type, or err.  A response shorter than the
  // header, or a fenced request whose response does not echo the fence,
  // is -EIO.  The device answers the control queue in order on the thread
  // that also runs virglrenderer (QEMU's main loop: EGL set-up, queued 3D
  // streams and their shader compilation), so a plain command may wait
  // behind seconds of host GPU work: 10 s before the device is reset.
  // A fenced 3D stream is answered once the host GPU ran it, which also
  // fits that budget.
  func.func private @ctrl(%cmd: !llvm.ptr, %cmdlen: i64, %extra: !llvm.ptr, %extralen: i64, %resp: !llvm.ptr, %resplen: i64) -> i64 {
    %timeout = arith.constant 10000000000 : i64
    %drv_u = llvm.mlir.addressof @gpu_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %enodev = arith.constant -19 : i64
    %gq = llvm.mlir.addressof @gpu_ctrlq : !llvm.ptr
    %q = func.call @load_q(%gq) : (!llvm.ptr) -> !llvm.ptr
    %noq_z = llvm.mlir.zero : !llvm.ptr
    %noq = llvm.icmp "eq" %q, %noq_z : !llvm.ptr
    cf.cond_br %noq, ^nodev, ^go
  ^nodev:
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %enodev : i64
  ^go:
    %got = func.call @request(%q, %cmd, %cmdlen, %extra, %extralen, %resp, %resplen, %timeout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %err = arith.cmpi slt, %got, %c0 : i64
    cf.cond_br %err, ^fail(%got : i64), ^len
  ^len:
    %hlen = layout.size @gpu_hdr
    %short = arith.cmpi ult, %got, %hlen : i64
    cf.cond_br %short, ^fail(%eio : i64), ^fence
  ^fence:
    %one32 = arith.constant 1 : i32
    %z32 = arith.constant 0 : i32
    %cf = layout.load %cmd, @gpu_hdr::@flags : !llvm.ptr -> i32
    %fenced = arith.andi %cf, %one32 : i32
    %isf = arith.cmpi ne, %fenced, %z32 : i32
    %rf = layout.load %resp, @gpu_hdr::@flags : !llvm.ptr -> i32
    %rfb = arith.andi %rf, %one32 : i32
    %cid = layout.load %cmd, @gpu_hdr::@fence_id : !llvm.ptr -> i64
    %rid = layout.load %resp, @gpu_hdr::@fence_id : !llvm.ptr -> i64
    %flag_ok = arith.cmpi ne, %rfb, %z32 : i32
    %id_ok = arith.cmpi eq, %cid, %rid : i64
    %echo = arith.andi %flag_ok, %id_ok : i1
    %true = arith.constant true
    %nf = arith.xori %isf, %true : i1
    %ok = arith.ori %nf, %echo : i1
    cf.cond_br %ok, ^done, ^fail(%eio : i64)
  ^done:
    %t32 = layout.load %resp, @gpu_hdr::@type : !llvm.ptr -> i32
    %t = arith.extui %t32 : i32 to i64
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %t : i64
  ^fail(%e: i64):
    // A failed request may have reset the device (vq_call's recovery).
    func.call @after_reset() : () -> ()
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %e : i64
  }

  // The header of the zeroed command at cmd: type, and with fence != 0
  // VIRTIO_GPU_FLAG_FENCE and the fence id.
  func.func private @hdr_fill(%cmd: !llvm.ptr, %type: i64, %fence: i64) {
    %c0 = arith.constant 0 : i64
    %t32 = arith.trunci %type : i64 to i32
    layout.store %t32, %cmd, @gpu_hdr::@type : i32, !llvm.ptr
    %hasf = arith.cmpi ne, %fence, %c0 : i64
    scf.if %hasf {
      %flag = arith.constant 1 : i32
      layout.store %flag, %cmd, @gpu_hdr::@flags : i32, !llvm.ptr
      layout.store %fence, %cmd, @gpu_hdr::@fence_id : i64, !llvm.ptr
    }
    return
  }

  // A command buffer of `len` zeroed bytes with its header filled in
  // (fence 0: no VIRTIO_GPU_FLAG_FENCE), followed in the same allocation
  // by a zeroed header-only response (@cmd_resp), so a plain command costs
  // one allocation instead of two.  Null when out of memory.
  func.func private @cmd_new(%len: i64, %type: i64, %fence: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %hlen = layout.size @gpu_hdr
    %roff = func.call @cmd_resp_off(%len) : (i64) -> i64
    %all = arith.addi %roff, %hlen : i64
    %cmd = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %cmd, %n_z : !llvm.ptr
    scf.if %n {
    } else {
      func.call @hdr_fill(%cmd, %type, %fence) : (!llvm.ptr, i64, i64) -> ()
    }
    return %cmd : !llvm.ptr
  }

  // Offset of the response header cmd_new places after a `len`-byte
  // command: len rounded up to 8.
  func.func private @cmd_resp_off(%len: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %m = arith.constant -8 : i64
    %a = arith.addi %len, %c7 : i64
    %r = arith.andi %a, %m : i64
    return %r : i64
  }

  // The header-only response cmd_new reserved after a `len`-byte command.
  func.func private @cmd_resp(%cmd: !llvm.ptr, %len: i64) -> !llvm.ptr {
    %off = func.call @cmd_resp_off(%len) : (i64) -> i64
    %r = llvm.getelementptr inbounds %cmd[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %r : !llvm.ptr
  }

  // Sends cmd (freed afterwards) with its header-only response.
  func.func private @simple(%cmd: !llvm.ptr, %len: i64) -> i64 {
    %hlen = layout.size @gpu_hdr
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    cf.cond_br %nc, ^nomem, ^send
  ^send:
    %resp = func.call @cmd_resp(%cmd, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @ctrl(%cmd, %len, %null, %c0, %resp, %hlen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%cmd) : (!llvm.ptr) -> ()
    return %t : i64
  ^nomem:
    return %enomem : i64
  }

  // Sends cmd (freed afterwards) with the caller's response buffer.
  func.func private @with_resp(%cmd: !llvm.ptr, %len: i64, %resp: !llvm.ptr, %resplen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    cf.cond_br %nc, ^nomem, ^send
  ^send:
    %t = func.call @ctrl(%cmd, %len, %null, %c0, %resp, %resplen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%cmd) : (!llvm.ptr) -> ()
    return %t : i64
  ^nomem:
    return %enomem : i64
  }

  // Fills the @gpu_rect r.
  func.func private @rect(%r: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64) {
    %x32 = arith.trunci %x : i64 to i32
    %y32 = arith.trunci %y : i64 to i32
    %w32 = arith.trunci %w : i64 to i32
    %h32 = arith.trunci %h : i64 to i32
    layout.store %x32, %r, @gpu_rect::@x : i32, !llvm.ptr
    layout.store %y32, %r, @gpu_rect::@y : i32, !llvm.ptr
    layout.store %w32, %r, @gpu_rect::@width : i32, !llvm.ptr
    layout.store %h32, %r, @gpu_rect::@height : i32, !llvm.ptr
    return
  }

  //===-- raw commands (§5.7.6.8) ----------------------------------------===//

  func.func @gpu_status(%t: i64, %expected: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %oom = arith.constant 4609 : i64
    %lo = arith.constant 4610 : i64
    %hi = arith.constant 4613 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %eio = arith.constant -5 : i64
    %ok = arith.cmpi eq, %t, %expected : i64
    %neg = arith.cmpi slt, %t, %c0 : i64
    %isoom = arith.cmpi eq, %t, %oom : i64
    %ge = arith.cmpi uge, %t, %lo : i64
    %le = arith.cmpi ule, %t, %hi : i64
    %inval = arith.andi %ge, %le : i1
    %a = arith.select %inval, %einval, %eio : i64
    %b = arith.select %isoom, %enomem, %a : i64
    %c = arith.select %neg, %t, %b : i64
    %r = arith.select %ok, %c0, %c : i64
    return %r : i64
  }

  func.func @gpu_resource_id() -> i64 {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @gpu_next_res : !llvm.ptr
    %v = llvm.atomicrmw add %g, %c1 seq_cst : !llvm.ptr, i64
    return %v : i64
  }

  func.func @gpu_fence_next() -> i64 {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @gpu_next_fence : !llvm.ptr
    %v = llvm.atomicrmw add %g, %c1 seq_cst : !llvm.ptr, i64
    return %v : i64
  }

  // A fresh 3D context id (every renderer's contexts share the device's
  // id space).
  func.func @gpu_ctx_id() -> i64 {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @gpu_next_ctx : !llvm.ptr
    %v = llvm.atomicrmw add %g, %c1 seq_cst : !llvm.ptr, i64
    return %v : i64
  }

  // GET_DISPLAY_INFO (0x0100); on OK_DISPLAY_INFO the 16 pmodes are cached.
  func.func @gpu_get_display_info() -> i64 {
    %c0 = arith.constant 0 : i64
    %hlen = layout.size @gpu_hdr
    %plen = layout.size @gpu_pmodes
    %rlen = layout.size @gpu_resp_display_info
    %t_cmd = arith.constant 256 : i64
    %t_ok = arith.constant 4353 : i64
    %enomem = arith.constant -12 : i64
    %resp = llvm.call @alloc_zeroed(%rlen) : (i64) -> !llvm.ptr
    %nr_z = llvm.mlir.zero : !llvm.ptr
    %nr = llvm.icmp "eq" %resp, %nr_z : !llvm.ptr
    cf.cond_br %nr, ^nomem, ^send
  ^send:
    %cmd = func.call @cmd_new(%hlen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %t = func.call @with_resp(%cmd, %hlen, %resp, %rlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %t, %t_ok : i64
    scf.if %ok {
      %g = llvm.mlir.addressof @gpu_pmodes : !llvm.ptr
      %src = layout.addr %resp, @gpu_resp_display_info::@pmodes : !llvm.ptr
      %pl = llvm.mlir.addressof @gpu_pmodes_lock : !llvm.ptr
      llvm.call @spin_lock(%pl) : (!llvm.ptr) -> ()
      %d = llvm.call @memcpy(%g, %src, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @spin_unlock(%pl) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    return %t : i64
  ^nomem:
    return %enomem : i64
  }

  // GET_EDID (0x010a): resp is a @gpu_resp_edid {hdr, le32 size, le32
  // padding, u8 edid[1024]}.
  func.func @gpu_get_edid(%scanout: i64, %resp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %clen = layout.size @gpu_get_edid
    %rlen = layout.size @gpu_resp_edid
    %t_cmd = arith.constant 266 : i64
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    scf.if %nc {
    } else {
      %s32 = arith.trunci %scanout : i64 to i32
      layout.store %s32, %cmd, @gpu_get_edid::@scanout : i32, !llvm.ptr
    }
    %t = func.call @with_resp(%cmd, %clen, %resp, %rlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %t : i64
  }

  // GET_CAPSET_INFO (0x0108): resp is @gpu_resp_capset_info {hdr, le32 capset_id,
  // le32 capset_max_version, le32 capset_max_size, le32 padding}.
  func.func @gpu_get_capset_info(%index: i64, %resp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %clen = layout.size @gpu_get_capset_info
    %rlen = layout.size @gpu_resp_capset_info
    %t_cmd = arith.constant 264 : i64
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    scf.if %nc {
    } else {
      %i32 = arith.trunci %index : i64 to i32
      layout.store %i32, %cmd, @gpu_get_capset_info::@capset_index : i32, !llvm.ptr
    }
    %t = func.call @with_resp(%cmd, %clen, %resp, %rlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %t : i64
  }

  // RESOURCE_CREATE_2D (0x0101): {hdr, resource_id, format, width, height}.
  func.func @gpu_resource_create_2d(%id: i64, %fmt: i64, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %clen = layout.size @gpu_resource_create_2d
    %t_cmd = arith.constant 257 : i64
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    scf.if %nc {
    } else {
      %id32 = arith.trunci %id : i64 to i32
      %f32 = arith.trunci %fmt : i64 to i32
      %w32 = arith.trunci %w : i64 to i32
      %h32 = arith.trunci %h : i64 to i32
      layout.store %id32, %cmd, @gpu_resource_create_2d::@resource_id : i32, !llvm.ptr
      layout.store %f32, %cmd, @gpu_resource_create_2d::@format : i32, !llvm.ptr
      layout.store %w32, %cmd, @gpu_resource_create_2d::@width : i32, !llvm.ptr
      layout.store %h32, %cmd, @gpu_resource_create_2d::@height : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }

  // Backing mappings (spec §7.4): ATTACH_BACKING hands the device the DMA
  // addresses of the entries (one dma_map_sg, device-readable), recorded
  // per resource as {id, n, mapped entries} in @gpu_backings, an XArray
  // keyed by resource id (lib/container/xarray.mlir: ids come from one
  // increasing counter, so a lookup is one load per 6 bits of the id,
  // where the list it replaced walked every attached resource;
  // test_xarray_bench); a successful DETACH_BACKING or UNREF (which
  // detaches implicitly, §5.7.6.8) unmaps them.  The device refuses a
  // second ATTACH_BACKING to a resource that has backing, so an id is
  // recorded at most once.
  func.func private @gpu_pci() -> !llvm.ptr {
    %gd = llvm.mlir.addressof @gpu_dev : !llvm.ptr
    %d = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %p = llvm.call @virtio_pci(%d) : (!llvm.ptr) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @backing_add(%id: i64, %n: i64, %dsg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %blen = layout.size @gpu_backing
    %r = llvm.call @alloc_zeroed(%blen) : (i64) -> !llvm.ptr
    %rn_z = llvm.mlir.zero : !llvm.ptr
    %rn = llvm.icmp "eq" %r, %rn_z : !llvm.ptr
    %res = scf.if %rn -> (i64) {
      scf.yield %enomem : i64
    } else {
      layout.store %id, %r, @gpu_backing::@id : i64, !llvm.ptr
      layout.store %n, %r, @gpu_backing::@n : i64, !llvm.ptr
      layout.store %dsg, %r, @gpu_backing::@dsg : !llvm.ptr, !llvm.ptr
      %l = llvm.mlir.addressof @gpu_backing_lock : !llvm.ptr
      %fl = native.irq_save
      llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
      %xa = llvm.mlir.addressof @gpu_backings : !llvm.ptr
      %st = llvm.call @xa_store(%xa, %id, %r) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      %bad = arith.cmpi ne, %st, %c0 : i64
      scf.if %bad {
        llvm.call @free(%r) : (!llvm.ptr) -> ()
      }
      scf.yield %st : i64
    }
    return %res : i64
  }

  // Unmaps and forgets resource id's backing (0 when it has none).
  func.func private @backing_drop(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %l = llvm.mlir.addressof @gpu_backing_lock : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %xa = llvm.mlir.addressof @gpu_backings : !llvm.ptr
    %rec = llvm.call @xa_erase(%xa, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %rec, %none_z : !llvm.ptr
    %res = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %n = layout.load %rec, @gpu_backing::@n : !llvm.ptr -> i64
      %dsg = layout.load %rec, @gpu_backing::@dsg : !llvm.ptr -> !llvm.ptr
      %pci = func.call @gpu_pci() : () -> !llvm.ptr
      %u = llvm.call @dma_unmap_sg(%pci, %dsg, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @free(%dsg) : (!llvm.ptr) -> ()
      llvm.call @free(%rec) : (!llvm.ptr) -> ()
      scf.yield %u : i64
    }
    return %res : i64
  }

  // {hdr, resource_id, padding} commands: RESOURCE_UNREF (0x0102) and
  // RESOURCE_DETACH_BACKING (0x0107).  After either succeeded the device no
  // longer uses the backing: its mapping goes (an unmap error is returned
  // instead of the response type).
  func.func private @res_cmd(%type: i64, %id: i64) -> i64 {
    %drv_u = llvm.mlir.addressof @gpu_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %clen = layout.size @gpu_resource_cmd
    %ok_nodata = arith.constant 4352 : i64
    %cmd = func.call @cmd_new(%clen, %type, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    scf.if %nc {
    } else {
      %id32 = arith.trunci %id : i64 to i32
      layout.store %id32, %cmd, @gpu_resource_cmd::@resource_id : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    %done = arith.cmpi eq, %t, %ok_nodata : i64
    %r = scf.if %done -> (i64) {
      %u = func.call @backing_drop(%id) : (i64) -> i64
      %uok = arith.cmpi eq, %u, %c0 : i64
      %x = arith.select %uok, %t, %u : i64
      scf.yield %x : i64
    } else {
      scf.yield %t : i64
    }
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %r : i64
  }
  func.func @gpu_resource_unref(%id: i64) -> i64 {
    %t_cmd = arith.constant 258 : i64
    %t = func.call @res_cmd(%t_cmd, %id) : (i64, i64) -> i64
    return %t : i64
  }
  func.func @gpu_resource_detach_backing(%id: i64) -> i64 {
    %t_cmd = arith.constant 263 : i64
    %t = func.call @res_cmd(%t_cmd, %id) : (i64, i64) -> i64
    return %t : i64
  }

  // RESOURCE_ATTACH_BACKING (0x0106): {hdr, resource_id, nr_entries}
  // followed by nr_entries virtio_gpu_mem_entry {le64 addr, le32 length,
  // le32 padding} in a second device-readable buffer; addr is the entry's
  // DMA address.  -EINVAL for no entries or an entry of 4 GiB or more.
  func.func @gpu_resource_attach_backing(%id: i64, %ents: !llvm.ptr, %n: i64) -> i64 {
    %drv_u = llvm.mlir.addressof @gpu_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %u32 = arith.constant 4294967295 : i64
    %t_cmd = arith.constant 262 : i64
    %ok_nodata = arith.constant 4352 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %none = arith.cmpi eq, %n, %c0 : i64
    %many = arith.cmpi ugt, %n, %c4096 : i64
    %badn = arith.ori %none, %many : i1
    cf.cond_br %badn, ^inval, ^check
  ^check:
    %sgsz = layout.size @sg
    %big = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %so = arith.muli %i, %sgsz : i64
      %se = llvm.getelementptr %ents[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l = layout.load %se, @sg::@len : !llvm.ptr -> i64
      %over = arith.cmpi ugt, %l, %u32 : i64
      %zero = arith.cmpi eq, %l, %c0 : i64
      %bad = arith.ori %over, %zero : i1
      %inc = arith.select %bad, %c1, %c0 : i64
      %a1 = arith.addi %acc, %inc : i64
      scf.yield %a1 : i64
    }
    %anybig = arith.cmpi ne, %big, %c0 : i64
    cf.cond_br %anybig, ^inval, ^present
  ^present:
    // Counted above: while the queue is published the device (and its
    // PCI function for the mapping) stays bound.
    %live = func.call @gpu_available() : () -> i1
    cf.cond_br %live, ^map, ^nodev
  ^nodev:
    %enodev = arith.constant -19 : i64
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %enodev : i64
  ^map:
    %esz = layout.size @gpu_mem_entry
    %elen = arith.muli %n, %esz : i64
    %dsg = llvm.call @alloc(%elen) : (i64) -> !llvm.ptr
    %nd_z = llvm.mlir.zero : !llvm.ptr
    %nd = llvm.icmp "eq" %dsg, %nd_z : !llvm.ptr
    cf.cond_br %nd, ^nomem, ^domap
  ^domap:
    %pci = func.call @gpu_pci() : () -> !llvm.ptr
    %m = io.dma_map_sg %pci, %ents to_device %n into %dsg
    %mok = arith.cmpi eq, %m, %c0 : i64
    cf.cond_br %mok, ^build, ^maperr
  ^maperr:
    llvm.call @free(%dsg) : (!llvm.ptr) -> ()
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %m : i64
  ^build:
    %list = llvm.call @alloc_zeroed(%elen) : (i64) -> !llvm.ptr
    %nl_z = llvm.mlir.zero : !llvm.ptr
    %nl = llvm.icmp "eq" %list, %nl_z : !llvm.ptr
    cf.cond_br %nl, ^nomem_map, ^fill
  ^fill:
    scf.for %i = %c0 to %n step %c1 : i64 {
      %so = arith.muli %i, %sgsz : i64
      %de = llvm.getelementptr %dsg[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %addr = layout.load %de, @sg::@addr : !llvm.ptr -> i64
      %l = layout.load %de, @sg::@len : !llvm.ptr -> i64
      %o = arith.muli %i, %esz : i64
      %e = llvm.getelementptr %list[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l32 = arith.trunci %l : i64 to i32
      layout.store %addr, %e, @gpu_mem_entry::@addr : i64, !llvm.ptr
      layout.store %l32, %e, @gpu_mem_entry::@length : i32, !llvm.ptr
    }
    %clen = layout.size @gpu_attach_backing
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    cf.cond_br %nc, ^nomem_list, ^send
  ^send:
    %id32 = arith.trunci %id : i64 to i32
    %n32 = arith.trunci %n : i64 to i32
    layout.store %id32, %cmd, @gpu_attach_backing::@resource_id : i32, !llvm.ptr
    layout.store %n32, %cmd, @gpu_attach_backing::@nr_entries : i32, !llvm.ptr
    %hlen = layout.size @gpu_hdr
    %resp = func.call @cmd_resp(%cmd, %clen) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @ctrl(%cmd, %clen, %list, %elen, %resp, %hlen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%cmd) : (!llvm.ptr) -> ()
    llvm.call @free(%list) : (!llvm.ptr) -> ()
    %attached = arith.cmpi eq, %t, %ok_nodata : i64
    cf.cond_br %attached, ^keep, ^drop
  ^keep:
    %k = func.call @backing_add(%id, %n, %dsg) : (i64, i64, !llvm.ptr) -> i64
    %kok = arith.cmpi eq, %k, %c0 : i64
    %kr = arith.select %kok, %t, %k : i64
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %kr : i64
  ^drop:
    %u = llvm.call @dma_unmap_sg(%pci, %dsg, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%dsg) : (!llvm.ptr) -> ()
    %uok = arith.cmpi eq, %u, %c0 : i64
    %ur = arith.select %uok, %t, %u : i64
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %ur : i64
  ^nomem_list:
    llvm.call @free(%list) : (!llvm.ptr) -> ()
    cf.br ^nomem_map
  ^nomem_map:
    %u2 = llvm.call @dma_unmap_sg(%pci, %dsg, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%dsg) : (!llvm.ptr) -> ()
    cf.br ^nomem
  ^nomem:
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %enomem : i64
  ^inval:
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %einval : i64
  }

  // SET_SCANOUT (0x0103): {hdr, rect r, scanout_id, resource_id}.
  func.func @gpu_set_scanout(%scanout: i64, %id: i64, %x: i64, %y: i64, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %clen = layout.size @gpu_set_scanout
    %t_cmd = arith.constant 259 : i64
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    scf.if %nc {
    } else {
      %r = layout.addr %cmd, @gpu_set_scanout::@r : !llvm.ptr
      func.call @rect(%r, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %s32 = arith.trunci %scanout : i64 to i32
      %id32 = arith.trunci %id : i64 to i32
      layout.store %s32, %cmd, @gpu_set_scanout::@scanout_id : i32, !llvm.ptr
      layout.store %id32, %cmd, @gpu_set_scanout::@resource_id : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }

  // SET_SCANOUT_BLOB (0x010d): blob resource id (w x h, one plane of
  // format fmt with row pitch stride at offset 0) as scanout's image.
  func.func private @set_scanout_blob(%scanout: i64, %id: i64, %w: i64, %h: i64, %fmt: i64, %stride: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %clen = layout.size @gpu_set_scanout_blob
    %t_cmd = arith.constant 269 : i64
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    scf.if %nc {
    } else {
      %r = layout.addr %cmd, @gpu_set_scanout_blob::@r : !llvm.ptr
      func.call @rect(%r, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %s32 = arith.trunci %scanout : i64 to i32
      %id32 = arith.trunci %id : i64 to i32
      %w32 = arith.trunci %w : i64 to i32
      %h32 = arith.trunci %h : i64 to i32
      %f32 = arith.trunci %fmt : i64 to i32
      %st32 = arith.trunci %stride : i64 to i32
      layout.store %s32, %cmd, @gpu_set_scanout_blob::@scanout_id : i32, !llvm.ptr
      layout.store %id32, %cmd, @gpu_set_scanout_blob::@resource_id : i32, !llvm.ptr
      layout.store %w32, %cmd, @gpu_set_scanout_blob::@width : i32, !llvm.ptr
      layout.store %h32, %cmd, @gpu_set_scanout_blob::@height : i32, !llvm.ptr
      layout.store %f32, %cmd, @gpu_set_scanout_blob::@format : i32, !llvm.ptr
      layout.store %st32, %cmd, @gpu_set_scanout_blob::@strides[%c0] : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }

  // RESOURCE_FLUSH (0x0104): {hdr, rect r, resource_id, padding}.
  func.func @gpu_resource_flush(%id: i64, %x: i64, %y: i64, %w: i64, %h: i64, %fence: i64) -> i64 {
    %clen = layout.size @gpu_resource_flush
    %t_cmd = arith.constant 260 : i64
    %cmd = func.call @cmd_new(%clen, %t_cmd, %fence) : (i64, i64, i64) -> !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    scf.if %nc {
    } else {
      %r = layout.addr %cmd, @gpu_resource_flush::@r : !llvm.ptr
      func.call @rect(%r, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %id32 = arith.trunci %id : i64 to i32
      layout.store %id32, %cmd, @gpu_resource_flush::@resource_id : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }

  // TRANSFER_TO_HOST_2D (0x0105): {hdr, rect r, le64 offset, resource_id,
  // padding}; offset is the byte offset of (r.x, r.y) in the backing.
  func.func @gpu_transfer_to_host_2d(%id: i64, %x: i64, %y: i64, %w: i64, %h: i64, %off: i64, %fence: i64) -> i64 {
    %clen = layout.size @gpu_transfer_to_host_2d
    %t_cmd = arith.constant 261 : i64
    %cmd = func.call @cmd_new(%clen, %t_cmd, %fence) : (i64, i64, i64) -> !llvm.ptr
    %nc_z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nc_z : !llvm.ptr
    scf.if %nc {
    } else {
      %r = layout.addr %cmd, @gpu_transfer_to_host_2d::@r : !llvm.ptr
      func.call @rect(%r, %x, %y, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      layout.store %off, %cmd, @gpu_transfer_to_host_2d::@offset : i64, !llvm.ptr
      %id32 = arith.trunci %id : i64 to i32
      layout.store %id32, %cmd, @gpu_transfer_to_host_2d::@resource_id : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }

  //===-- 3D, blob and cursor commands (§5.7.6.8-10) ----------------------===//

  // GET_CAPSET (0x0109): {hdr, capset_id, capset_version}; the response is
  // {hdr, capset_data[]} (RESP_OK_CAPSET 0x1103).  At most len bytes of the
  // data are copied to out.
  func.func @gpu_get_capset(%id: i64, %ver: i64, %out: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t_cmd = arith.constant 265 : i64
    %enomem = arith.constant -12 : i64
    %clen = layout.size @gpu_get_capset
    %hlen = layout.size @gpu_hdr
    %rlen = arith.addi %hlen, %len : i64
    %resp = llvm.call @alloc_zeroed(%rlen) : (i64) -> !llvm.ptr
    %nr_z = llvm.mlir.zero : !llvm.ptr
    %nr = llvm.icmp "eq" %resp, %nr_z : !llvm.ptr
    cf.cond_br %nr, ^nomem, ^send
  ^send:
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %nr_z : !llvm.ptr
    scf.if %nc {
    } else {
      %i32 = arith.trunci %id : i64 to i32
      %v32 = arith.trunci %ver : i64 to i32
      layout.store %i32, %cmd, @gpu_get_capset::@capset_id : i32, !llvm.ptr
      layout.store %v32, %cmd, @gpu_get_capset::@capset_version : i32, !llvm.ptr
    }
    %t = func.call @with_resp(%cmd, %clen, %resp, %rlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %data = llvm.getelementptr %resp[%hlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = llvm.call @memcpy(%out, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    return %t : i64
  ^nomem:
    return %enomem : i64
  }

  // The capability set id found at probe: 0 with *ver, *size filled, or
  // -ENOENT.
  func.func @gpu_capset_find(%id: i64, %ver: !llvm.ptr, %size: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %n = func.call @gpu_num_capsets() : () -> i64
    %mx = layout.constant @GPU_MAX_CAPSETS
    %nn = arith.minui %n, %mx : i64
    %g = llvm.mlir.addressof @gpu_capsets : !llvm.ptr
    %csz = layout.size @gpu_capset
    %slot = scf.for %i = %c0 to %nn step %c1 iter_args(%f = %neg) -> (i64) : i64 {
      %o = arith.muli %i, %csz : i64
      %e = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cid = layout.load %e, @gpu_capset::@id : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %cid, %id : i64
      %r = arith.select %hit, %i, %f : i64
      scf.yield %r : i64
    }
    %found = arith.cmpi sge, %slot, %c0 : i64
    cf.cond_br %found, ^hit, ^miss
  ^hit:
    %o2 = arith.muli %slot, %csz : i64
    %e2 = llvm.getelementptr %g[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = layout.load %e2, @gpu_capset::@max_version : !llvm.ptr -> i64
    %s = layout.load %e2, @gpu_capset::@max_size : !llvm.ptr -> i64
    llvm.store %v, %ver : i64, !llvm.ptr
    llvm.store %s, %size : i64, !llvm.ptr
    return %c0 : i64
  ^miss:
    return %enoent : i64
  }

  // VIRTIO_GPU_F_VIRGL negotiated and a VIRGL (1) or VIRGL2 (2) capset.
  func.func @gpu_has_3d() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %f = func.call @gpu_features() : () -> i64
    %v = arith.andi %f, %c1 : i64
    %hv = arith.cmpi ne, %v, %c0 : i64
    %ver = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sz = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r1 = func.call @gpu_capset_find(%c1, %ver, %sz) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %r2 = func.call @gpu_capset_find(%c2, %ver, %sz) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %h1 = arith.cmpi eq, %r1, %c0 : i64
    %h2 = arith.cmpi eq, %r2, %c0 : i64
    %hc = arith.ori %h1, %h2 : i1
    %r = arith.andi %hv, %hc : i1
    return %r : i1
  }

  // CTX_CREATE (0x0200): hdr.ctx_id = ctx; context_init = capset id when
  // VIRTIO_GPU_F_CONTEXT_INIT (bit 4) was negotiated (0 otherwise: the
  // device's default, VIRGL); the debug name is nlen bytes (<= 64).
  func.func @gpu_ctx_create(%ctx: i64, %capset: i64, %name: !llvm.ptr, %nlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %t_cmd = arith.constant 512 : i64
    %clen = layout.size @gpu_ctx_create
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    scf.if %nc {
    } else {
      %f = func.call @gpu_features() : () -> i64
      %ci = arith.andi %f, %c16 : i64
      %has = arith.cmpi ne, %ci, %c0 : i64
      %init = arith.select %has, %capset, %c0 : i64
      %ctx32 = arith.trunci %ctx : i64 to i32
      layout.store %ctx32, %cmd, @gpu_hdr::@ctx_id : i32, !llvm.ptr
      %n = arith.minui %nlen, %c64 : i64
      %n32 = arith.trunci %n : i64 to i32
      %i32 = arith.trunci %init : i64 to i32
      layout.store %n32, %cmd, @gpu_ctx_create::@nlen : i32, !llvm.ptr
      layout.store %i32, %cmd, @gpu_ctx_create::@context_init : i32, !llvm.ptr
      %dn = layout.addr %cmd, @gpu_ctx_create::@debug_name[%c0] : !llvm.ptr
      %d = llvm.call @memcpy(%dn, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }

  // CTX_DESTROY (0x0201): the header with ctx_id.
  func.func @gpu_ctx_destroy(%ctx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t_cmd = arith.constant 513 : i64
    %clen = layout.size @gpu_hdr
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    scf.if %nc {
    } else {
      %ctx32 = arith.trunci %ctx : i64 to i32
      layout.store %ctx32, %cmd, @gpu_hdr::@ctx_id : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    // Its timelines go with it.
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %n = layout.constant @GPU_TIMELINES
    scf.for %i = %c0 to %n step %c1 : i64 {
      %tl = func.call @tl_at(%i) : (i64) -> !llvm.ptr
      %k = layout.load %tl, @gpu_tline::@key atomic acquire : !llvm.ptr -> i64
      %kc = arith.shrui %k, %c16 : i64
      %mine = arith.cmpi eq, %kc, %ctx : i64
      %used = arith.cmpi ne, %k, %c0 : i64
      %drop = arith.andi %mine, %used : i1
      scf.if %drop {
        layout.store %c0, %tl, @gpu_tline::@key atomic release : i64, !llvm.ptr
      }
    }
    return %t : i64
  }

  func.func private @ctx_res(%type: i64, %ctx: i64, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %clen = layout.size @gpu_ctx_resource
    %cmd = func.call @cmd_new(%clen, %type, %c0) : (i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    scf.if %nc {
    } else {
      %ctx32 = arith.trunci %ctx : i64 to i32
      %id32 = arith.trunci %id : i64 to i32
      layout.store %ctx32, %cmd, @gpu_hdr::@ctx_id : i32, !llvm.ptr
      layout.store %id32, %cmd, @gpu_ctx_resource::@resource_id : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }
  // CTX_ATTACH_RESOURCE (0x0202) / CTX_DETACH_RESOURCE (0x0203).
  func.func @gpu_ctx_attach_resource(%ctx: i64, %id: i64) -> i64 {
    %t_cmd = arith.constant 514 : i64
    %t = func.call @ctx_res(%t_cmd, %ctx, %id) : (i64, i64, i64) -> i64
    return %t : i64
  }
  func.func @gpu_ctx_detach_resource(%ctx: i64, %id: i64) -> i64 {
    %t_cmd = arith.constant 515 : i64
    %t = func.call @ctx_res(%t_cmd, %ctx, %id) : (i64, i64, i64) -> i64
    return %t : i64
  }

  // RESOURCE_CREATE_3D (0x0204): a Gallium resource (target PIPE_*,
  // format VIRGL_FORMAT_*, bind VIRGL_BIND_*), depth 1, one layer, one
  // level, single-sampled.
  func.func @gpu_resource_create_3d(%id: i64, %target: i64, %fmt: i64, %bind: i64, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %one = arith.constant 1 : i32
    %t_cmd = arith.constant 516 : i64
    %clen = layout.size @gpu_resource_create_3d
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    scf.if %nc {
    } else {
      %id32 = arith.trunci %id : i64 to i32
      %t32 = arith.trunci %target : i64 to i32
      %f32 = arith.trunci %fmt : i64 to i32
      %b32 = arith.trunci %bind : i64 to i32
      %w32 = arith.trunci %w : i64 to i32
      %h32 = arith.trunci %h : i64 to i32
      layout.store %id32, %cmd, @gpu_resource_create_3d::@resource_id : i32, !llvm.ptr
      layout.store %t32, %cmd, @gpu_resource_create_3d::@target : i32, !llvm.ptr
      layout.store %f32, %cmd, @gpu_resource_create_3d::@format : i32, !llvm.ptr
      layout.store %b32, %cmd, @gpu_resource_create_3d::@bind : i32, !llvm.ptr
      layout.store %w32, %cmd, @gpu_resource_create_3d::@width : i32, !llvm.ptr
      layout.store %h32, %cmd, @gpu_resource_create_3d::@height : i32, !llvm.ptr
      layout.store %one, %cmd, @gpu_resource_create_3d::@depth : i32, !llvm.ptr
      layout.store %one, %cmd, @gpu_resource_create_3d::@array_size : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }

  // TRANSFER_TO_HOST_3D (0x0205) / TRANSFER_FROM_HOST_3D (0x0206) of the
  // 2D box (x, y, w, h) at level 0 of resource id in context ctx; offset
  // is the box origin's byte offset in the backing, stride its row pitch
  // (0: the resource's natural pitch).  fence 0: no fence.
  func.func private @transfer_3d(%type: i64, %ctx: i64, %id: i64, %x: i64, %y: i64, %w: i64, %h: i64, %off: i64, %stride: i64, %fence: i64) -> i64 {
    %one = arith.constant 1 : i32
    %clen = layout.size @gpu_transfer_host_3d
    %cmd = func.call @cmd_new(%clen, %type, %fence) : (i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    scf.if %nc {
    } else {
      %ctx32 = arith.trunci %ctx : i64 to i32
      layout.store %ctx32, %cmd, @gpu_hdr::@ctx_id : i32, !llvm.ptr
      %b = layout.addr %cmd, @gpu_transfer_host_3d::@box : !llvm.ptr
      %x32 = arith.trunci %x : i64 to i32
      %y32 = arith.trunci %y : i64 to i32
      %w32 = arith.trunci %w : i64 to i32
      %h32 = arith.trunci %h : i64 to i32
      layout.store %x32, %b, @gpu_box::@x : i32, !llvm.ptr
      layout.store %y32, %b, @gpu_box::@y : i32, !llvm.ptr
      layout.store %w32, %b, @gpu_box::@w : i32, !llvm.ptr
      layout.store %h32, %b, @gpu_box::@h : i32, !llvm.ptr
      layout.store %one, %b, @gpu_box::@d : i32, !llvm.ptr
      layout.store %off, %cmd, @gpu_transfer_host_3d::@offset : i64, !llvm.ptr
      %id32 = arith.trunci %id : i64 to i32
      %s32 = arith.trunci %stride : i64 to i32
      layout.store %id32, %cmd, @gpu_transfer_host_3d::@resource_id : i32, !llvm.ptr
      layout.store %s32, %cmd, @gpu_transfer_host_3d::@stride : i32, !llvm.ptr
    }
    %t = func.call @simple(%cmd, %clen) : (!llvm.ptr, i64) -> i64
    return %t : i64
  }
  func.func @gpu_transfer_to_host_3d(%ctx: i64, %id: i64, %x: i64, %y: i64, %w: i64, %h: i64, %off: i64, %stride: i64, %fence: i64) -> i64 {
    %t_cmd = arith.constant 517 : i64
    %t = func.call @transfer_3d(%t_cmd, %ctx, %id, %x, %y, %w, %h, %off, %stride, %fence) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %t : i64
  }
  func.func @gpu_transfer_from_host_3d(%ctx: i64, %id: i64, %x: i64, %y: i64, %w: i64, %h: i64, %off: i64, %stride: i64, %fence: i64) -> i64 {
    %t_cmd = arith.constant 518 : i64
    %t = func.call @transfer_3d(%t_cmd, %ctx, %id, %x, %y, %w, %h, %off, %stride, %fence) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %t : i64
  }

  // SUBMIT_3D (0x0207) command for len stream bytes in context ctx, into
  // the zeroed @gpu_cmd_submit at cmd.  A
  // fence on ring >= 0 is a context fence of that timeline
  // (VIRTIO_GPU_FLAG_INFO_RING_IDX, bit 1, with hdr.ring_idx): the host
  // signals it when the context's ring retires it (Venus: ring 0 is the
  // CPU timeline, completed once the context has processed every earlier
  // stream; a queue bound to ring n completes it after the queue's work);
  // ring < 0: the device-global fence (virgl: after the GL work).
  func.func private @submit_fill(%cmd: !llvm.ptr, %ctx: i64, %len: i64, %fence: i64, %ring: i64) {
    %c0 = arith.constant 0 : i64
    %t_cmd = arith.constant 519 : i64
    func.call @hdr_fill(%cmd, %t_cmd, %fence) : (!llvm.ptr, i64, i64) -> ()
    %ctx32 = arith.trunci %ctx : i64 to i32
    %l32 = arith.trunci %len : i64 to i32
    layout.store %ctx32, %cmd, @gpu_hdr::@ctx_id : i32, !llvm.ptr
    layout.store %l32, %cmd, @gpu_cmd_submit::@size : i32, !llvm.ptr
    %hasf = arith.cmpi ne, %fence, %c0 : i64
    %hasr = arith.cmpi sge, %ring, %c0 : i64
    %ctxf = arith.andi %hasf, %hasr : i1
    scf.if %ctxf {
      %fl = arith.constant 3 : i32
      %r8 = arith.trunci %ring : i64 to i8
      layout.store %fl, %cmd, @gpu_hdr::@flags : i32, !llvm.ptr
      layout.store %r8, %cmd, @gpu_hdr::@ring_idx : i8, !llvm.ptr
    }
    return
  }

  // Synchronous SUBMIT_3D: the command stream (len bytes, a multiple of 4)
  // as the request's second device-readable buffer.  With a fence the
  // response comes once the host GPU finished the stream.
  func.func @gpu_submit_3d(%ctx: i64, %buf: !llvm.ptr, %len: i64, %fence: i64, %ring: i64) -> i64 {
    %enomem = arith.constant -12 : i64
    %clen = layout.size @gpu_cmd_submit
    %hlen = layout.size @gpu_hdr
    %t_cmd = arith.constant 519 : i64
    %cmd = func.call @cmd_new(%clen, %t_cmd, %fence) : (i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    cf.cond_br %nc, ^nomem, ^send
  ^send:
    func.call @submit_fill(%cmd, %ctx, %len, %fence, %ring) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %resp = func.call @cmd_resp(%cmd, %clen) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @ctrl(%cmd, %clen, %buf, %len, %resp, %hlen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%cmd) : (!llvm.ptr) -> ()
    // A completed fenced submission retires its fence like an
    // asynchronous one (gpu_fence_retired).
    %c0 = arith.constant 0 : i64
    %ok_nodata = arith.constant 4352 : i64
    %done = arith.cmpi eq, %t, %ok_nodata : i64
    %fenced = arith.cmpi ne, %fence, %c0 : i64
    %ret = arith.andi %done, %fenced : i1
    scf.if %ret {
      %gd = llvm.mlir.addressof @gpu_fence_done : !llvm.ptr
      %prev = llvm.atomicrmw umax %gd, %fence acq_rel : !llvm.ptr, i64
    }
    return %t : i64
  ^nomem:
    return %enomem : i64
  }

  //===-- asynchronous submission and fences ----------------------------===//
  //
  // gpu_submit_3d_async queues a fenced SUBMIT_3D without waiting: the
  // control queue's completion callback (async_done, interrupt context)
  // checks the response (RESP_OK_NODATA echoing the fence), raises the
  // retired fence (@gpu_fence_done, the largest fence completed: the
  // device answers fenced commands of one context in fence order,
  // §5.7.6.7), latches the first failure in @gpu_async_err, frees the
  // request and completes a fence waiter whose target it reached.

  // Completion of an async request (token = its @gpu_async record).
  func.func private @async_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eio = arith.constant -5 : i64
    %ok_nodata = arith.constant 4352 : i64
    %one32 = arith.constant 1 : i32
    %a = llvm.inttoptr %tok : i64 to !llvm.ptr
    %resp = layout.addr %a, @gpu_async::@resp : !llvm.ptr
    %fence = layout.load %a, @gpu_async::@fence : !llvm.ptr -> i64
    %hlen = layout.size @gpu_hdr
    %neg = arith.cmpi slt, %len, %c0 : i64
    %short = arith.cmpi slt, %len, %hlen : i64
    %t32 = layout.load %resp, @gpu_hdr::@type : !llvm.ptr -> i32
    %t = arith.extui %t32 : i32 to i64
    %rf = layout.load %resp, @gpu_hdr::@flags : !llvm.ptr -> i32
    %rid = layout.load %resp, @gpu_hdr::@fence_id : !llvm.ptr -> i64
    %fb = arith.andi %rf, %one32 : i32
    %echo = arith.cmpi ne, %fb, %one32 : i32
    %idbad = arith.cmpi ne, %rid, %fence : i64
    %tbad = arith.cmpi ne, %t, %ok_nodata : i64
    %b0 = arith.ori %echo, %idbad : i1
    %b1 = arith.ori %b0, %tbad : i1
    %b2 = arith.ori %b1, %short : i1
    %err0 = func.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
    %e1 = arith.select %b0, %eio, %err0 : i64
    %e2 = arith.select %short, %eio, %e1 : i64
    %e = arith.select %neg, %len, %e2 : i64
    %bad = arith.ori %b2, %neg : i1
    // A notifying request (gpu_submit_3d_notify) has no in-flight slot
    // and no part in the retired fence: its owner gets the result.
    %fnp = layout.load %a, @gpu_async::@notify : !llvm.ptr -> !llvm.ptr
    %nz = llvm.mlir.zero : !llvm.ptr
    %isn = llvm.icmp "ne" %fnp, %nz : !llvm.ptr
    cf.cond_br %isn, ^notify, ^fence
  ^notify:
    %narg = layout.load %a, @gpu_async::@arg : !llvm.ptr -> !llvm.ptr
    %nerr = arith.select %bad, %e, %c0 : i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call %fnp(%narg, %nerr) : !llvm.ptr, (!llvm.ptr, i64) -> ()
    return
  ^fence:
    scf.if %bad {
      %ge = llvm.mlir.addressof @gpu_async_err : !llvm.ptr
      %old = llvm.cmpxchg %ge, %c0, %e acq_rel monotonic : !llvm.ptr, i64
    }
    // Retire the fence (also after a failure: nothing will complete it
    // later): a retired-fence request frees its in-flight slot and raises
    // the largest completed fence, a timeline request raises its
    // timeline; then reached targets go to their waiters.
    %slot = layout.load %a, @gpu_async::@slot : !llvm.ptr -> i64
    %held = arith.cmpi sge, %slot, %c0 : i64
    scf.if %held {
      %gd = llvm.mlir.addressof @gpu_fence_done : !llvm.ptr
      %prev = llvm.atomicrmw umax %gd, %fence acq_rel : !llvm.ptr, i64
      %gi = llvm.mlir.addressof @gpu_inflight : !llvm.ptr
      %sp = llvm.getelementptr %gi[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %key = layout.load %a, @gpu_async::@key : !llvm.ptr -> i64
    %tracked = arith.cmpi ne, %key, %c0 : i64
    scf.if %tracked {
      %f = arith.constant false
      %tl = func.call @tl_find(%key, %f) : (i64, i1) -> !llvm.ptr
      %nz2 = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %tl, %nz2 : !llvm.ptr
      scf.if %has {
        %dp = layout.addr %tl, @gpu_tline::@done : !llvm.ptr
        %old = llvm.atomicrmw umax %dp, %fence acq_rel : !llvm.ptr, i64
      }
    }
    %werr = arith.select %bad, %e, %c0 : i64
    func.call @wake(%werr) : (i64) -> ()
    %stream = layout.load %a, @gpu_async::@stream : !llvm.ptr -> !llvm.ptr
    %owned = layout.load %a, @gpu_async::@owned : !llvm.ptr -> i64
    %own = arith.cmpi ne, %owned, %c0 : i64
    scf.if %own {
      llvm.call @free(%stream) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return
  }

  // Queues SUBMIT_3D of len stream bytes with fence (> 0) and returns: 0,
  // or -ENODEV, -ENOMEM, -EINVAL (fence 0) or a vq_submit error (-ENOSPC
  // when the control ring is full: wait for an earlier fence and retry).
  // owned != 0: the stream is freed once the device is done with it;
  // otherwise it must stay unchanged until gpu_fence_retired() >= fence.
  func.func @gpu_submit_3d_async(%ctx: i64, %buf: !llvm.ptr, %len: i64, %fence: i64, %ring: i64, %owned: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nof = arith.cmpi eq, %fence, %c0 : i64
    cf.cond_br %nof, ^inval, ^q
  ^q:
    %gq = llvm.mlir.addressof @gpu_ctrlq : !llvm.ptr
    %q = func.call @load_q(%gq) : (!llvm.ptr) -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %z : !llvm.ptr
    cf.cond_br %noq, ^nodev, ^alloc
  ^alloc:
    // One allocation: the record embeds the command and its response.
    %clen = layout.size @gpu_cmd_submit
    %hlen = layout.size @gpu_hdr
    %asz = layout.size @gpu_async
    %a = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
    %nm = llvm.icmp "eq" %a, %z : !llvm.ptr
    cf.cond_br %nm, ^nomem, ^submit
  ^submit:
    // The fence is in flight from here until async_done.
    %slot = func.call @inflight_claim(%fence) : (i64) -> i64
    %noslot = arith.cmpi slt, %slot, %c0 : i64
    cf.cond_br %noslot, ^fail(%slot : i64), ^record
  ^record:
    %cmd = layout.addr %a, @gpu_async::@cmd : !llvm.ptr
    %resp = layout.addr %a, @gpu_async::@resp : !llvm.ptr
    func.call @submit_fill(%cmd, %ctx, %len, %fence, %ring) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    layout.store %slot, %a, @gpu_async::@slot : i64, !llvm.ptr
    layout.store %buf, %a, @gpu_async::@stream : !llvm.ptr, !llvm.ptr
    layout.store %fence, %a, @gpu_async::@fence : i64, !llvm.ptr
    layout.store %owned, %a, @gpu_async::@owned : i64, !llvm.ptr
    %esz = layout.size @sg
    %sgb = arith.muli %c3, %esz : i64
    %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%sg, %c0, %cmd, %clen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c1, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c2, %resp, %hlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %tok = llvm.ptrtoint %a : !llvm.ptr to i64
    %r = llvm.call @vq_submit(%q, %sg, %c2, %c1, %tok) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^kick, ^unclaim(%r : i64)
  ^unclaim(%ue: i64):
    %gi = llvm.mlir.addressof @gpu_inflight : !llvm.ptr
    %sp = llvm.getelementptr %gi[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %c0, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^fail(%ue : i64)
  ^kick:
    llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%e: i64):
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %e : i64
  ^nomem:
    return %enomem : i64
  ^inval:
    return %einval : i64
  ^nodev:
    return %enodev : i64
  }

  // Queues SUBMIT_3D of len stream bytes with the context fence `fence`
  // (> 0) on timeline `ring` (>= 0) and returns at once: 0, or -ENODEV,
  // -ENOMEM, -EINVAL (no fence, ring < 0) or a vq_submit error.  When the
  // device answers (the context signalled the fence) fn(arg, err) runs in
  // interrupt context with err 0 or the request's -errno; the stream must
  // stay unchanged until then.  Unlike gpu_submit_3d_async the request
  // holds no @gpu_inflight slot and leaves gpu_fence_retired alone: a
  // timeline its context signals only on an outside event (a
  // cross-domain channel poll, render/crossdomain.mlir) must not hold
  // back the renderers' retired fence.
  func.func @gpu_submit_3d_notify(%ctx: i64, %buf: !llvm.ptr, %len: i64, %fence: i64, %ring: i64, %fn: !llvm.ptr, %arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @submit_slotless(%ctx, %buf, %len, %fence, %ring, %c0, %fn, %arg) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // Queues SUBMIT_3D of len stream bytes with the context fence `fence`
  // (> 0) on timeline (ctx, ring) (ring >= 0) and returns at once: 0, or
  // -ENODEV, -ENOMEM, -EINVAL (no fence, ring < 0), -ENOSPC (no free
  // timeline slot) or a vq_submit error.  The request holds no
  // @gpu_inflight slot, so a slow timeline never holds back the retired
  // fence of other users; gpu_fence_wait_ctx(ctx, ring, fence, timeout)
  // waits for it.  The stream must stay unchanged until the timeline
  // reaches fence.
  func.func @gpu_submit_3d_timeline(%ctx: i64, %buf: !llvm.ptr, %len: i64, %fence: i64, %ring: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enospc = arith.constant -28 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %neg = arith.cmpi slt, %ring, %c0 : i64
    %r = scf.if %neg -> (i64) {
      scf.yield %einval : i64
    } else {
      %key = func.call @tl_key(%ctx, %ring) : (i64, i64) -> i64
      %t = arith.constant true
      %tl = func.call @tl_find(%key, %t) : (i64, i1) -> !llvm.ptr
      %none = llvm.icmp "eq" %tl, %null : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %enospc : i64
      } else {
        %y = func.call @submit_slotless(%ctx, %buf, %len, %fence, %ring, %key, %null, %null) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  // A fenced SUBMIT_3D without an in-flight slot: completing timeline key
  // (0: none) or notifying fn(arg, err) (null: none).
  func.func private @submit_slotless(%ctx: i64, %buf: !llvm.ptr, %len: i64, %fence: i64, %ring: i64, %key: i64, %fn: !llvm.ptr, %arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nof = arith.cmpi eq, %fence, %c0 : i64
    %nor = arith.cmpi slt, %ring, %c0 : i64
    %bad = arith.ori %nof, %nor : i1
    cf.cond_br %bad, ^inval, ^q
  ^q:
    %gq = llvm.mlir.addressof @gpu_ctrlq : !llvm.ptr
    %q = func.call @load_q(%gq) : (!llvm.ptr) -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %z : !llvm.ptr
    cf.cond_br %noq, ^nodev, ^alloc
  ^alloc:
    // One allocation: the record embeds the command and its response.
    %clen = layout.size @gpu_cmd_submit
    %hlen = layout.size @gpu_hdr
    %asz = layout.size @gpu_async
    %a = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
    %nm = llvm.icmp "eq" %a, %z : !llvm.ptr
    cf.cond_br %nm, ^nomem, ^record
  ^record:
    %cmd = layout.addr %a, @gpu_async::@cmd : !llvm.ptr
    %resp = layout.addr %a, @gpu_async::@resp : !llvm.ptr
    func.call @submit_fill(%cmd, %ctx, %len, %fence, %ring) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    layout.store %m1, %a, @gpu_async::@slot : i64, !llvm.ptr
    layout.store %buf, %a, @gpu_async::@stream : !llvm.ptr, !llvm.ptr
    layout.store %fence, %a, @gpu_async::@fence : i64, !llvm.ptr
    layout.store %c0, %a, @gpu_async::@owned : i64, !llvm.ptr
    layout.store %key, %a, @gpu_async::@key : i64, !llvm.ptr
    layout.store %fn, %a, @gpu_async::@notify : !llvm.ptr, !llvm.ptr
    layout.store %arg, %a, @gpu_async::@arg : !llvm.ptr, !llvm.ptr
    %esz = layout.size @sg
    %sgb = arith.muli %c3, %esz : i64
    %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%sg, %c0, %cmd, %clen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c1, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c2, %resp, %hlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %tok = llvm.ptrtoint %a : !llvm.ptr to i64
    %r = llvm.call @vq_submit(%q, %sg, %c2, %c1, %tok) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^kick, ^fail(%r : i64)
  ^kick:
    llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%e: i64):
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %e : i64
  ^nomem:
    return %enomem : i64
  ^inval:
    return %einval : i64
  ^nodev:
    return %enodev : i64
  }

  // A free @gpu_inflight slot now holding fence f, or -ENOSPC (every
  // slot busy: wait for an earlier fence and retry).  O(GPU_INFLIGHT).
  func.func private @inflight_claim(%f: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %n = layout.constant @GPU_INFLIGHT
    %gi = llvm.mlir.addressof @gpu_inflight : !llvm.ptr
    %got = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %enospc) -> (i64) : i64 {
      %free = arith.cmpi slt, %acc, %c0 : i64
      %r = scf.if %free -> (i64) {
        %sp = llvm.getelementptr %gi[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %old = llvm.cmpxchg %sp, %c0, %f acq_rel monotonic : !llvm.ptr, i64
        %won = llvm.extractvalue %old[1] : !llvm.struct<(i64, i1)>
        %v = arith.select %won, %i, %acc : i64
        scf.yield %v : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %r : i64
    }
    return %got : i64
  }

  // The retired fence: every asynchronous request with a fence up to it
  // has completed.  Requests of different contexts and rings complete
  // out of fence order (a Venus queue's ring against another context),
  // so this is the low-water mark: one below the oldest fence in flight,
  // capped by the largest completed fence (the largest completed one
  // when none is in flight).  O(GPU_INFLIGHT).
  func.func @gpu_fence_retired() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %top = arith.constant -1 : i64
    %g = llvm.mlir.addressof @gpu_fence_done : !llvm.ptr
    %done = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %n = layout.constant @GPU_INFLIGHT
    %gi = llvm.mlir.addressof @gpu_inflight : !llvm.ptr
    %low = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %top) -> (i64) : i64 {
      %sp = llvm.getelementptr %gi[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %busy = arith.cmpi ne, %v, %c0 : i64
      %m = arith.minui %acc, %v : i64
      %r = arith.select %busy, %m, %acc : i64
      scf.yield %r : i64
    }
    %none = arith.cmpi eq, %low, %top : i64
    %below = arith.subi %low, %c1 : i64
    %capped = arith.minui %below, %done : i64
    %v = arith.select %none, %done, %capped : i64
    return %v : i64
  }

  // The first asynchronous failure since the last call (0: none); clears it.
  func.func @gpu_async_error() -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @gpu_async_err : !llvm.ptr
    %v = llvm.atomicrmw xchg %g, %c0 acq_rel : !llvm.ptr, i64
    return %v : i64
  }

  //===-- timelines and waiters -----------------------------------------===//

  // Timeline key of (ctx, ring >= 0).
  func.func private @tl_key(%ctx: i64, %ring: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m = arith.constant 65535 : i64
    %hi = arith.shli %ctx, %c16 : i64
    %r1 = arith.addi %ring, %c1 : i64
    %lo = arith.andi %r1, %m : i64
    %k = arith.ori %hi, %lo : i64
    return %k : i64
  }
  func.func private @tl_at(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @gpu_tlines : !llvm.ptr
    %sz = layout.size @gpu_tline
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // The timeline of key (claiming a free slot, done 0, when claim): its
  // record, or null (absent, or no free slot).  O(GPU_TIMELINES).
  func.func private @tl_find(%key: i64, %claim: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @GPU_TIMELINES
    %hit = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %t = func.call @tl_at(%i) : (i64) -> !llvm.ptr
      %k = layout.load %t, @gpu_tline::@key atomic acquire : !llvm.ptr -> i64
      %same = arith.cmpi eq, %k, %key : i64
      %none = llvm.icmp "eq" %acc, %null : !llvm.ptr
      %take = arith.andi %same, %none : i1
      %r = llvm.select %take, %t, %acc : i1, !llvm.ptr
      scf.yield %r : !llvm.ptr
    }
    %found = llvm.icmp "ne" %hit, %null : !llvm.ptr
    %t1 = arith.constant true
    %nf = arith.xori %found, %t1 : i1
    %want = arith.andi %nf, %claim : i1
    %r = scf.if %want -> (!llvm.ptr) {
      %got = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
        %none = llvm.icmp "eq" %acc, %null : !llvm.ptr
        %y = scf.if %none -> (!llvm.ptr) {
          %t = func.call @tl_at(%i) : (i64) -> !llvm.ptr
          %dp = layout.addr %t, @gpu_tline::@done : !llvm.ptr
          %kp = layout.addr %t, @gpu_tline::@key : !llvm.ptr
          %old = llvm.cmpxchg %kp, %c0, %key acq_rel monotonic : !llvm.ptr, i64
          %won = llvm.extractvalue %old[1] : !llvm.struct<(i64, i1)>
          scf.if %won {
            llvm.store %c0, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          }
          %v = llvm.select %won, %t, %null : i1, !llvm.ptr
          scf.yield %v : !llvm.ptr
        } else {
          scf.yield %acc : !llvm.ptr
        }
        scf.yield %y : !llvm.ptr
      }
      scf.yield %got : !llvm.ptr
    } else {
      scf.yield %hit : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // How far the fences a waiter awaits have come: the retired fence (key
  // 0) or the timeline's largest completed fence (0 when unknown).
  func.func private @reached(%key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %glob = arith.cmpi eq, %key, %c0 : i64
    %r = scf.if %glob -> (i64) {
      %v = func.call @gpu_fence_retired() : () -> i64
      scf.yield %v : i64
    } else {
      %f = arith.constant false
      %t = func.call @tl_find(%key, %f) : (i64, i1) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %has = llvm.icmp "ne" %t, %null : !llvm.ptr
      %v = scf.if %has -> (i64) {
        %d = layout.load %t, @gpu_tline::@done atomic acquire : !llvm.ptr -> i64
        scf.yield %d : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }
  func.func private @waiter_at(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @gpu_waiters : !llvm.ptr
    %sz = layout.size @gpu_fwait
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Completes every armed waiter whose fence was reached (interrupt
  // context: async_done), passing err.  O(GPU_WAITERS x GPU_TIMELINES).
  func.func private @wake(%err: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @GPU_WAITERS
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = func.call @waiter_at(%i) : (i64) -> !llvm.ptr
      %tp = layout.addr %s, @gpu_fwait::@target : !llvm.ptr
      %tgt = llvm.load %tp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %armed = arith.cmpi ne, %tgt, %c0 : i64
      scf.if %armed {
        %key = layout.load %s, @gpu_fwait::@key atomic acquire : !llvm.ptr -> i64
        %r = func.call @reached(%key) : (i64) -> i64
        %ok = arith.cmpi uge, %r, %tgt : i64
        scf.if %ok {
          layout.store %err, %s, @gpu_fwait::@err atomic release : i64, !llvm.ptr
          %mine = llvm.atomicrmw xchg %tp, %c0 acq_rel : !llvm.ptr, i64
          %took = arith.cmpi ne, %mine, %c0 : i64
          scf.if %took {
            %w = layout.addr %s, @gpu_fwait::@w : !llvm.ptr
            llvm.call @vq_waiter_complete(%w, %c0) : (!llvm.ptr, i64) -> ()
          }
        }
      }
    }
    return
  }
  // Waits until fence f of key (0: the retired fence) was reached: 0 or
  // the completing request's -errno; -ETIMEDOUT after timeout_ns (at once
  // for timeout 0 when not reached), -EBUSY when every waiter slot is
  // taken.  The target is published after the key, before the state is
  // re-read; whoever swaps it back to 0 owns the completion.
  func.func private @wait_on(%key: i64, %f: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %etime = arith.constant -110 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r0 = func.call @reached(%key) : (i64) -> i64
    %already = arith.cmpi uge, %r0, %f : i64
    %now = arith.cmpi eq, %timeout, %c0 : i64
    cf.cond_br %already, ^ok, ^poll
  ^poll:
    cf.cond_br %now, ^late, ^claim
  ^claim:
    %n = layout.constant @GPU_WAITERS
    %slot = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %none = llvm.icmp "eq" %acc, %null : !llvm.ptr
      %y = scf.if %none -> (!llvm.ptr) {
        %s = func.call @waiter_at(%i) : (i64) -> !llvm.ptr
        %bp = layout.addr %s, @gpu_fwait::@busy : !llvm.ptr
        %old = llvm.cmpxchg %bp, %c0, %c1 acq_rel monotonic : !llvm.ptr, i64
        %won = llvm.extractvalue %old[1] : !llvm.struct<(i64, i1)>
        %v = llvm.select %won, %s, %null : i1, !llvm.ptr
        scf.yield %v : !llvm.ptr
      } else {
        scf.yield %acc : !llvm.ptr
      }
      scf.yield %y : !llvm.ptr
    }
    %got = llvm.icmp "ne" %slot, %null : !llvm.ptr
    cf.cond_br %got, ^arm, ^busy
  ^arm:
    %w = layout.addr %slot, @gpu_fwait::@w : !llvm.ptr
    llvm.call @vq_waiter_init(%w) : (!llvm.ptr) -> ()
    layout.store %key, %slot, @gpu_fwait::@key atomic release : i64, !llvm.ptr
    layout.store %c0, %slot, @gpu_fwait::@err atomic release : i64, !llvm.ptr
    %tp = layout.addr %slot, @gpu_fwait::@target : !llvm.ptr
    llvm.store %f, %tp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %r1 = func.call @reached(%key) : (i64) -> i64
    %now_ok = arith.cmpi uge, %r1, %f : i64
    %res = scf.if %now_ok -> (i64) {
      %mine = llvm.atomicrmw xchg %tp, %c0 acq_rel : !llvm.ptr, i64
      %took = arith.cmpi ne, %mine, %c0 : i64
      %v = scf.if %took -> (i64) {
        scf.yield %c0 : i64
      } else {
        %x = llvm.call @vq_waiter_result(%w) : (!llvm.ptr) -> i64
        %e = layout.load %slot, @gpu_fwait::@err atomic acquire : !llvm.ptr -> i64
        scf.yield %e : i64
      }
      scf.yield %v : i64
    } else {
      %gq = llvm.mlir.addressof @gpu_ctrlq : !llvm.ptr
      %q = func.call @load_q(%gq) : (!llvm.ptr) -> !llvm.ptr
      %global = arith.cmpi eq, %key, %c0 : i64
      %expired = scf.if %global -> (i1) {
        %x = llvm.call @vq_wait_unstolen(%q, %w, %timeout) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %x : i1
      } else {
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %dl = arith.addi %t0, %timeout : i64
        %x = llvm.call @vq_wait(%q, %w, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %x : i1
      }
      %r = scf.if %expired -> (i64) {
        %mine = llvm.atomicrmw xchg %tp, %c0 acq_rel : !llvm.ptr, i64
        %took = arith.cmpi ne, %mine, %c0 : i64
        %rr = scf.if %took -> (i64) {
          scf.yield %etime : i64
        } else {
          %x = llvm.call @vq_waiter_result(%w) : (!llvm.ptr) -> i64
          %e = layout.load %slot, @gpu_fwait::@err atomic acquire : !llvm.ptr -> i64
          scf.yield %e : i64
        }
        scf.yield %rr : i64
      } else {
        %x = llvm.call @vq_waiter_result(%w) : (!llvm.ptr) -> i64
        %e = layout.load %slot, @gpu_fwait::@err atomic acquire : !llvm.ptr -> i64
        scf.yield %e : i64
      }
      scf.yield %r : i64
    }
    %bp2 = layout.addr %slot, @gpu_fwait::@busy : !llvm.ptr
    llvm.store %c0, %bp2 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %res : i64
  ^ok:
    return %c0 : i64
  ^late:
    return %etime : i64
  ^busy:
    return %ebusy : i64
  }

  // Waits until fence f retired (gpu_fence_retired() >= f): 0,
  // -ETIMEDOUT after 10 s of guest time (60 s wall), -EBUSY when every waiter slot is taken.
  func.func @gpu_fence_wait(%f: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %timeout = arith.constant 10000000000 : i64
    %r = func.call @wait_on(%c0, %f, %timeout) : (i64, i64, i64) -> i64
    return %r : i64
  }
  // Waits until timeline (ctx, ring) signalled fence f (a request queued
  // with gpu_submit_3d_timeline): 0 or that request's -errno,
  // -ETIMEDOUT after timeout_ns (timeout 0: a poll), -EBUSY when every
  // waiter slot is taken.  A timeout abandons nothing: the request stays
  // queued and its stream in use until the timeline reaches f.
  func.func @gpu_fence_wait_ctx(%ctx: i64, %ring: i64, %f: i64, %timeout: i64) -> i64 {
    %k = func.call @tl_key(%ctx, %ring) : (i64, i64) -> i64
    %r = func.call @wait_on(%k, %f, %timeout) : (i64, i64, i64) -> i64
    return %r : i64
  }

  // Accounts for device resets not seen yet (a reset drops every host
  // context and resource): resources made before become dead
  // (gpu_resource_live, gpu_surface_live false), the context timelines
  // go, and a display change is reported, so the display listener (the
  // compositor) rebuilds its surfaces and renderer.  Idempotent; O(1)
  // plus O(GPU_TIMELINES).
  func.func private @after_reset() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %gd = llvm.mlir.addressof @gpu_dev : !llvm.ptr
    %d = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %d, %null : !llvm.ptr
    scf.if %has {
      %n = layout.load %d, @vdev::@resets atomic acquire : !llvm.ptr -> i64
      %gs = llvm.mlir.addressof @gpu_resets_seen : !llvm.ptr
      %old = llvm.atomicrmw xchg %gs, %n acq_rel : !llvm.ptr, i64
      %new = arith.cmpi ne, %old, %n : i64
      scf.if %new {
        %gnr = llvm.mlir.addressof @gpu_next_res : !llvm.ptr
        %fr = llvm.load %gnr atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %gfr = llvm.mlir.addressof @gpu_first_res : !llvm.ptr
        llvm.store %fr, %gfr atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %nt = layout.constant @GPU_TIMELINES
        scf.for %i = %c0 to %nt step %c1 : i64 {
          %tl = func.call @tl_at(%i) : (i64) -> !llvm.ptr
          layout.store %c0, %tl, @gpu_tline::@key atomic release : i64, !llvm.ptr
        }
        %p = llvm.mlir.addressof @gpu_disp_pending : !llvm.ptr
        llvm.store %c1, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %w = llvm.mlir.addressof @gpu_disp_wait : !llvm.ptr
        work.wake %w, %c0
      }
    }
    return
  }
  // Resets the device through the virtio core (virtio_reset: queues
  // collected and re-armed, every request in flight completed with an
  // error) and accounts for it (after_reset).  0 | -ENODEV | -EIO.
  func.func @gpu_reset() -> i64 {
    %enodev = arith.constant -19 : i64
    %drv_u = llvm.mlir.addressof @gpu_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %gd = llvm.mlir.addressof @gpu_dev : !llvm.ptr
    %d = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %d, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enodev : i64
    } else {
      %x = llvm.call @virtio_reset(%d) : (!llvm.ptr) -> i64
      func.call @after_reset() : () -> ()
      scf.yield %x : i64
    }
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // Was resource id made on the device as it is now (not before a reset
  // or a removal)?
  func.func @gpu_resource_live(%id: i64) -> i1 {
    %avail = func.call @gpu_available() : () -> i1
    %g = llvm.mlir.addressof @gpu_first_res : !llvm.ptr
    %first = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %newer = arith.cmpi uge, %id, %first : i64
    %r = arith.andi %avail, %newer : i1
    return %r : i1
  }

  // The device generation: changes whenever the device was reset or
  // probed again, i.e. whenever the host may have dropped every context
  // and resource.
  func.func @gpu_generation() -> i64 {
    %c32 = arith.constant 32 : i64
    %c0 = arith.constant 0 : i64
    %gp = llvm.mlir.addressof @gpu_probes : !llvm.ptr
    %p = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %gd = llvm.mlir.addressof @gpu_dev : !llvm.ptr
    %d = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %d, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %n = layout.load %d, @vdev::@resets atomic acquire : !llvm.ptr -> i64
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    %hi = arith.shli %p, %c32 : i64
    %g = arith.addi %hi, %r : i64
    return %g : i64
  }

  //===-- blob resources (VIRTIO_GPU_F_RESOURCE_BLOB) ---------------------===//

  // RESOURCE_CREATE_BLOB (0x010c): blob_mem GUEST (1) / HOST3D (2) /
  // HOST3D_GUEST (3), blob_flags MAPPABLE (1) | SHAREABLE (2) |
  // CROSS_DEVICE (4); blob_id names the host object (a context's
  // VIRGL_CCMD_PIPE_RESOURCE_CREATE); n backing entries (@sg, as for
  // ATTACH_BACKING; none for HOST3D) follow as the second buffer.  The
  // entries are DMA-mapped for the resource's life (unmapped on UNREF).
  // Counted (drv_enter) like ATTACH_BACKING: while the queue is published
  // the device and its PCI function (for the mapping) stay bound;
  // -ENODEV without a device.
  func.func @gpu_resource_create_blob(%id: i64, %ctx: i64, %mem: i64, %flags: i64, %blob_id: i64, %size: i64, %ents: !llvm.ptr, %n: i64) -> i64 {
    %enodev = arith.constant -19 : i64
    %drv_u = llvm.mlir.addressof @gpu_users : !llvm.ptr
    llvm.call @drv_enter(%drv_u) : (!llvm.ptr) -> ()
    %live = func.call @gpu_available() : () -> i1
    %r = scf.if %live -> (i64) {
      %x = func.call @create_blob(%id, %ctx, %mem, %flags, %blob_id, %size, %ents, %n) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %enodev : i64
    }
    llvm.call @drv_exit(%drv_u) : (!llvm.ptr) -> ()
    return %r : i64
  }
  func.func private @create_blob(%id: i64, %ctx: i64, %mem: i64, %flags: i64, %blob_id: i64, %size: i64, %ents: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t_cmd = arith.constant 268 : i64
    %ok_nodata = arith.constant 4352 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %clen = layout.size @gpu_resource_create_blob
    %esz = layout.size @gpu_mem_entry
    %sgsz = layout.size @sg
    %elen = arith.muli %n, %esz : i64
    %has = arith.cmpi ne, %n, %c0 : i64
    %dlen = arith.muli %n, %sgsz : i64
    %dsg = scf.if %has -> (!llvm.ptr) {
      %p = llvm.call @alloc(%dlen) : (i64) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %dn = llvm.icmp "eq" %dsg, %z : !llvm.ptr
    %dmiss = arith.andi %has, %dn : i1
    cf.cond_br %dmiss, ^nomem, ^map
  ^map:
    %pci = func.call @gpu_pci() : () -> !llvm.ptr
    %m = scf.if %has -> (i64) {
      %r = io.dma_map_sg %pci, %ents to_device %n into %dsg
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    %mok = arith.cmpi eq, %m, %c0 : i64
    cf.cond_br %mok, ^list, ^maperr
  ^maperr:
    func.call @free_nn(%dsg) : (!llvm.ptr) -> ()
    return %m : i64
  ^list:
    %lsz = arith.maxui %elen, %esz : i64
    %list = llvm.call @alloc_zeroed(%lsz) : (i64) -> !llvm.ptr
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nl = llvm.icmp "eq" %list, %z : !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    %nlc = arith.ori %nl, %nc : i1
    cf.cond_br %nlc, ^nomem_all(%list, %cmd : !llvm.ptr, !llvm.ptr), ^fill
  ^fill:
    scf.for %i = %c0 to %n step %c1 : i64 {
      %so = arith.muli %i, %sgsz : i64
      %de = llvm.getelementptr %dsg[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %addr = layout.load %de, @sg::@addr : !llvm.ptr -> i64
      %l = layout.load %de, @sg::@len : !llvm.ptr -> i64
      %o = arith.muli %i, %esz : i64
      %e = llvm.getelementptr %list[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l32 = arith.trunci %l : i64 to i32
      layout.store %addr, %e, @gpu_mem_entry::@addr : i64, !llvm.ptr
      layout.store %l32, %e, @gpu_mem_entry::@length : i32, !llvm.ptr
    }
    %ctx32 = arith.trunci %ctx : i64 to i32
    %id32 = arith.trunci %id : i64 to i32
    %mem32 = arith.trunci %mem : i64 to i32
    %fl32 = arith.trunci %flags : i64 to i32
    %n32 = arith.trunci %n : i64 to i32
    layout.store %ctx32, %cmd, @gpu_hdr::@ctx_id : i32, !llvm.ptr
    layout.store %id32, %cmd, @gpu_resource_create_blob::@resource_id : i32, !llvm.ptr
    layout.store %mem32, %cmd, @gpu_resource_create_blob::@blob_mem : i32, !llvm.ptr
    layout.store %fl32, %cmd, @gpu_resource_create_blob::@blob_flags : i32, !llvm.ptr
    layout.store %n32, %cmd, @gpu_resource_create_blob::@nr_entries : i32, !llvm.ptr
    layout.store %blob_id, %cmd, @gpu_resource_create_blob::@blob_id : i64, !llvm.ptr
    layout.store %size, %cmd, @gpu_resource_create_blob::@size : i64, !llvm.ptr
    %hlen = layout.size @gpu_hdr
    %resp = func.call @cmd_resp(%cmd, %clen) : (!llvm.ptr, i64) -> !llvm.ptr
    %xb = arith.select %has, %list, %z : !llvm.ptr
    %t = func.call @ctrl(%cmd, %clen, %xb, %elen, %resp, %hlen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%cmd) : (!llvm.ptr) -> ()
    llvm.call @free(%list) : (!llvm.ptr) -> ()
    %made = arith.cmpi eq, %t, %ok_nodata : i64
    %keep = arith.andi %made, %has : i1
    %drop = arith.xori %made, %has : i1
    %nomade = arith.cmpi ne, %t, %ok_nodata : i64
    %undo = arith.andi %nomade, %has : i1
    cf.cond_br %keep, ^keep, ^maybe_undo
  ^keep:
    %k = func.call @backing_add(%id, %n, %dsg) : (i64, i64, !llvm.ptr) -> i64
    %kok = arith.cmpi eq, %k, %c0 : i64
    %kr = arith.select %kok, %t, %k : i64
    return %kr : i64
  ^maybe_undo:
    cf.cond_br %undo, ^unmap, ^plain
  ^unmap:
    %u = llvm.call @dma_unmap_sg(%pci, %dsg, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%dsg) : (!llvm.ptr) -> ()
    %uok = arith.cmpi eq, %u, %c0 : i64
    %ur = arith.select %uok, %t, %u : i64
    return %ur : i64
  ^plain:
    return %t : i64
  ^nomem_all(%l2: !llvm.ptr, %c2: !llvm.ptr):
    func.call @free_nn(%l2) : (!llvm.ptr) -> ()
    func.call @free_nn(%c2) : (!llvm.ptr) -> ()
    scf.if %has {
      %u2 = llvm.call @dma_unmap_sg(%pci, %dsg, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    func.call @free_nn(%dsg) : (!llvm.ptr) -> ()
    return %enomem : i64
  ^nomem:
    return %enomem : i64
  }

  // RESOURCE_MAP_BLOB (0x0208): places a MAPPABLE host blob at offset in
  // the host-visible region (shmid 1); RESP_OK_MAP_INFO (0x1107) gives
  // the caching type (VIRTIO_GPU_MAP_CACHE_*), stored to *info.
  func.func @gpu_resource_map_blob(%id: i64, %ctx: i64, %off: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %t_cmd = arith.constant 520 : i64
    %enomem = arith.constant -12 : i64
    %clen = layout.size @gpu_resource_map_blob
    %rlen = layout.size @gpu_resp_map_info
    %z = llvm.mlir.zero : !llvm.ptr
    %resp = llvm.call @alloc_zeroed(%rlen) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "eq" %resp, %z : !llvm.ptr
    cf.cond_br %nr, ^nomem, ^send
  ^send:
    %cmd = func.call @cmd_new(%clen, %t_cmd, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    scf.if %nc {
    } else {
      %ctx32 = arith.trunci %ctx : i64 to i32
      %id32 = arith.trunci %id : i64 to i32
      layout.store %ctx32, %cmd, @gpu_hdr::@ctx_id : i32, !llvm.ptr
      layout.store %id32, %cmd, @gpu_resource_map_blob::@resource_id : i32, !llvm.ptr
      layout.store %off, %cmd, @gpu_resource_map_blob::@offset : i64, !llvm.ptr
    }
    %t = func.call @with_resp(%cmd, %clen, %resp, %rlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %mi32 = layout.load %resp, @gpu_resp_map_info::@map_info : !llvm.ptr -> i32
    %mi = arith.extui %mi32 : i32 to i64
    llvm.store %mi, %info : i64, !llvm.ptr
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    return %t : i64
  ^nomem:
    return %enomem : i64
  }

  // RESOURCE_UNMAP_BLOB (0x0209).
  func.func @gpu_resource_unmap_blob(%id: i64, %ctx: i64) -> i64 {
    %t_cmd = arith.constant 521 : i64
    %t = func.call @ctx_res(%t_cmd, %ctx, %id) : (i64, i64, i64) -> i64
    return %t : i64
  }

  // The host-visible region mapped at probe (null without one); *len gets
  // its size.
  func.func @gpu_hostmem(%len: !llvm.ptr) -> !llvm.ptr {
    %gl = llvm.mlir.addressof @gpu_hostmem_len : !llvm.ptr
    %l = llvm.load %gl : !llvm.ptr -> i64
    llvm.store %l, %len : i64, !llvm.ptr
    %gv = llvm.mlir.addressof @gpu_hostmem_va : !llvm.ptr
    %v = llvm.load %gv : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }

  // Bit k of the host-visible granule map (caller holds @gpu_hm_lock).
  func.func private @hm_word(%k: i64) -> (!llvm.ptr, i64) {
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @gpu_hm_map : !llvm.ptr
    %w = arith.shrui %k, %c6 : i64
    %p = llvm.getelementptr %g[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %b = arith.andi %k, %c63 : i64
    %m = arith.shli %c1, %b : i64
    return %p, %m : !llvm.ptr, i64
  }

  // Sets (on) or clears granules [first, first + n) of the map.
  func.func private @hm_mark(%first: i64, %n: i64, %on: i1) {
    %c1 = arith.constant 1 : i64
    %ones = arith.constant -1 : i64
    %end = arith.addi %first, %n : i64
    scf.for %k = %first to %end step %c1 : i64 {
      %p, %m = func.call @hm_word(%k) : (i64) -> (!llvm.ptr, i64)
      %v = llvm.load %p : !llvm.ptr -> i64
      %set = arith.ori %v, %m : i64
      %nm = arith.xori %m, %ones : i64
      %clr = arith.andi %v, %nm : i64
      %nv = arith.select %on, %set, %clr : i64
      llvm.store %nv, %p : i64, !llvm.ptr
    }
    return
  }

  // Places size bytes in the host-visible region: the offset of the first
  // of the GPU_HM_GRANULE granules reserved for the caller (first fit),
  // -ENOSPC when no run of free granules is long enough, -ENODEV without
  // a region.  Every RESOURCE_MAP_BLOB offset comes from here, so the
  // blobs of different renderers never overlap.  O(granules).
  func.func @gpu_hostmem_alloc(%size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %enospc = arith.constant -28 : i64
    %enodev = arith.constant -19 : i64
    %gran = layout.constant @GPU_HM_GRANULE
    %words = layout.constant @GPU_HM_WORDS
    %c64 = arith.constant 64 : i64
    %gl = llvm.mlir.addressof @gpu_hostmem_len : !llvm.ptr
    %len = llvm.load %gl : !llvm.ptr -> i64
    %nhave = arith.divui %len, %gran : i64
    %cap = arith.muli %words, %c64 : i64
    %ng = arith.minui %nhave, %cap : i64
    %none = arith.cmpi eq, %ng, %c0 : i64
    cf.cond_br %none, ^nodev, ^scan
  ^scan:
    %gm1 = arith.subi %gran, %c1 : i64
    %r0 = arith.addi %size, %gm1 : i64
    %need0 = arith.divui %r0, %gran : i64
    %need = arith.maxui %need0, %c1 : i64
    %l = llvm.mlir.addressof @gpu_hm_lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %res:3 = scf.for %k = %c0 to %ng step %c1 iter_args(%start = %c0, %run = %c0, %found = %m1) -> (i64, i64, i64) : i64 {
      %open = arith.cmpi slt, %found, %c0 : i64
      %o:3 = scf.if %open -> (i64, i64, i64) {
        %p, %m = func.call @hm_word(%k) : (i64) -> (!llvm.ptr, i64)
        %v = llvm.load %p : !llvm.ptr -> i64
        %bit = arith.andi %v, %m : i64
        %used = arith.cmpi ne, %bit, %c0 : i64
        %k1 = arith.addi %k, %c1 : i64
        %run1 = arith.addi %run, %c1 : i64
        %ns = arith.select %used, %k1, %start : i64
        %nr = arith.select %used, %c0, %run1 : i64
        %full = arith.cmpi eq, %nr, %need : i64
        %nf = arith.select %full, %ns, %found : i64
        scf.yield %ns, %nr, %nf : i64, i64, i64
      } else {
        scf.yield %start, %run, %found : i64, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
    }
    %got = arith.cmpi sge, %res#2, %c0 : i64
    %true = arith.constant true
    scf.if %got {
      func.call @hm_mark(%res#2, %need, %true) : (i64, i64, i1) -> ()
    }
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    %off = arith.muli %res#2, %gran : i64
    %r = arith.select %got, %off, %enospc : i64
    return %r : i64
  ^nodev:
    return %enodev : i64
  }

  // Returns the granules of gpu_hostmem_alloc(size) = off.
  func.func @gpu_hostmem_free(%off: i64, %size: i64) {
    %c1 = arith.constant 1 : i64
    %gran = layout.constant @GPU_HM_GRANULE
    %gm1 = arith.subi %gran, %c1 : i64
    %r0 = arith.addi %size, %gm1 : i64
    %need0 = arith.divui %r0, %gran : i64
    %need = arith.maxui %need0, %c1 : i64
    %first = arith.divui %off, %gran : i64
    %l = llvm.mlir.addressof @gpu_hm_lock : !llvm.ptr
    %false = arith.constant false
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    func.call @hm_mark(%first, %need, %false) : (i64, i64, i1) -> ()
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }

  // A Venus (Vulkan) context can be made: VIRGL, RESOURCE_BLOB and
  // CONTEXT_INIT negotiated, the VENUS capset (4) offered and a
  // host-visible region mapped (its replies and memory are mapped blobs).
  func.func @gpu_has_venus() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %need = arith.constant 25 : i64
    %f = func.call @gpu_features() : () -> i64
    %fm = arith.andi %f, %need : i64
    %hf = arith.cmpi eq, %fm, %need : i64
    %ver = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sz = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r4 = func.call @gpu_capset_find(%c4, %ver, %sz) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %h4 = arith.cmpi eq, %r4, %c0 : i64
    %gl = llvm.mlir.addressof @gpu_hostmem_len : !llvm.ptr
    %len = llvm.load %gl : !llvm.ptr -> i64
    %hm = arith.cmpi ne, %len, %c0 : i64
    %a = arith.andi %hf, %h4 : i1
    %r = arith.andi %a, %hm : i1
    return %r : i1
  }

  // A cross-domain context can be made (rutabaga's virtio-gpu
  // cross-domain context type, render/crossdomain.mlir): RESOURCE_BLOB
  // and CONTEXT_INIT negotiated, the CROSS_DOMAIN capset (5) offered and
  // a host-visible region mapped (its images are mapped host blobs).
  func.func @gpu_has_cross_domain() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %need = arith.constant 24 : i64
    %f = func.call @gpu_features() : () -> i64
    %fm = arith.andi %f, %need : i64
    %hf = arith.cmpi eq, %fm, %need : i64
    %ver = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sz = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r5 = func.call @gpu_capset_find(%c5, %ver, %sz) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %h5 = arith.cmpi eq, %r5, %c0 : i64
    %gl = llvm.mlir.addressof @gpu_hostmem_len : !llvm.ptr
    %len = llvm.load %gl : !llvm.ptr -> i64
    %hm = arith.cmpi ne, %len, %c0 : i64
    %a = arith.andi %hf, %h5 : i1
    %r = arith.andi %a, %hm : i1
    return %r : i1
  }

  // The device's 2D commands reach a display: false when VIRGL is
  // negotiated and every capability set offered is CROSS_DOMAIN (5).
  // That device is virtio-gpu-rutabaga with only the cross-domain
  // context: rutabaga then makes the cross-domain component the default
  // one (rutabaga_gfx rutabaga_core.rs RutabagaBuilder::build: gfxstream,
  // else virglrenderer, else cross-domain), which accepts 2D resources and
  // transfers without anything behind them, so its display is a Wayland
  // window instead (render/wayland.mlir).  O(capsets).
  func.func @gpu_2d_display() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %true = arith.constant true
    %f = func.call @gpu_features() : () -> i64
    %virgl = arith.andi %f, %c1 : i64
    %hv = arith.cmpi ne, %virgl, %c0 : i64
    %n = func.call @gpu_num_capsets() : () -> i64
    %mx = layout.constant @GPU_MAX_CAPSETS
    %nn = arith.minui %n, %mx : i64
    %some = arith.cmpi ne, %nn, %c0 : i64
    %g = llvm.mlir.addressof @gpu_capsets : !llvm.ptr
    %csz = layout.size @gpu_capset
    %only = scf.for %i = %c0 to %nn step %c1 iter_args(%all = %true) -> (i1) : i64 {
      %o = arith.muli %i, %csz : i64
      %e = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cid = layout.load %e, @gpu_capset::@id : !llvm.ptr -> i64
      %xd = arith.cmpi eq, %cid, %c5 : i64
      %a = arith.andi %all, %xd : i1
      scf.yield %a : i1
    }
    %a0 = arith.andi %hv, %some : i1
    %xdonly = arith.andi %a0, %only : i1
    %r = arith.xori %xdonly, %true : i1
    return %r : i1
  }

  //===-- cursor (queue 1, §5.7.6.10) -------------------------------------===//

  // UPDATE_CURSOR (0x0300) / MOVE_CURSOR (0x0301) on the cursor queue; the
  // device returns the buffer without a response.  resource 0 hides the
  // cursor; MOVE uses only the position.
  func.func private @cursor_cmd(%type: i64, %scanout: i64, %id: i64, %x: i64, %y: i64, %hx: i64, %hy: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %second = arith.constant 1000000000 : i64
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @gpu_cursorq : !llvm.ptr
    %q = func.call @load_q(%gq) : (!llvm.ptr) -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %z : !llvm.ptr
    cf.cond_br %noq, ^nodev, ^go
  ^go:
    %clen = layout.size @gpu_update_cursor
    %cmd = func.call @cmd_new(%clen, %type, %c0) : (i64, i64, i64) -> !llvm.ptr
    %nc = llvm.icmp "eq" %cmd, %z : !llvm.ptr
    cf.cond_br %nc, ^nomem, ^send
  ^send:
    %s32 = arith.trunci %scanout : i64 to i32
    %x32 = arith.trunci %x : i64 to i32
    %y32 = arith.trunci %y : i64 to i32
    %id32 = arith.trunci %id : i64 to i32
    %hx32 = arith.trunci %hx : i64 to i32
    %hy32 = arith.trunci %hy : i64 to i32
    layout.store %s32, %cmd, @gpu_update_cursor::@scanout_id : i32, !llvm.ptr
    layout.store %x32, %cmd, @gpu_update_cursor::@x : i32, !llvm.ptr
    layout.store %y32, %cmd, @gpu_update_cursor::@y : i32, !llvm.ptr
    layout.store %id32, %cmd, @gpu_update_cursor::@resource_id : i32, !llvm.ptr
    layout.store %hx32, %cmd, @gpu_update_cursor::@hot_x : i32, !llvm.ptr
    layout.store %hy32, %cmd, @gpu_update_cursor::@hot_y : i32, !llvm.ptr
    %got = func.call @request(%q, %cmd, %clen, %z, %c0, %z, %c0, %second) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%cmd) : (!llvm.ptr) -> ()
    %neg = arith.cmpi slt, %got, %c0 : i64
    %r = arith.select %neg, %got, %c0 : i64
    return %r : i64
  ^nomem:
    return %enomem : i64
  ^nodev:
    return %enodev : i64
  }
  // Shows resource id (a 64x64 B8G8R8A8 2D resource) as scanout's cursor
  // with hotspot (hx, hy) at (x, y); id 0 hides it.  0 or err.
  func.func @gpu_cursor_update(%scanout: i64, %id: i64, %x: i64, %y: i64, %hx: i64, %hy: i64) -> i64 {
    %t_cmd = arith.constant 768 : i64
    %r = func.call @cursor_cmd(%t_cmd, %scanout, %id, %x, %y, %hx, %hy) : (i64, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }
  // A cursor image: a 64 x 64 B8G8R8A8 2D resource (format 1, the
  // device's cursor size, §5.7.6.10) backed by the premultiplied
  // 0xAARRGGBB words px (stride 256 bytes; they must stay allocated while
  // the resource exists), transferred to the host.  The resource id, or
  // err.
  func.func @gpu_cursor_image(%px: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %bytes = arith.constant 16384 : i64
    %ok_nodata = arith.constant 4352 : i64
    %id = func.call @gpu_resource_id() : () -> i64
    %t = func.call @gpu_resource_create_2d(%id, %c1, %c64, %c64) : (i64, i64, i64, i64) -> i64
    %r = func.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^attach, ^out(%r : i64)
  ^attach:
    %esz = layout.size @sg
    %ent = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%ent, %c0, %px, %bytes) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %ta = func.call @gpu_resource_attach_backing(%id, %ent, %c1) : (i64, !llvm.ptr, i64) -> i64
    %ra = func.call @gpu_status(%ta, %ok_nodata) : (i64, i64) -> i64
    %aok = arith.cmpi eq, %ra, %c0 : i64
    cf.cond_br %aok, ^xfer, ^unref(%ra : i64)
  ^xfer:
    %tt = func.call @gpu_transfer_to_host_2d(%id, %c0, %c0, %c64, %c64, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> i64
    %rt = func.call @gpu_status(%tt, %ok_nodata) : (i64, i64) -> i64
    %tok = arith.cmpi eq, %rt, %c0 : i64
    cf.cond_br %tok, ^out(%id : i64), ^unref(%rt : i64)
  ^unref(%e: i64):
    %tu = func.call @gpu_resource_unref(%id) : (i64) -> i64
    %ru = func.call @gpu_status(%tu, %ok_nodata) : (i64, i64) -> i64
    func.call @cleanup_report(%ru) : (i64) -> ()
    cf.br ^out(%e : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @gpu_cursor_move(%scanout: i64, %x: i64, %y: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t_cmd = arith.constant 769 : i64
    %r = func.call @cursor_cmd(%t_cmd, %scanout, %c0, %x, %y, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  //===-- device state --------------------------------------------------===//

  func.func @gpu_available() -> i1 {
    %gq = llvm.mlir.addressof @gpu_ctrlq : !llvm.ptr
    %q = func.call @load_q(%gq) : (!llvm.ptr) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %q, %n_z : !llvm.ptr
    %true = arith.constant true
    %r = arith.xori %n, %true : i1
    return %r : i1
  }
  func.func @gpu_features() -> i64 {
    %g = llvm.mlir.addressof @gpu_feat : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @gpu_num_scanouts() -> i64 {
    %g = llvm.mlir.addressof @gpu_nscan : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @gpu_num_capsets() -> i64 {
    %g = llvm.mlir.addressof @gpu_ncapsets : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @gpu_edid() -> !llvm.ptr {
    %g = llvm.mlir.addressof @gpu_edid_buf : !llvm.ptr
    return %g : !llvm.ptr
  }
  func.func @gpu_edid_size() -> i64 {
    %g = llvm.mlir.addressof @gpu_edid_len : !llvm.ptr
    %v = llvm.load %g : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @gpu_display(%scanout: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %maxs = layout.constant @GPU_MAX_SCANOUTS
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %avail = func.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^check, ^nodev
  ^check:
    %n = func.call @gpu_num_scanouts() : () -> i64
    %inr = arith.cmpi ult, %scanout, %n : i64
    %max = arith.cmpi ult, %scanout, %maxs : i64
    %ok = arith.andi %inr, %max : i1
    cf.cond_br %ok, ^read, ^inval
  ^read:
    %g = llvm.mlir.addressof @gpu_pmodes : !llvm.ptr
    %src = layout.addr %g, @gpu_pmodes::@mode[%scanout] : !llvm.ptr
    %rlen = layout.size @gpu_rect
    %pl = llvm.mlir.addressof @gpu_pmodes_lock : !llvm.ptr
    llvm.call @spin_lock(%pl) : (!llvm.ptr) -> ()
    %d = llvm.call @memcpy(%out, %src, %rlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %en = layout.load %src, @gpu_display_one::@enabled : !llvm.ptr -> i32
    llvm.call @spin_unlock(%pl) : (!llvm.ptr) -> ()
    %z32 = arith.constant 0 : i32
    %on = arith.cmpi ne, %en, %z32 : i32
    %c1 = arith.constant 1 : i64
    %r = arith.select %on, %c1, %c0 : i64
    return %r : i64
  ^inval:
    return %einval : i64
  ^nodev:
    return %enodev : i64
  }

  func.func @gpu_display_gen() -> i64 {
    %g = llvm.mlir.addressof @gpu_disp_gen : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @gpu_display_listen(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %l = llvm.mlir.addressof @gpu_listen_lock : !llvm.ptr
    %gf = llvm.mlir.addressof @gpu_listen_fn : !llvm.ptr
    %gc = llvm.mlir.addressof @gpu_listen_ctx : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %cur = llvm.load %gf : !llvm.ptr -> !llvm.ptr
    %adding = llvm.icmp "ne" %fn, %null : !llvm.ptr
    %taken = llvm.icmp "ne" %cur, %null : !llvm.ptr
    %busy = arith.andi %adding, %taken : i1
    scf.if %busy {
    } else {
      llvm.store %fn, %gf : !llvm.ptr, !llvm.ptr
      llvm.store %ctx, %gc : !llvm.ptr, !llvm.ptr
    }
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    %r = arith.select %busy, %ebusy, %c0 : i64
    return %r : i64
  }

  //===-- surfaces ------------------------------------------------------===//

  func.func @gpu_surface_pixels(%s: !llvm.ptr) -> !llvm.ptr {
    %v = layout.load %s, @gpu_surface::@pixels : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }
  func.func @gpu_surface_stride(%s: !llvm.ptr) -> i64 {
    %v = layout.load %s, @gpu_surface::@stride : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @gpu_surface_id(%s: !llvm.ptr) -> i64 {
    %v = layout.load %s, @gpu_surface::@id : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @gpu_surface_width(%s: !llvm.ptr) -> i64 {
    %v = layout.load %s, @gpu_surface::@width : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @gpu_surface_height(%s: !llvm.ptr) -> i64 {
    %v = layout.load %s, @gpu_surface::@height : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @gpu_surface_map(%s: !llvm.ptr) -> !llvm.ptr {
    %v = layout.load %s, @gpu_surface::@map : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }

  func.func private @cleanup_report(%e: i64) {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_cleanup : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %pos = arith.subi %c0, %e : i64
      llvm.call @putu64(%pos) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return
  }

  func.func @gpu_surface_create(%w: i64, %h: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %maxd = arith.constant 16384 : i64
    %ok_nodata = arith.constant 4352 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %avail = func.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^dims, ^nodev
  ^dims:
    %wz = arith.cmpi eq, %w, %c0 : i64
    %hz = arith.cmpi eq, %h, %c0 : i64
    %wb = arith.cmpi ugt, %w, %maxd : i64
    %hb = arith.cmpi ugt, %h, %maxd : i64
    %b0 = arith.ori %wz, %hz : i1
    %b1 = arith.ori %wb, %hb : i1
    %bad = arith.ori %b0, %b1 : i1
    cf.cond_br %bad, ^inval, ^mem
  ^mem:
    %stride = arith.muli %w, %c4 : i64
    %size = arith.muli %stride, %h : i64
    // The backing stays attached to the host resource: a pinned group.
    %pinned = layout.constant @GRP_PINNED
    %px = llvm.call @grp_alloc_zeroed(%pinned, %size) : (i64, i64) -> !llvm.ptr
    %slen = layout.size @gpu_surface
    %s = llvm.call @alloc_zeroed(%slen) : (i64) -> !llvm.ptr
    %npx_z = llvm.mlir.zero : !llvm.ptr
    %npx = llvm.icmp "eq" %px, %npx_z : !llvm.ptr
    %ns_z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %ns_z : !llvm.ptr
    %nm = arith.ori %npx, %ns : i1
    cf.cond_br %nm, ^nomem(%px, %s : !llvm.ptr, !llvm.ptr), ^create
  ^create:
    %id = func.call @gpu_resource_id() : () -> i64
    %t = func.call @gpu_resource_create_2d(%id, %c2, %w, %h) : (i64, i64, i64, i64) -> i64
    %r = func.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
    %cok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %cok, ^attach, ^fail(%r : i64)
  ^attach:
    %entsz = layout.size @sg
    %ent = llvm.alloca %entsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%ent, %c0, %px, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %ta = func.call @gpu_resource_attach_backing(%id, %ent, %c1) : (i64, !llvm.ptr, i64) -> i64
    %ra = func.call @gpu_status(%ta, %ok_nodata) : (i64, i64) -> i64
    %aok = arith.cmpi eq, %ra, %c0 : i64
    cf.cond_br %aok, ^done, ^unref(%ra : i64)
  ^unref(%ea: i64):
    %tu = func.call @gpu_resource_unref(%id) : (i64) -> i64
    %ru = func.call @gpu_status(%tu, %ok_nodata) : (i64, i64) -> i64
    func.call @cleanup_report(%ru) : (i64) -> ()
    cf.br ^fail(%ea : i64)
  ^done:
    layout.store %px, %s, @gpu_surface::@pixels : !llvm.ptr, !llvm.ptr
    layout.store %stride, %s, @gpu_surface::@stride : i64, !llvm.ptr
    layout.store %id, %s, @gpu_surface::@id : i64, !llvm.ptr
    layout.store %w, %s, @gpu_surface::@width : i64, !llvm.ptr
    layout.store %h, %s, @gpu_surface::@height : i64, !llvm.ptr
    layout.store %m1, %s, @gpu_surface::@scanout : i64, !llvm.ptr
    llvm.store %s, %out : !llvm.ptr, !llvm.ptr
    return %c0 : i64
  ^fail(%e: i64):
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e : i64
  ^nomem(%a: !llvm.ptr, %b: !llvm.ptr):
    func.call @free_nn(%a) : (!llvm.ptr) -> ()
    func.call @free_nn(%b) : (!llvm.ptr) -> ()
    return %enomem : i64
  ^inval:
    return %einval : i64
  ^nodev:
    return %enodev : i64
  }

  // A 3D render target of context ctx (VIRGL_FORMAT_B8G8R8X8_UNORM,
  // bind RENDER_TARGET | SAMPLER_VIEW | SCANOUT, RESOURCE_CREATE_3D)
  // backed like a 2D surface by one guest buffer: the GPU renderer draws
  // it on the host, TRANSFER_FROM_HOST_3D copies it back for digests and
  // a CPU-rendered frame goes to it with TRANSFER_TO_HOST_3D.  Attached
  // to ctx.  Same object and teardown as gpu_surface_create.
  func.func @gpu_surface_create_3d(%w: i64, %h: i64, %ctx: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %maxd = arith.constant 16384 : i64
    %ok_nodata = arith.constant 4352 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    // PIPE_TEXTURE_2D, B8G8R8X8, RENDER_TARGET | SAMPLER_VIEW | SCANOUT.
    %tgt = arith.constant 2 : i64
    %fmt = arith.constant 2 : i64
    %bind = arith.constant 262154 : i64
    %avail = func.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^dims, ^nodev
  ^dims:
    %wz = arith.cmpi eq, %w, %c0 : i64
    %hz = arith.cmpi eq, %h, %c0 : i64
    %wb = arith.cmpi ugt, %w, %maxd : i64
    %hb = arith.cmpi ugt, %h, %maxd : i64
    %b0 = arith.ori %wz, %hz : i1
    %b1 = arith.ori %wb, %hb : i1
    %bad = arith.ori %b0, %b1 : i1
    cf.cond_br %bad, ^inval, ^mem
  ^mem:
    %stride = arith.muli %w, %c4 : i64
    %size = arith.muli %stride, %h : i64
    // The backing stays attached to the host resource: a pinned group.
    %pinned = layout.constant @GRP_PINNED
    %px = llvm.call @grp_alloc_zeroed(%pinned, %size) : (i64, i64) -> !llvm.ptr
    %slen = layout.size @gpu_surface
    %s = llvm.call @alloc_zeroed(%slen) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %npx = llvm.icmp "eq" %px, %z : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %z : !llvm.ptr
    %nm = arith.ori %npx, %ns : i1
    cf.cond_br %nm, ^nomem(%px, %s : !llvm.ptr, !llvm.ptr), ^create
  ^create:
    %id = func.call @gpu_resource_id() : () -> i64
    %t = func.call @gpu_resource_create_3d(%id, %tgt, %fmt, %bind, %w, %h) : (i64, i64, i64, i64, i64, i64) -> i64
    %r = func.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
    %cok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %cok, ^attach, ^fail(%r : i64)
  ^attach:
    %entsz = layout.size @sg
    %ent = llvm.alloca %entsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%ent, %c0, %px, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %ta = func.call @gpu_resource_attach_backing(%id, %ent, %c1) : (i64, !llvm.ptr, i64) -> i64
    %ra = func.call @gpu_status(%ta, %ok_nodata) : (i64, i64) -> i64
    %aok = arith.cmpi eq, %ra, %c0 : i64
    cf.cond_br %aok, ^ctx, ^unref(%ra : i64)
  ^ctx:
    %tc = func.call @gpu_ctx_attach_resource(%ctx, %id) : (i64, i64) -> i64
    %rc = func.call @gpu_status(%tc, %ok_nodata) : (i64, i64) -> i64
    %ccok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ccok, ^done, ^unref(%rc : i64)
  ^unref(%ea: i64):
    %tu = func.call @gpu_resource_unref(%id) : (i64) -> i64
    %ru = func.call @gpu_status(%tu, %ok_nodata) : (i64, i64) -> i64
    func.call @cleanup_report(%ru) : (i64) -> ()
    cf.br ^fail(%ea : i64)
  ^done:
    layout.store %px, %s, @gpu_surface::@pixels : !llvm.ptr, !llvm.ptr
    layout.store %stride, %s, @gpu_surface::@stride : i64, !llvm.ptr
    layout.store %id, %s, @gpu_surface::@id : i64, !llvm.ptr
    layout.store %w, %s, @gpu_surface::@width : i64, !llvm.ptr
    layout.store %h, %s, @gpu_surface::@height : i64, !llvm.ptr
    layout.store %m1, %s, @gpu_surface::@scanout : i64, !llvm.ptr
    llvm.store %s, %out : !llvm.ptr, !llvm.ptr
    return %c0 : i64
  ^fail(%e: i64):
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e : i64
  ^nomem(%a: !llvm.ptr, %b: !llvm.ptr):
    func.call @free_nn(%a) : (!llvm.ptr) -> ()
    func.call @free_nn(%b) : (!llvm.ptr) -> ()
    return %enomem : i64
  ^inval:
    return %einval : i64
  ^nodev:
    return %enodev : i64
  }

  // A blob surface of context ctx: the host object blob_id of ctx (a
  // Venus VkDeviceMemory exported as a dma-buf) wrapped by
  // RESOURCE_CREATE_BLOB (HOST3D, MAPPABLE | SHAREABLE) of size bytes,
  // placed by RESOURCE_MAP_BLOB in host-visible granules of its own
  // (gpu_hostmem_alloc) and shown by SET_SCANOUT_BLOB as w x h
  // B8G8R8X8 rows of stride bytes.  @pixels is a guest buffer of the
  // same rows (the CPU renderer's target; the owner copies it to @map).
  // Same object and teardown as gpu_surface_create.
  func.func @gpu_surface_create_blob(%w: i64, %h: i64, %stride: i64, %size: i64, %ctx: i64, %blob_id: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %maxd = arith.constant 16384 : i64
    %ok_nodata = arith.constant 4352 : i64
    %ok_map = arith.constant 4358 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %host3d = arith.constant 2 : i64
    %flags = arith.constant 3 : i64
    %avail = func.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^dims, ^nodev
  ^dims:
    %wz = arith.cmpi eq, %w, %c0 : i64
    %hz = arith.cmpi eq, %h, %c0 : i64
    %wb = arith.cmpi ugt, %w, %maxd : i64
    %hb = arith.cmpi ugt, %h, %maxd : i64
    %w4 = arith.muli %w, %c4 : i64
    %narrow = arith.cmpi ult, %stride, %w4 : i64
    %rows = arith.muli %stride, %h : i64
    %small = arith.cmpi ult, %size, %rows : i64
    %b0 = arith.ori %wz, %hz : i1
    %b1 = arith.ori %wb, %hb : i1
    %b2 = arith.ori %narrow, %small : i1
    %b01 = arith.ori %b0, %b1 : i1
    %bad = arith.ori %b01, %b2 : i1
    cf.cond_br %bad, ^inval, ^mem
  ^mem:
    %px = llvm.call @alloc_zeroed(%rows) : (i64) -> !llvm.ptr
    %slen = layout.size @gpu_surface
    %s = llvm.call @alloc_zeroed(%slen) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %npx = llvm.icmp "eq" %px, %z : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %z : !llvm.ptr
    %nm = arith.ori %npx, %ns : i1
    cf.cond_br %nm, ^nomem(%px, %s : !llvm.ptr, !llvm.ptr), ^place
  ^place:
    %off = func.call @gpu_hostmem_alloc(%size) : (i64) -> i64
    %placed = arith.cmpi sge, %off, %c0 : i64
    cf.cond_br %placed, ^create, ^fail(%off : i64)
  ^create:
    %id = func.call @gpu_resource_id() : () -> i64
    %t = func.call @gpu_resource_create_blob(%id, %ctx, %host3d, %flags, %blob_id, %size, %z, %c0) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r = func.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
    %cok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %cok, ^map, ^unplace(%r : i64)
  ^map:
    %info = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %tm = func.call @gpu_resource_map_blob(%id, %ctx, %off, %info) : (i64, i64, i64, !llvm.ptr) -> i64
    %rm = func.call @gpu_status(%tm, %ok_map) : (i64, i64) -> i64
    %mok = arith.cmpi eq, %rm, %c0 : i64
    cf.cond_br %mok, ^done, ^unref(%rm : i64)
  ^unref(%ea: i64):
    %tu = func.call @gpu_resource_unref(%id) : (i64) -> i64
    %ru = func.call @gpu_status(%tu, %ok_nodata) : (i64, i64) -> i64
    func.call @cleanup_report(%ru) : (i64) -> ()
    cf.br ^unplace(%ea : i64)
  ^unplace(%eu: i64):
    func.call @gpu_hostmem_free(%off, %size) : (i64, i64) -> ()
    cf.br ^fail(%eu : i64)
  ^done:
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hm = func.call @gpu_hostmem(%lenp) : (!llvm.ptr) -> !llvm.ptr
    %va = llvm.getelementptr %hm[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %px, %s, @gpu_surface::@pixels : !llvm.ptr, !llvm.ptr
    layout.store %stride, %s, @gpu_surface::@stride : i64, !llvm.ptr
    layout.store %id, %s, @gpu_surface::@id : i64, !llvm.ptr
    layout.store %w, %s, @gpu_surface::@width : i64, !llvm.ptr
    layout.store %h, %s, @gpu_surface::@height : i64, !llvm.ptr
    layout.store %m1, %s, @gpu_surface::@scanout : i64, !llvm.ptr
    layout.store %va, %s, @gpu_surface::@map : !llvm.ptr, !llvm.ptr
    layout.store %off, %s, @gpu_surface::@hoff : i64, !llvm.ptr
    layout.store %size, %s, @gpu_surface::@hsize : i64, !llvm.ptr
    llvm.store %s, %out : !llvm.ptr, !llvm.ptr
    return %c0 : i64
  ^fail(%e: i64):
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e : i64
  ^nomem(%a: !llvm.ptr, %b: !llvm.ptr):
    func.call @free_nn(%a) : (!llvm.ptr) -> ()
    func.call @free_nn(%b) : (!llvm.ptr) -> ()
    return %enomem : i64
  ^inval:
    return %einval : i64
  ^nodev:
    return %enodev : i64
  }

  // Slot of scanout n in @gpu_shown (n < GPU_MAX_SCANOUTS).
  func.func private @shown_slot(%n: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @gpu_shown : !llvm.ptr
    %p = llvm.getelementptr %g[%n] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @gpu_surface_scanout(%s: !llvm.ptr, %scanout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %ok_nodata = arith.constant 4352 : i64
    %einval = arith.constant -22 : i64
    %maxs = layout.constant @GPU_MAX_SCANOUTS
    %null = llvm.mlir.zero : !llvm.ptr
    %inr = arith.cmpi ult, %scanout, %maxs : i64
    cf.cond_br %inr, ^set, ^inval
  ^set:
    %id = func.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    %w = func.call @gpu_surface_width(%s) : (!llvm.ptr) -> i64
    %h = func.call @gpu_surface_height(%s) : (!llvm.ptr) -> i64
    %map = func.call @gpu_surface_map(%s) : (!llvm.ptr) -> !llvm.ptr
    %isblob = llvm.icmp "ne" %map, %null : !llvm.ptr
    %t = scf.if %isblob -> (i64) {
      // B8G8R8X8_UNORM (2), one plane at offset 0.
      %fmt = arith.constant 2 : i64
      %stride = func.call @gpu_surface_stride(%s) : (!llvm.ptr) -> i64
      %tb = func.call @set_scanout_blob(%scanout, %id, %w, %h, %fmt, %stride) : (i64, i64, i64, i64, i64, i64) -> i64
      scf.yield %tb : i64
    } else {
      %t2 = func.call @gpu_set_scanout(%scanout, %id, %c0, %c0, %w, %h) : (i64, i64, i64, i64, i64, i64) -> i64
      scf.yield %t2 : i64
    }
    %r = func.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      // s leaves the scanout it was tracked on; the surface s replaces
      // is no longer shown.
      %l = llvm.mlir.addressof @gpu_scan_lock : !llvm.ptr
      llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
      %old = layout.load %s, @gpu_surface::@scanout : !llvm.ptr -> i64
      %had = arith.cmpi sge, %old, %c0 : i64
      scf.if %had {
        %os = func.call @shown_slot(%old) : (i64) -> !llvm.ptr
        llvm.store %null, %os : !llvm.ptr, !llvm.ptr
      }
      %slot = func.call @shown_slot(%scanout) : (i64) -> !llvm.ptr
      %prev = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %someone = llvm.icmp "ne" %prev, %null : !llvm.ptr
      %other = llvm.icmp "ne" %prev, %s : !llvm.ptr
      %replaced = arith.andi %someone, %other : i1
      scf.if %replaced {
        layout.store %m1, %prev, @gpu_surface::@scanout : i64, !llvm.ptr
      }
      llvm.store %s, %slot : !llvm.ptr, !llvm.ptr
      layout.store %scanout, %s, @gpu_surface::@scanout : i64, !llvm.ptr
      llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    }
    return %r : i64
  ^inval:
    return %einval : i64
  }

  // s was created on the bound device (not on one removed since).
  func.func @gpu_surface_live(%s: !llvm.ptr) -> i1 {
    %avail = func.call @gpu_available() : () -> i1
    %id = func.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    %g = llvm.mlir.addressof @gpu_first_res : !llvm.ptr
    %first = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %newer = arith.cmpi uge, %id, %first : i64
    %r = arith.andi %avail, %newer : i1
    return %r : i1
  }

  // Returns a blob surface's host-visible granules (nothing for others).
  func.func private @release_blob_place(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %map = func.call @gpu_surface_map(%s) : (!llvm.ptr) -> !llvm.ptr
    %isblob = llvm.icmp "ne" %map, %null : !llvm.ptr
    scf.if %isblob {
      %off = layout.load %s, @gpu_surface::@hoff : !llvm.ptr -> i64
      %size = layout.load %s, @gpu_surface::@hsize : !llvm.ptr -> i64
      func.call @gpu_hostmem_free(%off, %size) : (i64, i64) -> ()
    }
    return
  }

  func.func @gpu_surface_destroy(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok_nodata = arith.constant 4352 : i64
    // A surface of a removed device: gpu_remove dropped its backing and
    // scanout; only the memory is left.
    %live = func.call @gpu_surface_live(%s) : (!llvm.ptr) -> i1
    cf.cond_br %live, ^device, ^dead
  ^dead:
    func.call @release_blob_place(%s) : (!llvm.ptr) -> ()
    %dpx = func.call @gpu_surface_pixels(%s) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @free(%dpx) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^device:
    %id = func.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %l = llvm.mlir.addressof @gpu_scan_lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    %sc = layout.load %s, @gpu_surface::@scanout : !llvm.ptr -> i64
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    %shown = arith.cmpi sge, %sc, %c0 : i64
    %r0 = scf.if %shown -> (i64) {
      %t = func.call @gpu_set_scanout(%sc, %c0, %c0, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64) -> i64
      %r = func.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
      %off = arith.cmpi eq, %r, %c0 : i64
      scf.if %off {
        llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
        %slot = func.call @shown_slot(%sc) : (i64) -> !llvm.ptr
        %cur = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %mine = llvm.icmp "eq" %cur, %s : !llvm.ptr
        scf.if %mine {
          llvm.store %null, %slot : !llvm.ptr, !llvm.ptr
        }
        layout.store %m1, %s, @gpu_surface::@scanout : i64, !llvm.ptr
        llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
      }
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    %ok0 = arith.cmpi eq, %r0, %c0 : i64
    cf.cond_br %ok0, ^kind, ^out(%r0 : i64)
  ^kind:
    %map = func.call @gpu_surface_map(%s) : (!llvm.ptr) -> !llvm.ptr
    %isblob = llvm.icmp "ne" %map, %null : !llvm.ptr
    cf.cond_br %isblob, ^unmap, ^detach
  ^unmap:
    // A blob has no guest backing: unmapped from the host-visible
    // region, its granules returned once the device let go of them.
    %tum = func.call @gpu_resource_unmap_blob(%id, %c0) : (i64, i64) -> i64
    %rum = func.call @gpu_status(%tum, %ok_nodata) : (i64, i64) -> i64
    %okum = arith.cmpi eq, %rum, %c0 : i64
    scf.if %okum {
      func.call @release_blob_place(%s) : (!llvm.ptr) -> ()
    }
    cf.cond_br %okum, ^unref, ^out(%rum : i64)
  ^detach:
    %td = func.call @gpu_resource_detach_backing(%id) : (i64) -> i64
    %rd = func.call @gpu_status(%td, %ok_nodata) : (i64, i64) -> i64
    %okd = arith.cmpi eq, %rd, %c0 : i64
    cf.cond_br %okd, ^unref, ^out(%rd : i64)
  ^unref:
    %tu = func.call @gpu_resource_unref(%id) : (i64) -> i64
    %ru = func.call @gpu_status(%tu, %ok_nodata) : (i64, i64) -> i64
    %px = func.call @gpu_surface_pixels(%s) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %ru : i64
  ^out(%e: i64):
    return %e : i64
  }

  //===-- probe ---------------------------------------------------------===//

  func.func private @print_err(%m: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %nl = arith.constant 10 : i8
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %e : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // EDID of scanout 0 (VIRTIO_GPU_F_EDID) into the driver's copy.
  func.func private @fetch_edid() -> i64 {
    %c0 = arith.constant 0 : i64
    %emax = layout.constant @GPU_EDID_MAX
    %rlen = layout.size @gpu_resp_edid
    %ok_edid = arith.constant 4356 : i64
    %enomem = arith.constant -12 : i64
    %eio = arith.constant -5 : i64
    %resp = llvm.call @alloc_zeroed(%rlen) : (i64) -> !llvm.ptr
    %nr_z = llvm.mlir.zero : !llvm.ptr
    %nr = llvm.icmp "eq" %resp, %nr_z : !llvm.ptr
    cf.cond_br %nr, ^nomem, ^get
  ^get:
    %t = func.call @gpu_get_edid(%c0, %resp) : (i64, !llvm.ptr) -> i64
    %r = func.call @gpu_status(%t, %ok_edid) : (i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %size32 = layout.load %resp, @gpu_resp_edid::@size : !llvm.ptr -> i32
    %size = arith.extui %size32 : i32 to i64
    %fits = arith.cmpi ule, %size, %emax : i64
    %r2 = scf.if %ok -> (i64) {
      %rr = scf.if %fits -> (i64) {
        %g = llvm.mlir.addressof @gpu_edid_buf : !llvm.ptr
        %src = layout.addr %resp, @gpu_resp_edid::@edid[%c0] : !llvm.ptr
        %d = llvm.call @memcpy(%g, %src, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %gl = llvm.mlir.addressof @gpu_edid_len : !llvm.ptr
        llvm.store %size, %gl : i64, !llvm.ptr
        %m = llvm.mlir.addressof @msg_edid : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @putu64(%size) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %eio : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %r : i64
    }
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    return %r2 : i64
  ^nomem:
    return %enomem : i64
  }

  // Capability sets (VIRTIO_GPU_F_VIRGL): reported and kept (the first
  // GPU_MAX_CAPSETS) for gpu_capset_find.
  func.func private @report_capsets() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ok_info = arith.constant 4354 : i64
    %enomem = arith.constant -12 : i64
    %n = func.call @gpu_num_capsets() : () -> i64
    %rlen = layout.size @gpu_resp_capset_info
    %resp = llvm.call @alloc_zeroed(%rlen) : (i64) -> !llvm.ptr
    %nr_z = llvm.mlir.zero : !llvm.ptr
    %nr = llvm.icmp "eq" %resp, %nr_z : !llvm.ptr
    cf.cond_br %nr, ^nomem, ^loop
  ^loop:
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %prev_ok = arith.cmpi eq, %acc, %c0 : i64
      %ri = scf.if %prev_ok -> (i64) {
        %t = func.call @gpu_get_capset_info(%i, %resp) : (i64, !llvm.ptr) -> i64
        %r = func.call @gpu_status(%t, %ok_info) : (i64, i64) -> i64
        %ok = arith.cmpi eq, %r, %c0 : i64
        scf.if %ok {
          %id32 = layout.load %resp, @gpu_resp_capset_info::@capset_id : !llvm.ptr -> i32
          %ver32 = layout.load %resp, @gpu_resp_capset_info::@capset_max_version : !llvm.ptr -> i32
          %sz32 = layout.load %resp, @gpu_resp_capset_info::@capset_max_size : !llvm.ptr -> i32
          %id = arith.extui %id32 : i32 to i64
          %ver = arith.extui %ver32 : i32 to i64
          %sz = arith.extui %sz32 : i32 to i64
          %mxc = layout.constant @GPU_MAX_CAPSETS
          %fits = arith.cmpi ult, %i, %mxc : i64
          scf.if %fits {
            %gcs = llvm.mlir.addressof @gpu_capsets : !llvm.ptr
            %csz = layout.size @gpu_capset
            %co = arith.muli %i, %csz : i64
            %ce = llvm.getelementptr %gcs[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            layout.store %id, %ce, @gpu_capset::@id : i64, !llvm.ptr
            layout.store %ver, %ce, @gpu_capset::@max_version : i64, !llvm.ptr
            layout.store %sz, %ce, @gpu_capset::@max_size : i64, !llvm.ptr
          }
          %m = llvm.mlir.addressof @msg_capset : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          llvm.call @putu64(%id) : (i64) -> ()
          %mv = llvm.mlir.addressof @msg_ver : !llvm.ptr
          llvm.call @puts(%mv) : (!llvm.ptr) -> ()
          llvm.call @putu64(%ver) : (i64) -> ()
          %ms = llvm.mlir.addressof @msg_size : !llvm.ptr
          llvm.call @puts(%ms) : (!llvm.ptr) -> ()
          llvm.call @putu64(%sz) : (i64) -> ()
          %nl = arith.constant 10 : i8
          llvm.call @putc(%nl) : (i8) -> ()
        }
        scf.yield %r : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %ri : i64
    }
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    return %res : i64
  ^nomem:
    return %enomem : i64
  }

  // Scanout 0's mode from the cached display layout: on, then W "x" H and
  // a newline; else off (a whole line).
  func.func private @report_scanout(%on_msg: !llvm.ptr, %off_msg: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rect = llvm.alloca %c1 x !llvm.array<4 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %en = func.call @gpu_display(%c0, %rect) : (i64, !llvm.ptr) -> i64
    %on = arith.cmpi eq, %en, %c1 : i64
    scf.if %on {
      %w32 = layout.load %rect, @gpu_rect::@width : !llvm.ptr -> i32
      %h32 = layout.load %rect, @gpu_rect::@height : !llvm.ptr -> i32
      %w = arith.extui %w32 : i32 to i64
      %h = arith.extui %h32 : i32 to i64
      llvm.call @puts(%on_msg) : (!llvm.ptr) -> ()
      llvm.call @putu64(%w) : (i64) -> ()
      %mx = llvm.mlir.addressof @msg_x : !llvm.ptr
      llvm.call @puts(%mx) : (!llvm.ptr) -> ()
      llvm.call @putu64(%h) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    } else {
      llvm.call @puts(%off_msg) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- display changes -------------------------------------------------===//

  // Compares scanout 0 of the cached layout with @gpu_seen and records it;
  // with `post`, a change goes on the event bus: EV_DISPLAY_CONNECTED (a =
  // 0, b = 1 enabled / 0 disabled) when it was enabled or disabled, then
  // EV_DISPLAY_RESIZED (a = width, b = height) when it is enabled at a
  // size other than the one last seen.
  func.func private @display_seen(%post: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rect = llvm.alloca %c1 x !llvm.array<4 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %en = func.call @gpu_display(%c0, %rect) : (i64, !llvm.ptr) -> i64
    %on = arith.cmpi eq, %en, %c1 : i64
    %on64 = arith.extui %on : i1 to i64
    %w32 = layout.load %rect, @gpu_rect::@width : !llvm.ptr -> i32
    %h32 = layout.load %rect, @gpu_rect::@height : !llvm.ptr -> i32
    %w0 = arith.extui %w32 : i32 to i64
    %h0 = arith.extui %h32 : i32 to i64
    %w = arith.select %on, %w0, %c0 : i64
    %h = arith.select %on, %h0, %c0 : i64
    %g = llvm.mlir.addressof @gpu_seen : !llvm.ptr
    %pw = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ph = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %won = llvm.load %g : !llvm.ptr -> i64
    %ww = llvm.load %pw : !llvm.ptr -> i64
    %wh = llvm.load %ph : !llvm.ptr -> i64
    llvm.store %on64, %g : i64, !llvm.ptr
    llvm.store %w, %pw : i64, !llvm.ptr
    llvm.store %h, %ph : i64, !llvm.ptr
    scf.if %post {
      %flip = arith.cmpi ne, %won, %on64 : i64
      scf.if %flip {
        %k = layout.constant @EV_DISPLAY_CONNECTED
        %e = llvm.call @evbus_post(%k, %c0, %on64, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      }
      %dw = arith.cmpi ne, %ww, %w : i64
      %dh = arith.cmpi ne, %wh, %h : i64
      %moved = arith.ori %dw, %dh : i1
      %resized = arith.andi %moved, %on : i1
      scf.if %resized {
        %k = layout.constant @EV_DISPLAY_RESIZED
        %e = llvm.call @evbus_post(%k, %w, %h, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      }
    }
    return
  }

  // Configuration-change callback (interrupt context; ctx is the device).
  // May run without a change when MSI-X entry 0 also serves the queues.
  func.func private @config_changed(%dev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %oer = layout.offset @gpu_cfg::@events_read
    %oec = layout.offset @gpu_cfg::@events_clear
    %ev = llvm.call @virtio_cfg_read32(%dev, %oer) : (!llvm.ptr, i64) -> i64
    %disp = arith.andi %ev, %c1 : i64
    %has = arith.cmpi ne, %disp, %c0 : i64
    scf.if %has {
      llvm.call @virtio_cfg_write32(%dev, %oec, %disp) : (!llvm.ptr, i64, i64) -> ()
      %p = llvm.mlir.addressof @gpu_disp_pending : !llvm.ptr
      llvm.store %c1, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %w = llvm.mlir.addressof @gpu_disp_wait : !llvm.ptr
      work.wake %w, %c0
    }
    return
  }

  // One display change: the layout again, the next generation, the report
  // and the listener.
  func.func private @display_changed() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ok_info = arith.constant 4353 : i64
    %t = func.call @gpu_get_display_info() : () -> i64
    %r = func.call @gpu_status(%t, %ok_info) : (i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %g = llvm.mlir.addressof @gpu_disp_gen : !llvm.ptr
      %old = llvm.atomicrmw add %g, %c1 acq_rel : !llvm.ptr, i64
      %gen = arith.addi %old, %c1 : i64
      %mon = llvm.mlir.addressof @msg_display : !llvm.ptr
      %moff = llvm.mlir.addressof @msg_display_off : !llvm.ptr
      func.call @report_scanout(%mon, %moff) : (!llvm.ptr, !llvm.ptr) -> ()
      %tr = arith.constant true
      func.call @display_seen(%tr) : (i1) -> ()
      %l = llvm.mlir.addressof @gpu_listen_lock : !llvm.ptr
      %gf = llvm.mlir.addressof @gpu_listen_fn : !llvm.ptr
      %gc = llvm.mlir.addressof @gpu_listen_ctx : !llvm.ptr
      llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
      %fn = llvm.load %gf : !llvm.ptr -> !llvm.ptr
      %ctx = llvm.load %gc : !llvm.ptr -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %some = llvm.icmp "ne" %fn, %null : !llvm.ptr
      scf.if %some {
        llvm.call %fn(%ctx, %gen) : !llvm.ptr, (!llvm.ptr, i64) -> ()
      }
      llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    } else {
      %m = llvm.mlir.addressof @msg_display_err : !llvm.ptr
      func.call @print_err(%m, %r) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // The display task: the wait object is re-armed before the stop and
  // pending flags are read, so a change (or gpu_remove's stop) reported
  // after the look ends the wait.  It leaves once the stop flag is set.
  func.func private @display_task(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %w = llvm.mlir.addressof @gpu_disp_wait : !llvm.ptr
    %p = llvm.mlir.addressof @gpu_disp_pending : !llvm.ptr
    %gs = llvm.mlir.addressof @gpu_disp_stop : !llvm.ptr
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %s = llvm.load %gs atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %run = arith.cmpi eq, %s, %c0 : i64
      scf.condition(%run)
    } do {
      %pend = llvm.atomicrmw xchg %p, %c0 acq_rel : !llvm.ptr, i64
      %has = arith.cmpi ne, %pend, %c0 : i64
      scf.if %has {
        func.call @display_changed() : () -> ()
      } else {
        %v = work.wait %w
      }
      scf.yield
    }
    return %c0 : i64
  }

  // Device set-up after DRIVER_OK; the queues are published already.
  func.func private @setup(%dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ok_info = arith.constant 4353 : i64
    %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
    %gf = llvm.mlir.addressof @gpu_feat : !llvm.ptr
    llvm.store %feat, %gf : i64, !llvm.ptr
    // Config (@gpu_cfg, §5.7.4).  Pending display events are acknowledged:
    // the display layout is read below (later ones reach config_changed).
    %oer = layout.offset @gpu_cfg::@events_read
    %oec = layout.offset @gpu_cfg::@events_clear
    %ons = layout.offset @gpu_cfg::@num_scanouts
    %onc = layout.offset @gpu_cfg::@num_capsets
    %ev = llvm.call @virtio_cfg_read32(%dev, %oer) : (!llvm.ptr, i64) -> i64
    llvm.call @virtio_cfg_write32(%dev, %oec, %ev) : (!llvm.ptr, i64, i64) -> ()
    %ns = llvm.call @virtio_cfg_read32(%dev, %ons) : (!llvm.ptr, i64) -> i64
    %nc = llvm.call @virtio_cfg_read32(%dev, %onc) : (!llvm.ptr, i64) -> i64
    %gns = llvm.mlir.addressof @gpu_nscan : !llvm.ptr
    llvm.store %ns, %gns : i64, !llvm.ptr
    %virgl = arith.andi %feat, %c1 : i64
    %hasv = arith.cmpi ne, %virgl, %c0 : i64
    %ncaps = arith.select %hasv, %nc, %c0 : i64
    %gnc = llvm.mlir.addressof @gpu_ncapsets : !llvm.ptr
    llvm.store %ncaps, %gnc : i64, !llvm.ptr
    %t = func.call @gpu_get_display_info() : () -> i64
    %r = func.call @gpu_status(%t, %ok_info) : (i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^edid, ^out(%r : i64)
  ^edid:
    %edb = arith.andi %feat, %c2 : i64
    %hase = arith.cmpi ne, %edb, %c0 : i64
    %re = scf.if %hase -> (i64) {
      %x = func.call @fetch_edid() : () -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %eok = arith.cmpi eq, %re, %c0 : i64
    cf.cond_br %eok, ^caps, ^out(%re : i64)
  ^caps:
    %rc = func.call @report_capsets() : () -> i64
    %cok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %cok, ^mode, ^out(%rc : i64)
  ^mode:
    %mon = llvm.mlir.addressof @msg_scanout : !llvm.ptr
    %moff = llvm.mlir.addressof @msg_noscan : !llvm.ptr
    func.call @report_scanout(%mon, %moff) : (!llvm.ptr, !llvm.ptr) -> ()
    %quiet = arith.constant false
    func.call @display_seen(%quiet) : (i1) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  func.func @gpu_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    // VIRGL (0), EDID (1), RESOURCE_BLOB (3), CONTEXT_INIT (4).
    %wanted = arith.constant 27 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @gpu_ctrlq : !llvm.ptr
    %gd = llvm.mlir.addressof @gpu_dev : !llvm.ptr
    %old = func.call @load_q(%gq) : (!llvm.ptr) -> !llvm.ptr
    %bound_z = llvm.mlir.zero : !llvm.ptr
    %bound = llvm.icmp "eq" %old, %bound_z : !llvm.ptr
    cf.cond_br %bound, ^open, ^busy
  ^open:
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %o = llvm.call @virtio_open(%pci, %wanted, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %opened = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %opened, ^queues, ^fail(%o : i64)
  ^queues:
    %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
    // The control queue carries vq_call requests and the asynchronous
    // fenced submissions (async_done); the cursor queue only vq_call.
    %adp = work.fn_addr @async_done
    %q = llvm.call @vq_create(%dev, %c0, %c0, %adp, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    cf.cond_br %noq, ^close(%enomem : i64), ^cursorq
  ^cursorq:
    %cq = llvm.call @vq_create(%dev, %c1, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %nocq = llvm.icmp "eq" %cq, %null : !llvm.ptr
    cf.cond_br %nocq, ^close(%enomem : i64), ^ok
  ^ok:
    // Display events from DRIVER_OK on reach config_changed.
    %cbp = work.fn_addr @config_changed
    llvm.call @virtio_set_config_cb(%dev, %cbp, %dev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
    %dok = arith.cmpi eq, %d, %c0 : i64
    cf.cond_br %dok, ^setup, ^close(%d : i64)
  ^setup:
    // Surfaces of an earlier (removed) device have lower resource ids.
    %gnr = llvm.mlir.addressof @gpu_next_res : !llvm.ptr
    %fr = llvm.load %gnr atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %gfr = llvm.mlir.addressof @gpu_first_res : !llvm.ptr
    llvm.store %fr, %gfr atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %gpb = llvm.mlir.addressof @gpu_probes : !llvm.ptr
    %c1pb = arith.constant 1 : i64
    %pbo = llvm.atomicrmw add %gpb, %c1pb acq_rel : !llvm.ptr, i64
    %rsn = layout.load %dev, @vdev::@resets atomic acquire : !llvm.ptr -> i64
    %grs = llvm.mlir.addressof @gpu_resets_seen : !llvm.ptr
    llvm.store %rsn, %grs atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %gcq = llvm.mlir.addressof @gpu_cursorq : !llvm.ptr
    llvm.store %cq, %gcq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    // Host-visible shared memory (VIRTIO_GPU_SHM_ID_HOST_VISIBLE, spec 7.4)
    // mapped write-combining (io/virtio.mlir virtio_shm_map) when present.
    %hvid = layout.constant @VIRTIO_GPU_SHM_ID_HOST_VISIBLE
    %wc = layout.constant @MEMTYPE_WC
    %hvlen = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hv = llvm.call @virtio_shm_map(%dev, %hvid, %wc, %hvlen) : (!llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
    %hvnone = llvm.icmp "eq" %hv, %null : !llvm.ptr
    scf.if %hvnone {
    } else {
      %hm = llvm.mlir.addressof @msg_hostmem : !llvm.ptr
      llvm.call @puts(%hm) : (!llvm.ptr) -> ()
      %hb = llvm.load %hvlen : !llvm.ptr -> i64
      llvm.call @putu64(%hb) : (i64) -> ()
      %hw = llvm.mlir.addressof @msg_wc : !llvm.ptr
      llvm.call @puts(%hw) : (!llvm.ptr) -> ()
      %ghv = llvm.mlir.addressof @gpu_hostmem_va : !llvm.ptr
      %ghl = llvm.mlir.addressof @gpu_hostmem_len : !llvm.ptr
      llvm.store %hv, %ghv : !llvm.ptr, !llvm.ptr
      llvm.store %hb, %ghl : i64, !llvm.ptr
    }
    %s = func.call @setup(%dev) : (!llvm.ptr) -> i64
    %sok = arith.cmpi eq, %s, %c0 : i64
    cf.cond_br %sok, ^done, ^unpublish(%s : i64)
  ^unpublish(%e: i64):
    llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
    llvm.store %null, %gcq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %gu = llvm.mlir.addressof @gpu_users : !llvm.ptr
    llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
    llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    cf.br ^fail(%e : i64)
  ^close(%ce: i64):
    llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
    cf.br ^fail(%ce : i64)
  ^done:
    // After a removal the display task reports this device's layout as a
    // display change first (the listener picks up the new GPU).
    %gl = llvm.mlir.addressof @gpu_lost : !llvm.ptr
    %lost = llvm.atomicrmw xchg %gl, %c0 acq_rel : !llvm.ptr, i64
    %relost = arith.cmpi ne, %lost, %c0 : i64
    scf.if %relost {
      %gp = llvm.mlir.addressof @gpu_disp_pending : !llvm.ptr
      llvm.store %c1, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %gs = llvm.mlir.addressof @gpu_disp_stop : !llvm.ptr
    llvm.store %c0, %gs atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    %gt = llvm.mlir.addressof @gpu_disp_task : !llvm.ptr
    %task = llvm.load %gt : !llvm.ptr -> !llvm.ptr
    %notask = llvm.icmp "eq" %task, %null : !llvm.ptr
    scf.if %notask {
      %nt = work.spawn @display_task(%null) io
      llvm.store %nt, %gt : !llvm.ptr, !llvm.ptr
    }
    return %c0 : i64
  ^fail(%err: i64):
    %m = llvm.mlir.addressof @msg_fail : !llvm.ptr
    func.call @print_err(%m, %err) : (!llvm.ptr, i64) -> ()
    return %err : i64
  ^busy:
    return %ebusy : i64
  }

  // Unmaps and frees every backing record (gpu_remove: no request is left
  // that could add or drop one).
  func.func private @backing_drop_all(%pci: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %xa = llvm.mlir.addressof @gpu_backings : !llvm.ptr
    %at = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %first = llvm.call @xa_find(%xa, %c0, %at) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %end = scf.while (%rec = %first) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %rec, %null : !llvm.ptr
      scf.condition(%more) %rec : !llvm.ptr
    } do {
    ^bb0(%rec: !llvm.ptr):
      %n = layout.load %rec, @gpu_backing::@n : !llvm.ptr -> i64
      %dsg = layout.load %rec, @gpu_backing::@dsg : !llvm.ptr -> !llvm.ptr
      %u = llvm.call @dma_unmap_sg(%pci, %dsg, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @free(%dsg) : (!llvm.ptr) -> ()
      llvm.call @free(%rec) : (!llvm.ptr) -> ()
      %id = llvm.load %at : !llvm.ptr -> i64
      %nx = arith.addi %id, %c1 : i64
      %wrap = arith.cmpi eq, %nx, %c0 : i64
      %next = scf.if %wrap -> (!llvm.ptr) {
        scf.yield %null : !llvm.ptr
      } else {
        %f = llvm.call @xa_find(%xa, %nx, %at) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
        scf.yield %f : !llvm.ptr
      }
      scf.yield %next : !llvm.ptr
    }
    llvm.call @xa_destroy(%xa) : (!llvm.ptr) -> ()
    return
  }

  // Release of the bound GPU (header): device closed, control queue
  // unpublished, display task stopped and joined, requests drained,
  // backing mappings dropped, scanout tracking and the cached layout
  // cleared, then the display listener is told (a display change whose
  // gpu_display answers -ENODEV).
  func.func @gpu_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @gpu_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    cf.cond_br %mine, ^release, ^other
  ^other:
    return %enodev : i64
  ^release:
    llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @gpu_ctrlq : !llvm.ptr
    llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    // The display task leaves its wait and is joined.
    %gs = llvm.mlir.addressof @gpu_disp_stop : !llvm.ptr
    llvm.store %c1, %gs atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    %w = llvm.mlir.addressof @gpu_disp_wait : !llvm.ptr
    work.wake %w, %c0
    %gt = llvm.mlir.addressof @gpu_disp_task : !llvm.ptr
    %task = llvm.load %gt : !llvm.ptr -> !llvm.ptr
    %hast = llvm.icmp "ne" %task, %null : !llvm.ptr
    scf.if %hast {
      %j = work.join %task
      llvm.store %null, %gt : !llvm.ptr, !llvm.ptr
    }
    %gp = llvm.mlir.addressof @gpu_disp_pending : !llvm.ptr
    llvm.store %c0, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %gu = llvm.mlir.addressof @gpu_users : !llvm.ptr
    llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
    func.call @backing_drop_all(%pci) : (!llvm.ptr) -> ()
    // No surface is on a scanout any more.
    %sl = llvm.mlir.addressof @gpu_scan_lock : !llvm.ptr
    %maxs = layout.constant @GPU_MAX_SCANOUTS
    llvm.call @spin_lock(%sl) : (!llvm.ptr) -> ()
    scf.for %n = %c0 to %maxs step %c1 : i64 {
      %slot = func.call @shown_slot(%n) : (i64) -> !llvm.ptr
      %s = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %s, %null : !llvm.ptr
      scf.if %some {
        layout.store %m1, %s, @gpu_surface::@scanout : i64, !llvm.ptr
        llvm.store %null, %slot : !llvm.ptr, !llvm.ptr
      }
    }
    llvm.call @spin_unlock(%sl) : (!llvm.ptr) -> ()
    %pl = llvm.mlir.addressof @gpu_pmodes_lock : !llvm.ptr
    %pm = llvm.mlir.addressof @gpu_pmodes : !llvm.ptr
    %pmsz = arith.constant 384 : i64
    %z8 = arith.constant 0 : i8
    llvm.call @spin_lock(%pl) : (!llvm.ptr) -> ()
    "llvm.intr.memset"(%pm, %z8, %pmsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    llvm.call @spin_unlock(%pl) : (!llvm.ptr) -> ()
    %gns = llvm.mlir.addressof @gpu_nscan : !llvm.ptr
    %gnc = llvm.mlir.addressof @gpu_ncapsets : !llvm.ptr
    %ge = llvm.mlir.addressof @gpu_edid_len : !llvm.ptr
    %gf = llvm.mlir.addressof @gpu_feat : !llvm.ptr
    llvm.store %c0, %gns : i64, !llvm.ptr
    llvm.store %c0, %gnc : i64, !llvm.ptr
    llvm.store %c0, %ge : i64, !llvm.ptr
    llvm.store %c0, %gf : i64, !llvm.ptr
    llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %gl = llvm.mlir.addressof @gpu_lost : !llvm.ptr
    llvm.store %c1, %gl atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %mr = llvm.mlir.addressof @msg_removed : !llvm.ptr
    llvm.call @puts(%mr) : (!llvm.ptr) -> ()
    // The loss is a display change for the listener.
    %gg = llvm.mlir.addressof @gpu_disp_gen : !llvm.ptr
    %old = llvm.atomicrmw add %gg, %c1 acq_rel : !llvm.ptr, i64
    %gen = arith.addi %old, %c1 : i64
    %ll = llvm.mlir.addressof @gpu_listen_lock : !llvm.ptr
    %glf = llvm.mlir.addressof @gpu_listen_fn : !llvm.ptr
    %glc = llvm.mlir.addressof @gpu_listen_ctx : !llvm.ptr
    llvm.call @spin_lock(%ll) : (!llvm.ptr) -> ()
    %fn = llvm.load %glf : !llvm.ptr -> !llvm.ptr
    %ctx = llvm.load %glc : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %fn, %null : !llvm.ptr
    scf.if %has {
      llvm.call %fn(%ctx, %gen) : !llvm.ptr, (!llvm.ptr, i64) -> ()
    }
    llvm.call @spin_unlock(%ll) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
