// The exchange with a Venus context shared by the compositor's renderer
// (render/vkrender.mlir, @vkr) and the column-decode compute context
// (render/vkcompute.mlir, @vkc): each embeds a @vn_link
// (guest/layout/vnlink.mlir) and passes its address.  The protocol is
// virglrenderer's Venus wire format (render/venus.mlir) carried by
// SUBMIT_3D (virtio/gpu.mlir):
//   * an exchange encodes commands into the link's stream; commands with
//     the reply bit write their replies into the reply stream, a mapped
//     HOST3D blob set with vkSetReplyCommandStreamMESA; vnl_ask fills the
//     part about to be written with 0xff (no command type), so a reply the
//     host never wrote is detected by vnl_ok / vnl_is;
//   * every submission first drains the CPU's write-combining buffers
//     (SFENCE): the reply stream, arenas and staging buffers are
//     host-visible memory mapped write-combining, and the host may read
//     them as soon as it sees the submission;
//   * vnl_flush submits the stream fenced on ring 0 (the context's CPU
//     timeline: the host has decoded and executed the commands) or ring 1
//     (the queue's timeline, VkDeviceQueueTimelineInfoMESA: the GPU
//     finished the queue's work) and waits for the fence;
//   * object ids are chosen by the guest (vnl_oid);
//   * host-visible buffers are Vulkan buffers whose memory is exported as
//     a HOST3D blob and mapped into the guest (vnl_host_buffer,
//     vnl_mapped, vnl_unmap), rounded to the 64 KiB host-memory granule.
//
//   vnl_open(l, name, nlen, size, stepp) -> 0 | -errno   context + reply
//       stream (*stepp: 1 context, 2 reply stream failed)
//   vnl_discover(l, api, qflag, out, stepp) -> 0 | -errno   VkInstance
//       (apiVersion api), the first physical device, its memory types
//       (into l) and the first queue family with the VkQueueFlags qflag:
//       out[0..3] = instance, physical device, queue family, the
//       properties' reply offset; the features and properties stay in the
//       reply stream until the next exchange (*stepp: 1 instance,
//       device or reply, 2 device older than api, 3 no such queue)
//   vnl_oid(l) -> id    vnl_enc(l) -> the stream
//   vnl_rd32(l, off), vnl_rd64(l, off) -> the reply stream's u32 / u64
//   vnl_ask(l, n)                         replies to [0, n) next
//   vnl_flush(l, ring), vnl_flush_fenced(l, ring, fence) -> 0 | -errno
//       (also the error of a vnl_spill since the last flush)
//   vnl_spill(l)   between two commands: the stream so far submitted
//       unfenced once it holds VN_SPILL bytes, so a long exchange (a
//       frame's command buffer) reaches the host in submissions the render
//       server's socket takes whole; the host decodes a context's
//       submissions in order, so the closing flush still fences them all
//   vnl_ok(l, off, type, incomplete), vnl_is(l, off, type) -> 0 | -EIO
//   vnl_first(a, b) -> a if it is an error, else b
//   vnl_memtype(l, bits, want) -> memory type index | -1
//   vnl_host_buffer(l, size, usage, out3) -> 0 | -errno  {buf, mem, size}
//   vnl_mapped(l, size, usage, b) -> 0 | -errno   b: @vkr_buf
//   vnl_unmap(l, b)
//   vnl_close(l, reply_size)              reply stream, context, encoder
// After a device reset (gpu_resource_live false) blobs and the context
// are only given back on the guest side: the host dropped them.
// The caller serialises use of one link (the renderer's task, the compute
// context's mutex).  Cost: O(stream bytes) per exchange plus one host
// round trip; vnl_memtype O(memory types).
module {
  llvm.func @virgl_free(!llvm.ptr)
  llvm.func @gpu_ctx_destroy(i64) -> i64
  llvm.func @gpu_resource_live(i64) -> i1
  llvm.func @gpu_ctx_create(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_ctx_id() -> i64
  llvm.func @gpu_fence_next() -> i64
  llvm.func @gpu_hostmem(!llvm.ptr) -> !llvm.ptr
  llvm.func @gpu_hostmem_alloc(i64) -> i64
  llvm.func @gpu_hostmem_free(i64, i64)
  llvm.func @gpu_resource_create_blob(i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_resource_id() -> i64
  llvm.func @gpu_resource_map_blob(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @gpu_resource_unmap_blob(i64, i64) -> i64
  llvm.func @gpu_resource_unref(i64) -> i64
  llvm.func @gpu_status(i64, i64) -> i64
  llvm.func @gpu_submit_3d(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @virgl_bytes(!llvm.ptr) -> i64
  llvm.func @virgl_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @virgl_error(!llvm.ptr) -> i64
  llvm.func @virgl_reset(!llvm.ptr)
  llvm.func @vn_allocate_memory(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_bind_buffer(!llvm.ptr, i64, i64, i64)
  llvm.func @vn_buffer_requirements(!llvm.ptr, i64, i64)
  llvm.func @vn_create_buffer(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @vn_destroy_buffer(!llvm.ptr, i64, i64)
  llvm.func @vn_free_memory(!llvm.ptr, i64, i64)
  llvm.func @vn_seek_reply(!llvm.ptr, i64)
  llvm.func @vn_set_reply(!llvm.ptr, i64, i64)
  llvm.func @vn_create_instance(!llvm.ptr, i64, i64)
  llvm.func @vn_enumerate_physical_devices(!llvm.ptr, i64, i64)
  llvm.func @vn_get_properties(!llvm.ptr, i64)
  llvm.func @vn_get_features(!llvm.ptr, i64)
  llvm.func @vn_get_queue_families(!llvm.ptr, i64)
  llvm.func @vn_get_memory_properties(!llvm.ptr, i64)

  // A fresh object id of the context (one task uses a renderer at a time).
  func.func @vnl_oid(%l: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = layout.load %l, @vn_link::@next_id : !llvm.ptr -> i64
    %n = arith.addi %v, %c1 : i64
    layout.store %n, %l, @vn_link::@next_id : i64, !llvm.ptr
    return %v : i64
  }
  func.func @vnl_enc(%l: !llvm.ptr) -> !llvm.ptr {
    %e = layout.load %l, @vn_link::@enc : !llvm.ptr -> !llvm.ptr
    return %e : !llvm.ptr
  }
  // The reply stream's u32 / u64 at byte off.
  func.func @vnl_rd32(%l: !llvm.ptr, %off: i64) -> i64 {
    %m = layout.load %l, @vn_link::@reply : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %m[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load volatile %p {alignment = 4 : i64} : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func @vnl_rd64(%l: !llvm.ptr, %off: i64) -> i64 {
    %m = layout.load %l, @vn_link::@reply : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %m[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load volatile %p {alignment = 4 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  // Starts an exchange whose replies fill [0, n) of the reply stream:
  // that area is set to 0xff (no reply command type) and the next reply
  // goes to offset 0.
  func.func @vnl_ask(%l: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %ff = arith.constant -1 : i8
    %m = layout.load %l, @vn_link::@reply : !llvm.ptr -> !llvm.ptr
    %d = llvm.call @memset(%m, %ff, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %e = func.call @vnl_enc(%l) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @vn_seek_reply(%e, %c0) : (!llvm.ptr, i64) -> ()
    return
  }
  // Submits the stream and waits: fenced with fence on ring (0: the
  // context's CPU timeline, once the host processed it; 1: the queue's,
  // once the GPU finished it).  0 or -errno.
  func.func @vnl_flush_fenced(%l: !llvm.ptr, %ring: i64, %fence: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok_nodata = arith.constant 4352 : i64
    %e = func.call @vnl_enc(%l) : (!llvm.ptr) -> !llvm.ptr
    %serr = layout.load %l, @vn_link::@spill_err : !llvm.ptr -> i64
    layout.store %c0, %l, @vn_link::@spill_err : i64, !llvm.ptr
    %eerr = llvm.call @virgl_error(%e) : (!llvm.ptr) -> i64
    %spilled = arith.cmpi ne, %serr, %c0 : i64
    %err = arith.select %spilled, %serr, %eerr : i64
    %bad = arith.cmpi ne, %err, %c0 : i64
    cf.cond_br %bad, ^out(%err : i64), ^send
  ^send:
    %n = llvm.call @virgl_bytes(%e) : (!llvm.ptr) -> i64
    %d = llvm.call @virgl_data(%e) : (!llvm.ptr) -> !llvm.ptr
    %ctx = layout.load %l, @vn_link::@ctx : !llvm.ptr -> i64
    // The host reads what the CPU wrote into write-combining mappings
    // (reply stream fill, frame arena, staging): drained first.
    io.device_fence store_store write_combining
    %t = llvm.call @gpu_submit_3d(%ctx, %d, %n, %fence, %ring) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %st = llvm.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
    cf.br ^out(%st : i64)
  ^out(%r: i64):
    llvm.call @virgl_reset(%e) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // vnl_spill (header): the first failure is kept for the next flush,
  // and the stream is dropped either way.
  func.func @vnl_spill(%l: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ok_nodata = arith.constant 4352 : i64
    %lim = layout.constant @VN_SPILL
    %e = func.call @vnl_enc(%l) : (!llvm.ptr) -> !llvm.ptr
    %n = llvm.call @virgl_bytes(%e) : (!llvm.ptr) -> i64
    %full = arith.cmpi uge, %n, %lim : i64
    scf.if %full {
      %eerr = llvm.call @virgl_error(%e) : (!llvm.ptr) -> i64
      %okenc = arith.cmpi eq, %eerr, %c0 : i64
      %st = scf.if %okenc -> (i64) {
        %d = llvm.call @virgl_data(%e) : (!llvm.ptr) -> !llvm.ptr
        %ctx = layout.load %l, @vn_link::@ctx : !llvm.ptr -> i64
        io.device_fence store_store write_combining
        %t = llvm.call @gpu_submit_3d(%ctx, %d, %n, %c0, %c0) : (i64, !llvm.ptr, i64, i64, i64) -> i64
        %s = llvm.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
        scf.yield %s : i64
      } else {
        scf.yield %eerr : i64
      }
      %old = layout.load %l, @vn_link::@spill_err : !llvm.ptr -> i64
      %none = arith.cmpi eq, %old, %c0 : i64
      %keep = arith.select %none, %st, %old : i64
      layout.store %keep, %l, @vn_link::@spill_err : i64, !llvm.ptr
      llvm.call @virgl_reset(%e) : (!llvm.ptr) -> ()
    }
    return
  }
  // @flush_fenced with a fresh fence.
  func.func @vnl_flush(%l: !llvm.ptr, %ring: i64) -> i64 {
    %fence = llvm.call @gpu_fence_next() : () -> i64
    %r = func.call @vnl_flush_fenced(%l, %ring, %fence) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
  // The reply at off is command type's with VkResult 0 (VK_SUCCESS; with
  // incomplete, VK_INCOMPLETE 5 too): 0, else -EIO.
  func.func @vnl_ok(%l: !llvm.ptr, %off: i64, %type: i64, %incomplete: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %eio = arith.constant -5 : i64
    %t = func.call @vnl_rd32(%l, %off) : (!llvm.ptr, i64) -> i64
    %ro = arith.addi %off, %c4 : i64
    %r = func.call @vnl_rd32(%l, %ro) : (!llvm.ptr, i64) -> i64
    %tok = arith.cmpi eq, %t, %type : i64
    %r0 = arith.cmpi eq, %r, %c0 : i64
    %r5 = arith.cmpi eq, %r, %c5 : i64
    %r5ok = arith.andi %r5, %incomplete : i1
    %rok = arith.ori %r0, %r5ok : i1
    %good = arith.andi %tok, %rok : i1
    %v = arith.select %good, %c0, %eio : i64
    return %v : i64
  }
  // The reply at off is command type's (a command without a result).
  func.func @vnl_is(%l: !llvm.ptr, %off: i64, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %t = func.call @vnl_rd32(%l, %off) : (!llvm.ptr, i64) -> i64
    %tok = arith.cmpi eq, %t, %type : i64
    %v = arith.select %tok, %c0, %eio : i64
    return %v : i64
  }
  // The first of the physical device's memory types in bits with all of
  // the flags want, or -1.
  func.func @vnl_memtype(%l: !llvm.ptr, %bits: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.load %l, @vn_link::@nmem : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %b = arith.shli %c1, %i : i64
      %inb = arith.andi %bits, %b : i64
      %allowed = arith.cmpi ne, %inb, %c0 : i64
      %f = layout.load %l, @vn_link::@memflags[%i] : !llvm.ptr -> i64
      %fw = arith.andi %f, %want : i64
      %has = arith.cmpi eq, %fw, %want : i64
      %free = arith.cmpi slt, %acc, %c0 : i64
      %ok0 = arith.andi %allowed, %has : i1
      %ok = arith.andi %ok0, %free : i1
      %v = arith.select %ok, %i, %acc : i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  // x rounded up to a multiple of the host-visible granule (blobs are
  // mapped in whole granules).
  func.func private @granules(%x: i64) -> i64 {
    %g = arith.constant 65535 : i64
    %ng = arith.constant -65536 : i64
    %a = arith.addi %x, %g : i64
    %r = arith.andi %a, %ng : i64
    return %r : i64
  }
  // a if it is an error, else b.
  func.func @vnl_first(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi ne, %a, %c0 : i64
    %r = arith.select %bad, %a, %b : i64
    return %r : i64
  }
  // A buffer of size bytes (usage flags) bound to host-visible, coherent
  // memory of its own (whole granules: the allocation is exported as a
  // blob): out[0..2] = buffer, memory, allocation size.  0 or -errno;
  // what was made is destroyed again.
  func.func @vnl_host_buffer(%l: !llvm.ptr, %size: i64, %usage: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c36 = arith.constant 36 : i64
    %c52 = arith.constant 52 : i64
    %c56 = arith.constant 56 : i64
    %t21 = arith.constant 21 : i64
    %t28 = arith.constant 28 : i64
    %t30 = arith.constant 30 : i64
    %t50 = arith.constant 50 : i64
    %enodev = arith.constant -19 : i64
    %false = arith.constant false
    %e = func.call @vnl_enc(%l) : (!llvm.ptr) -> !llvm.ptr
    %dev = layout.load %l, @vn_link::@device : !llvm.ptr -> i64
    %buf = func.call @vnl_oid(%l) : (!llvm.ptr) -> i64
    func.call @vnl_ask(%l, %c56) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_create_buffer(%e, %dev, %size, %usage, %buf) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @vn_buffer_requirements(%e, %dev, %buf) : (!llvm.ptr, i64, i64) -> ()
    %f0 = func.call @vnl_flush(%l, %c0) : (!llvm.ptr, i64) -> i64
    %k0 = func.call @vnl_ok(%l, %c0, %t50, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %k1 = func.call @vnl_is(%l, %c24, %t30) : (!llvm.ptr, i64, i64) -> i64
    %e0 = func.call @vnl_first(%f0, %k0) : (i64, i64) -> i64
    %made = arith.cmpi eq, %e0, %c0 : i64
    cf.cond_br %made, ^reqs, ^out(%e0 : i64)
  ^reqs:
    %okr = arith.cmpi eq, %k1, %c0 : i64
    cf.cond_br %okr, ^type, ^no_buf(%k1 : i64)
  ^type:
    %rsize = func.call @vnl_rd64(%l, %c36) : (!llvm.ptr, i64) -> i64
    %bits = func.call @vnl_rd32(%l, %c52) : (!llvm.ptr, i64) -> i64
    %mt = func.call @vnl_memtype(%l, %bits, %c6) : (!llvm.ptr, i64, i64) -> i64
    %hasmt = arith.cmpi sge, %mt, %c0 : i64
    cf.cond_br %hasmt, ^alloc, ^no_buf(%enodev : i64)
  ^alloc:
    %asz = func.call @granules(%rsize) : (i64) -> i64
    %mem = func.call @vnl_oid(%l) : (!llvm.ptr) -> i64
    func.call @vnl_ask(%l, %c32) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_allocate_memory(%e, %dev, %asz, %mt, %mem) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @vn_bind_buffer(%e, %dev, %buf, %mem) : (!llvm.ptr, i64, i64, i64) -> ()
    %f1 = func.call @vnl_flush(%l, %c0) : (!llvm.ptr, i64) -> i64
    %k2 = func.call @vnl_ok(%l, %c0, %t21, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %k3 = func.call @vnl_ok(%l, %c24, %t28, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %e1 = func.call @vnl_first(%f1, %k2) : (i64, i64) -> i64
    %got = arith.cmpi eq, %e1, %c0 : i64
    cf.cond_br %got, ^bound, ^no_buf(%e1 : i64)
  ^bound:
    %okb = arith.cmpi eq, %k3, %c0 : i64
    cf.cond_br %okb, ^done, ^no_mem(%k3 : i64)
  ^done:
    llvm.store %buf, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %mem, %o1 : i64, !llvm.ptr
    llvm.store %asz, %o2 : i64, !llvm.ptr
    return %c0 : i64
  ^no_mem(%em: i64):
    llvm.call @vn_free_memory(%e, %dev, %mem) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^no_buf(%em : i64)
  ^no_buf(%eb: i64):
    llvm.call @vn_destroy_buffer(%e, %dev, %buf) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^out(%eb : i64)
  ^out(%r: i64):
    return %r : i64
  }
  // A host buffer (@host_buffer) exported as a mappable HOST3D blob and
  // mapped into the guest: b's fields.  0 or -errno.
  func.func @vnl_mapped(%l: !llvm.ptr, %size: i64, %usage: i64, %b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ok_nodata = arith.constant 4352 : i64
    %ok_map = arith.constant 4358 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ctx = layout.load %l, @vn_link::@ctx : !llvm.ptr -> i64
    %o = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = func.call @vnl_host_buffer(%l, %size, %usage, %o) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %made = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %made, ^blob, ^out(%r : i64)
  ^blob:
    %buf = llvm.load %o : !llvm.ptr -> i64
    %o1 = llvm.getelementptr %o[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %o[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %mem = llvm.load %o1 : !llvm.ptr -> i64
    %asz = llvm.load %o2 : !llvm.ptr -> i64
    %res = llvm.call @gpu_resource_id() : () -> i64
    %host3d = arith.constant 2 : i64
    %tb = llvm.call @gpu_resource_create_blob(%res, %ctx, %host3d, %c1, %mem, %asz, %z, %c0) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %sb = llvm.call @gpu_status(%tb, %ok_nodata) : (i64, i64) -> i64
    %okblob = arith.cmpi eq, %sb, %c0 : i64
    cf.cond_br %okblob, ^place, ^no_mem(%sb : i64)
  ^place:
    %hoff = llvm.call @gpu_hostmem_alloc(%asz) : (i64) -> i64
    %placed = arith.cmpi sge, %hoff, %c0 : i64
    cf.cond_br %placed, ^map, ^no_res(%hoff : i64)
  ^map:
    %info = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %tm = llvm.call @gpu_resource_map_blob(%res, %ctx, %hoff, %info) : (i64, i64, i64, !llvm.ptr) -> i64
    %sm = llvm.call @gpu_status(%tm, %ok_map) : (i64, i64) -> i64
    %okm = arith.cmpi eq, %sm, %c0 : i64
    cf.cond_br %okm, ^done, ^no_place(%sm : i64)
  ^done:
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hm = llvm.call @gpu_hostmem(%lenp) : (!llvm.ptr) -> !llvm.ptr
    %va = llvm.getelementptr %hm[%hoff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %buf, %b, @vkr_buf::@buf : i64, !llvm.ptr
    layout.store %mem, %b, @vkr_buf::@mem : i64, !llvm.ptr
    layout.store %res, %b, @vkr_buf::@res : i64, !llvm.ptr
    layout.store %va, %b, @vkr_buf::@map : !llvm.ptr, !llvm.ptr
    layout.store %hoff, %b, @vkr_buf::@hoff : i64, !llvm.ptr
    layout.store %asz, %b, @vkr_buf::@size : i64, !llvm.ptr
    return %c0 : i64
  ^no_place(%ep: i64):
    llvm.call @gpu_hostmem_free(%hoff, %asz) : (i64, i64) -> ()
    cf.br ^no_res(%ep : i64)
  ^no_res(%er: i64):
    %u = llvm.call @gpu_resource_unref(%res) : (i64) -> i64
    cf.br ^no_mem(%er : i64)
  ^no_mem(%em: i64):
    %e = func.call @vnl_enc(%l) : (!llvm.ptr) -> !llvm.ptr
    %dev = layout.load %l, @vn_link::@device : !llvm.ptr -> i64
    llvm.call @vn_free_memory(%e, %dev, %mem) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_destroy_buffer(%e, %dev, %buf) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^out(%em : i64)
  ^out(%rr: i64):
    return %rr : i64
  }
  // Unmaps and releases the blob of a mapped buffer (its Vulkan objects
  // go with the context or are destroyed by the caller).
  // Drops a mapped blob (resource res at host-memory range [hoff, hoff +
  // size)): unmapped and unreferenced on the device that made it; after a
  // device reset (gpu_resource_live false) the host has dropped it, so its
  // range is only given back.
  func.func private @drop_blob(%l: !llvm.ptr, %res: i64, %hoff: i64, %size: i64) {
    %c0 = arith.constant 0 : i64
    %ok_nodata = arith.constant 4352 : i64
    %t1 = arith.constant true
    %has = arith.cmpi ne, %res, %c0 : i64
    scf.if %has {
      %live = llvm.call @gpu_resource_live(%res) : (i64) -> i1
      %freed = scf.if %live -> (i1) {
        %ctx = layout.load %l, @vn_link::@ctx : !llvm.ptr -> i64
        %tu = llvm.call @gpu_resource_unmap_blob(%res, %ctx) : (i64, i64) -> i64
        %su = llvm.call @gpu_status(%tu, %ok_nodata) : (i64, i64) -> i64
        %off = arith.cmpi eq, %su, %c0 : i64
        %t = llvm.call @gpu_resource_unref(%res) : (i64) -> i64
        scf.yield %off : i1
      } else {
        scf.yield %t1 : i1
      }
      scf.if %freed {
        llvm.call @gpu_hostmem_free(%hoff, %size) : (i64, i64) -> ()
      }
    }
    return
  }
  func.func @vnl_unmap(%l: !llvm.ptr, %b: !llvm.ptr) {
    %res = layout.load %b, @vkr_buf::@res : !llvm.ptr -> i64
    %hoff = layout.load %b, @vkr_buf::@hoff : !llvm.ptr -> i64
    %size = layout.load %b, @vkr_buf::@size : !llvm.ptr -> i64
    func.call @drop_blob(%l, %res, %hoff, %size) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }
  // Closes the link: the reply stream (size bytes) and the context (on
  // the device that made them: after a reset the host has dropped both),
  // then the stream encoder.
  func.func @vnl_close(%l: !llvm.ptr, %size: i64) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rres = layout.load %l, @vn_link::@reply_res : !llvm.ptr -> i64
    %hoff = layout.load %l, @vn_link::@reply_hoff : !llvm.ptr -> i64
    %live = llvm.call @gpu_resource_live(%rres) : (i64) -> i1
    func.call @drop_blob(%l, %rres, %hoff, %size) : (!llvm.ptr, i64, i64, i64) -> ()
    %ctx = layout.load %l, @vn_link::@ctx : !llvm.ptr -> i64
    %hasc = arith.cmpi ne, %ctx, %c0 : i64
    %norep = arith.cmpi eq, %rres, %c0 : i64
    %cur = arith.ori %live, %norep : i1
    %destroy = arith.andi %hasc, %cur : i1
    scf.if %destroy {
      %t = llvm.call @gpu_ctx_destroy(%ctx) : (i64) -> i64
    }
    %enc = layout.load %l, @vn_link::@enc : !llvm.ptr -> !llvm.ptr
    %ne = llvm.icmp "ne" %enc, %z : !llvm.ptr
    scf.if %ne {
      llvm.call @virgl_free(%enc) : (!llvm.ptr) -> ()
    }
    return
  }
  // vnl_discover (header): instance, first physical device, its
  // features, memory types (into the link), queue families and
  // properties in one exchange of replies at fixed offsets: instance at 0
  // (24 bytes), physical device at 24 (36), features at 60 (232: member
  // k's VkBool32 at 72 + 4 k), memory properties at 292 (484: count at
  // 304, {flags, heap} pairs from 316), queue families at 776 (24 + 24
  // per family, at most 8), properties last (*out[3]: apiVersion at +12,
  // deviceName at +40, VkPhysicalDeviceLimits from +320).
  func.func @vnl_discover(%l: !llvm.ptr, %api: i64, %qflag: i64, %out: !llvm.ptr, %stepp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c24 = arith.constant 24 : i64
    %c60 = arith.constant 60 : i64
    %c292 = arith.constant 292 : i64
    %c304 = arith.constant 304 : i64
    %c316 = arith.constant 316 : i64
    %c776 = arith.constant 776 : i64
    %c788 = arith.constant 788 : i64
    %c800 = arith.constant 800 : i64
    %c4096 = arith.constant 4096 : i64
    %enodev = arith.constant -19 : i64
    %true = arith.constant true
    %false = arith.constant false
    %e = func.call @vnl_enc(%l) : (!llvm.ptr) -> !llvm.ptr
    %inst = func.call @vnl_oid(%l) : (!llvm.ptr) -> i64
    %pd = func.call @vnl_oid(%l) : (!llvm.ptr) -> i64
    llvm.store %inst, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pd, %o1 : i64, !llvm.ptr
    func.call @vnl_ask(%l, %c4096) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_create_instance(%e, %api, %inst) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_enumerate_physical_devices(%e, %inst, %pd) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @vn_get_features(%e, %pd) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_get_memory_properties(%e, %pd) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_get_queue_families(%e, %pd) : (!llvm.ptr, i64) -> ()
    llvm.call @vn_get_properties(%e, %pd) : (!llvm.ptr, i64) -> ()
    %f = func.call @vnl_flush(%l, %c0) : (!llvm.ptr, i64) -> i64
    %k0 = func.call @vnl_ok(%l, %c0, %c0, %false) : (!llvm.ptr, i64, i64, i1) -> i64
    %k1 = func.call @vnl_ok(%l, %c24, %c2, %true) : (!llvm.ptr, i64, i64, i1) -> i64
    %k2 = func.call @vnl_is(%l, %c60, %c3) : (!llvm.ptr, i64, i64) -> i64
    %k3 = func.call @vnl_is(%l, %c292, %c8) : (!llvm.ptr, i64, i64) -> i64
    %k4 = func.call @vnl_is(%l, %c776, %c7) : (!llvm.ptr, i64, i64) -> i64
    %nq0 = func.call @vnl_rd32(%l, %c788) : (!llvm.ptr, i64) -> i64
    %nq = arith.minui %nq0, %c8 : i64
    %qb = arith.muli %nq, %c24 : i64
    %poff = arith.addi %c800, %qb : i64
    llvm.store %poff, %o3 : i64, !llvm.ptr
    %k5 = func.call @vnl_is(%l, %poff, %c6) : (!llvm.ptr, i64, i64) -> i64
    %a0 = func.call @vnl_first(%f, %k0) : (i64, i64) -> i64
    %a1 = func.call @vnl_first(%a0, %k1) : (i64, i64) -> i64
    %a2 = func.call @vnl_first(%a1, %k2) : (i64, i64) -> i64
    %a3 = func.call @vnl_first(%a2, %k3) : (i64, i64) -> i64
    %a4 = func.call @vnl_first(%a3, %k4) : (i64, i64) -> i64
    %a5 = func.call @vnl_first(%a4, %k5) : (i64, i64) -> i64
    %good = arith.cmpi eq, %a5, %c0 : i64
    cf.cond_br %good, ^version, ^fail(%c1, %a5 : i64, i64)
  ^version:
    %pa = arith.addi %poff, %c12 : i64
    %got = func.call @vnl_rd32(%l, %pa) : (!llvm.ptr, i64) -> i64
    %new = arith.cmpi uge, %got, %api : i64
    cf.cond_br %new, ^types, ^fail(%c2, %enodev : i64, i64)
  ^types:
    %nm0 = func.call @vnl_rd32(%l, %c304) : (!llvm.ptr, i64) -> i64
    %mmax = layout.constant @VKR_MEMTYPES
    %nm = arith.minui %nm0, %mmax : i64
    layout.store %nm, %l, @vn_link::@nmem : i64, !llvm.ptr
    scf.for %i = %c0 to %nm step %c1 : i64 {
      %io = arith.muli %i, %c8 : i64
      %fo = arith.addi %c316, %io : i64
      %fl = func.call @vnl_rd32(%l, %fo) : (!llvm.ptr, i64) -> i64
      layout.store %fl, %l, @vn_link::@memflags[%i] : i64, !llvm.ptr
    }
    // The first family with every bit of qflag and a queue.
    %m1 = arith.constant -1 : i64
    %qf = scf.for %i = %c0 to %nq step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %io = arith.muli %i, %c24 : i64
      %fo = arith.addi %c800, %io : i64
      %co = arith.addi %fo, %c4 : i64
      %fl = func.call @vnl_rd32(%l, %fo) : (!llvm.ptr, i64) -> i64
      %cnt = func.call @vnl_rd32(%l, %co) : (!llvm.ptr, i64) -> i64
      %g = arith.andi %fl, %qflag : i64
      %isq = arith.cmpi eq, %g, %qflag : i64
      %hasq = arith.cmpi ne, %cnt, %c0 : i64
      %free = arith.cmpi slt, %acc, %c0 : i64
      %u0 = arith.andi %isq, %hasq : i1
      %u = arith.andi %u0, %free : i1
      %v = arith.select %u, %i, %acc : i64
      scf.yield %v : i64
    }
    %hasqf = arith.cmpi sge, %qf, %c0 : i64
    cf.cond_br %hasqf, ^found, ^fail(%c3, %enodev : i64, i64)
  ^found:
    llvm.store %qf, %o2 : i64, !llvm.ptr
    return %c0 : i64
  ^fail(%step: i64, %err: i64):
    llvm.store %step, %stepp : i64, !llvm.ptr
    return %err : i64
  }
  // Creates the Venus context (capset 4, debug name name of nlen bytes)
  // and its reply stream (a mappable HOST3D blob of size bytes, mapped
  // into the guest and set as the stream's reply target).  0, or -errno
  // with *stepp = 1 (the context) or 2 (the reply stream).
  func.func @vnl_open(%l: !llvm.ptr, %name: !llvm.ptr, %nlen: i64, %size: i64, %stepp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %ok_nodata = arith.constant 4352 : i64
    %ok_map = arith.constant 4358 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ctx = llvm.call @gpu_ctx_id() : () -> i64
    layout.store %ctx, %l, @vn_link::@ctx : i64, !llvm.ptr
    layout.store %c0, %l, @vn_link::@spill_err : i64, !llvm.ptr
    %tc = llvm.call @gpu_ctx_create(%ctx, %c4, %name, %nlen) : (i64, i64, !llvm.ptr, i64) -> i64
    %sc = llvm.call @gpu_status(%tc, %ok_nodata) : (i64, i64) -> i64
    %okc = arith.cmpi eq, %sc, %c0 : i64
    cf.cond_br %okc, ^reply, ^nocontext(%sc : i64)
  ^nocontext(%ec: i64):
    // Nothing to destroy later: the context id is not kept.
    layout.store %c0, %l, @vn_link::@ctx : i64, !llvm.ptr
    llvm.store %c1, %stepp : i64, !llvm.ptr
    return %ec : i64
  ^reply:
    // Shared memory (HOST3D, blob id 0, mappable only): the reply stream.
    %res = llvm.call @gpu_resource_id() : () -> i64
    %tb = llvm.call @gpu_resource_create_blob(%res, %ctx, %c2, %c1, %c0, %size, %z, %c0) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %sb = llvm.call @gpu_status(%tb, %ok_nodata) : (i64, i64) -> i64
    %okb = arith.cmpi eq, %sb, %c0 : i64
    cf.cond_br %okb, ^place, ^noreply(%sb : i64)
  ^place:
    %hoff = llvm.call @gpu_hostmem_alloc(%size) : (i64) -> i64
    %placed = arith.cmpi sge, %hoff, %c0 : i64
    cf.cond_br %placed, ^map, ^unref(%hoff : i64)
  ^map:
    %info = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %tm = llvm.call @gpu_resource_map_blob(%res, %ctx, %hoff, %info) : (i64, i64, i64, !llvm.ptr) -> i64
    %sm = llvm.call @gpu_status(%tm, %ok_map) : (i64, i64) -> i64
    %okm = arith.cmpi eq, %sm, %c0 : i64
    cf.cond_br %okm, ^done, ^unplace(%sm : i64)
  ^done:
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hm = llvm.call @gpu_hostmem(%lenp) : (!llvm.ptr) -> !llvm.ptr
    %va = llvm.getelementptr %hm[%hoff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %res, %l, @vn_link::@reply_res : i64, !llvm.ptr
    layout.store %va, %l, @vn_link::@reply : !llvm.ptr, !llvm.ptr
    layout.store %hoff, %l, @vn_link::@reply_hoff : i64, !llvm.ptr
    %e = func.call @vnl_enc(%l) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @vn_set_reply(%e, %res, %size) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^unplace(%ep: i64):
    llvm.call @gpu_hostmem_free(%hoff, %size) : (i64, i64) -> ()
    cf.br ^unref(%ep : i64)
  ^unref(%eu: i64):
    %u = llvm.call @gpu_resource_unref(%res) : (i64) -> i64
    cf.br ^noreply(%eu : i64)
  ^noreply(%er: i64):
    llvm.store %c2, %stepp : i64, !llvm.ptr
    return %er : i64
  }
}
