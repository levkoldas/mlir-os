// Cross-domain client: the virtio-gpu context type CROSS_DOMAIN (capset
// 5) of rutabaga_gfx (crosvm's and QEMU's virtio-gpu-rutabaga backend;
// protocol rutabaga_gfx src/cross_domain/cross_domain_protocol.rs and
// context.rs, v0.1.85, the version QEMU 11.1.3 links), which connects a
// guest to a host socket named by the VMM (its "channel": a Wayland
// compositor) and allocates host images the guest maps (spec §16.2,
// §27.5, §37.3).  The host relays bytes and file descriptors: the guest's
// SEND becomes one sendmsg on the channel socket, file descriptors being
// the host handles of the guest's blob resources; each host recvmsg comes
// back as a RECEIVE record in a guest ring.  This module is the transport
// only; render/wayland.mlir speaks the Wayland protocol over it.
//
// Context (xd_open): a CTX_CREATE with context_init = 5 (virtio/gpu.mlir
// gpu_has_cross_domain: RESOURCE_BLOB and CONTEXT_INIT negotiated, the
// capset offered, a host-visible region mapped); its capset (@xd_caps:
// version, the channel types the VMM configured, whether images are
// dma-bufs) must offer the requested channel.  Two rings, each one
// guest page wrapped by RESOURCE_CREATE_BLOB (GUEST memory, one backing
// entry: the host writes through the entry's single iovec) outside any
// context and attached to this one: the query ring (0), where answers to
// GET_IMAGE_REQUIREMENTS land, and the channel ring (1), where RECEIVE
// records land.  INIT names both rings and the channel type and makes the
// host connect to the channel socket.  Commands go in SUBMIT_3D streams.
//
// Timelines: a context fence on ring 0 completes when the host processed
// every earlier command (an image's requirements are in the query ring
// then); a fence on ring 1 completes only once the host's worker thread
// has seen the channel socket become readable and written one RECEIVE
// record (or found the socket hung up: a record with no data), so a POLL
// command fenced on ring 1 (gpu_submit_3d_notify: no in-flight slot, the
// completion callback) is the receive interrupt.  One poll is armed at a
// time and the ring is read before the next one is armed: the host
// writes the ring only for a fence the guest gave it.  Destroying the
// context completes an armed poll (the host worker signals the fence as
// it exits), which is how xd_close unblocks a receiver.
//
// Images (xd_surface): GET_IMAGE_REQUIREMENTS (DRM_FORMAT_XRGB8888,
// linear, CPU read/write) answers strides, offsets, size and a blob id;
// RESOURCE_CREATE_BLOB (HOST3D, MAPPABLE | SHAREABLE) of that size and
// blob id in the context allocates it on the host (a memfd from
// rutabaga's system allocator, or a dma-buf when the capset says so) and
// RESOURCE_MAP_BLOB places it in the host-visible region
// (gpu_surface_create_blob: a blob surface whose pixels are a guest
// buffer and whose map is the host image), then CTX_ATTACH_RESOURCE lets
// SEND name it as a file descriptor.
//
//   xd_open(channel, out) -> 0 | -ENODEV (no cross-domain context) |
//       -ENOTSUP (channel not offered) | -ENOMEM | gpu error   *out = xd
//   xd_dmabuf(xd) -> i1         images are dma-bufs (capset)
//   xd_caps(xd) -> @xd_caps     the capset
//   xd_send(xd, data, len, ids, n) -> 0 | -EINVAL (len > XD_SEND_MAX, n >
//       XD_MAX_IDENTIFIERS) | -ENOMEM | gpu error: one sendmsg of len
//       bytes carrying the n resources ids[0..n) (i64 each) as file
//       descriptors
//   xd_recv(xd, buf, cap, &nids) -> len | 0 (host socket hung up) |
//       -EPIPE (closing) | -EPROTO | -EMSGSIZE (cap too small) | gpu
//       error: blocks until the host relays one recvmsg; nids gets the
//       number of file descriptors it carried (their host items are
//       not used).  One receiving task.
//   xd_surface(xd, w, h, out) -> 0 | -EINVAL | -ENOTSUP (a plane offset)
//       | gpu error: *out = a w x h blob surface of a host image,
//       attached to the context.  One task at a time.
//   xd_close(xd)                closing set, the context destroyed (an
//       armed poll completes, the receiver returns -EPIPE)
//   xd_free(xd)                 after xd_close and the receiver's end: the
//       rings' resources and pages, the object
// Costs: a send copies len bytes into one stream; a receive copies the
// record's payload; one SUBMIT_3D each (plus the poll's).
// State: @xd in guest/layout/crossdomain.mlir.
module {
  llvm.mlir.global internal constant @ctx_name("ring0-xd")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @page_alloc() -> !llvm.ptr
  llvm.func @page_free(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @gpu_has_cross_domain() -> i1
  llvm.func @gpu_get_capset(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_ctx_id() -> i64
  llvm.func @gpu_ctx_create(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_ctx_destroy(i64) -> i64
  llvm.func @gpu_ctx_attach_resource(i64, i64) -> i64
  llvm.func @gpu_status(i64, i64) -> i64
  llvm.func @gpu_resource_id() -> i64
  llvm.func @gpu_resource_unref(i64) -> i64
  llvm.func @gpu_resource_create_blob(i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_fence_next() -> i64
  llvm.func @gpu_submit_3d(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @gpu_submit_3d_notify(i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @gpu_surface_create_blob(i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @gpu_surface_id(!llvm.ptr) -> i64
  llvm.func @gpu_surface_destroy(!llvm.ptr) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)

  // A command header: cmd, ring, cmd_size.
  func.func private @hdr(%p: !llvm.ptr, %cmd: i64, %ring: i64, %size: i64) {
    %c8 = arith.trunci %cmd : i64 to i8
    %r8 = arith.trunci %ring : i64 to i8
    %s16 = arith.trunci %size : i64 to i16
    %z32 = arith.constant 0 : i32
    layout.store %c8, %p, @xd_hdr::@cmd : i8, !llvm.ptr
    layout.store %r8, %p, @xd_hdr::@ring_idx : i8, !llvm.ptr
    layout.store %s16, %p, @xd_hdr::@cmd_size : i16, !llvm.ptr
    layout.store %z32, %p, @xd_hdr::@pad : i32, !llvm.ptr
    return
  }

  // A synchronous SUBMIT_3D of the context: 0 or -errno.  With fence
  // != 0 it is a context fence of ring `ring`, answered once the host
  // has processed the stream on that timeline.
  func.func private @submit(%x: !llvm.ptr, %s: !llvm.ptr, %len: i64, %fence: i64, %ring: i64) -> i64 {
    %ok_nodata = arith.constant 4352 : i64
    %ctx = layout.load %x, @xd::@ctx : !llvm.ptr -> i64
    %t = llvm.call @gpu_submit_3d(%ctx, %s, %len, %fence, %ring) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %r = llvm.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
    return %r : i64
  }

  // A ring: one zeroed guest page as a GUEST blob created outside any
  // context, attached to the context.  0 or -errno; *id and *page set
  // when it was made.
  func.func private @ring(%x: !llvm.ptr, %idp: !llvm.ptr, %pp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ok_nodata = arith.constant 4352 : i64
    %enomem = arith.constant -12 : i64
    %guest = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %bytes = layout.constant @XD_RING_BYTES
    %z = llvm.mlir.zero : !llvm.ptr
    %pg = llvm.call @page_alloc() : () -> !llvm.ptr
    %np = llvm.icmp "eq" %pg, %z : !llvm.ptr
    cf.cond_br %np, ^nomem, ^blob
  ^blob:
    %m = llvm.call @memset(%pg, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %esz = layout.size @sg
    %ent = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%ent, %c0, %pg, %bytes) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %id = llvm.call @gpu_resource_id() : () -> i64
    %t = llvm.call @gpu_resource_create_blob(%id, %c0, %guest, %c0, %c0, %bytes, %ent, %c1) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r = llvm.call @gpu_status(%t, %ok_nodata) : (i64, i64) -> i64
    %made = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %made, ^attach, ^drop(%r : i64)
  ^attach:
    llvm.store %id, %idp : i64, !llvm.ptr
    llvm.store %pg, %pp : !llvm.ptr, !llvm.ptr
    %ctx = layout.load %x, @xd::@ctx : !llvm.ptr -> i64
    %ta = llvm.call @gpu_ctx_attach_resource(%ctx, %id) : (i64, i64) -> i64
    %ra = llvm.call @gpu_status(%ta, %ok_nodata) : (i64, i64) -> i64
    return %ra : i64
  ^drop(%e: i64):
    llvm.call @page_free(%pg) : (!llvm.ptr) -> ()
    return %e : i64
  ^nomem:
    return %enomem : i64
  }

  func.func @xd_open(%channel: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %ok_nodata = arith.constant 4352 : i64
    %ok_capset = arith.constant 4355 : i64
    %enodev = arith.constant -19 : i64
    %enotsup = arith.constant -95 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.call @gpu_has_cross_domain() : () -> i1
    cf.cond_br %has, ^alloc, ^nodev
  ^alloc:
    %xsz = layout.size @xd
    %x = llvm.call @alloc_zeroed(%xsz) : (i64) -> !llvm.ptr
    %nx = llvm.icmp "eq" %x, %z : !llvm.ptr
    cf.cond_br %nx, ^nomem, ^caps
  ^caps:
    %capset = layout.constant @XD_CAPSET
    %cp = layout.addr %x, @xd::@caps : !llvm.ptr
    %csz = layout.size @xd_caps
    %tc = llvm.call @gpu_get_capset(%capset, %c0, %cp, %csz) : (i64, i64, !llvm.ptr, i64) -> i64
    %rc = llvm.call @gpu_status(%tc, %ok_capset) : (i64, i64) -> i64
    %okc = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %okc, ^channel, ^free(%rc : i64)
  ^channel:
    %ch32 = layout.load %cp, @xd_caps::@supported_channels : !llvm.ptr -> i32
    %ch = arith.extui %ch32 : i32 to i64
    %bit = arith.shli %c1, %channel : i64
    %m = arith.andi %ch, %bit : i64
    %offered = arith.cmpi ne, %m, %c0 : i64
    cf.cond_br %offered, ^ctx, ^free(%enotsup : i64)
  ^ctx:
    %ctx = llvm.call @gpu_ctx_id() : () -> i64
    %name = llvm.mlir.addressof @ctx_name : !llvm.ptr
    %tx = llvm.call @gpu_ctx_create(%ctx, %capset, %name, %c8) : (i64, i64, !llvm.ptr, i64) -> i64
    %rx = llvm.call @gpu_status(%tx, %ok_nodata) : (i64, i64) -> i64
    %okx = arith.cmpi eq, %rx, %c0 : i64
    cf.cond_br %okx, ^rings, ^free(%rx : i64)
  ^rings:
    layout.store %ctx, %x, @xd::@ctx : i64, !llvm.ptr
    %qi = layout.addr %x, @xd::@qring_id : !llvm.ptr
    %qp = layout.addr %x, @xd::@qring : !llvm.ptr
    %ci = layout.addr %x, @xd::@cring_id : !llvm.ptr
    %cpg = layout.addr %x, @xd::@cring : !llvm.ptr
    %rq = func.call @ring(%x, %qi, %qp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %rqbad = arith.cmpi ne, %rq, %c0 : i64
    %rr = scf.if %rqbad -> (i64) {
      scf.yield %c0 : i64
    } else {
      %r2 = func.call @ring(%x, %ci, %cpg) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %r2 : i64
    }
    %rings = arith.ori %rq, %rr : i64
    %okr = arith.cmpi eq, %rings, %c0 : i64
    cf.cond_br %okr, ^init, ^close(%rings : i64)
  ^init:
    %isz = layout.size @xd_init
    %init = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z8 = arith.constant 0 : i8
    %mi = llvm.call @memset(%init, %z8, %isz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %cmd_init = layout.constant @XD_CMD_INIT
    func.call @hdr(%init, %cmd_init, %c0, %isz) : (!llvm.ptr, i64, i64, i64) -> ()
    %qid = layout.load %x, @xd::@qring_id : !llvm.ptr -> i64
    %cid = layout.load %x, @xd::@cring_id : !llvm.ptr -> i64
    %qid32 = arith.trunci %qid : i64 to i32
    %cid32 = arith.trunci %cid : i64 to i32
    %ch32b = arith.trunci %channel : i64 to i32
    layout.store %qid32, %init, @xd_init::@query_ring_id : i32, !llvm.ptr
    layout.store %cid32, %init, @xd_init::@channel_ring_id : i32, !llvm.ptr
    layout.store %ch32b, %init, @xd_init::@channel_type : i32, !llvm.ptr
    %ri = func.call @submit(%x, %init, %isz, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %oki = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %oki, ^ready, ^close(%ri : i64)
  ^ready:
    %pc = layout.addr %x, @xd::@poll_cmd : !llvm.ptr
    %cmd_poll = layout.constant @XD_CMD_POLL
    %cring = layout.constant @XD_CHANNEL_RING
    %hsz = layout.size @xd_hdr
    func.call @hdr(%pc, %cmd_poll, %cring, %hsz) : (!llvm.ptr, i64, i64, i64) -> ()
    %w = layout.addr %x, @xd::@wait : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    llvm.store %x, %out : !llvm.ptr, !llvm.ptr
    return %c0 : i64
  ^close(%ec: i64):
    // No poll was armed: the context and the rings go at once.
    func.call @xd_close(%x) : (!llvm.ptr) -> ()
    func.call @xd_free(%x) : (!llvm.ptr) -> ()
    return %ec : i64
  ^free(%e: i64):
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    return %e : i64
  ^nomem:
    return %enomem : i64
  ^nodev:
    return %enodev : i64
  }

  func.func @xd_caps(%x: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %x, @xd::@caps : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @xd_dmabuf(%x: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %cp = layout.addr %x, @xd::@caps : !llvm.ptr
    %d = layout.load %cp, @xd_caps::@supports_dmabuf : !llvm.ptr -> i32
    %r = arith.cmpi ne, %d, %z32 : i32
    return %r : i1
  }

  func.func @xd_close(%x: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %c1, %x, @xd::@closing atomic release : i64, !llvm.ptr
    %ctx = layout.load %x, @xd::@ctx : !llvm.ptr -> i64
    %has = arith.cmpi ne, %ctx, %c0 : i64
    scf.if %has {
      %t = llvm.call @gpu_ctx_destroy(%ctx) : (i64) -> i64
    }
    return
  }

  func.func @xd_free(%x: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %qid = layout.load %x, @xd::@qring_id : !llvm.ptr -> i64
    %cid = layout.load %x, @xd::@cring_id : !llvm.ptr -> i64
    %qp = layout.load %x, @xd::@qring : !llvm.ptr -> !llvm.ptr
    %cp = layout.load %x, @xd::@cring : !llvm.ptr -> !llvm.ptr
    %hq = arith.cmpi ne, %qid, %c0 : i64
    scf.if %hq {
      %t = llvm.call @gpu_resource_unref(%qid) : (i64) -> i64
      llvm.call @page_free(%qp) : (!llvm.ptr) -> ()
    }
    %hc = arith.cmpi ne, %cid, %c0 : i64
    scf.if %hc {
      %t = llvm.call @gpu_resource_unref(%cid) : (i64) -> i64
      llvm.call @page_free(%cp) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    return
  }

  // The poll's completion (interrupt context): the channel ring holds a
  // record, or the request failed.
  func.func private @polled(%x: !llvm.ptr, %err: i64) {
    %c0 = arith.constant 0 : i64
    %done = layout.constant @XD_POLL_DONE
    layout.store %err, %x, @xd::@poll_err : i64, !llvm.ptr
    layout.store %done, %x, @xd::@poll atomic release : i64, !llvm.ptr
    %w = layout.addr %x, @xd::@wait : !llvm.ptr
    work.wake %w, %c0
    return
  }

  func.func @xd_send(%x: !llvm.ptr, %data: !llvm.ptr, %len: i64, %ids: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %m4 = arith.constant -4 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %z8 = arith.constant 0 : i8
    %maxid = layout.constant @XD_MAX_IDENTIFIERS
    %hs = layout.size @xd_send_receive
    %ring = layout.constant @XD_RING_BYTES
    %maxlen = arith.subi %ring, %hs : i64
    %long = arith.cmpi ugt, %len, %maxlen : i64
    %many = arith.cmpi ugt, %n, %maxid : i64
    %bad = arith.ori %long, %many : i1
    cf.cond_br %bad, ^inval, ^build
  ^build:
    %l3 = arith.addi %len, %c3 : i64
    %pad = arith.andi %l3, %m4 : i64
    %total = arith.addi %hs, %pad : i64
    %s = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %z : !llvm.ptr
    cf.cond_br %ns, ^nomem, ^fill
  ^fill:
    %m = llvm.call @memset(%s, %z8, %total) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %cmd = layout.constant @XD_CMD_SEND
    func.call @hdr(%s, %cmd, %c0, %total) : (!llvm.ptr, i64, i64, i64) -> ()
    %n32 = arith.trunci %n : i64 to i32
    %l32 = arith.trunci %len : i64 to i32
    layout.store %n32, %s, @xd_send_receive::@num_identifiers : i32, !llvm.ptr
    layout.store %l32, %s, @xd_send_receive::@opaque_data_size : i32, !llvm.ptr
    %blob = layout.constant @XD_ID_VIRTGPU_BLOB
    %b32 = arith.trunci %blob : i64 to i32
    scf.for %i = %c0 to %n step %c1 : i64 {
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %id32 = arith.trunci %id : i64 to i32
      layout.store %id32, %s, @xd_send_receive::@identifiers[%i] : i32, !llvm.ptr
      layout.store %b32, %s, @xd_send_receive::@identifier_types[%i] : i32, !llvm.ptr
    }
    %dp = llvm.getelementptr %s[%hs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%dp, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = func.call @submit(%x, %s, %total, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %r : i64
  ^nomem:
    return %enomem : i64
  ^inval:
    return %einval : i64
  }

  // Arms the poll: a POLL fenced on the channel ring (the wait object
  // reset first, so the completion's wake is never lost).
  func.func private @arm(%x: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %idle = layout.constant @XD_POLL_IDLE
    %armed = layout.constant @XD_POLL_ARMED
    %w = layout.addr %x, @xd::@wait : !llvm.ptr
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    layout.store %armed, %x, @xd::@poll atomic release : i64, !llvm.ptr
    %ctx = layout.load %x, @xd::@ctx : !llvm.ptr -> i64
    %pc = layout.addr %x, @xd::@poll_cmd : !llvm.ptr
    %hsz = layout.size @xd_hdr
    %fence = llvm.call @gpu_fence_next() : () -> i64
    %ring = layout.constant @XD_CHANNEL_RING
    %fn = work.fn_addr @polled
    %r = llvm.call @gpu_submit_3d_notify(%ctx, %pc, %hsz, %fence, %ring, %fn, %x) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      layout.store %idle, %x, @xd::@poll atomic release : i64, !llvm.ptr
    }
    return %r : i64
  }

  // The RECEIVE record in the channel ring: its payload copied to buf.
  func.func private @take(%x: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %nids: !llvm.ptr) -> i64 {
    %eproto = arith.constant -71 : i64
    %emsgsize = arith.constant -90 : i64
    %ring = layout.load %x, @xd::@cring : !llvm.ptr -> !llvm.ptr
    %c8 = layout.load %ring, @xd_hdr::@cmd : !llvm.ptr -> i8
    %cmd = arith.extui %c8 : i8 to i64
    %recv = layout.constant @XD_CMD_RECEIVE
    %isr = arith.cmpi eq, %cmd, %recv : i64
    cf.cond_br %isr, ^size, ^proto
  ^size:
    %n32 = layout.load %ring, @xd_send_receive::@num_identifiers : !llvm.ptr -> i32
    %l32 = layout.load %ring, @xd_send_receive::@opaque_data_size : !llvm.ptr -> i32
    %n = arith.extui %n32 : i32 to i64
    %len = arith.extui %l32 : i32 to i64
    llvm.store %n, %nids : i64, !llvm.ptr
    %hs = layout.size @xd_send_receive
    %rb = layout.constant @XD_RING_BYTES
    %room = arith.subi %rb, %hs : i64
    %over = arith.cmpi ugt, %len, %room : i64
    cf.cond_br %over, ^proto, ^fits
  ^fits:
    %big = arith.cmpi ugt, %len, %cap : i64
    cf.cond_br %big, ^msgsize, ^copy
  ^copy:
    %src = llvm.getelementptr %ring[%hs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%buf, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %len : i64
  ^msgsize:
    return %emsgsize : i64
  ^proto:
    return %eproto : i64
  }

  func.func @xd_recv(%x: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %nids: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %epipe = arith.constant -32 : i64
    %idle = layout.constant @XD_POLL_IDLE
    %armed = layout.constant @XD_POLL_ARMED
    %w = layout.addr %x, @xd::@wait : !llvm.ptr
    // Until a result: -1 while waiting.
    %res = scf.while (%r = %m1) : (i64) -> i64 {
      %more = arith.cmpi eq, %r, %m1 : i64
      scf.condition(%more) %r : i64
    } do {
    ^bb0(%r0: i64):
      %cl = layout.load %x, @xd::@closing atomic acquire : !llvm.ptr -> i64
      %closing = arith.cmpi ne, %cl, %c0 : i64
      %st = layout.load %x, @xd::@poll atomic acquire : !llvm.ptr -> i64
      %isidle = arith.cmpi eq, %st, %idle : i64
      %isarmed = arith.cmpi eq, %st, %armed : i64
      %next = scf.if %closing -> (i64) {
        scf.yield %epipe : i64
      } else {
        %a = scf.if %isidle -> (i64) {
          %e = func.call @arm(%x) : (!llvm.ptr) -> i64
          %fail = arith.cmpi ne, %e, %c0 : i64
          %v = arith.select %fail, %e, %m1 : i64
          scf.yield %v : i64
        } else {
          %b = scf.if %isarmed -> (i64) {
            %v = work.wait %w
            scf.yield %m1 : i64
          } else {
            // Done: the record is ours until the next poll.
            layout.store %idle, %x, @xd::@poll atomic release : i64, !llvm.ptr
            %err = layout.load %x, @xd::@poll_err : !llvm.ptr -> i64
            %cl2 = layout.load %x, @xd::@closing atomic acquire : !llvm.ptr -> i64
            %gone = arith.cmpi ne, %cl2, %c0 : i64
            %failed = arith.cmpi ne, %err, %c0 : i64
            %t = scf.if %gone -> (i64) {
              scf.yield %epipe : i64
            } else {
              %u = scf.if %failed -> (i64) {
                scf.yield %err : i64
              } else {
                %n = func.call @take(%x, %buf, %cap, %nids) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
                scf.yield %n : i64
              }
              scf.yield %u : i64
            }
            scf.yield %t : i64
          }
          scf.yield %b : i64
        }
        scf.yield %a : i64
      }
      scf.yield %next : i64
    }
    return %res : i64
  }

  func.func @xd_surface(%x: !llvm.ptr, %w: i64, %h: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %ok_nodata = arith.constant 4352 : i64
    %einval = arith.constant -22 : i64
    %enotsup = arith.constant -95 : i64
    %z8 = arith.constant 0 : i8
    %maxd = arith.constant 16384 : i64
    // DRM_FORMAT_XRGB8888 ('XR24'); RUTABAGA_GRALLOC_USE_LINEAR (1 << 4)
    // | USE_SW_READ_OFTEN (1 << 9) | USE_SW_WRITE_OFTEN (1 << 11).
    %xr24 = arith.constant 875713112 : i64
    %flags = arith.constant 2576 : i64
    %wz = arith.cmpi sle, %w, %c0 : i64
    %hz = arith.cmpi sle, %h, %c0 : i64
    %wb = arith.cmpi sgt, %w, %maxd : i64
    %hb = arith.cmpi sgt, %h, %maxd : i64
    %b0 = arith.ori %wz, %hz : i1
    %b1 = arith.ori %wb, %hb : i1
    %bad = arith.ori %b0, %b1 : i1
    cf.cond_br %bad, ^inval, ^query
  ^query:
    %qsz = layout.size @xd_get_image_reqs
    %q = llvm.alloca %qsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cmd = layout.constant @XD_CMD_GET_IMAGE_REQUIREMENTS
    %qring = layout.constant @XD_QUERY_RING
    func.call @hdr(%q, %cmd, %qring, %qsz) : (!llvm.ptr, i64, i64, i64) -> ()
    %w32 = arith.trunci %w : i64 to i32
    %h32 = arith.trunci %h : i64 to i32
    %f32 = arith.trunci %xr24 : i64 to i32
    %g32 = arith.trunci %flags : i64 to i32
    layout.store %w32, %q, @xd_get_image_reqs::@width : i32, !llvm.ptr
    layout.store %h32, %q, @xd_get_image_reqs::@height : i32, !llvm.ptr
    layout.store %f32, %q, @xd_get_image_reqs::@drm_format : i32, !llvm.ptr
    layout.store %g32, %q, @xd_get_image_reqs::@flags : i32, !llvm.ptr
    %ring = layout.load %x, @xd::@qring : !llvm.ptr -> !llvm.ptr
    %rsz = layout.size @xd_image_reqs
    %m = llvm.call @memset(%ring, %z8, %rsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %fence = llvm.call @gpu_fence_next() : () -> i64
    %r = func.call @submit(%x, %q, %qsz, %fence, %qring) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^reqs, ^out(%r : i64)
  ^reqs:
    %s32 = layout.load %ring, @xd_image_reqs::@strides[%c0] : !llvm.ptr -> i32
    %o32 = layout.load %ring, @xd_image_reqs::@offsets[%c0] : !llvm.ptr -> i32
    %size = layout.load %ring, @xd_image_reqs::@size : !llvm.ptr -> i64
    %bid32 = layout.load %ring, @xd_image_reqs::@blob_id : !llvm.ptr -> i32
    %stride = arith.extui %s32 : i32 to i64
    %off = arith.extui %o32 : i32 to i64
    %bid = arith.extui %bid32 : i32 to i64
    %w4 = arith.muli %w, %c4 : i64
    %narrow = arith.cmpi ult, %stride, %w4 : i64
    %rows = arith.muli %stride, %h : i64
    %small = arith.cmpi ult, %size, %rows : i64
    %noblob = arith.cmpi eq, %bid, %c0 : i64
    %c0a = arith.ori %narrow, %small : i1
    %wrong = arith.ori %c0a, %noblob : i1
    %offset = arith.cmpi ne, %off, %c0 : i64
    cf.cond_br %wrong, ^out(%einval : i64), ^plane
  ^plane:
    cf.cond_br %offset, ^out(%enotsup : i64), ^make
  ^make:
    %ctx = layout.load %x, @xd::@ctx : !llvm.ptr -> i64
    %rm = llvm.call @gpu_surface_create_blob(%w, %h, %stride, %size, %ctx, %bid, %out) : (i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %okm = arith.cmpi eq, %rm, %c0 : i64
    cf.cond_br %okm, ^attach, ^out(%rm : i64)
  ^attach:
    %s = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %id = llvm.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    %ta = llvm.call @gpu_ctx_attach_resource(%ctx, %id) : (i64, i64) -> i64
    %ra = llvm.call @gpu_status(%ta, %ok_nodata) : (i64, i64) -> i64
    %oka = arith.cmpi eq, %ra, %c0 : i64
    scf.if %oka {
    } else {
      %d = llvm.call @gpu_surface_destroy(%s) : (!llvm.ptr) -> i64
    }
    cf.br ^out(%ra : i64)
  ^out(%e: i64):
    return %e : i64
  ^inval:
    return %einval : i64
  }
}
