// Wayland output: the compositor's display as a toplevel window of the
// host's Wayland compositor, reached through virtio-gpu-rutabaga's
// cross-domain context (render/crossdomain.mlir; spec §16.2, §27.5,
// §37.3).  This is the display path when the GPU renders no 3D but offers
// a cross-domain Wayland channel (QEMU's -device
// virtio-gpu-rutabaga-pci,cross-domain=on: its 2D commands then reach no
// host display, every 2D resource being an empty cross-domain one).  The
// guest is a Wayland client (the role crosvm guests give Sommelier): the
// host relays its protocol bytes to the compositor socket and passes its
// host image memory as the file descriptors wl_shm pools are made from.
//
// Protocol (Wayland wire format, https://wayland.freedesktop.org/docs/
// html/ch04.html: messages are {object id, size << 16 | opcode} and
// 32-bit little-endian arguments, strings length-prefixed with their NUL
// and padded to 4 bytes, file descriptors out of band; core protocol
// wayland.xml 1.24 and xdg-shell.xml stable): wl_display.get_registry and
// wl_display.sync; once the callback is done, wl_compositor (version 4:
// wl_surface.damage_buffer), wl_shm (1) and xdg_wm_base (1) are bound,
// one wl_surface becomes an xdg_toplevel titled "ring0" and is committed
// without a buffer; the output is ready once the first
// xdg_surface.configure was acknowledged.  Client object ids count up
// from 2 and are never reused (wl_display.delete_id needs no action).
// The receive task (io class) blocks in xd_recv, keeps a partial message
// for the next receive (WLO_RBUF bytes), and handles every event: ping
// -> pong, xdg_surface.configure -> ack_configure, wl_buffer.release ->
// the buffer is free, xdg_toplevel.configure's size is noted (the window
// keeps the display's size: a non-maximized, non-fullscreen toplevel may
// choose its own), xdg_toplevel.close is reported (the display stays),
// wl_display.error is reported and ends the output.  Events of objects it
// does not track are ignored, as libwayland ignores events for destroyed
// objects.
//
// Images (spec §16.5): the output presents the compositor's surfaces
// (their pixels are guest memory) through WLO_IMAGES host images of the
// surfaces' size (xd_surface: XRGB8888 rows of the host's stride, mapped
// into the host-visible region), each wrapped by its own wl_shm_pool (the
// image's fd sent with wl_shm.create_pool) and wl_buffer, and made anew
// when the size changes.  The host compositor may read a committed
// wl_shm buffer until it releases it, so an image is written only while
// released; a present takes the least recently written released image
// (waiting at most 1 s for a release), which lags the frame by the
// presents since it was last written.  Every image keeps that lag as a
// stale region (a render/dirty.mlir tile bitmap, the per-buffer age of
// EGL_EXT_buffer_age): each present adds its rectangles to every image's
// region, then copies the picked image's whole region (at most
// DIRTY_RECTS merged rectangles) from the surface, attaches the image,
// damages those rectangles (damage_buffer) and commits, in one send.
// Three images let a present proceed while the host still holds the two
// it was given last (a compositor that releases a buffer only when a
// later commit replaces it, and the release's round trip through the
// host): with two, every frame would wait for that round trip.
//
//   wlo_open(w, h) -> wlo | null   the output (null: no cross-domain
//       Wayland channel, or a step failed; printed as "wayland: no output,
//       <step>, error N").  Prints "wayland: cross-domain capset version
//       V, channel mask M, dma-buf D" and, once configured,
//       "wayland: output WxH xdg toplevel on the host compositor
//       (cross-domain, shm XRGB8888)".  Host images that are dma-bufs
//       (capset) are refused: wl_shm maps shared memory.
//   wlo_close(wlo)              the output ended (its surfaces freed
//       first): context, receive task, transport, state
//   wlo_present(wlo, s, rects, n) -> 0 | -ETIMEDOUT (no image released
//       within 1 s) | -EINVAL (n > DIRTY_RECTS) | the output's error |
//       image or send error: surface s (a gpu surface whose pixels hold
//       the whole frame) presented, rects ({x, y, w, h}, i64 each) being
//       where it changed since the previous present
// One task presents; open and the presenting task wait on @ev one at a
// time.  Costs: a present copies the picked image's stale region and
// sends one message of 20 + 24 r + 8 bytes (r <= DIRTY_RECTS rectangles);
// O(WLO_IMAGES x n) stale-region updates.
// State: @wlo in guest/layout/wayland.mlir.
module {
  llvm.mlir.global internal constant @s_compositor("wl_compositor")
  llvm.mlir.global internal constant @s_shm("wl_shm")
  llvm.mlir.global internal constant @s_wm_base("xdg_wm_base")
  llvm.mlir.global internal constant @s_title("ring0")
  llvm.mlir.global internal constant @m_caps("wayland: cross-domain capset version \00")
  llvm.mlir.global internal constant @m_mask(", channel mask \00")
  llvm.mlir.global internal constant @m_dmabuf(", dma-buf \00")
  llvm.mlir.global internal constant @m_no("wayland: no output, \00")
  llvm.mlir.global internal constant @m_err(", error \00")
  llvm.mlir.global internal constant @m_out("wayland: output \00")
  llvm.mlir.global internal constant @m_x("x\00")
  llvm.mlir.global internal constant @m_out2(" xdg toplevel on the host compositor (cross-domain, shm XRGB8888)\0A\00")
  llvm.mlir.global internal constant @m_perr("wayland: protocol error on object \00")
  llvm.mlir.global internal constant @m_code(" code \00")
  llvm.mlir.global internal constant @m_colon(": \00")
  llvm.mlir.global internal constant @m_stop("wayland: output stopped, error \00")
  llvm.mlir.global internal constant @m_hup("wayland: the host compositor closed the connection\0A\00")
  llvm.mlir.global internal constant @m_close("wayland: the host compositor asked to close the window; the output stays\0A\00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @st_xd("cross-domain wayland channel\00")
  llvm.mlir.global internal constant @st_dmabuf("host images are dma-bufs\00")
  llvm.mlir.global internal constant @st_mem("memory\00")
  llvm.mlir.global internal constant @st_registry("registry\00")
  llvm.mlir.global internal constant @st_globals("globals wl_compositor v4, wl_shm, xdg_wm_base\00")
  llvm.mlir.global internal constant @st_toplevel("toplevel\00")
  llvm.mlir.global internal constant @st_configure("xdg configure\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @xd_open(i64, !llvm.ptr) -> i64
  llvm.func @xd_caps(!llvm.ptr) -> !llvm.ptr
  llvm.func @xd_dmabuf(!llvm.ptr) -> i1
  llvm.func @xd_send(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @xd_recv(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @xd_surface(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @xd_close(!llvm.ptr)
  llvm.func @xd_free(!llvm.ptr)
  llvm.func @gpu_surface_id(!llvm.ptr) -> i64
  llvm.func @gpu_surface_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @gpu_surface_map(!llvm.ptr) -> !llvm.ptr
  llvm.func @gpu_surface_stride(!llvm.ptr) -> i64
  llvm.func @gpu_surface_destroy(!llvm.ptr) -> i64
  llvm.func @gpu_surface_width(!llvm.ptr) -> i64
  llvm.func @gpu_surface_height(!llvm.ptr) -> i64
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_add(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @dirty_clear(!llvm.ptr)
  llvm.func @dirty_rects(!llvm.ptr, !llvm.ptr, i64) -> i64

  //===-- state ------------------------------------------------------------===//

  func.func private @lock(%o: !llvm.ptr) {
    %l = layout.addr %o, @wlo::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @unlock(%o: !llvm.ptr) {
    %l = layout.addr %o, @wlo::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @newid(%o: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %p = layout.addr %o, @wlo::@next_id : !llvm.ptr
    %v = llvm.atomicrmw add %p, %c1 acq_rel : !llvm.ptr, i64
    return %v : i64
  }
  // Records the first reason the output stopped and wakes its waiter.
  func.func private @stop(%o: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %p = layout.addr %o, @wlo::@error : !llvm.ptr
    %old = llvm.cmpxchg %p, %c0, %e acq_rel monotonic : !llvm.ptr, i64
    %ev = layout.addr %o, @wlo::@ev : !llvm.ptr
    work.wake %ev, %c0
    return
  }
  func.func private @error(%o: !llvm.ptr) -> i64 {
    %e = layout.load %o, @wlo::@error atomic acquire : !llvm.ptr -> i64
    return %e : i64
  }

  // Waits until the word at p equals want: 0, the output's error, or
  // -ETIMEDOUT at the deadline.  Reset, re-check, then wait: an event
  // batch after the reset signals @ev, so the wait returns at once.
  func.func private @await_eq(%o: !llvm.ptr, %p: !llvm.ptr, %want: i64, %deadline: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %etime = arith.constant -110 : i64
    %ev = layout.addr %o, @wlo::@ev : !llvm.ptr
    %r = scf.while (%k = %m1) : (i64) -> i64 {
      %more = arith.cmpi eq, %k, %m1 : i64
      scf.condition(%more) %k : i64
    } do {
    ^bb0(%k0: i64):
      llvm.call @wait_reset(%ev) : (!llvm.ptr) -> ()
      %e = func.call @error(%o) : (!llvm.ptr) -> i64
      %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      %met = arith.cmpi eq, %v, %want : i64
      %n = scf.if %bad -> (i64) {
        scf.yield %e : i64
      } else {
        %m = scf.if %met -> (i64) {
          scf.yield %c0 : i64
        } else {
          %w, %late = work.await %ev until %deadline
          %t = arith.select %late, %etime, %m1 : i64
          scf.yield %t : i64
        }
        scf.yield %m : i64
      }
      scf.yield %n : i64
    }
    return %r : i64
  }

  //===-- requests ---------------------------------------------------------===//

  // A 32-bit word at buf + off; returns off + 4.
  func.func private @w32(%buf: !llvm.ptr, %off: i64, %v: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v32 = arith.trunci %v : i64 to i32
    llvm.store %v32, %p {alignment = 4 : i64} : i32, !llvm.ptr
    %n = arith.addi %off, %c4 : i64
    return %n : i64
  }
  // A message header for obj/op at off (its size patched by @finish).
  func.func private @begin(%buf: !llvm.ptr, %off: i64, %obj: i64, %op: i64) -> i64 {
    %o1 = func.call @w32(%buf, %off, %obj) : (!llvm.ptr, i64, i64) -> i64
    %o2 = func.call @w32(%buf, %o1, %op) : (!llvm.ptr, i64, i64) -> i64
    return %o2 : i64
  }
  // The message started at `start` ends at `end`.
  func.func private @finish(%buf: !llvm.ptr, %start: i64, %end: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %at = arith.addi %start, %c4 : i64
    %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %op = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> i32
    %size = arith.subi %end, %start : i64
    %s32 = arith.trunci %size : i64 to i32
    %c16_32 = arith.trunci %c16 : i64 to i32
    %hi = arith.shli %s32, %c16_32 : i32
    %w = arith.ori %hi, %op : i32
    llvm.store %w, %p {alignment = 4 : i64} : i32, !llvm.ptr
    return %end : i64
  }
  // A string argument of the n bytes at s (NUL added, padded to 4; the
  // buffer is zeroed beforehand).
  func.func private @str(%buf: !llvm.ptr, %off: i64, %s: !llvm.ptr, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %m4 = arith.constant -4 : i64
    %l = arith.addi %n, %c1 : i64
    %o1 = func.call @w32(%buf, %off, %l) : (!llvm.ptr, i64, i64) -> i64
    %p = llvm.getelementptr %buf[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%p, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %l3 = arith.addi %l, %c3 : i64
    %pad = arith.andi %l3, %m4 : i64
    %o2 = arith.addi %o1, %pad : i64
    return %o2 : i64
  }
  // A zeroed request buffer of WLO_MSG bytes.
  func.func private @msgbuf() -> !llvm.ptr {
    %n = layout.constant @WLO_MSG
    %b = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    return %b : !llvm.ptr
  }
  // Sends len bytes of buf (freed), no file descriptors.
  func.func private @send(%o: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %x = layout.load %o, @wlo::@xd : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @xd_send(%x, %buf, %len, %z, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // One request obj.op(arg) (pong, ack_configure, destroy-style requests
  // take at most one word: nargs 0 or 1).
  func.func private @send1(%o: !llvm.ptr, %obj: i64, %op: i64, %nargs: i64, %arg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %b = func.call @msgbuf() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.icmp "eq" %b, %z : !llvm.ptr
    cf.cond_br %nb, ^nomem, ^build
  ^build:
    %o1 = func.call @begin(%b, %c0, %obj, %op) : (!llvm.ptr, i64, i64, i64) -> i64
    %has = arith.cmpi ne, %nargs, %c0 : i64
    %o2 = scf.if %has -> (i64) {
      %x = func.call @w32(%b, %o1, %arg) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %o1 : i64
    }
    %end = func.call @finish(%b, %c0, %o2) : (!llvm.ptr, i64, i64) -> i64
    %r = func.call @send(%o, %b, %end) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  ^nomem:
    return %enomem : i64
  }

  //===-- events -----------------------------------------------------------===//

  func.func private @arg(%a: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  // Whether the string argument at s (length word len, NUL included)
  // is the n bytes at name.
  func.func private @is(%s: !llvm.ptr, %len: i64, %name: !llvm.ptr, %n: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %l = arith.subi %len, %c1 : i64
    %same = arith.cmpi eq, %l, %n : i64
    %r = scf.if %same -> (i1) {
      %d = llvm.call @memcmp(%s, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %d, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // wl_registry.global(name, interface, version): the three globals the
  // output binds are noted.
  func.func private @global(%o: !llvm.ptr, %a: !llvm.ptr, %alen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %m4 = arith.constant -4 : i64
    %eproto = arith.constant -71 : i64
    %short0 = arith.cmpi ult, %alen, %c12 : i64
    cf.cond_br %short0, ^proto, ^len
  ^len:
    %name = func.call @arg(%a, %c0) : (!llvm.ptr, i64) -> i64
    %slen = func.call @arg(%a, %c1) : (!llvm.ptr, i64) -> i64
    %s3 = arith.addi %slen, %c3 : i64
    %pad = arith.andi %s3, %m4 : i64
    %vo = arith.addi %c8, %pad : i64
    %need = arith.addi %vo, %c3 : i64
    %short = arith.cmpi uge, %need, %alen : i64
    %empty = arith.cmpi eq, %slen, %c0 : i64
    %bad = arith.ori %short, %empty : i1
    cf.cond_br %bad, ^proto, ^match
  ^match:
    %s = llvm.getelementptr %a[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %vp = llvm.getelementptr %a[%vo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v32 = llvm.load %vp {alignment = 4 : i64} : !llvm.ptr -> i32
    %ver = arith.extui %v32 : i32 to i64
    %nc = llvm.mlir.addressof @s_compositor : !llvm.ptr
    %ns = llvm.mlir.addressof @s_shm : !llvm.ptr
    %nw = llvm.mlir.addressof @s_wm_base : !llvm.ptr
    %c13 = arith.constant 13 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %isc = func.call @is(%s, %slen, %nc, %c13) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %iss = func.call @is(%s, %slen, %ns, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %isw = func.call @is(%s, %slen, %nw, %c11) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    scf.if %isc {
      layout.store %name, %o, @wlo::@g_compositor : i64, !llvm.ptr
      layout.store %ver, %o, @wlo::@v_compositor : i64, !llvm.ptr
    }
    scf.if %iss {
      layout.store %name, %o, @wlo::@g_shm : i64, !llvm.ptr
    }
    scf.if %isw {
      layout.store %name, %o, @wlo::@g_wm_base : i64, !llvm.ptr
    }
    return %c0 : i64
  ^proto:
    return %eproto : i64
  }

  // wl_display.error(object, code, message): reported; the output stops.
  func.func private @display_error(%o: !llvm.ptr, %a: !llvm.ptr, %alen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %eproto = arith.constant -71 : i64
    %m = llvm.mlir.addressof @m_perr : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %short = arith.cmpi ult, %alen, %c12 : i64
    scf.if %short {
    } else {
      %obj = func.call @arg(%a, %c0) : (!llvm.ptr, i64) -> i64
      %code = func.call @arg(%a, %c1) : (!llvm.ptr, i64) -> i64
      %slen = func.call @arg(%a, %c2) : (!llvm.ptr, i64) -> i64
      llvm.call @putu64(%obj) : (i64) -> ()
      %mc = llvm.mlir.addressof @m_code : !llvm.ptr
      llvm.call @puts(%mc) : (!llvm.ptr) -> ()
      llvm.call @putu64(%code) : (i64) -> ()
      // The message is printed when its NUL lies inside the event.
      %end = arith.addi %c12, %slen : i64
      %fits = arith.cmpi ule, %end, %alen : i64
      %some = arith.cmpi ne, %slen, %c0 : i64
      %ok = arith.andi %fits, %some : i1
      scf.if %ok {
        %last = arith.subi %end, %c1 : i64
        %lp = llvm.getelementptr %a[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %nul = llvm.load %lp : !llvm.ptr -> i8
        %z8 = arith.constant 0 : i8
        %term = arith.cmpi eq, %nul, %z8 : i8
        scf.if %term {
          %mcol = llvm.mlir.addressof @m_colon : !llvm.ptr
          llvm.call @puts(%mcol) : (!llvm.ptr) -> ()
          %sp = llvm.getelementptr %a[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.call @puts(%sp) : (!llvm.ptr) -> ()
        }
      }
    }
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return %eproto : i64
  }

  // wl_buffer.release of buffer id: its image is free again.
  func.func private @released(%o: !llvm.ptr, %id: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @WLO_IMAGES
    func.call @lock(%o) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %m = layout.addr %o, @wlo::@imgs[%i] : !llvm.ptr
      %bid = layout.load %m, @wlo_img::@buffer : !llvm.ptr -> i64
      %s = layout.load %m, @wlo_img::@surf : !llvm.ptr -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %live = llvm.icmp "ne" %s, %z : !llvm.ptr
      %same = arith.cmpi eq, %bid, %id : i64
      %hit = arith.andi %live, %same : i1
      scf.if %hit {
        layout.store %c0, %m, @wlo_img::@busy atomic release : i64, !llvm.ptr
        %r = layout.load %o, @wlo::@releases : !llvm.ptr -> i64
        %r1 = arith.addi %r, %c1 : i64
        layout.store %r1, %o, @wlo::@releases : i64, !llvm.ptr
      }
    }
    func.call @unlock(%o) : (!llvm.ptr) -> ()
    return
  }

  // One event (args: alen bytes): 0 or the error that stops the output.
  func.func private @event(%o: !llvm.ptr, %obj: i64, %op: i64, %a: !llvm.ptr, %alen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %eproto = arith.constant -71 : i64
    %registry = layout.load %o, @wlo::@registry : !llvm.ptr -> i64
    %sync = layout.load %o, @wlo::@sync : !llvm.ptr -> i64
    %wm = layout.load %o, @wlo::@wm_base : !llvm.ptr -> i64
    %xs = layout.load %o, @wlo::@xsurf : !llvm.ptr -> i64
    %tl = layout.load %o, @wlo::@toplevel : !llvm.ptr -> i64
    %op0 = arith.cmpi eq, %op, %c0 : i64
    %op1 = arith.cmpi eq, %op, %c1 : i64
    %one = arith.cmpi uge, %alen, %c4 : i64
    %two = arith.cmpi uge, %alen, %c8 : i64
    %isd = arith.cmpi eq, %obj, %c1 : i64
    cf.cond_br %isd, ^display, ^registry
  ^display:
    // error (0) stops the output; delete_id (1) needs nothing.
    cf.cond_br %op0, ^derr, ^done
  ^derr:
    %e = func.call @display_error(%o, %a, %alen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %e : i64
  ^registry:
    %isr = arith.cmpi eq, %obj, %registry : i64
    %isrg = arith.andi %isr, %op0 : i1
    cf.cond_br %isrg, ^global, ^sync
  ^global:
    %g = func.call @global(%o, %a, %alen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %g : i64
  ^sync:
    %iss = arith.cmpi eq, %obj, %sync : i64
    %isso = arith.andi %iss, %op0 : i1
    cf.cond_br %isso, ^synced, ^ping
  ^synced:
    layout.store %c1, %o, @wlo::@synced atomic release : i64, !llvm.ptr
    cf.br ^done
  ^ping:
    %isw = arith.cmpi eq, %obj, %wm : i64
    %iswp = arith.andi %isw, %op0 : i1
    cf.cond_br %iswp, ^pong, ^configure
  ^pong:
    cf.cond_br %one, ^pong_send, ^proto
  ^pong_send:
    %serial = func.call @arg(%a, %c0) : (!llvm.ptr, i64) -> i64
    %p = layout.load %o, @wlo::@pings : !llvm.ptr -> i64
    %p1 = arith.addi %p, %c1 : i64
    layout.store %p1, %o, @wlo::@pings : i64, !llvm.ptr
    %rp = func.call @send1(%o, %wm, %c3, %c1, %serial) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    return %rp : i64
  ^configure:
    %isx = arith.cmpi eq, %obj, %xs : i64
    %isxc = arith.andi %isx, %op0 : i1
    cf.cond_br %isxc, ^ack, ^toplevel
  ^ack:
    cf.cond_br %one, ^ack_send, ^proto
  ^ack_send:
    %cs = func.call @arg(%a, %c0) : (!llvm.ptr, i64) -> i64
    %ra = func.call @send1(%o, %xs, %c4, %c1, %cs) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %acked = arith.cmpi eq, %ra, %c0 : i64
    scf.if %acked {
      layout.store %c1, %o, @wlo::@configured atomic release : i64, !llvm.ptr
    }
    return %ra : i64
  ^toplevel:
    %ist = arith.cmpi eq, %obj, %tl : i64
    cf.cond_br %ist, ^tl_event, ^buffer
  ^tl_event:
    cf.cond_br %op0, ^tl_configure, ^tl_close
  ^tl_configure:
    cf.cond_br %two, ^tl_size, ^proto
  ^tl_size:
    %cw = func.call @arg(%a, %c0) : (!llvm.ptr, i64) -> i64
    %ch = func.call @arg(%a, %c1) : (!llvm.ptr, i64) -> i64
    layout.store %cw, %o, @wlo::@cfg_w : i64, !llvm.ptr
    layout.store %ch, %o, @wlo::@cfg_h : i64, !llvm.ptr
    cf.br ^done
  ^tl_close:
    cf.cond_br %op1, ^closed, ^done
  ^closed:
    %nc = layout.load %o, @wlo::@closes : !llvm.ptr -> i64
    %nc1 = arith.addi %nc, %c1 : i64
    layout.store %nc1, %o, @wlo::@closes : i64, !llvm.ptr
    %first = arith.cmpi eq, %nc, %c0 : i64
    scf.if %first {
      %m = llvm.mlir.addressof @m_close : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    cf.br ^done
  ^buffer:
    // wl_buffer.release is opcode 0 of an object without other events
    // the output tracks.
    cf.cond_br %op0, ^release, ^done
  ^release:
    func.call @released(%o, %obj) : (!llvm.ptr, i64) -> ()
    cf.br ^done
  ^proto:
    return %eproto : i64
  ^done:
    return %c0 : i64
  }

  // Handles the whole messages at the start of the receive buffer and
  // keeps the rest: 0 or the error that stops the output.
  func.func private @parse(%o: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %ffff = arith.constant 65535 : i64
    %m1 = arith.constant -1 : i64
    %eproto = arith.constant -71 : i64
    %rb = layout.load %o, @wlo::@rbuf : !llvm.ptr -> !llvm.ptr
    %rlen = layout.load %o, @wlo::@rlen : !llvm.ptr -> i64
    // (offset, result): result -1 while messages remain.
    %end:2 = scf.while (%off = %c0, %res = %m1) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi eq, %res, %m1 : i64
      scf.condition(%go) %off, %res : i64, i64
    } do {
    ^bb0(%off0: i64, %res0: i64):
      %left = arith.subi %rlen, %off0 : i64
      %hdr = arith.cmpi uge, %left, %c8 : i64
      %step:2 = scf.if %hdr -> (i64, i64) {
        %hp = llvm.getelementptr %rb[%off0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %obj = func.call @arg(%hp, %c0) : (!llvm.ptr, i64) -> i64
        %w = func.call @arg(%hp, %c1) : (!llvm.ptr, i64) -> i64
        %size = arith.shrui %w, %c16 : i64
        %op = arith.andi %w, %ffff : i64
        %small = arith.cmpi ult, %size, %c8 : i64
        %odd0 = arith.andi %size, %c3 : i64
        %odd = arith.cmpi ne, %odd0, %c0 : i64
        %bad = arith.ori %small, %odd : i1
        %r:2 = scf.if %bad -> (i64, i64) {
          scf.yield %off0, %eproto : i64, i64
        } else {
          %whole = arith.cmpi ule, %size, %left : i64
          %r2:2 = scf.if %whole -> (i64, i64) {
            %ap = llvm.getelementptr %hp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %alen = arith.subi %size, %c8 : i64
            %e = func.call @event(%o, %obj, %op, %ap, %alen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
            %next = arith.addi %off0, %size : i64
            %failed = arith.cmpi ne, %e, %c0 : i64
            %v = arith.select %failed, %e, %m1 : i64
            scf.yield %next, %v : i64, i64
          } else {
            scf.yield %off0, %c0 : i64, i64
          }
          scf.yield %r2#0, %r2#1 : i64, i64
        }
        scf.yield %r#0, %r#1 : i64, i64
      } else {
        scf.yield %off0, %c0 : i64, i64
      }
      scf.yield %step#0, %step#1 : i64, i64
    }
    %rest = arith.subi %rlen, %end#0 : i64
    %from = llvm.getelementptr %rb[%end#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mv = llvm.call @memmove(%rb, %from, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %rest, %o, @wlo::@rlen : i64, !llvm.ptr
    return %end#1 : i64
  }

  // The receive task: one host recvmsg at a time, appended to the
  // buffer and parsed, then the waiter woken.  Ends with the output.
  func.func private @rx(%o: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %eproto = arith.constant -71 : i64
    %epipe = arith.constant -32 : i64
    %econnreset = arith.constant -104 : i64
    %emsgsize = arith.constant -90 : i64
    %enomem = arith.constant -12 : i64
    %cap = layout.constant @XD_RING_BYTES
    %rcap = layout.constant @WLO_RBUF
    %x = layout.load %o, @wlo::@xd : !llvm.ptr -> !llvm.ptr
    %ev = layout.addr %o, @wlo::@ev : !llvm.ptr
    %chunk = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nochunk = llvm.icmp "eq" %chunk, %z : !llvm.ptr
    cf.cond_br %nochunk, ^nomem, ^loop
  ^nomem:
    func.call @stop(%o, %enomem) : (!llvm.ptr, i64) -> ()
    return %enomem : i64
  ^loop:
    %nids = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %fin = scf.while (%st = %m1) : (i64) -> i64 {
      %go = arith.cmpi eq, %st, %m1 : i64
      scf.condition(%go) %st : i64
    } do {
    ^bb0(%st0: i64):
      %n = llvm.call @xd_recv(%x, %chunk, %cap, %nids) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %hup = arith.cmpi eq, %n, %c0 : i64
      %neg = arith.cmpi slt, %n, %c0 : i64
      %ids = llvm.load %nids : !llvm.ptr -> i64
      %fds = arith.cmpi ne, %ids, %c0 : i64
      %rlen = layout.load %o, @wlo::@rlen : !llvm.ptr -> i64
      %tot = arith.addi %rlen, %n : i64
      %over = arith.cmpi ugt, %tot, %rcap : i64
      %e0 = arith.select %over, %emsgsize, %m1 : i64
      %e1 = arith.select %fds, %eproto, %e0 : i64
      %e2 = arith.select %neg, %n, %e1 : i64
      %e3 = arith.select %hup, %econnreset, %e2 : i64
      %fine = arith.cmpi eq, %e3, %m1 : i64
      %r = scf.if %fine -> (i64) {
        %rb = layout.load %o, @wlo::@rbuf : !llvm.ptr -> !llvm.ptr
        %dst = llvm.getelementptr %rb[%rlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cp = llvm.call @memcpy(%dst, %chunk, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %tot, %o, @wlo::@rlen : i64, !llvm.ptr
        %pe = func.call @parse(%o) : (!llvm.ptr) -> i64
        work.wake %ev, %c0
        %ok = arith.cmpi eq, %pe, %c0 : i64
        %v = arith.select %ok, %m1, %pe : i64
        scf.yield %v : i64
      } else {
        scf.yield %e3 : i64
      }
      scf.yield %r : i64
    }
    // The end: closing (xd_close: -EPIPE) is quiet; anything else is
    // reported.
    %quiet = arith.cmpi eq, %fin, %epipe : i64
    %hung = arith.cmpi eq, %fin, %econnreset : i64
    scf.if %quiet {
    } else {
      scf.if %hung {
        %m = llvm.mlir.addressof @m_hup : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      } else {
        %m = llvm.mlir.addressof @m_stop : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pe = arith.subi %c0, %fin : i64
        llvm.call @putu64(%pe) : (i64) -> ()
        %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
        llvm.call @puts(%nl) : (!llvm.ptr) -> ()
      }
    }
    func.call @stop(%o, %fin) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%chunk) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  //===-- open -------------------------------------------------------------===//

  func.func private @report_no(%step: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %m = llvm.mlir.addressof @m_no : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%step) : (!llvm.ptr) -> ()
    %me = llvm.mlir.addressof @m_err : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    %pe = arith.subi %c0, %e : i64
    llvm.call @putu64(%pe) : (i64) -> ()
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  func.func private @report_caps(%x: !llvm.ptr) {
    %cp = llvm.call @xd_caps(%x) : (!llvm.ptr) -> !llvm.ptr
    %v32 = layout.load %cp, @xd_caps::@version : !llvm.ptr -> i32
    %c32 = layout.load %cp, @xd_caps::@supported_channels : !llvm.ptr -> i32
    %d32 = layout.load %cp, @xd_caps::@supports_dmabuf : !llvm.ptr -> i32
    %v = arith.extui %v32 : i32 to i64
    %c = arith.extui %c32 : i32 to i64
    %d = arith.extui %d32 : i32 to i64
    %m0 = llvm.mlir.addressof @m_caps : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_mask : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%c) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_dmabuf : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%d) : (i64) -> ()
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // get_registry and sync; the globals arrive before the callback.
  func.func private @discover(%o: !llvm.ptr, %deadline: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %b = func.call @msgbuf() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.icmp "eq" %b, %z : !llvm.ptr
    cf.cond_br %nb, ^nomem, ^build
  ^build:
    %reg = func.call @newid(%o) : (!llvm.ptr) -> i64
    %cb = func.call @newid(%o) : (!llvm.ptr) -> i64
    layout.store %reg, %o, @wlo::@registry : i64, !llvm.ptr
    layout.store %cb, %o, @wlo::@sync : i64, !llvm.ptr
    %o1 = func.call @begin(%b, %c0, %c1, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %o2 = func.call @w32(%b, %o1, %reg) : (!llvm.ptr, i64, i64) -> i64
    %e1 = func.call @finish(%b, %c0, %o2) : (!llvm.ptr, i64, i64) -> i64
    %o3 = func.call @begin(%b, %e1, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %o4 = func.call @w32(%b, %o3, %cb) : (!llvm.ptr, i64, i64) -> i64
    %e2 = func.call @finish(%b, %e1, %o4) : (!llvm.ptr, i64, i64) -> i64
    %r = func.call @send(%o, %b, %e2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^wait, ^out(%r : i64)
  ^wait:
    %sp = layout.addr %o, @wlo::@synced : !llvm.ptr
    %rw = func.call @await_eq(%o, %sp, %c1, %deadline) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    cf.br ^out(%rw : i64)
  ^out(%e: i64):
    return %e : i64
  ^nomem:
    return %enomem : i64
  }

  // registry.bind(name, interface, version, id) at off.
  func.func private @bind(%o: !llvm.ptr, %b: !llvm.ptr, %off: i64, %name: i64, %iface: !llvm.ptr, %n: i64, %ver: i64, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %reg = layout.load %o, @wlo::@registry : !llvm.ptr -> i64
    %o1 = func.call @begin(%b, %off, %reg, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %o2 = func.call @w32(%b, %o1, %name) : (!llvm.ptr, i64, i64) -> i64
    %o3 = func.call @str(%b, %o2, %iface, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %o4 = func.call @w32(%b, %o3, %ver) : (!llvm.ptr, i64, i64) -> i64
    %o5 = func.call @w32(%b, %o4, %id) : (!llvm.ptr, i64, i64) -> i64
    %e = func.call @finish(%b, %off, %o5) : (!llvm.ptr, i64, i64) -> i64
    return %e : i64
  }

  // obj.op(id) at off: a request whose only argument is a new id.
  func.func private @req_id(%b: !llvm.ptr, %off: i64, %obj: i64, %op: i64, %id: i64) -> i64 {
    %o1 = func.call @begin(%b, %off, %obj, %op) : (!llvm.ptr, i64, i64, i64) -> i64
    %o2 = func.call @w32(%b, %o1, %id) : (!llvm.ptr, i64, i64) -> i64
    %e = func.call @finish(%b, %off, %o2) : (!llvm.ptr, i64, i64) -> i64
    return %e : i64
  }

  // The binds, the toplevel and its first (bufferless) commit, in one
  // send.
  func.func private @toplevel(%o: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %enomem = arith.constant -12 : i64
    %b = func.call @msgbuf() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.icmp "eq" %b, %z : !llvm.ptr
    cf.cond_br %nb, ^nomem, ^build
  ^build:
    %comp = func.call @newid(%o) : (!llvm.ptr) -> i64
    %shm = func.call @newid(%o) : (!llvm.ptr) -> i64
    %wm = func.call @newid(%o) : (!llvm.ptr) -> i64
    %surf = func.call @newid(%o) : (!llvm.ptr) -> i64
    %xs = func.call @newid(%o) : (!llvm.ptr) -> i64
    %tl = func.call @newid(%o) : (!llvm.ptr) -> i64
    layout.store %comp, %o, @wlo::@compositor : i64, !llvm.ptr
    layout.store %shm, %o, @wlo::@shm : i64, !llvm.ptr
    layout.store %wm, %o, @wlo::@wm_base : i64, !llvm.ptr
    layout.store %surf, %o, @wlo::@surface : i64, !llvm.ptr
    layout.store %xs, %o, @wlo::@xsurf : i64, !llvm.ptr
    layout.store %tl, %o, @wlo::@toplevel : i64, !llvm.ptr
    %gc = layout.load %o, @wlo::@g_compositor : !llvm.ptr -> i64
    %gs = layout.load %o, @wlo::@g_shm : !llvm.ptr -> i64
    %gw = layout.load %o, @wlo::@g_wm_base : !llvm.ptr -> i64
    %nc = llvm.mlir.addressof @s_compositor : !llvm.ptr
    %ns = llvm.mlir.addressof @s_shm : !llvm.ptr
    %nw = llvm.mlir.addressof @s_wm_base : !llvm.ptr
    %e1 = func.call @bind(%o, %b, %c0, %gc, %nc, %c13, %c4, %comp) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %e2 = func.call @bind(%o, %b, %e1, %gs, %ns, %c6, %c1, %shm) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %e3 = func.call @bind(%o, %b, %e2, %gw, %nw, %c11, %c1, %wm) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    // wl_compositor.create_surface (0).
    %e4 = func.call @req_id(%b, %e3, %comp, %c0, %surf) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    // xdg_wm_base.get_xdg_surface (2): new id, surface.
    %o5 = func.call @begin(%b, %e4, %wm, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %o6 = func.call @w32(%b, %o5, %xs) : (!llvm.ptr, i64, i64) -> i64
    %o7 = func.call @w32(%b, %o6, %surf) : (!llvm.ptr, i64, i64) -> i64
    %e5 = func.call @finish(%b, %e4, %o7) : (!llvm.ptr, i64, i64) -> i64
    // xdg_surface.get_toplevel (1).
    %e6 = func.call @req_id(%b, %e5, %xs, %c1, %tl) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    // xdg_toplevel.set_title (2), set_app_id (3).
    %title = llvm.mlir.addressof @s_title : !llvm.ptr
    %o8 = func.call @begin(%b, %e6, %tl, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %o9 = func.call @str(%b, %o8, %title, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e7 = func.call @finish(%b, %e6, %o9) : (!llvm.ptr, i64, i64) -> i64
    %o10 = func.call @begin(%b, %e7, %tl, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
    %o11 = func.call @str(%b, %o10, %title, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e8 = func.call @finish(%b, %e7, %o11) : (!llvm.ptr, i64, i64) -> i64
    // wl_surface.commit (6): the toplevel's initial commit.
    %o12 = func.call @begin(%b, %e8, %surf, %c6) : (!llvm.ptr, i64, i64, i64) -> i64
    %e9 = func.call @finish(%b, %e8, %o12) : (!llvm.ptr, i64, i64) -> i64
    %r = func.call @send(%o, %b, %e9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  ^nomem:
    return %enomem : i64
  }

  func.func @wlo_open(%w: i64, %h: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %enotsup = arith.constant -95 : i64
    %enoent = arith.constant -2 : i64
    %span = arith.constant 5000000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %xp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %wl = layout.constant @XD_CHANNEL_WAYLAND
    %rx = llvm.call @xd_open(%wl, %xp) : (i64, !llvm.ptr) -> i64
    %okx = arith.cmpi eq, %rx, %c0 : i64
    cf.cond_br %okx, ^caps, ^noxd(%rx : i64)
  ^noxd(%ex: i64):
    %sx = llvm.mlir.addressof @st_xd : !llvm.ptr
    func.call @report_no(%sx, %ex) : (!llvm.ptr, i64) -> ()
    return %z : !llvm.ptr
  ^caps:
    %x = llvm.load %xp : !llvm.ptr -> !llvm.ptr
    func.call @report_caps(%x) : (!llvm.ptr) -> ()
    %dma = llvm.call @xd_dmabuf(%x) : (!llvm.ptr) -> i1
    cf.cond_br %dma, ^drop(%enotsup, %x : i64, !llvm.ptr), ^alloc
  ^drop(%ed: i64, %xd: !llvm.ptr):
    %sd = llvm.mlir.addressof @st_dmabuf : !llvm.ptr
    func.call @report_no(%sd, %ed) : (!llvm.ptr, i64) -> ()
    llvm.call @xd_close(%xd) : (!llvm.ptr) -> ()
    llvm.call @xd_free(%xd) : (!llvm.ptr) -> ()
    return %z : !llvm.ptr
  ^alloc:
    %osz = layout.size @wlo
    %rcap = layout.constant @WLO_RBUF
    %o = llvm.call @alloc_zeroed(%osz) : (i64) -> !llvm.ptr
    %rb = llvm.call @alloc(%rcap) : (i64) -> !llvm.ptr
    %no = llvm.icmp "eq" %o, %z : !llvm.ptr
    %nr = llvm.icmp "eq" %rb, %z : !llvm.ptr
    %nm = arith.ori %no, %nr : i1
    cf.cond_br %nm, ^nomem(%o, %rb : !llvm.ptr, !llvm.ptr), ^start
  ^nomem(%oa: !llvm.ptr, %rba: !llvm.ptr):
    %nn1 = llvm.icmp "ne" %oa, %z : !llvm.ptr
    scf.if %nn1 {
      llvm.call @free(%oa) : (!llvm.ptr) -> ()
    }
    %nn2 = llvm.icmp "ne" %rba, %z : !llvm.ptr
    scf.if %nn2 {
      llvm.call @free(%rba) : (!llvm.ptr) -> ()
    }
    %sm = llvm.mlir.addressof @st_mem : !llvm.ptr
    func.call @report_no(%sm, %enomem) : (!llvm.ptr, i64) -> ()
    llvm.call @xd_close(%x) : (!llvm.ptr) -> ()
    llvm.call @xd_free(%x) : (!llvm.ptr) -> ()
    return %z : !llvm.ptr
  ^start:
    layout.store %x, %o, @wlo::@xd : !llvm.ptr, !llvm.ptr
    layout.store %rb, %o, @wlo::@rbuf : !llvm.ptr, !llvm.ptr
    layout.store %c2, %o, @wlo::@next_id : i64, !llvm.ptr
    layout.store %w, %o, @wlo::@width : i64, !llvm.ptr
    layout.store %h, %o, @wlo::@height : i64, !llvm.ptr
    %ev = layout.addr %o, @wlo::@ev : !llvm.ptr
    llvm.call @wait_init(%ev) : (!llvm.ptr) -> ()
    %task = work.spawn @rx(%o) io
    layout.store %task, %o, @wlo::@task : !llvm.ptr, !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %span : i64
    %rd = func.call @discover(%o, %dl) : (!llvm.ptr, i64) -> i64
    %okd = arith.cmpi eq, %rd, %c0 : i64
    %sr = llvm.mlir.addressof @st_registry : !llvm.ptr
    cf.cond_br %okd, ^globals, ^fail(%sr, %rd : !llvm.ptr, i64)
  ^globals:
    %gc = layout.load %o, @wlo::@g_compositor : !llvm.ptr -> i64
    %vc = layout.load %o, @wlo::@v_compositor : !llvm.ptr -> i64
    %gs = layout.load %o, @wlo::@g_shm : !llvm.ptr -> i64
    %gw = layout.load %o, @wlo::@g_wm_base : !llvm.ptr -> i64
    %hc = arith.cmpi ne, %gc, %c0 : i64
    %v4 = arith.cmpi uge, %vc, %c4 : i64
    %hs = arith.cmpi ne, %gs, %c0 : i64
    %hw = arith.cmpi ne, %gw, %c0 : i64
    %a0 = arith.andi %hc, %v4 : i1
    %a1 = arith.andi %hs, %hw : i1
    %all = arith.andi %a0, %a1 : i1
    %sg = llvm.mlir.addressof @st_globals : !llvm.ptr
    cf.cond_br %all, ^toplevel, ^fail(%sg, %enoent : !llvm.ptr, i64)
  ^toplevel:
    %rt = func.call @toplevel(%o) : (!llvm.ptr) -> i64
    %okt = arith.cmpi eq, %rt, %c0 : i64
    %st = llvm.mlir.addressof @st_toplevel : !llvm.ptr
    cf.cond_br %okt, ^configure, ^fail(%st, %rt : !llvm.ptr, i64)
  ^configure:
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dl2 = arith.addi %t1, %span : i64
    %cp = layout.addr %o, @wlo::@configured : !llvm.ptr
    %rc = func.call @await_eq(%o, %cp, %c1, %dl2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %okc = arith.cmpi eq, %rc, %c0 : i64
    %scf = llvm.mlir.addressof @st_configure : !llvm.ptr
    cf.cond_br %okc, ^ready, ^fail(%scf, %rc : !llvm.ptr, i64)
  ^ready:
    %m = llvm.mlir.addressof @m_out : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%w) : (i64) -> ()
    %mx = llvm.mlir.addressof @m_x : !llvm.ptr
    llvm.call @puts(%mx) : (!llvm.ptr) -> ()
    llvm.call @putu64(%h) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_out2 : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    return %o : !llvm.ptr
  ^fail(%step: !llvm.ptr, %e: i64):
    func.call @report_no(%step, %e) : (!llvm.ptr, i64) -> ()
    func.call @wlo_close(%o) : (!llvm.ptr) -> ()
    return %z : !llvm.ptr
  }

  // Ends the output: its images, then the context (its end completes the
  // receive task's poll, so the task returns), the task, the transport and
  // the state.
  func.func @wlo_close(%o: !llvm.ptr) {
    func.call @images_free(%o) : (!llvm.ptr) -> ()
    %x = layout.load %o, @wlo::@xd : !llvm.ptr -> !llvm.ptr
    llvm.call @xd_close(%x) : (!llvm.ptr) -> ()
    %task = layout.load %o, @wlo::@task : !llvm.ptr -> !llvm.ptr
    %j = work.join %task
    llvm.call @xd_free(%x) : (!llvm.ptr) -> ()
    %rb = layout.load %o, @wlo::@rbuf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%rb) : (!llvm.ptr) -> ()
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    return
  }

  //===-- images -----------------------------------------------------------===//

  func.func private @img(%o: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %m = layout.addr %o, @wlo::@imgs[%k] : !llvm.ptr
    return %m : !llvm.ptr
  }

  // Destroys every image: wl_buffer.destroy (0) and wl_shm_pool.destroy
  // (1) while the output runs (the host keeps what it shows), then the
  // blob surface.
  func.func private @images_free(%o: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @WLO_IMAGES
    %z = llvm.mlir.zero : !llvm.ptr
    %e = func.call @error(%o) : (!llvm.ptr) -> i64
    %live = arith.cmpi eq, %e, %c0 : i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %m = func.call @img(%o, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %m, @wlo_img::@surf : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %s, %z : !llvm.ptr
      scf.if %has {
        scf.if %live {
          %buf = layout.load %m, @wlo_img::@buffer : !llvm.ptr -> i64
          %pool = layout.load %m, @wlo_img::@pool : !llvm.ptr -> i64
          %r1 = func.call @send1(%o, %buf, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %r2 = func.call @send1(%o, %pool, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        }
        func.call @lock(%o) : (!llvm.ptr) -> ()
        layout.store %z, %m, @wlo_img::@surf : !llvm.ptr, !llvm.ptr
        func.call @unlock(%o) : (!llvm.ptr) -> ()
        %rd = llvm.call @gpu_surface_destroy(%s) : (!llvm.ptr) -> i64
      }
    }
    layout.store %c0, %o, @wlo::@img_w : i64, !llvm.ptr
    layout.store %c0, %o, @wlo::@img_h : i64, !llvm.ptr
    return
  }

  // Image m of w x h: a host image (xd_surface) wrapped by its own
  // wl_shm_pool (the image's fd sent with wl_shm.create_pool) and
  // wl_buffer (offset 0, the host's stride, XRGB8888); stale everywhere.
  func.func private @image_new(%o: !llvm.ptr, %m: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %x = layout.load %o, @wlo::@xd : !llvm.ptr -> !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ri = llvm.call @xd_surface(%x, %w, %h, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %oki = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %oki, ^msg, ^out(%ri : i64)
  ^msg:
    %s = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %msg = func.call @msgbuf() : () -> !llvm.ptr
    %nm = llvm.icmp "eq" %msg, %z : !llvm.ptr
    cf.cond_br %nm, ^drop(%enomem : i64), ^send
  ^send:
    %pool = func.call @newid(%o) : (!llvm.ptr) -> i64
    %buf = func.call @newid(%o) : (!llvm.ptr) -> i64
    %shm = layout.load %o, @wlo::@shm : !llvm.ptr -> i64
    %size = layout.load %s, @gpu_surface::@hsize : !llvm.ptr -> i64
    %stride = llvm.call @gpu_surface_stride(%s) : (!llvm.ptr) -> i64
    // wl_shm.create_pool (0): new id, fd (out of band), size.
    %o1 = func.call @begin(%msg, %c0, %shm, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %o2 = func.call @w32(%msg, %o1, %pool) : (!llvm.ptr, i64, i64) -> i64
    %o3 = func.call @w32(%msg, %o2, %size) : (!llvm.ptr, i64, i64) -> i64
    %e1 = func.call @finish(%msg, %c0, %o3) : (!llvm.ptr, i64, i64) -> i64
    // wl_shm_pool.create_buffer (0): new id, offset 0, w, h, stride,
    // format XRGB8888 (1).
    %o4 = func.call @begin(%msg, %e1, %pool, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %o5 = func.call @w32(%msg, %o4, %buf) : (!llvm.ptr, i64, i64) -> i64
    %o6 = func.call @w32(%msg, %o5, %c0) : (!llvm.ptr, i64, i64) -> i64
    %o7 = func.call @w32(%msg, %o6, %w) : (!llvm.ptr, i64, i64) -> i64
    %o8 = func.call @w32(%msg, %o7, %h) : (!llvm.ptr, i64, i64) -> i64
    %o9 = func.call @w32(%msg, %o8, %stride) : (!llvm.ptr, i64, i64) -> i64
    %o10 = func.call @w32(%msg, %o9, %c1) : (!llvm.ptr, i64, i64) -> i64
    %e2 = func.call @finish(%msg, %e1, %o10) : (!llvm.ptr, i64, i64) -> i64
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rid = llvm.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    llvm.store %rid, %idp : i64, !llvm.ptr
    %rs = llvm.call @xd_send(%x, %msg, %e2, %idp, %c1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%msg) : (!llvm.ptr) -> ()
    %oks = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %oks, ^record, ^drop(%rs : i64)
  ^record:
    %st = layout.addr %m, @wlo_img::@stale : !llvm.ptr
    llvm.call @dirty_init(%st, %w, %h) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @dirty_add(%st, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @lock(%o) : (!llvm.ptr) -> ()
    layout.store %buf, %m, @wlo_img::@buffer : i64, !llvm.ptr
    layout.store %pool, %m, @wlo_img::@pool : i64, !llvm.ptr
    layout.store %c0, %m, @wlo_img::@busy : i64, !llvm.ptr
    layout.store %c0, %m, @wlo_img::@seq : i64, !llvm.ptr
    layout.store %s, %m, @wlo_img::@surf : !llvm.ptr, !llvm.ptr
    func.call @unlock(%o) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^drop(%ed: i64):
    %rd = llvm.call @gpu_surface_destroy(%s) : (!llvm.ptr) -> i64
    cf.br ^out(%ed : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // The images at w x h, made anew when the size changed: 0 or -errno
  // (then there are none).
  func.func private @images(%o: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @WLO_IMAGES
    %cw = layout.load %o, @wlo::@img_w : !llvm.ptr -> i64
    %ch = layout.load %o, @wlo::@img_h : !llvm.ptr -> i64
    %sw = arith.cmpi eq, %cw, %w : i64
    %sh = arith.cmpi eq, %ch, %h : i64
    %same = arith.andi %sw, %sh : i1
    cf.cond_br %same, ^out(%c0 : i64), ^make
  ^make:
    func.call @images_free(%o) : (!llvm.ptr) -> ()
    %r = scf.for %k = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %e, %c0 : i64
      %e1 = scf.if %ok -> (i64) {
        %m = func.call @img(%o, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %x = func.call @image_new(%o, %m, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %e1 : i64
    }
    %made = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %made, ^sized, ^undo
  ^sized:
    layout.store %w, %o, @wlo::@img_w : i64, !llvm.ptr
    layout.store %h, %o, @wlo::@img_h : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^undo:
    func.call @images_free(%o) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // The image a present writes: the least recently written one the host
  // does not hold, waiting for a release until the deadline.  Its index,
  // the output's error or -ETIMEDOUT.
  func.func private @pick(%o: !llvm.ptr, %deadline: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %etime = arith.constant -110 : i64
    %top = arith.constant 9223372036854775807 : i64
    %n = layout.constant @WLO_IMAGES
    %ev = layout.addr %o, @wlo::@ev : !llvm.ptr
    // -2 while waiting (an index is >= 0, an error below -2).
    %r = scf.while (%k = %m2) : (i64) -> i64 {
      %more = arith.cmpi eq, %k, %m2 : i64
      scf.condition(%more) %k : i64
    } do {
    ^bb0(%k0: i64):
      llvm.call @wait_reset(%ev) : (!llvm.ptr) -> ()
      %e = func.call @error(%o) : (!llvm.ptr) -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      func.call @lock(%o) : (!llvm.ptr) -> ()
      %best:2 = scf.for %i = %c0 to %n step %c1 iter_args(%bi = %m1, %bs = %top) -> (i64, i64) : i64 {
        %m = func.call @img(%o, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %busy = layout.load %m, @wlo_img::@busy atomic acquire : !llvm.ptr -> i64
        %seq = layout.load %m, @wlo_img::@seq : !llvm.ptr -> i64
        %free = arith.cmpi eq, %busy, %c0 : i64
        %older = arith.cmpi slt, %seq, %bs : i64
        %take = arith.andi %free, %older : i1
        %ni = arith.select %take, %i, %bi : i64
        %ns = arith.select %take, %seq, %bs : i64
        scf.yield %ni, %ns : i64, i64
      }
      func.call @unlock(%o) : (!llvm.ptr) -> ()
      %found = arith.cmpi sge, %best#0, %c0 : i64
      %v = scf.if %bad -> (i64) {
        scf.yield %e : i64
      } else {
        %w = scf.if %found -> (i64) {
          scf.yield %best#0 : i64
        } else {
          %val, %late = work.await %ev until %deadline
          %t = arith.select %late, %etime, %m2 : i64
          scf.yield %t : i64
        }
        scf.yield %w : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @wlo_present(%o: !llvm.ptr, %s: !llvm.ptr, %rects: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %second = arith.constant 1000000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %maxr = layout.constant @DIRTY_RECTS
    %nimg = layout.constant @WLO_IMAGES
    %toomany = arith.cmpi ugt, %n, %maxr : i64
    cf.cond_br %toomany, ^out(%einval : i64), ^alive
  ^alive:
    %e0 = func.call @error(%o) : (!llvm.ptr) -> i64
    %dead = arith.cmpi ne, %e0, %c0 : i64
    cf.cond_br %dead, ^out(%e0 : i64), ^images
  ^images:
    %w = llvm.call @gpu_surface_width(%s) : (!llvm.ptr) -> i64
    %h = llvm.call @gpu_surface_height(%s) : (!llvm.ptr) -> i64
    %ri = func.call @images(%o, %w, %h) : (!llvm.ptr, i64, i64) -> i64
    %oki = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %oki, ^pick, ^out(%ri : i64)
  ^pick:
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %second : i64
    %k = func.call @pick(%o, %dl) : (!llvm.ptr, i64) -> i64
    %got = arith.cmpi sge, %k, %c0 : i64
    cf.cond_br %got, ^stale, ^out(%k : i64)
  ^stale:
    // Every image lacks this frame's rectangles; the picked one gets its
    // whole stale region, as at most DIRTY_RECTS merged rectangles.
    scf.for %j = %c0 to %nimg step %c1 : i64 {
      %mj = func.call @img(%o, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %stj = layout.addr %mj, @wlo_img::@stale : !llvm.ptr
      scf.for %q = %c0 to %n step %c1 : i64 {
        %qo = arith.muli %q, %c4 : i64
        %qp = llvm.getelementptr %rects[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %qx = llvm.load %qp : !llvm.ptr -> i64
        %qyp = llvm.getelementptr %qp[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %qwp = llvm.getelementptr %qp[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %qhp = llvm.getelementptr %qp[3] : (!llvm.ptr) -> !llvm.ptr, i64
        %qy = llvm.load %qyp : !llvm.ptr -> i64
        %qw = llvm.load %qwp : !llvm.ptr -> i64
        %qh = llvm.load %qhp : !llvm.ptr -> i64
        llvm.call @dirty_add(%stj, %qx, %qy, %qw, %qh) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
    }
    %m = func.call @img(%o, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %st = layout.addr %m, @wlo_img::@stale : !llvm.ptr
    %lb = arith.muli %maxr, %c4 : i64
    %list = llvm.alloca %lb x i64 : (i64) -> !llvm.ptr
    %nr = llvm.call @dirty_rects(%st, %list, %maxr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @dirty_clear(%st) : (!llvm.ptr) -> ()
    %is = layout.load %m, @wlo_img::@surf : !llvm.ptr -> !llvm.ptr
    %px = llvm.call @gpu_surface_pixels(%s) : (!llvm.ptr) -> !llvm.ptr
    %sstride = llvm.call @gpu_surface_stride(%s) : (!llvm.ptr) -> i64
    %map = llvm.call @gpu_surface_map(%is) : (!llvm.ptr) -> !llvm.ptr
    %dstride = llvm.call @gpu_surface_stride(%is) : (!llvm.ptr) -> i64
    scf.for %q = %c0 to %nr step %c1 : i64 {
      %qo = arith.muli %q, %c4 : i64
      %qp = llvm.getelementptr %list[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %qx = llvm.load %qp : !llvm.ptr -> i64
      %qyp = llvm.getelementptr %qp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %qwp = llvm.getelementptr %qp[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %qhp = llvm.getelementptr %qp[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %qy = llvm.load %qyp : !llvm.ptr -> i64
      %qw = llvm.load %qwp : !llvm.ptr -> i64
      %qh = llvm.load %qhp : !llvm.ptr -> i64
      %bytes = arith.muli %qw, %c4 : i64
      %col = arith.muli %qx, %c4 : i64
      %yend = arith.addi %qy, %qh : i64
      scf.for %y = %qy to %yend step %c1 : i64 {
        %srow = arith.muli %y, %sstride : i64
        %drow = arith.muli %y, %dstride : i64
        %so = arith.addi %srow, %col : i64
        %do = arith.addi %drow, %col : i64
        %src = llvm.getelementptr %px[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %dst = llvm.getelementptr %map[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cp = llvm.call @memcpy(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    }
    %msg = func.call @msgbuf() : () -> !llvm.ptr
    %nm = llvm.icmp "eq" %msg, %z : !llvm.ptr
    cf.cond_br %nm, ^out(%enomem : i64), ^build
  ^build:
    %surf = layout.load %o, @wlo::@surface : !llvm.ptr -> i64
    %buf = layout.load %m, @wlo_img::@buffer : !llvm.ptr -> i64
    // wl_surface.attach (1): buffer, 0, 0.
    %o1 = func.call @begin(%msg, %c0, %surf, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %o2 = func.call @w32(%msg, %o1, %buf) : (!llvm.ptr, i64, i64) -> i64
    %o3 = func.call @w32(%msg, %o2, %c0) : (!llvm.ptr, i64, i64) -> i64
    %o4 = func.call @w32(%msg, %o3, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e1 = func.call @finish(%msg, %c0, %o4) : (!llvm.ptr, i64, i64) -> i64
    // wl_surface.damage_buffer (9) per copied rectangle.
    %e2 = scf.for %q = %c0 to %nr step %c1 iter_args(%at = %e1) -> (i64) : i64 {
      %qo = arith.muli %q, %c4 : i64
      %qp = llvm.getelementptr %list[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %qx = llvm.load %qp : !llvm.ptr -> i64
      %qyp = llvm.getelementptr %qp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %qwp = llvm.getelementptr %qp[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %qhp = llvm.getelementptr %qp[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %qy = llvm.load %qyp : !llvm.ptr -> i64
      %qw = llvm.load %qwp : !llvm.ptr -> i64
      %qh = llvm.load %qhp : !llvm.ptr -> i64
      %d1 = func.call @begin(%msg, %at, %surf, %c9) : (!llvm.ptr, i64, i64, i64) -> i64
      %d2 = func.call @w32(%msg, %d1, %qx) : (!llvm.ptr, i64, i64) -> i64
      %d3 = func.call @w32(%msg, %d2, %qy) : (!llvm.ptr, i64, i64) -> i64
      %d4 = func.call @w32(%msg, %d3, %qw) : (!llvm.ptr, i64, i64) -> i64
      %d5 = func.call @w32(%msg, %d4, %qh) : (!llvm.ptr, i64, i64) -> i64
      %de = func.call @finish(%msg, %at, %d5) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %de : i64
    }
    // wl_surface.commit (6).
    %o5 = func.call @begin(%msg, %e2, %surf, %c6) : (!llvm.ptr, i64, i64, i64) -> i64
    %e3 = func.call @finish(%msg, %e2, %o5) : (!llvm.ptr, i64, i64) -> i64
    // Held from the commit on (a release can only follow it), and the
    // newest image.
    %sq = layout.load %o, @wlo::@seq : !llvm.ptr -> i64
    %sq1 = arith.addi %sq, %c1 : i64
    layout.store %sq1, %o, @wlo::@seq : i64, !llvm.ptr
    layout.store %sq1, %m, @wlo_img::@seq : i64, !llvm.ptr
    layout.store %c1, %m, @wlo_img::@busy atomic release : i64, !llvm.ptr
    // The image is host memory mapped write-combining: its rows are
    // drained before the commit reaches the host compositor.
    io.device_fence store_store write_combining
    %r = func.call @send(%o, %msg, %e3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %cm = layout.load %o, @wlo::@commits : !llvm.ptr -> i64
      %cm1 = arith.addi %cm, %c1 : i64
      layout.store %cm1, %o, @wlo::@commits : i64, !llvm.ptr
    } else {
      layout.store %c0, %m, @wlo_img::@busy atomic release : i64, !llvm.ptr
    }
    cf.br ^out(%r : i64)
  ^out(%e: i64):
    return %e : i64
  }
}
