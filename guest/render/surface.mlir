// Producer surfaces (spec §16.1, §16.5): a task's own retained scene that
// the compositor composes, drawn by the renderer, into the display scene.
//
// Model: the client-buffer protocol of Wayland's core surfaces (a client
// publishes a buffer with wl_surface.commit, declaring its changed
// region; the compositor latches the newest committed buffer at its next
// frame and releases the one it showed before) with EGL_EXT_buffer_age's
// partial redraw (a buffer is only redrawn over the region it lacks of
// the newest content).  The producer does not rasterise: it keeps a
// retained scene of the surface's size (render/scene.mlir) and commits
// it.  A commit snapshots the scene into the buffer's own snapshot scene
// (scene_copy, O(commands)); the buffer shows its snapshot, and the
// renderer draws it: what the buffer lacked of the newest commit plus the
// commit's damage is the region to draw from the snapshot, into its
// texture (@upload) and into its pixels (@cpu), each when needed.
//
// A surface has two buffers, w x h premultiplied ARGB scene images
// (render/scene.mlir scene_image_blank: reference counted, so a frame
// snapshot or a texture keeps a buffer's memory alive after the surface
// let go of it), each with its snapshot scene.  A buffer is the one a
// commit is filling, pending (committed, not latched yet), shown
// (latched: the compositor's image command samples it) or free.  A
// commit only fills a free buffer and the compositor only reads the
// shown one (and, when latching, the pending one), so a commit never
// writes a buffer the compositor reads: with the shown buffer and a
// pending one, a commit waits until the compositor's next frame latches
// the pending buffer and so frees the shown one (FIFO presentation: a
// producer runs at most one frame ahead of the display).  A commit while
// a buffer is still pending replaces it (its damage carries over), as a
// Wayland commit replaces an unlatched one.  Each buffer keeps the region
// it lacks of the newest commit (@stale: the damage committed in the
// other buffer since).
//
// Compositor side (render/compositor.mlir: the image command of a layer's
// block, render/layer.mlir; or a test composing its own scene): the
// surface is an image command of the display scene placed at (x, y) and
// drawn at w' x h' (bilinear when that is not the buffer's size) at an
// opacity (the command's alpha, render/scene.mlir).  A scene whose
// background is translucent (a layer composed over what is below it,
// such as frosted chrome) is drawn with its tiles cleared first
// (render/scene.mlir) and, on the GPU, whole into its cleared texture
// (render/gpurender.mlir gpur_render_image).
// surf_latch, under the caller's scene lock, makes the pending buffer the
// shown one, swaps it into the image command without damage
// (scene_swap_image) and records the commit's damage mapped into the
// display (each damage rectangle scaled to w' x h', grown by one pixel
// on every side when scaled, for the bilinear footprint; the whole
// placement the first time a surface is latched).  With the GPU
// renderer, surf_upload draws the shown buffer's region of its snapshot
// into the buffer's render-target texture on the GPU (render/gpurender
// .mlir gpur_render_image: a pass of the full frame build, so paths,
// effect groups and text draw as in the display scene) before the display
// frame samples it, and keeps the other buffer's texture alive
// (gpur_image_keep), so alternating buffers never re-create their
// textures; a frame the CPU renders first calls surf_render_cpu, which
// draws the pixels' region with the CPU renderer (render/frame.mlir
// render_frame).  surf_detach, once a frame without the surface has been
// rendered, gives the shown buffer back (it stays the content to latch,
// whole, when the surface is shown again).
//
//   surf_new_scene(scene, opaque) -> surf | null   a surface of scene's
//       size (two zeroed buffers and two snapshot scenes of its capacity
//       and background), one reference; scene stays the producer's and
//       must outlive the surface's commits; opaque != 0 promises alpha
//       255 in every pixel the scene draws (the image commands then
//       occlude what is below)
//   surf_retain(s), surf_release(s)          the last release drops the
//       buffers and snapshots (scenes and textures may keep the buffers'
//       images alive)
//   surf_notify(s, fn, ctx)                  fn(ctx) after every commit
//       (null: none); the compositor requests a frame
//   surf_commit_scene(s) -> 0 | -ENOSPC   publishes a snapshot of the
//       scene with its damage (blocks while no buffer is free), then
//       calls the notify function; -ENOSPC (no snapshot: the scene stays
//       wholly damaged for the next commit)
//   surf_latch(s, scene, id, x, y, w, h) -> 1 latched | 0 nothing pending
//   surf_upload(s, renderer) -> 0 | -errno   the shown buffer's changes
//       drawn from its snapshot into its texture on the GPU (a failure
//       marks the whole buffer for the next upload)
//   surf_render_cpu(s, pool) -> 0 | -errno   the shown buffer's region its
//       pixels lack drawn from its snapshot with render pool pool
//   surf_render_cpu_all(surfs, pools, n) -> 0 | the first error in slot
//       order: surf_render_cpu(surfs[k], pools[k]) for every k < n with
//       both non-null (a slot without a pool keeps its damage); two or
//       more such slots render as one work.parallel_for of grain 1, each
//       with its own pool (a render pool runs one frame at a time), so
//       the surfaces' tile passes share the CPUs instead of joining one
//       after another; one slot renders in the caller.  O(n) besides the
//       renders (the compositor's CPU frame, test_surface_render_all:
//       four 512 x 512 surfaces, fastest of 8 rounds per boot, 3 boots, 4
//       vCPUs pinned under SCHED_RR: one after another 3161 / 9004 / 4209
//       us, together 2387 / 6104 / 2653 us, 1.3x-1.6x).
//   surf_committed(s) -> commits published so far; surf_latched(s) ->
//       commits latched so far (the compositor's reports wait for every
//       commit made before the report call, render/compositor.mlir)
//   surf_image(s) -> the shown buffer's image | null
//   surf_detach(s)
// One producer task uses a surface's producer side; the compositor's
// calls come from one task.  surf_commit_scene is O(commands);
// surf_latch O(damage rectangles); surf_upload one GPU pass, O(commands
// meeting the damage); surf_render_cpu O(damaged pixels x commands per
// tile).
// State: @surf (guest/layout/surface.mlir).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_add(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @dirty_merge(!llvm.ptr, !llvm.ptr)
  llvm.func @dirty_clear(!llvm.ptr)
  llvm.func @dirty_tiles(!llvm.ptr) -> i64
  llvm.func @dirty_rects(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @scene_image_blank(i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @scene_swap_image(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_damage(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @gpur_render_image(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_copy(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @render_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @gpur_image_keep(!llvm.ptr, !llvm.ptr)

  func.func private @lock(%s: !llvm.ptr) {
    %l = layout.addr %s, @surf::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @unlock(%s: !llvm.ptr) {
    %l = layout.addr %s, @surf::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @img(%s: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.load %s, @surf::@img[%i] : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }
  // A canvas over buffer i (stride w * 4, clip = the surface).
  func.func private @canvas_on(%s: !llvm.ptr, %i: i64, %cv: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %w = layout.load %s, @surf::@width : !llvm.ptr -> i64
    %h = layout.load %s, @surf::@height : !llvm.ptr -> i64
    %im = func.call @img(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %px = llvm.call @scene_image_pixels(%im) : (!llvm.ptr) -> !llvm.ptr
    %stride = arith.muli %w, %c4 : i64
    llvm.call @canvas_init(%cv, %px, %w, %h, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    return
  }
  func.func private @wake_free(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %w = layout.addr %s, @surf::@free : !llvm.ptr
    work.wake %w, %c0
    return
  }

  //===-- lifetime --------------------------------------------------------===//

  // The surface record and its two zeroed w x h buffers (w, h > 0), one
  // reference; null when out of memory.
  func.func private @surf_new(%w: i64, %h: i64, %opaque: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @surf
    %s = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ns = llvm.icmp "eq" %s, %z : !llvm.ptr
    cf.cond_br %ns, ^none, ^bufs
  ^bufs:
    %i0 = llvm.call @scene_image_blank(%w, %h, %opaque) : (i64, i64, i64) -> !llvm.ptr
    %i1 = llvm.call @scene_image_blank(%w, %h, %opaque) : (i64, i64, i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %i0, %z : !llvm.ptr
    %n1 = llvm.icmp "eq" %i1, %z : !llvm.ptr
    %nb = arith.ori %n0, %n1 : i1
    cf.cond_br %nb, ^undo(%s, %i0, %i1 : !llvm.ptr, !llvm.ptr, !llvm.ptr), ^init
  ^init:
    layout.store %c1, %s, @surf::@refs : i64, !llvm.ptr
    layout.store %w, %s, @surf::@width : i64, !llvm.ptr
    layout.store %h, %s, @surf::@height : i64, !llvm.ptr
    %op = arith.cmpi ne, %opaque, %c0 : i64
    %opw = arith.extui %op : i1 to i64
    layout.store %opw, %s, @surf::@opaque : i64, !llvm.ptr
    layout.store %m1, %s, @surf::@newest : i64, !llvm.ptr
    layout.store %m1, %s, @surf::@pending : i64, !llvm.ptr
    layout.store %m1, %s, @surf::@shown : i64, !llvm.ptr
    layout.store %i0, %s, @surf::@img[%c0] : !llvm.ptr, !llvm.ptr
    layout.store %i1, %s, @surf::@img[%c1] : !llvm.ptr, !llvm.ptr
    %fw = layout.addr %s, @surf::@free : !llvm.ptr
    llvm.call @wait_init(%fw) : (!llvm.ptr) -> ()
    %dm = layout.addr %s, @surf::@damage : !llvm.ptr
    llvm.call @dirty_init(%dm, %w, %h) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %c2 step %c1 : i64 {
      %st = layout.addr %s, @surf::@stale[%i] : !llvm.ptr
      %up = layout.addr %s, @surf::@upload[%i] : !llvm.ptr
      %cd = layout.addr %s, @surf::@cpu[%i] : !llvm.ptr
      llvm.call @dirty_init(%st, %w, %h) : (!llvm.ptr, i64, i64) -> ()
      llvm.call @dirty_init(%up, %w, %h) : (!llvm.ptr, i64, i64) -> ()
      llvm.call @dirty_init(%cd, %w, %h) : (!llvm.ptr, i64, i64) -> ()
    }
    return %s : !llvm.ptr
  ^undo(%us: !llvm.ptr, %u0: !llvm.ptr, %u1: !llvm.ptr):
    llvm.call @scene_image_release(%u0) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%u1) : (!llvm.ptr) -> ()
    llvm.call @free(%us) : (!llvm.ptr) -> ()
    cf.br ^none
  ^none:
    return %z : !llvm.ptr
  }

  func.func @surf_new_scene(%sc: !llvm.ptr, %opaque: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %w = layout.load %sc, @scene::@width : !llvm.ptr -> i64
    %h = layout.load %sc, @scene::@height : !llvm.ptr -> i64
    %cap = layout.load %sc, @scene::@capacity : !llvm.ptr -> i64
    %bg = layout.load %sc, @scene::@background : !llvm.ptr -> i64
    %s = func.call @surf_new(%w, %h, %opaque) : (i64, i64, i64) -> !llvm.ptr
    %ns = llvm.icmp "eq" %s, %z : !llvm.ptr
    cf.cond_br %ns, ^none, ^snaps
  ^snaps:
    %s0 = llvm.call @scene_new(%w, %h, %cap, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %s1 = llvm.call @scene_new(%w, %h, %cap, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    layout.store %s0, %s, @surf::@snap[%c0] : !llvm.ptr, !llvm.ptr
    layout.store %s1, %s, @surf::@snap[%c1] : !llvm.ptr, !llvm.ptr
    layout.store %sc, %s, @surf::@scene : !llvm.ptr, !llvm.ptr
    %n0 = llvm.icmp "eq" %s0, %z : !llvm.ptr
    %n1 = llvm.icmp "eq" %s1, %z : !llvm.ptr
    %nb = arith.ori %n0, %n1 : i1
    cf.cond_br %nb, ^undo, ^made
  ^undo:
    func.call @surf_release(%s) : (!llvm.ptr) -> ()
    cf.br ^none
  ^made:
    return %s : !llvm.ptr
  ^none:
    return %z : !llvm.ptr
  }

  func.func @surf_retain(%s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %s, @surf::@refs : !llvm.ptr
    %old = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  func.func @surf_release(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %rp = layout.addr %s, @surf::@refs : !llvm.ptr
    %old = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      // The producer's scene stays its own; a snapshot is null only when
      // surf_new_scene could not make it.
      scf.for %i = %c0 to %c2 step %c1 : i64 {
        %im = func.call @img(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @scene_image_release(%im) : (!llvm.ptr) -> ()
        %sn = layout.load %s, @surf::@snap[%i] : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %sn, %z : !llvm.ptr
        scf.if %has {
          llvm.call @scene_free(%sn) : (!llvm.ptr) -> ()
        }
      }
      llvm.call @free(%s) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @surf_notify(%s: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) {
    func.call @lock(%s) : (!llvm.ptr) -> ()
    layout.store %fn, %s, @surf::@notify : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %s, @surf::@notify_ctx : !llvm.ptr, !llvm.ptr
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return
  }

  //===-- producer --------------------------------------------------------===//

  // Under the lock: a free buffer (neither pending nor shown), preferring
  // one that is not the newest commit; -1 when none.
  func.func private @pick(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %p = layout.load %s, @surf::@pending : !llvm.ptr -> i64
    %sh = layout.load %s, @surf::@shown : !llvm.ptr -> i64
    %nw = layout.load %s, @surf::@newest : !llvm.ptr -> i64
    %p0 = arith.cmpi eq, %p, %c0 : i64
    %s0 = arith.cmpi eq, %sh, %c0 : i64
    %p1 = arith.cmpi eq, %p, %c1 : i64
    %s1 = arith.cmpi eq, %sh, %c1 : i64
    %u0 = arith.ori %p0, %s0 : i1
    %u1 = arith.ori %p1, %s1 : i1
    %true = arith.constant true
    %f0 = arith.xori %u0, %true : i1
    %f1 = arith.xori %u1, %true : i1
    // Both free: the one that is not the newest (buffer 0 when none is).
    %n0 = arith.cmpi eq, %nw, %c0 : i64
    %both = arith.andi %f0, %f1 : i1
    %pref = arith.select %n0, %c1, %c0 : i64
    %one = arith.select %f0, %c0, %c1 : i64
    %any = arith.ori %f0, %f1 : i1
    %pick0 = arith.select %both, %pref, %one : i64
    %r = arith.select %any, %pick0, %m1 : i64
    return %r : i64
  }

  // The buffer a commit fills: a free one (@pick), waiting until the
  // compositor frees one.  Only the producer takes buffers, so the one
  // picked stays free until the commit publishes it.
  func.func private @claim(%s: !llvm.ptr) -> i64 {
    %m1 = arith.constant -1 : i64
    %fw = layout.addr %s, @surf::@free : !llvm.ptr
    // Reset, re-check under the lock, then wait: a buffer freed after the
    // reset signals the object, so the wait returns at once.
    %got = scf.while (%k = %m1) : (i64) -> i64 {
      %more = arith.cmpi eq, %k, %m1 : i64
      scf.condition(%more) %k : i64
    } do {
    ^bb0(%k0: i64):
      llvm.call @wait_reset(%fw) : (!llvm.ptr) -> ()
      func.call @lock(%s) : (!llvm.ptr) -> ()
      %i = func.call @pick(%s) : (!llvm.ptr) -> i64
      func.call @unlock(%s) : (!llvm.ptr) -> ()
      %wait = arith.cmpi eq, %i, %m1 : i64
      scf.if %wait {
        %v = work.wait %fw
      }
      scf.yield %i : i64
    }
    return %got : i64
  }

  // Publishes buffer i with damage bd (surface pixels): the other buffer
  // now lacks it, the pending commit carries it (with a replaced
  // commit's), and i's texture and pixels lack it; then notifies.
  func.func private @surf_commit(%s: !llvm.ptr, %i: i64, %bd: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %o = arith.xori %i, %c1 : i64
    %so = layout.addr %s, @surf::@stale[%o] : !llvm.ptr
    %ui = layout.addr %s, @surf::@upload[%i] : !llvm.ptr
    %ci = layout.addr %s, @surf::@cpu[%i] : !llvm.ptr
    %dm = layout.addr %s, @surf::@damage : !llvm.ptr
    llvm.call @dirty_merge(%so, %bd) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @dirty_merge(%ui, %bd) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @dirty_merge(%ci, %bd) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @dirty_merge(%dm, %bd) : (!llvm.ptr, !llvm.ptr) -> ()
    %prev = layout.load %s, @surf::@pending : !llvm.ptr -> i64
    %replaced = arith.cmpi sge, %prev, %c0 : i64
    %nc = layout.load %s, @surf::@commits : !llvm.ptr -> i64
    %nc1 = arith.addi %nc, %c1 : i64
    layout.store %nc1, %s, @surf::@commits : i64, !llvm.ptr
    layout.store %i, %s, @surf::@pending : i64, !llvm.ptr
    layout.store %i, %s, @surf::@newest : i64, !llvm.ptr
    %fn = layout.load %s, @surf::@notify : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %s, @surf::@notify_ctx : !llvm.ptr -> !llvm.ptr
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    // A replaced pending buffer is free again.
    scf.if %replaced {
      func.call @wake_free(%s) : (!llvm.ptr) -> ()
    }
    %has = llvm.icmp "ne" %fn, %z : !llvm.ptr
    scf.if %has {
      llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
    }
    return
  }

  func.func @surf_commit_scene(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %sc = layout.load %s, @surf::@scene : !llvm.ptr -> !llvm.ptr
    %i = func.call @claim(%s) : (!llvm.ptr) -> i64
    // The scene's damage since the last commit, and its snapshot: buffer
    // i shows the snapshot, so what it lacked of the newest commit and
    // this damage are the regions to draw from it (texture and pixels).
    %w = layout.load %s, @surf::@width : !llvm.ptr -> i64
    %h = layout.load %s, @surf::@height : !llvm.ptr -> i64
    %dsz = layout.size @dirty
    %bd = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @dirty_init(%bd, %w, %h) : (!llvm.ptr, i64, i64) -> ()
    %nt = llvm.call @scene_take_damage(%sc, %bd) : (!llvm.ptr, !llvm.ptr) -> i64
    %sn = layout.load %s, @surf::@snap[%i] : !llvm.ptr -> !llvm.ptr
    %cr = llvm.call @scene_copy(%sn, %sc) : (!llvm.ptr, !llvm.ptr) -> i64
    %copied = arith.cmpi eq, %cr, %c0 : i64
    cf.cond_br %copied, ^publish, ^unclaim
  ^unclaim:
    // No snapshot: buffer i stays free and the scene is whole damage
    // again for the next commit.
    llvm.call @scene_damage(%sc, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return %cr : i64
  ^publish:
    %st = layout.addr %s, @surf::@stale[%i] : !llvm.ptr
    %up = layout.addr %s, @surf::@upload[%i] : !llvm.ptr
    %cd = layout.addr %s, @surf::@cpu[%i] : !llvm.ptr
    func.call @lock(%s) : (!llvm.ptr) -> ()
    llvm.call @dirty_merge(%up, %st) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @dirty_merge(%cd, %st) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @dirty_clear(%st) : (!llvm.ptr) -> ()
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    func.call @surf_commit(%s, %i, %bd) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    return %c0 : i64
  }

  //===-- compositor ------------------------------------------------------===//

  // Display damage of surface rectangle [a, b) on one axis placed at o
  // and drawn at d of the surface's n pixels: [o + floor(a d / n),
  // o + ceil(b d / n)), grown by one pixel each way when scaled.
  func.func private @map_axis(%a: i64, %b: i64, %n: i64, %o: i64, %d: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %ad = arith.muli %a, %d : i64
    %bd = arith.muli %b, %d : i64
    %lo = arith.divsi %ad, %n : i64
    %nm = arith.subi %n, %c1 : i64
    %bdr = arith.addi %bd, %nm : i64
    %hi = arith.divsi %bdr, %n : i64
    %same = arith.cmpi eq, %d, %n : i64
    %zero = arith.constant 0 : i64
    %grow = arith.select %same, %zero, %c1 : i64
    %lo1 = arith.subi %lo, %grow : i64
    %hi1 = arith.addi %hi, %grow : i64
    %x0 = arith.addi %o, %lo1 : i64
    %x1 = arith.addi %o, %hi1 : i64
    return %x0, %x1 : i64, i64
  }

  func.func @surf_latch(%s: !llvm.ptr, %scene: !llvm.ptr, %id: i64, %x: i64, %y: i64, %dw: i64, %dh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %p = layout.load %s, @surf::@pending : !llvm.ptr -> i64
    %has = arith.cmpi sge, %p, %c0 : i64
    cf.cond_br %has, ^latch, ^idle
  ^idle:
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^latch:
    %old = layout.load %s, @surf::@shown : !llvm.ptr -> i64
    layout.store %p, %s, @surf::@shown : i64, !llvm.ptr
    layout.store %m1, %s, @surf::@pending : i64, !llvm.ptr
    // The pending buffer is the newest commit: every commit so far is
    // latched.
    %nc = layout.load %s, @surf::@commits : !llvm.ptr -> i64
    layout.store %nc, %s, @surf::@latched : i64, !llvm.ptr
    %maxr = layout.constant @DIRTY_RECTS
    %c32 = arith.constant 32 : i64
    %rb = arith.muli %maxr, %c32 : i64
    %rects = llvm.alloca %rb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dm = layout.addr %s, @surf::@damage : !llvm.ptr
    %nt = llvm.call @dirty_tiles(%dm) : (!llvm.ptr) -> i64
    %n0 = llvm.call @dirty_rects(%dm, %rects, %maxr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %some = arith.cmpi ne, %nt, %c0 : i64
    %n = arith.select %some, %n0, %c0 : i64
    llvm.call @dirty_clear(%dm) : (!llvm.ptr) -> ()
    %im = func.call @img(%s, %p) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = layout.load %s, @surf::@width : !llvm.ptr -> i64
    %h = layout.load %s, @surf::@height : !llvm.ptr -> i64
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    // The buffer shown before is free now: no frame after this one
    // reads it.
    %freed = arith.cmpi sge, %old, %c0 : i64
    scf.if %freed {
      func.call @wake_free(%s) : (!llvm.ptr) -> ()
    }
    %sw = llvm.call @scene_swap_image(%scene, %id, %im) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %first = arith.cmpi slt, %old, %c0 : i64
    scf.if %first {
      llvm.call @scene_damage(%scene, %x, %y, %dw, %dh) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    } else {
      scf.for %k = %c0 to %n step %c1 : i64 {
        %o = arith.muli %k, %c4 : i64
        %q = llvm.getelementptr %rects[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %q1 = llvm.getelementptr %q[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %q2 = llvm.getelementptr %q[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %q3 = llvm.getelementptr %q[3] : (!llvm.ptr) -> !llvm.ptr, i64
        %rx = llvm.load %q : !llvm.ptr -> i64
        %ry = llvm.load %q1 : !llvm.ptr -> i64
        %rw = llvm.load %q2 : !llvm.ptr -> i64
        %rh = llvm.load %q3 : !llvm.ptr -> i64
        %rxe = arith.addi %rx, %rw : i64
        %rye = arith.addi %ry, %rh : i64
        %ax0, %ax1 = func.call @map_axis(%rx, %rxe, %w, %x, %dw) : (i64, i64, i64, i64, i64) -> (i64, i64)
        %ay0, %ay1 = func.call @map_axis(%ry, %rye, %h, %y, %dh) : (i64, i64, i64, i64, i64) -> (i64, i64)
        // Never beyond the placement.
        %xe = arith.addi %x, %dw : i64
        %ye = arith.addi %y, %dh : i64
        %bx0 = arith.maxsi %ax0, %x : i64
        %by0 = arith.maxsi %ay0, %y : i64
        %bx1 = arith.minsi %ax1, %xe : i64
        %by1 = arith.minsi %ay1, %ye : i64
        %bw = arith.subi %bx1, %bx0 : i64
        %bh = arith.subi %by1, %by0 : i64
        llvm.call @scene_damage(%scene, %bx0, %by0, %bw, %bh) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
    }
    return %c1 : i64
  }

  func.func @surf_committed(%s: !llvm.ptr) -> i64 {
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %n = layout.load %s, @surf::@commits : !llvm.ptr -> i64
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return %n : i64
  }

  func.func @surf_latched(%s: !llvm.ptr) -> i64 {
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %n = layout.load %s, @surf::@latched : !llvm.ptr -> i64
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return %n : i64
  }

  func.func @surf_image(%s: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %sh = layout.load %s, @surf::@shown : !llvm.ptr -> i64
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    %has = arith.cmpi sge, %sh, %c0 : i64
    cf.cond_br %has, ^img, ^none
  ^img:
    %im = func.call @img(%s, %sh) : (!llvm.ptr, i64) -> !llvm.ptr
    return %im : !llvm.ptr
  ^none:
    return %z : !llvm.ptr
  }

  func.func @surf_upload(%s: !llvm.ptr, %r: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %sh = layout.load %s, @surf::@shown : !llvm.ptr -> i64
    %has = arith.cmpi sge, %sh, %c0 : i64
    cf.cond_br %has, ^rects, ^idle
  ^idle:
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^rects:
    %maxr = layout.constant @DIRTY_RECTS
    %c32 = arith.constant 32 : i64
    %rb = arith.muli %maxr, %c32 : i64
    %rects = llvm.alloca %rb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %up = layout.addr %s, @surf::@upload[%sh] : !llvm.ptr
    %nt = llvm.call @dirty_tiles(%up) : (!llvm.ptr) -> i64
    %n0 = llvm.call @dirty_rects(%up, %rects, %maxr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %some = arith.cmpi ne, %nt, %c0 : i64
    %n = arith.select %some, %n0, %c0 : i64
    llvm.call @dirty_clear(%up) : (!llvm.ptr) -> ()
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    // The shown buffer and its snapshot are stable: a commit fills only a
    // free buffer.
    %im = func.call @img(%s, %sh) : (!llvm.ptr, i64) -> !llvm.ptr
    %sn = layout.load %s, @surf::@snap[%sh] : !llvm.ptr -> !llvm.ptr
    %e = llvm.call @gpur_render_image(%r, %sn, %im, %rects, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    scf.if %bad {
      %w = layout.load %s, @surf::@width : !llvm.ptr -> i64
      %h = layout.load %s, @surf::@height : !llvm.ptr -> i64
      func.call @lock(%s) : (!llvm.ptr) -> ()
      llvm.call @dirty_add(%up, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @unlock(%s) : (!llvm.ptr) -> ()
    }
    %o = arith.xori %sh, %c1 : i64
    %oi = func.call @img(%s, %o) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @gpur_image_keep(%r, %oi) : (!llvm.ptr, !llvm.ptr) -> ()
    return %e : i64
  }

  func.func @surf_render_cpu(%s: !llvm.ptr, %pool: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %sh = layout.load %s, @surf::@shown : !llvm.ptr -> i64
    %has = arith.cmpi sge, %sh, %c0 : i64
    cf.cond_br %has, ^rects, ^idle
  ^idle:
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^rects:
    %maxr = layout.constant @DIRTY_RECTS
    %c32 = arith.constant 32 : i64
    %rb = arith.muli %maxr, %c32 : i64
    %rects = llvm.alloca %rb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cd = layout.addr %s, @surf::@cpu[%sh] : !llvm.ptr
    %nt = llvm.call @dirty_tiles(%cd) : (!llvm.ptr) -> i64
    %n0 = llvm.call @dirty_rects(%cd, %rects, %maxr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %some = arith.cmpi ne, %nt, %c0 : i64
    %n = arith.select %some, %n0, %c0 : i64
    llvm.call @dirty_clear(%cd) : (!llvm.ptr) -> ()
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    cf.cond_br %some, ^draw, ^done
  ^done:
    return %c0 : i64
  ^draw:
    // The shown buffer and its snapshot are stable (the producer writes
    // only its back ones).
    %sn = layout.load %s, @surf::@snap[%sh] : !llvm.ptr -> !llvm.ptr
    %csz = layout.size @canvas
    %cv = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @canvas_on(%s, %sh, %cv) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %rn = llvm.call @render_frame(%pool, %sn, %cv, %rects, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %rn, %c0 : i64
    scf.if %bad {
      %w = layout.load %s, @surf::@width : !llvm.ptr -> i64
      %h = layout.load %s, @surf::@height : !llvm.ptr -> i64
      func.call @lock(%s) : (!llvm.ptr) -> ()
      llvm.call @dirty_add(%cd, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @unlock(%s) : (!llvm.ptr) -> ()
    }
    %res = arith.select %bad, %rn, %c0 : i64
    return %res : i64
  }

  // Slot k of surf_render_cpu_all: 0 | -errno, 0 for an empty slot.
  func.func private @render_slot(%surfs: !llvm.ptr, %pools: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sp = llvm.getelementptr %surfs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %s = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    %pp = llvm.getelementptr %pools[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %pool = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %s, %z : !llvm.ptr
    %hp = llvm.icmp "ne" %pool, %z : !llvm.ptr
    %go = arith.andi %hs, %hp : i1
    %r = scf.if %go -> (i64) {
      %e = func.call @surf_render_cpu(%s, %pool) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  func.func @surf_render_cpu_all(%surfs: !llvm.ptr, %pools: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cnt = scf.for %k = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %sp = llvm.getelementptr %surfs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %s = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %pp = llvm.getelementptr %pools[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %pool = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %hs = llvm.icmp "ne" %s, %z : !llvm.ptr
      %hp = llvm.icmp "ne" %pool, %z : !llvm.ptr
      %go = arith.andi %hs, %hp : i1
      %one = arith.extui %go : i1 to i64
      %a2 = arith.addi %a, %one : i64
      scf.yield %a2 : i64
    }
    // Per-slot results, then the first error in slot order.
    %res = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    %many = arith.cmpi uge, %cnt, %c2 : i64
    scf.if %many {
      work.parallel_for %c0 to %n grain %c1 {
      ^bb0(%k: i64):
        %e = func.call @render_slot(%surfs, %pools, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %rp = llvm.getelementptr %res[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %e, %rp : i64, !llvm.ptr
        work.parallel_yield
      }
    } else {
      scf.for %k = %c0 to %n step %c1 : i64 {
        %e = func.call @render_slot(%surfs, %pools, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %rp = llvm.getelementptr %res[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %e, %rp : i64, !llvm.ptr
      }
    }
    %r = scf.for %k = %c0 to %n step %c1 iter_args(%f = %c0) -> (i64) : i64 {
      %rp = llvm.getelementptr %res[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %e = llvm.load %rp : !llvm.ptr -> i64
      %first = arith.cmpi eq, %f, %c0 : i64
      %v = arith.select %first, %e, %f : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @surf_detach(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    func.call @lock(%s) : (!llvm.ptr) -> ()
    %sh = layout.load %s, @surf::@shown : !llvm.ptr -> i64
    %p = layout.load %s, @surf::@pending : !llvm.ptr -> i64
    %was = arith.cmpi sge, %sh, %c0 : i64
    %nop = arith.cmpi slt, %p, %c0 : i64
    // The shown content is what a later show latches first, unless a
    // newer commit is pending; then the shown buffer is free.
    %keep = arith.andi %was, %nop : i1
    scf.if %keep {
      layout.store %sh, %s, @surf::@pending : i64, !llvm.ptr
      %dm = layout.addr %s, @surf::@damage : !llvm.ptr
      %w = layout.load %s, @surf::@width : !llvm.ptr -> i64
      %h = layout.load %s, @surf::@height : !llvm.ptr -> i64
      llvm.call @dirty_add(%dm, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    layout.store %m1, %s, @surf::@shown : i64, !llvm.ptr
    func.call @unlock(%s) : (!llvm.ptr) -> ()
    %true = arith.constant true
    %nk = arith.xori %keep, %true : i1
    %freed = arith.andi %was, %nk : i1
    scf.if %freed {
      func.call @wake_free(%s) : (!llvm.ptr) -> ()
    }
    return
  }
}
