// Compositor: the display's single scene, presented on virtio-gpu scanout
// 0 (spec §16.1, §16.5, §17.5), composing layers over a wallpaper.
//
// compositor_start creates two surfaces (host resources) the size of
// scanout 0 (GET_DISPLAY_INFO through gpu_display; 640x480 when scanout 0
// is disabled or reports no size), shows the first on scanout 0, creates a
// render pool whose tile passes run as stealable tile ranges
// (render/frame.mlir), builds the display scene (the background colour
// TH_GROUND and the wallpaper's image command; the layers' command
// blocks follow as layers show),
// starts the present loop as an interactive task and the audio meter
// (render/meter.mlir).  Nothing else is drawn: until a layer shows, a
// frame is the ground (or the wallpaper) and the cursor.  The compositor
// runs until poweroff.  The loop sleeps until a frame is requested, then
// serves a tick of a 60 Hz grid of absolute deadlines t0 + k * 50 ms / 3
// (computed from k, so there is no drift): woken from idle in an interval
// that has presented nothing yet, that interval's own tick at once (a
// lone edit renders without waiting, as mutter's frame clock dispatches
// an idle update immediately); otherwise it waits for the next tick
// after the last one served (a late frame skips to the next future
// tick), so each interval presents at most one frame and continuous
// updates stay on the grid.  It takes the damage and a snapshot of the
// scene under the lock and renders into the back surface (the one not
// on scanout 0).
//
// Double buffering with page flips: the frame is rendered into the back
// surface (on all CPUs, or on the GPU: Renderer below), its host resource
// brought up to date (TRANSFER_TO_HOST_2D of a CPU frame),
// made the scanout (SET_SCANOUT) and shown (fenced RESOURCE_FLUSH of the
// whole surface); then the surfaces swap roles.  The display therefore
// only ever switches between complete frames (§16.5): the resource on
// scanout is never written while shown.  Each surface keeps the region in
// which its pixels are older than the scene (a render/dirty.mlir tile
// bitmap, the "buffer age" of EGL_EXT_buffer_age per tile).  The frame's
// damage D is the scene's damaged tiles.  Partial update with
// copy-forward: when the front surface is current (its stale region is
// empty, as after every successful flip), a frame first copies the back
// surface's stale region S from the front surface (`render.blit` per
// rectangle of S, the rectangles concurrently and each by parallel rows:
// the front holds the previous frame, which is exactly
// what the back lacks there), then renders only the tiles of D and
// transfers S + D; otherwise (the first frames, a failed frame, a display
// rebuild) it renders S + D.  Every region goes as dirty_rects'
// rectangles (at most 16, merged by its cost model): one blit, one
// TRANSFER_TO_HOST_2D each, and render_frame renders exactly their tiles,
// so two far-apart edits cost their own tiles, not their bounding box.
// Either way the back surface is then current and D is added to the other
// surface's stale region.  A copy costs a memory move per pixel where
// re-rendering S would rasterise every command over it.
// Both surfaces start stale over the whole surface.  A failed render or
// present keeps D stale on both surfaces and leaves the front surface
// shown, so the next frame redraws it.  Requests and damage
// arriving before a tick merge into that tick's frame; a tick without
// damage presents nothing; one frame is in flight at a time.
//
// Layers (spec §16.1; the layer trees of Core Animation and Chromium's
// cc, flattened: one level, z-ordered): a layer is a producer surface
// (render/surface.mlir: a task draws into a retained scene of its own and
// commits it) placed at a device-pixel rect at an opacity and z (larger
// nearer; equal z in arrival order), with a decoration style
// (@comp_style: corner radius, MATERIAL_*, SHADOW_*, border width and
// colour role, COMP_STYLE_* flags).  A COMP_STYLE_FILL layer covers the
// display whatever rect it is given: show and animate place it at (0, 0,
// W, H), and a display rebuild places it at the new size under the lock
// before the first frame at that size (no listener round trip), so it is
// never smaller than the display.  The table holds COMP_LAYERS layers; block k of the
// display scene (render/layer.mlir: LAYER_BLOCK commands, appended once
// and then edited in place) draws the k-th shown layer in z order:
// shadow, rounded clip, frost and its top highlight, the surface's image
// (bilinear when drawn at a size other than its buffer: moving or
// scaling a layer never redraws its producer's content), border strips
// and corner pieces.  Edits change only the commands whose values
// changed, so a move damages the old and new bounds and a border colour
// change only the border's strips and corners (docs/DESIGN.md Constant Border
// Rule).  A commit wakes the loop (the surface's notify function), and
// each frame, under the lock before taking the damage, latches every
// block's newest commit (surf_latch: the commit's damage, mapped into
// the display, is the frame's damage there).  With the GPU renderer the
// latched buffers' changes are then drawn from their snapshots into
// their textures by the GPU (surf_upload, outside the lock); a failed
// draw leaves the frame to the CPU renderer, which first draws the
// surfaces' buffers on the CPU (surf_render_cpu_all, concurrently).  A
// hidden layer leaves the table at the next frame and its surface goes
// back to its producer after that frame (surf_detach), as does a surface
// a swap replaced.
// Image layers (the same table, blocks and calls; Core Animation's
// CALayer.contents set to an image, a Wayland subsurface's buffer
// attach): a layer whose content is a scene image (render/scene.mlir:
// ARGB words, or planar Y'CbCr) instead of a producer surface.
// compositor_image_layer_new takes a table entry for it at once (state
// COMP_LAYER_IDLE while not shown) and returns the entry's address as
// its handle, which every layer call accepts in place of a surface.
// compositor_image_layer_set swaps the image: the block's image command
// takes the new one (scene_set_image: the layer's rect is damaged), so a
// video frame costs one command edit and the redraw of its rect; nothing
// is latched or rendered by a producer.  The block draws the image like
// a surface's buffer: scaled to the placement (bilinear on the CPU,
// whose planar images are drawn from their cached conversion; the GPU
// renderer converts and scales planar images in its ycbcr shader,
// render/gpurender.mlir).  A hidden image layer goes back to idle at
// the next frame, keeping its image; an idle one shown again arrives
// anew (above the layers of its z shown before it).
// compositor_image_layer_free hides it and the entry is freed at the
// next frame (at once when idle).  The scene holds its own image
// references, so a frame in flight never loses the image it draws.
//
// Animation (docs/DESIGN.md Motion): compositor_layer_animate moves a layer's
// placement and opacity from its values at the current tick (mid-flight
// ones when it animates already: the new call retargets from there) to
// the target over ms milliseconds with a timing curve
// (render/anim.mlir: cubic Bézier, Chromium's solver).  The start tick is
// the grid tick in which the call falls, and a frame at tick k shows the
// values at k: a pure function of the start tick and k (scheduled tick
// times, never a clock read in between), so the same tick sequence gives
// the same frames.  While any animation runs, every frame asks for the
// next tick, so the loop renders each tick until the last one lands;
// then it sleeps.  A landed animation completes with 1 (with
// COMP_ANIM_HIDE the layer then hides); a superseded one (a new animate,
// or compositor_layer_show) and one whose layer hid complete with 0.
// Completions done(ctx, surf, completed) run once each, in the loop task
// after the frame and outside the lock, superseded ones first.  Reduced
// motion (compositor_reduced_motion) makes every animation a TH_MS_MICRO
// opacity change with the placement taken at once.
//
// Wallpaper and frost (render/frost.mlir): compositor_wallpaper's image
// becomes a display-size opaque image drawn by command 0 (an exact copy;
// scaled to cover and centred over TH_GROUND when its size differs);
// without one the scene's background is TH_GROUND.  The frost image is
// the wallpaper blurred once at quarter resolution and tinted with
// TH_VIBRANCY, display size, drawn by a frosted layer clipped to its
// shape (again an exact copy: no frame blurs).  Both are made eagerly,
// whether or not a frosted layer is shown, and kept until the wallpaper,
// the display size or the colour scheme (theme_listen) changes: then
// the loop's next tick starts one build task of batch class (bg_main),
// one at a time, outside the lock, which installs both when no newer
// change came meanwhile (else the next tick builds again).  The build
// never runs on the loop's interactive task, so no frame waits for it,
// and its parallel loops are batch-class work below interactive and I/O
// tasks (the audio graph's chime and the meter keep their latency while
// a 1920 x 1080 frost is blurred); the old images show until then, and
// reports wait for it (a quiet frame has no build pending).
//
// Scale (compositor_scale, render/displayscale.mlir): the boot argument
// display.scale=N, else derived from scanout 0's EDID and the display
// size, 1..COMP_SCALE_MAX, again at each display rebuild.  Shadows use it
// (offsets in logical pixels); so does the hardware cursor, drawn at it.
//
// Display changes: compositor_start registers the virtio-gpu display
// listener (gpu_display_listen, virtio/gpu.mlir).  It runs in the GPU's
// display task after each display change: it marks a change pending and
// wakes the loop, which then waits for the next tick like a requested
// frame.  At that tick, before the frame, the loop re-reads scanout 0
// (gpu_display); when scanout 0 is enabled with a size other than the
// surfaces', or the surfaces belong to a GPU removed since
// (gpu_surface_live false: virtio/gpu.mlir gpu_remove, then a GPU added
// again), it builds both surfaces, their canvases and stale trackers
// (stale over everything) and both scenes at the new size (the live
// scene's commands and background are copied, ids unchanged, the whole
// surface damaged), takes the scale for the new size, prints
//   compositor: display WxH
// starts the wallpaper and frost again, calls the display listeners
// (compositor_display_listen: fn(ctx, w, h, scale), in the loop task,
// outside the lock, so they can lay the layers out again for this tick)
// and renders the frame, whose flip puts the new back surface on scanout
// 0; the old surfaces are destroyed after that frame.  So the display
// switches from the last complete frame at the old size to a complete
// frame at the new one.  Surfaces of a device that was reset (gpu_reset,
// or the recovery of a timed-out request) are dead like those of a
// removed one; the change first makes the GPU renderer again, its old
// context being gone with the device's state (renderer_rebuild).  When
// building fails the compositor keeps the old size and prints
//   compositor: display WxH failed, error N
// A change to the same size on the same GPU or to a disabled scanout 0
// changes nothing; so does the GPU's removal (gpu_display answers
// -ENODEV): until a GPU comes back the loop keeps rendering into its
// surfaces' memory and every present fails (counted in the statistics),
// and the old surfaces are retired after the rebuild (freed without a
// request, their device being gone).
// The check costs one gpu_display copy per change; the loop never polls.
//
// Reports: compositor_report(tag) prints, after the next frame that shows
// the current scene (a frame presented at that tick, or no damage since
// a successful present) with no animation running, no transient content
// and no fullscreen producer,
//   <tag>: presented WxH sha256 <64 hex>
// where the digest covers the shown frame's pixels row-major without
// stride padding, each pixel as bytes B, G, R, 0 (the X byte cleared):
// exactly what a host screendump's RGB rows hash to after the same
// reordering.  compositor_boot reports "boot".  The frame also holds every
// surface commit made before the report call: the report samples each
// shown surface layer's commit count (render/surface.mlir surf_committed,
// into the entry's @req) and a frame answers reports only when every
// shown surface latched that many (surf_latched, checked at the frame's
// snapshot right after its latches), so a commit published just before
// the report and not latched yet is never missing from the reported
// frame.  Transient content is what an editor shows only
// for a while, the audio meter (render/meter.mlir) while audio plays: it
// brackets it with compositor_transient(+1) before showing and
// compositor_transient(-1) after hiding.  The count is read with the
// frame's snapshot, under the lock, so a reported frame never holds
// transient content and the digest describes the frame that stays on
// screen.  When the count drops to 0 the whole surface is damaged once,
// so a deferred line is printed with the next frame.  A frame answers
// only the reports pending at its snapshot (counted under the same
// lock): a tag added while the frame renders waits for a frame that
// holds the changes made before it.
// Fullscreen (spec §16.5; the direct scanout of Wayland compositors and
// DRM page flipping, where a fullscreen client's buffer is flipped
// without composition): a producer holding the display
// (compositor_fullscreen(1)) puts its frames straight into the back
// surface, the presentation resource the next flip shows, and the loop
// then only flips: no scene snapshot, no copy-forward, no composite
// pass.  Two ways in, both one frame in flight (each waits until the
// previous frame was flipped):
//   - pixels: compositor_fullscreen_begin(w, h) hands out a canvas over
//     the centered w x h rectangle of the back surface's backing (rows
//     the surface's stride apart; the letterbox around it is painted
//     black only when that buffer does not hold it yet, then the whole
//     surface goes to the host once), the producer writes its frame
//     there (the video player's area scaler), compositor_fullscreen_
//     commit hands it back, and at the tick the rectangle goes to the
//     host (TRANSFER_TO_HOST_2D/3D) and is flipped;
//   - image: compositor_fullscreen_image(img, w, h) queues a scene image
//     (ARGB, or planar Y'CbCr) that the tick draws scaled to the centered
//     w x h over black: with the GPU renderer one clear and one image
//     quad straight into the back render target (render/gpurender.mlir
//     gpur_draw_image: pipeline 7 converts and scales planar pictures),
//     else on the CPU into the backing (the same fallback rule as
//     scene frames).
// The scanout resource is never written while shown (the producer and
// the tick write only the back surface, and a begun frame defers a
// display change until its commit; a pixels frame committed into
// surfaces a display change replaced is dropped), presents and failures
// count as for scene frames and @bypassed counts the frames flipped this
// way.  A frame committed with report != 0 prints, once shown,
//   fullscreen: presented WxH sha256 <64 hex>
// (the digest above).  compositor_fullscreen(0) waits for the last
// frame's flip, then marks both surfaces stale and the whole scene
// damaged, so the next tick composes everything again.  The scene keeps
// taking edits and latching surface commits meanwhile.
// Pointer cursor: compositor_start sets the UI display size (ui_display,
// io/ui.mlir; again after a display change), makes the cursor image (a
// 10 s x 10 s black outline under an 8 s x 8 s white square at display
// scale s, its top-left corner the hot spot, on a transparent 64x64
// virtio-gpu cursor resource: gpu_cursor_image; made again when a display
// change changes the scale) and, once running, registers a pointer
// listener.  The cursor is the device's hardware cursor (the cursor
// queue's UPDATE_CURSOR, then MOVE_CURSOR; virtio 1.2 §5.7.6.10), hidden
// until the pointer first moves; it never damages the scene, so pointer
// motion renders no frame.  The listener only marks the pointer changed
// and wakes the loop; at the tick the loop reads the latest position once
// (ui_pointer) and moves the cursor, so pointer motion costs at most one
// cursor command per tick however many samples arrived.  A failed cursor
// command prints
//   compositor: cursor failed, error N
// Renderer (spec §2.3, §16.2, §37.2): when the device renders 3D
// (gpu_has_3d) compositor_start creates the GPU renderer
// (render/gpurender.mlir): with the boot argument render=venus its Venus
// backend (Vulkan with build-time SPIR-V, render/vkrender.mlir; "render:
// gpu renderer venus, ..."), else, or when Venus cannot be set up, the
// virgl one ("render: gpu renderer virgl, ..."); the two surfaces are the
// renderer's (gpur_surface_new: virgl render targets of its context, or
// Venus blob surfaces shown with SET_SCANOUT_BLOB) with guest backings;
// otherwise they are 2D surfaces and the start prints "render: cpu
// renderer".  Each frame the GPU renderer copies the stale region forward
// and draws the damage on the host GPU (dirty-region-aware), and the
// flip only sets the scanout and flushes.  When gpur_render fails the
// CPU renderer draws into the back surface's backing and the flip sends
// it to the host through the renderer (gpur_upload: TRANSFER_TO_HOST_3D,
// or into a Venus surface's mapped buffer); the first such frame prints
//   compositor: gpu frame failed, error N, drawn on the CPU
// (the verify cases with a GPU renderer fail on it; a frame on surfaces
// a device reset dropped is lost instead, until the display change the
// reset reports rebuilds the surfaces and the GPU renderer).  After GPU frames the
// backings are behind the host, so such a CPU frame covers the whole
// surface and copies nothing forward.  A digest of a GPU frame first
// copies the front surface back (gpur_readback).  Surfaces leave the
// renderer (gpur_forget) before they are destroyed.
// Output (spec §16.2, §27.5): scanout 0 of the virtio-gpu, except when
// the device renders no 3D and its 2D commands reach no display
// (gpu_2d_display: virtio-gpu-rutabaga with only the cross-domain
// context).  Then compositor_start opens a Wayland output
// (render/wayland.mlir wlo_open: an xdg toplevel of the host's
// compositor, "wayland: output WxH ..."); the surfaces stay 2D surfaces
// (their pixels the frames), nothing is put on scanout 0, and the flip is
// wlo_present: the rectangles a 2D flip would transfer go to the output,
// which copies them (and what its image lacks) into a host image the host
// released and commits it to the window.  When the output cannot be
// opened (its reason printed) the compositor uses scanout 0.
//
//   compositor_start() -> 0 | -EBUSY (running) | -ENODEV (no GPU) |
//       -ENOMEM | gpu error
//   compositor_boot()  the production image's start (kmain): starts the
//       compositor when a GPU is bound (printing a failure) and reports
//       its first frame as "boot"
//   compositor_surface_size(&w, &h) -> 0 | -ENODEV (not running): the
//       surfaces' size (device pixels)
//   compositor_scale() -> 1..COMP_SCALE_MAX: the display scale (1 when
//       not running)
//   compositor_display_listen(fn, ctx) -> 0 | -ENOSPC (COMP_LISTENERS
//       registered): fn(ctx, w, h, scale) after each display rebuild, from
//       the compositor's task (may be called before the start)
//   compositor_layer_show(surf, x, y, w, h, z, opacity, style) -> 0 |
//       -ENODEV (not running) | -ENOENT (a freed image layer's handle) |
//       -EINVAL (surf null, w or h <= 0, opacity
//       outside 0..255, a style field out of range: radius or border_w <
//       0, material not MATERIAL_*, shadow not SHADOW_*, border_color not
//       a TH_* role, flags other than COMP_STYLE_*) | -ENOSPC (COMP_LAYERS layers, or COMP_DONE
//       completions waiting) | -ENOMEM (a block's paths): adds producer
//       surface surf (render/surface.mlir; the compositor takes a
//       reference) as a layer drawn at (x, y) w x h (device pixels) at z
//       and opacity / 255 with a copy of *style (null: plain), or updates
//       it at once (a running animation is superseded)
//   compositor_layer_hide(surf) -> 0 | -ENODEV | -ENOENT (not shown): the
//       frame after it no longer shows surf; then its buffers go back to
//       the producer and the compositor's reference is dropped
//   compositor_layer_animate(surf, x, y, w, h, opacity, ms, curve, flags,
//       done, ctx) -> 0 | -ENOENT (not shown, not running) | -EINVAL (w
//       or h <= 0, opacity outside 0..255, ms < 0, curve not CURVE_*,
//       flags other than COMP_ANIM_HIDE) | -ENOSPC (COMP_DONE completions
//       waiting) | -ENOMEM: animates (above); done (null: none) runs once
//   compositor_layer_border(surf, role) -> 0 | -ENOENT | -EINVAL (role not
//       a TH_* role): the border's colour only
//   compositor_image_layer_new(img) -> handle | null (img null, not
//       running, or COMP_LAYERS entries taken): an image layer of scene
//       image img (a reference taken), not shown; show / hide / animate /
//       border / state take the handle as their surf, and completions
//       name it
//   compositor_image_layer_set(handle, img) -> 0 | -EINVAL (img null, not
//       an image layer's handle) | -ENOENT (freed) | -ENOMEM (a block's
//       paths): img (a reference taken) replaces the layer's image, the
//       old one's reference is dropped; shown, its rect is damaged and a
//       frame requested.  O(COMP_LAYERS)
//   compositor_image_layer_free(handle)   hides the layer if shown and
//       frees the handle (its entry and image reference go with the next
//       frame, or at once when idle); the handle is invalid afterwards
//   compositor_layer_swap(old, new) -> 0 | -ENOENT (old not shown) |
//       -EINVAL (new null, old, another layer's, or either an image
//       layer's handle): the layer shows new
//       (a reference taken; old goes back after the next frame), keeping
//       placement, z, style and any running animation
//   compositor_layer_state(surf, out[6]) -> 0 | -ENOENT: {x, y, w, h,
//       opacity, animating} as drawn now
//   compositor_reduced_motion(on)   animations become opacity changes
//   compositor_wallpaper(img) -> 0 | -ENODEV | -EINVAL (not an ARGB scene
//       image): img (a reference taken; null: none) becomes the wallpaper
//   compositor_report(tag) -> 0 | -ENODEV | -ENOSPC (COMP_REPORTS other
//       tags pending): tag (a NUL-terminated string that stays valid) is
//       reported after the next qualifying frame (Reports, above)
//   compositor_ycbcr_gpu() -> i1: the compositor runs with the GPU
//       renderer, so decoders hand it planar images (media/view.mlir,
//       media/player.mlir, desktop/viewer.mlir) instead of converting on
//       the CPU
//   compositor_fullscreen(on) -> 0 | -ENODEV | -EBUSY (on: held already) |
//       -EINVAL (off: not held): takes or gives back the display
//       (fullscreen, above)
//   compositor_fullscreen_begin(w, h) -> canvas | null (not held, w or h
//       <= 0): waits for the previous frame's flip, then the back
//       surface's centered w x h rectangle (clipped to the surface)
//   compositor_fullscreen_commit(report) -> 0 | -ENODEV | -EINVAL (not
//       begun): the begun frame goes to scanout at the next tick
//   compositor_fullscreen_image(img, w, h, report) -> 0 | -ENODEV |
//       -EINVAL (not held, w or h <= 0): waits for the previous frame's
//       flip, then queues img (a reference is taken) for the next tick
//   compositor_transient(delta) -> 0 | -ENODEV: adds delta to the count of
//       transient overlays shown (Reports, above)
//       Edits damage the old and new bounds and request a frame; they may
//       come from any task.
//   compositor_stats(out[6]) -> 0 | -ENODEV: {presents, smallest and
//       largest interval (ns) between the 60 Hz ticks of back-to-back
//       presents (the loop did not go idle between them: the pacing of
//       continuous updates, not the pauses between them; a frame that
//       overran its interval moves its successor to a later tick, so a
//       host stall shows as a larger interval), failed presents
//       or renders, last status, fullscreen frames presented without
//       composition}, since the start
//   compositor_renderer(out[7]) -> 1 GPU (out: gpur_stats {frames, draw
//       calls, tracked resources, blob vertices, context, the last frame
//       build's count and fill pass ns}) | 0 CPU | -ENODEV (not running)
//   compositor_cursor(out[2]) -> 1 shown at {x, y} | 0 not shown yet |
//       -ENODEV (not running): the hardware cursor's position
// The boot argument display.subpixel=rgb|bgr switches text to subpixel
// masks (render/glyphrun.mlir).
// Costs: a layer edit O(COMP_LAYERS) under the lock (the z sort and the
// blocks' in-place edits, each skipped when unchanged); an animating
// frame evaluates each running animation once (render/anim.mlir, O(1))
// and redraws the damaged tiles of the moved blocks; no content of a
// producer is redrawn for it.  The frost costs O(display pixels) once per
// wallpaper, display size or scheme (render/frost.mlir).
// State: @compositor in guest/layout/render.mlir, one instance.  The lock
// guards the live scene (pointer and contents), the layer table, the size
// and the statistics; the surfaces, canvases, stale trackers, the render
// scene and the per-frame lists belong to the present loop.
module {
  llvm.mlir.global internal @comp() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global external @cpu_count() : i64
  // Cursor: its resource, whether it is shown and where (x, y); pointer
  // moved
  // since the last tick.
  llvm.mlir.global internal @cursor_res(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cursor_px() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @cursor_pos(dense<-1> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @msg_cursor("compositor: cursor failed, error \00")
  llvm.mlir.global internal constant @msg_gpu_fail("compositor: gpu frame failed, error \00")
  llvm.mlir.global internal constant @msg_on_cpu(", drawn on the CPU\0A\00")
  llvm.mlir.global internal @pointer_req(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_meter("compositor: audio meter failed, error \00")
  llvm.mlir.global internal constant @msg_x("x\00")
  llvm.mlir.global internal constant @msg_sha(" sha256 \00")
  llvm.mlir.global internal constant @msg_nl("\0A\00")
  llvm.mlir.global internal constant @msg_boot_fail("compositor: start failed, error \00")
  llvm.mlir.global internal constant @msg_cleanup("compositor: surface cleanup failed, error \00")
  llvm.mlir.global internal constant @msg_display("compositor: display \00")
  llvm.mlir.global internal constant @msg_display_fail(" failed, error \00")
  llvm.mlir.global internal constant @msg_cpu("render: cpu renderer\0A\00")
  llvm.mlir.global internal constant @k_render("render")
  llvm.mlir.global internal constant @v_venus("venus")
  llvm.mlir.global internal constant @hexd("0123456789abcdef")
  llvm.mlir.global internal constant @k_subpixel("display.subpixel")
  llvm.mlir.global internal constant @k_scale("display.scale")
  llvm.mlir.global internal constant @tag_boot("boot\00")
  llvm.mlir.global internal constant @tag_fullscreen("fullscreen\00")
  llvm.mlir.global internal constant @msg_presented(": presented \00")
  llvm.mlir.global internal constant @msg_report_fail("compositor: report failed, error \00")
  llvm.mlir.global internal constant @msg_layer_fail("compositor: layer failed, error \00")
  llvm.mlir.global internal constant @msg_wall_fail("compositor: wallpaper failed, error \00")
  llvm.mlir.global internal constant @msg_theme_fail("compositor: theme listener failed, error \00")
  // Display listeners {count, fn[COMP_LISTENERS], ctx[COMP_LISTENERS]}
  // (registered under @comp_listen_lock, read by the loop), reduced
  // motion (compositor_reduced_motion), whether the scheme listener is
  // registered, the cursor image's scale.
  llvm.mlir.global internal @comp_listeners(dense<0> : tensor<17xi64>) {alignment = 8 : i64} : !llvm.array<17 x i64>
  llvm.mlir.global internal @comp_listen_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @comp_reduced(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @comp_theme_on(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cursor_scale(0 : i64) {alignment = 8 : i64} : i64

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @sha256_init(!llvm.ptr)
  llvm.func @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @sha256_final(!llvm.ptr, !llvm.ptr)
  llvm.func @gpu_available() -> i1
  llvm.func @gpu_features() -> i64
  llvm.func @gpu_display(i64, !llvm.ptr) -> i64
  llvm.func @gpu_display_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @gpu_surface_create(i64, i64, !llvm.ptr) -> i64
  llvm.func @gpu_surface_width(!llvm.ptr) -> i64
  llvm.func @gpu_surface_height(!llvm.ptr) -> i64
  llvm.func @gpur_new(i64) -> !llvm.ptr
  llvm.func @gpur_stats(!llvm.ptr, !llvm.ptr)
  llvm.func @gpu_cursor_image(!llvm.ptr) -> i64
  llvm.func @gpu_resource_unref(i64) -> i64
  llvm.func @gpu_cursor_update(i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @gpu_cursor_move(i64, i64, i64) -> i64
  llvm.func @gpur_free(!llvm.ptr)
  llvm.func @gpur_surface_new(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @gpur_upload(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @gpur_draw_image(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_image_retain(!llvm.ptr)
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @canvas_fill_rect(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @canvas_draw_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @gpur_render(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @gpur_readback(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @gpur_forget(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @gpu_surface_scanout(!llvm.ptr, i64) -> i64
  llvm.func @gpu_2d_display() -> i1
  llvm.func @wlo_open(i64, i64) -> !llvm.ptr
  llvm.func @wlo_close(!llvm.ptr)
  llvm.func @wlo_present(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @gpu_surface_destroy(!llvm.ptr) -> i64
  llvm.func @gpu_surface_live(!llvm.ptr) -> i1
  llvm.func @gpu_surface_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @gpu_surface_stride(!llvm.ptr) -> i64
  llvm.func @gpu_surface_id(!llvm.ptr) -> i64
  llvm.func @gpu_transfer_to_host_2d(i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @gpu_fence_next() -> i64
  llvm.func @gpu_status(i64, i64) -> i64
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_add(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @dirty_merge(!llvm.ptr, !llvm.ptr)
  llvm.func @dirty_clear(!llvm.ptr)
  llvm.func @dirty_tiles(!llvm.ptr) -> i64
  llvm.func @dirty_rects(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @boot_arg(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  func.func private @glyph_subpixel_set(i64)
  llvm.func @scene_set_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_image(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @scene_set_image(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scene_image_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @meter_start() -> i64
  llvm.func @surf_retain(!llvm.ptr)
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @surf_notify(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @surf_latch(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @surf_upload(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @surf_render_cpu_all(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @surf_image(!llvm.ptr) -> !llvm.ptr
  llvm.func @surf_committed(!llvm.ptr) -> i64
  llvm.func @surf_latched(!llvm.ptr) -> i64
  llvm.func @surf_detach(!llvm.ptr)
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_damage(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @scene_copy(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @render_frame(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @render_pool_new() -> !llvm.ptr
  llvm.func @render_pool_free(!llvm.ptr)
  llvm.func @ui_display(i64, i64)
  llvm.func @ui_pointer(!llvm.ptr) -> i64
  llvm.func @ui_pointer_listen(!llvm.ptr, !llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @scene_set_background(!llvm.ptr, i64)
  llvm.func @layer_block_add(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @layer_block_set(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @anim_at(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @anim_start(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @anim_curve_ok(i64) -> i1
  llvm.func @frost_wall(!llvm.ptr, i64, i64, i64) -> !llvm.ptr
  llvm.func @frost_make(!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @display_scale(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @display_scale_arg(!llvm.ptr, i64) -> i64
  llvm.func @gpu_edid() -> !llvm.ptr
  llvm.func @gpu_edid_size() -> i64
  func.func private @theme_color(i64) -> i64
  func.func private @theme_listen(!llvm.ptr, !llvm.ptr) -> i64

  func.func private @state() -> !llvm.ptr {
    %g = llvm.mlir.addressof @comp : !llvm.ptr
    %s = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func private @lock(%st: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %l = layout.addr %st, @compositor::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }

  func.func private @unlock(%st: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %l = layout.addr %st, @compositor::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }

  //===-- buffers ---------------------------------------------------------===//

  func.func private @surface_of(%st: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %s = layout.load %st, @compositor::@surfaces[%i] : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func private @canvas_of(%st: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c = layout.addr %st, @compositor::@canvases[%i] : !llvm.ptr
    return %c : !llvm.ptr
  }

  func.func private @stale_of(%st: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %d = layout.addr %st, @compositor::@stale[%i] : !llvm.ptr
    return %d : !llvm.ptr
  }

  // Index of the surface on scanout 0.
  func.func private @front(%st: !llvm.ptr) -> i64 {
    %f = layout.load %st, @compositor::@front atomic acquire : !llvm.ptr -> i64
    return %f : i64
  }

  // The {x, y, w, h} words at p.
  func.func private @rect(%p: !llvm.ptr) -> (i64, i64, i64, i64) {
    %x = llvm.load %p : !llvm.ptr -> i64
    %yp = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %wp = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %hp = llvm.getelementptr %p[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %y = llvm.load %yp : !llvm.ptr -> i64
    %w = llvm.load %wp : !llvm.ptr -> i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    return %x, %y, %w, %h : i64, i64, i64, i64
  }

  // Shows surface b, whose pixels are current: its n rectangles at rects
  // ({x, y, w, h} each) to the host resource, the resource onto scanout
  // 0, then a fenced flush of the whole surface; on a Wayland output the
  // surface and its rectangles go to the output (wlo_present: copied into
  // a released host image, committed to the window).  Returns 0 or the
  // first error, and whether the display now shows surface b.
  func.func private @flip(%st: !llvm.ptr, %b: i64, %rects: !llvm.ptr, %n0: i64, %ongpu: i1) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %ok_nodata = arith.constant 4352 : i64
    %surf = func.call @surface_of(%st, %b) : (!llvm.ptr, i64) -> !llvm.ptr
    %wlo = layout.load %st, @compositor::@wlo : !llvm.ptr -> !llvm.ptr
    %nullw = llvm.mlir.zero : !llvm.ptr
    %onwl = llvm.icmp "ne" %wlo, %nullw : !llvm.ptr
    cf.cond_br %onwl, ^wayland, ^virtio
  ^wayland:
    %rw = llvm.call @wlo_present(%wlo, %surf, %rects, %n0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %wshown = arith.cmpi eq, %rw, %c0 : i64
    return %rw, %wshown : i64, i1
  ^virtio:
    %id = llvm.call @gpu_surface_id(%surf) : (!llvm.ptr) -> i64
    %stride = llvm.call @gpu_surface_stride(%surf) : (!llvm.ptr) -> i64
    // A GPU frame is on the host already; a CPU frame's rectangles go up
    // (through the GPU renderer for its surfaces: gpur_upload).
    %n = arith.select %ongpu, %c0, %n0 : i64
    %gr = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
    %nullp = llvm.mlir.zero : !llvm.ptr
    %is3d = llvm.icmp "ne" %gr, %nullp : !llvm.ptr
    %r = scf.for %k = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %fine = arith.cmpi eq, %e, %c0 : i64
      %e1 = scf.if %fine -> (i64) {
        %o = arith.muli %k, %c4 : i64
        %p = llvm.getelementptr %rects[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x, %y, %w, %h = func.call @rect(%p) : (!llvm.ptr) -> (i64, i64, i64, i64)
        %ro = arith.muli %y, %stride : i64
        %co = arith.muli %x, %c4 : i64
        %off = arith.addi %ro, %co : i64
        %rt = scf.if %is3d -> (i64) {
          %t3 = llvm.call @gpur_upload(%gr, %surf, %x, %y, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
          scf.yield %t3 : i64
        } else {
          %t2 = llvm.call @gpu_transfer_to_host_2d(%id, %x, %y, %w, %h, %off, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> i64
          %r2 = llvm.call @gpu_status(%t2, %ok_nodata) : (i64, i64) -> i64
          scf.yield %r2 : i64
        }
        scf.yield %rt : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %e1 : i64
    }
    %false = arith.constant false
    %true = arith.constant true
    %tok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %tok, ^present, ^out(%r, %false : i64, i1)
  ^present:
    %sw = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %sh = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    %fence = llvm.call @gpu_fence_next() : () -> i64
    %rf, %shown = render.present %surf size %sw x %sh fence %fence
    cf.br ^out(%rf, %shown : i64, i1)
  ^out(%e: i64, %on: i1):
    return %e, %on : i64, i1
  }

  //===-- frame digest ----------------------------------------------------===//

  // SHA-256 of the w x h pixels at px (stride bytes per row) as B, G, R, 0.
    func.func private @frame_digest(%px: !llvm.ptr, %w: i64, %h: i64, %stride: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %rgb = arith.constant 16777215 : i32
    %bytes = arith.muli %w, %c4 : i64
    %row = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %nr_z = llvm.mlir.zero : !llvm.ptr
    %nr = llvm.icmp "eq" %row, %nr_z : !llvm.ptr
    cf.cond_br %nr, ^nomem, ^hash
  ^hash:
    %ctx = llvm.alloca %c1 x !llvm.array<112 x i8> : (i64) -> !llvm.ptr
    llvm.call @sha256_init(%ctx) : (!llvm.ptr) -> ()
    scf.for %y = %c0 to %h step %c1 : i64 {
      %o = arith.muli %y, %stride : i64
      %src = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cp = llvm.call @memcpy(%row, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.for %x = %c0 to %w step %c1 : i64 {
        %p = llvm.getelementptr %row[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = llvm.load %p : !llvm.ptr -> i32
        %m = arith.andi %v, %rgb : i32
        llvm.store %m, %p : i32, !llvm.ptr
      }
      llvm.call @sha256_update(%ctx, %row, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    llvm.call @sha256_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @free(%row) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^nomem:
    return %enomem : i64
  }

  // The front surface's current pixels as 64 hex digits and a NUL at hex
  // (a GPU frame read back first): 0, or the read-back or allocation
  // error.
  func.func private @digest_hex(%st: !llvm.ptr, %hex: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %w = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %h = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    %fi = func.call @front(%st) : (!llvm.ptr) -> i64
    %cv = func.call @canvas_of(%st, %fi) : (!llvm.ptr, i64) -> !llvm.ptr
    %px = layout.load %cv, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
    // A GPU frame's pixels are on the host: copied back for the digest.
    %glast = layout.load %st, @compositor::@gpu_last : !llvm.ptr -> i64
    %ong = arith.cmpi ne, %glast, %c0 : i64
    %rb = scf.if %ong -> (i64) {
      %gr = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
      %fs = func.call @surface_of(%st, %fi) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.call @gpur_readback(%gr, %fs) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %stride = layout.load %cv, @canvas::@stride : !llvm.ptr -> i64
    %dg = llvm.alloca %c1 x !llvm.array<32 x i8> : (i64) -> !llvm.ptr
    %r0 = func.call @frame_digest(%px, %w, %h, %stride, %dg) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %rbok = arith.cmpi eq, %rb, %c0 : i64
    %r = arith.select %rbok, %r0, %rb : i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %digits = llvm.mlir.addressof @hexd : !llvm.ptr
      scf.for %i = %c0 to %c32 step %c1 : i64 {
        %bp = llvm.getelementptr %dg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %bp : !llvm.ptr -> i8
        %b = arith.extui %b8 : i8 to i64
        %hi = arith.shrui %b, %c4 : i64
        %lo = arith.andi %b, %c15 : i64
        %hp = llvm.getelementptr %digits[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lp = llvm.getelementptr %digits[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %hc = llvm.load %hp : !llvm.ptr -> i8
        %lc = llvm.load %lp : !llvm.ptr -> i8
        %o = arith.muli %i, %c2 : i64
        %o1 = arith.addi %o, %c1 : i64
        %d0 = llvm.getelementptr %hex[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d1 = llvm.getelementptr %hex[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %hc, %d0 : i8, !llvm.ptr
        llvm.store %lc, %d1 : i8, !llvm.ptr
      }
      %nlp = llvm.getelementptr %hex[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %z8 = arith.constant 0 : i8
      llvm.store %z8, %nlp : i8, !llvm.ptr
    }
    return %r : i64
  }

  // "<tag>: presented WxH sha256 <hex>".
  func.func private @print_report(%st: !llvm.ptr, %tag: !llvm.ptr, %hex: !llvm.ptr) {
    %w = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %h = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    llvm.call @puts(%tag) : (!llvm.ptr) -> ()
    %mp = llvm.mlir.addressof @msg_presented : !llvm.ptr
    llvm.call @puts(%mp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%w) : (i64) -> ()
    %mx = llvm.mlir.addressof @msg_x : !llvm.ptr
    llvm.call @puts(%mx) : (!llvm.ptr) -> ()
    llvm.call @putu64(%h) : (i64) -> ()
    %ms = llvm.mlir.addressof @msg_sha : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @puts(%hex) : (!llvm.ptr) -> ()
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // The report of the front surface's current pixels under tag; a failed
  // digest prints "compositor: report failed, error N".
  func.func private @report_frame(%st: !llvm.ptr, %tag: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hex = llvm.alloca %c1 x !llvm.array<65 x i8> : (i64) -> !llvm.ptr
    %r = func.call @digest_hex(%st, %hex) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      func.call @print_report(%st, %tag, %hex) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @print_error(%r) : (i64) -> ()
    }
    return
  }

  // "compositor: report failed, error N".
  func.func private @print_error(%e: i64) {
    %c0 = arith.constant 0 : i64
    %m = llvm.mlir.addressof @msg_report_fail : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %e : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // Message m followed by error -e and a newline.
  func.func private @print_failed(%m: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %e : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // After a frame (the loop): the pending report tags are printed with
  // one digest of the front surface when the display shows a current
  // frame without transient content or a running animation (`quiet`
  // from the frame's snapshot, `current`: this frame was shown, or no
  // damage came and the last present succeeded).  Tags added meanwhile
  // stay pending.
  func.func private @reports(%st: !llvm.ptr, %quiet: i1, %current: i1, %nsnap: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = layout.constant @COMP_REPORTS
    %tags = llvm.alloca %max x !llvm.ptr : (i64) -> !llvm.ptr
    %go = arith.andi %quiet, %current : i1
    %n = scf.if %go -> (i64) {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      // The first nsnap tags (queued before the frame's snapshot; only
      // this loop removes tags, so they are still the first); later ones
      // move down for a later frame.
      %all = layout.load %st, @compositor::@nreports : !llvm.ptr -> i64
      %k = arith.minui %nsnap, %all : i64
      scf.for %i = %c0 to %k step %c1 : i64 {
        %t = layout.load %st, @compositor::@reports[%i] : !llvm.ptr -> !llvm.ptr
        %o = llvm.getelementptr %tags[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %o : !llvm.ptr, !llvm.ptr
      }
      scf.for %i = %k to %all step %c1 : i64 {
        %t = layout.load %st, @compositor::@reports[%i] : !llvm.ptr -> !llvm.ptr
        %j = arith.subi %i, %k : i64
        layout.store %t, %st, @compositor::@reports[%j] : !llvm.ptr, !llvm.ptr
      }
      %left = arith.subi %all, %k : i64
      layout.store %left, %st, @compositor::@nreports : i64, !llvm.ptr
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.yield %k : i64
    } else {
      scf.yield %c0 : i64
    }
    %some = arith.cmpi sgt, %n, %c0 : i64
    scf.if %some {
      %hex = llvm.alloca %c1 x !llvm.array<65 x i8> : (i64) -> !llvm.ptr
      %r = func.call @digest_hex(%st, %hex) : (!llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      scf.if %ok {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %o = llvm.getelementptr %tags[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %t = llvm.load %o : !llvm.ptr -> !llvm.ptr
          func.call @print_report(%st, %t, %hex) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        }
      } else {
        func.call @print_error(%r) : (i64) -> ()
      }
    }
    return
  }

  // Under the lock, at a report: every shown surface layer's commits so
  // far become what a frame answering a report must have latched (@req
  // only grows, so a later report may hold an earlier one back until its
  // commits are latched too, never the other way round).
  func.func private @report_sample(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @COMP_LAYERS
    %shownst = layout.constant @COMP_LAYER_SHOWN
    %ksurf = layout.constant @COMP_KIND_SURFACE
    scf.for %i = %c0 to %n step %c1 : i64 {
      %e = func.call @entry(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %state = layout.load %e, @comp_layer::@state : !llvm.ptr -> i64
      %kd = layout.load %e, @comp_layer::@kind : !llvm.ptr -> i64
      %on = arith.cmpi eq, %state, %shownst : i64
      %sk = arith.cmpi eq, %kd, %ksurf : i64
      %go = arith.andi %on, %sk : i1
      scf.if %go {
        %sf = layout.load %e, @comp_layer::@surf : !llvm.ptr -> !llvm.ptr
        %c = llvm.call @surf_committed(%sf) : (!llvm.ptr) -> i64
        %r = layout.load %e, @comp_layer::@req : !llvm.ptr -> i64
        %m = arith.maxsi %r, %c : i64
        layout.store %m, %e, @comp_layer::@req : i64, !llvm.ptr
      }
    }
    return
  }

  // Under the lock, at a frame after the latches: whether every shown
  // surface layer latched the commits the pending reports wait for.
  func.func private @reports_latched(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %n = layout.constant @COMP_LAYERS
    %shownst = layout.constant @COMP_LAYER_SHOWN
    %ksurf = layout.constant @COMP_KIND_SURFACE
    %ok = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %e = func.call @entry(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %state = layout.load %e, @comp_layer::@state : !llvm.ptr -> i64
      %kd = layout.load %e, @comp_layer::@kind : !llvm.ptr -> i64
      %on = arith.cmpi eq, %state, %shownst : i64
      %sk = arith.cmpi eq, %kd, %ksurf : i64
      %go = arith.andi %on, %sk : i1
      %fine = scf.if %go -> (i1) {
        %sf = layout.load %e, @comp_layer::@surf : !llvm.ptr -> !llvm.ptr
        %l = llvm.call @surf_latched(%sf) : (!llvm.ptr) -> i64
        %r = layout.load %e, @comp_layer::@req : !llvm.ptr -> i64
        %x = arith.cmpi sge, %l, %r : i64
        scf.yield %x : i1
      } else {
        scf.yield %true : i1
      }
      %a = arith.andi %acc, %fine : i1
      scf.yield %a : i1
    }
    return %ok : i1
  }

  // Under the lock: tag (a NUL-terminated string that stays valid) is
  // reported after the next quiet frame that latched every surface commit
  // made before this call; 0, or -ENOSPC when COMP_REPORTS other tags are
  // pending.
  func.func private @report_add(%st: !llvm.ptr, %tag: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %max = layout.constant @COMP_REPORTS
    %n = layout.load %st, @compositor::@nreports : !llvm.ptr -> i64
    %false = arith.constant false
    %dup = scf.for %i = %c0 to %n step %c1 iter_args(%d = %false) -> (i1) : i64 {
      %t = layout.load %st, @compositor::@reports[%i] : !llvm.ptr -> !llvm.ptr
      %same = llvm.icmp "eq" %t, %tag : !llvm.ptr
      %d1 = arith.ori %d, %same : i1
      scf.yield %d1 : i1
    }
    %full = arith.cmpi sge, %n, %max : i64
    %r = scf.if %dup -> (i64) {
      scf.yield %c0 : i64
    } else {
      %rr = scf.if %full -> (i64) {
        scf.yield %enospc : i64
      } else {
        func.call @report_sample(%st) : (!llvm.ptr) -> ()
        layout.store %tag, %st, @compositor::@reports[%n] : !llvm.ptr, !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %st, @compositor::@nreports : i64, !llvm.ptr
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @compositor_report(%tag: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^add
  ^add:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %r = func.call @report_add(%st, %tag) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    func.call @request(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%e: i64):
    return %e : i64
  }


  //===-- present loop ----------------------------------------------------===//

  // The deadline of the 60 Hz grid tick the present loop is serving:
  // t0 + k * 50 ms / 3.  Presents are timed by it, not by their
  // submission: a frame's render time varies with the host (a GPU frame
  // waits for the host's fence), so a late frame and its on-time
  // successor can be submitted less than an interval apart although each
  // tick presents at most one frame, which is what the pacing
  // guarantees.  The device's completion is not the scanout time either
  // (§16.5).
  func.func private @tick_time(%st: !llvm.ptr) -> i64 {
    %c3 = arith.constant 3 : i64
    %p3 = arith.constant 50000000 : i64
    %t0 = layout.load %st, @compositor::@t0 : !llvm.ptr -> i64
    %k = layout.load %st, @compositor::@tick : !llvm.ptr -> i64
    %np = arith.muli %k, %p3 : i64
    %off = arith.divui %np, %c3 : i64
    %d = arith.addi %t0, %off : i64
    return %d : i64
  }

  func.func private @tick_fire(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c22 = arith.constant 22 : i64
    %w = layout.addr %st, @compositor::@tick_wait : !llvm.ptr
    work.wake %w, %c0
    return
  }

  // One frame: under the lock the animations evaluated at the tick, the
  // surfaces latched, the completions and surfaces to give back taken,
  // damage D and snapshot; bring the back surface up to date over its
  // stale region S (copied forward from the front surface when that is
  // current, else rendered with D), render D, flip with S + D
  // transferred, each as merged rectangles (header); then the surfaces go
  // back, the pending reports print when the frame qualifies, the
  // completions run, and a running animation asks for the next tick.
  // `paced`: the loop went straight from the previous frame to this one
  // (its interval counts in the statistics).
  func.func private @frame(%st: !llvm.ptr, %paced: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %true0 = arith.constant true
    // At most @DIRTY_RECTS rectangles per region.
    %maxr = layout.constant @DIRTY_RECTS
    %live = layout.load %st, @compositor::@live : !llvm.ptr -> !llvm.ptr
    %rs = layout.load %st, @compositor::@render : !llvm.ptr -> !llvm.ptr
    %sw0 = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %sh0 = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    %dmg_sz = layout.size @dirty
    %dmg = llvm.alloca %dmg_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c32b = arith.constant 32 : i64
    %srects_n = layout.constant @DIRTY_RECTS
    %srects_b = arith.muli %srects_n, %c32b : i64
    %srects = llvm.alloca %srects_b x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %urects_n = layout.constant @DIRTY_RECTS
    %urects_b = arith.muli %urects_n, %c32b : i64
    %urects = llvm.alloca %urects_b x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %drects_n = layout.constant @DIRTY_RECTS
    %drects_b = arith.muli %drects_n, %c32b : i64
    %drects = llvm.alloca %drects_b x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @dirty_init(%dmg, %sw0, %sh0) : (!llvm.ptr, i64, i64) -> ()
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %req = layout.addr %st, @compositor::@frame_req : !llvm.ptr
    llvm.store %c0, %req atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    // Animations at this tick (landed ones complete), then the layers'
    // surfaces latch their newest commits (their damage marked in the
    // scene), noted per block for the uploads; hidden and swapped-out
    // surfaces and the completions are taken for after the frame.
    %running = func.call @animate_tick(%st) : (!llvm.ptr) -> i64
    %nslots = layout.constant @COMP_LAYERS
    %slotsurfs = llvm.alloca %nslots x !llvm.ptr : (i64) -> !llvm.ptr
    func.call @latch_surfaces(%st, %live, %slotsurfs) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %ngone, %ndone = func.call @collect(%st) : (!llvm.ptr) -> (i64, i64)
    // Fullscreen: no composition (the scene keeps its damage for later);
    // the pending producer frame, if any, goes straight to the back
    // surface.
    %fsw = layout.load %st, @compositor::@fs : !llvm.ptr -> i64
    %fsm = arith.cmpi ne, %fsw, %c0 : i64
    %exitw = layout.load %st, @compositor::@fs_exit : !llvm.ptr -> i64
    layout.store %c0, %st, @compositor::@fs_exit : i64, !llvm.ptr
    %fk = layout.load %st, @compositor::@fs_pending : !llvm.ptr -> i64
    %fimg = layout.load %st, @compositor::@fs_img : !llvm.ptr -> !llvm.ptr
    %frx = layout.load %st, @compositor::@fs_rect[%c0] : !llvm.ptr -> i64
    %fry = layout.load %st, @compositor::@fs_rect[%c1] : !llvm.ptr -> i64
    %c2f = arith.constant 2 : i64
    %c3f = arith.constant 3 : i64
    %frw = layout.load %st, @compositor::@fs_rect[%c2f] : !llvm.ptr -> i64
    %frh = layout.load %st, @compositor::@fs_rect[%c3f] : !llvm.ptr -> i64
    %fwhole = layout.load %st, @compositor::@fs_whole : !llvm.ptr -> i64
    %freport = layout.load %st, @compositor::@fs_report : !llvm.ptr -> i64
    %has = scf.if %fsm -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = llvm.call @scene_take_damage(%live, %dmg) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %dmgd = arith.cmpi ne, %has, %c0 : i64
    %cr = scf.if %dmgd -> (i64) {
      %r = llvm.call @scene_copy(%rs, %live) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    %transient = layout.load %st, @compositor::@transient : !llvm.ptr -> i64
    %notr = arith.cmpi eq, %transient, %c0 : i64
    %still = arith.cmpi eq, %running, %c0 : i64
    %quiet0 = arith.andi %notr, %still : i1
    %nfs = arith.xori %fsm, %true0 : i1
    %bgen = layout.load %st, @compositor::@bg_gen : !llvm.ptr -> i64
    %bbuilt = layout.load %st, @compositor::@bg_built : !llvm.ptr -> i64
    %bgdone = arith.cmpi eq, %bgen, %bbuilt : i64
    %quiet1 = arith.andi %quiet0, %nfs : i1
    %quiet = arith.andi %quiet1, %bgdone : i1
    // Reports wait until the commits made before them are latched.
    %nrep0 = layout.load %st, @compositor::@nreports : !llvm.ptr -> i64
    %latched = func.call @reports_latched(%st) : (!llvm.ptr) -> i1
    %nrep = arith.select %latched, %nrep0, %c0 : i64
    %presents0 = layout.load %st, @compositor::@presents : !llvm.ptr -> i64
    %status0 = layout.load %st, @compositor::@last_status : !llvm.ptr -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    // Back from fullscreen: both surfaces hold producer frames.
    %exit = arith.cmpi ne, %exitw, %c0 : i64
    scf.if %exit {
      scf.for %i = %c0 to %c2f step %c1 : i64 {
        %d = func.call @stale_of(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @dirty_add(%d, %c0, %c0, %sw0, %sh0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
    }
    %fpend = arith.cmpi ne, %fk, %c0 : i64
    %fsgo = arith.andi %fsm, %fpend : i1
    scf.if %fsgo {
      func.call @fs_frame(%st, %fk, %fimg, %frx, %fry, %frw, %frh, %fwhole, %freport) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    }
    %fresh = scf.if %dmgd -> (i1) {
      %fi = func.call @front(%st) : (!llvm.ptr) -> i64
      %bi = arith.xori %fi, %c1 : i64
      %bstale = func.call @stale_of(%st, %bi) : (!llvm.ptr, i64) -> !llvm.ptr
      %fstale = func.call @stale_of(%st, %fi) : (!llvm.ptr, i64) -> !llvm.ptr
      %cv = func.call @canvas_of(%st, %bi) : (!llvm.ptr, i64) -> !llvm.ptr
      %fcv = func.call @canvas_of(%st, %fi) : (!llvm.ptr, i64) -> !llvm.ptr
      %fst = llvm.call @dirty_tiles(%fstale) : (!llvm.ptr) -> i64
      %fcur = arith.cmpi eq, %fst, %c0 : i64
      // S, then the back surface's stale region becomes U = S + D (the
      // transferred region).
      %ns = llvm.call @dirty_rects(%bstale, %srects, %maxr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @dirty_merge(%bstale, %dmg) : (!llvm.ptr, !llvm.ptr) -> ()
      %nu = llvm.call @dirty_rects(%bstale, %urects, %maxr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %nd = llvm.call @dirty_rects(%dmg, %drects, %maxr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %pool = layout.load %st, @compositor::@pool : !llvm.ptr -> !llvm.ptr
      %copied = arith.cmpi eq, %cr, %c0 : i64
      // GPU or CPU: the GPU renderer draws the frame when there is one;
      // otherwise, or when it fails, the CPU renderer does, into the
      // surface's backing.
      %gr = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
      %nullp = llvm.mlir.zero : !llvm.ptr
      %hasg = llvm.icmp "ne" %gr, %nullp : !llvm.ptr
      %tryg0 = arith.andi %hasg, %copied : i1
      // The shown surface buffers' changes go to their textures first; a
      // failed copy leaves the frame to the CPU renderer.
      %upok = scf.if %tryg0 -> (i1) {
        %u = func.call @upload_surfaces(%gr, %slotsurfs) : (!llvm.ptr, !llvm.ptr) -> i1
        scf.yield %u : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %tryg = arith.andi %tryg0, %upok : i1
      %bsurf = func.call @surface_of(%st, %bi) : (!llvm.ptr, i64) -> !llvm.ptr
      %fsurf0 = func.call @surface_of(%st, %fi) : (!llvm.ptr, i64) -> !llvm.ptr
      %fsurf = arith.select %fcur, %fsurf0, %nullp : !llvm.ptr
      %rr = arith.select %fcur, %drects, %urects : !llvm.ptr
      %rn = arith.select %fcur, %nd, %nu : i64
      %gn = scf.if %tryg -> (i64) {
        %x = llvm.call @gpur_render(%gr, %rs, %bsurf, %fsurf, %srects, %ns, %rr, %rn) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %m1 = arith.constant -1 : i64
        scf.yield %m1 : i64
      }
      %g0 = arith.cmpi eq, %gn, %c0 : i64
      %ongpu = arith.andi %tryg, %g0 : i1
      // A GPU frame that failed is drawn on the CPU; the first such frame
      // prints its error (the GPU renderer cannot draw something the
      // scene holds, or the device failed).  A frame on surfaces a device
      // reset dropped is lost, not a renderer failure: the display change
      // the reset reports rebuilds the surfaces and the renderer.
      %gbad0 = arith.cmpi ne, %gn, %c0 : i64
      %blive = llvm.call @gpu_surface_live(%bsurf) : (!llvm.ptr) -> i1
      %gbad1 = arith.andi %gbad0, %blive : i1
      %gbad = arith.andi %tryg, %gbad1 : i1
      scf.if %gbad {
        %nfb = layout.load %st, @compositor::@gpu_fallbacks : !llvm.ptr -> i64
        %nfb1 = arith.addi %nfb, %c1 : i64
        layout.store %nfb1, %st, @compositor::@gpu_fallbacks : i64, !llvm.ptr
        %firstfb = arith.cmpi eq, %nfb, %c0 : i64
        scf.if %firstfb {
          %mg = llvm.mlir.addressof @msg_gpu_fail : !llvm.ptr
          llvm.call @puts(%mg) : (!llvm.ptr) -> ()
          %ge = arith.subi %c0, %gn : i64
          llvm.call @putu64(%ge) : (i64) -> ()
          %mo = llvm.mlir.addressof @msg_on_cpu : !llvm.ptr
          llvm.call @puts(%mo) : (!llvm.ptr) -> ()
        }
      }
      // A CPU frame after GPU frames (or after a failed GPU frame): both
      // backings are behind the host's pixels, so the frame covers the
      // whole surface and copies nothing forward.
      %glast = layout.load %st, @compositor::@gpu_last : !llvm.ptr -> i64
      %gl = arith.cmpi ne, %glast, %c0 : i64
      %gl2 = arith.ori %gl, %tryg : i1
      %true1 = arith.constant true
      %oncpu = arith.xori %ongpu, %true1 : i1
      %behind = arith.andi %oncpu, %gl2 : i1
      %full = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      llvm.store %c0, %full : i64, !llvm.ptr
      %fp1 = llvm.getelementptr %full[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %fp2 = llvm.getelementptr %full[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %fp3 = llvm.getelementptr %full[3] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %c0, %fp1 : i64, !llvm.ptr
      llvm.store %sw0, %fp2 : i64, !llvm.ptr
      llvm.store %sh0, %fp3 : i64, !llvm.ptr
      scf.if %behind {
        llvm.call @dirty_add(%bstale, %c0, %c0, %sw0, %sh0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        llvm.call @dirty_add(%fstale, %c0, %c0, %sw0, %sh0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
      %xr = arith.select %behind, %full, %urects : !llvm.ptr
      %xn = arith.select %behind, %c1, %nu : i64
      %n = scf.if %copied -> (i64) {
        %t = scf.if %ongpu -> (i64) {
          scf.yield %c0 : i64
        } else {
          %blit = arith.andi %fcur, %oncpu : i1
          %nbehind = arith.xori %behind, %true1 : i1
          %doblit = arith.andi %blit, %nbehind : i1
          scf.if %doblit {
            // The stale rectangles are disjoint: copied concurrently, each
            // by parallel rows (render_blit).
            work.parallel_for %c0 to %ns grain %c1 {
            ^bb0(%k: i64):
              %o = arith.muli %k, %c4 : i64
              %p = llvm.getelementptr %srects[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %sx, %sy, %sw, %sh = func.call @rect(%p) : (!llvm.ptr) -> (i64, i64, i64, i64)
              render.blit %cv, %fcv, %sx, %sy, %sw, %sh
              work.parallel_yield
            }
          }
          %cr2 = arith.select %behind, %full, %rr : !llvm.ptr
          %cn2 = arith.select %behind, %c1, %rn : i64
          // Scene surfaces' buffers drawn on the CPU first: the frame
          // samples their pixels.
          func.call @cpu_surfaces(%st, %slotsurfs) : (!llvm.ptr, !llvm.ptr) -> ()
          %x = llvm.call @render_frame(%pool, %rs, %cv, %cr2, %cn2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %t : i64
      } else {
        scf.yield %cr : i64
      }
      %onw = arith.extui %ongpu : i1 to i64
      layout.store %onw, %st, @compositor::@gpu_last : i64, !llvm.ptr
      %rendered = arith.cmpi sge, %n, %c0 : i64
      %now = func.call @tick_time(%st) : (!llvm.ptr) -> i64
      %false = arith.constant false
      %status, %switched = scf.if %rendered -> (i64, i1) {
        %ps, %on = func.call @flip(%st, %bi, %xr, %xn, %ongpu) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> (i64, i1)
        scf.yield %ps, %on : i64, i1
      } else {
        scf.yield %n, %false : i64, i1
      }
      // The old front surface lacks this frame's damage either way.  Once
      // scanout 0 shows the back surface (its host copy is current) the
      // two swap; otherwise the back surface stays stale over U, where it
      // was to be brought up to date.
      llvm.call @dirty_merge(%fstale, %dmg) : (!llvm.ptr, !llvm.ptr) -> ()
      %shown = arith.cmpi eq, %status, %c0 : i64
      scf.if %switched {
        layout.store %bi, %st, @compositor::@front atomic release : i64, !llvm.ptr
        llvm.call @dirty_clear(%bstale) : (!llvm.ptr) -> ()
      }
      func.call @lock(%st) : (!llvm.ptr) -> ()
      scf.if %rendered {
        %np = layout.load %st, @compositor::@presents : !llvm.ptr -> i64
        %np1 = arith.addi %np, %c1 : i64
        layout.store %np1, %st, @compositor::@presents : i64, !llvm.ptr
        %last = layout.load %st, @compositor::@last_ns : !llvm.ptr -> i64
        %had = arith.cmpi ne, %last, %c0 : i64
        %prev = arith.andi %had, %paced : i1
        scf.if %prev {
          %gap = arith.subi %now, %last : i64
          %mn = layout.load %st, @compositor::@min_gap : !llvm.ptr -> i64
          %mx = layout.load %st, @compositor::@max_gap : !llvm.ptr -> i64
          %mn2 = arith.minsi %mn, %gap : i64
          %mx2 = arith.maxsi %mx, %gap : i64
          layout.store %mn2, %st, @compositor::@min_gap : i64, !llvm.ptr
          layout.store %mx2, %st, @compositor::@max_gap : i64, !llvm.ptr
        }
        layout.store %now, %st, @compositor::@last_ns : i64, !llvm.ptr
      }
      %bad = arith.cmpi ne, %status, %c0 : i64
      scf.if %bad {
        %f = layout.load %st, @compositor::@failures : !llvm.ptr -> i64
        %f1 = arith.addi %f, %c1 : i64
        layout.store %f1, %st, @compositor::@failures : i64, !llvm.ptr
      }
      layout.store %status, %st, @compositor::@last_status : i64, !llvm.ptr
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      scf.yield %shown : i1
    } else {
      // No damage: the display shows the scene when the last present
      // succeeded.
      %had = arith.cmpi sgt, %presents0, %c0 : i64
      %fine = arith.cmpi eq, %status0, %c0 : i64
      %cur = arith.andi %had, %fine : i1
      scf.yield %cur : i1
    }
    // Hidden and swapped-out surfaces: this frame no longer read them.
    func.call @give_back(%st, %ngone) : (!llvm.ptr, i64) -> ()
    func.call @reports(%st, %quiet, %fresh, %nrep) : (!llvm.ptr, i1, i1, i64) -> ()
    func.call @complete(%st, %ndone) : (!llvm.ptr, i64) -> ()
    // A running animation renders the next tick too.
    %anim = arith.cmpi sgt, %running, %c0 : i64
    scf.if %anim {
      %req2 = layout.addr %st, @compositor::@frame_req : !llvm.ptr
      llvm.store %c1, %req2 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return
  }

  //===-- cursor ----------------------------------------------------------===//

  // The UI's pointer listener (interrupt context; must not block).
  func.func private @pointer_listener(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pr = llvm.mlir.addressof @pointer_req : !llvm.ptr
    llvm.store %c1, %pr atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %wake = layout.addr %st, @compositor::@wake : !llvm.ptr
    work.wake %wake, %c0
    return
  }

  // Moves the cursor to the latest pointer position (the loop, at a tick):
  // UPDATE_CURSOR the first time (shows it), MOVE_CURSOR after.
  // @cursor_pos {shown, x, y} is published with release order.
  func.func private @cursor_update(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %pos = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %gen = llvm.call @ui_pointer(%pos) : (!llvm.ptr) -> i64
    %x = llvm.load %pos : !llvm.ptr -> i64
    %yp = llvm.getelementptr %pos[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %y = llvm.load %yp : !llvm.ptr -> i64
    %g = llvm.mlir.addressof @cursor_pos : !llvm.ptr
    %gx = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %gy = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %shown = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %first = arith.cmpi ne, %shown, %c1 : i64
    %r = scf.if %first -> (i64) {
      %gr = llvm.mlir.addressof @cursor_res : !llvm.ptr
      %res = llvm.load %gr : !llvm.ptr -> i64
      %u = llvm.call @gpu_cursor_update(%c0, %res, %x, %y, %c0, %c0) : (i64, i64, i64, i64, i64, i64) -> i64
      scf.yield %u : i64
    } else {
      %m = llvm.call @gpu_cursor_move(%c0, %x, %y) : (i64, i64, i64) -> i64
      scf.yield %m : i64
    }
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      llvm.store %x, %gx : i64, !llvm.ptr
      llvm.store %y, %gy : i64, !llvm.ptr
      llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    } else {
      %mc = llvm.mlir.addressof @msg_cursor : !llvm.ptr
      llvm.call @puts(%mc) : (!llvm.ptr) -> ()
      %pos2 = arith.subi %c0, %r : i64
      llvm.call @putu64(%pos2) : (i64) -> ()
      %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
      llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    }
    return
  }

  // The cursor image (header) at display scale s: 64 x 64 premultiplied
  // words, transparent but for a 10 s x 10 s black square holding a white
  // one s pixels in from its edge; the resource id (gpu_cursor_image) or
  // an error.  The image backs the resource until it is replaced.
  func.func private @cursor_make(%s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %bytes = arith.constant 16384 : i64
    %enomem = arith.constant -12 : i64
    %black = arith.constant 0xFF000000 : i32
    %white = arith.constant 0xFFFFFFFF : i32
    %z = llvm.mlir.zero : !llvm.ptr
    %side = arith.muli %s, %c10 : i64
    %inner = arith.muli %s, %c9 : i64
    %px = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %px, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      scf.for %y = %c0 to %side step %c1 : i64 {
        scf.for %x = %c0 to %side step %c1 : i64 {
          %ix = arith.cmpi sge, %x, %s : i64
          %ix2 = arith.cmpi slt, %x, %inner : i64
          %iy = arith.cmpi sge, %y, %s : i64
          %iy2 = arith.cmpi slt, %y, %inner : i64
          %a = arith.andi %ix, %ix2 : i1
          %b = arith.andi %iy, %iy2 : i1
          %in = arith.andi %a, %b : i1
          %v = arith.select %in, %white, %black : i32
          %row = arith.muli %y, %c64 : i64
          %i = arith.addi %row, %x : i64
          %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %v, %p : i32, !llvm.ptr
        }
      }
      %id = llvm.call @gpu_cursor_image(%px) : (!llvm.ptr) -> i64
      %bad = arith.cmpi slt, %id, %c0 : i64
      scf.if %bad {
        llvm.call @free(%px) : (!llvm.ptr) -> ()
      } else {
        %gp = llvm.mlir.addressof @cursor_px : !llvm.ptr
        llvm.store %px, %gp : !llvm.ptr, !llvm.ptr
        %gs = llvm.mlir.addressof @cursor_scale : !llvm.ptr
        llvm.store %s, %gs : i64, !llvm.ptr
      }
      scf.yield %id : i64
    }
    return %r : i64
  }

  // The cursor redrawn at scale s (the loop, after a display change that
  // changed the scale): a new resource; the old one is released (its
  // image freed once the device let go of it) and a shown cursor shows
  // the new one at this tick (UPDATE_CURSOR).
  func.func private @cursor_rescale(%s: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %okn = arith.constant 4352 : i64
    %gr = llvm.mlir.addressof @cursor_res : !llvm.ptr
    %gp = llvm.mlir.addressof @cursor_px : !llvm.ptr
    %oldres = llvm.load %gr : !llvm.ptr -> i64
    %oldpx = llvm.load %gp : !llvm.ptr -> !llvm.ptr
    %id = func.call @cursor_make(%s) : (i64) -> i64
    %bad = arith.cmpi slt, %id, %c0 : i64
    scf.if %bad {
      %mc = llvm.mlir.addressof @msg_cursor : !llvm.ptr
      func.call @print_failed(%mc, %id) : (!llvm.ptr, i64) -> ()
    } else {
      llvm.store %id, %gr : i64, !llvm.ptr
      %tu = llvm.call @gpu_resource_unref(%oldres) : (i64) -> i64
      %unrefd = arith.cmpi eq, %tu, %okn : i64
      scf.if %unrefd {
        llvm.call @free(%oldpx) : (!llvm.ptr) -> ()
      }
      %g = llvm.mlir.addressof @cursor_pos : !llvm.ptr
      %shown = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %on = arith.cmpi eq, %shown, %c1 : i64
      scf.if %on {
        llvm.store %c2, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %pr = llvm.mlir.addressof @pointer_req : !llvm.ptr
        llvm.store %c1, %pr atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
    }
    return
  }


  func.func @compositor_renderer(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %st = func.call @state() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^nodev, ^read
  ^read:
    %gr = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
    %cpu = llvm.icmp "eq" %gr, %z : !llvm.ptr
    cf.cond_br %cpu, ^cpu, ^gpu
  ^gpu:
    llvm.call @gpur_stats(%gr, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c1 : i64
  ^cpu:
    return %c0 : i64
  ^nodev:
    return %enodev : i64
  }

  func.func @compositor_cursor(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %st = func.call @state() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^nodev, ^read
  ^read:
    %g = llvm.mlir.addressof @cursor_pos : !llvm.ptr
    %shown = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %on = arith.cmpi eq, %shown, %c1 : i64
    %gx = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %gy = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %x = llvm.load %gx : !llvm.ptr -> i64
    %y = llvm.load %gy : !llvm.ptr -> i64
    llvm.store %x, %out : i64, !llvm.ptr
    %oy = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %y, %oy : i64, !llvm.ptr
    %r = arith.select %on, %c1, %c0 : i64
    return %r : i64
  ^nodev:
    return %enodev : i64
  }

  //===-- display changes -------------------------------------------------===//

  // The GPU's display listener (its display task, listener lock held; must
  // not block): a change to apply at the next tick.
  func.func private @display_listener(%st: !llvm.ptr, %gen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %drp = layout.addr %st, @compositor::@display_req : !llvm.ptr
    llvm.store %c1, %drp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %wake = layout.addr %st, @compositor::@wake : !llvm.ptr
    work.wake %wake, %c0
    return
  }

  // "compositor: display WxH", with " failed, error N" for e < 0.
  func.func private @report_display(%w: i64, %h: i64, %e: i64) {
    %c0 = arith.constant 0 : i64
    %m = llvm.mlir.addressof @msg_display : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%w) : (i64) -> ()
    %mx = llvm.mlir.addressof @msg_x : !llvm.ptr
    llvm.call @puts(%mx) : (!llvm.ptr) -> ()
    llvm.call @putu64(%h) : (i64) -> ()
    %bad = arith.cmpi ne, %e, %c0 : i64
    scf.if %bad {
      %mf = llvm.mlir.addressof @msg_display_fail : !llvm.ptr
      llvm.call @puts(%mf) : (!llvm.ptr) -> ()
      %pos = arith.subi %c0, %e : i64
      llvm.call @putu64(%pos) : (i64) -> ()
    }
    %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    return
  }

  // Destroys a surface the loop no longer uses (null: none), reporting a
  // failure.
  func.func private @retire(%st: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %z : !llvm.ptr
    scf.if %none {
    } else {
      %gr = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
      %hasg = llvm.icmp "ne" %gr, %z : !llvm.ptr
      scf.if %hasg {
        %fg = llvm.call @gpur_forget(%gr, %s) : (!llvm.ptr, !llvm.ptr) -> i64
      }
      %r = llvm.call @gpu_surface_destroy(%s) : (!llvm.ptr) -> i64
      %bad = arith.cmpi ne, %r, %c0 : i64
      scf.if %bad {
        %mc = llvm.mlir.addressof @msg_cleanup : !llvm.ptr
        llvm.call @puts(%mc) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %r : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
        llvm.call @puts(%nl) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  func.func private @scene_free_nn(%s: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %z : !llvm.ptr
    scf.if %none {
    } else {
      llvm.call @scene_free(%s) : (!llvm.ptr) -> ()
    }
    return
  }

  // A new GPU renderer for a device whose host objects are gone (reset or
  // removed and added again): the old renderer forgets the dead surfaces
  // and is freed (its requests to the dropped context fail harmlessly),
  // and the new one is made as at start (Venus with render=venus, else
  // virgl; none: the CPU renderer).
  func.func private @renderer_rebuild(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %old = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
    %had = llvm.icmp "ne" %old, %z : !llvm.ptr
    scf.if %had {
      %s0 = func.call @surface_of(%st, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %s1 = func.call @surface_of(%st, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      %f0 = llvm.call @gpur_forget(%old, %s0) : (!llvm.ptr, !llvm.ptr) -> i64
      %f1 = llvm.call @gpur_forget(%old, %s1) : (!llvm.ptr, !llvm.ptr) -> i64
      llvm.call @gpur_free(%old) : (!llvm.ptr) -> ()
      %flv = func.call @render_flags() : () -> i64
      %grv = llvm.call @gpur_new(%flv) : (i64) -> !llvm.ptr
      %novk = llvm.icmp "eq" %grv, %z : !llvm.ptr
      %gr = scf.if %novk -> (!llvm.ptr) {
        %fl0 = arith.constant 0 : i64
        %x = llvm.call @gpur_new(%fl0) : (i64) -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %grv : !llvm.ptr
      }
      layout.store %gr, %st, @compositor::@gpur : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // Applies a display change (header): rebuilds surfaces, canvases, stale
  // trackers and scenes when scanout 0 is enabled at another size, with
  // the scale for it (the cursor redrawn when it changed).
  // Returns the replaced surfaces, to be retired after the next frame, or
  // nulls when nothing changed.
  func.func private @display_change(%st: !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cscale_g = llvm.mlir.addressof @cursor_scale : !llvm.ptr
    %rect = llvm.alloca %c1 x !llvm.array<4 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %en = llvm.call @gpu_display(%c0, %rect) : (i64, !llvm.ptr) -> i64
    %dw32 = layout.load %rect, @gpu_rect::@width : !llvm.ptr -> i32
    %dh32 = layout.load %rect, @gpu_rect::@height : !llvm.ptr -> i32
    %dw = arith.extui %dw32 : i32 to i64
    %dh = arith.extui %dh32 : i32 to i64
    %on = arith.cmpi eq, %en, %c1 : i64
    %wz = arith.cmpi ne, %dw, %c0 : i64
    %hz = arith.cmpi ne, %dh, %c0 : i64
    %a0 = arith.andi %on, %wz : i1
    %known = arith.andi %a0, %hz : i1
    %cw = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %ch = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    %sw = arith.cmpi eq, %dw, %cw : i64
    %sh = arith.cmpi eq, %dh, %ch : i64
    %same = arith.andi %sw, %sh : i1
    %true = arith.constant true
    %differs = arith.xori %same, %true : i1
    // Surfaces of a removed GPU are rebuilt on the bound one at any size.
    %cur = func.call @surface_of(%st, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %onlive = llvm.call @gpu_surface_live(%cur) : (!llvm.ptr) -> i1
    %dead = arith.xori %onlive, %true : i1
    %rebuild = arith.ori %differs, %dead : i1
    %go = arith.andi %known, %rebuild : i1
    cf.cond_br %go, ^first, ^none
  ^none:
    return %null, %null : !llvm.ptr, !llvm.ptr
  ^first:
    // Surfaces of a device that was reset or removed: its GPU renderer's
    // context went with them, so the renderer is made again first.
    scf.if %dead {
      func.call @renderer_rebuild(%st) : (!llvm.ptr) -> ()
    }
    %slots = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %s1p = llvm.getelementptr %slots[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %r0 = func.call @surface_new(%st, %dw, %dh, %slots) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok0 = arith.cmpi eq, %r0, %c0 : i64
    cf.cond_br %ok0, ^second, ^fail(%r0 : i64)
  ^second:
    %n0 = llvm.load %slots : !llvm.ptr -> !llvm.ptr
    %r1 = func.call @surface_new(%st, %dw, %dh, %s1p) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    cf.cond_br %ok1, ^scenes, ^drop0(%r1 : i64)
  ^drop0(%e0: i64):
    func.call @retire(%st, %n0) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^fail(%e0 : i64)
  ^scenes:
    %n1 = llvm.load %s1p : !llvm.ptr -> !llvm.ptr
    %nscale = func.call @scale_of(%dw, %dh) : (i64, i64) -> i64
    %rs = layout.load %st, @compositor::@render : !llvm.ptr -> !llvm.ptr
    %live = layout.load %st, @compositor::@live : !llvm.ptr -> !llvm.ptr
    %rcap = layout.load %rs, @scene::@capacity : !llvm.ptr -> i64
    %lcap = layout.load %live, @scene::@capacity : !llvm.ptr -> i64
    %nrs = llvm.call @scene_new(%dw, %dh, %rcap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %nlive = llvm.call @scene_new(%dw, %dh, %lcap, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %f1 = llvm.icmp "eq" %nrs, %null : !llvm.ptr
    %f2 = llvm.icmp "eq" %nlive, %null : !llvm.ptr
    %nomem = arith.ori %f1, %f2 : i1
    cf.cond_br %nomem, ^drop(%enomem : i64), ^copy
  ^copy:
    // The live scene moves to the new size and the new surfaces are
    // installed under the lock: edits see either scene whole, and a
    // fullscreen producer either began on the old surfaces (then the
    // change waits for its commit) or begins on the new ones.
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %busy = layout.load %st, @compositor::@fs_busy : !llvm.ptr -> i64
    %held = arith.cmpi ne, %busy, %c0 : i64
    cf.cond_br %held, ^defer, ^swap
  ^defer:
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %drp = layout.addr %st, @compositor::@display_req : !llvm.ptr
    llvm.store %c1, %drp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @scene_free_nn(%nrs) : (!llvm.ptr) -> ()
    func.call @scene_free_nn(%nlive) : (!llvm.ptr) -> ()
    func.call @retire(%st, %n1) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @retire(%st, %n0) : (!llvm.ptr, !llvm.ptr) -> ()
    return %null, %null : !llvm.ptr, !llvm.ptr
  ^swap:
    %cr = llvm.call @scene_copy(%nlive, %live) : (!llvm.ptr, !llvm.ptr) -> i64
    %cok = arith.cmpi eq, %cr, %c0 : i64
    cf.cond_br %cok, ^install, ^unswap
  ^unswap:
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.br ^drop(%cr : i64)
  ^drop(%e1: i64):
    func.call @scene_free_nn(%nrs) : (!llvm.ptr) -> ()
    func.call @scene_free_nn(%nlive) : (!llvm.ptr) -> ()
    func.call @retire(%st, %n1) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @retire(%st, %n0) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^fail(%e1 : i64)
  ^install:
    layout.store %nlive, %st, @compositor::@live : !llvm.ptr, !llvm.ptr
    layout.store %dw, %st, @compositor::@width : i64, !llvm.ptr
    layout.store %dh, %st, @compositor::@height : i64, !llvm.ptr
    // Fill layers cover the new size in this tick's frame already.
    func.call @fill_layers(%st, %dw, %dh) : (!llvm.ptr, i64, i64) -> ()
    // The scale for the new size; the wallpaper and frost are made again
    // at this tick (render/frost.mlir), the layers' blocks follow (the
    // frost commands cover the new display).
    layout.store %nscale, %st, @compositor::@scale atomic release : i64, !llvm.ptr
    func.call @bg_stale(%st) : (!llvm.ptr) -> ()
    %rl = func.call @relayout(%st) : (!llvm.ptr) -> i64
    layout.store %nrs, %st, @compositor::@render : !llvm.ptr, !llvm.ptr
    %o0 = func.call @surface_of(%st, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %o1 = func.call @surface_of(%st, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    // Surface 0 counts as the front, so the next frame renders into
    // surface 1 and its flip shows it; until then the old front surface
    // stays on scanout 0.
    scf.for %i = %c0 to %c2 step %c1 : i64 {
      %first = arith.cmpi eq, %i, %c0 : i64
      %surf = arith.select %first, %n0, %n1 : !llvm.ptr
      layout.store %surf, %st, @compositor::@surfaces[%i] : !llvm.ptr, !llvm.ptr
      %px = llvm.call @gpu_surface_pixels(%surf) : (!llvm.ptr) -> !llvm.ptr
      %stride = llvm.call @gpu_surface_stride(%surf) : (!llvm.ptr) -> i64
      %cv = func.call @canvas_of(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @canvas_init(%cv, %px, %dw, %dh, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      %d = func.call @stale_of(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @dirty_init(%d, %dw, %dh) : (!llvm.ptr, i64, i64) -> ()
      llvm.call @dirty_add(%d, %c0, %c0, %dw, %dh) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    layout.store %c0, %st, @compositor::@front atomic release : i64, !llvm.ptr
    // A fullscreen frame committed into the old surfaces is dropped; the
    // new ones have no letterbox yet.
    %fk = layout.load %st, @compositor::@fs_pending : !llvm.ptr -> i64
    %pix = layout.constant @COMP_FS_PIXELS
    %lost = arith.cmpi eq, %fk, %pix : i64
    scf.if %lost {
      layout.store %c0, %st, @compositor::@fs_pending : i64, !llvm.ptr
    }
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      layout.store %c0, %st, @compositor::@fs_clear[%i] : i64, !llvm.ptr
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%live) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%rs) : (!llvm.ptr) -> ()
    scf.if %lost {
      %fw = layout.addr %st, @compositor::@fs_wait : !llvm.ptr
      work.wake %fw, %c0
    }
    llvm.call @ui_display(%dw, %dh) : (i64, i64) -> ()
    func.call @report_display(%dw, %dh, %c0) : (i64, i64, i64) -> ()
    %rlbad = arith.cmpi ne, %rl, %c0 : i64
    scf.if %rlbad {
      %ml = llvm.mlir.addressof @msg_layer_fail : !llvm.ptr
      func.call @print_failed(%ml, %rl) : (!llvm.ptr, i64) -> ()
    }
    // The cursor at a new scale.
    %oscale = llvm.load %cscale_g : !llvm.ptr -> i64
    %rescale = arith.cmpi ne, %oscale, %nscale : i64
    scf.if %rescale {
      func.call @cursor_rescale(%nscale) : (i64) -> ()
    }
    return %o0, %o1 : !llvm.ptr, !llvm.ptr
  ^fail(%e: i64):
    func.call @report_display(%dw, %dh, %e) : (i64, i64, i64) -> ()
    return %null, %null : !llvm.ptr, !llvm.ptr
  }

  // The present loop (an interactive task; runs until poweroff).
  func.func private @run(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %p3 = arith.constant 50000000 : i64
    %t0 = layout.load %st, @compositor::@t0 : !llvm.ptr -> i64
    %wake = layout.addr %st, @compositor::@wake : !llvm.ptr
    %tick = layout.addr %st, @compositor::@tick_wait : !llvm.ptr
    %timer = layout.addr %st, @compositor::@timer : !llvm.ptr
    %reqp = layout.addr %st, @compositor::@frame_req : !llvm.ptr
    %drp = layout.addr %st, @compositor::@display_req : !llvm.ptr
    %prp = llvm.mlir.addressof @pointer_req : !llvm.ptr
    %true = arith.constant true
    // The wake object is re-armed before the flags are read, so a request
    // or display change published after the read still ends the wait.
    %false = arith.constant false
    %forever = scf.while (%b0 = %false) : (i1) -> i1 {
      scf.condition(%true) %b0 : i1
    } do {
    ^bb0(%busy: i1):
      llvm.call @wait_reset(%wake) : (!llvm.ptr) -> ()
      %req = llvm.load %reqp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %dreq = llvm.load %drp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %preq = llvm.load %prp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %reqs0 = arith.ori %req, %dreq : i64
      %reqs = arith.ori %reqs0, %preq : i64
      %want = arith.cmpi ne, %reqs, %c0 : i64
      %next_busy = scf.if %want -> (i1) {
        %now = llvm.call @monotonic_ns() : () -> i64
        %el = arith.subi %now, %t0 : i64
        %el3 = arith.muli %el, %c3 : i64
        %kd = arith.divui %el3, %p3 : i64
        %kn = arith.addi %kd, %c1 : i64
        %k = layout.load %st, @compositor::@tick : !llvm.ptr -> i64
        %k1 = arith.addi %k, %c1 : i64
        // Woken from idle in an interval that presented nothing yet: its
        // own tick, kd, is served at once (mutter's frame clock
        // dispatches an idle update immediately in the same way), so a
        // lone edit waits for no tick.  Otherwise the next tick after
        // both the last one served and now.
        %behind = arith.cmpi ule, %k1, %kd : i64
        %true1 = arith.constant true
        %idle = arith.xori %busy, %true1 : i1
        %at_once = arith.andi %idle, %behind : i1
        %later = arith.maxui %k1, %kn : i64
        %next = arith.select %at_once, %kd, %later : i64
        layout.store %next, %st, @compositor::@tick : i64, !llvm.ptr
        scf.if %at_once {
        } else {
          %np = arith.muli %next, %p3 : i64
          %off = arith.divui %np, %c3 : i64
          %deadline = arith.addi %t0, %off : i64
          llvm.call @wait_reset(%tick) : (!llvm.ptr) -> ()
          %armed = llvm.call @timer_add(%timer, %deadline) : (!llvm.ptr, i64) -> i1
          scf.if %armed {
            %v = work.wait %tick
          } else {
            // A full timer heap: this frame is not paced; it counts as a
            // failure in the statistics.
            func.call @lock(%st) : (!llvm.ptr) -> ()
            %f = layout.load %st, @compositor::@failures : !llvm.ptr -> i64
            %f1 = arith.addi %f, %c1 : i64
            layout.store %f1, %st, @compositor::@failures : i64, !llvm.ptr
            func.call @unlock(%st) : (!llvm.ptr) -> ()
          }
        }
        // A display change is applied at the tick, before its frame; the
        // replaced surfaces go once that frame has (or has not) put a
        // new one on scanout 0.
        %dr = llvm.atomicrmw xchg %drp, %c0 acq_rel : !llvm.ptr, i64
        %dch = arith.cmpi ne, %dr, %c0 : i64
        %old:2 = scf.if %dch -> (!llvm.ptr, !llvm.ptr) {
          %a, %b = func.call @display_change(%st) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
          scf.yield %a, %b : !llvm.ptr, !llvm.ptr
        } else {
          %z = llvm.mlir.zero : !llvm.ptr
          scf.yield %z, %z : !llvm.ptr, !llvm.ptr
        }
        // A background build when stale, then the display listeners
        // after a rebuild (they may lay the layers out again for this
        // tick's frame).
        func.call @background(%st) : (!llvm.ptr) -> ()
        %zr = llvm.mlir.zero : !llvm.ptr
        %rebuilt = llvm.icmp "ne" %old#0, %zr : !llvm.ptr
        scf.if %rebuilt {
          %nw = layout.load %st, @compositor::@width : !llvm.ptr -> i64
          %nh = layout.load %st, @compositor::@height : !llvm.ptr -> i64
          %ns = layout.load %st, @compositor::@scale : !llvm.ptr -> i64
          func.call @display_notify(%nw, %nh, %ns) : (i64, i64, i64) -> ()
        }
        // The pointer's latest position, once per frame.
        %pm = llvm.atomicrmw xchg %prp, %c0 acq_rel : !llvm.ptr, i64
        %pmoved = arith.cmpi ne, %pm, %c0 : i64
        scf.if %pmoved {
          func.call @cursor_update(%st) : (!llvm.ptr) -> ()
        }
        func.call @frame(%st, %busy) : (!llvm.ptr, i1) -> ()
        func.call @retire(%st, %old#0) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @retire(%st, %old#1) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %true : i1
      } else {
        %v2 = work.wait %wake
        scf.yield %false : i1
      }
      scf.yield %next_busy : i1
    }
    return %c0 : i64
  }

  //===-- lifecycle -------------------------------------------------------===//

  // The CPU renderer's line; gpur_new prints the GPU renderer's.
  func.func private @report_renderer(%st: !llvm.ptr) {
    %r = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %cpu = llvm.icmp "eq" %r, %z : !llvm.ptr
    scf.if %cpu {
      %m = llvm.mlir.addressof @msg_cpu : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    return
  }

  // A surface of w x h for the renderer in use: the GPU renderer's
  // (gpur_surface_new: a virgl render target or a Venus blob surface),
  // else a 2D surface.
  func.func private @surface_new(%st: !llvm.ptr, %w: i64, %h: i64, %out: !llvm.ptr) -> i64 {
    %r = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %cpu = llvm.icmp "eq" %r, %z : !llvm.ptr
    %res = scf.if %cpu -> (i64) {
      %x = llvm.call @gpu_surface_create(%w, %h, %out) : (i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @gpur_surface_new(%r, %w, %h, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %res : i64
  }

  // Releases what compositor_start acquired (null fields are skipped):
  // the render pool, the scenes, both surfaces (scanout 0 off), the state.
  // Returns 0 or the first surface destruction error.
  func.func private @release(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pool = layout.load %st, @compositor::@pool : !llvm.ptr -> !llvm.ptr
    %nopool = llvm.icmp "eq" %pool, %z : !llvm.ptr
    scf.if %nopool {
    } else {
      llvm.call @render_pool_free(%pool) : (!llvm.ptr) -> ()
    }
    %nsp = layout.constant @COMP_LAYERS
    scf.for %k = %c0 to %nsp step %c1 : i64 {
      %sp = layout.load %st, @compositor::@spools[%k] : !llvm.ptr -> !llvm.ptr
      %hsp = llvm.icmp "ne" %sp, %z : !llvm.ptr
      scf.if %hsp {
        llvm.call @render_pool_free(%sp) : (!llvm.ptr) -> ()
      }
    }
    %live = layout.load %st, @compositor::@live : !llvm.ptr -> !llvm.ptr
    %nolive = llvm.icmp "eq" %live, %z : !llvm.ptr
    scf.if %nolive {
    } else {
      llvm.call @scene_free(%live) : (!llvm.ptr) -> ()
    }
    %snap = layout.load %st, @compositor::@render : !llvm.ptr -> !llvm.ptr
    %nosnap = llvm.icmp "eq" %snap, %z : !llvm.ptr
    scf.if %nosnap {
    } else {
      llvm.call @scene_free(%snap) : (!llvm.ptr) -> ()
    }
    %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %s = func.call @surface_of(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %nos = llvm.icmp "eq" %s, %z : !llvm.ptr
      %d = scf.if %nos -> (i64) {
        scf.yield %c0 : i64
      } else {
        %gr = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
        %hasg = llvm.icmp "ne" %gr, %z : !llvm.ptr
        scf.if %hasg {
          %fg = llvm.call @gpur_forget(%gr, %s) : (!llvm.ptr, !llvm.ptr) -> i64
        }
        %rd = llvm.call @gpu_surface_destroy(%s) : (!llvm.ptr) -> i64
        scf.yield %rd : i64
      }
      %had = arith.cmpi ne, %e, %c0 : i64
      %e1 = arith.select %had, %e, %d : i64
      scf.yield %e1 : i64
    }
    // The cursor resource (never shown: the loop did not run) and image.
    %gcr = llvm.mlir.addressof @cursor_res : !llvm.ptr
    %cres = llvm.load %gcr : !llvm.ptr -> i64
    %hasc = arith.cmpi sgt, %cres, %c0 : i64
    scf.if %hasc {
      %tu = llvm.call @gpu_resource_unref(%cres) : (i64) -> i64
      %okn = arith.constant 4352 : i64
      %unrefd = arith.cmpi eq, %tu, %okn : i64
      scf.if %unrefd {
        %gp = llvm.mlir.addressof @cursor_px : !llvm.ptr
        %px = llvm.load %gp : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%px) : (!llvm.ptr) -> ()
        llvm.store %z, %gp : !llvm.ptr, !llvm.ptr
        llvm.store %c0, %gcr : i64, !llvm.ptr
      }
    }
    %gr2 = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
    %hasg2 = llvm.icmp "ne" %gr2, %z : !llvm.ptr
    scf.if %hasg2 {
      llvm.call @gpur_free(%gr2) : (!llvm.ptr) -> ()
    }
    %wlo = layout.load %st, @compositor::@wlo : !llvm.ptr -> !llvm.ptr
    %haswl = llvm.icmp "ne" %wlo, %z : !llvm.ptr
    scf.if %haswl {
      llvm.call @wlo_close(%wlo) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // gpur_new flags from the boot argument render=venus (2: the Venus
  // backend), else 0 (virgl).
  func.func private @render_flags() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %key = llvm.mlir.addressof @k_render : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %v = llvm.call @boot_arg(%key, %c6, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %v, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %n = llvm.load %lenp : !llvm.ptr -> i64
      %is5 = arith.cmpi eq, %n, %c5 : i64
      %rr = scf.if %is5 -> (i64) {
        %want = llvm.mlir.addressof @v_venus : !llvm.ptr
        %d = llvm.call @memcmp(%v, %want, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z32 = arith.constant 0 : i32
        %same = arith.cmpi eq, %d, %z32 : i32
        %f = arith.select %same, %c2, %c0 : i64
        scf.yield %f : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // The display's subpixel order from the boot argument
  // display.subpixel=rgb|bgr (render/glyphrun.mlir: virtio-gpu reports no
  // subpixel geometry); anything else keeps grayscale text.
  func.func private @subpixel_setting() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %key = llvm.mlir.addressof @k_subpixel : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %v = llvm.call @boot_arg(%key, %c16, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %v, %null : !llvm.ptr
    cf.cond_br %has, ^len, ^none
  ^len:
    %n = llvm.load %lenp : !llvm.ptr -> i64
    %is3 = arith.cmpi eq, %n, %c3 : i64
    cf.cond_br %is3, ^word, ^none
  ^word:
    %p1 = llvm.getelementptr %v[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %v[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a = llvm.load %v : !llvm.ptr -> i8
    %b = llvm.load %p1 : !llvm.ptr -> i8
    %c = llvm.load %p2 : !llvm.ptr -> i8
    %r8 = arith.constant 114 : i8
    %g8 = arith.constant 103 : i8
    %b8 = arith.constant 98 : i8
    %mid = arith.cmpi eq, %b, %g8 : i8
    %ar = arith.cmpi eq, %a, %r8 : i8
    %cb = arith.cmpi eq, %c, %b8 : i8
    %ab = arith.cmpi eq, %a, %b8 : i8
    %cr = arith.cmpi eq, %c, %r8 : i8
    %rgb0 = arith.andi %ar, %cb : i1
    %rgb = arith.andi %rgb0, %mid : i1
    %bgr0 = arith.andi %ab, %cr : i1
    %bgr = arith.andi %bgr0, %mid : i1
    %o1 = arith.select %rgb, %c1, %c0 : i64
    %o = arith.select %bgr, %c2, %o1 : i64
    func.call @glyph_subpixel_set(%o) : (i64) -> ()
    return
  ^none:
    return
  }

  func.func @compositor_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c480 = arith.constant 480 : i64
    %c640 = arith.constant 640 : i64
    %groundr = layout.constant @TH_GROUND
    %bg = func.call @theme_color(%groundr) : (i64) -> i64
    %cap = layout.constant @COMP_CAPACITY
    %max = arith.constant 9223372036854775807 : i64
    %ebusy = arith.constant -16 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %old = func.call @state() : () -> !llvm.ptr
    %free = llvm.icmp "eq" %old, %z : !llvm.ptr
    cf.cond_br %free, ^gpu, ^out(%ebusy : i64)
  ^gpu:
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^size, ^out(%enodev : i64)
  ^size:
    %rect = llvm.alloca %c1 x !llvm.array<4 x i32> : (i64) -> !llvm.ptr
    %en = llvm.call @gpu_display(%c0, %rect) : (i64, !llvm.ptr) -> i64
    %wp = llvm.getelementptr %rect[2] : (!llvm.ptr) -> !llvm.ptr, i32
    %hp = llvm.getelementptr %rect[3] : (!llvm.ptr) -> !llvm.ptr, i32
    %dw32 = llvm.load %wp : !llvm.ptr -> i32
    %dh32 = llvm.load %hp : !llvm.ptr -> i32
    %dw = arith.extui %dw32 : i32 to i64
    %dh = arith.extui %dh32 : i32 to i64
    %on = arith.cmpi eq, %en, %c1 : i64
    %wz = arith.cmpi ne, %dw, %c0 : i64
    %hz = arith.cmpi ne, %dh, %c0 : i64
    %a0 = arith.andi %on, %wz : i1
    %known = arith.andi %a0, %hz : i1
    %w = arith.select %known, %dw, %c640 : i64
    %h = arith.select %known, %dh, %c480 : i64
    %ssz = layout.size @compositor
    %st = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %nost, ^out(%enomem : i64), ^surfaces
  ^surfaces:
    // The GPU renderer when the device renders 3D (render/gpurender.mlir):
    // its Venus backend with the boot argument render=venus, else (or
    // when Venus cannot be set up) virgl; the CPU renderer only without
    // either.
    %fl0 = arith.constant 0 : i64
    %flv = func.call @render_flags() : () -> i64
    %grv = llvm.call @gpur_new(%flv) : (i64) -> !llvm.ptr
    %novk = llvm.icmp "eq" %grv, %z : !llvm.ptr
    %gr = scf.if %novk -> (!llvm.ptr) {
      %x = llvm.call @gpur_new(%fl0) : (i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %grv : !llvm.ptr
    }
    layout.store %gr, %st, @compositor::@gpur : !llvm.ptr, !llvm.ptr
    // Without a GPU renderer on a device whose 2D commands reach no
    // display (gpu_2d_display: virtio-gpu-rutabaga with only the
    // cross-domain context), the display is a Wayland window
    // (render/wayland.mlir).
    %nogr = llvm.icmp "eq" %gr, %z : !llvm.ptr
    %has2d = llvm.call @gpu_2d_display() : () -> i1
    %true2d = arith.constant true
    %no2d = arith.xori %has2d, %true2d : i1
    %trywl = arith.andi %nogr, %no2d : i1
    %wlo = scf.if %trywl -> (!llvm.ptr) {
      %o = llvm.call @wlo_open(%w, %h) : (i64, i64) -> !llvm.ptr
      scf.yield %o : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    layout.store %wlo, %st, @compositor::@wlo : !llvm.ptr, !llvm.ptr
    layout.store %w, %st, @compositor::@width : i64, !llvm.ptr
    layout.store %h, %st, @compositor::@height : i64, !llvm.ptr
    // Both buffers, a canvas over each, stale over the whole surface.  A
    // failed create leaves its (zeroed) slot null.
    %rc = scf.for %i = %c0 to %c2 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %e, %c0 : i64
      %e1 = scf.if %ok -> (i64) {
        %slot = layout.addr %st, @compositor::@surfaces[%i] : !llvm.ptr
        %r = func.call @surface_new(%st, %w, %h, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %made = arith.cmpi eq, %r, %c0 : i64
        scf.if %made {
          %surf = llvm.load %slot : !llvm.ptr -> !llvm.ptr
          %px = llvm.call @gpu_surface_pixels(%surf) : (!llvm.ptr) -> !llvm.ptr
          %stride = llvm.call @gpu_surface_stride(%surf) : (!llvm.ptr) -> i64
          %cv = func.call @canvas_of(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.call @canvas_init(%cv, %px, %w, %h, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
          %d = func.call @stale_of(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.call @dirty_init(%d, %w, %h) : (!llvm.ptr, i64, i64) -> ()
          llvm.call @dirty_add(%d, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        }
        scf.yield %r : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %e1 : i64
    }
    %cok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %cok, ^scanout, ^undo(%rc : i64)
  ^scanout:
    // A Wayland output shows nothing until the first commit.
    %s0 = func.call @surface_of(%st, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %wl0 = llvm.icmp "ne" %wlo, %z : !llvm.ptr
    %rs = scf.if %wl0 -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = llvm.call @gpu_surface_scanout(%s0, %c0) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    %sok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sok, ^state, ^undo(%rs : i64)
  ^state:
    %live = llvm.call @scene_new(%w, %h, %cap, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %snap = llvm.call @scene_new(%w, %h, %cap, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %pool = llvm.call @render_pool_new() : () -> !llvm.ptr
    layout.store %live, %st, @compositor::@live : !llvm.ptr, !llvm.ptr
    layout.store %snap, %st, @compositor::@render : !llvm.ptr, !llvm.ptr
    layout.store %pool, %st, @compositor::@pool : !llvm.ptr, !llvm.ptr
    %n1 = llvm.icmp "eq" %live, %z : !llvm.ptr
    %n2 = llvm.icmp "eq" %snap, %z : !llvm.ptr
    %n3 = llvm.icmp "eq" %pool, %z : !llvm.ptr
    %n12 = arith.ori %n1, %n2 : i1
    %nomem = arith.ori %n12, %n3 : i1
    cf.cond_br %nomem, ^undo(%enomem : i64), ^scene
  ^scene:
    func.call @subpixel_setting() : () -> ()
    // The wallpaper's image command (COMP_CMD_WALL), empty until
    // compositor_wallpaper; the layers' blocks follow as layers show.
    %wl = llvm.call @scene_add_image(%live, %z, %c0, %c0, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    // The display scale and the hardware cursor's image at it, hidden
    // until the pointer moves.
    %scale = func.call @scale_of(%w, %h) : (i64, i64) -> i64
    layout.store %scale, %st, @compositor::@scale : i64, !llvm.ptr
    %cur = func.call @cursor_make(%scale) : (i64) -> i64
    %gcr = llvm.mlir.addressof @cursor_res : !llvm.ptr
    llvm.store %cur, %gcr : i64, !llvm.ptr
    %vm = arith.minsi %wl, %cur : i64
    %vok = arith.cmpi sge, %vm, %c0 : i64
    cf.cond_br %vok, ^init, ^undo(%vm : i64)
  ^init:
    layout.store %max, %st, @compositor::@min_gap : i64, !llvm.ptr
    %wake = layout.addr %st, @compositor::@wake : !llvm.ptr
    %tick = layout.addr %st, @compositor::@tick_wait : !llvm.ptr
    %timer = layout.addr %st, @compositor::@timer : !llvm.ptr
    llvm.call @wait_init(%wake) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%tick) : (!llvm.ptr) -> ()
    %fsw = layout.addr %st, @compositor::@fs_wait : !llvm.ptr
    llvm.call @wait_init(%fsw) : (!llvm.ptr) -> ()
    %ffp = work.fn_addr @tick_fire
    llvm.call @timer_init(%timer, %ffp, %st) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // Display changes from here on reach the loop; the first tick also
    // re-reads scanout 0, for a change between the size read above and
    // the registration.
    %lfn = work.fn_addr @display_listener
    %lr = llvm.call @gpu_display_listen(%lfn, %st) : (!llvm.ptr, !llvm.ptr) -> i64
    %lok = arith.cmpi eq, %lr, %c0 : i64
    cf.cond_br %lok, ^run, ^undo(%lr : i64)
  ^run:
    layout.store %c1, %st, @compositor::@display_req : i64, !llvm.ptr
    // The ground is damage already: the first tick presents it.
    layout.store %c1, %st, @compositor::@frame_req : i64, !llvm.ptr
    func.call @bg_stale(%st) : (!llvm.ptr) -> ()
    // The 60 Hz grid starts now (the loop and compositor_layer_animate
    // count ticks from it).
    %tz = llvm.call @monotonic_ns() : () -> i64
    layout.store %tz, %st, @compositor::@t0 : i64, !llvm.ptr
    %task = work.spawn @run(%st) interactive
    %notask = llvm.icmp "eq" %task, %z : !llvm.ptr
    cf.cond_br %notask, ^unlisten, ^publish
  ^unlisten:
    %ul = llvm.call @gpu_display_listen(%z, %z) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^undo(%enomem : i64)
  ^publish:
    // The loop runs until poweroff: nobody joins it.
    llvm.call @sched_detach(%task) : (!llvm.ptr) -> ()
    // The cursor follows the pointer from here on.
    llvm.call @ui_display(%w, %h) : (i64, i64) -> ()
    %plfn = work.fn_addr @pointer_listener
    llvm.call @ui_pointer_listen(%plfn, %st) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @report_renderer(%st) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @comp : !llvm.ptr
    llvm.store %st, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    // Scheme changes restyle the layers and the frost (registered once:
    // the listener finds the running compositor through @comp).
    %tl = llvm.mlir.addressof @comp_theme_on : !llvm.ptr
    %tlon = llvm.load %tl : !llvm.ptr -> i64
    %tlneed = arith.cmpi eq, %tlon, %c0 : i64
    scf.if %tlneed {
      %tfn = work.fn_addr @scheme_changed
      %tr = func.call @theme_listen(%tfn, %z) : (!llvm.ptr, !llvm.ptr) -> i64
      %tok = arith.cmpi eq, %tr, %c0 : i64
      scf.if %tok {
        llvm.store %c1, %tl : i64, !llvm.ptr
      } else {
        %mt = llvm.mlir.addressof @msg_theme_fail : !llvm.ptr
        func.call @print_failed(%mt, %tr) : (!llvm.ptr, i64) -> ()
      }
    }
    // The meter is optional: the compositor runs without it.
    %rm = llvm.call @meter_start() : () -> i64
    %mbad = arith.cmpi ne, %rm, %c0 : i64
    scf.if %mbad {
      %mm = llvm.mlir.addressof @msg_meter : !llvm.ptr
      llvm.call @puts(%mm) : (!llvm.ptr) -> ()
      %mpos = arith.subi %c0, %rm : i64
      llvm.call @putu64(%mpos) : (i64) -> ()
      %mnl = llvm.mlir.addressof @msg_nl : !llvm.ptr
      llvm.call @puts(%mnl) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  ^undo(%e: i64):
    %rd = func.call @release(%st) : (!llvm.ptr) -> i64
    %dbad = arith.cmpi ne, %rd, %c0 : i64
    scf.if %dbad {
      %mc = llvm.mlir.addressof @msg_cleanup : !llvm.ptr
      llvm.call @puts(%mc) : (!llvm.ptr) -> ()
      %pos = arith.subi %c0, %rd : i64
      llvm.call @putu64(%pos) : (i64) -> ()
      %nlm = llvm.mlir.addressof @msg_nl : !llvm.ptr
      llvm.call @puts(%nlm) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%e : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @compositor_boot() {
    %c0 = arith.constant 0 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    scf.if %avail {
      %r = func.call @compositor_start() : () -> i64
      %bad = arith.cmpi ne, %r, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @msg_boot_fail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %r : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        %nl = llvm.mlir.addressof @msg_nl : !llvm.ptr
        llvm.call @puts(%nl) : (!llvm.ptr) -> ()
      } else {
        // The boot frame's digest ("boot: presented ...").
        %tag = llvm.mlir.addressof @tag_boot : !llvm.ptr
        %rr = func.call @compositor_report(%tag) : (!llvm.ptr) -> i64
        %rbad = arith.cmpi ne, %rr, %c0 : i64
        scf.if %rbad {
          %mr = llvm.mlir.addressof @msg_report_fail : !llvm.ptr
          func.call @print_failed(%mr, %rr) : (!llvm.ptr, i64) -> ()
        }
      }
    }
    return
  }

  func.func @compositor_surface_size(%w_out: !llvm.ptr, %h_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %st = func.call @state() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %st, %none_z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^read
  ^read:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %w = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %h = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    llvm.store %w, %w_out : i64, !llvm.ptr
    llvm.store %h, %h_out : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%e: i64):
    return %e : i64
  }


  func.func @compositor_ycbcr_gpu() -> i1 {
    %z = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%f : i1), ^read
  ^read:
    %gr = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
    %gpu = llvm.icmp "ne" %gr, %z : !llvm.ptr
    cf.br ^out(%gpu : i1)
  ^out(%r: i1):
    return %r : i1
  }

  //===-- edits -----------------------------------------------------------===//

  // Marks a frame wanted and wakes the loop.
  func.func private @request(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c18 = arith.constant 18 : i64
    %reqp = layout.addr %st, @compositor::@frame_req : !llvm.ptr
    llvm.store %c1, %reqp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %wake = layout.addr %st, @compositor::@wake : !llvm.ptr
    work.wake %wake, %c0
    return
  }

  func.func @compositor_transient(%delta: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %st = func.call @state() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %st, %none_z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^count
  ^count:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %t = layout.load %st, @compositor::@transient : !llvm.ptr -> i64
    %t1 = arith.addi %t, %delta : i64
    layout.store %t1, %st, @compositor::@transient : i64, !llvm.ptr
    // Back to none: one frame of the whole surface carries any deferred
    // report.
    %was = arith.cmpi sgt, %t, %c0 : i64
    %now = arith.cmpi eq, %t1, %c0 : i64
    %ended = arith.andi %was, %now : i1
    scf.if %ended {
      %live = layout.load %st, @compositor::@live : !llvm.ptr -> !llvm.ptr
      %w = layout.load %st, @compositor::@width : !llvm.ptr -> i64
      %h = layout.load %st, @compositor::@height : !llvm.ptr -> i64
      llvm.call @scene_damage(%live, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %ended {
      func.call @request(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%c0 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  //===-- layers ----------------------------------------------------------===//

  func.func private @entry(%st: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %e = layout.addr %st, @compositor::@layers[%i] : !llvm.ptr
    return %e : !llvm.ptr
  }
  func.func private @block(%st: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %b = layout.addr %st, @compositor::@blocks[%k] : !llvm.ptr
    return %b : !llvm.ptr
  }

  // A layer surface's commit (surf_notify, the producer's task): a frame.
  func.func private @surface_notify(%st: !llvm.ptr) {
    func.call @request(%st) : (!llvm.ptr) -> ()
    return
  }

  // Under the lock: the index of the entry holding surface sf in state
  // `want` (any used state when want < 0), or -1.
  func.func private @find(%st: !llvm.ptr, %sf: !llvm.ptr, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @COMP_LAYERS
    %freest = layout.constant @COMP_LAYER_FREE
    %any = arith.cmpi slt, %want, %c0 : i64
    %at = scf.for %i = %c0 to %n step %c1 iter_args(%hit = %m1) -> (i64) : i64 {
      %e = func.call @entry(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %state = layout.load %e, @comp_layer::@state : !llvm.ptr -> i64
      %es = layout.load %e, @comp_layer::@surf : !llvm.ptr -> !llvm.ptr
      %used = arith.cmpi ne, %state, %freest : i64
      %is = arith.cmpi eq, %state, %want : i64
      %ok = arith.select %any, %used, %is : i1
      %same = llvm.icmp "eq" %es, %sf : !llvm.ptr
      %m = arith.andi %ok, %same : i1
      %h = arith.select %m, %i, %hit : i64
      scf.yield %h : i64
    }
    return %at : i64
  }

  // Whether p is an image layer's handle: the address of a table entry.
  func.func private @is_handle(%st: !llvm.ptr, %p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %n = layout.constant @COMP_LAYERS
    %sz = layout.size @comp_layer
    %first = func.call @entry(%st, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %lo = llvm.ptrtoint %first : !llvm.ptr to i64
    %pv = llvm.ptrtoint %p : !llvm.ptr to i64
    %off = arith.subi %pv, %lo : i64
    %len = arith.muli %n, %sz : i64
    %in = arith.cmpi ult, %off, %len : i64
    %rem = arith.remui %off, %sz : i64
    %at = arith.cmpi eq, %rem, %c0 : i64
    %r = arith.andi %in, %at : i1
    return %r : i1
  }

  // Under the lock: the image entry e draws: its image layer's image, or
  // its surface's current buffer.
  func.func private @content_image(%e: !llvm.ptr) -> !llvm.ptr {
    %kimage = layout.constant @COMP_KIND_IMAGE
    %kd = layout.load %e, @comp_layer::@kind : !llvm.ptr -> i64
    %isimg = arith.cmpi eq, %kd, %kimage : i64
    %img = scf.if %isimg -> (!llvm.ptr) {
      %i = layout.load %e, @comp_layer::@img : !llvm.ptr -> !llvm.ptr
      scf.yield %i : !llvm.ptr
    } else {
      %sf = layout.load %e, @comp_layer::@surf : !llvm.ptr -> !llvm.ptr
      %i = llvm.call @surf_image(%sf) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %i : !llvm.ptr
    }
    return %img : !llvm.ptr
  }

  // Under the lock: entry e becomes free (no content, kind surface).
  func.func private @entry_clear(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %freest = layout.constant @COMP_LAYER_FREE
    %ksurf = layout.constant @COMP_KIND_SURFACE
    layout.store %freest, %e, @comp_layer::@state : i64, !llvm.ptr
    layout.store %z, %e, @comp_layer::@surf : !llvm.ptr, !llvm.ptr
    layout.store %z, %e, @comp_layer::@img : !llvm.ptr, !llvm.ptr
    layout.store %ksurf, %e, @comp_layer::@kind : i64, !llvm.ptr
    layout.store %c0, %e, @comp_layer::@freed : i64, !llvm.ptr
    layout.store %c0, %e, @comp_layer::@animating : i64, !llvm.ptr
    return
  }

  // Under the lock: entry a comes before entry b in z order (lower z
  // first, then arrival).
  func.func private @below(%a: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %za = layout.load %a, @comp_layer::@z : !llvm.ptr -> i64
    %zb = layout.load %b, @comp_layer::@z : !llvm.ptr -> i64
    %qa = layout.load %a, @comp_layer::@seq : !llvm.ptr -> i64
    %qb = layout.load %b, @comp_layer::@seq : !llvm.ptr -> i64
    %lt = arith.cmpi slt, %za, %zb : i64
    %eq = arith.cmpi eq, %za, %zb : i64
    %sq = arith.cmpi slt, %qa, %qb : i64
    %tie = arith.andi %eq, %sq : i1
    %r = arith.ori %lt, %tie : i1
    return %r : i1
  }

  // Under the lock: block k of the live scene shows the k-th shown layer
  // in z order (insertion sort of at most COMP_LAYERS entries), blocks
  // past the shown ones nothing; blocks are appended as more layers show
  // (render/layer.mlir layer_block_add) and edited in place
  // (layer_block_set: only what changed is damaged).  Counts the frosted
  // layers.  0, or the first block error.
  func.func private @relayout(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @COMP_LAYERS
    %shownst = layout.constant @COMP_LAYER_SHOWN
    %live = layout.load %st, @compositor::@live : !llvm.ptr -> !llvm.ptr
    %order = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    %cnt = scf.for %i = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %e = func.call @entry(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %state = layout.load %e, @comp_layer::@state : !llvm.ptr -> i64
      %on = arith.cmpi eq, %state, %shownst : i64
      %m1n = scf.if %on -> (i64) {
        // Shift the entries above e up by one, then place e.
        %pos = scf.while (%j = %m) : (i64) -> i64 {
          %pos0 = arith.cmpi sgt, %j, %c0 : i64
          %more = scf.if %pos0 -> (i1) {
            %jm = arith.subi %j, %c1 : i64
            %pp = llvm.getelementptr %order[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %pi = llvm.load %pp : !llvm.ptr -> i64
            %pe = func.call @entry(%st, %pi) : (!llvm.ptr, i64) -> !llvm.ptr
            %b = func.call @below(%e, %pe) : (!llvm.ptr, !llvm.ptr) -> i1
            scf.yield %b : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%more) %j : i64
        } do {
        ^bb0(%j2: i64):
          %jm = arith.subi %j2, %c1 : i64
          %src = llvm.getelementptr %order[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %dst = llvm.getelementptr %order[%j2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %src : !llvm.ptr -> i64
          llvm.store %v, %dst : i64, !llvm.ptr
          scf.yield %jm : i64
        }
        %at = llvm.getelementptr %order[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %i, %at : i64, !llvm.ptr
        %mm = arith.addi %m, %c1 : i64
        scf.yield %mm : i64
      } else {
        scf.yield %m : i64
      }
      scf.yield %m1n : i64
    }
    // Blocks for every shown layer.
    %nb0 = layout.load %st, @compositor::@nblocks : !llvm.ptr -> i64
    %grow:2 = scf.while (%k = %nb0, %e0 = %c0) : (i64, i64) -> (i64, i64) {
      %need = arith.cmpi slt, %k, %cnt : i64
      %fine = arith.cmpi eq, %e0, %c0 : i64
      %go = arith.andi %need, %fine : i1
      scf.condition(%go) %k, %e0 : i64, i64
    } do {
    ^bb0(%k: i64, %e1: i64):
      %blk = func.call @block(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %r = llvm.call @layer_block_add(%live, %blk) : (!llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      %k1 = arith.addi %k, %c1 : i64
      %kn = arith.select %ok, %k1, %k : i64
      scf.yield %kn, %r : i64, i64
    }
    layout.store %grow#0, %st, @compositor::@nblocks : i64, !llvm.ptr
    %frost = layout.load %st, @compositor::@frost : !llvm.ptr -> !llvm.ptr
    %dw = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %dh = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    %scale = layout.load %st, @compositor::@scale : !llvm.ptr -> i64
    %lsz = layout.size @layer_look
    %look = llvm.alloca %lsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %err = scf.for %k = %c0 to %grow#0 step %c1 iter_args(%acc = %grow#1) -> (i64) : i64 {
      %blk = func.call @block(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %has = arith.cmpi slt, %k, %cnt : i64
      %r = scf.if %has -> (i64) {
        %pp = llvm.getelementptr %order[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %i = llvm.load %pp : !llvm.ptr -> i64
        layout.store %i, %st, @compositor::@bentry[%k] : i64, !llvm.ptr
        %e = func.call @entry(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %img = func.call @content_image(%e) : (!llvm.ptr) -> !llvm.ptr
        layout.store %img, %look, @layer_look::@img : !llvm.ptr, !llvm.ptr
        layout.store %frost, %look, @layer_look::@frost : !llvm.ptr, !llvm.ptr
        %x = layout.load %e, @comp_layer::@cur[%c0] : !llvm.ptr -> i64
        %c2 = arith.constant 2 : i64
        %c3 = arith.constant 3 : i64
        %c4 = arith.constant 4 : i64
        %y = layout.load %e, @comp_layer::@cur[%c1] : !llvm.ptr -> i64
        %w = layout.load %e, @comp_layer::@cur[%c2] : !llvm.ptr -> i64
        %h = layout.load %e, @comp_layer::@cur[%c3] : !llvm.ptr -> i64
        %op = layout.load %e, @comp_layer::@cur[%c4] : !llvm.ptr -> i64
        layout.store %x, %look, @layer_look::@x : i64, !llvm.ptr
        layout.store %y, %look, @layer_look::@y : i64, !llvm.ptr
        layout.store %w, %look, @layer_look::@w : i64, !llvm.ptr
        layout.store %h, %look, @layer_look::@h : i64, !llvm.ptr
        layout.store %op, %look, @layer_look::@opacity : i64, !llvm.ptr
        %src = layout.addr %e, @comp_layer::@style : !llvm.ptr
        %dst = layout.addr %look, @layer_look::@style : !llvm.ptr
        %ssz = layout.size @comp_style
        %cp = llvm.call @memcpy(%dst, %src, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %dw, %look, @layer_look::@dw : i64, !llvm.ptr
        layout.store %dh, %look, @layer_look::@dh : i64, !llvm.ptr
        layout.store %scale, %look, @layer_look::@scale : i64, !llvm.ptr
        %x1 = llvm.call @layer_block_set(%live, %blk, %look) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x1 : i64
      } else {
        layout.store %m1, %st, @compositor::@bentry[%k] : i64, !llvm.ptr
        %x2 = llvm.call @layer_block_set(%live, %blk, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x2 : i64
      }
      %first = arith.cmpi eq, %acc, %c0 : i64
      %acc1 = arith.select %first, %r, %acc : i64
      scf.yield %acc1 : i64
    }
    return %err : i64
  }

  // The current tick of the 60 Hz grid (the one whose interval holds the
  // present time).
  func.func private @tick_now(%st: !llvm.ptr) -> i64 {
    %c3 = arith.constant 3 : i64
    %p3 = arith.constant 50000000 : i64
    %t0 = layout.load %st, @compositor::@t0 : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %el = arith.subi %now, %t0 : i64
    %el3 = arith.muli %el, %c3 : i64
    %k = arith.divui %el3, %p3 : i64
    return %k : i64
  }

  // Under the lock: completion (fn, ctx, sf, completed) queued for the
  // loop; false when the queue is full.
  func.func private @queue_done(%st: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr, %sf: !llvm.ptr, %completed: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %max = layout.constant @COMP_DONE
    %n = layout.load %st, @compositor::@dq_n : !llvm.ptr -> i64
    %room = arith.cmpi slt, %n, %max : i64
    scf.if %room {
      %d = layout.addr %st, @compositor::@dq[%n] : !llvm.ptr
      layout.store %fn, %d, @comp_done::@fn : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %d, @comp_done::@ctx : !llvm.ptr, !llvm.ptr
      layout.store %sf, %d, @comp_done::@surf : !llvm.ptr, !llvm.ptr
      layout.store %completed, %d, @comp_done::@completed : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %st, @compositor::@dq_n : i64, !llvm.ptr
    }
    return %room : i1
  }

  // Under the lock: the frame's completion k becomes (fn, ctx, sf,
  // completed).
  func.func private @done_at(%st: !llvm.ptr, %k: i64, %fn: !llvm.ptr, %ctx: !llvm.ptr, %sf: !llvm.ptr, %completed: i64) {
    %d = layout.addr %st, @compositor::@dl[%k] : !llvm.ptr
    layout.store %fn, %d, @comp_done::@fn : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %d, @comp_done::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %sf, %d, @comp_done::@surf : !llvm.ptr, !llvm.ptr
    layout.store %completed, %d, @comp_done::@completed : i64, !llvm.ptr
    return
  }

  // Under the lock, at a frame: every shown animating layer takes its
  // values at the frame's tick (render/anim.mlir anim_at); a landed one
  // stops (completed 1, noted in @dl after the queued completions, which
  // move there first) and, with COMP_ANIM_HIDE, hides.  The blocks are
  // laid out again when anything animated.  Returns the animations still
  // running; @dl's count is kept in @dq_n's place by @collect.
  func.func private @animate_tick(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @COMP_LAYERS
    %shownst = layout.constant @COMP_LAYER_SHOWN
    %hiding = layout.constant @COMP_LAYER_HIDING
    %hideflag = layout.constant @COMP_ANIM_HIDE
    %k = layout.load %st, @compositor::@tick : !llvm.ptr -> i64
    // The queued completions first, in order.
    %nq = layout.load %st, @compositor::@dq_n : !llvm.ptr -> i64
    scf.for %i = %c0 to %nq step %c1 : i64 {
      %q = layout.addr %st, @compositor::@dq[%i] : !llvm.ptr
      %fn = layout.load %q, @comp_done::@fn : !llvm.ptr -> !llvm.ptr
      %ctx = layout.load %q, @comp_done::@ctx : !llvm.ptr -> !llvm.ptr
      %sf = layout.load %q, @comp_done::@surf : !llvm.ptr -> !llvm.ptr
      %cm = layout.load %q, @comp_done::@completed : !llvm.ptr -> i64
      func.call @done_at(%st, %i, %fn, %ctx, %sf, %cm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    layout.store %c0, %st, @compositor::@dq_n : i64, !llvm.ptr
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%nd = %nq, %run = %c0, %any = %c0) -> (i64, i64, i64) : i64 {
      %e = func.call @entry(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %state = layout.load %e, @comp_layer::@state : !llvm.ptr -> i64
      %an = layout.load %e, @comp_layer::@animating : !llvm.ptr -> i64
      %on = arith.cmpi eq, %state, %shownst : i64
      %anim = arith.cmpi ne, %an, %c0 : i64
      %go = arith.andi %on, %anim : i1
      %out:3 = scf.if %go -> (i64, i64, i64) {
        %a = layout.addr %e, @comp_layer::@anim : !llvm.ptr
        %cur = layout.addr %e, @comp_layer::@cur[%c0] : !llvm.ptr
        %landed = llvm.call @anim_at(%a, %k, %cur) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %res:2 = scf.if %landed -> (i64, i64) {
          layout.store %c0, %e, @comp_layer::@animating : i64, !llvm.ptr
          %fn = layout.load %a, @comp_anim::@done : !llvm.ptr -> !llvm.ptr
          %ctx = layout.load %a, @comp_anim::@ctx : !llvm.ptr -> !llvm.ptr
          %sf = layout.load %e, @comp_layer::@surf : !llvm.ptr -> !llvm.ptr
          func.call @done_at(%st, %nd, %fn, %ctx, %sf, %c1) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
          %fl = layout.load %a, @comp_anim::@flags : !llvm.ptr -> i64
          %h0 = arith.andi %fl, %hideflag : i64
          %hide = arith.cmpi ne, %h0, %c0 : i64
          scf.if %hide {
            layout.store %hiding, %e, @comp_layer::@state : i64, !llvm.ptr
          }
          %nd1 = arith.addi %nd, %c1 : i64
          scf.yield %nd1, %run : i64, i64
        } else {
          %run1 = arith.addi %run, %c1 : i64
          scf.yield %nd, %run1 : i64, i64
        }
        scf.yield %res#0, %res#1, %c1 : i64, i64, i64
      } else {
        scf.yield %nd, %run, %any : i64, i64, i64
      }
      scf.yield %out#0, %out#1, %out#2 : i64, i64, i64
    }
    // @dl's count so far, for @collect.
    layout.store %r#0, %st, @compositor::@dl_n : i64, !llvm.ptr
    %moved = arith.cmpi ne, %r#2, %c0 : i64
    scf.if %moved {
      %e = func.call @relayout(%st) : (!llvm.ptr) -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @msg_layer_fail : !llvm.ptr
        func.call @print_failed(%m, %e) : (!llvm.ptr, i64) -> ()
      }
    }
    return %r#1 : i64
  }

  // Under the lock, at a frame (after the animations): hidden entries
  // leave the table and swapped-out surfaces their entries; their
  // surfaces go to @gone (given back after the frame, which no longer
  // shows them) and a hidden layer's unfinished animation completes with
  // 0.  Returns the number of surfaces in @gone and of completions in
  // @dl.
  func.func private @collect(%st: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @COMP_LAYERS
    %true = arith.constant true
    %hiding = layout.constant @COMP_LAYER_HIDING
    %idle = layout.constant @COMP_LAYER_IDLE
    %kimage = layout.constant @COMP_KIND_IMAGE
    %nd0 = layout.load %st, @compositor::@dl_n : !llvm.ptr -> i64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%ng = %c0, %nd = %nd0) -> (i64, i64) : i64 {
      %e = func.call @entry(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %state = layout.load %e, @comp_layer::@state : !llvm.ptr -> i64
      %sf = layout.load %e, @comp_layer::@surf : !llvm.ptr -> !llvm.ptr
      %old = layout.load %e, @comp_layer::@old : !llvm.ptr -> !llvm.ptr
      %hid = arith.cmpi eq, %state, %hiding : i64
      %hasold = llvm.icmp "ne" %old, %z : !llvm.ptr
      %g1 = scf.if %hasold -> (i64) {
        layout.store %old, %st, @compositor::@gone[%ng] : !llvm.ptr, !llvm.ptr
        layout.store %z, %e, @comp_layer::@old : !llvm.ptr, !llvm.ptr
        %x = arith.addi %ng, %c1 : i64
        scf.yield %x : i64
      } else {
        scf.yield %ng : i64
      }
      %res:2 = scf.if %hid -> (i64, i64) {
        %kd = layout.load %e, @comp_layer::@kind : !llvm.ptr -> i64
        %isimg = arith.cmpi eq, %kd, %kimage : i64
        %g2 = scf.if %isimg -> (i64) {
          scf.yield %g1 : i64
        } else {
          layout.store %sf, %st, @compositor::@gone[%g1] : !llvm.ptr, !llvm.ptr
          %x = arith.addi %g1, %c1 : i64
          scf.yield %x : i64
        }
        %an = layout.load %e, @comp_layer::@animating : !llvm.ptr -> i64
        %was = arith.cmpi ne, %an, %c0 : i64
        %nd2 = scf.if %was -> (i64) {
          %nest2 = layout.addr %e, @comp_layer::@anim : !llvm.ptr
          %fn = layout.load %nest2, @comp_anim::@done : !llvm.ptr -> !llvm.ptr
          %nest3 = layout.addr %e, @comp_layer::@anim : !llvm.ptr
          %ctx = layout.load %nest3, @comp_anim::@ctx : !llvm.ptr -> !llvm.ptr
          func.call @done_at(%st, %nd, %fn, %ctx, %sf, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
          %x = arith.addi %nd, %c1 : i64
          scf.yield %x : i64
        } else {
          scf.yield %nd : i64
        }
        layout.store %c0, %e, @comp_layer::@animating : i64, !llvm.ptr
        // An image layer stays (idle) until its handle is freed; its
        // image's last scene reference went with the frame's snapshot.
        %fr = layout.load %e, @comp_layer::@freed : !llvm.ptr -> i64
        %isfreed = arith.cmpi ne, %fr, %c0 : i64
        %keep0 = arith.xori %isfreed, %true : i1
        %keep = arith.andi %isimg, %keep0 : i1
        scf.if %keep {
          layout.store %idle, %e, @comp_layer::@state : i64, !llvm.ptr
        } else {
          %im = layout.load %e, @comp_layer::@img : !llvm.ptr -> !llvm.ptr
          llvm.call @scene_image_release(%im) : (!llvm.ptr) -> ()
          func.call @entry_clear(%e) : (!llvm.ptr) -> ()
        }
        scf.yield %g2, %nd2 : i64, i64
      } else {
        scf.yield %g1, %nd : i64, i64
      }
      scf.yield %res#0, %res#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // After a frame: the n surfaces of @gone go back to their producers
  // (surf_detach) and the compositor's references are dropped.
  func.func private @give_back(%st: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sf = layout.load %st, @compositor::@gone[%i] : !llvm.ptr -> !llvm.ptr
      llvm.call @surf_notify(%sf, %z, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @surf_detach(%sf) : (!llvm.ptr) -> ()
      llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    }
    return
  }

  // After a frame, outside the lock: the n completions of @dl, in order.
  func.func private @complete(%st: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %d = layout.addr %st, @compositor::@dl[%i] : !llvm.ptr
      %fn = layout.load %d, @comp_done::@fn : !llvm.ptr -> !llvm.ptr
      %ctx = layout.load %d, @comp_done::@ctx : !llvm.ptr -> !llvm.ptr
      %sf = layout.load %d, @comp_done::@surf : !llvm.ptr -> !llvm.ptr
      %cm = layout.load %d, @comp_done::@completed : !llvm.ptr -> i64
      %has = llvm.icmp "ne" %fn, %z : !llvm.ptr
      scf.if %has {
        llvm.call %fn(%ctx, %sf, %cm) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Under the lock, at a frame: every block's surface latches its newest
  // commit (render/surface.mlir surf_latch: the image command shows it,
  // its damage is marked); out[k] = block k's surface or null (image
  // layers have nothing to latch: their image command is set directly).
  func.func private @latch_surfaces(%st: !llvm.ptr, %live: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @COMP_LAYERS
    %nb = layout.load %st, @compositor::@nblocks : !llvm.ptr -> i64
    %ib = layout.constant @LAYER_B_IMAGE
    scf.for %k = %c0 to %n step %c1 : i64 {
      %inb = arith.cmpi slt, %k, %nb : i64
      %ei = scf.if %inb -> (i64) {
        %x = layout.load %st, @compositor::@bentry[%k] : !llvm.ptr -> i64
        scf.yield %x : i64
      } else {
        %m1 = arith.constant -1 : i64
        scf.yield %m1 : i64
      }
      %some = arith.cmpi sge, %ei, %c0 : i64
      %some_surf = scf.if %some -> (i1) {
        %e = func.call @entry(%st, %ei) : (!llvm.ptr, i64) -> !llvm.ptr
        %kd = layout.load %e, @comp_layer::@kind : !llvm.ptr -> i64
        %ksurf = layout.constant @COMP_KIND_SURFACE
        %iss = arith.cmpi eq, %kd, %ksurf : i64
        scf.yield %iss : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %sf = scf.if %some_surf -> (!llvm.ptr) {
        %e = func.call @entry(%st, %ei) : (!llvm.ptr, i64) -> !llvm.ptr
        %s = layout.load %e, @comp_layer::@surf : !llvm.ptr -> !llvm.ptr
        %x = layout.load %e, @comp_layer::@cur[%c0] : !llvm.ptr -> i64
        %y = layout.load %e, @comp_layer::@cur[%c1] : !llvm.ptr -> i64
        %w = layout.load %e, @comp_layer::@cur[%c2] : !llvm.ptr -> i64
        %h = layout.load %e, @comp_layer::@cur[%c3] : !llvm.ptr -> i64
        %blk = func.call @block(%st, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %base = layout.load %blk, @layer_block::@base : !llvm.ptr -> i64
        %id = arith.addi %base, %ib : i64
        %l = llvm.call @surf_latch(%s, %live, %id, %x, %y, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        %new = arith.cmpi ne, %l, %c0 : i64
        scf.if %new {
          %img = llvm.call @surf_image(%s) : (!llvm.ptr) -> !llvm.ptr
          layout.store %img, %blk, @layer_block::@img : !llvm.ptr, !llvm.ptr
        }
        scf.yield %s : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      %o = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %sf, %o : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // Outside the lock, before a GPU frame: the shown buffers' changes drawn
  // into their textures (render/surface.mlir surf_upload).  Whether all
  // went.
  func.func private @upload_surfaces(%gr: !llvm.ptr, %shown: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @COMP_LAYERS
    %ok = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %o = llvm.getelementptr %shown[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %sf = llvm.load %o : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %sf, %z : !llvm.ptr
      %r = scf.if %some -> (i1) {
        %e = llvm.call @surf_upload(%sf, %gr) : (!llvm.ptr, !llvm.ptr) -> i64
        %good = arith.cmpi eq, %e, %c0 : i64
        scf.yield %good : i1
      } else {
        scf.yield %true : i1
      }
      %acc1 = arith.andi %acc, %r : i1
      scf.yield %acc1 : i1
    }
    return %ok : i1
  }

  // Before a CPU frame: the shown surfaces' changes drawn into their
  // buffers by render/surface.mlir surf_render_cpu_all, each block through
  // a render pool of its own (@compositor::@spools, made here on first
  // use), so two or more surfaces render concurrently.  A block whose pool
  // cannot be made is left for the next frame (its damage stays).
  // O(blocks) besides the renders.
  func.func private @cpu_surfaces(%st: !llvm.ptr, %shown: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.constant @COMP_LAYERS
    scf.for %k = %c0 to %n step %c1 : i64 {
      %o = llvm.getelementptr %shown[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %sf = llvm.load %o : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %sf, %z : !llvm.ptr
      %p0 = layout.load %st, @compositor::@spools[%k] : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %p0, %z : !llvm.ptr
      %make = arith.andi %some, %none : i1
      scf.if %make {
        %p = llvm.call @render_pool_new() : () -> !llvm.ptr
        layout.store %p, %st, @compositor::@spools[%k] : !llvm.ptr, !llvm.ptr
      }
    }
    %pools = layout.addr %st, @compositor::@spools[%c0] : !llvm.ptr
    %e = llvm.call @surf_render_cpu_all(%shown, %pools, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  // Whether style s (null: plain) is valid (compositor_layer_show).
  func.func private @style_ok(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %z : !llvm.ptr
    %r = scf.if %none -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %rad = layout.load %s, @comp_style::@radius : !llvm.ptr -> i64
      %mat = layout.load %s, @comp_style::@material : !llvm.ptr -> i64
      %sh = layout.load %s, @comp_style::@shadow : !llvm.ptr -> i64
      %bw = layout.load %s, @comp_style::@border_w : !llvm.ptr -> i64
      %bc = layout.load %s, @comp_style::@border_color : !llvm.ptr -> i64
      %fl = layout.load %s, @comp_style::@flags : !llvm.ptr -> i64
      %fill = layout.constant @COMP_STYLE_FILL
      %all1 = arith.constant -1 : i64
      %other = arith.xori %fill, %all1 : i64
      %unk = arith.andi %fl, %other : i64
      %fok = arith.cmpi eq, %unk, %c0 : i64
      %mnone = layout.constant @MATERIAL_NONE
      %mfrost = layout.constant @MATERIAL_FROST
      %snone = layout.constant @SHADOW_NONE
      %spop = layout.constant @SHADOW_POPOVER
      %roles = layout.constant @TH_ROLES
      %a0 = arith.cmpi sge, %rad, %c0 : i64
      %a1 = arith.cmpi sge, %mat, %mnone : i64
      %a2 = arith.cmpi sle, %mat, %mfrost : i64
      %a3 = arith.cmpi sge, %sh, %snone : i64
      %a4 = arith.cmpi sle, %sh, %spop : i64
      %a5 = arith.cmpi sge, %bw, %c0 : i64
      %a6 = arith.cmpi sge, %bc, %c0 : i64
      %a7 = arith.cmpi slt, %bc, %roles : i64
      %b0 = arith.andi %a0, %a1 : i1
      %b1 = arith.andi %a2, %a3 : i1
      %b2 = arith.andi %a4, %a5 : i1
      %b3 = arith.andi %a6, %a7 : i1
      %b01 = arith.andi %b0, %b1 : i1
      %b23 = arith.andi %b2, %b3 : i1
      %ok0 = arith.andi %b01, %b23 : i1
      %ok = arith.andi %ok0, %fok : i1
      scf.yield %ok : i1
    }
    return %r : i1
  }

  // Under the lock: whether entry e's style has COMP_STYLE_FILL.
  func.func private @fills(%e: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %sty = layout.addr %e, @comp_layer::@style : !llvm.ptr
    %fl = layout.load %sty, @comp_style::@flags : !llvm.ptr -> i64
    %fill = layout.constant @COMP_STYLE_FILL
    %b = arith.andi %fl, %fill : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }

  // Under the lock, at a display rebuild (before the first frame at w x
  // h): every fill layer covers the display, a running animation's
  // placement too (only its opacity still moves).
  func.func private @fill_layers(%st: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %n = layout.constant @COMP_LAYERS
    %free = layout.constant @COMP_LAYER_FREE
    scf.for %i = %c0 to %n step %c1 : i64 {
      %e = func.call @entry(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %e, @comp_layer::@state : !llvm.ptr -> i64
      %used = arith.cmpi ne, %s, %free : i64
      %f = func.call @fills(%e) : (!llvm.ptr) -> i1
      %go = arith.andi %used, %f : i1
      scf.if %go {
        %op = layout.load %e, @comp_layer::@cur[%c4] : !llvm.ptr -> i64
        func.call @set_cur(%e, %c0, %c0, %w, %h, %op) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
        %a = layout.addr %e, @comp_layer::@anim : !llvm.ptr
        layout.store %c0, %a, @comp_anim::@from[%c0] : i64, !llvm.ptr
        layout.store %c0, %a, @comp_anim::@from[%c1] : i64, !llvm.ptr
        layout.store %w, %a, @comp_anim::@from[%c2] : i64, !llvm.ptr
        layout.store %h, %a, @comp_anim::@from[%c3] : i64, !llvm.ptr
        layout.store %c0, %a, @comp_anim::@to[%c0] : i64, !llvm.ptr
        layout.store %c0, %a, @comp_anim::@to[%c1] : i64, !llvm.ptr
        layout.store %w, %a, @comp_anim::@to[%c2] : i64, !llvm.ptr
        layout.store %h, %a, @comp_anim::@to[%c3] : i64, !llvm.ptr
      }
    }
    return
  }

  // Under the lock: the 5 values {x, y, w, h, opacity} at vals into
  // entry e's @cur.
  func.func private @set_cur(%e: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %op: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    layout.store %x, %e, @comp_layer::@cur[%c0] : i64, !llvm.ptr
    layout.store %y, %e, @comp_layer::@cur[%c1] : i64, !llvm.ptr
    layout.store %w, %e, @comp_layer::@cur[%c2] : i64, !llvm.ptr
    layout.store %h, %e, @comp_layer::@cur[%c3] : i64, !llvm.ptr
    layout.store %op, %e, @comp_layer::@cur[%c4] : i64, !llvm.ptr
    return
  }

  // Under the lock: entry e's running animation, if any, is superseded
  // (completion 0 queued); false when the queue is full.
  func.func private @supersede(%st: !llvm.ptr, %e: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %an = layout.load %e, @comp_layer::@animating : !llvm.ptr -> i64
    %was = arith.cmpi ne, %an, %c0 : i64
    %r = scf.if %was -> (i1) {
      %nest4 = layout.addr %e, @comp_layer::@anim : !llvm.ptr
      %fn = layout.load %nest4, @comp_anim::@done : !llvm.ptr -> !llvm.ptr
      %nest5 = layout.addr %e, @comp_layer::@anim : !llvm.ptr
      %ctx = layout.load %nest5, @comp_anim::@ctx : !llvm.ptr -> !llvm.ptr
      %sf = layout.load %e, @comp_layer::@surf : !llvm.ptr -> !llvm.ptr
      %q = func.call @queue_done(%st, %fn, %ctx, %sf, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
      scf.if %q {
        layout.store %c0, %e, @comp_layer::@animating : i64, !llvm.ptr
      }
      scf.yield %q : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    return %r : i1
  }

  func.func @compositor_layer_show(%sf: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %zz: i64, %op: i64, %style: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %m1 = arith.constant -1 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %o0 = arith.cmpi sge, %op, %c0 : i64
    %o1 = arith.cmpi sle, %op, %c255 : i64
    %hs = llvm.icmp "ne" %sf, %z : !llvm.ptr
    %sok = func.call @style_ok(%style) : (!llvm.ptr) -> i1
    %a = arith.andi %wp, %hp : i1
    %b = arith.andi %o0, %o1 : i1
    %c = arith.andi %hs, %sok : i1
    %ab = arith.andi %a, %b : i1
    %ok = arith.andi %ab, %c : i1
    cf.cond_br %ok, ^state, ^out(%einval : i64)
  ^state:
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^find
  ^find:
    %freest = layout.constant @COMP_LAYER_FREE
    %shownst = layout.constant @COMP_LAYER_SHOWN
    func.call @lock(%st) : (!llvm.ptr) -> ()
    // Its entry (shown, hiding or an idle image layer), else a free one.
    %mine = func.call @find(%st, %sf, %m1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %spare = func.call @find(%st, %z, %freest) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %mine, %c0 : i64
    %hasfree = arith.cmpi sge, %spare, %c0 : i64
    %can = arith.ori %found, %hasfree : i1
    // An image layer's handle must name a live (not freed) entry.
    %ish = func.call @is_handle(%st, %sf) : (!llvm.ptr, !llvm.ptr) -> i1
    %mc = arith.select %found, %mine, %c0 : i64
    %me = func.call @entry(%st, %mc) : (!llvm.ptr, i64) -> !llvm.ptr
    %mfr = layout.load %me, @comp_layer::@freed : !llvm.ptr -> i64
    %mlive0 = arith.cmpi eq, %mfr, %c0 : i64
    %mlive = arith.andi %found, %mlive0 : i1
    %true0 = arith.constant true
    %nolive = arith.xori %mlive, %true0 : i1
    %stale = arith.andi %ish, %nolive : i1
    cf.cond_br %stale, ^stale, ^room
  ^stale:
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %enoent = arith.constant -2 : i64
    cf.br ^out(%enoent : i64)
  ^room:
    cf.cond_br %can, ^take, ^full
  ^take:
    %i = arith.select %found, %mine, %spare : i64
    %e = func.call @entry(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    // A running animation is superseded by the placement.
    %q = func.call @supersede(%st, %e) : (!llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %q, ^place, ^full
  ^full:
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%enospc : i64)
  ^place:
    %true = arith.constant true
    %fresh = arith.xori %found, %true : i1
    // A layer appearing (a new surface, or an idle image layer) arrives
    // now: above the layers of its z shown before.
    %idlest = layout.constant @COMP_LAYER_IDLE
    %was = layout.load %e, @comp_layer::@state : !llvm.ptr -> i64
    %wasidle = arith.cmpi eq, %was, %idlest : i64
    %appear = arith.ori %fresh, %wasidle : i1
    scf.if %appear {
      %sq = layout.load %st, @compositor::@seq : !llvm.ptr -> i64
      %sq1 = arith.addi %sq, %c1 : i64
      layout.store %sq1, %st, @compositor::@seq : i64, !llvm.ptr
      layout.store %sq, %e, @comp_layer::@seq : i64, !llvm.ptr
    }
    scf.if %fresh {
      llvm.call @surf_retain(%sf) : (!llvm.ptr) -> ()
      %fn = work.fn_addr @surface_notify
      llvm.call @surf_notify(%sf, %fn, %st) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %ksurf = layout.constant @COMP_KIND_SURFACE
      layout.store %sf, %e, @comp_layer::@surf : !llvm.ptr, !llvm.ptr
      layout.store %ksurf, %e, @comp_layer::@kind : i64, !llvm.ptr
      layout.store %z, %e, @comp_layer::@img : !llvm.ptr, !llvm.ptr
      layout.store %c0, %e, @comp_layer::@freed : i64, !llvm.ptr
      layout.store %c0, %e, @comp_layer::@req : i64, !llvm.ptr
      layout.store %z, %e, @comp_layer::@old : !llvm.ptr, !llvm.ptr
      layout.store %c0, %e, @comp_layer::@animating : i64, !llvm.ptr
    }
    // A fill layer covers the display whatever the rect says.
    %fillb = layout.constant @COMP_STYLE_FILL
    %hasst = llvm.icmp "ne" %style, %z : !llvm.ptr
    %sfl = scf.if %hasst -> (i64) {
      %v = layout.load %style, @comp_style::@flags : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %sfb = arith.andi %sfl, %fillb : i64
    %isfill = arith.cmpi ne, %sfb, %c0 : i64
    %dw = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %dh = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    %px = arith.select %isfill, %c0, %x : i64
    %py = arith.select %isfill, %c0, %y : i64
    %pw = arith.select %isfill, %dw, %w : i64
    %ph = arith.select %isfill, %dh, %h : i64
    func.call @set_cur(%e, %px, %py, %pw, %ph, %op) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    layout.store %zz, %e, @comp_layer::@z : i64, !llvm.ptr
    %dst = layout.addr %e, @comp_layer::@style : !llvm.ptr
    %ssz = layout.size @comp_style
    %plain = llvm.icmp "eq" %style, %z : !llvm.ptr
    scf.if %plain {
      %zb = arith.constant 0 : i8
      %m = llvm.call @memset(%dst, %zb, %ssz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    } else {
      %m = llvm.call @memcpy(%dst, %style, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    layout.store %shownst, %e, @comp_layer::@state : i64, !llvm.ptr
    %r = func.call @relayout(%st) : (!llvm.ptr) -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    func.call @request(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @compositor_layer_hide(%sf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^find
  ^find:
    %shownst = layout.constant @COMP_LAYER_SHOWN
    %hiding = layout.constant @COMP_LAYER_HIDING
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %at = func.call @find(%st, %sf, %shownst) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %at, %c0 : i64
    %r = scf.if %found -> (i64) {
      %e = func.call @entry(%st, %at) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %hiding, %e, @comp_layer::@state : i64, !llvm.ptr
      %x = func.call @relayout(%st) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %enoent : i64
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    // The frame that drops it also hands its buffers back.
    scf.if %found {
      func.call @request(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @compositor_layer_animate(%sf: !llvm.ptr, %x: i64, %y: i64, %w: i64, %h: i64, %op: i64, %ms: i64, %curve: i64, %flags: i64, %done: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hideflag = layout.constant @COMP_ANIM_HIDE
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %o0 = arith.cmpi sge, %op, %c0 : i64
    %o1 = arith.cmpi sle, %op, %c255 : i64
    %mp = arith.cmpi sge, %ms, %c0 : i64
    %cok = llvm.call @anim_curve_ok(%curve) : (i64) -> i1
    %allf = arith.constant -1 : i64
    %other0 = arith.xori %hideflag, %allf : i64
    %other = arith.andi %flags, %other0 : i64
    %fok = arith.cmpi eq, %other, %c0 : i64
    %a0 = arith.andi %wp, %hp : i1
    %a1 = arith.andi %o0, %o1 : i1
    %a2 = arith.andi %mp, %cok : i1
    %a01 = arith.andi %a0, %a1 : i1
    %a2f = arith.andi %a2, %fok : i1
    %ok = arith.andi %a01, %a2f : i1
    cf.cond_br %ok, ^state, ^out(%einval : i64)
  ^state:
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enoent : i64), ^find
  ^find:
    %shownst = layout.constant @COMP_LAYER_SHOWN
    %k = func.call @tick_now(%st) : (!llvm.ptr) -> i64
    %n5 = layout.constant @COMP_VALUES
    %from = llvm.alloca %n5 x i64 : (i64) -> !llvm.ptr
    %to = llvm.alloca %n5 x i64 : (i64) -> !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %at = func.call @find(%st, %sf, %shownst) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %at, %c0 : i64
    cf.cond_br %found, ^from, ^absent
  ^absent:
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%enoent : i64)
  ^from:
    %e = func.call @entry(%st, %at) : (!llvm.ptr, i64) -> !llvm.ptr
    %a = layout.addr %e, @comp_layer::@anim : !llvm.ptr
    %cur = layout.addr %e, @comp_layer::@cur[%c0] : !llvm.ptr
    // The start: the values now (mid-flight ones at this tick).
    %an = layout.load %e, @comp_layer::@animating : !llvm.ptr -> i64
    %was = arith.cmpi ne, %an, %c0 : i64
    scf.if %was {
      %l = llvm.call @anim_at(%a, %k, %from) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    } else {
      %b = arith.constant 40 : i64
      %cp = llvm.call @memcpy(%from, %cur, %b) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %q = func.call @supersede(%st, %e) : (!llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %q, ^start, ^full
  ^full:
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%enospc : i64)
  ^start:
    %t1 = llvm.getelementptr %to[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t2 = llvm.getelementptr %to[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %t3 = llvm.getelementptr %to[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %t4 = llvm.getelementptr %to[4] : (!llvm.ptr) -> !llvm.ptr, i64
    // A fill layer's placement stays the display (opacity still moves).
    %isfill = func.call @fills(%e) : (!llvm.ptr) -> i1
    %dw = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %dh = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    %c0f = arith.constant 0 : i64
    %ax = arith.select %isfill, %c0f, %x : i64
    %ay = arith.select %isfill, %c0f, %y : i64
    %aw = arith.select %isfill, %dw, %w : i64
    %ah = arith.select %isfill, %dh, %h : i64
    llvm.store %ax, %to : i64, !llvm.ptr
    llvm.store %ay, %t1 : i64, !llvm.ptr
    llvm.store %aw, %t2 : i64, !llvm.ptr
    llvm.store %ah, %t3 : i64, !llvm.ptr
    llvm.store %op, %t4 : i64, !llvm.ptr
    // Reduced motion: the placement at once, the opacity over
    // TH_MS_MICRO.
    %rg = llvm.mlir.addressof @comp_reduced : !llvm.ptr
    %rv = llvm.load %rg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %reduced = arith.cmpi ne, %rv, %c0 : i64
    scf.if %reduced {
      %b32 = arith.constant 32 : i64
      %cp = llvm.call @memcpy(%from, %to, %b32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %micro = layout.constant @TH_MS_MICRO
    %dur = arith.select %reduced, %micro, %ms : i64
    llvm.call @anim_start(%a, %from, %to, %k, %dur, %curve, %flags) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    layout.store %done, %a, @comp_anim::@done : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %a, @comp_anim::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %c1, %e, @comp_layer::@animating : i64, !llvm.ptr
    %b40 = arith.constant 40 : i64
    %cp2 = llvm.call @memcpy(%cur, %from, %b40) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = func.call @relayout(%st) : (!llvm.ptr) -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    func.call @request(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @compositor_layer_border(%sf: !llvm.ptr, %role: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %roles = layout.constant @TH_ROLES
    %r0 = arith.cmpi sge, %role, %c0 : i64
    %r1 = arith.cmpi slt, %role, %roles : i64
    %rok = arith.andi %r0, %r1 : i1
    cf.cond_br %rok, ^state, ^out(%einval : i64)
  ^state:
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enoent : i64), ^find
  ^find:
    %shownst = layout.constant @COMP_LAYER_SHOWN
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %at = func.call @find(%st, %sf, %shownst) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %at, %c0 : i64
    %r = scf.if %found -> (i64) {
      %e = func.call @entry(%st, %at) : (!llvm.ptr, i64) -> !llvm.ptr
      %nest6 = layout.addr %e, @comp_layer::@style : !llvm.ptr
      layout.store %role, %nest6, @comp_style::@border_color : i64, !llvm.ptr
      %x = func.call @relayout(%st) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %enoent : i64
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %found {
      func.call @request(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @compositor_layer_swap(%old: !llvm.ptr, %new: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %hn = llvm.icmp "ne" %new, %z : !llvm.ptr
    %diff = llvm.icmp "ne" %new, %old : !llvm.ptr
    %aok = arith.andi %hn, %diff : i1
    cf.cond_br %aok, ^state, ^out(%einval : i64)
  ^state:
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enoent : i64), ^kinds
  ^kinds:
    // Surface layers only: an image layer changes its image instead.
    %ho = func.call @is_handle(%st, %old) : (!llvm.ptr, !llvm.ptr) -> i1
    %hnew = func.call @is_handle(%st, %new) : (!llvm.ptr, !llvm.ptr) -> i1
    %hany = arith.ori %ho, %hnew : i1
    cf.cond_br %hany, ^out(%einval : i64), ^find
  ^find:
    %shownst = layout.constant @COMP_LAYER_SHOWN
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %at = func.call @find(%st, %old, %shownst) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %other = func.call @find(%st, %new, %m1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %at, %c0 : i64
    %taken = arith.cmpi sge, %other, %c0 : i64
    %err0 = arith.select %taken, %einval, %c0 : i64
    %err = arith.select %found, %err0, %enoent : i64
    %go = arith.cmpi eq, %err, %c0 : i64
    cf.cond_br %go, ^swap, ^fail(%err : i64)
  ^fail(%fe: i64):
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%fe : i64)
  ^swap:
    %e = func.call @entry(%st, %at) : (!llvm.ptr, i64) -> !llvm.ptr
    %nr0 = layout.load %st, @compositor::@nreports : !llvm.ptr -> i64
    %pending0 = arith.cmpi sgt, %nr0, %c0 : i64
    llvm.call @surf_retain(%new) : (!llvm.ptr) -> ()
    %fn = work.fn_addr @surface_notify
    llvm.call @surf_notify(%new, %fn, %st) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %prev = layout.load %e, @comp_layer::@old : !llvm.ptr -> !llvm.ptr
    %pending = llvm.icmp "ne" %prev, %z : !llvm.ptr
    scf.if %pending {
      // No frame since the last swap: its surface was never latched or
      // drawn (frames latch under this lock and take @old with it), so
      // it goes at once; @old stays the one the last frame showed.
      llvm.call @surf_notify(%old, %z, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @surf_release(%old) : (!llvm.ptr) -> ()
    } else {
      layout.store %old, %e, @comp_layer::@old : !llvm.ptr, !llvm.ptr
    }
    layout.store %new, %e, @comp_layer::@surf : !llvm.ptr, !llvm.ptr
    // The new surface's commits so far count for the pending reports.
    %nc = llvm.call @surf_committed(%new) : (!llvm.ptr) -> i64
    %nreq = arith.select %pending0, %nc, %c0 : i64
    layout.store %nreq, %e, @comp_layer::@req : i64, !llvm.ptr
    %r = func.call @relayout(%st) : (!llvm.ptr) -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    func.call @request(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @compositor_layer_state(%sf: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enoent : i64), ^find
  ^find:
    %shownst = layout.constant @COMP_LAYER_SHOWN
    %n5 = layout.constant @COMP_VALUES
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %at = func.call @find(%st, %sf, %shownst) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %at, %c0 : i64
    scf.if %found {
      %e = func.call @entry(%st, %at) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.for %i = %c0 to %n5 step %c1 : i64 {
        %v = layout.load %e, @comp_layer::@cur[%i] : !llvm.ptr -> i64
        %o = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %o : i64, !llvm.ptr
      }
      %an = layout.load %e, @comp_layer::@animating : !llvm.ptr -> i64
      %o5 = llvm.getelementptr %out[%n5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %an, %o5 : i64, !llvm.ptr
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %r = arith.select %found, %c0, %enoent : i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @compositor_image_layer_new(%img: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %noimg = llvm.icmp "eq" %img, %z : !llvm.ptr
    cf.cond_br %noimg, ^out(%z : !llvm.ptr), ^state
  ^state:
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%z : !llvm.ptr), ^find
  ^find:
    %freest = layout.constant @COMP_LAYER_FREE
    %idle = layout.constant @COMP_LAYER_IDLE
    %kimage = layout.constant @COMP_KIND_IMAGE
    %ssz = layout.size @comp_style
    %zb = arith.constant 0 : i8
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %spare = func.call @find(%st, %z, %freest) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %has = arith.cmpi sge, %spare, %c0 : i64
    %h = scf.if %has -> (!llvm.ptr) {
      %e = func.call @entry(%st, %spare) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @scene_image_retain(%img) : (!llvm.ptr) -> ()
      layout.store %e, %e, @comp_layer::@surf : !llvm.ptr, !llvm.ptr
      layout.store %idle, %e, @comp_layer::@state : i64, !llvm.ptr
      layout.store %kimage, %e, @comp_layer::@kind : i64, !llvm.ptr
      layout.store %img, %e, @comp_layer::@img : !llvm.ptr, !llvm.ptr
      layout.store %c0, %e, @comp_layer::@freed : i64, !llvm.ptr
      layout.store %c0, %e, @comp_layer::@animating : i64, !llvm.ptr
      layout.store %c0, %e, @comp_layer::@z : i64, !llvm.ptr
      layout.store %z, %e, @comp_layer::@old : !llvm.ptr, !llvm.ptr
      func.call @set_cur(%e, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %dst = layout.addr %e, @comp_layer::@style : !llvm.ptr
      %m = llvm.call @memset(%dst, %zb, %ssz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      scf.yield %e : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%h : !llvm.ptr)
  ^out(%res: !llvm.ptr):
    return %res : !llvm.ptr
  }

  func.func @compositor_image_layer_set(%h: !llvm.ptr, %img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %noimg = llvm.icmp "eq" %img, %z : !llvm.ptr
    cf.cond_br %noimg, ^out(%einval : i64), ^state
  ^state:
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%einval : i64), ^handle
  ^handle:
    %ish = func.call @is_handle(%st, %h) : (!llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %ish, ^set, ^out(%einval : i64)
  ^set:
    %freest = layout.constant @COMP_LAYER_FREE
    %shownst = layout.constant @COMP_LAYER_SHOWN
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %state = layout.load %h, @comp_layer::@state : !llvm.ptr -> i64
    %fr = layout.load %h, @comp_layer::@freed : !llvm.ptr -> i64
    %isfree = arith.cmpi eq, %state, %freest : i64
    %isfreed = arith.cmpi ne, %fr, %c0 : i64
    %gone = arith.ori %isfree, %isfreed : i1
    %shown = arith.cmpi eq, %state, %shownst : i64
    %r = scf.if %gone -> (i64) {
      scf.yield %enoent : i64
    } else {
      llvm.call @scene_image_retain(%img) : (!llvm.ptr) -> ()
      %old = layout.load %h, @comp_layer::@img : !llvm.ptr -> !llvm.ptr
      layout.store %img, %h, @comp_layer::@img : !llvm.ptr, !llvm.ptr
      // The block's image command takes the new image (damaging the
      // layer's rect) before the old one's reference goes.
      %x = scf.if %shown -> (i64) {
        %e = func.call @relayout(%st) : (!llvm.ptr) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %c0 : i64
      }
      llvm.call @scene_image_release(%old) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    // Shown implies live: a freed handle's entry is hiding or free.
    scf.if %shown {
      func.call @request(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @compositor_image_layer_free(%h: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out, ^handle
  ^handle:
    %ish = func.call @is_handle(%st, %h) : (!llvm.ptr, !llvm.ptr) -> i1
    cf.cond_br %ish, ^free, ^out
  ^free:
    %shownst = layout.constant @COMP_LAYER_SHOWN
    %hiding = layout.constant @COMP_LAYER_HIDING
    %idle = layout.constant @COMP_LAYER_IDLE
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %state = layout.load %h, @comp_layer::@state : !llvm.ptr -> i64
    %isidle = arith.cmpi eq, %state, %idle : i64
    %shown = arith.cmpi eq, %state, %shownst : i64
    %ishiding = arith.cmpi eq, %state, %hiding : i64
    scf.if %isidle {
      %im = layout.load %h, @comp_layer::@img : !llvm.ptr -> !llvm.ptr
      llvm.call @scene_image_release(%im) : (!llvm.ptr) -> ()
      func.call @entry_clear(%h) : (!llvm.ptr) -> ()
    }
    // A shown layer hides; the next frame's collect frees its entry.
    %later = arith.ori %shown, %ishiding : i1
    scf.if %later {
      layout.store %c1, %h, @comp_layer::@freed : i64, !llvm.ptr
      layout.store %hiding, %h, @comp_layer::@state : i64, !llvm.ptr
    }
    scf.if %shown {
      %e = func.call @relayout(%st) : (!llvm.ptr) -> i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @msg_layer_fail : !llvm.ptr
        func.call @print_failed(%m, %e) : (!llvm.ptr, i64) -> ()
      }
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %shown {
      func.call @request(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^out
  ^out:
    return
  }

  func.func @compositor_reduced_motion(%on: i64) {
    %c0 = arith.constant 0 : i64
    %rg = llvm.mlir.addressof @comp_reduced : !llvm.ptr
    %v = arith.cmpi ne, %on, %c0 : i64
    %w = arith.extui %v : i1 to i64
    llvm.store %w, %rg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  //===-- wallpaper and frost ---------------------------------------------===//

  func.func @compositor_wallpaper(%img: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %clear = llvm.icmp "eq" %img, %z : !llvm.ptr
    %ok = scf.if %clear -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %fmt = layout.load %img, @scene_image::@format : !llvm.ptr -> i64
      %argb = layout.constant @SCENE_IMAGE_ARGB
      %isargb = arith.cmpi eq, %fmt, %argb : i64
      scf.yield %isargb : i1
    }
    cf.cond_br %ok, ^state, ^out(%einval : i64)
  ^state:
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^set
  ^set:
    %c1 = arith.constant 1 : i64
    scf.if %clear {
    } else {
      llvm.call @scene_image_retain(%img) : (!llvm.ptr) -> ()
    }
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %old = layout.load %st, @compositor::@wall_src : !llvm.ptr -> !llvm.ptr
    layout.store %img, %st, @compositor::@wall_src : !llvm.ptr, !llvm.ptr
    func.call @bg_stale(%st) : (!llvm.ptr) -> ()
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%old) : (!llvm.ptr) -> ()
    func.call @request(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // The scheme changed (theme_listen, the caller's task): the layers'
  // colours are resolved again and the wallpaper and frost made again at
  // the next tick.
  func.func private @scheme_changed(%ctx: !llvm.ptr, %scheme: i64) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    %some = llvm.icmp "ne" %st, %z : !llvm.ptr
    scf.if %some {
      func.call @lock(%st) : (!llvm.ptr) -> ()
      func.call @bg_stale(%st) : (!llvm.ptr) -> ()
      %e = func.call @relayout(%st) : (!llvm.ptr) -> i64
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      %c0 = arith.constant 0 : i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @msg_layer_fail : !llvm.ptr
        func.call @print_failed(%m, %e) : (!llvm.ptr, i64) -> ()
      }
      func.call @request(%st) : (!llvm.ptr) -> ()
    }
    return
  }

  // Building the background (header): a failure prints
  //   compositor: wallpaper failed, error N
  // and leaves the previous images.
  // A change that calls for the wallpaper's display image and the frost
  // again (lock held): the loop starts a build at its next tick.
  func.func private @bg_stale(%st: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %g = layout.load %st, @compositor::@bg_gen : !llvm.ptr -> i64
    %g1 = arith.addi %g, %c1 : i64
    layout.store %g1, %st, @compositor::@bg_gen : i64, !llvm.ptr
    return
  }

  // At each tick (the loop, lock not held): when the background is stale
  // and no build runs, start one as a batch task (bg_main) on a snapshot
  // of its inputs.  The build never runs on the loop's interactive task,
  // so it delays no frame, and its parallel loops split into batch-class
  // work below interactive and I/O tasks.  A task that cannot start
  // leaves the old images (the error printed; the next change retries).
  func.func private @background(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %gen = layout.load %st, @compositor::@bg_gen : !llvm.ptr -> i64
    %built = layout.load %st, @compositor::@bg_built : !llvm.ptr -> i64
    %busy = layout.load %st, @compositor::@bg_busy : !llvm.ptr -> i64
    %stale = arith.cmpi ne, %gen, %built : i64
    %idle = arith.cmpi eq, %busy, %c0 : i64
    %go = arith.andi %stale, %idle : i1
    cf.cond_br %go, ^job, ^done(%c0 : i64)
  ^job:
    %jsz = layout.size @comp_bg_job
    %job = llvm.call @alloc(%jsz) : (i64) -> !llvm.ptr
    %nojob = llvm.icmp "eq" %job, %z : !llvm.ptr
    cf.cond_br %nojob, ^fail, ^spawn
  ^spawn:
    %src = layout.load %st, @compositor::@wall_src : !llvm.ptr -> !llvm.ptr
    %hassrc = llvm.icmp "ne" %src, %z : !llvm.ptr
    scf.if %hassrc {
      llvm.call @scene_image_retain(%src) : (!llvm.ptr) -> ()
    }
    %w = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %h = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    layout.store %st, %job, @comp_bg_job::@st : !llvm.ptr, !llvm.ptr
    layout.store %gen, %job, @comp_bg_job::@gen : i64, !llvm.ptr
    layout.store %src, %job, @comp_bg_job::@src : !llvm.ptr, !llvm.ptr
    layout.store %w, %job, @comp_bg_job::@w : i64, !llvm.ptr
    layout.store %h, %job, @comp_bg_job::@h : i64, !llvm.ptr
    layout.store %c1, %st, @compositor::@bg_busy : i64, !llvm.ptr
    %task = work.spawn @bg_main(%job) batch
    %notask = llvm.icmp "eq" %task, %z : !llvm.ptr
    cf.cond_br %notask, ^unspawn, ^detach(%task : !llvm.ptr)
  ^detach(%t: !llvm.ptr):
    // The build finishes on its own: nobody joins it.
    llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    cf.br ^done(%c0 : i64)
  ^unspawn:
    layout.store %c0, %st, @compositor::@bg_busy : i64, !llvm.ptr
    llvm.call @scene_image_release(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%job) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^fail:
    layout.store %gen, %st, @compositor::@bg_built : i64, !llvm.ptr
    cf.br ^done(%enomem : i64)
  ^done(%e: i64):
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %bad = arith.cmpi ne, %e, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_wall_fail : !llvm.ptr
      func.call @print_failed(%m, %e) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // The build task: the wallpaper's display image (render/frost.mlir
  // frost_wall, null without a wallpaper) and the frost (frost_make), then
  // under the lock, when no change came meanwhile, both go into the live
  // scene and the layers' frost commands; otherwise they are dropped and
  // the loop's next tick builds the newer generation.  Either way the
  // loop is woken for that tick.
  func.func private @bg_main(%job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %true_c = arith.constant true
    %wallid = layout.constant @COMP_CMD_WALL
    %groundr = layout.constant @TH_GROUND
    %tintr = layout.constant @TH_VIBRANCY
    %st = layout.load %job, @comp_bg_job::@st : !llvm.ptr -> !llvm.ptr
    %gen = layout.load %job, @comp_bg_job::@gen : !llvm.ptr -> i64
    %src = layout.load %job, @comp_bg_job::@src : !llvm.ptr -> !llvm.ptr
    %w = layout.load %job, @comp_bg_job::@w : !llvm.ptr -> i64
    %h = layout.load %job, @comp_bg_job::@h : !llvm.ptr -> i64
    llvm.call @free(%job) : (!llvm.ptr) -> ()
    %ground = func.call @theme_color(%groundr) : (i64) -> i64
    %tint = func.call @theme_color(%tintr) : (i64) -> i64
    %hassrc = llvm.icmp "ne" %src, %z : !llvm.ptr
    %wall = scf.if %hassrc -> (!llvm.ptr) {
      %x = llvm.call @frost_wall(%src, %w, %h, %ground) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
      llvm.call @scene_image_release(%src) : (!llvm.ptr) -> ()
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    %nowall = llvm.icmp "eq" %wall, %z : !llvm.ptr
    %wfail = arith.andi %nowall, %hassrc : i1
    %frost = scf.if %wfail -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %f = llvm.call @frost_make(%wall, %w, %h, %ground, %tint) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
      scf.yield %f : !llvm.ptr
    }
    %ffail = llvm.icmp "eq" %frost, %z : !llvm.ptr
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %cur = layout.load %st, @compositor::@bg_gen : !llvm.ptr -> i64
    %current = arith.cmpi eq, %cur, %gen : i64
    %made = arith.xori %ffail, %true_c : i1
    %ok = arith.andi %current, %made : i1
    %res:3 = scf.if %ok -> (!llvm.ptr, !llvm.ptr, i64) {
      %live = layout.load %st, @compositor::@live : !llvm.ptr -> !llvm.ptr
      %oldw = layout.load %st, @compositor::@wall : !llvm.ptr -> !llvm.ptr
      %oldf = layout.load %st, @compositor::@frost : !llvm.ptr -> !llvm.ptr
      layout.store %wall, %st, @compositor::@wall : !llvm.ptr, !llvm.ptr
      layout.store %frost, %st, @compositor::@frost : !llvm.ptr, !llvm.ptr
      %ww = arith.select %nowall, %c0, %w : i64
      %wh = arith.select %nowall, %c0, %h : i64
      %r1 = llvm.call @scene_set_image(%live, %wallid, %wall) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %r2 = llvm.call @scene_set_rect(%live, %wallid, %c0, %c0, %ww, %wh) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      llvm.call @scene_set_background(%live, %ground) : (!llvm.ptr, i64) -> ()
      %e = func.call @relayout(%st) : (!llvm.ptr) -> i64
      scf.yield %oldw, %oldf, %e : !llvm.ptr, !llvm.ptr, i64
    } else {
      scf.yield %wall, %frost, %c0 : !llvm.ptr, !llvm.ptr, i64
    }
    // A failed build of the current generation is not retried before the
    // next change.
    scf.if %current {
      layout.store %gen, %st, @compositor::@bg_built : i64, !llvm.ptr
    }
    layout.store %c0, %st, @compositor::@bg_busy : i64, !llvm.ptr
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%res#0) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%res#1) : (!llvm.ptr) -> ()
    %failed = arith.andi %current, %ffail : i1
    scf.if %failed {
      %m = llvm.mlir.addressof @msg_wall_fail : !llvm.ptr
      func.call @print_failed(%m, %enomem) : (!llvm.ptr, i64) -> ()
    }
    %lbad = arith.cmpi ne, %res#2, %c0 : i64
    scf.if %lbad {
      %m = llvm.mlir.addressof @msg_layer_fail : !llvm.ptr
      func.call @print_failed(%m, %res#2) : (!llvm.ptr, i64) -> ()
    }
    func.call @request(%st) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  //===-- scale and display listeners -------------------------------------===//

  // The display scale for a w x h display (header): display.scale=N, else
  // the EDID of scanout 0 (render/displayscale.mlir).
  func.func private @scale_of(%w: i64, %h: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c13 = arith.constant 13 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %key = llvm.mlir.addressof @k_scale : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %v = llvm.call @boot_arg(%key, %c13, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %v, %null : !llvm.ptr
    %arg = scf.if %has -> (i64) {
      %n = llvm.load %lenp : !llvm.ptr -> i64
      %a = llvm.call @display_scale_arg(%v, %n) : (!llvm.ptr, i64) -> i64
      scf.yield %a : i64
    } else {
      scf.yield %c0 : i64
    }
    %set = arith.cmpi sgt, %arg, %c0 : i64
    %r = scf.if %set -> (i64) {
      scf.yield %arg : i64
    } else {
      %e = llvm.call @gpu_edid() : () -> !llvm.ptr
      %el = llvm.call @gpu_edid_size() : () -> i64
      %s = llvm.call @display_scale(%e, %el, %w, %h) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  func.func @compositor_scale() -> i64 {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c1 : i64
    } else {
      %s = layout.load %st, @compositor::@scale atomic acquire : !llvm.ptr -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  func.func @compositor_display_listen(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enospc = arith.constant -28 : i64
    %max = layout.constant @COMP_LISTENERS
    %g = llvm.mlir.addressof @comp_listeners : !llvm.ptr
    %lk = llvm.mlir.addressof @comp_listen_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %n = llvm.load %g : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %max : i64
    %r = scf.if %full -> (i64) {
      scf.yield %enospc : i64
    } else {
      %fi = arith.addi %n, %c1 : i64
      %ci = arith.addi %fi, %max : i64
      %fp = llvm.getelementptr %g[%fi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cp = llvm.getelementptr %g[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %fv = llvm.ptrtoint %fn : !llvm.ptr to i64
      %cv = llvm.ptrtoint %ctx : !llvm.ptr to i64
      llvm.store %fv, %fp : i64, !llvm.ptr
      llvm.store %cv, %cp : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // The display listeners, in registration order (the loop, after a
  // display rebuild).
  func.func private @display_notify(%w: i64, %h: i64, %scale: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = layout.constant @COMP_LISTENERS
    %g = llvm.mlir.addressof @comp_listeners : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %fi = arith.addi %i, %c1 : i64
      %ci = arith.addi %fi, %max : i64
      %fp = llvm.getelementptr %g[%fi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cp = llvm.getelementptr %g[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %fv = llvm.load %fp : !llvm.ptr -> i64
      %cv = llvm.load %cp : !llvm.ptr -> i64
      %f = llvm.inttoptr %fv : i64 to !llvm.ptr
      %ctx = llvm.inttoptr %cv : i64 to !llvm.ptr
      llvm.call %f(%ctx, %w, %h, %scale) : !llvm.ptr, (!llvm.ptr, i64, i64, i64) -> ()
    }
    return
  }


  //===-- fullscreen ------------------------------------------------------===//

  // The centered rectangle of a w x h frame, clipped to the surfaces (the
  // loop owns the size: called by it, or under the lock).
  func.func private @fs_place(%st: !llvm.ptr, %w: i64, %h: i64) -> (i64, i64, i64, i64) {
    %c2 = arith.constant 2 : i64
    %sw = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %sh = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    %fw = arith.minsi %w, %sw : i64
    %fh = arith.minsi %h, %sh : i64
    %dx = arith.subi %sw, %fw : i64
    %dy = arith.subi %sh, %fh : i64
    %x = arith.divsi %dx, %c2 : i64
    %y = arith.divsi %dy, %c2 : i64
    return %x, %y, %fw, %fh : i64, i64, i64, i64
  }

  // Waits until no fullscreen frame is begun or pending (the last one was
  // flipped); whether fullscreen is still held.
  func.func private @fs_idle(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %fw = layout.addr %st, @compositor::@fs_wait : !llvm.ptr
    %held = scf.while (%go = %true) : (i1) -> i1 {
      llvm.call @wait_reset(%fw) : (!llvm.ptr) -> ()
      func.call @lock(%st) : (!llvm.ptr) -> ()
      %fs = layout.load %st, @compositor::@fs : !llvm.ptr -> i64
      %busy = layout.load %st, @compositor::@fs_busy : !llvm.ptr -> i64
      %pend = layout.load %st, @compositor::@fs_pending : !llvm.ptr -> i64
      func.call @unlock(%st) : (!llvm.ptr) -> ()
      %on = arith.cmpi ne, %fs, %c0 : i64
      %bp = arith.ori %busy, %pend : i64
      %idle = arith.cmpi eq, %bp, %c0 : i64
      %nidle = arith.xori %idle, %true : i1
      %more = arith.andi %on, %nidle : i1
      scf.if %more {
        %v = work.wait %fw
      }
      scf.condition(%more) %on : i1
    } do {
    ^bb0(%x: i1):
      scf.yield %x : i1
    }
    return %held : i1
  }

  func.func @compositor_fullscreen(%on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enodev = arith.constant -19 : i64
    %ebusy = arith.constant -16 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^which
  ^which:
    %want = arith.cmpi ne, %on, %c0 : i64
    cf.cond_br %want, ^acquire, ^release
  ^acquire:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %fs = layout.load %st, @compositor::@fs : !llvm.ptr -> i64
    %held = arith.cmpi ne, %fs, %c0 : i64
    scf.if %held {
    } else {
      layout.store %c1, %st, @compositor::@fs : i64, !llvm.ptr
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        layout.store %c0, %st, @compositor::@fs_clear[%i] : i64, !llvm.ptr
      }
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %ra = arith.select %held, %ebusy, %c0 : i64
    cf.br ^out(%ra : i64)
  ^release:
    // The last frame is flipped first; then the scene is composed again,
    // over everything.
    %was = func.call @fs_idle(%st) : (!llvm.ptr) -> i1
    cf.cond_br %was, ^off, ^out(%einval : i64)
  ^off:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    layout.store %c0, %st, @compositor::@fs : i64, !llvm.ptr
    layout.store %c1, %st, @compositor::@fs_exit : i64, !llvm.ptr
    %live = layout.load %st, @compositor::@live : !llvm.ptr -> !llvm.ptr
    %w = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %h = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    llvm.call @scene_damage(%live, %c0, %c0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    func.call @request(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @compositor_fullscreen_begin(%w: i64, %h: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %black = arith.constant 0xFF000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %sz = arith.andi %wp, %hp : i1
    %t1 = arith.constant true
    %some = arith.xori %none, %t1 : i1
    %okz = arith.andi %some, %sz : i1
    cf.cond_br %okz, ^wait, ^out(%z : !llvm.ptr)
  ^wait:
    %held = func.call @fs_idle(%st) : (!llvm.ptr) -> i1
    cf.cond_br %held, ^take, ^out(%z : !llvm.ptr)
  ^take:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %fi = func.call @front(%st) : (!llvm.ptr) -> i64
    %bi = arith.xori %fi, %c1 : i64
    %x, %y, %fw, %fh = func.call @fs_place(%st, %w, %h) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
    layout.store %x, %st, @compositor::@fs_rect[%c0] : i64, !llvm.ptr
    layout.store %y, %st, @compositor::@fs_rect[%c1] : i64, !llvm.ptr
    layout.store %fw, %st, @compositor::@fs_rect[%c2] : i64, !llvm.ptr
    layout.store %fh, %st, @compositor::@fs_rect[%c3] : i64, !llvm.ptr
    layout.store %c1, %st, @compositor::@fs_busy : i64, !llvm.ptr
    %b4 = arith.muli %bi, %c4 : i64
    %b41 = arith.addi %b4, %c1 : i64
    %b42 = arith.addi %b4, %c2 : i64
    %b43 = arith.addi %b4, %c3 : i64
    %kx = layout.load %st, @compositor::@fs_clear[%b4] : !llvm.ptr -> i64
    %ky = layout.load %st, @compositor::@fs_clear[%b41] : !llvm.ptr -> i64
    %kw = layout.load %st, @compositor::@fs_clear[%b42] : !llvm.ptr -> i64
    %kh = layout.load %st, @compositor::@fs_clear[%b43] : !llvm.ptr -> i64
    %ex = arith.cmpi eq, %kx, %x : i64
    %ey = arith.cmpi eq, %ky, %y : i64
    %ew = arith.cmpi eq, %kw, %fw : i64
    %eh = arith.cmpi eq, %kh, %fh : i64
    %e01 = arith.andi %ex, %ey : i1
    %e23 = arith.andi %ew, %eh : i1
    %same = arith.andi %e01, %e23 : i1
    %true = arith.constant true
    %bands = arith.xori %same, %true : i1
    %bw = arith.extui %bands : i1 to i64
    layout.store %bw, %st, @compositor::@fs_whole : i64, !llvm.ptr
    %sw = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %sh = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    // The back surface is the producer's until its commit: the loop
    // neither composes nor rebuilds the surfaces meanwhile.
    %cv = func.call @canvas_of(%st, %bi) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.if %bands {
      // Black around the frame: above, below, left and right.
      %ye = arith.addi %y, %fh : i64
      %below = arith.subi %sh, %ye : i64
      %xe = arith.addi %x, %fw : i64
      %right = arith.subi %sw, %xe : i64
      llvm.call @canvas_fill_rect(%cv, %c0, %c0, %sw, %y, %black) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      llvm.call @canvas_fill_rect(%cv, %c0, %ye, %sw, %below, %black) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      llvm.call @canvas_fill_rect(%cv, %c0, %y, %x, %fh, %black) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      llvm.call @canvas_fill_rect(%cv, %xe, %y, %right, %fh, %black) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    %px = layout.load %cv, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
    %stride = layout.load %cv, @canvas::@stride : !llvm.ptr -> i64
    %ro = arith.muli %y, %stride : i64
    %co = arith.muli %x, %c4 : i64
    %o = arith.addi %ro, %co : i64
    %origin = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fc = layout.addr %st, @compositor::@fs_canvas : !llvm.ptr
    llvm.call @canvas_init(%fc, %origin, %fw, %fh, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    cf.br ^out(%fc : !llvm.ptr)
  ^out(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @compositor_fullscreen_commit(%report: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^commit
  ^commit:
    %pix = layout.constant @COMP_FS_PIXELS
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %busy = layout.load %st, @compositor::@fs_busy : !llvm.ptr -> i64
    %begun = arith.cmpi ne, %busy, %c0 : i64
    scf.if %begun {
      layout.store %c0, %st, @compositor::@fs_busy : i64, !llvm.ptr
      layout.store %pix, %st, @compositor::@fs_pending : i64, !llvm.ptr
      layout.store %report, %st, @compositor::@fs_report : i64, !llvm.ptr
    }
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    cf.cond_br %begun, ^go, ^out(%einval : i64)
  ^go:
    func.call @request(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @compositor_fullscreen_image(%img: !llvm.ptr, %w: i64, %h: i64, %report: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %wp = arith.cmpi sgt, %w, %c0 : i64
    %hp = arith.cmpi sgt, %h, %c0 : i64
    %sz = arith.andi %wp, %hp : i1
    cf.cond_br %sz, ^state, ^out(%einval : i64)
  ^state:
    %st = func.call @state() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^wait
  ^wait:
    %held = func.call @fs_idle(%st) : (!llvm.ptr) -> i1
    cf.cond_br %held, ^queue, ^out(%einval : i64)
  ^queue:
    %kind = layout.constant @COMP_FS_IMAGE
    llvm.call @scene_image_retain(%img) : (!llvm.ptr) -> ()
    func.call @lock(%st) : (!llvm.ptr) -> ()
    layout.store %img, %st, @compositor::@fs_img : !llvm.ptr, !llvm.ptr
    layout.store %w, %st, @compositor::@fs_w : i64, !llvm.ptr
    layout.store %h, %st, @compositor::@fs_h : i64, !llvm.ptr
    layout.store %report, %st, @compositor::@fs_report : i64, !llvm.ptr
    layout.store %kind, %st, @compositor::@fs_pending : i64, !llvm.ptr
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    func.call @request(%st) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // A fullscreen frame at a tick (header): the pending producer frame is
  // put into the back surface (a pixels frame is there already; an image
  // frame is drawn by the GPU renderer straight into it, else by the CPU)
  // and flipped, without composing the scene.
  func.func private @fs_frame(%st: !llvm.ptr, %kind: i64, %img: !llvm.ptr, %rx: i64, %ry: i64, %rw: i64, %rh: i64, %whole: i64, %report: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i64
    %black = arith.constant 0xFF000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %true = arith.constant true
    %fi = func.call @front(%st) : (!llvm.ptr) -> i64
    %bi = arith.xori %fi, %c1 : i64
    %sw = layout.load %st, @compositor::@width : !llvm.ptr -> i64
    %sh = layout.load %st, @compositor::@height : !llvm.ptr -> i64
    %isimg = layout.constant @COMP_FS_IMAGE
    %image = arith.cmpi eq, %kind, %isimg : i64
    %bsurf = func.call @surface_of(%st, %bi) : (!llvm.ptr, i64) -> !llvm.ptr
    %cv = func.call @canvas_of(%st, %bi) : (!llvm.ptr, i64) -> !llvm.ptr
    %iw0 = layout.load %st, @compositor::@fs_w : !llvm.ptr -> i64
    %ih0 = layout.load %st, @compositor::@fs_h : !llvm.ptr -> i64
    %ix, %iy, %iw, %ih = func.call @fs_place(%st, %iw0, %ih0) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
    // An image frame: on the GPU straight into the back render target;
    // otherwise (no GPU renderer, or it failed) on the CPU into the back
    // surface's backing over black.
    %gr = layout.load %st, @compositor::@gpur : !llvm.ptr -> !llvm.ptr
    %hasg = llvm.icmp "ne" %gr, %z : !llvm.ptr
    %tryg = arith.andi %image, %hasg : i1
    %ongpu = scf.if %tryg -> (i1) {
      %g = llvm.call @gpur_draw_image(%gr, %bsurf, %img, %ix, %iy, %iw, %ih) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %gok = arith.cmpi eq, %g, %c0 : i64
      scf.yield %gok : i1
    } else {
      scf.yield %false : i1
    }
    %notg = arith.xori %ongpu, %true : i1
    %cpuimg = arith.andi %image, %notg : i1
    %drawn = scf.if %cpuimg -> (i64) {
      // Black, then the picture (its ARGB converted once, in parallel,
      // when planar) scaled into place: both row-band parallel loops
      // (render/canvas.mlir), so a fullscreen video frame drawn on the CPU
      // spreads over every CPU instead of the compositor task's.
      llvm.call @canvas_fill_rect(%cv, %c0, %c0, %sw, %sh, %black) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
      %have = llvm.icmp "ne" %px, %z : !llvm.ptr
      %enomem = arith.constant -12 : i64
      scf.if %have {
        %w = layout.load %img, @scene_image::@width : !llvm.ptr -> i64
        %h = layout.load %img, @scene_image::@height : !llvm.ptr -> i64
        llvm.call @canvas_draw_image(%cv, %px, %w, %h, %ix, %iy, %iw, %ih, %c255) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      }
      %d = arith.select %have, %c0, %enomem : i64
      scf.yield %d : i64
    } else {
      scf.yield %c0 : i64
    }
    // What goes to the host: a pixels frame's rectangle, or the whole
    // surface when its letterbox was painted or the CPU drew an image.
    %all = arith.cmpi ne, %whole, %c0 : i64
    %full = arith.ori %all, %cpuimg : i1
    %rects = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ux = arith.select %full, %c0, %rx : i64
    %uy = arith.select %full, %c0, %ry : i64
    %uw = arith.select %full, %sw, %rw : i64
    %uh = arith.select %full, %sh, %rh : i64
    llvm.store %ux, %rects : i64, !llvm.ptr
    %q1 = llvm.getelementptr %rects[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %q2 = llvm.getelementptr %rects[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %q3 = llvm.getelementptr %rects[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %uy, %q1 : i64, !llvm.ptr
    llvm.store %uw, %q2 : i64, !llvm.ptr
    llvm.store %uh, %q3 : i64, !llvm.ptr
    %rendered = arith.cmpi eq, %drawn, %c0 : i64
    %now = func.call @tick_time(%st) : (!llvm.ptr) -> i64
    %status, %switched = scf.if %rendered -> (i64, i1) {
      %ps, %on = func.call @flip(%st, %bi, %rects, %c1, %ongpu) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> (i64, i1)
      scf.yield %ps, %on : i64, i1
    } else {
      scf.yield %drawn, %false : i64, i1
    }
    %onw = arith.extui %ongpu : i1 to i64
    layout.store %onw, %st, @compositor::@gpu_last : i64, !llvm.ptr
    scf.if %switched {
      layout.store %bi, %st, @compositor::@front atomic release : i64, !llvm.ptr
    }
    // The letterbox the new front surface holds on the guest and the host
    // (unknown after a GPU frame: its backing is behind).
    %kx = arith.select %image, %ix, %rx : i64
    %ky = arith.select %image, %iy, %ry : i64
    %kw0 = arith.select %image, %iw, %rw : i64
    %kh = arith.select %image, %ih, %rh : i64
    %kw = arith.select %ongpu, %c0, %kw0 : i64
    %shown = arith.cmpi eq, %status, %c0 : i64
    func.call @lock(%st) : (!llvm.ptr) -> ()
    scf.if %switched {
      %b4 = arith.muli %bi, %c4 : i64
      %b41 = arith.addi %b4, %c1 : i64
      %b42 = arith.addi %b4, %c2 : i64
      %b43 = arith.addi %b4, %c3 : i64
      layout.store %kx, %st, @compositor::@fs_clear[%b4] : i64, !llvm.ptr
      layout.store %ky, %st, @compositor::@fs_clear[%b41] : i64, !llvm.ptr
      layout.store %kw, %st, @compositor::@fs_clear[%b42] : i64, !llvm.ptr
      layout.store %kh, %st, @compositor::@fs_clear[%b43] : i64, !llvm.ptr
    }
    scf.if %rendered {
      %np = layout.load %st, @compositor::@presents : !llvm.ptr -> i64
      %np1 = arith.addi %np, %c1 : i64
      layout.store %np1, %st, @compositor::@presents : i64, !llvm.ptr
      layout.store %now, %st, @compositor::@last_ns : i64, !llvm.ptr
    }
    scf.if %shown {
      %nb = layout.load %st, @compositor::@bypassed : !llvm.ptr -> i64
      %nb1 = arith.addi %nb, %c1 : i64
      layout.store %nb1, %st, @compositor::@bypassed : i64, !llvm.ptr
    } else {
      %f = layout.load %st, @compositor::@failures : !llvm.ptr -> i64
      %f1 = arith.addi %f, %c1 : i64
      layout.store %f1, %st, @compositor::@failures : i64, !llvm.ptr
    }
    layout.store %status, %st, @compositor::@last_status : i64, !llvm.ptr
    layout.store %c0, %st, @compositor::@fs_pending : i64, !llvm.ptr
    layout.store %z, %st, @compositor::@fs_img : !llvm.ptr, !llvm.ptr
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    scf.if %image {
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    }
    %rep = arith.cmpi ne, %report, %c0 : i64
    %doreport = arith.andi %rep, %shown : i1
    scf.if %doreport {
      %m = llvm.mlir.addressof @tag_fullscreen : !llvm.ptr
      func.call @report_frame(%st, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %fw = layout.addr %st, @compositor::@fs_wait : !llvm.ptr
    work.wake %fw, %c0
    return
  }

  //===-- observation -----------------------------------------------------===//

  func.func @compositor_stats(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %enodev = arith.constant -19 : i64
    %st = func.call @state() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %st, %none_z : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^read
  ^read:
    func.call @lock(%st) : (!llvm.ptr) -> ()
    %p = layout.load %st, @compositor::@presents : !llvm.ptr -> i64
    %mn = layout.load %st, @compositor::@min_gap : !llvm.ptr -> i64
    %mx = layout.load %st, @compositor::@max_gap : !llvm.ptr -> i64
    %f = layout.load %st, @compositor::@failures : !llvm.ptr -> i64
    %ls = layout.load %st, @compositor::@last_status : !llvm.ptr -> i64
    %byp = layout.load %st, @compositor::@bypassed : !llvm.ptr -> i64
    func.call @unlock(%st) : (!llvm.ptr) -> ()
    %c5 = arith.constant 5 : i64
    %_a885 = llvm.getelementptr %out[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %byp, %_a885 : i64, !llvm.ptr
    %_a880 = llvm.getelementptr %out[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %p, %_a880 : i64, !llvm.ptr
    %_a881 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %mn, %_a881 : i64, !llvm.ptr
    %_a882 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %mx, %_a882 : i64, !llvm.ptr
    %_a883 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %f, %_a883 : i64, !llvm.ptr
    %_a884 = llvm.getelementptr %out[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %ls, %_a884 : i64, !llvm.ptr
    cf.br ^out(%c0 : i64)
  ^out(%e: i64):
    return %e : i64
  }
}
