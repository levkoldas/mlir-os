// Video playback (spec 18.3, 18.4): media sources, container-independent
// tracks, and the concurrent disk / decode / graphics pipeline.
//
// Sources.  A media source (@msrc) reads byte ranges of an object through
// its read function; msrc_store binds one to a store object (obj_read,
// store/object.mlir), so demuxers read headers, indexes and units by
// offset instead of loading the whole file.  Playback reads the object
// once, front to back: msrc_store marks it a stream (store/hint.mlir: its
// chunks do not displace the chunk cache's working set) with a prefetch
// distance of @MSRC_PREFETCH chunks, so the disk stage finds the next units
// loading or loaded.
//   msrc_store(src, st, id) -> 0 | -ENOENT | -EINVAL | -ENOMEM   src: @msrc storage
//   msrc_read(src, off, buf, n) -> bytes | -errno
//
// Tracks.  video_open probes the first bytes (RIFF/AVI, GIF8, R0MV, an
// MPEG pack header 0x000001BA or sequence header 0x000001B3) and
// builds a @vtrack, the frame index every container reduces to: per frame
// its unit's offset and size in the source, presentation time, key frame
// and flags (VF_KEY 1, VF_REF 2, VF_DROP 4), plus codec private bytes and
// the PCM audio chunks.  AVI: avi_open's chunk index (media/avi.mlir);
// Motion JPEG frames are key and droppable; pts = ordinal * dwScale /
// dwRate (timeline_ticks_ns); audio pts from the stream byte position.
// GIF: the file has no index, so it is read once and walked
// (gif_anim_new); each frame's unit becomes a track frame (reference, key
// per gif_anim's rule), pts the running sum of timeline_gif_delay_ns, and
// the screen header (bytes before unit 0) the private bytes.  r0mv:
// r0mv_open (media/r0mv.mlir) reads the stored index.  MPEG-1:
// m1v_new (media/codec/mpeg1v.mlir) needs the whole stream alive, so the
// object is read once; the track keeps the video elementary stream
// (m1v_stream: the file itself or its demultiplexed video payload) and
// one unit per coded picture found by its picture start code (pts = coded
// index * the picture period of m1v_info, flags from picture_coding_type),
// which r0mv stores as is.  The codec table is
// the `codec` field: VK_MJPEG 1 (mjpeg_dht_inject, then
// jpeg_decode_tasks with max(1, (CPUs - 1) / K) bands, K frames being
// decoded in parallel already, or
// jpeg_decode_scaled's fused colour conversion and area scaling; intra
// only: any frame decodes alone) and VK_GIF 2 (gif_anim_decode_unit:
// the walk, LZW and palette expansion of the frame's own image block, out
// of order on any decoder; then gif_anim_compose onto the one canvas in
// frame order, then scale_area when scaling; test_gif_anim_ooo_bench,
// 8 frames of 320 x 240 noise, best of 3 per boot, 4 boots, 4 vCPUs
// pinned under SCHED_RR: one decoder in order 18.95 / 16.95 / 17.00 /
// 17.71 ms, all 8 units decoded at once then composed in order 8.35 /
// 5.06 / 4.98 / 7.58 ms, 2.3x-3.4x) and
// VK_MPEG1 3 (m1v_next in display order on one task, P and B pictures
// depending on references; then scale_area).
//   video_open(src, out) -> 0 | -EINVAL | -ENOMEM | read error  *out = trk
//   video_info(trk, out)   out = 8 x i64 {container (1 avi, 2 gif,
//       3 r0mv, 4 mpeg), codec, width, height, frames, duration ns, audio
//       chunks, loop count}
//   video_name(trk) -> "avi/mjpeg" | "gif" | "mpeg1" | "r0mv/mjpeg" |
//       "r0mv/gif" | "r0mv/mpeg1"
//   video_track_free(trk)
//
// Pipeline.  video_play(trk, src, out_w, out_h, rate, from, flags, present,
// ctx, stats) plays trk at out_w x out_h (decoders scale when that
// differs from the track's size) and `rate` times real time from
// media time `from` (the last frame at or before it, found by binary
// search over pts; decoding starts at that frame's key frame, the frames
// before it only rebuilding decoder state; timeline_seek), with
// concurrent tasks sharing a ring of S slots (@vslot), slot i mod S
// carrying frame i from its coded unit to its output pixels:
//   disk (io class)       reads unit i (msrc_read, one read per unit:
//                         chunks aligned to decode units) into the slot
//                         once frame i - S is retired, then wakes it
//   decoders (batch)      claim frames in order (atomic counter), wait for
//                         their unit and decode into the slot; K =
//                         min(CPUs - 1, frames, slots fitting
//                         VP_SLOT_BUDGET bytes) at least 1, completing out
//                         of order (GIF: each frame's image block decodes
//                         on its decoder's own gif_dec, then waits for its
//                         compose turn, @gturn: frame i composes after
//                         frame i - 1, and scales after passing the turn on)
//   presenter             takes frames strictly in order, sleeps until
//   (interactive)         each frame's deadline and calls present(ctx, px,
//                         out_w, out_h, frame) -> 0 | -errno (null: the
//                         display's video output, below), then retires
//                         the slot
//   MPEG-1 (batch)        replaces disk and decoders: assembles the stream
//                         (the track's copy, or r0mv's private bytes and
//                         units), then m1v_next into slot k (sequence k,
//                         holding the display index it reached and the
//                         pictures skipped on the way) once k - S is
//                         retired; the end of the stream marks a slot
//                         VS_END, which also tells the presenter which
//                         picture is the last
//   audio (io, optional)  with flags VP_AUDIO, PCM chunks and a sound device:
//                         writes the chunks to virtio-sound (snd_play_*,
//                         blocking when its 4 x 20 ms periods are queued)
//                         and reports the device position to the timeline,
//                         the master clock
// Queue sizes: S = K + 3: K frames in decode, one being presented and two
// of read-ahead that absorb disk and decode jitter (a decode taking up to
// two frame periods longer than usual still finds its unit read);
// dependencies need nothing more since MJPEG frames are independent, a
// GIF frame's only dependency (the canvas) is its compose turn, and
// MPEG-1 decodes in order on one task (the MPEG-1 decoder keeps its own
// three reference frames).  Memory S * (largest unit + 420 + out_w *
// out_h * 4) bytes plus, per GIF decoder, its gif_dec scratch (the image
// block's indices and words) and, when scaling, one track-size canvas
// copy (or one MPEG-1 picture).  Waits use one wait object per (slot,
// direction) with a single waiter each (decoder of that frame for its
// unit and its compose turn, presenter; disk on @freed), armed
// with the reset-recheck-wait protocol of sync/pipe.mlir, so no wake-up
// is lost.
// Timing: one timeline (media/timeline.mlir) maps pts to monotonic
// deadlines; it starts when the first presented frame is decoded
// (start-up latency is not lateness); its master is the audio device when
// audio plays, else monotonic.  When the presenter must wait for a frame
// whose unit has not even been read by its deadline, the disk is behind:
// the clock pauses until the frame is there (buffering, counted as a
// stall) instead of dropping everything after it; decode overload runs
// against a running clock and drops.  Frame dropping happens only where
// later decoding stays valid (spec 18.4): a frame whose successor's time
// has come is not shown; its decode is skipped too when it is droppable
// (MJPEG: every frame), while a reference frame (GIF) is still composited
// so the canvas stays right for the frames after it.  MPEG-1 drops through
// m1v_next's drop count, asked for the pictures whose successor's time has
// already come: B and D pictures are skipped undecoded, I and P pictures
// decoded (later pictures predict from them) but not colour-converted.
// The final frame is always shown.
// Planar playback (spec 18.3): with the display presenter (present null)
// and compositor_ycbcr_gpu() true when video_play starts, MJPEG and MPEG-1
// frames skip the CPU colour conversion and scaling: each decodes into a
// new track-size planar Y'CbCr scene image (scene_ycbcr_new;
// jpeg_decode_ycbcr, full range, or m1v_next_ycbcr, studio range) kept in
// the slot's @img, which the presenter hands to the video output (the
// GPU converts and scales it) and the slot releases when it retires.  An
// MJPEG frame jpeg_ycbcr_info rejects (-ENOTSUP: grayscale, RGB, CMYK,
// other sampling) takes the word path for that frame; GIF and a caller's
// present fn always get words.
// Windowed display playback (present null, no VP_FULLSCREEN): the
// presenter's context is a video output (media/videowin.mlir vwin_new at
// out_w x out_h): every presented frame, planar or a scene image of the
// words, replaces the image of one compositor image layer
// (compositor_image_layer_set), the content layer of a desktop window
// (or, without the desktop, a layer centred on the display); the window
// stays with the last frame after the playback, and closing it ends a
// playback still running with -ECANCELED.  After a playback without
// error the settled last frame is reported as "video: presented WxH
// sha256 <hex>" (compositor_report).
// Per planar frame O(w * h) sample copies instead of O(w * h + out_w *
// out_h) conversion and scaling work; memory per slot one planar image
// (w * h * (1 + 2 / (sx * sy)) bytes) in flight, and planar MPEG-1 slots
// carry no output words.
// Fullscreen playback (spec 16.5, 18.3): with flags VP_FULLSCREEN and the
// display presenter, the caller holding the display's fullscreen path
// (render/compositor.mlir compositor_fullscreen), frames bypass the
// scene: the decoders keep the track's size and each frame goes
// straight into the presentation surface that the compositor's next
// tick flips.  A planar picture (MJPEG, MPEG-1 with the GPU renderer) is
// handed to compositor_fullscreen_image, which draws it with the GPU's
// Y'CbCr pipeline directly into the back render target, scaled to
// out_w x out_h and centered on black; words (GIF, any codec on the CPU
// renderer) are scaled by the presenter with scale_area directly into
// the back surface's backing (compositor_fullscreen_begin gives the
// centered rectangle of it, rows the surface's stride apart;
// compositor_fullscreen_commit hands it back).  So no frame is copied
// into a scene image, composed or copied forward, and the area scaler's
// output is the scanout buffer itself.  The track's last picture is
// committed with its digest reported ("fullscreen: presented ...").
// A frame shown more than VP_LATE_NS (4 ms) after its deadline counts as
// late.
// stats (9 x i64): presented, dropped, late, maximum lateness ns, decodes
// skipped, last presented frame (-1 none), audio clock observations,
// decoders, stalls; presented + dropped counts every frame from the seek
// target on.  Returns 0, the first error (read, decode, present, -ENOMEM),
// or -EINVAL for a zero output size.  O(frames) scheduling work besides
// decoding and presenting.
// State: @vplayer, @vslot, @vtrack, @vframe, @msrc
// (guest/layout/player.mlir).
module {
  llvm.mlir.global internal constant @vn_avi("avi/mjpeg\00")
  llvm.mlir.global internal constant @vn_gif("gif\00")
  llvm.mlir.global internal constant @vn_r0mj("r0mv/mjpeg\00")
  llvm.mlir.global internal constant @vn_r0gif("r0mv/gif\00")
  llvm.mlir.global internal constant @vn_mpeg("mpeg1\00")
  llvm.mlir.global internal constant @vn_r0mpeg("r0mv/mpeg1\00")
  llvm.mlir.global internal constant @vg_riff("RIFF")
  llvm.mlir.global internal constant @vg_avi("AVI ")
  llvm.mlir.global internal constant @vg_gif("GIF8")
  llvm.mlir.global internal constant @vg_r0mv("R0MV")
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @tag_video("video\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_hint(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @scene_image_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  func.func private @vwin_new(i64, i64) -> !llvm.ptr
  func.func private @vwin_present(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @vwin_release(!llvm.ptr)
  llvm.func @compositor_ycbcr_gpu() -> i1
  llvm.func @compositor_fullscreen_image(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @compositor_fullscreen_begin(i64, i64) -> !llvm.ptr
  llvm.func @compositor_fullscreen_commit(i64) -> i64
  llvm.func @scene_ycbcr_new(i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @scale_area(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @jpeg_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @jpeg_decode_tasks(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @jpeg_decode_scaled(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @jpeg_ycbcr_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @jpeg_decode_ycbcr(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @snd_available() -> i1
  llvm.func @snd_play_open(i64, i64, i64, i64) -> i64
  llvm.func @snd_play_write(!llvm.ptr, i64) -> i64
  llvm.func @snd_play_stat(i64) -> i64
  llvm.func @snd_play_close() -> i64
  func.func private @gif_anim_new(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @gif_anim_info(!llvm.ptr, !llvm.ptr)
  func.func private @gif_anim_unit(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @gif_anim_decode_unit(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @gif_anim_compose(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @gif_dec_new() -> !llvm.ptr
  func.func private @gif_dec_free(!llvm.ptr)
  func.func private @gif_anim_free(!llvm.ptr)
  func.func private @avi_open(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @avi_info(!llvm.ptr, !llvm.ptr)
  func.func private @avi_frame(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @avi_audio(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @avi_close(!llvm.ptr)
  func.func private @mjpeg_dht_inject(!llvm.ptr, i64, i64) -> i64
  func.func private @r0mv_open(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @m1v_new(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @m1v_info(!llvm.ptr, !llvm.ptr)
  func.func private @m1v_next(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @m1v_next_ycbcr(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @m1v_stream(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @m1v_free(!llvm.ptr)
  func.func private @timeline_new(i64) -> !llvm.ptr
  func.func private @timeline_free(!llvm.ptr)
  func.func private @timeline_start(!llvm.ptr, i64)
  func.func private @timeline_pause(!llvm.ptr, i64)
  func.func private @timeline_seek(!llvm.ptr, i64, i64)
  func.func private @timeline_media_at(!llvm.ptr, i64) -> i64
  func.func private @timeline_set_rate(!llvm.ptr, f64, i64) -> i64
  func.func private @timeline_deadline(!llvm.ptr, i64) -> i64
  func.func private @timeline_audio_observe(!llvm.ptr, i64, i64) -> i64
  func.func private @timeline_stat(!llvm.ptr, i64) -> i64
  func.func private @timeline_ticks_ns(i64, i64, i64) -> i64
  func.func private @timeline_gif_delay_ns(i64) -> i64

  //===-- helpers -------------------------------------------------------===//

  func.func private @freep(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %is = llvm.icmp "eq" %p, %null : !llvm.ptr
    scf.if %is {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  func.func private @vf(%base: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @vframe
    %o = arith.muli %i, %sz : i64
    %e = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }
  // The 4 bytes at buf + off equal tag.
  func.func private @tag(%buf: !llvm.ptr, %off: i64, %t: !llvm.ptr) -> i1 {
    %c4 = arith.constant 4 : i64
    %z = arith.constant 0 : i32
    %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcmp(%p, %t, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e = arith.cmpi eq, %m, %z : i32
    return %e : i1
  }

  //===-- sources -------------------------------------------------------===//

  func.func @msrc_read(%src: !llvm.ptr, %off: i64, %buf: !llvm.ptr, %n: i64) -> i64 {
    %fn = layout.load %src, @msrc::@read : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %fn(%src, %off, %buf, %n) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func private @store_read(%src: !llvm.ptr, %off: i64, %buf: !llvm.ptr, %n: i64) -> i64 {
    %st = layout.load %src, @msrc::@obj : !llvm.ptr -> !llvm.ptr
    %id = layout.load %src, @msrc::@id : !llvm.ptr -> i64
    %r = llvm.call @obj_read(%st, %id, %off, %buf, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @msrc_store(%src: !llvm.ptr, %st: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %size = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %size, %c0 : i64
    scf.if %ok {
      %fn = work.fn_addr @store_read
      layout.store %fn, %src, @msrc::@read : !llvm.ptr, !llvm.ptr
      layout.store %size, %src, @msrc::@size : i64, !llvm.ptr
      layout.store %st, %src, @msrc::@obj : !llvm.ptr, !llvm.ptr
      layout.store %id, %src, @msrc::@id : i64, !llvm.ptr
    }
    %r = scf.if %ok -> (i64) {
      %c1 = arith.constant 1 : i64
      %ks = layout.constant @HINT_STREAM
      %kp = layout.constant @HINT_PREFETCH
      %kd = layout.constant @MSRC_PREFETCH
      %h1 = llvm.call @obj_hint(%st, %id, %ks, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      %h2 = llvm.call @obj_hint(%st, %id, %kp, %kd) : (!llvm.ptr, i64, i64, i64) -> i64
      %h = arith.minsi %h1, %h2 : i64
      scf.yield %h : i64
    } else {
      scf.yield %size : i64
    }
    return %r : i64
  }

  //===-- tracks --------------------------------------------------------===//

  func.func @video_track_free(%t: !llvm.ptr) {
    %f = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %p = layout.load %t, @vtrack::@priv : !llvm.ptr -> !llvm.ptr
    %a = layout.load %t, @vtrack::@audio : !llvm.ptr -> !llvm.ptr
    %es = layout.load %t, @vtrack::@stream : !llvm.ptr -> !llvm.ptr
    func.call @freep(%f) : (!llvm.ptr) -> ()
    func.call @freep(%p) : (!llvm.ptr) -> ()
    func.call @freep(%a) : (!llvm.ptr) -> ()
    func.call @freep(%es) : (!llvm.ptr) -> ()
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }

  // Allocates the track's frame (n) and audio (an) arrays; false when out
  // of memory (the track owns whatever was allocated).
  func.func private @arrays(%t: !llvm.ptr, %n: i64, %an: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %sz = layout.size @vframe
    %n1 = arith.maxui %n, %c1 : i64
    %a1 = arith.maxui %an, %c1 : i64
    %vb = arith.muli %n1, %sz : i64
    %ab = arith.muli %a1, %sz : i64
    %f = llvm.call @alloc_zeroed(%vb) : (i64) -> !llvm.ptr
    %a = llvm.call @alloc_zeroed(%ab) : (i64) -> !llvm.ptr
    layout.store %f, %t, @vtrack::@frames : !llvm.ptr, !llvm.ptr
    layout.store %a, %t, @vtrack::@audio : !llvm.ptr, !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %fo = llvm.icmp "ne" %f, %null : !llvm.ptr
    %ao = llvm.icmp "ne" %a, %null : !llvm.ptr
    %ok = arith.andi %fo, %ao : i1
    return %ok : i1
  }

  func.func private @set_frame(%f: !llvm.ptr, %off: i64, %size: i64, %pts: i64, %key: i64, %flags: i64) {
    layout.store %off, %f, @vframe::@off : i64, !llvm.ptr
    layout.store %size, %f, @vframe::@size : i64, !llvm.ptr
    layout.store %pts, %f, @vframe::@pts : i64, !llvm.ptr
    layout.store %key, %f, @vframe::@key : i64, !llvm.ptr
    layout.store %flags, %f, @vframe::@flags : i64, !llvm.ptr
    return
  }

  func.func private @open_avi(%src: !llvm.ptr, %t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %ap = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = func.call @avi_open(%src, %ap) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^index, ^ret(%r : i64)
  ^index:
    %a = llvm.load %ap : !llvm.ptr -> !llvm.ptr
    %info = llvm.alloca %c1 x !llvm.array<12 x i64> : (i64) -> !llvm.ptr
    func.call @avi_info(%a, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %w = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %n = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %scale = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %rate = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %an = func.call @ld(%info, %c5) : (!llvm.ptr, i64) -> i64
    %arate = func.call @ld(%info, %c6) : (!llvm.ptr, i64) -> i64
    %ach = func.call @ld(%info, %c7) : (!llvm.ptr, i64) -> i64
    %abits = func.call @ld(%info, %c8) : (!llvm.ptr, i64) -> i64
    %align = func.call @ld(%info, %c9) : (!llvm.ptr, i64) -> i64
    %mem = func.call @arrays(%t, %n, %an) : (!llvm.ptr, i64, i64) -> i1
    cf.cond_br %mem, ^fill, ^done(%enomem : i64)
  ^fill:
    %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %audio = layout.load %t, @vtrack::@audio : !llvm.ptr -> !llvm.ptr
    %e = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %kd = arith.constant 5 : i64        // VF_KEY | VF_DROP
    %vmax:2 = scf.for %i = %c0 to %n step %c1 iter_args(%mx = %c0, %lp = %c0) -> (i64, i64) : i64 {
      %rf = func.call @avi_frame(%a, %i, %e) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %off = func.call @ld(%e, %c0) : (!llvm.ptr, i64) -> i64
      %sz = func.call @ld(%e, %c1) : (!llvm.ptr, i64) -> i64
      %pts = func.call @ld(%e, %c2) : (!llvm.ptr, i64) -> i64
      %f = func.call @vf(%frames, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_frame(%f, %off, %sz, %pts, %i, %kd) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %m = arith.maxui %mx, %sz : i64
      scf.yield %m, %pts : i64, i64
    }
    %amax = scf.for %j = %c0 to %an step %c1 iter_args(%mx = %c0) -> (i64) : i64 {
      %ra = func.call @avi_audio(%a, %j, %e) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %off = func.call @ld(%e, %c0) : (!llvm.ptr, i64) -> i64
      %sz = func.call @ld(%e, %c1) : (!llvm.ptr, i64) -> i64
      %pos = func.call @ld(%e, %c2) : (!llvm.ptr, i64) -> i64
      %smp = arith.divui %pos, %align : i64
      %pts = func.call @timeline_ticks_ns(%smp, %c1, %arate) : (i64, i64, i64) -> i64
      %f = func.call @vf(%audio, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_frame(%f, %off, %sz, %pts, %j, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %m = arith.maxui %mx, %sz : i64
      scf.yield %m : i64
    }
    %period = func.call @timeline_ticks_ns(%c1, %scale, %rate) : (i64, i64, i64) -> i64
    %dur = arith.addi %vmax#1, %period : i64
    %one = arith.constant 1 : i64
    layout.store %one, %t, @vtrack::@container : i64, !llvm.ptr
    layout.store %one, %t, @vtrack::@codec : i64, !llvm.ptr
    layout.store %w, %t, @vtrack::@w : i64, !llvm.ptr
    layout.store %h, %t, @vtrack::@h : i64, !llvm.ptr
    layout.store %n, %t, @vtrack::@n : i64, !llvm.ptr
    layout.store %cm1, %t, @vtrack::@loop : i64, !llvm.ptr
    layout.store %dur, %t, @vtrack::@duration : i64, !llvm.ptr
    layout.store %vmax#0, %t, @vtrack::@max_unit : i64, !llvm.ptr
    layout.store %an, %t, @vtrack::@an : i64, !llvm.ptr
    layout.store %arate, %t, @vtrack::@arate : i64, !llvm.ptr
    layout.store %ach, %t, @vtrack::@ach : i64, !llvm.ptr
    layout.store %abits, %t, @vtrack::@abits : i64, !llvm.ptr
    layout.store %amax, %t, @vtrack::@max_achunk : i64, !llvm.ptr
    cf.br ^done(%c0 : i64)
  ^done(%x: i64):
    func.call @avi_close(%a) : (!llvm.ptr) -> ()
    cf.br ^ret(%x : i64)
  ^ret(%y: i64):
    return %y : i64
  }

  func.func private @open_gif(%src: !llvm.ptr, %t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.load %src, @msrc::@size : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %bnull = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %bnull, ^ret(%enomem : i64), ^read
  ^read:
    %r = func.call @msrc_read(%src, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %r, %size : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %re = arith.select %neg, %r, %eio : i64
    cf.cond_br %full, ^walk, ^free(%re : i64)
  ^walk:
    %a = func.call @gif_anim_new(%buf, %size) : (!llvm.ptr, i64) -> !llvm.ptr
    %anull = llvm.icmp "eq" %a, %null : !llvm.ptr
    cf.cond_br %anull, ^free(%einval : i64), ^info
  ^info:
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    func.call @gif_anim_info(%a, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %w = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %n = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %loop = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %some = arith.cmpi ugt, %n, %c0 : i64
    cf.cond_br %some, ^arrays, ^anim(%einval : i64)
  ^arrays:
    %mem = func.call @arrays(%t, %n, %c0) : (!llvm.ptr, i64, i64) -> i1
    %u = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ru = func.call @gif_anim_unit(%a, %c0, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %plen = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
    %priv = llvm.call @alloc(%plen) : (i64) -> !llvm.ptr
    layout.store %priv, %t, @vtrack::@priv : !llvm.ptr, !llvm.ptr
    %pok = llvm.icmp "ne" %priv, %null : !llvm.ptr
    %allok = arith.andi %mem, %pok : i1
    cf.cond_br %allok, ^fill, ^anim(%enomem : i64)
  ^fill:
    %m = llvm.call @memcpy(%priv, %buf, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %ref = arith.constant 2 : i64       // VF_REF
    %kref = arith.constant 3 : i64      // VF_KEY | VF_REF
    %s:3 = scf.for %i = %c0 to %n step %c1 iter_args(%pts = %c0, %key = %c0, %mx = %c0) -> (i64, i64, i64) : i64 {
      %rr = func.call @gif_anim_unit(%a, %i, %u) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %off = func.call @ld(%u, %c0) : (!llvm.ptr, i64) -> i64
      %len = func.call @ld(%u, %c1) : (!llvm.ptr, i64) -> i64
      %cs = func.call @ld(%u, %c2) : (!llvm.ptr, i64) -> i64
      %isk = func.call @ld(%u, %c3) : (!llvm.ptr, i64) -> i64
      %k = arith.cmpi ne, %isk, %c0 : i64
      %nkey = arith.select %k, %i, %key : i64
      %fl = arith.select %k, %kref, %ref : i64
      %f = func.call @vf(%frames, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_frame(%f, %off, %len, %pts, %nkey, %fl) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %d = func.call @timeline_gif_delay_ns(%cs) : (i64) -> i64
      %np = arith.addi %pts, %d : i64
      %nm = arith.maxui %mx, %len : i64
      scf.yield %np, %nkey, %nm : i64, i64, i64
    }
    %cm1 = arith.constant -1 : i64
    layout.store %c2, %t, @vtrack::@container : i64, !llvm.ptr
    layout.store %c2, %t, @vtrack::@codec : i64, !llvm.ptr
    layout.store %w, %t, @vtrack::@w : i64, !llvm.ptr
    layout.store %h, %t, @vtrack::@h : i64, !llvm.ptr
    layout.store %n, %t, @vtrack::@n : i64, !llvm.ptr
    layout.store %loop, %t, @vtrack::@loop : i64, !llvm.ptr
    layout.store %s#0, %t, @vtrack::@duration : i64, !llvm.ptr
    layout.store %s#2, %t, @vtrack::@max_unit : i64, !llvm.ptr
    layout.store %plen, %t, @vtrack::@priv_len : i64, !llvm.ptr
    cf.br ^anim(%c0 : i64)
  ^anim(%x: i64):
    func.call @gif_anim_free(%a) : (!llvm.ptr) -> ()
    cf.br ^free(%x : i64)
  ^free(%y: i64):
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^ret(%y : i64)
  ^ret(%z: i64):
    return %z : i64
  }

  // The first 4 bytes at p as a big-endian word.
  func.func private @be_word(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i32
    %b = llvm.intr.bswap(%v) : (i32) -> i32
    %r = arith.extui %b : i32 to i64
    return %r : i64
  }

  // Picture start codes (00 00 01 00, ISO/IEC 11172-2 2.4.2.5) of the
  // elementary stream es[0, len): their count; with frames, each picture's
  // record: offset, bytes up to the next picture (sequence and GOP headers
  // before a picture end the previous unit), pts = coded index * period,
  // flags by picture_coding_type (I key + reference, P reference, B
  // droppable, D key + droppable) and the latest I or D picture as key.
  // O(len).
  func.func private @pictures(%es: !llvm.ptr, %len: i64, %frames: !llvm.ptr, %period: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fill = llvm.icmp "ne" %frames, %null : !llvm.ptr
    %one = arith.constant 256 : i64
    %end = arith.subi %len, %c5 : i64
    %n = scf.for %i = %c0 to %end step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %es[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = func.call @be_word(%q) : (!llvm.ptr) -> i64
      %pic = arith.cmpi eq, %w, %one : i64
      %k1 = scf.if %pic -> (i64) {
        scf.if %fill {
          %f = func.call @vf(%frames, %k) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %i, %f, @vframe::@off : i64, !llvm.ptr
        }
        %x = arith.addi %k, %c1 : i64
        scf.yield %x : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %k1 : i64
    }
    scf.if %fill {
      %r = scf.for %j = %c0 to %n step %c1 iter_args(%key = %c0) -> (i64) : i64 {
        %f = func.call @vf(%frames, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %off = layout.load %f, @vframe::@off : !llvm.ptr -> i64
        %j1 = arith.addi %j, %c1 : i64
        %more = arith.cmpi ult, %j1, %n : i64
        %next = scf.if %more -> (i64) {
          %g = func.call @vf(%frames, %j1) : (!llvm.ptr, i64) -> !llvm.ptr
          %o = layout.load %g, @vframe::@off : !llvm.ptr -> i64
          scf.yield %o : i64
        } else {
          scf.yield %len : i64
        }
        %size = arith.subi %next, %off : i64
        %o5 = arith.addi %off, %c5 : i64
        %tq = llvm.getelementptr %es[%o5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %tb = llvm.load %tq : !llvm.ptr -> i8
        %t64 = arith.extui %tb : i8 to i64
        %ts = arith.shrui %t64, %c3 : i64
        %type = arith.andi %ts, %c7 : i64
        %isi = arith.cmpi eq, %type, %c1 : i64
        %isd = arith.cmpi eq, %type, %c4 : i64
        %c2 = arith.constant 2 : i64
        %isp = arith.cmpi eq, %type, %c2 : i64
        %intra = arith.ori %isi, %isd : i1
        %nkey = arith.select %intra, %j, %key : i64
        %fl_i = arith.constant 3 : i64
        %fl_d = arith.constant 5 : i64
        %fl_b = arith.constant 4 : i64
        %f1 = arith.select %isp, %c2, %fl_b : i64
        %f2 = arith.select %isd, %fl_d, %f1 : i64
        %fl = arith.select %isi, %fl_i, %f2 : i64
        %pts = arith.muli %j, %period : i64
        layout.store %size, %f, @vframe::@size : i64, !llvm.ptr
        layout.store %pts, %f, @vframe::@pts : i64, !llvm.ptr
        layout.store %nkey, %f, @vframe::@key : i64, !llvm.ptr
        layout.store %fl, %f, @vframe::@flags : i64, !llvm.ptr
        scf.yield %nkey : i64
      }
    }
    return %n : i64
  }

  // MPEG-1 (media/codec/mpeg1v.mlir): m1v_new needs the whole stream, so
  // the object is read once; the track keeps the video elementary stream
  // (m1v_stream) with one unit per picture.
  func.func private @open_mpeg(%src: !llvm.ptr, %t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.load %src, @msrc::@size : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %bnull = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %bnull, ^ret(%enomem : i64), ^read
  ^read:
    %r = func.call @msrc_read(%src, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %r, %size : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %re = arith.select %neg, %r, %eio : i64
    cf.cond_br %full, ^dec, ^free(%re : i64)
  ^dec:
    %d = func.call @m1v_new(%buf, %size) : (!llvm.ptr, i64) -> !llvm.ptr
    %dnull = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %dnull, ^free(%einval : i64), ^info
  ^info:
    %info = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    func.call @m1v_info(%d, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %w = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %period = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %es = func.call @m1v_stream(%d, %lp) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %elen = llvm.load %lp : !llvm.ptr -> i64
    %n = func.call @pictures(%es, %elen, %null, %period) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %some = arith.cmpi ugt, %n, %c0 : i64
    cf.cond_br %some, ^copy, ^m1v(%einval : i64)
  ^copy:
    %stream = llvm.call @alloc(%elen) : (i64) -> !llvm.ptr
    layout.store %stream, %t, @vtrack::@stream : !llvm.ptr, !llvm.ptr
    %mem = func.call @arrays(%t, %n, %c0) : (!llvm.ptr, i64, i64) -> i1
    %sok = llvm.icmp "ne" %stream, %null : !llvm.ptr
    %ok = arith.andi %mem, %sok : i1
    cf.cond_br %ok, ^index, ^m1v(%enomem : i64)
  ^index:
    %m = llvm.call @memcpy(%stream, %es, %elen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %n2 = func.call @pictures(%stream, %elen, %frames, %period) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // The stream before the first picture (sequence and GOP headers) is
    // the private bytes, so private bytes + units = the stream.
    %f0 = func.call @vf(%frames, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %plen = layout.load %f0, @vframe::@off : !llvm.ptr -> i64
    %p1 = arith.maxui %plen, %c1 : i64
    %priv = llvm.call @alloc(%p1) : (i64) -> !llvm.ptr
    layout.store %priv, %t, @vtrack::@priv : !llvm.ptr, !llvm.ptr
    %pok = llvm.icmp "ne" %priv, %null : !llvm.ptr
    cf.cond_br %pok, ^fill, ^m1v(%enomem : i64)
  ^fill:
    %mp = llvm.call @memcpy(%priv, %stream, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %mx = scf.for %j = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %f = func.call @vf(%frames, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
      %b = arith.maxui %a, %sz : i64
      scf.yield %b : i64
    }
    %dur = arith.muli %n, %period : i64
    %mpeg = arith.constant 4 : i64
    layout.store %mpeg, %t, @vtrack::@container : i64, !llvm.ptr
    layout.store %c3, %t, @vtrack::@codec : i64, !llvm.ptr
    layout.store %w, %t, @vtrack::@w : i64, !llvm.ptr
    layout.store %h, %t, @vtrack::@h : i64, !llvm.ptr
    layout.store %n, %t, @vtrack::@n : i64, !llvm.ptr
    layout.store %cm1, %t, @vtrack::@loop : i64, !llvm.ptr
    layout.store %dur, %t, @vtrack::@duration : i64, !llvm.ptr
    layout.store %mx, %t, @vtrack::@max_unit : i64, !llvm.ptr
    layout.store %plen, %t, @vtrack::@priv_len : i64, !llvm.ptr
    layout.store %elen, %t, @vtrack::@stream_len : i64, !llvm.ptr
    layout.store %period, %t, @vtrack::@period : i64, !llvm.ptr
    cf.br ^m1v(%c0 : i64)
  ^m1v(%x: i64):
    func.call @m1v_free(%d) : (!llvm.ptr) -> ()
    cf.br ^free(%x : i64)
  ^free(%y: i64):
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^ret(%y : i64)
  ^ret(%z: i64):
    return %z : i64
  }

  func.func @video_open(%src: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.load %src, @msrc::@size : !llvm.ptr -> i64
    %big = arith.cmpi uge, %size, %c12 : i64
    cf.cond_br %big, ^probe, ^ret(%einval : i64)
  ^probe:
    %hd = llvm.alloca %c12 x i8 : (i64) -> !llvm.ptr
    %r = func.call @msrc_read(%src, %c0, %hd, %c12) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %r, %c12 : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %re = arith.select %neg, %r, %eio : i64
    cf.cond_br %full, ^alloc, ^ret(%re : i64)
  ^alloc:
    %tsz = layout.size @vtrack
    %t = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
    %tn = llvm.icmp "eq" %t, %null : !llvm.ptr
    cf.cond_br %tn, ^ret(%enomem : i64), ^kind
  ^kind:
    %griff = llvm.mlir.addressof @vg_riff : !llvm.ptr
    %gavi = llvm.mlir.addressof @vg_avi : !llvm.ptr
    %ggif = llvm.mlir.addressof @vg_gif : !llvm.ptr
    %gr0 = llvm.mlir.addressof @vg_r0mv : !llvm.ptr
    %isr = func.call @tag(%hd, %c0, %griff) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isa = func.call @tag(%hd, %c8, %gavi) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %avi = arith.andi %isr, %isa : i1
    %gif = func.call @tag(%hd, %c0, %ggif) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r0 = func.call @tag(%hd, %c0, %gr0) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    // MPEG-1: a pack header (system stream) or a sequence header.
    %w0 = func.call @be_word(%hd) : (!llvm.ptr) -> i64
    %pack = arith.constant 442 : i64
    %seqh = arith.constant 435 : i64
    %isp = arith.cmpi eq, %w0, %pack : i64
    %iss = arith.cmpi eq, %w0, %seqh : i64
    %mpg = arith.ori %isp, %iss : i1
    cf.cond_br %avi, ^avi, ^notavi
  ^avi:
    %ra = func.call @open_avi(%src, %t) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^opened(%ra : i64)
  ^notavi:
    cf.cond_br %gif, ^gif, ^notgif
  ^gif:
    %rg = func.call @open_gif(%src, %t) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^opened(%rg : i64)
  ^notgif:
    cf.cond_br %r0, ^r0mv, ^notr0
  ^notr0:
    cf.cond_br %mpg, ^mpeg, ^opened(%einval : i64)
  ^mpeg:
    %rm = func.call @open_mpeg(%src, %t) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^opened(%rm : i64)
  ^r0mv:
    %rr = func.call @r0mv_open(%src, %t) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^opened(%rr : i64)
  ^opened(%x: i64):
    %ok = arith.cmpi eq, %x, %c0 : i64
    cf.cond_br %ok, ^give, ^drop
  ^give:
    llvm.store %t, %out : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^drop:
    func.call @video_track_free(%t) : (!llvm.ptr) -> ()
    cf.br ^ret(%x : i64)
  ^ret(%y: i64):
    return %y : i64
  }

  func.func @video_info(%t: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %ct = layout.load %t, @vtrack::@container : !llvm.ptr -> i64
    %cd = layout.load %t, @vtrack::@codec : !llvm.ptr -> i64
    %w = layout.load %t, @vtrack::@w : !llvm.ptr -> i64
    %h = layout.load %t, @vtrack::@h : !llvm.ptr -> i64
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %d = layout.load %t, @vtrack::@duration : !llvm.ptr -> i64
    %an = layout.load %t, @vtrack::@an : !llvm.ptr -> i64
    %lp = layout.load %t, @vtrack::@loop : !llvm.ptr -> i64
    func.call @st(%out, %c0, %ct) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %cd) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c2, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c3, %h) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c4, %n) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c5, %d) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c6, %an) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c7, %lp) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @video_name(%t: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ct = layout.load %t, @vtrack::@container : !llvm.ptr -> i64
    %cd = layout.load %t, @vtrack::@codec : !llvm.ptr -> i64
    %avi = llvm.mlir.addressof @vn_avi : !llvm.ptr
    %gif = llvm.mlir.addressof @vn_gif : !llvm.ptr
    %rmj = llvm.mlir.addressof @vn_r0mj : !llvm.ptr
    %rgf = llvm.mlir.addressof @vn_r0gif : !llvm.ptr
    %mp = llvm.mlir.addressof @vn_mpeg : !llvm.ptr
    %rmp = llvm.mlir.addressof @vn_r0mpeg : !llvm.ptr
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %isavi = arith.cmpi eq, %ct, %c1 : i64
    %isgif = arith.cmpi eq, %ct, %c2 : i64
    %ismpg = arith.cmpi eq, %ct, %c4 : i64
    %cgif = arith.cmpi eq, %cd, %c2 : i64
    %cmpg = arith.cmpi eq, %cd, %c3 : i64
    %r0a = arith.select %cgif, %rgf, %rmj : !llvm.ptr
    %r0 = arith.select %cmpg, %rmp, %r0a : !llvm.ptr
    %r1 = arith.select %isgif, %gif, %r0 : !llvm.ptr
    %r2 = arith.select %ismpg, %mp, %r1 : !llvm.ptr
    %r = arith.select %isavi, %avi, %r2 : !llvm.ptr
    return %r : !llvm.ptr
  }

  //===-- pipeline: slots and waits -------------------------------------===//

  func.func private @slot(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %s = layout.load %p, @vplayer::@nslots : !llvm.ptr -> i64
    %base = layout.load %p, @vplayer::@slots : !llvm.ptr -> !llvm.ptr
    %k = arith.remui %i, %s : i64
    %sz = layout.size @vslot
    %o = arith.muli %k, %sz : i64
    %e = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }

  func.func private @stopped(%p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %s = layout.load %p, @vplayer::@stop atomic acquire : !llvm.ptr -> i64
    %r = arith.cmpi ne, %s, %c0 : i64
    return %r : i1
  }

  // Wakes every wait object of the playback (after a stop).
  func.func private @wake_all(%p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fr = layout.addr %p, @vplayer::@freed : !llvm.ptr
    work.wake %fr, %c0
    %sw = layout.addr %p, @vplayer::@started : !llvm.ptr
    work.wake %sw, %c0
    %n = layout.load %p, @vplayer::@nslots : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %s = func.call @slot(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %rd = layout.addr %s, @vslot::@readable : !llvm.ptr
      %dc = layout.addr %s, @vslot::@decoded : !llvm.ptr
      %tw = layout.addr %s, @vslot::@turn : !llvm.ptr
      work.wake %rd, %c0
      work.wake %dc, %c0
      work.wake %tw, %c0
    }
    return
  }

  // Records the first error and stops the playback.
  func.func private @fail(%p: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ep = layout.addr %p, @vplayer::@err : !llvm.ptr
    %pair = llvm.cmpxchg %ep, %c0, %e acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    layout.store %c1, %p, @vplayer::@stop atomic release : i64, !llvm.ptr
    func.call @wake_all(%p) : (!llvm.ptr) -> ()
    return
  }

  // Whether slot s holds frame i in a state the waiter wants: `decoded`
  // false wants the unit read (VS_READ 1) or failed (4); true wants a
  // finished decode (2 skipped/done 3, failed 4).
  func.func private @slot_ready(%s: !llvm.ptr, %i: i64, %decoded: i1) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %st = layout.load %s, @vslot::@state atomic acquire : !llvm.ptr -> i64
    %fr = layout.load %s, @vslot::@frame atomic monotonic : !llvm.ptr -> i64
    %mine = arith.cmpi eq, %fr, %i : i64
    %rd = arith.cmpi eq, %st, %c1 : i64
    %bad = arith.cmpi eq, %st, %c4 : i64
    %want_r = arith.ori %rd, %bad : i1
    %want_d = arith.cmpi uge, %st, %c2 : i64
    %want = arith.select %decoded, %want_d, %want_r : i1
    %r = arith.andi %mine, %want : i1
    return %r : i1
  }

  // Blocks until slot s is ready for frame i (slot_ready); false when the
  // playback stopped instead.  One waiter per object: reset, re-check,
  // wait (sync/pipe.mlir's protocol).
  func.func private @slot_wait(%p: !llvm.ptr, %s: !llvm.ptr, %i: i64, %decoded: i1) -> i1 {
    %rdw = layout.addr %s, @vslot::@readable : !llvm.ptr
    %dcw = layout.addr %s, @vslot::@decoded : !llvm.ptr
    %w = arith.select %decoded, %dcw, %rdw : !llvm.ptr
    %r = scf.while : () -> i1 {
      %ready = func.call @slot_ready(%s, %i, %decoded) : (!llvm.ptr, i64, i1) -> i1
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %end = arith.ori %ready, %stop : i1
      %true_c = arith.constant true
      %go = arith.xori %end, %true_c : i1
      scf.condition(%go) %ready : i1
    } do {
    ^bb0(%x: i1):
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %ready = func.call @slot_ready(%s, %i, %decoded) : (!llvm.ptr, i64, i1) -> i1
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %end = arith.ori %ready, %stop : i1
      scf.if %end {
      } else {
        %v = work.wait %w
      }
      scf.yield
    }
    return %r : i1
  }

  //===-- pipeline: tasks -----------------------------------------------===//

  // Disk: unit i into slot i mod S once frame i - S is retired.
  func.func private @disk_task(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eio = arith.constant -5 : i64
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %src = layout.load %p, @vplayer::@src : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %ns = layout.load %p, @vplayer::@nslots : !llvm.ptr -> i64
    %fw = layout.addr %p, @vplayer::@freed : !llvm.ptr
    %start = layout.load %p, @vplayer::@start : !llvm.ptr -> i64
    %res = scf.while (%i = %start) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %n : i64
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %tr = arith.constant true
      %live = arith.xori %stop, %tr : i1
      %go = arith.andi %more, %live : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      // Room: i < retired + S.
      scf.while : () -> () {
        %ret = layout.load %p, @vplayer::@retired atomic acquire : !llvm.ptr -> i64
        %lim = arith.addi %ret, %ns : i64
        %room = arith.cmpi ult, %i, %lim : i64
        %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
        %end = arith.ori %room, %stop : i1
        %tr = arith.constant true
        %go = arith.xori %end, %tr : i1
        scf.condition(%go)
      } do {
        llvm.call @wait_reset(%fw) : (!llvm.ptr) -> ()
        %ret = layout.load %p, @vplayer::@retired atomic acquire : !llvm.ptr -> i64
        %lim = arith.addi %ret, %ns : i64
        %room = arith.cmpi ult, %i, %lim : i64
        %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
        %end = arith.ori %room, %stop : i1
        scf.if %end {
        } else {
          %v = work.wait %fw
        }
        scf.yield
      }
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      scf.if %stop {
      } else {
        %s = func.call @slot(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %f = func.call @vf(%frames, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %off = layout.load %f, @vframe::@off : !llvm.ptr -> i64
        %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
        %coded = layout.load %s, @vslot::@coded : !llvm.ptr -> !llvm.ptr
        %r = func.call @msrc_read(%src, %off, %coded, %sz) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %r, %sz : i64
        layout.store %sz, %s, @vslot::@len : i64, !llvm.ptr
        layout.store %i, %s, @vslot::@frame atomic monotonic : i64, !llvm.ptr
        %c4 = arith.constant 4 : i64
        %state = arith.select %ok, %c1, %c4 : i64
        layout.store %state, %s, @vslot::@state atomic release : i64, !llvm.ptr
        %rd = layout.addr %s, @vslot::@readable : !llvm.ptr
        work.wake %rd, %c0
        scf.if %ok {
        } else {
          %neg = arith.cmpi slt, %r, %c0 : i64
          %e = arith.select %neg, %r, %eio : i64
          func.call @fail(%p, %e) : (!llvm.ptr, i64) -> ()
        }
      }
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return %c0 : i64
  }

  // Decodes the unit in slot s into out (null: composite only, GIF);
  // scratch holds a track-size frame when a GIF's output is scaled.  In
  // planar playback an MJPEG frame jpeg_ycbcr_info accepts decodes instead
  // into a new track-size planar scene image left in the slot's @img (the
  // GPU scales it); one it rejects (-ENOTSUP: grayscale, RGB, CMYK, other
  // sampling) decodes into out as usual.  A GIF frame (i, in slot s)
  // decodes its image block into the decoder's own gif_dec, then composes
  // onto the canvas at its turn (frame i after frame i - 1: @turn_wait,
  // @turn_pass) and scales after passing the turn on.
  func.func private @decode(%p: !llvm.ptr, %s: !llvm.ptr, %i: i64, %out: !llvm.ptr, %scratch: !llvm.ptr,
                            %gdec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %enotsup = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fsz = layout.size @ycbcr
    %frame = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %yi = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %codec = layout.load %t, @vtrack::@codec : !llvm.ptr -> i64
    %w = layout.load %t, @vtrack::@w : !llvm.ptr -> i64
    %h = layout.load %t, @vtrack::@h : !llvm.ptr -> i64
    %ow = layout.load %p, @vplayer::@out_w : !llvm.ptr -> i64
    %oh = layout.load %p, @vplayer::@out_h : !llvm.ptr -> i64
    %coded = layout.load %s, @vslot::@coded : !llvm.ptr -> !llvm.ptr
    %len = layout.load %s, @vslot::@len : !llvm.ptr -> i64
    %sw = arith.cmpi ne, %ow, %w : i64
    %sh = arith.cmpi ne, %oh, %h : i64
    %scale = arith.ori %sw, %sh : i1
    %hasout = llvm.icmp "ne" %out, %null : !llvm.ptr
    %dst0 = arith.select %scale, %scratch, %out : !llvm.ptr
    %dst = arith.select %hasout, %dst0, %null : !llvm.ptr
    %ismj = arith.cmpi eq, %codec, %c1 : i64
    cf.cond_br %ismj, ^mjpeg, ^gif
  ^mjpeg:
    %cap = layout.load %p, @vplayer::@unit_cap : !llvm.ptr -> i64
    %l2 = func.call @mjpeg_dht_inject(%coded, %len, %cap) : (!llvm.ptr, i64, i64) -> i64
    %lok = arith.cmpi sge, %l2, %c0 : i64
    cf.cond_br %lok, ^jinfo, ^ret(%l2 : i64)
  ^jinfo:
    %info = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %ri = llvm.call @jpeg_info(%coded, %l2, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %jw = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %jh = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %iok = arith.cmpi eq, %ri, %c0 : i64
    %wok = arith.cmpi eq, %jw, %w : i64
    %hok = arith.cmpi eq, %jh, %h : i64
    %d0 = arith.andi %iok, %wok : i1
    %dims = arith.andi %d0, %hok : i1
    cf.cond_br %dims, ^jmode, ^ret(%einval : i64)
  ^jmode:
    %pl = layout.load %p, @vplayer::@planar : !llvm.ptr -> i64
    %plon = arith.cmpi ne, %pl, %c0 : i64
    %pgo = arith.andi %plon, %hasout : i1
    cf.cond_br %pgo, ^jycc, ^jdec
  ^jycc:
    %ry = llvm.call @jpeg_ycbcr_info(%coded, %l2, %yi) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %yok = arith.cmpi eq, %ry, %c0 : i64
    %unsup = arith.cmpi eq, %ry, %enotsup : i64
    cf.cond_br %yok, ^jplanes, ^jno
  ^jno:
    cf.cond_br %unsup, ^jdec, ^ret(%ry : i64)
  ^jplanes:
    %ysx = func.call @ld(%yi, %c2) : (!llvm.ptr, i64) -> i64
    %ysy = func.call @ld(%yi, %c3) : (!llvm.ptr, i64) -> i64
    %full = layout.constant @YCBCR_FULL
    %img = llvm.call @scene_ycbcr_new(%w, %h, %ysx, %ysy, %full, %frame) : (i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %inull = llvm.icmp "eq" %img, %null : !llvm.ptr
    cf.cond_br %inull, ^ret(%enomem : i64), ^jfill
  ^jfill:
    %rp = llvm.call @jpeg_decode_ycbcr(%coded, %l2, %frame, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %pok = arith.cmpi eq, %rp, %c0 : i64
    scf.if %pok {
      layout.store %img, %s, @vslot::@img : !llvm.ptr, !llvm.ptr
    } else {
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%rp : i64)
  ^jdec:
    // At the output size: jpeg_decode_tasks with the player's per-frame
    // band limit (the frames already run in parallel), or jpeg_decode_scaled's fused colour conversion
    // and area scaling with no track-size intermediate.
    %n = arith.muli %w, %h : i64
    %on = arith.muli %ow, %oh : i64
    %c1t = layout.load %p, @vplayer::@bands : !llvm.ptr -> i64
    %rj = scf.if %scale -> (i64) {
      %v = llvm.call @jpeg_decode_scaled(%coded, %l2, %out, %ow, %oh) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    } else {
      %v = llvm.call @jpeg_decode_tasks(%coded, %l2, %out, %n, %c1t) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    }
    %want = arith.select %scale, %on, %n : i64
    %jok = arith.cmpi eq, %rj, %want : i64
    %jneg = arith.cmpi slt, %rj, %c0 : i64
    %je = arith.select %jneg, %rj, %einval : i64
    %jr = arith.select %jok, %c0, %je : i64
    cf.br ^ret(%jr : i64)
  ^gif:
    %a = layout.load %p, @vplayer::@anim : !llvm.ptr -> !llvm.ptr
    %rd = func.call @gif_anim_decode_unit(%a, %coded, %len, %gdec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %turn = func.call @turn_wait(%p, %s, %i) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %dok = arith.cmpi eq, %rd, %c0 : i64
    %compose = arith.andi %turn, %dok : i1
    scf.if %compose {
      %dl = func.call @gif_anim_compose(%a, %gdec, %dst) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    }
    func.call @turn_pass(%p, %i) : (!llvm.ptr, i64) -> ()
    cf.cond_br %dok, ^scale, ^ret(%rd : i64)
  ^scale:
    %rescale = arith.andi %scale, %hasout : i1
    %rs = scf.if %rescale -> (i64) {
      %c4_row = arith.constant 4 : i64
      %row_bytes = arith.muli %ow, %c4_row : i64
      %k = llvm.call @scale_area(%scratch, %w, %h, %out, %row_bytes, %ow, %oh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      %kneg = arith.cmpi slt, %k, %c0 : i64
      %v = arith.select %kneg, %k, %c0 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    cf.br ^ret(%rs : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Blocks until frame i may compose (@gturn = i); false when the
  // playback stopped instead.  Its decoder is the slot's one turn waiter.
  func.func private @turn_wait(%p: !llvm.ptr, %s: !llvm.ptr, %i: i64) -> i1 {
    %w = layout.addr %s, @vslot::@turn : !llvm.ptr
    %gt = layout.addr %p, @vplayer::@gturn : !llvm.ptr
    %r = scf.while : () -> i1 {
      %cur = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %cur, %i : i64
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %end = arith.ori %mine, %stop : i1
      %true_c = arith.constant true
      %go = arith.xori %end, %true_c : i1
      scf.condition(%go) %mine : i1
    } do {
    ^bb0(%x: i1):
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %cur = llvm.load %gt atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %cur, %i : i64
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %end = arith.ori %mine, %stop : i1
      scf.if %end {
      } else {
        %v = work.wait %w
      }
      scf.yield
    }
    return %r : i1
  }

  // Frame i composed (or failed): frame i + 1's turn, waking its decoder.
  func.func private @turn_pass(%p: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %i1 = arith.addi %i, %c1 : i64
    %gt = layout.addr %p, @vplayer::@gturn : !llvm.ptr
    llvm.store %i1, %gt atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %s1 = func.call @slot(%p, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = layout.addr %s1, @vslot::@turn : !llvm.ptr
    work.wake %w, %c0
    return
  }

  // Deadline of frame i + 1 (the end of frame i's display interval);
  // INT64_MAX for the last frame, which is always shown.
  func.func private @next_deadline(%p: !llvm.ptr, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %never = arith.constant 9223372036854775807 : i64
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %i1 = arith.addi %i, %c1 : i64
    %more = arith.cmpi ult, %i1, %n : i64
    %r = scf.if %more -> (i64) {
      %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
      %f = func.call @vf(%frames, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
      %pts = layout.load %f, @vframe::@pts : !llvm.ptr -> i64
      %tl = layout.load %p, @vplayer::@tl : !llvm.ptr -> !llvm.ptr
      %d = func.call @timeline_deadline(%tl, %pts) : (!llvm.ptr, i64) -> i64
      scf.yield %d : i64
    } else {
      scf.yield %never : i64
    }
    return %r : i64
  }

  func.func private @decode_task(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %w = layout.load %t, @vtrack::@w : !llvm.ptr -> i64
    %h = layout.load %t, @vtrack::@h : !llvm.ptr -> i64
    %ow = layout.load %p, @vplayer::@out_w : !llvm.ptr -> i64
    %oh = layout.load %p, @vplayer::@out_h : !llvm.ptr -> i64
    %sw = arith.cmpi ne, %ow, %w : i64
    %sh = arith.cmpi ne, %oh, %h : i64
    %scale = arith.ori %sw, %sh : i1
    // GIF: the decoder's own gif_dec, and a track-size canvas copy to
    // scale from when scaling (MJPEG scales inside jpeg_decode_scaled).
    %codec = layout.load %t, @vtrack::@codec : !llvm.ptr -> i64
    %c2g = arith.constant 2 : i64
    %isgif = arith.cmpi eq, %codec, %c2g : i64
    %gscale = arith.andi %scale, %isgif : i1
    %scratch = scf.if %gscale -> (!llvm.ptr) {
      %px = arith.muli %w, %h : i64
      %c4b = arith.constant 4 : i64
      %b = arith.muli %px, %c4b : i64
      %q = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
      scf.yield %q : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %gdec = scf.if %isgif -> (!llvm.ptr) {
      %d = func.call @gif_dec_new() : () -> !llvm.ptr
      scf.yield %d : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %snull = llvm.icmp "eq" %scratch, %null : !llvm.ptr
    %dnull = llvm.icmp "eq" %gdec, %null : !llvm.ptr
    %oom0 = arith.andi %gscale, %snull : i1
    %oom1 = arith.andi %isgif, %dnull : i1
    %oom = arith.ori %oom0, %oom1 : i1
    scf.if %oom {
      func.call @fail(%p, %enomem) : (!llvm.ptr, i64) -> ()
    }
    %claim = layout.addr %p, @vplayer::@claim : !llvm.ptr
    %skipped = layout.addr %p, @vplayer::@stat[%c4] : !llvm.ptr
    %last = arith.subi %n, %c1 : i64
    scf.while : () -> () {
      %i = llvm.atomicrmw add %claim, %c1 acq_rel : !llvm.ptr, i64
      %more = arith.cmpi ult, %i, %n : i64
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %tr = arith.constant true
      %live = arith.xori %stop, %tr : i1
      %go0 = arith.andi %more, %live : i1
      %s = func.call @slot(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ready = scf.if %go0 -> (i1) {
        %r = func.call @slot_wait(%p, %s, %i, %f) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i1
        scf.yield %r : i1
      } else {
        scf.yield %f : i1
      }
      %stop2 = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %live2 = arith.xori %stop2, %tr : i1
      %go = arith.andi %ready, %live2 : i1
      scf.if %go {
        %st = layout.load %s, @vslot::@state atomic acquire : !llvm.ptr -> i64
        %isread = arith.cmpi eq, %st, %c1 : i64
        scf.if %isread {
          %fr = func.call @vf(%frames, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %fl = layout.load %fr, @vframe::@flags : !llvm.ptr -> i64
          %dropb = arith.andi %fl, %c4 : i64
          %droppable = arith.cmpi ne, %dropb, %c0 : i64
          // Late: the timeline already shows the next frame's time (media
          // time stays at the seek target until the clock starts).  Frames
          // before the seek target only rebuild the decoder state.
          %i1 = arith.addi %i, %c1 : i64
          %hasnext = arith.cmpi ult, %i1, %n : i64
          %behind = scf.if %hasnext -> (i1) {
            %nf = func.call @vf(%frames, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
            %npts = layout.load %nf, @vframe::@pts : !llvm.ptr -> i64
            %now = llvm.call @monotonic_ns() : () -> i64
            %tl = layout.load %p, @vplayer::@tl : !llvm.ptr -> !llvm.ptr
            %m = func.call @timeline_media_at(%tl, %now) : (!llvm.ptr, i64) -> i64
            %b = arith.cmpi sge, %m, %npts : i64
            scf.yield %b : i1
          } else {
            scf.yield %f : i1
          }
          %first = layout.load %p, @vplayer::@first : !llvm.ptr -> i64
          %leadin = arith.cmpi ult, %i, %first : i64
          %late = arith.ori %behind, %leadin : i1
          %skip = arith.andi %late, %droppable : i1
          scf.if %skip {
            layout.store %c3, %s, @vslot::@state atomic release : i64, !llvm.ptr
            %o = llvm.atomicrmw add %skipped, %c1 monotonic : !llvm.ptr, i64
          } else {
            %px = layout.load %s, @vslot::@px : !llvm.ptr -> !llvm.ptr
            %out = arith.select %late, %null, %px : !llvm.ptr
            %r = func.call @decode(%p, %s, %i, %out, %scratch, %gdec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
            %bad = arith.cmpi slt, %r, %c0 : i64
            %ok_st = arith.select %late, %c3, %c2 : i64
            %nst = arith.select %bad, %c4, %ok_st : i64
            layout.store %nst, %s, @vslot::@state atomic release : i64, !llvm.ptr
            scf.if %bad {
              %ep = layout.addr %p, @vplayer::@err : !llvm.ptr
              %pair = llvm.cmpxchg %ep, %c0, %r acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
            }
          }
        }
        %dw = layout.addr %s, @vslot::@decoded : !llvm.ptr
        work.wake %dw, %c0
      }
      scf.condition(%go)
    } do {
      scf.yield
    }
    func.call @freep(%scratch) : (!llvm.ptr) -> ()
    %hasdec = llvm.icmp "ne" %gdec, %null : !llvm.ptr
    scf.if %hasdec {
      func.call @gif_dec_free(%gdec) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  // MPEG-1's stream: the track's own copy, or (r0mv) its private bytes
  // followed by every unit read from the source into @es.  The pointer
  // and length, or (null, error).
  func.func private @m1v_input(%p: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eio = arith.constant -5 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %own = layout.load %t, @vtrack::@stream : !llvm.ptr -> !llvm.ptr
    %olen = layout.load %t, @vtrack::@stream_len : !llvm.ptr -> i64
    %has = llvm.icmp "ne" %own, %null : !llvm.ptr
    cf.cond_br %has, ^ret(%own, %olen : !llvm.ptr, i64), ^assemble
  ^assemble:
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %priv = layout.load %t, @vtrack::@priv : !llvm.ptr -> !llvm.ptr
    %plen = layout.load %t, @vtrack::@priv_len : !llvm.ptr -> i64
    %total = scf.for %j = %c0 to %n step %c1 iter_args(%a = %plen) -> (i64) : i64 {
      %f = func.call @vf(%frames, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
      %b = arith.addi %a, %sz : i64
      scf.yield %b : i64
    }
    %buf = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
    %bn = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %bn, ^ret(%null, %enomem : !llvm.ptr, i64), ^copy
  ^copy:
    layout.store %buf, %p, @vplayer::@es : !llvm.ptr, !llvm.ptr
    %m = llvm.call @memcpy(%buf, %priv, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %src = layout.load %p, @vplayer::@src : !llvm.ptr -> !llvm.ptr
    %res:2 = scf.for %j = %c0 to %n step %c1 iter_args(%at = %plen, %e = %c0) -> (i64, i64) : i64 {
      %f = func.call @vf(%frames, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %off = layout.load %f, @vframe::@off : !llvm.ptr -> i64
      %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
      %dst = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = func.call @msrc_read(%src, %off, %dst, %sz) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %r, %sz : i64
      %neg = arith.cmpi slt, %r, %c0 : i64
      %re = arith.select %neg, %r, %eio : i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %true_c = arith.constant true
      %bad = arith.xori %ok, %true_c : i1
      %take = arith.andi %clean, %bad : i1
      %e2 = arith.select %take, %re, %e : i64
      %at2 = arith.addi %at, %sz : i64
      scf.yield %at2, %e2 : i64, i64
    }
    %rok = arith.cmpi eq, %res#1, %c0 : i64
    %rp = arith.select %rok, %buf, %null : !llvm.ptr
    %rl = arith.select %rok, %total, %res#1 : i64
    cf.br ^ret(%rp, %rl : !llvm.ptr, i64)
  ^ret(%x: !llvm.ptr, %xl: i64):
    return %x, %xl : !llvm.ptr, i64
  }

  // MPEG-1's decode task, in place of disk and decoders: m1v_next in
  // display order into slot k (sequence k), once sequence k - S is
  // retired.  Late pictures go through m1v_next's drop count: those whose
  // successor's time has come (the timeline's media time past their
  // display interval), and before the first one the seek target's
  // predecessors; B and D pictures are then skipped undecoded and
  // reference pictures decoded but not colour-converted, so references
  // stay valid.  The final picture is never asked to be dropped.  In
  // planar playback each picture goes unconverted and unscaled into a new
  // track-size planar scene image (m1v_next_ycbcr) left in the slot's
  // @img.
  func.func private @m1v_task(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tr = arith.constant true
    %in, %ilen = func.call @m1v_input(%p) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %inull = llvm.icmp "eq" %in, %null : !llvm.ptr
    cf.cond_br %inull, ^fail(%ilen : i64), ^open
  ^open:
    %d = func.call @m1v_new(%in, %ilen) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %d, %p, @vplayer::@m1v : !llvm.ptr, !llvm.ptr
    %dnull = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %dnull, ^fail(%einval : i64), ^setup
  ^setup:
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %w = layout.load %t, @vtrack::@w : !llvm.ptr -> i64
    %h = layout.load %t, @vtrack::@h : !llvm.ptr -> i64
    %per = layout.load %t, @vtrack::@period : !llvm.ptr -> i64
    %ow = layout.load %p, @vplayer::@out_w : !llvm.ptr -> i64
    %oh = layout.load %p, @vplayer::@out_h : !llvm.ptr -> i64
    %ns = layout.load %p, @vplayer::@nslots : !llvm.ptr -> i64
    %seek = layout.load %p, @vplayer::@seek_idx : !llvm.ptr -> i64
    %tl = layout.load %p, @vplayer::@tl : !llvm.ptr -> !llvm.ptr
    %fw = layout.addr %p, @vplayer::@freed : !llvm.ptr
    %pl = layout.load %p, @vplayer::@planar : !llvm.ptr -> i64
    %planar = arith.cmpi ne, %pl, %c0 : i64
    %fsz = layout.size @ycbcr
    %frame = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sw = arith.cmpi ne, %ow, %w : i64
    %sh = arith.cmpi ne, %oh, %h : i64
    %scale0 = arith.ori %sw, %sh : i1
    %cpu = arith.xori %planar, %tr : i1
    %scale = arith.andi %scale0, %cpu : i1
    %scratch = scf.if %scale -> (!llvm.ptr) {
      %px = arith.muli %w, %h : i64
      %b = arith.muli %px, %c4 : i64
      %q = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
      scf.yield %q : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %snull = llvm.icmp "eq" %scratch, %null : !llvm.ptr
    %oom = arith.andi %scale, %snull : i1
    cf.cond_br %oom, ^fail(%enomem : i64), ^loop
  ^loop:
    %lastidx = arith.subi %n, %c1 : i64
    %res:3 = scf.while (%k = %c0, %want = %c0, %go = %tr) : (i64, i64, i1) -> (i64, i64, i1) {
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %live = arith.xori %stop, %tr : i1
      %g = arith.andi %go, %live : i1
      scf.condition(%g) %k, %want, %go : i64, i64, i1
    } do {
    ^bb0(%k: i64, %want: i64, %go: i1):
      // Room: k < retired + S.
      scf.while : () -> () {
        %ret = layout.load %p, @vplayer::@retired atomic acquire : !llvm.ptr -> i64
        %lim = arith.addi %ret, %ns : i64
        %room = arith.cmpi ult, %k, %lim : i64
        %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
        %end = arith.ori %room, %stop : i1
        %g = arith.xori %end, %tr : i1
        scf.condition(%g)
      } do {
        llvm.call @wait_reset(%fw) : (!llvm.ptr) -> ()
        %ret = layout.load %p, @vplayer::@retired atomic acquire : !llvm.ptr -> i64
        %lim = arith.addi %ret, %ns : i64
        %room = arith.cmpi ult, %k, %lim : i64
        %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
        %end = arith.ori %room, %stop : i1
        scf.if %end {
        } else {
          %v = work.wait %fw
        }
        scf.yield
      }
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %cont = scf.if %stop -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %s = func.call @slot(%p, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        // Drop: up to the picture showing now (media time / period; the
        // seek target while the clock waits) but never the last one.
        %now = llvm.call @monotonic_ns() : () -> i64
        %m = func.call @timeline_media_at(%tl, %now) : (!llvm.ptr, i64) -> i64
        %m0 = arith.maxsi %m, %c0 : i64
        %cur = arith.divui %m0, %per : i64
        %target = arith.maxsi %cur, %seek : i64
        %want_d = arith.subi %target, %want : i64
        %room = arith.subi %lastidx, %want : i64
        %d0 = arith.minsi %want_d, %room : i64
        %drop = arith.maxsi %d0, %c0 : i64
        %px = layout.load %s, @vslot::@px : !llvm.ptr -> !llvm.ptr
        %r = scf.if %planar -> (i64) {
          %two = arith.constant 2 : i64
          %studio = layout.constant @YCBCR_STUDIO
          %img = llvm.call @scene_ycbcr_new(%w, %h, %two, %two, %studio, %frame) : (i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
          %imgnull = llvm.icmp "eq" %img, %null : !llvm.ptr
          %v = scf.if %imgnull -> (i64) {
            scf.yield %enomem : i64
          } else {
            %x = func.call @m1v_next_ycbcr(%d, %frame, %drop) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %none = arith.cmpi slt, %x, %c0 : i64
            scf.if %none {
              llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
            } else {
              layout.store %img, %s, @vslot::@img : !llvm.ptr, !llvm.ptr
            }
            scf.yield %x : i64
          }
          scf.yield %v : i64
        } else {
          %dst = arith.select %scale, %scratch, %px : !llvm.ptr
          %x = func.call @m1v_next(%d, %dst, %drop) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        %got = arith.cmpi sge, %r, %c0 : i64
        %eos = arith.cmpi eq, %r, %cm1 : i64
        %rs = scf.if %got -> (i64) {
          %v = scf.if %scale -> (i64) {
            %c4_row = arith.constant 4 : i64
            %row_bytes = arith.muli %ow, %c4_row : i64
            %q = llvm.call @scale_area(%scratch, %w, %h, %px, %row_bytes, %ow, %oh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
            %qneg = arith.cmpi slt, %q, %c0 : i64
            %qv = arith.select %qneg, %q, %c0 : i64
            scf.yield %qv : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %v : i64
        } else {
          scf.yield %r : i64
        }
        // Pictures skipped since the last one handed over (those before
        // the seek target excepted).
        %from = arith.maxsi %want, %seek : i64
        %g0 = arith.subi %r, %from : i64
        %gap = arith.maxsi %g0, %c0 : i64
        layout.store %r, %s, @vslot::@idx : i64, !llvm.ptr
        layout.store %gap, %s, @vslot::@gap : i64, !llvm.ptr
        layout.store %k, %s, @vslot::@frame atomic monotonic : i64, !llvm.ptr
        %okp = arith.cmpi eq, %rs, %c0 : i64
        %good = arith.andi %got, %okp : i1
        %st0 = arith.select %eos, %c5, %c4 : i64
        %st = arith.select %good, %c2, %st0 : i64
        layout.store %st, %s, @vslot::@state atomic release : i64, !llvm.ptr
        %dw = layout.addr %s, @vslot::@decoded : !llvm.ptr
        work.wake %dw, %c0
        %failed = arith.cmpi eq, %st, %c4 : i64
        scf.if %failed {
          %e = arith.select %got, %rs, %r : i64
          %ep = layout.addr %p, @vplayer::@err : !llvm.ptr
          %pair = llvm.cmpxchg %ep, %c0, %e acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        }
        %r1 = arith.addi %r, %c1 : i64
        %nw = arith.select %good, %r1, %cm1 : i64
        scf.yield %nw : i64
      }
      %more = arith.cmpi sge, %cont, %c0 : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %cont, %more : i64, i64, i1
    }
    func.call @freep(%scratch) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%e: i64):
    func.call @fail(%p, %e) : (!llvm.ptr, i64) -> ()
    return %e : i64
  }

  // The display presenter for words: a scene image of the frame becomes
  // the video output's image (ctx: the @video_win, media/videowin.mlir).
  func.func private @show(%ctx: !llvm.ptr, %px: !llvm.ptr, %w: i64, %h: i64, %i: i64) -> i64 {
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %img = llvm.call @scene_image_new(%px, %w, %h) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %img, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %x = func.call @vwin_present(%ctx, %img) : (!llvm.ptr, !llvm.ptr) -> i64
      llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Fullscreen presentation of display index idx (header): a planar
  // picture is drawn by the compositor straight into the presentation
  // surface (compositor_fullscreen_image); words at the track's size are
  // scaled by the area scaler straight into the back surface's backing
  // (compositor_fullscreen_begin / _commit).  The track's last picture
  // has its frame digest printed.  0 or -errno.
  func.func private @show_fullscreen(%p: !llvm.ptr, %px: !llvm.ptr, %img: !llvm.ptr, %idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %w = layout.load %t, @vtrack::@w : !llvm.ptr -> i64
    %h = layout.load %t, @vtrack::@h : !llvm.ptr -> i64
    %sw = layout.load %p, @vplayer::@show_w : !llvm.ptr -> i64
    %sh = layout.load %p, @vplayer::@show_h : !llvm.ptr -> i64
    %lastidx = arith.subi %n, %c1 : i64
    %last = arith.cmpi eq, %idx, %lastidx : i64
    %report = arith.extui %last : i1 to i64
    %planar = llvm.icmp "ne" %img, %null : !llvm.ptr
    cf.cond_br %planar, ^image, ^words
  ^image:
    %ri = llvm.call @compositor_fullscreen_image(%img, %sw, %sh, %report) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.br ^out(%ri : i64)
  ^words:
    %cv = llvm.call @compositor_fullscreen_begin(%sw, %sh) : (i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %cv, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^scale
  ^scale:
    %dst = layout.load %cv, @canvas::@pixels : !llvm.ptr -> !llvm.ptr
    %dw = layout.load %cv, @canvas::@width : !llvm.ptr -> i64
    %dh = layout.load %cv, @canvas::@height : !llvm.ptr -> i64
    %stride = layout.load %cv, @canvas::@stride : !llvm.ptr -> i64
    %k = llvm.call @scale_area(%px, %w, %h, %dst, %stride, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    // The begun frame is committed even when scaling failed: the display
    // must get its back surface back.
    %rc = llvm.call @compositor_fullscreen_commit(%report) : (i64) -> i64
    %kneg = arith.cmpi slt, %k, %c0 : i64
    %r = arith.select %kneg, %k, %rc : i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  // Presenter bookkeeping: stat[k] += 1.
  func.func private @bump(%stat: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %v = func.call @ld(%stat, %k) : (!llvm.ptr, i64) -> i64
    %v1 = arith.addi %v, %c1 : i64
    func.call @st(%stat, %k, %v1) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Presentation time of display index j: the track's pts (unit codecs;
  // the duration past the last frame), j * period for MPEG-1.
  func.func private @pts_of(%p: !llvm.ptr, %j: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %codec = layout.load %t, @vtrack::@codec : !llvm.ptr -> i64
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %m1 = arith.cmpi eq, %codec, %c3 : i64
    %in = arith.cmpi ult, %j, %n : i64
    %r = scf.if %m1 -> (i64) {
      %per = layout.load %t, @vtrack::@period : !llvm.ptr -> i64
      %v = arith.muli %j, %per : i64
      scf.yield %v : i64
    } else {
      %v = scf.if %in -> (i64) {
        %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
        %f = func.call @vf(%frames, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %x = layout.load %f, @vframe::@pts : !llvm.ptr -> i64
        scf.yield %x : i64
      } else {
        %x = layout.load %t, @vtrack::@duration : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Whether the picture in slot k is the stream's last (MPEG-1, whose
  // end shows only as m1v_next's -1): waits for slot k + 1, which the
  // decoder fills or marks VS_END (5).
  func.func private @m1v_last(%p: !llvm.ptr, %k: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %t_ = arith.constant true
    %k1 = arith.addi %k, %c1 : i64
    %s = func.call @slot(%p, %k1) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = func.call @slot_wait(%p, %s, %k1, %t_) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i1
    %st = layout.load %s, @vslot::@state atomic acquire : !llvm.ptr -> i64
    %end = arith.cmpi eq, %st, %c5 : i64
    %r = arith.andi %ok, %end : i1
    return %r : i1
  }

  // Shows display index idx (slot s, sequence k) at its deadline or drops
  // it: a planar frame (@img) to the video output, else the present fn
  // with px; 0 or the presenter's error.
  func.func private @show_frame(%p: !llvm.ptr, %s: !llvm.ptr, %idx: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %f_ = arith.constant false
    %tol = arith.constant 4000000 : i64  // VP_LATE_NS
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %codec = layout.load %t, @vtrack::@codec : !llvm.ptr -> i64
    %m1 = arith.cmpi eq, %codec, %c3 : i64
    %tl = layout.load %p, @vplayer::@tl : !llvm.ptr -> !llvm.ptr
    %stat = layout.addr %p, @vplayer::@stat : !llvm.ptr
    %st = layout.load %s, @vslot::@state atomic acquire : !llvm.ptr -> i64
    %skipped = arith.cmpi eq, %st, %c3 : i64
    %nd = scf.if %m1 -> (i64) {
      %i1 = arith.addi %idx, %c1 : i64
      %np = func.call @pts_of(%p, %i1) : (!llvm.ptr, i64) -> i64
      %d = func.call @timeline_deadline(%tl, %np) : (!llvm.ptr, i64) -> i64
      scf.yield %d : i64
    } else {
      %d = func.call @next_deadline(%p, %idx) : (!llvm.ptr, i64) -> i64
      scf.yield %d : i64
    }
    %now = llvm.call @monotonic_ns() : () -> i64
    %over = arith.cmpi sge, %now, %nd : i64
    // MPEG-1's last picture is known only from the next slot.
    %ask = arith.andi %over, %m1 : i1
    %last = scf.if %ask -> (i1) {
      %l = func.call @m1v_last(%p, %k) : (!llvm.ptr, i64) -> i1
      scf.yield %l : i1
    } else {
      scf.yield %f_ : i1
    }
    %t_ = arith.constant true
    %notlast = arith.xori %last, %t_ : i1
    %late = arith.andi %over, %notlast : i1
    %drop = arith.ori %skipped, %late : i1
    cf.cond_br %drop, ^dropped, ^wait
  ^dropped:
    func.call @bump(%stat, %c1) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  ^wait:
    %pts = func.call @pts_of(%p, %idx) : (!llvm.ptr, i64) -> i64
    %dl = func.call @timeline_deadline(%tl, %pts) : (!llvm.ptr, i64) -> i64
    %early = arith.cmpi sgt, %dl, %now : i64
    scf.if %early {
      %wait = arith.subi %dl, %now : i64
      %sl = llvm.call @sleep_ns(%wait) : (i64) -> i1
    }
    %tp = llvm.call @monotonic_ns() : () -> i64
    %lateness = arith.subi %tp, %dl : i64
    %fn = layout.load %p, @vplayer::@present : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %p, @vplayer::@ctx : !llvm.ptr -> !llvm.ptr
    %ow = layout.load %p, @vplayer::@out_w : !llvm.ptr -> i64
    %oh = layout.load %p, @vplayer::@out_h : !llvm.ptr -> i64
    %px = layout.load %s, @vslot::@px : !llvm.ptr -> !llvm.ptr
    %img = layout.load %s, @vslot::@img : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %planar = llvm.icmp "ne" %img, %null : !llvm.ptr
    %fsw = layout.load %p, @vplayer::@fullscreen : !llvm.ptr -> i64
    %fs = arith.cmpi ne, %fsw, %c0 : i64
    %r = scf.if %fs -> (i64) {
      %x = func.call @show_fullscreen(%p, %px, %img, %idx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %y = scf.if %planar -> (i64) {
        %x = func.call @vwin_present(%ctx, %img) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = llvm.call %fn(%ctx, %px, %ow, %oh, %idx) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %y : i64
    }
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^err, ^count
  ^err:
    return %r : i64
  ^count:
    func.call @bump(%stat, %c0) : (!llvm.ptr, i64) -> ()
    %islate = arith.cmpi sgt, %lateness, %tol : i64
    scf.if %islate {
      func.call @bump(%stat, %c2) : (!llvm.ptr, i64) -> ()
    }
    %mx = func.call @ld(%stat, %c3) : (!llvm.ptr, i64) -> i64
    %mx1 = arith.maxsi %mx, %lateness : i64
    func.call @st(%stat, %c3, %mx1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%stat, %c5, %idx) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }

  // Waits for frame i's decode.  When its unit has not even been read and
  // its deadline has passed, the disk is behind: the clock pauses while
  // the presenter waits (buffering) instead of every later frame being
  // dropped, and resumes once the frame is there; a slow decode instead
  // runs late against a running clock and is dropped.  False on stop.
  func.func private @await(%p: !llvm.ptr, %s: !llvm.ptr, %i: i64, %running: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %t_ = arith.constant true
    %f_ = arith.constant false
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %tl = layout.load %p, @vplayer::@tl : !llvm.ptr -> !llvm.ptr
    %done = func.call @slot_ready(%s, %i, %t_) : (!llvm.ptr, i64, i1) -> i1
    %read = func.call @slot_ready(%s, %i, %f_) : (!llvm.ptr, i64, i1) -> i1
    %pending = arith.ori %done, %read : i1
    %unread = arith.xori %pending, %t_ : i1
    %maybe = arith.andi %unread, %running : i1
    %stall = scf.if %maybe -> (i1) {
      %fr = func.call @vf(%frames, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %pts = layout.load %fr, @vframe::@pts : !llvm.ptr -> i64
      %dl = func.call @timeline_deadline(%tl, %pts) : (!llvm.ptr, i64) -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %past = arith.cmpi sgt, %now, %dl : i64
      scf.if %past {
        func.call @timeline_pause(%tl, %now) : (!llvm.ptr, i64) -> ()
        %stat = layout.addr %p, @vplayer::@stat : !llvm.ptr
        func.call @bump(%stat, %c8) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %past : i1
    } else {
      scf.yield %f_ : i1
    }
    %ok = func.call @slot_wait(%p, %s, %i, %t_) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i1
    scf.if %stall {
      %now = llvm.call @monotonic_ns() : () -> i64
      func.call @timeline_start(%tl, %now) : (!llvm.ptr, i64) -> ()
    }
    return %ok : i1
  }

  // Takes slots in sequence k from @start: unit codecs hold frame k;
  // MPEG-1 slots hold the display index the decoder reached (@idx), the
  // pictures it skipped on the way (@gap, counted as dropped) or the end
  // of the stream (VS_END 5).
  func.func private @present_task(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %t_ = arith.constant true
    %f_ = arith.constant false
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %codec = layout.load %t, @vtrack::@codec : !llvm.ptr -> i64
    %m1 = arith.cmpi eq, %codec, %c3 : i64
    %unit = arith.xori %m1, %t_ : i1
    %tl = layout.load %p, @vplayer::@tl : !llvm.ptr -> !llvm.ptr
    %fw = layout.addr %p, @vplayer::@freed : !llvm.ptr
    %stw = layout.addr %p, @vplayer::@started : !llvm.ptr
    %stat = layout.addr %p, @vplayer::@stat : !llvm.ptr
    %first = layout.load %p, @vplayer::@first : !llvm.ptr -> i64
    %start = layout.load %p, @vplayer::@start : !llvm.ptr -> i64
    %fin:2 = scf.while (%k = %start, %ended = %f_) : (i64, i1) -> (i64, i1) {
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %inn = arith.cmpi ult, %k, %n : i64
      %more = arith.ori %inn, %m1 : i1
      %live0 = arith.xori %stop, %t_ : i1
      %live1 = arith.xori %ended, %t_ : i1
      %g0 = arith.andi %more, %live0 : i1
      %go = arith.andi %g0, %live1 : i1
      scf.condition(%go) %k, %ended : i64, i1
    } do {
    ^bb0(%k: i64, %ended: i1):
      %s = func.call @slot(%p, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      // The clock runs from the first presented frame's decode on; only
      // units can lag behind the disk.
      %after = arith.cmpi ugt, %k, %first : i64
      %running = arith.andi %after, %unit : i1
      %ok = func.call @await(%p, %s, %k, %running) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i1
      %nended = scf.if %ok -> (i1) {
        %isfirst = arith.cmpi eq, %k, %first : i64
        scf.if %isfirst {
          %now0 = llvm.call @monotonic_ns() : () -> i64
          func.call @timeline_start(%tl, %now0) : (!llvm.ptr, i64) -> ()
          work.wake %stw, %c0
        }
        %st = layout.load %s, @vslot::@state atomic acquire : !llvm.ptr -> i64
        %isend = arith.cmpi eq, %st, %c5 : i64
        %failed = arith.cmpi eq, %st, %c4 : i64
        scf.if %isend {
        } else {
          %shown = arith.cmpi uge, %k, %first : i64
          %r = scf.if %failed -> (i64) {
            %eio = arith.constant -5 : i64
            scf.yield %eio : i64
          } else {
            %x = scf.if %shown -> (i64) {
              %idx0 = layout.load %s, @vslot::@idx : !llvm.ptr -> i64
              %gap0 = layout.load %s, @vslot::@gap : !llvm.ptr -> i64
              %idx = arith.select %m1, %idx0, %k : i64
              %gap = arith.select %m1, %gap0, %c0 : i64
              %d = func.call @ld(%stat, %c1) : (!llvm.ptr, i64) -> i64
              %d1 = arith.addi %d, %gap : i64
              func.call @st(%stat, %c1, %d1) : (!llvm.ptr, i64, i64) -> ()
              %y = func.call @show_frame(%p, %s, %idx, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
              scf.yield %y : i64
            } else {
              scf.yield %c0 : i64
            }
            scf.yield %x : i64
          }
          %bad = arith.cmpi slt, %r, %c0 : i64
          scf.if %bad {
            func.call @fail(%p, %r) : (!llvm.ptr, i64) -> ()
          } else {
            // Retire: the slot may take sequence k + S (its planar
            // frame's reference dropped).
            func.call @slot_release_img(%s) : (!llvm.ptr) -> ()
            layout.store %c0, %s, @vslot::@state atomic release : i64, !llvm.ptr
            %k1 = arith.addi %k, %c1 : i64
            layout.store %k1, %p, @vplayer::@retired atomic release : i64, !llvm.ptr
            work.wake %fw, %c0
          }
        }
        scf.yield %isend : i1
      } else {
        scf.yield %t_ : i1
      }
      %kn = arith.addi %k, %c1 : i64
      scf.yield %kn, %nended : i64, i1
    }
    // Release the audio feeder even when the first frame never came.
    work.wake %stw, %c0
    return %c0 : i64
  }

  // Audio: the PCM chunks to virtio-sound, reporting its position to the
  // timeline (master) after every write.  The device plays 20 ms periods
  // of rate / 50 frames (virtio/snd.mlir); periods completed * that is the
  // media time it has played.
  func.func private @audio_task(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c50 = arith.constant 50 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %src = layout.load %p, @vplayer::@src : !llvm.ptr -> !llvm.ptr
    %tl = layout.load %p, @vplayer::@tl : !llvm.ptr -> !llvm.ptr
    %an = layout.load %t, @vtrack::@an : !llvm.ptr -> i64
    %rate = layout.load %t, @vtrack::@arate : !llvm.ptr -> i64
    %ch = layout.load %t, @vtrack::@ach : !llvm.ptr -> i64
    %bits = layout.load %t, @vtrack::@abits : !llvm.ptr -> i64
    %mx = layout.load %t, @vtrack::@max_achunk : !llvm.ptr -> i64
    %audio = layout.load %t, @vtrack::@audio : !llvm.ptr -> !llvm.ptr
    %is16 = arith.cmpi eq, %bits, %c16 : i64
    // VIRTIO_SND_PCM_FMT_S16 5, U8 4.
    %fmt = arith.select %is16, %c5, %c4 : i64
    %bytes = arith.divui %bits, %c8 : i64
    %align = arith.muli %ch, %bytes : i64
    %pf = arith.divui %rate, %c50 : i64
    // The interactive depth (4 x 20 ms): the device position is the
    // timeline's master clock, so the queue is the A/V latency.
    %depth = arith.constant 4 : i64
    %ro = llvm.call @snd_play_open(%rate, %ch, %fmt, %depth) : (i64, i64, i64, i64) -> i64
    %ook = arith.cmpi eq, %ro, %c0 : i64
    cf.cond_br %ook, ^buf, ^ret(%ro : i64)
  ^buf:
    %mx1 = arith.maxui %mx, %c1 : i64
    %buf = llvm.call @alloc(%mx1) : (i64) -> !llvm.ptr
    %bnull = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %bnull, ^close(%enomem : i64), ^start
  ^start:
    %stw = layout.addr %p, @vplayer::@started : !llvm.ptr
    %v = work.wait %stw
    %res:2 = scf.while (%j = %c0, %seen = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %j, %an : i64
      %stop = func.call @stopped(%p) : (!llvm.ptr) -> i1
      %tr = arith.constant true
      %live = arith.xori %stop, %tr : i1
      %go = arith.andi %more, %live : i1
      scf.condition(%go) %j, %seen : i64, i64
    } do {
    ^bb0(%j: i64, %seen: i64):
      %f = func.call @vf(%audio, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %off = layout.load %f, @vframe::@off : !llvm.ptr -> i64
      %sz = layout.load %f, @vframe::@size : !llvm.ptr -> i64
      %r = func.call @msrc_read(%src, %off, %buf, %sz) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %rok = arith.cmpi eq, %r, %sz : i64
      %nj = scf.if %rok -> (i64) {
        %frames = arith.divui %sz, %align : i64
        %wr = llvm.call @snd_play_write(%buf, %frames) : (!llvm.ptr, i64) -> i64
        %wok = arith.cmpi sge, %wr, %c0 : i64
        %j1 = arith.addi %j, %c1 : i64
        %end = arith.select %wok, %j1, %an : i64
        scf.yield %end : i64
      } else {
        scf.yield %an : i64
      }
      %done = llvm.call @snd_play_stat(%c0) : (i64) -> i64
      %moved = arith.cmpi sgt, %done, %seen : i64
      scf.if %moved {
        %played = arith.muli %done, %pf : i64
        %media = func.call @timeline_ticks_ns(%played, %c1, %rate) : (i64, i64, i64) -> i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %o = func.call @timeline_audio_observe(%tl, %media, %now) : (!llvm.ptr, i64, i64) -> i64
      }
      %ns = arith.maxsi %done, %seen : i64
      scf.yield %nj, %ns : i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^close(%c0 : i64)
  ^close(%e: i64):
    %rc = llvm.call @snd_play_close() : () -> i64
    %first = arith.cmpi ne, %e, %c0 : i64
    %x = arith.select %first, %e, %rc : i64
    cf.br ^ret(%x : i64)
  ^ret(%y: i64):
    return %y : i64
  }

  //===-- video_play ----------------------------------------------------===//

  func.func private @join(%t: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %t, %null : !llvm.ptr
    scf.if %none {
    } else {
      %r = work.join %t
    }
    return
  }

  // Drops slot s's planar frame (its one reference), if any.
  func.func private @slot_release_img(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %img = layout.load %s, @vslot::@img : !llvm.ptr -> !llvm.ptr
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    layout.store %null, %s, @vslot::@img : !llvm.ptr, !llvm.ptr
    return
  }

  // Frees the slots' buffers and the player's own allocations.
  func.func private @teardown(%p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ns = layout.load %p, @vplayer::@nslots : !llvm.ptr -> i64
    %slots = layout.load %p, @vplayer::@slots : !llvm.ptr -> !llvm.ptr
    %hs = llvm.icmp "ne" %slots, %null : !llvm.ptr
    scf.if %hs {
      scf.for %i = %c0 to %ns step %c1 : i64 {
        %s = func.call @slot(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %cd = layout.load %s, @vslot::@coded : !llvm.ptr -> !llvm.ptr
        %px = layout.load %s, @vslot::@px : !llvm.ptr -> !llvm.ptr
        func.call @freep(%cd) : (!llvm.ptr) -> ()
        func.call @freep(%px) : (!llvm.ptr) -> ()
        func.call @slot_release_img(%s) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%slots) : (!llvm.ptr) -> ()
    }
    %a = layout.load %p, @vplayer::@anim : !llvm.ptr -> !llvm.ptr
    %ha = llvm.icmp "ne" %a, %null : !llvm.ptr
    scf.if %ha {
      func.call @gif_anim_free(%a) : (!llvm.ptr) -> ()
    }
    %md = layout.load %p, @vplayer::@m1v : !llvm.ptr -> !llvm.ptr
    %hm = llvm.icmp "ne" %md, %null : !llvm.ptr
    scf.if %hm {
      func.call @m1v_free(%md) : (!llvm.ptr) -> ()
    }
    %es = layout.load %p, @vplayer::@es : !llvm.ptr -> !llvm.ptr
    func.call @freep(%es) : (!llvm.ptr) -> ()
    %tl = layout.load %p, @vplayer::@tl : !llvm.ptr -> !llvm.ptr
    %ht = llvm.icmp "ne" %tl, %null : !llvm.ptr
    scf.if %ht {
      func.call @timeline_free(%tl) : (!llvm.ptr) -> ()
    }
    %vw = layout.load %p, @vplayer::@vwin : !llvm.ptr -> !llvm.ptr
    %hv = llvm.icmp "ne" %vw, %null : !llvm.ptr
    scf.if %hv {
      func.call @vwin_release(%vw) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    return
  }

  // Allocates the slots (nslots set; no output words for planar MPEG-1,
  // whose every picture goes to a planar image); false when out of memory.
  func.func private @make_slots(%p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ns = layout.load %p, @vplayer::@nslots : !llvm.ptr -> i64
    %cap = layout.load %p, @vplayer::@unit_cap : !llvm.ptr -> i64
    %ow = layout.load %p, @vplayer::@out_w : !llvm.ptr -> i64
    %oh = layout.load %p, @vplayer::@out_h : !llvm.ptr -> i64
    %pxn = arith.muli %ow, %oh : i64
    %pxb = arith.muli %pxn, %c4 : i64
    %trk = layout.load %p, @vplayer::@track : !llvm.ptr -> !llvm.ptr
    %codec = layout.load %trk, @vtrack::@codec : !llvm.ptr -> i64
    %pl = layout.load %p, @vplayer::@planar : !llvm.ptr -> i64
    %ism1 = arith.cmpi eq, %codec, %c3 : i64
    %plon = arith.cmpi ne, %pl, %c0 : i64
    %nopx = arith.andi %ism1, %plon : i1
    %ssz = layout.size @vslot
    %all = arith.muli %ns, %ssz : i64
    %slots = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    layout.store %slots, %p, @vplayer::@slots : !llvm.ptr, !llvm.ptr
    %sok = llvm.icmp "ne" %slots, %null : !llvm.ptr
    %r = scf.if %sok -> (i1) {
      %ok = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %t) -> (i1) : i64 {
        %s = func.call @slot(%p, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %cd = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
        %px = scf.if %nopx -> (!llvm.ptr) {
          scf.yield %null : !llvm.ptr
        } else {
          %q = llvm.call @alloc(%pxb) : (i64) -> !llvm.ptr
          scf.yield %q : !llvm.ptr
        }
        layout.store %cd, %s, @vslot::@coded : !llvm.ptr, !llvm.ptr
        layout.store %px, %s, @vslot::@px : !llvm.ptr, !llvm.ptr
        layout.store %cm1, %s, @vslot::@frame : i64, !llvm.ptr
        %rd = layout.addr %s, @vslot::@readable : !llvm.ptr
        %dc = layout.addr %s, @vslot::@decoded : !llvm.ptr
        %tw = layout.addr %s, @vslot::@turn : !llvm.ptr
        llvm.call @wait_init(%rd) : (!llvm.ptr) -> ()
        llvm.call @wait_init(%dc) : (!llvm.ptr) -> ()
        llvm.call @wait_init(%tw) : (!llvm.ptr) -> ()
        %c_ok = llvm.icmp "ne" %cd, %null : !llvm.ptr
        %p_ok0 = llvm.icmp "ne" %px, %null : !llvm.ptr
        %p_ok = arith.ori %p_ok0, %nopx : i1
        %b = arith.andi %c_ok, %p_ok : i1
        %a = arith.andi %acc, %b : i1
        scf.yield %a : i1
      }
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // The last frame at or before media time `from` (frame 0 when none):
  // binary search over the nondecreasing pts, O(log frames).
  func.func private @frame_at(%t: !llvm.ptr, %from: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %t, @vtrack::@n : !llvm.ptr -> i64
    %frames = layout.load %t, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    // Invariant: pts[lo] <= from or lo = 0; frames >= hi start after from.
    %r:2 = scf.while (%lo = %c0, %hi = %n) : (i64, i64) -> (i64, i64) {
      %d = arith.subi %hi, %lo : i64
      %more = arith.cmpi ugt, %d, %c1 : i64
      scf.condition(%more) %lo, %hi : i64, i64
    } do {
    ^bb0(%lo: i64, %hi: i64):
      %sum = arith.addi %lo, %hi : i64
      %mid = arith.shrui %sum, %c1 : i64
      %f = func.call @vf(%frames, %mid) : (!llvm.ptr, i64) -> !llvm.ptr
      %pts = layout.load %f, @vframe::@pts : !llvm.ptr -> i64
      %le = arith.cmpi sle, %pts, %from : i64
      %nlo = arith.select %le, %mid, %lo : i64
      %nhi = arith.select %le, %hi, %mid : i64
      scf.yield %nlo, %nhi : i64, i64
    }
    return %r#0 : i64
  }

  func.func @video_play(%trk: !llvm.ptr, %src: !llvm.ptr, %out_w0: i64, %out_h0: i64, %rate: f64, %from: i64, %flags: i64,
                        %present: !llvm.ptr, %ctx: !llvm.ptr, %stats: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c420 = arith.constant 420 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %tru0 = arith.constant true
    %one = arith.constant 1.0 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %wok = arith.cmpi sgt, %out_w0, %c0 : i64
    %hok = arith.cmpi sgt, %out_h0, %c0 : i64
    %sizes = arith.andi %wok, %hok : i1
    cf.cond_br %sizes, ^alloc, ^ret(%einval : i64)
  ^alloc:
    %psz = layout.size @vplayer
    %p = llvm.call @alloc_zeroed(%psz) : (i64) -> !llvm.ptr
    %pn = llvm.icmp "eq" %p, %null : !llvm.ptr
    cf.cond_br %pn, ^ret(%enomem : i64), ^setup
  ^setup:
    %codec = layout.load %trk, @vtrack::@codec : !llvm.ptr -> i64
    %n = layout.load %trk, @vtrack::@n : !llvm.ptr -> i64
    %an = layout.load %trk, @vtrack::@an : !llvm.ptr -> i64
    %mu = layout.load %trk, @vtrack::@max_unit : !llvm.ptr -> i64
    %isgif = arith.cmpi eq, %codec, %c2 : i64
    // Decoders: MJPEG and GIF spread over the CPUs other than the
    // presenter's: K = min(CPUs - 1, frames, the slots VP_SLOT_BUDGET
    // bytes hold) at least 1 (a GIF's frames decode out of order and only
    // compose in order), each MJPEG frame decoding in max(1, (CPUs - 1) /
    // K) bands (jpeg_decode_tasks) so the CPUs left over by few frames in
    // flight still work on each frame.
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %k0 = arith.subi %ncpu, %c1 : i64
    %kw = layout.load %trk, @vtrack::@w : !llvm.ptr -> i64
    %kh = layout.load %trk, @vtrack::@h : !llvm.ptr -> i64
    %kpx0 = arith.muli %kw, %kh : i64
    %kpx1 = arith.muli %out_w0, %out_h0 : i64
    %kpx = arith.maxui %kpx0, %kpx1 : i64
    %kpb = arith.muli %kpx, %c4 : i64
    %kslot0 = arith.addi %kpb, %mu : i64
    %kslot = arith.maxui %kslot0, %c1 : i64
    %budget = layout.constant @VP_SLOT_BUDGET
    %kfit0 = arith.divui %budget, %kslot : i64
    %kfit = arith.subi %kfit0, %c3 : i64
    %k1 = arith.minsi %k0, %kfit : i64
    %k2 = arith.minsi %k1, %n : i64
    %k3 = arith.maxsi %k2, %c1 : i64
    %kb0 = arith.divsi %k0, %k3 : i64
    %kbands = arith.maxsi %kb0, %c1 : i64
    layout.store %kbands, %p, @vplayer::@bands : i64, !llvm.ptr
    // MPEG-1 decodes in order on one task (m1v_next) from the whole
    // stream, so its slots carry no coded units.
    %ism1 = arith.cmpi eq, %codec, %c3 : i64
    %ismj = arith.cmpi eq, %codec, %c1 : i64
    %ndec = arith.select %ism1, %c1, %k3 : i64
    %nslots = arith.addi %ndec, %c3 : i64
    %pad = arith.select %ismj, %c420, %c0 : i64
    %cap0 = arith.addi %mu, %pad : i64
    %cap1 = arith.select %ism1, %c1, %cap0 : i64
    %cap = arith.maxui %cap1, %c1 : i64
    // An MPEG-1 track from r0mv knows its picture period from its
    // duration (n * period).
    %per0 = layout.load %trk, @vtrack::@period : !llvm.ptr -> i64
    %noper = arith.cmpi eq, %per0, %c0 : i64
    %needper = arith.andi %ism1, %noper : i1
    scf.if %needper {
      %dur = layout.load %trk, @vtrack::@duration : !llvm.ptr -> i64
      %n1 = arith.maxui %n, %c1 : i64
      %pq = arith.divui %dur, %n1 : i64
      %pq1 = arith.maxui %pq, %c1 : i64
      layout.store %pq1, %trk, @vtrack::@period : i64, !llvm.ptr
    }
    %show = work.fn_addr @show
    %hasp = llvm.icmp "ne" %present, %null : !llvm.ptr
    %pfn = arith.select %hasp, %present, %show : !llvm.ptr
    %fsbit = layout.constant @VP_FULLSCREEN
    %fsf = arith.andi %flags, %fsbit : i64
    %fsreq = arith.cmpi ne, %fsf, %c0 : i64
    %nohasp = arith.xori %hasp, %tru0 : i1
    %fullscreen = arith.andi %fsreq, %nohasp : i1
    // Fullscreen: the decoders keep the track's size and the presenter
    // scales into the display's back surface (or the compositor draws
    // the planar picture there), so nothing is scaled twice.
    %tw0 = layout.load %trk, @vtrack::@w : !llvm.ptr -> i64
    %th0 = layout.load %trk, @vtrack::@h : !llvm.ptr -> i64
    %out_w = arith.select %fullscreen, %tw0, %out_w0 : i64
    %out_h = arith.select %fullscreen, %th0, %out_h0 : i64
    %fsw = arith.extui %fullscreen : i1 to i64
    layout.store %fsw, %p, @vplayer::@fullscreen : i64, !llvm.ptr
    layout.store %out_w0, %p, @vplayer::@show_w : i64, !llvm.ptr
    layout.store %out_h0, %p, @vplayer::@show_h : i64, !llvm.ptr
    // Planar playback: the display presenter, MJPEG or MPEG-1, and a
    // compositor that converts planar Y'CbCr on the GPU.
    %tru = arith.constant true
    %ownp = arith.xori %hasp, %tru : i1
    %ycc = arith.ori %ismj, %ism1 : i1
    %maybe = arith.andi %ownp, %ycc : i1
    %gpu = scf.if %maybe -> (i1) {
      %g = llvm.call @compositor_ycbcr_gpu() : () -> i1
      scf.yield %g : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %planar = arith.extui %gpu : i1 to i64
    layout.store %planar, %p, @vplayer::@planar : i64, !llvm.ptr
    %nofs = arith.xori %fullscreen, %tru : i1
    layout.store %trk, %p, @vplayer::@track : !llvm.ptr, !llvm.ptr
    layout.store %src, %p, @vplayer::@src : !llvm.ptr, !llvm.ptr
    layout.store %out_w, %p, @vplayer::@out_w : i64, !llvm.ptr
    layout.store %out_h, %p, @vplayer::@out_h : i64, !llvm.ptr
    layout.store %pfn, %p, @vplayer::@present : !llvm.ptr, !llvm.ptr
    // Windowed display presentation: a video output (media/videowin.mlir)
    // is the presenter's context.
    %windowed = arith.andi %ownp, %nofs : i1
    %vw = scf.if %windowed -> (!llvm.ptr) {
      %x = func.call @vwin_new(%out_w, %out_h) : (i64, i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    layout.store %vw, %p, @vplayer::@vwin : !llvm.ptr, !llvm.ptr
    %pctx = arith.select %windowed, %vw, %ctx : !llvm.ptr
    layout.store %pctx, %p, @vplayer::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %nslots, %p, @vplayer::@nslots : i64, !llvm.ptr
    layout.store %ndec, %p, @vplayer::@ndec : i64, !llvm.ptr
    layout.store %cap, %p, @vplayer::@unit_cap : i64, !llvm.ptr
    %stat = layout.addr %p, @vplayer::@stat : !llvm.ptr
    func.call @st(%stat, %c5, %cm1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%stat, %c7, %ndec) : (!llvm.ptr, i64, i64) -> ()
    // Seek: present from the frame at `from`, decoding from its key frame.
    %first = func.call @frame_at(%trk, %from) : (!llvm.ptr, i64) -> i64
    %frames = layout.load %trk, @vtrack::@frames : !llvm.ptr -> !llvm.ptr
    %ff = func.call @vf(%frames, %first) : (!llvm.ptr, i64) -> !llvm.ptr
    %key = layout.load %ff, @vframe::@key : !llvm.ptr -> i64
    %fpts = layout.load %ff, @vframe::@pts : !llvm.ptr -> i64
    // MPEG-1 slots run in their own sequence from 0; the decoder skips to
    // the target display index through m1v_next's drop count.
    %first_k = arith.select %ism1, %c0, %first : i64
    %start = arith.select %ism1, %c0, %key : i64
    layout.store %first, %p, @vplayer::@seek_idx : i64, !llvm.ptr
    layout.store %first_k, %p, @vplayer::@first : i64, !llvm.ptr
    layout.store %start, %p, @vplayer::@start : i64, !llvm.ptr
    layout.store %start, %p, @vplayer::@claim : i64, !llvm.ptr
    layout.store %start, %p, @vplayer::@gturn : i64, !llvm.ptr
    layout.store %start, %p, @vplayer::@retired : i64, !llvm.ptr
    %fw = layout.addr %p, @vplayer::@freed : !llvm.ptr
    %sw = layout.addr %p, @vplayer::@started : !llvm.ptr
    llvm.call @wait_init(%fw) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%sw) : (!llvm.ptr) -> ()
    %vwnull = llvm.icmp "eq" %vw, %null : !llvm.ptr
    %vwlost = arith.andi %windowed, %vwnull : i1
    cf.cond_br %vwlost, ^free(%enomem : i64), ^slots
  ^slots:
    %sok = func.call @make_slots(%p) : (!llvm.ptr) -> i1
    cf.cond_br %sok, ^anim, ^free(%enomem : i64)
  ^anim:
    cf.cond_br %isgif, ^gif, ^clock
  ^gif:
    %priv = layout.load %trk, @vtrack::@priv : !llvm.ptr -> !llvm.ptr
    %plen = layout.load %trk, @vtrack::@priv_len : !llvm.ptr -> i64
    %a = func.call @gif_anim_new(%priv, %plen) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %a, %p, @vplayer::@anim : !llvm.ptr, !llvm.ptr
    %anull = llvm.icmp "eq" %a, %null : !llvm.ptr
    cf.cond_br %anull, ^free(%einval : i64), ^gifsize
  ^gifsize:
    %ai = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    func.call @gif_anim_info(%a, %ai) : (!llvm.ptr, !llvm.ptr) -> ()
    %gw = func.call @ld(%ai, %c0) : (!llvm.ptr, i64) -> i64
    %gh = func.call @ld(%ai, %c1) : (!llvm.ptr, i64) -> i64
    %tw = layout.load %trk, @vtrack::@w : !llvm.ptr -> i64
    %th = layout.load %trk, @vtrack::@h : !llvm.ptr -> i64
    %gwok = arith.cmpi eq, %gw, %tw : i64
    %ghok = arith.cmpi eq, %gh, %th : i64
    %gok = arith.andi %gwok, %ghok : i1
    cf.cond_br %gok, ^clock, ^free(%einval : i64)
  ^clock:
    // The audio device is the master clock when the track's audio plays.
    %hasa = arith.cmpi ugt, %an, %c0 : i64
    %snd = llvm.call @snd_available() : () -> i1
    %abit = layout.constant @VP_AUDIO
    %af = arith.andi %flags, %abit : i64
    %audio = arith.cmpi ne, %af, %c0 : i64
    %a0 = arith.andi %audio, %hasa : i1
    %aud = arith.andi %a0, %snd : i1
    %master = arith.extui %aud : i1 to i64
    %tl = func.call @timeline_new(%master) : (i64) -> !llvm.ptr
    layout.store %tl, %p, @vplayer::@tl : !llvm.ptr, !llvm.ptr
    %tln = llvm.icmp "eq" %tl, %null : !llvm.ptr
    cf.cond_br %tln, ^free(%enomem : i64), ^rate
  ^rate:
    func.call @timeline_seek(%tl, %fpts, %c0) : (!llvm.ptr, i64, i64) -> ()
    %rr = func.call @timeline_set_rate(%tl, %rate, %c0) : (!llvm.ptr, f64, i64) -> i64
    %rok = arith.cmpi eq, %rr, %c0 : i64
    cf.cond_br %rok, ^spawn, ^free(%rr : i64)
  ^spawn:
    layout.store %master, %p, @vplayer::@audio_on : i64, !llvm.ptr
    %tp = work.spawn @present_task(%p) interactive
    %td = scf.if %ism1 -> (!llvm.ptr) {
      %x = work.spawn @m1v_task(%p) batch
      scf.yield %x : !llvm.ptr
    } else {
      %x = work.spawn @disk_task(%p) io
      scf.yield %x : !llvm.ptr
    }
    %ndt = arith.select %ism1, %c0, %ndec : i64
    %decs = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %ndt step %c1 : i64 {
      %tk = work.spawn @decode_task(%p) batch
      %q = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %tk, %q : !llvm.ptr, !llvm.ptr
      %kn = llvm.icmp "eq" %tk, %null : !llvm.ptr
      scf.if %kn {
        func.call @fail(%p, %enomem) : (!llvm.ptr, i64) -> ()
      }
    }
    %ta = scf.if %aud -> (!llvm.ptr) {
      %x = work.spawn @audio_task(%p) io
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %pnull = llvm.icmp "eq" %tp, %null : !llvm.ptr
    %dnull = llvm.icmp "eq" %td, %null : !llvm.ptr
    %anyn = arith.ori %pnull, %dnull : i1
    scf.if %anyn {
      func.call @fail(%p, %enomem) : (!llvm.ptr, i64) -> ()
    }
    func.call @join(%tp) : (!llvm.ptr) -> ()
    // A presenter that never ran leaves the others waiting for slots.
    scf.if %pnull {
      func.call @wake_all(%p) : (!llvm.ptr) -> ()
    }
    func.call @join(%td) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %ndt step %c1 : i64 {
      %q = llvm.getelementptr %decs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %tk = llvm.load %q : !llvm.ptr -> !llvm.ptr
      func.call @join(%tk) : (!llvm.ptr) -> ()
    }
    func.call @join(%ta) : (!llvm.ptr) -> ()
    %obs = func.call @timeline_stat(%tl, %c0) : (!llvm.ptr, i64) -> i64
    func.call @st(%stat, %c6, %obs) : (!llvm.ptr, i64, i64) -> ()
    %c72 = arith.constant 72 : i64
    %m = llvm.call @memcpy(%stats, %stat, %c72) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %err = layout.load %p, @vplayer::@err : !llvm.ptr -> i64
    // Windowed: the settled last frame is reported ("video: presented
    // WxH sha256 <hex>", render/compositor.mlir compositor_report).
    %clean = arith.cmpi eq, %err, %c0 : i64
    %rep = arith.andi %clean, %windowed : i1
    %rr2 = scf.if %rep -> (i64) {
      %tag = llvm.mlir.addressof @tag_video : !llvm.ptr
      %x = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %err : i64
    }
    cf.br ^free(%rr2 : i64)
  ^free(%e: i64):
    func.call @teardown(%p) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
