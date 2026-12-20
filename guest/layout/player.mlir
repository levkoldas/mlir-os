// Video playback records: the animated-GIF frame iterator
// (media/codec/gif.mlir), the AVI demuxer (media/avi.mlir), the r0mv
// container (media/r0mv.mlir), the timeline (media/timeline.mlir) and the
// playback pipeline (media/player.mlir).
module {
  // Slot memory (coded unit + output pixels per slot) the MJPEG decoder
  // count is limited by (player.mlir video_play).
  layout.const @VP_SLOT_BUDGET = 268435456
  // r0mv_write (media/r0mv.mlir): bytes of one copy group (consecutive
  // units written with one obj_write; a group grows past it only to keep
  // the units of one 64 KiB store chunk together, by less than 64 KiB).
  // 192 KiB keeps every group's write under the store's @PLACE_LARGE
  // (256 KiB), so it goes through the segment image like the per-unit
  // writes, and the parallel copy measures 2.3-2.6x of the per-unit copy
  // (test_r0mv_write_par, video case); 1 MiB groups took the
  // direct-placement path, one synchronous device write per chunk, and
  // measured 0.32-0.42x.
  layout.const @R0MV_GROUP = 196608
  // A media source (media/player.mlir msrc_*): `read`(src, off, buf, n) ->
  // bytes | -errno reads [off, off + n) of an object of `size` bytes;
  // obj/id are the reader's own (a store and an object id).
  layout.struct @msrc expect_size 32 {
    layout.field @read : !llvm.ptr
    layout.field @size : i64
    layout.field @obj : !llvm.ptr
    layout.field @id : i64
  }

  // An AVI chunk: payload offset in the file, payload bytes and its
  // ordinal in the stream (video: frame number including empty chunks;
  // audio: stream bytes before it).
  layout.struct @avi_ent expect_size 24 {
    layout.field @off : i64
    layout.field @size : i64
    layout.field @ord : i64
  }

  // AVI 1.0 demuxer (media/avi.mlir).
  layout.struct @avi {
    layout.field @src : !llvm.ptr
    layout.field @end : i64              // end of the RIFF 'AVI ' chunk
    layout.field @w : i64
    layout.field @h : i64
    layout.field @codec : i64            // fourcc (le32)
    layout.field @vnum : i64             // video stream number
    layout.field @scale : i64            // strh dwScale / dwRate s per frame
    layout.field @rate : i64
    layout.field @anum : i64             // audio stream number, -1 none
    layout.field @afmt : i64             // WAVEFORMATEX wFormatTag
    layout.field @ach : i64
    layout.field @arate : i64
    layout.field @abits : i64
    layout.field @aalign : i64
    layout.field @movi : i64             // position of the 'movi' fourcc
    layout.field @movi_end : i64
    layout.field @idx1 : i64             // idx1 payload position, -1 none
    layout.field @idx1_len : i64
    layout.field @vidx : !llvm.ptr       // @avi_ent x vn
    layout.field @vn : i64
    layout.field @vcap : i64
    layout.field @vord : i64             // video chunks seen (empty included)
    layout.field @aidx : !llvm.ptr       // @avi_ent x an
    layout.field @an : i64
    layout.field @acap : i64
    layout.field @abytes : i64
    layout.field @win : !llvm.ptr        // read window, AVI_WIN bytes
    layout.field @win_off : i64
    layout.field @win_len : i64
    layout.field @err : i64              // first read error
  }
  layout.const @AVI_WIN = 65536

  // Timeline (media/timeline.mlir): media time = anchor_media + (mono -
  // anchor_mono) * rate while running.  Audio-master observations
  // {mono, media} sit in a ring of TL_OBS for the clock fit.
  layout.const @TL_OBS = 32
  layout.struct @timeline {
    layout.field @lock : i64             // spin_lock word (core/atomic.mlir)
    layout.field @master : i64           // 0 monotonic, 1 audio
    layout.field @running : i64
    layout.field @nominal : f64          // requested rate
    layout.field @rate : f64             // rate in effect (fitted for audio)
    layout.field @anchor_media : i64
    layout.field @anchor_mono : i64
    layout.field @obs_n : i64            // observations in the ring
    layout.field @obs_head : i64         // next ring slot
    layout.field @obs_total : i64
    layout.field @obs_mono : i64 count @TL_OBS
    layout.field @obs_media : i64 count @TL_OBS
  }

  // A coded unit of a track (media/player.mlir): `size` bytes at `off` of
  // the source, presented at pts_ns; `key` is the frame decoding must start
  // from to show it; flags VF_KEY 1 (decodes from nothing), VF_REF 2 (later
  // frames depend on it), VF_DROP 4 (no later frame depends on it, so its
  // decode may be skipped).  Audio chunks use off/size/pts only.
  layout.struct @vframe expect_size 40 {
    layout.field @off : i64
    layout.field @size : i64
    layout.field @pts : i64
    layout.field @key : i64
    layout.field @flags : i64
  }

  // A playable track: the container-independent frame index every demuxer
  // (AVI, GIF, r0mv) produces and r0mv stores directly.
  layout.struct @vtrack {
    layout.field @container : i64        // VC_AVI 1, VC_GIF 2, VC_R0MV 3, VC_MPEG 4
    layout.field @codec : i64            // VK_MJPEG 1, VK_GIF 2, VK_MPEG1 3
    layout.field @w : i64
    layout.field @h : i64
    layout.field @n : i64                // video frames
    layout.field @loop : i64             // GIF loop count, -1 none
    layout.field @duration : i64         // ns
    layout.field @max_unit : i64         // largest video unit
    layout.field @frames : !llvm.ptr     // @vframe x n
    layout.field @priv : !llvm.ptr       // codec private bytes (GIF screen header)
    layout.field @priv_len : i64
    layout.field @an : i64               // PCM audio chunks (0 none)
    layout.field @arate : i64
    layout.field @ach : i64
    layout.field @abits : i64            // 8 (unsigned) or 16 (signed LE)
    layout.field @max_achunk : i64
    layout.field @audio : !llvm.ptr      // @vframe x an
    // MPEG-1 opened from an MPEG file: its video elementary stream (unit
    // offsets are into it); null when the units are in the source.
    layout.field @stream : !llvm.ptr
    layout.field @stream_len : i64
    layout.field @period : i64           // MPEG-1 picture period ns
  }

  // One in-flight frame of the pipeline: its coded unit and its output,
  // the words at px or (planar playback) a planar Y'CbCr scene image
  // (render/scene.mlir scene_ycbcr_new; one reference, released when the
  // slot retires) at img, null when the frame is in px.
  layout.struct @vslot expect_size 192 {
    layout.field @frame : i64            // frame this slot holds (atomic)
    layout.field @state : i64            // VS_* (atomic, release/acquire)
    layout.field @coded : !llvm.ptr
    layout.field @len : i64
    layout.field @px : !llvm.ptr         // out_w * out_h words
    layout.field @readable : i64 count 4 // wait: unit read (one decoder)
    layout.field @decoded : i64 count 4  // wait: decode done (presenter)
    layout.field @idx : i64              // MPEG-1: display index decoded
    layout.field @gap : i64              // MPEG-1: pictures skipped before it
    layout.field @img : !llvm.ptr        // planar frame (track size) or null
    layout.field @turn : i64 count 4     // wait: GIF compose turn (one decoder)
    layout.field @pad : i64 count 4
  }

  // video_play's flags: VP_AUDIO plays the track's audio (on a sound
  // device), VP_FULLSCREEN presents through the display's fullscreen path
  // (render/compositor.mlir compositor_fullscreen; the caller holds it).
  layout.const @VP_AUDIO = 1
  layout.const @VP_FULLSCREEN = 2

  // A playback (media/player.mlir video_play).
  layout.struct @vplayer {
    layout.field @track : !llvm.ptr
    layout.field @src : !llvm.ptr
    layout.field @tl : !llvm.ptr
    layout.field @out_w : i64
    layout.field @out_h : i64
    layout.field @present : !llvm.ptr    // fn(ctx, px, w, h, frame) -> 0 | -errno
    layout.field @ctx : !llvm.ptr
    layout.field @nslots : i64
    layout.field @slots : !llvm.ptr      // @vslot x nslots
    layout.field @unit_cap : i64
    layout.field @ndec : i64
    layout.field @bands : i64            // MJPEG bands per frame (jpeg_decode_tasks)
    layout.field @anim : !llvm.ptr       // GIF canvas (composed in frame order)
    layout.field @m1v : !llvm.ptr        // MPEG-1 decoder (single decoder)
    layout.field @es : !llvm.ptr         // MPEG-1 stream assembled from units
    layout.field @seek_idx : i64         // MPEG-1 first display index wanted
    layout.field @first : i64            // first frame presented (seek target)
    layout.field @start : i64            // first frame decoded (its key frame)
    layout.field @claim : i64            // next frame to decode (atomic)
    layout.field @gturn : i64            // GIF: next frame to compose (atomic)
    layout.field @retired : i64          // frames the presenter is done with
    layout.field @stop : i64             // 1: abandon (error)
    layout.field @err : i64              // first error
    layout.field @freed : i64 count 4    // wait: a slot retired (disk task)
    layout.field @started : i64 count 4  // wait: timeline started (audio)
    layout.field @audio_on : i64
    layout.field @planar : i64           // 1: MJPEG/MPEG-1 frames go planar to the GPU compositor
    layout.field @fullscreen : i64       // 1: frames go to the fullscreen path at show_w x show_h
    layout.field @show_w : i64
    layout.field @show_h : i64
    layout.field @stat : i64 count 9     // video_play's statistics
    layout.field @vwin : !llvm.ptr       // windowed display output (media/videowin.mlir) or null
  }

  // media/videowin.mlir: a video output.  @lock guards @layer and
  // @closed; @refs counts the player's and the window's references; @win
  // the desktop window (-1: none), @screen 1 when the frames go to the
  // screen presenter (render/screen.mlir) instead; @surf / @scene the window's letterbox
  // surface; @w x @h the frames' aspect (the output size).
  layout.struct @video_win {
    layout.field @lock : i64
    layout.field @refs : i64
    layout.field @layer : !llvm.ptr
    layout.field @win : i64
    layout.field @screen : i64
    layout.field @closed : i64
    layout.field @surf : !llvm.ptr
    layout.field @scene : !llvm.ptr
    layout.field @w : i64
    layout.field @h : i64
  }

  // One GIF frame as a coded unit: the bytes [off, off + len) of the file
  // hold the blocks from the end of the previous image (or of the global
  // colour table) through this image's data, so a unit decoded
  // (gif_anim_decode_unit) and composed renders exactly this frame.  `desc` is the position of
  // the image descriptor's first field (after 0x2C).
  layout.struct @gif_unit expect_size 64 {
    layout.field @off : i64
    layout.field @len : i64
    layout.field @delay_cs : i64         // Graphic Control Extension delay, 1/100 s
    layout.field @disposal : i64         // 0..3 (0 without a GCE)
    layout.field @trans : i64            // transparent index, -1 none
    layout.field @desc : i64
    layout.field @key : i64              // 1: decodable from a cleared canvas
    layout.field @pad : i64
  }

  // A GIF frame decoder (media/codec/gif.mlir gif_anim_decode_unit): its
  // scratch and the image it decoded last, the rectangle's pixels in
  // display order (0: transparent) with the frame's placement, delay and
  // disposal.  Decoders run concurrently, each into its own record;
  // gif_anim_compose applies one to the canvas.
  layout.struct @gif_dec expect_size 128 {
    layout.field @table : !llvm.ptr      // LZW table, 4096 x 4 i16
    layout.field @data : !llvm.ptr       // concatenated data sub-blocks
    layout.field @data_cap : i64
    layout.field @rgba : !llvm.ptr       // fw * fh words 0xAARRGGBB (on screen)
    layout.field @rgba_cap : i64
    layout.field @left : i64
    layout.field @top : i64
    layout.field @fw : i64
    layout.field @fh : i64
    layout.field @delay : i64            // 1/100 s
    layout.field @disp : i64             // disposal method 0..3
    layout.field @pad : i64 count 5
  }

  // Animated GIF state: the logical screen and its global colour table,
  // the frame units of the buffer given to gif_anim_new, the composited
  // canvas and the disposal pending from the previous frame.
  layout.struct @gif_anim {
    layout.field @sw : i64
    layout.field @sh : i64
    layout.field @loop : i64             // NETSCAPE loop count, 0 forever, -1 none
    layout.field @frames : i64
    layout.field @units : !llvm.ptr      // @gif_unit x frames
    layout.field @gct_n : i64            // global colour table entries
    layout.field @gct : i8 count 768
    layout.field @canvas : !llvm.ptr     // sw * sh words 0xAARRGGBB
    layout.field @saved : !llvm.ptr      // sw * sh words: disposal 3's region
    // Disposal of the previous frame, applied before the next one.
    layout.field @pdisp : i64
    layout.field @px : i64
    layout.field @py : i64
    layout.field @pw : i64
    layout.field @ph : i64
  }
}
