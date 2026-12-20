// Media commands over stored objects (loaded with sh_obj_load).
//
//   view <id>
//       decodes the image (png, gif, jpeg, bmp, qoi, webp lossless, ppm/pgm,
//       tga) and shows it on the display scaled to fit (image_view,
//       media/view.mlir: a JPEG is decoded straight to the fitted size;
//       render/screen.mlir draws it over a black letterbox and reports
//       "screen: presented WxH sha256 <hex>"), then prints
//       "view: <fmt> WxH".  The decode runs in the background while the
//       command presents the rows finished so far once per frame ("view: N
//       partial presents" when there were any); Ctrl-C (or `kill`) cancels
//       it, leaves the finished rows on the screen and prints "view:
//       cancelled with R rows shown".  An image shown before at the same
//       size comes from the decoded image cache (media/imgcache.mlir; "view:
//       from the image cache").  Fails with EINVAL for an unknown or
//       malformed image and ENODEV without a display.  O(decode + display
//       pixels).  While the desktop runs (desktop/desktop.mlir) the image
//       opens in a viewer window instead (desktop/viewerwin.mlir
//       viewer_window_open_buf: decoded once, fitted into 80 % of the work
//       area, zoom and pan; titled by the id word) and the command prints
//       "view: <fmt> WxH" once the window is opening.
//
//   resize <id> <w> <h>
//       decodes an image object, fits it into w x h (aspect kept) and
//       stores it as a new PNG object (media/resize.mlir resize_png: one
//       tile per mARK segment of the PNG, about 256 KiB of filtered rows,
//       scaled, filtered and deflated by child tasks of the command's
//       job, at most min(parallel width, RESIZE_BUDGET / instance bytes)
//       tiles in flight in an asynchronous arena, one IDAT per tile
//       appended in order; a display shows a preview of the finished
//       tiles at most once per frame); prints
//       "resize: SWxSH -> DWxDH, tiles T, in flight K of B bytes, previews
//       P, png 0x<id> N bytes".  Ctrl-C cancels it (ECANCELED).  While the
//       desktop runs there is no display preview (it would sit below the
//       windows); the stored result opens in a viewer window (titled
//       "resize"; a window that cannot open fails the command with its
//       error after the line).
//
//   media <id>
//       probes the object with every container and header parser and prints
//       one "media: ..." line per finding:
//         images      the format's header (jpeg_info with JFIF density,
//                     png_info, gif_info with loop count, webp_info for
//                     lossless and lossy, and the size of the others)
//         wav         wav_parse: format, rate, channels, bits, frames
//         aiff        aiff_parse_comm / aiff_parse_ssnd (80-bit rate)
//         flac        flac_parse_streaminfo, then flac_parse_frame on the
//                     first frame after the metadata blocks
//         ogg         ogg_parse_page per page (the chain walked first, up
//                     to 3 pages), then ogg_verify_crc of the pages in
//                     parallel (table-driven CRC); OpusHead
//                     (opus_parse_head), OpusTags (opus_parse_tags) and the
//                     first audio packet (opuspkt_parse)
//         id3v2       id3v2_parse, then the MPEG audio or ADTS stream after
//                     the tag
//         mp3         mpgaudio_parse
//         aac         aac_adts_parse
//         mpegts      mpegts_parse per 188-byte packet (packets, PIDs) and
//                     the first PCR (mpegts_parse_adaptation), as
//                     reductions over ~1 MiB chunks of packets in
//                     parallel: a sum, a PID bitmap ORed atomically (the
//                     distinct PIDs, at most 16 reported) and the minimum
//                     index of a packet with a PCR
//         midi        midi_parse_header, midi_parse_track per track
//         mp4 / avif  the ftyp brands (avif_parse_ftyp for AVIF) and, for an
//                     AAC track, the AudioSpecificConfig of its esds box
//                     (asc_parse)
//       Fails with EINVAL when nothing matches.  O(size).
//
//   play [--hp <hz>] [--lp <hz>] [--order <n>] [--fir <taps-id>] <id>
//       streams a WAV (PCM, A-law, mu-law, IMA ADPCM), AIFF (8..32-bit
//       PCM) or FLAC object: au_src_open (media/source.mlir) reads its header
//       and prints "play: <fmt> <rate> Hz <ch> ch <frames> frames"; its
//       I/O task then reads and decodes the object incrementally (obj_read)
//       into a 500 ms ring while the deadline player (audio_play_start_fn,
//       media/mediasched.mlir) renders the playback chain (au_chain_*)
//       period by period.  The device format is negotiated
//       (au_sink_negotiate, media/sink.mlir; "play: device <rate> Hz <ch>
//       ch <format>"): without filters the source asks for its own rate,
//       channels and S16, and when the device has them the frames go
//       straight from the ring into the device periods ("play:
//       passthrough"); otherwise the chain asks for 48 kHz and the best
//       format, runs the optional filters block by block at the source
//       rate (a Butterworth high-pass and/or low-pass filter of order n,
//       1..8, default 2, media/iir.mlir: "play: low-pass H Hz, order n";
//       and a FIR whose taps are the little-endian f32 words of another
//       object, e.g. a headphone or room-correction impulse response; one
//       line each), maps the channels and resamples ("play: resample R ->
//       D Hz, L/M, T taps").  Then "play: P periods, underruns U, clipped
//       C", "play: stream reads N" and "play: stream underflow F frames in
//       E events".  Fails with ENODEV after reading the header when there
//       is no sound device.  O(frames * (channels + taps)), O(rate *
//       channels) memory.
//   play --net <port>
//       plays an RTP L16/48000/2 stream (RFC 3550 / RFC 3551) arriving on
//       UDP port <port> (netsrc_*, media/netsrc.mlir: jitter buffer,
//       loss concealment, adaptive playout delay, sender clock estimate;
//       the chain's resampler is steered by that estimate, au_chain_steer
//       with netsrc_clock) until the sender has been silent for 1 s (30 s before the first
//       packet): "play: net udp <port> rtp L16/48000/2", the device and
//       plan lines, the periods line, then "play: net packets R, lost L,
//       late A, duplicate D, reordered O, overflow V, bad B, concealed
//       frames C, underrun frames U, skipped frames S, jitter us J, target
//       us T, sender clock +P ppm".
module {
  llvm.mlir.global external constant @sh_usage_view() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_media() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_play() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_view("view\00")
  llvm.mlir.global internal constant @s_media("media\00")
  llvm.mlir.global internal constant @s_play("play\00")
  llvm.mlir.global internal constant @m_view("view: \00")
  llvm.mlir.global internal constant @m_view_cached("view: from the image cache\00")
  llvm.mlir.global internal constant @m_view_partial(" partial presents\00")
  llvm.mlir.global internal constant @m_view_cut("view: cancelled with \00")
  llvm.mlir.global internal constant @m_view_rows(" rows shown\00")
  llvm.mlir.global internal constant @m_media("media: \00")
  llvm.mlir.global internal constant @m_play("play: \00")
  llvm.mlir.global internal constant @m_x("x\00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_hz(" Hz \00")
  llvm.mlir.global internal constant @m_hz_end(" Hz\00")
  llvm.mlir.global internal constant @m_ch(" ch \00")
  llvm.mlir.global internal constant @m_ch_end(" ch\00")
  llvm.mlir.global internal constant @m_bit(" bit \00")
  llvm.mlir.global internal constant @m_bitword(" bit\00")
  llvm.mlir.global internal constant @m_frames(" frames\00")
  llvm.mlir.global internal constant @m_comma(", \00")
  llvm.mlir.global internal constant @m_bytes(" bytes\00")
  llvm.mlir.global internal constant @m_unknown("media: unknown format\00")
  // image details
  llvm.mlir.global internal constant @m_components(" components \00")
  llvm.mlir.global internal constant @m_progressive("progressive\00")
  llvm.mlir.global internal constant @m_baseline("baseline\00")
  llvm.mlir.global internal constant @m_jfif(", JFIF \00")
  llvm.mlir.global internal constant @m_dot(".\00")
  llvm.mlir.global internal constant @m_density(" density \00")
  llvm.mlir.global internal constant @m_units_none(" (aspect)\00")
  llvm.mlir.global internal constant @m_units_dpi(" dpi\00")
  llvm.mlir.global internal constant @m_units_dpcm(" dpcm\00")
  llvm.mlir.global internal constant @m_depth(" depth \00")
  llvm.mlir.global internal constant @m_ctype(" colour type \00")
  llvm.mlir.global internal constant @m_interlaced(" interlaced\00")
  llvm.mlir.global internal constant @m_images(" images, \00")
  llvm.mlir.global internal constant @m_loop("loop \00")
  llvm.mlir.global internal constant @m_noloop("no loop\00")
  llvm.mlir.global internal constant @m_lossless(" lossless\00")
  llvm.mlir.global internal constant @m_lossy(" lossy\00")
  llvm.mlir.global internal constant @m_alpha(" alpha\00")
  // audio formats
  llvm.mlir.global internal constant @f_wav("wav \00")
  llvm.mlir.global internal constant @f_pcm("pcm\00")
  llvm.mlir.global internal constant @f_alaw("a-law\00")
  llvm.mlir.global internal constant @f_mulaw("mu-law\00")
  llvm.mlir.global internal constant @f_ima("ima-adpcm\00")
  llvm.mlir.global internal constant @f_aiff("aiff\00")
  llvm.mlir.global internal constant @f_flac("flac \00")
  llvm.mlir.global internal constant @f_flacname("flac\00")
  llvm.mlir.global internal constant @f_flacframe("flac frame \00")
  llvm.mlir.global internal constant @m_samples(" samples\00")
  llvm.mlir.global internal constant @m_blocks(" samples, blocks \00")
  llvm.mlir.global internal constant @m_dotdot("..\00")
  llvm.mlir.global internal constant @f_ogg("ogg page \00")
  llvm.mlir.global internal constant @m_serial("serial 0x\00")
  llvm.mlir.global internal constant @m_seq(" seq \00")
  llvm.mlir.global internal constant @m_crcok(", crc ok\00")
  llvm.mlir.global internal constant @m_crcbad(", crc bad\00")
  llvm.mlir.global internal constant @f_opus("opus \00")
  llvm.mlir.global internal constant @m_preskip(" ch, pre-skip \00")
  llvm.mlir.global internal constant @m_input(", input \00")
  llvm.mlir.global internal constant @f_opustags("opus tags vendor \00")
  llvm.mlir.global internal constant @m_comments(" bytes, \00")
  llvm.mlir.global internal constant @m_commentsend(" comments\00")
  llvm.mlir.global internal constant @f_opuspkt("opus packet config \00")
  llvm.mlir.global internal constant @m_silk(" silk\00")
  llvm.mlir.global internal constant @m_hybrid(" hybrid\00")
  llvm.mlir.global internal constant @m_celt(" celt\00")
  llvm.mlir.global internal constant @m_pframes(" frames, \00")
  llvm.mlir.global internal constant @m_halfms(" half-ms\00")
  llvm.mlir.global internal constant @f_id3("id3v2.\00")
  llvm.mlir.global internal constant @m_tag(" tag \00")
  llvm.mlir.global internal constant @f_mp3("mp3 \00")
  llvm.mlir.global internal constant @m_bps(" bit/s \00")
  llvm.mlir.global internal constant @m_frame(" ch, frame \00")
  llvm.mlir.global internal constant @f_adts("aac adts profile \00")
  llvm.mlir.global internal constant @m_crcword(", crc word\00")
  llvm.mlir.global internal constant @f_ts("mpegts \00")
  llvm.mlir.global internal constant @m_packets(" packets, \00")
  llvm.mlir.global internal constant @m_pids(" pids\00")
  llvm.mlir.global internal constant @f_pcr("mpegts pcr \00")
  llvm.mlir.global internal constant @m_ext(" ext \00")
  llvm.mlir.global internal constant @f_midi("midi format \00")
  llvm.mlir.global internal constant @m_tracks(" tracks, \00")
  llvm.mlir.global internal constant @m_ticksq(" ticks per quarter note\00")
  llvm.mlir.global internal constant @f_track("midi track \00")
  llvm.mlir.global internal constant @m_events(" events \00")
  llvm.mlir.global internal constant @m_ticks(" ticks\00")
  llvm.mlir.global internal constant @f_avif("avif brand \00")
  llvm.mlir.global internal constant @f_mp4("mp4 brand \00")
  llvm.mlir.global internal constant @m_compat(" compatible brands\00")
  llvm.mlir.global internal constant @f_asc("aac asc object type \00")
  // play
  llvm.mlir.global internal constant @o_hp("--hp\00")
  llvm.mlir.global internal constant @o_lp("--lp\00")
  llvm.mlir.global internal constant @o_order("--order\00")
  llvm.mlir.global internal constant @m_hz_order(" Hz, order \00")
  llvm.mlir.global internal constant @o_fir("--fir\00")
  llvm.mlir.global internal constant @m_hp("high-pass \00")
  llvm.mlir.global internal constant @m_lp("low-pass \00")
  llvm.mlir.global internal constant @m_fir("fir \00")
  llvm.mlir.global internal constant @m_taps(" taps\00")
  llvm.mlir.global internal constant @m_resample("resample \00")
  llvm.mlir.global internal constant @m_to(" -> \00")
  llvm.mlir.global internal constant @m_hz_comma(" Hz, \00")
  llvm.mlir.global internal constant @o_net("--net\00")
  llvm.mlir.global internal constant @m_device("device \00")
  llvm.mlir.global internal constant @m_passthrough("passthrough\00")
  llvm.mlir.global internal constant @m_stream("stream reads \00")
  llvm.mlir.global internal constant @m_underflow("stream underflow \00")
  llvm.mlir.global internal constant @m_uframes(" frames in \00")
  llvm.mlir.global internal constant @m_uevents(" events\00")
  llvm.mlir.global internal constant @m_net("net udp \00")
  llvm.mlir.global internal constant @m_l16(" rtp L16/48000/2\00")
  llvm.mlir.global internal constant @m_net_stats("net packets \00")
  llvm.mlir.global internal constant @m_lost("lost \00")
  llvm.mlir.global internal constant @m_late("late \00")
  llvm.mlir.global internal constant @m_dup("duplicate \00")
  llvm.mlir.global internal constant @m_reord("reordered \00")
  llvm.mlir.global internal constant @m_overflow("overflow \00")
  llvm.mlir.global internal constant @m_bad("bad \00")
  llvm.mlir.global internal constant @m_concealed("concealed frames \00")
  llvm.mlir.global internal constant @m_underrun("underrun frames \00")
  llvm.mlir.global internal constant @m_skipped("skipped frames \00")
  llvm.mlir.global internal constant @m_jitter(", jitter us \00")
  llvm.mlir.global internal constant @m_target(", target us \00")
  llvm.mlir.global internal constant @m_clock(", sender clock \00")
  llvm.mlir.global internal constant @m_ppm(" ppm\00")
  llvm.mlir.global internal constant @m_slash("/\00")
  llvm.mlir.global internal constant @m_periods(" periods, underruns \00")
  llvm.mlir.global internal constant @m_clipped(", clipped \00")
  llvm.mlir.global internal constant @m_nodev("play: no sound device\00")
  // magic numbers
  llvm.mlir.global internal constant @g_riff("RIFF")
  llvm.mlir.global internal constant @g_wave("WAVE")
  llvm.mlir.global internal constant @g_form("FORM")
  llvm.mlir.global internal constant @g_aiff("AIFF")
  llvm.mlir.global internal constant @g_flac("fLaC")
  llvm.mlir.global internal constant @g_ogg("OggS")
  llvm.mlir.global internal constant @g_opushead("OpusHead")
  llvm.mlir.global internal constant @g_opustags("OpusTags")
  llvm.mlir.global internal constant @g_id3("ID3")
  llvm.mlir.global internal constant @g_mthd("MThd")
  llvm.mlir.global internal constant @g_ftyp("ftyp")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_obj_load(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  // media/view.mlir
  llvm.func @image_probe(!llvm.ptr, i64) -> i64
  llvm.func @image_format_name(i64) -> !llvm.ptr
  llvm.func @image_size(i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @image_view(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_hub_state() -> !llvm.ptr
  llvm.func @viewer_window_open_buf(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_sleep(!llvm.ptr, i64) -> i64
  llvm.func @sh_job_gate(!llvm.ptr) -> i64
  llvm.func @image_decode_argb(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scale_fit(i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @resize_png(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.mlir.global external constant @sh_usage_resize() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_resize("resize\00")
  llvm.mlir.global internal constant @m_resize("resize: \00")
  llvm.mlir.global internal constant @m_arrow(" -> \00")
  llvm.mlir.global internal constant @m_tiles(", tiles \00")
  llvm.mlir.global internal constant @m_inflight(", in flight \00")
  llvm.mlir.global internal constant @m_of(" of \00")
  llvm.mlir.global internal constant @m_bytes_sp(" bytes, previews \00")
  llvm.mlir.global internal constant @m_png(", png 0x\00")
  llvm.func @jpeg_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @png_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @gif_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @webp_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  // audio and container parsers (media/codec/*.mlir, media/asc.mlir)
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @aiff_parse_comm(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @aiff_parse_ssnd(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @aiff_rate(i64, i64) -> i64
  llvm.func @flac_parse_streaminfo(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @flac_parse_frame(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ogg_parse_page(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ogg_verify_crc(!llvm.ptr, i64) -> i64
  llvm.func @opus_parse_head(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @opus_parse_tags(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @opuspkt_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @id3v2_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @mpgaudio_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @aac_adts_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @mpegts_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @mpegts_parse_adaptation(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @midi_parse_header(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @midi_parse_track(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @avif_parse_ftyp(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @asc_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  // streaming playback (media/source.mlir, media/sink.mlir,
  // media/netsrc.mlir, media/mediasched.mlir, store/object.mlir)
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @au_src_open(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @au_src_info(!llvm.ptr, !llvm.ptr)
  llvm.func @obj_class(!llvm.ptr, i64) -> i64
  llvm.func @obj_asset_set(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @au_src_start(!llvm.ptr) -> i64
  llvm.func @au_src_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_src_take(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_src_stat(!llvm.ptr, i64) -> i64
  llvm.func @au_src_close(!llvm.ptr)
  llvm.func @au_chain_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @au_chain_render(!llvm.ptr) -> i64
  llvm.func @au_chain_passthrough(!llvm.ptr) -> i64
  llvm.func @au_chain_resampler(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_chain_free(!llvm.ptr)
  llvm.func @au_resampler_taps(!llvm.ptr) -> i64
  llvm.func @au_resampler_ratio(!llvm.ptr) -> i64
  llvm.func @au_sink_negotiate(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @au_sink_new(i64, i64, i64) -> !llvm.ptr
  llvm.func @au_sink_set_format(!llvm.ptr, i64) -> i64
  llvm.func @au_sink_format(!llvm.ptr) -> i64
  llvm.func @au_sink_clipped(!llvm.ptr) -> i64
  llvm.func @au_fmt_name(i64) -> !llvm.ptr
  llvm.func @netsrc_new(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @netsrc_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @netsrc_jb(!llvm.ptr) -> !llvm.ptr
  llvm.func @netsrc_clock(!llvm.ptr) -> f64
  llvm.func @au_chain_steer(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @netsrc_free(!llvm.ptr)
  llvm.func @jb_stat(!llvm.ptr, i64) -> i64
  llvm.func @jb_ratio(!llvm.ptr) -> f64
  llvm.func @audio_play_start_fn(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @audio_play_join(!llvm.ptr) -> i64
  llvm.func @audio_play_stat(!llvm.ptr, i64) -> i64
  llvm.func @audio_play_free(!llvm.ptr)
  llvm.func @snd_available() -> i1
  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @be32_ld(!llvm.ptr) -> i64

  //===-- output helpers ---------------------------------------------------===//

  func.func private @s(%ctx: !llvm.ptr, %g: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %g) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @u(%ctx: !llvm.ptr, %v: i64) {
    %r = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  // Four characters at p (a brand / fourcc).
  func.func private @fourcc(%ctx: !llvm.ptr, %p: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %r = llvm.call @sh_write(%ctx, %p, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }
  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @b8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @be32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @be32_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }
  // The n bytes at buf + off equal tag (inside len).
  func.func private @is(%buf: !llvm.ptr, %len: i64, %off: i64, %tag: !llvm.ptr, %n: i64) -> i1 {
    %z = arith.constant 0 : i32
    %end = arith.addi %off, %n : i64
    %fits = arith.cmpi ule, %end, %len : i64
    %r = scf.if %fits -> (i1) {
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcmp(%p, %tag, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %m, %z : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  // "media: " prefix.
  func.func private @mline(%ctx: !llvm.ptr) {
    %p = llvm.mlir.addressof @m_media : !llvm.ptr
    func.call @s(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  //===-- typed assets ------------------------------------------------------===//

  // Records the typed descriptor {fmt, a, b, c} of object `id` of the
  // default store when it is an asset of class `class` (store/asset.mlir);
  // a byte object or another class gets none.  0 | the store's error
  // (reported by the caller).
  func.func private @asset_note(%st: !llvm.ptr, %id: i64, %class: i64, %fmt: i64, %a: i64, %b: i64, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cl = llvm.call @obj_class(%st, %id) : (!llvm.ptr, i64) -> i64
    %match = arith.cmpi eq, %cl, %class : i64
    %r = scf.if %match -> (i64) {
      %dsz = layout.size @asset_desc
      %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %fmt, %d, @asset_desc::@fmt : i64, !llvm.ptr
      layout.store %a, %d, @asset_desc::@a : i64, !llvm.ptr
      layout.store %b, %d, @asset_desc::@b : i64, !llvm.ptr
      layout.store %c, %d, @asset_desc::@c : i64, !llvm.ptr
      %x = llvm.call @obj_asset_set(%st, %id, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %clbad = arith.cmpi slt, %cl, %c0 : i64
      %x = arith.select %clbad, %cl, %c0 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- resize -------------------------------------------------------------===//

  // resize <id> <w> <h>: the image fitted into w x h, as a new PNG object.
  func.func @sh_cmd_resize(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %what = llvm.mlir.addressof @s_resize : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %four = arith.cmpi eq, %argc, %c4 : i64
    %wp = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.getelementptr %wp[1] : (!llvm.ptr) -> !llvm.ptr, i64
    cf.cond_br %four, ^args, ^usage
  ^args:
    %okw_v, %okw_e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %okw_z = arith.constant 0 : i64
    %okw = arith.cmpi eq, %okw_e, %okw_z : i64
    %okw_old = llvm.load %wp : !llvm.ptr -> i64
    %okw_s = arith.select %okw, %okw_v, %okw_old : i64
    llvm.store %okw_s, %wp : i64, !llvm.ptr
    %okh_v, %okh_e = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %okh_z = arith.constant 0 : i64
    %okh = arith.cmpi eq, %okh_e, %okh_z : i64
    %okh_old = llvm.load %hp : !llvm.ptr -> i64
    %okh_s = arith.select %okh, %okh_v, %okh_old : i64
    llvm.store %okh_s, %hp : i64, !llvm.ptr
    %w = llvm.load %wp : !llvm.ptr -> i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %max = arith.constant 16384 : i64
    %w0 = arith.cmpi ugt, %w, %c0 : i64
    %h0 = arith.cmpi ugt, %h, %c0 : i64
    %w1 = arith.cmpi ule, %w, %max : i64
    %h1 = arith.cmpi ule, %h, %max : i64
    %a0 = arith.andi %okw, %okh : i1
    %a1 = arith.andi %w0, %h0 : i1
    %a2 = arith.andi %w1, %h1 : i1
    %a3 = arith.andi %a0, %a1 : i1
    %good = arith.andi %a3, %a2 : i1
    cf.cond_br %good, ^load, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_resize : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^load:
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rl = llvm.call @sh_obj_load(%ctx, %c1, %bufp, %lenp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %lok = arith.cmpi eq, %rl, %c0 : i64
    cf.cond_br %lok, ^decode, ^ret(%rl : i64)
  ^decode:
    %buf = llvm.load %bufp : !llvm.ptr -> !llvm.ptr
    %len = llvm.load %lenp : !llvm.ptr -> i64
    %info = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rd = llvm.call @image_decode_argb(%buf, %len, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %dok = arith.cmpi eq, %rd, %c0 : i64
    cf.cond_br %dok, ^resize, ^fail(%rd : i64)
  ^resize:
    %src = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
    %sw = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %sh = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %fit = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %rf = llvm.call @scale_fit(%sw, %sh, %w, %h, %fit) : (i64, i64, i64, i64, !llvm.ptr) -> i64
    %dw = func.call @ld(%fit, %c0) : (!llvm.ptr, i64) -> i64
    %dh = func.call @ld(%fit, %c1) : (!llvm.ptr, i64) -> i64
    %out = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %gate = llvm.mlir.addressof @sh_job_gate : !llvm.ptr
    %n = llvm.call @resize_png(%src, %sw, %sh, %dw, %dh, %gate, %ctx, %out) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    %rok = arith.cmpi sgt, %n, %c0 : i64
    cf.cond_br %rok, ^store(%n : i64), ^fail(%n : i64)
  ^store(%nb: i64):
    %png = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^nostore(%png : !llvm.ptr), ^create(%png, %st : !llvm.ptr, !llvm.ptr)
  ^nostore(%p1: !llvm.ptr):
    llvm.call @free(%p1) : (!llvm.ptr) -> ()
    cf.br ^fail(%enodev : i64)
  ^create(%p2: !llvm.ptr, %st2: !llvm.ptr):
    %id = llvm.call @obj_create(%st2, %c0, %p2, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %idok = arith.cmpi sge, %id, %c0 : i64
    // With the desktop running the result opens in a viewer window (the
    // display preview is the desktop-less form); titled by its size.
    %hub = llvm.call @desk_hub_state() : () -> !llvm.ptr
    %desk = llvm.icmp "ne" %hub, %null : !llvm.ptr
    %showit = arith.andi %idok, %desk : i1
    %vr = scf.if %showit -> (i64) {
      %title = llvm.mlir.addressof @m_resize : !llvm.ptr
      %c6t = arith.constant 6 : i64
      %vwin = llvm.call @viewer_window_open_buf(%p2, %nb, %title, %c6t, %null) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %wneg = arith.cmpi slt, %vwin, %c0 : i64
      %we = arith.select %wneg, %vwin, %c0 : i64
      scf.yield %we : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @free(%p2) : (!llvm.ptr) -> ()
    cf.cond_br %idok, ^commit(%id : i64), ^fail(%id : i64)
  ^commit(%id2: i64):
    %cm = llvm.call @store_commit(%st2, %c0) : (!llvm.ptr, i64) -> i64
    %cmok = arith.cmpi sge, %cm, %c0 : i64
    cf.cond_br %cmok, ^report(%id2 : i64), ^fail(%cm : i64)
  ^report(%id3: i64):
    // "resize: SWxSH -> DWxDH, tiles T, in flight K of B bytes, previews P,
    // png 0x<id> N bytes"
    %x = llvm.mlir.addressof @m_x : !llvm.ptr
    %m0 = llvm.mlir.addressof @m_resize : !llvm.ptr
    func.call @s(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %sw) : (!llvm.ptr, i64) -> ()
    func.call @s(%ctx, %x) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %sh) : (!llvm.ptr, i64) -> ()
    %m1 = llvm.mlir.addressof @m_arrow : !llvm.ptr
    func.call @s(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %dw) : (!llvm.ptr, i64) -> ()
    func.call @s(%ctx, %x) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %dh) : (!llvm.ptr, i64) -> ()
    %t = func.call @ld(%out, %c1) : (!llvm.ptr, i64) -> i64
    %k = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
    %ib = func.call @ld(%out, %c3) : (!llvm.ptr, i64) -> i64
    %pv = func.call @ld(%out, %c4) : (!llvm.ptr, i64) -> i64
    %m2 = llvm.mlir.addressof @m_tiles : !llvm.ptr
    func.call @s(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %t) : (!llvm.ptr, i64) -> ()
    %m3 = llvm.mlir.addressof @m_inflight : !llvm.ptr
    func.call @s(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %k) : (!llvm.ptr, i64) -> ()
    %m4 = llvm.mlir.addressof @m_of : !llvm.ptr
    func.call @s(%ctx, %m4) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %ib) : (!llvm.ptr, i64) -> ()
    %m5 = llvm.mlir.addressof @m_bytes_sp : !llvm.ptr
    func.call @s(%ctx, %m5) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %pv) : (!llvm.ptr, i64) -> ()
    %m6 = llvm.mlir.addressof @m_png : !llvm.ptr
    func.call @s(%ctx, %m6) : (!llvm.ptr, !llvm.ptr) -> ()
    %hx = llvm.call @sh_puthex(%ctx, %id3) : (!llvm.ptr, i64) -> i64
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %nb) : (!llvm.ptr, i64) -> ()
    %m7 = llvm.mlir.addressof @m_bytes : !llvm.ptr
    func.call @s(%ctx, %m7) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %vok = arith.cmpi eq, %vr, %c0 : i64
    cf.cond_br %vok, ^ret(%c0 : i64), ^fail(%vr : i64)
  ^fail(%e: i64):
    %rfail = llvm.call @sh_fail(%ctx, %what, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%rfail : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- view ---------------------------------------------------------------===//

  func.func @sh_cmd_view(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    cf.cond_br %two, ^load, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_view : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^load:
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rl = llvm.call @sh_obj_load(%ctx, %c1, %bufp, %lenp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %lok = arith.cmpi eq, %rl, %c0 : i64
    cf.cond_br %lok, ^decode, ^ret(%rl : i64)
  ^decode:
    %buf = llvm.load %bufp : !llvm.ptr -> !llvm.ptr
    %len = llvm.load %lenp : !llvm.ptr -> i64
    %c6 = arith.constant 6 : i64
    %info = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %sleep = llvm.mlir.addressof @sh_sleep : !llvm.ptr
    // With the desktop running the image opens in a viewer window
    // (desktop/viewerwin.mlir), titled by the object's id; else it is
    // shown on the whole display.
    %hub = llvm.call @desk_hub_state() : () -> !llvm.ptr
    %nullh = llvm.mlir.zero : !llvm.ptr
    %desk = llvm.icmp "ne" %hub, %nullh : !llvm.ptr
    %rd = scf.if %desk -> (i64) {
      %c3z = arith.constant 3 : i64
      scf.for %i = %c3z to %c6 step %c1 : i64 {
        func.call @st(%info, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      %ta = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      %tl = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
      %w = llvm.call @viewer_window_open_buf(%buf, %len, %ta, %tl, %info) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %wneg = arith.cmpi slt, %w, %c0 : i64
      %we = arith.select %wneg, %w, %c0 : i64
      scf.yield %we : i64
    } else {
      %x = llvm.call @image_view(%buf, %len, %c1, %info, %sleep, %ctx) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %what = llvm.mlir.addressof @s_view : !llvm.ptr
    %dok = arith.cmpi eq, %rd, %c0 : i64
    cf.cond_br %dok, ^show, ^fail(%rd : i64)
  ^show:
    %fmt = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %w = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    // An image asset keeps its typed descriptor (format, size, 4 bytes
    // per decoded pixel).
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ia = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %ial = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
    %ipe = llvm.call @sh_parse_u64(%ia, %ial, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %vid = llvm.load %idp : !llvm.ptr -> i64
    %vst = llvm.call @store_default() : () -> !llvm.ptr
    %kimg = layout.constant @ASSET_IMAGE
    %c4b = arith.constant 4 : i64
    %an = func.call @asset_note(%vst, %vid, %kimg, %fmt, %w, %h, %c4b) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %anok = arith.cmpi eq, %an, %c0 : i64
    cf.cond_br %anok, ^print, ^fail(%an : i64)
  ^print:
    %mv = llvm.mlir.addressof @m_view : !llvm.ptr
    func.call @s(%ctx, %mv) : (!llvm.ptr, !llvm.ptr) -> ()
    %name = llvm.call @image_format_name(%fmt) : (i64) -> !llvm.ptr
    func.call @s(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %w) : (!llvm.ptr, i64) -> ()
    %x = llvm.mlir.addressof @m_x : !llvm.ptr
    func.call @s(%ctx, %x) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %h) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %cached = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %c4 = arith.constant 4 : i64
    %partial = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %hit = arith.cmpi ne, %cached, %c0 : i64
    %some = arith.cmpi ne, %partial, %c0 : i64
    scf.if %hit {
      %m = llvm.mlir.addressof @m_view_cached : !llvm.ptr
      func.call @s(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    scf.if %some {
      %m = llvm.mlir.addressof @m_view : !llvm.ptr
      func.call @s(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %partial) : (!llvm.ptr, i64) -> ()
      %mp = llvm.mlir.addressof @m_view_partial : !llvm.ptr
      func.call @s(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%c0 : i64)
  ^fail(%e: i64):
    %ecanceled = arith.constant -125 : i64
    %cut = arith.cmpi eq, %e, %ecanceled : i64
    scf.if %cut {
      %c5 = arith.constant 5 : i64
      %rows = func.call @ld(%info, %c5) : (!llvm.ptr, i64) -> i64
      %m = llvm.mlir.addressof @m_view_cut : !llvm.ptr
      func.call @s(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %rows) : (!llvm.ptr, i64) -> ()
      %mr = llvm.mlir.addressof @m_view_rows : !llvm.ptr
      func.call @s(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    %rf = llvm.call @sh_fail(%ctx, %what, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%rf : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- media: images ------------------------------------------------------===//

  // "media: <fmt> WxH" plus the format's header details; 1 when buf is an
  // image.
  func.func private @m_image(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %fmt = llvm.call @image_probe(%buf, %len) : (!llvm.ptr, i64) -> i64
    %none = arith.cmpi eq, %fmt, %c0 : i64
    cf.cond_br %none, ^no, ^head
  ^head:
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %name = llvm.call @image_format_name(%fmt) : (i64) -> !llvm.ptr
    func.call @mline(%ctx) : (!llvm.ptr) -> ()
    func.call @s(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    %rsz = llvm.call @image_size(%fmt, %buf, %len, %info) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %szok = arith.cmpi eq, %rsz, %c0 : i64
    scf.if %szok {
      func.call @wxh(%ctx, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    cf.switch %fmt : i64, [
      default: ^end,
      1: ^png,
      2: ^gif,
      3: ^jpeg,
      6: ^webp
    ]
  ^jpeg:
    %rj = llvm.call @jpeg_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %jok = arith.cmpi eq, %rj, %c0 : i64
    cf.cond_br %jok, ^jpeg_print, ^end
  ^jpeg_print:
    %nc = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %nc) : (!llvm.ptr, i64) -> ()
    %mcomp = llvm.mlir.addressof @m_components : !llvm.ptr
    func.call @s(%ctx, %mcomp) : (!llvm.ptr, !llvm.ptr) -> ()
    %prog = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %isprog = arith.cmpi eq, %prog, %c1 : i64
    %mp = llvm.mlir.addressof @m_progressive : !llvm.ptr
    %mb = llvm.mlir.addressof @m_baseline : !llvm.ptr
    %pm = arith.select %isprog, %mp, %mb : !llvm.ptr
    func.call @s(%ctx, %pm) : (!llvm.ptr, !llvm.ptr) -> ()
    %jf = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %hasj = arith.cmpi sge, %jf, %c0 : i64
    scf.if %hasj {
      %mj = llvm.mlir.addressof @m_jfif : !llvm.ptr
      func.call @s(%ctx, %mj) : (!llvm.ptr, !llvm.ptr) -> ()
      %maj = arith.shrui %jf, %c8 : i64
      %min = arith.andi %jf, %c255 : i64
      func.call @u(%ctx, %maj) : (!llvm.ptr, i64) -> ()
      %md = llvm.mlir.addressof @m_dot : !llvm.ptr
      func.call @s(%ctx, %md) : (!llvm.ptr, !llvm.ptr) -> ()
      %c10 = arith.constant 10 : i64
      %lt10 = arith.cmpi ult, %min, %c10 : i64
      scf.if %lt10 {
        %zero = arith.constant 48 : i8
        %z = llvm.call @sh_putc(%ctx, %zero) : (!llvm.ptr, i8) -> i64
      }
      func.call @u(%ctx, %min) : (!llvm.ptr, i64) -> ()
      %mden = llvm.mlir.addressof @m_density : !llvm.ptr
      func.call @s(%ctx, %mden) : (!llvm.ptr, !llvm.ptr) -> ()
      %xd = func.call @ld(%info, %c6) : (!llvm.ptr, i64) -> i64
      %yd = func.call @ld(%info, %c7) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %xd) : (!llvm.ptr, i64) -> ()
      %mx = llvm.mlir.addressof @m_x : !llvm.ptr
      func.call @s(%ctx, %mx) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %yd) : (!llvm.ptr, i64) -> ()
      %units = func.call @ld(%info, %c5) : (!llvm.ptr, i64) -> i64
      %un = llvm.mlir.addressof @m_units_none : !llvm.ptr
      %ud = llvm.mlir.addressof @m_units_dpi : !llvm.ptr
      %uc = llvm.mlir.addressof @m_units_dpcm : !llvm.ptr
      %is1 = arith.cmpi eq, %units, %c1 : i64
      %is2 = arith.cmpi eq, %units, %c2 : i64
      %u2 = arith.select %is2, %uc, %un : !llvm.ptr
      %u1 = arith.select %is1, %ud, %u2 : !llvm.ptr
      func.call @s(%ctx, %u1) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    cf.br ^end
  ^png:
    %rp = llvm.call @png_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %rp, %c0 : i64
    cf.cond_br %pok, ^png_print, ^end
  ^png_print:
    %mdep = llvm.mlir.addressof @m_depth : !llvm.ptr
    func.call @s(%ctx, %mdep) : (!llvm.ptr, !llvm.ptr) -> ()
    %dep = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %dep) : (!llvm.ptr, i64) -> ()
    %mct = llvm.mlir.addressof @m_ctype : !llvm.ptr
    func.call @s(%ctx, %mct) : (!llvm.ptr, !llvm.ptr) -> ()
    %ct = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %ct) : (!llvm.ptr, i64) -> ()
    %il = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %isil = arith.cmpi eq, %il, %c1 : i64
    scf.if %isil {
      %mil = llvm.mlir.addressof @m_interlaced : !llvm.ptr
      func.call @s(%ctx, %mil) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    cf.br ^end
  ^gif:
    %rg = llvm.call @gif_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %gok = arith.cmpi eq, %rg, %c0 : i64
    cf.cond_br %gok, ^gif_print, ^end
  ^gif_print:
    func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    %ni = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %ni) : (!llvm.ptr, i64) -> ()
    %mim = llvm.mlir.addressof @m_images : !llvm.ptr
    func.call @s(%ctx, %mim) : (!llvm.ptr, !llvm.ptr) -> ()
    %loops = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %hasl = arith.cmpi sge, %loops, %c0 : i64
    scf.if %hasl {
      %ml = llvm.mlir.addressof @m_loop : !llvm.ptr
      func.call @s(%ctx, %ml) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %loops) : (!llvm.ptr, i64) -> ()
    } else {
      %mn = llvm.mlir.addressof @m_noloop : !llvm.ptr
      func.call @s(%ctx, %mn) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    cf.br ^end
  ^webp:
    %rw = llvm.call @webp_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %wok = arith.cmpi eq, %rw, %c0 : i64
    cf.cond_br %wok, ^webp_print, ^end
  ^webp_print:
    %kind = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %ll = arith.cmpi eq, %kind, %c1 : i64
    %mll = llvm.mlir.addressof @m_lossless : !llvm.ptr
    %mly = llvm.mlir.addressof @m_lossy : !llvm.ptr
    %km = arith.select %ll, %mll, %mly : !llvm.ptr
    func.call @s(%ctx, %km) : (!llvm.ptr, !llvm.ptr) -> ()
    %al = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %hasa = arith.cmpi ne, %al, %c0 : i64
    scf.if %hasa {
      %ma = llvm.mlir.addressof @m_alpha : !llvm.ptr
      func.call @s(%ctx, %ma) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    cf.br ^end
  ^end:
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^no:
    return %c0 : i64
  }

  // "WxH" from info[0], info[1].
  func.func private @wxh(%ctx: !llvm.ptr, %info: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %w = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %w) : (!llvm.ptr, i64) -> ()
    %x = llvm.mlir.addressof @m_x : !llvm.ptr
    func.call @s(%ctx, %x) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %h) : (!llvm.ptr, i64) -> ()
    return
  }

  //===-- media: audio files -------------------------------------------------===//

  // "<rate> Hz <ch> ch <bits> bit <frames> frames".
  func.func private @rcbf(%ctx: !llvm.ptr, %rate: i64, %ch: i64, %bits: i64, %frames: i64) {
    func.call @u(%ctx, %rate) : (!llvm.ptr, i64) -> ()
    %mhz = llvm.mlir.addressof @m_hz : !llvm.ptr
    func.call @s(%ctx, %mhz) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %ch) : (!llvm.ptr, i64) -> ()
    %mch = llvm.mlir.addressof @m_ch : !llvm.ptr
    func.call @s(%ctx, %mch) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %bits) : (!llvm.ptr, i64) -> ()
    %mbit = llvm.mlir.addressof @m_bit : !llvm.ptr
    func.call @s(%ctx, %mbit) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %frames) : (!llvm.ptr, i64) -> ()
    %mfr = llvm.mlir.addressof @m_frames : !llvm.ptr
    func.call @s(%ctx, %mfr) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // WAV format name for wav_parse's format code.
  func.func private @wav_name(%tag: i64) -> !llvm.ptr {
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %pcm = llvm.mlir.addressof @f_pcm : !llvm.ptr
    %alaw = llvm.mlir.addressof @f_alaw : !llvm.ptr
    %mulaw = llvm.mlir.addressof @f_mulaw : !llvm.ptr
    %ima = llvm.mlir.addressof @f_ima : !llvm.ptr
    %a = arith.cmpi eq, %tag, %c6 : i64
    %m = arith.cmpi eq, %tag, %c7 : i64
    %i = arith.cmpi eq, %tag, %c17 : i64
    %r3 = arith.select %i, %ima, %pcm : !llvm.ptr
    %r2 = arith.select %m, %mulaw, %r3 : !llvm.ptr
    %r1 = arith.select %a, %alaw, %r2 : !llvm.ptr
    return %r1 : !llvm.ptr
  }

  // Frames of a parsed WAV (info as wav_parse).
  func.func private @wav_frames(%info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %tag = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %ch = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %bits = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %dlen = func.call @ld(%info, %c7) : (!llvm.ptr, i64) -> i64
    %align = func.call @ld(%info, %c8) : (!llvm.ptr, i64) -> i64
    %ima = arith.cmpi eq, %tag, %c17 : i64
    %r = scf.if %ima -> (i64) {
      // 1 + 2 (align - 4 ch) / ch frames per whole block.
      %hdrs = arith.muli %ch, %c4 : i64
      %body = arith.subi %align, %hdrs : i64
      %b2 = arith.muli %body, %c2 : i64
      %per = arith.divui %b2, %ch : i64
      %spb = arith.addi %per, %c1 : i64
      %blocks = arith.divui %dlen, %align : i64
      %f = arith.muli %blocks, %spb : i64
      scf.yield %f : i64
    } else {
      %bytes = arith.shrui %bits, %c3 : i64
      %fb = arith.muli %bytes, %ch : i64
      %f = arith.divui %dlen, %fb : i64
      scf.yield %f : i64
    }
    return %r : i64
  }

  func.func private @m_wav(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      func.call @mline(%ctx) : (!llvm.ptr) -> ()
      %fw = llvm.mlir.addressof @f_wav : !llvm.ptr
      func.call @s(%ctx, %fw) : (!llvm.ptr, !llvm.ptr) -> ()
      %tag = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
      %name = func.call @wav_name(%tag) : (i64) -> !llvm.ptr
      func.call @s(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
      %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
      func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
      %ch = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
      %rate = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
      %bits = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
      %frames = func.call @wav_frames(%info) : (!llvm.ptr) -> i64
      func.call @rcbf(%ctx, %rate, %ch, %bits, %frames) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    %v = arith.extui %ok : i1 to i64
    return %v : i64
  }

  func.func private @m_aiff(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %info = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @aiff_parse_comm(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c5 : i64
    scf.if %ok {
      func.call @mline(%ctx) : (!llvm.ptr) -> ()
      %fa = llvm.mlir.addressof @f_aiff : !llvm.ptr
      func.call @s(%ctx, %fa) : (!llvm.ptr, !llvm.ptr) -> ()
      %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
      func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
      %ch = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
      %frames = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
      %bits = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
      %exp = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
      %mant = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
      %rate = llvm.call @aiff_rate(%exp, %mant) : (i64, i64) -> i64
      func.call @rcbf(%ctx, %rate, %ch, %bits, %frames) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %ss = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %rs = llvm.call @aiff_parse_ssnd(%buf, %len, %ss) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %sok = arith.cmpi eq, %rs, %c4 : i64
      scf.if %sok {
        %mc = llvm.mlir.addressof @m_comma : !llvm.ptr
        func.call @s(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
        %bytes = func.call @ld(%ss, %c2) : (!llvm.ptr, i64) -> i64
        func.call @u(%ctx, %bytes) : (!llvm.ptr, i64) -> ()
        %mb = llvm.mlir.addressof @m_bytes : !llvm.ptr
        func.call @s(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    %v = arith.extui %ok : i1 to i64
    return %v : i64
  }

  func.func private @m_flac(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %m24 = arith.constant 16777215 : i64
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @flac_parse_streaminfo(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c8 : i64
    scf.if %ok {
      func.call @mline(%ctx) : (!llvm.ptr) -> ()
      %ff = llvm.mlir.addressof @f_flac : !llvm.ptr
      func.call @s(%ctx, %ff) : (!llvm.ptr, !llvm.ptr) -> ()
      %rate = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
      %ch = func.call @ld(%info, %c5) : (!llvm.ptr, i64) -> i64
      %bits = func.call @ld(%info, %c6) : (!llvm.ptr, i64) -> i64
      %total = func.call @ld(%info, %c7) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %rate) : (!llvm.ptr, i64) -> ()
      %mhz = llvm.mlir.addressof @m_hz : !llvm.ptr
      func.call @s(%ctx, %mhz) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %ch) : (!llvm.ptr, i64) -> ()
      %mch = llvm.mlir.addressof @m_ch : !llvm.ptr
      func.call @s(%ctx, %mch) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %bits) : (!llvm.ptr, i64) -> ()
      %mbit = llvm.mlir.addressof @m_bit : !llvm.ptr
      func.call @s(%ctx, %mbit) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %total) : (!llvm.ptr, i64) -> ()
      %mbl = llvm.mlir.addressof @m_blocks : !llvm.ptr
      func.call @s(%ctx, %mbl) : (!llvm.ptr, !llvm.ptr) -> ()
      %bmin = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
      %bmax = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %bmin) : (!llvm.ptr, i64) -> ()
      %mdd = llvm.mlir.addressof @m_dotdot : !llvm.ptr
      func.call @s(%ctx, %mdd) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %bmax) : (!llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      // Metadata blocks (RFC 9639 8.1): {last flag, type} byte, 24-bit
      // length; the first frame follows the last one.
      %w:2 = scf.while (%pos = %c4, %last = %c0) : (i64, i64) -> (i64, i64) {
        %h4 = arith.addi %pos, %c4 : i64
        %in = arith.cmpi ule, %h4, %len : i64
        %more = arith.cmpi eq, %last, %c0 : i64
        %go = arith.andi %in, %more : i1
        scf.condition(%go) %pos, %last : i64, i64
      } do {
      ^bb0(%pos: i64, %last: i64):
        %hb = func.call @b8(%buf, %pos) : (!llvm.ptr, i64) -> i64
        %lf = arith.andi %hb, %c128 : i64
        %w32 = func.call @be32(%buf, %pos) : (!llvm.ptr, i64) -> i64
        %blen = arith.andi %w32, %m24 : i64
        %p4 = arith.addi %pos, %c4 : i64
        %next = arith.addi %p4, %blen : i64
        scf.yield %next, %lf : i64, i64
      }
      %ended = arith.cmpi ne, %w#1, %c0 : i64
      %inb = arith.cmpi ult, %w#0, %len : i64
      %hasframe = arith.andi %ended, %inb : i1
      scf.if %hasframe {
        %fp = llvm.getelementptr %buf[%w#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %left = arith.subi %len, %w#0 : i64
        %fi = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
        %rf = llvm.call @flac_parse_frame(%fp, %left, %fi) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %fok = arith.cmpi eq, %rf, %c5 : i64
        scf.if %fok {
          func.call @mline(%ctx) : (!llvm.ptr) -> ()
          %mff = llvm.mlir.addressof @f_flacframe : !llvm.ptr
          func.call @s(%ctx, %mff) : (!llvm.ptr, !llvm.ptr) -> ()
          %bs = func.call @ld(%fi, %c1) : (!llvm.ptr, i64) -> i64
          func.call @u(%ctx, %bs) : (!llvm.ptr, i64) -> ()
          %msm = llvm.mlir.addressof @m_samples : !llvm.ptr
          func.call @s(%ctx, %msm) : (!llvm.ptr, !llvm.ptr) -> ()
          %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
          func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
          %frate = func.call @ld(%fi, %c2) : (!llvm.ptr, i64) -> i64
          %fch = func.call @ld(%fi, %c3) : (!llvm.ptr, i64) -> i64
          %fbits = func.call @ld(%fi, %c4) : (!llvm.ptr, i64) -> i64
          func.call @u(%ctx, %frate) : (!llvm.ptr, i64) -> ()
          func.call @s(%ctx, %mhz) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @u(%ctx, %fch) : (!llvm.ptr, i64) -> ()
          func.call @s(%ctx, %mch) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @u(%ctx, %fbits) : (!llvm.ptr, i64) -> ()
          %mbitw = llvm.mlir.addressof @m_bitword : !llvm.ptr
          func.call @s(%ctx, %mbitw) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
      }
    }
    %v = arith.extui %ok : i1 to i64
    return %v : i64
  }

  //===-- media: ogg / opus --------------------------------------------------===//

  // Ogg pages: one line per page (up to 3), OpusHead / OpusTags / the first
  // audio packet.
  func.func private @m_ogg(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c255 = arith.constant 255 : i64
    %ogg = llvm.mlir.addressof @g_ogg : !llvm.ptr
    %is = func.call @is(%buf, %len, %c0, %ogg, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %is, ^pages, ^no
  ^pages:
    %out = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    // Up to 3 pages: the chain is walked first (each page's position
    // depends on the previous one's size), recording per page {position,
    // serial, sequence, first packet length, fits}; the CRCs are then
    // verified in parallel, one page per iteration; the lines are printed
    // in page order.
    %c15 = arith.constant 15 : i64
    %recs = llvm.alloca %c15 x i64 : (i64) -> !llvm.ptr
    %crcs = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %w:3 = scf.while (%pos = %c0, %k = %c0, %cnt = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %k, %c3 : i64
      %p27 = arith.addi %pos, %c27 : i64
      %in = arith.cmpi ule, %p27, %len : i64
      %go = arith.andi %more, %in : i1
      scf.condition(%go) %pos, %k, %cnt : i64, i64, i64
    } do {
    ^bb0(%pos: i64, %k: i64, %cnt: i64):
      %page = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left = arith.subi %len, %pos : i64
      %rp = llvm.call @ogg_parse_page(%page, %left, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %pok = arith.cmpi eq, %rp, %c5 : i64
      %nx:3 = scf.if %pok -> (i64, i64, i64) {
        %nseg = func.call @b8(%page, %c26) : (!llvm.ptr, i64) -> i64
        // First packet: lacing values up to the first one below 255.
        %fp:2 = scf.while (%i = %c0, %acc = %c0) : (i64, i64) -> (i64, i64) {
          %inr = arith.cmpi ult, %i, %nseg : i64
          scf.condition(%inr) %i, %acc : i64, i64
        } do {
        ^bb0(%i: i64, %acc: i64):
          %o = arith.addi %c27, %i : i64
          %v = func.call @b8(%page, %o) : (!llvm.ptr, i64) -> i64
          %a = arith.addi %acc, %v : i64
          %full = arith.cmpi eq, %v, %c255 : i64
          %i1 = arith.addi %i, %c1 : i64
          %stop = arith.select %full, %i1, %nseg : i64
          scf.yield %stop, %a : i64, i64
        }
        %size = func.call @ld(%out, %c4) : (!llvm.ptr, i64) -> i64
        %fits = arith.cmpi ule, %size, %left : i64
        %fz = arith.extui %fits : i1 to i64
        %serial = func.call @ld(%out, %c1) : (!llvm.ptr, i64) -> i64
        %seq = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
        %r0 = arith.muli %k, %c5 : i64
        func.call @st(%recs, %r0, %pos) : (!llvm.ptr, i64, i64) -> ()
        %r2 = arith.addi %r0, %c1 : i64
        func.call @st(%recs, %r2, %serial) : (!llvm.ptr, i64, i64) -> ()
        %r3 = arith.addi %r0, %c2 : i64
        func.call @st(%recs, %r3, %seq) : (!llvm.ptr, i64, i64) -> ()
        %r4 = arith.addi %r0, %c3 : i64
        func.call @st(%recs, %r4, %fp#1) : (!llvm.ptr, i64, i64) -> ()
        %r5 = arith.addi %r0, %c4 : i64
        func.call @st(%recs, %r5, %fz) : (!llvm.ptr, i64, i64) -> ()
        %np = arith.addi %pos, %size : i64
        %k1 = arith.addi %k, %c1 : i64
        %kn = arith.select %fits, %k1, %c3 : i64
        %cnt1 = arith.addi %cnt, %c1 : i64
        scf.yield %np, %kn, %cnt1 : i64, i64, i64
      } else {
        scf.yield %pos, %c3, %cnt : i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i64
    }
    // Pages recorded (a page that does not fit ends the walk after its own
    // line).
    work.parallel_for %c0 to %w#2 grain %c1 {
    ^bb0(%k: i64):
      %r0 = arith.muli %k, %c5 : i64
      %pos = func.call @ld(%recs, %r0) : (!llvm.ptr, i64) -> i64
      %page = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      // The page's own size, checked against the bytes left.
      %left = arith.subi %len, %pos : i64
      %crc = llvm.call @ogg_verify_crc(%page, %left) : (!llvm.ptr, i64) -> i64
      func.call @st(%crcs, %k, %crc) : (!llvm.ptr, i64, i64) -> ()
      work.parallel_yield
    }
    scf.for %k = %c0 to %w#2 step %c1 : i64 {
      %r0 = arith.muli %k, %c5 : i64
      %pos = func.call @ld(%recs, %r0) : (!llvm.ptr, i64) -> i64
      %r2 = arith.addi %r0, %c1 : i64
      %serial = func.call @ld(%recs, %r2) : (!llvm.ptr, i64) -> i64
      %r3 = arith.addi %r0, %c2 : i64
      %seq = func.call @ld(%recs, %r3) : (!llvm.ptr, i64) -> i64
      %r4 = arith.addi %r0, %c3 : i64
      %fpl = func.call @ld(%recs, %r4) : (!llvm.ptr, i64) -> i64
      %r5 = arith.addi %r0, %c4 : i64
      %fz = func.call @ld(%recs, %r5) : (!llvm.ptr, i64) -> i64
      %crc = func.call @ld(%crcs, %k) : (!llvm.ptr, i64) -> i64
      // Page line with the checksum verdict.
      func.call @mline(%ctx) : (!llvm.ptr) -> ()
      %fo = llvm.mlir.addressof @f_ogg : !llvm.ptr
      func.call @s(%ctx, %fo) : (!llvm.ptr, !llvm.ptr) -> ()
      %ms = llvm.mlir.addressof @m_serial : !llvm.ptr
      func.call @s(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
      %hx = llvm.call @sh_puthex(%ctx, %serial) : (!llvm.ptr, i64) -> i64
      %mq = llvm.mlir.addressof @m_seq : !llvm.ptr
      func.call @s(%ctx, %mq) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %seq) : (!llvm.ptr, i64) -> ()
      %crcok = arith.cmpi eq, %crc, %c0 : i64
      %mok = llvm.mlir.addressof @m_crcok : !llvm.ptr
      %mbad = llvm.mlir.addressof @m_crcbad : !llvm.ptr
      %mc = arith.select %crcok, %mok, %mbad : !llvm.ptr
      func.call @s(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      %fits = arith.cmpi ne, %fz, %c0 : i64
      scf.if %fits {
        %page = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %hlen0 = func.call @b8(%page, %c26) : (!llvm.ptr, i64) -> i64
        %hlen = arith.addi %hlen0, %c27 : i64
        %pay = llvm.getelementptr %page[%hlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @m_opus(%ctx, %pay, %fpl, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
    }
    return %c1 : i64
  ^no:
    return %c0 : i64
  }

  // Opus packets of an Ogg stream: page 0 OpusHead, page 1 OpusTags, page 2
  // the first audio packet.
  func.func private @m_opus(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %out = llvm.alloca %c10 x i64 : (i64) -> !llvm.ptr
    %head = llvm.mlir.addressof @g_opushead : !llvm.ptr
    %tags = llvm.mlir.addressof @g_opustags : !llvm.ptr
    %ishead = func.call @is(%p, %n, %c0, %head, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %istags = func.call @is(%p, %n, %c0, %tags, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %audio = arith.cmpi eq, %k, %c2 : i64
    scf.if %ishead {
      %r = llvm.call @opus_parse_head(%p, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c6 : i64
      scf.if %ok {
        func.call @mline(%ctx) : (!llvm.ptr) -> ()
        %fo = llvm.mlir.addressof @f_opus : !llvm.ptr
        func.call @s(%ctx, %fo) : (!llvm.ptr, !llvm.ptr) -> ()
        %ch = func.call @ld(%out, %c1) : (!llvm.ptr, i64) -> i64
        func.call @u(%ctx, %ch) : (!llvm.ptr, i64) -> ()
        %mp = llvm.mlir.addressof @m_preskip : !llvm.ptr
        func.call @s(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
        %pre = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
        func.call @u(%ctx, %pre) : (!llvm.ptr, i64) -> ()
        %mi = llvm.mlir.addressof @m_input : !llvm.ptr
        func.call @s(%ctx, %mi) : (!llvm.ptr, !llvm.ptr) -> ()
        %rate = func.call @ld(%out, %c3) : (!llvm.ptr, i64) -> i64
        func.call @u(%ctx, %rate) : (!llvm.ptr, i64) -> ()
        %mh = llvm.mlir.addressof @m_hz_end : !llvm.ptr
        func.call @s(%ctx, %mh) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    scf.if %istags {
      %r = llvm.call @opus_parse_tags(%p, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi sgt, %r, %c0 : i64
      scf.if %ok {
        func.call @mline(%ctx) : (!llvm.ptr) -> ()
        %ft = llvm.mlir.addressof @f_opustags : !llvm.ptr
        func.call @s(%ctx, %ft) : (!llvm.ptr, !llvm.ptr) -> ()
        %vl = func.call @ld(%out, %c0) : (!llvm.ptr, i64) -> i64
        func.call @u(%ctx, %vl) : (!llvm.ptr, i64) -> ()
        %mc = llvm.mlir.addressof @m_comments : !llvm.ptr
        func.call @s(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
        %nc = func.call @ld(%out, %c1) : (!llvm.ptr, i64) -> i64
        func.call @u(%ctx, %nc) : (!llvm.ptr, i64) -> ()
        %mce = llvm.mlir.addressof @m_commentsend : !llvm.ptr
        func.call @s(%ctx, %mce) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    %notmagic = arith.ori %ishead, %istags : i1
    %t = arith.constant true
    %plain = arith.xori %notmagic, %t : i1
    %pkt = arith.andi %audio, %plain : i1
    scf.if %pkt {
      %r = llvm.call @opuspkt_parse(%p, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c10 : i64
      scf.if %ok {
        func.call @mline(%ctx) : (!llvm.ptr) -> ()
        %fp = llvm.mlir.addressof @f_opuspkt : !llvm.ptr
        func.call @s(%ctx, %fp) : (!llvm.ptr, !llvm.ptr) -> ()
        %cfg = func.call @ld(%out, %c0) : (!llvm.ptr, i64) -> i64
        func.call @u(%ctx, %cfg) : (!llvm.ptr, i64) -> ()
        %mode = func.call @ld(%out, %c1) : (!llvm.ptr, i64) -> i64
        %ms = llvm.mlir.addressof @m_silk : !llvm.ptr
        %mh = llvm.mlir.addressof @m_hybrid : !llvm.ptr
        %mc = llvm.mlir.addressof @m_celt : !llvm.ptr
        %is0 = arith.cmpi eq, %mode, %c0 : i64
        %is1 = arith.cmpi eq, %mode, %c1 : i64
        %m1 = arith.select %is1, %mh, %mc : !llvm.ptr
        %m0 = arith.select %is0, %ms, %m1 : !llvm.ptr
        func.call @s(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
        %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
        func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
        %nf = func.call @ld(%out, %c6) : (!llvm.ptr, i64) -> i64
        func.call @u(%ctx, %nf) : (!llvm.ptr, i64) -> ()
        %mpf = llvm.mlir.addressof @m_pframes : !llvm.ptr
        func.call @s(%ctx, %mpf) : (!llvm.ptr, !llvm.ptr) -> ()
        %dur = func.call @ld(%out, %c7) : (!llvm.ptr, i64) -> i64
        func.call @u(%ctx, %dur) : (!llvm.ptr, i64) -> ()
        %mhm = llvm.mlir.addressof @m_halfms : !llvm.ptr
        func.call @s(%ctx, %mhm) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- media: MPEG audio, ID3, ADTS ---------------------------------------===//

  // An MPEG-1 layer III or ADTS frame header at buf; 1 when printed.
  func.func private @m_mpeg(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %ra = llvm.call @aac_adts_parse(%buf, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %isadts = arith.cmpi sgt, %ra, %c0 : i64
    cf.cond_br %isadts, ^adts, ^mp3
  ^adts:
    func.call @mline(%ctx) : (!llvm.ptr) -> ()
    %fa = llvm.mlir.addressof @f_adts : !llvm.ptr
    func.call @s(%ctx, %fa) : (!llvm.ptr, !llvm.ptr) -> ()
    %prof = func.call @ld(%out, %c0) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %prof) : (!llvm.ptr, i64) -> ()
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    %rate = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %rate) : (!llvm.ptr, i64) -> ()
    %mhz = llvm.mlir.addressof @m_hz : !llvm.ptr
    func.call @s(%ctx, %mhz) : (!llvm.ptr, !llvm.ptr) -> ()
    %ch = func.call @ld(%out, %c3) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %ch) : (!llvm.ptr, i64) -> ()
    %mfr = llvm.mlir.addressof @m_frame : !llvm.ptr
    func.call @s(%ctx, %mfr) : (!llvm.ptr, !llvm.ptr) -> ()
    %flen = func.call @ld(%out, %c4) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %flen) : (!llvm.ptr, i64) -> ()
    %mb = llvm.mlir.addressof @m_bytes : !llvm.ptr
    func.call @s(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> ()
    %crc = arith.cmpi eq, %ra, %c9 : i64
    scf.if %crc {
      %mc = llvm.mlir.addressof @m_crcword : !llvm.ptr
      func.call @s(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^mp3:
    %rm = llvm.call @mpgaudio_parse(%buf, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ismp3 = arith.cmpi eq, %rm, %c4 : i64
    cf.cond_br %ismp3, ^mp3_print, ^no
  ^mp3_print:
    func.call @mline(%ctx) : (!llvm.ptr) -> ()
    %fm = llvm.mlir.addressof @f_mp3 : !llvm.ptr
    func.call @s(%ctx, %fm) : (!llvm.ptr, !llvm.ptr) -> ()
    %br = func.call @ld(%out, %c0) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %br) : (!llvm.ptr, i64) -> ()
    %mbps = llvm.mlir.addressof @m_bps : !llvm.ptr
    func.call @s(%ctx, %mbps) : (!llvm.ptr, !llvm.ptr) -> ()
    %mr = func.call @ld(%out, %c1) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %mr) : (!llvm.ptr, i64) -> ()
    %mhz2 = llvm.mlir.addressof @m_hz : !llvm.ptr
    func.call @s(%ctx, %mhz2) : (!llvm.ptr, !llvm.ptr) -> ()
    %mch = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %mch) : (!llvm.ptr, i64) -> ()
    %mfr2 = llvm.mlir.addressof @m_frame : !llvm.ptr
    func.call @s(%ctx, %mfr2) : (!llvm.ptr, !llvm.ptr) -> ()
    %ml = func.call @ld(%out, %c3) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %ml) : (!llvm.ptr, i64) -> ()
    %mb2 = llvm.mlir.addressof @m_bytes : !llvm.ptr
    func.call @s(%ctx, %mb2) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^no:
    return %c0 : i64
  }

  // ID3v2 tag, then the audio stream after it.
  func.func private @m_id3(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @id3v2_parse(%buf, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c3 : i64
    scf.if %ok {
      func.call @mline(%ctx) : (!llvm.ptr) -> ()
      %fi = llvm.mlir.addressof @f_id3 : !llvm.ptr
      func.call @s(%ctx, %fi) : (!llvm.ptr, !llvm.ptr) -> ()
      %maj = func.call @ld(%out, %c0) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %maj) : (!llvm.ptr, i64) -> ()
      %mt = llvm.mlir.addressof @m_tag : !llvm.ptr
      func.call @s(%ctx, %mt) : (!llvm.ptr, !llvm.ptr) -> ()
      %size = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %size) : (!llvm.ptr, i64) -> ()
      %mb = llvm.mlir.addressof @m_bytes : !llvm.ptr
      func.call @s(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      %after = arith.addi %size, %c10 : i64
      %in = arith.cmpi ult, %after, %len : i64
      scf.if %in {
        %p = llvm.getelementptr %buf[%after] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %left = arith.subi %len, %after : i64
        %x = func.call @m_mpeg(%ctx, %p, %left) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
    }
    %v = arith.extui %ok : i1 to i64
    return %v : i64
  }

  //===-- media: MPEG-TS -----------------------------------------------------===//

  // Parsed packets among [lo, hi); their PIDs set in bitmap (8192 bits).
  func.func private @ts_count(%buf: !llvm.ptr, %lo: i64, %hi: i64, %bitmap: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c188 = arith.constant 188 : i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %n = scf.for %k = %lo to %hi step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %off = arith.muli %k, %c188 : i64
      %pkt = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @mpegts_parse(%pkt, %c188, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c4 : i64
      scf.if %ok {
        %pid = func.call @ld(%out, %c0) : (!llvm.ptr, i64) -> i64
        %wi = arith.shrui %pid, %c6 : i64
        %bi = arith.andi %pid, %c63 : i64
        %bit = arith.shli %c1, %bi : i64
        %wp = llvm.getelementptr %bitmap[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %old = llvm.atomicrmw _or %wp, %bit monotonic : !llvm.ptr, i64
      }
      %z = arith.extui %ok : i1 to i64
      %a1 = arith.addi %a, %z : i64
      scf.yield %a1 : i64
    }
    return %n : i64
  }

  // Index of the first packet in [lo, hi) that parses and carries a PCR
  // in a valid adaptation field, or -1 (the largest unsigned value).
  func.func private @ts_first_pcr(%buf: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c188 = arith.constant 188 : i64
    %none = arith.constant -1 : i64
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %ad = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r:2 = scf.while (%k = %lo, %f = %none) : (i64, i64) -> (i64, i64) {
      %in = arith.cmpi ult, %k, %hi : i64
      %nf = arith.cmpi eq, %f, %none : i64
      %go = arith.andi %in, %nf : i1
      scf.condition(%go) %k, %f : i64, i64
    } do {
    ^bb0(%k: i64, %f: i64):
      %off = arith.muli %k, %c188 : i64
      %pkt = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r0 = llvm.call @mpegts_parse(%pkt, %c188, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r0, %c4 : i64
      %afc = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
      %hasaf = arith.cmpi uge, %afc, %c2 : i64
      %look = arith.andi %ok, %hasaf : i1
      %hit = scf.if %look -> (i1) {
        %ra = llvm.call @mpegts_parse_adaptation(%pkt, %c188, %ad) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %aok = arith.cmpi eq, %ra, %c3 : i64
        %flags = func.call @ld(%ad, %c0) : (!llvm.ptr, i64) -> i64
        %pf = arith.andi %flags, %c16 : i64
        %has = arith.cmpi ne, %pf, %c0 : i64
        %use = arith.andi %aok, %has : i1
        scf.yield %use : i1
      } else {
        %fl = arith.constant false
        scf.yield %fl : i1
      }
      %nf2 = arith.select %hit, %k, %none : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %nf2 : i64, i64
    }
    return %r#1 : i64
  }

  func.func private @m_ts(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c71 = arith.constant 71 : i64
    %c188 = arith.constant 188 : i64
    %cm1 = arith.constant -1 : i64
    %npk = arith.divui %len, %c188 : i64
    %some = arith.cmpi ugt, %npk, %c0 : i64
    cf.cond_br %some, ^sync, ^no
  ^sync:
    %b0 = func.call @b8(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %s0 = arith.cmpi eq, %b0, %c71 : i64
    cf.cond_br %s0, ^walk, ^no
  ^walk:
    // Packets in chunks of 5578 (about 1 MiB) in parallel: the parsed
    // packets as a sum, their PIDs as a bitmap ORed atomically, and the
    // first packet with a PCR as a minimum index.
    %c128 = arith.constant 128 : i64
    %c5578 = arith.constant 5578 : i64
    %c5577 = arith.constant 5577 : i64
    %none = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %c1024 = arith.constant 1024 : i64
    %bitmap = llvm.alloca %c128 x i64 : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%bitmap, %z8, %c1024) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %np1 = arith.addi %npk, %c5577 : i64
    %nch = arith.divui %np1, %c5578 : i64
    %count = work.parallel_reduce addi %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %c5578 : i64
      %hi0 = arith.addi %lo, %c5578 : i64
      %hi = arith.minui %hi0, %npk : i64
      %v = func.call @ts_count(%buf, %lo, %hi, %bitmap) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      work.reduce_yield %v
    }
    %firstpcr = work.parallel_reduce minui %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %c5578 : i64
      %hi0 = arith.addi %lo, %c5578 : i64
      %hi = arith.minui %hi0, %npk : i64
      %v = func.call @ts_first_pcr(%buf, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
      work.reduce_yield %v
    }
    %pidn = scf.for %i = %c0 to %c128 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %wv = func.call @ld(%bitmap, %i) : (!llvm.ptr, i64) -> i64
      %pc = math.ctpop %wv : i64
      %a1 = arith.addi %a, %pc : i64
      scf.yield %a1 : i64
    }
    %np = arith.minui %pidn, %c16 : i64
    %found = arith.cmpi ne, %firstpcr, %none : i64
    %ad = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %pcr:2 = scf.if %found -> (i64, i64) {
      %off = arith.muli %firstpcr, %c188 : i64
      %pkt = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ra = llvm.call @mpegts_parse_adaptation(%pkt, %c188, %ad) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %base = func.call @ld(%ad, %c1) : (!llvm.ptr, i64) -> i64
      %ext = func.call @ld(%ad, %c2) : (!llvm.ptr, i64) -> i64
      scf.yield %base, %ext : i64, i64
    } else {
      scf.yield %cm1, %c0 : i64, i64
    }
    %any = arith.cmpi ugt, %count, %c0 : i64
    cf.cond_br %any, ^print, ^no
  ^print:
    func.call @mline(%ctx) : (!llvm.ptr) -> ()
    %ft = llvm.mlir.addressof @f_ts : !llvm.ptr
    func.call @s(%ctx, %ft) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %count) : (!llvm.ptr, i64) -> ()
    %mp = llvm.mlir.addressof @m_packets : !llvm.ptr
    func.call @s(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %np) : (!llvm.ptr, i64) -> ()
    %mpid = llvm.mlir.addressof @m_pids : !llvm.ptr
    func.call @s(%ctx, %mpid) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %haspcr = arith.cmpi sge, %pcr#0, %c0 : i64
    scf.if %haspcr {
      func.call @mline(%ctx) : (!llvm.ptr) -> ()
      %fp = llvm.mlir.addressof @f_pcr : !llvm.ptr
      func.call @s(%ctx, %fp) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %pcr#0) : (!llvm.ptr, i64) -> ()
      %me = llvm.mlir.addressof @m_ext : !llvm.ptr
      func.call @s(%ctx, %me) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %pcr#1) : (!llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %c1 : i64
  ^no:
    return %c0 : i64
  }

  //===-- media: MIDI ---------------------------------------------------------===//

  func.func private @m_midi(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %info = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @midi_parse_header(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c3 : i64
    scf.if %ok {
      func.call @mline(%ctx) : (!llvm.ptr) -> ()
      %fm = llvm.mlir.addressof @f_midi : !llvm.ptr
      func.call @s(%ctx, %fm) : (!llvm.ptr, !llvm.ptr) -> ()
      %fmt = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %fmt) : (!llvm.ptr, i64) -> ()
      %mc = llvm.mlir.addressof @m_comma : !llvm.ptr
      func.call @s(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
      %nt = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %nt) : (!llvm.ptr, i64) -> ()
      %mt = llvm.mlir.addressof @m_tracks : !llvm.ptr
      func.call @s(%ctx, %mt) : (!llvm.ptr, !llvm.ptr) -> ()
      %div = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %div) : (!llvm.ptr, i64) -> ()
      %mq = llvm.mlir.addressof @m_ticksq : !llvm.ptr
      func.call @s(%ctx, %mq) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      // Track chunks follow the 14-byte header.
      %ti = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      %w:2 = scf.while (%pos = %c14, %k = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %k, %nt : i64
        %p8 = arith.addi %pos, %c8 : i64
        %in = arith.cmpi ule, %p8, %len : i64
        %go = arith.andi %more, %in : i1
        scf.condition(%go) %pos, %k : i64, i64
      } do {
      ^bb0(%pos: i64, %k: i64):
        %p = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %left = arith.subi %len, %pos : i64
        %rt = llvm.call @midi_parse_track(%p, %left, %ti) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %tok = arith.cmpi eq, %rt, %c3 : i64
        scf.if %tok {
          func.call @mline(%ctx) : (!llvm.ptr) -> ()
          %ftr = llvm.mlir.addressof @f_track : !llvm.ptr
          func.call @s(%ctx, %ftr) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @u(%ctx, %k) : (!llvm.ptr, i64) -> ()
          %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
          func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
          %ev = func.call @ld(%ti, %c0) : (!llvm.ptr, i64) -> i64
          func.call @u(%ctx, %ev) : (!llvm.ptr, i64) -> ()
          %me = llvm.mlir.addressof @m_events : !llvm.ptr
          func.call @s(%ctx, %me) : (!llvm.ptr, !llvm.ptr) -> ()
          %tk = func.call @ld(%ti, %c2) : (!llvm.ptr, i64) -> i64
          func.call @u(%ctx, %tk) : (!llvm.ptr, i64) -> ()
          %mtk = llvm.mlir.addressof @m_ticks : !llvm.ptr
          func.call @s(%ctx, %mtk) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        %p4 = arith.addi %pos, %c4 : i64
        %clen = func.call @be32(%buf, %p4) : (!llvm.ptr, i64) -> i64
        %p8 = arith.addi %pos, %c8 : i64
        %next = arith.addi %p8, %clen : i64
        %k1 = arith.addi %k, %c1 : i64
        %kn = arith.select %tok, %k1, %nt : i64
        scf.yield %next, %kn : i64, i64
      }
    }
    %v = arith.extui %ok : i1 to i64
    return %v : i64
  }

  //===-- media: ISO BMFF (MP4, M4A, AVIF) ------------------------------------===//

  // Searches boxes in [start, end) for an esds box, descending into the
  // containers on the path moov/trak/mdia/minf/stbl/stsd/mp4a (ISO/IEC
  // 14496-12 8.1-8.5, 14496-14 5.6): (content offset, content size) or
  // (-1, 0).
  func.func private @find_esds(%buf: !llvm.ptr, %start: i64, %end: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c36 = arith.constant 36 : i64
    %cm1 = arith.constant -1 : i64
    %t_esds = arith.constant 1702061171 : i64
    %t_moov = arith.constant 1836019574 : i64
    %t_trak = arith.constant 1953653099 : i64
    %t_mdia = arith.constant 1835297121 : i64
    %t_minf = arith.constant 1835626086 : i64
    %t_stbl = arith.constant 1937007212 : i64
    %t_stsd = arith.constant 1937011556 : i64
    %t_mp4a = arith.constant 1836069985 : i64
    %r:3 = scf.while (%pos = %start, %fo = %cm1, %fs = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %p8 = arith.addi %pos, %c8 : i64
      %in = arith.cmpi ule, %p8, %end : i64
      %none = arith.cmpi slt, %fo, %c0 : i64
      %go = arith.andi %in, %none : i1
      scf.condition(%go) %pos, %fo, %fs : i64, i64, i64
    } do {
    ^bb0(%pos: i64, %fo: i64, %fs: i64):
      %size = func.call @be32(%buf, %pos) : (!llvm.ptr, i64) -> i64
      %p4 = arith.addi %pos, %c4 : i64
      %type = func.call @be32(%buf, %p4) : (!llvm.ptr, i64) -> i64
      %bend0 = arith.addi %pos, %size : i64
      %small = arith.cmpi ult, %size, %c8 : i64
      %over = arith.cmpi ugt, %bend0, %end : i64
      %bad = arith.ori %small, %over : i1
      %nx:3 = scf.if %bad -> (i64, i64, i64) {
        scf.yield %end, %cm1, %c0 : i64, i64, i64
      } else {
        %body = arith.addi %pos, %c8 : i64
        %isesds = arith.cmpi eq, %type, %t_esds : i64
        %e1 = arith.cmpi eq, %type, %t_moov : i64
        %e2 = arith.cmpi eq, %type, %t_trak : i64
        %e3 = arith.cmpi eq, %type, %t_mdia : i64
        %e4 = arith.cmpi eq, %type, %t_minf : i64
        %e5 = arith.cmpi eq, %type, %t_stbl : i64
        %isstsd = arith.cmpi eq, %type, %t_stsd : i64
        %ismp4a = arith.cmpi eq, %type, %t_mp4a : i64
        %o12 = arith.ori %e1, %e2 : i1
        %o34 = arith.ori %e3, %e4 : i1
        %o1234 = arith.ori %o12, %o34 : i1
        %plain = arith.ori %o1234, %e5 : i1
        // Children start after the box header, after stsd's version,
        // flags and entry count, or after mp4a's 28-byte audio sample
        // entry.
        %cs1 = arith.select %isstsd, %c16, %c8 : i64
        %cs = arith.select %ismp4a, %c36, %cs1 : i64
        %child = arith.addi %pos, %cs : i64
        %into0 = arith.ori %plain, %isstsd : i1
        %into = arith.ori %into0, %ismp4a : i1
        %found:2 = scf.if %isesds -> (i64, i64) {
          %csz = arith.subi %size, %c8 : i64
          scf.yield %body, %csz : i64, i64
        } else {
          %sub:2 = scf.if %into -> (i64, i64) {
            %x:2 = func.call @find_esds(%buf, %child, %bend0) : (!llvm.ptr, i64, i64) -> (i64, i64)
            scf.yield %x#0, %x#1 : i64, i64
          } else {
            scf.yield %cm1, %c0 : i64, i64
          }
          scf.yield %sub#0, %sub#1 : i64, i64
        }
        scf.yield %bend0, %found#0, %found#1 : i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i64
    }
    return %r#1, %r#2 : i64, i64
  }

  // An MPEG-4 descriptor at p (ISO/IEC 14496-1 8.3.3): (tag, body offset,
  // body size); tag -1 past n.
  func.func private @descriptor(%p: !llvm.ptr, %n: i64, %at: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %in = arith.cmpi ult, %at, %n : i64
    %r:3 = scf.if %in -> (i64, i64, i64) {
      %tag = func.call @b8(%p, %at) : (!llvm.ptr, i64) -> i64
      %a1 = arith.addi %at, %c1 : i64
      // Size: up to 4 bytes of 7 bits, continuation in bit 7.
      %s:3 = scf.while (%i = %a1, %size = %c0, %more = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
        %go0 = arith.cmpi ne, %more, %c0 : i64
        %inb = arith.cmpi ult, %i, %n : i64
        %go = arith.andi %go0, %inb : i1
        scf.condition(%go) %i, %size, %more : i64, i64, i64
      } do {
      ^bb0(%i: i64, %size: i64, %more: i64):
        %b = func.call @b8(%p, %i) : (!llvm.ptr, i64) -> i64
        %v = arith.andi %b, %c127 : i64
        %sh = arith.shli %size, %c7 : i64
        %ns = arith.ori %sh, %v : i64
        %cont = arith.andi %b, %c128 : i64
        %i1 = arith.addi %i, %c1 : i64
        %used = arith.subi %i1, %a1 : i64
        %cap = arith.cmpi ult, %used, %c4 : i64
        %c = arith.select %cap, %cont, %c0 : i64
        scf.yield %i1, %ns, %c : i64, i64, i64
      }
      scf.yield %tag, %s#0, %s#1 : i64, i64, i64
    } else {
      scf.yield %cm1, %c0, %c0 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  func.func private @m_mp4(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %ftyp = llvm.mlir.addressof @g_ftyp : !llvm.ptr
    %is = func.call @is(%buf, %len, %c4, %ftyp, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %c12 = arith.constant 12 : i64
    %long = arith.cmpi uge, %len, %c12 : i64
    %ok = arith.andi %is, %long : i1
    cf.cond_br %ok, ^brand, ^no
  ^brand:
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %ra = llvm.call @avif_parse_ftyp(%buf, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %isavif = arith.cmpi eq, %ra, %c4 : i64
    func.call @mline(%ctx) : (!llvm.ptr) -> ()
    %fa = llvm.mlir.addressof @f_avif : !llvm.ptr
    %fm = llvm.mlir.addressof @f_mp4 : !llvm.ptr
    %f = arith.select %isavif, %fa, %fm : !llvm.ptr
    func.call @s(%ctx, %f) : (!llvm.ptr, !llvm.ptr) -> ()
    %bp = llvm.getelementptr %buf[8] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @fourcc(%ctx, %bp) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.if %isavif {
      %mc = llvm.mlir.addressof @m_comma : !llvm.ptr
      func.call @s(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
      %n = func.call @ld(%out, %c2) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %n) : (!llvm.ptr, i64) -> ()
      %mco = llvm.mlir.addressof @m_compat : !llvm.ptr
      func.call @s(%ctx, %mco) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // An AAC track: esds -> ES_Descriptor (3) -> DecoderConfigDescriptor
    // (4: 13 fixed bytes) -> DecoderSpecificInfo (5) = AudioSpecificConfig.
    %es:2 = func.call @find_esds(%buf, %c0, %len) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %has = arith.cmpi sge, %es#0, %c0 : i64
    cf.cond_br %has, ^esds, ^done
  ^esds:
    %ep = llvm.getelementptr %buf[%es#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %en = arith.addi %es#1, %c0 : i64
    // Skip version and flags.
    %d3:3 = func.call @descriptor(%ep, %en, %c4) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %is3 = arith.cmpi eq, %d3#0, %c3 : i64
    cf.cond_br %is3, ^es, ^done
  ^es:
    // ES_ID (2), flags: streamDependence (+2), URL (+1+len), OCR (+2).
    %f3 = arith.addi %d3#1, %c2 : i64
    %flags = func.call @b8(%ep, %f3) : (!llvm.ptr, i64) -> i64
    %a0 = arith.addi %f3, %c1 : i64
    %dep = arith.andi %flags, %c128 : i64
    %hasdep = arith.cmpi ne, %dep, %c0 : i64
    %a1d = arith.addi %a0, %c2 : i64
    %a1 = arith.select %hasdep, %a1d, %a0 : i64
    %url = arith.andi %flags, %c64 : i64
    %hasurl = arith.cmpi ne, %url, %c0 : i64
    %ul = scf.if %hasurl -> (i64) {
      %l = func.call @b8(%ep, %a1) : (!llvm.ptr, i64) -> i64
      %l1 = arith.addi %l, %c1 : i64
      scf.yield %l1 : i64
    } else {
      scf.yield %c0 : i64
    }
    %a2 = arith.addi %a1, %ul : i64
    %ocr = arith.andi %flags, %c32 : i64
    %hasocr = arith.cmpi ne, %ocr, %c0 : i64
    %a3o = arith.addi %a2, %c2 : i64
    %a3 = arith.select %hasocr, %a3o, %a2 : i64
    %d4:3 = func.call @descriptor(%ep, %en, %a3) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %is4 = arith.cmpi eq, %d4#0, %c4 : i64
    cf.cond_br %is4, ^dsi, ^done
  ^dsi:
    %a5 = arith.addi %d4#1, %c13 : i64
    %d5:3 = func.call @descriptor(%ep, %en, %a5) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %is5 = arith.cmpi eq, %d5#0, %c5 : i64
    %end5 = arith.addi %d5#1, %d5#2 : i64
    %fits = arith.cmpi ule, %end5, %en : i64
    %ok5 = arith.andi %is5, %fits : i1
    cf.cond_br %ok5, ^asc, ^done
  ^asc:
    %ap = llvm.getelementptr %ep[%d5#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ai = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %rs = llvm.call @asc_parse(%ap, %d5#2, %ai) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %aok = arith.cmpi eq, %rs, %c5 : i64
    scf.if %aok {
      func.call @mline(%ctx) : (!llvm.ptr) -> ()
      %fas = llvm.mlir.addressof @f_asc : !llvm.ptr
      func.call @s(%ctx, %fas) : (!llvm.ptr, !llvm.ptr) -> ()
      %aot = func.call @ld(%ai, %c0) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %aot) : (!llvm.ptr, i64) -> ()
      %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
      func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
      %rate = func.call @ld(%ai, %c2) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %rate) : (!llvm.ptr, i64) -> ()
      %mhz = llvm.mlir.addressof @m_hz : !llvm.ptr
      func.call @s(%ctx, %mhz) : (!llvm.ptr, !llvm.ptr) -> ()
      %ch = func.call @ld(%ai, %c3) : (!llvm.ptr, i64) -> i64
      func.call @u(%ctx, %ch) : (!llvm.ptr, i64) -> ()
      %mch = llvm.mlir.addressof @m_ch_end : !llvm.ptr
      func.call @s(%ctx, %mch) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    cf.br ^done
  ^done:
    return %c1 : i64
  ^no:
    return %c0 : i64
  }

  //===-- media --------------------------------------------------------------===//

  func.func @sh_cmd_media(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    cf.cond_br %two, ^load, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_media : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^load:
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rl = llvm.call @sh_obj_load(%ctx, %c1, %bufp, %lenp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %lok = arith.cmpi eq, %rl, %c0 : i64
    cf.cond_br %lok, ^probe, ^ret(%rl : i64)
  ^probe:
    %buf = llvm.load %bufp : !llvm.ptr -> !llvm.ptr
    %len = llvm.load %lenp : !llvm.ptr -> i64
    %riff = llvm.mlir.addressof @g_riff : !llvm.ptr
    %wave = llvm.mlir.addressof @g_wave : !llvm.ptr
    %form = llvm.mlir.addressof @g_form : !llvm.ptr
    %aiff = llvm.mlir.addressof @g_aiff : !llvm.ptr
    %flac = llvm.mlir.addressof @g_flac : !llvm.ptr
    %id3 = llvm.mlir.addressof @g_id3 : !llvm.ptr
    %mthd = llvm.mlir.addressof @g_mthd : !llvm.ptr
    %isriff = func.call @is(%buf, %len, %c0, %riff, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %iswave0 = func.call @is(%buf, %len, %c8, %wave, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %iswave = arith.andi %isriff, %iswave0 : i1
    %isform = func.call @is(%buf, %len, %c0, %form, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %isaiff0 = func.call @is(%buf, %len, %c8, %aiff, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %isaiff = arith.andi %isform, %isaiff0 : i1
    %isflac = func.call @is(%buf, %len, %c0, %flac, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %isid3 = func.call @is(%buf, %len, %c0, %id3, %c3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %ismidi = func.call @is(%buf, %len, %c0, %mthd, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %n0 = func.call @m_image(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %n1 = scf.if %iswave -> (i64) {
      %x = func.call @m_wav(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %n2 = scf.if %isaiff -> (i64) {
      %x = func.call @m_aiff(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %n3 = scf.if %isflac -> (i64) {
      %x = func.call @m_flac(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %n4 = func.call @m_ogg(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %n5 = scf.if %isid3 -> (i64) {
      %x = func.call @m_id3(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %n6 = scf.if %ismidi -> (i64) {
      %x = func.call @m_midi(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %n7 = func.call @m_ts(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %n8 = func.call @m_mp4(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s01 = arith.addi %n0, %n1 : i64
    %s23 = arith.addi %n2, %n3 : i64
    %s45 = arith.addi %n4, %n5 : i64
    %s67 = arith.addi %n6, %n7 : i64
    %s03 = arith.addi %s01, %s23 : i64
    %s47 = arith.addi %s45, %s67 : i64
    %s07 = arith.addi %s03, %s47 : i64
    %s08 = arith.addi %s07, %n8 : i64
    // A raw MPEG audio or ADTS stream has no magic: tried last.
    %none = arith.cmpi eq, %s08, %c0 : i64
    %n9 = scf.if %none -> (i64) {
      %x = func.call @m_mpeg(%ctx, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %total = arith.addi %s08, %n9 : i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %found = arith.cmpi ugt, %total, %c0 : i64
    cf.cond_br %found, ^ret(%c0 : i64), ^unknown
  ^unknown:
    %mu = llvm.mlir.addressof @m_unknown : !llvm.ptr
    %what = llvm.mlir.addressof @s_media : !llvm.ptr
    %rf = llvm.call @sh_fail(%ctx, %what, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%rf : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- play ---------------------------------------------------------------===//

  // "play: " prefix.
  func.func private @pline(%ctx: !llvm.ptr) {
    %p = llvm.mlir.addressof @m_play : !llvm.ptr
    func.call @s(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }


  // "play: <text><v><end>\n".
  func.func private @pval(%ctx: !llvm.ptr, %text: !llvm.ptr, %v: i64, %end: !llvm.ptr) {
    func.call @pline(%ctx) : (!llvm.ptr) -> ()
    func.call @s(%ctx, %text) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %v) : (!llvm.ptr, i64) -> ()
    func.call @s(%ctx, %end) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  // " <v><text>".
  func.func private @sv(%ctx: !llvm.ptr, %v: i64, %text: !llvm.ptr) {
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %v) : (!llvm.ptr, i64) -> ()
    func.call @s(%ctx, %text) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // "play: device <rate> Hz <ch> ch <format>\n" for an opened sink.
  func.func private @pdevice(%ctx: !llvm.ptr, %sink: !llvm.ptr) {
    %rate = layout.load %sink, @au_sink::@rate : !llvm.ptr -> i64
    %ch = layout.load %sink, @au_sink::@channels : !llvm.ptr -> i64
    %fmt = llvm.call @au_sink_format(%sink) : (!llvm.ptr) -> i64
    func.call @pline(%ctx) : (!llvm.ptr) -> ()
    %md = llvm.mlir.addressof @m_device : !llvm.ptr
    func.call @s(%ctx, %md) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %rate) : (!llvm.ptr, i64) -> ()
    %mhz = llvm.mlir.addressof @m_hz : !llvm.ptr
    func.call @s(%ctx, %mhz) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %ch) : (!llvm.ptr, i64) -> ()
    %mch = llvm.mlir.addressof @m_ch : !llvm.ptr
    func.call @s(%ctx, %mch) : (!llvm.ptr, !llvm.ptr) -> ()
    %name = llvm.call @au_fmt_name(%fmt) : (i64) -> !llvm.ptr
    func.call @s(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  // The chain's plan: "play: passthrough" or the resampler's ratio.
  func.func private @pplan(%ctx: !llvm.ptr, %chain: !llvm.ptr, %rate: i64, %drate: i64) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pt = llvm.call @au_chain_passthrough(%chain) : (!llvm.ptr) -> i64
    %ispt = arith.cmpi ne, %pt, %c0 : i64
    %rs = llvm.call @au_chain_resampler(%chain) : (!llvm.ptr) -> !llvm.ptr
    %hasrs = llvm.icmp "ne" %rs, %z : !llvm.ptr
    scf.if %ispt {
      func.call @pline(%ctx) : (!llvm.ptr) -> ()
      %m = llvm.mlir.addressof @m_passthrough : !llvm.ptr
      func.call @s(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    scf.if %hasrs {
      %taps = llvm.call @au_resampler_taps(%rs) : (!llvm.ptr) -> i64
      %ratio = llvm.call @au_resampler_ratio(%rs) : (!llvm.ptr) -> i64
      %l = arith.shrui %ratio, %c32 : i64
      %m = arith.andi %ratio, %m32 : i64
      func.call @pline(%ctx) : (!llvm.ptr) -> ()
      %mr = llvm.mlir.addressof @m_resample : !llvm.ptr
      func.call @s(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %rate) : (!llvm.ptr, i64) -> ()
      %mto = llvm.mlir.addressof @m_to : !llvm.ptr
      func.call @s(%ctx, %mto) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %drate) : (!llvm.ptr, i64) -> ()
      %mhz = llvm.mlir.addressof @m_hz_comma : !llvm.ptr
      func.call @s(%ctx, %mhz) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %l) : (!llvm.ptr, i64) -> ()
      %ms = llvm.mlir.addressof @m_slash : !llvm.ptr
      func.call @s(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %m) : (!llvm.ptr, i64) -> ()
      %mc = llvm.mlir.addressof @m_comma : !llvm.ptr
      func.call @s(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %taps) : (!llvm.ptr, i64) -> ()
      %mt = llvm.mlir.addressof @m_taps : !llvm.ptr
      func.call @s(%ctx, %mt) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return
  }

  // "play: <kind><hz> Hz, order <order>".
  func.func private @pfilter(%ctx: !llvm.ptr, %text: !llvm.ptr, %hz: i64, %order: i64) {
    %ho = llvm.mlir.addressof @m_hz_order : !llvm.ptr
    func.call @pline(%ctx) : (!llvm.ptr) -> ()
    func.call @s(%ctx, %text) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %hz) : (!llvm.ptr, i64) -> ()
    func.call @s(%ctx, %ho) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %order) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  // The filters the chain runs, one line each.
  func.func private @pfilters(%ctx: !llvm.ptr, %hp: i64, %lp: i64, %order: i64, %ntaps: i64) {
    %c0 = arith.constant 0 : i64
    %hashp = arith.cmpi ne, %hp, %c0 : i64
    scf.if %hashp {
      %m = llvm.mlir.addressof @m_hp : !llvm.ptr
      func.call @pfilter(%ctx, %m, %hp, %order) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    %haslp = arith.cmpi ne, %lp, %c0 : i64
    scf.if %haslp {
      %m = llvm.mlir.addressof @m_lp : !llvm.ptr
      func.call @pfilter(%ctx, %m, %lp, %order) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    %hasfir = arith.cmpi ne, %ntaps, %c0 : i64
    scf.if %hasfir {
      %m = llvm.mlir.addressof @m_fir : !llvm.ptr
      %mt = llvm.mlir.addressof @m_taps : !llvm.ptr
      func.call @pval(%ctx, %m, %ntaps, %mt) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    return
  }

  // Plays the chain to its end through the deadline player and prints
  // "play: P periods, underruns U, clipped C"; 0 or -errno.
  func.func private @run_chain(%ctx: !llvm.ptr, %chain: !llvm.ptr, %sink: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %forever = arith.constant 9223372036854775807 : i64
    %budget = arith.constant 5000000 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %fn = work.fn_addr @au_chain_render
    %rs = llvm.call @audio_play_start_fn(%fn, %chain, %sink, %forever, %budget, %pp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sok, ^join, ^ret(%rs : i64)
  ^join:
    func.call @pdevice(%ctx, %sink) : (!llvm.ptr, !llvm.ptr) -> ()
    %player = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %rj = llvm.call @audio_play_join(%player) : (!llvm.ptr) -> i64
    %played = llvm.call @audio_play_stat(%player, %c0) : (!llvm.ptr, i64) -> i64
    %under = llvm.call @audio_play_stat(%player, %c4) : (!llvm.ptr, i64) -> i64
    %clipped = llvm.call @au_sink_clipped(%sink) : (!llvm.ptr) -> i64
    llvm.call @audio_play_free(%player) : (!llvm.ptr) -> ()
    func.call @pline(%ctx) : (!llvm.ptr) -> ()
    func.call @u(%ctx, %played) : (!llvm.ptr, i64) -> ()
    %mp = llvm.mlir.addressof @m_periods : !llvm.ptr
    func.call @s(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %under) : (!llvm.ptr, i64) -> ()
    %mcl = llvm.mlir.addressof @m_clipped : !llvm.ptr
    func.call @s(%ctx, %mcl) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %clipped) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    cf.br ^ret(%rj : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // A sink negotiated for (rate, channels, format|0) with 20 ms periods,
  // its format fixed when `fix` and the device grants all three exactly
  // (passthrough).  (sink|null, err, device rate).
  func.func private @open_sink(%ctx: !llvm.ptr, %rate: i64, %ch: i64, %want: i64, %fix: i1) -> (!llvm.ptr, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c50 = arith.constant 50 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %neg = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %ng = llvm.call @au_sink_negotiate(%rate, %ch, %want, %neg) : (i64, i64, i64, !llvm.ptr) -> i64
    %nok = arith.cmpi eq, %ng, %c0 : i64
    cf.cond_br %nok, ^make, ^ret(%z, %ng, %c0 : !llvm.ptr, i64, i64)
  ^make:
    %drate = func.call @ld(%neg, %c0) : (!llvm.ptr, i64) -> i64
    %dch = func.call @ld(%neg, %c1) : (!llvm.ptr, i64) -> i64
    %fmt = func.call @ld(%neg, %c2) : (!llvm.ptr, i64) -> i64
    %p0 = arith.divui %drate, %c50 : i64
    %period = arith.maxui %p0, %c1 : i64
    %sink = llvm.call @au_sink_new(%drate, %dch, %period) : (i64, i64, i64) -> !llvm.ptr
    %ns = llvm.icmp "eq" %sink, %z : !llvm.ptr
    cf.cond_br %ns, ^ret(%z, %enomem, %c0 : !llvm.ptr, i64, i64), ^fix
  ^fix:
    // Passthrough needs exactly the source's format, rate and channels.
    %rsame = arith.cmpi eq, %drate, %rate : i64
    %csame = arith.cmpi eq, %dch, %ch : i64
    %fsame = arith.cmpi eq, %fmt, %want : i64
    %a0 = arith.andi %rsame, %csame : i1
    %a1 = arith.andi %a0, %fsame : i1
    %exact = arith.andi %a1, %fix : i1
    scf.if %exact {
      %sf = llvm.call @au_sink_set_format(%sink, %fmt) : (!llvm.ptr, i64) -> i64
    }
    cf.br ^ret(%sink, %c0, %drate : !llvm.ptr, i64, i64)
  ^ret(%s: !llvm.ptr, %e: i64, %r: i64):
    return %s, %e, %r : !llvm.ptr, i64, i64
  }

  // play --net <port>: the RTP L16/48000/2 stream on UDP port.
  func.func private @play_net(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %rate = arith.constant 48000 : i64
    %s16 = arith.constant 5 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %false = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %what = llvm.mlir.addressof @s_play : !llvm.ptr
    %val = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pok_v, %pok_e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %pok_z = arith.constant 0 : i64
    %pok = arith.cmpi eq, %pok_e, %pok_z : i64
    %pok_old = llvm.load %val : !llvm.ptr -> i64
    %pok_s = arith.select %pok, %pok_v, %pok_old : i64
    llvm.store %pok_s, %val : i64, !llvm.ptr
    %port = llvm.load %val : !llvm.ptr -> i64
    %max = arith.constant 65535 : i64
    %pnz = arith.cmpi ugt, %port, %c0 : i64
    %pin = arith.cmpi ule, %port, %max : i64
    %p0 = arith.andi %pok, %pnz : i1
    %portok = arith.andi %p0, %pin : i1
    cf.cond_br %portok, ^dev, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_play : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^dev:
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^listen, ^nodev
  ^nodev:
    %mnd = llvm.mlir.addressof @m_nodev : !llvm.ptr
    func.call @s(%ctx, %mnd) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    cf.br ^fail(%enodev : i64)
  ^listen:
    %nsp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rn = llvm.call @netsrc_new(%port, %rate, %c2, %nsp) : (i64, i64, i64, !llvm.ptr) -> i64
    %nok = arith.cmpi eq, %rn, %c0 : i64
    cf.cond_br %nok, ^sink, ^fail(%rn : i64)
  ^sink:
    %ns = llvm.load %nsp : !llvm.ptr -> !llvm.ptr
    %mnet = llvm.mlir.addressof @m_net : !llvm.ptr
    %mfmt = llvm.mlir.addressof @m_l16 : !llvm.ptr
    func.call @pval(%ctx, %mnet, %port, %mfmt) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %sk:3 = func.call @open_sink(%ctx, %rate, %c2, %c0, %false) : (!llvm.ptr, i64, i64, i64, i1) -> (!llvm.ptr, i64, i64)
    %skok = arith.cmpi eq, %sk#1, %c0 : i64
    cf.cond_br %skok, ^chain, ^fail_ns(%ns, %sk#1 : !llvm.ptr, i64)
  ^chain:
    %pull = work.fn_addr @netsrc_read
    %chain = llvm.call @au_chain_new(%pull, %z, %ns, %rate, %c2, %s16, %sk#0, %c0, %c0, %c2, %z, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
    %nc = llvm.icmp "eq" %chain, %z : !llvm.ptr
    cf.cond_br %nc, ^fail_sink(%ns, %sk#0, %enomem : !llvm.ptr, !llvm.ptr, i64), ^steer
  ^steer:
    // Follow the sender's clock: the chain resamples at the estimated
    // ratio (block-boundary updates) instead of trimming the buffer.
    %clk = work.fn_addr @netsrc_clock
    %sr = llvm.call @au_chain_steer(%chain, %clk) : (!llvm.ptr, !llvm.ptr) -> i64
    %srok = arith.cmpi eq, %sr, %c0 : i64
    cf.cond_br %srok, ^play, ^fail_chain(%sr : i64)
  ^fail_chain(%ec: i64):
    llvm.call @au_chain_free(%chain) : (!llvm.ptr) -> ()
    cf.br ^fail_sink(%ns, %sk#0, %ec : !llvm.ptr, !llvm.ptr, i64)
  ^play:
    func.call @pplan(%ctx, %chain, %rate, %sk#2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %r = func.call @run_chain(%ctx, %chain, %sk#0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %jb = llvm.call @netsrc_jb(%ns) : (!llvm.ptr) -> !llvm.ptr
    func.call @pnet(%ctx, %jb) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @au_chain_free(%chain) : (!llvm.ptr) -> ()
    llvm.call @netsrc_free(%ns) : (!llvm.ptr) -> ()
    llvm.call @free(%sk#0) : (!llvm.ptr) -> ()
    %rok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %rok, ^ret(%c0 : i64), ^fail(%r : i64)
  ^fail_sink(%n2: !llvm.ptr, %s2: !llvm.ptr, %e2: i64):
    llvm.call @free(%s2) : (!llvm.ptr) -> ()
    cf.br ^fail_ns(%n2, %e2 : !llvm.ptr, i64)
  ^fail_ns(%n3: !llvm.ptr, %e3: i64):
    llvm.call @netsrc_free(%n3) : (!llvm.ptr) -> ()
    cf.br ^fail(%e3 : i64)
  ^fail(%e: i64):
    %rf = llvm.call @sh_fail(%ctx, %what, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%rf : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // "play: net packets R, lost L, late La, duplicate D, reordered O,
  // overflow V, bad B, concealed C frames, underrun U frames, skipped S
  // frames, jitter J us, target T us, sender clock +P ppm".
  func.func private @pnet(%ctx: !llvm.ptr, %jb: !llvm.ptr) {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %us = arith.constant 1000000 : i64
    %rate = arith.constant 48000 : i64
    func.call @pline(%ctx) : (!llvm.ptr) -> ()
    %mh = llvm.mlir.addressof @m_net_stats : !llvm.ptr
    func.call @s(%ctx, %mh) : (!llvm.ptr, !llvm.ptr) -> ()
    %s0 = llvm.call @jb_stat(%jb, %c0) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %s0) : (!llvm.ptr, i64) -> ()
    // Stats 1..9, each ", <label> <v>".
    %l1 = llvm.mlir.addressof @m_lost : !llvm.ptr
    %l2 = llvm.mlir.addressof @m_late : !llvm.ptr
    %l3 = llvm.mlir.addressof @m_dup : !llvm.ptr
    %l4 = llvm.mlir.addressof @m_reord : !llvm.ptr
    %l5 = llvm.mlir.addressof @m_overflow : !llvm.ptr
    %l6 = llvm.mlir.addressof @m_bad : !llvm.ptr
    %l7 = llvm.mlir.addressof @m_concealed : !llvm.ptr
    %l8 = llvm.mlir.addressof @m_underrun : !llvm.ptr
    %l9 = llvm.mlir.addressof @m_skipped : !llvm.ptr
    func.call @pstat(%ctx, %jb, %c1, %l1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pstat(%ctx, %jb, %c2, %l2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pstat(%ctx, %jb, %c3, %l3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pstat(%ctx, %jb, %c4, %l4) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pstat(%ctx, %jb, %c5, %l5) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pstat(%ctx, %jb, %c6, %l6) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pstat(%ctx, %jb, %c7, %l7) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pstat(%ctx, %jb, %c8, %l8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pstat(%ctx, %jb, %c9, %l9) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    // Jitter and target in microseconds.
    %j = llvm.call @jb_stat(%jb, %c10) : (!llvm.ptr, i64) -> i64
    %t = llvm.call @jb_stat(%jb, %c11) : (!llvm.ptr, i64) -> i64
    %ju0 = arith.muli %j, %us : i64
    %ju = arith.divui %ju0, %rate : i64
    %tu0 = arith.muli %t, %us : i64
    %tu = arith.divui %tu0, %rate : i64
    %mj = llvm.mlir.addressof @m_jitter : !llvm.ptr
    %mt = llvm.mlir.addressof @m_target : !llvm.ptr
    func.call @s(%ctx, %mj) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %ju) : (!llvm.ptr, i64) -> ()
    func.call @s(%ctx, %mt) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %tu) : (!llvm.ptr, i64) -> ()
    // Sender clock (ratio - 1) in ppm, signed, rounded.
    %ratio = llvm.call @jb_ratio(%jb) : (!llvm.ptr) -> f64
    %one = arith.constant 1.0 : f64
    %mega = arith.constant 1.0e6 : f64
    %half = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %d = arith.subf %ratio, %one : f64
    %ppm = arith.mulf %d, %mega : f64
    %neg = arith.cmpf olt, %ppm, %zero : f64
    %nppm = arith.negf %ppm : f64
    %mag = arith.select %neg, %nppm, %ppm : f64
    %magr = arith.addf %mag, %half : f64
    %mi = arith.fptoui %magr : f64 to i64
    %mc = llvm.mlir.addressof @m_clock : !llvm.ptr
    func.call @s(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
    %minus = arith.constant 45 : i8
    %plus = arith.constant 43 : i8
    %sign = arith.select %neg, %minus, %plus : i8
    %rc = llvm.call @sh_putc(%ctx, %sign) : (!llvm.ptr, i8) -> i64
    func.call @u(%ctx, %mi) : (!llvm.ptr, i64) -> ()
    %mppm = llvm.mlir.addressof @m_ppm : !llvm.ptr
    func.call @s(%ctx, %mppm) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  // ", <label> <jb_stat k>".
  func.func private @pstat(%ctx: !llvm.ptr, %jb: !llvm.ptr, %k: i64, %label: !llvm.ptr) {
    %mc = llvm.mlir.addressof @m_comma : !llvm.ptr
    func.call @s(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @s(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    %v = llvm.call @jb_stat(%jb, %k) : (!llvm.ptr, i64) -> i64
    func.call @u(%ctx, %v) : (!llvm.ptr, i64) -> ()
    return
  }

  // The store object named by word i: (status, store, id, size); status 0,
  // or a reported failure (2 for a bad id, as sh_obj_load).
  func.func private @play_obj(%ctx: !llvm.ptr, %i: i64) -> (i64, !llvm.ptr, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %what = llvm.mlir.addressof @s_play : !llvm.ptr
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ok_v, %ok_e = func.call @sh_arg_u64(%ctx, %i) : (!llvm.ptr, i64) -> (i64, i64)
    %ok_z = arith.constant 0 : i64
    %ok = arith.cmpi eq, %ok_e, %ok_z : i64
    %ok_old = llvm.load %idp : !llvm.ptr -> i64
    %ok_s = arith.select %ok, %ok_v, %ok_old : i64
    llvm.store %ok_s, %idp : i64, !llvm.ptr
    cf.cond_br %ok, ^store, ^badid
  ^badid:
    %einval = arith.constant -22 : i64
    %f = llvm.call @sh_fail(%ctx, %what, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%c2, %z, %c0, %c0 : i64, !llvm.ptr, i64, i64)
  ^store:
    %id = llvm.load %idp : !llvm.ptr -> i64
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %z : !llvm.ptr
    cf.cond_br %nost, ^fail(%enodev : i64), ^size
  ^size:
    %size = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
    %missing = arith.cmpi slt, %size, %c0 : i64
    cf.cond_br %missing, ^fail(%size : i64), ^ret(%c0, %st, %id, %size : i64, !llvm.ptr, i64, i64)
  ^fail(%e: i64):
    %f2 = llvm.call @sh_fail(%ctx, %what, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%f2, %z, %c0, %c0 : i64, !llvm.ptr, i64, i64)
  ^ret(%r: i64, %s: !llvm.ptr, %x: i64, %n: i64):
    return %r, %s, %x, %n : i64, !llvm.ptr, i64, i64
  }

  // "play: <fmt> <rate> Hz <ch> ch <frames> frames".
  func.func private @psource(%ctx: !llvm.ptr, %info: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %aiffc = arith.constant 256 : i64
    %codec = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %rate = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %ch = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %frames = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    func.call @pline(%ctx) : (!llvm.ptr) -> ()
    %isaiff = arith.cmpi eq, %codec, %aiffc : i64
    %flacc = arith.constant 257 : i64
    %isflac = arith.cmpi eq, %codec, %flacc : i64
    scf.if %isaiff {
      %fa = llvm.mlir.addressof @f_aiff : !llvm.ptr
      func.call @s(%ctx, %fa) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
     scf.if %isflac {
      %ffl = llvm.mlir.addressof @f_flacname : !llvm.ptr
      func.call @s(%ctx, %ffl) : (!llvm.ptr, !llvm.ptr) -> ()
     } else {
      %fwav = llvm.mlir.addressof @f_wav : !llvm.ptr
      %fwn = func.call @wav_name(%codec) : (i64) -> !llvm.ptr
      func.call @s(%ctx, %fwav) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @s(%ctx, %fwn) : (!llvm.ptr, !llvm.ptr) -> ()
     }
    }
    %mhz = llvm.mlir.addressof @m_hz : !llvm.ptr
    %mch = llvm.mlir.addressof @m_ch : !llvm.ptr
    %mfr = llvm.mlir.addressof @m_frames : !llvm.ptr
    func.call @sv(%ctx, %rate, %mhz) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @u(%ctx, %ch) : (!llvm.ptr, i64) -> ()
    func.call @s(%ctx, %mch) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %frames) : (!llvm.ptr, i64) -> ()
    func.call @s(%ctx, %mfr) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  // Streams the clip source through the chain: (status) 0 or -errno.
  func.func private @play_src(%ctx: !llvm.ptr, %src: !llvm.ptr, %hp: i64, %lp: i64, %order: i64, %taps: !llvm.ptr, %ntaps: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c48k = arith.constant 48000 : i64
    %s16 = arith.constant 5 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %info = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    llvm.call @au_src_info(%src, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @psource(%ctx, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %rate = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %ch = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^sink, ^nodev
  ^nodev:
    %mnd = llvm.mlir.addressof @m_nodev : !llvm.ptr
    func.call @s(%ctx, %mnd) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    cf.br ^ret(%enodev : i64)
  ^sink:
    // An unfiltered source asks for its own rate, channels and S16
    // (passthrough when the device has them); filtered playback asks for
    // the graph rate and the best format.
    %nohp = arith.cmpi eq, %hp, %c0 : i64
    %nolp = arith.cmpi eq, %lp, %c0 : i64
    %nofir = arith.cmpi eq, %ntaps, %c0 : i64
    %a0 = arith.andi %nohp, %nolp : i1
    %plain = arith.andi %a0, %nofir : i1
    %wrate = arith.select %plain, %rate, %c48k : i64
    %wfmt = arith.select %plain, %s16, %c0 : i64
    %sk:3 = func.call @open_sink(%ctx, %wrate, %ch, %wfmt, %plain) : (!llvm.ptr, i64, i64, i64, i1) -> (!llvm.ptr, i64, i64)
    %skok = arith.cmpi eq, %sk#1, %c0 : i64
    cf.cond_br %skok, ^chain, ^ret(%sk#1 : i64)
  ^chain:
    %pull = work.fn_addr @au_src_read
    %pass = work.fn_addr @au_src_take
    %chain = llvm.call @au_chain_new(%pull, %pass, %src, %rate, %ch, %s16, %sk#0, %hp, %lp, %order, %taps, %ntaps) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> !llvm.ptr
    %nc = llvm.icmp "eq" %chain, %z : !llvm.ptr
    cf.cond_br %nc, ^bad(%sk#0 : !llvm.ptr), ^start
  ^bad(%s2: !llvm.ptr):
    llvm.call @free(%s2) : (!llvm.ptr) -> ()
    cf.br ^ret(%einval : i64)
  ^start:
    func.call @pfilters(%ctx, %hp, %lp, %order, %ntaps) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @pplan(%ctx, %chain, %rate, %sk#2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %st = llvm.call @au_src_start(%src) : (!llvm.ptr) -> i64
    %stok = arith.cmpi eq, %st, %c0 : i64
    %r = scf.if %stok -> (i64) {
      %x = func.call @run_chain(%ctx, %chain, %sk#0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %u0 = llvm.call @au_src_stat(%src, %c0) : (!llvm.ptr, i64) -> i64
      %u1 = llvm.call @au_src_stat(%src, %c1) : (!llvm.ptr, i64) -> i64
      %u2 = llvm.call @au_src_stat(%src, %c2) : (!llvm.ptr, i64) -> i64
      %err = llvm.call @au_src_stat(%src, %c5) : (!llvm.ptr, i64) -> i64
      %ms = llvm.mlir.addressof @m_stream : !llvm.ptr
      %mu = llvm.mlir.addressof @m_uframes : !llvm.ptr
      %mev = llvm.mlir.addressof @m_uevents : !llvm.ptr
      func.call @pline(%ctx) : (!llvm.ptr) -> ()
      func.call @s(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %u2) : (!llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      func.call @pline(%ctx) : (!llvm.ptr) -> ()
      %mx = llvm.mlir.addressof @m_underflow : !llvm.ptr
      func.call @s(%ctx, %mx) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %u0) : (!llvm.ptr, i64) -> ()
      func.call @s(%ctx, %mu) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %u1) : (!llvm.ptr, i64) -> ()
      func.call @s(%ctx, %mev) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      // A storage error ends the stream early; report it.
      %xok = arith.cmpi eq, %x, %c0 : i64
      %e = arith.select %xok, %err, %x : i64
      scf.yield %e : i64
    } else {
      scf.yield %st : i64
    }
    llvm.call @au_chain_free(%chain) : (!llvm.ptr) -> ()
    llvm.call @free(%sk#0) : (!llvm.ptr) -> ()
    cf.br ^ret(%r : i64)
  ^ret(%x2: i64):
    return %x2 : i64
  }

  func.func @sh_cmd_play(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %what = llvm.mlir.addressof @s_play : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %onet = llvm.mlir.addressof @o_net : !llvm.ptr
    %three = arith.cmpi eq, %argc, %c3 : i64
    %isnet0 = llvm.call @sh_arg_is(%ctx, %c1, %onet) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isnet = arith.andi %three, %isnet0 : i1
    cf.cond_br %isnet, ^net, ^file
  ^net:
    %rn = func.call @play_net(%ctx) : (!llvm.ptr) -> i64
    return %rn : i64
  ^file:
    // Options: --hp <hz>, --lp <hz>, --order <n>, --fir <taps-id>; the
    // last word is the object.  state: word index, hp, lp, fir word index
    // (0 none), bad, order
    %ohp = llvm.mlir.addressof @o_hp : !llvm.ptr
    %olp = llvm.mlir.addressof @o_lp : !llvm.ptr
    %oord = llvm.mlir.addressof @o_order : !llvm.ptr
    %ofir = llvm.mlir.addressof @o_fir : !llvm.ptr
    %val = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %last = arith.subi %argc, %c1 : i64
    %opt:6 = scf.while (%i = %c1, %hp = %c0, %lp = %c0, %fw = %c0, %bad = %c0, %ord = %c2)
        : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64) {
      %more = arith.cmpi ult, %i, %last : i64
      %ok = arith.cmpi eq, %bad, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %hp, %lp, %fw, %bad, %ord : i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%i: i64, %hp: i64, %lp: i64, %fw: i64, %bad: i64, %ord: i64):
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.addi %i, %c2 : i64
      %hasval = arith.cmpi ult, %i1, %last : i64
      %ishp = llvm.call @sh_arg_is(%ctx, %i, %ohp) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %islp = llvm.call @sh_arg_is(%ctx, %i, %olp) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isord = llvm.call @sh_arg_is(%ctx, %i, %oord) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isfir = llvm.call @sh_arg_is(%ctx, %i, %ofir) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %num0 = arith.ori %ishp, %islp : i1
      %num = arith.ori %num0, %isord : i1
      %r:6 = scf.if %hasval -> (i64, i64, i64, i64, i64, i64) {
        %x:6 = scf.if %num -> (i64, i64, i64, i64, i64, i64) {
          %pok_v, %pok_e = func.call @sh_arg_u64(%ctx, %i1) : (!llvm.ptr, i64) -> (i64, i64)
          %pok_z = arith.constant 0 : i64
          %pok = arith.cmpi eq, %pok_e, %pok_z : i64
          %pok_old = llvm.load %val : !llvm.ptr -> i64
          %pok_s = arith.select %pok, %pok_v, %pok_old : i64
          llvm.store %pok_s, %val : i64, !llvm.ptr
          %v = llvm.load %val : !llvm.ptr -> i64
          %vnz = arith.cmpi ugt, %v, %c0 : i64
          %good = arith.andi %pok, %vnz : i1
          %nhp = arith.select %ishp, %v, %hp : i64
          %nlp = arith.select %islp, %v, %lp : i64
          %nord = arith.select %isord, %v, %ord : i64
          %nb = arith.select %good, %c0, %c1 : i64
          scf.yield %i2, %nhp, %nlp, %fw, %nb, %nord : i64, i64, i64, i64, i64, i64
        } else {
          %nb = arith.select %isfir, %c0, %c1 : i64
          %nfw = arith.select %isfir, %i1, %fw : i64
          scf.yield %i2, %hp, %lp, %nfw, %nb, %ord : i64, i64, i64, i64, i64, i64
        }
        scf.yield %x#0, %x#1, %x#2, %x#3, %x#4, %x#5 : i64, i64, i64, i64, i64, i64
      } else {
        scf.yield %i, %hp, %lp, %fw, %c1, %ord : i64, i64, i64, i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2, %r#3, %r#4, %r#5 : i64, i64, i64, i64, i64, i64
    }
    %twoplus = arith.cmpi uge, %argc, %c2 : i64
    %optok = arith.cmpi eq, %opt#4, %c0 : i64
    %reached = arith.cmpi eq, %opt#0, %last : i64
    %a0 = arith.andi %twoplus, %optok : i1
    %argsok = arith.andi %a0, %reached : i1
    cf.cond_br %argsok, ^taps, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_play : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^taps:
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hasfir = arith.cmpi ne, %opt#3, %c0 : i64
    cf.cond_br %hasfir, ^load_taps, ^open(%null, %c0 : !llvm.ptr, i64)
  ^load_taps:
    %rt = llvm.call @sh_obj_load(%ctx, %opt#3, %bufp, %lenp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %rtok = arith.cmpi eq, %rt, %c0 : i64
    cf.cond_br %rtok, ^got_taps, ^ret(%rt : i64)
  ^got_taps:
    %tb = llvm.load %bufp : !llvm.ptr -> !llvm.ptr
    %tl = llvm.load %lenp : !llvm.ptr -> i64
    %nt = arith.shrui %tl, %c2 : i64
    %ntok = arith.cmpi ugt, %nt, %c0 : i64
    cf.cond_br %ntok, ^open(%tb, %nt : !llvm.ptr, i64), ^bad_taps(%tb : !llvm.ptr)
  ^bad_taps(%tb2: !llvm.ptr):
    llvm.call @free(%tb2) : (!llvm.ptr) -> ()
    %einval = arith.constant -22 : i64
    %rbt = llvm.call @sh_fail(%ctx, %what, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%rbt : i64)
  ^open(%taps: !llvm.ptr, %ntaps: i64):
    %ob:4 = func.call @play_obj(%ctx, %last) : (!llvm.ptr, i64) -> (i64, !llvm.ptr, i64, i64)
    %obok = arith.cmpi eq, %ob#0, %c0 : i64
    cf.cond_br %obok, ^stream, ^drop_taps(%taps, %ob#0 : !llvm.ptr, i64)
  ^stream:
    %srcp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rd = work.fn_addr @obj_read
    %ro = llvm.call @au_src_open(%rd, %ob#1, %ob#2, %ob#3, %srcp) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %rook = arith.cmpi eq, %ro, %c0 : i64
    cf.cond_br %rook, ^play, ^fail_taps(%taps, %ro : !llvm.ptr, i64)
  ^play:
    %src = llvm.load %srcp : !llvm.ptr -> !llvm.ptr
    // An audio asset keeps its typed descriptor (codec, rate, channels,
    // bits per sample).
    %ainf = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    llvm.call @au_src_info(%src, %ainf) : (!llvm.ptr, !llvm.ptr) -> ()
    %acodec = llvm.load %ainf : !llvm.ptr -> i64
    %arp = llvm.getelementptr %ainf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %arate = llvm.load %arp : !llvm.ptr -> i64
    %acp = llvm.getelementptr %ainf[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ach = llvm.load %acp : !llvm.ptr -> i64
    %abp = llvm.getelementptr %ainf[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %abits = llvm.load %abp : !llvm.ptr -> i64
    %kaud = layout.constant @ASSET_AUDIO
    %an = func.call @asset_note(%ob#1, %ob#2, %kaud, %acodec, %arate, %ach, %abits) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %anok = arith.cmpi eq, %an, %c0 : i64
    cf.cond_br %anok, ^play_go, ^close_fail(%src, %an : !llvm.ptr, i64)
  ^close_fail(%src2: !llvm.ptr, %e2: i64):
    llvm.call @au_src_close(%src2) : (!llvm.ptr) -> ()
    cf.br ^fail_taps(%taps, %e2 : !llvm.ptr, i64)
  ^play_go:
    %rp = func.call @play_src(%ctx, %src, %opt#1, %opt#2, %opt#5, %taps, %ntaps) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @au_src_close(%src) : (!llvm.ptr) -> ()
    %pok = arith.cmpi eq, %rp, %c0 : i64
    cf.cond_br %pok, ^drop_taps(%taps, %c0 : !llvm.ptr, i64), ^fail_taps(%taps, %rp : !llvm.ptr, i64)
  ^drop_taps(%t3: !llvm.ptr, %st: i64):
    %t3n = llvm.icmp "eq" %t3, %null : !llvm.ptr
    scf.if %t3n {
    } else {
      llvm.call @free(%t3) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%st : i64)
  ^fail_taps(%t5: !llvm.ptr, %e5: i64):
    %t5n = llvm.icmp "eq" %t5, %null : !llvm.ptr
    scf.if %t5n {
    } else {
      llvm.call @free(%t5) : (!llvm.ptr) -> ()
    }
    %r = llvm.call @sh_fail(%ctx, %what, %e5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
