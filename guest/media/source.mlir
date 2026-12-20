// Streaming audio sources and the single-source playback chain (spec 18.1:
// "disk/network sources fill their queues asynchronously"; 18.4).
//
// Streaming clip source (@au_src, guest/layout/stream.mlir).  A stored
// clip is not decoded whole: an I/O-class task (work.spawn ... io) reads
// the object incrementally through a reader fn(rctx, rid, off, buf, len)
// -> bytes|err with the signature of obj_read (store/object.mlir; the
// store passes obj_read itself) into a 64 KiB input buffer and decodes
// whole decode units into a bounded ring of interleaved S16 frames.  The
// ring holds ceil(rate / 2 / unit) * unit frames: 500 ms of audio, enough
// to cover a store read (one 64 KiB extent decode, a few ms) plus the
// scheduling latency of an I/O-class task many times over, while bounding
// memory to rate * channels bytes; whole units keep every decoder write
// contiguous.  The ring is a single-producer single-consumer queue (L.
// Lamport, "Specifying Concurrent Program Modules", TOPLAS 1983): the
// producer publishes frames with a release store of @wpos, the consumer
// frees them with a release store of @rpos, each reading the other's
// counter with an acquire load, so neither side locks.  The consumer (the
// period callback on the deadline task) only copies out of the ring and
// wakes the producer's wait object: it never waits, reads storage or
// allocates.  An empty ring before the end plays silence and is counted
// (underflow frames and events).  The producer sleeps on its wait object
// while the ring has no room for a unit and is woken by every consumption.
// Decoding is O(frames); a consumer call is O(frames) with O(1) atomics.
//
// Decoders: one table entry per codec, chosen by the probe from the file
// header: the entry fills the codec's geometry (rate, channels, bits,
// bytes and frames of one decode unit, data extent) and stores its decode
// fn(src, in, n, out, max_frames, used*) -> frames|err, which decodes the
// whole units among the n input bytes (at most max_frames frames) into
// out as S16 and reports the bytes consumed.  Codec ids reuse the WAVE
// format tags:
//   1 PCM     RIFF/WAVE integer PCM, 8 (offset 128), 16, 24 or 32 bits, by
//             wav_decode_s16 (media/codec/wav.mlir) on each input span
//   6 A-law, 7 mu-law   G.711 bytes as stored (au_g711_s16)
//   17 IMA    IMA ADPCM blocks of block-align bytes (au_ima_block)
//   256 AIFF  big-endian signed PCM 8/16/24/32 bits from the SSND chunk
//   257 FLAC  RFC 9639 (media/codec/flac.mlir): the per-stream decoder
//             (@codec_state) needs the whole coded stream in memory, so
//             the input buffer is the object's size and the I/O task reads
//             it (in one read call, off the deadline task) before the first
//             decode; flac_dec_read then decodes block by block into the
//             ring as S16 (deeper streams truncated), the MD5 is verified
//             at the end and a mismatch or corrupt frame is the source's
//             error.  Memory O(coded size + channels x maximum block).
//   au_src_open(read, rctx, rid, size, out) -> 0|-EINVAL|-ENOMEM|read err
//       reads the header (the first 64 KiB), probes WAVE / AIFF, allocates
//       the ring; *out = source
//   au_src_info(src, out)   out = {codec, rate, channels, bits, frames}
//   au_src_start(src) -> 0|-ENOMEM   spawns the producer and waits until
//       the ring is half full or the clip ended (pre-roll)
//   au_src_read(src, out f32, frames) -> frames taken|-ENODATA   frames
//       from the ring as f32 (au_from_s16); the rest of out is silence
//       (an underflow unless the clip ended); -ENODATA once every frame
//       was delivered.  Never blocks or allocates.
//   au_src_take(src, sink, frames) -> frames taken|-ENODATA|err
//       passthrough: submits the ring's S16 frames to the sink straight
//       from the ring (au_sink_put, at most two spans) and silence for the
//       rest; never blocks or allocates.
//   au_src_stat(src, k) -> underflow frames (0), underflow events (1),
//       storage reads (2), producer waits (3), frames decoded (4), first
//       error (5); -EINVAL for another k
//   au_src_close(src)   stops and joins the producer, frees everything
// Codec building blocks (also used by media/audio.mlir's whole-clip
// decoders):
//   au_ima_block(blk, align, channels, out) -> frames   one WAVE IMA ADPCM
//       block: per channel a 4-byte header {predictor i16, step index, 0}
//       giving the first sample, then 4-byte groups of 8 samples per
//       channel in turn, decoded by adpcm_decode with the channel's
//       stride; 1 + 2 (align - 4 channels) / channels frames.  O(align).
//   au_g711_s16(bytes, n, law, out)   n G.711 bytes as stored (mu-law
//       complemented, A-law XOR 0x55) to S16; law 0 mu-law, 1 A-law.  O(n).
//
// Playback chain (@au_chain): one source feeding one sink, rendered one
// device period at a time on the player's deadline task
// (media/mediasched.mlir audio_play_start_fn with au_chain_render).  The
// source is pulled in blocks of ceil(rate / 50) frames (20 ms) through
// pull(ctx, out f32, frames) -> frames|-ENODATA (au_src_read or
// netsrc_read); each block runs the optional filters at the source rate
// (high-pass and low-pass Butterworth filters of order 1..8,
// media/iir.mlir, and a FIR, media/audio.mlir), is mapped to the device
// channels (identity, or the channel mean to mono, then copied to every
// device channel), resampled
// to the device rate (au_resampler_*, on the mono or identity-mapped
// stream, so a mono source is resampled once) and appended to a FIFO of
// device frames; a render takes one period from the FIFO into the sink
// (au_sink_write: one f32 -> device format conversion).  The FIFO
// decouples block and period sizes for any ratio.  At the end of the
// source one block of zeros flushes the resampler's delay, the last
// period is padded with silence and the next render returns 0.
// Passthrough: a source with a pass function whose S16 format, rate and
// channels equal the sink's fixed format (au_sink_set_format), with no
// filter, skips all of it: pass(ctx, sink, period) copies its frames
// straight into the device period (au_src_take), with the same pacing and
// underrun accounting.  Everything is allocated by au_chain_new; a render
// allocates nothing.  O(block (channels + filter taps + resampler taps))
// per block.
//   au_chain_new(pull, pass|null, ctx, rate, channels, format, sink, hp_hz,
//       lp_hz, order, taps|null, ntaps) -> chain|null   null for an
//       invalid filter or no memory; order applies to both Butterworth
//       filters
//   au_chain_render(chain) -> 1|0 (ended)|err
//   au_chain_passthrough(chain) -> 1|0
//   au_chain_resampler(chain) -> resampler|null
//   au_chain_steer(chain, clock) -> 0|-EINVAL (passthrough)|-ENOMEM
//       clock fn(ctx) -> f64 is the source clock's rate relative to the
//       local monotonic clock (netsrc_clock: the RTP sender estimate).
//       The chain gets a resampler if it had none (equal rates; quality 5)
//       and, before every block, sets its ratio to (device rate / source
//       rate) / clock (clamped to 1 +- 1 %) with au_resampler_set_ratio, so
//       the change lands at the block boundary with continuous phase and
//       the jitter buffer's level stays put instead of being trimmed by
//       packet skips.  Device frames per block are bounded for that
//       range.
//   au_chain_free(chain)    frees the chain (not the source or the sink)
module {
  llvm.mlir.global internal constant @g_riff("RIFF")
  llvm.mlir.global internal constant @g_wave("WAVE")
  llvm.mlir.global internal constant @g_form("FORM")
  llvm.mlir.global internal constant @g_aiff("AIFF")
  llvm.mlir.global internal constant @g_flac("fLaC")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @wav_decode_s16(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @aiff_parse_comm(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @aiff_ssnd_header(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @aiff_rate(i64, i64) -> i64
  llvm.func @flac_parse_streaminfo(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @flac_dec_new(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @flac_dec_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @flac_dec_free(!llvm.ptr)
  llvm.func @adpcm_decode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @g711_ulaw(i64) -> i64
  llvm.func @g711_alaw(i64) -> i64
  llvm.func @au_from_s16(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_downmix(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @au_upmix(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @au_iir_new(i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_iir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_fir_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @au_fir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_resampler_new(i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_resampler_run(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @au_resampler_set_ratio(!llvm.ptr, f64) -> i64
  llvm.func @au_sink_put(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_sink_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @le32_ld(!llvm.ptr) -> i64

  //===-- helpers -------------------------------------------------------===//

  func.func private @freep(%p: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %p, %z : !llvm.ptr
    scf.if %n {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  // The 4 bytes at buf + off equal tag (inside len).
  func.func private @tag_at(%buf: !llvm.ptr, %len: i64, %off: i64, %tag: !llvm.ptr) -> i1 {
    %c4 = arith.constant 4 : i64
    %z = arith.constant 0 : i32
    %end = arith.addi %off, %c4 : i64
    %fits = arith.cmpi ule, %end, %len : i64
    %r = scf.if %fits -> (i1) {
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcmp(%p, %tag, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %m, %z : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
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

  //===-- codec building blocks -----------------------------------------===//

  func.func @au_ima_block(%blk: !llvm.ptr, %align: i64, %ch: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c88 = arith.constant 88 : i64
    %hdrs = arith.muli %ch, %c4 : i64
    %body = arith.subi %align, %hdrs : i64
    %groups = arith.divui %body, %hdrs : i64
    %b2 = arith.muli %body, %c2 : i64
    %per = arith.divui %b2, %ch : i64
    %spb = arith.addi %per, %c1 : i64
    %state = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %sidx = llvm.getelementptr %state[1] : (!llvm.ptr) -> !llvm.ptr, i64
    scf.for %c = %c0 to %ch step %c1 : i64 {
      // Header: predictor (the block's first sample) and step index.
      %h = arith.muli %c, %c4 : i64
      %hp = llvm.getelementptr %blk[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pr16 = llvm.load %hp {alignment = 1 : i64} : !llvm.ptr -> i16
      %pred = arith.extsi %pr16 : i16 to i64
      %h2 = arith.addi %h, %c2 : i64
      %ip = llvm.getelementptr %blk[%h2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %i8v = llvm.load %ip : !llvm.ptr -> i8
      %idx0 = arith.extui %i8v : i8 to i64
      %idx = arith.minui %idx0, %c88 : i64
      llvm.store %pred, %state : i64, !llvm.ptr
      llvm.store %idx, %sidx : i64, !llvm.ptr
      %s0p = llvm.getelementptr %out[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %pr16, %s0p : i16, !llvm.ptr
      scf.for %g = %c0 to %groups step %c1 : i64 {
        %gc = arith.muli %g, %ch : i64
        %gi = arith.addi %gc, %c : i64
        %go = arith.muli %gi, %c4 : i64
        %src0 = arith.addi %hdrs, %go : i64
        %src = llvm.getelementptr %blk[%src0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %g8 = arith.muli %g, %c8 : i64
        %fr = arith.addi %g8, %c1 : i64
        %frc = arith.muli %fr, %ch : i64
        %di = arith.addi %frc, %c : i64
        %dst = llvm.getelementptr %out[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %k = llvm.call @adpcm_decode(%src, %c4, %dst, %ch, %state) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      }
    }
    return %spb : i64
  }

  func.func @au_g711_s16(%bytes: !llvm.ptr, %n: i64, %law: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c85 = arith.constant 85 : i64
    %c255 = arith.constant 255 : i64
    %alaw = arith.cmpi eq, %law, %c1 : i64
    %inv = arith.select %alaw, %c85, %c255 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %bp = llvm.getelementptr %bytes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %bp : !llvm.ptr -> i8
      %bv0 = arith.extui %b : i8 to i64
      %bv = arith.xori %bv0, %inv : i64
      %s = scf.if %alaw -> (i64) {
        %a = llvm.call @g711_alaw(%bv) : (i64) -> i64
        scf.yield %a : i64
      } else {
        %u = llvm.call @g711_ulaw(%bv) : (i64) -> i64
        scf.yield %u : i64
      }
      %h = arith.trunci %s : i64 to i16
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %h, %op : i16, !llvm.ptr
    }
    return
  }

  //===-- decoders (the codec table) ------------------------------------===//

  // Whole units among n bytes, at most max frames: (units, frames, bytes).
  func.func private @units(%src: !llvm.ptr, %n: i64, %max: i64) -> (i64, i64, i64) {
    %ub = layout.load %src, @au_src::@unit_bytes : !llvm.ptr -> i64
    %uf = layout.load %src, @au_src::@unit_frames : !llvm.ptr -> i64
    %a = arith.divui %n, %ub : i64
    %b = arith.divui %max, %uf : i64
    %k = arith.minui %a, %b : i64
    %f = arith.muli %k, %uf : i64
    %bytes = arith.muli %k, %ub : i64
    return %k, %f, %bytes : i64, i64, i64
  }

  func.func private @dec_pcm(%src: !llvm.ptr, %in: !llvm.ptr, %n: i64, %out: !llvm.ptr, %max: i64, %used: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %k, %f, %bytes = func.call @units(%src, %n, %max) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %ch = layout.load %src, @au_src::@channels : !llvm.ptr -> i64
    %bits = layout.load %src, @au_src::@bits : !llvm.ptr -> i64
    // wav_decode_s16 over this span: info {PCM, .., bits, .., offset 0,
    // length}.
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    func.call @st(%info, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c3, %bits) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c6, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c7, %bytes) : (!llvm.ptr, i64, i64) -> ()
    %count = arith.muli %f, %ch : i64
    %got = llvm.call @wav_decode_s16(%in, %info, %out, %count) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.store %bytes, %used : i64, !llvm.ptr
    return %f : i64
  }

  func.func private @dec_g711(%src: !llvm.ptr, %in: !llvm.ptr, %n: i64, %out: !llvm.ptr, %max: i64, %used: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %k, %f, %bytes = func.call @units(%src, %n, %max) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %codec = layout.load %src, @au_src::@codec : !llvm.ptr -> i64
    %isa = arith.cmpi eq, %codec, %c6 : i64
    %law = arith.select %isa, %c1, %c0 : i64
    func.call @au_g711_s16(%in, %bytes, %law, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    llvm.store %bytes, %used : i64, !llvm.ptr
    return %f : i64
  }

  func.func private @dec_ima(%src: !llvm.ptr, %in: !llvm.ptr, %n: i64, %out: !llvm.ptr, %max: i64, %used: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k, %f, %bytes = func.call @units(%src, %n, %max) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %ch = layout.load %src, @au_src::@channels : !llvm.ptr -> i64
    %ub = layout.load %src, @au_src::@unit_bytes : !llvm.ptr -> i64
    %uf = layout.load %src, @au_src::@unit_frames : !llvm.ptr -> i64
    scf.for %b = %c0 to %k step %c1 : i64 {
      %bo = arith.muli %b, %ub : i64
      %blk = llvm.getelementptr %in[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %fo = arith.muli %b, %uf : i64
      %so = arith.muli %fo, %ch : i64
      %dst = llvm.getelementptr %out[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %r = func.call @au_ima_block(%blk, %ub, %ch, %dst) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    }
    llvm.store %bytes, %used : i64, !llvm.ptr
    return %f : i64
  }

  // Signed big-endian samples to S16: the top 16 bits (8-bit << 8).
  func.func private @dec_aiff(%src: !llvm.ptr, %in: !llvm.ptr, %n: i64, %out: !llvm.ptr, %max: i64, %used: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %k, %f, %bytes = func.call @units(%src, %n, %max) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %ch = layout.load %src, @au_src::@channels : !llvm.ptr -> i64
    %bits = layout.load %src, @au_src::@bits : !llvm.ptr -> i64
    %b7 = arith.addi %bits, %c7 : i64
    %bps = arith.shrui %b7, %c3 : i64
    %is8 = arith.cmpi eq, %bps, %c1 : i64
    %count = arith.muli %f, %ch : i64
    scf.for %i = %c0 to %count step %c1 : i64 {
      %at = arith.muli %i, %bps : i64
      %hp = llvm.getelementptr %in[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %h8 = llvm.load %hp : !llvm.ptr -> i8
      %hi = arith.extui %h8 : i8 to i64
      %lo = scf.if %is8 -> (i64) {
        scf.yield %c0 : i64
      } else {
        %at1 = arith.addi %at, %c1 : i64
        %lp = llvm.getelementptr %in[%at1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l8 = llvm.load %lp : !llvm.ptr -> i8
        %l = arith.extui %l8 : i8 to i64
        scf.yield %l : i64
      }
      %hs = arith.shli %hi, %c8 : i64
      %v = arith.ori %hs, %lo : i64
      %v16 = arith.trunci %v : i64 to i16
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %v16, %op : i16, !llvm.ptr
    }
    llvm.store %bytes, %used : i64, !llvm.ptr
    return %f : i64
  }

  // FLAC: once the whole stream is in the input buffer, a decoder over it
  // (made on the first call) fills the ring; at its end the input is
  // released (used = n) so the producer finishes.
  func.func private @dec_flac(%src: !llvm.ptr, %in: !llvm.ptr, %n: i64, %out: !llvm.ptr, %max: i64, %used: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ebadmsg = arith.constant -74 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.store %c0, %used : i64, !llvm.ptr
    %off = layout.load %src, @au_src::@off : !llvm.ptr -> i64
    %end = layout.load %src, @au_src::@data_end : !llvm.ptr -> i64
    %all = arith.cmpi uge, %off, %end : i64
    cf.cond_br %all, ^dec, ^ret(%c0 : i64)
  ^dec:
    %d0 = layout.load %src, @au_src::@codec_state : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %d0, %z : !llvm.ptr
    %d = scf.if %none -> (!llvm.ptr) {
      %x = llvm.call @flac_dec_new(%in, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %x, %src, @au_src::@codec_state : !llvm.ptr, !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %d0 : !llvm.ptr
    }
    %bad = llvm.icmp "eq" %d, %z : !llvm.ptr
    cf.cond_br %bad, ^ret(%ebadmsg : i64), ^read
  ^read:
    %f = llvm.call @flac_dec_read(%d, %out, %max) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %fin = arith.cmpi eq, %f, %c0 : i64
    scf.if %fin {
      llvm.store %n, %used : i64, !llvm.ptr
    }
    cf.br ^ret(%f : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- probe ---------------------------------------------------------===//

  func.func private @set_codec(%src: !llvm.ptr, %codec: i64, %fn: !llvm.ptr, %rate: i64, %ch: i64, %bits: i64,
                               %ub: i64, %uf: i64, %off: i64, %end: i64) {
    layout.store %codec, %src, @au_src::@codec : i64, !llvm.ptr
    layout.store %fn, %src, @au_src::@decode : !llvm.ptr, !llvm.ptr
    layout.store %rate, %src, @au_src::@rate : i64, !llvm.ptr
    layout.store %ch, %src, @au_src::@channels : i64, !llvm.ptr
    layout.store %bits, %src, @au_src::@bits : i64, !llvm.ptr
    layout.store %ub, %src, @au_src::@unit_bytes : i64, !llvm.ptr
    layout.store %uf, %src, @au_src::@unit_frames : i64, !llvm.ptr
    layout.store %off, %src, @au_src::@data_off : i64, !llvm.ptr
    layout.store %end, %src, @au_src::@data_end : i64, !llvm.ptr
    layout.store %off, %src, @au_src::@off : i64, !llvm.ptr
    %len = arith.subi %end, %off : i64
    %units = arith.divui %len, %ub : i64
    %f = arith.muli %units, %uf : i64
    layout.store %f, %src, @au_src::@frames : i64, !llvm.ptr
    return
  }

  // RIFF/WAVE: 0 or -EINVAL.  The data length comes from the "data" chunk
  // header (wav_parse clamps it to the bytes of the header buffer), capped
  // by the object size.
  func.func private @probe_wav(%src: !llvm.ptr, %hdr: !llvm.ptr, %hlen: i64, %size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c17 = arith.constant 17 : i64
    %einval = arith.constant -22 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%hdr, %hlen, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^geom, ^ret(%einval : i64)
  ^geom:
    %tag = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %ch = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %rate = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %bits = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %off = func.call @ld(%info, %c6) : (!llvm.ptr, i64) -> i64
    %align = func.call @ld(%info, %c8) : (!llvm.ptr, i64) -> i64
    %szo = arith.subi %off, %c4 : i64
    %szp = llvm.getelementptr %hdr[%szo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dlen = func.call @le32_ld(%szp) : (!llvm.ptr) -> i64
    %end0 = arith.addi %off, %dlen : i64
    %end = arith.minui %end0, %size : i64
    %rok = arith.cmpi ugt, %rate, %c0 : i64
    %cok = arith.cmpi ugt, %ch, %c0 : i64
    %gok = arith.andi %rok, %cok : i1
    cf.cond_br %gok, ^kind, ^ret(%einval : i64)
  ^kind:
    cf.switch %tag : i64, [
      default: ^pcm,
      6: ^g711,
      7: ^g711,
      17: ^ima
    ]
  ^pcm:
    %bps = arith.shrui %bits, %c3 : i64
    %ub = arith.muli %bps, %ch : i64
    %fp = work.fn_addr @dec_pcm
    func.call @set_codec(%src, %c1, %fp, %rate, %ch, %bits, %ub, %c1, %off, %end) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^g711:
    %fg = work.fn_addr @dec_g711
    %c8b = arith.constant 8 : i64
    func.call @set_codec(%src, %tag, %fg, %rate, %ch, %c8b, %ch, %c1, %off, %end) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ima:
    // 1 + 2 (align - 4 ch) / ch frames per block; a block holds at least
    // one group per channel.
    %hdrs = arith.muli %ch, %c4 : i64
    %min = arith.muli %hdrs, %c2 : i64
    %big = arith.cmpi uge, %align, %min : i64
    cf.cond_br %big, ^ima_ok, ^ret(%einval : i64)
  ^ima_ok:
    %body = arith.subi %align, %hdrs : i64
    %b2 = arith.muli %body, %c2 : i64
    %per = arith.divui %b2, %ch : i64
    %spb = arith.addi %per, %c1 : i64
    %fi = work.fn_addr @dec_ima
    %c4b = arith.constant 4 : i64
    func.call @set_codec(%src, %c17, %fi, %rate, %ch, %c4b, %align, %spb, %off, %end) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func private @probe_aiff(%src: !llvm.ptr, %hdr: !llvm.ptr, %hlen: i64, %size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %einval = arith.constant -22 : i64
    %aiff = arith.constant 256 : i64
    %comm = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %ssnd = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = llvm.call @aiff_parse_comm(%hdr, %hlen, %comm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %cok = arith.cmpi eq, %rc, %c5 : i64
    cf.cond_br %cok, ^sound, ^ret(%einval : i64)
  ^sound:
    %rs = llvm.call @aiff_ssnd_header(%hdr, %hlen, %size, %ssnd) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %rs, %c4 : i64
    cf.cond_br %sok, ^geometry, ^ret(%einval : i64)
  ^geometry:
    %ch = func.call @ld(%comm, %c0) : (!llvm.ptr, i64) -> i64
    %frames = func.call @ld(%comm, %c1) : (!llvm.ptr, i64) -> i64
    %bits = func.call @ld(%comm, %c2) : (!llvm.ptr, i64) -> i64
    %exp = func.call @ld(%comm, %c3) : (!llvm.ptr, i64) -> i64
    %mant = func.call @ld(%comm, %c4) : (!llvm.ptr, i64) -> i64
    %rate = llvm.call @aiff_rate(%exp, %mant) : (i64, i64) -> i64
    %b7 = arith.addi %bits, %c7 : i64
    %bps = arith.shrui %b7, %c3 : i64
    %ub = arith.muli %bps, %ch : i64
    %bmin = arith.cmpi uge, %bits, %c1 : i64
    %bmax = arith.cmpi ule, %bits, %c32 : i64
    %rok = arith.cmpi ugt, %rate, %c0 : i64
    %bitsok = arith.andi %bmin, %bmax : i1
    %valid = arith.andi %bitsok, %rok : i1
    cf.cond_br %valid, ^set, ^ret(%einval : i64)
  ^set:
    %pad = func.call @ld(%ssnd, %c0) : (!llvm.ptr, i64) -> i64
    %data = func.call @ld(%ssnd, %c2) : (!llvm.ptr, i64) -> i64
    %off = func.call @ld(%ssnd, %c3) : (!llvm.ptr, i64) -> i64
    %avail = arith.subi %data, %pad : i64
    %claimed = arith.muli %frames, %ub : i64
    %bytes = arith.minui %avail, %claimed : i64
    %end = arith.addi %off, %bytes : i64
    %fa = work.fn_addr @dec_aiff
    func.call @set_codec(%src, %aiff, %fa, %rate, %ch, %bits, %ub, %c1, %off, %end) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // FLAC: STREAMINFO from the header; the whole object becomes the
  // input.  0 or -EINVAL.
  func.func private @probe_flac(%src: !llvm.ptr, %hdr: !llvm.ptr, %hlen: i64, %size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %flac = arith.constant 257 : i64
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @flac_parse_streaminfo(%hdr, %hlen, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c8 : i64
    cf.cond_br %ok, ^set, ^ret(%einval : i64)
  ^set:
    %rate = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %ch = func.call @ld(%info, %c5) : (!llvm.ptr, i64) -> i64
    %bits = func.call @ld(%info, %c6) : (!llvm.ptr, i64) -> i64
    %total = func.call @ld(%info, %c7) : (!llvm.ptr, i64) -> i64
    %ff = work.fn_addr @dec_flac
    // One "unit" is the whole object (input) or one frame (output).
    func.call @set_codec(%src, %flac, %ff, %rate, %ch, %bits, %size, %c1, %c0, %size) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    layout.store %total, %src, @au_src::@frames : i64, !llvm.ptr
    // The header is already read: keep it, continue after it.
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- source --------------------------------------------------------===//

  func.func @au_src_close(%src: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %src, @au_src::@task : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %z : !llvm.ptr
    scf.if %has {
      layout.store %c1, %src, @au_src::@stop atomic release : i64, !llvm.ptr
      %w = layout.addr %src, @au_src::@wait : !llvm.ptr
      work.wake %w, %c0
      %r = work.join %t
    }
    %cs = layout.load %src, @au_src::@codec_state : !llvm.ptr -> !llvm.ptr
    %hascs = llvm.icmp "ne" %cs, %z : !llvm.ptr
    scf.if %hascs {
      llvm.call @flac_dec_free(%cs) : (!llvm.ptr) -> ()
    }
    %ring = layout.load %src, @au_src::@ring : !llvm.ptr -> !llvm.ptr
    %inb = layout.load %src, @au_src::@inbuf : !llvm.ptr -> !llvm.ptr
    func.call @freep(%ring) : (!llvm.ptr) -> ()
    func.call @freep(%inb) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    return
  }

  func.func @au_src_open(%read: !llvm.ptr, %rctx: !llvm.ptr, %rid: i64, %size: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %hcap = arith.constant 65536 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %eio = arith.constant -5 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ssz = layout.size @au_src
    %src = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %ns = llvm.icmp "eq" %src, %z : !llvm.ptr
    cf.cond_br %ns, ^ret(%enomem : i64), ^hdr
  ^hdr:
    layout.store %read, %src, @au_src::@read : !llvm.ptr, !llvm.ptr
    layout.store %rctx, %src, @au_src::@rctx : !llvm.ptr, !llvm.ptr
    layout.store %rid, %src, @au_src::@rid : i64, !llvm.ptr
    %w = layout.addr %src, @au_src::@wait : !llvm.ptr
    %rw = layout.addr %src, @au_src::@ready : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%rw) : (!llvm.ptr) -> ()
    %inb = llvm.call @alloc(%hcap) : (i64) -> !llvm.ptr
    %ni = llvm.icmp "eq" %inb, %z : !llvm.ptr
    cf.cond_br %ni, ^fail(%enomem : i64), ^read
  ^read:
    layout.store %inb, %src, @au_src::@inbuf : !llvm.ptr, !llvm.ptr
    layout.store %hcap, %src, @au_src::@incap : i64, !llvm.ptr
    %hlen0 = arith.minui %size, %hcap : i64
    %got = llvm.call %read(%rctx, %rid, %c0, %inb, %hlen0) : !llvm.ptr, (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %rbad = arith.cmpi slt, %got, %c0 : i64
    cf.cond_br %rbad, ^fail(%got : i64), ^probe
  ^probe:
    %riff = llvm.mlir.addressof @g_riff : !llvm.ptr
    %wave = llvm.mlir.addressof @g_wave : !llvm.ptr
    %form = llvm.mlir.addressof @g_form : !llvm.ptr
    %aiff = llvm.mlir.addressof @g_aiff : !llvm.ptr
    %ir = func.call @tag_at(%inb, %got, %c0, %riff) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %iw = func.call @tag_at(%inb, %got, %c8, %wave) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %if = func.call @tag_at(%inb, %got, %c0, %form) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %ia = func.call @tag_at(%inb, %got, %c8, %aiff) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %iswav = arith.andi %ir, %iw : i1
    %isaiff = arith.andi %if, %ia : i1
    %gfl = llvm.mlir.addressof @g_flac : !llvm.ptr
    %isflac = func.call @tag_at(%inb, %got, %c0, %gfl) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %pr = scf.if %iswav -> (i64) {
      %x = func.call @probe_wav(%src, %inb, %got, %size) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = scf.if %isaiff -> (i64) {
        %y = func.call @probe_aiff(%src, %inb, %got, %size) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        %y = scf.if %isflac -> (i64) {
          %pf = func.call @probe_flac(%src, %inb, %got, %size) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          scf.yield %pf : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    %pok = arith.cmpi eq, %pr, %c0 : i64
    cf.cond_br %pok, ^ring, ^fail(%pr : i64)
  ^ring:
    // Ring: whole units covering 500 ms; input: at least two units.
    %rate = layout.load %src, @au_src::@rate : !llvm.ptr -> i64
    %ch = layout.load %src, @au_src::@channels : !llvm.ptr -> i64
    %ub = layout.load %src, @au_src::@unit_bytes : !llvm.ptr -> i64
    %uf = layout.load %src, @au_src::@unit_frames : !llvm.ptr -> i64
    %ubok = arith.cmpi ugt, %ub, %c0 : i64
    cf.cond_br %ubok, ^size, ^fail(%einval : i64)
  ^size:
    %half = arith.divui %rate, %c2 : i64
    %u1 = arith.subi %uf, %c1 : i64
    %h1 = arith.addi %half, %u1 : i64
    %nu0 = arith.divui %h1, %uf : i64
    %nu = arith.maxui %nu0, %c2 : i64
    %cap = arith.muli %nu, %uf : i64
    layout.store %cap, %src, @au_src::@cap : i64, !llvm.ptr
    %fb = arith.muli %ch, %c2 : i64
    %rb = arith.muli %cap, %fb : i64
    %ring = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "eq" %ring, %z : !llvm.ptr
    cf.cond_br %nr, ^fail(%enomem : i64), ^input
  ^input:
    layout.store %ring, %src, @au_src::@ring : !llvm.ptr, !llvm.ptr
    // Two units, or for FLAC exactly the whole object.
    %u2x = arith.muli %ub, %c2 : i64
    %cdc = layout.load %src, @au_src::@codec : !llvm.ptr -> i64
    %flc = arith.constant 257 : i64
    %isfl = arith.cmpi eq, %cdc, %flc : i64
    %u2 = arith.select %isfl, %ub, %u2x : i64
    %small = arith.cmpi ugt, %u2, %hcap : i64
    cf.cond_br %small, ^grow(%u2 : i64), ^done
  ^grow(%need: i64):
    llvm.call @free(%inb) : (!llvm.ptr) -> ()
    layout.store %z, %src, @au_src::@inbuf : !llvm.ptr, !llvm.ptr
    %nb = llvm.call @alloc(%need) : (i64) -> !llvm.ptr
    %nn = llvm.icmp "eq" %nb, %z : !llvm.ptr
    cf.cond_br %nn, ^fail(%enomem : i64), ^grown(%nb : !llvm.ptr)
  ^grown(%nbuf: !llvm.ptr):
    layout.store %nbuf, %src, @au_src::@inbuf : !llvm.ptr, !llvm.ptr
    layout.store %need, %src, @au_src::@incap : i64, !llvm.ptr
    cf.br ^done
  ^done:
    llvm.store %src, %out : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^fail(%e: i64):
    func.call @au_src_close(%src) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @au_src_info(%src: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %codec = layout.load %src, @au_src::@codec : !llvm.ptr -> i64
    %rate = layout.load %src, @au_src::@rate : !llvm.ptr -> i64
    %ch = layout.load %src, @au_src::@channels : !llvm.ptr -> i64
    %bits = layout.load %src, @au_src::@bits : !llvm.ptr -> i64
    %frames = layout.load %src, @au_src::@frames : !llvm.ptr -> i64
    func.call @st(%out, %c0, %codec) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %rate) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c2, %ch) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c3, %bits) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c4, %frames) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Producer step: refills the input buffer and decodes into the ring.
  // Returns (frames decoded, err, finished).
  func.func private @produce(%src: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %eio = arith.constant -5 : i64
    %read = layout.load %src, @au_src::@read : !llvm.ptr -> !llvm.ptr
    %rctx = layout.load %src, @au_src::@rctx : !llvm.ptr -> !llvm.ptr
    %rid = layout.load %src, @au_src::@rid : !llvm.ptr -> i64
    %inb = layout.load %src, @au_src::@inbuf : !llvm.ptr -> !llvm.ptr
    %incap = layout.load %src, @au_src::@incap : !llvm.ptr -> i64
    %end = layout.load %src, @au_src::@data_end : !llvm.ptr -> i64
    %ub = layout.load %src, @au_src::@unit_bytes : !llvm.ptr -> i64
    %uf = layout.load %src, @au_src::@unit_frames : !llvm.ptr -> i64
    %off0 = layout.load %src, @au_src::@off : !llvm.ptr -> i64
    %len0 = layout.load %src, @au_src::@inlen : !llvm.ptr -> i64
    // Input.
    %more = arith.cmpi ult, %off0, %end : i64
    %space = arith.cmpi ult, %len0, %incap : i64
    %doread = arith.andi %more, %space : i1
    %rr:2 = scf.if %doread -> (i64, i64) {
      %left = arith.subi %end, %off0 : i64
      %room = arith.subi %incap, %len0 : i64
      %want = arith.minui %left, %room : i64
      %dst = llvm.getelementptr %inb[%len0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %got = llvm.call %read(%rctx, %rid, %off0, %dst, %want) : !llvm.ptr, (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %c2s = arith.constant 2 : i64
      %sp = layout.addr %src, @au_src::@stat[%c2s] : !llvm.ptr
      %s = llvm.load %sp : !llvm.ptr -> i64
      %s1 = arith.addi %s, %c1 : i64
      llvm.store %s1, %sp : i64, !llvm.ptr
      %bad = arith.cmpi slt, %got, %c0 : i64
      %short = arith.cmpi eq, %got, %c0 : i64
      %e0 = arith.select %short, %eio, %c0 : i64
      %e = arith.select %bad, %got, %e0 : i64
      %g0 = arith.maxsi %got, %c0 : i64
      %off1 = arith.addi %off0, %g0 : i64
      layout.store %off1, %src, @au_src::@off : i64, !llvm.ptr
      %len1 = arith.addi %len0, %g0 : i64
      layout.store %len1, %src, @au_src::@inlen : i64, !llvm.ptr
      scf.yield %len1, %e : i64, i64
    } else {
      scf.yield %len0, %c0 : i64, i64
    }
    %rerr = arith.cmpi ne, %rr#1, %c0 : i64
    cf.cond_br %rerr, ^ret(%c0, %rr#1, %c1 : i64, i64, i64), ^decode
  ^decode:
    %len = arith.addi %rr#0, %c0 : i64
    %ring = layout.load %src, @au_src::@ring : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %src, @au_src::@cap : !llvm.ptr -> i64
    %ch = layout.load %src, @au_src::@channels : !llvm.ptr -> i64
    %wpos = layout.load %src, @au_src::@wpos : !llvm.ptr -> i64
    %rpos = layout.load %src, @au_src::@rpos atomic acquire : !llvm.ptr -> i64
    %used = arith.subi %wpos, %rpos : i64
    %free = arith.subi %cap, %used : i64
    %widx = arith.remui %wpos, %cap : i64
    %contig = arith.subi %cap, %widx : i64
    %room = arith.minui %free, %contig : i64
    %fits = arith.cmpi uge, %room, %uf : i64
    %whole = arith.cmpi uge, %len, %ub : i64
    %go = arith.andi %fits, %whole : i1
    cf.cond_br %go, ^run, ^idle(%room : i64)
  ^run:
    %fn = layout.load %src, @au_src::@decode : !llvm.ptr -> !llvm.ptr
    %so = arith.muli %widx, %ch : i64
    %dst = llvm.getelementptr %ring[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %usedp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %f = llvm.call %fn(%src, %inb, %len, %dst, %room, %usedp) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %fbad = arith.cmpi slt, %f, %c0 : i64
    cf.cond_br %fbad, ^ret(%c0, %f, %c1 : i64, i64, i64), ^publish
  ^publish:
    %ub2 = llvm.load %usedp : !llvm.ptr -> i64
    %rest = arith.subi %len, %ub2 : i64
    %tail = llvm.getelementptr %inb[%ub2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mv = llvm.call @memmove(%inb, %tail, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %rest, %src, @au_src::@inlen : i64, !llvm.ptr
    %w1 = arith.addi %wpos, %f : i64
    layout.store %w1, %src, @au_src::@wpos atomic release : i64, !llvm.ptr
    cf.br ^ret(%f, %c0, %c0 : i64, i64, i64)
  ^idle(%rm: i64):
    // Finished when no further unit can be read or decoded.
    %off = layout.load %src, @au_src::@off : !llvm.ptr -> i64
    %drained = arith.cmpi uge, %off, %end : i64
    %partial = arith.cmpi ult, %len, %ub : i64
    %fin = arith.andi %drained, %partial : i1
    %fv = arith.select %fin, %c1, %c0 : i64
    cf.br ^ret(%c0, %c0, %fv : i64, i64, i64)
  ^ret(%a: i64, %b: i64, %c: i64):
    return %a, %b, %c : i64, i64, i64
  }

  // Signals the pre-roll wait once the ring is half full.
  func.func private @maybe_ready(%src: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cap = layout.load %src, @au_src::@cap : !llvm.ptr -> i64
    %w = layout.load %src, @au_src::@wpos : !llvm.ptr -> i64
    %r = layout.load %src, @au_src::@rpos atomic acquire : !llvm.ptr -> i64
    %n = arith.subi %w, %r : i64
    %half = arith.divui %cap, %c2 : i64
    %full = arith.cmpi uge, %n, %half : i64
    scf.if %full {
      %rw = layout.addr %src, @au_src::@ready : !llvm.ptr
      work.wake %rw, %c0
    }
    return
  }

  // The producer task: decodes until the clip ends, an error, or stop.
  func.func private @src_main(%src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %w = layout.addr %src, @au_src::@wait : !llvm.ptr
    %uf = layout.load %src, @au_src::@unit_frames : !llvm.ptr -> i64
    %cap = layout.load %src, @au_src::@cap : !llvm.ptr -> i64
    %err = scf.while (%e = %c0, %fin = %c0) : (i64, i64) -> i64 {
      %stop = layout.load %src, @au_src::@stop atomic acquire : !llvm.ptr -> i64
      %run0 = arith.cmpi eq, %stop, %c0 : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %live = arith.cmpi eq, %fin, %c0 : i64
      %r1 = arith.andi %run0, %ok : i1
      %go = arith.andi %r1, %live : i1
      scf.condition(%go) %e : i64
    } do {
    ^bb0(%e1: i64):
      %p:3 = func.call @produce(%src) : (!llvm.ptr) -> (i64, i64, i64)
      func.call @maybe_ready(%src) : (!llvm.ptr) -> ()
      // No progress and not finished: wait for room unless the ring has
      // room for a unit again (then input was short: read on).
      %none = arith.cmpi eq, %p#0, %c0 : i64
      %clean = arith.cmpi eq, %p#1, %c0 : i64
      %open = arith.cmpi eq, %p#2, %c0 : i64
      %n0 = arith.andi %none, %clean : i1
      %idle = arith.andi %n0, %open : i1
      scf.if %idle {
        llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
        %wp = layout.load %src, @au_src::@wpos : !llvm.ptr -> i64
        %rp = layout.load %src, @au_src::@rpos atomic acquire : !llvm.ptr -> i64
        %stop = layout.load %src, @au_src::@stop atomic acquire : !llvm.ptr -> i64
        %used = arith.subi %wp, %rp : i64
        %free = arith.subi %cap, %used : i64
        %widx = arith.remui %wp, %cap : i64
        %contig = arith.subi %cap, %widx : i64
        %room = arith.minui %free, %contig : i64
        %full = arith.cmpi ult, %room, %uf : i64
        %running = arith.cmpi eq, %stop, %c0 : i64
        %block = arith.andi %full, %running : i1
        scf.if %block {
          %sp = layout.addr %src, @au_src::@stat[%c3] : !llvm.ptr
          %s = llvm.load %sp : !llvm.ptr -> i64
          %s1 = arith.addi %s, %c1 : i64
          llvm.store %s1, %sp : i64, !llvm.ptr
          %v = work.wait %w
        }
      }
      scf.yield %p#1, %p#2 : i64, i64
    }
    layout.store %err, %src, @au_src::@error : i64, !llvm.ptr
    layout.store %c1, %src, @au_src::@eof atomic release : i64, !llvm.ptr
    %rw = layout.addr %src, @au_src::@ready : !llvm.ptr
    work.wake %rw, %c0
    return %err : i64
  }

  func.func @au_src_start(%src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @src_main(%src) io
    %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %nt, ^ret(%enomem : i64), ^wait
  ^wait:
    layout.store %t, %src, @au_src::@task : !llvm.ptr, !llvm.ptr
    %rw = layout.addr %src, @au_src::@ready : !llvm.ptr
    %v = work.wait %rw
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Consumer side: (ring pointer, frames readable now, ended) where ended
  // means the producer finished and every frame was read.
  func.func private @readable(%src: !llvm.ptr) -> (i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %eof = layout.load %src, @au_src::@eof atomic acquire : !llvm.ptr -> i64
    %w = layout.load %src, @au_src::@wpos atomic acquire : !llvm.ptr -> i64
    %r = layout.load %src, @au_src::@rpos : !llvm.ptr -> i64
    %n = arith.subi %w, %r : i64
    %done = arith.cmpi ne, %eof, %c0 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %ended = arith.andi %done, %empty : i1
    return %r, %n, %ended : i64, i64, i1
  }

  // Consumer bookkeeping after taking n of `frames`: underflow when short
  // before the end; frees the frames and wakes the producer.
  func.func private @consumed(%src: !llvm.ptr, %r: i64, %n: i64, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %short = arith.cmpi ult, %n, %frames : i64
    %eof = layout.load %src, @au_src::@eof atomic acquire : !llvm.ptr -> i64
    %live = arith.cmpi eq, %eof, %c0 : i64
    %under = arith.andi %short, %live : i1
    scf.if %under {
      %p0 = layout.addr %src, @au_src::@stat[%c0] : !llvm.ptr
      %p1 = layout.addr %src, @au_src::@stat[%c1] : !llvm.ptr
      %a = llvm.load %p0 : !llvm.ptr -> i64
      %b = llvm.load %p1 : !llvm.ptr -> i64
      %miss = arith.subi %frames, %n : i64
      %a1 = arith.addi %a, %miss : i64
      %b1 = arith.addi %b, %c1 : i64
      llvm.store %a1, %p0 : i64, !llvm.ptr
      llvm.store %b1, %p1 : i64, !llvm.ptr
    }
    %some = arith.cmpi ugt, %n, %c0 : i64
    scf.if %some {
      %r1 = arith.addi %r, %n : i64
      layout.store %r1, %src, @au_src::@rpos atomic release : i64, !llvm.ptr
      %w = layout.addr %src, @au_src::@wait : !llvm.ptr
      work.wake %w, %c0
    }
    return
  }

  func.func @au_src_read(%src: !llvm.ptr, %out: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %enodata = arith.constant -61 : i64
    %r, %avail, %ended = func.call @readable(%src) : (!llvm.ptr) -> (i64, i64, i1)
    cf.cond_br %ended, ^ret(%enodata : i64), ^copy
  ^copy:
    %ring = layout.load %src, @au_src::@ring : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %src, @au_src::@cap : !llvm.ptr -> i64
    %ch = layout.load %src, @au_src::@channels : !llvm.ptr -> i64
    %n = arith.minui %avail, %frames : i64
    %ridx = arith.remui %r, %cap : i64
    %contig = arith.subi %cap, %ridx : i64
    %k1 = arith.minui %n, %contig : i64
    %k2 = arith.subi %n, %k1 : i64
    %so = arith.muli %ridx, %ch : i64
    %s1 = llvm.getelementptr %ring[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %c1n = arith.muli %k1, %ch : i64
    llvm.call @au_from_s16(%s1, %out, %c1n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %d2 = llvm.getelementptr %out[%c1n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %c2n = arith.muli %k2, %ch : i64
    llvm.call @au_from_s16(%ring, %d2, %c2n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %nn = arith.muli %n, %ch : i64
    %all = arith.muli %frames, %ch : i64
    %rest = arith.subi %all, %nn : i64
    %d3 = llvm.getelementptr %out[%nn] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %rb = arith.muli %rest, %c4 : i64
    %ms = llvm.call @memset(%d3, %z8, %rb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    func.call @consumed(%src, %r, %n, %frames) : (!llvm.ptr, i64, i64, i64) -> ()
    cf.br ^ret(%n : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @au_src_take(%src: !llvm.ptr, %sink: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodata = arith.constant -61 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r, %avail, %ended = func.call @readable(%src) : (!llvm.ptr) -> (i64, i64, i1)
    cf.cond_br %ended, ^ret(%enodata : i64), ^put
  ^put:
    %ring = layout.load %src, @au_src::@ring : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %src, @au_src::@cap : !llvm.ptr -> i64
    %ch = layout.load %src, @au_src::@channels : !llvm.ptr -> i64
    %n = arith.minui %avail, %frames : i64
    %ridx = arith.remui %r, %cap : i64
    %contig = arith.subi %cap, %ridx : i64
    %k1 = arith.minui %n, %contig : i64
    %k2 = arith.subi %n, %k1 : i64
    %rest = arith.subi %frames, %n : i64
    %so = arith.muli %ridx, %ch : i64
    %s1 = llvm.getelementptr %ring[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    // Spans in order: the ring up to its end, its start, then silence.
    %e1 = func.call @put_span(%sink, %s1, %k1, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e2 = func.call @put_span(%sink, %ring, %k2, %e1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e3 = func.call @put_span(%sink, %null, %rest, %e2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    func.call @consumed(%src, %r, %n, %frames) : (!llvm.ptr, i64, i64, i64) -> ()
    %bad = arith.cmpi slt, %e3, %c0 : i64
    %res = arith.select %bad, %e3, %n : i64
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // au_sink_put of k > 0 frames unless an earlier span failed; the first
  // error.
  func.func private @put_span(%sink: !llvm.ptr, %p: !llvm.ptr, %k: i64, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %some = arith.cmpi sgt, %k, %c0 : i64
    %clean = arith.cmpi eq, %err, %c0 : i64
    %go = arith.andi %some, %clean : i1
    %r = scf.if %go -> (i64) {
      %w = llvm.call @au_sink_put(%sink, %p, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %w, %c0 : i64
      %e = arith.select %bad, %w, %c0 : i64
      scf.yield %e : i64
    } else {
      scf.yield %err : i64
    }
    return %r : i64
  }

  func.func @au_src_stat(%src: !llvm.ptr, %k: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %lt4 = arith.cmpi ult, %k, %c4 : i64
    cf.cond_br %lt4, ^stat, ^more
  ^stat:
    %v = layout.load %src, @au_src::@stat[%k] : !llvm.ptr -> i64
    return %v : i64
  ^more:
    %is4 = arith.cmpi eq, %k, %c4 : i64
    %is5 = arith.cmpi eq, %k, %c5 : i64
    %w = layout.load %src, @au_src::@wpos atomic acquire : !llvm.ptr -> i64
    %e = layout.load %src, @au_src::@error : !llvm.ptr -> i64
    %a = arith.select %is5, %e, %einval : i64
    %b = arith.select %is4, %w, %a : i64
    return %b : i64
  }

  //===-- playback chain (@au_chain) ------------------------------------===//

  func.func @au_chain_free(%c: !llvm.ptr) {
    %hp = layout.load %c, @au_chain::@hp : !llvm.ptr -> !llvm.ptr
    %lp = layout.load %c, @au_chain::@lp : !llvm.ptr -> !llvm.ptr
    %fir = layout.load %c, @au_chain::@fir : !llvm.ptr -> !llvm.ptr
    %rs = layout.load %c, @au_chain::@rs : !llvm.ptr -> !llvm.ptr
    %inb = layout.load %c, @au_chain::@inb : !llvm.ptr -> !llvm.ptr
    %tmp = layout.load %c, @au_chain::@tmp : !llvm.ptr -> !llvm.ptr
    %map = layout.load %c, @au_chain::@map : !llvm.ptr -> !llvm.ptr
    %fifo = layout.load %c, @au_chain::@fifo : !llvm.ptr -> !llvm.ptr
    func.call @freep(%hp) : (!llvm.ptr) -> ()
    func.call @freep(%lp) : (!llvm.ptr) -> ()
    func.call @freep(%fir) : (!llvm.ptr) -> ()
    func.call @freep(%rs) : (!llvm.ptr) -> ()
    func.call @freep(%inb) : (!llvm.ptr) -> ()
    func.call @freep(%tmp) : (!llvm.ptr) -> ()
    func.call @freep(%map) : (!llvm.ptr) -> ()
    func.call @freep(%fifo) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return
  }

  // An f32 buffer of n samples, or null.
  func.func private @fbuf(%n: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %b = arith.muli %n, %c4 : i64
    %p = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // A Butterworth filter of `kind` (0 low-pass, 1 high-pass) and `order`
  // at hz (0: none), its form by au_iir_new's rule for calls of `frames`;
  // (node, ok).
  func.func private @butter(%kind: i64, %hz: i64, %rate: i64, %ch: i64, %order: i64, %frames: i64) -> (!llvm.ptr, i1) {
    %c0 = arith.constant 0 : i64
    %none = arith.constant 0.0 : f64
    %z = llvm.mlir.zero : !llvm.ptr
    %want = arith.cmpi ne, %hz, %c0 : i64
    %r:2 = scf.if %want -> (!llvm.ptr, i1) {
      %f = arith.uitofp %hz : i64 to f64
      %rule = arith.constant -1 : i64
      %b = llvm.call @au_iir_new(%kind, %order, %rate, %f, %none, %ch, %rule, %frames) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %b, %z : !llvm.ptr
      scf.yield %b, %ok : !llvm.ptr, i1
    } else {
      %t = arith.constant true
      scf.yield %z, %t : !llvm.ptr, i1
    }
    return %r#0, %r#1 : !llvm.ptr, i1
  }

  func.func @au_chain_new(%pull: !llvm.ptr, %pass: !llvm.ptr, %ctx: !llvm.ptr, %rate: i64, %ch: i64, %fmt: i64,
                          %sink: !llvm.ptr, %hp: i64, %lp: i64, %order: i64, %taps: !llvm.ptr, %ntaps: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c49 = arith.constant 49 : i64
    %c50 = arith.constant 50 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %csz = layout.size @au_chain
    %c = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %nc = llvm.icmp "eq" %c, %z : !llvm.ptr
    cf.cond_br %nc, ^ret(%z : !llvm.ptr), ^init
  ^init:
    %drate = layout.load %sink, @au_sink::@rate : !llvm.ptr -> i64
    %dch = layout.load %sink, @au_sink::@channels : !llvm.ptr -> i64
    %period = layout.load %sink, @au_sink::@period : !llvm.ptr -> i64
    %want = layout.load %sink, @au_sink::@want : !llvm.ptr -> i64
    layout.store %pull, %c, @au_chain::@pull : !llvm.ptr, !llvm.ptr
    layout.store %pass, %c, @au_chain::@pass : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %c, @au_chain::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %sink, %c, @au_chain::@sink : !llvm.ptr, !llvm.ptr
    layout.store %rate, %c, @au_chain::@src_rate : i64, !llvm.ptr
    layout.store %ch, %c, @au_chain::@src_ch : i64, !llvm.ptr
    layout.store %drate, %c, @au_chain::@dev_rate : i64, !llvm.ptr
    layout.store %dch, %c, @au_chain::@dev_ch : i64, !llvm.ptr
    layout.store %period, %c, @au_chain::@period : i64, !llvm.ptr
    // Passthrough: same S16 format, rate and channels, no filter.
    %haspass = llvm.icmp "ne" %pass, %z : !llvm.ptr
    %nohp = arith.cmpi eq, %hp, %c0 : i64
    %nolp = arith.cmpi eq, %lp, %c0 : i64
    %nofir = arith.cmpi eq, %ntaps, %c0 : i64
    %srate = arith.cmpi eq, %rate, %drate : i64
    %sch = arith.cmpi eq, %ch, %dch : i64
    %s16 = arith.constant 5 : i64
    %isf = arith.cmpi eq, %fmt, %s16 : i64
    %sfmt = arith.cmpi eq, %want, %fmt : i64
    %p0 = arith.andi %haspass, %nohp : i1
    %p1 = arith.andi %nolp, %nofir : i1
    %p2 = arith.andi %srate, %sch : i1
    %p3 = arith.andi %isf, %sfmt : i1
    %p01 = arith.andi %p0, %p1 : i1
    %p23 = arith.andi %p2, %p3 : i1
    %pt = arith.andi %p01, %p23 : i1
    cf.cond_br %pt, ^pass, ^graph
  ^pass:
    layout.store %c1, %c, @au_chain::@passthrough : i64, !llvm.ptr
    cf.br ^ret(%c : !llvm.ptr)
  ^graph:
    // Block = ceil(rate / 50) source frames (20 ms).
    %r49 = arith.addi %rate, %c49 : i64
    %block = arith.divui %r49, %c50 : i64
    layout.store %block, %c, @au_chain::@block : i64, !llvm.ptr
    %hpn:2 = func.call @butter(%c1, %hp, %rate, %ch, %order, %block) : (i64, i64, i64, i64, i64, i64) -> (!llvm.ptr, i1)
    layout.store %hpn#0, %c, @au_chain::@hp : !llvm.ptr, !llvm.ptr
    %lpn:2 = func.call @butter(%c0, %lp, %rate, %ch, %order, %block) : (i64, i64, i64, i64, i64, i64) -> (!llvm.ptr, i1)
    layout.store %lpn#0, %c, @au_chain::@lp : !llvm.ptr, !llvm.ptr
    %fok = scf.if %nofir -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %f = llvm.call @au_fir_new(%taps, %ntaps, %ch) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      layout.store %f, %c, @au_chain::@fir : !llvm.ptr, !llvm.ptr
      %ok = llvm.icmp "ne" %f, %z : !llvm.ptr
      scf.yield %ok : i1
    }
    // Resampled channels: the identity map keeps the source channels,
    // every other map passes through mono.
    %rch = arith.select %sch, %ch, %c1 : i64
    %rsok = scf.if %srate -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %quality = arith.constant 5 : i64
      %rs = llvm.call @au_resampler_new(%rate, %drate, %rch, %block, %quality) : (i64, i64, i64, i64, i64) -> !llvm.ptr
      layout.store %rs, %c, @au_chain::@rs : !llvm.ptr, !llvm.ptr
      %ok = llvm.icmp "ne" %rs, %z : !llvm.ptr
      scf.yield %ok : i1
    }
    // Device frames per block: at most ceil(block drate 1.01 / rate) + 1
    // (a steered ratio stays within 1 %).
    %bd0 = arith.muli %block, %drate : i64
    %c100 = arith.constant 100 : i64
    %bdp = arith.divui %bd0, %c100 : i64
    %bd = arith.addi %bd0, %bdp : i64
    %drf = arith.uitofp %drate : i64 to f64
    %srf = arith.uitofp %rate : i64 to f64
    %nominal = arith.divf %drf, %srf : f64
    layout.store %nominal, %c, @au_chain::@nominal : f64, !llvm.ptr
    %r1 = arith.subi %rate, %c1 : i64
    %bd1 = arith.addi %bd, %r1 : i64
    %maxo0 = arith.divui %bd1, %rate : i64
    %maxo = arith.addi %maxo0, %c2 : i64
    %two = arith.muli %maxo, %c2 : i64
    %fcap = arith.addi %period, %two : i64
    layout.store %fcap, %c, @au_chain::@fifo_cap : i64, !llvm.ptr
    layout.store %maxo, %c, @au_chain::@maxo : i64, !llvm.ptr
    %nin = arith.muli %block, %ch : i64
    %inb = func.call @fbuf(%nin) : (i64) -> !llvm.ptr
    %tmp = func.call @fbuf(%nin) : (i64) -> !llvm.ptr
    %nmap = arith.muli %maxo, %rch : i64
    %map = func.call @fbuf(%nmap) : (i64) -> !llvm.ptr
    %nf = arith.muli %fcap, %dch : i64
    %fifo = func.call @fbuf(%nf) : (i64) -> !llvm.ptr
    layout.store %inb, %c, @au_chain::@inb : !llvm.ptr, !llvm.ptr
    layout.store %tmp, %c, @au_chain::@tmp : !llvm.ptr, !llvm.ptr
    layout.store %map, %c, @au_chain::@map : !llvm.ptr, !llvm.ptr
    layout.store %fifo, %c, @au_chain::@fifo : !llvm.ptr, !llvm.ptr
    %b0 = llvm.icmp "ne" %inb, %z : !llvm.ptr
    %b1 = llvm.icmp "ne" %tmp, %z : !llvm.ptr
    %b2 = llvm.icmp "ne" %map, %z : !llvm.ptr
    %b3 = llvm.icmp "ne" %fifo, %z : !llvm.ptr
    %a0 = arith.andi %b0, %b1 : i1
    %a1 = arith.andi %b2, %b3 : i1
    %a2 = arith.andi %hpn#1, %lpn#1 : i1
    %a3 = arith.andi %fok, %rsok : i1
    %a4 = arith.andi %a0, %a1 : i1
    %a5 = arith.andi %a2, %a3 : i1
    %all = arith.andi %a4, %a5 : i1
    cf.cond_br %all, ^ret(%c : !llvm.ptr), ^undo
  ^undo:
    func.call @au_chain_free(%c) : (!llvm.ptr) -> ()
    cf.br ^ret(%z : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  func.func @au_chain_passthrough(%c: !llvm.ptr) -> i64 {
    %v = layout.load %c, @au_chain::@passthrough : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @au_chain_steer(%c: !llvm.ptr, %clock: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pt = layout.load %c, @au_chain::@passthrough : !llvm.ptr -> i64
    %ispt = arith.cmpi ne, %pt, %c0 : i64
    cf.cond_br %ispt, ^ret(%einval : i64), ^rs
  ^rs:
    %rs0 = layout.load %c, @au_chain::@rs : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %rs0, %z : !llvm.ptr
    cf.cond_br %has, ^set, ^make
  ^make:
    // Equal rates: a resampler of the channels process() feeds it.
    %rate = layout.load %c, @au_chain::@src_rate : !llvm.ptr -> i64
    %sch = layout.load %c, @au_chain::@src_ch : !llvm.ptr -> i64
    %dch = layout.load %c, @au_chain::@dev_ch : !llvm.ptr -> i64
    %block = layout.load %c, @au_chain::@block : !llvm.ptr -> i64
    %same = arith.cmpi eq, %sch, %dch : i64
    %rch = arith.select %same, %sch, %c1 : i64
    %quality = arith.constant 5 : i64
    %rs = llvm.call @au_resampler_new(%rate, %rate, %rch, %block, %quality) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %nrs = llvm.icmp "eq" %rs, %z : !llvm.ptr
    cf.cond_br %nrs, ^ret(%enomem : i64), ^store
  ^store:
    layout.store %rs, %c, @au_chain::@rs : !llvm.ptr, !llvm.ptr
    cf.br ^set
  ^set:
    layout.store %clock, %c, @au_chain::@clock : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Before a block: the steered ratio (nominal / clock, clock clamped to
  // 1 +- 1 %), applied by the resampler at its next run.
  func.func private @steer(%c: !llvm.ptr, %rs: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %lo = arith.constant 0.99 : f64
    %hi = arith.constant 1.01 : f64
    %clock = layout.load %c, @au_chain::@clock : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %clock, %z : !llvm.ptr
    scf.if %has {
      %ctx = layout.load %c, @au_chain::@ctx : !llvm.ptr -> !llvm.ptr
      %r = llvm.call %clock(%ctx) : !llvm.ptr, (!llvm.ptr) -> f64
      %r0 = arith.maximumf %r, %lo : f64
      %rc = arith.minimumf %r0, %hi : f64
      %nom = layout.load %c, @au_chain::@nominal : !llvm.ptr -> f64
      %ratio = arith.divf %nom, %rc : f64
      // Within 1 % of the creation ratio set_ratio cannot refuse.
      %sr = llvm.call @au_resampler_set_ratio(%rs, %ratio) : (!llvm.ptr, f64) -> i64
    }
    return
  }

  func.func @au_chain_resampler(%c: !llvm.ptr) -> !llvm.ptr {
    %v = layout.load %c, @au_chain::@rs : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }

  // One block of inb (block source frames) through filters, channel map
  // and resampler onto the FIFO's tail.
  func.func private @process(%c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %block = layout.load %c, @au_chain::@block : !llvm.ptr -> i64
    %sch = layout.load %c, @au_chain::@src_ch : !llvm.ptr -> i64
    %dch = layout.load %c, @au_chain::@dev_ch : !llvm.ptr -> i64
    %inb = layout.load %c, @au_chain::@inb : !llvm.ptr -> !llvm.ptr
    %tmp = layout.load %c, @au_chain::@tmp : !llvm.ptr -> !llvm.ptr
    %map = layout.load %c, @au_chain::@map : !llvm.ptr -> !llvm.ptr
    %hp = layout.load %c, @au_chain::@hp : !llvm.ptr -> !llvm.ptr
    %lp = layout.load %c, @au_chain::@lp : !llvm.ptr -> !llvm.ptr
    %fir = layout.load %c, @au_chain::@fir : !llvm.ptr -> !llvm.ptr
    %rs = layout.load %c, @au_chain::@rs : !llvm.ptr -> !llvm.ptr
    %hashp = llvm.icmp "ne" %hp, %z : !llvm.ptr
    scf.if %hashp {
      llvm.call @au_iir_run(%hp, %inb, %inb, %block) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %haslp = llvm.icmp "ne" %lp, %z : !llvm.ptr
    scf.if %haslp {
      llvm.call @au_iir_run(%lp, %inb, %inb, %block) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    // x: the current block, y: the other buffer.
    %hasfir = llvm.icmp "ne" %fir, %z : !llvm.ptr
    %x0 = arith.select %hasfir, %tmp, %inb : !llvm.ptr
    %y0 = arith.select %hasfir, %inb, %tmp : !llvm.ptr
    scf.if %hasfir {
      llvm.call @au_fir_run(%fir, %inb, %tmp, %block) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %same = arith.cmpi eq, %sch, %dch : i64
    %multi = arith.cmpi ugt, %sch, %c1 : i64
    %down0 = arith.cmpi ne, %sch, %dch : i64
    %down = arith.andi %down0, %multi : i1
    scf.if %down {
      llvm.call @au_downmix(%x0, %y0, %block, %sch) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    %x1 = arith.select %down, %y0, %x0 : !llvm.ptr
    %rch = arith.select %same, %sch, %c1 : i64
    %hasrs = llvm.icmp "ne" %rs, %z : !llvm.ptr
    %frames = scf.if %hasrs -> (i64) {
      func.call @steer(%c, %rs) : (!llvm.ptr, !llvm.ptr) -> ()
      %maxo = layout.load %c, @au_chain::@maxo : !llvm.ptr -> i64
      %n = llvm.call @au_resampler_run(%rs, %x1, %block, %map, %maxo) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %n : i64
    } else {
      scf.yield %block : i64
    }
    %x2 = arith.select %hasrs, %map, %x1 : !llvm.ptr
    %fifo = layout.load %c, @au_chain::@fifo : !llvm.ptr -> !llvm.ptr
    %fn = layout.load %c, @au_chain::@fifo_n : !llvm.ptr -> i64
    %to = arith.muli %fn, %dch : i64
    %tail = llvm.getelementptr %fifo[%to] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %up0 = arith.cmpi ne, %sch, %dch : i64
    %dmulti = arith.cmpi ugt, %dch, %c1 : i64
    %up = arith.andi %up0, %dmulti : i1
    scf.if %up {
      llvm.call @au_upmix(%x2, %tail, %frames, %dch) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    } else {
      %ns = arith.muli %frames, %rch : i64
      %nb = arith.muli %ns, %c4 : i64
      %cp = llvm.call @memcpy(%tail, %x2, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %fn1 = arith.addi %fn, %frames : i64
    layout.store %fn1, %c, @au_chain::@fifo_n : i64, !llvm.ptr
    return
  }

  func.func @au_chain_render(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %enodata = arith.constant -61 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sink = layout.load %c, @au_chain::@sink : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %c, @au_chain::@ctx : !llvm.ptr -> !llvm.ptr
    %period = layout.load %c, @au_chain::@period : !llvm.ptr -> i64
    %pt = layout.load %c, @au_chain::@passthrough : !llvm.ptr -> i64
    %ispt = arith.cmpi ne, %pt, %c0 : i64
    cf.cond_br %ispt, ^pass, ^fill
  ^pass:
    %pass = layout.load %c, @au_chain::@pass : !llvm.ptr -> !llvm.ptr
    %gp = llvm.call %pass(%ctx, %sink, %period) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> i64
    %pend = arith.cmpi eq, %gp, %enodata : i64
    %pbad = arith.cmpi slt, %gp, %c0 : i64
    %pr0 = arith.select %pbad, %gp, %c1 : i64
    %pr = arith.select %pend, %c0, %pr0 : i64
    cf.br ^ret(%pr : i64)
  ^fill:
    %pull = layout.load %c, @au_chain::@pull : !llvm.ptr -> !llvm.ptr
    %block = layout.load %c, @au_chain::@block : !llvm.ptr -> i64
    %sch = layout.load %c, @au_chain::@src_ch : !llvm.ptr -> i64
    %inb = layout.load %c, @au_chain::@inb : !llvm.ptr -> !llvm.ptr
    %rs = layout.load %c, @au_chain::@rs : !llvm.ptr -> !llvm.ptr
    // Until a period is buffered: pull and process a block; after the end
    // one zero block flushes the resampler, then stop.  (status, err)
    %st:2 = scf.while (%e = %c0, %stop = %c0) : (i64, i64) -> (i64, i64) {
      %fn = layout.load %c, @au_chain::@fifo_n : !llvm.ptr -> i64
      %short = arith.cmpi ult, %fn, %period : i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %live = arith.cmpi eq, %stop, %c0 : i64
      %g0 = arith.andi %short, %clean : i1
      %go = arith.andi %g0, %live : i1
      scf.condition(%go) %e, %stop : i64, i64
    } do {
    ^bb0(%e1: i64, %s1: i64):
      %ended = layout.load %c, @au_chain::@ended : !llvm.ptr -> i64
      %isend = arith.cmpi ne, %ended, %c0 : i64
      %r:2 = scf.if %isend -> (i64, i64) {
        %fl = layout.load %c, @au_chain::@flushed : !llvm.ptr -> i64
        %hasrs = llvm.icmp "ne" %rs, %z : !llvm.ptr
        %notfl = arith.cmpi eq, %fl, %c0 : i64
        %flush = arith.andi %hasrs, %notfl : i1
        %x:2 = scf.if %flush -> (i64, i64) {
          layout.store %c1, %c, @au_chain::@flushed : i64, !llvm.ptr
          %ns = arith.muli %block, %sch : i64
          %nb = arith.muli %ns, %c4 : i64
          %m = llvm.call @memset(%inb, %z8, %nb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          func.call @process(%c) : (!llvm.ptr) -> ()
          scf.yield %c0, %c0 : i64, i64
        } else {
          scf.yield %c0, %c1 : i64, i64
        }
        scf.yield %x#0, %x#1 : i64, i64
      } else {
        %g = llvm.call %pull(%ctx, %inb, %block) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> i64
        %fin = arith.cmpi eq, %g, %enodata : i64
        %bad0 = arith.cmpi slt, %g, %c0 : i64
        %tru = arith.constant true
        %nf = arith.xori %fin, %tru : i1
        %bad = arith.andi %bad0, %nf : i1
        %y:2 = scf.if %fin -> (i64, i64) {
          layout.store %c1, %c, @au_chain::@ended : i64, !llvm.ptr
          scf.yield %c0, %c0 : i64, i64
        } else {
          %q:2 = scf.if %bad -> (i64, i64) {
            scf.yield %g, %c0 : i64, i64
          } else {
            %pl = layout.load %c, @au_chain::@pulled : !llvm.ptr -> i64
            %pl1 = arith.addi %pl, %g : i64
            layout.store %pl1, %c, @au_chain::@pulled : i64, !llvm.ptr
            func.call @process(%c) : (!llvm.ptr) -> ()
            scf.yield %c0, %c0 : i64, i64
          }
          scf.yield %q#0, %q#1 : i64, i64
        }
        scf.yield %y#0, %y#1 : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    %err = arith.cmpi ne, %st#0, %c0 : i64
    cf.cond_br %err, ^ret(%st#0 : i64), ^emit
  ^emit:
    %fifo = layout.load %c, @au_chain::@fifo : !llvm.ptr -> !llvm.ptr
    %fnow = layout.load %c, @au_chain::@fifo_n : !llvm.ptr -> i64
    %dch = layout.load %c, @au_chain::@dev_ch : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %fnow, %c0 : i64
    cf.cond_br %empty, ^ret(%c0 : i64), ^write
  ^write:
    // The last period is padded with silence.
    %have = arith.minui %fnow, %period : i64
    %pad = arith.subi %period, %have : i64
    %ho = arith.muli %have, %dch : i64
    %pp = llvm.getelementptr %fifo[%ho] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ps = arith.muli %pad, %dch : i64
    %pb = arith.muli %ps, %c4 : i64
    %m = llvm.call @memset(%pp, %z8, %pb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %w = llvm.call @au_sink_write(%sink, %fifo, %period) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %left = arith.subi %fnow, %have : i64
    %po = arith.muli %period, %dch : i64
    %src = llvm.getelementptr %fifo[%po] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %ls = arith.muli %left, %dch : i64
    %lb = arith.muli %ls, %c4 : i64
    %mv = llvm.call @memmove(%fifo, %src, %lb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %left, %c, @au_chain::@fifo_n : i64, !llvm.ptr
    %wbad = arith.cmpi slt, %w, %c0 : i64
    %res = arith.select %wbad, %w, %c1 : i64
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
