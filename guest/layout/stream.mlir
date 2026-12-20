// Audio streaming records: the device sink (media/sink.mlir), the streaming
// clip source and the single-source playback chain (media/source.mlir), and
// the RTP network source with its jitter buffer and sender clock estimator
// (media/netsrc.mlir).  Wait objects (sched/wait.mlir, 32 B) are opaque
// storage here.
module {
  // Sink: one output stream.  The period buffer follows the header:
  // period x channels samples of up to 4 bytes (the widest device format
  // the sink converts to).
  layout.struct @au_sink expect_size 64 {
    layout.field @rate : i64
    layout.field @channels : i64
    layout.field @period : i64
    layout.field @open : i64
    layout.field @clipped : i64
    layout.field @format : i64      // VIRTIO_SND_PCM_FMT_* of the period buffer
    layout.field @want : i64        // format au_sink_open must use; 0 negotiates
    layout.field @depth : i64       // device queue depth in periods (snd_play_open)
  }

  // Streaming clip source: a single-producer single-consumer ring of
  // decoded interleaved S16 frames filled by the source's I/O task.
  // @wpos / @rpos count frames ever written / read (published with
  // release stores); the ring index is the count modulo @cap.
  layout.struct @au_src expect_size 304 {
    layout.field @read : !llvm.ptr      // fn(rctx, rid, off, buf, len) -> bytes|err (obj_read)
    layout.field @rctx : !llvm.ptr
    layout.field @rid : i64
    layout.field @decode : !llvm.ptr    // fn(src, in, n, out, max, used*) -> frames|err
    layout.field @codec : i64           // AU_CODEC_* (source.mlir)
    layout.field @rate : i64
    layout.field @channels : i64
    layout.field @bits : i64            // coded bits per sample
    layout.field @unit_bytes : i64      // bytes of one decode unit
    layout.field @unit_frames : i64     // frames of one decode unit
    layout.field @data_off : i64        // object offset of the coded data
    layout.field @data_end : i64
    layout.field @off : i64             // next object offset to read
    layout.field @frames : i64          // frames in the object
    layout.field @inbuf : !llvm.ptr
    layout.field @inlen : i64
    layout.field @incap : i64
    layout.field @ring : !llvm.ptr
    layout.field @cap : i64             // ring frames
    layout.field @wpos : i64
    layout.field @rpos : i64
    layout.field @eof : i64             // producer finished (release)
    layout.field @error : i64           // first read or decode error
    layout.field @stop : i64
    layout.field @task : !llvm.ptr
    layout.field @wait : i64 count 4    // producer waits here for room
    layout.field @ready : i64 count 4   // signalled once primed
    layout.field @stat : i64 count 4    // underflow frames, underflow events, reads, wake-ups
    layout.field @codec_state : !llvm.ptr  // per-stream decoder (FLAC)
  }

  // Single-source playback chain: pull -> filters -> channel map ->
  // resampler -> FIFO of device frames -> sink, or passthrough.
  layout.struct @au_chain expect_size 216 {
    layout.field @pull : !llvm.ptr      // fn(ctx, out f32, frames) -> frames|-ENODATA
    layout.field @pass : !llvm.ptr      // fn(ctx, sink, frames) -> frames|-ENODATA|err
    layout.field @ctx : !llvm.ptr
    layout.field @sink : !llvm.ptr
    layout.field @src_rate : i64
    layout.field @src_ch : i64
    layout.field @dev_rate : i64
    layout.field @dev_ch : i64
    layout.field @block : i64           // source frames per pull
    layout.field @period : i64          // device frames per render
    layout.field @hp : !llvm.ptr
    layout.field @lp : !llvm.ptr
    layout.field @fir : !llvm.ptr
    layout.field @rs : !llvm.ptr
    layout.field @inb : !llvm.ptr       // block x src_ch f32
    layout.field @tmp : !llvm.ptr       // block x max(src_ch, dev_ch) f32
    layout.field @map : !llvm.ptr       // block x dev_ch f32
    layout.field @fifo : !llvm.ptr      // fifo_cap x dev_ch f32
    layout.field @fifo_n : i64
    layout.field @fifo_cap : i64
    layout.field @ended : i64           // the source reported its end
    layout.field @flushed : i64         // the resampler's delay was flushed
    layout.field @passthrough : i64
    layout.field @pulled : i64          // source frames pulled
    layout.field @clock : !llvm.ptr     // fn(ctx) -> sender/local rate, or null
    layout.field @nominal : f64         // dev_rate / src_rate
    layout.field @maxo : i64            // device frames one block can make
  }

  // RTP jitter buffer slot: one packet's L16 payload as native S16.
  layout.const @JB_SLOTS = 128
  layout.const @JB_SAMPLES = 736
  layout.struct @jb_slot expect_size 1504 {
    layout.field @seq : i64             // extended sequence number, -1 empty
    layout.field @ts : i64              // extended media timestamp
    layout.field @frames : i64
    layout.field @pad : i64
    layout.field @pcm : i16 count @JB_SAMPLES
  }

  // Sender clock estimator: per 500 ms arrival window the packet with the
  // least transit (arrival - timestamp / nominal rate), the last
  // @RATE_WINDOWS of them kept in a ring for a least-squares line.
  layout.const @RATE_WINDOWS = 128
  layout.struct @rtp_rate expect_size 2128 {
    layout.field @n : i64               // packets seen
    layout.field @x0 : i64              // first arrival (ns)
    layout.field @y0 : i64              // first extended timestamp
    layout.field @win : i64             // current window index
    layout.field @cx : f64              // its least-transit point (s, frames)
    layout.field @cy : f64
    layout.field @cd : f64              // and that transit (s)
    layout.field @count : i64           // completed windows kept
    layout.field @head : i64            // next ring slot
    layout.field @nominal : f64         // nominal clock rate (Hz)
    layout.field @wx : f64 count @RATE_WINDOWS
    layout.field @wy : f64 count @RATE_WINDOWS
  }

  // RTP jitter buffer (RFC 3550 / RFC 3551 L16).
  layout.struct @rtp_jb expect_size 2384 {
    layout.field @lock : i64
    layout.field @rate : i64
    layout.field @channels : i64
    layout.field @slots : !llvm.ptr     // @jb_slot[JB_SLOTS]
    layout.field @ssrc : i64
    layout.field @have : i64            // a packet was accepted
    layout.field @max_seq : i64         // highest extended sequence number
    layout.field @end_ts : i64          // highest timestamp + frames
    layout.field @rseq : i64            // next sequence number to play
    layout.field @roff : i64            // frames of it already played
    layout.field @play_ts : i64         // timestamp of the next output frame
    layout.field @playing : i64
    layout.field @conceal_run : i64     // consecutive concealed packets
    layout.field @pkt_frames : i64      // frames of the latest packet
    layout.field @block : i64           // frames of the latest read
    layout.field @transit : i64         // previous relative transit (ts units)
    layout.field @jitter : i64          // RFC 3550 J, scaled by 16
    layout.field @last_rx : i64         // monotonic ns of the latest arrival
    layout.field @stat : i64 count 10
    layout.field @est : @rtp_rate
    layout.field @begun : i64           // playback has started once
    layout.field @low : i64             // least buffered level this window
    layout.field @reads : i64           // reads in this window
    layout.field @excess : i64          // last window's low - target (frames)
  }

  // Network source: a UDP socket delivering into a jitter buffer.
  layout.struct @netsrc expect_size 48 {
    layout.field @sock : !llvm.ptr
    layout.field @jb : !llvm.ptr
    layout.field @port : i64
    layout.field @start : i64           // monotonic ns of netsrc_new
    layout.field @idle_ns : i64         // end of stream after this silence
    layout.field @first_ns : i64        // limit before the first packet
  }
}
