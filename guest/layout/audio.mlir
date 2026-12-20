// Audio graph node headers (guest/media/audio.mlir).  Each node is one heap
// allocation: the header below, then its trailing tables and buffers at
// `layout.size` of the header.
module {
  // Sine oscillator: phase and per-frame phase step in radians, amplitude.
  layout.struct @au_sine expect_size 32 {
    layout.field @phase : f64
    layout.field @step : f64
    layout.field @amp : f64
    layout.field @pad : i64
  }

  // PCM clip; f32 samples follow the header.
  layout.struct @au_pcm expect_size 64 {
    layout.field @frames : i64
    layout.field @channels : i64
    layout.field @rate : i64
    layout.field @pos : i64
    layout.field @loop : i64
    layout.field @pad : i64 count 3
  }

  // Bandlimited-interpolation resampler; the phase table ((np + 1) phases
  // x taps x lanes f32) and the history (cap frames x lanes f32,
  // interleaved) follow the header.  Positions count input frames (n) plus
  // frac / den; step_* is the current step per output, next_* the one
  // au_resampler_set_ratio installed for the next run.
  layout.struct @au_resampler expect_size 192 {
    layout.field @l : i64
    layout.field @m : i64
    layout.field @taps : i64
    layout.field @half : i64
    layout.field @channels : i64
    layout.field @lanes : i64
    layout.field @max_in : i64
    layout.field @cap : i64
    layout.field @np : i64
    layout.field @quality : i64
    layout.field @den : i64
    layout.field @step_i : i64
    layout.field @step_f : i64
    layout.field @next_i : i64
    layout.field @next_f : i64
    layout.field @n : i64
    layout.field @frac : i64
    layout.field @fill : i64
    layout.field @pscale : f64
    layout.field @ratio0 : f64
    layout.field @cutoff : f64          // kernel cutoff fc (x input Nyquist); 0 linear
    layout.field @pad : i64 count 3
  }

  // Higher-order IIR (guest/media/iir.mlir): order 1..IIR_MAX_ORDER as
  // nsec = ceil(order / 2) sections (b0 b1 b2 a1 a2; an odd order's
  // first-order section has b2 = a2 = 0) whose transposed direct form II
  // states, concatenated, are the nstate = 2 nsec values of a channel's
  // state.  The header, then areas at the byte offsets it records, each on
  // a 64-byte line: @sos (nsec x 5 f64), @state (channels x nstate f64),
  // @tmp (nstate f64) and, for the block form (@block = L > 0; 0 is the
  // serial form, whose block areas are empty), @phi (A^L, nstate x nstate
  // f64), @g ([H | E], L x (L + nstate) f32), @ot (O, nstate x L f32),
  // @x / @y / @s (the GEMM operands for max_frames, rows = channels x
  // max_frames / L: rows x L, rows x (L + nstate), rows x nstate f32) and
  // @ws (the GEMM packing workspace, ws_len f32).
  layout.const @IIR_MAX_ORDER = 8
  // au_iir_new's form rule (block -1; test_iir_bench): the block length L
  // is the divisor of max_frames nearest IIR_BLOCK_LEN; the form is then
  // planned at run time (media/iir.mlir), the first one from
  // IIR_BLOCK_MIN_ORDER the block form, the serial form below.
  layout.const @IIR_BLOCK_LEN = 40
  // Orders from which the planner's initial guess is the block form.
  layout.const @IIR_BLOCK_MIN_ORDER = 3
  // Planner: measured calls per form in a trial (each after a warm-up call
  // of its form; also the interrupted calls a trial may discard), and
  // calls after which a committed form is measured against the other
  // again.
  layout.const @IIR_PLAN_TRIALS = 4
  layout.const @IIR_PLAN_PERIOD = 1024
  layout.struct @au_iir expect_size 256 {
    layout.field @order : i64
    layout.field @nsec : i64
    layout.field @nstate : i64
    layout.field @channels : i64
    layout.field @block : i64
    layout.field @max_frames : i64
    layout.field @sos : i64
    layout.field @state : i64
    layout.field @tmp : i64
    layout.field @phi : i64
    layout.field @g : i64
    layout.field @ot : i64
    layout.field @x : i64
    layout.field @y : i64
    layout.field @s : i64
    layout.field @ws : i64
    layout.field @ws_len : i64
    layout.field @blen : i64            // L of the built block form, 0 none
    layout.field @plan : i64            // 1: the form is planned (block -1)
    layout.field @trial : i64           // trial calls left (odd: the next
                                        // is measured), 0 committed
    layout.field @discards : i64        // interrupted calls the trial may
                                        // still discard
    layout.field @cost : i64 count 8    // the trial's samples, cycles/frame
                                        // x 256: serial, then block,
                                        // IIR_PLAN_TRIALS each
    layout.field @ref : i64             // committed form's trial cost
                                        // (median)
    layout.field @ewma : i64            // its running cost (EWMA 1/8)
    layout.field @since : i64           // calls since the commit
  }

  // FIR; ntaps f32 taps (the direct-form head of a long filter), then the
  // history of ntaps - 1 frames follow; conv is the byte offset of the
  // partitioned tail's @au_conv (guest/layout/dsp.mlir), 0 without one;
  // sparse the byte offset of the sparse form's @au_sfir (dsp.mlir), 0
  // without one (then ntaps is 0: no direct form).
  layout.struct @au_fir expect_size 32 {
    layout.field @ntaps : i64
    layout.field @channels : i64
    layout.field @conv : i64
    layout.field @sparse : i64
  }

  // media/mediasched.mlir: an audio graph instance.  @mode is the
  // audio.sdf mode being stepped (channels of the clip - 1); @pending is a
  // prepared @audio_swap to install at the next period boundary and
  // @retired the list of swaps whose replaced nodes await freeing
  // (guest/layout/mediasched.mlir); @limiter / @limiter_st are the mono
  // and stereo lookahead limiters, @clip_frames the clip frames the
  // resampler consumed, @latency the frames of delay inside the graph (the
  // limiters' lookahead); @cnt is the step's queue of clip firing counts
  // (written at @cnt_w, read at @cnt_r, @cnt_sum frames so far); @hpf /
  // @hpf_st are the mono and stereo subsonic high-passes (@au_iir).
  layout.struct @audio_graph expect_size 176 {
    layout.field @tone : !llvm.ptr
    layout.field @resampler : !llvm.ptr
    layout.field @clip : !llvm.ptr
    layout.field @sink : !llvm.ptr
    layout.field @scratch : !llvm.ptr
    layout.field @limiter : !llvm.ptr
    layout.field @clip_gain : f64
    layout.field @error : i64
    layout.field @mode : i64
    layout.field @pending : !llvm.ptr
    layout.field @retired : !llvm.ptr
    layout.field @clip_frames : i64
    layout.field @latency : i64
    layout.field @limiter_st : !llvm.ptr
    layout.field @cnt : i64 count 3
    layout.field @cnt_w : i64
    layout.field @cnt_r : i64
    layout.field @cnt_sum : i64
    layout.field @hpf : !llvm.ptr
    layout.field @hpf_st : !llvm.ptr
  }

  // media/mediasched.mlir: the deadline player.  @render(@ctx) renders
  // one period into @sink.  The timer (sched/timer.mlir, 48 B) and wait
  // object (sched/wait.mlir, 32 B) are opaque storage; @stat holds
  // audio_play_stat's values 0..5; @drift is the drift control
  // (@audio_drift, guest/layout/dsp.mlir), null without one; @under the
  // device underruns accounted so far, @host_under those the host's
  // steal explains (audio_play_stat 7), @snap every CPU's KVM steal time
  // at the last accounting (core/clock.mlir kvm_steal_snap).
  layout.struct @audio_player expect_size 712 {
    layout.field @ctx : !llvm.ptr
    layout.field @periods : i64
    layout.field @period_ns : i64
    layout.field @task : !llvm.ptr
    layout.field @timer : i64 count 6
    layout.field @wait : i64 count 4
    layout.field @stat : i64 count 6
    layout.field @render : !llvm.ptr
    layout.field @sink : !llvm.ptr
    layout.field @drift : !llvm.ptr
    layout.field @under : i64
    layout.field @host_under : i64
    layout.field @snap : i64 count @MAX_CPUS
  }
}
