// Media scheduling (spec 18.1, 18.4, 37.4, 42.1, 42.2): the system audio
// graph as a synchronous dataflow program and its deadline-scheduled
// player.
//
// Graph.  guest/media/audio.sdf describes the graph (tone 48 kHz + PCM clip
// 22050 Hz -> resample -> gain -> mix -> hpf -> limit -> stereo -> sink) in two
// modes, one
// per clip channel layout (mono = 0, stereo = 1).  `r0-gen sdf` compiles
// each mode into a straight-line firing order for one 20 ms period (Lee
// and Messerschmitt, "Static Scheduling of Synchronous Data Flow Programs
// for Digital Signal Processing", IEEE Trans. Computers 1987), the
// candidate schedule needing the least scratch, with the edge buffers laid
// out in one scratch area where edges never live at the same firing share
// bytes (lifetime analysis after Murthy and Bhattacharyya, IEEE TCAD 2001);
// build/out/gen/audio_sdf.mlir's header shows the plan.  The kernels below
// are the graph's actors: each receives the scratch address of every port,
// computed by r0-gen, so a step does no FIFO bookkeeping.  Fusion removes
// the intermediate buffers and passes of gain, mix, channel conversion and
// S16 conversion: mono runs audio_gain__audio_mix (au_mix_sum),
// audio_hpf, audio_limit and audio_upmix__audio_sink (au_stereo_s16
// straight into the sink's period buffer), stereo runs
// audio_gain__audio_mix_st (au_mix_sum), audio_hpf_st and
// audio_limit_st__audio_sink (the limiter, then au_to_s16 into the sink's
// period buffer).  The high-passes (media/iir.mlir, one per mode: 8th-order
// Butterworth at 30 Hz, block length 40, so a firing is 24 blocks of
// GEMM work) keep DC and subsonic content out of the limiter.  The limiters (media/limiter.mlir, one
// per mode: -1 dBFS ceiling, 96-frame lookahead, 50 ms release) are the
// graph's only delay: audio_graph_latency.
// The clip -> resample edge is bounded variable-rate: the resampler's
// ratio is steered by the player's drift control, so a clip firing
// produces exactly the frames the matching resample firing needs for its
// 320 outputs (au_resampler_need, cumulative over the step's three
// blocks: 146..148 while the correction stays within +-2000 ppm; more is
// an -ERANGE step error), and that resample firing consumes them all.  The
// counts pass from clip to resample firings through the graph's small
// count queue (@cnt), reset every step, so each slot of the edge empties
// as the static plan assumes.  Every
// node, the scratch area (sized for the largest mode) and the sink's S16
// period buffer are allocated by audio_graph_new; a step allocates and
// frees nothing.
// Why one period runs as one static schedule on one CPU: a period of the
// chime graph costs 163 us (minimum, 168 us mean) of one CPU, 0.8 % of
// its 20 ms, against 1.3 us (1.6 us mean) to spawn and join one task
// (test_audio_period_cost, KVM, 4 vCPUs pinned under SCHED_RR, one boot);
// the 11 firings are a chain after the mix (high-pass, limiter, sink;
// only the tone and the clip/resample branch before it are independent),
// so running them as tasks would add about 11 x 1.6 us (+11 %) of
// fork-join overhead for at most a two-way overlap of the cheap front,
// and the deadline task would wait on batch work whose CPUs it does not
// reserve.  The parallel grain inside the graph is the kernels' own
// vector code.
//   audio_graph_new(clip, tone_hz f64, tone_amp f64, clip_gain f64)
//       -> graph|null    clip: a mono or stereo 22050 Hz PCM node
//       (media/audio.mlir) whose channel count selects the mode; owned by
//       the graph on success
//   audio_graph_set_clip(graph, clip, carry) -> 0 | -EINVAL (null clip, rate not
//       22050 Hz or not 1-2 channels) | -EBUSY (a replacement is still
//       pending) | -ENOMEM.  Graph swap (spec 37.4): prepares the
//       replacement here, outside any step (the clip's resampler with all
//       its coefficients, an @audio_swap record), and publishes it with a
//       compare-and-swap; the next audio_graph_step takes it with an
//       atomic exchange at its period boundary, runs audio_sdf_transition
//       into the clip's mode (no audio.sdf edge holds tokens at a boundary,
//       so nothing in flight is reinterpreted) and swaps in the new clip
//       and resampler.  The replaced nodes go on a retired list (pushed by
//       compare-and-swap) that the next audio_graph_set_clip or
//       audio_graph_free releases.  The tone, the sink and the period
//       sequence continue across the switch.  Without carry the old clip
//       ends at the boundary, so its samples still inside the old
//       resampler's filter delay are not played, and the new clip starts
//       at its first frame.  carry != 0 declares the new clip the same
//       material in another channel layout and carries state across the
//       transition (spec 42.2): the new clip continues at the old clip's
//       position (au_pcm_seek), the new resampler takes the old one's
//       position and fractional phase with, as history, the new clip's
//       frames preceding that position (au_resampler_carry: as if it had
//       played the new clip all along), and the new mode's limiter takes
//       the old one's gain state and delay line (au_limiter_carry) and the
//       new mode's high-pass the old one's filter state (au_iir_carry), so
//       the output stays sample-continuous across the boundary.  The history
//       buffer is allocated here (taps + 148 frames).  On success the graph owns clip; one task at
//       a time may call it, also while the player runs.  O(L T) for the
//       resampler's coefficients.
//   audio_graph_step(graph) -> firings|err   one period: 960 stereo frames
//       reach the sink (and virtio-sound once the sink is open)
//   audio_graph_sink(graph) -> sink node      audio_graph_free(graph)
//   audio_graph_resampler(graph) -> the clip's current resampler
//   audio_graph_clip_frames(graph) -> clip frames consumed so far
//   audio_graph_latency(graph) -> frames of delay inside the graph (the
//       limiter's lookahead)
//
// Player.  audio_play_start_fn(render, ctx, sink, periods, runtime_ns, out)
// opens the sink's playback stream (au_sink_open, media/sink.mlir: the
// negotiated device format, the sink's queue depth of 20 ms device
// periods: 4 unless au_sink_set_depth set another), then spawns the
// player as a deadline task (sched_spawn_deadline: EDF under a
// constant-bandwidth server with runtime_ns per 20 ms period).  Each
// period the task sleeps until its absolute period time (a timer at
// start + k * 20 ms, so wake-up jitter does not accumulate), asks the
// device how many periods it has consumed (snd_play_free, which never
// blocks), and calls render(ctx) exactly that many times; render writes
// one device period into the sink and returns 1, or 0 once its source has
// ended (the player then stops early), or -errno.  The queue is thus
// refilled to its depth and the writes never block.  A late wake-up
// renders every period the device consumed meanwhile; if the device ran
// dry it has played silence (counted as an underrun by snd.mlir) and
// playback simply continues.  Underruns are attributed: at every wake-up
// the player reads the device's underrun count and every CPU's KVM steal
// time (core/clock.mlir kvm_steal_max_since against the snapshot of the
// previous wake-up); underruns that appeared in an interval in which some
// vCPU lost at least one period (20 ms) to the host are host underruns
// (audio_play_stat 7), the rest guest underruns.  A guest underrun needs
// the guest alone to delay a refill by the whole queue (80 ms or more)
// while the deadline task runs within 160 us of its timer interrupt
// (header of the boot chime below), so it marks a guest fault; a host
// underrun is what the host's starvation of the vCPUs or of QEMU's audio
// timer costs.  Without KVM steal time every underrun is a guest one.  After `periods` periods (or the end) the
// task closes the stream (drain) and records the device statistics.
// O(1) work per period besides render itself.
// Drift control (spec 42.3; audio_play_start, i.e. the graph; state
// @audio_drift in guest/layout/dsp.mlir): each period, right after the
// snd_play_free query, player_drift feeds the device's completion count
// and the time of its last completion (snd_play_stat 0 and 4) to a
// lower-envelope skew estimator (media/drift.mlir) estimating the device's actual rate
// rho against guest monotonic time, and sets the clip resampler's ratio
// (audio_graph_resampler) to
//   (48000 / 22050) rho (1 + e / (22050 x 10 s)),  rho clamped to
//   1 +- 1000 ppm and the correction to +-500 ppm,
// where e = clip frames consumed - clip frames guest time asks for (the
// latter accumulated as rendered device frames x 22050 / (48000 rho)):
// the proportional buffer-control term pulls the clip's timeline back
// onto guest time after the estimate moved.  The resampler applies a new
// ratio at its next run (a block boundary) with continuous phase.
//   audio_play_start_fn(render, ctx, sink, periods, runtime_ns, out)
//       -> 0|err   *out = player; ctx and sink must stay alive until
//       audio_play_join
//   audio_play_start(graph, periods, runtime_ns, out) -> 0|err   the graph
//       through audio_play_start_fn (render = one audio_graph_step)
//   audio_play_join(player) -> 0|err          waits for the task
//   audio_play_stat(player, k) -> periods rendered (0), maximum wake-up
//       lateness ns (1), maximum render ns (2), device-completed
//       periods (3), device underruns (4), maximum device completion
//       lateness ns (5), estimated device clock drift in ppm (6, signed:
//       actual/nominal rate - 1; 0 without drift control), underruns
//       explained by host steal (7, at most k 4); -EINVAL for another k
//   audio_play_free(player)
//
// Boot chime: the production image's sound, started by kmain.
// @chime_wav is a complete RIFF/WAVE file (4454 bytes): mono S16 at
// 22050 Hz, 2205 samples = exactly 44 cycles of 440 Hz, sample n =
// round(16384 sin(2 pi 440 n / 22050)), so the clip loops seamlessly.  The
// chime is the graph above over it: the 1 kHz tone at amplitude 0.4 plus
// the looping clip at gain 0.4 (amplitude 0.2 after 22050 -> 48000 Hz
// resampling), 100 periods = 2 s.  After 1 s the chime task swaps in a
// stereo clip (audio_graph_set_clip) holding the same note panned left
// with a constant-sum pan (left 1.25 x, right 0.75 x, so the channels'
// mean, and with it a mono downmix such as tools/wav_check.py's, is
// unchanged); the graph switches to its stereo mode at the next period
// boundary.
//   audio_chime_graph() -> graph|null      the mono chime graph
// The chime queues CHIME_DEPTH (16) periods, 320 ms, instead of the
// interactive 80 ms: nothing waits on its latency, and the device queue is
// all that covers a host stall.  Instrumented shell boots (host load
// average 46 .. 113 on 20 CPUs) found the deadline task running 10 .. 160
// us after its timer callback in every period, and the callback late by up
// to 150 ms, never more than the KVM steal time of its vCPU over the same
// interval (the host had not run the vCPU), while QEMU's own audio timer,
// starved as well, then consumed 3 or 4 queued periods within one 20 ms
// interval even when the player woke within 2 ms; an 80 ms queue ran dry
// in 4 of 6 such boots (underruns 2 .. 16), the guest's scheduling never
// being the late part.
//   media_boot()  when virtio-sound is bound, spawns a detached batch task
//       (sched_detach) that plays the chime through the deadline player
//       (5 ms budget per 20 ms period, CHIME_DEPTH periods queued),
//       installs the panned clip after 1 s, joins the
//       player, prints
//         audio: boot chime played P periods, device completed D,
//         guest underruns U, host underruns H, wake lateness max us W,
//         step max us S, completion lateness max us L, drift ppm R, graph
//         latency frames G
//       (one line; audio_play_stat 0, 3, 4 - 7, 7, 1, 2, 5, 6 and
//       audio_graph_latency; R is 0: the 2 s chime ends before the drift
//       estimator's 5 s minimum span), or "audio: boot chime failed, error -E", and frees
//       the player and the graph.
//
// Graph instance: @audio_graph (guest/layout/audio.mlir); swap records:
// @audio_swap (guest/layout/mediasched.mlir).  Player: @audio_player; its @stat words are
// audio_play_stat's values.
module {
  llvm.mlir.global internal constant @chime_wav("\52\49\46\46\5E\11\00\00\57\41\56\45\66\6D\74\20\10\00\00\00\01\00\01\00\22\56\00\00\44\AC\00\00\02\00\10\00\64\61\74\61\3A\11\00\00\00\00\01\08\E1\0F\82\17\C5\1E\8B\25\BB\2B\3B\31\F5\35\D7\39\D0\3C\D4\3E\DC\3F\E3\3F\EA\3E\F4\3C\08\3A\34\36\85\31\10\2C\EA\25\2B\1F\EF\17\52\10\75\08\75\00\73\F8\90\F0\EA\E8\A2\E1\D3\DA\9A\D4\10\CF\4A\CA\5C\C6\55\C3\43\C1\2C\C0\16\C0\01\C1\E9\C2\C7\C5\8E\C9\31\CE\9C\D3\B9\D9\6F\E0\A5\E7\3D\EF\18\F7\17\FF\19\07\FF\0E\A9\16\F7\1D\CD\24\10\2B\A5\30\76\35\71\39\85\3C\A6\3E\CB\3F\F0\3F\13\3F\39\3D\69\3A\AF\36\18\32\B8\2C\A5\26\F6\1F\C7\18\34\11\5C\09\5E\01\5B\F9\73\F1\C5\E9\70\E2\92\DB\47\D5\A7\CF\CA\CA\C3\C6\A1\C3\72\C1\3F\C0\0C\C0\DA\C0\A5\C2\67\C5\15\C9\A0\CD\F5\D2\FE\D8\A5\DF\CE\E6\5C\EE\31\F6\2D\FE\31\06\1C\0E\CE\15\28\1D\0D\24\62\2A\0C\30\F5\34\09\39\38\3C\75\3E\B7\3F\F8\3F\39\3F\7C\3D\C7\3A\26\37\A8\32\5E\2D\5E\27\BF\20\9D\19\14\12\42\0A\47\02\43\FA\56\F2\A0\EA\40\E3\53\DC\F6\D5\42\D0\4D\CB\2C\C7\F0\C3\A5\C1\55\C0\05\C0\B5\C0\64\C2\0B\C5\9F\C8\11\CD\50\D2\46\D8\DD\DE\F8\E5\7C\ED\4A\F5\44\FD\48\05\38\0D\F2\14\58\1C\4C\23\B2\29\70\2F\70\34\9E\38\E7\3B\40\3E\9F\3F\FE\3F\5C\3F\BB\3D\22\3B\9B\37\35\33\02\2E\15\28\87\21\72\1A\F4\12\29\0B\31\03\2C\FB\3B\F3\7D\EB\11\E4\16\DD\A7\D6\DE\D0\D3\CB\99\C7\42\C4\DB\C1\6E\C0\01\C0\94\C0\27\C2\B2\C4\2B\C8\85\CC\AE\D1\90\D7\16\DE\23\E5\9D\EC\65\F4\5B\FC\60\04\53\0C\15\14\86\1B\88\22\00\29\D2\2E\E9\33\2F\38\93\3B\08\3E\84\3F\00\40\7B\3F\F7\3D\7A\3B\0E\38\C0\33\A3\2E\CA\28\4D\22\46\1B\D2\13\0E\0C\1A\04\15\FC\20\F4\5A\EC\E4\E4\DA\DD\5A\D7\7D\D1\5B\CC\09\C8\98\C4\15\C2\8B\C0\00\C0\77\C0\EC\C1\5C\C4\BB\C7\FC\CB\0E\D1\DD\D6\51\DD\50\E4\BF\EB\7F\F3\72\FB\77\03\6D\0B\36\13\B2\1A\C3\21\4B\28\32\2E\5F\33\BE\37\3D\3B\CD\3D\65\3F\FF\3F\97\3F\30\3E\CE\3B\7D\38\48\34\41\2F\7D\29\11\23\19\1C\AF\14\F3\0C\03\05\FE\FC\05\F5\39\ED\B8\E5\A1\DE\10\D8\1F\D2\E7\CC\7C\C8\F0\C4\52\C2\AB\C0\03\C0\5C\C0\B5\C1\08\C4\4D\C7\75\CB\70\D0\2B\D6\8D\DC\7F\E3\E2\EA\9B\F2\89\FA\8D\02\88\0A\57\12\DD\19\FB\20\95\27\8F\2D\D3\32\4A\37\E3\3A\8F\3D\44\3F\FA\3F\B0\3F\65\3E\20\3C\E9\38\CD\34\DD\2F\2D\2A\D3\23\EA\1C\8C\15\D7\0D\EB\05\E7\FD\EC\F5\19\EE\8E\E6\69\DF\C7\D8\C3\D2\75\CD\F1\C8\4B\C5\91\C2\CE\C0\09\C0\45\C0\81\C1\B8\C3\E2\C6\F1\CA\D5\CF\7B\D5\CC\DB\AE\E2\06\EA\B7\F1\A1\F9\A4\01\A1\09\77\11\07\19\32\20\DC\26\EA\2C\44\32\D3\36\86\3A\4D\3D\1F\3F\F2\3F\C5\3F\98\3E\6E\3C\52\39\50\35\77\30\DC\2A\94\24\B9\1D\67\16\BB\0E\D3\06\D1\FE\D2\F6\F9\EE\64\E7\33\E0\81\D9\69\D3\05\CE\6A\C9\AA\C5\D4\C2\F5\C0\13\C0\31\C0\51\C1\6C\C3\7A\C6\70\CA\3D\CF\CE\D4\0C\DB\E0\E1\2C\E9\D4\F0\B9\F8\BB\00\BA\08\96\10\30\18\68\1F\22\26\43\2C\B2\31\59\36\26\3A\09\3D\F7\3E\E7\3F\D7\3F\C7\3E\BA\3C\B9\39\D0\35\0E\31\88\2B\53\25\87\1E\41\17\9E\0F\BB\07\BA\FF\BA\F7\DB\EF\3D\E8\FE\E0\3C\DA\12\D4\98\CE\E5\C9\0B\C6\1B\C3\1F\C1\1F\C0\21\C0\23\C1\22\C3\15\C6\F2\C9\A7\CE\23\D4\4F\DA\12\E1\52\E8\F1\EF\D1\F7\D1\FF\D2\07\B4\0F\57\17\9C\1E\66\25\99\2B\1D\31\DC\35\C3\39\C1\3C\CB\3E\D9\3F\E6\3F\F2\3E\02\3D\1C\3A\4D\36\A3\31\32\2C\0F\26\54\1F\1A\18\80\10\A3\08\A3\00\A1\F8\BD\F0\16\E9\CB\E1\F9\DA\BD\D4\2E\CF\63\CA\70\C6\64\C3\4C\C1\30\C0\14\C0\F9\C0\DB\C2\B4\C5\76\C9\14\CE\7A\D3\93\D9\47\E0\7A\E7\10\EF\EA\F6\E8\FE\EB\06\D2\0E\7D\16\CE\1D\A7\24\ED\2A\86\30\5D\35\5D\39\76\3C\9C\3E\C7\3F\F2\3F\1B\3F\47\3D\7C\3A\C7\36\35\32\DA\2C\CA\26\1E\20\F2\18\61\11\8A\09\8D\01\89\F9\A0\F1\F0\E9\9A\E2\B9\DB\6A\D5\C6\CF\E4\CA\D7\C6\B1\C3\7C\C1\43\C0\0A\C0\D2\C0\98\C2\55\C5\FD\C8\83\CD\D3\D2\DA\D8\7D\DF\A3\E6\2F\EE\03\F6\FF\FD\02\06\EE\0D\A2\15\FF\1C\E7\23\3F\2A\ED\2F\DB\34\F4\38\28\3C\6A\3E\B2\3F\FA\3F\40\3F\89\3D\DA\3A\3E\37\C5\32\7F\2D\83\27\E7\20\C8\19\41\12\70\0A\76\02\72\FA\84\F2\CC\EA\6A\E3\7A\DC\19\D6\61\D0\68\CB\42\C7\00\C4\B0\C1\5A\C0\03\C0\AE\C0\58\C2\F9\C4\87\C8\F5\CC\2F\D2\22\D8\B5\DE\CD\E5\4F\ED\1C\F5\15\FD\1A\05\0A\0D\C6\14\2E\1C\25\23\8E\29\51\2F\56\34\88\38\D7\3B\35\3E\9A\3F\FE\3F\62\3F\C7\3D\34\3B\B2\37\51\33\22\2E\39\28\AF\21\9D\1A\20\13\57\0B\5F\03\5B\FB\68\F3\A9\EB\3B\E4\3D\DD\CB\D6\FE\D0\EE\CB\AF\C7\53\C4\E7\C1\74\C0\00\C0\8E\C0\1B\C2\A0\C4\14\C8\69\CC\8D\D1\6C\D7\EE\DD\F9\E4\71\EC\37\F4\2C\FC\31\04\25\0C\E8\13\5B\1B\61\22\DC\28\B3\2E\CE\33\19\38\82\3B\FD\3D\7E\3F\00\40\81\3F\02\3E\8B\3B\24\38\DB\33\C3\2E\EE\28\74\22\71\1B\FE\13\3C\0C\48\04\43\FC\4E\F4\87\EC\0E\E5\02\DE\7E\D7\9E\D1\77\CC\20\C8\A9\C4\21\C2\91\C0\01\C0\71\C0\E1\C1\4B\C4\A4\C7\E0\CB\EE\D0\B9\D6\2A\DD\26\E4\93\EB\52\F3\43\FB\48\03\40\0B\0A\13\88\1A\9B\21\27\28\12\2E\43\33\A7\37\2B\3B\C1\3D\5F\3F\FE\3F\9C\3F\3B\3E\DF\3B\93\38\63\34\61\2F\A0\29\38\23\43\1C\DC\14\21\0D\31\05\2D\FD\33\F5\66\ED\E3\E5\C9\DE\34\D8\40\D2\03\CD\93\C8\02\C5\5E\C2\B2\C0\04\C0\57\C0\AB\C1\F8\C3\37\C7\5A\CB\51\D0\08\D6\67\DC\55\E3\B6\EA\6D\F2\5B\FA\5F\02\59\0A\2B\12\B3\19\D3\20\70\27\6F\2D\B6\32\32\37\D0\3A\82\3D\3D\3F\F9\3F\B4\3F\70\3E\30\3C\FE\38\E8\34\FC\2F\50\2A\FA\23\13\1D\B8\15\05\0E\1A\06\16\FE\1A\F6\46\EE\B8\E6\91\DF\EC\D8\E4\D2\91\CD\09\C9\5E\C5\9F\C2\D6\C0\0B\C0\41\C0\77\C1\A9\C3\CD\C6\D7\CA\B7\CF\58\D5\A6\DB\85\E2\DB\E9\89\F1\72\F9\75\01\73\09\4A\11\DC\18\0A\20\B7\26\C9\2C\27\32\BB\36\73\3A\40\3D\17\3F\F1\3F\C9\3F\A1\3E\7E\3C\67\39\6A\35\96\30\FE\2A\BA\24\E3\1D\93\16\E8\0E\02\07\FF\FE\01\F7\26\EF\90\E7\5B\E0\A6\D9\8B\D3\22\CE\82\C9\BD\C5\E2\C2\FD\C0\15\C0\2E\C0\47\C1\5D\C3\66\C6\56\CA\1F\CF\AB\D4\E6\DA\B6\E1\00\E9\A6\F0\8A\F8\8C\00\8C\08\69\10\04\18\3F\1F\FC\25\21\2C\94\31\40\36\12\3A\FB\3C\EE\3E\E5\3F\DA\3F\D0\3E\C8\3C\CD\39\E9\35\2C\31\AA\2B\78\25\B0\1E\6D\17\CB\0F\EA\07\E9\FF\E8\F7\08\F0\68\E8\27\E1\62\DA\34\D4\B6\CE\FE\C9\1F\C6\29\C3\27\C1\22\C0\1E\C0\1A\C1\14\C3\02\C6\D9\C9\89\CE\01\D4\29\DA\EA\E0\27\E8\C4\EF\A3\F7\A3\FF\A4\07\87\0F\2B\17\73\1E\40\25\77\2B\FF\30\C3\35\AF\39\B2\3C\C2\3E\D6\3F\E9\3F\FB\3E\10\3D\2F\3A\65\36\C0\31\54\2C\35\26\7C\1F\45\18\AD\10\D1\08\D2\00\D0\F8\EA\F0\42\E9\F4\E1\20\DB\DF\D4\4C\CF\7D\CA\84\C6\73\C3\55\C1\33\C0\12\C0\F1\C0\CE\C2\A0\C5\5E\C9\F6\CD\58\D3\6E\D9\1E\E0\4F\E7\E3\EE\BB\F6\B9\FE\BC\06\A4\0E\51\16\A5\1D\81\24\CA\2A\68\30\43\35\48\39\67\3C\93\3E\C3\3F\F3\3F\23\3F\54\3D\8F\3A\DF\36\52\32\FB\2C\EF\26\47\20\1D\19\8E\11\B8\09\BB\01\B8\F9\CE\F1\1C\EA\C3\E2\DF\DB\8D\D5\E5\CF\FE\CA\ED\C6\C0\C3\86\C1\47\C0\08\C0\CB\C0\8B\C2\42\C5\E5\C8\66\CD\B2\D2\B5\D8\55\DF\78\E6\02\EE\D5\F5\D0\FD\D4\05\C1\0D\76\15\D5\1C\C0\23\1C\2A\CE\2F\C0\34\DE\38\18\3C\60\3E\AD\3F\FB\3F\47\3F\95\3D\EC\3A\56\37\E1\32\A0\2D\A7\27\0F\21\F3\19\6E\12\9F\0A\A5\02\A0\FA\B2\F2\F8\EA\93\E3\A1\DC\3D\D6\80\D0\82\CB\58\C7\11\C4\BB\C1\5F\C0\03\C0\A8\C0\4B\C2\E7\C4\70\C8\D9\CC\0F\D2\FD\D7\8D\DE\A3\E5\23\ED\EE\F4\E7\FC\EB\04\DC\0C\99\14\04\1C\FE\22\6B\29\32\2F\3B\34\72\38\C6\3B\2A\3E\94\3F\FF\3F\69\3F\D3\3D\45\3B\C9\37\6D\33\42\2E\5D\28\D6\21\C7\1A\4D\13\84\0B\8E\03\89\FB\96\F3\D5\EB\65\E4\64\DD\EE\D6\1E\D1\09\CC\C6\C7\64\C4\F2\C1\79\C0\00\C0\88\C0\0F\C2\8F\C4\FE\C7\4E\CC\6D\D1\48\D7\C7\DD\CF\E4\44\EC\09\F4\FE\FB\02\04\F7\0B\BC\13\31\1B\39\22\B8\28\93\2E\B2\33\02\38\71\3B\F1\3D\78\3F\00\40\87\3F\0E\3E\9C\3B\3A\38\F7\33\E2\2E\12\29\9C\22\9B\1B\2B\14\6A\0C\77\04\72\FC\7C\F4\B3\EC\39\E5\2A\DE\A3\D7\BE\D1\93\CC\37\C8\BB\C4\2D\C2\97\C0\01\C0\6C\C0\D6\C1\3A\C4\8E\C7\C5\CB\CE\D0\95\D6\02\DD\FC\E3\67\EB\24\F3\15\FB\19\03\12\0B\DD\12\5D\1A\73\21\03\28\F1\2D\27\33\90\37\19\3B\B5\3D\58\3F\FD\3F\A1\3F\45\3E\EF\3B\A8\38\7E\34\80\2F\C3\29\5F\23\6D\1C\08\15\4E\0D\60\05\5B\FD\61\F5\92\ED\0D\E6\F1\DE\59\D8\60\D2\1F\CD\AA\C8\14\C5\6B\C2\B9\C0\05\C0\53\C0\A0\C1\E8\C3\22\C7\40\CB\32\D0\E4\D5\40\DC\2B\E3\8A\EA\3F\F2\2C\FA\30\02\2B\0A\FE\11\88\19\AB\20\4B\27\4E\2D\9A\32\1B\37\BE\3A\75\3D\35\3F\F8\3F\B9\3F\7A\3E\40\3C\13\39\02\35\1B\30\73\2A\21\24\3D\1D\E4\15\32\0E\48\06\45\FE\48\F6\72\EE\E3\E6\B9\DF\11\D9\05\D3\AE\CD\21\C9\71\C5\AC\C2\DD\C0\0D\C0\3D\C0\6D\C1\99\C3\B8\C6\BD\CA\98\CF\36\D5\7F\DB\5B\E2\AF\E9\5C\F1\44\F9\47\01\45\09\1D\11\B1\18\E2\1F\92\26\A8\2C\0A\32\A2\36\60\3A\32\3D\0F\3F\EE\3F\CD\3F\AB\3E\8D\3C\7C\39\83\35\B4\30\21\2B\E0\24\0C\1E\BE\16\16\0F\30\07\2E\FF\2F\F7\53\EF\BB\E7\84\E0\CB\D9\AC\D3\40\CE\9B\C9\D1\C5\F0\C2\05\C1\17\C0\2A\C0\3E\C1\4E\C3\51\C6\3D\CA\01\CF\89\D4\C0\DA\8D\E1\D5\E8\79\F0\5C\F8\5D\00\5D\08\3C\10\D9\17\16\1F\D7\25\FF\2B\77\31\27\36\FE\39\EC\3C\E6\3E\E2\3F\DE\3F\D9\3E\D7\3C\E1\39\02\36\4A\31\CC\2B\9E\25\D9\1E\98\17\F8\0F\18\08\17\00\16\F8\35\F0\93\E8\50\E1\88\DA\56\D4\D4\CE\17\CA\33\C6\38\C3\30\C1\26\C0\1B\C0\12\C1\05\C3\EE\C5\C0\C9\6C\CE\DF\D3\04\DA\C1\E0\FC\E7\97\EF\74\F7\74\FF\76\07\5A\0F\00\17\4A\1E\1A\25\55\2B\E1\30\AA\35\9A\39\A3\3C\B9\3E\D2\3F\EB\3F\03\3F\1E\3D\43\3A\7E\36\DE\31\75\2C\5A\26\A5\1F\70\18\DA\10\FF\08\01\01\FE\F8\18\F1\6D\E9\1D\E2\46\DB\02\D5\6A\CF\96\CA\99\C6\82\C3\5F\C1\37\C0\0F\C0\E9\C0\C0\C2\8D\C5\45\C9\D9\CD\37\D3\49\D9\F6\DF\24\E7\B6\EE\8D\F6\8B\FE\8E\06\77\0E\25\16\7B\1D\5A\24\A8\2A\49\30\29\35\33\39\57\3C\89\3E\BF\3F\F5\3F\2A\3F\61\3D\A2\3A\F7\36\6F\32\1C\2D\14\27\6F\20\48\19\BA\11\E6\09\EA\01\E6\F9\FB\F1\48\EA\ED\E2\06\DC\B0\D5\04\D0\18\CB\02\C7\D0\C3\90\C1\4C\C0\07\C0\C3\C0\7E\C2\30\C5\CE\C8\4A\CD\91\D2\90\D8\2D\DF\4D\E6\D5\ED\A7\F5\A1\FD\A5\05\93\0D\4A\15\AB\1C\99\23\F8\29\AF\2F\A6\34\C9\38\08\3C\55\3E\A9\3F\FC\3F\4E\3F\A2\3D\FE\3A\6D\37\FD\32\C0\2D\CC\27\37\21\1D\1A\9A\12\CD\0A\D3\02\CF\FA\DF\F2\24\EB\BD\E3\C8\DC\60\D6\9F\D0\9D\CB\6D\C7\21\C4\C5\C1\64\C0\02\C0\A1\C0\3F\C2\D5\C4\59\C8\BD\CC\EE\D1\D9\D7\65\DE\78\E5\F6\EC\C0\F4\B8\FC\BD\04\AE\0C\6D\14\DA\1B\D6\22\47\29\12\2F\20\34\5C\38\B5\3B\1F\3E\8F\3F\FF\3F\6F\3F\DF\3D\57\3B\E0\37\89\33\62\2E\82\28\FE\21\F2\1A\79\13\B2\0B\BD\03\B8\FB\C4\F3\02\EC\8F\E4\8C\DD\12\D7\3D\D1\25\CC\DC\C7\75\C4\FE\C1\7F\C0\00\C0\82\C0\03\C2\7E\C4\E7\C7\32\CC\4D\D1\24\D7\9F\DD\A5\E4\18\EC\DB\F3\CF\FB\D4\03\C9\0B\8F\13\07\1B\12\22\94\28\73\2E\97\33\EC\37\60\3B\E5\3D\72\3F\00\40\8C\3F\19\3E\AD\3B\51\38\12\34\02\2F\35\29\C3\22\C5\1B\57\14\98\0C\A5\04\A1\FC\A9\F4\E0\EC\63\E5\51\DE\C7\D7\DE\D1\AF\CC\4E\C8\CC\C4\39\C2\9E\C0\02\C0\66\C0\CB\C1\29\C4\78\C7\AA\CB\AF\D0\72\D6\DB\DC\D2\E3\3A\EB\F6\F2\E6\FA\EB\02\E4\0A\B1\12\33\1A\4B\21\DE\27\D1\2D\0B\33\79\37\07\3B\A8\3D\52\3F\FD\3F\A6\3F\50\3E\00\3C\BE\38\98\34\9F\2F\E7\29\86\23\96\1C\34\15\7C\0D\8E\05\8A\FD\90\F5\BF\ED\38\E6\19\DF\7D\D8\81\D2\3B\CD\C2\C8\26\C5\77\C2\C0\C0\06\C0\4E\C0\96\C1\D8\C3\0C\C7\25\CB\13\D0\C1\D5\19\DC\01\E3\5E\EA\12\F2\FE\F9\01\02\FD\09\D1\11\5D\19\83\20\26\27\2D\2D\7D\32\03\37\AB\3A\68\3D\2E\3F\F6\3F\BD\3F\84\3E\4F\3C\29\39\1C\35\3A\30\96\2A\47\24\66\1D\10\16\60\0E\77\06\73\FE\76\F6\9F\EE\0E\E7\E2\DF\36\D9\26\D3\CB\CD\39\C9\84\C5\B9\C2\E5\C0\0E\C0\39\C0\64\C1\8A\C3\A3\C6\A3\CA\7A\CF\13\D5\59\DB\32\E2\83\E9\2E\F1\15\F9\18\01\16\09\F0\10\86\18\B9\1F\6D\26\86\2C\EC\31\8A\36\4C\3A\25\3D\07\3F\EC\3F\D0\3F\B4\3E\9C\3C\90\39\9D\35\D2\30\43\2B\07\25\35\1E\EA\16\43\0F\5F\07\5D\FF\5D\F7\80\EF\E6\E7\AC\E0\F1\D9\CE\D3\5D\CE\B3\C9\E4\C5\FE\C2\0E\C1\1A\C0\27\C0\35\C1\3F\C3\3D\C6\24\CA\E3\CE\67\D4\9A\DA\64\E1\A9\E8\4C\F0\2E\F8\2F\00\2F\08\0F\10\AE\17\EE\1E\B1\25\DD\2B\59\31\0E\36\EB\39\DE\3C\DD\3E\DF\3F\E1\3F\E1\3E\E5\3C\F5\39\1B\36\68\31\EE\2B\C4\25\02\1F\C3\17\25\10\46\08\46\00\45\F8\62\F0\BF\E8\79\E1\AD\DA\78\D4\F2\CE\30\CA\47\C6\46\C3\39\C1\29\C0\19\C0\09\C1\F7\C2\DA\C5\A7\C9\4E\CE\BD\D3\DE\D9\98\E0\D0\E7\6A\EF\46\F7\45\FF\47\07\2C\0F\D4\16\20\1E\F4\24\32\2B\C3\30\90\35\86\39\94\3C\AF\3E\CF\3F\ED\3F\0B\3F\2C\3D\56\3A\96\36\FB\31\97\2C\7F\26\CD\1F\9C\18\07\11\2E\09\2F\01\2D\F9\45\F1\99\E9\47\E2\6C\DB\24\D5\89\CF\B0\CA\AE\C6\92\C3\68\C1\3B\C0\0E\C0\E1\C0\B3\C2\7A\C5\2D\C9\BC\CD\16\D3\24\D9\CE\DF\F9\E6\89\EE\5F\F6\5C\FE\5F\06\49\0E\FA\15\52\1D\34\24\85\2A\2B\30\0F\35\1E\39\48\3C\7F\3E\BB\3F\F7\3F\32\3F\6F\3D\B5\3A\0F\37\8B\32\3D\2D\39\27\97\20\72\19\E7\11\14\0A\19\02\15\FA\29\F2\74\EA\16\E3\2D\DC\D3\D5\23\D0\33\CB\17\C7\E0\C3\9B\C1\50\C0\06\C0\BC\C0\71\C2\1D\C5\B6\C8\2D\CD\71\D2\6B\D8\05\DF\23\E6\A9\ED\78\F5\73\FD\77\05\65\0D\1E\15\81\1C\73\23\D5\29\90\2F\8B\34\B3\38\F8\3B\4B\3E\A4\3F\FD\3F\55\3F\AE\3D\10\3B\84\37\19\33\E1\2D\F0\27\5F\21\48\1A\C7\12\FB\0A\02\03\FD\FA\0D\F3\51\EB\E7\E3\EF\DC\83\D6\BF\D0\B8\CB\83\C7\32\C4\D0\C1\69\C0\01\C0\9B\C0\33\C2\C3\C4\42\C8\A1\CC\CE\D1\B5\D7\3D\DE\4E\E5\CA\EC\93\F4\89\FC\8E\04\81\0C\41\14\B0\1B\AF\22\23\29\F2\2E\04\34\45\38\A4\3B\14\3E\89\3F\00\40\75\3F\EB\3D\68\3B\F7\37\A5\33\83\2E\A6\28\26\22\1C\1B\A6\13\E0\0B\EB\03\E6\FB\F2\F3\2E\EC\BA\E4\B3\DD\36\D7\5D\D1\40\CC\F2\C7\86\C4\09\C2\85\C0\00\C0\7C\C0\F8\C1\6D\C4\D1\C7\17\CC\2E\D1\00\D7\78\DD\7A\E4\EB\EB\AD\F3\A0\FB\A5\03\9B\0B\63\13\DD\1A\EA\21\70\28\52\2E\7B\33\D5\37\4E\3B\D9\3D\6C\3F\FF\3F\92\3F\25\3E\BE\3B\67\38\2D\34\22\2F\59\29\EA\22\EF\1B\83\14\C5\0C\D4\04\CF\FC\D7\F4\0C\ED\8E\E5\79\DE\EB\D7\FE\D1\CB\CC\65\C8\DE\C4\45\C2\A4\C0\02\C0\61\C0\C0\C1\19\C4\62\C7\90\CB\90\D0\4E\D6\B4\DC\A8\E3\0E\EB\C8\F2\B8\FA\BC\02\B6\0A\84\12\08\1A\23\21\BA\27\B0\2D\EF\32\61\37\F5\3A\9C\3D\4B\3F\FB\3F\AB\3F\5B\3E\10\3C\D4\38\B3\34\BE\2F\0A\2A\AD\23\C0\1C\60\15\AA\0D\BD\05\B9\FD\BE\F5\EC\ED\63\E6\41\DF\A2\D8\A2\D2\58\CD\DA\C8\39\C5\84\C2\C7\C0\08\C0\49\C0\8B\C1\C8\C3\F7\C6\0B\CB\F4\CF\9E\D5\F3\DB\D8\E2\32\EA\E4\F1\CF\F9\D3\01\CF\09\A4\11\32\19\5B\20\02\27\0B\2D\60\32\EB\36\99\3A\5B\3D\26\3F\F4\3F\C1\3F\8E\3E\5F\3C\3D\39\36\35\59\30\B9\2A\6E\24\90\1D\3B\16\8D\0E\A5\06\A2\FE\A4\F6\CC\EE\39\E7\0A\E0\5B\D9\48\D3\E8\CD\51\C9\97\C5\C7\C2\ED\C0\10\C0\35\C0\5A\C1\7B\C3\8F\C6\8A\CA\5B\CF\F0\D4\33\DB\09\E2\57\E9\01\F1\E7\F8\E9\00\E8\08\C3\10\5B\18\91\1F\47\26\64\2C\CF\31\72\36\39\3A\17\3D\FF\3E\EA\3F\D4\3F\BD\3E\AB\3C\A4\39\B6\35\F0\30\66\2B\2D\25\5E\1E\16\17\70\0F\8D\07\8B\FF\8B\F7\AE\EF\11\E8\D5\E0\16\DA\F0\D3\7B\CE\CC\C9\F8\C5\0C\C3\16\C1\1D\C0\24\C0\2C\C1\30\C3\29\C6\0B\CA\C5\CE\45\D4\75\DA\3B\E1\7E\E8\1F\F0\FF\F7")
  llvm.mlir.global external constant @audio_sdf_scratch_bytes() : i64
  llvm.mlir.global external constant @audio_sdf_modes() : i64
  llvm.mlir.global internal constant @msg_chime("audio: boot chime played \00")
  llvm.mlir.global internal constant @msg_chime_dev(" periods, device completed \00")
  llvm.mlir.global internal constant @msg_chime_under(", guest underruns \00")
  llvm.mlir.global internal constant @msg_chime_host(", host underruns \00")
  llvm.mlir.global internal constant @msg_chime_wake(", wake lateness max us \00")
  llvm.mlir.global internal constant @msg_chime_step(", step max us \00")
  llvm.mlir.global internal constant @msg_chime_dev_late(", completion lateness max us \00")
  llvm.mlir.global internal constant @msg_chime_drift(", drift ppm \00")
  llvm.mlir.global internal constant @msg_chime_latency(", graph latency frames \00")
  llvm.mlir.global internal constant @msg_chime_fail("audio: boot chime failed, error -\00")
  llvm.func @audio_sdf_step(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @audio_sdf_transition(!llvm.ptr, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @sched_spawn_deadline(!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @snd_play_free() -> i64
  llvm.func @kvm_steal_snap(!llvm.ptr)
  llvm.func @kvm_steal_max_since(!llvm.ptr) -> i64
  llvm.func @snd_play_stat(i64) -> i64
  llvm.func @snd_available() -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @au_pcm_from_wav(!llvm.ptr, i64, i1) -> !llvm.ptr
  llvm.func @au_sine_new(i64, f64, f64) -> !llvm.ptr
  llvm.func @au_sine_run(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_pcm_rate(!llvm.ptr) -> i64
  llvm.func @au_pcm_channels(!llvm.ptr) -> i64
  llvm.func @au_pcm_run(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_resampler_new(i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_resampler_run(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @au_resampler_need(!llvm.ptr, i64) -> i64
  llvm.func @au_resampler_set_ratio(!llvm.ptr, f64) -> i64
  llvm.func @au_limiter_new(i64, i64, f64, f64) -> !llvm.ptr
  llvm.func @au_limiter_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_limiter_latency(!llvm.ptr) -> i64
  llvm.func @au_limiter_carry(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @au_iir_new(i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_iir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_iir_carry(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @au_resampler_backlog(!llvm.ptr) -> i64
  llvm.func @au_resampler_carry(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @au_resampler_taps(!llvm.ptr) -> i64
  llvm.func @au_pcm_pos(!llvm.ptr) -> i64
  llvm.func @au_pcm_seek(!llvm.ptr, i64)
  llvm.func @au_to_s16(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @drift_new(f64) -> !llvm.ptr
  llvm.func @drift_update(!llvm.ptr, i64, i64) -> f64
  llvm.func @drift_free(!llvm.ptr)
  llvm.func @au_pcm_new(i64, i64, i64, i1) -> !llvm.ptr
  llvm.func @au_pcm_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_pcm_frames(!llvm.ptr) -> i64
  llvm.func @au_upmix(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @au_mix_sum(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32)
  llvm.func @au_stereo_s16(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_sink_pcm(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_sink_submit(!llvm.ptr, i64, i64) -> i64
  llvm.func @au_sink_new(i64, i64, i64) -> !llvm.ptr
  llvm.func @au_sink_set_format(!llvm.ptr, i64) -> i64
  llvm.func @au_sink_set_depth(!llvm.ptr, i64) -> i64
  llvm.func @au_sink_open(!llvm.ptr) -> i64
  llvm.func @au_sink_close(!llvm.ptr) -> i64

  //===-- helpers -------------------------------------------------------===//

  func.func private @freep(%p: !llvm.ptr) {
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %p, %n_z : !llvm.ptr
    scf.if %n {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  // *p = max(*p, v).
  func.func private @raise_max(%p: !llvm.ptr, %v: i64) {
    %m = llvm.load %p : !llvm.ptr -> i64
    %more = arith.cmpi sgt, %v, %m : i64
    scf.if %more {
      llvm.store %v, %p : i64, !llvm.ptr
    }
    return
  }

  //===-- kernels (audio.sdf) ---------------------------------------------===//
  // r0-gen passes every port as its static scratch address.

  func.func @audio_tone(%g: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %n = arith.constant 960 : i64
    %tone = layout.load %g, @audio_graph::@tone : !llvm.ptr -> !llvm.ptr
    llvm.call @au_sine_run(%tone, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %n : i64
  }

  // The k-th clip firing of a step (both modes): the frames the
  // resampler needs, beyond what the step's earlier firings produced, for
  // 320 (k + 1) outputs; at most the edge's declared 148.  The count is
  // queued for the matching resample firing.
  func.func @audio_clip(%g: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %nout = arith.constant 320 : i64
    %bound = arith.constant 148 : i64
    %erange = arith.constant -34 : i64
    %rs = layout.load %g, @audio_graph::@resampler : !llvm.ptr -> !llvm.ptr
    %w = layout.load %g, @audio_graph::@cnt_w : !llvm.ptr -> i64
    %done = layout.load %g, @audio_graph::@cnt_sum : !llvm.ptr -> i64
    %w1 = arith.addi %w, %c1 : i64
    %want = arith.muli %w1, %nout : i64
    %need = llvm.call @au_resampler_need(%rs, %want) : (!llvm.ptr, i64) -> i64
    %more = arith.subi %need, %done : i64
    %over = arith.cmpi sgt, %more, %bound : i64
    scf.if %over {
      func.call @keep_error(%g, %erange) : (!llvm.ptr, i64) -> ()
    }
    %n = arith.minsi %more, %bound : i64
    %slot = arith.remui %w, %c3 : i64
    layout.store %n, %g, @audio_graph::@cnt[%slot] : i64, !llvm.ptr
    layout.store %w1, %g, @audio_graph::@cnt_w : i64, !llvm.ptr
    %sum = arith.addi %done, %n : i64
    layout.store %sum, %g, @audio_graph::@cnt_sum : i64, !llvm.ptr
    %cf0 = layout.load %g, @audio_graph::@clip_frames : !llvm.ptr -> i64
    %cf1 = arith.addi %cf0, %n : i64
    layout.store %cf1, %g, @audio_graph::@clip_frames : i64, !llvm.ptr
    %clip = layout.load %g, @audio_graph::@clip : !llvm.ptr -> !llvm.ptr
    %got = llvm.call @au_pcm_run(%clip, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %got : i64
  }

  // The matching clip firing's frames in, exactly 320 out, with the
  // clip's channel count (both modes).
  func.func @audio_resample(%g: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %nout = arith.constant 320 : i64
    %erange = arith.constant -34 : i64
    %r0 = layout.load %g, @audio_graph::@cnt_r : !llvm.ptr -> i64
    %slot = arith.remui %r0, %c3 : i64
    %nin = layout.load %g, @audio_graph::@cnt[%slot] : !llvm.ptr -> i64
    %r1 = arith.addi %r0, %c1 : i64
    layout.store %r1, %g, @audio_graph::@cnt_r : i64, !llvm.ptr
    %rs = layout.load %g, @audio_graph::@resampler : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @au_resampler_run(%rs, %in, %nin, %out, %nout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %short = arith.cmpi ne, %r, %nout : i64
    %err = arith.select %short, %erange, %r : i64
    func.call @keep_error(%g, %err) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // Stereo mode: the tone to both channels.
  func.func @audio_upmix(%g: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %n = arith.constant 960 : i64
    llvm.call @au_upmix(%in, %out, %n, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return %n : i64
  }

  func.func private @clip_gain(%g: !llvm.ptr) -> f32 {
    %gp = layout.addr %g, @audio_graph::@clip_gain : !llvm.ptr
    %gain64 = llvm.load %gp : !llvm.ptr -> f64
    %gain = arith.truncf %gain64 : f64 to f32
    return %gain : f32
  }

  // The first error of a step is kept in the graph's error word.
  func.func private @keep_error(%g: !llvm.ptr, %r: i64) {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    %e0 = layout.load %g, @audio_graph::@error : !llvm.ptr -> i64
    %first = arith.cmpi eq, %e0, %c0 : i64
    %keep = arith.andi %bad, %first : i1
    scf.if %keep {
      layout.store %r, %g, @audio_graph::@error : i64, !llvm.ptr
    }
    return
  }

  // Mono gain + mix, one pass: out = tone + clip_gain clip.
  func.func @audio_gain__audio_mix(%g: !llvm.ptr, %clip: !llvm.ptr, %tone: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %n = arith.constant 960 : i64
    %gain = func.call @clip_gain(%g) : (!llvm.ptr) -> f32
    llvm.call @au_mix_sum(%out, %tone, %clip, %n, %gain) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> ()
    return %n : i64
  }

  // Mono upmix + S16 conversion + sink write: the mixed samples become the
  // stereo S16 period in one pass, written straight into the sink's period
  // buffer, then submitted.
  func.func @audio_upmix__audio_sink(%g: !llvm.ptr, %in: !llvm.ptr) -> i64 {
    %n = arith.constant 960 : i64
    %sink = layout.load %g, @audio_graph::@sink : !llvm.ptr -> !llvm.ptr
    %pcm = llvm.call @au_sink_pcm(%sink) : (!llvm.ptr) -> !llvm.ptr
    %cl = llvm.call @au_stereo_s16(%pcm, %in, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r = llvm.call @au_sink_submit(%sink, %n, %cl) : (!llvm.ptr, i64, i64) -> i64
    func.call @keep_error(%g, %r) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // Subsonic high-pass, mono and stereo.
  func.func @audio_hpf(%g: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %n = arith.constant 960 : i64
    %f = layout.load %g, @audio_graph::@hpf : !llvm.ptr -> !llvm.ptr
    llvm.call @au_iir_run(%f, %in, %out, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return %n : i64
  }
  func.func @audio_hpf_st(%g: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %frames = arith.constant 960 : i64
    %n = arith.constant 1920 : i64
    %f = layout.load %g, @audio_graph::@hpf_st : !llvm.ptr -> !llvm.ptr
    llvm.call @au_iir_run(%f, %in, %out, %frames) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return %n : i64
  }

  // Mono lookahead limiter.
  func.func @audio_limit(%g: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %n = arith.constant 960 : i64
    %lim = layout.load %g, @audio_graph::@limiter : !llvm.ptr -> !llvm.ptr
    llvm.call @au_limiter_run(%lim, %in, %out, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return %n : i64
  }

  // Stereo gain + mix, one pass: out = tone + clip_gain clip.
  func.func @audio_gain__audio_mix_st(%g: !llvm.ptr, %clip: !llvm.ptr, %tone: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %n = arith.constant 1920 : i64
    %gain = func.call @clip_gain(%g) : (!llvm.ptr) -> f32
    llvm.call @au_mix_sum(%out, %tone, %clip, %n, %gain) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> ()
    return %n : i64
  }

  // Stereo limiter (in place) + S16 conversion + sink write into the
  // sink's period buffer, then submitted.
  func.func @audio_limit_st__audio_sink(%g: !llvm.ptr, %in: !llvm.ptr) -> i64 {
    %frames = arith.constant 960 : i64
    %n = arith.constant 1920 : i64
    %lim = layout.load %g, @audio_graph::@limiter_st : !llvm.ptr -> !llvm.ptr
    llvm.call @au_limiter_run(%lim, %in, %in, %frames) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %sink = layout.load %g, @audio_graph::@sink : !llvm.ptr -> !llvm.ptr
    %pcm = llvm.call @au_sink_pcm(%sink) : (!llvm.ptr) -> !llvm.ptr
    %cl = llvm.call @au_to_s16(%in, %pcm, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r = llvm.call @au_sink_submit(%sink, %frames, %cl) : (!llvm.ptr, i64, i64) -> i64
    func.call @keep_error(%g, %r) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  //===-- graph ---------------------------------------------------------===//

  // The audio.sdf mode for a clip (channels - 1), -EINVAL for a null clip
  // or one no mode plays (rate other than 22050 Hz, more channels than
  // modes).
  func.func private @clip_mode(%clip: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %mg = llvm.mlir.addressof @audio_sdf_modes : !llvm.ptr
    %modes = llvm.load %mg : !llvm.ptr -> i64
    %einval = arith.constant -22 : i64
    %clip_rate = arith.constant 22050 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %clip, %null : !llvm.ptr
    cf.cond_br %nc, ^ret(%einval : i64), ^check
  ^check:
    %cr = llvm.call @au_pcm_rate(%clip) : (!llvm.ptr) -> i64
    %cc = llvm.call @au_pcm_channels(%clip) : (!llvm.ptr) -> i64
    %rok = arith.cmpi eq, %cr, %clip_rate : i64
    %c_lo = arith.cmpi sge, %cc, %c1 : i64
    %c_hi = arith.cmpi sle, %cc, %modes : i64
    %cok = arith.andi %c_lo, %c_hi : i1
    %fits = arith.andi %rok, %cok : i1
    %m = arith.subi %cc, %c1 : i64
    %r = arith.select %fits, %m, %einval : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // The clip resampler for a mode: 22050 -> 48000 Hz, quality 5, mode + 1
  // channels, blocks of at most 148 frames.
  func.func private @clip_resampler(%mode: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %in = arith.constant 22050 : i64
    %out = arith.constant 48000 : i64
    %block = arith.constant 148 : i64
    %quality = arith.constant 5 : i64
    %ch = arith.addi %mode, %c1 : i64
    %rs = llvm.call @au_resampler_new(%in, %out, %ch, %block, %quality) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    return %rs : !llvm.ptr
  }

  // Frees a swap record and the nodes it holds.
  func.func private @swap_free(%rec: !llvm.ptr) {
    %clip = layout.load %rec, @audio_swap::@clip : !llvm.ptr -> !llvm.ptr
    %rs = layout.load %rec, @audio_swap::@resampler : !llvm.ptr -> !llvm.ptr
    func.call @freep(%clip) : (!llvm.ptr) -> ()
    %hist = layout.load %rec, @audio_swap::@hist : !llvm.ptr -> !llvm.ptr
    func.call @freep(%rs) : (!llvm.ptr) -> ()
    func.call @freep(%hist) : (!llvm.ptr) -> ()
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    return
  }

  // Takes the retired list (every swap a step has installed) and frees it.
  func.func private @release_retired(%g: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %rp = layout.addr %g, @audio_graph::@retired : !llvm.ptr
    %list = llvm.atomicrmw xchg %rp, %null acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %end = scf.while (%p = %list) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %p, %null : !llvm.ptr
      scf.condition(%more) %p : !llvm.ptr
    } do {
    ^bb0(%p1: !llvm.ptr):
      %next = layout.load %p1, @audio_swap::@next : !llvm.ptr -> !llvm.ptr
      func.call @swap_free(%p1) : (!llvm.ptr) -> ()
      scf.yield %next : !llvm.ptr
    }
    return
  }

  func.func @audio_graph_free(%g: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %pp = layout.addr %g, @audio_graph::@pending : !llvm.ptr
    %pend = llvm.atomicrmw xchg %pp, %null acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %has = llvm.icmp "ne" %pend, %null : !llvm.ptr
    scf.if %has {
      func.call @swap_free(%pend) : (!llvm.ptr) -> ()
    }
    func.call @release_retired(%g) : (!llvm.ptr) -> ()
    %tone = layout.load %g, @audio_graph::@tone : !llvm.ptr -> !llvm.ptr
    %rs = layout.load %g, @audio_graph::@resampler : !llvm.ptr -> !llvm.ptr
    %clip = layout.load %g, @audio_graph::@clip : !llvm.ptr -> !llvm.ptr
    %sink = layout.load %g, @audio_graph::@sink : !llvm.ptr -> !llvm.ptr
    %scratch = layout.load %g, @audio_graph::@scratch : !llvm.ptr -> !llvm.ptr
    %lim = layout.load %g, @audio_graph::@limiter : !llvm.ptr -> !llvm.ptr
    %lim2 = layout.load %g, @audio_graph::@limiter_st : !llvm.ptr -> !llvm.ptr
    %hpf = layout.load %g, @audio_graph::@hpf : !llvm.ptr -> !llvm.ptr
    %hpf2 = layout.load %g, @audio_graph::@hpf_st : !llvm.ptr -> !llvm.ptr
    func.call @freep(%lim) : (!llvm.ptr) -> ()
    func.call @freep(%lim2) : (!llvm.ptr) -> ()
    func.call @freep(%hpf) : (!llvm.ptr) -> ()
    func.call @freep(%hpf2) : (!llvm.ptr) -> ()
    func.call @freep(%tone) : (!llvm.ptr) -> ()
    func.call @freep(%rs) : (!llvm.ptr) -> ()
    func.call @freep(%clip) : (!llvm.ptr) -> ()
    func.call @freep(%sink) : (!llvm.ptr) -> ()
    func.call @freep(%scratch) : (!llvm.ptr) -> ()
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    return
  }

  func.func @audio_graph_new(%clip: !llvm.ptr, %tone_hz: f64, %tone_amp: f64, %clip_gain: f64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %look = arith.constant 96 : i64
    %ceiling = arith.constant 0.89125093813374556 : f64
    %release = arith.constant 2400.0 : f64
    %gsz = layout.size @audio_graph
    %rate = arith.constant 48000 : i64
    %period = arith.constant 960 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mode = func.call @clip_mode(%clip) : (!llvm.ptr) -> i64
    %fits = arith.cmpi sge, %mode, %c0 : i64
    cf.cond_br %fits, ^make, ^ret(%null : !llvm.ptr)
  ^make:
    %g = llvm.call @alloc_zeroed(%gsz) : (i64) -> !llvm.ptr
    %ng = llvm.icmp "eq" %g, %null : !llvm.ptr
    cf.cond_br %ng, ^ret(%null : !llvm.ptr), ^nodes
  ^nodes:
    %tone = llvm.call @au_sine_new(%rate, %tone_hz, %tone_amp) : (i64, f64, f64) -> !llvm.ptr
    %rs = func.call @clip_resampler(%mode) : (i64) -> !llvm.ptr
    %sink = llvm.call @au_sink_new(%rate, %c2, %period) : (i64, i64, i64) -> !llvm.ptr
    // The fused sink kernels write S16 into the period buffer, so the
    // graph's sink is fixed to S16 (every virtio-sound device offers it;
    // au_sink_open fails with EOPNOTSUPP otherwise).
    %nsk = llvm.mlir.zero : !llvm.ptr
    %hassk = llvm.icmp "ne" %sink, %nsk : !llvm.ptr
    scf.if %hassk {
      %s16 = arith.constant 5 : i64
      %sf = llvm.call @au_sink_set_format(%sink, %s16) : (!llvm.ptr, i64) -> i64
    }
    // One scratch area serves every mode: its size is the largest plan.
    %sbg = llvm.mlir.addressof @audio_sdf_scratch_bytes : !llvm.ptr
    %sbytes = llvm.load %sbg : !llvm.ptr -> i64
    %scratch = llvm.call @alloc_zeroed(%sbytes) : (i64) -> !llvm.ptr
    layout.store %tone, %g, @audio_graph::@tone : !llvm.ptr, !llvm.ptr
    layout.store %rs, %g, @audio_graph::@resampler : !llvm.ptr, !llvm.ptr
    layout.store %sink, %g, @audio_graph::@sink : !llvm.ptr, !llvm.ptr
    layout.store %scratch, %g, @audio_graph::@scratch : !llvm.ptr, !llvm.ptr
    layout.store %mode, %g, @audio_graph::@mode : i64, !llvm.ptr
    %gp = layout.addr %g, @audio_graph::@clip_gain : !llvm.ptr
    llvm.store %clip_gain, %gp : f64, !llvm.ptr
    %n0 = llvm.icmp "eq" %tone, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %rs, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %sink, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %scratch, %null : !llvm.ptr
    %lim = llvm.call @au_limiter_new(%c1, %look, %ceiling, %release) : (i64, i64, f64, f64) -> !llvm.ptr
    %lim2 = llvm.call @au_limiter_new(%c2, %look, %ceiling, %release) : (i64, i64, f64, f64) -> !llvm.ptr
    layout.store %lim, %g, @audio_graph::@limiter : !llvm.ptr, !llvm.ptr
    layout.store %lim2, %g, @audio_graph::@limiter_st : !llvm.ptr, !llvm.ptr
    %n4 = llvm.icmp "eq" %lim, %null : !llvm.ptr
    %n5 = llvm.icmp "eq" %lim2, %null : !llvm.ptr
    // Subsonic high-passes: 8th-order Butterworth at 30 Hz, blocks of 40.
    %hp_kind = arith.constant 1 : i64
    %hp_order = arith.constant 8 : i64
    %hp_f0 = arith.constant 30.0 : f64
    %hp_ripple = arith.constant 0.0 : f64
    %hp_block = arith.constant 40 : i64
    %hpf = llvm.call @au_iir_new(%hp_kind, %hp_order, %rate, %hp_f0, %hp_ripple, %c1, %hp_block, %period) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %hpf2 = llvm.call @au_iir_new(%hp_kind, %hp_order, %rate, %hp_f0, %hp_ripple, %c2, %hp_block, %period) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    layout.store %hpf, %g, @audio_graph::@hpf : !llvm.ptr, !llvm.ptr
    layout.store %hpf2, %g, @audio_graph::@hpf_st : !llvm.ptr, !llvm.ptr
    %n6 = llvm.icmp "eq" %hpf, %null : !llvm.ptr
    %n7 = llvm.icmp "eq" %hpf2, %null : !llvm.ptr
    %a0 = arith.ori %n0, %n1 : i1
    %a1 = arith.ori %n2, %n3 : i1
    %a2 = arith.ori %n4, %n5 : i1
    %a3 = arith.ori %a0, %a1 : i1
    %a4 = arith.ori %n6, %n7 : i1
    %a5 = arith.ori %a3, %a2 : i1
    %missing = arith.ori %a5, %a4 : i1
    cf.cond_br %missing, ^undo, ^own
  ^undo:
    func.call @audio_graph_free(%g) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^own:
    layout.store %clip, %g, @audio_graph::@clip : !llvm.ptr, !llvm.ptr
    %lat = llvm.call @au_limiter_latency(%lim) : (!llvm.ptr) -> i64
    layout.store %lat, %g, @audio_graph::@latency : i64, !llvm.ptr
    cf.br ^ret(%g : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  func.func @audio_graph_set_clip(%g: !llvm.ptr, %clip: !llvm.ptr, %carry: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mode = func.call @clip_mode(%clip) : (!llvm.ptr) -> i64
    %fits = arith.cmpi sge, %mode, %c0 : i64
    cf.cond_br %fits, ^prepare, ^ret(%mode : i64)
  ^prepare:
    func.call @release_retired(%g) : (!llvm.ptr) -> ()
    %rsz = layout.size @audio_swap
    %rec = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %nrec = llvm.icmp "eq" %rec, %null : !llvm.ptr
    cf.cond_br %nrec, ^ret(%enomem : i64), ^resampler
  ^resampler:
    %rs = func.call @clip_resampler(%mode) : (i64) -> !llvm.ptr
    %nrs = llvm.icmp "eq" %rs, %null : !llvm.ptr
    cf.cond_br %nrs, ^undo(%enomem : i64), ^history
  ^history:
    %keep = arith.cmpi ne, %carry, %c0 : i64
    layout.store %carry, %rec, @audio_swap::@carry : i64, !llvm.ptr
    %hist = scf.if %keep -> (!llvm.ptr) {
      %taps = llvm.call @au_resampler_taps(%rs) : (!llvm.ptr) -> i64
      %blk = arith.constant 148 : i64
      %c1h = arith.constant 1 : i64
      %c4h = arith.constant 4 : i64
      %fr = arith.addi %taps, %blk : i64
      %ch = arith.addi %mode, %c1h : i64
      %fs = arith.muli %fr, %ch : i64
      %hb = arith.muli %fs, %c4h : i64
      %h = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
      scf.yield %h : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    layout.store %hist, %rec, @audio_swap::@hist : !llvm.ptr, !llvm.ptr
    %nh = llvm.icmp "eq" %hist, %null : !llvm.ptr
    %hfail = arith.andi %keep, %nh : i1
    cf.cond_br %hfail, ^nohist, ^publish
  ^nohist:
    llvm.call @free(%rs) : (!llvm.ptr) -> ()
    cf.br ^undo(%enomem : i64)
  ^publish:
    layout.store %clip, %rec, @audio_swap::@clip : !llvm.ptr, !llvm.ptr
    layout.store %rs, %rec, @audio_swap::@resampler : !llvm.ptr, !llvm.ptr
    layout.store %mode, %rec, @audio_swap::@mode : i64, !llvm.ptr
    %pp = layout.addr %g, @audio_graph::@pending : !llvm.ptr
    %pair = llvm.cmpxchg %pp, %null, %rec acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    cf.cond_br %ok, ^ret(%c0 : i64), ^busy
  ^busy:
    // The caller keeps its clip on failure.
    llvm.call @free(%rs) : (!llvm.ptr) -> ()
    func.call @freep(%hist) : (!llvm.ptr) -> ()
    cf.br ^undo(%ebusy : i64)
  ^undo(%e: i64):
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Installs a published swap at the period boundary: the scratch moves to
  // the new mode (audio_sdf_transition), the swap's clip and resampler
  // replace the graph's, and the record, now holding the replaced nodes,
  // goes on the retired list.  0 or the transition's error.
  func.func private @install(%g: !llvm.ptr, %scratch: !llvm.ptr, %rec: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %from = layout.load %g, @audio_graph::@mode : !llvm.ptr -> i64
    %to = layout.load %rec, @audio_swap::@mode : !llvm.ptr -> i64
    %t = llvm.call @audio_sdf_transition(%scratch, %from, %to) : (!llvm.ptr, i64, i64) -> i64
    %clip = layout.load %rec, @audio_swap::@clip : !llvm.ptr -> !llvm.ptr
    %rs = layout.load %rec, @audio_swap::@resampler : !llvm.ptr -> !llvm.ptr
    %oclip = layout.load %g, @audio_graph::@clip : !llvm.ptr -> !llvm.ptr
    %ors = layout.load %g, @audio_graph::@resampler : !llvm.ptr -> !llvm.ptr
    %carry = layout.load %rec, @audio_swap::@carry : !llvm.ptr -> i64
    %c0i = arith.constant 0 : i64
    %keep = arith.cmpi ne, %carry, %c0i : i64
    scf.if %keep {
      // The new clip's frames [pos - backlog, pos) become the new
      // resampler's history; the clip then continues at pos.
      %pos = llvm.call @au_pcm_pos(%oclip) : (!llvm.ptr) -> i64
      %back = llvm.call @au_resampler_backlog(%ors) : (!llvm.ptr) -> i64
      %start = arith.subi %pos, %back : i64
      llvm.call @au_pcm_seek(%clip, %start) : (!llvm.ptr, i64) -> ()
      %hist = layout.load %rec, @audio_swap::@hist : !llvm.ptr -> !llvm.ptr
      %got = llvm.call @au_pcm_run(%clip, %hist, %back) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %rc = llvm.call @au_resampler_carry(%rs, %ors, %hist) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      func.call @keep_error(%g, %rc) : (!llvm.ptr, i64) -> ()
      %diff = arith.cmpi ne, %from, %to : i64
      scf.if %diff {
        %lm = layout.load %g, @audio_graph::@limiter : !llvm.ptr -> !llvm.ptr
        %ls = layout.load %g, @audio_graph::@limiter_st : !llvm.ptr -> !llvm.ptr
        %c0m = arith.constant 0 : i64
        %tomono = arith.cmpi eq, %to, %c0m : i64
        %dst = arith.select %tomono, %lm, %ls : !llvm.ptr
        %src = arith.select %tomono, %ls, %lm : !llvm.ptr
        %lc = llvm.call @au_limiter_carry(%dst, %src) : (!llvm.ptr, !llvm.ptr) -> i64
        func.call @keep_error(%g, %lc) : (!llvm.ptr, i64) -> ()
        %hm = layout.load %g, @audio_graph::@hpf : !llvm.ptr -> !llvm.ptr
        %hs = layout.load %g, @audio_graph::@hpf_st : !llvm.ptr -> !llvm.ptr
        %hdst = arith.select %tomono, %hm, %hs : !llvm.ptr
        %hsrc = arith.select %tomono, %hs, %hm : !llvm.ptr
        %hc = llvm.call @au_iir_carry(%hdst, %hsrc) : (!llvm.ptr, !llvm.ptr) -> i64
        func.call @keep_error(%g, %hc) : (!llvm.ptr, i64) -> ()
      }
    }
    layout.store %clip, %g, @audio_graph::@clip : !llvm.ptr, !llvm.ptr
    layout.store %rs, %g, @audio_graph::@resampler : !llvm.ptr, !llvm.ptr
    layout.store %to, %g, @audio_graph::@mode : i64, !llvm.ptr
    layout.store %oclip, %rec, @audio_swap::@clip : !llvm.ptr, !llvm.ptr
    layout.store %ors, %rec, @audio_swap::@resampler : !llvm.ptr, !llvm.ptr
    %rp = layout.addr %g, @audio_graph::@retired : !llvm.ptr
    %old0 = llvm.load %rp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %last = scf.while (%old = %old0) : (!llvm.ptr) -> !llvm.ptr {
      layout.store %old, %rec, @audio_swap::@next : !llvm.ptr, !llvm.ptr
      %pair = llvm.cmpxchg %rp, %old, %rec acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %seen = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
      %ok = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
      %again = arith.xori %ok, %true : i1
      scf.condition(%again) %seen : !llvm.ptr
    } do {
    ^bb0(%s: !llvm.ptr):
      scf.yield %s : !llvm.ptr
    }
    return %t : i64
  }

  func.func @audio_graph_sink(%g: !llvm.ptr) -> !llvm.ptr {
    %s = layout.load %g, @audio_graph::@sink : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func @audio_graph_resampler(%g: !llvm.ptr) -> !llvm.ptr {
    %r = layout.load %g, @audio_graph::@resampler : !llvm.ptr -> !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func @audio_graph_clip_frames(%g: !llvm.ptr) -> i64 {
    %n = layout.load %g, @audio_graph::@clip_frames : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @audio_graph_latency(%g: !llvm.ptr) -> i64 {
    %n = layout.load %g, @audio_graph::@latency : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @audio_graph_step(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %c0, %g, @audio_graph::@cnt_w : i64, !llvm.ptr
    layout.store %c0, %g, @audio_graph::@cnt_r : i64, !llvm.ptr
    layout.store %c0, %g, @audio_graph::@cnt_sum : i64, !llvm.ptr
    %scratch = layout.load %g, @audio_graph::@scratch : !llvm.ptr -> !llvm.ptr
    %pp = layout.addr %g, @audio_graph::@pending : !llvm.ptr
    %rec = llvm.atomicrmw xchg %pp, %null acq_rel {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %has = llvm.icmp "ne" %rec, %null : !llvm.ptr
    %t = scf.if %has -> (i64) {
      %r = func.call @install(%g, %scratch, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    %mode = layout.load %g, @audio_graph::@mode : !llvm.ptr -> i64
    %n = llvm.call @audio_sdf_step(%g, %scratch, %mode) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    // The first error since the last step (a firing's, or the player's
    // ratio update between steps) fails this step and is cleared.
    %e = layout.load %g, @audio_graph::@error : !llvm.ptr -> i64
    layout.store %c0, %g, @audio_graph::@error : i64, !llvm.ptr
    %tbad = arith.cmpi slt, %t, %c0 : i64
    %nbad = arith.cmpi slt, %n, %c0 : i64
    %ebad = arith.cmpi slt, %e, %c0 : i64
    %r0 = arith.select %ebad, %e, %n : i64
    %r1 = arith.select %nbad, %n, %r0 : i64
    %r = arith.select %tbad, %t, %r1 : i64
    return %r : i64
  }

  //===-- player --------------------------------------------------------===//

  func.func private @player_fire(%w: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    work.wake %w, %c0
    return
  }

  // Sleeps until the absolute time t (no sleep when it has passed);
  // 0 or -ENOSPC when this CPU's timer heap is full.
  func.func private @sleep_until(%p: !llvm.ptr, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c80 = arith.constant 80 : i64
    %enospc = arith.constant -28 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %future = arith.cmpi sgt, %t, %now : i64
    cf.cond_br %future, ^arm, ^ret(%c0 : i64)
  ^arm:
    %tm = layout.addr %p, @audio_player::@timer : !llvm.ptr
    %w = layout.addr %p, @audio_player::@wait : !llvm.ptr
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    %ok = llvm.call @timer_add(%tm, %t) : (!llvm.ptr, i64) -> i1
    cf.cond_br %ok, ^block, ^ret(%enospc : i64)
  ^block:
    %v = work.wait %w
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Calls render(ctx) up to k times; (rendered, err, ended).
  func.func private @render(%p: !llvm.ptr, %k: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fn = layout.load %p, @audio_player::@render : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %p, @audio_player::@ctx : !llvm.ptr -> !llvm.ptr
    %r:3 = scf.while (%i = %c0, %e = %c0, %end = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %i, %k : i64
      %clean = arith.cmpi eq, %e, %c0 : i64
      %live = arith.cmpi eq, %end, %c0 : i64
      %go0 = arith.andi %more, %clean : i1
      %go = arith.andi %go0, %live : i1
      scf.condition(%go) %i, %e, %end : i64, i64, i64
    } do {
    ^bb0(%i1: i64, %e1: i64, %end1: i64):
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %s = llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %c2s = arith.constant 2 : i64
      %mstep = layout.addr %p, @audio_player::@stat[%c2s] : !llvm.ptr
      func.call @raise_max(%mstep, %dt) : (!llvm.ptr, i64) -> ()
      %bad = arith.cmpi slt, %s, %c0 : i64
      %fin = arith.cmpi eq, %s, %c0 : i64
      %e2 = arith.select %bad, %s, %c0 : i64
      %end2 = arith.select %fin, %c1, %c0 : i64
      %ok = arith.cmpi sgt, %s, %c0 : i64
      %inc = arith.select %ok, %c1, %c0 : i64
      %i2 = arith.addi %i1, %inc : i64
      scf.yield %i2, %e2, %end2 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // Drift control after the period's snd_play_free query (see the
  // header); nothing without drift control (audio_play_start_fn).
  func.func private @player_drift(%p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %frames = arith.constant 960 : i64
    %one = arith.constant 1.0 : f64
    %zero = arith.constant 0.0 : f64
    %million = arith.constant 1.0e6 : f64
    %half = arith.constant 0.5 : f64
    %rho_lo = arith.constant 0.999 : f64
    %rho_hi = arith.constant 1.001 : f64
    %adj_lim = arith.constant 5.0e-4 : f64
    %nadj_lim = arith.constant -5.0e-4 : f64
    // 22050 / 48000, 48000 / 22050 and the 10 s time constant in clip frames.
    %in_out = arith.constant 0.459375 : f64
    %nominal = arith.constant 2.1768707482993195 : f64
    %tau = arith.constant 220500.0 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %ctl = layout.load %p, @audio_player::@drift : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %ctl, %null : !llvm.ptr
    cf.cond_br %none, ^ret, ^check
  ^check:
    %done0 = layout.load %ctl, @audio_drift::@done : !llvm.ptr -> i64
    %done = llvm.call @snd_play_stat(%c0) : (i64) -> i64
    %fresh = arith.cmpi sgt, %done, %done0 : i64
    cf.cond_br %fresh, ^update, ^ret
  ^update:
    %at = llvm.call @snd_play_stat(%c4) : (i64) -> i64
    layout.store %done, %ctl, @audio_drift::@done : i64, !llvm.ptr
    %dn = arith.subi %done, %done0 : i64
    %n = arith.muli %dn, %frames : i64
    %est = layout.load %ctl, @audio_drift::@est : !llvm.ptr -> !llvm.ptr
    %rho = llvm.call @drift_update(%est, %n, %at) : (!llvm.ptr, i64, i64) -> f64
    %dev = arith.subf %rho, %one : f64
    %ppmf = arith.mulf %dev, %million : f64
    %pos = arith.cmpf oge, %ppmf, %zero : f64
    %nhalf = arith.negf %half : f64
    %rnd = arith.select %pos, %half, %nhalf : f64
    %ppmr = arith.addf %ppmf, %rnd : f64
    %ppm = arith.fptosi %ppmr : f64 to i64
    layout.store %ppm, %ctl, @audio_drift::@ppm : i64, !llvm.ptr
    %r0 = arith.maximumf %rho, %rho_lo : f64
    %rc = arith.minimumf %r0, %rho_hi : f64
    %g = layout.load %p, @audio_player::@ctx : !llvm.ptr -> !llvm.ptr
    %periods = layout.load %p, @audio_player::@stat[%c0] : !llvm.ptr -> i64
    %rendered = arith.muli %periods, %frames : i64
    %clip = func.call @audio_graph_clip_frames(%g) : (!llvm.ptr) -> i64
    %started = layout.load %ctl, @audio_drift::@started : !llvm.ptr -> i64
    %first = arith.cmpi eq, %started, %c0 : i64
    %r_last = layout.load %ctl, @audio_drift::@rendered : !llvm.ptr -> i64
    %c_base = layout.load %ctl, @audio_drift::@clip : !llvm.ptr -> i64
    %exp0 = layout.load %ctl, @audio_drift::@expect : !llvm.ptr -> f64
    %base = arith.select %first, %clip, %c_base : i64
    %rprev = arith.select %first, %rendered, %r_last : i64
    layout.store %c1, %ctl, @audio_drift::@started : i64, !llvm.ptr
    layout.store %base, %ctl, @audio_drift::@clip : i64, !llvm.ptr
    layout.store %rendered, %ctl, @audio_drift::@rendered : i64, !llvm.ptr
    // Clip frames guest time asked for since the first update.
    %dr = arith.subi %rendered, %rprev : i64
    %drf = arith.sitofp %dr : i64 to f64
    %q0 = arith.mulf %drf, %in_out : f64
    %q = arith.divf %q0, %rc : f64
    %exp1 = arith.addf %exp0, %q : f64
    layout.store %exp1, %ctl, @audio_drift::@expect : f64, !llvm.ptr
    %got = arith.subi %clip, %base : i64
    %gotf = arith.sitofp %got : i64 to f64
    %err = arith.subf %gotf, %exp1 : f64
    %adj0 = arith.divf %err, %tau : f64
    %adj1 = arith.minimumf %adj0, %adj_lim : f64
    %adj = arith.maximumf %adj1, %nadj_lim : f64
    %corr = arith.addf %one, %adj : f64
    %rn = arith.mulf %nominal, %rc : f64
    %ratio = arith.mulf %rn, %corr : f64
    %rs = func.call @audio_graph_resampler(%g) : (!llvm.ptr) -> !llvm.ptr
    // Within 2000 ppm of the creation ratio set_ratio cannot refuse; a
    // refusal still fails the next step rather than going unnoticed.
    %sr = llvm.call @au_resampler_set_ratio(%rs, %ratio) : (!llvm.ptr, f64) -> i64
    %refused = arith.cmpi ne, %sr, %c0 : i64
    scf.if %refused {
      func.call @keep_error(%g, %sr) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^ret
  ^ret:
    return
  }

  // Underrun attribution (header): the underruns since the last call are
  // host underruns when some vCPU accrued at least a period of steal
  // since then; then a new steal snapshot.
  func.func private @account_underruns(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %u = llvm.call @snd_play_stat(%c1) : (i64) -> i64
    %seen = layout.load %p, @audio_player::@under : !llvm.ptr -> i64
    %du = arith.subi %u, %seen : i64
    %snap = layout.addr %p, @audio_player::@snap : !llvm.ptr
    %steal = llvm.call @kvm_steal_max_since(%snap) : (!llvm.ptr) -> i64
    %period = layout.load %p, @audio_player::@period_ns : !llvm.ptr -> i64
    %stolen = arith.cmpi sge, %steal, %period : i64
    %some = arith.cmpi sgt, %du, %c0 : i64
    %host = arith.andi %stolen, %some : i1
    scf.if %host {
      %h0 = layout.load %p, @audio_player::@host_under : !llvm.ptr -> i64
      %h1 = arith.addi %h0, %du : i64
      layout.store %h1, %p, @audio_player::@host_under : i64, !llvm.ptr
    }
    layout.store %u, %p, @audio_player::@under : i64, !llvm.ptr
    llvm.call @kvm_steal_snap(%snap) : (!llvm.ptr) -> ()
    return
  }

  func.func private @player_run(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c112 = arith.constant 112 : i64
    %c120 = arith.constant 120 : i64
    %c136 = arith.constant 136 : i64
    %c144 = arith.constant 144 : i64
    %c152 = arith.constant 152 : i64
    %total = layout.load %p, @audio_player::@periods : !llvm.ptr -> i64
    %period = layout.load %p, @audio_player::@period_ns : !llvm.ptr -> i64
    %snap0 = layout.addr %p, @audio_player::@snap : !llvm.ptr
    llvm.call @kvm_steal_snap(%snap0) : (!llvm.ptr) -> ()
    %start = llvm.call @monotonic_ns() : () -> i64
    %res:4 = scf.while (%done = %c0, %err = %c0, %next = %start, %ended = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %more = arith.cmpi slt, %done, %total : i64
      %clean = arith.cmpi eq, %err, %c0 : i64
      %live = arith.cmpi eq, %ended, %c0 : i64
      %go0 = arith.andi %more, %clean : i1
      %go = arith.andi %go0, %live : i1
      scf.condition(%go) %done, %err, %next, %ended : i64, i64, i64, i64
    } do {
    ^bb0(%d1: i64, %e1: i64, %n1: i64, %x1: i64):
      %se = func.call @sleep_until(%p, %n1) : (!llvm.ptr, i64) -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.subi %now, %n1 : i64
      %c1s = arith.constant 1 : i64
      %mlate = layout.addr %p, @audio_player::@stat[%c1s] : !llvm.ptr
      func.call @raise_max(%mlate, %late) : (!llvm.ptr, i64) -> ()
      %free = llvm.call @snd_play_free() : () -> i64
      func.call @account_underruns(%p) : (!llvm.ptr) -> ()
      func.call @player_drift(%p) : (!llvm.ptr) -> ()
      %fbad = arith.cmpi slt, %free, %c0 : i64
      %left = arith.subi %total, %d1 : i64
      %want = arith.minsi %free, %left : i64
      %k = arith.select %fbad, %c0, %want : i64
      %got:3 = func.call @render(%p, %k) : (!llvm.ptr, i64) -> (i64, i64, i64)
      %d2 = arith.addi %d1, %got#0 : i64
      layout.store %d2, %p, @audio_player::@stat[%c0] : i64, !llvm.ptr
      %e2 = arith.select %fbad, %free, %got#1 : i64
      %sbad = arith.cmpi ne, %se, %c0 : i64
      %e3 = arith.select %sbad, %se, %e2 : i64
      // Next absolute period time; after an overrun, resume from now.
      %n2 = arith.addi %n1, %period : i64
      %n3 = arith.maxsi %n2, %now : i64
      scf.yield %d2, %e3, %n3, %got#2 : i64, i64, i64, i64
    }
    // Underruns after the last wake-up, before the drain stops counting.
    func.call @account_underruns(%p) : (!llvm.ptr) -> ()
    %sink = layout.load %p, @audio_player::@sink : !llvm.ptr -> !llvm.ptr
    %ce = llvm.call @au_sink_close(%sink) : (!llvm.ptr) -> i64
    %s0 = llvm.call @snd_play_stat(%c0) : (i64) -> i64
    %s1 = llvm.call @snd_play_stat(%c1) : (i64) -> i64
    %s2 = llvm.call @snd_play_stat(%c2) : (i64) -> i64
    %c3s = arith.constant 3 : i64
    layout.store %s0, %p, @audio_player::@stat[%c3s] : i64, !llvm.ptr
    %c4s = arith.constant 4 : i64
    layout.store %s1, %p, @audio_player::@stat[%c4s] : i64, !llvm.ptr
    %c5s = arith.constant 5 : i64
    layout.store %s2, %p, @audio_player::@stat[%c5s] : i64, !llvm.ptr
    %first = arith.cmpi ne, %res#1, %c0 : i64
    %r = arith.select %first, %res#1, %ce : i64
    return %r : i64
  }

  // One graph period for the player: 1 or the step's error.
  func.func private @graph_render(%g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = func.call @audio_graph_step(%g) : (!llvm.ptr) -> i64
    %bad = arith.cmpi slt, %s, %c0 : i64
    %r = arith.select %bad, %s, %c1 : i64
    return %r : i64
  }

  // The player's drift control and its estimator (nominal 48 kHz), or
  // null.
  func.func private @drift_ctl_new() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %rate = arith.constant 48000.0 : f64
    %sz = layout.size @audio_drift
    %ctl = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nc = llvm.icmp "eq" %ctl, %null : !llvm.ptr
    cf.cond_br %nc, ^ret(%null : !llvm.ptr), ^est
  ^est:
    %d = llvm.call @drift_new(%rate) : (f64) -> !llvm.ptr
    %nd = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %nd, ^undo, ^ok
  ^undo:
    llvm.call @free(%ctl) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ok:
    layout.store %d, %ctl, @audio_drift::@est : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%ctl : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func private @drift_ctl_free(%ctl: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %ctl, %null : !llvm.ptr
    scf.if %has {
      %d = layout.load %ctl, @audio_drift::@est : !llvm.ptr -> !llvm.ptr
      llvm.call @drift_free(%d) : (!llvm.ptr) -> ()
      llvm.call @free(%ctl) : (!llvm.ptr) -> ()
    }
    return
  }

  // The graph through the generic player, with drift control.
  func.func @audio_play_start(%g: !llvm.ptr, %periods: i64, %runtime: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ctl = func.call @drift_ctl_new() : () -> !llvm.ptr
    %nctl = llvm.icmp "eq" %ctl, %null : !llvm.ptr
    cf.cond_br %nctl, ^ret(%enomem : i64), ^start
  ^start:
    %fn = work.fn_addr @graph_render
    %sink = func.call @audio_graph_sink(%g) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @player_start(%fn, %g, %sink, %ctl, %periods, %runtime, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      func.call @drift_ctl_free(%ctl) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @audio_play_start_fn(%fn: !llvm.ptr, %ctx: !llvm.ptr, %sink: !llvm.ptr, %periods: i64, %runtime: i64, %out: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @player_start(%fn, %ctx, %sink, %null, %periods, %runtime, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // The player with drift control ctl (null: none; owned on success).
  func.func private @player_start(%fn: !llvm.ptr, %ctx: !llvm.ptr, %sink: !llvm.ptr, %ctl: !llvm.ptr, %periods: i64, %runtime: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %psz = layout.size @audio_player
    %period_ns = arith.constant 20000000 : i64
    %enomem = arith.constant -12 : i64
    %p = llvm.call @alloc_zeroed(%psz) : (i64) -> !llvm.ptr
    %np_z = llvm.mlir.zero : !llvm.ptr
    %np = llvm.icmp "eq" %p, %np_z : !llvm.ptr
    cf.cond_br %np, ^ret(%enomem : i64), ^open
  ^open:
    %o = llvm.call @au_sink_open(%sink) : (!llvm.ptr) -> i64
    %ook = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %ook, ^spawn, ^fail(%o : i64)
  ^spawn:
    layout.store %fn, %p, @audio_player::@render : !llvm.ptr, !llvm.ptr
    layout.store %ctl, %p, @audio_player::@drift : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %p, @audio_player::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %sink, %p, @audio_player::@sink : !llvm.ptr, !llvm.ptr
    layout.store %periods, %p, @audio_player::@periods : i64, !llvm.ptr
    layout.store %period_ns, %p, @audio_player::@period_ns : i64, !llvm.ptr
    %tm = layout.addr %p, @audio_player::@timer : !llvm.ptr
    %w = layout.addr %p, @audio_player::@wait : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %fp = work.fn_addr @player_fire
    llvm.call @timer_init(%tm, %fp, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %rp = work.fn_addr @player_run
    %t = llvm.call @sched_spawn_deadline(%rp, %p, %runtime, %period_ns) : (!llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    layout.store %t, %p, @audio_player::@task : !llvm.ptr, !llvm.ptr
    llvm.store %p, %out : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^fail(%e: i64):
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @audio_play_join(%p: !llvm.ptr) -> i64 {
    %c24 = arith.constant 24 : i64
    %t = layout.load %p, @audio_player::@task : !llvm.ptr -> !llvm.ptr
    %r = work.join %t
    return %r : i64
  }

  func.func @audio_play_stat(%p: !llvm.ptr, %k: i64) -> i64 {
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c112 = arith.constant 112 : i64
    %einval = arith.constant -22 : i64
    %known = arith.cmpi ult, %k, %c6 : i64
    %drift = arith.cmpi eq, %k, %c6 : i64
    cf.cond_br %known, ^get, ^more
  ^get:
    %v = layout.load %p, @audio_player::@stat[%k] : !llvm.ptr -> i64
    return %v : i64
  ^more:
    %c7 = arith.constant 7 : i64
    %hostk = arith.cmpi eq, %k, %c7 : i64
    cf.cond_br %drift, ^ppm, ^host
  ^host:
    cf.cond_br %hostk, ^hval, ^bad
  ^hval:
    %h = layout.load %p, @audio_player::@host_under : !llvm.ptr -> i64
    return %h : i64
  ^ppm:
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ctl = layout.load %p, @audio_player::@drift : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %ctl, %null : !llvm.ptr
    cf.cond_br %none, ^zero, ^val
  ^zero:
    return %c0 : i64
  ^val:
    %ppm = layout.load %ctl, @audio_drift::@ppm : !llvm.ptr -> i64
    return %ppm : i64
  ^bad:
    return %einval : i64
  }

  func.func @audio_play_free(%p: !llvm.ptr) {
    %ctl = layout.load %p, @audio_player::@drift : !llvm.ptr -> !llvm.ptr
    func.call @drift_ctl_free(%ctl) : (!llvm.ptr) -> ()
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    return
  }

  //===-- boot chime ----------------------------------------------------===//

  func.func @audio_chime_graph() -> !llvm.ptr {
    %true = arith.constant true
    %len = arith.constant 4454 : i64
    %w = llvm.mlir.addressof @chime_wav : !llvm.ptr
    %clip = llvm.call @au_pcm_from_wav(%w, %len, %true) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %f = arith.constant 1000.0 : f64
    %a = arith.constant 0.4 : f64
    %g = func.call @audio_graph_new(%clip, %f, %a, %a) : (!llvm.ptr, f64, f64, f64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %clipok = llvm.icmp "ne" %clip, %null : !llvm.ptr
    %gnone = llvm.icmp "eq" %g, %null : !llvm.ptr
    // audio_graph_new owns the clip only on success.
    %orphan = arith.andi %clipok, %gnone : i1
    scf.if %orphan {
      llvm.call @free(%clip) : (!llvm.ptr) -> ()
    }
    return %g : !llvm.ptr
  }

  func.func private @chime_report(%p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %s0 = func.call @audio_play_stat(%p, %c0) : (!llvm.ptr, i64) -> i64
    %s3 = func.call @audio_play_stat(%p, %c3) : (!llvm.ptr, i64) -> i64
    %s4 = func.call @audio_play_stat(%p, %c4) : (!llvm.ptr, i64) -> i64
    %m0 = llvm.mlir.addressof @msg_chime : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%s0) : (i64) -> ()
    %m1 = llvm.mlir.addressof @msg_chime_dev : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%s3) : (i64) -> ()
    %c7 = arith.constant 7 : i64
    %s7 = func.call @audio_play_stat(%p, %c7) : (!llvm.ptr, i64) -> i64
    %guest = arith.subi %s4, %s7 : i64
    %m2 = llvm.mlir.addressof @msg_chime_under : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%guest) : (i64) -> ()
    %m2h = llvm.mlir.addressof @msg_chime_host : !llvm.ptr
    llvm.call @puts(%m2h) : (!llvm.ptr) -> ()
    llvm.call @putu64(%s7) : (i64) -> ()
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %us = arith.constant 1000 : i64
    %s1 = func.call @audio_play_stat(%p, %c1) : (!llvm.ptr, i64) -> i64
    %s2 = func.call @audio_play_stat(%p, %c2) : (!llvm.ptr, i64) -> i64
    %s5 = func.call @audio_play_stat(%p, %c5) : (!llvm.ptr, i64) -> i64
    %m3 = llvm.mlir.addressof @msg_chime_wake : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    %u1 = arith.divui %s1, %us : i64
    llvm.call @putu64(%u1) : (i64) -> ()
    %m4 = llvm.mlir.addressof @msg_chime_step : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    %u2 = arith.divui %s2, %us : i64
    llvm.call @putu64(%u2) : (i64) -> ()
    %m5 = llvm.mlir.addressof @msg_chime_dev_late : !llvm.ptr
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    %u5 = arith.divui %s5, %us : i64
    llvm.call @putu64(%u5) : (i64) -> ()
    %c6 = arith.constant 6 : i64
    %s6 = func.call @audio_play_stat(%p, %c6) : (!llvm.ptr, i64) -> i64
    %m6 = llvm.mlir.addressof @msg_chime_drift : !llvm.ptr
    llvm.call @puts(%m6) : (!llvm.ptr) -> ()
    %neg = arith.cmpi slt, %s6, %c0 : i64
    scf.if %neg {
      %minus = arith.constant 45 : i8
      llvm.call @putc(%minus) : (i8) -> ()
    }
    %n6 = arith.subi %c0, %s6 : i64
    %a6 = arith.select %neg, %n6, %s6 : i64
    llvm.call @putu64(%a6) : (i64) -> ()
    %g = layout.load %p, @audio_player::@ctx : !llvm.ptr -> !llvm.ptr
    %lat = func.call @audio_graph_latency(%g) : (!llvm.ptr) -> i64
    %m7 = llvm.mlir.addressof @msg_chime_latency : !llvm.ptr
    llvm.call @puts(%m7) : (!llvm.ptr) -> ()
    llvm.call @putu64(%lat) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // The chime note panned left: a stereo 22050 Hz looping clip of
  // @chime_wav, left 1.25 x and right 0.75 x (constant-sum pan); null
  // without memory.
  func.func private @chime_stereo() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %len = arith.constant 4454 : i64
    %rate = arith.constant 22050 : i64
    %gl = arith.constant 1.25 : f32
    %gr = arith.constant 0.75 : f32
    %null = llvm.mlir.zero : !llvm.ptr
    %w = llvm.mlir.addressof @chime_wav : !llvm.ptr
    %mono = llvm.call @au_pcm_from_wav(%w, %len, %true) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %mnone = llvm.icmp "eq" %mono, %null : !llvm.ptr
    cf.cond_br %mnone, ^ret(%null : !llvm.ptr), ^make
  ^make:
    %frames = llvm.call @au_pcm_frames(%mono) : (!llvm.ptr) -> i64
    %st = llvm.call @au_pcm_new(%frames, %c2, %rate, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %snone = llvm.icmp "eq" %st, %null : !llvm.ptr
    scf.if %snone {
    } else {
      %src = llvm.call @au_pcm_data(%mono) : (!llvm.ptr) -> !llvm.ptr
      %dst = llvm.call @au_pcm_data(%st) : (!llvm.ptr) -> !llvm.ptr
      scf.for %i = %c0 to %frames step %c1 : i64 {
        %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %x = llvm.load %sp : !llvm.ptr -> f32
        %xl = arith.mulf %x, %gl : f32
        %y = arith.mulf %x, %gr : f32
        %l = arith.muli %i, %c2 : i64
        %r = arith.addi %l, %c1 : i64
        %lp = llvm.getelementptr %dst[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %rp = llvm.getelementptr %dst[%r] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %xl, %lp : f32, !llvm.ptr
        llvm.store %y, %rp : f32, !llvm.ptr
      }
    }
    llvm.call @free(%mono) : (!llvm.ptr) -> ()
    cf.br ^ret(%st : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  // The chime task: 0 or the first error (also printed).
  func.func private @chime_main(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %periods = arith.constant 100 : i64
    %budget = arith.constant 5000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = func.call @audio_chime_graph() : () -> !llvm.ptr
    %gnone = llvm.icmp "eq" %g, %null : !llvm.ptr
    cf.cond_br %gnone, ^done(%enomem : i64), ^start
  ^start:
    // The deep queue (header).
    %depth = layout.constant @CHIME_DEPTH
    %sink = func.call @audio_graph_sink(%g) : (!llvm.ptr) -> !llvm.ptr
    %d = llvm.call @au_sink_set_depth(%sink, %depth) : (!llvm.ptr, i64) -> i64
    %dok = arith.cmpi eq, %d, %c0 : i64
    cf.cond_br %dok, ^play, ^free(%d : i64)
  ^play:
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %s = func.call @audio_play_start(%g, %periods, %budget, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %s, %c0 : i64
    cf.cond_br %sok, ^join, ^free(%s : i64)
  ^join:
    %p = llvm.load %out : !llvm.ptr -> !llvm.ptr
    // Halfway, the panned stereo clip replaces the mono one.
    %st = func.call @chime_stereo() : () -> !llvm.ptr
    %half = arith.constant 1000000000 : i64
    %slept = llvm.call @sleep_ns(%half) : (i64) -> i1
    %stnone = llvm.icmp "eq" %st, %null : !llvm.ptr
    %sw = scf.if %stnone -> (i64) {
      scf.yield %enomem : i64
    } else {
      // Same note, other layout: carry the position and filter state.
      %c1c = arith.constant 1 : i64
      %r = func.call @audio_graph_set_clip(%g, %st, %c1c) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %rbad = arith.cmpi ne, %r, %c0 : i64
      scf.if %rbad {
        llvm.call @free(%st) : (!llvm.ptr) -> ()
      }
      scf.yield %r : i64
    }
    %j = func.call @audio_play_join(%p) : (!llvm.ptr) -> i64
    %jok = arith.cmpi eq, %j, %c0 : i64
    scf.if %jok {
      func.call @chime_report(%p) : (!llvm.ptr) -> ()
    }
    func.call @audio_play_free(%p) : (!llvm.ptr) -> ()
    %first = arith.select %jok, %sw, %j : i64
    cf.br ^free(%first : i64)
  ^free(%e: i64):
    func.call @audio_graph_free(%g) : (!llvm.ptr) -> ()
    cf.br ^done(%e : i64)
  ^done(%r: i64):
    %bad = arith.cmpi ne, %r, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @msg_chime_fail : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %neg = arith.subi %c0, %r : i64
      llvm.call @putu64(%neg) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %r : i64
  }

  func.func @media_boot() {
    %avail = llvm.call @snd_available() : () -> i1
    scf.if %avail {
      %fp = work.fn_addr @chime_main
      %z = llvm.mlir.zero : !llvm.ptr
      %t = work.spawn @chime_main(%z) batch
      llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    }
    return
  }
}
