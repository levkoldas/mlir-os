// Recursive (IIR) filters (spec 18.2, 37.4): Butterworth and Chebyshev
// type I low-pass and high-pass filters of order 1..IIR_MAX_ORDER (the
// system graph's subsonic high-pass, media/mediasched.mlir, and the
// playback chain's --hp / --lp, media/source.mlir), evaluated as a serial
// cascade of second-order sections or block-wise in state-space form with
// the block products as GEMMs.
//
// Design.  The analog prototype's left-half-plane poles for cutoff 1 rad/s
// are p_k = -sinh(mu) sin(t_k) + i cosh(mu) cos(t_k), t_k = pi (2k + 1) /
// 2N: mu = asinh(1 / eps) / N for Chebyshev type I with passband ripple r
// dB, eps = sqrt(10^(r/10) - 1), and sinh(mu) = cosh(mu) = 1 for
// Butterworth (S. Butterworth, "On the theory of filter amplifiers",
// Wireless Engineer 7, 1930; T. W. Parks and C. S. Burrus, "Digital Filter
// Design", Wiley 1987, ch. 7).  The cutoff is prewarped, W = tan(pi f0 /
// rate), the low-pass poles scaled to W p and the high-pass ones mapped
// to W / p, and the bilinear transform z = (1 + s) / (1 - s) maps them to
// the z plane (Oppenheim and Schafer, "Discrete-Time Signal Processing",
// 3rd ed., 7.1.2); the zeros all land on z = -1 (low-pass) or z = +1
// (high-pass).  Each conjugate pair becomes one second-order section
// (1 -+ z^-1)^2 / (1 + a1 z^-1 + a2 z^-2) and an odd order's real pole one
// first-order section, each scaled to unit gain at DC (low-pass) or
// Nyquist (high-pass); an even-order Chebyshev filter's first section is
// scaled by 1 / sqrt(1 + eps^2), so its passband ripples between -r dB and
// 0 dB.  So |H|^2 = 1 / (1 + eps^2 T_N(x)^2), x = tan(w/2) / tan(w0/2)
// for the low-pass and its inverse for the high-pass (T_N the Chebyshev
// polynomial; eps = 1, T_N(x)^2 = x^2N for Butterworth).  For Chebyshev
// filters f0 is the passband edge, for Butterworth filters the -3 dB
// point.  Order 2 Butterworth is R. Bristow-Johnson's cookbook biquad with
// Q = 1/sqrt 2 (the same bilinear design).  O(order) at creation.
//
// Filter.  Section i runs in transposed direct form II (a0 = 1; y = b0 x +
// z1, z1' = b1 x - a1 y + z2, z2' = b2 x - a2 y, its y the next section's
// x); the cascade is the linear system s' = A s + b x, y = c s + d x whose
// state s is the p = 2 nsec section states (z1, z2 of section 0, then of
// section 1, ...), f64.
//
// Serial form: the cascade one section at a time over the whole call,
// coefficients and state in registers, the f32 buffer carrying a
// section's output to the next (one recursion per sample per section: its
// latency, not its arithmetic, bounds the rate).  5 nsec serially
// dependent multiply-adds per frame and channel.
//
// Block form (C. S. Burrus, "Block realization of digital filters", IEEE
// Trans. Audio Electroacoust. 20(4), 1972; the block recursion of D.
// Nehab, A. Maximo, R. S. Lima and H. Hoppe, "GPU-efficient recursive
// filtering and summed-area tables", SIGGRAPH Asia 2011).  For a block of
// L inputs x (a row) starting in state s:
//   y = x H + s O,     s_next = s A^L + x E   (row vectors)
// with H[k][t] = h[t - k] (t >= k, the impulse response h), O[i][t] the
// output at t of the zero-input response from unit state i, E[k] the state
// L - k samples after a unit impulse; all four are built at creation by
// running the cascade on impulses and unit states (O(L (L + p) + p^2 L)).
// The zero-state parts of every block of every channel are one matrix
// product: with the blocks as rows of X (rows = channels x blocks, packed
// from the interleaved input),
//   [Y | Z] = X [H | E]          (rows x L) . (L x (L + p))       GEMM 1
// the state recursion runs only from block to block,
//   s_(b+1) = s_b A^L + Z_b      (p x p per block, f64, sequential)
// and the zero-input parts are a second product,
//   Y += S O                     (rows x p) . (p x L)              GEMM 2
// with the block-start states as rows of S.  Both products are
// linalg.matmul under this module's Transform schedule
// (compiler/transforms/gemm.mlir with the autotuned compiler/transforms/
// gemm.tuned: row bands as tasks on the interactive queue, packed panels,
// register tiles of vector FMAs).  Cost per frame and channel: L + 2p
// multiply-adds in the GEMMs plus p^2 / L in the scan, against 5 nsec
// serially dependent ones of the serial form; the GEMMs vectorise across
// the block's outputs and the blocks, the serial form cannot (each output
// needs the previous one).  L + p and L multiples of the register tile
// width (8) keep the GEMMs free of scalar edge tiles (the system graph's
// 8th-order filter uses L = 40: L + p = 48, and 960-frame firings are 24
// blocks).  Frames beyond the last whole block of a call (a call of frames
// not a multiple of L) run the serial form on the same state (cold: the
// callers' calls are whole blocks).
// Accuracy: H, E, O and the GEMMs are f32, A^L and the state recursion
// f64.  Against the f64 cascade the error of an output is bounded by the
// f32 rounding of its L + p products (Higham, "Accuracy and Stability of
// Numerical Algorithms", 2nd ed., section 3.1: (L + p) u sum |terms|) plus
// the f32 coefficients' error; guest/test/media/iir_test.mlir bounds it by
// 1e-5 of the signal's peak for an 8th-order 30 Hz high-pass.
//
// Form rule (block -1): the block length L is the divisor of max_frames
// nearest IIR_BLOCK_LEN = 40 within 20 .. 60 (the smaller of two as near;
// 40 when there is none), so the callers' full calls are whole blocks
// (960 frames: 40, 882: 42, 4096: 32); the serial form only when
// max_frames < 20.  Which form is faster is not a property of the filter:
// on this host (i7-1370P, 6 performance and 8 efficiency cores; vCPUs
// migrate between them) order 1 mono 960 measured block 6.8 .. 10.2
// cycles/frame against serial 8.8 .. 12.8 in some boots and block 19.7 ..
// 25.5 against serial 11.9 .. 15.4 in others, so no static order
// threshold stays within 25% of the faster form.  The form is therefore
// planned at run time, as FFTW's planner times candidate plans on the
// real size and keeps the fastest (M. Frigo and S. G. Johnson, "The
// Design and Implementation of FFTW3", Proc. IEEE 93(2), 2005,
// FFTW_MEASURE), and re-planned, because the cost changes under the
// running filter (the vCPU moves between core kinds).  Both forms are
// built; a trial runs each form IIR_PLAN_TRIALS (4) times, alternating,
// as a warm-up call and a measured call (TSC cycles per frame of calls of
// at least L frames), and commits to the form of the lower median.  The
// warm-up makes every measured call follow a call of its own form, as
// the committed form's calls follow one another: a block-form call right
// after a serial one measured 2% slower typically and, on a busy host, up
// to 3x (order 3 mono 4096: 98.7 cycles/frame against below 33.6 right
// after a block-form call; serial 33.6), so a trial alternating single
// calls can see the block form 3x slower than it runs once committed.
// The median, not the best as in FFTW, because the conditions lower a
// cost as well as raise it: when the vCPU moved to a faster host core
// just before a trial's last measured call, that one call ran 1.33 ..
// 1.8x faster than its form's other calls, and the best made its form win
// trials the other form had won at most calls.  A committed form's EWMA
// (1/8) drifting more than 25% from its trial cost (its median), or
// IIR_PLAN_PERIOD (1024) calls, starts a new trial.  A measured call is a
// sample only if it was intact (sched/account.mlir sched_run_intact: no
// context switch, interrupt or host reschedule of the vCPU inside it,
// which would add other work's time or move the call to another host
// core; a host preemption inside one call measured 7228 cycles/frame
// against 41): a trial discards up to IIR_PLAN_TRIALS measured calls that
// were not and measures their form again, and the EWMA skips them, so one
// preemption does not start a trial.  The static rule (the block form
// from IIR_BLOCK_MIN_ORDER = 3, serial below) is only the first form
// run.  Both forms run on the same state, so switching between calls is
// exact up to rounding (test_iir_forms).
// Cost: two TSC reads, a run mark and its check (sched_run_mark, eight
// loads) and O(1) per call, two medians of IIR_PLAN_TRIALS samples per
// trial; a trial runs the slower form at most 12 calls (4 runs of two, 4
// discarded) in 1024.
// Earlier static measurements (TSC cycles per frame, best of 20 runs
// after a warm-up call, Butterworth low-pass at 3 kHz, x86-64-v3 image
// under QEMU/KVM on an i7-1370P; serial -> block), in two sessions:
//   host load 56 / 62 (1 / 5 min) on 20 CPUs:
//   order (states p)   2 (2)         4 (4)         6 (6)         8 (8)
//   mono 960        12.3 -> 9.9   24.4 -> 13.2  36.5 -> 17.3  48.6 -> 10.3
//   stereo 960      24.4 -> 20.1  48.7 -> 27.7  73.0 -> 35.7  97.1 -> 21.7
//   mono 4096       12.2 -> 8.5   24.3 -> 12.8  36.6 -> 16.2  48.8 -> 9.6
//   host load 71 / 78, three boots alike:
//   mono 960        20.2 -> 33.3  40.5 -> 42.1  60.6 -> 53.4  80.8 -> 36.1
//   stereo 960      41.0 -> 69.3  81.0 -> 86.9 121.2 -> 109.4 161.5 -> 74.2
//   mono 4096       20.3 -> 27.8  40.5 -> 36.0  60.7 -> 47.1  81.0 -> 31.4
// The block form costs about the same at p = 8 as at p = 2 (L + p = 48
// leaves the GEMMs no edge tiles), while the serial form grows with the
// order; at orders 1 and 2 the block form lost by up to 1.7x in the
// second session, from order 3 it is within 1.08x of the serial form or
// faster in both.  The first block-form measurement of a run was slower
// (order 1 mono 960: 13.7 .. 23.9).
//
//   au_iir_new(kind, order, rate_hz, f0_hz f64, ripple_db f64, channels,
//       block, max_frames) -> node|null   kind 0 Butterworth low-pass, 1
//       Butterworth high-pass, 2 Chebyshev I low-pass, 3 Chebyshev I
//       high-pass; order 1..IIR_MAX_ORDER; 0 < f0 < rate / 2; ripple_db > 0
//       for Chebyshev (ignored otherwise); channels >= 1; block 0 serial,
//       L in 1..256 the block form with block length L (L <= max_frames),
//       -1 the form rule (L) and the planner (form); max_frames >= 1 the frames one GEMM pass covers
//       (longer calls run several).  One allocation; released with free().
//   au_iir_run(node, in, out, frames)   interleaved f32, in may equal out;
//       state carries across calls, any call split gives the same output
//       up to rounding
//   au_iir_carry(dst, src) -> 0|-EINVAL   state carried at a graph mode
//       transition (spec 42.2): the same filter (order and every section
//       coefficient equal: a state means nothing to another design);
//       channel counts equal (copied), src mono (replicated) or dst mono
//       (the channels' mean: the state of the mean of the inputs, by
//       linearity)
module attributes {ring0.schedule = "gemm"} {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @sched_run_mark(!llvm.ptr)
  func.func private @sched_run_intact(!llvm.ptr) -> i1
  llvm.func @median_u64(!llvm.ptr, i64) -> i64
  // Defined by compiler/transforms/gemm.mlir (transform.ring0.pack_panels):
  // workspace elements @iir_gemm needs for an M x N x K product.
  func.func private @gemm_workspace(i64, i64, i64) -> i64

  //===-- helpers -------------------------------------------------------===//

  func.func private @ldd(%b: !llvm.ptr, %i: i64) -> f64 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v = llvm.load %p : !llvm.ptr -> f64
    return %v : f64
  }
  func.func private @std(%b: !llvm.ptr, %i: i64, %v: f64) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    llvm.store %v, %p : f64, !llvm.ptr
    return
  }
  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @stf(%b: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }
  // Byte offset rounded up to a 64-byte cache line.
  func.func private @line(%o: i64) -> i64 {
    %c63 = arith.constant 63 : i64
    %m = arith.constant -64 : i64
    %a = arith.addi %o, %c63 : i64
    %r = arith.andi %a, %m : i64
    return %r : i64
  }
  // Address of the area at byte offset o of node n.
  func.func private @area(%n: !llvm.ptr, %o: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %n[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // rows x cols f32 matrix at p, row stride ld, as a memref (no copy).
  func.func private @mat(%p: !llvm.ptr, %rows: i64, %cols: i64, %ld: i64) -> memref<?x?xf32, strided<[?, 1]>> {
    %c1 = arith.constant 1 : i64
    %v = layout.view %p sizes(%rows, %cols) strides(%ld, %c1) : memref<?x?xf32, strided<[?, 1]>>
    return %v : memref<?x?xf32, strided<[?, 1]>>
  }

  //===-- design --------------------------------------------------------===//

  // Writes the nsec = ceil(order / 2) sections of a valid design to sos.
  func.func private @design(%kind: i64, %order: i64, %rate: i64, %f0: f64, %ripple: f64, %sos: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %zero = arith.constant 0.0 : f64
    %half = arith.constant 0.5 : f64
    %one = arith.constant 1.0 : f64
    %two = arith.constant 2.0 : f64
    %four = arith.constant 4.0 : f64
    %mone = arith.constant -1.0 : f64
    %mtwo = arith.constant -2.0 : f64
    %pi = arith.constant 3.141592653589793 : f64
    %ln10_10 = arith.constant 0.23025850929940458 : f64
    %true = arith.constant true
    %rf = arith.sitofp %rate : i64 to f64
    %on = arith.sitofp %order : i64 to f64
    %oplus = arith.addi %order, %c1 : i64
    %nsec = arith.shrui %oplus, %c1 : i64
    %odd = arith.andi %order, %c1 : i64
    %isodd = arith.cmpi ne, %odd, %c0 : i64
    %hp1 = arith.andi %kind, %c1 : i64
    %hp = arith.cmpi ne, %hp1, %c0 : i64
    %cheb = arith.cmpi sge, %kind, %c2 : i64
    // Chebyshev: eps, sinh(mu), cosh(mu); Butterworth: 1, 1 (the
    // Chebyshev terms, not finite for ripple 0, are selected away).
    %rx = arith.mulf %ripple, %ln10_10 : f64
    %ex = math.exp %rx : f64
    %ex1 = arith.subf %ex, %one : f64
    %eps = math.sqrt %ex1 : f64
    %ie = arith.divf %one, %eps : f64
    %ie2 = arith.mulf %ie, %ie : f64
    %ie21 = arith.addf %ie2, %one : f64
    %ies = math.sqrt %ie21 : f64
    %ash0 = arith.addf %ie, %ies : f64
    %ash = math.log %ash0 : f64
    %mu = arith.divf %ash, %on : f64
    %emu = math.exp %mu : f64
    %iemu = arith.divf %one, %emu : f64
    %shd = arith.subf %emu, %iemu : f64
    %chd = arith.addf %emu, %iemu : f64
    %shc = arith.mulf %shd, %half : f64
    %chc = arith.mulf %chd, %half : f64
    %sh = arith.select %cheb, %shc, %one : f64
    %chh = arith.select %cheb, %chc, %one : f64
    %e21 = arith.mulf %eps, %eps : f64
    %e2p = arith.addf %e21, %one : f64
    %e2s = math.sqrt %e2p : f64
    %ripg = arith.divf %one, %e2s : f64
    %even = arith.xori %isodd, %true : i1
    %cheven = arith.andi %cheb, %even : i1
    %g0 = arith.select %cheven, %ripg, %one : f64
    // Prewarped cutoff.
    %wa0 = arith.mulf %pi, %f0 : f64
    %wa = arith.divf %wa0, %rf : f64
    %wsn = math.sin %wa : f64
    %wcs = math.cos %wa : f64
    %w = arith.divf %wsn, %wcs : f64
    %twon = arith.mulf %two, %on : f64
    %last = arith.subi %nsec, %c1 : i64
    scf.for %k = %c0 to %nsec step %c1 : i64 {
      %kf = arith.sitofp %k : i64 to f64
      %k2 = arith.mulf %kf, %two : f64
      %k21 = arith.addf %k2, %one : f64
      %th0 = arith.mulf %pi, %k21 : f64
      %th = arith.divf %th0, %twon : f64
      %sth = math.sin %th : f64
      %cth = math.cos %th : f64
      %islast = arith.cmpi eq, %k, %last : i64
      %real = arith.andi %islast, %isodd : i1
      %pr0 = arith.mulf %sh, %sth : f64
      %pr = arith.negf %pr0 : f64
      %pic = arith.mulf %chh, %cth : f64
      %pim = arith.select %real, %zero, %pic : f64
      // s plane pole: W p (low-pass) or W / p (high-pass).
      %lpa = arith.mulf %w, %pr : f64
      %lpb = arith.mulf %w, %pim : f64
      %pr2 = arith.mulf %pr, %pr : f64
      %pi2 = arith.mulf %pim, %pim : f64
      %m = arith.addf %pr2, %pi2 : f64
      %wm = arith.divf %w, %m : f64
      %hpa = arith.mulf %wm, %pr : f64
      %hpb0 = arith.mulf %wm, %pim : f64
      %hpb = arith.negf %hpb0 : f64
      %a = arith.select %hp, %hpa, %lpa : f64
      %b = arith.select %hp, %hpb, %lpb : f64
      // z = (1 + s) / (1 - s).
      %oma = arith.subf %one, %a : f64
      %oma2 = arith.mulf %oma, %oma : f64
      %b2 = arith.mulf %b, %b : f64
      %d = arith.addf %oma2, %b2 : f64
      %a2s = arith.mulf %a, %a : f64
      %nr0 = arith.subf %one, %a2s : f64
      %nr = arith.subf %nr0, %b2 : f64
      %zr = arith.divf %nr, %d : f64
      %b2x = arith.mulf %b, %two : f64
      %zi = arith.divf %b2x, %d : f64
      %zr2 = arith.mulf %zr, %zr : f64
      %zi2 = arith.mulf %zi, %zi : f64
      %zm = arith.addf %zr2, %zi2 : f64
      %twozr = arith.mulf %zr, %two : f64
      %a1q = arith.negf %twozr : f64
      %a1r = arith.negf %zr : f64
      %a1 = arith.select %real, %a1r, %a1q : f64
      %a2 = arith.select %real, %zero, %zm : f64
      // Numerator (1, n1, n2) and the gain making the passband 1.
      %n1q = arith.select %hp, %mtwo, %two : f64
      %n1r = arith.select %hp, %mone, %one : f64
      %n1 = arith.select %real, %n1r, %n1q : f64
      %n2 = arith.select %real, %zero, %one : f64
      %na1 = arith.negf %a1 : f64
      %sa1 = arith.select %hp, %na1, %a1 : f64
      %den0 = arith.addf %one, %sa1 : f64
      %den = arith.addf %den0, %a2 : f64
      %nsum = arith.select %real, %two, %four : f64
      %gs = arith.divf %den, %nsum : f64
      %first = arith.cmpi eq, %k, %c0 : i64
      %gk = arith.select %first, %g0, %one : f64
      %g = arith.mulf %gs, %gk : f64
      %b1v = arith.mulf %g, %n1 : f64
      %b2v = arith.mulf %g, %n2 : f64
      %o = arith.muli %k, %c5 : i64
      %o1 = arith.addi %o, %c1 : i64
      %o2 = arith.addi %o, %c2 : i64
      %o3 = arith.addi %o, %c3 : i64
      %o4 = arith.addi %o, %c4 : i64
      func.call @std(%sos, %o, %g) : (!llvm.ptr, i64, f64) -> ()
      func.call @std(%sos, %o1, %b1v) : (!llvm.ptr, i64, f64) -> ()
      func.call @std(%sos, %o2, %b2v) : (!llvm.ptr, i64, f64) -> ()
      func.call @std(%sos, %o3, %a1) : (!llvm.ptr, i64, f64) -> ()
      func.call @std(%sos, %o4, %a2) : (!llvm.ptr, i64, f64) -> ()
    }
    return
  }

  //===-- serial form ---------------------------------------------------===//

  // One input sample through the cascade (f64 throughout); z holds the
  // 2 nsec section states, updated.  Builds the block form's matrices.
  func.func private @tick(%sos: !llvm.ptr, %nsec: i64, %z: !llvm.ptr, %x: f64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %y = scf.for %i = %c0 to %nsec step %c1 iter_args(%v = %x) -> (f64) : i64 {
      %o = arith.muli %i, %c5 : i64
      %o1 = arith.addi %o, %c1 : i64
      %o2 = arith.addi %o, %c2 : i64
      %o3 = arith.addi %o, %c3 : i64
      %o4 = arith.addi %o, %c4 : i64
      %b0 = func.call @ldd(%sos, %o) : (!llvm.ptr, i64) -> f64
      %b1 = func.call @ldd(%sos, %o1) : (!llvm.ptr, i64) -> f64
      %b2 = func.call @ldd(%sos, %o2) : (!llvm.ptr, i64) -> f64
      %a1 = func.call @ldd(%sos, %o3) : (!llvm.ptr, i64) -> f64
      %a2 = func.call @ldd(%sos, %o4) : (!llvm.ptr, i64) -> f64
      %zi = arith.muli %i, %c2 : i64
      %zj = arith.addi %zi, %c1 : i64
      %z1 = func.call @ldd(%z, %zi) : (!llvm.ptr, i64) -> f64
      %z2 = func.call @ldd(%z, %zj) : (!llvm.ptr, i64) -> f64
      %bx0 = arith.mulf %b0, %v : f64
      %yy = arith.addf %bx0, %z1 : f64
      %bx1 = arith.mulf %b1, %v : f64
      %ay1 = arith.mulf %a1, %yy : f64
      %t1 = arith.subf %bx1, %ay1 : f64
      %nz1 = arith.addf %t1, %z2 : f64
      %bx2 = arith.mulf %b2, %v : f64
      %ay2 = arith.mulf %a2, %yy : f64
      %nz2 = arith.subf %bx2, %ay2 : f64
      func.call @std(%z, %zi, %nz1) : (!llvm.ptr, i64, f64) -> ()
      func.call @std(%z, %zj, %nz2) : (!llvm.ptr, i64, f64) -> ()
      scf.yield %yy : f64
    }
    return %y : f64
  }

  // Serial form: frames interleaved frames of every channel, section by
  // section over the whole call; state holds channels x 2 nsec f64.
  func.func private @run_serial(%sos: !llvm.ptr, %nsec: i64, %state: !llvm.ptr, %ch: i64, %in: !llvm.ptr, %out: !llvm.ptr,
                                %frames: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %p = arith.muli %nsec, %c2 : i64
    scf.for %c = %c0 to %ch step %c1 : i64 {
      %so = arith.muli %c, %p : i64
      scf.for %k = %c0 to %nsec step %c1 : i64 {
        %o = arith.muli %k, %c5 : i64
        %o1 = arith.addi %o, %c1 : i64
        %o2 = arith.addi %o, %c2 : i64
        %o3 = arith.addi %o, %c3 : i64
        %o4 = arith.addi %o, %c4 : i64
        %b0 = func.call @ldd(%sos, %o) : (!llvm.ptr, i64) -> f64
        %b1 = func.call @ldd(%sos, %o1) : (!llvm.ptr, i64) -> f64
        %b2 = func.call @ldd(%sos, %o2) : (!llvm.ptr, i64) -> f64
        %a1 = func.call @ldd(%sos, %o3) : (!llvm.ptr, i64) -> f64
        %a2 = func.call @ldd(%sos, %o4) : (!llvm.ptr, i64) -> f64
        %j0 = arith.muli %k, %c2 : i64
        %j = arith.addi %so, %j0 : i64
        %j1 = arith.addi %j, %c1 : i64
        %z10 = func.call @ldd(%state, %j) : (!llvm.ptr, i64) -> f64
        %z20 = func.call @ldd(%state, %j1) : (!llvm.ptr, i64) -> f64
        %first = arith.cmpi eq, %k, %c0 : i64
        %src = arith.select %first, %in, %out : !llvm.ptr
        %z:2 = scf.for %i = %c0 to %frames step %c1 iter_args(%z1 = %z10, %z2 = %z20) -> (f64, f64) : i64 {
          %i0 = arith.muli %i, %ch : i64
          %idx = arith.addi %i0, %c : i64
          %x32 = func.call @ldf(%src, %idx) : (!llvm.ptr, i64) -> f32
          %x = arith.extf %x32 : f32 to f64
          %bx0 = arith.mulf %b0, %x : f64
          %y = arith.addf %bx0, %z1 : f64
          %bx1 = arith.mulf %b1, %x : f64
          %ay1 = arith.mulf %a1, %y : f64
          %t1 = arith.subf %bx1, %ay1 : f64
          %nz1 = arith.addf %t1, %z2 : f64
          %bx2 = arith.mulf %b2, %x : f64
          %ay2 = arith.mulf %a2, %y : f64
          %nz2 = arith.subf %bx2, %ay2 : f64
          %y32 = arith.truncf %y : f64 to f32
          func.call @stf(%out, %idx, %y32) : (!llvm.ptr, i64, f32) -> ()
          scf.yield %nz1, %nz2 : f64, f64
        }
        func.call @std(%state, %j, %z#0) : (!llvm.ptr, i64, f64) -> ()
        func.call @std(%state, %j1, %z#1) : (!llvm.ptr, i64, f64) -> ()
      }
    }
    return
  }

  //===-- block form ----------------------------------------------------===//

  // C += A B (M x K times K x N, f32); ws holds gemm_workspace(M, N, K)
  // elements.  Scheduled by compiler/transforms/gemm.mlir; its row-band
  // tasks run on the interactive queue (the audio period's latency).
  func.func private @iir_gemm(%a: memref<?x?xf32, strided<[?, 1]>>, %b: memref<?x?xf32, strided<[?, 1]>>, %c: memref<?x?xf32, strided<[?, 1]>>, %ws: memref<?xf32>) attributes {ring0.latency = "interactive"} {
    linalg.matmul ins(%a, %b : memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>) outs(%c : memref<?x?xf32, strided<[?, 1]>>)
    return
  }

  // [H | E] into g (L x (L + p)), O into ot (p x L), A^L into phi (p x p)
  // by running the cascade on an impulse and on the unit states; z is p
  // f64 of scratch.
  func.func private @build_block(%sos: !llvm.ptr, %nsec: i64, %p: i64, %blk: i64, %z: !llvm.ptr, %g: !llvm.ptr,
                                 %ot: !llvm.ptr, %phi: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %one = arith.constant 1.0 : f64
    %zero = arith.constant 0.0 : f64
    %n = arith.addi %blk, %p : i64
    %zb = arith.muli %p, %c8 : i64
    // Impulse response from zero state: h[m] fills diagonal m of H, and the
    // state after m + 1 samples is E[L - 1 - m] (columns L .. L + p - 1).
    scf.for %m = %c0 to %blk step %c1 : i64 {
      %first = arith.cmpi eq, %m, %c0 : i64
      %x = arith.select %first, %one, %zero : f64
      %h = func.call @tick(%sos, %nsec, %z, %x) : (!llvm.ptr, i64, !llvm.ptr, f64) -> f64
      %hf = arith.truncf %h : f64 to f32
      %kend = arith.subi %blk, %m : i64
      scf.for %k = %c0 to %kend step %c1 : i64 {
        %row = arith.muli %k, %n : i64
        %t = arith.addi %k, %m : i64
        %gi = arith.addi %row, %t : i64
        func.call @stf(%g, %gi, %hf) : (!llvm.ptr, i64, f32) -> ()
      }
      %ke = arith.subi %kend, %c1 : i64
      %erow0 = arith.muli %ke, %n : i64
      %erow = arith.addi %erow0, %blk : i64
      scf.for %i = %c0 to %p step %c1 : i64 {
        %zi = func.call @ldd(%z, %i) : (!llvm.ptr, i64) -> f64
        %zf = arith.truncf %zi : f64 to f32
        %gi = arith.addi %erow, %i : i64
        func.call @stf(%g, %gi, %zf) : (!llvm.ptr, i64, f32) -> ()
      }
    }
    // Zero-input responses from each unit state: row i of O, column i of
    // A^L.
    scf.for %i = %c0 to %p step %c1 : i64 {
      %zs = llvm.call @memset(%z, %z8, %zb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      func.call @std(%z, %i, %one) : (!llvm.ptr, i64, f64) -> ()
      %orow = arith.muli %i, %blk : i64
      scf.for %t = %c0 to %blk step %c1 : i64 {
        %y = func.call @tick(%sos, %nsec, %z, %zero) : (!llvm.ptr, i64, !llvm.ptr, f64) -> f64
        %yf = arith.truncf %y : f64 to f32
        %oi = arith.addi %orow, %t : i64
        func.call @stf(%ot, %oi, %yf) : (!llvm.ptr, i64, f32) -> ()
      }
      scf.for %j = %c0 to %p step %c1 : i64 {
        %v = func.call @ldd(%z, %j) : (!llvm.ptr, i64) -> f64
        %pr = arith.muli %j, %p : i64
        %pi = arith.addi %pr, %i : i64
        func.call @std(%phi, %pi, %v) : (!llvm.ptr, i64, f64) -> ()
      }
    }
    return
  }

  // Block form over the whole blocks of a call: nball blocks of L frames,
  // at most max_frames / L per GEMM pass.
  func.func private @run_block(%node: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %nball: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %p = layout.load %node, @au_iir::@nstate : !llvm.ptr -> i64
    %ch = layout.load %node, @au_iir::@channels : !llvm.ptr -> i64
    %blk = layout.load %node, @au_iir::@block : !llvm.ptr -> i64
    %maxf = layout.load %node, @au_iir::@max_frames : !llvm.ptr -> i64
    %o_state = layout.load %node, @au_iir::@state : !llvm.ptr -> i64
    %o_tmp = layout.load %node, @au_iir::@tmp : !llvm.ptr -> i64
    %o_phi = layout.load %node, @au_iir::@phi : !llvm.ptr -> i64
    %o_g = layout.load %node, @au_iir::@g : !llvm.ptr -> i64
    %o_ot = layout.load %node, @au_iir::@ot : !llvm.ptr -> i64
    %o_x = layout.load %node, @au_iir::@x : !llvm.ptr -> i64
    %o_y = layout.load %node, @au_iir::@y : !llvm.ptr -> i64
    %o_s = layout.load %node, @au_iir::@s : !llvm.ptr -> i64
    %o_ws = layout.load %node, @au_iir::@ws : !llvm.ptr -> i64
    %wsn = layout.load %node, @au_iir::@ws_len : !llvm.ptr -> i64
    %state = func.call @area(%node, %o_state) : (!llvm.ptr, i64) -> !llvm.ptr
    %tmp = func.call @area(%node, %o_tmp) : (!llvm.ptr, i64) -> !llvm.ptr
    %phi = func.call @area(%node, %o_phi) : (!llvm.ptr, i64) -> !llvm.ptr
    %g = func.call @area(%node, %o_g) : (!llvm.ptr, i64) -> !llvm.ptr
    %ot = func.call @area(%node, %o_ot) : (!llvm.ptr, i64) -> !llvm.ptr
    %xm = func.call @area(%node, %o_x) : (!llvm.ptr, i64) -> !llvm.ptr
    %ym = func.call @area(%node, %o_y) : (!llvm.ptr, i64) -> !llvm.ptr
    %sm = func.call @area(%node, %o_s) : (!llvm.ptr, i64) -> !llvm.ptr
    %wsp = func.call @area(%node, %o_ws) : (!llvm.ptr, i64) -> !llvm.ptr
    %ws = layout.view %wsp sizes(%wsn) strides(%c1) : memref<?xf32>
    %n = arith.addi %blk, %p : i64
    %nbmax = arith.divui %maxf, %blk : i64
    %pb = arith.muli %p, %c8 : i64
    %gv = func.call @mat(%g, %blk, %n, %n) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
    %otv = func.call @mat(%ot, %p, %blk, %blk) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
    scf.for %b0 = %c0 to %nball step %nbmax : i64 {
      %rest = arith.subi %nball, %b0 : i64
      %nb = arith.minui %rest, %nbmax : i64
      %rows = arith.muli %ch, %nb : i64
      %f0 = arith.muli %b0, %blk : i64
      // Pack: X[c nb + b][t] = in[(f0 + b L + t) ch + c].
      scf.for %c = %c0 to %ch step %c1 : i64 {
        scf.for %b = %c0 to %nb step %c1 : i64 {
          %r0 = arith.muli %c, %nb : i64
          %r = arith.addi %r0, %b : i64
          %xrow = arith.muli %r, %blk : i64
          %fb0 = arith.muli %b, %blk : i64
          %fb = arith.addi %f0, %fb0 : i64
          scf.for %t = %c0 to %blk step %c1 : i64 {
            %fr = arith.addi %fb, %t : i64
            %si0 = arith.muli %fr, %ch : i64
            %si = arith.addi %si0, %c : i64
            %v = func.call @ldf(%in, %si) : (!llvm.ptr, i64) -> f32
            %xi = arith.addi %xrow, %t : i64
            func.call @stf(%xm, %xi, %v) : (!llvm.ptr, i64, f32) -> ()
          }
        }
      }
      %yn = arith.muli %rows, %n : i64
      %ybytes = arith.muli %yn, %c4 : i64
      %yz = llvm.call @memset(%ym, %z8, %ybytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %xv = func.call @mat(%xm, %rows, %blk, %blk) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
      %yv = func.call @mat(%ym, %rows, %n, %n) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
      func.call @iir_gemm(%xv, %gv, %yv, %ws) : (memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>, memref<?xf32>) -> ()
      // Block-start states: S row r = s_b; s_(b+1) = A^L s_b + Z_b (f64).
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %so = arith.muli %c, %p : i64
        %s = llvm.getelementptr %state[%so] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        scf.for %b = %c0 to %nb step %c1 : i64 {
          %r0 = arith.muli %c, %nb : i64
          %r = arith.addi %r0, %b : i64
          %srow = arith.muli %r, %p : i64
          %yrow0 = arith.muli %r, %n : i64
          %yrow = arith.addi %yrow0, %blk : i64
          scf.for %i = %c0 to %p step %c1 : i64 {
            %si = func.call @ldd(%s, %i) : (!llvm.ptr, i64) -> f64
            %sf = arith.truncf %si : f64 to f32
            %sj = arith.addi %srow, %i : i64
            func.call @stf(%sm, %sj, %sf) : (!llvm.ptr, i64, f32) -> ()
          }
          scf.for %j = %c0 to %p step %c1 : i64 {
            %yi = arith.addi %yrow, %j : i64
            %zf = func.call @ldf(%ym, %yi) : (!llvm.ptr, i64) -> f32
            %z0 = arith.extf %zf : f32 to f64
            %prow = arith.muli %j, %p : i64
            %acc = scf.for %i = %c0 to %p step %c1 iter_args(%a = %z0) -> (f64) : i64 {
              %pi = arith.addi %prow, %i : i64
              %ph = func.call @ldd(%phi, %pi) : (!llvm.ptr, i64) -> f64
              %sv = func.call @ldd(%s, %i) : (!llvm.ptr, i64) -> f64
              %pr = arith.mulf %ph, %sv : f64
              %a1 = arith.addf %a, %pr : f64
              scf.yield %a1 : f64
            }
            func.call @std(%tmp, %j, %acc) : (!llvm.ptr, i64, f64) -> ()
          }
          %cp = llvm.call @memcpy(%s, %tmp, %pb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
      }
      %sv = func.call @mat(%sm, %rows, %p, %p) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
      %ycv = func.call @mat(%ym, %rows, %blk, %n) : (!llvm.ptr, i64, i64, i64) -> memref<?x?xf32, strided<[?, 1]>>
      func.call @iir_gemm(%sv, %otv, %ycv, %ws) : (memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>, memref<?xf32>) -> ()
      // Unpack: out[(f0 + b L + t) ch + c] = Y[c nb + b][t].
      scf.for %c = %c0 to %ch step %c1 : i64 {
        scf.for %b = %c0 to %nb step %c1 : i64 {
          %r0 = arith.muli %c, %nb : i64
          %r = arith.addi %r0, %b : i64
          %yrow = arith.muli %r, %n : i64
          %fb0 = arith.muli %b, %blk : i64
          %fb = arith.addi %f0, %fb0 : i64
          scf.for %t = %c0 to %blk step %c1 : i64 {
            %yi = arith.addi %yrow, %t : i64
            %v = func.call @ldf(%ym, %yi) : (!llvm.ptr, i64) -> f32
            %fr = arith.addi %fb, %t : i64
            %oi0 = arith.muli %fr, %ch : i64
            %oi = arith.addi %oi0, %c : i64
            func.call @stf(%out, %oi, %v) : (!llvm.ptr, i64, f32) -> ()
          }
        }
      }
    }
    return
  }

  //===-- node (@au_iir, guest/layout/audio.mlir) -----------------------===//

  func.func @au_iir_new(%kind: i64, %order: i64, %rate: i64, %f0: f64, %ripple: f64, %ch: i64, %block: i64,
                        %maxf: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %zero = arith.constant 0.0 : f64
    %half = arith.constant 0.5 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %maxo = layout.constant @IIR_MAX_ORDER
    %rf = arith.sitofp %rate : i64 to f64
    %nyq = arith.mulf %rf, %half : f64
    %kb = arith.cmpi ugt, %kind, %c3 : i64
    %ob0 = arith.cmpi slt, %order, %c1 : i64
    %ob1 = arith.cmpi sgt, %order, %maxo : i64
    %rb = arith.cmpi sle, %rate, %c0 : i64
    %cb = arith.cmpi slt, %ch, %c1 : i64
    // Unordered compares: a NaN f0 or ripple is rejected.
    %fb0 = arith.cmpf ule, %f0, %zero : f64
    %fb1 = arith.cmpf uge, %f0, %nyq : f64
    %cheb = arith.cmpi uge, %kind, %c2 : i64
    %rpb = arith.cmpf ule, %ripple, %zero : f64
    %rpbad = arith.andi %cheb, %rpb : i1
    %lb0 = arith.cmpi slt, %block, %cm1 : i64
    %lb1 = arith.cmpi sgt, %block, %c256 : i64
    %lb2 = arith.cmpi sgt, %block, %maxf : i64
    %mb = arith.cmpi slt, %maxf, %c1 : i64
    %e0 = arith.ori %kb, %ob0 : i1
    %e1 = arith.ori %ob1, %rb : i1
    %e2 = arith.ori %cb, %fb0 : i1
    %e3 = arith.ori %fb1, %rpbad : i1
    %e4 = arith.ori %lb0, %lb1 : i1
    %e5 = arith.ori %lb2, %mb : i1
    %e6 = arith.ori %e0, %e1 : i1
    %e7 = arith.ori %e2, %e3 : i1
    %e8 = arith.ori %e4, %e5 : i1
    %e9 = arith.ori %e6, %e7 : i1
    %bad = arith.ori %e9, %e8 : i1
    cf.cond_br %bad, ^ret(%null : !llvm.ptr), ^size
  ^size:
    %oplus = arith.addi %order, %c1 : i64
    %nsec = arith.shrui %oplus, %c1 : i64
    %p = arith.muli %nsec, %c2 : i64
    // The form rule: L the divisor of max_frames nearest IIR_BLOCK_LEN
    // within IIR_BLOCK_LEN +- IIR_BLOCK_LEN / 2 (the smaller of two as
    // near), else IIR_BLOCK_LEN; no block form when max_frames <
    // IIR_BLOCK_LEN / 2.  The planner's first form: serial below
    // IIR_BLOCK_MIN_ORDER.
    %blen = layout.constant @IIR_BLOCK_LEN
    %hw = arith.shrui %blen, %c1 : i64
    %dend = arith.addi %hw, %c1 : i64
    %near = scf.for %d = %c0 to %dend step %c1 iter_args(%l = %c0) -> (i64) : i64 {
      %lo = arith.subi %blen, %d : i64
      %hi = arith.addi %blen, %d : i64
      %rlo = arith.remui %maxf, %lo : i64
      %rhi = arith.remui %maxf, %hi : i64
      %dlo = arith.cmpi eq, %rlo, %c0 : i64
      %dhi = arith.cmpi eq, %rhi, %c0 : i64
      %none = arith.cmpi eq, %l, %c0 : i64
      %v0 = arith.select %dhi, %hi, %c0 : i64
      %v1 = arith.select %dlo, %lo, %v0 : i64
      %l1 = arith.select %none, %v1, %l : i64
      scf.yield %l1 : i64
    }
    %found = arith.cmpi ne, %near, %c0 : i64
    %fits = arith.cmpi sle, %blen, %maxf : i64
    %fb = arith.select %fits, %blen, %c0 : i64
    %rule = arith.select %found, %near, %fb : i64
    %mino = layout.constant @IIR_BLOCK_MIN_ORDER
    %low = arith.cmpi slt, %order, %mino : i64
    %rule2 = arith.select %low, %c0, %rule : i64
    %byrule = arith.cmpi eq, %block, %cm1 : i64
    // The initial form; by the rule a guess the planner revises.
    %blk = arith.select %byrule, %rule2, %block : i64
    // The block form is built whenever it has an L: the planner needs both.
    %bl = arith.select %byrule, %rule, %block : i64
    %isb = arith.cmpi sgt, %bl, %c0 : i64
    %planned = arith.andi %byrule, %isb : i1
    %n = arith.addi %bl, %p : i64
    %rows, %wsn = scf.if %isb -> (i64, i64) {
      %nb = arith.divui %maxf, %bl : i64
      %r = arith.muli %ch, %nb : i64
      %w1 = func.call @gemm_workspace(%r, %n, %bl) : (i64, i64, i64) -> i64
      %w2 = func.call @gemm_workspace(%r, %bl, %p) : (i64, i64, i64) -> i64
      %w = arith.maxui %w1, %w2 : i64
      scf.yield %r, %w : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %hdr = layout.size @au_iir
    %o_sos = func.call @line(%hdr) : (i64) -> i64
    %sosb = arith.muli %nsec, %c40 : i64
    %e10 = arith.addi %o_sos, %sosb : i64
    %o_state = func.call @line(%e10) : (i64) -> i64
    %stb0 = arith.muli %ch, %p : i64
    %stb = arith.muli %stb0, %c8 : i64
    %e11 = arith.addi %o_state, %stb : i64
    %o_tmp = func.call @line(%e11) : (i64) -> i64
    %tmpb = arith.muli %p, %c8 : i64
    %e12 = arith.addi %o_tmp, %tmpb : i64
    %o_phi = func.call @line(%e12) : (i64) -> i64
    %phib0 = arith.muli %p, %p : i64
    %phib1 = arith.muli %phib0, %c8 : i64
    %phib = arith.select %isb, %phib1, %c0 : i64
    %e13 = arith.addi %o_phi, %phib : i64
    %o_g = func.call @line(%e13) : (i64) -> i64
    %gb0 = arith.muli %bl, %n : i64
    %gb = arith.muli %gb0, %c4 : i64
    %e14 = arith.addi %o_g, %gb : i64
    %o_ot = func.call @line(%e14) : (i64) -> i64
    %otb0 = arith.muli %p, %bl : i64
    %otb = arith.muli %otb0, %c4 : i64
    %e15 = arith.addi %o_ot, %otb : i64
    %o_x = func.call @line(%e15) : (i64) -> i64
    %xb0 = arith.muli %rows, %bl : i64
    %xb = arith.muli %xb0, %c4 : i64
    %e16 = arith.addi %o_x, %xb : i64
    %o_y = func.call @line(%e16) : (i64) -> i64
    %yb0 = arith.muli %rows, %n : i64
    %yb = arith.muli %yb0, %c4 : i64
    %e17 = arith.addi %o_y, %yb : i64
    %o_s = func.call @line(%e17) : (i64) -> i64
    %sb0 = arith.muli %rows, %p : i64
    %sb = arith.muli %sb0, %c4 : i64
    %e18 = arith.addi %o_s, %sb : i64
    %o_ws = func.call @line(%e18) : (i64) -> i64
    %wsb = arith.muli %wsn, %c4 : i64
    %total = arith.addi %o_ws, %wsb : i64
    %node = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
    %nn = llvm.icmp "eq" %node, %null : !llvm.ptr
    cf.cond_br %nn, ^ret(%null : !llvm.ptr), ^build
  ^build:
    layout.store %order, %node, @au_iir::@order : i64, !llvm.ptr
    layout.store %nsec, %node, @au_iir::@nsec : i64, !llvm.ptr
    layout.store %p, %node, @au_iir::@nstate : i64, !llvm.ptr
    layout.store %ch, %node, @au_iir::@channels : i64, !llvm.ptr
    layout.store %blk, %node, @au_iir::@block : i64, !llvm.ptr
    layout.store %maxf, %node, @au_iir::@max_frames : i64, !llvm.ptr
    layout.store %o_sos, %node, @au_iir::@sos : i64, !llvm.ptr
    layout.store %o_state, %node, @au_iir::@state : i64, !llvm.ptr
    layout.store %o_tmp, %node, @au_iir::@tmp : i64, !llvm.ptr
    layout.store %o_phi, %node, @au_iir::@phi : i64, !llvm.ptr
    layout.store %o_g, %node, @au_iir::@g : i64, !llvm.ptr
    layout.store %o_ot, %node, @au_iir::@ot : i64, !llvm.ptr
    layout.store %o_x, %node, @au_iir::@x : i64, !llvm.ptr
    layout.store %o_y, %node, @au_iir::@y : i64, !llvm.ptr
    layout.store %o_s, %node, @au_iir::@s : i64, !llvm.ptr
    layout.store %o_ws, %node, @au_iir::@ws : i64, !llvm.ptr
    layout.store %wsn, %node, @au_iir::@ws_len : i64, !llvm.ptr
    layout.store %bl, %node, @au_iir::@blen : i64, !llvm.ptr
    %plan = arith.extui %planned : i1 to i64
    layout.store %plan, %node, @au_iir::@plan : i64, !llvm.ptr
    scf.if %planned {
      func.call @plan_reset(%node) : (!llvm.ptr) -> ()
    }
    %sp = func.call @area(%node, %o_sos) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @design(%kind, %order, %rate, %f0, %ripple, %sp) : (i64, i64, i64, f64, f64, !llvm.ptr) -> ()
    scf.if %isb {
      %z = func.call @area(%node, %o_tmp) : (!llvm.ptr, i64) -> !llvm.ptr
      %g = func.call @area(%node, %o_g) : (!llvm.ptr, i64) -> !llvm.ptr
      %ot = func.call @area(%node, %o_ot) : (!llvm.ptr, i64) -> !llvm.ptr
      %phi = func.call @area(%node, %o_phi) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @build_block(%sp, %nsec, %p, %bl, %z, %g, %ot, %phi) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    cf.br ^ret(%node : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // A new trial: 2 IIR_PLAN_TRIALS runs of two calls, alternating between
  // the forms from the current one, each run a warm-up call (cold caches,
  // the first touch of the block form's areas, the other form's state
  // left in the core) and a measured call; up to IIR_PLAN_TRIALS measured
  // calls that were not intact are discarded.  @trial counts the calls
  // left: odd before a measured call.
  func.func private @plan_reset(%node: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %t = layout.constant @IIR_PLAN_TRIALS
    %n = arith.muli %t, %c4 : i64
    layout.store %n, %node, @au_iir::@trial : i64, !llvm.ptr
    layout.store %t, %node, @au_iir::@discards : i64, !llvm.ptr
    return
  }

  // One call of `cost` cycles per frame x 256 in the current form,
  // `intact` when nothing interrupted it (sched_run_intact).  Trial: a
  // warm-up call only counts down; a measured call records its cost as
  // its form's next sample and switches to the other form, and the last
  // one commits to the form of the lower median.  A measured call that
  // was not intact is discarded and runs again, up to IIR_PLAN_TRIALS
  // times a trial (then it counts: a cost that bounds the form's from
  // above).  Committed: an EWMA (1/8) of the intact calls' cost; a drift of
  // more than 25% from the committed trial cost (the vCPU moved to another
  // kind of host core, or the load changed) or IIR_PLAN_PERIOD calls start
  // a new trial.  An interrupted call is no sample of the form's cost: one
  // host preemption inside a call would otherwise move the EWMA past the
  // threshold and start a trial.
  func.func private @plan_step(%node: !llvm.ptr, %cost: i64, %intact: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %blk = layout.load %node, @au_iir::@block : !llvm.ptr -> i64
    %blen = layout.load %node, @au_iir::@blen : !llvm.ptr -> i64
    %isb = arith.cmpi ne, %blk, %c0 : i64
    %f = arith.extui %isb : i1 to i64
    %trial = layout.load %node, @au_iir::@trial : !llvm.ptr -> i64
    %intrial = arith.cmpi ne, %trial, %c0 : i64
    scf.if %intrial {
      %odd = arith.andi %trial, %c1 : i64
      %measured = arith.cmpi ne, %odd, %c0 : i64
      %left = layout.load %node, @au_iir::@discards : !llvm.ptr -> i64
      %spare = arith.cmpi ne, %left, %c0 : i64
      %true = arith.constant true
      %hit = arith.xori %intact, %true : i1
      %h1 = arith.andi %hit, %spare : i1
      %skip = arith.andi %h1, %measured : i1
      scf.if %skip {
        %l1 = arith.subi %left, %c1 : i64
        layout.store %l1, %node, @au_iir::@discards : i64, !llvm.ptr
      } else {
        %t1 = arith.subi %trial, %c1 : i64
        layout.store %t1, %node, @au_iir::@trial : i64, !llvm.ptr
        scf.if %measured {
          // Measured calls so far k = (4 T - 1 - trial) / 2, alternating
          // between the forms: this one is its form's sample k / 2.
          %t = layout.constant @IIR_PLAN_TRIALS
          %all = arith.muli %t, %c4 : i64
          %all1 = arith.subi %all, %c1 : i64
          %done = arith.subi %all1, %trial : i64
          %k = arith.shrui %done, %c1 : i64
          %idx = arith.shrui %k, %c1 : i64
          %base = arith.muli %f, %t : i64
          %slot = arith.addi %base, %idx : i64
          %cp = layout.addr %node, @au_iir::@cost[%slot] : !llvm.ptr
          llvm.store %cost, %cp : i64, !llvm.ptr
          %last = arith.cmpi eq, %t1, %c0 : i64
          scf.if %last {
            %sp = layout.addr %node, @au_iir::@cost[%c0] : !llvm.ptr
            %bp = layout.addr %node, @au_iir::@cost[%t] : !llvm.ptr
            %sc = llvm.call @median_u64(%sp, %t) : (!llvm.ptr, i64) -> i64
            %bc = llvm.call @median_u64(%bp, %t) : (!llvm.ptr, i64) -> i64
            %useb = arith.cmpi ult, %bc, %sc : i64
            %nb = arith.select %useb, %blen, %c0 : i64
            %ref = arith.select %useb, %bc, %sc : i64
            layout.store %nb, %node, @au_iir::@block : i64, !llvm.ptr
            layout.store %ref, %node, @au_iir::@ref : i64, !llvm.ptr
            layout.store %ref, %node, @au_iir::@ewma : i64, !llvm.ptr
            layout.store %c0, %node, @au_iir::@since : i64, !llvm.ptr
          } else {
            %other = arith.select %isb, %c0, %blen : i64
            layout.store %other, %node, @au_iir::@block : i64, !llvm.ptr
          }
        }
      }
    } else {
      %e0 = layout.load %node, @au_iir::@ewma : !llvm.ptr -> i64
      %d = arith.subi %cost, %e0 : i64
      %d8 = arith.divsi %d, %c8 : i64
      %en = arith.addi %e0, %d8 : i64
      %e1 = arith.select %intact, %en, %e0 : i64
      layout.store %e1, %node, @au_iir::@ewma : i64, !llvm.ptr
      %since = layout.load %node, @au_iir::@since : !llvm.ptr -> i64
      %s1 = arith.addi %since, %c1 : i64
      layout.store %s1, %node, @au_iir::@since : i64, !llvm.ptr
      %ref = layout.load %node, @au_iir::@ref : !llvm.ptr -> i64
      %hi0 = arith.muli %ref, %c5 : i64
      %hi = arith.divui %hi0, %c4 : i64
      %lo0 = arith.muli %ref, %c3 : i64
      %lo = arith.divui %lo0, %c4 : i64
      %up = arith.cmpi sgt, %e1, %hi : i64
      %down = arith.cmpi slt, %e1, %lo : i64
      %period = layout.constant @IIR_PLAN_PERIOD
      %aged = arith.cmpi uge, %s1, %period : i64
      %drift = arith.ori %up, %down : i1
      %again = arith.ori %drift, %aged : i1
      scf.if %again {
        func.call @plan_reset(%node) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  func.func @au_iir_run(%node: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %msz = layout.size @run_mark
    %mark = llvm.alloca %msz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %plan = layout.load %node, @au_iir::@plan : !llvm.ptr -> i64
    %fixed = arith.cmpi eq, %plan, %c0 : i64
    scf.if %fixed {
      func.call @run_form(%node, %in, %out, %frames) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      func.call @sched_run_mark(%mark) : (!llvm.ptr) -> ()
      %t0 = native.rdtsc
      func.call @run_form(%node, %in, %out, %frames) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %t1 = native.rdtsc
      %intact = func.call @sched_run_intact(%mark) : (!llvm.ptr) -> i1
      // Calls shorter than one block run serially either way: not measured.
      %blen = layout.load %node, @au_iir::@blen : !llvm.ptr -> i64
      %whole = arith.cmpi uge, %frames, %blen : i64
      scf.if %whole {
        %c256 = arith.constant 256 : i64
        %dt = arith.subi %t1, %t0 : i64
        %s = arith.muli %dt, %c256 : i64
        %cost = arith.divui %s, %frames : i64
        func.call @plan_step(%node, %cost, %intact) : (!llvm.ptr, i64, i1) -> ()
      }
    }
    return
  }

  // One call in the node's current form (@block: 0 serial, L block).
  func.func private @run_form(%node: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %nsec = layout.load %node, @au_iir::@nsec : !llvm.ptr -> i64
    %ch = layout.load %node, @au_iir::@channels : !llvm.ptr -> i64
    %blk = layout.load %node, @au_iir::@block : !llvm.ptr -> i64
    %o_sos = layout.load %node, @au_iir::@sos : !llvm.ptr -> i64
    %o_state = layout.load %node, @au_iir::@state : !llvm.ptr -> i64
    %sos = func.call @area(%node, %o_sos) : (!llvm.ptr, i64) -> !llvm.ptr
    %state = func.call @area(%node, %o_state) : (!llvm.ptr, i64) -> !llvm.ptr
    %isb = arith.cmpi ne, %blk, %c0 : i64
    scf.if %isb {
      %nball = arith.divui %frames, %blk : i64
      func.call @run_block(%node, %in, %out, %nball) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      // Frames after the last whole block: the serial form on the same
      // state.
      %done = arith.muli %nball, %blk : i64
      %tail = arith.cmpi ult, %done, %frames : i64
      scf.if %tail {
        %off = arith.muli %done, %ch : i64
        %ti = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %to = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %rest = arith.subi %frames, %done : i64
        func.call @run_serial(%sos, %nsec, %state, %ch, %ti, %to, %rest) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
      } {ring0.cold}
    } else {
      func.call @run_serial(%sos, %nsec, %state, %ch, %in, %out, %frames) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @au_iir_carry(%dst: !llvm.ptr, %src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %od0 = layout.load %dst, @au_iir::@order : !llvm.ptr -> i64
    %os0 = layout.load %src, @au_iir::@order : !llvm.ptr -> i64
    %pd = layout.load %dst, @au_iir::@nstate : !llvm.ptr -> i64
    %cd = layout.load %dst, @au_iir::@channels : !llvm.ptr -> i64
    %cs = layout.load %src, @au_iir::@channels : !llvm.ptr -> i64
    %od = layout.load %dst, @au_iir::@state : !llvm.ptr -> i64
    %os = layout.load %src, @au_iir::@state : !llvm.ptr -> i64
    %sd = func.call @area(%dst, %od) : (!llvm.ptr, i64) -> !llvm.ptr
    %ss = func.call @area(%src, %os) : (!llvm.ptr, i64) -> !llvm.ptr
    %same = arith.cmpi eq, %cd, %cs : i64
    %smono = arith.cmpi eq, %cs, %c1 : i64
    %dmono = arith.cmpi eq, %cd, %c1 : i64
    %e0 = arith.ori %same, %smono : i1
    %e1 = arith.ori %e0, %dmono : i1
    %po = arith.cmpi eq, %od0, %os0 : i64
    %ok0 = arith.andi %e1, %po : i1
    cf.cond_br %ok0, ^design, ^ret(%einval : i64)
  ^design:
    // Same sections, coefficient for coefficient (5 per section).
    %c5 = arith.constant 5 : i64
    %nsec = layout.load %dst, @au_iir::@nsec : !llvm.ptr -> i64
    %ncoef = arith.muli %nsec, %c5 : i64
    %osd = layout.load %dst, @au_iir::@sos : !llvm.ptr -> i64
    %oss = layout.load %src, @au_iir::@sos : !llvm.ptr -> i64
    %sosd = func.call @area(%dst, %osd) : (!llvm.ptr, i64) -> !llvm.ptr
    %soss = func.call @area(%src, %oss) : (!llvm.ptr, i64) -> !llvm.ptr
    %true = arith.constant true
    %same_sos = scf.for %k = %c0 to %ncoef step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %a = func.call @ldd(%sosd, %k) : (!llvm.ptr, i64) -> f64
      %b = func.call @ldd(%soss, %k) : (!llvm.ptr, i64) -> f64
      %eq = arith.cmpf oeq, %a, %b : f64
      %acc1 = arith.andi %acc, %eq : i1
      scf.yield %acc1 : i1
    }
    cf.cond_br %same_sos, ^carry, ^ret(%einval : i64)
  ^carry:
    %csf = arith.sitofp %cs : i64 to f64
    scf.for %c = %c0 to %cd step %c1 : i64 {
      scf.for %i = %c0 to %pd step %c1 : i64 {
        %di0 = arith.muli %c, %pd : i64
        %di = arith.addi %di0, %i : i64
        // Same layout: channel c; mono source: its only channel; mono
        // destination (from several): the mean over the source channels.
        %v = scf.if %same -> (f64) {
          %x = func.call @ldd(%ss, %di) : (!llvm.ptr, i64) -> f64
          scf.yield %x : f64
        } else {
          %v1 = scf.if %smono -> (f64) {
            %x = func.call @ldd(%ss, %i) : (!llvm.ptr, i64) -> f64
            scf.yield %x : f64
          } else {
            %zero = arith.constant 0.0 : f64
            %sum = scf.for %k = %c0 to %cs step %c1 iter_args(%a = %zero) -> (f64) : i64 {
              %si0 = arith.muli %k, %pd : i64
              %si = arith.addi %si0, %i : i64
              %x = func.call @ldd(%ss, %si) : (!llvm.ptr, i64) -> f64
              %a1 = arith.addf %a, %x : f64
              scf.yield %a1 : f64
            }
            %mean = arith.divf %sum, %csf : f64
            scf.yield %mean : f64
          }
          scf.yield %v1 : f64
        }
        func.call @std(%sd, %di, %v) : (!llvm.ptr, i64, f64) -> ()
      }
    }
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
