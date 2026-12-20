// Vector audio kernels (guest/media/audio.mlir) against the scalar loops
// they replaced, kept here as references.
//   test_audio_simd_exact  au_mix_sum (in place, dst = a),
//       au_stereo_s16, au_to_s16 (each with its clip count) and au_fir_run (2 channels, 13 taps, blocks of 1, 7, 300 and
//       41 frames so the history, the 8-output tiles and the scalar tail
//       all run) are bitwise equal to the references on pseudo-random
//       input, every length from 0 to 19 included for the masked tails.
//   test_audio_resampler_rounding  44.1 -> 48 kHz mono (quality 5) over
//       1000 frames of pseudo-random input: every output, two 8-lane sums
//       over the table phases kp and kp + 1 blended by (1 - a, a) and
//       reduced by a 3-level tree, is within (T/8 + 5) u S of the exact
//       (f64) value, S = sum (|(1 - a) P_kp| + |a P_kp+1|) |x|, u = 2^-24
//       (lane chains of T/8 products, two blend roundings and the tree;
//       Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed.,
//       section 4.2), and prints the worst error of the vector kernel and
//       of the sequential f32 sums in units of u S.
//   test_audio_simd_bench  prints TSC cycles per sample (per output frame
//       for the resampler), best of 5 runs, reference then vector:
//         bench: audio mix X.XX -> Y.YY cycles/sample
//       for mix, to_s16, fir (2 channels x 16 taps, 4800 frames) and the
//       resampler (T taps, 4800 outputs).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @au_mix_sum(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32)
  llvm.func @au_stereo_s16(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_to_s16(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_fir_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @au_fir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_resampler_new(i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_resampler_run(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @au_resampler_taps(!llvm.ptr) -> i64
  llvm.func @au_resampler_ratio(!llvm.ptr) -> i64

  llvm.mlir.global internal constant @m_bench("bench: audio \00")
  llvm.mlir.global internal constant @m_mix("mix \00")
  llvm.mlir.global internal constant @m_s16("to_s16 \00")
  llvm.mlir.global internal constant @m_fir("fir \00")
  llvm.mlir.global internal constant @m_rs("resampler \00")
  llvm.mlir.global internal constant @m_arrow(" -> \00")
  llvm.mlir.global internal constant @m_sample(" cycles/sample\0A\00")
  llvm.mlir.global internal constant @m_frame(" cycles/output frame\0A\00")
  llvm.mlir.global internal constant @m_round("audio: resampler rounding (units of u S): taps \00")
  llvm.mlir.global internal constant @m_vec(", vector \00")
  llvm.mlir.global internal constant @m_seq(", sequential \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")

  //===-- helpers -------------------------------------------------------===//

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
  // n pseudo-random f32 in [-amp, amp) (64-bit LCG, Knuth MMIX constants).
  func.func private @noise(%b: !llvm.ptr, %n: i64, %seed: i64, %amp: f32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %half = arith.constant 8388608 : i64
    %scale = arith.constant 1.1920928955078125e-07 : f32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %h = arith.shrui %x2, %c40 : i64
      %s = arith.subi %h, %half : i64
      %f = arith.sitofp %s : i64 to f32
      %u = arith.mulf %f, %scale : f32
      %v = arith.mulf %u, %amp : f32
      func.call @stf(%b, %i, %v) : (!llvm.ptr, i64, f32) -> ()
      scf.yield %x2 : i64
    }
    return
  }
  func.func private @same(%a: !llvm.ptr, %b: !llvm.ptr, %bytes: i64) -> i1 {
    %c0 = arith.constant 0 : i32
    %d = llvm.call @memcmp(%a, %b, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %r = arith.cmpi eq, %d, %c0 : i32
    return %r : i1
  }
  // v / 100 with two decimals.
  func.func private @put_cents(%v: i64) {
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c48 = arith.constant 48 : i64
    %q = arith.divui %v, %c100 : i64
    %r = arith.remui %v, %c100 : i64
    llvm.call @putu64(%q) : (i64) -> ()
    %dot = arith.constant 46 : i8
    llvm.call @putc(%dot) : (i8) -> ()
    %t = arith.divui %r, %c10 : i64
    %o = arith.remui %r, %c10 : i64
    %t48 = arith.addi %t, %c48 : i64
    %o48 = arith.addi %o, %c48 : i64
    %t8 = arith.trunci %t48 : i64 to i8
    %o8 = arith.trunci %o48 : i64 to i8
    llvm.call @putc(%t8) : (i8) -> ()
    llvm.call @putc(%o8) : (i8) -> ()
    return
  }
  // "bench: audio <name>ref -> vec <unit>" with 100 x cycles per item.
  func.func private @report(%name: !llvm.ptr, %ref: i64, %vec: i64, %items: i64, %unit: !llvm.ptr) {
    %c100 = arith.constant 100 : i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %r100 = arith.muli %ref, %c100 : i64
    %rc = arith.divui %r100, %items : i64
    func.call @put_cents(%rc) : (i64) -> ()
    %ma = llvm.mlir.addressof @m_arrow : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    %v100 = arith.muli %vec, %c100 : i64
    %vc = arith.divui %v100, %items : i64
    func.call @put_cents(%vc) : (i64) -> ()
    llvm.call @puts(%unit) : (!llvm.ptr) -> ()
    return
  }

  //===-- scalar references (the loops audio.mlir had before) -----------===//

  func.func private @ref_mix_sum(%dst: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %n: i64, %g: f32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %x = func.call @ldf(%a, %i) : (!llvm.ptr, i64) -> f32
      %y = func.call @ldf(%b, %i) : (!llvm.ptr, i64) -> f32
      %gy = arith.mulf %y, %g : f32
      %s = arith.addf %x, %gy : f32
      func.call @stf(%dst, %i, %s) : (!llvm.ptr, i64, f32) -> ()
    }
    return
  }

  // Mono to interleaved stereo, frame by frame.
  func.func private @ref_stereo(%in: !llvm.ptr, %out: !llvm.ptr, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    scf.for %i = %c0 to %frames step %c1 : i64 {
      %x = func.call @ldf(%in, %i) : (!llvm.ptr, i64) -> f32
      %l = arith.muli %i, %c2 : i64
      %r = arith.addi %l, %c1 : i64
      func.call @stf(%out, %l, %x) : (!llvm.ptr, i64, f32) -> ()
      func.call @stf(%out, %r, %x) : (!llvm.ptr, i64, f32) -> ()
    }
    return
  }

  func.func private @ref_to_s16(%src: !llvm.ptr, %dst: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %full = arith.constant 32768.0 : f32
    %hi = arith.constant 32767.0 : f32
    %lo = arith.constant -32768.0 : f32
    %zero = arith.constant 0.0 : f32
    %half = arith.constant 0.5 : f32
    %nhalf = arith.constant -0.5 : f32
    %clipped = scf.for %i = %c0 to %n step %c1 iter_args(%cl = %c0) -> (i64) : i64 {
      %x = func.call @ldf(%src, %i) : (!llvm.ptr, i64) -> f32
      %v = arith.mulf %x, %full : f32
      %pos = arith.cmpf oge, %v, %zero : f32
      %rd = arith.select %pos, %half, %nhalf : f32
      %vr = arith.addf %v, %rd : f32
      %over = arith.cmpf ogt, %vr, %hi : f32
      %under = arith.cmpf olt, %vr, %lo : f32
      %c1v = arith.select %over, %hi, %vr : f32
      %c2v = arith.select %under, %lo, %c1v : f32
      %s = arith.fptosi %c2v : f32 to i16
      %dp = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %s, %dp : i16, !llvm.ptr
      %clip = arith.ori %over, %under : i1
      %inc = arith.extui %clip : i1 to i64
      %cl1 = arith.addi %cl, %inc : i64
      scf.yield %cl1 : i64
    }
    return %clipped : i64
  }

  // The frame-by-frame direct form on a node from au_fir_new (taps, then
  // the history of ntaps - 1 frames, after the header).
  func.func private @ref_fir_run(%f: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %zero = arith.constant 0.0 : f32
    %nt = layout.load %f, @au_fir::@ntaps : !llvm.ptr -> i64
    %ch = layout.load %f, @au_fir::@channels : !llvm.ptr -> i64
    %taps_off = layout.size @au_fir
    %taps = llvm.getelementptr %f[%taps_off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hist = llvm.getelementptr %taps[%nt] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %h = arith.subi %nt, %c1 : i64
    scf.for %j = %c0 to %frames step %c1 : i64 {
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %acc = scf.for %k = %c0 to %nt step %c1 iter_args(%a = %zero) -> (f32) : i64 {
          %t = func.call @ldf(%taps, %k) : (!llvm.ptr, i64) -> f32
          %src = arith.subi %j, %k : i64
          %old = arith.cmpi slt, %src, %c0 : i64
          %x = scf.if %old -> (f32) {
            %hi = arith.addi %h, %src : i64
            %hi2 = arith.muli %hi, %ch : i64
            %hi3 = arith.addi %hi2, %c : i64
            %v = func.call @ldf(%hist, %hi3) : (!llvm.ptr, i64) -> f32
            scf.yield %v : f32
          } else {
            %ii = arith.muli %src, %ch : i64
            %ii2 = arith.addi %ii, %c : i64
            %v = func.call @ldf(%in, %ii2) : (!llvm.ptr, i64) -> f32
            scf.yield %v : f32
          }
          %tx = arith.mulf %t, %x : f32
          %a1 = arith.addf %a, %tx : f32
          scf.yield %a1 : f32
        }
        %oi = arith.muli %j, %ch : i64
        %oi2 = arith.addi %oi, %c : i64
        func.call @stf(%out, %oi2, %acc) : (!llvm.ptr, i64, f32) -> ()
      }
    }
    %fb = arith.muli %ch, %c4 : i64
    %many = arith.cmpi uge, %frames, %h : i64
    scf.if %many {
      %s0 = arith.subi %frames, %h : i64
      %s1 = arith.muli %s0, %ch : i64
      %src = llvm.getelementptr %in[%s1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %hb = arith.muli %h, %fb : i64
      %cp = llvm.call @memcpy(%hist, %src, %hb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      // Shift the kept history down frame by frame (overlapping copy).
      %keep = arith.subi %h, %frames : i64
      %ks = arith.muli %keep, %ch : i64
      %so = arith.muli %frames, %ch : i64
      scf.for %i = %c0 to %ks step %c1 : i64 {
        %si = arith.addi %i, %so : i64
        %v = func.call @ldf(%hist, %si) : (!llvm.ptr, i64) -> f32
        func.call @stf(%hist, %i, %v) : (!llvm.ptr, i64, f32) -> ()
      }
      %dst = llvm.getelementptr %hist[%ks] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %nb = arith.muli %frames, %fb : i64
      %cp = llvm.call @memcpy(%dst, %in, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // The resampler's outputs for one block x of nin mono frames fed to a
  // fresh node (T - 1 zero frames, then x), from the node's phase table:
  // output k at position n + frac / den interpolates phases kp and kp + 1
  // with weight a (the f32 values the kernel uses, b = 1 - a); per output
  // the f64 value b sum P_kp x + a sum P_kp+1 x of the exact products
  // (exact) and sum (|b P_kp| + |a P_kp+1|) |x| in f64 (mag).  Returns the
  // output count.
  func.func private @rs_position(%r: !llvm.ptr, %frac: i64) -> (i64, f32, f32) {
    %c1 = arith.constant 1 : i64
    %one = arith.constant 1.0 : f32
    %np = layout.load %r, @au_resampler::@np : !llvm.ptr -> i64
    %pscale = layout.load %r, @au_resampler::@pscale : !llvm.ptr -> f64
    %ff = arith.sitofp %frac : i64 to f64
    %phi = arith.mulf %ff, %pscale : f64
    %kp0 = arith.fptosi %phi : f64 to i64
    %npm1 = arith.subi %np, %c1 : i64
    %kp = arith.minsi %kp0, %npm1 : i64
    %kpf = arith.sitofp %kp : i64 to f64
    %ad = arith.subf %phi, %kpf : f64
    %a = arith.truncf %ad : f64 to f32
    %b = arith.subf %one, %a : f32
    return %kp, %a, %b : i64, f32, f32
  }

  // x[h - (T - 1)] for history index h (zero before the block).
  func.func private @rs_input(%x: !llvm.ptr, %h: i64, %tm1: i64) -> f32 {
    %c0 = arith.constant 0 : i64
    %zf = arith.constant 0.0 : f32
    %xi = arith.subi %h, %tm1 : i64
    %neg = arith.cmpi slt, %xi, %c0 : i64
    %v = scf.if %neg -> (f32) {
      scf.yield %zf : f32
    } else {
      %xv = func.call @ldf(%x, %xi) : (!llvm.ptr, i64) -> f32
      scf.yield %xv : f32
    }
    return %v : f32
  }

  func.func private @ref_resample(%r: !llvm.ptr, %x: !llvm.ptr, %nin: i64, %exact: !llvm.ptr, %mag: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zd = arith.constant 0.0 : f64
    %t = layout.load %r, @au_resampler::@taps : !llvm.ptr -> i64
    %half = layout.load %r, @au_resampler::@half : !llvm.ptr -> i64
    %si = layout.load %r, @au_resampler::@step_i : !llvm.ptr -> i64
    %sf = layout.load %r, @au_resampler::@step_f : !llvm.ptr -> i64
    %den = layout.load %r, @au_resampler::@den : !llvm.ptr -> i64
    %off = layout.size @au_resampler
    %coef = llvm.getelementptr %r[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tm1 = arith.subi %t, %c1 : i64
    %fill = arith.addi %tm1, %nin : i64
    %hm1 = arith.subi %half, %c1 : i64
    %res:3 = scf.while (%k = %c0, %n = %hm1, %fr = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %last = arith.addi %n, %half : i64
      %ready = arith.cmpi slt, %last, %fill : i64
      scf.condition(%ready) %k, %n, %fr : i64, i64, i64
    } do {
    ^bb0(%k1: i64, %n1: i64, %f1: i64):
      %kp, %a, %b = func.call @rs_position(%r, %f1) : (!llvm.ptr, i64) -> (i64, f32, f32)
      %ad = arith.extf %a : f32 to f64
      %bd = arith.extf %b : f32 to f64
      %c0b = arith.muli %kp, %t : i64
      %c1b = arith.addi %c0b, %t : i64
      %first = arith.subi %n1, %hm1 : i64
      %acc:3 = scf.for %i = %c0 to %t step %c1 iter_args(%e0 = %zd, %e1 = %zd, %m = %zd) -> (f64, f64, f64) : i64 {
        %i0 = arith.addi %c0b, %i : i64
        %i1 = arith.addi %c1b, %i : i64
        %h0 = func.call @ldf(%coef, %i0) : (!llvm.ptr, i64) -> f32
        %h1 = func.call @ldf(%coef, %i1) : (!llvm.ptr, i64) -> f32
        %hi = arith.addi %first, %i : i64
        %v = func.call @rs_input(%x, %hi, %tm1) : (!llvm.ptr, i64, i64) -> f32
        %h0d = arith.extf %h0 : f32 to f64
        %h1d = arith.extf %h1 : f32 to f64
        %vd = arith.extf %v : f32 to f64
        %p0 = arith.mulf %h0d, %vd : f64
        %p1 = arith.mulf %h1d, %vd : f64
        %e0n = arith.addf %e0, %p0 : f64
        %e1n = arith.addf %e1, %p1 : f64
        %q0 = arith.mulf %p0, %bd : f64
        %q1 = arith.mulf %p1, %ad : f64
        %aq0 = math.absf %q0 : f64
        %aq1 = math.absf %q1 : f64
        %aq = arith.addf %aq0, %aq1 : f64
        %mn = arith.addf %m, %aq : f64
        scf.yield %e0n, %e1n, %mn : f64, f64, f64
      }
      %w0 = arith.mulf %acc#0, %bd : f64
      %w1 = arith.mulf %acc#1, %ad : f64
      %ex = arith.addf %w0, %w1 : f64
      %ep = llvm.getelementptr %exact[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %ex, %ep : f64, !llvm.ptr
      %mp = llvm.getelementptr %mag[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %acc#2, %mp : f64, !llvm.ptr
      %f2 = arith.addi %f1, %sf : i64
      %wrap = arith.cmpi uge, %f2, %den : i64
      %f3 = arith.subi %f2, %den : i64
      %f4 = arith.select %wrap, %f3, %f2 : i64
      %inc = arith.select %wrap, %c1, %c0 : i64
      %n2 = arith.addi %n1, %si : i64
      %n3 = arith.addi %n2, %inc : i64
      %k2 = arith.addi %k1, %c1 : i64
      scf.yield %k2, %n3, %f4 : i64, i64, i64
    }
    return %res#0 : i64
  }

  // The same outputs with each phase's taps summed sequentially in f32,
  // then blended: the kernel's arithmetic before vectorisation.
  func.func private @seq_resample(%r: !llvm.ptr, %x: !llvm.ptr, %nin: i64, %seq: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zf = arith.constant 0.0 : f32
    %t = layout.load %r, @au_resampler::@taps : !llvm.ptr -> i64
    %half = layout.load %r, @au_resampler::@half : !llvm.ptr -> i64
    %si = layout.load %r, @au_resampler::@step_i : !llvm.ptr -> i64
    %sf = layout.load %r, @au_resampler::@step_f : !llvm.ptr -> i64
    %den = layout.load %r, @au_resampler::@den : !llvm.ptr -> i64
    %off = layout.size @au_resampler
    %coef = llvm.getelementptr %r[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tm1 = arith.subi %t, %c1 : i64
    %fill = arith.addi %tm1, %nin : i64
    %hm1 = arith.subi %half, %c1 : i64
    %res:3 = scf.while (%k = %c0, %n = %hm1, %fr = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %last = arith.addi %n, %half : i64
      %ready = arith.cmpi slt, %last, %fill : i64
      scf.condition(%ready) %k, %n, %fr : i64, i64, i64
    } do {
    ^bb0(%k1: i64, %n1: i64, %f1: i64):
      %kp, %a, %b = func.call @rs_position(%r, %f1) : (!llvm.ptr, i64) -> (i64, f32, f32)
      %c0b = arith.muli %kp, %t : i64
      %c1b = arith.addi %c0b, %t : i64
      %first = arith.subi %n1, %hm1 : i64
      %acc:2 = scf.for %i = %c0 to %t step %c1 iter_args(%s0 = %zf, %s1 = %zf) -> (f32, f32) : i64 {
        %i0 = arith.addi %c0b, %i : i64
        %i1 = arith.addi %c1b, %i : i64
        %h0 = func.call @ldf(%coef, %i0) : (!llvm.ptr, i64) -> f32
        %h1 = func.call @ldf(%coef, %i1) : (!llvm.ptr, i64) -> f32
        %hi = arith.addi %first, %i : i64
        %v = func.call @rs_input(%x, %hi, %tm1) : (!llvm.ptr, i64, i64) -> f32
        %p0 = arith.mulf %h0, %v : f32
        %p1 = arith.mulf %h1, %v : f32
        %s0n = arith.addf %s0, %p0 : f32
        %s1n = arith.addf %s1, %p1 : f32
        scf.yield %s0n, %s1n : f32, f32
      }
      %w0 = arith.mulf %acc#0, %b : f32
      %w1 = arith.mulf %acc#1, %a : f32
      %y = arith.addf %w0, %w1 : f32
      func.call @stf(%seq, %k1, %y) : (!llvm.ptr, i64, f32) -> ()
      %f2 = arith.addi %f1, %sf : i64
      %wrap = arith.cmpi uge, %f2, %den : i64
      %f3 = arith.subi %f2, %den : i64
      %f4 = arith.select %wrap, %f3, %f2 : i64
      %inc = arith.select %wrap, %c1, %c0 : i64
      %n2 = arith.addi %n1, %si : i64
      %n3 = arith.addi %n2, %inc : i64
      %k2 = arith.addi %k1, %c1 : i64
      scf.yield %k2, %n3, %f4 : i64, i64, i64
    }
    return %res#0 : i64
  }

  //===-- exactness -----------------------------------------------------===//

  // Every length 0..19 at offset 3 of fresh noise: mix, mix to S16, mono
  // to stereo S16, to_s16.
  func.func private @elementwise(%acc0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %cap = arith.constant 4096 : i64
    %g = arith.constant 0.7071 : f32
    %amp = arith.constant 1.25 : f32
    %src = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %d1 = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %d2 = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %s1 = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %s2 = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %t1 = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %r = scf.for %len = %c0 to %c20 step %c1 iter_args(%acc = %acc0) -> (i64) : i64 {
      %seed = arith.addi %len, %c5 : i64
      func.call @noise(%src, %c32, %seed, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
      %seed2 = arith.addi %seed, %c20 : i64
      func.call @noise(%d1, %c32, %seed2, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
      func.call @noise(%d2, %c32, %seed2, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
      %sp = llvm.getelementptr %src[3] : (!llvm.ptr) -> !llvm.ptr, f32
      %p1 = llvm.getelementptr %d1[3] : (!llvm.ptr) -> !llvm.ptr, f32
      %p2 = llvm.getelementptr %d2[3] : (!llvm.ptr) -> !llvm.ptr, f32
      // mix in place (dst = a): only [3, 3 + len) may change.
      func.call @ref_mix_sum(%p1, %p1, %sp, %len, %g) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> ()
      llvm.call @au_mix_sum(%p2, %p2, %sp, %len, %g) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> ()
      %b128 = arith.constant 128 : i64
      %m = func.call @same(%d1, %d2, %b128) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %a1 = func.call @t_expect(%acc, %m, %c1) : (i64, i1, i64) -> i64
      // mono to stereo S16 against interleave, then to_s16.
      %bz = arith.constant 256 : i64
      %zz = llvm.call @memcpy(%s2, %s1, %bz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %w1 = llvm.getelementptr %s1[3] : (!llvm.ptr) -> !llvm.ptr, i16
      %w2 = llvm.getelementptr %s2[3] : (!llvm.ptr) -> !llvm.ptr, i16
      %len2 = arith.muli %len, %c2 : i64
      func.call @ref_stereo(%sp, %t1, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %h1 = func.call @ref_to_s16(%t1, %w1, %len2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %h2 = llvm.call @au_stereo_s16(%w2, %sp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %hs = func.call @same(%s1, %s2, %bz) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %hh = arith.cmpi eq, %h1, %h2 : i64
      %hok = arith.andi %hs, %hh : i1
      %a2b = func.call @t_expect(%a1, %hok, %c4) : (i64, i1, i64) -> i64
      // to_s16 into buffers that start equal
      %b64 = arith.constant 64 : i64
      %z = llvm.call @memcpy(%s2, %s1, %b64) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %q1 = llvm.getelementptr %s1[3] : (!llvm.ptr) -> !llvm.ptr, i16
      %q2 = llvm.getelementptr %s2[3] : (!llvm.ptr) -> !llvm.ptr, i16
      %k1 = func.call @ref_to_s16(%sp, %q1, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %k2 = llvm.call @au_to_s16(%sp, %q2, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ss = func.call @same(%s1, %s2, %b64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %kk = arith.cmpi eq, %k1, %k2 : i64
      %ok = arith.andi %ss, %kk : i1
      %a3 = func.call @t_expect(%a2b, %ok, %c3) : (i64, i1, i64) -> i64
      scf.yield %a3 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%d1) : (!llvm.ptr) -> ()
    llvm.call @free(%d2) : (!llvm.ptr) -> ()
    llvm.call @free(%s1) : (!llvm.ptr) -> ()
    llvm.call @free(%s2) : (!llvm.ptr) -> ()
    llvm.call @free(%t1) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // A stereo 13-tap FIR fed blocks of 1, 7, 300 and 41 frames: every block
  // and the carried history equal the reference's.
  func.func private @fir_blocks(%acc0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c13 = arith.constant 13 : i64
    %amp = arith.constant 1.0 : f32
    %seed = arith.constant 77 : i64
    %tb = arith.constant 52 : i64
    %tp = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    func.call @noise(%tp, %c13, %seed, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
    %fa = llvm.call @au_fir_new(%tp, %c13, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %fb = llvm.call @au_fir_new(%tp, %c13, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %nin = arith.constant 349 : i64
    %ns = arith.muli %nin, %c2 : i64
    %bytes = arith.muli %ns, %c4 : i64
    %in = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %oa = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %ob = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %seed2 = arith.constant 91 : i64
    func.call @noise(%in, %ns, %seed2, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
    %blocks = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %b0 = arith.constant 1 : i64
    %b1 = arith.constant 7 : i64
    %b2 = arith.constant 300 : i64
    %b3 = arith.constant 41 : i64
    %bp1 = llvm.getelementptr %blocks[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %bp2 = llvm.getelementptr %blocks[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %bp3 = llvm.getelementptr %blocks[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %b0, %blocks : i64, !llvm.ptr
    llvm.store %b1, %bp1 : i64, !llvm.ptr
    llvm.store %b2, %bp2 : i64, !llvm.ptr
    llvm.store %b3, %bp3 : i64, !llvm.ptr
    %done = scf.for %b = %c0 to %c4 step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
      %bpp = llvm.getelementptr %blocks[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %fr = llvm.load %bpp : !llvm.ptr -> i64
      %so = arith.muli %pos, %c2 : i64
      %ip = llvm.getelementptr %in[%so] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %pa = llvm.getelementptr %oa[%so] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %pb = llvm.getelementptr %ob[%so] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      func.call @ref_fir_run(%fa, %ip, %pa, %fr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @au_fir_run(%fb, %ip, %pb, %fr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %np = arith.addi %pos, %fr : i64
      scf.yield %np : i64
    }
    %eq = func.call @same(%oa, %ob, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r = func.call @t_expect(%acc0, %eq, %c6) : (i64, i1, i64) -> i64
    llvm.call @free(%tp) : (!llvm.ptr) -> ()
    llvm.call @free(%fa) : (!llvm.ptr) -> ()
    llvm.call @free(%fb) : (!llvm.ptr) -> ()
    llvm.call @free(%in) : (!llvm.ptr) -> ()
    llvm.call @free(%oa) : (!llvm.ptr) -> ()
    llvm.call @free(%ob) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_audio_simd_exact() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %e = func.call @elementwise(%c0) : (i64) -> i64
    %r = func.call @fir_blocks(%e) : (i64) -> i64
    return %r : i64
  }

  //===-- resampler rounding --------------------------------------------===//

  // Worst |y - exact| / (u mag) over n outputs, times 100.
  func.func private @worst(%y: !llvm.ptr, %exact: !llvm.ptr, %mag: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zd = arith.constant 0.0 : f64
    %u = arith.constant 5.9604644775390625e-08 : f64
    %hundred = arith.constant 100.0 : f64
    %w = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %zd) -> (f64) : i64 {
      %yv = func.call @ldf(%y, %k) : (!llvm.ptr, i64) -> f32
      %yd = arith.extf %yv : f32 to f64
      %ep = llvm.getelementptr %exact[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %ev = llvm.load %ep : !llvm.ptr -> f64
      %mp = llvm.getelementptr %mag[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %mv = llvm.load %mp : !llvm.ptr -> f64
      %d = arith.subf %yd, %ev : f64
      %ad = math.absf %d : f64
      %um = arith.mulf %u, %mv : f64
      %pos = arith.cmpf ogt, %um, %zd : f64
      %q = arith.divf %ad, %um : f64
      %qv = arith.select %pos, %q, %zd : f64
      %m = arith.maximumf %acc, %qv : f64
      scf.yield %m : f64
    }
    %w100 = arith.mulf %w, %hundred : f64
    %r = arith.fptosi %w100 : f64 to i64
    return %r : i64
  }

  func.func @test_audio_resampler_rounding() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %in_hz = arith.constant 44100 : i64
    %out_hz = arith.constant 48000 : i64
    %nin = arith.constant 1000 : i64
    %amp = arith.constant 1.0 : f32
    %seed = arith.constant 4242 : i64
    %q5 = arith.constant 5 : i64
    %r = llvm.call @au_resampler_new(%in_hz, %out_hz, %c1, %nin, %q5) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %t = llvm.call @au_resampler_taps(%r) : (!llvm.ptr) -> i64
    %ib = arith.muli %nin, %c4 : i64
    %x = llvm.call @alloc_zeroed(%ib) : (i64) -> !llvm.ptr
    func.call @noise(%x, %nin, %seed, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
    %cap = arith.constant 2000 : i64
    %ob = arith.muli %cap, %c4 : i64
    %db = arith.muli %cap, %c8 : i64
    %y = llvm.call @alloc_zeroed(%ob) : (i64) -> !llvm.ptr
    %seq = llvm.call @alloc_zeroed(%ob) : (i64) -> !llvm.ptr
    %exact = llvm.call @alloc_zeroed(%db) : (i64) -> !llvm.ptr
    %mag = llvm.call @alloc_zeroed(%db) : (i64) -> !llvm.ptr
    %nref = func.call @ref_resample(%r, %x, %nin, %exact, %mag) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %nseq = func.call @seq_resample(%r, %x, %nin, %seq) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ny = llvm.call @au_resampler_run(%r, %x, %nin, %y, %cap) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %t8 = arith.remui %t, %c8 : i64
    %whole = arith.cmpi eq, %t8, %c0 : i64
    %same_r = arith.cmpi eq, %nref, %ny : i64
    %same_s = arith.cmpi eq, %nseq, %ny : i64
    %same_n = arith.andi %same_r, %same_s : i1
    %some = arith.cmpi sgt, %ny, %c100 : i64
    %ok0 = arith.andi %whole, %same_n : i1
    %ok1 = arith.andi %ok0, %some : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %wv = func.call @worst(%y, %exact, %mag, %ny) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ws = func.call @worst(%seq, %exact, %mag, %ny) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    // Bound (T/8 + 5) u S, in hundredths.
    %lanes = arith.divui %t, %c8 : i64
    %c5 = arith.constant 5 : i64
    %b0 = arith.addi %lanes, %c5 : i64
    %bound = arith.muli %b0, %c100 : i64
    %within = arith.cmpi sle, %wv, %bound : i64
    %e2 = func.call @t_expect(%e1, %within, %c2) : (i64, i1, i64) -> i64
    %m = llvm.mlir.addressof @m_round : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t) : (i64) -> ()
    %mv = llvm.mlir.addressof @m_vec : !llvm.ptr
    llvm.call @puts(%mv) : (!llvm.ptr) -> ()
    func.call @put_cents(%wv) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_seq : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    func.call @put_cents(%ws) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    llvm.call @free(%y) : (!llvm.ptr) -> ()
    llvm.call @free(%seq) : (!llvm.ptr) -> ()
    llvm.call @free(%exact) : (!llvm.ptr) -> ()
    llvm.call @free(%mag) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  //===-- benchmark -----------------------------------------------------===//

  func.func @test_audio_simd_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %max = arith.constant 9223372036854775807 : i64
    %g = arith.constant 0.5 : f32
    %amp = arith.constant 1.1 : f32
    %n = arith.constant 9600 : i64
    %nb = arith.constant 38400 : i64
    %src = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %s16 = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %seed = arith.constant 3 : i64
    func.call @noise(%src, %n, %seed, %amp) : (!llvm.ptr, i64, i64, f32) -> ()
    // mix
    %mix:2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%br = %max, %bv = %max) -> (i64, i64) : i64 {
      %t0 = native.rdtsc
      func.call @ref_mix_sum(%dst, %dst, %src, %n, %g) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> ()
      %t1 = native.rdtsc
      llvm.call @au_mix_sum(%dst, %dst, %src, %n, %g) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> ()
      %t2 = native.rdtsc
      %dr = arith.subi %t1, %t0 : i64
      %dv = arith.subi %t2, %t1 : i64
      %br1 = arith.minui %br, %dr : i64
      %bv1 = arith.minui %bv, %dv : i64
      scf.yield %br1, %bv1 : i64, i64
    }
    %mm = llvm.mlir.addressof @m_mix : !llvm.ptr
    %us = llvm.mlir.addressof @m_sample : !llvm.ptr
    func.call @report(%mm, %mix#0, %mix#1, %n, %us) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    // to_s16
    %cv:2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%br = %max, %bv = %max) -> (i64, i64) : i64 {
      %t0 = native.rdtsc
      %k0 = func.call @ref_to_s16(%src, %s16, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %t1 = native.rdtsc
      %k1 = llvm.call @au_to_s16(%src, %s16, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %t2 = native.rdtsc
      %dr = arith.subi %t1, %t0 : i64
      %dv = arith.subi %t2, %t1 : i64
      %br1 = arith.minui %br, %dr : i64
      %bv1 = arith.minui %bv, %dv : i64
      scf.yield %br1, %bv1 : i64, i64
    }
    %ms = llvm.mlir.addressof @m_s16 : !llvm.ptr
    func.call @report(%ms, %cv#0, %cv#1, %n, %us) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    // fir: 2 channels x 16 taps over 4800 frames
    %tb = arith.constant 64 : i64
    %tp = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    %tseed = arith.constant 11 : i64
    %one = arith.constant 0.25 : f32
    func.call @noise(%tp, %c16, %tseed, %one) : (!llvm.ptr, i64, i64, f32) -> ()
    %fa = llvm.call @au_fir_new(%tp, %c16, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %fb = llvm.call @au_fir_new(%tp, %c16, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %frames = arith.constant 4800 : i64
    %fir:2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%br = %max, %bv = %max) -> (i64, i64) : i64 {
      %t0 = native.rdtsc
      func.call @ref_fir_run(%fa, %src, %out, %frames) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %t1 = native.rdtsc
      llvm.call @au_fir_run(%fb, %src, %dst, %frames) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %t2 = native.rdtsc
      %dr = arith.subi %t1, %t0 : i64
      %dv = arith.subi %t2, %t1 : i64
      %br1 = arith.minui %br, %dr : i64
      %bv1 = arith.minui %bv, %dv : i64
      scf.yield %br1, %bv1 : i64, i64
    }
    %fbytes = arith.muli %n, %c4 : i64
    %fsame = func.call @same(%out, %dst, %fbytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e1 = func.call @t_expect(%c0, %fsame, %c1) : (i64, i1, i64) -> i64
    %mf = llvm.mlir.addressof @m_fir : !llvm.ptr
    func.call @report(%mf, %fir#0, %fir#1, %n, %us) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    // resampler: 44.1 -> 48 kHz mono, 10 blocks of 441 frames (4800
    // outputs) against the sequential sums over the same 4410 frames.
    %in_hz = arith.constant 44100 : i64
    %out_hz = arith.constant 48000 : i64
    %blk = arith.constant 441 : i64
    %nin = arith.constant 4410 : i64
    %q5 = arith.constant 5 : i64
    %rs0 = llvm.call @au_resampler_new(%in_hz, %out_hz, %c1, %nin, %q5) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %rsv:3 = scf.for %i = %c0 to %c5 step %c1 iter_args(%br = %max, %bv = %max, %cnt = %c0) -> (i64, i64, i64) : i64 {
      %rs = llvm.call @au_resampler_new(%in_hz, %out_hz, %c1, %blk, %q5) : (i64, i64, i64, i64, i64) -> !llvm.ptr
      %t0 = native.rdtsc
      %nr = func.call @seq_resample(%rs0, %src, %nin, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t1 = native.rdtsc
      %nv = scf.for %b = %c0 to %c10 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %io = arith.muli %b, %blk : i64
        %ip = llvm.getelementptr %src[%io] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %op = llvm.getelementptr %dst[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %room = arith.constant 480 : i64
        %got = llvm.call @au_resampler_run(%rs, %ip, %blk, %op, %room) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %k1 = arith.addi %k, %got : i64
        scf.yield %k1 : i64
      }
      %t2 = native.rdtsc
      llvm.call @free(%rs) : (!llvm.ptr) -> ()
      %dr = arith.subi %t1, %t0 : i64
      %dv = arith.subi %t2, %t1 : i64
      %br1 = arith.minui %br, %dr : i64
      %bv1 = arith.minui %bv, %dv : i64
      scf.yield %br1, %bv1, %nv : i64, i64, i64
    }
    %outs = arith.constant 4800 : i64
    %rcount = arith.cmpi eq, %rsv#2, %outs : i64
    %e2 = func.call @t_expect(%e1, %rcount, %c2) : (i64, i1, i64) -> i64
    %mr = llvm.mlir.addressof @m_rs : !llvm.ptr
    %uf = llvm.mlir.addressof @m_frame : !llvm.ptr
    func.call @report(%mr, %rsv#0, %rsv#1, %outs, %uf) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    llvm.call @free(%rs0) : (!llvm.ptr) -> ()
    llvm.call @free(%fa) : (!llvm.ptr) -> ()
    llvm.call @free(%fb) : (!llvm.ptr) -> ()
    llvm.call @free(%tp) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%s16) : (!llvm.ptr) -> ()
    return %e2 : i64
  }
}
