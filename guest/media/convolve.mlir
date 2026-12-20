// Partitioned FFT convolution for long FIR filters (spec 18.2, 37.4),
// the tail of au_fir (media/audio.mlir) above the direct-form threshold.
//
// Zero-latency hybrid (W. G. Gardner, "Efficient convolution without
// input-output delay", JAES 43(3), 1995): taps [0, B) stay a direct-form
// FIR (au_fir's vectorised kernel), and taps [B, ntaps) are cut into P
// partitions of B taps convolved by uniformly partitioned overlap-save
// (UPOLS; F. Wefers, "Partitioned convolution algorithms for real-time
// auralization", PhD thesis, RWTH Aachen 2015, section 5.3).  Output block
// j (frames jB .. jB + B - 1) receives from partition k >= 1
//   IFFT( sum_{k=1..P} X_{j-k} H_k ) [B, 2B)
// where X_m is the 2B-point spectrum of input blocks m - 1 and m and H_k
// the spectrum of partition k zero-padded to 2B.  Every term uses input
// up to block j - 1 only, so the sum is computed at the boundary that
// completes block j - 1 and the tail is ready before block j starts: the
// FFT path's block latency B is hidden behind the direct head and the
// filter as a whole has none, for any split of the input into calls.
// Per block and channel: one forward and one inverse real FFT of 2B points
// (lib/math/fft.mlir, fft_r32 through a complex plan of length B) and P
// complex multiply-accumulates over the B + 1 bins in the frequency-domain
// delay line (the X_m of the last P blocks, a ring), 4 bins per
// vector<8xf32> step.  The spectra H_k are stored as (Re H, Re H) and
// (-Im H, Im H) lane pairs (bins 0 and B, packed together by fft_r32,
// as (H_0, H_B) and (0, 0)), so a MAC is two multiplies and a lane swap.
// Cost per frame and channel: B (head) + (2 FFT(2B) + 2B P) / B, i.e.
// O(B + log B + ntaps / B); B ~ 2 sqrt(ntaps) balances the head against
// the partitions.  Space 2B (2P + P channels + 1.5 channels + 3) f32.
//
//   au_conv_block(ntaps) -> B, or 0 when the direct form is cheaper
//       (ntaps < 256, measured below).  B minimises B + 4 ntaps / B (head
//       MACs against partition MACs) over the powers of two 64 .. 1024
//       below ntaps: about 2 sqrt(ntaps).
//   au_conv_bytes(ntail, B, channels) -> bytes of the state for a tail of
//       ntail taps
//   au_conv_init(mem, tail, ntail, B, channels) -> 0 | -EINVAL (no FFT
//       plan for B)   mem: au_conv_bytes zeroed bytes; tail = taps B ..
//       ntaps - 1 of the filter.  The P partition spectra are computed
//       as one work.parallel_reduce, each FFT in its own H_k slot: O(P B
//       log B) work, O(P B log B / CPUs + B log B) span.
//       Measured (test_audio_setup_par, 65536 taps, CPUS=1 vs 4) (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR, mean of 2 boots):
//       1.97 / 1.15 ms (1.7x).
//   au_conv_run(c, in, out, frames)   adds the tail's output for the next
//       frames (interleaved f32) to out
//
// Threshold, measured on the host build of the same IR (opt and llc
// -O2, AVX2), stereo, 4 calls of 4800 frames, best of 9, TSC cycles per
// output sample, direct -> hybrid: 128 taps 72 -> 120, 200 taps 126 ->
// 181, 256 taps 159 -> 101, 512 taps 386 -> 100, 1024 taps 1189 -> 179,
// 4800 taps 41693 -> 176 (a 4800-tap direct filter fed 4800-frame calls
// runs entirely in its scalar history loop); the crossover lies between
// 200 and 256 taps.
// Accuracy: the tail adds the rounding of two 2B-point f32 FFTs and the P
// MACs per output; guest/test/media/convolve_test.mlir bounds the RMS
// error against an f64 direct convolution (4800 taps) by 1e-6 of the
// output RMS.
// State: @au_conv (guest/layout/dsp.mlir), then H (P x 2 x 2B), the delay
// line (channels x P x 2B), the input windows (channels x 2B), the tails
// (channels x B) and 6B floats of work space.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @fft_r32(!llvm.ptr, !llvm.ptr, i64, i64) -> i64

  func.func private @fa(%b: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    return %p : !llvm.ptr
  }
  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = func.call @fa(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @stf(%b: !llvm.ptr, %i: i64, %v: f32) {
    %p = func.call @fa(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }

  func.func @au_conv_block(%ntaps: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %direct = arith.constant 256 : i64
    %max = arith.constant 9223372036854775807 : i64
    %few = arith.cmpi slt, %ntaps, %direct : i64
    cf.cond_br %few, ^ret(%c0 : i64), ^pick
  ^pick:
    %n4 = arith.muli %ntaps, %c4 : i64
    %best:2 = scf.for %k = %c6 to %c11 step %c1 iter_args(%bb = %c0, %bc = %max) -> (i64, i64) : i64 {
      %b = arith.shli %c1, %k : i64
      %q = arith.divui %n4, %b : i64
      %cost = arith.addi %b, %q : i64
      %below = arith.cmpi slt, %b, %ntaps : i64
      %better = arith.cmpi slt, %cost, %bc : i64
      %take = arith.andi %below, %better : i1
      %nb = arith.select %take, %b, %bb : i64
      %nc = arith.select %take, %cost, %bc : i64
      scf.yield %nb, %nc : i64, i64
    }
    cf.br ^ret(%best#0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Number of B-tap partitions of an ntail-tap tail.
  func.func private @parts(%ntail: i64, %b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %bm1 = arith.subi %b, %c1 : i64
    %t = arith.addi %ntail, %bm1 : i64
    %p = arith.divui %t, %b : i64
    return %p : i64
  }

  // Float offsets of the trailing arrays: H, delay line, windows, tails,
  // work (X, FFT scratch, accumulator).
  func.func private @offsets(%b: i64, %p: i64, %ch: i64) -> (i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %b2 = arith.muli %b, %c2 : i64
    %b4 = arith.muli %b, %c4 : i64
    %hsz = arith.muli %b4, %p : i64
    %fdl = arith.addi %c0, %hsz : i64
    %pc = arith.muli %p, %ch : i64
    %fsz = arith.muli %pc, %b2 : i64
    %win = arith.addi %fdl, %fsz : i64
    %wsz = arith.muli %ch, %b2 : i64
    %tail = arith.addi %win, %wsz : i64
    %tsz = arith.muli %ch, %b : i64
    %work = arith.addi %tail, %tsz : i64
    return %fdl, %win, %tail, %work, %c0 : i64, i64, i64, i64, i64
  }

  func.func @au_conv_bytes(%ntail: i64, %b: i64, %ch: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %p = func.call @parts(%ntail, %b) : (i64, i64) -> i64
    %fdl, %win, %tail, %work, %h = func.call @offsets(%b, %p, %ch) : (i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %b6 = arith.muli %b, %c6 : i64
    %floats = arith.addi %work, %b6 : i64
    %fb = arith.muli %floats, %c4 : i64
    %hdr = layout.size @au_conv
    %sz = arith.addi %hdr, %fb : i64
    return %sz : i64
  }

  func.func private @data(%c: !llvm.ptr) -> !llvm.ptr {
    %hdr = layout.size @au_conv
    %d = llvm.getelementptr %c[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %d : !llvm.ptr
  }

  func.func @au_conv_init(%c: !llvm.ptr, %taps: !llvm.ptr, %ntail: i64, %b: i64, %ch: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %zero = arith.constant 0.0 : f32
    %p = func.call @parts(%ntail, %b) : (i64, i64) -> i64
    layout.store %b, %c, @au_conv::@block : i64, !llvm.ptr
    layout.store %p, %c, @au_conv::@parts : i64, !llvm.ptr
    layout.store %ch, %c, @au_conv::@channels : i64, !llvm.ptr
    %d = func.call @data(%c) : (!llvm.ptr) -> !llvm.ptr
    %fdl, %win, %tail, %work, %h0 = func.call @offsets(%b, %p, %ch) : (i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %b2 = arith.muli %b, %c2 : i64
    %b4 = arith.muli %b, %c4 : i64
    %b2bytes = arith.muli %b2, %c4 : i64
    // Partitions are independent: one work.parallel_reduce over them,
    // each transforming in its own H_k slot (Re half as the data, the Im
    // half as fft_r32's work space, read before it is overwritten); the
    // result is the lowest status (0 or -EINVAL).
    %r = work.parallel_reduce minsi %c0 to %p {
    ^bb0(%k: i64):
      // Partition k zero-padded to 2B, transformed.
      %ho = arith.muli %k, %b4 : i64
      %hre = func.call @fa(%d, %ho) : (!llvm.ptr, i64) -> !llvm.ptr
      %him = func.call @fa(%hre, %b2) : (!llvm.ptr, i64) -> !llvm.ptr
      %first = arith.muli %k, %b : i64
      %left = arith.subi %ntail, %first : i64
      %cnt = arith.minsi %left, %b : i64
      %src = func.call @fa(%taps, %first) : (!llvm.ptr, i64) -> !llvm.ptr
      %cb = arith.muli %cnt, %c4 : i64
      %cp = llvm.call @memcpy(%hre, %src, %cb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %pad = func.call @fa(%hre, %cnt) : (!llvm.ptr, i64) -> !llvm.ptr
      %padb = arith.subi %b2bytes, %cb : i64
      %zs = llvm.call @memset(%pad, %z8, %padb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %e = llvm.call @fft_r32(%hre, %him, %b2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      // (Re, Re) and (-Im, Im) lane pairs; bins 0 and B as (H0, HB), (0, 0).
      scf.for %j = %c0 to %b step %c1 : i64 {
        %j2 = arith.muli %j, %c2 : i64
        %j21 = arith.addi %j2, %c1 : i64
        %re = func.call @ldf(%hre, %j2) : (!llvm.ptr, i64) -> f32
        %im = func.call @ldf(%hre, %j21) : (!llvm.ptr, i64) -> f32
        %dc = arith.cmpi eq, %j, %c0 : i64
        %re1 = arith.select %dc, %im, %re : f32
        %nim = arith.negf %im : f32
        %i0 = arith.select %dc, %zero, %nim : f32
        %i1 = arith.select %dc, %zero, %im : f32
        func.call @stf(%hre, %j2, %re) : (!llvm.ptr, i64, f32) -> ()
        func.call @stf(%hre, %j21, %re1) : (!llvm.ptr, i64, f32) -> ()
        func.call @stf(%him, %j2, %i0) : (!llvm.ptr, i64, f32) -> ()
        func.call @stf(%him, %j21, %i1) : (!llvm.ptr, i64, f32) -> ()
      }
      work.reduce_yield %e
    }
    return %r : i64
  }

  // acc += X H over 2B floats (4 bins per step).
  func.func private @mac(%acc: memref<?xf32>, %x: memref<?xf32>, %xo: index, %h: memref<?xf32>, %ho: index, %n: index) {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %hi_o = arith.addi %ho, %n : index
    scf.for %i = %c0 to %n step %c8 {
      %xi = arith.addi %xo, %i : index
      %hri = arith.addi %ho, %i : index
      %hii = arith.addi %hi_o, %i : index
      %a = vector.load %acc[%i] : memref<?xf32>, vector<8xf32>
      %xv = vector.load %x[%xi] : memref<?xf32>, vector<8xf32>
      %hr = vector.load %h[%hri] : memref<?xf32>, vector<8xf32>
      %hm = vector.load %h[%hii] : memref<?xf32>, vector<8xf32>
      %xs = vector.shuffle %xv, %xv [1, 0, 3, 2, 5, 4, 7, 6] : vector<8xf32>, vector<8xf32>
      %p0 = arith.mulf %xv, %hr : vector<8xf32>
      %p1 = arith.mulf %xs, %hm : vector<8xf32>
      %s0 = arith.addf %a, %p0 : vector<8xf32>
      %s1 = arith.addf %s0, %p1 : vector<8xf32>
      vector.store %s1, %acc[%i] : memref<?xf32>, vector<8xf32>
    }
    return
  }

  // Block boundary for every channel: the newest window's spectrum enters
  // the delay line, the tail of the next block is computed, the window
  // slides by B.
  func.func private @boundary(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    %b = layout.load %c, @au_conv::@block : !llvm.ptr -> i64
    %p = layout.load %c, @au_conv::@parts : !llvm.ptr -> i64
    %ch = layout.load %c, @au_conv::@channels : !llvm.ptr -> i64
    %nw0 = layout.load %c, @au_conv::@newest : !llvm.ptr -> i64
    %nw1 = arith.addi %nw0, %c1 : i64
    %wrap = arith.cmpi eq, %nw1, %p : i64
    %newest = arith.select %wrap, %c0, %nw1 : i64
    layout.store %newest, %c, @au_conv::@newest : i64, !llvm.ptr
    %d = func.call @data(%c) : (!llvm.ptr) -> !llvm.ptr
    %fdl, %win, %tail, %work, %h0 = func.call @offsets(%b, %p, %ch) : (i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %b2 = arith.muli %b, %c2 : i64
    %b4 = arith.muli %b, %c4 : i64
    %bb = arith.muli %b, %c4 : i64
    %b2b = arith.muli %b2, %c4 : i64
    %x = func.call @fa(%d, %work) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = func.call @fa(%x, %b2) : (!llvm.ptr, i64) -> !llvm.ptr
    %acc = func.call @fa(%w, %b2) : (!llvm.ptr, i64) -> !llvm.ptr
    %one = arith.constant 1 : i64
    %pb2 = arith.muli %p, %b2 : i64
    %all0 = arith.muli %pb2, %ch : i64
    %dtotal = arith.muli %p, %b4 : i64
    %dall = arith.addi %dtotal, %all0 : i64
    %dv = layout.view %d sizes(%dall) strides(%one) : memref<?xf32>
    %av = layout.view %acc sizes(%b2) strides(%one) : memref<?xf32>
    %ni = arith.index_cast %b2 : i64 to index
    scf.for %k = %c0 to %ch step %c1 : i64 {
      %wo0 = arith.muli %k, %b2 : i64
      %wo = arith.addi %win, %wo0 : i64
      %wp = func.call @fa(%d, %wo) : (!llvm.ptr, i64) -> !llvm.ptr
      // X = FFT(window) into the delay line slot `newest`.
      %fo0 = arith.muli %k, %pb2 : i64
      %fo1 = arith.addi %fdl, %fo0 : i64
      %so = arith.muli %newest, %b2 : i64
      %fo = arith.addi %fo1, %so : i64
      %fp = func.call @fa(%d, %fo) : (!llvm.ptr, i64) -> !llvm.ptr
      %cp = llvm.call @memcpy(%fp, %wp, %b2b) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %e0 = llvm.call @fft_r32(%fp, %w, %b2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      // acc = sum_i X[newest - i] H_i.
      %zs = llvm.call @memset(%acc, %z8, %b2b) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      scf.for %i = %c0 to %p step %c1 : i64 {
        %s0 = arith.subi %newest, %i : i64
        %neg = arith.cmpi slt, %s0, %c0 : i64
        %s1 = arith.addi %s0, %p : i64
        %slot = arith.select %neg, %s1, %s0 : i64
        %xo0 = arith.muli %slot, %b2 : i64
        %xo = arith.addi %fo1, %xo0 : i64
        %ho = arith.muli %i, %b4 : i64
        %xoi = arith.index_cast %xo : i64 to index
        %hoi = arith.index_cast %ho : i64 to index
        func.call @mac(%av, %dv, %xoi, %dv, %hoi, %ni) : (memref<?xf32>, memref<?xf32>, index, memref<?xf32>, index, index) -> ()
      }
      %e1 = llvm.call @fft_r32(%acc, %w, %b2, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      // tail = acc[B, 2B); window = window[B, 2B) ++ (next block).
      %to0 = arith.muli %k, %b : i64
      %to = arith.addi %tail, %to0 : i64
      %tp = func.call @fa(%d, %to) : (!llvm.ptr, i64) -> !llvm.ptr
      %ah = func.call @fa(%acc, %b) : (!llvm.ptr, i64) -> !llvm.ptr
      %c3 = llvm.call @memcpy(%tp, %ah, %bb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %wh = func.call @fa(%wp, %b) : (!llvm.ptr, i64) -> !llvm.ptr
      %c4m = llvm.call @memcpy(%wp, %wh, %bb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  func.func @au_conv_run(%c: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %b = layout.load %c, @au_conv::@block : !llvm.ptr -> i64
    %p = layout.load %c, @au_conv::@parts : !llvm.ptr -> i64
    %ch = layout.load %c, @au_conv::@channels : !llvm.ptr -> i64
    %d = func.call @data(%c) : (!llvm.ptr) -> !llvm.ptr
    %fdl, %win, %tail, %work, %h0 = func.call @offsets(%b, %p, %ch) : (i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %b2 = arith.addi %b, %b : i64
    %pos0 = layout.load %c, @au_conv::@pos : !llvm.ptr -> i64
    %end:2 = scf.while (%j = %c0, %pos = %pos0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %j, %frames : i64
      scf.condition(%more) %j, %pos : i64, i64
    } do {
    ^bb0(%j1: i64, %pos1: i64):
      %left = arith.subi %frames, %j1 : i64
      %room = arith.subi %b, %pos1 : i64
      %r = arith.minsi %left, %room : i64
      scf.for %k = %c0 to %ch step %c1 : i64 {
        %to0 = arith.muli %k, %b : i64
        %to1 = arith.addi %tail, %to0 : i64
        %to = arith.addi %to1, %pos1 : i64
        %wo0 = arith.muli %k, %b2 : i64
        %wo1 = arith.addi %win, %wo0 : i64
        %wo2 = arith.addi %wo1, %b : i64
        %wo = arith.addi %wo2, %pos1 : i64
        scf.for %f = %c0 to %r step %c1 : i64 {
          %fr = arith.addi %j1, %f : i64
          %i0 = arith.muli %fr, %ch : i64
          %i = arith.addi %i0, %k : i64
          %ti = arith.addi %to, %f : i64
          %wi = arith.addi %wo, %f : i64
          %tv = func.call @ldf(%d, %ti) : (!llvm.ptr, i64) -> f32
          %ov = func.call @ldf(%out, %i) : (!llvm.ptr, i64) -> f32
          %xv = func.call @ldf(%in, %i) : (!llvm.ptr, i64) -> f32
          %sum = arith.addf %ov, %tv : f32
          func.call @stf(%out, %i, %sum) : (!llvm.ptr, i64, f32) -> ()
          func.call @stf(%d, %wi, %xv) : (!llvm.ptr, i64, f32) -> ()
        }
      }
      %j2 = arith.addi %j1, %r : i64
      %pos2 = arith.addi %pos1, %r : i64
      %full = arith.cmpi eq, %pos2, %b : i64
      scf.if %full {
        func.call @boundary(%c) : (!llvm.ptr) -> ()
      }
      %pos3 = arith.select %full, %c0, %pos2 : i64
      scf.yield %j2, %pos3 : i64, i64
    }
    layout.store %end#1, %c, @au_conv::@pos : i64, !llvm.ptr
    return
  }
}
