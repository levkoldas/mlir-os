// FLAC encoder (RFC 9639) with libFLAC's analysis model (libFLAC 1.5
// stream_encoder.c / lpc.c / window.c; Coalson, "FLAC format", and
// Robinson, "SHORTEN: Simple lossless and near-lossless waveform
// compression", CUED TR 156, 1994, for the fixed predictors and Rice
// coding).
//
//   flac_encode(src, frames, channels, rate_hz, level, out, cap)
//       -> bytes | -errno
//
// src holds frames x channels interleaved signed 16-bit samples; channels
// 1-8, rate_hz 1-1048575 (frame headers carry it when a FLAC code exists:
// table rates, kHz, Hz or tens of Hz, else they defer to STREAMINFO),
// frames below 2^36, level 0-8.  out receives a complete stream: "fLaC",
// a STREAMINFO block (the last metadata block: minimum = maximum block size
// = the level's block size, minimum / maximum frame size, total samples and
// the MD5 of src, which for 16-bit samples is exactly the MD5 input of RFC
// 9639 section 8.2) and one fixed-blocksize frame per block.  Returns the
// stream size; -EINVAL (-22) for bad arguments, -ENOMEM (-12), -ENOSPC
// (-28) when the stream exceeds cap (out may then hold a partial stream).
//
// Levels (as libFLAC's presets):
//   level  block  max LPC  max partition  windows        stereo  search
//   0      1152   -        3              -              indep.  -
//   1-2    1152   -        3              -              best    -
//   3      4096   6        4              tukey(0.5)     indep.  -
//   4      4096   8        4              tukey(0.5)     best    -
//   5      4096   8        5              tukey(0.5)     best    -
//   6      4096   8        6              tukey, welch   best    -
//   7      4096   8        6              tukey, welch   best    every order
//   8      4096   12       6              tukey, welch   best    every order,
//                                                                precision
// Per block and signal the encoder keeps the smallest exactly-sized
// subframe among: CONSTANT when all samples are equal; VERBATIM; FIXED with
// the order 0-4 of smallest absolute residual sum (every order at levels
// 7-8); and LPC for each window: the signal (after removing wasted bits:
// the trailing zero bits common to all samples) is windowed, its
// autocorrelation for lags 0..max order computed in f64 (a dot product
// loop the compiler vectorizes 4 lanes x 8 accumulators wide,
// ring0.vectorize), Levinson-Durbin recursion gives the predictor and prediction
// error of every order, the order is chosen by libFLAC's estimate
// bits(o) = (n - o) max(0, log2(err_o / 2n) / 2) + o (bps + precision)
// (levels 7-8 encode every order instead), coefficients are quantised with
// error feedback at libFLAC's block-size-dependent precision (7 bits for
// 192-sample blocks up to 12 for 4608), shift = precision - 1 - exponent
// of the largest coefficient clamped to 15 (orders needing a negative
// shift, or whose residual leaves 32 bits, are skipped), and level 8
// re-encodes the best order at every precision 5-15.
// Residuals are coded as partitioned Rice: per-partition sums of the
// folded residual u = 2r (r >= 0) or -2r - 1 at the largest valid
// partition order are merged pairwise down to order 0; each partition's
// parameter comes from k0 = floor(log2(sum / count)) and its neighbours
// under libFLAC's estimate count (k + 1) + (sum >> k) - count / 2, or an
// escape (raw two's complement at the width of its largest value) when
// cheaper; the partition order with the smallest estimate wins, with Rice2
// (5-bit parameters) when a parameter exceeds 14; the chosen layout is then
// sized exactly.  For two channels levels 1-2 and 4-8 encode L, R, M =
// (L + R) >> 1 and S = L - R and keep the cheapest of independent,
// left/side, side/right and mid/side (libFLAC's exact stereo choice).
//
// Parallel design: frames start byte-aligned and carry their own number,
// so blocks are independent (libFLAC 1.5's multithreaded encoder,
// FLAC__stream_encoder_set_num_threads, works the same way): rounds of up
// to 64 blocks are encoded by a work.parallel_for over groups of 4 blocks,
// each group with its own encoder state and buffer (the verbatim bound),
// then a prefix sum of the frame sizes gives the offsets and the minimum /
// maximum frame size, and the groups are copied into place in parallel.
// The MD5 of the source runs as its own task (work.spawn) meanwhile.  The
// stream is byte-identical to the serial encoder's (test_encpar_audio).
// Span O(c n W L) per group of 4 blocks + O(blocks) for the offsets.
// Measured, test_encpar_bench 4 s stereo (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR so the loaded host does not deschedule them, T1 = CPUS=1, T4 = CPUS=4, mean of 2 boots of the in-guest median of 3): level 5
// T1 43.4 ms / T4 15.8 ms (2.7x); level 8 T1 565 ms / T4 210 ms (2.7x).
//
// Time per block of n samples and c channels: O(c n) for the fixed and
// verbatim analysis and the partition statistics, O(c n W L) for windows W
// and maximum order L in the autocorrelation, O(c n L^2) for the order
// search at levels 7-8 (O(c n L) otherwise), plus O(c n) for the MD5 and
// CRCs.  Space: O(c n) i32 signals and residuals, O(n) f64 windows, and
// O(L^2) for the predictors.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @flac_crc8(!llvm.ptr, i64) -> i64
  func.func private @flac_crc16(i64, !llvm.ptr, i64) -> i64
  func.func private @md5_digest(!llvm.ptr, !llvm.ptr, i64)

  llvm.mlir.global internal constant @fe_bs(dense<[1152, 1152, 1152, 4096, 4096, 4096, 4096, 4096, 4096]> : tensor<9xi64>) : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @fe_lpc(dense<[0, 0, 0, 6, 8, 8, 8, 8, 12]> : tensor<9xi64>) : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @fe_pord(dense<[3, 3, 3, 4, 4, 5, 6, 6, 6]> : tensor<9xi64>) : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @fe_nwin(dense<[0, 0, 0, 1, 1, 1, 2, 2, 2]> : tensor<9xi64>) : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @fe_exh(dense<[0, 0, 0, 0, 0, 0, 0, 1, 1]> : tensor<9xi64>) : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @fe_psearch(dense<[0, 0, 0, 0, 0, 0, 0, 0, 1]> : tensor<9xi64>) : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @fe_ms(dense<[0, 1, 1, 0, 1, 1, 1, 1, 1]> : tensor<9xi64>) : !llvm.array<9 x i64>
  // Frame header sample rate codes 1-11 (RFC 9639 section 9.1.2).
  llvm.mlir.global internal constant @fe_rates(dense<[88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000]> : tensor<11xi64>) : !llvm.array<11 x i64>

  func.func private @tab(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }

  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q : i32, !llvm.ptr
    return
  }

  // Folded (zigzag) residual: 2r for r >= 0, -2r - 1 below.
  func.func private @fold(%r: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %d = arith.shli %r, %c1 : i64
    %s = arith.shrsi %r, %c63 : i64
    %u = arith.xori %d, %s : i64
    return %u : i64
  }

  // Bit length of u (0 for 0).
  func.func private @bitlen(%u: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %z = math.ctlz %u : i64
    %r = arith.subi %c64, %z : i64
    return %r : i64
  }

  //===-- bit writer --------------------------------------------------------===//

  func.func private @emit(%e: !llvm.ptr, %byte: i64) {
    %c1 = arith.constant 1 : i64
    %pos = layout.load %e, @flac_enc::@pos : !llvm.ptr -> i64
    %cap = layout.load %e, @flac_enc::@cap : !llvm.ptr -> i64
    %in = arith.cmpi ult, %pos, %cap : i64
    scf.if %in {
      %out = layout.load %e, @flac_enc::@out : !llvm.ptr -> !llvm.ptr
      %p = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = arith.trunci %byte : i64 to i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %np = arith.addi %pos, %c1 : i64
    layout.store %np, %e, @flac_enc::@pos : i64, !llvm.ptr
    return
  }

  // Appends the low n (0..32) bits of v, most significant first.
  func.func private @put(%e: !llvm.ptr, %v: i64, %n: i64) {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %acc = layout.load %e, @flac_enc::@acc : !llvm.ptr -> i64
    %nacc = layout.load %e, @flac_enc::@nacc : !llvm.ptr -> i64
    %one = arith.shli %c1, %n : i64
    %mask = arith.subi %one, %c1 : i64
    %vm = arith.andi %v, %mask : i64
    %as = arith.shli %acc, %n : i64
    %a = arith.ori %as, %vm : i64
    %t0 = arith.addi %nacc, %n : i64
    %t = scf.while (%t1 = %t0) : (i64) -> (i64) {
      %more = arith.cmpi uge, %t1, %c8 : i64
      scf.condition(%more) %t1 : i64
    } do {
    ^bb0(%t1: i64):
      %t2 = arith.subi %t1, %c8 : i64
      %bs = arith.shrui %a, %t2 : i64
      %b = arith.andi %bs, %c255 : i64
      func.call @emit(%e, %b) : (!llvm.ptr, i64) -> ()
      scf.yield %t2 : i64
    }
    layout.store %a, %e, @flac_enc::@acc : i64, !llvm.ptr
    layout.store %t, %e, @flac_enc::@nacc : i64, !llvm.ptr
    return
  }

  // Zero bits up to the next byte boundary.
  func.func private @align(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %nacc = layout.load %e, @flac_enc::@nacc : !llvm.ptr -> i64
    %r = arith.subi %c8, %nacc : i64
    %pad = arith.andi %r, %c7 : i64
    func.call @put(%e, %c0, %pad) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Rice code word of u with parameter k: u >> k zeros, a one, k low bits.
  func.func private @put_rice(%e: !llvm.ptr, %u: i64, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %q = arith.shrui %u, %k : i64
    %one = arith.shli %c1, %k : i64
    %mask = arith.subi %one, %c1 : i64
    %lo = arith.andi %u, %mask : i64
    %word = arith.ori %one, %lo : i64
    %k1 = arith.addi %k, %c1 : i64
    %len = arith.addi %q, %k1 : i64
    %short = arith.cmpi ule, %len, %c32 : i64
    scf.if %short {
      func.call @put(%e, %word, %len) : (!llvm.ptr, i64, i64) -> ()
    } else {
      %z = scf.while (%left = %q) : (i64) -> (i64) {
        %more = arith.cmpi ugt, %left, %c0 : i64
        scf.condition(%more) %left : i64
      } do {
      ^bb0(%left: i64):
        %n = arith.minui %left, %c32 : i64
        func.call @put(%e, %c0, %n) : (!llvm.ptr, i64, i64) -> ()
        %nl = arith.subi %left, %n : i64
        scf.yield %nl : i64
      }
      func.call @put(%e, %word, %k1) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  //===-- residual coding ---------------------------------------------------===//

  // Costs partition order lvl from e.sums / e.maxu (2^lvl partitions of
  // n >> lvl samples, the first minus order); fills e.tparam.  Returns
  // (estimated bits, rice2).
  func.func private @plan_level(%e: !llvm.ptr, %n: i64, %order: i64, %lvl: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c14 = arith.constant 14 : i64
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %big = arith.constant 4611686018427387904 : i64
    %true = arith.constant true
    %np = arith.shli %c1, %lvl : i64
    %psz = arith.shrui %n, %lvl : i64
    %r:2 = scf.for %p = %c0 to %np step %c1 iter_args(%tot = %c0, %wide = %c0) -> (i64, i64) : i64 {
      %first = arith.cmpi eq, %p, %c0 : i64
      %less = arith.select %first, %order, %c0 : i64
      %cnt = arith.subi %psz, %less : i64
      %s = layout.load %e, @flac_enc::@sums[%p] : !llvm.ptr -> i64
      %m = layout.load %e, @flac_enc::@maxu[%p] : !llvm.ptr -> i64
      %cnt1 = arith.maxui %cnt, %c1 : i64
      %mean = arith.divui %s, %cnt1 : i64
      %ml = func.call @bitlen(%mean) : (i64) -> i64
      %k0a = arith.subi %ml, %c1 : i64
      %k0b = arith.maxsi %k0a, %c0 : i64
      %k0 = arith.minsi %k0b, %c30 : i64
      %half = arith.shrui %cnt, %c1 : i64
      // Best of k0 - 1, k0, k0 + 1 (clamped) under the estimate.
      %best:2 = scf.for %d = %c0 to %c4 step %c1 iter_args(%bc = %big, %bk = %c0) -> (i64, i64) : i64 {
        %d1 = arith.subi %d, %c1 : i64
        %ka = arith.addi %k0, %d1 : i64
        %kb = arith.maxsi %ka, %c0 : i64
        %k = arith.minsi %kb, %c30 : i64
        %k1 = arith.addi %k, %c1 : i64
        %fixed = arith.muli %cnt, %k1 : i64
        %sh = arith.shrui %s, %k : i64
        %kz = arith.cmpi eq, %k, %c0 : i64
        %corr = arith.select %kz, %c0, %half : i64
        %un0 = arith.subi %sh, %corr : i64
        %un = arith.maxsi %un0, %c0 : i64
        %cost = arith.addi %fixed, %un : i64
        %better = arith.cmpi slt, %cost, %bc : i64
        %nc = arith.select %better, %cost, %bc : i64
        %nk = arith.select %better, %k, %bk : i64
        scf.yield %nc, %nk : i64, i64
      }
      // Escape: 5-bit width then cnt raw values.
      %wbits = func.call @bitlen(%m) : (i64) -> i64
      %wfits = arith.cmpi ule, %wbits, %c31 : i64
      %raw0 = arith.muli %cnt, %wbits : i64
      %raw = arith.addi %raw0, %c5 : i64
      %rawok = arith.cmpi slt, %raw, %best#0 : i64
      %esc = arith.andi %wfits, %rawok : i1
      %cost = arith.select %esc, %raw, %best#0 : i64
      %escp = arith.addi %wbits, %c64 : i64
      %param = arith.select %esc, %escp, %best#1 : i64
      %p16 = arith.trunci %param : i64 to i16
      layout.store %p16, %e, @flac_enc::@tparam[%p] : i16, !llvm.ptr
      %kbig = arith.cmpi ugt, %best#1, %c14 : i64
      %rice = arith.xori %esc, %true : i1
      %needw = arith.andi %kbig, %rice : i1
      %nw = arith.select %needw, %c1, %wide : i64
      %ntot = arith.addi %tot, %cost : i64
      scf.yield %ntot, %nw : i64, i64
    }
    %pbits = arith.addi %c4, %r#1 : i64
    %hdr = arith.muli %np, %pbits : i64
    %bits = arith.addi %r#0, %hdr : i64
    return %bits, %r#1 : i64, i64
  }

  // Chooses the partition order and parameters for sub's residual
  // res[order, n) and returns the exact size in bits of the residual
  // section (method, order, parameters and codes).
  func.func private @rice_plan(%e: !llvm.ptr, %sub: !llvm.ptr, %n: i64, %order: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %big = arith.constant 4611686018427387904 : i64
    %res = layout.load %sub, @fe_sub::@res : !llvm.ptr -> !llvm.ptr
    %pmax0 = layout.load %e, @flac_enc::@maxporder : !llvm.ptr -> i64
    // Largest order <= pmax0 dividing n with partitions longer than order.
    %pmax = scf.while (%p = %pmax0) : (i64) -> (i64) {
      %one = arith.shli %c1, %p : i64
      %m = arith.subi %one, %c1 : i64
      %rem = arith.andi %n, %m : i64
      %psz = arith.shrui %n, %p : i64
      %bad0 = arith.cmpi ne, %rem, %c0 : i64
      %bad1 = arith.cmpi ule, %psz, %order : i64
      %bad = arith.ori %bad0, %bad1 : i1
      %pos = arith.cmpi sgt, %p, %c0 : i64
      %go = arith.andi %bad, %pos : i1
      scf.condition(%go) %p : i64
    } do {
    ^bb0(%p: i64):
      %np = arith.subi %p, %c1 : i64
      scf.yield %np : i64
    }
    %np = arith.shli %c1, %pmax : i64
    %psz = arith.shrui %n, %pmax : i64
    scf.for %p = %c0 to %np step %c1 : i64 {
      %first = arith.cmpi eq, %p, %c0 : i64
      %ps = arith.muli %p, %psz : i64
      %start = arith.select %first, %order, %ps : i64
      %stop = arith.addi %ps, %psz : i64
      %sm:2 = scf.for %i = %start to %stop step %c1 iter_args(%s = %c0, %m = %c0) -> (i64, i64) : i64 {
        %r = func.call @ld32(%res, %i) : (!llvm.ptr, i64) -> i64
        %u = func.call @fold(%r) : (i64) -> i64
        %ns = arith.addi %s, %u : i64
        %nm = arith.maxui %m, %u : i64
        scf.yield %ns, %nm : i64, i64
      }
      layout.store %sm#0, %e, @flac_enc::@sums[%p] : i64, !llvm.ptr
      layout.store %sm#1, %e, @flac_enc::@maxu[%p] : i64, !llvm.ptr
    }
    // Cost every order from pmax down, merging partition pairs between.
    %pm1 = arith.addi %pmax, %c1 : i64
    %best:2 = scf.for %j = %c0 to %pm1 step %c1 iter_args(%bb = %big, %bp = %c0) -> (i64, i64) : i64 {
      %lvl = arith.subi %pmax, %j : i64
      %c:2 = func.call @plan_level(%e, %n, %order, %lvl) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %better = arith.cmpi slt, %c#0, %bb : i64
      scf.if %better {
        %nparts = arith.shli %c1, %lvl : i64
        scf.for %p = %c0 to %nparts step %c1 : i64 {
          %v = layout.load %e, @flac_enc::@tparam[%p] : !llvm.ptr -> i16
          layout.store %v, %sub, @fe_sub::@param[%p] : i16, !llvm.ptr
        }
        layout.store %c#1, %sub, @fe_sub::@rice2 : i64, !llvm.ptr
      }
      %pos = arith.cmpi sgt, %lvl, %c0 : i64
      scf.if %pos {
        %l1 = arith.subi %lvl, %c1 : i64
        %nh = arith.shli %c1, %l1 : i64
        scf.for %p = %c0 to %nh step %c1 : i64 {
          %a = arith.shli %p, %c1 : i64
          %b = arith.addi %a, %c1 : i64
          %sa = layout.load %e, @flac_enc::@sums[%a] : !llvm.ptr -> i64
          %sb = layout.load %e, @flac_enc::@sums[%b] : !llvm.ptr -> i64
          %ma = layout.load %e, @flac_enc::@maxu[%a] : !llvm.ptr -> i64
          %mb = layout.load %e, @flac_enc::@maxu[%b] : !llvm.ptr -> i64
          %s = arith.addi %sa, %sb : i64
          %m = arith.maxui %ma, %mb : i64
          layout.store %s, %e, @flac_enc::@sums[%p] : i64, !llvm.ptr
          layout.store %m, %e, @flac_enc::@maxu[%p] : i64, !llvm.ptr
        }
      }
      %nb = arith.select %better, %c#0, %bb : i64
      %nl = arith.select %better, %lvl, %bp : i64
      scf.yield %nb, %nl : i64, i64
    }
    layout.store %best#1, %sub, @fe_sub::@porder : i64, !llvm.ptr
    // Exact size of the chosen layout.
    %rice2 = layout.load %sub, @fe_sub::@rice2 : !llvm.ptr -> i64
    %pbits = arith.addi %c4, %rice2 : i64
    %bnp = arith.shli %c1, %best#1 : i64
    %bpsz = arith.shrui %n, %best#1 : i64
    %body = scf.for %p = %c0 to %bnp step %c1 iter_args(%tot = %c0) -> (i64) : i64 {
      %first = arith.cmpi eq, %p, %c0 : i64
      %ps = arith.muli %p, %bpsz : i64
      %start = arith.select %first, %order, %ps : i64
      %stop = arith.addi %ps, %bpsz : i64
      %cnt = arith.subi %stop, %start : i64
      %pv16 = layout.load %sub, @fe_sub::@param[%p] : !llvm.ptr -> i16
      %pv = arith.extui %pv16 : i16 to i64
      %isesc = arith.cmpi uge, %pv, %c64 : i64
      %bits = scf.if %isesc -> (i64) {
        %w = arith.subi %pv, %c64 : i64
        %raw = arith.muli %cnt, %w : i64
        %r5 = arith.addi %raw, %c5 : i64
        scf.yield %r5 : i64
      } else {
        %k1 = arith.addi %pv, %c1 : i64
        %fixed = arith.muli %cnt, %k1 : i64
        %un = scf.for %i = %start to %stop step %c1 iter_args(%a = %c0) -> (i64) : i64 {
          %r = func.call @ld32(%res, %i) : (!llvm.ptr, i64) -> i64
          %u = func.call @fold(%r) : (i64) -> i64
          %q = arith.shrui %u, %pv : i64
          %na = arith.addi %a, %q : i64
          scf.yield %na : i64
        }
        %t = arith.addi %fixed, %un : i64
        scf.yield %t : i64
      }
      %t0 = arith.addi %tot, %bits : i64
      %t1 = arith.addi %t0, %pbits : i64
      scf.yield %t1 : i64
    }
    %total = arith.addi %body, %c6 : i64
    return %total : i64
  }

  //===-- predictors --------------------------------------------------------===//

  // FIXED order-o residual of x into res (warm-up samples copied).
  func.func private @fixed_res(%x: !llvm.ptr, %n: i64, %o: i64, %res: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    scf.for %i = %c0 to %o step %c1 : i64 {
      %v = func.call @ld32(%x, %i) : (!llvm.ptr, i64) -> i64
      func.call @st32(%res, %i, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.for %i = %o to %n step %c1 : i64 {
      %v0 = func.call @ld32(%x, %i) : (!llvm.ptr, i64) -> i64
      %d1 = arith.subi %i, %c1 : i64
      %d2 = arith.subi %i, %c2 : i64
      %d3 = arith.subi %i, %c3 : i64
      %d4 = arith.subi %i, %c4 : i64
      %j1 = arith.maxsi %d1, %c0 : i64
      %j2 = arith.maxsi %d2, %c0 : i64
      %j3 = arith.maxsi %d3, %c0 : i64
      %j4 = arith.maxsi %d4, %c0 : i64
      %v1 = func.call @ld32(%x, %j1) : (!llvm.ptr, i64) -> i64
      %v2 = func.call @ld32(%x, %j2) : (!llvm.ptr, i64) -> i64
      %v3 = func.call @ld32(%x, %j3) : (!llvm.ptr, i64) -> i64
      %v4 = func.call @ld32(%x, %j4) : (!llvm.ptr, i64) -> i64
      // Predictions: v1; 2v1 - v2; 3v1 - 3v2 + v3; 4v1 - 6v2 + 4v3 - v4.
      %p2a = arith.muli %v1, %c2 : i64
      %p2 = arith.subi %p2a, %v2 : i64
      %t3 = arith.subi %v1, %v2 : i64
      %t3b = arith.muli %t3, %c3 : i64
      %p3 = arith.addi %t3b, %v3 : i64
      %t4a = arith.addi %v1, %v3 : i64
      %t4b = arith.muli %t4a, %c4 : i64
      %t4c = arith.muli %v2, %c6 : i64
      %t4d = arith.subi %t4b, %t4c : i64
      %p4 = arith.subi %t4d, %v4 : i64
      %is1 = arith.cmpi eq, %o, %c1 : i64
      %is2 = arith.cmpi eq, %o, %c2 : i64
      %is3 = arith.cmpi eq, %o, %c3 : i64
      %is4 = arith.cmpi eq, %o, %c4 : i64
      %q1 = arith.select %is1, %v1, %c0 : i64
      %q2 = arith.select %is2, %p2, %q1 : i64
      %q3 = arith.select %is3, %p3, %q2 : i64
      %q4 = arith.select %is4, %p4, %q3 : i64
      %r = arith.subi %v0, %q4 : i64
      func.call @st32(%res, %i, %r) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // FIXED order with the smallest sum of absolute residuals over [4, n).
  func.func private @fixed_order(%x: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %s:5 = scf.for %i = %c4 to %n step %c1 iter_args(%a0 = %c0, %a1 = %c0, %a2 = %c0, %a3 = %c0, %a4 = %c0) -> (i64, i64, i64, i64, i64) : i64 {
      %i1 = arith.subi %i, %c1 : i64
      %i2 = arith.subi %i, %c2 : i64
      %i3 = arith.subi %i, %c3 : i64
      %i4 = arith.subi %i, %c4 : i64
      %v0 = func.call @ld32(%x, %i) : (!llvm.ptr, i64) -> i64
      %v1 = func.call @ld32(%x, %i1) : (!llvm.ptr, i64) -> i64
      %v2 = func.call @ld32(%x, %i2) : (!llvm.ptr, i64) -> i64
      %v3 = func.call @ld32(%x, %i3) : (!llvm.ptr, i64) -> i64
      %v4 = func.call @ld32(%x, %i4) : (!llvm.ptr, i64) -> i64
      %e1 = arith.subi %v0, %v1 : i64
      %f1 = arith.subi %v1, %v2 : i64
      %g1 = arith.subi %v2, %v3 : i64
      %h1 = arith.subi %v3, %v4 : i64
      %e2 = arith.subi %e1, %f1 : i64
      %f2 = arith.subi %f1, %g1 : i64
      %g2 = arith.subi %g1, %h1 : i64
      %e3 = arith.subi %e2, %f2 : i64
      %f3 = arith.subi %f2, %g2 : i64
      %e4 = arith.subi %e3, %f3 : i64
      %b0 = math.absi %v0 : i64
      %b1 = math.absi %e1 : i64
      %b2 = math.absi %e2 : i64
      %b3 = math.absi %e3 : i64
      %b4 = math.absi %e4 : i64
      %n0 = arith.addi %a0, %b0 : i64
      %n1 = arith.addi %a1, %b1 : i64
      %n2 = arith.addi %a2, %b2 : i64
      %n3 = arith.addi %a3, %b3 : i64
      %n4 = arith.addi %a4, %b4 : i64
      scf.yield %n0, %n1, %n2, %n3, %n4 : i64, i64, i64, i64, i64
    }
    %l1 = arith.cmpi slt, %s#1, %s#0 : i64
    %m1 = arith.select %l1, %s#1, %s#0 : i64
    %o1 = arith.select %l1, %c1, %c0 : i64
    %l2 = arith.cmpi slt, %s#2, %m1 : i64
    %m2 = arith.select %l2, %s#2, %m1 : i64
    %o2 = arith.select %l2, %c2, %o1 : i64
    %l3 = arith.cmpi slt, %s#3, %m2 : i64
    %m3 = arith.select %l3, %s#3, %m2 : i64
    %o3 = arith.select %l3, %c3, %o2 : i64
    %l4 = arith.cmpi slt, %s#4, %m3 : i64
    %o4 = arith.select %l4, %c4, %o3 : i64
    return %o4 : i64
  }

  // LPC residual res[i] = x[i] - ((sum_j coef[j] x[i-1-j]) >> shift);
  // false when a residual leaves the signed 32-bit range.
  func.func private @lpc_res(%x: !llvm.ptr, %n: i64, %o: i64, %coef: !llvm.ptr, %shift: i64, %res: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %lo = arith.constant -2147483648 : i64
    %hi = arith.constant 2147483647 : i64
    scf.for %i = %c0 to %o step %c1 : i64 {
      %v = func.call @ld32(%x, %i) : (!llvm.ptr, i64) -> i64
      func.call @st32(%res, %i, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    %ok = scf.for %i = %o to %n step %c1 iter_args(%good = %true) -> (i1) : i64 {
      %base = arith.subi %i, %c1 : i64
      %acc = scf.for %j = %c0 to %o step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %q = func.call @ld32(%coef, %j) : (!llvm.ptr, i64) -> i64
        %si = arith.subi %base, %j : i64
        %s = func.call @ld32(%x, %si) : (!llvm.ptr, i64) -> i64
        %p = arith.muli %q, %s : i64
        %na = arith.addi %a, %p : i64
        scf.yield %na : i64
      }
      %pred = arith.shrsi %acc, %shift : i64
      %v = func.call @ld32(%x, %i) : (!llvm.ptr, i64) -> i64
      %r = arith.subi %v, %pred : i64
      func.call @st32(%res, %i, %r) : (!llvm.ptr, i64, i64) -> ()
      %a = arith.cmpi sge, %r, %lo : i64
      %b = arith.cmpi sle, %r, %hi : i64
      %ab = arith.andi %a, %b : i1
      %ng = arith.andi %good, %ab : i1
      scf.yield %ng : i1
    }
    return %ok : i1
  }

  //===-- LPC analysis ------------------------------------------------------===//

  // sum_{i < n} a[i] b[i].  The loop is marked ring0.vectorize
  // (compiler/lib/Transforms/LoopHints.cpp): LLVM vectorizes it 4 f64
  // lanes wide with 8 interleaved accumulators, reassociating the sum (32
  // partial sums, added pairwise at the end), which hides the FP add
  // latency a single accumulator chain is bound by.
  func.func private @dot64(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (f64) : i64 {
      %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %x = llvm.load %pa : !llvm.ptr -> f64
      %y = llvm.load %pb : !llvm.ptr -> f64
      %p = arith.mulf %x, %y : f64
      %s1 = arith.addf %s, %p : f64
      scf.yield %s1 : f64
    } {ring0.vectorize}
    return %r : f64
  }

  // Window k (0 Tukey(0.5), 1 Welch) of length n into w (libFLAC
  // window.c: Tukey's cosine tapers span floor(n / 4) samples at each end).
  func.func private @make_window(%w: !llvm.ptr, %n: i64, %k: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %one = arith.constant 1.0 : f64
    %half = arith.constant 0.5 : f64
    %pi = arith.constant 3.141592653589793 : f64
    %tukey = arith.cmpi eq, %k, %c0 : i64
    scf.if %tukey {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %p = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        llvm.store %one, %p : f64, !llvm.ptr
      }
      %q = arith.divui %n, %c4 : i64
      %np = arith.subi %q, %c1 : i64
      %taper = arith.cmpi sgt, %np, %c0 : i64
      scf.if %taper {
        %npf = arith.sitofp %np : i64 to f64
        %np1 = arith.addi %np, %c1 : i64
        %tail0 = arith.subi %n, %np : i64
        %tail = arith.subi %tail0, %c1 : i64
        scf.for %i = %c0 to %np1 step %c1 : i64 {
          %if = arith.sitofp %i : i64 to f64
          %a = arith.mulf %pi, %if : f64
          %a1 = arith.divf %a, %npf : f64
          %c = math.cos %a1 : f64
          %hc = arith.mulf %half, %c : f64
          %v = arith.subf %half, %hc : f64
          %p = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
          llvm.store %v, %p : f64, !llvm.ptr
          %j = arith.addi %i, %np : i64
          %jf = arith.sitofp %j : i64 to f64
          %b = arith.mulf %pi, %jf : f64
          %b1 = arith.divf %b, %npf : f64
          %cb = math.cos %b1 : f64
          %hb = arith.mulf %half, %cb : f64
          %vb = arith.subf %half, %hb : f64
          %ti = arith.addi %tail, %i : i64
          %pb = llvm.getelementptr %w[%ti] : (!llvm.ptr, i64) -> !llvm.ptr, f64
          llvm.store %vb, %pb : f64, !llvm.ptr
        }
      }
    } else {
      %nm1 = arith.subi %n, %c1 : i64
      %nf = arith.sitofp %nm1 : i64 to f64
      %n2 = arith.mulf %nf, %half : f64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %if = arith.sitofp %i : i64 to f64
        %d = arith.subf %if, %n2 : f64
        %r = arith.divf %d, %n2 : f64
        %r2 = arith.mulf %r, %r : f64
        %v = arith.subf %one, %r2 : f64
        %p = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        llvm.store %v, %p : f64, !llvm.ptr
      }
    }
    return
  }

  // Autocorrelation of x (n samples) under window k for lags 0..maxo into
  // e.autoc.
  func.func private @autocorr(%e: !llvm.ptr, %x: !llvm.ptr, %n: i64, %k: i64, %maxo: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %wl = layout.load %e, @flac_enc::@wlen : !llvm.ptr -> i64
    %win = layout.load %e, @flac_enc::@win : !llvm.ptr -> !llvm.ptr
    %nwin = layout.load %e, @flac_enc::@nwin : !llvm.ptr -> i64
    %stale = arith.cmpi ne, %wl, %n : i64
    scf.if %stale {
      scf.for %j = %c0 to %nwin step %c1 : i64 {
        %off = arith.muli %j, %n : i64
        %wp = llvm.getelementptr %win[%off] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        func.call @make_window(%wp, %n, %j) : (!llvm.ptr, i64, i64) -> ()
      }
      layout.store %n, %e, @flac_enc::@wlen : i64, !llvm.ptr
    }
    %wd = layout.load %e, @flac_enc::@wd : !llvm.ptr -> !llvm.ptr
    %koff = arith.muli %k, %n : i64
    %w = llvm.getelementptr %win[%koff] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @ld32(%x, %i) : (!llvm.ptr, i64) -> i64
      %vf = arith.sitofp %v : i64 to f64
      %wp = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %wv = llvm.load %wp : !llvm.ptr -> f64
      %p = arith.mulf %vf, %wv : f64
      %dp = llvm.getelementptr %wd[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %p, %dp : f64, !llvm.ptr
    }
    %m1 = arith.addi %maxo, %c1 : i64
    scf.for %l = %c0 to %m1 step %c1 : i64 {
      %a = llvm.getelementptr %wd[%l] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %cnt = arith.subi %n, %l : i64
      %s = func.call @dot64(%a, %wd, %cnt) : (!llvm.ptr, !llvm.ptr, i64) -> f64
      layout.store %s, %e, @flac_enc::@autoc[%l] : f64, !llvm.ptr
    }
    return
  }

  // Levinson-Durbin recursion over e.autoc (libFLAC
  // FLAC__lpc_compute_lp_coefficients): predictor of every order o + 1 into
  // e.lp row o and its error into e.err[o].  Returns the number of usable
  // orders (the recursion stops after an order with zero error).
  func.func private @levinson(%e: !llvm.ptr, %maxo: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %true = arith.constant true
    %lpc = llvm.alloca %c32 x f64 : (i64) -> !llvm.ptr
    %a0 = layout.load %e, @flac_enc::@autoc[%c0] : !llvm.ptr -> f64
    %r:3 = scf.while (%i = %c0, %err = %a0, %go = %true) : (i64, f64, i1) -> (i64, f64, i1) {
      %more = arith.cmpi ult, %i, %maxo : i64
      %g = arith.andi %more, %go : i1
      scf.condition(%g) %i, %err, %go : i64, f64, i1
    } do {
    ^bb0(%i: i64, %err: f64, %go: i1):
      %i1 = arith.addi %i, %c1 : i64
      %ai1 = layout.load %e, @flac_enc::@autoc[%i1] : !llvm.ptr -> f64
      %r0 = arith.negf %ai1 : f64
      %rs = scf.for %j = %c0 to %i step %c1 iter_args(%acc = %r0) -> (f64) : i64 {
        %lp = llvm.getelementptr %lpc[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %lv = llvm.load %lp : !llvm.ptr -> f64
        %ij = arith.subi %i, %j : i64
        %av = layout.load %e, @flac_enc::@autoc[%ij] : !llvm.ptr -> f64
        %p = arith.mulf %lv, %av : f64
        %na = arith.subf %acc, %p : f64
        scf.yield %na : f64
      }
      %rr = arith.divf %rs, %err : f64
      %ip = llvm.getelementptr %lpc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %rr, %ip : f64, !llvm.ptr
      %c2 = arith.constant 2 : i64
      %hi = arith.divui %i, %c2 : i64
      scf.for %j = %c0 to %hi step %c1 : i64 {
        %jp = llvm.getelementptr %lpc[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %k0 = arith.subi %i, %c1 : i64
        %k = arith.subi %k0, %j : i64
        %kp = llvm.getelementptr %lpc[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %tj = llvm.load %jp : !llvm.ptr -> f64
        %tk = llvm.load %kp : !llvm.ptr -> f64
        %dj = arith.mulf %rr, %tk : f64
        %nj = arith.addf %tj, %dj : f64
        %dk = arith.mulf %rr, %tj : f64
        %nk = arith.addf %tk, %dk : f64
        llvm.store %nj, %jp : f64, !llvm.ptr
        llvm.store %nk, %kp : f64, !llvm.ptr
      }
      %odd0 = arith.andi %i, %c1 : i64
      %odd = arith.cmpi ne, %odd0, %c0 : i64
      scf.if %odd {
        %mp = llvm.getelementptr %lpc[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %mv = llvm.load %mp : !llvm.ptr -> f64
        %d = arith.mulf %mv, %rr : f64
        %nv = arith.addf %mv, %d : f64
        llvm.store %nv, %mp : f64, !llvm.ptr
      }
      %r2 = arith.mulf %rr, %rr : f64
      %f = arith.subf %one, %r2 : f64
      %nerr = arith.mulf %err, %f : f64
      %row = arith.muli %i, %c32 : i64
      scf.for %j = %c0 to %i1 step %c1 : i64 {
        %lp = llvm.getelementptr %lpc[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %lv = llvm.load %lp : !llvm.ptr -> f64
        %nl = arith.negf %lv : f64
        %idx = arith.addi %row, %j : i64
        layout.store %nl, %e, @flac_enc::@lp[%idx] : f64, !llvm.ptr
      }
      layout.store %nerr, %e, @flac_enc::@err[%i] : f64, !llvm.ptr
      %pos = arith.cmpf ogt, %nerr, %zero : f64
      scf.yield %i1, %nerr, %pos : i64, f64, i1
    }
    return %r#0 : i64
  }

  // libFLAC's order estimate (FLAC__lpc_compute_best_order).
  func.func private @best_order(%e: !llvm.ptr, %orders: i64, %n: i64, %overhead: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %half = arith.constant 0.5 : f64
    %huge = arith.constant 1.0e300 : f64
    %nf = arith.sitofp %n : i64 to f64
    %scale = arith.divf %half, %nf : f64
    %r:2 = scf.for %o = %c0 to %orders step %c1 iter_args(%bb = %huge, %bo = %c1) -> (f64, i64) : i64 {
      %err = layout.load %e, @flac_enc::@err[%o] : !llvm.ptr -> f64
      %pos = arith.cmpf ogt, %err, %zero : f64
      %se = arith.mulf %err, %scale : f64
      %safe = arith.select %pos, %se, %half : f64
      %l = math.log2 %safe : f64
      %hb = arith.mulf %l, %half : f64
      %bps0 = arith.maximumf %hb, %zero : f64
      %bps = arith.select %pos, %bps0, %zero : f64
      %o1 = arith.addi %o, %c1 : i64
      %rest = arith.subi %n, %o1 : i64
      %rf = arith.sitofp %rest : i64 to f64
      %ov = arith.muli %o1, %overhead : i64
      %ovf = arith.sitofp %ov : i64 to f64
      %b0 = arith.mulf %bps, %rf : f64
      %bits = arith.addf %b0, %ovf : f64
      %better = arith.cmpf olt, %bits, %bb : f64
      %nb = arith.select %better, %bits, %bb : f64
      %no = arith.select %better, %o1, %bo : i64
      scf.yield %nb, %no : f64, i64
    }
    return %r#1 : i64
  }

  // Quantises the order-o predictor to prec-bit coefficients in coef
  // (libFLAC FLAC__lpc_quantize_coefficients, error feedback, round half
  // away from zero); returns the shift, or -1 when it would be negative or
  // the predictor is zero.
  func.func private @quantize(%e: !llvm.ptr, %o: i64, %prec: i64, %coef: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c52 = arith.constant 52 : i64
    %c1022 = arith.constant 1022 : i64
    %c2047 = arith.constant 2047 : i64
    %m1 = arith.constant -1 : i64
    %zero = arith.constant 0.0 : f64
    %halfq = arith.constant 0.5 : f64
    %row0 = arith.subi %o, %c1 : i64
    %row = arith.muli %row0, %c32 : i64
    %cmax = scf.for %j = %c0 to %o step %c1 iter_args(%m = %zero) -> (f64) : i64 {
      %idx = arith.addi %row, %j : i64
      %v = layout.load %e, @flac_enc::@lp[%idx] : !llvm.ptr -> f64
      %a = math.absf %v : f64
      %nm = arith.maximumf %m, %a : f64
      scf.yield %nm : f64
    }
    %bits = arith.bitcast %cmax : f64 to i64
    %ef = arith.shrui %bits, %c52 : i64
    %ex = arith.andi %ef, %c2047 : i64
    %normal = arith.cmpi ne, %ex, %c0 : i64
    %finite = arith.cmpi ne, %ex, %c2047 : i64
    %usable = arith.andi %normal, %finite : i1
    // frexp exponent: cmax = m 2^fe with m in [0.5, 1).
    %fe = arith.subi %ex, %c1022 : i64
    %p1 = arith.subi %prec, %c1 : i64
    %sh0 = arith.subi %p1, %fe : i64
    %shift = arith.minsi %sh0, %c15 : i64
    %nonneg = arith.cmpi sge, %shift, %c0 : i64
    %ok = arith.andi %usable, %nonneg : i1
    %r = scf.if %ok -> (i64) {
      %qm = arith.shli %c1, %p1 : i64
      %qmax = arith.subi %qm, %c1 : i64
      %qmin = arith.subi %c0, %qm : i64
      %scale0 = arith.shli %c1, %shift : i64
      %scale = arith.sitofp %scale0 : i64 to f64
      %fin = scf.for %j = %c0 to %o step %c1 iter_args(%err = %zero) -> (f64) : i64 {
        %idx = arith.addi %row, %j : i64
        %v = layout.load %e, @flac_enc::@lp[%idx] : !llvm.ptr -> f64
        %sv = arith.mulf %v, %scale : f64
        %e1 = arith.addf %err, %sv : f64
        // Round half away from zero: truncate, then step out when the
        // dropped fraction is at least one half.
        %qt = arith.fptosi %e1 : f64 to i64
        %qtf = arith.sitofp %qt : i64 to f64
        %frac = arith.subf %e1, %qtf : f64
        %fa = math.absf %frac : f64
        %up = arith.cmpf oge, %fa, %halfq : f64
        %negq = arith.cmpf olt, %e1, %zero : f64
        %stepq = arith.select %negq, %m1, %c1 : i64
        %qs = arith.addi %qt, %stepq : i64
        %qi = arith.select %up, %qs, %qt : i64
        %qa = arith.maxsi %qi, %qmin : i64
        %q = arith.minsi %qa, %qmax : i64
        func.call @st32(%coef, %j, %q) : (!llvm.ptr, i64, i64) -> ()
        %qf = arith.sitofp %q : i64 to f64
        %e2 = arith.subf %e1, %qf : f64
        scf.yield %e2 : f64
      }
      scf.yield %shift : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  //===-- subframe search ---------------------------------------------------===//

  // Keeps the candidate (subs[8]) as signal s's best when it is smaller.
  func.func private @keep(%e: !llvm.ptr, %s: i64) {
    %c8 = arith.constant 8 : i64
    %best = layout.load %e, @flac_enc::@subs[%s] : !llvm.ptr -> !llvm.ptr
    %cand = layout.load %e, @flac_enc::@subs[%c8] : !llvm.ptr -> !llvm.ptr
    %bb = layout.load %best, @fe_sub::@bits : !llvm.ptr -> i64
    %cb = layout.load %cand, @fe_sub::@bits : !llvm.ptr -> i64
    %better = arith.cmpi slt, %cb, %bb : i64
    scf.if %better {
      layout.store %cand, %e, @flac_enc::@subs[%s] : !llvm.ptr, !llvm.ptr
      layout.store %best, %e, @flac_enc::@subs[%c8] : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // Header fields common to a candidate.
  func.func private @cand_init(%cand: !llvm.ptr, %type: i64, %order: i64, %w: i64, %b: i64) {
    layout.store %type, %cand, @fe_sub::@type : i64, !llvm.ptr
    layout.store %order, %cand, @fe_sub::@order : i64, !llvm.ptr
    layout.store %w, %cand, @fe_sub::@wasted : i64, !llvm.ptr
    layout.store %b, %cand, @fe_sub::@sbps : i64, !llvm.ptr
    return
  }

  // FIXED order o for xs as the candidate of signal s.
  func.func private @try_fixed(%e: !llvm.ptr, %s: i64, %xs: !llvm.ptr, %n: i64, %o: i64, %w: i64, %b: i64) {
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %cand = layout.load %e, @flac_enc::@subs[%c8] : !llvm.ptr -> !llvm.ptr
    %res = layout.load %cand, @fe_sub::@res : !llvm.ptr -> !llvm.ptr
    func.call @fixed_res(%xs, %n, %o, %res) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    func.call @cand_init(%cand, %c2, %o, %w, %b) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %rb = func.call @rice_plan(%e, %cand, %n, %o) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %wu = arith.addi %c8, %w : i64
    %warm = arith.muli %o, %b : i64
    %h = arith.addi %wu, %warm : i64
    %bits = arith.addi %h, %rb : i64
    layout.store %bits, %cand, @fe_sub::@bits : i64, !llvm.ptr
    func.call @keep(%e, %s) : (!llvm.ptr, i64) -> ()
    return
  }

  // LPC order o at precision prec from e.lp as the candidate of signal s;
  // returns its size in bits (a huge value when it cannot be coded).
  func.func private @try_lpc(%e: !llvm.ptr, %s: i64, %xs: !llvm.ptr, %n: i64, %o: i64, %prec: i64, %w: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %big = arith.constant 4611686018427387904 : i64
    %cand = layout.load %e, @flac_enc::@subs[%c8] : !llvm.ptr -> !llvm.ptr
    %res = layout.load %cand, @fe_sub::@res : !llvm.ptr -> !llvm.ptr
    %coef = layout.addr %cand, @fe_sub::@coef[%c0] : !llvm.ptr
    %shift = func.call @quantize(%e, %o, %prec, %coef) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %qok = arith.cmpi sge, %shift, %c0 : i64
    %r = scf.if %qok -> (i64) {
      %ok = func.call @lpc_res(%xs, %n, %o, %coef, %shift, %res) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i1
      %rr = scf.if %ok -> (i64) {
        func.call @cand_init(%cand, %c3, %o, %w, %b) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        layout.store %prec, %cand, @fe_sub::@prec : i64, !llvm.ptr
        layout.store %shift, %cand, @fe_sub::@shift : i64, !llvm.ptr
        %rb = func.call @rice_plan(%e, %cand, %n, %o) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %wu = arith.addi %c8, %w : i64
        %warm = arith.muli %o, %b : i64
        %cbits = arith.muli %o, %prec : i64
        %h0 = arith.addi %wu, %warm : i64
        %h1 = arith.addi %h0, %cbits : i64
        %h2 = arith.addi %h1, %c9 : i64
        %bits = arith.addi %h2, %rb : i64
        layout.store %bits, %cand, @fe_sub::@bits : i64, !llvm.ptr
        func.call @keep(%e, %s) : (!llvm.ptr, i64) -> ()
        scf.yield %bits : i64
      } else {
        scf.yield %big : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %big : i64
    }
    return %r : i64
  }

  // libFLAC's default coefficient precision for an n-sample block.
  func.func private @default_prec(%n: i64) -> i64 {
    %c192 = arith.constant 192 : i64
    %c384 = arith.constant 384 : i64
    %c576 = arith.constant 576 : i64
    %c1152 = arith.constant 1152 : i64
    %c2304 = arith.constant 2304 : i64
    %c4608 = arith.constant 4608 : i64
    %p7 = arith.constant 7 : i64
    %p8 = arith.constant 8 : i64
    %p9 = arith.constant 9 : i64
    %p10 = arith.constant 10 : i64
    %p11 = arith.constant 11 : i64
    %p12 = arith.constant 12 : i64
    %p13 = arith.constant 13 : i64
    %l6 = arith.cmpi ule, %n, %c4608 : i64
    %r6 = arith.select %l6, %p12, %p13 : i64
    %l5 = arith.cmpi ule, %n, %c2304 : i64
    %r5 = arith.select %l5, %p11, %r6 : i64
    %l4 = arith.cmpi ule, %n, %c1152 : i64
    %r4 = arith.select %l4, %p10, %r5 : i64
    %l3 = arith.cmpi ule, %n, %c576 : i64
    %r3 = arith.select %l3, %p9, %r4 : i64
    %l2 = arith.cmpi ule, %n, %c384 : i64
    %r2 = arith.select %l2, %p8, %r3 : i64
    %l1 = arith.cmpi ule, %n, %c192 : i64
    %r1 = arith.select %l1, %p7, %r2 : i64
    return %r1 : i64
  }

  // Best subframe for signal s (x: n i32 samples of sbps bits) into
  // subs[s].
  func.func private @analyse(%e: !llvm.ptr, %s: i64, %x: !llvm.ptr, %n: i64, %sbps: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %big = arith.constant 4611686018427387904 : i64
    %x0 = func.call @ld32(%x, %c0) : (!llvm.ptr, i64) -> i64
    %st:2 = scf.for %i = %c0 to %n step %c1 iter_args(%or = %c0, %same = %true) -> (i64, i1) : i64 {
      %v = func.call @ld32(%x, %i) : (!llvm.ptr, i64) -> i64
      %no = arith.ori %or, %v : i64
      %eq = arith.cmpi eq, %v, %x0 : i64
      %ns = arith.andi %same, %eq : i1
      scf.yield %no, %ns : i64, i1
    }
    %sub = layout.load %e, @flac_enc::@subs[%s] : !llvm.ptr -> !llvm.ptr
    %sres = layout.load %sub, @fe_sub::@res : !llvm.ptr -> !llvm.ptr
    cf.cond_br %st#1, ^constant, ^general
  ^constant:
    func.call @cand_init(%sub, %c0, %c0, %c0, %sbps) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %cb = arith.addi %c8, %sbps : i64
    layout.store %cb, %sub, @fe_sub::@bits : i64, !llvm.ptr
    func.call @st32(%sres, %c0, %x0) : (!llvm.ptr, i64, i64) -> ()
    return
  ^general:
    // Wasted bits: trailing zeros common to every sample.
    %tz = math.cttz %st#0 : i64
    %sb1 = arith.subi %sbps, %c1 : i64
    %w = arith.minui %tz, %sb1 : i64
    %b = arith.subi %sbps, %w : i64
    %xs = layout.load %e, @flac_enc::@xs : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @ld32(%x, %i) : (!llvm.ptr, i64) -> i64
      %sv = arith.shrsi %v, %w : i64
      func.call @st32(%xs, %i, %sv) : (!llvm.ptr, i64, i64) -> ()
      func.call @st32(%sres, %i, %sv) : (!llvm.ptr, i64, i64) -> ()
    }
    // VERBATIM is the baseline.
    func.call @cand_init(%sub, %c1, %c0, %w, %b) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %vb0 = arith.muli %n, %b : i64
    %vb1 = arith.addi %vb0, %c8 : i64
    %vb = arith.addi %vb1, %w : i64
    layout.store %vb, %sub, @fe_sub::@bits : i64, !llvm.ptr
    %fixable = arith.cmpi ugt, %n, %c4 : i64
    %exh = layout.load %e, @flac_enc::@exh : !llvm.ptr -> i64
    %isexh = arith.cmpi ne, %exh, %c0 : i64
    scf.if %fixable {
      scf.if %isexh {
        scf.for %o = %c0 to %c5 step %c1 : i64 {
          func.call @try_fixed(%e, %s, %xs, %n, %o, %w, %b) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> ()
        }
      } else {
        %o = func.call @fixed_order(%xs, %n) : (!llvm.ptr, i64) -> i64
        func.call @try_fixed(%e, %s, %xs, %n, %o, %w, %b) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> ()
      }
    }
    %maxlpc = layout.load %e, @flac_enc::@maxlpc : !llvm.ptr -> i64
    %nm1 = arith.subi %n, %c1 : i64
    %maxo = arith.minui %maxlpc, %nm1 : i64
    %haslpc = arith.cmpi ugt, %maxo, %c0 : i64
    %lpcok = arith.andi %haslpc, %fixable : i1
    %nwin = layout.load %e, @flac_enc::@nwin : !llvm.ptr -> i64
    %ps = layout.load %e, @flac_enc::@psearch : !llvm.ptr -> i64
    %isps = arith.cmpi ne, %ps, %c0 : i64
    %zero = arith.constant 0.0 : f64
    %prec = func.call @default_prec(%n) : (i64) -> i64
    scf.if %lpcok {
      scf.for %k = %c0 to %nwin step %c1 : i64 {
        func.call @autocorr(%e, %xs, %n, %k, %maxo) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
        %a0 = layout.load %e, @flac_enc::@autoc[%c0] : !llvm.ptr -> f64
        %energy = arith.cmpf ogt, %a0, %zero : f64
        scf.if %energy {
          %orders = func.call @levinson(%e, %maxo) : (!llvm.ptr, i64) -> i64
          // Best order of this window: (bits, order).
          %bo:2 = scf.if %isexh -> (i64, i64) {
            %o1 = arith.addi %orders, %c1 : i64
            %bb:2 = scf.for %o = %c1 to %o1 step %c1 iter_args(%bbits = %big, %bord = %c1) -> (i64, i64) : i64 {
              %bits = func.call @try_lpc(%e, %s, %xs, %n, %o, %prec, %w, %b) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
              %better = arith.cmpi slt, %bits, %bbits : i64
              %nb = arith.select %better, %bits, %bbits : i64
              %no = arith.select %better, %o, %bord : i64
              scf.yield %nb, %no : i64, i64
            }
            scf.yield %bb#0, %bb#1 : i64, i64
          } else {
            %ov = arith.addi %b, %prec : i64
            %o = func.call @best_order(%e, %orders, %n, %ov) : (!llvm.ptr, i64, i64, i64) -> i64
            %bits = func.call @try_lpc(%e, %s, %xs, %n, %o, %prec, %w, %b) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
            scf.yield %bits, %o : i64, i64
          }
          scf.if %isps {
            %c15 = arith.constant 15 : i64
            %c16p = arith.constant 16 : i64
            scf.for %p = %c5 to %c16p step %c1 : i64 {
              %other = arith.cmpi ne, %p, %prec : i64
              scf.if %other {
                %bits = func.call @try_lpc(%e, %s, %xs, %n, %bo#1, %p, %w, %b) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
              }
            }
          }
        }
      }
    }
    return
  }

  //===-- frame writer ------------------------------------------------------===//

  // Frame header (RFC 9639 section 9.1) for block n, frame number num and
  // channel assignment, with its CRC-8.
  func.func private @write_header(%e: !llvm.ptr, %n: i64, %num: i64, %assign: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c576 = arith.constant 576 : i64
    %c1000 = arith.constant 1000 : i64
    %c65535 = arith.constant 65535 : i64
    %sync = arith.constant 65528 : i64
    %start = layout.load %e, @flac_enc::@pos : !llvm.ptr -> i64
    func.call @put(%e, %sync, %c16) : (!llvm.ptr, i64, i64) -> ()
    // Block size code: 192, 576 << k (1-4 -> 2-5), 256 << k (8-15), else
    // 6 / 7 with the size - 1 after the number.
    %nm1 = arith.subi %n, %c1 : i64
    %pow2 = arith.andi %n, %nm1 : i64
    %isp2 = arith.cmpi eq, %pow2, %c0 : i64
    %lg = func.call @bitlen(%n) : (i64) -> i64
    %lg1 = arith.subi %lg, %c1 : i64
    %b256 = arith.subi %lg1, %c8 : i64
    %r256 = arith.cmpi ule, %b256, %c7 : i64
    %cp2 = arith.addi %b256, %c8 : i64
    %q576 = arith.divui %n, %c576 : i64
    %m576 = arith.remui %n, %c576 : i64
    %e576 = arith.cmpi eq, %m576, %c0 : i64
    %q1 = arith.subi %q576, %c1 : i64
    %qq = arith.andi %q576, %q1 : i64
    %qp2 = arith.cmpi eq, %qq, %c0 : i64
    %ql = func.call @bitlen(%q576) : (i64) -> i64
    %qok = arith.cmpi ule, %ql, %c4 : i64
    %qnz = arith.cmpi ne, %q576, %c0 : i64
    %a576a = arith.andi %e576, %qp2 : i1
    %a576b = arith.andi %a576a, %qok : i1
    %a576 = arith.andi %a576b, %qnz : i1
    %c576c = arith.addi %ql, %c1 : i64
    %is192 = arith.cmpi eq, %n, %c192 : i64
    %small = arith.cmpi ule, %n, %c256 : i64
    %bc0 = arith.select %small, %c6, %c7 : i64
    %p2ok = arith.andi %isp2, %r256 : i1
    %bc1 = arith.select %p2ok, %cp2, %bc0 : i64
    %bc2 = arith.select %a576, %c576c, %bc1 : i64
    %bcode = arith.select %is192, %c1, %bc2 : i64
    // Sample rate code.
    %rate = layout.load %e, @flac_enc::@rate : !llvm.ptr -> i64
    %rt = llvm.mlir.addressof @fe_rates : !llvm.ptr
    %tcode = scf.for %i = %c0 to %c11 step %c1 iter_args(%c = %c0) -> (i64) : i64 {
      %v = func.call @tab(%rt, %i) : (!llvm.ptr, i64) -> i64
      %hit = arith.cmpi eq, %v, %rate : i64
      %i1 = arith.addi %i, %c1 : i64
      %nc = arith.select %hit, %i1, %c : i64
      scf.yield %nc : i64
    }
    %khz = arith.divui %rate, %c1000 : i64
    %kr = arith.remui %rate, %c1000 : i64
    %kz = arith.cmpi eq, %kr, %c0 : i64
    %k8 = arith.cmpi ule, %khz, %c255 : i64
    %use12 = arith.andi %kz, %k8 : i1
    %use13 = arith.cmpi ule, %rate, %c65535 : i64
    %tens = arith.divui %rate, %c10 : i64
    %tr = arith.remui %rate, %c10 : i64
    %tz = arith.cmpi eq, %tr, %c0 : i64
    %t16 = arith.cmpi ule, %tens, %c65535 : i64
    %use14 = arith.andi %tz, %t16 : i1
    %r14 = arith.select %use14, %c14, %c0 : i64
    %r13 = arith.select %use13, %c13, %r14 : i64
    %r12 = arith.select %use12, %c12, %r13 : i64
    %intab = arith.cmpi ne, %tcode, %c0 : i64
    %rcode = arith.select %intab, %tcode, %r12 : i64
    %b2 = arith.shli %bcode, %c4 : i64
    %b2v = arith.ori %b2, %rcode : i64
    func.call @put(%e, %b2v, %c8) : (!llvm.ptr, i64, i64) -> ()
    // Channel assignment, 16 bits per sample (code 4), reserved 0.
    %a4 = arith.shli %assign, %c4 : i64
    %b3 = arith.ori %a4, %c8 : i64
    func.call @put(%e, %b3, %c8) : (!llvm.ptr, i64, i64) -> ()
    // Frame number: UTF-8-style, m bytes hold 5m + 1 bits (m >= 2).
    %one = arith.cmpi ult, %num, %c128 : i64
    scf.if %one {
      func.call @put(%e, %num, %c8) : (!llvm.ptr, i64, i64) -> ()
    } else {
      %m = scf.while (%k = %c2) : (i64) -> (i64) {
        %k5 = arith.muli %k, %c5 : i64
        %kb = arith.addi %k5, %c1 : i64
        %lim = arith.shli %c1, %kb : i64
        %over = arith.cmpi uge, %num, %lim : i64
        scf.condition(%over) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      %mm1 = arith.subi %m, %c1 : i64
      %sh = arith.muli %mm1, %c6 : i64
      %lead = arith.shrui %num, %sh : i64
      %ms = arith.subi %c8, %m : i64
      %ones0 = arith.shli %c255, %ms : i64
      %ones = arith.andi %ones0, %c255 : i64
      %fb = arith.ori %ones, %lead : i64
      func.call @put(%e, %fb, %c8) : (!llvm.ptr, i64, i64) -> ()
      scf.for %j = %c1 to %m step %c1 : i64 {
        %r = arith.subi %m, %j : i64
        %r1 = arith.subi %r, %c1 : i64
        %s6 = arith.muli %r1, %c6 : i64
        %v = arith.shrui %num, %s6 : i64
        %v6 = arith.andi %v, %c63 : i64
        %cb = arith.ori %v6, %c128 : i64
        func.call @put(%e, %cb, %c8) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %is6 = arith.cmpi eq, %bcode, %c6 : i64
    %is7 = arith.cmpi eq, %bcode, %c7 : i64
    scf.if %is6 {
      func.call @put(%e, %nm1, %c8) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.if %is7 {
      func.call @put(%e, %nm1, %c16) : (!llvm.ptr, i64, i64) -> ()
    }
    %w12 = arith.cmpi eq, %rcode, %c12 : i64
    %w13 = arith.cmpi eq, %rcode, %c13 : i64
    %w14 = arith.cmpi eq, %rcode, %c14 : i64
    scf.if %w12 {
      func.call @put(%e, %khz, %c8) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.if %w13 {
      func.call @put(%e, %rate, %c16) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.if %w14 {
      func.call @put(%e, %tens, %c16) : (!llvm.ptr, i64, i64) -> ()
    }
    %end = layout.load %e, @flac_enc::@pos : !llvm.ptr -> i64
    %cap = layout.load %e, @flac_enc::@cap : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %end, %cap : i64
    %crc = scf.if %fits -> (i64) {
      %out = layout.load %e, @flac_enc::@out : !llvm.ptr -> !llvm.ptr
      %hp = llvm.getelementptr %out[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hl = arith.subi %end, %start : i64
      %c = func.call @flac_crc8(%hp, %hl) : (!llvm.ptr, i64) -> i64
      scf.yield %c : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @put(%e, %crc, %c8) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Residual section of sub for n samples.
  func.func private @write_residual(%e: !llvm.ptr, %sub: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %c31 = arith.constant 31 : i64
    %c64 = arith.constant 64 : i64
    %res = layout.load %sub, @fe_sub::@res : !llvm.ptr -> !llvm.ptr
    %order = layout.load %sub, @fe_sub::@order : !llvm.ptr -> i64
    %rice2 = layout.load %sub, @fe_sub::@rice2 : !llvm.ptr -> i64
    %po = layout.load %sub, @fe_sub::@porder : !llvm.ptr -> i64
    func.call @put(%e, %rice2, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %po, %c4) : (!llvm.ptr, i64, i64) -> ()
    %wide = arith.cmpi ne, %rice2, %c0 : i64
    %pbits = arith.select %wide, %c5, %c4 : i64
    %esc = arith.select %wide, %c31, %c15 : i64
    %np = arith.shli %c1, %po : i64
    %psz = arith.shrui %n, %po : i64
    scf.for %p = %c0 to %np step %c1 : i64 {
      %first = arith.cmpi eq, %p, %c0 : i64
      %ps = arith.muli %p, %psz : i64
      %start = arith.select %first, %order, %ps : i64
      %stop = arith.addi %ps, %psz : i64
      %pv16 = layout.load %sub, @fe_sub::@param[%p] : !llvm.ptr -> i16
      %pv = arith.extui %pv16 : i16 to i64
      %isesc = arith.cmpi uge, %pv, %c64 : i64
      scf.if %isesc {
        %w = arith.subi %pv, %c64 : i64
        func.call @put(%e, %esc, %pbits) : (!llvm.ptr, i64, i64) -> ()
        func.call @put(%e, %w, %c5) : (!llvm.ptr, i64, i64) -> ()
        scf.for %i = %start to %stop step %c1 : i64 {
          %r = func.call @ld32(%res, %i) : (!llvm.ptr, i64) -> i64
          func.call @put(%e, %r, %w) : (!llvm.ptr, i64, i64) -> ()
        }
      } else {
        func.call @put(%e, %pv, %pbits) : (!llvm.ptr, i64, i64) -> ()
        scf.for %i = %start to %stop step %c1 : i64 {
          %r = func.call @ld32(%res, %i) : (!llvm.ptr, i64) -> i64
          %u = func.call @fold(%r) : (i64) -> i64
          func.call @put_rice(%e, %u, %pv) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    return
  }

  // Subframe (RFC 9639 section 9.2) of signal s.
  func.func private @write_sub(%e: !llvm.ptr, %s: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c31 = arith.constant 31 : i64
    %sub = layout.load %e, @flac_enc::@subs[%s] : !llvm.ptr -> !llvm.ptr
    %type = layout.load %sub, @fe_sub::@type : !llvm.ptr -> i64
    %w = layout.load %sub, @fe_sub::@wasted : !llvm.ptr -> i64
    %b = layout.load %sub, @fe_sub::@sbps : !llvm.ptr -> i64
    %order = layout.load %sub, @fe_sub::@order : !llvm.ptr -> i64
    %res = layout.load %sub, @fe_sub::@res : !llvm.ptr -> !llvm.ptr
    %isfix = arith.cmpi eq, %type, %c2 : i64
    %islpc = arith.cmpi eq, %type, %c3 : i64
    %fcode = arith.addi %order, %c8 : i64
    %lcode = arith.addi %order, %c31 : i64
    %t0 = arith.select %isfix, %fcode, %type : i64
    %code = arith.select %islpc, %lcode, %t0 : i64
    %hasw = arith.cmpi ne, %w, %c0 : i64
    %wf = arith.extui %hasw : i1 to i64
    %h0 = arith.shli %code, %c1 : i64
    %h = arith.ori %h0, %wf : i64
    func.call @put(%e, %h, %c8) : (!llvm.ptr, i64, i64) -> ()
    scf.if %hasw {
      func.call @put(%e, %c1, %w) : (!llvm.ptr, i64, i64) -> ()
    }
    %isconst = arith.cmpi eq, %type, %c0 : i64
    %isverb = arith.cmpi eq, %type, %c1 : i64
    %one = arith.select %isconst, %c1, %order : i64
    %count = arith.select %isverb, %n, %one : i64
    scf.for %i = %c0 to %count step %c1 : i64 {
      %v = func.call @ld32(%res, %i) : (!llvm.ptr, i64) -> i64
      func.call @put(%e, %v, %b) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.if %islpc {
      %prec = layout.load %sub, @fe_sub::@prec : !llvm.ptr -> i64
      %shift = layout.load %sub, @fe_sub::@shift : !llvm.ptr -> i64
      %p1 = arith.subi %prec, %c1 : i64
      func.call @put(%e, %p1, %c4) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%e, %shift, %c5) : (!llvm.ptr, i64, i64) -> ()
      scf.for %j = %c0 to %order step %c1 : i64 {
        %q32 = layout.load %sub, @fe_sub::@coef[%j] : !llvm.ptr -> i32
        %q = arith.extsi %q32 : i32 to i64
        func.call @put(%e, %q, %prec) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %pred = arith.ori %isfix, %islpc : i1
    scf.if %pred {
      func.call @write_residual(%e, %sub, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @sub_bits(%e: !llvm.ptr, %s: i64) -> i64 {
    %sub = layout.load %e, @flac_enc::@subs[%s] : !llvm.ptr -> !llvm.ptr
    %b = layout.load %sub, @fe_sub::@bits : !llvm.ptr -> i64
    return %b : i64
  }

  // Encodes the n frames at src (interleaved) as frame number num.
  func.func private @encode_frame(%e: !llvm.ptr, %src: !llvm.ptr, %n: i64, %num: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %ch = layout.load %e, @flac_enc::@channels : !llvm.ptr -> i64
    %bs = layout.load %e, @flac_enc::@bs : !llvm.ptr -> i64
    %sig = layout.load %e, @flac_enc::@sig : !llvm.ptr -> !llvm.ptr
    %ms0 = layout.load %e, @flac_enc::@ms : !llvm.ptr -> i64
    %two = arith.cmpi eq, %ch, %c2 : i64
    %msl = arith.cmpi ne, %ms0, %c0 : i64
    %ms = arith.andi %two, %msl : i1
    scf.for %i = %c0 to %n step %c1 : i64 {
      %base = arith.muli %i, %ch : i64
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %si = arith.addi %base, %c : i64
        %sp = llvm.getelementptr %src[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %v16 = llvm.load %sp : !llvm.ptr -> i16
        %v = arith.extsi %v16 : i16 to i64
        %co = arith.muli %c, %bs : i64
        %di = arith.addi %co, %i : i64
        func.call @st32(%sig, %di, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %ms {
        %l = func.call @ld32(%sig, %i) : (!llvm.ptr, i64) -> i64
        %ri = arith.addi %bs, %i : i64
        %r = func.call @ld32(%sig, %ri) : (!llvm.ptr, i64) -> i64
        %sum = arith.addi %l, %r : i64
        %mid = arith.shrsi %sum, %c1 : i64
        %side = arith.subi %l, %r : i64
        %b2 = arith.muli %bs, %c2 : i64
        %mi = arith.addi %b2, %i : i64
        %b3 = arith.muli %bs, %c3 : i64
        %si2 = arith.addi %b3, %i : i64
        func.call @st32(%sig, %mi, %mid) : (!llvm.ptr, i64, i64) -> ()
        func.call @st32(%sig, %si2, %side) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %c4 = arith.constant 4 : i64
    %nsig = arith.select %ms, %c4, %ch : i64
    scf.for %s = %c0 to %nsig step %c1 : i64 {
      %off = arith.muli %s, %bs : i64
      %x = llvm.getelementptr %sig[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %isside = arith.cmpi eq, %s, %c3 : i64
      %sb = arith.select %isside, %c17, %c16 : i64
      func.call @analyse(%e, %s, %x, %n, %sb) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    }
    // Channel assignment and the signals written, in order.
    %chm1 = arith.subi %ch, %c1 : i64
    %pick:3 = scf.if %ms -> (i64, i64, i64) {
      %bl = func.call @sub_bits(%e, %c0) : (!llvm.ptr, i64) -> i64
      %br = func.call @sub_bits(%e, %c1) : (!llvm.ptr, i64) -> i64
      %bm = func.call @sub_bits(%e, %c2) : (!llvm.ptr, i64) -> i64
      %bsd = func.call @sub_bits(%e, %c3) : (!llvm.ptr, i64) -> i64
      %ind = arith.addi %bl, %br : i64
      %lsb = arith.addi %bl, %bsd : i64
      %srb = arith.addi %bsd, %br : i64
      %msb = arith.addi %bm, %bsd : i64
      %l1 = arith.cmpi slt, %lsb, %ind : i64
      %m1 = arith.select %l1, %lsb, %ind : i64
      %a1 = arith.select %l1, %c8, %c1 : i64
      %s1 = arith.select %l1, %c3, %c1 : i64
      %l2 = arith.cmpi slt, %srb, %m1 : i64
      %m2 = arith.select %l2, %srb, %m1 : i64
      %a2 = arith.select %l2, %c9, %a1 : i64
      %f2 = arith.select %l2, %c3, %c0 : i64
      %s2 = arith.select %l2, %c1, %s1 : i64
      %l3 = arith.cmpi slt, %msb, %m2 : i64
      %a3 = arith.select %l3, %c10, %a2 : i64
      %f3 = arith.select %l3, %c2, %f2 : i64
      %s3 = arith.select %l3, %c3, %s2 : i64
      scf.yield %a3, %f3, %s3 : i64, i64, i64
    } else {
      scf.yield %chm1, %c0, %c1 : i64, i64, i64
    }
    // Independent assignment code 1 above means "two channels".
    %indep = arith.cmpi ult, %pick#0, %c8 : i64
    %assign = arith.select %indep, %chm1, %pick#0 : i64
    %start = layout.load %e, @flac_enc::@pos : !llvm.ptr -> i64
    func.call @write_header(%e, %n, %num, %assign) : (!llvm.ptr, i64, i64, i64) -> ()
    scf.if %indep {
      scf.for %c = %c0 to %ch step %c1 : i64 {
        func.call @write_sub(%e, %c, %n) : (!llvm.ptr, i64, i64) -> ()
      }
    } else {
      func.call @write_sub(%e, %pick#1, %n) : (!llvm.ptr, i64, i64) -> ()
      func.call @write_sub(%e, %pick#2, %n) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @align(%e) : (!llvm.ptr) -> ()
    %end = layout.load %e, @flac_enc::@pos : !llvm.ptr -> i64
    %cap = layout.load %e, @flac_enc::@cap : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %end, %cap : i64
    %crc = scf.if %fits -> (i64) {
      %out = layout.load %e, @flac_enc::@out : !llvm.ptr -> !llvm.ptr
      %fp = llvm.getelementptr %out[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %fl = arith.subi %end, %start : i64
      %c = func.call @flac_crc16(%c0, %fp, %fl) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %c : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @put(%e, %crc, %c16) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @free_enc(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %sig = layout.load %e, @flac_enc::@sig : !llvm.ptr -> !llvm.ptr
    %xs = layout.load %e, @flac_enc::@xs : !llvm.ptr -> !llvm.ptr
    %win = layout.load %e, @flac_enc::@win : !llvm.ptr -> !llvm.ptr
    %wd = layout.load %e, @flac_enc::@wd : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%sig) : (!llvm.ptr) -> ()
    llvm.call @free(%xs) : (!llvm.ptr) -> ()
    llvm.call @free(%win) : (!llvm.ptr) -> ()
    llvm.call @free(%wd) : (!llvm.ptr) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %c9 step %c1 : i64 {
      %sub = layout.load %e, @flac_enc::@subs[%i] : !llvm.ptr -> !llvm.ptr
      %live = llvm.icmp "ne" %sub, %null : !llvm.ptr
      scf.if %live {
        %res = layout.load %sub, @fe_sub::@res : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%res) : (!llvm.ptr) -> ()
        llvm.call @free(%sub) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    return
  }

  // Allocates every buffer of e; false when out of memory.
  func.func private @alloc_enc(%e: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %bs = layout.load %e, @flac_enc::@bs : !llvm.ptr -> i64
    %b4 = arith.shli %bs, %c2 : i64
    %b8 = arith.shli %bs, %c3 : i64
    %s8 = arith.muli %b4, %c8 : i64
    %sig = llvm.call @alloc(%s8) : (i64) -> !llvm.ptr
    %xs = llvm.call @alloc(%b4) : (i64) -> !llvm.ptr
    %w2 = arith.muli %b8, %c2 : i64
    %win = llvm.call @alloc(%w2) : (i64) -> !llvm.ptr
    %wd = llvm.call @alloc(%b8) : (i64) -> !llvm.ptr
    layout.store %sig, %e, @flac_enc::@sig : !llvm.ptr, !llvm.ptr
    layout.store %xs, %e, @flac_enc::@xs : !llvm.ptr, !llvm.ptr
    layout.store %win, %e, @flac_enc::@win : !llvm.ptr, !llvm.ptr
    layout.store %wd, %e, @flac_enc::@wd : !llvm.ptr, !llvm.ptr
    %n0 = llvm.icmp "ne" %sig, %null : !llvm.ptr
    %n1 = llvm.icmp "ne" %xs, %null : !llvm.ptr
    %n2 = llvm.icmp "ne" %win, %null : !llvm.ptr
    %n3 = llvm.icmp "ne" %wd, %null : !llvm.ptr
    %a01 = arith.andi %n0, %n1 : i1
    %a23 = arith.andi %n2, %n3 : i1
    %a = arith.andi %a01, %a23 : i1
    %ssz = layout.size @fe_sub
    %ok = scf.for %i = %c0 to %c9 step %c1 iter_args(%good = %a) -> (i1) : i64 {
      %sub = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
      layout.store %sub, %e, @flac_enc::@subs[%i] : !llvm.ptr, !llvm.ptr
      %live = llvm.icmp "ne" %sub, %null : !llvm.ptr
      %g = scf.if %live -> (i1) {
        %res = llvm.call @alloc(%b4) : (i64) -> !llvm.ptr
        layout.store %res, %sub, @fe_sub::@res : !llvm.ptr, !llvm.ptr
        %rl = llvm.icmp "ne" %res, %null : !llvm.ptr
        scf.yield %rl : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %ng = arith.andi %good, %g : i1
      scf.yield %ng : i1
    }
    return %ok : i1
  }

  // Bit writer at absolute position pos (byte aligned).
  func.func private @seek(%e: !llvm.ptr, %pos: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %pos, %e, @flac_enc::@pos : i64, !llvm.ptr
    layout.store %c0, %e, @flac_enc::@nacc : i64, !llvm.ptr
    layout.store %c0, %e, @flac_enc::@acc : i64, !llvm.ptr
    return
  }

  // "fLaC" and the STREAMINFO block (RFC 9639 section 8.2) at offset 0.
  func.func private @write_streaminfo(%e: !llvm.ptr, %frames: i64, %minfr: i64, %maxfr: i64, %md5: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c128 = arith.constant 128 : i64
    %magic = arith.constant 1716281667 : i64
    %mask32 = arith.constant 4294967295 : i64
    func.call @seek(%e, %c0) : (!llvm.ptr, i64) -> ()
    func.call @put(%e, %magic, %c32) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %c128, %c8) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %c34, %c24) : (!llvm.ptr, i64, i64) -> ()
    %bs = layout.load %e, @flac_enc::@bs : !llvm.ptr -> i64
    %rate = layout.load %e, @flac_enc::@rate : !llvm.ptr -> i64
    %ch = layout.load %e, @flac_enc::@channels : !llvm.ptr -> i64
    func.call @put(%e, %bs, %c16) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %bs, %c16) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %minfr, %c24) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %maxfr, %c24) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %rate, %c20) : (!llvm.ptr, i64, i64) -> ()
    %chm1 = arith.subi %ch, %c1 : i64
    func.call @put(%e, %chm1, %c3) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %c15, %c5) : (!llvm.ptr, i64, i64) -> ()
    %thi = arith.shrui %frames, %c32 : i64
    %tlo = arith.andi %frames, %mask32 : i64
    func.call @put(%e, %thi, %c4) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %tlo, %c32) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %bp = llvm.getelementptr %md5[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      func.call @put(%e, %b, %c8) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  //===-- parallel blocks ---------------------------------------------------===//
  //
  // Every frame starts byte-aligned and carries its own number, so blocks
  // encode independently (libFLAC 1.5's multithreaded encoder works the
  // same way).  Rounds of up to 64 blocks: groups of up to 4 blocks are the
  // iterations of a work.parallel_for, each with its own encoder state
  // (scratch, window cache) writing into its own buffer of the verbatim
  // bound; then the frame sizes give the offsets (prefix sum, minimum and
  // maximum frame size) and the groups are copied into place in parallel.
  // The stream equals the serial one byte for byte.

  // MD5 task: {digest, src, bytes} as i64 words.
  func.func private @md5_task(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %d = llvm.load %a : !llvm.ptr -> i64
    %sp = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    %np = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %dp = llvm.inttoptr %d : i64 to !llvm.ptr
    %src = llvm.inttoptr %s : i64 to !llvm.ptr
    func.call @md5_digest(%dp, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  // A worker copy of e's configuration with its own buffers and a cap-byte
  // output; null when out of memory.
  func.func private @worker_new(%e: !llvm.ptr, %cap: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @flac_enc
    %st = llvm.call @alloc(%esz) : (i64) -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^ret(%null : !llvm.ptr), ^copy
  ^copy:
    %u = llvm.call @memcpy(%st, %e, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %c0, %st, @flac_enc::@wlen : i64, !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    layout.store %out, %st, @flac_enc::@out : !llvm.ptr, !llvm.ptr
    layout.store %cap, %st, @flac_enc::@cap : i64, !llvm.ptr
    func.call @seek(%st, %c0) : (!llvm.ptr, i64) -> ()
    %ok = func.call @alloc_enc(%st) : (!llvm.ptr) -> i1
    %outok = llvm.icmp "ne" %out, %null : !llvm.ptr
    %good = arith.andi %ok, %outok : i1
    cf.cond_br %good, ^ret(%st : !llvm.ptr), ^fail
  ^fail:
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    func.call @free_enc(%st) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func private @ldp(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %v = llvm.load %a : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }

  // Frames 0 .. nblk - 1 into e's output from byte 42, e.pos at the end:
  // (0 or -ENOMEM, minimum frame size, maximum frame size).
  func.func private @encode_blocks(%e: !llvm.ptr, %src: !llvm.ptr, %frames: i64, %nblk: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c32 = arith.constant 32 : i64
    %c42 = arith.constant 42 : i64
    %round = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %enomem = arith.constant -12 : i64
    %big = arith.constant 4611686018427387904 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %bs = layout.load %e, @flac_enc::@bs : !llvm.ptr -> i64
    %ch = layout.load %e, @flac_enc::@channels : !llvm.ptr -> i64
    %out = layout.load %e, @flac_enc::@out : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %e, @flac_enc::@cap : !llvm.ptr -> i64
    // A frame is never larger than its verbatim form: header and CRCs, and
    // per channel a subframe header and bs samples of up to 17 bits.
    %vb0 = arith.muli %bs, %c17 : i64
    %vb1 = arith.divui %vb0, %c8 : i64
    %vb2 = arith.addi %vb1, %c8 : i64
    %vb3 = arith.muli %vb2, %ch : i64
    %bound = arith.addi %vb3, %c32 : i64
    // Per round: 64 frame sizes then 16 group offsets (work), 16 group
    // buffers (bufs).
    %c640 = arith.constant 640 : i64
    %work = llvm.call @alloc(%c640) : (i64) -> !llvm.ptr
    %bufs = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %b0 = llvm.icmp "eq" %work, %null : !llvm.ptr
    %b1 = llvm.icmp "eq" %bufs, %null : !llvm.ptr
    %oom = arith.ori %b0, %b1 : i1
    %err = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %err : i64, !llvm.ptr
    %res:4 = scf.if %oom -> (i64, i64, i64, i64) {
      scf.yield %enomem, %big, %c0, %c42 : i64, i64, i64, i64
    } else {
      %r:5 = scf.while (%r0 = %c0, %st0 = %c0, %mn0 = %big, %mx0 = %c0, %pos0 = %c42) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
        %more = arith.cmpi ult, %r0, %nblk : i64
        %ok = arith.cmpi eq, %st0, %c0 : i64
        %go = arith.andi %more, %ok : i1
        scf.condition(%go) %r0, %st0, %mn0, %mx0, %pos0 : i64, i64, i64, i64, i64
      } do {
      ^bb0(%r0: i64, %st0: i64, %mn0: i64, %mx0: i64, %pos0: i64):
        %left = arith.subi %nblk, %r0 : i64
        %cnt = arith.minui %left, %round : i64
        %cnt3 = arith.addi %cnt, %c4 : i64
        %cnt4 = arith.subi %cnt3, %c1 : i64
        %ng = arith.divui %cnt4, %c4 : i64
        %sb = arith.shli %ng, %c4 : i64
        %u = llvm.call @memset(%bufs, %z8, %c512) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        work.parallel_for %c0 to %ng grain %c1 {
        ^bb0(%g: i64):
          %g4 = arith.muli %g, %c4 : i64
          %k0 = arith.addi %r0, %g4 : i64
          %k1a = arith.addi %k0, %c4 : i64
          %rend = arith.addi %r0, %cnt : i64
          %k1 = arith.minui %k1a, %rend : i64
          %nk = arith.subi %k1, %k0 : i64
          %gcap = arith.muli %nk, %bound : i64
          %st = func.call @worker_new(%e, %gcap) : (!llvm.ptr, i64) -> !llvm.ptr
          %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
          scf.if %nost {
            llvm.store %enomem, %err atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
          } else {
            scf.for %k = %k0 to %k1 step %c1 : i64 {
              %first = arith.muli %k, %bs : i64
              %fl = arith.subi %frames, %first : i64
              %n = arith.minui %fl, %bs : i64
              %so = arith.muli %first, %ch : i64
              %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
              %p0 = layout.load %st, @flac_enc::@pos : !llvm.ptr -> i64
              func.call @encode_frame(%st, %sp, %n, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
              %p1 = layout.load %st, @flac_enc::@pos : !llvm.ptr -> i64
              %sz = arith.subi %p1, %p0 : i64
              %ki = arith.subi %k, %r0 : i64
              func.call @st64(%work, %ki, %sz) : (!llvm.ptr, i64, i64) -> ()
            }
            %gb = layout.load %st, @flac_enc::@out : !llvm.ptr -> !llvm.ptr
            %bp = llvm.getelementptr %bufs[%g] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            llvm.store %gb, %bp : !llvm.ptr, !llvm.ptr
            func.call @free_enc(%st) : (!llvm.ptr) -> ()
          }
          work.parallel_yield
        }
        %e1 = llvm.load %err atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        // Sizes: minimum, maximum, and each group's offset (work[64 + g]).
        %agg:3 = scf.for %k = %c0 to %cnt step %c1 iter_args(%mn = %mn0, %mx = %mx0, %p = %pos0) -> (i64, i64, i64) : i64 {
          %rem = arith.remui %k, %c4 : i64
          %gstart = arith.cmpi eq, %rem, %c0 : i64
          scf.if %gstart {
            %g = arith.divui %k, %c4 : i64
            %gi = arith.addi %round, %g : i64
            func.call @st64(%work, %gi, %p) : (!llvm.ptr, i64, i64) -> ()
          }
          %sz = func.call @ld64(%work, %k) : (!llvm.ptr, i64) -> i64
          %mn1 = arith.minui %mn, %sz : i64
          %mx1 = arith.maxui %mx, %sz : i64
          %p1 = arith.addi %p, %sz : i64
          scf.yield %mn1, %mx1, %p1 : i64, i64, i64
        }
        %ok = arith.cmpi eq, %e1, %c0 : i64
        scf.if %ok {
          work.parallel_for %c0 to %ng grain %c1 {
          ^bb0(%g: i64):
            %gi = arith.addi %round, %g : i64
            %d = func.call @ld64(%work, %gi) : (!llvm.ptr, i64) -> i64
            %g4 = arith.muli %g, %c4 : i64
            %g4e = arith.addi %g4, %c4 : i64
            %ke = arith.minui %g4e, %cnt : i64
            %len = scf.for %k = %g4 to %ke step %c1 iter_args(%a = %c0) -> (i64) : i64 {
              %sz = func.call @ld64(%work, %k) : (!llvm.ptr, i64) -> i64
              %a1 = arith.addi %a, %sz : i64
              scf.yield %a1 : i64
            }
            %in = arith.cmpi ult, %d, %cap : i64
            %room0 = arith.subi %cap, %d : i64
            %room = arith.select %in, %room0, %c0 : i64
            %kb = arith.minui %len, %room : i64
            %gb = func.call @ldp(%bufs, %g) : (!llvm.ptr, i64) -> !llvm.ptr
            %dp = llvm.getelementptr %out[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %u2 = llvm.call @memcpy(%dp, %gb, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            work.parallel_yield
          }
        }
        scf.for %g = %c0 to %ng step %c1 : i64 {
          %gb = func.call @ldp(%bufs, %g) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%gb) : (!llvm.ptr) -> ()
        }
        %r1 = arith.addi %r0, %cnt : i64
        scf.yield %r1, %e1, %agg#0, %agg#1, %agg#2 : i64, i64, i64, i64, i64
      }
      scf.yield %r#1, %r#2, %r#3, %r#4 : i64, i64, i64, i64
    }
    llvm.call @free(%work) : (!llvm.ptr) -> ()
    llvm.call @free(%bufs) : (!llvm.ptr) -> ()
    func.call @seek(%e, %res#3) : (!llvm.ptr, i64) -> ()
    return %res#0, %res#1, %res#2 : i64, i64, i64
  }

  func.func @flac_encode(%src: !llvm.ptr, %frames: i64, %ch: i64, %rate: i64, %level: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c36 = arith.constant 36 : i64
    %c42 = arith.constant 42 : i64
    %maxrate = arith.constant 1048575 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %mask24 = arith.constant 16777215 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v0 = arith.cmpi uge, %ch, %c1 : i64
    %v1 = arith.cmpi ule, %ch, %c8 : i64
    %v2 = arith.cmpi uge, %rate, %c1 : i64
    %v3 = arith.cmpi ule, %rate, %maxrate : i64
    %v4 = arith.cmpi ule, %level, %c8 : i64
    %fl = arith.shrui %frames, %c36 : i64
    %v5 = arith.cmpi eq, %fl, %c0 : i64
    %a0 = arith.andi %v0, %v1 : i1
    %a1 = arith.andi %v2, %v3 : i1
    %a2 = arith.andi %v4, %v5 : i1
    %a01 = arith.andi %a0, %a1 : i1
    %valid = arith.andi %a01, %a2 : i1
    cf.cond_br %valid, ^start, ^ret(%einval : i64)
  ^start:
    %esz = layout.size @flac_enc
    %e = llvm.call @alloc_zeroed(%esz) : (i64) -> !llvm.ptr
    %enull = llvm.icmp "eq" %e, %null : !llvm.ptr
    cf.cond_br %enull, ^ret(%enomem : i64), ^setup
  ^setup:
    %tbs = llvm.mlir.addressof @fe_bs : !llvm.ptr
    %tlpc = llvm.mlir.addressof @fe_lpc : !llvm.ptr
    %tpo = llvm.mlir.addressof @fe_pord : !llvm.ptr
    %tnw = llvm.mlir.addressof @fe_nwin : !llvm.ptr
    %tex = llvm.mlir.addressof @fe_exh : !llvm.ptr
    %tps = llvm.mlir.addressof @fe_psearch : !llvm.ptr
    %tms = llvm.mlir.addressof @fe_ms : !llvm.ptr
    %bs = func.call @tab(%tbs, %level) : (!llvm.ptr, i64) -> i64
    %lpc = func.call @tab(%tlpc, %level) : (!llvm.ptr, i64) -> i64
    %po = func.call @tab(%tpo, %level) : (!llvm.ptr, i64) -> i64
    %nw = func.call @tab(%tnw, %level) : (!llvm.ptr, i64) -> i64
    %ex = func.call @tab(%tex, %level) : (!llvm.ptr, i64) -> i64
    %ps = func.call @tab(%tps, %level) : (!llvm.ptr, i64) -> i64
    %ms = func.call @tab(%tms, %level) : (!llvm.ptr, i64) -> i64
    layout.store %bs, %e, @flac_enc::@bs : i64, !llvm.ptr
    layout.store %lpc, %e, @flac_enc::@maxlpc : i64, !llvm.ptr
    layout.store %po, %e, @flac_enc::@maxporder : i64, !llvm.ptr
    layout.store %nw, %e, @flac_enc::@nwin : i64, !llvm.ptr
    layout.store %ex, %e, @flac_enc::@exh : i64, !llvm.ptr
    layout.store %ps, %e, @flac_enc::@psearch : i64, !llvm.ptr
    layout.store %ms, %e, @flac_enc::@ms : i64, !llvm.ptr
    layout.store %ch, %e, @flac_enc::@channels : i64, !llvm.ptr
    layout.store %rate, %e, @flac_enc::@rate : i64, !llvm.ptr
    layout.store %out, %e, @flac_enc::@out : !llvm.ptr, !llvm.ptr
    layout.store %cap, %e, @flac_enc::@cap : i64, !llvm.ptr
    %ok = func.call @alloc_enc(%e) : (!llvm.ptr) -> i1
    cf.cond_br %ok, ^encode, ^oom
  ^oom:
    func.call @free_enc(%e) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^encode:
    // The MD5 of the source runs as its own task while the blocks encode.
    %md5 = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %samples = arith.muli %frames, %ch : i64
    %bytes = arith.shli %samples, %c1 : i64
    %c3 = arith.constant 3 : i64
    %mrec = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %md5i = llvm.ptrtoint %md5 : !llvm.ptr to i64
    %srci = llvm.ptrtoint %src : !llvm.ptr to i64
    llvm.store %md5i, %mrec : i64, !llvm.ptr
    %mr1 = llvm.getelementptr %mrec[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %srci, %mr1 : i64, !llvm.ptr
    %mr2 = llvm.getelementptr %mrec[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %bytes, %mr2 : i64, !llvm.ptr
    %mt = work.spawn @md5_task(%mrec) batch
    %bsm1 = arith.subi %bs, %c1 : i64
    %fr0 = arith.addi %frames, %bsm1 : i64
    %nblk = arith.divui %fr0, %bs : i64
    %mm:3 = func.call @encode_blocks(%e, %src, %frames, %nblk) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64, i64)
    %mj = work.join %mt
    %encok = arith.cmpi eq, %mm#0, %c0 : i64
    cf.cond_br %encok, ^sized, ^oom
  ^sized:
    %total = layout.load %e, @flac_enc::@pos : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %total, %cap : i64
    cf.cond_br %fits, ^info, ^nospace
  ^nospace:
    func.call @free_enc(%e) : (!llvm.ptr) -> ()
    cf.br ^ret(%enospc : i64)
  ^info:
    %any = arith.cmpi ne, %nblk, %c0 : i64
    %mn = arith.select %any, %mm#1, %c0 : i64
    %mnc = arith.minui %mn, %mask24 : i64
    %mxc = arith.minui %mm#2, %mask24 : i64
    func.call @write_streaminfo(%e, %frames, %mnc, %mxc, %md5) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    func.call @free_enc(%e) : (!llvm.ptr) -> ()
    cf.br ^ret(%total : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }
}
