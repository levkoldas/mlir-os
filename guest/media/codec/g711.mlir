// G.711 mu-law and A-law companding (ITU-T G.711, 11/1988), on code words
// as they appear before the line inversion (no mu-law complement, no A-law
// even-bit XOR 0x55): bit 7 sign, bits 6-4 segment, bits 3-0 mantissa.
//
// g711_ulaw(code) -> linear: (segment base 132 * (2^segment - 1) + mantissa <<
// (segment + 3)), negated when bit 7 is set; magnitudes 0..32124.
// g711_alaw(code) -> linear: segment 0 gives mantissa * 16 + 8, segment 1
// mantissa * 16 + 264, segment s > 1 (mantissa * 16 + 264) << (s - 1);
// positive when bit 7 is set; magnitudes 8..32256.
// Both O(1).  Stored (line) bytes are converted first: mu-law code =
// byte ^ 0xFF, A-law code = byte ^ 0x55 (au_g711_s16, media/source.mlir).
//
// g711_encode(src, n, law, dst) -> n: n signed 16-bit samples to n line
// bytes (law 0 mu-law, 1 A-law), quantised at G.711's decision levels
// exactly as the ITU-T G.191 reference software (STL g711.c ulaw_compress /
// alaw_compress): mu-law takes the 14-bit magnitude (x >> 2, or ~x >> 2 for
// negative x: one's complement) plus the bias 33, clipped to 0x1FFF;
// segment s = bitlen(m >> 6) and mantissa (m >> (s + 1)) & 15.  A-law takes
// the 12-bit magnitude x >> 4 (~x >> 4 when negative); m < 16 is segment 0
// with mantissa m, else segment e = bitlen(m) - 4 with mantissa
// (m >> (e - 1)) - 16.  Inputs on a decision level go to the level above,
// as in G.711's tables; libavcodec's pcm_mulaw/pcm_alaw instead quantise to
// the nearest reconstruction value of the 13/14-bit input and differ from
// G.711 at 964 of the 65536 inputs.  O(n) work in 64 Ki-sample chunks in
// parallel (span O(64 Ki + log n)), O(1) space.  Used by wav_encode_g711
// (media/codec/wav.mlir).
// Measured (wav_encode_g711, 10 s stereo, test_encpar_bench) (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR so the loaded host does not deschedule them, T1 = CPUS=1, T4 = CPUS=4, mean of 2 boots of the in-guest median of 3):
// T1 5.3 ms / T4 2.3 ms (2.3x).
module {
  // mu-law segment base 132 * (2^s - 1) (the bias-33 segment starts, x4).
  llvm.mlir.global internal constant @ulaw_exp(dense<[0, 132, 396, 924, 1980, 4092, 8316, 16764]> : tensor<8xi64>) : !llvm.array<8 x i64>

  func.func @g711_ulaw(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c112 = arith.constant 112 : i64
    %c128 = arith.constant 128 : i64
    %sm = arith.andi %code, %c112 : i64
    %seg = arith.shrui %sm, %c4 : i64
    %t = llvm.mlir.addressof @ulaw_exp : !llvm.ptr
    %bp = llvm.getelementptr %t[%c0, %seg] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<8 x i64>
    %base = llvm.load %bp : !llvm.ptr -> i64
    %mant = arith.andi %code, %c15 : i64
    %sh = arith.addi %seg, %c3 : i64
    %ms = arith.shli %mant, %sh : i64
    %mag = arith.addi %base, %ms : i64
    %sg = arith.andi %code, %c128 : i64
    %neg = arith.cmpi ne, %sg, %c0 : i64
    %nm = arith.subi %c0, %mag : i64
    %r = arith.select %neg, %nm, %mag : i64
    return %r : i64
  }

  func.func @g711_alaw(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c112 = arith.constant 112 : i64
    %c128 = arith.constant 128 : i64
    %c264 = arith.constant 264 : i64
    %mn = arith.andi %code, %c15 : i64
    %mant = arith.shli %mn, %c4 : i64
    %sm = arith.andi %code, %c112 : i64
    %seg = arith.shrui %sm, %c4 : i64
    %s0 = arith.cmpi eq, %seg, %c0 : i64
    %s1 = arith.cmpi eq, %seg, %c1 : i64
    %m264 = arith.addi %mant, %c264 : i64
    %sh = arith.subi %seg, %c1 : i64
    %big = arith.shli %m264, %sh : i64
    %m8 = arith.addi %mant, %c8 : i64
    %hi = arith.select %s1, %m264, %big : i64
    %mag = arith.select %s0, %m8, %hi : i64
    %sg = arith.andi %code, %c128 : i64
    %pos = arith.cmpi ne, %sg, %c0 : i64
    %nm = arith.subi %c0, %mag : i64
    %r = arith.select %pos, %mag, %nm : i64
    return %r : i64
  }

  // mu-law code word (pre-inversion) of the 16-bit sample x.
  func.func private @ulaw_code(%x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c15 = arith.constant 15 : i64
    %c33 = arith.constant 33 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c8191 = arith.constant 8191 : i64
    %m1 = arith.constant -1 : i64
    %neg = arith.cmpi slt, %x, %c0 : i64
    %ones = arith.xori %x, %m1 : i64
    %v = arith.select %neg, %ones, %x : i64
    %v14 = arith.shrsi %v, %c2 : i64
    %b = arith.addi %v14, %c33 : i64
    %m = arith.minsi %b, %c8191 : i64
    %top = arith.shrui %m, %c6 : i64
    %lz = math.ctlz %top : i64
    %bl = arith.subi %c64, %lz : i64
    %seg = arith.addi %bl, %c1 : i64
    %ms = arith.shrui %m, %seg : i64
    %mant = arith.andi %ms, %c15 : i64
    %s1 = arith.subi %seg, %c1 : i64
    %sf = arith.shli %s1, %c4 : i64
    %sign = arith.select %neg, %c128, %c0 : i64
    %a = arith.ori %sign, %sf : i64
    %r = arith.ori %a, %mant : i64
    return %r : i64
  }

  // A-law code word (pre-inversion) of the 16-bit sample x.
  func.func private @alaw_code(%x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %neg = arith.cmpi slt, %x, %c0 : i64
    %ones = arith.xori %x, %m1 : i64
    %v = arith.select %neg, %ones, %x : i64
    %m = arith.shrsi %v, %c4 : i64
    %lz = math.ctlz %m : i64
    %bl = arith.subi %c64, %lz : i64
    %e0 = arith.subi %bl, %c4 : i64
    %e = arith.maxsi %e0, %c1 : i64
    %sh = arith.subi %e, %c1 : i64
    %top = arith.shrui %m, %sh : i64
    %mant = arith.subi %top, %c16 : i64
    %ef = arith.shli %e, %c4 : i64
    %big = arith.addi %ef, %mant : i64
    %small = arith.cmpi ule, %m, %c15 : i64
    %mag = arith.select %small, %m, %big : i64
    %sign = arith.select %neg, %c0, %c128 : i64
    %r = arith.ori %sign, %mag : i64
    return %r : i64
  }

  func.func @g711_encode(%src: !llvm.ptr, %n: i64, %law: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c85 = arith.constant 85 : i64
    %c255 = arith.constant 255 : i64
    %isa = arith.cmpi ne, %law, %c0 : i64
    %flip = arith.select %isa, %c85, %c255 : i64
    // Chunks of 64 Ki samples in parallel (each sample on its own).
    %chunk = arith.constant 65536 : i64
    %chunk1 = arith.constant 65535 : i64
    %n1 = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %n1, %chunk : i64
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      scf.for %i = %lo to %hi step %c1 : i64 {
        %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %s16 = llvm.load %sp : !llvm.ptr -> i16
        %x = arith.extsi %s16 : i16 to i64
        %code = scf.if %isa -> (i64) {
          %a = func.call @alaw_code(%x) : (i64) -> i64
          scf.yield %a : i64
        } else {
          %u = func.call @ulaw_code(%x) : (i64) -> i64
          scf.yield %u : i64
        }
        %line = arith.xori %code, %flip : i64
        %b = arith.trunci %line : i64 to i8
        %dp = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %dp : i8, !llvm.ptr
      }
      work.parallel_yield
    }
    return %n : i64
  }
}
