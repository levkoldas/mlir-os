// IMA ADPCM (DVI4) 4-bit decoder and encoder (IMA "Recommended Practices
// for Enhancing Digital Audio Compatibility in Multimedia Systems" rev 3.00,
// 1992, section 6; the step and index tables are generated as
// @ADPCM_STEP_T (89 x i32) and @ADPCM_INDEX_T (16 x i8)).  The decoder is
// used by au_ima_block (media/source.mlir) for WAVE_FORMAT_IMA_ADPCM
// blocks.
//
// adpcm_decode(src, nbytes, dst, stride, state) expands nbytes of nibbles
// (low nibble first) into 2 * nbytes signed 16-bit samples stored at
// dst[0], dst[stride], dst[2 stride], ... (stride > 1 interleaves one
// channel of a multichannel stream).  state is {predictor, step index}
// (2 x i64): read as the starting state and updated to the state after the
// last sample, so consecutive calls continue one channel's stream.
// Returns 2 * nbytes.
//
// adpcm_encode(src, n, stride, dst, state) is the IMA reference encoder
// (Recommended Practices section 6.3): for each of the n samples (n even)
// at src[0], src[stride], ... it codes d = sample - predictor as a sign bit
// and three magnitude bits by successive comparison against step,
// step/2 and step/4, then updates predictor and index exactly as the
// decoder does, so encoder and decoder track the same predictor.  Nibbles
// are packed low first into n / 2 bytes at dst; state ({predictor, step
// index}) is read and updated like adpcm_decode's.  Returns n / 2.
// (libavcodec's adpcm_ima_wav encoder instead derives the code as
// min(7, 4|d| / step) and reconstructs with step * (2 code + 1) / 8, which
// drifts from what decoders reconstruct.)  Used by wav_encode_ima
// (media/codec/wav.mlir).
//
// Each sample costs O(1): the reconstructed difference is
// step/8 + (bit2 ? step : 0) + (bit1 ? step/2 : 0) + (bit0 ? step/4 : 0), the
// predictor clamps to [-32768, 32767] and the index to [0, 88].  O(n) time,
// O(1) space.
module {
  llvm.mlir.global external constant @ADPCM_STEP_T() : !llvm.array<89 x i32>
  llvm.mlir.global external constant @ADPCM_INDEX_T() : !llvm.array<16 x i8>

  // Step size for step index idx.
  func.func private @step_at(%idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = llvm.mlir.addressof @ADPCM_STEP_T : !llvm.ptr
    %p = llvm.getelementptr %t[%c0, %idx] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<89 x i32>
    %s = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extui %s : i32 to i64
    return %r : i64
  }

  // Step index after code `code`, clamped to [0, 88].
  func.func private @next_index(%idx: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c88 = arith.constant 88 : i64
    %t = llvm.mlir.addressof @ADPCM_INDEX_T : !llvm.ptr
    %p = llvm.getelementptr %t[%c0, %code] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<16 x i8>
    %d8 = llvm.load %p : !llvm.ptr -> i8
    %d = arith.extsi %d8 : i8 to i64
    %n = arith.addi %idx, %d : i64
    %lo = arith.maxsi %n, %c0 : i64
    %r = arith.minsi %lo, %c88 : i64
    return %r : i64
  }

  // pred +/- diff clamped to the signed 16-bit range.
  func.func private @clamp16(%pred: i64, %diff: i64, %neg: i1) -> i64 {
    %lo = arith.constant -32768 : i64
    %hi = arith.constant 32767 : i64
    %add = arith.addi %pred, %diff : i64
    %sub = arith.subi %pred, %diff : i64
    %v = arith.select %neg, %sub, %add : i64
    %a = arith.maxsi %v, %lo : i64
    %r = arith.minsi %a, %hi : i64
    return %r : i64
  }

  func.func @adpcm_decode(%src: !llvm.ptr, %nbytes: i64, %dst: !llvm.ptr, %stride: i64, %state: !llvm.ptr) -> i64 {
    %pi = llvm.getelementptr %state[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %pred0 = llvm.load %state : !llvm.ptr -> i64
    %idx0 = llvm.load %pi : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %n = arith.muli %nbytes, %c2 : i64
    %res:2 = scf.for unsigned %i = %c0 to %n step %c1 iter_args(%pred = %pred0, %idx = %idx0) -> (i64, i64) : i64 {
      %bi = arith.shrui %i, %c1 : i64
      %bp = llvm.getelementptr %src[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %odd = arith.andi %i, %c1 : i64
      %high = arith.cmpi ne, %odd, %c0 : i64
      %hn = arith.shrui %b, %c4 : i64
      %ln = arith.andi %b, %c15 : i64
      %code = arith.select %high, %hn, %ln : i64
      %step = func.call @step_at(%idx) : (i64) -> i64
      %s8 = arith.shrui %step, %c3 : i64
      %s2 = arith.shrui %step, %c1 : i64
      %s4 = arith.shrui %step, %c2 : i64
      %b2 = arith.andi %code, %c4 : i64
      %b2s = arith.cmpi ne, %b2, %c0 : i64
      %t2 = arith.select %b2s, %step, %c0 : i64
      %b1 = arith.andi %code, %c2 : i64
      %b1s = arith.cmpi ne, %b1, %c0 : i64
      %t1 = arith.select %b1s, %s2, %c0 : i64
      %b0 = arith.andi %code, %c1 : i64
      %b0s = arith.cmpi ne, %b0, %c0 : i64
      %t0 = arith.select %b0s, %s4, %c0 : i64
      %d0 = arith.addi %s8, %t2 : i64
      %d1 = arith.addi %d0, %t1 : i64
      %diff = arith.addi %d1, %t0 : i64
      %sg = arith.andi %code, %c8 : i64
      %neg = arith.cmpi ne, %sg, %c0 : i64
      %np = func.call @clamp16(%pred, %diff, %neg) : (i64, i64, i1) -> i64
      %s16 = arith.trunci %np : i64 to i16
      %oi = arith.muli %i, %stride : i64
      %op = llvm.getelementptr %dst[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %s16, %op : i16, !llvm.ptr
      %ni = func.call @next_index(%idx, %code) : (i64, i64) -> i64
      scf.yield %np, %ni : i64, i64
    }
    llvm.store %res#0, %state : i64, !llvm.ptr
    llvm.store %res#1, %pi : i64, !llvm.ptr
    return %n : i64
  }

  func.func @adpcm_encode(%src: !llvm.ptr, %n: i64, %stride: i64, %dst: !llvm.ptr, %state: !llvm.ptr) -> i64 {
    %pi = llvm.getelementptr %state[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %pred0 = llvm.load %state : !llvm.ptr -> i64
    %idx0 = llvm.load %pi : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %res:3 = scf.for %i = %c0 to %n step %c1 iter_args(%pred = %pred0, %idx = %idx0, %lowc = %c0) -> (i64, i64, i64) : i64 {
      %si = arith.muli %i, %stride : i64
      %sp = llvm.getelementptr %src[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s16 = llvm.load %sp : !llvm.ptr -> i16
      %s = arith.extsi %s16 : i16 to i64
      %step = func.call @step_at(%idx) : (i64) -> i64
      %d0 = arith.subi %s, %pred : i64
      %neg = arith.cmpi slt, %d0, %c0 : i64
      %nd = arith.subi %c0, %d0 : i64
      %d = arith.select %neg, %nd, %d0 : i64
      %s8 = arith.shrui %step, %c3 : i64
      // Bit 2 against step, bit 1 against step / 2, bit 0 against step / 4.
      %g2 = arith.cmpi sge, %d, %step : i64
      %d2 = arith.subi %d, %step : i64
      %r2 = arith.select %g2, %d2, %d : i64
      %v2 = arith.select %g2, %step, %c0 : i64
      %h = arith.shrui %step, %c1 : i64
      %g1 = arith.cmpi sge, %r2, %h : i64
      %d1 = arith.subi %r2, %h : i64
      %r1 = arith.select %g1, %d1, %r2 : i64
      %v1 = arith.select %g1, %h, %c0 : i64
      %q = arith.shrui %step, %c2 : i64
      %g0 = arith.cmpi sge, %r1, %q : i64
      %v0 = arith.select %g0, %q, %c0 : i64
      %b2 = arith.select %g2, %c4, %c0 : i64
      %b1 = arith.select %g1, %c2, %c0 : i64
      %b0 = arith.select %g0, %c1, %c0 : i64
      %bs = arith.select %neg, %c8, %c0 : i64
      %k0 = arith.ori %b2, %b1 : i64
      %k1 = arith.ori %k0, %b0 : i64
      %code = arith.ori %k1, %bs : i64
      %t0 = arith.addi %s8, %v2 : i64
      %t1 = arith.addi %t0, %v1 : i64
      %diff = arith.addi %t1, %v0 : i64
      %np = func.call @clamp16(%pred, %diff, %neg) : (i64, i64, i1) -> i64
      %ni = func.call @next_index(%idx, %code) : (i64, i64) -> i64
      %odd0 = arith.andi %i, %c1 : i64
      %odd = arith.cmpi ne, %odd0, %c0 : i64
      scf.if %odd {
        %hi = arith.shli %code, %c4 : i64
        %byte = arith.ori %lowc, %hi : i64
        %b8 = arith.trunci %byte : i64 to i8
        %bi = arith.shrui %i, %c1 : i64
        %bp = llvm.getelementptr %dst[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b8, %bp : i8, !llvm.ptr
      }
      scf.yield %np, %ni, %code : i64, i64, i64
    }
    llvm.store %res#0, %state : i64, !llvm.ptr
    llvm.store %res#1, %pi : i64, !llvm.ptr
    %bytes = arith.shrui %n, %c1 : i64
    return %bytes : i64
  }
}
