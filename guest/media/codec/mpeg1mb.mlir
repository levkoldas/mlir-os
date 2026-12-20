// MPEG-1 video slice and macroblock layer (ISO/IEC 11172-2:1993 2.4.2.7 -
// 2.4.2.8 syntax, 2.4.3.4 - 2.4.4 semantics and reconstruction; used by
// media/codec/mpeg1v.mlir).
//
//   m1v_slice(s, off, end): decodes the slice whose start code is at byte
//   off of the elementary stream (its data ends at byte end) into the
//   current picture of s's decoder, using the slice context s; sets s.err
//   on any syntax or range error and stops at the next macroblock
//   boundary then.
//
// Per slice: quantiser_scale and extra_information_slice; the intra DC
// predictors reset to 1024 (128 x 8), past_intra_address to -2 and the
// motion vector predictors to 0 (2.4.4.1, 2.4.4.2).  Per macroblock:
// macroblock_stuffing and macroblock_escape (+33) before the address
// increment; macroblocks skipped by an increment > 1 (never at the start
// of a slice, where the increment only positions the first macroblock)
// are predicted from the forward reference with a zero vector in P
// pictures (which also resets the forward vector predictor) and with the
// previous macroblock's vectors and directions in B pictures (2.4.4.4).
// macroblock_type per picture type, optional quantiser_scale, forward
// and backward motion vectors (motion_code, motion_r, f_code wrap into
// [-16 f, 16 f - 1], full_pel doubling; 2.4.4.2), coded_block_pattern,
// and for D pictures the end_of_macroblock bit.  P macroblocks without
// motion_forward predict with a zero vector and reset the predictor;
// intra macroblocks reset the vector predictors, and reset the DC
// predictors unless the previous macroblock was intra (address
// difference 1).  The prediction is formed first (media/codec/
// mpeg1dsp.mlir m1v_mc: forward, backward, or their rounded average),
// then each coded block's residual is added.
//
// Blocks: intra DC as dct_dc_size and dct_dc_differential added to the
// component's predictor (x 8, 2.4.4.1); dct_coeff_first's "1s" (run 0,
// level +-1) in non-intra blocks; dct_coeff_next through the B.5c table
// (mpeg1vlc.mlir) with end_of_block "10" and the escape (6-bit run, 8- or
// 16-bit level).  Coefficients dequantise as
//   intra:     (2 level q W) / 16
//   non-intra: ((2 level + sign(level)) q W) / 16
// ("/" truncates), then are forced odd toward zero (mismatch control,
// 2.4.4.1 - 2.4.4.2) and saturated to [-2048, 2047]; W is the intra or
// non-intra matrix of the sequence header in natural order, placed at the
// zig-zag position (Figure 2-D.14).  D pictures carry DC terms only.
// The block then goes through m1v_idct (mpeg1dsp.mlir) into the
// picture, replacing (intra) or adding to the prediction.
//
// Cost: O(bits) for parsing (one table load per code), O(64) per coded
// block for dequantisation plus the IDCT, O(n^2) per predicted block; no
// allocation (all state lives in s).
module {
  llvm.mlir.global internal constant @m1_zigzag(dense<[0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63]> : tensor<64xi8>) : !llvm.array<64 x i8>

  func.func private @m1v_peek(!llvm.ptr, i64) -> i64
  func.func private @m1v_skip(!llvm.ptr, i64)
  func.func private @m1v_get(!llvm.ptr, i64) -> i64
  func.func private @m1v_vlc(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @m1v_dct(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @m1v_idct(!llvm.ptr, i64, i1, !llvm.ptr, i64, i1)
  func.func private @m1v_mc(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i1)

  func.func private @fail(%s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %s, @m1v_sctx::@err : i64, !llvm.ptr
    return
  }

  func.func private @failed(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %e = layout.load %s, @m1v_sctx::@err : !llvm.ptr -> i64
    %f = arith.cmpi ne, %e, %c0 : i64
    return %f : i1
  }

  func.func private @dec(%s: !llvm.ptr) -> !llvm.ptr {
    %d = layout.load %s, @m1v_sctx::@dec : !llvm.ptr -> !llvm.ptr
    return %d : !llvm.ptr
  }

  func.func private @frame(%d: !llvm.ptr, %slot: i64) -> !llvm.ptr {
    %f = layout.addr %d, @m1v_dec::@frames[%slot] : !llvm.ptr
    return %f : !llvm.ptr
  }

  //===-- motion vectors (2.4.4.2) ----------------------------------------===//

  // Decodes one motion vector component k (0 forward x, 1 forward y,
  // 2 backward x, 3 backward y) with f_code fc and full_pel fp: updates
  // the predictor and the reconstructed vector in half-pels.
  func.func private @mv_comp(%s: !llvm.ptr, %k: i64, %fc: i64, %fp: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %d = func.call @dec(%s) : (!llvm.ptr) -> !llvm.ptr
    %t = layout.load %d, @m1v_dec::@vlc : !llvm.ptr -> !llvm.ptr
    %tab = layout.addr %t, @m1v_vlc::@mv : !llvm.ptr
    %code = func.call @m1v_vlc(%s, %tab, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rsize = arith.subi %fc, %c1 : i64
    %f = arith.shli %c1, %rsize : i64
    %nz = arith.cmpi ne, %code, %c0 : i64
    %delta = scf.if %nz -> (i64) {
      %neg = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
      %r = func.call @m1v_get(%s, %rsize) : (!llvm.ptr, i64) -> i64
      %cm = arith.subi %code, %c1 : i64
      %cf = arith.muli %cm, %f : i64
      %a0 = arith.addi %cf, %r : i64
      %a = arith.addi %a0, %c1 : i64
      %isneg = arith.cmpi ne, %neg, %c0 : i64
      %na = arith.subi %c0, %a : i64
      %v = arith.select %isneg, %na, %a : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %pred = layout.load %s, @m1v_sctx::@pred[%k] : !llvm.ptr -> i64
    %v0 = arith.addi %pred, %delta : i64
    %hi = arith.muli %c16, %f : i64
    %hi1 = arith.subi %hi, %c1 : i64
    %lo = arith.subi %c0, %hi : i64
    %range = arith.muli %c32, %f : i64
    %over = arith.cmpi sgt, %v0, %hi1 : i64
    %under = arith.cmpi slt, %v0, %lo : i64
    %vd = arith.subi %v0, %range : i64
    %vu = arith.addi %v0, %range : i64
    %v1 = arith.select %over, %vd, %v0 : i64
    %v = arith.select %under, %vu, %v1 : i64
    layout.store %v, %s, @m1v_sctx::@pred[%k] : i64, !llvm.ptr
    %mv = arith.shli %v, %fp : i64
    layout.store %mv, %s, @m1v_sctx::@mv[%k] : i64, !llvm.ptr
    return
  }

  // Forward (dir 0) or backward (dir 1) vector.
  func.func private @mv(%s: !llvm.ptr, %dir: i64, %fc: i64, %fp: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %k0 = arith.muli %dir, %c2 : i64
    %k1 = arith.addi %k0, %c1 : i64
    func.call @mv_comp(%s, %k0, %fc, %fp) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @mv_comp(%s, %k1, %fc, %fp) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  //===-- prediction ------------------------------------------------------===//

  // Predicts macroblock addr of the current picture from reference slot
  // `slot` with the vector (vx, vy) in luma half-pels; avg averages with
  // the prediction already formed.  Chroma vectors are the luma vector / 2
  // (truncated, 2.4.4.2), again in half-pels of the chroma plane.
  func.func private @pred_dir(%s: !llvm.ptr, %addr: i64, %slot: i64, %vx: i64, %vy: i64, %avg: i1) {
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %d = func.call @dec(%s) : (!llvm.ptr) -> !llvm.ptr
    %patch = layout.addr %s, @m1v_sctx::@patch : !llvm.ptr
    %mbw = layout.load %d, @m1v_dec::@mbw : !llvm.ptr -> i64
    %mbh = layout.load %d, @m1v_dec::@mbh : !llvm.ptr -> i64
    %curs = layout.load %d, @m1v_dec::@cur : !llvm.ptr -> i64
    %cur = func.call @frame(%d, %curs) : (!llvm.ptr, i64) -> !llvm.ptr
    %ref = func.call @frame(%d, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %mx = arith.remui %addr, %mbw : i64
    %my = arith.divui %addr, %mbw : i64
    %ys = arith.muli %mbw, %c16 : i64
    %yh = arith.muli %mbh, %c16 : i64
    %cs = arith.muli %mbw, %c8 : i64
    %ch = arith.muli %mbh, %c8 : i64
    %lx = arith.muli %mx, %c16 : i64
    %ly = arith.muli %my, %c16 : i64
    %cx = arith.muli %mx, %c8 : i64
    %cy = arith.muli %my, %c8 : i64
    %ry = layout.load %ref, @m1v_frame::@y : !llvm.ptr -> !llvm.ptr
    %rcb = layout.load %ref, @m1v_frame::@cb : !llvm.ptr -> !llvm.ptr
    %rcr = layout.load %ref, @m1v_frame::@cr : !llvm.ptr -> !llvm.ptr
    %dy = layout.load %cur, @m1v_frame::@y : !llvm.ptr -> !llvm.ptr
    %dcb = layout.load %cur, @m1v_frame::@cb : !llvm.ptr -> !llvm.ptr
    %dcr = layout.load %cur, @m1v_frame::@cr : !llvm.ptr -> !llvm.ptr
    func.call @m1v_mc(%patch, %ry, %ys, %ys, %yh, %lx, %ly, %c16, %vx, %vy, %dy, %avg)
      : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i1) -> ()
    %cvx = arith.divsi %vx, %c2 : i64
    %cvy = arith.divsi %vy, %c2 : i64
    func.call @m1v_mc(%patch, %rcb, %cs, %cs, %ch, %cx, %cy, %c8, %cvx, %cvy, %dcb, %avg)
      : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i1) -> ()
    func.call @m1v_mc(%patch, %rcr, %cs, %cs, %ch, %cx, %cy, %c8, %cvx, %cvy, %dcr, %avg)
      : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i1) -> ()
    return
  }

  // Forms the prediction of macroblock addr for the direction flags fl
  // (8 forward, 4 backward) with the context's current vectors.
  func.func private @predict(%s: !llvm.ptr, %addr: i64, %fl: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %d = func.call @dec(%s) : (!llvm.ptr) -> !llvm.ptr
    %fw0 = arith.andi %fl, %c8 : i64
    %fw = arith.cmpi ne, %fw0, %c0 : i64
    %bw0 = arith.andi %fl, %c4 : i64
    %bw = arith.cmpi ne, %bw0, %c0 : i64
    scf.if %fw {
      %rf = layout.load %d, @m1v_dec::@rf : !llvm.ptr -> i64
      %vx = layout.load %s, @m1v_sctx::@mv[%c0] : !llvm.ptr -> i64
      %vy = layout.load %s, @m1v_sctx::@mv[%c1] : !llvm.ptr -> i64
      func.call @pred_dir(%s, %addr, %rf, %vx, %vy, %false) : (!llvm.ptr, i64, i64, i64, i64, i1) -> ()
    }
    scf.if %bw {
      %rb = layout.load %d, @m1v_dec::@rb : !llvm.ptr -> i64
      %vx = layout.load %s, @m1v_sctx::@mv[%c2] : !llvm.ptr -> i64
      %vy = layout.load %s, @m1v_sctx::@mv[%c3] : !llvm.ptr -> i64
      func.call @pred_dir(%s, %addr, %rb, %vx, %vy, %fw) : (!llvm.ptr, i64, i64, i64, i64, i1) -> ()
    }
    return
  }

  // Reconstructs skipped macroblock addr (2.4.4.4).
  func.func private @skipped(%s: !llvm.ptr, %addr: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %d = func.call @dec(%s) : (!llvm.ptr) -> !llvm.ptr
    %pt = layout.load %d, @m1v_dec::@ptype : !llvm.ptr -> i64
    %isp = arith.cmpi eq, %pt, %c2 : i64
    %isb = arith.cmpi eq, %pt, %c3 : i64
    scf.if %isp {
      %c8 = arith.constant 8 : i64
      layout.store %c0, %s, @m1v_sctx::@pred[%c0] : i64, !llvm.ptr
      layout.store %c0, %s, @m1v_sctx::@pred[%c1] : i64, !llvm.ptr
      layout.store %c0, %s, @m1v_sctx::@mv[%c0] : i64, !llvm.ptr
      layout.store %c0, %s, @m1v_sctx::@mv[%c1] : i64, !llvm.ptr
      func.call @predict(%s, %addr, %c8) : (!llvm.ptr, i64, i64) -> ()
    } else {
      scf.if %isb {
        // The previous macroblock must have been predicted (not intra).
        %lf = layout.load %s, @m1v_sctx::@lastfl : !llvm.ptr -> i64
        %dirs = arith.andi %lf, %c12 : i64
        %intra0 = arith.andi %lf, %c1 : i64
        %intra = arith.cmpi ne, %intra0, %c0 : i64
        %none = arith.cmpi eq, %dirs, %c0 : i64
        %bad = arith.ori %intra, %none : i1
        scf.if %bad {
          func.call @fail(%s) : (!llvm.ptr) -> ()
        } else {
          func.call @predict(%s, %addr, %dirs) : (!llvm.ptr, i64, i64) -> ()
        }
      } else {
        // I and D pictures have no skipped macroblocks.
        func.call @fail(%s) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- blocks (2.4.2.8, 2.4.4.1 - 2.4.4.2) ------------------------------===//

  // Dequantised, mismatch-controlled, saturated coefficient.
  func.func private @dequant(%level: i64, %w: i64, %q: i64, %intra: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %c16 = arith.constant 16 : i64
    %lo = arith.constant -2048 : i64
    %hi = arith.constant 2047 : i64
    %pos = arith.cmpi sgt, %level, %c0 : i64
    %neg = arith.cmpi slt, %level, %c0 : i64
    %sg0 = arith.select %pos, %c1, %c0 : i64
    %sg = arith.select %neg, %m1, %sg0 : i64
    %l2 = arith.addi %level, %level : i64
    %l2s = arith.addi %l2, %sg : i64
    %m = arith.select %intra, %l2, %l2s : i64
    %mq = arith.muli %m, %q : i64
    %mw = arith.muli %mq, %w : i64
    %v = arith.divsi %mw, %c16 : i64
    %odd = arith.andi %v, %c1 : i64
    %even = arith.cmpi eq, %odd, %c0 : i64
    %nz = arith.cmpi ne, %v, %c0 : i64
    %fix = arith.andi %even, %nz : i1
    %vp = arith.cmpi sgt, %v, %c0 : i64
    %dn = arith.subi %v, %c1 : i64
    %up = arith.addi %v, %c1 : i64
    %toward = arith.select %vp, %dn, %up : i64
    %o = arith.select %fix, %toward, %v : i64
    %sl = arith.maxsi %o, %lo : i64
    %sh = arith.minsi %sl, %hi : i64
    return %sh : i64
  }

  // Stores coefficient `level` at scan position n; returns the row-mask
  // bit and whether it is an AC position.
  func.func private @put_coef(%s: !llvm.ptr, %n: i64, %level: i64, %intra: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %d = func.call @dec(%s) : (!llvm.ptr) -> !llvm.ptr
    %zt = llvm.mlir.addressof @m1_zigzag : !llvm.ptr
    %zp = llvm.getelementptr %zt[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %z8 = llvm.load %zp : !llvm.ptr -> i8
    %z = arith.extui %z8 : i8 to i64
    %wp = scf.if %intra -> (!llvm.ptr) {
      %p = layout.addr %d, @m1v_dec::@iq[%z] : !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      %p = layout.addr %d, @m1v_dec::@nq[%z] : !llvm.ptr
      scf.yield %p : !llvm.ptr
    }
    %w32 = llvm.load %wp : !llvm.ptr -> i32
    %w = arith.extui %w32 : i32 to i64
    %q = layout.load %s, @m1v_sctx::@qs : !llvm.ptr -> i64
    %v = func.call @dequant(%level, %w, %q, %intra) : (i64, i64, i64, i1) -> i64
    %v32 = arith.trunci %v : i64 to i32
    layout.store %v32, %s, @m1v_sctx::@blk[%z] : i32, !llvm.ptr
    %row = arith.shrui %z, %c3 : i64
    %bit = arith.shli %c1, %row : i64
    %ac0 = arith.cmpi ne, %z, %c0 : i64
    %ac = arith.extui %ac0 : i1 to i64
    return %bit, %ac : i64, i64
  }

  // Block i (0-3 Y, 4 Cb, 5 Cr) of macroblock addr.
  func.func private @block(%s: !llvm.ptr, %addr: i64, %i: i64, %intra: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %c63 = arith.constant 63 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %zb = arith.constant 0 : i8
    %nb = arith.constant 256 : i64
    %true = arith.constant true
    %d = func.call @dec(%s) : (!llvm.ptr) -> !llvm.ptr
    %t = layout.load %d, @m1v_dec::@vlc : !llvm.ptr -> !llvm.ptr
    %pt = layout.load %d, @m1v_dec::@ptype : !llvm.ptr -> i64
    %isd = arith.cmpi eq, %pt, %c4 : i64
    %blk = layout.addr %s, @m1v_sctx::@blk : !llvm.ptr
    "llvm.intr.memset"(%blk, %zb, %nb) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %luma = arith.cmpi ult, %i, %c4 : i64
    // (next scan position, row mask, AC count) after the first coefficient.
    %st:3 = scf.if %intra -> (i64, i64, i64) {
      %cix = scf.if %luma -> (i64) {
        scf.yield %c0 : i64
      } else {
        %x = arith.subi %i, %c3 : i64
        scf.yield %x : i64
      }
      %tab = scf.if %luma -> (!llvm.ptr) {
        %p = layout.addr %t, @m1v_vlc::@dcl : !llvm.ptr
        scf.yield %p : !llvm.ptr
      } else {
        %p = layout.addr %t, @m1v_vlc::@dcc : !llvm.ptr
        scf.yield %p : !llvm.ptr
      }
      %L = arith.select %luma, %c7, %c8 : i64
      %size = func.call @m1v_vlc(%s, %tab, %L) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %raw = func.call @m1v_get(%s, %size) : (!llvm.ptr, i64) -> i64
      // A differential below 2^(size - 1) is negative: raw + 1 - 2^size.
      %sm0 = arith.subi %size, %c1 : i64
      %sm1 = arith.maxsi %sm0, %c0 : i64
      %half = arith.shli %c1, %sm1 : i64
      %full = arith.shli %c1, %size : i64
      %isneg = arith.cmpi ult, %raw, %half : i64
      %nz = arith.cmpi ne, %size, %c0 : i64
      %adj0 = arith.subi %raw, %full : i64
      %adj = arith.addi %adj0, %c1 : i64
      %sneg = arith.andi %nz, %isneg : i1
      %diff = arith.select %sneg, %adj, %raw : i64
      %pred = layout.load %s, @m1v_sctx::@dc[%cix] : !llvm.ptr -> i64
      %d8 = arith.muli %diff, %c8 : i64
      %dc = arith.addi %pred, %d8 : i64
      layout.store %dc, %s, @m1v_sctx::@dc[%cix] : i64, !llvm.ptr
      %dc32 = arith.trunci %dc : i64 to i32
      layout.store %dc32, %s, @m1v_sctx::@blk[%c0] : i32, !llvm.ptr
      scf.yield %c1, %c1, %c0 : i64, i64, i64
    } else {
      %b1 = func.call @m1v_peek(%s, %c1) : (!llvm.ptr, i64) -> i64
      %one = arith.cmpi eq, %b1, %c1 : i64
      %r:3 = scf.if %one -> (i64, i64, i64) {
        func.call @m1v_skip(%s, %c1) : (!llvm.ptr, i64) -> ()
        %sg = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
        %two = arith.addi %sg, %sg : i64
        %lv = arith.subi %c1, %two : i64
        %false = arith.constant false
        %pc:2 = func.call @put_coef(%s, %c0, %lv, %false) : (!llvm.ptr, i64, i64, i1) -> (i64, i64)
        scf.yield %c1, %pc#0, %pc#1 : i64, i64, i64
      } else {
        scf.yield %c0, %c0, %c0 : i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
    }
    %notd = arith.xori %isd, %true : i1
    %fin:2 = scf.if %notd -> (i64, i64) {
      // dct_coeff_next until end_of_block.
      %w:4 = scf.while (%n = %st#0, %rows = %st#1, %nac = %st#2, %go = %true) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
        scf.condition(%go) %n, %rows, %nac, %go : i64, i64, i64, i1
      } do {
      ^bb0(%n: i64, %rows: i64, %nac: i64, %go: i1):
        %e2 = func.call @m1v_peek(%s, %c2) : (!llvm.ptr, i64) -> i64
        %eob = arith.cmpi eq, %e2, %c2 : i64
        %o:4 = scf.if %eob -> (i64, i64, i64, i1) {
          func.call @m1v_skip(%s, %c2) : (!llvm.ptr, i64) -> ()
          %f = arith.constant false
          scf.yield %n, %rows, %nac, %f : i64, i64, i64, i1
        } else {
          %e = func.call @m1v_dct(%s, %t) : (!llvm.ptr, !llvm.ptr) -> i64
          %len = arith.andi %e, %c255 : i64
          %val = arith.shrui %e, %c8 : i64
          %nocode = arith.cmpi eq, %len, %c0 : i64
          %esc = arith.cmpi eq, %val, %c0 : i64
          %rl:2 = scf.if %esc -> (i64, i64) {
            func.call @m1v_skip(%s, %c6) : (!llvm.ptr, i64) -> ()
            %run = func.call @m1v_get(%s, %c6) : (!llvm.ptr, i64) -> i64
            %l8 = func.call @m1v_get(%s, %c8) : (!llvm.ptr, i64) -> i64
            %is0 = arith.cmpi eq, %l8, %c0 : i64
            %is128 = arith.cmpi eq, %l8, %c128 : i64
            %long = arith.ori %is0, %is128 : i1
            %lv = scf.if %long -> (i64) {
              %l16 = func.call @m1v_get(%s, %c8) : (!llvm.ptr, i64) -> i64
              %ln = arith.subi %l16, %c256 : i64
              %x = arith.select %is0, %l16, %ln : i64
              scf.yield %x : i64
            } else {
              %big = arith.cmpi ugt, %l8, %c128 : i64
              %ln = arith.subi %l8, %c256 : i64
              %x = arith.select %big, %ln, %l8 : i64
              scf.yield %x : i64
            }
            scf.yield %run, %lv : i64, i64
          } else {
            func.call @m1v_skip(%s, %len) : (!llvm.ptr, i64) -> ()
            %run = arith.andi %val, %c31 : i64
            %mag = arith.shrui %val, %c5 : i64
            %sg = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
            %neg = arith.cmpi ne, %sg, %c0 : i64
            %nm = arith.subi %c0, %mag : i64
            %lv = arith.select %neg, %nm, %mag : i64
            scf.yield %run, %lv : i64, i64
          }
          %n2 = arith.addi %n, %rl#0 : i64
          %over = arith.cmpi ugt, %n2, %c63 : i64
          %bad = arith.ori %nocode, %over : i1
          %r:4 = scf.if %bad -> (i64, i64, i64, i1) {
            func.call @fail(%s) : (!llvm.ptr) -> ()
            %f = arith.constant false
            scf.yield %n, %rows, %nac, %f : i64, i64, i64, i1
          } else {
            %pc:2 = func.call @put_coef(%s, %n2, %rl#1, %intra) : (!llvm.ptr, i64, i64, i1) -> (i64, i64)
            %n3 = arith.addi %n2, %c1 : i64
            %rows2 = arith.ori %rows, %pc#0 : i64
            %nac2 = arith.addi %nac, %pc#1 : i64
            scf.yield %n3, %rows2, %nac2, %true : i64, i64, i64, i1
          }
          scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i1
        }
        scf.yield %o#0, %o#1, %o#2, %o#3 : i64, i64, i64, i1
      }
      scf.yield %w#1, %w#2 : i64, i64
    } else {
      scf.yield %st#1, %st#2 : i64, i64
    }
    %ok = func.call @failed(%s) : (!llvm.ptr) -> i1
    %go = arith.xori %ok, %true : i1
    scf.if %go {
      %mbw = layout.load %d, @m1v_dec::@mbw : !llvm.ptr -> i64
      %curs = layout.load %d, @m1v_dec::@cur : !llvm.ptr -> i64
      %cur = func.call @frame(%d, %curs) : (!llvm.ptr, i64) -> !llvm.ptr
      %mx = arith.remui %addr, %mbw : i64
      %my = arith.divui %addr, %mbw : i64
      // (plane, stride, x, y) of the block.
      %geo:4 = scf.if %luma -> (!llvm.ptr, i64, i64, i64) {
        %p = layout.load %cur, @m1v_frame::@y : !llvm.ptr -> !llvm.ptr
        %stride = arith.muli %mbw, %c16 : i64
        %bx = arith.andi %i, %c1 : i64
        %by = arith.shrui %i, %c1 : i64
        %x0 = arith.muli %mx, %c16 : i64
        %y0 = arith.muli %my, %c16 : i64
        %bx8 = arith.muli %bx, %c8 : i64
        %by8 = arith.muli %by, %c8 : i64
        %x = arith.addi %x0, %bx8 : i64
        %y = arith.addi %y0, %by8 : i64
        scf.yield %p, %stride, %x, %y : !llvm.ptr, i64, i64, i64
      } else {
        %iscb = arith.cmpi eq, %i, %c4 : i64
        %p = scf.if %iscb -> (!llvm.ptr) {
          %q = layout.load %cur, @m1v_frame::@cb : !llvm.ptr -> !llvm.ptr
          scf.yield %q : !llvm.ptr
        } else {
          %q = layout.load %cur, @m1v_frame::@cr : !llvm.ptr -> !llvm.ptr
          scf.yield %q : !llvm.ptr
        }
        %stride = arith.muli %mbw, %c8 : i64
        %x = arith.muli %mx, %c8 : i64
        %y = arith.muli %my, %c8 : i64
        scf.yield %p, %stride, %x, %y : !llvm.ptr, i64, i64, i64
      }
      %row = arith.muli %geo#3, %geo#1 : i64
      %off = arith.addi %row, %geo#2 : i64
      %dst = llvm.getelementptr %geo#0[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dconly = arith.cmpi eq, %fin#1, %c0 : i64
      %add = arith.xori %intra, %true : i1
      func.call @m1v_idct(%blk, %fin#0, %dconly, %dst, %geo#1, %add) : (!llvm.ptr, i64, i1, !llvm.ptr, i64, i1) -> ()
    }
    return
  }

  //===-- macroblocks -----------------------------------------------------===//

  // macroblock_address_increment with stuffing and escapes (0 on error).
  func.func private @mba_inc(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %c33 = arith.constant 33 : i64
    %c34 = arith.constant 34 : i64
    %true = arith.constant true
    %d = func.call @dec(%s) : (!llvm.ptr) -> !llvm.ptr
    %t = layout.load %d, @m1v_dec::@vlc : !llvm.ptr -> !llvm.ptr
    %tab = layout.addr %t, @m1v_vlc::@mba : !llvm.ptr
    %r:2 = scf.while (%acc = %c0, %go = %true) : (i64, i1) -> (i64, i1) {
      scf.condition(%go) %acc, %go : i64, i1
    } do {
    ^bb0(%acc: i64, %go: i1):
      %v = func.call @m1v_vlc(%s, %tab, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %bad = func.call @failed(%s) : (!llvm.ptr) -> i1
      %stuff = arith.cmpi eq, %v, %c34 : i64
      %esc = arith.cmpi eq, %v, %c33 : i64
      %more0 = arith.ori %stuff, %esc : i1
      %f = arith.constant false
      %more = arith.select %bad, %f, %more0 : i1
      %v1 = arith.addi %v, %c1 : i64
      %add0 = arith.select %esc, %c33, %v1 : i64
      %add = arith.select %stuff, %c0, %add0 : i64
      %na = arith.addi %acc, %add : i64
      %res = arith.select %bad, %c0, %na : i64
      scf.yield %res, %more : i64, i1
    }
    return %r#0 : i64
  }

  // One macroblock (after its address increment) at address addr.
  func.func private @macroblock(%s: !llvm.ptr, %addr: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c1024 = arith.constant 1024 : i64
    %true = arith.constant true
    %d = func.call @dec(%s) : (!llvm.ptr) -> !llvm.ptr
    %t = layout.load %d, @m1v_dec::@vlc : !llvm.ptr -> !llvm.ptr
    %pt = layout.load %d, @m1v_dec::@ptype : !llvm.ptr -> i64
    %pt1 = arith.subi %pt, %c1 : i64
    %tbase = arith.muli %pt1, %c64 : i64
    %mbt = layout.addr %t, @m1v_vlc::@mbt[%tbase] : !llvm.ptr
    %fl = func.call @m1v_vlc(%s, %mbt, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %q0 = arith.andi %fl, %c16 : i64
    %hasq = arith.cmpi ne, %q0, %c0 : i64
    scf.if %hasq {
      %q = func.call @m1v_get(%s, %c5) : (!llvm.ptr, i64) -> i64
      // quantiser_scale 0 is forbidden.
      %qz = arith.cmpi eq, %q, %c0 : i64
      scf.if %qz {
        func.call @fail(%s) : (!llvm.ptr) -> ()
      }
      layout.store %q, %s, @m1v_sctx::@qs : i64, !llvm.ptr
    }
    %f0 = arith.andi %fl, %c8 : i64
    %hasf = arith.cmpi ne, %f0, %c0 : i64
    scf.if %hasf {
      %fc = layout.load %d, @m1v_dec::@ffc : !llvm.ptr -> i64
      %fp = layout.load %d, @m1v_dec::@fpf : !llvm.ptr -> i64
      func.call @mv(%s, %c0, %fc, %fp) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %b0 = arith.andi %fl, %c4 : i64
    %hasb = arith.cmpi ne, %b0, %c0 : i64
    scf.if %hasb {
      %fc = layout.load %d, @m1v_dec::@bfc : !llvm.ptr -> i64
      %fp = layout.load %d, @m1v_dec::@fpb : !llvm.ptr -> i64
      func.call @mv(%s, %c1, %fc, %fp) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %i0 = arith.andi %fl, %c1 : i64
    %intra = arith.cmpi ne, %i0, %c0 : i64
    %bad0 = func.call @failed(%s) : (!llvm.ptr) -> i1
    %go0 = arith.xori %bad0, %true : i1
    %cbp = scf.if %go0 -> (i64) {
      %r = scf.if %intra -> (i64) {
        scf.for %k = %c0 to %c4 step %c1 : i64 {
          layout.store %c0, %s, @m1v_sctx::@pred[%k] : i64, !llvm.ptr
        }
        %pia = layout.load %s, @m1v_sctx::@pia : !llvm.ptr -> i64
        %gap = arith.subi %addr, %pia : i64
        %reset = arith.cmpi sgt, %gap, %c1 : i64
        scf.if %reset {
          scf.for %k = %c0 to %c3 step %c1 : i64 {
            layout.store %c1024, %s, @m1v_sctx::@dc[%k] : i64, !llvm.ptr
          }
        }
        layout.store %addr, %s, @m1v_sctx::@pia : i64, !llvm.ptr
        layout.store %fl, %s, @m1v_sctx::@lastfl : i64, !llvm.ptr
        scf.yield %c63 : i64
      } else {
        // P macroblocks without motion_forward use a zero vector.
        %isp = arith.cmpi eq, %pt, %c2 : i64
        %nof = arith.xori %hasf, %true : i1
        %zero = arith.andi %isp, %nof : i1
        scf.if %zero {
          layout.store %c0, %s, @m1v_sctx::@pred[%c0] : i64, !llvm.ptr
          layout.store %c0, %s, @m1v_sctx::@pred[%c1] : i64, !llvm.ptr
          layout.store %c0, %s, @m1v_sctx::@mv[%c0] : i64, !llvm.ptr
          layout.store %c0, %s, @m1v_sctx::@mv[%c1] : i64, !llvm.ptr
        }
        %dirs0 = arith.andi %fl, %c4 : i64
        %dirs1 = arith.ori %dirs0, %f0 : i64
        %dirs = arith.select %zero, %c8, %dirs1 : i64
        %nodir = arith.cmpi eq, %dirs, %c0 : i64
        scf.if %nodir {
          func.call @fail(%s) : (!llvm.ptr) -> ()
        } else {
          func.call @predict(%s, %addr, %dirs) : (!llvm.ptr, i64, i64) -> ()
        }
        layout.store %dirs, %s, @m1v_sctx::@lastfl : i64, !llvm.ptr
        %p0 = arith.andi %fl, %c2 : i64
        %hasp = arith.cmpi ne, %p0, %c0 : i64
        %c = scf.if %hasp -> (i64) {
          %tab = layout.addr %t, @m1v_vlc::@cbp : !llvm.ptr
          %v = func.call @m1v_vlc(%s, %tab, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %c : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %sh = arith.subi %c5, %i : i64
      %bit0 = arith.shrui %cbp, %sh : i64
      %bit = arith.andi %bit0, %c1 : i64
      %coded = arith.cmpi ne, %bit, %c0 : i64
      %bad = func.call @failed(%s) : (!llvm.ptr) -> i1
      %ok = arith.xori %bad, %true : i1
      %do = arith.andi %coded, %ok : i1
      scf.if %do {
        func.call @block(%s, %addr, %i, %intra) : (!llvm.ptr, i64, i64, i1) -> ()
      }
    }
    %isd = arith.cmpi eq, %pt, %c4 : i64
    scf.if %isd {
      // end_of_macroblock
      %e = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
      %z = arith.cmpi ne, %e, %c1 : i64
      scf.if %z {
        func.call @fail(%s) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- slice -----------------------------------------------------------===//

  func.func @m1v_slice(%s: !llvm.ptr, %off: i64, %end: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c23 = arith.constant 23 : i64
    %c1024 = arith.constant 1024 : i64
    %m2 = arith.constant -2 : i64
    %true = arith.constant true
    %false = arith.constant false
    %d = func.call @dec(%s) : (!llvm.ptr) -> !llvm.ptr
    %mbw = layout.load %d, @m1v_dec::@mbw : !llvm.ptr -> i64
    %mbh = layout.load %d, @m1v_dec::@mbh : !llvm.ptr -> i64
    %nmb = arith.muli %mbw, %mbh : i64
    %es = layout.load %d, @m1v_dec::@es : !llvm.ptr -> !llvm.ptr
    %o3 = arith.addi %off, %c3 : i64
    %cp = llvm.getelementptr %es[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %code8 = llvm.load %cp : !llvm.ptr -> i8
    %code = arith.extui %code8 : i8 to i64
    %row = arith.subi %code, %c1 : i64
    %o4 = arith.addi %off, %c4 : i64
    %bit0 = arith.muli %o4, %c8 : i64
    %endbit = arith.muli %end, %c8 : i64
    layout.store %bit0, %s, @m1v_sctx::@bit : i64, !llvm.ptr
    layout.store %endbit, %s, @m1v_sctx::@end : i64, !llvm.ptr
    %rowbad = arith.cmpi uge, %row, %mbh : i64
    cf.cond_br %rowbad, ^fail, ^hdr
  ^hdr:
    %q = func.call @m1v_get(%s, %c5) : (!llvm.ptr, i64) -> i64
    layout.store %q, %s, @m1v_sctx::@qs : i64, !llvm.ptr
    %qz = arith.cmpi eq, %q, %c0 : i64
    cf.cond_br %qz, ^fail, ^extra
  ^extra:
    // extra_bit_slice / extra_information_slice
    %eb = func.call @m1v_get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %more = arith.cmpi ne, %eb, %c0 : i64
    %pos = layout.load %s, @m1v_sctx::@bit : !llvm.ptr -> i64
    %past = arith.cmpi sgt, %pos, %endbit : i64
    cf.cond_br %past, ^fail, ^extra2(%more : i1)
  ^extra2(%m: i1):
    cf.cond_br %m, ^extra_info, ^init
  ^extra_info:
    func.call @m1v_skip(%s, %c8) : (!llvm.ptr, i64) -> ()
    cf.br ^extra
  ^init:
    scf.for %k = %c0 to %c3 step %c1 : i64 {
      layout.store %c1024, %s, @m1v_sctx::@dc[%k] : i64, !llvm.ptr
    }
    scf.for %k = %c0 to %c4 step %c1 : i64 {
      layout.store %c0, %s, @m1v_sctx::@pred[%k] : i64, !llvm.ptr
      layout.store %c0, %s, @m1v_sctx::@mv[%k] : i64, !llvm.ptr
    }
    layout.store %m2, %s, @m1v_sctx::@pia : i64, !llvm.ptr
    layout.store %c0, %s, @m1v_sctx::@lastfl : i64, !llvm.ptr
    %rowaddr = arith.muli %row, %mbw : i64
    %a0 = arith.subi %rowaddr, %c1 : i64
    cf.br ^mb(%a0, %true : i64, i1)
  ^mb(%addr: i64, %first: i1):
    // The slice ends where 23 zero bits begin the next start code.
    %bp = layout.load %s, @m1v_sctx::@bit : !llvm.ptr -> i64
    %atend = arith.cmpi sge, %bp, %endbit : i64
    %nxt = func.call @m1v_peek(%s, %c23) : (!llvm.ptr, i64) -> i64
    %sc = arith.cmpi eq, %nxt, %c0 : i64
    %stop = arith.ori %atend, %sc : i1
    cf.cond_br %stop, ^done, ^inc
  ^inc:
    %inc = func.call @mba_inc(%s) : (!llvm.ptr) -> i64
    %naddr = arith.addi %addr, %inc : i64
    %bad1 = func.call @failed(%s) : (!llvm.ptr) -> i1
    %range = arith.cmpi uge, %naddr, %nmb : i64
    %bad2 = arith.ori %bad1, %range : i1
    cf.cond_br %bad2, ^fail, ^skips
  ^skips:
    %notfirst = arith.xori %first, %true : i1
    %gap = arith.cmpi sgt, %inc, %c1 : i64
    %doskip = arith.andi %notfirst, %gap : i1
    scf.if %doskip {
      %a1 = arith.addi %addr, %c1 : i64
      scf.for %a = %a1 to %naddr step %c1 : i64 {
        %bad = func.call @failed(%s) : (!llvm.ptr) -> i1
        %ok = arith.xori %bad, %true : i1
        scf.if %ok {
          func.call @skipped(%s, %a) : (!llvm.ptr, i64) -> ()
        }
      }
    }
    func.call @macroblock(%s, %naddr) : (!llvm.ptr, i64) -> ()
    %bad3 = func.call @failed(%s) : (!llvm.ptr) -> i1
    cf.cond_br %bad3, ^done, ^mb(%naddr, %false : i64, i1)
  ^fail:
    func.call @fail(%s) : (!llvm.ptr) -> ()
    cf.br ^done
  ^done:
    return
  }
}
