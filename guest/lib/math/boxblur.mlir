// Separable box blur of 32-bit pixels (four 8-bit channels, e.g.
// premultiplied 0xAARRGGBB), row-major w x h, stride w words:
//
//   boxblur_argb(px, tmp, w, h, r, passes) -> 0, or -EINVAL unless w, h,
//       passes >= 1 and 0 <= r <= 127
//
// One pass replaces every channel by its mean over the (2r + 1) x (2r + 1)
// box around the pixel, as a horizontal box (px -> tmp) then a vertical
// one (tmp -> px); pixels outside the image count as 0 (transparent), so
// a blurred shape fades out at the border rather than smearing it.  Each
// 1-D box is a running sum (add the entering pixel, drop the leaving
// one): O(1) per pixel whatever r.  Means are rounded to nearest, the
// division by d = 2r + 1 done as a multiply by ceil(2^32 / d) and a shift
// (exact here because every sum s satisfies s d < 2^32: Granlund &
// Montgomery, "Division by Invariant Integers using Multiplication", PLDI
// 1994).  Rounding is monotonic, so a channel never exceeds its pixel's
// alpha when it did not in the input.
//
// `passes` repeated boxes approximate a Gaussian blur (central limit
// theorem; W. M. Wells, "Efficient Synthesis of Gaussian Filters by
// Cascaded Uniform Filters", IEEE PAMI 1986; P. Kovesi, "Fast Almost-
// Gaussian Filtering", DICTA 2010): three passes of radius r give
// sigma^2 = 3 r (r + 1).  tmp holds w h words.  Time O(passes w h),
// extra space O(1) besides tmp.  Production user: the compositor's drop
// shadows (render/frame.mlir).
//
// Parallel form: every 1-D box is independent of the others in its
// direction, so each pass runs the rows in bands of about @BLUR_BAND_PX
// pixels as one work.parallel_for (one band per iteration), then the
// columns in bands of about @BLUR_BAND_PX pixels as a second one (the join
// between them is the barrier the vertical boxes need).  Each line is the
// same box_line call as in the serial order, so the result is
// bit-identical.  Images under @BLUR_PAR_MIN pixels, and callers that may
// not block, run the same bands one after another.  Measured
// (test_image_par_bench, r 8, 3 passes, n = pixels, method in
// guest/layout/libpar.mlir; speedup = serial / parallel time by input size):
// 16K 1.01, 64K 0.97, 256K 1.02, 1M 0.93, 4M 1.11. Crossover, the cutoff: 16
// Ki pixels (@BLUR_PAR_MIN).
// Span O(passes (w h / P + @BLUR_BAND_PX)).
module {
  llvm.func @sched_may_block() -> i1
  // One 1-D box over n pixels at src (step sstep words) into dst (step
  // dstep words): dst[i] = round(sum_{|j - i| <= r} src[j] / d).
  func.func private @box_line(%src: !llvm.ptr, %sstep: i64, %dst: !llvm.ptr, %dstep: i64, %n: i64, %r: i64, %m: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c255 = arith.constant 255 : i64
    %d0 = arith.muli %r, %c2 : i64
    %d = arith.addi %d0, %c1 : i64
    %half = arith.divui %d, %c2 : i64
    // Window [0, r] clipped to the line.
    %r1 = arith.addi %r, %c1 : i64
    %first = arith.minsi %r1, %n : i64
    %init:4 = scf.for %j = %c0 to %first step %c1 iter_args(%sa = %c0, %sr = %c0, %sg = %c0, %sb = %c0) -> (i64, i64, i64, i64) : i64 {
      %o = arith.muli %j, %sstep : i64
      %p = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v32 = llvm.load %p : !llvm.ptr -> i32
      %v = arith.extui %v32 : i32 to i64
      %a = arith.shrui %v, %c24 : i64
      %rr0 = arith.shrui %v, %c16 : i64
      %rr = arith.andi %rr0, %c255 : i64
      %g0 = arith.shrui %v, %c8 : i64
      %g = arith.andi %g0, %c255 : i64
      %b = arith.andi %v, %c255 : i64
      %na = arith.addi %sa, %a : i64
      %nr = arith.addi %sr, %rr : i64
      %ng = arith.addi %sg, %g : i64
      %nb = arith.addi %sb, %b : i64
      scf.yield %na, %nr, %ng, %nb : i64, i64, i64, i64
    }
    %fin:4 = scf.for %i = %c0 to %n step %c1 iter_args(%sa = %init#0, %sr = %init#1, %sg = %init#2, %sb = %init#3) -> (i64, i64, i64, i64) : i64 {
      %qa0 = arith.addi %sa, %half : i64
      %qr0 = arith.addi %sr, %half : i64
      %qg0 = arith.addi %sg, %half : i64
      %qb0 = arith.addi %sb, %half : i64
      %qa1 = arith.muli %qa0, %m : i64
      %qr1 = arith.muli %qr0, %m : i64
      %qg1 = arith.muli %qg0, %m : i64
      %qb1 = arith.muli %qb0, %m : i64
      %qa = arith.shrui %qa1, %c32 : i64
      %qr = arith.shrui %qr1, %c32 : i64
      %qg = arith.shrui %qg1, %c32 : i64
      %qb = arith.shrui %qb1, %c32 : i64
      %wa = arith.shli %qa, %c24 : i64
      %wr = arith.shli %qr, %c16 : i64
      %wg = arith.shli %qg, %c8 : i64
      %w0 = arith.ori %wa, %wr : i64
      %w1 = arith.ori %w0, %wg : i64
      %w2 = arith.ori %w1, %qb : i64
      %w = arith.trunci %w2 : i64 to i32
      %od = arith.muli %i, %dstep : i64
      %dp = llvm.getelementptr %dst[%od] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %w, %dp : i32, !llvm.ptr
      // Slide: pixel i + r + 1 enters, pixel i - r leaves.
      %in = arith.addi %i, %r1 : i64
      %out = arith.subi %i, %r : i64
      %has_in = arith.cmpi slt, %in, %n : i64
      %has_out = arith.cmpi sge, %out, %c0 : i64
      %e:4 = scf.if %has_in -> (i64, i64, i64, i64) {
        %o = arith.muli %in, %sstep : i64
        %p = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v32 = llvm.load %p : !llvm.ptr -> i32
        %v = arith.extui %v32 : i32 to i64
        %a = arith.shrui %v, %c24 : i64
        %rr0 = arith.shrui %v, %c16 : i64
        %rr = arith.andi %rr0, %c255 : i64
        %g0 = arith.shrui %v, %c8 : i64
        %g = arith.andi %g0, %c255 : i64
        %b = arith.andi %v, %c255 : i64
        scf.yield %a, %rr, %g, %b : i64, i64, i64, i64
      } else {
        scf.yield %c0, %c0, %c0, %c0 : i64, i64, i64, i64
      }
      %l:4 = scf.if %has_out -> (i64, i64, i64, i64) {
        %o = arith.muli %out, %sstep : i64
        %p = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v32 = llvm.load %p : !llvm.ptr -> i32
        %v = arith.extui %v32 : i32 to i64
        %a = arith.shrui %v, %c24 : i64
        %rr0 = arith.shrui %v, %c16 : i64
        %rr = arith.andi %rr0, %c255 : i64
        %g0 = arith.shrui %v, %c8 : i64
        %g = arith.andi %g0, %c255 : i64
        %b = arith.andi %v, %c255 : i64
        scf.yield %a, %rr, %g, %b : i64, i64, i64, i64
      } else {
        scf.yield %c0, %c0, %c0, %c0 : i64, i64, i64, i64
      }
      %na0 = arith.addi %sa, %e#0 : i64
      %nr0 = arith.addi %sr, %e#1 : i64
      %ng0 = arith.addi %sg, %e#2 : i64
      %nb0 = arith.addi %sb, %e#3 : i64
      %na = arith.subi %na0, %l#0 : i64
      %nr = arith.subi %nr0, %l#1 : i64
      %ng = arith.subi %ng0, %l#2 : i64
      %nb = arith.subi %nb0, %l#3 : i64
      scf.yield %na, %nr, %ng, %nb : i64, i64, i64, i64
    }
    return
  }

  // Horizontal boxes of rows [b rb, min((b + 1) rb, h)): px -> tmp.
  func.func private @row_band(%px: !llvm.ptr, %tmp: !llvm.ptr, %w: i64, %h: i64, %r: i64, %m: i64, %rb: i64, %b: i64) {
    %c1 = arith.constant 1 : i64
    %y0 = arith.muli %b, %rb : i64
    %y1a = arith.addi %y0, %rb : i64
    %y1 = arith.minui %y1a, %h : i64
    scf.for %y = %y0 to %y1 step %c1 : i64 {
      %o = arith.muli %y, %w : i64
      %s = llvm.getelementptr %px[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %t = llvm.getelementptr %tmp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      func.call @box_line(%s, %c1, %t, %c1, %w, %r, %m) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  }

  // Vertical boxes of columns [b cb, min((b + 1) cb, w)): tmp -> px.
  func.func private @col_band(%px: !llvm.ptr, %tmp: !llvm.ptr, %w: i64, %h: i64, %r: i64, %m: i64, %cb: i64, %b: i64) {
    %c1 = arith.constant 1 : i64
    %x0 = arith.muli %b, %cb : i64
    %x1a = arith.addi %x0, %cb : i64
    %x1 = arith.minui %x1a, %w : i64
    scf.for %x = %x0 to %x1 step %c1 : i64 {
      %s = llvm.getelementptr %tmp[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %t = llvm.getelementptr %px[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      func.call @box_line(%s, %w, %t, %w, %h, %r, %m) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> ()
    }
    return
  }

  func.func @boxblur_argb(%px: !llvm.ptr, %tmp: !llvm.ptr, %w: i64, %h: i64, %r: i64, %passes: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c127 = arith.constant 127 : i64
    %two32 = arith.constant 4294967296 : i64
    %einval = arith.constant -22 : i64
    %v0 = arith.cmpi sge, %w, %c1 : i64
    %v1 = arith.cmpi sge, %h, %c1 : i64
    %v2 = arith.cmpi sge, %passes, %c1 : i64
    %v3 = arith.cmpi sge, %r, %c0 : i64
    %v4 = arith.cmpi sle, %r, %c127 : i64
    %v01 = arith.andi %v0, %v1 : i1
    %v23 = arith.andi %v2, %v3 : i1
    %v014 = arith.andi %v01, %v4 : i1
    %valid = arith.andi %v014, %v23 : i1
    cf.cond_br %valid, ^blur, ^bad
  ^blur:
    %d0 = arith.muli %r, %c2 : i64
    %d = arith.addi %d0, %c1 : i64
    // ceil(2^32 / d)
    %dm1 = arith.subi %d, %c1 : i64
    %num = arith.addi %two32, %dm1 : i64
    %m = arith.divui %num, %d : i64
    // Rows per row band, columns per column band, and the band counts.
    %band = layout.constant @BLUR_BAND_PX
    %rb0 = arith.divui %band, %w : i64
    %rb = arith.maxui %rb0, %c1 : i64
    %cb0 = arith.divui %band, %h : i64
    %cb = arith.maxui %cb0, %c1 : i64
    %nr0 = arith.addi %h, %rb : i64
    %nr1 = arith.subi %nr0, %c1 : i64
    %nr = arith.divui %nr1, %rb : i64
    %nc0 = arith.addi %w, %cb : i64
    %nc1 = arith.subi %nc0, %c1 : i64
    %nc = arith.divui %nc1, %cb : i64
    %npx = arith.muli %w, %h : i64
    %min = layout.constant @BLUR_PAR_MIN
    %big = arith.cmpi uge, %npx, %min : i64
    %par = scf.if %big -> (i1) {
      %mb = llvm.call @sched_may_block() : () -> i1
      scf.yield %mb : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.for %p = %c0 to %passes step %c1 : i64 {
      scf.if %par {
        work.parallel_for %c0 to %nr grain %c1 {
        ^bb0(%b: i64):
          func.call @row_band(%px, %tmp, %w, %h, %r, %m, %rb, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
          work.parallel_yield
        }
        work.parallel_for %c0 to %nc grain %c1 {
        ^bb0(%b: i64):
          func.call @col_band(%px, %tmp, %w, %h, %r, %m, %cb, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
          work.parallel_yield
        }
      } else {
        scf.for %b = %c0 to %nr step %c1 : i64 {
          func.call @row_band(%px, %tmp, %w, %h, %r, %m, %rb, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
        }
        scf.for %b = %c0 to %nc step %c1 : i64 {
          func.call @col_band(%px, %tmp, %w, %h, %r, %m, %cb, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
        }
      }
    }
    return %c0 : i64
  ^bad:
    return %einval : i64
  }
}
