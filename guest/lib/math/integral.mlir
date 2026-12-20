// Integral image (summed-area table; F. C. Crow, "Summed-Area Tables for
// Texture Mapping", SIGGRAPH 1984) of a w x h row-major u8 image, and O(1)
// rectangle sums over it.
//
// API:
//   integral_image(src, ii, w, h) -> i64
//       ii[y*w + x] = sum of src[y'*w + x'] for y' <= y, x' <= x (i64);
//       0, or -1 if w == 0 or h == 0
//   integral_rect_sum(ii, w, h, x0, y0, x1, y1) -> i64
//       sum over the inclusive rectangle [x0, x1] x [y0, y1]; coordinates
//       (signed) are first clamped to the image; 0 if x0 > x1 or y0 > y1
//       after clamping; -1 if w == 0 or h == 0
//
// integral_image runs in two passes (the separable form of the table:
// ii = column prefix of row prefixes): (1) every row's prefix sums,
// rows in bands of about @II_BAND_PX pixels; (2) every column's prefix
// sums over the rows, columns in bands of about @II_BAND_PX pixels.  Both
// passes are work.parallel_for over the bands (one band per iteration)
// from @II_PAR_MIN pixels on; smaller images, and callers that may not
// block or find no parallel width (sched_parallel_ok), run the same bands
// one after another.  Integer sums: the result
// equals the serial recurrence exactly.  Measured (test_image_par_bench, n =
// pixels, RR-pinned vCPUs, method in guest/layout/libpar.mlir; speedup =
// serial / parallel time by input size, median of 3 boots): 16K 1.01 (one
// band), 64K 1.44, 256K 2.56, 1M 2.56, 4M 2.26.  Crossover, the cutoff: 64
// Ki pixels, two bands (@II_PAR_MIN).
// Complexity: integral_image O(w h) time, span O(w h / P + @II_BAND_PX),
// O(1) extra space; integral_rect_sum O(1).
module {
  func.func private @sched_parallel_ok() -> i1

  // Pass 1 on rows [b rb, min((b + 1) rb, h)): ii[y][x] = sum src[y][0..x].
  func.func private @row_band(%src: !llvm.ptr, %ii: !llvm.ptr, %w: i64, %h: i64, %rb: i64, %b: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %y0 = arith.muli %b, %rb : i64
    %y1a = arith.addi %y0, %rb : i64
    %y1 = arith.minui %y1a, %h : i64
    scf.for %y = %y0 to %y1 step %c1 : i64 {
      %row = arith.muli %y, %w : i64
      %t = scf.for %x = %c0 to %w step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %i = arith.addi %row, %x : i64
        %ps = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v8 = llvm.load %ps : !llvm.ptr -> i8
        %v = arith.extui %v8 : i8 to i64
        %a = arith.addi %acc, %v : i64
        %pd = llvm.getelementptr %ii[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %a, %pd : i64, !llvm.ptr
        scf.yield %a : i64
      }
    }
    return
  }

  // Pass 2 on columns [b cb, min((b + 1) cb, w)): ii[y][x] += ii[y-1][x],
  // row by row so each band streams whole cache lines.
  func.func private @col_band(%ii: !llvm.ptr, %w: i64, %h: i64, %cb: i64, %b: i64) {
    %c1 = arith.constant 1 : i64
    %x0 = arith.muli %b, %cb : i64
    %x1a = arith.addi %x0, %cb : i64
    %x1 = arith.minui %x1a, %w : i64
    scf.for %y = %c1 to %h step %c1 : i64 {
      %row = arith.muli %y, %w : i64
      %up = arith.subi %row, %w : i64
      scf.for %x = %x0 to %x1 step %c1 : i64 {
        %i = arith.addi %row, %x : i64
        %j = arith.addi %up, %x : i64
        %pi = llvm.getelementptr %ii[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pj = llvm.getelementptr %ii[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a = llvm.load %pi : !llvm.ptr -> i64
        %u = llvm.load %pj : !llvm.ptr -> i64
        %s = arith.addi %a, %u : i64
        llvm.store %s, %pi : i64, !llvm.ptr
      }
    }
    return
  }
  // min(max(v, 0), hi), signed.
  func.func private @ii_clamp(%v: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %lo = arith.maxsi %v, %c0 : i64
    %r = arith.minsi %lo, %hi : i64
    return %r : i64
  }

  // ii[y*w + x] if valid and (x, y) lies in the image (unsigned), else 0.
  func.func private @ii_at(%ii: !llvm.ptr, %w: i64, %h: i64, %x: i64, %y: i64, %valid: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %inx = arith.cmpi ult, %x, %w : i64
    %iny = arith.cmpi ult, %y, %h : i64
    %in = arith.andi %inx, %iny : i1
    %ok = arith.andi %valid, %in : i1
    %r = scf.if %ok -> (i64) {
      %row = arith.muli %y, %w : i64
      %i = arith.addi %row, %x : i64
      %p = llvm.getelementptr %ii[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @integral_image(%src: !llvm.ptr, %ii: !llvm.ptr, %w: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -1 : i64
    %wpos = arith.cmpi ugt, %w, %c0 : i64
    %hpos = arith.cmpi ugt, %h, %c0 : i64
    %ok = arith.andi %wpos, %hpos : i1
    %res = scf.if %ok -> (i64) {
      %band = layout.constant @II_BAND_PX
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
      %min = layout.constant @II_PAR_MIN
      %big = arith.cmpi uge, %npx, %min : i64
      %par = scf.if %big -> (i1) {
        %m = func.call @sched_parallel_ok() : () -> i1
        scf.yield %m : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.if %par {
        work.parallel_for %c0 to %nr grain %c1 {
        ^bb0(%b: i64):
          func.call @row_band(%src, %ii, %w, %h, %rb, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
          work.parallel_yield
        }
        work.parallel_for %c0 to %nc grain %c1 {
        ^bb0(%b: i64):
          func.call @col_band(%ii, %w, %h, %cb, %b) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          work.parallel_yield
        }
      } else {
        scf.for %b = %c0 to %nr step %c1 : i64 {
          func.call @row_band(%src, %ii, %w, %h, %rb, %b) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
        }
        scf.for %b = %c0 to %nc step %c1 : i64 {
          func.call @col_band(%ii, %w, %h, %cb, %b) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        }
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }

  func.func @integral_rect_sum(%ii: !llvm.ptr, %w: i64, %h: i64, %x0r: i64, %y0r: i64, %x1r: i64, %y1r: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -1 : i64
    %true = arith.constant true
    %wpos = arith.cmpi ugt, %w, %c0 : i64
    %hpos = arith.cmpi ugt, %h, %c0 : i64
    %ok = arith.andi %wpos, %hpos : i1
    %res = scf.if %ok -> (i64) {
      %wm1 = arith.subi %w, %c1 : i64
      %hm1 = arith.subi %h, %c1 : i64
      %x0 = func.call @ii_clamp(%x0r, %wm1) : (i64, i64) -> i64
      %y0 = func.call @ii_clamp(%y0r, %hm1) : (i64, i64) -> i64
      %x1 = func.call @ii_clamp(%x1r, %wm1) : (i64, i64) -> i64
      %y1 = func.call @ii_clamp(%y1r, %hm1) : (i64, i64) -> i64
      %xbad = arith.cmpi sgt, %x0, %x1 : i64
      %ybad = arith.cmpi sgt, %y0, %y1 : i64
      %empty = arith.ori %xbad, %ybad : i1
      %s = scf.if %empty -> (i64) {
        scf.yield %c0 : i64
      } else {
        %xl = arith.subi %x0, %c1 : i64
        %yt = arith.subi %y0, %c1 : i64
        %hasl = arith.cmpi sge, %x0, %c1 : i64
        %hast = arith.cmpi sge, %y0, %c1 : i64
        %hasd = arith.andi %hasl, %hast : i1
        %a = func.call @ii_at(%ii, %w, %h, %x1, %y1, %true) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
        %b = func.call @ii_at(%ii, %w, %h, %xl, %y1, %hasl) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
        %c = func.call @ii_at(%ii, %w, %h, %x1, %yt, %hast) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
        %d = func.call @ii_at(%ii, %w, %h, %xl, %yt, %hasd) : (!llvm.ptr, i64, i64, i64, i64, i1) -> i64
        %t1 = arith.subi %a, %b : i64
        %t2 = arith.subi %t1, %c : i64
        %t3 = arith.addi %t2, %d : i64
        scf.yield %t3 : i64
      }
      scf.yield %s : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }
}
