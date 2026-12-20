// Parallel bands of boxblur_argb and integral_image against independent
// serial references, and their timings.
//
// test_boxblur_par: a 640 x 480 pseudo-random image, r = 4, 3 passes:
//   boxblur_argb equals a direct reference that sums every clipped window
//   anew (no running sums) with the same rounding, pixel for pixel; and
//   equals boxblur_argb's own serial path (preemption disabled).
// test_integral_par: 1000 x 700 pseudo-random bytes: integral_image equals
//   the serial recurrence ii = v + up + left - diag entry for entry.
// test_image_par_bench: both from 128 x 128 to 2048 x 2048, serial =
//   the routine with preemption disabled (its serial band loop).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  func.func private @boxblur_argb(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @integral_image(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @n_blur("boxblur_argb_r8x3\00")
  llvm.mlir.global internal constant @n_ii("integral_image\00")

  // One reference 1-D pass: dst[i] = round(sum of the clipped window / d)
  // per channel, lines of n pixels at step `step`, `lines` lines at
  // stride `lstride`.
  func.func private @ref_pass(%src: !llvm.ptr, %dst: !llvm.ptr, %lines: i64, %lstride: i64, %n: i64, %step: i64, %r: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c255 = arith.constant 255 : i64
    %two32 = arith.constant 4294967296 : i64
    %d0 = arith.muli %r, %c2 : i64
    %d = arith.addi %d0, %c1 : i64
    %dm1 = arith.subi %d, %c1 : i64
    %num = arith.addi %two32, %dm1 : i64
    %m = arith.divui %num, %d : i64
    %half = arith.divui %d, %c2 : i64
    %c4 = arith.constant 4 : i64
    scf.for %l = %c0 to %lines step %c1 : i64 {
      %base = arith.muli %l, %lstride : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %lo0 = arith.subi %i, %r : i64
        %lo = arith.maxsi %lo0, %c0 : i64
        %hi0 = arith.addi %i, %r : i64
        %nm1 = arith.subi %n, %c1 : i64
        %hi = arith.minsi %hi0, %nm1 : i64
        %hi1 = arith.addi %hi, %c1 : i64
        %w = scf.for %ch = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %sh = arith.muli %ch, %c8 : i64
          %s = scf.for %j = %lo to %hi1 step %c1 iter_args(%t = %c0) -> (i64) : i64 {
            %o0 = arith.muli %j, %step : i64
            %o = arith.addi %base, %o0 : i64
            %p = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %v32 = llvm.load %p : !llvm.ptr -> i32
            %v = arith.extui %v32 : i32 to i64
            %vs = arith.shrui %v, %sh : i64
            %vc = arith.andi %vs, %c255 : i64
            %t1 = arith.addi %t, %vc : i64
            scf.yield %t1 : i64
          }
          %q0 = arith.addi %s, %half : i64
          %q1 = arith.muli %q0, %m : i64
          %q = arith.shrui %q1, %c32 : i64
          %qs = arith.shli %q, %sh : i64
          %a = arith.ori %acc, %qs : i64
          scf.yield %a : i64
        }
        %o0 = arith.muli %i, %step : i64
        %o = arith.addi %base, %o0 : i64
        %pd = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %w32 = arith.trunci %w : i64 to i32
        llvm.store %w32, %pd : i32, !llvm.ptr
      }
    }
    return
  }

  func.func @test_boxblur_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %w = arith.constant 640 : i64
    %h = arith.constant 480 : i64
    %npx = arith.muli %w, %h : i64
    %bytes = arith.muli %npx, %c4 : i64
    %img = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %a = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %tmp = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %seed = arith.constant 31337 : i64
    func.call @t_fill_bytes(%img, %bytes, %seed) : (!llvm.ptr, i64, i64) -> ()
    %u1 = llvm.call @memcpy(%a, %img, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %rc = func.call @boxblur_argb(%a, %tmp, %w, %h, %c4, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %x1 = func.call @t_expect_eq(%c0, %rc, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %u2 = llvm.call @memcpy(%b, %img, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    scf.for %p = %c0 to %c3 step %c1 : i64 {
      func.call @ref_pass(%b, %tmp, %h, %w, %w, %c1, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
      func.call @ref_pass(%tmp, %b, %w, %c1, %h, %w, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    %same = func.call @t_memeq(%a, %b, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x2 = func.call @t_expect(%x1, %same, %c2) : (i64, i1, i64) -> i64
    %u3 = llvm.call @memcpy(%b, %img, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    %rs = func.call @boxblur_argb(%b, %tmp, %w, %h, %c4, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    %same2 = func.call @t_memeq(%a, %b, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x3 = func.call @t_expect(%x2, %same2, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%img) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    return %x3 : i64
  }

  func.func @test_integral_par() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %w = arith.constant 1000 : i64
    %h = arith.constant 700 : i64
    %n = arith.muli %w, %h : i64
    %ib = arith.muli %n, %c8 : i64
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %ii = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
    %ref = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
    %seed = arith.constant 271828 : i64
    func.call @t_fill_bytes(%src, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %rc = func.call @integral_image(%src, %ii, %w, %h) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %x1 = func.call @t_expect_eq(%c0, %rc, %c0, %c1) : (i64, i64, i64, i64) -> i64
    scf.for %y = %c0 to %h step %c1 : i64 {
      scf.for %x = %c0 to %w step %c1 : i64 {
        %row = arith.muli %y, %w : i64
        %i = arith.addi %row, %x : i64
        %ps = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %ps : !llvm.ptr -> i8
        %v = arith.extui %b8 : i8 to i64
        %top = arith.cmpi eq, %y, %c0 : i64
        %left = arith.cmpi eq, %x, %c0 : i64
        %up = scf.if %top -> (i64) {
          scf.yield %c0 : i64
        } else {
          %j = arith.subi %i, %w : i64
          %p = llvm.getelementptr %ref[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %u = llvm.load %p : !llvm.ptr -> i64
          scf.yield %u : i64
        }
        %lf = scf.if %left -> (i64) {
          scf.yield %c0 : i64
        } else {
          %j = arith.subi %i, %c1 : i64
          %p = llvm.getelementptr %ref[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %u = llvm.load %p : !llvm.ptr -> i64
          scf.yield %u : i64
        }
        %edge = arith.ori %top, %left : i1
        %dg = scf.if %edge -> (i64) {
          scf.yield %c0 : i64
        } else {
          %j0 = arith.subi %i, %w : i64
          %j = arith.subi %j0, %c1 : i64
          %p = llvm.getelementptr %ref[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %u = llvm.load %p : !llvm.ptr -> i64
          scf.yield %u : i64
        }
        %s1 = arith.addi %v, %up : i64
        %s2 = arith.addi %s1, %lf : i64
        %s3 = arith.subi %s2, %dg : i64
        %pd = llvm.getelementptr %ref[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %s3, %pd : i64, !llvm.ptr
      }
    }
    %same = func.call @t_memeq(%ii, %ref, %ib) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x2 = func.call @t_expect(%x1, %same, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%ii) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    return %x2 : i64
  }

  // ctx = {img, tmp, side}
  func.func private @b_blur(%ctx: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %img = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %tp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %tmp = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %sp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    %r = func.call @boxblur_argb(%img, %tmp, %s, %s, %c8, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    return
  }
  func.func private @b_ii(%ctx: !llvm.ptr) {
    %img = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %tp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %tmp = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %sp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    %r = func.call @integral_image(%img, %tmp, %s, %s) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return
  }

  func.func @test_image_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %lo = arith.constant 128 : i64
    %top = arith.constant 2048 : i64
    %px = arith.muli %top, %top : i64
    %bytes = arith.muli %px, %c8 : i64
    %img = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %tmp = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %seed = arith.constant 4 : i64
    func.call @t_fill_bytes(%img, %bytes, %seed) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %img, %ctx : !llvm.ptr, !llvm.ptr
    %tp = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %tmp, %tp : !llvm.ptr, !llvm.ptr
    %sp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %fb = work.fn_addr @b_blur
    %fi = work.fn_addr @b_ii
    %nb = llvm.mlir.addressof @n_blur : !llvm.ptr
    %ni = llvm.mlir.addressof @n_ii : !llvm.ptr
    %fin = scf.while (%s = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %s, %top : i64
      scf.condition(%go) %s : i64
    } do {
    ^bb0(%s: i64):
      llvm.store %s, %sp : i64, !llvm.ptr
      %n = arith.muli %s, %s : i64
      %t1 = func.call @t_best3_serial_ns(%fb, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%fb, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%nb, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %t3 = func.call @t_best3_serial_ns(%fi, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t4 = func.call @t_best3_ns(%fi, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%ni, %n, %t3, %t4) : (!llvm.ptr, i64, i64, i64) -> ()
      %s2 = arith.muli %s, %c2 : i64
      scf.yield %s2 : i64
    }
    llvm.call @free(%img) : (!llvm.ptr) -> ()
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
