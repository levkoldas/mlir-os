// boxblur_argb tests on 5 x 5 images: one opaque white pixel at (2, 2)
// blurred once with r = 1 becomes 0x1C1C1C1C over its 3 x 3 box (255 / 3
// = 85 per row, then 85 / 3 = 28.3 per column) and 0 elsewhere (outside
// counts as transparent); r = 0 is the identity; three passes keep the
// total alpha within rounding and spread to the 7 x 7 support clipped to
// the image; bad arguments are -EINVAL.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @boxblur_argb(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64

  // A 5 x 5 image, zero but for 0xFFFFFFFF at (2, 2).
  func.func private @dot_image(%px: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c25 = arith.constant 25 : i64
    %z = arith.constant 0 : i32
    %white = arith.constant -1 : i32
    scf.for %i = %c0 to %c25 step %c1 : i64 {
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %z, %p : i32, !llvm.ptr
    }
    %m = llvm.getelementptr %px[12] : (!llvm.ptr) -> !llvm.ptr, i32
    llvm.store %white, %m : i32, !llvm.ptr
    return
  }

  func.func @test_boxblur() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c25 = arith.constant 25 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %px = llvm.alloca %c1 x !llvm.array<25 x i32> : (i64) -> !llvm.ptr
    %tmp = llvm.alloca %c1 x !llvm.array<25 x i32> : (i64) -> !llvm.ptr
    func.call @dot_image(%px) : (!llvm.ptr) -> ()
    %r1 = llvm.call @boxblur_argb(%px, %tmp, %c5, %c5, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %want = arith.constant 0x1C1C1C1C : i32
    %z32 = arith.constant 0 : i32
    %bad = scf.for %i = %c0 to %c25 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %x = arith.remui %i, %c5 : i64
      %y = arith.divui %i, %c5 : i64
      %x0 = arith.cmpi uge, %x, %c1 : i64
      %x1 = arith.cmpi ule, %x, %c3 : i64
      %y0 = arith.cmpi uge, %y, %c1 : i64
      %y1 = arith.cmpi ule, %y, %c3 : i64
      %ix = arith.andi %x0, %x1 : i1
      %iy = arith.andi %y0, %y1 : i1
      %in = arith.andi %ix, %iy : i1
      %exp = arith.select %in, %want, %z32 : i32
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %p : !llvm.ptr -> i32
      %ne = arith.cmpi ne, %v, %exp : i32
      %b1 = arith.select %ne, %c1, %b : i64
      scf.yield %b1 : i64
    }
    %ok2 = arith.cmpi eq, %bad, %c0 : i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // r = 0: unchanged.
    func.call @dot_image(%px) : (!llvm.ptr) -> ()
    %r3 = llvm.call @boxblur_argb(%px, %tmp, %c5, %c5, %c0, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %m = llvm.getelementptr %px[12] : (!llvm.ptr) -> !llvm.ptr, i32
    %mv = llvm.load %m : !llvm.ptr -> i32
    %all = arith.constant -1 : i32
    %ok3a = arith.cmpi eq, %mv, %all : i32
    %ok3b = arith.cmpi eq, %r3, %c0 : i64
    %ok3 = arith.andi %ok3a, %ok3b : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    // Three passes of r = 1: every pixel lit (support 7 x 7 covers the
    // image), corners dimmest, total alpha 255 within the clipped
    // support's loss and rounding.
    %r4 = llvm.call @boxblur_argb(%px, %tmp, %c5, %c5, %c1, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ok4a = arith.cmpi eq, %r4, %c0 : i64
    %lit:2 = scf.for %i = %c0 to %c25 step %c1 iter_args(%n = %c0, %sum = %c0) -> (i64, i64) : i64 {
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %p : !llvm.ptr -> i32
      %v64 = arith.extui %v : i32 to i64
      %c24 = arith.constant 24 : i64
      %a = arith.shrui %v64, %c24 : i64
      %on = arith.cmpi ne, %a, %c0 : i64
      %on64 = arith.extui %on : i1 to i64
      %n1 = arith.addi %n, %on64 : i64
      %s1 = arith.addi %sum, %a : i64
      scf.yield %n1, %s1 : i64, i64
    }
    %ok4b = arith.cmpi eq, %lit#0, %c25 : i64
    %lo = arith.constant 180 : i64
    %ok4c = arith.cmpi sge, %lit#1, %lo : i64
    %ok4d = arith.cmpi sle, %lit#1, %c255 : i64
    %ok4ab = arith.andi %ok4a, %ok4b : i1
    %ok4cd = arith.andi %ok4c, %ok4d : i1
    %ok4 = arith.andi %ok4ab, %ok4cd : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %r5 = llvm.call @boxblur_argb(%px, %tmp, %c0, %c5, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ok5 = arith.cmpi eq, %r5, %einval : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %c128 = arith.constant 128 : i64
    %r6 = llvm.call @boxblur_argb(%px, %tmp, %c5, %c5, %c128, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %ok6 = arith.cmpi eq, %r6, %einval : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    return %e6 : i64
  }
}
