// Vector source-over spans (guest/render/canvas.mlir) against the scalar
// span they replaced, kept here as the reference: canvas_over per pixel.
//   test_canvas_span_exact  canvas_fill_rect of 1-row rectangles of every
//       width 0..20 at x 0..3, in four translucent colors, one opaque and
//       one fully transparent, over pseudo-random pixels (opaque ones, the
//       vector blend's case, for every other rectangle): bitwise the
//       reference, and the pixels around the span untouched.
//   test_canvas_simd_bench  a full 640 x 480 translucent fill over opaque
//       pseudo-random pixels, reference then vector, best of 5 runs, TSC
//       cycles per pixel:
//         bench: canvas blend X.XX -> Y.YY cycles/pixel
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @canvas_over(i64, i64) -> i64
  llvm.func @canvas_fill_rect(!llvm.ptr, i64, i64, i64, i64, i64)

  llvm.mlir.global internal constant @colors(dense<[2151686160, 1075843080, 3231735904, 16843009, 4279383126, 0]> : tensor<6xi64>) : !llvm.array<6 x i64>
  llvm.mlir.global internal constant @m_bench("bench: canvas blend \00")
  llvm.mlir.global internal constant @m_arrow(" -> \00")
  llvm.mlir.global internal constant @m_unit(" cycles/pixel\0A\00")

  // n pseudo-random 32-bit words (64-bit LCG, Knuth MMIX constants).
  func.func private @noise(%b: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %mul = arith.constant 6364136223846793005 : i64
    %inc = arith.constant 1442695040888963407 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = arith.muli %x, %mul : i64
      %x2 = arith.addi %x1, %inc : i64
      %h = arith.shrui %x2, %c32 : i64
      %w = arith.trunci %h : i64 to i32
      %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %w, %p : i32, !llvm.ptr
      scf.yield %x2 : i64
    }
    return
  }

  // Alpha of the n words at b set to 255.
  func.func private @opaque(%b: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a = arith.constant -16777216 : i32
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %p : !llvm.ptr -> i32
      %o = arith.ori %v, %a : i32
      llvm.store %o, %p : i32, !llvm.ptr
    }
    return
  }

  // The scalar span: n pixels from p, each canvas_over(color, pixel).
  func.func private @ref_span(%p: !llvm.ptr, %n: i64, %color: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %d = llvm.load %q : !llvm.ptr -> i32
      %d64 = arith.extui %d : i32 to i64
      %o = llvm.call @canvas_over(%color, %d64) : (i64, i64) -> i64
      %o32 = arith.trunci %o : i64 to i32
      llvm.store %o32, %q : i32, !llvm.ptr
    }
    return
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

  func.func @test_canvas_span_exact() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c21 = arith.constant 21 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %row = arith.constant 128 : i64
    %a = llvm.call @alloc_zeroed(%row) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc_zeroed(%row) : (i64) -> !llvm.ptr
    %cv_sz = layout.size @canvas
    %cv = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %b, %c32, %c1, %c128) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %tbl = llvm.mlir.addressof @colors : !llvm.ptr
    %r = scf.for %ci = %c0 to %c6 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %cp = llvm.getelementptr %tbl[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %color = llvm.load %cp : !llvm.ptr -> i64
      %r1 = scf.for %x = %c0 to %c4 step %c1 iter_args(%acc1 = %acc) -> (i64) : i64 {
        %r2 = scf.for %w = %c0 to %c21 step %c1 iter_args(%acc2 = %acc1) -> (i64) : i64 {
          %s0 = arith.muli %ci, %c128 : i64
          %s1 = arith.muli %x, %c32 : i64
          %s2 = arith.addi %s0, %s1 : i64
          %seed = arith.addi %s2, %w : i64
          func.call @noise(%a, %c32, %seed) : (!llvm.ptr, i64, i64) -> ()
          %xw = arith.addi %x, %w : i64
          %odd = arith.andi %xw, %c1 : i64
          %even = arith.cmpi eq, %odd, %c0 : i64
          scf.if %even {
            func.call @opaque(%a, %c32) : (!llvm.ptr, i64) -> ()
          }
          %cp2 = llvm.call @memcpy(%b, %a, %row) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %ap = llvm.getelementptr %a[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          func.call @ref_span(%ap, %w, %color) : (!llvm.ptr, i64, i64) -> ()
          llvm.call @canvas_fill_rect(%cv, %x, %c0, %w, %c1, %color) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
          %eq = func.call @t_memeq(%a, %b, %row) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          %code = arith.addi %ci, %c1 : i64
          %n = func.call @t_expect(%acc2, %eq, %code) : (i64, i1, i64) -> i64
          scf.yield %n : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_canvas_simd_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c100 = arith.constant 100 : i64
    %w = arith.constant 640 : i64
    %h = arith.constant 480 : i64
    %stride = arith.constant 2560 : i64
    %px = arith.constant 307200 : i64
    %bytes = arith.constant 1228800 : i64
    %max = arith.constant 9223372036854775807 : i64
    %color = arith.constant 0x80402010 : i64
    %seed = arith.constant 99 : i64
    %a = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    func.call @noise(%a, %px, %seed) : (!llvm.ptr, i64, i64) -> ()
    func.call @opaque(%a, %px) : (!llvm.ptr, i64) -> ()
    %cp = llvm.call @memcpy(%b, %a, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %cv_sz = layout.size @canvas
    %cv = llvm.alloca %cv_sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %b, %w, %h, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    // Each run blends both images once more, so they stay equal.
    %best:2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%br = %max, %bv = %max) -> (i64, i64) : i64 {
      %t0 = native.rdtsc
      func.call @ref_span(%a, %px, %color) : (!llvm.ptr, i64, i64) -> ()
      %t1 = native.rdtsc
      llvm.call @canvas_fill_rect(%cv, %c0, %c0, %w, %h, %color) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      %t2 = native.rdtsc
      %dr = arith.subi %t1, %t0 : i64
      %dv = arith.subi %t2, %t1 : i64
      %br1 = arith.minui %br, %dr : i64
      %bv1 = arith.minui %bv, %dv : i64
      scf.yield %br1, %bv1 : i64, i64
    }
    %eq = func.call @t_memeq(%a, %b, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r = func.call @t_expect(%c0, %eq, %c1) : (i64, i1, i64) -> i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    %r100 = arith.muli %best#0, %c100 : i64
    %rc = arith.divui %r100, %px : i64
    func.call @put_cents(%rc) : (i64) -> ()
    %ma = llvm.mlir.addressof @m_arrow : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    %v100 = arith.muli %best#1, %c100 : i64
    %vc = arith.divui %v100, %px : i64
    func.call @put_cents(%vc) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
