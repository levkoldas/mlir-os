// Parallel image paths against serial references (each test also prints
// "bench: <item> <w>x<h> <us> us"; run with CPUS=1 and the default 4 for
// the speedups recorded in the module headers and SPEC 17.5 / 18.3).
//   test_view_over_black  every (channel, alpha) pair of a 256 x 256 BMP
//                         through image_decode equals the scalar
//                         (c a + 127) / 255 the vector div255 replaces,
//                         and a 2048 x 2048 alpha BMP round-trips
//                         (bmp_encode's parallel rows, bmp_decode's
//                         parallel rows, image_decode_argb) bit-exactly,
//                         its image_decode equal to the scalar composite.
//   test_ppm_par          a 2048 x 1024 P6 decodes to the words a scalar
//                         loop over the samples gives.
//   test_tga_par          a 2048 x 1024 bottom-up 24-bit raw TGA decodes
//                         to the scalar reference.
//   test_png_par          a 2048 x 2048 RGBA image round-trips through
//                         png_encode and png_decode (64 mARK segments
//                         inflated, unfiltered and converted in parallel).
//   test_qoi_enc_par      qoi_encode of photo-like pixels (gradients, runs,
//                         noise, some alpha) at 512 x 512, 1024 x 1024
//                         and 2048 x 2048: the parallel form's bytes equal
//                         the single pass's (preemption disabled) and
//                         decode back to the pixels; prints "bench
//                         qoi_encode n <px> serial_us .. par_us .."; the
//                         2048 x 2048 QOI's image_decode (sequential QOI
//                         decoder, then the parallel swizzle + composite
//                         pass of media/view.mlir finish_px) equals the
//                         scalar composite, printed as "bench
//                         image_decode_qoi" serial against parallel.
//   test_view_key         image_key (the view cache's content key) of 1, 2,
//                         4, 8 and 16 MiB plus 5 bytes equals its
//                         definition (XXH64 below 4 MiB, else XXH64 over
//                         the per-piece XXH64 digests) computed here; prints
//                         "bench image_key n <bytes> serial_us .. par_us ..".
//   test_scale_hook       scale_area_hook (the banded parallel scaler the
//                         view runs) equals scale_area; the hook sees every
//                         destination row once; a hook asking to stop gives
//                         -ECANCELED.
// Each test returns 0 or the number of the first failed check.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @bmp_encode(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @image_decode(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @image_decode_argb(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ppm_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @tga_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scale_area(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scale_area_hook(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @qoi_encode(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @image_key(!llvm.ptr, i64) -> i64
  llvm.func @xxh64(!llvm.ptr, i64, i64) -> i64
  llvm.mlir.global internal constant @n_key("image_key\00")
  llvm.mlir.global internal @key_sink(0 : i64) {addr_space = 0 : i32} : i64
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  llvm.mlir.global internal constant @n_qoienc("qoi_encode\00")
  llvm.mlir.global internal constant @n_qoidec("image_decode_qoi\00")
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @m_bench("bench: \00")
  llvm.mlir.global internal constant @m_us(" us\0A\00")
  llvm.mlir.global internal constant @n_bmpenc("bmp_encode 2048x2048 \00")
  llvm.mlir.global internal constant @n_bmpdec("image_decode bmp alpha 2048x2048 \00")
  llvm.mlir.global internal constant @n_ppm("ppm_decode 2048x1024 \00")
  llvm.mlir.global internal constant @n_tga("tga_decode 2048x1024 \00")
  llvm.mlir.global internal constant @n_scale("scale_area_hook 4096x3072->1280x960 \00")
  llvm.mlir.global internal constant @ppm_hdr("P6\0A2048 1024\0A255\0A")

  // Prints "bench: <name><us since t0> us".
  func.func private @bench(%name: !llvm.ptr, %t0: i64) {
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    %k = arith.constant 1000 : i64
    %us = arith.divui %d, %k : i64
    %b = llvm.mlir.addressof @m_bench : !llvm.ptr
    %u = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%b) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    llvm.call @putu64(%us) : (i64) -> ()
    llvm.call @puts(%u) : (!llvm.ptr) -> ()
    return
  }

  // A 32-bit pseudo-random word for index i (splitmix64's finaliser).
  func.func private @rnd(%i: i64) -> i32 {
    %g = arith.constant -7046029254386353131 : i64
    %m1 = arith.constant -4658895280553007687 : i64
    %m2 = arith.constant -7723592293110705685 : i64
    %c30 = arith.constant 30 : i64
    %c27 = arith.constant 27 : i64
    %c31 = arith.constant 31 : i64
    %x0 = arith.muli %i, %g : i64
    %s1 = arith.shrui %x0, %c30 : i64
    %x1 = arith.xori %x0, %s1 : i64
    %x2 = arith.muli %x1, %m1 : i64
    %s2 = arith.shrui %x2, %c27 : i64
    %x3 = arith.xori %x2, %s2 : i64
    %x4 = arith.muli %x3, %m2 : i64
    %s3 = arith.shrui %x4, %c31 : i64
    %x5 = arith.xori %x4, %s3 : i64
    %r = arith.trunci %x5 : i64 to i32
    return %r : i32
  }

  // Scalar composite over black of one 0xAARRGGBB word.
  func.func private @ref_over(%v32: i32) -> i32 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c127 = arith.constant 127 : i64
    %c255 = arith.constant 255 : i64
    %op = arith.constant 4278190080 : i64
    %v = arith.extui %v32 : i32 to i64
    %a = arith.shrui %v, %c24 : i64
    %r0 = arith.shrui %v, %c16 : i64
    %r = arith.andi %r0, %c255 : i64
    %g0 = arith.shrui %v, %c8 : i64
    %g = arith.andi %g0, %c255 : i64
    %b = arith.andi %v, %c255 : i64
    %ra = arith.muli %r, %a : i64
    %ga = arith.muli %g, %a : i64
    %ba = arith.muli %b, %a : i64
    %ra1 = arith.addi %ra, %c127 : i64
    %ga1 = arith.addi %ga, %c127 : i64
    %ba1 = arith.addi %ba, %c127 : i64
    %rn = arith.divui %ra1, %c255 : i64
    %gn = arith.divui %ga1, %c255 : i64
    %bn = arith.divui %ba1, %c255 : i64
    %rs = arith.shli %rn, %c16 : i64
    %gs = arith.shli %gn, %c8 : i64
    %x1 = arith.ori %op, %rs : i64
    %x2 = arith.ori %x1, %gs : i64
    %x3 = arith.ori %x2, %bn : i64
    %w = arith.trunci %x3 : i64 to i32
    return %w : i32
  }

  // Number of words i < n where got[i] != ref_over(src[i]).
  func.func private @over_mismatch(%src: !llvm.ptr, %got: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %gp = llvm.getelementptr %got[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %s = llvm.load %sp : !llvm.ptr -> i32
      %g = llvm.load %gp : !llvm.ptr -> i32
      %want = func.call @ref_over(%s) : (i32) -> i32
      %ne = arith.cmpi ne, %g, %want : i32
      %d = arith.extui %ne : i1 to i64
      %e1 = arith.addi %e, %d : i64
      scf.yield %e1 : i64
    }
    return %bad : i64
  }

  func.func @test_view_over_black() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c2048 = arith.constant 2048 : i64
    %hdr = arith.constant 4096 : i64
    // Pixel a * 256 + c: alpha a, red c, green 255 - c, blue c xor a.
    %n0 = arith.muli %c256, %c256 : i64
    %b0 = arith.muli %n0, %c4 : i64
    %px0 = llvm.call @alloc(%b0) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n0 step %c1 : i64 {
      %a = arith.shrui %i, %c8 : i64
      %c = arith.andi %i, %c255 : i64
      %gr = arith.subi %c255, %c : i64
      %bl = arith.xori %c, %a : i64
      %as = arith.shli %a, %c24 : i64
      %rs = arith.shli %c, %c16 : i64
      %gs = arith.shli %gr, %c8 : i64
      %v1 = arith.ori %as, %rs : i64
      %v2 = arith.ori %v1, %gs : i64
      %v3 = arith.ori %v2, %bl : i64
      %v = arith.trunci %v3 : i64 to i32
      %p = llvm.getelementptr %px0[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %v, %p : i32, !llvm.ptr
    }
    %cap0 = arith.addi %b0, %hdr : i64
    %enc0 = llvm.call @alloc(%cap0) : (i64) -> !llvm.ptr
    %l0 = llvm.call @bmp_encode(%px0, %c256, %c256, %enc0, %cap0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r0 = llvm.call @image_decode(%enc0, %l0, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%c0, %r0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %r0, %c0 : i64
    %e2 = scf.if %ok0 -> (i64) {
      %d = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
      %bad = func.call @over_mismatch(%px0, %d, %n0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @free(%d) : (!llvm.ptr) -> ()
      %c2 = arith.constant 2 : i64
      %x = func.call @t_expect_eq(%e1, %bad, %c0, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e1 : i64
    }
    llvm.call @free(%enc0) : (!llvm.ptr) -> ()
    llvm.call @free(%px0) : (!llvm.ptr) -> ()
    // 2048 x 2048 random pixels (some alpha below 255).
    %n = arith.muli %c2048, %c2048 : i64
    %bytes = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @rnd(%i) : (i64) -> i32
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %v, %p : i32, !llvm.ptr
    }
    %cap = arith.addi %bytes, %hdr : i64
    %enc = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %l = llvm.call @bmp_encode(%px, %c2048, %c2048, %enc, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %nb1 = llvm.mlir.addressof @n_bmpenc : !llvm.ptr
    func.call @bench(%nb1, %t0) : (!llvm.ptr, i64) -> ()
    %r1 = llvm.call @image_decode_argb(%enc, %l, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %c3 = arith.constant 3 : i64
    %e3 = func.call @t_expect_eq(%e2, %r1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %e4 = scf.if %ok1 -> (i64) {
      %d = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
      %m = llvm.call @memcmp(%d, %px, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      llvm.call @free(%d) : (!llvm.ptr) -> ()
      %z = arith.constant 0 : i32
      %same = arith.cmpi eq, %m, %z : i32
      %c4e = arith.constant 4 : i64
      %x = func.call @t_expect(%e3, %same, %c4e) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e3 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %r2 = llvm.call @image_decode(%enc, %l, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %nb2 = llvm.mlir.addressof @n_bmpdec : !llvm.ptr
    func.call @bench(%nb2, %t1) : (!llvm.ptr, i64) -> ()
    %c5 = arith.constant 5 : i64
    %e5 = func.call @t_expect_eq(%e4, %r2, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %r2, %c0 : i64
    %e6 = scf.if %ok2 -> (i64) {
      %d = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
      %bad = func.call @over_mismatch(%px, %d, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @free(%d) : (!llvm.ptr) -> ()
      %c6 = arith.constant 6 : i64
      %x = func.call @t_expect_eq(%e5, %bad, %c0, %c6) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e5 : i64
    }
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  // Photo-like pixel i of a w-wide image: smooth gradients, 16-pixel runs
  // in a band, low-bit noise, alpha below 255 in one quarter.
  func.func private @photo(%i: i64, %w: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %y = arith.divui %i, %w : i64
    %x = arith.remui %i, %w : i64
    %band = arith.shrui %y, %c4 : i64
    %b3 = arith.remui %band, %c3 : i64
    %runs = arith.cmpi eq, %b3, %c0 : i64
    %xr = arith.shrui %x, %c4 : i64
    %xs = arith.shli %xr, %c4 : i64
    %xx = arith.select %runs, %xs, %x : i64
    %n0 = func.call @rnd(%i) : (i64) -> i32
    %n1 = arith.extui %n0 : i32 to i64
    %n2 = arith.andi %n1, %c3 : i64
    %noise = arith.select %runs, %c0, %n2 : i64
    %r0 = arith.addi %xx, %noise : i64
    %r = arith.andi %r0, %c255 : i64
    %g0 = arith.addi %y, %noise : i64
    %g = arith.andi %g0, %c255 : i64
    %b0 = arith.addi %xx, %y : i64
    %b1 = arith.shrui %b0, %c3 : i64
    %b = arith.andi %b1, %c255 : i64
    %q = arith.shrui %y, %c8 : i64
    %q1 = arith.andi %q, %c3 : i64
    %alpha = arith.cmpi eq, %q1, %c3 : i64
    %a0 = arith.subi %c255, %xr : i64
    %a1 = arith.andi %a0, %c255 : i64
    %a = arith.select %alpha, %a1, %c255 : i64
    %as = arith.shli %a, %c24 : i64
    %rs = arith.shli %r, %c16 : i64
    %gs = arith.shli %g, %c8 : i64
    %v1 = arith.ori %as, %rs : i64
    %v2 = arith.ori %v1, %gs : i64
    %v3 = arith.ori %v2, %b : i64
    %v = arith.trunci %v3 : i64 to i32
    return %v : i32
  }
  // Bench bodies over ctx = {px, w, out, cap, result}.
  func.func private @qe_run(%ctx: !llvm.ptr) {
    %px = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %p1 = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %w = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %out = llvm.load %p2 : !llvm.ptr -> !llvm.ptr
    %p3 = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %p3 : !llvm.ptr -> i64
    %r = llvm.call @qoi_encode(%px, %w, %w, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %p4 = llvm.getelementptr %ctx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r, %p4 : i64, !llvm.ptr
    return
  }
  func.func private @qd_run(%ctx: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %p2 = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %enc = llvm.load %p2 : !llvm.ptr -> !llvm.ptr
    %p4 = llvm.getelementptr %ctx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %len = llvm.load %p4 : !llvm.ptr -> i64
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = llvm.call @image_decode(%enc, %len, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %d = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_qoi_enc_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %lo = arith.constant 512 : i64
    %top = arith.constant 2048 : i64
    %ctx = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %fe = work.fn_addr @qe_run
    %fd = work.fn_addr @qd_run
    %ne = llvm.mlir.addressof @n_qoienc : !llvm.ptr
    %nd = llvm.mlir.addressof @n_qoidec : !llvm.ptr
    %fin:2 = scf.while (%w = %lo, %err = %c0) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi ule, %w, %top : i64
      scf.condition(%go) %w, %err : i64, i64
    } do {
    ^bb0(%w: i64, %e0: i64):
      %n = arith.muli %w, %w : i64
      %bytes = arith.muli %n, %c4 : i64
      %px = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %v = func.call @photo(%i, %w) : (i64, i64) -> i32
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %p : i32, !llvm.ptr
      }
      %cap0 = arith.muli %n, %c5 : i64
      %cap = arith.addi %cap0, %c64 : i64
      %o1 = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %o2 = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      llvm.store %px, %ctx : !llvm.ptr, !llvm.ptr
      %p1 = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %w, %p1 : i64, !llvm.ptr
      %p2 = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      %p3 = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %cap, %p3 : i64, !llvm.ptr
      %p4 = llvm.getelementptr %ctx[4] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %o1, %p2 : !llvm.ptr, !llvm.ptr
      %ts = func.call @t_best3_serial_ns(%fe, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %l1 = llvm.load %p4 : !llvm.ptr -> i64
      llvm.store %o2, %p2 : !llvm.ptr, !llvm.ptr
      %tp = func.call @t_best3_ns(%fe, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %l2 = llvm.load %p4 : !llvm.ptr -> i64
      func.call @t_bench_line(%ne, %n, %ts, %tp) : (!llvm.ptr, i64, i64, i64) -> ()
      %ok1 = arith.cmpi sgt, %l1, %c0 : i64
      %e1 = func.call @t_expect(%e0, %ok1, %c1) : (i64, i1, i64) -> i64
      %e2 = func.call @t_expect_eq(%e1, %l2, %l1, %c2) : (i64, i64, i64, i64) -> i64
      %m = llvm.call @memcmp(%o1, %o2, %l1) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %same = arith.cmpi eq, %m, %z : i32
      %e3 = func.call @t_expect(%e2, %same, %c3) : (i64, i1, i64) -> i64
      // Round trip through image_decode_argb.
      %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
      %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %rd = llvm.call @image_decode_argb(%o2, %l2, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %okd = arith.cmpi eq, %rd, %c0 : i64
      %e4 = scf.if %okd -> (i64) {
        %d = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
        %mm = llvm.call @memcmp(%d, %px, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %mm, %z : i32
        llvm.call @free(%d) : (!llvm.ptr) -> ()
        %x = func.call @t_expect(%e3, %eq, %c4) : (i64, i1, i64) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @t_expect(%e3, %okd, %c4) : (i64, i1, i64) -> i64
        scf.yield %x : i64
      }
      %last = arith.cmpi eq, %w, %top : i64
      %e5 = scf.if %last -> (i64) {
        // image_decode of the QOI: composite equals the scalar one.
        llvm.store %l2, %p4 : i64, !llvm.ptr
        %rc = llvm.call @image_decode(%o2, %l2, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        %okc = arith.cmpi eq, %rc, %c0 : i64
        %x = scf.if %okc -> (i64) {
          %d = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
          %bad = func.call @over_mismatch(%px, %d, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          llvm.call @free(%d) : (!llvm.ptr) -> ()
          %y = func.call @t_expect_eq(%e4, %bad, %c0, %c5) : (i64, i64, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          %y = func.call @t_expect(%e4, %okc, %c5) : (i64, i1, i64) -> i64
          scf.yield %y : i64
        }
        %ds = func.call @t_best3_serial_ns(%fd, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
        %dp = func.call @t_best3_ns(%fd, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
        func.call @t_bench_line(%nd, %n, %ds, %dp) : (!llvm.ptr, i64, i64, i64) -> ()
        scf.yield %x : i64
      } else {
        scf.yield %e4 : i64
      }
      llvm.call @free(%o1) : (!llvm.ptr) -> ()
      llvm.call @free(%o2) : (!llvm.ptr) -> ()
      llvm.call @free(%px) : (!llvm.ptr) -> ()
      %w2 = arith.muli %w, %c2 : i64
      scf.yield %w2, %e5 : i64, i64
    }
    return %fin#1 : i64
  }

  // image_key's definition, serially.
  func.func private @key_ref(%buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %mib = arith.constant 1048576 : i64
    %min = arith.constant 4194304 : i64
    %small = arith.cmpi ult, %len, %min : i64
    %r = scf.if %small -> (i64) {
      %x = llvm.call @xxh64(%buf, %len, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %pm1 = arith.subi %mib, %c1 : i64
      %l1 = arith.addi %len, %pm1 : i64
      %k0 = arith.divui %l1, %mib : i64
      %k = arith.minui %k0, %c64 : i64
      %km1 = arith.subi %k, %c1 : i64
      %l2 = arith.addi %len, %km1 : i64
      %piece = arith.divui %l2, %k : i64
      %dig = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
      scf.for %j = %c0 to %k step %c1 : i64 {
        %lo = arith.muli %j, %piece : i64
        %hi0 = arith.addi %lo, %piece : i64
        %hi = arith.minui %hi0, %len : i64
        %n = arith.subi %hi, %lo : i64
        %p = llvm.getelementptr %buf[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.call @xxh64(%p, %n, %j) : (!llvm.ptr, i64, i64) -> i64
        %dp = llvm.getelementptr %dig[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %d, %dp : i64, !llvm.ptr
      }
      %db = arith.muli %k, %c8 : i64
      %x = llvm.call @xxh64(%dig, %db, %len) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @key_run(%ctx: !llvm.ptr) {
    %b = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %p1 = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %p1 : !llvm.ptr -> i64
    %k = llvm.call @image_key(%b, %n) : (!llvm.ptr, i64) -> i64
    %s = llvm.mlir.addressof @key_sink : !llvm.ptr
    llvm.store volatile %k, %s : i64, !llvm.ptr
    return
  }
  func.func @test_view_key() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %lo = arith.constant 1048576 : i64
    %top = arith.constant 16777216 : i64
    %cap = arith.addi %top, %c5 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %cap step %c1 : i64 {
      %v = func.call @rnd(%i) : (i64) -> i32
      %b = arith.trunci %v : i32 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %ctx = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    llvm.store %buf, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %f = work.fn_addr @key_run
    %nm = llvm.mlir.addressof @n_key : !llvm.ptr
    %fin:2 = scf.while (%s = %lo, %e = %c0) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi ule, %s, %top : i64
      scf.condition(%go) %s, %e : i64, i64
    } do {
    ^bb0(%s: i64, %e0: i64):
      %n = arith.addi %s, %c5 : i64
      %got = llvm.call @image_key(%buf, %n) : (!llvm.ptr, i64) -> i64
      %want = func.call @key_ref(%buf, %n) : (!llvm.ptr, i64) -> i64
      %e1 = func.call @t_expect_eq(%e0, %got, %want, %c1) : (i64, i64, i64, i64) -> i64
      llvm.store %n, %np : i64, !llvm.ptr
      %ts = func.call @t_best3_serial_ns(%f, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %tp = func.call @t_best3_ns(%f, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%nm, %n, %ts, %tp) : (!llvm.ptr, i64, i64, i64) -> ()
      %s2 = arith.muli %s, %c2 : i64
      scf.yield %s2, %e1 : i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %fin#1 : i64
  }

  func.func @test_ppm_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %hl = arith.constant 17 : i64
    %w = arith.constant 2048 : i64
    %h = arith.constant 1024 : i64
    %op = arith.constant -16777216 : i32
    %n = arith.muli %w, %h : i64
    %sb = arith.muli %n, %c3 : i64
    %len = arith.addi %sb, %hl : i64
    %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %hdr = llvm.mlir.addressof @ppm_hdr : !llvm.ptr
    "llvm.intr.memcpy"(%buf, %hdr, %hl) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %data = llvm.getelementptr %buf[17] : (!llvm.ptr) -> !llvm.ptr, i8
    scf.for %k = %c0 to %sb step %c1 : i64 {
      %v = func.call @rnd(%k) : (i64) -> i32
      %b = arith.trunci %v : i32 to i8
      %p = llvm.getelementptr %data[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %ob = arith.muli %n, %c4 : i64
    %out = llvm.call @alloc(%ob) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = llvm.call @ppm_decode(%buf, %len, %out, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nm = llvm.mlir.addressof @n_ppm : !llvm.ptr
    func.call @bench(%nm, %t0) : (!llvm.ptr, i64) -> ()
    %e1 = func.call @t_expect_eq(%c0, %r, %n, %c1) : (i64, i64, i64, i64) -> i64
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %k = arith.muli %i, %c3 : i64
      %pr = llvm.getelementptr %data[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pg = llvm.getelementptr %pr[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %pr[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %r8 = llvm.load %pr : !llvm.ptr -> i8
      %g8 = llvm.load %pg : !llvm.ptr -> i8
      %b8 = llvm.load %pb : !llvm.ptr -> i8
      %r32 = arith.extui %r8 : i8 to i32
      %g32 = arith.extui %g8 : i8 to i32
      %b32 = arith.extui %b8 : i8 to i32
      %s16 = arith.constant 16 : i32
      %s8 = arith.constant 8 : i32
      %rs = arith.shli %r32, %s16 : i32
      %gs = arith.shli %g32, %s8 : i32
      %x1 = arith.ori %op, %rs : i32
      %x2 = arith.ori %x1, %gs : i32
      %want = arith.ori %x2, %b32 : i32
      %op_ = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %got = llvm.load %op_ : !llvm.ptr -> i32
      %ne = arith.cmpi ne, %got, %want : i32
      %d = arith.extui %ne : i1 to i64
      %e2 = arith.addi %e, %d : i64
      scf.yield %e2 : i64
    }
    %c2 = arith.constant 2 : i64
    %e3 = func.call @t_expect_eq(%e1, %bad, %c0, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_tga_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c18 = arith.constant 18 : i64
    %w = arith.constant 2048 : i64
    %h = arith.constant 1024 : i64
    %op = arith.constant -16777216 : i32
    %n = arith.muli %w, %h : i64
    %sb = arith.muli %n, %c3 : i64
    %len = arith.addi %sb, %c18 : i64
    %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    // Header: no ID, no map, type 2, 2048 x 1024 (0x0800, 0x0400), 24 bpp,
    // descriptor 0 (bottom-up, left-to-right).
    %z8 = arith.constant 0 : i8
    scf.for %k = %c0 to %c18 step %c1 : i64 {
      %p = llvm.getelementptr %buf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %z8, %p : i8, !llvm.ptr
    }
    %t2 = arith.constant 2 : i8
    %w8 = arith.constant 8 : i8
    %h4 = arith.constant 4 : i8
    %d24 = arith.constant 24 : i8
    %p2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %p13 = llvm.getelementptr %buf[13] : (!llvm.ptr) -> !llvm.ptr, i8
    %p15 = llvm.getelementptr %buf[15] : (!llvm.ptr) -> !llvm.ptr, i8
    %p16 = llvm.getelementptr %buf[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %t2, %p2 : i8, !llvm.ptr
    llvm.store %w8, %p13 : i8, !llvm.ptr
    llvm.store %h4, %p15 : i8, !llvm.ptr
    llvm.store %d24, %p16 : i8, !llvm.ptr
    %data = llvm.getelementptr %buf[18] : (!llvm.ptr) -> !llvm.ptr, i8
    scf.for %k = %c0 to %sb step %c1 : i64 {
      %v = func.call @rnd(%k) : (i64) -> i32
      %b = arith.trunci %v : i32 to i8
      %p = llvm.getelementptr %data[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %ob = arith.muli %n, %c4 : i64
    %out = llvm.call @alloc(%ob) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = llvm.call @tga_decode(%buf, %len, %out, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nm = llvm.mlir.addressof @n_tga : !llvm.ptr
    func.call @bench(%nm, %t0) : (!llvm.ptr, i64) -> ()
    %e1 = func.call @t_expect_eq(%c0, %r, %n, %c1) : (i64, i64, i64, i64) -> i64
    %hm1 = arith.subi %h, %c1 : i64
    // Stored pixel j = y w + x (B, G, R) lands on row h - 1 - y.
    %bad = scf.for %j = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %k = arith.muli %j, %c3 : i64
      %pb = llvm.getelementptr %data[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pg = llvm.getelementptr %pb[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %pr = llvm.getelementptr %pb[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %b8 = llvm.load %pb : !llvm.ptr -> i8
      %g8 = llvm.load %pg : !llvm.ptr -> i8
      %r8 = llvm.load %pr : !llvm.ptr -> i8
      %r32 = arith.extui %r8 : i8 to i32
      %g32 = arith.extui %g8 : i8 to i32
      %b32 = arith.extui %b8 : i8 to i32
      %s16 = arith.constant 16 : i32
      %s8 = arith.constant 8 : i32
      %rs = arith.shli %r32, %s16 : i32
      %gs = arith.shli %g32, %s8 : i32
      %x1 = arith.ori %op, %rs : i32
      %x2 = arith.ori %x1, %gs : i32
      %want = arith.ori %x2, %b32 : i32
      %y = arith.divui %j, %w : i64
      %x = arith.remui %j, %w : i64
      %oy = arith.subi %hm1, %y : i64
      %oyw = arith.muli %oy, %w : i64
      %oi = arith.addi %oyw, %x : i64
      %opp = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %got = llvm.load %opp : !llvm.ptr -> i32
      %ne = arith.cmpi ne, %got, %want : i32
      %d = arith.extui %ne : i1 to i64
      %e2 = arith.addi %e, %d : i64
      scf.yield %e2 : i64
    }
    %e3 = func.call @t_expect_eq(%e1, %bad, %c0, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  // Hooks: count final rows into *ctx; the second also asks to stop.
  func.func private @count_rows(%ctx: !llvm.ptr, %y0: i64, %y1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = arith.subi %y1, %y0 : i64
    %o = llvm.atomicrmw add %ctx, %n acq_rel : !llvm.ptr, i64
    return %c0 : i64
  }

  func.func private @stop_rows(%ctx: !llvm.ptr, %y0: i64, %y1: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %n = arith.subi %y1, %y0 : i64
    %o = llvm.atomicrmw add %ctx, %n acq_rel : !llvm.ptr, i64
    return %c1 : i64
  }

  func.func @test_scale_hook() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %sw = arith.constant 4096 : i64
    %sh = arith.constant 3072 : i64
    %dw = arith.constant 1280 : i64
    %dh = arith.constant 960 : i64
    %ecanceled = arith.constant -125 : i64
    %ns = arith.muli %sw, %sh : i64
    %sb = arith.muli %ns, %c4 : i64
    %src = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %v = func.call @rnd(%i) : (i64) -> i32
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %v, %p : i32, !llvm.ptr
    }
    %nd = arith.muli %dw, %dh : i64
    %db = arith.muli %nd, %c4 : i64
    %stride = arith.muli %dw, %c4 : i64
    %want = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
    %got = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
    %r0 = llvm.call @scale_area(%src, %sw, %sh, %want, %stride, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %r0, %nd, %c1) : (i64, i64, i64, i64) -> i64
    %cnt = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %cnt : i64, !llvm.ptr
    %hook = work.fn_addr @count_rows
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r1 = llvm.call @scale_area_hook(%src, %sw, %sh, %got, %stride, %dw, %dh, %hook, %cnt) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %nm = llvm.mlir.addressof @n_scale : !llvm.ptr
    func.call @bench(%nm, %t0) : (!llvm.ptr, i64) -> ()
    %c2 = arith.constant 2 : i64
    %e2 = func.call @t_expect_eq(%e1, %r1, %nd, %c2) : (i64, i64, i64, i64) -> i64
    %m = llvm.call @memcmp(%got, %want, %db) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %same = arith.cmpi eq, %m, %z : i32
    %c3 = arith.constant 3 : i64
    %e3 = func.call @t_expect(%e2, %same, %c3) : (i64, i1, i64) -> i64
    %rows = llvm.load %cnt : !llvm.ptr -> i64
    %e4 = func.call @t_expect_eq(%e3, %rows, %dh, %c4) : (i64, i64, i64, i64) -> i64
    // Stop: every hook call answers 1, so no band runs.
    llvm.store %c0, %cnt : i64, !llvm.ptr
    %stop = work.fn_addr @stop_rows
    %r2 = llvm.call @scale_area_hook(%src, %sw, %sh, %got, %stride, %dw, %dh, %stop, %cnt) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %e5 = func.call @t_expect_eq(%e4, %r2, %ecanceled, %c5) : (i64, i64, i64, i64) -> i64
    %rows2 = llvm.load %cnt : !llvm.ptr -> i64
    %c6 = arith.constant 6 : i64
    %e6 = func.call @t_expect_eq(%e5, %rows2, %c0, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%got) : (!llvm.ptr) -> ()
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  llvm.func @png_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @png_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @n_png("png_decode 2048x2048 rgba \00")

  // A 2048 x 2048 image with alpha (gradients plus pseudo-random low
  // bits) through png_encode (level 1) and png_decode (its 64 mARK
  // segments decoded in parallel): the decoded words equal the
  // source (1 encode, 2 decode count, 3 pixels).
  func.func @test_png_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %w = arith.constant 2048 : i64
    %n = arith.muli %w, %w : i64
    %pb = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v32 = func.call @rnd(%i) : (i64) -> i32
      %v = arith.extui %v32 : i32 to i64
      %lo = arith.andi %v, %c3 : i64
      %y = arith.divui %i, %w : i64
      %x = arith.remui %i, %w : i64
      %r0 = arith.shrui %x, %c3 : i64
      %g0 = arith.shrui %y, %c3 : i64
      %r = arith.addi %r0, %lo : i64
      %g = arith.addi %g0, %lo : i64
      %b0 = arith.addi %x, %y : i64
      %b = arith.shrui %b0, %c4 : i64
      %a0 = arith.shrui %v, %c24 : i64
      %lo0 = arith.cmpi ne, %lo, %c0 : i64
      %am = arith.select %lo0, %c255, %a0 : i64
      %ra = arith.andi %r, %c255 : i64
      %ga = arith.andi %g, %c255 : i64
      %ba = arith.andi %b, %c255 : i64
      %as = arith.shli %am, %c24 : i64
      %rs = arith.shli %ra, %c16 : i64
      %gs = arith.shli %ga, %c8 : i64
      %w1 = arith.ori %as, %rs : i64
      %w2 = arith.ori %w1, %gs : i64
      %w3 = arith.ori %w2, %ba : i64
      %wv = arith.trunci %w3 : i64 to i32
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %wv, %p : i32, !llvm.ptr
    }
    %cap0 = arith.muli %pb, %c2 : i64
    %enc = llvm.call @alloc(%cap0) : (i64) -> !llvm.ptr
    %l = llvm.call @png_encode(%px, %w, %w, %c1, %enc, %cap0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %eok = arith.cmpi sgt, %l, %c0 : i64
    %e1 = func.call @t_expect(%c0, %eok, %c1) : (i64, i1, i64) -> i64
    %out = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r1 = llvm.call @png_decode(%enc, %l, %out, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nm = llvm.mlir.addressof @n_png : !llvm.ptr
    func.call @bench(%nm, %t0) : (!llvm.ptr, i64) -> ()
    %e2 = func.call @t_expect_eq(%e1, %r1, %n, %c2) : (i64, i64, i64, i64) -> i64
    %m = llvm.call @memcmp(%out, %px, %pb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %same = arith.cmpi eq, %m, %z : i32
    %e3 = func.call @t_expect(%e2, %same, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %e3 : i64
  }
}
