// media/view: image_probe, image_size and image_decode across formats, and
// the splash case's on-screen check of the committed view fixture.
//   test_view_decode    format detection by magic (TGA by header), sizes,
//                       decoded words (a QOI pixel with alpha 128 composited
//                       over black), the JPEG fixture's FNV-1a 64 equal to
//                       jpeg_test's (opaque pixels are unchanged), and
//                       EINVAL for an unknown buffer.
//   test_view_fixture   (splash, gpu-gl and gpu-venus cases) presents
//                       tools/fixtures/test.jpg (@jpeg_fixture_test,
//                       media/codec/jpeg_test.mlir) with image_view: on
//                       the CPU renderer decoded straight to the display
//                       fit by jpeg_decode_scaled, so the digest checked
//                       against the expected frame covers the fused
//                       colour conversion + scaling; on the GPU renderer
//                       (gpu-gl, gpu-venus) as Y'CbCr planes the GPU converts and
//                       scales (the screen presenter, render/screen.mlir);
//                       0.5 s later, when "screen: presented WxH sha256
//                       <hex>" was printed, it prints "view: fixture held" (the
//                       screendump helper's start marker) and holds the
//                       frame for 3 s.
//   test_media_commands the shell's view, media and play commands in a
//                       shell session (t_sh_run): missing or bad arguments
//                       give the usage status 2; an object id without a mounted
//                       store (the test image has none) fails with
//                       status 1 from sh_obj_load before any decoding.
// Each test returns 0 or the number of the first failed check.
module {
  llvm.mlir.global external constant @jpeg_fixture_test() : !llvm.array<1449 x i8>
  llvm.mlir.global internal constant @v_ppm("P6\0A2 1\0A255\0A\FF\00\00\00\00\FF")
  llvm.mlir.global internal constant @v_ppm_want(dense<[-65536, -16776961]> : tensor<2xi32>) : !llvm.array<2 x i32>
  // 2x1 QOI: RGBA (200, 100, 50, 128), then opaque black.
  llvm.mlir.global internal constant @v_qoi("qoif\00\00\00\02\00\00\00\01\04\00\FF\C8d2\80\FF\00\00\00\FF\00\00\00\00\00\00\00\01")
  llvm.mlir.global internal constant @v_qoi_want(dense<[-10210791, -16777216]> : tensor<2xi32>) : !llvm.array<2 x i32>
  llvm.mlir.global internal constant @v_qoi_huge("qoif\80\00\00\00\80\00\00\00\04\00\00\00\00\00\00\00\00\01")
  llvm.mlir.global internal constant @v_qoi_limit("qoif\00\00N \00\00N \04\00")
  llvm.mlir.global internal constant @v_qoi_above("qoif\00\00N \00\00N!\04\00")
  // 2x1 24-bit TGA: red, blue.
  llvm.mlir.global internal constant @v_tga("\00\00\02\00\00\00\00\00\00\00\00\00\02\00\01\00\18 \00\00\FF\FF\00\00")
  llvm.mlir.global internal constant @v_junk("not an image at all\00")
  llvm.mlir.global internal constant @m_held("view: fixture held\0A\00")
  // Command lines and their statuses.
  llvm.mlir.global internal constant @l_view0("view\00")
  llvm.mlir.global internal constant @l_media0("media 1 2\00")
  llvm.mlir.global internal constant @l_play0("play\00")
  llvm.mlir.global internal constant @l_playhp("play --hp 0 0x1\00")
  llvm.mlir.global internal constant @l_playopt("play --gain 3 0x1\00")
  llvm.mlir.global internal constant @l_view1("view 0x1\00")
  llvm.mlir.global internal constant @l_media1("media 0x1\00")
  llvm.mlir.global internal constant @l_play1("play --lp 4000 0x1\00")

  llvm.func @image_probe(!llvm.ptr, i64) -> i64
  llvm.func @image_size(i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @image_decode(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @image_view(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  func.func private @t_sh_run(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // Decodes buf and checks {format, w, h} and the first n words against
  // want (want null: skip); codes k .. k + 2.
  func.func private @dec(%acc: i64, %buf: !llvm.ptr, %len: i64, %fmt: i64, %w: i64, %h: i64,
                         %want: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %info = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = llvm.call @image_decode(%buf, %len, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%acc, %r, %c0, %k) : (i64, i64, i64, i64) -> i64
    %f = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %iw = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %ih = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %k1 = arith.addi %k, %c1 : i64
    %a1 = func.call @t_expect_eq(%a0, %f, %fmt, %k1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %iw, %w, %k1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %ih, %h, %k1) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %haswant = llvm.icmp "ne" %want, %null : !llvm.ptr
    %cmp = arith.andi %ok, %haswant : i1
    %a4 = scf.if %cmp -> (i64) {
      %px = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
      %n = arith.muli %w, %h : i64
      %bytes = arith.muli %n, %c4 : i64
      %same = func.call @t_memeq(%px, %want, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %k2 = arith.addi %k, %c2 : i64
      %x = func.call @t_expect(%a3, %same, %k2) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %a3 : i64
    }
    scf.if %ok {
      %px = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%px) : (!llvm.ptr) -> ()
    }
    return %a4 : i64
  }

  func.func @test_view_decode() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ppm = llvm.mlir.addressof @v_ppm : !llvm.ptr
    %ppmw = llvm.mlir.addressof @v_ppm_want : !llvm.ptr
    %ppml = arith.constant 17 : i64
    %a1 = func.call @dec(%c0, %ppm, %ppml, %c7, %c2, %c1, %ppmw, %c1) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %qoi = llvm.mlir.addressof @v_qoi : !llvm.ptr
    %qoiw = llvm.mlir.addressof @v_qoi_want : !llvm.ptr
    %qoil = arith.constant 32 : i64
    %c10 = arith.constant 10 : i64
    %a2 = func.call @dec(%a1, %qoi, %qoil, %c5, %c2, %c1, %qoiw, %c10) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    // TGA has no magic: probed by its header, decoded like the PPM.
    %tga = llvm.mlir.addressof @v_tga : !llvm.ptr
    %tgal = arith.constant 24 : i64
    %c20 = arith.constant 20 : i64
    %a3 = func.call @dec(%a2, %tga, %tgal, %c8, %c2, %c1, %ppmw, %c20) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    // The JPEG fixture: 64x48, same pixels as jpeg_decode's.
    %jpg = llvm.mlir.addressof @jpeg_fixture_test : !llvm.ptr
    %jpgl = arith.constant 1449 : i64
    %c64 = arith.constant 64 : i64
    %c48 = arith.constant 48 : i64
    %c30 = arith.constant 30 : i64
    %a4 = func.call @dec(%a3, %jpg, %jpgl, %c3, %c64, %c48, %null, %c30) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %info = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rj = llvm.call @image_decode(%jpg, %jpgl, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %jok = arith.cmpi eq, %rj, %c0 : i64
    %c40 = arith.constant 40 : i64
    %a5 = scf.if %jok -> (i64) {
      %px = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
      %bytes = arith.constant 12288 : i64
      %h = llvm.call @fnv1a64(%px, %bytes) : (!llvm.ptr, i64) -> i64
      llvm.call @free(%px) : (!llvm.ptr) -> ()
      %want = arith.constant -371324170780196574 : i64
      %x = func.call @t_expect_eq(%a4, %h, %want, %c40) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @t_expect_eq(%a4, %rj, %c0, %c40) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    // image_size of the JPEG; an unknown buffer probes as 0 and decodes to
    // -EINVAL.
    %sz = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %rs = llvm.call @image_size(%c3, %jpg, %jpgl, %sz) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %sw = func.call @ld(%sz, %c0) : (!llvm.ptr, i64) -> i64
    %c41 = arith.constant 41 : i64
    %a6 = func.call @t_expect_eq(%a5, %rs, %c0, %c41) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %sw, %c64, %c41) : (i64, i64, i64, i64) -> i64
    %junk = llvm.mlir.addressof @v_junk : !llvm.ptr
    %jl = arith.constant 19 : i64
    %pf = llvm.call @image_probe(%junk, %jl) : (!llvm.ptr, i64) -> i64
    %c42 = arith.constant 42 : i64
    %a8 = func.call @t_expect_eq(%a7, %pf, %c0, %c42) : (i64, i64, i64, i64) -> i64
    %rd = llvm.call @image_decode(%junk, %jl, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %einval = arith.constant -22 : i64
    %c43 = arith.constant 43 : i64
    %a9 = func.call @t_expect_eq(%a8, %rd, %einval, %c43) : (i64, i64, i64, i64) -> i64
    %huge = llvm.mlir.addressof @v_qoi_huge : !llvm.ptr
    %hl = arith.constant 22 : i64
    %rh = llvm.call @image_size(%c5, %huge, %hl, %sz) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %c44 = arith.constant 44 : i64
    %a10 = func.call @t_expect_eq(%a9, %rh, %einval, %c44) : (i64, i64, i64, i64) -> i64
    %rhd = llvm.call @image_decode(%huge, %hl, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %c45 = arith.constant 45 : i64
    %a11 = func.call @t_expect_eq(%a10, %rhd, %einval, %c45) : (i64, i64, i64, i64) -> i64
    %c14 = arith.constant 14 : i64
    %c46 = arith.constant 46 : i64
    %c47 = arith.constant 47 : i64
    %limit = llvm.mlir.addressof @v_qoi_limit : !llvm.ptr
    %above = llvm.mlir.addressof @v_qoi_above : !llvm.ptr
    %edge = llvm.call @image_size(%c5, %limit, %c14, %sz) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %over = llvm.call @image_size(%c5, %above, %c14, %sz) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a12 = func.call @t_expect_eq(%a11, %edge, %c0, %c46) : (i64, i64, i64, i64) -> i64
    %a13 = func.call @t_expect_eq(%a12, %over, %einval, %c47) : (i64, i64, i64, i64) -> i64
    return %a13 : i64
  }

  func.func @test_view_fixture() -> i64 attributes {test.cases = "splash,gpu-gl,gpu-venus"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %jpg = llvm.mlir.addressof @jpeg_fixture_test : !llvm.ptr
    %jpgl = arith.constant 1449 : i64
    %c6 = arith.constant 6 : i64
    %info = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %rs = llvm.call @image_view(%jpg, %jpgl, %c0, %info, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sok, ^hold, ^ret(%c1 : i64)
  ^hold:
    %settle = arith.constant 500000000 : i64
    %s1 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %m = llvm.mlir.addressof @m_held : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %hold = arith.constant 3000000000 : i64
    %s2 = llvm.call @sleep_ns(%hold) : (i64) -> i1
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func private @run(%acc: i64, %line: !llvm.ptr, %want: i64, %k: i64) -> i64 {
    %st = func.call @t_sh_run(%line) : (!llvm.ptr) -> i64
    %r = func.call @t_expect_eq(%acc, %st, %want, %k) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_media_commands() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %v0 = llvm.mlir.addressof @l_view0 : !llvm.ptr
    %a1 = func.call @run(%c0, %v0, %c2, %c1) : (i64, !llvm.ptr, i64, i64) -> i64
    %m0 = llvm.mlir.addressof @l_media0 : !llvm.ptr
    %a2 = func.call @run(%a1, %m0, %c2, %c2) : (i64, !llvm.ptr, i64, i64) -> i64
    %p0 = llvm.mlir.addressof @l_play0 : !llvm.ptr
    %a3 = func.call @run(%a2, %p0, %c2, %c3) : (i64, !llvm.ptr, i64, i64) -> i64
    %ph = llvm.mlir.addressof @l_playhp : !llvm.ptr
    %a4 = func.call @run(%a3, %ph, %c2, %c4) : (i64, !llvm.ptr, i64, i64) -> i64
    %po = llvm.mlir.addressof @l_playopt : !llvm.ptr
    %a5 = func.call @run(%a4, %po, %c2, %c5) : (i64, !llvm.ptr, i64, i64) -> i64
    %v1 = llvm.mlir.addressof @l_view1 : !llvm.ptr
    %a6 = func.call @run(%a5, %v1, %c1, %c6) : (i64, !llvm.ptr, i64, i64) -> i64
    %m1 = llvm.mlir.addressof @l_media1 : !llvm.ptr
    %a7 = func.call @run(%a6, %m1, %c1, %c7) : (i64, !llvm.ptr, i64, i64) -> i64
    %p1 = llvm.mlir.addressof @l_play1 : !llvm.ptr
    %a8 = func.call @run(%a7, %p1, %c1, %c8) : (i64, !llvm.ptr, i64, i64) -> i64
    return %a8 : i64
  }
}
