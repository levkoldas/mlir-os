// BMP encoder (media/codec/bmpenc.mlir) through the guest decoder
// (bmp_decode, media/codec/bmp.mlir, RGBA bytes out): t_img_synth kinds 0..5
// at 97x61, 3x5 and 1x1 must decode to exactly the source pixels (alpha
// included); images with alpha must be 32-bit BITMAPV4HEADER files
// (biBitCount 32), opaque ones 24-bit.  test_bmp_encode_errors: width 0 ->
// -EINVAL, every cap below the file size -> -ENOSPC.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @bmp_encode(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @bmp_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_img_synth(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  // 1 when every source word 0xAARRGGBB equals the decoded R, G, B, A bytes.
  func.func private @same(%px: !llvm.ptr, %rgba: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v32 = llvm.load %p : !llvm.ptr -> i32
      %v = arith.extui %v32 : i32 to i64
      %o = arith.muli %i, %c4 : i64
      %o1 = arith.addi %o, %c1 : i64
      %o2 = arith.addi %o, %c2 : i64
      %o3 = arith.addi %o, %c3 : i64
      %r = func.call @ld8(%rgba, %o) : (!llvm.ptr, i64) -> i64
      %g = func.call @ld8(%rgba, %o1) : (!llvm.ptr, i64) -> i64
      %bl = func.call @ld8(%rgba, %o2) : (!llvm.ptr, i64) -> i64
      %a = func.call @ld8(%rgba, %o3) : (!llvm.ptr, i64) -> i64
      %as = arith.shli %a, %c24 : i64
      %rs = arith.shli %r, %c16 : i64
      %gs = arith.shli %g, %c8 : i64
      %w0 = arith.ori %as, %rs : i64
      %w1 = arith.ori %w0, %gs : i64
      %w = arith.ori %w1, %bl : i64
      %ne = arith.cmpi ne, %w, %v : i64
      %nz = arith.extui %ne : i1 to i64
      %b1 = arith.ori %b, %nz : i64
      scf.yield %b1 : i64
    }
    %ok = arith.cmpi eq, %bad, %c0 : i64
    return %ok : i1
  }
  // Round trip of kind at w x h; 0 when exact and the header byte at
  // 28 is the expected one for the kind's alpha (alpha_hdr / opaque_hdr),
  // else 1.
  func.func private @roundtrip(%w: i64, %h: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c4096 = arith.constant 4096 : i64
    %hoff = arith.constant 28 : i64
    %ahdr = arith.constant 32 : i64
    %ohdr = arith.constant 24 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %cap0 = arith.muli %nb, %c3 : i64
    %cap = arith.addi %cap0, %c4096 : i64
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %w, %h, %kind) : (!llvm.ptr, i64, i64, i64) -> ()
    %len = llvm.call @bmp_encode(%px, %w, %h, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %len, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %d = llvm.call @bmp_decode(%out, %len, %dec, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %dn = arith.cmpi eq, %d, %n : i64
      %eq = func.call @same(%px, %dec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      // Kinds 1, 3 and 5 carry alpha (pixel (0, 0) has alpha 0).
      %k1 = arith.cmpi eq, %kind, %c1 : i64
      %k3 = arith.cmpi eq, %kind, %c3 : i64
      %k5 = arith.cmpi eq, %kind, %c5 : i64
      %k13 = arith.ori %k1, %k3 : i1
      %alpha = arith.ori %k13, %k5 : i1
      %want = arith.select %alpha, %ahdr, %ohdr : i64
      %hb = func.call @ld8(%out, %hoff) : (!llvm.ptr, i64) -> i64
      %hok = arith.cmpi eq, %hb, %want : i64
      %a = arith.andi %dn, %eq : i1
      %all = arith.andi %a, %hok : i1
      %v = arith.select %all, %c0, %c1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_bmp_encode_roundtrip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c61 = arith.constant 61 : i64
    %c97 = arith.constant 97 : i64
    %acc = scf.for %k = %c0 to %c6 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %base = arith.muli %k, %c10 : i64
      %r1 = func.call @roundtrip(%c97, %c61, %k) : (i64, i64, i64) -> i64
      %e1 = arith.cmpi eq, %r1, %c0 : i64
      %code1 = arith.addi %base, %c1 : i64
      %a1 = func.call @t_expect(%a, %e1, %code1) : (i64, i1, i64) -> i64
      %r2 = func.call @roundtrip(%c3, %c5, %k) : (i64, i64, i64) -> i64
      %e2 = arith.cmpi eq, %r2, %c0 : i64
      %code2 = arith.addi %base, %c2 : i64
      %a2 = func.call @t_expect(%a1, %e2, %code2) : (i64, i1, i64) -> i64
      %r3 = func.call @roundtrip(%c1, %c1, %k) : (i64, i64, i64) -> i64
      %e3 = arith.cmpi eq, %r3, %c0 : i64
      %code3 = arith.addi %base, %c3 : i64
      %a3 = func.call @t_expect(%a2, %e3, %code3) : (i64, i1, i64) -> i64
      scf.yield %a3 : i64
    }
    return %acc : i64
  }

  func.func @test_bmp_encode_errors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c13 = arith.constant 13 : i64
    %c9 = arith.constant 9 : i64
    %cap = arith.constant 65536 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %px = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %c13, %c9, %c1) : (!llvm.ptr, i64, i64, i64) -> ()
    %r1 = llvm.call @bmp_encode(%px, %c0, %c9, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e1 = arith.cmpi eq, %r1, %einval : i64
    %a1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    %full = llvm.call @bmp_encode(%px, %c13, %c9, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %fok = arith.cmpi sgt, %full, %c0 : i64
    %a2 = func.call @t_expect(%a1, %fok, %c2) : (i64, i1, i64) -> i64
    %a3 = scf.for %k = %c0 to %full step %c1 iter_args(%a = %a2) -> (i64) : i64 {
      %r = llvm.call @bmp_encode(%px, %c13, %c9, %out, %k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %r, %enospc : i64
      %an = func.call @t_expect(%a, %ok, %c3) : (i64, i1, i64) -> i64
      scf.yield %an : i64
    }
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a3 : i64
  }
}
