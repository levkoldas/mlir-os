// The resize job (media/resize.mlir) and the segmented PNG writer pieces
// it shares with png_encode (codec/pngenc.mlir).
//
// test_resize_png: a 1000x700 pattern resized to 640x448 (3 tiles: the
// PNG's mARK segments, on tile tasks) and a 100x70 one resized to 64x45
// (one tile, inline) both decode (image_decode_argb) to exactly
// scale_area's pixels, are byte for byte png_encode's file of those
// pixels at level 6, and report 3 tiles and 1 tile.  Without a display no
// preview is presented.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @resize_png(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scale_area(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @image_decode_argb(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @png_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64

  // An opaque sw x sh pattern.
  func.func private @pattern(%sw: i64, %sh: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %opaque = arith.constant 4278190080 : i64
    %n = arith.muli %sw, %sh : i64
    %b = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    scf.for %y = %c0 to %sh step %c1 : i64 {
      scf.for %x = %c0 to %sw step %c1 : i64 {
        %r0 = arith.muli %x, %c3 : i64
        %g0 = arith.muli %y, %c7 : i64
        %b0 = arith.addi %x, %y : i64
        %rr = arith.andi %r0, %c255 : i64
        %gg = arith.andi %g0, %c255 : i64
        %bb = arith.andi %b0, %c255 : i64
        %rs = arith.shli %rr, %c16 : i64
        %gs = arith.shli %gg, %c8 : i64
        %v0 = arith.ori %rs, %gs : i64
        %v1 = arith.ori %v0, %bb : i64
        %v = arith.ori %v1, %opaque : i64
        %v32 = arith.trunci %v : i64 to i32
        %yw = arith.muli %y, %sw : i64
        %i = arith.addi %yw, %x : i64
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v32, %p : i32, !llvm.ptr
      }
    }
    return %px : !llvm.ptr
  }

  // resize_png of a pattern decodes to scale_area's pixels and equals
  // png_encode's file of them; (ok, tiles).
  func.func private @check(%sw: i64, %sh: i64, %dw: i64, %dh: i64) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %src = func.call @pattern(%sw, %sh) : (i64, i64) -> !llvm.ptr
    %out = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @resize_png(%src, %sw, %sh, %dw, %dh, %z, %z, %out) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %t1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %tiles = llvm.load %t1 : !llvm.ptr -> i64
    %t4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %pv = llvm.load %t4 : !llvm.ptr -> i64
    %made = arith.cmpi sgt, %n, %c0 : i64
    %ok = scf.if %made -> (i1) {
      %png = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %info = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %rd = llvm.call @image_decode_argb(%png, %n, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %dok = arith.cmpi eq, %rd, %c0 : i64
      %same = scf.if %dok -> (i1) {
        %px = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
        %np = arith.muli %dw, %dh : i64
        %bytes = arith.muli %np, %c4 : i64
        %ref = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %rstride = arith.muli %dw, %c4 : i64
        %r = llvm.call @scale_area(%src, %sw, %sh, %ref, %rstride, %dw, %dh) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
        %cmp = llvm.call @memcmp(%px, %ref, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z32 = arith.constant 0 : i32
        %eq = arith.cmpi eq, %cmp, %z32 : i32
        // png_encode of the same pixels writes the same file.
        %slack = arith.constant 4096 : i64
        %cap = arith.addi %n, %slack : i64
        %enc = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
        %level = arith.constant 6 : i64
        %en = llvm.call @png_encode(%ref, %dw, %dh, %level, %enc, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        %esz = arith.cmpi eq, %en, %n : i64
        %eeq = scf.if %esz -> (i1) {
          %ec = llvm.call @memcmp(%enc, %png, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %e = arith.cmpi eq, %ec, %z32 : i32
          scf.yield %e : i1
        } else {
          scf.yield %false : i1
        }
        %both = arith.andi %eq, %eeq : i1
        llvm.call @free(%enc) : (!llvm.ptr) -> ()
        llvm.call @free(%ref) : (!llvm.ptr) -> ()
        llvm.call @free(%px) : (!llvm.ptr) -> ()
        scf.yield %both : i1
      } else {
        scf.yield %false : i1
      }
      llvm.call @free(%png) : (!llvm.ptr) -> ()
      scf.yield %same : i1
    } else {
      scf.yield %false : i1
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    %nopv = arith.cmpi eq, %pv, %c0 : i64
    %all = arith.andi %ok, %nopv : i1
    return %all, %tiles : i1, i64
  }

  func.func @test_resize_png() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %sw = arith.constant 1000 : i64
    %sh = arith.constant 700 : i64
    %dw = arith.constant 640 : i64
    %dh = arith.constant 448 : i64
    %big:2 = func.call @check(%sw, %sh, %dw, %dh) : (i64, i64, i64, i64) -> (i1, i64)
    %a0 = func.call @t_expect(%c0, %big#0, %c1) : (i64, i1, i64) -> i64
    %t3 = arith.cmpi eq, %big#1, %c3 : i64
    %a1 = func.call @t_expect(%a0, %t3, %c2) : (i64, i1, i64) -> i64
    %ssw = arith.constant 100 : i64
    %ssh = arith.constant 70 : i64
    %sdw = arith.constant 64 : i64
    %sdh = arith.constant 45 : i64
    %small:2 = func.call @check(%ssw, %ssh, %sdw, %sdh) : (i64, i64, i64, i64) -> (i1, i64)
    %t1 = arith.cmpi eq, %small#1, %c1 : i64
    %s = arith.andi %small#0, %t1 : i1
    %a2 = func.call @t_expect(%a1, %s, %c3) : (i64, i1, i64) -> i64
    return %a2 : i64
  }
}
