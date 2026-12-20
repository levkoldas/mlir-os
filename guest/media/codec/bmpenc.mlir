// Windows BMP encoder (Microsoft "Bitmap Storage": BITMAPFILEHEADER,
// BITMAPINFOHEADER, BITMAPV4HEADER).
//
//   bmp_encode(px, w, h, out, cap) -> file bytes | -EINVAL | -ENOSPC
//     px: w * h i32 words 0xAARRGGBB; w, h 1..32768 (what bmp_decode,
//     bmp.mlir, accepts).
//
// Opaque images (every alpha 255): 24 bits per pixel, BI_RGB, a 40-byte
// BITMAPINFOHEADER, pixel data at offset 54.  Images with alpha: 32 bits per
// pixel in a 108-byte BITMAPV4HEADER with BI_BITFIELDS and the BGRA masks
// (red 0x00FF0000, green 0x0000FF00, blue 0x000000FF, alpha 0xFF000000) and
// colour space LCS_sRGB, pixel data at offset 122 (the layout of Pillow's
// and GDI's RGBA bitmaps).  Rows are stored bottom-up as B, G, R (, A)
// padded to a multiple of 4 bytes; resolution 2835 pixels per metre
// (72 dpi).  O(w * h) time, O(1) space.  The alpha scan is a
// work.parallel_reduce (ori) over the pixels and the rows are written by
// one work.parallel_for (each stored row is its own byte range): O(w h)
// work, O(w h / P + w) span.
// Measured (test_view_over_black, bmp_encode 2048x2048 with alpha, CPUS=1
// vs 4) (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR, mean of 2 boots): 31.1 / 13.5 ms (2.3x).
module {
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }
  // Little-endian n-byte v at out[at].
  func.func private @le(%out: !llvm.ptr, %at: i64, %v: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %s = arith.muli %k, %c8 : i64
      %b = arith.shrui %v, %s : i64
      %i = arith.addi %at, %k : i64
      func.call @st8(%out, %i, %b) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func @bmp_encode(%px: !llvm.ptr, %w: i64, %h: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c22 = arith.constant 22 : i64
    %c24 = arith.constant 24 : i64
    %c26 = arith.constant 26 : i64
    %c28 = arith.constant 28 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c38 = arith.constant 38 : i64
    %c40 = arith.constant 40 : i64
    %c42 = arith.constant 42 : i64
    %c46 = arith.constant 46 : i64
    %c50 = arith.constant 50 : i64
    %c54 = arith.constant 54 : i64
    %c58 = arith.constant 58 : i64
    %c62 = arith.constant 62 : i64
    %c66 = arith.constant 66 : i64
    %c70 = arith.constant 70 : i64
    %c108 = arith.constant 108 : i64
    %c122 = arith.constant 122 : i64
    %c255 = arith.constant 255 : i64
    %c2835 = arith.constant 2835 : i64
    %c32768 = arith.constant 32768 : i64
    %bm = arith.constant 19778 : i64
    %rmask = arith.constant 16711680 : i64
    %gmask = arith.constant 65280 : i64
    %amask = arith.constant 4278190080 : i64
    %srgb = arith.constant 1934772034 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %z8 = arith.constant 0 : i8
    %w0 = arith.cmpi eq, %w, %c0 : i64
    %h0 = arith.cmpi eq, %h, %c0 : i64
    %wb = arith.cmpi ugt, %w, %c32768 : i64
    %hb = arith.cmpi ugt, %h, %c32768 : i64
    %b0 = arith.ori %w0, %h0 : i1
    %b1 = arith.ori %wb, %hb : i1
    %bad = arith.ori %b0, %b1 : i1
    %res = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %n = arith.muli %w, %h : i64
      %trans = work.parallel_reduce ori %c0 to %n {
      ^bb0(%i: i64):
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v32 = llvm.load %p : !llvm.ptr -> i32
        %v = arith.extui %v32 : i32 to i64
        %a = arith.shrui %v, %c24 : i64
        %na = arith.cmpi ne, %a, %c255 : i64
        %nz = arith.extui %na : i1 to i64
        work.reduce_yield %nz
      }
      %alpha = arith.cmpi ne, %trans, %c0 : i64
      %bypp = arith.select %alpha, %c4, %c3 : i64
      %bpp = arith.muli %bypp, %c8 : i64
      %rowraw = arith.muli %w, %bypp : i64
      %r3 = arith.addi %rowraw, %c3 : i64
      %m4 = arith.constant -4 : i64
      %stride = arith.andi %r3, %m4 : i64
      %isz = arith.muli %stride, %h : i64
      %off = arith.select %alpha, %c122, %c54 : i64
      %hsz = arith.select %alpha, %c108, %c40 : i64
      %fsz = arith.addi %off, %isz : i64
      %fits = arith.cmpi ule, %fsz, %cap : i64
      %r = scf.if %fits -> (i64) {
        %u = llvm.call @memset(%out, %z8, %off) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        // BITMAPFILEHEADER.
        func.call @le(%out, %c0, %bm, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @le(%out, %c2, %fsz, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @le(%out, %c10, %off, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        // BITMAPINFOHEADER fields (shared by the V4 header).
        func.call @le(%out, %c14, %hsz, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @le(%out, %c18, %w, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @le(%out, %c22, %h, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @le(%out, %c26, %c1, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @le(%out, %c28, %bpp, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
        %comp = arith.select %alpha, %c3, %c0 : i64
        func.call @le(%out, %c30, %comp, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @le(%out, %c34, %isz, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @le(%out, %c38, %c2835, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @le(%out, %c42, %c2835, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        scf.if %alpha {
          // V4: masks, colour space; endpoints and gammas stay zero.
          func.call @le(%out, %c54, %rmask, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @le(%out, %c58, %gmask, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @le(%out, %c62, %c255, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @le(%out, %c66, %amask, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @le(%out, %c70, %srgb, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
        }
        %hm1 = arith.subi %h, %c1 : i64
        work.parallel_for %c0 to %h {
        ^bb0(%y: i64):
          %sy = arith.subi %hm1, %y : i64
          %ro = arith.muli %y, %stride : i64
          %row = arith.addi %off, %ro : i64
          %pad0 = arith.addi %row, %rowraw : i64
          %padn = arith.subi %stride, %rowraw : i64
          %pp = llvm.getelementptr %out[%pad0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u2 = llvm.call @memset(%pp, %z8, %padn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          %base = arith.muli %sy, %w : i64
          scf.for %x = %c0 to %w step %c1 : i64 {
            %i = arith.addi %base, %x : i64
            %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %v32 = llvm.load %p : !llvm.ptr -> i32
            %v = arith.extui %v32 : i32 to i64
            %xo = arith.muli %x, %bypp : i64
            %at = arith.addi %row, %xo : i64
            func.call @le(%out, %at, %v, %bypp) : (!llvm.ptr, i64, i64, i64) -> ()
          }
          work.parallel_yield
        }
        scf.yield %fsz : i64
      } else {
        scf.yield %enospc : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }
}
