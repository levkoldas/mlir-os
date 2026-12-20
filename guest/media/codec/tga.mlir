// Truevision TGA decoder (Truevision "TGA File Format Specification"
// version 2.0, 1989).  The 18-byte header holds: [0] image ID length,
// [1] colour map type, [2] image type, [3..4] first colour map entry,
// [5..6] colour map length, [7] colour map entry size, [12..15]
// little-endian u16 width and height, [16] pixel depth, [17] descriptor
// (bits 0-3 attribute bits per pixel, bit 4 right-to-left, bit 5
// top-to-bottom).  The image ID, then the colour map, then the pixel data
// follow.
//
// Supported image types: 1 colour-mapped, 2 true-colour, 3 grayscale and
// their run-length versions 9, 10, 11.  True-colour pixels are 15/16-bit
// X1R5G5B5 (rgb555_to_rgba, media/codec/rgb565.mlir), 24-bit BGR or 32-bit
// BGRA; colour-mapped pixels are 8- or 16-bit indices into a map of
// 15/16/24/32-bit entries; grayscale pixels are 8-bit.  32-bit pixels keep
// their alpha byte when the descriptor declares attribute bits, else they
// are opaque.  RLE packets: header bit 7 set = run of (low 7 bits + 1)
// copies of one pixel value, clear = that many raw values; packets may
// cross rows.
//
// tga_info(buf, len, info) -> 0 | -1
//   info is 4 x i64: [0] width  [1] height  [2] image type  [3] pixel depth.
//   -1 for a short header, an unsupported type/depth combination or a zero
//   dimension.
// tga_decode(buf, len, out, cap) -> width * height | -1
//   Writes the pixels into out as 0xAARRGGBB i32 words, top-to-bottom and
//   left-to-right whatever the stored origin.  -1 when tga_info fails,
//   width * height > cap, the colour map or pixel data run past len, an
//   index is outside the colour map, or RLE packets cover more pixels than
//   the image.
//
// O(len + width * height) time, O(1) extra space.  Raw images (types 1-3)
// decode their rows as a work.parallel_reduce (summing bad colour-map
// indices), each row's display position computed once: O(width * height /
// P + width) span.  The RLE packet walk stays sequential (each packet
// starts where the previous one's data ended).
// Measured (test_tga_par, 2048x1024 24-bit raw, CPUS=1 vs 4) (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR, mean of 2 boots):
// 20.5 / 7.2 ms (2.9x).
module {
  func.func private @b8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @le16(%p: !llvm.ptr, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %lo = func.call @b8(%p, %i) : (!llvm.ptr, i64) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %hi = func.call @b8(%p, %i1) : (!llvm.ptr, i64) -> i64
    %hs = arith.shli %hi, %c8 : i64
    %v = arith.ori %hs, %lo : i64
    return %v : i64
  }

  llvm.func @rgb555_to_rgba(i16) -> i64

  // 0xAARRGGBB of a true-colour value of `bits` bits at buf + off;
  // `alpha` keeps a 32-bit value's alpha byte.
  func.func private @truecolour(%buf: !llvm.ptr, %off: i64, %bits: i64, %alpha: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %opaque = arith.constant 4278190080 : i64
    %short = arith.cmpi ule, %bits, %c16 : i64
    %r = scf.if %short -> (i64) {
      %v = func.call @le16(%buf, %off) : (!llvm.ptr, i64) -> i64
      %v16 = arith.trunci %v : i64 to i16
      %rgba = llvm.call @rgb555_to_rgba(%v16) : (i16) -> i64
      %rgb = arith.shrui %rgba, %c8 : i64
      %argb = arith.ori %rgb, %opaque : i64
      scf.yield %argb : i64
    } else {
      %b = func.call @b8(%buf, %off) : (!llvm.ptr, i64) -> i64
      %o1 = arith.addi %off, %c1 : i64
      %g = func.call @b8(%buf, %o1) : (!llvm.ptr, i64) -> i64
      %o2 = arith.addi %off, %c2 : i64
      %rr = func.call @b8(%buf, %o2) : (!llvm.ptr, i64) -> i64
      %is32 = arith.cmpi eq, %bits, %c32 : i64
      %keep = arith.andi %is32, %alpha : i1
      %a = scf.if %keep -> (i64) {
        %o3 = arith.addi %off, %c3 : i64
        %av = func.call @b8(%buf, %o3) : (!llvm.ptr, i64) -> i64
        %as = arith.shli %av, %c24 : i64
        scf.yield %as : i64
      } else {
        scf.yield %opaque : i64
      }
      %rs = arith.shli %rr, %c16 : i64
      %gs = arith.shli %g, %c8 : i64
      %x1 = arith.ori %a, %rs : i64
      %x2 = arith.ori %x1, %gs : i64
      %x3 = arith.ori %x2, %b : i64
      scf.yield %x3 : i64
    }
    return %r : i64
  }

  // Bytes of a pixel or colour map entry of `bits` bits.
  func.func private @nbytes(%bits: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c3 = arith.constant 3 : i64
    %b = arith.addi %bits, %c7 : i64
    %r = arith.shrui %b, %c3 : i64
    return %r : i64
  }

  // Supported (image type, pixel depth, colour map type, entry size).
  func.func private @supported(%type: i64, %depth: i64, %maptype: i64, %mapbits: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %base = arith.andi %type, %c7 : i64
    %hi = arith.cmpi ule, %type, %c15 : i64
    %d8 = arith.cmpi eq, %depth, %c8 : i64
    %d15 = arith.cmpi eq, %depth, %c15 : i64
    %d16 = arith.cmpi eq, %depth, %c16 : i64
    %d24 = arith.cmpi eq, %depth, %c24 : i64
    %d32 = arith.cmpi eq, %depth, %c32 : i64
    %t1 = arith.ori %d15, %d16 : i1
    %t2 = arith.ori %d24, %d32 : i1
    %true_d = arith.ori %t1, %t2 : i1
    %m15 = arith.cmpi eq, %mapbits, %c15 : i64
    %m16 = arith.cmpi eq, %mapbits, %c16 : i64
    %m24 = arith.cmpi eq, %mapbits, %c24 : i64
    %m32 = arith.cmpi eq, %mapbits, %c32 : i64
    %mb1 = arith.ori %m15, %m16 : i1
    %mb2 = arith.ori %m24, %m32 : i1
    %map_ok = arith.ori %mb1, %mb2 : i1
    %idx_d = arith.ori %d8, %d16 : i1
    %has_map = arith.cmpi eq, %maptype, %c1 : i64
    %is_cm = arith.cmpi eq, %base, %c1 : i64
    %is_tc = arith.cmpi eq, %base, %c2 : i64
    %is_gr = arith.cmpi eq, %base, %c3 : i64
    %cm1 = arith.andi %is_cm, %idx_d : i1
    %cm2 = arith.andi %cm1, %has_map : i1
    %cm = arith.andi %cm2, %map_ok : i1
    %tc = arith.andi %is_tc, %true_d : i1
    %gr = arith.andi %is_gr, %d8 : i1
    %any0 = arith.ori %cm, %tc : i1
    %any = arith.ori %any0, %gr : i1
    %ok = arith.andi %any, %hi : i1
    return %ok : i1
  }

  func.func @tga_info(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %cm1 = arith.constant -1 : i64
    %long = arith.cmpi sge, %len, %c18 : i64
    %r = scf.if %long -> (i64) {
      %maptype = func.call @b8(%buf, %c1) : (!llvm.ptr, i64) -> i64
      %type = func.call @b8(%buf, %c2) : (!llvm.ptr, i64) -> i64
      %mapbits = func.call @b8(%buf, %c7) : (!llvm.ptr, i64) -> i64
      %w = func.call @le16(%buf, %c12) : (!llvm.ptr, i64) -> i64
      %h = func.call @le16(%buf, %c14) : (!llvm.ptr, i64) -> i64
      %depth = func.call @b8(%buf, %c16) : (!llvm.ptr, i64) -> i64
      %ok = func.call @supported(%type, %depth, %maptype, %mapbits) : (i64, i64, i64, i64) -> i1
      %wnz = arith.cmpi ne, %w, %c0 : i64
      %hnz = arith.cmpi ne, %h, %c0 : i64
      %dims = arith.andi %wnz, %hnz : i1
      %all = arith.andi %ok, %dims : i1
      %x = scf.if %all -> (i64) {
        %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %w, %info : i64, !llvm.ptr
        llvm.store %h, %p1 : i64, !llvm.ptr
        llvm.store %type, %p2 : i64, !llvm.ptr
        llvm.store %depth, %p3 : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // The value of the pixel stored at buf + off: (0xAARRGGBB, ok).
  func.func private @pixel(%buf: !llvm.ptr, %off: i64, %base: i64, %depth: i64, %alpha: i1,
                           %map: i64, %mapfirst: i64, %maplen: i64, %mapbits: i64) -> (i64, i1) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %opaque = arith.constant 4278190080 : i64
    %true = arith.constant true
    %false = arith.constant false
    %cm = arith.cmpi eq, %base, %c1 : i64
    %gr = arith.cmpi eq, %base, %c3 : i64
    %r:2 = scf.if %cm -> (i64, i1) {
      %wide = arith.cmpi eq, %depth, %c16 : i64
      %ix = scf.if %wide -> (i64) {
        %v = func.call @le16(%buf, %off) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        %v = func.call @b8(%buf, %off) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
      %rel = arith.subi %ix, %mapfirst : i64
      %inmap = arith.cmpi ult, %rel, %maplen : i64
      %e:2 = scf.if %inmap -> (i64, i1) {
        %eb = func.call @nbytes(%mapbits) : (i64) -> i64
        %eo = arith.muli %rel, %eb : i64
        %at = arith.addi %map, %eo : i64
        %v = func.call @truecolour(%buf, %at, %mapbits, %alpha) : (!llvm.ptr, i64, i64, i1) -> i64
        scf.yield %v, %true : i64, i1
      } else {
        scf.yield %opaque, %false : i64, i1
      }
      scf.yield %e#0, %e#1 : i64, i1
    } else {
      %g:2 = scf.if %gr -> (i64, i1) {
        %y = func.call @b8(%buf, %off) : (!llvm.ptr, i64) -> i64
        %y8 = arith.shli %y, %c8 : i64
        %y16 = arith.shli %y, %c16 : i64
        %a = arith.ori %y, %y8 : i64
        %b = arith.ori %a, %y16 : i64
        %v = arith.ori %b, %opaque : i64
        scf.yield %v, %true : i64, i1
      } else {
        %v = func.call @truecolour(%buf, %off, %depth, %alpha) : (!llvm.ptr, i64, i64, i1) -> i64
        scf.yield %v, %true : i64, i1
      }
      scf.yield %g#0, %g#1 : i64, i1
    }
    return %r#0, %r#1 : i64, i1
  }

  // Stores pixel number i (in stored order) at its displayed position.
  func.func private @put(%out: !llvm.ptr, %i: i64, %w: i64, %h: i64, %down: i1, %rtl: i1, %v: i64) {
    %c1 = arith.constant 1 : i64
    %row = arith.divui %i, %w : i64
    %col = arith.remui %i, %w : i64
    %h1 = arith.subi %h, %c1 : i64
    %w1 = arith.subi %w, %c1 : i64
    %flipy = arith.subi %h1, %row : i64
    %flipx = arith.subi %w1, %col : i64
    %y = arith.select %down, %row, %flipy : i64
    %x = arith.select %rtl, %flipx, %col : i64
    %yw = arith.muli %y, %w : i64
    %o = arith.addi %yw, %x : i64
    %p = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v32 = arith.trunci %v : i64 to i32
    llvm.store %v32, %p : i32, !llvm.ptr
    return
  }

  func.func @tga_decode(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c32 = arith.constant 32 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ri = func.call @tga_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %iok = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %iok, ^hdr, ^bad
  ^hdr:
    %w = llvm.load %info : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %type = llvm.load %p2 : !llvm.ptr -> i64
    %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %depth = llvm.load %p3 : !llvm.ptr -> i64
    %n = arith.muli %w, %h : i64
    %fits = arith.cmpi ule, %n, %cap : i64
    cf.cond_br %fits, ^layout, ^bad
  ^layout:
    %idlen = func.call @b8(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %maptype = func.call @b8(%buf, %c1) : (!llvm.ptr, i64) -> i64
    %c3o = arith.constant 3 : i64
    %c5o = arith.constant 5 : i64
    %mapfirst = func.call @le16(%buf, %c3o) : (!llvm.ptr, i64) -> i64
    %maplen0 = func.call @le16(%buf, %c5o) : (!llvm.ptr, i64) -> i64
    %mapbits = func.call @b8(%buf, %c7) : (!llvm.ptr, i64) -> i64
    %desc = func.call @b8(%buf, %c17) : (!llvm.ptr, i64) -> i64
    %hasmap = arith.cmpi eq, %maptype, %c1 : i64
    %maplen = arith.select %hasmap, %maplen0, %c0 : i64
    %eb = func.call @nbytes(%mapbits) : (i64) -> i64
    %mapbytes0 = arith.muli %maplen, %eb : i64
    %mapbytes = arith.select %hasmap, %mapbytes0, %c0 : i64
    %map = arith.addi %c18, %idlen : i64
    %data = arith.addi %map, %mapbytes : i64
    %data_ok = arith.cmpi ule, %data, %len : i64
    cf.cond_br %data_ok, ^pixels, ^bad
  ^pixels:
    %base = arith.andi %type, %c7 : i64
    %rlebit = arith.andi %type, %c8 : i64
    %isrle = arith.cmpi ne, %rlebit, %c0 : i64
    %attr = arith.andi %desc, %c15 : i64
    %alpha = arith.cmpi ne, %attr, %c0 : i64
    %rtlb = arith.andi %desc, %c16 : i64
    %rtl = arith.cmpi ne, %rtlb, %c0 : i64
    %downb = arith.andi %desc, %c32 : i64
    %down = arith.cmpi ne, %downb, %c0 : i64
    %pb = func.call @nbytes(%depth) : (i64) -> i64
    cf.cond_br %isrle, ^rle, ^raw
  ^raw:
    // One packet of n pixels: rows are independent (a work.parallel_reduce
    // over them summing bad colour-map indices), each pixel's display
    // position found by stepping, not by dividing its index.
    %qrbytes = arith.muli %w, %pb : i64
    %qall = arith.muli %n, %pb : i64
    %qrend = arith.addi %data, %qall : i64
    %qrfits = arith.cmpi ule, %qrend, %len : i64
    cf.cond_br %qrfits, ^rows, ^bad
  ^rows:
    %qh1 = arith.subi %h, %c1 : i64
    %qw1 = arith.subi %w, %c1 : i64
    %qerrs = work.parallel_reduce addi %c0 to %h {
    ^bb0(%qr: i64):
      %qflipy = arith.subi %qh1, %qr : i64
      %qy = arith.select %down, %qr, %qflipy : i64
      %qyw = arith.muli %qy, %w : i64
      %qrs = arith.muli %qr, %qrbytes : i64
      %qro = arith.addi %data, %qrs : i64
      %qe = scf.for %qx = %c0 to %w step %c1 iter_args(%qacc = %c0) -> (i64) : i64 {
        %qxo = arith.muli %qx, %pb : i64
        %qat = arith.addi %qro, %qxo : i64
        %qpx:2 = func.call @pixel(%buf, %qat, %base, %depth, %alpha, %map, %mapfirst, %maplen, %mapbits)
            : (!llvm.ptr, i64, i64, i64, i1, i64, i64, i64, i64) -> (i64, i1)
        %qflipx = arith.subi %qw1, %qx : i64
        %qdx = arith.select %rtl, %qflipx, %qx : i64
        %qo = arith.addi %qyw, %qdx : i64
        %qop = llvm.getelementptr %out[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %qv32 = arith.trunci %qpx#0 : i64 to i32
        llvm.store %qv32, %qop : i32, !llvm.ptr
        %qone = arith.select %qpx#1, %c0, %c1 : i64
        %qna = arith.addi %qacc, %qone : i64
        scf.yield %qna : i64
      }
      work.reduce_yield %qe
    }
    %qrclean = arith.cmpi eq, %qerrs, %c0 : i64
    %qrrv = arith.select %qrclean, %n, %cm1 : i64
    return %qrrv : i64
  ^rle:
    // state: input position, pixel number, failure.
    %st:3 = scf.while (%pos = %data, %i = %c0, %bad = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      %ok = arith.cmpi eq, %bad, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %pos, %i, %bad : i64, i64, i64
    } do {
    ^bb0(%pos: i64, %i: i64, %bad: i64):
      %hdr_in = arith.cmpi ult, %pos, %len : i64
      // (count, run flag, data position, failure)
      %pk:4 = scf.if %hdr_in -> (i64, i64, i64, i64) {
        %hb = func.call @b8(%buf, %pos) : (!llvm.ptr, i64) -> i64
        %cnt0 = arith.andi %hb, %c127 : i64
        %cnt = arith.addi %cnt0, %c1 : i64
        %runb = arith.andi %hb, %c128 : i64
        %p1x = arith.addi %pos, %c1 : i64
        scf.yield %cnt, %runb, %p1x, %c0 : i64, i64, i64, i64
      } else {
        scf.yield %c0, %c0, %pos, %c1 : i64, i64, i64, i64
      }
      %cnt = arith.addi %pk#0, %c0 : i64
      %isrun = arith.cmpi ne, %pk#1, %c0 : i64
      %dpos = arith.addi %pk#2, %c0 : i64
      %end = arith.addi %i, %cnt : i64
      %over = arith.cmpi ugt, %end, %n : i64
      %vals = arith.select %isrun, %c1, %cnt : i64
      %vbytes = arith.muli %vals, %pb : i64
      %dend = arith.addi %dpos, %vbytes : i64
      %short = arith.cmpi ugt, %dend, %len : i64
      %hdrbad = arith.cmpi ne, %pk#3, %c0 : i64
      %b1 = arith.ori %over, %short : i1
      %b2 = arith.ori %b1, %hdrbad : i1
      %res:3 = scf.if %b2 -> (i64, i64, i64) {
        scf.yield %pos, %i, %c1 : i64, i64, i64
      } else {
        // A packet holds at most 128 pixels: decoded in place.
        %errs = scf.for %k = %c0 to %cnt step %c1 iter_args(%ea = %c0) -> (i64) : i64 {
          %vk = arith.select %isrun, %c0, %k : i64
          %vo = arith.muli %vk, %pb : i64
          %at = arith.addi %dpos, %vo : i64
          %px:2 = func.call @pixel(%buf, %at, %base, %depth, %alpha, %map, %mapfirst, %maplen, %mapbits)
              : (!llvm.ptr, i64, i64, i64, i1, i64, i64, i64, i64) -> (i64, i1)
          %ik = arith.addi %i, %k : i64
          func.call @put(%out, %ik, %w, %h, %down, %rtl, %px#0) : (!llvm.ptr, i64, i64, i64, i1, i1, i64) -> ()
          %en = arith.select %px#1, %c0, %c1 : i64
          %ea1 = arith.addi %ea, %en : i64
          scf.yield %ea1 : i64
        }
        %anybad = arith.cmpi ne, %errs, %c0 : i64
        %fb = arith.extui %anybad : i1 to i64
        scf.yield %dend, %end, %fb : i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2 : i64, i64, i64
    }
    %clean = arith.cmpi eq, %st#2, %c0 : i64
    %rv = arith.select %clean, %n, %cm1 : i64
    return %rv : i64
  ^bad:
    return %cm1 : i64
  }
}
