// Y'CbCr to R'G'B' conversion of full-range (JPEG/JFIF) pixels using the
// ITU-R BT.601 coefficients (JFIF 1.02 section 7, as ITU-T T.871 7):
//   R = Y + 1.402   (Cr - 128)
//   G = Y - 0.34414 (Cb - 128) - 0.71414 (Cr - 128)
//   B = Y + 1.772   (Cb - 128)
// in 16.16 fixed point (91881, 22554, 46802, 116130 = coefficient * 65536,
// rounded), each chroma term rounded to nearest (+ 2^15, arithmetic shift
// right by 16; G's two products are summed before rounding), then clamped
// to [0, 255].  This is the IJG libjpeg ycc_rgb_convert arithmetic, so the
// JPEG decoder (media/codec/jpeg.mlir) reproduces libjpeg's pixels exactly.
//
// ycc_to_rgb_row(y, cb, cr, out, n)        (algo.color_convert ycc_to_rgb)
//     converts n pixels from three byte rows to 0xFFRRGGBB words at out,
//     8 pixels per step in vector<8xi32> lanes (every product and sum is
//     below 2^24 in magnitude, so 32-bit lanes are exact); the tail is a
//     masked step.  O(n).
//
// ycbcr_to_argb(frame, out) -> 0 | -EINVAL | -ENOMEM
//     converts a planar picture (layout/ycbcr.mlir @ycbcr) to w x h
//     0xFFRRGGBB words at out with the arithmetic of the decoder that made
//     it, so the result is bit-exact with that decoder's own RGB output:
//     YCBCR_FULL (JPEG) upsamples chroma as media/codec/jpeg.mlir does
//     (libjpeg's fancy h2v1 / h2v2 / h1v2 triangle filters,
//     media/pixkern.mlir, or replication for chroma planes at most 2
//     samples wide) and converts each row with ycc_to_rgb_row;
//     YCBCR_STUDIO 4:2:0 (MPEG-1) is media/codec/mpeg1cc.mlir
//     m1v_yuv420_to_rgb, which needs ys >= 2 cs, cs a multiple of 8 and
//     rows readable to the next multiple of 16 luma columns (the strides
//     render/scene.mlir scene_ycbcr_new allocates).  Studio range with
//     other subsampling is -EINVAL.  The CPU renderer's conversion of a
//     planar scene image.  Both paths run bands of 16 output rows as one
//     work.parallel_for (each band upsamples the chroma rows it needs
//     from the finished planes into scratch rows of its own): O(w h)
//     work, O(w h / P + 16 w) span, O(h / 16 cw) scratch.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @up_h2v1_row(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @up_h2v2_row(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  llvm.func @up_h1v2_row(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr)
  func.func private @m1v_yuv420_to_rgb(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr)

  // Chroma plane pl (stride cs, cw x ch samples, subsampled by sx, sy) at
  // output row oy and full resolution: the plane row itself without
  // subsampling, else upsampled into buf (jpeg.mlir comp_row's rule:
  // mode 1 h2v1, 2 h2v2, 3 h1v2 fancy, 0 replication).
  func.func private @chroma_row(%pl: !llvm.ptr, %cs: i64, %cw: i64, %ch: i64, %sx: i64, %sy: i64,
                                %mode: i64, %oy: i64, %w: i64, %buf: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %own = arith.muli %oy, %cs : i64
    %rowp = llvm.getelementptr %pl[%own] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fx1 = arith.cmpi eq, %sx, %c1 : i64
    %fy1 = arith.cmpi eq, %sy, %c1 : i64
    %full = arith.andi %fx1, %fy1 : i1
    cf.cond_br %full, ^ret(%rowp : !llvm.ptr), ^up
  ^up:
    // The nearer chroma row y2 and its vertical neighbour (above for even
    // output rows, below for odd ones; edges replicate).
    %y2 = arith.shrui %oy, %c1 : i64
    %odd0 = arith.andi %oy, %c1 : i64
    %odd = arith.cmpi eq, %odd0, %c1 : i64
    %ch1 = arith.subi %ch, %c1 : i64
    %up = arith.subi %y2, %c1 : i64
    %upc = arith.maxsi %up, %c0 : i64
    %dn = arith.addi %y2, %c1 : i64
    %dnc = arith.minsi %dn, %ch1 : i64
    %nb = arith.select %odd, %dnc, %upc : i64
    %o2 = arith.muli %y2, %cs : i64
    %r2 = llvm.getelementptr %pl[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %onb = arith.muli %nb, %cs : i64
    %rnb = llvm.getelementptr %pl[%onb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.switch %mode : i64, [
      default: ^rep,
      1: ^h2v1,
      2: ^h2v2,
      3: ^h1v2
    ]
  ^h2v1:
    llvm.call @up_h2v1_row(%rowp, %cw, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    cf.br ^ret(%buf : !llvm.ptr)
  ^h2v2:
    llvm.call @up_h2v2_row(%r2, %rnb, %cw, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    cf.br ^ret(%buf : !llvm.ptr)
  ^h1v2:
    %bias = arith.select %odd, %c2, %c1 : i64
    llvm.call @up_h1v2_row(%r2, %rnb, %cw, %bias, %buf) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
    cf.br ^ret(%buf : !llvm.ptr)
  ^rep:
    %ry = arith.divui %oy, %sy : i64
    %ory = arith.muli %ry, %cs : i64
    %src = llvm.getelementptr %pl[%ory] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.for %x = %c0 to %w step %c1 : i64 {
      %cx = arith.divui %x, %sx : i64
      %sp = llvm.getelementptr %src[%cx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %sp : !llvm.ptr -> i8
      %dp = llvm.getelementptr %buf[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v, %dp : i8, !llvm.ptr
    }
    cf.br ^ret(%buf : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @ycbcr_to_argb(%f: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %y = layout.load %f, @ycbcr::@y : !llvm.ptr -> !llvm.ptr
    %cb = layout.load %f, @ycbcr::@cb : !llvm.ptr -> !llvm.ptr
    %cr = layout.load %f, @ycbcr::@cr : !llvm.ptr -> !llvm.ptr
    %ys = layout.load %f, @ycbcr::@ys : !llvm.ptr -> i64
    %cs = layout.load %f, @ycbcr::@cs : !llvm.ptr -> i64
    %w = layout.load %f, @ycbcr::@w : !llvm.ptr -> i64
    %h = layout.load %f, @ycbcr::@h : !llvm.ptr -> i64
    %cw = layout.load %f, @ycbcr::@cw : !llvm.ptr -> i64
    %ch = layout.load %f, @ycbcr::@ch : !llvm.ptr -> i64
    %sx = layout.load %f, @ycbcr::@sx : !llvm.ptr -> i64
    %sy = layout.load %f, @ycbcr::@sy : !llvm.ptr -> i64
    %range = layout.load %f, @ycbcr::@range : !llvm.ptr -> i64
    %full = layout.constant @YCBCR_FULL
    %studio = layout.constant @YCBCR_STUDIO
    %isfull = arith.cmpi eq, %range, %full : i64
    %isstudio = arith.cmpi eq, %range, %studio : i64
    %sx2 = arith.cmpi eq, %sx, %c2 : i64
    %sy2 = arith.cmpi eq, %sy, %c2 : i64
    %s420 = arith.andi %sx2, %sy2 : i1
    %m420 = arith.andi %isstudio, %s420 : i1
    cf.cond_br %m420, ^m1v, ^jfif
  ^m1v:
    // Two scratch rows of cs + 16 i32 per 16-row band.
    %cs16 = arith.addi %cs, %c16 : i64
    %t2 = arith.muli %cs16, %c2 : i64
    %tb1 = arith.muli %t2, %c4 : i64
    %h15 = arith.addi %h, %c15 : i64
    %mbands = arith.divui %h15, %c16 : i64
    %tb = arith.muli %tb1, %mbands : i64
    %tmp = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %notmp = llvm.icmp "eq" %tmp, %z : !llvm.ptr
    cf.cond_br %notmp, ^out(%enomem : i64), ^m1vconv
  ^m1vconv:
    func.call @m1v_yuv420_to_rgb(%y, %ys, %cb, %cr, %cs, %w, %h, %out, %tmp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^jfif:
    cf.cond_br %isfull, ^jfifconv, ^out(%einval : i64)
  ^jfifconv:
    // jpeg.mlir up_params: the h2 filters only for chroma wider than 2.
    %sx1 = arith.cmpi eq, %sx, %c1 : i64
    %sy1 = arith.cmpi eq, %sy, %c1 : i64
    %wide = arith.cmpi ugt, %cw, %c2 : i64
    %h2 = arith.andi %sx2, %wide : i1
    %m1 = arith.andi %h2, %sy1 : i1
    %m2 = arith.andi %h2, %sy2 : i1
    %m3 = arith.andi %sx1, %sy2 : i1
    %k3 = arith.select %m3, %c3, %c0 : i64
    %k2 = arith.select %m2, %c2, %k3 : i64
    %mode = arith.select %m1, %c1, %k2 : i64
    // Bands of 16 output rows are independent (each upsamples the chroma
    // rows it needs from the planes): one work.parallel_for, each band
    // with its own two upsampled rows (Cb, Cr) of 2 cw >= w samples.
    %cw2 = arith.muli %cw, %c2 : i64
    %rb = arith.addi %cw2, %c64 : i64
    %bb = arith.muli %rb, %c2 : i64
    %h15j = arith.addi %h, %c15 : i64
    %nbands = arith.divui %h15j, %c16 : i64
    %ball = arith.muli %bb, %nbands : i64
    %buf = llvm.call @alloc(%ball) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %z : !llvm.ptr
    cf.cond_br %nobuf, ^out(%enomem : i64), ^rows
  ^rows:
    %w4 = arith.muli %w, %c4 : i64
    work.parallel_for %c0 to %nbands {
    ^bb0(%band: i64):
      %bo = arith.muli %band, %bb : i64
      %bufb = llvm.getelementptr %buf[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bufr = llvm.getelementptr %bufb[%rb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %oy0 = arith.muli %band, %c16 : i64
      %oy1a = arith.addi %oy0, %c16 : i64
      %oy1 = arith.minui %oy1a, %h : i64
      scf.for %oy = %oy0 to %oy1 step %c1 : i64 {
        %yo = arith.muli %oy, %ys : i64
        %yrow = llvm.getelementptr %y[%yo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %brow = func.call @chroma_row(%cb, %cs, %cw, %ch, %sx, %sy, %mode, %oy, %w, %bufb) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
        %rrow = func.call @chroma_row(%cr, %cs, %cw, %ch, %sx, %sy, %mode, %oy, %w, %bufr) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
        %oo = arith.muli %oy, %w4 : i64
        %orow = llvm.getelementptr %out[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @ycc_to_rgb_row(%yrow, %brow, %rrow, %orow, %w) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
      work.parallel_yield
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @ycc_to_rgb_row(%y: !llvm.ptr, %cb: !llvm.ptr, %cr: !llvm.ptr, %out: !llvm.ptr, %n: i64) {
    %one = arith.constant 1 : i64
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %pad = arith.constant 0 : i8
    %k8 = arith.constant dense<8> : vector<8xi32>
    %k16 = arith.constant dense<16> : vector<8xi32>
    %k128 = arith.constant dense<128> : vector<8xi32>
    %half = arith.constant dense<32768> : vector<8xi32>
    %k_rv = arith.constant dense<91881> : vector<8xi32>
    %k_gu = arith.constant dense<-22554> : vector<8xi32>
    %k_gv = arith.constant dense<-46802> : vector<8xi32>
    %k_bu = arith.constant dense<116130> : vector<8xi32>
    %lo = arith.constant dense<0> : vector<8xi32>
    %hi = arith.constant dense<255> : vector<8xi32>
    %opaque = arith.constant dense<-16777216> : vector<8xi32>
    %yv = layout.view %y sizes(%n) strides(%one) : memref<?xi8>
    %bv = layout.view %cb sizes(%n) strides(%one) : memref<?xi8>
    %rv = layout.view %cr sizes(%n) strides(%one) : memref<?xi8>
    %ov = layout.view %out sizes(%n) strides(%one) : memref<?xi32>
    %ni = arith.index_cast %n : i64 to index
    scf.for %i = %c0 to %ni step %c8 {
      %y8 = vector.transfer_read %yv[%i], %pad : memref<?xi8>, vector<8xi8>
      %b8 = vector.transfer_read %bv[%i], %pad : memref<?xi8>, vector<8xi8>
      %r8 = vector.transfer_read %rv[%i], %pad : memref<?xi8>, vector<8xi8>
      %yy = arith.extui %y8 : vector<8xi8> to vector<8xi32>
      %b32 = arith.extui %b8 : vector<8xi8> to vector<8xi32>
      %r32 = arith.extui %r8 : vector<8xi8> to vector<8xi32>
      %u = arith.subi %b32, %k128 : vector<8xi32>
      %v = arith.subi %r32, %k128 : vector<8xi32>
      %rm = arith.muli %v, %k_rv : vector<8xi32>
      %rm1 = arith.addi %rm, %half : vector<8xi32>
      %rd = arith.shrsi %rm1, %k16 : vector<8xi32>
      %r0 = arith.addi %yy, %rd : vector<8xi32>
      %gu = arith.muli %u, %k_gu : vector<8xi32>
      %gv = arith.muli %v, %k_gv : vector<8xi32>
      %gs = arith.addi %gu, %gv : vector<8xi32>
      %gs1 = arith.addi %gs, %half : vector<8xi32>
      %gd = arith.shrsi %gs1, %k16 : vector<8xi32>
      %g0 = arith.addi %yy, %gd : vector<8xi32>
      %bm = arith.muli %u, %k_bu : vector<8xi32>
      %bm1 = arith.addi %bm, %half : vector<8xi32>
      %bd = arith.shrsi %bm1, %k16 : vector<8xi32>
      %b0 = arith.addi %yy, %bd : vector<8xi32>
      %r1 = arith.maxsi %r0, %lo : vector<8xi32>
      %r = arith.minsi %r1, %hi : vector<8xi32>
      %g1 = arith.maxsi %g0, %lo : vector<8xi32>
      %g = arith.minsi %g1, %hi : vector<8xi32>
      %b1 = arith.maxsi %b0, %lo : vector<8xi32>
      %b = arith.minsi %b1, %hi : vector<8xi32>
      %rs = arith.shli %r, %k16 : vector<8xi32>
      %gsh = arith.shli %g, %k8 : vector<8xi32>
      %w0 = arith.ori %rs, %gsh : vector<8xi32>
      %w1 = arith.ori %w0, %b : vector<8xi32>
      %w = arith.ori %w1, %opaque : vector<8xi32>
      vector.transfer_write %w, %ov[%i] : vector<8xi32>, memref<?xi32>
    }
    return
  }
}
