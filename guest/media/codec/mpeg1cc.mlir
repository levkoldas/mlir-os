// 4:2:0 Y'CbCr to 0xFFRRGGBB conversion of decoded MPEG-1 pictures
// (used by media/codec/mpeg1v.mlir for every displayed picture).
//
// Chroma upsampling: MPEG-1 sites each chroma sample at the centre of its
// 2x2 luma samples (ISO/IEC 11172-2:1993 2.4.1, Figure 2-D.1), so the
// luma-grid chroma value is the bilinear interpolation at offsets of a
// quarter chroma sample: weights 3/4 and 1/4 toward the nearer
// neighbours, separably, i.e. 9/16, 3/16, 3/16, 1/16 over the four
// nearest chroma samples (the "triangle" filter of libjpeg's h2v2 fancy
// upsampling and of the bilinear chroma reconstruction in Poynton,
// "Digital Video and HD", 2nd ed., ch. 29).  Edges replicate the outermost
// chroma sample inside the picture: chroma columns >= ceil(w / 2) and
// rows >= ceil(h / 2) are macroblock padding, not picture.  Vertical: v = 3 C[nearer row] + C[farther row] per row
// of chroma (a scratch row per component, padded by one replicated
// sample at each end); horizontal: even output x = 2i gives
// (3 v[i] + v[i-1] + 8) >> 4, odd x = 2i + 1 gives (3 v[i] + v[i+1] + 8)
// >> 4, the two interleaved by a shuffle into 16 lanes.
//
// Colour: ITU-R BT.601-7 (MPEG-1's default colour space) with
// limited-range coding (Y' 16..235, Cb/Cr 16..240 around 128):
//   R = 1.164384 (Y - 16) + 1.596027 (Cr - 128)
//   G = 1.164384 (Y - 16) - 0.391762 (Cb - 128) - 0.812968 (Cr - 128)
//   B = 1.164384 (Y - 16) + 2.017232 (Cb - 128)
// (255/219 for Y, 255/224 * 2 (1 - Kr), ... for Kr = 0.299, Kb = 0.114) in
// 16.16 fixed point (76309, 104597, 25675, 53279, 132201), each sum
// rounded (+ 2^15, >> 16) and clamped to [0, 255].  16 pixels per step in
// vector<16xi32> lanes.
//
//   m1v_yuv420_to_rgb(y, ys, cb, cr, cs, w, h, px, scratch): a w x h picture
//   with luma rows of stride ys (16 x macroblocks per row) >= 2 cs and
//   ceil(h / 2) chroma rows of stride cs (a multiple of 8 with 2 cs >= w;
//   the planes are readable to the next multiple of 16 luma columns);
//   writes w x h words to px, row-major; scratch holds
//   ceil(h / 16) x 2 (cs + 16) i32 (two rows per band).
// Parallel: bands of 16 luma rows (8 chroma rows; the vertical filter
// reads one chroma row above and below, from the finished planes, so
// bands share nothing they write) run as one work.parallel_for of class
// interactive (playback is latency-bound), each with its own two scratch
// rows of cs + 16 i32 (band b's slice of scratch); pictures below M1V_PAR_MIN_MBS
// macroblocks (layout/mpeg1.mlir, the slice decoder's cutoff) run as a
// single grain.  Cost O(w h) work, O(w h / P + 16 w) span, O(h / 16 cs)
// scratch.
// Measured (test_m1v_cc_par, 1920x1088, CPUS=1 vs 4) (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR, mean of 2 boots):
// 8.2 / 2.7 ms (3.0x).
module {
  // Vertical blend of one chroma row into t[1 .. cs], padded at the
  // picture's chroma edges t[0] and t[cw + 1].
  func.func private @vrow(%c: memref<?x?xi8, strided<[?, 1]>>, %near: index, %far: index, %cs: index,
                          %cw: index, %t: memref<?xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %zi8 = arith.constant 0 : i8
    %k3 = arith.constant dense<3> : vector<8xi32>
    scf.for %i = %c0 to %cs step %c8 {
      %a8 = vector.transfer_read %c[%near, %i], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<8xi8>
      %b8 = vector.transfer_read %c[%far, %i], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<8xi8>
      %a = arith.extui %a8 : vector<8xi8> to vector<8xi32>
      %b = arith.extui %b8 : vector<8xi8> to vector<8xi32>
      %a3 = arith.muli %a, %k3 : vector<8xi32>
      %v = arith.addi %a3, %b : vector<8xi32>
      %o = arith.addi %i, %c1 : index
      vector.transfer_write %v, %t[%o] {in_bounds = [true]} : vector<8xi32>, memref<?xi32>
    }
    %first = memref.load %t[%c1] : memref<?xi32>
    memref.store %first, %t[%c0] : memref<?xi32>
    %lastp = memref.load %t[%cw] : memref<?xi32>
    %pad = arith.addi %cw, %c1 : index
    memref.store %lastp, %t[%pad] : memref<?xi32>
    return
  }

  // 16 horizontally upsampled values for output x = 2j .. 2j + 15.
  func.func private @hrow(%t: memref<?xi32>, %j: index) -> vector<16xi32> {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %zi32 = arith.constant 0 : i32
    %k3 = arith.constant dense<3> : vector<8xi32>
    %k8 = arith.constant dense<8> : vector<8xi32>
    %k4 = arith.constant dense<4> : vector<8xi32>
    %j1 = arith.addi %j, %c1 : index
    %j2 = arith.addi %j, %c2 : index
    %vm = vector.transfer_read %t[%j], %zi32 {in_bounds = [true]} : memref<?xi32>, vector<8xi32>
    %v0 = vector.transfer_read %t[%j1], %zi32 {in_bounds = [true]} : memref<?xi32>, vector<8xi32>
    %vp = vector.transfer_read %t[%j2], %zi32 {in_bounds = [true]} : memref<?xi32>, vector<8xi32>
    %v3 = arith.muli %v0, %k3 : vector<8xi32>
    %e0 = arith.addi %v3, %vm : vector<8xi32>
    %o0 = arith.addi %v3, %vp : vector<8xi32>
    %e1 = arith.addi %e0, %k8 : vector<8xi32>
    %o1 = arith.addi %o0, %k8 : vector<8xi32>
    %e = arith.shrsi %e1, %k4 : vector<8xi32>
    %o = arith.shrsi %o1, %k4 : vector<8xi32>
    %r = vector.shuffle %e, %o [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi32>, vector<8xi32>
    return %r : vector<16xi32>
  }

  func.func @m1v_yuv420_to_rgb(%y: !llvm.ptr, %ys: i64, %cb: !llvm.ptr, %cr: !llvm.ptr, %cs: i64,
                               %w: i64, %h: i64, %px: !llvm.ptr, %scratch: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %e16 = arith.constant 16 : i64
    %c4s = arith.constant 4 : i64
    %zi8 = arith.constant 0 : i8
    %k16 = arith.constant dense<16> : vector<16xi32>
    %k128 = arith.constant dense<128> : vector<16xi32>
    %ky = arith.constant dense<76309> : vector<16xi32>
    %krv = arith.constant dense<104597> : vector<16xi32>
    %kgu = arith.constant dense<25675> : vector<16xi32>
    %kgv = arith.constant dense<53279> : vector<16xi32>
    %kbu = arith.constant dense<132201> : vector<16xi32>
    %khalf = arith.constant dense<32768> : vector<16xi32>
    %ksh = arith.constant dense<16> : vector<16xi32>
    %k8s = arith.constant dense<8> : vector<16xi32>
    %k0 = arith.constant dense<0> : vector<16xi32>
    %k255 = arith.constant dense<255> : vector<16xi32>
    %kalpha = arith.constant dense<-16777216> : vector<16xi32>
    %h1 = arith.addi %h, %one : i64
    %ch = arith.shrui %h1, %one : i64
    %w1 = arith.addi %w, %one : i64
    %cw = arith.shrui %w1, %one : i64
    %yrows = arith.muli %ch, %two : i64
    %yv = layout.view %y sizes(%yrows, %ys) strides(%ys, %one) : memref<?x?xi8, strided<[?, 1]>>
    %cbv = layout.view %cb sizes(%ch, %cs) strides(%cs, %one) : memref<?x?xi8, strided<[?, 1]>>
    %crv = layout.view %cr sizes(%ch, %cs) strides(%cs, %one) : memref<?x?xi8, strided<[?, 1]>>
    %pv = layout.view %px sizes(%h, %w) strides(%w, %one) : memref<?x?xi32, strided<[?, 1]>>
    %csi = arith.index_cast %cs : i64 to index
    %chi = arith.index_cast %ch : i64 to index
    %cwi = arith.index_cast %cw : i64 to index
    %chm = arith.subi %chi, %c1 : index
    %hi = arith.index_cast %h : i64 to index
    %wi = arith.index_cast %w : i64 to index
    // Bands of 16 rows (one macroblock row) are independent: each reads
    // the finished planes (its own chroma rows and their edge-replicated
    // neighbours) and has its own scratch rows.  Below M1V_PAR_MIN_MBS
    // macroblocks the grain is the whole picture (sequential).
    %c15 = arith.constant 15 : i64
    %h15 = arith.addi %h, %c15 : i64
    %nb = arith.shrui %h15, %c4s : i64
    %mbw = arith.shrui %ys, %c4s : i64
    %nmb = arith.muli %mbw, %nb : i64
    %pmin = layout.constant @M1V_PAR_MIN_MBS
    %small = arith.cmpi ult, %nmb, %pmin : i64
    %zero = arith.constant 0 : i64
    %grain = arith.select %small, %nb, %zero : i64
    %tn = arith.addi %cs, %e16 : i64
    %tn2 = arith.muli %tn, %two : i64
    work.parallel_for %zero to %nb grain %grain class interactive {
    ^bb0(%band: i64):
    %to = arith.muli %band, %tn2 : i64
    %tmp = llvm.getelementptr %scratch[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %tb = layout.view %tmp sizes(%tn) strides(%one) : memref<?xi32>
    %tro = llvm.getelementptr %tmp[%tn] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %tr = layout.view %tro sizes(%tn) strides(%one) : memref<?xi32>
    %rb0 = arith.muli %band, %e16 : i64
    %r1a = arith.addi %rb0, %e16 : i64
    %rb1 = arith.minui %r1a, %h : i64
    %r0i = arith.index_cast %rb0 : i64 to index
    %r1i = arith.index_cast %rb1 : i64 to index
    scf.for %r = %r0i to %r1i step %c1 {
      %cy = arith.shrui %r, %c1 : index
      %odd = arith.andi %r, %c1 : index
      %isodd = arith.cmpi ne, %odd, %c0 : index
      %dn = arith.addi %cy, %c1 : index
      %dnc = arith.minui %dn, %chm : index
      %upz = arith.cmpi eq, %cy, %c0 : index
      %up0 = arith.subi %cy, %c1 : index
      %up = arith.select %upz, %c0, %up0 : index
      %far = arith.select %isodd, %dnc, %up : index
      func.call @vrow(%cbv, %cy, %far, %csi, %cwi, %tb) : (memref<?x?xi8, strided<[?, 1]>>, index, index, index, index, memref<?xi32>) -> ()
      func.call @vrow(%crv, %cy, %far, %csi, %cwi, %tr) : (memref<?x?xi8, strided<[?, 1]>>, index, index, index, index, memref<?xi32>) -> ()
      scf.for %j = %c0 to %csi step %c8 {
        %x = arith.addi %j, %j : index
        %live = arith.cmpi ult, %x, %wi : index
        scf.if %live {
          %u0 = func.call @hrow(%tb, %j) : (memref<?xi32>, index) -> vector<16xi32>
          %v0 = func.call @hrow(%tr, %j) : (memref<?xi32>, index) -> vector<16xi32>
          %y8 = vector.transfer_read %yv[%r, %x], %zi8 {in_bounds = [true]} : memref<?x?xi8, strided<[?, 1]>>, vector<16xi8>
          %y32 = arith.extui %y8 : vector<16xi8> to vector<16xi32>
          %yo = arith.subi %y32, %k16 : vector<16xi32>
          %yt0 = arith.muli %yo, %ky : vector<16xi32>
          %yt = arith.addi %yt0, %khalf : vector<16xi32>
          %u = arith.subi %u0, %k128 : vector<16xi32>
          %v = arith.subi %v0, %k128 : vector<16xi32>
          %rv = arith.muli %v, %krv : vector<16xi32>
          %gu = arith.muli %u, %kgu : vector<16xi32>
          %gv = arith.muli %v, %kgv : vector<16xi32>
          %bu = arith.muli %u, %kbu : vector<16xi32>
          %r0 = arith.addi %yt, %rv : vector<16xi32>
          %g0 = arith.subi %yt, %gu : vector<16xi32>
          %g1 = arith.subi %g0, %gv : vector<16xi32>
          %b0 = arith.addi %yt, %bu : vector<16xi32>
          %r1 = arith.shrsi %r0, %ksh : vector<16xi32>
          %g2 = arith.shrsi %g1, %ksh : vector<16xi32>
          %b1 = arith.shrsi %b0, %ksh : vector<16xi32>
          %r2 = arith.maxsi %r1, %k0 : vector<16xi32>
          %g3 = arith.maxsi %g2, %k0 : vector<16xi32>
          %b2 = arith.maxsi %b1, %k0 : vector<16xi32>
          %r3 = arith.minsi %r2, %k255 : vector<16xi32>
          %g4 = arith.minsi %g3, %k255 : vector<16xi32>
          %b3 = arith.minsi %b2, %k255 : vector<16xi32>
          %rs = arith.shli %r3, %ksh : vector<16xi32>
          %gs = arith.shli %g4, %k8s : vector<16xi32>
          %rg = arith.ori %rs, %gs : vector<16xi32>
          %rgb = arith.ori %rg, %b3 : vector<16xi32>
          %argb = arith.ori %rgb, %kalpha : vector<16xi32>
          vector.transfer_write %argb, %pv[%r, %x] : vector<16xi32>, memref<?x?xi32, strided<[?, 1]>>
        }
      }
    }
    work.parallel_yield
    }
    return
  }
}
