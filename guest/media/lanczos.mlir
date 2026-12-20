// Lanczos-3 image resampling to cover a destination (the user wallpaper,
// desktop/wallpaper.mlir).
//
//   lanczos_cover(src, sw, sh, dst, dw, dh) -> 0 | -EINVAL (a side not in
//       1..LZ_MAX_SIDE) | -ENOMEM: src's sw x sh pixels (32-bit words,
//       0xAARRGGBB, treated as opaque) scaled uniformly to cover dw x dh
//       (the larger of the two axis ratios, CSS background-size: cover)
//       and centred: the source window outside the destination's aspect is
//       cropped equally on both sides; dst receives dw x dh opaque words,
//       rows dw words apart.
//
// Filter: Lanczos-3, L(x) = sinc(x) sinc(x / 3) for |x| < 3 (Turkowski,
// "Filters for Common Resampling Tasks", Graphics Gems, 1990; the default
// downscaling filter of ImageMagick and Pillow's LANCZOS), sharper than
// bicubic with less ringing than larger windows.  When shrinking by a
// factor f > 1 the kernel is stretched by f (support 3 f source pixels),
// so it low-passes the source at the destination's Nyquist rate and
// nothing aliases; enlarging uses it unstretched.  Destination pixel i's
// centre maps to source coordinate c = x0 + (i + 1/2) step (pixel centres
// at half-integers, x0 the crop offset), and it reads source samples
// floor(c - 3f + 1/2) .. floor(c + 3f + 1/2) - 1 clipped to the image
// (the window is renormalised, so the edges need no padding).
//
// Implementation: Pillow's separable resampler (src/libImaging/
// Resample.c: precomputed per-axis coefficient tables, integer
// coefficients with PRECISION_BITS fractional bits, a horizontal pass
// into an 8-bit intermediate of only the source rows the vertical pass
// reads, then the vertical pass; every value clipped to 0..255).  The
// coefficients are the normalised binary64 kernel values rounded to
// LZ_PREC fractional bits, the rounding residue added to the largest tap,
// so each row of taps sums to exactly 1 << LZ_PREC and a uniform image
// stays exactly uniform (Pillow lets the sum drift by the rounding).
// Filtering is in the image's sRGB encoding, as Pillow and ImageMagick's
// default -resize do.  Both passes are work.parallel_for loops, one row
// per iteration, so the result does not depend on the CPUs (caller in
// task context).  Both are vector code, as Pillow-SIMD's resampler
// (uploadcare/pillow-simd, ImagingResampleHorizontal / Vertical with
// SSE4 / AVX2): the vertical pass filters 8 destination pixels per
// vector<8xi32> step (one broadcast tap per intermediate row, the three
// channels unpacked by shift and mask), the horizontal pass 8 taps of
// one destination pixel per step (masked at the window's end, the lanes
// reduced per channel); the rest of a row (dw mod 8 pixels) runs the
// scalar loop.  The sums are integers and fit i32 (2^21 + 255 x the
// positive taps' sum, about 1.15 x 2^22, below 1.3 x 10^9), so the
// vector code is bit-exact with the scalar arithmetic in any order.
// Costs (sw x sh -> dw x dh, f_x, f_y the shrink factors, at least 1):
// O(dw (rows read) 6 f_x + dw dh 6 f_y) multiply-adds per channel, O(dw
// x rows read) intermediate words, tables O((dw f_x + dh f_y)); measured
// in test_lanczos_bench.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  // The Lanczos-3 kernel.
  func.func private @lz_kernel(%x: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %three = arith.constant 3.0 : f64
    %pi = arith.constant 3.141592653589793 : f64
    %ax = math.absf %x : f64
    %isz = arith.cmpf oeq, %ax, %zero : f64
    %out = arith.cmpf oge, %ax, %three : f64
    %px = arith.mulf %pi, %x : f64
    %px3 = arith.divf %px, %three : f64
    %s1 = math.sin %px : f64
    %s2 = math.sin %px3 : f64
    %n0 = arith.mulf %s1, %s2 : f64
    %num = arith.mulf %n0, %three : f64
    %d0 = arith.mulf %px, %px : f64
    %den = arith.select %isz, %one, %d0 : f64
    %v = arith.divf %num, %den : f64
    %a = arith.select %out, %zero, %v : f64
    %r = arith.select %isz, %one, %a : f64
    return %r : f64
  }

  func.func private @axis_free(%ax: !llvm.ptr) {
    %s = layout.load %ax, @lz_axis::@start : !llvm.ptr -> !llvm.ptr
    %c = layout.load %ax, @lz_axis::@count : !llvm.ptr -> !llvm.ptr
    %w = layout.load %ax, @lz_axis::@coef : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    llvm.call @free(%w) : (!llvm.ptr) -> ()
    return
  }

  // The coefficient table of an axis: n_out destination samples over n_in
  // source samples, destination i centred at source x0 + (i + 1/2) step.
  // 0 | -ENOMEM (nothing allocated then).
  func.func private @axis_plan(%ax: !llvm.ptr, %n_out: i64, %n_in: i64, %x0: f64, %step: f64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %half = arith.constant 0.5 : f64
    %one = arith.constant 1.0 : f64
    %fzero = arith.constant 0.0 : f64
    %z = llvm.mlir.zero : !llvm.ptr
    %lobes = layout.constant @LZ_LOBES
    %prec = layout.constant @LZ_PREC
    %unit = arith.shli %c1, %prec : i64
    %unitf = arith.sitofp %unit : i64 to f64
    %lobesf = arith.sitofp %lobes : i64 to f64
    %f = arith.maximumf %step, %one : f64
    %rad = arith.mulf %lobesf, %f : f64
    %rc = math.ceil %rad : f64
    %kr = arith.fptosi %rc : f64 to i64
    %k2 = arith.muli %kr, %c2 : i64
    %k = arith.addi %k2, %c1 : i64
    %nb = arith.muli %n_out, %c8 : i64
    %nk = arith.muli %n_out, %k : i64
    %cb = arith.muli %nk, %c4 : i64
    %wb = arith.muli %k, %c8 : i64
    %start = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %count = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %coef = llvm.call @alloc(%cb) : (i64) -> !llvm.ptr
    %w = llvm.call @alloc(%wb) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %start, %z : !llvm.ptr
    %n2 = llvm.icmp "eq" %count, %z : !llvm.ptr
    %n3 = llvm.icmp "eq" %coef, %z : !llvm.ptr
    %n4 = llvm.icmp "eq" %w, %z : !llvm.ptr
    %nb0 = arith.ori %n1, %n2 : i1
    %nb1 = arith.ori %n3, %n4 : i1
    %bad = arith.ori %nb0, %nb1 : i1
    cf.cond_br %bad, ^fail, ^plan
  ^fail:
    llvm.call @free(%start) : (!llvm.ptr) -> ()
    llvm.call @free(%count) : (!llvm.ptr) -> ()
    llvm.call @free(%coef) : (!llvm.ptr) -> ()
    llvm.call @free(%w) : (!llvm.ptr) -> ()
    return %enomem : i64
  ^plan:
    %inv = arith.divf %one, %f : f64
    scf.for %i = %c0 to %n_out step %c1 : i64 {
      %fi = arith.sitofp %i : i64 to f64
      %fih = arith.addf %fi, %half : f64
      %off = arith.mulf %fih, %step : f64
      %ctr = arith.addf %x0, %off : f64
      %lo0 = arith.subf %ctr, %rad : f64
      %lo1 = arith.addf %lo0, %half : f64
      %lo2 = math.floor %lo1 : f64
      %lo3 = arith.fptosi %lo2 : f64 to i64
      %lo = arith.maxsi %lo3, %c0 : i64
      %hi0 = arith.addf %ctr, %rad : f64
      %hi1 = arith.addf %hi0, %half : f64
      %hi2 = math.floor %hi1 : f64
      %hi3 = arith.fptosi %hi2 : f64 to i64
      %hi = arith.minsi %hi3, %n_in : i64
      %cnt = arith.subi %hi, %lo : i64
      // Kernel values and their sum.
      %tot = scf.for %j = %c0 to %cnt step %c1 iter_args(%t = %fzero) -> (f64) : i64 {
        %sj = arith.addi %lo, %j : i64
        %sf = arith.sitofp %sj : i64 to f64
        %d0 = arith.subf %sf, %ctr : f64
        %d1 = arith.addf %d0, %half : f64
        %d = arith.mulf %d1, %inv : f64
        %kv = func.call @lz_kernel(%d) : (f64) -> f64
        %wp = llvm.getelementptr %w[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        llvm.store %kv, %wp : f64, !llvm.ptr
        %t1 = arith.addf %t, %kv : f64
        scf.yield %t1 : f64
      }
      // Fixed point, the residue on the largest tap.
      %row = arith.muli %i, %k : i64
      %q:3 = scf.for %j = %c0 to %cnt step %c1 iter_args(%sum = %c0, %best = %c0, %bv = %c0) -> (i64, i64, i64) : i64 {
        %wp = llvm.getelementptr %w[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %kv = llvm.load %wp : !llvm.ptr -> f64
        %nv = arith.divf %kv, %tot : f64
        %sv = arith.mulf %nv, %unitf : f64
        %sv1 = arith.addf %sv, %half : f64
        %sv2 = math.floor %sv1 : f64
        %qv = arith.fptosi %sv2 : f64 to i64
        %ci = arith.addi %row, %j : i64
        %cp = llvm.getelementptr %coef[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %q32 = arith.trunci %qv : i64 to i32
        llvm.store %q32, %cp : i32, !llvm.ptr
        %sum1 = arith.addi %sum, %qv : i64
        %more = arith.cmpi sgt, %qv, %bv : i64
        %b1 = arith.select %more, %j, %best : i64
        %bv1 = arith.select %more, %qv, %bv : i64
        scf.yield %sum1, %b1, %bv1 : i64, i64, i64
      }
      %res = arith.subi %unit, %q#0 : i64
      %bi = arith.addi %row, %q#1 : i64
      %bp = llvm.getelementptr %coef[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %old = llvm.load %bp : !llvm.ptr -> i32
      %res32 = arith.trunci %res : i64 to i32
      %new = arith.addi %old, %res32 : i32
      llvm.store %new, %bp : i32, !llvm.ptr
      %spp = llvm.getelementptr %start[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cpp = llvm.getelementptr %count[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %lo, %spp : i64, !llvm.ptr
      llvm.store %cnt, %cpp : i64, !llvm.ptr
    }
    llvm.call @free(%w) : (!llvm.ptr) -> ()
    layout.store %start, %ax, @lz_axis::@start : !llvm.ptr, !llvm.ptr
    layout.store %count, %ax, @lz_axis::@count : !llvm.ptr, !llvm.ptr
    layout.store %coef, %ax, @lz_axis::@coef : !llvm.ptr, !llvm.ptr
    layout.store %k, %ax, @lz_axis::@k : i64, !llvm.ptr
    return %c0 : i64
  }

  // An opaque pixel of three channel sums with LZ_PREC fractional bits
  // (each rounded, clipped to 0..255).
  func.func private @pack(%r: i64, %g: i64, %b: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %opaque = arith.constant 4278190080 : i64
    %prec = layout.constant @LZ_PREC
    %r1 = arith.shrsi %r, %prec : i64
    %g1 = arith.shrsi %g, %prec : i64
    %b1 = arith.shrsi %b, %prec : i64
    %r2 = arith.maxsi %r1, %c0 : i64
    %g2 = arith.maxsi %g1, %c0 : i64
    %b2 = arith.maxsi %b1, %c0 : i64
    %r3 = arith.minsi %r2, %c255 : i64
    %g3 = arith.minsi %g2, %c255 : i64
    %b3 = arith.minsi %b2, %c255 : i64
    %rs = arith.shli %r3, %c16 : i64
    %gs = arith.shli %g3, %c8 : i64
    %v0 = arith.ori %opaque, %rs : i64
    %v1 = arith.ori %v0, %gs : i64
    %v2 = arith.ori %v1, %b3 : i64
    %v = arith.trunci %v2 : i64 to i32
    return %v : i32
  }

  // Taps n of a filter over count samples of src, every stride words
  // from first, weights at wp: the pixel.
  func.func private @taps(%src: !llvm.ptr, %first: i64, %stride: i64, %n: i64, %wp: !llvm.ptr) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %prec = layout.constant @LZ_PREC
    %pm1 = arith.subi %prec, %c1 : i64
    %round = arith.shli %c1, %pm1 : i64
    %acc:3 = scf.for %j = %c0 to %n step %c1 iter_args(%r = %round, %g = %round, %b = %round) -> (i64, i64, i64) : i64 {
      %o = arith.muli %j, %stride : i64
      %si = arith.addi %first, %o : i64
      %sp = llvm.getelementptr %src[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v32 = llvm.load %sp : !llvm.ptr -> i32
      %v = arith.extui %v32 : i32 to i64
      %qp = llvm.getelementptr %wp[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %q32 = llvm.load %qp : !llvm.ptr -> i32
      %q = arith.extsi %q32 : i32 to i64
      %vr0 = arith.shrui %v, %c16 : i64
      %vr = arith.andi %vr0, %c255 : i64
      %vg0 = arith.shrui %v, %c8 : i64
      %vg = arith.andi %vg0, %c255 : i64
      %vb = arith.andi %v, %c255 : i64
      %mr = arith.muli %vr, %q : i64
      %mg = arith.muli %vg, %q : i64
      %mb = arith.muli %vb, %q : i64
      %r1 = arith.addi %r, %mr : i64
      %g1 = arith.addi %g, %mg : i64
      %b1 = arith.addi %b, %mb : i64
      scf.yield %r1, %g1, %b1 : i64, i64, i64
    }
    %px = func.call @pack(%acc#0, %acc#1, %acc#2) : (i64, i64, i64) -> i32
    return %px : i32
  }

  // Intermediate row: source row y filtered horizontally into out (dw
  // words).
  func.func private @hrow(%src: !llvm.ptr, %sw: i64, %y: i64, %out: !llvm.ptr, %dw: i64, %ax: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %start = layout.load %ax, @lz_axis::@start : !llvm.ptr -> !llvm.ptr
    %count = layout.load %ax, @lz_axis::@count : !llvm.ptr -> !llvm.ptr
    %coef = layout.load %ax, @lz_axis::@coef : !llvm.ptr -> !llvm.ptr
    %k = layout.load %ax, @lz_axis::@k : !llvm.ptr -> i64
    %row = arith.muli %y, %sw : i64
    %one = arith.constant 1 : i64
    %rp = llvm.getelementptr %src[%row] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %sv = layout.view %rp sizes(%sw) strides(%one) : memref<?xi32>
    %nk = arith.muli %dw, %k : i64
    %cv = layout.view %coef sizes(%nk) strides(%one) : memref<?xi32>
    scf.for %x = %c0 to %dw step %c1 : i64 {
      %spp = llvm.getelementptr %start[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cpp = llvm.getelementptr %count[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %spp : !llvm.ptr -> i64
      %n = llvm.load %cpp : !llvm.ptr -> i64
      %wi = arith.muli %x, %k : i64
      %px = func.call @htaps(%sv, %s, %n, %cv, %wi) : (memref<?xi32>, i64, i64, memref<?xi32>, i64) -> i32
      %op = llvm.getelementptr %out[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %px, %op : i32, !llvm.ptr
    }
    return
  }

  // One horizontal tap window: the n row words from s weighted by the n
  // coefficients from wi, 8 taps per step (the last step masked; masked
  // lanes load 0 and add nothing): the pixel.
  func.func private @htaps(%row: memref<?xi32>, %s: i64, %n: i64, %coef: memref<?xi32>, %wi: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %pad = arith.constant 0 : i32
    %z = arith.constant dense<0> : vector<8xi32>
    %s8 = arith.constant dense<8> : vector<8xi32>
    %s16 = arith.constant dense<16> : vector<8xi32>
    %m255 = arith.constant dense<255> : vector<8xi32>
    %acc:3 = scf.for %j = %c0 to %n step %c8 iter_args(%r = %z, %g = %z, %b = %z) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>) : i64 {
      %left = arith.subi %n, %j : i64
      %li = arith.index_cast %left : i64 to index
      %mask = vector.create_mask %li : vector<8xi1>
      %si = arith.addi %s, %j : i64
      %ci = arith.addi %wi, %j : i64
      %sii = arith.index_cast %si : i64 to index
      %cii = arith.index_cast %ci : i64 to index
      %v = vector.maskedload %row[%sii], %mask, %z : memref<?xi32>, vector<8xi1>, vector<8xi32> into vector<8xi32>
      %q = vector.maskedload %coef[%cii], %mask, %z : memref<?xi32>, vector<8xi1>, vector<8xi32> into vector<8xi32>
      %vr0 = arith.shrui %v, %s16 : vector<8xi32>
      %vr = arith.andi %vr0, %m255 : vector<8xi32>
      %vg0 = arith.shrui %v, %s8 : vector<8xi32>
      %vg = arith.andi %vg0, %m255 : vector<8xi32>
      %vb = arith.andi %v, %m255 : vector<8xi32>
      %mr = arith.muli %vr, %q : vector<8xi32>
      %mg = arith.muli %vg, %q : vector<8xi32>
      %mb = arith.muli %vb, %q : vector<8xi32>
      %r1 = arith.addi %r, %mr : vector<8xi32>
      %g1 = arith.addi %g, %mg : vector<8xi32>
      %b1 = arith.addi %b, %mb : vector<8xi32>
      scf.yield %r1, %g1, %b1 : vector<8xi32>, vector<8xi32>, vector<8xi32>
    }
    %prec = layout.constant @LZ_PREC
    %pm1 = arith.subi %prec, %c1 : i64
    %round = arith.shli %c1, %pm1 : i64
    %rr = vector.reduction <add>, %acc#0 : vector<8xi32> into i32
    %gr = vector.reduction <add>, %acc#1 : vector<8xi32> into i32
    %br = vector.reduction <add>, %acc#2 : vector<8xi32> into i32
    %r64 = arith.extsi %rr : i32 to i64
    %g64 = arith.extsi %gr : i32 to i64
    %b64 = arith.extsi %br : i32 to i64
    %r2 = arith.addi %r64, %round : i64
    %g2 = arith.addi %g64, %round : i64
    %b2 = arith.addi %b64, %round : i64
    %px = func.call @pack(%r2, %g2, %b2) : (i64, i64, i64) -> i32
    return %px : i32
  }

  // Destination row y: the intermediate rows (dw words each, the first
  // being source row ylo) filtered vertically into out.
  func.func private @vrow(%tmp: !llvm.ptr, %dw: i64, %ylo: i64, %y: i64, %out: !llvm.ptr, %ay: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %start = layout.load %ay, @lz_axis::@start : !llvm.ptr -> !llvm.ptr
    %count = layout.load %ay, @lz_axis::@count : !llvm.ptr -> !llvm.ptr
    %coef = layout.load %ay, @lz_axis::@coef : !llvm.ptr -> !llvm.ptr
    %k = layout.load %ay, @lz_axis::@k : !llvm.ptr -> i64
    %spp = llvm.getelementptr %start[%y] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %cpp = llvm.getelementptr %count[%y] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %s = llvm.load %spp : !llvm.ptr -> i64
    %n = llvm.load %cpp : !llvm.ptr -> i64
    %wi = arith.muli %y, %k : i64
    %wp = llvm.getelementptr %coef[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %r0 = arith.subi %s, %ylo : i64
    %base = arith.muli %r0, %dw : i64
    // 8 destination pixels per step, then the scalar rest.
    %m8 = arith.constant -8 : i64
    %full = arith.andi %dw, %m8 : i64
    %c8 = arith.constant 8 : i64
    %one = arith.constant 1 : i64
    %rows = arith.addi %r0, %n : i64
    %tn = arith.muli %rows, %dw : i64
    %tv = layout.view %tmp sizes(%tn) strides(%one) : memref<?xi32>
    %ov = layout.view %out sizes(%dw) strides(%one) : memref<?xi32>
    scf.for %x = %c0 to %full step %c8 : i64 {
      %first = arith.addi %base, %x : i64
      %r, %g, %b = func.call @vtaps(%tv, %first, %dw, %n, %wp) : (memref<?xi32>, i64, i64, i64, !llvm.ptr) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>)
      %px = func.call @pack8(%r, %g, %b) : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
      %xi = arith.index_cast %x : i64 to index
      vector.store %px, %ov[%xi] : memref<?xi32>, vector<8xi32>
    }
    scf.for %x = %full to %dw step %c1 : i64 {
      %first = arith.addi %base, %x : i64
      %px = func.call @taps(%tmp, %first, %dw, %n, %wp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i32
      %op = llvm.getelementptr %out[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %px, %op : i32, !llvm.ptr
    }
    return
  }

  // The 8 pixels at t[first .. first + 8) filtered by the n taps at wp
  // over rows `stride` words apart: per-channel sums with the rounding
  // half, LZ_PREC fractional bits.
  func.func private @vtaps(%t: memref<?xi32>, %first: i64, %stride: i64, %n: i64, %wp: !llvm.ptr) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %prec = layout.constant @LZ_PREC
    %pm1 = arith.subi %prec, %c1 : i64
    %round64 = arith.shli %c1, %pm1 : i64
    %round = arith.trunci %round64 : i64 to i32
    %rv = vector.broadcast %round : i32 to vector<8xi32>
    %s8 = arith.constant dense<8> : vector<8xi32>
    %s16 = arith.constant dense<16> : vector<8xi32>
    %m255 = arith.constant dense<255> : vector<8xi32>
    %acc:3 = scf.for %j = %c0 to %n step %c1 iter_args(%r = %rv, %g = %rv, %b = %rv) -> (vector<8xi32>, vector<8xi32>, vector<8xi32>) : i64 {
      %o = arith.muli %j, %stride : i64
      %i = arith.addi %first, %o : i64
      %ii = arith.index_cast %i : i64 to index
      %v = vector.load %t[%ii] : memref<?xi32>, vector<8xi32>
      %qp = llvm.getelementptr %wp[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %q = llvm.load %qp : !llvm.ptr -> i32
      %qv = vector.broadcast %q : i32 to vector<8xi32>
      %vr0 = arith.shrui %v, %s16 : vector<8xi32>
      %vr = arith.andi %vr0, %m255 : vector<8xi32>
      %vg0 = arith.shrui %v, %s8 : vector<8xi32>
      %vg = arith.andi %vg0, %m255 : vector<8xi32>
      %vb = arith.andi %v, %m255 : vector<8xi32>
      %mr = arith.muli %vr, %qv : vector<8xi32>
      %mg = arith.muli %vg, %qv : vector<8xi32>
      %mb = arith.muli %vb, %qv : vector<8xi32>
      %r1 = arith.addi %r, %mr : vector<8xi32>
      %g1 = arith.addi %g, %mg : vector<8xi32>
      %b1 = arith.addi %b, %mb : vector<8xi32>
      scf.yield %r1, %g1, %b1 : vector<8xi32>, vector<8xi32>, vector<8xi32>
    }
    return %acc#0, %acc#1, %acc#2 : vector<8xi32>, vector<8xi32>, vector<8xi32>
  }

  // @pack for 8 pixels.
  func.func private @pack8(%r: vector<8xi32>, %g: vector<8xi32>, %b: vector<8xi32>) -> vector<8xi32> {
    %prec64 = layout.constant @LZ_PREC
    %prec = arith.trunci %prec64 : i64 to i32
    %pv = vector.broadcast %prec : i32 to vector<8xi32>
    %z = arith.constant dense<0> : vector<8xi32>
    %m255 = arith.constant dense<255> : vector<8xi32>
    %s8 = arith.constant dense<8> : vector<8xi32>
    %s16 = arith.constant dense<16> : vector<8xi32>
    %opaque = arith.constant dense<-16777216> : vector<8xi32>
    %r1 = arith.shrsi %r, %pv : vector<8xi32>
    %g1 = arith.shrsi %g, %pv : vector<8xi32>
    %b1 = arith.shrsi %b, %pv : vector<8xi32>
    %r2 = arith.maxsi %r1, %z : vector<8xi32>
    %g2 = arith.maxsi %g1, %z : vector<8xi32>
    %b2 = arith.maxsi %b1, %z : vector<8xi32>
    %r3 = arith.minsi %r2, %m255 : vector<8xi32>
    %g3 = arith.minsi %g2, %m255 : vector<8xi32>
    %b3 = arith.minsi %b2, %m255 : vector<8xi32>
    %rs = arith.shli %r3, %s16 : vector<8xi32>
    %gs = arith.shli %g3, %s8 : vector<8xi32>
    %v0 = arith.ori %opaque, %rs : vector<8xi32>
    %v1 = arith.ori %v0, %gs : vector<8xi32>
    %v = arith.ori %v1, %b3 : vector<8xi32>
    return %v : vector<8xi32>
  }

  func.func private @side_ok(%v: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %max = layout.constant @LZ_MAX_SIDE
    %a = arith.cmpi sge, %v, %c1 : i64
    %b = arith.cmpi sle, %v, %max : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  func.func @lanczos_cover(%src: !llvm.ptr, %sw: i64, %sh: i64, %dst: !llvm.ptr, %dw: i64, %dh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %fzero = arith.constant 0.0 : f64
    %z = llvm.mlir.zero : !llvm.ptr
    %o1 = func.call @side_ok(%sw) : (i64) -> i1
    %o2 = func.call @side_ok(%sh) : (i64) -> i1
    %o3 = func.call @side_ok(%dw) : (i64) -> i1
    %o4 = func.call @side_ok(%dh) : (i64) -> i1
    %a0 = arith.andi %o1, %o2 : i1
    %a1 = arith.andi %o3, %o4 : i1
    %ok = arith.andi %a0, %a1 : i1
    cf.cond_br %ok, ^geom, ^out(%einval : i64)
  ^geom:
    // Cover: the destination is relatively wider (dw sh >= dh sw): the
    // widths match, step sw / dw, rows cropped; else the heights match.
    %swf = arith.sitofp %sw : i64 to f64
    %shf = arith.sitofp %sh : i64 to f64
    %dwf = arith.sitofp %dw : i64 to f64
    %dhf = arith.sitofp %dh : i64 to f64
    %a = arith.muli %dw, %sh : i64
    %b = arith.muli %dh, %sw : i64
    %wide = arith.cmpi sge, %a, %b : i64
    %stepw = arith.divf %swf, %dwf : f64
    %steph = arith.divf %shf, %dhf : f64
    %step = arith.select %wide, %stepw, %steph : f64
    %ab = arith.subi %a, %b : i64
    %ba = arith.subi %b, %a : i64
    %abf = arith.sitofp %ab : i64 to f64
    %baf = arith.sitofp %ba : i64 to f64
    %two = arith.constant 2.0 : f64
    %dw2 = arith.mulf %dwf, %two : f64
    %dh2 = arith.mulf %dhf, %two : f64
    // Not wide: x0 = (sw dh - dw sh) / (2 dh); wide: y0 = (sh dw - dh sw) / (2 dw).
    %xo = arith.divf %baf, %dh2 : f64
    %yo = arith.divf %abf, %dw2 : f64
    %x0 = arith.select %wide, %fzero, %xo : f64
    %y0 = arith.select %wide, %yo, %fzero : f64
    %asz = layout.size @lz_axis
    %ax = llvm.alloca %asz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ay = llvm.alloca %asz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ex = func.call @axis_plan(%ax, %dw, %sw, %x0, %step) : (!llvm.ptr, i64, i64, f64, f64) -> i64
    %exok = arith.cmpi eq, %ex, %c0 : i64
    cf.cond_br %exok, ^ploty, ^out(%ex : i64)
  ^ploty:
    %ey = func.call @axis_plan(%ay, %dh, %sh, %y0, %step) : (!llvm.ptr, i64, i64, f64, f64) -> i64
    %eyok = arith.cmpi eq, %ey, %c0 : i64
    cf.cond_br %eyok, ^rows, ^freex(%ey : i64)
  ^rows:
    %ys = layout.load %ay, @lz_axis::@start : !llvm.ptr -> !llvm.ptr
    %yc = layout.load %ay, @lz_axis::@count : !llvm.ptr -> !llvm.ptr
    %ylo = llvm.load %ys : !llvm.ptr -> i64
    %dh1 = arith.subi %dh, %c1 : i64
    %lsp = llvm.getelementptr %ys[%dh1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %lcp = llvm.getelementptr %yc[%dh1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %ls = llvm.load %lsp : !llvm.ptr -> i64
    %lc = llvm.load %lcp : !llvm.ptr -> i64
    %yhi = arith.addi %ls, %lc : i64
    %rows = arith.subi %yhi, %ylo : i64
    %rw = arith.muli %rows, %dw : i64
    %tb = arith.muli %rw, %c4 : i64
    %tmp = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %notmp = llvm.icmp "eq" %tmp, %z : !llvm.ptr
    cf.cond_br %notmp, ^freey(%enomem : i64), ^run
  ^run:
    work.parallel_for %c0 to %rows {
    ^bb0(%r: i64):
      %sy = arith.addi %ylo, %r : i64
      %to = arith.muli %r, %dw : i64
      %tp = llvm.getelementptr %tmp[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      func.call @hrow(%src, %sw, %sy, %tp, %dw, %ax) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
      work.parallel_yield
    }
    work.parallel_for %c0 to %dh {
    ^bb0(%y: i64):
      %do = arith.muli %y, %dw : i64
      %dp = llvm.getelementptr %dst[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      func.call @vrow(%tmp, %dw, %ylo, %y, %dp, %ay) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
      work.parallel_yield
    }
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    cf.br ^freey(%c0 : i64)
  ^freey(%ry: i64):
    func.call @axis_free(%ay) : (!llvm.ptr) -> ()
    cf.br ^freex(%ry : i64)
  ^freex(%rx: i64):
    func.call @axis_free(%ax) : (!llvm.ptr) -> ()
    cf.br ^out(%rx : i64)
  ^out(%e: i64):
    return %e : i64
  }
}
