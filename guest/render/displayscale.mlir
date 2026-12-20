// The display's integer scale (render/compositor.mlir compositor_scale;
// docs/DESIGN.md: every size is logical pixels times the scale).
//
// The boot argument display.scale=N (N in 1..COMP_SCALE_MAX) sets it;
// otherwise it comes from the display's EDID (VESA E-EDID 1.4) by GNOME
// mutter's automatic choice (src/backends/meta-monitor.c calculate_scale,
// mutter 50, restricted to integer scales as with its NO_FRAC
// constraint): the physical size from the first detailed timing
// descriptor (bytes 54..71: active pixels and image size in mm; without
// one, bytes 21..22 in cm with the display's current size in pixels);
// a size that is really an aspect ratio (1600 x 900, 1600 x 1000, 160 x
// 90, 160 x 100, 16 x 9, 16 x 10 mm: meta_monitor_has_aspect_as_size),
// a zero size or no valid EDID gives 1; else the diagonal d in inches
// picks the target density (135 dpi below 20 inches, where the user sits
// close: laptops; 110 dpi from 20 inches on: desktop monitors; mutter's
// UI_SCALE_MOBILE_TARGET_DPI / _LARGE_), and the scale is the integer s
// in 1..COMP_SCALE_MAX nearest to dpi / target - 1/8 among those leaving
// a logical area (w / s) (h / s) of at least 600 x 600 pixels
// (MINIMUM_LOGICAL_AREA; 1 when none does).  QEMU's EDID (100 dpi at the
// preferred mode) gives 1; a 15.6-inch 3840 x 2160 panel gives 2.
// KDE's KScreen and Hyprland's auto scale use the same density approach
// with other thresholds; mutter's is the documented, tested one.
//
//   display_scale(edid, len, w, h) -> 1..COMP_SCALE_MAX   for the EDID's
//       len bytes and a w x h display
//   display_scale_arg(v, n) -> 1..COMP_SCALE_MAX, or 0 when the n bytes
//       at v are not one digit in that range
// O(1), pure.
module {
  // Byte i of p as i64.
  func.func private @byte(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  // Whether (w, h) mm is an aspect ratio rather than a size: 16 m x 9 m
  // or 16 m x 10 m for m in {1, 10, 100}.
  func.func private @aspect(%w: i64, %h: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %false = arith.constant false
    %r:2 = scf.for %k = %c0 to %c3 step %c1 iter_args(%acc = %false, %m = %c1) -> (i1, i64) : i64 {
      %aw = arith.muli %c16, %m : i64
      %ah9 = arith.muli %c9, %m : i64
      %ah10 = arith.muli %c10, %m : i64
      %qw = arith.cmpi eq, %w, %aw : i64
      %q9 = arith.cmpi eq, %h, %ah9 : i64
      %q10 = arith.cmpi eq, %h, %ah10 : i64
      %qh = arith.ori %q9, %q10 : i1
      %hit = arith.andi %qw, %qh : i1
      %a1 = arith.ori %acc, %hit : i1
      %m10 = arith.muli %m, %c10 : i64
      scf.yield %a1, %m10 : i1, i64
    }
    return %r#0 : i1
  }

  // The scale for a display of wpx x hpx pixels on wmm x hmm mm, shown
  // at dw x dh pixels (header).
  func.func private @scale_for(%wpx: i64, %hpx: i64, %wmm: i64, %hmm: i64, %dw: i64, %dh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %area = arith.constant 360000 : i64
    %max = layout.constant @COMP_SCALE_MAX
    %w0 = arith.cmpi sgt, %wmm, %c0 : i64
    %h0 = arith.cmpi sgt, %hmm, %c0 : i64
    %sized = arith.andi %w0, %h0 : i1
    %asp = func.call @aspect(%wmm, %hmm) : (i64, i64) -> i1
    %true = arith.constant true
    %real = arith.xori %asp, %true : i1
    %ok = arith.andi %sized, %real : i1
    cf.cond_br %ok, ^dpi, ^one
  ^one:
    return %c1 : i64
  ^dpi:
    %fwm = arith.sitofp %wmm : i64 to f64
    %fhm = arith.sitofp %hmm : i64 to f64
    %fwp = arith.sitofp %wpx : i64 to f64
    %fhp = arith.sitofp %hpx : i64 to f64
    %mm2a = arith.mulf %fwm, %fwm : f64
    %mm2b = arith.mulf %fhm, %fhm : f64
    %mm2 = arith.addf %mm2a, %mm2b : f64
    %dmm = math.sqrt %mm2 : f64
    %inch = arith.constant 25.4 : f64
    %din = arith.divf %dmm, %inch : f64
    %px2a = arith.mulf %fwp, %fwp : f64
    %px2b = arith.mulf %fhp, %fhp : f64
    %px2 = arith.addf %px2a, %px2b : f64
    %dpx = math.sqrt %px2 : f64
    %dpi = arith.divf %dpx, %din : f64
    %large = arith.constant 20.0 : f64
    %mobile = arith.constant 135.0 : f64
    %desk = arith.constant 110.0 : f64
    %big = arith.cmpf oge, %din, %large : f64
    %target = arith.select %big, %desk, %mobile : f64
    %q = arith.divf %dpi, %target : f64
    %eighth = arith.constant 0.125 : f64
    %perfect = arith.subf %q, %eighth : f64
    %maxp = arith.addi %max, %c1 : i64
    %inf = arith.constant 1.0e300 : f64
    %best:2 = scf.for %s = %c1 to %maxp step %c1 iter_args(%bs = %c0, %be = %inf) -> (i64, f64) : i64 {
      %lw = arith.divsi %dw, %s : i64
      %lh = arith.divsi %dh, %s : i64
      %la = arith.muli %lw, %lh : i64
      %fits = arith.cmpi sge, %la, %area : i64
      %fs = arith.sitofp %s : i64 to f64
      %d = arith.subf %fs, %perfect : f64
      %ad = math.absf %d : f64
      %closer = arith.cmpf olt, %ad, %be : f64
      %take = arith.andi %fits, %closer : i1
      %ns = arith.select %take, %s, %bs : i64
      %ne = arith.select %take, %ad, %be : f64
      scf.yield %ns, %ne : i64, f64
    }
    %none = arith.cmpi eq, %best#0, %c0 : i64
    %r = arith.select %none, %c1, %best#0 : i64
    return %r : i64
  }

  func.func @display_scale(%e: !llvm.ptr, %len: i64, %dw: i64, %dh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c240 = arith.constant 240 : i64
    %c15 = arith.constant 15 : i64
    %long = arith.cmpi sge, %len, %c128 : i64
    cf.cond_br %long, ^header, ^one
  ^header:
    // 00 FF FF FF FF FF FF 00.
    %hdr = scf.for %i = %c0 to %c8 step %c1 iter_args(%ok = %long) -> (i1) : i64 {
      %b = func.call @byte(%e, %i) : (!llvm.ptr, i64) -> i64
      %edge0 = arith.cmpi eq, %i, %c0 : i64
      %edge7 = arith.cmpi eq, %i, %c7 : i64
      %edge = arith.ori %edge0, %edge7 : i1
      %want = arith.select %edge, %c0, %c255 : i64
      %same = arith.cmpi eq, %b, %want : i64
      %ok1 = arith.andi %ok, %same : i1
      scf.yield %ok1 : i1
    }
    cf.cond_br %hdr, ^dtd, ^one
  ^dtd:
    %c54 = arith.constant 54 : i64
    %c55 = arith.constant 55 : i64
    %clk0 = func.call @byte(%e, %c54) : (!llvm.ptr, i64) -> i64
    %clk1 = func.call @byte(%e, %c55) : (!llvm.ptr, i64) -> i64
    %clk = arith.ori %clk0, %clk1 : i64
    %timing = arith.cmpi ne, %clk, %c0 : i64
    %c56 = arith.constant 56 : i64
    %c58 = arith.constant 58 : i64
    %c59 = arith.constant 59 : i64
    %c61 = arith.constant 61 : i64
    %c66 = arith.constant 66 : i64
    %c67 = arith.constant 67 : i64
    %c68 = arith.constant 68 : i64
    %b56 = func.call @byte(%e, %c56) : (!llvm.ptr, i64) -> i64
    %b58 = func.call @byte(%e, %c58) : (!llvm.ptr, i64) -> i64
    %b59 = func.call @byte(%e, %c59) : (!llvm.ptr, i64) -> i64
    %b61 = func.call @byte(%e, %c61) : (!llvm.ptr, i64) -> i64
    %b66 = func.call @byte(%e, %c66) : (!llvm.ptr, i64) -> i64
    %b67 = func.call @byte(%e, %c67) : (!llvm.ptr, i64) -> i64
    %b68 = func.call @byte(%e, %c68) : (!llvm.ptr, i64) -> i64
    %h58 = arith.andi %b58, %c240 : i64
    %h58s = arith.shli %h58, %c4 : i64
    %hpx = arith.ori %b56, %h58s : i64
    %h61 = arith.andi %b61, %c240 : i64
    %h61s = arith.shli %h61, %c4 : i64
    %vpx = arith.ori %b59, %h61s : i64
    %h68 = arith.andi %b68, %c240 : i64
    %h68s = arith.shli %h68, %c4 : i64
    %hmm = arith.ori %b66, %h68s : i64
    %l68 = arith.andi %b68, %c15 : i64
    %l68s = arith.shli %l68, %c8 : i64
    %vmm = arith.ori %b67, %l68s : i64
    %p0 = arith.cmpi ne, %hpx, %c0 : i64
    %p1 = arith.cmpi ne, %vpx, %c0 : i64
    %p2 = arith.cmpi ne, %hmm, %c0 : i64
    %p3 = arith.cmpi ne, %vmm, %c0 : i64
    %pa = arith.andi %p0, %p1 : i1
    %pb = arith.andi %p2, %p3 : i1
    %pab = arith.andi %pa, %pb : i1
    %use = arith.andi %timing, %pab : i1
    cf.cond_br %use, ^scale(%hpx, %vpx, %hmm, %vmm : i64, i64, i64, i64), ^basic
  ^basic:
    // Bytes 21, 22: the image size in cm, at the display's size.
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %wcm = func.call @byte(%e, %c21) : (!llvm.ptr, i64) -> i64
    %hcm = func.call @byte(%e, %c22) : (!llvm.ptr, i64) -> i64
    %wmm = arith.muli %wcm, %c10 : i64
    %hmmb = arith.muli %hcm, %c10 : i64
    cf.br ^scale(%dw, %dh, %wmm, %hmmb : i64, i64, i64, i64)
  ^scale(%sw: i64, %sh: i64, %smw: i64, %smh: i64):
    %s = func.call @scale_for(%sw, %sh, %smw, %smh, %dw, %dh) : (i64, i64, i64, i64, i64, i64) -> i64
    return %s : i64
  ^one:
    return %c1 : i64
  }

  func.func @display_scale_arg(%v: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c48 = arith.constant 48 : i64
    %max = layout.constant @COMP_SCALE_MAX
    %one = arith.cmpi eq, %n, %c1 : i64
    cf.cond_br %one, ^digit, ^none
  ^digit:
    %b = func.call @byte(%v, %c0) : (!llvm.ptr, i64) -> i64
    %d = arith.subi %b, %c48 : i64
    %lo = arith.cmpi sge, %d, %c1 : i64
    %hi = arith.cmpi sle, %d, %max : i64
    %ok = arith.andi %lo, %hi : i1
    %r = arith.select %ok, %d, %c0 : i64
    return %r : i64
  ^none:
    return %c0 : i64
  }
}
