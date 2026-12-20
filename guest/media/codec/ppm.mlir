// Binary Netpbm images: PGM "P5" (graymap) and PPM "P6" (pixmap) (Netpbm
// pgm(5), ppm(5)).  Header: the magic, then width, height and maxval as
// decimal numbers, each preceded by whitespace (space, TAB, CR, LF, VT, FF)
// and '#' comments running to the end of the line; exactly one whitespace
// byte follows maxval.  Then width * height samples (1 per pixel for P5,
// R G B for P6), row-major, each 1 byte when maxval < 256 else 2 bytes
// big-endian.
//
// ppm_info(buf, len, info) -> 0 | -1
//   info is 5 x i64: [0] width  [1] height  [2] maxval  [3] channels (1 or
//   3)  [4] offset of the sample data.  -1 for another magic, a missing or
//   zero field, a number of more than 9 digits, maxval > 65535 or a header
//   running past len.
// ppm_decode(buf, len, out, cap) -> width * height | -1
//   Writes 0xFFRRGGBB i32 words (gray replicated to R, G, B), samples scaled
//   to 0..255 as round(v * 255 / maxval): through a 256-entry table built
//   once for one-byte samples, by division for two-byte ones.  -1 when ppm_info fails,
//   width * height > cap or the sample data is truncated.
//
// O(len) time, O(1) space.  The samples decode as one work.parallel_for
// over rows (row y reads samples [y w ch, (y + 1) w ch) and writes words
// [y w, (y + 1) w)): O(len) work, O(len / P + w) span.
// Measured (test_ppm_par, 2048x1024 P6, CPUS=1 vs 4) (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR, mean of 2 boots):
// 35.5 / 12.7 ms (2.8x).
module {
  func.func private @b8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @is_space(%c: i64) -> i1 {
    %sp = arith.constant 32 : i64
    %tab = arith.constant 9 : i64
    %cr = arith.constant 13 : i64
    %e1 = arith.cmpi eq, %c, %sp : i64
    // TAB, LF, VT, FF, CR are 9..13.
    %lo = arith.cmpi uge, %c, %tab : i64
    %hi = arith.cmpi ule, %c, %cr : i64
    %ctl = arith.andi %lo, %hi : i1
    %r = arith.ori %e1, %ctl : i1
    return %r : i1
  }

  // Skips whitespace and comments from pos, then reads a decimal number:
  // (value, position after it); value -1 when no digit follows or the
  // number has more than 9 digits.
  func.func private @field(%buf: !llvm.ptr, %len: i64, %pos0: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c57 = arith.constant 57 : i64
    %nl = arith.constant 10 : i64
    %hash = arith.constant 35 : i64
    %cm1 = arith.constant -1 : i64
    // state: position, inside a comment
    %s:2 = scf.while (%p = %pos0, %cmt = %c0) : (i64, i64) -> (i64, i64) {
      %inb = arith.cmpi ult, %p, %len : i64
      %skip = scf.if %inb -> (i1) {
        %c = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
        %in = arith.cmpi ne, %cmt, %c0 : i64
        %sp = func.call @is_space(%c) : (i64) -> i1
        %h = arith.cmpi eq, %c, %hash : i64
        %a = arith.ori %in, %sp : i1
        %b = arith.ori %a, %h : i1
        scf.yield %b : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%skip) %p, %cmt : i64, i64
    } do {
    ^bb0(%p: i64, %cmt: i64):
      %c = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
      %h = arith.cmpi eq, %c, %hash : i64
      %e = arith.cmpi eq, %c, %nl : i64
      %in = arith.cmpi ne, %cmt, %c0 : i64
      // A comment starts at '#' and ends after LF.
      %inside = arith.select %e, %c0, %c1 : i64
      %start = arith.select %h, %c1, %c0 : i64
      %nc = arith.select %in, %inside, %start : i64
      %p1 = arith.addi %p, %c1 : i64
      scf.yield %p1, %nc : i64, i64
    }
    // digits: position, value, count
    %d:3 = scf.while (%p = %s#0, %v = %c0, %n = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %inb = arith.cmpi ult, %p, %len : i64
      %dig = scf.if %inb -> (i1) {
        %c = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
        %lo = arith.cmpi uge, %c, %c48 : i64
        %hi = arith.cmpi ule, %c, %c57 : i64
        %x = arith.andi %lo, %hi : i1
        scf.yield %x : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%dig) %p, %v, %n : i64, i64, i64
    } do {
    ^bb0(%p: i64, %v: i64, %n: i64):
      %c = func.call @b8(%buf, %p) : (!llvm.ptr, i64) -> i64
      %dv = arith.subi %c, %c48 : i64
      %v10 = arith.muli %v, %c10 : i64
      %nv = arith.addi %v10, %dv : i64
      %p1 = arith.addi %p, %c1 : i64
      %n1 = arith.addi %n, %c1 : i64
      scf.yield %p1, %nv, %n1 : i64, i64, i64
    }
    %some = arith.cmpi ugt, %d#2, %c0 : i64
    %few = arith.cmpi ule, %d#2, %c9 : i64
    %ok = arith.andi %some, %few : i1
    %val = arith.select %ok, %d#1, %cm1 : i64
    return %val, %d#0 : i64, i64
  }

  func.func @ppm_info(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cP = arith.constant 80 : i64
    %c5ch = arith.constant 53 : i64
    %c6ch = arith.constant 54 : i64
    %max = arith.constant 65535 : i64
    %cm1 = arith.constant -1 : i64
    %long = arith.cmpi uge, %len, %c3 : i64
    cf.cond_br %long, ^magic, ^bad
  ^magic:
    %m0 = func.call @b8(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %m1 = func.call @b8(%buf, %c1) : (!llvm.ptr, i64) -> i64
    %isp = arith.cmpi eq, %m0, %cP : i64
    %is5 = arith.cmpi eq, %m1, %c5ch : i64
    %is6 = arith.cmpi eq, %m1, %c6ch : i64
    %kind = arith.ori %is5, %is6 : i1
    %ok = arith.andi %isp, %kind : i1
    cf.cond_br %ok, ^fields, ^bad
  ^fields:
    %w:2 = func.call @field(%buf, %len, %c2) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %h:2 = func.call @field(%buf, %len, %w#1) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %mv:2 = func.call @field(%buf, %len, %h#1) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %wok = arith.cmpi sgt, %w#0, %c0 : i64
    %hok = arith.cmpi sgt, %h#0, %c0 : i64
    %mok0 = arith.cmpi sgt, %mv#0, %c0 : i64
    %mok1 = arith.cmpi sle, %mv#0, %max : i64
    // One whitespace byte after maxval.
    %sep_in = arith.cmpi ult, %mv#1, %len : i64
    %a0 = arith.andi %wok, %hok : i1
    %a1 = arith.andi %a0, %mok0 : i1
    %a2 = arith.andi %a1, %mok1 : i1
    %a3 = arith.andi %a2, %sep_in : i1
    cf.cond_br %a3, ^sep, ^bad
  ^sep:
    %sc = func.call @b8(%buf, %mv#1) : (!llvm.ptr, i64) -> i64
    %sp = func.call @is_space(%sc) : (i64) -> i1
    cf.cond_br %sp, ^store, ^bad
  ^store:
    %data = arith.addi %mv#1, %c1 : i64
    %ch = arith.select %is5, %c1, %c3 : i64
    %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p4 = llvm.getelementptr %info[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w#0, %info : i64, !llvm.ptr
    llvm.store %h#0, %p1 : i64, !llvm.ptr
    llvm.store %mv#0, %p2 : i64, !llvm.ptr
    llvm.store %ch, %p3 : i64, !llvm.ptr
    llvm.store %data, %p4 : i64, !llvm.ptr
    return %c0 : i64
  ^bad:
    return %cm1 : i64
  }

  // Sample k (0-based, in samples) scaled to 0..255.
  func.func private @sample(%buf: !llvm.ptr, %data: i64, %k: i64, %bytes: i64, %maxval: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %off0 = arith.muli %k, %bytes : i64
    %off = arith.addi %data, %off0 : i64
    %wide = arith.cmpi eq, %bytes, %c2 : i64
    %v = scf.if %wide -> (i64) {
      %hi = func.call @b8(%buf, %off) : (!llvm.ptr, i64) -> i64
      %o1 = arith.addi %off, %c1 : i64
      %lo = func.call @b8(%buf, %o1) : (!llvm.ptr, i64) -> i64
      %hs = arith.shli %hi, %c8 : i64
      %x = arith.ori %hs, %lo : i64
      scf.yield %x : i64
    } else {
      %x = func.call @b8(%buf, %off) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    // Samples above maxval saturate.
    %vc = arith.minui %v, %maxval : i64
    %num = arith.muli %vc, %c255 : i64
    %half = arith.shrui %maxval, %c1 : i64
    %nh = arith.addi %num, %half : i64
    %r = arith.divui %nh, %maxval : i64
    return %r : i64
  }

  // lut[src[k]].
  func.func private @lut8(%lut: !llvm.ptr, %src: !llvm.ptr, %k: i64) -> i64 {
    %sp = llvm.getelementptr %src[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s8 = llvm.load %sp : !llvm.ptr -> i8
    %si = arith.extui %s8 : i8 to i64
    %lp = llvm.getelementptr %lut[%si] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v8 = llvm.load %lp : !llvm.ptr -> i8
    %v = arith.extui %v8 : i8 to i64
    return %v : i64
  }

  // Word i of out: 0xFF000000 | rgb.
  func.func private @put(%out: !llvm.ptr, %i: i64, %rgb: i64) {
    %opaque = arith.constant 4278190080 : i64
    %o = arith.ori %rgb, %opaque : i64
    %o32 = arith.trunci %o : i64 to i32
    %pp = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    llvm.store %o32, %pp : i32, !llvm.ptr
    return
  }

  func.func @ppm_decode(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %info = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %ri = func.call @ppm_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %iok = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %iok, ^size, ^bad
  ^size:
    %w = llvm.load %info : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %h = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %maxval = llvm.load %p2 : !llvm.ptr -> i64
    %p3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %ch = llvm.load %p3 : !llvm.ptr -> i64
    %p4 = llvm.getelementptr %info[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %data = llvm.load %p4 : !llvm.ptr -> i64
    %n = arith.muli %w, %h : i64
    %wide = arith.cmpi ugt, %maxval, %c255 : i64
    %bytes = arith.select %wide, %c2, %c1 : i64
    %ns = arith.muli %n, %ch : i64
    %nb = arith.muli %ns, %bytes : i64
    %avail = arith.subi %len, %data : i64
    %fits = arith.cmpi ule, %nb, %avail : i64
    %room = arith.cmpi ule, %n, %cap : i64
    %ok = arith.andi %fits, %room : i1
    cf.cond_br %ok, ^decode, ^bad
  ^decode:
    %gray = arith.cmpi eq, %ch, %c1 : i64
    // One-byte samples: their 256 scaled values once (identity for maxval
    // 255), so a sample costs a table load instead of a division.
    %c256 = arith.constant 256 : i64
    %lut = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %narrow = arith.cmpi eq, %bytes, %c1 : i64
    scf.if %narrow {
      scf.for %v = %c0 to %c256 step %c1 : i64 {
        %vc = arith.minui %v, %maxval : i64
        %num = arith.muli %vc, %c255 : i64
        %half = arith.shrui %maxval, %c1 : i64
        %nh = arith.addi %num, %half : i64
        %q = arith.divui %nh, %maxval : i64
        %q8 = arith.trunci %q : i64 to i8
        %lp = llvm.getelementptr %lut[%v] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %q8, %lp : i8, !llvm.ptr
      }
    }
    // Rows are independent: one work.parallel_for over them.
    work.parallel_for %c0 to %h {
    ^bb0(%y: i64):
    %row = arith.muli %y, %w : i64
    %rend = arith.addi %row, %w : i64
    scf.if %narrow {
      %src = llvm.getelementptr %buf[%data] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %gray {
        scf.for %i = %row to %rend step %c1 : i64 {
          %g = func.call @lut8(%lut, %src, %i) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %g8 = arith.shli %g, %c8 : i64
          %g16 = arith.shli %g, %c16 : i64
          %a = arith.ori %g, %g8 : i64
          %b = arith.ori %a, %g16 : i64
          func.call @put(%out, %i, %b) : (!llvm.ptr, i64, i64) -> ()
        }
      } else {
        scf.for %i = %row to %rend step %c1 : i64 {
          %k0 = arith.muli %i, %c3 : i64
          %k1 = arith.addi %k0, %c1 : i64
          %k2 = arith.addi %k0, %c2 : i64
          %r = func.call @lut8(%lut, %src, %k0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %g = func.call @lut8(%lut, %src, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %b = func.call @lut8(%lut, %src, %k2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %rs = arith.shli %r, %c16 : i64
          %gs = arith.shli %g, %c8 : i64
          %rg = arith.ori %rs, %gs : i64
          %rgb = arith.ori %rg, %b : i64
          func.call @put(%out, %i, %rgb) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    } else {
      scf.for %i = %row to %rend step %c1 : i64 {
        %k0 = arith.muli %i, %ch : i64
        %r = func.call @sample(%buf, %data, %k0, %bytes, %maxval) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %v = scf.if %gray -> (i64) {
          %g8 = arith.shli %r, %c8 : i64
          %g16 = arith.shli %r, %c16 : i64
          %a = arith.ori %r, %g8 : i64
          %b = arith.ori %a, %g16 : i64
          scf.yield %b : i64
        } else {
          %k1 = arith.addi %k0, %c1 : i64
          %k2 = arith.addi %k0, %c2 : i64
          %g = func.call @sample(%buf, %data, %k1, %bytes, %maxval) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %b = func.call @sample(%buf, %data, %k2, %bytes, %maxval) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %rs = arith.shli %r, %c16 : i64
          %gs = arith.shli %g, %c8 : i64
          %rg = arith.ori %rs, %gs : i64
          %rgb = arith.ori %rg, %b : i64
          scf.yield %rgb : i64
        }
        func.call @put(%out, %i, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    work.parallel_yield
    }
    return %n : i64
  ^bad:
    return %cm1 : i64
  }
}
