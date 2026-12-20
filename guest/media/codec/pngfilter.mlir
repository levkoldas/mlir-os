// PNG scanline filters (W3C PNG Specification, 3rd ed., section 9
// "Filtering", filter method 0).
//
// png_unfilter(type, row, prev, n, bpp) reconstructs one scanline of n
// bytes in place: row[i] += predictor (mod 256), where for filter type
//   0 None: 0      1 Sub: a      2 Up: b      3 Average: (a + b) >> 1
//   4 Paeth: whichever of a, b, c is nearest to a + b - c (ties a, b, c)
// with a = row[i - bpp] (already reconstructed) and c = prev[i - bpp] (0
// for i < bpp), b = prev[i].  prev is the reconstructed previous scanline
// (all zero for the first); it must not overlap row.  Returns 0, or -1
// for a filter type above 4 (row untouched).
//
// png_filter(type, cur, prev, out, n, bpp) writes the encoder's inverse
// (pngenc.mlir): out[i] = cur[i] - predictor (mod 256) with a = cur[i -
// bpp], b = prev[i], c = prev[i - bpp] of the unfiltered scanlines (type
// 0..4; out overlaps neither).  png_filter_cost(type, cur, prev, n, bpp)
// -> the sum of those residuals as signed bytes, |r| = min(r, 256 - r),
// without writing them: the minimum-sum-of-absolute-differences heuristic
// of section 12.8 and libpng's png_write_find_filter, so the encoder costs
// the five filters read-only and writes only the chosen one.
//
// Each type has its own loop (libpng's per-filter row functions, libspng,
// zune-png): the first bpp bytes, whose left neighbours are 0, are peeled,
// so the loops carry no per-byte branch and compute only their own
// predictor.  Up, and every filter and cost loop of the encoder, have no
// dependence between bytes, so they vectorise.  Sub, Average and Paeth
// unfiltering is a recurrence at distance bpp; for bpp 4 (RGBA8, GA16) it
// runs one pixel per step in vector<4xi8> / vector<4xi16> lanes (libpng's
// intel/filter_sse2_intrinsics.c: Average as (a & b) + ((a ^ b) >> 1), the
// floor average without widening; Paeth's three distances |b - c|,
// |a - c|, |a + b - 2c| in 16-bit lanes).
// O(n) time, O(1) space each.
module {
  // Paeth predictor (section 9.4): nearest of a, b, c to p = a + b - c,
  // as |p - a| = |b - c|, |p - b| = |a - c|, |p - c| = |a + b - 2c|.
  func.func private @paeth(%a: i32, %b: i32, %c: i32) -> i32 {
    %bc = arith.subi %b, %c : i32
    %ac = arith.subi %a, %c : i32
    %abc = arith.addi %bc, %ac : i32
    %pa = math.absi %bc : i32
    %pb = math.absi %ac : i32
    %pc = math.absi %abc : i32
    %a_le_b = arith.cmpi ule, %pa, %pb : i32
    %a_le_c = arith.cmpi ule, %pa, %pc : i32
    %b_le_c = arith.cmpi ule, %pb, %pc : i32
    %pick_a = arith.andi %a_le_b, %a_le_c : i1
    %bcv = arith.select %b_le_c, %b, %c : i32
    %r = arith.select %pick_a, %a, %bcv : i32
    return %r : i32
  }

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i32 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i32
    return %r : i32
  }

  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i32) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i32 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }

  // The 4-byte pixel at p + i as lanes.
  func.func private @px4(%p: !llvm.ptr, %i: i64) -> vector<4xi8> {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> vector<4xi8>
    return %v : vector<4xi8>
  }

  func.func private @st4(%p: !llvm.ptr, %i: i64, %v: vector<4xi8>) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %v, %q {alignment = 1 : i64} : vector<4xi8>, !llvm.ptr
    return
  }

  // Sub, Average or Paeth (type 1, 3, 4) of a bpp-4 scanline: one pixel
  // per step, the reconstructed left pixel carried in lanes.
  func.func private @unfilter4(%type: i64, %row: !llvm.ptr, %prev: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %one8 = arith.constant dense<1> : vector<4xi8>
    %zero16 = arith.constant dense<0> : vector<4xi16>
    %zero8 = arith.constant dense<0> : vector<4xi8>
    %np = arith.subi %n, %c3 : i64
    cf.switch %type : i64, [
      default: ^sub,
      3: ^avg,
      4: ^paeth
    ]
  ^sub:
    %s = scf.for %i = %c0 to %np step %c4 iter_args(%a = %zero8) -> (vector<4xi8>) : i64 {
      %x = func.call @px4(%row, %i) : (!llvm.ptr, i64) -> vector<4xi8>
      %v = arith.addi %x, %a : vector<4xi8>
      func.call @st4(%row, %i, %v) : (!llvm.ptr, i64, vector<4xi8>) -> ()
      scf.yield %v : vector<4xi8>
    }
    return
  ^avg:
    %g = scf.for %i = %c0 to %np step %c4 iter_args(%a = %zero8) -> (vector<4xi8>) : i64 {
      %x = func.call @px4(%row, %i) : (!llvm.ptr, i64) -> vector<4xi8>
      %b = func.call @px4(%prev, %i) : (!llvm.ptr, i64) -> vector<4xi8>
      %and = arith.andi %a, %b : vector<4xi8>
      %xor = arith.xori %a, %b : vector<4xi8>
      %half = arith.shrui %xor, %one8 : vector<4xi8>
      %avg = arith.addi %and, %half : vector<4xi8>
      %v = arith.addi %x, %avg : vector<4xi8>
      func.call @st4(%row, %i, %v) : (!llvm.ptr, i64, vector<4xi8>) -> ()
      scf.yield %v : vector<4xi8>
    }
    return
  ^paeth:
    %pr:2 = scf.for %i = %c0 to %np step %c4 iter_args(%a8 = %zero8, %c8 = %zero8) -> (vector<4xi8>, vector<4xi8>) : i64 {
      %x = func.call @px4(%row, %i) : (!llvm.ptr, i64) -> vector<4xi8>
      %b8 = func.call @px4(%prev, %i) : (!llvm.ptr, i64) -> vector<4xi8>
      %a = arith.extui %a8 : vector<4xi8> to vector<4xi16>
      %b = arith.extui %b8 : vector<4xi8> to vector<4xi16>
      %c = arith.extui %c8 : vector<4xi8> to vector<4xi16>
      %bc = arith.subi %b, %c : vector<4xi16>
      %ac = arith.subi %a, %c : vector<4xi16>
      %abc = arith.addi %bc, %ac : vector<4xi16>
      %pa = math.absi %bc : vector<4xi16>
      %pb = math.absi %ac : vector<4xi16>
      %pc = math.absi %abc : vector<4xi16>
      %a_le_b = arith.cmpi ule, %pa, %pb : vector<4xi16>
      %a_le_c = arith.cmpi ule, %pa, %pc : vector<4xi16>
      %b_le_c = arith.cmpi ule, %pb, %pc : vector<4xi16>
      %pick_a = arith.andi %a_le_b, %a_le_c : vector<4xi1>
      %bcv = arith.select %b_le_c, %b8, %c8 : vector<4xi1>, vector<4xi8>
      %pred = arith.select %pick_a, %a8, %bcv : vector<4xi1>, vector<4xi8>
      %v = arith.addi %x, %pred : vector<4xi8>
      func.call @st4(%row, %i, %v) : (!llvm.ptr, i64, vector<4xi8>) -> ()
      scf.yield %v, %b8 : vector<4xi8>, vector<4xi8>
    }
    return
  }

  func.func @png_unfilter(%type: i64, %row: !llvm.ptr, %prev: !llvm.ptr, %n: i64, %bpp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %one = arith.constant 1 : i32
    %cm1 = arith.constant -1 : i64
    %head = arith.minui %bpp, %n : i64
    %is4 = arith.cmpi eq, %bpp, %c4 : i64
    %rem = arith.remui %n, %c4 : i64
    %whole = arith.cmpi eq, %rem, %c0 : i64
    %vec = arith.andi %is4, %whole : i1
    cf.switch %type : i64, [
      default: ^bad,
      0: ^ok,
      1: ^sub,
      2: ^up,
      3: ^avg,
      4: ^paeth
    ]
  ^sub:
    cf.cond_br %vec, ^vec4, ^sub_s
  ^sub_s:
    scf.for %i = %bpp to %n step %c1 : i64 {
      %l = arith.subi %i, %bpp : i64
      %a = func.call @ld(%row, %l) : (!llvm.ptr, i64) -> i32
      %x = func.call @ld(%row, %i) : (!llvm.ptr, i64) -> i32
      %v = arith.addi %x, %a : i32
      func.call @st(%row, %i, %v) : (!llvm.ptr, i64, i32) -> ()
    }
    cf.br ^ok
  ^up:
    scf.for %i = %c0 to %n step %c1 : i64 {
      %b = func.call @ld(%prev, %i) : (!llvm.ptr, i64) -> i32
      %x = func.call @ld(%row, %i) : (!llvm.ptr, i64) -> i32
      %v = arith.addi %x, %b : i32
      func.call @st(%row, %i, %v) : (!llvm.ptr, i64, i32) -> ()
    }
    cf.br ^ok
  ^avg:
    cf.cond_br %vec, ^vec4, ^avg_s
  ^avg_s:
    scf.for %i = %c0 to %head step %c1 : i64 {
      %b = func.call @ld(%prev, %i) : (!llvm.ptr, i64) -> i32
      %x = func.call @ld(%row, %i) : (!llvm.ptr, i64) -> i32
      %h = arith.shrui %b, %one : i32
      %v = arith.addi %x, %h : i32
      func.call @st(%row, %i, %v) : (!llvm.ptr, i64, i32) -> ()
    }
    scf.for %i = %bpp to %n step %c1 : i64 {
      %l = arith.subi %i, %bpp : i64
      %a = func.call @ld(%row, %l) : (!llvm.ptr, i64) -> i32
      %b = func.call @ld(%prev, %i) : (!llvm.ptr, i64) -> i32
      %x = func.call @ld(%row, %i) : (!llvm.ptr, i64) -> i32
      %s = arith.addi %a, %b : i32
      %h = arith.shrui %s, %one : i32
      %v = arith.addi %x, %h : i32
      func.call @st(%row, %i, %v) : (!llvm.ptr, i64, i32) -> ()
    }
    cf.br ^ok
  ^paeth:
    cf.cond_br %vec, ^vec4, ^paeth_s
  ^paeth_s:
    // Left of the row: a = c = 0, so the predictor is b.
    scf.for %i = %c0 to %head step %c1 : i64 {
      %b = func.call @ld(%prev, %i) : (!llvm.ptr, i64) -> i32
      %x = func.call @ld(%row, %i) : (!llvm.ptr, i64) -> i32
      %v = arith.addi %x, %b : i32
      func.call @st(%row, %i, %v) : (!llvm.ptr, i64, i32) -> ()
    }
    scf.for %i = %bpp to %n step %c1 : i64 {
      %l = arith.subi %i, %bpp : i64
      %a = func.call @ld(%row, %l) : (!llvm.ptr, i64) -> i32
      %b = func.call @ld(%prev, %i) : (!llvm.ptr, i64) -> i32
      %c = func.call @ld(%prev, %l) : (!llvm.ptr, i64) -> i32
      %x = func.call @ld(%row, %i) : (!llvm.ptr, i64) -> i32
      %p = func.call @paeth(%a, %b, %c) : (i32, i32, i32) -> i32
      %v = arith.addi %x, %p : i32
      func.call @st(%row, %i, %v) : (!llvm.ptr, i64, i32) -> ()
    }
    cf.br ^ok
  ^vec4:
    func.call @unfilter4(%type, %row, %prev, %n) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^ok
  ^ok:
    return %c0 : i64
  ^bad:
    return %cm1 : i64
  }

  // The predictor of filter type t at byte i >= bpp (body) of cur over prev.
  func.func private @pred(%t: i64, %cur: !llvm.ptr, %prev: !llvm.ptr, %i: i64, %bpp: i64) -> i32 {
    %c0 = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %l = arith.subi %i, %bpp : i64
    %a = func.call @ld(%cur, %l) : (!llvm.ptr, i64) -> i32
    %b = func.call @ld(%prev, %i) : (!llvm.ptr, i64) -> i32
    %c = func.call @ld(%prev, %l) : (!llvm.ptr, i64) -> i32
    %s = arith.addi %a, %b : i32
    %h = arith.shrui %s, %one : i32
    %p = func.call @paeth(%a, %b, %c) : (i32, i32, i32) -> i32
    %ti = arith.index_cast %t : i64 to index
    %r = scf.index_switch %ti -> i32
    case 1 {
      scf.yield %a : i32
    }
    case 2 {
      scf.yield %b : i32
    }
    case 3 {
      scf.yield %h : i32
    }
    case 4 {
      scf.yield %p : i32
    }
    default {
      scf.yield %c0 : i32
    }
    return %r : i32
  }

  // The predictor of filter type t at byte i < bpp (head: a = c = 0).
  func.func private @pred_head(%t: i64, %prev: !llvm.ptr, %i: i64) -> i32 {
    %c0 = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %b = func.call @ld(%prev, %i) : (!llvm.ptr, i64) -> i32
    %h = arith.shrui %b, %one : i32
    %ti = arith.index_cast %t : i64 to index
    %r = scf.index_switch %ti -> i32
    case 2 {
      scf.yield %b : i32
    }
    case 3 {
      scf.yield %h : i32
    }
    case 4 {
      scf.yield %b : i32
    }
    default {
      scf.yield %c0 : i32
    }
    return %r : i32
  }

  // |r| of a residual byte read as a signed byte.
  func.func private @mag(%x: i32, %p: i32) -> i64 {
    %c128 = arith.constant 128 : i32
    %c255 = arith.constant 255 : i32
    %c256 = arith.constant 256 : i32
    %d = arith.subi %x, %p : i32
    %r = arith.andi %d, %c255 : i32
    %neg = arith.subi %c256, %r : i32
    %low = arith.cmpi ult, %r, %c128 : i32
    %m = arith.select %low, %r, %neg : i32
    %m64 = arith.extui %m : i32 to i64
    return %m64 : i64
  }

  func.func @png_filter_cost(%type: i64, %cur: !llvm.ptr, %prev: !llvm.ptr, %n: i64, %bpp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %head = arith.minui %bpp, %n : i64
    %ti = arith.index_cast %type : i64 to index
    // One loop per type (the switch outside the loops), head then body.
    %r = scf.index_switch %ti -> i64
    case 0 {
      %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
        %z = arith.constant 0 : i32
        %m = func.call @mag(%x, %z) : (i32, i32) -> i64
        %a1 = arith.addi %acc, %m : i64
        scf.yield %a1 : i64
      }
      scf.yield %s : i64
    }
    case 2 {
      %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
        %b = func.call @ld(%prev, %i) : (!llvm.ptr, i64) -> i32
        %m = func.call @mag(%x, %b) : (i32, i32) -> i64
        %a1 = arith.addi %acc, %m : i64
        scf.yield %a1 : i64
      }
      scf.yield %s : i64
    }
    default {
      %h = scf.for %i = %c0 to %head step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
        %p = func.call @pred_head(%type, %prev, %i) : (i64, !llvm.ptr, i64) -> i32
        %m = func.call @mag(%x, %p) : (i32, i32) -> i64
        %a1 = arith.addi %acc, %m : i64
        scf.yield %a1 : i64
      }
      %s = scf.index_switch %ti -> i64
      case 1 {
        %b1 = scf.for %i = %bpp to %n step %c1 iter_args(%acc = %h) -> (i64) : i64 {
          %l = arith.subi %i, %bpp : i64
          %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
          %a = func.call @ld(%cur, %l) : (!llvm.ptr, i64) -> i32
          %m = func.call @mag(%x, %a) : (i32, i32) -> i64
          %a1 = arith.addi %acc, %m : i64
          scf.yield %a1 : i64
        }
        scf.yield %b1 : i64
      }
      case 3 {
        %b3 = scf.for %i = %bpp to %n step %c1 iter_args(%acc = %h) -> (i64) : i64 {
          %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
          %c3 = arith.constant 3 : i64
          %p = func.call @pred(%c3, %cur, %prev, %i, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i32
          %m = func.call @mag(%x, %p) : (i32, i32) -> i64
          %a1 = arith.addi %acc, %m : i64
          scf.yield %a1 : i64
        }
        scf.yield %b3 : i64
      }
      default {
        %b4 = scf.for %i = %bpp to %n step %c1 iter_args(%acc = %h) -> (i64) : i64 {
          %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
          %c4 = arith.constant 4 : i64
          %p = func.call @pred(%c4, %cur, %prev, %i, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i32
          %m = func.call @mag(%x, %p) : (i32, i32) -> i64
          %a1 = arith.addi %acc, %m : i64
          scf.yield %a1 : i64
        }
        scf.yield %b4 : i64
      }
      scf.yield %s : i64
    }
    return %r : i64
  }

  func.func private @load16(%p: !llvm.ptr, %i: i64) -> vector<16xi8> {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> vector<16xi8>
    return %v : vector<16xi8>
  }

  func.func private @paeth16(%a: vector<16xi8>, %b: vector<16xi8>, %c: vector<16xi8>) -> vector<16xi8> {
    %lo = arith.minui %a, %b : vector<16xi8>
    %hi = arith.maxui %a, %b : vector<16xi8>
    %cl = arith.minui %c, %lo : vector<16xi8>
    %ch = arith.minui %c, %hi : vector<16xi8>
    %dl = arith.subi %c, %cl : vector<16xi8>
    %dh = arith.subi %hi, %ch : vector<16xi8>
    %near = arith.minui %dl, %dh : vector<16xi8>
    %far = arith.maxui %dl, %dh : vector<16xi8>
    %dc = arith.subi %far, %near : vector<16xi8>
    %picklo = arith.cmpi eq, %dh, %near : vector<16xi8>
    %ab = arith.select %picklo, %lo, %hi : vector<16xi1>, vector<16xi8>
    %pickc = arith.cmpi ult, %dc, %near : vector<16xi8>
    %p = arith.select %pickc, %c, %ab : vector<16xi1>, vector<16xi8>
    return %p : vector<16xi8>
  }

  func.func private @cost16(%biased: vector<16xi8>, %predictor: vector<16xi8>, %acc: vector<2xi64>) -> vector<2xi64> {
    %bias = arith.constant dense<-128> : vector<16xi8>
    %r = arith.subi %biased, %predictor : vector<16xi8>
    %sum = llvm.call_intrinsic "llvm.x86.sse2.psad.bw"(%r, %bias) : (vector<16xi8>, vector<16xi8>) -> vector<2xi64>
    %v = arith.addi %acc, %sum : vector<2xi64>
    return %v : vector<2xi64>
  }

  func.func @png_filter_pick(%cur: !llvm.ptr, %prev: !llvm.ptr, %n: i64, %bpp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %zero = arith.constant dense<0> : vector<2xi64>
    %none = arith.constant dense<0> : vector<16xi8>
    %ones = arith.constant dense<1> : vector<16xi8>
    %bias = arith.constant dense<-128> : vector<16xi8>
    %neg = arith.subi %c0, %n : i64
    %pad = arith.andi %neg, %c15 : i64
    %start = arith.subi %c0, %pad : i64
    %cost:5 = scf.for %i = %start to %n step %c16 iter_args(%s0 = %zero, %s1 = %zero, %s2 = %zero, %s3 = %zero, %s4 = %zero) -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) : i64 {
      %l = arith.subi %i, %bpp : i64
      %x = func.call @load16(%cur, %i) : (!llvm.ptr, i64) -> vector<16xi8>
      %a = func.call @load16(%cur, %l) : (!llvm.ptr, i64) -> vector<16xi8>
      %b = func.call @load16(%prev, %i) : (!llvm.ptr, i64) -> vector<16xi8>
      %c = func.call @load16(%prev, %l) : (!llvm.ptr, i64) -> vector<16xi8>
      %u = arith.xori %x, %bias : vector<16xi8>
      %v0 = func.call @cost16(%u, %none, %s0) : (vector<16xi8>, vector<16xi8>, vector<2xi64>) -> vector<2xi64>
      %v1 = func.call @cost16(%u, %a, %s1) : (vector<16xi8>, vector<16xi8>, vector<2xi64>) -> vector<2xi64>
      %v2 = func.call @cost16(%u, %b, %s2) : (vector<16xi8>, vector<16xi8>, vector<2xi64>) -> vector<2xi64>
      %ceil = llvm.call_intrinsic "llvm.x86.sse2.pavg.b"(%a, %b) : (vector<16xi8>, vector<16xi8>) -> vector<16xi8>
      %xor = arith.xori %a, %b : vector<16xi8>
      %odd = arith.andi %xor, %ones : vector<16xi8>
      %avg = arith.subi %ceil, %odd : vector<16xi8>
      %v3 = func.call @cost16(%u, %avg, %s3) : (vector<16xi8>, vector<16xi8>, vector<2xi64>) -> vector<2xi64>
      %p = func.call @paeth16(%a, %b, %c) : (vector<16xi8>, vector<16xi8>, vector<16xi8>) -> vector<16xi8>
      %v4 = func.call @cost16(%u, %p, %s4) : (vector<16xi8>, vector<16xi8>, vector<2xi64>) -> vector<2xi64>
      scf.yield %v0, %v1, %v2, %v3, %v4 : vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>
    }
    %nonecost = vector.reduction <add>, %cost#0 : vector<2xi64> into i64
    %subcost = vector.reduction <add>, %cost#1 : vector<2xi64> into i64
    %upcost = vector.reduction <add>, %cost#2 : vector<2xi64> into i64
    %avgcost = vector.reduction <add>, %cost#3 : vector<2xi64> into i64
    %paethcost = vector.reduction <add>, %cost#4 : vector<2xi64> into i64
    %sub = arith.cmpi ult, %subcost, %nonecost : i64
    %t1 = arith.select %sub, %c1, %c0 : i64
    %m1 = arith.minui %nonecost, %subcost : i64
    %up = arith.cmpi ult, %upcost, %m1 : i64
    %t2 = arith.select %up, %c2, %t1 : i64
    %m2 = arith.minui %m1, %upcost : i64
    %avg = arith.cmpi ult, %avgcost, %m2 : i64
    %t3 = arith.select %avg, %c3, %t2 : i64
    %m3 = arith.minui %m2, %avgcost : i64
    %paeth = arith.cmpi ult, %paethcost, %m3 : i64
    %t4 = arith.select %paeth, %c4, %t3 : i64
    return %t4 : i64
  }

  func.func @png_filter(%type: i64, %cur: !llvm.ptr, %prev: !llvm.ptr, %out: !llvm.ptr, %n: i64, %bpp: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %head = arith.minui %bpp, %n : i64
    scf.for %i = %c0 to %head step %c1 : i64 {
      %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
      %p = func.call @pred_head(%type, %prev, %i) : (i64, !llvm.ptr, i64) -> i32
      %d = arith.subi %x, %p : i32
      func.call @st(%out, %i, %d) : (!llvm.ptr, i64, i32) -> ()
    }
    %ti = arith.index_cast %type : i64 to index
    scf.index_switch %ti
    case 0 {
      scf.for %i = %bpp to %n step %c1 : i64 {
        %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
        func.call @st(%out, %i, %x) : (!llvm.ptr, i64, i32) -> ()
      }
      scf.yield
    }
    case 1 {
      scf.for %i = %bpp to %n step %c1 : i64 {
        %l = arith.subi %i, %bpp : i64
        %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
        %a = func.call @ld(%cur, %l) : (!llvm.ptr, i64) -> i32
        %d = arith.subi %x, %a : i32
        func.call @st(%out, %i, %d) : (!llvm.ptr, i64, i32) -> ()
      }
      scf.yield
    }
    case 2 {
      scf.for %i = %bpp to %n step %c1 : i64 {
        %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
        %b = func.call @ld(%prev, %i) : (!llvm.ptr, i64) -> i32
        %d = arith.subi %x, %b : i32
        func.call @st(%out, %i, %d) : (!llvm.ptr, i64, i32) -> ()
      }
      scf.yield
    }
    case 3 {
      scf.for %i = %bpp to %n step %c1 : i64 {
        %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
        %p = func.call @pred(%c3, %cur, %prev, %i, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i32
        %d = arith.subi %x, %p : i32
        func.call @st(%out, %i, %d) : (!llvm.ptr, i64, i32) -> ()
      }
      scf.yield
    }
    default {
      %c16 = arith.constant 16 : i64
      %mask = arith.constant -16 : i64
      %body = arith.subi %n, %head : i64
      %whole = arith.andi %body, %mask : i64
      %end = arith.addi %head, %whole : i64
      scf.for %i = %head to %end step %c16 : i64 {
        %l = arith.subi %i, %bpp : i64
        %x = func.call @load16(%cur, %i) : (!llvm.ptr, i64) -> vector<16xi8>
        %a = func.call @load16(%cur, %l) : (!llvm.ptr, i64) -> vector<16xi8>
        %b = func.call @load16(%prev, %i) : (!llvm.ptr, i64) -> vector<16xi8>
        %c = func.call @load16(%prev, %l) : (!llvm.ptr, i64) -> vector<16xi8>
        %p = func.call @paeth16(%a, %b, %c) : (vector<16xi8>, vector<16xi8>, vector<16xi8>) -> vector<16xi8>
        %d = arith.subi %x, %p : vector<16xi8>
        %q = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %d, %q {alignment = 1 : i64} : vector<16xi8>, !llvm.ptr
      }
      scf.for %i = %end to %n step %c1 : i64 {
        %x = func.call @ld(%cur, %i) : (!llvm.ptr, i64) -> i32
        %p = func.call @pred(%c4, %cur, %prev, %i, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i32
        %d = arith.subi %x, %p : i32
        func.call @st(%out, %i, %d) : (!llvm.ptr, i64, i32) -> ()
      }
      scf.yield
    }
    return
  }
}
