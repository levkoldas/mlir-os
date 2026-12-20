// Frame-of-reference bit packing of 64-bit integers in the FastLanes
// interleaved layout (A. Afroozeh and P. Boncz, "The FastLanes Compression
// Layout: Decoding > 100 Billion Integers per Second with Scalar Code",
// PVLDB 16(9), 2023; [F16]).
//
// A block holds up to 1024 values.  Its frame is the block minimum `base`
// and its width w = bits of (max - base) as an unsigned 64-bit difference
// (0..64), so every code c = v - base fits in w bits and v = base + c.  The
// 1024 codes are split over 16 lanes: value i is row i / 16 of lane i mod
// 16, and each lane packs its 64 rows LSB-first into w 64-bit lane words;
// lane word k of lane l is stored at word k * 16 + l.  Row j of every lane
// starts at the same bit j * w of the same lane word, so packing, unpacking
// and comparing one row is the same shift-and-mask on 16 consecutive words:
// the loops below work on vector<16 x i64> (one row of the 16 lanes, which
// are also 16 consecutive values), with no data-dependent control flow
// apart from the row's word-boundary spill.  A packed block is 16 w words
// (128 w bytes); w = 0 (a constant block) takes none.
//
// Range predicates run on the codes (spec §41.3, the encoded predicate of
// FastLanes and of BtrBlocks-style FOR scans): lo <= v <= hi over a block
// with summary (base, max) is decided for the whole block when [lo, hi]
// misses [base, max] (rejected: nothing is unpacked) or contains it
// (accepted: every position), and otherwise compares each unpacked code
// against [max(lo, base) - base, min(hi, max) - base] as unsigned 64-bit
// numbers, never adding the base back.  Matches go to a selection vector
// of u16 block positions, emitted from the 16-lane match mask of each row
// by count-trailing-zeros.
//
// API (src/dst word pointers; n <= 1024 values; positions n..1023 of a
// partial block are packed as code 0):
//   ffor_frame(src, n, out2)              out2[0] = min, out2[1] = max
//                                         (signed), n >= 1
//   ffor_width(base, max) -> w            bits of the unsigned max - base
//   ffor_pack(src, n, base, w, dst)       16 w words into dst
//   ffor_unpack(src, w, base, dst)        all 1024 values into dst
//   ffor_select(src, w, base, max, n, lo, hi, sel, modep) -> matches
//       positions p < n with lo <= value <= hi (signed) appended to sel
//       (u16, room for n); *modep = 0 rejected by the summary, 1 accepted
//       by the summary, 2 codes compared
//   ffor_sum(src, w, base, n) -> wrapping sum of the first n values,
//       n * base + sum of the codes (exact in modular arithmetic)
// Complexity: frame O(n); pack, unpack, select and sum O(1024) with 64 row
// steps of 16-lane vector work (select O(1) for a decided block); O(1)
// extra space.
module {
  // Lane indices 0..15.
  func.func private @lanes() -> vector<16xi64> {
    %l = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : vector<16xi64>
    return %l : vector<16xi64>
  }
  // Code mask of width w (all ones for 64).
  func.func private @wmask(%w: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %ones = arith.constant -1 : i64
    %full = arith.cmpi uge, %w, %c64 : i64
    %ws = arith.select %full, %c1, %w : i64
    %p = arith.shli %c1, %ws : i64
    %m = arith.subi %p, %c1 : i64
    %r = arith.select %full, %ones, %m : i64
    return %r : i64
  }
  // Row j (values 16 j .. 16 j + 15) of a block of n values; lanes at or
  // past n read as `fill` (through the 16-word scratch tmp).
  func.func private @row(%src: !llvm.ptr, %j: i64, %n: i64, %fill: i64, %tmp: !llvm.ptr) -> vector<16xi64> {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %first = arith.muli %j, %c16 : i64
    %end = arith.addi %first, %c16 : i64
    %whole = arith.cmpi ule, %end, %n : i64
    %p = llvm.getelementptr %src[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = scf.if %whole -> (vector<16xi64>) {
      %x = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> vector<16xi64>
      scf.yield %x : vector<16xi64>
    } else {
      %have0 = arith.subi %n, %first : i64
      %pos = arith.cmpi sgt, %n, %first : i64
      %have = arith.select %pos, %have0, %c0 : i64
      scf.for %i = %c0 to %c16 step %c1 : i64 {
        %in = arith.cmpi ult, %i, %have : i64
        %t = llvm.getelementptr %tmp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = scf.if %in -> (i64) {
          %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %y = llvm.load %q : !llvm.ptr -> i64
          scf.yield %y : i64
        } else {
          scf.yield %fill : i64
        }
        llvm.store %x, %t : i64, !llvm.ptr
      }
      %x = llvm.load %tmp {alignment = 8 : i64} : !llvm.ptr -> vector<16xi64>
      scf.yield %x : vector<16xi64>
    }
    return %v : vector<16xi64>
  }
  // The 16 codes of row j of a packed block of width w (1..64).
  func.func private @codes(%src: !llvm.ptr, %w: i64, %j: i64, %mask: vector<16xi64>) -> vector<16xi64> {
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %bit = arith.muli %j, %w : i64
    %k = arith.shrui %bit, %c6 : i64
    %sh = arith.andi %bit, %c63 : i64
    %wo = arith.muli %k, %c16 : i64
    %p = llvm.getelementptr %src[%wo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %lo = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> vector<16xi64>
    %shv = vector.broadcast %sh : i64 to vector<16xi64>
    %a = arith.shrui %lo, %shv : vector<16xi64>
    %top = arith.addi %sh, %w : i64
    %spill = arith.cmpi ugt, %top, %c64 : i64
    %b = scf.if %spill -> (vector<16xi64>) {
      %q = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i64
      %hi = llvm.load %q {alignment = 8 : i64} : !llvm.ptr -> vector<16xi64>
      %rs = arith.subi %c64, %sh : i64
      %rsv = vector.broadcast %rs : i64 to vector<16xi64>
      %h = arith.shli %hi, %rsv : vector<16xi64>
      %o = arith.ori %a, %h : vector<16xi64>
      scf.yield %o : vector<16xi64>
    } else {
      scf.yield %a : vector<16xi64>
    }
    %r = arith.andi %b, %mask : vector<16xi64>
    return %r : vector<16xi64>
  }

  func.func @ffor_frame(%src: !llvm.ptr, %n: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %v0 = llvm.load %src : !llvm.ptr -> i64
    %rows = arith.divui %n, %c16 : i64
    %vmin0 = vector.broadcast %v0 : i64 to vector<16xi64>
    %acc:2 = scf.for %j = %c0 to %rows step %c1 iter_args(%mn = %vmin0, %mx = %vmin0) -> (vector<16xi64>, vector<16xi64>) : i64 {
      %o = arith.muli %j, %c16 : i64
      %p = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> vector<16xi64>
      %a = arith.minsi %mn, %v : vector<16xi64>
      %b = arith.maxsi %mx, %v : vector<16xi64>
      scf.yield %a, %b : vector<16xi64>, vector<16xi64>
    }
    %smin = vector.reduction <minsi>, %acc#0 : vector<16xi64> into i64
    %smax = vector.reduction <maxsi>, %acc#1 : vector<16xi64> into i64
    %t0 = arith.muli %rows, %c16 : i64
    %r:2 = scf.for %i = %t0 to %n step %c1 iter_args(%mn = %smin, %mx = %smax) -> (i64, i64) : i64 {
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %a = arith.minsi %mn, %v : i64
      %b = arith.maxsi %mx, %v : i64
      scf.yield %a, %b : i64, i64
    }
    llvm.store %r#0, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r#1, %o1 : i64, !llvm.ptr
    return
  }

  func.func @ffor_width(%base: i64, %max: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %d = arith.subi %max, %base : i64
    %lz = math.ctlz %d : i64
    %r = arith.subi %c64, %lz : i64
    return %r : i64
  }

  func.func @ffor_pack(%src: !llvm.ptr, %n: i64, %base: i64, %w: i64, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %z8 = arith.constant 0 : i8
    %bytes = arith.muli %w, %c128 : i64
    %m = llvm.call @memset(%dst, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %some = arith.cmpi ne, %w, %c0 : i64
    scf.if %some {
      %tmp = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %bv = vector.broadcast %base : i64 to vector<16xi64>
      scf.for %j = %c0 to %c64 step %c1 : i64 {
        %v = func.call @row(%src, %j, %n, %base, %tmp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> vector<16xi64>
        %c = arith.subi %v, %bv : vector<16xi64>
        %bit = arith.muli %j, %w : i64
        %k = arith.shrui %bit, %c6 : i64
        %sh = arith.andi %bit, %c63 : i64
        %wo = arith.muli %k, %c16 : i64
        %p = llvm.getelementptr %dst[%wo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %old = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> vector<16xi64>
        %shv = vector.broadcast %sh : i64 to vector<16xi64>
        %lo = arith.shli %c, %shv : vector<16xi64>
        %nw = arith.ori %old, %lo : vector<16xi64>
        llvm.store %nw, %p {alignment = 8 : i64} : vector<16xi64>, !llvm.ptr
        %top = arith.addi %sh, %w : i64
        %spill = arith.cmpi ugt, %top, %c64 : i64
        scf.if %spill {
          %q = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i64
          %old2 = llvm.load %q {alignment = 8 : i64} : !llvm.ptr -> vector<16xi64>
          %rs = arith.subi %c64, %sh : i64
          %rsv = vector.broadcast %rs : i64 to vector<16xi64>
          %hi = arith.shrui %c, %rsv : vector<16xi64>
          %nw2 = arith.ori %old2, %hi : vector<16xi64>
          llvm.store %nw2, %q {alignment = 8 : i64} : vector<16xi64>, !llvm.ptr
        }
      }
    }
    return
  }

  func.func @ffor_unpack(%src: !llvm.ptr, %w: i64, %base: i64, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %bv = vector.broadcast %base : i64 to vector<16xi64>
    %mk = func.call @wmask(%w) : (i64) -> i64
    %mv = vector.broadcast %mk : i64 to vector<16xi64>
    %some = arith.cmpi ne, %w, %c0 : i64
    scf.for %j = %c0 to %c64 step %c1 : i64 {
      %o = arith.muli %j, %c16 : i64
      %p = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = scf.if %some -> (vector<16xi64>) {
        %c = func.call @codes(%src, %w, %j, %mv) : (!llvm.ptr, i64, i64, vector<16xi64>) -> vector<16xi64>
        %x = arith.addi %c, %bv : vector<16xi64>
        scf.yield %x : vector<16xi64>
      } else {
        scf.yield %bv : vector<16xi64>
      }
      llvm.store %v, %p {alignment = 8 : i64} : vector<16xi64>, !llvm.ptr
    }
    return
  }

  func.func @ffor_select(%src: !llvm.ptr, %w: i64, %base: i64, %max: i64, %n: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %modep: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %empty0 = arith.cmpi eq, %n, %c0 : i64
    %inv = arith.cmpi sgt, %lo, %hi : i64
    %below = arith.cmpi slt, %hi, %base : i64
    %above = arith.cmpi sgt, %lo, %max : i64
    %e1 = arith.ori %empty0, %inv : i1
    %e2 = arith.ori %below, %above : i1
    %reject = arith.ori %e1, %e2 : i1
    %covlo = arith.cmpi sle, %lo, %base : i64
    %covhi = arith.cmpi sge, %hi, %max : i64
    %accept = arith.andi %covlo, %covhi : i1
    %mode0 = arith.select %accept, %c1, %c2 : i64
    %mode = arith.select %reject, %c0, %mode0 : i64
    llvm.store %mode, %modep : i64, !llvm.ptr
    %mi = arith.index_cast %mode : i64 to index
    %r = scf.index_switch %mi -> i64
    case 0 {
      scf.yield %c0 : i64
    }
    case 1 {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %p = llvm.getelementptr %sel[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %i16 = arith.trunci %i : i64 to i16
        llvm.store %i16, %p : i16, !llvm.ptr
      }
      scf.yield %n : i64
    }
    default {
      // Codes in [clo, chi] (unsigned); lanes at or past n never match.
      %l0 = arith.maxsi %lo, %base : i64
      %h0 = arith.minsi %hi, %max : i64
      %clo = arith.subi %l0, %base : i64
      %chi = arith.subi %h0, %base : i64
      %clov = vector.broadcast %clo : i64 to vector<16xi64>
      %chiv = vector.broadcast %chi : i64 to vector<16xi64>
      %mk = func.call @wmask(%w) : (i64) -> i64
      %mv = vector.broadcast %mk : i64 to vector<16xi64>
      %ln = func.call @lanes() : () -> vector<16xi64>
      %n15 = arith.addi %n, %c15 : i64
      %rows = arith.divui %n15, %c16 : i64
      %cnt = scf.for %j = %c0 to %rows step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %c = func.call @codes(%src, %w, %j, %mv) : (!llvm.ptr, i64, i64, vector<16xi64>) -> vector<16xi64>
        %ge = arith.cmpi uge, %c, %clov : vector<16xi64>
        %le = arith.cmpi ule, %c, %chiv : vector<16xi64>
        %first = arith.muli %j, %c16 : i64
        %left = arith.subi %n, %first : i64
        %leftv = vector.broadcast %left : i64 to vector<16xi64>
        %valid = arith.cmpi ult, %ln, %leftv : vector<16xi64>
        %m0 = arith.andi %ge, %le : vector<16xi1>
        %m = arith.andi %m0, %valid : vector<16xi1>
        %bits16 = llvm.bitcast %m : vector<16xi1> to i16
        %bits = arith.extui %bits16 : i16 to i64
        %res:2 = scf.while (%b = %bits, %kk = %k) : (i64, i64) -> (i64, i64) {
          %more = arith.cmpi ne, %b, %c0 : i64
          scf.condition(%more) %b, %kk : i64, i64
        } do {
        ^bb0(%b2: i64, %k2: i64):
          %t = math.cttz %b2 : i64
          %pos = arith.addi %first, %t : i64
          %pos16 = arith.trunci %pos : i64 to i16
          %p = llvm.getelementptr %sel[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          llvm.store %pos16, %p : i16, !llvm.ptr
          %bm1 = arith.subi %b2, %c1 : i64
          %b3 = arith.andi %b2, %bm1 : i64
          %k3 = arith.addi %k2, %c1 : i64
          scf.yield %b3, %k3 : i64, i64
        }
        scf.yield %res#1 : i64
      }
      scf.yield %cnt : i64
    }
    return %r : i64
  }

  func.func @ffor_sum(%src: !llvm.ptr, %w: i64, %base: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %nb = arith.muli %n, %base : i64
    %some = arith.cmpi ne, %w, %c0 : i64
    %r = scf.if %some -> (i64) {
      %mk = func.call @wmask(%w) : (i64) -> i64
      %mv = vector.broadcast %mk : i64 to vector<16xi64>
      %ln = func.call @lanes() : () -> vector<16xi64>
      %zv = arith.constant dense<0> : vector<16xi64>
      %n15 = arith.addi %n, %c15 : i64
      %rows = arith.divui %n15, %c16 : i64
      %acc = scf.for %j = %c0 to %rows step %c1 iter_args(%a = %zv) -> (vector<16xi64>) : i64 {
        %c = func.call @codes(%src, %w, %j, %mv) : (!llvm.ptr, i64, i64, vector<16xi64>) -> vector<16xi64>
        %first = arith.muli %j, %c16 : i64
        %left = arith.subi %n, %first : i64
        %leftv = vector.broadcast %left : i64 to vector<16xi64>
        %valid = arith.cmpi ult, %ln, %leftv : vector<16xi64>
        %cv = arith.select %valid, %c, %zv : vector<16xi1>, vector<16xi64>
        %a2 = arith.addi %a, %cv : vector<16xi64>
        scf.yield %a2 : vector<16xi64>
      }
      %s = vector.reduction <add>, %acc : vector<16xi64> into i64
      %t = arith.addi %nb, %s : i64
      scf.yield %t : i64
    } else {
      scf.yield %nb : i64
    }
    return %r : i64
  }

  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
}
