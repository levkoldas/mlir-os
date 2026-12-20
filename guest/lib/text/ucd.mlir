// Unicode 18.0.0 character properties from the tables `r0-gen ucd`
// generates out of the committed UCD files in lib/text/ucd/ (fetched and
// pinned by tools/ucd_fetch.sh) and the field layout guest/layout/ucd.mlir.
//
// ucd_props looks a code point up in a three-stage table with shared
// blocks (Unicode Standard 18.0 §5.1, "Data Structures for Character
// Conversion"): stage 1 is indexed by cp >> HI, stage 2 by the next HI - LO
// bits, stage 3 by the low LO bits and yields the index of the packed
// record; HI and LO (@ucd_shift_hi/lo) are the generator's choice of the
// smallest table and fold to constants when the image is linked.
// Mirrored glyphs, paired brackets and case foldings are sorted key tables searched with
// the branch-free lower bound (lib/sort/lowerbound.mlir).
//
// API:
//   ucd_props(cp) -> i64     packed record; field P is
//       (r >> @UCD_<P>_SHIFT) & @UCD_<P>_MASK (guest/layout/ucd.mlir).  A
//       value outside 0..U+10FFFF gets the record of U+FFFD, the
//       character the decoder substitutes for ill-formed input.
//   ucd_mirror(cp) -> Bidi_Mirroring_Glyph of cp, or cp
//   ucd_fold(cp) -> the simple case folding of cp (CaseFolding.txt
//       statuses C + S, Unicode Standard §5.18 "Case Mappings"), or cp
//       when it has none (also outside the code space)
//   ucd_bracket_id(cp) -> identity of the bracket pair cp belongs to, or
//       -1: the canonical equivalent of the pair's opening bracket, so
//       U+2329/U+232A and U+3008/U+3009 compare equal (UAX #9 BD16)
//   ucd_decompose(cp, out) -> n   the full canonical decomposition of cp
//       (UAX #15 D68: canonical mappings applied recursively), in canonical
//       order, as n i32 code points at out (at most 4); a Hangul syllable
//       is split algorithmically into L V or L V T (Unicode §3.12); n = 1,
//       out[0] = cp when cp has none (also outside the code space)
//   ucd_compose(a, b) -> the primary composite of the pair (UAX #15 D114:
//       a canonical two-code-point mapping without
//       Full_Composition_Exclusion, or Hangul L + V -> LV, LV + T -> LVT),
//       or -1
//   Canonical_Combining_Class is the CCC field of ucd_props; NFD and NFC
//   apply these per character plus canonical reordering by CCC and the
//   canonical composition algorithm (Unicode §3.11 D109-D117).
//
// Complexity: ucd_props O(1), four dependent loads; ucd_mirror,
// ucd_bracket_id, ucd_fold O(log n) over n = 438, 130 and 1533 keys;
// ucd_decompose and ucd_compose O(log n) over 2081 decompositions and 961
// primary composites, O(1) for Hangul.
// Tables: see the header of the generated module (about 56 KiB).
module {
  llvm.mlir.global external constant @ucd_stage1() : !llvm.array<0 x i16>
  llvm.mlir.global external constant @ucd_stage2() : !llvm.array<0 x i16>
  llvm.mlir.global external constant @ucd_stage3() : !llvm.array<0 x i16>
  llvm.mlir.global external constant @ucd_records() : !llvm.array<0 x i64>
  llvm.mlir.global external constant @ucd_shift_hi() : i64
  llvm.mlir.global external constant @ucd_shift_lo() : i64
  llvm.mlir.global external constant @ucd_mirror_key() : !llvm.array<0 x i64>
  llvm.mlir.global external constant @ucd_mirror_count() : i64
  llvm.mlir.global external constant @ucd_bracket_key() : !llvm.array<0 x i64>
  llvm.mlir.global external constant @ucd_bracket_count() : i64
  llvm.mlir.global external constant @ucd_decomp_key() : !llvm.array<0 x i64>
  llvm.mlir.global external constant @ucd_decomp_count() : i64
  llvm.mlir.global external constant @ucd_decomp_pool() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @ucd_comp_key() : !llvm.array<0 x i64>
  llvm.mlir.global external constant @ucd_comp_count() : i64
  llvm.mlir.global external constant @ucd_fold_key() : !llvm.array<0 x i64>
  llvm.mlir.global external constant @ucd_fold_count() : i64
  func.func private @lb_lower(!llvm.ptr, i64, i64) -> i64

  // Unsigned i16 element i of the table at p.
  func.func private @ucd_u16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %q : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func @ucd_props(%cp_in: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %space = arith.constant 1114112 : i64
    %fffd = arith.constant 65533 : i64
    %ok = arith.cmpi ult, %cp_in, %space : i64
    %cp = arith.select %ok, %cp_in, %fffd : i64
    %hip = llvm.mlir.addressof @ucd_shift_hi : !llvm.ptr
    %lop = llvm.mlir.addressof @ucd_shift_lo : !llvm.ptr
    %hi = llvm.load %hip : !llvm.ptr -> i64
    %lo = llvm.load %lop : !llvm.ptr -> i64
    %s1 = llvm.mlir.addressof @ucd_stage1 : !llvm.ptr
    %s2 = llvm.mlir.addressof @ucd_stage2 : !llvm.ptr
    %s3 = llvm.mlir.addressof @ucd_stage3 : !llvm.ptr
    %rec = llvm.mlir.addressof @ucd_records : !llvm.ptr
    %i1 = arith.shrui %cp, %hi : i64
    %b2 = func.call @ucd_u16(%s1, %i1) : (!llvm.ptr, i64) -> i64
    %midbits = arith.subi %hi, %lo : i64
    %midone = arith.shli %c1, %midbits : i64
    %midmask = arith.subi %midone, %c1 : i64
    %mids = arith.shrui %cp, %lo : i64
    %mid = arith.andi %mids, %midmask : i64
    %b2s = arith.shli %b2, %midbits : i64
    %i2 = arith.ori %b2s, %mid : i64
    %b3 = func.call @ucd_u16(%s2, %i2) : (!llvm.ptr, i64) -> i64
    %loone = arith.shli %c1, %lo : i64
    %lomask = arith.subi %loone, %c1 : i64
    %low = arith.andi %cp, %lomask : i64
    %b3s = arith.shli %b3, %lo : i64
    %i3 = arith.ori %b3s, %low : i64
    %ri = func.call @ucd_u16(%s3, %i3) : (!llvm.ptr, i64) -> i64
    %rp = llvm.getelementptr %rec[%ri] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r = llvm.load %rp : !llvm.ptr -> i64
    return %r : i64
  }

  // The key of `keys[0..n)` whose bits above `shift` equal cp, or -1.
  func.func private @ucd_find(%keys: !llvm.ptr, %n: i64, %cp: i64, %shift: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %space = arith.constant 1114112 : i64
    %ok = arith.cmpi ult, %cp, %space : i64
    %r = scf.if %ok -> (i64) {
      %lo = arith.shli %cp, %shift : i64
      %i = func.call @lb_lower(%keys, %n, %lo) : (!llvm.ptr, i64, i64) -> i64
      %in = arith.cmpi slt, %i, %n : i64
      %v = scf.if %in -> (i64) {
        %p = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %p : !llvm.ptr -> i64
        %top = arith.shrui %k, %shift : i64
        %hit = arith.cmpi eq, %top, %cp : i64
        %w = arith.select %hit, %k, %cm1 : i64
        scf.yield %w : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @ucd_mirror(%cp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c21 = arith.constant 21 : i64
    %m21 = arith.constant 2097151 : i64
    %kp = llvm.mlir.addressof @ucd_mirror_key : !llvm.ptr
    %np = llvm.mlir.addressof @ucd_mirror_count : !llvm.ptr
    %n = llvm.load %np : !llvm.ptr -> i64
    %k = func.call @ucd_find(%kp, %n, %cp, %c21) : (!llvm.ptr, i64, i64, i64) -> i64
    %hit = arith.cmpi sge, %k, %c0 : i64
    %to = arith.andi %k, %m21 : i64
    %r = arith.select %hit, %to, %cp : i64
    return %r : i64
  }

  func.func @ucd_fold(%cp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c21 = arith.constant 21 : i64
    %m21 = arith.constant 2097151 : i64
    %kp = llvm.mlir.addressof @ucd_fold_key : !llvm.ptr
    %np = llvm.mlir.addressof @ucd_fold_count : !llvm.ptr
    %n = llvm.load %np : !llvm.ptr -> i64
    %k = func.call @ucd_find(%kp, %n, %cp, %c21) : (!llvm.ptr, i64, i64, i64) -> i64
    %hit = arith.cmpi sge, %k, %c0 : i64
    %to = arith.andi %k, %m21 : i64
    %r = arith.select %hit, %to, %cp : i64
    return %r : i64
  }

  // Bracket key of cp (cp << 21 | id), or -1.
  func.func private @ucd_bracket_key_of(%cp: i64) -> i64 {
    %c21 = arith.constant 21 : i64
    %kp = llvm.mlir.addressof @ucd_bracket_key : !llvm.ptr
    %np = llvm.mlir.addressof @ucd_bracket_count : !llvm.ptr
    %n = llvm.load %np : !llvm.ptr -> i64
    %k = func.call @ucd_find(%kp, %n, %cp, %c21) : (!llvm.ptr, i64, i64, i64) -> i64
    return %k : i64
  }

  func.func @ucd_bracket_id(%cp: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m21 = arith.constant 2097151 : i64
    %cm1 = arith.constant -1 : i64
    %k = func.call @ucd_bracket_key_of(%cp) : (i64) -> i64
    %hit = arith.cmpi sge, %k, %c0 : i64
    %id = arith.andi %k, %m21 : i64
    %r = arith.select %hit, %id, %cm1 : i64
    return %r : i64
  }

  // Hangul constants (Unicode §3.12): SBase 0xAC00, LBase 0x1100, VBase
  // 0x1161, TBase 0x11A7, LCount 19, VCount 21, TCount 28, NCount 588,
  // SCount 11172.
  func.func @ucd_decompose(%cp: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c21 = arith.constant 21 : i64
    %c28 = arith.constant 28 : i64
    %c588 = arith.constant 588 : i64
    %m18 = arith.constant 262143 : i64
    %sbase = arith.constant 44032 : i64
    %scount = arith.constant 11172 : i64
    %lbase = arith.constant 4352 : i64
    %vbase = arith.constant 4449 : i64
    %tbase = arith.constant 4519 : i64
    %s = arith.subi %cp, %sbase : i64
    %hangul = arith.cmpi ult, %s, %scount : i64
    %r = scf.if %hangul -> (i64) {
      %li = arith.divui %s, %c588 : i64
      %lv = arith.remui %s, %c588 : i64
      %vi = arith.divui %lv, %c28 : i64
      %ti = arith.remui %s, %c28 : i64
      %l = arith.addi %lbase, %li : i64
      %v = arith.addi %vbase, %vi : i64
      %l32 = arith.trunci %l : i64 to i32
      %v32 = arith.trunci %v : i64 to i32
      %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i32
      llvm.store %l32, %out : i32, !llvm.ptr
      llvm.store %v32, %o1 : i32, !llvm.ptr
      %hast = arith.cmpi ne, %ti, %c0 : i64
      scf.if %hast {
        %t = arith.addi %tbase, %ti : i64
        %t32 = arith.trunci %t : i64 to i32
        %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i32
        llvm.store %t32, %o2 : i32, !llvm.ptr
      }
      %n = arith.select %hast, %c3, %c2 : i64
      scf.yield %n : i64
    } else {
      %kp = llvm.mlir.addressof @ucd_decomp_key : !llvm.ptr
      %np = llvm.mlir.addressof @ucd_decomp_count : !llvm.ptr
      %pool = llvm.mlir.addressof @ucd_decomp_pool : !llvm.ptr
      %nk = llvm.load %np : !llvm.ptr -> i64
      %k = func.call @ucd_find(%kp, %nk, %cp, %c21) : (!llvm.ptr, i64, i64, i64) -> i64
      %hit = arith.cmpi sge, %k, %c0 : i64
      %n = scf.if %hit -> (i64) {
        %ks = arith.shrui %k, %c3 : i64
        %off = arith.andi %ks, %m18 : i64
        %len = arith.andi %k, %c7 : i64
        scf.for %j = %c0 to %len step %c1 : i64 {
          %src = arith.addi %off, %j : i64
          %sp = llvm.getelementptr %pool[%src] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %x = llvm.load %sp : !llvm.ptr -> i32
          %dp = llvm.getelementptr %out[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %x, %dp : i32, !llvm.ptr
        }
        scf.yield %len : i64
      } else {
        %c32 = arith.trunci %cp : i64 to i32
        llvm.store %c32, %out : i32, !llvm.ptr
        scf.yield %c1 : i64
      }
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func @ucd_compose(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c21 = arith.constant 21 : i64
    %c27 = arith.constant 27 : i64
    %c28 = arith.constant 28 : i64
    %c19 = arith.constant 19 : i64
    %c42 = arith.constant 42 : i64
    %cm1 = arith.constant -1 : i64
    %m21 = arith.constant 2097151 : i64
    %space = arith.constant 1114112 : i64
    %sbase = arith.constant 44032 : i64
    %scount = arith.constant 11172 : i64
    %lbase = arith.constant 4352 : i64
    %vbase = arith.constant 4449 : i64
    %tbase = arith.constant 4519 : i64
    // L + V -> LV.
    %li = arith.subi %a, %lbase : i64
    %vi = arith.subi %b, %vbase : i64
    %isl = arith.cmpi ult, %li, %c19 : i64
    %isv = arith.cmpi ult, %vi, %c21 : i64
    %lvpair = arith.andi %isl, %isv : i1
    %lv0 = arith.muli %li, %c21 : i64
    %lv1 = arith.addi %lv0, %vi : i64
    %lv2 = arith.muli %lv1, %c28 : i64
    %lv = arith.addi %sbase, %lv2 : i64
    // LV + T -> LVT (T = TBase + 1 .. TBase + 27).
    %si = arith.subi %a, %sbase : i64
    %iss = arith.cmpi ult, %si, %scount : i64
    %srem = arith.remui %si, %c28 : i64
    %isLV = arith.cmpi eq, %srem, %c0 : i64
    %ti = arith.subi %b, %tbase : i64
    %ti1 = arith.subi %ti, %c1 : i64
    %ist = arith.cmpi ult, %ti1, %c27 : i64
    %s0 = arith.andi %iss, %isLV : i1
    %lvtpair = arith.andi %s0, %ist : i1
    %lvt = arith.addi %a, %ti : i64
    %ina = arith.cmpi ult, %a, %space : i64
    %inb = arith.cmpi ult, %b, %space : i64
    %inr = arith.andi %ina, %inb : i1
    %tab = scf.if %inr -> (i64) {
      %kp = llvm.mlir.addressof @ucd_comp_key : !llvm.ptr
      %np = llvm.mlir.addressof @ucd_comp_count : !llvm.ptr
      %n = llvm.load %np : !llvm.ptr -> i64
      %ah = arith.shli %a, %c42 : i64
      %bh = arith.shli %b, %c21 : i64
      %key = arith.ori %ah, %bh : i64
      %i = func.call @lb_lower(%kp, %n, %key) : (!llvm.ptr, i64, i64) -> i64
      %in = arith.cmpi slt, %i, %n : i64
      %v = scf.if %in -> (i64) {
        %p = llvm.getelementptr %kp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %p : !llvm.ptr -> i64
        %top = arith.shrui %k, %c21 : i64
        %want = arith.shrui %key, %c21 : i64
        %hit = arith.cmpi eq, %top, %want : i64
        %c = arith.andi %k, %m21 : i64
        %w = arith.select %hit, %c, %cm1 : i64
        scf.yield %w : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    %r1 = arith.select %lvtpair, %lvt, %tab : i64
    %r = arith.select %lvpair, %lv, %r1 : i64
    return %r : i64
  }
}
