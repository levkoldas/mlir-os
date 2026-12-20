// Fuzzy matching for the launcher (desktop/launcher.mlir ranks the scores): fzf's FuzzyMatchV2 scoring
// (J. Choi, fzf src/algo/algo.go: a modified Smith-Waterman local
// alignment, T. F. Smith and M. S. Waterman, J. Mol. Biol. 147(1), 1981)
// with nucleo's structure (P. Kehrer, helix-editor/nucleo, matcher crate:
// the same scores, a byte prefilter that narrows the window to the first
// occurrence of the first and the last occurrence of the last pattern
// character, and a greedy fallback above a fixed matrix size).
//
// API:
//   fuzzy_score(pat, plen, text, tlen, pos, cap) -> score >= 0 | -1 (no
//       match) | -EINVAL (pattern longer than @FZ_MAX_PATTERN code points,
//       or a negative length)
//       pat and text are UTF-8 byte strings (ill-formed bytes decode to
//       U+FFFD, lib/text/utf8codec).  Every pattern code point must match,
//       in order (a subsequence); spaces are matched like any character.
//       pos (may be null) receives the byte offsets in text of the matched
//       code points, ascending, the first min(cap, pattern code points);
//       an empty pattern matches with score 0.
//
// Case: smart case as fzf and nucleo: case-sensitive iff the pattern has
// an upper-case letter (ASCII A-Z, or General_Category Lu or Lt), else
// both sides compare by simple case folding (ucd_fold, CaseFolding C + S).
//
// Scoring (fzf v2, default scheme; constants in guest/layout/fuzzy.mlir):
// each matched character scores 16 plus a bonus from the classes of it and
// the character before it (white, non-word, delimiter "/,:;|", lower,
// upper, letter, number; ucd_props classifies non-ASCII): 10 after white
// space or at the start, 9 after a delimiter, 8 after another non-word
// character or for a non-word character, 7 for camelCase and letter-123
// transitions; the first pattern character's bonus counts twice; inside a
// run of consecutive matches each match gets at least the run's first
// bonus and at least 4; a gap costs 3 for its first character and 1 for
// each further one.  The dynamic program over the window (the first
// occurrence of each pattern character to the last occurrence of the last
// one) keeps the best score H and the run length C per cell, scores >= 0,
// and backtracks for positions as fzf does (ties prefer matches that
// continue a run).
//
// Prefilter: an all-ASCII pattern is first searched byte by byte for its
// subsequence (each character in either case when folding); a miss
// rejects the text without decoding it, a hit narrows the window.  A byte
// >= 0x80 in the scanned part stops the prefilter (a non-ASCII character
// can fold to an ASCII one: U+212A KELVIN SIGN to k), and the whole text is
// decoded instead.
//
// Memory: no heap.  The optimal path keeps up to @FZ_MAX_TEXT = 256 code
// points of the window and a matrix of @FZ_MAX_CELLS = 1024 cells (i16
// scores H, i8 run lengths C) on the stack, under 6 KiB (the kernel's 8 KiB
// frame limit); a longer window or a larger matrix uses fzf's
// FuzzyMatchV1 instead (greedy forward scan for the earliest end, backward
// scan for the latest start, then the same scoring over that window in one
// pass, clamped at 0), like nucleo above its matrix limit.
//
// Costs: pattern preparation O(plen); a rejected ASCII text O(tlen) byte
// compares; a match O(tlen + M * W) for M pattern and W window code
// points.  Pure: no state, any CPU.
module {
  func.func private @utf8_next(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @utf8_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @ucd_props(i64) -> i64
  func.func private @ucd_fold(i64) -> i64

  // fzf asciiCharClasses: classes of the 128 ASCII characters.
  llvm.mlir.global internal constant @fz_ascii_class(dense<[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 2, 2, 1, 1, 1, 1, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 2, 1, 1, 1]> : tensor<128xi8>) : !llvm.array<128 x i8>
  // fzf bonusMatrix[prev][class] = bonusFor(prev, class), row-major.
  llvm.mlir.global internal constant @fz_bonus(dense<[10, 10, 10, 10, 10, 10, 10, 10, 8, 8, 8, 8, 8, 8, 10, 9, 9, 9, 9, 9, 9, 10, 8, 8, 0, 7, 0, 7, 10, 8, 8, 0, 0, 0, 7, 10, 8, 8, 0, 0, 0, 7, 10, 8, 8, 0, 0, 0, 0]> : tensor<49xi8>) : !llvm.array<49 x i8>

  //===-- element access ----------------------------------------------------===//

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extsi %v : i8 to i64
    return %r : i64
  }
  func.func private @ld8u(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }
  func.func private @ld16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %q : !llvm.ptr -> i16
    %r = arith.extsi %v : i16 to i64
    return %r : i64
  }
  func.func private @ld16u(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %q : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @st16(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %q : i16, !llvm.ptr
    return
  }
  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %q : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %q : i32, !llvm.ptr
    return
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  //===-- characters --------------------------------------------------------===//

  // The code point at byte b < len of s and the offset after it (ASCII
  // inline, the rest through utf8_next).  cpb: one i64 of scratch.
  func.func private @fz_dec(%s: !llvm.ptr, %len: i64, %b: i64, %cpb: !llvm.ptr) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %x = func.call @ld8u(%s, %b) : (!llvm.ptr, i64) -> i64
    %ascii = arith.cmpi ult, %x, %c128 : i64
    %r:2 = scf.if %ascii -> (i64, i64) {
      %nb = arith.addi %b, %c1 : i64
      scf.yield %x, %nb : i64, i64
    } else {
      %nb = func.call @utf8_next(%s, %len, %b, %cpb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp = llvm.load %cpb : !llvm.ptr -> i64
      scf.yield %cp, %nb : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // fzf charClassOf: the ASCII table, else from General_Category (Ll
  // lower, Lu upper, N* number, Lt/Lm/Lo letter, White_Space = Zs, Zl,
  // Zp and U+0085 white, anything else non-word).
  func.func private @fz_class(%cp: i64) -> i64 {
    %c128 = arith.constant 128 : i64
    %ascii = arith.cmpi ult, %cp, %c128 : i64
    %r = scf.if %ascii -> (i64) {
      %t = llvm.mlir.addressof @fz_ascii_class : !llvm.ptr
      %v = func.call @ld8u(%t, %cp) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      %rec = func.call @ucd_props(%cp) : (i64) -> i64
      %sh = layout.constant @UCD_GC_SHIFT
      %mk = layout.constant @UCD_GC_MASK
      %g0 = arith.shrui %rec, %sh : i64
      %gc = arith.andi %g0, %mk : i64
      %lu = layout.constant @UCD_GC_Lu
      %ll = layout.constant @UCD_GC_Ll
      %lt = layout.constant @UCD_GC_Lt
      %lo = layout.constant @UCD_GC_Lo
      %nd = layout.constant @UCD_GC_Nd
      %no = layout.constant @UCD_GC_No
      %zs = layout.constant @UCD_GC_Zs
      %zp = layout.constant @UCD_GC_Zp
      %nel = arith.constant 133 : i64
      %kw = layout.constant @FZ_WHITE
      %kn = layout.constant @FZ_NONWORD
      %kl = layout.constant @FZ_LOWER
      %ku = layout.constant @FZ_UPPER
      %ke = layout.constant @FZ_LETTER
      %kd = layout.constant @FZ_NUMBER
      %isl = arith.cmpi eq, %gc, %ll : i64
      %isu = arith.cmpi eq, %gc, %lu : i64
      %n0 = arith.cmpi uge, %gc, %nd : i64
      %n1 = arith.cmpi ule, %gc, %no : i64
      %isn = arith.andi %n0, %n1 : i1
      %e0 = arith.cmpi uge, %gc, %lt : i64
      %e1 = arith.cmpi ule, %gc, %lo : i64
      %ise = arith.andi %e0, %e1 : i1
      %w0 = arith.cmpi uge, %gc, %zs : i64
      %w1 = arith.cmpi ule, %gc, %zp : i64
      %w2 = arith.andi %w0, %w1 : i1
      %w3 = arith.cmpi eq, %cp, %nel : i64
      %isw = arith.ori %w2, %w3 : i1
      %a = arith.select %isw, %kw, %kn : i64
      %b = arith.select %ise, %ke, %a : i64
      %c = arith.select %isn, %kd, %b : i64
      %d = arith.select %isu, %ku, %c : i64
      %e = arith.select %isl, %kl, %d : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // cp compared case-insensitively unless cs: its simple case folding.
  func.func private @fz_fold(%cp: i64, %cs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c65 = arith.constant 65 : i64
    %c90 = arith.constant 90 : i64
    %c128 = arith.constant 128 : i64
    %keep = arith.cmpi ne, %cs, %c0 : i64
    %r = scf.if %keep -> (i64) {
      scf.yield %cp : i64
    } else {
      %ascii = arith.cmpi ult, %cp, %c128 : i64
      %v = scf.if %ascii -> (i64) {
        %u0 = arith.cmpi uge, %cp, %c65 : i64
        %u1 = arith.cmpi ule, %cp, %c90 : i64
        %up = arith.andi %u0, %u1 : i1
        %lc = arith.addi %cp, %c32 : i64
        %x = arith.select %up, %lc, %cp : i64
        scf.yield %x : i64
      } else {
        %x = func.call @ucd_fold(%cp) : (i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Upper-case letter for smart case: A-Z, or GC Lu / Lt.
  func.func private @fz_is_upper(%cp: i64) -> i1 {
    %c65 = arith.constant 65 : i64
    %c90 = arith.constant 90 : i64
    %c128 = arith.constant 128 : i64
    %ascii = arith.cmpi ult, %cp, %c128 : i64
    %r = scf.if %ascii -> (i1) {
      %u0 = arith.cmpi uge, %cp, %c65 : i64
      %u1 = arith.cmpi ule, %cp, %c90 : i64
      %up = arith.andi %u0, %u1 : i1
      scf.yield %up : i1
    } else {
      %rec = func.call @ucd_props(%cp) : (i64) -> i64
      %sh = layout.constant @UCD_GC_SHIFT
      %mk = layout.constant @UCD_GC_MASK
      %g0 = arith.shrui %rec, %sh : i64
      %gc = arith.andi %g0, %mk : i64
      %lu = layout.constant @UCD_GC_Lu
      %lt = layout.constant @UCD_GC_Lt
      %a = arith.cmpi eq, %gc, %lu : i64
      %b = arith.cmpi eq, %gc, %lt : i64
      %up = arith.ori %a, %b : i1
      scf.yield %up : i1
    }
    return %r : i1
  }

  func.func private @fz_bonus_of(%prev: i64, %cls: i64) -> i64 {
    %nc = layout.constant @FZ_CLASSES
    %t = llvm.mlir.addressof @fz_bonus : !llvm.ptr
    %r0 = arith.muli %prev, %nc : i64
    %i = arith.addi %r0, %cls : i64
    %v = func.call @ld8(%t, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  //===-- pattern -----------------------------------------------------------===//

  // Decodes pat into pp (@fz_pat): smart case, folding, the ASCII flag.
  // Returns the code point count or -EINVAL.
  func.func private @fz_prepare(%pat: !llvm.ptr, %plen: i64, %pp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %einval = arith.constant -22 : i64
    %false = arith.constant false
    %max = layout.constant @FZ_MAX_PATTERN
    %cpb = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %cps = layout.addr %pp, @fz_pat::@cp : !llvm.ptr
    %pneg = arith.cmpi slt, %plen, %c0 : i64
    // (byte, count, upper seen, invalid: too long or a negative length)
    %w:4 = scf.while (%b = %c0, %n = %c0, %up = %false, %long = %pneg) : (i64, i64, i1, i1) -> (i64, i64, i1, i1) {
      %more = arith.cmpi slt, %b, %plen : i64
      %t = arith.constant true
      %short = arith.xori %long, %t : i1
      %go = arith.andi %more, %short : i1
      scf.condition(%go) %b, %n, %up, %long : i64, i64, i1, i1
    } do {
    ^bb0(%b: i64, %n: i64, %up: i1, %long: i1):
      %full = arith.cmpi eq, %n, %max : i64
      %r:4 = scf.if %full -> (i64, i64, i1, i1) {
        %t = arith.constant true
        scf.yield %b, %n, %up, %t : i64, i64, i1, i1
      } else {
        %d:2 = func.call @fz_dec(%pat, %plen, %b, %cpb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64)
        func.call @st32(%cps, %n, %d#0) : (!llvm.ptr, i64, i64) -> ()
        %u = func.call @fz_is_upper(%d#0) : (i64) -> i1
        %up1 = arith.ori %up, %u : i1
        %n1 = arith.addi %n, %c1 : i64
        scf.yield %d#1, %n1, %up1, %long : i64, i64, i1, i1
      }
      scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i64, i1, i1
    }
    %res = scf.if %w#3 -> (i64) {
      scf.yield %einval : i64
    } else {
      %cs = arith.extui %w#2 : i1 to i64
      %asc = scf.for %i = %c0 to %w#1 step %c1 iter_args(%a = %c1) -> (i64) : i64 {
        %cp = func.call @ld32(%cps, %i) : (!llvm.ptr, i64) -> i64
        %f = func.call @fz_fold(%cp, %cs) : (i64, i64) -> i64
        func.call @st32(%cps, %i, %f) : (!llvm.ptr, i64, i64) -> ()
        %lo = arith.cmpi ult, %f, %c128 : i64
        %lv = arith.extui %lo : i1 to i64
        %a1 = arith.andi %a, %lv : i64
        scf.yield %a1 : i64
      }
      layout.store %w#1, %pp, @fz_pat::@n : i64, !llvm.ptr
      layout.store %cs, %pp, @fz_pat::@cs : i64, !llvm.ptr
      layout.store %asc, %pp, @fz_pat::@ascii : i64, !llvm.ptr
      scf.yield %w#1 : i64
    }
    return %res : i64
  }

  //===-- prefilter ---------------------------------------------------------===//

  // Byte subsequence search of an ASCII pattern (fzf asciiFuzzyIndex,
  // nucleo prefilter_ascii).  Returns 0 no match, 1 match with the window
  // [win[0], win[1]) (from the byte before the first character's first
  // occurrence to after the last occurrence of the last character), 2
  // undecided (a byte >= 0x80 met).
  func.func private @fz_prefilter(%pp: !llvm.ptr, %s: !llvm.ptr, %len: i64, %win: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c97 = arith.constant 97 : i64
    %c122 = arith.constant 122 : i64
    %c128 = arith.constant 128 : i64
    %m = layout.load %pp, @fz_pat::@n : !llvm.ptr -> i64
    %cs = layout.load %pp, @fz_pat::@cs : !llvm.ptr -> i64
    %cps = layout.addr %pp, @fz_pat::@cp : !llvm.ptr
    %fold = arith.cmpi eq, %cs, %c0 : i64
    // (pattern index, byte, first, last, state: 1 scanning, 0 miss, 2 undecided)
    %w:5 = scf.while (%k = %c0, %b = %c0, %first = %c0, %last = %c0, %st = %c1) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %more = arith.cmpi ult, %k, %m : i64
      %scan = arith.cmpi eq, %st, %c1 : i64
      %go = arith.andi %more, %scan : i1
      scf.condition(%go) %k, %b, %first, %last, %st : i64, i64, i64, i64, i64
    } do {
    ^bb0(%k: i64, %b: i64, %first: i64, %last: i64, %st: i64):
      %c = func.call @ld32(%cps, %k) : (!llvm.ptr, i64) -> i64
      %l0 = arith.cmpi uge, %c, %c97 : i64
      %l1 = arith.cmpi ule, %c, %c122 : i64
      %lw = arith.andi %l0, %l1 : i1
      %lw2 = arith.andi %lw, %fold : i1
      %cu0 = arith.subi %c, %c32 : i64
      %cu = arith.select %lw2, %cu0, %c : i64
      // (byte, found 1 / end 0 / non-ASCII 2)
      %f:2 = scf.while (%j = %b, %r = %c1) : (i64, i64) -> (i64, i64) {
        %in = arith.cmpi ult, %j, %len : i64
        %look = arith.cmpi eq, %r, %c1 : i64
        %g = arith.andi %in, %look : i1
        scf.condition(%g) %j, %r : i64, i64
      } do {
      ^bb0(%j: i64, %r: i64):
        %x = func.call @ld8u(%s, %j) : (!llvm.ptr, i64) -> i64
        %hi = arith.cmpi uge, %x, %c128 : i64
        %e1 = arith.cmpi eq, %x, %c : i64
        %e2 = arith.cmpi eq, %x, %cu : i64
        %hit = arith.ori %e1, %e2 : i1
        %j1 = arith.addi %j, %c1 : i64
        // 3: found (stop), 2: non-ASCII (stop), 1: keep scanning
        %r1 = arith.select %hit, %c3, %c1 : i64
        %r2 = arith.select %hi, %c2, %r1 : i64
        %stop = arith.cmpi ne, %r2, %c1 : i64
        %jn = arith.select %stop, %j, %j1 : i64
        scf.yield %jn, %r2 : i64, i64
      }
      %found = arith.cmpi eq, %f#1, %c3 : i64
      %nonascii = arith.cmpi eq, %f#1, %c2 : i64
      %isfirst = arith.cmpi eq, %k, %c0 : i64
      %first1 = arith.select %isfirst, %f#0, %first : i64
      %st1 = arith.select %found, %c1, %c0 : i64
      %st2 = arith.select %nonascii, %c2, %st1 : i64
      %k1 = arith.addi %k, %c1 : i64
      %b1 = arith.addi %f#0, %c1 : i64
      scf.yield %k1, %b1, %first1, %f#0, %st2 : i64, i64, i64, i64, i64
    }
    %ok = arith.cmpi eq, %w#4, %c1 : i64
    %res = scf.if %ok -> (i64) {
      // The last occurrence of the last character after w#3 (or a
      // non-ASCII byte there: the window runs to the end).
      %mm1 = arith.subi %m, %c1 : i64
      %c = func.call @ld32(%cps, %mm1) : (!llvm.ptr, i64) -> i64
      %l0 = arith.cmpi uge, %c, %c97 : i64
      %l1 = arith.cmpi ule, %c, %c122 : i64
      %lw = arith.andi %l0, %l1 : i1
      %lw2 = arith.andi %lw, %fold : i1
      %cu0 = arith.subi %c, %c32 : i64
      %cu = arith.select %lw2, %cu0, %c : i64
      %last1 = arith.addi %w#3, %c1 : i64
      %e:2 = scf.while (%j = %len, %end = %last1) : (i64, i64) -> (i64, i64) {
        %in = arith.cmpi ugt, %j, %last1 : i64
        scf.condition(%in) %j, %end : i64, i64
      } do {
      ^bb0(%j: i64, %end: i64):
        %jm = arith.subi %j, %c1 : i64
        %x = func.call @ld8u(%s, %jm) : (!llvm.ptr, i64) -> i64
        %hi = arith.cmpi uge, %x, %c128 : i64
        %e1 = arith.cmpi eq, %x, %c : i64
        %e2 = arith.cmpi eq, %x, %cu : i64
        %hit = arith.ori %e1, %e2 : i1
        %e3 = arith.select %hit, %j, %end : i64
        %e4 = arith.select %hi, %len, %e3 : i64
        %stop = arith.ori %hit, %hi : i1
        %jn = arith.select %stop, %last1, %jm : i64
        scf.yield %jn, %e4 : i64, i64
      }
      %pos0 = arith.cmpi ugt, %w#2, %c0 : i64
      %fm1 = arith.subi %w#2, %c1 : i64
      %lo = arith.select %pos0, %fm1, %c0 : i64
      %w1 = llvm.getelementptr %win[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %lo, %win : i64, !llvm.ptr
      llvm.store %e#1, %w1 : i64, !llvm.ptr
      scf.yield %c1 : i64
    } else {
      scf.yield %w#4 : i64
    }
    return %res : i64
  }

  //===-- optimal alignment (fzf FuzzyMatchV2) ------------------------------===//

  // Scores s[lo, hi) against the pattern; -1 no match, -2 the window or
  // matrix exceeds @FZ_MAX_TEXT / @FZ_MAX_CELLS (the caller goes greedy).
  func.func private @fz_optimal(%pp: !llvm.ptr, %s: !llvm.ptr, %lo: i64, %hi: i64, %pos: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %false = arith.constant false
    %true = arith.constant true
    %maxt = layout.constant @FZ_MAX_TEXT
    %maxc = layout.constant @FZ_MAX_CELLS
    %maxp = layout.constant @FZ_MAX_PATTERN
    %smatch = layout.constant @FZ_SCORE_MATCH
    %gstart = layout.constant @FZ_GAP_START
    %gext = layout.constant @FZ_GAP_EXT
    %bbound = layout.constant @FZ_BONUS_BOUNDARY
    %bcons = layout.constant @FZ_BONUS_CONSECUTIVE
    %fmult = layout.constant @FZ_FIRST_MULT
    %kwhite = layout.constant @FZ_WHITE
    %cpb = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    // Window code points (folded), their byte offsets from lo, bonuses,
    // row 0 scores and run lengths, first occurrences; the matrix.
    %T = llvm.alloca %maxt x i32 : (i64) -> !llvm.ptr
    %O = llvm.alloca %maxt x i16 : (i64) -> !llvm.ptr
    %B = llvm.alloca %maxt x i8 : (i64) -> !llvm.ptr
    %H0 = llvm.alloca %maxt x i16 : (i64) -> !llvm.ptr
    %C0 = llvm.alloca %maxt x i8 : (i64) -> !llvm.ptr
    %F = llvm.alloca %maxp x i16 : (i64) -> !llvm.ptr
    %H = llvm.alloca %maxc x i16 : (i64) -> !llvm.ptr
    %C = llvm.alloca %maxc x i8 : (i64) -> !llvm.ptr
    %m = layout.load %pp, @fz_pat::@n : !llvm.ptr -> i64
    %cs = layout.load %pp, @fz_pat::@cs : !llvm.ptr -> i64
    %P = layout.addr %pp, @fz_pat::@cp : !llvm.ptr
    %mm1 = arith.subi %m, %c1 : i64
    %one = arith.cmpi eq, %m, %c1 : i64
    %pc0 = func.call @ld32(%P, %c0) : (!llvm.ptr, i64) -> i64
    // Phase 2: decode, classes, bonuses, first occurrences, row 0.
    // (byte, N, pidx, pchar, lastIdx, prevClass, prevH0, inGap, maxScore,
    //  maxPos, state: 0 running, 1 stopped early, 2 too long)
    %p2:11 = scf.while (%b = %lo, %n = %c0, %pidx = %c0, %pch = %pc0, %last = %c0, %prev = %kwhite, %ph0 = %c0, %gap = %false, %ms = %c0, %mp = %c0, %st = %c0)
        : (i64, i64, i64, i64, i64, i64, i64, i1, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i1, i64, i64, i64) {
      %more = arith.cmpi ult, %b, %hi : i64
      %run = arith.cmpi eq, %st, %c0 : i64
      %go = arith.andi %more, %run : i1
      scf.condition(%go) %b, %n, %pidx, %pch, %last, %prev, %ph0, %gap, %ms, %mp, %st : i64, i64, i64, i64, i64, i64, i64, i1, i64, i64, i64
    } do {
    ^bb0(%b: i64, %n: i64, %pidx: i64, %pch: i64, %last: i64, %prev: i64, %ph0: i64, %gap: i1, %ms: i64, %mp: i64, %st: i64):
      %full = arith.cmpi eq, %n, %maxt : i64
      %r:11 = scf.if %full -> (i64, i64, i64, i64, i64, i64, i64, i1, i64, i64, i64) {
        %c2 = arith.constant 2 : i64
        scf.yield %b, %n, %pidx, %pch, %last, %prev, %ph0, %gap, %ms, %mp, %c2 : i64, i64, i64, i64, i64, i64, i64, i1, i64, i64, i64
      } else {
        %d:2 = func.call @fz_dec(%s, %hi, %b, %cpb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64)
        %cls = func.call @fz_class(%d#0) : (i64) -> i64
        %ch = func.call @fz_fold(%d#0, %cs) : (i64, i64) -> i64
        func.call @st32(%T, %n, %ch) : (!llvm.ptr, i64, i64) -> ()
        %rel = arith.subi %b, %lo : i64
        func.call @st16(%O, %n, %rel) : (!llvm.ptr, i64, i64) -> ()
        %bonus = func.call @fz_bonus_of(%prev, %cls) : (i64, i64) -> i64
        func.call @st8(%B, %n, %bonus) : (!llvm.ptr, i64, i64) -> ()
        %eqp = arith.cmpi eq, %ch, %pch : i64
        %room = arith.cmpi ult, %pidx, %m : i64
        %take = arith.andi %eqp, %room : i1
        scf.if %take {
          func.call @st16(%F, %pidx, %n) : (!llvm.ptr, i64, i64) -> ()
        }
        %pidx1 = arith.addi %pidx, %c1 : i64
        %np = arith.select %take, %pidx1, %pidx : i64
        %ni = arith.minui %np, %mm1 : i64
        %npc0 = func.call @ld32(%P, %ni) : (!llvm.ptr, i64) -> i64
        %npc = arith.select %take, %npc0, %pch : i64
        %nlast = arith.select %eqp, %n, %last : i64
        %eq0 = arith.cmpi eq, %ch, %pc0 : i64
        %bm = arith.muli %bonus, %fmult : i64
        %sc = arith.addi %smatch, %bm : i64
        %pen = arith.select %gap, %gext, %gstart : i64
        %g0 = arith.addi %ph0, %pen : i64
        %g1 = arith.maxsi %g0, %c0 : i64
        %h = arith.select %eq0, %sc, %g1 : i64
        %cc = arith.extui %eq0 : i1 to i64
        func.call @st16(%H0, %n, %h) : (!llvm.ptr, i64, i64) -> ()
        func.call @st8(%C0, %n, %cc) : (!llvm.ptr, i64, i64) -> ()
        %t1 = arith.andi %one, %eq0 : i1
        %better = arith.cmpi sgt, %sc, %ms : i64
        %upd = arith.andi %t1, %better : i1
        %nms = arith.select %upd, %sc, %ms : i64
        %nmp = arith.select %upd, %n, %mp : i64
        %strong = arith.cmpi sge, %bonus, %bbound : i64
        %stop = arith.andi %upd, %strong : i1
        %nst = arith.extui %stop : i1 to i64
        %ngap = arith.xori %eq0, %true : i1
        %n1 = arith.addi %n, %c1 : i64
        scf.yield %d#1, %n1, %np, %npc, %nlast, %cls, %h, %ngap, %nms, %nmp, %nst : i64, i64, i64, i64, i64, i64, i64, i1, i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2, %r#3, %r#4, %r#5, %r#6, %r#7, %r#8, %r#9, %r#10 : i64, i64, i64, i64, i64, i64, i64, i1, i64, i64, i64
    }
    %c2 = arith.constant 2 : i64
    %toolong = arith.cmpi eq, %p2#10, %c2 : i64
    %nomatch = arith.cmpi ne, %p2#2, %m : i64
    %res = scf.if %toolong -> (i64) {
      scf.yield %cm2 : i64
    } else {
      %r = scf.if %nomatch -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %r1 = scf.if %one -> (i64) {
          %null = llvm.mlir.zero : !llvm.ptr
          %haspos = llvm.icmp "ne" %pos, %null : !llvm.ptr
          %wantn = arith.cmpi sgt, %cap, %c0 : i64
          %want = arith.andi %haspos, %wantn : i1
          scf.if %want {
            %o0 = func.call @ld16u(%O, %p2#9) : (!llvm.ptr, i64) -> i64
            %o = arith.addi %o0, %lo : i64
            llvm.store %o, %pos : i64, !llvm.ptr
          }
          scf.yield %p2#8 : i64
        } else {
          %v = func.call @fz_matrix(%pp, %T, %O, %B, %H0, %C0, %F, %H, %C, %p2#4, %lo, %pos, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          scf.yield %v : i64
        }
        scf.yield %r1 : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  // Phases 3 and 4 of fzf v2 for M >= 2 over the decoded window: the
  // score matrix H and run lengths C (row i, column j - F[0]), then the
  // backtrace into pos.  Returns the score or -2 when the matrix exceeds
  // @FZ_MAX_CELLS.
  func.func private @fz_matrix(%pp: !llvm.ptr, %T: !llvm.ptr, %O: !llvm.ptr, %B: !llvm.ptr, %H0: !llvm.ptr, %C0: !llvm.ptr, %F: !llvm.ptr, %H: !llvm.ptr, %C: !llvm.ptr, %last: i64, %lo: i64, %pos: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm2 = arith.constant -2 : i64
    %false = arith.constant false
    %true = arith.constant true
    %maxc = layout.constant @FZ_MAX_CELLS
    %smatch = layout.constant @FZ_SCORE_MATCH
    %gstart = layout.constant @FZ_GAP_START
    %gext = layout.constant @FZ_GAP_EXT
    %bbound = layout.constant @FZ_BONUS_BOUNDARY
    %bcons = layout.constant @FZ_BONUS_CONSECUTIVE
    %m = layout.load %pp, @fz_pat::@n : !llvm.ptr -> i64
    %P = layout.addr %pp, @fz_pat::@cp : !llvm.ptr
    %mm1 = arith.subi %m, %c1 : i64
    %f0 = func.call @ld16u(%F, %c0) : (!llvm.ptr, i64) -> i64
    %w0 = arith.subi %last, %f0 : i64
    %width = arith.addi %w0, %c1 : i64
    %cells = arith.muli %width, %m : i64
    %big = arith.cmpi ugt, %cells, %maxc : i64
    %res = scf.if %big -> (i64) {
      scf.yield %cm2 : i64
    } else {
      scf.for %j = %c0 to %width step %c1 : i64 {
        %col = arith.addi %f0, %j : i64
        %h = func.call @ld16(%H0, %col) : (!llvm.ptr, i64) -> i64
        %cc = func.call @ld8(%C0, %col) : (!llvm.ptr, i64) -> i64
        func.call @st16(%H, %j, %h) : (!llvm.ptr, i64, i64) -> ()
        func.call @st8(%C, %j, %cc) : (!llvm.ptr, i64, i64) -> ()
      }
      %last1 = arith.addi %last, %c1 : i64
      // Rows 1 .. M-1; the best score and its column in the last row.
      %best:2 = scf.for %pi = %c1 to %m step %c1 iter_args(%ms = %c0, %mp = %c0) -> (i64, i64) : i64 {
        %f = func.call @ld16u(%F, %pi) : (!llvm.ptr, i64) -> i64
        %pc = func.call @ld32(%P, %pi) : (!llvm.ptr, i64) -> i64
        %row = arith.muli %pi, %width : i64
        %prow = arith.subi %row, %width : i64
        %lastrow = arith.cmpi eq, %pi, %mm1 : i64
        %fj = arith.subi %f, %f0 : i64
        %hl = arith.addi %row, %fj : i64
        %hl0 = arith.subi %hl, %c1 : i64
        func.call @st16(%H, %hl0, %c0) : (!llvm.ptr, i64, i64) -> ()
        %rr:3 = scf.for %col = %f to %last1 step %c1 iter_args(%gap = %false, %bs = %ms, %bp = %mp) -> (i1, i64, i64) : i64 {
          %j0 = arith.subi %col, %f0 : i64
          %cell = arith.addi %row, %j0 : i64
          %left = arith.subi %cell, %c1 : i64
          %dj = arith.subi %j0, %c1 : i64
          %diag = arith.addi %prow, %dj : i64
          %hleft = func.call @ld16(%H, %left) : (!llvm.ptr, i64) -> i64
          %pen = arith.select %gap, %gext, %gstart : i64
          %s2 = arith.addi %hleft, %pen : i64
          %ch = func.call @ld32(%T, %col) : (!llvm.ptr, i64) -> i64
          %eq = arith.cmpi eq, %ch, %pc : i64
          %sc:2 = scf.if %eq -> (i64, i64) {
            %hd = func.call @ld16(%H, %diag) : (!llvm.ptr, i64) -> i64
            %s1a = arith.addi %hd, %smatch : i64
            %b0 = func.call @ld8(%B, %col) : (!llvm.ptr, i64) -> i64
            %cd = func.call @ld8(%C, %diag) : (!llvm.ptr, i64) -> i64
            %cons0 = arith.addi %cd, %c1 : i64
            %run = arith.cmpi sgt, %cons0, %c1 : i64
            %adj:2 = scf.if %run -> (i64, i64) {
              %fi0 = arith.subi %col, %cons0 : i64
              %fi = arith.addi %fi0, %c1 : i64
              %fb = func.call @ld8(%B, %fi) : (!llvm.ptr, i64) -> i64
              %st = arith.cmpi sge, %b0, %bbound : i64
              %gt = arith.cmpi sgt, %b0, %fb : i64
              %brk = arith.andi %st, %gt : i1
              %mx0 = arith.maxsi %b0, %bcons : i64
              %mx = arith.maxsi %mx0, %fb : i64
              %nb = arith.select %brk, %b0, %mx : i64
              %nc = arith.select %brk, %c1, %cons0 : i64
              scf.yield %nb, %nc : i64, i64
            } else {
              scf.yield %b0, %cons0 : i64, i64
            }
            %sb = arith.addi %s1a, %adj#0 : i64
            %lose = arith.cmpi slt, %sb, %s2 : i64
            %sraw = arith.addi %s1a, %b0 : i64
            %s1 = arith.select %lose, %sraw, %sb : i64
            %cons = arith.select %lose, %c0, %adj#1 : i64
            scf.yield %s1, %cons : i64, i64
          } else {
            scf.yield %c0, %c0 : i64, i64
          }
          func.call @st8(%C, %cell, %sc#1) : (!llvm.ptr, i64, i64) -> ()
          %ngap = arith.cmpi slt, %sc#0, %s2 : i64
          %mx1 = arith.maxsi %sc#0, %s2 : i64
          %score = arith.maxsi %mx1, %c0 : i64
          %gt = arith.cmpi sgt, %score, %bs : i64
          %upd = arith.andi %lastrow, %gt : i1
          %nbs = arith.select %upd, %score, %bs : i64
          %nbp = arith.select %upd, %col, %bp : i64
          func.call @st16(%H, %cell, %score) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %ngap, %nbs, %nbp : i1, i64, i64
        }
        scf.yield %rr#1, %rr#2 : i64, i64
      }
      // Backtrace (fzf phase 4): positions from the last pattern
      // character back to the first.
      %null = llvm.mlir.zero : !llvm.ptr
      %haspos = llvm.icmp "ne" %pos, %null : !llvm.ptr
      %wantn = arith.cmpi sgt, %cap, %c0 : i64
      %want = arith.andi %haspos, %wantn : i1
      scf.if %want {
        %bt:4 = scf.while (%i = %mm1, %j = %best#1, %pref = %true, %done = %false) : (i64, i64, i1, i1) -> (i64, i64, i1, i1) {
          %go = arith.xori %done, %true : i1
          scf.condition(%go) %i, %j, %pref, %done : i64, i64, i1, i1
        } do {
        ^bb0(%i: i64, %j: i64, %pref: i1, %done: i1):
          %I = arith.muli %i, %width : i64
          %j0 = arith.subi %j, %f0 : i64
          %cell = arith.addi %I, %j0 : i64
          %s = func.call @ld16(%H, %cell) : (!llvm.ptr, i64) -> i64
          %fi = func.call @ld16u(%F, %i) : (!llvm.ptr, i64) -> i64
          %ipos = arith.cmpi sgt, %i, %c0 : i64
          %jge = arith.cmpi sge, %j, %fi : i64
          %c1ok = arith.andi %ipos, %jge : i1
          %s1 = scf.if %c1ok -> (i64) {
            %d0 = arith.subi %cell, %width : i64
            %d = arith.subi %d0, %c1 : i64
            %v = func.call @ld16(%H, %d) : (!llvm.ptr, i64) -> i64
            scf.yield %v : i64
          } else {
            scf.yield %c0 : i64
          }
          %jgt = arith.cmpi sgt, %j, %fi : i64
          %s2 = scf.if %jgt -> (i64) {
            %l = arith.subi %cell, %c1 : i64
            %v = func.call @ld16(%H, %l) : (!llvm.ptr, i64) -> i64
            scf.yield %v : i64
          } else {
            scf.yield %c0 : i64
          }
          %a = arith.cmpi sgt, %s, %s1 : i64
          %b1 = arith.cmpi sgt, %s, %s2 : i64
          %b2 = arith.cmpi eq, %s, %s2 : i64
          %b3 = arith.andi %b2, %pref : i1
          %b4 = arith.ori %b1, %b3 : i1
          %take = arith.andi %a, %b4 : i1
          %icap = arith.cmpi slt, %i, %cap : i64
          %rec = arith.andi %take, %icap : i1
          scf.if %rec {
            %o0 = func.call @ld16u(%O, %j) : (!llvm.ptr, i64) -> i64
            %o = arith.addi %o0, %lo : i64
            func.call @st64(%pos, %i, %o) : (!llvm.ptr, i64, i64) -> ()
          }
          %izero = arith.cmpi eq, %i, %c0 : i64
          %fin = arith.andi %take, %izero : i1
          %im1 = arith.subi %i, %c1 : i64
          %dec = arith.andi %take, %ipos : i1
          %ni = arith.select %dec, %im1, %i : i64
          // preferMatch = C[I+j0] > 1 || row+1 < M && j < lastIdx &&
          //   j+1 >= F[row+1] && C[I+width+j0+1] > 0
          %cc = func.call @ld8(%C, %cell) : (!llvm.ptr, i64) -> i64
          %p1 = arith.cmpi sgt, %cc, %c1 : i64
          %i1 = arith.addi %i, %c1 : i64
          %below = arith.cmpi slt, %i1, %m : i64
          %jl = arith.cmpi slt, %j, %last : i64
          %bj = arith.andi %below, %jl : i1
          %p2 = scf.if %bj -> (i1) {
            %fn = func.call @ld16u(%F, %i1) : (!llvm.ptr, i64) -> i64
            %j1 = arith.addi %j, %c1 : i64
            %ge = arith.cmpi sge, %j1, %fn : i64
            %q = scf.if %ge -> (i1) {
              %dn0 = arith.addi %cell, %width : i64
              %dn = arith.addi %dn0, %c1 : i64
              %cv = func.call @ld8(%C, %dn) : (!llvm.ptr, i64) -> i64
              %pz = arith.cmpi sgt, %cv, %c0 : i64
              scf.yield %pz : i1
            } else {
              scf.yield %false : i1
            }
            scf.yield %q : i1
          } else {
            scf.yield %false : i1
          }
          %npref = arith.ori %p1, %p2 : i1
          %nj = arith.subi %j, %c1 : i64
          scf.yield %ni, %nj, %npref, %fin : i64, i64, i1, i1
        }
      }
      scf.yield %best#0 : i64
    }
    return %res : i64
  }

  //===-- greedy fallback (fzf FuzzyMatchV1 + calculateScore) ---------------===//

  func.func private @fz_greedy(%pp: !llvm.ptr, %s: !llvm.ptr, %len: i64, %pos: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %smatch = layout.constant @FZ_SCORE_MATCH
    %gstart = layout.constant @FZ_GAP_START
    %gext = layout.constant @FZ_GAP_EXT
    %bbound = layout.constant @FZ_BONUS_BOUNDARY
    %bcons = layout.constant @FZ_BONUS_CONSECUTIVE
    %fmult = layout.constant @FZ_FIRST_MULT
    %kwhite = layout.constant @FZ_WHITE
    %cpb = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %m = layout.load %pp, @fz_pat::@n : !llvm.ptr -> i64
    %cs = layout.load %pp, @fz_pat::@cs : !llvm.ptr -> i64
    %P = layout.addr %pp, @fz_pat::@cp : !llvm.ptr
    // Forward: the earliest end of a match.
    %fw:3 = scf.while (%b = %c0, %pidx = %c0, %end = %cm1) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %b, %len : i64
      %open = arith.cmpi slt, %end, %c0 : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %b, %pidx, %end : i64, i64, i64
    } do {
    ^bb0(%b: i64, %pidx: i64, %end: i64):
      %d:2 = func.call @fz_dec(%s, %len, %b, %cpb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64)
      %ch = func.call @fz_fold(%d#0, %cs) : (i64, i64) -> i64
      %pc = func.call @ld32(%P, %pidx) : (!llvm.ptr, i64) -> i64
      %eq = arith.cmpi eq, %ch, %pc : i64
      %p1 = arith.addi %pidx, %c1 : i64
      %np = arith.select %eq, %p1, %pidx : i64
      %all = arith.cmpi eq, %np, %m : i64
      %ne = arith.select %all, %d#1, %end : i64
      scf.yield %d#1, %np, %ne : i64, i64, i64
    }
    %found = arith.cmpi sge, %fw#2, %c0 : i64
    %res = scf.if %found -> (i64) {
      // Backward from the end: the latest start.
      %mm1 = arith.subi %m, %c1 : i64
      %bw:3 = scf.while (%e = %fw#2, %pidx = %mm1, %start = %cm1) : (i64, i64, i64) -> (i64, i64, i64) {
        %open = arith.cmpi slt, %start, %c0 : i64
        scf.condition(%open) %e, %pidx, %start : i64, i64, i64
      } do {
      ^bb0(%e: i64, %pidx: i64, %start: i64):
        %b = func.call @utf8_prev(%s, %len, %e) : (!llvm.ptr, i64, i64) -> i64
        %d:2 = func.call @fz_dec(%s, %len, %b, %cpb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64)
        %ch = func.call @fz_fold(%d#0, %cs) : (i64, i64) -> i64
        %pc = func.call @ld32(%P, %pidx) : (!llvm.ptr, i64) -> i64
        %eq = arith.cmpi eq, %ch, %pc : i64
        %p1 = arith.subi %pidx, %c1 : i64
        %np = arith.select %eq, %p1, %pidx : i64
        %done = arith.cmpi slt, %np, %c0 : i64
        %ns = arith.select %done, %b, %start : i64
        scf.yield %b, %np, %ns : i64, i64, i64
      }
      %atstart = arith.cmpi eq, %bw#2, %c0 : i64
      %prev0 = scf.if %atstart -> (i64) {
        scf.yield %kwhite : i64
      } else {
        %pb = func.call @utf8_prev(%s, %len, %bw#2) : (!llvm.ptr, i64, i64) -> i64
        %d:2 = func.call @fz_dec(%s, %len, %pb, %cpb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64)
        %k = func.call @fz_class(%d#0) : (i64) -> i64
        scf.yield %k : i64
      }
      %null = llvm.mlir.zero : !llvm.ptr
      %haspos = llvm.icmp "ne" %pos, %null : !llvm.ptr
      // calculateScore over [sidx, eidx):
      // (byte, pidx, score, inGap, consecutive, firstBonus, prevClass)
      %sc:7 = scf.while (%b = %bw#2, %pidx = %c0, %score = %c0, %gap = %false, %cons = %c0, %fb = %c0, %prev = %prev0) : (i64, i64, i64, i1, i64, i64, i64) -> (i64, i64, i64, i1, i64, i64, i64) {
        %more = arith.cmpi ult, %b, %fw#2 : i64
        scf.condition(%more) %b, %pidx, %score, %gap, %cons, %fb, %prev : i64, i64, i64, i1, i64, i64, i64
      } do {
      ^bb0(%b: i64, %pidx: i64, %score: i64, %gap: i1, %cons: i64, %fb: i64, %prev: i64):
        %d:2 = func.call @fz_dec(%s, %len, %b, %cpb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> (i64, i64)
        %cls = func.call @fz_class(%d#0) : (i64) -> i64
        %ch = func.call @fz_fold(%d#0, %cs) : (i64, i64) -> i64
        %room = arith.cmpi ult, %pidx, %m : i64
        %pi = arith.minui %pidx, %mm1 : i64
        %pc = func.call @ld32(%P, %pi) : (!llvm.ptr, i64) -> i64
        %eq0 = arith.cmpi eq, %ch, %pc : i64
        %eq = arith.andi %eq0, %room : i1
        %r:5 = scf.if %eq -> (i64, i64, i1, i64, i64) {
          %icap = arith.cmpi slt, %pidx, %cap : i64
          %rec = arith.andi %icap, %haspos : i1
          scf.if %rec {
            func.call @st64(%pos, %pidx, %b) : (!llvm.ptr, i64, i64) -> ()
          }
          %bonus0 = func.call @fz_bonus_of(%prev, %cls) : (i64, i64) -> i64
          %first = arith.cmpi eq, %cons, %c0 : i64
          %st = arith.cmpi sge, %bonus0, %bbound : i64
          %gt = arith.cmpi sgt, %bonus0, %fb : i64
          %brk = arith.andi %st, %gt : i1
          %fb1 = arith.select %brk, %bonus0, %fb : i64
          %m0 = arith.maxsi %bonus0, %fb1 : i64
          %m1 = arith.maxsi %m0, %bcons : i64
          %bonus = arith.select %first, %bonus0, %m1 : i64
          %nfb = arith.select %first, %bonus0, %fb1 : i64
          %isp0 = arith.cmpi eq, %pidx, %c0 : i64
          %bm = arith.muli %bonus, %fmult : i64
          %add = arith.select %isp0, %bm, %bonus : i64
          %s1 = arith.addi %score, %smatch : i64
          %s2 = arith.addi %s1, %add : i64
          %nc = arith.addi %cons, %c1 : i64
          %np = arith.addi %pidx, %c1 : i64
          scf.yield %np, %s2, %false, %nc, %nfb : i64, i64, i1, i64, i64
        } else {
          %pen = arith.select %gap, %gext, %gstart : i64
          %s1 = arith.addi %score, %pen : i64
          scf.yield %pidx, %s1, %true, %c0, %c0 : i64, i64, i1, i64, i64
        }
        scf.yield %d#1, %r#0, %r#1, %r#2, %r#3, %r#4, %cls : i64, i64, i64, i1, i64, i64, i64
      }
      %clamped = arith.maxsi %sc#2, %c0 : i64
      scf.yield %clamped : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %res : i64
  }

  //===-- entry points ------------------------------------------------------===//

  // Score of one text against a prepared pattern.
  // Out of line: its frame (the optimal path's buffers) stays out of the
  // callers'.
  func.func private @fz_match(%pp: !llvm.ptr, %s: !llvm.ptr, %len: i64, %pos: !llvm.ptr, %cap: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %m = layout.load %pp, @fz_pat::@n : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %m, %c0 : i64
    %short = arith.cmpi ult, %len, %m : i64
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      %r = scf.if %short -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %win = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
        %ascii = layout.load %pp, @fz_pat::@ascii : !llvm.ptr -> i64
        %isa = arith.cmpi ne, %ascii, %c0 : i64
        %pf = scf.if %isa -> (i64) {
          %v = func.call @fz_prefilter(%pp, %s, %len, %win) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %c2 : i64
        }
        %miss = arith.cmpi eq, %pf, %c0 : i64
        %r1 = scf.if %miss -> (i64) {
          scf.yield %cm1 : i64
        } else {
          %narrow = arith.cmpi eq, %pf, %c1 : i64
          %w1 = llvm.getelementptr %win[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %lo0 = llvm.load %win : !llvm.ptr -> i64
          %hi0 = llvm.load %w1 : !llvm.ptr -> i64
          %lo = arith.select %narrow, %lo0, %c0 : i64
          %hi = arith.select %narrow, %hi0, %len : i64
          %o = func.call @fz_optimal(%pp, %s, %lo, %hi, %pos, %cap) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %big = arith.cmpi eq, %o, %cm2 : i64
          %r2 = scf.if %big -> (i64) {
            %g = func.call @fz_greedy(%pp, %s, %len, %pos, %cap) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
            scf.yield %g : i64
          } else {
            scf.yield %o : i64
          }
          scf.yield %r2 : i64
        }
        scf.yield %r1 : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @fuzzy_score(%pat: !llvm.ptr, %plen: i64, %s: !llvm.ptr, %len: i64, %pos: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %psz = layout.size @fz_pat
    %pp = llvm.alloca %psz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %m = func.call @fz_prepare(%pat, %plen, %pp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %lneg = arith.cmpi slt, %len, %c0 : i64
    %m1 = arith.select %lneg, %einval, %m : i64
    %bad = arith.cmpi slt, %m1, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %m1 : i64
    } else {
      %v = func.call @fz_match(%pp, %s, %len, %pos, %cap) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
}
