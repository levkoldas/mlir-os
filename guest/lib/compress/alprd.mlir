// ALP-RD: exact encoding of binary64 values without a decimal form
// (A. Afroozeh, L. Kuffo and P. Boncz, "ALP: Adaptive Lossless
// floating-Point Compression", SIGMOD 2024, §3.4 "ALP for Real Doubles";
// [F17]), the fallback of ALP (lib/compress/alpf.mlir) for data such as
// measurements and results of arithmetic, where most values have no short
// decimal representation and would all be ALP exceptions.
//
// Every 64-bit pattern v is cut at bit R: the right part v & (2^R - 1) is
// kept whole (frame-of-reference packed by the caller,
// lib/compress/ffor.mlir) and the left part v >> R (L = 64 - R bits, at
// most 16) is replaced by its index in a dictionary of at most 8 left
// parts, packed in ceil(log2 d) bits; a value whose left part is not in
// the dictionary is an exception storing that left part (u16) and its
// position (u16), its code is 0.  Decoding ORs the dictionary entry (or
// the exception's left part) shifted by R onto the right part, so every
// pattern - NaN payloads, signed zeros, infinities, subnormals - comes
// back bit for bit: the scheme only splits bits.  The high bits of
// real-world doubles (sign, exponent, leading mantissa bits) take few
// distinct values while the low mantissa bits are noise, so the left parts
// compress to a few bits and the right parts pack at their actual range.
//
// Choice of the cut and the dictionary (the reference's sampling): up to
// 8 blocks of 1024 values spread over the input, 32 values spread over
// each (at most 256 values); for every L = 1..16 the sample's left parts
// are sorted, the 8 most frequent become the dictionary and the estimated
// size per value is R + ceil(log2 d) + 32 x exceptions / samples bits; the
// smallest estimate wins (ties: the smaller L).  The caller compares the
// actual packed size of a block under ALP-RD with ALP's and keeps the
// smaller.
//
// API (src/out: f64 arrays as raw 64-bit words; n <= 1024 for one block):
//   alprd_sample(src, n, params) -> estimated bits per 1024 values |
//       -ENOMEM (no 6 KiB scratch; params unset); params[0] = R (48..63),
//       params[1] = d (1..8), params[2 .. 2 + d) = the dictionary's left
//       parts, most frequent first (n >= 1)
//   alprd_encode(src, n, params, rights, codes, xleft, xpos) -> exceptions:
//       rights[i] (i64) the right part, codes[i] (i64) the dictionary
//       index (0 for an exception), xleft/xpos (u16) per exception
//   alprd_decode(out, n, r, d, dict, cw, w, xleft, xpos, nexc) -> 0 | -1:
//       out holds the n right parts on entry and the values on return;
//       dict d u16 left parts; cw the codes packed in the FastLanes layout
//       of width w (ffor_pack); -1 when a code is >= d, an exception's
//       position is >= n or its left part does not fit 64 - r bits
// Complexity: sample O(16 x 256 log 256) (algo.sort of the sample's left
// parts: at most 256 keys, lib/sort's sequential base case), encode O(n x d), decode O(n + exceptions); scratch
// (sample, 6 KiB), none otherwise.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  // Bits of a dictionary index for d entries: ceil(log2 d), 0 for d <= 1.
  func.func private @cbits(%d: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %one = arith.cmpi ule, %d, %c1 : i64
    %dm1 = arith.subi %d, %c1 : i64
    %lz = math.ctlz %dm1 : i64
    %b = arith.subi %c64, %lz : i64
    %r = arith.select %one, %c0, %b : i64
    return %r : i64
  }
  // The up to 8 most frequent values of the sorted a[0, n) into dict
  // (ties: the smaller value): (entries, values covered).  Runs already
  // taken are marked in used (one word per run start, scratch of n
  // words).
  func.func private @top8(%a: !llvm.ptr, %n: i64, %dict: !llvm.ptr, %used: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      func.call @st(%used, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    %r:2 = scf.for %t = %c0 to %c8 step %c1 iter_args(%d = %c0, %cov = %c0) -> (i64, i64) : i64 {
      // The longest run not taken yet: (start, length).
      %best:3 = scf.while (%i = %c0, %bs = %cm1, %bl = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi ult, %i, %n : i64
        scf.condition(%more) %i, %bs, %bl : i64, i64, i64
      } do {
      ^bb0(%i2: i64, %bs2: i64, %bl2: i64):
        %v = func.call @ld(%a, %i2) : (!llvm.ptr, i64) -> i64
        %e = scf.while (%k = %i2) : (i64) -> i64 {
          %in = arith.cmpi ult, %k, %n : i64
          %same = scf.if %in -> (i1) {
            %w = func.call @ld(%a, %k) : (!llvm.ptr, i64) -> i64
            %eq = arith.cmpi eq, %w, %v : i64
            scf.yield %eq : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.condition(%same) %k : i64
        } do {
        ^bb0(%k2: i64):
          %k3 = arith.addi %k2, %c1 : i64
          scf.yield %k3 : i64
        }
        %len = arith.subi %e, %i2 : i64
        %u = func.call @ld(%used, %i2) : (!llvm.ptr, i64) -> i64
        %free = arith.cmpi eq, %u, %c0 : i64
        %longer = arith.cmpi ugt, %len, %bl2 : i64
        %take = arith.andi %free, %longer : i1
        %nbs = arith.select %take, %i2, %bs2 : i64
        %nbl = arith.select %take, %len, %bl2 : i64
        scf.yield %e, %nbs, %nbl : i64, i64, i64
      }
      %found = arith.cmpi sge, %best#1, %c0 : i64
      %o:2 = scf.if %found -> (i64, i64) {
        func.call @st(%used, %best#1, %c1) : (!llvm.ptr, i64, i64) -> ()
        %v = func.call @ld(%a, %best#1) : (!llvm.ptr, i64) -> i64
        func.call @st(%dict, %d, %v) : (!llvm.ptr, i64, i64) -> ()
        %d1 = arith.addi %d, %c1 : i64
        %cov1 = arith.addi %cov, %best#2 : i64
        scf.yield %d1, %cov1 : i64, i64
      } else {
        scf.yield %d, %cov : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @alprd_sample(%src: !llvm.ptr, %n: i64, %params: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c1023 = arith.constant 1023 : i64
    %c1024 = arith.constant 1024 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Scratch: the sample, its left parts, run marks, a dictionary.
    %sb = arith.constant 6208 : i64
    %scr = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %scr, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %enomem = arith.constant -12 : i64
      scf.yield %enomem : i64
    } else {
      %smp = llvm.getelementptr %scr[0] : (!llvm.ptr) -> !llvm.ptr, i64
      %lft = llvm.getelementptr %scr[256] : (!llvm.ptr) -> !llvm.ptr, i64
      %used = llvm.getelementptr %scr[512] : (!llvm.ptr) -> !llvm.ptr, i64
      %dict = llvm.getelementptr %scr[768] : (!llvm.ptr) -> !llvm.ptr, i64
      // The sample: 32 values spread over each of up to 8 spread blocks.
      %n1 = arith.addi %n, %c1023 : i64
      %nblk = arith.divui %n1, %c1024 : i64
      %nb = arith.minui %nblk, %c8 : i64
      %ns = scf.for %b = %c0 to %nb step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %bm = arith.muli %b, %nblk : i64
        %bi = arith.divui %bm, %nb : i64
        %first = arith.muli %bi, %c1024 : i64
        %left = arith.subi %n, %first : i64
        %m = arith.minui %left, %c1024 : i64
        %cnt0 = arith.minui %m, %c32 : i64
        %cnt = arith.maxui %cnt0, %c1 : i64
        %stride = arith.divui %m, %cnt : i64
        %k2 = scf.for %s = %c0 to %cnt step %c1 iter_args(%kk = %k) -> (i64) : i64 {
          %off = arith.muli %s, %stride : i64
          %i = arith.addi %first, %off : i64
          %v = func.call @ld(%src, %i) : (!llvm.ptr, i64) -> i64
          func.call @st(%smp, %kk, %v) : (!llvm.ptr, i64, i64) -> ()
          %kk1 = arith.addi %kk, %c1 : i64
          scf.yield %kk1 : i64
        }
        scf.yield %k2 : i64
      }
      // (bits, L) of the best cut so far.
      %best:2 = scf.for %l = %c1 to %c17 step %c1 iter_args(%bb = %imax, %bl = %c1) -> (i64, i64) : i64 {
        %rw = arith.subi %c64, %l : i64
        scf.for %i = %c0 to %ns step %c1 : i64 {
          %v = func.call @ld(%smp, %i) : (!llvm.ptr, i64) -> i64
          %lv = arith.shrui %v, %rw : i64
          func.call @st(%lft, %i, %lv) : (!llvm.ptr, i64, i64) -> ()
        }
        algo.sort %lft, %ns
        %t:2 = func.call @top8(%lft, %ns, %dict, %used) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %exc = arith.subi %ns, %t#1 : i64
        %cw = func.call @cbits(%t#0) : (i64) -> i64
        %pv = arith.addi %rw, %cw : i64
        %bv = arith.muli %pv, %ns : i64
        %bx = arith.muli %exc, %c32 : i64
        %bits = arith.addi %bv, %bx : i64
        %better = arith.cmpi slt, %bits, %bb : i64
        scf.if %better {
          func.call @st(%params, %c0, %rw) : (!llvm.ptr, i64, i64) -> ()
          func.call @st(%params, %c1, %t#0) : (!llvm.ptr, i64, i64) -> ()
          scf.for %j = %c0 to %t#0 step %c1 : i64 {
            %dv = func.call @ld(%dict, %j) : (!llvm.ptr, i64) -> i64
            %j2 = arith.addi %j, %c2 : i64
            func.call @st(%params, %j2, %dv) : (!llvm.ptr, i64, i64) -> ()
          }
        }
        %nb2 = arith.select %better, %bits, %bb : i64
        %nl2 = arith.select %better, %l, %bl : i64
        scf.yield %nb2, %nl2 : i64, i64
      }
      llvm.call @free(%scr) : (!llvm.ptr) -> ()
      %scaled = arith.muli %best#0, %c1024 : i64
      %nsz = arith.maxui %ns, %c1 : i64
      %per = arith.divui %scaled, %nsz : i64
      scf.yield %per : i64
    }
    return %r : i64
  }

  func.func @alprd_encode(%src: !llvm.ptr, %n: i64, %params: !llvm.ptr, %rights: !llvm.ptr, %codes: !llvm.ptr, %xleft: !llvm.ptr, %xpos: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %r = func.call @ld(%params, %c0) : (!llvm.ptr, i64) -> i64
    %d = func.call @ld(%params, %c1) : (!llvm.ptr, i64) -> i64
    %one = arith.shli %c1, %r : i64
    %rmask = arith.subi %one, %c1 : i64
    %nexc = scf.for %i = %c0 to %n step %c1 iter_args(%x = %c0) -> (i64) : i64 {
      %v = func.call @ld(%src, %i) : (!llvm.ptr, i64) -> i64
      %rv = arith.andi %v, %rmask : i64
      %lv = arith.shrui %v, %r : i64
      func.call @st(%rights, %i, %rv) : (!llvm.ptr, i64, i64) -> ()
      %code = scf.for %j = %c0 to %d step %c1 iter_args(%c = %cm1) -> (i64) : i64 {
        %j2 = arith.addi %j, %c2 : i64
        %dv = func.call @ld(%params, %j2) : (!llvm.ptr, i64) -> i64
        %hit = arith.cmpi eq, %dv, %lv : i64
        %none = arith.cmpi slt, %c, %c0 : i64
        %take = arith.andi %hit, %none : i1
        %c2v = arith.select %take, %j, %c : i64
        scf.yield %c2v : i64
      }
      %miss = arith.cmpi slt, %code, %c0 : i64
      %cv = arith.select %miss, %c0, %code : i64
      func.call @st(%codes, %i, %cv) : (!llvm.ptr, i64, i64) -> ()
      %x2 = scf.if %miss -> (i64) {
        %l16 = arith.trunci %lv : i64 to i16
        %i16 = arith.trunci %i : i64 to i16
        %pl = llvm.getelementptr %xleft[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %pp = llvm.getelementptr %xpos[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %l16, %pl : i16, !llvm.ptr
        llvm.store %i16, %pp : i16, !llvm.ptr
        %x1 = arith.addi %x, %c1 : i64
        scf.yield %x1 : i64
      } else {
        scf.yield %x : i64
      }
      scf.yield %x2 : i64
    }
    return %nexc : i64
  }

  // Code i of the FastLanes-packed codes of width w (lane i mod 16, row
  // i / 16 at bit row x w of the lane's words, word k of a lane at k x 16
  // + lane).
  func.func private @code(%cw: !llvm.ptr, %w: i64, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %zero = arith.cmpi eq, %w, %c0 : i64
    %r = scf.if %zero -> (i64) {
      scf.yield %c0 : i64
    } else {
      %lane = arith.andi %i, %c15 : i64
      %row = arith.shrui %i, %c4 : i64
      %bit = arith.muli %row, %w : i64
      %k = arith.shrui %bit, %c6 : i64
      %sh = arith.andi %bit, %c63 : i64
      %k16 = arith.muli %k, %c16 : i64
      %wi = arith.addi %k16, %lane : i64
      %lo = func.call @ld(%cw, %wi) : (!llvm.ptr, i64) -> i64
      %x0 = arith.shrui %lo, %sh : i64
      %end = arith.addi %sh, %w : i64
      %spill = arith.cmpi ugt, %end, %c64 : i64
      %x = scf.if %spill -> (i64) {
        %wi2 = arith.addi %wi, %c16 : i64
        %hi = func.call @ld(%cw, %wi2) : (!llvm.ptr, i64) -> i64
        %ls = arith.subi %c64, %sh : i64
        %h = arith.shli %hi, %ls : i64
        %y = arith.ori %x0, %h : i64
        scf.yield %y : i64
      } else {
        scf.yield %x0 : i64
      }
      %full = arith.cmpi eq, %w, %c64 : i64
      %one = arith.shli %c1, %w : i64
      %m0 = arith.subi %one, %c1 : i64
      %cm1 = arith.constant -1 : i64
      %mask = arith.select %full, %cm1, %m0 : i64
      %v = arith.andi %x, %mask : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @alprd_decode(%out: !llvm.ptr, %n: i64, %r: i64, %d: i64, %dict: !llvm.ptr, %cw: !llvm.ptr, %w: i64, %xleft: !llvm.ptr, %xpos: !llvm.ptr, %nexc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %one = arith.shli %c1, %r : i64
    %rmask = arith.subi %one, %c1 : i64
    %lw = arith.subi %c64, %r : i64
    %lone = arith.shli %c1, %lw : i64
    %e1 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %code = func.call @code(%cw, %w, %i) : (!llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi ult, %code, %d : i64
      %e = scf.if %ok -> (i64) {
        %pd = llvm.getelementptr %dict[%code] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %l16 = llvm.load %pd : !llvm.ptr -> i16
        %lv = arith.extui %l16 : i16 to i64
        %hi = arith.shli %lv, %r : i64
        %rv = func.call @ld(%out, %i) : (!llvm.ptr, i64) -> i64
        %v = arith.ori %hi, %rv : i64
        func.call @st(%out, %i, %v) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %err : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %e : i64
    }
    %e2 = scf.for %k = %c0 to %nexc step %c1 iter_args(%err = %e1) -> (i64) : i64 {
      %pl = llvm.getelementptr %xleft[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %pp = llvm.getelementptr %xpos[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %l16 = llvm.load %pl : !llvm.ptr -> i16
      %p16 = llvm.load %pp : !llvm.ptr -> i16
      %lv = arith.extui %l16 : i16 to i64
      %pos = arith.extui %p16 : i16 to i64
      %okp = arith.cmpi ult, %pos, %n : i64
      %okl = arith.cmpi ult, %lv, %lone : i64
      %ok = arith.andi %okp, %okl : i1
      %e = scf.if %ok -> (i64) {
        %cur = func.call @ld(%out, %pos) : (!llvm.ptr, i64) -> i64
        %rv = arith.andi %cur, %rmask : i64
        %hi = arith.shli %lv, %r : i64
        %v = arith.ori %hi, %rv : i64
        func.call @st(%out, %pos, %v) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %err : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %e : i64
    }
    return %e2 : i64
  }
}
