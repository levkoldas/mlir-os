// FastLanes frame-of-reference tests (guest/lib/compress/ffor.mlir).
//
// test_ffor_roundtrip: blocks of every width 0..64 (constant blocks,
//   negative bases, full 64-bit spreads) and of full and partial lengths
//   pack and unpack to the same values; the frame width never exceeds the
//   spread drawn when that cannot wrap (below 62 bits); ffor_sum equals
//   the wrapping sum of the values.
// test_ffor_select: on blocks of random widths and lengths the encoded
//   range scan returns exactly the ascending positions a brute-force scan
//   of the values finds, for the block's own range (accepted whole, mode
//   1), ranges below and above it and an inverted range (rejected, mode 0,
//   no position) and random sub-ranges (compared, mode 2).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @ffor_frame(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @ffor_width(i64, i64) -> i64
  llvm.func @ffor_pack(!llvm.ptr, i64, i64, i64, !llvm.ptr)
  llvm.func @ffor_unpack(!llvm.ptr, i64, i64, !llvm.ptr)
  llvm.func @ffor_select(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ffor_sum(!llvm.ptr, i64, i64, i64) -> i64

  // xorshift64 step.
  func.func private @xs(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }
  func.func private @mask(%w: i64) -> i64 {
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
  // n values base + (random & mask(w)) into src; returns the next state.
  func.func private @fill(%src: !llvm.ptr, %n: i64, %base: i64, %w: i64, %seed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = func.call @mask(%w) : (i64) -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x2 = func.call @xs(%x) : (i64) -> i64
      %d = arith.andi %x2, %m : i64
      %v = arith.addi %base, %d : i64
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
      scf.yield %x2 : i64
    }
    return %r : i64
  }
  // Block length for trial t: full, or 1..1023.
  func.func private @len(%t: i64, %x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c1023 = arith.constant 1023 : i64
    %c1024 = arith.constant 1024 : i64
    %k = arith.remui %t, %c3 : i64
    %full = arith.cmpi eq, %k, %c0 : i64
    %r0 = arith.remui %x, %c1023 : i64
    %r1 = arith.addi %r0, %c1 : i64
    %n = arith.select %full, %c1024, %r1 : i64
    return %n : i64
  }

  func.func @test_ffor_roundtrip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c65 = arith.constant 65 : i64
    %c130 = arith.constant 130 : i64
    %c8k = arith.constant 8192 : i64
    %src = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %pk = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %fr = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %seed = arith.constant 88172645463325252 : i64
    %res:2 = scf.for %t = %c0 to %c130 step %c1 iter_args(%acc = %c0, %x = %seed) -> (i64, i64) : i64 {
      %wt = arith.remui %t, %c65 : i64
      %x1 = func.call @xs(%x) : (i64) -> i64
      %n = func.call @len(%t, %x1) : (i64, i64) -> i64
      // Bases in [-2^61, 2^61), negated on odd trials: spreads below 62
      // bits never wrap.
      %x2 = func.call @xs(%x1) : (i64) -> i64
      %todd = arith.andi %t, %c1 : i64
      %odd = arith.cmpi ne, %todd, %c0 : i64
      %bq = arith.shrsi %x2, %c2 : i64
      %nb = arith.subi %c0, %bq : i64
      %base0 = arith.select %odd, %nb, %bq : i64
      %x3 = func.call @fill(%src, %n, %base0, %wt, %x2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      llvm.call @ffor_frame(%src, %n, %fr) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      %mn = llvm.load %fr : !llvm.ptr -> i64
      %fr1 = llvm.getelementptr %fr[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %mx = llvm.load %fr1 : !llvm.ptr -> i64
      %w = llvm.call @ffor_width(%mn, %mx) : (i64, i64) -> i64
      %wok0 = arith.cmpi ule, %w, %wt : i64
      %c61 = arith.constant 61 : i64
      %wraps = arith.cmpi ugt, %wt, %c61 : i64
      %wok = arith.ori %wok0, %wraps : i1
      %a1 = llvm.call @t_expect(%acc, %wok, %c1) : (i64, i1, i64) -> i64
      llvm.call @ffor_pack(%src, %n, %mn, %w, %pk) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      llvm.call @ffor_unpack(%pk, %w, %mn, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      %cmp:2 = scf.for %i = %c0 to %n step %c1 iter_args(%bad = %c0, %sum = %c0) -> (i64, i64) : i64 {
        %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %q = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a = llvm.load %p : !llvm.ptr -> i64
        %b = llvm.load %q : !llvm.ptr -> i64
        %ne = arith.cmpi ne, %a, %b : i64
        %bad1 = arith.addi %bad, %c1 : i64
        %bad2 = arith.select %ne, %bad1, %bad : i64
        %s2 = arith.addi %sum, %a : i64
        scf.yield %bad2, %s2 : i64, i64
      }
      %a2 = llvm.call @t_expect_eq(%a1, %cmp#0, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %s = llvm.call @ffor_sum(%pk, %w, %mn, %n) : (!llvm.ptr, i64, i64, i64) -> i64
      %a3 = llvm.call @t_expect_eq(%a2, %s, %cmp#1, %c3) : (i64, i64, i64, i64) -> i64
      // Width 0 is a constant block.
      %w0 = arith.cmpi eq, %wt, %c0 : i64
      %isz = arith.cmpi eq, %w, %c0 : i64
      %t0 = arith.xori %w0, %isz : i1
      %tr = arith.constant true
      %c0ok = arith.xori %t0, %tr : i1
      %w0ok = arith.ori %c0ok, %isz : i1
      %a4 = llvm.call @t_expect(%a3, %w0ok, %c4) : (i64, i1, i64) -> i64
      scf.yield %a4, %x3 : i64, i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%pk) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %res#0 : i64
  }

  // Compares ffor_select on [lo, hi] with a brute-force scan; 0 | 1.
  func.func private @check_range(%src: !llvm.ptr, %pk: !llvm.ptr, %n: i64, %mn: i64, %mx: i64, %w: i64, %lo: i64, %hi: i64, %sel: !llvm.ptr, %wantmode: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %modep = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @ffor_select(%pk, %w, %mn, %mx, %n, %lo, %hi, %sel, %modep) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %mode = llvm.load %modep : !llvm.ptr -> i64
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%j = %c0, %bad = %c0) -> (i64, i64) : i64 {
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %a = arith.cmpi sge, %v, %lo : i64
      %b = arith.cmpi sle, %v, %hi : i64
      %in = arith.andi %a, %b : i1
      %y:2 = scf.if %in -> (i64, i64) {
        %ok = arith.cmpi ult, %j, %k : i64
        %got = scf.if %ok -> (i64) {
          %q = llvm.getelementptr %sel[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %g = llvm.load %q : !llvm.ptr -> i16
          %g64 = arith.extui %g : i16 to i64
          scf.yield %g64 : i64
        } else {
          scf.yield %cm1 : i64
        }
        %same = arith.cmpi eq, %got, %i : i64
        %b1 = arith.addi %bad, %c1 : i64
        %b2 = arith.select %same, %bad, %b1 : i64
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1, %b2 : i64, i64
      } else {
        scf.yield %j, %bad : i64, i64
      }
      scf.yield %y#0, %y#1 : i64, i64
    }
    %e1 = arith.cmpi eq, %r#0, %k : i64
    %e2 = arith.cmpi eq, %r#1, %c0 : i64
    %any = arith.cmpi slt, %wantmode, %c0 : i64
    %e3a = arith.cmpi eq, %mode, %wantmode : i64
    %e3 = arith.ori %any, %e3a : i1
    %e12 = arith.andi %e1, %e2 : i1
    %ok = arith.andi %e12, %e3 : i1
    %res = arith.select %ok, %c0, %c1 : i64
    return %res : i64
  }

  func.func @test_ffor_select() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %c8k = arith.constant 8192 : i64
    %cm1 = arith.constant -1 : i64
    %imin = arith.constant -9223372036854775808 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %src = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %pk = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %sel = llvm.call @alloc(%c8k) : (i64) -> !llvm.ptr
    %fr = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %seed = arith.constant 2463534242 : i64
    %res:2 = scf.for %t = %c0 to %c40 step %c1 iter_args(%acc = %c0, %x = %seed) -> (i64, i64) : i64 {
      %x1 = func.call @xs(%x) : (i64) -> i64
      %w0 = arith.remui %x1, %c64 : i64
      %wt = arith.addi %w0, %c1 : i64
      %x2 = func.call @xs(%x1) : (i64) -> i64
      %n = func.call @len(%t, %x2) : (i64, i64) -> i64
      %x3 = func.call @xs(%x2) : (i64) -> i64
      %base = arith.subi %c0, %x3 : i64
      %x4 = func.call @fill(%src, %n, %base, %wt, %x3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      llvm.call @ffor_frame(%src, %n, %fr) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      %mn = llvm.load %fr : !llvm.ptr -> i64
      %fr1 = llvm.getelementptr %fr[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %mx = llvm.load %fr1 : !llvm.ptr -> i64
      %w = llvm.call @ffor_width(%mn, %mx) : (i64, i64) -> i64
      llvm.call @ffor_pack(%src, %n, %mn, %w, %pk) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
      // The block's own range: accepted whole (a constant block too).
      %b1 = func.call @check_range(%src, %pk, %n, %mn, %mx, %w, %mn, %mx, %sel, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      // Below and above it (when representable), and inverted: rejected.
      %lowroom = arith.cmpi ne, %mn, %imin : i64
      %mnm1 = arith.subi %mn, %c1 : i64
      %b2 = scf.if %lowroom -> (i64) {
        %y = func.call @check_range(%src, %pk, %n, %mn, %mx, %w, %imin, %mnm1, %sel, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %highroom = arith.cmpi ne, %mx, %imax : i64
      %mxp1 = arith.addi %mx, %c1 : i64
      %b3 = scf.if %highroom -> (i64) {
        %y = func.call @check_range(%src, %pk, %n, %mn, %mx, %w, %mxp1, %imax, %sel, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %b4 = func.call @check_range(%src, %pk, %n, %mn, %mx, %w, %mx, %mn, %sel, %cm1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      // Random sub-ranges between two of the block's values.
      %sub:2 = scf.for %k = %c0 to %c10 step %c1 iter_args(%bad = %c0, %y = %x4) -> (i64, i64) : i64 {
        %y1 = func.call @xs(%y) : (i64) -> i64
        %y2 = func.call @xs(%y1) : (i64) -> i64
        %i1 = arith.remui %y1, %n : i64
        %i2 = arith.remui %y2, %n : i64
        %p1 = llvm.getelementptr %src[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p2 = llvm.getelementptr %src[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v1 = llvm.load %p1 : !llvm.ptr -> i64
        %v2 = llvm.load %p2 : !llvm.ptr -> i64
        %lo = arith.minsi %v1, %v2 : i64
        %hi = arith.maxsi %v1, %v2 : i64
        %e = func.call @check_range(%src, %pk, %n, %mn, %mx, %w, %lo, %hi, %sel, %cm1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        %bad2 = arith.addi %bad, %e : i64
        scf.yield %bad2, %y2 : i64, i64
      }
      %s12 = arith.addi %b1, %b2 : i64
      %s34 = arith.addi %b3, %b4 : i64
      %s = arith.addi %s12, %s34 : i64
      %s5 = arith.addi %s, %sub#0 : i64
      %t1 = arith.addi %t, %c1 : i64
      %code = arith.muli %t1, %c10 : i64
      %ok = arith.cmpi eq, %s5, %c0 : i64
      %a = llvm.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %a, %sub#1 : i64, i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%pk) : (!llvm.ptr) -> ()
    llvm.call @free(%sel) : (!llvm.ptr) -> ()
    return %res#0 : i64
  }
}
