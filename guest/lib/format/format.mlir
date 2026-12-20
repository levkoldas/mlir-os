// Integer to text.  The guest's single integer formatter.
//
//   fmt_u64(ptr buf, i64 cap, i64 v, i64 base) -> i64
//       v as an unsigned number in base 2..16 (lowercase digits, no
//       prefix), NUL-terminated.  Returns the digit count, or -1 when the
//       base is out of range or the digits plus NUL do not fit in cap
//       (a cap below 1 fits nothing).
//   fmt_i64(ptr buf, i64 cap, i64 v) -> i64
//       v as a signed decimal ("-" for negatives, including INT64_MIN),
//       NUL-terminated.  Returns the length without the NUL, or -1.
//
// The digit count is computed first and the digits are written in place
// from the last one back, so nothing is reversed or copied:
//   * base 10: the count from the bit length (floor(bits * 1233 / 4096)
//     approximates log10, one comparison with a power of ten corrects it;
//     the integer log10 of Hacker's Delight, 2nd ed., 11-4), then two
//     digits per division by 100 from a 200-byte table of the pairs "00"
//     .. "99" (the method of fmt, Grisu/Dragonbox's digit generation and
//     A. Alexandrescu, "Three Optimization Tips for C++", 2012), so a
//     20-digit value takes 10 multiply-shift divisions;
//   * bases 2, 4, 8, 16: shifts and masks, the count from the bit length;
//   * other bases: repeated division.
// Time O(number of digits), space O(1).  Reentrant.
module {
  llvm.mlir.global internal constant @fmt_digits("0123456789abcdef")
  llvm.mlir.global internal constant @fmt_pairs("00010203040506070809101112131415161718192021222324252627282930313233343536373839404142434445464748495051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899")
  llvm.mlir.global internal constant @fmt_pow10(dense<[1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000, 10000000000, 100000000000, 1000000000000, 10000000000000, 100000000000000, 1000000000000000, 10000000000000000, 100000000000000000, 1000000000000000000, -8446744073709551616]> : tensor<20xi64>) : !llvm.array<20 x i64>

  // Decimal digits of v (1..20).
  func.func private @fmt_ndigits10(%v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %c1233 = arith.constant 1233 : i64
    %v1 = arith.ori %v, %c1 : i64
    %lz = math.ctlz %v1 : i64
    %bits = arith.subi %c64, %lz : i64
    %m = arith.muli %bits, %c1233 : i64
    %t = arith.shrui %m, %c12 : i64
    %tab = llvm.mlir.addressof @fmt_pow10 : !llvm.ptr
    %pp = llvm.getelementptr inbounds %tab[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p = llvm.load %pp : !llvm.ptr -> i64
    %below = arith.cmpi ult, %v, %p : i64
    %b = arith.extui %below : i1 to i64
    %t1 = arith.addi %t, %c1 : i64
    %d = arith.subi %t1, %b : i64
    %r = arith.maxui %d, %c1 : i64
    return %r : i64
  }

  // Writes the n decimal digits of v ending before buf[n].
  func.func private @fmt_dec(%buf: !llvm.ptr, %n: i64, %v: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c100 = arith.constant 100 : i64
    %pairs = llvm.mlir.addressof @fmt_pairs : !llvm.ptr
    %r:2 = scf.while (%x = %v, %pos = %n) : (i64, i64) -> (i64, i64) {
      %big = arith.cmpi uge, %x, %c100 : i64
      scf.condition(%big) %x, %pos : i64, i64
    } do {
    ^bb0(%x: i64, %pos: i64):
      %q = arith.divui %x, %c100 : i64
      %q100 = arith.muli %q, %c100 : i64
      %rem = arith.subi %x, %q100 : i64
      %ro = arith.muli %rem, %c2 : i64
      %src = llvm.getelementptr inbounds %pairs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %two = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i16
      %p2 = arith.subi %pos, %c2 : i64
      %dst = llvm.getelementptr %buf[%p2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %two, %dst {alignment = 1 : i64} : i16, !llvm.ptr
      scf.yield %q, %p2 : i64, i64
    }
    %ge10 = arith.cmpi uge, %r#0, %c10 : i64
    scf.if %ge10 {
      %ro = arith.muli %r#0, %c2 : i64
      %src = llvm.getelementptr inbounds %pairs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %two = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i16
      llvm.store %two, %buf {alignment = 1 : i64} : i16, !llvm.ptr
    } else {
      %ch = arith.addi %r#0, %c48 : i64
      %b = arith.trunci %ch : i64 to i8
      llvm.store %b, %buf : i8, !llvm.ptr
    }
    return
  }

  // Digits of v in base b (2..16, not 10) and how to write them: the shift
  // of a power-of-two base (0 for other bases).
  func.func private @fmt_ndigits(%v: i64, %b: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %bm1 = arith.subi %b, %c1 : i64
    %and = arith.andi %b, %bm1 : i64
    %pow2 = arith.cmpi eq, %and, %c0 : i64
    %r:2 = scf.if %pow2 -> (i64, i64) {
      %k = math.cttz %b : i64
      %v1 = arith.ori %v, %c1 : i64
      %lz = math.ctlz %v1 : i64
      %bits = arith.subi %c64, %lz : i64
      %n0 = arith.addi %bits, %k : i64
      %n1 = arith.subi %n0, %c1 : i64
      %n = arith.divui %n1, %k : i64
      scf.yield %n, %k : i64, i64
    } else {
      %n:2 = scf.while (%x = %v, %k = %c0) : (i64, i64) -> (i64, i64) {
        %q = arith.divui %x, %b : i64
        %k1 = arith.addi %k, %c1 : i64
        %more = arith.cmpi ne, %q, %c0 : i64
        scf.condition(%more) %q, %k1 : i64, i64
      } do {
      ^bb0(%q: i64, %k1: i64):
        scf.yield %q, %k1 : i64, i64
      }
      scf.yield %n#1, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @fmt_u64(%buf: !llvm.ptr, %cap: i64, %v: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %nul = arith.constant 0 : i8
    %lo = arith.cmpi uge, %base, %c2 : i64
    %hi = arith.cmpi ule, %base, %c16 : i64
    %valid = arith.andi %lo, %hi : i1
    cf.cond_br %valid, ^count, ^ret(%cm1 : i64)
  ^count:
    %dec = arith.cmpi eq, %base, %c10 : i64
    %nd:2 = scf.if %dec -> (i64, i64) {
      %n = func.call @fmt_ndigits10(%v) : (i64) -> i64
      scf.yield %n, %c0 : i64, i64
    } else {
      %n:2 = func.call @fmt_ndigits(%v, %base) : (i64, i64) -> (i64, i64)
      scf.yield %n#0, %n#1 : i64, i64
    }
    // The digits and the NUL: n < cap, signed (a cap below 1 fits nothing).
    %fits = arith.cmpi slt, %nd#0, %cap : i64
    cf.cond_br %fits, ^write, ^ret(%cm1 : i64)
  ^write:
    %pe = llvm.getelementptr %buf[%nd#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nul, %pe : i8, !llvm.ptr
    cf.cond_br %dec, ^dec, ^other
  ^dec:
    func.call @fmt_dec(%buf, %nd#0, %v) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%nd#0 : i64)
  ^other:
    %digits = llvm.mlir.addressof @fmt_digits : !llvm.ptr
    %shift = arith.cmpi ne, %nd#1, %c0 : i64
    %bm1 = arith.subi %base, %c1 : i64
    %last = arith.subi %nd#0, %c1 : i64
    %f = scf.for %j = %c0 to %nd#0 step %c1 iter_args(%x = %v) -> (i64) : i64 {
      %q:2 = scf.if %shift -> (i64, i64) {
        %d = arith.andi %x, %bm1 : i64
        %qq = arith.shrui %x, %nd#1 : i64
        scf.yield %d, %qq : i64, i64
      } else {
        %qq = arith.divui %x, %base : i64
        %m = arith.muli %qq, %base : i64
        %d = arith.subi %x, %m : i64
        scf.yield %d, %qq : i64, i64
      }
      %pd = llvm.getelementptr inbounds %digits[%q#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %pd : !llvm.ptr -> i8
      %pos = arith.subi %last, %j : i64
      %pb = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %ch, %pb : i8, !llvm.ptr
      scf.yield %q#1 : i64
    }
    cf.br ^ret(%nd#0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @fmt_i64(%buf: !llvm.ptr, %cap: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %minus = arith.constant 45 : i8
    %neg = arith.cmpi slt, %v, %c0 : i64
    %r = scf.if %neg -> (i64) {
      %room = arith.cmpi sgt, %cap, %c1 : i64
      %w = scf.if %room -> (i64) {
        // 0 - v as unsigned is |v|, also for INT64_MIN.
        %mag = arith.subi %c0, %v : i64
        %rest = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %cap1 = arith.subi %cap, %c1 : i64
        %n = func.call @fmt_u64(%rest, %cap1, %mag, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
        %ok = arith.cmpi sge, %n, %c0 : i64
        scf.if %ok {
          llvm.store %minus, %buf : i8, !llvm.ptr
        }
        %n1 = arith.addi %n, %c1 : i64
        %res = arith.select %ok, %n1, %cm1 : i64
        scf.yield %res : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %w : i64
    } else {
      %n = func.call @fmt_u64(%buf, %cap, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %n : i64
    }
    return %r : i64
  }
}
