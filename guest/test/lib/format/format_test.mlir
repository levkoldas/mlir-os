// fmt_u64 / fmt_i64 tests: signed decimal extremes, every supported base,
// capacity limits (the NUL must fit; a negative capacity fits nothing:
// the unsigned comparison of old wrote into it), invalid bases, and 200k
// random values in bases 10, 16, 2 and 7 against a digit-by-digit
// reference.  test_format_bench prints ns per call (x100, best of 3 runs
// of 100k calls) for random u64 and small (< 10^4) decimal values and
// random hexadecimal, for fmt_u64 and for the formatter it replaced
// (digits by one division per digit into a scratch, copied out reversed;
// kept here as @fmt_old, the baseline).  Checks return the first failing check's code
// (t_expect), 0 on success.
module {
  llvm.func @fmt_i64(!llvm.ptr, i64, i64) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @fb_head("bench fmt_u64 \00")
  llvm.mlir.global internal constant @fb_dec(" dec_random ns_x100 \00")
  llvm.mlir.global internal constant @fb_small(" dec_small ns_x100 \00")
  llvm.mlir.global internal constant @fb_hex(" hex_random ns_x100 \00")
  llvm.mlir.global internal constant @fb_old(" old \00")
  llvm.mlir.global internal constant @fb_nl("\0A\00")
  llvm.mlir.global internal constant @fb_digits("0123456789abcdef")
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @s_min("-9223372036854775808\00")
  llvm.mlir.global internal constant @s_m1("-1\00")
  llvm.mlir.global internal constant @s_zero("0\00")
  llvm.mlir.global internal constant @s_pos("12345\00")
  llvm.mlir.global internal constant @s_umax_hex("ffffffffffffffff\00")
  llvm.mlir.global internal constant @s_umax_dec("18446744073709551615\00")
  llvm.mlir.global internal constant @s_bin("11111111\00")
  llvm.mlir.global internal constant @s_oct("377\00")
  llvm.mlir.global internal constant @s_b64("1000000000000000000000000000000000000000000000000000000000000000\00")

  // Formats v into buf (cap 80): fmt_i64 when base is 0, else fmt_u64 in
  // base; returns the formatter's result.
  func.func private @fmt_into(%buf: !llvm.ptr, %v: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c80 = arith.constant 80 : i64
    %signed = arith.cmpi eq, %base, %c0 : i64
    %n = scf.if %signed -> (i64) {
      %r = llvm.call @fmt_i64(%buf, %c80, %v) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %r : i64
    } else {
      %r = llvm.call @fmt_u64(%buf, %c80, %v, %base) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %r : i64
    }
    return %n : i64
  }

  // acc' = acc, else the first failure of: the formatter returned len
  // (code), wrote the NUL-terminated expect (code + 1).
  func.func private @expect_fmt(%acc: i64, %v: i64, %base: i64, %expect: !llvm.ptr, %len: i64, %code: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x !llvm.array<80 x i8> : (i32) -> !llvm.ptr
    %n = func.call @fmt_into(%buf, %v, %base) : (!llvm.ptr, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%acc, %n, %len, %code) : (i64, i64, i64, i64) -> i64
    %l1 = arith.addi %len, %c1 : i64
    %same = func.call @t_memeq(%buf, %expect, %l1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %code1 = arith.addi %code, %c1 : i64
    %a2 = func.call @t_expect(%a1, %same, %code1) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  func.func @test_format_signed() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c20 = arith.constant 20 : i64
    %min = arith.constant -9223372036854775808 : i64
    %m1 = arith.constant -1 : i64
    %pos = arith.constant 12345 : i64
    %a = llvm.mlir.addressof @s_min : !llvm.ptr
    %b = llvm.mlir.addressof @s_m1 : !llvm.ptr
    %z = llvm.mlir.addressof @s_zero : !llvm.ptr
    %p = llvm.mlir.addressof @s_pos : !llvm.ptr
    %acc0 = arith.constant 0 : i64
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @expect_fmt(%acc0, %min, %c0, %a, %c20, %code1) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %code2 = arith.constant 3 : i64
    %acc2 = func.call @expect_fmt(%acc1, %m1, %c0, %b, %c2, %code2) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %code3 = arith.constant 5 : i64
    %acc3 = func.call @expect_fmt(%acc2, %c0, %c0, %z, %c1, %code3) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %code4 = arith.constant 7 : i64
    %acc4 = func.call @expect_fmt(%acc3, %pos, %c0, %p, %c5, %code4) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %acc4 : i64
  }

  func.func @test_format_bases() -> i64 attributes {test.pure} {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %top = arith.constant -9223372036854775808 : i64
    %umax = arith.constant -1 : i64
    %hex = llvm.mlir.addressof @s_umax_hex : !llvm.ptr
    %dec = llvm.mlir.addressof @s_umax_dec : !llvm.ptr
    %bin = llvm.mlir.addressof @s_bin : !llvm.ptr
    %oct = llvm.mlir.addressof @s_oct : !llvm.ptr
    %b64 = llvm.mlir.addressof @s_b64 : !llvm.ptr
    %acc0 = arith.constant 0 : i64
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @expect_fmt(%acc0, %umax, %c16, %hex, %c16, %code1) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %code2 = arith.constant 3 : i64
    %acc2 = func.call @expect_fmt(%acc1, %umax, %c10, %dec, %c20, %code2) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %code3 = arith.constant 5 : i64
    %acc3 = func.call @expect_fmt(%acc2, %c255, %c2, %bin, %c8, %code3) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %code4 = arith.constant 7 : i64
    %acc4 = func.call @expect_fmt(%acc3, %c255, %c8, %oct, %c3, %code4) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %code5 = arith.constant 9 : i64
    %acc5 = func.call @expect_fmt(%acc4, %top, %c2, %b64, %c64, %code5) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %acc5 : i64
  }

  // "12345" needs cap 6; cap 5 fails.  "-1" needs cap 3.  Bases 1 and 17
  // are rejected, as is a zero-capacity buffer.
  func.func @test_format_limits() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %cm1 = arith.constant -1 : i64
    %pos = arith.constant 12345 : i64
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x !llvm.array<16 x i8> : (i32) -> !llvm.ptr
    %a = llvm.call @fmt_i64(%buf, %c6, %pos) : (!llvm.ptr, i64, i64) -> i64
    %b = llvm.call @fmt_i64(%buf, %c5, %pos) : (!llvm.ptr, i64, i64) -> i64
    %c = llvm.call @fmt_i64(%buf, %c3, %cm1) : (!llvm.ptr, i64, i64) -> i64
    %d = llvm.call @fmt_i64(%buf, %c2, %cm1) : (!llvm.ptr, i64, i64) -> i64
    %e = llvm.call @fmt_u64(%buf, %c16, %pos, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %f = llvm.call @fmt_u64(%buf, %c16, %pos, %c17) : (!llvm.ptr, i64, i64, i64) -> i64
    %g = llvm.call @fmt_u64(%buf, %c0, %c0, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %g2 = llvm.call @fmt_u64(%buf, %cm1, %pos, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %g3 = llvm.call @fmt_i64(%buf, %cm1, %cm1) : (!llvm.ptr, i64, i64) -> i64
    %oka = arith.cmpi eq, %a, %c5 : i64
    %okb = arith.cmpi eq, %b, %cm1 : i64
    %okc = arith.cmpi eq, %c, %c2 : i64
    %okd = arith.cmpi eq, %d, %cm1 : i64
    %oke = arith.cmpi eq, %e, %cm1 : i64
    %okf = arith.cmpi eq, %f, %cm1 : i64
    %okg1 = arith.cmpi eq, %g, %cm1 : i64
    %okg2 = arith.cmpi eq, %g2, %cm1 : i64
    %okg3 = arith.cmpi eq, %g3, %cm1 : i64
    %okg12 = arith.andi %okg1, %okg2 : i1
    %okg = arith.andi %okg12, %okg3 : i1
    %r7 = arith.select %okg, %c0, %c7 : i64
    %r6 = arith.select %okf, %r7, %c6 : i64
    %r5 = arith.select %oke, %r6, %c5 : i64
    %r4 = arith.select %okd, %r5, %c4 : i64
    %r3 = arith.select %okc, %r4, %c3 : i64
    %r2 = arith.select %okb, %r3, %c2 : i64
    %r1 = arith.select %oka, %r2, %c1 : i64
    return %r1 : i64
  }

  func.func private @fmt_xs(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // Digits of v in base b, most significant first, NUL-terminated, into
  // ref; returns the digit count.  Plain repeated division.
  func.func private @fmt_ref(%ref: !llvm.ptr, %v: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c87 = arith.constant 87 : i64
    %nul = arith.constant 0 : i8
    // Count the digits.
    %cnt:2 = scf.while (%x = %v, %k = %c0) : (i64, i64) -> (i64, i64) {
      %q = arith.divui %x, %b : i64
      %k1 = arith.addi %k, %c1 : i64
      %more = arith.cmpi ne, %q, %c0 : i64
      scf.condition(%more) %q, %k1 : i64, i64
    } do {
    ^bb0(%q: i64, %k1: i64):
      scf.yield %q, %k1 : i64, i64
    }
    %e = scf.for %i = %c0 to %cnt#1 step %c1 iter_args(%x = %v) -> (i64) : i64 {
      %d = arith.remui %x, %b : i64
      %dec = arith.cmpi ult, %d, %c10 : i64
      %off = arith.select %dec, %c48, %c87 : i64
      %ch = arith.addi %d, %off : i64
      %t = arith.trunci %ch : i64 to i8
      %pi = arith.subi %cnt#1, %i : i64
      %pos = arith.subi %pi, %c1 : i64
      %p = llvm.getelementptr %ref[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %t, %p : i8, !llvm.ptr
      %q = arith.divui %x, %b : i64
      scf.yield %q : i64
    }
    %pe = llvm.getelementptr %ref[%cnt#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nul, %pe : i8, !llvm.ptr
    return %cnt#1 : i64
  }

  // 200k values (random u64, shifted down by a random amount so every
  // length occurs) in bases 10, 16, 2 and 7: fmt_u64 matches fmt_ref.
  func.func @test_format_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c80 = arith.constant 80 : i64
    %n = arith.constant 200000 : i64
    %seed = arith.constant 88172645463325252 : i64
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x !llvm.array<80 x i8> : (i32) -> !llvm.ptr
    %ref = llvm.alloca %one x !llvm.array<80 x i8> : (i32) -> !llvm.ptr
    %bases = arith.constant dense<[10, 16, 2, 7]> : vector<4xi64>
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed, %e = %c0) -> (i64, i64) : i64 {
      %x1 = func.call @fmt_xs(%x) : (i64) -> i64
      %x2 = func.call @fmt_xs(%x1) : (i64) -> i64
      %sh = arith.andi %x2, %c63 : i64
      %v = arith.shrui %x1, %sh : i64
      %bi = arith.andi %i, %c3 : i64
      %bx = arith.index_cast %bi : i64 to index
      %b = vector.extract %bases[%bx] : i64 from vector<4xi64>
      %k = llvm.call @fmt_u64(%buf, %c80, %v, %b) : (!llvm.ptr, i64, i64, i64) -> i64
      %kr = func.call @fmt_ref(%ref, %v, %b) : (!llvm.ptr, i64, i64) -> i64
      %kr1 = arith.addi %kr, %c1 : i64
      %same = func.call @t_memeq(%buf, %ref, %kr1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %len = arith.cmpi eq, %k, %kr : i64
      %ok = arith.andi %same, %len : i1
      %e1 = func.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %x2, %e1 : i64, i64
    }
    return %r#1 : i64
  }

  // The formatter fmt_u64 replaced (the bench's baseline): digits by one
  // division each, least significant first into a 64-byte scratch, then
  // copied out reversed.
  func.func private @fmt_old(%buf: !llvm.ptr, %cap: i64, %v: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %nul = arith.constant 0 : i8
    %one = arith.constant 1 : i32
    %digits = llvm.mlir.addressof @fb_digits : !llvm.ptr
    %rev = llvm.alloca %one x !llvm.array<64 x i8> : (i32) -> !llvm.ptr
    %loop:2 = scf.while (%x = %v, %i = %c0) : (i64, i64) -> (i64, i64) {
      %d = arith.remui %x, %base : i64
      %pd = llvm.getelementptr %digits[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %pd : !llvm.ptr -> i8
      %pr = llvm.getelementptr %rev[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %ch, %pr : i8, !llvm.ptr
      %q = arith.divui %x, %base : i64
      %i1 = arith.addi %i, %c1 : i64
      %more = arith.cmpi ne, %q, %c0 : i64
      scf.condition(%more) %q, %i1 : i64, i64
    } do {
    ^bb0(%q: i64, %i1: i64):
      scf.yield %q, %i1 : i64, i64
    }
    %fits = arith.cmpi slt, %loop#1, %cap : i64
    %w = scf.if %fits -> (i64) {
      %nm = arith.subi %loop#1, %c1 : i64
      scf.for %j = %c0 to %loop#1 step %c1 : i64 {
        %src = arith.subi %nm, %j : i64
        %ps = llvm.getelementptr %rev[%src] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ch = llvm.load %ps : !llvm.ptr -> i8
        %pd = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %ch, %pd : i8, !llvm.ptr
      }
      %pe = llvm.getelementptr %buf[%loop#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %nul, %pe : i8, !llvm.ptr
      scf.yield %loop#1 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %w : i64
  }

  // ns x100 per call: best of 3 runs of 100k calls on values v(i) of base
  // b.  mode 0: random u64, 1: random below 10^4; old: the baseline.
  // Also returns a checksum of every output (length and first and last
  // characters), which must agree between the two formatters (and keeps
  // the calls from being optimised away).
  func.func private @fmt_bench_one(%b: i64, %mode: i64, %old: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c100 = arith.constant 100 : i64
    %c10000 = arith.constant 10000 : i64
    %n = arith.constant 100000 : i64
    %max = arith.constant 9223372036854775807 : i64
    %seed = arith.constant 2463534242 : i64
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x !llvm.array<80 x i8> : (i32) -> !llvm.ptr
    %small = arith.cmpi eq, %mode, %c1 : i64
    %best:2 = scf.for %rep = %c0 to %c3 step %c1 iter_args(%bst = %max, %ck0 = %c0) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %f:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed, %ck = %c0) -> (i64, i64) : i64 {
        %x1 = func.call @fmt_xs(%x) : (i64) -> i64
        %m = arith.remui %x1, %c10000 : i64
        %v = arith.select %small, %m, %x1 : i64
        %k = scf.if %old -> (i64) {
          %ko = func.call @fmt_old(%buf, %c32, %v, %b) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %ko : i64
        } else {
          %kn = llvm.call @fmt_u64(%buf, %c32, %v, %b) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %kn : i64
        }
        %b0 = llvm.load %buf : !llvm.ptr -> i8
        %km = arith.subi %k, %c1 : i64
        %pl = llvm.getelementptr %buf[%km] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bl = llvm.load %pl : !llvm.ptr -> i8
        %b0x = arith.extui %b0 : i8 to i64
        %blx = arith.extui %bl : i8 to i64
        %ck1 = arith.muli %ck, %c3 : i64
        %ck2 = arith.addi %ck1, %k : i64
        %ck3 = arith.addi %ck2, %b0x : i64
        %ck4 = arith.addi %ck3, %blx : i64
        scf.yield %x1, %ck4 : i64, i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %bst, %d : i64
      scf.yield %b1, %f#1 : i64, i64
    }
    %x100 = arith.muli %best#0, %c100 : i64
    %per = arith.divui %x100, %n : i64
    return %per, %best#1 : i64, i64
  }

  func.func @test_format_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %t = arith.constant true
    %f = arith.constant false
    %h = llvm.mlir.addressof @fb_head : !llvm.ptr
    %l1 = llvm.mlir.addressof @fb_dec : !llvm.ptr
    %l2 = llvm.mlir.addressof @fb_small : !llvm.ptr
    %l3 = llvm.mlir.addressof @fb_hex : !llvm.ptr
    %lo = llvm.mlir.addressof @fb_old : !llvm.ptr
    %nl = llvm.mlir.addressof @fb_nl : !llvm.ptr
    %dec:2 = func.call @fmt_bench_one(%c10, %c0, %f) : (i64, i64, i1) -> (i64, i64)
    %deco:2 = func.call @fmt_bench_one(%c10, %c0, %t) : (i64, i64, i1) -> (i64, i64)
    %small:2 = func.call @fmt_bench_one(%c10, %c1, %f) : (i64, i64, i1) -> (i64, i64)
    %smallo:2 = func.call @fmt_bench_one(%c10, %c1, %t) : (i64, i64, i1) -> (i64, i64)
    %hex:2 = func.call @fmt_bench_one(%c16, %c0, %f) : (i64, i64, i1) -> (i64, i64)
    %hexo:2 = func.call @fmt_bench_one(%c16, %c0, %t) : (i64, i64, i1) -> (i64, i64)
    llvm.call @puts(%h) : (!llvm.ptr) -> ()
    llvm.call @puts(%l1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%dec#0) : (i64) -> ()
    llvm.call @puts(%lo) : (!llvm.ptr) -> ()
    llvm.call @putu64(%deco#0) : (i64) -> ()
    llvm.call @puts(%l2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%small#0) : (i64) -> ()
    llvm.call @puts(%lo) : (!llvm.ptr) -> ()
    llvm.call @putu64(%smallo#0) : (i64) -> ()
    llvm.call @puts(%l3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%hex#0) : (i64) -> ()
    llvm.call @puts(%lo) : (!llvm.ptr) -> ()
    llvm.call @putu64(%hexo#0) : (i64) -> ()
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    %s1 = arith.cmpi eq, %dec#1, %deco#1 : i64
    %s2 = arith.cmpi eq, %small#1, %smallo#1 : i64
    %s3 = arith.cmpi eq, %hex#1, %hexo#1 : i64
    %s12 = arith.andi %s1, %s2 : i1
    %same = arith.andi %s12, %s3 : i1
    %r = arith.select %same, %c0, %c1 : i64
    return %r : i64
  }
}
