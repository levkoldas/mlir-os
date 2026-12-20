// Aho-Corasick tests (lib/text/ahocorasick.mlir).
//   overlap   the paper's example {he, she, his, hers} on "ushers" ->
//             (she, 4) (he, 4) (hers, 6); {a, aa, aaa} on "aaaa" (every
//             overlapping occurrence, longest first per end); a repeated
//             pattern reports its first index; bytes outside every pattern
//             reset the automaton.  Fails with 1 + match slot (100 + case
//             for a wrong count).
//   errors    no patterns or an empty pattern -> -EINVAL.
//   random    2000 xorshift-generated sets of 1-6 patterns (1-4 bytes over
//             a b c) scanned over texts of 0-39 bytes over a b c d: the
//             reported (pattern, end) sequence equals a brute-force scan.
//             Fails with 1 + iteration.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @ac_build(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @ac_next(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ac_free(!llvm.ptr)
  llvm.mlir.global internal constant @w_pats("heshehishersaaaaaaabxyab\00")
  // Cases: (first pattern, pattern count, text offset, text length, first
  // expected pair, expected pairs); pattern lengths in @w_plen.
  llvm.mlir.global internal constant @w_plen(dense<[2, 3, 3, 4, 1, 2, 3, 2, 2, 2]> : tensor<10xi64>) {addr_space = 0 : i32} : !llvm.array<10 x i64>
  llvm.mlir.global internal constant @w_text("ushersaaaaabxabzab\00")
  llvm.mlir.global internal constant @w_case(dense<[0, 4, 0, 6, 0, 3, 4, 3, 6, 4, 3, 9, 7, 3, 10, 8, 12, 3]> : tensor<18xi64>) {addr_space = 0 : i32} : !llvm.array<18 x i64>
  // Expected (pattern index within the case, end) pairs.
  llvm.mlir.global internal constant @w_want(dense<[1, 4, 0, 4, 3, 6, 0, 1, 1, 2, 0, 2, 2, 3, 1, 3, 0, 3, 2, 4, 1, 4, 0, 4, 0, 2, 0, 5, 0, 8]> : tensor<30xi64>) {addr_space = 0 : i32} : !llvm.array<30 x i64>

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @test_ac_overlap() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %c24 = arith.constant 24 : i64
    %ncase = arith.constant 3 : i64
    %pats = llvm.mlir.addressof @w_pats : !llvm.ptr
    %plen = llvm.mlir.addressof @w_plen : !llvm.ptr
    %text = llvm.mlir.addressof @w_text : !llvm.ptr
    %cases = llvm.mlir.addressof @w_case : !llvm.ptr
    %want = llvm.mlir.addressof @w_want : !llvm.ptr
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %cur = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %ptrs = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    %lens = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    // Byte offset of each pattern in @w_pats.
    %r = scf.for %k = %c0 to %ncase step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = arith.muli %k, %c3 : i64
      %b5 = arith.addi %b, %b : i64
      %fp = func.call @ld64(%cases, %b5) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %b5, %c1 : i64
      %np = func.call @ld64(%cases, %i1) : (!llvm.ptr, i64) -> i64
      %i2 = arith.addi %b5, %c2 : i64
      %to = func.call @ld64(%cases, %i2) : (!llvm.ptr, i64) -> i64
      %i3 = arith.addi %b5, %c3 : i64
      %tl = func.call @ld64(%cases, %i3) : (!llvm.ptr, i64) -> i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %i4 = arith.addi %b5, %c4 : i64
      %wf = func.call @ld64(%cases, %i4) : (!llvm.ptr, i64) -> i64
      %i5 = arith.addi %b5, %c5 : i64
      %wn = func.call @ld64(%cases, %i5) : (!llvm.ptr, i64) -> i64
      // Pattern pointers: the byte offset of pattern fp is the sum of the
      // earlier lengths.
      %off0 = scf.for %j = %c0 to %fp step %c1 iter_args(%o = %c0) -> (i64) : i64 {
        %l = func.call @ld64(%plen, %j) : (!llvm.ptr, i64) -> i64
        %o1 = arith.addi %o, %l : i64
        scf.yield %o1 : i64
      }
      %offe = scf.for %j = %c0 to %np step %c1 iter_args(%o = %off0) -> (i64) : i64 {
        %g = arith.addi %fp, %j : i64
        %l = func.call @ld64(%plen, %g) : (!llvm.ptr, i64) -> i64
        %p = llvm.getelementptr %pats[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pp = llvm.getelementptr %ptrs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %p, %pp : !llvm.ptr, !llvm.ptr
        %lp = llvm.getelementptr %lens[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %l, %lp : i64, !llvm.ptr
        %o1 = arith.addi %o, %l : i64
        scf.yield %o1 : i64
      }
      %ac = llvm.call @ac_build(%ptrs, %lens, %np, %errp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %t = llvm.getelementptr %text[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %z8 = arith.constant 0 : i8
      "llvm.intr.memset"(%cur, %z8, %c24) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %res:2 = scf.while (%m = %c0, %a = %acc) : (i64, i64) -> (i64, i64) {
        %id = llvm.call @ac_next(%ac, %t, %tl, %cur) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %more = arith.cmpi sge, %id, %c0 : i64
        %end = llvm.load %cur : !llvm.ptr -> i64
        %inr = arith.cmpi ult, %m, %wn : i64
        %ok = scf.if %inr -> (i1) {
          %w0 = arith.addi %wf, %m : i64
          %w = arith.muli %w0, %c2 : i64
          %eid = func.call @ld64(%want, %w) : (!llvm.ptr, i64) -> i64
          %w1 = arith.addi %w, %c1 : i64
          %eend = func.call @ld64(%want, %w1) : (!llvm.ptr, i64) -> i64
          %q0 = arith.cmpi eq, %eid, %id : i64
          %q1 = arith.cmpi eq, %eend, %end : i64
          %q = arith.andi %q0, %q1 : i1
          scf.yield %q : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %slot = arith.addi %wf, %m : i64
        %code = arith.addi %slot, %c1 : i64
        %a1 = scf.if %more -> (i64) {
          %x = func.call @t_expect(%a, %ok, %code) : (i64, i1, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %a : i64
        }
        %m1 = arith.addi %m, %c1 : i64
        %mm = arith.select %more, %m1, %m : i64
        scf.condition(%more) %mm, %a1 : i64, i64
      } do {
      ^bb0(%m0: i64, %a0: i64):
        scf.yield %m0, %a0 : i64, i64
      }
      llvm.call @ac_free(%ac) : (!llvm.ptr) -> ()
      %cnt = arith.cmpi eq, %res#0, %wn : i64
      %cc = arith.addi %k, %c100 : i64
      %a2 = func.call @t_expect(%res#1, %cnt, %cc) : (i64, i1, i64) -> i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  // Fails with 1 (no patterns accepted) or 2 (an empty one accepted).
  func.func @test_ac_errors() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ptrs = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %lens = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %pats = llvm.mlir.addressof @w_pats : !llvm.ptr
    llvm.store %pats, %ptrs : !llvm.ptr, !llvm.ptr
    %pp1 = llvm.getelementptr %ptrs[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %pats, %pp1 : !llvm.ptr, !llvm.ptr
    llvm.store %c2, %lens : i64, !llvm.ptr
    %lp1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %lp1 : i64, !llvm.ptr
    llvm.store %c0, %errp : i64, !llvm.ptr
    %a0 = llvm.call @ac_build(%ptrs, %lens, %c0, %errp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %e0 = llvm.load %errp : !llvm.ptr -> i64
    llvm.store %c0, %errp : i64, !llvm.ptr
    %a1 = llvm.call @ac_build(%ptrs, %lens, %c2, %errp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %e1 = llvm.load %errp : !llvm.ptr -> i64
    %n0 = llvm.icmp "eq" %a0, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %a1, %null : !llvm.ptr
    %q0 = arith.cmpi eq, %e0, %einval : i64
    %q1 = arith.cmpi eq, %e1, %einval : i64
    %k0 = arith.andi %n0, %q0 : i1
    %k1 = arith.andi %n1, %q1 : i1
    %r0 = func.call @t_expect(%c0, %k0, %c1) : (i64, i1, i64) -> i64
    %r1 = func.call @t_expect(%r0, %k1, %c2) : (i64, i1, i64) -> i64
    return %r1 : i64
  }

  func.func private @xorshift(%x: i64) -> i64 {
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

  // 1 when pattern i (at pb + 8 i, length lens[i]) equals some earlier
  // pattern.
  func.func private @dup_of(%pb: !llvm.ptr, %lens: !llvm.ptr, %i: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %li = func.call @ld64(%lens, %i) : (!llvm.ptr, i64) -> i64
    %oi = arith.muli %i, %c8 : i64
    %r = scf.for %j = %c0 to %i step %c1 iter_args(%d = %false) -> (i1) : i64 {
      %lj = func.call @ld64(%lens, %j) : (!llvm.ptr, i64) -> i64
      %oj = arith.muli %j, %c8 : i64
      %sl = arith.cmpi eq, %li, %lj : i64
      %eq = scf.for %t = %c0 to %li step %c1 iter_args(%e = %sl) -> (i1) : i64 {
        %a0 = arith.addi %oi, %t : i64
        %b0 = arith.addi %oj, %t : i64
        %pa = llvm.getelementptr %pb[%a0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pc = llvm.getelementptr %pb[%b0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.load %pa : !llvm.ptr -> i8
        %y = llvm.load %pc : !llvm.ptr -> i8
        %q = arith.cmpi eq, %x, %y : i8
        %e1 = arith.andi %e, %q : i1
        scf.yield %e1 : i1
      }
      %d1 = arith.ori %d, %eq : i1
      scf.yield %d1 : i1
    }
    return %r : i1
  }

  // 1 when pattern i ends at text position end (exclusive).
  func.func private @ends_at(%pb: !llvm.ptr, %lens: !llvm.ptr, %i: i64, %t: !llvm.ptr, %end: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %false = arith.constant false
    %l = func.call @ld64(%lens, %i) : (!llvm.ptr, i64) -> i64
    %fits = arith.cmpi ule, %l, %end : i64
    %r = scf.if %fits -> (i1) {
      %st = arith.subi %end, %l : i64
      %oi = arith.muli %i, %c8 : i64
      %t1 = arith.constant true
      %eq = scf.for %k = %c0 to %l step %c1 iter_args(%e = %t1) -> (i1) : i64 {
        %a0 = arith.addi %oi, %k : i64
        %b0 = arith.addi %st, %k : i64
        %pa = llvm.getelementptr %pb[%a0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pc = llvm.getelementptr %t[%b0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.load %pa : !llvm.ptr -> i8
        %y = llvm.load %pc : !llvm.ptr -> i8
        %q = arith.cmpi eq, %x, %y : i8
        %e1 = arith.andi %e, %q : i1
        scf.yield %e1 : i1
      }
      scf.yield %eq : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  func.func @test_ac_random() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c40 = arith.constant 40 : i64
    %c97 = arith.constant 97 : i64
    %iters = arith.constant 2000 : i64
    %c64 = arith.constant 64 : i64
    %true0 = arith.constant true
    %seed = arith.constant 12345 : i64
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %cur = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %pb = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %ptrs = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    %lens = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %tb = llvm.alloca %c40 x i8 : (i64) -> !llvm.ptr
    %res:2 = scf.for %it = %c0 to %iters step %c1 iter_args(%s = %seed, %acc = %c0) -> (i64, i64) : i64 {
      %s1 = func.call @xorshift(%s) : (i64) -> i64
      %k0 = arith.remui %s1, %c6 : i64
      %k = arith.addi %k0, %c1 : i64
      %s2 = scf.for %i = %c0 to %k step %c1 iter_args(%x = %s1) -> (i64) : i64 {
        %x1 = func.call @xorshift(%x) : (i64) -> i64
        %l0 = arith.remui %x1, %c4 : i64
        %l = arith.addi %l0, %c1 : i64
        %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %l, %lp : i64, !llvm.ptr
        %oi = arith.muli %i, %c8 : i64
        %pp = llvm.getelementptr %pb[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %slot = llvm.getelementptr %ptrs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %pp, %slot : !llvm.ptr, !llvm.ptr
        %x2 = scf.for %j = %c0 to %l step %c1 iter_args(%y = %x1) -> (i64) : i64 {
          %y1 = func.call @xorshift(%y) : (i64) -> i64
          %ch0 = arith.remui %y1, %c3 : i64
          %ch = arith.addi %ch0, %c97 : i64
          %c8b = arith.trunci %ch : i64 to i8
          %q = llvm.getelementptr %pp[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %c8b, %q : i8, !llvm.ptr
          scf.yield %y1 : i64
        }
        scf.yield %x2 : i64
      }
      %s3 = func.call @xorshift(%s2) : (i64) -> i64
      %n = arith.remui %s3, %c40 : i64
      %s4 = scf.for %j = %c0 to %n step %c1 iter_args(%y = %s3) -> (i64) : i64 {
        %y1 = func.call @xorshift(%y) : (i64) -> i64
        %ch0 = arith.remui %y1, %c4 : i64
        %ch = arith.addi %ch0, %c97 : i64
        %c8b = arith.trunci %ch : i64 to i8
        %q = llvm.getelementptr %tb[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %c8b, %q : i8, !llvm.ptr
        scf.yield %y1 : i64
      }
      %ac = llvm.call @ac_build(%ptrs, %lens, %k, %errp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      "llvm.intr.memset"(%cur, %z8, %c24) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      // Brute force, in the reported order: per end position, lengths 4
      // down to 1, each first-occurring pattern of that length ending
      // there; ac_next must return exactly that sequence, then -1.
      %n1 = arith.addi %n, %c1 : i64
      %ok = scf.for %end = %c1 to %n1 step %c1 iter_args(%good = %true0) -> (i1) : i64 {
        %g2 = scf.for %d = %c0 to %c4 step %c1 iter_args(%g = %good) -> (i1) : i64 {
          %len = arith.subi %c4, %d : i64
          %g3 = scf.for %i = %c0 to %k step %c1 iter_args(%gg = %g) -> (i1) : i64 {
            %li = func.call @ld64(%lens, %i) : (!llvm.ptr, i64) -> i64
            %sl = arith.cmpi eq, %li, %len : i64
            %at = func.call @ends_at(%pb, %lens, %i, %tb, %end) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
            %dup = func.call @dup_of(%pb, %lens, %i) : (!llvm.ptr, !llvm.ptr, i64) -> i1
            %t = arith.constant true
            %nd = arith.xori %dup, %t : i1
            %w0 = arith.andi %sl, %at : i1
            %w = arith.andi %w0, %nd : i1
            %g4 = scf.if %w -> (i1) {
              %id = llvm.call @ac_next(%ac, %tb, %n, %cur) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
              %e = llvm.load %cur : !llvm.ptr -> i64
              %q0 = arith.cmpi eq, %id, %i : i64
              %q1 = arith.cmpi eq, %e, %end : i64
              %q = arith.andi %q0, %q1 : i1
              %g5 = arith.andi %gg, %q : i1
              scf.yield %g5 : i1
            } else {
              scf.yield %gg : i1
            }
            scf.yield %g4 : i1
          }
          scf.yield %g3 : i1
        }
        scf.yield %g2 : i1
      }
      %last = llvm.call @ac_next(%ac, %tb, %n, %cur) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %cm1 = arith.constant -1 : i64
      %done = arith.cmpi eq, %last, %cm1 : i64
      %all = arith.andi %ok, %done : i1
      llvm.call @ac_free(%ac) : (!llvm.ptr) -> ()
      %code = arith.addi %it, %c1 : i64
      %a1 = func.call @t_expect(%acc, %all, %code) : (i64, i1, i64) -> i64
      scf.yield %s4, %a1 : i64, i64
    }
    return %res#1 : i64
  }
}
