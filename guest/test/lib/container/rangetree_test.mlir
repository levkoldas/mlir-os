// Range set tests (lib/container/rangetree.mlir).
//
// test_rangetree_basic: known answers: merge on insert (overlapping and
//   touching ranges), split on remove, the three overflow policies
//   (RT_FAIL refuses, RT_DROP discards the lowest, RT_MERGE joins the
//   closest pair), contains / end_from / covers, drop_below inside a range.
// test_rangetree_random: 4000 random add / remove / drop_below rounds over
//   positions [0, 1024) against a per-position byte model, on an exact set
//   (RT_FAIL, limit 1024 >= the 512 possible runs, array growing from 8)
//   and an over-approximating one (RT_MERGE, limit 8).  Every 64 rounds:
//   exact set contains(p) == model and end_from(p) == end of p's run,
//   count == number of runs, ranges sorted and non-adjacent; the merge set
//   contains every modelled position and holds at most 8 ranges.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @rt_new(i64, i64) -> !llvm.ptr
  func.func private @rt_free(!llvm.ptr)
  func.func private @rt_add(!llvm.ptr, i64, i64) -> i64
  func.func private @rt_remove(!llvm.ptr, i64, i64) -> i64
  func.func private @rt_drop_below(!llvm.ptr, i64)
  func.func private @rt_count(!llvm.ptr) -> i64
  func.func private @rt_lo(!llvm.ptr, i64) -> i64
  func.func private @rt_hi(!llvm.ptr, i64) -> i64
  func.func private @rt_contains(!llvm.ptr, i64) -> i1
  func.func private @rt_end_from(!llvm.ptr, i64) -> i64
  func.func private @rt_covers(!llvm.ptr, i64, i64) -> i1

  // First failure wins: acc stays once non-zero.
  // Range i of rs equals [lo, hi).
  func.func private @rng(%acc: i64, %rs: !llvm.ptr, %i: i64, %lo: i64, %hi: i64, %step: i64) -> i64 {
    %l = func.call @rt_lo(%rs, %i) : (!llvm.ptr, i64) -> i64
    %h = func.call @rt_hi(%rs, %i) : (!llvm.ptr, i64) -> i64
    %a = arith.cmpi eq, %l, %lo : i64
    %b = arith.cmpi eq, %h, %hi : i64
    %ok = arith.andi %a, %b : i1
    %r = func.call @t_expect(%acc, %ok, %step) : (i64, i1, i64) -> i64
    return %r : i64
  }
  func.func @test_rangetree_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c20 = arith.constant 20 : i64
    %c25 = arith.constant 25 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %c70 = arith.constant 70 : i64
    %c80 = arith.constant 80 : i64
    %m1 = arith.constant -1 : i64
    %pfail = layout.constant @RT_FAIL
    %pdrop = layout.constant @RT_DROP
    %pmerge = layout.constant @RT_MERGE
    // Limit 4, array starting at 4 entries: no growth before the limit.
    %fail = func.call @rt_new(%c4, %pfail) : (i64, i64) -> !llvm.ptr
    // [10,20) + [30,40) + [20,30) merge into [10,40).
    %a1 = func.call @rt_add(%fail, %c10, %c20) : (!llvm.ptr, i64, i64) -> i64
    %a2 = func.call @rt_add(%fail, %c30, %c40) : (!llvm.ptr, i64, i64) -> i64
    %n2 = func.call @rt_count(%fail) : (!llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %n2, %c2, %c1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @rt_add(%fail, %c20, %c30) : (!llvm.ptr, i64, i64) -> i64
    %n1 = func.call @rt_count(%fail) : (!llvm.ptr) -> i64
    %r2 = func.call @t_expect_eq(%r1, %n1, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @rng(%r2, %fail, %c0, %c10, %c40, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    // [50,60) and [0,5) on both sides; a range inside changes nothing.
    %a4 = func.call @rt_add(%fail, %c50, %c60) : (!llvm.ptr, i64, i64) -> i64
    %a5 = func.call @rt_add(%fail, %c0, %c5) : (!llvm.ptr, i64, i64) -> i64
    %a6 = func.call @rt_add(%fail, %c12, %c15) : (!llvm.ptr, i64, i64) -> i64
    %n3 = func.call @rt_count(%fail) : (!llvm.ptr) -> i64
    %r4 = func.call @t_expect_eq(%r3, %n3, %c3, %c4) : (i64, i64, i64, i64) -> i64
    %r5 = func.call @rng(%r4, %fail, %c0, %c0, %c5, %c5) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Removing [12,15) splits [10,40).
    %d1 = func.call @rt_remove(%fail, %c12, %c15) : (!llvm.ptr, i64, i64) -> i64
    %n4 = func.call @rt_count(%fail) : (!llvm.ptr) -> i64
    %r6 = func.call @t_expect_eq(%r5, %n4, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %c6 = arith.constant 6 : i64
    %r7 = func.call @rng(%r6, %fail, %c1, %c10, %c12, %c6) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %c7 = arith.constant 7 : i64
    %r8 = func.call @rng(%r7, %fail, %c2, %c15, %c40, %c7) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Full (4 ranges): another disjoint range fails and changes nothing.
    %a7 = func.call @rt_add(%fail, %c70, %c80) : (!llvm.ptr, i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    %r9 = func.call @t_expect_eq(%r8, %a7, %m1, %c8) : (i64, i64, i64, i64) -> i64
    %n5 = func.call @rt_count(%fail) : (!llvm.ptr) -> i64
    %c9 = arith.constant 9 : i64
    %r10 = func.call @t_expect_eq(%r9, %n5, %c4, %c9) : (i64, i64, i64, i64) -> i64
    // Lookups.
    %in = func.call @rt_contains(%fail, %c11) : (!llvm.ptr, i64) -> i1
    %out = func.call @rt_contains(%fail, %c12) : (!llvm.ptr, i64) -> i1
    %t = arith.constant true
    %nout = arith.xori %out, %t : i1
    %lk = arith.andi %in, %nout : i1
    %r11 = func.call @t_expect(%r10, %lk, %c10) : (i64, i1, i64) -> i64
    %e1 = func.call @rt_end_from(%fail, %c20) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @rt_end_from(%fail, %c13) : (!llvm.ptr, i64) -> i64
    %r12 = func.call @t_expect_eq(%r11, %e1, %c40, %c11) : (i64, i64, i64, i64) -> i64
    %r13 = func.call @t_expect_eq(%r12, %e2, %c13, %c12) : (i64, i64, i64, i64) -> i64
    %cv1 = func.call @rt_covers(%fail, %c15, %c40) : (!llvm.ptr, i64, i64) -> i1
    %cv2 = func.call @rt_covers(%fail, %c10, %c15) : (!llvm.ptr, i64, i64) -> i1
    %ncv2 = arith.xori %cv2, %t : i1
    %cvok = arith.andi %cv1, %ncv2 : i1
    %r14 = func.call @t_expect(%r13, %cvok, %c13) : (i64, i1, i64) -> i64
    // drop_below cuts inside a range.
    func.call @rt_drop_below(%fail, %c25) : (!llvm.ptr, i64) -> ()
    %n6 = func.call @rt_count(%fail) : (!llvm.ptr) -> i64
    %c14 = arith.constant 14 : i64
    %r15 = func.call @t_expect_eq(%r14, %n6, %c2, %c14) : (i64, i64, i64, i64) -> i64
    %r16 = func.call @rng(%r15, %fail, %c0, %c25, %c40, %c15) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Drop policy: the lowest range goes.
    %drop = func.call @rt_new(%c2, %pdrop) : (i64, i64) -> !llvm.ptr
    %b1 = func.call @rt_add(%drop, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %b2 = func.call @rt_add(%drop, %c2, %c3) : (!llvm.ptr, i64, i64) -> i64
    %b3 = func.call @rt_add(%drop, %c4, %c5) : (!llvm.ptr, i64, i64) -> i64
    %c16 = arith.constant 16 : i64
    %r17 = func.call @rng(%r16, %drop, %c0, %c2, %c3, %c16) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %c17 = arith.constant 17 : i64
    %r18 = func.call @rng(%r17, %drop, %c1, %c4, %c5, %c17) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Merge policy: the closest pair merges, covering its gap.
    %merge = func.call @rt_new(%c2, %pmerge) : (i64, i64) -> !llvm.ptr
    %m1a = func.call @rt_add(%merge, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %m2a = func.call @rt_add(%merge, %c10, %c11) : (!llvm.ptr, i64, i64) -> i64
    %m3a = func.call @rt_add(%merge, %c13, %c15) : (!llvm.ptr, i64, i64) -> i64
    %n7 = func.call @rt_count(%merge) : (!llvm.ptr) -> i64
    %c18 = arith.constant 18 : i64
    %r19 = func.call @t_expect_eq(%r18, %n7, %c2, %c18) : (i64, i64, i64, i64) -> i64
    %c19 = arith.constant 19 : i64
    %r20 = func.call @rng(%r19, %merge, %c0, %c0, %c11, %c19) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %r21 = func.call @rng(%r20, %merge, %c1, %c13, %c15, %c20) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Removing across ranges trims both ends.
    %c14b = arith.constant 14 : i64
    %d2 = func.call @rt_remove(%merge, %c5, %c14b) : (!llvm.ptr, i64, i64) -> i64
    %c21 = arith.constant 21 : i64
    %r22 = func.call @rng(%r21, %merge, %c0, %c0, %c5, %c21) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %c22 = arith.constant 22 : i64
    %r23 = func.call @rng(%r22, %merge, %c1, %c14b, %c15, %c22) : (i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @rt_free(%fail) : (!llvm.ptr) -> ()
    func.call @rt_free(%drop) : (!llvm.ptr) -> ()
    func.call @rt_free(%merge) : (!llvm.ptr) -> ()
    return %r23 : i64
  }

  // xorshift64 (Marsaglia 2003).
  func.func private @rtt_rand(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %s1 = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %s1 : i64
    %s2 = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %s2 : i64
    %s3 = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %s3 : i64
    return %x3 : i64
  }

  // One random operation on both sets and the model; 0 or an error code.
  func.func private @rtt_step(%a: !llvm.ptr, %b: !llvm.ptr, %own: !llvm.ptr, %r: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c15 = arith.constant 15 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %c63 = arith.constant 63 : i64
    %c1023 = arith.constant 1023 : i64
    %c1024 = arith.constant 1024 : i64
    %one = arith.constant 1 : i8
    %zero = arith.constant 0 : i8
    %xs = arith.shrui %r, %c8 : i64
    %x = arith.andi %xs, %c1023 : i64
    %ls = arith.shrui %r, %c20 : i64
    %l0 = arith.andi %ls, %c63 : i64
    %len = arith.addi %l0, %c1 : i64
    %e0 = arith.addi %x, %len : i64
    %hi = arith.minsi %e0, %c1024 : i64
    %span = arith.subi %hi, %x : i64
    %os = arith.shrui %r, %c40 : i64
    %op = arith.andi %os, %c15 : i64
    %at = llvm.getelementptr %own[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %isadd = arith.cmpi slt, %op, %c9 : i64
    %isdrop = arith.cmpi eq, %op, %c15 : i64
    %err = scf.if %isadd -> (i64) {
      %ra = func.call @rt_add(%a, %x, %hi) : (!llvm.ptr, i64, i64) -> i64
      %rb = func.call @rt_add(%b, %x, %hi) : (!llvm.ptr, i64, i64) -> i64
      %m = llvm.call @memset(%at, %one, %span) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %rab = arith.ori %ra, %rb : i64
      %ok = arith.cmpi eq, %rab, %c0 : i64
      %c311 = arith.constant 311 : i64
      %e = func.call @t_expect(%c0, %ok, %c311) : (i64, i1, i64) -> i64
      scf.yield %e : i64
    } else {
      %e2 = scf.if %isdrop -> (i64) {
        func.call @rt_drop_below(%a, %x) : (!llvm.ptr, i64) -> ()
        func.call @rt_drop_below(%b, %x) : (!llvm.ptr, i64) -> ()
        %m = llvm.call @memset(%own, %zero, %x) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        scf.yield %c0 : i64
      } else {
        %ra = func.call @rt_remove(%a, %x, %hi) : (!llvm.ptr, i64, i64) -> i64
        %rb = func.call @rt_remove(%b, %x, %hi) : (!llvm.ptr, i64, i64) -> i64
        %m = llvm.call @memset(%at, %zero, %span) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %rab = arith.ori %ra, %rb : i64
        %ok = arith.cmpi eq, %rab, %c0 : i64
        %c312 = arith.constant 312 : i64
        %e = func.call @t_expect(%c0, %ok, %c312) : (i64, i1, i64) -> i64
        scf.yield %e : i64
      }
      scf.yield %e2 : i64
    }
    return %err : i64
  }

  func.func private @rtt_model(%own: !llvm.ptr, %p: i64) -> i1 {
    %z = arith.constant 0 : i8
    %q = llvm.getelementptr %own[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %on = arith.cmpi ne, %v, %z : i8
    return %on : i1
  }

  // Full comparison of both sets with the model; 0 or an error code.
  func.func private @rtt_check(%a: !llvm.ptr, %b: !llvm.ptr, %own: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c1023 = arith.constant 1023 : i64
    %c1024 = arith.constant 1024 : i64
    %t = arith.constant true
    %f = arith.constant false
    %min = arith.constant -9223372036854775808 : i64
    // Positions from the top down, tracking the end of the current run.
    %res:3 = scf.for %k = %c0 to %c1024 step %c1 iter_args(%err = %c0, %runend = %c0, %runs = %c0) -> (i64, i64, i64) : i64 {
      %p = arith.subi %c1023, %k : i64
      %p1 = arith.addi %p, %c1 : i64
      %on = func.call @rtt_model(%own, %p) : (!llvm.ptr, i64) -> i1
      %top = arith.cmpi eq, %k, %c0 : i64
      %nx = scf.if %top -> (i1) {
        scf.yield %f : i1
      } else {
        %v = func.call @rtt_model(%own, %p1) : (!llvm.ptr, i64) -> i1
        scf.yield %v : i1
      }
      %nnx = arith.xori %nx, %t : i1
      %last = arith.andi %on, %nnx : i1
      %re = arith.select %last, %p1, %runend : i64
      %inc = arith.extui %last : i1 to i64
      %runs2 = arith.addi %runs, %inc : i64
      %ca = func.call @rt_contains(%a, %p) : (!llvm.ptr, i64) -> i1
      %okA = arith.cmpi eq, %ca, %on : i1
      %cb = func.call @rt_contains(%b, %p) : (!llvm.ptr, i64) -> i1
      %off = arith.xori %on, %t : i1
      %okB = arith.ori %off, %cb : i1
      %ea = func.call @rt_end_from(%a, %p) : (!llvm.ptr, i64) -> i64
      %want = arith.select %on, %re, %p : i64
      %c301 = arith.constant 301 : i64
      %c302 = arith.constant 302 : i64
      %c303 = arith.constant 303 : i64
      %e1 = func.call @t_expect(%err, %okA, %c301) : (i64, i1, i64) -> i64
      %e2 = func.call @t_expect(%e1, %okB, %c302) : (i64, i1, i64) -> i64
      %e3 = func.call @t_expect_eq(%e2, %ea, %want, %c303) : (i64, i64, i64, i64) -> i64
      scf.yield %e3, %re, %runs2 : i64, i64, i64
    }
    %na = func.call @rt_count(%a) : (!llvm.ptr) -> i64
    %c304 = arith.constant 304 : i64
    %e4 = func.call @t_expect_eq(%res#0, %na, %res#2, %c304) : (i64, i64, i64, i64) -> i64
    %nb = func.call @rt_count(%b) : (!llvm.ptr) -> i64
    %okNB = arith.cmpi sle, %nb, %c8 : i64
    %c305 = arith.constant 305 : i64
    %e5 = func.call @t_expect(%e4, %okNB, %c305) : (i64, i1, i64) -> i64
    %wf:2 = scf.for %i = %c0 to %na step %c1 iter_args(%ok = %t, %prev = %min) -> (i1, i64) : i64 {
      %lo = func.call @rt_lo(%a, %i) : (!llvm.ptr, i64) -> i64
      %hi = func.call @rt_hi(%a, %i) : (!llvm.ptr, i64) -> i64
      %nonempty = arith.cmpi slt, %lo, %hi : i64
      %apart = arith.cmpi sgt, %lo, %prev : i64
      %g = arith.andi %nonempty, %apart : i1
      %ok2 = arith.andi %ok, %g : i1
      scf.yield %ok2, %hi : i1, i64
    }
    %c306 = arith.constant 306 : i64
    %e6 = func.call @t_expect(%e5, %wf#0, %c306) : (i64, i1, i64) -> i64
    return %e6 : i64
  }

  func.func @test_rangetree_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    %c1024 = arith.constant 1024 : i64
    %rounds = arith.constant 4000 : i64
    %seed = arith.constant 88172645463325252 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pfail = layout.constant @RT_FAIL
    %pmerge = layout.constant @RT_MERGE
    %a = func.call @rt_new(%c1024, %pfail) : (i64, i64) -> !llvm.ptr
    %b = func.call @rt_new(%c8, %pmerge) : (i64, i64) -> !llvm.ptr
    %own = llvm.call @alloc_zeroed(%c1024) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "ne" %a, %null : !llvm.ptr
    %n2 = llvm.icmp "ne" %b, %null : !llvm.ptr
    %n3 = llvm.icmp "ne" %own, %null : !llvm.ptr
    %n12 = arith.andi %n1, %n2 : i1
    %all = arith.andi %n12, %n3 : i1
    %c99 = arith.constant 99 : i64
    %r0 = func.call @t_expect(%c0, %all, %c99) : (i64, i1, i64) -> i64
    %r = scf.if %all -> (i64) {
      %st:3 = scf.while (%i = %c0, %x = %seed, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi slt, %i, %rounds : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %more, %clean : i1
        scf.condition(%go) %i, %x, %err : i64, i64, i64
      } do {
      ^bb0(%i: i64, %x: i64, %err: i64):
        %x1 = func.call @rtt_rand(%x) : (i64) -> i64
        %e1 = func.call @rtt_step(%a, %b, %own, %x1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        %i1 = arith.addi %i, %c1 : i64
        %m = arith.andi %i1, %c63 : i64
        %chk = arith.cmpi eq, %m, %c0 : i64
        %e2 = scf.if %chk -> (i64) {
          %e = func.call @rtt_check(%a, %b, %own) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %ee = func.call @t_expect_eq(%e1, %e, %c0, %e) : (i64, i64, i64, i64) -> i64
          scf.yield %ee : i64
        } else {
          scf.yield %e1 : i64
        }
        scf.yield %i1, %x1, %e2 : i64, i64, i64
      }
      scf.yield %st#2 : i64
    } else {
      scf.yield %r0 : i64
    }
    func.call @rt_free(%a) : (!llvm.ptr) -> ()
    func.call @rt_free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%own) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
