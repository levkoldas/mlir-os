// Hash map tests (container/hashmap.mlir).  Each returns 0 on success or
// the code of the first failed check.
//
// test_hashmap_basic   known answers: 20 keys put/get/delete, keys 0 and
//                      -1, update semantics, absent keys (includes the
//                      cases of the former flatmap test).
// test_hashmap_two     two live instances with identical keys and
//                      different values, interleaved, both growing from
//                      capacity 1 to 3000 entries; deletes in one must not
//                      show in the other.
// test_hashmap_tombstone  erase writes DELETED only in a group without an
//                      EMPTY byte (probe chains through it survive), EMPTY
//                      otherwise; a tombstone is reused by the next insert.
// test_hashmap_random  100k random put/get/del ops over a 4096-key universe
//                      (keys -2048..2047) on two maps checked against a
//                      direct-indexed reference array.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @mix64(i64) -> i64
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  llvm.func @hm_get_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @clock_tsc_hz() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @hmb_head("bench: hashmap n=524288\00")
  llvm.mlir.global internal constant @hmb_put(" put \00")
  llvm.mlir.global internal constant @hmb_get(" get \00")
  llvm.mlir.global internal constant @hmb_batch(" get_batch8 \00")
  llvm.mlir.global internal constant @hmb_miss(" miss \00")
  llvm.mlir.global internal constant @hmb_del(" del \00")
  llvm.mlir.global internal constant @hmb_tail(" (ns/op x100)\0A\00")

  // Keeps the first failure: acc if already set, else code when !ok.
  func.func private @hmt_chk(%acc: i64, %ok: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %fresh = arith.cmpi eq, %acc, %c0 : i64
    %bad = arith.xori %ok, %t : i1
    %set = arith.andi %fresh, %bad : i1
    %r = arith.select %set, %code, %acc : i64
    return %r : i64
  }

  // 1 when `key` is present with value `want`.
  func.func private @hmt_has(%m: !llvm.ptr, %out: !llvm.ptr, %key: i64, %want: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %f = llvm.call @hm_get(%m, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v = llvm.load %out : !llvm.ptr -> i64
    %fo = arith.cmpi eq, %f, %c1 : i64
    %vo = arith.cmpi eq, %v, %want : i64
    %ok = arith.andi %fo, %vo : i1
    return %ok : i1
  }

  // Number of keys of [lo, hi) present in m (the tests keep every key in
  // a known range, so this is the map's size).
  func.func private @hmt_count(%m: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = scf.for %k = %lo to %hi step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %f = llvm.call @hm_get(%m, %k, %null) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %a1 = arith.addi %a, %f : i64
      scf.yield %a1 : i64
    }
    return %n : i64
  }

  func.func private @hmt_absent(%m: !llvm.ptr, %key: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = llvm.call @hm_get(%m, %key, %null) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %f, %c0 : i64
    return %ok : i1
  }

  func.func private @hmt_xorshift(%x: i64) -> i64 {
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

  func.func @test_hashmap_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c47 = arith.constant 47 : i64
    %c99 = arith.constant 99 : i64
    %c301 = arith.constant 301 : i64
    %c110 = arith.constant 110 : i64
    %c190 = arith.constant 190 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %c470 = arith.constant 470 : i64
    %c3000 = arith.constant 3000 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
    %m = llvm.call @hm_create(%c2) : (i64) -> !llvm.ptr
    %mok = llvm.icmp "ne" %m, %null : !llvm.ptr
    %e0 = func.call @hmt_chk(%c0, %mok, %c1) : (i64, i1, i64) -> i64
    %e1 = scf.for %i = %c1 to %c21 step %c1 iter_args(%e = %e0) -> (i64) : i64 {
      %v = arith.muli %i, %c10 : i64
      %r = llvm.call @hm_put(%m, %i, %v) : (!llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      %en = func.call @hmt_chk(%e, %ok, %c2) : (i64, i1, i64) -> i64
      scf.yield %en : i64
    }
    %n20 = func.call @hmt_count(%m, %cm1, %c301) : (!llvm.ptr, i64, i64) -> i64
    %l20 = arith.cmpi eq, %n20, %c20 : i64
    %c3 = arith.constant 3 : i64
    %e2 = func.call @hmt_chk(%e1, %l20, %c3) : (i64, i1, i64) -> i64
    %c4 = arith.constant 4 : i64
    %e3 = scf.for %i = %c1 to %c21 step %c1 iter_args(%e = %e2) -> (i64) : i64 {
      %v = arith.muli %i, %c10 : i64
      %ok = func.call @hmt_has(%m, %out, %i, %v) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
      %en = func.call @hmt_chk(%e, %ok, %c4) : (i64, i1, i64) -> i64
      scf.yield %en : i64
    }
    %c5 = arith.constant 5 : i64
    %e4 = scf.for %i = %c1 to %c19 step %c1 iter_args(%e = %e3) -> (i64) : i64 {
      %r = llvm.call @hm_del(%m, %i) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %r, %c1 : i64
      %en = func.call @hmt_chk(%e, %ok, %c5) : (i64, i1, i64) -> i64
      scf.yield %en : i64
    }
    %c6 = arith.constant 6 : i64
    %rd = llvm.call @hm_del(%m, %c1) : (!llvm.ptr, i64) -> i64
    %rdok = arith.cmpi eq, %rd, %c0 : i64
    %e5 = func.call @hmt_chk(%e4, %rdok, %c6) : (i64, i1, i64) -> i64
    %h19 = func.call @hmt_has(%m, %out, %c19, %c190) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %h20 = func.call @hmt_has(%m, %out, %c20, %c200) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %h1920 = arith.andi %h19, %h20 : i1
    %e6 = func.call @hmt_chk(%e5, %h1920, %c7) : (i64, i1, i64) -> i64
    %a1 = func.call @hmt_absent(%m, %c1) : (!llvm.ptr, i64) -> i1
    %e7 = func.call @hmt_chk(%e6, %a1, %c8) : (i64, i1, i64) -> i64
    %n2 = func.call @hmt_count(%m, %cm1, %c301) : (!llvm.ptr, i64, i64) -> i64
    %l2 = arith.cmpi eq, %n2, %c2 : i64
    %c9 = arith.constant 9 : i64
    %e8 = func.call @hmt_chk(%e7, %l2, %c9) : (i64, i1, i64) -> i64
    // Key 0: insert, read, update, read.
    %p0 = llvm.call @hm_put(%m, %c0, %c7) : (!llvm.ptr, i64, i64) -> i64
    %p0ok = arith.cmpi eq, %p0, %c0 : i64
    %e9 = func.call @hmt_chk(%e8, %p0ok, %c10) : (i64, i1, i64) -> i64
    %g0 = func.call @hmt_has(%m, %out, %c0, %c7) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %e10 = func.call @hmt_chk(%e9, %g0, %c11) : (i64, i1, i64) -> i64
    %u0 = llvm.call @hm_put(%m, %c0, %c8) : (!llvm.ptr, i64, i64) -> i64
    %u0ok = arith.cmpi eq, %u0, %c1 : i64
    %c12 = arith.constant 12 : i64
    %e11 = func.call @hmt_chk(%e10, %u0ok, %c12) : (i64, i1, i64) -> i64
    %g0b = func.call @hmt_has(%m, %out, %c0, %c8) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %c13 = arith.constant 13 : i64
    %e12 = func.call @hmt_chk(%e11, %g0b, %c13) : (i64, i1, i64) -> i64
    // Key -1 with value -1.
    %pm = llvm.call @hm_put(%m, %cm1, %cm1) : (!llvm.ptr, i64, i64) -> i64
    %pmok = arith.cmpi eq, %pm, %c0 : i64
    %c14 = arith.constant 14 : i64
    %e13 = func.call @hmt_chk(%e12, %pmok, %c14) : (i64, i1, i64) -> i64
    %gm = func.call @hmt_has(%m, %out, %cm1, %cm1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %c15 = arith.constant 15 : i64
    %e14 = func.call @hmt_chk(%e13, %gm, %c15) : (i64, i1, i64) -> i64
    %a99 = func.call @hmt_absent(%m, %c99) : (!llvm.ptr, i64) -> i1
    %c16 = arith.constant 16 : i64
    %e15 = func.call @hmt_chk(%e14, %a99, %c16) : (i64, i1, i64) -> i64
    // Former flatmap known answers.
    %q1 = llvm.call @hm_put(%m, %c11, %c110) : (!llvm.ptr, i64, i64) -> i64
    %q2 = llvm.call @hm_put(%m, %c300, %c3000) : (!llvm.ptr, i64, i64) -> i64
    %q3 = llvm.call @hm_put(%m, %c47, %c470) : (!llvm.ptr, i64, i64) -> i64
    %q12 = arith.ori %q1, %q2 : i64
    %q123 = arith.ori %q12, %q3 : i64
    %qok = arith.cmpi eq, %q123, %c0 : i64
    %g11 = func.call @hmt_has(%m, %out, %c11, %c110) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %g300 = func.call @hmt_has(%m, %out, %c300, %c3000) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %g47 = func.call @hmt_has(%m, %out, %c47, %c470) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %f1 = arith.andi %qok, %g11 : i1
    %f2 = arith.andi %f1, %g300 : i1
    %f3 = arith.andi %f2, %g47 : i1
    %c17 = arith.constant 17 : i64
    %e16 = func.call @hmt_chk(%e15, %f3, %c17) : (i64, i1, i64) -> i64
    %n7 = func.call @hmt_count(%m, %cm1, %c301) : (!llvm.ptr, i64, i64) -> i64
    %l7 = arith.cmpi eq, %n7, %c7 : i64
    %c18 = arith.constant 18 : i64
    %e17 = func.call @hmt_chk(%e16, %l7, %c18) : (i64, i1, i64) -> i64
    llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %e17 : i64
  }

  func.func @test_hashmap_two() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %n = arith.constant 3000 : i64
    %half = arith.constant 1500 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
    %a = llvm.call @hm_create(%c1) : (i64) -> !llvm.ptr
    %b = llvm.call @hm_create(%c1) : (i64) -> !llvm.ptr
    %aok = llvm.icmp "ne" %a, %null : !llvm.ptr
    %bok = llvm.icmp "ne" %b, %null : !llvm.ptr
    %abok = arith.andi %aok, %bok : i1
    %e0 = func.call @hmt_chk(%c0, %abok, %c1) : (i64, i1, i64) -> i64
    %e1 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %e0) -> (i64) : i64 {
      %va = arith.muli %i, %c3 : i64
      %vb0 = arith.muli %i, %c5 : i64
      %vb = arith.addi %vb0, %c1 : i64
      %ra = llvm.call @hm_put(%a, %i, %va) : (!llvm.ptr, i64, i64) -> i64
      %rb = llvm.call @hm_put(%b, %i, %vb) : (!llvm.ptr, i64, i64) -> i64
      %r = arith.ori %ra, %rb : i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      %en = func.call @hmt_chk(%e, %ok, %c2) : (i64, i1, i64) -> i64
      scf.yield %en : i64
    }
    %la = func.call @hmt_count(%a, %c0, %n) : (!llvm.ptr, i64, i64) -> i64
    %lb = func.call @hmt_count(%b, %c0, %n) : (!llvm.ptr, i64, i64) -> i64
    %laok = arith.cmpi eq, %la, %n : i64
    %lbok = arith.cmpi eq, %lb, %n : i64
    %lok = arith.andi %laok, %lbok : i1
    %e2 = func.call @hmt_chk(%e1, %lok, %c3) : (i64, i1, i64) -> i64
    %e3 = scf.for %i = %c0 to %n step %c2 iter_args(%e = %e2) -> (i64) : i64 {
      %r = llvm.call @hm_del(%a, %i) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %r, %c1 : i64
      %en = func.call @hmt_chk(%e, %ok, %c4) : (i64, i1, i64) -> i64
      scf.yield %en : i64
    }
    %e4 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %e3) -> (i64) : i64 {
      %odd = arith.andi %i, %c1 : i64
      %isodd = arith.cmpi ne, %odd, %c0 : i64
      %va = arith.muli %i, %c3 : i64
      %ha = func.call @hmt_has(%a, %out, %i, %va) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
      %na = func.call @hmt_absent(%a, %i) : (!llvm.ptr, i64) -> i1
      %aok2 = arith.select %isodd, %ha, %na : i1
      %ea = func.call @hmt_chk(%e, %aok2, %c5) : (i64, i1, i64) -> i64
      %vb0 = arith.muli %i, %c5 : i64
      %vb = arith.addi %vb0, %c1 : i64
      %hb = func.call @hmt_has(%b, %out, %i, %vb) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
      %eb = func.call @hmt_chk(%ea, %hb, %c6) : (i64, i1, i64) -> i64
      scf.yield %eb : i64
    }
    %la2 = func.call @hmt_count(%a, %c0, %n) : (!llvm.ptr, i64, i64) -> i64
    %lb2 = func.call @hmt_count(%b, %c0, %n) : (!llvm.ptr, i64, i64) -> i64
    %la2ok = arith.cmpi eq, %la2, %half : i64
    %lb2ok = arith.cmpi eq, %lb2, %n : i64
    %l2ok = arith.andi %la2ok, %lb2ok : i1
    %e5 = func.call @hmt_chk(%e4, %l2ok, %c7) : (i64, i1, i64) -> i64
    llvm.call @hm_destroy(%a) : (!llvm.ptr) -> ()
    llvm.call @hm_destroy(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %e5 : i64
  }

  // One random operation on map `m` mirrored on the reference arrays
  // (has: i8 per key, val: i64 per key).  Returns 1 on a mismatch.
  func.func private @hmt_step(%m: !llvm.ptr, %has: !llvm.ptr, %vals: !llvm.ptr, %out: !llvm.ptr, %x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c20 = arith.constant 20 : i64
    %c2048 = arith.constant 2048 : i64
    %c4095 = arith.constant 4095 : i64
    %one8 = arith.constant 1 : i8
    %zero8 = arith.constant 0 : i8
    %u = arith.andi %x, %c4095 : i64
    %key = arith.subi %u, %c2048 : i64
    %k0 = arith.shrui %x, %c12 : i64
    %kind = arith.andi %k0, %c3 : i64
    %val = arith.shrui %x, %c20 : i64
    %hp = llvm.getelementptr %has[%u] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %vp = llvm.getelementptr %vals[%u] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %h8 = llvm.load %hp : !llvm.ptr -> i8
    %h = arith.extui %h8 : i8 to i64
    %isput = arith.cmpi ult, %kind, %c2 : i64
    %r = scf.if %isput -> (i64) {
      %rp = llvm.call @hm_put(%m, %key, %val) : (!llvm.ptr, i64, i64) -> i64
      llvm.store %one8, %hp : i8, !llvm.ptr
      llvm.store %val, %vp : i64, !llvm.ptr
      %okp = arith.cmpi eq, %rp, %h : i64
      %bp = arith.select %okp, %c0, %c1 : i64
      scf.yield %bp : i64
    } else {
      %isdel = arith.cmpi eq, %kind, %c2 : i64
      %rr = scf.if %isdel -> (i64) {
        %rd = llvm.call @hm_del(%m, %key) : (!llvm.ptr, i64) -> i64
        llvm.store %zero8, %hp : i8, !llvm.ptr
        %okd = arith.cmpi eq, %rd, %h : i64
        %bd = arith.select %okd, %c0, %c1 : i64
        scf.yield %bd : i64
      } else {
        %rg = llvm.call @hm_get(%m, %key, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %okg = arith.cmpi eq, %rg, %h : i64
        %got = llvm.load %out : !llvm.ptr -> i64
        %want = llvm.load %vp : !llvm.ptr -> i64
        %same = arith.cmpi eq, %got, %want : i64
        %present = arith.cmpi ne, %h, %c0 : i64
        %t = arith.constant true
        %vok = arith.select %present, %same, %t : i1
        %all = arith.andi %okg, %vok : i1
        %bg = arith.select %all, %c0, %c1 : i64
        scf.yield %bg : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Full comparison of `m` with the reference arrays; 1 on mismatch.
  func.func private @hmt_scan(%m: !llvm.ptr, %has: !llvm.ptr, %vals: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2048 = arith.constant 2048 : i64
    %c4096 = arith.constant 4096 : i64
    %res = scf.for %u = %c0 to %c4096 step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %key = arith.subi %u, %c2048 : i64
      %hp = llvm.getelementptr %has[%u] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %h8 = llvm.load %hp : !llvm.ptr -> i8
      %h = arith.extui %h8 : i8 to i64
      %vp = llvm.getelementptr %vals[%u] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %want = llvm.load %vp : !llvm.ptr -> i64
      %present = arith.cmpi ne, %h, %c0 : i64
      %hv = func.call @hmt_has(%m, %out, %key, %want) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
      %ab = func.call @hmt_absent(%m, %key) : (!llvm.ptr, i64) -> i1
      %ok = arith.select %present, %hv, %ab : i1
      %b1 = arith.select %ok, %bad, %c1 : i64
      scf.yield %b1 : i64
    }
    return %res : i64
  }

  func.func @test_hashmap_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c1000 = arith.constant 1000 : i64
    %c4096 = arith.constant 4096 : i64
    %c32768 = arith.constant 32768 : i64
    %ops = arith.constant 100000 : i64
    %seed_a = arith.constant 88172645463325252 : i64
    %seed_b = arith.constant 2463534242 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
    %has_a = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %has_b = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %val_a = llvm.call @alloc_zeroed(%c32768) : (i64) -> !llvm.ptr
    %val_b = llvm.call @alloc_zeroed(%c32768) : (i64) -> !llvm.ptr
    %a = llvm.call @hm_create(%c0) : (i64) -> !llvm.ptr
    %b = llvm.call @hm_create(%c0) : (i64) -> !llvm.ptr
    %aok = llvm.icmp "ne" %a, %null : !llvm.ptr
    %bok = llvm.icmp "ne" %b, %null : !llvm.ptr
    %abok = arith.andi %aok, %bok : i1
    %e0 = func.call @hmt_chk(%c0, %abok, %c1) : (i64, i1, i64) -> i64
    %fin:3 = scf.for %i = %c0 to %ops step %c1 iter_args(%xa = %seed_a, %xb = %seed_b, %e = %e0) -> (i64, i64, i64) : i64 {
      %xa1 = func.call @hmt_xorshift(%xa) : (i64) -> i64
      %xb1 = func.call @hmt_xorshift(%xb) : (i64) -> i64
      %ba = func.call @hmt_step(%a, %has_a, %val_a, %out, %xa1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %bb = func.call @hmt_step(%b, %has_b, %val_b, %out, %xb1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %oka = arith.cmpi eq, %ba, %c0 : i64
      %okb = arith.cmpi eq, %bb, %c0 : i64
      %ea = func.call @hmt_chk(%e, %oka, %c2) : (i64, i1, i64) -> i64
      %eb = func.call @hmt_chk(%ea, %okb, %c3) : (i64, i1, i64) -> i64
      scf.yield %xa1, %xb1, %eb : i64, i64, i64
    }
    %sa = func.call @hmt_scan(%a, %has_a, %val_a, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %sb = func.call @hmt_scan(%b, %has_b, %val_b, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %saok = arith.cmpi eq, %sa, %c0 : i64
    %sbok = arith.cmpi eq, %sb, %c0 : i64
    %e1 = func.call @hmt_chk(%fin#2, %saok, %c4) : (i64, i1, i64) -> i64
    %e2 = func.call @hmt_chk(%e1, %sbok, %c5) : (i64, i1, i64) -> i64
    // Both maps grew well past their initial 8-slot table.
    %cm2048 = arith.constant -2048 : i64
    %c2048 = arith.constant 2048 : i64
    %la = func.call @hmt_count(%a, %cm2048, %c2048) : (!llvm.ptr, i64, i64) -> i64
    %lb = func.call @hmt_count(%b, %cm2048, %c2048) : (!llvm.ptr, i64, i64) -> i64
    %ga = arith.cmpi ugt, %la, %c1000 : i64
    %gb = arith.cmpi ugt, %lb, %c1000 : i64
    %grown = arith.andi %ga, %gb : i1
    %e3 = func.call @hmt_chk(%e2, %grown, %c6) : (i64, i1, i64) -> i64
    llvm.call @hm_destroy(%a) : (!llvm.ptr) -> ()
    llvm.call @hm_destroy(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%has_a) : (!llvm.ptr) -> ()
    llvm.call @free(%has_b) : (!llvm.ptr) -> ()
    llvm.call @free(%val_a) : (!llvm.ptr) -> ()
    llvm.call @free(%val_b) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  // Cycles c of `n` operations as ns/op x 100 at hz.
  func.func private @hmb_ns100(%c: i64, %n: i64, %hz: i64) -> i64 {
    %c100 = arith.constant 100 : i64
    %e9 = arith.constant 1000000000 : i64
    %a = arith.muli %c, %c100 : i64
    %per = arith.divui %a, %n : i64
    %b = arith.muli %per, %e9 : i64
    %r = arith.divui %b, %hz : i64
    return %r : i64
  }

  func.func private @hmb_field(%label: !llvm.ptr, %v: i64) {
    llvm.call @puts(%label) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    return
  }

  // Fills a[0, n) with xorshift64 outputs from seed.
  func.func private @hmb_keys(%a: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %x = scf.for %i = %c0 to %n step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %s1 = func.call @hmt_xorshift(%s) : (i64) -> i64
      %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %s1, %p : i64, !llvm.ptr
      scf.yield %s1 : i64
    }
    return
  }

  // One round of the benchmark below; ns/op x 100 of put, get, get_batch8,
  // miss and del into res[0..5).  Returns the first failed check.
  func.func private @hmb_round(%keys: !llvm.ptr, %miss: !llvm.ptr, %n: i64, %hz: i64, %res: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = arith.muli %n, %c8 : i64
    %out = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
    %m = llvm.call @hm_create(%c0) : (i64) -> !llvm.ptr
    %t0 = native.rdtsc
    %perr = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %r = llvm.call @hm_put(%m, %k, %i) : (!llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      %e1 = func.call @hmt_chk(%e, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %e1 : i64
    }
    %t1 = native.rdtsc
    %hits = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %f = llvm.call @hm_get(%m, %k, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %v = llvm.load %out : !llvm.ptr -> i64
      %same = arith.cmpi eq, %v, %i : i64
      %ok = arith.extui %same : i1 to i64
      %g = arith.andi %f, %ok : i64
      %a1 = arith.addi %a, %g : i64
      scf.yield %a1 : i64
    }
    %t2 = native.rdtsc
    %bvals = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %bn = arith.constant 8 : i64
    %bhits = scf.for %i = %c0 to %n step %bn iter_args(%a = %c0) -> (i64) : i64 {
      %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %vp = llvm.getelementptr %bvals[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %mk = llvm.call @hm_get_batch(%m, %kp, %bn, %vp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %cnt = math.ctpop %mk : i64
      %a1 = arith.addi %a, %cnt : i64
      scf.yield %a1 : i64
    }
    %t2b = native.rdtsc
    %bsame = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %vp = llvm.getelementptr %bvals[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %vp : !llvm.ptr -> i64
      %same = arith.cmpi eq, %v, %i : i64
      %ok = arith.extui %same : i1 to i64
      %a1 = arith.addi %a, %ok : i64
      scf.yield %a1 : i64
    }
    llvm.call @free(%bvals) : (!llvm.ptr) -> ()
    %t2c = native.rdtsc
    %misses = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %kp = llvm.getelementptr %miss[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %f = llvm.call @hm_get(%m, %k, %null) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %a1 = arith.addi %a, %f : i64
      scf.yield %a1 : i64
    }
    %t3 = native.rdtsc
    %dels = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %f = llvm.call @hm_del(%m, %k) : (!llvm.ptr, i64) -> i64
      %a1 = arith.addi %a, %f : i64
      scf.yield %a1 : i64
    }
    %t4 = native.rdtsc
    %e0 = arith.addi %perr, %c0 : i64
    %hok = arith.cmpi eq, %hits, %n : i64
    %e1 = func.call @hmt_chk(%e0, %hok, %c2) : (i64, i1, i64) -> i64
    %mok = arith.cmpi eq, %misses, %c0 : i64
    %e2 = func.call @hmt_chk(%e1, %mok, %c3) : (i64, i1, i64) -> i64
    %dok = arith.cmpi eq, %dels, %n : i64
    %c4 = arith.constant 4 : i64
    %e3a = func.call @hmt_chk(%e2, %dok, %c4) : (i64, i1, i64) -> i64
    %bok0 = arith.cmpi eq, %bhits, %n : i64
    %bok1 = arith.cmpi eq, %bsame, %n : i64
    %bok = arith.andi %bok0, %bok1 : i1
    %c5 = arith.constant 5 : i64
    %e3 = func.call @hmt_chk(%e3a, %bok, %c5) : (i64, i1, i64) -> i64
    %dput = arith.subi %t1, %t0 : i64
    %dget = arith.subi %t2, %t1 : i64
    %dbatch = arith.subi %t2b, %t2 : i64
    %dmiss = arith.subi %t3, %t2c : i64
    %ddel = arith.subi %t4, %t3 : i64
    %nput = func.call @hmb_ns100(%dput, %n, %hz) : (i64, i64, i64) -> i64
    %nget = func.call @hmb_ns100(%dget, %n, %hz) : (i64, i64, i64) -> i64
    %nbatch = func.call @hmb_ns100(%dbatch, %n, %hz) : (i64, i64, i64) -> i64
    %nmiss = func.call @hmb_ns100(%dmiss, %n, %hz) : (i64, i64, i64) -> i64
    %ndel = func.call @hmb_ns100(%ddel, %n, %hz) : (i64, i64, i64) -> i64
    %r1 = llvm.getelementptr %res[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %r2 = llvm.getelementptr %res[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %r3 = llvm.getelementptr %res[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %r4 = llvm.getelementptr %res[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %nput, %res : i64, !llvm.ptr
    llvm.store %nget, %r1 : i64, !llvm.ptr
    llvm.store %nbatch, %r2 : i64, !llvm.ptr
    llvm.store %nmiss, %r3 : i64, !llvm.ptr
    llvm.store %ndel, %r4 : i64, !llvm.ptr
    llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  // Throughput of 2^19 random 64-bit keys, best of 5 rounds per phase: put
  // (growing from an empty map), get of present keys, the same lookups as
  // hm_get_batch of 8 keys, get of absent keys, del.  Prints "bench:
  // hashmap n=524288 put <p> get <g> get_batch8 <b> miss <m> del <d> (ns/op
  // x100)".
  func.func @test_hashmap_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %n = arith.constant 524288 : i64
    %seed_a = arith.constant 88172645463325252 : i64
    %seed_b = arith.constant 6364136223846793005 : i64
    %hz = llvm.call @clock_tsc_hz() : () -> i64
    %bytes = arith.muli %n, %c8 : i64
    %keys = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %miss = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    func.call @hmb_keys(%keys, %n, %seed_a) : (!llvm.ptr, i64, i64) -> ()
    func.call @hmb_keys(%miss, %n, %seed_b) : (!llvm.ptr, i64, i64) -> ()
    %res = llvm.alloca %c5 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %best = llvm.alloca %c5 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    scf.for %j = %c0 to %c5 step %c1 : i64 {
      %bp = llvm.getelementptr %best[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %imax, %bp : i64, !llvm.ptr
    }
    %err = scf.for %r = %c0 to %c5 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %x = func.call @hmb_round(%keys, %miss, %n, %hz, %res) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.for %j = %c0 to %c5 step %c1 : i64 {
        %rp = llvm.getelementptr %res[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %bp = llvm.getelementptr %best[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %rp : !llvm.ptr -> i64
        %b = llvm.load %bp : !llvm.ptr -> i64
        %m = arith.minui %v, %b : i64
        llvm.store %m, %bp : i64, !llvm.ptr
      }
      %first = arith.cmpi eq, %e, %c0 : i64
      %e1 = arith.select %first, %x, %e : i64
      scf.yield %e1 : i64
    }
    %b1 = llvm.getelementptr %best[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %b2 = llvm.getelementptr %best[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %b3 = llvm.getelementptr %best[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %b4 = llvm.getelementptr %best[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %nput = llvm.load %best : !llvm.ptr -> i64
    %nget = llvm.load %b1 : !llvm.ptr -> i64
    %nbatch = llvm.load %b2 : !llvm.ptr -> i64
    %nmiss = llvm.load %b3 : !llvm.ptr -> i64
    %ndel = llvm.load %b4 : !llvm.ptr -> i64
    %l0 = llvm.mlir.addressof @hmb_head : !llvm.ptr
    llvm.call @puts(%l0) : (!llvm.ptr) -> ()
    %l1 = llvm.mlir.addressof @hmb_put : !llvm.ptr
    func.call @hmb_field(%l1, %nput) : (!llvm.ptr, i64) -> ()
    %l2 = llvm.mlir.addressof @hmb_get : !llvm.ptr
    func.call @hmb_field(%l2, %nget) : (!llvm.ptr, i64) -> ()
    %lb = llvm.mlir.addressof @hmb_batch : !llvm.ptr
    func.call @hmb_field(%lb, %nbatch) : (!llvm.ptr, i64) -> ()
    %l3 = llvm.mlir.addressof @hmb_miss : !llvm.ptr
    func.call @hmb_field(%l3, %nmiss) : (!llvm.ptr, i64) -> ()
    %l4 = llvm.mlir.addressof @hmb_del : !llvm.ptr
    func.call @hmb_field(%l4, %ndel) : (!llvm.ptr, i64) -> ()
    %l5 = llvm.mlir.addressof @hmb_tail : !llvm.ptr
    llvm.call @puts(%l5) : (!llvm.ptr) -> ()
    llvm.call @free(%keys) : (!llvm.ptr) -> ()
    llvm.call @free(%miss) : (!llvm.ptr) -> ()
    return %err : i64
  }

  // Compares hm_get_batch over the whole key universe (64 keys per call)
  // with the reference arrays; 1 on mismatch.
  func.func private @hmt_bscan(%m: !llvm.ptr, %has: !llvm.ptr, %vals: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %c2048 = arith.constant 2048 : i64
    %c4096 = arith.constant 4096 : i64
    %keys = llvm.alloca %c64 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %got = llvm.alloca %c64 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %res = scf.for %b = %c0 to %c4096 step %c64 iter_args(%bad = %c0) -> (i64) : i64 {
      scf.for %j = %c0 to %c64 step %c1 : i64 {
        %u = arith.addi %b, %j : i64
        %k = arith.subi %u, %c2048 : i64
        %kp = llvm.getelementptr %keys[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %k, %kp : i64, !llvm.ptr
      }
      %mask = llvm.call @hm_get_batch(%m, %keys, %c64, %got) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %bb = scf.for %j = %c0 to %c64 step %c1 iter_args(%bd = %bad) -> (i64) : i64 {
        %u = arith.addi %b, %j : i64
        %hp = llvm.getelementptr %has[%u] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %h8 = llvm.load %hp : !llvm.ptr -> i8
        %h = arith.extui %h8 : i8 to i64
        %sh = arith.shrui %mask, %j : i64
        %bit = arith.andi %sh, %c1 : i64
        %same = arith.cmpi eq, %bit, %h : i64
        %vp = llvm.getelementptr %vals[%u] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %want = llvm.load %vp : !llvm.ptr -> i64
        %gp = llvm.getelementptr %got[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %g = llvm.load %gp : !llvm.ptr -> i64
        %veq = arith.cmpi eq, %g, %want : i64
        %present = arith.cmpi ne, %h, %c0 : i64
        %t = arith.constant true
        %vok = arith.select %present, %veq, %t : i1
        %ok = arith.andi %same, %vok : i1
        %b1 = arith.select %ok, %bd, %c1 : i64
        scf.yield %b1 : i64
      }
      scf.yield %bb : i64
    }
    return %res : i64
  }

  func.func private @hmt_migrating(%m: !llvm.ptr) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %o = layout.load %m, @hm::@old : !llvm.ptr -> !llvm.ptr
    %mig = llvm.icmp "ne" %o, %null : !llvm.ptr
    return %mig : i1
  }

  // 100k random put/get/del ops (as test_hashmap_random) on a map growing
  // from one group; after every op taken while a migration is in progress
  // the whole key universe is checked with hm_get and hm_get_batch, so
  // lookups, updates and deletions of keys still in the old table are
  // exercised.  At least 100 such states must occur.
  func.func @test_hashmap_migrate() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %c4096 = arith.constant 4096 : i64
    %c32768 = arith.constant 32768 : i64
    %ops = arith.constant 100000 : i64
    %seed = arith.constant 1442695040888963407 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
    %has = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %vals = llvm.call @alloc_zeroed(%c32768) : (i64) -> !llvm.ptr
    %m = llvm.call @hm_create(%c0) : (i64) -> !llvm.ptr
    %mok = llvm.icmp "ne" %m, %null : !llvm.ptr
    %e0 = func.call @hmt_chk(%c0, %mok, %c1) : (i64, i1, i64) -> i64
    %fin:3 = scf.for %i = %c0 to %ops step %c1 iter_args(%x = %seed, %e = %e0, %seen = %c0) -> (i64, i64, i64) : i64 {
      %x1 = func.call @hmt_xorshift(%x) : (i64) -> i64
      %b = func.call @hmt_step(%m, %has, %vals, %out, %x1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %b, %c0 : i64
      %e1 = func.call @hmt_chk(%e, %ok, %c2) : (i64, i1, i64) -> i64
      %mig = func.call @hmt_migrating(%m) : (!llvm.ptr) -> i1
      %r:2 = scf.if %mig -> (i64, i64) {
        %s = func.call @hmt_scan(%m, %has, %vals, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %bs = func.call @hmt_bscan(%m, %has, %vals) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %sok = arith.cmpi eq, %s, %c0 : i64
        %bok = arith.cmpi eq, %bs, %c0 : i64
        %e2 = func.call @hmt_chk(%e1, %sok, %c3) : (i64, i1, i64) -> i64
        %e3 = func.call @hmt_chk(%e2, %bok, %c4) : (i64, i1, i64) -> i64
        %seen1 = arith.addi %seen, %c1 : i64
        scf.yield %e3, %seen1 : i64, i64
      } else {
        scf.yield %e1, %seen : i64, i64
      }
      scf.yield %x1, %r#0, %r#1 : i64, i64, i64
    }
    %many = arith.cmpi uge, %fin#2, %c100 : i64
    %c5 = arith.constant 5 : i64
    %e4 = func.call @hmt_chk(%fin#1, %many, %c5) : (i64, i1, i64) -> i64
    %s = func.call @hmt_scan(%m, %has, %vals, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %s, %c0 : i64
    %c6 = arith.constant 6 : i64
    %e5 = func.call @hmt_chk(%e4, %sok, %c6) : (i64, i1, i64) -> i64
    llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%has) : (!llvm.ptr) -> ()
    llvm.call @free(%vals) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %e5 : i64
  }

  // Churn below the requested capacity: hm_create(100), then 100k rounds of
  // insert key i, delete key i - 99.  Tombstones force rebuilds (seen as
  // the used-slot count dropping across a put), which happen in place: the
  // table block never changes, no migration ever starts (so a map that
  // never exceeds its capacity never allocates and hm_put cannot fail),
  // the table never doubles (8 groups), and the 99 live keys are present
  // after every rebuild and at the end.  Before the in-place purge each
  // rebuild migrated into a freshly allocated table.
  func.func @test_hashmap_purge() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c99 = arith.constant 99 : i64
    %c100 = arith.constant 100 : i64
    %rounds = arith.constant 100000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
    %m = llvm.call @hm_create(%c100) : (i64) -> !llvm.ptr
    %tab0 = layout.load %m, @hm::@tab : !llvm.ptr -> !llvm.ptr
    %fin:2 = scf.for %i = %c0 to %rounds step %c1 iter_args(%e = %c0, %seen = %c0) -> (i64, i64) : i64 {
      %v = arith.addi %i, %c3 : i64
      %u0 = layout.load %m, @hm::@used : !llvm.ptr -> i64
      %p = llvm.call @hm_put(%m, %i, %v) : (!llvm.ptr, i64, i64) -> i64
      %u1 = layout.load %m, @hm::@used : !llvm.ptr -> i64
      %pok = arith.cmpi eq, %p, %c0 : i64
      %e1 = func.call @hmt_chk(%e, %pok, %c1) : (i64, i1, i64) -> i64
      %old = arith.subi %i, %c99 : i64
      %has_old = arith.cmpi sge, %old, %c0 : i64
      %e2 = scf.if %has_old -> (i64) {
        %d = llvm.call @hm_del(%m, %old) : (!llvm.ptr, i64) -> i64
        %dok = arith.cmpi eq, %d, %c1 : i64
        %x = func.call @hmt_chk(%e1, %dok, %c2) : (i64, i1, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %e1 : i64
      }
      %g = layout.load %m, @hm::@groups : !llvm.ptr -> i64
      %same = arith.cmpi eq, %g, %c8 : i64
      %tab = layout.load %m, @hm::@tab : !llvm.ptr -> !llvm.ptr
      %intab = llvm.icmp "eq" %tab, %tab0 : !llvm.ptr
      %mig = func.call @hmt_migrating(%m) : (!llvm.ptr) -> i1
      %t = arith.constant true
      %nomig = arith.xori %mig, %t : i1
      %st0 = arith.andi %same, %intab : i1
      %st1 = arith.andi %st0, %nomig : i1
      %e3 = func.call @hmt_chk(%e2, %st1, %c3) : (i64, i1, i64) -> i64
      %purged = arith.cmpi ult, %u1, %u0 : i64
      %r:2 = scf.if %purged -> (i64, i64) {
        %lo0 = arith.subi %i, %c99 : i64
        %lo1 = arith.addi %lo0, %c1 : i64
        %lo = arith.maxsi %lo1, %c0 : i64
        %hi = arith.addi %i, %c1 : i64
        %ex = scf.for %k = %lo to %hi step %c1 iter_args(%a = %e3) -> (i64) : i64 {
          %w = arith.addi %k, %c3 : i64
          %ok = func.call @hmt_has(%m, %out, %k, %w) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
          %a1 = func.call @hmt_chk(%a, %ok, %c4) : (i64, i1, i64) -> i64
          scf.yield %a1 : i64
        }
        %s1 = arith.addi %seen, %c1 : i64
        scf.yield %ex, %s1 : i64, i64
      } else {
        scf.yield %e3, %seen : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    %rebuilt = arith.cmpi ugt, %fin#1, %c0 : i64
    %c5 = arith.constant 5 : i64
    %e4 = func.call @hmt_chk(%fin#0, %rebuilt, %c5) : (i64, i1, i64) -> i64
    %lo = arith.subi %rounds, %c99 : i64
    %e5 = scf.for %k = %lo to %rounds step %c1 iter_args(%a = %e4) -> (i64) : i64 {
      %w = arith.addi %k, %c3 : i64
      %ok = func.call @hmt_has(%m, %out, %k, %w) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
      %c6 = arith.constant 6 : i64
      %a1 = func.call @hmt_chk(%a, %ok, %c6) : (i64, i1, i64) -> i64
      scf.yield %a1 : i64
    }
    %gone = func.call @hmt_absent(%m, %c0) : (!llvm.ptr, i64) -> i1
    %c7 = arith.constant 7 : i64
    %e6 = func.call @hmt_chk(%e5, %gone, %c7) : (i64, i1, i64) -> i64
    llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  // hm_get_batch equals hm_get: 5000 random keys in a map, batches of
  // n = 0, 1, 7, 8, 9, 63, 64 mixing present and absent keys; also checks
  // that vals of absent keys are left untouched.
  func.func @test_hashmap_batch() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c5000 = arith.constant 5000 : i64
    %sentinel = arith.constant 12345678 : i64
    %seed = arith.constant 7046029254386353131 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
    %m = llvm.call @hm_create(%c0) : (i64) -> !llvm.ptr
    %last = scf.for %i = %c0 to %c5000 step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = func.call @hmt_xorshift(%x) : (i64) -> i64
      // Only even keys go in; odd ones stay absent.
      %k = arith.shli %x1, %c1 : i64
      %p = llvm.call @hm_put(%m, %k, %i) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x1 : i64
    }
    %keys = llvm.alloca %c64 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vals = llvm.alloca %c64 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sizes = arith.constant dense<[0, 1, 7, 8, 9, 63, 64]> : vector<7xi64>
    %c7 = arith.constant 7 : i64
    %rounds = arith.constant 200 : i64
    %fin:2 = scf.for %r = %c0 to %rounds step %c1 iter_args(%x = %seed, %e = %c0) -> (i64, i64) : i64 {
      %si = arith.remui %r, %c7 : i64
      %sidx = arith.index_cast %si : i64 to index
      %n = vector.extract %sizes[%sidx] : i64 from vector<7xi64>
      // Keys: replay the insertion stream, flipping the low bit of every
      // third one (absent).
      %x2 = scf.for %j = %c0 to %n step %c1 iter_args(%y = %x) -> (i64) : i64 {
        %y1 = func.call @hmt_xorshift(%y) : (i64) -> i64
        %k0 = arith.shli %y1, %c1 : i64
        %jm = arith.remui %j, %c3 : i64
        %odd = arith.cmpi eq, %jm, %c2 : i64
        %k1 = arith.ori %k0, %c1 : i64
        %k = arith.select %odd, %k1, %k0 : i64
        %kp = llvm.getelementptr %keys[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %k, %kp : i64, !llvm.ptr
        %vp = llvm.getelementptr %vals[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %sentinel, %vp : i64, !llvm.ptr
        scf.yield %y1 : i64
      }
      %mask = llvm.call @hm_get_batch(%m, %keys, %n, %vals) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %e2 = scf.for %j = %c0 to %n step %c1 iter_args(%a = %e) -> (i64) : i64 {
        %kp = llvm.getelementptr %keys[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %kp : !llvm.ptr -> i64
        %f = llvm.call @hm_get(%m, %k, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %want = llvm.load %out : !llvm.ptr -> i64
        %sh = arith.shrui %mask, %j : i64
        %bit = arith.andi %sh, %c1 : i64
        %same = arith.cmpi eq, %bit, %f : i64
        %vp = llvm.getelementptr %vals[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %got = llvm.load %vp : !llvm.ptr -> i64
        %present = arith.cmpi ne, %f, %c0 : i64
        %expect = arith.select %present, %want, %sentinel : i64
        %veq = arith.cmpi eq, %got, %expect : i64
        %ok = arith.andi %same, %veq : i1
        %a1 = func.call @hmt_chk(%a, %ok, %c1) : (i64, i1, i64) -> i64
        scf.yield %a1 : i64
      }
      // Above n no bit is set.
      %nm = arith.cmpi ult, %n, %c64 : i64
      %hi = scf.if %nm -> (i64) {
        %xs = arith.shrui %mask, %n : i64
        scf.yield %xs : i64
      } else {
        scf.yield %c0 : i64
      }
      %clean = arith.cmpi eq, %hi, %c0 : i64
      %e3 = func.call @hmt_chk(%e2, %clean, %c2) : (i64, i1, i64) -> i64
      %restart = arith.cmpi eq, %si, %c0 : i64
      %xn = arith.select %restart, %seed, %x2 : i64
      scf.yield %xn, %e3 : i64, i64
    }
    llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %fin#1 : i64
  }

  // Count of control bytes equal to b in group gi of m's current table.
  func.func private @hmt_ctrl_count(%m: !llvm.ptr, %gi: i64, %b: i8) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c272 = arith.constant 272 : i64
    %t = layout.load %m, @hm::@tab : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %gi, %c272 : i64
    %gp = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = scf.for %j = %c0 to %c16 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %gp[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %p : !llvm.ptr -> i8
      %eq = arith.cmpi eq, %v, %b : i8
      %x = arith.extui %eq : i1 to i64
      %a1 = arith.addi %a, %x : i64
      scf.yield %a1 : i64
    }
    return %n : i64
  }

  // The next key after k whose home group in a 2-group table is g.
  func.func private @hmt_key_home(%k: i64, %g: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %r = scf.while (%x = %k) : (i64) -> i64 {
      %x1 = arith.addi %x, %c1 : i64
      %h = llvm.call @mix64(%x1) : (i64) -> i64
      %h1 = arith.shrui %h, %c7 : i64
      %home = arith.andi %h1, %c1 : i64
      %other = arith.cmpi ne, %home, %g : i64
      scf.condition(%other) %x1 : i64
    } do {
    ^bb0(%b: i64):
      scf.yield %b : i64
    }
    return %r : i64
  }

  // Erase marks: in a 2-group table, 16 keys homed in group 0 fill it and a
  // 17th spills to group 1.  Deleting one of the 16 leaves a tombstone
  // (DELETED) because group 0 has no EMPTY byte, and the spilled key stays
  // reachable through it; deleting a key of group 1, which still has EMPTY
  // bytes, writes EMPTY (no tombstone); a new group-0 key reuses the
  // tombstone.  Fails if erase always writes either marker.
  func.func @test_hashmap_tombstone() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %del = arith.constant -2 : i8
    %emp = arith.constant -128 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.call @alloc(%c8) : (i64) -> !llvm.ptr
    %keys = llvm.alloca %c17 x i64 : (i64) -> !llvm.ptr
    %m = llvm.call @hm_create(%c20) : (i64) -> !llvm.ptr
    %g = layout.load %m, @hm::@groups : !llvm.ptr -> i64
    %g2 = arith.cmpi eq, %g, %c2 : i64
    %e0 = func.call @hmt_chk(%c0, %g2, %c1) : (i64, i1, i64) -> i64
    %last = scf.for %i = %c0 to %c17 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %k1 = func.call @hmt_key_home(%k, %c0) : (i64, i64) -> i64
      %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k1, %kp : i64, !llvm.ptr
      %r = llvm.call @hm_put(%m, %k1, %i) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %k1 : i64
    }
    %b = func.call @hmt_key_home(%last, %c1) : (i64, i64) -> i64
    %rb = llvm.call @hm_put(%m, %b, %c7) : (!llvm.ptr, i64, i64) -> i64
    %full = func.call @hmt_ctrl_count(%m, %c0, %emp) : (!llvm.ptr, i64, i8) -> i64
    %isfull = arith.cmpi eq, %full, %c0 : i64
    %e1 = func.call @hmt_chk(%e0, %isfull, %c2) : (i64, i1, i64) -> i64
    %k3p = llvm.getelementptr %keys[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %k3 = llvm.load %k3p : !llvm.ptr -> i64
    %d3 = llvm.call @hm_del(%m, %k3) : (!llvm.ptr, i64) -> i64
    %t0 = func.call @hmt_ctrl_count(%m, %c0, %del) : (!llvm.ptr, i64, i8) -> i64
    %one = arith.cmpi eq, %t0, %c1 : i64
    %e2 = func.call @hmt_chk(%e1, %one, %c3) : (i64, i1, i64) -> i64
    %k16p = llvm.getelementptr %keys[16] : (!llvm.ptr) -> !llvm.ptr, i64
    %k16 = llvm.load %k16p : !llvm.ptr -> i64
    %h16 = func.call @hmt_has(%m, %out, %k16, %c16) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %e3 = func.call @hmt_chk(%e2, %h16, %c4) : (i64, i1, i64) -> i64
    %db = llvm.call @hm_del(%m, %b) : (!llvm.ptr, i64) -> i64
    %t1 = func.call @hmt_ctrl_count(%m, %c1, %del) : (!llvm.ptr, i64, i8) -> i64
    %none = arith.cmpi eq, %t1, %c0 : i64
    %e4 = func.call @hmt_chk(%e3, %none, %c5) : (i64, i1, i64) -> i64
    %n = func.call @hmt_key_home(%k16, %c0) : (i64, i64) -> i64
    %rn = llvm.call @hm_put(%m, %n, %c1) : (!llvm.ptr, i64, i64) -> i64
    %t2 = func.call @hmt_ctrl_count(%m, %c0, %del) : (!llvm.ptr, i64, i8) -> i64
    %reused = arith.cmpi eq, %t2, %c0 : i64
    %e5 = func.call @hmt_chk(%e4, %reused, %c6) : (i64, i1, i64) -> i64
    %o = layout.load %m, @hm::@old : !llvm.ptr -> !llvm.ptr
    %nomig = llvm.icmp "eq" %o, %null : !llvm.ptr
    %e6 = func.call @hmt_chk(%e5, %nomig, %c7) : (i64, i1, i64) -> i64
    llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %e6 : i64
  }
}
