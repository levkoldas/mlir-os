// S3-FIFO tests.  Residency is observed through the API alone: a tracker
// {shadow hash map, resident count} learns every insertion from a miss of
// s3_access and every eviction from the eviction callback, and every
// access must hit exactly when the tracker holds the key (a hit on a key
// that is not resident, or a miss on one that is, fails the test).
//
// test_s3fifo_kat: a 22-access trace on an 8-entry cache (S = 1, M = 7)
//   gives 9 hits and leaves exactly {0, 1, 2, 9} cached; capacities below 2
//   are rejected.
// test_s3fifo_two: two caches driven together for 100k steps.  A (200
//   entries) sees a hot working set of 150 keys interleaved 1:1 with a
//   scan of never-repeated keys (an LRU of the same size hits ~55% here):
//   in the second half >= 95% of hot accesses must hit and at the end all
//   150 hot keys must be cached, i.e. the one-hit wonders went through S
//   and G without evicting M.  B (50 entries) cycles over 40 keys and must
//   hit on every access after warm-up.  Neither cache may exceed its
//   capacity.
// test_s3fifo_evict_cb: 4000 random accesses over 64 keys on a 16-entry
//   cache: every reported key was resident, at most 16 are reported per
//   access, the cache never exceeds 16 keys and evictions happen.
module {
  llvm.func @s3_create(i64) -> !llvm.ptr
  llvm.func @s3_destroy(!llvm.ptr)
  llvm.func @s3_access(!llvm.ptr, i64) -> i64
  llvm.func @s3_set_evict(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.mlir.global internal constant @s3_trace(dense<[0, 1, 2, 0, 3, 1, 2, 4, 0, 1, 5, 6, 7, 0, 2, 1, 8, 9, 0, 2, 1, 0]> : tensor<22xi64>) {addr_space = 0 : i32} : !llvm.array<22 x i64>
  // Expected residency of keys 0..9 after the trace.
  llvm.mlir.global internal constant @s3_resident(dense<[1, 1, 1, 0, 0, 0, 0, 0, 0, 1]> : tensor<10xi64>) {addr_space = 0 : i32} : !llvm.array<10 x i64>

  //===-- tracker ------------------------------------------------------------===//
  // Four 8-byte words: 0 shadow hash map (key -> 1 while resident),
  // 1 resident keys, 2 keys reported evicted, 3 disagreements.

  func.func private @tr_field(%t: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @tr_ld(%t: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @tr_field(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @tr_add(%t: !llvm.ptr, %i: i64, %d: i64) {
    %p = func.call @tr_field(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    %v1 = arith.addi %v, %d : i64
    llvm.store %v1, %p : i64, !llvm.ptr
    return
  }
  func.func private @tr_shadow(%t: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %p = func.call @tr_field(%t, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %m = llvm.load %p : !llvm.ptr -> !llvm.ptr
    return %m : !llvm.ptr
  }

  // A tracker for s3 (installed as its eviction callback context).
  func.func private @tr_new(%s3: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %t = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
    %m = llvm.call @hm_create(%c32) : (i64) -> !llvm.ptr
    %p = func.call @tr_field(%t, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %m, %p : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @tr_evicted
    llvm.call @s3_set_evict(%s3, %fp, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %t : !llvm.ptr
  }
  func.func private @tr_free(%t: !llvm.ptr) {
    %m = func.call @tr_shadow(%t) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }

  // Eviction callback: key must have been resident.
  func.func private @tr_evicted(%t: !llvm.ptr, %key: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %m = func.call @tr_shadow(%t) : (!llvm.ptr) -> !llvm.ptr
    %was = llvm.call @hm_del(%m, %key) : (!llvm.ptr, i64) -> i64
    %gone = arith.subi %c0, %was : i64
    func.call @tr_add(%t, %c1, %gone) : (!llvm.ptr, i64, i64) -> ()
    func.call @tr_add(%t, %c2, %c1) : (!llvm.ptr, i64, i64) -> ()
    %not = arith.cmpi eq, %was, %c0 : i64
    %bad = arith.extui %not : i1 to i64
    func.call @tr_add(%t, %c3, %bad) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // s3_access through the tracker: the hit result, and the tracker's bad
  // count grows when it disagrees with the shadow.
  func.func private @tr_access(%s3: !llvm.ptr, %t: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = func.call @tr_shadow(%t) : (!llvm.ptr) -> !llvm.ptr
    %before = llvm.call @hm_get(%m, %key, %null) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hit = llvm.call @s3_access(%s3, %key) : (!llvm.ptr, i64) -> i64
    %miss = arith.cmpi eq, %hit, %c0 : i64
    scf.if %miss {
      %p = llvm.call @hm_put(%m, %key, %c1) : (!llvm.ptr, i64, i64) -> i64
      func.call @tr_add(%t, %c1, %c1) : (!llvm.ptr, i64, i64) -> ()
    }
    %differ = arith.cmpi ne, %hit, %before : i64
    %bad = arith.extui %differ : i1 to i64
    func.call @tr_add(%t, %c3, %bad) : (!llvm.ptr, i64, i64) -> ()
    return %hit : i64
  }

  func.func private @tr_holds(%t: !llvm.ptr, %key: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %m = func.call @tr_shadow(%t) : (!llvm.ptr) -> !llvm.ptr
    %h = llvm.call @hm_get(%m, %key, %null) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %h : i64
  }

  //===-- tests -------------------------------------------------------------===//

  func.func @test_s3fifo_kat() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c22 = arith.constant 22 : i64
    %c100 = arith.constant 100 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bad0 = llvm.call @s3_create(%c0) : (i64) -> !llvm.ptr
    %bad1 = llvm.call @s3_create(%c1) : (i64) -> !llvm.ptr
    %s3 = llvm.call @s3_create(%c8) : (i64) -> !llvm.ptr
    %isnull = llvm.icmp "eq" %s3, %null : !llvm.ptr
    %res = scf.if %isnull -> (i64) {
      scf.yield %c100 : i64
    } else {
      %t = func.call @tr_new(%s3) : (!llvm.ptr) -> !llvm.ptr
      %tr = llvm.mlir.addressof @s3_trace : !llvm.ptr
      %hits:2 = scf.for %i = %c0 to %c22 step %c1 iter_args(%h = %c0, %over = %c0) -> (i64, i64) : i64 {
        %kp = llvm.getelementptr %tr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %kp : !llvm.ptr -> i64
        %r = func.call @tr_access(%s3, %t, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %h1 = arith.addi %h, %r : i64
        %len = func.call @tr_ld(%t, %c1) : (!llvm.ptr, i64) -> i64
        %big = arith.cmpi ugt, %len, %c8 : i64
        %o1 = arith.select %big, %c1, %over : i64
        scf.yield %h1, %o1 : i64, i64
      }
      %rs = llvm.mlir.addressof @s3_resident : !llvm.ptr
      %mism = scf.for %k2 = %c0 to %c10 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
        %ep = llvm.getelementptr %rs[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %want = llvm.load %ep : !llvm.ptr -> i64
        %got = func.call @tr_holds(%t, %k2) : (!llvm.ptr, i64) -> i64
        %diff = arith.cmpi ne, %got, %want : i64
        %m1 = arith.select %diff, %c1, %m : i64
        scf.yield %m1 : i64
      }
      %len2 = func.call @tr_ld(%t, %c1) : (!llvm.ptr, i64) -> i64
      %nbad = func.call @tr_ld(%t, %c3) : (!llvm.ptr, i64) -> i64
      %k1a = llvm.icmp "eq" %bad0, %null : !llvm.ptr
      %k1b = llvm.icmp "eq" %bad1, %null : !llvm.ptr
      %k1 = arith.andi %k1a, %k1b : i1
      %k2 = arith.cmpi eq, %hits#0, %c9 : i64
      %k3 = arith.cmpi eq, %hits#1, %c0 : i64
      %k4 = arith.cmpi eq, %mism, %c0 : i64
      %k5 = arith.cmpi eq, %len2, %c4 : i64
      %k6 = arith.cmpi eq, %nbad, %c0 : i64
      %e2 = arith.constant 2 : i64
      %e3 = arith.constant 3 : i64
      %e4 = arith.constant 4 : i64
      %e5 = arith.constant 5 : i64
      %e6 = arith.constant 6 : i64
      %t6 = arith.select %k6, %c0, %e6 : i64
      %t5 = arith.select %k5, %t6, %e5 : i64
      %t4 = arith.select %k4, %t5, %e4 : i64
      %t3 = arith.select %k3, %t4, %e3 : i64
      %t2 = arith.select %k2, %t3, %e2 : i64
      %t1 = arith.select %k1, %t2, %c1 : i64
      llvm.call @s3_destroy(%s3) : (!llvm.ptr) -> ()
      func.call @tr_free(%t) : (!llvm.ptr) -> ()
      scf.yield %t1 : i64
    }
    return %res : i64
  }

  func.func @test_s3fifo_two() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c95 = arith.constant 95 : i64
    %c100 = arith.constant 100 : i64
    %c150 = arith.constant 150 : i64
    %c200 = arith.constant 200 : i64
    %half = arith.constant 50000 : i64
    %steps = arith.constant 100000 : i64
    %scanbase = arith.constant 1000000000 : i64
    %bbase = arith.constant 2000000000 : i64
    %seed = arith.constant 88172645463325252 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sa = llvm.call @s3_create(%c200) : (i64) -> !llvm.ptr
    %sb = llvm.call @s3_create(%c50) : (i64) -> !llvm.ptr
    %na = llvm.icmp "eq" %sa, %null : !llvm.ptr
    %nb = llvm.icmp "eq" %sb, %null : !llvm.ptr
    %anynull = arith.ori %na, %nb : i1
    %res = scf.if %anynull -> (i64) {
      scf.yield %c1 : i64
    } else {
      %ta = func.call @tr_new(%sa) : (!llvm.ptr) -> !llvm.ptr
      %tb = func.call @tr_new(%sb) : (!llvm.ptr) -> !llvm.ptr
      // State: rng, hot hits, hot accesses counted, B misses after warm-up,
      // first capacity violation code.
      %fin:5 = scf.for %i = %c0 to %steps step %c1 iter_args(%x0 = %seed, %hh = %c0, %ht = %c0, %bm = %c0, %err = %c0) -> (i64, i64, i64, i64, i64) : i64 {
        %a = arith.shli %x0, %c13 : i64
        %x1 = arith.xori %x0, %a : i64
        %b = arith.shrui %x1, %c7 : i64
        %x2 = arith.xori %x1, %b : i64
        %c = arith.shli %x2, %c17 : i64
        %x3 = arith.xori %x2, %c : i64
        %par = arith.remui %i, %c2 : i64
        %even = arith.cmpi eq, %par, %c0 : i64
        %hot = arith.remui %x3, %c150 : i64
        %scan = arith.addi %scanbase, %i : i64
        %ka = arith.select %even, %hot, %scan : i64
        %ha = func.call @tr_access(%sa, %ta, %ka) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %late = arith.cmpi uge, %i, %half : i64
        %count = arith.andi %even, %late : i1
        %hh1 = arith.addi %hh, %ha : i64
        %ht1 = arith.addi %ht, %c1 : i64
        %hh2 = arith.select %count, %hh1, %hh : i64
        %ht2 = arith.select %count, %ht1, %ht : i64
        %bi = arith.remui %i, %c40 : i64
        %kb = arith.addi %bbase, %bi : i64
        %hb = func.call @tr_access(%sb, %tb, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %warm = arith.cmpi uge, %i, %c200 : i64
        %missb = arith.cmpi eq, %hb, %c0 : i64
        %bad = arith.andi %warm, %missb : i1
        %bm1 = arith.addi %bm, %c1 : i64
        %bm2 = arith.select %bad, %bm1, %bm : i64
        %la = func.call @tr_ld(%ta, %c1) : (!llvm.ptr, i64) -> i64
        %lb = func.call @tr_ld(%tb, %c1) : (!llvm.ptr, i64) -> i64
        %oka = arith.cmpi ule, %la, %c200 : i64
        %okb = arith.cmpi ule, %lb, %c50 : i64
        %e2 = arith.constant 2 : i64
        %e3 = arith.constant 3 : i64
        %s3v = arith.select %okb, %c0, %e3 : i64
        %s2 = arith.select %oka, %s3v, %e2 : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %err1 = arith.select %clean, %s2, %err : i64
        scf.yield %x3, %hh2, %ht2, %bm2, %err1 : i64, i64, i64, i64, i64
      }
      %resident = scf.for %k = %c0 to %c150 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %in = func.call @tr_holds(%ta, %k) : (!llvm.ptr, i64) -> i64
        %acc1 = arith.addi %acc, %in : i64
        scf.yield %acc1 : i64
      }
      %old = arith.constant 1000000001 : i64
      %oldin = func.call @tr_holds(%ta, %old) : (!llvm.ptr, i64) -> i64
      %bada = func.call @tr_ld(%ta, %c3) : (!llvm.ptr, i64) -> i64
      %badb = func.call @tr_ld(%tb, %c3) : (!llvm.ptr, i64) -> i64
      %badab = arith.ori %bada, %badb : i64
      %k4 = arith.cmpi eq, %badab, %c0 : i64
      %hh100 = arith.muli %fin#1, %c100 : i64
      %ht95 = arith.muli %fin#2, %c95 : i64
      %k5 = arith.cmpi uge, %hh100, %ht95 : i64
      %k6 = arith.cmpi eq, %fin#3, %c0 : i64
      %k7 = arith.cmpi eq, %resident, %c150 : i64
      %k8 = arith.cmpi eq, %oldin, %c0 : i64
      %e4 = arith.constant 4 : i64
      %e5 = arith.constant 5 : i64
      %e6 = arith.constant 6 : i64
      %e7 = arith.constant 7 : i64
      %e8 = arith.constant 8 : i64
      %t8 = arith.select %k8, %c0, %e8 : i64
      %t7 = arith.select %k7, %t8, %e7 : i64
      %t6 = arith.select %k6, %t7, %e6 : i64
      %t5 = arith.select %k5, %t6, %e5 : i64
      %t4 = arith.select %k4, %t5, %e4 : i64
      %loopok = arith.cmpi eq, %fin#4, %c0 : i64
      %t = arith.select %loopok, %t4, %fin#4 : i64
      func.call @tr_free(%ta) : (!llvm.ptr) -> ()
      func.call @tr_free(%tb) : (!llvm.ptr) -> ()
      scf.yield %t : i64
    }
    scf.if %na {
    } else {
      llvm.call @s3_destroy(%sa) : (!llvm.ptr) -> ()
    }
    scf.if %nb {
    } else {
      llvm.call @s3_destroy(%sb) : (!llvm.ptr) -> ()
    }
    return %res : i64
  }

  func.func @test_s3fifo_evict_cb() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c63 = arith.constant 63 : i64
    %steps = arith.constant 4000 : i64
    %seed = arith.constant 2463534242 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s3 = llvm.call @s3_create(%c16) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %s3, %null : !llvm.ptr
    %res = scf.if %n0 -> (i64) {
      scf.yield %c1 : i64
    } else {
      %t = func.call @tr_new(%s3) : (!llvm.ptr) -> !llvm.ptr
      // State: rng, first failure code.
      %fin:2 = scf.for %i = %c0 to %steps step %c1 iter_args(%x0 = %seed, %err = %c0) -> (i64, i64) : i64 {
        %a = arith.shli %x0, %c13 : i64
        %x1 = arith.xori %x0, %a : i64
        %b = arith.shrui %x1, %c7 : i64
        %x2 = arith.xori %x1, %b : i64
        %c = arith.shli %x2, %c17 : i64
        %x3 = arith.xori %x2, %c : i64
        %key = arith.andi %x3, %c63 : i64
        %r0 = func.call @tr_ld(%t, %c2) : (!llvm.ptr, i64) -> i64
        %hit = func.call @tr_access(%s3, %t, %key) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %r1 = func.call @tr_ld(%t, %c2) : (!llvm.ptr, i64) -> i64
        %nrep = arith.subi %r1, %r0 : i64
        %fits = arith.cmpi ule, %nrep, %c16 : i64
        %len = func.call @tr_ld(%t, %c1) : (!llvm.ptr, i64) -> i64
        %cap = arith.cmpi ule, %len, %c16 : i64
        %e2 = arith.constant 2 : i64
        %e3 = arith.constant 3 : i64
        %v3 = arith.select %cap, %c0, %e3 : i64
        %v2 = arith.select %fits, %v3, %e2 : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %err1 = arith.select %clean, %v2, %err : i64
        scf.yield %x3, %err1 : i64, i64
      }
      %reported = func.call @tr_ld(%t, %c2) : (!llvm.ptr, i64) -> i64
      %nbad = func.call @tr_ld(%t, %c3) : (!llvm.ptr, i64) -> i64
      %some = arith.cmpi ugt, %reported, %c0 : i64
      %good = arith.cmpi eq, %nbad, %c0 : i64
      %e4 = arith.constant 4 : i64
      %e5 = arith.constant 5 : i64
      %t5 = arith.select %some, %c0, %e5 : i64
      %t4 = arith.select %good, %t5, %e4 : i64
      %loopok = arith.cmpi eq, %fin#1, %c0 : i64
      %r = arith.select %loopok, %t4, %fin#1 : i64
      llvm.call @s3_destroy(%s3) : (!llvm.ptr) -> ()
      func.call @tr_free(%t) : (!llvm.ptr) -> ()
      scf.yield %r : i64
    }
    return %res : i64
  }
}
