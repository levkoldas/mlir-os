// Blocked Bloom filter tests (lib/container/bloom.mlir).
//
// test_bloom_basic: a filter for 20000 keys at 10 bits per key (k = 6,
//   391 blocks) holds keys mix64-spread from 0..19999: every added key
//   answers maybe (no false negatives), bloom_full turns on exactly at the
//   20001st add, and of 200000 keys never added at most 1.5% answer maybe
//   (the Putze et al. model gives 0.96% at full load; the measured rate is
//   printed as "bloom: fpr_ppm <n>").  Out-of-range sizes are rejected
//   (expected >= 2^32, bits per key 0 or 65) and bloom_free(null) is a
//   no-op.
// test_bloom_concurrent: 4 tasks add 20000 keys each (disjoint ranges)
//   to one filter at once, without a lock: afterwards every key answers
//   maybe and the add count is exactly 80000 (bloom_full only past it).
module {
  llvm.func @bloom_new(i64, i64) -> !llvm.ptr
  llvm.func @bloom_add(!llvm.ptr, i64)
  llvm.func @bloom_maybe(!llvm.ptr, i64) -> i1
  llvm.func @bloom_full(!llvm.ptr) -> i1
  llvm.func @bloom_free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @m_fpr("bloom: fpr_ppm \00")

  // The i-th test key: a multiplicative spread, distinct for distinct i.
  func.func private @key(%i: i64) -> i64 {
    %g = arith.constant -7046029254386353131 : i64
    %x = arith.muli %i, %g : i64
    return %x : i64
  }

  func.func @test_bloom_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c65 = arith.constant 65 : i64
    %n = arith.constant 20000 : i64
    %m = arith.constant 200000 : i64
    %maxppm = arith.constant 15000 : i64
    %mill = arith.constant 1000000 : i64
    %big = arith.constant 4294967296 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = llvm.call @bloom_new(%n, %c10) : (i64, i64) -> !llvm.ptr
    %made = llvm.icmp "ne" %f, %null : !llvm.ptr
    %a0 = func.call @t_expect(%c0, %made, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %made -> (i64) {
      // n adds: bloom_full stays off throughout.
      %early = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %k = func.call @key(%i) : (i64) -> i64
        llvm.call @bloom_add(%f, %k) : (!llvm.ptr, i64) -> ()
        %fu = llvm.call @bloom_full(%f) : (!llvm.ptr) -> i1
        %fe = arith.extui %fu : i1 to i64
        %e1 = arith.addi %e, %fe : i64
        scf.yield %e1 : i64
      }
      %noearly = arith.cmpi eq, %early, %c0 : i64
      %a1 = func.call @t_expect(%a0, %noearly, %c2) : (i64, i1, i64) -> i64
      %miss = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %k = func.call @key(%i) : (i64) -> i64
        %y = llvm.call @bloom_maybe(%f, %k) : (!llvm.ptr, i64) -> i1
        %ye = arith.extui %y : i1 to i64
        %no = arith.subi %c1, %ye : i64
        %e1 = arith.addi %e, %no : i64
        scf.yield %e1 : i64
      }
      %nofn = arith.cmpi eq, %miss, %c0 : i64
      %a2 = func.call @t_expect(%a1, %nofn, %c3) : (i64, i1, i64) -> i64
      %hi = arith.addi %n, %m : i64
      %fp = scf.for %i = %n to %hi step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %k = func.call @key(%i) : (i64) -> i64
        %y = llvm.call @bloom_maybe(%f, %k) : (!llvm.ptr, i64) -> i1
        %ye = arith.extui %y : i1 to i64
        %e1 = arith.addi %e, %ye : i64
        scf.yield %e1 : i64
      }
      %fpm = arith.muli %fp, %mill : i64
      %ppm = arith.divui %fpm, %m : i64
      %mf = llvm.mlir.addressof @m_fpr : !llvm.ptr
      llvm.call @puts(%mf) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ppm) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      %fprok = arith.cmpi ule, %ppm, %maxppm : i64
      %a3 = func.call @t_expect(%a2, %fprok, %c4) : (i64, i1, i64) -> i64
      // The (n + 1)th add is over the sizing.
      %kx = func.call @key(%hi) : (i64) -> i64
      llvm.call @bloom_add(%f, %kx) : (!llvm.ptr, i64) -> ()
      %full = llvm.call @bloom_full(%f) : (!llvm.ptr) -> i1
      %a4 = func.call @t_expect(%a3, %full, %c5) : (i64, i1, i64) -> i64
      llvm.call @bloom_free(%f) : (!llvm.ptr) -> ()
      scf.yield %a4 : i64
    } else {
      scf.yield %a0 : i64
    }
    // Rejected sizes; freeing null.
    %b1 = llvm.call @bloom_new(%big, %c10) : (i64, i64) -> !llvm.ptr
    %b2 = llvm.call @bloom_new(%n, %c0) : (i64, i64) -> !llvm.ptr
    %b3 = llvm.call @bloom_new(%n, %c65) : (i64, i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %b1, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %b2, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %b3, %null : !llvm.ptr
    %n12 = arith.andi %n1, %n2 : i1
    %rej = arith.andi %n12, %n3 : i1
    llvm.call @bloom_free(%null) : (!llvm.ptr) -> ()
    %res = func.call @t_expect(%r, %rej, %c6) : (i64, i1, i64) -> i64
    return %res : i64
  }

  // Worker: arg = {filter, first key index}; adds 20000 keys.
  func.func private @bloom_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant 20000 : i64
    %f = llvm.load %arg : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %b = llvm.load %bp : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %j = arith.addi %b, %i : i64
      %k = func.call @key(%j) : (i64) -> i64
      llvm.call @bloom_add(%f, %k) : (!llvm.ptr, i64) -> ()
    }
    return %c0 : i64
  }

  func.func @test_bloom_concurrent() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %per = arith.constant 20000 : i64
    %total = arith.constant 80000 : i64
    %f = llvm.call @bloom_new(%total, %c10) : (i64, i64) -> !llvm.ptr
    %args = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %hs = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    scf.for %t = %c0 to %c4 step %c1 : i64 {
      %t2 = arith.muli %t, %c2 : i64
      %a = llvm.getelementptr %args[%t2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %f, %a : !llvm.ptr, !llvm.ptr
      %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %b = arith.muli %t, %per : i64
      llvm.store %b, %a1 : i64, !llvm.ptr
      %h = work.spawn @bloom_worker(%a) io
      %hp = llvm.getelementptr %hs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
    }
    scf.for %t = %c0 to %c4 step %c1 : i64 {
      %hp = llvm.getelementptr %hs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %v = work.join %h
    }
    %all = scf.for %i = %c0 to %total step %c1 iter_args(%ok = %c0) -> (i64) : i64 {
      %k = func.call @key(%i) : (i64) -> i64
      %m = llvm.call @bloom_maybe(%f, %k) : (!llvm.ptr, i64) -> i1
      %r = func.call @t_expect(%ok, %m, %c1) : (i64, i1, i64) -> i64
      scf.yield %r : i64
    }
    %full = llvm.call @bloom_full(%f) : (!llvm.ptr) -> i1
    %t = arith.constant true
    %nf = arith.xori %full, %t : i1
    %a2 = func.call @t_expect(%all, %nf, %c2) : (i64, i1, i64) -> i64
    %k0 = func.call @key(%total) : (i64) -> i64
    llvm.call @bloom_add(%f, %k0) : (!llvm.ptr, i64) -> ()
    %full2 = llvm.call @bloom_full(%f) : (!llvm.ptr) -> i1
    %a3 = func.call @t_expect(%a2, %full2, %c3) : (i64, i1, i64) -> i64
    llvm.call @bloom_free(%f) : (!llvm.ptr) -> ()
    return %a3 : i64
  }
}
