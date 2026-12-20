// Count-Min sketch tests (lib/sketch/cms.mlir).
//
// test_cms_zipf  10^5 draws from a Zipf(1.1) law over 10^4 keys into a
//                sketch with eps = 1%, delta = 1% (w = 512, d = 5): every
//                estimate is >= the exact count, and at most a delta
//                fraction of the keys (100) exceed it by more than eps N;
//                the dimensions and N are as configured.  Prints "bench:
//                cms zipf n=100000 eps N=1000 max over <m> keys over eps N
//                <k> mean over x100 <a>".
// test_cms_concurrent  4 tasks add the same 1000 keys 20 times each (1
//                weight per add) to one sketch at once, without a lock
//                (per-CPU blocks): every estimate is >= the true count 80
//                and N is 80000.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @cms_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @cms_free(!llvm.ptr)
  llvm.func @cms_hash(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @cms_add(!llvm.ptr, i64, i64) -> i64
  llvm.func @cms_estimate(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @m_head("bench: cms zipf n=100000 eps N=1000 max over \00")
  llvm.mlir.global internal constant @m_keys(" keys over eps N \00")
  llvm.mlir.global internal constant @m_mean(" mean over x100 \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")

  func.func private @cmt_xorshift(%x: i64) -> i64 {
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

  func.func @test_cms_zipf() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c100 = arith.constant 100 : i64
    %c512 = arith.constant 512 : i64
    %keys = arith.constant 10000 : i64
    %n = arith.constant 100000 : i64
    %epsn = arith.constant 1000 : i64
    %ppm = arith.constant 10000 : i64
    %k0 = arith.constant 6148914691236517205 : i64
    %k1 = arith.constant 3074457345618258602 : i64
    %seed = arith.constant 2862933555777941757 : i64
    %s = llvm.call @cms_new(%ppm, %ppm, %k0, %k1) : (i64, i64, i64, i64) -> !llvm.ptr
    %w = layout.load %s, @cms::@width : !llvm.ptr -> i64
    %d = layout.load %s, @cms::@depth : !llvm.ptr -> i64
    %wok = arith.cmpi eq, %w, %c512 : i64
    %dok = arith.cmpi eq, %d, %c5 : i64
    %e0 = llvm.call @t_expect(%c0, %wok, %c1) : (i64, i1, i64) -> i64
    %e1 = llvm.call @t_expect(%e0, %dok, %c2) : (i64, i1, i64) -> i64
    // Cumulative Zipf weights 1 / r^1.1, r = 1..keys.
    %kb = arith.muli %keys, %c8 : i64
    %cdf = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
    %exact = llvm.call @alloc_zeroed(%kb) : (i64) -> !llvm.ptr
    %hs = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
    %kbuf = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %zero = arith.constant 0.0 : f64
    %s11 = arith.constant -1.1 : f64
    %tot = scf.for %r = %c0 to %keys step %c1 iter_args(%acc = %zero) -> (f64) : i64 {
      %r1 = arith.addi %r, %c1 : i64
      %rf = arith.uitofp %r1 : i64 to f64
      %l = math.log2 %rf : f64
      %e = arith.mulf %l, %s11 : f64
      %wgt = math.exp2 %e : f64
      %a = arith.addf %acc, %wgt : f64
      %p = llvm.getelementptr %cdf[%r] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      llvm.store %a, %p : f64, !llvm.ptr
      // The key of rank r: its 8-byte index hashed by the sketch.
      llvm.store %r, %kbuf : i64, !llvm.ptr
      %h = llvm.call @cms_hash(%s, %kbuf, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %hp = llvm.getelementptr %hs[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %h, %hp : i64, !llvm.ptr
      scf.yield %a : f64
    }
    %two53 = arith.constant 1.1102230246251565e-16 : f64
    %x = scf.for %i = %c0 to %n step %c1 iter_args(%y = %seed) -> (i64) : i64 {
      %y1 = func.call @cmt_xorshift(%y) : (i64) -> i64
      %top = arith.shrui %y1, %c11 : i64
      %uf0 = arith.uitofp %top : i64 to f64
      %uf = arith.mulf %uf0, %two53 : f64
      %u = arith.mulf %uf, %tot : f64
      // Smallest rank with cdf >= u.
      %b:2 = scf.while (%lo = %c0, %hi = %keys) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %lo, %hi : i64
        scf.condition(%more) %lo, %hi : i64, i64
      } do {
      ^bb0(%bl: i64, %bh: i64):
        %dd = arith.subi %bh, %bl : i64
        %half = arith.shrui %dd, %c1 : i64
        %mid = arith.addi %bl, %half : i64
        %mp = llvm.getelementptr %cdf[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, f64
        %cv = llvm.load %mp : !llvm.ptr -> f64
        %ge = arith.cmpf oge, %cv, %u : f64
        %mid1 = arith.addi %mid, %c1 : i64
        %nl = arith.select %ge, %bl, %mid1 : i64
        %nh = arith.select %ge, %mid, %bh : i64
        scf.yield %nl, %nh : i64, i64
      }
      %last = arith.subi %keys, %c1 : i64
      %r = arith.minui %b#0, %last : i64
      %hp = llvm.getelementptr %hs[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %h = llvm.load %hp : !llvm.ptr -> i64
      %est = llvm.call @cms_add(%s, %h, %c1) : (!llvm.ptr, i64, i64) -> i64
      %ep = llvm.getelementptr %exact[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ev = llvm.load %ep : !llvm.ptr -> i64
      %ev1 = arith.addi %ev, %c1 : i64
      llvm.store %ev1, %ep : i64, !llvm.ptr
      scf.yield %y1 : i64
    }
    %total = layout.load %s, @cms::@total : !llvm.ptr -> i64
    %tok = arith.cmpi eq, %total, %n : i64
    %e2 = llvm.call @t_expect(%e1, %tok, %c3) : (i64, i1, i64) -> i64
    %res:4 = scf.for %r = %c0 to %keys step %c1 iter_args(%under = %c0, %over = %c0, %mx = %c0, %sum = %c0) -> (i64, i64, i64, i64) : i64 {
      %hp = llvm.getelementptr %hs[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %h = llvm.load %hp : !llvm.ptr -> i64
      %est = llvm.call @cms_estimate(%s, %h) : (!llvm.ptr, i64) -> i64
      %ep = llvm.getelementptr %exact[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ev = llvm.load %ep : !llvm.ptr -> i64
      %low = arith.cmpi ult, %est, %ev : i64
      %lowi = arith.extui %low : i1 to i64
      %under1 = arith.addi %under, %lowi : i64
      %diff = arith.subi %est, %ev : i64
      %far = arith.cmpi sgt, %diff, %epsn : i64
      %fari = arith.extui %far : i1 to i64
      %over1 = arith.addi %over, %fari : i64
      %mx1 = arith.maxsi %mx, %diff : i64
      %sum1 = arith.addi %sum, %diff : i64
      scf.yield %under1, %over1, %mx1, %sum1 : i64, i64, i64, i64
    }
    %never = arith.cmpi eq, %res#0, %c0 : i64
    %e3 = llvm.call @t_expect(%e2, %never, %c4) : (i64, i1, i64) -> i64
    // delta * keys = 100.
    %rare = arith.cmpi ule, %res#1, %c100 : i64
    %e4 = llvm.call @t_expect(%e3, %rare, %c5) : (i64, i1, i64) -> i64
    %s100 = arith.muli %res#3, %c100 : i64
    %mean = arith.divui %s100, %keys : i64
    %l0 = llvm.mlir.addressof @m_head : !llvm.ptr
    llvm.call @puts(%l0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%res#2) : (i64) -> ()
    %l1 = llvm.mlir.addressof @m_keys : !llvm.ptr
    llvm.call @puts(%l1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%res#1) : (i64) -> ()
    %l2 = llvm.mlir.addressof @m_mean : !llvm.ptr
    llvm.call @puts(%l2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mean) : (i64) -> ()
    %l3 = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%l3) : (!llvm.ptr) -> ()
    llvm.call @cms_free(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%cdf) : (!llvm.ptr) -> ()
    llvm.call @free(%exact) : (!llvm.ptr) -> ()
    llvm.call @free(%hs) : (!llvm.ptr) -> ()
    return %e4 : i64
  }

  // Worker: 20 rounds over keys 0..999 (mix64-spread by the caller's
  // hash: key k is k * golden).
  func.func private @cmt_worker(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %c1000 = arith.constant 1000 : i64
    %g = arith.constant -7046029254386353131 : i64
    scf.for %r = %c0 to %c20 step %c1 : i64 {
      scf.for %k = %c0 to %c1000 step %c1 : i64 {
        %key = arith.muli %k, %g : i64
        %e = llvm.call @cms_add(%s, %key, %c1) : (!llvm.ptr, i64, i64) -> i64
      }
    }
    return %c0 : i64
  }

  func.func @test_cms_concurrent() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c80 = arith.constant 80 : i64
    %c1000 = arith.constant 1000 : i64
    %n = arith.constant 80000 : i64
    %ppm = arith.constant 10000 : i64
    %k0 = arith.constant 1 : i64
    %k1 = arith.constant 2 : i64
    %g = arith.constant -7046029254386353131 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = llvm.call @cms_new(%ppm, %ppm, %k0, %k1) : (i64, i64, i64, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %s, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %hs = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      scf.for %t = %c0 to %c4 step %c1 : i64 {
        %h = work.spawn @cmt_worker(%s) io
        %hp = llvm.getelementptr %hs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
      }
      scf.for %t = %c0 to %c4 step %c1 : i64 {
        %hp = llvm.getelementptr %hs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        %v = work.join %h
      }
      %bad = scf.for %k = %c0 to %c1000 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %key = arith.muli %k, %g : i64
        %e = llvm.call @cms_estimate(%s, %key) : (!llvm.ptr, i64) -> i64
        %under = arith.cmpi ult, %e, %c80 : i64
        %u = arith.extui %under : i1 to i64
        %b1 = arith.addi %b, %u : i64
        scf.yield %b1 : i64
      }
      %none = arith.cmpi eq, %bad, %c0 : i64
      %e1 = llvm.call @t_expect(%c0, %none, %c1) : (i64, i1, i64) -> i64
      %total = layout.load %s, @cms::@total : !llvm.ptr -> i64
      %tok = arith.cmpi eq, %total, %n : i64
      %e2 = llvm.call @t_expect(%e1, %tok, %c2) : (i64, i1, i64) -> i64
      llvm.call @cms_free(%s) : (!llvm.ptr) -> ()
      scf.yield %e2 : i64
    } else {
      scf.yield %c3 : i64
    }
    return %r : i64
  }
}
