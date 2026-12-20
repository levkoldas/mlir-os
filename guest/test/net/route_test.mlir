// Route table (net/route.mlir, Poptrie) against a brute-force oracle
// (verify case base: no device, so the table starts empty).
//
// test_route_poptrie: 2000 random IPv4 routes (10 % of prefix lengths
// 1-12, the rest 13-32) and 1000 random IPv6 routes (10 % 1-12, a quarter
// 65-128, the rest 13-64), each with a unique gateway (10.0.0.0 + id,
// fe80::id), keys from splitmix64 (mix64 of a counter).  3000 lookups
// (three quarters inside a random route's prefix, the rest uniform) must
// return the gateway of the longest matching route the oracle finds by
// scanning every route of the family (or -ENETUNREACH).  Then every
// second route is deleted and the lookups are checked again, the lookup
// cost is measured (route_lookup alone over precomputed destinations, the
// fastest of 5 passes; printed, at most 5 us per lookup; the old
// sorted-vector scan held at most 32 routes) and all routes are deleted,
// leaving no route, node, leaf or sub-trie.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @mix64(i64) -> i64
  llvm.func @route_add(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @route_del(!llvm.ptr, i64) -> i64
  llvm.func @route_lookup(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @route_stat(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @be64_ld(!llvm.ptr) -> i64
  llvm.func @be64_st(!llvm.ptr, i64)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_cost("route: poptrie lookup ns \00")

  // Oracle record: RT_W i64 words: family, key hi, key lo, family prefix
  // length, gateway id, valid.
  func.func private @rec(%recs: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %w = arith.constant 6 : i64
    %o = arith.muli %i, %w : i64
    %p = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func private @ld(%r: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %r[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @st(%r: !llvm.ptr, %k: i64, %v: i64) {
    %p = llvm.getelementptr %r[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  // splitmix64 value number k.
  func.func private @rnd(%k: i64) -> i64 {
    %g = arith.constant -7046029254386353131 : i64
    %seed = arith.constant 1234567 : i64
    %x = arith.muli %k, %g : i64
    %y = arith.addi %x, %seed : i64
    %r = func.call @mix64(%y) : (i64) -> i64
    return %r : i64
  }

  // Top p bits of a 64-bit half (p clamped to 0..64).
  func.func private @mask(%p: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %all = arith.constant -1 : i64
    %b = arith.minsi %p, %c64 : i64
    %b0 = arith.maxsi %b, %c0 : i64
    %none = arith.cmpi eq, %b0, %c0 : i64
    %full = arith.cmpi eq, %b0, %c64 : i64
    %sh0 = arith.subi %c64, %b0 : i64
    %sh = arith.select %none, %c0, %sh0 : i64
    %m = arith.shli %all, %sh : i64
    %m1 = arith.select %full, %all, %m : i64
    %r = arith.select %none, %c0, %m1 : i64
    return %r : i64
  }

  // True when key (hi, lo) lies in prefix (phi, plo)/p.
  func.func private @match(%hi: i64, %lo: i64, %phi: i64, %plo: i64, %p: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %mh = func.call @mask(%p) : (i64) -> i64
    %p2 = arith.subi %p, %c64 : i64
    %ml = func.call @mask(%p2) : (i64) -> i64
    %xh = arith.xori %hi, %phi : i64
    %xl = arith.xori %lo, %plo : i64
    %dh = arith.andi %xh, %mh : i64
    %dl = arith.andi %xl, %ml : i64
    %d = arith.ori %dh, %dl : i64
    %r = arith.cmpi eq, %d, %c0 : i64
    return %r : i1
  }

  // a16 := the address of key (hi, lo) in family fam.
  func.func private @addr(%a: !llvm.ptr, %fam: i64, %hi: i64, %lo: i64) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %v4 = arith.cmpi eq, %fam, %c0 : i64
    scf.if %v4 {
      %v = arith.shrui %hi, %c32 : i64
      llvm.call @ipa_set4(%a, %v) : (!llvm.ptr, i64) -> ()
    } else {
      llvm.call @be64_st(%a, %hi) : (!llvm.ptr, i64) -> ()
      %a8 = llvm.getelementptr %a[8] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be64_st(%a8, %lo) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // a16 := the gateway with id `id` of family fam.
  func.func private @gw(%a: !llvm.ptr, %fam: i64, %id: i64) {
    %c0 = arith.constant 0 : i64
    %net10 = arith.constant 167772160 : i64
    %fe80 = arith.constant -108086391056891904 : i64
    %v4 = arith.cmpi eq, %fam, %c0 : i64
    scf.if %v4 {
      %v = arith.addi %net10, %id : i64
      llvm.call @ipa_set4(%a, %v) : (!llvm.ptr, i64) -> ()
    } else {
      llvm.call @be64_st(%a, %fe80) : (!llvm.ptr, i64) -> ()
      %a8 = llvm.getelementptr %a[8] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be64_st(%a8, %id) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Gateway id in next-hop address nh of family fam.
  func.func private @gw_id(%nh: !llvm.ptr, %fam: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %net10 = arith.constant 167772160 : i64
    %v4 = arith.cmpi eq, %fam, %c0 : i64
    %r = scf.if %v4 -> (i64) {
      %v = llvm.call @ipa_get4(%nh) : (!llvm.ptr) -> i64
      %id = arith.subi %v, %net10 : i64
      scf.yield %id : i64
    } else {
      %a8 = llvm.getelementptr %nh[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %id = llvm.call @be64_ld(%a8) : (!llvm.ptr) -> i64
      scf.yield %id : i64
    }
    return %r : i64
  }

  // route_add / route_del prefix length of a family prefix length.
  func.func private @plen(%fam: i64, %p: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c96 = arith.constant 96 : i64
    %v4 = arith.cmpi eq, %fam, %c0 : i64
    %p4 = arith.addi %p, %c96 : i64
    %r = arith.select %v4, %p4, %p : i64
    return %r : i64
  }

  // Creates route i (records 0-1999 IPv4, 2000-2999 IPv6); 0 or the
  // route_add error.
  func.func private @add_route(%recs: !llvm.ptr, %i: i64, %a: !llvm.ptr, %g: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c20 = arith.constant 20 : i64
    %c52 = arith.constant 52 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %n4 = arith.constant 2000 : i64
    %top32 = arith.constant -4294967296 : i64
    %v6 = arith.cmpi sge, %i, %n4 : i64
    %fam = arith.extui %v6 : i1 to i64
    %k = arith.muli %i, %c4 : i64
    %r1 = func.call @rnd(%k) : (i64) -> i64
    %k1 = arith.addi %k, %c1 : i64
    %r2 = func.call @rnd(%k1) : (i64) -> i64
    %k2 = arith.addi %k, %c2 : i64
    %r3 = func.call @rnd(%k2) : (i64) -> i64
    %x = arith.shrui %r3, %c4 : i64
    %sel = arith.remui %x, %c10 : i64
    %y = arith.shrui %x, %c10 : i64
    %short = arith.cmpi eq, %sel, %c0 : i64
    %ps0 = arith.remui %y, %c12 : i64
    %ps = arith.addi %ps0, %c1 : i64
    %p4l0 = arith.remui %y, %c20 : i64
    %p4l = arith.addi %p4l0, %c13 : i64
    %q = arith.remui %sel, %c4 : i64
    %deep = arith.cmpi eq, %q, %c1 : i64
    %pd0 = arith.remui %y, %c64 : i64
    %pd = arith.addi %pd0, %c65 : i64
    %c52b = arith.remui %y, %c52 : i64
    %pm = arith.addi %c52b, %c13 : i64
    %p6l = arith.select %deep, %pd, %pm : i64
    %pl = arith.select %v6, %p6l, %p4l : i64
    %p = arith.select %short, %ps, %pl : i64
    %h4 = arith.andi %r1, %top32 : i64
    %h0 = arith.select %v6, %r1, %h4 : i64
    %l0 = arith.select %v6, %r2, %c0 : i64
    %mh = func.call @mask(%p) : (i64) -> i64
    %p64 = arith.subi %p, %c64 : i64
    %ml = func.call @mask(%p64) : (i64) -> i64
    %hi = arith.andi %h0, %mh : i64
    %lo = arith.andi %l0, %ml : i64
    // A replaced route (same prefix) leaves the oracle.
    scf.for %j = %c0 to %i step %c1 : i64 {
      %rj = func.call @rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %f = func.call @ld(%rj, %c0) : (!llvm.ptr, i64) -> i64
      %hj = func.call @ld(%rj, %c1) : (!llvm.ptr, i64) -> i64
      %lj = func.call @ld(%rj, %c2) : (!llvm.ptr, i64) -> i64
      %pj = func.call @ld(%rj, %c3) : (!llvm.ptr, i64) -> i64
      %e0 = arith.cmpi eq, %f, %fam : i64
      %e1 = arith.cmpi eq, %hj, %hi : i64
      %e2 = arith.cmpi eq, %lj, %lo : i64
      %e3 = arith.cmpi eq, %pj, %p : i64
      %a1 = arith.andi %e0, %e1 : i1
      %a2 = arith.andi %e2, %e3 : i1
      %same = arith.andi %a1, %a2 : i1
      scf.if %same {
        func.call @st(%rj, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %ri = func.call @rec(%recs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %id = arith.addi %i, %c1 : i64
    func.call @st(%ri, %c0, %fam) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%ri, %c1, %hi) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%ri, %c2, %lo) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%ri, %c3, %p) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%ri, %c4, %id) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%ri, %c5, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @addr(%a, %fam, %hi, %lo) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @gw(%g, %fam, %id) : (!llvm.ptr, i64, i64) -> ()
    %rp = func.call @plen(%fam, %p) : (i64, i64) -> i64
    %r = llvm.call @route_add(%a, %rp, %g, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Destination key of lookup k (0-1999 IPv4, 2000-2999 IPv6): inside a
  // random route's prefix (three in four) or uniform.
  func.func private @dst_key(%recs: !llvm.ptr, %k: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %all = arith.constant -1 : i64
    %n4 = arith.constant 2000 : i64
    %n6 = arith.constant 1000 : i64
    %l4 = arith.constant 2000 : i64
    %base = arith.constant 1000000 : i64
    %top32 = arith.constant -4294967296 : i64
    %v6 = arith.cmpi sge, %k, %l4 : i64
    %fam = arith.extui %v6 : i1 to i64
    %kk0 = arith.muli %k, %c4 : i64
    %kk = arith.addi %kk0, %base : i64
    %r = func.call @rnd(%kk) : (i64) -> i64
    %kk1 = arith.addi %kk, %c1 : i64
    %n1 = func.call @rnd(%kk1) : (i64) -> i64
    %kk2 = arith.addi %kk, %c2 : i64
    %n2 = func.call @rnd(%kk2) : (i64) -> i64
    %h4 = arith.andi %n1, %top32 : i64
    %uh = arith.select %v6, %n1, %h4 : i64
    %ul = arith.select %v6, %n2, %c0 : i64
    %m4 = arith.remui %r, %c4 : i64
    %inside = arith.cmpi ne, %m4, %c0 : i64
    %res:2 = scf.if %inside -> (i64, i64) {
      %cnt = arith.select %v6, %n6, %n4 : i64
      %off = arith.select %v6, %n4, %c0 : i64
      %rs = arith.shrui %r, %c8 : i64
      %j0 = arith.remui %rs, %cnt : i64
      %j = arith.addi %j0, %off : i64
      %rj = func.call @rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %hj = func.call @ld(%rj, %c1) : (!llvm.ptr, i64) -> i64
      %lj = func.call @ld(%rj, %c2) : (!llvm.ptr, i64) -> i64
      %pj = func.call @ld(%rj, %c3) : (!llvm.ptr, i64) -> i64
      %mh = func.call @mask(%pj) : (i64) -> i64
      %p64 = arith.subi %pj, %c64 : i64
      %ml = func.call @mask(%p64) : (i64) -> i64
      %nmh = arith.xori %mh, %all : i64
      %nml = arith.xori %ml, %all : i64
      %rh = arith.andi %uh, %nmh : i64
      %rl = arith.andi %ul, %nml : i64
      %h = arith.ori %hj, %rh : i64
      %l = arith.ori %lj, %rl : i64
      scf.yield %h, %l : i64, i64
    } else {
      scf.yield %uh, %ul : i64, i64
    }
    return %fam, %res#0, %res#1 : i64, i64, i64
  }

  // Oracle: gateway id of the longest valid route of family fam over key
  // (hi, lo), 0 when none.
  func.func private @oracle(%recs: !llvm.ptr, %n: i64, %fam: i64, %hi: i64, %lo: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %best:2 = scf.for %j = %c0 to %n step %c1 iter_args(%bid = %c0, %bp = %m1) -> (i64, i64) : i64 {
      %rj = func.call @rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %f = func.call @ld(%rj, %c0) : (!llvm.ptr, i64) -> i64
      %v = func.call @ld(%rj, %c5) : (!llvm.ptr, i64) -> i64
      %same = arith.cmpi eq, %f, %fam : i64
      %valid = arith.cmpi ne, %v, %c0 : i64
      %cand = arith.andi %same, %valid : i1
      %r:2 = scf.if %cand -> (i64, i64) {
        %hj = func.call @ld(%rj, %c1) : (!llvm.ptr, i64) -> i64
        %lj = func.call @ld(%rj, %c2) : (!llvm.ptr, i64) -> i64
        %pj = func.call @ld(%rj, %c3) : (!llvm.ptr, i64) -> i64
        %idj = func.call @ld(%rj, %c4) : (!llvm.ptr, i64) -> i64
        %m = func.call @match(%hi, %lo, %hj, %lj, %pj) : (i64, i64, i64, i64, i64) -> i1
        %longer = arith.cmpi sgt, %pj, %bp : i64
        %take = arith.andi %m, %longer : i1
        %ni = arith.select %take, %idj, %bid : i64
        %np = arith.select %take, %pj, %bp : i64
        scf.yield %ni, %np : i64, i64
      } else {
        scf.yield %bid, %bp : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    return %best#0 : i64
  }

  // Checks lookups 0-2999 against the oracle; acc or 1000 + the first
  // failing lookup.
  func.func private @check_all(%recs: !llvm.ptr, %n: i64, %a: !llvm.ptr, %nh: !llvm.ptr, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 3000 : i64
    %k1000 = arith.constant 1000 : i64
    %enet = arith.constant -101 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = scf.for %k = %c0 to %nl step %c1 iter_args(%e = %acc) -> (i64) : i64 {
      %d:3 = func.call @dst_key(%recs, %k) : (!llvm.ptr, i64) -> (i64, i64, i64)
      %want = func.call @oracle(%recs, %n, %d#0, %d#1, %d#2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      func.call @addr(%a, %d#0, %d#1, %d#2) : (!llvm.ptr, i64, i64, i64) -> ()
      %got = llvm.call @route_lookup(%a, %nh, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %none = arith.cmpi eq, %want, %c0 : i64
      %ok = scf.if %none -> (i1) {
        %u = arith.cmpi eq, %got, %enet : i64
        scf.yield %u : i1
      } else {
        %found = arith.cmpi eq, %got, %c0 : i64
        %id = func.call @gw_id(%nh, %d#0) : (!llvm.ptr, i64) -> i64
        %same = arith.cmpi eq, %id, %want : i64
        %b = arith.andi %found, %same : i1
        scf.yield %b : i1
      }
      %code = arith.addi %k, %k1000 : i64
      %en = func.call @t_expect(%e, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %en : i64
    }
    return %r : i64
  }

  func.func @test_route_poptrie() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %n = arith.constant 3000 : i64
    %nl = arith.constant 3000 : i64
    %rsz = arith.constant 144000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %recs = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %bufs = llvm.alloca %c3 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %a = llvm.getelementptr %bufs[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %g = llvm.getelementptr %bufs[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %nh = llvm.getelementptr %bufs[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %s0 = llvm.call @route_stat(%c0) : (i64) -> i64
    %e0 = func.call @t_expect_eq(%c0, %s0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e1 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %e0) -> (i64) : i64 {
      %x = func.call @add_route(%recs, %i, %a, %g) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %en = func.call @t_expect_eq(%e, %x, %c0, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %en : i64
    }
    // The table holds exactly the oracle's valid routes.
    %valid = scf.for %j = %c0 to %n step %c1 iter_args(%v = %c0) -> (i64) : i64 {
      %rj = func.call @rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok = func.call @ld(%rj, %c5) : (!llvm.ptr, i64) -> i64
      %v1 = arith.addi %v, %ok : i64
      scf.yield %v1 : i64
    }
    %s1 = llvm.call @route_stat(%c0) : (i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %s1, %valid, %c3) : (i64, i64, i64, i64) -> i64
    %c4 = arith.constant 4 : i64
    %subs = llvm.call @route_stat(%c3) : (i64) -> i64
    %hassub = arith.cmpi sgt, %subs, %c0 : i64
    %e3 = func.call @t_expect(%e2, %hassub, %c4) : (i64, i1, i64) -> i64
    %e4 = func.call @check_all(%recs, %n, %a, %nh, %e3) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    // Delete every second valid route.
    %e5 = scf.for %j = %c0 to %n step %c2 iter_args(%e = %e4) -> (i64) : i64 {
      %rj = func.call @rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok = func.call @ld(%rj, %c5) : (!llvm.ptr, i64) -> i64
      %isv = arith.cmpi ne, %ok, %c0 : i64
      %en = scf.if %isv -> (i64) {
        %f = func.call @ld(%rj, %c0) : (!llvm.ptr, i64) -> i64
        %hj = func.call @ld(%rj, %c1) : (!llvm.ptr, i64) -> i64
        %lj = func.call @ld(%rj, %c2) : (!llvm.ptr, i64) -> i64
        %pj = func.call @ld(%rj, %c3) : (!llvm.ptr, i64) -> i64
        func.call @addr(%a, %f, %hj, %lj) : (!llvm.ptr, i64, i64, i64) -> ()
        %rp = func.call @plen(%f, %pj) : (i64, i64) -> i64
        %d = llvm.call @route_del(%a, %rp) : (!llvm.ptr, i64) -> i64
        func.call @st(%rj, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()
        %c6 = arith.constant 6 : i64
        %x = func.call @t_expect_eq(%e, %d, %c0, %c6) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %en : i64
    }
    %e6 = func.call @check_all(%recs, %n, %a, %nh, %e5) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    // Lookup cost: route_lookup alone over precomputed destinations, the
    // fastest of 5 passes (a loaded host deschedules the vCPU at times).
    %asz = arith.constant 48000 : i64
    %addrs = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
    scf.for %k = %c0 to %nl step %c1 : i64 {
      %d:3 = func.call @dst_key(%recs, %k) : (!llvm.ptr, i64) -> (i64, i64, i64)
      %c16 = arith.constant 16 : i64
      %o = arith.muli %k, %c16 : i64
      %ap = llvm.getelementptr %addrs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @addr(%ap, %d#0, %d#1, %d#2) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %big = arith.constant 9223372036854775807 : i64
    %best = scf.for %rep = %c0 to %c5 step %c1 iter_args(%bt = %big) -> (i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      scf.for %k = %c0 to %nl step %c1 : i64 {
        %c16 = arith.constant 16 : i64
        %o = arith.muli %k, %c16 : i64
        %ap = llvm.getelementptr %addrs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %got = llvm.call @route_lookup(%ap, %nh, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %m = arith.minsi %bt, %dt : i64
      scf.yield %m : i64
    }
    llvm.call @free(%addrs) : (!llvm.ptr) -> ()
    %per = arith.divui %best, %nl : i64
    %mc = llvm.mlir.addressof @m_cost : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%per) : (i64) -> ()
    %nlc = arith.constant 10 : i8
    llvm.call @putc(%nlc) : (i8) -> ()
    %lim = arith.constant 5000 : i64
    %cheap = arith.cmpi slt, %per, %lim : i64
    %c7 = arith.constant 7 : i64
    %e7 = func.call @t_expect(%e6, %cheap, %c7) : (i64, i1, i64) -> i64
    // Delete the rest: nothing remains.
    %e8 = scf.for %j = %c0 to %n step %c1 iter_args(%e = %e7) -> (i64) : i64 {
      %rj = func.call @rec(%recs, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok = func.call @ld(%rj, %c5) : (!llvm.ptr, i64) -> i64
      %isv = arith.cmpi ne, %ok, %c0 : i64
      %en = scf.if %isv -> (i64) {
        %f = func.call @ld(%rj, %c0) : (!llvm.ptr, i64) -> i64
        %hj = func.call @ld(%rj, %c1) : (!llvm.ptr, i64) -> i64
        %lj = func.call @ld(%rj, %c2) : (!llvm.ptr, i64) -> i64
        %pj = func.call @ld(%rj, %c3) : (!llvm.ptr, i64) -> i64
        func.call @addr(%a, %f, %hj, %lj) : (!llvm.ptr, i64, i64, i64) -> ()
        %rp = func.call @plen(%f, %pj) : (i64, i64) -> i64
        %d = llvm.call @route_del(%a, %rp) : (!llvm.ptr, i64) -> i64
        func.call @st(%rj, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()
        %c8 = arith.constant 8 : i64
        %x = func.call @t_expect_eq(%e, %d, %c0, %c8) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %en : i64
    }
    %z0 = llvm.call @route_stat(%c0) : (i64) -> i64
    %z1 = llvm.call @route_stat(%c1) : (i64) -> i64
    %z2 = llvm.call @route_stat(%c2) : (i64) -> i64
    %z3 = llvm.call @route_stat(%c3) : (i64) -> i64
    %za = arith.ori %z0, %z1 : i64
    %zb = arith.ori %z2, %z3 : i64
    %z = arith.ori %za, %zb : i64
    %c9 = arith.constant 9 : i64
    %e9 = func.call @t_expect_eq(%e8, %z, %c0, %c9) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    return %e9 : i64
  }
}
