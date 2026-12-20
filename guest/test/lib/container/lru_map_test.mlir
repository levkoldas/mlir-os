// LRU map tests (container/lru_map.mlir).  Each returns 0 on success or the
// code of the first failed check.
//
// test_lru_map_basic    known answers (cap 3, 16-byte values): bad create
//                       arguments, LRU eviction order after gets and
//                       updates (evicts 2, 1, 4 in turn), keys 0 and -1.
// test_lru_map_expiry   expiry boundary (valid while now < expires),
//                       expired entries are removed on lookup and free
//                       their slot, expires 0 = never, update replaces the
//                       expiry.
// test_lru_map_random   20000 xorshift-driven put/get ops (128 keys, cap
//                       64, 8-byte values, random expiries; half puts,
//                       half gets) against an exact model of the sharded
//                       map (S shards from cpu_count and @LRU_SHARD_MIN,
//                       the key's shard by multiply-shift of mix64, LRU
//                       per shard): hits and value checksum agree; with
//                       S = 1 the model is a host OrderedDict's LRU and
//                       must give its 4367 hits and checksum
//                       0xa48a2e03895ce386.
// test_lru_map_concurrent  4 tasks x 20000 put/get on their own 64 keys
//                       of one cap-256 map: a hit returns a value this
//                       task stored for that key (key and a sequence not
//                       beyond the last put), every put succeeds.
module {
  llvm.func @lru_create(i64, i64) -> !llvm.ptr
  llvm.func @lru_destroy(!llvm.ptr)
  llvm.func @lru_put(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @lru_get(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @mix64(i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.mlir.global external @cpu_count() : i64

  // Keeps the first failure: acc if already set, else code when !ok.
  func.func private @lmt_chk(%acc: i64, %ok: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %fresh = arith.cmpi eq, %acc, %c0 : i64
    %bad = arith.xori %ok, %t : i1
    %set = arith.andi %fresh, %bad : i1
    %r = arith.select %set, %code, %acc : i64
    return %r : i64
  }

  // lru_put of the 16-byte value {a, a + 1}.
  func.func private @lmt_put2(%m: !llvm.ptr, %key: i64, %a: i64, %exp: i64) {
    %c1 = arith.constant 1 : i64
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x !llvm.array<2 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    llvm.store %a, %buf : i64, !llvm.ptr
    %b = arith.addi %a, %c1 : i64
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %b, %p1 : i64, !llvm.ptr
    llvm.call @lru_put(%m, %key, %buf, %exp) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // true when `key` is found at `now` with the value {a, a + 1}.
  func.func private @lmt_has2(%m: !llvm.ptr, %key: i64, %now: i64, %a: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %cm7 = arith.constant -7 : i64
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x !llvm.array<2 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    llvm.store %cm7, %buf : i64, !llvm.ptr
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cm7, %p1 : i64, !llvm.ptr
    %f = llvm.call @lru_get(%m, %key, %buf, %now) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %v0 = llvm.load %buf : !llvm.ptr -> i64
    %v1 = llvm.load %p1 : !llvm.ptr -> i64
    %b = arith.addi %a, %c1 : i64
    %fo = arith.cmpi eq, %f, %c1 : i64
    %o0 = arith.cmpi eq, %v0, %a : i64
    %o1 = arith.cmpi eq, %v1, %b : i64
    %o01 = arith.andi %o0, %o1 : i1
    %ok = arith.andi %fo, %o01 : i1
    return %ok : i1
  }

  // true when lru_get(key, null, now) == want.
  func.func private @lmt_get_is(%m: !llvm.ptr, %key: i64, %now: i64, %want: i64) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %f = llvm.call @lru_get(%m, %key, %null, %now) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %f, %want : i64
    return %ok : i1
  }

  func.func @test_lru_map_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bad0 = llvm.call @lru_create(%c0, %c16) : (i64, i64) -> !llvm.ptr
    %bad1 = llvm.call @lru_create(%c3, %cm1) : (i64, i64) -> !llvm.ptr
    %b0 = llvm.icmp "eq" %bad0, %null : !llvm.ptr
    %b1 = llvm.icmp "eq" %bad1, %null : !llvm.ptr
    %b01 = arith.andi %b0, %b1 : i1
    %e0 = func.call @lmt_chk(%c0, %b01, %c1) : (i64, i1, i64) -> i64
    %m = llvm.call @lru_create(%c3, %c16) : (i64, i64) -> !llvm.ptr
    %mok = llvm.icmp "ne" %m, %null : !llvm.ptr
    %e1 = func.call @lmt_chk(%e0, %mok, %c2) : (i64, i1, i64) -> i64
    %r = scf.if %mok -> (i64) {
      %v10 = arith.constant 10 : i64
      %v20 = arith.constant 20 : i64
      %v30 = arith.constant 30 : i64
      %v33 = arith.constant 33 : i64
      %v40 = arith.constant 40 : i64
      %v50 = arith.constant 50 : i64
      %v60 = arith.constant 60 : i64
      func.call @lmt_put2(%m, %c1, %v10, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @lmt_put2(%m, %c2, %v20, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @lmt_put2(%m, %c3, %v30, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      // Order LRU..MRU after get(1): 2 3 1; put(4) evicts 2.
      %g1 = func.call @lmt_has2(%m, %c1, %c0, %v10) : (!llvm.ptr, i64, i64, i64) -> i1
      %f3 = func.call @lmt_chk(%e1, %g1, %c5) : (i64, i1, i64) -> i64
      func.call @lmt_put2(%m, %c4, %v40, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %a2 = func.call @lmt_get_is(%m, %c2, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %k7 = arith.constant 7 : i64
      %f6 = func.call @lmt_chk(%f3, %a2, %k7) : (i64, i1, i64) -> i64
      // Update 3 (order 1 4 3), insert 0 (evicts 1).
      func.call @lmt_put2(%m, %c3, %v33, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @lmt_put2(%m, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %a1 = func.call @lmt_get_is(%m, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %k10 = arith.constant 10 : i64
      %f8 = func.call @lmt_chk(%f6, %a1, %k10) : (i64, i1, i64) -> i64
      // Insert -1 (evicts 4); get 3 sees the updated value (order 0 -1 3).
      func.call @lmt_put2(%m, %cm1, %cm1, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %a4 = func.call @lmt_get_is(%m, %c4, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %g3 = func.call @lmt_has2(%m, %c3, %c0, %v33) : (!llvm.ptr, i64, i64, i64) -> i1
      %q2 = arith.andi %a4, %g3 : i1
      %k11 = arith.constant 11 : i64
      %f9 = func.call @lmt_chk(%f8, %q2, %k11) : (i64, i1, i64) -> i64
      llvm.call @lru_destroy(%m) : (!llvm.ptr) -> ()
      scf.yield %f9 : i64
    } else {
      scf.yield %e1 : i64
    }
    return %r : i64
  }

  func.func @test_lru_map_expiry() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %t999 = arith.constant 999 : i64
    %t1000 = arith.constant 1000 : i64
    %t1999 = arith.constant 1999 : i64
    %t2000 = arith.constant 2000 : i64
    %tfar = arith.constant 4611686018427387904 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = llvm.call @lru_create(%c3, %c16) : (i64, i64) -> !llvm.ptr
    %mok = llvm.icmp "ne" %m, %null : !llvm.ptr
    %e0 = func.call @lmt_chk(%c0, %mok, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %mok -> (i64) {
      %v100 = arith.constant 100 : i64
      %v200 = arith.constant 200 : i64
      %v300 = arith.constant 300 : i64
      %v400 = arith.constant 400 : i64
      %v500 = arith.constant 500 : i64
      %v501 = arith.constant 501 : i64
      func.call @lmt_put2(%m, %c1, %v100, %t1000) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @lmt_put2(%m, %c2, %v200, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @lmt_put2(%m, %c3, %v300, %t2000) : (!llvm.ptr, i64, i64, i64) -> ()
      // Key 1: valid at 999, expired (and removed) at 1000.
      %g1 = func.call @lmt_has2(%m, %c1, %t999, %v100) : (!llvm.ptr, i64, i64, i64) -> i1
      %f2 = func.call @lmt_chk(%e0, %g1, %c3) : (i64, i1, i64) -> i64
      %x1 = func.call @lmt_get_is(%m, %c1, %t1000, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %f3 = func.call @lmt_chk(%f2, %x1, %c4) : (i64, i1, i64) -> i64
      %y1 = func.call @lmt_get_is(%m, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %f4 = func.call @lmt_chk(%f3, %y1, %c5) : (i64, i1, i64) -> i64
      // Key 2 never expires; key 3 valid at 1999, gone at 2000.
      %g2 = func.call @lmt_has2(%m, %c2, %tfar, %v200) : (!llvm.ptr, i64, i64, i64) -> i1
      %k6 = arith.constant 6 : i64
      %f5 = func.call @lmt_chk(%f4, %g2, %k6) : (i64, i1, i64) -> i64
      %g3 = func.call @lmt_get_is(%m, %c3, %t1999, %c1) : (!llvm.ptr, i64, i64, i64) -> i1
      %x3 = func.call @lmt_get_is(%m, %c3, %t2000, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
      %q2 = arith.andi %g3, %x3 : i1
      %k7 = arith.constant 7 : i64
      %f6 = func.call @lmt_chk(%f5, %q2, %k7) : (i64, i1, i64) -> i64
      // The two freed slots take 4 and 5 without evicting 2.
      func.call @lmt_put2(%m, %c4, %v400, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @lmt_put2(%m, %c5, %v500, %c5) : (!llvm.ptr, i64, i64, i64) -> ()
      %h2 = func.call @lmt_get_is(%m, %c2, %c0, %c1) : (!llvm.ptr, i64, i64, i64) -> i1
      %k8 = arith.constant 8 : i64
      %f7 = func.call @lmt_chk(%f6, %h2, %k8) : (i64, i1, i64) -> i64
      // Updating 5 replaces its expiry (5 -> never).
      func.call @lmt_put2(%m, %c5, %v501, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      %g5 = func.call @lmt_has2(%m, %c5, %tfar, %v501) : (!llvm.ptr, i64, i64, i64) -> i1
      %k9 = arith.constant 9 : i64
      %f8 = func.call @lmt_chk(%f7, %g5, %k9) : (i64, i1, i64) -> i64
      llvm.call @lru_destroy(%m) : (!llvm.ptr) -> ()
      scf.yield %f8 : i64
    } else {
      scf.yield %e0 : i64
    }
    return %r : i64
  }

  func.func private @lmt_xorshift(%x: i64) -> i64 {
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


  // The shard count lru_create picks for cap (lru_map.mlir header).
  func.func private @lmt_shards(%cap: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cpg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cpg : !llvm.ptr -> i64
    %smin = layout.constant @LRU_SHARD_MIN
    %lim = arith.divui %cap, %smin : i64
    %ns = scf.while (%s = %c1) : (i64) -> i64 {
      %s2 = arith.shli %s, %c1 : i64
      %cpu_ok = arith.cmpi ult, %s, %ncpu : i64
      %cap_ok = arith.cmpi ule, %s2, %lim : i64
      %more = arith.andi %cpu_ok, %cap_ok : i1
      scf.condition(%more) %s : i64
    } do {
    ^bb0(%s: i64):
      %s2 = arith.shli %s, %c1 : i64
      scf.yield %s2 : i64
    }
    return %ns : i64
  }

  func.func private @lmt_shard(%key: i64, %ns: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %h = llvm.call @mix64(%key) : (i64) -> i64
    %hi = arith.shrui %h, %c32 : i64
    %x = arith.muli %hi, %ns : i64
    %i = arith.shrui %x, %c32 : i64
    return %i : i64
  }

  // Model record of key k at st + 32 k: present, value, expiry, stamp;
  // shard counts at st + 4096 + 8 s.
  func.func private @lmt_f(%st: !llvm.ptr, %k: i64, %f: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %k4 = arith.muli %k, %c4 : i64
    %i = arith.addi %k4, %f : i64
    %p = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @lmt_cnt(%st: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %c512 = arith.constant 512 : i64
    %i = arith.addi %c512, %s : i64
    %p = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @lmt_drop(%st: !llvm.ptr, %k: i64, %ns: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pp = func.call @lmt_f(%st, %k, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.store %c0, %pp : i64, !llvm.ptr
    %s = func.call @lmt_shard(%k, %ns) : (i64, i64) -> i64
    %cp = func.call @lmt_cnt(%st, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = llvm.load %cp : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    llvm.store %n1, %cp : i64, !llvm.ptr
    return
  }

  // The op sequence of test_lru_map_random on the model: (hits, checksum,
  // deletes: always 0, the sequence has none).
  func.func private @lmt_model(%cap: i64, %ns: i64, %n: i64, %seed: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c31 = arith.constant 31 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %bytes = arith.constant 4608 : i64
    %c8 = arith.constant 8 : i64
    %sb = arith.muli %bytes, %c8 : i64
    %st = llvm.call @alloc_zeroed(%sb) : (i64) -> !llvm.ptr
    %base = arith.divui %cap, %ns : i64
    %extra = arith.remui %cap, %ns : i64
    %max = arith.constant 9223372036854775807 : i64
    %res:4 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed, %hits = %c0, %acc = %c0, %dels = %c0) -> (i64, i64, i64, i64) : i64 {
      %xn = func.call @lmt_xorshift(%x) : (i64) -> i64
      %key = arith.andi %xn, %c127 : i64
      %op0 = arith.shrui %xn, %c7 : i64
      %op = arith.andi %op0, %c3 : i64
      %isput = arith.cmpi ult, %op, %c2 : i64
      %pp = func.call @lmt_f(%st, %key, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %vp = func.call @lmt_f(%st, %key, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %ep = func.call @lmt_f(%st, %key, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %tp = func.call @lmt_f(%st, %key, %c3) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %pres = llvm.load %pp : !llvm.ptr -> i64
      %present = arith.cmpi ne, %pres, %c0 : i64
      %step:3 = scf.if %isput -> (i64, i64, i64) {
        %v = arith.shrui %xn, %c20 : i64
        %nb0 = arith.shrui %xn, %c9 : i64
        %never = arith.andi %nb0, %c1 : i64
        %ttl0 = arith.shrui %xn, %c10 : i64
        %ttl1 = arith.andi %ttl0, %c255 : i64
        %ttl = arith.addi %ttl1, %c1 : i64
        %at = arith.addi %i, %ttl : i64
        %isnever = arith.cmpi ne, %never, %c0 : i64
        %exp = arith.select %isnever, %c0, %at : i64
        scf.if %present {
        } else {
          %s = func.call @lmt_shard(%key, %ns) : (i64, i64) -> i64
          %cp = func.call @lmt_cnt(%st, %s) : (!llvm.ptr, i64) -> !llvm.ptr
          %cnt = llvm.load %cp : !llvm.ptr -> i64
          %more = arith.cmpi ult, %s, %extra : i64
          %add = arith.extui %more : i1 to i64
          %caps = arith.addi %base, %add : i64
          %full = arith.cmpi eq, %cnt, %caps : i64
          scf.if %full {
            // Evict the least recently used key of shard s.
            %lru:2 = scf.for %k = %c0 to %c128 step %c1 iter_args(%bk = %c0, %bt = %max) -> (i64, i64) : i64 {
              %kp = func.call @lmt_f(%st, %k, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
              %kt = func.call @lmt_f(%st, %k, %c3) : (!llvm.ptr, i64, i64) -> !llvm.ptr
              %kpr = llvm.load %kp : !llvm.ptr -> i64
              %kst = llvm.load %kt : !llvm.ptr -> i64
              %ks = func.call @lmt_shard(%k, %ns) : (i64, i64) -> i64
              %in0 = arith.cmpi ne, %kpr, %c0 : i64
              %in1 = arith.cmpi eq, %ks, %s : i64
              %older = arith.cmpi slt, %kst, %bt : i64
              %in = arith.andi %in0, %in1 : i1
              %take = arith.andi %in, %older : i1
              %nk = arith.select %take, %k, %bk : i64
              %nt = arith.select %take, %kst, %bt : i64
              scf.yield %nk, %nt : i64, i64
            }
            func.call @lmt_drop(%st, %lru#0, %ns) : (!llvm.ptr, i64, i64) -> ()
          }
          %cnt2 = llvm.load %cp : !llvm.ptr -> i64
          %cnt3 = arith.addi %cnt2, %c1 : i64
          llvm.store %cnt3, %cp : i64, !llvm.ptr
          llvm.store %c1, %pp : i64, !llvm.ptr
        }
        llvm.store %v, %vp : i64, !llvm.ptr
        llvm.store %exp, %ep : i64, !llvm.ptr
        llvm.store %i, %tp : i64, !llvm.ptr
        scf.yield %hits, %acc, %dels : i64, i64, i64
      } else {
        %e = llvm.load %ep : !llvm.ptr -> i64
        %timed = arith.cmpi ne, %e, %c0 : i64
        %late = arith.cmpi uge, %i, %e : i64
        %expired0 = arith.andi %timed, %late : i1
        %expired = arith.andi %expired0, %present : i1
        scf.if %expired {
          func.call @lmt_drop(%st, %key, %ns) : (!llvm.ptr, i64, i64) -> ()
        }
        %t = arith.constant true
        %live = arith.xori %expired, %t : i1
        %hit = arith.andi %present, %live : i1
        %r:2 = scf.if %hit -> (i64, i64) {
          llvm.store %i, %tp : i64, !llvm.ptr
          %v = llvm.load %vp : !llvm.ptr -> i64
          %am = arith.muli %acc, %c31 : i64
          %aa = arith.addi %am, %v : i64
          %h1 = arith.addi %hits, %c1 : i64
          scf.yield %h1, %aa : i64, i64
        } else {
          scf.yield %hits, %acc : i64, i64
        }
        scf.yield %r#0, %r#1, %dels : i64, i64, i64
      }
      scf.yield %xn, %step#0, %step#1, %step#2 : i64, i64, i64, i64
    }
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    return %res#1, %res#2, %res#3 : i64, i64, i64
  }

  func.func @test_lru_map_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c31 = arith.constant 31 : i64
    %c64 = arith.constant 64 : i64
    %c127 = arith.constant 127 : i64
    %c255 = arith.constant 255 : i64
    %n = arith.constant 20000 : i64
    %seed = arith.constant -7046029254386353131 : i64
    %one = arith.constant 1 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %one x i64 {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %m = llvm.call @lru_create(%c64, %c8) : (i64, i64) -> !llvm.ptr
    %mok = llvm.icmp "ne" %m, %null : !llvm.ptr
    %r = scf.if %mok -> (i64) {
      %res:5 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed, %hits = %c0, %acc = %c0, %dels = %c0, %err = %c0) -> (i64, i64, i64, i64, i64) : i64 {
        %xn = func.call @lmt_xorshift(%x) : (i64) -> i64
        %key = arith.andi %xn, %c127 : i64
        %op0 = arith.shrui %xn, %c7 : i64
        %op = arith.andi %op0, %c3 : i64
        %isput = arith.cmpi ult, %op, %c2 : i64
        %step:4 = scf.if %isput -> (i64, i64, i64, i64) {
          %v = arith.shrui %xn, %c20 : i64
          %nb0 = arith.shrui %xn, %c9 : i64
          %never = arith.andi %nb0, %c1 : i64
          %ttl0 = arith.shrui %xn, %c10 : i64
          %ttl1 = arith.andi %ttl0, %c255 : i64
          %ttl = arith.addi %ttl1, %c1 : i64
          %at = arith.addi %i, %ttl : i64
          %isnever = arith.cmpi ne, %never, %c0 : i64
          %exp = arith.select %isnever, %c0, %at : i64
          llvm.store %v, %buf : i64, !llvm.ptr
          llvm.call @lru_put(%m, %key, %buf, %exp) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
          scf.yield %hits, %acc, %dels, %err : i64, i64, i64, i64
        } else {
          %f = llvm.call @lru_get(%m, %key, %buf, %i) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %hit = arith.cmpi eq, %f, %c1 : i64
          %gv = llvm.load %buf : !llvm.ptr -> i64
          %am = arith.muli %acc, %c31 : i64
          %aa = arith.addi %am, %gv : i64
          %nacc = arith.select %hit, %aa, %acc : i64
          %h1 = arith.addi %hits, %c1 : i64
          %nhits = arith.select %hit, %h1, %hits : i64
          scf.yield %nhits, %nacc, %dels, %err : i64, i64, i64, i64
        }
        scf.yield %xn, %step#0, %step#1, %step#2, %step#3 : i64, i64, i64, i64, i64
      }
      %ns = func.call @lmt_shards(%c64) : (i64) -> i64
      %w:3 = func.call @lmt_model(%c64, %ns, %n, %seed) : (i64, i64, i64, i64) -> (i64, i64, i64)
      %okh = arith.cmpi eq, %res#1, %w#0 : i64
      %oka = arith.cmpi eq, %res#2, %w#1 : i64
      %okd = arith.cmpi eq, %res#3, %w#2 : i64
      %e1 = func.call @lmt_chk(%res#4, %okh, %c2) : (i64, i1, i64) -> i64
      %e2 = func.call @lmt_chk(%e1, %oka, %c3) : (i64, i1, i64) -> i64
      %e3 = func.call @lmt_chk(%e2, %okd, %c4) : (i64, i1, i64) -> i64
      // One shard: the host OrderedDict's known answers.
      %whits = arith.constant 4367 : i64
      %wacc = arith.constant -6590404511978953850 : i64
      %wdels = arith.constant 0 : i64
      %one_shard = arith.cmpi eq, %ns, %c1 : i64
      %kh = arith.cmpi eq, %w#0, %whits : i64
      %ka = arith.cmpi eq, %w#1, %wacc : i64
      %kd = arith.cmpi eq, %w#2, %wdels : i64
      %k01 = arith.andi %kh, %ka : i1
      %k012 = arith.andi %k01, %kd : i1
      %t = arith.constant true
      %multi = arith.xori %one_shard, %t : i1
      %kok = arith.ori %multi, %k012 : i1
      %e4 = func.call @lmt_chk(%e3, %kok, %c5) : (i64, i1, i64) -> i64
      llvm.call @lru_destroy(%m) : (!llvm.ptr) -> ()
      scf.yield %e4 : i64
    } else {
      scf.yield %c6 : i64
    }
    return %r : i64
  }
  // One worker of test_lru_map_concurrent: arg = {map, task index}.
  func.func private @lmt_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %mask = arith.constant 4294967295 : i64
    %n = arith.constant 20000 : i64
    %one = arith.constant 1 : i32
    %m = llvm.load %arg : !llvm.ptr -> !llvm.ptr
    %tp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t = llvm.load %tp : !llvm.ptr -> i64
    %kbase = arith.muli %t, %c64 : i64
    %buf = llvm.alloca %one x i64 {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %seed0 = arith.constant 88172645463325252 : i64
    %seed = arith.addi %seed0, %t : i64
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed, %err = %c0) -> (i64, i64) : i64 {
      %xn = func.call @lmt_xorshift(%x) : (i64) -> i64
      %k0 = arith.andi %xn, %c63 : i64
      %key = arith.addi %kbase, %k0 : i64
      %op0 = arith.shrui %xn, %c6 : i64
      %op = arith.andi %op0, %c1 : i64
      %isput = arith.cmpi eq, %op, %c0 : i64
      %e = scf.if %isput -> (i64) {
        %hi = arith.shli %key, %c32 : i64
        %v = arith.ori %hi, %i : i64
        llvm.store %v, %buf : i64, !llvm.ptr
        llvm.call @lru_put(%m, %key, %buf, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %err : i64
      } else {
        %f = llvm.call @lru_get(%m, %key, %buf, %i) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %hit = arith.cmpi eq, %f, %c1 : i64
        %v = llvm.load %buf : !llvm.ptr -> i64
        %vk = arith.shrui %v, %c32 : i64
        %vs = arith.andi %v, %mask : i64
        %kok = arith.cmpi eq, %vk, %key : i64
        %sok = arith.cmpi ult, %vs, %i : i64
        %good = arith.andi %kok, %sok : i1
        %t1 = arith.constant true
        %nh = arith.xori %hit, %t1 : i1
        %ok = arith.ori %nh, %good : i1
        %r = func.call @lmt_chk(%err, %ok, %c3) : (i64, i1, i64) -> i64
        scf.yield %r : i64
      }
      scf.yield %xn, %e : i64, i64
    }
    return %res#1 : i64
  }

  func.func @test_lru_map_concurrent() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = llvm.call @lru_create(%c256, %c8) : (i64, i64) -> !llvm.ptr
    %mok = llvm.icmp "ne" %m, %null : !llvm.ptr
    %r = scf.if %mok -> (i64) {
      %args = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
      %hs = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      scf.for %t = %c0 to %c4 step %c1 : i64 {
        %t2 = arith.muli %t, %c16 : i64
        %a = llvm.getelementptr %args[%t2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %m, %a : !llvm.ptr, !llvm.ptr
        %a1 = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %t, %a1 : i64, !llvm.ptr
        %h = work.spawn @lmt_worker(%a) io
        %hp = llvm.getelementptr %hs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
      }
      %e = scf.for %t = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %hp = llvm.getelementptr %hs[%t] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        %v = work.join %h
        %z = arith.cmpi eq, %acc, %c0 : i64
        %n = arith.select %z, %v, %acc : i64
        scf.yield %n : i64
      }
      llvm.call @lru_destroy(%m) : (!llvm.ptr) -> ()
      scf.yield %e : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }
}
