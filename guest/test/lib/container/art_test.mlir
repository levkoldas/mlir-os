// Adaptive Radix Tree tests (lib/container/art.mlir).
//
// test_art_random: 2048 keys in four families (base-4 digit strings, many
//   of them prefixes of others; "d/" + one or two bytes, which fans a node
//   out to 256 children each with a terminal leaf; two families sharing an
//   18-byte compressed path that differ in its 18th byte) are inserted in
//   a permuted order, then 20000 random inserts and deletes run against a
//   presence array, then every key is deleted.  Return values follow the
//   reference; at checkpoints every key's lookup matches it and a full
//   scan visits exactly the present keys, each once, in strictly
//   increasing byte order.  Key lengths 0 and 256 are refused.
// test_art_nodes: "k" and "k" + b for every byte b, inserted in byte
//   order and deleted again in reverse, so the node under "k" grows
//   through Node4, Node16, Node48 and Node256 and shrinks back to a leaf;
//   after every step every key's lookup and the ordered scan count are
//   exact.
// test_art_scan: ten keys; scans from lower bounds (empty, inside the
//   keys, between keys, inside and beyond an 18-byte compressed path)
//   with and without a prefix restriction visit exactly the expected
//   contiguous run of the sorted keys; a callback that stops ends the
//   scan.
module {
  llvm.func @art_new() -> !llvm.ptr
  llvm.func @art_free(!llvm.ptr)
  llvm.func @art_put(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @art_get(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @art_del(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @art_scan(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @s_long("longprefix-longpfx")
  llvm.mlir.global internal constant @s_longy("longprefix-longpfY")
  llvm.mlir.global internal constant @sc_keys("a\00ab\00abc\00abd\00abda\00b\00ba\00longprefix-longpfY\00longprefix-longpfx0\00longprefix-longpfx1\00")
  llvm.mlir.global internal constant @sc_lo("\00ab\00ab\00abb\00abd\00abz\00longprefix-longpfx0zz\00longprefix-long\00longprefix-longpfz\00c\00\00aa\00")
  // Per scan case: prefix length, callback limit, first expected value,
  // expected count.
  llvm.mlir.global internal constant @sc_case(dense<[0, 99, 0, 10, 0, 99, 1, 9, 2, 99, 1, 4, 0, 99, 2, 8, 3, 99, 3, 2, 0, 99, 5, 5, 0, 99, 9, 1, 15, 99, 7, 3, 0, 99, 0, 0, 0, 99, 7, 3, 0, 2, 0, 2, 1, 99, 1, 4]> : tensor<48xi64>) {addr_space = 0 : i32} : !llvm.array<48 x i64>

  // ---- helpers ---------------------------------------------------------------
  func.func private @byte(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %b : i8 to i64
    return %r : i64
  }
  func.func private @setbyte(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }
  func.func private @word(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @setword(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  // memcmp order: < 0, 0, > 0.
  func.func private @kcmp(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %m = arith.minui %al, %bl : i64
    %c = llvm.call @memcmp(%a, %b, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %c64 = arith.extsi %c : i32 to i64
    %lt = arith.cmpi ult, %al, %bl : i64
    %gt = arith.cmpi ugt, %al, %bl : i64
    %l0 = arith.select %gt, %c1, %c0 : i64
    %l = arith.select %lt, %cm1, %l0 : i64
    %same = arith.cmpi eq, %c64, %c0 : i64
    %r = arith.select %same, %l, %c64 : i64
    return %r : i64
  }
  // Base-4 digits '0'..'3' of j (most significant first) at buf[off]; the
  // new length.
  func.func private @digits(%buf: !llvm.ptr, %off: i64, %j: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c48 = arith.constant 48 : i64
    %c4 = arith.constant 4 : i64
    %n = scf.while (%k = %c1, %v = %j) : (i64, i64) -> i64 {
      %more = arith.cmpi uge, %v, %c4 : i64
      scf.condition(%more) %k : i64
    } do {
    ^bb0(%k1: i64):
      %k2 = arith.addi %k1, %c1 : i64
      %sh = arith.muli %k1, %c2 : i64
      %v2 = arith.shrui %j, %sh : i64
      scf.yield %k2, %v2 : i64, i64
    }
    %c0 = arith.constant 0 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %pos = arith.subi %n, %i : i64
      %pos1 = arith.subi %pos, %c1 : i64
      %sh = arith.muli %i, %c2 : i64
      %v = arith.shrui %j, %sh : i64
      %d = arith.andi %v, %c3 : i64
      %ch = arith.addi %d, %c48 : i64
      %at = arith.addi %off, %pos1 : i64
      func.call @setbyte(%buf, %at, %ch) : (!llvm.ptr, i64, i64) -> ()
    }
    %r = arith.addi %off, %n : i64
    return %r : i64
  }
  // Key of index i into buf; its length.
  func.func private @gen(%i: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c18 = arith.constant 18 : i64
    %c47 = arith.constant 47 : i64
    %c100 = arith.constant 100 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %f = arith.andi %i, %c3 : i64
    %j = arith.shrui %i, %c2 : i64
    %fi = arith.index_cast %f : i64 to index
    %r = scf.index_switch %fi -> i64
    case 0 {
      %l = func.call @digits(%buf, %c0, %j) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %l : i64
    }
    case 1 {
      func.call @setbyte(%buf, %c0, %c100) : (!llvm.ptr, i64, i64) -> ()
      func.call @setbyte(%buf, %c1, %c47) : (!llvm.ptr, i64, i64) -> ()
      %lo = arith.andi %j, %c255 : i64
      func.call @setbyte(%buf, %c2, %lo) : (!llvm.ptr, i64, i64) -> ()
      %big = arith.cmpi uge, %j, %c256 : i64
      %hi0 = arith.shrui %j, %c8 : i64
      %hi = arith.addi %hi0, %c128 : i64
      func.call @setbyte(%buf, %c3, %hi) : (!llvm.ptr, i64, i64) -> ()
      %c4 = arith.constant 4 : i64
      %l = arith.select %big, %c4, %c3 : i64
      scf.yield %l : i64
    }
    case 2 {
      %s = llvm.mlir.addressof @s_long : !llvm.ptr
      %m = llvm.call @memcpy(%buf, %s, %c18) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %l = func.call @digits(%buf, %c18, %j) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %l : i64
    }
    default {
      %s = llvm.mlir.addressof @s_longy : !llvm.ptr
      %m = llvm.call @memcpy(%buf, %s, %c18) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %l = func.call @digits(%buf, %c18, %j) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %l : i64
    }
    return %r : i64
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

  // Ordered-scan checker.  cx words: 0 previous key length (-1 none),
  // 1 keys seen, 2 failures, 3 presence array (null: no membership check);
  // bytes 32.. the previous key, 288.. scratch for gen.
  func.func private @cb_check(%cx: !llvm.ptr, %k: !llvm.ptr, %kl: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c2048 = arith.constant 2048 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %prev = llvm.getelementptr %cx[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %scr = llvm.getelementptr %cx[288] : (!llvm.ptr) -> !llvm.ptr, i8
    %pl = func.call @word(%cx, %c0) : (!llvm.ptr, i64) -> i64
    %first = arith.cmpi slt, %pl, %c0 : i64
    %order = scf.if %first -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %c = func.call @kcmp(%prev, %pl, %k, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %lt = arith.cmpi slt, %c, %c0 : i64
      scf.yield %lt : i1
    }
    %pres = llvm.getelementptr %cx[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %pa = llvm.load %pres : !llvm.ptr -> !llvm.ptr
    %check = llvm.icmp "ne" %pa, %z : !llvm.ptr
    %member = scf.if %check -> (i1) {
      %inr = arith.cmpi ult, %v, %c2048 : i64
      %ok = scf.if %inr -> (i1) {
        %p = func.call @byte(%pa, %v) : (!llvm.ptr, i64) -> i64
        %isp = arith.cmpi eq, %p, %c1 : i64
        %gl = func.call @gen(%v, %scr) : (i64, !llvm.ptr) -> i64
        %c = func.call @kcmp(%scr, %gl, %k, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %same = arith.cmpi eq, %c, %c0 : i64
        %both = arith.andi %isp, %same : i1
        scf.yield %both : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %ok : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    %good = arith.andi %order, %member : i1
    scf.if %good {
    } else {
      %b = func.call @word(%cx, %c2) : (!llvm.ptr, i64) -> i64
      %b1 = arith.addi %b, %c1 : i64
      func.call @setword(%cx, %c2, %b1) : (!llvm.ptr, i64, i64) -> ()
    }
    %m = llvm.call @memcpy(%prev, %k, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @setword(%cx, %c0, %kl) : (!llvm.ptr, i64, i64) -> ()
    %n = func.call @word(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %n1 = arith.addi %n, %c1 : i64
    func.call @setword(%cx, %c1, %n1) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }
  // Full ordered scan: (keys visited, failures) via cb_check.
  func.func private @scan_all(%t: !llvm.ptr, %cx: !llvm.ptr, %pres: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    func.call @setword(%cx, %c0, %cm1) : (!llvm.ptr, i64, i64) -> ()
    func.call @setword(%cx, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @setword(%cx, %c2, %c0) : (!llvm.ptr, i64, i64) -> ()
    %pp = llvm.getelementptr %cx[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %pres, %pp : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @cb_check
    %n = llvm.call @art_scan(%t, %cx, %c0, %c0, %fp, %cx) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %seen = func.call @word(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %bad = func.call @word(%cx, %c2) : (!llvm.ptr, i64) -> i64
    %agree = arith.cmpi eq, %n, %seen : i64
    %bad1 = arith.addi %bad, %c1 : i64
    %b = arith.select %agree, %bad, %bad1 : i64
    return %n, %b : i64, i64
  }
  // Every key's lookup against the presence array, then the ordered scan:
  // acc or code + (1 lookup, 2 scan count, 3 scan order/membership).
  func.func private @verify(%acc: i64, %t: !llvm.ptr, %pres: !llvm.ptr, %cx: !llvm.ptr, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c2048 = arith.constant 2048 : i64
    %kb = llvm.alloca %c1 x !llvm.array<256 x i8> : (i64) -> !llvm.ptr
    %vb = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r:2 = scf.for %i = %c0 to %c2048 step %c1 iter_args(%bad = %c0, %np = %c0) -> (i64, i64) : i64 {
      %kl = func.call @gen(%i, %kb) : (i64, !llvm.ptr) -> i64
      llvm.store %c0, %vb : i64, !llvm.ptr
      %g = llvm.call @art_get(%t, %kb, %kl, %vb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v = llvm.load %vb : !llvm.ptr -> i64
      %p = func.call @byte(%pres, %i) : (!llvm.ptr, i64) -> i64
      %geq = arith.cmpi eq, %g, %p : i64
      %vok = arith.cmpi eq, %v, %i : i64
      %isp = arith.cmpi eq, %p, %c1 : i64
      %vneed = arith.select %isp, %vok, %geq : i1
      %ok = arith.andi %geq, %vneed : i1
      %b1 = arith.addi %bad, %c1 : i64
      %b2 = arith.select %ok, %bad, %b1 : i64
      %np1 = arith.addi %np, %p : i64
      scf.yield %b2, %np1 : i64, i64
    }
    %c1c = arith.addi %code, %c1 : i64
    %a1 = func.call @t_expect_eq(%acc, %r#0, %c0, %c1c) : (i64, i64, i64, i64) -> i64
    %s:2 = func.call @scan_all(%t, %cx, %pres) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
    %c2c = arith.addi %code, %c2 : i64
    %a2 = func.call @t_expect_eq(%a1, %s#0, %r#1, %c2c) : (i64, i64, i64, i64) -> i64
    %c3c = arith.addi %code, %c3 : i64
    %a3 = func.call @t_expect_eq(%a2, %s#1, %c0, %c3c) : (i64, i64, i64, i64) -> i64
    return %a3 : i64
  }

  func.func @test_art_random() -> i64 attributes {test.timeout_ms = 120000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c517 = arith.constant 517 : i64
    %c1031 = arith.constant 1031 : i64
    %c2000 = arith.constant 2000 : i64
    %c2047 = arith.constant 2047 : i64
    %c2048 = arith.constant 2048 : i64
    %c20000 = arith.constant 20000 : i64
    %c1k = arith.constant 1024 : i64
    %einval = arith.constant -22 : i64
    %t = llvm.call @art_new() : () -> !llvm.ptr
    %pres = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %cx = llvm.call @alloc_zeroed(%c1k) : (i64) -> !llvm.ptr
    %kb = llvm.alloca %c1 x !llvm.array<256 x i8> : (i64) -> !llvm.ptr
    // Invalid lengths.
    %e0 = llvm.call @art_put(%t, %kb, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %e0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %e1 = llvm.call @art_put(%t, %kb, %c256, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %e1, %einval, %c2) : (i64, i64, i64, i64) -> i64
    // Phase 1: every key, permuted; a check every 256 inserts.
    %a2 = scf.for %i = %c0 to %c2048 step %c1 iter_args(%acc = %a1) -> (i64) : i64 {
      %m = arith.muli %i, %c1031 : i64
      %k = arith.andi %m, %c2047 : i64
      %kl = func.call @gen(%k, %kb) : (i64, !llvm.ptr) -> i64
      %p = llvm.call @art_put(%t, %kb, %kl, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      func.call @setbyte(%pres, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
      %c10 = arith.constant 10 : i64
      %x = func.call @t_expect_eq(%acc, %p, %c0, %c10) : (i64, i64, i64, i64) -> i64
      %low = arith.andi %i, %c255 : i64
      %chk = arith.cmpi eq, %low, %c255 : i64
      %y = scf.if %chk -> (i64) {
        %c100 = arith.constant 100 : i64
        %z = func.call @verify(%x, %t, %pres, %cx, %c100) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %z : i64
      } else {
        scf.yield %x : i64
      }
      scf.yield %y : i64
    }
    // Phase 2: random inserts and deletes.
    %seed = arith.constant 88172645463325252 : i64
    %ph2:2 = scf.for %i = %c0 to %c20000 step %c1 iter_args(%acc = %a2, %x = %seed) -> (i64, i64) : i64 {
      %x1 = func.call @xorshift(%x) : (i64) -> i64
      %k = arith.andi %x1, %c2047 : i64
      %opb = arith.shrui %x1, %c11 : i64
      %op = arith.andi %opb, %c1 : i64
      %kl = func.call @gen(%k, %kb) : (i64, !llvm.ptr) -> i64
      %p = func.call @byte(%pres, %k) : (!llvm.ptr, i64) -> i64
      %ins = arith.cmpi eq, %op, %c1 : i64
      %got = scf.if %ins -> (i64) {
        %r = llvm.call @art_put(%t, %kb, %kl, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        func.call @setbyte(%pres, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %r : i64
      } else {
        %r = llvm.call @art_del(%t, %kb, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @setbyte(%pres, %k, %c0) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %r : i64
      }
      // put: 1 replaced when present, 0 inserted; del: 1 when present.
      %c20 = arith.constant 20 : i64
      %a = func.call @t_expect_eq(%acc, %got, %p, %c20) : (i64, i64, i64, i64) -> i64
      %rem = arith.remui %i, %c2000 : i64
      %chk = arith.cmpi eq, %rem, %c0 : i64
      %y = scf.if %chk -> (i64) {
        %c200 = arith.constant 200 : i64
        %z = func.call @verify(%a, %t, %pres, %cx, %c200) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %z : i64
      } else {
        scf.yield %a : i64
      }
      scf.yield %y, %x1 : i64, i64
    }
    %c300 = arith.constant 300 : i64
    %a3 = func.call @verify(%ph2#0, %t, %pres, %cx, %c300) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    // Phase 3: delete everything, permuted.
    %a4 = scf.for %i = %c0 to %c2048 step %c1 iter_args(%acc = %a3) -> (i64) : i64 {
      %m = arith.muli %i, %c517 : i64
      %k = arith.andi %m, %c2047 : i64
      %kl = func.call @gen(%k, %kb) : (i64, !llvm.ptr) -> i64
      %p = func.call @byte(%pres, %k) : (!llvm.ptr, i64) -> i64
      %d = llvm.call @art_del(%t, %kb, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @setbyte(%pres, %k, %c0) : (!llvm.ptr, i64, i64) -> ()
      %c30 = arith.constant 30 : i64
      %x = func.call @t_expect_eq(%acc, %d, %p, %c30) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %c400 = arith.constant 400 : i64
    %a5 = func.call @verify(%a4, %t, %pres, %cx, %c400) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %root = llvm.load %t : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %empty = llvm.icmp "eq" %root, %z : !llvm.ptr
    %c40 = arith.constant 40 : i64
    %a6 = func.call @t_expect(%a5, %empty, %c40) : (i64, i1, i64) -> i64
    llvm.call @art_free(%t) : (!llvm.ptr) -> ()
    llvm.call @free(%pres) : (!llvm.ptr) -> ()
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  // Lookups of "k" and "k" + b for b < 256 against presence word bits:
  // the number of mismatches.
  func.func private @kcheck(%t: !llvm.ptr, %pres: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c107 = arith.constant 107 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %kb = llvm.alloca %c1 x !llvm.array<4 x i8> : (i64) -> !llvm.ptr
    %vb = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    func.call @setbyte(%kb, %c0, %c107) : (!llvm.ptr, i64, i64) -> ()
    %r = scf.for %b = %c0 to %c257 step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      // b = 256 stands for "k" itself.
      %isk = arith.cmpi eq, %b, %c256 : i64
      %kl = arith.select %isk, %c1, %c2 : i64
      func.call @setbyte(%kb, %c1, %b) : (!llvm.ptr, i64, i64) -> ()
      llvm.store %c0, %vb : i64, !llvm.ptr
      %g = llvm.call @art_get(%t, %kb, %kl, %vb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %v = llvm.load %vb : !llvm.ptr -> i64
      %p = func.call @byte(%pres, %b) : (!llvm.ptr, i64) -> i64
      %geq = arith.cmpi eq, %g, %p : i64
      %vok = arith.cmpi eq, %v, %b : i64
      %isp = arith.cmpi eq, %p, %c1 : i64
      %vneed = arith.select %isp, %vok, %geq : i1
      %ok = arith.andi %geq, %vneed : i1
      %b1 = arith.addi %bad, %c1 : i64
      %b2 = arith.select %ok, %bad, %b1 : i64
      scf.yield %b2 : i64
    }
    return %r : i64
  }
  func.func @test_art_nodes() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c107 = arith.constant 107 : i64
    %c256 = arith.constant 256 : i64
    %c1k = arith.constant 1024 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @art_new() : () -> !llvm.ptr
    %pres = llvm.call @alloc_zeroed(%c1k) : (i64) -> !llvm.ptr
    %cx = llvm.call @alloc_zeroed(%c1k) : (i64) -> !llvm.ptr
    %kb = llvm.alloca %c1 x !llvm.array<4 x i8> : (i64) -> !llvm.ptr
    func.call @setbyte(%kb, %c0, %c107) : (!llvm.ptr, i64, i64) -> ()
    %p0 = llvm.call @art_put(%t, %kb, %c1, %c256) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    func.call @setbyte(%pres, %c256, %c1) : (!llvm.ptr, i64, i64) -> ()
    %a0 = func.call @t_expect_eq(%c0, %p0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // Grow: after each insert every lookup and the scan count are exact.
    %a1 = scf.for %b = %c0 to %c256 step %c1 iter_args(%acc = %a0) -> (i64) : i64 {
      func.call @setbyte(%kb, %c1, %b) : (!llvm.ptr, i64, i64) -> ()
      %p = llvm.call @art_put(%t, %kb, %c2, %b) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      func.call @setbyte(%pres, %b, %c1) : (!llvm.ptr, i64, i64) -> ()
      %c10 = arith.constant 10 : i64
      %x = func.call @t_expect_eq(%acc, %p, %c0, %c10) : (i64, i64, i64, i64) -> i64
      %bad = func.call @kcheck(%t, %pres) : (!llvm.ptr, !llvm.ptr) -> i64
      %c11 = arith.constant 11 : i64
      %y = func.call @t_expect_eq(%x, %bad, %c0, %c11) : (i64, i64, i64, i64) -> i64
      %s:2 = func.call @scan_all(%t, %cx, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %want = arith.addi %b, %c2 : i64
      %c12 = arith.constant 12 : i64
      %w = func.call @t_expect_eq(%y, %s#0, %want, %c12) : (i64, i64, i64, i64) -> i64
      %c13 = arith.constant 13 : i64
      %v = func.call @t_expect_eq(%w, %s#1, %c0, %c13) : (i64, i64, i64, i64) -> i64
      scf.yield %v : i64
    }
    // Shrink: delete in reverse byte order.
    %a2 = scf.for %i = %c0 to %c256 step %c1 iter_args(%acc = %a1) -> (i64) : i64 {
      %c255 = arith.constant 255 : i64
      %b = arith.subi %c255, %i : i64
      func.call @setbyte(%kb, %c1, %b) : (!llvm.ptr, i64, i64) -> ()
      %d = llvm.call @art_del(%t, %kb, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @setbyte(%pres, %b, %c0) : (!llvm.ptr, i64, i64) -> ()
      %c20 = arith.constant 20 : i64
      %x = func.call @t_expect_eq(%acc, %d, %c1, %c20) : (i64, i64, i64, i64) -> i64
      %d2 = llvm.call @art_del(%t, %kb, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %c21 = arith.constant 21 : i64
      %x2 = func.call @t_expect_eq(%x, %d2, %c0, %c21) : (i64, i64, i64, i64) -> i64
      %bad = func.call @kcheck(%t, %pres) : (!llvm.ptr, !llvm.ptr) -> i64
      %c22 = arith.constant 22 : i64
      %y = func.call @t_expect_eq(%x2, %bad, %c0, %c22) : (i64, i64, i64, i64) -> i64
      %s:2 = func.call @scan_all(%t, %cx, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %want = arith.addi %b, %c1 : i64
      %c23 = arith.constant 23 : i64
      %w = func.call @t_expect_eq(%y, %s#0, %want, %c23) : (i64, i64, i64, i64) -> i64
      %c24 = arith.constant 24 : i64
      %v = func.call @t_expect_eq(%w, %s#1, %c0, %c24) : (i64, i64, i64, i64) -> i64
      scf.yield %v : i64
    }
    // Only "k" is left: the root is its leaf.
    %root = llvm.load %t : !llvm.ptr -> !llvm.ptr
    %ri = llvm.ptrtoint %root : !llvm.ptr to i64
    %tag = arith.andi %ri, %c1 : i64
    %c30 = arith.constant 30 : i64
    %a3 = func.call @t_expect_eq(%a2, %tag, %c1, %c30) : (i64, i64, i64, i64) -> i64
    llvm.call @art_free(%t) : (!llvm.ptr) -> ()
    llvm.call @free(%pres) : (!llvm.ptr) -> ()
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  // The k-th NUL-terminated string of list and its length.
  func.func private @nth(%list: !llvm.ptr, %k: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %p = scf.for %i = %c0 to %k step %c1 iter_args(%q = %list) -> (!llvm.ptr) : i64 {
      %e = scf.while (%r = %q) : (!llvm.ptr) -> !llvm.ptr {
        %ch = llvm.load %r : !llvm.ptr -> i8
        %more = arith.cmpi ne, %ch, %z8 : i8
        scf.condition(%more) %r : !llvm.ptr
      } do {
      ^bb0(%r2: !llvm.ptr):
        %n = llvm.getelementptr %r2[1] : (!llvm.ptr) -> !llvm.ptr, i8
        scf.yield %n : !llvm.ptr
      }
      %nx = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i8
      scf.yield %nx : !llvm.ptr
    }
    %len = scf.while (%j = %c0) : (i64) -> i64 {
      %q = llvm.getelementptr %p[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %q : !llvm.ptr -> i8
      %more = arith.cmpi ne, %ch, %z8 : i8
      scf.condition(%more) %j : i64
    } do {
    ^bb0(%j1: i64):
      %j2 = arith.addi %j1, %c1 : i64
      scf.yield %j2 : i64
    }
    return %p, %len : !llvm.ptr, i64
  }
  // Collector: cx words 0 count, 1 limit, 2.. values seen.
  func.func private @cb_collect(%cx: !llvm.ptr, %k: !llvm.ptr, %kl: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = func.call @word(%cx, %c0) : (!llvm.ptr, i64) -> i64
    %at = arith.addi %n, %c2 : i64
    func.call @setword(%cx, %at, %v) : (!llvm.ptr, i64, i64) -> ()
    %n1 = arith.addi %n, %c1 : i64
    func.call @setword(%cx, %c0, %n1) : (!llvm.ptr, i64, i64) -> ()
    %lim = func.call @word(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %stop = arith.cmpi uge, %n1, %lim : i64
    %r = arith.select %stop, %c1, %c0 : i64
    return %r : i64
  }
  func.func @test_art_scan() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c100 = arith.constant 100 : i64
    %t = llvm.call @art_new() : () -> !llvm.ptr
    %keys = llvm.mlir.addressof @sc_keys : !llvm.ptr
    %a0 = scf.for %i = %c0 to %c10 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %m = arith.muli %i, %c3 : i64
      %k = arith.remui %m, %c10 : i64
      %kp, %kl = func.call @nth(%keys, %k) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %p = llvm.call @art_put(%t, %kp, %kl, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %x = func.call @t_expect_eq(%acc, %p, %c0, %c1) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %los = llvm.mlir.addressof @sc_lo : !llvm.ptr
    %cases = llvm.mlir.addressof @sc_case : !llvm.ptr
    %cx = llvm.alloca %c1 x !llvm.array<20 x i64> : (i64) -> !llvm.ptr
    %fp = work.fn_addr @cb_collect
    %a1 = scf.for %c = %c0 to %c12 step %c1 iter_args(%acc = %a0) -> (i64) : i64 {
      %lo, %lol = func.call @nth(%los, %c) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %b = arith.muli %c, %c4 : i64
      %pfx = func.call @word(%cases, %b) : (!llvm.ptr, i64) -> i64
      %b1 = arith.addi %b, %c1 : i64
      %lim = func.call @word(%cases, %b1) : (!llvm.ptr, i64) -> i64
      %b2 = arith.addi %b, %c2 : i64
      %first = func.call @word(%cases, %b2) : (!llvm.ptr, i64) -> i64
      %b3 = arith.addi %b, %c3 : i64
      %cnt = func.call @word(%cases, %b3) : (!llvm.ptr, i64) -> i64
      func.call @setword(%cx, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @setword(%cx, %c1, %lim) : (!llvm.ptr, i64, i64) -> ()
      %n = llvm.call @art_scan(%t, %lo, %lol, %pfx, %fp, %cx) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %code = arith.muli %c, %c100 : i64
      %code1 = arith.addi %code, %c100 : i64
      %x = func.call @t_expect_eq(%acc, %n, %cnt, %code1) : (i64, i64, i64, i64) -> i64
      %got = func.call @word(%cx, %c0) : (!llvm.ptr, i64) -> i64
      %code2 = arith.addi %code1, %c1 : i64
      %y = func.call @t_expect_eq(%x, %got, %cnt, %code2) : (i64, i64, i64, i64) -> i64
      %z = scf.for %j = %c0 to %got step %c1 iter_args(%a = %y) -> (i64) : i64 {
        %at = arith.addi %j, %c2 : i64
        %v = func.call @word(%cx, %at) : (!llvm.ptr, i64) -> i64
        %w = arith.addi %first, %j : i64
        %code3 = arith.addi %code1, %c2 : i64
        %e = func.call @t_expect_eq(%a, %v, %w, %code3) : (i64, i64, i64, i64) -> i64
        scf.yield %e : i64
      }
      scf.yield %z : i64
    }
    llvm.call @art_free(%t) : (!llvm.ptr) -> ()
    return %a1 : i64
  }
}
