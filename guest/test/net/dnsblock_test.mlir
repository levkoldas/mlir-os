// Resolver blocklist tests (net/dnsblock.mlir over the generated
// build/out/gen/dns_blocklist.mlir, the same tables the production image
// links).  The oracle is a linear scan of the generated name table.
//
// test_dnsblock_listed: every listed name is blocked, also in upper case,
// with a trailing dot and with one more label in front ("x.<name>"); its
// parent domain (first label removed) is blocked exactly when the oracle
// finds the parent or one of its ancestors in the table.
// test_dnsblock_unlisted: 65536 random names "<16 hex>.<com|net|org|cc>"
// are blocked only where the oracle agrees (no false positive gets
// through the exact check), and the bare Xor8 filter accepts at most
// 4505 of 2^20 random keys (expected 2^20 / 256 = 4096, sigma ~ 64).
// test_dnsblock_query: dns_query and dns_resolve refuse a listed name with
// -EACCES without running the callback; a bad qtype on a listed name is
// still -EINVAL.
module {
  llvm.mlir.global external constant @dns_block_count() : i64
  llvm.mlir.global external constant @dns_block_off() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @dns_block_names() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @dns_block_filter() : !llvm.struct<(i64, i64, ptr)>
  llvm.mlir.global internal @cb_calls(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @tlds("comnetorgcc\00")
  llvm.mlir.global internal constant @hexd("0123456789abcdef")
  llvm.mlir.global internal constant @m_listed("dnsblock: \00")
  llvm.mlir.global internal constant @m_parents(" names blocked, parents blocked \00")
  llvm.mlir.global internal constant @m_random("dnsblock: random names blocked \00")
  llvm.mlir.global internal constant @m_fp(", filter false positives \00")
  llvm.mlir.global internal constant @m_of(" of 1048576\0A\00")
  llvm.func @dns_blocked(!llvm.ptr, i64) -> i64
  llvm.func @dns_query(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @dns_resolve(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @xor8_contains(!llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  func.func private @ldb(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %w = arith.extui %b : i8 to i64
    return %w : i64
  }
  func.func private @stb(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }
  func.func private @count() -> i64 {
    %g = llvm.mlir.addressof @dns_block_count : !llvm.ptr
    %n = llvm.load %g : !llvm.ptr -> i64
    return %n : i64
  }
  // Entry i of the generated table: (name, length).
  func.func private @entry(%i: i64) -> (!llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %offs = llvm.mlir.addressof @dns_block_off : !llvm.ptr
    %p0 = llvm.getelementptr %offs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %o0 = llvm.load %p0 : !llvm.ptr -> i32
    %i1 = arith.addi %i, %c1 : i64
    %p1 = llvm.getelementptr %offs[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %o1 = llvm.load %p1 : !llvm.ptr -> i32
    %s = arith.extui %o0 : i32 to i64
    %e = arith.extui %o1 : i32 to i64
    %len = arith.subi %e, %s : i64
    %names = llvm.mlir.addressof @dns_block_names : !llvm.ptr
    %p = llvm.getelementptr %names[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p, %len : !llvm.ptr, i64
  }
  // 1 when the lower-case name s[0, n) is in the table (linear scan).
  func.func private @in_table(%s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i32
    %cnt = func.call @count() : () -> i64
    %f = scf.for %j = %c0 to %cnt step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e:2 = func.call @entry(%j) : (i64) -> (!llvm.ptr, i64)
      %same = arith.cmpi eq, %e#1, %n : i64
      %hit = scf.if %same -> (i64) {
        %d = llvm.call @memcmp(%e#0, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %d, %z : i32
        %v = arith.extui %eq : i1 to i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %a = arith.ori %acc, %hit : i64
      scf.yield %a : i64
    }
    return %f : i64
  }
  // Oracle: the lower-case name or a parent domain is in the table.
  func.func private @oracle(%s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c46 = arith.constant 46 : i64
    %whole = func.call @in_table(%s, %n) : (!llvm.ptr, i64) -> i64
    %r = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %whole) -> (i64) : i64 {
      %ch = func.call @ldb(%s, %k) : (!llvm.ptr, i64) -> i64
      %dot = arith.cmpi eq, %ch, %c46 : i64
      %hit = scf.if %dot -> (i64) {
        %k1 = arith.addi %k, %c1 : i64
        %suf = llvm.getelementptr %s[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %sl = arith.subi %n, %k1 : i64
        %v = func.call @in_table(%suf, %sl) : (!llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %a = arith.ori %acc, %hit : i64
      scf.yield %a : i64
    }
    return %r : i64
  }
  func.func private @xorshift(%s: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %s, %c13 : i64
    %s1 = arith.xori %s, %a : i64
    %b = arith.shrui %s1, %c7 : i64
    %s2 = arith.xori %s1, %b : i64
    %c = arith.shli %s2, %c17 : i64
    %s3 = arith.xori %s2, %c : i64
    return %s3 : i64
  }
  // Failure code of the first failed check (codes ascending), else 0.
  func.func private @first(%cur: i64, %ok: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %clean = arith.cmpi eq, %cur, %c0 : i64
    %nok = arith.xori %ok, %true : i1
    %fresh = arith.andi %clean, %nok : i1
    %r = arith.select %fresh, %code, %cur : i64
    return %r : i64
  }

  func.func @test_dnsblock_listed() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %c46 = arith.constant 46 : i64
    %c97 = arith.constant 97 : i64
    %c120 = arith.constant 120 : i64
    %c122 = arith.constant 122 : i64
    %c512 = arith.constant 512 : i64
    %buf = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %cnt = func.call @count() : () -> i64
    %some = arith.cmpi ugt, %cnt, %c0 : i64
    %e0 = arith.select %some, %c0, %c6 : i64
    %res:3 = scf.for %i = %c0 to %cnt step %c1 iter_args(%err = %e0, %nb = %c0, %np = %c0) -> (i64, i64, i64) : i64 {
      %e:2 = func.call @entry(%i) : (i64) -> (!llvm.ptr, i64)
      %r1 = llvm.call @dns_blocked(%e#0, %e#1) : (!llvm.ptr, i64) -> i64
      %ok1 = arith.cmpi eq, %r1, %c1 : i64
      // Upper case.
      scf.for %k = %c0 to %e#1 step %c1 : i64 {
        %ch = func.call @ldb(%e#0, %k) : (!llvm.ptr, i64) -> i64
        %ge = arith.cmpi uge, %ch, %c97 : i64
        %le = arith.cmpi ule, %ch, %c122 : i64
        %lc = arith.andi %ge, %le : i1
        %up = arith.subi %ch, %c32 : i64
        %v = arith.select %lc, %up, %ch : i64
        func.call @stb(%buf, %k, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      %r2 = llvm.call @dns_blocked(%buf, %e#1) : (!llvm.ptr, i64) -> i64
      %ok2 = arith.cmpi eq, %r2, %c1 : i64
      // Trailing dot.
      %cp = llvm.call @memcpy(%buf, %e#0, %e#1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @stb(%buf, %e#1, %c46) : (!llvm.ptr, i64, i64) -> ()
      %l3 = arith.addi %e#1, %c1 : i64
      %r3 = llvm.call @dns_blocked(%buf, %l3) : (!llvm.ptr, i64) -> i64
      %ok3 = arith.cmpi eq, %r3, %c1 : i64
      // One more label in front.
      func.call @stb(%buf, %c0, %c120) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%buf, %c1, %c46) : (!llvm.ptr, i64, i64) -> ()
      %tail = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %cp2 = llvm.call @memcpy(%tail, %e#0, %e#1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %l4 = arith.addi %e#1, %c2 : i64
      %r4 = llvm.call @dns_blocked(%buf, %l4) : (!llvm.ptr, i64) -> i64
      %ok4 = arith.cmpi eq, %r4, %c1 : i64
      // Parent domain: blocked exactly when the oracle says so.
      %k0 = scf.while (%k = %c0) : (i64) -> i64 {
        %in = arith.cmpi ult, %k, %e#1 : i64
        %ch = scf.if %in -> (i64) {
          %x = func.call @ldb(%e#0, %k) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c46 : i64
        }
        %more = arith.cmpi ne, %ch, %c46 : i64
        scf.condition(%more) %k : i64
      } do {
      ^bb0(%k1: i64):
        %k2 = arith.addi %k1, %c1 : i64
        scf.yield %k2 : i64
      }
      %ps = arith.addi %k0, %c1 : i64
      %par = llvm.getelementptr %e#0[%ps] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pl = arith.subi %e#1, %ps : i64
      %r5 = llvm.call @dns_blocked(%par, %pl) : (!llvm.ptr, i64) -> i64
      %want = func.call @oracle(%par, %pl) : (!llvm.ptr, i64) -> i64
      %ok5 = arith.cmpi eq, %r5, %want : i64
      %f1 = func.call @first(%err, %ok1, %c1) : (i64, i1, i64) -> i64
      %f2 = func.call @first(%f1, %ok2, %c2) : (i64, i1, i64) -> i64
      %f3 = func.call @first(%f2, %ok3, %c3) : (i64, i1, i64) -> i64
      %f4 = func.call @first(%f3, %ok4, %c4) : (i64, i1, i64) -> i64
      %f5 = func.call @first(%f4, %ok5, %c5) : (i64, i1, i64) -> i64
      %nb1 = arith.addi %nb, %r1 : i64
      %np1 = arith.addi %np, %r5 : i64
      scf.yield %f5, %nb1, %np1 : i64, i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %m0 = llvm.mlir.addressof @m_listed : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%res#1) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_parents : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%res#2) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return %res#0 : i64
  }

  func.func @test_dnsblock_unlisted() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c46 = arith.constant 46 : i64
    %c64 = arith.constant 64 : i64
    %n = arith.constant 65536 : i64
    %keys = arith.constant 1048576 : i64
    %fplim = arith.constant 4505 : i64
    %seed = arith.constant 88172645463325252 : i64
    %buf = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
    %tlds = llvm.mlir.addressof @tlds : !llvm.ptr
    %hex = llvm.mlir.addressof @hexd : !llvm.ptr
    // Top label i mod 4: com, net, org, cc (offset 3 k in "comnetorgcc").
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %seed, %blocked = %c0, %wrong = %c0) -> (i64, i64, i64) : i64 {
      %s1 = func.call @xorshift(%s) : (i64) -> i64
      scf.for %k = %c0 to %c16 step %c1 : i64 {
        %sh4 = arith.muli %k, %c4 : i64
        %nib0 = arith.shrui %s1, %sh4 : i64
        %nib = arith.andi %nib0, %c15 : i64
        %d = func.call @ldb(%hex, %nib) : (!llvm.ptr, i64) -> i64
        func.call @stb(%buf, %k, %d) : (!llvm.ptr, i64, i64) -> ()
      }
      func.call @stb(%buf, %c16, %c46) : (!llvm.ptr, i64, i64) -> ()
      %t = arith.andi %i, %c3 : i64
      %t3 = arith.muli %t, %c3 : i64
      %tl3 = arith.cmpi ult, %t, %c3 : i64
      %tlen = arith.select %tl3, %c3, %c2 : i64
      %tsrc = llvm.getelementptr %tlds[%t3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tdst = llvm.getelementptr %buf[17] : (!llvm.ptr) -> !llvm.ptr, i8
      %cp = llvm.call @memcpy(%tdst, %tsrc, %tlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %len = arith.addi %c17, %tlen : i64
      %b = llvm.call @dns_blocked(%buf, %len) : (!llvm.ptr, i64) -> i64
      %hit = arith.cmpi ne, %b, %c0 : i64
      %bad = scf.if %hit -> (i64) {
        %o = func.call @oracle(%buf, %len) : (!llvm.ptr, i64) -> i64
        %mism = arith.cmpi eq, %o, %c0 : i64
        %v = arith.extui %mism : i1 to i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %b1 = arith.addi %blocked, %b : i64
      %w1 = arith.addi %wrong, %bad : i64
      scf.yield %s1, %b1, %w1 : i64, i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    // The bare filter on random keys.
    %f = llvm.mlir.addressof @dns_block_filter : !llvm.ptr
    %fp:2 = scf.for %i = %c0 to %keys step %c1 iter_args(%s = %r#0, %acc = %c0) -> (i64, i64) : i64 {
      %s1 = func.call @xorshift(%s) : (i64) -> i64
      %h = llvm.call @xor8_contains(%f, %s1) : (!llvm.ptr, i64) -> i64
      %a = arith.addi %acc, %h : i64
      scf.yield %s1, %a : i64, i64
    }
    %m0 = llvm.mlir.addressof @m_random : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%r#1) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_fp : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%fp#1) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_of : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %okw = arith.cmpi eq, %r#2, %c0 : i64
    %okf = arith.cmpi ule, %fp#1, %fplim : i64
    %e1 = func.call @first(%c0, %okw, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @first(%e1, %okf, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }

  func.func private @count_cb(%ctx: !llvm.ptr, %status: i64, %addr: !llvm.ptr, %n: i64) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @cb_calls : !llvm.ptr
    %o = llvm.atomicrmw add %g, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  func.func @test_dnsblock_query() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c28 = arith.constant 28 : i64
    %c64 = arith.constant 64 : i64
    %eacces = arith.constant -13 : i64
    %einval = arith.constant -22 : i64
    %sec = arith.constant 1000000000 : i64
    %g = llvm.mlir.addressof @cb_calls : !llvm.ptr
    llvm.store %c0, %g atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    %e:2 = func.call @entry(%c0) : (i64) -> (!llvm.ptr, i64)
    %cb = work.fn_addr @count_cb
    %z = llvm.mlir.zero : !llvm.ptr
    %q1 = llvm.call @dns_query(%e#0, %e#1, %c1, %cb, %z) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %q28 = llvm.call @dns_query(%e#0, %e#1, %c28, %cb, %z) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %qbad = llvm.call @dns_query(%e#0, %e#1, %c5, %cb, %z) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %out = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %rs = llvm.call @dns_resolve(%e#0, %e#1, %c1, %out, %sec) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %calls = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %ok1 = arith.cmpi eq, %q1, %eacces : i64
    %ok2 = arith.cmpi eq, %q28, %eacces : i64
    %ok3 = arith.cmpi eq, %qbad, %einval : i64
    %ok4 = arith.cmpi eq, %rs, %eacces : i64
    %ok5 = arith.cmpi eq, %calls, %c0 : i64
    %f1 = func.call @first(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %f2 = func.call @first(%f1, %ok2, %c2) : (i64, i1, i64) -> i64
    %f3 = func.call @first(%f2, %ok3, %c3) : (i64, i1, i64) -> i64
    %f4 = func.call @first(%f3, %ok4, %c4) : (i64, i1, i64) -> i64
    %f5 = func.call @first(%f4, %ok5, %c5) : (i64, i1, i64) -> i64
    return %f5 : i64
  }
}
