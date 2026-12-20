// `diff` line interning (apps/cmd_data.mlir diff_split, diff_intern: the
// lines hashed and inserted into a lock-free table in parallel chunks of
// 256 lines, each class keeping its smallest index by CAS) and the edit
// script it feeds (lib/text/lcs.mlir lcs_script).  Each case splits a and b
// into one line array (a's lines, then b's, as diff does), interns it,
// checks every id against a brute-force reference (ids[k] = the smallest
// j <= k whose line equals line k, compared byte for byte), then checks
// lcs_script's script (op count, FNV-1a 64 of the op bytes) against the
// script a host port of lcs_script (same table, deletions first on ties)
// computed from the reference ids.
//
//   * small: a = "a b c b <empty> b" (no final '\n'), b = "b c x b
//     <empty>": empty lines and a final line without '\n'; the script must
//     be exactly delete, keep, keep, insert, keep, keep, delete.
//   * collide: 40 distinct lines whose FNV-1a 64 hashes share their low 16
//     bits (found by search on the host; checked here), so in diff's
//     4096-slot table all start probing at one slot: one probe chain holds
//     every class.  The table compares lines byte for byte and never
//     compares hashes, so this is also the path of full 64-bit collisions.
//     a: 600 lines S[(k^2 + 3k) mod 40], b: 600 lines S[(3j^2 + 5j + 1)
//     mod 37]: 1200 lines in 5 chunks, duplicates in every chunk.
//   * large: a: 2000 lines "x<k mod 300>" ("y<k>" when k mod 97 = 5), b:
//     2000 lines "x<(7j + 11) mod 500>" ("y<j>" when j mod 89 = 3): 4000
//     lines in 16 chunks, every class of a's spread over all of a's chunks
//     and b's classes below 300 first seen in a; 2001^2 table cells, just
//     under lcs_script's 2^22.
// Expected scripts from the host (Python):
//   script(a, b): L[i][j] = a[i] == b[j] ? L[i+1][j+1] + 1
//       : max(L[i+1][j], L[i][j+1]); from (0, 0): keep on equal heads, else
//       delete when L[i+1][j] >= L[i][j+1] (or b is exhausted), else insert
//   run on the reference ids; nops and fnv1a64(bytes(ops)) below.
// Returns 0 or the first failed check's code: case base + 1 intern status,
// + 2 ids, + 3 script length, + 4 script hash; 5 small's exact script; 26
// the collision premise.
module {
  llvm.mlir.global internal constant @d_small_a("a\0Ab\0Ac\0Ab\0A\0Ab")
  llvm.mlir.global internal constant @d_small_b("b\0Ac\0Ax\0Ab\0A\0A")
  llvm.mlir.global internal constant @d_small_ops("\01\00\00\02\00\00\01")
  llvm.mlir.global internal constant @d_coll("c0\0Ac43188\0Ac49731\0Ac59781\0Ac98319\0Ac253190\0Ac273224\0Ac292108\0Ac341806\0Ac399807\0Ac496285\0Ac588582\0Ac784812\0Ac793162\0Ac889443\0Ac982405\0Ac1047646\0Ac1117842\0Ac1180833\0Ac1360464\0Ac1360899\0Ac1381201\0Ac1384628\0Ac1387337\0Ac1391491\0Ac1469831\0Ac1564022\0Ac1686089\0Ac1695584\0Ac1775488\0Ac1793668\0Ac1892792\0Ac1999022\0Ac2114318\0Ac2116114\0Ac2118097\0Ac2201461\0Ac2274560\0Ac2375906\0Ac2498087\0A")

  llvm.func @diff_split(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @diff_intern(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @lcs_script(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // Lines j and k equal byte for byte.
  func.func private @same_line(%ptrs: !llvm.ptr, %lens: !llvm.ptr, %j: i64, %k: i64) -> i1 {
    %z32 = arith.constant 0 : i32
    %lj = func.call @ld64(%lens, %j) : (!llvm.ptr, i64) -> i64
    %lk = func.call @ld64(%lens, %k) : (!llvm.ptr, i64) -> i64
    %eqlen = arith.cmpi eq, %lj, %lk : i64
    %r = scf.if %eqlen -> (i1) {
      %pjp = llvm.getelementptr %ptrs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %pkp = llvm.getelementptr %ptrs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %pj = llvm.load %pjp : !llvm.ptr -> !llvm.ptr
      %pk = llvm.load %pkp : !llvm.ptr -> !llvm.ptr
      %c = llvm.call @memcmp(%pj, %pk, %lj) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %c, %z32 : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // The smallest j <= k whose line equals line k (brute force).
  func.func private @first_equal(%ptrs: !llvm.ptr, %lens: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %j = scf.while (%j = %c0) : (i64) -> i64 {
      %same = func.call @same_line(%ptrs, %lens, %j, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
      %t = arith.constant true
      %go = arith.xori %same, %t : i1
      scf.condition(%go) %j : i64
    } do {
    ^bb0(%x: i64):
      %x1 = arith.addi %x, %c1 : i64
      scf.yield %x1 : i64
    }
    return %j : i64
  }

  // One case (see the header): codes base + 1 .. base + 4.  With `want_ops`
  // non-null, the script must also equal its nops bytes (code 5).
  func.func private @run_case(%acc: i64, %a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64, %want_n: i64,
                              %want_h: i64, %want_ops: !llvm.ptr, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %na = llvm.call @diff_split(%a, %al, %null, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %nb = llvm.call @diff_split(%b, %bl, %null, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %n = arith.addi %na, %nb : i64
    %wb = arith.muli %n, %c8 : i64
    %ptrs = llvm.call @alloc(%wb) : (i64) -> !llvm.ptr
    %lens = llvm.call @alloc(%wb) : (i64) -> !llvm.ptr
    %ids = llvm.call @alloc(%wb) : (i64) -> !llvm.ptr
    %ops = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %x = llvm.call @diff_split(%a, %al, %ptrs, %lens) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %pb = llvm.getelementptr %ptrs[%na] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %lb = llvm.getelementptr %lens[%na] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %y = llvm.call @diff_split(%b, %bl, %pb, %lb) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %st = llvm.call @diff_intern(%ptrs, %lens, %n, %ids) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect_eq(%acc, %st, %c0, %k1) : (i64, i64, i64, i64) -> i64
    %bad = scf.for %k = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %id = func.call @ld64(%ids, %k) : (!llvm.ptr, i64) -> i64
      %ref = func.call @first_equal(%ptrs, %lens, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ne = arith.cmpi ne, %id, %ref : i64
      %m1 = arith.addi %m, %c1 : i64
      %m2 = arith.select %ne, %m1, %m : i64
      scf.yield %m2 : i64
    }
    %k2 = arith.addi %base, %c2 : i64
    %a2 = func.call @t_expect_eq(%a1, %bad, %c0, %k2) : (i64, i64, i64, i64) -> i64
    %idb = llvm.getelementptr %ids[%na] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %nops = llvm.call @lcs_script(%ids, %na, %idb, %nb, %ops) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %k3 = arith.addi %base, %c3 : i64
    %a3 = func.call @t_expect_eq(%a2, %nops, %want_n, %k3) : (i64, i64, i64, i64) -> i64
    %okn = arith.cmpi eq, %nops, %want_n : i64
    %a5 = scf.if %okn -> (i64) {
      %h = llvm.call @fnv1a64(%ops, %nops) : (!llvm.ptr, i64) -> i64
      %k4 = arith.addi %base, %c4 : i64
      %a4 = func.call @t_expect_eq(%a3, %h, %want_h, %k4) : (i64, i64, i64, i64) -> i64
      %lit = llvm.icmp "ne" %want_ops, %null : !llvm.ptr
      %r = scf.if %lit -> (i64) {
        %same = func.call @t_memeq(%ops, %want_ops, %nops) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %e = func.call @t_expect(%a4, %same, %c5) : (i64, i1, i64) -> i64
        scf.yield %e : i64
      } else {
        scf.yield %a4 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %a3 : i64
    }
    llvm.call @free(%ptrs) : (!llvm.ptr) -> ()
    llvm.call @free(%lens) : (!llvm.ptr) -> ()
    llvm.call @free(%ids) : (!llvm.ptr) -> ()
    llvm.call @free(%ops) : (!llvm.ptr) -> ()
    return %a5 : i64
  }

  // Appends `len` bytes at p then '\n' to buf at off; the new offset.
  func.func private @put(%buf: !llvm.ptr, %off: i64, %p: !llvm.ptr, %len: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %d = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%d, %p, %len) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %e = arith.addi %off, %len : i64
    %q = llvm.getelementptr %buf[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %q : i8, !llvm.ptr
    %r = arith.addi %e, %c1 : i64
    return %r : i64
  }

  // Appends the line "<c><v>\n" (v decimal) to buf at off; the new offset.
  func.func private @put_num(%buf: !llvm.ptr, %off: i64, %c: i8, %v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %tmp = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    llvm.store %c, %tmp : i8, !llvm.ptr
    %dg = llvm.getelementptr %tmp[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %nd = llvm.call @fmt_u64(%dg, %c24, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %len = arith.addi %nd, %c1 : i64
    %r = func.call @put(%buf, %off, %tmp, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Line i of the collision list (pointers / lengths from diff_split).
  func.func private @put_coll(%buf: !llvm.ptr, %off: i64, %cp: !llvm.ptr, %cl: !llvm.ptr, %i: i64) -> i64 {
    %pp = llvm.getelementptr %cp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %l = func.call @ld64(%cl, %i) : (!llvm.ptr, i64) -> i64
    %r = func.call @put(%buf, %off, %p, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_diff_intern() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c20 = arith.constant 20 : i64
    %c26 = arith.constant 26 : i64
    %c37 = arith.constant 37 : i64
    %c40 = arith.constant 40 : i64
    %c89 = arith.constant 89 : i64
    %c97 = arith.constant 97 : i64
    %c300 = arith.constant 300 : i64
    %c500 = arith.constant 500 : i64
    %c600 = arith.constant 600 : i64
    %c2000 = arith.constant 2000 : i64
    %low16 = arith.constant 65535 : i64
    %cap = arith.constant 16384 : i64
    %chx = arith.constant 120 : i8
    %chy = arith.constant 121 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    // small
    %sa = llvm.mlir.addressof @d_small_a : !llvm.ptr
    %sb = llvm.mlir.addressof @d_small_b : !llvm.ptr
    %sops = llvm.mlir.addressof @d_small_ops : !llvm.ptr
    %sal = arith.constant 10 : i64
    %sbl = arith.constant 9 : i64
    %sn = arith.constant 7 : i64
    %sh = arith.constant -995867697199770975 : i64
    %r0 = func.call @run_case(%c0, %sa, %sal, %sb, %sbl, %sn, %sh, %sops, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    // collide: the premise, then the case
    %coll = llvm.mlir.addressof @d_coll : !llvm.ptr
    %coll_len = arith.constant 335 : i64
    %cbytes = arith.constant 320 : i64
    %cp = llvm.call @alloc(%cbytes) : (i64) -> !llvm.ptr
    %cl = llvm.call @alloc(%cbytes) : (i64) -> !llvm.ptr
    %ncoll = llvm.call @diff_split(%coll, %coll_len, %cp, %cl) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%r0, %ncoll, %c40, %c26) : (i64, i64, i64, i64) -> i64
    %p0 = llvm.load %cp : !llvm.ptr -> !llvm.ptr
    %l0 = llvm.load %cl : !llvm.ptr -> i64
    %h0 = llvm.call @fnv1a64(%p0, %l0) : (!llvm.ptr, i64) -> i64
    %home = arith.andi %h0, %low16 : i64
    %r2 = scf.for %i = %c0 to %c40 step %c1 iter_args(%acc = %r1) -> (i64) : i64 {
      %pp = llvm.getelementptr %cp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %l = func.call @ld64(%cl, %i) : (!llvm.ptr, i64) -> i64
      %h = llvm.call @fnv1a64(%p, %l) : (!llvm.ptr, i64) -> i64
      %lo = arith.andi %h, %low16 : i64
      %e = func.call @t_expect_eq(%acc, %lo, %home, %c26) : (i64, i64, i64, i64) -> i64
      scf.yield %e : i64
    }
    %ca = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %cb = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %cal = scf.for %k = %c0 to %c600 step %c1 iter_args(%off = %c0) -> (i64) : i64 {
      %kk = arith.muli %k, %k : i64
      %k3 = arith.muli %k, %c3 : i64
      %s = arith.addi %kk, %k3 : i64
      %i = arith.remui %s, %c40 : i64
      %o = func.call @put_coll(%ca, %off, %cp, %cl, %i) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %o : i64
    }
    %cbl = scf.for %j = %c0 to %c600 step %c1 iter_args(%off = %c0) -> (i64) : i64 {
      %jj = arith.muli %j, %j : i64
      %jj3 = arith.muli %jj, %c3 : i64
      %j5 = arith.muli %j, %c5 : i64
      %s0 = arith.addi %jj3, %j5 : i64
      %s = arith.addi %s0, %c1 : i64
      %i = arith.remui %s, %c37 : i64
      %o = func.call @put_coll(%cb, %off, %cp, %cl, %i) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %o : i64
    }
    %cn = arith.constant 1076 : i64
    %ch = arith.constant -7795592897890163203 : i64
    %r3 = func.call @run_case(%r2, %ca, %cal, %cb, %cbl, %cn, %ch, %null, %c10) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    // large
    %lal = scf.for %k = %c0 to %c2000 step %c1 iter_args(%off = %c0) -> (i64) : i64 {
      %m = arith.remui %k, %c97 : i64
      %ye = arith.cmpi eq, %m, %c5 : i64
      %xv = arith.remui %k, %c300 : i64
      %v = arith.select %ye, %k, %xv : i64
      %ch8 = arith.select %ye, %chy, %chx : i8
      %o = func.call @put_num(%ca, %off, %ch8, %v) : (!llvm.ptr, i64, i8, i64) -> i64
      scf.yield %o : i64
    }
    %lbl = scf.for %j = %c0 to %c2000 step %c1 iter_args(%off = %c0) -> (i64) : i64 {
      %m = arith.remui %j, %c89 : i64
      %ye = arith.cmpi eq, %m, %c3 : i64
      %j7 = arith.muli %j, %c7 : i64
      %j711 = arith.addi %j7, %c11 : i64
      %xv = arith.remui %j711, %c500 : i64
      %v = arith.select %ye, %j, %xv : i64
      %ch8 = arith.select %ye, %chy, %chx : i8
      %o = func.call @put_num(%cb, %off, %ch8, %v) : (!llvm.ptr, i64, i8, i64) -> i64
      scf.yield %o : i64
    }
    %ln = arith.constant 3702 : i64
    %lh = arith.constant 6242501868478186329 : i64
    %r4 = func.call @run_case(%r3, %ca, %lal, %cb, %lbl, %ln, %lh, %null, %c20) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%ca) : (!llvm.ptr) -> ()
    llvm.call @free(%cb) : (!llvm.ptr) -> ()
    llvm.call @free(%cp) : (!llvm.ptr) -> ()
    llvm.call @free(%cl) : (!llvm.ptr) -> ()
    return %r4 : i64
  }
}
