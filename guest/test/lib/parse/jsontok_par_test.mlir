// js_index's parallel stage 1 (lib/parse/jsontok.mlir) against the one-pass
// byte-at-a-time kernel js_index_scalar, and its timing.
//
// test_jsontok_par: (1) 2 MiB + 37 bytes of a JSON array of strings with
//   escapes (\\, \", \n; so backslash runs and strings cross chunk starts)
//   and numbers; (2) 2 MiB + 5 bytes drawn from the six bytes " \ a , {
//   and space (dense escapes, quotes and runs at every boundary): the
//   index of js_index equals js_index_scalar's entry for entry (codes 1,
//   2: count; 3, 4: entries).  The parallel path uses the AVX2 kernel when
//   the CPU has it, the byte kernel otherwise (both covered across cases).
// test_jsontok_par_bench: js_index from 64 KiB to 8 MiB of the array
//   text, serial path (preemption disabled) against parallel.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @js_index(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @js_index_scalar(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @n_js("js_index\00")
  llvm.mlir.global internal constant @alpha6("\22\5Ca,{ ")

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }
  func.func private @xs(%x: i64) -> i64 {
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

  // n bytes (n >= 8) of `["...","...",123,...]`: strings of 0..511 bytes
  // with an escape (\\ \" \n) at 1 in 8 positions, a number every 4th
  // element; filled with spaces before the closing bracket.
  func.func private @gen_json(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c44 = arith.constant 44 : i64
    %c49 = arith.constant 49 : i64
    %c91 = arith.constant 91 : i64
    %c92 = arith.constant 92 : i64
    %c93 = arith.constant 93 : i64
    %c97 = arith.constant 97 : i64
    %c110 = arith.constant 110 : i64
    %c511 = arith.constant 511 : i64
    %c600 = arith.constant 1100 : i64
    func.call @st8(%p, %c0, %c91) : (!llvm.ptr, i64, i64) -> ()
    %lim = arith.subi %n, %c600 : i64
    %end:2 = scf.while (%i = %c1, %x = %seed) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %lim : i64
      scf.condition(%more) %i, %x : i64, i64
    } do {
    ^bb0(%i: i64, %x: i64):
      %x1 = func.call @xs(%x) : (i64) -> i64
      %kind = arith.andi %x1, %c3 : i64
      %isnum = arith.cmpi eq, %kind, %c0 : i64
      %j:2 = scf.if %isnum -> (i64, i64) {
        // 1 then up to 7 digits from the generator's bits
        func.call @st8(%p, %i, %c49) : (!llvm.ptr, i64, i64) -> ()
        %nd0 = arith.shrui %x1, %c20 : i64
        %nd = arith.andi %nd0, %c7 : i64
        %i1 = arith.addi %i, %c1 : i64
        %e = scf.for %k = %c0 to %nd step %c1 iter_args(%q = %i1) -> (i64) : i64 {
          %d0 = arith.shrui %x1, %k : i64
          %d1 = arith.andi %d0, %c7 : i64
          %d = arith.addi %d1, %c49 : i64
          func.call @st8(%p, %q, %d) : (!llvm.ptr, i64, i64) -> ()
          %q1 = arith.addi %q, %c1 : i64
          scf.yield %q1 : i64
        }
        scf.yield %e, %x1 : i64, i64
      } else {
        func.call @st8(%p, %i, %c34) : (!llvm.ptr, i64, i64) -> ()
        %len0 = arith.shrui %x1, %c8 : i64
        %len = arith.andi %len0, %c511 : i64
        %i1 = arith.addi %i, %c1 : i64
        %e:2 = scf.for %k = %c0 to %len step %c1 iter_args(%q = %i1, %y = %x1) -> (i64, i64) : i64 {
          %y1 = func.call @xs(%y) : (i64) -> i64
          %sel = arith.andi %y1, %c7 : i64
          %esc = arith.cmpi eq, %sel, %c0 : i64
          %q2 = scf.if %esc -> (i64) {
            func.call @st8(%p, %q, %c92) : (!llvm.ptr, i64, i64) -> ()
            %w0 = arith.shrui %y1, %c3 : i64
            %w = arith.remui %w0, %c3 : i64
            %is0 = arith.cmpi eq, %w, %c0 : i64
            %is1 = arith.cmpi eq, %w, %c1 : i64
            %b1 = arith.select %is1, %c34, %c110 : i64
            %b = arith.select %is0, %c92, %b1 : i64
            %qa = arith.addi %q, %c1 : i64
            func.call @st8(%p, %qa, %b) : (!llvm.ptr, i64, i64) -> ()
            %qb = arith.addi %q, %c2 : i64
            scf.yield %qb : i64
          } else {
            %l0 = arith.shrui %y1, %c3 : i64
            %l = arith.andi %l0, %c7 : i64
            %ch = arith.addi %l, %c97 : i64
            func.call @st8(%p, %q, %ch) : (!llvm.ptr, i64, i64) -> ()
            %qa = arith.addi %q, %c1 : i64
            scf.yield %qa : i64
          }
          scf.yield %q2, %y1 : i64, i64
        }
        func.call @st8(%p, %e#0, %c34) : (!llvm.ptr, i64, i64) -> ()
        %e1 = arith.addi %e#0, %c1 : i64
        scf.yield %e1, %e#1 : i64, i64
      }
      func.call @st8(%p, %j#0, %c44) : (!llvm.ptr, i64, i64) -> ()
      %j1 = arith.addi %j#0, %c1 : i64
      scf.yield %j1, %j#1 : i64, i64
    }
    // Overwrite the last comma; pad.
    %lastc = arith.subi %end#0, %c1 : i64
    func.call @st8(%p, %lastc, %c32) : (!llvm.ptr, i64, i64) -> ()
    %nm1 = arith.subi %n, %c1 : i64
    scf.for %k = %end#0 to %nm1 step %c1 : i64 {
      func.call @st8(%p, %k, %c32) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @st8(%p, %nm1, %c93) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Compares js_index with js_index_scalar on buf[0, n): 0, or the code
  // for a count mismatch, or code + 2 for an entry mismatch.
  func.func private @cmp(%buf: !llvm.ptr, %n: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %ib = arith.muli %n, %c4 : i64
    %a = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
    %ka = func.call @js_index(%buf, %n, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %kb = func.call @js_index_scalar(%buf, %n, %b) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %ka, %kb, %code) : (i64, i64, i64, i64) -> i64
    %bytes = arith.muli %kb, %c4 : i64
    %same = func.call @t_memeq(%a, %b, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %code2 = arith.addi %code, %c2 : i64
    %r2 = func.call @t_expect(%r1, %same, %code2) : (i64, i1, i64) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %r2 : i64
  }

  func.func @test_jsontok_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %n1 = arith.constant 2097189 : i64
    %n2 = arith.constant 2097157 : i64
    %buf = llvm.call @alloc(%n1) : (i64) -> !llvm.ptr
    %s1 = arith.constant 31415926 : i64
    func.call @gen_json(%buf, %n1, %s1) : (!llvm.ptr, i64, i64) -> ()
    %a1 = func.call @cmp(%buf, %n1, %c1) : (!llvm.ptr, i64, i64) -> i64
    %s2 = arith.constant 27182818 : i64
    func.call @t_fill_bytes(%buf, %n2, %s2) : (!llvm.ptr, i64, i64) -> ()
    %al = llvm.mlir.addressof @alpha6 : !llvm.ptr
    scf.for %i = %c0 to %n2 step %c1 : i64 {
      %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %v64 = arith.extui %v : i8 to i64
      %k = arith.remui %v64, %c6 : i64
      %ap = llvm.getelementptr %al[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %ap : !llvm.ptr -> i8
      llvm.store %ch, %q : i8, !llvm.ptr
    }
    %a2 = func.call @cmp(%buf, %n2, %c2) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %z = arith.cmpi eq, %a1, %c0 : i64
    %r = arith.select %z, %a2, %a1 : i64
    return %r : i64
  }

  // ctx = {buf, n, idx}
  func.func private @b_js(%ctx: !llvm.ptr) {
    %b = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %ip = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ix = llvm.load %ip : !llvm.ptr -> !llvm.ptr
    %k = func.call @js_index(%b, %n, %ix) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return
  }

  func.func @test_jsontok_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %lo = arith.constant 65536 : i64
    %top = arith.constant 8388608 : i64
    %buf = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    %ib = arith.muli %top, %c4 : i64
    %ix = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
    %s = arith.constant 99 : i64
    func.call @gen_json(%buf, %top, %s) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %buf, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ip = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ix, %ip : !llvm.ptr, !llvm.ptr
    %f = work.fn_addr @b_js
    %m = llvm.mlir.addressof @n_js : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_serial_ns(%f, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%f, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%m, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%ix) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
