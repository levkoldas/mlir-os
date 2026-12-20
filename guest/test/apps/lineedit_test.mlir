// Line editor tests (apps/lineedit.mlir); the echo goes to a capture
// buffer.
//
//   test_lineedit_edit     insert, cursor left/right (CSI and SS3), insert
//                          in the middle with its redraw, backspace, Ctrl-U,
//                          Ctrl-C, CR LF as one Enter, a 300-byte line, the
//                          65535-byte limit
//   test_lineedit_keys     Ctrl-W, word motion (ESC b, ESC [1;5D), Ctrl-A /
//                          Ctrl-E, ESC [H / [F, forward delete, Tab (3),
//                          le_insert at the cursor
//   test_lineedit_utf8     UTF-8 by grapheme cluster: left over 'x' (1
//                          column), CJK U+6F22 (2 columns: ESC [2D), e +
//                          U+0301 (1); backspace removes x, then the whole
//                          3-byte ideograph, then e with its combining mark;
//                          a broken sequence is dropped; inserting the
//                          ideograph mid-line redraws the tail
//   test_lineedit_history  up/down through history, the empty line past the
//                          newest, repeated lines stored once, the 32-entry
//                          ring dropping the oldest, a 3000-byte entry
//                          recalled and edited
//   test_lineedit_actions  every le_action without echo (the on-screen
//                          editor): cluster and word motion, deletion by
//                          clusters and words, limits, kill, invalid
//                          actions, completion, history, cancel
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  // Captured echo: length then bytes.
  llvm.mlir.global internal @cap_len(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cap_buf(dense<0> : tensor<4096xi8>) {alignment = 8 : i64} : !llvm.array<4096 x i8>

  llvm.mlir.global internal constant @k_abc("abc\00")
  llvm.mlir.global internal constant @k_left("\1B[D\00")
  llvm.mlir.global internal constant @k_right("\1BOC\00")
  llvm.mlir.global internal constant @k_up("\1B[A\00")
  llvm.mlir.global internal constant @k_up3("\1BOA\00")
  llvm.mlir.global internal constant @k_down("\1B[B\00")
  llvm.mlir.global internal constant @k_x("X\00")
  llvm.mlir.global internal constant @k_del("\7F\00")
  llvm.mlir.global internal constant @k_ctlu("\15d\00")
  llvm.mlir.global internal constant @k_zz("zz\00")
  llvm.mlir.global internal constant @k_ctlc("\03\00")
  llvm.mlir.global internal constant @k_one("one\0D\0A\00")
  llvm.mlir.global internal constant @k_two("two\0A\00")
  llvm.mlir.global internal constant @e_x("Xbc\1B[2D\00")
  llvm.mlir.global internal constant @e_del("\1B[1Dc\1B[K\1B[1D\00")
  llvm.mlir.global internal constant @k_words("foo bar baz\17\1Bb\01X\05\1B[1;5D\1B[3~\00")
  llvm.mlir.global internal constant @s_words("Xfoo ar \00")
  llvm.mlir.global internal constant @s_zz("zz\00")
  llvm.mlir.global internal constant @s_words2("Xfoo zzar \00")
  llvm.mlir.global internal constant @k_home("\1B[H\00")
  llvm.mlir.global internal constant @k_end("\1B[F\00")
  llvm.mlir.global internal constant @k_tab("\09\00")
  llvm.mlir.global internal constant @k_utf("e\CC\81\E6\BC\A2x\00")
  llvm.mlir.global internal constant @e_l1("\1B[1D\00")
  llvm.mlir.global internal constant @e_l2("\1B[2D\00")
  llvm.mlir.global internal constant @k_broken("\E6a\00")
  llvm.mlir.global internal constant @s_a("a\00")
  llvm.mlir.global internal constant @k_ab("\15ab\1B[D\00")
  llvm.mlir.global internal constant @k_han("\E6\BC\A2\00")
  llvm.mlir.global internal constant @e_han("\E6\BC\A2b\1B[1D\00")
  llvm.mlir.global internal constant @k_ctle("\05\00")
  llvm.mlir.global internal constant @e_ctlc("^C\0A\00")
  llvm.mlir.global internal constant @s_aXbc("aXbc\00")
  llvm.mlir.global internal constant @s_aXc("aXc\00")
  llvm.mlir.global internal constant @s_d("d\00")
  llvm.mlir.global internal constant @s_one("one\00")
  llvm.mlir.global internal constant @s_two("two\00")
  llvm.mlir.global internal constant @s_l("l\00")
  llvm.mlir.global internal constant @a_text("xe\CC\81\E6\BC\A2 foo bar\00")
  llvm.mlir.global internal constant @a_s1("xe\CC\81\E6\BC\A2 foo br\00")
  llvm.mlir.global internal constant @a_s2("x\E6\BC\A2 foo br\00")
  llvm.mlir.global internal constant @a_s3("x foo br\00")
  llvm.mlir.global internal constant @a_s4("x foo \00")
  llvm.mlir.global internal constant @a_s5("x \00")
  llvm.mlir.global internal constant @a_ab("ab\00")
  llvm.mlir.global internal constant @a_empty("\00")

  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @le_create(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @le_destroy(!llvm.ptr)
  llvm.func @le_feed(!llvm.ptr, i64) -> i64
  llvm.func @le_line(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @le_reset(!llvm.ptr)
  llvm.func @le_history(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @le_hist_add(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @le_insert(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @le_cursor(!llvm.ptr) -> i64
  llvm.func @le_len(!llvm.ptr) -> i64
  llvm.func @le_action(!llvm.ptr, i64) -> i64
  llvm.func @le_text(!llvm.ptr) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  func.func private @sink(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %lg = llvm.mlir.addressof @cap_len : !llvm.ptr
    %bg = llvm.mlir.addressof @cap_buf : !llvm.ptr
    %len = llvm.load %lg : !llvm.ptr -> i64
    %cap = arith.constant 4096 : i64
    %room = arith.subi %cap, %len : i64
    %k = arith.minui %n, %room : i64
    %dst = llvm.getelementptr %bg[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%dst, %p, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %l2 = arith.addi %len, %k : i64
    llvm.store %l2, %lg : i64, !llvm.ptr
    return
  }

  func.func private @cap_reset() {
    %c0 = arith.constant 0 : i64
    %lg = llvm.mlir.addressof @cap_len : !llvm.ptr
    llvm.store %c0, %lg : i64, !llvm.ptr
    return
  }

  // The captured echo equals s.
  func.func private @cap_is(%s: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %lg = llvm.mlir.addressof @cap_len : !llvm.ptr
    %bg = llvm.mlir.addressof @cap_buf : !llvm.ptr
    %len = llvm.load %lg : !llvm.ptr -> i64
    %sl = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %same = arith.cmpi eq, %len, %sl : i64
    %r = scf.if %same -> (i1) {
      %c = llvm.call @memcmp(%bg, %s, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func private @make() -> !llvm.ptr {
    %fp = work.fn_addr @sink
    %z = llvm.mlir.zero : !llvm.ptr
    %le = llvm.call @le_create(%fp, %z) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    return %le : !llvm.ptr
  }

  // Feeds every byte of s; returns the last le_feed result.
  func.func private @feed(%le: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%last = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %w = arith.extui %b : i8 to i64
      %v = llvm.call @le_feed(%le, %w) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The current line equals s.
  func.func private @line_is(%le: !llvm.ptr, %s: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i64
    %c512 = arith.constant 512 : i64
    %buf = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @le_line(%le, %buf, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sl = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %same = arith.cmpi eq, %n, %sl : i64
    %r = scf.if %same -> (i1) {
      %c = llvm.call @memcmp(%buf, %s, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // What the shell does with a completed line: take it, reset, remember it.
  func.func private @commit(%le: !llvm.ptr) {
    %n = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %c1 = arith.constant 1 : i64
    %cap = arith.maxui %n, %c1 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %k = llvm.call @le_line(%le, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @le_reset(%le) : (!llvm.ptr) -> ()
    %a = llvm.call @le_hist_add(%le, %buf, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return
  }

  // History entry k equals s.
  func.func private @hist_is(%le: !llvm.ptr, %k: i64, %s: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @le_history(%le, %k, %buf, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sl = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %same = arith.cmpi eq, %n, %sl : i64
    %r = scf.if %same -> (i1) {
      %c = llvm.call @memcmp(%buf, %s, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @test_lineedit_edit() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %le = func.call @make() : () -> !llvm.ptr
    %abc = llvm.mlir.addressof @k_abc : !llvm.ptr
    %left = llvm.mlir.addressof @k_left : !llvm.ptr
    %right = llvm.mlir.addressof @k_right : !llvm.ptr
    %x = llvm.mlir.addressof @k_x : !llvm.ptr
    %del = llvm.mlir.addressof @k_del : !llvm.ptr
    // "abc", left, left, "X": aXbc, echo of X redraws "bc" and moves back.
    %r0 = func.call @feed(%le, %abc) : (!llvm.ptr, !llvm.ptr) -> i64
    %r1 = func.call @feed(%le, %left) : (!llvm.ptr, !llvm.ptr) -> i64
    %r2 = func.call @feed(%le, %left) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @cap_reset() : () -> ()
    %r3 = func.call @feed(%le, %x) : (!llvm.ptr, !llvm.ptr) -> i64
    %ex = llvm.mlir.addressof @e_x : !llvm.ptr
    %ok1 = func.call @cap_is(%ex) : (!llvm.ptr) -> i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %saxbc = llvm.mlir.addressof @s_aXbc : !llvm.ptr
    %ok2 = func.call @line_is(%le, %saxbc) : (!llvm.ptr, !llvm.ptr) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // right (SS3 form), backspace: removes 'b' -> aXc; echo "\b" "c " back 2.
    %r4 = func.call @feed(%le, %right) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @cap_reset() : () -> ()
    %r5 = func.call @feed(%le, %del) : (!llvm.ptr, !llvm.ptr) -> i64
    %edel = llvm.mlir.addressof @e_del : !llvm.ptr
    %ok3 = func.call @cap_is(%edel) : (!llvm.ptr) -> i1
    %c3 = arith.constant 3 : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %saxc = llvm.mlir.addressof @s_aXc : !llvm.ptr
    %ok4 = func.call @line_is(%le, %saxc) : (!llvm.ptr, !llvm.ptr) -> i1
    %c4 = arith.constant 4 : i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    // Ctrl-U then "d": the line is "d".
    %ku = llvm.mlir.addressof @k_ctlu : !llvm.ptr
    %r6 = func.call @feed(%le, %ku) : (!llvm.ptr, !llvm.ptr) -> i64
    %sd = llvm.mlir.addressof @s_d : !llvm.ptr
    %ok5 = func.call @line_is(%le, %sd) : (!llvm.ptr, !llvm.ptr) -> i1
    %c5 = arith.constant 5 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // Ctrl-C cancels: result 2, echo "^C\n", empty line.
    %kzz = llvm.mlir.addressof @k_zz : !llvm.ptr
    %rz = func.call @feed(%le, %kzz) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @cap_reset() : () -> ()
    %kc = llvm.mlir.addressof @k_ctlc : !llvm.ptr
    %r7 = func.call @feed(%le, %kc) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok6r = arith.cmpi eq, %r7, %c2 : i64
    %ectlc = llvm.mlir.addressof @e_ctlc : !llvm.ptr
    %echo = func.call @cap_is(%ectlc) : (!llvm.ptr) -> i1
    %ok6a = arith.andi %ok6r, %echo : i1
    %c128 = arith.constant 128 : i64
    %tmp = llvm.alloca %c128 x i8 : (i64) -> !llvm.ptr
    %n0 = llvm.call @le_line(%le, %tmp, %c128) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %empty = arith.cmpi eq, %n0, %c0 : i64
    %ok6b = arith.andi %ok6a, %empty : i1
    %c6 = arith.constant 6 : i64
    %e6 = func.call @t_expect(%e5, %ok6b, %c6) : (i64, i1, i64) -> i64
    // "one\r\n": Enter at CR (1), the LF is swallowed (0).
    %kone = llvm.mlir.addressof @k_one : !llvm.ptr
    %r8 = func.call @feed(%le, %kone) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok7a = arith.cmpi eq, %r8, %c0 : i64
    %sone = llvm.mlir.addressof @s_one : !llvm.ptr
    %ok7b = func.call @line_is(%le, %sone) : (!llvm.ptr, !llvm.ptr) -> i1
    %ok7 = arith.andi %ok7a, %ok7b : i1
    %c7 = arith.constant 7 : i64
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    llvm.call @le_reset(%le) : (!llvm.ptr) -> ()
    // 300 bytes fit (past the old 255-byte limit) ...
    %ca = arith.constant 97 : i64
    %c300 = arith.constant 300 : i64
    scf.for %i = %c0 to %c300 step %c1 : i64 {
      %v = llvm.call @le_feed(%le, %ca) : (!llvm.ptr, i64) -> i64
    }
    %c512 = arith.constant 512 : i64
    %big = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %nb = llvm.call @le_line(%le, %big, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok8 = arith.cmpi eq, %nb, %c300 : i64
    %c8 = arith.constant 8 : i64
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    // ... and the line stops at 65535 bytes.
    %c70000 = arith.constant 70000 : i64
    %c300b = arith.constant 300 : i64
    scf.for %i = %c300b to %c70000 step %c1 : i64 {
      %v = llvm.call @le_feed(%le, %ca) : (!llvm.ptr, i64) -> i64
    }
    %nmax = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %c65535 = arith.constant 65535 : i64
    %ok9 = arith.cmpi eq, %nmax, %c65535 : i64
    %c9 = arith.constant 9 : i64
    %e9 = func.call @t_expect(%e8, %ok9, %c9) : (i64, i1, i64) -> i64
    llvm.call @le_destroy(%le) : (!llvm.ptr) -> ()
    return %e9 : i64
  }

  func.func @test_lineedit_keys() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %le = func.call @make() : () -> !llvm.ptr
    // "foo bar baz", Ctrl-W ("foo bar "), ESC b (4), Ctrl-A (0), "X",
    // Ctrl-E (9), ESC [1;5D (5, the start of "bar"), ESC [3~ deletes 'b'.
    %kw = llvm.mlir.addressof @k_words : !llvm.ptr
    %r0 = func.call @feed(%le, %kw) : (!llvm.ptr, !llvm.ptr) -> i64
    %sw = llvm.mlir.addressof @s_words : !llvm.ptr
    %ok1a = func.call @line_is(%le, %sw) : (!llvm.ptr, !llvm.ptr) -> i1
    %cur1 = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
    %ok1b = arith.cmpi eq, %cur1, %c5 : i64
    %ok1 = arith.andi %ok1a, %ok1b : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %kt = llvm.mlir.addressof @k_tab : !llvm.ptr
    %r1 = func.call @feed(%le, %kt) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok2 = arith.cmpi eq, %r1, %c3 : i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %zz = llvm.mlir.addressof @s_zz : !llvm.ptr
    %ri = llvm.call @le_insert(%le, %zz, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sw2 = llvm.mlir.addressof @s_words2 : !llvm.ptr
    %ok3a = func.call @line_is(%le, %sw2) : (!llvm.ptr, !llvm.ptr) -> i1
    %cur2 = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
    %ok3b = arith.cmpi eq, %cur2, %c7 : i64
    %ok3c = arith.cmpi eq, %ri, %c0 : i64
    %ok3d = arith.andi %ok3a, %ok3b : i1
    %ok3 = arith.andi %ok3d, %ok3c : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %kh = llvm.mlir.addressof @k_home : !llvm.ptr
    %r2 = func.call @feed(%le, %kh) : (!llvm.ptr, !llvm.ptr) -> i64
    %cur3 = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
    %ke = llvm.mlir.addressof @k_end : !llvm.ptr
    %r3 = func.call @feed(%le, %ke) : (!llvm.ptr, !llvm.ptr) -> i64
    %cur4 = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
    %ok4a = arith.cmpi eq, %cur3, %c0 : i64
    %ok4b = arith.cmpi eq, %cur4, %c10 : i64
    %ok4 = arith.andi %ok4a, %ok4b : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    llvm.call @le_destroy(%le) : (!llvm.ptr) -> ()
    return %e4 : i64
  }

  func.func @test_lineedit_utf8() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %del = arith.constant 127 : i64
    %le = func.call @make() : () -> !llvm.ptr
    %ku = llvm.mlir.addressof @k_utf : !llvm.ptr
    %r0 = func.call @feed(%le, %ku) : (!llvm.ptr, !llvm.ptr) -> i64
    %n0 = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %ok0 = arith.cmpi eq, %n0, %c7 : i64
    %e0 = func.call @t_expect(%c0, %ok0, %c1) : (i64, i1, i64) -> i64
    %left = llvm.mlir.addressof @k_left : !llvm.ptr
    %l1 = llvm.mlir.addressof @e_l1 : !llvm.ptr
    %l2 = llvm.mlir.addressof @e_l2 : !llvm.ptr
    func.call @cap_reset() : () -> ()
    %a = func.call @feed(%le, %left) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok1 = func.call @cap_is(%l1) : (!llvm.ptr) -> i1
    func.call @cap_reset() : () -> ()
    %b = func.call @feed(%le, %left) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok2 = func.call @cap_is(%l2) : (!llvm.ptr) -> i1
    func.call @cap_reset() : () -> ()
    %c = func.call @feed(%le, %left) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok3a = func.call @cap_is(%l1) : (!llvm.ptr) -> i1
    %cur = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
    %ok3b = arith.cmpi eq, %cur, %c0 : i64
    %ok12 = arith.andi %ok1, %ok2 : i1
    %ok3 = arith.andi %ok3a, %ok3b : i1
    %okm = arith.andi %ok12, %ok3 : i1
    %e1 = func.call @t_expect(%e0, %okm, %c2) : (i64, i1, i64) -> i64
    // End, then backspace by clusters: 7 -> 6 -> 3 -> 0 bytes.
    %ke = llvm.mlir.addressof @k_ctle : !llvm.ptr
    %d = func.call @feed(%le, %ke) : (!llvm.ptr, !llvm.ptr) -> i64
    %x1 = llvm.call @le_feed(%le, %del) : (!llvm.ptr, i64) -> i64
    %m1 = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %x2 = llvm.call @le_feed(%le, %del) : (!llvm.ptr, i64) -> i64
    %m2 = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %x3 = llvm.call @le_feed(%le, %del) : (!llvm.ptr, i64) -> i64
    %m3 = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %b1 = arith.cmpi eq, %m1, %c6 : i64
    %b2 = arith.cmpi eq, %m2, %c3 : i64
    %b3 = arith.cmpi eq, %m3, %c0 : i64
    %b12 = arith.andi %b1, %b2 : i1
    %okb = arith.andi %b12, %b3 : i1
    %e2 = func.call @t_expect(%e1, %okb, %c3) : (i64, i1, i64) -> i64
    %kb = llvm.mlir.addressof @k_broken : !llvm.ptr
    %f = func.call @feed(%le, %kb) : (!llvm.ptr, !llvm.ptr) -> i64
    %sa = llvm.mlir.addressof @s_a : !llvm.ptr
    %ok4 = func.call @line_is(%le, %sa) : (!llvm.ptr, !llvm.ptr) -> i1
    %e3 = func.call @t_expect(%e2, %ok4, %c4) : (i64, i1, i64) -> i64
    // "ab", left, the ideograph: echo "漢b" and one column back.
    %kab = llvm.mlir.addressof @k_ab : !llvm.ptr
    %g = func.call @feed(%le, %kab) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @cap_reset() : () -> ()
    %kh = llvm.mlir.addressof @k_han : !llvm.ptr
    %h = func.call @feed(%le, %kh) : (!llvm.ptr, !llvm.ptr) -> i64
    %eh = llvm.mlir.addressof @e_han : !llvm.ptr
    %ok5 = func.call @cap_is(%eh) : (!llvm.ptr) -> i1
    %e4 = func.call @t_expect(%e3, %ok5, %c5) : (i64, i1, i64) -> i64
    llvm.call @le_destroy(%le) : (!llvm.ptr) -> ()
    return %e4 : i64
  }

  func.func @test_lineedit_history() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %le = func.call @make() : () -> !llvm.ptr
    %kone = llvm.mlir.addressof @k_one : !llvm.ptr
    %ktwo = llvm.mlir.addressof @k_two : !llvm.ptr
    %up = llvm.mlir.addressof @k_up : !llvm.ptr
    %up3 = llvm.mlir.addressof @k_up3 : !llvm.ptr
    %down = llvm.mlir.addressof @k_down : !llvm.ptr
    %sone = llvm.mlir.addressof @s_one : !llvm.ptr
    %stwo = llvm.mlir.addressof @s_two : !llvm.ptr
    %r0 = func.call @feed(%le, %kone) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @commit(%le) : (!llvm.ptr) -> ()
    %r1 = func.call @feed(%le, %ktwo) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok0 = arith.cmpi eq, %r1, %c1 : i64
    %e0 = func.call @t_expect(%c0, %ok0, %c1) : (i64, i1, i64) -> i64
    func.call @commit(%le) : (!llvm.ptr) -> ()
    %a = func.call @feed(%le, %up) : (!llvm.ptr, !llvm.ptr) -> i64
    %b1 = func.call @line_is(%le, %stwo) : (!llvm.ptr, !llvm.ptr) -> i1
    %e1 = func.call @t_expect(%e0, %b1, %c2) : (i64, i1, i64) -> i64
    %b = func.call @feed(%le, %up3) : (!llvm.ptr, !llvm.ptr) -> i64
    %b2 = func.call @line_is(%le, %sone) : (!llvm.ptr, !llvm.ptr) -> i1
    %e2 = func.call @t_expect(%e1, %b2, %c3) : (i64, i1, i64) -> i64
    %c = func.call @feed(%le, %up) : (!llvm.ptr, !llvm.ptr) -> i64
    %b3 = func.call @line_is(%le, %sone) : (!llvm.ptr, !llvm.ptr) -> i1
    %c4 = arith.constant 4 : i64
    %e3 = func.call @t_expect(%e2, %b3, %c4) : (i64, i1, i64) -> i64
    %d = func.call @feed(%le, %down) : (!llvm.ptr, !llvm.ptr) -> i64
    %b4 = func.call @line_is(%le, %stwo) : (!llvm.ptr, !llvm.ptr) -> i1
    %c5 = arith.constant 5 : i64
    %e4 = func.call @t_expect(%e3, %b4, %c5) : (i64, i1, i64) -> i64
    %e = func.call @feed(%le, %down) : (!llvm.ptr, !llvm.ptr) -> i64
    %c128 = arith.constant 128 : i64
    %tmp = llvm.alloca %c128 x i8 : (i64) -> !llvm.ptr
    %n0 = llvm.call @le_line(%le, %tmp, %c128) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %b5 = arith.cmpi eq, %n0, %c0 : i64
    %c6 = arith.constant 6 : i64
    %e5 = func.call @t_expect(%e4, %b5, %c6) : (i64, i1, i64) -> i64
    // Recall "two" and enter it again: not stored twice.
    %f = func.call @feed(%le, %up) : (!llvm.ptr, !llvm.ptr) -> i64
    %cr = arith.constant 13 : i64
    %g = llvm.call @le_feed(%le, %cr) : (!llvm.ptr, i64) -> i64
    func.call @commit(%le) : (!llvm.ptr) -> ()
    %h0 = func.call @hist_is(%le, %c0, %stwo) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %h1 = func.call @hist_is(%le, %c1, %sone) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %nh = llvm.call @le_history(%le, %c2, %tmp, %c128) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %cm1 = arith.constant -1 : i64
    %h2 = arith.cmpi eq, %nh, %cm1 : i64
    %h01 = arith.andi %h0, %h1 : i1
    %b6 = arith.andi %h01, %h2 : i1
    %c7 = arith.constant 7 : i64
    %e6 = func.call @t_expect(%e5, %b6, %c7) : (i64, i1, i64) -> i64
    // 40 more lines "l" + 'A'+k: the ring keeps the newest 32.
    %sl = llvm.mlir.addressof @s_l : !llvm.ptr
    %c40 = arith.constant 40 : i64
    %c65 = arith.constant 65 : i64
    %ll = arith.constant 108 : i64
    scf.for %k = %c0 to %c40 step %c1 : i64 {
      %x = llvm.call @le_feed(%le, %ll) : (!llvm.ptr, i64) -> i64
      %ch = arith.addi %c65, %k : i64
      %y = llvm.call @le_feed(%le, %ch) : (!llvm.ptr, i64) -> i64
      %z = llvm.call @le_feed(%le, %cr) : (!llvm.ptr, i64) -> i64
      func.call @commit(%le) : (!llvm.ptr) -> ()
    }
    %n31 = arith.constant 31 : i64
    %n32 = arith.constant 32 : i64
    %q0 = llvm.call @le_history(%le, %c0, %tmp, %c128) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q0b = llvm.getelementptr %tmp[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %q0c = llvm.load %q0b : !llvm.ptr -> i8
    %newest = arith.constant 104 : i8
    %ok0n = arith.cmpi eq, %q0, %c2 : i64
    %ok0c = arith.cmpi eq, %q0c, %newest : i8
    %q31 = llvm.call @le_history(%le, %n31, %tmp, %c128) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q31c = llvm.load %q0b : !llvm.ptr -> i8
    %oldest = arith.constant 73 : i8
    %ok31n = arith.cmpi eq, %q31, %c2 : i64
    %ok31c = arith.cmpi eq, %q31c, %oldest : i8
    %q32 = llvm.call @le_history(%le, %n32, %tmp, %c128) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok32 = arith.cmpi eq, %q32, %cm1 : i64
    %t0 = arith.andi %ok0n, %ok0c : i1
    %t1 = arith.andi %t0, %ok31n : i1
    %t2 = arith.andi %t1, %ok31c : i1
    %b7 = arith.andi %t2, %ok32 : i1
    %c8 = arith.constant 8 : i64
    %e7 = func.call @t_expect(%e6, %b7, %c8) : (i64, i1, i64) -> i64
    // A 3000-byte entry: recalled whole (by reference), then edited.
    %c3000 = arith.constant 3000 : i64
    %ca = arith.constant 97 : i64
    scf.for %i = %c0 to %c3000 step %c1 : i64 {
      %v = llvm.call @le_feed(%le, %ca) : (!llvm.ptr, i64) -> i64
    }
    %ent = llvm.call @le_feed(%le, %cr) : (!llvm.ptr, i64) -> i64
    func.call @commit(%le) : (!llvm.ptr) -> ()
    %u = func.call @feed(%le, %up) : (!llvm.ptr, !llvm.ptr) -> i64
    %bs = arith.constant 127 : i64
    %u2 = llvm.call @le_feed(%le, %bs) : (!llvm.ptr, i64) -> i64
    %nl = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %c2999 = arith.constant 2999 : i64
    %b8a = arith.cmpi eq, %nl, %c2999 : i64
    %c4096 = arith.constant 4096 : i64
    %hb = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %hn = llvm.call @le_history(%le, %c0, %hb, %c4096) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%hb) : (!llvm.ptr) -> ()
    %b8b = arith.cmpi eq, %hn, %c3000 : i64
    %b8 = arith.andi %b8a, %b8b : i1
    %c9 = arith.constant 9 : i64
    %e8 = func.call @t_expect(%e7, %b8, %c9) : (i64, i1, i64) -> i64
    llvm.call @le_destroy(%le) : (!llvm.ptr) -> ()
    return %e8 : i64
  }

  // le_action(le, a) returns want and leaves the cursor at cur.
  func.func private @act_is(%le: !llvm.ptr, %a: i64, %want: i64, %cur: i64) -> i1 {
    %r = llvm.call @le_action(%le, %a) : (!llvm.ptr, i64) -> i64
    %c = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
    %k0 = arith.cmpi eq, %r, %want : i64
    %k1 = arith.cmpi eq, %c, %cur : i64
    %k = arith.andi %k0, %k1 : i1
    return %k : i1
  }

  // le_text holds exactly s (le_len bytes).
  func.func private @text_is(%le: !llvm.ptr, %s: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %n = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %sl = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %same = arith.cmpi eq, %n, %sl : i64
    %r = scf.if %same -> (i1) {
      %p = llvm.call @le_text(%le) : (!llvm.ptr) -> !llvm.ptr
      %c = llvm.call @memcmp(%p, %s, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Inserts the C string s at the cursor.
  func.func private @put(%le: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = llvm.call @le_insert(%le, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Every le_action on an editor without echo (the on-screen shell's
  // case), on "x" "e" U+0301 U+6F22 " foo bar" (15 bytes): home; right over
  // x, the e with its combining mark, the ideograph (1, 4, 7); end; word
  // left to bar, foo, the ideograph, "xé" (12, 8, 4, 0); word right (4,
  // 7, 11, 15); left, backspace (removes a); delete at 1 removes the whole
  // e + U+0301; backspace after the ideograph removes its 3 bytes; delete
  // word back twice ("x foo br" -> "x foo " -> "x "); delete, right at the
  // end and left, backspace at the start do nothing; kill line; actions 0
  // and 16 are -EINVAL; complete is 3; history: "one", "two" submitted
  // (1) and kept, prev, prev, prev past the oldest stays, next, next to
  // the empty line, next stays; cancel (2) empties the line and leaves
  // browsing, so prev shows the newest again.
  func.func @test_lineedit_actions() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %left = layout.constant @LE_LEFT
    %right = layout.constant @LE_RIGHT
    %wleft = layout.constant @LE_WORD_LEFT
    %wright = layout.constant @LE_WORD_RIGHT
    %home = layout.constant @LE_HOME
    %end = layout.constant @LE_END
    %bs = layout.constant @LE_BACKSPACE
    %del = layout.constant @LE_DELETE
    %wdel = layout.constant @LE_DELETE_WORD_BACK
    %kill = layout.constant @LE_KILL_LINE
    %prev = layout.constant @LE_HIST_PREV
    %next = layout.constant @LE_HIST_NEXT
    %submit = layout.constant @LE_SUBMIT
    %cancel = layout.constant @LE_CANCEL
    %complete = layout.constant @LE_COMPLETE
    %null = llvm.mlir.zero : !llvm.ptr
    %le = llvm.call @le_create(%null, %null) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %txt = llvm.mlir.addressof @a_text : !llvm.ptr
    %i0 = func.call @put(%le, %txt) : (!llvm.ptr, !llvm.ptr) -> i64
    %t0 = func.call @text_is(%le, %txt) : (!llvm.ptr, !llvm.ptr) -> i1
    %i0ok = arith.cmpi eq, %i0, %c0 : i64
    %t0ok = arith.andi %t0, %i0ok : i1
    %e1 = func.call @t_expect(%c0, %t0ok, %c1) : (i64, i1, i64) -> i64
    // Cluster motion.
    %m0 = func.call @act_is(%le, %home, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %m1 = func.call @act_is(%le, %right, %c0, %c1) : (!llvm.ptr, i64, i64, i64) -> i1
    %m2 = func.call @act_is(%le, %right, %c0, %c4) : (!llvm.ptr, i64, i64, i64) -> i1
    %m3 = func.call @act_is(%le, %right, %c0, %c7) : (!llvm.ptr, i64, i64, i64) -> i1
    %m01 = arith.andi %m0, %m1 : i1
    %m23 = arith.andi %m2, %m3 : i1
    %mm = arith.andi %m01, %m23 : i1
    %e2 = func.call @t_expect(%e1, %mm, %c2) : (i64, i1, i64) -> i64
    // Word motion.
    %w0 = func.call @act_is(%le, %end, %c0, %c15) : (!llvm.ptr, i64, i64, i64) -> i1
    %w1 = func.call @act_is(%le, %wleft, %c0, %c12) : (!llvm.ptr, i64, i64, i64) -> i1
    %w2 = func.call @act_is(%le, %wleft, %c0, %c8) : (!llvm.ptr, i64, i64, i64) -> i1
    %w3 = func.call @act_is(%le, %wleft, %c0, %c4) : (!llvm.ptr, i64, i64, i64) -> i1
    %w4 = func.call @act_is(%le, %wleft, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %w5 = func.call @act_is(%le, %wright, %c0, %c4) : (!llvm.ptr, i64, i64, i64) -> i1
    %w6 = func.call @act_is(%le, %wright, %c0, %c7) : (!llvm.ptr, i64, i64, i64) -> i1
    %w7 = func.call @act_is(%le, %wright, %c0, %c11) : (!llvm.ptr, i64, i64, i64) -> i1
    %w8 = func.call @act_is(%le, %wright, %c0, %c15) : (!llvm.ptr, i64, i64, i64) -> i1
    %w01 = arith.andi %w0, %w1 : i1
    %w23 = arith.andi %w2, %w3 : i1
    %w45 = arith.andi %w4, %w5 : i1
    %w67 = arith.andi %w6, %w7 : i1
    %wa = arith.andi %w01, %w23 : i1
    %wb = arith.andi %w45, %w67 : i1
    %wc = arith.andi %wa, %wb : i1
    %ww = arith.andi %wc, %w8 : i1
    %e3 = func.call @t_expect(%e2, %ww, %c3) : (i64, i1, i64) -> i64
    // Deletion by clusters.
    %d0 = func.call @act_is(%le, %left, %c0, %c14) : (!llvm.ptr, i64, i64, i64) -> i1
    %d1 = func.call @act_is(%le, %bs, %c0, %c13) : (!llvm.ptr, i64, i64, i64) -> i1
    %s1 = llvm.mlir.addressof @a_s1 : !llvm.ptr
    %d2 = func.call @text_is(%le, %s1) : (!llvm.ptr, !llvm.ptr) -> i1
    %d3 = func.call @act_is(%le, %home, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %d4 = func.call @act_is(%le, %right, %c0, %c1) : (!llvm.ptr, i64, i64, i64) -> i1
    %d5 = func.call @act_is(%le, %del, %c0, %c1) : (!llvm.ptr, i64, i64, i64) -> i1
    %s2 = llvm.mlir.addressof @a_s2 : !llvm.ptr
    %d6 = func.call @text_is(%le, %s2) : (!llvm.ptr, !llvm.ptr) -> i1
    %d7 = func.call @act_is(%le, %right, %c0, %c4) : (!llvm.ptr, i64, i64, i64) -> i1
    %d8 = func.call @act_is(%le, %bs, %c0, %c1) : (!llvm.ptr, i64, i64, i64) -> i1
    %s3 = llvm.mlir.addressof @a_s3 : !llvm.ptr
    %d9 = func.call @text_is(%le, %s3) : (!llvm.ptr, !llvm.ptr) -> i1
    %d01 = arith.andi %d0, %d1 : i1
    %d23 = arith.andi %d2, %d3 : i1
    %d45 = arith.andi %d4, %d5 : i1
    %d67 = arith.andi %d6, %d7 : i1
    %d89 = arith.andi %d8, %d9 : i1
    %da = arith.andi %d01, %d23 : i1
    %db = arith.andi %d45, %d67 : i1
    %dc = arith.andi %da, %db : i1
    %dd = arith.andi %dc, %d89 : i1
    %e4 = func.call @t_expect(%e3, %dd, %c4) : (i64, i1, i64) -> i64
    // Word deletion.
    %x0 = func.call @act_is(%le, %end, %c0, %c8) : (!llvm.ptr, i64, i64, i64) -> i1
    %x1 = func.call @act_is(%le, %wdel, %c0, %c6) : (!llvm.ptr, i64, i64, i64) -> i1
    %s4 = llvm.mlir.addressof @a_s4 : !llvm.ptr
    %x2 = func.call @text_is(%le, %s4) : (!llvm.ptr, !llvm.ptr) -> i1
    %x3 = func.call @act_is(%le, %wdel, %c0, %c2) : (!llvm.ptr, i64, i64, i64) -> i1
    %s5 = llvm.mlir.addressof @a_s5 : !llvm.ptr
    %x4 = func.call @text_is(%le, %s5) : (!llvm.ptr, !llvm.ptr) -> i1
    %x01 = arith.andi %x0, %x1 : i1
    %x23 = arith.andi %x2, %x3 : i1
    %xa = arith.andi %x01, %x23 : i1
    %xx = arith.andi %xa, %x4 : i1
    %c5 = arith.constant 5 : i64
    %e5 = func.call @t_expect(%e4, %xx, %c5) : (i64, i1, i64) -> i64
    // Limits: nothing to do.
    %y0 = func.call @act_is(%le, %del, %c0, %c2) : (!llvm.ptr, i64, i64, i64) -> i1
    %y1 = func.call @act_is(%le, %right, %c0, %c2) : (!llvm.ptr, i64, i64, i64) -> i1
    %y2 = func.call @act_is(%le, %home, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %y3 = func.call @act_is(%le, %left, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %y4 = func.call @act_is(%le, %bs, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %y5 = func.call @text_is(%le, %s5) : (!llvm.ptr, !llvm.ptr) -> i1
    %y01 = arith.andi %y0, %y1 : i1
    %y23 = arith.andi %y2, %y3 : i1
    %y45 = arith.andi %y4, %y5 : i1
    %ya = arith.andi %y01, %y23 : i1
    %yy = arith.andi %ya, %y45 : i1
    %e6 = func.call @t_expect(%e5, %yy, %c6) : (i64, i1, i64) -> i64
    // Kill, invalid actions, completion.
    %k0 = func.call @act_is(%le, %kill, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %kn = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %k1 = arith.cmpi eq, %kn, %c0 : i64
    %k2 = func.call @act_is(%le, %c0, %einval, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %k3 = func.call @act_is(%le, %c16, %einval, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %ab = llvm.mlir.addressof @a_ab : !llvm.ptr
    %ia = func.call @put(%le, %ab) : (!llvm.ptr, !llvm.ptr) -> i64
    %k4 = func.call @act_is(%le, %complete, %c3, %c2) : (!llvm.ptr, i64, i64, i64) -> i1
    %k5 = func.call @text_is(%le, %ab) : (!llvm.ptr, !llvm.ptr) -> i1
    %k01 = arith.andi %k0, %k1 : i1
    %k23 = arith.andi %k2, %k3 : i1
    %k45 = arith.andi %k4, %k5 : i1
    %ka = arith.andi %k01, %k23 : i1
    %kk = arith.andi %ka, %k45 : i1
    %e7 = func.call @t_expect(%e6, %kk, %c7) : (i64, i1, i64) -> i64
    // History.
    %r0 = func.call @act_is(%le, %kill, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %one = llvm.mlir.addressof @s_one : !llvm.ptr
    %two = llvm.mlir.addressof @s_two : !llvm.ptr
    %zz = llvm.mlir.addressof @s_zz : !llvm.ptr
    %empty = llvm.mlir.addressof @a_empty : !llvm.ptr
    %p1 = func.call @put(%le, %one) : (!llvm.ptr, !llvm.ptr) -> i64
    %h0 = func.call @act_is(%le, %submit, %c1, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
    func.call @commit(%le) : (!llvm.ptr) -> ()
    %p2 = func.call @put(%le, %two) : (!llvm.ptr, !llvm.ptr) -> i64
    %h1 = func.call @act_is(%le, %submit, %c1, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
    func.call @commit(%le) : (!llvm.ptr) -> ()
    %h2 = func.call @act_is(%le, %prev, %c0, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
    %h3 = func.call @text_is(%le, %two) : (!llvm.ptr, !llvm.ptr) -> i1
    %h4 = func.call @act_is(%le, %prev, %c0, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
    %h5 = func.call @text_is(%le, %one) : (!llvm.ptr, !llvm.ptr) -> i1
    %h6 = func.call @act_is(%le, %prev, %c0, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
    %h7 = func.call @text_is(%le, %one) : (!llvm.ptr, !llvm.ptr) -> i1
    %h8 = func.call @act_is(%le, %next, %c0, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
    %h9 = func.call @text_is(%le, %two) : (!llvm.ptr, !llvm.ptr) -> i1
    %h10 = func.call @act_is(%le, %next, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %h11 = func.call @text_is(%le, %empty) : (!llvm.ptr, !llvm.ptr) -> i1
    %h12 = func.call @act_is(%le, %next, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %h01 = arith.andi %h0, %h1 : i1
    %h23 = arith.andi %h2, %h3 : i1
    %h45 = arith.andi %h4, %h5 : i1
    %h67 = arith.andi %h6, %h7 : i1
    %h89 = arith.andi %h8, %h9 : i1
    %h1011 = arith.andi %h10, %h11 : i1
    %ha = arith.andi %h01, %h23 : i1
    %hb = arith.andi %h45, %h67 : i1
    %hc = arith.andi %h89, %h1011 : i1
    %hd = arith.andi %ha, %hb : i1
    %he = arith.andi %hc, %h12 : i1
    %hr = arith.andi %hd, %he : i1
    %hh = arith.andi %hr, %r0 : i1
    %e8 = func.call @t_expect(%e7, %hh, %c8) : (i64, i1, i64) -> i64
    // Cancel leaves browsing: prev shows the newest entry.
    %p3 = func.call @act_is(%le, %prev, %c0, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
    %p4 = func.call @put(%le, %zz) : (!llvm.ptr, !llvm.ptr) -> i64
    %n0 = func.call @act_is(%le, %cancel, %c2, %c0) : (!llvm.ptr, i64, i64, i64) -> i1
    %n1 = func.call @text_is(%le, %empty) : (!llvm.ptr, !llvm.ptr) -> i1
    %n2 = func.call @act_is(%le, %prev, %c0, %c3) : (!llvm.ptr, i64, i64, i64) -> i1
    %n3 = func.call @text_is(%le, %two) : (!llvm.ptr, !llvm.ptr) -> i1
    %n01 = arith.andi %n0, %n1 : i1
    %n23 = arith.andi %n2, %n3 : i1
    %nn0 = arith.andi %n01, %n23 : i1
    %nn = arith.andi %nn0, %p3 : i1
    %c9 = arith.constant 9 : i64
    %e9 = func.call @t_expect(%e8, %nn, %c9) : (i64, i1, i64) -> i64
    llvm.call @le_destroy(%le) : (!llvm.ptr) -> ()
    return %e9 : i64
  }
}
