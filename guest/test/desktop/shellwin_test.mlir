// Shell window (desktop/shellwin.mlir).
//   test_shellwin_ring     the scrollback ring and its line index: plain
//                          text (CR dropped, tabs to the next stop), an
//                          open line growing, command lines, job notices
//                          recognised, eviction by lines and by bytes with
//                          the byte ring wrapped, a long line continued at
//                          SHW_LINE_MAX and at a UTF-8 boundary, copies
//                          from an offset, argument errors.
//   test_shellwin_view     the view's recycled slots: only lines in view
//                          laid out, a new line damaging its own bounds
//                          only and an unchanged frame nothing, a long line
//                          wrapped (more rows narrower: a new view lays
//                          out only what it shows), the index evicting
//                          under the view, scrolling back by rows and
//                          following the end again, Ctrl-L's clear.
//   test_shellwin_select   a press and a drag across two lines select from
//                          the first's byte to the second's, shown as the
//                          text commands' selections, copied to the
//                          clipboard as lines joined by a newline.
//   test_shellwin_input    (desktop case) Super + Return over QMP opens the
//                          window; typed "echo hello | wc" and Return make
//                          a block whose output is "1 1 6"; the settled
//                          window is reported and held for the helper's
//                          screendump; "sleep 10" interrupted by Ctrl-C
//                          (QMP) ends in under 10 s with status 130 and a
//                          status line; Up recalls "sleep 10"; closing the
//                          window frees it.
//   test_shellwin_complete a completion stream of 40 candidates: the
//                          first 32 kept, the common prefix and count over
//                          all 40 (the 40th differs early); a candidate
//                          that does not fit after one that does: two,
//                          not one unique; one candidate: unique.
//   test_shellwin_session  (desktop case) windows opened with a line and
//                          closed at once, racing the line's end, freed
//                          every time; a fast line's window shows the
//                          output and its title back to "shell"; Return
//                          pressed twice during "sleep 4" does not answer
//                          a later passwd, which waits at "new password: "
//                          (run with keypad Enter) until Ctrl-C.
// Each test returns 0 or the number of the first failed check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_skip(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @now_ns() -> i64
  llvm.func @shw_ring_init(!llvm.ptr, i64, i64) -> i64
  llvm.func @shw_ring_fini(!llvm.ptr)
  llvm.func @shw_ring_put(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @shw_ring_line(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @shw_ring_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @shw_ring_copy(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @shw_ring_first(!llvm.ptr) -> i64
  llvm.func @shw_ring_end(!llvm.ptr) -> i64
  llvm.func @shw_win_new() -> !llvm.ptr
  llvm.func @shw_win_free(!llvm.ptr)
  llvm.func @shw_win_ring(!llvm.ptr) -> !llvm.ptr
  llvm.func @shw_scroll(!llvm.ptr, i64)
  llvm.func @shw_clear(!llvm.ptr)
  llvm.func @shw_press(!llvm.ptr, i64, i64)
  llvm.func @shw_drag(!llvm.ptr, i64, i64)
  llvm.func @shw_release(!llvm.ptr)
  llvm.func @shw_copy(!llvm.ptr) -> i64
  llvm.func @shw_view_new(!llvm.ptr, i64, i64, i64) -> !llvm.ptr
  llvm.func @shw_view_free(!llvm.ptr)
  llvm.func @shw_view_scene(!llvm.ptr) -> !llvm.ptr
  llvm.func @shw_view_stat(!llvm.ptr, i64, i64) -> i64
  llvm.func @shw_draw(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @scene_take_damage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_text_layout(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @text_layout_caret(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @text_measure(i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @dirty_init(!llvm.ptr, i64, i64)
  llvm.func @dirty_add(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @clip_get(!llvm.ptr, i64) -> i64
  llvm.func @gpu_available() -> i1
  llvm.func @compositor_start() -> i64
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @compositor_layer_state(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desktop_boot() -> i64
  llvm.func @desk_window_close(i64) -> i64
  llvm.func @shellwin_start() -> i64
  llvm.func @shellwin_stat(i64) -> i64
  llvm.func @shellwin_line(i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @shellwin_prompt(!llvm.ptr, i64) -> i64
  llvm.func @shellwin_surface() -> !llvm.ptr
  llvm.func @shellwin_open_line(!llvm.ptr, i64) -> i64
  llvm.func @shw_comp_collect(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pipe_create(i64) -> !llvm.ptr
  llvm.func @pipe_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @pipe_close_write(!llvm.ptr)
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @desk_focused_title(!llvm.ptr, i64) -> i64

  llvm.mlir.global internal constant @s_tab("ab\0D\09c\0A")
  llvm.mlir.global internal constant @x_tab("ab      c")
  llvm.mlir.global internal constant @s_par("par")
  llvm.mlir.global internal constant @s_tial("tial\0A")
  llvm.mlir.global internal constant @x_partial("partial")
  llvm.mlir.global internal constant @s_sleep("sleep 5")
  llvm.mlir.global internal constant @s_notices("[1] Done  sleep 5\0A[2] hi\0A[3] sleep 9 &\0A")
  llvm.mlir.global internal constant @s_xyz("x\0Ay\0Az\0A")
  llvm.mlir.global internal constant @s_hw("hello world")
  llvm.mlir.global internal constant @x_wor("wor")
  llvm.mlir.global internal constant @s_line("line\0A")
  llvm.mlir.global internal constant @s_four("four\0A")
  llvm.mlir.global internal constant @s_l("l\0A")
  llvm.mlir.global internal constant @s_after("after\0A")
  llvm.mlir.global internal constant @s_two("hello world\0Asecond line\0A")
  llvm.mlir.global internal constant @x_sel("world\0Asecond")
  llvm.mlir.global internal constant @s_prompt("r0> ")
  llvm.mlir.global internal constant @s_app_title("shell")
  // test_shellwin_input
  llvm.mlir.global internal constant @msg_nogpu("no virtio-gpu\00")
  llvm.mlir.global internal constant @msg_open("DESKTOP KEYS super_return\0A\00")
  llvm.mlir.global internal constant @msg_type_wc("DESKTOP TYPE echo hello | wc\0A\00")
  llvm.mlir.global internal constant @msg_ret("DESKTOP KEYS ret\0A\00")
  llvm.mlir.global internal constant @msg_type_sleep("DESKTOP TYPE sleep 10\0A\00")
  llvm.mlir.global internal constant @msg_ctrl_c("DESKTOP KEYS ctrl_c\0A\00")
  llvm.mlir.global internal constant @msg_up("DESKTOP KEYS up\0A\00")
  llvm.mlir.global internal constant @msg_held("shellwin: held\0A\00")
  llvm.mlir.global internal constant @tag("shellwin\00")
  llvm.mlir.global internal constant @x_wc_cmd("echo hello | wc")
  llvm.mlir.global internal constant @x_wc_out("1 1 6")
  llvm.mlir.global internal constant @x_sleep("sleep 10")
  llvm.mlir.global internal constant @x_exit130("exit 130")
  // test_shellwin_complete
  llvm.mlir.global internal constant @s_c0x1("0x1")
  llvm.mlir.global internal constant @s_c0x2("0x2")
  llvm.mlir.global internal constant @s_abc("abc")
  // test_shellwin_session
  llvm.mlir.global internal constant @s_echo_x("echo x")
  llvm.mlir.global internal constant @s_echo_hi("echo hi")
  llvm.mlir.global internal constant @x_hi("hi")
  llvm.mlir.global internal constant @s_sleep4("sleep 4")
  llvm.mlir.global internal constant @x_passwd("passwd")
  llvm.mlir.global internal constant @x_newpw("new password: ")
  llvm.mlir.global internal constant @msg_type_passwd("DESKTOP TYPE passwd\0A\00")
  llvm.mlir.global internal constant @msg_kp_enter("DESKTOP KEYS kp_enter\0A\00")

  func.func private @fill(%p: !llvm.ptr, %n: i64, %b: i8) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
    }
    return
  }
  func.func private @at(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  // Line seq of r is kind with the n bytes at x.
  func.func private @line_is(%r: !llvm.ptr, %seq: i64, %kind: i64, %x: !llvm.ptr, %n: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 4096 : i64
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @shw_ring_info(%r, %seq, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %len = llvm.load %lp : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %got = llvm.call @shw_ring_copy(%r, %seq, %c1, %buf, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %c0 = arith.constant 0 : i64
    %all = llvm.call @shw_ring_copy(%r, %seq, %c0, %buf, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ek = arith.cmpi eq, %k, %kind : i64
    %el = arith.cmpi eq, %len, %n : i64
    %ec = arith.cmpi eq, %all, %n : i64
    %n1 = arith.subi %n, %c1 : i64
    %eo = arith.cmpi eq, %got, %n1 : i64
    %eb = func.call @t_memeq(%buf, %x, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %a = arith.andi %ek, %el : i1
    %b = arith.andi %ec, %eo : i1
    %c = arith.andi %a, %b : i1
    %r0 = arith.andi %c, %eb : i1
    return %r0 : i1
  }
  // Every byte of line seq is b and its length n.
  func.func private @line_all(%r: !llvm.ptr, %seq: i64, %b: i8, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 4096 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %got = llvm.call @shw_ring_copy(%r, %seq, %c0, %buf, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %t = arith.constant true
    %ok = scf.for %i = %c0 to %got step %c1 iter_args(%a = %t) -> (i1) : i64 {
      %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %e = arith.cmpi eq, %v, %b : i8
      %a1 = arith.andi %a, %e : i1
      scf.yield %a1 : i1
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %en = arith.cmpi eq, %got, %n : i64
    %r0 = arith.andi %ok, %en : i1
    return %r0 : i1
  }
  func.func private @kind_of(%r: !llvm.ptr, %seq: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @shw_ring_info(%r, %seq, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %k : i64
  }
  func.func private @len_of(%r: !llvm.ptr, %seq: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @shw_ring_info(%r, %seq, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %l = llvm.load %lp : !llvm.ptr -> i64
    return %l : i64
  }
  func.func private @puts_n(%r: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i64 {
    %k = llvm.call @shw_ring_put(%r, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %k : i64
  }

  func.func @test_shellwin_ring() -> i64 attributes {test.pure} {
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
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %n8000 = arith.constant 8000 : i64
    %n2048 = arith.constant 2048 : i64
    %n8192 = arith.constant 8192 : i64
    %ko = layout.constant @SHW_L_OUT
    %kc = layout.constant @SHW_L_CMD
    %kn = layout.constant @SHW_L_NOTICE
    %rsz = layout.size @shw_ring
    %r = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %b0 = llvm.call @shw_ring_init(%r, %n8000, %c8) : (!llvm.ptr, i64, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %b0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %b1 = llvm.call @shw_ring_init(%r, %n2048, %c8) : (!llvm.ptr, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %b1, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %i0 = llvm.call @shw_ring_init(%r, %n8192, %c8) : (!llvm.ptr, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %i0, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // CR dropped, a tab to the next stop of 8.
    %stab = llvm.mlir.addressof @s_tab : !llvm.ptr
    %xtab = llvm.mlir.addressof @x_tab : !llvm.ptr
    %n1 = func.call @puts_n(%r, %stab, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %n1, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %l0 = func.call @line_is(%r, %c0, %ko, %xtab, %c9) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %e5 = func.call @t_expect(%e4, %l0, %c5) : (i64, i1, i64) -> i64
    // An open line grows.
    %spar = llvm.mlir.addressof @s_par : !llvm.ptr
    %stial = llvm.mlir.addressof @s_tial : !llvm.ptr
    %xpart = llvm.mlir.addressof @x_partial : !llvm.ptr
    %n2 = func.call @puts_n(%r, %spar, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %n2, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %end0 = llvm.call @shw_ring_end(%r) : (!llvm.ptr) -> i64
    %e7 = func.call @t_expect_eq(%e6, %end0, %c2, %c7) : (i64, i64, i64, i64) -> i64
    %lpar = func.call @len_of(%r, %c1) : (!llvm.ptr, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %lpar, %c3, %c8) : (i64, i64, i64, i64) -> i64
    %n3 = func.call @puts_n(%r, %stial, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %l1 = func.call @line_is(%r, %c1, %ko, %xpart, %c7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %e9 = func.call @t_expect(%e8, %l1, %c9) : (i64, i1, i64) -> i64
    // A command line; notices.
    %ssl = llvm.mlir.addressof @s_sleep : !llvm.ptr
    %sq = llvm.call @shw_ring_line(%r, %kc, %ssl, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l2 = func.call @line_is(%r, %c2, %kc, %ssl, %c7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %sqok = arith.cmpi eq, %sq, %c2 : i64
    %l2ok = arith.andi %l2, %sqok : i1
    %c10 = arith.constant 10 : i64
    %e10 = func.call @t_expect(%e9, %l2ok, %c10) : (i64, i1, i64) -> i64
    %snot = llvm.mlir.addressof @s_notices : !llvm.ptr
    %nn = llvm.call @strlen(%snot) : (!llvm.ptr) -> i64
    %n4 = func.call @puts_n(%r, %snot, %nn) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %k3 = func.call @kind_of(%r, %c3) : (!llvm.ptr, i64) -> i64
    %k4 = func.call @kind_of(%r, %c4) : (!llvm.ptr, i64) -> i64
    %k5 = func.call @kind_of(%r, %c5) : (!llvm.ptr, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %n4, %c3, %c11) : (i64, i64, i64, i64) -> i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %e12 = func.call @t_expect_eq(%e11, %k3, %kn, %c12) : (i64, i64, i64, i64) -> i64
    %e13 = func.call @t_expect_eq(%e12, %k4, %ko, %c13) : (i64, i64, i64, i64) -> i64
    %e14 = func.call @t_expect_eq(%e13, %k5, %kn, %c14) : (i64, i64, i64, i64) -> i64
    // Eviction by lines: 9 lines in an index of 8.
    %sxyz = llvm.mlir.addressof @s_xyz : !llvm.ptr
    %n5 = func.call @puts_n(%r, %sxyz, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %f0 = llvm.call @shw_ring_first(%r) : (!llvm.ptr) -> i64
    %end1 = llvm.call @shw_ring_end(%r) : (!llvm.ptr) -> i64
    %g0 = func.call @kind_of(%r, %c0) : (!llvm.ptr, i64) -> i64
    %e15 = func.call @t_expect_eq(%e14, %f0, %c1, %c15) : (i64, i64, i64, i64) -> i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %e16 = func.call @t_expect_eq(%e15, %end1, %c9, %c16) : (i64, i64, i64, i64) -> i64
    %e17 = func.call @t_expect_eq(%e16, %g0, %enoent, %c17) : (i64, i64, i64, i64) -> i64
    // Eviction by bytes: six 2000-byte lines in 8192 bytes, the stream
    // past the ring's end.
    %cap = arith.constant 4096 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %n2000 = arith.constant 2000 : i64
    %n2001 = arith.constant 2001 : i64
    %nl = arith.constant 10 : i8
    %la = arith.constant 97 : i8
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %i8 = arith.trunci %i : i64 to i8
      %ch = arith.addi %la, %i8 : i8
      func.call @fill(%buf, %n2000, %ch) : (!llvm.ptr, i64, i8) -> ()
      %q = llvm.getelementptr %buf[%n2000] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %nl, %q : i8, !llvm.ptr
      %k = func.call @puts_n(%r, %buf, %n2001) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    %f1 = llvm.call @shw_ring_first(%r) : (!llvm.ptr) -> i64
    %end2 = llvm.call @shw_ring_end(%r) : (!llvm.ptr) -> i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %e18 = func.call @t_expect_eq(%e17, %end2, %c15, %c18) : (i64, i64, i64, i64) -> i64
    %kept = arith.subi %end2, %f1 : i64
    %k4ok = arith.cmpi eq, %kept, %c4 : i64
    %e19 = func.call @t_expect(%e18, %k4ok, %c19) : (i64, i1, i64) -> i64
    %tail = layout.load %r, @shw_ring::@tail : !llvm.ptr -> i64
    %wrapped = arith.cmpi sgt, %tail, %n8192 : i64
    %e20 = func.call @t_expect(%e19, %wrapped, %c20) : (i64, i1, i64) -> i64
    %okb = scf.for %s = %f1 to %end2 step %c1 iter_args(%a = %wrapped) -> (i1) : i64 {
      %d = arith.subi %s, %c9 : i64
      %d8 = arith.trunci %d : i64 to i8
      %ch = arith.addi %la, %d8 : i8
      %ok = func.call @line_all(%r, %s, %ch, %n2000) : (!llvm.ptr, i64, i8, i64) -> i1
      %a1 = arith.andi %a, %ok : i1
      scf.yield %a1 : i1
    }
    %e21 = func.call @t_expect(%e20, %okb, %c21) : (i64, i1, i64) -> i64
    // A 3000-byte line continues on a new line at SHW_LINE_MAX - 3 (one
    // newline taken).
    %n3000 = arith.constant 3000 : i64
    %n3001 = arith.constant 3001 : i64
    %lq = arith.constant 113 : i8
    func.call @fill(%buf, %n3000, %lq) : (!llvm.ptr, i64, i8) -> ()
    %q3 = llvm.getelementptr %buf[%n3000] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %q3 : i8, !llvm.ptr
    %end3 = llvm.call @shw_ring_end(%r) : (!llvm.ptr) -> i64
    %n6 = func.call @puts_n(%r, %buf, %n3001) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ln0 = func.call @len_of(%r, %end3) : (!llvm.ptr, i64) -> i64
    %e3p1 = arith.addi %end3, %c1 : i64
    %ln1 = func.call @len_of(%r, %e3p1) : (!llvm.ptr, i64) -> i64
    %n2045 = arith.constant 2045 : i64
    %n955 = arith.constant 955 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %e22 = func.call @t_expect_eq(%e21, %ln0, %n2045, %c22) : (i64, i64, i64, i64) -> i64
    %e23 = func.call @t_expect_eq(%e22, %ln1, %n955, %c23) : (i64, i64, i64, i64) -> i64
    %e24 = func.call @t_expect_eq(%e23, %n6, %c1, %c24) : (i64, i64, i64, i64) -> i64
    // At a UTF-8 boundary: 2044 bytes, "é" (2 bytes) then "b" go to
    // 2046 bytes and a line "b".
    %n2044 = arith.constant 2044 : i64
    %n2046 = arith.constant 2046 : i64
    func.call @fill(%buf, %n2044, %la) : (!llvm.ptr, i64, i8) -> ()
    %u0 = arith.constant -61 : i8
    %u1 = arith.constant -87 : i8
    %lb = arith.constant 98 : i8
    %p0 = llvm.getelementptr %buf[%n2044] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %u0, %p0 : i8, !llvm.ptr
    %n2045b = arith.constant 2045 : i64
    %p1 = llvm.getelementptr %buf[%n2045b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %u1, %p1 : i8, !llvm.ptr
    %p2 = llvm.getelementptr %buf[%n2046] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %lb, %p2 : i8, !llvm.ptr
    %n2047 = arith.constant 2047 : i64
    %p3 = llvm.getelementptr %buf[%n2047] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %p3 : i8, !llvm.ptr
    %end4 = llvm.call @shw_ring_end(%r) : (!llvm.ptr) -> i64
    %n7 = func.call @puts_n(%r, %buf, %n2048) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %lu = func.call @len_of(%r, %end4) : (!llvm.ptr, i64) -> i64
    %e4p1 = arith.addi %end4, %c1 : i64
    %lv = func.call @len_of(%r, %e4p1) : (!llvm.ptr, i64) -> i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %e25 = func.call @t_expect_eq(%e24, %lu, %n2046, %c25) : (i64, i64, i64, i64) -> i64
    %e26 = func.call @t_expect_eq(%e25, %lv, %c1, %c26) : (i64, i64, i64, i64) -> i64
    // Copies from an offset; a whole line cut to SHW_LINE_MAX.
    %shw = llvm.mlir.addressof @s_hw : !llvm.ptr
    %xwor = llvm.mlir.addressof @x_wor : !llvm.ptr
    %sqh = llvm.call @shw_ring_line(%r, %ko, %shw, %c11) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %cp = llvm.call @shw_ring_copy(%r, %sqh, %c6, %buf, %c3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %mw = func.call @t_memeq(%buf, %xwor, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c27 = arith.constant 27 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %e27 = func.call @t_expect_eq(%e26, %cp, %c3, %c27) : (i64, i64, i64, i64) -> i64
    %e28 = func.call @t_expect(%e27, %mw, %c28) : (i64, i1, i64) -> i64
    %sqz = llvm.call @shw_ring_line(%r, %ko, %buf, %n3000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %lz = func.call @len_of(%r, %sqz) : (!llvm.ptr, i64) -> i64
    %e29 = func.call @t_expect_eq(%e28, %lz, %n2048, %c29) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @shw_ring_fini(%r) : (!llvm.ptr) -> ()
    return %e29 : i64
  }

  // Damage taken from s is exactly the tiles of command id's bounds.
  func.func private @damage_is_cmd(%s: !llvm.ptr, %id: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %dsz = layout.size @dirty
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    llvm.call @dirty_init(%d, %sw, %sh) : (!llvm.ptr, i64, i64) -> ()
    %got = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %cmdsz = layout.size @scene_cmd
    %cmds = layout.load %s, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %id, %cmdsz : i64
    %c = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x0 = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
    %y0 = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
    %x1 = layout.load %c, @scene_cmd::@x1 : !llvm.ptr -> i64
    %y1 = layout.load %c, @scene_cmd::@y1 : !llvm.ptr -> i64
    %w = arith.subi %x1, %x0 : i64
    %h = arith.subi %y1, %y0 : i64
    llvm.call @dirty_init(%e, %sw, %sh) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @dirty_add(%e, %x0, %y0, %w, %h) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %want = layout.load %e, @dirty::@count : !llvm.ptr -> i64
    %some = arith.cmpi ne, %got, %c0 : i64
    %k0 = arith.cmpi eq, %got, %want : i64
    %same = scf.for %r = %c0 to %c64 step %c1 iter_args(%ok = %k0) -> (i1) : i64 {
      %a = layout.load %d, @dirty::@bits[%r] : !llvm.ptr -> i64
      %b = layout.load %e, @dirty::@bits[%r] : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %a, %b : i64
      %ok2 = arith.andi %ok, %eq : i1
      scf.yield %ok2 : i1
    }
    %r0 = arith.andi %some, %same : i1
    return %r0 : i1
  }
  func.func private @damage_none(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %dsz = layout.size @dirty
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sw = layout.load %s, @scene::@width : !llvm.ptr -> i64
    %sh = layout.load %s, @scene::@height : !llvm.ptr -> i64
    llvm.call @dirty_init(%d, %sw, %sh) : (!llvm.ptr, i64, i64) -> ()
    %got = llvm.call @scene_take_damage(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i64
    %r = arith.cmpi eq, %got, %c0 : i64
    return %r : i1
  }
  func.func private @vstat(%v: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = llvm.call @shw_view_stat(%v, %key, %c0) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
  func.func private @draw(%w: !llvm.ptr, %v: !llvm.ptr, %live: i64) {
    %r = llvm.call @shw_draw(%w, %v, %live) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  func.func @test_shellwin_view() -> i64 attributes {test.pure} {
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
    %c21 = arith.constant 21 : i64
    %m5 = arith.constant -5 : i64
    %w640 = arith.constant 640 : i64
    %h600 = arith.constant 600 : i64
    %w1280 = arith.constant 1280 : i64
    %kt = layout.constant @SHW_VS_TOP
    %kb = layout.constant @SHW_VS_BOTTOM
    %kl = layout.constant @SHW_VS_LAID
    %kr = layout.constant @SHW_VS_ROWS
    %ki = layout.constant @SHW_VS_ID
    %ks = layout.constant @SHW_VS_SLOTS
    %w = llvm.call @shw_win_new() : () -> !llvm.ptr
    %r = llvm.call @shw_win_ring(%w) : (!llvm.ptr) -> !llvm.ptr
    %sline = llvm.mlir.addressof @s_line : !llvm.ptr
    scf.for %i = %c0 to %c20 step %c1 : i64 {
      %k = func.call @puts_n(%r, %sline, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    %v = llvm.call @shw_view_new(%w, %w640, %h600, %c1) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    func.call @draw(%w, %v, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t0 = func.call @vstat(%v, %kt) : (!llvm.ptr, i64) -> i64
    %b0 = func.call @vstat(%v, %kb) : (!llvm.ptr, i64) -> i64
    %l0 = func.call @vstat(%v, %kl) : (!llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %t0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %b0, %c20, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %l0, %c20, %c3) : (i64, i64, i64, i64) -> i64
    // A new line: laid out alone, damaging its own bounds only; then an
    // unchanged frame damages nothing.
    %sc = llvm.call @shw_view_scene(%v) : (!llvm.ptr) -> !llvm.ptr
    %d0 = func.call @damage_none(%sc) : (!llvm.ptr) -> i1
    %sfour = llvm.mlir.addressof @s_four : !llvm.ptr
    %k1 = func.call @puts_n(%r, %sfour, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %l1 = func.call @vstat(%v, %kl) : (!llvm.ptr, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %l1, %c21, %c4) : (i64, i64, i64, i64) -> i64
    %id20 = llvm.call @shw_view_stat(%v, %ki, %c20) : (!llvm.ptr, i64, i64) -> i64
    %dm = func.call @damage_is_cmd(%sc, %id20) : (!llvm.ptr, i64) -> i1
    %e5 = func.call @t_expect(%e4, %dm, %c5) : (i64, i1, i64) -> i64
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %dn = func.call @damage_none(%sc) : (!llvm.ptr) -> i1
    %e6 = func.call @t_expect(%e5, %dn, %c6) : (i64, i1, i64) -> i64
    // A 200-byte line wraps; a wider view (a resize) gives it fewer rows
    // and lays out only the lines it shows.
    %c200 = arith.constant 200 : i64
    %c201 = arith.constant 201 : i64
    %buf = llvm.call @alloc(%c201) : (i64) -> !llvm.ptr
    %lw = arith.constant 119 : i8
    %nl = arith.constant 10 : i8
    func.call @fill(%buf, %c200, %lw) : (!llvm.ptr, i64, i8) -> ()
    %q = llvm.getelementptr %buf[%c200] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %q : i8, !llvm.ptr
    %k2 = func.call @puts_n(%r, %buf, %c201) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %rows = llvm.call @shw_view_stat(%v, %kr, %c21) : (!llvm.ptr, i64, i64) -> i64
    %wrapped = arith.cmpi sge, %rows, %c2 : i64
    %e7 = func.call @t_expect(%e6, %wrapped, %c7) : (i64, i1, i64) -> i64
    %v2 = llvm.call @shw_view_new(%w, %w1280, %h600, %c1) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    func.call @draw(%w, %v2, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %rows2 = llvm.call @shw_view_stat(%v2, %kr, %c21) : (!llvm.ptr, i64, i64) -> i64
    %fewer0 = arith.cmpi slt, %rows2, %rows : i64
    %fewer1 = arith.cmpi sge, %rows2, %c1 : i64
    %fewer = arith.andi %fewer0, %fewer1 : i1
    %e8 = func.call @t_expect(%e7, %fewer, %c8) : (i64, i1, i64) -> i64
    %t2 = func.call @vstat(%v2, %kt) : (!llvm.ptr, i64) -> i64
    %b2 = func.call @vstat(%v2, %kb) : (!llvm.ptr, i64) -> i64
    %l2 = func.call @vstat(%v2, %kl) : (!llvm.ptr, i64) -> i64
    %shown = arith.subi %b2, %t2 : i64
    %e9 = func.call @t_expect_eq(%e8, %l2, %shown, %c9) : (i64, i64, i64, i64) -> i64
    llvm.call @shw_view_free(%v2) : (!llvm.ptr) -> ()
    // 5000 more lines: the index (4096) drops the oldest under the view,
    // which shows the end and lays out at most a slot's worth of them.
    %sl = llvm.mlir.addressof @s_l : !llvm.ptr
    %n5000 = arith.constant 5000 : i64
    scf.for %i = %c0 to %n5000 step %c1 : i64 {
      %k = func.call @puts_n(%r, %sl, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    %lbefore = func.call @vstat(%v, %kl) : (!llvm.ptr, i64) -> i64
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %first = llvm.call @shw_ring_first(%r) : (!llvm.ptr) -> i64
    %end = llvm.call @shw_ring_end(%r) : (!llvm.ptr) -> i64
    %t3 = func.call @vstat(%v, %kt) : (!llvm.ptr, i64) -> i64
    %b3 = func.call @vstat(%v, %kb) : (!llvm.ptr, i64) -> i64
    %lafter = func.call @vstat(%v, %kl) : (!llvm.ptr, i64) -> i64
    %slots = func.call @vstat(%v, %ks) : (!llvm.ptr, i64) -> i64
    %ev = arith.cmpi sgt, %first, %c0 : i64
    %atend = arith.cmpi eq, %b3, %end : i64
    %inr = arith.cmpi sge, %t3, %first : i64
    %laid = arith.subi %lafter, %lbefore : i64
    %few = arith.cmpi sle, %laid, %slots : i64
    %x0 = arith.andi %ev, %atend : i1
    %x1 = arith.andi %inr, %few : i1
    %x2 = arith.andi %x0, %x1 : i1
    %e10 = func.call @t_expect(%e9, %x2, %c10) : (i64, i1, i64) -> i64
    // Five rows back (one-row lines), then far forward: the end again.
    llvm.call @shw_scroll(%w, %m5) : (!llvm.ptr, i64) -> ()
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t4 = func.call @vstat(%v, %kt) : (!llvm.ptr, i64) -> i64
    %t3m5 = arith.subi %t3, %c5 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %e11 = func.call @t_expect_eq(%e10, %t4, %t3m5, %c11) : (i64, i64, i64, i64) -> i64
    %f4 = layout.load %w, @shwin::@follow : !llvm.ptr -> i64
    %e12 = func.call @t_expect_eq(%e11, %f4, %c0, %c12) : (i64, i64, i64, i64) -> i64
    %far = arith.constant 1000 : i64
    llvm.call @shw_scroll(%w, %far) : (!llvm.ptr, i64) -> ()
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b5 = func.call @vstat(%v, %kb) : (!llvm.ptr, i64) -> i64
    %f5 = layout.load %w, @shwin::@follow : !llvm.ptr -> i64
    %e13 = func.call @t_expect_eq(%e12, %b5, %end, %c13) : (i64, i64, i64, i64) -> i64
    %e14 = func.call @t_expect_eq(%e13, %f5, %c1, %c14) : (i64, i64, i64, i64) -> i64
    // Ctrl-L: nothing in view; the next line at the top.
    llvm.call @shw_clear(%w) : (!llvm.ptr) -> ()
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t6 = func.call @vstat(%v, %kt) : (!llvm.ptr, i64) -> i64
    %b6 = func.call @vstat(%v, %kb) : (!llvm.ptr, i64) -> i64
    %empty = arith.cmpi eq, %t6, %b6 : i64
    %e15 = func.call @t_expect(%e14, %empty, %c15) : (i64, i1, i64) -> i64
    %saft = llvm.mlir.addressof @s_after : !llvm.ptr
    %k3 = func.call @puts_n(%r, %saft, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t7 = func.call @vstat(%v, %kt) : (!llvm.ptr, i64) -> i64
    %b7 = func.call @vstat(%v, %kb) : (!llvm.ptr, i64) -> i64
    %e1p = arith.addi %end, %c1 : i64
    %y0 = arith.cmpi eq, %t7, %end : i64
    %y1 = arith.cmpi eq, %b7, %e1p : i64
    %y = arith.andi %y0, %y1 : i1
    %e16 = func.call @t_expect(%e15, %y, %c16) : (i64, i1, i64) -> i64
    llvm.call @shw_view_free(%v) : (!llvm.ptr) -> ()
    llvm.call @shw_win_free(%w) : (!llvm.ptr) -> ()
    return %e16 : i64
  }

  // The x of byte k of drawn line seq's text, at its row's middle y.
  func.func private @point(%v: !llvm.ptr, %seq: i64, %k: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %ki = layout.constant @SHW_VS_ID
    %sc = llvm.call @shw_view_scene(%v) : (!llvm.ptr) -> !llvm.ptr
    %id = llvm.call @shw_view_stat(%v, %ki, %seq) : (!llvm.ptr, i64, i64) -> i64
    %l = llvm.call @scene_text_layout(%sc, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %e = llvm.call @text_layout_caret(%l, %k, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %cx = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %ch = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
    // The command's origin: its bounds less an em (12 px at scale 1).
    %cmdsz = layout.size @scene_cmd
    %cmds = layout.load %sc, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %id, %cmdsz : i64
    %c = llvm.getelementptr %cmds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %bx = layout.load %c, @scene_cmd::@x0 : !llvm.ptr -> i64
    %by = layout.load %c, @scene_cmd::@y0 : !llvm.ptr -> i64
    %ox = arith.addi %bx, %c12 : i64
    %oy = arith.addi %by, %c12 : i64
    %x0 = arith.addi %ox, %cx : i64
    %x = arith.addi %x0, %c1 : i64
    %hh = arith.divsi %ch, %c2 : i64
    %y = arith.addi %oy, %hh : i64
    return %x, %y : i64, i64
  }

  func.func @test_shellwin_select() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %w640 = arith.constant 640 : i64
    %h400 = arith.constant 400 : i64
    %w = llvm.call @shw_win_new() : () -> !llvm.ptr
    %r = llvm.call @shw_win_ring(%w) : (!llvm.ptr) -> !llvm.ptr
    %s2 = llvm.mlir.addressof @s_two : !llvm.ptr
    %k = func.call @puts_n(%r, %s2, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %v = llvm.call @shw_view_new(%w, %w640, %h400, %c1) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    // From before "world" (byte 6 of line 0) to after "second" (byte 6
    // of line 1).
    %xa, %ya = func.call @point(%v, %c0, %c6) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %xb, %yb = func.call @point(%v, %c1, %c6) : (!llvm.ptr, i64, i64) -> (i64, i64)
    llvm.call @shw_press(%w, %xa, %ya) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @shw_drag(%w, %xb, %yb) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @shw_release(%w) : (!llvm.ptr) -> ()
    func.call @draw(%w, %v, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %sa = layout.load %w, @shwin::@sa_off : !llvm.ptr -> i64
    %sb = layout.load %w, @shwin::@sb_off : !llvm.ptr -> i64
    %ss = layout.load %w, @shwin::@sb_seq : !llvm.ptr -> i64
    %e1 = func.call @t_expect_eq(%c0, %sa, %c6, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %sb, %c6, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %ss, %c1, %c3) : (i64, i64, i64, i64) -> i64
    // Shown: line 0 from byte 6 to its end (11), line 1 to byte 6.
    %ki = layout.constant @SHW_VS_ID
    %sc = llvm.call @shw_view_scene(%v) : (!llvm.ptr) -> !llvm.ptr
    %id0 = llvm.call @shw_view_stat(%v, %ki, %c0) : (!llvm.ptr, i64, i64) -> i64
    %id1 = llvm.call @shw_view_stat(%v, %ki, %c1) : (!llvm.ptr, i64, i64) -> i64
    %cmdsz = layout.size @scene_cmd
    %cmds = layout.load %sc, @scene::@cmds : !llvm.ptr -> !llvm.ptr
    %o0 = arith.muli %id0, %cmdsz : i64
    %o1 = arith.muli %id1, %cmdsz : i64
    %p0 = llvm.getelementptr %cmds[%o0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p1 = llvm.getelementptr %cmds[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a0 = layout.load %p0, @scene_cmd::@p2 : !llvm.ptr -> i64
    %a1 = layout.load %p0, @scene_cmd::@p3 : !llvm.ptr -> i64
    %b0 = layout.load %p1, @scene_cmd::@p2 : !llvm.ptr -> i64
    %b1 = layout.load %p1, @scene_cmd::@p3 : !llvm.ptr -> i64
    %c11 = arith.constant 11 : i64
    %q0 = arith.cmpi eq, %a0, %c6 : i64
    %q1 = arith.cmpi eq, %a1, %c11 : i64
    %q2 = arith.cmpi eq, %b0, %c0 : i64
    %q3 = arith.cmpi eq, %b1, %c6 : i64
    %q01 = arith.andi %q0, %q1 : i1
    %q23 = arith.andi %q2, %q3 : i1
    %q = arith.andi %q01, %q23 : i1
    %e4 = func.call @t_expect(%e3, %q, %c4) : (i64, i1, i64) -> i64
    // Copied: "world\nsecond".
    %cr = llvm.call @shw_copy(%w) : (!llvm.ptr) -> i64
    %e5 = func.call @t_expect_eq(%e4, %cr, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @clip_get(%buf, %c32) : (!llvm.ptr, i64) -> i64
    %xs = llvm.mlir.addressof @x_sel : !llvm.ptr
    %same = func.call @t_memeq(%buf, %xs, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %nok = arith.cmpi eq, %n, %c12 : i64
    %ok = arith.andi %same, %nok : i1
    %e6 = func.call @t_expect(%e5, %ok, %c6) : (i64, i1, i64) -> i64
    llvm.call @shw_view_free(%v) : (!llvm.ptr) -> ()
    llvm.call @shw_win_free(%w) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  //===-- test_shellwin_input (desktop case) --------------------------------===//

  // shellwin_stat(key) == v within 10 s.
  func.func private @wait_stat(%key: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lim = arith.constant 1000 : i64
    %ms = arith.constant 10000000 : i64
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %s = llvm.call @shellwin_stat(%key) : (i64) -> i64
      %ne = arith.cmpi ne, %s, %v : i64
      %more = arith.cmpi slt, %i, %lim : i64
      %go = arith.andi %ne, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %ok = arith.cmpi slt, %i, %lim : i64
    return %ok : i1
  }
  // The window's editable line is x[0, n) within 10 s.
  func.func private @wait_prompt(%x: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %lim = arith.constant 1000 : i64
    %ms = arith.constant 10000000 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %l = llvm.call @shellwin_prompt(%buf, %c64) : (!llvm.ptr, i64) -> i64
      %ln = arith.cmpi eq, %l, %n : i64
      %same = scf.if %ln -> (i1) {
        %m = func.call @t_memeq(%buf, %x, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %m : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %t = arith.constant true
      %ne = arith.xori %same, %t : i1
      %more = arith.cmpi slt, %i, %lim : i64
      %go = arith.andi %ne, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %ok = arith.cmpi slt, %i, %lim : i64
    return %ok : i1
  }
  // Line seq of the newest window is kind with text x[0, n).
  func.func private @win_line_is(%seq: i64, %kind: i64, %x: !llvm.ptr, %n: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %kp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %l = llvm.call @shellwin_line(%seq, %buf, %c64, %kp) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ln = arith.cmpi eq, %l, %n : i64
    %r = scf.if %ln -> (i1) {
      %k = llvm.load %kp : !llvm.ptr -> i64
      %ek = arith.cmpi eq, %k, %kind : i64
      %m = func.call @t_memeq(%buf, %x, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %a = arith.andi %ek, %m : i1
      scf.yield %a : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  // The window idle with line seq of kind x[0, n) within 10 s.
  func.func private @wait_line(%seq: i64, %kind: i64, %x: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lim = arith.constant 1000 : i64
    %ms = arith.constant 10000000 : i64
    %ks = layout.constant @SHW_ST_STATE
    %idle = layout.constant @SHW_S_IDLE
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %st = llvm.call @shellwin_stat(%ks) : (i64) -> i64
      %isi = arith.cmpi eq, %st, %idle : i64
      %ln = func.call @win_line_is(%seq, %kind, %x, %n) : (i64, i64, !llvm.ptr, i64) -> i1
      %done = arith.andi %isi, %ln : i1
      %t = arith.constant true
      %ne = arith.xori %done, %t : i1
      %more = arith.cmpi slt, %i, %lim : i64
      %go = arith.andi %ne, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %ok = arith.cmpi slt, %i, %lim : i64
    return %ok : i1
  }
  // The window's layer shown at full opacity without motion (10 s).
  func.func private @wait_settled() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %full = arith.constant 255 : i64
    %lim = arith.constant 1000 : i64
    %ms = arith.constant 10000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %sf = llvm.call @shellwin_surface() : () -> !llvm.ptr
      %has = llvm.icmp "ne" %sf, %z : !llvm.ptr
      %ok = scf.if %has -> (i1) {
        %r = llvm.call @compositor_layer_state(%sf, %out) : (!llvm.ptr, !llvm.ptr) -> i64
        %shown = arith.cmpi eq, %r, %c0 : i64
        %c4 = arith.constant 4 : i64
        %c5 = arith.constant 5 : i64
        %op = func.call @at(%out, %c4) : (!llvm.ptr, i64) -> i64
        %an = func.call @at(%out, %c5) : (!llvm.ptr, i64) -> i64
        %o1 = arith.cmpi eq, %op, %full : i64
        %o2 = arith.cmpi eq, %an, %c0 : i64
        %o12 = arith.andi %o1, %o2 : i1
        %r2 = arith.andi %shown, %o12 : i1
        scf.yield %r2 : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %t = arith.constant true
      %not = arith.xori %ok, %t : i1
      %more = arith.cmpi slt, %i, %lim : i64
      %go = arith.andi %not, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %ok = arith.cmpi slt, %i, %lim : i64
    return %ok : i1
  }
  func.func private @say(%m: !llvm.ptr) {
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_shellwin_input() -> i64 attributes {test.cases = "desktop", test.timeout_ms = 120000 : i64} {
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
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c130 = arith.constant 130 : i64
    %m1 = arith.constant -1 : i64
    %ebusy = arith.constant -16 : i64
    %hold = arith.constant 3000000000 : i64
    %settle = arith.constant 300000000 : i64
    %ten_s = arith.constant 10000000000 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^start, ^skip
  ^skip:
    %msg = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = func.call @t_skip(%msg) : (!llvm.ptr) -> i64
    return %sk : i64
  ^start:
    %r0 = llvm.call @compositor_start() : () -> i64
    %d0 = llvm.call @desktop_boot() : () -> i64
    %s0 = llvm.call @shellwin_start() : () -> i64
    %a0 = arith.cmpi eq, %r0, %c0 : i64
    %a1 = arith.cmpi eq, %r0, %ebusy : i64
    %b0 = arith.cmpi eq, %d0, %c0 : i64
    %b1 = arith.cmpi eq, %d0, %ebusy : i64
    %w0 = arith.cmpi eq, %s0, %c0 : i64
    %w1 = arith.cmpi eq, %s0, %ebusy : i64
    %ka = arith.ori %a0, %a1 : i1
    %kb = arith.ori %b0, %b1 : i1
    %kw = arith.ori %w0, %w1 : i1
    %kab = arith.andi %ka, %kb : i1
    %up = arith.andi %kab, %kw : i1
    %e1 = func.call @t_expect(%c0, %up, %c1) : (i64, i1, i64) -> i64
    %kst = layout.constant @SHW_ST_STATE
    %kwin = layout.constant @SHW_ST_WIN
    %kstat = layout.constant @SHW_ST_STATUS
    %kend = layout.constant @SHW_ST_END
    %idle = layout.constant @SHW_S_IDLE
    %run = layout.constant @SHW_S_RUNNING
    %kcmd = layout.constant @SHW_L_CMD
    %kout = layout.constant @SHW_L_OUT
    %kstl = layout.constant @SHW_L_STATUS
    // Super + Return: a window, its session made, settled.
    %mo = llvm.mlir.addressof @msg_open : !llvm.ptr
    func.call @say(%mo) : (!llvm.ptr) -> ()
    %o1 = func.call @wait_stat(%kst, %idle) : (i64, i64) -> i1
    %o2 = func.call @wait_settled() : () -> i1
    %o12 = arith.andi %o1, %o2 : i1
    %e2 = func.call @t_expect(%e1, %o12, %c2) : (i64, i1, i64) -> i64
    // "echo hello | wc", Return: the block and its output.
    %mt = llvm.mlir.addressof @msg_type_wc : !llvm.ptr
    func.call @say(%mt) : (!llvm.ptr) -> ()
    %xcmd = llvm.mlir.addressof @x_wc_cmd : !llvm.ptr
    %c15b = arith.constant 15 : i64
    %p1 = func.call @wait_prompt(%xcmd, %c15b) : (!llvm.ptr, i64) -> i1
    %e3 = func.call @t_expect(%e2, %p1, %c3) : (i64, i1, i64) -> i64
    %mr = llvm.mlir.addressof @msg_ret : !llvm.ptr
    func.call @say(%mr) : (!llvm.ptr) -> ()
    %xout = llvm.mlir.addressof @x_wc_out : !llvm.ptr
    %l1 = func.call @wait_line(%c1, %kout, %xout, %c5) : (i64, i64, !llvm.ptr, i64) -> i1
    %e4 = func.call @t_expect(%e3, %l1, %c4) : (i64, i1, i64) -> i64
    %l0 = func.call @win_line_is(%c0, %kcmd, %xcmd, %c15b) : (i64, i64, !llvm.ptr, i64) -> i1
    %e5 = func.call @t_expect(%e4, %l0, %c5) : (i64, i1, i64) -> i64
    %st0 = llvm.call @shellwin_stat(%kstat) : (i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %st0, %c0, %c6) : (i64, i64, i64, i64) -> i64
    // The settled window (idle, its last frame committed), reported and
    // held for the screendump.
    %kse = layout.constant @SHW_ST_SETTLED
    %c1s = arith.constant 1 : i64
    %sok = func.call @wait_stat(%kse, %c1s) : (i64, i64) -> i1
    %e6s = func.call @t_expect(%e6, %sok, %c6) : (i64, i1, i64) -> i64
    %tag = llvm.mlir.addressof @tag : !llvm.ptr
    %rr = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
    %e7 = func.call @t_expect_eq(%e6s, %rr, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %sl1 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %mh = llvm.mlir.addressof @msg_held : !llvm.ptr
    func.call @say(%mh) : (!llvm.ptr) -> ()
    %sl2 = llvm.call @sleep_ns(%hold) : (i64) -> i1
    // "sleep 10", Return, Ctrl-C: interrupted at once, status 130 and
    // its status line.
    %ms = llvm.mlir.addressof @msg_type_sleep : !llvm.ptr
    func.call @say(%ms) : (!llvm.ptr) -> ()
    %xsl = llvm.mlir.addressof @x_sleep : !llvm.ptr
    %p2 = func.call @wait_prompt(%xsl, %c8) : (!llvm.ptr, i64) -> i1
    %e8 = func.call @t_expect(%e7, %p2, %c8) : (i64, i1, i64) -> i64
    %t0 = llvm.call @now_ns() : () -> i64
    func.call @say(%mr) : (!llvm.ptr) -> ()
    %rn = func.call @wait_stat(%kst, %run) : (i64, i64) -> i1
    %e9 = func.call @t_expect(%e8, %rn, %c9) : (i64, i1, i64) -> i64
    %mc = llvm.mlir.addressof @msg_ctrl_c : !llvm.ptr
    func.call @say(%mc) : (!llvm.ptr) -> ()
    %id = func.call @wait_stat(%kst, %idle) : (i64, i64) -> i1
    %t1 = llvm.call @now_ns() : () -> i64
    %e10 = func.call @t_expect(%e9, %id, %c10) : (i64, i1, i64) -> i64
    %dt = arith.subi %t1, %t0 : i64
    %quick = arith.cmpi slt, %dt, %ten_s : i64
    %e11 = func.call @t_expect(%e10, %quick, %c11) : (i64, i1, i64) -> i64
    %st1 = llvm.call @shellwin_stat(%kstat) : (i64) -> i64
    %e12 = func.call @t_expect_eq(%e11, %st1, %c130, %c12) : (i64, i64, i64, i64) -> i64
    %end = llvm.call @shellwin_stat(%kend) : (i64) -> i64
    %last = arith.subi %end, %c1 : i64
    %x130 = llvm.mlir.addressof @x_exit130 : !llvm.ptr
    %ls = func.call @win_line_is(%last, %kstl, %x130, %c8) : (i64, i64, !llvm.ptr, i64) -> i1
    %e13 = func.call @t_expect(%e12, %ls, %c13) : (i64, i1, i64) -> i64
    // Up: the history's newest line.
    %mu = llvm.mlir.addressof @msg_up : !llvm.ptr
    func.call @say(%mu) : (!llvm.ptr) -> ()
    %p3 = func.call @wait_prompt(%xsl, %c8) : (!llvm.ptr, i64) -> i1
    %e14 = func.call @t_expect(%e13, %p3, %c14) : (i64, i1, i64) -> i64
    // Closed: the window, its session and tasks gone.
    %win = llvm.call @shellwin_stat(%kwin) : (i64) -> i64
    %cr = llvm.call @desk_window_close(%win) : (i64) -> i64
    %gone = func.call @wait_stat(%kst, %m1) : (i64, i64) -> i1
    %crok = arith.cmpi eq, %cr, %c0 : i64
    %g2 = arith.andi %gone, %crok : i1
    %e15 = func.call @t_expect(%e14, %g2, %c15) : (i64, i1, i64) -> i64
    return %e15 : i64
  }

  // Candidate i (0..38) "0x1" + two hex digits of i; candidate 39 "0x2".
  func.func private @put_cand(%p: !llvm.ptr, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c39 = arith.constant 39 : i64
    %c48 = arith.constant 48 : i64
    %rl = layout.constant @REC_LINE
    %b = llvm.alloca %c5 x i8 : (i64) -> !llvm.ptr
    %last = arith.cmpi eq, %i, %c39 : i64
    %r = scf.if %last -> (i64) {
      %x = llvm.mlir.addressof @s_c0x2 : !llvm.ptr
      %e = llvm.call @pipe_put(%p, %rl, %x, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    } else {
      %x = llvm.mlir.addressof @s_c0x1 : !llvm.ptr
      %y = llvm.call @memcpy(%b, %x, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %hi = arith.shrui %i, %c4 : i64
      %lo = arith.andi %i, %c15 : i64
      %h = arith.addi %hi, %c48 : i64
      %l = arith.addi %lo, %c48 : i64
      %h8 = arith.trunci %h : i64 to i8
      %l8 = arith.trunci %l : i64 to i8
      %p3 = llvm.getelementptr %b[3] : (!llvm.ptr) -> !llvm.ptr, i8
      %p4 = llvm.getelementptr %b[4] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %h8, %p3 : i8, !llvm.ptr
      llvm.store %l8, %p4 : i8, !llvm.ptr
      %e = llvm.call @pipe_put(%p, %rl, %b, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // Collects the candidates of a closed pipe into out {kept, bytes,
  // total, prefix}.
  func.func private @collect(%p: !llvm.ptr, %out: !llvm.ptr) {
    %recmax = layout.constant @REC_MAX
    %cmax = layout.constant @SHW_COMP_MAX
    %cbytes = layout.constant @SHW_COMP_BYTES
    llvm.call @pipe_close_write(%p) : (!llvm.ptr) -> ()
    %scratch = llvm.call @alloc(%recmax) : (i64) -> !llvm.ptr
    %list = llvm.call @alloc(%cbytes) : (i64) -> !llvm.ptr
    %offs = llvm.alloca %cmax x i64 : (i64) -> !llvm.ptr
    %lens = llvm.alloca %cmax x i64 : (i64) -> !llvm.ptr
    %t = llvm.call @shw_comp_collect(%p, %scratch, %list, %offs, %lens, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%list) : (!llvm.ptr) -> ()
    llvm.call @free(%scratch) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_shellwin_complete() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %cap = arith.constant 65536 : i64
    %big = arith.constant 2000 : i64
    %rl = layout.constant @REC_LINE
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    // 40 candidates: "0x100".."0x126" and "0x2".
    %p = llvm.call @pipe_create(%cap) : (i64) -> !llvm.ptr
    %e0 = scf.for %i = %c0 to %c40 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %r = func.call @put_cand(%p, %i) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi ne, %r, %c0 : i64
      %e1 = arith.select %bad, %c1, %e : i64
      scf.yield %e1 : i64
    }
    func.call @collect(%p, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    %k = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %t = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
    %pre = func.call @at(%out, %c3) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e0, %k, %c32, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %t, %c40, %c3) : (i64, i64, i64, i64) -> i64
    // "0x", not "0x1": the 40th, never kept, still narrows it.
    %e4 = func.call @t_expect_eq(%e3, %pre, %c2, %c4) : (i64, i64, i64, i64) -> i64
    // "abc" kept, then a 2000-byte "ab..." that does not fit: two.
    %q = llvm.call @pipe_create(%cap) : (i64) -> !llvm.ptr
    %abc = llvm.mlir.addressof @s_abc : !llvm.ptr
    %r1 = llvm.call @pipe_put(%q, %rl, %abc, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %lb = llvm.call @alloc(%big) : (i64) -> !llvm.ptr
    %bx = arith.constant 120 : i8
    func.call @fill(%lb, %big, %bx) : (!llvm.ptr, i64, i8) -> ()
    %y = llvm.call @memcpy(%lb, %abc, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r2 = llvm.call @pipe_put(%q, %rl, %lb, %big) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%lb) : (!llvm.ptr) -> ()
    func.call @collect(%q, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    %k2 = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %t2 = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
    %pre2 = func.call @at(%out, %c3) : (!llvm.ptr, i64) -> i64
    %r12 = arith.ori %r1, %r2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %e5 = func.call @t_expect_eq(%e4, %r12, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %k2, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %t2, %c2, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %pre2, %c2, %c8) : (i64, i64, i64, i64) -> i64
    // One candidate: unique, the whole of it.
    %u = llvm.call @pipe_create(%cap) : (i64) -> !llvm.ptr
    %r3 = llvm.call @pipe_put(%u, %rl, %abc, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @collect(%u, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    %k3 = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %t3 = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
    %pre3 = func.call @at(%out, %c3) : (!llvm.ptr, i64) -> i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %kt = arith.addi %k3, %t3 : i64
    %e9 = func.call @t_expect_eq(%e8, %kt, %c2, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %pre3, %c3, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %r3, %c0, %c11) : (i64, i64, i64, i64) -> i64
    return %e11 : i64
  }

  // The newest window's line seq is kind x[0, n) within 10 s (running or
  // not).
  func.func private @wait_any_line(%seq: i64, %kind: i64, %x: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lim = arith.constant 1000 : i64
    %ms = arith.constant 10000000 : i64
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %ln = func.call @win_line_is(%seq, %kind, %x, %n) : (i64, i64, !llvm.ptr, i64) -> i1
      %t = arith.constant true
      %ne = arith.xori %ln, %t : i1
      %more = arith.cmpi slt, %i, %lim : i64
      %go = arith.andi %ne, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %ok = arith.cmpi slt, %i, %lim : i64
    return %ok : i1
  }
  // The focused window's title is "shell" within 10 s.
  func.func private @wait_title_shell() -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c64 = arith.constant 64 : i64
    %lim = arith.constant 1000 : i64
    %ms = arith.constant 10000000 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %x = llvm.mlir.addressof @s_app_title : !llvm.ptr
    %i = scf.while (%i = %c0) : (i64) -> i64 {
      %n = llvm.call @desk_focused_title(%buf, %c64) : (!llvm.ptr, i64) -> i64
      %l5 = arith.cmpi eq, %n, %c5 : i64
      %same = scf.if %l5 -> (i1) {
        %m = func.call @t_memeq(%buf, %x, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %m : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %t = arith.constant true
      %ne = arith.xori %same, %t : i1
      %more = arith.cmpi slt, %i, %lim : i64
      %go = arith.andi %ne, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %ok = arith.cmpi slt, %i, %lim : i64
    return %ok : i1
  }
  // Closes the newest window and waits until it is freed.
  func.func private @close_newest() -> i1 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %kwin = layout.constant @SHW_ST_WIN
    %kst = layout.constant @SHW_ST_STATE
    %win = llvm.call @shellwin_stat(%kwin) : (i64) -> i64
    %cr = llvm.call @desk_window_close(%win) : (i64) -> i64
    %gone = func.call @wait_stat(%kst, %m1) : (i64, i64) -> i1
    %crok = arith.cmpi eq, %cr, %c0 : i64
    %ok = arith.andi %gone, %crok : i1
    return %ok : i1
  }

  func.func @test_shellwin_session() -> i64 attributes {test.cases = "desktop", test.timeout_ms = 120000 : i64} {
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
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %ebusy = arith.constant -16 : i64
    %second = arith.constant 1000000000 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^start, ^skip
  ^skip:
    %msg = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %sk = func.call @t_skip(%msg) : (!llvm.ptr) -> i64
    return %sk : i64
  ^start:
    %r0 = llvm.call @compositor_start() : () -> i64
    %d0 = llvm.call @desktop_boot() : () -> i64
    %s0 = llvm.call @shellwin_start() : () -> i64
    %a0 = arith.cmpi eq, %r0, %c0 : i64
    %a1 = arith.cmpi eq, %r0, %ebusy : i64
    %b0 = arith.cmpi eq, %d0, %c0 : i64
    %b1 = arith.cmpi eq, %d0, %ebusy : i64
    %w0 = arith.cmpi eq, %s0, %c0 : i64
    %w1 = arith.cmpi eq, %s0, %ebusy : i64
    %ka = arith.ori %a0, %a1 : i1
    %kb = arith.ori %b0, %b1 : i1
    %kw = arith.ori %w0, %w1 : i1
    %kab = arith.andi %ka, %kb : i1
    %up = arith.andi %kab, %kw : i1
    %e1 = func.call @t_expect(%c0, %up, %c1) : (i64, i1, i64) -> i64
    %kst = layout.constant @SHW_ST_STATE
    %kstat = layout.constant @SHW_ST_STATUS
    %idle = layout.constant @SHW_S_IDLE
    %run = layout.constant @SHW_S_RUNNING
    %kcmd = layout.constant @SHW_L_CMD
    %kout = layout.constant @SHW_L_OUT
    // Opened with a line and closed at once, racing the line's end (the
    // session must not be used after the runner freed it, nor the line
    // start after the close): every window freed.
    %ex = llvm.mlir.addressof @s_echo_x : !llvm.ptr
    %race = scf.for %i = %c0 to %c16 step %c1 iter_args(%ok = %c0) -> (i64) : i64 {
      %o = llvm.call @shellwin_open_line(%ex, %c6) : (!llvm.ptr, i64) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %cl = func.call @close_newest() : () -> i1
      %both = arith.andi %opened, %cl : i1
      %bad = arith.extui %both : i1 to i64
      %fail = arith.xori %bad, %c1 : i64
      %ok1 = arith.ori %ok, %fail : i64
      scf.yield %ok1 : i64
    }
    %e2 = func.call @t_expect_eq(%e1, %race, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // A fast line: its output, idle, the title back to "shell".
    %eh = llvm.mlir.addressof @s_echo_hi : !llvm.ptr
    %c7b = arith.constant 7 : i64
    %o2 = llvm.call @shellwin_open_line(%eh, %c7b) : (!llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %o2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %xhi = llvm.mlir.addressof @x_hi : !llvm.ptr
    %l1 = func.call @wait_line(%c1, %kout, %xhi, %c2) : (i64, i64, !llvm.ptr, i64) -> i1
    %e4 = func.call @t_expect(%e3, %l1, %c4) : (i64, i1, i64) -> i64
    %ti = func.call @wait_title_shell() : () -> i1
    %e5 = func.call @t_expect(%e4, %ti, %c5) : (i64, i1, i64) -> i64
    %g1 = func.call @close_newest() : () -> i1
    %e6 = func.call @t_expect(%e5, %g1, %c6) : (i64, i1, i64) -> i64
    // Return twice during "sleep 4": dropped when the line ends, so a
    // later passwd waits for its entry.
    %sl = llvm.mlir.addressof @s_sleep4 : !llvm.ptr
    %o3 = llvm.call @shellwin_open_line(%sl, %c7b) : (!llvm.ptr, i64) -> i64
    %rn = func.call @wait_stat(%kst, %run) : (i64, i64) -> i1
    %o3ok = arith.cmpi eq, %o3, %c0 : i64
    %rn2 = arith.andi %rn, %o3ok : i1
    %e7 = func.call @t_expect(%e6, %rn2, %c7) : (i64, i1, i64) -> i64
    %mr = llvm.mlir.addressof @msg_ret : !llvm.ptr
    func.call @say(%mr) : (!llvm.ptr) -> ()
    func.call @say(%mr) : (!llvm.ptr) -> ()
    %id = func.call @wait_stat(%kst, %idle) : (i64, i64) -> i1
    %st = llvm.call @shellwin_stat(%kstat) : (i64) -> i64
    %st0 = arith.cmpi eq, %st, %c0 : i64
    %id2 = arith.andi %id, %st0 : i1
    %e8 = func.call @t_expect(%e7, %id2, %c8) : (i64, i1, i64) -> i64
    %mp = llvm.mlir.addressof @msg_type_passwd : !llvm.ptr
    func.call @say(%mp) : (!llvm.ptr) -> ()
    %xpw = llvm.mlir.addressof @x_passwd : !llvm.ptr
    %p1 = func.call @wait_prompt(%xpw, %c6) : (!llvm.ptr, i64) -> i1
    %e9 = func.call @t_expect(%e8, %p1, %c9) : (i64, i1, i64) -> i64
    // Keypad Enter runs it.
    %mk = llvm.mlir.addressof @msg_kp_enter : !llvm.ptr
    func.call @say(%mk) : (!llvm.ptr) -> ()
    %xnp = llvm.mlir.addressof @x_newpw : !llvm.ptr
    %np = func.call @wait_any_line(%c2, %kout, %xnp, %c14) : (i64, i64, !llvm.ptr, i64) -> i1
    %e10 = func.call @t_expect(%e9, %np, %c10) : (i64, i1, i64) -> i64
    %w1s = llvm.call @sleep_ns(%second) : (i64) -> i1
    %st2 = llvm.call @shellwin_stat(%kst) : (i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %st2, %run, %c11) : (i64, i64, i64, i64) -> i64
    %mc = llvm.mlir.addressof @msg_ctrl_c : !llvm.ptr
    func.call @say(%mc) : (!llvm.ptr) -> ()
    %id3 = func.call @wait_stat(%kst, %idle) : (i64, i64) -> i1
    %g2 = func.call @close_newest() : () -> i1
    %fin = arith.andi %id3, %g2 : i1
    %e12 = func.call @t_expect(%e11, %fin, %c12) : (i64, i1, i64) -> i64
    return %e12 : i64
  }
}
