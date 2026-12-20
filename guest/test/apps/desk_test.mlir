// Desktop service commands (apps/cmd_desk.mlir) in shell sessions.
//
// test_cmd_notify: `notify -u critical 'Disk full' "only 2% left"` prints
// "notify: event <seq>" and posts EV_NOTICE with a = NOTICE_CRITICAL, b =
// 9 (the title's bytes) and the text "Disk fullonly 2% left" under that
// sequence number; plain `notify hi` is urgency normal with no body; a
// title of 137 bytes whose last character (3 bytes) straddles the 136-byte
// limit is cut before that character (134 bytes);
// an unknown urgency, a missing title and three words print the usage
// (status 2).
// test_cmd_volume: `volume 30` prints "volume: 30", `volume mute`
// "volume: 30 muted", `volume unmute` "volume: 30", `volume 101` and
// `volume loud` print the usage (status 2); `volume 100` restores the
// master.
module {
  llvm.func @evbus_subscribe() -> !llvm.ptr
  llvm.func @evbus_next(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @evbus_unsubscribe(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @t_sh_expect_usage(!llvm.ptr, !llvm.ptr) -> i1
  llvm.mlir.global external constant @sh_usage_notify() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_volume() : !llvm.array<0 x i8>

  llvm.mlir.global internal constant @l_crit("notify -u critical 'Disk full' \22only 2% left\22\00")
  llvm.mlir.global internal constant @l_hi("notify hi\00")
  llvm.mlir.global internal constant @l_bad1("notify -u loud x\00")
  llvm.mlir.global internal constant @l_bad2("notify -u low\00")
  llvm.mlir.global internal constant @l_bad3("notify a b c\00")
  llvm.mlir.global internal constant @w_text("Disk fullonly 2% left")
  llvm.mlir.global internal constant @p_event("notify: event ")
  llvm.mlir.global internal constant @l_v30("volume 30\00")
  llvm.mlir.global internal constant @o_v30("volume: 30\0A\00")
  llvm.mlir.global internal constant @l_mute("volume mute\00")
  llvm.mlir.global internal constant @o_mute("volume: 30 muted\0A\00")
  llvm.mlir.global internal constant @l_unmute("volume unmute\00")
  llvm.mlir.global internal constant @l_v101("volume 101\00")
  llvm.mlir.global internal constant @l_loud("volume loud\00")
  llvm.mlir.global internal constant @l_v100("volume 100\00")
  llvm.mlir.global internal constant @o_v100("volume: 100\0A\00")
  // "notify " then 134 'a' and a 3-byte character (137 title bytes).
  llvm.mlir.global internal constant @l_notify("notify \00")
  llvm.mlir.global internal constant @euro("\E2\82\AC")

  // Runs a notify line: (status, the sequence number it printed or -1).
  func.func private @run_notify(%line: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    %m1 = arith.constant -1 : i64
    %cap = arith.constant 128 : i64
    %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
    %r:2 = func.call @t_sh_capture(%line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %pre = llvm.mlir.addressof @p_event : !llvm.ptr
    %long = arith.cmpi ugt, %r#1, %c14 : i64
    %seq = scf.if %long -> (i64) {
      %d = llvm.call @memcmp(%buf, %pre, %c14) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %same = arith.cmpi eq, %d, %z : i32
      %v = scf.if %same -> (i64) {
        // Digits up to the newline.
        %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %dp = llvm.getelementptr %buf[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %n0 = arith.subi %r#1, %c14 : i64
        %n = arith.subi %n0, %c1 : i64
        %e = llvm.call @sh_parse_u64(%dp, %n, %np) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %x = llvm.load %np : !llvm.ptr -> i64
        %y = arith.select %ok, %x, %m1 : i64
        scf.yield %y : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r#0, %seq : i64, i64
  }

  // The next EV_NOTICE event into ev: true when it came.
  func.func private @next_notice(%sub: !llvm.ptr, %ev: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %m2 = arith.constant -2 : i64
    %kn = layout.constant @EV_NOTICE
    %r = scf.while (%res = %m2) : (i64) -> i64 {
      %more = arith.cmpi eq, %res, %m2 : i64
      scf.condition(%more) %res : i64
    } do {
    ^bb0(%u: i64):
      %n = llvm.call @evbus_next(%sub, %ev, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %got = arith.cmpi sge, %n, %c0 : i64
      %k = layout.load %ev, @evbus_event::@kind : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %k, %kn : i64
      %done0 = arith.andi %got, %mine : i1
      %fail = arith.cmpi slt, %n, %c0 : i64
      %done = arith.ori %done0, %fail : i1
      %v = arith.select %done, %n, %m2 : i64
      scf.yield %v : i64
    }
    %ok = arith.cmpi sge, %r, %c0 : i64
    return %ok : i1
  }

  func.func @test_cmd_notify() -> i64 attributes {test.cases = "base"} {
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
    %c21 = arith.constant 21 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @evbus_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sub = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %sub, %null : !llvm.ptr
    %a0 = func.call @t_expect(%c0, %have, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %have -> (i64) {
      %lc = llvm.mlir.addressof @l_crit : !llvm.ptr
      %n1:2 = func.call @run_notify(%lc) : (!llvm.ptr) -> (i64, i64)
      %st1 = arith.cmpi eq, %n1#0, %c0 : i64
      %sq1 = arith.cmpi sgt, %n1#1, %c0 : i64
      %ok1 = arith.andi %st1, %sq1 : i1
      %a1 = func.call @t_expect(%a0, %ok1, %c2) : (i64, i1, i64) -> i64
      %g1 = func.call @next_notice(%sub, %ev) : (!llvm.ptr, !llvm.ptr) -> i1
      %seq = layout.load %ev, @evbus_event::@seq : !llvm.ptr -> i64
      %a = layout.load %ev, @evbus_event::@a : !llvm.ptr -> i64
      %b = layout.load %ev, @evbus_event::@b : !llvm.ptr -> i64
      %tl = layout.load %ev, @evbus_event::@tlen : !llvm.ptr -> i64
      %kc = layout.constant @NOTICE_CRITICAL
      %e1 = arith.cmpi eq, %seq, %n1#1 : i64
      %e2 = arith.cmpi eq, %a, %kc : i64
      %e3 = arith.cmpi eq, %b, %c9 : i64
      %e4 = arith.cmpi eq, %tl, %c21 : i64
      %tp = layout.addr %ev, @evbus_event::@text : !llvm.ptr
      %wt = llvm.mlir.addressof @w_text : !llvm.ptr
      %d = llvm.call @memcmp(%tp, %wt, %c21) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %e5 = arith.cmpi eq, %d, %z32 : i32
      %f0 = arith.andi %g1, %e1 : i1
      %f1 = arith.andi %e2, %e3 : i1
      %f2 = arith.andi %e4, %e5 : i1
      %f3 = arith.andi %f0, %f1 : i1
      %f = arith.andi %f3, %f2 : i1
      %a2 = func.call @t_expect(%a1, %f, %c3) : (i64, i1, i64) -> i64
      // Urgency normal, no body.
      %lh = llvm.mlir.addressof @l_hi : !llvm.ptr
      %n2:2 = func.call @run_notify(%lh) : (!llvm.ptr) -> (i64, i64)
      %g2 = func.call @next_notice(%sub, %ev) : (!llvm.ptr, !llvm.ptr) -> i1
      %a2u = layout.load %ev, @evbus_event::@a : !llvm.ptr -> i64
      %b2 = layout.load %ev, @evbus_event::@b : !llvm.ptr -> i64
      %tl2 = layout.load %ev, @evbus_event::@tlen : !llvm.ptr -> i64
      %kn = layout.constant @NOTICE_NORMAL
      %h1 = arith.cmpi eq, %a2u, %kn : i64
      %h2 = arith.cmpi eq, %b2, %c2 : i64
      %h3 = arith.cmpi eq, %tl2, %c2 : i64
      %h4 = arith.cmpi eq, %n2#0, %c0 : i64
      %hh0 = arith.andi %h1, %h2 : i1
      %hh1 = arith.andi %h3, %h4 : i1
      %hh2 = arith.andi %hh0, %hh1 : i1
      %hh = arith.andi %hh2, %g2 : i1
      %a3 = func.call @t_expect(%a2, %hh, %c4) : (i64, i1, i64) -> i64
      // A 137-byte title: 134 'a' then U+20AC (3 bytes): cut to 134.
      %ll = arith.constant 160 : i64
      %line = llvm.alloca %ll x i8 : (i64) -> !llvm.ptr
      %pre = llvm.mlir.addressof @l_notify : !llvm.ptr
      %x0 = llvm.call @memcpy(%line, %pre, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %c134a = arith.constant 134 : i64
      %aa = arith.constant 97 : i8
      %lp = llvm.getelementptr %line[%c7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x1 = llvm.call @memset(%lp, %aa, %c134a) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %c141 = arith.constant 141 : i64
      %ep = llvm.getelementptr %line[%c141] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eu = llvm.mlir.addressof @euro : !llvm.ptr
      %x2 = llvm.call @memcpy(%ep, %eu, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %c144 = arith.constant 144 : i64
      %np = llvm.getelementptr %line[%c144] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %z8 = arith.constant 0 : i8
      llvm.store %z8, %np : i8, !llvm.ptr
      %n3:2 = func.call @run_notify(%line) : (!llvm.ptr) -> (i64, i64)
      %g3 = func.call @next_notice(%sub, %ev) : (!llvm.ptr, !llvm.ptr) -> i1
      %b3 = layout.load %ev, @evbus_event::@b : !llvm.ptr -> i64
      %tl3 = layout.load %ev, @evbus_event::@tlen : !llvm.ptr -> i64
      %c134 = arith.constant 134 : i64
      %k1 = arith.cmpi eq, %b3, %c134 : i64
      %k2 = arith.cmpi eq, %tl3, %c134 : i64
      %k3 = arith.cmpi eq, %n3#0, %c0 : i64
      %kk0 = arith.andi %k1, %k2 : i1
      %kk1 = arith.andi %k3, %g3 : i1
      %kk = arith.andi %kk0, %kk1 : i1
      %a4 = func.call @t_expect(%a3, %kk, %c5) : (i64, i1, i64) -> i64
      // Usage errors print the usage line in the session.
      %un = llvm.mlir.addressof @sh_usage_notify : !llvm.ptr
      %lb1 = llvm.mlir.addressof @l_bad1 : !llvm.ptr
      %lb2 = llvm.mlir.addressof @l_bad2 : !llvm.ptr
      %lb3 = llvm.mlir.addressof @l_bad3 : !llvm.ptr
      %u1 = func.call @t_sh_expect_usage(%lb1, %un) : (!llvm.ptr, !llvm.ptr) -> i1
      %u2 = func.call @t_sh_expect_usage(%lb2, %un) : (!llvm.ptr, !llvm.ptr) -> i1
      %u3 = func.call @t_sh_expect_usage(%lb3, %un) : (!llvm.ptr, !llvm.ptr) -> i1
      %uu0 = arith.andi %u1, %u2 : i1
      %uu = arith.andi %uu0, %u3 : i1
      %a5 = func.call @t_expect(%a4, %uu, %c6) : (i64, i1, i64) -> i64
      scf.yield %a5 : i64
    } else {
      scf.yield %a0 : i64
    }
    llvm.call @evbus_unsubscribe(%sub) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_cmd_volume() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %uv = llvm.mlir.addressof @sh_usage_volume : !llvm.ptr
    %l1 = llvm.mlir.addressof @l_v30 : !llvm.ptr
    %o1 = llvm.mlir.addressof @o_v30 : !llvm.ptr
    %e1 = func.call @t_sh_expect(%l1, %c0, %o1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    %l2 = llvm.mlir.addressof @l_mute : !llvm.ptr
    %o2 = llvm.mlir.addressof @o_mute : !llvm.ptr
    %e2 = func.call @t_sh_expect(%l2, %c0, %o2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a2 = func.call @t_expect(%a1, %e2, %c2) : (i64, i1, i64) -> i64
    %l3 = llvm.mlir.addressof @l_unmute : !llvm.ptr
    %e3 = func.call @t_sh_expect(%l3, %c0, %o1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a3 = func.call @t_expect(%a2, %e3, %c3) : (i64, i1, i64) -> i64
    %l4 = llvm.mlir.addressof @l_v101 : !llvm.ptr
    %l5 = llvm.mlir.addressof @l_loud : !llvm.ptr
    %e4 = func.call @t_sh_expect_usage(%l4, %uv) : (!llvm.ptr, !llvm.ptr) -> i1
    %e5 = func.call @t_sh_expect_usage(%l5, %uv) : (!llvm.ptr, !llvm.ptr) -> i1
    %e45 = arith.andi %e4, %e5 : i1
    %a4 = func.call @t_expect(%a3, %e45, %c4) : (i64, i1, i64) -> i64
    %l6 = llvm.mlir.addressof @l_v100 : !llvm.ptr
    %o6 = llvm.mlir.addressof @o_v100 : !llvm.ptr
    %e6 = func.call @t_sh_expect(%l6, %c0, %o6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a5 = func.call @t_expect(%a4, %e6, %c5) : (i64, i1, i64) -> i64
    return %a5 : i64
  }
}
