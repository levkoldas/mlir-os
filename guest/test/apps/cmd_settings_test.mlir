// Desktop settings commands (apps/cmd_settings.mlir) run in script
// sessions with their text captured (test/lib/shell.mlir t_sh_capture), on the store case's
// default store (no display: the wallpaper cannot change, ENODEV).  Each
// row of the script is a command line, its exit status and its exact
// output: theme shown, set (and applied: theme_scheme), refused, reset;
// motion set and shown; tz shown unset, set to utc ("UTC0") and to a CET
// rule, a malformed zone refused ("tz: EINVAL") with the stored one kept; wallpaper
// shown, 0 refused, default and an object refused without a display.
// The time zone is unset again at the end.  Failure code: 100 x the
// failing row + 1 (status) or + 2 (output).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  llvm.func @theme_scheme() -> i64
  llvm.func @settings_set_tz(!llvm.ptr, i64) -> i64

  llvm.mlir.global internal constant @l0("theme\00")
  llvm.mlir.global internal constant @o0("theme: dark\0A\00")
  llvm.mlir.global internal constant @l1("theme light\00")
  llvm.mlir.global internal constant @o1("theme: light\0A\00")
  llvm.mlir.global internal constant @l2("theme blue\00")
  llvm.mlir.global internal constant @l3("theme dark\00")
  llvm.mlir.global internal constant @l4("motion reduce\00")
  llvm.mlir.global internal constant @o4("motion: reduce\0A\00")
  llvm.mlir.global internal constant @l5("motion\00")
  llvm.mlir.global internal constant @l6("motion full\00")
  llvm.mlir.global internal constant @o6("motion: full\0A\00")
  llvm.mlir.global internal constant @l7("tz\00")
  llvm.mlir.global internal constant @o7("tz: UTC (default)\0A\00")
  llvm.mlir.global internal constant @l8("tz utc\00")
  llvm.mlir.global internal constant @o8("tz: UTC0\0A\00")
  llvm.mlir.global internal constant @l9("tz CET-1CEST,M3.5.0,M10.5.0/3\00")
  llvm.mlir.global internal constant @o9("tz: CET-1CEST,M3.5.0,M10.5.0/3\0A\00")
  llvm.mlir.global internal constant @l10("tz nonsense!\00")
  llvm.mlir.global internal constant @l11("wallpaper\00")
  llvm.mlir.global internal constant @o11("wallpaper: default\0A\00")
  llvm.mlir.global internal constant @l12("wallpaper 0\00")
  llvm.mlir.global internal constant @l13("wallpaper default\00")
  llvm.mlir.global internal constant @l14("wallpaper 0x10\00")
  llvm.mlir.global internal constant @l15("theme dark light\00")
  llvm.mlir.global internal constant @u_theme("usage: theme [dark|light]\0A\00")
  llvm.mlir.global internal constant @u_wall("usage: wallpaper [<id>|default]\0A\00")
  llvm.mlir.global internal constant @e_tz("tz: EINVAL\0A\00")
  llvm.mlir.global internal constant @e_wall("wallpaper: ENODEV\0A\00")

  // Runs line; 0 when it exits with status st and prints exactly want,
  // else code + 1 (status) or code + 2 (output).
  func.func private @check(%line: !llvm.ptr, %st: i64, %want: !llvm.ptr, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cap = arith.constant 4096 : i64
    %z32 = arith.constant 0 : i32
    %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
    %got, %n = func.call @t_sh_capture(%line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %wl = llvm.call @strlen(%want) : (!llvm.ptr) -> i64
    %samelen = arith.cmpi eq, %n, %wl : i64
    %same = scf.if %samelen -> (i1) {
      %d = llvm.call @memcmp(%buf, %want, %wl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %d, %z32 : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %stok = arith.cmpi eq, %got, %st : i64
    %c_st = arith.addi %code, %c1 : i64
    %c_out = arith.addi %code, %c2 : i64
    %a = func.call @t_expect(%c0, %stok, %c_st) : (i64, i1, i64) -> i64
    %b = func.call @t_expect(%a, %same, %c_out) : (i64, i1, i64) -> i64
    return %b : i64
  }

  func.func @test_cmd_settings() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ut = llvm.mlir.addressof @u_theme : !llvm.ptr
    %uw = llvm.mlir.addressof @u_wall : !llvm.ptr
    %etz = llvm.mlir.addressof @e_tz : !llvm.ptr
    %ewl = llvm.mlir.addressof @e_wall : !llvm.ptr
    %l0 = llvm.mlir.addressof @l0 : !llvm.ptr
    %o0 = llvm.mlir.addressof @o0 : !llvm.ptr
    %l1 = llvm.mlir.addressof @l1 : !llvm.ptr
    %o1 = llvm.mlir.addressof @o1 : !llvm.ptr
    %l2 = llvm.mlir.addressof @l2 : !llvm.ptr
    %l3 = llvm.mlir.addressof @l3 : !llvm.ptr
    %l4 = llvm.mlir.addressof @l4 : !llvm.ptr
    %o4 = llvm.mlir.addressof @o4 : !llvm.ptr
    %l5 = llvm.mlir.addressof @l5 : !llvm.ptr
    %l6 = llvm.mlir.addressof @l6 : !llvm.ptr
    %o6 = llvm.mlir.addressof @o6 : !llvm.ptr
    %l7 = llvm.mlir.addressof @l7 : !llvm.ptr
    %o7 = llvm.mlir.addressof @o7 : !llvm.ptr
    %l8 = llvm.mlir.addressof @l8 : !llvm.ptr
    %o8 = llvm.mlir.addressof @o8 : !llvm.ptr
    %l9 = llvm.mlir.addressof @l9 : !llvm.ptr
    %o9 = llvm.mlir.addressof @o9 : !llvm.ptr
    %l10 = llvm.mlir.addressof @l10 : !llvm.ptr
    %l11 = llvm.mlir.addressof @l11 : !llvm.ptr
    %o11 = llvm.mlir.addressof @o11 : !llvm.ptr
    %l12 = llvm.mlir.addressof @l12 : !llvm.ptr
    %l13 = llvm.mlir.addressof @l13 : !llvm.ptr
    %l14 = llvm.mlir.addressof @l14 : !llvm.ptr
    %l15 = llvm.mlir.addressof @l15 : !llvm.ptr
    %k100 = arith.constant 100 : i64
    %k200 = arith.constant 200 : i64
    %k300 = arith.constant 300 : i64
    %k400 = arith.constant 400 : i64
    %k500 = arith.constant 500 : i64
    %k600 = arith.constant 600 : i64
    %k700 = arith.constant 700 : i64
    %k800 = arith.constant 800 : i64
    %k900 = arith.constant 900 : i64
    %k1000 = arith.constant 1000 : i64
    %k1100 = arith.constant 1100 : i64
    %k1200 = arith.constant 1200 : i64
    %k1300 = arith.constant 1300 : i64
    %k1400 = arith.constant 1400 : i64
    %k1500 = arith.constant 1500 : i64
    %k1600 = arith.constant 1600 : i64
    %k1700 = arith.constant 1700 : i64
    %k1800 = arith.constant 1800 : i64
    %r0 = func.call @check(%l0, %c0, %o0, %k100) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r1 = func.call @check(%l1, %c0, %o1, %k200) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %th = llvm.call @theme_scheme() : () -> i64
    %light = layout.constant @SCHEME_LIGHT
    %ra = func.call @t_expect_eq(%c0, %th, %light, %k300) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @check(%l2, %c2, %ut, %k400) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r15 = func.call @check(%l15, %c2, %ut, %k500) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r3 = func.call @check(%l3, %c0, %o0, %k600) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r4 = func.call @check(%l4, %c0, %o4, %k700) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r5 = func.call @check(%l5, %c0, %o4, %k800) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r6 = func.call @check(%l6, %c0, %o6, %k900) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r7 = func.call @check(%l7, %c0, %o7, %k1000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r8 = func.call @check(%l8, %c0, %o8, %k1100) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r9 = func.call @check(%l9, %c0, %o9, %k1200) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r10 = func.call @check(%l10, %c1, %etz, %k1300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r11 = func.call @check(%l7, %c0, %o9, %k1400) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r12 = func.call @check(%l11, %c0, %o11, %k1500) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r13 = func.call @check(%l12, %c2, %uw, %k1600) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r14 = func.call @check(%l13, %c1, %ewl, %k1700) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r16 = func.call @check(%l14, %c1, %ewl, %k1800) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %u = llvm.call @settings_set_tz(%z, %c0) : (!llvm.ptr, i64) -> i64
    // The first failing row's code.
    %all = arith.constant 0 : i64
    %e0 = func.call @first(%all, %r0) : (i64, i64) -> i64
    %e1 = func.call @first(%e0, %r1) : (i64, i64) -> i64
    %e2 = func.call @first(%e1, %ra) : (i64, i64) -> i64
    %e3 = func.call @first(%e2, %r2) : (i64, i64) -> i64
    %e4 = func.call @first(%e3, %r15) : (i64, i64) -> i64
    %e5 = func.call @first(%e4, %r3) : (i64, i64) -> i64
    %e6 = func.call @first(%e5, %r4) : (i64, i64) -> i64
    %e7 = func.call @first(%e6, %r5) : (i64, i64) -> i64
    %e8 = func.call @first(%e7, %r6) : (i64, i64) -> i64
    %e9 = func.call @first(%e8, %r7) : (i64, i64) -> i64
    %e10 = func.call @first(%e9, %r8) : (i64, i64) -> i64
    %e11 = func.call @first(%e10, %r9) : (i64, i64) -> i64
    %e12 = func.call @first(%e11, %r10) : (i64, i64) -> i64
    %e13 = func.call @first(%e12, %r11) : (i64, i64) -> i64
    %e14 = func.call @first(%e13, %r12) : (i64, i64) -> i64
    %e15 = func.call @first(%e14, %r13) : (i64, i64) -> i64
    %e16 = func.call @first(%e15, %r14) : (i64, i64) -> i64
    %e17 = func.call @first(%e16, %r16) : (i64, i64) -> i64
    %k1900 = arith.constant 1900 : i64
    %e18 = func.call @t_expect_eq(%e17, %u, %c0, %k1900) : (i64, i64, i64, i64) -> i64
    return %e18 : i64
  }

  // acc when it is non-zero, else r.
  func.func private @first(%acc: i64, %r: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %had = arith.cmpi ne, %acc, %c0 : i64
    %v = arith.select %had, %acc, %r : i64
    return %v : i64
  }
}
