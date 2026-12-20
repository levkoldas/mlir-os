// Desktop settings (desktop/settings.mlir) on the store case's default
// store.  test_settings_roundtrip sets the scheme and a time zone, checks
// that the scheme was applied (theme_scheme) and that both survive a
// reload from the store, that settings_tz parses the stored zone (CET:
// standard offset 3600 s east of UTC), that bad keys, values and zones are refused
// with nothing changed, and restores the defaults (an unset zone is the
// boot argument's: UTC here).  test_settings_listener counts listener
// calls: one per change, none for an unchanged value, with the key that
// changed.  test_settings_invalid stores a record of the wrong size under
// the settings' name: a load reports -EINVAL and the defaults apply until
// the next change replaces it.
// Failure codes name the step.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @theme_scheme() -> i64
  llvm.func @sysobj_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @settings_load() -> i64
  llvm.func @settings_get(i64) -> i64
  llvm.func @settings_set(i64, i64) -> i64
  llvm.func @settings_tz(!llvm.ptr) -> i64
  llvm.func @settings_tz_string(!llvm.ptr, i64) -> i64
  llvm.func @settings_set_tz(!llvm.ptr, i64) -> i64
  llvm.func @settings_listen(!llvm.ptr, !llvm.ptr) -> i64

  llvm.mlir.global internal constant @tz_cet("CET-1CEST,M3.5.0,M10.5.0/3") {alignment = 1 : i64}
  llvm.mlir.global internal constant @tz_bad("CET-1CEST,M13.5.0") {alignment = 1 : i64}
  llvm.mlir.global internal constant @name("desktop.settings") {alignment = 1 : i64}
  llvm.mlir.global internal constant @junk("not a settings record") {alignment = 1 : i64}
  // {calls, last key}
  llvm.mlir.global internal @heard(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal @listening(0 : i64) {alignment = 8 : i64} : i64

  func.func private @hear(%ctx: !llvm.ptr, %key: i64) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @heard : !llvm.ptr
    %n = llvm.load %g : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %g : i64, !llvm.ptr
    %kp = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %key, %kp : i64, !llvm.ptr
    return
  }

  // The standard offset of the zone in effect.
  func.func private @std_off() -> i64 {
    %tsz = layout.size @tz
    %tz = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e = llvm.call @settings_tz(%tz) : (!llvm.ptr) -> i64
    %o32 = layout.load %tz, @tz::@std_off : !llvm.ptr -> i32
    %o = arith.extsi %o32 : i32 to i64
    return %o : i64
  }

  func.func @test_settings_roundtrip() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %c26 = arith.constant 26 : i64
    %c64 = arith.constant 64 : i64
    %c99 = arith.constant 99 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ks = layout.constant @SET_SCHEME
    %kw = layout.constant @SET_WALLPAPER
    %light = layout.constant @SCHEME_LIGHT
    %dark = layout.constant @SCHEME_DARK
    %l0 = llvm.call @settings_load() : () -> i64
    %a0 = func.call @t_expect_eq(%c0, %l0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %s0 = llvm.call @settings_set(%ks, %light) : (i64, i64) -> i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %s0, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %th = llvm.call @theme_scheme() : () -> i64
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect_eq(%a1, %th, %light, %c3) : (i64, i64, i64, i64) -> i64
    %cet = llvm.mlir.addressof @tz_cet : !llvm.ptr
    %s1 = llvm.call @settings_set_tz(%cet, %c26) : (!llvm.ptr, i64) -> i64
    %c4 = arith.constant 4 : i64
    %a3 = func.call @t_expect_eq(%a2, %s1, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // Refused: unknown key, bad value, bad zone, overlong zone.
    %e0 = llvm.call @settings_set(%c99, %c0) : (i64, i64) -> i64
    %e1 = llvm.call @settings_set(%ks, %c7) : (i64, i64) -> i64
    %cm1 = arith.constant -1 : i64
    %e2 = llvm.call @settings_set(%kw, %cm1) : (i64, i64) -> i64
    %bad = llvm.mlir.addressof @tz_bad : !llvm.ptr
    %e3 = llvm.call @settings_set_tz(%bad, %c17) : (!llvm.ptr, i64) -> i64
    %c65 = arith.constant 65 : i64
    %e4 = llvm.call @settings_set_tz(%cet, %c65) : (!llvm.ptr, i64) -> i64
    %g0 = llvm.call @settings_get(%c99) : (i64) -> i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %a4 = func.call @t_expect_eq(%a3, %e0, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %e1, %einval, %c6) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %e2, %einval, %c8) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %e3, %einval, %c9) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %e4, %einval, %c10) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %g0, %einval, %c11) : (i64, i64, i64, i64) -> i64
    // Reloaded from the store.
    %l1 = llvm.call @settings_load() : () -> i64
    %c12 = arith.constant 12 : i64
    %a10 = func.call @t_expect_eq(%a9, %l1, %c0, %c12) : (i64, i64, i64, i64) -> i64
    %g1 = llvm.call @settings_get(%ks) : (i64) -> i64
    %c13 = arith.constant 13 : i64
    %a11 = func.call @t_expect_eq(%a10, %g1, %light, %c13) : (i64, i64, i64, i64) -> i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @settings_tz_string(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %c14 = arith.constant 14 : i64
    %a12 = func.call @t_expect_eq(%a11, %n, %c26, %c14) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%buf, %cet, %c26) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c15 = arith.constant 15 : i64
    %a13 = func.call @t_expect(%a12, %same, %c15) : (i64, i1, i64) -> i64
    %emsgsize = arith.constant -90 : i64
    %short = llvm.call @settings_tz_string(%buf, %c7) : (!llvm.ptr, i64) -> i64
    %c16 = arith.constant 16 : i64
    %a14 = func.call @t_expect_eq(%a13, %short, %emsgsize, %c16) : (i64, i64, i64, i64) -> i64
    %off = func.call @std_off() : () -> i64
    %p3600 = arith.constant 3600 : i64
    %a15 = func.call @t_expect_eq(%a14, %off, %p3600, %c17) : (i64, i64, i64, i64) -> i64
    // Back to the defaults.
    %s2 = llvm.call @settings_set(%ks, %dark) : (i64, i64) -> i64
    %s3 = llvm.call @settings_set_tz(%z, %c0) : (!llvm.ptr, i64) -> i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %a16 = func.call @t_expect_eq(%a15, %s2, %c0, %c18) : (i64, i64, i64, i64) -> i64
    %a17 = func.call @t_expect_eq(%a16, %s3, %c0, %c19) : (i64, i64, i64, i64) -> i64
    %n2 = llvm.call @settings_tz_string(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %c20 = arith.constant 20 : i64
    %a18 = func.call @t_expect_eq(%a17, %n2, %c0, %c20) : (i64, i64, i64, i64) -> i64
    %off2 = func.call @std_off() : () -> i64
    %c21 = arith.constant 21 : i64
    %a19 = func.call @t_expect_eq(%a18, %off2, %c0, %c21) : (i64, i64, i64, i64) -> i64
    %th2 = llvm.call @theme_scheme() : () -> i64
    %c22 = arith.constant 22 : i64
    %a20 = func.call @t_expect_eq(%a19, %th2, %dark, %c22) : (i64, i64, i64, i64) -> i64
    return %a20 : i64
  }

  func.func @test_settings_listener() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %km = layout.constant @SET_MOTION
    %kd = layout.constant @SET_DOCK_AUTOHIDE
    %reduced = layout.constant @MOTION_REDUCED
    %full = layout.constant @MOTION_FULL
    %fn = work.fn_addr @hear
    %lg = llvm.mlir.addressof @listening : !llvm.ptr
    %was = llvm.load %lg : !llvm.ptr -> i64
    %first = arith.cmpi eq, %was, %c0 : i64
    // One registration per boot (listeners stay registered).
    %r0 = scf.if %first -> (i64) {
      %r = llvm.call @settings_listen(%fn, %z) : (!llvm.ptr, !llvm.ptr) -> i64
      llvm.store %c1, %lg : i64, !llvm.ptr
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    %a0 = func.call @t_expect_eq(%c0, %r0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %g = llvm.mlir.addressof @heard : !llvm.ptr
    %kp = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n0 = llvm.load %g : !llvm.ptr -> i64
    %s0 = llvm.call @settings_set(%km, %reduced) : (i64, i64) -> i64
    %n1 = llvm.load %g : !llvm.ptr -> i64
    %k1 = llvm.load %kp : !llvm.ptr -> i64
    %s1 = llvm.call @settings_set(%km, %reduced) : (i64, i64) -> i64
    %n2 = llvm.load %g : !llvm.ptr -> i64
    %s2 = llvm.call @settings_set(%kd, %c0) : (i64, i64) -> i64
    %n3 = llvm.load %g : !llvm.ptr -> i64
    %k3 = llvm.load %kp : !llvm.ptr -> i64
    %g3 = llvm.call @settings_get(%kd) : (i64) -> i64
    %s3 = llvm.call @settings_set(%km, %full) : (i64, i64) -> i64
    %s4 = llvm.call @settings_set(%kd, %c1) : (i64, i64) -> i64
    %n4 = llvm.load %g : !llvm.ptr -> i64
    %e0 = arith.ori %s0, %s1 : i64
    %e1 = arith.ori %e0, %s2 : i64
    %e2 = arith.ori %e1, %s3 : i64
    %e3 = arith.ori %e2, %s4 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %a1 = func.call @t_expect_eq(%a0, %e3, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %w1 = arith.addi %n0, %c1 : i64
    %a2 = func.call @t_expect_eq(%a1, %n1, %w1, %c3) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %k1, %km, %c4) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %n2, %w1, %c5) : (i64, i64, i64, i64) -> i64
    %w3 = arith.addi %n0, %c2 : i64
    %a5 = func.call @t_expect_eq(%a4, %n3, %w3, %c6) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %k3, %kd, %c7) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %g3, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %w4 = arith.addi %n0, %c4 : i64
    %a8 = func.call @t_expect_eq(%a7, %n4, %w4, %c9) : (i64, i64, i64, i64) -> i64
    return %a8 : i64
  }

  func.func @test_settings_invalid() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c21 = arith.constant 21 : i64
    %einval = arith.constant -22 : i64
    %ks = layout.constant @SET_SCHEME
    %light = layout.constant @SCHEME_LIGHT
    %dark = layout.constant @SCHEME_DARK
    %nm = llvm.mlir.addressof @name : !llvm.ptr
    %junk = llvm.mlir.addressof @junk : !llvm.ptr
    %p = llvm.call @sysobj_put(%nm, %c16, %junk, %c21) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %p, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %l = llvm.call @settings_load() : () -> i64
    %c2 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %l, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %g = llvm.call @settings_get(%ks) : (i64) -> i64
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect_eq(%a1, %g, %dark, %c3) : (i64, i64, i64, i64) -> i64
    // A change replaces the record: loads are clean again.
    %s0 = llvm.call @settings_set(%ks, %light) : (i64, i64) -> i64
    %s1 = llvm.call @settings_set(%ks, %dark) : (i64, i64) -> i64
    %l2 = llvm.call @settings_load() : () -> i64
    %e = arith.ori %s0, %s1 : i64
    %e2 = arith.ori %e, %l2 : i64
    %c4 = arith.constant 4 : i64
    %a3 = func.call @t_expect_eq(%a2, %e2, %c0, %c4) : (i64, i64, i64, i64) -> i64
    return %a3 : i64
  }
}
